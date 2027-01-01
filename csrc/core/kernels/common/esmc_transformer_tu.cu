// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Fused CUDA kernels for ESMC-300M / ESMC-600M / ESMC-6B / ESM2-3B Transformer stacks
// (arbitrary d_model % 64 == 0, head_dim == 64):
//   - Zero cudaMalloc / cudaFree / cudaDeviceSynchronize / env reads in exec paths.
//   - Reuses ariax_formers::pf::PfScopedCublas (pair_swiglu.cuh) for BF16 GEMMs.
//   - TRUE native row-wise FP8 E4M3 cublasLtMatmul (dynamically loaded libcublasLt;
//     ZERO HBM weight dequantization; exact FP32 accum FAST_ACCUM=0).
//   - Opt-in block-32 E4M3+UE8M0 MXFP8 Tensor Core GEMM (sm_120a kind::mxf8f6f4).
//   - T0_COMPACT & T1_RESIDENT (skips all 4 fwd recompute ops during backward).
//   - SwiGLU & exact FP32 GELU (ESM2-3B) + optional pre-LN biases.
//   - Capture-safe (CMDBUF=1) across sm_80, sm_86, sm_89, sm_90a, sm_100a, sm_120a.

#include "esmc_transformer.cuh"

#if (defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)) || defined(__CUDACC__)

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

#if defined(__linux__)
#include <cublasLt.h>
#include <dlfcn.h>
#endif

#include "../../core/afm_env.hpp"
#include "pair_swiglu.cuh"

namespace ariax_formers::esmc {
namespace {

using bf = __nv_bfloat16;
using ariax_formers::pf::PfScopedCublas;
using ariax_formers::pf::pf_rm_gemm_nn_bf16;
using ariax_formers::pf::pf_rm_gemm_nt_bf16;

constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr float kAttnScale64 = 0.125f;  // 1 / sqrt(64)
constexpr float kAttnScale64Log2E = kAttnScale64 * kLog2E;
constexpr float kInv448 = 1.0f / 448.0f;
constexpr float kInvSqrt2 = 0.7071067811865475244f;
constexpr float kInvSqrt2Pi = 0.3989422804014326779f;

// ============================================================================
// Device PTX & Math Helpers
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ float exp2_ftz(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float silu_f32_exact(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_f32_exact(float x) {
  return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__device__ __forceinline__ float gelu_bwd_f32_exact(float x, float dy) {
  const float cdf = 0.5f * (1.0f + erff(x * kInvSqrt2));
  const float pdf = kInvSqrt2Pi * expf(-0.5f * x * x);
  return dy * (cdf + x * pdf);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  }
  return v;
}

__device__ __forceinline__ float block_sum_256_slot(float v, float* smem8) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) smem8[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float s = (lane < 8) ? smem8[lane] : 0.0f;
    s = warp_sum(s);
    if (lane == 0) smem8[0] = s;
  }
  __syncthreads();
  return smem8[0];
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  float s = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  if (wid == 0) s = warp_sum(s);
  if (threadIdx.x == 0) smem[0] = s;
  __syncthreads();
  const float out = smem[0];
  __syncthreads();
  return out;
}

__device__ __forceinline__ void block_sum2_256(
    float v0, float v1, float* smem, float* out0, float* out1) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v0 = warp_sum(v0);
  v1 = warp_sum(v1);
  if (lane == 0) {
    smem[wid] = v0;
    smem[8 + wid] = v1;
  }
  __syncthreads();
  if (wid == 0) {
    float s0 = (lane < 8) ? smem[lane] : 0.0f;
    float s1 = (lane < 8) ? smem[8 + lane] : 0.0f;
    s0 = warp_sum(s0);
    s1 = warp_sum(s1);
    if (lane == 0) {
      smem[0] = s0;
      smem[8] = s1;
    }
  }
  __syncthreads();
  const float r0 = smem[0];
  const float r1 = smem[8];
  __syncthreads();
  *out0 = r0;
  *out1 = r1;
}

__device__ __forceinline__ void block_sum4_256(
    float v0, float v1, float v2, float v3, float* smem,
    float* out0, float* out1, float* out2, float* out3) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v0 = warp_sum(v0);
  v1 = warp_sum(v1);
  v2 = warp_sum(v2);
  v3 = warp_sum(v3);
  if (lane == 0) {
    smem[wid] = v0;
    smem[8 + wid] = v1;
    smem[16 + wid] = v2;
    smem[24 + wid] = v3;
  }
  __syncthreads();
  if (wid == 0) {
    float s0 = (lane < 8) ? smem[lane] : 0.0f;
    float s1 = (lane < 8) ? smem[8 + lane] : 0.0f;
    float s2 = (lane < 8) ? smem[16 + lane] : 0.0f;
    float s3 = (lane < 8) ? smem[24 + lane] : 0.0f;
    s0 = warp_sum(s0);
    s1 = warp_sum(s1);
    s2 = warp_sum(s2);
    s3 = warp_sum(s3);
    if (lane == 0) {
      smem[0] = s0;
      smem[8] = s1;
      smem[16] = s2;
      smem[24] = s3;
    }
  }
  __syncthreads();
  const float r0 = smem[0];
  const float r1 = smem[8];
  const float r2 = smem[16];
  const float r3 = smem[24];
  __syncthreads();
  *out0 = r0;
  *out1 = r1;
  *out2 = r2;
  *out3 = r3;
}

__device__ __forceinline__ void cp_async16_z(uint32_t dst_smem, const void* src_gmem, bool valid) {
  const uint32_t sz = valid ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(dst_smem), "l"(src_gmem), "r"(sz) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

__device__ __forceinline__ void mma16816(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// XOR swizzle for [ROWS, 64] BF16 tile addressed as uint4 (16B = 8 BF16) chunks.
__device__ __forceinline__ int swz64(int row, int c8) {
  return row * 8 + (c8 ^ (row & 7));
}

// XOR swizzle for [ROWS, 64] E4M3 tile addressed as uint4 (16B = 16 E4M3) chunks.
__device__ __forceinline__ int swz_e4m3_64(int row, int c16) {
  return row * 4 + (c16 ^ (row & 3));
}

// Read sequence_id[b, pos] as int64_t (-1 = PAD, 0 when seq_id_kind == NONE).
__device__ __forceinline__ int64_t read_seq_id(
    const void* seq_id, uint8_t seq_id_kind, uint32_t b, uint32_t pos, uint32_t L) {
  if (pos >= L) return -1LL;
  if (seq_id_kind == AFM_ESMC_SEQID_NONE || !seq_id) return 0LL;
  const uint64_t idx = static_cast<uint64_t>(b) * L + pos;
  if (seq_id_kind == AFM_ESMC_SEQID_I32) {
    return static_cast<int64_t>(static_cast<const int32_t*>(seq_id)[idx]);
  }
  if (seq_id_kind == AFM_ESMC_SEQID_I64) {
    return static_cast<const int64_t*>(seq_id)[idx];
  }
  return -1LL;
}

// Query/key IDs supporting optional key-only byte mask (HF ESM2 semantics:
// padded queries remain active, masked keys are excluded from softmax).
__device__ __forceinline__ int64_t read_q_id(
    const void* seq_id, uint8_t seq_id_kind, const uint8_t* key_mask_u8,
    uint32_t b, uint32_t pos, uint32_t L) {
  if (pos >= L) return -1LL;
  if (key_mask_u8) return 0LL;
  return read_seq_id(seq_id, seq_id_kind, b, pos, L);
}

__device__ __forceinline__ int64_t read_k_id(
    const void* seq_id, uint8_t seq_id_kind, const uint8_t* key_mask_u8,
    uint32_t b, uint32_t pos, uint32_t L) {
  if (pos >= L) return -1LL;
  if (key_mask_u8) {
    return (key_mask_u8[static_cast<uint64_t>(b) * L + pos] != 0u) ? 0LL : -1LL;
  }
  return read_seq_id(seq_id, seq_id_kind, b, pos, L);
}

__device__ __forceinline__ bool dev_aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

__device__ __forceinline__ bool dev_aligned8(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL;
}

#if defined(__CUDACC__)
using esmc_f4 = float4;
#else
struct alignas(16) esmc_f4 {
  float x, y, z, w;
};
#endif

__device__ __forceinline__ esmc_f4 make_esmc_f4(float x, float y, float z, float w) {
  esmc_f4 r;
  r.x = x;
  r.y = y;
  r.z = z;
  r.w = w;
  return r;
}

__device__ __forceinline__ esmc_f4 load_bf16x4_f32(const bf* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const bf* b = reinterpret_cast<const bf*>(&u);
  return make_esmc_f4(
      __bfloat162float(b[0]), __bfloat162float(b[1]),
      __bfloat162float(b[2]), __bfloat162float(b[3]));
}

__device__ __forceinline__ void store_f32_as_bf16x4(bf* p, esmc_f4 v) {
  uint2 u;
  u.x = pack_bf16x2(v.x, v.y);
  u.y = pack_bf16x2(v.z, v.w);
  *reinterpret_cast<uint2*>(p) = u;
}

// ============================================================================
// Pure-bit OCP FP8 E4M3FN & UE8M0 encode/decode (zero <cuda_fp8.h> dependency)
// ============================================================================

__device__ __forceinline__ float e4m3fn_to_f32(uint8_t b) {
  const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  if (exp == 0u) {
    const float v = static_cast<float>(man) * (1.0f / 512.0f);
    return (sign != 0u) ? -v : v;
  }
  if (exp == 15u && man == 7u) return 0.0f;  // NaN guard (never emitted by encoder).
  const uint32_t bits = sign | ((exp + 120u) << 23) | (man << 20);
  return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t f32_to_e4m3fn(float x) {
  if (!isfinite(x)) return 0u;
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
  if (e4 >= 15 && man3 >= 6u) return static_cast<uint8_t>(sign | 0x7Eu);
  if (e4 > 15) return static_cast<uint8_t>(sign | 0x7Eu);
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | man3);
}

__device__ __forceinline__ uint32_t pack_e4m3x4_bits(float a0, float a1, float a2, float a3) {
  return static_cast<uint32_t>(f32_to_e4m3fn(a0)) |
         (static_cast<uint32_t>(f32_to_e4m3fn(a1)) << 8) |
         (static_cast<uint32_t>(f32_to_e4m3fn(a2)) << 16) |
         (static_cast<uint32_t>(f32_to_e4m3fn(a3)) << 24);
}

__device__ __forceinline__ uint8_t amax_to_ue8m0(float amax, float& inv_s) {
  if (!(amax > 1e-30f) || !isfinite(amax)) {
    inv_s = 0.0f;
    return 127u;  // 2^0 = 1.0f safe non-zero exponent.
  }
  const float need = amax * kInv448;
  uint32_t exp = (__float_as_uint(need) + 0x007FFFFFu) >> 23;
  exp = max(1u, min(exp, 254u));
  inv_s = __uint_as_float((254u - exp) << 23);
  return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
  if (e == 255u) return 0.0f;
  if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127
  return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ uint32_t pack_sfa_1x(uint8_t lo, uint8_t hi, int t) {
  const uint8_t b0 = (t & 1) ? hi : lo;
  return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(hi) << 8);
}

__device__ __forceinline__ uint32_t pack_sfb_1x(uint8_t c) {
  return static_cast<uint32_t>(c) | (static_cast<uint32_t>(c) << 8);
}

__device__ __forceinline__ void mma16832_mxfp8_ue8m0(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, uint16_t bid_a = 0, uint16_t tid_a = 0,
    uint16_t bid_b = 0, uint16_t tid_b = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
      "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "r"(sfa), "h"(bid_a), "h"(tid_a),
        "r"(sfb), "h"(bid_b), "h"(tid_b));
#elif defined(__CUDA_ARCH__)
  (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
  (void)bid_a; (void)tid_a; (void)bid_b; (void)tid_b;
  __trap();
#else
  (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
  (void)bid_a; (void)tid_a; (void)bid_b; (void)tid_b;
#endif
}

// ============================================================================
// Native Row-Wise FP8 & Block-32 MXFP8 Quantization / Transpose / Epilogue Kernels
// ============================================================================

// Per-row weight packing: BF16 [rows, cols] -> E4M3FN [rows, cols] + FP32 w_row_scale[rows].
__global__ void __launch_bounds__(256) esmc_quant_bf16_to_e4m3_kernel(
    const bf* __restrict__ src, uint8_t* __restrict__ dst, float* __restrict__ scale_out,
    uint32_t rows, uint32_t cols) {
  __shared__ float smem[8];
  const uint32_t row = blockIdx.x;
  if (row >= rows) return;
  const bf* sr = src + static_cast<uint64_t>(row) * cols;
  uint8_t* dr = dst + static_cast<uint64_t>(row) * cols;

  float amax = 0.0f;
  for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
    const float fv = __bfloat162float(sr[c]);
    if (isfinite(fv)) amax = fmaxf(amax, fabsf(fv));
  }
  amax = warp_max(amax);
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) smem[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float m = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    if (lane == 0) smem[0] = m;
  }
  __syncthreads();
  const float row_amax = smem[0];
  const float scale = (row_amax > 1e-30f) ? (row_amax * kInv448) : 0.0f;
  const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  if (threadIdx.x == 0) scale_out[row] = scale;

  for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
    const float fv = __bfloat162float(sr[c]);
    dr[c] = isfinite(fv) ? f32_to_e4m3fn(fv * inv_scale) : 0u;
  }
}

// Dynamic per-row (per-token) activation quantization (1 warp/row, 8 warps/block):
//   BF16 [M, K] (+ optional col_scale[K] for backward dY * w_row_scale folding)
//   -> E4M3FN [M_pad, K] + FP32 act_scale[M_pad].
// Zero host round-trips; zero-pads rows [M, M_pad); 100% CUDA-Graph capture-safe.
__global__ void __launch_bounds__(256) esmc_quant_rowwise_e4m3_kernel(
    const bf* __restrict__ src,
    const float* __restrict__ col_scale_opt,
    uint8_t* __restrict__ dst,
    float* __restrict__ act_scale_out,
    uint32_t M,
    uint32_t M_pad,
    uint32_t K) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 8u + wid;
  if (row >= M_pad) return;

  const uint32_t k8 = K >> 3;  // K is always a multiple of 16.
  auto* dst2 = reinterpret_cast<uint2*>(dst + static_cast<uint64_t>(row) * K);

  if (row >= M) {
    if (lane == 0u) act_scale_out[row] = 0.0f;
    const uint2 z2 = make_uint2(0u, 0u);
    for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
      dst2[c8] = z2;
    }
    return;
  }

  const auto* src4 = reinterpret_cast<const uint4*>(src + static_cast<uint64_t>(row) * K);
  const auto* cs4 = col_scale_opt ? reinterpret_cast<const float4*>(col_scale_opt) : nullptr;

  float amax = 0.0f;
  for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
    const uint4 v4 = src4[c8];
    const bf* p = reinterpret_cast<const bf*>(&v4);
    if (cs4) {
      const float4 s0 = cs4[c8 * 2u + 0u];
      const float4 s1 = cs4[c8 * 2u + 1u];
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float fv = __bfloat162float(p[i]) * sv[i];
        if (isfinite(fv)) amax = fmaxf(amax, fabsf(fv));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float fv = __bfloat162float(p[i]);
        if (isfinite(fv)) amax = fmaxf(amax, fabsf(fv));
      }
    }
  }
  amax = warp_max(amax);
  const float scale = (amax > 1e-30f) ? (amax * kInv448) : 0.0f;
  const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  if (lane == 0u) act_scale_out[row] = scale;

  for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
    const uint4 v4 = src4[c8];
    const bf* p = reinterpret_cast<const bf*>(&v4);
    float f[8];
    if (cs4) {
      const float4 s0 = cs4[c8 * 2u + 0u];
      const float4 s1 = cs4[c8 * 2u + 1u];
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float fv = __bfloat162float(p[i]) * sv[i];
        f[i] = isfinite(fv) ? (fv * inv_scale) : 0.0f;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float fv = __bfloat162float(p[i]);
        f[i] = isfinite(fv) ? (fv * inv_scale) : 0.0f;
      }
    }
    uint2 out2;
    out2.x = pack_e4m3x4_bits(f[0], f[1], f[2], f[3]);
    out2.y = pack_e4m3x4_bits(f[4], f[5], f[6], f[7]);
    dst2[c8] = out2;
  }
}

// Per-row post-scale epilogue: dst[m, n] = bf16(src[m, n] * act_scale[m] * w_scale_opt[n]).
__global__ void __launch_bounds__(256) esmc_fp8_postscale_kernel(
    const bf* __restrict__ src,
    const float* __restrict__ act_scale,
    const float* __restrict__ w_scale_opt,
    bf* __restrict__ dst,
    uint32_t M,
    uint32_t N) {
  const uint64_t n8 = N >> 3;  // N is always a multiple of 16.
  const uint64_t total8 = static_cast<uint64_t>(M) * n8;
  const auto* src4 = reinterpret_cast<const uint4*>(src);
  auto* dst4 = reinterpret_cast<uint4*>(dst);
  const auto* ws4 = w_scale_opt ? reinterpret_cast<const float4*>(w_scale_opt) : nullptr;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total8; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t row = idx / n8;
    const uint64_t c8 = idx - row * n8;
    const float sr = act_scale[row];
    const uint4 v4 = src4[idx];
    const bf* p = reinterpret_cast<const bf*>(&v4);
    uint4 o4;
    bf* po = reinterpret_cast<bf*>(&o4);
    if (ws4) {
      const float4 w0 = ws4[c8 * 2ULL + 0ULL];
      const float4 w1 = ws4[c8 * 2ULL + 1ULL];
      const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        po[i] = __float2bfloat16_rn(__bfloat162float(p[i]) * (sr * wv[i]));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        po[i] = __float2bfloat16_rn(__bfloat162float(p[i]) * sr);
      }
    }
    dst4[idx] = o4;
  }
}

// Bank-conflict-free 32x32 SMEM 1-byte E4M3 transpose: W[N, K] -> W_t[K, N] (ZERO BF16 dequant!).
__global__ void __launch_bounds__(256) esmc_transpose_e4m3_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, uint32_t N, uint32_t K) {
  __shared__ uint8_t tile[32][33];
  const uint32_t k0 = blockIdx.x * 32u;
  const uint32_t n0 = blockIdx.y * 32u;
  const uint32_t tx = threadIdx.x;
  const uint32_t ty = threadIdx.y;

#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t r = ty + it * 8u;
    const uint32_t gn = n0 + r;
    const uint32_t gk = k0 + tx;
    tile[r][tx] = (gn < N && gk < K) ? src[static_cast<uint64_t>(gn) * K + gk] : 0u;
  }
  __syncthreads();

#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t r = ty + it * 8u;
    const uint32_t gk = k0 + r;
    const uint32_t gn = n0 + tx;
    if (gk < K && gn < N) {
      dst[static_cast<uint64_t>(gk) * N + gn] = tile[tx][r];
    }
  }
}

// XOR swizzle for [ROWS, 128] E4M3 tile addressed as uint4 (16B = 16 E4M3) chunks.
__device__ __forceinline__ int swz_e4m3_128(int row, int c16) {
  return row * 8 + (c16 ^ (row & 7));
}

__device__ __forceinline__ uint64_t esmc_sf_128x4_offset(
    uint32_t r, uint32_t c, uint32_t c_blocks_pad4) noexcept {
  const uint64_t tile_r = static_cast<uint64_t>(r >> 7);
  const uint64_t tile_c = static_cast<uint64_t>(c >> 2);
  const uint64_t n_tiles_c = static_cast<uint64_t>(c_blocks_pad4 >> 2);
  const uint64_t r_mod128 = static_cast<uint64_t>(r & 127u);
  return (tile_r * n_tiles_c + tile_c) * 512ULL +
         (r_mod128 & 31ULL) * 16ULL +
         (r_mod128 >> 5) * 4ULL +
         static_cast<uint64_t>(c & 3u);
}

// Block-32 MXFP8 quantization (4 warps/row, 128 threads/CTA; retained for compat/fallback).
//   BF16 [M, K] -> E4M3FN [M_pad, K] + UE8M0 [M_pad, K/32] (K % 32 == 0).
__global__ void __launch_bounds__(128) esmc_quant_bf16_to_mxfp8_kernel(
    const bf* __restrict__ src,
    uint8_t* __restrict__ dst_e4m3,
    uint8_t* __restrict__ dst_ue8m0,
    uint32_t M,
    uint32_t M_pad,
    uint32_t K) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x;
  if (row >= M_pad) return;

  const uint32_t n_k32 = K >> 5;
  uint8_t* dr = dst_e4m3 + static_cast<uint64_t>(row) * K;
  uint8_t* ds = dst_ue8m0 + static_cast<uint64_t>(row) * n_k32;

  if (row >= M) {
    for (uint32_t blk32 = wid; blk32 < n_k32; blk32 += 4u) {
      dr[blk32 * 32u + lane] = 0u;
      if (lane == 0u) ds[blk32] = 127u;
    }
    return;
  }

  const bf* sr = src + static_cast<uint64_t>(row) * K;
  for (uint32_t blk32 = wid; blk32 < n_k32; blk32 += 4u) {
    const float raw = __bfloat162float(__ldg(sr + blk32 * 32u + lane));
    const float fv = isfinite(raw) ? raw : 0.0f;
    const float am = warp_max(fabsf(fv));
    float inv_s = 0.0f;
    const uint8_t e = amax_to_ue8m0(am, inv_s);
    dr[blk32 * 32u + lane] = f32_to_e4m3fn(fv * inv_s);
    if (lane == 0u) ds[blk32] = e;
  }
}

// High-bandwidth vectorized block-32 MXFP8 quantizer (4 threads/block-32, 64 blocks/CTA):
//   uint4 BF16 load (16 B/thread -> 64 B coalesced/block-32), 2-shuffle max, uint2 E4M3 store (8 B).
//   When Swizzle128x4=true, emits UE8M0 scales directly into cuBLASLt's 128x4 SfAtom layout
//   and unit-pads rows/cols to (ceil(M_pad/128)*128, ceil((K/32)/4)*4) in 1 HBM pass.
template <bool Swizzle128x4>
__global__ void __launch_bounds__(256) esmc_quant_bf16_to_mxfp8_vec_kernel(
    const bf* __restrict__ src,
    uint8_t* __restrict__ dst_e4m3,
    uint8_t* __restrict__ dst_ue8m0,
    uint32_t M,
    uint32_t M_pad,
    uint32_t K) {
  const uint32_t row = blockIdx.x;
  const uint32_t n_k32 = K >> 5;
  const uint32_t k32_pad4 = Swizzle128x4 ? ((n_k32 + 3u) & ~3u) : n_k32;
  const uint32_t blk32 = blockIdx.y * 64u + (threadIdx.x >> 2);
  if (blk32 >= k32_pad4) return;

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t sub = threadIdx.x & 3u;
  const unsigned gmask = 0xfu << (lane & ~3u);

  const bool in_k = (blk32 < n_k32);
  const bool in_mpad = (row < M_pad);
  const bool in_m = (row < M);

  if (!in_m || !in_k) {
    if (in_mpad && in_k) {
      *reinterpret_cast<uint2*>(
          dst_e4m3 + static_cast<uint64_t>(row) * K + static_cast<uint64_t>(blk32) * 32ULL + sub * 8u) =
          make_uint2(0u, 0u);
    }
    if (sub == 0u) {
      const uint64_t soff = Swizzle128x4
          ? esmc_sf_128x4_offset(row, blk32, k32_pad4)
          : (static_cast<uint64_t>(row) * n_k32 + blk32);
      dst_ue8m0[soff] = 127u;
    }
    return;
  }

  const uint64_t elem_off = static_cast<uint64_t>(row) * K + static_cast<uint64_t>(blk32) * 32ULL + sub * 8u;
  const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(src + elem_off));
  const bf* p = reinterpret_cast<const bf*>(&v4);
  float f[8];
  float am = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float raw = __bfloat162float(p[i]);
    const float fv = isfinite(raw) ? raw : 0.0f;
    f[i] = fv;
    am = fmaxf(am, fabsf(fv));
  }
  am = fmaxf(am, __shfl_xor_sync(gmask, am, 2));
  am = fmaxf(am, __shfl_xor_sync(gmask, am, 1));
  float inv_s = 0.0f;
  const uint8_t e = amax_to_ue8m0(am, inv_s);
  uint2 o2;
  o2.x = pack_e4m3x4_bits(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s);
  o2.y = pack_e4m3x4_bits(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s);
  *reinterpret_cast<uint2*>(dst_e4m3 + elem_off) = o2;
  if (sub == 0u) {
    const uint64_t soff = Swizzle128x4
        ? esmc_sf_128x4_offset(row, blk32, k32_pad4)
        : (static_cast<uint64_t>(row) * n_k32 + blk32);
    dst_ue8m0[soff] = e;
  }
}

inline void launch_esmc_quant_bf16_to_mxfp8_vec(
    const bf* src, uint8_t* dst_e4m3, uint8_t* dst_ue8m0,
    uint32_t M, uint32_t M_pad, uint32_t K,
    bool swizzle_128x4, cudaStream_t stream) noexcept {
  const uint32_t n_k32 = K >> 5;
  if (swizzle_128x4) {
    const uint32_t r_pad128 = (M_pad + 127u) & ~127u;
    const uint32_t k32_pad4 = (n_k32 + 3u) & ~3u;
    const dim3 grid(r_pad128, (k32_pad4 + 63u) >> 6);
    esmc_quant_bf16_to_mxfp8_vec_kernel<true><<<grid, 256, 0, stream>>>(
        src, dst_e4m3, dst_ue8m0, M, M_pad, K);
    return;
  }
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(dst_e4m3) & 7ULL) == 0ULL);
  if (!aligned16) {
    esmc_quant_bf16_to_mxfp8_kernel<<<M_pad, 128, 0, stream>>>(
        src, dst_e4m3, dst_ue8m0, M, M_pad, K);
    return;
  }
  const dim3 grid(M_pad, (n_k32 + 63u) >> 6);
  esmc_quant_bf16_to_mxfp8_vec_kernel<false><<<grid, 256, 0, stream>>>(
      src, dst_e4m3, dst_ue8m0, M, M_pad, K);
}

// Single-quantization BF16 W[N, K] -> W_t[K, N] E4M3 + 128x4 swizzled UE8M0 along N.
// Used when prepacking W^T once during slab setup for opt-in native cuBLASLt MXFP8 dgrad.
__global__ void __launch_bounds__(256) esmc_pack_bf16_wt_mxfp8_swz128x4_kernel(
    const bf* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_wt_e4m3,
    uint8_t* __restrict__ dst_wt_sf_128x4,
    uint32_t N,
    uint32_t K) {
  __shared__ float tile[32][33];
  const uint32_t k0 = blockIdx.x * 32u;
  const uint32_t n0 = blockIdx.y * 32u;
  const uint32_t lane = threadIdx.x;
  const uint32_t wid = threadIdx.y;
  const uint32_t k_pad128 = (K + 127u) & ~127u;
  const uint32_t n32_pad4 = ((N >> 5) + 3u) & ~3u;
  const uint32_t n_blk = n0 >> 5;

#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t r = wid + it * 8u;
    const uint32_t gn = n0 + r;
    const uint32_t gk = k0 + lane;
    float fv = 0.0f;
    if (gn < N && gk < K) {
      const float raw = __bfloat162float(__ldg(src_bf16 + static_cast<uint64_t>(gn) * K + gk));
      fv = isfinite(raw) ? raw : 0.0f;
    }
    tile[r][lane] = fv;
  }
  __syncthreads();

#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t local_k = wid + it * 8u;
    const uint32_t gk = k0 + local_k;
    const uint32_t gn = n0 + lane;
    if (gk >= k_pad128 || n_blk >= n32_pad4) continue;
    if (gk >= K || n0 >= N) {
      if (lane == 0u) {
        dst_wt_sf_128x4[esmc_sf_128x4_offset(gk, n_blk, n32_pad4)] = 127u;
      }
      continue;
    }
    const float fv = tile[lane][local_k];
    const float am = warp_max(fabsf(fv));
    float inv_s = 0.0f;
    const uint8_t e = amax_to_ue8m0(am, inv_s);
    if (gn < N) {
      dst_wt_e4m3[static_cast<uint64_t>(gk) * N + gn] = f32_to_e4m3fn(fv * inv_s);
    }
    if (lane == 0u) {
      dst_wt_sf_128x4[esmc_sf_128x4_offset(gk, n_blk, n32_pad4)] = e;
    }
  }
}

// Zero-extra-VRAM on-the-fly transpose+requant: W[N, K] (E4M3 + linear UE8M0 along K)
//   -> W_t[K, N] (E4M3) + 128x4 swizzled UE8M0 along N.
__global__ void __launch_bounds__(256) esmc_pack_wt_mxfp8_swz128x4_kernel(
    const uint8_t* __restrict__ src_e4m3,
    const uint8_t* __restrict__ src_ue8m0,
    uint8_t* __restrict__ dst_wt_e4m3,
    uint8_t* __restrict__ dst_wt_sf_128x4,
    uint32_t N,
    uint32_t K) {
  __shared__ float tile[32][33];
  const uint32_t k0 = blockIdx.x * 32u;
  const uint32_t n0 = blockIdx.y * 32u;
  const uint32_t lane = threadIdx.x;
  const uint32_t wid = threadIdx.y;
  const uint32_t n_k32 = K >> 5;
  const uint32_t k32 = k0 >> 5;
  const uint32_t k_pad128 = (K + 127u) & ~127u;
  const uint32_t n32_pad4 = ((N >> 5) + 3u) & ~3u;
  const uint32_t n_blk = n0 >> 5;

#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t r = wid + it * 8u;
    const uint32_t gn = n0 + r;
    const uint32_t gk = k0 + lane;
    float sc = 0.0f;
    if (gn < N && k32 < n_k32) {
      if (lane == 0u) {
        sc = ue8m0_to_f32(__ldg(src_ue8m0 + static_cast<uint64_t>(gn) * n_k32 + k32));
      }
      sc = __shfl_sync(0xffffffffu, sc, 0);
    }
    const float fv = (gn < N && gk < K)
        ? (e4m3fn_to_f32(__ldg(src_e4m3 + static_cast<uint64_t>(gn) * K + gk)) * sc)
        : 0.0f;
    tile[r][lane] = fv;
  }
  __syncthreads();

#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t local_k = wid + it * 8u;
    const uint32_t gk = k0 + local_k;
    const uint32_t gn = n0 + lane;
    if (gk >= k_pad128 || n_blk >= n32_pad4) continue;
    if (gk >= K || n0 >= N) {
      if (lane == 0u) {
        dst_wt_sf_128x4[esmc_sf_128x4_offset(gk, n_blk, n32_pad4)] = 127u;
      }
      continue;
    }
    const float fv = tile[lane][local_k];
    const float am = warp_max(fabsf(fv));
    float inv_s = 0.0f;
    const uint8_t e = amax_to_ue8m0(am, inv_s);
    if (gn < N) {
      dst_wt_e4m3[static_cast<uint64_t>(gk) * N + gn] = f32_to_e4m3fn(fv * inv_s);
    }
    if (lane == 0u) {
      dst_wt_sf_128x4[esmc_sf_128x4_offset(gk, n_blk, n32_pad4)] = e;
    }
  }
}

// Pure-bit E4M3FN * UE8M0 -> BF16 conversion (bit-exact to e4m3fn_to_f32 * ue8m0_to_f32 -> RN BF16).
// Fast integer path covers all e_s in [10, 239] (2^-117 .. 2^+112), hoisting range checks out of 16B loop.
__device__ __forceinline__ uint16_t e4m3_to_bf16_u16_inrange(uint8_t b, uint32_t e_s) {
  const uint32_t mag = b & 0x7Fu;
  if (mag == 0u || mag == 0x7Fu) return 0u;
  const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 8;
  const uint32_t e = mag >> 3;
  const uint32_t m = mag & 7u;
  if (e != 0u) {
    return static_cast<uint16_t>(s | ((e + e_s - 7u) << 7) | (m << 4));
  }
  const uint32_t sub_shift = (m >= 4u) ? 0u : ((m >= 2u) ? 1u : 2u);
  const uint32_t norm_m = ((m << sub_shift) & 3u) << 5;
  return static_cast<uint16_t>(s | ((e_s - 7u - sub_shift) << 7) | norm_m);
}

__device__ __forceinline__ uint16_t e4m3_to_bf16_u16_slow(uint8_t b, uint8_t e_s) {
  const float v = e4m3fn_to_f32(b) * ue8m0_to_f32(e_s);
  const bf bv = __float2bfloat16_rn(v);
  uint16_t r;
  memcpy(&r, &bv, sizeof(r));
  return r;
}

__device__ __forceinline__ void unpack_e4m3x16_to_bf16x8(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint8_t e_s, uint32_t (&o)[8]) {
  const uint32_t words[4] = {w0, w1, w2, w3};
  if (e_s >= 10u && e_s <= 239u) {
    const uint32_t eu = static_cast<uint32_t>(e_s);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t wd = words[i];
      const uint32_t b0 = e4m3_to_bf16_u16_inrange(static_cast<uint8_t>(wd & 0xFFu), eu);
      const uint32_t b1 = e4m3_to_bf16_u16_inrange(static_cast<uint8_t>((wd >> 8) & 0xFFu), eu);
      const uint32_t b2 = e4m3_to_bf16_u16_inrange(static_cast<uint8_t>((wd >> 16) & 0xFFu), eu);
      const uint32_t b3 = e4m3_to_bf16_u16_inrange(static_cast<uint8_t>((wd >> 24) & 0xFFu), eu);
      o[i * 2 + 0] = b0 | (b1 << 16);
      o[i * 2 + 1] = b2 | (b3 << 16);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t wd = words[i];
      const uint32_t b0 = e4m3_to_bf16_u16_slow(static_cast<uint8_t>(wd & 0xFFu), e_s);
      const uint32_t b1 = e4m3_to_bf16_u16_slow(static_cast<uint8_t>((wd >> 8) & 0xFFu), e_s);
      const uint32_t b2 = e4m3_to_bf16_u16_slow(static_cast<uint8_t>((wd >> 16) & 0xFFu), e_s);
      const uint32_t b3 = e4m3_to_bf16_u16_slow(static_cast<uint8_t>((wd >> 24) & 0xFFu), e_s);
      o[i * 2 + 0] = b0 | (b1 << 16);
      o[i * 2 + 1] = b2 | (b3 << 16);
    }
  }
}

// XOR swizzle for [ROWS, 32] BF16 tile addressed as uint4 (16B = 8 BF16) chunks.
__device__ __forceinline__ int swz32(int row, int c8) {
  return row * 4 + (c8 ^ (row & 3));
}

// W8A16 MXFP8 Backward NN GEMM (ZERO 2.8 GB HBM weight transpose, 2x less weight HBM than BF16,
// exact BF16 dY precision, 1 __syncthreads()/tile via overlapped cp.async + __ldg prefetch):
//   C[M, K] (BF16) = dY[M, N] (BF16) @ W[N, K] (E4M3FN + UE8M0 block-32 along K).
//   BM=64, BK=64, BN_red=64, 8 warps (4x2 warp grid, 16x32 out/warp), 32 KiB SMEM (< 49 KiB cliff!).
//   Precondition: N % 32 == 0, K % 32 == 0 (always enforced by esmc_effective_fp8_mode).
__global__ void __launch_bounds__(256) esmc_mxfp8_w8a16_gemm_nn_64x64x64_kernel(
    const bf* __restrict__ dY,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sW,
    bf* __restrict__ C,
    uint32_t M,
    uint32_t K,
    uint32_t N) {
  __shared__ __align__(16) uint4 sA[2][64 * 8];
  __shared__ __align__(16) uint4 sB[2][64 * 8];

  const uint32_t m0 = blockIdx.x * 64u;
  const uint32_t k0 = blockIdx.y * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 1;  // 0..3 (16 rows each)
  const uint32_t wn = wid & 1u;  // 0..1 (32 cols each)
  const uint32_t g = lane >> 2;  // 0..7
  const uint32_t t = lane & 3u;  // 0..3
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;

  const uint32_t k_blocks = K >> 5;
  const uint32_t num_nb = (N + 63u) >> 6;
  const uint32_t rw = tid >> 2;      // 0..63 (N row inside tile)
  const uint32_t c16_w = tid & 3u;   // 0..3 (16 consecutive K cols inside single UE8M0 block-32)
  const uint32_t gk_w = k0 + c16_w * 16u;
  const uint32_t k32_w = gk_w >> 5;
  const bool k_w_ok = (gk_w < K);

  float acc[4][4];
#pragma unroll
  for (int ki = 0; ki < 4; ++ki) {
    acc[ki][0] = 0.0f;
    acc[ki][1] = 0.0f;
    acc[ki][2] = 0.0f;
    acc[ki][3] = 0.0f;
  }

  auto issue_a = [&](int buf, uint32_t n_off) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 256u;
      const uint32_t r = idx >> 3;
      const uint32_t c8 = idx & 7u;
      const uint32_t gm = m0 + r;
      const uint32_t gn = n_off + c8 * 8u;
      const bool va = (gm < M) && (gn < N);
      const void* pa = va ? (dY + static_cast<uint64_t>(gm) * N + gn) : dY;
      cp_async16_z(smem_u32(sA[buf] + swz64(static_cast<int>(r), static_cast<int>(c8))), pa, va);
    }
    cp_async_commit();
  };

  auto prefetch_w = [&](uint32_t n_off, uint4& w_reg, uint8_t& s_reg) {
    const uint32_t gn_w = n_off + rw;
    if (gn_w < N && k_w_ok) {
      w_reg = __ldg(reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(gn_w) * K + gk_w));
      s_reg = __ldg(sW + static_cast<uint64_t>(gn_w) * k_blocks + k32_w);
    } else {
      w_reg = make_uint4(0u, 0u, 0u, 0u);
      s_reg = 127u;
    }
  };

  auto unpack_w = [&](int buf, uint4 w_reg, uint8_t s_reg) {
    uint32_t o[8];
    unpack_e4m3x16_to_bf16x8(w_reg.x, w_reg.y, w_reg.z, w_reg.w, s_reg, o);
    const int c8_0 = static_cast<int>(c16_w * 2u);
    sB[buf][swz64(static_cast<int>(rw), c8_0)] = make_uint4(o[0], o[1], o[2], o[3]);
    sB[buf][swz64(static_cast<int>(rw), c8_0 + 1)] = make_uint4(o[4], o[5], o[6], o[7]);
  };

  uint4 w_reg = make_uint4(0u, 0u, 0u, 0u);
  uint8_t s_reg = 127u;
  if (num_nb > 0u) {
    issue_a(0, 0u);
    prefetch_w(0u, w_reg, s_reg);
    unpack_w(0, w_reg, s_reg);
    cp_async_wait<0>();
    __syncthreads();
  }

  for (uint32_t nb = 0u; nb < num_nb; ++nb) {
    const int cur = static_cast<int>(nb & 1u);
    const int nxt = cur ^ 1;
    const bool has_next = (nb + 1u < num_nb);
    if (has_next) {
      const uint32_t next_n = (nb + 1u) * 64u;
      issue_a(nxt, next_n);
      prefetch_w(next_n, w_reg, s_reg);
    }

#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      uint32_t af[4];
      const uint32_t a_row = wm * 16u + lm_r;
      const uint32_t a_c8 = static_cast<uint32_t>(ns * 2) + lm_c;
      ldmatrix_x4(af, smem_u32(sA[cur] + swz64(static_cast<int>(a_row), static_cast<int>(a_c8))));
#pragma unroll
      for (int kp16 = 0; kp16 < 2; ++kp16) {
        uint32_t bf_f[4];
        const uint32_t b_row = static_cast<uint32_t>(ns * 16) + lm_r;
        const uint32_t b_c8 = wn * 4u + static_cast<uint32_t>(kp16 * 2) + lm_c;
        ldmatrix_x4_trans(bf_f, smem_u32(sB[cur] + swz64(static_cast<int>(b_row), static_cast<int>(b_c8))));
        mma16816(acc[kp16 * 2 + 0], af, bf_f[0], bf_f[1]);
        mma16816(acc[kp16 * 2 + 1], af, bf_f[2], bf_f[3]);
      }
    }

    if (has_next) {
      unpack_w(nxt, w_reg, s_reg);
      cp_async_wait<0>();
    }
    __syncthreads();
  }

  const uint32_t mr0 = m0 + wm * 16u + g;
  const uint32_t mr1 = mr0 + 8u;
#pragma unroll
  for (int ki = 0; ki < 4; ++ki) {
    const uint32_t kc = k0 + wn * 32u + static_cast<uint32_t>(ki * 8) + 2u * t;
    if (kc + 1u < K) {
      if (mr0 < M) {
        *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr0) * K + kc) =
            pack_bf16x2(acc[ki][0], acc[ki][1]);
      }
      if (mr1 < M) {
        *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr1) * K + kc) =
            pack_bf16x2(acc[ki][2], acc[ki][3]);
      }
    }
  }
}

// Narrow-K W8A16 MXFP8 Backward NN GEMM for high SM occupancy on small M / K=2560:
//   BM=64, BK=32, BN_red=64, 4 warps (2x2 warp grid, 32x16 out/warp), 24 KiB SMEM (4 CTAs/SM!).
//   Turns 240 CTAs (1.28 waves) on ESM2-3B L=384 w_qkv/w_o/w_12 into 480 CTAs (2.55 CTAs/SM)!
__global__ void __launch_bounds__(128) esmc_mxfp8_w8a16_gemm_nn_64x32x64_kernel(
    const bf* __restrict__ dY,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sW,
    bf* __restrict__ C,
    uint32_t M,
    uint32_t K,
    uint32_t N) {
  __shared__ __align__(16) uint4 sA[2][64 * 8];
  __shared__ __align__(16) uint4 sB[2][64 * 4];

  const uint32_t m0 = blockIdx.x * 64u;
  const uint32_t k0 = blockIdx.y * 32u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 1;  // 0..1 (32 rows each)
  const uint32_t wn = wid & 1u;  // 0..1 (16 cols each)
  const uint32_t g = lane >> 2;  // 0..7
  const uint32_t t = lane & 3u;  // 0..3
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;

  const uint32_t k_blocks = K >> 5;
  const uint32_t num_nb = (N + 63u) >> 6;
  const uint32_t rw = tid >> 1;      // 0..63 (N row inside tile)
  const uint32_t c16_w = tid & 1u;   // 0..1 (16 consecutive K cols inside single UE8M0 block-32)
  const uint32_t gk_w = k0 + c16_w * 16u;
  const uint32_t k32_w = gk_w >> 5;
  const bool k_w_ok = (gk_w < K);

  float acc[2][2][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
      acc[mi][ki][0] = 0.0f;
      acc[mi][ki][1] = 0.0f;
      acc[mi][ki][2] = 0.0f;
      acc[mi][ki][3] = 0.0f;
    }
  }

  auto issue_a = [&](int buf, uint32_t n_off) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 128u;
      const uint32_t r = idx >> 3;
      const uint32_t c8 = idx & 7u;
      const uint32_t gm = m0 + r;
      const uint32_t gn = n_off + c8 * 8u;
      const bool va = (gm < M) && (gn < N);
      const void* pa = va ? (dY + static_cast<uint64_t>(gm) * N + gn) : dY;
      cp_async16_z(smem_u32(sA[buf] + swz64(static_cast<int>(r), static_cast<int>(c8))), pa, va);
    }
    cp_async_commit();
  };

  auto prefetch_w = [&](uint32_t n_off, uint4& w_reg, uint8_t& s_reg) {
    const uint32_t gn_w = n_off + rw;
    if (gn_w < N && k_w_ok) {
      w_reg = __ldg(reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(gn_w) * K + gk_w));
      s_reg = __ldg(sW + static_cast<uint64_t>(gn_w) * k_blocks + k32_w);
    } else {
      w_reg = make_uint4(0u, 0u, 0u, 0u);
      s_reg = 127u;
    }
  };

  auto unpack_w = [&](int buf, uint4 w_reg, uint8_t s_reg) {
    uint32_t o[8];
    unpack_e4m3x16_to_bf16x8(w_reg.x, w_reg.y, w_reg.z, w_reg.w, s_reg, o);
    const int c8_0 = static_cast<int>(c16_w * 2u);
    sB[buf][swz32(static_cast<int>(rw), c8_0)] = make_uint4(o[0], o[1], o[2], o[3]);
    sB[buf][swz32(static_cast<int>(rw), c8_0 + 1)] = make_uint4(o[4], o[5], o[6], o[7]);
  };

  uint4 w_reg = make_uint4(0u, 0u, 0u, 0u);
  uint8_t s_reg = 127u;
  if (num_nb > 0u) {
    issue_a(0, 0u);
    prefetch_w(0u, w_reg, s_reg);
    unpack_w(0, w_reg, s_reg);
    cp_async_wait<0>();
    __syncthreads();
  }

  for (uint32_t nb = 0u; nb < num_nb; ++nb) {
    const int cur = static_cast<int>(nb & 1u);
    const int nxt = cur ^ 1;
    const bool has_next = (nb + 1u < num_nb);
    if (has_next) {
      const uint32_t next_n = (nb + 1u) * 64u;
      issue_a(nxt, next_n);
      prefetch_w(next_n, w_reg, s_reg);
    }

#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t a_row = wm * 32u + static_cast<uint32_t>(mi * 16) + lm_r;
        const uint32_t a_c8 = static_cast<uint32_t>(ns * 2) + lm_c;
        ldmatrix_x4(af[mi], smem_u32(sA[cur] + swz64(static_cast<int>(a_row), static_cast<int>(a_c8))));
      }
      uint32_t bf_f[4];
      const uint32_t b_row = static_cast<uint32_t>(ns * 16) + lm_r;
      const uint32_t b_c8 = wn * 2u + lm_c;
      ldmatrix_x4_trans(bf_f, smem_u32(sB[cur] + swz32(static_cast<int>(b_row), static_cast<int>(b_c8))));
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        mma16816(acc[mi][0], af[mi], bf_f[0], bf_f[1]);
        mma16816(acc[mi][1], af[mi], bf_f[2], bf_f[3]);
      }
    }

    if (has_next) {
      unpack_w(nxt, w_reg, s_reg);
      cp_async_wait<0>();
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const uint32_t mr0 = m0 + wm * 32u + static_cast<uint32_t>(mi * 16) + g;
    const uint32_t mr1 = mr0 + 8u;
#pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
      const uint32_t kc = k0 + wn * 16u + static_cast<uint32_t>(ki * 8) + 2u * t;
      if (kc + 1u < K) {
        if (mr0 < M) {
          *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr0) * K + kc) =
              pack_bf16x2(acc[mi][ki][0], acc[mi][ki][1]);
        }
        if (mr1 < M) {
          *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr1) * K + kc) =
              pack_bf16x2(acc[mi][ki][2], acc[mi][ki][3]);
        }
      }
    }
  }
}

inline void launch_esmc_mxfp8_w8a16_gemm_nn(
    const bf* dY, const uint8_t* W, const uint8_t* sW,
    bf* C, uint32_t M, uint32_t K, uint32_t N,
    cudaStream_t stream) noexcept {
  const uint32_t gm64 = (M + 63u) >> 6;
  const uint32_t gk64 = (K + 63u) >> 6;
  const uint64_t c64 = static_cast<uint64_t>(gm64) * gk64;
  // Saturate 188 SMs on Blackwell when 64x64 tiles leave a 1.28-wave tail or underfill.
  if (c64 < 188ULL || (c64 > 188ULL && c64 < 280ULL)) {
    const dim3 g32(gm64, (K + 31u) >> 5);
    esmc_mxfp8_w8a16_gemm_nn_64x32x64_kernel<<<g32, 128, 0, stream>>>(
        dY, W, sW, C, M, K, N);
    return;
  }
  esmc_mxfp8_w8a16_gemm_nn_64x64x64_kernel<<<dim3(gm64, gk64), 256, 0, stream>>>(
      dY, W, sW, C, M, K, N);
}

// Blackwell sm_120a Hardware Block-Scaled MXFP8 GEMM:
//   C[M, N] (BF16) = X_e4m3[M_pad, K] @ W_e4m3[N, K]^T with UE8M0 block-32 scales.
//   BM=64, BN=64, BK=64, 4 warps (2x2 warp grid, 32x32 output/warp), 16.5 KiB SMEM (< 49 KiB cliff!).
__global__ void __launch_bounds__(128) esmc_mxfp8_gemm_nt_sm120a_kernel(
    const uint8_t* __restrict__ X,
    const uint8_t* __restrict__ sX,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sW,
    bf* __restrict__ C,
    uint32_t M,
    uint32_t M_pad,
    uint32_t N,
    uint32_t K) {
  __shared__ __align__(16) uint4 sA[2][64 * 4];
  __shared__ __align__(16) uint4 sB[2][64 * 4];
  __shared__ uint8_t sSA[2][64 * 2];
  __shared__ uint8_t sSB[2][64 * 2];

  const uint32_t m0 = blockIdx.x * 64u;
  const uint32_t n0 = blockIdx.y * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 1;  // 0..1
  const uint32_t wn = wid & 1u;  // 0..1
  const uint32_t g = lane >> 2;  // 0..7
  const uint32_t t = lane & 3u;  // 0..3
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;
  const uint32_t lm_bn = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t lm_bk = (lane >> 3) & 1u;

  const uint32_t n_k32 = K >> 5;
  const uint32_t num_kb = (K + 63u) >> 6;

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  auto issue_load = [&](int buf, uint32_t k_off) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + it * 128u;
      const uint32_t r = idx >> 2;
      const uint32_t cc = idx & 3u;
      const uint32_t gm = m0 + r;
      const uint32_t gn = n0 + r;
      const uint32_t gk = k_off + cc * 16u;
      const bool k_ok = (gk < K);
      const uint32_t sw = static_cast<uint32_t>(swz_e4m3_64(static_cast<int>(r), static_cast<int>(cc)));
      const bool va = (gm < M_pad) && k_ok;
      const bool vb = (gn < N) && k_ok;
      const void* pa = va ? (X + static_cast<uint64_t>(gm) * K + gk) : X;
      const void* pb = vb ? (W + static_cast<uint64_t>(gn) * K + gk) : W;
      cp_async16_z(smem_u32(sA[buf] + sw), pa, va);
      cp_async16_z(smem_u32(sB[buf] + sw), pb, vb);
    }
    const uint32_t r_s = tid & 63u;
    const uint32_t ks = tid >> 6;  // 0 or 1
    const uint32_t k32 = (k_off >> 5) + ks;
    const uint32_t gm_s = m0 + r_s;
    const uint32_t gn_s = n0 + r_s;
    sSA[buf][r_s * 2u + ks] =
        (gm_s < M_pad && k32 < n_k32) ? __ldg(sX + static_cast<uint64_t>(gm_s) * n_k32 + k32) : 127u;
    sSB[buf][r_s * 2u + ks] =
        (gn_s < N && k32 < n_k32) ? __ldg(sW + static_cast<uint64_t>(gn_s) * n_k32 + k32) : 127u;
    cp_async_commit();
  };

  if (num_kb > 0u) issue_load(0, 0u);

  for (uint32_t kb = 0u; kb < num_kb; ++kb) {
    const int cur = static_cast<int>(kb & 1u);
    const int nxt = cur ^ 1;
    if (kb + 1u < num_kb) {
      issue_load(nxt, (kb + 1u) * 64u);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t row = wm * 32u + static_cast<uint32_t>(mi * 16) + lm_r;
        const uint32_t ck = static_cast<uint32_t>(ks * 2) + lm_c;
        ldmatrix_x4(af[mi], smem_u32(sA[cur] + swz_e4m3_64(static_cast<int>(row), static_cast<int>(ck))));
      }
      uint32_t sfa[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r_lo = wm * 32u + static_cast<uint32_t>(mi * 16) + g;
        sfa[mi] = pack_sfa_1x(
            sSA[cur][r_lo * 2u + static_cast<uint32_t>(ks)],
            sSA[cur][(r_lo + 8u) * 2u + static_cast<uint32_t>(ks)],
            static_cast<int>(t));
      }
#pragma unroll
      for (int np16 = 0; np16 < 2; ++np16) {
        uint32_t bf_f[4];
        const uint32_t nrow = wn * 32u + static_cast<uint32_t>(np16 * 16) + lm_bn;
        const uint32_t ck = static_cast<uint32_t>(ks * 2) + lm_bk;
        ldmatrix_x4(bf_f, smem_u32(sB[cur] + swz_e4m3_64(static_cast<int>(nrow), static_cast<int>(ck))));
        const uint32_t n_s0 = wn * 32u + static_cast<uint32_t>(np16 * 16) + g;
        const uint32_t sfb0 = pack_sfb_1x(sSB[cur][n_s0 * 2u + static_cast<uint32_t>(ks)]);
        const uint32_t sfb1 = pack_sfb_1x(sSB[cur][(n_s0 + 8u) * 2u + static_cast<uint32_t>(ks)]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma16832_mxfp8_ue8m0(acc[mi][np16 * 2 + 0], af[mi], bf_f[0], bf_f[1], sfa[mi], sfb0);
          mma16832_mxfp8_ue8m0(acc[mi][np16 * 2 + 1], af[mi], bf_f[2], bf_f[3], sfa[mi], sfb1);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const uint32_t mr0 = m0 + wm * 32u + static_cast<uint32_t>(mi * 16) + g;
    const uint32_t mr1 = mr0 + 8u;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const uint32_t nc = n0 + wn * 32u + static_cast<uint32_t>(ni * 8) + 2u * t;
      if (nc + 1u < N) {
        if (mr0 < M) {
          *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr0) * N + nc) =
              pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
        }
        if (mr1 < M) {
          *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr1) * N + nc) =
              pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
        }
      }
    }
  }
}

// Higher-intensity Blackwell sm_120a Hardware Block-Scaled MXFP8 GEMM:
//   BM=128, BN=128, BK=64, 8 warps (4x2 warp grid, 32x64 output/warp), 33 KiB SMEM (2 CTAs/SM!).
//   4x arithmetic intensity, 2x fewer weight reads, 8x more MMAs/barrier vs 64x64x64.
//   L2-friendly grid: blockIdx.x = m_tile, blockIdx.y = n_tile (shares W panel across M-tiles!).
__global__ void __launch_bounds__(256) esmc_mxfp8_gemm_nt_128x128x64_sm120a_kernel(
    const uint8_t* __restrict__ X,
    const uint8_t* __restrict__ sX,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sW,
    bf* __restrict__ C,
    uint32_t M,
    uint32_t M_pad,
    uint32_t N,
    uint32_t K) {
  __shared__ __align__(16) uint4 sA[2][128 * 4];
  __shared__ __align__(16) uint4 sB[2][128 * 4];
  __shared__ uint8_t sSA[2][128 * 2];
  __shared__ uint8_t sSB[2][128 * 2];

  const uint32_t m0 = blockIdx.x * 128u;
  const uint32_t n0 = blockIdx.y * 128u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 1;  // 0..3 (32 rows each)
  const uint32_t wn = wid & 1u;  // 0..1 (64 cols each)
  const uint32_t g = lane >> 2;  // 0..7
  const uint32_t t = lane & 3u;  // 0..3
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;
  const uint32_t lm_bn = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t lm_bk = (lane >> 3) & 1u;

  const uint32_t n_k32 = K >> 5;
  const uint32_t num_kb = (K + 63u) >> 6;

  float acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  auto issue_load = [&](int buf, uint32_t k_off) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 256u;
      const uint32_t r = idx >> 2;
      const uint32_t cc = idx & 3u;
      const uint32_t gm = m0 + r;
      const uint32_t gn = n0 + r;
      const uint32_t gk = k_off + cc * 16u;
      const bool k_ok = (gk < K);
      const uint32_t sw = static_cast<uint32_t>(swz_e4m3_64(static_cast<int>(r), static_cast<int>(cc)));
      const bool va = (gm < M_pad) && k_ok;
      const bool vb = (gn < N) && k_ok;
      const void* pa = va ? (X + static_cast<uint64_t>(gm) * K + gk) : X;
      const void* pb = vb ? (W + static_cast<uint64_t>(gn) * K + gk) : W;
      cp_async16_z(smem_u32(sA[buf] + sw), pa, va);
      cp_async16_z(smem_u32(sB[buf] + sw), pb, vb);
    }
    const uint32_t r_s = tid & 127u;
    const uint32_t ks = tid >> 7;  // 0 or 1
    const uint32_t k32 = (k_off >> 5) + ks;
    const uint32_t gm_s = m0 + r_s;
    const uint32_t gn_s = n0 + r_s;
    sSA[buf][r_s * 2u + ks] =
        (gm_s < M_pad && k32 < n_k32) ? __ldg(sX + static_cast<uint64_t>(gm_s) * n_k32 + k32) : 127u;
    sSB[buf][r_s * 2u + ks] =
        (gn_s < N && k32 < n_k32) ? __ldg(sW + static_cast<uint64_t>(gn_s) * n_k32 + k32) : 127u;
    cp_async_commit();
  };

  if (num_kb > 0u) issue_load(0, 0u);

  for (uint32_t kb = 0u; kb < num_kb; ++kb) {
    const int cur = static_cast<int>(kb & 1u);
    const int nxt = cur ^ 1;
    if (kb + 1u < num_kb) {
      issue_load(nxt, (kb + 1u) * 64u);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t row = wm * 32u + static_cast<uint32_t>(mi * 16) + lm_r;
        const uint32_t ck = static_cast<uint32_t>(ks * 2) + lm_c;
        ldmatrix_x4(af[mi], smem_u32(sA[cur] + swz_e4m3_64(static_cast<int>(row), static_cast<int>(ck))));
      }
      uint32_t sfa[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r_lo = wm * 32u + static_cast<uint32_t>(mi * 16) + g;
        sfa[mi] = pack_sfa_1x(
            sSA[cur][r_lo * 2u + static_cast<uint32_t>(ks)],
            sSA[cur][(r_lo + 8u) * 2u + static_cast<uint32_t>(ks)],
            static_cast<int>(t));
      }
#pragma unroll
      for (int np16 = 0; np16 < 4; ++np16) {
        uint32_t bf_f[4];
        const uint32_t nrow = wn * 64u + static_cast<uint32_t>(np16 * 16) + lm_bn;
        const uint32_t ck = static_cast<uint32_t>(ks * 2) + lm_bk;
        ldmatrix_x4(bf_f, smem_u32(sB[cur] + swz_e4m3_64(static_cast<int>(nrow), static_cast<int>(ck))));
        const uint32_t n_s0 = wn * 64u + static_cast<uint32_t>(np16 * 16) + g;
        const uint32_t sfb0 = pack_sfb_1x(sSB[cur][n_s0 * 2u + static_cast<uint32_t>(ks)]);
        const uint32_t sfb1 = pack_sfb_1x(sSB[cur][(n_s0 + 8u) * 2u + static_cast<uint32_t>(ks)]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma16832_mxfp8_ue8m0(acc[mi][np16 * 2 + 0], af[mi], bf_f[0], bf_f[1], sfa[mi], sfb0);
          mma16832_mxfp8_ue8m0(acc[mi][np16 * 2 + 1], af[mi], bf_f[2], bf_f[3], sfa[mi], sfb1);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const uint32_t mr0 = m0 + wm * 32u + static_cast<uint32_t>(mi * 16) + g;
    const uint32_t mr1 = mr0 + 8u;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const uint32_t nc = n0 + wn * 64u + static_cast<uint32_t>(ni * 8) + 2u * t;
      if (nc + 1u < N) {
        if (mr0 < M) {
          *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr0) * N + nc) =
              pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
        }
        if (mr1 < M) {
          *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr1) * N + nc) =
              pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
        }
      }
    }
  }
}

// Deeper-K Blackwell sm_120a Hardware Block-Scaled MXFP8 GEMM (for smaller N like w_o/w_3):
//   BM=64, BN=64, BK=128, 4 warps (2x2 warp grid), 33 KiB SMEM (2 CTAs/SM!),
//   2x fewer barriers & deeper cp.async batching; requires K % 128 == 0.
__global__ void __launch_bounds__(128) esmc_mxfp8_gemm_nt_64x64x128_sm120a_kernel(
    const uint8_t* __restrict__ X,
    const uint8_t* __restrict__ sX,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sW,
    bf* __restrict__ C,
    uint32_t M,
    uint32_t M_pad,
    uint32_t N,
    uint32_t K) {
  __shared__ __align__(16) uint4 sA[2][64 * 8];
  __shared__ __align__(16) uint4 sB[2][64 * 8];
  __shared__ uint8_t sSA[2][64 * 4];
  __shared__ uint8_t sSB[2][64 * 4];

  const uint32_t m0 = blockIdx.x * 64u;
  const uint32_t n0 = blockIdx.y * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 1;  // 0..1
  const uint32_t wn = wid & 1u;  // 0..1
  const uint32_t g = lane >> 2;  // 0..7
  const uint32_t t = lane & 3u;  // 0..3
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;
  const uint32_t lm_bn = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t lm_bk = (lane >> 3) & 1u;

  const uint32_t n_k32 = K >> 5;
  const uint32_t num_kb = K >> 7;

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  auto issue_load = [&](int buf, uint32_t k_off) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 128u;
      const uint32_t r = idx >> 3;
      const uint32_t cc = idx & 7u;
      const uint32_t gm = m0 + r;
      const uint32_t gn = n0 + r;
      const uint32_t gk = k_off + cc * 16u;
      const uint32_t sw = static_cast<uint32_t>(swz_e4m3_128(static_cast<int>(r), static_cast<int>(cc)));
      const bool va = (gm < M_pad);
      const bool vb = (gn < N);
      cp_async16_z(smem_u32(sA[buf] + sw), va ? (X + static_cast<uint64_t>(gm) * K + gk) : X, va);
      cp_async16_z(smem_u32(sB[buf] + sw), vb ? (W + static_cast<uint64_t>(gn) * K + gk) : W, vb);
    }
    const uint32_t r_s = tid & 63u;
    const uint32_t half = tid >> 6;  // 0 or 1 (loads 2 consecutive scale bytes per row)
    const uint32_t k32_0 = (k_off >> 5) + half * 2u;
    const uint32_t gm_s = m0 + r_s;
    const uint32_t gn_s = n0 + r_s;
    if (gm_s < M_pad) {
      sSA[buf][r_s * 4u + half * 2u + 0u] = __ldg(sX + static_cast<uint64_t>(gm_s) * n_k32 + k32_0 + 0u);
      sSA[buf][r_s * 4u + half * 2u + 1u] = __ldg(sX + static_cast<uint64_t>(gm_s) * n_k32 + k32_0 + 1u);
    } else {
      sSA[buf][r_s * 4u + half * 2u + 0u] = 127u;
      sSA[buf][r_s * 4u + half * 2u + 1u] = 127u;
    }
    if (gn_s < N) {
      sSB[buf][r_s * 4u + half * 2u + 0u] = __ldg(sW + static_cast<uint64_t>(gn_s) * n_k32 + k32_0 + 0u);
      sSB[buf][r_s * 4u + half * 2u + 1u] = __ldg(sW + static_cast<uint64_t>(gn_s) * n_k32 + k32_0 + 1u);
    } else {
      sSB[buf][r_s * 4u + half * 2u + 0u] = 127u;
      sSB[buf][r_s * 4u + half * 2u + 1u] = 127u;
    }
    cp_async_commit();
  };

  if (num_kb > 0u) issue_load(0, 0u);

  for (uint32_t kb = 0u; kb < num_kb; ++kb) {
    const int cur = static_cast<int>(kb & 1u);
    const int nxt = cur ^ 1;
    if (kb + 1u < num_kb) {
      issue_load(nxt, (kb + 1u) * 128u);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t row = wm * 32u + static_cast<uint32_t>(mi * 16) + lm_r;
        const uint32_t ck = static_cast<uint32_t>(ks * 2) + lm_c;
        ldmatrix_x4(af[mi], smem_u32(sA[cur] + swz_e4m3_128(static_cast<int>(row), static_cast<int>(ck))));
      }
      uint32_t sfa[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r_lo = wm * 32u + static_cast<uint32_t>(mi * 16) + g;
        sfa[mi] = pack_sfa_1x(
            sSA[cur][r_lo * 4u + static_cast<uint32_t>(ks)],
            sSA[cur][(r_lo + 8u) * 4u + static_cast<uint32_t>(ks)],
            static_cast<int>(t));
      }
#pragma unroll
      for (int np16 = 0; np16 < 2; ++np16) {
        uint32_t bf_f[4];
        const uint32_t nrow = wn * 32u + static_cast<uint32_t>(np16 * 16) + lm_bn;
        const uint32_t ck = static_cast<uint32_t>(ks * 2) + lm_bk;
        ldmatrix_x4(bf_f, smem_u32(sB[cur] + swz_e4m3_128(static_cast<int>(nrow), static_cast<int>(ck))));
        const uint32_t n_s0 = wn * 32u + static_cast<uint32_t>(np16 * 16) + g;
        const uint32_t sfb0 = pack_sfb_1x(sSB[cur][n_s0 * 4u + static_cast<uint32_t>(ks)]);
        const uint32_t sfb1 = pack_sfb_1x(sSB[cur][(n_s0 + 8u) * 4u + static_cast<uint32_t>(ks)]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma16832_mxfp8_ue8m0(acc[mi][np16 * 2 + 0], af[mi], bf_f[0], bf_f[1], sfa[mi], sfb0);
          mma16832_mxfp8_ue8m0(acc[mi][np16 * 2 + 1], af[mi], bf_f[2], bf_f[3], sfa[mi], sfb1);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const uint32_t mr0 = m0 + wm * 32u + static_cast<uint32_t>(mi * 16) + g;
    const uint32_t mr1 = mr0 + 8u;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const uint32_t nc = n0 + wn * 32u + static_cast<uint32_t>(ni * 8) + 2u * t;
      if (nc + 1u < N) {
        if (mr0 < M) {
          *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr0) * N + nc) =
              pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
        }
        if (mr1 < M) {
          *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr1) * N + nc) =
              pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
        }
      }
    }
  }
}

// Wave-balanced Blackwell sm_120a MXFP8 GEMM (avoids 1.28-wave tails at M=384, N=10240/7680):
//   BM=64, BN=128, BK=64, 4 warps (2x2 warp grid, 32x64 output/warp), 24.75 KiB SMEM (4 CTAs/SM!).
__global__ void __launch_bounds__(128) esmc_mxfp8_gemm_nt_64x128x64_sm120a_kernel(
    const uint8_t* __restrict__ X,
    const uint8_t* __restrict__ sX,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sW,
    bf* __restrict__ C,
    uint32_t M,
    uint32_t M_pad,
    uint32_t N,
    uint32_t K) {
  __shared__ __align__(16) uint4 sA[2][64 * 4];
  __shared__ __align__(16) uint4 sB[2][128 * 4];
  __shared__ uint8_t sSA[2][64 * 2];
  __shared__ uint8_t sSB[2][128 * 2];

  const uint32_t m0 = blockIdx.x * 64u;
  const uint32_t n0 = blockIdx.y * 128u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 1;  // 0..1 (32 rows each)
  const uint32_t wn = wid & 1u;  // 0..1 (64 cols each)
  const uint32_t g = lane >> 2;  // 0..7
  const uint32_t t = lane & 3u;  // 0..3
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;
  const uint32_t lm_bn = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t lm_bk = (lane >> 3) & 1u;

  const uint32_t n_k32 = K >> 5;
  const uint32_t num_kb = (K + 63u) >> 6;

  float acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  auto issue_load = [&](int buf, uint32_t k_off) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 128u;
      const uint32_t r = idx >> 2;
      const uint32_t cc = idx & 3u;
      const uint32_t gm = m0 + r;
      const uint32_t gk = k_off + cc * 16u;
      const bool va = (gm < M_pad) && (gk < K);
      const uint32_t sw = static_cast<uint32_t>(swz_e4m3_64(static_cast<int>(r), static_cast<int>(cc)));
      cp_async16_z(smem_u32(sA[buf] + sw), va ? (X + static_cast<uint64_t>(gm) * K + gk) : X, va);
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 128u;
      const uint32_t r = idx >> 2;
      const uint32_t cc = idx & 3u;
      const uint32_t gn = n0 + r;
      const uint32_t gk = k_off + cc * 16u;
      const bool vb = (gn < N) && (gk < K);
      const uint32_t sw = static_cast<uint32_t>(swz_e4m3_64(static_cast<int>(r), static_cast<int>(cc)));
      cp_async16_z(smem_u32(sB[buf] + sw), vb ? (W + static_cast<uint64_t>(gn) * K + gk) : W, vb);
    }
    const uint32_t ra = tid & 63u;
    const uint32_t ksa = tid >> 6;
    const uint32_t k32_a = (k_off >> 5) + ksa;
    const uint32_t gm_s = m0 + ra;
    sSA[buf][ra * 2u + ksa] =
        (gm_s < M_pad && k32_a < n_k32) ? __ldg(sX + static_cast<uint64_t>(gm_s) * n_k32 + k32_a) : 127u;
    const uint32_t gn_s = n0 + tid;
    const uint32_t k32_0 = k_off >> 5;
    if (gn_s < N) {
      sSB[buf][tid * 2u + 0u] = (k32_0 < n_k32) ? __ldg(sW + static_cast<uint64_t>(gn_s) * n_k32 + k32_0) : 127u;
      sSB[buf][tid * 2u + 1u] = (k32_0 + 1u < n_k32) ? __ldg(sW + static_cast<uint64_t>(gn_s) * n_k32 + k32_0 + 1u) : 127u;
    } else {
      sSB[buf][tid * 2u + 0u] = 127u;
      sSB[buf][tid * 2u + 1u] = 127u;
    }
    cp_async_commit();
  };

  if (num_kb > 0u) issue_load(0, 0u);

  for (uint32_t kb = 0u; kb < num_kb; ++kb) {
    const int cur = static_cast<int>(kb & 1u);
    const int nxt = cur ^ 1;
    if (kb + 1u < num_kb) {
      issue_load(nxt, (kb + 1u) * 64u);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t row = wm * 32u + static_cast<uint32_t>(mi * 16) + lm_r;
        const uint32_t ck = static_cast<uint32_t>(ks * 2) + lm_c;
        ldmatrix_x4(af[mi], smem_u32(sA[cur] + swz_e4m3_64(static_cast<int>(row), static_cast<int>(ck))));
      }
      uint32_t sfa[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r_lo = wm * 32u + static_cast<uint32_t>(mi * 16) + g;
        sfa[mi] = pack_sfa_1x(
            sSA[cur][r_lo * 2u + static_cast<uint32_t>(ks)],
            sSA[cur][(r_lo + 8u) * 2u + static_cast<uint32_t>(ks)],
            static_cast<int>(t));
      }
#pragma unroll
      for (int np16 = 0; np16 < 4; ++np16) {
        uint32_t bf_f[4];
        const uint32_t nrow = wn * 64u + static_cast<uint32_t>(np16 * 16) + lm_bn;
        const uint32_t ck = static_cast<uint32_t>(ks * 2) + lm_bk;
        ldmatrix_x4(bf_f, smem_u32(sB[cur] + swz_e4m3_64(static_cast<int>(nrow), static_cast<int>(ck))));
        const uint32_t n_s0 = wn * 64u + static_cast<uint32_t>(np16 * 16) + g;
        const uint32_t sfb0 = pack_sfb_1x(sSB[cur][n_s0 * 2u + static_cast<uint32_t>(ks)]);
        const uint32_t sfb1 = pack_sfb_1x(sSB[cur][(n_s0 + 8u) * 2u + static_cast<uint32_t>(ks)]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma16832_mxfp8_ue8m0(acc[mi][np16 * 2 + 0], af[mi], bf_f[0], bf_f[1], sfa[mi], sfb0);
          mma16832_mxfp8_ue8m0(acc[mi][np16 * 2 + 1], af[mi], bf_f[2], bf_f[3], sfa[mi], sfb1);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const uint32_t mr0 = m0 + wm * 32u + static_cast<uint32_t>(mi * 16) + g;
    const uint32_t mr1 = mr0 + 8u;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const uint32_t nc = n0 + wn * 64u + static_cast<uint32_t>(ni * 8) + 2u * t;
      if (nc + 1u < N) {
        if (mr0 < M) {
          *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr0) * N + nc) =
              pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
        }
        if (mr1 < M) {
          *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr1) * N + nc) =
              pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
        }
      }
    }
  }
}

// High-occupancy small-M/small-N Blackwell sm_120a MXFP8 GEMM (fixes wave starvation on w_o/w_3):
//   BM=64, BN=32, BK=128, 4 warps (2x2 warp grid, 32x16 output/warp), 24.75 KiB SMEM (4 CTAs/SM!).
//   Requires K % 128 == 0; splits N (where A stays L2-resident) to double CTA count.
__global__ void __launch_bounds__(128) esmc_mxfp8_gemm_nt_64x32x128_sm120a_kernel(
    const uint8_t* __restrict__ X,
    const uint8_t* __restrict__ sX,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sW,
    bf* __restrict__ C,
    uint32_t M,
    uint32_t M_pad,
    uint32_t N,
    uint32_t K) {
  __shared__ __align__(16) uint4 sA[2][64 * 8];
  __shared__ __align__(16) uint4 sB[2][32 * 8];
  __shared__ uint8_t sSA[2][64 * 4];
  __shared__ uint8_t sSB[2][32 * 4];

  const uint32_t m0 = blockIdx.x * 64u;
  const uint32_t n0 = blockIdx.y * 32u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 1;  // 0..1 (32 rows each)
  const uint32_t wn = wid & 1u;  // 0..1 (16 cols each)
  const uint32_t g = lane >> 2;  // 0..7
  const uint32_t t = lane & 3u;  // 0..3
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;
  const uint32_t lm_bn = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t lm_bk = (lane >> 3) & 1u;

  const uint32_t n_k32 = K >> 5;
  const uint32_t num_kb = K >> 7;

  float acc[2][2][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  auto issue_load = [&](int buf, uint32_t k_off) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 128u;
      const uint32_t r = idx >> 3;
      const uint32_t cc = idx & 7u;
      const uint32_t gm = m0 + r;
      const uint32_t gk = k_off + cc * 16u;
      const uint32_t sw = static_cast<uint32_t>(swz_e4m3_128(static_cast<int>(r), static_cast<int>(cc)));
      const bool va = (gm < M_pad);
      cp_async16_z(smem_u32(sA[buf] + sw), va ? (X + static_cast<uint64_t>(gm) * K + gk) : X, va);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 128u;
      const uint32_t r = idx >> 3;
      const uint32_t cc = idx & 7u;
      const uint32_t gn = n0 + r;
      const uint32_t gk = k_off + cc * 16u;
      const uint32_t sw = static_cast<uint32_t>(swz_e4m3_128(static_cast<int>(r), static_cast<int>(cc)));
      const bool vb = (gn < N);
      cp_async16_z(smem_u32(sB[buf] + sw), vb ? (W + static_cast<uint64_t>(gn) * K + gk) : W, vb);
    }
    const uint32_t ra = tid & 63u;
    const uint32_t half = tid >> 6;
    const uint32_t k32_0 = (k_off >> 5) + half * 2u;
    const uint32_t gm_s = m0 + ra;
    if (gm_s < M_pad) {
      sSA[buf][ra * 4u + half * 2u + 0u] = __ldg(sX + static_cast<uint64_t>(gm_s) * n_k32 + k32_0 + 0u);
      sSA[buf][ra * 4u + half * 2u + 1u] = __ldg(sX + static_cast<uint64_t>(gm_s) * n_k32 + k32_0 + 1u);
    } else {
      sSA[buf][ra * 4u + half * 2u + 0u] = 127u;
      sSA[buf][ra * 4u + half * 2u + 1u] = 127u;
    }
    const uint32_t rb = tid & 31u;
    const uint32_t ks_b = tid >> 5;  // 0..3
    const uint32_t gn_s = n0 + rb;
    sSB[buf][rb * 4u + ks_b] =
        (gn_s < N) ? __ldg(sW + static_cast<uint64_t>(gn_s) * n_k32 + (k_off >> 5) + ks_b) : 127u;
    cp_async_commit();
  };

  if (num_kb > 0u) issue_load(0, 0u);

  for (uint32_t kb = 0u; kb < num_kb; ++kb) {
    const int cur = static_cast<int>(kb & 1u);
    const int nxt = cur ^ 1;
    if (kb + 1u < num_kb) {
      issue_load(nxt, (kb + 1u) * 128u);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t row = wm * 32u + static_cast<uint32_t>(mi * 16) + lm_r;
        const uint32_t ck = static_cast<uint32_t>(ks * 2) + lm_c;
        ldmatrix_x4(af[mi], smem_u32(sA[cur] + swz_e4m3_128(static_cast<int>(row), static_cast<int>(ck))));
      }
      uint32_t sfa[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r_lo = wm * 32u + static_cast<uint32_t>(mi * 16) + g;
        sfa[mi] = pack_sfa_1x(
            sSA[cur][r_lo * 4u + static_cast<uint32_t>(ks)],
            sSA[cur][(r_lo + 8u) * 4u + static_cast<uint32_t>(ks)],
            static_cast<int>(t));
      }
      uint32_t bf_f[4];
      const uint32_t nrow = wn * 16u + lm_bn;
      const uint32_t ck = static_cast<uint32_t>(ks * 2) + lm_bk;
      ldmatrix_x4(bf_f, smem_u32(sB[cur] + swz_e4m3_128(static_cast<int>(nrow), static_cast<int>(ck))));
      const uint32_t n_s0 = wn * 16u + g;
      const uint32_t sfb0 = pack_sfb_1x(sSB[cur][n_s0 * 4u + static_cast<uint32_t>(ks)]);
      const uint32_t sfb1 = pack_sfb_1x(sSB[cur][(n_s0 + 8u) * 4u + static_cast<uint32_t>(ks)]);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        mma16832_mxfp8_ue8m0(acc[mi][0], af[mi], bf_f[0], bf_f[1], sfa[mi], sfb0);
        mma16832_mxfp8_ue8m0(acc[mi][1], af[mi], bf_f[2], bf_f[3], sfa[mi], sfb1);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const uint32_t mr0 = m0 + wm * 32u + static_cast<uint32_t>(mi * 16) + g;
    const uint32_t mr1 = mr0 + 8u;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const uint32_t nc = n0 + wn * 16u + static_cast<uint32_t>(ni * 8) + 2u * t;
      if (nc + 1u < N) {
        if (mr0 < M) {
          *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr0) * N + nc) =
              pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
        }
        if (mr1 < M) {
          *reinterpret_cast<uint32_t*>(C + static_cast<uint64_t>(mr1) * N + nc) =
              pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
        }
      }
    }
  }
}

inline void launch_esmc_mxfp8_gemm_nt(
    const uint8_t* X, const uint8_t* sX, const uint8_t* W, const uint8_t* sW,
    bf* C, uint32_t M, uint32_t M_pad, uint32_t N, uint32_t K,
    cudaStream_t stream) noexcept {
  const uint32_t gm128 = (M_pad + 127u) >> 7;
  const uint32_t gn128 = (N + 127u) >> 7;
  const uint64_t g128 = static_cast<uint64_t>(gm128) * gn128;
  // Eliminate 1.28-wave tails (e.g. M=384, N=10240 -> 240 CTAs on 188 SMs) via 64x128x64 (480 CTAs).
  if (g128 > 188ULL && g128 < 300ULL && ((M_pad & 63u) == 0u || M_pad >= 192u)) {
    const dim3 g64x128((M_pad + 63u) >> 6, gn128);
    esmc_mxfp8_gemm_nt_64x128x64_sm120a_kernel<<<g64x128, 128, 0, stream>>>(
        X, sX, W, sW, C, M, M_pad, N, K);
    return;
  }
  if (static_cast<uint64_t>(gm128) * gn128 >= 160ULL) {
    esmc_mxfp8_gemm_nt_128x128x64_sm120a_kernel<<<dim3(gm128, gn128), 256, 0, stream>>>(
        X, sX, W, sW, C, M, M_pad, N, K);
    return;
  }
  const uint32_t gm64 = (M_pad + 63u) >> 6;
  const uint32_t gn64 = (N + 63u) >> 6;
  const dim3 g64(gm64, gn64);
  if ((K & 127u) == 0u) {
    const uint64_t c64 = static_cast<uint64_t>(gm64) * gn64;
    // Eliminate wave starvation / 1.28-wave tails on small-M or w_o/w_3 via 64x32x128 (2x CTAs, 4 CTAs/SM).
    if (c64 < 188ULL || (c64 > 188ULL && c64 < 280ULL)) {
      const dim3 g64x32(gm64, (N + 31u) >> 5);
      esmc_mxfp8_gemm_nt_64x32x128_sm120a_kernel<<<g64x32, 128, 0, stream>>>(
          X, sX, W, sW, C, M, M_pad, N, K);
      return;
    }
    esmc_mxfp8_gemm_nt_64x64x128_sm120a_kernel<<<g64, 128, 0, stream>>>(
        X, sX, W, sW, C, M, M_pad, N, K);
    return;
  }
  esmc_mxfp8_gemm_nt_sm120a_kernel<<<g64, 128, 0, stream>>>(
      X, sX, W, sW, C, M, M_pad, N, K);
}

// ============================================================================
// Dynamically Loaded libcublasLt Singleton (ZERO DT_NEEDED on libcublasLt!)
// ============================================================================

#if defined(__linux__)

#if defined(CUBLAS_VER_MAJOR) && \
    ((CUBLAS_VER_MAJOR > 12) || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 8))
#define AFM_ESMC_HAS_CUBLASLT_MXFP8 1
#else
#define AFM_ESMC_HAS_CUBLASLT_MXFP8 0
#endif

struct LtPlanKey {
  int dev = 0;
  uint32_t m_pad = 0;
  uint32_t n = 0;
  uint32_t k = 0;
  bool operator<(const LtPlanKey& o) const noexcept {
    if (dev != o.dev) return dev < o.dev;
    if (m_pad != o.m_pad) return m_pad < o.m_pad;
    if (n != o.n) return n < o.n;
    return k < o.k;
  }
};

struct LtFp8Plan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool valid = false;
};

struct LtMxfp8Plan {
  std::mutex exec_mu;
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool valid = false;
};

struct LtHandleSlot {
  std::mutex mu;
  cublasLtHandle_t handle = nullptr;
};

struct CublasLtDynApi {
  using FnCreate = cublasStatus_t (*)(cublasLtHandle_t*);
  using FnDestroy = cublasStatus_t (*)(cublasLtHandle_t);
  using FnGetVersion = size_t (*)();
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
  using FnMatmul = cublasStatus_t (*)(
      cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t,
      const void*, cublasLtMatrixLayout_t, const void*, const void*, cublasLtMatrixLayout_t,
      void*, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

  std::mutex load_mu;
  std::atomic<bool> loaded{false};
  void* lib = nullptr;
  FnCreate create = nullptr;
  FnDestroy destroy = nullptr;
  FnGetVersion get_version = nullptr;
  FnDescCreate desc_create = nullptr;
  FnDescDestroy desc_destroy = nullptr;
  FnDescSetAttr desc_set_attr = nullptr;
  FnLayoutCreate layout_create = nullptr;
  FnLayoutDestroy layout_destroy = nullptr;
  FnPrefCreate pref_create = nullptr;
  FnPrefDestroy pref_destroy = nullptr;
  FnPrefSetAttr pref_set_attr = nullptr;
  FnHeuristic heuristic = nullptr;
  FnMatmul matmul = nullptr;

  bool bind_from(void* handle) noexcept {
    auto sym = [&](const char* name) -> void* { return dlsym(handle, name); };
    create = reinterpret_cast<FnCreate>(sym("cublasLtCreate"));
    destroy = reinterpret_cast<FnDestroy>(sym("cublasLtDestroy"));
    get_version = reinterpret_cast<FnGetVersion>(sym("cublasLtGetVersion"));
    desc_create = reinterpret_cast<FnDescCreate>(sym("cublasLtMatmulDescCreate"));
    desc_destroy = reinterpret_cast<FnDescDestroy>(sym("cublasLtMatmulDescDestroy"));
    desc_set_attr = reinterpret_cast<FnDescSetAttr>(sym("cublasLtMatmulDescSetAttribute"));
    layout_create = reinterpret_cast<FnLayoutCreate>(sym("cublasLtMatrixLayoutCreate"));
    layout_destroy = reinterpret_cast<FnLayoutDestroy>(sym("cublasLtMatrixLayoutDestroy"));
    pref_create = reinterpret_cast<FnPrefCreate>(sym("cublasLtMatmulPreferenceCreate"));
    pref_destroy = reinterpret_cast<FnPrefDestroy>(sym("cublasLtMatmulPreferenceDestroy"));
    pref_set_attr = reinterpret_cast<FnPrefSetAttr>(sym("cublasLtMatmulPreferenceSetAttribute"));
    heuristic = reinterpret_cast<FnHeuristic>(sym("cublasLtMatmulAlgoGetHeuristic"));
    matmul = reinterpret_cast<FnMatmul>(sym("cublasLtMatmul"));
    return create && destroy && desc_create && desc_destroy && desc_set_attr &&
           layout_create && layout_destroy && pref_create && pref_destroy &&
           pref_set_attr && heuristic && matmul;
  }

  bool supports_mxfp8_vec32() const noexcept {
#if AFM_ESMC_HAS_CUBLASLT_MXFP8
    if (!loaded.load(std::memory_order_acquire)) return false;
    if (get_version != nullptr && get_version() < 12080u) return false;
    return true;
#else
    return false;
#endif
  }

  bool ensure_loaded(bool capturing) noexcept {
    if (loaded.load(std::memory_order_acquire)) return true;
    if (capturing) return false;
    std::lock_guard<std::mutex> lk(load_mu);
    if (loaded.load(std::memory_order_relaxed)) return true;
    if (bind_from(RTLD_DEFAULT)) {
      loaded.store(true, std::memory_order_release);
      return true;
    }
    static constexpr const char* kCandidates[] = {
        "libcublasLt.so.13",
        "libcublasLt.so.12",
        "libcublasLt.so",
    };
    for (const char* name : kCandidates) {
      void* h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
      if (h && bind_from(h)) {
        lib = h;
        loaded.store(true, std::memory_order_release);
        return true;
      }
    }
    return false;
  }

  cublasLtHandle_t acquire_handle(int dev, bool capturing) noexcept {
    static constexpr int kMaxDevs = 32;
    if (dev < 0 || dev >= kMaxDevs) return nullptr;
    if (!ensure_loaded(capturing)) return nullptr;
    static LtHandleSlot slots[kMaxDevs];
    static std::atomic<bool> ready[kMaxDevs]{};
    if (ready[dev].load(std::memory_order_acquire)) return slots[dev].handle;
    if (capturing) return nullptr;
    std::lock_guard<std::mutex> lk(slots[dev].mu);
    if (!slots[dev].handle) {
      if (create(&slots[dev].handle) != CUBLAS_STATUS_SUCCESS) {
        slots[dev].handle = nullptr;
        return nullptr;
      }
      ready[dev].store(true, std::memory_order_release);
    }
    return slots[dev].handle;
  }

  const LtFp8Plan* get_or_build_plan(
      cublasLtHandle_t lh, int dev, uint32_t m_pad, uint32_t n, uint32_t k, bool capturing) noexcept {
    static std::mutex plan_mu;
    static std::map<LtPlanKey, LtFp8Plan> plans;
    const LtPlanKey key{dev, m_pad, n, k};
    {
      std::lock_guard<std::mutex> lk(plan_mu);
      const auto it = plans.find(key);
      if (it != plans.end()) return it->second.valid ? &it->second : nullptr;
      if (capturing) return nullptr;
    }

    LtFp8Plan plan{};
    if (desc_create(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
      return nullptr;
    }
    const cublasOperation_t op_t = CUBLAS_OP_T;
    const cublasOperation_t op_n = CUBLAS_OP_N;
    if (desc_set_attr(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
        desc_set_attr(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) {
      (void)desc_destroy(plan.desc);
      return nullptr;
    }
#if defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR >= 12)
    const int8_t fast_accum = 0;  // Exact FP32 accumulation (strict FP32 accuracy contract).
    (void)desc_set_attr(plan.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
#endif
    // Row-major C[M_pad, N] = X[M_pad, K] @ W[N, K]^T <=> col-major C^T[N, M_pad] = W^T[K, N]^T @ X^T[K, M_pad].
    if (layout_create(&plan.a_desc, CUDA_R_8F_E4M3, k, n, static_cast<int64_t>(k)) != CUBLAS_STATUS_SUCCESS ||
        layout_create(&plan.b_desc, CUDA_R_8F_E4M3, k, m_pad, static_cast<int64_t>(k)) != CUBLAS_STATUS_SUCCESS ||
        layout_create(&plan.c_desc, CUDA_R_16BF, n, m_pad, static_cast<int64_t>(n)) != CUBLAS_STATUS_SUCCESS) {
      if (plan.a_desc) (void)layout_destroy(plan.a_desc);
      if (plan.b_desc) (void)layout_destroy(plan.b_desc);
      if (plan.c_desc) (void)layout_destroy(plan.c_desc);
      (void)desc_destroy(plan.desc);
      return nullptr;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (pref_create(&pref) != CUBLAS_STATUS_SUCCESS) {
      (void)layout_destroy(plan.a_desc);
      (void)layout_destroy(plan.b_desc);
      (void)layout_destroy(plan.c_desc);
      (void)desc_destroy(plan.desc);
      return nullptr;
    }
    const size_t max_ws = static_cast<size_t>(AFM_ESMC_CUBLAS_WS_BYTES);
    (void)pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

    cublasLtMatmulHeuristicResult_t results[8]{};
    int found = 0;
    const cublasStatus_t hs = heuristic(
        lh, plan.desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc, pref, 8, results, &found);
    (void)pref_destroy(pref);
    if (hs != CUBLAS_STATUS_SUCCESS || found <= 0) {
      (void)layout_destroy(plan.a_desc);
      (void)layout_destroy(plan.b_desc);
      (void)layout_destroy(plan.c_desc);
      (void)desc_destroy(plan.desc);
      return nullptr;
    }
    int chosen = -1;
    for (int i = 0; i < found; ++i) {
      if (results[i].state == CUBLAS_STATUS_SUCCESS && results[i].workspaceSize <= max_ws) {
        chosen = i;
        break;
      }
    }
    if (chosen < 0) {
      (void)layout_destroy(plan.a_desc);
      (void)layout_destroy(plan.b_desc);
      (void)layout_destroy(plan.c_desc);
      (void)desc_destroy(plan.desc);
      return nullptr;
    }
    plan.algo = results[chosen].algo;
    plan.valid = true;

    try {
      std::lock_guard<std::mutex> lk(plan_mu);
      const auto [it, inserted] = plans.emplace(key, plan);
      if (!inserted) {
        (void)layout_destroy(plan.a_desc);
        (void)layout_destroy(plan.b_desc);
        (void)layout_destroy(plan.c_desc);
        (void)desc_destroy(plan.desc);
      }
      return it->second.valid ? &it->second : nullptr;
    } catch (...) {
      (void)layout_destroy(plan.a_desc);
      (void)layout_destroy(plan.b_desc);
      (void)layout_destroy(plan.c_desc);
      (void)desc_destroy(plan.desc);
      return nullptr;
    }
  }

  LtMxfp8Plan* get_or_build_mxfp8_plan(
      cublasLtHandle_t lh, int dev, uint32_t m, uint32_t k_out, uint32_t n_red,
      const uint8_t* a_sf_hint, const uint8_t* b_sf_hint, bool capturing,
      bool cache_heuristic_failure = true) noexcept {
#if AFM_ESMC_HAS_CUBLASLT_MXFP8
    static std::mutex plan_mu;
    static std::map<LtPlanKey, LtMxfp8Plan> plans;
    const LtPlanKey key{dev, m, k_out, n_red};
    {
      std::lock_guard<std::mutex> lk(plan_mu);
      const auto it = plans.find(key);
      if (it != plans.end()) return it->second.valid ? &it->second : nullptr;
      if (capturing) return nullptr;
    }

    const bool allow_cache_invalid =
        cache_heuristic_failure && (a_sf_hint != nullptr) && (b_sf_hint != nullptr);
    auto cache_invalid = [&]() noexcept {
      if (!allow_cache_invalid) return;
      try {
        std::lock_guard<std::mutex> lk(plan_mu);
        auto [it, inserted] = plans.try_emplace(key);
        if (inserted) it->second.valid = false;
      } catch (...) {
      }
    };

    if (!supports_mxfp8_vec32()) {
      cache_invalid();
      return nullptr;
    }

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    auto cleanup = [&]() noexcept {
      if (a_desc) (void)layout_destroy(a_desc);
      if (b_desc) (void)layout_destroy(b_desc);
      if (c_desc) (void)layout_destroy(c_desc);
      if (desc) (void)desc_destroy(desc);
    };

    if (desc_create(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
      cache_invalid();
      return nullptr;
    }
    const cublasOperation_t op_t = CUBLAS_OP_T;
    const cublasOperation_t op_n = CUBLAS_OP_N;
    const int32_t scale_mode = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
    if (desc_set_attr(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
        desc_set_attr(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS ||
        desc_set_attr(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)) != CUBLAS_STATUS_SUCCESS ||
        desc_set_attr(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)) != CUBLAS_STATUS_SUCCESS) {
      cleanup();
      cache_invalid();
      return nullptr;
    }
    if (a_sf_hint) {
      (void)desc_set_attr(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf_hint, sizeof(a_sf_hint));
    }
    if (b_sf_hint) {
      (void)desc_set_attr(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf_hint, sizeof(b_sf_hint));
    }
    // Row-major dX[M, K_out] = dY[M, N_red] @ W_t[K_out, N_red]^T
    //   <=> col-major dX^T[K_out, M] = W_t_col[N_red, K_out]^T @ dY_col[N_red, M] (strict TN!).
    if (layout_create(&a_desc, CUDA_R_8F_E4M3, n_red, k_out, static_cast<int64_t>(n_red)) != CUBLAS_STATUS_SUCCESS ||
        layout_create(&b_desc, CUDA_R_8F_E4M3, n_red, m, static_cast<int64_t>(n_red)) != CUBLAS_STATUS_SUCCESS ||
        layout_create(&c_desc, CUDA_R_16BF, k_out, m, static_cast<int64_t>(k_out)) != CUBLAS_STATUS_SUCCESS) {
      cleanup();
      cache_invalid();
      return nullptr;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (pref_create(&pref) != CUBLAS_STATUS_SUCCESS) {
      cleanup();
      cache_invalid();
      return nullptr;
    }
    const size_t max_ws = static_cast<size_t>(AFM_ESMC_CUBLAS_WS_BYTES);
    (void)pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

    cublasLtMatmulHeuristicResult_t results[8]{};
    int found = 0;
    const cublasStatus_t hs = heuristic(
        lh, desc, a_desc, b_desc, c_desc, c_desc, pref, 8, results, &found);
    (void)pref_destroy(pref);
    if (hs != CUBLAS_STATUS_SUCCESS || found <= 0) {
      cleanup();
      cache_invalid();
      return nullptr;
    }
    int chosen = -1;
    for (int i = 0; i < found; ++i) {
      if (results[i].state == CUBLAS_STATUS_SUCCESS && results[i].workspaceSize <= max_ws) {
        chosen = i;
        break;
      }
    }
    if (chosen < 0) {
      cleanup();
      cache_invalid();
      return nullptr;
    }

    try {
      std::lock_guard<std::mutex> lk(plan_mu);
      auto [it, inserted] = plans.try_emplace(key);
      if (inserted) {
        it->second.desc = desc;
        it->second.a_desc = a_desc;
        it->second.b_desc = b_desc;
        it->second.c_desc = c_desc;
        it->second.algo = results[chosen].algo;
        it->second.valid = true;
      } else {
        cleanup();
      }
      return it->second.valid ? &it->second : nullptr;
    } catch (...) {
      cleanup();
      return nullptr;
    }
#else
    (void)lh; (void)dev; (void)m; (void)k_out; (void)n_red;
    (void)a_sf_hint; (void)b_sf_hint; (void)capturing; (void)cache_heuristic_failure;
    return nullptr;
#endif
  }
};

CublasLtDynApi& cublaslt_api() noexcept {
  static CublasLtDynApi api;
  return api;
}

inline int32_t esmc_cublaslt_fp8_tn(
    int dev, bool capturing, uint32_t m_pad, uint32_t n, uint32_t k,
    const uint8_t* w_e4m3, const uint8_t* x_e4m3, bf* out_bf16,
    void* ws, uint64_t ws_bytes, cudaStream_t stream) noexcept {
  auto& api = cublaslt_api();
  cublasLtHandle_t lh = api.acquire_handle(dev, capturing);
  if (!lh) return capturing ? AFM_ESMC_ERR_CAPTURE_UNSAFE : AFM_ESMC_ERR_UNSUPPORTED_ARCH;
  const LtFp8Plan* plan = api.get_or_build_plan(lh, dev, m_pad, n, k, capturing);
  if (!plan) return capturing ? AFM_ESMC_ERR_CAPTURE_UNSAFE : AFM_ESMC_ERR_CUDA;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const size_t eff_ws = static_cast<size_t>(std::min<uint64_t>(ws_bytes, AFM_ESMC_CUBLAS_WS_BYTES));
  const cublasStatus_t st = api.matmul(
      lh, plan->desc, &alpha, w_e4m3, plan->a_desc, x_e4m3, plan->b_desc,
      &beta, out_bf16, plan->c_desc, out_bf16, plan->c_desc,
      &plan->algo, ws, eff_ws, stream);
  return (st == CUBLAS_STATUS_SUCCESS) ? AFM_ESMC_OK : AFM_ESMC_ERR_CUDA;
}

inline LtMxfp8Plan* esmc_cublaslt_mxfp8_resolve_plan(
    int dev, bool capturing, uint32_t m, uint32_t k_out, uint32_t n_red,
    const uint8_t* a_sf_hint, const uint8_t* b_sf_hint,
    bool cache_heuristic_failure = true) noexcept {
#if AFM_ESMC_HAS_CUBLASLT_MXFP8
  auto& api = cublaslt_api();
  cublasLtHandle_t lh = api.acquire_handle(dev, capturing);
  if (!lh || !api.supports_mxfp8_vec32()) return nullptr;
  return api.get_or_build_mxfp8_plan(
      lh, dev, m, k_out, n_red, a_sf_hint, b_sf_hint, capturing, cache_heuristic_failure);
#else
  (void)dev; (void)capturing; (void)m; (void)k_out; (void)n_red;
  (void)a_sf_hint; (void)b_sf_hint; (void)cache_heuristic_failure;
  return nullptr;
#endif
}

inline int32_t esmc_cublaslt_mxfp8_exec_plan(
    int dev, LtMxfp8Plan* plan,
    const uint8_t* wt_e4m3, const uint8_t* wt_sf_128x4,
    const uint8_t* dy_e4m3, const uint8_t* dy_sf_128x4,
    bf* out_bf16, void* ws, uint64_t ws_bytes, cudaStream_t stream) noexcept {
#if AFM_ESMC_HAS_CUBLASLT_MXFP8
  if (!plan) return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
  auto& api = cublaslt_api();
  cublasLtHandle_t lh = api.acquire_handle(dev, /*capturing=*/true);
  if (!lh || !api.supports_mxfp8_vec32()) return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
  std::lock_guard<std::mutex> lk(plan->exec_mu);
  if (api.desc_set_attr(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wt_sf_128x4, sizeof(wt_sf_128x4)) != CUBLAS_STATUS_SUCCESS ||
      api.desc_set_attr(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dy_sf_128x4, sizeof(dy_sf_128x4)) != CUBLAS_STATUS_SUCCESS) {
    return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const size_t eff_ws = static_cast<size_t>(std::min<uint64_t>(ws_bytes, AFM_ESMC_CUBLAS_WS_BYTES));
  const cublasStatus_t st = api.matmul(
      lh, plan->desc, &alpha, wt_e4m3, plan->a_desc, dy_e4m3, plan->b_desc,
      &beta, out_bf16, plan->c_desc, out_bf16, plan->c_desc,
      &plan->algo, ws, eff_ws, stream);
  return (st == CUBLAS_STATUS_SUCCESS) ? AFM_ESMC_OK : AFM_ESMC_ERR_CUDA;
#else
  (void)dev; (void)plan;
  (void)wt_e4m3; (void)wt_sf_128x4; (void)dy_e4m3; (void)dy_sf_128x4;
  (void)out_bf16; (void)ws; (void)ws_bytes; (void)stream;
  return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
#endif
}

inline void esmc_cublaslt_prewarm_mxfp8_dgrad_shapes(
    int dev, uint32_t batch_size, uint32_t seq_len,
    uint32_t d, uint32_t ff, uint32_t ff_in,
    const uint8_t* a_sf_hint, const uint8_t* b_sf_hint) noexcept {
#if AFM_ESMC_HAS_CUBLASLT_MXFP8
  const uint64_t m64 = static_cast<uint64_t>(batch_size) * seq_len;
  if (m64 == 0ULL || m64 > 0xFFFFFFFFULL) return;
  const uint32_t m = static_cast<uint32_t>(m64);
  if ((m & 127u) != 0u || (d & 127u) != 0u || d > 0x55555555u) return;
  // Prewarm the 4 dgrad (M, K_out, N_red) shapes outside capture:
  // w_qkv (M, d, 3*d), w_o (M, d, d), w_12 (M, d, ff_in), w_3 (M, ff, d).
  (void)esmc_cublaslt_mxfp8_resolve_plan(
      dev, /*capturing=*/false, m, d, 3u * d, a_sf_hint, b_sf_hint,
      /*cache_heuristic_failure=*/false);
  (void)esmc_cublaslt_mxfp8_resolve_plan(
      dev, /*capturing=*/false, m, d, d, a_sf_hint, b_sf_hint,
      /*cache_heuristic_failure=*/false);
  if ((ff & 127u) == 0u && (ff_in & 127u) == 0u) {
    (void)esmc_cublaslt_mxfp8_resolve_plan(
        dev, /*capturing=*/false, m, d, ff_in, a_sf_hint, b_sf_hint,
        /*cache_heuristic_failure=*/false);
    (void)esmc_cublaslt_mxfp8_resolve_plan(
        dev, /*capturing=*/false, m, ff, d, a_sf_hint, b_sf_hint,
        /*cache_heuristic_failure=*/false);
  }
#else
  (void)dev; (void)batch_size; (void)seq_len; (void)d; (void)ff; (void)ff_in;
  (void)a_sf_hint; (void)b_sf_hint;
#endif
}

inline int32_t esmc_cublaslt_mxfp8_tn(
    int dev, bool capturing, uint32_t m, uint32_t k_out, uint32_t n_red,
    const uint8_t* wt_e4m3, const uint8_t* wt_sf_128x4,
    const uint8_t* dy_e4m3, const uint8_t* dy_sf_128x4,
    bf* out_bf16, void* ws, uint64_t ws_bytes, cudaStream_t stream) noexcept {
#if AFM_ESMC_HAS_CUBLASLT_MXFP8
  LtMxfp8Plan* plan = esmc_cublaslt_mxfp8_resolve_plan(
      dev, capturing, m, k_out, n_red, wt_sf_128x4, dy_sf_128x4);
  if (!plan) return capturing ? AFM_ESMC_ERR_CAPTURE_UNSAFE : AFM_ESMC_ERR_UNSUPPORTED_ARCH;
  return esmc_cublaslt_mxfp8_exec_plan(
      dev, plan, wt_e4m3, wt_sf_128x4, dy_e4m3, dy_sf_128x4,
      out_bf16, ws, ws_bytes, stream);
#else
  (void)dev; (void)capturing; (void)m; (void)k_out; (void)n_red;
  (void)wt_e4m3; (void)wt_sf_128x4; (void)dy_e4m3; (void)dy_sf_128x4;
  (void)out_bf16; (void)ws; (void)ws_bytes; (void)stream;
  return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
#endif
}

inline int32_t esmc_cublaslt_prewarm(int dev, bool capturing) noexcept {
  if (capturing) return AFM_ESMC_ERR_CAPTURE_UNSAFE;
  return cublaslt_api().acquire_handle(dev, capturing)
      ? AFM_ESMC_OK
      : AFM_ESMC_ERR_UNSUPPORTED_ARCH;
}

#else

inline int32_t esmc_cublaslt_fp8_tn(
    int, bool, uint32_t, uint32_t, uint32_t,
    const uint8_t*, const uint8_t*, bf*,
    void*, uint64_t, cudaStream_t) noexcept {
  return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
}

struct LtMxfp8Plan;

inline LtMxfp8Plan* esmc_cublaslt_mxfp8_resolve_plan(
    int, bool, uint32_t, uint32_t, uint32_t,
    const uint8_t*, const uint8_t*, bool = true) noexcept {
  return nullptr;
}

inline int32_t esmc_cublaslt_mxfp8_exec_plan(
    int, LtMxfp8Plan*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*,
    bf*, void*, uint64_t, cudaStream_t) noexcept {
  return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
}

inline void esmc_cublaslt_prewarm_mxfp8_dgrad_shapes(
    int, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const uint8_t*, const uint8_t*) noexcept {}

inline int32_t esmc_cublaslt_mxfp8_tn(
    int, bool, uint32_t, uint32_t, uint32_t,
    const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*,
    bf*, void*, uint64_t, cudaStream_t) noexcept {
  return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
}

inline int32_t esmc_cublaslt_prewarm(int, bool capturing) noexcept {
  return capturing ? AFM_ESMC_ERR_CAPTURE_UNSAFE : AFM_ESMC_ERR_UNSUPPORTED_ARCH;
}

#endif  // __linux__

// Opt-in native cuBLASLt VEC32_UE8M0 MXFP8 backward dgrad toggle & caller-owned W^T slab registry.
// Zero extra VRAM and zero runtime overhead when disabled (default OFF).
std::atomic<bool> g_native_mxfp8_bwd{false};

struct WtMxfp8LayerOffsets {
  uint64_t w_qkv_t = 0;
  uint64_t w_qkv_t_sf = 0;
  uint64_t w_o_t = 0;
  uint64_t w_o_t_sf = 0;
  uint64_t w_12_t = 0;
  uint64_t w_12_t_sf = 0;
  uint64_t w_3_t = 0;
  uint64_t w_3_t_sf = 0;
  uint64_t layer_bytes = 0;
};

inline uint64_t align256_u64(uint64_t x) noexcept {
  return (x + (AFM_ESMC_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_ESMC_ALIGN) - 1ULL);
}

inline bool compute_wt_mxfp8_offsets(
    const AfmEsmcConfig& cfg, const EsmcBlockOffsets& blk, WtMxfp8LayerOffsets* out) noexcept {
  const uint32_t d = cfg.d_model;
  const uint32_t ff = cfg.ff_hidden;
  const uint32_t ff_in = blk.act_is_gelu ? ff : (2u * ff);
  if ((d & 127u) != 0u || (ff & 127u) != 0u || (ff_in & 127u) != 0u) return false;
  uint64_t cur = 0ULL;
  auto alloc = [&](uint64_t bytes) noexcept {
    const uint64_t off = align256_u64(cur);
    cur = align256_u64(off + bytes);
    return off;
  };
  WtMxfp8LayerOffsets o{};
  o.w_qkv_t = alloc(static_cast<uint64_t>(d) * (3ULL * d));
  o.w_qkv_t_sf = alloc(esmc_mxfp8_sf_128x4_bytes(d, 3u * d));
  o.w_o_t = alloc(static_cast<uint64_t>(d) * d);
  o.w_o_t_sf = alloc(esmc_mxfp8_sf_128x4_bytes(d, d));
  o.w_12_t = alloc(static_cast<uint64_t>(d) * ff_in);
  o.w_12_t_sf = alloc(esmc_mxfp8_sf_128x4_bytes(d, ff_in));
  o.w_3_t = alloc(static_cast<uint64_t>(ff) * d);
  o.w_3_t_sf = alloc(esmc_mxfp8_sf_128x4_bytes(ff, d));
  o.layer_bytes = cur;
  if (out) *out = o;
  return true;
}

struct WtSlabEntry {
  const uint8_t* wt_buf = nullptr;
  uint64_t wt_layer_stride_bytes = 0;
};

struct WtSlabRegistry {
  std::mutex mu;
  std::map<std::pair<int, uintptr_t>, WtSlabEntry> entries;

  void set(int dev, const uint8_t* slab, const uint8_t* wt_buf, uint64_t stride) noexcept {
    try {
      std::lock_guard<std::mutex> lk(mu);
      if (!slab || !wt_buf || stride == 0ULL) {
        entries.erase(std::make_pair(dev, reinterpret_cast<uintptr_t>(slab)));
        return;
      }
      entries[std::make_pair(dev, reinterpret_cast<uintptr_t>(slab))] = WtSlabEntry{wt_buf, stride};
    } catch (...) {
    }
  }

  void erase(int dev, const uint8_t* slab) noexcept {
    std::lock_guard<std::mutex> lk(mu);
    entries.erase(std::make_pair(dev, reinterpret_cast<uintptr_t>(slab)));
  }

  bool lookup(int dev, const uint8_t* slab, WtSlabEntry* out) noexcept {
    std::lock_guard<std::mutex> lk(mu);
    const auto it = entries.find(std::make_pair(dev, reinterpret_cast<uintptr_t>(slab)));
    if (it == entries.end()) return false;
    if (out) *out = it->second;
    return true;
  }
};

WtSlabRegistry& wt_slab_registry() noexcept {
  static WtSlabRegistry reg;
  return reg;
}

inline int32_t esmc_get_device_sm_cached_tu(int dev, bool capturing, uint32_t* out_sm) noexcept {
  static constexpr int kMaxDevs = 32;
  if (!out_sm || dev < 0 || dev >= kMaxDevs) return AFM_ESMC_ERR_INVALID_ARG;
  static std::atomic<uint32_t> cached_sm[kMaxDevs]{};
  const uint32_t v = cached_sm[dev].load(std::memory_order_acquire);
  if (v != 0u) {
    *out_sm = v;
    return AFM_ESMC_OK;
  }
  if (capturing) return AFM_ESMC_ERR_CAPTURE_UNSAFE;
  int maj = 0;
  int min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return AFM_ESMC_ERR_CUDA;
  }
  if (maj <= 0 || min < 0) return AFM_ESMC_ERR_CUDA;
  const uint32_t sm = static_cast<uint32_t>(maj * 10 + min);
  cached_sm[dev].store(sm, std::memory_order_release);
  *out_sm = sm;
  return AFM_ESMC_OK;
}

inline int32_t esmc_check_mxfp8_supported(int dev, bool capturing) noexcept {
  static constexpr int kMaxDevs = 32;
  if (dev < 0 || dev >= kMaxDevs) return AFM_ESMC_ERR_INVALID_ARG;
  uint32_t dev_sm = 0u;
  const int32_t sm_rc = esmc_get_device_sm_cached_tu(dev, capturing, &dev_sm);
  if (sm_rc != AFM_ESMC_OK) return sm_rc;
  if (dev_sm < 120u) return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
  // 0 = unknown, 1 = supported, 2 = unsupported.
  static std::atomic<int> cached_kernel_ok[kMaxDevs]{};
  const int st = cached_kernel_ok[dev].load(std::memory_order_acquire);
  if (st == 1) return AFM_ESMC_OK;
  if (st == 2) return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
  if (capturing) return AFM_ESMC_ERR_CAPTURE_UNSAFE;
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, esmc_mxfp8_gemm_nt_sm120a_kernel) != cudaSuccess) {
    return AFM_ESMC_ERR_CUDA;
  }
  const bool ok = (attr.binaryVersion >= 120 || attr.ptxVersion >= 120);
  cached_kernel_ok[dev].store(ok ? 1 : 2, std::memory_order_release);
  return ok ? AFM_ESMC_OK : AFM_ESMC_ERR_UNSUPPORTED_ARCH;
}

// ============================================================================
// Utility Kernels (cast, copy, BHL<->BLD transpose)
// ============================================================================

__global__ void __launch_bounds__(256) esmc_zero_f32_kernel(
    float* __restrict__ dst, uint64_t n) {
  if (dev_aligned16(dst)) {
    const uint64_t n4 = n >> 2;
    auto* dst4 = reinterpret_cast<esmc_f4*>(dst);
    const esmc_f4 z = make_esmc_f4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         i < n4; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
      dst4[i] = z;
    }
    const uint64_t tail = n4 << 2;
    for (uint64_t i = tail + static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
      dst[i] = 0.0f;
    }
    return;
  }
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dst[i] = 0.0f;
  }
}

__global__ void __launch_bounds__(256) esmc_copy_bf16_to_f32_scaled_kernel(
    const bf* __restrict__ src, float* __restrict__ dst, float scale, uint64_t n,
    bf* __restrict__ delta_bf16_opt = nullptr, float delta_scale = 1.0f) {
  if (dev_aligned8(src) && dev_aligned16(dst) && (!delta_bf16_opt || dev_aligned8(delta_bf16_opt))) {
    const uint64_t n4 = n >> 2;
    auto* dst4 = reinterpret_cast<esmc_f4*>(dst);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         i < n4; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
      const uint64_t base = i << 2;
      esmc_f4 v = load_bf16x4_f32(src + base);
      v.x *= scale;
      v.y *= scale;
      v.z *= scale;
      v.w *= scale;
      dst4[i] = v;
      if (delta_bf16_opt) {
        store_f32_as_bf16x4(
            delta_bf16_opt + base,
            make_esmc_f4(v.x * delta_scale, v.y * delta_scale, v.z * delta_scale, v.w * delta_scale));
      }
    }
    const uint64_t tail = n4 << 2;
    for (uint64_t i = tail + static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
      const float v = __bfloat162float(src[i]) * scale;
      dst[i] = v;
      if (delta_bf16_opt) {
        delta_bf16_opt[i] = __float2bfloat16_rn(v * delta_scale);
      }
    }
    return;
  }
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const float v = __bfloat162float(src[i]) * scale;
    dst[i] = v;
    if (delta_bf16_opt) {
      delta_bf16_opt[i] = __float2bfloat16_rn(v * delta_scale);
    }
  }
}

__global__ void __launch_bounds__(256) esmc_copy_f32_to_bf16_scaled_kernel(
    const float* __restrict__ src, bf* __restrict__ dst, float scale, uint64_t n,
    float* __restrict__ f32_dst_opt = nullptr) {
  if (dev_aligned16(src) && dev_aligned8(dst) && (!f32_dst_opt || dev_aligned16(f32_dst_opt))) {
    const uint64_t n4 = n >> 2;
    const auto* src4 = reinterpret_cast<const esmc_f4*>(src);
    auto* f32_d4 = f32_dst_opt ? reinterpret_cast<esmc_f4*>(f32_dst_opt) : nullptr;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         i < n4; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
      const esmc_f4 v = __ldg(src4 + i);
      if (f32_d4) f32_d4[i] = v;
      store_f32_as_bf16x4(
          dst + (i << 2),
          make_esmc_f4(v.x * scale, v.y * scale, v.z * scale, v.w * scale));
    }
    const uint64_t tail = n4 << 2;
    for (uint64_t i = tail + static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
      const float v = src[i];
      if (f32_dst_opt) f32_dst_opt[i] = v;
      dst[i] = __float2bfloat16_rn(v * scale);
    }
    return;
  }
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const float v = src[i];
    if (f32_dst_opt) f32_dst_opt[i] = v;
    dst[i] = __float2bfloat16_rn(v * scale);
  }
}

// Precompute [L, 64] FP32 RoPE table ONCE per esmc_fwd/esmc_bwd call:
//   cos_sin[t * 64 + lane]      = cos((t + rope_seqlen_offset) * inv_freq[lane])
//   cos_sin[t * 64 + 32 + lane] = sin((t + rope_seqlen_offset) * inv_freq[lane])
__global__ void __launch_bounds__(256) esmc_build_rope_table_kernel(
    float* __restrict__ cos_sin_out, uint32_t L, float inv_log_rope_scale,
    uint32_t rope_seqlen_offset = 0u) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t t = blockIdx.x * 8u + wid;
  if (t >= L) return;
  const float inv_freq = expf(-static_cast<float>(2u * lane) * inv_log_rope_scale);
  const float theta = static_cast<float>(t + rope_seqlen_offset) * inv_freq;
  float sin_v = 0.0f, cos_v = 1.0f;
  sincosf(theta, &sin_v, &cos_v);
  float* row = cos_sin_out + static_cast<uint64_t>(t) * 64ULL;
  row[lane] = cos_v;
  row[32u + lane] = sin_v;
}

// Vectorized uint4/float4 fast path for NO_QK_LN (ESM2-3B / ESM2-650M):
// 4 threads per head, 64 heads per block, zero SMEM, zero __syncthreads().
__global__ void __launch_bounds__(256) esmc_rope_transpose_vec_no_qkln_kernel(
    const bf* __restrict__ qkv_bf16,
    const float* __restrict__ b_qkv_opt,
    const float* __restrict__ rope_cos_sin,
    bf* __restrict__ q_out,
    bf* __restrict__ k_out,
    bf* __restrict__ v_out,
    uint32_t B, uint32_t L, uint32_t H) {
  const uint32_t M = B * L;
  const uint32_t total_heads = M * H;
  const uint32_t d = H * 64u;
  const uint32_t c4 = threadIdx.x & 3u;
  const uint32_t c_lo = c4 * 8u;
  const uint32_t c_hi = c_lo + 32u;
  const uint32_t g_tid = threadIdx.x >> 2;

  for (uint32_t h_idx = blockIdx.x * 64u + g_tid;
       h_idx < total_heads; h_idx += gridDim.x * 64u) {
    const uint32_t h = h_idx % H;
    const uint32_t tok = h_idx / H;
    const uint32_t b = tok / L;
    const uint32_t t = tok - b * L;
    const uint32_t c0 = h * 64u + c_lo;
    const uint32_t c1 = c0 + 32u;

    const bf* q_row = qkv_bf16 + static_cast<uint64_t>(tok) * (3ULL * d);
    const bf* k_row = q_row + d;
    const bf* v_row = k_row + d;

    const uint4 q0_u = __ldg(reinterpret_cast<const uint4*>(q_row + c0));
    const uint4 q1_u = __ldg(reinterpret_cast<const uint4*>(q_row + c1));
    const uint4 k0_u = __ldg(reinterpret_cast<const uint4*>(k_row + c0));
    const uint4 k1_u = __ldg(reinterpret_cast<const uint4*>(k_row + c1));
    const uint4 v0_u = __ldg(reinterpret_cast<const uint4*>(v_row + c0));
    const uint4 v1_u = __ldg(reinterpret_cast<const uint4*>(v_row + c1));
    const bf* q0p = reinterpret_cast<const bf*>(&q0_u);
    const bf* q1p = reinterpret_cast<const bf*>(&q1_u);
    const bf* k0p = reinterpret_cast<const bf*>(&k0_u);
    const bf* k1p = reinterpret_cast<const bf*>(&k1_u);

    const float* cs_row = rope_cos_sin + static_cast<uint64_t>(t) * 64ULL;
    const esmc_f4 cos_a = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + c_lo));
    const esmc_f4 cos_b = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + c_lo + 4u));
    const esmc_f4 sin_a = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + 32u + c_lo));
    const esmc_f4 sin_b = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + 32u + c_lo + 4u));
    const float cos_arr[8] = {cos_a.x, cos_a.y, cos_a.z, cos_a.w, cos_b.x, cos_b.y, cos_b.z, cos_b.w};
    const float sin_arr[8] = {sin_a.x, sin_a.y, sin_a.z, sin_a.w, sin_b.x, sin_b.y, sin_b.z, sin_b.w};

    uint4 rq0_u, rq1_u, rk0_u, rk1_u;
    bf* rq0p = reinterpret_cast<bf*>(&rq0_u);
    bf* rq1p = reinterpret_cast<bf*>(&rq1_u);
    bf* rk0p = reinterpret_cast<bf*>(&rk0_u);
    bf* rk1p = reinterpret_cast<bf*>(&rk1_u);

    if (b_qkv_opt) {
      const uint32_t vb = 2u * d;
      const esmc_f4 bq0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0));
      const esmc_f4 bq0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0 + 4u));
      const esmc_f4 bq1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1));
      const esmc_f4 bq1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1 + 4u));
      const esmc_f4 bk0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0));
      const esmc_f4 bk0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0 + 4u));
      const esmc_f4 bk1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1));
      const esmc_f4 bk1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1 + 4u));
      const esmc_f4 bv0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + vb + c0));
      const esmc_f4 bv0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + vb + c0 + 4u));
      const esmc_f4 bv1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + vb + c1));
      const esmc_f4 bv1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + vb + c1 + 4u));
      const float bq0[8] = {bq0a.x, bq0a.y, bq0a.z, bq0a.w, bq0b.x, bq0b.y, bq0b.z, bq0b.w};
      const float bq1[8] = {bq1a.x, bq1a.y, bq1a.z, bq1a.w, bq1b.x, bq1b.y, bq1b.z, bq1b.w};
      const float bk0[8] = {bk0a.x, bk0a.y, bk0a.z, bk0a.w, bk0b.x, bk0b.y, bk0b.z, bk0b.w};
      const float bk1[8] = {bk1a.x, bk1a.y, bk1a.z, bk1a.w, bk1b.x, bk1b.y, bk1b.z, bk1b.w};
      const float bv0[8] = {bv0a.x, bv0a.y, bv0a.z, bv0a.w, bv0b.x, bv0b.y, bv0b.z, bv0b.w};
      const float bv1[8] = {bv1a.x, bv1a.y, bv1a.z, bv1a.w, bv1b.x, bv1b.y, bv1b.z, bv1b.w};
      const bf* v0p = reinterpret_cast<const bf*>(&v0_u);
      const bf* v1p = reinterpret_cast<const bf*>(&v1_u);
      uint4 ov0_u, ov1_u;
      bf* ov0p = reinterpret_cast<bf*>(&ov0_u);
      bf* ov1p = reinterpret_cast<bf*>(&ov1_u);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float q0 = __bfloat162float(q0p[i]) + bq0[i];
        const float q1 = __bfloat162float(q1p[i]) + bq1[i];
        const float k0 = __bfloat162float(k0p[i]) + bk0[i];
        const float k1 = __bfloat162float(k1p[i]) + bk1[i];
        const float cv = cos_arr[i];
        const float sv = sin_arr[i];
        rq0p[i] = __float2bfloat16_rn(fmaf(q0, cv, -q1 * sv));
        rq1p[i] = __float2bfloat16_rn(fmaf(q1, cv,  q0 * sv));
        rk0p[i] = __float2bfloat16_rn(fmaf(k0, cv, -k1 * sv));
        rk1p[i] = __float2bfloat16_rn(fmaf(k1, cv,  k0 * sv));
        ov0p[i] = __float2bfloat16_rn(__bfloat162float(v0p[i]) + bv0[i]);
        ov1p[i] = __float2bfloat16_rn(__bfloat162float(v1p[i]) + bv1[i]);
      }
      const uint64_t dst_off = ((static_cast<uint64_t>(b) * H + h) * L + t) * 64ULL;
      *reinterpret_cast<uint4*>(q_out + dst_off + c_lo) = rq0_u;
      *reinterpret_cast<uint4*>(q_out + dst_off + c_hi) = rq1_u;
      *reinterpret_cast<uint4*>(k_out + dst_off + c_lo) = rk0_u;
      *reinterpret_cast<uint4*>(k_out + dst_off + c_hi) = rk1_u;
      *reinterpret_cast<uint4*>(v_out + dst_off + c_lo) = ov0_u;
      *reinterpret_cast<uint4*>(v_out + dst_off + c_hi) = ov1_u;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float q0 = __bfloat162float(q0p[i]);
        const float q1 = __bfloat162float(q1p[i]);
        const float k0 = __bfloat162float(k0p[i]);
        const float k1 = __bfloat162float(k1p[i]);
        const float cv = cos_arr[i];
        const float sv = sin_arr[i];
        rq0p[i] = __float2bfloat16_rn(fmaf(q0, cv, -q1 * sv));
        rq1p[i] = __float2bfloat16_rn(fmaf(q1, cv,  q0 * sv));
        rk0p[i] = __float2bfloat16_rn(fmaf(k0, cv, -k1 * sv));
        rk1p[i] = __float2bfloat16_rn(fmaf(k1, cv,  k0 * sv));
      }
      const uint64_t dst_off = ((static_cast<uint64_t>(b) * H + h) * L + t) * 64ULL;
      *reinterpret_cast<uint4*>(q_out + dst_off + c_lo) = rq0_u;
      *reinterpret_cast<uint4*>(q_out + dst_off + c_hi) = rq1_u;
      *reinterpret_cast<uint4*>(k_out + dst_off + c_lo) = rk0_u;
      *reinterpret_cast<uint4*>(k_out + dst_off + c_hi) = rk1_u;
      *reinterpret_cast<uint4*>(v_out + dst_off + c_lo) = v0_u;
      *reinterpret_cast<uint4*>(v_out + dst_off + c_hi) = v1_u;
    }
  }
}

__global__ void __launch_bounds__(256) esmc_rope_bwd_vec_no_qkln_kernel(
    const bf* __restrict__ dq_all,
    const bf* __restrict__ dk_all,
    const bf* __restrict__ dv_all,
    const float* __restrict__ rope_cos_sin,
    bf* __restrict__ dqkv_out,
    uint32_t B, uint32_t L, uint32_t H) {
  const uint32_t M = B * L;
  const uint32_t total_heads = M * H;
  const uint32_t d = H * 64u;
  const uint32_t c4 = threadIdx.x & 3u;
  const uint32_t c_lo = c4 * 8u;
  const uint32_t c_hi = c_lo + 32u;
  const uint32_t g_tid = threadIdx.x >> 2;

  for (uint32_t h_idx = blockIdx.x * 64u + g_tid;
       h_idx < total_heads; h_idx += gridDim.x * 64u) {
    const uint32_t h = h_idx % H;
    const uint32_t tok = h_idx / H;
    const uint32_t b = tok / L;
    const uint32_t t = tok - b * L;
    const uint32_t c0 = h * 64u + c_lo;
    const uint32_t c1 = c0 + 32u;
    const uint64_t src_off = ((static_cast<uint64_t>(b) * H + h) * L + t) * 64ULL;

    const uint4 dq0_u = __ldg(reinterpret_cast<const uint4*>(dq_all + src_off + c_lo));
    const uint4 dq1_u = __ldg(reinterpret_cast<const uint4*>(dq_all + src_off + c_hi));
    const uint4 dk0_u = __ldg(reinterpret_cast<const uint4*>(dk_all + src_off + c_lo));
    const uint4 dk1_u = __ldg(reinterpret_cast<const uint4*>(dk_all + src_off + c_hi));
    const uint4 dv0_u = __ldg(reinterpret_cast<const uint4*>(dv_all + src_off + c_lo));
    const uint4 dv1_u = __ldg(reinterpret_cast<const uint4*>(dv_all + src_off + c_hi));
    const bf* dq0p = reinterpret_cast<const bf*>(&dq0_u);
    const bf* dq1p = reinterpret_cast<const bf*>(&dq1_u);
    const bf* dk0p = reinterpret_cast<const bf*>(&dk0_u);
    const bf* dk1p = reinterpret_cast<const bf*>(&dk1_u);

    const float* cs_row = rope_cos_sin + static_cast<uint64_t>(t) * 64ULL;
    const esmc_f4 cos_a = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + c_lo));
    const esmc_f4 cos_b = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + c_lo + 4u));
    const esmc_f4 sin_a = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + 32u + c_lo));
    const esmc_f4 sin_b = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + 32u + c_lo + 4u));
    const float cos_arr[8] = {cos_a.x, cos_a.y, cos_a.z, cos_a.w, cos_b.x, cos_b.y, cos_b.z, cos_b.w};
    const float sin_arr[8] = {sin_a.x, sin_a.y, sin_a.z, sin_a.w, sin_b.x, sin_b.y, sin_b.z, sin_b.w};

    uint4 odq0_u, odq1_u, odk0_u, odk1_u;
    bf* odq0p = reinterpret_cast<bf*>(&odq0_u);
    bf* odq1p = reinterpret_cast<bf*>(&odq1_u);
    bf* odk0p = reinterpret_cast<bf*>(&odk0_u);
    bf* odk1p = reinterpret_cast<bf*>(&odk1_u);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float cv = cos_arr[i];
      const float sv = sin_arr[i];
      const float dq0 = __bfloat162float(dq0p[i]);
      const float dq1 = __bfloat162float(dq1p[i]);
      odq0p[i] = __float2bfloat16_rn(fmaf(dq0, cv,  dq1 * sv));
      odq1p[i] = __float2bfloat16_rn(fmaf(dq1, cv, -dq0 * sv));
      const float dk0 = __bfloat162float(dk0p[i]);
      const float dk1 = __bfloat162float(dk1p[i]);
      odk0p[i] = __float2bfloat16_rn(fmaf(dk0, cv,  dk1 * sv));
      odk1p[i] = __float2bfloat16_rn(fmaf(dk1, cv, -dk0 * sv));
    }

    bf* dq_row = dqkv_out + static_cast<uint64_t>(tok) * (3ULL * d);
    bf* dk_row = dq_row + d;
    bf* dv_row = dk_row + d;
    *reinterpret_cast<uint4*>(dq_row + c0) = odq0_u;
    *reinterpret_cast<uint4*>(dq_row + c1) = odq1_u;
    *reinterpret_cast<uint4*>(dk_row + c0) = odk0_u;
    *reinterpret_cast<uint4*>(dk_row + c1) = odk1_u;
    *reinterpret_cast<uint4*>(dv_row + c0) = dv0_u;
    *reinterpret_cast<uint4*>(dv_row + c1) = dv1_u;
  }
}

// ============================================================================
// Fused Kernel 1: Full-dim bias-free QK-LN + precomputed RoPE + [B,H,L,64]
// ============================================================================

__global__ void __launch_bounds__(256) esmc_qkln_rope_transpose_kernel(
    const bf* __restrict__ qkv_bf16,    // [B*L, 3*d]
    const float* __restrict__ b_qkv_opt,// optional [3*d] FP32 [q_b, k_b, v_b]
    const float* __restrict__ q_ln_w,   // [d] FP32 (bias-free, nullable iff !use_qk_ln)
    const float* __restrict__ k_ln_w,   // [d] FP32 (bias-free, nullable iff !use_qk_ln)
    const float* __restrict__ rope_cos_sin, // [L, 64] FP32 (cos[L,32], sin[L,32])
    bf* __restrict__ q_out,             // [B, H, L, 64]
    bf* __restrict__ k_out,             // [B, H, L, 64]
    bf* __restrict__ v_out,             // [B, H, L, 64]
    uint32_t B, uint32_t L, uint32_t H,
    float eps,
    uint8_t use_qk_ln) {
  __shared__ float smem[32];
  const uint32_t tok = blockIdx.x;
  const uint32_t M = B * L;
  if (tok >= M) return;

  const uint32_t b = tok / L;
  const uint32_t t = tok - b * L;
  const uint32_t d = H * 64u;
  const bf* q_row = qkv_bf16 + static_cast<uint64_t>(tok) * (3ULL * d);
  const bf* k_row = q_row + d;
  const bf* v_row = k_row + d;

  // Vectorized single-pass register-cached path for H <= 64 (covers ESMC-300M/600M/6B):
  //   4 lanes per head, uint4 (8 BF16) loads/stores, centered FP32 variance, zero HBM re-read!
  if (use_qk_ln && H <= 64u && dev_aligned16(qkv_bf16) && dev_aligned16(q_out) &&
      dev_aligned16(k_out) && dev_aligned16(v_out) && dev_aligned16(q_ln_w) &&
      dev_aligned16(k_ln_w) && (!b_qkv_opt || dev_aligned16(b_qkv_opt))) {
    const uint32_t h = threadIdx.x >> 2;
    const uint32_t c4 = threadIdx.x & 3u;
    const uint32_t c_lo = c4 * 8u;
    const uint32_t c_hi = c_lo + 32u;
    const bool active = (h < H);
    const uint32_t c0 = h * 64u + c_lo;
    const uint32_t c1 = c0 + 32u;

    uint4 q0_u{}, q1_u{}, k0_u{}, k1_u{};
    float sum_q = 0.0f, sum_k = 0.0f;
    if (active) {
      q0_u = __ldg(reinterpret_cast<const uint4*>(q_row + c0));
      q1_u = __ldg(reinterpret_cast<const uint4*>(q_row + c1));
      k0_u = __ldg(reinterpret_cast<const uint4*>(k_row + c0));
      k1_u = __ldg(reinterpret_cast<const uint4*>(k_row + c1));
      const bf* q0p = reinterpret_cast<const bf*>(&q0_u);
      const bf* q1p = reinterpret_cast<const bf*>(&q1_u);
      const bf* k0p = reinterpret_cast<const bf*>(&k0_u);
      const bf* k1p = reinterpret_cast<const bf*>(&k1_u);
      if (b_qkv_opt) {
        const esmc_f4 bq0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0));
        const esmc_f4 bq0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0 + 4u));
        const esmc_f4 bq1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1));
        const esmc_f4 bq1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1 + 4u));
        const esmc_f4 bk0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0));
        const esmc_f4 bk0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0 + 4u));
        const esmc_f4 bk1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1));
        const esmc_f4 bk1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1 + 4u));
        const float bq0[8] = {bq0a.x, bq0a.y, bq0a.z, bq0a.w, bq0b.x, bq0b.y, bq0b.z, bq0b.w};
        const float bq1[8] = {bq1a.x, bq1a.y, bq1a.z, bq1a.w, bq1b.x, bq1b.y, bq1b.z, bq1b.w};
        const float bk0[8] = {bk0a.x, bk0a.y, bk0a.z, bk0a.w, bk0b.x, bk0b.y, bk0b.z, bk0b.w};
        const float bk1[8] = {bk1a.x, bk1a.y, bk1a.z, bk1a.w, bk1b.x, bk1b.y, bk1b.z, bk1b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sum_q += (__bfloat162float(q0p[i]) + bq0[i]) + (__bfloat162float(q1p[i]) + bq1[i]);
          sum_k += (__bfloat162float(k0p[i]) + bk0[i]) + (__bfloat162float(k1p[i]) + bk1[i]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sum_q += __bfloat162float(q0p[i]) + __bfloat162float(q1p[i]);
          sum_k += __bfloat162float(k0p[i]) + __bfloat162float(k1p[i]);
        }
      }
    }
    float tot_sq, tot_sk;
    block_sum2_256(sum_q, sum_k, smem, &tot_sq, &tot_sk);
    const float inv_d = 1.0f / static_cast<float>(d);
    const float mean_q = tot_sq * inv_d;
    const float mean_k = tot_sk * inv_d;

    float var_q = 0.0f, var_k = 0.0f;
    if (active) {
      const bf* q0p = reinterpret_cast<const bf*>(&q0_u);
      const bf* q1p = reinterpret_cast<const bf*>(&q1_u);
      const bf* k0p = reinterpret_cast<const bf*>(&k0_u);
      const bf* k1p = reinterpret_cast<const bf*>(&k1_u);
      if (b_qkv_opt) {
        const esmc_f4 bq0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0));
        const esmc_f4 bq0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0 + 4u));
        const esmc_f4 bq1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1));
        const esmc_f4 bq1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1 + 4u));
        const esmc_f4 bk0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0));
        const esmc_f4 bk0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0 + 4u));
        const esmc_f4 bk1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1));
        const esmc_f4 bk1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1 + 4u));
        const float bq0[8] = {bq0a.x, bq0a.y, bq0a.z, bq0a.w, bq0b.x, bq0b.y, bq0b.z, bq0b.w};
        const float bq1[8] = {bq1a.x, bq1a.y, bq1a.z, bq1a.w, bq1b.x, bq1b.y, bq1b.z, bq1b.w};
        const float bk0[8] = {bk0a.x, bk0a.y, bk0a.z, bk0a.w, bk0b.x, bk0b.y, bk0b.z, bk0b.w};
        const float bk1[8] = {bk1a.x, bk1a.y, bk1a.z, bk1a.w, bk1b.x, bk1b.y, bk1b.z, bk1b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float dq0 = (__bfloat162float(q0p[i]) + bq0[i]) - mean_q;
          const float dq1 = (__bfloat162float(q1p[i]) + bq1[i]) - mean_q;
          const float dk0 = (__bfloat162float(k0p[i]) + bk0[i]) - mean_k;
          const float dk1 = (__bfloat162float(k1p[i]) + bk1[i]) - mean_k;
          var_q = fmaf(dq1, dq1, fmaf(dq0, dq0, var_q));
          var_k = fmaf(dk1, dk1, fmaf(dk0, dk0, var_k));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float dq0 = __bfloat162float(q0p[i]) - mean_q;
          const float dq1 = __bfloat162float(q1p[i]) - mean_q;
          const float dk0 = __bfloat162float(k0p[i]) - mean_k;
          const float dk1 = __bfloat162float(k1p[i]) - mean_k;
          var_q = fmaf(dq1, dq1, fmaf(dq0, dq0, var_q));
          var_k = fmaf(dk1, dk1, fmaf(dk0, dk0, var_k));
        }
      }
    }
    float tot_vq, tot_vk;
    block_sum2_256(var_q, var_k, smem, &tot_vq, &tot_vk);
    if (!active) return;

    const float rstd_q = rsqrtf(tot_vq * inv_d + eps);
    const float rstd_k = rsqrtf(tot_vk * inv_d + eps);
    const float* cs_row = rope_cos_sin + static_cast<uint64_t>(t) * 64ULL;
    const esmc_f4 cos_a = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + c_lo));
    const esmc_f4 cos_b = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + c_lo + 4u));
    const esmc_f4 sin_a = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + 32u + c_lo));
    const esmc_f4 sin_b = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + 32u + c_lo + 4u));
    const float cos_arr[8] = {cos_a.x, cos_a.y, cos_a.z, cos_a.w, cos_b.x, cos_b.y, cos_b.z, cos_b.w};
    const float sin_arr[8] = {sin_a.x, sin_a.y, sin_a.z, sin_a.w, sin_b.x, sin_b.y, sin_b.z, sin_b.w};
    const esmc_f4 qw0a = __ldg(reinterpret_cast<const esmc_f4*>(q_ln_w + c0));
    const esmc_f4 qw0b = __ldg(reinterpret_cast<const esmc_f4*>(q_ln_w + c0 + 4u));
    const esmc_f4 qw1a = __ldg(reinterpret_cast<const esmc_f4*>(q_ln_w + c1));
    const esmc_f4 qw1b = __ldg(reinterpret_cast<const esmc_f4*>(q_ln_w + c1 + 4u));
    const esmc_f4 kw0a = __ldg(reinterpret_cast<const esmc_f4*>(k_ln_w + c0));
    const esmc_f4 kw0b = __ldg(reinterpret_cast<const esmc_f4*>(k_ln_w + c0 + 4u));
    const esmc_f4 kw1a = __ldg(reinterpret_cast<const esmc_f4*>(k_ln_w + c1));
    const esmc_f4 kw1b = __ldg(reinterpret_cast<const esmc_f4*>(k_ln_w + c1 + 4u));
    const float qw0[8] = {qw0a.x, qw0a.y, qw0a.z, qw0a.w, qw0b.x, qw0b.y, qw0b.z, qw0b.w};
    const float qw1[8] = {qw1a.x, qw1a.y, qw1a.z, qw1a.w, qw1b.x, qw1b.y, qw1b.z, qw1b.w};
    const float kw0[8] = {kw0a.x, kw0a.y, kw0a.z, kw0a.w, kw0b.x, kw0b.y, kw0b.z, kw0b.w};
    const float kw1[8] = {kw1a.x, kw1a.y, kw1a.z, kw1a.w, kw1b.x, kw1b.y, kw1b.z, kw1b.w};

    const bf* q0p = reinterpret_cast<const bf*>(&q0_u);
    const bf* q1p = reinterpret_cast<const bf*>(&q1_u);
    const bf* k0p = reinterpret_cast<const bf*>(&k0_u);
    const bf* k1p = reinterpret_cast<const bf*>(&k1_u);
    const uint4 v0_u = __ldg(reinterpret_cast<const uint4*>(v_row + c0));
    const uint4 v1_u = __ldg(reinterpret_cast<const uint4*>(v_row + c1));
    uint4 rq0_u, rq1_u, rk0_u, rk1_u;
    bf* rq0p = reinterpret_cast<bf*>(&rq0_u);
    bf* rq1p = reinterpret_cast<bf*>(&rq1_u);
    bf* rk0p = reinterpret_cast<bf*>(&rk0_u);
    bf* rk1p = reinterpret_cast<bf*>(&rk1_u);
    const uint64_t dst_off = ((static_cast<uint64_t>(b) * H + h) * L + t) * 64ULL;

    if (b_qkv_opt) {
      const uint32_t vb = 2u * d;
      const esmc_f4 bq0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0));
      const esmc_f4 bq0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0 + 4u));
      const esmc_f4 bq1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1));
      const esmc_f4 bq1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1 + 4u));
      const esmc_f4 bk0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0));
      const esmc_f4 bk0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0 + 4u));
      const esmc_f4 bk1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1));
      const esmc_f4 bk1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1 + 4u));
      const esmc_f4 bv0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + vb + c0));
      const esmc_f4 bv0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + vb + c0 + 4u));
      const esmc_f4 bv1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + vb + c1));
      const esmc_f4 bv1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + vb + c1 + 4u));
      const float bq0[8] = {bq0a.x, bq0a.y, bq0a.z, bq0a.w, bq0b.x, bq0b.y, bq0b.z, bq0b.w};
      const float bq1[8] = {bq1a.x, bq1a.y, bq1a.z, bq1a.w, bq1b.x, bq1b.y, bq1b.z, bq1b.w};
      const float bk0[8] = {bk0a.x, bk0a.y, bk0a.z, bk0a.w, bk0b.x, bk0b.y, bk0b.z, bk0b.w};
      const float bk1[8] = {bk1a.x, bk1a.y, bk1a.z, bk1a.w, bk1b.x, bk1b.y, bk1b.z, bk1b.w};
      const float bv0[8] = {bv0a.x, bv0a.y, bv0a.z, bv0a.w, bv0b.x, bv0b.y, bv0b.z, bv0b.w};
      const float bv1[8] = {bv1a.x, bv1a.y, bv1a.z, bv1a.w, bv1b.x, bv1b.y, bv1b.z, bv1b.w};
      const bf* v0p = reinterpret_cast<const bf*>(&v0_u);
      const bf* v1p = reinterpret_cast<const bf*>(&v1_u);
      uint4 ov0_u, ov1_u;
      bf* ov0p = reinterpret_cast<bf*>(&ov0_u);
      bf* ov1p = reinterpret_cast<bf*>(&ov1_u);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float q0 = ((__bfloat162float(q0p[i]) + bq0[i]) - mean_q) * rstd_q * qw0[i];
        const float q1 = ((__bfloat162float(q1p[i]) + bq1[i]) - mean_q) * rstd_q * qw1[i];
        const float k0 = ((__bfloat162float(k0p[i]) + bk0[i]) - mean_k) * rstd_k * kw0[i];
        const float k1 = ((__bfloat162float(k1p[i]) + bk1[i]) - mean_k) * rstd_k * kw1[i];
        const float cv = cos_arr[i];
        const float sv = sin_arr[i];
        rq0p[i] = __float2bfloat16_rn(fmaf(q0, cv, -q1 * sv));
        rq1p[i] = __float2bfloat16_rn(fmaf(q1, cv,  q0 * sv));
        rk0p[i] = __float2bfloat16_rn(fmaf(k0, cv, -k1 * sv));
        rk1p[i] = __float2bfloat16_rn(fmaf(k1, cv,  k0 * sv));
        ov0p[i] = __float2bfloat16_rn(__bfloat162float(v0p[i]) + bv0[i]);
        ov1p[i] = __float2bfloat16_rn(__bfloat162float(v1p[i]) + bv1[i]);
      }
      *reinterpret_cast<uint4*>(q_out + dst_off + c_lo) = rq0_u;
      *reinterpret_cast<uint4*>(q_out + dst_off + c_hi) = rq1_u;
      *reinterpret_cast<uint4*>(k_out + dst_off + c_lo) = rk0_u;
      *reinterpret_cast<uint4*>(k_out + dst_off + c_hi) = rk1_u;
      *reinterpret_cast<uint4*>(v_out + dst_off + c_lo) = ov0_u;
      *reinterpret_cast<uint4*>(v_out + dst_off + c_hi) = ov1_u;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float q0 = (__bfloat162float(q0p[i]) - mean_q) * rstd_q * qw0[i];
        const float q1 = (__bfloat162float(q1p[i]) - mean_q) * rstd_q * qw1[i];
        const float k0 = (__bfloat162float(k0p[i]) - mean_k) * rstd_k * kw0[i];
        const float k1 = (__bfloat162float(k1p[i]) - mean_k) * rstd_k * kw1[i];
        const float cv = cos_arr[i];
        const float sv = sin_arr[i];
        rq0p[i] = __float2bfloat16_rn(fmaf(q0, cv, -q1 * sv));
        rq1p[i] = __float2bfloat16_rn(fmaf(q1, cv,  q0 * sv));
        rk0p[i] = __float2bfloat16_rn(fmaf(k0, cv, -k1 * sv));
        rk1p[i] = __float2bfloat16_rn(fmaf(k1, cv,  k0 * sv));
      }
      *reinterpret_cast<uint4*>(q_out + dst_off + c_lo) = rq0_u;
      *reinterpret_cast<uint4*>(q_out + dst_off + c_hi) = rq1_u;
      *reinterpret_cast<uint4*>(k_out + dst_off + c_lo) = rk0_u;
      *reinterpret_cast<uint4*>(k_out + dst_off + c_hi) = rk1_u;
      *reinterpret_cast<uint4*>(v_out + dst_off + c_lo) = v0_u;
      *reinterpret_cast<uint4*>(v_out + dst_off + c_hi) = v1_u;
    }
    return;
  }

  float mean_q = 0.0f, rstd_q = 1.0f;
  float mean_k = 0.0f, rstd_k = 1.0f;
  if (use_qk_ln) {
    float sum_q = 0.0f, sq_q = 0.0f;
    float sum_k = 0.0f, sq_k = 0.0f;
    for (uint32_t c = threadIdx.x; c < d; c += 256u) {
      const float qv = __bfloat162float(q_row[c]) + (b_qkv_opt ? b_qkv_opt[c] : 0.0f);
      const float kv = __bfloat162float(k_row[c]) + (b_qkv_opt ? b_qkv_opt[d + c] : 0.0f);
      sum_q += qv;
      sq_q = fmaf(qv, qv, sq_q);
      sum_k += kv;
      sq_k = fmaf(kv, kv, sq_k);
    }
    float tot_sq_q, tot_sq_k, tot_sum_q, tot_sum_k;
    block_sum4_256(sum_q, sq_q, sum_k, sq_k, smem, &tot_sum_q, &tot_sq_q, &tot_sum_k, &tot_sq_k);
    const float inv_d = 1.0f / static_cast<float>(d);
    mean_q = tot_sum_q * inv_d;
    rstd_q = rsqrtf(fmaxf(tot_sq_q * inv_d - mean_q * mean_q, 0.0f) + eps);
    mean_k = tot_sum_k * inv_d;
    rstd_k = rsqrtf(fmaxf(tot_sq_k * inv_d - mean_k * mean_k, 0.0f) + eps);
  }

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const float* cs_row = rope_cos_sin + static_cast<uint64_t>(t) * 64ULL;
  const float cos_v = cs_row[lane];
  const float sin_v = cs_row[32u + lane];

  const uint64_t bh_base = static_cast<uint64_t>(b) * H;
  for (uint32_t h = wid; h < H; h += 8u) {
    const uint32_t c0 = h * 64u + lane;
    const uint32_t c1 = c0 + 32u;

    float q0 = __bfloat162float(q_row[c0]) + (b_qkv_opt ? b_qkv_opt[c0] : 0.0f);
    float q1 = __bfloat162float(q_row[c1]) + (b_qkv_opt ? b_qkv_opt[c1] : 0.0f);
    float k0 = __bfloat162float(k_row[c0]) + (b_qkv_opt ? b_qkv_opt[d + c0] : 0.0f);
    float k1 = __bfloat162float(k_row[c1]) + (b_qkv_opt ? b_qkv_opt[d + c1] : 0.0f);
    if (use_qk_ln) {
      q0 = (q0 - mean_q) * rstd_q * q_ln_w[c0];
      q1 = (q1 - mean_q) * rstd_q * q_ln_w[c1];
      k0 = (k0 - mean_k) * rstd_k * k_ln_w[c0];
      k1 = (k1 - mean_k) * rstd_k * k_ln_w[c1];
    }
    const float rq0 = fmaf(q0, cos_v, -q1 * sin_v);
    const float rq1 = fmaf(q1, cos_v,  q0 * sin_v);
    const float rk0 = fmaf(k0, cos_v, -k1 * sin_v);
    const float rk1 = fmaf(k1, cos_v,  k0 * sin_v);

    const uint64_t dst_off = ((bh_base + h) * L + t) * 64ULL;
    q_out[dst_off + lane] = __float2bfloat16_rn(rq0);
    q_out[dst_off + lane + 32u] = __float2bfloat16_rn(rq1);
    k_out[dst_off + lane] = __float2bfloat16_rn(rk0);
    k_out[dst_off + lane + 32u] = __float2bfloat16_rn(rk1);
    if (b_qkv_opt) {
      const uint32_t vb = 2u * d;
      v_out[dst_off + lane] = __float2bfloat16_rn(__bfloat162float(v_row[c0]) + b_qkv_opt[vb + c0]);
      v_out[dst_off + lane + 32u] = __float2bfloat16_rn(__bfloat162float(v_row[c1]) + b_qkv_opt[vb + c1]);
    } else {
      v_out[dst_off + lane] = v_row[c0];
      v_out[dst_off + lane + 32u] = v_row[c1];
    }
  }
}

// ============================================================================
// Fused Kernel 2: D=64 Tensor-Core FlashAttention w/ direct sequence_id mask
//   BM=64 (4 warps x 16), BN=64, D=64, 128 threads, 33 KiB static SMEM.
// ============================================================================

__global__ void __launch_bounds__(128) esmc_chain_flash_attn_fwd_kernel(
    const bf* __restrict__ q_all,         // [B, H, L, 64]
    const bf* __restrict__ k_all,         // [B, H, L, 64]
    const bf* __restrict__ v_all,         // [B, H, L, 64]
    const void* __restrict__ seq_id,      // [B, L] int32/int64 or NULL
    bf* __restrict__ o_bhl_all,           // optional [B, H, L, 64] (T1 tape / T0 bwd recompute)
    bf* __restrict__ o_bld_all,           // optional [B, L, H*64] fused transpose epilogue
    float* __restrict__ lse_all,          // optional [B, H, L] FP32 (natural log)
    uint32_t B, uint32_t H, uint32_t L, uint8_t seq_id_kind,
    const uint8_t* __restrict__ key_mask_u8 = nullptr) {
  __shared__ __align__(16) uint4 sK[2][64 * 8];
  __shared__ __align__(16) uint4 sV[2][64 * 8];
  __shared__ int64_t s_qid[64];
  __shared__ int64_t s_kid[64];

  const uint32_t m_tile = blockIdx.x;
  const uint32_t bh = blockIdx.y;
  const uint32_t b = bh / H;
  const uint32_t h = bh - b * H;
  const uint32_t m0 = m_tile * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t group = lane >> 2;
  const uint32_t tid4 = lane & 3u;

  const uint64_t bh_off = static_cast<uint64_t>(bh) * L * 64ULL;
  const bf* Q = q_all + bh_off;
  const bf* K = k_all + bh_off;
  const bf* V = v_all + bh_off;
  bf* O_bhl = o_bhl_all ? (o_bhl_all + bh_off) : nullptr;
  bf* O_bld = o_bld_all ? (o_bld_all + (static_cast<uint64_t>(b) * L * H + h) * 64ULL) : nullptr;
  const uint64_t bld_row_stride = static_cast<uint64_t>(H) * 64ULL;
  (void)B;

  if (tid < 64u) {
    s_qid[tid] = read_q_id(seq_id, seq_id_kind, key_mask_u8, b, m0 + tid, L);
  }
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const uint32_t idx = tid + it * 128u;
    const uint32_t r = idx >> 3;
    const uint32_t c8 = idx & 7u;
    const uint32_t grow = m0 + r;
    const bool valid = (grow < L) && (read_q_id(seq_id, seq_id_kind, key_mask_u8, b, grow, L) >= 0LL);
    const void* src = valid ? (Q + static_cast<uint64_t>(grow) * 64ULL + c8 * 8u) : Q;
    cp_async16_z(smem_u32(sK[0] + swz64(static_cast<int>(r), static_cast<int>(c8))), src, valid);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t q_reg[4][4];
  const uint32_t q_r = lane & 15u;
  const uint32_t q_half = lane >> 4;
#pragma unroll
  for (int k16 = 0; k16 < 4; ++k16) {
    const uint32_t addr = smem_u32(
        sK[0] + swz64(static_cast<int>(wid * 16u + q_r), static_cast<int>(k16 * 2u + q_half)));
    ldmatrix_x4(q_reg[k16], addr);
  }
  __syncthreads();

  const int64_t qid0 = s_qid[wid * 16u + group];
  const int64_t qid1 = s_qid[wid * 16u + group + 8u];
  int64_t w_qmin = INT64_MAX, w_qmax = INT64_MIN;
  if (lane < 16u) {
    const int64_t qv = s_qid[wid * 16u + lane];
    if (qv >= 0LL) {
      w_qmin = qv;
      w_qmax = qv;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const int64_t lo = __shfl_xor_sync(0xffffffffu, w_qmin, o);
    const int64_t hi = __shfl_xor_sync(0xffffffffu, w_qmax, o);
    w_qmin = (lo < w_qmin) ? lo : w_qmin;
    w_qmax = (hi > w_qmax) ? hi : w_qmax;
  }

  float acc[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    acc[t][0] = 0.0f;
    acc[t][1] = 0.0f;
    acc[t][2] = 0.0f;
    acc[t][3] = 0.0f;
  }
  float m0_log = -INFINITY, m1_log = -INFINITY;
  float l0_sum = 0.0f, l1_sum = 0.0f;

  const uint32_t num_n_tiles = (L + 63u) >> 6;
  auto issue_load_kv = [&](int buf, uint32_t n0) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const uint32_t idx = tid + it * 128u;
      const uint32_t r = idx >> 3;
      const uint32_t c8 = idx & 7u;
      const uint32_t grow = n0 + r;
      const bool valid = (grow < L) && (read_k_id(seq_id, seq_id_kind, key_mask_u8, b, grow, L) >= 0LL);
      const uint64_t row_off = static_cast<uint64_t>(grow) * 64ULL + c8 * 8u;
      const uint32_t sw = static_cast<uint32_t>(swz64(static_cast<int>(r), static_cast<int>(c8)));
      cp_async16_z(smem_u32(sK[buf] + sw), valid ? (K + row_off) : K, valid);
      cp_async16_z(smem_u32(sV[buf] + sw), valid ? (V + row_off) : V, valid);
    }
    cp_async_commit();
  };

  if (num_n_tiles > 0u) {
    issue_load_kv(0, 0u);
  }

  for (uint32_t nt = 0u; nt < num_n_tiles; ++nt) {
    const int cur = static_cast<int>(nt & 1u);
    const int nxt = cur ^ 1;
    const uint32_t n0 = nt * 64u;
    if (nt + 1u < num_n_tiles) {
      issue_load_kv(nxt, n0 + 64u);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    if (tid < 64u) {
      s_kid[tid] = read_k_id(seq_id, seq_id_kind, key_mask_u8, b, n0 + tid, L);
    }
    __syncthreads();

    bool warp_active = (w_qmax >= 0LL);
    if (warp_active && (seq_id_kind != AFM_ESMC_SEQID_NONE || key_mask_u8 != nullptr)) {
      int64_t kmin0 = (s_kid[lane] >= 0LL) ? s_kid[lane] : INT64_MAX;
      int64_t kmax0 = (s_kid[lane] >= 0LL) ? s_kid[lane] : INT64_MIN;
      int64_t kmin1 = (s_kid[lane + 32u] >= 0LL) ? s_kid[lane + 32u] : INT64_MAX;
      int64_t kmax1 = (s_kid[lane + 32u] >= 0LL) ? s_kid[lane + 32u] : INT64_MIN;
      int64_t kmin = (kmin0 < kmin1) ? kmin0 : kmin1;
      int64_t kmax = (kmax0 > kmax1) ? kmax0 : kmax1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const int64_t lo = __shfl_xor_sync(0xffffffffu, kmin, o);
        const int64_t hi = __shfl_xor_sync(0xffffffffu, kmax, o);
        kmin = (lo < kmin) ? lo : kmin;
        kmax = (hi > kmax) ? hi : kmax;
      }
      if (kmax < 0LL || w_qmax < kmin || kmax < w_qmin) {
        warp_active = false;
      }
    }

    if (warp_active) {
      const uint32_t qr0 = m0 + wid * 16u + group;
      const uint32_t qr1 = qr0 + 8u;
#pragma unroll
      for (int n16 = 0; n16 < 4; ++n16) {
        const uint32_t j_base = n0 + static_cast<uint32_t>(n16 * 16);
        if (j_base >= L) break;

        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
          uint32_t k_frag[4];
          const uint32_t k_addr = smem_u32(
              sK[cur] + swz64(static_cast<int>(n16 * 16 + q_r),
                              static_cast<int>(k16 * 2u + q_half)));
          ldmatrix_x4(k_frag, k_addr);
          mma16816(s0, q_reg[k16], k_frag[0], k_frag[2]);
          mma16816(s1, q_reg[k16], k_frag[1], k_frag[3]);
        }

        const uint32_t c0 = static_cast<uint32_t>(n16 * 16) + 2u * tid4;
        const uint32_t c1 = c0 + 1u;
        const uint32_t c2 = c0 + 8u;
        const uint32_t c3 = c2 + 1u;
        const int64_t kid0 = s_kid[c0];
        const int64_t kid1 = s_kid[c1];
        const int64_t kid2 = s_kid[c2];
        const int64_t kid3 = s_kid[c3];

        const bool qv0 = (qr0 < L) && (qid0 >= 0LL);
        const bool qv1 = (qr1 < L) && (qid1 >= 0LL);
        const bool v00 = qv0 && (n0 + c0 < L) && (kid0 == qid0);
        const bool v01 = qv0 && (n0 + c1 < L) && (kid1 == qid0);
        const bool v02 = qv0 && (n0 + c2 < L) && (kid2 == qid0);
        const bool v03 = qv0 && (n0 + c3 < L) && (kid3 == qid0);
        const bool v10 = qv1 && (n0 + c0 < L) && (kid0 == qid1);
        const bool v11 = qv1 && (n0 + c1 < L) && (kid1 == qid1);
        const bool v12 = qv1 && (n0 + c2 < L) && (kid2 == qid1);
        const bool v13 = qv1 && (n0 + c3 < L) && (kid3 == qid1);

        const bool any_valid = v00 | v01 | v02 | v03 | v10 | v11 | v12 | v13;
        if (!__any_sync(0xffffffffu, any_valid)) continue;

        const float x00 = v00 ? (s0[0] * kAttnScale64Log2E) : -INFINITY;
        const float x01 = v01 ? (s0[1] * kAttnScale64Log2E) : -INFINITY;
        const float x02 = v02 ? (s1[0] * kAttnScale64Log2E) : -INFINITY;
        const float x03 = v03 ? (s1[1] * kAttnScale64Log2E) : -INFINITY;

        const float x10 = v10 ? (s0[2] * kAttnScale64Log2E) : -INFINITY;
        const float x11 = v11 ? (s0[3] * kAttnScale64Log2E) : -INFINITY;
        const float x12 = v12 ? (s1[2] * kAttnScale64Log2E) : -INFINITY;
        const float x13 = v13 ? (s1[3] * kAttnScale64Log2E) : -INFINITY;

        const unsigned gmask = 0xfu << (lane & ~3u);
        float mt0 = fmaxf(fmaxf(x00, x01), fmaxf(x02, x03));
        float mt1 = fmaxf(fmaxf(x10, x11), fmaxf(x12, x13));
        mt0 = fmaxf(mt0, __shfl_xor_sync(gmask, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(gmask, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(gmask, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(gmask, mt1, 2));

        float p00 = 0.0f, p01 = 0.0f, p02 = 0.0f, p03 = 0.0f;
        if (mt0 > -FLT_MAX * 0.5f) {
          const float mn0 = fmaxf(m0_log, mt0);
          const float a0 = (l0_sum > 0.0f) ? exp2_ftz(m0_log - mn0) : 0.0f;
          l0_sum *= a0;
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            acc[d][0] *= a0;
            acc[d][1] *= a0;
          }
          m0_log = mn0;
          p00 = v00 ? exp2_ftz(x00 - m0_log) : 0.0f;
          p01 = v01 ? exp2_ftz(x01 - m0_log) : 0.0f;
          p02 = v02 ? exp2_ftz(x02 - m0_log) : 0.0f;
          p03 = v03 ? exp2_ftz(x03 - m0_log) : 0.0f;
          float ls0 = (p00 + p01) + (p02 + p03);
          ls0 += __shfl_xor_sync(gmask, ls0, 1);
          ls0 += __shfl_xor_sync(gmask, ls0, 2);
          l0_sum += ls0;
        }

        float p10 = 0.0f, p11 = 0.0f, p12 = 0.0f, p13 = 0.0f;
        if (mt1 > -FLT_MAX * 0.5f) {
          const float mn1 = fmaxf(m1_log, mt1);
          const float a1 = (l1_sum > 0.0f) ? exp2_ftz(m1_log - mn1) : 0.0f;
          l1_sum *= a1;
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            acc[d][2] *= a1;
            acc[d][3] *= a1;
          }
          m1_log = mn1;
          p10 = v10 ? exp2_ftz(x10 - m1_log) : 0.0f;
          p11 = v11 ? exp2_ftz(x11 - m1_log) : 0.0f;
          p12 = v12 ? exp2_ftz(x12 - m1_log) : 0.0f;
          p13 = v13 ? exp2_ftz(x13 - m1_log) : 0.0f;
          float ls1 = (p10 + p11) + (p12 + p13);
          ls1 += __shfl_xor_sync(gmask, ls1, 1);
          ls1 += __shfl_xor_sync(gmask, ls1, 2);
          l1_sum += ls1;
        }

        uint32_t p_a[4];
        p_a[0] = pack_bf16x2(p00, p01);
        p_a[1] = pack_bf16x2(p10, p11);
        p_a[2] = pack_bf16x2(p02, p03);
        p_a[3] = pack_bf16x2(p12, p13);

#pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
          uint32_t v_frag[4];
          const uint32_t v_addr = smem_u32(
              sV[cur] + swz64(static_cast<int>(n16 * 16 + q_r),
                              static_cast<int>(d16 * 2 + q_half)));
          ldmatrix_x4_trans(v_frag, v_addr);
          mma16816(acc[d16 * 2 + 0], p_a, v_frag[0], v_frag[1]);
          mma16816(acc[d16 * 2 + 1], p_a, v_frag[2], v_frag[3]);
        }
      }
    }
    __syncthreads();
  }

  const uint32_t r0 = m0 + wid * 16u + group;
  const uint32_t r1 = r0 + 8u;
  const float inv_l0 = (l0_sum > 0.0f) ? (1.0f / l0_sum) : 0.0f;
  const float inv_l1 = (l1_sum > 0.0f) ? (1.0f / l1_sum) : 0.0f;

  if (r0 < L) {
    uint32_t* o0_bhl = O_bhl ? reinterpret_cast<uint32_t*>(O_bhl + static_cast<uint64_t>(r0) * 64ULL) : nullptr;
    uint32_t* o0_bld = O_bld ? reinterpret_cast<uint32_t*>(O_bld + static_cast<uint64_t>(r0) * bld_row_stride) : nullptr;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const uint32_t pv = pack_bf16x2(acc[t][0] * inv_l0, acc[t][1] * inv_l0);
      if (o0_bhl) o0_bhl[t * 4 + tid4] = pv;
      if (o0_bld) o0_bld[t * 4 + tid4] = pv;
    }
    if (lse_all && tid4 == 0u) {
      lse_all[static_cast<uint64_t>(bh) * L + r0] =
          (l0_sum > 0.0f) ? ((m0_log + log2f(l0_sum)) * kLn2) : -INFINITY;
    }
  }
  if (r1 < L) {
    uint32_t* o1_bhl = O_bhl ? reinterpret_cast<uint32_t*>(O_bhl + static_cast<uint64_t>(r1) * 64ULL) : nullptr;
    uint32_t* o1_bld = O_bld ? reinterpret_cast<uint32_t*>(O_bld + static_cast<uint64_t>(r1) * bld_row_stride) : nullptr;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const uint32_t pv = pack_bf16x2(acc[t][2] * inv_l1, acc[t][3] * inv_l1);
      if (o1_bhl) o1_bhl[t * 4 + tid4] = pv;
      if (o1_bld) o1_bld[t * 4 + tid4] = pv;
    }
    if (lse_all && tid4 == 0u) {
      lse_all[static_cast<uint64_t>(bh) * L + r1] =
          (l1_sum > 0.0f) ? ((m1_log + log2f(l1_sum)) * kLn2) : -INFINITY;
    }
  }
}

// ============================================================================
// Fused Kernel 3: FP32 residual update + optional FP8 post-scale + pre-LN
//   Supports T0 FP32 tape_x_f32_opt or T1 BF16 normalized tape_xh_bf16_opt +
//   FP32 tape_rstd_f32_opt (preserving exact FP32 LN derivative stats).
// ============================================================================

__global__ void __launch_bounds__(256) esmc_res_scale_preln_kernel(
    const void* __restrict__ x_in_opt,             // non-null on entry / T0 recompute (BF16 or FP32)
    float* __restrict__ x_res_fp32,                // [M, d] FP32 residual stream (in/out)
    const bf* __restrict__ delta_bf16,             // [M, d] BF16 sublayer delta (nullable on entry)
    const float* __restrict__ delta_act_scale_opt, // [M] FP32 (fused FP8 row-wise post-scale!)
    const float* __restrict__ delta_w_scale_opt,   // [d] FP32 (fused FP8 row-wise post-scale!)
    const float* __restrict__ delta_bias_opt,      // [d] FP32 (optional linear bias b_o / b_down)
    bf* __restrict__ x_norm_bf16,                  // [M, d] BF16 output for next sublayer (nullable on exit)
    const float* __restrict__ ln_w,                // [d] FP32 (nullable iff x_norm_bf16 == NULL)
    const float* __restrict__ ln_b,                // [d] FP32 (nullable)
    void* __restrict__ x_out_opt,                  // optional [M, d] BF16 or FP32 final output
    void* __restrict__ hidden_out_opt,             // optional [M, d] BF16 or FP32 all_hidden slot
    float* __restrict__ tape_x_f32_opt,            // optional [M, d] FP32 T0 tape slot
    bf* __restrict__ tape_xh_bf16_opt,             // optional [M, d] BF16 T1 normalized x_hat slot
    float* __restrict__ tape_rstd_f32_opt,         // optional scalar FP32 T1 rstd slot (1/token)
    const float* __restrict__ combine_w_opt,       // optional scalar FP32 streaming combine weight w_l
    void* __restrict__ combine_out_opt,            // optional [M, d] FP32 or BF16 streaming combine accum
    uint32_t M, uint32_t d,
    float inv_res_scale, float eps,
    uint8_t x_in_is_fp32, uint8_t x_out_is_fp32,
    uint8_t combine_flags) {                       // bit 0: init, bit 1: combine_out is FP32
  __shared__ float smem[16];
  const uint32_t tok = blockIdx.x;
  if (tok >= M) return;
  const uint64_t row_off = static_cast<uint64_t>(tok) * d;
  float* xr = x_res_fp32 + row_off;

  const bool need_ln = (x_norm_bf16 != nullptr);
  const bool do_combine = (combine_out_opt != nullptr && combine_w_opt != nullptr);
  const bool combine_init = (combine_flags & 1u) != 0u;
  const bool combine_fp32 = (combine_flags & 2u) != 0u;
  const float cw = do_combine ? __ldg(combine_w_opt) : 0.0f;
  const float s_row = delta_act_scale_opt ? delta_act_scale_opt[tok] : 1.0f;
  const float inv_d = 1.0f / static_cast<float>(d);
  constexpr int kMaxVec4 = 4;  // Up to 4 * 256 * 4 = 4096 floats (covers 960/1152/1280/2560/4096).
  const bool use_vec =
      ((d & 3u) == 0u) && (d <= 4096u) && dev_aligned16(xr) &&
      (!x_in_opt || (x_in_is_fp32 ? dev_aligned16(x_in_opt) : dev_aligned8(x_in_opt))) &&
      (!delta_bf16 || dev_aligned8(delta_bf16)) &&
      (!delta_w_scale_opt || dev_aligned16(delta_w_scale_opt)) &&
      (!delta_bias_opt || dev_aligned16(delta_bias_opt)) &&
      (!x_out_opt || (x_out_is_fp32 ? dev_aligned16(x_out_opt) : dev_aligned8(x_out_opt))) &&
      (!hidden_out_opt || (x_out_is_fp32 ? dev_aligned16(hidden_out_opt) : dev_aligned8(hidden_out_opt))) &&
      (!do_combine || (combine_fp32 ? dev_aligned16(combine_out_opt) : dev_aligned8(combine_out_opt))) &&
      (!tape_x_f32_opt || dev_aligned16(tape_x_f32_opt)) &&
      (!tape_xh_bf16_opt || dev_aligned8(tape_xh_bf16_opt)) &&
      (!need_ln || (dev_aligned16(ln_w) && (!ln_b || dev_aligned16(ln_b)) && dev_aligned8(x_norm_bf16)));

  if (use_vec) {
    const uint32_t d4 = d >> 2;
    auto* xr4 = reinterpret_cast<esmc_f4*>(xr);
    esmc_f4 reg_v[kMaxVec4] = {};
    float sum_v = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxVec4; ++k) {
      const uint32_t c4 = threadIdx.x + static_cast<uint32_t>(k) * 256u;
      if (c4 < d4) {
        const uint32_t c = c4 << 2;
        esmc_f4 v;
        if (x_in_opt) {
          if (x_in_is_fp32) {
            v = reinterpret_cast<const esmc_f4*>(static_cast<const float*>(x_in_opt) + row_off)[c4];
          } else {
            v = load_bf16x4_f32(static_cast<const bf*>(x_in_opt) + row_off + c);
          }
        } else {
          v = xr4[c4];
        }
        if (delta_bf16) {
          esmc_f4 dv = load_bf16x4_f32(delta_bf16 + row_off + c);
          if (delta_act_scale_opt) {
            const esmc_f4 ws = delta_w_scale_opt
                ? reinterpret_cast<const esmc_f4*>(delta_w_scale_opt)[c4]
                : make_esmc_f4(1.0f, 1.0f, 1.0f, 1.0f);
            dv.x *= s_row * ws.x;
            dv.y *= s_row * ws.y;
            dv.z *= s_row * ws.z;
            dv.w *= s_row * ws.w;
          }
          if (delta_bias_opt) {
            const esmc_f4 db = reinterpret_cast<const esmc_f4*>(delta_bias_opt)[c4];
            dv.x += db.x;
            dv.y += db.y;
            dv.z += db.z;
            dv.w += db.w;
          }
          v.x = fmaf(dv.x, inv_res_scale, v.x);
          v.y = fmaf(dv.y, inv_res_scale, v.y);
          v.z = fmaf(dv.z, inv_res_scale, v.z);
          v.w = fmaf(dv.w, inv_res_scale, v.w);
        }
        reg_v[k] = v;
        xr4[c4] = v;
        if (tape_x_f32_opt) {
          reinterpret_cast<esmc_f4*>(tape_x_f32_opt + row_off)[c4] = v;
        }
        if (hidden_out_opt) {
          if (x_out_is_fp32) {
            reinterpret_cast<esmc_f4*>(static_cast<float*>(hidden_out_opt) + row_off)[c4] = v;
          } else {
            store_f32_as_bf16x4(static_cast<bf*>(hidden_out_opt) + row_off + c, v);
          }
        }
        if (x_out_opt) {
          if (x_out_is_fp32) {
            reinterpret_cast<esmc_f4*>(static_cast<float*>(x_out_opt) + row_off)[c4] = v;
          } else {
            store_f32_as_bf16x4(static_cast<bf*>(x_out_opt) + row_off + c, v);
          }
        }
        if (do_combine) {
          if (combine_fp32) {
            auto* co4 = reinterpret_cast<esmc_f4*>(static_cast<float*>(combine_out_opt) + row_off);
            if (combine_init) {
              co4[c4] = make_esmc_f4(v.x * cw, v.y * cw, v.z * cw, v.w * cw);
            } else {
              const esmc_f4 prev = co4[c4];
              co4[c4] = make_esmc_f4(
                  fmaf(v.x, cw, prev.x), fmaf(v.y, cw, prev.y),
                  fmaf(v.z, cw, prev.z), fmaf(v.w, cw, prev.w));
            }
          } else {
            auto* co_bf = static_cast<bf*>(combine_out_opt) + row_off + c;
            if (combine_init) {
              store_f32_as_bf16x4(co_bf, make_esmc_f4(v.x * cw, v.y * cw, v.z * cw, v.w * cw));
            } else {
              const esmc_f4 prev = load_bf16x4_f32(co_bf);
              store_f32_as_bf16x4(
                  co_bf,
                  make_esmc_f4(
                      fmaf(v.x, cw, prev.x), fmaf(v.y, cw, prev.y),
                      fmaf(v.z, cw, prev.z), fmaf(v.w, cw, prev.w)));
            }
          }
        }
        if (need_ln) {
          sum_v += (v.x + v.y) + (v.z + v.w);
        }
      }
    }
    if (!need_ln) return;
    const float mean = block_sum_256_slot(sum_v, smem) * inv_d;
    // Register-cached centered variance (zero redundant HBM reads of xr).
    float var_sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxVec4; ++k) {
      const uint32_t c4 = threadIdx.x + static_cast<uint32_t>(k) * 256u;
      if (c4 < d4) {
        const esmc_f4 v = reg_v[k];
        const float dx = v.x - mean;
        const float dy = v.y - mean;
        const float dz = v.z - mean;
        const float dw = v.w - mean;
        var_sum = fmaf(dw, dw, fmaf(dz, dz, fmaf(dy, dy, fmaf(dx, dx, var_sum))));
      }
    }
    const float rstd = rsqrtf(block_sum_256_slot(var_sum, smem + 8) * inv_d + eps);
    if (threadIdx.x == 0u && tape_rstd_f32_opt) {
      tape_rstd_f32_opt[tok] = rstd;
    }
    bf* yr = x_norm_bf16 + row_off;
    const auto* lnw4 = reinterpret_cast<const esmc_f4*>(ln_w);
    const auto* lnb4 = ln_b ? reinterpret_cast<const esmc_f4*>(ln_b) : nullptr;
#pragma unroll
    for (int k = 0; k < kMaxVec4; ++k) {
      const uint32_t c4 = threadIdx.x + static_cast<uint32_t>(k) * 256u;
      if (c4 < d4) {
        const uint32_t c = c4 << 2;
        const esmc_f4 v = reg_v[k];
        const esmc_f4 xh = make_esmc_f4(
            (v.x - mean) * rstd, (v.y - mean) * rstd,
            (v.z - mean) * rstd, (v.w - mean) * rstd);
        if (tape_xh_bf16_opt) {
          store_f32_as_bf16x4(tape_xh_bf16_opt + row_off + c, xh);
        }
        const esmc_f4 gw = __ldg(lnw4 + c4);
        esmc_f4 y = make_esmc_f4(xh.x * gw.x, xh.y * gw.y, xh.z * gw.z, xh.w * gw.w);
        if (lnb4) {
          const esmc_f4 gb = __ldg(lnb4 + c4);
          y.x += gb.x;
          y.y += gb.y;
          y.z += gb.z;
          y.w += gb.w;
        }
        store_f32_as_bf16x4(yr + c, y);
      }
    }
    return;
  }

  float sum = 0.0f;

  for (uint32_t c = threadIdx.x; c < d; c += 256u) {
    float v = 0.0f;
    if (x_in_opt) {
      if (x_in_is_fp32) {
        v = static_cast<const float*>(x_in_opt)[row_off + c];
      } else {
        v = __bfloat162float(static_cast<const bf*>(x_in_opt)[row_off + c]);
      }
    } else {
      v = xr[c];
    }
    if (delta_bf16) {
      float dv = __bfloat162float(delta_bf16[row_off + c]);
      if (delta_act_scale_opt) {
        dv *= s_row * (delta_w_scale_opt ? delta_w_scale_opt[c] : 1.0f);
      }
      if (delta_bias_opt) {
        dv += delta_bias_opt[c];
      }
      v = fmaf(dv, inv_res_scale, v);
    }
    xr[c] = v;
    if (tape_x_f32_opt) {
      tape_x_f32_opt[row_off + c] = v;
    }
    if (hidden_out_opt) {
      if (x_out_is_fp32) {
        static_cast<float*>(hidden_out_opt)[row_off + c] = v;
      } else {
        static_cast<bf*>(hidden_out_opt)[row_off + c] = __float2bfloat16_rn(v);
      }
    }
    if (x_out_opt) {
      if (x_out_is_fp32) {
        static_cast<float*>(x_out_opt)[row_off + c] = v;
      } else {
        static_cast<bf*>(x_out_opt)[row_off + c] = __float2bfloat16_rn(v);
      }
    }
    if (do_combine) {
      if (combine_fp32) {
        auto* co = static_cast<float*>(combine_out_opt) + row_off + c;
        *co = combine_init ? (v * cw) : fmaf(v, cw, *co);
      } else {
        auto* co = static_cast<bf*>(combine_out_opt) + row_off + c;
        const float acc = combine_init ? (v * cw) : fmaf(v, cw, __bfloat162float(*co));
        *co = __float2bfloat16_rn(acc);
      }
    }
    if (need_ln) {
      sum += v;
    }
  }

  if (!need_ln) return;
  const float mean = block_sum_256(sum, smem) * inv_d;
  // Centered variance avoids catastrophic cancellation on large DC offsets (e.g. 1023/1025).
  float var_sum = 0.0f;
  for (uint32_t c = threadIdx.x; c < d; c += 256u) {
    const float diff = xr[c] - mean;
    var_sum = fmaf(diff, diff, var_sum);
  }
  const float rstd = rsqrtf(block_sum_256(var_sum, smem) * inv_d + eps);
  if (threadIdx.x == 0u && tape_rstd_f32_opt) {
    tape_rstd_f32_opt[tok] = rstd;
  }
  bf* yr = x_norm_bf16 + row_off;
  for (uint32_t c = threadIdx.x; c < d; c += 256u) {
    const float xh = (xr[c] - mean) * rstd;
    if (tape_xh_bf16_opt) {
      tape_xh_bf16_opt[row_off + c] = __float2bfloat16_rn(xh);
    }
    float y = xh * ln_w[c];
    if (ln_b) y += ln_b[c];
    yr[c] = __float2bfloat16_rn(y);
  }
}

// ============================================================================
// Fused Kernel 4: Exact ESMC SwiGLU & ESM2-3B GELU fwd & bwd
// ============================================================================

__global__ void __launch_bounds__(256) esmc_swiglu_act_kernel(
    const bf* __restrict__ ab, const float* __restrict__ b_up_opt,
    bf* __restrict__ h_out, uint32_t M, uint32_t ff) {
  const uint32_t t = blockIdx.x;
  const uint32_t ff8 = ff >> 3;
  const uint32_t c8 = blockIdx.y * 256u + threadIdx.x;
  if (t >= M || c8 >= ff8) return;
  const uint64_t row8 = static_cast<uint64_t>(t) * (2ULL * ff8);
  const auto* ab4 = reinterpret_cast<const uint4*>(ab);
  auto* out4 = reinterpret_cast<uint4*>(h_out);
  const uint4 va = __ldg(ab4 + row8 + c8);
  const uint4 vb = __ldg(ab4 + row8 + ff8 + c8);
  const bf* pa = reinterpret_cast<const bf*>(&va);
  const bf* pb = reinterpret_cast<const bf*>(&vb);
  uint4 vo;
  bf* po = reinterpret_cast<bf*>(&vo);
  if (b_up_opt) {
    const esmc_f4 ba0 = __ldg(reinterpret_cast<const esmc_f4*>(b_up_opt + c8 * 8u));
    const esmc_f4 ba1 = __ldg(reinterpret_cast<const esmc_f4*>(b_up_opt + c8 * 8u + 4u));
    const esmc_f4 bb0 = __ldg(reinterpret_cast<const esmc_f4*>(b_up_opt + ff + c8 * 8u));
    const esmc_f4 bb1 = __ldg(reinterpret_cast<const esmc_f4*>(b_up_opt + ff + c8 * 8u + 4u));
    const float ba[8] = {ba0.x, ba0.y, ba0.z, ba0.w, ba1.x, ba1.y, ba1.z, ba1.w};
    const float bb[8] = {bb0.x, bb0.y, bb0.z, bb0.w, bb1.x, bb1.y, bb1.z, bb1.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      po[k] = __float2bfloat16_rn(silu_f32_exact(__bfloat162float(pa[k]) + ba[k]) * (__bfloat162float(pb[k]) + bb[k]));
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      po[k] = __float2bfloat16_rn(silu_f32_exact(__bfloat162float(pa[k])) * __bfloat162float(pb[k]));
    }
  }
  out4[static_cast<uint64_t>(t) * ff8 + c8] = vo;
}

__global__ void __launch_bounds__(256) esmc_swiglu_bwd_kernel(
    const bf* __restrict__ ab, const float* __restrict__ b_up_opt,
    const bf* __restrict__ dh, bf* __restrict__ dab,
    uint32_t M, uint32_t ff) {
  const uint32_t t = blockIdx.x;
  const uint32_t ff8 = ff >> 3;
  const uint32_t c8 = blockIdx.y * 256u + threadIdx.x;
  if (t >= M || c8 >= ff8) return;
  const uint64_t idx = static_cast<uint64_t>(t) * ff8 + c8;
  const uint64_t row8 = static_cast<uint64_t>(t) * (2ULL * ff8);
  const auto* ab4 = reinterpret_cast<const uint4*>(ab);
  const auto* dh4 = reinterpret_cast<const uint4*>(dh);
  auto* dab4 = reinterpret_cast<uint4*>(dab);
  const uint4 va = __ldg(ab4 + row8 + c8);
  const uint4 vb = __ldg(ab4 + row8 + ff8 + c8);
  const uint4 vdh = __ldg(dh4 + idx);
  const bf* pa = reinterpret_cast<const bf*>(&va);
  const bf* pb = reinterpret_cast<const bf*>(&vb);
  const bf* pdh = reinterpret_cast<const bf*>(&vdh);
  uint4 vda, vdb;
  bf* pda = reinterpret_cast<bf*>(&vda);
  bf* pdb = reinterpret_cast<bf*>(&vdb);
  if (b_up_opt) {
    const esmc_f4 ba0 = __ldg(reinterpret_cast<const esmc_f4*>(b_up_opt + c8 * 8u));
    const esmc_f4 ba1 = __ldg(reinterpret_cast<const esmc_f4*>(b_up_opt + c8 * 8u + 4u));
    const esmc_f4 bb0 = __ldg(reinterpret_cast<const esmc_f4*>(b_up_opt + ff + c8 * 8u));
    const esmc_f4 bb1 = __ldg(reinterpret_cast<const esmc_f4*>(b_up_opt + ff + c8 * 8u + 4u));
    const float ba[8] = {ba0.x, ba0.y, ba0.z, ba0.w, ba1.x, ba1.y, ba1.z, ba1.w};
    const float bb[8] = {bb0.x, bb0.y, bb0.z, bb0.w, bb1.x, bb1.y, bb1.z, bb1.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float a = __bfloat162float(pa[k]) + ba[k];
      const float b = __bfloat162float(pb[k]) + bb[k];
      const float dy = __bfloat162float(pdh[k]);
      const float s = 1.0f / (1.0f + expf(-a));
      pda[k] = __float2bfloat16_rn(dy * b * (s * (1.0f + a * (1.0f - s))));
      pdb[k] = __float2bfloat16_rn(dy * (a * s));
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float a = __bfloat162float(pa[k]);
      const float b = __bfloat162float(pb[k]);
      const float dy = __bfloat162float(pdh[k]);
      const float s = 1.0f / (1.0f + expf(-a));
      pda[k] = __float2bfloat16_rn(dy * b * (s * (1.0f + a * (1.0f - s))));
      pdb[k] = __float2bfloat16_rn(dy * (a * s));
    }
  }
  dab4[row8 + c8] = vda;
  dab4[row8 + ff8 + c8] = vdb;
}

__global__ void __launch_bounds__(256) esmc_gelu_act_kernel(
    const bf* __restrict__ x, const float* __restrict__ b_up_opt,
    bf* __restrict__ h_out, uint32_t M, uint32_t ff) {
  const uint32_t t = blockIdx.x;
  const uint32_t ff8 = ff >> 3;
  const uint32_t c8 = blockIdx.y * 256u + threadIdx.x;
  if (t >= M || c8 >= ff8) return;
  const uint64_t idx = static_cast<uint64_t>(t) * ff8 + c8;
  const uint4 vx = __ldg(reinterpret_cast<const uint4*>(x) + idx);
  const bf* px = reinterpret_cast<const bf*>(&vx);
  uint4 vo;
  bf* po = reinterpret_cast<bf*>(&vo);
  if (b_up_opt) {
    const esmc_f4 b0 = __ldg(reinterpret_cast<const esmc_f4*>(b_up_opt + c8 * 8u));
    const esmc_f4 b1 = __ldg(reinterpret_cast<const esmc_f4*>(b_up_opt + c8 * 8u + 4u));
    const float bc[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      po[k] = __float2bfloat16_rn(gelu_f32_exact(__bfloat162float(px[k]) + bc[k]));
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      po[k] = __float2bfloat16_rn(gelu_f32_exact(__bfloat162float(px[k])));
    }
  }
  reinterpret_cast<uint4*>(h_out)[idx] = vo;
}

__global__ void __launch_bounds__(256) esmc_gelu_bwd_kernel(
    const bf* __restrict__ x, const float* __restrict__ b_up_opt,
    const bf* __restrict__ dh, bf* __restrict__ dx,
    uint32_t M, uint32_t ff) {
  const uint32_t t = blockIdx.x;
  const uint32_t ff8 = ff >> 3;
  const uint32_t c8 = blockIdx.y * 256u + threadIdx.x;
  if (t >= M || c8 >= ff8) return;
  const uint64_t idx = static_cast<uint64_t>(t) * ff8 + c8;
  const uint4 vx = __ldg(reinterpret_cast<const uint4*>(x) + idx);
  const uint4 vdh = __ldg(reinterpret_cast<const uint4*>(dh) + idx);
  const bf* px = reinterpret_cast<const bf*>(&vx);
  const bf* pdh = reinterpret_cast<const bf*>(&vdh);
  uint4 vdx;
  bf* pdx = reinterpret_cast<bf*>(&vdx);
  if (b_up_opt) {
    const esmc_f4 b0 = __ldg(reinterpret_cast<const esmc_f4*>(b_up_opt + c8 * 8u));
    const esmc_f4 b1 = __ldg(reinterpret_cast<const esmc_f4*>(b_up_opt + c8 * 8u + 4u));
    const float bc[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      pdx[k] = __float2bfloat16_rn(gelu_bwd_f32_exact(__bfloat162float(px[k]) + bc[k], __bfloat162float(pdh[k])));
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      pdx[k] = __float2bfloat16_rn(gelu_bwd_f32_exact(__bfloat162float(px[k]), __bfloat162float(pdh[k])));
    }
  }
  reinterpret_cast<uint4*>(dx)[idx] = vdx;
}

// ============================================================================
// Backward Kernels (frozen-weight dx_in ONLY, zero dW, zero atomics!)
// ============================================================================

__global__ void __launch_bounds__(256) esmc_attn_bwd_delta_kernel(
    const bf* __restrict__ o_all, const bf* __restrict__ do_all,
    float* __restrict__ delta_out, uint64_t total_rows,
    uint32_t H, uint32_t L, uint8_t do_is_bld) {
  // Vectorized uint4 (8 BF16/lane, 8 lanes/row, 32 rows/CTA, 3 shuffles w/ exact 8-lane mask).
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t sub = lane & 7u;
  const uint32_t row_in_warp = lane >> 3;
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 32ULL + wid * 4u + row_in_warp;
  if (row >= total_rows) return;
  const bf* o_r = o_all + row * 64ULL;
  const bf* do_r = do_all;
  if (do_is_bld) {
    const uint32_t r32 = static_cast<uint32_t>(row);
    const uint32_t t = r32 % L;
    const uint32_t bh = r32 / L;
    const uint32_t h = bh % H;
    const uint32_t b = bh / H;
    do_r += ((static_cast<uint64_t>(b) * L + t) * H + h) * 64ULL;
  } else {
    do_r += row * 64ULL;
  }
  const uint4 vo = __ldg(reinterpret_cast<const uint4*>(o_r + sub * 8u));
  const uint4 vd = __ldg(reinterpret_cast<const uint4*>(do_r + sub * 8u));
  const bf* po = reinterpret_cast<const bf*>(&vo);
  const bf* pd = reinterpret_cast<const bf*>(&vd);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc = fmaf(__bfloat162float(po[i]), __bfloat162float(pd[i]), acc);
  }
  const unsigned gmask = 0xffu << (lane & ~7u);
  acc += __shfl_xor_sync(gmask, acc, 4);
  acc += __shfl_xor_sync(gmask, acc, 2);
  acc += __shfl_xor_sync(gmask, acc, 1);
  if (sub == 0u) delta_out[row] = acc;
}

__global__ void __launch_bounds__(128) esmc_chain_attn_bwd_dq_kernel(
    const bf* __restrict__ q_all,
    const bf* __restrict__ k_all,
    const bf* __restrict__ v_all,
    const bf* __restrict__ do_all,
    const float* __restrict__ lse_all,
    const float* __restrict__ delta_all,
    const void* __restrict__ seq_id,
    bf* __restrict__ dq_all,
    uint32_t B, uint32_t H, uint32_t L, uint8_t seq_id_kind,
    uint8_t do_is_bld,
    const uint8_t* __restrict__ key_mask_u8 = nullptr) {
  // 2-stage cp.async double-buffered BN=32 K/V (17 KiB total static SMEM <= 48 KiB).
  __shared__ __align__(16) uint4 sA[2][32 * 8];
  __shared__ __align__(16) uint4 sB[2][32 * 8];
  __shared__ int64_t s_qid[64];
  __shared__ int64_t s_kid[2][32];

  const uint32_t m_tile = blockIdx.x;
  const uint32_t bh = blockIdx.y;
  const uint32_t b = bh / H;
  const uint32_t h = bh - b * H;
  const uint32_t m0 = m_tile * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t group = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t q_r = lane & 15u;
  const uint32_t q_half = lane >> 4;
  (void)B;

  const uint64_t bh_off = static_cast<uint64_t>(bh) * L * 64ULL;
  const bf* Q = q_all + bh_off;
  const bf* K = k_all + bh_off;
  const bf* V = v_all + bh_off;
  const bf* dO = do_all + (do_is_bld ? ((static_cast<uint64_t>(b) * L * H + h) * 64ULL) : bh_off);
  const uint64_t do_stride = do_is_bld ? (static_cast<uint64_t>(H) * 64ULL) : 64ULL;
  bf* dQ = dq_all + bh_off;

  if (tid < 64u) {
    s_qid[tid] = read_q_id(seq_id, seq_id_kind, key_mask_u8, b, m0 + tid, L);
  }

  // Pipelined prologue: load both 32-row halves of (Q, dO) into sA[0..1], sB[0..1].
#pragma unroll
  for (uint32_t half = 0u; half < 2u; ++half) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + it * 128u;
      const uint32_t r = idx >> 3;
      const uint32_t c8 = idx & 7u;
      const uint32_t grow = m0 + half * 32u + r;
      const bool valid = (grow < L) && (read_q_id(seq_id, seq_id_kind, key_mask_u8, b, grow, L) >= 0LL);
      const uint64_t q_off = static_cast<uint64_t>(grow) * 64ULL + c8 * 8u;
      const uint64_t do_off = static_cast<uint64_t>(grow) * do_stride + c8 * 8u;
      const uint32_t sw = static_cast<uint32_t>(swz64(static_cast<int>(r), static_cast<int>(c8)));
      cp_async16_z(smem_u32(sA[half] + sw), valid ? (Q + q_off) : Q, valid);
      cp_async16_z(smem_u32(sB[half] + sw), valid ? (dO + do_off) : dO, valid);
    }
    cp_async_commit();
  }

  uint32_t q_reg[4][4];
  uint32_t do_reg[4][4];
  cp_async_wait<1>();
  __syncthreads();
  if ((wid >> 1) == 0u) {
    const uint32_t local_row = (wid & 1u) * 16u;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const uint32_t sw = static_cast<uint32_t>(
          swz64(static_cast<int>(local_row + q_r), static_cast<int>(k16 * 2u + q_half)));
      ldmatrix_x4(q_reg[k16], smem_u32(sA[0] + sw));
      ldmatrix_x4(do_reg[k16], smem_u32(sB[0] + sw));
    }
  }
  cp_async_wait<0>();
  __syncthreads();
  if ((wid >> 1) == 1u) {
    const uint32_t local_row = (wid & 1u) * 16u;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const uint32_t sw = static_cast<uint32_t>(
          swz64(static_cast<int>(local_row + q_r), static_cast<int>(k16 * 2u + q_half)));
      ldmatrix_x4(q_reg[k16], smem_u32(sA[1] + sw));
      ldmatrix_x4(do_reg[k16], smem_u32(sB[1] + sw));
    }
  }
  __syncthreads();

  const uint32_t qr0 = m0 + wid * 16u + group;
  const uint32_t qr1 = qr0 + 8u;
  const int64_t qid0 = s_qid[wid * 16u + group];
  const int64_t qid1 = s_qid[wid * 16u + group + 8u];
  const float lse0 = (qr0 < L && qid0 >= 0LL) ? lse_all[static_cast<uint64_t>(bh) * L + qr0] : -INFINITY;
  const float lse1 = (qr1 < L && qid1 >= 0LL) ? lse_all[static_cast<uint64_t>(bh) * L + qr1] : -INFINITY;
  const float D0 = (qr0 < L && qid0 >= 0LL) ? delta_all[static_cast<uint64_t>(bh) * L + qr0] : 0.0f;
  const float D1 = (qr1 < L && qid1 >= 0LL) ? delta_all[static_cast<uint64_t>(bh) * L + qr1] : 0.0f;

  float dq_acc[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    dq_acc[t][0] = 0.0f;
    dq_acc[t][1] = 0.0f;
    dq_acc[t][2] = 0.0f;
    dq_acc[t][3] = 0.0f;
  }

  const uint32_t num_tiles = (L + 31u) >> 5;
  auto issue_load_kv = [&](int buf, uint32_t n0) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + it * 128u;
      const uint32_t r = idx >> 3;
      const uint32_t c8 = idx & 7u;
      const uint32_t grow = n0 + r;
      const bool valid = (grow < L) && (read_k_id(seq_id, seq_id_kind, key_mask_u8, b, grow, L) >= 0LL);
      const uint64_t row_off = static_cast<uint64_t>(grow) * 64ULL + c8 * 8u;
      const uint32_t sw = static_cast<uint32_t>(swz64(static_cast<int>(r), static_cast<int>(c8)));
      cp_async16_z(smem_u32(sA[buf] + sw), valid ? (K + row_off) : K, valid);
      cp_async16_z(smem_u32(sB[buf] + sw), valid ? (V + row_off) : V, valid);
    }
    if (tid < 32u) {
      s_kid[buf][tid] = read_k_id(seq_id, seq_id_kind, key_mask_u8, b, n0 + tid, L);
    }
    cp_async_commit();
  };

  if (num_tiles > 0u) {
    issue_load_kv(0, 0u);
  }

  for (uint32_t nt = 0u; nt < num_tiles; ++nt) {
    const int cur = static_cast<int>(nt & 1u);
    const int nxt = cur ^ 1;
    const uint32_t n0 = nt * 32u;
    if (nt + 1u < num_tiles) {
      issue_load_kv(nxt, n0 + 32u);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int n16 = 0; n16 < 2; ++n16) {
      if (n0 + static_cast<uint32_t>(n16 * 16) >= L) break;
      float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float dp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float dp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16) {
        uint32_t kf[4], vf[4];
        const uint32_t sw = static_cast<uint32_t>(
            swz64(static_cast<int>(n16 * 16 + q_r), static_cast<int>(k16 * 2u + q_half)));
        ldmatrix_x4(kf, smem_u32(sA[cur] + sw));
        ldmatrix_x4(vf, smem_u32(sB[cur] + sw));
        mma16816(s0, q_reg[k16], kf[0], kf[2]);
        mma16816(s1, q_reg[k16], kf[1], kf[3]);
        mma16816(dp0, do_reg[k16], vf[0], vf[2]);
        mma16816(dp1, do_reg[k16], vf[1], vf[3]);
      }

      const uint32_t c0 = static_cast<uint32_t>(n16 * 16) + 2u * tid4;
      const uint32_t c1 = c0 + 1u;
      const uint32_t c2 = c0 + 8u;
      const uint32_t c3 = c2 + 1u;
      const bool qv0 = (qr0 < L) && (qid0 >= 0LL) && isfinite(lse0);
      const bool qv1 = (qr1 < L) && (qid1 >= 0LL) && isfinite(lse1);
      const int64_t kid0 = s_kid[cur][c0], kid1 = s_kid[cur][c1], kid2 = s_kid[cur][c2], kid3 = s_kid[cur][c3];

      const bool v00 = qv0 && (n0 + c0 < L) && (kid0 == qid0);
      const bool v01 = qv0 && (n0 + c1 < L) && (kid1 == qid0);
      const bool v02 = qv0 && (n0 + c2 < L) && (kid2 == qid0);
      const bool v03 = qv0 && (n0 + c3 < L) && (kid3 == qid0);
      const bool v10 = qv1 && (n0 + c0 < L) && (kid0 == qid1);
      const bool v11 = qv1 && (n0 + c1 < L) && (kid1 == qid1);
      const bool v12 = qv1 && (n0 + c2 < L) && (kid2 == qid1);
      const bool v13 = qv1 && (n0 + c3 < L) && (kid3 == qid1);
      if (!__any_sync(0xffffffffu, v00 | v01 | v02 | v03 | v10 | v11 | v12 | v13)) continue;

      const float l0e = lse0 * kLog2E;
      const float l1e = lse1 * kLog2E;
      const float ds00 = v00 ? (exp2_ftz(s0[0] * kAttnScale64Log2E - l0e) * (dp0[0] - D0) * kAttnScale64) : 0.0f;
      const float ds01 = v01 ? (exp2_ftz(s0[1] * kAttnScale64Log2E - l0e) * (dp0[1] - D0) * kAttnScale64) : 0.0f;
      const float ds02 = v02 ? (exp2_ftz(s1[0] * kAttnScale64Log2E - l0e) * (dp1[0] - D0) * kAttnScale64) : 0.0f;
      const float ds03 = v03 ? (exp2_ftz(s1[1] * kAttnScale64Log2E - l0e) * (dp1[1] - D0) * kAttnScale64) : 0.0f;
      const float ds10 = v10 ? (exp2_ftz(s0[2] * kAttnScale64Log2E - l1e) * (dp0[2] - D1) * kAttnScale64) : 0.0f;
      const float ds11 = v11 ? (exp2_ftz(s0[3] * kAttnScale64Log2E - l1e) * (dp0[3] - D1) * kAttnScale64) : 0.0f;
      const float ds12 = v12 ? (exp2_ftz(s1[2] * kAttnScale64Log2E - l1e) * (dp1[2] - D1) * kAttnScale64) : 0.0f;
      const float ds13 = v13 ? (exp2_ftz(s1[3] * kAttnScale64Log2E - l1e) * (dp1[3] - D1) * kAttnScale64) : 0.0f;

      uint32_t ds_a[4];
      ds_a[0] = pack_bf16x2(ds00, ds01);
      ds_a[1] = pack_bf16x2(ds10, ds11);
      ds_a[2] = pack_bf16x2(ds02, ds03);
      ds_a[3] = pack_bf16x2(ds12, ds13);

#pragma unroll
      for (int d16 = 0; d16 < 4; ++d16) {
        uint32_t kt[4];
        const uint32_t sw = static_cast<uint32_t>(
            swz64(static_cast<int>(n16 * 16 + q_r), static_cast<int>(d16 * 2 + q_half)));
        ldmatrix_x4_trans(kt, smem_u32(sA[cur] + sw));
        mma16816(dq_acc[d16 * 2 + 0], ds_a, kt[0], kt[1]);
        mma16816(dq_acc[d16 * 2 + 1], ds_a, kt[2], kt[3]);
      }
    }
    __syncthreads();
  }

  if (qr0 < L) {
    uint32_t* p0 = reinterpret_cast<uint32_t*>(dQ + static_cast<uint64_t>(qr0) * 64ULL);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      p0[t * 4 + tid4] = pack_bf16x2(dq_acc[t][0], dq_acc[t][1]);
    }
  }
  if (qr1 < L) {
    uint32_t* p1 = reinterpret_cast<uint32_t*>(dQ + static_cast<uint64_t>(qr1) * 64ULL);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      p1[t * 4 + tid4] = pack_bf16x2(dq_acc[t][2], dq_acc[t][3]);
    }
  }
}

__global__ void __launch_bounds__(128) esmc_chain_attn_bwd_dkv_kernel(
    const bf* __restrict__ q_all,
    const bf* __restrict__ k_all,
    const bf* __restrict__ v_all,
    const bf* __restrict__ do_all,
    const float* __restrict__ lse_all,
    const float* __restrict__ delta_all,
    const void* __restrict__ seq_id,
    bf* __restrict__ dk_all,
    bf* __restrict__ dv_all,
    uint32_t B, uint32_t H, uint32_t L, uint8_t seq_id_kind,
    uint8_t do_is_bld,
    const uint8_t* __restrict__ key_mask_u8 = nullptr) {
  // 2-stage cp.async double-buffered BN=32 Q/dO (17.5 KiB total static SMEM <= 48 KiB).
  __shared__ __align__(16) uint4 sA[2][32 * 8];
  __shared__ __align__(16) uint4 sB[2][32 * 8];
  __shared__ int64_t s_kid[64];
  __shared__ int64_t s_qid[2][32];
  __shared__ float s_lse[2][32];
  __shared__ float s_D[2][32];

  const uint32_t n_tile = blockIdx.x;
  const uint32_t bh = blockIdx.y;
  const uint32_t b = bh / H;
  const uint32_t h = bh - b * H;
  const uint32_t n0 = n_tile * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t group = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t q_r = lane & 15u;
  const uint32_t q_half = lane >> 4;
  (void)B;

  const uint64_t bh_off = static_cast<uint64_t>(bh) * L * 64ULL;
  const bf* Q = q_all + bh_off;
  const bf* K = k_all + bh_off;
  const bf* V = v_all + bh_off;
  const bf* dO = do_all + (do_is_bld ? ((static_cast<uint64_t>(b) * L * H + h) * 64ULL) : bh_off);
  const uint64_t do_stride = do_is_bld ? (static_cast<uint64_t>(H) * 64ULL) : 64ULL;
  bf* dK = dk_all + bh_off;
  bf* dV = dv_all + bh_off;

  if (tid < 64u) {
    s_kid[tid] = read_k_id(seq_id, seq_id_kind, key_mask_u8, b, n0 + tid, L);
  }

  // Pipelined prologue: load both 32-row halves of (K, V) into sA[0..1], sB[0..1].
#pragma unroll
  for (uint32_t half = 0u; half < 2u; ++half) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + it * 128u;
      const uint32_t r = idx >> 3;
      const uint32_t c8 = idx & 7u;
      const uint32_t grow = n0 + half * 32u + r;
      const bool valid = (grow < L) && (read_k_id(seq_id, seq_id_kind, key_mask_u8, b, grow, L) >= 0LL);
      const uint64_t row_off = static_cast<uint64_t>(grow) * 64ULL + c8 * 8u;
      const uint32_t sw = static_cast<uint32_t>(swz64(static_cast<int>(r), static_cast<int>(c8)));
      cp_async16_z(smem_u32(sA[half] + sw), valid ? (K + row_off) : K, valid);
      cp_async16_z(smem_u32(sB[half] + sw), valid ? (V + row_off) : V, valid);
    }
    cp_async_commit();
  }

  uint32_t k_reg[4][4];
  uint32_t v_reg[4][4];
  cp_async_wait<1>();
  __syncthreads();
  if ((wid >> 1) == 0u) {
    const uint32_t local_row = (wid & 1u) * 16u;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const uint32_t sw = static_cast<uint32_t>(
          swz64(static_cast<int>(local_row + q_r), static_cast<int>(k16 * 2u + q_half)));
      ldmatrix_x4(k_reg[k16], smem_u32(sA[0] + sw));
      ldmatrix_x4(v_reg[k16], smem_u32(sB[0] + sw));
    }
  }
  cp_async_wait<0>();
  __syncthreads();
  if ((wid >> 1) == 1u) {
    const uint32_t local_row = (wid & 1u) * 16u;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const uint32_t sw = static_cast<uint32_t>(
          swz64(static_cast<int>(local_row + q_r), static_cast<int>(k16 * 2u + q_half)));
      ldmatrix_x4(k_reg[k16], smem_u32(sA[1] + sw));
      ldmatrix_x4(v_reg[k16], smem_u32(sB[1] + sw));
    }
  }
  __syncthreads();

  const uint32_t kr0 = n0 + wid * 16u + group;
  const uint32_t kr1 = kr0 + 8u;
  const int64_t kid0 = s_kid[wid * 16u + group];
  const int64_t kid1 = s_kid[wid * 16u + group + 8u];

  float dk_acc[8][4];
  float dv_acc[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    dk_acc[t][0] = dk_acc[t][1] = dk_acc[t][2] = dk_acc[t][3] = 0.0f;
    dv_acc[t][0] = dv_acc[t][1] = dv_acc[t][2] = dv_acc[t][3] = 0.0f;
  }

  const uint32_t num_tiles = (L + 31u) >> 5;
  auto issue_load_qd = [&](int buf, uint32_t m0) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + it * 128u;
      const uint32_t r = idx >> 3;
      const uint32_t c8 = idx & 7u;
      const uint32_t grow = m0 + r;
      const bool valid = (grow < L) && (read_q_id(seq_id, seq_id_kind, key_mask_u8, b, grow, L) >= 0LL);
      const uint64_t q_off = static_cast<uint64_t>(grow) * 64ULL + c8 * 8u;
      const uint64_t do_off = static_cast<uint64_t>(grow) * do_stride + c8 * 8u;
      const uint32_t sw = static_cast<uint32_t>(swz64(static_cast<int>(r), static_cast<int>(c8)));
      cp_async16_z(smem_u32(sA[buf] + sw), valid ? (Q + q_off) : Q, valid);
      cp_async16_z(smem_u32(sB[buf] + sw), valid ? (dO + do_off) : dO, valid);
    }
    if (tid < 32u) {
      const uint32_t qi = m0 + tid;
      const int64_t qid = read_q_id(seq_id, seq_id_kind, key_mask_u8, b, qi, L);
      s_qid[buf][tid] = qid;
      s_lse[buf][tid] = (qi < L && qid >= 0LL) ? lse_all[static_cast<uint64_t>(bh) * L + qi] : -INFINITY;
      s_D[buf][tid] = (qi < L && qid >= 0LL) ? delta_all[static_cast<uint64_t>(bh) * L + qi] : 0.0f;
    }
    cp_async_commit();
  };

  if (num_tiles > 0u) {
    issue_load_qd(0, 0u);
  }

  for (uint32_t nt = 0u; nt < num_tiles; ++nt) {
    const int cur = static_cast<int>(nt & 1u);
    const int nxt = cur ^ 1;
    const uint32_t m0 = nt * 32u;
    if (nt + 1u < num_tiles) {
      issue_load_qd(nxt, m0 + 32u);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
      if (m0 + static_cast<uint32_t>(m16 * 16) >= L) break;
      float st0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float st1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float dpt0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float dpt1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16) {
        uint32_t qf[4], dof[4];
        const uint32_t sw = static_cast<uint32_t>(
            swz64(static_cast<int>(m16 * 16 + q_r), static_cast<int>(k16 * 2u + q_half)));
        ldmatrix_x4(qf, smem_u32(sA[cur] + sw));
        ldmatrix_x4(dof, smem_u32(sB[cur] + sw));
        mma16816(st0, k_reg[k16], qf[0], qf[2]);
        mma16816(st1, k_reg[k16], qf[1], qf[3]);
        mma16816(dpt0, v_reg[k16], dof[0], dof[2]);
        mma16816(dpt1, v_reg[k16], dof[1], dof[3]);
      }

      const uint32_t c0 = static_cast<uint32_t>(m16 * 16) + 2u * tid4;
      const uint32_t c1 = c0 + 1u;
      const uint32_t c2 = c0 + 8u;
      const uint32_t c3 = c2 + 1u;
      const int64_t qid0 = s_qid[cur][c0], qid1 = s_qid[cur][c1], qid2 = s_qid[cur][c2], qid3 = s_qid[cur][c3];
      const float ls0 = s_lse[cur][c0], ls1 = s_lse[cur][c1], ls2 = s_lse[cur][c2], ls3 = s_lse[cur][c3];
      const float dc0 = s_D[cur][c0], dc1 = s_D[cur][c1], dc2 = s_D[cur][c2], dc3 = s_D[cur][c3];

      const bool kv0 = (kr0 < L) && (kid0 >= 0LL);
      const bool kv1 = (kr1 < L) && (kid1 >= 0LL);
      const bool cv0 = (m0 + c0 < L) && isfinite(ls0);
      const bool cv1 = (m0 + c1 < L) && isfinite(ls1);
      const bool cv2 = (m0 + c2 < L) && isfinite(ls2);
      const bool cv3 = (m0 + c3 < L) && isfinite(ls3);

      const bool v00 = kv0 && cv0 && (qid0 == kid0);
      const bool v01 = kv0 && cv1 && (qid1 == kid0);
      const bool v02 = kv0 && cv2 && (qid2 == kid0);
      const bool v03 = kv0 && cv3 && (qid3 == kid0);
      const bool v10 = kv1 && cv0 && (qid0 == kid1);
      const bool v11 = kv1 && cv1 && (qid1 == kid1);
      const bool v12 = kv1 && cv2 && (qid2 == kid1);
      const bool v13 = kv1 && cv3 && (qid3 == kid1);
      if (!__any_sync(0xffffffffu, v00 | v01 | v02 | v03 | v10 | v11 | v12 | v13)) continue;

      const float p00 = v00 ? exp2_ftz(st0[0] * kAttnScale64Log2E - ls0 * kLog2E) : 0.0f;
      const float p01 = v01 ? exp2_ftz(st0[1] * kAttnScale64Log2E - ls1 * kLog2E) : 0.0f;
      const float p02 = v02 ? exp2_ftz(st1[0] * kAttnScale64Log2E - ls2 * kLog2E) : 0.0f;
      const float p03 = v03 ? exp2_ftz(st1[1] * kAttnScale64Log2E - ls3 * kLog2E) : 0.0f;
      const float p10 = v10 ? exp2_ftz(st0[2] * kAttnScale64Log2E - ls0 * kLog2E) : 0.0f;
      const float p11 = v11 ? exp2_ftz(st0[3] * kAttnScale64Log2E - ls1 * kLog2E) : 0.0f;
      const float p12 = v12 ? exp2_ftz(st1[2] * kAttnScale64Log2E - ls2 * kLog2E) : 0.0f;
      const float p13 = v13 ? exp2_ftz(st1[3] * kAttnScale64Log2E - ls3 * kLog2E) : 0.0f;

      const float ds00 = v00 ? (p00 * (dpt0[0] - dc0) * kAttnScale64) : 0.0f;
      const float ds01 = v01 ? (p01 * (dpt0[1] - dc1) * kAttnScale64) : 0.0f;
      const float ds02 = v02 ? (p02 * (dpt1[0] - dc2) * kAttnScale64) : 0.0f;
      const float ds03 = v03 ? (p03 * (dpt1[1] - dc3) * kAttnScale64) : 0.0f;
      const float ds10 = v10 ? (p10 * (dpt0[2] - dc0) * kAttnScale64) : 0.0f;
      const float ds11 = v11 ? (p11 * (dpt0[3] - dc1) * kAttnScale64) : 0.0f;
      const float ds12 = v12 ? (p12 * (dpt1[2] - dc2) * kAttnScale64) : 0.0f;
      const float ds13 = v13 ? (p13 * (dpt1[3] - dc3) * kAttnScale64) : 0.0f;

      uint32_t pt_a[4], dst_a[4];
      pt_a[0] = pack_bf16x2(p00, p01);
      pt_a[1] = pack_bf16x2(p10, p11);
      pt_a[2] = pack_bf16x2(p02, p03);
      pt_a[3] = pack_bf16x2(p12, p13);
      dst_a[0] = pack_bf16x2(ds00, ds01);
      dst_a[1] = pack_bf16x2(ds10, ds11);
      dst_a[2] = pack_bf16x2(ds02, ds03);
      dst_a[3] = pack_bf16x2(ds12, ds13);

#pragma unroll
      for (int d16 = 0; d16 < 4; ++d16) {
        uint32_t qt[4], dot[4];
        const uint32_t sw = static_cast<uint32_t>(
            swz64(static_cast<int>(m16 * 16 + q_r), static_cast<int>(d16 * 2 + q_half)));
        ldmatrix_x4_trans(qt, smem_u32(sA[cur] + sw));
        ldmatrix_x4_trans(dot, smem_u32(sB[cur] + sw));
        mma16816(dv_acc[d16 * 2 + 0], pt_a, dot[0], dot[1]);
        mma16816(dv_acc[d16 * 2 + 1], pt_a, dot[2], dot[3]);
        mma16816(dk_acc[d16 * 2 + 0], dst_a, qt[0], qt[1]);
        mma16816(dk_acc[d16 * 2 + 1], dst_a, qt[2], qt[3]);
      }
    }
    __syncthreads();
  }

  if (kr0 < L) {
    uint32_t* pk0 = reinterpret_cast<uint32_t*>(dK + static_cast<uint64_t>(kr0) * 64ULL);
    uint32_t* pv0 = reinterpret_cast<uint32_t*>(dV + static_cast<uint64_t>(kr0) * 64ULL);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      pk0[t * 4 + tid4] = pack_bf16x2(dk_acc[t][0], dk_acc[t][1]);
      pv0[t * 4 + tid4] = pack_bf16x2(dv_acc[t][0], dv_acc[t][1]);
    }
  }
  if (kr1 < L) {
    uint32_t* pk1 = reinterpret_cast<uint32_t*>(dK + static_cast<uint64_t>(kr1) * 64ULL);
    uint32_t* pv1 = reinterpret_cast<uint32_t*>(dV + static_cast<uint64_t>(kr1) * 64ULL);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      pk1[t * 4 + tid4] = pack_bf16x2(dk_acc[t][2], dk_acc[t][3]);
      pv1[t * 4 + tid4] = pack_bf16x2(dv_acc[t][2], dv_acc[t][3]);
    }
  }
}

__global__ void __launch_bounds__(256) esmc_rope_qkln_bwd_kernel(
    const bf* __restrict__ qkv_bf16,
    const float* __restrict__ b_qkv_opt,
    const bf* __restrict__ dq_all,
    const bf* __restrict__ dk_all,
    const bf* __restrict__ dv_all,
    const float* __restrict__ q_ln_w,
    const float* __restrict__ k_ln_w,
    const float* __restrict__ rope_cos_sin,
    bf* __restrict__ dqkv_out,
    uint32_t B, uint32_t L, uint32_t H,
    float eps,
    uint8_t use_qk_ln) {
  __shared__ float smem[32];
  const uint32_t tok = blockIdx.x;
  const uint32_t M = B * L;
  if (tok >= M) return;

  const uint32_t b = tok / L;
  const uint32_t t = tok - b * L;
  const uint32_t d = H * 64u;
  bf* dq_row = dqkv_out + static_cast<uint64_t>(tok) * (3ULL * d);
  bf* dk_row = dq_row + d;
  bf* dv_row = dk_row + d;

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const float* cs_row = rope_cos_sin + static_cast<uint64_t>(t) * 64ULL;
  const float cos_v = cs_row[lane];
  const float sin_v = cs_row[32u + lane];
  const uint64_t bh_base = static_cast<uint64_t>(b) * H;

  if (!use_qk_ln) {
    for (uint32_t h = wid; h < H; h += 8u) {
      const uint32_t c0 = h * 64u + lane;
      const uint32_t c1 = c0 + 32u;
      const uint64_t src_off = ((bh_base + h) * L + t) * 64ULL;

      const float dq0 = __bfloat162float(dq_all[src_off + lane]);
      const float dq1 = __bfloat162float(dq_all[src_off + lane + 32u]);
      dq_row[c0] = __float2bfloat16_rn(fmaf(dq0, cos_v,  dq1 * sin_v));
      dq_row[c1] = __float2bfloat16_rn(fmaf(dq1, cos_v, -dq0 * sin_v));

      const float dk0 = __bfloat162float(dk_all[src_off + lane]);
      const float dk1 = __bfloat162float(dk_all[src_off + lane + 32u]);
      dk_row[c0] = __float2bfloat16_rn(fmaf(dk0, cos_v,  dk1 * sin_v));
      dk_row[c1] = __float2bfloat16_rn(fmaf(dk1, cos_v, -dk0 * sin_v));

      dv_row[c0] = dv_all[src_off + lane];
      dv_row[c1] = dv_all[src_off + lane + 32u];
    }
    return;
  }

  const bf* q_row = qkv_bf16 + static_cast<uint64_t>(tok) * (3ULL * d);
  const bf* k_row = q_row + d;

  // Vectorized single-pass register-cached QK-LN + RoPE backward for H <= 64 (ESMC-300M/600M/6B):
  //   Loads q, k, dq, dk ONCE as uint4 (zero HBM re-reads!), centered FP32 variance, uint4 stores!
  if (H <= 64u && dev_aligned16(qkv_bf16) && dev_aligned16(dq_all) && dev_aligned16(dk_all) &&
      dev_aligned16(dv_all) && dev_aligned16(dqkv_out) && dev_aligned16(q_ln_w) &&
      dev_aligned16(k_ln_w) && (!b_qkv_opt || dev_aligned16(b_qkv_opt))) {
    const uint32_t h = threadIdx.x >> 2;
    const uint32_t c4 = threadIdx.x & 3u;
    const uint32_t c_lo = c4 * 8u;
    const uint32_t c_hi = c_lo + 32u;
    const bool active = (h < H);
    const uint32_t c0 = h * 64u + c_lo;
    const uint32_t c1 = c0 + 32u;
    const uint64_t src_off = ((bh_base + h) * L + t) * 64ULL;

    uint4 q0_u{}, q1_u{}, k0_u{}, k1_u{};
    float sum_q = 0.0f, sum_k = 0.0f;
    if (active) {
      q0_u = __ldg(reinterpret_cast<const uint4*>(q_row + c0));
      q1_u = __ldg(reinterpret_cast<const uint4*>(q_row + c1));
      k0_u = __ldg(reinterpret_cast<const uint4*>(k_row + c0));
      k1_u = __ldg(reinterpret_cast<const uint4*>(k_row + c1));
      const bf* q0p = reinterpret_cast<const bf*>(&q0_u);
      const bf* q1p = reinterpret_cast<const bf*>(&q1_u);
      const bf* k0p = reinterpret_cast<const bf*>(&k0_u);
      const bf* k1p = reinterpret_cast<const bf*>(&k1_u);
      if (b_qkv_opt) {
        const esmc_f4 bq0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0));
        const esmc_f4 bq0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0 + 4u));
        const esmc_f4 bq1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1));
        const esmc_f4 bq1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1 + 4u));
        const esmc_f4 bk0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0));
        const esmc_f4 bk0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0 + 4u));
        const esmc_f4 bk1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1));
        const esmc_f4 bk1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1 + 4u));
        const float bq0[8] = {bq0a.x, bq0a.y, bq0a.z, bq0a.w, bq0b.x, bq0b.y, bq0b.z, bq0b.w};
        const float bq1[8] = {bq1a.x, bq1a.y, bq1a.z, bq1a.w, bq1b.x, bq1b.y, bq1b.z, bq1b.w};
        const float bk0[8] = {bk0a.x, bk0a.y, bk0a.z, bk0a.w, bk0b.x, bk0b.y, bk0b.z, bk0b.w};
        const float bk1[8] = {bk1a.x, bk1a.y, bk1a.z, bk1a.w, bk1b.x, bk1b.y, bk1b.z, bk1b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sum_q += (__bfloat162float(q0p[i]) + bq0[i]) + (__bfloat162float(q1p[i]) + bq1[i]);
          sum_k += (__bfloat162float(k0p[i]) + bk0[i]) + (__bfloat162float(k1p[i]) + bk1[i]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sum_q += __bfloat162float(q0p[i]) + __bfloat162float(q1p[i]);
          sum_k += __bfloat162float(k0p[i]) + __bfloat162float(k1p[i]);
        }
      }
    }
    float tot_sq, tot_sk;
    block_sum2_256(sum_q, sum_k, smem, &tot_sq, &tot_sk);
    const float inv_d = 1.0f / static_cast<float>(d);
    const float mean_q = tot_sq * inv_d;
    const float mean_k = tot_sk * inv_d;

    float var_q = 0.0f, var_k = 0.0f;
    if (active) {
      const bf* q0p = reinterpret_cast<const bf*>(&q0_u);
      const bf* q1p = reinterpret_cast<const bf*>(&q1_u);
      const bf* k0p = reinterpret_cast<const bf*>(&k0_u);
      const bf* k1p = reinterpret_cast<const bf*>(&k1_u);
      if (b_qkv_opt) {
        const esmc_f4 bq0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0));
        const esmc_f4 bq0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0 + 4u));
        const esmc_f4 bq1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1));
        const esmc_f4 bq1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1 + 4u));
        const esmc_f4 bk0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0));
        const esmc_f4 bk0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0 + 4u));
        const esmc_f4 bk1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1));
        const esmc_f4 bk1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1 + 4u));
        const float bq0[8] = {bq0a.x, bq0a.y, bq0a.z, bq0a.w, bq0b.x, bq0b.y, bq0b.z, bq0b.w};
        const float bq1[8] = {bq1a.x, bq1a.y, bq1a.z, bq1a.w, bq1b.x, bq1b.y, bq1b.z, bq1b.w};
        const float bk0[8] = {bk0a.x, bk0a.y, bk0a.z, bk0a.w, bk0b.x, bk0b.y, bk0b.z, bk0b.w};
        const float bk1[8] = {bk1a.x, bk1a.y, bk1a.z, bk1a.w, bk1b.x, bk1b.y, bk1b.z, bk1b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float dq0 = (__bfloat162float(q0p[i]) + bq0[i]) - mean_q;
          const float dq1 = (__bfloat162float(q1p[i]) + bq1[i]) - mean_q;
          const float dk0 = (__bfloat162float(k0p[i]) + bk0[i]) - mean_k;
          const float dk1 = (__bfloat162float(k1p[i]) + bk1[i]) - mean_k;
          var_q = fmaf(dq1, dq1, fmaf(dq0, dq0, var_q));
          var_k = fmaf(dk1, dk1, fmaf(dk0, dk0, var_k));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float dq0 = __bfloat162float(q0p[i]) - mean_q;
          const float dq1 = __bfloat162float(q1p[i]) - mean_q;
          const float dk0 = __bfloat162float(k0p[i]) - mean_k;
          const float dk1 = __bfloat162float(k1p[i]) - mean_k;
          var_q = fmaf(dq1, dq1, fmaf(dq0, dq0, var_q));
          var_k = fmaf(dk1, dk1, fmaf(dk0, dk0, var_k));
        }
      }
    }
    float tot_vq, tot_vk;
    block_sum2_256(var_q, var_k, smem, &tot_vq, &tot_vk);
    const float rstd_q = rsqrtf(tot_vq * inv_d + eps);
    const float rstd_k = rsqrtf(tot_vk * inv_d + eps);

    uint4 dq0_u{}, dq1_u{}, dk0_u{}, dk1_u{};
    float gsum_q = 0.0f, gxh_q = 0.0f, gsum_k = 0.0f, gxh_k = 0.0f;
    if (active) {
      const esmc_f4 cos_a = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + c_lo));
      const esmc_f4 cos_b = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + c_lo + 4u));
      const esmc_f4 sin_a = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + 32u + c_lo));
      const esmc_f4 sin_b = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + 32u + c_lo + 4u));
      const float cos_arr[8] = {cos_a.x, cos_a.y, cos_a.z, cos_a.w, cos_b.x, cos_b.y, cos_b.z, cos_b.w};
      const float sin_arr[8] = {sin_a.x, sin_a.y, sin_a.z, sin_a.w, sin_b.x, sin_b.y, sin_b.z, sin_b.w};
      const esmc_f4 qw0a = __ldg(reinterpret_cast<const esmc_f4*>(q_ln_w + c0));
      const esmc_f4 qw0b = __ldg(reinterpret_cast<const esmc_f4*>(q_ln_w + c0 + 4u));
      const esmc_f4 qw1a = __ldg(reinterpret_cast<const esmc_f4*>(q_ln_w + c1));
      const esmc_f4 qw1b = __ldg(reinterpret_cast<const esmc_f4*>(q_ln_w + c1 + 4u));
      const esmc_f4 kw0a = __ldg(reinterpret_cast<const esmc_f4*>(k_ln_w + c0));
      const esmc_f4 kw0b = __ldg(reinterpret_cast<const esmc_f4*>(k_ln_w + c0 + 4u));
      const esmc_f4 kw1a = __ldg(reinterpret_cast<const esmc_f4*>(k_ln_w + c1));
      const esmc_f4 kw1b = __ldg(reinterpret_cast<const esmc_f4*>(k_ln_w + c1 + 4u));
      const float qw0[8] = {qw0a.x, qw0a.y, qw0a.z, qw0a.w, qw0b.x, qw0b.y, qw0b.z, qw0b.w};
      const float qw1[8] = {qw1a.x, qw1a.y, qw1a.z, qw1a.w, qw1b.x, qw1b.y, qw1b.z, qw1b.w};
      const float kw0[8] = {kw0a.x, kw0a.y, kw0a.z, kw0a.w, kw0b.x, kw0b.y, kw0b.z, kw0b.w};
      const float kw1[8] = {kw1a.x, kw1a.y, kw1a.z, kw1a.w, kw1b.x, kw1b.y, kw1b.z, kw1b.w};

      dq0_u = __ldg(reinterpret_cast<const uint4*>(dq_all + src_off + c_lo));
      dq1_u = __ldg(reinterpret_cast<const uint4*>(dq_all + src_off + c_hi));
      dk0_u = __ldg(reinterpret_cast<const uint4*>(dk_all + src_off + c_lo));
      dk1_u = __ldg(reinterpret_cast<const uint4*>(dk_all + src_off + c_hi));
      const bf* q0p = reinterpret_cast<const bf*>(&q0_u);
      const bf* q1p = reinterpret_cast<const bf*>(&q1_u);
      const bf* k0p = reinterpret_cast<const bf*>(&k0_u);
      const bf* k1p = reinterpret_cast<const bf*>(&k1_u);
      const bf* dq0p = reinterpret_cast<const bf*>(&dq0_u);
      const bf* dq1p = reinterpret_cast<const bf*>(&dq1_u);
      const bf* dk0p = reinterpret_cast<const bf*>(&dk0_u);
      const bf* dk1p = reinterpret_cast<const bf*>(&dk1_u);

      if (b_qkv_opt) {
        const esmc_f4 bq0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0));
        const esmc_f4 bq0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0 + 4u));
        const esmc_f4 bq1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1));
        const esmc_f4 bq1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1 + 4u));
        const esmc_f4 bk0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0));
        const esmc_f4 bk0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0 + 4u));
        const esmc_f4 bk1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1));
        const esmc_f4 bk1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1 + 4u));
        const float bq0[8] = {bq0a.x, bq0a.y, bq0a.z, bq0a.w, bq0b.x, bq0b.y, bq0b.z, bq0b.w};
        const float bq1[8] = {bq1a.x, bq1a.y, bq1a.z, bq1a.w, bq1b.x, bq1b.y, bq1b.z, bq1b.w};
        const float bk0[8] = {bk0a.x, bk0a.y, bk0a.z, bk0a.w, bk0b.x, bk0b.y, bk0b.z, bk0b.w};
        const float bk1[8] = {bk1a.x, bk1a.y, bk1a.z, bk1a.w, bk1b.x, bk1b.y, bk1b.z, bk1b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float cv = cos_arr[i], sv = sin_arr[i];
          const float r_dq0 = __bfloat162float(dq0p[i]), r_dq1 = __bfloat162float(dq1p[i]);
          const float qg0 = fmaf(r_dq0, cv, r_dq1 * sv) * qw0[i];
          const float qg1 = fmaf(r_dq1, cv, -r_dq0 * sv) * qw1[i];
          const float qxh0 = ((__bfloat162float(q0p[i]) + bq0[i]) - mean_q) * rstd_q;
          const float qxh1 = ((__bfloat162float(q1p[i]) + bq1[i]) - mean_q) * rstd_q;
          gsum_q += qg0 + qg1;
          gxh_q = fmaf(qg0, qxh0, fmaf(qg1, qxh1, gxh_q));

          const float r_dk0 = __bfloat162float(dk0p[i]), r_dk1 = __bfloat162float(dk1p[i]);
          const float kg0 = fmaf(r_dk0, cv, r_dk1 * sv) * kw0[i];
          const float kg1 = fmaf(r_dk1, cv, -r_dk0 * sv) * kw1[i];
          const float kxh0 = ((__bfloat162float(k0p[i]) + bk0[i]) - mean_k) * rstd_k;
          const float kxh1 = ((__bfloat162float(k1p[i]) + bk1[i]) - mean_k) * rstd_k;
          gsum_k += kg0 + kg1;
          gxh_k = fmaf(kg0, kxh0, fmaf(kg1, kxh1, gxh_k));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float cv = cos_arr[i], sv = sin_arr[i];
          const float r_dq0 = __bfloat162float(dq0p[i]), r_dq1 = __bfloat162float(dq1p[i]);
          const float qg0 = fmaf(r_dq0, cv, r_dq1 * sv) * qw0[i];
          const float qg1 = fmaf(r_dq1, cv, -r_dq0 * sv) * qw1[i];
          const float qxh0 = (__bfloat162float(q0p[i]) - mean_q) * rstd_q;
          const float qxh1 = (__bfloat162float(q1p[i]) - mean_q) * rstd_q;
          gsum_q += qg0 + qg1;
          gxh_q = fmaf(qg0, qxh0, fmaf(qg1, qxh1, gxh_q));

          const float r_dk0 = __bfloat162float(dk0p[i]), r_dk1 = __bfloat162float(dk1p[i]);
          const float kg0 = fmaf(r_dk0, cv, r_dk1 * sv) * kw0[i];
          const float kg1 = fmaf(r_dk1, cv, -r_dk0 * sv) * kw1[i];
          const float kxh0 = (__bfloat162float(k0p[i]) - mean_k) * rstd_k;
          const float kxh1 = (__bfloat162float(k1p[i]) - mean_k) * rstd_k;
          gsum_k += kg0 + kg1;
          gxh_k = fmaf(kg0, kxh0, fmaf(kg1, kxh1, gxh_k));
        }
      }
    }
    float t1, t2, t3, t4;
    block_sum4_256(gsum_q, gxh_q, gsum_k, gxh_k, smem, &t1, &t2, &t3, &t4);
    if (!active) return;

    const float c1_q = t1 * inv_d, c2_q = t2 * inv_d;
    const float c1_k = t3 * inv_d, c2_k = t4 * inv_d;
    const esmc_f4 cos_a = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + c_lo));
    const esmc_f4 cos_b = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + c_lo + 4u));
    const esmc_f4 sin_a = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + 32u + c_lo));
    const esmc_f4 sin_b = __ldg(reinterpret_cast<const esmc_f4*>(cs_row + 32u + c_lo + 4u));
    const float cos_arr[8] = {cos_a.x, cos_a.y, cos_a.z, cos_a.w, cos_b.x, cos_b.y, cos_b.z, cos_b.w};
    const float sin_arr[8] = {sin_a.x, sin_a.y, sin_a.z, sin_a.w, sin_b.x, sin_b.y, sin_b.z, sin_b.w};
    const esmc_f4 qw0a = __ldg(reinterpret_cast<const esmc_f4*>(q_ln_w + c0));
    const esmc_f4 qw0b = __ldg(reinterpret_cast<const esmc_f4*>(q_ln_w + c0 + 4u));
    const esmc_f4 qw1a = __ldg(reinterpret_cast<const esmc_f4*>(q_ln_w + c1));
    const esmc_f4 qw1b = __ldg(reinterpret_cast<const esmc_f4*>(q_ln_w + c1 + 4u));
    const esmc_f4 kw0a = __ldg(reinterpret_cast<const esmc_f4*>(k_ln_w + c0));
    const esmc_f4 kw0b = __ldg(reinterpret_cast<const esmc_f4*>(k_ln_w + c0 + 4u));
    const esmc_f4 kw1a = __ldg(reinterpret_cast<const esmc_f4*>(k_ln_w + c1));
    const esmc_f4 kw1b = __ldg(reinterpret_cast<const esmc_f4*>(k_ln_w + c1 + 4u));
    const float qw0[8] = {qw0a.x, qw0a.y, qw0a.z, qw0a.w, qw0b.x, qw0b.y, qw0b.z, qw0b.w};
    const float qw1[8] = {qw1a.x, qw1a.y, qw1a.z, qw1a.w, qw1b.x, qw1b.y, qw1b.z, qw1b.w};
    const float kw0[8] = {kw0a.x, kw0a.y, kw0a.z, kw0a.w, kw0b.x, kw0b.y, kw0b.z, kw0b.w};
    const float kw1[8] = {kw1a.x, kw1a.y, kw1a.z, kw1a.w, kw1b.x, kw1b.y, kw1b.z, kw1b.w};

    const bf* q0p = reinterpret_cast<const bf*>(&q0_u);
    const bf* q1p = reinterpret_cast<const bf*>(&q1_u);
    const bf* k0p = reinterpret_cast<const bf*>(&k0_u);
    const bf* k1p = reinterpret_cast<const bf*>(&k1_u);
    const bf* dq0p = reinterpret_cast<const bf*>(&dq0_u);
    const bf* dq1p = reinterpret_cast<const bf*>(&dq1_u);
    const bf* dk0p = reinterpret_cast<const bf*>(&dk0_u);
    const bf* dk1p = reinterpret_cast<const bf*>(&dk1_u);
    uint4 odq0_u, odq1_u, odk0_u, odk1_u;
    bf* odq0p = reinterpret_cast<bf*>(&odq0_u);
    bf* odq1p = reinterpret_cast<bf*>(&odq1_u);
    bf* odk0p = reinterpret_cast<bf*>(&odk0_u);
    bf* odk1p = reinterpret_cast<bf*>(&odk1_u);
    if (b_qkv_opt) {
      const esmc_f4 bq0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0));
      const esmc_f4 bq0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c0 + 4u));
      const esmc_f4 bq1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1));
      const esmc_f4 bq1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + c1 + 4u));
      const esmc_f4 bk0a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0));
      const esmc_f4 bk0b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c0 + 4u));
      const esmc_f4 bk1a = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1));
      const esmc_f4 bk1b = __ldg(reinterpret_cast<const esmc_f4*>(b_qkv_opt + d + c1 + 4u));
      const float bq0[8] = {bq0a.x, bq0a.y, bq0a.z, bq0a.w, bq0b.x, bq0b.y, bq0b.z, bq0b.w};
      const float bq1[8] = {bq1a.x, bq1a.y, bq1a.z, bq1a.w, bq1b.x, bq1b.y, bq1b.z, bq1b.w};
      const float bk0[8] = {bk0a.x, bk0a.y, bk0a.z, bk0a.w, bk0b.x, bk0b.y, bk0b.z, bk0b.w};
      const float bk1[8] = {bk1a.x, bk1a.y, bk1a.z, bk1a.w, bk1b.x, bk1b.y, bk1b.z, bk1b.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float cv = cos_arr[i], sv = sin_arr[i];
        const float r_dq0 = __bfloat162float(dq0p[i]), r_dq1 = __bfloat162float(dq1p[i]);
        const float qxh0 = ((__bfloat162float(q0p[i]) + bq0[i]) - mean_q) * rstd_q;
        const float qxh1 = ((__bfloat162float(q1p[i]) + bq1[i]) - mean_q) * rstd_q;
        odq0p[i] = __float2bfloat16_rn(rstd_q * (fmaf(r_dq0, cv, r_dq1 * sv) * qw0[i] - c1_q - qxh0 * c2_q));
        odq1p[i] = __float2bfloat16_rn(rstd_q * (fmaf(r_dq1, cv, -r_dq0 * sv) * qw1[i] - c1_q - qxh1 * c2_q));

        const float r_dk0 = __bfloat162float(dk0p[i]), r_dk1 = __bfloat162float(dk1p[i]);
        const float kxh0 = ((__bfloat162float(k0p[i]) + bk0[i]) - mean_k) * rstd_k;
        const float kxh1 = ((__bfloat162float(k1p[i]) + bk1[i]) - mean_k) * rstd_k;
        odk0p[i] = __float2bfloat16_rn(rstd_k * (fmaf(r_dk0, cv, r_dk1 * sv) * kw0[i] - c1_k - kxh0 * c2_k));
        odk1p[i] = __float2bfloat16_rn(rstd_k * (fmaf(r_dk1, cv, -r_dk0 * sv) * kw1[i] - c1_k - kxh1 * c2_k));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float cv = cos_arr[i], sv = sin_arr[i];
        const float r_dq0 = __bfloat162float(dq0p[i]), r_dq1 = __bfloat162float(dq1p[i]);
        const float qxh0 = (__bfloat162float(q0p[i]) - mean_q) * rstd_q;
        const float qxh1 = (__bfloat162float(q1p[i]) - mean_q) * rstd_q;
        odq0p[i] = __float2bfloat16_rn(rstd_q * (fmaf(r_dq0, cv, r_dq1 * sv) * qw0[i] - c1_q - qxh0 * c2_q));
        odq1p[i] = __float2bfloat16_rn(rstd_q * (fmaf(r_dq1, cv, -r_dq0 * sv) * qw1[i] - c1_q - qxh1 * c2_q));

        const float r_dk0 = __bfloat162float(dk0p[i]), r_dk1 = __bfloat162float(dk1p[i]);
        const float kxh0 = (__bfloat162float(k0p[i]) - mean_k) * rstd_k;
        const float kxh1 = (__bfloat162float(k1p[i]) - mean_k) * rstd_k;
        odk0p[i] = __float2bfloat16_rn(rstd_k * (fmaf(r_dk0, cv, r_dk1 * sv) * kw0[i] - c1_k - kxh0 * c2_k));
        odk1p[i] = __float2bfloat16_rn(rstd_k * (fmaf(r_dk1, cv, -r_dk0 * sv) * kw1[i] - c1_k - kxh1 * c2_k));
      }
    }
    const uint4 dv0_u = __ldg(reinterpret_cast<const uint4*>(dv_all + src_off + c_lo));
    const uint4 dv1_u = __ldg(reinterpret_cast<const uint4*>(dv_all + src_off + c_hi));
    *reinterpret_cast<uint4*>(dq_row + c0) = odq0_u;
    *reinterpret_cast<uint4*>(dq_row + c1) = odq1_u;
    *reinterpret_cast<uint4*>(dk_row + c0) = odk0_u;
    *reinterpret_cast<uint4*>(dk_row + c1) = odk1_u;
    *reinterpret_cast<uint4*>(dv_row + c0) = dv0_u;
    *reinterpret_cast<uint4*>(dv_row + c1) = dv1_u;
    return;
  }

  float sum_q = 0.0f, sq_q = 0.0f, sum_k = 0.0f, sq_k = 0.0f;
  for (uint32_t c = threadIdx.x; c < d; c += 256u) {
    const float qv = __bfloat162float(q_row[c]) + (b_qkv_opt ? b_qkv_opt[c] : 0.0f);
    const float kv = __bfloat162float(k_row[c]) + (b_qkv_opt ? b_qkv_opt[d + c] : 0.0f);
    sum_q += qv;
    sq_q = fmaf(qv, qv, sq_q);
    sum_k += kv;
    sq_k = fmaf(kv, kv, sq_k);
  }
  float tot_sq, tot_sq_q, tot_sk, tot_sq_k;
  block_sum4_256(sum_q, sq_q, sum_k, sq_k, smem, &tot_sq, &tot_sq_q, &tot_sk, &tot_sq_k);
  const float inv_d = 1.0f / static_cast<float>(d);
  const float mean_q = tot_sq * inv_d;
  const float rstd_q = rsqrtf(fmaxf(tot_sq_q * inv_d - mean_q * mean_q, 0.0f) + eps);
  const float mean_k = tot_sk * inv_d;
  const float rstd_k = rsqrtf(fmaxf(tot_sq_k * inv_d - mean_k * mean_k, 0.0f) + eps);

  float gsum_q = 0.0f, gxh_q = 0.0f, gsum_k = 0.0f, gxh_k = 0.0f;
  for (uint32_t h = wid; h < H; h += 8u) {
    const uint32_t c0 = h * 64u + lane;
    const uint32_t c1 = c0 + 32u;
    const uint64_t src_off = ((bh_base + h) * L + t) * 64ULL;

    const float dq0 = __bfloat162float(dq_all[src_off + lane]);
    const float dq1 = __bfloat162float(dq_all[src_off + lane + 32u]);
    const float dqp0 = fmaf(dq0, cos_v, dq1 * sin_v);
    const float dqp1 = fmaf(dq1, cos_v, -dq0 * sin_v);
    const float qv0 = __bfloat162float(q_row[c0]) + (b_qkv_opt ? b_qkv_opt[c0] : 0.0f);
    const float qv1 = __bfloat162float(q_row[c1]) + (b_qkv_opt ? b_qkv_opt[c1] : 0.0f);
    const float qxh0 = (qv0 - mean_q) * rstd_q;
    const float qxh1 = (qv1 - mean_q) * rstd_q;
    const float qg0 = dqp0 * q_ln_w[c0];
    const float qg1 = dqp1 * q_ln_w[c1];
    gsum_q += qg0 + qg1;
    gxh_q = fmaf(qg0, qxh0, fmaf(qg1, qxh1, gxh_q));

    const float dk0 = __bfloat162float(dk_all[src_off + lane]);
    const float dk1 = __bfloat162float(dk_all[src_off + lane + 32u]);
    const float dkp0 = fmaf(dk0, cos_v, dk1 * sin_v);
    const float dkp1 = fmaf(dk1, cos_v, -dk0 * sin_v);
    const float kv0 = __bfloat162float(k_row[c0]) + (b_qkv_opt ? b_qkv_opt[d + c0] : 0.0f);
    const float kv1 = __bfloat162float(k_row[c1]) + (b_qkv_opt ? b_qkv_opt[d + c1] : 0.0f);
    const float kxh0 = (kv0 - mean_k) * rstd_k;
    const float kxh1 = (kv1 - mean_k) * rstd_k;
    const float kg0 = dkp0 * k_ln_w[c0];
    const float kg1 = dkp1 * k_ln_w[c1];
    gsum_k += kg0 + kg1;
    gxh_k = fmaf(kg0, kxh0, fmaf(kg1, kxh1, gxh_k));
  }
  float t1, t2, t3, t4;
  block_sum4_256(gsum_q, gxh_q, gsum_k, gxh_k, smem, &t1, &t2, &t3, &t4);
  const float c1_q = t1 * inv_d, c2_q = t2 * inv_d;
  const float c1_k = t3 * inv_d, c2_k = t4 * inv_d;

  for (uint32_t h = wid; h < H; h += 8u) {
    const uint32_t c0 = h * 64u + lane;
    const uint32_t c1 = c0 + 32u;
    const uint64_t src_off = ((bh_base + h) * L + t) * 64ULL;

    const float dq0 = __bfloat162float(dq_all[src_off + lane]);
    const float dq1 = __bfloat162float(dq_all[src_off + lane + 32u]);
    const float dqp0 = fmaf(dq0, cos_v, dq1 * sin_v);
    const float dqp1 = fmaf(dq1, cos_v, -dq0 * sin_v);
    const float qv0 = __bfloat162float(q_row[c0]) + (b_qkv_opt ? b_qkv_opt[c0] : 0.0f);
    const float qv1 = __bfloat162float(q_row[c1]) + (b_qkv_opt ? b_qkv_opt[c1] : 0.0f);
    const float qxh0 = (qv0 - mean_q) * rstd_q;
    const float qxh1 = (qv1 - mean_q) * rstd_q;
    dq_row[c0] = __float2bfloat16_rn(rstd_q * (dqp0 * q_ln_w[c0] - c1_q - qxh0 * c2_q));
    dq_row[c1] = __float2bfloat16_rn(rstd_q * (dqp1 * q_ln_w[c1] - c1_q - qxh1 * c2_q));

    const float dk0 = __bfloat162float(dk_all[src_off + lane]);
    const float dk1 = __bfloat162float(dk_all[src_off + lane + 32u]);
    const float dkp0 = fmaf(dk0, cos_v, dk1 * sin_v);
    const float dkp1 = fmaf(dk1, cos_v, -dk0 * sin_v);
    const float kv0 = __bfloat162float(k_row[c0]) + (b_qkv_opt ? b_qkv_opt[d + c0] : 0.0f);
    const float kv1 = __bfloat162float(k_row[c1]) + (b_qkv_opt ? b_qkv_opt[d + c1] : 0.0f);
    const float kxh0 = (kv0 - mean_k) * rstd_k;
    const float kxh1 = (kv1 - mean_k) * rstd_k;
    dk_row[c0] = __float2bfloat16_rn(rstd_k * (dkp0 * k_ln_w[c0] - c1_k - kxh0 * c2_k));
    dk_row[c1] = __float2bfloat16_rn(rstd_k * (dkp1 * k_ln_w[c1] - c1_k - kxh1 * c2_k));

    dv_row[c0] = dv_all[src_off + lane];
    dv_row[c1] = dv_all[src_off + lane + 32u];
  }
}

// Recompute centered FP32 LN stats from FP32 x (T0_COMPACT), accumulate into FP32 dx_res,
// and optionally emit scaled BF16 delta/dx_in directly from registers (zero extra HBM pass!).
__global__ void __launch_bounds__(256) esmc_ln_bwd_accum_kernel(
    const float* __restrict__ x_in,
    const bf* __restrict__ dx_norm_bf16,
    const float* __restrict__ ln_w,
    float* __restrict__ dx_res_fp32,
    uint32_t M, uint32_t d, float eps,
    bf* __restrict__ delta_bf16_opt = nullptr,
    float delta_scale = 1.0f,
    uint8_t write_dx_res = 1u) {
  __shared__ float smem[32];
  const uint32_t tok = blockIdx.x;
  if (tok >= M) return;
  const uint64_t row_off = static_cast<uint64_t>(tok) * d;
  const float* xr = x_in + row_off;
  const bf* dy_r = dx_norm_bf16 + row_off;
  float* dx_r = dx_res_fp32 + row_off;
  const float inv_d = 1.0f / static_cast<float>(d);

  constexpr int kMaxVec4 = 4;  // Up to 4 * 256 * 4 = 4096 floats.
  const bool use_vec =
      ((d & 3u) == 0u) && (d <= 4096u) && dev_aligned16(xr) && dev_aligned8(dy_r) &&
      dev_aligned16(ln_w) && dev_aligned16(dx_r) &&
      (!delta_bf16_opt || dev_aligned8(delta_bf16_opt));

  if (use_vec) {
    const uint32_t d4 = d >> 2;
    const auto* xr4 = reinterpret_cast<const esmc_f4*>(xr);
    const auto* lnw4 = reinterpret_cast<const esmc_f4*>(ln_w);
    auto* dx4 = reinterpret_cast<esmc_f4*>(dx_r);
    esmc_f4 reg_x[kMaxVec4] = {};
    esmc_f4 reg_g[kMaxVec4] = {};
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxVec4; ++k) {
      const uint32_t c4 = threadIdx.x + static_cast<uint32_t>(k) * 256u;
      if (c4 < d4) {
        const esmc_f4 xv = __ldg(xr4 + c4);
        const esmc_f4 dyv = load_bf16x4_f32(dy_r + (c4 << 2));
        const esmc_f4 wv = __ldg(lnw4 + c4);
        reg_x[k] = xv;
        reg_g[k] = make_esmc_f4(dyv.x * wv.x, dyv.y * wv.y, dyv.z * wv.z, dyv.w * wv.w);
        sum += (xv.x + xv.y) + (xv.z + xv.w);
      }
    }
    const float mean = block_sum_256_slot(sum, smem) * inv_d;
    float var_sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxVec4; ++k) {
      const uint32_t c4 = threadIdx.x + static_cast<uint32_t>(k) * 256u;
      if (c4 < d4) {
        const esmc_f4 xv = reg_x[k];
        const float d0 = xv.x - mean, d1 = xv.y - mean, d2 = xv.z - mean, d3 = xv.w - mean;
        var_sum = fmaf(d3, d3, fmaf(d2, d2, fmaf(d1, d1, fmaf(d0, d0, var_sum))));
      }
    }
    const float rstd = rsqrtf(block_sum_256_slot(var_sum, smem + 8) * inv_d + eps);
    float gsum = 0.0f, gxh = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxVec4; ++k) {
      const uint32_t c4 = threadIdx.x + static_cast<uint32_t>(k) * 256u;
      if (c4 < d4) {
        const esmc_f4 xv = reg_x[k];
        const esmc_f4 gv = reg_g[k];
        const float xh0 = (xv.x - mean) * rstd;
        const float xh1 = (xv.y - mean) * rstd;
        const float xh2 = (xv.z - mean) * rstd;
        const float xh3 = (xv.w - mean) * rstd;
        gsum += (gv.x + gv.y) + (gv.z + gv.w);
        gxh = fmaf(gv.w, xh3, fmaf(gv.z, xh2, fmaf(gv.y, xh1, fmaf(gv.x, xh0, gxh))));
      }
    }
    float t1, t2;
    block_sum2_256(gsum, gxh, smem + 16, &t1, &t2);
    const float c1 = t1 * inv_d;
    const float c2 = t2 * inv_d;
#pragma unroll
    for (int k = 0; k < kMaxVec4; ++k) {
      const uint32_t c4 = threadIdx.x + static_cast<uint32_t>(k) * 256u;
      if (c4 < d4) {
        const esmc_f4 xv = reg_x[k];
        const esmc_f4 gv = reg_g[k];
        const esmc_f4 dv = dx4[c4];
        const esmc_f4 nd = make_esmc_f4(
            fmaf(rstd, gv.x - c1 - ((xv.x - mean) * rstd) * c2, dv.x),
            fmaf(rstd, gv.y - c1 - ((xv.y - mean) * rstd) * c2, dv.y),
            fmaf(rstd, gv.z - c1 - ((xv.z - mean) * rstd) * c2, dv.z),
            fmaf(rstd, gv.w - c1 - ((xv.w - mean) * rstd) * c2, dv.w));
        if (write_dx_res) dx4[c4] = nd;
        if (delta_bf16_opt) {
          store_f32_as_bf16x4(
              delta_bf16_opt + row_off + (c4 << 2),
              make_esmc_f4(nd.x * delta_scale, nd.y * delta_scale, nd.z * delta_scale, nd.w * delta_scale));
        }
      }
    }
    return;
  }

  float sum = 0.0f;
  for (uint32_t c = threadIdx.x; c < d; c += 256u) {
    sum += xr[c];
  }
  const float mean = block_sum_256(sum, smem) * inv_d;
  float var_sum = 0.0f;
  for (uint32_t c = threadIdx.x; c < d; c += 256u) {
    const float diff = xr[c] - mean;
    var_sum = fmaf(diff, diff, var_sum);
  }
  const float rstd = rsqrtf(block_sum_256(var_sum, smem) * inv_d + eps);

  float gsum = 0.0f, gxh = 0.0f;
  for (uint32_t c = threadIdx.x; c < d; c += 256u) {
    const float xh = (xr[c] - mean) * rstd;
    const float g = __bfloat162float(dy_r[c]) * ln_w[c];
    gsum += g;
    gxh = fmaf(g, xh, gxh);
  }
  float t1, t2;
  block_sum2_256(gsum, gxh, smem, &t1, &t2);
  const float c1 = t1 * inv_d;
  const float c2 = t2 * inv_d;
  for (uint32_t c = threadIdx.x; c < d; c += 256u) {
    const float xh = (xr[c] - mean) * rstd;
    const float g = __bfloat162float(dy_r[c]) * ln_w[c];
    const float nd = fmaf(rstd, g - c1 - xh * c2, dx_r[c]);
    if (write_dx_res) dx_r[c] = nd;
    if (delta_bf16_opt) {
      delta_bf16_opt[row_off + c] = __float2bfloat16_rn(nd * delta_scale);
    }
  }
}

// T1_RESIDENT LN backward using saved normalized activations xh (BF16) and exact
// forward FP32 rstd. Vectorized single-pass register-cached path fuses optional
// scaled BF16 delta/dx_in store directly from registers (0 extra HBM round-trips!).
__global__ void __launch_bounds__(256) esmc_ln_bwd_from_xh_accum_kernel(
    const bf* __restrict__ xh_in,
    const float* __restrict__ rstd_in,
    const bf* __restrict__ dx_norm_bf16,
    const float* __restrict__ ln_w,
    float* __restrict__ dx_res_fp32,
    uint32_t M, uint32_t d,
    bf* __restrict__ delta_bf16_opt = nullptr,
    float delta_scale = 1.0f,
    uint8_t write_dx_res = 1u) {
  __shared__ float smem[16];
  const uint32_t tok = blockIdx.x;
  if (tok >= M) return;
  const uint64_t row_off = static_cast<uint64_t>(tok) * d;
  const bf* xh_r = xh_in + row_off;
  const bf* dy_r = dx_norm_bf16 + row_off;
  float* dx_r = dx_res_fp32 + row_off;
  const float inv_d = 1.0f / static_cast<float>(d);
  const float rstd = rstd_in[tok];

  constexpr int kMaxVec4 = 4;  // Up to 4 * 256 * 4 = 4096 floats.
  const bool use_vec =
      ((d & 3u) == 0u) && (d <= 4096u) && dev_aligned8(xh_r) && dev_aligned8(dy_r) &&
      dev_aligned16(ln_w) && dev_aligned16(dx_r) &&
      (!delta_bf16_opt || dev_aligned8(delta_bf16_opt));

  if (use_vec) {
    const uint32_t d4 = d >> 2;
    const auto* lnw4 = reinterpret_cast<const esmc_f4*>(ln_w);
    auto* dx4 = reinterpret_cast<esmc_f4*>(dx_r);
    esmc_f4 reg_xh[kMaxVec4] = {};
    esmc_f4 reg_g[kMaxVec4] = {};
    float gsum = 0.0f, gxh = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxVec4; ++k) {
      const uint32_t c4 = threadIdx.x + static_cast<uint32_t>(k) * 256u;
      if (c4 < d4) {
        const uint32_t c = c4 << 2;
        const esmc_f4 xhv = load_bf16x4_f32(xh_r + c);
        const esmc_f4 dyv = load_bf16x4_f32(dy_r + c);
        const esmc_f4 wv = __ldg(lnw4 + c4);
        const esmc_f4 gv = make_esmc_f4(dyv.x * wv.x, dyv.y * wv.y, dyv.z * wv.z, dyv.w * wv.w);
        reg_xh[k] = xhv;
        reg_g[k] = gv;
        gsum += (gv.x + gv.y) + (gv.z + gv.w);
        gxh = fmaf(gv.w, xhv.w, fmaf(gv.z, xhv.z, fmaf(gv.y, xhv.y, fmaf(gv.x, xhv.x, gxh))));
      }
    }
    float t1, t2;
    block_sum2_256(gsum, gxh, smem, &t1, &t2);
    const float c1 = t1 * inv_d;
    const float c2 = t2 * inv_d;
#pragma unroll
    for (int k = 0; k < kMaxVec4; ++k) {
      const uint32_t c4 = threadIdx.x + static_cast<uint32_t>(k) * 256u;
      if (c4 < d4) {
        const esmc_f4 xhv = reg_xh[k];
        const esmc_f4 gv = reg_g[k];
        const esmc_f4 dv = dx4[c4];
        const esmc_f4 nd = make_esmc_f4(
            fmaf(rstd, gv.x - c1 - xhv.x * c2, dv.x),
            fmaf(rstd, gv.y - c1 - xhv.y * c2, dv.y),
            fmaf(rstd, gv.z - c1 - xhv.z * c2, dv.z),
            fmaf(rstd, gv.w - c1 - xhv.w * c2, dv.w));
        if (write_dx_res) dx4[c4] = nd;
        if (delta_bf16_opt) {
          store_f32_as_bf16x4(
              delta_bf16_opt + row_off + (c4 << 2),
              make_esmc_f4(nd.x * delta_scale, nd.y * delta_scale, nd.z * delta_scale, nd.w * delta_scale));
        }
      }
    }
    return;
  }

  float gsum = 0.0f, gxh = 0.0f;
  for (uint32_t c = threadIdx.x; c < d; c += 256u) {
    const float xh = __bfloat162float(xh_r[c]);
    const float g = __bfloat162float(dy_r[c]) * ln_w[c];
    gsum += g;
    gxh = fmaf(g, xh, gxh);
  }
  float t1, t2;
  block_sum2_256(gsum, gxh, smem, &t1, &t2);
  const float c1 = t1 * inv_d;
  const float c2 = t2 * inv_d;
  for (uint32_t c = threadIdx.x; c < d; c += 256u) {
    const float xh = __bfloat162float(xh_r[c]);
    const float g = __bfloat162float(dy_r[c]) * ln_w[c];
    const float nd = fmaf(rstd, g - c1 - xh * c2, dx_r[c]);
    if (write_dx_res) dx_r[c] = nd;
    if (delta_bf16_opt) {
      delta_bf16_opt[row_off + c] = __float2bfloat16_rn(nd * delta_scale);
    }
  }
}

// ============================================================================
// Launch helpers (ZERO HBM weight dequantization!)
// ============================================================================

inline unsigned grid_256(uint64_t elems) noexcept {
  const uint64_t g = (elems + 255ULL) >> 8;
  return static_cast<unsigned>(g == 0ULL ? 1ULL : (g > 65535ULL ? 65535ULL : g));
}

inline unsigned grid_rows8(uint32_t rows) noexcept {
  return (rows + 7u) >> 3;
}

inline int32_t copy_d2d_async(
    void* dst, const void* src, uint64_t bytes, cudaStream_t stream) noexcept {
  if (bytes == 0ULL) return AFM_ESMC_OK;
  const cudaError_t e = cudaMemcpyAsync(
      dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice, stream);
  return (e == cudaSuccess) ? AFM_ESMC_OK : AFM_ESMC_ERR_CUDA;
}

inline int32_t pack_weight_matrix(
    const void* src_bf16, uint8_t* dst, uint8_t* scale_opt, uint8_t layer_fp8,
    uint32_t rows, uint32_t cols, cudaStream_t stream) noexcept {
  if (layer_fp8 == AFM_ESMC_FP8_OFF) {
    return copy_d2d_async(dst, src_bf16, static_cast<uint64_t>(rows) * cols * 2ULL, stream);
  }
  if (layer_fp8 == AFM_ESMC_FP8_MXFP8_BLK32) {
    esmc_quant_bf16_to_mxfp8_kernel<<<rows, 128, 0, stream>>>(
        static_cast<const bf*>(src_bf16), dst, scale_opt, rows, rows, cols);
    return (cudaGetLastError() == cudaSuccess) ? AFM_ESMC_OK : AFM_ESMC_ERR_CUDA;
  }
  esmc_quant_bf16_to_e4m3_kernel<<<rows, 256, 0, stream>>>(
      static_cast<const bf*>(src_bf16), dst, reinterpret_cast<float*>(scale_opt), rows, cols);
  return (cudaGetLastError() == cudaSuccess) ? AFM_ESMC_OK : AFM_ESMC_ERR_CUDA;
}

// Native NT linear GEMM: out[M, N] = x[M, K] @ w[N, K]^T (ZERO HBM weight dequant!).
// When layer_fp8==1 and fuse_post_scale_in_res==true, leaves unscaled BF16 in gemm_tmp
// so esmc_res_scale_preln_kernel applies act_scale[m] * w_scale[n] in the residual pass.
inline int32_t run_linear_nt(
    cublasHandle_t h, int dev, bool capturing, uint8_t layer_fp8,
    uint32_t M, uint32_t M_pad, uint32_t N, uint32_t K,
    const bf* x, const uint8_t* w, const uint8_t* w_scale,
    bf* out, bool fuse_post_scale_in_res,
    uint8_t* act_e4m3, float* act_scale, uint8_t* act_ue8m0, bf* gemm_tmp,
    void* cublas_ws, uint64_t cublas_ws_bytes, cudaStream_t stream) noexcept {
  if (layer_fp8 == AFM_ESMC_FP8_OFF) {
    return pf_rm_gemm_nt_bf16(
        h, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        x, static_cast<int>(K), w, static_cast<int>(K), out, static_cast<int>(N));
  }
  if (layer_fp8 == AFM_ESMC_FP8_MXFP8_BLK32) {
    launch_esmc_quant_bf16_to_mxfp8_vec(
        x, act_e4m3, act_ue8m0, M, M_pad, K, /*swizzle_128x4=*/false, stream);
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
    launch_esmc_mxfp8_gemm_nt(
        act_e4m3, act_ue8m0, w, w_scale, out, M, M_pad, N, K, stream);
    return (cudaGetLastError() == cudaSuccess) ? AFM_ESMC_OK : AFM_ESMC_ERR_CUDA;
  }
  // Native row-wise E4M3 cublasLtMatmul (TN layout, exact FP32 accum FAST_ACCUM=0).
  esmc_quant_rowwise_e4m3_kernel<<<grid_rows8(M_pad), 256, 0, stream>>>(
      x, nullptr, act_e4m3, act_scale, M, M_pad, K);
  if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  const int32_t rc = esmc_cublaslt_fp8_tn(
      dev, capturing, M_pad, N, K, w, act_e4m3, gemm_tmp, cublas_ws, cublas_ws_bytes, stream);
  if (rc != AFM_ESMC_OK) return rc;
  if (!fuse_post_scale_in_res) {
    const uint64_t n8 = static_cast<uint64_t>(M) * (N >> 3);
    esmc_fp8_postscale_kernel<<<grid_256(n8), 256, 0, stream>>>(
        gemm_tmp, act_scale, reinterpret_cast<const float*>(w_scale), out, M, N);
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  }
  return AFM_ESMC_OK;
}

// Native NN linear GEMM: out[M, K] = dy[M, N] @ w[N, K] (ZERO HBM weight dequant!).
inline int32_t run_linear_nn(
    cublasHandle_t h, int dev, bool capturing, uint8_t layer_fp8,
    uint32_t M, uint32_t M_pad, uint32_t K, uint32_t N,
    const bf* dy, const uint8_t* w, const uint8_t* w_scale,
    bf* out,
    uint8_t* act_e4m3, float* act_scale, uint8_t* act_ue8m0, bf* gemm_tmp,
    uint8_t* w_t_e4m3, uint8_t* w_t_ue8m0,
    void* cublas_ws, uint64_t cublas_ws_bytes, cudaStream_t stream,
    bool use_native_mxfp8_bwd = false,
    const uint8_t* prepacked_wt_e4m3 = nullptr,
    const uint8_t* prepacked_wt_sf = nullptr) noexcept {
  if (layer_fp8 == AFM_ESMC_FP8_OFF) {
    return pf_rm_gemm_nn_bf16(
        h, static_cast<int>(M), static_cast<int>(K), static_cast<int>(N),
        dy, static_cast<int>(N), w, static_cast<int>(K), out, static_cast<int>(K));
  }
  if (layer_fp8 == AFM_ESMC_FP8_MXFP8_BLK32) {
    // Opt-in native cuBLASLt VEC32_UE8M0 MXFP8 dgrad (strict TN on sm_120a):
    //   Requires exact 128-aligned shapes when writing directly into [M, K] out and
    //   reusing scratch act_ue8m0/w_t_ue8m0 buffers; cleanly falls back to W8A16 otherwise.
    if (use_native_mxfp8_bwd && M == M_pad &&
        (M & 127u) == 0u && (K & 127u) == 0u && (N & 127u) == 0u) {
      const uint8_t* wt_p = prepacked_wt_e4m3;
      const uint8_t* wt_sf_p = prepacked_wt_sf;
      const uint8_t* wt_sf_hint = (wt_p && wt_sf_p) ? wt_sf_p : w_t_ue8m0;
      // Resolve/cache the cuBLASLt MXFP8 plan BEFORE launching weight-repack or dY-quant
      // kernels so a cold CUDA-graph capture miss (or unsupported plan) falls back
      // directly to W8A16 with ZERO dead preparation launches.
      LtMxfp8Plan* plan = esmc_cublaslt_mxfp8_resolve_plan(
          dev, capturing, M, K, N, wt_sf_hint, act_ue8m0);
      if (plan != nullptr) {
        if (!wt_p || !wt_sf_p) {
          const uint32_t k_pad128 = (K + 127u) & ~127u;
          const uint32_t n32_pad4 = ((N >> 5) + 3u) & ~3u;
          const dim3 wt_grid(k_pad128 >> 5, n32_pad4);
          esmc_pack_wt_mxfp8_swz128x4_kernel<<<wt_grid, dim3(32, 8), 0, stream>>>(
              w, w_scale, w_t_e4m3, w_t_ue8m0, N, K);
          if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
          wt_p = w_t_e4m3;
          wt_sf_p = w_t_ue8m0;
        }
        launch_esmc_quant_bf16_to_mxfp8_vec(
            dy, act_e4m3, act_ue8m0, M, M_pad, N, /*swizzle_128x4=*/true, stream);
        if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
        const int32_t lt_rc = esmc_cublaslt_mxfp8_exec_plan(
            dev, plan, wt_p, wt_sf_p, act_e4m3, act_ue8m0,
            out, cublas_ws, cublas_ws_bytes, stream);
        if (lt_rc == AFM_ESMC_OK) return AFM_ESMC_OK;
      }
    }
    // Default / fallback: ZERO 2.8 GB HBM weight transpose & ZERO dY quant; exact BF16 dY TC GEMM.
    launch_esmc_mxfp8_w8a16_gemm_nn(dy, w, w_scale, out, M, K, N, stream);
    return (cudaGetLastError() == cudaSuccess) ? AFM_ESMC_OK : AFM_ESMC_ERR_CUDA;
  }
  // Fold w_row_scale[n] into dY[m, n] BEFORE dynamic per-row E4M3 quant!
  esmc_quant_rowwise_e4m3_kernel<<<grid_rows8(M_pad), 256, 0, stream>>>(
      dy, reinterpret_cast<const float*>(w_scale), act_e4m3, act_scale, M, M_pad, N);
  if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  // 1B->1B SMEM tile transpose W[N, K] -> W_t[K, N] (ZERO BF16 weight dequant!).
  const dim3 tg((K + 31u) >> 5, (N + 31u) >> 5);
  esmc_transpose_e4m3_kernel<<<tg, dim3(32, 8), 0, stream>>>(w, w_t_e4m3, N, K);
  if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  const int32_t rc = esmc_cublaslt_fp8_tn(
      dev, capturing, M_pad, K, N, w_t_e4m3, act_e4m3, gemm_tmp, cublas_ws, cublas_ws_bytes, stream);
  if (rc != AFM_ESMC_OK) return rc;
  const uint64_t k8 = static_cast<uint64_t>(M) * (K >> 3);
  esmc_fp8_postscale_kernel<<<grid_256(k8), 256, 0, stream>>>(
      gemm_tmp, act_scale, nullptr, out, M, K);
  return (cudaGetLastError() == cudaSuccess) ? AFM_ESMC_OK : AFM_ESMC_ERR_CUDA;
}

}  // namespace

// ============================================================================
// Engine CUDA Entrypoints
// ============================================================================

inline int32_t pack_opt_f32_bias(
    const float* src_opt, uint8_t* dst, uint64_t count, cudaStream_t stream) noexcept {
  if (src_opt) {
    return copy_d2d_async(dst, src_opt, count * 4ULL, stream);
  }
  esmc_zero_f32_kernel<<<grid_256(count), 256, 0, stream>>>(
      reinterpret_cast<float*>(dst), count);
  return (cudaGetLastError() == cudaSuccess) ? AFM_ESMC_OK : AFM_ESMC_ERR_CUDA;
}

void esmc_set_native_mxfp8_bwd(bool enabled) noexcept {
  g_native_mxfp8_bwd.store(enabled, std::memory_order_release);
}

bool esmc_native_mxfp8_bwd_enabled() noexcept {
  return g_native_mxfp8_bwd.load(std::memory_order_acquire);
}

uint64_t esmc_wt_mxfp8_layer_bytes(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk) noexcept {
  WtMxfp8LayerOffsets off{};
  return compute_wt_mxfp8_offsets(cfg, blk, &off) ? off.layer_bytes : 0ULL;
}

void esmc_register_wt_mxfp8_slab(
    int dev,
    const uint8_t* slab,
    const uint8_t* wt_buf,
    uint64_t wt_layer_stride_bytes) noexcept {
  wt_slab_registry().set(dev, slab, wt_buf, wt_layer_stride_bytes);
}

void esmc_unregister_wt_mxfp8_slab(int dev, const uint8_t* slab) noexcept {
  wt_slab_registry().erase(dev, slab);
}

int32_t esmc_prepack_wt_mxfp8_cuda(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk,
    const AfmEsmcLayerRawV2* layers,
    uint32_t layer_start,
    uint32_t layer_count,
    uint8_t* dst_wt,
    uint64_t dst_wt_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (!layers || !dst_wt || layer_count == 0u ||
      static_cast<uint64_t>(layer_start) + layer_count > cfg.n_layers) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if ((reinterpret_cast<uintptr_t>(dst_wt) & (AFM_ESMC_ALIGN - 1ULL)) != 0ULL) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  if (cap != cudaStreamCaptureStatusNone) return AFM_ESMC_ERR_CAPTURE_UNSAFE;

  WtMxfp8LayerOffsets off{};
  if (!compute_wt_mxfp8_offsets(cfg, blk, &off)) return AFM_ESMC_ERR_INVALID_ARG;
  const uint32_t n_slots =
      blk.fp8_bf16_endpoints ? ((cfg.n_layers > 2u) ? (cfg.n_layers - 2u) : 0u) : cfg.n_layers;
  if (dst_wt_bytes < static_cast<uint64_t>(n_slots) * off.layer_bytes) {
    return AFM_ESMC_ERR_OOM;
  }
  const int32_t wrc = esmc_cublaslt_prewarm(dev, /*capturing=*/false);
  if (wrc != AFM_ESMC_OK) return wrc;

  const uint32_t d = cfg.d_model;
  const uint32_t ff = cfg.ff_hidden;
  const uint32_t ff_in = blk.act_is_gelu ? ff : (2u * ff);
  if (n_slots > 0u) {
    const uint8_t* sf_a = dst_wt;
    const uint8_t* sf_b =
        (off.layer_bytes >= 2ULL * AFM_ESMC_ALIGN) ? (dst_wt + AFM_ESMC_ALIGN) : dst_wt;
    esmc_cublaslt_prewarm_mxfp8_dgrad_shapes(
        dev, cfg.batch_size, cfg.seq_len, d, ff, ff_in, sf_a, sf_b);
  }
  auto pack_one = [&](const void* src, uint8_t* dst_e, uint8_t* dst_sf, uint32_t n_red, uint32_t k_out) {
    const dim3 grid(((k_out + 127u) & ~127u) >> 5, ((n_red >> 5) + 3u) & ~3u);
    esmc_pack_bf16_wt_mxfp8_swz128x4_kernel<<<grid, dim3(32, 8), 0, stream>>>(
        static_cast<const bf*>(src), dst_e, dst_sf, n_red, k_out);
  };
  for (uint32_t k = 0; k < layer_count; ++k) {
    const uint32_t l = layer_start + k;
    if (esmc_layer_fp8_mode(blk, cfg.n_layers, l) != AFM_ESMC_FP8_MXFP8_BLK32) continue;
    const uint32_t slot = blk.fp8_bf16_endpoints ? (l - 1u) : l;
    uint8_t* bp = dst_wt + static_cast<uint64_t>(slot) * off.layer_bytes;
    const AfmEsmcLayerRawV2& lr = layers[k];
    pack_one(lr.w_qkv, bp + off.w_qkv_t, bp + off.w_qkv_t_sf, 3u * d, d);
    pack_one(lr.w_o, bp + off.w_o_t, bp + off.w_o_t_sf, d, d);
    pack_one(lr.w_12, bp + off.w_12_t, bp + off.w_12_t_sf, ff_in, d);
    pack_one(lr.w_3, bp + off.w_3_t, bp + off.w_3_t_sf, d, ff);
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  }
  return AFM_ESMC_OK;
}

int32_t esmc_pack_layers_v2_cuda(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk,
    const EsmcBlockOffsets& blk_bf16,
    const AfmEsmcLayerRawV2* layers,
    uint32_t layer_start,
    uint32_t layer_count,
    uint8_t* out_slab,
    int dev,
    cudaStream_t stream) noexcept {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  if (cap != cudaStreamCaptureStatusNone) return AFM_ESMC_ERR_CAPTURE_UNSAFE;

  uint32_t dev_sm = 0u;
  const int32_t sm_rc = esmc_get_device_sm_cached_tu(dev, /*capturing=*/false, &dev_sm);
  if (sm_rc != AFM_ESMC_OK) return sm_rc;
  const int32_t arch_rc = esmc_validate_device_arch(cfg, blk, dev_sm);
  if (arch_rc != AFM_ESMC_OK) return arch_rc;

  const bool any_mxfp8 =
      (blk.eff_fp8_mode == AFM_ESMC_FP8_MXFP8_BLK32) &&
      (!blk.fp8_bf16_endpoints || cfg.n_layers > 2u);
  if (any_mxfp8) {
    const int32_t mx_rc = esmc_check_mxfp8_supported(dev, /*capturing=*/false);
    if (mx_rc != AFM_ESMC_OK) return mx_rc;
  }

  const uint32_t d = cfg.d_model;
  const uint32_t ff = cfg.ff_hidden;
  const uint32_t ff_in = blk.act_is_gelu ? ff : (2u * ff);
  const uint64_t d_f32 = static_cast<uint64_t>(d) * 4ULL;
  const bool use_qk_ln = (blk.no_qk_ln == 0u);
  const bool has_proj_bias = (blk.has_proj_bias != 0u);

  // Read opt-in native cuBLASLt VEC32_UE8M0 MXFP8 backward flag at non-capturing pack time only
  // (zero env reads in esmc_fwd_cuda / esmc_bwd_cuda exec paths).
  if (ariax_formers::afm_env_eq_1("AFM_PLM_NATIVE_MXFP8_BWD")) {
    g_native_mxfp8_bwd.store(true, std::memory_order_release);
  }
  // Pre-warm dynamic libcublasLt handle outside capture when any layer uses row-wise FP8
  // or opt-in native cuBLASLt MXFP8 backward dgrad.
  const bool any_rowwise_fp8 =
      (blk.eff_fp8_mode == AFM_ESMC_FP8_WEIGHT_E4M3) &&
      (!blk.fp8_bf16_endpoints || cfg.n_layers > 2u);
  if (any_rowwise_fp8 || (any_mxfp8 && esmc_native_mxfp8_bwd_enabled())) {
    const int32_t wrc = esmc_cublaslt_prewarm(dev, /*capturing=*/false);
    if (wrc != AFM_ESMC_OK && any_rowwise_fp8) return wrc;
    if (wrc == AFM_ESMC_OK && any_mxfp8 && esmc_native_mxfp8_bwd_enabled()) {
      const uint8_t* sf_a = out_slab;
      const uint8_t* sf_b =
          (out_slab && blk.total_slab_bytes >= 2ULL * AFM_ESMC_ALIGN)
              ? (out_slab + AFM_ESMC_ALIGN)
              : out_slab;
      esmc_cublaslt_prewarm_mxfp8_dgrad_shapes(
          dev, cfg.batch_size, cfg.seq_len, d, ff, ff_in, sf_a, sf_b);
    }
  }

  for (uint32_t k = 0; k < layer_count; ++k) {
    const uint32_t l = layer_start + k;
    const uint8_t l_fp8 = esmc_layer_fp8_mode(blk, cfg.n_layers, l);
    const EsmcBlockOffsets& lb = (l_fp8 != 0u) ? blk : blk_bf16;
    const AfmEsmcLayerRawV2& lr = layers[k];
    uint8_t* b = out_slab + esmc_block_offset(blk, cfg.n_layers, l);

    int32_t rc = copy_d2d_async(b + lb.attn_ln_w, lr.attn_ln_w, d_f32, stream);
    if (rc != AFM_ESMC_OK) return rc;
    if (lb.eff_attn_ln_has_bias) {
      rc = copy_d2d_async(b + lb.attn_ln_b, lr.attn_ln_b, d_f32, stream);
      if (rc != AFM_ESMC_OK) return rc;
    }
    rc = pack_weight_matrix(
        lr.w_qkv, b + lb.w_qkv, l_fp8 ? (b + lb.w_qkv_scale) : nullptr, l_fp8, 3u * d, d, stream);
    if (rc != AFM_ESMC_OK) return rc;
    if (use_qk_ln) {
      rc = copy_d2d_async(b + lb.q_ln_w, lr.q_ln_w, d_f32, stream);
      if (rc != AFM_ESMC_OK) return rc;
      rc = copy_d2d_async(b + lb.k_ln_w, lr.k_ln_w, d_f32, stream);
      if (rc != AFM_ESMC_OK) return rc;
    }
    rc = pack_weight_matrix(
        lr.w_o, b + lb.w_o, l_fp8 ? (b + lb.w_o_scale) : nullptr, l_fp8, d, d, stream);
    if (rc != AFM_ESMC_OK) return rc;
    rc = copy_d2d_async(b + lb.ffn_ln_w, lr.ffn_ln_w, d_f32, stream);
    if (rc != AFM_ESMC_OK) return rc;
    if (lb.eff_ffn_ln_has_bias) {
      rc = copy_d2d_async(b + lb.ffn_ln_b, lr.ffn_ln_b, d_f32, stream);
      if (rc != AFM_ESMC_OK) return rc;
    }
    rc = pack_weight_matrix(
        lr.w_12, b + lb.w_12, l_fp8 ? (b + lb.w_12_scale) : nullptr, l_fp8, ff_in, d, stream);
    if (rc != AFM_ESMC_OK) return rc;
    rc = pack_weight_matrix(
        lr.w_3, b + lb.w_3, l_fp8 ? (b + lb.w_3_scale) : nullptr, l_fp8, d, ff, stream);
    if (rc != AFM_ESMC_OK) return rc;
    if (has_proj_bias) {
      rc = pack_opt_f32_bias(lr.b_qkv, b + lb.b_qkv, 3ULL * d, stream);
      if (rc != AFM_ESMC_OK) return rc;
      rc = pack_opt_f32_bias(lr.b_o, b + lb.b_o, d, stream);
      if (rc != AFM_ESMC_OK) return rc;
      rc = pack_opt_f32_bias(lr.b_up, b + lb.b_up, ff_in, stream);
      if (rc != AFM_ESMC_OK) return rc;
      rc = pack_opt_f32_bias(lr.b_down, b + lb.b_down, d, stream);
      if (rc != AFM_ESMC_OK) return rc;
    }
  }
  return AFM_ESMC_OK;
}

int32_t esmc_pack_layers_cuda(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk,
    const EsmcBlockOffsets& blk_bf16,
    const AfmEsmcLayerRaw* layers,
    uint32_t layer_start,
    uint32_t layer_count,
    uint8_t* out_slab,
    int dev,
    cudaStream_t stream) noexcept {
  if (!layers || layer_count == 0u || layer_count > AFM_ESMC_MAX_LAYERS) {
    return AFM_ESMC_ERR_INVALID_ARG;
  }
  if (blk.has_proj_bias != 0u) return AFM_ESMC_ERR_INVALID_ARG;
  AfmEsmcLayerRawV2 v2_layers[AFM_ESMC_MAX_LAYERS]{};
  for (uint32_t k = 0; k < layer_count; ++k) {
    std::memcpy(&v2_layers[k], &layers[k], sizeof(AfmEsmcLayerRaw));
  }
  return esmc_pack_layers_v2_cuda(
      cfg, blk, blk_bf16, v2_layers, layer_start, layer_count, out_slab, dev, stream);
}

int32_t esmc_fwd_combine_cuda(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk,
    const EsmcBlockOffsets& blk_bf16,
    const EsmcTapeLayout& tape,
    const EsmcScratchLayout& sc,
    const void* x_in,
    const void* sequence_id,
    void* x_out,
    void* all_hidden_out,
    const float* combine_weights,
    void* combine_out,
    uint8_t combine_out_is_fp32,
    const uint8_t* slab,
    uint8_t* tape_out,
    uint8_t* scratch_buf,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  const bool capturing = (cap != cudaStreamCaptureStatusNone);

  uint32_t dev_sm = 0u;
  const int32_t sm_rc = esmc_get_device_sm_cached_tu(dev, capturing, &dev_sm);
  if (sm_rc != AFM_ESMC_OK) return sm_rc;
  const int32_t arch_rc = esmc_validate_device_arch(cfg, blk, dev_sm);
  if (arch_rc != AFM_ESMC_OK) return arch_rc;
  const bool any_mxfp8 =
      (blk.eff_fp8_mode == AFM_ESMC_FP8_MXFP8_BLK32) &&
      (!blk.fp8_bf16_endpoints || cfg.n_layers > 2u);
  if (any_mxfp8) {
    const int32_t mx_rc = esmc_check_mxfp8_supported(dev, capturing);
    if (mx_rc != AFM_ESMC_OK) return mx_rc;
  }

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_ESMC_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint32_t B = cfg.batch_size;
  const uint32_t L = cfg.seq_len;
  const uint32_t H = cfg.n_heads;
  const uint32_t d = cfg.d_model;
  const uint32_t ff = cfg.ff_hidden;
  const uint32_t ff_in = blk.act_is_gelu ? ff : (2u * ff);
  const uint32_t M = B * L;
  const uint32_t M_pad = sc.m_pad;
  const bool is_t1 = cfg.save_for_bwd && (tape.tape_tier == AFM_ESMC_TAPE_T1_RESIDENT);
  const bool is_gelu = (blk.act_is_gelu != 0u);
  const uint8_t use_qk_ln = (blk.no_qk_ln == 0u) ? 1u : 0u;
  const bool has_pb = (blk.has_proj_bias != 0u);
  const uint64_t hid_layer_bytes =
      static_cast<uint64_t>(M) * d * (cfg.x_out_is_fp32 ? 4ULL : 2ULL);
  const float inv_res_scale = 1.0f / cfg.residue_scaling_factor_f32;
  const float inv_log_rope_scale = logf(cfg.rope_base_f32) / 64.0f;

  auto* x_res = reinterpret_cast<float*>(scratch_buf + sc.x_res_fp32);
  auto* x_norm = reinterpret_cast<bf*>(scratch_buf + sc.x_norm);
  auto* qkv_sc = reinterpret_cast<bf*>(scratch_buf + sc.qkv);
  auto* q_bhl = reinterpret_cast<bf*>(scratch_buf + sc.q_bhl);
  auto* k_bhl = reinterpret_cast<bf*>(scratch_buf + sc.k_bhl);
  auto* v_bhl = reinterpret_cast<bf*>(scratch_buf + sc.v_bhl);
  auto* o_bhl_sc = reinterpret_cast<bf*>(scratch_buf + sc.o_bhl);
  auto* ffn_ab_sc = reinterpret_cast<bf*>(scratch_buf + sc.ffn_ab);
  auto* ffn_h = reinterpret_cast<bf*>(scratch_buf + sc.ffn_h);
  auto* delta = reinterpret_cast<bf*>(scratch_buf + sc.delta);
  auto* rope_cos_sin = reinterpret_cast<float*>(scratch_buf + sc.rope_cos_sin);

  auto* act_e4m3 = blk.eff_fp8_mode ? (scratch_buf + sc.act_e4m3) : nullptr;
  auto* act_scale =
      (blk.eff_fp8_mode == AFM_ESMC_FP8_WEIGHT_E4M3)
          ? reinterpret_cast<float*>(scratch_buf + sc.act_scale)
          : nullptr;
  auto* act_ue8m0 =
      (blk.eff_fp8_mode == AFM_ESMC_FP8_MXFP8_BLK32) ? (scratch_buf + sc.act_ue8m0) : nullptr;
  auto* gemm_tmp =
      (blk.eff_fp8_mode == AFM_ESMC_FP8_WEIGHT_E4M3)
          ? reinterpret_cast<bf*>(scratch_buf + sc.gemm_out_tmp)
          : nullptr;

  const dim3 attn_grid((L + 63u) >> 6, B * H);
  const dim3 ff_grid(M, ((ff >> 3) + 255u) >> 8);
  const unsigned rope_grid = grid_rows8(L);
  const unsigned vec_rope_grid = grid_256(static_cast<uint64_t>(M) * H * 4ULL);

  // Precompute [L, 64] FP32 (cos, sin) table ONCE per forward call.
  esmc_build_rope_table_kernel<<<rope_grid, 256, 0, stream>>>(
      rope_cos_sin, L, inv_log_rope_scale, afm_esmc_get_rope_seqlen_offset(&cfg));
  if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

  // Layer 0 entry.
  {
    const uint8_t l0_fp8 = esmc_layer_fp8_mode(blk, cfg.n_layers, 0u);
    const EsmcBlockOffsets& lb0 = (l0_fp8 != 0u) ? blk : blk_bf16;
    const uint8_t* b0 = slab + esmc_block_offset(blk, cfg.n_layers, 0u);
    float* tape_x0_f32 = (cfg.save_for_bwd && !is_t1)
        ? reinterpret_cast<float*>(tape_out + tape.x_in_off)
        : nullptr;
    bf* tape_xh0_bf16 = is_t1
        ? reinterpret_cast<bf*>(tape_out + tape.x_in_off)
        : nullptr;
    float* tape_rstd0_f32 = is_t1
        ? reinterpret_cast<float*>(tape_out + tape.rstd_attn_off)
        : nullptr;
    void* hid0 = cfg.collect_all_hidden ? all_hidden_out : nullptr;
    const bool do_combine = (combine_weights != nullptr && combine_out != nullptr);
    const uint8_t c_init_flags = do_combine ? (1u | (combine_out_is_fp32 ? 2u : 0u)) : 0u;
    esmc_res_scale_preln_kernel<<<M, 256, 0, stream>>>(
        x_in, x_res, nullptr, nullptr, nullptr, nullptr, x_norm,
        reinterpret_cast<const float*>(b0 + lb0.attn_ln_w),
        lb0.eff_attn_ln_has_bias ? reinterpret_cast<const float*>(b0 + lb0.attn_ln_b) : nullptr,
        nullptr, hid0, tape_x0_f32, tape_xh0_bf16, tape_rstd0_f32,
        do_combine ? combine_weights : nullptr,
        do_combine ? combine_out : nullptr,
        M, d, inv_res_scale, cfg.ln_eps_f32, cfg.x_in_is_fp32, cfg.x_out_is_fp32,
        c_init_flags);
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  }

  const bool key_only = (cfg.seq_id_kind == AFM_ESMC_SEQID_KEY_MASK_U8);
  const uint8_t* key_mask_u8 =
      key_only ? static_cast<const uint8_t*>(sequence_id) : nullptr;
  const void* sid_ptr = key_only ? nullptr : sequence_id;
  const uint8_t sid_kind = key_only ? AFM_ESMC_SEQID_NONE : cfg.seq_id_kind;

  for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
    const uint8_t l_fp8 = esmc_layer_fp8_mode(blk, cfg.n_layers, l);
    const EsmcBlockOffsets& lb = (l_fp8 != 0u) ? blk : blk_bf16;
    const uint8_t* bp = slab + esmc_block_offset(blk, cfg.n_layers, l);
    const bool fuse_lt_res = (l_fp8 == AFM_ESMC_FP8_WEIGHT_E4M3);

    bf* qkv = is_t1
        ? reinterpret_cast<bf*>(tape_out + tape.qkv_off + static_cast<uint64_t>(l) * tape.qkv_layer_stride_bytes)
        : qkv_sc;
    bf* o_bhl = is_t1
        ? reinterpret_cast<bf*>(tape_out + tape.o_bhl_off + static_cast<uint64_t>(l) * tape.o_bhl_layer_stride_bytes)
        : o_bhl_sc;
    bf* ffn_ab = is_t1
        ? reinterpret_cast<bf*>(tape_out + tape.ffn_ab_off + static_cast<uint64_t>(l) * tape.ffn_ab_layer_stride_bytes)
        : ffn_ab_sc;

    // 1) QKV GEMM.
    int32_t rc = run_linear_nt(
        h, dev, capturing, l_fp8, M, M_pad, 3u * d, d,
        x_norm, bp + lb.w_qkv, l_fp8 ? (bp + lb.w_qkv_scale) : nullptr,
        qkv, /*fuse_post_scale_in_res=*/false,
        act_e4m3, act_scale, act_ue8m0, gemm_tmp, cublas_ws, cublas_ws_bytes, stream);
    if (rc != AFM_ESMC_OK) return rc;

    // 2) Fused optional b_qkv + optional full-dim bias-free QK-LN + FP32 GPT-NeoX RoPE + [B,H,L,64] transpose.
    const float* b_qkv_p = has_pb ? reinterpret_cast<const float*>(bp + lb.b_qkv) : nullptr;
    const float* b_o_p = has_pb ? reinterpret_cast<const float*>(bp + lb.b_o) : nullptr;
    const float* b_up_p = has_pb ? reinterpret_cast<const float*>(bp + lb.b_up) : nullptr;
    const float* b_down_p = has_pb ? reinterpret_cast<const float*>(bp + lb.b_down) : nullptr;
    if (use_qk_ln) {
      esmc_qkln_rope_transpose_kernel<<<M, 256, 0, stream>>>(
          qkv,
          b_qkv_p,
          reinterpret_cast<const float*>(bp + lb.q_ln_w),
          reinterpret_cast<const float*>(bp + lb.k_ln_w),
          rope_cos_sin,
          q_bhl, k_bhl, v_bhl, B, L, H, cfg.ln_eps_f32, use_qk_ln);
    } else {
      esmc_rope_transpose_vec_no_qkln_kernel<<<vec_rope_grid, 256, 0, stream>>>(
          qkv, b_qkv_p, rope_cos_sin, q_bhl, k_bhl, v_bhl, B, L, H);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

    // 3) Tensor-Core FlashAttention (D=64) with direct sequence_id chain masking
    //    and fused O [B,H,L,64] -> x_norm [B,L,H*64] transpose epilogue.
    float* lse_ptr = cfg.save_for_bwd
        ? reinterpret_cast<float*>(tape_out + tape.lse_off + static_cast<uint64_t>(l) * tape.lse_layer_stride_bytes)
        : nullptr;
    (void)o_bhl_sc;
    esmc_chain_flash_attn_fwd_kernel<<<attn_grid, 128, 0, stream>>>(
        q_bhl, k_bhl, v_bhl, sid_ptr,
        is_t1 ? o_bhl : nullptr, x_norm, lse_ptr, B, H, L, sid_kind, key_mask_u8);
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

    // 4) Run out_proj GEMM directly on fused transposed x_norm.
    rc = run_linear_nt(
        h, dev, capturing, l_fp8, M, M_pad, d, d,
        x_norm, bp + lb.w_o, l_fp8 ? (bp + lb.w_o_scale) : nullptr,
        delta, /*fuse_post_scale_in_res=*/fuse_lt_res,
        act_e4m3, act_scale, act_ue8m0, gemm_tmp, cublas_ws, cublas_ws_bytes, stream);
    if (rc != AFM_ESMC_OK) return rc;

    // 5) Fused FP32 residual += delta/scale (+ FP8 post-scale!) + optional T1 (xh_mid, rstd_ffn) + ffn_ln.
    bf* tape_xh_mid = is_t1
        ? reinterpret_cast<bf*>(tape_out + tape.x_mid_off + static_cast<uint64_t>(l) * tape.x_mid_layer_stride_bytes)
        : nullptr;
    float* tape_rstd_ffn = is_t1
        ? reinterpret_cast<float*>(tape_out + tape.rstd_ffn_off + static_cast<uint64_t>(l) * tape.rstd_layer_stride_bytes)
        : nullptr;
    esmc_res_scale_preln_kernel<<<M, 256, 0, stream>>>(
        nullptr, x_res,
        fuse_lt_res ? gemm_tmp : delta,
        fuse_lt_res ? act_scale : nullptr,
        fuse_lt_res ? reinterpret_cast<const float*>(bp + lb.w_o_scale) : nullptr,
        b_o_p,
        x_norm,
        reinterpret_cast<const float*>(bp + lb.ffn_ln_w),
        lb.eff_ffn_ln_has_bias ? reinterpret_cast<const float*>(bp + lb.ffn_ln_b) : nullptr,
        nullptr, nullptr, nullptr, tape_xh_mid, tape_rstd_ffn,
        nullptr, nullptr,
        M, d, inv_res_scale, cfg.ln_eps_f32, 0u, 0u, 0u);
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

    // 6) FFN W12 GEMM -> optional b_up + SwiGLU or exact GELU -> W3 GEMM.
    rc = run_linear_nt(
        h, dev, capturing, l_fp8, M, M_pad, ff_in, d,
        x_norm, bp + lb.w_12, l_fp8 ? (bp + lb.w_12_scale) : nullptr,
        ffn_ab, /*fuse_post_scale_in_res=*/false,
        act_e4m3, act_scale, act_ue8m0, gemm_tmp, cublas_ws, cublas_ws_bytes, stream);
    if (rc != AFM_ESMC_OK) return rc;

    if (is_gelu) {
      esmc_gelu_act_kernel<<<ff_grid, 256, 0, stream>>>(ffn_ab, b_up_p, ffn_h, M, ff);
    } else {
      esmc_swiglu_act_kernel<<<ff_grid, 256, 0, stream>>>(ffn_ab, b_up_p, ffn_h, M, ff);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

    rc = run_linear_nt(
        h, dev, capturing, l_fp8, M, M_pad, d, ff,
        ffn_h, bp + lb.w_3, l_fp8 ? (bp + lb.w_3_scale) : nullptr,
        delta, /*fuse_post_scale_in_res=*/fuse_lt_res,
        act_e4m3, act_scale, act_ue8m0, gemm_tmp, cublas_ws, cublas_ws_bytes, stream);
    if (rc != AFM_ESMC_OK) return rc;

    // 7) Fused FP32 residual += ffn_delta/scale (+ FP8 post-scale!) + hidden[l+1]/tape[l+1]/x_out + next attn_ln.
    const bool has_next = (l + 1u < cfg.n_layers);
    const uint8_t ln_fp8 = has_next ? esmc_layer_fp8_mode(blk, cfg.n_layers, l + 1u) : 0u;
    const EsmcBlockOffsets& lbn = (ln_fp8 != 0u) ? blk : blk_bf16;
    const uint8_t* bn = has_next ? (slab + esmc_block_offset(blk, cfg.n_layers, l + 1u)) : nullptr;
    void* hid_next = cfg.collect_all_hidden
        ? (static_cast<uint8_t*>(all_hidden_out) + static_cast<uint64_t>(l + 1u) * hid_layer_bytes)
        : nullptr;
    float* tape_next_f32 = (has_next && cfg.save_for_bwd && !is_t1)
        ? reinterpret_cast<float*>(tape_out + tape.x_in_off + static_cast<uint64_t>(l + 1u) * tape.x_layer_stride_bytes)
        : nullptr;
    bf* tape_xh_next_bf16 = (has_next && is_t1)
        ? reinterpret_cast<bf*>(tape_out + tape.x_in_off + static_cast<uint64_t>(l + 1u) * tape.x_layer_stride_bytes)
        : nullptr;
    float* tape_rstd_next_f32 = (has_next && is_t1)
        ? reinterpret_cast<float*>(tape_out + tape.rstd_attn_off + static_cast<uint64_t>(l + 1u) * tape.rstd_layer_stride_bytes)
        : nullptr;
    const bool do_combine = (combine_weights != nullptr && combine_out != nullptr);
    const uint8_t c_acc_flags = do_combine ? (combine_out_is_fp32 ? 2u : 0u) : 0u;
    esmc_res_scale_preln_kernel<<<M, 256, 0, stream>>>(
        nullptr, x_res,
        fuse_lt_res ? gemm_tmp : delta,
        fuse_lt_res ? act_scale : nullptr,
        fuse_lt_res ? reinterpret_cast<const float*>(bp + lb.w_3_scale) : nullptr,
        b_down_p,
        has_next ? x_norm : nullptr,
        has_next ? reinterpret_cast<const float*>(bn + lbn.attn_ln_w) : nullptr,
        (has_next && lbn.eff_attn_ln_has_bias) ? reinterpret_cast<const float*>(bn + lbn.attn_ln_b) : nullptr,
        has_next ? nullptr : x_out,
        hid_next, tape_next_f32, tape_xh_next_bf16, tape_rstd_next_f32,
        do_combine ? (combine_weights + (l + 1u)) : nullptr,
        do_combine ? combine_out : nullptr,
        M, d, inv_res_scale, cfg.ln_eps_f32, 0u, cfg.x_out_is_fp32,
        c_acc_flags);
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  }
  return AFM_ESMC_OK;
}

int32_t esmc_fwd_cuda(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk,
    const EsmcBlockOffsets& blk_bf16,
    const EsmcTapeLayout& tape,
    const EsmcScratchLayout& sc,
    const void* x_in,
    const void* sequence_id,
    void* x_out,
    void* all_hidden_out,
    const uint8_t* slab,
    uint8_t* tape_out,
    uint8_t* scratch_buf,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  return esmc_fwd_combine_cuda(
      cfg, blk, blk_bf16, tape, sc,
      x_in, sequence_id, x_out, all_hidden_out,
      /*combine_weights=*/nullptr, /*combine_out=*/nullptr, /*combine_out_is_fp32=*/1u,
      slab, tape_out, scratch_buf, cublas_ws, cublas_ws_bytes, dev, stream);
}

int32_t esmc_bwd_cuda(
    const AfmEsmcConfig& cfg,
    const EsmcBlockOffsets& blk,
    const EsmcBlockOffsets& blk_bf16,
    const EsmcTapeLayout& tape,
    const EsmcScratchLayout& sc,
    const void* dx_out,
    const void* sequence_id,
    void* dx_in,
    const uint8_t* slab,
    const uint8_t* tape_in,
    uint8_t* scratch_buf,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  const bool capturing = (cap != cudaStreamCaptureStatusNone);

  uint32_t dev_sm = 0u;
  const int32_t sm_rc = esmc_get_device_sm_cached_tu(dev, capturing, &dev_sm);
  if (sm_rc != AFM_ESMC_OK) return sm_rc;
  const int32_t arch_rc = esmc_validate_device_arch(cfg, blk, dev_sm);
  if (arch_rc != AFM_ESMC_OK) return arch_rc;
  const bool any_mxfp8 =
      (blk.eff_fp8_mode == AFM_ESMC_FP8_MXFP8_BLK32) &&
      (!blk.fp8_bf16_endpoints || cfg.n_layers > 2u);
  if (any_mxfp8) {
    const int32_t mx_rc = esmc_check_mxfp8_supported(dev, capturing);
    if (mx_rc != AFM_ESMC_OK) return mx_rc;
  }

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_ESMC_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint32_t B = cfg.batch_size;
  const uint32_t L = cfg.seq_len;
  const uint32_t H = cfg.n_heads;
  const uint32_t d = cfg.d_model;
  const uint32_t ff = cfg.ff_hidden;
  const uint32_t ff_in = blk.act_is_gelu ? ff : (2u * ff);
  const uint32_t M = B * L;
  const uint32_t M_pad = sc.m_pad;
  const uint64_t Md = static_cast<uint64_t>(M) * d;
  const bool is_t1 = (tape.tape_tier == AFM_ESMC_TAPE_T1_RESIDENT);
  const bool is_gelu = (blk.act_is_gelu != 0u);
  const uint8_t use_qk_ln = (blk.no_qk_ln == 0u) ? 1u : 0u;
  const bool has_pb = (blk.has_proj_bias != 0u);
  const float inv_res_scale = 1.0f / cfg.residue_scaling_factor_f32;
  const float inv_log_rope_scale = logf(cfg.rope_base_f32) / 64.0f;

  auto* dx_res = reinterpret_cast<float*>(scratch_buf + sc.bwd_dx_res_fp32);
  auto* x_mid_sc = is_t1 ? nullptr : reinterpret_cast<float*>(scratch_buf + sc.bwd_x_mid_fp32);
  auto* x_norm = reinterpret_cast<bf*>(scratch_buf + sc.bwd_x_norm);
  auto* qkv_sc = is_t1 ? nullptr : reinterpret_cast<bf*>(scratch_buf + sc.bwd_qkv);
  auto* q_bhl = reinterpret_cast<bf*>(scratch_buf + sc.bwd_q_bhl);
  auto* k_bhl = reinterpret_cast<bf*>(scratch_buf + sc.bwd_k_bhl);
  auto* v_bhl = reinterpret_cast<bf*>(scratch_buf + sc.bwd_v_bhl);
  auto* o_bhl_sc = is_t1 ? nullptr : reinterpret_cast<bf*>(scratch_buf + sc.bwd_o_bhl);
  auto* dq_bhl = reinterpret_cast<bf*>(scratch_buf + sc.bwd_dq_bhl);
  auto* dk_bhl = reinterpret_cast<bf*>(scratch_buf + sc.bwd_dk_bhl);
  auto* dv_bhl = reinterpret_cast<bf*>(scratch_buf + sc.bwd_dv_bhl);
  auto* delta_i = reinterpret_cast<float*>(scratch_buf + sc.bwd_delta_i);
  auto* dqkv = reinterpret_cast<bf*>(scratch_buf + sc.bwd_dqkv);
  auto* ffn_ab_sc = is_t1 ? nullptr : reinterpret_cast<bf*>(scratch_buf + sc.bwd_ffn_ab);
  auto* ffn_dab = reinterpret_cast<bf*>(scratch_buf + sc.bwd_ffn_dab);
  auto* ffn_h = reinterpret_cast<bf*>(scratch_buf + sc.bwd_ffn_h);
  auto* delta = reinterpret_cast<bf*>(scratch_buf + sc.bwd_delta);
  auto* rope_cos_sin = reinterpret_cast<float*>(scratch_buf + sc.bwd_rope_cos_sin);

  auto* act_e4m3 = blk.eff_fp8_mode ? (scratch_buf + sc.bwd_act_e4m3) : nullptr;
  auto* act_scale =
      (blk.eff_fp8_mode == AFM_ESMC_FP8_WEIGHT_E4M3)
          ? reinterpret_cast<float*>(scratch_buf + sc.bwd_act_scale)
          : nullptr;
  auto* act_ue8m0 =
      (blk.eff_fp8_mode == AFM_ESMC_FP8_MXFP8_BLK32) ? (scratch_buf + sc.bwd_act_ue8m0) : nullptr;
  auto* gemm_tmp =
      (blk.eff_fp8_mode == AFM_ESMC_FP8_WEIGHT_E4M3)
          ? reinterpret_cast<bf*>(scratch_buf + sc.bwd_gemm_out_tmp)
          : nullptr;
  auto* w_t_e4m3 = blk.eff_fp8_mode ? (scratch_buf + sc.bwd_w_t_e4m3) : nullptr;
  auto* w_t_ue8m0 =
      (blk.eff_fp8_mode == AFM_ESMC_FP8_MXFP8_BLK32) ? (scratch_buf + sc.bwd_w_t_ue8m0) : nullptr;

  const dim3 attn_grid((L + 63u) >> 6, B * H);
  const uint64_t bhl_rows = static_cast<uint64_t>(B) * H * L;
  const dim3 ff_grid(M, ((ff >> 3) + 255u) >> 8);
  const unsigned rope_grid = grid_rows8(L);
  const unsigned vec_rope_grid = grid_256(static_cast<uint64_t>(M) * H * 4ULL);
  const bool use_native_mxfp8_bwd = any_mxfp8 && esmc_native_mxfp8_bwd_enabled();
  WtSlabEntry wt_entry{};
  WtMxfp8LayerOffsets wt_off{};
  const bool has_prepacked_wt =
      use_native_mxfp8_bwd &&
      compute_wt_mxfp8_offsets(cfg, blk, &wt_off) &&
      wt_slab_registry().lookup(dev, slab, &wt_entry) &&
      wt_entry.wt_layer_stride_bytes >= wt_off.layer_bytes;

  // Precompute [L, 64] FP32 (cos, sin) table ONCE per backward call.
  esmc_build_rope_table_kernel<<<rope_grid, 256, 0, stream>>>(
      rope_cos_sin, L, inv_log_rope_scale, afm_esmc_get_rope_seqlen_offset(&cfg));
  if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

  const unsigned copy_grid4 = grid_256((Md + 3ULL) >> 2);
  if (cfg.x_out_is_fp32) {
    if (is_t1) {
      esmc_copy_f32_to_bf16_scaled_kernel<<<copy_grid4, 256, 0, stream>>>(
          static_cast<const float*>(dx_out), delta, inv_res_scale, Md, dx_res);
      if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
    } else {
      const int32_t rc = copy_d2d_async(dx_res, dx_out, Md * 4ULL, stream);
      if (rc != AFM_ESMC_OK) return rc;
    }
  } else {
    esmc_copy_bf16_to_f32_scaled_kernel<<<copy_grid4, 256, 0, stream>>>(
        static_cast<const bf*>(dx_out), dx_res, 1.0f, Md,
        is_t1 ? delta : nullptr, inv_res_scale);
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  }

  const bool key_only = (cfg.seq_id_kind == AFM_ESMC_SEQID_KEY_MASK_U8);
  const uint8_t* key_mask_u8 =
      key_only ? static_cast<const uint8_t*>(sequence_id) : nullptr;
  const void* sid_ptr = key_only ? nullptr : sequence_id;
  const uint8_t sid_kind = key_only ? AFM_ESMC_SEQID_NONE : cfg.seq_id_kind;

  for (int32_t l = static_cast<int32_t>(cfg.n_layers) - 1; l >= 0; --l) {
    const uint32_t lu = static_cast<uint32_t>(l);
    const uint8_t l_fp8 = esmc_layer_fp8_mode(blk, cfg.n_layers, lu);
    const EsmcBlockOffsets& lb = (l_fp8 != 0u) ? blk : blk_bf16;
    const uint8_t* bp = slab + esmc_block_offset(blk, cfg.n_layers, lu);
    const bool fuse_lt_res = (l_fp8 == AFM_ESMC_FP8_WEIGHT_E4M3);
    const float* b_qkv_p = has_pb ? reinterpret_cast<const float*>(bp + lb.b_qkv) : nullptr;
    const float* b_o_p = has_pb ? reinterpret_cast<const float*>(bp + lb.b_o) : nullptr;
    const float* b_up_p = has_pb ? reinterpret_cast<const float*>(bp + lb.b_up) : nullptr;
    const auto* lse_l = reinterpret_cast<const float*>(
        tape_in + tape.lse_off + static_cast<uint64_t>(lu) * tape.lse_layer_stride_bytes);

    const bf* qkv = nullptr;
    const bf* o_bhl = nullptr;
    const bf* ffn_ab = nullptr;
    const float* x_in_f32 = nullptr;
    const bf* xh_attn_bf16 = nullptr;
    const bf* xh_mid_bf16 = nullptr;
    const float* rstd_attn_f32 = nullptr;
    const float* rstd_ffn_f32 = nullptr;
    int32_t rc = AFM_ESMC_OK;

    if (is_t1) {
      // T1_RESIDENT: read saved (xh_attn, xh_mid, rstd_attn, rstd_ffn, qkv, o_bhl, LSE, ffn_ab) directly!
      // Skips ALL 4 forward recompute ops (w_qkv, flash_attn_fwd, w_o, w_12)!
      xh_attn_bf16 = reinterpret_cast<const bf*>(
          tape_in + tape.x_in_off + static_cast<uint64_t>(lu) * tape.x_layer_stride_bytes);
      xh_mid_bf16 = reinterpret_cast<const bf*>(
          tape_in + tape.x_mid_off + static_cast<uint64_t>(lu) * tape.x_mid_layer_stride_bytes);
      rstd_attn_f32 = reinterpret_cast<const float*>(
          tape_in + tape.rstd_attn_off + static_cast<uint64_t>(lu) * tape.rstd_layer_stride_bytes);
      rstd_ffn_f32 = reinterpret_cast<const float*>(
          tape_in + tape.rstd_ffn_off + static_cast<uint64_t>(lu) * tape.rstd_layer_stride_bytes);
      qkv = reinterpret_cast<const bf*>(
          tape_in + tape.qkv_off + static_cast<uint64_t>(lu) * tape.qkv_layer_stride_bytes);
      o_bhl = reinterpret_cast<const bf*>(
          tape_in + tape.o_bhl_off + static_cast<uint64_t>(lu) * tape.o_bhl_layer_stride_bytes);
      ffn_ab = reinterpret_cast<const bf*>(
          tape_in + tape.ffn_ab_off + static_cast<uint64_t>(lu) * tape.ffn_ab_layer_stride_bytes);
    } else {
      // T0_COMPACT: recompute attention & FFN pre-act from FP32 taped x_in[l].
      x_in_f32 = reinterpret_cast<const float*>(
          tape_in + tape.x_in_off + static_cast<uint64_t>(lu) * tape.x_layer_stride_bytes);
      esmc_res_scale_preln_kernel<<<M, 256, 0, stream>>>(
          x_in_f32, x_mid_sc, nullptr, nullptr, nullptr, nullptr, x_norm,
          reinterpret_cast<const float*>(bp + lb.attn_ln_w),
          lb.eff_attn_ln_has_bias ? reinterpret_cast<const float*>(bp + lb.attn_ln_b) : nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr,
          M, d, inv_res_scale, cfg.ln_eps_f32, 1u, 0u, 0u);
      if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

      rc = run_linear_nt(
          h, dev, capturing, l_fp8, M, M_pad, 3u * d, d,
          x_norm, bp + lb.w_qkv, l_fp8 ? (bp + lb.w_qkv_scale) : nullptr,
          qkv_sc, /*fuse_post_scale_in_res=*/false,
          act_e4m3, act_scale, act_ue8m0, gemm_tmp, cublas_ws, cublas_ws_bytes, stream);
      if (rc != AFM_ESMC_OK) return rc;

      if (use_qk_ln) {
        esmc_qkln_rope_transpose_kernel<<<M, 256, 0, stream>>>(
            qkv_sc,
            b_qkv_p,
            reinterpret_cast<const float*>(bp + lb.q_ln_w),
            reinterpret_cast<const float*>(bp + lb.k_ln_w),
            rope_cos_sin,
            q_bhl, k_bhl, v_bhl, B, L, H, cfg.ln_eps_f32, use_qk_ln);
      } else {
        esmc_rope_transpose_vec_no_qkln_kernel<<<vec_rope_grid, 256, 0, stream>>>(
            qkv_sc, b_qkv_p, rope_cos_sin, q_bhl, k_bhl, v_bhl, B, L, H);
      }
      if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

      esmc_chain_flash_attn_fwd_kernel<<<attn_grid, 128, 0, stream>>>(
          q_bhl, k_bhl, v_bhl, sid_ptr, o_bhl_sc, x_norm, nullptr, B, H, L, sid_kind, key_mask_u8);
      if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

      rc = run_linear_nt(
          h, dev, capturing, l_fp8, M, M_pad, d, d,
          x_norm, bp + lb.w_o, l_fp8 ? (bp + lb.w_o_scale) : nullptr,
          delta, /*fuse_post_scale_in_res=*/fuse_lt_res,
          act_e4m3, act_scale, act_ue8m0, gemm_tmp, cublas_ws, cublas_ws_bytes, stream);
      if (rc != AFM_ESMC_OK) return rc;

      esmc_res_scale_preln_kernel<<<M, 256, 0, stream>>>(
          nullptr, x_mid_sc,
          fuse_lt_res ? gemm_tmp : delta,
          fuse_lt_res ? act_scale : nullptr,
          fuse_lt_res ? reinterpret_cast<const float*>(bp + lb.w_o_scale) : nullptr,
          b_o_p,
          x_norm,
          reinterpret_cast<const float*>(bp + lb.ffn_ln_w),
          lb.eff_ffn_ln_has_bias ? reinterpret_cast<const float*>(bp + lb.ffn_ln_b) : nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr,
          M, d, inv_res_scale, cfg.ln_eps_f32, 0u, 0u, 0u);
      if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

      rc = run_linear_nt(
          h, dev, capturing, l_fp8, M, M_pad, ff_in, d,
          x_norm, bp + lb.w_12, l_fp8 ? (bp + lb.w_12_scale) : nullptr,
          ffn_ab_sc, /*fuse_post_scale_in_res=*/false,
          act_e4m3, act_scale, act_ue8m0, gemm_tmp, cublas_ws, cublas_ws_bytes, stream);
      if (rc != AFM_ESMC_OK) return rc;

      qkv = qkv_sc;
      o_bhl = o_bhl_sc;
      ffn_ab = ffn_ab_sc;
    }

    // 2) FFN backward (zero dW GEMMs). In T1_RESIDENT, delta is already fused from entry / prev layer!
    if (!is_t1) {
      esmc_copy_f32_to_bf16_scaled_kernel<<<copy_grid4, 256, 0, stream>>>(
          dx_res, delta, inv_res_scale, Md, nullptr);
      if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
    }

    const uint8_t* wt_layer = nullptr;
    if (has_prepacked_wt && l_fp8 == AFM_ESMC_FP8_MXFP8_BLK32) {
      const uint32_t slot = blk.fp8_bf16_endpoints ? (lu - 1u) : lu;
      wt_layer = wt_entry.wt_buf + static_cast<uint64_t>(slot) * wt_entry.wt_layer_stride_bytes;
    }

    rc = run_linear_nn(
        h, dev, capturing, l_fp8, M, M_pad, ff, d,
        delta, bp + lb.w_3, l_fp8 ? (bp + lb.w_3_scale) : nullptr,
        ffn_h, act_e4m3, act_scale, act_ue8m0, gemm_tmp, w_t_e4m3, w_t_ue8m0,
        cublas_ws, cublas_ws_bytes, stream,
        use_native_mxfp8_bwd,
        wt_layer ? (wt_layer + wt_off.w_3_t) : nullptr,
        wt_layer ? (wt_layer + wt_off.w_3_t_sf) : nullptr);
    if (rc != AFM_ESMC_OK) return rc;

    if (is_gelu) {
      esmc_gelu_bwd_kernel<<<ff_grid, 256, 0, stream>>>(ffn_ab, b_up_p, ffn_h, ffn_dab, M, ff);
    } else {
      esmc_swiglu_bwd_kernel<<<ff_grid, 256, 0, stream>>>(ffn_ab, b_up_p, ffn_h, ffn_dab, M, ff);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

    rc = run_linear_nn(
        h, dev, capturing, l_fp8, M, M_pad, d, ff_in,
        ffn_dab, bp + lb.w_12, l_fp8 ? (bp + lb.w_12_scale) : nullptr,
        x_norm, act_e4m3, act_scale, act_ue8m0, gemm_tmp, w_t_e4m3, w_t_ue8m0,
        cublas_ws, cublas_ws_bytes, stream,
        use_native_mxfp8_bwd,
        wt_layer ? (wt_layer + wt_off.w_12_t) : nullptr,
        wt_layer ? (wt_layer + wt_off.w_12_t_sf) : nullptr);
    if (rc != AFM_ESMC_OK) return rc;

    // Fuse scaled BF16 delta = bf16(dx_res * inv_res_scale) directly into ffn_ln_bwd store loop.
    if (is_t1) {
      esmc_ln_bwd_from_xh_accum_kernel<<<M, 256, 0, stream>>>(
          xh_mid_bf16, rstd_ffn_f32, x_norm, reinterpret_cast<const float*>(bp + lb.ffn_ln_w),
          dx_res, M, d, delta, inv_res_scale, 1u);
    } else {
      esmc_ln_bwd_accum_kernel<<<M, 256, 0, stream>>>(
          x_mid_sc, x_norm, reinterpret_cast<const float*>(bp + lb.ffn_ln_w),
          dx_res, M, d, cfg.ln_eps_f32, delta, inv_res_scale, 1u);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

    // 3) Attention backward (delta already fused from ffn_ln_bwd!).
    rc = run_linear_nn(
        h, dev, capturing, l_fp8, M, M_pad, d, d,
        delta, bp + lb.w_o, l_fp8 ? (bp + lb.w_o_scale) : nullptr,
        x_norm, act_e4m3, act_scale, act_ue8m0, gemm_tmp, w_t_e4m3, w_t_ue8m0,
        cublas_ws, cublas_ws_bytes, stream,
        use_native_mxfp8_bwd,
        wt_layer ? (wt_layer + wt_off.w_o_t) : nullptr,
        wt_layer ? (wt_layer + wt_off.w_o_t_sf) : nullptr);
    if (rc != AFM_ESMC_OK) return rc;

    const unsigned delta_grid = static_cast<unsigned>((bhl_rows + 31ULL) >> 5);
    // Fused dO [B,L,H*64] prologue: read x_norm directly (zero transpose kernel/HBM pass).
    esmc_attn_bwd_delta_kernel<<<delta_grid, 256, 0, stream>>>(
        o_bhl, x_norm, delta_i, bhl_rows, H, L, /*do_is_bld=*/1u);
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

    if (is_t1) {
      // Regenerate rotated/(optionally normalized) Q, K, V from saved qkv (tiny memory-bound kernel; NO GEMMs/attn fwd!).
      if (use_qk_ln) {
        esmc_qkln_rope_transpose_kernel<<<M, 256, 0, stream>>>(
            qkv,
            b_qkv_p,
            reinterpret_cast<const float*>(bp + lb.q_ln_w),
            reinterpret_cast<const float*>(bp + lb.k_ln_w),
            rope_cos_sin,
            q_bhl, k_bhl, v_bhl, B, L, H, cfg.ln_eps_f32, use_qk_ln);
      } else {
        esmc_rope_transpose_vec_no_qkln_kernel<<<vec_rope_grid, 256, 0, stream>>>(
            qkv, b_qkv_p, rope_cos_sin, q_bhl, k_bhl, v_bhl, B, L, H);
      }
      if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
    }

    esmc_chain_attn_bwd_dq_kernel<<<attn_grid, 128, 0, stream>>>(
        q_bhl, k_bhl, v_bhl, x_norm, lse_l, delta_i, sid_ptr, dq_bhl,
        B, H, L, sid_kind, /*do_is_bld=*/1u, key_mask_u8);
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

    esmc_chain_attn_bwd_dkv_kernel<<<attn_grid, 128, 0, stream>>>(
        q_bhl, k_bhl, v_bhl, x_norm, lse_l, delta_i, sid_ptr, dk_bhl, dv_bhl,
        B, H, L, sid_kind, /*do_is_bld=*/1u, key_mask_u8);
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

    if (use_qk_ln) {
      esmc_rope_qkln_bwd_kernel<<<M, 256, 0, stream>>>(
          qkv, b_qkv_p, dq_bhl, dk_bhl, dv_bhl,
          reinterpret_cast<const float*>(bp + lb.q_ln_w),
          reinterpret_cast<const float*>(bp + lb.k_ln_w),
          rope_cos_sin,
          dqkv, B, L, H, cfg.ln_eps_f32, use_qk_ln);
    } else {
      esmc_rope_bwd_vec_no_qkln_kernel<<<vec_rope_grid, 256, 0, stream>>>(
          dq_bhl, dk_bhl, dv_bhl, rope_cos_sin, dqkv, B, L, H);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;

    rc = run_linear_nn(
        h, dev, capturing, l_fp8, M, M_pad, d, 3u * d,
        dqkv, bp + lb.w_qkv, l_fp8 ? (bp + lb.w_qkv_scale) : nullptr,
        x_norm, act_e4m3, act_scale, act_ue8m0, gemm_tmp, w_t_e4m3, w_t_ue8m0,
        cublas_ws, cublas_ws_bytes, stream,
        use_native_mxfp8_bwd,
        wt_layer ? (wt_layer + wt_off.w_qkv_t) : nullptr,
        wt_layer ? (wt_layer + wt_off.w_qkv_t_sf) : nullptr);
    if (rc != AFM_ESMC_OK) return rc;

    const bool is_last_iter = (l == 0);
    bf* next_bf16_out = nullptr;
    float next_bf16_scale = 1.0f;
    uint8_t write_dx = 1u;
    if (is_last_iter && !cfg.x_in_is_fp32) {
      next_bf16_out = static_cast<bf*>(dx_in);
      next_bf16_scale = 1.0f;
      write_dx = 0u;
    } else if (!is_last_iter && is_t1) {
      next_bf16_out = delta;
      next_bf16_scale = inv_res_scale;
      write_dx = 1u;
    }
    if (is_t1) {
      esmc_ln_bwd_from_xh_accum_kernel<<<M, 256, 0, stream>>>(
          xh_attn_bf16, rstd_attn_f32, x_norm, reinterpret_cast<const float*>(bp + lb.attn_ln_w),
          dx_res, M, d, next_bf16_out, next_bf16_scale, write_dx);
    } else {
      esmc_ln_bwd_accum_kernel<<<M, 256, 0, stream>>>(
          x_in_f32, x_norm, reinterpret_cast<const float*>(bp + lb.attn_ln_w),
          dx_res, M, d, cfg.ln_eps_f32, next_bf16_out, next_bf16_scale, write_dx);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_ESMC_ERR_CUDA;
  }

  if (cfg.x_in_is_fp32) {
    return copy_d2d_async(dx_in, dx_res, Md * 4ULL, stream);
  }
  return AFM_ESMC_OK;
}

}  // namespace ariax_formers::esmc

#endif  // (TC2_HAS_CUDA != 0) || __CUDACC__
