// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Standalone CUDA kernels for:
//   - Vectorized uint4 subwarp/warp-per-row LayerNorm / RMSNorm / Identity
//     (C in {64, 128, 256, 384, 512, 768, 1024}, single global read, optional FP32 stats)
//   - SMEM-resident Tensor-Core (mma.sync.m16n8k16) fused SwiGLU & ReLU Transition
//     for C in {64, 128, 256} (H % 32 == 0, covering H=2*C and H=4*C; hidden tensor
//     NEVER touches HBM -> 9x-11.5x HBM cut, <= 36 KiB SMEM, 0 B spills!)
//   - Exact AF3 Alg. 26 AdaLN: sigma(W_g * LN_no_offset(s) + b_g) * LN_no_affine(a) + W_b * LN_no_offset(s)
//   - General chunked SwiGLU & ReLU Transitions fallback (C in {384,768,1024}, AdaLN, etc.)
//   - Vectorized adaLN-Zero gated residual add (alias-safe dst == res_in)
//   - Recomputed SwiGLU/ReLU transition backward (zero hidden-activation tape!)

#include "boltzgen_ops.cuh"
#include "pair_swiglu.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#if defined(__linux__) && defined(__CUDACC__)
#include <cstdlib>
#include <cublasLt.h>
#include <dlfcn.h>
#endif

namespace ariax_formers::pf {
namespace {

using bf = __nv_bfloat16;

constexpr uint32_t kTransChunkTokens = 32768u;

__device__ __forceinline__ float silu_exact_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float bf16_lo(uint32_t u) {
  return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi(uint32_t u) {
  return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
#else
  const bf b0 = __float2bfloat16_rn(lo);
  const bf b1 = __float2bfloat16_rn(hi);
  uint16_t u0 = 0, u1 = 0;
  std::memcpy(&u0, &b0, sizeof(u0));
  std::memcpy(&u1, &b1, sizeof(u1));
  return static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16_nb(uint32_t dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
#else
  (void)dst;
  (void)src;
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
#else
  r[0] = r[1] = r[2] = r[3] = 0u;
  (void)addr;
#endif
}

__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(addr) : "memory");
#else
  r[0] = r[1] = 0u;
  (void)addr;
#endif
}

__device__ __forceinline__ void mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
#endif
}

__device__ __forceinline__ int pt_swz_c(int r, int c16) {
  return (c16 ^ (r & 7)) << 3;
}

__device__ __forceinline__ int pt_swz_32(int r, int c16) {
  return (c16 ^ ((r >> 1) & 3)) << 3;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

template <int NT>
__device__ __forceinline__ float block_sum_nt(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  constexpr int n_warps = NT / 32;
  float s = (threadIdx.x < n_warps) ? smem[threadIdx.x] : 0.0f;
  if (wid == 0) s = warp_sum(s);
  if (threadIdx.x == 0) smem[0] = s;
  __syncthreads();
  return smem[0];
}

inline uint32_t ps_pow2_shift(uint32_t x) noexcept {
  uint32_t s = 0u;
  while (x > 1u) {
    x >>= 1u;
    ++s;
  }
  return s;
}

// Vectorized uint4 single-read subwarp/warp-per-row LayerNorm / RMSNorm / Identity.
// Zero __syncthreads()! Exact two-pass (x - mean)^2 LN variance directly from cached regs.
// Supports C in {64, 128, 192, 256, 320, 384, 448, 512, 768, 1024}.
template <uint32_t C_VAL>
__global__ void __launch_bounds__(128) norm_rows_vec_kernel(
    const bf* __restrict__ x_in,
    bf* __restrict__ x_out,
    float* __restrict__ ln_stats_out,
    uint64_t num_rows,
    uint8_t norm_kind,
    uint8_t has_scale,
    uint8_t has_offset,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float eps) {
  constexpr uint32_t kVecs = C_VAL / 8u;
  constexpr uint32_t kLanes = (kVecs <= 8u) ? 8u : ((kVecs <= 16u) ? 16u : 32u);
  constexpr uint32_t kRowsPerCta = 128u / kLanes;  // 16 (C=64), 8 (C=128), 4 (C>=192)
  constexpr uint32_t kIters = (kVecs + kLanes - 1u) / kLanes;
  constexpr float kInvC = 1.0f / static_cast<float>(C_VAL);

  const uint32_t row_in_cta = threadIdx.x / kLanes;
  const uint32_t lane_c = threadIdx.x & (kLanes - 1u);
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * kRowsPerCta + row_in_cta;
  const bool valid = (row < num_rows);

  const uint4* xr = valid ? reinterpret_cast<const uint4*>(x_in + row * C_VAL) : nullptr;
  uint4* yr = valid ? reinterpret_cast<uint4*>(x_out + row * C_VAL) : nullptr;

  if (norm_kind == AFM_PF_NORM_IDENTITY) {
    if (valid) {
#pragma unroll
      for (uint32_t it = 0; it < kIters; ++it) {
        const uint32_t vi = lane_c + it * kLanes;
        if (vi < kVecs) yr[vi] = xr[vi];
      }
      if (ln_stats_out && lane_c == 0u) {
        ln_stats_out[row * 2ULL] = 0.0f;
        ln_stats_out[row * 2ULL + 1ULL] = 1.0f;
      }
    }
    return;
  }

  float vals[kIters][8];
  float sum = 0.0f;
  float sum_sq = 0.0f;
#pragma unroll
  for (uint32_t it = 0; it < kIters; ++it) {
    const uint32_t vi = lane_c + it * kLanes;
    if (valid && vi < kVecs) {
      const uint4 v = xr[vi];
      vals[it][0] = bf16_lo(v.x);
      vals[it][1] = bf16_hi(v.x);
      vals[it][2] = bf16_lo(v.y);
      vals[it][3] = bf16_hi(v.y);
      vals[it][4] = bf16_lo(v.z);
      vals[it][5] = bf16_hi(v.z);
      vals[it][6] = bf16_lo(v.w);
      vals[it][7] = bf16_hi(v.w);
      if (norm_kind == AFM_PF_NORM_LN) {
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += vals[it][k];
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) sum_sq = fmaf(vals[it][k], vals[it][k], sum_sq);
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) vals[it][k] = 0.0f;
    }
  }

  // Uniform warp participation for subwarp/warp reductions (exact two-pass variance for LN).
  float mean = 0.0f;
  float var = 0.0f;
  if (norm_kind == AFM_PF_NORM_LN) {
#pragma unroll
    for (int o = static_cast<int>(kLanes >> 1); o > 0; o >>= 1) {
      sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    mean = sum * kInvC;
    float var_acc = 0.0f;
#pragma unroll
    for (uint32_t it = 0; it < kIters; ++it) {
      const uint32_t vi = lane_c + it * kLanes;
      if (valid && vi < kVecs) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float d = vals[it][k] - mean;
          var_acc = fmaf(d, d, var_acc);
        }
      }
    }
#pragma unroll
    for (int o = static_cast<int>(kLanes >> 1); o > 0; o >>= 1) {
      var_acc += __shfl_xor_sync(0xffffffffu, var_acc, o);
    }
    var = var_acc * kInvC;
  } else {
#pragma unroll
    for (int o = static_cast<int>(kLanes >> 1); o > 0; o >>= 1) {
      sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
    }
    var = sum_sq * kInvC;
  }
  if (!valid) return;

  const float rstd = rsqrtf(var + eps);
  if (ln_stats_out && lane_c == 0u) {
    ln_stats_out[row * 2ULL] = mean;
    ln_stats_out[row * 2ULL + 1ULL] = rstd;
  }

  const bool use_g = (has_scale && gamma != nullptr);
  const bool use_b = (has_offset && beta != nullptr && norm_kind == AFM_PF_NORM_LN);
#pragma unroll
  for (uint32_t it = 0; it < kIters; ++it) {
    const uint32_t vi = lane_c + it * kLanes;
    if (vi < kVecs) {
      const uint32_t c0 = vi * 8u;
      float o[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float y = (vals[it][k] - mean) * rstd;
        if (use_g) y *= gamma[c0 + k];
        if (use_b) y += beta[c0 + k];
        o[k] = y;
      }
      uint4 out_v;
      out_v.x = pack_bf16x2(o[0], o[1]);
      out_v.y = pack_bf16x2(o[2], o[3]);
      out_v.z = pack_bf16x2(o[4], o[5]);
      out_v.w = pack_bf16x2(o[6], o[7]);
      yr[vi] = out_v;
    }
  }
}

// Right-sized fallback per-row LayerNorm / RMSNorm / Identity in FP32 accumulation.
template <int NT>
__global__ void __launch_bounds__(NT) norm_rows_fallback_kernel(
    const bf* x_in, bf* x_out, float* ln_stats_out,
    uint64_t num_rows, uint32_t C,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    const float* __restrict__ gamma, const float* __restrict__ beta, float eps) {
  __shared__ float smem[NT / 32];
  const uint64_t row = blockIdx.x;
  if (row >= num_rows) return;
  const bf* xr = x_in + row * C;
  bf* yr = x_out + row * C;

  if (norm_kind == AFM_PF_NORM_IDENTITY) {
    for (uint32_t c = threadIdx.x; c < C; c += static_cast<uint32_t>(NT)) {
      yr[c] = xr[c];
    }
    if (ln_stats_out && threadIdx.x == 0) {
      ln_stats_out[row * 2ULL] = 0.0f;
      ln_stats_out[row * 2ULL + 1ULL] = 1.0f;
    }
    return;
  }

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (uint32_t c = threadIdx.x; c < C; c += static_cast<uint32_t>(NT)) {
    const float v = __bfloat162float(xr[c]);
    sum += v;
    sum_sq = fmaf(v, v, sum_sq);
  }
  const float mean = (norm_kind == AFM_PF_NORM_LN)
                         ? (block_sum_nt<NT>(sum, smem) / static_cast<float>(C))
                         : 0.0f;
  __syncthreads();
  const float tot_sq = block_sum_nt<NT>(sum_sq, smem);
  const float var = (norm_kind == AFM_PF_NORM_LN)
                        ? fmaxf(tot_sq / static_cast<float>(C) - mean * mean, 0.0f)
                        : (tot_sq / static_cast<float>(C));
  const float rstd = rsqrtf(var + eps);
  if (ln_stats_out && threadIdx.x == 0) {
    ln_stats_out[row * 2ULL] = mean;
    ln_stats_out[row * 2ULL + 1ULL] = rstd;
  }
  for (uint32_t c = threadIdx.x; c < C; c += static_cast<uint32_t>(NT)) {
    float y = (__bfloat162float(xr[c]) - mean) * rstd;
    if (has_scale && gamma) y *= gamma[c];
    if (has_offset && beta && norm_kind == AFM_PF_NORM_LN) y += beta[c];
    yr[c] = __float2bfloat16_rn(y);
  }
}

// AF3 Alg. 26 AdaLN apply: a_out = sigmoid(g_logits + g_b) * a_norm + b_proj.
__global__ void __launch_bounds__(256) adaln_modulate_kernel(
    bf* a_norm_inplace, const bf* __restrict__ g_logits, const float* __restrict__ g_b,
    const bf* __restrict__ b_proj, uint64_t num_tokens, uint32_t C) {
  const uint64_t total = num_tokens * C;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < total; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c = static_cast<uint32_t>(i % C);
    const float g = sigmoid_f32(__bfloat162float(g_logits[i]) + (g_b ? g_b[c] : 0.0f));
    const float a = __bfloat162float(a_norm_inplace[i]);
    const float b = __bfloat162float(b_proj[i]);
    a_norm_inplace[i] = __float2bfloat16_rn(fmaf(g, a, b));
  }
}

// Out-of-place vectorized uint4 SwiGLU activation (8 BF16/thread, exact FP32 SiLU(a)*b -> BF16 RN).
// Requires H % 8 == 0 and 16B-aligned ab and y. Shift fast-path eliminates 64-bit div for pow2 H.
__global__ void __launch_bounds__(256) swiglu_act_vec_kernel(
    const bf* __restrict__ ab, bf* __restrict__ y, uint64_t tokens, uint32_t H,
    uint32_t h8_shift) {
  const uint32_t h8 = H >> 3;
  const uint64_t row_u4 = static_cast<uint64_t>(H >> 2);  // 2*H / 8
  const uint64_t total = tokens * h8;
  const bool pow2 = ((h8 & (h8 - 1u)) == 0u);
  const uint32_t mask = h8 - 1u;
  const uint4* ab4 = reinterpret_cast<const uint4*>(ab);
  uint4* y4 = reinterpret_cast<uint4*>(y);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = pow2 ? (idx >> h8_shift) : (idx / h8);
    const uint32_t hc = pow2 ? (static_cast<uint32_t>(idx) & mask)
                             : static_cast<uint32_t>(idx - t * h8);
    const uint4* a_ptr = ab4 + t * row_u4 + hc;
    const uint4 av = *a_ptr;
    const uint4 bv = *(a_ptr + h8);
    const float af[8] = {bf16_lo(av.x), bf16_hi(av.x), bf16_lo(av.y), bf16_hi(av.y),
                         bf16_lo(av.z), bf16_hi(av.z), bf16_lo(av.w), bf16_hi(av.w)};
    const float bf_v[8] = {bf16_lo(bv.x), bf16_hi(bv.x), bf16_lo(bv.y), bf16_hi(bv.y),
                           bf16_lo(bv.z), bf16_hi(bv.z), bf16_lo(bv.w), bf16_hi(bv.w)};
    uint4 out_u;
    out_u.x = pack_bf16x2(silu_exact_f32(af[0]) * bf_v[0], silu_exact_f32(af[1]) * bf_v[1]);
    out_u.y = pack_bf16x2(silu_exact_f32(af[2]) * bf_v[2], silu_exact_f32(af[3]) * bf_v[3]);
    out_u.z = pack_bf16x2(silu_exact_f32(af[4]) * bf_v[4], silu_exact_f32(af[5]) * bf_v[5]);
    out_u.w = pack_bf16x2(silu_exact_f32(af[6]) * bf_v[6], silu_exact_f32(af[7]) * bf_v[7]);
    y4[idx] = out_u;
  }
}

// In-place vectorized uint4 SwiGLU activation with exact FP32 SiLU(a)*b -> BF16 RN.
// Eliminates the separate h_act [T, H] buffer (follow with GEMM lda = 2*H!).
// Shift fast-path eliminates 64-bit div for power-of-2 H (e.g., H=1024, 2048).
__global__ void __launch_bounds__(256) swiglu_act_inplace_exact_vec_kernel(
    bf* ab, uint64_t tokens, uint32_t H, uint32_t h8_shift) {
  const uint32_t h8 = H >> 3;
  const uint64_t row_u4 = static_cast<uint64_t>(H >> 2);  // 2*H / 8
  const uint64_t total = tokens * h8;
  const bool pow2 = ((h8 & (h8 - 1u)) == 0u);
  const uint32_t mask = h8 - 1u;
  uint4* ab4 = reinterpret_cast<uint4*>(ab);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = pow2 ? (idx >> h8_shift) : (idx / h8);
    const uint32_t hc = pow2 ? (static_cast<uint32_t>(idx) & mask)
                             : static_cast<uint32_t>(idx - t * h8);
    uint4* a_ptr = ab4 + t * row_u4 + hc;
    const uint4 av = *a_ptr;
    const uint4 bv = *(a_ptr + h8);
    const float af[8] = {bf16_lo(av.x), bf16_hi(av.x), bf16_lo(av.y), bf16_hi(av.y),
                         bf16_lo(av.z), bf16_hi(av.z), bf16_lo(av.w), bf16_hi(av.w)};
    const float bf_v[8] = {bf16_lo(bv.x), bf16_hi(bv.x), bf16_lo(bv.y), bf16_hi(bv.y),
                           bf16_lo(bv.z), bf16_hi(bv.z), bf16_lo(bv.w), bf16_hi(bv.w)};
    uint4 out_u;
    out_u.x = pack_bf16x2(silu_exact_f32(af[0]) * bf_v[0], silu_exact_f32(af[1]) * bf_v[1]);
    out_u.y = pack_bf16x2(silu_exact_f32(af[2]) * bf_v[2], silu_exact_f32(af[3]) * bf_v[3]);
    out_u.z = pack_bf16x2(silu_exact_f32(af[4]) * bf_v[4], silu_exact_f32(af[5]) * bf_v[5]);
    out_u.w = pack_bf16x2(silu_exact_f32(af[6]) * bf_v[6], silu_exact_f32(af[7]) * bf_v[7]);
    *a_ptr = out_u;
  }
}

// Vectorized uint4 ReLU + optional FP32 bias activation in-place (8 BF16/thread).
// Requires H % 8 == 0 and 16B-aligned h_buf.
__global__ void __launch_bounds__(256) relu_bias_vec_kernel(
    bf* h_buf, const float* __restrict__ b1, uint64_t tokens, uint32_t H) {
  const uint32_t h8 = H >> 3;
  const uint64_t total = tokens * h8;
  const bool pow2 = ((h8 & (h8 - 1u)) == 0u);
  const uint32_t mask = h8 - 1u;
  uint4* h4 = reinterpret_cast<uint4*>(h_buf);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t hc = pow2 ? (static_cast<uint32_t>(idx) & mask)
                             : static_cast<uint32_t>(idx % h8);
    const uint32_t c0 = hc << 3;
    const uint4 hv = h4[idx];
    float f[8] = {bf16_lo(hv.x), bf16_hi(hv.x), bf16_lo(hv.y), bf16_hi(hv.y),
                  bf16_lo(hv.z), bf16_hi(hv.z), bf16_lo(hv.w), bf16_hi(hv.w)};
    if (b1) {
#pragma unroll
      for (int k = 0; k < 8; ++k) f[k] += b1[c0 + k];
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) f[k] = (f[k] > 0.0f) ? f[k] : 0.0f;
    uint4 out_u;
    out_u.x = pack_bf16x2(f[0], f[1]);
    out_u.y = pack_bf16x2(f[2], f[3]);
    out_u.z = pack_bf16x2(f[4], f[5]);
    out_u.w = pack_bf16x2(f[6], f[7]);
    h4[idx] = out_u;
  }
}

// SwiGLU activation: y[t, h] = bf16(silu_exact_f32(ab[t, h]) * ab[t, H + h]).
__global__ void __launch_bounds__(256) swiglu_act_kernel(
    const bf* __restrict__ ab, bf* __restrict__ y, uint64_t tokens, uint32_t H) {
  const uint64_t total = tokens * H;
  const uint64_t stride = 2ULL * H;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / H;
    const uint32_t h = static_cast<uint32_t>(idx - t * H);
    const float a = __bfloat162float(ab[t * stride + h]);
    const float b = __bfloat162float(ab[t * stride + H + h]);
    y[idx] = __float2bfloat16_rn(silu_exact_f32(a) * b);
  }
}

// ReLU + optional bias activation in-place.
__global__ void __launch_bounds__(256) relu_bias_kernel(
    bf* h_buf, const float* __restrict__ b1, uint64_t tokens, uint32_t H) {
  const uint64_t total = tokens * H;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t h = static_cast<uint32_t>(idx % H);
    const float v = __bfloat162float(h_buf[idx]) + (b1 ? b1[h] : 0.0f);
    h_buf[idx] = __float2bfloat16_rn(v > 0.0f ? v : 0.0f);
  }
}

// Vectorized uint4 alias-safe residual add with optional bias, adaLN-Zero gate, and broadcast og_logits.
template <bool BROADCAST_COND = false, uint32_t BLOCK = 256u>
__global__ void __launch_bounds__(BLOCK) gated_residual_vec_kernel(
    const bf* res_in, const bf* delta_in, const float* __restrict__ bias_f32,
    const bf* __restrict__ og_logits, const float* __restrict__ og_bias_f32,
    bf* out, uint64_t num_tokens, uint32_t C,
    uint64_t cond_L = 0ULL, uint64_t cond_row_off = 0ULL) {
  const uint64_t vecs_per_row = C >> 3;
  const uint64_t total_vecs = num_tokens * vecs_per_row;
  const bool pow2 = ((vecs_per_row & (vecs_per_row - 1ULL)) == 0ULL);
  const uint64_t mask = vecs_per_row - 1ULL;
  const uint4* r4 = reinterpret_cast<const uint4*>(res_in);
  const uint4* d4 = reinterpret_cast<const uint4*>(delta_in);
  const uint4* o4 = og_logits ? reinterpret_cast<const uint4*>(og_logits) : nullptr;
  uint4* y4 = reinterpret_cast<uint4*>(out);

  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * BLOCK + threadIdx.x;
       idx < total_vecs; idx += static_cast<uint64_t>(gridDim.x) * BLOCK) {
    const uint64_t vec_col = pow2 ? (idx & mask) : (idx % vecs_per_row);
    const uint32_t c0 = static_cast<uint32_t>(vec_col << 3);
    const uint4 rv = r4[idx];
    const uint4 dv = d4[idx];
    float r[8] = {bf16_lo(rv.x), bf16_hi(rv.x), bf16_lo(rv.y), bf16_hi(rv.y),
                  bf16_lo(rv.z), bf16_hi(rv.z), bf16_lo(rv.w), bf16_hi(rv.w)};
    float d[8] = {bf16_lo(dv.x), bf16_hi(dv.x), bf16_lo(dv.y), bf16_hi(dv.y),
                  bf16_lo(dv.z), bf16_hi(dv.z), bf16_lo(dv.w), bf16_hi(dv.w)};
    if (bias_f32) {
#pragma unroll
      for (int k = 0; k < 8; ++k) d[k] += bias_f32[c0 + k];
    }
    if (o4) {
      uint64_t o_idx = idx;
      if constexpr (BROADCAST_COND) {
        const uint64_t tok = idx / vecs_per_row;
        const uint64_t ctok = (tok + cond_row_off) % cond_L;
        o_idx = ctok * vecs_per_row + vec_col;
      }
      const uint4 ov = o4[o_idx];
      const float og[8] = {bf16_lo(ov.x), bf16_hi(ov.x), bf16_lo(ov.y), bf16_hi(ov.y),
                           bf16_lo(ov.z), bf16_hi(ov.z), bf16_lo(ov.w), bf16_hi(ov.w)};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float g = sigmoid_f32(og[k] + (og_bias_f32 ? og_bias_f32[c0 + k] : 0.0f));
        d[k] *= g;
      }
    }
    uint4 res;
    res.x = pack_bf16x2(r[0] + d[0], r[1] + d[1]);
    res.y = pack_bf16x2(r[2] + d[2], r[3] + d[3]);
    res.z = pack_bf16x2(r[4] + d[4], r[5] + d[5]);
    res.w = pack_bf16x2(r[6] + d[6], r[7] + d[7]);
    y4[idx] = res;
  }
}

// Scalar alias-safe residual add fallback with optional broadcast og_logits.
template <bool BROADCAST_COND = false>
__global__ void __launch_bounds__(256) gated_residual_kernel(
    const bf* res_in, const bf* delta_in, const float* __restrict__ bias_f32,
    const bf* __restrict__ og_logits, const float* __restrict__ og_bias_f32,
    bf* out, uint64_t num_tokens, uint32_t C,
    uint64_t cond_L = 0ULL, uint64_t cond_row_off = 0ULL) {
  const uint64_t total = num_tokens * C;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < total; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t tok = i / C;
    const uint32_t c = static_cast<uint32_t>(i - tok * C);
    float d = __bfloat162float(delta_in[i]) + (bias_f32 ? bias_f32[c] : 0.0f);
    if (og_logits) {
      uint64_t o_idx = i;
      if constexpr (BROADCAST_COND) {
        const uint64_t ctok = (tok + cond_row_off) % cond_L;
        o_idx = ctok * C + c;
      }
      const float g = sigmoid_f32(__bfloat162float(og_logits[o_idx]) + (og_bias_f32 ? og_bias_f32[c] : 0.0f));
      d *= g;
    }
    out[i] = __float2bfloat16_rn(__bfloat162float(res_in[i]) + d);
  }
}

// SMEM-resident Tensor-Core (mma.sync.m16n8k16) fused PairTrans SwiGLU / ReLU kernel!
// Reads x_in[BM, C] ONCE via uint4, performs exact FP32 LN/RMSNorm/Identity in regs,
// caches BF16 X_n in SMEM, streams hidden dim H in BH=32 slices computing:
//   SwiGLU: h = silu(X_n @ W_a^T) * (X_n @ W_b^T)   (exact FP32 a / (1 + expf(-a)) * b)
//   ReLU:   h = max(X_n @ W_1^T + b_1, 0)
// and accumulates acc_out += h_bf16 @ W_out^T in FP32 regs; writes x_in + acc_out (+ b_2).
// The H=256/512/1024 hidden tensor NEVER touches HBM (9x-11.5x HBM reduction!).
// SMEM (all <= 36 KiB static -> >= 2 CTAs/SM on sm_86/89/120a, >= 4 CTAs/SM on sm_80/90a):
//   C=64,  BM=64, BH=32, 4x1 warps: ~16.5 KiB
//   C=128, BM=64, BH=32, 4x1 warps: ~29.0 KiB
//   C=256, BM=32, BH=32, 2x2 warps: ~36.0 KiB
template <int C, int BM, int WARP_M, int WARP_N, bool IS_SWIGLU>
__global__ void __launch_bounds__(128) pt_swiglu_tc_fused_kernel(
    const bf* x_in,
    bf* x_out,
    float* __restrict__ ln_stats_out,
    const bf* __restrict__ w_a,     // [H, C]
    const bf* __restrict__ w_b,     // [H, C] (unused when !IS_SWIGLU)
    const bf* __restrict__ w_out,   // [C, H]
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const float* __restrict__ b_1,  // ReLU only [H]
    const float* __restrict__ b_2,  // ReLU only [C]
    uint64_t num_tokens,
    uint32_t H,
    uint8_t norm_kind,
    uint8_t has_scale,
    uint8_t has_offset,
    float eps) {
  static_assert(C == 64 || C == 128 || C == 256, "C must be 64, 128, or 256");
  static_assert(WARP_M * WARP_N == 4, "4 warps / 128 threads");
  static_assert(BM == WARP_M * 16, "Each warp owns 16 rows");

  constexpr int BH = 32;
  constexpr int BH_SUB = 16;
  constexpr int kVecs = C / 8;         // 8, 16, 32
  constexpr int kLanes = kVecs;        // subwarp width per row
  constexpr int kRowsPerPass = 128 / kLanes;
  constexpr int kKTiles = C / 16;      // 4, 8, 16
  constexpr int kHTilesN8 = (WARP_N == 2) ? 1 : 2;
  constexpr int kOutColsPerWarp = C / WARP_N;
  constexpr int kOutTilesN8 = kOutColsPerWarp / 8;
  constexpr float kInvC = 1.0f / static_cast<float>(C);

  __shared__ __align__(16) bf sX[BM][C];
  __shared__ __align__(16) bf sH[BM][BH];
  __shared__ __align__(16) uint8_t sW_raw[
      (sizeof(bf) * (IS_SWIGLU ? 2 : 1) * BH_SUB * C > sizeof(bf) * C * BH)
          ? (sizeof(bf) * (IS_SWIGLU ? 2 : 1) * BH_SUB * C)
          : (sizeof(bf) * C * BH)];
  __shared__ float sG[C];
  __shared__ float sB[C];

  bf (*sWa)[C] = reinterpret_cast<bf (*)[C]>(sW_raw);
  bf (*sWb)[C] = reinterpret_cast<bf (*)[C]>(sW_raw + sizeof(bf) * BH_SUB * C);
  bf (*sWo)[BH] = reinterpret_cast<bf (*)[BH]>(sW_raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid / WARP_N;
  const int wn = wid % WARP_N;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const uint64_t tok_base = static_cast<uint64_t>(blockIdx.x) * BM;

  // Load affine norm params once per CTA.
  for (int c = tid; c < C; c += 128) {
    sG[c] = (has_scale && ln_s) ? ln_s[c] : 1.0f;
    sB[c] = (has_offset && ln_b && norm_kind == AFM_PF_NORM_LN) ? ln_b[c] : 0.0f;
  }
  __syncthreads();

  // Stage 0: Load x_in[BM, C] once, exact FP32 LN/RMSNorm/Identity, pack BF16 into swizzled sX.
  const int row_in_pass = tid / kLanes;
  const int lane_c = tid & (kLanes - 1);
  const int c0 = lane_c * 8;
  for (int pass = 0; pass < BM; pass += kRowsPerPass) {
    const int r = pass + row_in_pass;
    const uint64_t tok = tok_base + static_cast<uint64_t>(r);
    const bool valid = (tok < num_tokens);

    float xv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float sum = 0.0f, sum_sq = 0.0f;
    if (valid) {
      const uint4 zv = reinterpret_cast<const uint4*>(x_in + tok * C)[lane_c];
      xv[0] = bf16_lo(zv.x);
      xv[1] = bf16_hi(zv.x);
      xv[2] = bf16_lo(zv.y);
      xv[3] = bf16_hi(zv.y);
      xv[4] = bf16_lo(zv.z);
      xv[5] = bf16_hi(zv.z);
      xv[6] = bf16_lo(zv.w);
      xv[7] = bf16_hi(zv.w);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sum += xv[k];
        sum_sq = fmaf(xv[k], xv[k], sum_sq);
      }
    }
    if (norm_kind != AFM_PF_NORM_IDENTITY) {
      float mean = 0.0f;
      float var = 0.0f;
      if (norm_kind == AFM_PF_NORM_LN) {
#pragma unroll
        for (int o = kLanes >> 1; o > 0; o >>= 1) {
          sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        mean = sum * kInvC;
        float var_acc = 0.0f;
        if (valid) {
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const float d = xv[k] - mean;
            var_acc = fmaf(d, d, var_acc);
          }
        }
#pragma unroll
        for (int o = kLanes >> 1; o > 0; o >>= 1) {
          var_acc += __shfl_xor_sync(0xffffffffu, var_acc, o);
        }
        var = var_acc * kInvC;
      } else {
#pragma unroll
        for (int o = kLanes >> 1; o > 0; o >>= 1) {
          sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
        }
        var = sum_sq * kInvC;
      }
      const float rstd = rsqrtf(var + eps);
      if (valid) {
        if (ln_stats_out && lane_c == 0) {
          ln_stats_out[tok * 2ULL] = mean;
          ln_stats_out[tok * 2ULL + 1ULL] = rstd;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          xv[k] = fmaf((xv[k] - mean) * rstd, sG[c0 + k], sB[c0 + k]);
        }
      }
    } else if (valid && ln_stats_out && lane_c == 0) {
      ln_stats_out[tok * 2ULL] = 0.0f;
      ln_stats_out[tok * 2ULL + 1ULL] = 1.0f;
    }

    uint4 out_u;
    if (valid) {
      out_u.x = pack_bf16x2(xv[0], xv[1]);
      out_u.y = pack_bf16x2(xv[2], xv[3]);
      out_u.z = pack_bf16x2(xv[4], xv[5]);
      out_u.w = pack_bf16x2(xv[6], xv[7]);
    } else {
      out_u = make_uint4(0u, 0u, 0u, 0u);
    }
    *reinterpret_cast<uint4*>(&sX[r][pt_swz_c(r, lane_c)]) = out_u;
  }
  __syncthreads();

  float acc_out[kOutTilesN8][4];
#pragma unroll
  for (int nt = 0; nt < kOutTilesN8; ++nt) {
    acc_out[nt][0] = 0.0f;
    acc_out[nt][1] = 0.0f;
    acc_out[nt][2] = 0.0f;
    acc_out[nt][3] = 0.0f;
  }

  const int r0 = wm * 16 + gid;
  const int r1 = r0 + 8;

  for (uint32_t h0 = 0u; h0 < H; h0 += BH) {
    // Stage 1: Compute sH[BM, 32] in two BH_SUB=16 slices.
#pragma unroll
    for (int h_sub = 0; h_sub < 2; ++h_sub) {
      const uint32_t h_off = h0 + static_cast<uint32_t>(h_sub * BH_SUB);
      for (int idx = tid; idx < BH_SUB * kVecs; idx += 128) {
        const int hr = idx / kVecs;
        const int c16 = idx % kVecs;
        const int swz = pt_swz_c(hr, c16);
        const uint64_t g_off = static_cast<uint64_t>(h_off + hr) * C + c16 * 8;
        cp16_nb(smem_u32(&sWa[hr][swz]), w_a + g_off);
        if constexpr (IS_SWIGLU) {
          cp16_nb(smem_u32(&sWb[hr][swz]), w_b + g_off);
        }
      }
      cp_commit();
      cp_wait<0>();
      __syncthreads();

      float acc_a[kHTilesN8][4];
      float acc_b[IS_SWIGLU ? kHTilesN8 : 1][4];
#pragma unroll
      for (int nt = 0; nt < kHTilesN8; ++nt) {
        acc_a[nt][0] = acc_a[nt][1] = acc_a[nt][2] = acc_a[nt][3] = 0.0f;
        if constexpr (IS_SWIGLU) {
          acc_b[nt][0] = acc_b[nt][1] = acc_b[nt][2] = acc_b[nt][3] = 0.0f;
        }
      }

#pragma unroll
      for (int kt = 0; kt < kKTiles; ++kt) {
        const int xr = wm * 16 + (lane & 15);
        const int xc16 = kt * 2 + (lane >> 4);
        uint32_t x_f[4];
        ldsm_x4(x_f, smem_u32(&sX[xr][pt_swz_c(xr, xc16)]));

        if constexpr (WARP_N == 1) {
          const int wr = ((lane >> 4) * 8) + (lane & 7);
          const int wc16 = kt * 2 + ((lane >> 3) & 1);
          uint32_t wa_f[4];
          ldsm_x4(wa_f, smem_u32(&sWa[wr][pt_swz_c(wr, wc16)]));
          mma_m16n8k16(acc_a[0], x_f, wa_f[0], wa_f[1]);
          mma_m16n8k16(acc_a[1], x_f, wa_f[2], wa_f[3]);
          if constexpr (IS_SWIGLU) {
            uint32_t wb_f[4];
            ldsm_x4(wb_f, smem_u32(&sWb[wr][pt_swz_c(wr, wc16)]));
            mma_m16n8k16(acc_b[0], x_f, wb_f[0], wb_f[1]);
            mma_m16n8k16(acc_b[1], x_f, wb_f[2], wb_f[3]);
          }
        } else {
          const int wr = wn * 8 + (lane & 7);
          const int wc16 = kt * 2 + ((lane >> 3) & 1);
          uint32_t wa_f[2];
          ldsm_x2(wa_f, smem_u32(&sWa[wr][pt_swz_c(wr, wc16)]));
          mma_m16n8k16(acc_a[0], x_f, wa_f[0], wa_f[1]);
          if constexpr (IS_SWIGLU) {
            uint32_t wb_f[2];
            ldsm_x2(wb_f, smem_u32(&sWb[wr][pt_swz_c(wr, wc16)]));
            mma_m16n8k16(acc_b[0], x_f, wb_f[0], wb_f[1]);
          }
        }
      }

#pragma unroll
      for (int nt = 0; nt < kHTilesN8; ++nt) {
        const int h_c16 = h_sub * 2 + wn * kHTilesN8 + nt;
        float v0, v1, v2, v3;
        if constexpr (IS_SWIGLU) {
          v0 = silu_exact_f32(acc_a[nt][0]) * acc_b[nt][0];
          v1 = silu_exact_f32(acc_a[nt][1]) * acc_b[nt][1];
          v2 = silu_exact_f32(acc_a[nt][2]) * acc_b[nt][2];
          v3 = silu_exact_f32(acc_a[nt][3]) * acc_b[nt][3];
        } else {
          const uint32_t hc = h0 + static_cast<uint32_t>(h_c16 * 8 + 2 * tid4);
          const float b0 = b_1 ? b_1[hc] : 0.0f;
          const float b1 = b_1 ? b_1[hc + 1u] : 0.0f;
          v0 = fmaxf(acc_a[nt][0] + b0, 0.0f);
          v1 = fmaxf(acc_a[nt][1] + b1, 0.0f);
          v2 = fmaxf(acc_a[nt][2] + b0, 0.0f);
          v3 = fmaxf(acc_a[nt][3] + b1, 0.0f);
        }
        *reinterpret_cast<uint32_t*>(&sH[r0][pt_swz_32(r0, h_c16) + 2 * tid4]) = pack_bf16x2(v0, v1);
        *reinterpret_cast<uint32_t*>(&sH[r1][pt_swz_32(r1, h_c16) + 2 * tid4]) = pack_bf16x2(v2, v3);
      }
      __syncthreads();
    }

    // Stage 2: Load w_out[C, h0:h0+32] over dead sW.ab.
    for (int idx = tid; idx < C * 4; idx += 128) {
      const int r = idx >> 2;
      const int c16 = idx & 3;
      cp16_nb(smem_u32(&sWo[r][pt_swz_32(r, c16)]),
              w_out + static_cast<uint64_t>(r) * H + h0 + c16 * 8);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    // Stage 3: acc_out[16, C/WARP_N] += sH[16, 32] @ sW.wo[C/WARP_N, 32]^T.
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int hr = wm * 16 + (lane & 15);
      const int hc16 = kt * 2 + (lane >> 4);
      uint32_t h_f[4];
      ldsm_x4(h_f, smem_u32(&sH[hr][pt_swz_32(hr, hc16)]));
#pragma unroll
      for (int nt16 = 0; nt16 < kOutTilesN8 / 2; ++nt16) {
        const int n_tile = wn * kOutColsPerWarp + nt16 * 16;
        const int wr = n_tile + ((lane >> 4) * 8) + (lane & 7);
        const int wc16 = kt * 2 + ((lane >> 3) & 1);
        uint32_t wo_f[4];
        ldsm_x4(wo_f, smem_u32(&sWo[wr][pt_swz_32(wr, wc16)]));
        mma_m16n8k16(acc_out[nt16 * 2 + 0], h_f, wo_f[0], wo_f[1]);
        mma_m16n8k16(acc_out[nt16 * 2 + 1], h_f, wo_f[2], wo_f[3]);
      }
    }
    __syncthreads();
  }

  // Alias-safe residual epilogue: x_out = x_in + acc_out (+ b_2).
  const uint64_t tok0 = tok_base + static_cast<uint64_t>(r0);
  const uint64_t tok1 = tok_base + static_cast<uint64_t>(r1);
#pragma unroll
  for (int nt = 0; nt < kOutTilesN8; ++nt) {
    const uint32_t col = static_cast<uint32_t>(wn * kOutColsPerWarp + nt * 8 + 2 * tid4);
    const float bias0 = (!IS_SWIGLU && b_2) ? b_2[col] : 0.0f;
    const float bias1 = (!IS_SWIGLU && b_2) ? b_2[col + 1u] : 0.0f;
    if (tok0 < num_tokens) {
      const uint32_t rx = *reinterpret_cast<const uint32_t*>(x_in + tok0 * C + col);
      *reinterpret_cast<uint32_t*>(x_out + tok0 * C + col) =
          pack_bf16x2(bf16_lo(rx) + acc_out[nt][0] + bias0,
                      bf16_hi(rx) + acc_out[nt][1] + bias1);
    }
    if (tok1 < num_tokens) {
      const uint32_t rx = *reinterpret_cast<const uint32_t*>(x_in + tok1 * C + col);
      *reinterpret_cast<uint32_t*>(x_out + tok1 * C + col) =
          pack_bf16x2(bf16_lo(rx) + acc_out[nt][2] + bias0,
                      bf16_hi(rx) + acc_out[nt][3] + bias1);
    }
  }
}

// Vectorized uint4 SwiGLU backward (8 BF16/thread, shift fast-path for pow2 H).
// Requires H % 8 == 0 and 16B-aligned ab, dy, dab.
__global__ void __launch_bounds__(256) swiglu_bwd_vec_kernel(
    const bf* __restrict__ ab, const bf* __restrict__ dy, bf* __restrict__ dab,
    uint64_t tokens, uint32_t H, uint32_t h8_shift) {
  const uint32_t h8 = H >> 3;
  const uint64_t row_u4 = static_cast<uint64_t>(H >> 2);  // 2*H / 8
  const uint64_t total = tokens * h8;
  const bool pow2 = ((h8 & (h8 - 1u)) == 0u);
  const uint32_t mask = h8 - 1u;
  const uint4* ab4 = reinterpret_cast<const uint4*>(ab);
  const uint4* dy4 = reinterpret_cast<const uint4*>(dy);
  uint4* dab4 = reinterpret_cast<uint4*>(dab);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = pow2 ? (idx >> h8_shift) : (idx / h8);
    const uint32_t hc = pow2 ? (static_cast<uint32_t>(idx) & mask)
                             : static_cast<uint32_t>(idx - t * h8);
    const uint64_t off_a = t * row_u4 + hc;
    const uint4 av = ab4[off_a];
    const uint4 bv = ab4[off_a + h8];
    const uint4 gv = dy4[idx];
    const uint32_t au[4] = {av.x, av.y, av.z, av.w};
    const uint32_t bu[4] = {bv.x, bv.y, bv.z, bv.w};
    const uint32_t gu[4] = {gv.x, gv.y, gv.z, gv.w};
    uint32_t daw[4];
    uint32_t dbw[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float a0 = bf16_lo(au[w]), a1 = bf16_hi(au[w]);
      const float b0 = bf16_lo(bu[w]), b1 = bf16_hi(bu[w]);
      const float g0 = bf16_lo(gu[w]), g1 = bf16_hi(gu[w]);
      const float s0 = sigmoid_f32(a0), s1 = sigmoid_f32(a1);
      const float ds0 = s0 * (1.0f + a0 * (1.0f - s0));
      const float ds1 = s1 * (1.0f + a1 * (1.0f - s1));
      daw[w] = pack_bf16x2(g0 * b0 * ds0, g1 * b1 * ds1);
      dbw[w] = pack_bf16x2(g0 * (a0 * s0), g1 * (a1 * s1));
    }
    dab4[off_a] = make_uint4(daw[0], daw[1], daw[2], daw[3]);
    dab4[off_a + h8] = make_uint4(dbw[0], dbw[1], dbw[2], dbw[3]);
  }
}

// Recompute SwiGLU backward pointwise: given ab = [a, b] and dy = d(silu(a)*b),
// write dab = [da, db] where da = dy * b * silu'(a), db = dy * silu(a).
__global__ void __launch_bounds__(256) swiglu_bwd_kernel(
    const bf* __restrict__ ab, const bf* __restrict__ dy, bf* __restrict__ dab,
    uint64_t tokens, uint32_t H) {
  const uint64_t total = tokens * H;
  const uint64_t stride = 2ULL * H;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / H;
    const uint32_t h = static_cast<uint32_t>(idx - t * H);
    const float a = __bfloat162float(ab[t * stride + h]);
    const float b = __bfloat162float(ab[t * stride + H + h]);
    const float g = __bfloat162float(dy[idx]);
    const float sig = sigmoid_f32(a);
    const float sa = a * sig;
    const float dsig = sig * (1.0f + a * (1.0f - sig));
    dab[t * stride + h] = __float2bfloat16_rn(g * b * dsig);
    dab[t * stride + H + h] = __float2bfloat16_rn(g * sa);
  }
}

// Vectorized uint4 ReLU backward pointwise (8 BF16/thread).
__global__ void __launch_bounds__(256) relu_bwd_vec_kernel(
    const bf* __restrict__ h_pre, const float* __restrict__ b1,
    const bf* __restrict__ dy, bf* __restrict__ dh,
    uint64_t tokens, uint32_t H) {
  const uint32_t h8 = H >> 3;
  const uint64_t total = tokens * h8;
  const bool pow2 = ((h8 & (h8 - 1u)) == 0u);
  const uint32_t mask = h8 - 1u;
  const uint4* hp4 = reinterpret_cast<const uint4*>(h_pre);
  const uint4* dy4 = reinterpret_cast<const uint4*>(dy);
  uint4* dh4 = reinterpret_cast<uint4*>(dh);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t hc = pow2 ? (static_cast<uint32_t>(idx) & mask)
                             : static_cast<uint32_t>(idx % h8);
    const uint32_t c0 = hc << 3;
    const uint4 hv = hp4[idx];
    const uint4 gv = dy4[idx];
    const uint32_t hu[4] = {hv.x, hv.y, hv.z, hv.w};
    const uint32_t gu[4] = {gv.x, gv.y, gv.z, gv.w};
    uint32_t ow[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float v0 = bf16_lo(hu[w]) + (b1 ? b1[c0 + w * 2 + 0] : 0.0f);
      const float v1 = bf16_hi(hu[w]) + (b1 ? b1[c0 + w * 2 + 1] : 0.0f);
      const uint32_t d0 = (v0 > 0.0f) ? (gu[w] & 0x0000ffffu) : 0u;
      const uint32_t d1 = (v1 > 0.0f) ? (gu[w] & 0xffff0000u) : 0u;
      ow[w] = d0 | d1;
    }
    dh4[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }
}

// ReLU backward pointwise: dh = (h_pre + b1 > 0) ? dy : 0.
__global__ void __launch_bounds__(256) relu_bwd_kernel(
    const bf* __restrict__ h_pre, const float* __restrict__ b1,
    const bf* __restrict__ dy, bf* __restrict__ dh,
    uint64_t tokens, uint32_t H) {
  const uint64_t total = tokens * H;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t h = static_cast<uint32_t>(idx % H);
    const float v = __bfloat162float(h_pre[idx]) + (b1 ? b1[h] : 0.0f);
    dh[idx] = (v > 0.0f) ? dy[idx] : __float2bfloat16_rn(0.0f);
  }
}

// Single-read uint4 subwarp/warp-per-row LayerNorm / RMSNorm / Identity backward + residual add.
// Zero __syncthreads(), alias-safe (dx_in may alias dx_out, dx_n, or x_in).
template <uint32_t C_VAL>
__global__ void __launch_bounds__(128) norm_bwd_res_vec_kernel(
    const bf* x_in, const float* __restrict__ ln_stats,
    const bf* dx_n, const bf* dx_out,
    bf* dx_in, uint64_t num_rows,
    uint8_t norm_kind, uint8_t has_scale, const float* __restrict__ gamma) {
  constexpr uint32_t kVecs = C_VAL / 8u;
  constexpr uint32_t kLanes = (kVecs <= 8u) ? 8u : ((kVecs <= 16u) ? 16u : 32u);
  constexpr uint32_t kRowsPerCta = 128u / kLanes;
  constexpr uint32_t kIters = (kVecs + kLanes - 1u) / kLanes;
  constexpr float kInvC = 1.0f / static_cast<float>(C_VAL);

  const uint32_t row_in_cta = threadIdx.x / kLanes;
  const uint32_t lane_c = threadIdx.x & (kLanes - 1u);
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * kRowsPerCta + row_in_cta;
  const bool valid = (row < num_rows);

  const uint4* xr = valid ? reinterpret_cast<const uint4*>(x_in + row * C_VAL) : nullptr;
  const uint4* dr = valid ? reinterpret_cast<const uint4*>(dx_n + row * C_VAL) : nullptr;
  const uint4* dor = valid ? reinterpret_cast<const uint4*>(dx_out + row * C_VAL) : nullptr;
  uint4* out4 = valid ? reinterpret_cast<uint4*>(dx_in + row * C_VAL) : nullptr;

  if (norm_kind == AFM_PF_NORM_IDENTITY) {
    if (valid) {
#pragma unroll
      for (uint32_t it = 0u; it < kIters; ++it) {
        const uint32_t vi = lane_c + it * kLanes;
        if (vi < kVecs) {
          const uint4 gv = dor[vi];
          const uint4 dv = dr[vi];
          out4[vi] = make_uint4(
              pack_bf16x2(bf16_lo(gv.x) + bf16_lo(dv.x), bf16_hi(gv.x) + bf16_hi(dv.x)),
              pack_bf16x2(bf16_lo(gv.y) + bf16_lo(dv.y), bf16_hi(gv.y) + bf16_hi(dv.y)),
              pack_bf16x2(bf16_lo(gv.z) + bf16_lo(dv.z), bf16_hi(gv.z) + bf16_hi(dv.z)),
              pack_bf16x2(bf16_lo(gv.w) + bf16_lo(dv.w), bf16_hi(gv.w) + bf16_hi(dv.w)));
        }
      }
    }
    return;
  }

  const float mean = (valid && norm_kind == AFM_PF_NORM_LN) ? ln_stats[row * 2ULL] : 0.0f;
  const float rstd = valid ? ln_stats[row * 2ULL + 1ULL] : 0.0f;
  const bool use_g = (has_scale && gamma != nullptr);

  uint4 x_raw[kIters];
  uint4 d_raw[kIters];
  float c1 = 0.0f;
  float c2 = 0.0f;
#pragma unroll
  for (uint32_t it = 0u; it < kIters; ++it) {
    const uint32_t vi = lane_c + it * kLanes;
    if (valid && vi < kVecs) {
      const uint4 xv = xr[vi];
      const uint4 dv = dr[vi];
      x_raw[it] = xv;
      d_raw[it] = dv;
      const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
      const uint32_t du[4] = {dv.x, dv.y, dv.z, dv.w};
      const uint32_t c0 = vi << 3;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float g0 = use_g ? gamma[c0 + w * 2 + 0] : 1.0f;
        const float g1 = use_g ? gamma[c0 + w * 2 + 1] : 1.0f;
        const float dy0 = bf16_lo(du[w]) * g0;
        const float dy1 = bf16_hi(du[w]) * g1;
        const float xh0 = (bf16_lo(xu[w]) - mean) * rstd;
        const float xh1 = (bf16_hi(xu[w]) - mean) * rstd;
        c1 += dy0 + dy1;
        c2 = fmaf(dy0, xh0, fmaf(dy1, xh1, c2));
      }
    } else {
      x_raw[it] = make_uint4(0u, 0u, 0u, 0u);
      d_raw[it] = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  // Uniform subwarp/warp reduction.
#pragma unroll
  for (int o = static_cast<int>(kLanes >> 1); o > 0; o >>= 1) {
    c1 += __shfl_xor_sync(0xffffffffu, c1, o);
    c2 += __shfl_xor_sync(0xffffffffu, c2, o);
  }
  if (!valid) return;

  const float s1 = (norm_kind == AFM_PF_NORM_LN) ? (c1 * kInvC) : 0.0f;
  const float s2 = c2 * kInvC;
#pragma unroll
  for (uint32_t it = 0u; it < kIters; ++it) {
    const uint32_t vi = lane_c + it * kLanes;
    if (vi < kVecs) {
      const uint4 ov_in = dor[vi];
      const uint32_t xu[4] = {x_raw[it].x, x_raw[it].y, x_raw[it].z, x_raw[it].w};
      const uint32_t du[4] = {d_raw[it].x, d_raw[it].y, d_raw[it].z, d_raw[it].w};
      const uint32_t ou[4] = {ov_in.x, ov_in.y, ov_in.z, ov_in.w};
      const uint32_t c0 = vi << 3;
      uint32_t ow[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float g0 = use_g ? gamma[c0 + w * 2 + 0] : 1.0f;
        const float g1 = use_g ? gamma[c0 + w * 2 + 1] : 1.0f;
        const float dy0 = bf16_lo(du[w]) * g0;
        const float dy1 = bf16_hi(du[w]) * g1;
        const float xh0 = (bf16_lo(xu[w]) - mean) * rstd;
        const float xh1 = (bf16_hi(xu[w]) - mean) * rstd;
        const float dx0 = rstd * (dy0 - s1 - xh0 * s2);
        const float dx1 = rstd * (dy1 - s1 - xh1 * s2);
        ow[w] = pack_bf16x2(bf16_lo(ou[w]) + dx0, bf16_hi(ou[w]) + dx1);
      }
      out4[vi] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
  }
}

// LayerNorm / RMSNorm input gradient + residual add: dx_in = dx_out + norm_bwd(dx_n, x_in, stats).
__global__ void __launch_bounds__(256) norm_bwd_res_kernel(
    const bf* __restrict__ x_in, const float* __restrict__ ln_stats,
    const bf* __restrict__ dx_n, const bf* __restrict__ dx_out,
    bf* dx_in, uint64_t num_rows, uint32_t C,
    uint8_t norm_kind, uint8_t has_scale, const float* __restrict__ gamma) {
  __shared__ float smem1[8];
  __shared__ float smem2[8];
  const uint64_t row = blockIdx.x;
  if (row >= num_rows) return;
  const bf* xr = x_in + row * C;
  const bf* dr = dx_n + row * C;
  const bf* dor = dx_out + row * C;
  bf* out = dx_in + row * C;

  if (norm_kind == AFM_PF_NORM_IDENTITY) {
    for (uint32_t c = threadIdx.x; c < C; c += 256u) {
      out[c] = __float2bfloat16_rn(__bfloat162float(dor[c]) + __bfloat162float(dr[c]));
    }
    return;
  }

  const float mean = ln_stats[row * 2ULL];
  const float rstd = ln_stats[row * 2ULL + 1ULL];
  float c1 = 0.0f, c2 = 0.0f;
  for (uint32_t c = threadIdx.x; c < C; c += 256u) {
    const float g = (has_scale && gamma) ? gamma[c] : 1.0f;
    const float dy_g = __bfloat162float(dr[c]) * g;
    const float xhat = (__bfloat162float(xr[c]) - mean) * rstd;
    c1 += dy_g;
    c2 = fmaf(dy_g, xhat, c2);
  }
  const float s1 = (norm_kind == AFM_PF_NORM_LN) ? (block_sum_nt<256>(c1, smem1) / static_cast<float>(C)) : 0.0f;
  const float s2 = block_sum_nt<256>(c2, smem2) / static_cast<float>(C);
  for (uint32_t c = threadIdx.x; c < C; c += 256u) {
    const float g = (has_scale && gamma) ? gamma[c] : 1.0f;
    const float dy_g = __bfloat162float(dr[c]) * g;
    const float xhat = (__bfloat162float(xr[c]) - mean) * rstd;
    const float dx = rstd * (dy_g - s1 - xhat * s2);
    out[c] = __float2bfloat16_rn(__bfloat162float(dor[c]) + dx);
  }
}

// ---------------------------------------------------------------------------
// W5-DIFF: Fused C_s=768 AdaLN-SwiGLU (H % 32 == 0, incl. H=1536)
//   - Static SMEM: 46,080 B (45.0 KiB <= 49,152 B -> 2 CTAs/SM on sm_120a/sm_89!)
//   - 8 warps (256 threads), __launch_bounds__(256, 2), 0 B spills
//   - Exact FP32 AdaLN + exact FP32 SiLU (silu(a)*b) + FP32 accumulation
//   - Zero HBM round-trips for a_norm, a_mod, ab[T, 2*H], h[T, H], AND delta[T, 768]!
//   - Epilogue residual uses RAW-s_cond-projected og_logits (AF3 Alg. 26!)
//   - Performance guard: length-gated epilogue fusion (APPLY_RES=true/false)
// ---------------------------------------------------------------------------
template <bool APPLY_RES>
__global__ void __launch_bounds__(256, 2) diff_adaln_swiglu_full_c768_kernel(
    const bf* a_in,
    const bf* __restrict__ g_logits,
    const float* __restrict__ g_b,
    const bf* __restrict__ b_proj,
    const bf* __restrict__ w_a,     // [H, 768]
    const bf* __restrict__ w_b,     // [H, 768]
    const bf* __restrict__ w_out,   // [768, H]
    const bf* __restrict__ og_logits,  // [T, 768] from RAW s_cond @ og_w^T (nullable)
    const float* __restrict__ og_b,    // [768] FP32 (nullable)
    bf* a_out,                         // [T, 768] (may alias a_in when APPLY_RES==true)
    uint64_t num_tokens,
    uint32_t H,
    float eps) {
  constexpr int kC = 768;
  constexpr int kBM = 16;
  constexpr int kBH = 32;
  constexpr int kVecs = kC / 8;  // 96 uint4/row
  constexpr float kInvC = 1.0f / static_cast<float>(kC);

  struct alignas(16) SmemC768 {
    bf sA_n[kBM][kC];           // 24,576 B (swizzled AdaLN output)
    uint8_t sW_union[16384u];   // max(sWa[2][32][64]+sWb[2][32][64]=16,384 B, sWo[192][32]=12,288 B)
    bf sH[kBM][kBH];            // 1,024 B (swizzled SwiGLU hidden)
    float sPart[2u][kBM][kBH];  // 4,096 B (k_half==1 partial sums for a, b)
  };
  static_assert(sizeof(SmemC768) == 46080u, "SmemC768 must be 45.0 KiB");
  static_assert(sizeof(SmemC768) <= 49152u, "SmemC768 exceeds 48 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemC768 smem;
  bf (*sWa)[32][64] = reinterpret_cast<bf (*)[32][64]>(smem.sW_union);
  bf (*sWb)[32][64] = reinterpret_cast<bf (*)[32][64]>(smem.sW_union + 8192u);
  bf (*sWo)[32] = reinterpret_cast<bf (*)[32]>(smem.sW_union);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const uint64_t tok_base = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kBM);

  // Stage 0: 16-lane subwarp per row exact FP32 LN_no_affine(a_in) + AdaLN modulation.
  // Two-pass over L1-cached a_in keeps live regs minimal (guaranteed 0 B spills!).
  {
    const int r = tid >> 4;        // 0..15
    const int lane_c = tid & 15;   // 0..15
    const uint64_t tok = tok_base + static_cast<uint64_t>(r);
    const bool valid = (tok < num_tokens);

    float sum = 0.0f;
    float sum_sq = 0.0f;
    if (valid) {
      const uint4* ar = reinterpret_cast<const uint4*>(a_in + tok * kC);
#pragma unroll
      for (int it = 0; it < 6; ++it) {
        const uint4 v = ar[lane_c + it * 16];
        const float f[8] = {bf16_lo(v.x), bf16_hi(v.x), bf16_lo(v.y), bf16_hi(v.y),
                            bf16_lo(v.z), bf16_hi(v.z), bf16_lo(v.w), bf16_hi(v.w)};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sum += f[k];
          sum_sq = fmaf(f[k], f[k], sum_sq);
        }
      }
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      sum += __shfl_xor_sync(0xffffffffu, sum, o);
      sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
    }
    const float mean = sum * kInvC;
    const float var = fmaxf(sum_sq * kInvC - mean * mean, 0.0f);
    const float rstd = rsqrtf(var + eps);

    if (valid) {
      const uint4* ar = reinterpret_cast<const uint4*>(a_in + tok * kC);
      const uint4* gr = reinterpret_cast<const uint4*>(g_logits + tok * kC);
      const uint4* br = reinterpret_cast<const uint4*>(b_proj + tok * kC);
#pragma unroll
      for (int it = 0; it < 6; ++it) {
        const int vi = lane_c + it * 16;
        const int c0 = vi * 8;
        const uint4 av = ar[vi];
        const uint4 gv = gr[vi];
        const uint4 bv = br[vi];
        const float a[8] = {bf16_lo(av.x), bf16_hi(av.x), bf16_lo(av.y), bf16_hi(av.y),
                            bf16_lo(av.z), bf16_hi(av.z), bf16_lo(av.w), bf16_hi(av.w)};
        const float g[8] = {bf16_lo(gv.x), bf16_hi(gv.x), bf16_lo(gv.y), bf16_hi(gv.y),
                            bf16_lo(gv.z), bf16_hi(gv.z), bf16_lo(gv.w), bf16_hi(gv.w)};
        const float b[8] = {bf16_lo(bv.x), bf16_hi(bv.x), bf16_lo(bv.y), bf16_hi(bv.y),
                            bf16_lo(bv.z), bf16_hi(bv.z), bf16_lo(bv.w), bf16_hi(bv.w)};
        float m[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float an = (a[k] - mean) * rstd;
          const float gate = sigmoid_f32(g[k] + (g_b ? g_b[c0 + k] : 0.0f));
          m[k] = fmaf(gate, an, b[k]);
        }
        uint4 out_u;
        out_u.x = pack_bf16x2(m[0], m[1]);
        out_u.y = pack_bf16x2(m[2], m[3]);
        out_u.z = pack_bf16x2(m[4], m[5]);
        out_u.w = pack_bf16x2(m[6], m[7]);
        *reinterpret_cast<uint4*>(&smem.sA_n[r][pt_swz_c(r, vi)]) = out_u;
      }
    } else {
#pragma unroll
      for (int it = 0; it < 6; ++it) {
        const int vi = lane_c + it * 16;
        *reinterpret_cast<uint4*>(&smem.sA_n[r][pt_swz_c(r, vi)]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  __syncthreads();

  // Accumulate ALL 768 output columns across 8 warps (96 cols/warp = 12 n8 tiles = 48 regs).
  float acc_out[12][4];
#pragma unroll
  for (int nt = 0; nt < 12; ++nt) {
    acc_out[nt][0] = 0.0f;
    acc_out[nt][1] = 0.0f;
    acc_out[nt][2] = 0.0f;
    acc_out[nt][3] = 0.0f;
  }

  const int wn_h = wid & 3;
  const int k_half = wid >> 2;
  const int r0 = gid;
  const int r1 = gid + 8;

  for (uint32_t h0 = 0u; h0 < H; h0 += static_cast<uint32_t>(kBH)) {
    float acc_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Stage 1: Up projections a = sA_n @ W_a^T, b = sA_n @ W_b^T (6 x 128 = 768).
    const int l_hr = tid >> 3;    // 0..31
    const int l_c16 = tid & 7;    // 0..7
    const int l_swz = pt_swz_c(l_hr, l_c16);
    for (int k_blk = 0; k_blk < 6; ++k_blk) {
      const uint64_t row_off = static_cast<uint64_t>(h0 + l_hr) * kC;
      const int k0 = k_blk * 128 + l_c16 * 8;
      cp16_nb(smem_u32(&sWa[0][l_hr][l_swz]), w_a + row_off + k0);
      cp16_nb(smem_u32(&sWa[1][l_hr][l_swz]), w_a + row_off + k0 + 64);
      cp16_nb(smem_u32(&sWb[0][l_hr][l_swz]), w_b + row_off + k0);
      cp16_nb(smem_u32(&sWb[1][l_hr][l_swz]), w_b + row_off + k0 + 64);
      cp_commit();
      cp_wait<0>();
      __syncthreads();

#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const int xr = lane & 15;
        const int xc16 = k_blk * 16 + k_half * 8 + kt * 2 + (lane >> 4);
        uint32_t x_f[4];
        ldsm_x4(x_f, smem_u32(&smem.sA_n[xr][pt_swz_c(xr, xc16)]));
        const int wr = wn_h * 8 + (lane & 7);
        const int wc16 = kt * 2 + ((lane >> 3) & 1);
        uint32_t wa_f[2];
        uint32_t wb_f[2];
        ldsm_x2(wa_f, smem_u32(&sWa[k_half][wr][pt_swz_c(wr, wc16)]));
        ldsm_x2(wb_f, smem_u32(&sWb[k_half][wr][pt_swz_c(wr, wc16)]));
        mma_m16n8k16(acc_a, x_f, wa_f[0], wa_f[1]);
        mma_m16n8k16(acc_b, x_f, wb_f[0], wb_f[1]);
      }
      __syncthreads();
    }

    // Reduce k_half==1 into k_half==0 and compute exact FP32 silu(a)*b -> sH[16][32].
    const int col_h = wn_h * 8 + 2 * tid4;
    if (k_half == 1) {
      smem.sPart[0][r0][col_h + 0] = acc_a[0];
      smem.sPart[0][r0][col_h + 1] = acc_a[1];
      smem.sPart[0][r1][col_h + 0] = acc_a[2];
      smem.sPart[0][r1][col_h + 1] = acc_a[3];
      smem.sPart[1][r0][col_h + 0] = acc_b[0];
      smem.sPart[1][r0][col_h + 1] = acc_b[1];
      smem.sPart[1][r1][col_h + 0] = acc_b[2];
      smem.sPart[1][r1][col_h + 1] = acc_b[3];
    }
    __syncthreads();
    if (k_half == 0) {
      const float v0 = silu_exact_f32(acc_a[0] + smem.sPart[0][r0][col_h + 0]) *
                       (acc_b[0] + smem.sPart[1][r0][col_h + 0]);
      const float v1 = silu_exact_f32(acc_a[1] + smem.sPart[0][r0][col_h + 1]) *
                       (acc_b[1] + smem.sPart[1][r0][col_h + 1]);
      const float v2 = silu_exact_f32(acc_a[2] + smem.sPart[0][r1][col_h + 0]) *
                       (acc_b[2] + smem.sPart[1][r1][col_h + 0]);
      const float v3 = silu_exact_f32(acc_a[3] + smem.sPart[0][r1][col_h + 1]) *
                       (acc_b[3] + smem.sPart[1][r1][col_h + 1]);
      *reinterpret_cast<uint32_t*>(&smem.sH[r0][pt_swz_32(r0, wn_h) + 2 * tid4]) = pack_bf16x2(v0, v1);
      *reinterpret_cast<uint32_t*>(&smem.sH[r1][pt_swz_32(r1, wn_h) + 2 * tid4]) = pack_bf16x2(v2, v3);
    }
    __syncthreads();

    // Stage 2+3: Down projection W_out[768, h0..h0+32] streamed in 4 x 192-row chunks.
#pragma unroll
    for (int c_blk = 0; c_blk < 4; ++c_blk) {
      const int c_off = c_blk * 192;
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        const int idx = it * 256 + tid;
        const int wr = idx >> 2;     // 0..191
        const int c16 = idx & 3;     // 0..3
        cp16_nb(smem_u32(&sWo[wr][pt_swz_32(wr, c16)]),
                w_out + static_cast<uint64_t>(c_off + wr) * H + h0 + c16 * 8);
      }
      cp_commit();
      cp_wait<0>();
      __syncthreads();

#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int hr = lane & 15;
        const int hc16 = kt * 2 + (lane >> 4);
        uint32_t h_f[4];
        ldsm_x4(h_f, smem_u32(&smem.sH[hr][pt_swz_32(hr, hc16)]));
#pragma unroll
        for (int nt_loc = 0; nt_loc < 3; ++nt_loc) {
          const int wr = wid * 24 + nt_loc * 8 + (lane & 7);
          const int wc16 = kt * 2 + ((lane >> 3) & 1);
          uint32_t wo_f[2];
          ldsm_x2(wo_f, smem_u32(&sWo[wr][pt_swz_32(wr, wc16)]));
          mma_m16n8k16(acc_out[c_blk * 3 + nt_loc], h_f, wo_f[0], wo_f[1]);
        }
      }
      __syncthreads();
    }
  }

  // Epilogue: alias-safe gated residual (APPLY_RES=true) or raw delta store (APPLY_RES=false).
  const uint64_t tok0 = tok_base + static_cast<uint64_t>(r0);
  const uint64_t tok1 = tok_base + static_cast<uint64_t>(r1);
  (void)kVecs;
#pragma unroll
  for (int c_blk = 0; c_blk < 4; ++c_blk) {
#pragma unroll
    for (int nt_loc = 0; nt_loc < 3; ++nt_loc) {
      const int nt = c_blk * 3 + nt_loc;
      const uint32_t col = static_cast<uint32_t>(c_blk * 192 + wid * 24 + nt_loc * 8 + 2 * tid4);
      if (tok0 < num_tokens) {
        float y0 = acc_out[nt][0];
        float y1 = acc_out[nt][1];
        if constexpr (APPLY_RES) {
          if (og_logits) {
            const uint32_t ov = *reinterpret_cast<const uint32_t*>(og_logits + tok0 * kC + col);
            y0 *= sigmoid_f32(bf16_lo(ov) + (og_b ? og_b[col] : 0.0f));
            y1 *= sigmoid_f32(bf16_hi(ov) + (og_b ? og_b[col + 1u] : 0.0f));
          }
          const uint32_t rv = *reinterpret_cast<const uint32_t*>(a_in + tok0 * kC + col);
          y0 += bf16_lo(rv);
          y1 += bf16_hi(rv);
        }
        *reinterpret_cast<uint32_t*>(a_out + tok0 * kC + col) = pack_bf16x2(y0, y1);
      }
      if (tok1 < num_tokens) {
        float y2 = acc_out[nt][2];
        float y3 = acc_out[nt][3];
        if constexpr (APPLY_RES) {
          if (og_logits) {
            const uint32_t ov = *reinterpret_cast<const uint32_t*>(og_logits + tok1 * kC + col);
            y2 *= sigmoid_f32(bf16_lo(ov) + (og_b ? og_b[col] : 0.0f));
            y3 *= sigmoid_f32(bf16_hi(ov) + (og_b ? og_b[col + 1u] : 0.0f));
          }
          const uint32_t rv = *reinterpret_cast<const uint32_t*>(a_in + tok1 * kC + col);
          y2 += bf16_lo(rv);
          y3 += bf16_hi(rv);
        }
        *reinterpret_cast<uint32_t*>(a_out + tok1 * kC + col) = pack_bf16x2(y2, y3);
      }
    }
  }
#else
  (void)a_in; (void)g_logits; (void)g_b; (void)b_proj; (void)w_a; (void)w_b;
  (void)w_out; (void)og_logits; (void)og_b; (void)a_out; (void)num_tokens;
  (void)H; (void)eps; (void)kVecs; (void)kInvC;
#endif
}

inline unsigned grid_256(uint64_t elems) noexcept {
  const uint64_t b = (elems + 255ULL) / 256ULL;
  return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
}

inline unsigned grid_128(uint64_t elems) noexcept {
  const uint64_t b = (elems + 127ULL) / 128ULL;
  return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
}

inline bool aligned16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline bool try_launch_fused_trans(
    const PfTransParams& p,
    const bf* x_in,
    bf* x_out,
    float* ln_stats_out,
    cudaStream_t stream) noexcept {
  if (p.has_adaln) return false;
  if ((p.C != 64u && p.C != 128u && p.C != 256u) || p.H == 0u || (p.H & 31u) != 0u) return false;
  if (p.is_swiglu && (p.b_1 != nullptr || p.b_2 != nullptr)) return false;
  if (!x_in || !x_out || !p.w_ab || !p.w_out) return false;
  if (!aligned16(x_in) || !aligned16(x_out) || !aligned16(p.w_ab) || !aligned16(p.w_out)) {
    return false;
  }

  const auto* w_a = static_cast<const bf*>(p.w_ab);
  const auto* w_b = p.is_swiglu ? (w_a + static_cast<uint64_t>(p.H) * p.C) : nullptr;
  const auto* w_o = static_cast<const bf*>(p.w_out);

  if (p.C == 64u) {
    const unsigned grid = static_cast<unsigned>((p.num_tokens + 63ULL) / 64ULL);
    if (p.is_swiglu) {
      pt_swiglu_tc_fused_kernel<64, 64, 4, 1, true><<<grid, 128, 0, stream>>>(
          x_in, x_out, ln_stats_out, w_a, w_b, w_o, p.ln_s, p.ln_b, nullptr, nullptr,
          p.num_tokens, p.H, p.norm_kind, p.has_scale, p.has_offset, p.eps);
    } else {
      pt_swiglu_tc_fused_kernel<64, 64, 4, 1, false><<<grid, 128, 0, stream>>>(
          x_in, x_out, ln_stats_out, w_a, nullptr, w_o, p.ln_s, p.ln_b, p.b_1, p.b_2,
          p.num_tokens, p.H, p.norm_kind, p.has_scale, p.has_offset, p.eps);
    }
    return true;
  }
  if (p.C == 128u) {
    const unsigned grid = static_cast<unsigned>((p.num_tokens + 63ULL) / 64ULL);
    if (p.is_swiglu) {
      pt_swiglu_tc_fused_kernel<128, 64, 4, 1, true><<<grid, 128, 0, stream>>>(
          x_in, x_out, ln_stats_out, w_a, w_b, w_o, p.ln_s, p.ln_b, nullptr, nullptr,
          p.num_tokens, p.H, p.norm_kind, p.has_scale, p.has_offset, p.eps);
    } else {
      pt_swiglu_tc_fused_kernel<128, 64, 4, 1, false><<<grid, 128, 0, stream>>>(
          x_in, x_out, ln_stats_out, w_a, nullptr, w_o, p.ln_s, p.ln_b, p.b_1, p.b_2,
          p.num_tokens, p.H, p.norm_kind, p.has_scale, p.has_offset, p.eps);
    }
    return true;
  }
  if (p.C == 256u) {
    const unsigned grid = static_cast<unsigned>((p.num_tokens + 31ULL) / 32ULL);
    if (p.is_swiglu) {
      pt_swiglu_tc_fused_kernel<256, 32, 2, 2, true><<<grid, 128, 0, stream>>>(
          x_in, x_out, ln_stats_out, w_a, w_b, w_o, p.ln_s, p.ln_b, nullptr, nullptr,
          p.num_tokens, p.H, p.norm_kind, p.has_scale, p.has_offset, p.eps);
    } else {
      pt_swiglu_tc_fused_kernel<256, 32, 2, 2, false><<<grid, 128, 0, stream>>>(
          x_in, x_out, ln_stats_out, w_a, nullptr, w_o, p.ln_s, p.ln_b, p.b_1, p.b_2,
          p.num_tokens, p.H, p.norm_kind, p.has_scale, p.has_offset, p.eps);
    }
    return true;
  }
  return false;
}

}  // namespace

int32_t pf_norm_rows_launch(
    const void* x_in, void* x_out, float* ln_stats_out,
    uint64_t num_rows, uint32_t C,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    const float* gamma, const float* beta, float eps,
    cudaStream_t stream) noexcept {
  if (num_rows == 0ULL || C == 0u) return AFM_PF_OK;
  const auto* xi = static_cast<const bf*>(x_in);
  auto* xo = static_cast<bf*>(x_out);
  if (aligned16(xi) && aligned16(xo)) {
    switch (C) {
      case 64u:
        norm_rows_vec_kernel<64u><<<static_cast<unsigned>((num_rows + 15ULL) / 16ULL), 128, 0, stream>>>(
            xi, xo, ln_stats_out, num_rows, norm_kind, has_scale, has_offset, gamma, beta, eps);
        return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
      case 128u:
        norm_rows_vec_kernel<128u><<<static_cast<unsigned>((num_rows + 7ULL) / 8ULL), 128, 0, stream>>>(
            xi, xo, ln_stats_out, num_rows, norm_kind, has_scale, has_offset, gamma, beta, eps);
        return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
      case 192u:
        norm_rows_vec_kernel<192u><<<static_cast<unsigned>((num_rows + 3ULL) / 4ULL), 128, 0, stream>>>(
            xi, xo, ln_stats_out, num_rows, norm_kind, has_scale, has_offset, gamma, beta, eps);
        return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
      case 256u:
        norm_rows_vec_kernel<256u><<<static_cast<unsigned>((num_rows + 3ULL) / 4ULL), 128, 0, stream>>>(
            xi, xo, ln_stats_out, num_rows, norm_kind, has_scale, has_offset, gamma, beta, eps);
        return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
      case 320u:
        norm_rows_vec_kernel<320u><<<static_cast<unsigned>((num_rows + 3ULL) / 4ULL), 128, 0, stream>>>(
            xi, xo, ln_stats_out, num_rows, norm_kind, has_scale, has_offset, gamma, beta, eps);
        return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
      case 384u:
        norm_rows_vec_kernel<384u><<<static_cast<unsigned>((num_rows + 3ULL) / 4ULL), 128, 0, stream>>>(
            xi, xo, ln_stats_out, num_rows, norm_kind, has_scale, has_offset, gamma, beta, eps);
        return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
      case 448u:
        norm_rows_vec_kernel<448u><<<static_cast<unsigned>((num_rows + 3ULL) / 4ULL), 128, 0, stream>>>(
            xi, xo, ln_stats_out, num_rows, norm_kind, has_scale, has_offset, gamma, beta, eps);
        return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
      case 512u:
        norm_rows_vec_kernel<512u><<<static_cast<unsigned>((num_rows + 3ULL) / 4ULL), 128, 0, stream>>>(
            xi, xo, ln_stats_out, num_rows, norm_kind, has_scale, has_offset, gamma, beta, eps);
        return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
      case 768u:
        norm_rows_vec_kernel<768u><<<static_cast<unsigned>((num_rows + 3ULL) / 4ULL), 128, 0, stream>>>(
            xi, xo, ln_stats_out, num_rows, norm_kind, has_scale, has_offset, gamma, beta, eps);
        return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
      case 1024u:
        norm_rows_vec_kernel<1024u><<<static_cast<unsigned>((num_rows + 3ULL) / 4ULL), 128, 0, stream>>>(
            xi, xo, ln_stats_out, num_rows, norm_kind, has_scale, has_offset, gamma, beta, eps);
        return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
      default:
        break;
    }
  }
  if (C <= 64u) {
    norm_rows_fallback_kernel<64><<<static_cast<unsigned>(num_rows), 64, 0, stream>>>(
        xi, xo, ln_stats_out, num_rows, C, norm_kind, has_scale, has_offset, gamma, beta, eps);
  } else if (C <= 128u) {
    norm_rows_fallback_kernel<128><<<static_cast<unsigned>(num_rows), 128, 0, stream>>>(
        xi, xo, ln_stats_out, num_rows, C, norm_kind, has_scale, has_offset, gamma, beta, eps);
  } else {
    norm_rows_fallback_kernel<256><<<static_cast<unsigned>(num_rows), 256, 0, stream>>>(
        xi, xo, ln_stats_out, num_rows, C, norm_kind, has_scale, has_offset, gamma, beta, eps);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_adaln_launch(
    const void* a_in, const void* s_cond, void* a_out, void* s_hat_ws,
    const float* s_ln_scale, const void* g_w, const float* g_b, const void* b_w,
    uint64_t num_tokens, uint32_t C, float eps,
    void* tmp_g_ws, void* tmp_b_ws,
    cublasHandle_t h, cudaStream_t stream) noexcept {
  if (num_tokens == 0ULL || C == 0u) return AFM_PF_OK;
  // LN_no_affine(a) -> a_out
  int32_t rc = pf_norm_rows_launch(
      a_in, a_out, nullptr, num_tokens, C, AFM_PF_NORM_LN, 0u, 0u, nullptr, nullptr, eps, stream);
  if (rc != AFM_PF_OK) return rc;
  // LN_no_offset(s_cond) -> s_hat_ws
  rc = pf_norm_rows_launch(
      s_cond, s_hat_ws, nullptr, num_tokens, C, AFM_PF_NORM_LN, 1u, 0u, s_ln_scale, nullptr, eps, stream);
  if (rc != AFM_PF_OK) return rc;
  // tmp_g = s_hat @ g_w^T, tmp_b = s_hat @ b_w^T
  rc = pf_rm_gemm_nt_bf16(h, static_cast<int>(num_tokens), static_cast<int>(C), static_cast<int>(C),
                         s_hat_ws, static_cast<int>(C), g_w, static_cast<int>(C),
                         tmp_g_ws, static_cast<int>(C));
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nt_bf16(h, static_cast<int>(num_tokens), static_cast<int>(C), static_cast<int>(C),
                         s_hat_ws, static_cast<int>(C), b_w, static_cast<int>(C),
                         tmp_b_ws, static_cast<int>(C));
  if (rc != AFM_PF_OK) return rc;
  adaln_modulate_kernel<<<grid_256(num_tokens * C), 256, 0, stream>>>(
      static_cast<bf*>(a_out), static_cast<const bf*>(tmp_g_ws), g_b,
      static_cast<const bf*>(tmp_b_ws), num_tokens, C);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

static int32_t pf_gated_residual_impl(
    const void* res_in, const void* delta_in, const float* bias_f32,
    const void* og_logits, const float* og_bias_f32, void* out,
    uint64_t num_tokens, uint32_t C, uint64_t cond_L, uint64_t cond_row_off,
    cudaStream_t stream) noexcept {
  if (num_tokens == 0ULL || C == 0u) return AFM_PF_OK;
  const bool bcast = (cond_L > 0ULL) && (cond_L < num_tokens || cond_row_off > 0ULL);
  if ((C & 7u) == 0u && aligned16(res_in) && aligned16(delta_in) && aligned16(out) &&
      (!og_logits || aligned16(og_logits))) {
    const uint64_t total_vecs = num_tokens * (C >> 3);
    // Use 128 threads/CTA at small M (e.g. M=202, C=768 -> 152 CTAs vs 76) to saturate SMs.
    const bool use_small_blk = (total_vecs < 65536ULL);
    if (bcast) {
      if (use_small_blk) {
        gated_residual_vec_kernel<true, 128u><<<grid_128(total_vecs), 128, 0, stream>>>(
            static_cast<const bf*>(res_in), static_cast<const bf*>(delta_in), bias_f32,
            static_cast<const bf*>(og_logits), og_bias_f32, static_cast<bf*>(out),
            num_tokens, C, cond_L, cond_row_off);
      } else {
        gated_residual_vec_kernel<true, 256u><<<grid_256(total_vecs), 256, 0, stream>>>(
            static_cast<const bf*>(res_in), static_cast<const bf*>(delta_in), bias_f32,
            static_cast<const bf*>(og_logits), og_bias_f32, static_cast<bf*>(out),
            num_tokens, C, cond_L, cond_row_off);
      }
    } else if (use_small_blk) {
      gated_residual_vec_kernel<false, 128u><<<grid_128(total_vecs), 128, 0, stream>>>(
          static_cast<const bf*>(res_in), static_cast<const bf*>(delta_in), bias_f32,
          static_cast<const bf*>(og_logits), og_bias_f32, static_cast<bf*>(out),
          num_tokens, C, 0ULL, 0ULL);
    } else {
      gated_residual_vec_kernel<false, 256u><<<grid_256(total_vecs), 256, 0, stream>>>(
          static_cast<const bf*>(res_in), static_cast<const bf*>(delta_in), bias_f32,
          static_cast<const bf*>(og_logits), og_bias_f32, static_cast<bf*>(out),
          num_tokens, C, 0ULL, 0ULL);
    }
  } else if (bcast) {
    gated_residual_kernel<true><<<grid_256(num_tokens * C), 256, 0, stream>>>(
        static_cast<const bf*>(res_in), static_cast<const bf*>(delta_in), bias_f32,
        static_cast<const bf*>(og_logits), og_bias_f32, static_cast<bf*>(out),
        num_tokens, C, cond_L, cond_row_off);
  } else {
    gated_residual_kernel<false><<<grid_256(num_tokens * C), 256, 0, stream>>>(
        static_cast<const bf*>(res_in), static_cast<const bf*>(delta_in), bias_f32,
        static_cast<const bf*>(og_logits), og_bias_f32, static_cast<bf*>(out),
        num_tokens, C, 0ULL, 0ULL);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_gated_residual_launch(
    const void* res_in, const void* delta_in, const float* bias_f32,
    const void* og_logits, const float* og_bias_f32, void* out,
    uint64_t num_tokens, uint32_t C, cudaStream_t stream) noexcept {
  return pf_gated_residual_impl(
      res_in, delta_in, bias_f32, og_logits, og_bias_f32, out,
      num_tokens, C, 0ULL, 0ULL, stream);
}

int32_t pf_gated_residual_v2_launch(
    const void* res_in, const void* delta_in, const float* bias_f32,
    const void* og_logits, const float* og_bias_f32, void* out,
    uint64_t num_tokens, uint32_t C, uint64_t cond_L, cudaStream_t stream) noexcept {
  return pf_gated_residual_impl(
      res_in, delta_in, bias_f32, og_logits, og_bias_f32, out,
      num_tokens, C, cond_L, 0ULL, stream);
}

int32_t pf_write_slab_header_async(
    void* dst_slab, const void* hdr_host, uint64_t bytes, cudaStream_t stream) noexcept {
  if (!dst_slab || !hdr_host || bytes == 0ULL) return AFM_PF_ERR_INVALID_ARG;
  const cudaError_t e = cudaMemcpyAsync(
      dst_slab, hdr_host, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, stream);
  return (e == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

// Safe beta=1.0f residual fusion directly into W_out GEMM requires:
//   - no adaLN-Zero output gate (!p.has_adaln)
//   - in-place output buffer (x_out == x_in)
//   - zero additive biases on hidden/output (b_1 == nullptr && b_2 == nullptr) so any
//     zeroed masked rows stay strictly 0 through h_act @ w_out^T, preserving x_out[invalid].
inline bool pf_trans_can_fuse_beta1(
    const PfTransParams& p, const void* x_in, const void* x_out) noexcept {
  return (p.has_adaln == 0u) && (x_out == x_in) && (p.b_1 == nullptr) && (p.b_2 == nullptr);
}

inline uint64_t pf_trans_chunk_need_bytes(
    const PfTransParams& p, uint64_t T, bool fuse_beta1, bool inplace_swiglu) noexcept {
  const uint64_t xn_b = pf_align256(T * static_cast<uint64_t>(p.C) * 2ULL);
  const uint64_t ab_b = pf_align256(T * (p.is_swiglu ? 2ULL : 1ULL) * static_cast<uint64_t>(p.H) * 2ULL);
  const uint64_t h_b = (p.is_swiglu && !inplace_swiglu) ? pf_align256(T * static_cast<uint64_t>(p.H) * 2ULL) : 0ULL;
  const uint64_t n_xn = p.has_adaln ? 4ULL : (fuse_beta1 ? 1ULL : 2ULL);
  return n_xn * xn_b + ab_b + h_b;
}

inline uint64_t pf_trans_choose_chunk_tokens(
    const PfTransParams& p,
    uint64_t scratch_bytes,
    bool fuse_beta1,
    bool inplace_swiglu) noexcept {
  const uint64_t T_cap = std::min<uint64_t>(p.num_tokens, static_cast<uint64_t>(kTransChunkTokens));
  if (T_cap == 0ULL || scratch_bytes == 0ULL) return 0ULL;
  if (pf_trans_chunk_need_bytes(p, T_cap, fuse_beta1, inplace_swiglu) <= scratch_bytes) {
    return T_cap;
  }
  const uint64_t row_xn = static_cast<uint64_t>(p.C) * 2ULL;
  const uint64_t row_ab = (p.is_swiglu ? 2ULL : 1ULL) * static_cast<uint64_t>(p.H) * 2ULL;
  const uint64_t row_h = (p.is_swiglu && !inplace_swiglu) ? (static_cast<uint64_t>(p.H) * 2ULL) : 0ULL;
  const uint64_t n_xn = p.has_adaln ? 4ULL : (fuse_beta1 ? 1ULL : 2ULL);
  const uint64_t row_tot = n_xn * row_xn + row_ab + row_h;
  if (row_tot == 0ULL) return 0ULL;
  uint64_t T_max = std::min<uint64_t>(T_cap, scratch_bytes / row_tot);
  if (T_max >= 256ULL) T_max &= ~255ULL;
  while (T_max > 0ULL && pf_trans_chunk_need_bytes(p, T_max, fuse_beta1, inplace_swiglu) > scratch_bytes) {
    T_max = (T_max > 256ULL) ? ((T_max - 1ULL) & ~255ULL) : (T_max >> 1);
  }
  return T_max;
}

int32_t pf_trans_fwd_launch(
    const PfTransParams& p,
    const void* x_in,
    const void* s_cond,
    void* x_out,
    float* ln_stats_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.num_tokens == 0ULL || p.C == 0u || p.H == 0u) return AFM_PF_OK;

  const bool fuse_beta1 = pf_trans_can_fuse_beta1(p, x_in, x_out);
  const bool inplace_swiglu =
      (p.is_swiglu != 0u) && ((p.H & 7u) == 0u) && aligned16(scratch);
  const bool has_cublas_ws = (scratch != nullptr) && (cublas_ws != nullptr) &&
                             (cublas_ws_bytes >= AFM_PF_CUBLAS_WS_BYTES);
  const uint64_t T_max_preview = has_cublas_ws
      ? pf_trans_choose_chunk_tokens(p, scratch_bytes, fuse_beta1, inplace_swiglu)
      : 0ULL;
  // W8-B/W8.5: Route C_z >= 320 with T >= 16384 directly to the upgraded chunked cuBLAS path
  // (vectorized uint4 exact SwiGLU/ReLU, in-place SwiGLU, beta=1.0f residual fusion,
  // weights read ONCE per 16K..32K chunk) whenever scratch/cuBLAS workspace supports >= 16K.
  // Keep C_z in {64, 128, 256} (e.g. C=256, H=1024 ESMFold2) on pt_swiglu_tc_fused_kernel.
  const bool prefer_chunked_cublas_c256 =
      (p.C >= 320u) && (p.num_tokens >= 16384ULL) && has_cublas_ws &&
      (T_max_preview >= 16384ULL);

  if (!prefer_chunked_cublas_c256) {
    if (try_launch_fused_trans(p, static_cast<const bf*>(x_in), static_cast<bf*>(x_out),
                               ln_stats_out, stream)) {
      return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
    }
  }

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) {
    // Capture-safe fallback if C_z == 256 cuBLAS handle wasn't warmed prior to capture.
    if (p.C == 256u &&
        try_launch_fused_trans(p, static_cast<const bf*>(x_in), static_cast<bf*>(x_out),
                               ln_stats_out, stream)) {
      return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
    }
    return AFM_PF_ERR_CAPTURE_UNSAFE;
  }
  cublasHandle_t h = blas.get();

  const uint64_t T_max = T_max_preview;
  if (T_max == 0ULL) return AFM_PF_ERR_OOM;
  const uint64_t xn_b = pf_align256(T_max * static_cast<uint64_t>(p.C) * 2ULL);
  const uint64_t ab_b = pf_align256(T_max * (p.is_swiglu ? 2ULL : 1ULL) * static_cast<uint64_t>(p.H) * 2ULL);

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* x_n = reinterpret_cast<bf*>(ws);
  ws += xn_b;
  bf* y_out = nullptr;
  if (!fuse_beta1) {
    y_out = reinterpret_cast<bf*>(ws);
    ws += xn_b;
  }
  bf* s_hat = nullptr;
  bf* og_tmp = nullptr;
  if (p.has_adaln) {
    s_hat = reinterpret_cast<bf*>(ws);
    ws += xn_b;
    og_tmp = reinterpret_cast<bf*>(ws);
    ws += xn_b;
  }
  bf* ab = reinterpret_cast<bf*>(ws);
  ws += ab_b;
  bf* h_act = (!p.is_swiglu || inplace_swiglu) ? ab : reinterpret_cast<bf*>(ws);
  const int ld_h = static_cast<int>(inplace_swiglu ? (2u * p.H) : p.H);
  const bool vec_h_ok = ((p.H & 7u) == 0u) && aligned16(ab) && aligned16(h_act);

  for (uint64_t t0 = 0; t0 < p.num_tokens; t0 += T_max) {
    const uint64_t T = std::min<uint64_t>(T_max, p.num_tokens - t0);
    const bf* xc = static_cast<const bf*>(x_in) + t0 * p.C;
    bf* yc = static_cast<bf*>(x_out) + t0 * p.C;
    float* stc = ln_stats_out ? (ln_stats_out + t0 * 2ULL) : nullptr;
    const bf* sc = s_cond ? (static_cast<const bf*>(s_cond) + t0 * p.C) : nullptr;

    int32_t rc = AFM_PF_OK;
    if (p.has_adaln) {
      rc = pf_adaln_launch(
          xc, sc, x_n, s_hat, p.adaln_s_ln_s, p.adaln_g_w, p.adaln_g_b, p.adaln_b_w,
          T, p.C, p.eps, y_out, og_tmp, h, stream);
      if (rc != AFM_PF_OK) return rc;
      // Precompute adaLN-Zero output gate logits from s_cond into og_tmp.
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(T), static_cast<int>(p.C), static_cast<int>(p.C),
          sc, static_cast<int>(p.C), p.og_w, static_cast<int>(p.C),
          og_tmp, static_cast<int>(p.C));
    } else {
      rc = pf_norm_rows_launch(
          xc, x_n, stc, T, p.C, p.norm_kind, p.has_scale, p.has_offset,
          p.ln_s, p.ln_b, p.eps, stream);
    }
    if (rc != AFM_PF_OK) return rc;

    const int n_proj = static_cast<int>(p.is_swiglu ? (2u * p.H) : p.H);
    rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(T), n_proj, static_cast<int>(p.C),
        x_n, static_cast<int>(p.C), p.w_ab, static_cast<int>(p.C),
        ab, n_proj);
    if (rc != AFM_PF_OK) return rc;

    if (p.is_swiglu) {
      const uint32_t h8_shift = ps_pow2_shift(p.H >> 3);
      if (inplace_swiglu) {
        swiglu_act_inplace_exact_vec_kernel<<<grid_256(T * (p.H >> 3)), 256, 0, stream>>>(
            ab, T, p.H, h8_shift);
      } else if (vec_h_ok) {
        swiglu_act_vec_kernel<<<grid_256(T * (p.H >> 3)), 256, 0, stream>>>(
            ab, h_act, T, p.H, h8_shift);
      } else {
        swiglu_act_kernel<<<grid_256(T * p.H), 256, 0, stream>>>(ab, h_act, T, p.H);
      }
    } else {
      if (vec_h_ok) {
        relu_bias_vec_kernel<<<grid_256(T * (p.H >> 3)), 256, 0, stream>>>(
            ab, p.b_1, T, p.H);
      } else {
        relu_bias_kernel<<<grid_256(T * p.H), 256, 0, stream>>>(ab, p.b_1, T, p.H);
      }
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    if (fuse_beta1) {
      // Exact fused residual: x_out = 1.0f * (h_act @ w_out^T) + 1.0f * x_out (FP32 accum!).
      // Eliminates pf_gated_residual_launch and the y_out scratch buffer completely.
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(T), static_cast<int>(p.C), static_cast<int>(p.H),
          h_act, ld_h, p.w_out, static_cast<int>(p.H),
          yc, static_cast<int>(p.C), 1.0f, 1.0f);
      if (rc != AFM_PF_OK) return rc;
    } else {
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(T), static_cast<int>(p.C), static_cast<int>(p.H),
          h_act, ld_h, p.w_out, static_cast<int>(p.H),
          y_out, static_cast<int>(p.C));
      if (rc != AFM_PF_OK) return rc;

      rc = pf_gated_residual_launch(
          xc, y_out, p.is_swiglu ? nullptr : p.b_2,
          p.has_adaln ? og_tmp : nullptr, p.has_adaln ? p.og_b : nullptr,
          yc, T, p.C, stream);
      if (rc != AFM_PF_OK) return rc;
    }
  }
  return AFM_PF_OK;
}

int32_t pf_trans_bwd_launch(
    const PfTransParams& p,
    const void* x_in,
    const float* ln_stats_in,
    const void* dx_out,
    void* dx_in,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.num_tokens == 0ULL || p.C == 0u || p.H == 0u) return AFM_PF_OK;
  if (!ln_stats_in) return AFM_PF_ERR_INVALID_ARG;
  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t T_max = std::min<uint64_t>(p.num_tokens, kTransChunkTokens);
  const uint64_t xn_b = pf_align256(T_max * p.C * 2ULL);
  const uint64_t ab_b = pf_align256(T_max * (p.is_swiglu ? 2ULL : 1ULL) * p.H * 2ULL);
  const uint64_t h_b = pf_align256(T_max * p.H * 2ULL);
  const uint64_t need = 2ULL * xn_b + 2ULL * ab_b + h_b;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* x_n = reinterpret_cast<bf*>(ws);
  ws += xn_b;
  bf* dx_n = reinterpret_cast<bf*>(ws);
  ws += xn_b;
  bf* ab = reinterpret_cast<bf*>(ws);
  ws += ab_b;
  bf* dab = reinterpret_cast<bf*>(ws);
  ws += ab_b;
  bf* dy = reinterpret_cast<bf*>(ws);

  for (uint64_t t0 = 0; t0 < p.num_tokens; t0 += T_max) {
    const uint64_t T = std::min<uint64_t>(T_max, p.num_tokens - t0);
    const bf* xc = static_cast<const bf*>(x_in) + t0 * p.C;
    const float* stc = ln_stats_in + t0 * 2ULL;
    const bf* doc = static_cast<const bf*>(dx_out) + t0 * p.C;
    bf* dic = static_cast<bf*>(dx_in) + t0 * p.C;

    // Recompute normalized input and gate/value projections (zero hidden-activation tape!).
    int32_t rc = pf_norm_rows_launch(
        xc, x_n, nullptr, T, p.C, p.norm_kind, p.has_scale, p.has_offset,
        p.ln_s, p.ln_b, p.eps, stream);
    if (rc != AFM_PF_OK) return rc;
    const int n_proj = static_cast<int>(p.is_swiglu ? (2u * p.H) : p.H);
    rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(T), n_proj, static_cast<int>(p.C),
        x_n, static_cast<int>(p.C), p.w_ab, static_cast<int>(p.C),
        ab, n_proj);
    if (rc != AFM_PF_OK) return rc;

    // Backprop through W_out: dy[T, H] = dx_out[T, C] @ W_out[C, H].
    rc = pf_rm_gemm_nn_bf16(
        h, static_cast<int>(T), static_cast<int>(p.H), static_cast<int>(p.C),
        doc, static_cast<int>(p.C), p.w_out, static_cast<int>(p.H),
        dy, static_cast<int>(p.H));
    if (rc != AFM_PF_OK) return rc;

    const bool vec_h_bwd = ((p.H & 7u) == 0u) && aligned16(ab) && aligned16(dy) && aligned16(dab);
    if (p.is_swiglu) {
      if (vec_h_bwd) {
        const uint32_t h8_shift = ps_pow2_shift(p.H >> 3);
        swiglu_bwd_vec_kernel<<<grid_256(T * (p.H >> 3)), 256, 0, stream>>>(
            ab, dy, dab, T, p.H, h8_shift);
      } else {
        swiglu_bwd_kernel<<<grid_256(T * p.H), 256, 0, stream>>>(ab, dy, dab, T, p.H);
      }
    } else {
      if (vec_h_bwd) {
        relu_bwd_vec_kernel<<<grid_256(T * (p.H >> 3)), 256, 0, stream>>>(ab, p.b_1, dy, dab, T, p.H);
      } else {
        relu_bwd_kernel<<<grid_256(T * p.H), 256, 0, stream>>>(ab, p.b_1, dy, dab, T, p.H);
      }
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    // dx_n[T, C] = dab[T, n_proj] @ W_ab[n_proj, C].
    rc = pf_rm_gemm_nn_bf16(
        h, static_cast<int>(T), static_cast<int>(p.C), n_proj,
        dab, n_proj, p.w_ab, static_cast<int>(p.C),
        dx_n, static_cast<int>(p.C));
    if (rc != AFM_PF_OK) return rc;

    bool norm_bwd_done = false;
    if (aligned16(xc) && aligned16(dx_n) && aligned16(doc) && aligned16(dic)) {
#define LAUNCH_NORM_BWD_VEC(CV, RPC)                                                              \
  do {                                                                                            \
    norm_bwd_res_vec_kernel<CV><<<static_cast<unsigned>((T + (RPC) - 1ULL) / (RPC)), 128u, 0,     \
                                  stream>>>(xc, stc, dx_n, doc, dic, T, p.norm_kind, p.has_scale, \
                                            p.ln_s);                                              \
    norm_bwd_done = true;                                                                         \
  } while (0)
      switch (p.C) {
        case 64u:   LAUNCH_NORM_BWD_VEC(64u, 16ULL); break;
        case 128u:  LAUNCH_NORM_BWD_VEC(128u, 8ULL); break;
        case 192u:  LAUNCH_NORM_BWD_VEC(192u, 4ULL); break;
        case 256u:  LAUNCH_NORM_BWD_VEC(256u, 4ULL); break;
        case 320u:  LAUNCH_NORM_BWD_VEC(320u, 4ULL); break;
        case 384u:  LAUNCH_NORM_BWD_VEC(384u, 4ULL); break;
        case 448u:  LAUNCH_NORM_BWD_VEC(448u, 4ULL); break;
        case 512u:  LAUNCH_NORM_BWD_VEC(512u, 4ULL); break;
        case 768u:  LAUNCH_NORM_BWD_VEC(768u, 4ULL); break;
        case 1024u: LAUNCH_NORM_BWD_VEC(1024u, 4ULL); break;
        default: break;
      }
#undef LAUNCH_NORM_BWD_VEC
    }
    if (!norm_bwd_done) {
      norm_bwd_res_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
          xc, stc, dx_n, doc, dic, T, p.C, p.norm_kind, p.has_scale, p.ln_s);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
}

int32_t pf_diff_adaln_cond_window_launch(
    const PfDiffCondWindowParams& p,
    const void* s_cond_win,
    const float* s_ln_scale,
    const float* s_ln_scale_2,
    const void* w_gb_stacked,
    const void* w_og_stacked,
    void* s_hat_ws,
    void* out_gb,
    void* out_og,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.W_win == 0u || p.W_win > 16u) return AFM_PF_ERR_INVALID_ARG;
  if (p.mode != AFM_DIFF_COND_3PROJ && p.mode != AFM_DIFF_COND_6PROJ) return AFM_PF_ERR_INVALID_ARG;
  if (p.B == 0u || p.L == 0u || p.C_s == 0u) return AFM_PF_OK;
  if (!s_cond_win || !w_gb_stacked || !w_og_stacked || !s_hat_ws || !out_gb || !out_og) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(p.eps > 0.0f) || !std::isfinite(p.eps)) return AFM_PF_ERR_INVALID_ARG;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t M = static_cast<uint64_t>(p.W_win) * p.B * p.L;
  const int C = static_cast<int>(p.C_s);
  const int Mi = static_cast<int>(M);
  const bool two_sites = (p.mode == AFM_DIFF_COND_6PROJ);
  const bool split_site_norm = two_sites && (s_ln_scale_2 != nullptr) && (s_ln_scale_2 != s_ln_scale);

  // Site 1 (or shared): LN_no_offset(s_cond_win) -> s_hat_ws.
  int32_t rc = pf_norm_rows_launch(
      s_cond_win, s_hat_ws, nullptr, M, p.C_s,
      AFM_PF_NORM_LN, 1u, 0u, s_ln_scale, nullptr, p.eps, stream);
  if (rc != AFM_PF_OK) return rc;

  if (!split_site_norm) {
    const int n_gb = two_sites ? (4 * C) : (2 * C);
    rc = pf_diff_gemm_nt_bf16_lt(
        h, dev, stream, cublas_ws, cublas_ws_bytes,
        Mi, n_gb, C, s_hat_ws, C, w_gb_stacked, C, out_gb, n_gb);
    if (rc != AFM_PF_OK) return rc;
  } else {
    const int n_gb = 4 * C;
    rc = pf_diff_gemm_nt_bf16_lt(
        h, dev, stream, cublas_ws, cublas_ws_bytes,
        Mi, 2 * C, C, s_hat_ws, C, w_gb_stacked, C, out_gb, n_gb);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_norm_rows_launch(
        s_cond_win, s_hat_ws, nullptr, M, p.C_s,
        AFM_PF_NORM_LN, 1u, 0u, s_ln_scale_2, nullptr, p.eps, stream);
    if (rc != AFM_PF_OK) return rc;
    const auto* w_gb2 = static_cast<const bf*>(w_gb_stacked) + static_cast<uint64_t>(2 * C) * p.C_s;
    auto* out_gb2 = static_cast<bf*>(out_gb) + 2 * C;
    rc = pf_diff_gemm_nt_bf16_lt(
        h, dev, stream, cublas_ws, cublas_ws_bytes,
        Mi, 2 * C, C, s_hat_ws, C, w_gb2, C, out_gb2, n_gb);
    if (rc != AFM_PF_OK) return rc;
  }

  // AF3 Alg. 26: og_logits MUST be projected from RAW s_cond_win (NEVER LN(s_cond)!).
  const int n_og = two_sites ? (2 * C) : C;
  return pf_diff_gemm_nt_bf16_lt(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, n_og, C, s_cond_win, C, w_og_stacked, C, out_og, n_og);
}

int32_t pf_diff_adaln_swiglu_fused_launch(
    const PfDiffAdalnSwigluParams& p,
    const void* a_in,
    const void* g_logits,
    const float* g_b,
    const void* b_proj,
    const void* w_ab,
    const void* w_out,
    const void* og_logits,
    const float* og_b,
    void* a_out,
    void* delta_ws,
    cudaStream_t stream) noexcept {
  if (p.num_tokens == 0ULL) return AFM_PF_OK;
  if (p.C != 768u || p.H == 0u || (p.H & 31u) != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (!a_in || !g_logits || !b_proj || !w_ab || !w_out || !a_out) return AFM_PF_ERR_INVALID_ARG;
  if (!(p.eps > 0.0f) || !std::isfinite(p.eps)) return AFM_PF_ERR_INVALID_ARG;
  if (!aligned16(a_in) || !aligned16(g_logits) || !aligned16(b_proj) ||
      !aligned16(w_ab) || !aligned16(w_out) || !aligned16(a_out) ||
      (og_logits && !aligned16(og_logits)) || (delta_ws && !aligned16(delta_ws))) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  const auto* w_a = static_cast<const bf*>(w_ab);
  const auto* w_b = w_a + static_cast<uint64_t>(p.H) * p.C;
  const auto* w_o = static_cast<const bf*>(w_out);
  const bf* eff_og = p.has_og_gate ? static_cast<const bf*>(og_logits) : nullptr;
  const float* eff_og_b = p.has_og_gate ? og_b : nullptr;

  bool fuse_res = true;
  if (p.fuse_res_mode == 1u) {
    fuse_res = true;
  } else if (p.fuse_res_mode == 2u) {
    fuse_res = false;
  } else {
    fuse_res = pf_should_fuse_diff_epilogue_res(p.arch_id, p.seq_len);
  }

  const unsigned grid = static_cast<unsigned>((p.num_tokens + 15ULL) / 16ULL);
  if (fuse_res) {
    diff_adaln_swiglu_full_c768_kernel<true><<<grid, 256u, 0, stream>>>(
        static_cast<const bf*>(a_in),
        static_cast<const bf*>(g_logits), g_b,
        static_cast<const bf*>(b_proj),
        w_a, w_b, w_o, eff_og, eff_og_b,
        static_cast<bf*>(a_out),
        p.num_tokens, p.H, p.eps);
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  // Unfused epilogue mode (e.g. L < 800 on sm_90a under the length-gated policy).
  bf* delta_dst = delta_ws ? static_cast<bf*>(delta_ws) : static_cast<bf*>(a_out);
  if (!delta_ws && a_out == a_in) return AFM_PF_ERR_INVALID_ARG;
  diff_adaln_swiglu_full_c768_kernel<false><<<grid, 256u, 0, stream>>>(
      static_cast<const bf*>(a_in),
      static_cast<const bf*>(g_logits), g_b,
      static_cast<const bf*>(b_proj),
      w_a, w_b, w_o, nullptr, nullptr,
      delta_dst,
      p.num_tokens, p.H, p.eps);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  return pf_gated_residual_launch(
      a_in, delta_dst, nullptr, eff_og, eff_og_b, a_out, p.num_tokens, p.C, stream);
}

// Host-stub-safe read-only cache load helper.
template <typename T>
__device__ __forceinline__ T ps_ldg(const T* p) {
#if defined(__CUDA_ARCH__)
  return __ldg(p);
#else
  return *p;
#endif
}

// Fused LN_no_affine(a_in) + AdaLN modulation supporting strided/interleaved [g, b] rows
// and optional broadcast conditioning (ctok = (tok + cond_row_off) % cond_L).
// Kept for arbitrary C % 8 == 0; upgraded to 1-pass (sum, sum_sq) reduction + alias safety.
template <bool BROADCAST_COND = false, bool USE_RMS = false>
__global__ void __launch_bounds__(128) adaln_norm_modulate_vec_kernel(
    const bf* a_in,
    const bf* __restrict__ g_logits,
    const float* __restrict__ g_b,
    const bf* __restrict__ b_proj,
    uint64_t gb_stride,
    bf* a_out,
    uint64_t num_tokens,
    uint32_t C,
    float eps,
    uint64_t cond_L = 0ULL,
    uint64_t cond_row_off = 0ULL) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t tok = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (tok >= num_tokens) return;
  const uint64_t ctok = BROADCAST_COND ? ((tok + cond_row_off) % cond_L) : tok;
  const uint32_t c8 = C >> 3;
  const auto* a4 = reinterpret_cast<const uint4*>(a_in + tok * C);
  const auto* g4 = reinterpret_cast<const uint4*>(g_logits + ctok * gb_stride);
  const auto* b4 = reinterpret_cast<const uint4*>(b_proj + ctok * gb_stride);
  auto* o4 = reinterpret_cast<uint4*>(a_out + tok * C);
  const float inv_c = 1.0f / static_cast<float>(C);

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (uint32_t i = lane; i < c8; i += 32u) {
    const uint4 v = a4[i];
    const float f0 = bf16_lo(v.x), f1 = bf16_hi(v.x), f2 = bf16_lo(v.y), f3 = bf16_hi(v.y);
    const float f4 = bf16_lo(v.z), f5 = bf16_hi(v.z), f6 = bf16_lo(v.w), f7 = bf16_hi(v.w);
    if constexpr (!USE_RMS) sum += (f0 + f1) + (f2 + f3) + (f4 + f5) + (f6 + f7);
    sum_sq = fmaf(f0, f0, sum_sq); sum_sq = fmaf(f1, f1, sum_sq);
    sum_sq = fmaf(f2, f2, sum_sq); sum_sq = fmaf(f3, f3, sum_sq);
    sum_sq = fmaf(f4, f4, sum_sq); sum_sq = fmaf(f5, f5, sum_sq);
    sum_sq = fmaf(f6, f6, sum_sq); sum_sq = fmaf(f7, f7, sum_sq);
  }
  const float mean = USE_RMS ? 0.0f : (warp_sum(sum) * inv_c);
  const float var = USE_RMS ? (warp_sum(sum_sq) * inv_c)
                            : fmaxf(warp_sum(sum_sq) * inv_c - mean * mean, 0.0f);
  const float rstd = rsqrtf(var + eps);

  for (uint32_t i = lane; i < c8; i += 32u) {
    const uint4 av = a4[i];
    const uint4 gv = ps_ldg(g4 + i);
    const uint4 bv = ps_ldg(b4 + i);
    const uint32_t c0 = i * 8u;
    const float af[8] = {bf16_lo(av.x), bf16_hi(av.x), bf16_lo(av.y), bf16_hi(av.y),
                         bf16_lo(av.z), bf16_hi(av.z), bf16_lo(av.w), bf16_hi(av.w)};
    const float gf[8] = {bf16_lo(gv.x), bf16_hi(gv.x), bf16_lo(gv.y), bf16_hi(gv.y),
                         bf16_lo(gv.z), bf16_hi(gv.z), bf16_lo(gv.w), bf16_hi(gv.w)};
    const float bf_v[8] = {bf16_lo(bv.x), bf16_hi(bv.x), bf16_lo(bv.y), bf16_hi(bv.y),
                           bf16_lo(bv.z), bf16_hi(bv.z), bf16_lo(bv.w), bf16_hi(bv.w)};
    float m[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float an = (af[k] - mean) * rstd;
      const float gate = sigmoid_f32(gf[k] + (g_b ? ps_ldg(g_b + c0 + k) : 0.0f));
      m[k] = fmaf(gate, an, bf_v[k]);
    }
    uint4 out_u;
    out_u.x = pack_bf16x2(m[0], m[1]);
    out_u.y = pack_bf16x2(m[2], m[3]);
    out_u.z = pack_bf16x2(m[4], m[5]);
    out_u.w = pack_bf16x2(m[6], m[7]);
    o4[i] = out_u;
  }
}

// Single-read uint4 subwarp/warp-per-row fused LN_no_affine/RMSNorm(a_in) + AdaLN modulation.
// Holds raw uint4 BF16 row directly in registers (only 12 regs/lane for C=768!),
// ZERO __syncthreads(), 1 single global read of a_in, 1 single warp reduction for (sum, sum_sq).
// Alias-safe for a_out == a_in.
template <uint32_t C_VAL, bool BROADCAST_COND = false, bool USE_RMS = false, uint32_t kThreads = 128u>
__global__ void __launch_bounds__(kThreads) adaln_norm_modulate_single_read_kernel(
    const bf* a_in,
    const bf* __restrict__ g_logits,
    const float* __restrict__ g_b,
    const bf* __restrict__ b_proj,
    uint64_t gb_stride,
    bf* a_out,
    uint64_t num_tokens,
    float eps,
    uint64_t cond_L = 0ULL,
    uint64_t cond_row_off = 0ULL) {
  constexpr uint32_t kVecs = C_VAL / 8u;
  constexpr uint32_t kLanes = (kVecs < 32u) ? kVecs : 32u;
  constexpr uint32_t kRowsPerCta = kThreads / kLanes;
  constexpr uint32_t kIters = (kVecs + kLanes - 1u) / kLanes;
  constexpr float kInvC = 1.0f / static_cast<float>(C_VAL);

  const uint32_t row_in_cta = threadIdx.x / kLanes;
  const uint32_t lane_c = threadIdx.x & (kLanes - 1u);
  const uint64_t tok = static_cast<uint64_t>(blockIdx.x) * kRowsPerCta + row_in_cta;
  const bool valid = (tok < num_tokens);

  const uint4* a4 = valid ? reinterpret_cast<const uint4*>(a_in + tok * C_VAL) : nullptr;
  uint4 av[kIters];
  float sum = 0.0f;
  float sum_sq = 0.0f;
#pragma unroll
  for (uint32_t it = 0u; it < kIters; ++it) {
    const uint32_t vi = lane_c + it * kLanes;
    if (valid && vi < kVecs) {
      const uint4 v = a4[vi];
      av[it] = v;
      const float f0 = bf16_lo(v.x), f1 = bf16_hi(v.x), f2 = bf16_lo(v.y), f3 = bf16_hi(v.y);
      const float f4 = bf16_lo(v.z), f5 = bf16_hi(v.z), f6 = bf16_lo(v.w), f7 = bf16_hi(v.w);
      if constexpr (!USE_RMS) sum += (f0 + f1) + (f2 + f3) + (f4 + f5) + (f6 + f7);
      sum_sq = fmaf(f0, f0, sum_sq); sum_sq = fmaf(f1, f1, sum_sq);
      sum_sq = fmaf(f2, f2, sum_sq); sum_sq = fmaf(f3, f3, sum_sq);
      sum_sq = fmaf(f4, f4, sum_sq); sum_sq = fmaf(f5, f5, sum_sq);
      sum_sq = fmaf(f6, f6, sum_sq); sum_sq = fmaf(f7, f7, sum_sq);
    } else {
      av[it] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
#pragma unroll
  for (int o = static_cast<int>(kLanes >> 1); o > 0; o >>= 1) {
    if constexpr (!USE_RMS) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
  }
  if (!valid) return;

  const float mean = USE_RMS ? 0.0f : (sum * kInvC);
  const float var = USE_RMS ? (sum_sq * kInvC) : fmaxf(sum_sq * kInvC - mean * mean, 0.0f);
  const float rstd = rsqrtf(var + eps);
  const uint64_t ctok = BROADCAST_COND ? ((tok + cond_row_off) % cond_L) : tok;
  const uint4* g4 = reinterpret_cast<const uint4*>(g_logits + ctok * gb_stride);
  const uint4* b4 = reinterpret_cast<const uint4*>(b_proj + ctok * gb_stride);
  uint4* o4 = reinterpret_cast<uint4*>(a_out + tok * C_VAL);

#pragma unroll
  for (uint32_t it = 0u; it < kIters; ++it) {
    const uint32_t vi = lane_c + it * kLanes;
    if (vi < kVecs) {
      const uint4 a_v = av[it];
      const uint4 gv = ps_ldg(g4 + vi);
      const uint4 bv = ps_ldg(b4 + vi);
      const uint32_t c0 = vi * 8u;
      const float af[8] = {bf16_lo(a_v.x), bf16_hi(a_v.x), bf16_lo(a_v.y), bf16_hi(a_v.y),
                           bf16_lo(a_v.z), bf16_hi(a_v.z), bf16_lo(a_v.w), bf16_hi(a_v.w)};
      const float gf[8] = {bf16_lo(gv.x), bf16_hi(gv.x), bf16_lo(gv.y), bf16_hi(gv.y),
                           bf16_lo(gv.z), bf16_hi(gv.z), bf16_lo(gv.w), bf16_hi(gv.w)};
      const float bf_v[8] = {bf16_lo(bv.x), bf16_hi(bv.x), bf16_lo(bv.y), bf16_hi(bv.y),
                             bf16_lo(bv.z), bf16_hi(bv.z), bf16_lo(bv.w), bf16_hi(bv.w)};
      float m[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float an = (af[k] - mean) * rstd;
        const float gate = sigmoid_f32(gf[k] + (g_b ? ps_ldg(g_b + c0 + k) : 0.0f));
        m[k] = fmaf(gate, an, bf_v[k]);
      }
      uint4 out_u;
      out_u.x = pack_bf16x2(m[0], m[1]);
      out_u.y = pack_bf16x2(m[2], m[3]);
      out_u.z = pack_bf16x2(m[4], m[5]);
      out_u.w = pack_bf16x2(m[6], m[7]);
      o4[vi] = out_u;
    }
  }
}

// Vectorized uint4 in-place Boltz-2 / BoltzGen double-gated activation:
//   ugv[t, 0..3*H-1] = [u (0..H-1); g (H..2*H-1); v (2*H..3*H-1)]
//   writes ugv[t, 0..H-1] = (silu(g) * u) * v in FP32 -> BF16 (follow with GEMM lda=3*H!).
__global__ void __launch_bounds__(256) double_gate_act_inplace_vec_kernel(
    bf* ugv, uint64_t tokens, uint32_t H) {
  const uint32_t h8 = H >> 3;
  const uint64_t row_u4 = static_cast<uint64_t>(3u * h8);
  const uint64_t total = tokens * h8;
  uint4* p4 = reinterpret_cast<uint4*>(ugv);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / h8;
    const uint32_t hc = static_cast<uint32_t>(idx - t * h8);
    uint4* u_ptr = p4 + t * row_u4 + hc;
    const uint4 uv = *u_ptr;
    const uint4 gv = *(u_ptr + h8);
    const uint4 vv = *(u_ptr + 2u * h8);
    const float uf[8] = {bf16_lo(uv.x), bf16_hi(uv.x), bf16_lo(uv.y), bf16_hi(uv.y),
                         bf16_lo(uv.z), bf16_hi(uv.z), bf16_lo(uv.w), bf16_hi(uv.w)};
    const float gf[8] = {bf16_lo(gv.x), bf16_hi(gv.x), bf16_lo(gv.y), bf16_hi(gv.y),
                         bf16_lo(gv.z), bf16_hi(gv.z), bf16_lo(gv.w), bf16_hi(gv.w)};
    const float vf[8] = {bf16_lo(vv.x), bf16_hi(vv.x), bf16_lo(vv.y), bf16_hi(vv.y),
                         bf16_lo(vv.z), bf16_hi(vv.z), bf16_lo(vv.w), bf16_hi(vv.w)};
    uint4 out_u;
    out_u.x = pack_bf16x2((silu_f32(gf[0]) * uf[0]) * vf[0], (silu_f32(gf[1]) * uf[1]) * vf[1]);
    out_u.y = pack_bf16x2((silu_f32(gf[2]) * uf[2]) * vf[2], (silu_f32(gf[3]) * uf[3]) * vf[3]);
    out_u.z = pack_bf16x2((silu_f32(gf[4]) * uf[4]) * vf[4], (silu_f32(gf[5]) * uf[5]) * vf[5]);
    out_u.w = pack_bf16x2((silu_f32(gf[6]) * uf[6]) * vf[6], (silu_f32(gf[7]) * uf[7]) * vf[7]);
    *u_ptr = out_u;
  }
}

// Non-aliasing compact double-gated activation: ugv[T, 3*H] -> y_out[T, H] BF16.
__global__ void __launch_bounds__(256) double_gate_act_compact_vec_kernel(
    const bf* __restrict__ ugv, bf* __restrict__ y_out, uint64_t tokens, uint32_t H) {
  const uint32_t h8 = H >> 3;
  const uint64_t row_u4 = static_cast<uint64_t>(3u * h8);
  const uint64_t total = tokens * h8;
  const uint4* s4 = reinterpret_cast<const uint4*>(ugv);
  uint4* d4 = reinterpret_cast<uint4*>(y_out);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / h8;
    const uint32_t hc = static_cast<uint32_t>(idx - t * h8);
    const uint4* u_ptr = s4 + t * row_u4 + hc;
    const uint4 uv = *u_ptr;
    const uint4 gv = *(u_ptr + h8);
    const uint4 vv = *(u_ptr + 2u * h8);
    const float uf[8] = {bf16_lo(uv.x), bf16_hi(uv.x), bf16_lo(uv.y), bf16_hi(uv.y),
                         bf16_lo(uv.z), bf16_hi(uv.z), bf16_lo(uv.w), bf16_hi(uv.w)};
    const float gf[8] = {bf16_lo(gv.x), bf16_hi(gv.x), bf16_lo(gv.y), bf16_hi(gv.y),
                         bf16_lo(gv.z), bf16_hi(gv.z), bf16_lo(gv.w), bf16_hi(gv.w)};
    const float vf[8] = {bf16_lo(vv.x), bf16_hi(vv.x), bf16_lo(vv.y), bf16_hi(vv.y),
                         bf16_lo(vv.z), bf16_hi(vv.z), bf16_lo(vv.w), bf16_hi(vv.w)};
    uint4 out_u;
    out_u.x = pack_bf16x2((silu_f32(gf[0]) * uf[0]) * vf[0], (silu_f32(gf[1]) * uf[1]) * vf[1]);
    out_u.y = pack_bf16x2((silu_f32(gf[2]) * uf[2]) * vf[2], (silu_f32(gf[3]) * uf[3]) * vf[3]);
    out_u.z = pack_bf16x2((silu_f32(gf[4]) * uf[4]) * vf[4], (silu_f32(gf[5]) * uf[5]) * vf[5]);
    out_u.w = pack_bf16x2((silu_f32(gf[6]) * uf[6]) * vf[6], (silu_f32(gf[7]) * uf[7]) * vf[7]);
    d4[idx] = out_u;
  }
}

__global__ void __launch_bounds__(256) add_q_bias_only_kernel(
    bf* qkvg, const float* __restrict__ q_b, uint64_t num_tokens, uint32_t HD) {
  const uint64_t total = num_tokens * HD;
  const uint64_t stride = 4ULL * HD;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t tok = idx / HD;
    const uint32_t d = static_cast<uint32_t>(idx - tok * HD);
    bf* qp = qkvg + tok * stride + d;
    *qp = __float2bfloat16_rn(__bfloat162float(*qp) + q_b[d]);
  }
}

// Vectorized uint4 in-place SwiGLU: ab[t, 0..H-1] = silu(ab[t, 0..H-1]) * ab[t, H..2*H-1].
// Eliminates the separate h_act [T, H] HBM buffer completely (follow with GEMM lda = 2*H!).
__global__ void __launch_bounds__(256) swiglu_act_inplace_vec_kernel(
    bf* ab, uint64_t tokens, uint32_t H) {
  const uint32_t h8 = H >> 3;
  const uint64_t row_u4 = static_cast<uint64_t>(H >> 2);  // 2*H / 8
  const uint64_t total = tokens * h8;
  uint4* ab4 = reinterpret_cast<uint4*>(ab);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / h8;
    const uint32_t hc = static_cast<uint32_t>(idx - t * h8);
    uint4* a_ptr = ab4 + t * row_u4 + hc;
    const uint4 av = *a_ptr;
    const uint4 bv = *(a_ptr + h8);
    const float af[8] = {bf16_lo(av.x), bf16_hi(av.x), bf16_lo(av.y), bf16_hi(av.y),
                         bf16_lo(av.z), bf16_hi(av.z), bf16_lo(av.w), bf16_hi(av.w)};
    const float bf_v[8] = {bf16_lo(bv.x), bf16_hi(bv.x), bf16_lo(bv.y), bf16_hi(bv.y),
                           bf16_lo(bv.z), bf16_hi(bv.z), bf16_lo(bv.w), bf16_hi(bv.w)};
    uint4 out_u;
    out_u.x = pack_bf16x2(silu_f32(af[0]) * bf_v[0], silu_f32(af[1]) * bf_v[1]);
    out_u.y = pack_bf16x2(silu_f32(af[2]) * bf_v[2], silu_f32(af[3]) * bf_v[3]);
    out_u.z = pack_bf16x2(silu_f32(af[4]) * bf_v[4], silu_f32(af[5]) * bf_v[5]);
    out_u.w = pack_bf16x2(silu_f32(af[6]) * bf_v[6], silu_f32(af[7]) * bf_v[7]);
    *a_ptr = out_u;
  }
}

// ---------------------------------------------------------------------------
// W6-DIFF-FUSION: High-Occupancy 2-Stage cp.async Tensor-Core Fused
//   (SwiGLU +) W_out + adaLN-Zero Gated Residual Kernel
//   - DO_SWIGLU=true:  reads ab[T, 2*K] once, exact FP32 silu(a)*b in regs -> sH[BM, 32]
//                      ZERO h_act [T, H] HBM tensor, ZERO delta [T, C] HBM tensor!
//   - DO_SWIGLU=false: reads x[T, K] via 16B cp.async -> sH[BM, 32] (for Attn OutProj!)
//   - APPLY_OG_RES=true: a_out = a_in + sigmoid(og_logits + og_b) * (X @ w_out^T)
//     (alias-safe: a_in and a_out are NOT __restrict__!)
//   - Static SMEM: 8 KiB (32,32), 12 KiB (32,64), 16 KiB (64,64), 24 KiB (64,128), 32 KiB (128,128) <= 48 KiB!
//   - Zero register spills across all instantiations on sm_80/89/90a/120a!
// ---------------------------------------------------------------------------
template <int BM, int BN, bool DO_SWIGLU, bool APPLY_OG_RES, int MIN_BLOCKS, bool BROADCAST_COND = false>
__global__ void __launch_bounds__(((BM == 128) ? 256 : (BM * 4)), MIN_BLOCKS)
diff_gemm_epilogue_tc_kernel(
    const bf* __restrict__ x_or_ab,    // [T, 2*K] if DO_SWIGLU else [T, K]
    const bf* __restrict__ w_out,      // [N, K] BF16 (row-major)
    const bf* a_in,                    // [T, N] BF16 (may alias a_out when APPLY_OG_RES)
    const bf* __restrict__ og_logits,  // [cond_L or T, N] BF16 (nullable; from RAW s_cond @ og_w^T!)
    const float* __restrict__ og_b,    // [N] FP32 (nullable)
    bf* a_out,                         // [T, N] BF16 (may alias a_in)
    uint64_t T,
    uint32_t K,
    uint32_t N,
    uint64_t cond_L = 0ULL,
    uint64_t cond_row_off = 0ULL) {
  static_assert((BM == 32 || BM == 64 || BM == 128), "BM must be 32, 64, or 128");
  static_assert((BN == 32 || BN == 64 || BN == 128), "BN must be 32, 64, or 128");
  static_assert(BN >= BM && (BN % BM) == 0, "BN must be a multiple of BM");
  constexpr int kBK = 32;
  constexpr int kThreads = (BM == 128) ? 256 : (BM * 4);  // 128 (BM=32), 256 (BM=64/128)
  constexpr int kWarps = kThreads / 32;
  constexpr int kWN = 2;                                   // 2x2 (BM=32), 4x2 (BM=64/128)
  [[maybe_unused]] constexpr int kWM = kWarps / kWN;
  constexpr int kRowsPerWarp = BM / kWM;                   // 16 (BM=32/64) or 32 (BM=128)
  constexpr int kMT16 = kRowsPerWarp / 16;                 // 1 or 2
  constexpr int kColsPerWarp = BN / kWN;
  constexpr int kNT16 = kColsPerWarp / 16;
  constexpr int kOutTilesN8 = kNT16 * 2;
  constexpr int kRowsPerPass = kThreads / 4;               // 32 (128t) or 64 (256t)
  constexpr int kHIters = BM / kRowsPerPass;               // 1 (BM=32/64) or 2 (BM=128)
  constexpr int kWIters = BN / kRowsPerPass;               // 1 or 2

  struct alignas(16) SmemEp {
    bf sH[2][BM][kBK];
    bf sW[2][BN][kBK];
  };
  static_assert(sizeof(SmemEp) == pf_diff_tc_smem_bytes(BM, BN), "SmemEp mismatch");
  static_assert(sizeof(SmemEp) <= 49152u, "SmemEp exceeds 48 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemEp smem;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid / kWN;
  const int wn = wid % kWN;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  // W10-E: L2-friendly n-fastest grid for 128x128 (shares sH activation tiles across N!).
  const uint64_t m_tile = (BM == 128) ? static_cast<uint64_t>(blockIdx.y)
                                      : static_cast<uint64_t>(blockIdx.x);
  const uint32_t n_tile = (BM == 128) ? static_cast<uint32_t>(blockIdx.x)
                                      : static_cast<uint32_t>(blockIdx.y);
  const uint64_t m0 = m_tile * static_cast<uint64_t>(BM);
  const uint32_t n0 = n_tile * static_cast<uint32_t>(BN);
  const uint32_t num_kt = K >> 5;  // K % 32 == 0 verified by launcher.
  const uint64_t x_stride = DO_SWIGLU ? (2ULL * K) : static_cast<uint64_t>(K);

  const int lr0 = tid >> 2;      // 0..kRowsPerPass-1
  const int lc16 = tid & 3;      // 0..3 (8 BF16 each => 32 BF16)

  auto load_w = [&](int buf, uint32_t k_off) {
#pragma unroll
    for (int it = 0; it < kWIters; ++it) {
      const int idx = it * kThreads + tid;
      const int wr = idx >> 2;
      const int wc16 = idx & 3;
      const uint32_t gn = n0 + static_cast<uint32_t>(wr);
      const bf* src = w_out + static_cast<uint64_t>(gn) * K + k_off + wc16 * 8;
      cp16_nb(smem_u32(&smem.sW[buf][wr][pt_swz_32(wr, wc16)]), src);
    }
  };

  auto load_ab_regs = [&](uint32_t k_off, uint4 (&av)[kHIters], uint4 (&bv)[kHIters]) {
#pragma unroll
    for (int it = 0; it < kHIters; ++it) {
      const int lr = it * kRowsPerPass + lr0;
      const uint64_t x_tok = m0 + static_cast<uint64_t>(lr);
      if (x_tok < T) {
        const bf* base = x_or_ab + x_tok * x_stride + k_off + lc16 * 8;
        av[it] = *reinterpret_cast<const uint4*>(base);
        bv[it] = *reinterpret_cast<const uint4*>(base + K);
      } else {
        av[it] = make_uint4(0u, 0u, 0u, 0u);
        bv[it] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto store_swiglu_sh = [&](int buf, const uint4 (&av)[kHIters], const uint4 (&bv)[kHIters]) {
#pragma unroll
    for (int it = 0; it < kHIters; ++it) {
      const int lr = it * kRowsPerPass + lr0;
      const uint64_t x_tok = m0 + static_cast<uint64_t>(lr);
      uint4 out_u;
      if (x_tok < T) {
        out_u.x = pack_bf16x2(silu_exact_f32(bf16_lo(av[it].x)) * bf16_lo(bv[it].x),
                              silu_exact_f32(bf16_hi(av[it].x)) * bf16_hi(bv[it].x));
        out_u.y = pack_bf16x2(silu_exact_f32(bf16_lo(av[it].y)) * bf16_lo(bv[it].y),
                              silu_exact_f32(bf16_hi(av[it].y)) * bf16_hi(bv[it].y));
        out_u.z = pack_bf16x2(silu_exact_f32(bf16_lo(av[it].z)) * bf16_lo(bv[it].z),
                              silu_exact_f32(bf16_hi(av[it].z)) * bf16_hi(bv[it].z));
        out_u.w = pack_bf16x2(silu_exact_f32(bf16_lo(av[it].w)) * bf16_lo(bv[it].w),
                              silu_exact_f32(bf16_hi(av[it].w)) * bf16_hi(bv[it].w));
      } else {
        out_u = make_uint4(0u, 0u, 0u, 0u);
      }
      *reinterpret_cast<uint4*>(&smem.sH[buf][lr][pt_swz_32(lr, lc16)]) = out_u;
    }
  };

  auto load_x_cpasync = [&](int buf, uint32_t k_off) {
#pragma unroll
    for (int it = 0; it < kHIters; ++it) {
      const int lr = it * kRowsPerPass + lr0;
      const uint64_t x_tok = m0 + static_cast<uint64_t>(lr);
      const bool valid_x = (x_tok < T);
      const uint32_t sz = valid_x ? 16u : 0u;
      const bf* src = valid_x ? (x_or_ab + x_tok * x_stride + k_off + lc16 * 8) : x_or_ab;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(smem_u32(&smem.sH[buf][lr][pt_swz_32(lr, lc16)])), "l"(src), "r"(sz) : "memory");
    }
  };

  // Prologue: issue stage 0.
  if (num_kt > 0u) {
    load_w(0, 0u);
    if constexpr (DO_SWIGLU) {
      cp_commit();
      uint4 av[kHIters], bv[kHIters];
      load_ab_regs(0u, av, bv);
      store_swiglu_sh(0, av, bv);
    } else {
      load_x_cpasync(0, 0u);
      cp_commit();
    }
    cp_wait<0>();
    __syncthreads();
  }

  float acc_out[kMT16][kOutTilesN8][4];
#pragma unroll
  for (int mi = 0; mi < kMT16; ++mi) {
#pragma unroll
    for (int nt = 0; nt < kOutTilesN8; ++nt) {
      acc_out[mi][nt][0] = 0.0f; acc_out[mi][nt][1] = 0.0f;
      acc_out[mi][nt][2] = 0.0f; acc_out[mi][nt][3] = 0.0f;
    }
  }

  for (uint32_t kt = 0u; kt < num_kt; ++kt) {
    const int cur = static_cast<int>(kt & 1u);
    const int nxt = cur ^ 1;
    const bool has_next = (kt + 1u < num_kt);
    uint4 av_n[kHIters], bv_n[kHIters];
    if (has_next) {
      const uint32_t k_next = (kt + 1u) << 5;
      load_w(nxt, k_next);
      if constexpr (DO_SWIGLU) {
        cp_commit();
        load_ab_regs(k_next, av_n, bv_n);
      } else {
        load_x_cpasync(nxt, k_next);
        cp_commit();
      }
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t h_f[kMT16][4];
#pragma unroll
      for (int mi = 0; mi < kMT16; ++mi) {
        const int hr = wm * kRowsPerWarp + mi * 16 + (lane & 15);
        const int hc16 = ks * 2 + (lane >> 4);
        ldsm_x4(h_f[mi], smem_u32(&smem.sH[cur][hr][pt_swz_32(hr, hc16)]));
      }
#pragma unroll
      for (int nt16 = 0; nt16 < kNT16; ++nt16) {
        const int wr = wn * kColsPerWarp + nt16 * 16 + ((lane >> 4) * 8) + (lane & 7);
        const int wc16 = ks * 2 + ((lane >> 3) & 1);
        uint32_t wo_f[4];
        ldsm_x4(wo_f, smem_u32(&smem.sW[cur][wr][pt_swz_32(wr, wc16)]));
#pragma unroll
        for (int mi = 0; mi < kMT16; ++mi) {
          mma_m16n8k16(acc_out[mi][nt16 * 2 + 0], h_f[mi], wo_f[0], wo_f[1]);
          mma_m16n8k16(acc_out[mi][nt16 * 2 + 1], h_f[mi], wo_f[2], wo_f[3]);
        }
      }
    }

    if (has_next) {
      if constexpr (DO_SWIGLU) {
        store_swiglu_sh(nxt, av_n, bv_n);
      }
      cp_wait<0>();
      __syncthreads();
    }
  }

  // Epilogue: alias-safe gated residual (APPLY_OG_RES=true) or raw delta store.
  // Hoists % cond_L once per row (outside nt=0..kOutTilesN8-1!).
#pragma unroll
  for (int mi = 0; mi < kMT16; ++mi) {
    const uint64_t tok0 = m0 + static_cast<uint64_t>(wm * kRowsPerWarp + mi * 16 + gid);
    const uint64_t tok1 = tok0 + 8ULL;
    const uint64_t og_tok0 = BROADCAST_COND ? ((tok0 + cond_row_off) % cond_L) : tok0;
    const uint64_t og_tok1 = BROADCAST_COND ? ((tok1 + cond_row_off) % cond_L) : tok1;
#pragma unroll
    for (int nt = 0; nt < kOutTilesN8; ++nt) {
      const uint32_t col = n0 + static_cast<uint32_t>(wn * kColsPerWarp + nt * 8 + 2 * tid4);
      const float b0 = (APPLY_OG_RES && og_logits && og_b) ? ps_ldg(og_b + col) : 0.0f;
      const float b1 = (APPLY_OG_RES && og_logits && og_b) ? ps_ldg(og_b + col + 1u) : 0.0f;
      if (tok0 < T) {
        float y0 = acc_out[mi][nt][0];
        float y1 = acc_out[mi][nt][1];
        const uint64_t off0 = tok0 * N + col;
        if constexpr (APPLY_OG_RES) {
          if (og_logits) {
            const uint64_t og_off0 = og_tok0 * N + col;
            const uint32_t ov = *reinterpret_cast<const uint32_t*>(og_logits + og_off0);
            y0 *= sigmoid_f32(bf16_lo(ov) + b0);
            y1 *= sigmoid_f32(bf16_hi(ov) + b1);
          }
          const uint32_t rv = *reinterpret_cast<const uint32_t*>(a_in + off0);
          y0 += bf16_lo(rv);
          y1 += bf16_hi(rv);
        }
        *reinterpret_cast<uint32_t*>(a_out + off0) = pack_bf16x2(y0, y1);
      }
      if (tok1 < T) {
        float y2 = acc_out[mi][nt][2];
        float y3 = acc_out[mi][nt][3];
        const uint64_t off1 = tok1 * N + col;
        if constexpr (APPLY_OG_RES) {
          if (og_logits) {
            const uint64_t og_off1 = og_tok1 * N + col;
            const uint32_t ov = *reinterpret_cast<const uint32_t*>(og_logits + og_off1);
            y2 *= sigmoid_f32(bf16_lo(ov) + b0);
            y3 *= sigmoid_f32(bf16_hi(ov) + b1);
          }
          const uint32_t rv = *reinterpret_cast<const uint32_t*>(a_in + off1);
          y2 += bf16_lo(rv);
          y3 += bf16_hi(rv);
        }
        *reinterpret_cast<uint32_t*>(a_out + off1) = pack_bf16x2(y2, y3);
      }
    }
  }
#else
  (void)x_or_ab; (void)w_out; (void)a_in; (void)og_logits; (void)og_b;
  (void)a_out; (void)T; (void)K; (void)N; (void)cond_L; (void)cond_row_off;
  (void)kWM; (void)kRowsPerWarp; (void)kMT16; (void)kColsPerWarp; (void)kNT16;
  (void)kOutTilesN8; (void)kRowsPerPass; (void)kHIters; (void)kWIters;
  (void)kThreads; (void)kBK;
#endif
}

uint32_t pf_cached_sm_count(int dev, cudaStream_t stream) noexcept {
  static constexpr int kMaxDevs = 32;
  static constexpr uint32_t kDefaultSmCount = 188u;  // RTX PRO 6000 Blackwell default.
  static std::atomic<uint32_t> sm_cache[kMaxDevs]{};
  if (dev < 0 || dev >= kMaxDevs) return kDefaultSmCount;
  uint32_t cached = sm_cache[dev].load(std::memory_order_relaxed);
  if (cached != 0u) return cached;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    return kDefaultSmCount;
  }
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
    cached = static_cast<uint32_t>(sms);
    sm_cache[dev].store(cached, std::memory_order_relaxed);
    return cached;
  }
  return kDefaultSmCount;
}

template <bool DO_SWIGLU, bool APPLY_OG_RES>
inline bool try_launch_diff_gemm_epilogue_tc(
    const bf* x_or_ab, const bf* w_out, const bf* a_in,
    const bf* og_logits, const float* og_b, bf* a_out,
    uint64_t T, uint32_t K, uint32_t N, uint32_t sm_count,
    uint64_t cond_L, uint64_t cond_row_off, cudaStream_t stream) noexcept {
  if (T == 0ULL || K == 0u || N == 0u) return true;
  if ((K & 31u) != 0u || (N & 31u) != 0u) return false;
  if (!aligned16(x_or_ab) || !aligned16(w_out) || !aligned16(a_out)) return false;
  if constexpr (APPLY_OG_RES) {
    if (!a_in || !aligned16(a_in) || (og_logits && !aligned16(og_logits))) return false;
  }
  const bool bcast = (cond_L > 0ULL) && (cond_L < T || cond_row_off > 0ULL);

  // W6B shape/wave-aware dispatch (avoids non-split-K small-T & 1.01..2.99 wave cliffs!):
  //   - Small T (< 768 for Attn OutProj K<1536, < 1536 for FFW DownProj / K>=1536) falls back
  //     to cuBLAS split-K + vectorized epilogue (fixes L=384 B=1 +41.7% & L=200 B=5 +18.5%!).
  //   - Mid T (768..1535) with K<1536 uses <32, 64> only when grid >= 2 * sm_count.
  //   - Large T (>= 1536) uses <64, 128> only in high-efficiency wave bands
  //     [0.8 * sm_count, sm_count] (e.g. L=384 B=5 T=1920 -> 180 CTAs on 188 SMs)
  //     or >= 3 * sm_count (e.g. L=1200..1400 B=5, L=384 B=32 T=12288 -> 1152 CTAs),
  //     avoiding the 64x64 fallback & 2-wave cliffs at T=2000..5000!
  const uint64_t sm = static_cast<uint64_t>((sm_count > 0u) ? sm_count : 188u);
  if (T < 1536ULL) {
    if constexpr (!DO_SWIGLU) {
      if (K < 1536u && T >= 768ULL && (N & 63u) == 0u) {
        const uint64_t g32x64 = ((T + 31ULL) >> 5) * static_cast<uint64_t>(N >> 6);
        if (g32x64 >= sm * 2ULL) {
          dim3 g(static_cast<unsigned>((T + 31ULL) >> 5), N >> 6, 1u);
          if (bcast) {
            diff_gemm_epilogue_tc_kernel<32, 64, DO_SWIGLU, APPLY_OG_RES, 4, true><<<g, 128u, 0, stream>>>(
                x_or_ab, w_out, a_in, og_logits, og_b, a_out, T, K, N, cond_L, cond_row_off);
          } else {
            diff_gemm_epilogue_tc_kernel<32, 64, DO_SWIGLU, APPLY_OG_RES, 4, false><<<g, 128u, 0, stream>>>(
                x_or_ab, w_out, a_in, og_logits, og_b, a_out, T, K, N, 0ULL, 0ULL);
          }
          return true;
        }
      }
    }
    return false;
  }

  if ((N & 127u) == 0u) {
    // W10-E: Prefer 128x128 8-warp tile (32 KiB static SMEM, minBlocks=2, L2 n-fastest grid)
    // for T >= 2048 when it fills resident 1-wave (0.8..2.0*SM) or >=3*SM waves (e.g. T=7000,
    // N=768 -> 330 CTAs on 188 SMs), halving weight reloads & CTA barriers vs 64x128!
    if (T >= 2048ULL) {
      const uint64_t g128x128 = ((T + 127ULL) >> 7) * static_cast<uint64_t>(N >> 7);
      const bool good_128_one_wave = (g128x128 * 5ULL >= sm * 4ULL) && (g128x128 <= sm * 2ULL);
      const bool good_128_multi_wave = (g128x128 >= sm * 3ULL);
      if (good_128_one_wave || good_128_multi_wave) {
        dim3 g(N >> 7, static_cast<unsigned>((T + 127ULL) >> 7), 1u);
        if (bcast) {
          diff_gemm_epilogue_tc_kernel<128, 128, DO_SWIGLU, APPLY_OG_RES, 2, true><<<g, 256u, 0, stream>>>(
              x_or_ab, w_out, a_in, og_logits, og_b, a_out, T, K, N, cond_L, cond_row_off);
        } else {
          diff_gemm_epilogue_tc_kernel<128, 128, DO_SWIGLU, APPLY_OG_RES, 2, false><<<g, 256u, 0, stream>>>(
              x_or_ab, w_out, a_in, og_logits, og_b, a_out, T, K, N, 0ULL, 0ULL);
        }
        return true;
      }
    }
    const uint64_t g128 = ((T + 63ULL) >> 6) * static_cast<uint64_t>(N >> 7);
    const bool good_one_wave = (g128 * 5ULL >= sm * 4ULL) && (g128 <= sm);
    const bool good_multi_wave = (g128 >= sm * 3ULL);
    if (good_one_wave || good_multi_wave) {
      dim3 g(static_cast<unsigned>((T + 63ULL) >> 6), N >> 7, 1u);
      if (bcast) {
        diff_gemm_epilogue_tc_kernel<64, 128, DO_SWIGLU, APPLY_OG_RES, 2, true><<<g, 256u, 0, stream>>>(
            x_or_ab, w_out, a_in, og_logits, og_b, a_out, T, K, N, cond_L, cond_row_off);
      } else {
        diff_gemm_epilogue_tc_kernel<64, 128, DO_SWIGLU, APPLY_OG_RES, 2, false><<<g, 256u, 0, stream>>>(
            x_or_ab, w_out, a_in, og_logits, og_b, a_out, T, K, N, 0ULL, 0ULL);
      }
      return true;
    }
  }
  return false;
}

inline int32_t pf_rm_gemm_nt_bf16_strided_batched(
    cublasHandle_t h, int M, int N, int K,
    const void* A, int lda, long long strideA,
    const void* B, int ldb, long long strideB,
    void* C, int ldc, long long strideC,
    int batchCount,
    float alpha = 1.0f, float beta = 0.0f) noexcept {
#if defined(__CUDACC__)
  if (!h) return AFM_PF_ERR_CAPTURE_UNSAFE;
  const cublasStatus_t st = cublasGemmStridedBatchedEx(
      h, CUBLAS_OP_T, CUBLAS_OP_N,
      N, M, K,
      &alpha,
      B, CUDA_R_16BF, ldb, strideB,
      A, CUDA_R_16BF, lda, strideA,
      &beta,
      C, CUDA_R_16BF, ldc, strideC,
      batchCount,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return (st == CUBLAS_STATUS_SUCCESS) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  int32_t rc = AFM_PF_OK;
  for (int i = 0; i < batchCount; ++i) {
    rc = pf_rm_gemm_nt_bf16(
        h, M, N, K,
        static_cast<const uint8_t*>(A) + static_cast<size_t>(static_cast<long long>(i) * strideA * 2LL), lda,
        static_cast<const uint8_t*>(B) + static_cast<size_t>(static_cast<long long>(i) * strideB * 2LL), ldb,
        static_cast<uint8_t*>(C) + static_cast<size_t>(static_cast<long long>(i) * strideC * 2LL), ldc,
        alpha, beta);
    if (rc != AFM_PF_OK) return rc;
  }
  return rc;
#endif
}

// Helper: batch two [Mi, N] = [Mi, K] @ [N, K]^T BF16 GEMMs directly from slab pointers
// via cached cuBLASLt strided-batched (batch=2) / cublasGemmStridedBatchedEx when w1 > w0
// (2B-aligned, <= LLONG_MAX) and out1 == out0 + Mi*N (ZERO D2D memcpy!); otherwise run 2 GEMMs.
inline int32_t pf_diff_gemm_nt_bf16_strided_batched_lt(
    cublasHandle_t h, int dev, cudaStream_t stream,
    void* cublas_ws, uint64_t cublas_ws_bytes,
    int M, int N, int K,
    const void* A, int lda, long long strideA,
    const void* B, int ldb, long long strideB,
    void* C, int ldc, long long strideC,
    int batchCount,
    float alpha = 1.0f, float beta = 0.0f) noexcept;

inline int32_t pf_launch_pair_gemm_nt_bf16_rect(
    cublasHandle_t h, int dev, cudaStream_t stream,
    void* cublas_ws, uint64_t cublas_ws_bytes,
    int Mi, int N, int K, uint64_t num_tokens, uint32_t C_out,
    const void* inp,
    const void* w0, const void* w1,
    void* out0, void* out1) noexcept {
  const uintptr_t p_w0 = reinterpret_cast<uintptr_t>(w0);
  const uintptr_t p_w1 = reinterpret_cast<uintptr_t>(w1);
  const uintptr_t p_o0 = reinterpret_cast<uintptr_t>(out0);
  const uintptr_t p_o1 = reinterpret_cast<uintptr_t>(out1);
  const uint64_t out_span = num_tokens * static_cast<uint64_t>(C_out) * 2ULL;
  if (p_w1 > p_w0 && ((p_w1 - p_w0) & 1u) == 0u &&
      ((p_w1 - p_w0) >> 1) <= static_cast<uintptr_t>(0x7fffffffffffffffULL) &&
      p_o1 == p_o0 + out_span) {
    const long long strideB = static_cast<long long>((p_w1 - p_w0) >> 1);
    const long long strideC = static_cast<long long>(num_tokens * static_cast<uint64_t>(C_out));
    return pf_diff_gemm_nt_bf16_strided_batched_lt(
        h, dev, stream, cublas_ws, cublas_ws_bytes,
        Mi, N, K, inp, K, 0LL, w0, K, strideB, out0, N, strideC, 2);
  }
  const int32_t rc = pf_diff_gemm_nt_bf16_lt(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, N, K, inp, K, w0, K, out0, N);
  if (rc != AFM_PF_OK) return rc;
  return pf_diff_gemm_nt_bf16_lt(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, N, K, inp, K, w1, K, out1, N);
}

inline int32_t pf_launch_pair_gemm_nt_bf16(
    cublasHandle_t h, int dev, cudaStream_t stream,
    void* cublas_ws, uint64_t cublas_ws_bytes,
    int Mi, int C, uint64_t num_tokens, uint32_t C_s,
    const void* inp,
    const void* w0, const void* w1,
    void* out0, void* out1) noexcept {
  return pf_launch_pair_gemm_nt_bf16_rect(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, C, C, num_tokens, C_s, inp, w0, w1, out0, out1);
}

// ============================================================================
// Blackwell sm_120a tile 20/24 & cross-arch small-M (M <= 512) tile/split-K
// cuBLASLt Heuristic Selector (dynamically loaded libcublasLt, ZERO DT_NEEDED,
// ZERO allocs/env reads/heuristics/syncs inside CUDA Graph capture!)
// ============================================================================
#if defined(__linux__) && defined(__CUDACC__)
namespace {

struct DiffLtPlanKey {
  int dev = 0;
  int cc_maj = 0;
  int M = 0;
  int N = 0;
  int K = 0;
  int lda = 0;
  int ldb = 0;
  int ldc = 0;
  int batch = 1;
  int dtype = 0;
  int epilogue = 0;
  int tile_req = 0;
  long long stride_a = 0LL;
  long long stride_b = 0LL;
  long long stride_c = 0LL;
  uint64_t ws_class = 0ULL;
  bool operator==(const DiffLtPlanKey& o) const noexcept {
    return dev == o.dev && cc_maj == o.cc_maj && M == o.M && N == o.N && K == o.K &&
           lda == o.lda && ldb == o.ldb && ldc == o.ldc && batch == o.batch &&
           dtype == o.dtype && epilogue == o.epilogue && tile_req == o.tile_req &&
           stride_a == o.stride_a && stride_b == o.stride_b && stride_c == o.stride_c &&
           ws_class == o.ws_class;
  }
  bool operator<(const DiffLtPlanKey& o) const noexcept {
    return std::tie(dev, cc_maj, M, N, K, lda, ldb, ldc, batch, dtype, epilogue, tile_req,
                    stride_a, stride_b, stride_c, ws_class) <
           std::tie(o.dev, o.cc_maj, o.M, o.N, o.K, o.lda, o.ldb, o.ldc, o.batch, o.dtype,
                    o.epilogue, o.tile_req, o.stride_a, o.stride_b, o.stride_c, o.ws_class);
  }
};

enum class DiffLtPlanState : uint8_t {
  Building = 0,
  Ready = 1,
  Unsupported = 2,
};

struct DiffLtPlan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  DiffLtPlanState state = DiffLtPlanState::Building;
};

struct DiffLtApi {
  using FnCreate = cublasStatus_t (*)(cublasLtHandle_t*);
  using FnDescCreate = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
  using FnDescDestroy = cublasStatus_t (*)(cublasLtMatmulDesc_t);
  using FnDescSetAttr = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
  using FnLayoutCreate = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType, uint64_t, uint64_t, int64_t);
  using FnLayoutDestroy = cublasStatus_t (*)(cublasLtMatrixLayout_t);
  using FnLayoutSetAttr = cublasStatus_t (*)(cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t, const void*, size_t);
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
  std::atomic<int> tile_env_cached{0};
  cublasLtHandle_t handles[32]{};
  int dev_cc_major[32]{};
  uint32_t dev_sm_count[32]{};
  size_t batched_plan_count = 0u;
  std::map<DiffLtPlanKey, DiffLtPlan> plans;

  FnCreate create = nullptr;
  FnDescCreate desc_create = nullptr;
  FnDescDestroy desc_destroy = nullptr;
  FnDescSetAttr desc_set_attr = nullptr;
  FnLayoutCreate layout_create = nullptr;
  FnLayoutDestroy layout_destroy = nullptr;
  FnLayoutSetAttr layout_set_attr = nullptr;  // optional (enables batch>1 cached plans)
  FnPrefCreate pref_create = nullptr;
  FnPrefDestroy pref_destroy = nullptr;
  FnPrefSetAttr pref_set_attr = nullptr;
  FnHeuristic heuristic = nullptr;
  FnAlgoCfgGet algo_cfg_get = nullptr;
  FnMatmul matmul = nullptr;

  static DiffLtApi& instance() noexcept {
    static DiffLtApi api;
    return api;
  }

  bool bind(void* h) noexcept {
    auto sym = [&](const char* n) -> void* { return dlsym(h, n); };
    create = reinterpret_cast<FnCreate>(sym("cublasLtCreate"));
    desc_create = reinterpret_cast<FnDescCreate>(sym("cublasLtMatmulDescCreate"));
    desc_destroy = reinterpret_cast<FnDescDestroy>(sym("cublasLtMatmulDescDestroy"));
    desc_set_attr = reinterpret_cast<FnDescSetAttr>(sym("cublasLtMatmulDescSetAttribute"));
    layout_create = reinterpret_cast<FnLayoutCreate>(sym("cublasLtMatrixLayoutCreate"));
    layout_destroy = reinterpret_cast<FnLayoutDestroy>(sym("cublasLtMatrixLayoutDestroy"));
    layout_set_attr = reinterpret_cast<FnLayoutSetAttr>(sym("cublasLtMatrixLayoutSetAttribute"));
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

  int read_tile_env_once(bool /*capturing*/) noexcept {
    // Configured by engine init-only AFM_DIFF_CUBLASLT_TILE read via pf_diff_set_cublaslt_tile().
    return tile_env_cached.load(std::memory_order_acquire);
  }

  bool ensure_dev_ready(int dev, bool capturing, int* out_cc_major, uint32_t* out_sm_count = nullptr) noexcept {
    if (dev < 0 || dev >= 32) return false;
    if (dev_ready[dev].load(std::memory_order_acquire)) {
      if (out_cc_major) *out_cc_major = dev_cc_major[dev];
      if (out_sm_count) *out_sm_count = dev_sm_count[dev];
      return true;
    }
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
    if (handles[dev] != nullptr && dev_cc_major[dev] != 0) {
      if (out_cc_major) *out_cc_major = dev_cc_major[dev];
      if (out_sm_count) *out_sm_count = dev_sm_count[dev];
      dev_ready[dev].store(true, std::memory_order_release);
      return true;
    }
    if (capturing) return false;
    if (dev_cc_major[dev] == 0) {
      int maj = 0;
      if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        return false;
      }
      dev_cc_major[dev] = maj;
    }
    if (dev_sm_count[dev] == 0u) {
      int sms = 0;
      if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
        dev_sm_count[dev] = static_cast<uint32_t>(sms);
      } else {
        dev_sm_count[dev] = 128u;
      }
    }
    if (handles[dev] == nullptr) {
      if (create(&handles[dev]) != CUBLAS_STATUS_SUCCESS) {
        handles[dev] = nullptr;
        return false;
      }
    }
    if (out_cc_major) *out_cc_major = dev_cc_major[dev];
    if (out_sm_count) *out_sm_count = dev_sm_count[dev];
    dev_ready[dev].store(true, std::memory_order_release);
    return true;
  }
};

inline bool diff_lt_ranges_overlap(
    const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0ULL || bb == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  return (pa < pb + bb) && (pb < pa + ab);
}

inline bool diff_lt_time_algo_ms(
    DiffLtApi& api, cublasLtHandle_t lh, const DiffLtPlan& plan,
    const cublasLtMatmulAlgo_t& algo, const float* alpha, const float* beta,
    const void* A, const void* B, void* C,
    void* ws, size_t ws_bytes, cudaStream_t stream, float* out_ms, int n_iters = 4) noexcept {
  if (api.matmul(lh, plan.desc, alpha, B, plan.a_desc, A, plan.b_desc,
                 beta, C, plan.c_desc, C, plan.c_desc, &algo, ws, ws_bytes, stream) !=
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
    ok = (api.matmul(lh, plan.desc, alpha, B, plan.a_desc, A, plan.b_desc,
                     beta, C, plan.c_desc, C, plan.c_desc, &algo, ws, ws_bytes, stream) ==
          CUBLAS_STATUS_SUCCESS);
  }
  if (ok) ok = (cudaEventRecord(e1, stream) == cudaSuccess);
  if (ok) ok = (cudaEventSynchronize(e1) == cudaSuccess);
  if (ok) ok = (cudaEventElapsedTime(out_ms, e0, e1) == cudaSuccess);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return ok;
}

inline bool diff_lt_try_run(
    int dev, cudaStream_t stream,
    void* cublas_ws, uint64_t cublas_ws_bytes,
    int M, int N, int K,
    const void* A, int lda, long long strideA,
    const void* B, int ldb, long long strideB,
    void* C, int ldc, long long strideC,
    int batchCount,
    float alpha, float beta) noexcept {
  if (M <= 0 || N <= 0 || K <= 0 || batchCount <= 0 || beta != 0.0f ||
      !cublas_ws || cublas_ws_bytes < AFM_PF_CUBLAS_WS_BYTES || dev < 0 || dev >= 32) {
    return false;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);
  DiffLtApi& api = DiffLtApi::instance();
  const int tile_req = api.read_tile_env_once(capturing);
  int cc_maj = 0;
  uint32_t sm_count = 128u;
  if (tile_req < 0 || !api.ensure_dev_ready(dev, capturing, &cc_maj, &sm_count)) return false;
  if (batchCount > 1 && api.layout_set_attr == nullptr) return false;
  if (!pf_diff_lt_shape_eligible(M, N, K, cc_maj, tile_req)) return false;

  const size_t max_ws = static_cast<size_t>(
      std::min<uint64_t>(cublas_ws_bytes, AFM_PF_CUBLAS_WS_BYTES));
  const DiffLtPlanKey key{
      dev, cc_maj, M, N, K, lda, ldb, ldc, batchCount, 0, 0, tile_req,
      (batchCount > 1) ? strideA : 0LL,
      (batchCount > 1) ? strideB : 0LL,
      (batchCount > 1) ? strideC : 0LL,
      static_cast<uint64_t>(max_ws)};

  // Thread-local O(1) Ready-only cache (zero mutex locks, zero allocations, 100% capture-safe).
  struct TlDiffLtSlot {
    bool valid = false;
    DiffLtPlanKey key{};
    DiffLtPlan plan{};
  };
  thread_local TlDiffLtSlot tl_slots[16];
  const uint32_t tl_idx =
      (static_cast<uint32_t>(M) * 2654435761u ^ static_cast<uint32_t>(N) * 40503u ^
       static_cast<uint32_t>(K) * 12289u ^ static_cast<uint32_t>(batchCount) * 97u ^
       static_cast<uint32_t>(dev)) & 15u;

  DiffLtPlan plan{};
  bool have_plan = false;
  bool should_build = false;
  if (tl_slots[tl_idx].valid && tl_slots[tl_idx].key == key) {
    plan = tl_slots[tl_idx].plan;
    have_plan = true;
  } else {
    std::lock_guard<std::mutex> lk(api.mu);
    const auto it = api.plans.find(key);
    if (it != api.plans.end()) {
      if (it->second.state == DiffLtPlanState::Ready) {
        plan = it->second;
        have_plan = true;
        tl_slots[tl_idx] = {true, key, plan};
      }
      // If Building or Unsupported, fall through immediately (zero blocking!).
    } else if (!capturing && (batchCount == 1 || api.batched_plan_count < 256u)) {
      // Insert Building sentinel under lock, then UNLOCK before descriptor/heuristic/event sync!
      try {
        DiffLtPlan building{};
        building.state = DiffLtPlanState::Building;
        api.plans[key] = building;
        if (batchCount > 1) ++api.batched_plan_count;
        should_build = true;
      } catch (...) {
        should_build = false;
      }
    }
  }

  if (should_build) {
    DiffLtPlan np{};
    np.state = DiffLtPlanState::Unsupported;
    cublasOperation_t op_a = CUBLAS_OP_T;
    cublasOperation_t op_b = CUBLAS_OP_N;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtHandle_t lh = api.handles[dev];
    bool ok =
        (api.desc_create(&np.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) &&
        (api.desc_set_attr(np.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) == CUBLAS_STATUS_SUCCESS) &&
        (api.desc_set_attr(np.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) == CUBLAS_STATUS_SUCCESS) &&
        (api.layout_create(&np.a_desc, CUDA_R_16BF, K, N, ldb) == CUBLAS_STATUS_SUCCESS) &&
        (api.layout_create(&np.b_desc, CUDA_R_16BF, K, M, lda) == CUBLAS_STATUS_SUCCESS) &&
        (api.layout_create(&np.c_desc, CUDA_R_16BF, N, M, ldc) == CUBLAS_STATUS_SUCCESS);
    if (ok && batchCount > 1) {
      const int32_t bc = batchCount;
      const int64_t sb = static_cast<int64_t>(strideB);
      const int64_t sa = static_cast<int64_t>(strideA);
      const int64_t sc = static_cast<int64_t>(strideC);
      ok =
          (api.layout_set_attr(np.a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == CUBLAS_STATUS_SUCCESS) &&
          (api.layout_set_attr(np.a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb)) == CUBLAS_STATUS_SUCCESS) &&
          (api.layout_set_attr(np.b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == CUBLAS_STATUS_SUCCESS) &&
          (api.layout_set_attr(np.b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa)) == CUBLAS_STATUS_SUCCESS) &&
          (api.layout_set_attr(np.c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) == CUBLAS_STATUS_SUCCESS) &&
          (api.layout_set_attr(np.c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc)) == CUBLAS_STATUS_SUCCESS);
    }
    if (ok) {
      ok = (api.pref_create(&pref) == CUBLAS_STATUS_SUCCESS) &&
           (api.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) == CUBLAS_STATUS_SUCCESS);
    }
    cublasLtMatmulHeuristicResult_t hres[64];
    int n_found = 0;
    if (ok) {
      ok = (api.heuristic(lh, np.desc, np.a_desc, np.b_desc,
                          np.c_desc, np.c_desc, pref, 64, hres, &n_found) == CUBLAS_STATUS_SUCCESS) &&
           (n_found > 0);
    }
    if (ok) {
      int idx_best = -1;
      int idx_t20 = -1;
      int idx_t24 = -1;
      int idx_req = -1;
      uint32_t tile_ids[64]{};
      int splitk_vals[64]{};
      for (int i = 0; i < n_found; ++i) {
        if (hres[i].state != CUBLAS_STATUS_SUCCESS || hres[i].workspaceSize > max_ws) continue;
        if (idx_best < 0) idx_best = i;
        size_t sz = 0u;
        if (api.algo_cfg_get(&hres[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                             &tile_ids[i], sizeof(tile_ids[i]), &sz) == CUBLAS_STATUS_SUCCESS) {
          if (tile_req > 0 && static_cast<int>(tile_ids[i]) == tile_req && idx_req < 0) idx_req = i;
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
        const bool is_small_m = pf_diff_is_small_m(M);
        const bool prefer_splitk = pf_diff_should_prefer_splitk(M * batchCount, N, K, sm_count);
        const uint64_t a_single = static_cast<uint64_t>(M) * static_cast<uint64_t>(lda) * 2ULL;
        const uint64_t b_single = static_cast<uint64_t>(N) * static_cast<uint64_t>(ldb) * 2ULL;
        const uint64_t c_single = static_cast<uint64_t>(M) * static_cast<uint64_t>(ldc) * 2ULL;
        const uint64_t a_span = (batchCount > 1 && strideA > 0)
                                    ? static_cast<uint64_t>(batchCount - 1) * static_cast<uint64_t>(strideA) * 2ULL + a_single
                                    : a_single;
        const uint64_t b_span = (batchCount > 1 && strideB > 0)
                                    ? static_cast<uint64_t>(batchCount - 1) * static_cast<uint64_t>(strideB) * 2ULL + b_single
                                    : b_single;
        const uint64_t c_span = (batchCount > 1 && strideC > 0)
                                    ? static_cast<uint64_t>(batchCount - 1) * static_cast<uint64_t>(strideC) * 2ULL + c_single
                                    : c_single;
        const bool can_time =
            !capturing &&
            !diff_lt_ranges_overlap(C, c_span, A, a_span) &&
            !diff_lt_ranges_overlap(C, c_span, B, b_span);
        if (tile_req > 0 && idx_req >= 0) {
          idx_best = idx_req;
        } else if (tile_req == 0 && can_time &&
                   (is_small_m || (cc_maj >= 12 && (idx_t20 >= 0 || idx_t24 >= 0)))) {
          // Timing runs with api.mu UNLOCKED so concurrent threads never stall on cudaEventSynchronize!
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
            // Surface split-K > 1 algos first when CTAs < sm_count/2, plus distinct small-M tile IDs.
            const int target_sk[4] = {2, 4, 8, 16};
            if (prefer_splitk) {
              for (int t = 0; t < 4; ++t) {
                for (int i = 0; i < n_found; ++i) {
                  if (hres[i].state == CUBLAS_STATUS_SUCCESS && hres[i].workspaceSize <= max_ws &&
                      splitk_vals[i] == target_sk[t]) {
                    add_cand(i);
                    break;
                  }
                }
              }
            }
            for (int i = 0; i < n_found && n_cands < 12; ++i) {
              if (hres[i].state != CUBLAS_STATUS_SUCCESS || hres[i].workspaceSize > max_ws) continue;
              bool seen = false;
              for (int k = 0; k < n_cands; ++k) {
                if (tile_ids[cands[k]] == tile_ids[i] && splitk_vals[cands[k]] == splitk_vals[i]) {
                  seen = true;
                  break;
                }
              }
              if (!seen) add_cand(i);
            }
          }
          float best_ms = 1e30f;
          const int n_iters = is_small_m ? 4 : 2;
          for (int c = 0; c < n_cands; ++c) {
            const int ci = cands[c];
            float ms = 0.0f;
            if (diff_lt_time_algo_ms(api, lh, np, hres[ci].algo,
                                     &alpha, &beta, A, B, C, cublas_ws, max_ws, stream, &ms, n_iters) &&
                ms < best_ms) {
              best_ms = ms;
              idx_best = ci;
            }
          }
        }
        np.algo = hres[idx_best].algo;
        np.state = DiffLtPlanState::Ready;
        plan = np;
        have_plan = true;
      }
    }
    if (!ok) {
      if (np.desc) api.desc_destroy(np.desc);
      if (np.a_desc) api.layout_destroy(np.a_desc);
      if (np.b_desc) api.layout_destroy(np.b_desc);
      if (np.c_desc) api.layout_destroy(np.c_desc);
      np = DiffLtPlan{};
      np.state = DiffLtPlanState::Unsupported;
    }
    if (pref) api.pref_destroy(pref);
    {
      std::lock_guard<std::mutex> lk(api.mu);
      api.plans[key] = np;
    }
    if (have_plan) tl_slots[tl_idx] = {true, key, plan};
  }
  if (have_plan) {
    const cublasStatus_t st = api.matmul(
        api.handles[dev], plan.desc, &alpha, B, plan.a_desc, A, plan.b_desc,
        &beta, C, plan.c_desc, C, plan.c_desc, &plan.algo, cublas_ws, max_ws, stream);
    return (st == CUBLAS_STATUS_SUCCESS);
  }
  return false;
}

}  // namespace
#endif  // __linux__ && __CUDACC__

void pf_diff_set_cublaslt_tile(int tile) noexcept {
#if defined(__linux__) && defined(__CUDACC__)
  DiffLtApi::instance().tile_env_cached.store(tile, std::memory_order_release);
#else
  (void)tile;
#endif
}

inline int32_t pf_diff_gemm_nt_bf16_strided_batched_lt(
    cublasHandle_t h, int dev, cudaStream_t stream,
    void* cublas_ws, uint64_t cublas_ws_bytes,
    int M, int N, int K,
    const void* A, int lda, long long strideA,
    const void* B, int ldb, long long strideB,
    void* C, int ldc, long long strideC,
    int batchCount,
    float alpha, float beta) noexcept {
#if defined(__linux__) && defined(__CUDACC__)
  if (diff_lt_try_run(
          dev, stream, cublas_ws, cublas_ws_bytes,
          M, N, K, A, lda, strideA, B, ldb, strideB, C, ldc, strideC,
          batchCount, alpha, beta)) {
    return AFM_PF_OK;
  }
#else
  (void)dev; (void)stream; (void)cublas_ws; (void)cublas_ws_bytes;
#endif
  return pf_rm_gemm_nt_bf16_strided_batched(
      h, M, N, K, A, lda, strideA, B, ldb, strideB, C, ldc, strideC, batchCount, alpha, beta);
}

int32_t pf_diff_gemm_nt_bf16_lt(
    cublasHandle_t h, int dev, cudaStream_t stream,
    void* cublas_ws, uint64_t cublas_ws_bytes,
    int M, int N, int K,
    const void* A, int lda, const void* B, int ldb, void* C, int ldc,
    float alpha, float beta) noexcept {
#if defined(__linux__) && defined(__CUDACC__)
  if (diff_lt_try_run(
          dev, stream, cublas_ws, cublas_ws_bytes,
          M, N, K, A, lda, 0LL, B, ldb, 0LL, C, ldc, 0LL,
          1, alpha, beta)) {
    return AFM_PF_OK;
  }
#else
  (void)dev; (void)stream; (void)cublas_ws; (void)cublas_ws_bytes;
#endif
  return pf_rm_gemm_nt_bf16(h, M, N, K, A, lda, B, ldb, C, ldc, alpha, beta);
}

int32_t pf_diff_add_q_bias_inplace_launch(
    void* qkvg_inplace, const float* q_b,
    uint64_t num_tokens, uint32_t HD,
    cudaStream_t stream) noexcept {
  if (num_tokens == 0ULL || HD == 0u || !q_b) return AFM_PF_OK;
  if (!qkvg_inplace) return AFM_PF_ERR_INVALID_ARG;
  add_q_bias_only_kernel<<<grid_256(num_tokens * HD), 256u, 0, stream>>>(
      static_cast<bf*>(qkvg_inplace), q_b, num_tokens, HD);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_adaln_asym_launch(
    const void* a_in, const void* s_cond, void* a_out, void* s_hat_ws,
    const float* s_ln_scale, const void* g_w, const float* g_b, const void* b_w,
    uint64_t num_tokens, uint32_t C_a, uint32_t C_cond,
    uint8_t norm_s_kind, float eps,
    void* tmp_g_ws, void* tmp_b_ws,
    cublasHandle_t h, cudaStream_t stream) noexcept {
  if (num_tokens == 0ULL || C_a == 0u || C_cond == 0u) return AFM_PF_OK;
  const uint8_t eff_norm = (norm_s_kind == AFM_PF_NORM_RMS) ? AFM_PF_NORM_RMS : AFM_PF_NORM_LN;
  int32_t rc = pf_norm_rows_launch(
      a_in, a_out, nullptr, num_tokens, C_a, eff_norm, 0u, 0u, nullptr, nullptr, eps, stream);
  if (rc != AFM_PF_OK) return rc;
  rc = pf_norm_rows_launch(
      s_cond, s_hat_ws, nullptr, num_tokens, C_cond, eff_norm, 1u, 0u, s_ln_scale, nullptr, eps, stream);
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(num_tokens), static_cast<int>(C_a), static_cast<int>(C_cond),
      s_hat_ws, static_cast<int>(C_cond), g_w, static_cast<int>(C_cond),
      tmp_g_ws, static_cast<int>(C_a));
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(num_tokens), static_cast<int>(C_a), static_cast<int>(C_cond),
      s_hat_ws, static_cast<int>(C_cond), b_w, static_cast<int>(C_cond),
      tmp_b_ws, static_cast<int>(C_a));
  if (rc != AFM_PF_OK) return rc;
  adaln_modulate_kernel<<<grid_256(num_tokens * C_a), 256, 0, stream>>>(
      static_cast<bf*>(a_out), static_cast<const bf*>(tmp_g_ws), g_b,
      static_cast<const bf*>(tmp_b_ws), num_tokens, C_a);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_adaln_cond_window_asym_launch(
    const PfDiffCondWindowParams& p,
    uint32_t C_cond,
    uint8_t norm_s_kind,
    const void* s_cond_win,
    const float* s_ln_scale,
    const float* s_ln_scale_2,
    const void* w_gb_stacked,
    const void* w_og_stacked,
    void* s_hat_ws,
    void* out_gb,
    void* out_og,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.W_win == 0u || p.W_win > 16u) return AFM_PF_ERR_INVALID_ARG;
  if (p.mode != AFM_DIFF_COND_3PROJ && p.mode != AFM_DIFF_COND_6PROJ) return AFM_PF_ERR_INVALID_ARG;
  if (p.B == 0u || p.L == 0u || p.C_s == 0u) return AFM_PF_OK;
  const uint32_t cc = (C_cond > 0u) ? C_cond : p.C_s;
  if (!s_cond_win || !w_gb_stacked || !w_og_stacked || !s_hat_ws || !out_gb || !out_og) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(p.eps > 0.0f) || !std::isfinite(p.eps)) return AFM_PF_ERR_INVALID_ARG;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t M = static_cast<uint64_t>(p.W_win) * p.B * p.L;
  const int C = static_cast<int>(p.C_s);
  const int K = static_cast<int>(cc);
  const int Mi = static_cast<int>(M);
  const uint8_t eff_norm = (norm_s_kind == AFM_PF_NORM_RMS) ? AFM_PF_NORM_RMS : AFM_PF_NORM_LN;
  const bool two_sites = (p.mode == AFM_DIFF_COND_6PROJ);
  const bool split_site_norm = two_sites && (s_ln_scale_2 != nullptr) && (s_ln_scale_2 != s_ln_scale);

  int32_t rc = pf_norm_rows_launch(
      s_cond_win, s_hat_ws, nullptr, M, cc, eff_norm, 1u, 0u, s_ln_scale, nullptr, p.eps, stream);
  if (rc != AFM_PF_OK) return rc;

  if (!split_site_norm) {
    const int n_gb = two_sites ? (4 * C) : (2 * C);
    rc = pf_diff_gemm_nt_bf16_lt(
        h, dev, stream, cublas_ws, cublas_ws_bytes,
        Mi, n_gb, K, s_hat_ws, K, w_gb_stacked, K, out_gb, n_gb);
    if (rc != AFM_PF_OK) return rc;
  } else {
    const int n_gb = 4 * C;
    rc = pf_diff_gemm_nt_bf16_lt(
        h, dev, stream, cublas_ws, cublas_ws_bytes,
        Mi, 2 * C, K, s_hat_ws, K, w_gb_stacked, K, out_gb, n_gb);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_norm_rows_launch(
        s_cond_win, s_hat_ws, nullptr, M, cc, eff_norm, 1u, 0u, s_ln_scale_2, nullptr, p.eps, stream);
    if (rc != AFM_PF_OK) return rc;
    const auto* w_gb2 = static_cast<const bf*>(w_gb_stacked) + static_cast<uint64_t>(2 * C) * cc;
    auto* out_gb2 = static_cast<bf*>(out_gb) + 2 * C;
    rc = pf_diff_gemm_nt_bf16_lt(
        h, dev, stream, cublas_ws, cublas_ws_bytes,
        Mi, 2 * C, K, s_hat_ws, K, w_gb2, K, out_gb2, n_gb);
    if (rc != AFM_PF_OK) return rc;
  }

  // AF3 Alg. 26: og_logits MUST be projected from RAW s_cond_win (NEVER LN(s_cond)!).
  const int n_og = two_sites ? (2 * C) : C;
  return pf_diff_gemm_nt_bf16_lt(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, n_og, K, s_cond_win, K, w_og_stacked, K, out_og, n_og);
}

int32_t pf_diff_adaln_cond_direct_asym_launch(
    uint64_t num_tokens,
    uint32_t C_a,
    uint32_t C_cond,
    float eps,
    uint8_t norm_s_kind,
    const void* s_cond,
    const float* s_ln_scale,
    const void* g_w,
    const void* b_w,
    const void* og_w,
    void* s_hat_ws,
    void* g_logits_out,
    void* b_proj_out,
    void* og_logits_out,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (num_tokens == 0ULL || C_a == 0u || C_cond == 0u) return AFM_PF_OK;
  if (!s_cond || !g_w || !b_w || !og_w || !s_hat_ws || !g_logits_out || !b_proj_out || !og_logits_out) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(eps > 0.0f) || !std::isfinite(eps)) return AFM_PF_ERR_INVALID_ARG;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint8_t eff_norm = (norm_s_kind == AFM_PF_NORM_RMS) ? AFM_PF_NORM_RMS : AFM_PF_NORM_LN;
  int32_t rc = pf_norm_rows_launch(
      s_cond, s_hat_ws, nullptr, num_tokens, C_cond,
      eff_norm, 1u, 0u, s_ln_scale, nullptr, eps, stream);
  if (rc != AFM_PF_OK) return rc;

  const int Mi = static_cast<int>(num_tokens);
  const int N = static_cast<int>(C_a);
  const int K = static_cast<int>(C_cond);
  rc = pf_launch_pair_gemm_nt_bf16_rect(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, N, K, num_tokens, C_a, s_hat_ws, g_w, b_w, g_logits_out, b_proj_out);
  if (rc != AFM_PF_OK) return rc;

  // AF3 Alg. 26: og_logits MUST be projected from RAW s_cond (NEVER LN(s_cond)!).
  return pf_diff_gemm_nt_bf16_lt(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, N, K, s_cond, K, og_w, K, og_logits_out, N);
}

int32_t pf_diff_adaln_cond_direct_2site_asym_launch(
    uint64_t num_tokens,
    uint32_t C_a,
    uint32_t C_cond,
    float eps_0,
    float eps_1,
    uint8_t norm_s_kind,
    const void* s_cond,
    const float* s_ln_scale_0,
    const void* g_w_0,
    const void* b_w_0,
    const void* og_w_0,
    const float* s_ln_scale_1,
    const void* g_w_1,
    const void* b_w_1,
    const void* og_w_1,
    void* s_hat_ws,
    void* g_out_0,
    void* b_out_0,
    void* og_out_0,
    void* g_out_1,
    void* b_out_1,
    void* og_out_1,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (num_tokens == 0ULL || C_a == 0u || C_cond == 0u) return AFM_PF_OK;
  if (!s_cond || !g_w_0 || !b_w_0 || !og_w_0 || !g_w_1 || !b_w_1 || !og_w_1 ||
      !s_hat_ws || !g_out_0 || !b_out_0 || !og_out_0 || !g_out_1 || !b_out_1 || !og_out_1) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(eps_0 > 0.0f) || !std::isfinite(eps_0) || !(eps_1 > 0.0f) || !std::isfinite(eps_1)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const int Mi = static_cast<int>(num_tokens);
  const int N = static_cast<int>(C_a);
  const int K = static_cast<int>(C_cond);
  const uint8_t eff_norm = (norm_s_kind == AFM_PF_NORM_RMS) ? AFM_PF_NORM_RMS : AFM_PF_NORM_LN;

  int32_t rc = pf_norm_rows_launch(
      s_cond, s_hat_ws, nullptr, num_tokens, C_cond,
      eff_norm, 1u, 0u, s_ln_scale_0, nullptr, eps_0, stream);
  if (rc != AFM_PF_OK) return rc;
  rc = pf_launch_pair_gemm_nt_bf16_rect(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, N, K, num_tokens, C_a, s_hat_ws, g_w_0, b_w_0, g_out_0, b_out_0);
  if (rc != AFM_PF_OK) return rc;

  if (s_ln_scale_1 != s_ln_scale_0 || eps_1 != eps_0) {
    rc = pf_norm_rows_launch(
        s_cond, s_hat_ws, nullptr, num_tokens, C_cond,
        eff_norm, 1u, 0u, s_ln_scale_1, nullptr, eps_1, stream);
    if (rc != AFM_PF_OK) return rc;
  }
  rc = pf_launch_pair_gemm_nt_bf16_rect(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, N, K, num_tokens, C_a, s_hat_ws, g_w_1, b_w_1, g_out_1, b_out_1);
  if (rc != AFM_PF_OK) return rc;

  // AF3 Alg. 26: BOTH output gates MUST be projected from RAW s_cond (NEVER LN(s_cond)!).
  return pf_launch_pair_gemm_nt_bf16_rect(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, N, K, num_tokens, C_a, s_cond, og_w_0, og_w_1, og_out_0, og_out_1);
}

int32_t pf_diff_adaln_cond_direct_launch(
    uint64_t num_tokens,
    uint32_t C_s,
    float eps,
    const void* s_cond,
    const float* s_ln_scale,
    const void* g_w,
    const void* b_w,
    const void* og_w,
    void* s_hat_ws,
    void* g_logits_out,
    void* b_proj_out,
    void* og_logits_out,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (num_tokens == 0ULL || C_s == 0u) return AFM_PF_OK;
  if (!s_cond || !g_w || !b_w || !og_w || !s_hat_ws || !g_logits_out || !b_proj_out || !og_logits_out) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(eps > 0.0f) || !std::isfinite(eps)) return AFM_PF_ERR_INVALID_ARG;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  int32_t rc = pf_norm_rows_launch(
      s_cond, s_hat_ws, nullptr, num_tokens, C_s,
      AFM_PF_NORM_LN, 1u, 0u, s_ln_scale, nullptr, eps, stream);
  if (rc != AFM_PF_OK) return rc;

  const int Mi = static_cast<int>(num_tokens);
  const int C = static_cast<int>(C_s);
  rc = pf_launch_pair_gemm_nt_bf16(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, C, num_tokens, C_s, s_hat_ws, g_w, b_w, g_logits_out, b_proj_out);
  if (rc != AFM_PF_OK) return rc;

  // AF3 Alg. 26: og_logits MUST be projected from RAW s_cond (NEVER LN(s_cond)!).
  return pf_diff_gemm_nt_bf16_lt(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, C, C, s_cond, C, og_w, C, og_logits_out, C);
}

int32_t pf_diff_adaln_cond_direct_2site_launch(
    uint64_t num_tokens,
    uint32_t C_s,
    float eps_0,
    float eps_1,
    const void* s_cond,
    const float* s_ln_scale_0,
    const void* g_w_0,
    const void* b_w_0,
    const void* og_w_0,
    const float* s_ln_scale_1,
    const void* g_w_1,
    const void* b_w_1,
    const void* og_w_1,
    void* s_hat_ws,
    void* g_out_0,
    void* b_out_0,
    void* og_out_0,
    void* g_out_1,
    void* b_out_1,
    void* og_out_1,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (num_tokens == 0ULL || C_s == 0u) return AFM_PF_OK;
  if (!s_cond || !g_w_0 || !b_w_0 || !og_w_0 || !g_w_1 || !b_w_1 || !og_w_1 ||
      !s_hat_ws || !g_out_0 || !b_out_0 || !og_out_0 || !g_out_1 || !b_out_1 || !og_out_1) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(eps_0 > 0.0f) || !std::isfinite(eps_0) || !(eps_1 > 0.0f) || !std::isfinite(eps_1)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const int Mi = static_cast<int>(num_tokens);
  const int C = static_cast<int>(C_s);

  // Site 0: LN_no_offset(s_cond, s_ln_scale_0, eps_0) -> [g_out_0, b_out_0].
  int32_t rc = pf_norm_rows_launch(
      s_cond, s_hat_ws, nullptr, num_tokens, C_s,
      AFM_PF_NORM_LN, 1u, 0u, s_ln_scale_0, nullptr, eps_0, stream);
  if (rc != AFM_PF_OK) return rc;
  rc = pf_launch_pair_gemm_nt_bf16(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, C, num_tokens, C_s, s_hat_ws, g_w_0, b_w_0, g_out_0, b_out_0);
  if (rc != AFM_PF_OK) return rc;

  // Site 1: NEVER assume the two conditioning LayerNorms share identical learned scales!
  // Only reuse s_hat_ws when both scale pointer AND eps are strictly identical.
  if (s_ln_scale_1 != s_ln_scale_0 || eps_1 != eps_0) {
    rc = pf_norm_rows_launch(
        s_cond, s_hat_ws, nullptr, num_tokens, C_s,
        AFM_PF_NORM_LN, 1u, 0u, s_ln_scale_1, nullptr, eps_1, stream);
    if (rc != AFM_PF_OK) return rc;
  }
  rc = pf_launch_pair_gemm_nt_bf16(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, C, num_tokens, C_s, s_hat_ws, g_w_1, b_w_1, g_out_1, b_out_1);
  if (rc != AFM_PF_OK) return rc;

  // AF3 Alg. 26: BOTH output gates MUST be projected from RAW s_cond (NEVER LN(s_cond)!).
  // Batches both in 1 cublasGemmStridedBatchedEx(batch=2) when og_w_1 > og_w_0 & contiguous out.
  return pf_launch_pair_gemm_nt_bf16(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      Mi, C, num_tokens, C_s, s_cond, og_w_0, og_w_1, og_out_0, og_out_1);
}

static int32_t pf_diff_adaln_norm_modulate_impl(
    const void* a_in,
    const void* g_logits,
    const float* g_b,
    const void* b_proj,
    uint64_t gb_stride,
    void* a_out,
    uint64_t num_tokens,
    uint32_t C,
    float eps,
    uint64_t cond_L,
    uint64_t cond_row_off,
    cudaStream_t stream,
    uint8_t norm_kind = AFM_PF_NORM_LN) noexcept {
  (void)stream;
  if (num_tokens == 0ULL || C == 0u) return AFM_PF_OK;
  if ((C & 7u) != 0u || gb_stride < C || (gb_stride & 7ULL) != 0ULL) return AFM_PF_ERR_INVALID_ARG;
  if (!a_in || !g_logits || !b_proj || !a_out) return AFM_PF_ERR_INVALID_ARG;
  if (!(eps > 0.0f) || !std::isfinite(eps)) return AFM_PF_ERR_INVALID_ARG;
  if (!aligned16(a_in) || !aligned16(g_logits) || !aligned16(b_proj) || !aligned16(a_out)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  const auto* ai = static_cast<const bf*>(a_in);
  const auto* gl = static_cast<const bf*>(g_logits);
  const auto* bp = static_cast<const bf*>(b_proj);
  auto* ao = static_cast<bf*>(a_out);
  const bool bcast = (cond_L > 0ULL) && (cond_L < num_tokens || cond_row_off > 0ULL);
  const bool use_rms = (norm_kind == AFM_PF_NORM_RMS);

  const bool small_m_1w = (num_tokens <= 512ULL);
#define LAUNCH_ADALN_SR_TH(CV, TH, RPC) do { \
  const unsigned g_sr = static_cast<unsigned>((num_tokens + (RPC) - 1ULL) / (RPC)); \
  (void)g_sr; \
  if (use_rms) { \
    if (bcast) { \
      adaln_norm_modulate_single_read_kernel<CV, true, true, TH><<<g_sr, TH, 0, stream>>>( \
          ai, gl, g_b, bp, gb_stride, ao, num_tokens, eps, cond_L, cond_row_off); \
    } else { \
      adaln_norm_modulate_single_read_kernel<CV, false, true, TH><<<g_sr, TH, 0, stream>>>( \
          ai, gl, g_b, bp, gb_stride, ao, num_tokens, eps, 0ULL, 0ULL); \
    } \
  } else if (bcast) { \
    adaln_norm_modulate_single_read_kernel<CV, true, false, TH><<<g_sr, TH, 0, stream>>>( \
        ai, gl, g_b, bp, gb_stride, ao, num_tokens, eps, cond_L, cond_row_off); \
  } else { \
    adaln_norm_modulate_single_read_kernel<CV, false, false, TH><<<g_sr, TH, 0, stream>>>( \
        ai, gl, g_b, bp, gb_stride, ao, num_tokens, eps, 0ULL, 0ULL); \
  } \
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA; \
} while (0)
#define LAUNCH_ADALN_SR(CV, RPC) LAUNCH_ADALN_SR_TH(CV, 128u, RPC)
#define LAUNCH_ADALN_SR_SM(CV) do { \
  if (small_m_1w) { LAUNCH_ADALN_SR_TH(CV, 32u, 1ULL); } \
  else { LAUNCH_ADALN_SR_TH(CV, 128u, 4ULL); } \
} while (0)
  switch (C) {
    case 64u:   LAUNCH_ADALN_SR(64u, 16ULL);
    case 128u:  LAUNCH_ADALN_SR(128u, 8ULL);
    case 256u:  LAUNCH_ADALN_SR_SM(256u);
    case 320u:  LAUNCH_ADALN_SR_SM(320u);
    case 384u:  LAUNCH_ADALN_SR_SM(384u);
    case 448u:  LAUNCH_ADALN_SR_SM(448u);
    case 512u:  LAUNCH_ADALN_SR_SM(512u);
    case 768u:  LAUNCH_ADALN_SR_SM(768u);
    case 1024u: LAUNCH_ADALN_SR_SM(1024u);
    default: break;
  }
#undef LAUNCH_ADALN_SR_SM
#undef LAUNCH_ADALN_SR
#undef LAUNCH_ADALN_SR_TH

  const unsigned norm_grid = static_cast<unsigned>((num_tokens + 3ULL) >> 2);
  if (use_rms) {
    if (bcast) {
      adaln_norm_modulate_vec_kernel<true, true><<<norm_grid, 128u, 0, stream>>>(
          ai, gl, g_b, bp, gb_stride, ao, num_tokens, C, eps, cond_L, cond_row_off);
    } else {
      adaln_norm_modulate_vec_kernel<false, true><<<norm_grid, 128u, 0, stream>>>(
          ai, gl, g_b, bp, gb_stride, ao, num_tokens, C, eps, 0ULL, 0ULL);
    }
  } else if (bcast) {
    adaln_norm_modulate_vec_kernel<true, false><<<norm_grid, 128u, 0, stream>>>(
        ai, gl, g_b, bp, gb_stride, ao, num_tokens, C, eps, cond_L, cond_row_off);
  } else {
    adaln_norm_modulate_vec_kernel<false, false><<<norm_grid, 128u, 0, stream>>>(
        ai, gl, g_b, bp, gb_stride, ao, num_tokens, C, eps, 0ULL, 0ULL);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_adaln_norm_modulate_v3_launch(
    const void* a_in,
    const void* g_logits,
    const float* g_b,
    const void* b_proj,
    uint64_t gb_stride,
    void* a_out,
    uint64_t num_tokens,
    uint32_t C,
    uint8_t norm_kind,
    float eps,
    uint64_t cond_L,
    cudaStream_t stream) noexcept {
  return pf_diff_adaln_norm_modulate_impl(
      a_in, g_logits, g_b, b_proj, gb_stride, a_out,
      num_tokens, C, eps, cond_L, 0ULL, stream, norm_kind);
}

int32_t pf_diff_adaln_norm_modulate_launch(
    const void* a_in,
    const void* g_logits,
    const float* g_b,
    const void* b_proj,
    uint64_t gb_stride,
    void* a_out,
    uint64_t num_tokens,
    uint32_t C,
    float eps,
    cudaStream_t stream) noexcept {
  return pf_diff_adaln_norm_modulate_impl(
      a_in, g_logits, g_b, b_proj, gb_stride, a_out,
      num_tokens, C, eps, 0ULL, 0ULL, stream);
}

int32_t pf_diff_adaln_norm_modulate_v2_launch(
    const void* a_in,
    const void* g_logits,
    const float* g_b,
    const void* b_proj,
    uint64_t gb_stride,
    void* a_out,
    uint64_t num_tokens,
    uint32_t C,
    float eps,
    uint64_t cond_L,
    cudaStream_t stream) noexcept {
  return pf_diff_adaln_norm_modulate_impl(
      a_in, g_logits, g_b, b_proj, gb_stride, a_out,
      num_tokens, C, eps, cond_L, 0ULL, stream);
}

int32_t pf_diff_outproj_gated_res_v2_launch(
    uint64_t num_tokens,
    uint32_t K,
    uint32_t C,
    uint8_t fuse_res,
    const void* x_in,
    const void* w_out,
    const void* a_in,
    const void* og_logits,
    const float* og_b,
    void* a_out,
    void* delta_ws,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    uint64_t cond_L,
    cudaStream_t stream) noexcept {
  if (num_tokens == 0ULL || K == 0u || C == 0u) return AFM_PF_OK;
  if (!x_in || !w_out || !a_in || !a_out) return AFM_PF_ERR_INVALID_ARG;
  const uint32_t sm_count = (fuse_res != 0u) ? pf_cached_sm_count(dev, stream) : 0u;
  if (fuse_res != 0u &&
      try_launch_diff_gemm_epilogue_tc<false, true>(
          static_cast<const bf*>(x_in), static_cast<const bf*>(w_out),
          static_cast<const bf*>(a_in), static_cast<const bf*>(og_logits),
          og_b, static_cast<bf*>(a_out), num_tokens, K, C, sm_count,
          cond_L, 0ULL, stream)) {
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }
  if (!delta_ws) return AFM_PF_ERR_INVALID_ARG;
  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  int32_t rc = pf_diff_gemm_nt_bf16_lt(
      blas.get(), dev, stream, cublas_ws, cublas_ws_bytes,
      static_cast<int>(num_tokens), static_cast<int>(C), static_cast<int>(K),
      x_in, static_cast<int>(K), w_out, static_cast<int>(K), delta_ws, static_cast<int>(C));
  if (rc != AFM_PF_OK) return rc;
  return pf_gated_residual_v2_launch(
      a_in, delta_ws, nullptr, og_logits, og_b, a_out, num_tokens, C, cond_L, stream);
}

int32_t pf_diff_outproj_gated_res_launch(
    uint64_t num_tokens,
    uint32_t K,
    uint32_t C,
    uint8_t fuse_res,
    const void* x_in,
    const void* w_out,
    const void* a_in,
    const void* og_logits,
    const float* og_b,
    void* a_out,
    void* delta_ws,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  return pf_diff_outproj_gated_res_v2_launch(
      num_tokens, K, C, fuse_res, x_in, w_out, a_in, og_logits, og_b,
      a_out, delta_ws, cublas_ws, cublas_ws_bytes, dev, 0ULL, stream);
}

int32_t pf_diff_adaln_swiglu_cublas_v2_launch(
    const PfDiffAdalnSwigluParams& p,
    const void* a_in,
    const void* g_logits,
    const float* g_b,
    const void* b_proj,
    uint64_t gb_stride,
    const void* w_ab,
    const void* w_out,
    const void* og_logits,
    const float* og_b,
    void* a_out,
    void* a_n_ws,
    void* delta_ws,
    void* ab_h_ws,
    uint64_t ab_h_ws_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    uint64_t cond_L,
    cudaStream_t stream) noexcept {
  if (p.num_tokens == 0ULL) return AFM_PF_OK;
  if (p.C == 0u || (p.C & 7u) != 0u || p.H == 0u || (p.H & 7u) != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (gb_stride < p.C || (gb_stride & 7ULL) != 0ULL) return AFM_PF_ERR_INVALID_ARG;
  if (!a_in || !g_logits || !b_proj || !w_ab || !w_out || !a_out || !a_n_ws || !delta_ws || !ab_h_ws) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(p.eps > 0.0f) || !std::isfinite(p.eps)) return AFM_PF_ERR_INVALID_ARG;
  if (!aligned16(a_in) || !aligned16(g_logits) || !aligned16(b_proj) ||
      !aligned16(w_ab) || !aligned16(w_out) || !aligned16(a_out) ||
      !aligned16(a_n_ws) || !aligned16(delta_ws) || !aligned16(ab_h_ws) ||
      (og_logits && !aligned16(og_logits))) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  // Only ab [T_max, 2*H] BF16 is needed (in-place SwiGLU / fused SwiGLU+W_out+OG+Res!).
  const uint64_t row_ab_bytes = static_cast<uint64_t>(p.H) * 4ULL;
  if (ab_h_ws_bytes < pf_align256(row_ab_bytes)) return AFM_PF_ERR_OOM;

  const uint64_t T_cap = std::min<uint64_t>(p.num_tokens, 32768ULL);
  uint64_t T_max = T_cap;
  while (T_max > 1ULL && pf_align256(T_max * row_ab_bytes) > ab_h_ws_bytes) {
    T_max = std::max<uint64_t>(1ULL, std::min<uint64_t>(T_max >> 1, ab_h_ws_bytes / row_ab_bytes));
  }
  auto* ab = static_cast<bf*>(ab_h_ws);

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const bf* eff_og = p.has_og_gate ? static_cast<const bf*>(og_logits) : nullptr;
  const float* eff_og_b = p.has_og_gate ? og_b : nullptr;
  const int C = static_cast<int>(p.C);
  const int H = static_cast<int>(p.H);
  const bool bcast = (cond_L > 0ULL) && (cond_L < p.num_tokens);

  bool fuse_res = true;
  if (p.fuse_res_mode == 1u) {
    fuse_res = true;
  } else if (p.fuse_res_mode == 2u) {
    fuse_res = false;
  } else {
    fuse_res = pf_should_fuse_diff_epilogue_res(p.arch_id, p.seq_len);
  }
  const uint32_t sm_count = fuse_res ? pf_cached_sm_count(dev, stream) : 0u;

  for (uint64_t t0 = 0; t0 < p.num_tokens; t0 += T_max) {
    const uint64_t T = std::min<uint64_t>(T_max, p.num_tokens - t0);
    const bf* ac = static_cast<const bf*>(a_in) + t0 * p.C;
    const bf* gc = bcast ? static_cast<const bf*>(g_logits)
                         : (static_cast<const bf*>(g_logits) + t0 * gb_stride);
    const bf* bc = bcast ? static_cast<const bf*>(b_proj)
                         : (static_cast<const bf*>(b_proj) + t0 * gb_stride);
    const bf* oc = eff_og ? (bcast ? eff_og : (eff_og + t0 * p.C)) : nullptr;
    const uint64_t eff_cond_L = bcast ? cond_L : 0ULL;
    const uint64_t cond_row_off = bcast ? (t0 % cond_L) : 0ULL;
    bf* anc = static_cast<bf*>(a_n_ws) + t0 * p.C;
    bf* dc = static_cast<bf*>(delta_ws) + t0 * p.C;
    bf* aoc = static_cast<bf*>(a_out) + t0 * p.C;

    // 1) Single-read vectorized AdaLN modulation (0 barriers, 1 global read of a_in!).
    int32_t rc = pf_diff_adaln_norm_modulate_impl(
        ac, gc, g_b, bc, gb_stride, anc, T, p.C, p.eps, eff_cond_L, cond_row_off, stream,
        p.norm_s_kind);
    if (rc != AFM_PF_OK) return rc;

    // 2) cuBLASLt up-projection (sm_120a tiles 20/24): ab[T, 2*H] = a_n[T, C] @ w_ab[2*H, C]^T.
    rc = pf_diff_gemm_nt_bf16_lt(
        h, dev, stream, cublas_ws, cublas_ws_bytes,
        static_cast<int>(T), 2 * H, C, anc, C, w_ab, C, ab, 2 * H);
    if (rc != AFM_PF_OK) return rc;

    // 3) Fused SwiGLU + W_out + adaLN-Zero OG gated residual (ZERO h_act/delta HBM round-trips!).
    if (fuse_res &&
        try_launch_diff_gemm_epilogue_tc<true, true>(
            ab, static_cast<const bf*>(w_out), ac, oc, eff_og_b, aoc, T, p.H, p.C, sm_count,
            eff_cond_L, cond_row_off, stream)) {
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      continue;
    }

    // Fallback: vectorized in-place SwiGLU (lda = 2*H, zero h_act buffer!) + cuBLASLt w_out + gated res.
    const uint64_t total_u4 = T * static_cast<uint64_t>(p.H >> 3);
    (void)total_u4;
    swiglu_act_inplace_vec_kernel<<<grid_256(total_u4), 256u, 0, stream>>>(ab, T, p.H);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    rc = pf_diff_gemm_nt_bf16_lt(
        h, dev, stream, cublas_ws, cublas_ws_bytes,
        static_cast<int>(T), C, H, ab, 2 * H, w_out, H, dc, C);
    if (rc != AFM_PF_OK) return rc;

    rc = pf_gated_residual_impl(
        ac, dc, nullptr, oc, eff_og_b, aoc, T, p.C, eff_cond_L, cond_row_off, stream);
    if (rc != AFM_PF_OK) return rc;
  }
  return AFM_PF_OK;
}

int32_t pf_diff_adaln_double_gate_cublas_v2_launch(
    const PfDiffAdalnSwigluParams& p,
    const void* a_in,
    const void* g_logits,
    const float* g_b,
    const void* b_proj,
    uint64_t gb_stride,
    const void* w_ugv,
    const void* w_out,
    const void* og_logits,
    const float* og_b,
    const float* post_ln_s,
    const float* post_ln_b,
    uint8_t has_post_ln,
    void* a_out,
    void* a_n_ws,
    void* delta_ws,
    void* ab_h_ws,
    uint64_t ab_h_ws_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    uint64_t cond_L,
    cudaStream_t stream) noexcept {
  if (p.num_tokens == 0ULL) return AFM_PF_OK;
  if (p.C == 0u || (p.C & 7u) != 0u || p.H == 0u || (p.H & 7u) != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (gb_stride < p.C || (gb_stride & 7ULL) != 0ULL) return AFM_PF_ERR_INVALID_ARG;
  if (!a_in || !g_logits || !b_proj || !w_ugv || !w_out || !a_out || !a_n_ws || !delta_ws || !ab_h_ws) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(p.eps > 0.0f) || !std::isfinite(p.eps)) return AFM_PF_ERR_INVALID_ARG;
  if (!aligned16(a_in) || !aligned16(g_logits) || !aligned16(b_proj) ||
      !aligned16(w_ugv) || !aligned16(w_out) || !aligned16(a_out) ||
      !aligned16(a_n_ws) || !aligned16(delta_ws) || !aligned16(ab_h_ws) ||
      (og_logits && !aligned16(og_logits))) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  const uint64_t row_ugv_bytes = static_cast<uint64_t>(p.H) * 6ULL;  // 3 * H * sizeof(bf16)
  if (ab_h_ws_bytes < pf_align256(row_ugv_bytes)) return AFM_PF_ERR_OOM;

  const uint64_t T_cap = std::min<uint64_t>(p.num_tokens, 32768ULL);
  uint64_t T_max = T_cap;
  while (T_max > 1ULL && pf_align256(T_max * row_ugv_bytes) > ab_h_ws_bytes) {
    T_max = std::max<uint64_t>(1ULL, std::min<uint64_t>(T_max >> 1, ab_h_ws_bytes / row_ugv_bytes));
  }
  auto* ugv = static_cast<bf*>(ab_h_ws);

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const bf* eff_og = p.has_og_gate ? static_cast<const bf*>(og_logits) : nullptr;
  const float* eff_og_b = p.has_og_gate ? og_b : nullptr;
  const int C = static_cast<int>(p.C);
  const int H = static_cast<int>(p.H);
  const bool bcast = (cond_L > 0ULL) && (cond_L < p.num_tokens);

  for (uint64_t t0 = 0; t0 < p.num_tokens; t0 += T_max) {
    const uint64_t T = std::min<uint64_t>(T_max, p.num_tokens - t0);
    const bf* ac = static_cast<const bf*>(a_in) + t0 * p.C;
    const bf* gc = bcast ? static_cast<const bf*>(g_logits)
                         : (static_cast<const bf*>(g_logits) + t0 * gb_stride);
    const bf* bc = bcast ? static_cast<const bf*>(b_proj)
                         : (static_cast<const bf*>(b_proj) + t0 * gb_stride);
    const bf* oc = eff_og ? (bcast ? eff_og : (eff_og + t0 * p.C)) : nullptr;
    const uint64_t eff_cond_L = bcast ? cond_L : 0ULL;
    const uint64_t cond_row_off = bcast ? (t0 % cond_L) : 0ULL;
    bf* anc = static_cast<bf*>(a_n_ws) + t0 * p.C;
    bf* dc = static_cast<bf*>(delta_ws) + t0 * p.C;
    bf* aoc = static_cast<bf*>(a_out) + t0 * p.C;

    // 1) Single-read AdaLN modulation (supports RMS/LN + broadcast cond_L).
    int32_t rc = pf_diff_adaln_norm_modulate_impl(
        ac, gc, g_b, bc, gb_stride, anc, T, p.C, p.eps, eff_cond_L, cond_row_off, stream,
        p.norm_s_kind);
    if (rc != AFM_PF_OK) return rc;

    // 2) Small-M fused double-gate TC (T <= 512) -> compact [T, H], else cuBLASLt [T, 3*H].
    const uint64_t fc = static_cast<uint64_t>(p.H) * p.C;
    const bf* w_ugv_bf = static_cast<const bf*>(w_ugv);
    int32_t up_rc = AFM_PF_ERR_UNSUPPORTED;
    if (T <= static_cast<uint64_t>(kBgSmallMMaxTokens)) {
      up_rc = pf_boltzgen_small_m_gated_swiglu_tc_launch(
          anc, w_ugv_bf, w_ugv_bf + fc, w_ugv_bf + 2ULL * fc,
          ugv, T, p.C, p.H, AFM_PF_SWIGLU_DOUBLE_GATE, stream);
      if (up_rc != AFM_PF_OK && up_rc != AFM_PF_ERR_UNSUPPORTED) return up_rc;
    }

    const bf* act_ptr = ugv;
    int ld_act = H;
    bool try_fused_down = false;
    if (up_rc != AFM_PF_OK) {
      rc = pf_diff_gemm_nt_bf16_lt(
          h, dev, stream, cublas_ws, cublas_ws_bytes,
          static_cast<int>(T), 3 * H, C, anc, C, w_ugv, C, ugv, 3 * H);
      if (rc != AFM_PF_OK) return rc;

      // 3) Check if large-M fused down-projection + gated residual TC kernel qualifies with separate compact [T, H].
      const uint64_t ugv_b = pf_align256(T * row_ugv_bytes);
      const uint64_t compact_b = pf_align256(T * static_cast<uint64_t>(p.H) * 2ULL);
      const bool can_compact =
          !bcast && !has_post_ln && (eff_og != nullptr) &&
          (T >= 768ULL) && ((p.H & 31u) == 0u) && ((p.C & 63u) == 0u) &&
          (ab_h_ws_bytes >= ugv_b + compact_b);
      if (can_compact) {
        bf* b_compact = reinterpret_cast<bf*>(static_cast<uint8_t*>(ab_h_ws) + ugv_b);
        double_gate_act_compact_vec_kernel<<<grid_256(T * static_cast<uint64_t>(p.H >> 3)), 256u, 0, stream>>>(
            ugv, b_compact, T, p.H);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        act_ptr = b_compact;
        ld_act = H;
        try_fused_down = true;
      } else {
        // Vectorized in-place 3-way double gate: u = (silu(g) * u) * v.
        double_gate_act_inplace_vec_kernel<<<grid_256(T * static_cast<uint64_t>(p.H >> 3)), 256u, 0, stream>>>(ugv, T, p.H);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        ld_act = 3 * H;
      }
    } else if (!bcast && !has_post_ln && (eff_og != nullptr)) {
      try_fused_down = true;
    }

    // 4) Fused down-projection + gated residual (when eligible), else cuBLASLt + residual.
    if (try_fused_down) {
      const int32_t down_rc = pf_boltzgen_try_downproj_gated_res_tc_launch(
          act_ptr, w_out, ac, oc, eff_og_b, aoc, T, p.H, p.C, 0u, stream);
      if (down_rc == AFM_PF_OK) continue;
      if (down_rc != AFM_PF_ERR_UNSUPPORTED) return down_rc;
    }

    rc = pf_diff_gemm_nt_bf16_lt(
        h, dev, stream, cublas_ws, cublas_ws_bytes,
        static_cast<int>(T), C, H, act_ptr, ld_act, w_out, H, dc, C);
    if (rc != AFM_PF_OK) return rc;

    // 5) adaLN-Zero gated residual (supports broadcast cond_L).
    rc = pf_gated_residual_impl(
        ac, dc, nullptr, oc, eff_og_b, aoc, T, p.C, eff_cond_L, cond_row_off, stream);
    if (rc != AFM_PF_OK) return rc;

    // 6) Optional post-transition LayerNorm(C) in-place.
    if (has_post_ln != 0u) {
      rc = pf_norm_rows_launch(
          aoc, aoc, nullptr, T, p.C, AFM_PF_NORM_LN,
          post_ln_s ? 1u : 0u, post_ln_b ? 1u : 0u, post_ln_s, post_ln_b, p.eps, stream);
      if (rc != AFM_PF_OK) return rc;
    }
  }
  return AFM_PF_OK;
}

int32_t pf_diff_adaln_swiglu_cublas_launch(
    const PfDiffAdalnSwigluParams& p,
    const void* a_in,
    const void* g_logits,
    const float* g_b,
    const void* b_proj,
    uint64_t gb_stride,
    const void* w_ab,
    const void* w_out,
    const void* og_logits,
    const float* og_b,
    void* a_out,
    void* a_n_ws,
    void* delta_ws,
    void* ab_h_ws,
    uint64_t ab_h_ws_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  return pf_diff_adaln_swiglu_cublas_v2_launch(
      p, a_in, g_logits, g_b, b_proj, gb_stride, w_ab, w_out, og_logits, og_b,
      a_out, a_n_ws, delta_ws, ab_h_ws, ab_h_ws_bytes, cublas_ws, cublas_ws_bytes,
      dev, 0ULL, stream);
}

}  // namespace ariax_formers::pf
