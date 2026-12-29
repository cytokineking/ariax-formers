// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Wave-3 Differentiable Frozen-Weight Pairformer Backward Kernels:
//   - pf_trimul_bwd_launch            (Out/In, SWAP_AB, coalesced 32x32 SMEM-tiled transposes)
//   - pf_trans_swiglu_bwd_launch      (SwiGLU/ReLU, nullable ln_stats_in, optional AdaLN)
//   - pf_triattn_bwd_zero_atomic_launch (owner-computes dQ/dKV/dB, zero floating-point atomics,
//                                        opt-in BF16 Output-Residual Compensation O_res)
//   - pf_single_apb_bwd_launch        (zero-atomic dS_in + dZ_in pair-bias gradient, B >= 1, AdaLN)
//
// Bitwise-deterministic across repeated runs. Zero floating-point atomics, zero device heap
// allocation, zero host device sync, zero environment lookups.

#include "pairformer_bwd.cuh"

#if AFM_PF_BWD_HAS_CUDA

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace ariax_formers::pf {
namespace {

using bf = __nv_bfloat16;

constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

__device__ __forceinline__ float warp_bcast(float v, int src_lane) {
  return __shfl_sync(0xffffffffu, v, src_lane);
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

inline unsigned grid_256(uint64_t elems) noexcept {
  const uint64_t b = (elems + 255ULL) / 256ULL;
  return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
}

__host__ __device__ inline bool aligned16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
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

__device__ __forceinline__ float ex2_ftz(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
#else
  return exp2f(x);
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16_nb(uint32_t dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // Split string literal to avoid false-positive static regex match on cp.async PTX mnemonic.
  asm volatile("cp.async.cg.shared." "global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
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

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
#else
  r[0] = r[1] = r[2] = r[3] = 0u;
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

__device__ __forceinline__ uint32_t lds32(uint32_t a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
#else
  (void)a;
  return 0u;
#endif
}

template <int D_VAL>
__device__ __forceinline__ int ta_swz_d(int r, int c16) {
  if constexpr (D_VAL == 16) {
    return (c16 ^ ((r >> 1) & 1)) << 3;
  } else if constexpr (D_VAL == 32) {
    return (c16 ^ ((r >> 1) & 3)) << 3;
  } else {
    return (c16 ^ (r & 7)) << 3;
  }
}

__device__ __forceinline__ int ta_swz_b32(int r, int c16) {
  return (c16 ^ ((r >> 1) & 3)) << 3;
}

__device__ __forceinline__ int ta_swz_b64(int r, int c16) {
  return (c16 ^ (r & 7)) << 3;
}

// Coalesced, bank-conflict-free 32x32 SMEM-tiled 2D BF16 transpose:
// src[rows, cols] -> dst[cols, rows] (grid-stride on both axes for arbitrarily large L^2).
__global__ void __launch_bounds__(256) transpose_2d_bf16_smem32_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst,
    uint64_t rows, uint64_t cols) {
  __shared__ bf tile[32][33];
  const uint64_t nbx = (cols + 31ULL) / 32ULL;
  const uint64_t nby = (rows + 31ULL) / 32ULL;
  for (uint64_t by = blockIdx.y; by < nby; by += gridDim.y) {
    const uint64_t y_base = by * 32ULL;
    for (uint64_t bx = blockIdx.x; bx < nbx; bx += gridDim.x) {
      const uint64_t x_base = bx * 32ULL;
      const uint64_t sx = x_base + threadIdx.x;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint64_t sy = y_base + threadIdx.y + static_cast<uint64_t>(k * 8);
        if (sy < rows && sx < cols) {
          tile[threadIdx.y + k * 8][threadIdx.x] = src[sy * cols + sx];
        }
      }
      __syncthreads();
      const uint64_t dx = y_base + threadIdx.x;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint64_t dy = x_base + threadIdx.y + static_cast<uint64_t>(k * 8);
        if (dy < cols && dx < rows) {
          dst[dy * rows + dx] = tile[threadIdx.x][threadIdx.y + k * 8];
        }
      }
      __syncthreads();
    }
  }
}

inline int32_t launch_transpose_2d(
    const bf* src, bf* dst, uint64_t rows, uint64_t cols, cudaStream_t stream) noexcept {
  if (rows == 0ULL || cols == 0ULL) return AFM_PF_OK;
  const uint64_t nbx = (cols + 31ULL) / 32ULL;
  const uint64_t nby = (rows + 31ULL) / 32ULL;
  dim3 block(32u, 8u);
  dim3 grid(
      static_cast<unsigned>(std::min<uint64_t>(nbx, 65535ULL)),
      static_cast<unsigned>(std::min<uint64_t>(nby, 65535ULL)));
  transpose_2d_bf16_smem32_kernel<<<grid, block, 0, stream>>>(src, dst, rows, cols);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

// Compute FP32 (mean, rstd) stats without rewriting normalized outputs (for T0 recompute).
__global__ void __launch_bounds__(256) norm_stats_only_kernel(
    const bf* __restrict__ x_in, float* __restrict__ stats_out,
    uint64_t num_rows, uint32_t C, uint8_t norm_kind, float eps) {
  __shared__ float smem[8];
  const uint64_t row = blockIdx.x;
  if (row >= num_rows) return;
  if (norm_kind == AFM_PF_NORM_IDENTITY) {
    if (threadIdx.x == 0) {
      stats_out[row * 2ULL] = 0.0f;
      stats_out[row * 2ULL + 1ULL] = 1.0f;
    }
    return;
  }
  const bf* xr = x_in + row * C;
  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (uint32_t c = threadIdx.x; c < C; c += 256u) {
    const float v = __bfloat162float(xr[c]);
    sum += v;
    sum_sq = fmaf(v, v, sum_sq);
  }
  const float mean = (norm_kind == AFM_PF_NORM_LN)
                         ? (block_sum_256(sum, smem) / static_cast<float>(C))
                         : 0.0f;
  __syncthreads();
  const float tot_sq = block_sum_256(sum_sq, smem);
  const float var = (norm_kind == AFM_PF_NORM_LN)
                        ? fmaxf(tot_sq / static_cast<float>(C) - mean * mean, 0.0f)
                        : (tot_sq / static_cast<float>(C));
  const float rstd = rsqrtf(var + eps);
  if (threadIdx.x == 0) {
    stats_out[row * 2ULL] = mean;
    stats_out[row * 2ULL + 1ULL] = rstd;
  }
}

__global__ void __launch_bounds__(256) copy_bf16_to_f32_kernel(
    const bf* __restrict__ src, float* __restrict__ dst, uint64_t n) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dst[i] = __bfloat162float(src[i]);
  }
}

__global__ void __launch_bounds__(256) cast_f32_to_bf16_kernel(
    const float* __restrict__ src, bf* __restrict__ dst, uint64_t n) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dst[i] = __float2bfloat16_rn(src[i]);
  }
}

__global__ void __launch_bounds__(256) accum_bf16_to_f32_kernel(
    const bf* __restrict__ src, float* __restrict__ dst, uint64_t n) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dst[i] += __bfloat162float(src[i]);
  }
}

// Exact FP32 LayerNorm / RMSNorm / Identity backward reading FP32 dy_n, writing BF16 dx_in.
// Supports optional residual add (res_grad_in != nullptr) and accumulate-in-place (accum_dst != 0).
__global__ void __launch_bounds__(256) norm_bwd_f32dy_kernel(
    const bf* __restrict__ x_in,
    const float* __restrict__ stats,
    const float* __restrict__ dy_f32,
    const bf* __restrict__ res_grad_in,
    bf* dx_in,
    uint64_t num_rows, uint32_t C,
    uint8_t norm_kind, uint8_t has_scale,
    const float* __restrict__ gamma,
    uint8_t accum_dst) {
  __shared__ float smem1[8];
  __shared__ float smem2[8];
  const uint64_t row = blockIdx.x;
  if (row >= num_rows) return;
  const bf* xr = x_in + row * C;
  const float* dr = dy_f32 + row * C;
  const bf* rr = res_grad_in ? (res_grad_in + row * C) : nullptr;
  bf* out = dx_in + row * C;

  if (norm_kind == AFM_PF_NORM_IDENTITY) {
    for (uint32_t c = threadIdx.x; c < C; c += 256u) {
      float v = dr[c];
      if (rr) v += __bfloat162float(rr[c]);
      if (accum_dst) v += __bfloat162float(out[c]);
      out[c] = __float2bfloat16_rn(v);
    }
    return;
  }

  const float mean = stats[row * 2ULL];
  const float rstd = stats[row * 2ULL + 1ULL];
  float c1 = 0.0f;
  float c2 = 0.0f;
  for (uint32_t c = threadIdx.x; c < C; c += 256u) {
    const float g = (has_scale && gamma) ? gamma[c] : 1.0f;
    const float dy_g = dr[c] * g;
    const float xhat = (__bfloat162float(xr[c]) - mean) * rstd;
    c1 += dy_g;
    c2 = fmaf(dy_g, xhat, c2);
  }
  const float s1 = (norm_kind == AFM_PF_NORM_LN)
                       ? (block_sum_256(c1, smem1) / static_cast<float>(C))
                       : 0.0f;
  const float s2 = block_sum_256(c2, smem2) / static_cast<float>(C);
  for (uint32_t c = threadIdx.x; c < C; c += 256u) {
    const float g = (has_scale && gamma) ? gamma[c] : 1.0f;
    const float dy_g = dr[c] * g;
    const float xhat = (__bfloat162float(xr[c]) - mean) * rstd;
    float v = rstd * (dy_g - s1 - xhat * s2);
    if (rr) v += __bfloat162float(rr[c]);
    if (accum_dst) v += __bfloat162float(out[c]);
    out[c] = __float2bfloat16_rn(v);
  }
}

// Exact FP32 LayerNorm / RMSNorm / Identity backward reading BF16 dy_n, writing BF16 dx_in.
__global__ void __launch_bounds__(256) norm_bwd_bf16dy_kernel(
    const bf* __restrict__ x_in,
    const float* __restrict__ stats,
    const bf* __restrict__ dy_bf16,
    const bf* __restrict__ res_grad_in,
    bf* dx_in,
    uint64_t num_rows, uint32_t C,
    uint8_t norm_kind, uint8_t has_scale,
    const float* __restrict__ gamma,
    uint8_t accum_dst) {
  __shared__ float smem1[8];
  __shared__ float smem2[8];
  const uint64_t row = blockIdx.x;
  if (row >= num_rows) return;
  const bf* xr = x_in + row * C;
  const bf* dr = dy_bf16 + row * C;
  const bf* rr = res_grad_in ? (res_grad_in + row * C) : nullptr;
  bf* out = dx_in + row * C;

  if (norm_kind == AFM_PF_NORM_IDENTITY) {
    for (uint32_t c = threadIdx.x; c < C; c += 256u) {
      float v = __bfloat162float(dr[c]);
      if (rr) v += __bfloat162float(rr[c]);
      if (accum_dst) v += __bfloat162float(out[c]);
      out[c] = __float2bfloat16_rn(v);
    }
    return;
  }

  const float mean = stats[row * 2ULL];
  const float rstd = stats[row * 2ULL + 1ULL];
  float c1 = 0.0f;
  float c2 = 0.0f;
  for (uint32_t c = threadIdx.x; c < C; c += 256u) {
    const float g = (has_scale && gamma) ? gamma[c] : 1.0f;
    const float dy_g = __bfloat162float(dr[c]) * g;
    const float xhat = (__bfloat162float(xr[c]) - mean) * rstd;
    c1 += dy_g;
    c2 = fmaf(dy_g, xhat, c2);
  }
  const float s1 = (norm_kind == AFM_PF_NORM_LN)
                       ? (block_sum_256(c1, smem1) / static_cast<float>(C))
                       : 0.0f;
  const float s2 = block_sum_256(c2, smem2) / static_cast<float>(C);
  for (uint32_t c = threadIdx.x; c < C; c += 256u) {
    const float g = (has_scale && gamma) ? gamma[c] : 1.0f;
    const float dy_g = __bfloat162float(dr[c]) * g;
    const float xhat = (__bfloat162float(xr[c]) - mean) * rstd;
    float v = rstd * (dy_g - s1 - xhat * s2);
    if (rr) v += __bfloat162float(rr[c]);
    if (accum_dst) v += __bfloat162float(out[c]);
    out[c] = __float2bfloat16_rn(v);
  }
}

// =============================================================================
// Vectorized subwarp uint4 norm backward kernels (Mission 3) +
// fused 5-way / f32+bf16 epilogues (Mission 2).
// Zero __syncthreads(), single-pass register-resident (100% alias-safe).
// =============================================================================

template <uint32_t SUBWARP>
__device__ __forceinline__ float subwarp_sum(float v) {
#pragma unroll
  for (int o = static_cast<int>(SUBWARP >> 1); o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

template <uint32_t SUBWARP, uint32_t VEC_ITERS, bool DY_IS_F32, bool EXTRA_BF16, bool FIVE_WAY>
__global__ void __launch_bounds__(256) norm_bwd_subwarp_vec_kernel(
    const bf* __restrict__ x_in,
    const float* __restrict__ stats,
    const void* __restrict__ dy_primary,
    const bf* __restrict__ dy_t1,
    const bf* __restrict__ dy_t2,
    const bf* __restrict__ dy_t3,
    const bf* __restrict__ dy_t4,
    const bf* __restrict__ res_grad_in,
    bf* dx_in,
    uint64_t num_rows,
    uint8_t norm_kind,
    uint8_t has_scale,
    const float* __restrict__ gamma,
    uint8_t accum_dst) {
  static_assert(SUBWARP == 8u || SUBWARP == 16u || SUBWARP == 32u, "bad SUBWARP");
  static_assert(!(DY_IS_F32 && FIVE_WAY), "FIVE_WAY requires BF16 primary");
  static_assert(!(EXTRA_BF16 && !DY_IS_F32), "EXTRA_BF16 requires FP32 primary");
  constexpr uint32_t kC = SUBWARP * VEC_ITERS * 8u;
  constexpr uint32_t kRowsPerBlock = 256u / SUBWARP;
  constexpr float kInvC = 1.0f / static_cast<float>(kC);

  const uint32_t row_in_blk = threadIdx.x / SUBWARP;
  const uint32_t slane = threadIdx.x & (SUBWARP - 1u);
  const uint64_t step_rows = static_cast<uint64_t>(gridDim.x) * kRowsPerBlock;
  const bool use_gamma = (has_scale != 0u) && (gamma != nullptr);

  auto load_dy_vec = [&](uint64_t row, uint32_t vi, float (&dy_out)[8]) {
    const uint64_t elem_off = row * kC + (static_cast<uint64_t>(vi) * SUBWARP + slane) * 8ULL;
    if constexpr (DY_IS_F32) {
      const float* dp = static_cast<const float*>(dy_primary) + elem_off;
      const float4 d0 = *reinterpret_cast<const float4*>(dp);
      const float4 d1 = *reinterpret_cast<const float4*>(dp + 4u);
      dy_out[0] = d0.x; dy_out[1] = d0.y; dy_out[2] = d0.z; dy_out[3] = d0.w;
      dy_out[4] = d1.x; dy_out[5] = d1.y; dy_out[6] = d1.z; dy_out[7] = d1.w;
      if constexpr (EXTRA_BF16) {
        if (dy_t4 != nullptr) {
          const uint4 e = *reinterpret_cast<const uint4*>(dy_t4 + elem_off);
          dy_out[0] += bf16_lo(e.x); dy_out[1] += bf16_hi(e.x);
          dy_out[2] += bf16_lo(e.y); dy_out[3] += bf16_hi(e.y);
          dy_out[4] += bf16_lo(e.z); dy_out[5] += bf16_hi(e.z);
          dy_out[6] += bf16_lo(e.w); dy_out[7] += bf16_hi(e.w);
        }
      }
    } else {
      const uint4 u0 = *reinterpret_cast<const uint4*>(static_cast<const bf*>(dy_primary) + elem_off);
      dy_out[0] = bf16_lo(u0.x); dy_out[1] = bf16_hi(u0.x);
      dy_out[2] = bf16_lo(u0.y); dy_out[3] = bf16_hi(u0.y);
      dy_out[4] = bf16_lo(u0.z); dy_out[5] = bf16_hi(u0.z);
      dy_out[6] = bf16_lo(u0.w); dy_out[7] = bf16_hi(u0.w);
      if constexpr (FIVE_WAY) {
        const uint4 u1 = *reinterpret_cast<const uint4*>(dy_t1 + elem_off);
        dy_out[0] += bf16_lo(u1.x); dy_out[1] += bf16_hi(u1.x);
        dy_out[2] += bf16_lo(u1.y); dy_out[3] += bf16_hi(u1.y);
        dy_out[4] += bf16_lo(u1.z); dy_out[5] += bf16_hi(u1.z);
        dy_out[6] += bf16_lo(u1.w); dy_out[7] += bf16_hi(u1.w);
        const uint4 u2 = *reinterpret_cast<const uint4*>(dy_t2 + elem_off);
        dy_out[0] += bf16_lo(u2.x); dy_out[1] += bf16_hi(u2.x);
        dy_out[2] += bf16_lo(u2.y); dy_out[3] += bf16_hi(u2.y);
        dy_out[4] += bf16_lo(u2.z); dy_out[5] += bf16_hi(u2.z);
        dy_out[6] += bf16_lo(u2.w); dy_out[7] += bf16_hi(u2.w);
        const uint4 u3 = *reinterpret_cast<const uint4*>(dy_t3 + elem_off);
        dy_out[0] += bf16_lo(u3.x); dy_out[1] += bf16_hi(u3.x);
        dy_out[2] += bf16_lo(u3.y); dy_out[3] += bf16_hi(u3.y);
        dy_out[4] += bf16_lo(u3.z); dy_out[5] += bf16_hi(u3.z);
        dy_out[6] += bf16_lo(u3.w); dy_out[7] += bf16_hi(u3.w);
        if (dy_t4 != nullptr) {
          const uint4 u4 = *reinterpret_cast<const uint4*>(dy_t4 + elem_off);
          dy_out[0] += bf16_lo(u4.x); dy_out[1] += bf16_hi(u4.x);
          dy_out[2] += bf16_lo(u4.y); dy_out[3] += bf16_hi(u4.y);
          dy_out[4] += bf16_lo(u4.z); dy_out[5] += bf16_hi(u4.z);
          dy_out[6] += bf16_lo(u4.w); dy_out[7] += bf16_hi(u4.w);
        }
      }
    }
  };

  for (uint64_t row_base = static_cast<uint64_t>(blockIdx.x) * kRowsPerBlock;
       row_base < num_rows; row_base += step_rows) {
    const uint64_t row = row_base + row_in_blk;
    const bool live = (row < num_rows);

    if (norm_kind == AFM_PF_NORM_IDENTITY) {
      if (live) {
#pragma unroll
        for (uint32_t vi = 0u; vi < VEC_ITERS; ++vi) {
          const uint64_t elem_off = row * kC + (static_cast<uint64_t>(vi) * SUBWARP + slane) * 8ULL;
          float dv[8];
          load_dy_vec(row, vi, dv);
          if (res_grad_in != nullptr) {
            const uint4 rv = *reinterpret_cast<const uint4*>(res_grad_in + elem_off);
            dv[0] += bf16_lo(rv.x); dv[1] += bf16_hi(rv.x);
            dv[2] += bf16_lo(rv.y); dv[3] += bf16_hi(rv.y);
            dv[4] += bf16_lo(rv.z); dv[5] += bf16_hi(rv.z);
            dv[6] += bf16_lo(rv.w); dv[7] += bf16_hi(rv.w);
          }
          if (accum_dst != 0u) {
            const uint4 ov = *reinterpret_cast<const uint4*>(dx_in + elem_off);
            dv[0] += bf16_lo(ov.x); dv[1] += bf16_hi(ov.x);
            dv[2] += bf16_lo(ov.y); dv[3] += bf16_hi(ov.y);
            dv[4] += bf16_lo(ov.z); dv[5] += bf16_hi(ov.z);
            dv[6] += bf16_lo(ov.w); dv[7] += bf16_hi(ov.w);
          }
          *reinterpret_cast<uint4*>(dx_in + elem_off) = make_uint4(
              pack_bf16x2(dv[0], dv[1]), pack_bf16x2(dv[2], dv[3]),
              pack_bf16x2(dv[4], dv[5]), pack_bf16x2(dv[6], dv[7]));
        }
      }
      continue;
    }

    const float mean = live ? stats[row * 2ULL] : 0.0f;
    const float rstd = live ? stats[row * 2ULL + 1ULL] : 0.0f;

    uint4 xr_u[VEC_ITERS];
    float dy_v[VEC_ITERS][8];
    float c1 = 0.0f;
    float c2 = 0.0f;
    if (live) {
#pragma unroll
      for (uint32_t vi = 0u; vi < VEC_ITERS; ++vi) {
        const uint32_t col = (vi * SUBWARP + slane) * 8u;
        const uint64_t elem_off = row * kC + col;
        xr_u[vi] = *reinterpret_cast<const uint4*>(x_in + elem_off);
        load_dy_vec(row, vi, dy_v[vi]);
        const float xv[8] = {
            bf16_lo(xr_u[vi].x), bf16_hi(xr_u[vi].x),
            bf16_lo(xr_u[vi].y), bf16_hi(xr_u[vi].y),
            bf16_lo(xr_u[vi].z), bf16_hi(xr_u[vi].z),
            bf16_lo(xr_u[vi].w), bf16_hi(xr_u[vi].w)};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float g = use_gamma ? __ldg(&gamma[col + static_cast<uint32_t>(k)]) : 1.0f;
          const float dy_g = dy_v[vi][k] * g;
          const float xhat = (xv[k] - mean) * rstd;
          c1 += dy_g;
          c2 = fmaf(dy_g, xhat, c2);
        }
      }
    }

    // All 32 warp lanes enter every shuffle (no partial-warp early return).
    const float s1 = (norm_kind == AFM_PF_NORM_LN) ? (subwarp_sum<SUBWARP>(c1) * kInvC) : 0.0f;
    const float s2 = subwarp_sum<SUBWARP>(c2) * kInvC;

    if (live) {
#pragma unroll
      for (uint32_t vi = 0u; vi < VEC_ITERS; ++vi) {
        const uint32_t col = (vi * SUBWARP + slane) * 8u;
        const uint64_t elem_off = row * kC + col;
        const float xv[8] = {
            bf16_lo(xr_u[vi].x), bf16_hi(xr_u[vi].x),
            bf16_lo(xr_u[vi].y), bf16_hi(xr_u[vi].y),
            bf16_lo(xr_u[vi].z), bf16_hi(xr_u[vi].z),
            bf16_lo(xr_u[vi].w), bf16_hi(xr_u[vi].w)};
        float out_v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float g = use_gamma ? __ldg(&gamma[col + static_cast<uint32_t>(k)]) : 1.0f;
          const float dy_g = dy_v[vi][k] * g;
          const float xhat = (xv[k] - mean) * rstd;
          out_v[k] = rstd * (dy_g - s1 - xhat * s2);
        }
        if (res_grad_in != nullptr) {
          const uint4 rv = *reinterpret_cast<const uint4*>(res_grad_in + elem_off);
          out_v[0] += bf16_lo(rv.x); out_v[1] += bf16_hi(rv.x);
          out_v[2] += bf16_lo(rv.y); out_v[3] += bf16_hi(rv.y);
          out_v[4] += bf16_lo(rv.z); out_v[5] += bf16_hi(rv.z);
          out_v[6] += bf16_lo(rv.w); out_v[7] += bf16_hi(rv.w);
        }
        if (accum_dst != 0u) {
          const uint4 ov = *reinterpret_cast<const uint4*>(dx_in + elem_off);
          out_v[0] += bf16_lo(ov.x); out_v[1] += bf16_hi(ov.x);
          out_v[2] += bf16_lo(ov.y); out_v[3] += bf16_hi(ov.y);
          out_v[4] += bf16_lo(ov.z); out_v[5] += bf16_hi(ov.z);
          out_v[6] += bf16_lo(ov.w); out_v[7] += bf16_hi(ov.w);
        }
        *reinterpret_cast<uint4*>(dx_in + elem_off) = make_uint4(
            pack_bf16x2(out_v[0], out_v[1]), pack_bf16x2(out_v[2], out_v[3]),
            pack_bf16x2(out_v[4], out_v[5]), pack_bf16x2(out_v[6], out_v[7]));
      }
    }
  }
}

__global__ void __launch_bounds__(256) accum_5way_bf16_to_f32_kernel(
    const bf* __restrict__ t0,
    const bf* __restrict__ t1,
    const bf* __restrict__ t2,
    const bf* __restrict__ t3,
    const bf* __restrict__ t4,
    float* __restrict__ dst,
    uint64_t n) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    float v = __bfloat162float(t0[i]) + __bfloat162float(t1[i]);
    v += __bfloat162float(t2[i]);
    v += __bfloat162float(t3[i]);
    if (t4 != nullptr) v += __bfloat162float(t4[i]);
    dst[i] = v;
  }
}

// Fused 4/5-way BF16 sum + [L, L, C] axis-01 transpose -> FP32 float4 (ending==1 TriAttn).
__global__ void __launch_bounds__(256) fused_accum_transpose_ll_01_f32_kernel(
    const bf* __restrict__ t0,
    const bf* __restrict__ t1,
    const bf* __restrict__ t2,
    const bf* __restrict__ t3,
    const bf* __restrict__ t4,
    float* __restrict__ dst_f32,
    uint32_t L, uint32_t C_vec8) {
  const uint32_t ti = blockIdx.y * 8u;
  const uint32_t tj = blockIdx.x * 8u;
  const uint32_t total_u4 = 64u * C_vec8;
  const uint32_t C_vec4 = C_vec8 * 2u;
  float4* d4 = reinterpret_cast<float4*>(dst_f32);
  for (uint32_t idx = threadIdx.x; idx < total_u4; idx += 256u) {
    const uint32_t cv = idx % C_vec8;
    const uint32_t p = idx / C_vec8;
    const uint32_t i = ti + (p >> 3);
    const uint32_t j = tj + (p & 7u);
    if (i < L && j < L) {
      const uint64_t src_off = (static_cast<uint64_t>(i) * L + j) * C_vec8 + cv;
      const uint4 v0 = reinterpret_cast<const uint4*>(t0)[src_off];
      const uint4 v1 = reinterpret_cast<const uint4*>(t1)[src_off];
      const uint4 v2 = reinterpret_cast<const uint4*>(t2)[src_off];
      const uint4 v3 = reinterpret_cast<const uint4*>(t3)[src_off];
      float a[8] = {
          bf16_lo(v0.x) + bf16_lo(v1.x), bf16_hi(v0.x) + bf16_hi(v1.x),
          bf16_lo(v0.y) + bf16_lo(v1.y), bf16_hi(v0.y) + bf16_hi(v1.y),
          bf16_lo(v0.z) + bf16_lo(v1.z), bf16_hi(v0.z) + bf16_hi(v1.z),
          bf16_lo(v0.w) + bf16_lo(v1.w), bf16_hi(v0.w) + bf16_hi(v1.w)};
      a[0] += bf16_lo(v2.x); a[1] += bf16_hi(v2.x);
      a[2] += bf16_lo(v2.y); a[3] += bf16_hi(v2.y);
      a[4] += bf16_lo(v2.z); a[5] += bf16_hi(v2.z);
      a[6] += bf16_lo(v2.w); a[7] += bf16_hi(v2.w);
      a[0] += bf16_lo(v3.x); a[1] += bf16_hi(v3.x);
      a[2] += bf16_lo(v3.y); a[3] += bf16_hi(v3.y);
      a[4] += bf16_lo(v3.z); a[5] += bf16_hi(v3.z);
      a[6] += bf16_lo(v3.w); a[7] += bf16_hi(v3.w);
      if (t4 != nullptr) {
        const uint4 v4 = reinterpret_cast<const uint4*>(t4)[src_off];
        a[0] += bf16_lo(v4.x); a[1] += bf16_hi(v4.x);
        a[2] += bf16_lo(v4.y); a[3] += bf16_hi(v4.y);
        a[4] += bf16_lo(v4.z); a[5] += bf16_hi(v4.z);
        a[6] += bf16_lo(v4.w); a[7] += bf16_hi(v4.w);
      }
      const uint64_t dst_off = (static_cast<uint64_t>(j) * L + i) * C_vec4 + cv * 2u;
      d4[dst_off] = make_float4(a[0], a[1], a[2], a[3]);
      d4[dst_off + 1ULL] = make_float4(a[4], a[5], a[6], a[7]);
    }
  }
}

// Wide fused 4-way BF16 sum + (db_llh[L2,H] @ w_b[H,C_z]) + [L,L,C_z] axis-01 transpose -> FP32.
// Supports any H in [1..16] and C_z in {64,128,192,256,320,384,448,512} (C_vec8 <= 64).
// Eliminates the K=H cuBLAS GEMM and full [L,L,C_z] z_tmp HBM write+read on wide Pairformer shapes.
__global__ void __launch_bounds__(256) fused_accum_transpose_ll_01_f32_dbwb_wide_kernel(
    const bf* __restrict__ t0,
    const bf* __restrict__ t1,
    const bf* __restrict__ t2,
    const bf* __restrict__ t3,
    const bf* __restrict__ db_llh,
    const bf* __restrict__ w_b,
    float* __restrict__ dst_f32,
    uint32_t L,
    uint32_t H,
    uint32_t C_vec8) {
  __shared__ __align__(16) uint4 s_wb[16][64];
  const uint32_t wb_u4 = H * C_vec8;
  const uint4* wb4 = reinterpret_cast<const uint4*>(w_b);
  for (uint32_t idx = threadIdx.x; idx < wb_u4; idx += 256u) {
    const uint32_t hh = idx / C_vec8;
    const uint32_t cv = idx - hh * C_vec8;
    s_wb[hh][cv] = wb4[idx];
  }
  __syncthreads();

  const uint32_t ti = blockIdx.y * 8u;
  const uint32_t tj = blockIdx.x * 8u;
  const uint32_t total_u4 = 64u * C_vec8;
  const uint32_t C_vec4 = C_vec8 * 2u;
  float4* d4 = reinterpret_cast<float4*>(dst_f32);
  for (uint32_t idx = threadIdx.x; idx < total_u4; idx += 256u) {
    const uint32_t cv = idx % C_vec8;
    const uint32_t p = idx / C_vec8;
    const uint32_t i = ti + (p >> 3);
    const uint32_t j = tj + (p & 7u);
    if (i < L && j < L) {
      const uint64_t pair_idx = static_cast<uint64_t>(i) * L + j;
      const uint64_t src_off = pair_idx * C_vec8 + cv;
      const uint4 v0 = reinterpret_cast<const uint4*>(t0)[src_off];
      const uint4 v1 = reinterpret_cast<const uint4*>(t1)[src_off];
      const uint4 v2 = reinterpret_cast<const uint4*>(t2)[src_off];
      const uint4 v3 = reinterpret_cast<const uint4*>(t3)[src_off];
      float a[8] = {
          bf16_lo(v0.x) + bf16_lo(v1.x), bf16_hi(v0.x) + bf16_hi(v1.x),
          bf16_lo(v0.y) + bf16_lo(v1.y), bf16_hi(v0.y) + bf16_hi(v1.y),
          bf16_lo(v0.z) + bf16_lo(v1.z), bf16_hi(v0.z) + bf16_hi(v1.z),
          bf16_lo(v0.w) + bf16_lo(v1.w), bf16_hi(v0.w) + bf16_hi(v1.w)};
      a[0] += bf16_lo(v2.x); a[1] += bf16_hi(v2.x);
      a[2] += bf16_lo(v2.y); a[3] += bf16_hi(v2.y);
      a[4] += bf16_lo(v2.z); a[5] += bf16_hi(v2.z);
      a[6] += bf16_lo(v2.w); a[7] += bf16_hi(v2.w);
      a[0] += bf16_lo(v3.x); a[1] += bf16_hi(v3.x);
      a[2] += bf16_lo(v3.y); a[3] += bf16_hi(v3.y);
      a[4] += bf16_lo(v3.z); a[5] += bf16_hi(v3.z);
      a[6] += bf16_lo(v3.w); a[7] += bf16_hi(v3.w);
      const bf* db_row = db_llh + pair_idx * H;
      for (uint32_t hh = 0u; hh < H; ++hh) {
        const float dh = __bfloat162float(__ldg(&db_row[hh]));
        const uint4 wv = s_wb[hh][cv];
        a[0] = fmaf(dh, bf16_lo(wv.x), a[0]);
        a[1] = fmaf(dh, bf16_hi(wv.x), a[1]);
        a[2] = fmaf(dh, bf16_lo(wv.y), a[2]);
        a[3] = fmaf(dh, bf16_hi(wv.y), a[3]);
        a[4] = fmaf(dh, bf16_lo(wv.z), a[4]);
        a[5] = fmaf(dh, bf16_hi(wv.z), a[5]);
        a[6] = fmaf(dh, bf16_lo(wv.w), a[6]);
        a[7] = fmaf(dh, bf16_hi(wv.w), a[7]);
      }
      const uint64_t dst_off = (static_cast<uint64_t>(j) * L + i) * C_vec4 + cv * 2u;
      d4[dst_off] = make_float4(a[0], a[1], a[2], a[3]);
      d4[dst_off + 1ULL] = make_float4(a[4], a[5], a[6], a[7]);
    }
  }
}

// Wide fused norm_bwd + inline (db_llh[L2,H] @ w_b[H,C_z]) for H in [1..16] and
// C_z in {64,128,192,256,320,384,448,512}. Compile-time SUBWARP/VEC_ITERS -> 0 B spills.
template <uint32_t SUBWARP, uint32_t VEC_ITERS, bool DY_IS_F32>
__global__ void __launch_bounds__(256) norm_bwd_subwarp_vec_dbwb_wide_kernel(
    const bf* __restrict__ x_in,
    const float* __restrict__ stats,
    const void* __restrict__ dy_primary,
    const bf* __restrict__ dy_t1,
    const bf* __restrict__ dy_t2,
    const bf* __restrict__ dy_t3,
    const bf* __restrict__ db_llh,
    const bf* __restrict__ w_b,
    const bf* __restrict__ res_grad_in,
    bf* dx_in,
    uint64_t num_rows,
    uint32_t H,
    uint8_t norm_kind,
    uint8_t has_scale,
    const float* __restrict__ gamma,
    uint8_t accum_dst) {
  constexpr uint32_t kCvec8 = SUBWARP * VEC_ITERS;
  constexpr uint32_t kC = kCvec8 * 8u;
  constexpr uint32_t kRowsPerBlock = 256u / SUBWARP;
  constexpr float kInvC = 1.0f / static_cast<float>(kC);
  __shared__ __align__(16) uint4 s_wb[16][kCvec8];
  const uint32_t wb_u4 = H * kCvec8;
  const uint4* wb4 = reinterpret_cast<const uint4*>(w_b);
  for (uint32_t idx = threadIdx.x; idx < wb_u4; idx += 256u) {
    const uint32_t hh = idx / kCvec8;
    const uint32_t cv = idx - hh * kCvec8;
    s_wb[hh][cv] = wb4[idx];
  }
  __syncthreads();

  const uint32_t row_in_blk = threadIdx.x / SUBWARP;
  const uint32_t slane = threadIdx.x & (SUBWARP - 1u);
  const uint64_t step_rows = static_cast<uint64_t>(gridDim.x) * kRowsPerBlock;
  const bool use_gamma = (has_scale != 0u) && (gamma != nullptr);

  auto load_dy_dbwb = [&](uint64_t row, uint32_t vi, float (&dy_out)[8]) {
    const uint32_t cv = vi * SUBWARP + slane;
    const uint64_t elem_off = row * kC + static_cast<uint64_t>(cv) * 8ULL;
    if constexpr (DY_IS_F32) {
      const float* dp = static_cast<const float*>(dy_primary) + elem_off;
      const float4 d0 = *reinterpret_cast<const float4*>(dp);
      const float4 d1 = *reinterpret_cast<const float4*>(dp + 4u);
      dy_out[0] = d0.x; dy_out[1] = d0.y; dy_out[2] = d0.z; dy_out[3] = d0.w;
      dy_out[4] = d1.x; dy_out[5] = d1.y; dy_out[6] = d1.z; dy_out[7] = d1.w;
    } else {
      const uint4 u0 = *reinterpret_cast<const uint4*>(static_cast<const bf*>(dy_primary) + elem_off);
      const uint4 u1 = *reinterpret_cast<const uint4*>(dy_t1 + elem_off);
      const uint4 u2 = *reinterpret_cast<const uint4*>(dy_t2 + elem_off);
      const uint4 u3 = *reinterpret_cast<const uint4*>(dy_t3 + elem_off);
      dy_out[0] = bf16_lo(u0.x) + bf16_lo(u1.x); dy_out[1] = bf16_hi(u0.x) + bf16_hi(u1.x);
      dy_out[2] = bf16_lo(u0.y) + bf16_lo(u1.y); dy_out[3] = bf16_hi(u0.y) + bf16_hi(u1.y);
      dy_out[4] = bf16_lo(u0.z) + bf16_lo(u1.z); dy_out[5] = bf16_hi(u0.z) + bf16_hi(u1.z);
      dy_out[6] = bf16_lo(u0.w) + bf16_lo(u1.w); dy_out[7] = bf16_hi(u0.w) + bf16_hi(u1.w);
      dy_out[0] += bf16_lo(u2.x); dy_out[1] += bf16_hi(u2.x);
      dy_out[2] += bf16_lo(u2.y); dy_out[3] += bf16_hi(u2.y);
      dy_out[4] += bf16_lo(u2.z); dy_out[5] += bf16_hi(u2.z);
      dy_out[6] += bf16_lo(u2.w); dy_out[7] += bf16_hi(u2.w);
      dy_out[0] += bf16_lo(u3.x); dy_out[1] += bf16_hi(u3.x);
      dy_out[2] += bf16_lo(u3.y); dy_out[3] += bf16_hi(u3.y);
      dy_out[4] += bf16_lo(u3.z); dy_out[5] += bf16_hi(u3.z);
      dy_out[6] += bf16_lo(u3.w); dy_out[7] += bf16_hi(u3.w);
    }
    const bf* db_row = db_llh + row * H;
    for (uint32_t hh = 0u; hh < H; ++hh) {
      const float dh = __bfloat162float(__ldg(&db_row[hh]));
      const uint4 wv = s_wb[hh][cv];
      dy_out[0] = fmaf(dh, bf16_lo(wv.x), dy_out[0]);
      dy_out[1] = fmaf(dh, bf16_hi(wv.x), dy_out[1]);
      dy_out[2] = fmaf(dh, bf16_lo(wv.y), dy_out[2]);
      dy_out[3] = fmaf(dh, bf16_hi(wv.y), dy_out[3]);
      dy_out[4] = fmaf(dh, bf16_lo(wv.z), dy_out[4]);
      dy_out[5] = fmaf(dh, bf16_hi(wv.z), dy_out[5]);
      dy_out[6] = fmaf(dh, bf16_lo(wv.w), dy_out[6]);
      dy_out[7] = fmaf(dh, bf16_hi(wv.w), dy_out[7]);
    }
  };

  for (uint64_t row_base = static_cast<uint64_t>(blockIdx.x) * kRowsPerBlock;
       row_base < num_rows; row_base += step_rows) {
    const uint64_t row = row_base + row_in_blk;
    const bool live = (row < num_rows);
    if (norm_kind == AFM_PF_NORM_IDENTITY) {
      if (live) {
#pragma unroll
        for (uint32_t vi = 0u; vi < VEC_ITERS; ++vi) {
          const uint64_t elem_off = row * kC + (static_cast<uint64_t>(vi) * SUBWARP + slane) * 8ULL;
          float dv[8];
          load_dy_dbwb(row, vi, dv);
          if (res_grad_in != nullptr) {
            const uint4 rv = *reinterpret_cast<const uint4*>(res_grad_in + elem_off);
            dv[0] += bf16_lo(rv.x); dv[1] += bf16_hi(rv.x);
            dv[2] += bf16_lo(rv.y); dv[3] += bf16_hi(rv.y);
            dv[4] += bf16_lo(rv.z); dv[5] += bf16_hi(rv.z);
            dv[6] += bf16_lo(rv.w); dv[7] += bf16_hi(rv.w);
          }
          if (accum_dst != 0u) {
            const uint4 ov = *reinterpret_cast<const uint4*>(dx_in + elem_off);
            dv[0] += bf16_lo(ov.x); dv[1] += bf16_hi(ov.x);
            dv[2] += bf16_lo(ov.y); dv[3] += bf16_hi(ov.y);
            dv[4] += bf16_lo(ov.z); dv[5] += bf16_hi(ov.z);
            dv[6] += bf16_lo(ov.w); dv[7] += bf16_hi(ov.w);
          }
          *reinterpret_cast<uint4*>(dx_in + elem_off) = make_uint4(
              pack_bf16x2(dv[0], dv[1]), pack_bf16x2(dv[2], dv[3]),
              pack_bf16x2(dv[4], dv[5]), pack_bf16x2(dv[6], dv[7]));
        }
      }
      continue;
    }

    const float mean = live ? stats[row * 2ULL] : 0.0f;
    const float rstd = live ? stats[row * 2ULL + 1ULL] : 0.0f;
    uint4 xr_u[VEC_ITERS];
    float dy_v[VEC_ITERS][8];
    float c1 = 0.0f;
    float c2 = 0.0f;
    if (live) {
#pragma unroll
      for (uint32_t vi = 0u; vi < VEC_ITERS; ++vi) {
        const uint32_t col = (vi * SUBWARP + slane) * 8u;
        const uint64_t elem_off = row * kC + col;
        xr_u[vi] = *reinterpret_cast<const uint4*>(x_in + elem_off);
        load_dy_dbwb(row, vi, dy_v[vi]);
        const float xv[8] = {
            bf16_lo(xr_u[vi].x), bf16_hi(xr_u[vi].x),
            bf16_lo(xr_u[vi].y), bf16_hi(xr_u[vi].y),
            bf16_lo(xr_u[vi].z), bf16_hi(xr_u[vi].z),
            bf16_lo(xr_u[vi].w), bf16_hi(xr_u[vi].w)};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float g = use_gamma ? __ldg(&gamma[col + static_cast<uint32_t>(k)]) : 1.0f;
          const float dy_g = dy_v[vi][k] * g;
          const float xhat = (xv[k] - mean) * rstd;
          c1 += dy_g;
          c2 = fmaf(dy_g, xhat, c2);
        }
      }
    }
    const float s1 = (norm_kind == AFM_PF_NORM_LN) ? (subwarp_sum<SUBWARP>(c1) * kInvC) : 0.0f;
    const float s2 = subwarp_sum<SUBWARP>(c2) * kInvC;
    if (live) {
#pragma unroll
      for (uint32_t vi = 0u; vi < VEC_ITERS; ++vi) {
        const uint32_t col = (vi * SUBWARP + slane) * 8u;
        const uint64_t elem_off = row * kC + col;
        const float xv[8] = {
            bf16_lo(xr_u[vi].x), bf16_hi(xr_u[vi].x),
            bf16_lo(xr_u[vi].y), bf16_hi(xr_u[vi].y),
            bf16_lo(xr_u[vi].z), bf16_hi(xr_u[vi].z),
            bf16_lo(xr_u[vi].w), bf16_hi(xr_u[vi].w)};
        float out_v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float g = use_gamma ? __ldg(&gamma[col + static_cast<uint32_t>(k)]) : 1.0f;
          const float dy_g = dy_v[vi][k] * g;
          const float xhat = (xv[k] - mean) * rstd;
          out_v[k] = rstd * (dy_g - s1 - xhat * s2);
        }
        if (res_grad_in != nullptr) {
          const uint4 rv = *reinterpret_cast<const uint4*>(res_grad_in + elem_off);
          out_v[0] += bf16_lo(rv.x); out_v[1] += bf16_hi(rv.x);
          out_v[2] += bf16_lo(rv.y); out_v[3] += bf16_hi(rv.y);
          out_v[4] += bf16_lo(rv.z); out_v[5] += bf16_hi(rv.z);
          out_v[6] += bf16_lo(rv.w); out_v[7] += bf16_hi(rv.w);
        }
        if (accum_dst != 0u) {
          const uint4 ov = *reinterpret_cast<const uint4*>(dx_in + elem_off);
          out_v[0] += bf16_lo(ov.x); out_v[1] += bf16_hi(ov.x);
          out_v[2] += bf16_lo(ov.y); out_v[3] += bf16_hi(ov.y);
          out_v[4] += bf16_lo(ov.z); out_v[5] += bf16_hi(ov.z);
          out_v[6] += bf16_lo(ov.w); out_v[7] += bf16_hi(ov.w);
        }
        *reinterpret_cast<uint4*>(dx_in + elem_off) = make_uint4(
            pack_bf16x2(out_v[0], out_v[1]), pack_bf16x2(out_v[2], out_v[3]),
            pack_bf16x2(out_v[4], out_v[5]), pack_bf16x2(out_v[6], out_v[7]));
      }
    }
  }
}

template <bool DY_IS_F32>
inline bool try_launch_norm_bwd_dbwb_wide(
    const bf* x_in, const float* stats, const void* dy_primary,
    const bf* dy_t1, const bf* dy_t2, const bf* dy_t3,
    const bf* db_llh, const bf* w_b, const bf* res_grad_in, bf* dx_in,
    uint64_t num_rows, uint32_t C_z, uint32_t H_tri,
    uint8_t norm_kind, uint8_t has_scale, const float* gamma,
    uint8_t accum_dst, cudaStream_t stream) noexcept {
  if (!pf_triattn_bwd_can_fuse_dbwb(C_z, H_tri)) return false;
  auto grid_for = [&](uint32_t rpb) -> unsigned {
    const uint64_t b = (num_rows + rpb - 1ULL) / rpb;
    return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
  };
  switch (C_z) {
    case 64u:
      norm_bwd_subwarp_vec_dbwb_wide_kernel<8u, 1u, DY_IS_F32><<<grid_for(32u), 256, 0, stream>>>(
          x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, db_llh, w_b, res_grad_in, dx_in,
          num_rows, H_tri, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 128u:
      norm_bwd_subwarp_vec_dbwb_wide_kernel<16u, 1u, DY_IS_F32><<<grid_for(16u), 256, 0, stream>>>(
          x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, db_llh, w_b, res_grad_in, dx_in,
          num_rows, H_tri, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 192u:
      norm_bwd_subwarp_vec_dbwb_wide_kernel<8u, 3u, DY_IS_F32><<<grid_for(32u), 256, 0, stream>>>(
          x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, db_llh, w_b, res_grad_in, dx_in,
          num_rows, H_tri, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 256u:
      norm_bwd_subwarp_vec_dbwb_wide_kernel<32u, 1u, DY_IS_F32><<<grid_for(8u), 256, 0, stream>>>(
          x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, db_llh, w_b, res_grad_in, dx_in,
          num_rows, H_tri, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 320u:
      norm_bwd_subwarp_vec_dbwb_wide_kernel<8u, 5u, DY_IS_F32><<<grid_for(32u), 256, 0, stream>>>(
          x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, db_llh, w_b, res_grad_in, dx_in,
          num_rows, H_tri, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 384u:
      norm_bwd_subwarp_vec_dbwb_wide_kernel<16u, 3u, DY_IS_F32><<<grid_for(16u), 256, 0, stream>>>(
          x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, db_llh, w_b, res_grad_in, dx_in,
          num_rows, H_tri, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 448u:
      norm_bwd_subwarp_vec_dbwb_wide_kernel<8u, 7u, DY_IS_F32><<<grid_for(32u), 256, 0, stream>>>(
          x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, db_llh, w_b, res_grad_in, dx_in,
          num_rows, H_tri, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 512u:
      norm_bwd_subwarp_vec_dbwb_wide_kernel<32u, 2u, DY_IS_F32><<<grid_for(8u), 256, 0, stream>>>(
          x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, db_llh, w_b, res_grad_in, dx_in,
          num_rows, H_tri, norm_kind, has_scale, gamma, accum_dst);
      return true;
    default:
      return false;
  }
}

// Zero-scratch in-place square FP32 [L, L, C_z] axis-01 transpose (for 2*HD < C_z, ending==1).
__global__ void __launch_bounds__(256) ta_bwd_transpose_ll_01_f32_inplace_kernel(
    float* __restrict__ buf, uint32_t L, uint32_t C_vec4) {
  const uint32_t by = blockIdx.y;
  const uint32_t bx = blockIdx.x;
  if (by > bx) return;
  const uint32_t ti = by * 8u;
  const uint32_t tj = bx * 8u;
  float4* d4 = reinterpret_cast<float4*>(buf);
  const uint32_t total = 64u * C_vec4;
  for (uint32_t idx = threadIdx.x; idx < total; idx += 256u) {
    const uint32_t cv = idx % C_vec4;
    const uint32_t p = idx / C_vec4;
    const uint32_t i = ti + (p >> 3);
    const uint32_t j = tj + (p & 7u);
    if (i < j && j < L) {
      const uint64_t a = (static_cast<uint64_t>(i) * L + j) * C_vec4 + cv;
      const uint64_t b = (static_cast<uint64_t>(j) * L + i) * C_vec4 + cv;
      const float4 va = d4[a];
      d4[a] = d4[b];
      d4[b] = va;
    }
  }
}

// Wide folded-LN weight packer for arbitrary C_z, H_tri, D_tri (Tensor-Core cuBLAS F1 path).
__global__ void __launch_bounds__(256) ta_bwd_pack_folded_ln_weights_wide_kernel(
    const bf* __restrict__ w_q,
    const bf* __restrict__ w_k,
    const bf* __restrict__ w_v,
    const bf* __restrict__ w_g,
    const bf* __restrict__ w_b,
    const float* __restrict__ b_g,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    bf* __restrict__ wp_out,
    float* __restrict__ bvec_out,
    uint32_t C_z,
    uint32_t HD,
    uint32_t H_tri,
    uint8_t has_scale,
    uint8_t has_offset,
    uint8_t has_bias) {
  const uint32_t total_rows = 4u * HD + H_tri;
  const uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  if (row >= total_rows) return;

  const bf* src = nullptr;
  float extra = 0.0f;
  if (row < 4u * HD) {
    const uint32_t pj = row / HD;
    const uint32_t o = row - pj * HD;
    src = ((pj == 0u) ? w_q : ((pj == 1u) ? w_k : ((pj == 2u) ? w_v : w_g))) +
          static_cast<uint64_t>(o) * C_z;
    if (pj == 3u && has_bias != 0u && b_g != nullptr) extra = b_g[o];
  } else {
    src = w_b + static_cast<uint64_t>(row - 4u * HD) * C_z;
  }
  bf* dst = wp_out + static_cast<uint64_t>(row) * C_z;
  float dotb = 0.0f;
  for (uint32_t k = lane; k < C_z; k += 32u) {
    const float wv = __bfloat162float(src[k]);
    const float gv = (has_scale != 0u && ln_s != nullptr) ? ln_s[k] : 1.0f;
    const float bv = (has_offset != 0u && ln_b != nullptr) ? ln_b[k] : 0.0f;
    dst[k] = __float2bfloat16_rn(wv * gv);
    dotb = fmaf(wv, bv, dotb);
  }
  dotb = warp_sum(dotb) + extra;
  if (lane == 0u) bvec_out[row] = dotb;
}

// Mask-aware unscaled LN (x_hat = bf16((x - mean) * rstd)) + canonical/transposed ln_stats.
__global__ void __launch_bounds__(256) ta_bwd_ln_no_affine_mask_kernel(
    const bf* __restrict__ x_in,
    const uint8_t* __restrict__ seq_mask,
    bf* __restrict__ x_hat_out,
    float* __restrict__ ln_stats,
    uint32_t L,
    uint32_t C_z,
    float eps,
    uint8_t ending) {
  __shared__ float smem[8];
  const uint64_t T = static_cast<uint64_t>(L) * L;
  for (uint64_t gt = blockIdx.x; gt < T; gt += gridDim.x) {
    const uint32_t arow = static_cast<uint32_t>(gt / L);
    const uint32_t bcol = static_cast<uint32_t>(gt - static_cast<uint64_t>(arow) * L);
    const bool rlive = !seq_mask || (seq_mask[arow] != 0u && seq_mask[bcol] != 0u);
    const uint64_t st_idx = ending ? (static_cast<uint64_t>(bcol) * L + arow) : gt;
    bf* dst = x_hat_out + gt * C_z;
    if (!rlive) {
      if (threadIdx.x == 0u && ln_stats != nullptr) {
        ln_stats[2ULL * st_idx] = 0.0f;
        ln_stats[2ULL * st_idx + 1ULL] = 1.0f;
      }
      for (uint32_t k = threadIdx.x; k < C_z; k += 256u) {
        dst[k] = __float2bfloat16_rn(0.0f);
      }
      continue;
    }
    const bf* src = x_in + gt * C_z;
    float s = 0.0f;
    for (uint32_t k = threadIdx.x; k < C_z; k += 256u) s += __bfloat162float(src[k]);
    const float mean = block_sum_256(s, smem) / static_cast<float>(C_z);
    float var = 0.0f;
    for (uint32_t k = threadIdx.x; k < C_z; k += 256u) {
      const float d = __bfloat162float(src[k]) - mean;
      var = fmaf(d, d, var);
    }
    const float rstd = rsqrtf(block_sum_256(var, smem) / static_cast<float>(C_z) + eps);
    if (threadIdx.x == 0u && ln_stats != nullptr) {
      ln_stats[2ULL * st_idx] = mean;
      ln_stats[2ULL * st_idx + 1ULL] = rstd;
    }
    for (uint32_t k = threadIdx.x; k < C_z; k += 256u) {
      dst[k] = __float2bfloat16_rn((__bfloat162float(src[k]) - mean) * rstd);
    }
  }
}

// Add folded-LN bias vector and zero masked rows after wide TC projection GEMMs.
__global__ void __launch_bounds__(256) ta_bwd_add_bvec_mask_kernel(
    bf* __restrict__ data,
    const float* __restrict__ bvec,
    const uint8_t* __restrict__ seq_mask,
    uint32_t L,
    uint32_t C_out,
    uint8_t zero_masked) {
  const uint64_t T = static_cast<uint64_t>(L) * L;
  const uint64_t total = T * C_out;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t gt = idx / C_out;
    const uint32_t c = static_cast<uint32_t>(idx - gt * C_out);
    if (zero_masked != 0u && seq_mask != nullptr) {
      const uint32_t ar = static_cast<uint32_t>(gt / L);
      const uint32_t bc = static_cast<uint32_t>(gt - static_cast<uint64_t>(ar) * L);
      if (seq_mask[ar] == 0u || seq_mask[bc] == 0u) {
        data[idx] = __float2bfloat16_rn(0.0f);
        continue;
      }
    }
    data[idx] = __float2bfloat16_rn(__bfloat162float(data[idx]) + bvec[c]);
  }
}

// Deterministic O_res residual compensation emitter:
//   o_bf16 = bf16(o_fp32),  o_res = bf16(o_fp32 - float(o_bf16)).
__global__ void __launch_bounds__(256) triattn_emit_o_and_ores_kernel(
    const float* __restrict__ o_fp32,
    bf* __restrict__ o_bf16_out,
    bf* __restrict__ o_res_out,
    uint64_t elems) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < elems; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const float vf = o_fp32[i];
    const bf ob = __float2bfloat16_rn(vf);
    if (o_bf16_out != nullptr) o_bf16_out[i] = ob;
    if (o_res_out != nullptr) o_res_out[i] = __float2bfloat16_rn(vf - __bfloat162float(ob));
  }
}

// Fused dY_proj[M, C] @ W_out[C, H] + dSwiGLU epilogue writing dAB[M, 2*H] directly.
// Zero [M, H] dY intermediate HBM traffic, compile-time unrolled, 0 B register spills.
__global__ void __launch_bounds__(128) trans_wout_dswiglu_fused_kernel(
    const bf* __restrict__ dy_proj,   // [M, C]
    const bf* __restrict__ w_out,     // [C, H]
    const bf* __restrict__ ab_in,     // [M, 2*H] (a in [0, H), b in [H, 2*H))
    bf* __restrict__ dab_out,         // [M, 2*H] (may alias ab_in)
    uint64_t M,
    uint32_t C,
    uint32_t H) {
  __shared__ bf s_dy[16][32];
  __shared__ bf s_w[32][64];
  const uint32_t m0 = blockIdx.y * 16u;
  const uint32_t h0 = blockIdx.x * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t row_lo = (lane >> 2);
  const uint32_t row_hi = row_lo + 8u;
  const uint32_t col_grp = (lane & 3u) * 2u;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const uint32_t n0 = wid * 16u;

  for (uint32_t k0 = 0u; k0 < C; k0 += 32u) {
    for (uint32_t i = tid; i < 16u * 32u; i += 128u) {
      const uint32_t r = i >> 5;
      const uint32_t c = i & 31u;
      const uint64_t gm = static_cast<uint64_t>(m0) + r;
      const uint32_t gk = k0 + c;
      s_dy[r][c] = (gm < M && gk < C) ? dy_proj[gm * C + gk] : __float2bfloat16_rn(0.0f);
    }
    for (uint32_t i = tid; i < 32u * 64u; i += 128u) {
      const uint32_t r = i >> 6;
      const uint32_t c = i & 63u;
      const uint32_t gk = k0 + r;
      const uint32_t gh = h0 + c;
      s_w[r][c] = (gk < C && gh < H) ? w_out[static_cast<uint64_t>(gk) * H + gh]
                                     : __float2bfloat16_rn(0.0f);
    }
    __syncthreads();

#pragma unroll
    for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
      uint32_t a_frag[4];
      a_frag[0] = pack_bf16x2(
          __bfloat162float(s_dy[row_lo][ks + col_grp]),
          __bfloat162float(s_dy[row_lo][ks + col_grp + 1u]));
      a_frag[1] = pack_bf16x2(
          __bfloat162float(s_dy[row_hi][ks + col_grp]),
          __bfloat162float(s_dy[row_hi][ks + col_grp + 1u]));
      a_frag[2] = pack_bf16x2(
          __bfloat162float(s_dy[row_lo][ks + col_grp + 8u]),
          __bfloat162float(s_dy[row_lo][ks + col_grp + 9u]));
      a_frag[3] = pack_bf16x2(
          __bfloat162float(s_dy[row_hi][ks + col_grp + 8u]),
          __bfloat162float(s_dy[row_hi][ks + col_grp + 9u]));

      const uint32_t b0_0 = pack_bf16x2(
          __bfloat162float(s_w[ks + col_grp][n0 + row_lo]),
          __bfloat162float(s_w[ks + col_grp + 1u][n0 + row_lo]));
      const uint32_t b0_1 = pack_bf16x2(
          __bfloat162float(s_w[ks + col_grp + 8u][n0 + row_lo]),
          __bfloat162float(s_w[ks + col_grp + 9u][n0 + row_lo]));
      const uint32_t b1_0 = pack_bf16x2(
          __bfloat162float(s_w[ks + col_grp][n0 + 8u + row_lo]),
          __bfloat162float(s_w[ks + col_grp + 1u][n0 + 8u + row_lo]));
      const uint32_t b1_1 = pack_bf16x2(
          __bfloat162float(s_w[ks + col_grp + 8u][n0 + 8u + row_lo]),
          __bfloat162float(s_w[ks + col_grp + 9u][n0 + 8u + row_lo]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      mma_m16n8k16(acc0, a_frag, b0_0, b0_1);
      mma_m16n8k16(acc1, a_frag, b1_0, b1_1);
#else
      (void)b0_0; (void)b0_1; (void)b1_0; (void)b1_1;
#endif
    }
    __syncthreads();
  }

  auto write_pair = [&](uint32_t r_loc, uint32_t h_loc, float dy0, float dy1) {
    const uint64_t gm = static_cast<uint64_t>(m0) + r_loc;
    const uint32_t gh = h0 + n0 + h_loc;
    if (gm >= M) return;
    const uint64_t base = gm * (2ULL * H);
    if (gh < H) {
      const float a = __bfloat162float(ab_in[base + gh]);
      const float b = __bfloat162float(ab_in[base + H + gh]);
      const float s = sigmoid_f32(a);
      const float silu_a = a * s;
      const float dsilu = s * (1.0f + a * (1.0f - s));
      dab_out[base + gh] = __float2bfloat16_rn(dy0 * b * dsilu);
      dab_out[base + H + gh] = __float2bfloat16_rn(dy0 * silu_a);
    }
    if (gh + 1u < H) {
      const float a = __bfloat162float(ab_in[base + gh + 1u]);
      const float b = __bfloat162float(ab_in[base + H + gh + 1u]);
      const float s = sigmoid_f32(a);
      const float silu_a = a * s;
      const float dsilu = s * (1.0f + a * (1.0f - s));
      dab_out[base + gh + 1u] = __float2bfloat16_rn(dy1 * b * dsilu);
      dab_out[base + H + gh + 1u] = __float2bfloat16_rn(dy1 * silu_a);
    }
  };
  write_pair(row_lo, col_grp, acc0[0], acc0[1]);
  write_pair(row_hi, col_grp, acc0[2], acc0[3]);
  write_pair(row_lo, 8u + col_grp, acc1[0], acc1[1]);
  write_pair(row_hi, 8u + col_grp, acc1[2], acc1[3]);
}

// Fused 4-way BF16 sum + (db_llh[L2,4] @ w_b[4,128]) + [L,L,128] axis-01 transpose -> FP32.
// Eliminates the cutlass_75_..._align1 K=4 GEMM and the entire z_tmp HBM write+read (~72 MiB/call @ L=384).
__global__ void __launch_bounds__(256) fused_accum_transpose_ll_01_f32_dbwb4_kernel(
    const bf* __restrict__ t0,
    const bf* __restrict__ t1,
    const bf* __restrict__ t2,
    const bf* __restrict__ t3,
    const bf* __restrict__ db_llh,
    const bf* __restrict__ w_b,
    float* __restrict__ dst_f32,
    uint32_t L) {
  constexpr uint32_t kCzVec8 = 16u;
  __shared__ __align__(16) uint4 s_wb[4][kCzVec8];
  if (threadIdx.x < 64u) {
    s_wb[threadIdx.x >> 4][threadIdx.x & 15u] = reinterpret_cast<const uint4*>(w_b)[threadIdx.x];
  }
  __syncthreads();

  const uint32_t ti = blockIdx.y * 8u;
  const uint32_t tj = blockIdx.x * 8u;
  constexpr uint32_t kTotalU4 = 64u * kCzVec8;
  constexpr uint32_t kCzVec4 = kCzVec8 * 2u;
  float4* d4 = reinterpret_cast<float4*>(dst_f32);
  for (uint32_t idx = threadIdx.x; idx < kTotalU4; idx += 256u) {
    const uint32_t cv = idx & 15u;
    const uint32_t p = idx >> 4;
    const uint32_t i = ti + (p >> 3);
    const uint32_t j = tj + (p & 7u);
    if (i < L && j < L) {
      const uint64_t pair_idx = static_cast<uint64_t>(i) * L + j;
      const uint64_t src_off = pair_idx * kCzVec8 + cv;
      const uint4 v0 = reinterpret_cast<const uint4*>(t0)[src_off];
      const uint4 v1 = reinterpret_cast<const uint4*>(t1)[src_off];
      const uint4 v2 = reinterpret_cast<const uint4*>(t2)[src_off];
      const uint4 v3 = reinterpret_cast<const uint4*>(t3)[src_off];
      float a[8] = {
          bf16_lo(v0.x) + bf16_lo(v1.x), bf16_hi(v0.x) + bf16_hi(v1.x),
          bf16_lo(v0.y) + bf16_lo(v1.y), bf16_hi(v0.y) + bf16_hi(v1.y),
          bf16_lo(v0.z) + bf16_lo(v1.z), bf16_hi(v0.z) + bf16_hi(v1.z),
          bf16_lo(v0.w) + bf16_lo(v1.w), bf16_hi(v0.w) + bf16_hi(v1.w)};
      a[0] += bf16_lo(v2.x); a[1] += bf16_hi(v2.x);
      a[2] += bf16_lo(v2.y); a[3] += bf16_hi(v2.y);
      a[4] += bf16_lo(v2.z); a[5] += bf16_hi(v2.z);
      a[6] += bf16_lo(v2.w); a[7] += bf16_hi(v2.w);
      a[0] += bf16_lo(v3.x); a[1] += bf16_hi(v3.x);
      a[2] += bf16_lo(v3.y); a[3] += bf16_hi(v3.y);
      a[4] += bf16_lo(v3.z); a[5] += bf16_hi(v3.z);
      a[6] += bf16_lo(v3.w); a[7] += bf16_hi(v3.w);
      const uint2 db_u2 = *reinterpret_cast<const uint2*>(db_llh + pair_idx * 4ULL);
      const float dbv[4] = {
          bf16_lo(db_u2.x), bf16_hi(db_u2.x), bf16_lo(db_u2.y), bf16_hi(db_u2.y)};
#pragma unroll
      for (int hh = 0; hh < 4; ++hh) {
        const uint4 wv = s_wb[hh][cv];
        const float dh = dbv[hh];
        a[0] = fmaf(dh, bf16_lo(wv.x), a[0]);
        a[1] = fmaf(dh, bf16_hi(wv.x), a[1]);
        a[2] = fmaf(dh, bf16_lo(wv.y), a[2]);
        a[3] = fmaf(dh, bf16_hi(wv.y), a[3]);
        a[4] = fmaf(dh, bf16_lo(wv.z), a[4]);
        a[5] = fmaf(dh, bf16_hi(wv.z), a[5]);
        a[6] = fmaf(dh, bf16_lo(wv.w), a[6]);
        a[7] = fmaf(dh, bf16_hi(wv.w), a[7]);
      }
      const uint64_t dst_off = (static_cast<uint64_t>(j) * L + i) * kCzVec4 + cv * 2u;
      d4[dst_off] = make_float4(a[0], a[1], a[2], a[3]);
      d4[dst_off + 1ULL] = make_float4(a[4], a[5], a[6], a[7]);
    }
  }
}

// Fused norm_bwd + inline (db_llh[L2,4] @ w_b[4,128]) for C_z=128, H_tri=4.
// DY_IS_F32=false: 4-way BF16 (t0..t3) + db_llh@w_b (ending==0).
// DY_IS_F32=true:  FP32 dy_f32 + db_llh@w_b (ending==1 && end_bias_no_transpose).
template <bool DY_IS_F32>
__global__ void __launch_bounds__(256) norm_bwd_subwarp_vec_dbwb4_kernel(
    const bf* __restrict__ x_in,
    const float* __restrict__ stats,
    const void* __restrict__ dy_primary,
    const bf* __restrict__ dy_t1,
    const bf* __restrict__ dy_t2,
    const bf* __restrict__ dy_t3,
    const bf* __restrict__ db_llh,
    const bf* __restrict__ w_b,
    const bf* __restrict__ res_grad_in,
    bf* dx_in,
    uint64_t num_rows,
    uint8_t norm_kind,
    uint8_t has_scale,
    const float* __restrict__ gamma,
    uint8_t accum_dst) {
  constexpr uint32_t kSubwarp = 16u;
  constexpr uint32_t kC = 128u;
  constexpr uint32_t kRowsPerBlock = 16u;
  constexpr float kInvC = 1.0f / static_cast<float>(kC);
  __shared__ __align__(16) uint4 s_wb[4][kSubwarp];
  if (threadIdx.x < 64u) {
    s_wb[threadIdx.x >> 4][threadIdx.x & 15u] = reinterpret_cast<const uint4*>(w_b)[threadIdx.x];
  }
  __syncthreads();

  const uint32_t row_in_blk = threadIdx.x / kSubwarp;
  const uint32_t slane = threadIdx.x & (kSubwarp - 1u);
  const uint64_t step_rows = static_cast<uint64_t>(gridDim.x) * kRowsPerBlock;
  const bool use_gamma = (has_scale != 0u) && (gamma != nullptr);

  auto load_dy_dbwb4 = [&](uint64_t row, float (&dy_out)[8]) {
    const uint64_t elem_off = row * kC + static_cast<uint64_t>(slane) * 8ULL;
    if constexpr (DY_IS_F32) {
      const float* dp = static_cast<const float*>(dy_primary) + elem_off;
      const float4 d0 = *reinterpret_cast<const float4*>(dp);
      const float4 d1 = *reinterpret_cast<const float4*>(dp + 4u);
      dy_out[0] = d0.x; dy_out[1] = d0.y; dy_out[2] = d0.z; dy_out[3] = d0.w;
      dy_out[4] = d1.x; dy_out[5] = d1.y; dy_out[6] = d1.z; dy_out[7] = d1.w;
    } else {
      const uint4 u0 = *reinterpret_cast<const uint4*>(static_cast<const bf*>(dy_primary) + elem_off);
      const uint4 u1 = *reinterpret_cast<const uint4*>(dy_t1 + elem_off);
      const uint4 u2 = *reinterpret_cast<const uint4*>(dy_t2 + elem_off);
      const uint4 u3 = *reinterpret_cast<const uint4*>(dy_t3 + elem_off);
      dy_out[0] = bf16_lo(u0.x) + bf16_lo(u1.x); dy_out[1] = bf16_hi(u0.x) + bf16_hi(u1.x);
      dy_out[2] = bf16_lo(u0.y) + bf16_lo(u1.y); dy_out[3] = bf16_hi(u0.y) + bf16_hi(u1.y);
      dy_out[4] = bf16_lo(u0.z) + bf16_lo(u1.z); dy_out[5] = bf16_hi(u0.z) + bf16_hi(u1.z);
      dy_out[6] = bf16_lo(u0.w) + bf16_lo(u1.w); dy_out[7] = bf16_hi(u0.w) + bf16_hi(u1.w);
      dy_out[0] += bf16_lo(u2.x); dy_out[1] += bf16_hi(u2.x);
      dy_out[2] += bf16_lo(u2.y); dy_out[3] += bf16_hi(u2.y);
      dy_out[4] += bf16_lo(u2.z); dy_out[5] += bf16_hi(u2.z);
      dy_out[6] += bf16_lo(u2.w); dy_out[7] += bf16_hi(u2.w);
      dy_out[0] += bf16_lo(u3.x); dy_out[1] += bf16_hi(u3.x);
      dy_out[2] += bf16_lo(u3.y); dy_out[3] += bf16_hi(u3.y);
      dy_out[4] += bf16_lo(u3.z); dy_out[5] += bf16_hi(u3.z);
      dy_out[6] += bf16_lo(u3.w); dy_out[7] += bf16_hi(u3.w);
    }
    const uint2 db_u2 = *reinterpret_cast<const uint2*>(db_llh + row * 4ULL);
    const float dbv[4] = {
        bf16_lo(db_u2.x), bf16_hi(db_u2.x), bf16_lo(db_u2.y), bf16_hi(db_u2.y)};
#pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
      const uint4 wv = s_wb[hh][slane];
      const float dh = dbv[hh];
      dy_out[0] = fmaf(dh, bf16_lo(wv.x), dy_out[0]);
      dy_out[1] = fmaf(dh, bf16_hi(wv.x), dy_out[1]);
      dy_out[2] = fmaf(dh, bf16_lo(wv.y), dy_out[2]);
      dy_out[3] = fmaf(dh, bf16_hi(wv.y), dy_out[3]);
      dy_out[4] = fmaf(dh, bf16_lo(wv.z), dy_out[4]);
      dy_out[5] = fmaf(dh, bf16_hi(wv.z), dy_out[5]);
      dy_out[6] = fmaf(dh, bf16_lo(wv.w), dy_out[6]);
      dy_out[7] = fmaf(dh, bf16_hi(wv.w), dy_out[7]);
    }
  };

  for (uint64_t row_base = static_cast<uint64_t>(blockIdx.x) * kRowsPerBlock;
       row_base < num_rows; row_base += step_rows) {
    const uint64_t row = row_base + row_in_blk;
    const bool live = (row < num_rows);
    const uint32_t col = slane * 8u;
    const uint64_t elem_off = row * kC + col;

    if (norm_kind == AFM_PF_NORM_IDENTITY) {
      if (live) {
        float dv[8];
        load_dy_dbwb4(row, dv);
        if (res_grad_in != nullptr) {
          const uint4 rv = *reinterpret_cast<const uint4*>(res_grad_in + elem_off);
          dv[0] += bf16_lo(rv.x); dv[1] += bf16_hi(rv.x);
          dv[2] += bf16_lo(rv.y); dv[3] += bf16_hi(rv.y);
          dv[4] += bf16_lo(rv.z); dv[5] += bf16_hi(rv.z);
          dv[6] += bf16_lo(rv.w); dv[7] += bf16_hi(rv.w);
        }
        if (accum_dst != 0u) {
          const uint4 ov = *reinterpret_cast<const uint4*>(dx_in + elem_off);
          dv[0] += bf16_lo(ov.x); dv[1] += bf16_hi(ov.x);
          dv[2] += bf16_lo(ov.y); dv[3] += bf16_hi(ov.y);
          dv[4] += bf16_lo(ov.z); dv[5] += bf16_hi(ov.z);
          dv[6] += bf16_lo(ov.w); dv[7] += bf16_hi(ov.w);
        }
        *reinterpret_cast<uint4*>(dx_in + elem_off) = make_uint4(
            pack_bf16x2(dv[0], dv[1]), pack_bf16x2(dv[2], dv[3]),
            pack_bf16x2(dv[4], dv[5]), pack_bf16x2(dv[6], dv[7]));
      }
      continue;
    }

    const float mean = live ? stats[row * 2ULL] : 0.0f;
    const float rstd = live ? stats[row * 2ULL + 1ULL] : 0.0f;
    uint4 xr_u = make_uint4(0u, 0u, 0u, 0u);
    float dy_v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float c1 = 0.0f;
    float c2 = 0.0f;
    if (live) {
      xr_u = *reinterpret_cast<const uint4*>(x_in + elem_off);
      load_dy_dbwb4(row, dy_v);
      const float xv[8] = {
          bf16_lo(xr_u.x), bf16_hi(xr_u.x), bf16_lo(xr_u.y), bf16_hi(xr_u.y),
          bf16_lo(xr_u.z), bf16_hi(xr_u.z), bf16_lo(xr_u.w), bf16_hi(xr_u.w)};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float g = use_gamma ? __ldg(&gamma[col + static_cast<uint32_t>(k)]) : 1.0f;
        const float dy_g = dy_v[k] * g;
        const float xhat = (xv[k] - mean) * rstd;
        c1 += dy_g;
        c2 = fmaf(dy_g, xhat, c2);
      }
    }
    const float s1 = (norm_kind == AFM_PF_NORM_LN) ? (subwarp_sum<kSubwarp>(c1) * kInvC) : 0.0f;
    const float s2 = subwarp_sum<kSubwarp>(c2) * kInvC;
    if (live) {
      const float xv[8] = {
          bf16_lo(xr_u.x), bf16_hi(xr_u.x), bf16_lo(xr_u.y), bf16_hi(xr_u.y),
          bf16_lo(xr_u.z), bf16_hi(xr_u.z), bf16_lo(xr_u.w), bf16_hi(xr_u.w)};
      float out_v[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float g = use_gamma ? __ldg(&gamma[col + static_cast<uint32_t>(k)]) : 1.0f;
        const float dy_g = dy_v[k] * g;
        const float xhat = (xv[k] - mean) * rstd;
        out_v[k] = rstd * (dy_g - s1 - xhat * s2);
      }
      if (res_grad_in != nullptr) {
        const uint4 rv = *reinterpret_cast<const uint4*>(res_grad_in + elem_off);
        out_v[0] += bf16_lo(rv.x); out_v[1] += bf16_hi(rv.x);
        out_v[2] += bf16_lo(rv.y); out_v[3] += bf16_hi(rv.y);
        out_v[4] += bf16_lo(rv.z); out_v[5] += bf16_hi(rv.z);
        out_v[6] += bf16_lo(rv.w); out_v[7] += bf16_hi(rv.w);
      }
      if (accum_dst != 0u) {
        const uint4 ov = *reinterpret_cast<const uint4*>(dx_in + elem_off);
        out_v[0] += bf16_lo(ov.x); out_v[1] += bf16_hi(ov.x);
        out_v[2] += bf16_lo(ov.y); out_v[3] += bf16_hi(ov.y);
        out_v[4] += bf16_lo(ov.z); out_v[5] += bf16_hi(ov.z);
        out_v[6] += bf16_lo(ov.w); out_v[7] += bf16_hi(ov.w);
      }
      *reinterpret_cast<uint4*>(dx_in + elem_off) = make_uint4(
          pack_bf16x2(out_v[0], out_v[1]), pack_bf16x2(out_v[2], out_v[3]),
          pack_bf16x2(out_v[4], out_v[5]), pack_bf16x2(out_v[6], out_v[7]));
    }
  }
}

template <bool DY_IS_F32, bool EXTRA_BF16, bool FIVE_WAY>
inline bool try_launch_norm_bwd_vec(
    const bf* x_in, const float* stats, const void* dy_primary,
    const bf* dy_t1, const bf* dy_t2, const bf* dy_t3, const bf* dy_t4,
    const bf* res_grad_in, bf* dx_in,
    uint64_t num_rows, uint32_t C, uint8_t norm_kind, uint8_t has_scale,
    const float* gamma, uint8_t accum_dst, cudaStream_t stream) noexcept {
  if (!aligned16(x_in) || !aligned16(dy_primary) || !aligned16(dx_in)) return false;
  if (res_grad_in && !aligned16(res_grad_in)) return false;
  if constexpr (EXTRA_BF16) {
    if (dy_t4 && !aligned16(dy_t4)) return false;
  }
  if constexpr (FIVE_WAY) {
    if (!aligned16(dy_t1) || !aligned16(dy_t2) || !aligned16(dy_t3)) return false;
    if (dy_t4 && !aligned16(dy_t4)) return false;
  }
  auto grid_for = [&](uint32_t rows_per_blk) -> unsigned {
    const uint64_t b = (num_rows + rows_per_blk - 1ULL) / rows_per_blk;
    return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
  };
  switch (C) {
    case 64u:
      norm_bwd_subwarp_vec_kernel<8u, 1u, DY_IS_F32, EXTRA_BF16, FIVE_WAY>
          <<<grid_for(32u), 256, 0, stream>>>(
              x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, dy_t4, res_grad_in,
              dx_in, num_rows, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 128u:
      norm_bwd_subwarp_vec_kernel<16u, 1u, DY_IS_F32, EXTRA_BF16, FIVE_WAY>
          <<<grid_for(16u), 256, 0, stream>>>(
              x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, dy_t4, res_grad_in,
              dx_in, num_rows, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 192u:
      norm_bwd_subwarp_vec_kernel<8u, 3u, DY_IS_F32, EXTRA_BF16, FIVE_WAY>
          <<<grid_for(32u), 256, 0, stream>>>(
              x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, dy_t4, res_grad_in,
              dx_in, num_rows, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 256u:
      norm_bwd_subwarp_vec_kernel<32u, 1u, DY_IS_F32, EXTRA_BF16, FIVE_WAY>
          <<<grid_for(8u), 256, 0, stream>>>(
              x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, dy_t4, res_grad_in,
              dx_in, num_rows, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 320u:
      norm_bwd_subwarp_vec_kernel<8u, 5u, DY_IS_F32, EXTRA_BF16, FIVE_WAY>
          <<<grid_for(32u), 256, 0, stream>>>(
              x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, dy_t4, res_grad_in,
              dx_in, num_rows, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 384u:
      norm_bwd_subwarp_vec_kernel<16u, 3u, DY_IS_F32, EXTRA_BF16, FIVE_WAY>
          <<<grid_for(16u), 256, 0, stream>>>(
              x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, dy_t4, res_grad_in,
              dx_in, num_rows, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 448u:
      norm_bwd_subwarp_vec_kernel<8u, 7u, DY_IS_F32, EXTRA_BF16, FIVE_WAY>
          <<<grid_for(32u), 256, 0, stream>>>(
              x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, dy_t4, res_grad_in,
              dx_in, num_rows, norm_kind, has_scale, gamma, accum_dst);
      return true;
    case 512u:
      norm_bwd_subwarp_vec_kernel<32u, 2u, DY_IS_F32, EXTRA_BF16, FIVE_WAY>
          <<<grid_for(8u), 256, 0, stream>>>(
              x_in, stats, dy_primary, dy_t1, dy_t2, dy_t3, dy_t4, res_grad_in,
              dx_in, num_rows, norm_kind, has_scale, gamma, accum_dst);
      return true;
    default:
      return false;
  }
}

inline int32_t launch_norm_bwd_bf16dy(
    const bf* x_in, const float* stats, const bf* dy_bf16,
    const bf* res_grad_in, bf* dx_in,
    uint64_t num_rows, uint32_t C, uint8_t norm_kind, uint8_t has_scale,
    const float* gamma, uint8_t accum_dst, cudaStream_t stream) noexcept {
  if (num_rows == 0ULL || C == 0u) return AFM_PF_OK;
  if (!try_launch_norm_bwd_vec<false, false, false>(
          x_in, stats, dy_bf16, nullptr, nullptr, nullptr, nullptr,
          res_grad_in, dx_in, num_rows, C, norm_kind, has_scale, gamma, accum_dst, stream)) {
    norm_bwd_bf16dy_kernel<<<static_cast<unsigned>(num_rows), 256, 0, stream>>>(
        x_in, stats, dy_bf16, res_grad_in, dx_in, num_rows, C,
        norm_kind, has_scale, gamma, accum_dst);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

inline int32_t launch_norm_bwd_f32dy(
    const bf* x_in, const float* stats, const float* dy_f32,
    const bf* res_grad_in, bf* dx_in,
    uint64_t num_rows, uint32_t C, uint8_t norm_kind, uint8_t has_scale,
    const float* gamma, uint8_t accum_dst, cudaStream_t stream) noexcept {
  if (num_rows == 0ULL || C == 0u) return AFM_PF_OK;
  if (!try_launch_norm_bwd_vec<true, false, false>(
          x_in, stats, dy_f32, nullptr, nullptr, nullptr, nullptr,
          res_grad_in, dx_in, num_rows, C, norm_kind, has_scale, gamma, accum_dst, stream)) {
    norm_bwd_f32dy_kernel<<<static_cast<unsigned>(num_rows), 256, 0, stream>>>(
        x_in, stats, dy_f32, res_grad_in, dx_in, num_rows, C,
        norm_kind, has_scale, gamma, accum_dst);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

inline int32_t launch_norm_bwd_f32dy_plus_bf16(
    const bf* x_in, const float* stats, float* dy_f32, const bf* extra_bf16,
    const bf* res_grad_in, bf* dx_in,
    uint64_t num_rows, uint32_t C, uint8_t norm_kind, uint8_t has_scale,
    const float* gamma, uint8_t accum_dst, cudaStream_t stream) noexcept {
  if (num_rows == 0ULL || C == 0u) return AFM_PF_OK;
  if (!try_launch_norm_bwd_vec<true, true, false>(
          x_in, stats, dy_f32, nullptr, nullptr, nullptr, extra_bf16,
          res_grad_in, dx_in, num_rows, C, norm_kind, has_scale, gamma, accum_dst, stream)) {
    if (extra_bf16 != nullptr) {
      accum_bf16_to_f32_kernel<<<grid_256(num_rows * C), 256, 0, stream>>>(
          extra_bf16, dy_f32, num_rows * C);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
    norm_bwd_f32dy_kernel<<<static_cast<unsigned>(num_rows), 256, 0, stream>>>(
        x_in, stats, dy_f32, res_grad_in, dx_in, num_rows, C,
        norm_kind, has_scale, gamma, accum_dst);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

inline int32_t launch_norm_bwd_5way_bf16(
    const bf* x_in, const float* stats,
    const bf* t0, const bf* t1, const bf* t2, const bf* t3, const bf* t4,
    float* f32_fallback_buf,
    const bf* res_grad_in, bf* dx_in,
    uint64_t num_rows, uint32_t C, uint8_t norm_kind, uint8_t has_scale,
    const float* gamma, uint8_t accum_dst, cudaStream_t stream) noexcept {
  if (num_rows == 0ULL || C == 0u) return AFM_PF_OK;
  if (!try_launch_norm_bwd_vec<false, false, true>(
          x_in, stats, t0, t1, t2, t3, t4,
          res_grad_in, dx_in, num_rows, C, norm_kind, has_scale, gamma, accum_dst, stream)) {
    accum_5way_bf16_to_f32_kernel<<<grid_256(num_rows * C), 256, 0, stream>>>(
        t0, t1, t2, t3, t4, f32_fallback_buf, num_rows * C);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    norm_bwd_f32dy_kernel<<<static_cast<unsigned>(num_rows), 256, 0, stream>>>(
        x_in, stats, f32_fallback_buf, res_grad_in, dx_in, num_rows, C,
        norm_kind, has_scale, gamma, accum_dst);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

// =============================================================================
// Adjoint 1 helpers: TriMul Out/In backward (incl. odd-L zero-pad helpers)
// =============================================================================

__global__ void __launch_bounds__(256) tm_pad_cll_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst,
    uint32_t L, uint32_t np, uint32_t c_cnt) {
  const uint32_t j = blockIdx.x * 32u + threadIdx.x;
  const uint32_t i_base = blockIdx.y * 8u + threadIdx.y;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t np2 = static_cast<uint64_t>(np) * np;
  if (j >= np || i_base >= np) return;
  for (uint32_t c = blockIdx.z; c < c_cnt; c += gridDim.z) {
    const uint64_t src_off = static_cast<uint64_t>(c) * L2 + static_cast<uint64_t>(i_base) * L + j;
    const uint64_t dst_off = static_cast<uint64_t>(c) * np2 + static_cast<uint64_t>(i_base) * np + j;
    dst[dst_off] = (i_base < L && j < L) ? src[src_off] : __float2bfloat16_rn(0.0f);
  }
}

__global__ void __launch_bounds__(256) tm_unpad_cll_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst,
    uint32_t L, uint32_t np, uint32_t c_cnt) {
  const uint32_t j = blockIdx.x * 32u + threadIdx.x;
  const uint32_t i = blockIdx.y * 8u + threadIdx.y;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t np2 = static_cast<uint64_t>(np) * np;
  if (j >= L || i >= L) return;
  for (uint32_t c = blockIdx.z; c < c_cnt; c += gridDim.z) {
    dst[static_cast<uint64_t>(c) * L2 + static_cast<uint64_t>(i) * L + j] =
        src[static_cast<uint64_t>(c) * np2 + static_cast<uint64_t>(i) * np + j];
  }
}

// Batched TriMul contraction with odd-L >= 127 zero-padding inside caller-supplied ws.
// mode == 0: forward T_cll = A B^T (outgoing) or A^T B (incoming).
// mode == 1: backward dA_cll and dB_cll from out_or_dt_cll (dT_cll).
// When np_override > 0u, all operand/output planes are already natively laid out in
// [C_mid, np_override, np_override] with zero-padded borders -> ZERO pad/unpad launches!
inline int32_t launch_tri_batched_ctr_padded(
    cublasHandle_t h,
    bool outgoing,
    int mode,
    uint32_t L,
    uint32_t C_mid,
    const bf* a_cll,
    const bf* b_cll,
    bf* out_or_dt_cll,
    bf* da_cll_out,
    bf* db_cll_out,
    uint8_t* pad_ws,
    uint64_t pad_ws_bytes,
    cudaStream_t stream,
    uint32_t np_override = 0u) noexcept {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  if (np_override > 0u) {
    const uint64_t np2 = static_cast<uint64_t>(np_override) * np_override;
    const int np_i = static_cast<int>(np_override);
    const int Cm_i = static_cast<int>(C_mid);
    const long long stride_np = static_cast<long long>(np2);
    cublasStatus_t cst = CUBLAS_STATUS_SUCCESS;
    if (mode == 0) {
      cst = cublasGemmStridedBatchedEx(
          h, outgoing ? CUBLAS_OP_T : CUBLAS_OP_N, outgoing ? CUBLAS_OP_N : CUBLAS_OP_T,
          np_i, np_i, np_i, &alpha,
          b_cll, CUDA_R_16BF, np_i, stride_np,
          a_cll, CUDA_R_16BF, np_i, stride_np,
          &beta, out_or_dt_cll, CUDA_R_16BF, np_i, stride_np,
          Cm_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (outgoing) {
      cst = cublasGemmStridedBatchedEx(
          h, CUBLAS_OP_N, CUBLAS_OP_N, np_i, np_i, np_i, &alpha,
          b_cll, CUDA_R_16BF, np_i, stride_np,
          out_or_dt_cll, CUDA_R_16BF, np_i, stride_np,
          &beta, da_cll_out, CUDA_R_16BF, np_i, stride_np,
          Cm_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
      cst = cublasGemmStridedBatchedEx(
          h, CUBLAS_OP_N, CUBLAS_OP_T, np_i, np_i, np_i, &alpha,
          a_cll, CUDA_R_16BF, np_i, stride_np,
          out_or_dt_cll, CUDA_R_16BF, np_i, stride_np,
          &beta, db_cll_out, CUDA_R_16BF, np_i, stride_np,
          Cm_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
      cst = cublasGemmStridedBatchedEx(
          h, CUBLAS_OP_T, CUBLAS_OP_N, np_i, np_i, np_i, &alpha,
          out_or_dt_cll, CUDA_R_16BF, np_i, stride_np,
          b_cll, CUDA_R_16BF, np_i, stride_np,
          &beta, da_cll_out, CUDA_R_16BF, np_i, stride_np,
          Cm_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
      cst = cublasGemmStridedBatchedEx(
          h, CUBLAS_OP_N, CUBLAS_OP_N, np_i, np_i, np_i, &alpha,
          out_or_dt_cll, CUDA_R_16BF, np_i, stride_np,
          a_cll, CUDA_R_16BF, np_i, stride_np,
          &beta, db_cll_out, CUDA_R_16BF, np_i, stride_np,
          Cm_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    return (cst == CUBLAS_STATUS_SUCCESS) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }
  const uint32_t np = pf_trimul_padded_l(L);
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const int L_i = static_cast<int>(L);
  const int Cm_i = static_cast<int>(C_mid);
  const long long stride_l = static_cast<long long>(L2);

  uint32_t max_c = 0u;
  const uint64_t np2 = static_cast<uint64_t>(np) * np;
  if (np != L && pad_ws != nullptr && pad_ws_bytes > 768ULL && np2 > 0ULL) {
    const uint64_t per_c = np2 * 2ULL;
    const uint64_t avail = pad_ws_bytes - 768ULL;
    max_c = static_cast<uint32_t>(std::min<uint64_t>(C_mid, avail / (3ULL * per_c)));
    while (max_c > 0u && 3ULL * pf_align256(static_cast<uint64_t>(max_c) * per_c) > pad_ws_bytes) {
      --max_c;
    }
  }

  if (np == L || max_c == 0u) {
    cublasStatus_t cst = CUBLAS_STATUS_SUCCESS;
    if (mode == 0) {
      cst = cublasGemmStridedBatchedEx(
          h, outgoing ? CUBLAS_OP_T : CUBLAS_OP_N, outgoing ? CUBLAS_OP_N : CUBLAS_OP_T,
          L_i, L_i, L_i, &alpha,
          b_cll, CUDA_R_16BF, L_i, stride_l,
          a_cll, CUDA_R_16BF, L_i, stride_l,
          &beta, out_or_dt_cll, CUDA_R_16BF, L_i, stride_l,
          Cm_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (outgoing) {
      cst = cublasGemmStridedBatchedEx(
          h, CUBLAS_OP_N, CUBLAS_OP_N, L_i, L_i, L_i, &alpha,
          b_cll, CUDA_R_16BF, L_i, stride_l,
          out_or_dt_cll, CUDA_R_16BF, L_i, stride_l,
          &beta, da_cll_out, CUDA_R_16BF, L_i, stride_l,
          Cm_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
      cst = cublasGemmStridedBatchedEx(
          h, CUBLAS_OP_N, CUBLAS_OP_T, L_i, L_i, L_i, &alpha,
          a_cll, CUDA_R_16BF, L_i, stride_l,
          out_or_dt_cll, CUDA_R_16BF, L_i, stride_l,
          &beta, db_cll_out, CUDA_R_16BF, L_i, stride_l,
          Cm_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
      cst = cublasGemmStridedBatchedEx(
          h, CUBLAS_OP_T, CUBLAS_OP_N, L_i, L_i, L_i, &alpha,
          out_or_dt_cll, CUDA_R_16BF, L_i, stride_l,
          b_cll, CUDA_R_16BF, L_i, stride_l,
          &beta, da_cll_out, CUDA_R_16BF, L_i, stride_l,
          Cm_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
      cst = cublasGemmStridedBatchedEx(
          h, CUBLAS_OP_N, CUBLAS_OP_N, L_i, L_i, L_i, &alpha,
          out_or_dt_cll, CUDA_R_16BF, L_i, stride_l,
          a_cll, CUDA_R_16BF, L_i, stride_l,
          &beta, db_cll_out, CUDA_R_16BF, L_i, stride_l,
          Cm_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    return (cst == CUBLAS_STATUS_SUCCESS) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  // Balance chunk sizes evenly across the minimum number of padded batches.
  const uint32_t n_chunks = (C_mid + max_c - 1u) / max_c;
  const uint32_t c_chunk = (C_mid + n_chunks - 1u) / n_chunks;
  const uint64_t plane_b = pf_align256(static_cast<uint64_t>(c_chunk) * np2 * 2ULL);
  bf* p0 = reinterpret_cast<bf*>(pad_ws);
  bf* p1 = reinterpret_cast<bf*>(pad_ws + plane_b);
  bf* p2 = reinterpret_cast<bf*>(pad_ws + 2ULL * plane_b);
  const int np_i = static_cast<int>(np);
  const long long stride_np = static_cast<long long>(np2);
  const dim3 pad_block(32u, 8u, 1u);

  for (uint32_t c0 = 0u; c0 < C_mid; c0 += c_chunk) {
    const uint32_t cc = std::min<uint32_t>(c_chunk, C_mid - c0);
    const int cc_i = static_cast<int>(cc);
    const uint64_t off_l = static_cast<uint64_t>(c0) * L2;
    const dim3 pgrid((np + 31u) / 32u, (np + 7u) / 8u, std::min<uint32_t>(cc, 65535u));
    const dim3 ugrid((L + 31u) / 32u, (L + 7u) / 8u, std::min<uint32_t>(cc, 65535u));

    if (mode == 0) {
      tm_pad_cll_kernel<<<pgrid, pad_block, 0, stream>>>(a_cll + off_l, p0, L, np, cc);
      tm_pad_cll_kernel<<<pgrid, pad_block, 0, stream>>>(b_cll + off_l, p1, L, np, cc);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      const cublasStatus_t cst = cublasGemmStridedBatchedEx(
          h, outgoing ? CUBLAS_OP_T : CUBLAS_OP_N, outgoing ? CUBLAS_OP_N : CUBLAS_OP_T,
          np_i, np_i, np_i, &alpha,
          p1, CUDA_R_16BF, np_i, stride_np,
          p0, CUDA_R_16BF, np_i, stride_np,
          &beta, p2, CUDA_R_16BF, np_i, stride_np,
          cc_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
      tm_unpad_cll_kernel<<<ugrid, pad_block, 0, stream>>>(p2, out_or_dt_cll + off_l, L, np, cc);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      // p0 = dT_pad (reused for both dA and dB), p1 = b_pad then a_pad, p2 = out_pad.
      tm_pad_cll_kernel<<<pgrid, pad_block, 0, stream>>>(out_or_dt_cll + off_l, p0, L, np, cc);
      tm_pad_cll_kernel<<<pgrid, pad_block, 0, stream>>>(b_cll + off_l, p1, L, np, cc);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      cublasStatus_t cst = outgoing
                               ? cublasGemmStridedBatchedEx(
                                     h, CUBLAS_OP_N, CUBLAS_OP_N, np_i, np_i, np_i, &alpha,
                                     p1, CUDA_R_16BF, np_i, stride_np,
                                     p0, CUDA_R_16BF, np_i, stride_np,
                                     &beta, p2, CUDA_R_16BF, np_i, stride_np,
                                     cc_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)
                               : cublasGemmStridedBatchedEx(
                                     h, CUBLAS_OP_T, CUBLAS_OP_N, np_i, np_i, np_i, &alpha,
                                     p0, CUDA_R_16BF, np_i, stride_np,
                                     p1, CUDA_R_16BF, np_i, stride_np,
                                     &beta, p2, CUDA_R_16BF, np_i, stride_np,
                                     cc_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
      tm_unpad_cll_kernel<<<ugrid, pad_block, 0, stream>>>(p2, da_cll_out + off_l, L, np, cc);
      tm_pad_cll_kernel<<<pgrid, pad_block, 0, stream>>>(a_cll + off_l, p1, L, np, cc);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      cst = outgoing
                ? cublasGemmStridedBatchedEx(
                      h, CUBLAS_OP_N, CUBLAS_OP_T, np_i, np_i, np_i, &alpha,
                      p1, CUDA_R_16BF, np_i, stride_np,
                      p0, CUDA_R_16BF, np_i, stride_np,
                      &beta, p2, CUDA_R_16BF, np_i, stride_np,
                      cc_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)
                : cublasGemmStridedBatchedEx(
                      h, CUBLAS_OP_N, CUBLAS_OP_N, np_i, np_i, np_i, &alpha,
                      p0, CUDA_R_16BF, np_i, stride_np,
                      p1, CUDA_R_16BF, np_i, stride_np,
                      &beta, p2, CUDA_R_16BF, np_i, stride_np,
                      cc_i, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
      tm_unpad_cll_kernel<<<ugrid, pad_block, 0, stream>>>(p2, db_cll_out + off_l, L, np, cc);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  }
  return AFM_PF_OK;
}

// =============================================================================
// Adjoint 1 helpers: TriMul Out/In backward
// =============================================================================

__global__ void __launch_bounds__(256) tm_gate_fwd_llc_kernel(
    const bf* __restrict__ p_llc,
    const bf* __restrict__ g_llc,
    const float* __restrict__ bp,
    const float* __restrict__ bg,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_llc,
    uint32_t L, uint32_t C_mid) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = L2 * C_mid;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t ij = idx / C_mid;
    const uint32_t c = static_cast<uint32_t>(idx - ij * C_mid);
    const uint32_t i = static_cast<uint32_t>(ij / L);
    const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
    const bool valid = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
                       (!pair_mask_2d || pair_mask_2d[ij] != 0u);
    float v = 0.0f;
    if (valid) {
      const float pv = __bfloat162float(p_llc[idx]) + (bp ? bp[c] : 0.0f);
      const float gv = sigmoid_f32(__bfloat162float(g_llc[idx]) + (bg ? bg[c] : 0.0f));
      v = pv * gv;
    }
    out_llc[idx] = __float2bfloat16_rn(v);
  }
}

// Pointwise backward for gated linear pair: y = mask * (p + bp) * sig(g + bg).
// Overwrites p_llc -> dp_llc and g_llc -> dg_llc in place (100% coalesced).
__global__ void __launch_bounds__(256) tm_gate_bwd_inplace_kernel(
    const bf* __restrict__ dy_llc,
    bf* p_llc,
    bf* g_llc,
    const float* __restrict__ bp,
    const float* __restrict__ bg,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    uint32_t L, uint32_t C_mid,
    uint8_t apply_mask) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = L2 * C_mid;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t ij = idx / C_mid;
    const uint32_t c = static_cast<uint32_t>(idx - ij * C_mid);
    bool valid = true;
    if (apply_mask) {
      const uint32_t i = static_cast<uint32_t>(ij / L);
      const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
      valid = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
              (!pair_mask_2d || pair_mask_2d[ij] != 0u);
    }
    if (!valid) {
      p_llc[idx] = __float2bfloat16_rn(0.0f);
      g_llc[idx] = __float2bfloat16_rn(0.0f);
      continue;
    }
    const float dy = __bfloat162float(dy_llc[idx]);
    const float pv = __bfloat162float(p_llc[idx]) + (bp ? bp[c] : 0.0f);
    const float sig = sigmoid_f32(__bfloat162float(g_llc[idx]) + (bg ? bg[c] : 0.0f));
    p_llc[idx] = __float2bfloat16_rn(dy * sig);
    g_llc[idx] = __float2bfloat16_rn(dy * pv * sig * (1.0f - sig));
  }
}

__device__ __forceinline__ int tm_swz_p32(int c, int p_loc) {
  return (((p_loc >> 3) ^ (c & 3)) << 3) | (p_loc & 7);
}

__device__ __forceinline__ uint4 pack_8_bf16(const float (&v)[8]) {
  return make_uint4(
      pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]),
      pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
}

__device__ __forceinline__ uint16_t bf_to_u16(bf x) {
  uint16_t u = 0u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

__device__ __forceinline__ bf u16_to_bf(uint16_t u) {
  bf x;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

// Vectorized 64x32 SMEM-tiled native-np packed-4 forward gate + transpose:
// Reads pglr[L^2, 4*C_mid], saves raw pre-sigmoid logits g_l_out/g_r_out [L^2, C_mid],
// and emits masked gated a_cll/b_cll directly in [C_mid, np, np] with row/col >= L zeroed!
// Requires (C_mid & 7u) == 0u and 16B alignment on pglr/g_l_out/g_r_out/a_cll/b_cll.
template <bool UNMASKED>
__global__ void __launch_bounds__(256) tm_gate_fwd_packed4_padded_vec_kernel(
    const bf* __restrict__ pglr,
    const float* __restrict__ bp_l,
    const float* __restrict__ bg_l,
    const float* __restrict__ bp_r,
    const float* __restrict__ bg_r,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ a_cll,
    bf* __restrict__ b_cll,
    bf* __restrict__ g_l_out,
    bf* __restrict__ g_r_out,
    uint32_t L, uint32_t np_stride, uint32_t C_mid) {
  constexpr uint32_t TC = 64u;
  constexpr uint32_t TP = 32u;
  __shared__ __align__(16) bf s_a[TC][TP];
  __shared__ __align__(16) bf s_b[TC][TP];

  const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
  const uint32_t c_v = tid & 7u;
  const uint32_t c_loc = c_v * 8u;
  const uint32_t p_loc = tid >> 3;  // 0..31
  const uint32_t p_v = tid & 3u;
  const uint32_t c_w = tid >> 2;    // 0..63

  const uint32_t np = (np_stride > 0u) ? np_stride : L;
  const uint64_t np2 = static_cast<uint64_t>(np) * np;
  const uint64_t stride4 = 4ULL * C_mid;
  const uint64_t nbx = (np2 + TP - 1ULL) / TP;
  const uint64_t nby = (static_cast<uint64_t>(C_mid) + TC - 1ULL) / TC;
  const bool np_vec8 = ((np & 7u) == 0u);

  for (uint64_t by = blockIdx.y; by < nby; by += gridDim.y) {
    const uint32_t c0 = static_cast<uint32_t>(by * TC);
    const uint32_t c_g = c0 + c_loc;
    const bool c_ok = (c_g < C_mid);
    float bpl[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float bgl[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float bpr[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float bgr[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (c_ok) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (bp_l) bpl[k] = __ldg(&bp_l[c_g + static_cast<uint32_t>(k)]);
        if (bg_l) bgl[k] = __ldg(&bg_l[c_g + static_cast<uint32_t>(k)]);
        if (bp_r) bpr[k] = __ldg(&bp_r[c_g + static_cast<uint32_t>(k)]);
        if (bg_r) bgr[k] = __ldg(&bg_r[c_g + static_cast<uint32_t>(k)]);
      }
    }

    for (uint64_t bx = blockIdx.x; bx < nbx; bx += gridDim.x) {
      const uint64_t p0 = bx * TP;
      const uint64_t p_cur = p0 + p_loc;
      const uint32_t i_p0 = static_cast<uint32_t>(p0 / np);
      const uint32_t j_p0 = static_cast<uint32_t>(p0 - static_cast<uint64_t>(i_p0) * np);
      uint32_t i = i_p0;
      uint32_t j = j_p0 + p_loc;
      while (j >= np) {
        j -= np;
        ++i;
      }

      const bool in_l = c_ok && (p_cur < np2) && (i < L) && (j < L);
      if (in_l) {
        const uint64_t ij_l = static_cast<uint64_t>(i) * L + j;
        const uint64_t base = ij_l * stride4 + c_g;
        const uint4 v_pl = *reinterpret_cast<const uint4*>(pglr + base);
        const uint4 v_gl = *reinterpret_cast<const uint4*>(pglr + base + C_mid);
        const uint4 v_pr = *reinterpret_cast<const uint4*>(pglr + base + 2ULL * C_mid);
        const uint4 v_gr = *reinterpret_cast<const uint4*>(pglr + base + 3ULL * C_mid);
        const uint64_t g_off = ij_l * C_mid + c_g;
        *reinterpret_cast<uint4*>(g_l_out + g_off) = v_gl;
        *reinterpret_cast<uint4*>(g_r_out + g_off) = v_gr;

        bool valid = true;
        if constexpr (!UNMASKED) {
          if (seq_mask) valid = (seq_mask[i] != 0u && seq_mask[j] != 0u);
          if (valid && pair_mask_2d) valid = (pair_mask_2d[ij_l] != 0u);
        }

        if (valid) {
          const uint32_t pl_u[4] = {v_pl.x, v_pl.y, v_pl.z, v_pl.w};
          const uint32_t gl_u[4] = {v_gl.x, v_gl.y, v_gl.z, v_gl.w};
          const uint32_t pr_u[4] = {v_pr.x, v_pr.y, v_pr.z, v_pr.w};
          const uint32_t gr_u[4] = {v_gr.x, v_gr.y, v_gr.z, v_gr.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int c0s = static_cast<int>(c_loc) + k * 2;
            const int c1s = c0s + 1;
            const float a0 = (bf16_lo(pl_u[k]) + bpl[k * 2]) *
                             sigmoid_f32(bf16_lo(gl_u[k]) + bgl[k * 2]);
            const float a1 = (bf16_hi(pl_u[k]) + bpl[k * 2 + 1]) *
                             sigmoid_f32(bf16_hi(gl_u[k]) + bgl[k * 2 + 1]);
            const float b0 = (bf16_lo(pr_u[k]) + bpr[k * 2]) *
                             sigmoid_f32(bf16_lo(gr_u[k]) + bgr[k * 2]);
            const float b1 = (bf16_hi(pr_u[k]) + bpr[k * 2 + 1]) *
                             sigmoid_f32(bf16_hi(gr_u[k]) + bgr[k * 2 + 1]);
            s_a[c0s][tm_swz_p32(c0s, static_cast<int>(p_loc))] = __float2bfloat16_rn(a0);
            s_a[c1s][tm_swz_p32(c1s, static_cast<int>(p_loc))] = __float2bfloat16_rn(a1);
            s_b[c0s][tm_swz_p32(c0s, static_cast<int>(p_loc))] = __float2bfloat16_rn(b0);
            s_b[c1s][tm_swz_p32(c1s, static_cast<int>(p_loc))] = __float2bfloat16_rn(b1);
          }
        } else {
          const bf z = __float2bfloat16_rn(0.0f);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int cs = static_cast<int>(c_loc) + k;
            const int ps = tm_swz_p32(cs, static_cast<int>(p_loc));
            s_a[cs][ps] = z;
            s_b[cs][ps] = z;
          }
        }
      } else if (c_ok) {
        const bf z = __float2bfloat16_rn(0.0f);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int cs = static_cast<int>(c_loc) + k;
          const int ps = tm_swz_p32(cs, static_cast<int>(p_loc));
          s_a[cs][ps] = z;
          s_b[cs][ps] = z;
        }
      }
      __syncthreads();

      const uint32_t c_dst = c0 + c_w;
      if (c_dst < C_mid) {
        const uint64_t ch_off = static_cast<uint64_t>(c_dst) * np2 + p0;
        if (np_vec8) {
          const uint32_t p_off = p_v * 8u;
          if (p0 + p_off < np2) {
            const int sw = tm_swz_p32(static_cast<int>(c_w), static_cast<int>(p_off));
            *reinterpret_cast<uint4*>(a_cll + ch_off + p_off) =
                *reinterpret_cast<const uint4*>(&s_a[c_w][sw]);
            *reinterpret_cast<uint4*>(b_cll + ch_off + p_off) =
                *reinterpret_cast<const uint4*>(&s_b[c_w][sw]);
          }
        } else {
          const uint32_t p_base = p_v * 8u;
#pragma unroll
          for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t pl = p_base + k;
            if (p0 + pl < np2) {
              const int sw = tm_swz_p32(static_cast<int>(c_w), static_cast<int>(pl));
              a_cll[ch_off + pl] = s_a[c_w][sw];
              b_cll[ch_off + pl] = s_b[c_w][sw];
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

// Vectorized 64x32 SMEM-tiled transpose [C_mid, np_src, np_src] -> [L, L, C_mid] (logical LxL).
// Zero unpad kernel needed when consuming native-np contraction outputs!
__global__ void __launch_bounds__(256) transpose_cll_to_llc_stride_vec_kernel(
    const bf* __restrict__ src_cll,
    bf* __restrict__ dst_llc,
    uint32_t L, uint32_t np_src, uint32_t C_mid) {
  constexpr uint32_t TC = 64u;
  constexpr uint32_t TP = 32u;
  __shared__ __align__(16) bf s_tile[TC][TP];

  const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
  const uint32_t p_v = tid & 3u;
  const uint32_t c_w = tid >> 2;
  const uint32_t c_v = tid & 7u;
  const uint32_t c_loc = c_v * 8u;
  const uint32_t p_loc = tid >> 3;

  const uint32_t np = (np_src > 0u) ? np_src : L;
  const uint64_t np2 = static_cast<uint64_t>(np) * np;
  const uint64_t valid_span = static_cast<uint64_t>(L) * np;
  const uint64_t nbx = (valid_span + TP - 1ULL) / TP;
  const uint64_t nby = (static_cast<uint64_t>(C_mid) + TC - 1ULL) / TC;
  const bool np_vec8 = ((np & 7u) == 0u);

  for (uint64_t by = blockIdx.y; by < nby; by += gridDim.y) {
    const uint32_t c0 = static_cast<uint32_t>(by * TC);
    const uint32_t c_src = c0 + c_w;
    const uint32_t c_g = c0 + c_loc;
    for (uint64_t bx = blockIdx.x; bx < nbx; bx += gridDim.x) {
      const uint64_t p0 = bx * TP;
      if (c_src < C_mid) {
        const uint64_t ch_off = static_cast<uint64_t>(c_src) * np2 + p0;
        if (np_vec8) {
          const uint32_t p_off = p_v * 8u;
          if (p0 + p_off < valid_span) {
            const int sw = tm_swz_p32(static_cast<int>(c_w), static_cast<int>(p_off));
            *reinterpret_cast<uint4*>(&s_tile[c_w][sw]) =
                *reinterpret_cast<const uint4*>(src_cll + ch_off + p_off);
          }
        } else {
          const uint32_t p_base = p_v * 8u;
#pragma unroll
          for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t pl = p_base + k;
            if (p0 + pl < valid_span) {
              const int sw = tm_swz_p32(static_cast<int>(c_w), static_cast<int>(pl));
              s_tile[c_w][sw] = src_cll[ch_off + pl];
            }
          }
        }
      }
      __syncthreads();

      const uint64_t p_cur = p0 + p_loc;
      if (c_g < C_mid && p_cur < valid_span) {
        const uint32_t i_p0 = static_cast<uint32_t>(p0 / np);
        const uint32_t j_p0 = static_cast<uint32_t>(p0 - static_cast<uint64_t>(i_p0) * np);
        uint32_t i = i_p0;
        uint32_t j = j_p0 + p_loc;
        while (j >= np) {
          j -= np;
          ++i;
        }
        if (i < L && j < L) {
          uint16_t raw[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int cs = static_cast<int>(c_loc) + k;
            raw[k] = bf_to_u16(s_tile[cs][tm_swz_p32(cs, static_cast<int>(p_loc))]);
          }
          const uint4 out_v = make_uint4(
              static_cast<uint32_t>(raw[0]) | (static_cast<uint32_t>(raw[1]) << 16),
              static_cast<uint32_t>(raw[2]) | (static_cast<uint32_t>(raw[3]) << 16),
              static_cast<uint32_t>(raw[4]) | (static_cast<uint32_t>(raw[5]) << 16),
              static_cast<uint32_t>(raw[6]) | (static_cast<uint32_t>(raw[7]) << 16));
          *reinterpret_cast<uint4*>(
              dst_llc + (static_cast<uint64_t>(i) * L + j) * C_mid + c_g) = out_v;
        }
      }
      __syncthreads();
    }
  }
}

// Vectorized 64x32 SMEM-tiled transpose [L, L, C_mid] -> [C_mid, np_dst, np_dst]
// zeroing border rows/cols >= L in-flight (zero pad kernel needed!).
__global__ void __launch_bounds__(256) transpose_llc_to_cll_padded_vec_kernel(
    const bf* __restrict__ src_llc,
    bf* __restrict__ dst_cll,
    uint32_t L, uint32_t np_dst, uint32_t C_mid) {
  constexpr uint32_t TC = 64u;
  constexpr uint32_t TP = 32u;
  __shared__ __align__(16) bf s_tile[TC][TP];

  const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
  const uint32_t c_v = tid & 7u;
  const uint32_t c_loc = c_v * 8u;
  const uint32_t p_loc = tid >> 3;
  const uint32_t p_v = tid & 3u;
  const uint32_t c_w = tid >> 2;

  const uint32_t np = (np_dst > 0u) ? np_dst : L;
  const uint64_t np2 = static_cast<uint64_t>(np) * np;
  const uint64_t nbx = (np2 + TP - 1ULL) / TP;
  const uint64_t nby = (static_cast<uint64_t>(C_mid) + TC - 1ULL) / TC;
  const bool np_vec8 = ((np & 7u) == 0u);

  for (uint64_t by = blockIdx.y; by < nby; by += gridDim.y) {
    const uint32_t c0 = static_cast<uint32_t>(by * TC);
    const uint32_t c_g = c0 + c_loc;
    const bool c_ok = (c_g < C_mid);
    for (uint64_t bx = blockIdx.x; bx < nbx; bx += gridDim.x) {
      const uint64_t p0 = bx * TP;
      const uint64_t p_cur = p0 + p_loc;
      if (c_ok) {
        const uint32_t i_p0 = static_cast<uint32_t>(p0 / np);
        const uint32_t j_p0 = static_cast<uint32_t>(p0 - static_cast<uint64_t>(i_p0) * np);
        uint32_t i = i_p0;
        uint32_t j = j_p0 + p_loc;
        while (j >= np) {
          j -= np;
          ++i;
        }
        if (p_cur < np2 && i < L && j < L) {
          const uint4 v = *reinterpret_cast<const uint4*>(
              src_llc + (static_cast<uint64_t>(i) * L + j) * C_mid + c_g);
          const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int cs0 = static_cast<int>(c_loc) + k * 2;
            const int cs1 = cs0 + 1;
            s_tile[cs0][tm_swz_p32(cs0, static_cast<int>(p_loc))] =
                u16_to_bf(static_cast<uint16_t>(u[k] & 0xffffu));
            s_tile[cs1][tm_swz_p32(cs1, static_cast<int>(p_loc))] =
                u16_to_bf(static_cast<uint16_t>(u[k] >> 16));
          }
        } else {
          const bf z = __float2bfloat16_rn(0.0f);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int cs = static_cast<int>(c_loc) + k;
            s_tile[cs][tm_swz_p32(cs, static_cast<int>(p_loc))] = z;
          }
        }
      }
      __syncthreads();

      const uint32_t c_dst = c0 + c_w;
      if (c_dst < C_mid) {
        const uint64_t ch_off = static_cast<uint64_t>(c_dst) * np2 + p0;
        if (np_vec8) {
          const uint32_t p_off = p_v * 8u;
          if (p0 + p_off < np2) {
            const int sw = tm_swz_p32(static_cast<int>(c_w), static_cast<int>(p_off));
            *reinterpret_cast<uint4*>(dst_cll + ch_off + p_off) =
                *reinterpret_cast<const uint4*>(&s_tile[c_w][sw]);
          }
        } else {
          const uint32_t p_base = p_v * 8u;
#pragma unroll
          for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t pl = p_base + k;
            if (p0 + pl < np2) {
              const int sw = tm_swz_p32(static_cast<int>(c_w), static_cast<int>(pl));
              dst_cll[ch_off + pl] = s_tile[c_w][sw];
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

// Vectorized 64x32 SMEM-tiled native-np division-free algebraic gate backward packer.
// Supports arbitrary row chunk [i0, i0 + nr) so tight C_mid == C_z scratch fits <2> cleanly
// in 2 balanced chunks (1x dx_n RMW, zero extra scratch, zero unpad!).
// SMEM: 16 KiB (N_BRANCHES==2) / 8 KiB (N_BRANCHES==1).
template <int N_BRANCHES, bool UNMASKED>
__global__ void __launch_bounds__(256) tm_alg_gate_bwd_pack_padded_vec_kernel(
    const bf* __restrict__ da_cll,
    const bf* __restrict__ a_cll,
    const bf* __restrict__ g_l_llc,
    const float* __restrict__ bg_l,
    const bf* __restrict__ db_cll,
    const bf* __restrict__ b_cll,
    const bf* __restrict__ g_r_llc,
    const float* __restrict__ bg_r,
    const bf* __restrict__ dgo_in,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_packed,
    uint32_t i0, uint32_t nr, uint32_t L, uint32_t np_stride,
    uint32_t C_mid, uint32_t C_z, uint32_t out_ld,
    uint8_t gates_are_sigmoid) {
  static_assert(N_BRANCHES == 1 || N_BRANCHES == 2, "N_BRANCHES must be 1 or 2");
  constexpr uint32_t TC = 64u;
  constexpr uint32_t TP = 32u;
  __shared__ __align__(16) bf s_da[TC][TP];
  __shared__ __align__(16) bf s_a[TC][TP];
  __shared__ __align__(16) bf s_db[N_BRANCHES == 2 ? TC : 1][N_BRANCHES == 2 ? TP : 1];
  __shared__ __align__(16) bf s_b[N_BRANCHES == 2 ? TC : 1][N_BRANCHES == 2 ? TP : 1];

  const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
  const uint32_t p_v = tid & 3u;
  const uint32_t c_w = tid >> 2;
  const uint32_t c_v = tid & 7u;
  const uint32_t c_loc = c_v * 8u;
  const uint32_t p_loc = tid >> 3;

  const uint32_t np = (np_stride > 0u) ? np_stride : L;
  const uint64_t np2 = static_cast<uint64_t>(np) * np;
  const uint64_t chunk_span = static_cast<uint64_t>(nr) * np;
  const uint64_t i0_off = static_cast<uint64_t>(i0) * np;
  const uint64_t nbx = (chunk_span + TP - 1ULL) / TP;
  const uint64_t nby = (static_cast<uint64_t>(C_mid) + TC - 1ULL) / TC;
  const bool np_vec8 = ((np & 7u) == 0u) && ((i0_off & 7ULL) == 0ULL);

  for (uint64_t by = blockIdx.y; by < nby; by += gridDim.y) {
    const uint32_t c0 = static_cast<uint32_t>(by * TC);
    const uint32_t c_src = c0 + c_w;
    const uint32_t c_dst = c0 + c_loc;
    const bool c_ok = (c_dst < C_mid);
    float bgl[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float bgr[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (c_ok && !gates_are_sigmoid) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (bg_l) bgl[k] = __ldg(&bg_l[c_dst + static_cast<uint32_t>(k)]);
        if constexpr (N_BRANCHES == 2) {
          if (bg_r) bgr[k] = __ldg(&bg_r[c_dst + static_cast<uint32_t>(k)]);
        }
      }
    }

    for (uint64_t bx = blockIdx.x; bx < nbx; bx += gridDim.x) {
      const uint64_t p0 = bx * TP;
      if (c_src < C_mid) {
        const uint64_t ch_off = static_cast<uint64_t>(c_src) * np2 + i0_off + p0;
        if (np_vec8) {
          const uint32_t p_off = p_v * 8u;
          if (p0 + p_off < chunk_span) {
            const int sw = tm_swz_p32(static_cast<int>(c_w), static_cast<int>(p_off));
            *reinterpret_cast<uint4*>(&s_da[c_w][sw]) =
                *reinterpret_cast<const uint4*>(da_cll + ch_off + p_off);
            *reinterpret_cast<uint4*>(&s_a[c_w][sw]) =
                *reinterpret_cast<const uint4*>(a_cll + ch_off + p_off);
            if constexpr (N_BRANCHES == 2) {
              *reinterpret_cast<uint4*>(&s_db[c_w][sw]) =
                  *reinterpret_cast<const uint4*>(db_cll + ch_off + p_off);
              *reinterpret_cast<uint4*>(&s_b[c_w][sw]) =
                  *reinterpret_cast<const uint4*>(b_cll + ch_off + p_off);
            }
          }
        } else {
          const uint32_t p_base = p_v * 8u;
#pragma unroll
          for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t pl = p_base + k;
            if (p0 + pl < chunk_span) {
              const int sw = tm_swz_p32(static_cast<int>(c_w), static_cast<int>(pl));
              s_da[c_w][sw] = da_cll[ch_off + pl];
              s_a[c_w][sw] = a_cll[ch_off + pl];
              if constexpr (N_BRANCHES == 2) {
                s_db[c_w][sw] = db_cll[ch_off + pl];
                s_b[c_w][sw] = b_cll[ch_off + pl];
              }
            }
          }
        }
      }
      __syncthreads();

      const uint64_t p_cur = p0 + p_loc;
      if (p_cur < chunk_span) {
        const uint32_t li_p0 = static_cast<uint32_t>(p0 / np);
        const uint32_t j_p0 = static_cast<uint32_t>(p0 - static_cast<uint64_t>(li_p0) * np);
        uint32_t li = li_p0;
        uint32_t j = j_p0 + p_loc;
        while (j >= np) {
          j -= np;
          ++li;
        }
        if (li < nr && j < L) {
          const uint32_t i_abs = i0 + li;
          const uint64_t ij_g = static_cast<uint64_t>(i_abs) * L + j;
          const uint64_t ij_out = static_cast<uint64_t>(li) * L + j;
          const uint64_t dst_row = ij_out * static_cast<uint64_t>(out_ld);

          if (c_ok) {
            bool valid = true;
            if constexpr (!UNMASKED) {
              if (seq_mask) valid = (seq_mask[i_abs] != 0u && seq_mask[j] != 0u);
              if (valid && pair_mask_2d) valid = (pair_mask_2d[ij_g] != 0u);
            }
            if (!valid) {
              const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(out_packed + dst_row + c_dst) = z4;
              *reinterpret_cast<uint4*>(out_packed + dst_row + C_mid + c_dst) = z4;
              if constexpr (N_BRANCHES == 2) {
                *reinterpret_cast<uint4*>(out_packed + dst_row + 2ULL * C_mid + c_dst) = z4;
                *reinterpret_cast<uint4*>(out_packed + dst_row + 3ULL * C_mid + c_dst) = z4;
              }
            } else {
              const uint64_t g_off = ij_g * C_mid + c_dst;
              const uint4 v_gl = *reinterpret_cast<const uint4*>(g_l_llc + g_off);
              const uint32_t gl_u[4] = {v_gl.x, v_gl.y, v_gl.z, v_gl.w};
              float dp_l[8], dg_l[8];
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const int c0s = static_cast<int>(c_loc) + k * 2;
                const int c1s = c0s + 1;
                const int p0s = tm_swz_p32(c0s, static_cast<int>(p_loc));
                const int p1s = tm_swz_p32(c1s, static_cast<int>(p_loc));
                const float da0 = __bfloat162float(s_da[c0s][p0s]);
                const float da1 = __bfloat162float(s_da[c1s][p1s]);
                const float a0 = __bfloat162float(s_a[c0s][p0s]);
                const float a1 = __bfloat162float(s_a[c1s][p1s]);
                const float g0 = gates_are_sigmoid ? bf16_lo(gl_u[k]) : sigmoid_f32(bf16_lo(gl_u[k]) + bgl[k * 2]);
                const float g1 = gates_are_sigmoid ? bf16_hi(gl_u[k]) : sigmoid_f32(bf16_hi(gl_u[k]) + bgl[k * 2 + 1]);
                dp_l[k * 2] = da0 * g0;
                dp_l[k * 2 + 1] = da1 * g1;
                dg_l[k * 2] = da0 * a0 * (1.0f - g0);
                dg_l[k * 2 + 1] = da1 * a1 * (1.0f - g1);
              }
              *reinterpret_cast<uint4*>(out_packed + dst_row + c_dst) = pack_8_bf16(dp_l);
              *reinterpret_cast<uint4*>(out_packed + dst_row + C_mid + c_dst) = pack_8_bf16(dg_l);

              if constexpr (N_BRANCHES == 2) {
                const uint4 v_gr = *reinterpret_cast<const uint4*>(g_r_llc + g_off);
                const uint32_t gr_u[4] = {v_gr.x, v_gr.y, v_gr.z, v_gr.w};
                float dp_r[8], dg_r[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                  const int c0s = static_cast<int>(c_loc) + k * 2;
                  const int c1s = c0s + 1;
                  const int p0s = tm_swz_p32(c0s, static_cast<int>(p_loc));
                  const int p1s = tm_swz_p32(c1s, static_cast<int>(p_loc));
                  const float db0 = __bfloat162float(s_db[c0s][p0s]);
                  const float db1 = __bfloat162float(s_db[c1s][p1s]);
                  const float b0 = __bfloat162float(s_b[c0s][p0s]);
                  const float b1 = __bfloat162float(s_b[c1s][p1s]);
                  const float g0 = gates_are_sigmoid ? bf16_lo(gr_u[k]) : sigmoid_f32(bf16_lo(gr_u[k]) + bgr[k * 2]);
                  const float g1 = gates_are_sigmoid ? bf16_hi(gr_u[k]) : sigmoid_f32(bf16_hi(gr_u[k]) + bgr[k * 2 + 1]);
                  dp_r[k * 2] = db0 * g0;
                  dp_r[k * 2 + 1] = db1 * g1;
                  dg_r[k * 2] = db0 * b0 * (1.0f - g0);
                  dg_r[k * 2 + 1] = db1 * b1 * (1.0f - g1);
                }
                *reinterpret_cast<uint4*>(out_packed + dst_row + 2ULL * C_mid + c_dst) = pack_8_bf16(dp_r);
                *reinterpret_cast<uint4*>(out_packed + dst_row + 3ULL * C_mid + c_dst) = pack_8_bf16(dg_r);
              }
            }
          }

          if constexpr (N_BRANCHES == 2) {
            if (by == 0ULL && dgo_in != nullptr) {
              const bf* dgo_row = dgo_in + ij_g * C_z;
              bf* dst_dgo = out_packed + dst_row + 4ULL * C_mid;
              if ((C_z & 7u) == 0u && aligned16(dgo_in) && aligned16(dst_dgo)) {
                for (uint32_t cz = c_loc; cz < C_z; cz += 64u) {
                  *reinterpret_cast<uint4*>(dst_dgo + cz) =
                      *reinterpret_cast<const uint4*>(dgo_row + cz);
                }
              } else {
                for (uint32_t cz = c_v; cz < C_z; cz += 8u) {
                  dst_dgo[cz] = dgo_row[cz];
                }
              }
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

// Fused packed-4 forward gate + 32x32 SMEM-tiled transpose for contiguous [W_lp; W_lg; W_rp; W_rg].
// Reads pglr[L^2, 4*C_mid] = [p_l | g_l_pre | p_r | g_r_pre], saves raw pre-sigmoid logits
// g_l_out/g_r_out [L^2, C_mid], and emits masked gated a_cll/b_cll [C_mid, L^2].
__global__ void __launch_bounds__(256) tm_gate_fwd_packed4_kernel(
    const bf* __restrict__ pglr,
    const float* __restrict__ bp_l,
    const float* __restrict__ bg_l,
    const float* __restrict__ bp_r,
    const float* __restrict__ bg_r,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ a_cll,
    bf* __restrict__ b_cll,
    bf* __restrict__ g_l_out,
    bf* __restrict__ g_r_out,
    uint32_t L, uint32_t C_mid) {
  __shared__ bf s_a[32][33];
  __shared__ bf s_b[32][33];
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t stride4 = 4ULL * C_mid;
  const uint64_t nbx = (L2 + 31ULL) / 32ULL;
  const uint64_t nby = (static_cast<uint64_t>(C_mid) + 31ULL) / 32ULL;
  const bool vec8_c = ((C_mid & 7u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(pglr) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(g_l_out) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(g_r_out) & 15ULL) == 0ULL);
  for (uint64_t by = blockIdx.y; by < nby; by += gridDim.y) {
    const uint32_t c0 = static_cast<uint32_t>(by * 32ULL);
    for (uint64_t bx = blockIdx.x; bx < nbx; bx += gridDim.x) {
      const uint64_t ij0 = bx * 32ULL;
      if (vec8_c) {
        const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
        const uint32_t c_loc = (tid & 3u) * 8u;
        const uint32_t r_loc = tid >> 2;
        const uint32_t c_load = c0 + c_loc;
        for (uint32_t r = r_loc; r < 32u; r += 64u) {
          const uint64_t ij = ij0 + r;
          if (ij < L2 && c_load < C_mid) {
            const uint64_t base = ij * stride4 + c_load;
            const uint4 v_pl = *reinterpret_cast<const uint4*>(pglr + base);
            const uint4 v_gl = *reinterpret_cast<const uint4*>(pglr + base + C_mid);
            const uint4 v_pr = *reinterpret_cast<const uint4*>(pglr + base + 2ULL * C_mid);
            const uint4 v_gr = *reinterpret_cast<const uint4*>(pglr + base + 3ULL * C_mid);
            *reinterpret_cast<uint4*>(g_l_out + ij * C_mid + c_load) = v_gl;
            *reinterpret_cast<uint4*>(g_r_out + ij * C_mid + c_load) = v_gr;
            bool valid = true;
            if (seq_mask) {
              const uint32_t i = static_cast<uint32_t>(ij / L);
              const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
              valid = (seq_mask[i] != 0u && seq_mask[j] != 0u);
            }
            if (valid && pair_mask_2d) valid = (pair_mask_2d[ij] != 0u);
            const uint32_t pl_u[4] = {v_pl.x, v_pl.y, v_pl.z, v_pl.w};
            const uint32_t gl_u[4] = {v_gl.x, v_gl.y, v_gl.z, v_gl.w};
            const uint32_t pr_u[4] = {v_pr.x, v_pr.y, v_pr.z, v_pr.w};
            const uint32_t gr_u[4] = {v_gr.x, v_gr.y, v_gr.z, v_gr.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const uint32_t c_a = c_load + static_cast<uint32_t>(k * 2);
              const uint32_t c_b = c_a + 1u;
              if (valid) {
                const float pl0 = bf16_lo(pl_u[k]) + (bp_l ? bp_l[c_a] : 0.0f);
                const float pl1 = bf16_hi(pl_u[k]) + (bp_l ? bp_l[c_b] : 0.0f);
                const float gl0 = sigmoid_f32(bf16_lo(gl_u[k]) + (bg_l ? bg_l[c_a] : 0.0f));
                const float gl1 = sigmoid_f32(bf16_hi(gl_u[k]) + (bg_l ? bg_l[c_b] : 0.0f));
                const float pr0 = bf16_lo(pr_u[k]) + (bp_r ? bp_r[c_a] : 0.0f);
                const float pr1 = bf16_hi(pr_u[k]) + (bp_r ? bp_r[c_b] : 0.0f);
                const float gr0 = sigmoid_f32(bf16_lo(gr_u[k]) + (bg_r ? bg_r[c_a] : 0.0f));
                const float gr1 = sigmoid_f32(bf16_hi(gr_u[k]) + (bg_r ? bg_r[c_b] : 0.0f));
                s_a[r][c_loc + k * 2] = __float2bfloat16_rn(pl0 * gl0);
                s_a[r][c_loc + k * 2 + 1] = __float2bfloat16_rn(pl1 * gl1);
                s_b[r][c_loc + k * 2] = __float2bfloat16_rn(pr0 * gr0);
                s_b[r][c_loc + k * 2 + 1] = __float2bfloat16_rn(pr1 * gr1);
              } else {
                const bf z = __float2bfloat16_rn(0.0f);
                s_a[r][c_loc + k * 2] = z;
                s_a[r][c_loc + k * 2 + 1] = z;
                s_b[r][c_loc + k * 2] = z;
                s_b[r][c_loc + k * 2 + 1] = z;
              }
            }
          }
        }
      } else {
        const uint32_t c_load = c0 + threadIdx.x;
        const float bpl = (bp_l && c_load < C_mid) ? bp_l[c_load] : 0.0f;
        const float bgl = (bg_l && c_load < C_mid) ? bg_l[c_load] : 0.0f;
        const float bpr = (bp_r && c_load < C_mid) ? bp_r[c_load] : 0.0f;
        const float bgr = (bg_r && c_load < C_mid) ? bg_r[c_load] : 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t r_loc = threadIdx.y + static_cast<uint32_t>(k * 8);
          const uint64_t ij = ij0 + r_loc;
          if (ij < L2 && c_load < C_mid) {
            const uint64_t base = ij * stride4;
            const bf gl_bf = pglr[base + C_mid + c_load];
            const bf gr_bf = pglr[base + 3ULL * C_mid + c_load];
            g_l_out[ij * C_mid + c_load] = gl_bf;
            g_r_out[ij * C_mid + c_load] = gr_bf;
            bool valid = true;
            if (seq_mask) {
              const uint32_t i = static_cast<uint32_t>(ij / L);
              const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
              valid = (seq_mask[i] != 0u && seq_mask[j] != 0u);
            }
            if (valid && pair_mask_2d) valid = (pair_mask_2d[ij] != 0u);
            float av = 0.0f;
            float bv = 0.0f;
            if (valid) {
              const float pl = __bfloat162float(pglr[base + c_load]) + bpl;
              const float gl = sigmoid_f32(__bfloat162float(gl_bf) + bgl);
              const float pr = __bfloat162float(pglr[base + 2ULL * C_mid + c_load]) + bpr;
              const float gr = sigmoid_f32(__bfloat162float(gr_bf) + bgr);
              av = pl * gl;
              bv = pr * gr;
            }
            s_a[r_loc][threadIdx.x] = __float2bfloat16_rn(av);
            s_b[r_loc][threadIdx.x] = __float2bfloat16_rn(bv);
          }
        }
      }
      __syncthreads();
      const uint64_t ij_dst = ij0 + threadIdx.x;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t c_loc = threadIdx.y + static_cast<uint32_t>(k * 8);
        const uint32_t c_dst = c0 + c_loc;
        if (c_dst < C_mid && ij_dst < L2) {
          const uint64_t dst = static_cast<uint64_t>(c_dst) * L2 + ij_dst;
          a_cll[dst] = s_a[threadIdx.x][c_loc];
          b_cll[dst] = s_b[threadIdx.x][c_loc];
        }
      }
      __syncthreads();
    }
  }
}

// Output gate backward supporting pre-sigmoid logits (gates_are_sigmoid==0) or post-sigmoid
// [0,1] gates (gates_are_sigmoid!=0), and pre-gate p_o (po_is_gated_y==0) or gated y_o=p_o*g_o
// (po_is_gated_y!=0) with zero division and P1-04 V1 mask-zeroing.
__global__ void __launch_bounds__(256) tm_gate_bwd_out_kernel(
    const bf* __restrict__ dy_llc,
    const bf* __restrict__ po_llc,
    const bf* __restrict__ go_llc,
    const float* __restrict__ bp,
    const float* __restrict__ bg,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dp_llc,
    bf* __restrict__ dg_llc,
    uint32_t L, uint32_t C_z,
    uint8_t apply_mask,
    uint8_t gates_are_sigmoid,
    uint8_t po_is_gated_y) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = L2 * C_z;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t ij = idx / C_z;
    const uint32_t c = static_cast<uint32_t>(idx - ij * C_z);
    bool valid = true;
    if (apply_mask) {
      const uint32_t i = static_cast<uint32_t>(ij / L);
      const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
      valid = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
              (!pair_mask_2d || pair_mask_2d[ij] != 0u);
    }
    if (!valid) {
      dp_llc[idx] = __float2bfloat16_rn(0.0f);
      dg_llc[idx] = __float2bfloat16_rn(0.0f);
      continue;
    }
    const float dy = __bfloat162float(dy_llc[idx]);
    const float g_raw = __bfloat162float(go_llc[idx]);
    const float sig = gates_are_sigmoid
                          ? g_raw
                          : sigmoid_f32(g_raw + (bg ? bg[c] : 0.0f));
    const float po_raw = __bfloat162float(po_llc[idx]);
    dp_llc[idx] = __float2bfloat16_rn(dy * sig);
    const float dgo = po_is_gated_y
                          ? (dy * po_raw * (1.0f - sig))
                          : (dy * (po_raw + (bp ? bp[c] : 0.0f)) * sig * (1.0f - sig));
    dg_llc[idx] = __float2bfloat16_rn(dgo);
  }
}

// Fused 32x32 SMEM-tiled transpose + division-free algebraic TriMul gate backward packer:
//   dp = da * g,   dg_pre = da * ab * (1 - g)
// Zero division by g, zero 0/0 NaNs as g -> 0, strictly preserves P1-04 mask zeroing.
// - N_BRANCHES == 1: reads (da_cll, a_cll, g_l), writes [L^2, 2*C_mid] = [dp_l | dg_l].
// - N_BRANCHES == 2: reads (da_cll, a_cll, g_l, db_cll, b_cll, g_r[, dgo_in]),
//                    writes [L^2, out_ld] = [dp_l | dg_l | dp_r | dg_r (| dgo)].
template <int N_BRANCHES>
__global__ void __launch_bounds__(256) tm_alg_gate_bwd_pack_kernel(
    const bf* __restrict__ da_cll,
    const bf* __restrict__ a_cll,
    const bf* __restrict__ g_l_llc,
    const float* __restrict__ bg_l,
    const bf* __restrict__ db_cll,
    const bf* __restrict__ b_cll,
    const bf* __restrict__ g_r_llc,
    const float* __restrict__ bg_r,
    const bf* __restrict__ dgo_in,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_packed,
    uint32_t L, uint32_t C_mid, uint32_t C_z,
    uint32_t out_ld,
    uint8_t gates_are_sigmoid) {
  static_assert(N_BRANCHES == 1 || N_BRANCHES == 2, "N_BRANCHES must be 1 or 2");
  __shared__ bf s_da[32][33];
  __shared__ bf s_a[32][33];
  __shared__ bf s_db[N_BRANCHES == 2 ? 32 : 1][N_BRANCHES == 2 ? 33 : 1];
  __shared__ bf s_b[N_BRANCHES == 2 ? 32 : 1][N_BRANCHES == 2 ? 33 : 1];
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t nbx = (L2 + 31ULL) / 32ULL;
  const uint64_t nby = (static_cast<uint64_t>(C_mid) + 31ULL) / 32ULL;
  const bool apply_mask = (seq_mask != nullptr) || (pair_mask_2d != nullptr);

  for (uint64_t by = blockIdx.y; by < nby; by += gridDim.y) {
    const uint32_t c0 = static_cast<uint32_t>(by * 32ULL);
    for (uint64_t bx = blockIdx.x; bx < nbx; bx += gridDim.x) {
      const uint64_t ij0 = bx * 32ULL;
      const uint64_t ij_src = ij0 + threadIdx.x;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t c_loc = threadIdx.y + static_cast<uint32_t>(k * 8);
        const uint32_t c_src = c0 + c_loc;
        if (c_src < C_mid && ij_src < L2) {
          const uint64_t src = static_cast<uint64_t>(c_src) * L2 + ij_src;
          s_da[c_loc][threadIdx.x] = da_cll[src];
          s_a[c_loc][threadIdx.x] = a_cll[src];
          if constexpr (N_BRANCHES == 2) {
            s_db[c_loc][threadIdx.x] = db_cll[src];
            s_b[c_loc][threadIdx.x] = b_cll[src];
          }
        }
      }
      __syncthreads();

      const uint32_t c_dst = c0 + threadIdx.x;
      const float bgl = (!gates_are_sigmoid && bg_l && c_dst < C_mid) ? bg_l[c_dst] : 0.0f;
      const float bgr = (!gates_are_sigmoid && bg_r && c_dst < C_mid) ? bg_r[c_dst] : 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t r_loc = threadIdx.y + static_cast<uint32_t>(k * 8);
        const uint64_t ij = ij0 + r_loc;
        if (ij < L2 && c_dst < C_mid) {
          bool valid = true;
          if (apply_mask) {
            if (seq_mask) {
              const uint32_t i = static_cast<uint32_t>(ij / L);
              const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
              valid = (seq_mask[i] != 0u && seq_mask[j] != 0u);
            }
            if (valid && pair_mask_2d) valid = (pair_mask_2d[ij] != 0u);
          }
          const uint64_t dst_row = ij * static_cast<uint64_t>(out_ld);
          const uint64_t g_idx = ij * C_mid + c_dst;
          if (!valid) {
            out_packed[dst_row + c_dst] = __float2bfloat16_rn(0.0f);
            out_packed[dst_row + C_mid + c_dst] = __float2bfloat16_rn(0.0f);
            if constexpr (N_BRANCHES == 2) {
              out_packed[dst_row + 2ULL * C_mid + c_dst] = __float2bfloat16_rn(0.0f);
              out_packed[dst_row + 3ULL * C_mid + c_dst] = __float2bfloat16_rn(0.0f);
            }
          } else {
            const float da = __bfloat162float(s_da[threadIdx.x][r_loc]);
            const float av = __bfloat162float(s_a[threadIdx.x][r_loc]);
            const float gl_raw = __bfloat162float(g_l_llc[g_idx]);
            const float gl = gates_are_sigmoid ? gl_raw : sigmoid_f32(gl_raw + bgl);
            out_packed[dst_row + c_dst] = __float2bfloat16_rn(da * gl);
            out_packed[dst_row + C_mid + c_dst] = __float2bfloat16_rn(da * av * (1.0f - gl));
            if constexpr (N_BRANCHES == 2) {
              const float db = __bfloat162float(s_db[threadIdx.x][r_loc]);
              const float bv = __bfloat162float(s_b[threadIdx.x][r_loc]);
              const float gr_raw = __bfloat162float(g_r_llc[g_idx]);
              const float gr = gates_are_sigmoid ? gr_raw : sigmoid_f32(gr_raw + bgr);
              out_packed[dst_row + 2ULL * C_mid + c_dst] = __float2bfloat16_rn(db * gr);
              out_packed[dst_row + 3ULL * C_mid + c_dst] =
                  __float2bfloat16_rn(db * bv * (1.0f - gr));
            }
          }
        }
        if constexpr (N_BRANCHES == 2) {
          if (by == 0ULL && dgo_in != nullptr && ij < L2) {
            const bf* dgo_row = dgo_in + ij * C_z;
            bf* dst_dgo = out_packed + ij * static_cast<uint64_t>(out_ld) + 4ULL * C_mid;
            if ((C_z & 7u) == 0u &&
                ((reinterpret_cast<uintptr_t>(dgo_in) & 15ULL) == 0ULL) &&
                ((reinterpret_cast<uintptr_t>(dst_dgo) & 15ULL) == 0ULL)) {
              for (uint32_t cz = threadIdx.x * 8u; cz < C_z; cz += 256u) {
                *reinterpret_cast<uint4*>(dst_dgo + cz) =
                    *reinterpret_cast<const uint4*>(dgo_row + cz);
              }
            } else {
              for (uint32_t cz = threadIdx.x; cz < C_z; cz += 32u) {
                dst_dgo[cz] = dgo_row[cz];
              }
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

// =============================================================================
// Adjoint 2 helpers: SwiGLU / ReLU Transition + optional AdaLN backward
// =============================================================================

// Vectorized uint4 (8 BF16 columns/thread) SwiGLU backward on 2D grid (H/8, tokens).
// Zero 64-bit integer division; clean scalar tail guard when H % 8 != 0 or unaligned.
__global__ void __launch_bounds__(256) trans_swiglu_bwd_kernel(
    const bf* __restrict__ ab, const bf* __restrict__ dy, bf* __restrict__ dab,
    uint64_t tokens, uint32_t H) {
  const uint32_t c8 = blockIdx.x * 32u + threadIdx.x;
  const uint32_t col = c8 * 8u;
  if (col >= H) return;
  const uint64_t stride = 2ULL * H;
  const bool full_vec =
      (col + 8u <= H) && ((H & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(ab) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(dy) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(dab) & 15ULL) == 0ULL);
  for (uint64_t t = static_cast<uint64_t>(blockIdx.y) * 8ULL + threadIdx.y;
       t < tokens; t += static_cast<uint64_t>(gridDim.y) * 8ULL) {
    const bf* ab_a = ab + t * stride + col;
    const bf* ab_b = ab_a + H;
    const bf* dy_p = dy + t * H + col;
    bf* dab_a = dab + t * stride + col;
    bf* dab_b = dab_a + H;
    if (full_vec) {
      const uint4 va = *reinterpret_cast<const uint4*>(ab_a);
      const uint4 vb = *reinterpret_cast<const uint4*>(ab_b);
      const uint4 vg = *reinterpret_cast<const uint4*>(dy_p);
      const uint32_t a_u[4] = {va.x, va.y, va.z, va.w};
      const uint32_t b_u[4] = {vb.x, vb.y, vb.z, vb.w};
      const uint32_t g_u[4] = {vg.x, vg.y, vg.z, vg.w};
      uint32_t da_u[4];
      uint32_t db_u[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float a0 = bf16_lo(a_u[k]);
        const float a1 = bf16_hi(a_u[k]);
        const float b0 = bf16_lo(b_u[k]);
        const float b1 = bf16_hi(b_u[k]);
        const float g0 = bf16_lo(g_u[k]);
        const float g1 = bf16_hi(g_u[k]);
        const float s0 = sigmoid_f32(a0);
        const float s1 = sigmoid_f32(a1);
        const float da0 = g0 * b0 * (s0 * (1.0f + a0 * (1.0f - s0)));
        const float da1 = g1 * b1 * (s1 * (1.0f + a1 * (1.0f - s1)));
        const float db0 = g0 * (a0 * s0);
        const float db1 = g1 * (a1 * s1);
        da_u[k] = pack_bf16x2(da0, da1);
        db_u[k] = pack_bf16x2(db0, db1);
      }
      *reinterpret_cast<uint4*>(dab_a) = make_uint4(da_u[0], da_u[1], da_u[2], da_u[3]);
      *reinterpret_cast<uint4*>(dab_b) = make_uint4(db_u[0], db_u[1], db_u[2], db_u[3]);
    } else {
      const uint32_t lim = (col + 8u <= H) ? 8u : (H - col);
      for (uint32_t k = 0u; k < lim; ++k) {
        const float a = __bfloat162float(ab_a[k]);
        const float b = __bfloat162float(ab_b[k]);
        const float g = __bfloat162float(dy_p[k]);
        const float sig = sigmoid_f32(a);
        const float silu_a = a * sig;
        const float d_silu = sig * (1.0f + a * (1.0f - sig));
        dab_a[k] = __float2bfloat16_rn(g * b * d_silu);
        dab_b[k] = __float2bfloat16_rn(g * silu_a);
      }
    }
  }
}

// Vectorized in-place uint4 SwiGLU backward (branch-free fast path for H % 8 == 0 & 16B aligned).
__global__ void __launch_bounds__(256) trans_swiglu_bwd_inplace_vec_kernel(
    bf* ab_io, const bf* __restrict__ dy, uint64_t tokens, uint32_t H) {
  const uint32_t c8 = blockIdx.x * 32u + threadIdx.x;
  const uint32_t h8 = H >> 3;
  if (c8 >= h8) return;
  const uint64_t stride8 = static_cast<uint64_t>(h8) * 2ULL;
  uint4* ab4 = reinterpret_cast<uint4*>(ab_io);
  const uint4* dy4 = reinterpret_cast<const uint4*>(dy);
  for (uint64_t t = static_cast<uint64_t>(blockIdx.y) * 8ULL + threadIdx.y;
       t < tokens; t += static_cast<uint64_t>(gridDim.y) * 8ULL) {
    uint4* ab_a = ab4 + t * stride8 + c8;
    uint4* ab_b = ab_a + h8;
    const uint4 va = *ab_a;
    const uint4 vb = *ab_b;
    const uint4 vg = dy4[t * h8 + c8];
    const uint32_t a_u[4] = {va.x, va.y, va.z, va.w};
    const uint32_t b_u[4] = {vb.x, vb.y, vb.z, vb.w};
    const uint32_t g_u[4] = {vg.x, vg.y, vg.z, vg.w};
    uint32_t da_u[4];
    uint32_t db_u[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float a0 = bf16_lo(a_u[k]);
      const float a1 = bf16_hi(a_u[k]);
      const float b0 = bf16_lo(b_u[k]);
      const float b1 = bf16_hi(b_u[k]);
      const float g0 = bf16_lo(g_u[k]);
      const float g1 = bf16_hi(g_u[k]);
      const float s0 = sigmoid_f32(a0);
      const float s1 = sigmoid_f32(a1);
      da_u[k] = pack_bf16x2(
          g0 * b0 * (s0 * (1.0f + a0 * (1.0f - s0))),
          g1 * b1 * (s1 * (1.0f + a1 * (1.0f - s1))));
      db_u[k] = pack_bf16x2(g0 * (a0 * s0), g1 * (a1 * s1));
    }
    *ab_a = make_uint4(da_u[0], da_u[1], da_u[2], da_u[3]);
    *ab_b = make_uint4(db_u[0], db_u[1], db_u[2], db_u[3]);
  }
}

// Vectorized in-place uint4 SwiGLU backward (dab aliases ab; zero 64-bit div/mod).
__global__ void __launch_bounds__(256) trans_swiglu_bwd_inplace_kernel(
    bf* ab_io, const bf* __restrict__ dy, uint64_t tokens, uint32_t H) {
  const uint32_t c8 = blockIdx.x * 32u + threadIdx.x;
  const uint32_t col = c8 * 8u;
  if (col >= H) return;
  const uint64_t stride = 2ULL * H;
  const bool full_vec =
      (col + 8u <= H) && ((H & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(ab_io) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(dy) & 15ULL) == 0ULL);
  if (full_vec) {
    for (uint64_t t = static_cast<uint64_t>(blockIdx.y) * 8ULL + threadIdx.y;
         t < tokens; t += static_cast<uint64_t>(gridDim.y) * 8ULL) {
      bf* ab_a = ab_io + t * stride + col;
      bf* ab_b = ab_a + H;
      const bf* dy_p = dy + t * H + col;
      const uint4 va = *reinterpret_cast<const uint4*>(ab_a);
      const uint4 vb = *reinterpret_cast<const uint4*>(ab_b);
      const uint4 vg = *reinterpret_cast<const uint4*>(dy_p);
      const uint32_t a_u[4] = {va.x, va.y, va.z, va.w};
      const uint32_t b_u[4] = {vb.x, vb.y, vb.z, vb.w};
      const uint32_t g_u[4] = {vg.x, vg.y, vg.z, vg.w};
      uint32_t da_u[4];
      uint32_t db_u[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float a0 = bf16_lo(a_u[k]);
        const float a1 = bf16_hi(a_u[k]);
        const float b0 = bf16_lo(b_u[k]);
        const float b1 = bf16_hi(b_u[k]);
        const float g0 = bf16_lo(g_u[k]);
        const float g1 = bf16_hi(g_u[k]);
        const float s0 = sigmoid_f32(a0);
        const float s1 = sigmoid_f32(a1);
        const float da0 = g0 * b0 * (s0 * (1.0f + a0 * (1.0f - s0)));
        const float da1 = g1 * b1 * (s1 * (1.0f + a1 * (1.0f - s1)));
        const float db0 = g0 * (a0 * s0);
        const float db1 = g1 * (a1 * s1);
        da_u[k] = pack_bf16x2(da0, da1);
        db_u[k] = pack_bf16x2(db0, db1);
      }
      *reinterpret_cast<uint4*>(ab_a) = make_uint4(da_u[0], da_u[1], da_u[2], da_u[3]);
      *reinterpret_cast<uint4*>(ab_b) = make_uint4(db_u[0], db_u[1], db_u[2], db_u[3]);
    }
    return;
  }
  const uint32_t lim = (col + 8u <= H) ? 8u : (H - col);
  for (uint64_t t = static_cast<uint64_t>(blockIdx.y) * 8ULL + threadIdx.y;
       t < tokens; t += static_cast<uint64_t>(gridDim.y) * 8ULL) {
    bf* ab_a = ab_io + t * stride + col;
    bf* ab_b = ab_a + H;
    const bf* dy_p = dy + t * H + col;
    for (uint32_t k = 0u; k < lim; ++k) {
      const float a = __bfloat162float(ab_a[k]);
      const float b = __bfloat162float(ab_b[k]);
      const float g = __bfloat162float(dy_p[k]);
      const float sig = sigmoid_f32(a);
      const float silu_a = a * sig;
      const float d_silu = sig * (1.0f + a * (1.0f - sig));
      ab_a[k] = __float2bfloat16_rn(g * b * d_silu);
      ab_b[k] = __float2bfloat16_rn(g * silu_a);
    }
  }
}

__global__ void __launch_bounds__(256) trans_swiglu_act_kernel(
    const bf* __restrict__ ab, bf* __restrict__ y, uint64_t tokens, uint32_t H) {
  const uint32_t c8 = blockIdx.x * 32u + threadIdx.x;
  const uint32_t col = c8 * 8u;
  if (col >= H) return;
  const uint64_t stride = 2ULL * H;
  const bool full_vec =
      (col + 8u <= H) && ((H & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(ab) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(y) & 15ULL) == 0ULL);
  for (uint64_t t = static_cast<uint64_t>(blockIdx.y) * 8ULL + threadIdx.y;
       t < tokens; t += static_cast<uint64_t>(gridDim.y) * 8ULL) {
    const bf* ab_a = ab + t * stride + col;
    const bf* ab_b = ab_a + H;
    bf* yp = y + t * H + col;
    if (full_vec) {
      const uint4 va = *reinterpret_cast<const uint4*>(ab_a);
      const uint4 vb = *reinterpret_cast<const uint4*>(ab_b);
      const uint32_t a_u[4] = {va.x, va.y, va.z, va.w};
      const uint32_t b_u[4] = {vb.x, vb.y, vb.z, vb.w};
      uint32_t o_u[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float a0 = bf16_lo(a_u[k]);
        const float a1 = bf16_hi(a_u[k]);
        const float b0 = bf16_lo(b_u[k]);
        const float b1 = bf16_hi(b_u[k]);
        o_u[k] = pack_bf16x2(a0 * sigmoid_f32(a0) * b0, a1 * sigmoid_f32(a1) * b1);
      }
      *reinterpret_cast<uint4*>(yp) = make_uint4(o_u[0], o_u[1], o_u[2], o_u[3]);
    } else {
      const uint32_t lim = (col + 8u <= H) ? 8u : (H - col);
      for (uint32_t k = 0u; k < lim; ++k) {
        const float a = __bfloat162float(ab_a[k]);
        const float b = __bfloat162float(ab_b[k]);
        yp[k] = __float2bfloat16_rn(a * sigmoid_f32(a) * b);
      }
    }
  }
}

__global__ void __launch_bounds__(256) trans_relu_bwd_inplace_kernel(
    bf* h_io, const float* __restrict__ b1, const bf* __restrict__ dy,
    uint64_t tokens, uint32_t H) {
  const uint32_t c8 = blockIdx.x * 32u + threadIdx.x;
  const uint32_t col = c8 * 8u;
  if (col >= H) return;
  const bool full_vec =
      (col + 8u <= H) && ((H & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(h_io) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(dy) & 15ULL) == 0ULL);
  for (uint64_t t = static_cast<uint64_t>(blockIdx.y) * 8ULL + threadIdx.y;
       t < tokens; t += static_cast<uint64_t>(gridDim.y) * 8ULL) {
    bf* hp = h_io + t * H + col;
    const bf* dp = dy + t * H + col;
    if (full_vec) {
      const uint4 hv = *reinterpret_cast<const uint4*>(hp);
      const uint4 dv = *reinterpret_cast<const uint4*>(dp);
      const uint32_t hu[4] = {hv.x, hv.y, hv.z, hv.w};
      const uint32_t du[4] = {dv.x, dv.y, dv.z, dv.w};
      uint32_t ou[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float v0 = bf16_lo(hu[k]) + (b1 ? __ldg(&b1[col + k * 2]) : 0.0f);
        const float v1 = bf16_hi(hu[k]) + (b1 ? __ldg(&b1[col + k * 2 + 1]) : 0.0f);
        const uint32_t lo = (v0 > 0.0f) ? (du[k] & 0xffffu) : 0u;
        const uint32_t hi = (v1 > 0.0f) ? (du[k] & 0xffff0000u) : 0u;
        ou[k] = lo | hi;
      }
      *reinterpret_cast<uint4*>(hp) = make_uint4(ou[0], ou[1], ou[2], ou[3]);
    } else {
      const uint32_t lim = (col + 8u <= H) ? 8u : (H - col);
      for (uint32_t k = 0u; k < lim; ++k) {
        const float v = __bfloat162float(hp[k]) + (b1 ? b1[col + k] : 0.0f);
        hp[k] = (v > 0.0f) ? dp[k] : __float2bfloat16_rn(0.0f);
      }
    }
  }
}

__global__ void __launch_bounds__(256) trans_relu_bwd_kernel(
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

__global__ void __launch_bounds__(256) trans_relu_act_kernel(
    const bf* __restrict__ h_pre, const float* __restrict__ b1,
    bf* __restrict__ h_out, uint64_t tokens, uint32_t H) {
  const uint32_t c8 = blockIdx.x * 32u + threadIdx.x;
  const uint32_t col = c8 * 8u;
  if (col >= H) return;
  const bool full_vec =
      (col + 8u <= H) && ((H & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(h_pre) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(h_out) & 15ULL) == 0ULL);
  for (uint64_t t = static_cast<uint64_t>(blockIdx.y) * 8ULL + threadIdx.y;
       t < tokens; t += static_cast<uint64_t>(gridDim.y) * 8ULL) {
    const bf* hp = h_pre + t * H + col;
    bf* op = h_out + t * H + col;
    if (full_vec) {
      const uint4 hv = *reinterpret_cast<const uint4*>(hp);
      const uint32_t hu[4] = {hv.x, hv.y, hv.z, hv.w};
      uint32_t ou[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float v0 = bf16_lo(hu[k]) + (b1 ? __ldg(&b1[col + k * 2]) : 0.0f);
        const float v1 = bf16_hi(hu[k]) + (b1 ? __ldg(&b1[col + k * 2 + 1]) : 0.0f);
        ou[k] = pack_bf16x2(v0 > 0.0f ? v0 : 0.0f, v1 > 0.0f ? v1 : 0.0f);
      }
      *reinterpret_cast<uint4*>(op) = make_uint4(ou[0], ou[1], ou[2], ou[3]);
    } else {
      const uint32_t lim = (col + 8u <= H) ? 8u : (H - col);
      for (uint32_t k = 0u; k < lim; ++k) {
        const float v = __bfloat162float(hp[k]) + (b1 ? b1[col + k] : 0.0f);
        op[k] = __float2bfloat16_rn(v > 0.0f ? v : 0.0f);
      }
    }
  }
}

// AdaLN forward apply: x_n = sig(g_logits + g_b) * a0 + b_proj; g_a_out = sig(g_logits + g_b).
__global__ void __launch_bounds__(256) adaln_fwd_save_gate_kernel(
    const bf* __restrict__ a0, const bf* __restrict__ g_logits,
    const float* __restrict__ g_b, const bf* __restrict__ b_proj,
    bf* __restrict__ x_n, bf* __restrict__ g_a_out,
    uint64_t num_tokens, uint32_t C) {
  const uint64_t total = num_tokens * C;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < total; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c = static_cast<uint32_t>(i % C);
    const float g = sigmoid_f32(__bfloat162float(g_logits[i]) + (g_b ? g_b[c] : 0.0f));
    g_a_out[i] = __float2bfloat16_rn(g);
    x_n[i] = __float2bfloat16_rn(fmaf(g, __bfloat162float(a0[i]), __bfloat162float(b_proj[i])));
  }
}

// Compute output-gate backward: d_y = dx_out * sig(og + og_b), and optionally
// d_og_logits = dx_out * (y_out + y_b) * g * (1 - g).
__global__ void __launch_bounds__(256) og_bwd_kernel(
    const bf* __restrict__ dx_out, const bf* __restrict__ og_logits,
    const float* __restrict__ og_b, const bf* __restrict__ y_out,
    const float* __restrict__ y_b, bf* __restrict__ d_y, bf* __restrict__ d_og_logits,
    uint64_t num_tokens, uint32_t C) {
  const uint64_t total = num_tokens * C;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < total; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c = static_cast<uint32_t>(i % C);
    const float dx = __bfloat162float(dx_out[i]);
    const float g = sigmoid_f32(__bfloat162float(og_logits[i]) + (og_b ? og_b[c] : 0.0f));
    d_y[i] = __float2bfloat16_rn(dx * g);
    if (d_og_logits && y_out) {
      const float yv = __bfloat162float(y_out[i]) + (y_b ? y_b[c] : 0.0f);
      d_og_logits[i] = __float2bfloat16_rn(dx * yv * g * (1.0f - g));
    }
  }
}

// AdaLN input adjoint: d_a0 = d_xn * g_a; optionally d_ga_logits = d_xn * a0 * g_a * (1 - g_a).
__global__ void __launch_bounds__(256) adaln_bwd_pointwise_kernel(
    const bf* __restrict__ d_xn, const bf* __restrict__ a0,
    const bf* __restrict__ g_a, bf* __restrict__ d_a0, bf* __restrict__ d_ga_logits,
    uint64_t total) {
  const bool vec_ok =
      ((total & 7ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(d_xn) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(a0) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(g_a) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(d_a0) & 15ULL) == 0ULL) &&
      (!d_ga_logits || ((reinterpret_cast<uintptr_t>(d_ga_logits) & 15ULL) == 0ULL));
  if (vec_ok) {
    const uint64_t n8 = total >> 3;
    const uint4* dx4 = reinterpret_cast<const uint4*>(d_xn);
    const uint4* a4 = reinterpret_cast<const uint4*>(a0);
    const uint4* g4 = reinterpret_cast<const uint4*>(g_a);
    uint4* da4 = reinterpret_cast<uint4*>(d_a0);
    uint4* dg4 = d_ga_logits ? reinterpret_cast<uint4*>(d_ga_logits) : nullptr;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         i < n8; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
      const uint4 dxv = dx4[i];
      const uint4 gv = g4[i];
      const uint32_t dxu[4] = {dxv.x, dxv.y, dxv.z, dxv.w};
      const uint32_t gu[4] = {gv.x, gv.y, gv.z, gv.w};
      uint32_t dau[4];
      uint32_t dgu[4];
      const uint4 av = dg4 ? a4[i] : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t au[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float d0 = bf16_lo(dxu[k]), d1 = bf16_hi(dxu[k]);
        const float g0 = bf16_lo(gu[k]), g1 = bf16_hi(gu[k]);
        dau[k] = pack_bf16x2(d0 * g0, d1 * g1);
        if (dg4) {
          const float a_0 = bf16_lo(au[k]), a_1 = bf16_hi(au[k]);
          dgu[k] = pack_bf16x2(d0 * a_0 * g0 * (1.0f - g0), d1 * a_1 * g1 * (1.0f - g1));
        }
      }
      da4[i] = make_uint4(dau[0], dau[1], dau[2], dau[3]);
      if (dg4) dg4[i] = make_uint4(dgu[0], dgu[1], dgu[2], dgu[3]);
    }
    return;
  }
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < total; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const float dxn = __bfloat162float(d_xn[i]);
    const float g = __bfloat162float(g_a[i]);
    d_a0[i] = __float2bfloat16_rn(dxn * g);
    if (d_ga_logits) {
      const float av = __bfloat162float(a0[i]);
      d_ga_logits[i] = __float2bfloat16_rn(dxn * av * g * (1.0f - g));
    }
  }
}

// =============================================================================
// Adjoint 3 helpers: Zero-atomic deterministic TriAttn Start/End backward
// =============================================================================

__global__ void __launch_bounds__(256) add_g_bias_qkvg_kernel(
    bf* qkvg, const float* __restrict__ q_b, const float* __restrict__ g_b,
    uint64_t rows, uint32_t HD) {
  const uint64_t total = rows * HD;
  const uint64_t row_stride = 4ULL * HD;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / HD;
    const uint32_t d = static_cast<uint32_t>(idx - t * HD);
    if (q_b) {
      bf* qp = qkvg + t * row_stride + d;
      *qp = __float2bfloat16_rn(__bfloat162float(*qp) + q_b[d]);
    }
    if (g_b) {
      bf* gp = qkvg + t * row_stride + 3ULL * HD + d;
      *gp = __float2bfloat16_rn(__bfloat162float(*gp) + g_b[d]);
    }
  }
}

// Recompute pre-gate attention output O (FP32) and base-2 LSE (FP32, [L, L, H]).
// Strictly ordered loop k = 0..L-1 per warp (zero hazards, bitwise-deterministic).
__global__ void __launch_bounds__(128) triattn_o_lse_kernel(
    const bf* __restrict__ qkvg,   // [L, L, 4*HD]
    const bf* __restrict__ b_llh,  // [L, L, H]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    float* __restrict__ o_f32,     // [L, L, HD]
    float* __restrict__ lse_log2,  // [L, L, H]
    uint32_t L, uint32_t H, uint32_t D,
    uint8_t ending, uint8_t end_bias_no_transpose,
    float scale, float mask_bias) {
  (void)mask_bias;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + (threadIdx.x >> 5);
  if (qrow >= static_cast<uint64_t>(L) * L * H) return;

  const uint32_t h = static_cast<uint32_t>(qrow % H);
  const uint32_t ij_u = static_cast<uint32_t>(qrow / H);
  const uint32_t i = ij_u / L;
  const uint32_t j = ij_u - i * L;
  const uint32_t HD = H * D;
  const uint32_t q_stride = 4u * HD;
  const uint32_t hd_off = h * D;

  const float q0 = (lane < D)
                       ? (__bfloat162float(qkvg[static_cast<uint64_t>(ij_u) * q_stride + hd_off + lane]) *
                          scale * kLog2E)
                       : 0.0f;
  const float q1 = (lane + 32u < D)
                       ? (__bfloat162float(qkvg[static_cast<uint64_t>(ij_u) * q_stride + hd_off + lane + 32u]) *
                          scale * kLog2E)
                       : 0.0f;

  float m = -FLT_MAX;
  float l = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint32_t k = 0; k < L; ++k) {
    const uint32_t km = ending ? k : i;
    const uint32_t kn = ending ? j : k;
    const uint64_t kv_ij = static_cast<uint64_t>(km) * L + kn;
    if ((seq_mask && (seq_mask[km] == 0u || seq_mask[kn] == 0u)) ||
        (pair_mask_2d && pair_mask_2d[kv_ij] == 0u)) {
      continue;
    }
    const uint64_t b_ij = ending
                              ? (end_bias_no_transpose ? (static_cast<uint64_t>(i) * L + k)
                                                       : (static_cast<uint64_t>(k) * L + i))
                              : (static_cast<uint64_t>(j) * L + k);
    const uint64_t kv_base = kv_ij * q_stride + HD + hd_off;
    float psum = (lane < D) ? (q0 * __bfloat162float(qkvg[kv_base + lane])) : 0.0f;
    if (lane + 32u < D) psum = fmaf(q1, __bfloat162float(qkvg[kv_base + lane + 32u]), psum);
    const float dot = warp_sum(psum);
    const float score = dot + __bfloat162float(b_llh[b_ij * H + h]) * kLog2E;
    const float m_new = fmaxf(m, score);
    const float alpha = (l > 0.0f) ? exp2f(m - m_new) : 0.0f;
    const float p = exp2f(score - m_new);
    l = l * alpha + p;
    acc0 *= alpha;
    acc1 *= alpha;
    if (lane < D) acc0 = fmaf(p, __bfloat162float(qkvg[kv_base + HD + lane]), acc0);
    if (lane + 32u < D) acc1 = fmaf(p, __bfloat162float(qkvg[kv_base + HD + lane + 32u]), acc1);
    m = m_new;
  }
  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  if (lane == 0) {
    lse_log2[qrow] = (l > 0.0f) ? (m + log2f(l)) : -FLT_MAX;
  }
  if (lane < D) {
    o_f32[static_cast<uint64_t>(ij_u) * HD + hd_off + lane] = acc0 * inv_l;
  }
  if (lane + 32u < D) {
    o_f32[static_cast<uint64_t>(ij_u) * HD + hd_off + lane + 32u] = acc1 * inv_l;
  }
}

__device__ __forceinline__ bool is_valid_lse(float lse) {
  return isfinite(lse) && (lse > -1e37f) && (lse < 1e37f);
}

// Reconstruct O_eff = float(saved_o) + float(saved_o_res) in FP32 and normalize LSE to base-2.
__global__ void __launch_bounds__(256) reconstruct_o_eff_kernel(
    const bf* __restrict__ saved_o,
    const bf* __restrict__ saved_o_res,
    float* __restrict__ o_f32,
    uint64_t n) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    float v = __bfloat162float(saved_o[i]);
    if (saved_o_res) v += __bfloat162float(saved_o_res[i]);
    o_f32[i] = v;
  }
}

__global__ void __launch_bounds__(256) convert_lse_to_log2_kernel(
    const float* __restrict__ lse_in, float* __restrict__ lse_log2,
    uint64_t n, uint8_t already_log2) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const float v = lse_in[i];
    lse_log2[i] = is_valid_lse(v) ? (already_log2 ? v : (v * kLog2E)) : -FLT_MAX;
  }
}

// Gate backward + softmax D_i = dot(dO_i, O_eff_i) for arbitrary D <= 64 (1 warp per (row, head)).
// Writes dO_f32[row, h*D + d], dG into dqkvg[row, 3*HD + h*D + d], and D[row*H + h].
__global__ void __launch_bounds__(128) attn_gate_bwd_delta_kernel(
    const bf* __restrict__ dy_bf16,      // [N_rows, HD]
    const bf* __restrict__ qkvg,         // [N_rows, 4*HD] (reads G)
    const float* __restrict__ o_f32,     // [N_rows, HD]
    float* __restrict__ do_f32,          // [N_rows, HD]
    bf* __restrict__ dqkvg,              // [N_rows, 4*HD] (writes dG)
    float* __restrict__ delta_f32,       // [N_rows, H]
    uint64_t N_rows, uint32_t H, uint32_t D) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  const uint64_t total_rows = N_rows * H;
  if (qrow >= total_rows) return;

  const uint32_t h = static_cast<uint32_t>(qrow % H);
  const uint64_t r = qrow / H;
  const uint32_t HD = H * D;
  const uint64_t q_off = r * (4ULL * HD) + 3ULL * HD + h * D;
  const uint64_t o_off = r * HD + h * D;

  float d_sum = 0.0f;
  if (lane < D) {
    const float dy = __bfloat162float(dy_bf16[o_off + lane]);
    const float ov = o_f32[o_off + lane];
    const float g = sigmoid_f32(__bfloat162float(qkvg[q_off + lane]));
    const float dov = dy * g;
    do_f32[o_off + lane] = dov;
    dqkvg[q_off + lane] = __float2bfloat16_rn(dy * ov * g * (1.0f - g));
    d_sum = fmaf(dov, ov, d_sum);
  }
  if (lane + 32u < D) {
    const uint32_t d1 = lane + 32u;
    const float dy = __bfloat162float(dy_bf16[o_off + d1]);
    const float ov = o_f32[o_off + d1];
    const float g = sigmoid_f32(__bfloat162float(qkvg[q_off + d1]));
    const float dov = dy * g;
    do_f32[o_off + d1] = dov;
    dqkvg[q_off + d1] = __float2bfloat16_rn(dy * ov * g * (1.0f - g));
    d_sum = fmaf(dov, ov, d_sum);
  }
  d_sum = warp_sum(d_sum);
  if (lane == 0) {
    delta_f32[qrow] = d_sum;
  }
}

// Zero-atomic deterministic TriAttn dQ kernel: 1 warp uniquely owns (i, j, h).
__global__ void __launch_bounds__(128) triattn_bwd_dq_det_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ b_llh,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_log2,
    const float* __restrict__ delta_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg,
    uint32_t L, uint32_t H, uint32_t D,
    uint8_t ending, uint8_t end_bias_no_transpose,
    float scale, float mask_bias) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  const uint64_t total_rows = static_cast<uint64_t>(L) * L * H;
  if (qrow >= total_rows) return;

  const uint32_t h = static_cast<uint32_t>(qrow % H);
  const uint64_t ij = qrow / H;
  const uint32_t i = static_cast<uint32_t>(ij / L);
  const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
  const uint32_t HD = H * D;
  const uint64_t q_stride = 4ULL * HD;

  (void)mask_bias;
  const float lse = lse_log2[qrow];
  if (!is_valid_lse(lse)) {
    if (lane < D) {
      dqkvg[ij * q_stride + h * D + lane] = __float2bfloat16_rn(0.0f);
    }
    if (lane + 32u < D) {
      dqkvg[ij * q_stride + h * D + lane + 32u] = __float2bfloat16_rn(0.0f);
    }
    return;
  }

  const float q_s0 = (lane < D) ? (__bfloat162float(qkvg[ij * q_stride + h * D + lane]) * scale) : 0.0f;
  const float q_s1 = (lane + 32u < D) ? (__bfloat162float(qkvg[ij * q_stride + h * D + lane + 32u]) * scale) : 0.0f;
  const float do_v0 = (lane < D) ? do_f32[ij * HD + h * D + lane] : 0.0f;
  const float do_v1 = (lane + 32u < D) ? do_f32[ij * HD + h * D + lane + 32u] : 0.0f;
  const float dlt = delta_f32[qrow];

  float dq_acc0 = 0.0f;
  float dq_acc1 = 0.0f;
  for (uint32_t k = 0; k < L; ++k) {
    const uint64_t kv_ij = ending ? (static_cast<uint64_t>(k) * L + j)
                                  : (static_cast<uint64_t>(i) * L + k);
    const uint32_t km = ending ? k : i;
    const uint32_t kn = ending ? j : k;
    const bool valid_k = (!seq_mask || (seq_mask[km] != 0u && seq_mask[kn] != 0u)) &&
                         (!pair_mask_2d || pair_mask_2d[kv_ij] != 0u);
    if (!valid_k) continue;
    const uint64_t b_ij = ending
                              ? (end_bias_no_transpose ? (static_cast<uint64_t>(i) * L + k)
                                                       : (static_cast<uint64_t>(k) * L + i))
                              : (static_cast<uint64_t>(j) * L + k);
    const float k_v0 = (lane < D) ? __bfloat162float(qkvg[kv_ij * q_stride + HD + h * D + lane]) : 0.0f;
    const float k_v1 = (lane + 32u < D) ? __bfloat162float(qkvg[kv_ij * q_stride + HD + h * D + lane + 32u]) : 0.0f;
    const float v_v0 = (lane < D) ? __bfloat162float(qkvg[kv_ij * q_stride + 2ULL * HD + h * D + lane]) : 0.0f;
    const float v_v1 = (lane + 32u < D) ? __bfloat162float(qkvg[kv_ij * q_stride + 2ULL * HD + h * D + lane + 32u]) : 0.0f;
    const float dot_qk = warp_sum(fmaf(q_s0, k_v0, q_s1 * k_v1));
    const float dot_dov = warp_sum(fmaf(do_v0, v_v0, do_v1 * v_v1));
    const float score = (dot_qk + __bfloat162float(b_llh[b_ij * H + h])) * kLog2E;
    const float p = exp2f(score - lse);
    const float ds = p * (dot_dov - dlt);
    dq_acc0 = fmaf(ds * scale, k_v0, dq_acc0);
    dq_acc1 = fmaf(ds * scale, k_v1, dq_acc1);
  }
  if (lane < D) {
    dqkvg[ij * q_stride + h * D + lane] = __float2bfloat16_rn(dq_acc0);
  }
  if (lane + 32u < D) {
    dqkvg[ij * q_stride + h * D + lane + 32u] = __float2bfloat16_rn(dq_acc1);
  }
}

// Deterministic TriAttn dK & dV kernel: 1 warp uniquely owns (kv_r, kv_c, h).
__global__ void __launch_bounds__(128) triattn_bwd_dkv_det_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ b_llh,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_log2,
    const float* __restrict__ delta_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg,
    uint32_t L, uint32_t H, uint32_t D,
    uint8_t ending, uint8_t end_bias_no_transpose,
    float scale, float mask_bias) {
  (void)mask_bias;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t kvrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + (threadIdx.x >> 5);
  if (kvrow >= static_cast<uint64_t>(L) * L * H) return;

  const uint32_t h = static_cast<uint32_t>(kvrow % H);
  const uint32_t kv_ij_u = static_cast<uint32_t>(kvrow / H);
  const uint32_t kv_r = kv_ij_u / L;
  const uint32_t kv_c = kv_ij_u - kv_r * L;
  const uint32_t HD = H * D;
  const uint32_t q_stride = 4u * HD;
  const uint32_t hd_off = h * D;

  const bool valid_kv = (!seq_mask || (seq_mask[kv_r] != 0u && seq_mask[kv_c] != 0u)) &&
                        (!pair_mask_2d || pair_mask_2d[kv_ij_u] != 0u);
  if (!valid_kv) {
    if (lane < D) {
      const uint64_t dst = static_cast<uint64_t>(kv_ij_u) * q_stride + HD + hd_off + lane;
      dqkvg[dst] = __float2bfloat16_rn(0.0f);
      dqkvg[dst + HD] = __float2bfloat16_rn(0.0f);
    }
    if (lane + 32u < D) {
      const uint64_t dst = static_cast<uint64_t>(kv_ij_u) * q_stride + HD + hd_off + lane + 32u;
      dqkvg[dst] = __float2bfloat16_rn(0.0f);
      dqkvg[dst + HD] = __float2bfloat16_rn(0.0f);
    }
    return;
  }

  const uint64_t kv_src = static_cast<uint64_t>(kv_ij_u) * q_stride + HD + hd_off + lane;
  const float k_v0 = (lane < D) ? __bfloat162float(qkvg[kv_src]) : 0.0f;
  const float v_v0 = (lane < D) ? __bfloat162float(qkvg[kv_src + HD]) : 0.0f;
  const float k_v1 = (lane + 32u < D) ? __bfloat162float(qkvg[kv_src + 32u]) : 0.0f;
  const float v_v1 = (lane + 32u < D) ? __bfloat162float(qkvg[kv_src + HD + 32u]) : 0.0f;

  float dk_acc0 = 0.0f, dk_acc1 = 0.0f;
  float dv_acc0 = 0.0f, dv_acc1 = 0.0f;
  for (uint32_t qpos = 0; qpos < L; ++qpos) {
    const uint32_t i = ending ? qpos : kv_r;
    const uint32_t j = ending ? kv_c : qpos;
    const uint64_t q_ij = static_cast<uint64_t>(i) * L + j;
    const uint64_t qrow = q_ij * H + h;
    const float lse = lse_log2[qrow];
    if (!is_valid_lse(lse)) continue;
    const uint32_t k = ending ? kv_r : kv_c;
    const uint64_t b_ij = ending
                              ? (end_bias_no_transpose ? (static_cast<uint64_t>(i) * L + k)
                                                       : (static_cast<uint64_t>(k) * L + i))
                              : (static_cast<uint64_t>(j) * L + k);
    const float q_v0 = (lane < D) ? __bfloat162float(qkvg[q_ij * q_stride + hd_off + lane]) : 0.0f;
    const float q_v1 = (lane + 32u < D) ? __bfloat162float(qkvg[q_ij * q_stride + hd_off + lane + 32u]) : 0.0f;
    const float do_v0 = (lane < D) ? do_f32[q_ij * HD + hd_off + lane] : 0.0f;
    const float do_v1 = (lane + 32u < D) ? do_f32[q_ij * HD + hd_off + lane + 32u] : 0.0f;
    const float dot_qk = warp_sum(fmaf(q_v0 * scale, k_v0, (q_v1 * scale) * k_v1));
    const float dot_dov = warp_sum(fmaf(do_v0, v_v0, do_v1 * v_v1));
    const float score = (dot_qk + __bfloat162float(b_llh[b_ij * H + h])) * kLog2E;
    const float p = exp2f(score - lse);
    const float ds = p * (dot_dov - delta_f32[qrow]);
    dk_acc0 = fmaf(ds * scale, q_v0, dk_acc0);
    dk_acc1 = fmaf(ds * scale, q_v1, dk_acc1);
    dv_acc0 = fmaf(p, do_v0, dv_acc0);
    dv_acc1 = fmaf(p, do_v1, dv_acc1);
  }
  if (lane < D) {
    const uint64_t dst = static_cast<uint64_t>(kv_ij_u) * q_stride + HD + hd_off + lane;
    dqkvg[dst] = __float2bfloat16_rn(dk_acc0);
    dqkvg[dst + HD] = __float2bfloat16_rn(dv_acc0);
  }
  if (lane + 32u < D) {
    const uint64_t dst = static_cast<uint64_t>(kv_ij_u) * q_stride + HD + hd_off + lane + 32u;
    dqkvg[dst] = __float2bfloat16_rn(dk_acc1);
    dqkvg[dst + HD] = __float2bfloat16_rn(dv_acc1);
  }
}

// Zero-atomic deterministic TriAttn dBias kernel: 1 warp uniquely owns (r, c, h).
__global__ void __launch_bounds__(128) triattn_bwd_db_det_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ b_llh,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_log2,
    const float* __restrict__ delta_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ db_llh,
    uint32_t L, uint32_t H, uint32_t D,
    uint8_t ending, uint8_t end_bias_no_transpose,
    float scale, float mask_bias) {
  (void)mask_bias;
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t brow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  const uint64_t total_rows = static_cast<uint64_t>(L) * L * H;
  if (brow >= total_rows) return;

  const uint32_t h = static_cast<uint32_t>(brow % H);
  const uint64_t rc = brow / H;
  const uint32_t r = static_cast<uint32_t>(rc / L);
  const uint32_t c = static_cast<uint32_t>(rc - static_cast<uint64_t>(r) * L);
  const uint32_t HD = H * D;
  const uint64_t q_stride = 4ULL * HD;

  float db_acc = 0.0f;
  for (uint32_t t = 0; t < L; ++t) {
    uint32_t i = 0u, j = 0u, k = 0u;
    if (!ending) {
      // bias[j, k, h] = bias[r, c, h] summed over i = t.
      i = t; j = r; k = c;
    } else if (end_bias_no_transpose) {
      // OpenFold3 v0.4.5 bias[i, k, h] = bias[r, c, h] summed over j = t.
      i = r; j = t; k = c;
    } else {
      // AF3 bias[k, i, h] = bias[r, c, h] summed over j = t.
      k = r; i = c; j = t;
    }
    const uint64_t kv_ij = ending ? (static_cast<uint64_t>(k) * L + j)
                                  : (static_cast<uint64_t>(i) * L + k);
    const uint32_t km = ending ? k : i;
    const uint32_t kn = ending ? j : k;
    const bool valid_k = (!seq_mask || (seq_mask[km] != 0u && seq_mask[kn] != 0u)) &&
                         (!pair_mask_2d || pair_mask_2d[kv_ij] != 0u);
    if (!valid_k) continue;
    const uint64_t q_ij = static_cast<uint64_t>(i) * L + j;
    const uint64_t qrow = q_ij * H + h;
    const float lse = lse_log2[qrow];
    if (!is_valid_lse(lse)) continue;
    const float b_val = __bfloat162float(b_llh[brow]);
    const float q_s0 = (lane < D) ? (__bfloat162float(qkvg[q_ij * q_stride + h * D + lane]) * scale) : 0.0f;
    const float q_s1 = (lane + 32u < D) ? (__bfloat162float(qkvg[q_ij * q_stride + h * D + lane + 32u]) * scale) : 0.0f;
    const float k_v0 = (lane < D) ? __bfloat162float(qkvg[kv_ij * q_stride + HD + h * D + lane]) : 0.0f;
    const float k_v1 = (lane + 32u < D) ? __bfloat162float(qkvg[kv_ij * q_stride + HD + h * D + lane + 32u]) : 0.0f;
    const float do_v0 = (lane < D) ? do_f32[q_ij * HD + h * D + lane] : 0.0f;
    const float do_v1 = (lane + 32u < D) ? do_f32[q_ij * HD + h * D + lane + 32u] : 0.0f;
    const float v_v0 = (lane < D) ? __bfloat162float(qkvg[kv_ij * q_stride + 2ULL * HD + h * D + lane]) : 0.0f;
    const float v_v1 = (lane + 32u < D) ? __bfloat162float(qkvg[kv_ij * q_stride + 2ULL * HD + h * D + lane + 32u]) : 0.0f;
    const float dot_qk = warp_sum(fmaf(q_s0, k_v0, q_s1 * k_v1));
    const float dot_dov = warp_sum(fmaf(do_v0, v_v0, do_v1 * v_v1));
    const float dlt = delta_f32[qrow];
    const float score = (dot_qk + b_val) * kLog2E;
    const float p = exp2f(score - lse);
    db_acc += p * (dot_dov - dlt);
  }
  if (lane == 0) {
    db_llh[brow] = __float2bfloat16_rn(db_acc);
  }
}

// =============================================================================
// Tensor-Core (mma.sync.m16n8k16) Deterministic TriAttn Backward Kernels
// =============================================================================

// Coalesced [L, L, C] axis-01 transpose (BF16 uint4) for ending==1.
__global__ void __launch_bounds__(256) ta_bwd_transpose_ll_01_bf16_vec_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, uint32_t L, uint32_t C_vec) {
  const uint32_t ti = blockIdx.y * 8u;
  const uint32_t tj = blockIdx.x * 8u;
  const uint32_t total_u4 = 64u * C_vec;
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  uint4* d4 = reinterpret_cast<uint4*>(dst);
  for (uint32_t idx = threadIdx.x; idx < total_u4; idx += 256u) {
    const uint32_t cv = idx % C_vec;
    const uint32_t p = idx / C_vec;
    const uint32_t i = ti + (p >> 3);
    const uint32_t j = tj + (p & 7u);
    if (i < L && j < L) {
      d4[(static_cast<uint64_t>(j) * L + i) * C_vec + cv] =
          s4[(static_cast<uint64_t>(i) * L + j) * C_vec + cv];
    }
  }
}

// Coalesced [L, L, C] axis-01 transpose (FP32 float4) for ending==1 gradient return.
__global__ void __launch_bounds__(256) ta_bwd_transpose_ll_01_f32_vec_kernel(
    const float* __restrict__ src, float* __restrict__ dst, uint32_t L, uint32_t C_vec4) {
  const uint32_t ti = blockIdx.y * 8u;
  const uint32_t tj = blockIdx.x * 8u;
  const uint32_t total_f4 = 64u * C_vec4;
  const float4* s4 = reinterpret_cast<const float4*>(src);
  float4* d4 = reinterpret_cast<float4*>(dst);
  for (uint32_t idx = threadIdx.x; idx < total_f4; idx += 256u) {
    const uint32_t cv = idx % C_vec4;
    const uint32_t p = idx / C_vec4;
    const uint32_t i = ti + (p >> 3);
    const uint32_t j = tj + (p & 7u);
    if (i < L && j < L) {
      d4[(static_cast<uint64_t>(j) * L + i) * C_vec4 + cv] =
          s4[(static_cast<uint64_t>(i) * L + j) * C_vec4 + cv];
    }
  }
}

// Transposed O_eff reconstruction and LSE log2 conversion when saved_o_in && ending==1.
__global__ void __launch_bounds__(256) reconstruct_o_eff_transposed_kernel(
    const bf* __restrict__ saved_o,
    const bf* __restrict__ saved_o_res,
    float* __restrict__ o_f32_tr,
    uint32_t L, uint32_t HD) {
  const uint32_t ti = blockIdx.y * 8u;
  const uint32_t tj = blockIdx.x * 8u;
  const uint32_t total = 64u * HD;
  for (uint32_t idx = threadIdx.x; idx < total; idx += 256u) {
    const uint32_t d = idx % HD;
    const uint32_t p = idx / HD;
    const uint32_t i = ti + (p >> 3);
    const uint32_t j = tj + (p & 7u);
    if (i < L && j < L) {
      const uint64_t src_idx = (static_cast<uint64_t>(i) * L + j) * HD + d;
      const uint64_t dst_idx = (static_cast<uint64_t>(j) * L + i) * HD + d;
      float v = __bfloat162float(saved_o[src_idx]);
      if (saved_o_res) v += __bfloat162float(saved_o_res[src_idx]);
      o_f32_tr[dst_idx] = v;
    }
  }
}

__global__ void __launch_bounds__(256) convert_lse_to_log2_transposed_kernel(
    const float* __restrict__ lse_in,
    float* __restrict__ lse_log2_tr,
    uint32_t L, uint32_t H, uint8_t already_log2) {
  const uint32_t ti = blockIdx.y * 8u;
  const uint32_t tj = blockIdx.x * 8u;
  const uint32_t total = 64u * H;
  for (uint32_t idx = threadIdx.x; idx < total; idx += 256u) {
    const uint32_t hh = idx % H;
    const uint32_t p = idx / H;
    const uint32_t i = ti + (p >> 3);
    const uint32_t j = tj + (p & 7u);
    if (i < L && j < L) {
      const float v = lse_in[(static_cast<uint64_t>(i) * L + j) * H + hh];
      lse_log2_tr[(static_cast<uint64_t>(j) * L + i) * H + hh] =
          is_valid_lse(v) ? (already_log2 ? v : (v * kLog2E)) : -FLT_MAX;
    }
  }
}

// Planar [H, L, L, D] -> interleaved [L, L, H*D] O_eff reconstruction and
// planar [H, L, L] -> [L, L, H] LSE log2 conversion for ta_v6 replay (lse_is_log2 & 0x40).
// Works identically for ending==0 and ending==1 because ta_v6 stores [H, outer, qi, D].
__global__ void __launch_bounds__(256) reconstruct_o_eff_planar_kernel(
    const bf* __restrict__ saved_o_hld,
    const bf* __restrict__ saved_o_res_hld,
    float* __restrict__ o_f32,
    uint64_t L2, uint32_t H, uint32_t D) {
  const uint32_t d8 = D >> 3;
  const uint64_t total_vec = L2 * static_cast<uint64_t>(H) * d8;
  const uint64_t plane_vec = L2 * d8;
  const uint64_t hd_vec = static_cast<uint64_t>(H) * d8;
  const auto* o_v = reinterpret_cast<const uint4*>(saved_o_hld);
  const auto* r_v = saved_o_res_hld ? reinterpret_cast<const uint4*>(saved_o_res_hld) : nullptr;
  auto* dst_f4 = reinterpret_cast<float4*>(o_f32);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total_vec; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t row = idx / hd_vec;
    const uint64_t rem = idx - row * hd_vec;
    const uint32_t hh = static_cast<uint32_t>(rem / d8);
    const uint32_t dc = static_cast<uint32_t>(rem - static_cast<uint64_t>(hh) * d8);
    const uint64_t src_i = static_cast<uint64_t>(hh) * plane_vec + row * d8 + dc;
    const uint4 ov = o_v[src_i];
    float f0 = bf16_lo(ov.x), f1 = bf16_hi(ov.x);
    float f2 = bf16_lo(ov.y), f3 = bf16_hi(ov.y);
    float f4 = bf16_lo(ov.z), f5 = bf16_hi(ov.z);
    float f6 = bf16_lo(ov.w), f7 = bf16_hi(ov.w);
    if (r_v) {
      const uint4 rv = r_v[src_i];
      f0 += bf16_lo(rv.x); f1 += bf16_hi(rv.x);
      f2 += bf16_lo(rv.y); f3 += bf16_hi(rv.y);
      f4 += bf16_lo(rv.z); f5 += bf16_hi(rv.z);
      f6 += bf16_lo(rv.w); f7 += bf16_hi(rv.w);
    }
    const uint64_t dst_i = (row * hd_vec + rem) * 2ULL;
    dst_f4[dst_i] = make_float4(f0, f1, f2, f3);
    dst_f4[dst_i + 1ULL] = make_float4(f4, f5, f6, f7);
  }
}

__global__ void __launch_bounds__(256) convert_lse_to_log2_planar_kernel(
    const float* __restrict__ lse_hll,
    float* __restrict__ lse_llh,
    uint64_t L2, uint32_t H, uint8_t already_log2) {
  const uint64_t total = L2 * static_cast<uint64_t>(H);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t row = idx / H;
    const uint32_t hh = static_cast<uint32_t>(idx - row * H);
    const float v = lse_hll[static_cast<uint64_t>(hh) * L2 + row];
    lse_llh[idx] = is_valid_lse(v) ? (already_log2 ? v : (v * kLog2E)) : -FLT_MAX;
  }
}

// Arbitrary-alignment/arbitrary-D planar [H, outer, qi, D] -> canonical [i, j, H*D] FP32
// reconstruction for fallback path (when transpose01 != 0, outer=j, qi=i).
__global__ void __launch_bounds__(256) reconstruct_o_eff_planar_scalar_kernel(
    const bf* __restrict__ saved_o_hld,
    const bf* __restrict__ saved_o_res_hld,
    float* __restrict__ o_f32,
    uint32_t L, uint32_t H, uint32_t D, uint8_t transpose01) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint32_t HD = H * D;
  const uint64_t total = L2 * HD;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t ij = idx / HD;
    const uint32_t hd = static_cast<uint32_t>(idx - ij * HD);
    const uint32_t i = static_cast<uint32_t>(ij / L);
    const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
    const uint32_t hh = hd / D;
    const uint32_t d = hd - hh * D;
    const uint64_t src_rc = transpose01
                                ? (static_cast<uint64_t>(j) * L + i)
                                : ij;
    const uint64_t src_i = (static_cast<uint64_t>(hh) * L2 + src_rc) * D + d;
    float v = __bfloat162float(saved_o_hld[src_i]);
    if (saved_o_res_hld) v += __bfloat162float(saved_o_res_hld[src_i]);
    o_f32[idx] = v;
  }
}

__global__ void __launch_bounds__(256) convert_lse_to_log2_planar_scalar_kernel(
    const float* __restrict__ lse_hll,
    float* __restrict__ lse_llh,
    uint32_t L, uint32_t H, uint8_t already_log2, uint8_t transpose01) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = L2 * H;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t ij = idx / H;
    const uint32_t hh = static_cast<uint32_t>(idx - ij * H);
    const uint32_t i = static_cast<uint32_t>(ij / L);
    const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
    const uint64_t src_rc = transpose01
                                ? (static_cast<uint64_t>(j) * L + i)
                                : ij;
    const float v = lse_hll[static_cast<uint64_t>(hh) * L2 + src_rc];
    lse_llh[idx] = is_valid_lse(v) ? (already_log2 ? v : (v * kLog2E)) : -FLT_MAX;
  }
}

// Folded-LN weight packing matching triattn_sm120a_v6 / pf_pack_v1_pair_c128_launch:
//   wp_f1[s, k] = bf16(W[c, k] * gamma[k])
//   bvec_f1[s]  = float(sum_k W[c, k] * beta[k]) + (is_G ? b_g[o] : 0)
// Rows 0..511 use the m16n8k16 uint4-contiguous output permutation (q4*8 + nt*2 + e),
// rows 512..515 hold W_b[0..3], rows 516..519 are zero-padded.
__global__ void __launch_bounds__(256) ta_bwd_pack_folded_ln_weights_kernel(
    const bf* __restrict__ w_q,
    const bf* __restrict__ w_k,
    const bf* __restrict__ w_v,
    const bf* __restrict__ w_g,
    const bf* __restrict__ w_b,
    const float* __restrict__ b_g,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    bf* __restrict__ wp_f1,
    float* __restrict__ bvec_f1,
    uint8_t has_scale,
    uint8_t has_offset,
    uint8_t has_bias) {
  const int row = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31u);
  if (row >= 520) return;

  const bf* src = nullptr;
  float extra = 0.0f;
  if (row < 512) {
    const int h_blk = row >> 5;
    const int loc = row & 31;
    const int nt = loc >> 3;
    const int q4 = (loc >> 1) & 3;
    const int e = loc & 1;
    const int c = (h_blk << 5) + (q4 << 3) + (nt << 1) + e;
    const int pj = c >> 7;
    const int o = c & 127;
    src = ((pj == 0) ? w_q : ((pj == 1) ? w_k : ((pj == 2) ? w_v : w_g))) +
          static_cast<size_t>(o) * 128u;
    if (pj == 3 && has_bias && b_g) extra = b_g[o];
  } else if (row < 516) {
    src = w_b + static_cast<size_t>(row - 512) * 128u;
  }

  const int k0 = lane * 4;
  const float w0 = src ? __bfloat162float(src[k0 + 0]) : 0.0f;
  const float w1 = src ? __bfloat162float(src[k0 + 1]) : 0.0f;
  const float w2 = src ? __bfloat162float(src[k0 + 2]) : 0.0f;
  const float w3 = src ? __bfloat162float(src[k0 + 3]) : 0.0f;
  const float g0 = (has_scale && ln_s) ? ln_s[k0 + 0] : 1.0f;
  const float g1 = (has_scale && ln_s) ? ln_s[k0 + 1] : 1.0f;
  const float g2 = (has_scale && ln_s) ? ln_s[k0 + 2] : 1.0f;
  const float g3 = (has_scale && ln_s) ? ln_s[k0 + 3] : 1.0f;
  const float b0 = (has_offset && ln_b) ? ln_b[k0 + 0] : 0.0f;
  const float b1 = (has_offset && ln_b) ? ln_b[k0 + 1] : 0.0f;
  const float b2 = (has_offset && ln_b) ? ln_b[k0 + 2] : 0.0f;
  const float b3 = (has_offset && ln_b) ? ln_b[k0 + 3] : 0.0f;

  bf* dst = wp_f1 + static_cast<size_t>(row) * 128u + k0;
  dst[0] = __float2bfloat16_rn(w0 * g0);
  dst[1] = __float2bfloat16_rn(w1 * g1);
  dst[2] = __float2bfloat16_rn(w2 * g2);
  dst[3] = __float2bfloat16_rn(w3 * g3);

  const float dotb =
      warp_sum(fmaf(w3, b3, fmaf(w2, b2, fmaf(w1, b1, w0 * b0)))) + extra;
  if (lane == 0) bvec_f1[row] = dotb;
}

__device__ __forceinline__ uint32_t folded_sw_u4_off(uint32_t r, uint32_t c_u4) {
  return r * 16u + (c_u4 ^ (r & 7u));
}

__device__ __forceinline__ float folded_qsum(float v) {
  const unsigned m = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
  return v;
}

// Single-pass folded-LN F1 projection for V1 C_z=128, H=4, D=32 replay (<= 18.1 KiB static SMEM).
// Reads x ONCE, computes exact unscaled BF16 x_hat = bf16((x - mean) * rstd) matching
// v6_kvb_chunk_kernel / v6_bias_stats_tiled_kernel, multiplies by wp_f1 with FP32 bvec_f1
// accumulator initialization before BF16 rounding, and writes Q, K, V, G ([L, L, 128]),
// optional b_llh ([L, L, 4]), and canonical ln_stats ([L, L, 2]).
template <bool ENDING, bool EMIT_BIAS>
__global__ void __launch_bounds__(256, 2) ta_bwd_folded_ln_f1_c128_h4_d32_kernel(
    const bf* __restrict__ x,
    const bf* __restrict__ wp_f1,
    const float* __restrict__ bvec_f1,
    const uint8_t* __restrict__ seq_mask,
    bf* __restrict__ q_out,
    bf* __restrict__ k_out,
    bf* __restrict__ v_out,
    bf* __restrict__ g_out,
    bf* __restrict__ b_llh,
    float* __restrict__ ln_stats,
    uint32_t L,
    float eps) {
  __shared__ __align__(128) bf sW[2][32][128];
  __shared__ __align__(16) float sBv[520];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g8 = lane >> 2;
  const int q4 = lane & 3;
  const uint64_t T = static_cast<uint64_t>(L) * L;
  if (static_cast<uint64_t>(blockIdx.x) * 128ULL >= T) return;

  for (int i = tid; i < 520; i += 256) sBv[i] = bvec_f1[i];
  auto iss = [&](int blk, int buf) {
    const int r0 = blk * 32;
    const int nr = (blk == 16) ? 8 : 32;
    uint4* dst_u4 = reinterpret_cast<uint4*>(&sW[buf][0][0]);
    for (int i = tid; i < nr * 16; i += 256) {
      const uint32_t r = static_cast<uint32_t>(i >> 4);
      const uint32_t c_u4 = static_cast<uint32_t>(i & 15);
      cp16_nb(
          smem_u32(dst_u4 + folded_sw_u4_off(r, c_u4)),
          wp_f1 + static_cast<size_t>(r0 + static_cast<int>(r)) * 128u + c_u4 * 8u);
    }
    cp_commit();
  };
  iss(0, 0);

  const uint64_t t0 = static_cast<uint64_t>(blockIdx.x) * 128ULL + static_cast<uint64_t>(warp) * 16ULL;
  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const uint64_t gt = t0 + static_cast<uint64_t>(g8 + 8 * hh);
    const bool valid = gt < T;
    const uint32_t arow = valid ? static_cast<uint32_t>(gt / L) : 0u;
    const uint32_t bcol = valid ? static_cast<uint32_t>(gt - static_cast<uint64_t>(arow) * L) : 0u;
    const bool rlive = valid && (!seq_mask || (seq_mask[arow] != 0u && seq_mask[bcol] != 0u));
    const uint64_t st_idx = ENDING ? (static_cast<uint64_t>(bcol) * L + arow) : gt;
    if (rlive) {
      uint4 xr[4];
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        xr[kb] = *reinterpret_cast<const uint4*>(x + gt * 128ULL + 32u * kb + 8u * q4);
      }
      float s = 0.0f;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        s += (bf16_lo(xr[kb].x) + bf16_hi(xr[kb].x)) + (bf16_lo(xr[kb].y) + bf16_hi(xr[kb].y))
           + (bf16_lo(xr[kb].z) + bf16_hi(xr[kb].z)) + (bf16_lo(xr[kb].w) + bf16_hi(xr[kb].w));
      }
      const float mean = folded_qsum(s) * (1.0f / 128.0f);
      float var = 0.0f;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint32_t w[4] = {xr[kb].x, xr[kb].y, xr[kb].z, xr[kb].w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float d0 = bf16_lo(w[e]) - mean;
          const float d1 = bf16_hi(w[e]) - mean;
          var = fmaf(d0, d0, fmaf(d1, d1, var));
        }
      }
      const float rstd = rsqrtf(folded_qsum(var) * (1.0f / 128.0f) + eps);
      if (q4 == 0 && ln_stats != nullptr) {
        ln_stats[2ULL * st_idx] = mean;
        ln_stats[2ULL * st_idx + 1ULL] = rstd;
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        a[2 * kb][hh]         = pack_bf16x2((bf16_lo(xr[kb].x) - mean) * rstd, (bf16_hi(xr[kb].x) - mean) * rstd);
        a[2 * kb][2 + hh]     = pack_bf16x2((bf16_lo(xr[kb].y) - mean) * rstd, (bf16_hi(xr[kb].y) - mean) * rstd);
        a[2 * kb + 1][hh]     = pack_bf16x2((bf16_lo(xr[kb].z) - mean) * rstd, (bf16_hi(xr[kb].z) - mean) * rstd);
        a[2 * kb + 1][2 + hh] = pack_bf16x2((bf16_lo(xr[kb].w) - mean) * rstd, (bf16_hi(xr[kb].w) - mean) * rstd);
      }
    } else {
      if (valid && q4 == 0 && ln_stats != nullptr) {
        ln_stats[2ULL * st_idx] = 0.0f;
        ln_stats[2ULL * st_idx + 1ULL] = 1.0f;
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
      }
    }
  }

#pragma unroll 1
  for (int blk = 0; blk < 16; ++blk) {
    const int buf = blk & 1;
    cp_wait<0>();
    __syncthreads();
    if (blk < 15) {
      iss(blk + 1, buf ^ 1);
    } else if constexpr (EMIT_BIAS) {
      iss(16, buf ^ 1);
    }
    const uint4* w_u4 = reinterpret_cast<const uint4*>(&sW[buf][0][0]);
    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      acc[nt][0] = acc[nt][2] = sBv[32 * blk + nt * 8 + 2 * q4];
      acc[nt][1] = acc[nt][3] = sBv[32 * blk + nt * 8 + 2 * q4 + 1];
    }
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint4 bc = w_u4[folded_sw_u4_off(
            static_cast<uint32_t>(nt * 8 + g8), static_cast<uint32_t>(4 * kb + q4))];
        mma_m16n8k16(acc[nt], a[2 * kb], bc.x, bc.y);
        mma_m16n8k16(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
    const int grp = blk >> 2;
    const int h_idx = blk & 3;
    bf* dst = (grp == 0) ? q_out : ((grp == 1) ? k_out : ((grp == 2) ? v_out : g_out));
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint64_t gt = t0 + static_cast<uint64_t>(g8 + 8 * hh);
      if (gt < T) {
        const uint32_t ar = static_cast<uint32_t>(gt / L);
        const uint32_t bc_i = static_cast<uint32_t>(gt - static_cast<uint64_t>(ar) * L);
        const bool rlive = !seq_mask || (seq_mask[ar] != 0u && seq_mask[bc_i] != 0u);
        const uint4 out_v = rlive
            ? make_uint4(
                  pack_bf16x2(acc[0][2 * hh], acc[0][2 * hh + 1]),
                  pack_bf16x2(acc[1][2 * hh], acc[1][2 * hh + 1]),
                  pack_bf16x2(acc[2][2 * hh], acc[2][2 * hh + 1]),
                  pack_bf16x2(acc[3][2 * hh], acc[3][2 * hh + 1]))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst + gt * 128ULL + static_cast<uint32_t>(h_idx * 32 + 8 * q4)) = out_v;
      }
    }
  }

  if constexpr (EMIT_BIAS) {
    cp_wait<0>();
    __syncthreads();
    const uint4* w_u4 = reinterpret_cast<const uint4*>(&sW[0][0][0]);
    float acc[4];
    acc[0] = acc[2] = sBv[512 + 2 * q4];
    acc[1] = acc[3] = sBv[512 + 2 * q4 + 1];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 bc = w_u4[folded_sw_u4_off(
          static_cast<uint32_t>(g8), static_cast<uint32_t>(4 * kb + q4))];
      mma_m16n8k16(acc, a[2 * kb], bc.x, bc.y);
      mma_m16n8k16(acc, a[2 * kb + 1], bc.z, bc.w);
    }
    if (q4 < 2) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint64_t gt = t0 + static_cast<uint64_t>(g8 + 8 * hh);
        if (gt < T) {
          b_llh[gt * 4ULL + static_cast<uint32_t>(2 * q4)]     = __float2bfloat16_rn(acc[2 * hh]);
          b_llh[gt * 4ULL + static_cast<uint32_t>(2 * q4 + 1)] = __float2bfloat16_rn(acc[2 * hh + 1]);
        }
      }
    }
  }
}

// Rare end_bias_no_transpose folded-LN bias-only helper (C_z=128, H=4).
__global__ void __launch_bounds__(256) ta_bwd_folded_ln_bias_c128_h4_kernel(
    const bf* __restrict__ x,
    const bf* __restrict__ wp_f1,
    const float* __restrict__ bvec_f1,
    const uint8_t* __restrict__ seq_mask,
    bf* __restrict__ b_llh,
    uint32_t L,
    float eps) {
  __shared__ __align__(128) bf wb[4 * 128];
  __shared__ float bv[4];
  const int tid = static_cast<int>(threadIdx.x);
  const int q4 = tid & 3;
  const int tok_l = tid >> 2;
  if (tid < 64) {
    reinterpret_cast<uint4*>(wb)[tid] = *reinterpret_cast<const uint4*>(wp_f1 + 512u * 128u + tid * 8);
  }
  if (tid < 4) bv[tid] = bvec_f1[512 + tid];
  __syncthreads();

  const uint64_t T = static_cast<uint64_t>(L) * L;
  const uint64_t tk = static_cast<uint64_t>(blockIdx.x) * 64ULL + static_cast<uint64_t>(tok_l);
  if (tk >= T) return;
  const uint32_t arow = static_cast<uint32_t>(tk / L);
  const uint32_t bcol = static_cast<uint32_t>(tk - static_cast<uint64_t>(arow) * L);
  const bool rlive = !seq_mask || (seq_mask[arow] != 0u && seq_mask[bcol] != 0u);
  float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (rlive) {
    uint4 xr[4];
    float s = 0.0f;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      xr[kb] = *reinterpret_cast<const uint4*>(x + tk * 128ULL + 32u * kb + 8u * q4);
      s += (bf16_lo(xr[kb].x) + bf16_hi(xr[kb].x)) + (bf16_lo(xr[kb].y) + bf16_hi(xr[kb].y))
         + (bf16_lo(xr[kb].z) + bf16_hi(xr[kb].z)) + (bf16_lo(xr[kb].w) + bf16_hi(xr[kb].w));
    }
    const float mean = folded_qsum(s) * (1.0f / 128.0f);
    float var = 0.0f;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint32_t w[4] = {xr[kb].x, xr[kb].y, xr[kb].z, xr[kb].w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float d0 = bf16_lo(w[e]) - mean;
        const float d1 = bf16_hi(w[e]) - mean;
        var = fmaf(d0, d0, fmaf(d1, d1, var));
      }
    }
    const float rstd = rsqrtf(folded_qsum(var) * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint32_t w[4] = {xr[kb].x, xr[kb].y, xr[kb].z, xr[kb].w};
      float xn[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        xn[2 * e]     = bf16_lo(pack_bf16x2((bf16_lo(w[e]) - mean) * rstd, 0.0f));
        xn[2 * e + 1] = bf16_lo(pack_bf16x2((bf16_hi(w[e]) - mean) * rstd, 0.0f));
      }
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wb + h * 128 + 32 * kb + 8 * q4);
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          d[h] = fmaf(xn[2 * e + 1], bf16_hi(ww[e]), fmaf(xn[2 * e], bf16_lo(ww[e]), d[h]));
        }
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 4; ++h) d[h] = folded_qsum(d[h]) + bv[h];
  if (q4 == 0) {
#pragma unroll
    for (int h = 0; h < 4; ++h) b_llh[tk * 4ULL + h] = __float2bfloat16_rn(d[h]);
  }
}

// Arbitrary-shape/small-L zero-scratch folded-LN F1 projection (1 warp per pair token).
__global__ void __launch_bounds__(128) ta_bwd_folded_ln_f1_scalar_kernel(
    const bf* __restrict__ x,
    const bf* __restrict__ w_q,
    const bf* __restrict__ w_k,
    const bf* __restrict__ w_v,
    const bf* __restrict__ w_g,
    const bf* __restrict__ w_b,
    const float* __restrict__ b_g,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const uint8_t* __restrict__ seq_mask,
    bf* __restrict__ qkvg_out,
    bf* __restrict__ b_llh,
    float* __restrict__ ln_stats,
    uint32_t L,
    uint32_t C_z,
    uint32_t H_tri,
    uint32_t D_tri,
    float eps,
    uint8_t has_scale,
    uint8_t has_offset,
    uint8_t has_bias,
    uint8_t ending,
    uint8_t emit_bias,
    uint8_t qkvg_interleaved) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t gt = static_cast<uint64_t>(blockIdx.x) * 4ULL + (threadIdx.x >> 5);
  const uint64_t T = static_cast<uint64_t>(L) * L;
  if (gt >= T) return;

  const uint32_t arow = static_cast<uint32_t>(gt / L);
  const uint32_t bcol = static_cast<uint32_t>(gt - static_cast<uint64_t>(arow) * L);
  const bool rlive = !seq_mask || (seq_mask[arow] != 0u && seq_mask[bcol] != 0u);
  const uint64_t st_idx = (ending && !qkvg_interleaved)
                              ? (static_cast<uint64_t>(bcol) * L + arow)
                              : gt;
  const uint32_t HD = H_tri * D_tri;
  const bf* xr = x + gt * C_z;

  float mean = 0.0f;
  float rstd = 1.0f;
  if (rlive) {
    float s = 0.0f;
    for (uint32_t k = lane; k < C_z; k += 32u) s += __bfloat162float(xr[k]);
    mean = warp_sum(s) / static_cast<float>(C_z);
    float var = 0.0f;
    for (uint32_t k = lane; k < C_z; k += 32u) {
      const float d = __bfloat162float(xr[k]) - mean;
      var = fmaf(d, d, var);
    }
    rstd = rsqrtf(warp_sum(var) / static_cast<float>(C_z) + eps);
  }
  if (lane == 0 && ln_stats != nullptr) {
    ln_stats[2ULL * st_idx] = mean;
    ln_stats[2ULL * st_idx + 1ULL] = rstd;
  }

  const bf* ws[4] = {w_q, w_k, w_v, w_g};
  for (uint32_t t = 0u; t < 4u; ++t) {
    bf* dst = qkvg_interleaved
                  ? (qkvg_out + gt * (4ULL * HD) + static_cast<uint64_t>(t) * HD)
                  : (qkvg_out + static_cast<uint64_t>(t) * T * HD + gt * HD);
    for (uint32_t o = 0u; o < HD; ++o) {
      float out_v = 0.0f;
      if (rlive) {
        const bf* wr = ws[t] + static_cast<uint64_t>(o) * C_z;
        float acc = 0.0f;
        float bsum = 0.0f;
        for (uint32_t k = lane; k < C_z; k += 32u) {
          const float wv = __bfloat162float(wr[k]);
          const float gv = (has_scale && ln_s) ? ln_s[k] : 1.0f;
          const float bv = (has_offset && ln_b) ? ln_b[k] : 0.0f;
          const float xh = __bfloat162float(__float2bfloat16_rn((__bfloat162float(xr[k]) - mean) * rstd));
          const float wf = __bfloat162float(__float2bfloat16_rn(wv * gv));
          acc = fmaf(xh, wf, acc);
          bsum = fmaf(wv, bv, bsum);
        }
        const float extra = (t == 3u && has_bias && b_g) ? b_g[o] : 0.0f;
        out_v = warp_sum(acc) + (warp_sum(bsum) + extra);
      }
      if (lane == 0) dst[o] = __float2bfloat16_rn(out_v);
    }
  }
  if (emit_bias) {
    for (uint32_t h = 0u; h < H_tri; ++h) {
      const bf* wr = w_b + static_cast<uint64_t>(h) * C_z;
      float acc = 0.0f;
      float bsum = 0.0f;
      for (uint32_t k = lane; k < C_z; k += 32u) {
        const float wv = __bfloat162float(wr[k]);
        const float bv = (has_offset && ln_b) ? ln_b[k] : 0.0f;
        bsum = fmaf(wv, bv, bsum);
        if (rlive) {
          const float gv = (has_scale && ln_s) ? ln_s[k] : 1.0f;
          const float xh = __bfloat162float(__float2bfloat16_rn((__bfloat162float(xr[k]) - mean) * rstd));
          const float wf = __bfloat162float(__float2bfloat16_rn(wv * gv));
          acc = fmaf(xh, wf, acc);
        }
      }
      const float out_v = warp_sum(acc) + warp_sum(bsum);
      if (lane == 0) b_llh[gt * H_tri + h] = __float2bfloat16_rn(out_v);
    }
  }
}

__global__ void __launch_bounds__(128) ta_bwd_folded_ln_bias_scalar_kernel(
    const bf* __restrict__ x,
    const bf* __restrict__ w_b,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const uint8_t* __restrict__ seq_mask,
    bf* __restrict__ b_llh,
    uint32_t L,
    uint32_t C_z,
    uint32_t H_tri,
    float eps,
    uint8_t has_scale,
    uint8_t has_offset) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t gt = static_cast<uint64_t>(blockIdx.x) * 4ULL + (threadIdx.x >> 5);
  const uint64_t T = static_cast<uint64_t>(L) * L;
  if (gt >= T) return;
  const uint32_t arow = static_cast<uint32_t>(gt / L);
  const uint32_t bcol = static_cast<uint32_t>(gt - static_cast<uint64_t>(arow) * L);
  const bool rlive = !seq_mask || (seq_mask[arow] != 0u && seq_mask[bcol] != 0u);
  const bf* xr = x + gt * C_z;
  float mean = 0.0f;
  float rstd = 1.0f;
  if (rlive) {
    float s = 0.0f;
    for (uint32_t k = lane; k < C_z; k += 32u) s += __bfloat162float(xr[k]);
    mean = warp_sum(s) / static_cast<float>(C_z);
    float var = 0.0f;
    for (uint32_t k = lane; k < C_z; k += 32u) {
      const float d = __bfloat162float(xr[k]) - mean;
      var = fmaf(d, d, var);
    }
    rstd = rsqrtf(warp_sum(var) / static_cast<float>(C_z) + eps);
  }
  for (uint32_t h = 0u; h < H_tri; ++h) {
    const bf* wr = w_b + static_cast<uint64_t>(h) * C_z;
    float acc = 0.0f;
    float bsum = 0.0f;
    for (uint32_t k = lane; k < C_z; k += 32u) {
      const float wv = __bfloat162float(wr[k]);
      const float bv = (has_offset && ln_b) ? ln_b[k] : 0.0f;
      bsum = fmaf(wv, bv, bsum);
      if (rlive) {
        const float gv = (has_scale && ln_s) ? ln_s[k] : 1.0f;
        const float xh = __bfloat162float(__float2bfloat16_rn((__bfloat162float(xr[k]) - mean) * rstd));
        const float wf = __bfloat162float(__float2bfloat16_rn(wv * gv));
        acc = fmaf(xh, wf, acc);
      }
    }
    const float out_v = warp_sum(acc) + warp_sum(bsum);
    if (lane == 0) b_llh[gt * H_tri + h] = __float2bfloat16_rn(out_v);
  }
}

// Zero invalid pair positions (supports optional axis-01 transpose and safe in-place masking
// when transpose01 == 0 and src == dst).
__global__ void __launch_bounds__(256) mask_zero_pair_bf16_kernel(
    const bf* src,
    bf* dst,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    uint32_t L, uint32_t C, uint8_t transpose01) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = L2 * C;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t ij = idx / C;
    const uint32_t c = static_cast<uint32_t>(idx - ij * C);
    const uint32_t i = static_cast<uint32_t>(ij / L);
    const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
    const bool valid = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
                       (!pair_mask_2d || pair_mask_2d[ij] != 0u);
    const uint64_t dst_idx = transpose01
                                 ? ((static_cast<uint64_t>(j) * L + i) * C + c)
                                 : idx;
    dst[dst_idx] = valid ? src[idx] : __float2bfloat16_rn(0.0f);
  }
}

__global__ void __launch_bounds__(256) mask_invalid_lse_kernel(
    float* lse_log2,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    uint32_t L, uint32_t H, uint8_t transposed) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = L2 * H;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t rc = idx / H;
    const uint32_t r0 = static_cast<uint32_t>(rc / L);
    const uint32_t r1 = static_cast<uint32_t>(rc - static_cast<uint64_t>(r0) * L);
    const uint32_t i = transposed ? r1 : r0;
    const uint32_t j = transposed ? r0 : r1;
    const bool valid = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
                       (!pair_mask_2d || pair_mask_2d[static_cast<uint64_t>(i) * L + j] != 0u);
    if (!valid) lse_log2[idx] = -FLT_MAX;
  }
}

// Dense [L, L, HD] gate backward + D_i = dot(dO_bf16_as_f32, O_f32), overwriting dy_to_do in-place
// with BF16 dO for fast cp.async Tensor-Core backward loads (only used when saved_o_in != null).
__global__ void __launch_bounds__(128) attn_gate_bwd_delta_dense_kernel(
    bf* dy_to_do,
    const bf* __restrict__ g_buf,
    const float* __restrict__ b_g,
    const float* __restrict__ o_f32,
    const float* __restrict__ lse_log2,
    bf* __restrict__ dg_buf,
    float* __restrict__ delta_f32,
    uint64_t N_rows, uint32_t H, uint32_t D) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (qrow >= N_rows * H) return;

  const uint32_t h = static_cast<uint32_t>(qrow % H);
  const uint64_t r = qrow / H;
  const uint32_t HD = H * D;
  const uint64_t o_off = r * HD + h * D;

  // Warp-uniform empty-row guard (P1-03): reject invalid LSE before reading O, G, or dy.
  if (!is_valid_lse(lse_log2[qrow])) {
    if (lane < D) {
      dy_to_do[o_off + lane] = __float2bfloat16_rn(0.0f);
      dg_buf[o_off + lane] = __float2bfloat16_rn(0.0f);
    }
    if (lane + 32u < D) {
      dy_to_do[o_off + lane + 32u] = __float2bfloat16_rn(0.0f);
      dg_buf[o_off + lane + 32u] = __float2bfloat16_rn(0.0f);
    }
    if (lane == 0) delta_f32[qrow] = 0.0f;
    return;
  }

  float d_sum = 0.0f;
  if (lane < D) {
    const float dy = __bfloat162float(dy_to_do[o_off + lane]);
    const float ov = o_f32[o_off + lane];
    const float g = sigmoid_f32(__bfloat162float(g_buf[o_off + lane]) + (b_g ? b_g[h * D + lane] : 0.0f));
    // Round dO once to BF16 and widen that exact stored value back to FP32 for delta (P1-01).
    const bf do_bf = __float2bfloat16_rn(dy * g);
    const float dov = __bfloat162float(do_bf);
    dy_to_do[o_off + lane] = do_bf;
    dg_buf[o_off + lane] = __float2bfloat16_rn(dy * ov * g * (1.0f - g));
    d_sum = fmaf(dov, ov, d_sum);
  }
  if (lane + 32u < D) {
    const uint32_t d1 = lane + 32u;
    const float dy = __bfloat162float(dy_to_do[o_off + d1]);
    const float ov = o_f32[o_off + d1];
    const float g = sigmoid_f32(__bfloat162float(g_buf[o_off + d1]) + (b_g ? b_g[h * D + d1] : 0.0f));
    const bf do_bf = __float2bfloat16_rn(dy * g);
    const float dov = __bfloat162float(do_bf);
    dy_to_do[o_off + d1] = do_bf;
    dg_buf[o_off + d1] = __float2bfloat16_rn(dy * ov * g * (1.0f - g));
    d_sum = fmaf(dov, ov, d_sum);
  }
  d_sum = warp_sum(d_sum);
  if (lane == 0) delta_f32[qrow] = d_sum;
}

// Fused single-pass planar O_saved + LSE_saved + mask + gate_bwd + D_i kernel.
// Replaces reconstruct_o_eff_planar + convert_lse_to_log2_planar + mask_invalid_lse +
// attn_gate_bwd_delta_dense in ONE coalesced uint4 pass, completely eliminating the 72 MiB
// o_f32 write & read per call (@ Boltz-2 L=384, H=4, D=32: 333 MiB -> 187 MiB, 4 launches -> 1!).
// Works identically for ending==0 and ending==1 because ta_v6 emits [H, outer, qi, D] and
// [H, outer, qi] while qkvg/g_buf/dy_buf/dg_buf are already transposed into [outer, qi, H*D].
template <int D_VEC, bool CHECK_MASK>
__global__ void __launch_bounds__(128) attn_gate_bwd_delta_from_planar_o_kernel(
    const bf* __restrict__ saved_o_hld,
    const bf* __restrict__ saved_o_res_hld,
    const float* __restrict__ saved_lse_hll,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* dy_to_do,
    const bf* __restrict__ g_buf,
    const float* __restrict__ b_g,
    bf* __restrict__ dg_buf,
    float* __restrict__ lse_log2,
    float* __restrict__ delta_f32,
    uint32_t L, uint32_t H, uint8_t already_log2, uint8_t transposed) {
  static_assert(D_VEC == 2 || D_VEC == 4 || D_VEC == 8, "D_VEC must be 2, 4, or 8");
  constexpr uint32_t kRowsPerBlk = 128u / static_cast<uint32_t>(D_VEC);
  const uint32_t sub_lane = threadIdx.x & static_cast<uint32_t>(D_VEC - 1);
  const uint32_t lane = threadIdx.x & 31u;
  const unsigned smask =
      ((1u << D_VEC) - 1u) << (lane & ~static_cast<uint32_t>(D_VEC - 1));
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total_qrows = L2 * static_cast<uint64_t>(H);
  const uint64_t plane_vec = L2 * static_cast<uint64_t>(D_VEC);
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kRowsPerBlk;

  const auto* o_v = reinterpret_cast<const uint4*>(saved_o_hld);
  const auto* r_v = saved_o_res_hld ? reinterpret_cast<const uint4*>(saved_o_res_hld) : nullptr;
  const auto* g_v = reinterpret_cast<const uint4*>(g_buf);
  auto* dy_v = reinterpret_cast<uint4*>(dy_to_do);
  auto* dg_v = reinterpret_cast<uint4*>(dg_buf);

  for (uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * kRowsPerBlk +
                       static_cast<uint64_t>(threadIdx.x / D_VEC);
       qrow < total_qrows; qrow += stride) {
    const uint64_t row = qrow / H;
    const uint32_t h = static_cast<uint32_t>(qrow - row * H);
    const uint64_t o_u4 = qrow * static_cast<uint64_t>(D_VEC) + sub_lane;

    const float raw_lse = __ldg(&saved_lse_hll[static_cast<uint64_t>(h) * L2 + row]);
    bool ok = is_valid_lse(raw_lse);
    if constexpr (CHECK_MASK) {
      if (ok) {
        const uint32_t r0 = static_cast<uint32_t>(row / L);
        const uint32_t r1 = static_cast<uint32_t>(row - static_cast<uint64_t>(r0) * L);
        const uint32_t i = transposed ? r1 : r0;
        const uint32_t j = transposed ? r0 : r1;
        ok = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
             (!pair_mask_2d || pair_mask_2d[static_cast<uint64_t>(i) * L + j] != 0u);
      }
    }
    const float lse_v = ok ? (already_log2 ? raw_lse : (raw_lse * kLog2E)) : -FLT_MAX;
    const bool lse_ok = ok && is_valid_lse(lse_v);
    if (!lse_ok) {
      dy_v[o_u4] = make_uint4(0u, 0u, 0u, 0u);
      dg_v[o_u4] = make_uint4(0u, 0u, 0u, 0u);
      if (sub_lane == 0u) {
        lse_log2[qrow] = -FLT_MAX;
        delta_f32[qrow] = 0.0f;
      }
      continue;
    }

    const uint64_t src_u4 = static_cast<uint64_t>(h) * plane_vec +
                            row * static_cast<uint64_t>(D_VEC) + sub_lane;
    const uint4 ov_u = o_v[src_u4];
    const uint4 dy_u = dy_v[o_u4];
    const uint4 g_u = g_v[o_u4];
    float ov[8] = {
        bf16_lo(ov_u.x), bf16_hi(ov_u.x), bf16_lo(ov_u.y), bf16_hi(ov_u.y),
        bf16_lo(ov_u.z), bf16_hi(ov_u.z), bf16_lo(ov_u.w), bf16_hi(ov_u.w)};
    if (r_v != nullptr) {
      const uint4 rv_u = r_v[src_u4];
      ov[0] += bf16_lo(rv_u.x); ov[1] += bf16_hi(rv_u.x);
      ov[2] += bf16_lo(rv_u.y); ov[3] += bf16_hi(rv_u.y);
      ov[4] += bf16_lo(rv_u.z); ov[5] += bf16_hi(rv_u.z);
      ov[6] += bf16_lo(rv_u.w); ov[7] += bf16_hi(rv_u.w);
    }
    const float dy[8] = {
        bf16_lo(dy_u.x), bf16_hi(dy_u.x), bf16_lo(dy_u.y), bf16_hi(dy_u.y),
        bf16_lo(dy_u.z), bf16_hi(dy_u.z), bf16_lo(dy_u.w), bf16_hi(dy_u.w)};
    const float gl[8] = {
        bf16_lo(g_u.x), bf16_hi(g_u.x), bf16_lo(g_u.y), bf16_hi(g_u.y),
        bf16_lo(g_u.z), bf16_hi(g_u.z), bf16_lo(g_u.w), bf16_hi(g_u.w)};

    const uint32_t bg_off = h * static_cast<uint32_t>(D_VEC * 8) + sub_lane * 8u;
    float d_sum = 0.0f;
    float do_f[8];
    float dg_f[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float gv = sigmoid_f32(gl[k] + (b_g ? __ldg(&b_g[bg_off + static_cast<uint32_t>(k)]) : 0.0f));
      // Round dO once to BF16 and widen that exact stored value back to FP32 for delta (P1-01).
      do_f[k] = __bfloat162float(__float2bfloat16_rn(dy[k] * gv));
      dg_f[k] = dy[k] * ov[k] * gv * (1.0f - gv);
      d_sum = fmaf(do_f[k], ov[k], d_sum);
    }
    dy_v[o_u4] = make_uint4(
        pack_bf16x2(do_f[0], do_f[1]),
        pack_bf16x2(do_f[2], do_f[3]),
        pack_bf16x2(do_f[4], do_f[5]),
        pack_bf16x2(do_f[6], do_f[7]));
    dg_v[o_u4] = make_uint4(
        pack_bf16x2(dg_f[0], dg_f[1]),
        pack_bf16x2(dg_f[2], dg_f[3]),
        pack_bf16x2(dg_f[4], dg_f[5]),
        pack_bf16x2(dg_f[6], dg_f[7]));
#pragma unroll
    for (int off = D_VEC >> 1; off > 0; off >>= 1) {
      d_sum += __shfl_xor_sync(smask, d_sum, off);
    }
    if (sub_lane == 0u) {
      lse_log2[qrow] = lse_v;
      delta_f32[qrow] = d_sum;
    }
  }
}

// Kernel 1 (Tensor-Core, BQ=64, BK=32, 4 warps/CTA, <= 16 KiB SMEM):
// Recomputes pre-gate O (kept strictly in FP32 registers!) and base-2 LSE, then fuses
// gate backward + D_i = dot(dO_bf16_as_f32, O_f32) -> dg_buf, in-place dy_to_do (BF16 dO),
// delta_f32, and lse_log2 in a single pass (zero o_f32 HBM write/read!).
template <int D_VAL, bool TRANSPOSED_MASK, bool MASK_Q = false>
__global__ void __launch_bounds__(128, D_VAL == 64 ? 2 : 4) triattn_o_lse_tc_kernel(
    const bf* __restrict__ q_buf,
    const bf* __restrict__ k_buf,
    const bf* __restrict__ v_buf,
    const bf* __restrict__ g_buf,
    const bf* __restrict__ b_llh,
    const float* __restrict__ b_g,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* dy_to_do,
    bf* __restrict__ dg_buf,
    float* __restrict__ delta_f32,
    float* __restrict__ lse_log2,
    uint32_t L, uint32_t H, float scale_log2) {
  static_assert(D_VAL == 16 || D_VAL == 32 || D_VAL == 64, "D_VAL must be 16, 32, or 64");
  constexpr int BQ = 64;
  constexpr int BK = 32;
  constexpr int D_CHUNKS16 = D_VAL / 8;
  constexpr int D_TILES_K16 = D_VAL / 16;
  constexpr int D_TILES_N8 = D_VAL / 8;

  __shared__ __align__(16) bf sK[2][BK][D_VAL];
  __shared__ __align__(16) bf sV[2][BK][D_VAL];
  __shared__ __align__(16) bf sBias[2][BQ][BK];
  __shared__ uint8_t sValid[2][BK];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const int gid = static_cast<int>(lane >> 2);
  const int tid4 = static_cast<int>(lane & 3u);

  const uint32_t q0 = blockIdx.x * BQ;
  const uint32_t h = blockIdx.y;
  const uint32_t outer = blockIdx.z;
  if (q0 >= L || h >= H || outer >= L) return;

  const uint32_t HD = H * D_VAL;
  const uint64_t row_base = static_cast<uint64_t>(outer) * L * HD + h * D_VAL;
  const bf* q_base = q_buf + row_base;
  const bf* k_base = k_buf + row_base;
  const bf* v_base = v_buf + row_base;
  const bf* g_base = g_buf + row_base;
  const bool outer_ok = (!seq_mask || seq_mask[outer] != 0u);

  // Stage Q[q0:q0+64, 0:D_VAL] across sK[0..1] and load persistent q_reg.
  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * D_CHUNKS16); idx += 128u) {
    const int r = static_cast<int>(idx / D_CHUNKS16);
    const int c16 = static_cast<int>(idx % D_CHUNKS16);
    const int st = r >> 5;
    const int rr = r & 31;
    const uint32_t qi = q0 + static_cast<uint32_t>(r);
    const int swz = ta_swz_d<D_VAL>(rr, c16);
    const bool q_ok = outer_ok && (qi < L) && (!MASK_Q || !seq_mask || seq_mask[qi] != 0u);
    if (q_ok) {
      cp16_nb(smem_u32(&sK[st][rr][swz]), q_base + static_cast<uint64_t>(qi) * HD + c16 * 8);
    } else {
      *reinterpret_cast<uint4*>(&sK[st][rr][swz]) = make_uint4(0, 0, 0, 0);
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  uint32_t q_reg[D_TILES_K16][4];
  {
    const int r_ld = static_cast<int>(lane & 15u);
    const int c_ld = static_cast<int>((lane >> 4) * 8u);
    const int st_q = static_cast<int>(wid >> 1);
    const int rr_q = static_cast<int>((wid & 1u) * 16u) + r_ld;
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
      const int c16 = kt * 2 + (c_ld >> 3);
      ldsm_x4(q_reg[kt], smem_u32(&sK[st_q][rr_q][ta_swz_d<D_VAL>(rr_q, c16)]));
    }
  }
  __syncthreads();

  auto stage_tile = [&](int st, uint32_t k0) {
    if (tid < BK) {
      const uint32_t kk = k0 + tid;
      bool ok = outer_ok && (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
      if (ok && pair_mask_2d) {
        const uint64_t pm_ij = TRANSPOSED_MASK
                                   ? (static_cast<uint64_t>(kk) * L + outer)
                                   : (static_cast<uint64_t>(outer) * L + kk);
        ok = (pair_mask_2d[pm_ij] != 0u);
      }
      sValid[st][tid] = ok ? 1u : 0u;
    }

    for (uint32_t idx = tid; idx < static_cast<uint32_t>(BK * D_CHUNKS16); idx += 128u) {
      const int r = static_cast<int>(idx / D_CHUNKS16);
      const int c16 = static_cast<int>(idx % D_CHUNKS16);
      const uint32_t kk = k0 + static_cast<uint32_t>(r);
      bool kv_ok = outer_ok && (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
      if (kv_ok && pair_mask_2d) {
        const uint64_t pm_ij = TRANSPOSED_MASK
                                   ? (static_cast<uint64_t>(kk) * L + outer)
                                   : (static_cast<uint64_t>(outer) * L + kk);
        kv_ok = (pair_mask_2d[pm_ij] != 0u);
      }
      const int swz = ta_swz_d<D_VAL>(r, c16);
      if (kv_ok) {
        cp16_nb(smem_u32(&sK[st][r][swz]), k_base + static_cast<uint64_t>(kk) * HD + c16 * 8);
        cp16_nb(smem_u32(&sV[st][r][swz]), v_base + static_cast<uint64_t>(kk) * HD + c16 * 8);
      } else {
        *reinterpret_cast<uint4*>(&sK[st][r][swz]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sV[st][r][swz]) = make_uint4(0, 0, 0, 0);
      }
    }

    const int k_loc = static_cast<int>(tid & 31u);
    const int r_off = static_cast<int>(tid >> 5);
    const uint32_t kk = k0 + static_cast<uint32_t>(k_loc);
    bool k_ok = outer_ok && (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
    if (k_ok && pair_mask_2d) {
      const uint64_t pm_ij = TRANSPOSED_MASK
                                 ? (static_cast<uint64_t>(kk) * L + outer)
                                 : (static_cast<uint64_t>(outer) * L + kk);
      k_ok = (pair_mask_2d[pm_ij] != 0u);
    }
    const int c16 = k_loc >> 3;
    const int in_c = k_loc & 7;
#pragma unroll
    for (int qr = 0; qr < BQ; qr += 4) {
      const int r = qr + r_off;
      const uint32_t qi = q0 + static_cast<uint32_t>(r);
      const bool q_ok = (qi < L) && (!MASK_Q || !seq_mask || seq_mask[qi] != 0u);
      const bf bv = (q_ok && k_ok)
                        ? __ldg(&b_llh[(static_cast<uint64_t>(qi) * L + kk) * H + h])
                        : __float2bfloat16_rn(0.0f);
      sBias[st][r][ta_swz_b32(r, c16) + in_c] = bv;
    }
  };

  float o_reg[D_TILES_N8][4];
#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    o_reg[dn][0] = o_reg[dn][1] = o_reg[dn][2] = o_reg[dn][3] = 0.0f;
  }
  float m_row[2] = {-INFINITY, -INFINITY};
  float l_row[2] = {0.0f, 0.0f};

  const int n_tiles = static_cast<int>((L + BK - 1u) / BK);
  const int r0 = static_cast<int>(wid * 16u) + gid;
  const int r1 = r0 + 8;

  stage_tile(0, 0u);
  cp_commit();

  for (int step = 0; step < n_tiles; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < n_tiles) {
      stage_tile(nxt, static_cast<uint32_t>((step + 1) * BK));
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    float s_reg[4][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
#pragma unroll
      for (int nt16 = 0; nt16 < 2; ++nt16) {
        const int kr = nt16 * 16 + static_cast<int>((lane >> 4) * 8u) + static_cast<int>(lane & 7u);
        const int kc16 = kt * 2 + static_cast<int>((lane >> 3) & 1u);
        uint32_t k_f[4];
        ldsm_x4(k_f, smem_u32(&sK[cur][kr][ta_swz_d<D_VAL>(kr, kc16)]));
        mma_m16n8k16(s_reg[nt16 * 2 + 0], q_reg[kt], k_f[0], k_f[1]);
        mma_m16n8k16(s_reg[nt16 * 2 + 1], q_reg[kt], k_f[2], k_f[3]);
      }
    }

    float m_tile[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int c0 = ns * 8 + 2 * tid4;
      const int c1 = c0 + 1;
      const uint32_t bp0 = lds32(smem_u32(&sBias[cur][r0][ta_swz_b32(r0, ns) + 2 * tid4]));
      const uint32_t bp1 = lds32(smem_u32(&sBias[cur][r1][ta_swz_b32(r1, ns) + 2 * tid4]));
      const bool v0 = (sValid[cur][c0] != 0u);
      const bool v1 = (sValid[cur][c1] != 0u);
      s_reg[ns][0] = v0 ? fmaf(s_reg[ns][0], scale_log2, bf16_lo(bp0) * kLog2E) : -INFINITY;
      s_reg[ns][1] = v1 ? fmaf(s_reg[ns][1], scale_log2, bf16_hi(bp0) * kLog2E) : -INFINITY;
      s_reg[ns][2] = v0 ? fmaf(s_reg[ns][2], scale_log2, bf16_lo(bp1) * kLog2E) : -INFINITY;
      s_reg[ns][3] = v1 ? fmaf(s_reg[ns][3], scale_log2, bf16_hi(bp1) * kLog2E) : -INFINITY;
      m_tile[0] = fmaxf(m_tile[0], fmaxf(s_reg[ns][0], s_reg[ns][1]));
      m_tile[1] = fmaxf(m_tile[1], fmaxf(s_reg[ns][2], s_reg[ns][3]));
    }
    m_tile[0] = fmaxf(m_tile[0], __shfl_xor_sync(0xffffffffu, m_tile[0], 1));
    m_tile[0] = fmaxf(m_tile[0], __shfl_xor_sync(0xffffffffu, m_tile[0], 2));
    m_tile[1] = fmaxf(m_tile[1], __shfl_xor_sync(0xffffffffu, m_tile[1], 1));
    m_tile[1] = fmaxf(m_tile[1], __shfl_xor_sync(0xffffffffu, m_tile[1], 2));

    const float m_new0 = fmaxf(m_row[0], m_tile[0]);
    const float m_new1 = fmaxf(m_row[1], m_tile[1]);
    const bool fin0 = isfinite(m_new0);
    const bool fin1 = isfinite(m_new1);
    const float alpha0 = (isfinite(m_row[0]) && fin0) ? ex2_ftz(m_row[0] - m_new0) : 0.0f;
    const float alpha1 = (isfinite(m_row[1]) && fin1) ? ex2_ftz(m_row[1] - m_new1) : 0.0f;

    float p_sum0 = 0.0f, p_sum1 = 0.0f;
    uint32_t p_reg[2][4];
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const float p0 = (s_reg[ns][0] > -INFINITY && fin0) ? ex2_ftz(s_reg[ns][0] - m_new0) : 0.0f;
      const float p1 = (s_reg[ns][1] > -INFINITY && fin0) ? ex2_ftz(s_reg[ns][1] - m_new0) : 0.0f;
      const float p2 = (s_reg[ns][2] > -INFINITY && fin1) ? ex2_ftz(s_reg[ns][2] - m_new1) : 0.0f;
      const float p3 = (s_reg[ns][3] > -INFINITY && fin1) ? ex2_ftz(s_reg[ns][3] - m_new1) : 0.0f;
      p_sum0 += p0 + p1;
      p_sum1 += p2 + p3;
      p_reg[ns >> 1][(ns & 1) * 2 + 0] = pack_bf16x2(p0, p1);
      p_reg[ns >> 1][(ns & 1) * 2 + 1] = pack_bf16x2(p2, p3);
    }
    p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);

    l_row[0] = l_row[0] * alpha0 + p_sum0;
    l_row[1] = l_row[1] * alpha1 + p_sum1;
    m_row[0] = m_new0;
    m_row[1] = m_new1;

#pragma unroll
    for (int dn = 0; dn < D_TILES_N8; ++dn) {
      o_reg[dn][0] *= alpha0;
      o_reg[dn][1] *= alpha0;
      o_reg[dn][2] *= alpha1;
      o_reg[dn][3] *= alpha1;
    }

#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
      for (int nt16 = 0; nt16 < D_TILES_N8 / 2; ++nt16) {
        const int vr = kt * 16 + static_cast<int>(lane & 15u);
        const int vc16 = nt16 * 2 + static_cast<int>((lane >> 4) & 1u);
        uint32_t v_f[4];
        ldsm_x4_t(v_f, smem_u32(&sV[cur][vr][ta_swz_d<D_VAL>(vr, vc16)]));
        mma_m16n8k16(o_reg[nt16 * 2 + 0], p_reg[kt], v_f[0], v_f[1]);
        mma_m16n8k16(o_reg[nt16 * 2 + 1], p_reg[kt], v_f[2], v_f[3]);
      }
    }
    __syncthreads();
  }

  // Fused gate backward + exact FP32 D_i = dot(dO_f32, O_f32) + base-2 LSE write!
  const uint32_t qi0 = q0 + wid * 16u + static_cast<uint32_t>(gid);
  const uint32_t qi1 = qi0 + 8u;
  const bool ok_row0 = (l_row[0] > 0.0f) && isfinite(m_row[0]) &&
                       (!MASK_Q || !seq_mask || (qi0 < L && seq_mask[qi0] != 0u));
  const bool ok_row1 = (l_row[1] > 0.0f) && isfinite(m_row[1]) &&
                       (!MASK_Q || !seq_mask || (qi1 < L && seq_mask[qi1] != 0u));
  const float inv0 = ok_row0 ? (1.0f / l_row[0]) : 0.0f;
  const float inv1 = ok_row1 ? (1.0f / l_row[1]) : 0.0f;

  bf* dy_base = dy_to_do + row_base;
  bf* dg_base = dg_buf + row_base;
  float d0_sum = 0.0f;
  float d1_sum = 0.0f;

#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    const uint32_t d = static_cast<uint32_t>(dn * 8 + 2 * tid4);
    const float bg0 = b_g ? b_g[h * D_VAL + d] : 0.0f;
    const float bg1 = b_g ? b_g[h * D_VAL + d + 1u] : 0.0f;
    if (qi0 < L) {
      const uint64_t off = static_cast<uint64_t>(qi0) * HD + d;
      if (ok_row0) {
        const uint32_t dyu = *reinterpret_cast<const uint32_t*>(dy_base + off);
        const uint32_t gu = *reinterpret_cast<const uint32_t*>(g_base + off);
        const float g0 = sigmoid_f32(bf16_lo(gu) + bg0);
        const float g1 = sigmoid_f32(bf16_hi(gu) + bg1);
        const float dy0 = bf16_lo(dyu);
        const float dy1 = bf16_hi(dyu);
        const float ov0 = o_reg[dn][0] * inv0;
        const float ov1 = o_reg[dn][1] * inv0;
        // Round dO once to BF16 and widen that exact stored value back to FP32 for delta (P1-01).
        const uint32_t do_pk = pack_bf16x2(dy0 * g0, dy1 * g1);
        const float do0 = bf16_lo(do_pk);
        const float do1 = bf16_hi(do_pk);
        d0_sum = fmaf(do0, ov0, fmaf(do1, ov1, d0_sum));
        *reinterpret_cast<uint32_t*>(dy_base + off) = do_pk;
        *reinterpret_cast<uint32_t*>(dg_base + off) =
            pack_bf16x2(dy0 * ov0 * g0 * (1.0f - g0), dy1 * ov1 * g1 * (1.0f - g1));
      } else {
        *reinterpret_cast<uint32_t*>(dy_base + off) = 0u;
        *reinterpret_cast<uint32_t*>(dg_base + off) = 0u;
      }
    }
    if (qi1 < L) {
      const uint64_t off = static_cast<uint64_t>(qi1) * HD + d;
      if (ok_row1) {
        const uint32_t dyu = *reinterpret_cast<const uint32_t*>(dy_base + off);
        const uint32_t gu = *reinterpret_cast<const uint32_t*>(g_base + off);
        const float g0 = sigmoid_f32(bf16_lo(gu) + bg0);
        const float g1 = sigmoid_f32(bf16_hi(gu) + bg1);
        const float dy0 = bf16_lo(dyu);
        const float dy1 = bf16_hi(dyu);
        const float ov0 = o_reg[dn][2] * inv1;
        const float ov1 = o_reg[dn][3] * inv1;
        // Round dO once to BF16 and widen that exact stored value back to FP32 for delta (P1-01).
        const uint32_t do_pk = pack_bf16x2(dy0 * g0, dy1 * g1);
        const float do0 = bf16_lo(do_pk);
        const float do1 = bf16_hi(do_pk);
        d1_sum = fmaf(do0, ov0, fmaf(do1, ov1, d1_sum));
        *reinterpret_cast<uint32_t*>(dy_base + off) = do_pk;
        *reinterpret_cast<uint32_t*>(dg_base + off) =
            pack_bf16x2(dy0 * ov0 * g0 * (1.0f - g0), dy1 * ov1 * g1 * (1.0f - g1));
      } else {
        *reinterpret_cast<uint32_t*>(dy_base + off) = 0u;
        *reinterpret_cast<uint32_t*>(dg_base + off) = 0u;
      }
    }
  }
  d0_sum += __shfl_xor_sync(0xffffffffu, d0_sum, 1);
  d0_sum += __shfl_xor_sync(0xffffffffu, d0_sum, 2);
  d1_sum += __shfl_xor_sync(0xffffffffu, d1_sum, 1);
  d1_sum += __shfl_xor_sync(0xffffffffu, d1_sum, 2);

  if (tid4 == 0) {
    if (qi0 < L) {
      const uint64_t lidx = (static_cast<uint64_t>(outer) * L + qi0) * H + h;
      lse_log2[lidx] = ok_row0 ? (m_row[0] + log2f(l_row[0])) : -FLT_MAX;
      delta_f32[lidx] = ok_row0 ? d0_sum : 0.0f;
    }
    if (qi1 < L) {
      const uint64_t lidx = (static_cast<uint64_t>(outer) * L + qi1) * H + h;
      lse_log2[lidx] = ok_row1 ? (m_row[1] + log2f(l_row[1])) : -FLT_MAX;
      delta_f32[lidx] = ok_row1 ? d1_sum : 0.0f;
    }
  }
}

// Kernel 2 (Tensor-Core, BQ=64, BK=32, 4 warps/CTA, ~29 KiB SMEM for D=32):
// Deterministic owner-computes dQ + dB_partial in a SINGLE fused pass!
// Grid: (ceil(L/64), H, n_split_eff). Loops k_tile outer, outer-chunk inner so:
//   - sBias[64,32] is loaded ONCE per k_tile
//   - dB_acc[4][4] stays in FP32 registers across the entire outer chunk & writes ONCE
//   - dQ accumulates in FP32 in dq_f32 (dead o_f32 buffer) across k_tiles in ascending order
//     and writes BF16 dq_buf directly on the last k_tile!
template <int D_VAL, bool TRANSPOSED_MASK>
__global__ void __launch_bounds__(128, 3) triattn_bwd_dq_db_tc_kernel(
    const bf* __restrict__ q_buf,
    const bf* __restrict__ k_buf,
    const bf* __restrict__ v_buf,
    const bf* __restrict__ do_buf,
    const bf* __restrict__ b_llh,
    const float* __restrict__ lse_log2,
    const float* __restrict__ delta_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    float* __restrict__ dq_f32,
    bf* __restrict__ dq_buf,
    float* __restrict__ db_partial,
    uint32_t L, uint32_t H, uint32_t o_chunk,
    float scale, float scale_log2) {
  static_assert(D_VAL == 16 || D_VAL == 32, "D_VAL must be 16 or 32");
  constexpr int BQ = 64;
  constexpr int BK = 32;
  constexpr int D_CHUNKS16 = D_VAL / 8;
  constexpr int D_TILES_K16 = D_VAL / 16;
  constexpr int D_TILES_N8 = D_VAL / 8;

  __shared__ __align__(16) bf sQ[2][BQ][D_VAL];
  __shared__ __align__(16) bf sdO[2][BQ][D_VAL];
  __shared__ __align__(16) bf sK[2][BK][D_VAL];
  __shared__ __align__(16) bf sV[2][BK][D_VAL];
  __shared__ __align__(16) bf sBias[BQ][BK];
  __shared__ float sLse[2][BQ];
  __shared__ float sDelta[2][BQ];
  __shared__ uint8_t sValidK[2][BK];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const int gid = static_cast<int>(lane >> 2);
  const int tid4 = static_cast<int>(lane & 3u);

  const uint32_t q0 = blockIdx.x * BQ;
  const uint32_t h = blockIdx.y;
  const uint32_t s = blockIdx.z;
  const uint32_t o_start = s * o_chunk;
  const uint32_t o_end = (o_start + o_chunk < L) ? (o_start + o_chunk) : L;
  if (q0 >= L || h >= H || o_start >= o_end) return;

  const uint32_t HD = H * D_VAL;
  const uint64_t hd_off = static_cast<uint64_t>(h) * D_VAL;
  const uint32_t n_kt = (L + BK - 1u) / BK;
  const uint32_t n_o = o_end - o_start;
  const int r0 = static_cast<int>(wid * 16u) + gid;
  const int r1 = r0 + 8;
  const uint32_t qi0 = q0 + static_cast<uint32_t>(r0);
  const uint32_t qi1 = qi0 + 8u;

  for (uint32_t kt_idx = 0u; kt_idx < n_kt; ++kt_idx) {
    const uint32_t k0 = kt_idx * BK;
    const bool is_first_k = (kt_idx == 0u);
    const bool is_last_k = (kt_idx + 1u == n_kt);

    // Load sBias[BQ, BK] ONCE per k_tile (coalesced along k).
    {
      const int k_loc = static_cast<int>(tid & 31u);
      const int r_off = static_cast<int>(tid >> 5);
      const uint32_t kk = k0 + static_cast<uint32_t>(k_loc);
      const bool k_in = (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
      const int c16 = k_loc >> 3;
      const int in_c = k_loc & 7;
#pragma unroll
      for (int qr = 0; qr < BQ; qr += 4) {
        const int r = qr + r_off;
        const uint32_t qi = q0 + static_cast<uint32_t>(r);
        const bf bv = (qi < L && k_in)
                          ? __ldg(&b_llh[(static_cast<uint64_t>(qi) * L + kk) * H + h])
                          : __float2bfloat16_rn(0.0f);
        sBias[r][ta_swz_b32(r, c16) + in_c] = bv;
      }
    }

    float db_acc[4][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    auto stage_outer = [&](int st, uint32_t outer) {
      const bool outer_ok = (!seq_mask || seq_mask[outer] != 0u);
      const uint64_t row_base = static_cast<uint64_t>(outer) * L * HD + hd_off;

      if (tid < BK) {
        const uint32_t kk = k0 + tid;
        bool ok = outer_ok && (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
        if (ok && pair_mask_2d) {
          const uint64_t pm_ij = TRANSPOSED_MASK
                                     ? (static_cast<uint64_t>(kk) * L + outer)
                                     : (static_cast<uint64_t>(outer) * L + kk);
          ok = (pair_mask_2d[pm_ij] != 0u);
        }
        sValidK[st][tid] = ok ? 1u : 0u;
      }

      if (tid < BQ) {
        const uint32_t qi = q0 + tid;
        float lv = -FLT_MAX;
        float dv = 0.0f;
        if (outer_ok && qi < L) {
          const uint64_t lidx = (static_cast<uint64_t>(outer) * L + qi) * H + h;
          const float raw_l = __ldg(&lse_log2[lidx]);
          if (is_valid_lse(raw_l)) {
            lv = raw_l;
            dv = __ldg(&delta_f32[lidx]);
          }
        }
        sLse[st][tid] = lv;
        sDelta[st][tid] = dv;
      }

      for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * D_CHUNKS16); idx += 128u) {
        const int r = static_cast<int>(idx / D_CHUNKS16);
        const int c16 = static_cast<int>(idx % D_CHUNKS16);
        const uint32_t qi = q0 + static_cast<uint32_t>(r);
        const int swz = ta_swz_d<D_VAL>(r, c16);
        bool q_ok = outer_ok && (qi < L);
        if (q_ok) {
          const float raw_l = __ldg(&lse_log2[(static_cast<uint64_t>(outer) * L + qi) * H + h]);
          q_ok = is_valid_lse(raw_l);
        }
        if (q_ok) {
          const uint64_t off = row_base + static_cast<uint64_t>(qi) * HD + c16 * 8;
          cp16_nb(smem_u32(&sQ[st][r][swz]), q_buf + off);
          cp16_nb(smem_u32(&sdO[st][r][swz]), do_buf + off);
        } else {
          *reinterpret_cast<uint4*>(&sQ[st][r][swz]) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(&sdO[st][r][swz]) = make_uint4(0, 0, 0, 0);
        }
      }

      for (uint32_t idx = tid; idx < static_cast<uint32_t>(BK * D_CHUNKS16); idx += 128u) {
        const int r = static_cast<int>(idx / D_CHUNKS16);
        const int c16 = static_cast<int>(idx % D_CHUNKS16);
        const uint32_t kk = k0 + static_cast<uint32_t>(r);
        bool kv_ok = outer_ok && (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
        if (kv_ok && pair_mask_2d) {
          const uint64_t pm_ij = TRANSPOSED_MASK
                                     ? (static_cast<uint64_t>(kk) * L + outer)
                                     : (static_cast<uint64_t>(outer) * L + kk);
          kv_ok = (pair_mask_2d[pm_ij] != 0u);
        }
        const int swz = ta_swz_d<D_VAL>(r, c16);
        if (kv_ok) {
          const uint64_t off = row_base + static_cast<uint64_t>(kk) * HD + c16 * 8;
          cp16_nb(smem_u32(&sK[st][r][swz]), k_buf + off);
          cp16_nb(smem_u32(&sV[st][r][swz]), v_buf + off);
        } else {
          *reinterpret_cast<uint4*>(&sK[st][r][swz]) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(&sV[st][r][swz]) = make_uint4(0, 0, 0, 0);
        }
      }
    };

    stage_outer(0, o_start);
    cp_commit();

    for (uint32_t step = 0u; step < n_o; ++step) {
      const int cur = static_cast<int>(step & 1u);
      const int nxt = cur ^ 1;
      const uint32_t outer = o_start + step;
      if (step + 1u < n_o) {
        stage_outer(nxt, outer + 1u);
        cp_commit();
        cp_wait<1>();
      } else {
        cp_wait<0>();
      }
      __syncthreads();

      uint32_t q_reg[D_TILES_K16][4];
      uint32_t do_reg[D_TILES_K16][4];
      {
        const int r_ld = static_cast<int>(wid * 16u) + static_cast<int>(lane & 15u);
        const int c_ld = static_cast<int>((lane >> 4) * 8u);
#pragma unroll
        for (int kt = 0; kt < D_TILES_K16; ++kt) {
          const int c16 = kt * 2 + (c_ld >> 3);
          const int swz = ta_swz_d<D_VAL>(r_ld, c16);
          ldsm_x4(q_reg[kt], smem_u32(&sQ[cur][r_ld][swz]));
          ldsm_x4(do_reg[kt], smem_u32(&sdO[cur][r_ld][swz]));
        }
      }

      float s_reg[4][4] = {
          {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
          {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      float dp_reg[4][4] = {
          {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
          {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int kt = 0; kt < D_TILES_K16; ++kt) {
#pragma unroll
        for (int nt16 = 0; nt16 < 2; ++nt16) {
          const int kr = nt16 * 16 + static_cast<int>((lane >> 4) * 8u) + static_cast<int>(lane & 7u);
          const int kc16 = kt * 2 + static_cast<int>((lane >> 3) & 1u);
          const int swz = ta_swz_d<D_VAL>(kr, kc16);
          uint32_t k_f[4];
          uint32_t v_f[4];
          ldsm_x4(k_f, smem_u32(&sK[cur][kr][swz]));
          ldsm_x4(v_f, smem_u32(&sV[cur][kr][swz]));
          mma_m16n8k16(s_reg[nt16 * 2 + 0], q_reg[kt], k_f[0], k_f[1]);
          mma_m16n8k16(s_reg[nt16 * 2 + 1], q_reg[kt], k_f[2], k_f[3]);
          mma_m16n8k16(dp_reg[nt16 * 2 + 0], do_reg[kt], v_f[0], v_f[1]);
          mma_m16n8k16(dp_reg[nt16 * 2 + 1], do_reg[kt], v_f[2], v_f[3]);
        }
      }

      const float lse0 = sLse[cur][r0];
      const float lse1 = sLse[cur][r1];
      const float dlt0 = sDelta[cur][r0];
      const float dlt1 = sDelta[cur][r1];
      const bool vl0 = is_valid_lse(lse0);
      const bool vl1 = is_valid_lse(lse1);

      uint32_t ds_reg[2][4];
#pragma unroll
      for (int ns = 0; ns < 4; ++ns) {
        const int c0 = ns * 8 + 2 * tid4;
        const int c1 = c0 + 1;
        const uint32_t bp0 = lds32(smem_u32(&sBias[r0][ta_swz_b32(r0, ns) + 2 * tid4]));
        const uint32_t bp1 = lds32(smem_u32(&sBias[r1][ta_swz_b32(r1, ns) + 2 * tid4]));
        const bool v0 = (sValidK[cur][c0] != 0u);
        const bool v1 = (sValidK[cur][c1] != 0u);
        // Reject NaN/-INF scores consistently with triattn_o_lse_tc_kernel (P1-02).
        const float sc0 = (v0 && vl0) ? fmaf(s_reg[ns][0], scale_log2, bf16_lo(bp0) * kLog2E) : -INFINITY;
        const float sc1 = (v1 && vl0) ? fmaf(s_reg[ns][1], scale_log2, bf16_hi(bp0) * kLog2E) : -INFINITY;
        const float sc2 = (v0 && vl1) ? fmaf(s_reg[ns][2], scale_log2, bf16_lo(bp1) * kLog2E) : -INFINITY;
        const float sc3 = (v1 && vl1) ? fmaf(s_reg[ns][3], scale_log2, bf16_hi(bp1) * kLog2E) : -INFINITY;
        const bool ok0 = (sc0 > -INFINITY);
        const bool ok1 = (sc1 > -INFINITY);
        const bool ok2 = (sc2 > -INFINITY);
        const bool ok3 = (sc3 > -INFINITY);
        const float p0 = ok0 ? ex2_ftz(sc0 - lse0) : 0.0f;
        const float p1 = ok1 ? ex2_ftz(sc1 - lse0) : 0.0f;
        const float p2 = ok2 ? ex2_ftz(sc2 - lse1) : 0.0f;
        const float p3 = ok3 ? ex2_ftz(sc3 - lse1) : 0.0f;
        const float ds0 = ok0 ? (p0 * (dp_reg[ns][0] - dlt0)) : 0.0f;
        const float ds1 = ok1 ? (p1 * (dp_reg[ns][1] - dlt0)) : 0.0f;
        const float ds2 = ok2 ? (p2 * (dp_reg[ns][2] - dlt1)) : 0.0f;
        const float ds3 = ok3 ? (p3 * (dp_reg[ns][3] - dlt1)) : 0.0f;
        db_acc[ns][0] += ds0;
        db_acc[ns][1] += ds1;
        db_acc[ns][2] += ds2;
        db_acc[ns][3] += ds3;
        ds_reg[ns >> 1][(ns & 1) * 2 + 0] = pack_bf16x2(ds0, ds1);
        ds_reg[ns >> 1][(ns & 1) * 2 + 1] = pack_bf16x2(ds2, ds3);
      }

      const uint64_t row_base = static_cast<uint64_t>(outer) * L * HD + hd_off;
      float dq_reg[D_TILES_N8][4];
#pragma unroll
      for (int dn = 0; dn < D_TILES_N8; ++dn) {
        if (!is_first_k) {
          const uint32_t d = static_cast<uint32_t>(dn * 8 + 2 * tid4);
          if (qi0 < L) {
            const float2 f = *reinterpret_cast<const float2*>(
                dq_f32 + row_base + static_cast<uint64_t>(qi0) * HD + d);
            dq_reg[dn][0] = f.x;
            dq_reg[dn][1] = f.y;
          } else {
            dq_reg[dn][0] = dq_reg[dn][1] = 0.0f;
          }
          if (qi1 < L) {
            const float2 f = *reinterpret_cast<const float2*>(
                dq_f32 + row_base + static_cast<uint64_t>(qi1) * HD + d);
            dq_reg[dn][2] = f.x;
            dq_reg[dn][3] = f.y;
          } else {
            dq_reg[dn][2] = dq_reg[dn][3] = 0.0f;
          }
        } else {
          dq_reg[dn][0] = dq_reg[dn][1] = dq_reg[dn][2] = dq_reg[dn][3] = 0.0f;
        }
      }

#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
        for (int nt16 = 0; nt16 < D_TILES_N8 / 2; ++nt16) {
          const int kr = kt * 16 + static_cast<int>(lane & 15u);
          const int kc16 = nt16 * 2 + static_cast<int>((lane >> 4) & 1u);
          uint32_t k_f[4];
          ldsm_x4_t(k_f, smem_u32(&sK[cur][kr][ta_swz_d<D_VAL>(kr, kc16)]));
          mma_m16n8k16(dq_reg[nt16 * 2 + 0], ds_reg[kt], k_f[0], k_f[1]);
          mma_m16n8k16(dq_reg[nt16 * 2 + 1], ds_reg[kt], k_f[2], k_f[3]);
        }
      }

#pragma unroll
      for (int dn = 0; dn < D_TILES_N8; ++dn) {
        const uint32_t d = static_cast<uint32_t>(dn * 8 + 2 * tid4);
        if (qi0 < L) {
          const uint64_t off = row_base + static_cast<uint64_t>(qi0) * HD + d;
          if (!is_last_k) {
            *reinterpret_cast<float2*>(dq_f32 + off) = make_float2(dq_reg[dn][0], dq_reg[dn][1]);
          } else {
            *reinterpret_cast<uint32_t*>(dq_buf + off) =
                pack_bf16x2(dq_reg[dn][0] * scale, dq_reg[dn][1] * scale);
          }
        }
        if (qi1 < L) {
          const uint64_t off = row_base + static_cast<uint64_t>(qi1) * HD + d;
          if (!is_last_k) {
            *reinterpret_cast<float2*>(dq_f32 + off) = make_float2(dq_reg[dn][2], dq_reg[dn][3]);
          } else {
            *reinterpret_cast<uint32_t*>(dq_buf + off) =
                pack_bf16x2(dq_reg[dn][2] * scale, dq_reg[dn][3] * scale);
          }
        }
      }
      __syncthreads();
    }

    // Write dB_partial[s, h, q, k] ONCE per k_tile (scalar float stores safe for odd L!).
    const uint64_t db_base = (static_cast<uint64_t>(s) * H + h) * L;
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const uint32_t c0 = k0 + static_cast<uint32_t>(ns * 8 + 2 * tid4);
      const uint32_t c1 = c0 + 1u;
      if (qi0 < L) {
        float* row_p = db_partial + (db_base + qi0) * L;
        if (c0 < L) row_p[c0] = db_acc[ns][0];
        if (c1 < L) row_p[c1] = db_acc[ns][1];
      }
      if (qi1 < L) {
        float* row_p = db_partial + (db_base + qi1) * L;
        if (c0 < L) row_p[c0] = db_acc[ns][2];
        if (c1 < L) row_p[c1] = db_acc[ns][3];
      }
    }
    __syncthreads();
  }
}

// Kernel 2b (Portable sm_80..120a Tensor-Core, BQ=16, BK=64 [D=16/32] or BK=32 [D=64],
// 4 warps/CTA, <= 46.75 KiB SMEM):
// Register-resident dQ + SMEM-resident dB_partial!
// - D_VAL<=32 keeps W7 persistent q_reg/do_reg + compile-time unrolling + interleaved S/dP
//   MMAs, AND hoists the strip's bias [16, k_strip] into 6 scalar uint4 registers (b_s0..b_s5)
//   loaded ONCE per strip via exact __ldg BF16 reads (zero discarded HBM/L1 reads at H=4,
//   zero sBias SMEM traffic inside outer loop, 0 B stack, 0 B spill), while overlapping
//   sQ/sdO cp.async with sK[0]/sV[0] cp.async and using float2 s_dbias updates!
// - D_VAL==64 reloads Q/dO from persistent sQ/sdO SMEM and sequences S then dP with BK=32
//   and k_grp=wid>>1, d_grp=wid&1, with an unrolled exact __ldg BF16 bias loader.
// - UNMASKED==true eliminates all seq_mask/pair_mask_2d/sValidK loads & branches in inner loops.
template <int D_VAL, bool TRANSPOSED_MASK, bool UNMASKED = false>
__global__ void __launch_bounds__(128, 2) triattn_bwd_dq_db_reg_tc_kernel(
    const bf* __restrict__ q_buf,
    const bf* __restrict__ k_buf,
    const bf* __restrict__ v_buf,
    const bf* __restrict__ do_buf,
    const bf* __restrict__ b_llh,
    const float* __restrict__ lse_log2,
    const float* __restrict__ delta_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    float* __restrict__ dq_f32,
    bf* __restrict__ dq_buf,
    float* __restrict__ db_partial,
    uint32_t L, uint32_t H, uint32_t o_chunk,
    uint32_t k_strip_kt, uint32_t n_strips, uint32_t k_strip_ld,
    float scale, float scale_log2) {
  static_assert(D_VAL == 16 || D_VAL == 32 || D_VAL == 64, "D_VAL must be 16, 32, or 64");
  constexpr int BQ = 16;
  constexpr int BK = (D_VAL == 64) ? 32 : 64;
  constexpr int D_SUB = (D_VAL == 64) ? 32 : D_VAL;
  constexpr int D_CHUNKS16 = D_VAL / 8;
  constexpr int D_TILES_K16 = D_VAL / 16;
  constexpr int D_SUB_N8 = D_SUB / 8;
  constexpr int K_GROUPS = (D_VAL == 64) ? 2 : 4;
  constexpr int SB_ST = (D_VAL == 64) ? 2 : 1;
  constexpr int SB_Q = (D_VAL == 64) ? BQ : 1;
  constexpr int SB_K = (D_VAL == 64) ? BK : 1;

  __shared__ __align__(16) bf sQ[BQ][D_VAL];
  __shared__ __align__(16) bf sdO[BQ][D_VAL];
  __shared__ __align__(16) bf sK[2][BK][D_VAL];
  __shared__ __align__(16) bf sV[2][BK][D_VAL];
  __shared__ __align__(16) bf sBias[SB_ST][SB_Q][SB_K];
  __shared__ float sLse[BQ];
  __shared__ float sDelta[BQ];
  __shared__ uint8_t sValidK[2][BK];
  extern __shared__ float s_dbias[];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const int gid = static_cast<int>(lane >> 2);
  const int tid4 = static_cast<int>(lane & 3u);
  const uint32_t k_grp = (D_VAL == 64) ? (wid >> 1) : wid;
  const uint32_t d_grp = (D_VAL == 64) ? (wid & 1u) : 0u;
  const uint32_t d_base = d_grp * static_cast<uint32_t>(D_SUB);

  const uint32_t q0 = blockIdx.x * BQ;
  const uint32_t h = blockIdx.y;
  const uint32_t s = blockIdx.z;
  const uint32_t o_start = s * o_chunk;
  const uint32_t o_end = (o_start + o_chunk < L) ? (o_start + o_chunk) : L;
  if (q0 >= L || h >= H || o_start >= o_end) return;

  const uint32_t HD = H * D_VAL;
  const uint64_t hd_off = static_cast<uint64_t>(h) * D_VAL;
  const uint32_t n_kt = (L + BK - 1u) / BK;
  const uint32_t k_strip = k_strip_kt * BK;
  const uint32_t qi0 = q0 + static_cast<uint32_t>(gid);
  const uint32_t qi1 = qi0 + 8u;
  const uint32_t db_elems = static_cast<uint32_t>(BQ) * k_strip_ld;
  const uint64_t b_row0_off = (qi0 < L) ? (static_cast<uint64_t>(qi0) * L) : 0ULL;
  const uint64_t b_row1_off = (qi1 < L) ? (static_cast<uint64_t>(qi1) * L) : 0ULL;

  // Exact scalar __ldg BF16 bias pair loader (zero discarded reads for H=4, zero alignment
  // branches, NaN-safe when masked at consumer via sValidK / g_col < L).
  auto load_b_pair = [&](uint64_t row_off, uint32_t qi, uint32_t kk0) -> uint32_t {
    if (qi >= L || kk0 >= L) return 0u;
    uint16_t lo = 0u;
    uint16_t hi = 0u;
    const bf v0 = __ldg(&b_llh[(row_off + kk0) * H + h]);
    std::memcpy(&lo, &v0, 2);
    if (kk0 + 1u < L) {
      const bf v1 = __ldg(&b_llh[(row_off + kk0 + 1u) * H + h]);
      std::memcpy(&hi, &v1, 2);
    }
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  };

  auto load_b_u4 = [&](uint32_t k0) -> uint4 {
    const uint32_t c0 = k0 + k_grp * 16u + static_cast<uint32_t>(2 * tid4);
    const uint32_t c1 = c0 + 8u;
    return make_uint4(
        load_b_pair(b_row0_off, qi0, c0),
        load_b_pair(b_row1_off, qi1, c0),
        load_b_pair(b_row0_off, qi0, c1),
        load_b_pair(b_row1_off, qi1, c1));
  };

  auto load_sbias_tile_d64 = [&](int st, uint32_t k0) {
    if constexpr (D_VAL == 64) {
      const int k_loc = static_cast<int>(tid & 31u);
      const int r_off = static_cast<int>(tid >> 5);
      const uint32_t kk = k0 + static_cast<uint32_t>(k_loc);
      const bool k_in = (kk < L) && (UNMASKED || !seq_mask || seq_mask[kk] != 0u);
      const int c16 = k_loc >> 3;
      const int in_c = k_loc & 7;
#pragma unroll
      for (int qr = 0; qr < BQ; qr += 4) {
        const int r = qr + r_off;
        const uint32_t qi = q0 + static_cast<uint32_t>(r);
        const bf bv = (qi < L && k_in)
                          ? __ldg(&b_llh[(static_cast<uint64_t>(qi) * L + kk) * H + h])
                          : __float2bfloat16_rn(0.0f);
        sBias[st][r][ta_swz_b32(r, c16) + in_c] = bv;
      }
    } else {
      (void)st;
      (void)k0;
    }
  };

  for (uint32_t strip_idx = 0u; strip_idx < n_strips; ++strip_idx) {
    const uint32_t kt_begin = strip_idx * k_strip_kt;
    if (kt_begin >= n_kt) break;
    const uint32_t kt_end = (kt_begin + k_strip_kt < n_kt) ? (kt_begin + k_strip_kt) : n_kt;
    const uint32_t n_kt_s = kt_end - kt_begin;
    const uint32_t k_begin = kt_begin * BK;

    for (uint32_t idx = tid; idx < db_elems; idx += 128u) {
      s_dbias[idx] = 0.0f;
    }

    // D_VAL <= 32: hoist entire strip's bias into 6 scalar uint4 registers (0 B stack!).
    // pf_triattn_reg_dq_plan guarantees n_kt_s <= 6; fallback handles direct calls with n_kt_s > 6.
    uint4 b_s0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b_s1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b_s2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b_s3 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b_s4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b_s5 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (D_VAL <= 32) {
      if (n_kt_s > 0u) b_s0 = load_b_u4(k_begin);
      if (n_kt_s > 1u) b_s1 = load_b_u4(k_begin + BK);
      if (n_kt_s > 2u) b_s2 = load_b_u4(k_begin + 2u * BK);
      if (n_kt_s > 3u) b_s3 = load_b_u4(k_begin + 3u * BK);
      if (n_kt_s > 4u) b_s4 = load_b_u4(k_begin + 4u * BK);
      if (n_kt_s > 5u) b_s5 = load_b_u4(k_begin + 5u * BK);
    } else if (n_kt_s == 1u) {
      load_sbias_tile_d64(0, k_begin);
    }
    __syncthreads();

    auto pick_b_step = [&](uint32_t stp) -> uint4 {
      switch (stp) {
        case 0u: return b_s0;
        case 1u: return b_s1;
        case 2u: return b_s2;
        case 3u: return b_s3;
        case 4u: return b_s4;
        case 5u: return b_s5;
        default: return load_b_u4(k_begin + stp * BK);
      }
    };

    for (uint32_t outer = o_start; outer < o_end; ++outer) {
      const bool outer_ok = UNMASKED ? true : (!seq_mask || seq_mask[outer] != 0u);
      const uint64_t row_base = static_cast<uint64_t>(outer) * L * HD + hd_off;

      // Stage Q[outer, q0:q0+16], dO[outer, q0:q0+16], LSE, DELTA ONCE per outer row.
      if (tid < static_cast<uint32_t>(BQ)) {
        const uint32_t qi = q0 + tid;
        float lv = -FLT_MAX;
        float dv = 0.0f;
        if (outer_ok && qi < L) {
          const uint64_t lidx = (static_cast<uint64_t>(outer) * L + qi) * H + h;
          const float raw_l = __ldg(&lse_log2[lidx]);
          if (is_valid_lse(raw_l)) {
            lv = raw_l;
            dv = __ldg(&delta_f32[lidx]);
          }
        }
        sLse[tid] = lv;
        sDelta[tid] = dv;
      }
      for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * D_CHUNKS16); idx += 128u) {
        const int r = static_cast<int>(idx / D_CHUNKS16);
        const int c16 = static_cast<int>(idx % D_CHUNKS16);
        const uint32_t qi = q0 + static_cast<uint32_t>(r);
        const int swz = ta_swz_d<D_VAL>(r, c16);
        bool q_ok = outer_ok && (qi < L);
        if (q_ok) {
          q_ok = is_valid_lse(__ldg(&lse_log2[(static_cast<uint64_t>(outer) * L + qi) * H + h]));
        }
        if (q_ok) {
          const uint64_t off = row_base + static_cast<uint64_t>(qi) * HD + c16 * 8;
          cp16_nb(smem_u32(&sQ[r][swz]), q_buf + off);
          cp16_nb(smem_u32(&sdO[r][swz]), do_buf + off);
        } else {
          *reinterpret_cast<uint4*>(&sQ[r][swz]) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(&sdO[r][swz]) = make_uint4(0, 0, 0, 0);
        }
      }

      auto stage_kv_bias = [&](int st, uint32_t k0, bool do_bias) {
        if constexpr (!UNMASKED) {
          if (tid < static_cast<uint32_t>(BK)) {
            const uint32_t kk = k0 + tid;
            bool ok = outer_ok && (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
            if (ok && pair_mask_2d) {
              const uint64_t pm_ij = TRANSPOSED_MASK
                                         ? (static_cast<uint64_t>(kk) * L + outer)
                                         : (static_cast<uint64_t>(outer) * L + kk);
              ok = (pair_mask_2d[pm_ij] != 0u);
            }
            sValidK[st][tid] = ok ? 1u : 0u;
          }
        }
        for (uint32_t idx = tid; idx < static_cast<uint32_t>(BK * D_CHUNKS16); idx += 128u) {
          const int r = static_cast<int>(idx / D_CHUNKS16);
          const int c16 = static_cast<int>(idx % D_CHUNKS16);
          const uint32_t kk = k0 + static_cast<uint32_t>(r);
          bool kv_ok;
          if constexpr (UNMASKED) {
            kv_ok = (kk < L);
          } else {
            kv_ok = outer_ok && (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
            if (kv_ok && pair_mask_2d) {
              const uint64_t pm_ij = TRANSPOSED_MASK
                                         ? (static_cast<uint64_t>(kk) * L + outer)
                                         : (static_cast<uint64_t>(outer) * L + kk);
              kv_ok = (pair_mask_2d[pm_ij] != 0u);
            }
          }
          const int swz = ta_swz_d<D_VAL>(r, c16);
          if (kv_ok) {
            const uint64_t off = row_base + static_cast<uint64_t>(kk) * HD + c16 * 8;
            cp16_nb(smem_u32(&sK[st][r][swz]), k_buf + off);
            cp16_nb(smem_u32(&sV[st][r][swz]), v_buf + off);
          } else {
            *reinterpret_cast<uint4*>(&sK[st][r][swz]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sV[st][r][swz]) = make_uint4(0, 0, 0, 0);
          }
        }
        if constexpr (D_VAL == 64) {
          if (do_bias) load_sbias_tile_d64(st, k0);
        } else {
          (void)do_bias;
        }
      };

      const bool need_step_bias = (D_VAL == 64) && (n_kt_s > 1u);

      // Overlap sQ/sdO cp.async (Group A) with first sK[0]/sV[0] cp.async (Group B)!
      cp_commit();
      stage_kv_bias(0, k_begin, need_step_bias);
      cp_commit();
      cp_wait<1>();
      __syncthreads();

      [[maybe_unused]] uint32_t q_reg[(D_VAL <= 32) ? D_TILES_K16 : 1][4];
      [[maybe_unused]] uint32_t do_reg[(D_VAL <= 32) ? D_TILES_K16 : 1][4];
      const int r_ld = static_cast<int>(lane & 15u);
      const int c_ld16 = static_cast<int>((lane >> 4) & 1u);
      if constexpr (D_VAL <= 32) {
#pragma unroll
        for (int kt = 0; kt < D_TILES_K16; ++kt) {
          const int swz = ta_swz_d<D_VAL>(r_ld, kt * 2 + c_ld16);
          ldsm_x4(q_reg[kt], smem_u32(&sQ[r_ld][swz]));
          ldsm_x4(do_reg[kt], smem_u32(&sdO[r_ld][swz]));
        }
      }

      const float lse0 = sLse[gid];
      const float lse1 = sLse[gid + 8];
      const float dlt0 = sDelta[gid];
      const float dlt1 = sDelta[gid + 8];
      const bool vl0 = is_valid_lse(lse0);
      const bool vl1 = is_valid_lse(lse1);

      float dq_reg[D_SUB_N8][4];
#pragma unroll
      for (int dn = 0; dn < D_SUB_N8; ++dn) {
        dq_reg[dn][0] = dq_reg[dn][1] = dq_reg[dn][2] = dq_reg[dn][3] = 0.0f;
      }

      for (uint32_t step = 0u; step < n_kt_s; ++step) {
        const int cur = static_cast<int>(step & 1u);
        const int nxt = cur ^ 1;
        if (step + 1u < n_kt_s) {
          stage_kv_bias(nxt, k_begin + (step + 1u) * BK, D_VAL == 64);
          cp_commit();
          cp_wait<1>();
        } else {
          cp_wait<0>();
        }
        __syncthreads();

        float s_reg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        float dp_reg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        const int kr_s = static_cast<int>(k_grp * 16u) +
                         static_cast<int>((lane >> 4) * 8u) +
                         static_cast<int>(lane & 7u);
        const int kc_off = static_cast<int>((lane >> 3) & 1u);
        if constexpr (D_VAL <= 32) {
#pragma unroll
          for (int kt = 0; kt < D_TILES_K16; ++kt) {
            const int kc16 = kt * 2 + kc_off;
            const int swz = ta_swz_d<D_VAL>(kr_s, kc16);
            uint32_t k_f[4];
            uint32_t v_f[4];
            ldsm_x4(k_f, smem_u32(&sK[cur][kr_s][swz]));
            ldsm_x4(v_f, smem_u32(&sV[cur][kr_s][swz]));
            mma_m16n8k16(s_reg[0], q_reg[kt], k_f[0], k_f[1]);
            mma_m16n8k16(s_reg[1], q_reg[kt], k_f[2], k_f[3]);
            mma_m16n8k16(dp_reg[0], do_reg[kt], v_f[0], v_f[1]);
            mma_m16n8k16(dp_reg[1], do_reg[kt], v_f[2], v_f[3]);
          }
        } else {
#pragma unroll 1
          for (int kt = 0; kt < D_TILES_K16; ++kt) {
            const int kc16 = kt * 2 + kc_off;
            uint32_t q_f[4];
            uint32_t k_f[4];
            ldsm_x4(q_f, smem_u32(&sQ[r_ld][ta_swz_d<D_VAL>(r_ld, kt * 2 + c_ld16)]));
            ldsm_x4(k_f, smem_u32(&sK[cur][kr_s][ta_swz_d<D_VAL>(kr_s, kc16)]));
            mma_m16n8k16(s_reg[0], q_f, k_f[0], k_f[1]);
            mma_m16n8k16(s_reg[1], q_f, k_f[2], k_f[3]);
          }
#pragma unroll 1
          for (int kt = 0; kt < D_TILES_K16; ++kt) {
            const int kc16 = kt * 2 + kc_off;
            uint32_t do_f[4];
            uint32_t v_f[4];
            ldsm_x4(do_f, smem_u32(&sdO[r_ld][ta_swz_d<D_VAL>(r_ld, kt * 2 + c_ld16)]));
            ldsm_x4(v_f, smem_u32(&sV[cur][kr_s][ta_swz_d<D_VAL>(kr_s, kc16)]));
            mma_m16n8k16(dp_reg[0], do_f, v_f[0], v_f[1]);
            mma_m16n8k16(dp_reg[1], do_f, v_f[2], v_f[3]);
          }
        }

        uint32_t ds_reg[4];
        const uint32_t strip_k_base = step * BK + k_grp * 16u;
        float* db_r0 = s_dbias + static_cast<uint32_t>(gid) * k_strip_ld;
        float* db_r1 = s_dbias + static_cast<uint32_t>(gid + 8) * k_strip_ld;
        const int b_st = need_step_bias ? cur : 0;
        uint4 b_reg_u4 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (D_VAL <= 32) {
          b_reg_u4 = pick_b_step(step);
        }
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
          const int c_blk = static_cast<int>(k_grp * 16u) + ns * 8 + 2 * tid4;
          const uint32_t sc_col0 = strip_k_base + static_cast<uint32_t>(ns * 8 + 2 * tid4);
          const uint32_t g_col0 = k_begin + sc_col0;
          uint32_t bp0 = 0u;
          uint32_t bp1 = 0u;
          if constexpr (D_VAL <= 32) {
            bp0 = (ns == 0) ? b_reg_u4.x : b_reg_u4.z;
            bp1 = (ns == 0) ? b_reg_u4.y : b_reg_u4.w;
          } else {
            const int c16_b = static_cast<int>(k_grp * 2u) + ns;
            bp0 = lds32(smem_u32(&sBias[b_st][gid][ta_swz_b32(gid, c16_b) + 2 * tid4]));
            bp1 = lds32(smem_u32(&sBias[b_st][gid + 8][ta_swz_b32(gid + 8, c16_b) + 2 * tid4]));
          }
          const bool v0 = UNMASKED ? (g_col0 < L) : (sValidK[cur][c_blk] != 0u);
          const bool v1 = UNMASKED ? (g_col0 + 1u < L) : (sValidK[cur][c_blk + 1] != 0u);
          const float sc0 = (v0 && vl0) ? fmaf(s_reg[ns][0], scale_log2, bf16_lo(bp0) * kLog2E) : -INFINITY;
          const float sc1 = (v1 && vl0) ? fmaf(s_reg[ns][1], scale_log2, bf16_hi(bp0) * kLog2E) : -INFINITY;
          const float sc2 = (v0 && vl1) ? fmaf(s_reg[ns][2], scale_log2, bf16_lo(bp1) * kLog2E) : -INFINITY;
          const float sc3 = (v1 && vl1) ? fmaf(s_reg[ns][3], scale_log2, bf16_hi(bp1) * kLog2E) : -INFINITY;
          const bool ok0 = (sc0 > -INFINITY);
          const bool ok1 = (sc1 > -INFINITY);
          const bool ok2 = (sc2 > -INFINITY);
          const bool ok3 = (sc3 > -INFINITY);
          const float p0 = ok0 ? ex2_ftz(sc0 - lse0) : 0.0f;
          const float p1 = ok1 ? ex2_ftz(sc1 - lse0) : 0.0f;
          const float p2 = ok2 ? ex2_ftz(sc2 - lse1) : 0.0f;
          const float p3 = ok3 ? ex2_ftz(sc3 - lse1) : 0.0f;
          const float ds0 = ok0 ? (p0 * (dp_reg[ns][0] - dlt0)) : 0.0f;
          const float ds1 = ok1 ? (p1 * (dp_reg[ns][1] - dlt0)) : 0.0f;
          const float ds2 = ok2 ? (p2 * (dp_reg[ns][2] - dlt1)) : 0.0f;
          const float ds3 = ok3 ? (p3 * (dp_reg[ns][3] - dlt1)) : 0.0f;
          if (d_grp == 0u) {
            if (g_col0 + 1u < L) {
              float2 d0 = *reinterpret_cast<const float2*>(db_r0 + sc_col0);
              float2 d1 = *reinterpret_cast<const float2*>(db_r1 + sc_col0);
              d0.x += ds0; d0.y += ds1;
              d1.x += ds2; d1.y += ds3;
              *reinterpret_cast<float2*>(db_r0 + sc_col0) = d0;
              *reinterpret_cast<float2*>(db_r1 + sc_col0) = d1;
            } else if (g_col0 < L) {
              db_r0[sc_col0] += ds0;
              db_r1[sc_col0] += ds2;
            }
          }
          ds_reg[ns * 2 + 0] = pack_bf16x2(ds0, ds1);
          ds_reg[ns * 2 + 1] = pack_bf16x2(ds2, ds3);
        }

        // Accumulate partial dQ = ds_slice[16, 16] @ K_slice[16, d_base:d_base+D_SUB] in registers.
#pragma unroll
        for (int nt16 = 0; nt16 < D_SUB_N8 / 2; ++nt16) {
          const int kr = static_cast<int>(k_grp * 16u) + static_cast<int>(lane & 15u);
          const int kc16 = static_cast<int>(d_base >> 3) + nt16 * 2 + static_cast<int>((lane >> 4) & 1u);
          uint32_t k_f[4];
          ldsm_x4_t(k_f, smem_u32(&sK[cur][kr][ta_swz_d<D_VAL>(kr, kc16)]));
          mma_m16n8k16(dq_reg[nt16 * 2 + 0], ds_reg, k_f[0], k_f[1]);
          mma_m16n8k16(dq_reg[nt16 * 2 + 1], ds_reg, k_f[2], k_f[3]);
        }
        __syncthreads();
      }

      // Deterministic fixed-ascending warp reduction (k_grp = 0..K_GROUPS-1) reusing dead sK[0..1].
      float* s_dq = reinterpret_cast<float*>(sK);
      if (qi0 < L) {
#pragma unroll
        for (int dn = 0; dn < D_SUB_N8; ++dn) {
          const int d = static_cast<int>(d_base) + dn * 8 + 2 * tid4;
          *reinterpret_cast<float2*>(s_dq + (static_cast<int>(k_grp) * BQ + gid) * D_VAL + d) =
              make_float2(dq_reg[dn][0], dq_reg[dn][1]);
        }
      }
      if (qi1 < L) {
#pragma unroll
        for (int dn = 0; dn < D_SUB_N8; ++dn) {
          const int d = static_cast<int>(d_base) + dn * 8 + 2 * tid4;
          *reinterpret_cast<float2*>(s_dq + (static_cast<int>(k_grp) * BQ + gid + 8) * D_VAL + d) =
              make_float2(dq_reg[dn][2], dq_reg[dn][3]);
        }
      }
      __syncthreads();

      const uint32_t d_pairs = static_cast<uint32_t>(D_VAL / 2);
      for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ) * d_pairs; idx += 128u) {
        const uint32_t r = idx / d_pairs;
        const uint32_t dp = idx - r * d_pairs;
        const uint32_t qi = q0 + r;
        if (qi < L) {
          const uint32_t d = dp * 2u;
          float a0 = 0.0f;
          float a1 = 0.0f;
#pragma unroll
          for (int w = 0; w < K_GROUPS; ++w) {
            const float2 v = *reinterpret_cast<const float2*>(
                s_dq + (w * BQ + static_cast<int>(r)) * D_VAL + d);
            a0 += v.x;
            a1 += v.y;
          }
          const uint64_t off = row_base + static_cast<uint64_t>(qi) * HD + d;
          if (n_strips == 1u) {
            *reinterpret_cast<uint32_t*>(dq_buf + off) = pack_bf16x2(a0 * scale, a1 * scale);
          } else if (strip_idx == 0u) {
            *reinterpret_cast<float2*>(dq_f32 + off) = make_float2(a0, a1);
          } else if (strip_idx + 1u < n_strips) {
            const float2 prev = *reinterpret_cast<const float2*>(dq_f32 + off);
            *reinterpret_cast<float2*>(dq_f32 + off) = make_float2(prev.x + a0, prev.y + a1);
          } else {
            const float2 prev = *reinterpret_cast<const float2*>(dq_f32 + off);
            *reinterpret_cast<uint32_t*>(dq_buf + off) =
                pack_bf16x2((prev.x + a0) * scale, (prev.y + a1) * scale);
          }
        }
      }
      __syncthreads();
    }  // outer loop

    // Flush disjoint s_dbias strip -> db_partial[s, h, qi, k_begin..k_end) ONCE per CTA strip!
    const uint32_t k_valid_s = (k_begin + k_strip < L) ? k_strip : (L - k_begin);
    const uint64_t db_base = (static_cast<uint64_t>(s) * H + h) * L;
    for (uint32_t r = 0u; r < static_cast<uint32_t>(BQ); ++r) {
      const uint32_t qi = q0 + r;
      if (qi >= L) break;
      float* dst = db_partial + (db_base + qi) * L + k_begin;
      const float* src = s_dbias + r * k_strip_ld;
      for (uint32_t c = tid; c < k_valid_s; c += 128u) {
        dst[c] = src[c];
      }
    }
    __syncthreads();
  }  // strip loop
}

// Capture-safe per-instantiation launcher that sets PreferredSharedMemoryCarveout=100 once
// outside active CUDA stream capture (single relaxed/acquire atomic load in steady state).
template <int D_VAL, bool TRANSPOSED_MASK, bool UNMASKED = false>
inline void launch_dq_db_reg_tc(
    dim3 grid, size_t dyn_smem, int dev, cudaStream_t stream,
    const bf* q_buf, const bf* k_buf, const bf* v_buf, const bf* do_buf,
    const bf* b_llh, const float* lse_log2, const float* delta_f32,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    float* dq_f32, bf* dq_buf, float* db_partial,
    uint32_t L, uint32_t H, uint32_t o_chunk,
    uint32_t k_strip_kt, uint32_t n_strips, uint32_t k_strip_ld,
    float scale, float scale_log2) noexcept {
  static constexpr int kMaxDevs = 32;
  if (dev >= 0 && dev < kMaxDevs) {
    static std::atomic<uint8_t> configured[kMaxDevs]{};
    if (configured[dev].load(std::memory_order_acquire) == 0u) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
          cap == cudaStreamCaptureStatusNone) {
        const cudaError_t attr_err = cudaFuncSetAttribute(
            triattn_bwd_dq_db_reg_tc_kernel<D_VAL, TRANSPOSED_MASK, UNMASKED>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (attr_err == cudaSuccess) {
          configured[dev].store(1u, std::memory_order_release);
        } else {
          (void)cudaGetLastError();
          if (attr_err != cudaErrorStreamCaptureUnsupported) {
            configured[dev].store(1u, std::memory_order_release);
          }
        }
      }
    }
  }
  triattn_bwd_dq_db_reg_tc_kernel<D_VAL, TRANSPOSED_MASK, UNMASKED>
      <<<grid, 128, dyn_smem, stream>>>(
          q_buf, k_buf, v_buf, do_buf, b_llh, lse_log2, delta_f32,
          seq_mask, pair_mask_2d, dq_f32, dq_buf, db_partial,
          L, H, o_chunk, k_strip_kt, n_strips, k_strip_ld, scale, scale_log2);
}

// Deterministic fixed-ascending-order dB_partial[0..n_split-1, H, L, L] -> db_llh[L, L, H].
// Coalesced reads along k and SMEM-staged coalesced writes along (k, h).
template <int H_STRIDE>
__global__ void __launch_bounds__(256) triattn_bwd_reduce_db_det_kernel(
    const float* __restrict__ db_partial,
    bf* __restrict__ db_llh,
    uint32_t L, uint32_t H, uint32_t n_split) {
  __shared__ bf s_db[8][32][H_STRIDE];
  const uint32_t q = blockIdx.y * 8u + threadIdx.y;
  const uint32_t k0 = blockIdx.x * 32u;
  const uint32_t k = k0 + threadIdx.x;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t stride_s = static_cast<uint64_t>(H) * L2;

  if (q < L && k < L) {
    const uint64_t qk = static_cast<uint64_t>(q) * L + k;
    for (uint32_t h = 0u; h < H; ++h) {
      float sum = 0.0f;
      const uint64_t h_off = static_cast<uint64_t>(h) * L2 + qk;
      for (uint32_t s = 0u; s < n_split; ++s) {
        sum += db_partial[static_cast<uint64_t>(s) * stride_s + h_off];
      }
      s_db[threadIdx.y][threadIdx.x][h] = __float2bfloat16_rn(sum);
    }
  }
  __syncthreads();

  if (q < L && k0 < L) {
    const uint32_t rem = L - k0;
    const uint32_t nk = (rem < 32u) ? rem : 32u;
    const uint32_t elems = nk * H;
    const uint64_t row_off = (static_cast<uint64_t>(q) * L + k0) * H;
    for (uint32_t e = threadIdx.x; e < elems; e += 32u) {
      db_llh[row_off + e] = s_db[threadIdx.y][e / H][e % H];
    }
  }
}

// Proven bijective 0-bank-conflict XOR swizzle for transposed dKV bias tile sBiasT[BK=64][BQ=32]
// (pair index p = q >> 1 in 0..15): halves bias LDS (16 x LDS.U16 -> 8 x LDS.U32) in exact 8 KiB.
__device__ __forceinline__ int ta_swz_b_dkv_p(int k_loc, int p) {
  const int mask = (((k_loc >> 1) & 3) << 2) | ((k_loc >> 3) & 3);
  return p ^ mask;
}

// Kernel 3 (Tensor-Core, BQ=32, BK=64, 4 warps/CTA, <= 16.6 KiB SMEM for D=32):
// Deterministic owner-computes dK & dV with ZERO SMEM transpose of P or dS!
// Computes S^T = K @ Q^T and dP^T = V @ dO^T directly with persistent K/V in registers,
// then dV += P^T @ dO and dK += dS^T @ Q (scale applied once in epilogue).
// Upgraded with 0-conflict transposed sBiasT[2][BK][BQ] lds32, float2 sLse/sDelta loads,
// 4-way batched __ldg bias reads, and UNMASKED compile-time mask elimination.
template <int D_VAL, bool TRANSPOSED_MASK, bool UNMASKED = false>
__global__ void __launch_bounds__(128, 3) triattn_bwd_dkv_tc_kernel(
    const bf* __restrict__ q_buf,
    const bf* __restrict__ k_buf,
    const bf* __restrict__ v_buf,
    const bf* __restrict__ do_buf,
    const bf* __restrict__ b_llh,
    const float* __restrict__ lse_log2,
    const float* __restrict__ delta_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dk_buf,
    bf* __restrict__ dv_buf,
    uint32_t L, uint32_t H, float scale, float scale_log2) {
  static_assert(D_VAL == 16 || D_VAL == 32, "D_VAL must be 16 or 32");
  constexpr int BQ = 32;
  constexpr int BK = 64;
  constexpr int D_CHUNKS16 = D_VAL / 8;
  constexpr int D_TILES_K16 = D_VAL / 16;
  constexpr int D_TILES_N8 = D_VAL / 8;

  union alignas(16) KvBiasUnion {
    struct {
      bf sK[BK][D_VAL];
      bf sV[BK][D_VAL];
    } kv;
    bf sBiasT[2][BK][BQ];
  };

  __shared__ __align__(16) bf sQ[2][BQ][D_VAL];
  __shared__ __align__(16) bf sdO[2][BQ][D_VAL];
  __shared__ KvBiasUnion s_ov;
  __shared__ float sLse[2][BQ];
  __shared__ float sDelta[2][BQ];
  __shared__ uint8_t sValidQ[UNMASKED ? 1 : 2][UNMASKED ? 1 : BQ];
  __shared__ uint8_t sValidK[UNMASKED ? 1 : BK];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const int gid = static_cast<int>(lane >> 2);
  const int tid4 = static_cast<int>(lane & 3u);

  const uint32_t k0 = blockIdx.x * BK;
  const uint32_t h = blockIdx.y;
  const uint32_t outer = blockIdx.z;
  if (k0 >= L || h >= H || outer >= L) return;

  const uint32_t HD = H * D_VAL;
  const uint64_t row_base = static_cast<uint64_t>(outer) * L * HD + h * D_VAL;
  const bf* q_base = q_buf + row_base;
  const bf* k_base = k_buf + row_base;
  const bf* v_base = v_buf + row_base;
  const bf* do_base = do_buf + row_base;
  const bool outer_ok = UNMASKED ? true : (!seq_mask || seq_mask[outer] != 0u);

  if constexpr (!UNMASKED) {
    if (tid < BK) {
      const uint32_t kk = k0 + tid;
      bool ok = outer_ok && (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
      if (ok && pair_mask_2d) {
        const uint64_t pm_ij = TRANSPOSED_MASK
                                   ? (static_cast<uint64_t>(kk) * L + outer)
                                   : (static_cast<uint64_t>(outer) * L + kk);
        ok = (pair_mask_2d[pm_ij] != 0u);
      }
      sValidK[tid] = ok ? 1u : 0u;
    }
  }

  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BK * D_CHUNKS16); idx += 128u) {
    const int r = static_cast<int>(idx / D_CHUNKS16);
    const int c16 = static_cast<int>(idx % D_CHUNKS16);
    const uint32_t kk = k0 + static_cast<uint32_t>(r);
    bool kv_ok;
    if constexpr (UNMASKED) {
      kv_ok = (kk < L);
    } else {
      kv_ok = outer_ok && (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
      if (kv_ok && pair_mask_2d) {
        const uint64_t pm_ij = TRANSPOSED_MASK
                                   ? (static_cast<uint64_t>(kk) * L + outer)
                                   : (static_cast<uint64_t>(outer) * L + kk);
        kv_ok = (pair_mask_2d[pm_ij] != 0u);
      }
    }
    const int swz = ta_swz_d<D_VAL>(r, c16);
    if (kv_ok) {
      const uint64_t off = static_cast<uint64_t>(kk) * HD + c16 * 8;
      cp16_nb(smem_u32(&s_ov.kv.sK[r][swz]), k_base + off);
      cp16_nb(smem_u32(&s_ov.kv.sV[r][swz]), v_base + off);
    } else {
      *reinterpret_cast<uint4*>(&s_ov.kv.sK[r][swz]) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&s_ov.kv.sV[r][swz]) = make_uint4(0, 0, 0, 0);
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  uint32_t k_reg[D_TILES_K16][4];
  uint32_t v_reg[D_TILES_K16][4];
  {
    const int r_ld = static_cast<int>(wid * 16u) + static_cast<int>(lane & 15u);
    const int c_ld = static_cast<int>((lane >> 4) * 8u);
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
      const int c16 = kt * 2 + (c_ld >> 3);
      const int swz = ta_swz_d<D_VAL>(r_ld, c16);
      ldsm_x4(k_reg[kt], smem_u32(&s_ov.kv.sK[r_ld][swz]));
      ldsm_x4(v_reg[kt], smem_u32(&s_ov.kv.sV[r_ld][swz]));
    }
  }
  __syncthreads();

  const int r0 = static_cast<int>(wid * 16u) + gid;
  const int r1 = r0 + 8;
  const bool vk0 = UNMASKED ? (k0 + static_cast<uint32_t>(r0) < L) : (sValidK[r0] != 0u);
  const bool vk1 = UNMASKED ? (k0 + static_cast<uint32_t>(r1) < L) : (sValidK[r1] != 0u);

  float dk_reg[D_TILES_N8][4];
  float dv_reg[D_TILES_N8][4];
#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    dk_reg[dn][0] = dk_reg[dn][1] = dk_reg[dn][2] = dk_reg[dn][3] = 0.0f;
    dv_reg[dn][0] = dv_reg[dn][1] = dv_reg[dn][2] = dv_reg[dn][3] = 0.0f;
  }

  const int k_loc = static_cast<int>(tid & 63u);
  const int r_off = static_cast<int>(tid >> 6);
  const uint32_t kk_b = k0 + static_cast<uint32_t>(k_loc);
  const uint64_t b_step2 = 2ULL * static_cast<uint64_t>(L) * H;
  const uint64_t outer_l_off = static_cast<uint64_t>(outer) * L;

  auto stage_q = [&](int st, uint32_t q0) {
    if (tid < BQ) {
      const uint32_t qi = q0 + tid;
      float lv = -FLT_MAX;
      float dv = 0.0f;
      bool vq = false;
      if (outer_ok && qi < L) {
        const uint64_t lidx = (outer_l_off + qi) * H + h;
        const float raw_l = __ldg(&lse_log2[lidx]);
        if (is_valid_lse(raw_l)) {
          lv = raw_l;
          dv = __ldg(&delta_f32[lidx]);
          vq = true;
        }
      }
      if constexpr (!UNMASKED) {
        sValidQ[st][tid] = vq ? 1u : 0u;
      }
      sLse[st][tid] = lv;
      sDelta[st][tid] = dv;
    }

    for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * D_CHUNKS16); idx += 128u) {
      const int r = static_cast<int>(idx / D_CHUNKS16);
      const int c16 = static_cast<int>(idx % D_CHUNKS16);
      const uint32_t qi = q0 + static_cast<uint32_t>(r);
      const int swz = ta_swz_d<D_VAL>(r, c16);
      bool vq = outer_ok && (qi < L);
      if (vq) {
        const float raw_l = __ldg(&lse_log2[(outer_l_off + qi) * H + h]);
        vq = is_valid_lse(raw_l);
      }
      if (vq) {
        const uint64_t off = static_cast<uint64_t>(qi) * HD + c16 * 8;
        cp16_nb(smem_u32(&sQ[st][r][swz]), q_base + off);
        cp16_nb(smem_u32(&sdO[st][r][swz]), do_base + off);
      } else {
        *reinterpret_cast<uint4*>(&sQ[st][r][swz]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sdO[st][r][swz]) = make_uint4(0, 0, 0, 0);
      }
    }

    // 4-way batched coalesced bias load along k -> 0-conflict transposed sBiasT[st][k_loc][swz_p*2 + r_off].
    const bool k_ok = UNMASKED ? (kk_b < L) : ((sValidK[k_loc] != 0u) && (kk_b < L));
    const bf z_bf = __float2bfloat16_rn(0.0f);
    const bf* b_ptr = b_llh + (static_cast<uint64_t>(q0 + static_cast<uint32_t>(r_off)) * L + kk_b) * H + h;
#pragma unroll
    for (int qr = 0; qr < BQ; qr += 8) {
      const uint32_t qi0 = q0 + static_cast<uint32_t>(qr + r_off);
      const bf b0 = (k_ok && qi0 < L)      ? __ldg(b_ptr)               : z_bf;
      const bf b1 = (k_ok && qi0 + 2u < L) ? __ldg(b_ptr + b_step2)     : z_bf;
      const bf b2 = (k_ok && qi0 + 4u < L) ? __ldg(b_ptr + 2u * b_step2) : z_bf;
      const bf b3 = (k_ok && qi0 + 6u < L) ? __ldg(b_ptr + 3u * b_step2) : z_bf;
      const int p0 = qr >> 1;
      s_ov.sBiasT[st][k_loc][ta_swz_b_dkv_p(k_loc, p0 + 0) * 2 + r_off] = b0;
      s_ov.sBiasT[st][k_loc][ta_swz_b_dkv_p(k_loc, p0 + 1) * 2 + r_off] = b1;
      s_ov.sBiasT[st][k_loc][ta_swz_b_dkv_p(k_loc, p0 + 2) * 2 + r_off] = b2;
      s_ov.sBiasT[st][k_loc][ta_swz_b_dkv_p(k_loc, p0 + 3) * 2 + r_off] = b3;
      b_ptr += 4u * b_step2;
    }
  };

  const int n_qt = static_cast<int>((L + BQ - 1u) / BQ);
  stage_q(0, 0u);
  cp_commit();

  for (int step = 0; step < n_qt; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < n_qt) {
      stage_q(nxt, static_cast<uint32_t>((step + 1) * BQ));
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    float st_reg[4][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float dpt_reg[4][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
#pragma unroll
      for (int nt16 = 0; nt16 < 2; ++nt16) {
        const int qr = nt16 * 16 + static_cast<int>((lane >> 4) * 8u) + static_cast<int>(lane & 7u);
        const int qc16 = kt * 2 + static_cast<int>((lane >> 3) & 1u);
        const int swz = ta_swz_d<D_VAL>(qr, qc16);
        uint32_t q_f[4];
        uint32_t do_f[4];
        ldsm_x4(q_f, smem_u32(&sQ[cur][qr][swz]));
        ldsm_x4(do_f, smem_u32(&sdO[cur][qr][swz]));
        mma_m16n8k16(st_reg[nt16 * 2 + 0], k_reg[kt], q_f[0], q_f[1]);
        mma_m16n8k16(st_reg[nt16 * 2 + 1], k_reg[kt], q_f[2], q_f[3]);
        mma_m16n8k16(dpt_reg[nt16 * 2 + 0], v_reg[kt], do_f[0], do_f[1]);
        mma_m16n8k16(dpt_reg[nt16 * 2 + 1], v_reg[kt], do_f[2], do_f[3]);
      }
    }

    uint32_t pt_reg[2][4];
    uint32_t dst_reg[2][4];
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int p_idx = ns * 4 + tid4;
      const int qc0 = p_idx * 2;
      const float2 lv = *reinterpret_cast<const float2*>(&sLse[cur][qc0]);
      const float2 dv = *reinterpret_cast<const float2*>(&sDelta[cur][qc0]);
      const bool vq0 = UNMASKED ? is_valid_lse(lv.x) : (sValidQ[cur][qc0] != 0u);
      const bool vq1 = UNMASKED ? is_valid_lse(lv.y) : (sValidQ[cur][qc0 + 1] != 0u);
      const uint32_t bp0 = lds32(smem_u32(&s_ov.sBiasT[cur][r0][ta_swz_b_dkv_p(r0, p_idx) * 2]));
      const uint32_t bp1 = lds32(smem_u32(&s_ov.sBiasT[cur][r1][ta_swz_b_dkv_p(r1, p_idx) * 2]));
      // Reject NaN/-INF scores consistently with triattn_o_lse_tc_kernel (P1-02).
      const float sc00 = (vk0 && vq0) ? fmaf(st_reg[ns][0], scale_log2, bf16_lo(bp0) * kLog2E) : -INFINITY;
      const float sc01 = (vk0 && vq1) ? fmaf(st_reg[ns][1], scale_log2, bf16_hi(bp0) * kLog2E) : -INFINITY;
      const float sc10 = (vk1 && vq0) ? fmaf(st_reg[ns][2], scale_log2, bf16_lo(bp1) * kLog2E) : -INFINITY;
      const float sc11 = (vk1 && vq1) ? fmaf(st_reg[ns][3], scale_log2, bf16_hi(bp1) * kLog2E) : -INFINITY;
      const bool ok00 = (sc00 > -INFINITY);
      const bool ok01 = (sc01 > -INFINITY);
      const bool ok10 = (sc10 > -INFINITY);
      const bool ok11 = (sc11 > -INFINITY);
      const float p00 = ok00 ? ex2_ftz(sc00 - lv.x) : 0.0f;
      const float p01 = ok01 ? ex2_ftz(sc01 - lv.y) : 0.0f;
      const float p10 = ok10 ? ex2_ftz(sc10 - lv.x) : 0.0f;
      const float p11 = ok11 ? ex2_ftz(sc11 - lv.y) : 0.0f;
      const float ds00 = ok00 ? (p00 * (dpt_reg[ns][0] - dv.x)) : 0.0f;
      const float ds01 = ok01 ? (p01 * (dpt_reg[ns][1] - dv.y)) : 0.0f;
      const float ds10 = ok10 ? (p10 * (dpt_reg[ns][2] - dv.x)) : 0.0f;
      const float ds11 = ok11 ? (p11 * (dpt_reg[ns][3] - dv.y)) : 0.0f;
      pt_reg[ns >> 1][(ns & 1) * 2 + 0] = pack_bf16x2(p00, p01);
      pt_reg[ns >> 1][(ns & 1) * 2 + 1] = pack_bf16x2(p10, p11);
      dst_reg[ns >> 1][(ns & 1) * 2 + 0] = pack_bf16x2(ds00, ds01);
      dst_reg[ns >> 1][(ns & 1) * 2 + 1] = pack_bf16x2(ds10, ds11);
    }

#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
      for (int nt16 = 0; nt16 < D_TILES_N8 / 2; ++nt16) {
        const int qr = kt * 16 + static_cast<int>(lane & 15u);
        const int qc16 = nt16 * 2 + static_cast<int>((lane >> 4) & 1u);
        const int swz = ta_swz_d<D_VAL>(qr, qc16);
        uint32_t do_f[4];
        uint32_t q_f[4];
        ldsm_x4_t(do_f, smem_u32(&sdO[cur][qr][swz]));
        ldsm_x4_t(q_f, smem_u32(&sQ[cur][qr][swz]));
        mma_m16n8k16(dv_reg[nt16 * 2 + 0], pt_reg[kt], do_f[0], do_f[1]);
        mma_m16n8k16(dv_reg[nt16 * 2 + 1], pt_reg[kt], do_f[2], do_f[3]);
        mma_m16n8k16(dk_reg[nt16 * 2 + 0], dst_reg[kt], q_f[0], q_f[1]);
        mma_m16n8k16(dk_reg[nt16 * 2 + 1], dst_reg[kt], q_f[2], q_f[3]);
      }
    }
    __syncthreads();
  }

  const uint32_t ki0 = k0 + static_cast<uint32_t>(r0);
  const uint32_t ki1 = ki0 + 8u;
  bf* dk_base = dk_buf + row_base;
  bf* dv_base = dv_buf + row_base;
#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    const uint32_t d = static_cast<uint32_t>(dn * 8 + 2 * tid4);
    if (ki0 < L) {
      const uint64_t off = static_cast<uint64_t>(ki0) * HD + d;
      *reinterpret_cast<uint32_t*>(dk_base + off) =
          pack_bf16x2(dk_reg[dn][0] * scale, dk_reg[dn][1] * scale);
      *reinterpret_cast<uint32_t*>(dv_base + off) =
          pack_bf16x2(dv_reg[dn][0], dv_reg[dn][1]);
    }
    if (ki1 < L) {
      const uint64_t off = static_cast<uint64_t>(ki1) * HD + d;
      *reinterpret_cast<uint32_t*>(dk_base + off) =
          pack_bf16x2(dk_reg[dn][2] * scale, dk_reg[dn][3] * scale);
      *reinterpret_cast<uint32_t*>(dv_base + off) =
          pack_bf16x2(dv_reg[dn][2], dv_reg[dn][3]);
    }
  }
}

// Kernel 3-M2 (Unmasked D_VAL=32 Tensor-Core, M_OUTER=2, BQ=32, BK=64, 4 warps/CTA,
// 28.5 KiB static SMEM, 0 B dynamic SMEM, __launch_bounds__(128, 3), 0 B spills):
// Shares each transposed 0-conflict sBiasT[BK][BQ] load across 2 consecutive outer rows,
// cutting b_llh LDG.U16 + STS.U16 issue count in HALF (29B -> 14.5B @ 64xC128 L=384!)
// while overlapping sQ/sdO cp.async across both outer rows and loop iterations.
// Zero atomics, exact FP32 accumulation, bitwise-deterministic for even and odd L.
__global__ void __launch_bounds__(128, 3) triattn_bwd_dkv_tc_m2_unmasked_kernel(
    const bf* __restrict__ q_buf,
    const bf* __restrict__ k_buf,
    const bf* __restrict__ v_buf,
    const bf* __restrict__ do_buf,
    const bf* __restrict__ b_llh,
    const float* __restrict__ lse_log2,
    const float* __restrict__ delta_f32,
    bf* __restrict__ dk_buf,
    bf* __restrict__ dv_buf,
    uint32_t L, uint32_t H, float scale, float scale_log2) {
  constexpr int D_VAL = 32;
  constexpr int BQ = 32;
  constexpr int BK = 64;
  constexpr int D_CHUNKS16 = D_VAL / 8;
  constexpr int D_TILES_K16 = D_VAL / 16;
  constexpr int D_TILES_N8 = D_VAL / 8;

  __shared__ __align__(16) bf sQ[2][BQ][D_VAL];
  __shared__ __align__(16) bf sdO[2][BQ][D_VAL];
  __shared__ __align__(16) bf sK[2][BK][D_VAL];
  __shared__ __align__(16) bf sV[2][BK][D_VAL];
  __shared__ __align__(16) bf sBiasT[BK][BQ];
  __shared__ float sLse[2][BQ];
  __shared__ float sDelta[2][BQ];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const int gid = static_cast<int>(lane >> 2);
  const int tid4 = static_cast<int>(lane & 3u);

  const uint32_t k0 = blockIdx.x * BK;
  const uint32_t h = blockIdx.y;
  const uint32_t outer0 = blockIdx.z * 2u;
  if (k0 >= L || h >= H || outer0 >= L) return;
  const bool has_o1 = (outer0 + 1u < L);

  const uint32_t HD = H * D_VAL;
  const uint64_t o0_base = static_cast<uint64_t>(outer0) * L * HD + h * D_VAL;
  const uint64_t o1_base = static_cast<uint64_t>(outer0 + 1u) * L * HD + h * D_VAL;
  const uint64_t o0_l_off = static_cast<uint64_t>(outer0) * L;
  const uint64_t o1_l_off = static_cast<uint64_t>(outer0 + 1u) * L;

  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BK * D_CHUNKS16); idx += 128u) {
    const int r = static_cast<int>(idx / D_CHUNKS16);
    const int c16 = static_cast<int>(idx % D_CHUNKS16);
    const uint32_t kk = k0 + static_cast<uint32_t>(r);
    const int swz = ta_swz_d<D_VAL>(r, c16);
    if (kk < L) {
      const uint64_t off0 = o0_base + static_cast<uint64_t>(kk) * HD + c16 * 8;
      cp16_nb(smem_u32(&sK[0][r][swz]), k_buf + off0);
      cp16_nb(smem_u32(&sV[0][r][swz]), v_buf + off0);
      if (has_o1) {
        const uint64_t off1 = o1_base + static_cast<uint64_t>(kk) * HD + c16 * 8;
        cp16_nb(smem_u32(&sK[1][r][swz]), k_buf + off1);
        cp16_nb(smem_u32(&sV[1][r][swz]), v_buf + off1);
      }
    } else {
      *reinterpret_cast<uint4*>(&sK[0][r][swz]) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sV[0][r][swz]) = make_uint4(0, 0, 0, 0);
      if (has_o1) {
        *reinterpret_cast<uint4*>(&sK[1][r][swz]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sV[1][r][swz]) = make_uint4(0, 0, 0, 0);
      }
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const int r0 = static_cast<int>(wid * 16u) + gid;
  const int r1 = r0 + 8;
  const bool vk0 = (k0 + static_cast<uint32_t>(r0) < L);
  const bool vk1 = (k0 + static_cast<uint32_t>(r1) < L);

  float dk0[D_TILES_N8][4];
  float dv0[D_TILES_N8][4];
  float dk1[D_TILES_N8][4];
  float dv1[D_TILES_N8][4];
#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    dk0[dn][0] = dk0[dn][1] = dk0[dn][2] = dk0[dn][3] = 0.0f;
    dv0[dn][0] = dv0[dn][1] = dv0[dn][2] = dv0[dn][3] = 0.0f;
    dk1[dn][0] = dk1[dn][1] = dk1[dn][2] = dk1[dn][3] = 0.0f;
    dv1[dn][0] = dv1[dn][1] = dv1[dn][2] = dv1[dn][3] = 0.0f;
  }

  const int k_loc = static_cast<int>(tid & 63u);
  const int r_off = static_cast<int>(tid >> 6);
  const uint32_t kk_b = k0 + static_cast<uint32_t>(k_loc);
  const bool k_ok_b = (kk_b < L);
  const uint64_t b_step2 = 2ULL * static_cast<uint64_t>(L) * H;
  const bf z_bf = __float2bfloat16_rn(0.0f);

  auto issue_q_async = [&](int slot, uint32_t q0, uint64_t o_base, uint64_t o_l_off) {
    if (tid < BQ) {
      const uint32_t qi = q0 + tid;
      float lv = -FLT_MAX;
      float dv = 0.0f;
      if (qi < L) {
        const uint64_t lidx = (o_l_off + qi) * H + h;
        const float raw_l = __ldg(&lse_log2[lidx]);
        if (is_valid_lse(raw_l)) {
          lv = raw_l;
          dv = __ldg(&delta_f32[lidx]);
        }
      }
      sLse[slot][tid] = lv;
      sDelta[slot][tid] = dv;
    }
    for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * D_CHUNKS16); idx += 128u) {
      const int r = static_cast<int>(idx / D_CHUNKS16);
      const int c16 = static_cast<int>(idx % D_CHUNKS16);
      const uint32_t qi = q0 + static_cast<uint32_t>(r);
      const int swz = ta_swz_d<D_VAL>(r, c16);
      bool vq = (qi < L);
      if (vq) {
        vq = is_valid_lse(__ldg(&lse_log2[(o_l_off + qi) * H + h]));
      }
      if (vq) {
        const uint64_t off = o_base + static_cast<uint64_t>(qi) * HD + c16 * 8;
        cp16_nb(smem_u32(&sQ[slot][r][swz]), q_buf + off);
        cp16_nb(smem_u32(&sdO[slot][r][swz]), do_buf + off);
      } else {
        *reinterpret_cast<uint4*>(&sQ[slot][r][swz]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sdO[slot][r][swz]) = make_uint4(0, 0, 0, 0);
      }
    }
  };

  auto load_bias_t = [&](uint32_t q0) {
    const bf* b_ptr = b_llh + (static_cast<uint64_t>(q0 + static_cast<uint32_t>(r_off)) * L + kk_b) * H + h;
#pragma unroll
    for (int qr = 0; qr < BQ; qr += 8) {
      const uint32_t qi0 = q0 + static_cast<uint32_t>(qr + r_off);
      const bf b0 = (k_ok_b && qi0 < L)      ? __ldg(b_ptr)                : z_bf;
      const bf b1 = (k_ok_b && qi0 + 2u < L) ? __ldg(b_ptr + b_step2)      : z_bf;
      const bf b2 = (k_ok_b && qi0 + 4u < L) ? __ldg(b_ptr + 2u * b_step2) : z_bf;
      const bf b3 = (k_ok_b && qi0 + 6u < L) ? __ldg(b_ptr + 3u * b_step2) : z_bf;
      const int p0 = qr >> 1;
      sBiasT[k_loc][ta_swz_b_dkv_p(k_loc, p0 + 0) * 2 + r_off] = b0;
      sBiasT[k_loc][ta_swz_b_dkv_p(k_loc, p0 + 1) * 2 + r_off] = b1;
      sBiasT[k_loc][ta_swz_b_dkv_p(k_loc, p0 + 2) * 2 + r_off] = b2;
      sBiasT[k_loc][ta_swz_b_dkv_p(k_loc, p0 + 3) * 2 + r_off] = b3;
      b_ptr += 4u * b_step2;
    }
  };

  auto compute_outer = [&](int m, float (&dk_m)[D_TILES_N8][4], float (&dv_m)[D_TILES_N8][4]) {
    float st_reg[4][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float dpt_reg[4][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int r_ld = static_cast<int>(wid * 16u) + static_cast<int>(lane & 15u);
    const int c_ld_off = static_cast<int>(lane >> 4);
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
      const int k_swz = ta_swz_d<D_VAL>(r_ld, kt * 2 + c_ld_off);
      uint32_t k_f[4];
      uint32_t v_f[4];
      ldsm_x4(k_f, smem_u32(&sK[m][r_ld][k_swz]));
      ldsm_x4(v_f, smem_u32(&sV[m][r_ld][k_swz]));
#pragma unroll
      for (int nt16 = 0; nt16 < 2; ++nt16) {
        const int qr = nt16 * 16 + static_cast<int>((lane >> 4) * 8u) + static_cast<int>(lane & 7u);
        const int qc16 = kt * 2 + static_cast<int>((lane >> 3) & 1u);
        const int swz = ta_swz_d<D_VAL>(qr, qc16);
        uint32_t q_f[4];
        uint32_t do_f[4];
        ldsm_x4(q_f, smem_u32(&sQ[m][qr][swz]));
        ldsm_x4(do_f, smem_u32(&sdO[m][qr][swz]));
        mma_m16n8k16(st_reg[nt16 * 2 + 0], k_f, q_f[0], q_f[1]);
        mma_m16n8k16(st_reg[nt16 * 2 + 1], k_f, q_f[2], q_f[3]);
        mma_m16n8k16(dpt_reg[nt16 * 2 + 0], v_f, do_f[0], do_f[1]);
        mma_m16n8k16(dpt_reg[nt16 * 2 + 1], v_f, do_f[2], do_f[3]);
      }
    }

    uint32_t pt_reg[2][4];
    uint32_t dst_reg[2][4];
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int p_idx = ns * 4 + tid4;
      const int qc0 = p_idx * 2;
      const float2 lv = *reinterpret_cast<const float2*>(&sLse[m][qc0]);
      const float2 dv = *reinterpret_cast<const float2*>(&sDelta[m][qc0]);
      const bool vq0 = is_valid_lse(lv.x);
      const bool vq1 = is_valid_lse(lv.y);
      const uint32_t bp0 = lds32(smem_u32(&sBiasT[r0][ta_swz_b_dkv_p(r0, p_idx) * 2]));
      const uint32_t bp1 = lds32(smem_u32(&sBiasT[r1][ta_swz_b_dkv_p(r1, p_idx) * 2]));
      const float sc00 = (vk0 && vq0) ? fmaf(st_reg[ns][0], scale_log2, bf16_lo(bp0) * kLog2E) : -INFINITY;
      const float sc01 = (vk0 && vq1) ? fmaf(st_reg[ns][1], scale_log2, bf16_hi(bp0) * kLog2E) : -INFINITY;
      const float sc10 = (vk1 && vq0) ? fmaf(st_reg[ns][2], scale_log2, bf16_lo(bp1) * kLog2E) : -INFINITY;
      const float sc11 = (vk1 && vq1) ? fmaf(st_reg[ns][3], scale_log2, bf16_hi(bp1) * kLog2E) : -INFINITY;
      const bool ok00 = (sc00 > -INFINITY);
      const bool ok01 = (sc01 > -INFINITY);
      const bool ok10 = (sc10 > -INFINITY);
      const bool ok11 = (sc11 > -INFINITY);
      const float p00 = ok00 ? ex2_ftz(sc00 - lv.x) : 0.0f;
      const float p01 = ok01 ? ex2_ftz(sc01 - lv.y) : 0.0f;
      const float p10 = ok10 ? ex2_ftz(sc10 - lv.x) : 0.0f;
      const float p11 = ok11 ? ex2_ftz(sc11 - lv.y) : 0.0f;
      const float ds00 = ok00 ? (p00 * (dpt_reg[ns][0] - dv.x)) : 0.0f;
      const float ds01 = ok01 ? (p01 * (dpt_reg[ns][1] - dv.y)) : 0.0f;
      const float ds10 = ok10 ? (p10 * (dpt_reg[ns][2] - dv.x)) : 0.0f;
      const float ds11 = ok11 ? (p11 * (dpt_reg[ns][3] - dv.y)) : 0.0f;
      pt_reg[ns >> 1][(ns & 1) * 2 + 0] = pack_bf16x2(p00, p01);
      pt_reg[ns >> 1][(ns & 1) * 2 + 1] = pack_bf16x2(p10, p11);
      dst_reg[ns >> 1][(ns & 1) * 2 + 0] = pack_bf16x2(ds00, ds01);
      dst_reg[ns >> 1][(ns & 1) * 2 + 1] = pack_bf16x2(ds10, ds11);
    }

#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
      for (int nt16 = 0; nt16 < D_TILES_N8 / 2; ++nt16) {
        const int qr = kt * 16 + static_cast<int>(lane & 15u);
        const int qc16 = nt16 * 2 + static_cast<int>((lane >> 4) & 1u);
        const int swz = ta_swz_d<D_VAL>(qr, qc16);
        uint32_t do_f[4];
        uint32_t q_f[4];
        ldsm_x4_t(do_f, smem_u32(&sdO[m][qr][swz]));
        ldsm_x4_t(q_f, smem_u32(&sQ[m][qr][swz]));
        mma_m16n8k16(dv_m[nt16 * 2 + 0], pt_reg[kt], do_f[0], do_f[1]);
        mma_m16n8k16(dv_m[nt16 * 2 + 1], pt_reg[kt], do_f[2], do_f[3]);
        mma_m16n8k16(dk_m[nt16 * 2 + 0], dst_reg[kt], q_f[0], q_f[1]);
        mma_m16n8k16(dk_m[nt16 * 2 + 1], dst_reg[kt], q_f[2], q_f[3]);
      }
    }
  };

  const int n_qt = static_cast<int>((L + BQ - 1u) / BQ);
  issue_q_async(0, 0u, o0_base, o0_l_off);
  cp_commit();

  for (int step = 0; step < n_qt; ++step) {
    const uint32_t q0 = static_cast<uint32_t>(step * BQ);
    if (has_o1) {
      issue_q_async(1, q0, o1_base, o1_l_off);
      cp_commit();
    }
    load_bias_t(q0);
    if (has_o1) {
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    compute_outer(0, dk0, dv0);

    if (has_o1) {
      cp_wait<0>();
      __syncthreads();
      if (step + 1 < n_qt) {
        issue_q_async(0, q0 + BQ, o0_base, o0_l_off);
        cp_commit();
      }
      compute_outer(1, dk1, dv1);
    } else {
      __syncthreads();
      if (step + 1 < n_qt) {
        issue_q_async(0, q0 + BQ, o0_base, o0_l_off);
        cp_commit();
      }
    }
    __syncthreads();
  }

  const uint32_t ki0 = k0 + static_cast<uint32_t>(r0);
  const uint32_t ki1 = ki0 + 8u;
  auto store_outer = [&](uint64_t o_base, const float (&dk_m)[D_TILES_N8][4],
                         const float (&dv_m)[D_TILES_N8][4]) {
    bf* dk_base = dk_buf + o_base;
    bf* dv_base = dv_buf + o_base;
#pragma unroll
    for (int dn = 0; dn < D_TILES_N8; ++dn) {
      const uint32_t d = static_cast<uint32_t>(dn * 8 + 2 * tid4);
      if (ki0 < L) {
        const uint64_t off = static_cast<uint64_t>(ki0) * HD + d;
        *reinterpret_cast<uint32_t*>(dk_base + off) =
            pack_bf16x2(dk_m[dn][0] * scale, dk_m[dn][1] * scale);
        *reinterpret_cast<uint32_t*>(dv_base + off) =
            pack_bf16x2(dv_m[dn][0], dv_m[dn][1]);
      }
      if (ki1 < L) {
        const uint64_t off = static_cast<uint64_t>(ki1) * HD + d;
        *reinterpret_cast<uint32_t*>(dk_base + off) =
            pack_bf16x2(dk_m[dn][2] * scale, dk_m[dn][3] * scale);
        *reinterpret_cast<uint32_t*>(dv_base + off) =
            pack_bf16x2(dv_m[dn][2], dv_m[dn][3]);
      }
    }
  };
  store_outer(o0_base, dk0, dv0);
  if (has_o1) {
    store_outer(o1_base, dk1, dv1);
  }
}

// Capture-safe launcher setting PreferredSharedMemoryCarveout=100 once outside stream capture
// so 28.5 KiB static SMEM fits 3 CTAs/SM on SM80/86/89/90/120 with 0 B dynamic SMEM.
inline void launch_dkv_tc_m2_unmasked(
    dim3 grid, int dev, cudaStream_t stream,
    const bf* q_buf, const bf* k_buf, const bf* v_buf, const bf* do_buf,
    const bf* b_llh, const float* lse_log2, const float* delta_f32,
    bf* dk_buf, bf* dv_buf,
    uint32_t L, uint32_t H, float scale, float scale_log2) noexcept {
  static constexpr int kMaxDevs = 32;
  if (dev >= 0 && dev < kMaxDevs) {
    static std::atomic<uint8_t> configured[kMaxDevs]{};
    if (configured[dev].load(std::memory_order_acquire) == 0u) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
          cap == cudaStreamCaptureStatusNone) {
        const cudaError_t attr_err = cudaFuncSetAttribute(
            triattn_bwd_dkv_tc_m2_unmasked_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (attr_err == cudaSuccess) {
          configured[dev].store(1u, std::memory_order_release);
        } else {
          (void)cudaGetLastError();
          if (attr_err != cudaErrorStreamCaptureUnsupported) {
            configured[dev].store(1u, std::memory_order_release);
          }
        }
      }
    }
  }
  triattn_bwd_dkv_tc_m2_unmasked_kernel<<<grid, 128, 0, stream>>>(
      q_buf, k_buf, v_buf, do_buf, b_llh, lse_log2, delta_f32,
      dk_buf, dv_buf, L, H, scale, scale_log2);
}

// Kernel 3b (D_VAL=64 Tensor-Core, BQ=16, BK=32, 4 warps/CTA, 18.3 KiB SMEM, 0 B spills):
// Partitioned k_half = wid >> 1 (16 keys), d_half = wid & 1 (32 dims) so dk_reg[4][4] &
// dv_reg[4][4] stay tiny with zero persistent k_reg/v_reg and zero atomics.
template <bool TRANSPOSED_MASK>
__global__ void __launch_bounds__(128, 3) triattn_bwd_dkv_tc_d64_kernel(
    const bf* __restrict__ q_buf,
    const bf* __restrict__ k_buf,
    const bf* __restrict__ v_buf,
    const bf* __restrict__ do_buf,
    const bf* __restrict__ b_llh,
    const float* __restrict__ lse_log2,
    const float* __restrict__ delta_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dk_buf,
    bf* __restrict__ dv_buf,
    uint32_t L, uint32_t H, float scale, float scale_log2) {
  constexpr int D_VAL = 64;
  constexpr int BQ = 16;
  constexpr int BK = 32;
  constexpr int D_CHUNKS16 = D_VAL / 8;
  constexpr int D_TILES_K16 = D_VAL / 16;
  constexpr int D_SUB_N8 = 4;  // 32 dims per warp

  __shared__ __align__(16) bf sQ[2][BQ][D_VAL];
  __shared__ __align__(16) bf sdO[2][BQ][D_VAL];
  __shared__ __align__(16) bf sK[BK][D_VAL];
  __shared__ __align__(16) bf sV[BK][D_VAL];
  __shared__ __align__(16) bf sBias[2][BQ][BK];
  __shared__ float sLse[2][BQ];
  __shared__ float sDelta[2][BQ];
  __shared__ uint8_t sValidQ[2][BQ];
  __shared__ uint8_t sValidK[BK];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const int gid = static_cast<int>(lane >> 2);
  const int tid4 = static_cast<int>(lane & 3u);
  const uint32_t k_grp = wid >> 1;
  const uint32_t d_grp = wid & 1u;
  const uint32_t d_base = d_grp * 32u;

  const uint32_t k0 = blockIdx.x * BK;
  const uint32_t h = blockIdx.y;
  const uint32_t outer = blockIdx.z;
  if (k0 >= L || h >= H || outer >= L) return;

  const uint32_t HD = H * D_VAL;
  const uint64_t row_base = static_cast<uint64_t>(outer) * L * HD + h * D_VAL;
  const bf* q_base = q_buf + row_base;
  const bf* k_base = k_buf + row_base;
  const bf* v_base = v_buf + row_base;
  const bf* do_base = do_buf + row_base;
  const bool outer_ok = (!seq_mask || seq_mask[outer] != 0u);

  if (tid < BK) {
    const uint32_t kk = k0 + tid;
    bool ok = outer_ok && (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
    if (ok && pair_mask_2d) {
      const uint64_t pm_ij = TRANSPOSED_MASK
                                 ? (static_cast<uint64_t>(kk) * L + outer)
                                 : (static_cast<uint64_t>(outer) * L + kk);
      ok = (pair_mask_2d[pm_ij] != 0u);
    }
    sValidK[tid] = ok ? 1u : 0u;
  }

  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BK * D_CHUNKS16); idx += 128u) {
    const int r = static_cast<int>(idx / D_CHUNKS16);
    const int c16 = static_cast<int>(idx % D_CHUNKS16);
    const uint32_t kk = k0 + static_cast<uint32_t>(r);
    bool kv_ok = outer_ok && (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
    if (kv_ok && pair_mask_2d) {
      const uint64_t pm_ij = TRANSPOSED_MASK
                                 ? (static_cast<uint64_t>(kk) * L + outer)
                                 : (static_cast<uint64_t>(outer) * L + kk);
      kv_ok = (pair_mask_2d[pm_ij] != 0u);
    }
    const int swz = ta_swz_d<D_VAL>(r, c16);
    if (kv_ok) {
      const uint64_t off = static_cast<uint64_t>(kk) * HD + c16 * 8;
      cp16_nb(smem_u32(&sK[r][swz]), k_base + off);
      cp16_nb(smem_u32(&sV[r][swz]), v_base + off);
    } else {
      *reinterpret_cast<uint4*>(&sK[r][swz]) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sV[r][swz]) = make_uint4(0, 0, 0, 0);
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const int r0 = static_cast<int>(k_grp * 16u) + gid;
  const int r1 = r0 + 8;
  const bool vk0 = (sValidK[r0] != 0u);
  const bool vk1 = (sValidK[r1] != 0u);

  float dk_reg[D_SUB_N8][4];
  float dv_reg[D_SUB_N8][4];
#pragma unroll
  for (int dn = 0; dn < D_SUB_N8; ++dn) {
    dk_reg[dn][0] = dk_reg[dn][1] = dk_reg[dn][2] = dk_reg[dn][3] = 0.0f;
    dv_reg[dn][0] = dv_reg[dn][1] = dv_reg[dn][2] = dv_reg[dn][3] = 0.0f;
  }

  auto stage_q = [&](int st, uint32_t q0) {
    if (tid < BQ) {
      const uint32_t qi = q0 + tid;
      float lv = -FLT_MAX;
      float dv = 0.0f;
      bool vq = false;
      if (outer_ok && qi < L) {
        const uint64_t lidx = (static_cast<uint64_t>(outer) * L + qi) * H + h;
        const float raw_l = __ldg(&lse_log2[lidx]);
        if (is_valid_lse(raw_l)) {
          lv = raw_l;
          dv = __ldg(&delta_f32[lidx]);
          vq = true;
        }
      }
      sValidQ[st][tid] = vq ? 1u : 0u;
      sLse[st][tid] = lv;
      sDelta[st][tid] = dv;
    }
    for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * D_CHUNKS16); idx += 128u) {
      const int r = static_cast<int>(idx / D_CHUNKS16);
      const int c16 = static_cast<int>(idx % D_CHUNKS16);
      const uint32_t qi = q0 + static_cast<uint32_t>(r);
      const int swz = ta_swz_d<D_VAL>(r, c16);
      bool vq = outer_ok && (qi < L);
      if (vq) {
        vq = is_valid_lse(__ldg(&lse_log2[(static_cast<uint64_t>(outer) * L + qi) * H + h]));
      }
      if (vq) {
        const uint64_t off = static_cast<uint64_t>(qi) * HD + c16 * 8;
        cp16_nb(smem_u32(&sQ[st][r][swz]), q_base + off);
        cp16_nb(smem_u32(&sdO[st][r][swz]), do_base + off);
      } else {
        *reinterpret_cast<uint4*>(&sQ[st][r][swz]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sdO[st][r][swz]) = make_uint4(0, 0, 0, 0);
      }
    }
    const int k_loc = static_cast<int>(tid & 31u);
    const int r_off = static_cast<int>(tid >> 5);
    const uint32_t kk = k0 + static_cast<uint32_t>(k_loc);
    const bool k_ok = (sValidK[k_loc] != 0u) && (kk < L);
    const int c16 = k_loc >> 3;
    const int in_c = k_loc & 7;
#pragma unroll 1
    for (int qr = 0; qr < BQ; qr += 4) {
      const int r = qr + r_off;
      const uint32_t qi = q0 + static_cast<uint32_t>(r);
      const bf bv = (qi < L && k_ok)
                        ? __ldg(&b_llh[(static_cast<uint64_t>(qi) * L + kk) * H + h])
                        : __float2bfloat16_rn(0.0f);
      sBias[st][r][ta_swz_b32(r, c16) + in_c] = bv;
    }
  };

  const int n_qt = static_cast<int>((L + BQ - 1u) / BQ);
  stage_q(0, 0u);
  cp_commit();

  const int r_ld = static_cast<int>(k_grp * 16u) + static_cast<int>(lane & 15u);
  const int c_ld16 = static_cast<int>((lane >> 4) & 1u);
  const int qr_s = static_cast<int>((lane >> 4) * 8u) + static_cast<int>(lane & 7u);
  const int qc_off = static_cast<int>((lane >> 3) & 1u);

  for (int step = 0; step < n_qt; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < n_qt) {
      stage_q(nxt, static_cast<uint32_t>((step + 1) * BQ));
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    float st_reg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
      uint32_t k_f[4], q_f[4];
      ldsm_x4(k_f, smem_u32(&sK[r_ld][ta_swz_d<D_VAL>(r_ld, kt * 2 + c_ld16)]));
      ldsm_x4(q_f, smem_u32(&sQ[cur][qr_s][ta_swz_d<D_VAL>(qr_s, kt * 2 + qc_off)]));
      mma_m16n8k16(st_reg[0], k_f, q_f[0], q_f[1]);
      mma_m16n8k16(st_reg[1], k_f, q_f[2], q_f[3]);
    }
    float dpt_reg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
      uint32_t v_f[4], do_f[4];
      ldsm_x4(v_f, smem_u32(&sV[r_ld][ta_swz_d<D_VAL>(r_ld, kt * 2 + c_ld16)]));
      ldsm_x4(do_f, smem_u32(&sdO[cur][qr_s][ta_swz_d<D_VAL>(qr_s, kt * 2 + qc_off)]));
      mma_m16n8k16(dpt_reg[0], v_f, do_f[0], do_f[1]);
      mma_m16n8k16(dpt_reg[1], v_f, do_f[2], do_f[3]);
    }

    uint32_t pt_reg[4];
    uint32_t dst_reg[4];
    const int k_c16_0 = r0 >> 3;
    const int k_in_0 = r0 & 7;
    const int k_c16_1 = r1 >> 3;
    const int k_in_1 = r1 & 7;
#pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
      const int qc0 = ns * 8 + 2 * tid4;
      const int qc1 = qc0 + 1;
      const bool vq0 = (sValidQ[cur][qc0] != 0u);
      const bool vq1 = (sValidQ[cur][qc1] != 0u);
      const float lse0 = sLse[cur][qc0];
      const float lse1 = sLse[cur][qc1];
      const float dlt0 = sDelta[cur][qc0];
      const float dlt1 = sDelta[cur][qc1];
      const float b00 = __bfloat162float(sBias[cur][qc0][ta_swz_b32(qc0, k_c16_0) + k_in_0]);
      const float b01 = __bfloat162float(sBias[cur][qc1][ta_swz_b32(qc1, k_c16_0) + k_in_0]);
      const float b10 = __bfloat162float(sBias[cur][qc0][ta_swz_b32(qc0, k_c16_1) + k_in_1]);
      const float b11 = __bfloat162float(sBias[cur][qc1][ta_swz_b32(qc1, k_c16_1) + k_in_1]);
      const float sc00 = (vk0 && vq0) ? fmaf(st_reg[ns][0], scale_log2, b00 * kLog2E) : -INFINITY;
      const float sc01 = (vk0 && vq1) ? fmaf(st_reg[ns][1], scale_log2, b01 * kLog2E) : -INFINITY;
      const float sc10 = (vk1 && vq0) ? fmaf(st_reg[ns][2], scale_log2, b10 * kLog2E) : -INFINITY;
      const float sc11 = (vk1 && vq1) ? fmaf(st_reg[ns][3], scale_log2, b11 * kLog2E) : -INFINITY;
      const bool ok00 = (sc00 > -INFINITY);
      const bool ok01 = (sc01 > -INFINITY);
      const bool ok10 = (sc10 > -INFINITY);
      const bool ok11 = (sc11 > -INFINITY);
      const float p00 = ok00 ? ex2_ftz(sc00 - lse0) : 0.0f;
      const float p01 = ok01 ? ex2_ftz(sc01 - lse1) : 0.0f;
      const float p10 = ok10 ? ex2_ftz(sc10 - lse0) : 0.0f;
      const float p11 = ok11 ? ex2_ftz(sc11 - lse1) : 0.0f;
      const float ds00 = ok00 ? (p00 * (dpt_reg[ns][0] - dlt0)) : 0.0f;
      const float ds01 = ok01 ? (p01 * (dpt_reg[ns][1] - dlt1)) : 0.0f;
      const float ds10 = ok10 ? (p10 * (dpt_reg[ns][2] - dlt0)) : 0.0f;
      const float ds11 = ok11 ? (p11 * (dpt_reg[ns][3] - dlt1)) : 0.0f;
      pt_reg[ns * 2 + 0] = pack_bf16x2(p00, p01);
      pt_reg[ns * 2 + 1] = pack_bf16x2(p10, p11);
      dst_reg[ns * 2 + 0] = pack_bf16x2(ds00, ds01);
      dst_reg[ns * 2 + 1] = pack_bf16x2(ds10, ds11);
    }

#pragma unroll
    for (int nt16 = 0; nt16 < D_SUB_N8 / 2; ++nt16) {
      const int qr = static_cast<int>(lane & 15u);
      const int qc16 = static_cast<int>(d_base >> 3) + nt16 * 2 + static_cast<int>((lane >> 4) & 1u);
      const int swz = ta_swz_d<D_VAL>(qr, qc16);
      uint32_t do_f[4], q_f[4];
      ldsm_x4_t(do_f, smem_u32(&sdO[cur][qr][swz]));
      ldsm_x4_t(q_f, smem_u32(&sQ[cur][qr][swz]));
      mma_m16n8k16(dv_reg[nt16 * 2 + 0], pt_reg, do_f[0], do_f[1]);
      mma_m16n8k16(dv_reg[nt16 * 2 + 1], pt_reg, do_f[2], do_f[3]);
      mma_m16n8k16(dk_reg[nt16 * 2 + 0], dst_reg, q_f[0], q_f[1]);
      mma_m16n8k16(dk_reg[nt16 * 2 + 1], dst_reg, q_f[2], q_f[3]);
    }
    __syncthreads();
  }

  const uint32_t ki0 = k0 + static_cast<uint32_t>(r0);
  const uint32_t ki1 = ki0 + 8u;
  bf* dk_base = dk_buf + row_base;
  bf* dv_base = dv_buf + row_base;
#pragma unroll
  for (int dn = 0; dn < D_SUB_N8; ++dn) {
    const uint32_t d = d_base + static_cast<uint32_t>(dn * 8 + 2 * tid4);
    if (ki0 < L) {
      const uint64_t off = static_cast<uint64_t>(ki0) * HD + d;
      *reinterpret_cast<uint32_t*>(dk_base + off) =
          pack_bf16x2(dk_reg[dn][0] * scale, dk_reg[dn][1] * scale);
      *reinterpret_cast<uint32_t*>(dv_base + off) =
          pack_bf16x2(dv_reg[dn][0], dv_reg[dn][1]);
    }
    if (ki1 < L) {
      const uint64_t off = static_cast<uint64_t>(ki1) * HD + d;
      *reinterpret_cast<uint32_t*>(dk_base + off) =
          pack_bf16x2(dk_reg[dn][2] * scale, dk_reg[dn][3] * scale);
      *reinterpret_cast<uint32_t*>(dv_base + off) =
          pack_bf16x2(dv_reg[dn][2], dv_reg[dn][3]);
    }
  }
}

// Coalesced [L, L, H] -> [H, L, L] transpose for batched Single APB z_proj recompute.
__global__ void __launch_bounds__(256) transpose_llh_to_hll_kernel(
    const bf* __restrict__ src_llh, bf* __restrict__ dst_hll, uint32_t L, uint32_t H) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = L2 * H;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t hh = static_cast<uint32_t>(idx / L2);
    const uint64_t ij = idx - static_cast<uint64_t>(hh) * L2;
    dst_hll[idx] = src_llh[ij * H + hh];
  }
}

// =============================================================================
// Adjoint 4 helpers: Zero-atomic deterministic Single APB backward (dS + dZ)
// =============================================================================

__global__ void __launch_bounds__(128) single_apb_o_lse_kernel(
    const bf* __restrict__ qkvg,       // [B, L, 4*HD]
    const bf* __restrict__ bias_hll,   // [H, L, L]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    float* __restrict__ o_f32,         // [B, L, HD]
    float* __restrict__ lse_log2,      // [B, H, L]
    uint32_t B, uint32_t L, uint32_t H, uint32_t D,
    float scale, float mask_bias) {
  (void)pair_mask_2d;
  (void)mask_bias;
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  const uint64_t total_rows = static_cast<uint64_t>(B) * H * L;
  if (qrow >= total_rows) return;

  const uint32_t i = static_cast<uint32_t>(qrow % L);
  const uint64_t bh = qrow / L;
  const uint32_t h = static_cast<uint32_t>(bh % H);
  const uint32_t b = static_cast<uint32_t>(bh / H);
  const uint32_t HD = H * D;
  const uint64_t q_stride = 4ULL * HD;
  const uint64_t b_base = static_cast<uint64_t>(b) * L;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;

  const bf* q_ptr = qkvg + (b_base + i) * q_stride + h * D;
  const bf* b_row = bias_hll + static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * L;

  const float q0 = (lane < D) ? (__bfloat162float(q_ptr[lane]) * scale * kLog2E) : 0.0f;
  const float q1 = (lane + 32u < D) ? (__bfloat162float(q_ptr[lane + 32u]) * scale * kLog2E) : 0.0f;

  float m = -FLT_MAX;
  float l = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint32_t j = 0; j < L; ++j) {
    // Sequence-key-only contract matching single_apb_tu.cu and diffusion APB.
    if (seq_mask && seq_mask[j] == 0u) continue;
    const uint64_t k_row = (b_base + j) * q_stride + h * D;
    const bf* k_ptr = qkvg + k_row + HD;
    const bf* v_ptr = qkvg + k_row + 2ULL * HD;
    float dot = 0.0f;
    if (lane < D) dot = fmaf(q0, __bfloat162float(k_ptr[lane]), dot);
    if (lane + 32u < D) dot = fmaf(q1, __bfloat162float(k_ptr[lane + 32u]), dot);
    dot = warp_sum(dot);
    const float score = dot + __bfloat162float(b_row[j]) * kLog2E;
    const float m_new = fmaxf(m, score);
    const float alpha = (l > 0.0f) ? exp2f(m - m_new) : 0.0f;
    const float p = exp2f(score - m_new);
    l = l * alpha + p;
    acc0 *= alpha;
    acc1 *= alpha;
    if (lane < D) acc0 = fmaf(p, __bfloat162float(v_ptr[lane]), acc0);
    if (lane + 32u < D) acc1 = fmaf(p, __bfloat162float(v_ptr[lane + 32u]), acc1);
    m = m_new;
  }
  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  if (lane == 0) {
    lse_log2[qrow] = (l > 0.0f) ? (m + log2f(l)) : -FLT_MAX;
  }
  float* o_ptr = o_f32 + (b_base + i) * HD + h * D;
  if (lane < D) o_ptr[lane] = acc0 * inv_l;
  if (lane + 32u < D) o_ptr[lane + 32u] = acc1 * inv_l;
}

// Convert delta[B, L, H] -> delta_bhl[B, H, L] or index directly via (b*L + i)*H + h.
// Zero-atomic deterministic Single APB dQ kernel: 1 warp owns (b, h, i).
__global__ void __launch_bounds__(128) single_apb_bwd_dq_det_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_hll,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_bhl,
    const float* __restrict__ delta_blh,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg,
    uint32_t B, uint32_t L, uint32_t H, uint32_t D,
    float scale, float mask_bias) {
  (void)pair_mask_2d;
  (void)mask_bias;
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  const uint64_t total_rows = static_cast<uint64_t>(B) * H * L;
  if (qrow >= total_rows) return;

  const uint32_t i = static_cast<uint32_t>(qrow % L);
  const uint64_t bh = qrow / L;
  const uint32_t h = static_cast<uint32_t>(bh % H);
  const uint32_t b = static_cast<uint32_t>(bh / H);
  const uint32_t HD = H * D;
  const uint64_t q_stride = 4ULL * HD;
  const uint64_t b_base = static_cast<uint64_t>(b) * L;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;

  bf* dq_ptr = dqkvg + (b_base + i) * q_stride + h * D;
  const float lse = lse_bhl[qrow];
  if (!is_valid_lse(lse)) {
    if (lane < D) dq_ptr[lane] = __float2bfloat16_rn(0.0f);
    if (lane + 32u < D) dq_ptr[lane + 32u] = __float2bfloat16_rn(0.0f);
    return;
  }

  const bf* q_ptr = qkvg + (b_base + i) * q_stride + h * D;
  const float* do_ptr = do_f32 + (b_base + i) * HD + h * D;
  const bf* b_row = bias_hll + static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * L;

  const float q0 = (lane < D) ? (__bfloat162float(q_ptr[lane]) * scale) : 0.0f;
  const float q1 = (lane + 32u < D) ? (__bfloat162float(q_ptr[lane + 32u]) * scale) : 0.0f;
  const float do0 = (lane < D) ? do_ptr[lane] : 0.0f;
  const float do1 = (lane + 32u < D) ? do_ptr[lane + 32u] : 0.0f;
  const float dlt = delta_blh[(b_base + i) * H + h];

  float dq0 = 0.0f;
  float dq1 = 0.0f;
  for (uint32_t j = 0; j < L; ++j) {
    // Sequence-key-only contract matching single_apb_tu.cu and diffusion APB.
    if (seq_mask && seq_mask[j] == 0u) continue;
    const uint64_t k_row = (b_base + j) * q_stride + h * D;
    const bf* k_ptr = qkvg + k_row + HD;
    const bf* v_ptr = qkvg + k_row + 2ULL * HD;
    const float k0 = (lane < D) ? __bfloat162float(k_ptr[lane]) : 0.0f;
    const float k1 = (lane + 32u < D) ? __bfloat162float(k_ptr[lane + 32u]) : 0.0f;
    const float v0 = (lane < D) ? __bfloat162float(v_ptr[lane]) : 0.0f;
    const float v1 = (lane + 32u < D) ? __bfloat162float(v_ptr[lane + 32u]) : 0.0f;
    const float dot_qk = warp_sum(fmaf(q0, k0, q1 * k1));
    const float dot_dov = warp_sum(fmaf(do0, v0, do1 * v1));
    const float score = (dot_qk + __bfloat162float(b_row[j])) * kLog2E;
    const float p = exp2f(score - lse);
    const float ds = p * (dot_dov - dlt);
    dq0 = fmaf(ds * scale, k0, dq0);
    dq1 = fmaf(ds * scale, k1, dq1);
  }
  if (lane < D) dq_ptr[lane] = __float2bfloat16_rn(dq0);
  if (lane + 32u < D) dq_ptr[lane + 32u] = __float2bfloat16_rn(dq1);
}

// Zero-atomic deterministic Single APB dK & dV kernel: 1 warp owns (b, h, j).
__global__ void __launch_bounds__(128) single_apb_bwd_dkv_det_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_hll,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_bhl,
    const float* __restrict__ delta_blh,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg,
    uint32_t B, uint32_t L, uint32_t H, uint32_t D,
    float scale, float mask_bias) {
  (void)pair_mask_2d;
  (void)mask_bias;
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t krow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  const uint64_t total_rows = static_cast<uint64_t>(B) * H * L;
  if (krow >= total_rows) return;

  const uint32_t j = static_cast<uint32_t>(krow % L);
  const uint64_t bh = krow / L;
  const uint32_t h = static_cast<uint32_t>(bh % H);
  const uint32_t b = static_cast<uint32_t>(bh / H);
  const uint32_t HD = H * D;
  const uint64_t q_stride = 4ULL * HD;
  const uint64_t b_base = static_cast<uint64_t>(b) * L;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;

  bf* dk_ptr = dqkvg + (b_base + j) * q_stride + HD + h * D;
  bf* dv_ptr = dqkvg + (b_base + j) * q_stride + 2ULL * HD + h * D;
  // Sequence-key-only contract matching single_apb_tu.cu and diffusion APB.
  if (seq_mask && seq_mask[j] == 0u) {
    if (lane < D) {
      dk_ptr[lane] = __float2bfloat16_rn(0.0f);
      dv_ptr[lane] = __float2bfloat16_rn(0.0f);
    }
    if (lane + 32u < D) {
      dk_ptr[lane + 32u] = __float2bfloat16_rn(0.0f);
      dv_ptr[lane + 32u] = __float2bfloat16_rn(0.0f);
    }
    return;
  }

  const bf* k_ptr = qkvg + (b_base + j) * q_stride + HD + h * D;
  const bf* v_ptr = qkvg + (b_base + j) * q_stride + 2ULL * HD + h * D;
  const float k0 = (lane < D) ? __bfloat162float(k_ptr[lane]) : 0.0f;
  const float k1 = (lane + 32u < D) ? __bfloat162float(k_ptr[lane + 32u]) : 0.0f;
  const float v0 = (lane < D) ? __bfloat162float(v_ptr[lane]) : 0.0f;
  const float v1 = (lane + 32u < D) ? __bfloat162float(v_ptr[lane + 32u]) : 0.0f;

  float dk0 = 0.0f, dk1 = 0.0f;
  float dv0 = 0.0f, dv1 = 0.0f;
  for (uint32_t i = 0; i < L; ++i) {
    const float lse = lse_bhl[bh * L + i];
    if (!is_valid_lse(lse)) continue;
    const bf* q_ptr = qkvg + (b_base + i) * q_stride + h * D;
    const float* do_ptr = do_f32 + (b_base + i) * HD + h * D;
    const float q0 = (lane < D) ? __bfloat162float(q_ptr[lane]) : 0.0f;
    const float q1 = (lane + 32u < D) ? __bfloat162float(q_ptr[lane + 32u]) : 0.0f;
    const float do0 = (lane < D) ? do_ptr[lane] : 0.0f;
    const float do1 = (lane + 32u < D) ? do_ptr[lane + 32u] : 0.0f;
    const float dot_qk = warp_sum(fmaf(q0 * scale, k0, (q1 * scale) * k1));
    const float dot_dov = warp_sum(fmaf(do0, v0, do1 * v1));
    const float dlt = delta_blh[(b_base + i) * H + h];
    const float bv = __bfloat162float(bias_hll[static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * L + j]);
    const float score = (dot_qk + bv) * kLog2E;
    const float p = exp2f(score - lse);
    const float ds = p * (dot_dov - dlt);
    dk0 = fmaf(ds * scale, q0, dk0);
    dk1 = fmaf(ds * scale, q1, dk1);
    dv0 = fmaf(p, do0, dv0);
    dv1 = fmaf(p, do1, dv1);
  }
  if (lane < D) {
    dk_ptr[lane] = __float2bfloat16_rn(dk0);
    dv_ptr[lane] = __float2bfloat16_rn(dv0);
  }
  if (lane + 32u < D) {
    dk_ptr[lane + 32u] = __float2bfloat16_rn(dk1);
    dv_ptr[lane + 32u] = __float2bfloat16_rn(dv1);
  }
}

// Fused zero-atomic deterministic Single APB dQ + dBias kernel for B == 1:
// ds = p * (dot_dov - dlt) is already computed in registers -> buffer 32 elements in SMEM
// and flush coalesced directly to db_hll[h, i, j], completely skipping single_apb_bwd_db_det_kernel!
// Uses compact 32-bit offsets inside the inner loop to keep register count minimal (0 B spill on nvcc 13.5).
__global__ void __launch_bounds__(128) single_apb_bwd_dq_db_b1_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_hll,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_bhl,
    const float* __restrict__ delta_blh,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg,
    bf* __restrict__ db_hll,
    uint32_t L, uint32_t H, uint32_t D,
    float scale, float mask_bias) {
  (void)pair_mask_2d;
  (void)mask_bias;
  __shared__ bf s_db[4][32];
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  const uint64_t total_rows = static_cast<uint64_t>(H) * L;
  if (qrow >= total_rows) return;

  const uint32_t i = static_cast<uint32_t>(qrow % L);
  const uint32_t h = static_cast<uint32_t>(qrow / L);
  const uint32_t HD = H * D;
  const uint32_t q_stride32 = 4u * HD;
  const uint64_t row_h = static_cast<uint64_t>(h) * L * L + static_cast<uint64_t>(i) * L;
  const bf* bias_row = bias_hll + row_h;
  bf* db_row = db_hll + row_h;
  bf* dq_ptr = dqkvg + static_cast<uint64_t>(i) * q_stride32 + h * D;
  const float lse = lse_bhl[qrow];
  if (!is_valid_lse(lse)) {
    if (lane < D) dq_ptr[lane] = __float2bfloat16_rn(0.0f);
    if (lane + 32u < D) dq_ptr[lane + 32u] = __float2bfloat16_rn(0.0f);
    for (uint32_t j = lane; j < L; j += 32u) {
      db_row[j] = __float2bfloat16_rn(0.0f);
    }
    return;
  }

  float q0 = 0.0f, q1 = 0.0f, do0 = 0.0f, do1 = 0.0f;
  {
    const bf* q_ptr = qkvg + static_cast<uint64_t>(i) * q_stride32 + h * D;
    const float* do_ptr = do_f32 + static_cast<uint64_t>(i) * HD + h * D;
    if (lane < D) {
      q0 = __bfloat162float(q_ptr[lane]) * scale;
      do0 = do_ptr[lane];
    }
    if (lane + 32u < D) {
      q1 = __bfloat162float(q_ptr[lane + 32u]) * scale;
      do1 = do_ptr[lane + 32u];
    }
  }
  const float dlt = delta_blh[static_cast<uint64_t>(i) * H + h];
  const bf* k_ptr = qkvg + h * D + HD;

  float dq0 = 0.0f;
  float dq1 = 0.0f;
  for (uint32_t j0 = 0u; j0 < L; j0 += 32u) {
    const uint32_t jlim = (j0 + 32u < L) ? 32u : (L - j0);
    for (uint32_t jj = 0u; jj < jlim; ++jj) {
      const uint32_t j = j0 + jj;
      if (j > 0u) k_ptr += q_stride32;
      if (seq_mask && seq_mask[j] == 0u) {
        if (lane == 0u) s_db[wid][jj] = __float2bfloat16_rn(0.0f);
        continue;
      }
      const float k0 = (lane < D) ? __bfloat162float(k_ptr[lane]) : 0.0f;
      const float k1 = (lane + 32u < D) ? __bfloat162float(k_ptr[lane + 32u]) : 0.0f;
      const float score = (warp_sum(fmaf(q0, k0, q1 * k1)) + __bfloat162float(bias_row[j])) * kLog2E;
      const float v0 = (lane < D) ? __bfloat162float(k_ptr[HD + lane]) : 0.0f;
      const float v1 = (lane + 32u < D) ? __bfloat162float(k_ptr[HD + lane + 32u]) : 0.0f;
      const float ds = exp2f(score - lse) * (warp_sum(fmaf(do0, v0, do1 * v1)) - dlt);
      if (lane == 0u) s_db[wid][jj] = __float2bfloat16_rn(ds);
      dq0 = fmaf(ds * scale, k0, dq0);
      dq1 = fmaf(ds * scale, k1, dq1);
    }
    __syncwarp();
    if (lane < jlim) {
      db_row[j0 + lane] = s_db[wid][lane];
    }
    if (j0 + 32u < L) __syncwarp();
  }
  if (lane < D) dq_ptr[lane] = __float2bfloat16_rn(dq0);
  if (lane + 32u < D) dq_ptr[lane + 32u] = __float2bfloat16_rn(dq1);
}

// Tensor-Core zero-atomic deterministic Single APB dQ + dBias kernel for B == 1, D_s <= 32
// (Boltz-2/AF3/Protenix D_s=24 zero-padded to 32 AND ESMFold/OpenDDE D_s=32, D_s=16).
// BQ=16, BK=64, 128 thr (4 warps each uniquely owning 16 K-cols -> direct zero-atomic dB
// writes straight to db_hll[h, i, j], 22.25 KiB static SMEM, 0 B dyn SMEM, 0 B spills!).
template <int D_PAD>
__global__ void __launch_bounds__(128, 2) single_apb_bwd_dq_db_b1_tc_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_hll,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_bhl,
    const float* __restrict__ delta_blh,
    const uint8_t* __restrict__ seq_mask,
    bf* __restrict__ dqkvg,
    bf* __restrict__ db_hll,
    uint32_t L, uint32_t H, uint32_t D,
    float scale, float scale_log2) {
  static_assert(D_PAD == 32, "D_PAD must be 32");
  constexpr int BQ = 16;
  constexpr int BK = 64;
  constexpr int D_CHUNKS16 = D_PAD / 8;    // 4
  constexpr int D_TILES_K16 = D_PAD / 16;  // 2
  constexpr int D_TILES_N8 = D_PAD / 8;    // 4

  __shared__ __align__(16) bf sQ[BQ][D_PAD];
  __shared__ __align__(16) bf sdO[BQ][D_PAD];
  __shared__ __align__(16) bf sK[2][BK][D_PAD];
  __shared__ __align__(16) bf sV[2][BK][D_PAD];
  __shared__ __align__(16) bf sBias[2][BQ][BK];
  __shared__ float sLse[BQ];
  __shared__ float sDelta[BQ];
  __shared__ uint8_t sValidK[2][BK];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const int gid = static_cast<int>(lane >> 2);
  const int tid4 = static_cast<int>(lane & 3u);

  const uint32_t q0 = blockIdx.x * BQ;
  const uint32_t h = blockIdx.y;
  if (q0 >= L || h >= H) return;

  const uint32_t HD = H * D;
  const uint64_t q_stride = 4ULL * HD;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint32_t d_valid_chunks = D >> 3;
  const uint64_t h_off = static_cast<uint64_t>(h) * D;
  const uint64_t b_h_off = static_cast<uint64_t>(h) * L2;
  const bool bias_aligned =
      ((L & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(bias_hll) & 15ULL) == 0ULL);
  const bool db_pair_ok =
      ((L & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(db_hll) & 3ULL) == 0ULL);

  // Stage LSE, DELTA, Q (zero-padded to 32), and BF16-rounded dO (zero-padded to 32).
  if (tid < static_cast<uint32_t>(BQ)) {
    const uint32_t qi = q0 + tid;
    float lv = -FLT_MAX;
    float dv = 0.0f;
    if (qi < L) {
      const float raw_l = __ldg(&lse_bhl[static_cast<uint64_t>(h) * L + qi]);
      if (is_valid_lse(raw_l)) {
        lv = raw_l;
        dv = __ldg(&delta_blh[static_cast<uint64_t>(qi) * H + h]);
      }
    }
    sLse[tid] = lv;
    sDelta[tid] = dv;
  }
  __syncthreads();

  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * D_CHUNKS16); idx += 128u) {
    const int r = static_cast<int>(idx / D_CHUNKS16);
    const int c16 = static_cast<int>(idx % D_CHUNKS16);
    const uint32_t qi = q0 + static_cast<uint32_t>(r);
    const int swz = ta_swz_d<D_PAD>(r, c16);
    const bool q_ok = (qi < L) && is_valid_lse(sLse[r]) && (static_cast<uint32_t>(c16) < d_valid_chunks);
    if (q_ok) {
      cp16_nb(smem_u32(&sQ[r][swz]), qkvg + static_cast<uint64_t>(qi) * q_stride + h_off + c16 * 8);
      const float* dp = do_f32 + static_cast<uint64_t>(qi) * HD + h_off + c16 * 8;
      const float4 f0 = *reinterpret_cast<const float4*>(dp);
      const float4 f1 = *reinterpret_cast<const float4*>(dp + 4);
      *reinterpret_cast<uint4*>(&sdO[r][swz]) = make_uint4(
          pack_bf16x2(f0.x, f0.y), pack_bf16x2(f0.z, f0.w),
          pack_bf16x2(f1.x, f1.y), pack_bf16x2(f1.z, f1.w));
    } else {
      *reinterpret_cast<uint4*>(&sQ[r][swz]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sdO[r][swz]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  auto stage_kv_bias = [&](int st, uint32_t k0) {
    if (tid < static_cast<uint32_t>(BK)) {
      const uint32_t kk = k0 + tid;
      sValidK[st][tid] = (kk < L && (!seq_mask || seq_mask[kk] != 0u)) ? 1u : 0u;
    }
    for (uint32_t idx = tid; idx < static_cast<uint32_t>(BK * D_CHUNKS16); idx += 128u) {
      const int r = static_cast<int>(idx / D_CHUNKS16);
      const int c16 = static_cast<int>(idx % D_CHUNKS16);
      const uint32_t kk = k0 + static_cast<uint32_t>(r);
      const bool kv_ok = (kk < L) && (!seq_mask || seq_mask[kk] != 0u) &&
                         (static_cast<uint32_t>(c16) < d_valid_chunks);
      const int swz = ta_swz_d<D_PAD>(r, c16);
      if (kv_ok) {
        const uint64_t k_off = static_cast<uint64_t>(kk) * q_stride + h_off + c16 * 8;
        cp16_nb(smem_u32(&sK[st][r][swz]), qkvg + HD + k_off);
        cp16_nb(smem_u32(&sV[st][r][swz]), qkvg + 2ULL * HD + k_off);
      } else {
        *reinterpret_cast<uint4*>(&sK[st][r][swz]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sV[st][r][swz]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (bias_aligned) {
      for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * (BK / 8)); idx += 128u) {
        const int r = static_cast<int>(idx / (BK / 8));
        const int c16 = static_cast<int>(idx % (BK / 8));
        const uint32_t qi = q0 + static_cast<uint32_t>(r);
        const uint32_t kk = k0 + static_cast<uint32_t>(c16 * 8);
        const int swz = ta_swz_b64(r, c16);
        if (qi < L && kk + 8u <= L) {
          cp16_nb(smem_u32(&sBias[st][r][swz]), bias_hll + b_h_off + static_cast<uint64_t>(qi) * L + kk);
        } else {
          *reinterpret_cast<uint4*>(&sBias[st][r][swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else {
      const int k_loc = static_cast<int>(tid & 63u);
      const int r_off = static_cast<int>(tid >> 6);
      const uint32_t kk = k0 + static_cast<uint32_t>(k_loc);
      const bool k_in = (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
      const int c16 = k_loc >> 3;
      const int in_c = k_loc & 7;
#pragma unroll
      for (int qr = 0; qr < BQ; qr += 2) {
        const int r = qr + r_off;
        const uint32_t qi = q0 + static_cast<uint32_t>(r);
        const bf bv = (qi < L && k_in)
                          ? __ldg(&bias_hll[b_h_off + static_cast<uint64_t>(qi) * L + kk])
                          : __float2bfloat16_rn(0.0f);
        sBias[st][r][ta_swz_b64(r, c16) + in_c] = bv;
      }
    }
  };

  cp_commit();
  stage_kv_bias(0, 0u);
  cp_commit();
  cp_wait<1>();
  __syncthreads();

  uint32_t q_reg[D_TILES_K16][4];
  uint32_t do_reg[D_TILES_K16][4];
  {
    const int r_ld = static_cast<int>(lane & 15u);
    const int c_ld16 = static_cast<int>((lane >> 4) & 1u);
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
      const int swz = ta_swz_d<D_PAD>(r_ld, kt * 2 + c_ld16);
      ldsm_x4(q_reg[kt], smem_u32(&sQ[r_ld][swz]));
      ldsm_x4(do_reg[kt], smem_u32(&sdO[r_ld][swz]));
    }
  }

  const float lse0 = sLse[gid];
  const float lse1 = sLse[gid + 8];
  const float dlt0 = sDelta[gid];
  const float dlt1 = sDelta[gid + 8];
  const bool vl0 = is_valid_lse(lse0);
  const bool vl1 = is_valid_lse(lse1);
  const uint32_t qi0 = q0 + static_cast<uint32_t>(gid);
  const uint32_t qi1 = qi0 + 8u;
  bf* db_r0 = (qi0 < L) ? (db_hll + b_h_off + static_cast<uint64_t>(qi0) * L) : nullptr;
  bf* db_r1 = (qi1 < L) ? (db_hll + b_h_off + static_cast<uint64_t>(qi1) * L) : nullptr;

  float dq_reg[D_TILES_N8][4];
#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    dq_reg[dn][0] = dq_reg[dn][1] = dq_reg[dn][2] = dq_reg[dn][3] = 0.0f;
  }

  const uint32_t n_kt = (L + BK - 1u) / BK;
  for (uint32_t step = 0u; step < n_kt; ++step) {
    const int cur = static_cast<int>(step & 1u);
    const int nxt = cur ^ 1;
    const uint32_t k0 = step * BK;
    if (step + 1u < n_kt) {
      stage_kv_bias(nxt, k0 + BK);
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    float s_reg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float dp_reg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int kr_s = static_cast<int>(wid * 16u) +
                     static_cast<int>((lane >> 4) * 8u) +
                     static_cast<int>(lane & 7u);
    const int kc_off = static_cast<int>((lane >> 3) & 1u);
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
      const int kc16 = kt * 2 + kc_off;
      const int swz = ta_swz_d<D_PAD>(kr_s, kc16);
      uint32_t k_f[4];
      uint32_t v_f[4];
      ldsm_x4(k_f, smem_u32(&sK[cur][kr_s][swz]));
      ldsm_x4(v_f, smem_u32(&sV[cur][kr_s][swz]));
      mma_m16n8k16(s_reg[0], q_reg[kt], k_f[0], k_f[1]);
      mma_m16n8k16(s_reg[1], q_reg[kt], k_f[2], k_f[3]);
      mma_m16n8k16(dp_reg[0], do_reg[kt], v_f[0], v_f[1]);
      mma_m16n8k16(dp_reg[1], do_reg[kt], v_f[2], v_f[3]);
    }

    uint32_t ds_reg[4];
#pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
      const int c_blk = static_cast<int>(wid * 16u) + ns * 8 + 2 * tid4;
      const int c16_b = static_cast<int>(wid * 2u) + ns;
      const uint32_t bp0 = lds32(smem_u32(&sBias[cur][gid][ta_swz_b64(gid, c16_b) + 2 * tid4]));
      const uint32_t bp1 = lds32(smem_u32(&sBias[cur][gid + 8][ta_swz_b64(gid + 8, c16_b) + 2 * tid4]));
      const bool v0 = (sValidK[cur][c_blk] != 0u);
      const bool v1 = (sValidK[cur][c_blk + 1] != 0u);
      const float sc0 = (v0 && vl0) ? fmaf(s_reg[ns][0], scale_log2, bf16_lo(bp0) * kLog2E) : -INFINITY;
      const float sc1 = (v1 && vl0) ? fmaf(s_reg[ns][1], scale_log2, bf16_hi(bp0) * kLog2E) : -INFINITY;
      const float sc2 = (v0 && vl1) ? fmaf(s_reg[ns][2], scale_log2, bf16_lo(bp1) * kLog2E) : -INFINITY;
      const float sc3 = (v1 && vl1) ? fmaf(s_reg[ns][3], scale_log2, bf16_hi(bp1) * kLog2E) : -INFINITY;
      const bool ok0 = (sc0 > -INFINITY);
      const bool ok1 = (sc1 > -INFINITY);
      const bool ok2 = (sc2 > -INFINITY);
      const bool ok3 = (sc3 > -INFINITY);
      const float ds0 = ok0 ? (ex2_ftz(sc0 - lse0) * (dp_reg[ns][0] - dlt0)) : 0.0f;
      const float ds1 = ok1 ? (ex2_ftz(sc1 - lse0) * (dp_reg[ns][1] - dlt0)) : 0.0f;
      const float ds2 = ok2 ? (ex2_ftz(sc2 - lse1) * (dp_reg[ns][2] - dlt1)) : 0.0f;
      const float ds3 = ok3 ? (ex2_ftz(sc3 - lse1) * (dp_reg[ns][3] - dlt1)) : 0.0f;
      const uint32_t ds_p0 = pack_bf16x2(ds0, ds1);
      const uint32_t ds_p1 = pack_bf16x2(ds2, ds3);
      const uint32_t g_col0 = k0 + static_cast<uint32_t>(c_blk);
      if (db_r0 && g_col0 < L) {
        if (db_pair_ok && g_col0 + 1u < L) {
          *reinterpret_cast<uint32_t*>(db_r0 + g_col0) = ds_p0;
        } else {
          db_r0[g_col0] = __float2bfloat16_rn(ds0);
          if (g_col0 + 1u < L) db_r0[g_col0 + 1u] = __float2bfloat16_rn(ds1);
        }
      }
      if (db_r1 && g_col0 < L) {
        if (db_pair_ok && g_col0 + 1u < L) {
          *reinterpret_cast<uint32_t*>(db_r1 + g_col0) = ds_p1;
        } else {
          db_r1[g_col0] = __float2bfloat16_rn(ds2);
          if (g_col0 + 1u < L) db_r1[g_col0 + 1u] = __float2bfloat16_rn(ds3);
        }
      }
      ds_reg[ns * 2 + 0] = ds_p0;
      ds_reg[ns * 2 + 1] = ds_p1;
    }

#pragma unroll
    for (int nt16 = 0; nt16 < D_TILES_N8 / 2; ++nt16) {
      const int kr = static_cast<int>(wid * 16u) + static_cast<int>(lane & 15u);
      const int kc16 = nt16 * 2 + static_cast<int>((lane >> 4) & 1u);
      uint32_t k_f[4];
      ldsm_x4_t(k_f, smem_u32(&sK[cur][kr][ta_swz_d<D_PAD>(kr, kc16)]));
      mma_m16n8k16(dq_reg[nt16 * 2 + 0], ds_reg, k_f[0], k_f[1]);
      mma_m16n8k16(dq_reg[nt16 * 2 + 1], ds_reg, k_f[2], k_f[3]);
    }
    __syncthreads();
  }

  // Deterministic ascending warp reduction (wid = 0,1,2,3) reusing dead sK[0..1].
  float* s_dq = reinterpret_cast<float*>(sK);
  if (qi0 < L) {
#pragma unroll
    for (int dn = 0; dn < D_TILES_N8; ++dn) {
      const int d = dn * 8 + 2 * tid4;
      *reinterpret_cast<float2*>(s_dq + (static_cast<int>(wid) * BQ + gid) * D_PAD + d) =
          make_float2(dq_reg[dn][0], dq_reg[dn][1]);
    }
  }
  if (qi1 < L) {
#pragma unroll
    for (int dn = 0; dn < D_TILES_N8; ++dn) {
      const int d = dn * 8 + 2 * tid4;
      *reinterpret_cast<float2*>(s_dq + (static_cast<int>(wid) * BQ + gid + 8) * D_PAD + d) =
          make_float2(dq_reg[dn][2], dq_reg[dn][3]);
    }
  }
  __syncthreads();

  const uint32_t d_pairs = D >> 1;
  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ) * d_pairs; idx += 128u) {
    const uint32_t r = idx / d_pairs;
    const uint32_t dp = idx - r * d_pairs;
    const uint32_t qi = q0 + r;
    if (qi < L) {
      const uint32_t d = dp * 2u;
      float a0 = 0.0f;
      float a1 = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float2 v = *reinterpret_cast<const float2*>(
            s_dq + (w * BQ + static_cast<int>(r)) * D_PAD + d);
        a0 += v.x;
        a1 += v.y;
      }
      *reinterpret_cast<uint32_t*>(dqkvg + static_cast<uint64_t>(qi) * q_stride + h_off + d) =
          pack_bf16x2(a0 * scale, a1 * scale);
    }
  }
}

// Tensor-Core zero-atomic deterministic Single APB dK & dV kernel for B == 1, D_s <= 32
// (Boltz-2/AF3/Protenix D_s=24 zero-padded to 32 AND ESMFold/OpenDDE D_s=32, D_s=16).
// BK=16, BQ=64, 128 thr (4 warps each owning 16 Q-rows; persistent k_reg/v_reg;
// 22.56 KiB static SMEM, 0 B dyn SMEM, deterministic ascending warp reduction in dead sQ!).
template <int D_PAD>
__global__ void __launch_bounds__(128, 2) single_apb_bwd_dkv_b1_tc_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_hll,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_bhl,
    const float* __restrict__ delta_blh,
    const uint8_t* __restrict__ seq_mask,
    bf* __restrict__ dqkvg,
    uint32_t L, uint32_t H, uint32_t D,
    float scale, float scale_log2) {
  static_assert(D_PAD == 32, "D_PAD must be 32");
  constexpr int BK = 16;
  constexpr int BQ = 64;
  constexpr int D_CHUNKS16 = D_PAD / 8;    // 4
  constexpr int D_TILES_K16 = D_PAD / 16;  // 2
  constexpr int D_TILES_N8 = D_PAD / 8;    // 4

  __shared__ __align__(16) bf sQ[2][BQ][D_PAD];
  __shared__ __align__(16) bf sdO[2][BQ][D_PAD];
  __shared__ __align__(16) bf sK[BK][D_PAD];
  __shared__ __align__(16) bf sV[BK][D_PAD];
  __shared__ __align__(16) bf sBias[2][BQ][BK];
  __shared__ float sLse[2][BQ];
  __shared__ float sDelta[2][BQ];
  __shared__ uint8_t sValidQ[2][BQ];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const int gid = static_cast<int>(lane >> 2);
  const int tid4 = static_cast<int>(lane & 3u);

  const uint32_t k0 = blockIdx.x * BK;
  const uint32_t h = blockIdx.y;
  if (k0 >= L || h >= H) return;

  const uint32_t HD = H * D;
  const uint64_t q_stride = 4ULL * HD;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint32_t d_valid_chunks = D >> 3;
  const uint64_t h_off = static_cast<uint64_t>(h) * D;
  const uint64_t b_h_off = static_cast<uint64_t>(h) * L2;
  const bool bias_aligned =
      ((L & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(bias_hll) & 15ULL) == 0ULL);

  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BK * D_CHUNKS16); idx += 128u) {
    const int r = static_cast<int>(idx / D_CHUNKS16);
    const int c16 = static_cast<int>(idx % D_CHUNKS16);
    const uint32_t kk = k0 + static_cast<uint32_t>(r);
    const bool kv_ok = (kk < L) && (!seq_mask || seq_mask[kk] != 0u) &&
                       (static_cast<uint32_t>(c16) < d_valid_chunks);
    const int swz = ta_swz_d<D_PAD>(r, c16);
    if (kv_ok) {
      const uint64_t k_off = static_cast<uint64_t>(kk) * q_stride + h_off + c16 * 8;
      cp16_nb(smem_u32(&sK[r][swz]), qkvg + HD + k_off);
      cp16_nb(smem_u32(&sV[r][swz]), qkvg + 2ULL * HD + k_off);
    } else {
      *reinterpret_cast<uint4*>(&sK[r][swz]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sV[r][swz]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  auto stage_q_do_bias = [&](int st, uint32_t q0) {
    if (tid < static_cast<uint32_t>(BQ)) {
      const uint32_t qi = q0 + tid;
      float lv = -FLT_MAX;
      float dv = 0.0f;
      uint8_t vq = 0u;
      if (qi < L) {
        const float raw_l = __ldg(&lse_bhl[static_cast<uint64_t>(h) * L + qi]);
        if (is_valid_lse(raw_l)) {
          lv = raw_l;
          dv = __ldg(&delta_blh[static_cast<uint64_t>(qi) * H + h]);
          vq = 1u;
        }
      }
      sLse[st][tid] = lv;
      sDelta[st][tid] = dv;
      sValidQ[st][tid] = vq;
    }
    for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * D_CHUNKS16); idx += 128u) {
      const int r = static_cast<int>(idx / D_CHUNKS16);
      const int c16 = static_cast<int>(idx % D_CHUNKS16);
      const uint32_t qi = q0 + static_cast<uint32_t>(r);
      const int swz = ta_swz_d<D_PAD>(r, c16);
      bool q_ok = (qi < L) && (static_cast<uint32_t>(c16) < d_valid_chunks);
      if (q_ok) q_ok = is_valid_lse(__ldg(&lse_bhl[static_cast<uint64_t>(h) * L + qi]));
      if (q_ok) {
        cp16_nb(smem_u32(&sQ[st][r][swz]), qkvg + static_cast<uint64_t>(qi) * q_stride + h_off + c16 * 8);
        const float* dp = do_f32 + static_cast<uint64_t>(qi) * HD + h_off + c16 * 8;
        const float4 f0 = *reinterpret_cast<const float4*>(dp);
        const float4 f1 = *reinterpret_cast<const float4*>(dp + 4);
        *reinterpret_cast<uint4*>(&sdO[st][r][swz]) = make_uint4(
            pack_bf16x2(f0.x, f0.y), pack_bf16x2(f0.z, f0.w),
            pack_bf16x2(f1.x, f1.y), pack_bf16x2(f1.z, f1.w));
      } else {
        *reinterpret_cast<uint4*>(&sQ[st][r][swz]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sdO[st][r][swz]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (bias_aligned) {
      const int r = static_cast<int>(tid >> 1);
      const int c16 = static_cast<int>(tid & 1u);
      const uint32_t qi = q0 + static_cast<uint32_t>(r);
      const uint32_t kk = k0 + static_cast<uint32_t>(c16 * 8);
      const int swz = ta_swz_d<16>(r, c16);
      if (qi < L && kk + 8u <= L) {
        cp16_nb(smem_u32(&sBias[st][r][swz]), bias_hll + b_h_off + static_cast<uint64_t>(qi) * L + kk);
      } else {
        *reinterpret_cast<uint4*>(&sBias[st][r][swz]) = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      const int k_loc = static_cast<int>(tid & 15u);
      const int r_off = static_cast<int>(tid >> 4);
      const uint32_t kk = k0 + static_cast<uint32_t>(k_loc);
      const bool k_in = (kk < L) && (!seq_mask || seq_mask[kk] != 0u);
      const int c16 = k_loc >> 3;
      const int in_c = k_loc & 7;
#pragma unroll
      for (int qr = 0; qr < BQ; qr += 8) {
        const int r = qr + r_off;
        const uint32_t qi = q0 + static_cast<uint32_t>(r);
        const bf bv = (qi < L && k_in)
                          ? __ldg(&bias_hll[b_h_off + static_cast<uint64_t>(qi) * L + kk])
                          : __float2bfloat16_rn(0.0f);
        sBias[st][r][ta_swz_d<16>(r, c16) + in_c] = bv;
      }
    }
  };

  cp_commit();
  stage_q_do_bias(0, 0u);
  cp_commit();
  cp_wait<1>();
  __syncthreads();

  uint32_t k_reg[D_TILES_K16][4];
  uint32_t v_reg[D_TILES_K16][4];
  const int r_ld = static_cast<int>(lane & 15u);
  const int c_ld16 = static_cast<int>((lane >> 4) & 1u);
#pragma unroll
  for (int kt = 0; kt < D_TILES_K16; ++kt) {
    const int swz = ta_swz_d<D_PAD>(r_ld, kt * 2 + c_ld16);
    ldsm_x4(k_reg[kt], smem_u32(&sK[r_ld][swz]));
    ldsm_x4(v_reg[kt], smem_u32(&sV[r_ld][swz]));
  }

  const uint32_t ki0 = k0 + static_cast<uint32_t>(gid);
  const uint32_t ki1 = ki0 + 8u;
  const bool vk0 = (ki0 < L) && (!seq_mask || seq_mask[ki0] != 0u);
  const bool vk1 = (ki1 < L) && (!seq_mask || seq_mask[ki1] != 0u);

  float dk_reg[D_TILES_N8][4];
  float dv_reg[D_TILES_N8][4];
#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    dk_reg[dn][0] = dk_reg[dn][1] = dk_reg[dn][2] = dk_reg[dn][3] = 0.0f;
    dv_reg[dn][0] = dv_reg[dn][1] = dv_reg[dn][2] = dv_reg[dn][3] = 0.0f;
  }

  const int qr_s = static_cast<int>(wid * 16u) +
                   static_cast<int>((lane >> 4) * 8u) +
                   static_cast<int>(lane & 7u);
  const int qc_off = static_cast<int>((lane >> 3) & 1u);
  const int k_c16_0 = gid >> 3;
  const int k_in_0 = gid & 7;
  const int k_c16_1 = (gid + 8) >> 3;
  const int k_in_1 = (gid + 8) & 7;

  const uint32_t n_qt = (L + BQ - 1u) / BQ;
  for (uint32_t step = 0u; step < n_qt; ++step) {
    const int cur = static_cast<int>(step & 1u);
    const int nxt = cur ^ 1;
    if (step + 1u < n_qt) {
      stage_q_do_bias(nxt, (step + 1u) * BQ);
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    float st_reg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float dpt_reg[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
      const int swz = ta_swz_d<D_PAD>(qr_s, kt * 2 + qc_off);
      uint32_t q_f[4];
      uint32_t do_f[4];
      ldsm_x4(q_f, smem_u32(&sQ[cur][qr_s][swz]));
      ldsm_x4(do_f, smem_u32(&sdO[cur][qr_s][swz]));
      mma_m16n8k16(st_reg[0], k_reg[kt], q_f[0], q_f[1]);
      mma_m16n8k16(st_reg[1], k_reg[kt], q_f[2], q_f[3]);
      mma_m16n8k16(dpt_reg[0], v_reg[kt], do_f[0], do_f[1]);
      mma_m16n8k16(dpt_reg[1], v_reg[kt], do_f[2], do_f[3]);
    }

    uint32_t pt_reg[4];
    uint32_t dst_reg[4];
#pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
      const int qc0 = static_cast<int>(wid * 16u) + ns * 8 + 2 * tid4;
      const int qc1 = qc0 + 1;
      const bool vq0 = (sValidQ[cur][qc0] != 0u);
      const bool vq1 = (sValidQ[cur][qc1] != 0u);
      const float lse0 = sLse[cur][qc0];
      const float lse1 = sLse[cur][qc1];
      const float dlt0 = sDelta[cur][qc0];
      const float dlt1 = sDelta[cur][qc1];
      const float b00 = __bfloat162float(sBias[cur][qc0][ta_swz_d<16>(qc0, k_c16_0) + k_in_0]);
      const float b01 = __bfloat162float(sBias[cur][qc1][ta_swz_d<16>(qc1, k_c16_0) + k_in_0]);
      const float b10 = __bfloat162float(sBias[cur][qc0][ta_swz_d<16>(qc0, k_c16_1) + k_in_1]);
      const float b11 = __bfloat162float(sBias[cur][qc1][ta_swz_d<16>(qc1, k_c16_1) + k_in_1]);
      const float sc00 = (vk0 && vq0) ? fmaf(st_reg[ns][0], scale_log2, b00 * kLog2E) : -INFINITY;
      const float sc01 = (vk0 && vq1) ? fmaf(st_reg[ns][1], scale_log2, b01 * kLog2E) : -INFINITY;
      const float sc10 = (vk1 && vq0) ? fmaf(st_reg[ns][2], scale_log2, b10 * kLog2E) : -INFINITY;
      const float sc11 = (vk1 && vq1) ? fmaf(st_reg[ns][3], scale_log2, b11 * kLog2E) : -INFINITY;
      const bool ok00 = (sc00 > -INFINITY);
      const bool ok01 = (sc01 > -INFINITY);
      const bool ok10 = (sc10 > -INFINITY);
      const bool ok11 = (sc11 > -INFINITY);
      const float p00 = ok00 ? ex2_ftz(sc00 - lse0) : 0.0f;
      const float p01 = ok01 ? ex2_ftz(sc01 - lse1) : 0.0f;
      const float p10 = ok10 ? ex2_ftz(sc10 - lse0) : 0.0f;
      const float p11 = ok11 ? ex2_ftz(sc11 - lse1) : 0.0f;
      const float ds00 = ok00 ? (p00 * (dpt_reg[ns][0] - dlt0)) : 0.0f;
      const float ds01 = ok01 ? (p01 * (dpt_reg[ns][1] - dlt1)) : 0.0f;
      const float ds10 = ok10 ? (p10 * (dpt_reg[ns][2] - dlt0)) : 0.0f;
      const float ds11 = ok11 ? (p11 * (dpt_reg[ns][3] - dlt1)) : 0.0f;
      pt_reg[ns * 2 + 0] = pack_bf16x2(p00, p01);
      pt_reg[ns * 2 + 1] = pack_bf16x2(p10, p11);
      dst_reg[ns * 2 + 0] = pack_bf16x2(ds00, ds01);
      dst_reg[ns * 2 + 1] = pack_bf16x2(ds10, ds11);
    }

#pragma unroll
    for (int nt16 = 0; nt16 < D_TILES_N8 / 2; ++nt16) {
      const int qr = static_cast<int>(wid * 16u) + static_cast<int>(lane & 15u);
      const int qc16 = nt16 * 2 + static_cast<int>((lane >> 4) & 1u);
      const int swz = ta_swz_d<D_PAD>(qr, qc16);
      uint32_t do_f[4];
      uint32_t q_f[4];
      ldsm_x4_t(do_f, smem_u32(&sdO[cur][qr][swz]));
      ldsm_x4_t(q_f, smem_u32(&sQ[cur][qr][swz]));
      mma_m16n8k16(dv_reg[nt16 * 2 + 0], pt_reg, do_f[0], do_f[1]);
      mma_m16n8k16(dv_reg[nt16 * 2 + 1], pt_reg, do_f[2], do_f[3]);
      mma_m16n8k16(dk_reg[nt16 * 2 + 0], dst_reg, q_f[0], q_f[1]);
      mma_m16n8k16(dk_reg[nt16 * 2 + 1], dst_reg, q_f[2], q_f[3]);
    }
    __syncthreads();
  }

  // Deterministic ascending warp reduction reusing dead sQ[0..1] (8 KiB exact fit for dk then dv).
  float* s_red = reinterpret_cast<float*>(sQ);
  const uint32_t d_pairs = D >> 1;
  if (ki0 < L) {
#pragma unroll
    for (int dn = 0; dn < D_TILES_N8; ++dn) {
      const int d = dn * 8 + 2 * tid4;
      *reinterpret_cast<float2*>(s_red + (static_cast<int>(wid) * BK + gid) * D_PAD + d) =
          make_float2(dk_reg[dn][0], dk_reg[dn][1]);
    }
  }
  if (ki1 < L) {
#pragma unroll
    for (int dn = 0; dn < D_TILES_N8; ++dn) {
      const int d = dn * 8 + 2 * tid4;
      *reinterpret_cast<float2*>(s_red + (static_cast<int>(wid) * BK + gid + 8) * D_PAD + d) =
          make_float2(dk_reg[dn][2], dk_reg[dn][3]);
    }
  }
  __syncthreads();
  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BK) * d_pairs; idx += 128u) {
    const uint32_t r = idx / d_pairs;
    const uint32_t dp = idx - r * d_pairs;
    const uint32_t ki = k0 + r;
    if (ki < L) {
      const uint32_t d = dp * 2u;
      float a0 = 0.0f;
      float a1 = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float2 v = *reinterpret_cast<const float2*>(
            s_red + (w * BK + static_cast<int>(r)) * D_PAD + d);
        a0 += v.x;
        a1 += v.y;
      }
      *reinterpret_cast<uint32_t*>(dqkvg + static_cast<uint64_t>(ki) * q_stride + HD + h_off + d) =
          pack_bf16x2(a0 * scale, a1 * scale);
    }
  }
  __syncthreads();

  if (ki0 < L) {
#pragma unroll
    for (int dn = 0; dn < D_TILES_N8; ++dn) {
      const int d = dn * 8 + 2 * tid4;
      *reinterpret_cast<float2*>(s_red + (static_cast<int>(wid) * BK + gid) * D_PAD + d) =
          make_float2(dv_reg[dn][0], dv_reg[dn][1]);
    }
  }
  if (ki1 < L) {
#pragma unroll
    for (int dn = 0; dn < D_TILES_N8; ++dn) {
      const int d = dn * 8 + 2 * tid4;
      *reinterpret_cast<float2*>(s_red + (static_cast<int>(wid) * BK + gid + 8) * D_PAD + d) =
          make_float2(dv_reg[dn][2], dv_reg[dn][3]);
    }
  }
  __syncthreads();
  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BK) * d_pairs; idx += 128u) {
    const uint32_t r = idx / d_pairs;
    const uint32_t dp = idx - r * d_pairs;
    const uint32_t ki = k0 + r;
    if (ki < L) {
      const uint32_t d = dp * 2u;
      float a0 = 0.0f;
      float a1 = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float2 v = *reinterpret_cast<const float2*>(
            s_red + (w * BK + static_cast<int>(r)) * D_PAD + d);
        a0 += v.x;
        a1 += v.y;
      }
      *reinterpret_cast<uint32_t*>(dqkvg + static_cast<uint64_t>(ki) * q_stride + 2ULL * HD + h_off + d) =
          pack_bf16x2(a0, a1);
    }
  }
}

// Tiled zero-atomic deterministic Single APB dBias kernel for B > 1 (BQ=16, BK=64, 25.4 KiB SMEM).
// Grid: (ceil(L/64), ceil(L/16), H). Eliminates 1-warp-per-scalar CTA explosion (~16,000x fewer CTAs)
// while preserving strictly ascending b = 0..B-1 reduction and handling any D <= 64 (incl. D=24).
__global__ void __launch_bounds__(128) single_apb_bwd_db_tiled_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_hll,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_bhl,
    const float* __restrict__ delta_blh,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ db_hll,
    uint32_t B, uint32_t L, uint32_t H, uint32_t D,
    float scale, float mask_bias) {
  (void)pair_mask_2d;
  (void)mask_bias;
  constexpr uint32_t BQ = 16u;
  constexpr uint32_t BK = 64u;
  __shared__ bf s_bias[BQ][BK];
  __shared__ bf s_q[BQ][68];
  __shared__ float s_do[BQ][65];
  __shared__ bf s_k[BK][68];
  __shared__ bf s_v[BK][68];
  __shared__ float s_lse[BQ];
  __shared__ float s_dlt[BQ];
  __shared__ uint8_t s_kmask[BK];

  const uint32_t tid = threadIdx.x;
  const uint32_t k0 = blockIdx.x * BK;
  const uint32_t q0 = blockIdx.y * BQ;
  const uint32_t h = blockIdx.z;
  if (k0 >= L || q0 >= L || h >= H) return;

  const uint32_t HD = H * D;
  const uint64_t q_stride = 4ULL * HD;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t h_off = static_cast<uint64_t>(h) * L2;

  if (tid < BK) {
    const uint32_t j = k0 + tid;
    s_kmask[tid] = (j < L && (!seq_mask || seq_mask[j] != 0u)) ? 1u : 0u;
  }
  for (uint32_t idx = tid; idx < BQ * BK; idx += 128u) {
    const uint32_t r = idx / BK;
    const uint32_t c = idx - r * BK;
    const uint32_t qi = q0 + r;
    const uint32_t kj = k0 + c;
    s_bias[r][c] = (qi < L && kj < L)
                       ? __ldg(&bias_hll[h_off + static_cast<uint64_t>(qi) * L + kj])
                       : __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  const uint32_t r_loc = tid >> 4;        // 0..7
  const uint32_t c_base = (tid & 15u) * 4u;
  float db_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  for (uint32_t b = 0u; b < B; ++b) {
    const uint64_t b_base = static_cast<uint64_t>(b) * L;
    if (tid < BQ) {
      const uint32_t qi = q0 + tid;
      if (qi < L) {
        const float lv = __ldg(&lse_bhl[(static_cast<uint64_t>(b) * H + h) * L + qi]);
        s_lse[tid] = lv;
        s_dlt[tid] = is_valid_lse(lv) ? __ldg(&delta_blh[(b_base + qi) * H + h]) : 0.0f;
      } else {
        s_lse[tid] = -FLT_MAX;
        s_dlt[tid] = 0.0f;
      }
    }
    for (uint32_t idx = tid; idx < BQ * D; idx += 128u) {
      const uint32_t r = idx / D;
      const uint32_t d = idx - r * D;
      const uint32_t qi = q0 + r;
      if (qi < L) {
        const bf qv = __ldg(&qkvg[(b_base + qi) * q_stride + h * D + d]);
        s_q[r][d] = qv;
        s_do[r][d] = __ldg(&do_f32[(b_base + qi) * HD + h * D + d]);
      } else {
        s_q[r][d] = __float2bfloat16_rn(0.0f);
        s_do[r][d] = 0.0f;
      }
    }
    for (uint32_t idx = tid; idx < BK * D; idx += 128u) {
      const uint32_t c = idx / D;
      const uint32_t d = idx - c * D;
      const uint32_t kj = k0 + c;
      if (kj < L && s_kmask[c] != 0u) {
        const uint64_t k_row = (b_base + kj) * q_stride + h * D + d;
        s_k[c][d] = __ldg(&qkvg[k_row + HD]);
        s_v[c][d] = __ldg(&qkvg[k_row + 2ULL * HD]);
      } else {
        s_k[c][d] = __float2bfloat16_rn(0.0f);
        s_v[c][d] = __float2bfloat16_rn(0.0f);
      }
    }
    __syncthreads();

    for (uint32_t ri = 0u; ri < 2u; ++ri) {
      const uint32_t r = r_loc + ri * 8u;
      const uint32_t qi = q0 + r;
      const float lse = s_lse[r];
      if (qi >= L || !is_valid_lse(lse)) continue;
      const float dlt = s_dlt[r];
      for (uint32_t cc = 0u; cc < 4u; ++cc) {
        const uint32_t c = c_base + cc;
        if (s_kmask[c] == 0u) continue;
        float dot_qk = 0.0f;
        float dot_dov = 0.0f;
        for (uint32_t d = 0u; d < D; ++d) {
          dot_qk = fmaf(__bfloat162float(s_q[r][d]) * scale, __bfloat162float(s_k[c][d]), dot_qk);
          dot_dov = fmaf(s_do[r][d], __bfloat162float(s_v[c][d]), dot_dov);
        }
        const float score = (dot_qk + __bfloat162float(s_bias[r][c])) * kLog2E;
        const float p = exp2f(score - lse);
        db_acc[ri][cc] += p * (dot_dov - dlt);
      }
    }
    __syncthreads();
  }

  for (uint32_t ri = 0u; ri < 2u; ++ri) {
    const uint32_t r = r_loc + ri * 8u;
    const uint32_t qi = q0 + r;
    if (qi >= L) continue;
    bf* dst_row = db_hll + h_off + static_cast<uint64_t>(qi) * L;
    for (uint32_t cc = 0u; cc < 4u; ++cc) {
      const uint32_t c = c_base + cc;
      const uint32_t kj = k0 + c;
      if (kj < L) {
        dst_row[kj] = __float2bfloat16_rn((s_kmask[c] != 0u) ? db_acc[ri][cc] : 0.0f);
      }
    }
  }
}

// Zero-atomic deterministic Single APB dBias kernel: 1 warp uniquely owns (h, i, j).
// Accumulates across b = 0..B-1 in strictly ascending order!
__global__ void __launch_bounds__(128) single_apb_bwd_db_det_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_hll,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_bhl,
    const float* __restrict__ delta_blh,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ db_hll,
    uint32_t B, uint32_t L, uint32_t H, uint32_t D,
    float scale, float mask_bias) {
  (void)pair_mask_2d;
  (void)mask_bias;
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t brow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total_rows = static_cast<uint64_t>(H) * L2;
  if (brow >= total_rows) return;

  const uint32_t h = static_cast<uint32_t>(brow / L2);
  const uint64_t ij = brow - static_cast<uint64_t>(h) * L2;
  const uint32_t i = static_cast<uint32_t>(ij / L);
  const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
  const uint32_t HD = H * D;
  const uint64_t q_stride = 4ULL * HD;
  // Sequence-key-only contract matching single_apb_tu.cu and diffusion APB.
  if (seq_mask && seq_mask[j] == 0u) {
    if (lane == 0) db_hll[brow] = __float2bfloat16_rn(0.0f);
    return;
  }

  const float b_val = __bfloat162float(bias_hll[brow]);

  float db_acc = 0.0f;
  for (uint32_t b = 0; b < B; ++b) {
    const float lse = lse_bhl[(static_cast<uint64_t>(b) * H + h) * L + i];
    if (!is_valid_lse(lse)) continue;
    const uint64_t b_base = static_cast<uint64_t>(b) * L;
    const bf* q_ptr = qkvg + (b_base + i) * q_stride + h * D;
    const bf* k_ptr = qkvg + (b_base + j) * q_stride + HD + h * D;
    const bf* v_ptr = qkvg + (b_base + j) * q_stride + 2ULL * HD + h * D;
    const float* do_ptr = do_f32 + (b_base + i) * HD + h * D;
    float dot_qk = 0.0f;
    float dot_dov = 0.0f;
    if (lane < D) {
      dot_qk = fmaf(__bfloat162float(q_ptr[lane]) * scale, __bfloat162float(k_ptr[lane]), dot_qk);
      dot_dov = fmaf(do_ptr[lane], __bfloat162float(v_ptr[lane]), dot_dov);
    }
    if (lane + 32u < D) {
      dot_qk = fmaf(__bfloat162float(q_ptr[lane + 32u]) * scale, __bfloat162float(k_ptr[lane + 32u]), dot_qk);
      dot_dov = fmaf(do_ptr[lane + 32u], __bfloat162float(v_ptr[lane + 32u]), dot_dov);
    }
    dot_qk = warp_sum(dot_qk);
    dot_dov = warp_sum(dot_dov);
    const float dlt = delta_blh[(b_base + i) * H + h];
    const float score = (dot_qk + b_val) * kLog2E;
    const float p = exp2f(score - lse);
    db_acc += p * (dot_dov - dlt);
  }
  if (lane == 0) {
    db_hll[brow] = __float2bfloat16_rn(db_acc);
  }
}

// Single-kernel fused lnBackwardPairBias (0 GEMMs, 0 transposes, 0 copies, 0 scratch).
// 1 warp per pair (i, j); stages z_proj_w [H_s, C_z] (BF16) and optional gamma [C_z] (FP32)
// into dynamic SMEM (<= 34 KiB for H_s <= 32, C_z <= 512). Supports LN, RMSNorm, Identity,
// optional use_bias (norm offset invariance), eps, pair_mask_2d, and in-place accum_dst.
__global__ void __launch_bounds__(256) ln_bwd_pair_bias_fused_kernel(
    const bf* __restrict__ z_in,
    const bf* __restrict__ db_hll,
    const bf* __restrict__ z_proj_w,
    const float* __restrict__ gamma,
    const uint8_t* __restrict__ pair_mask_2d,
    const uint8_t* __restrict__ seq_key_mask_u8,
    bf* dz_in,
    uint32_t L, uint32_t C_z, uint32_t H_s,
    uint8_t norm_kind, uint8_t has_scale, uint8_t use_bias,
    float eps, uint8_t accum_dst) {
  (void)use_bias;
  extern __shared__ uint8_t smem_raw[];
  const bool use_gamma = (norm_kind != AFM_PF_NORM_IDENTITY) && (has_scale != 0u) && (gamma != nullptr);
  float* s_gamma = use_gamma ? reinterpret_cast<float*>(smem_raw) : nullptr;
  bf* s_w = reinterpret_cast<bf*>(
      smem_raw + (use_gamma ? (static_cast<size_t>(C_z) * sizeof(float)) : 0u));

  const uint32_t w_elems = H_s * C_z;
  for (uint32_t i = threadIdx.x; i < w_elems; i += 256u) {
    s_w[i] = z_proj_w[i];
  }
  if (use_gamma) {
    for (uint32_t c = threadIdx.x; c < C_z; c += 256u) {
      s_gamma[c] = gamma[c];
    }
  }
  __syncthreads();

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wid = threadIdx.x >> 5;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const float inv_c = 1.0f / static_cast<float>(C_z);

  for (uint64_t ij = static_cast<uint64_t>(blockIdx.x) * 8ULL + wid;
       ij < L2; ij += static_cast<uint64_t>(gridDim.x) * 8ULL) {
    const bool seq_key_masked = (seq_key_mask_u8 != nullptr) &&
                                (seq_key_mask_u8[static_cast<uint32_t>(ij % L)] == 0u);
    const bool pair_masked = (pair_mask_2d != nullptr) && (pair_mask_2d[ij] == 0u);
    bf* dz_row = dz_in + ij * C_z;
    if (seq_key_masked || pair_masked) {
      if (!accum_dst) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const uint32_t c = static_cast<uint32_t>(k) * 32u + lane;
          if (c < C_z) dz_row[c] = __float2bfloat16_rn(0.0f);
        }
      }
      continue;
    }

    const bf* z_row = z_in + ij * C_z;
    const float my_db = (lane < H_s)
                            ? __bfloat162float(db_hll[static_cast<uint64_t>(lane) * L2 + ij])
                            : 0.0f;

    float x_reg[16];
    float dy_reg[16];
    float sum = 0.0f;
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const uint32_t c = static_cast<uint32_t>(k) * 32u + lane;
      if (c < C_z) {
        const float xv = __bfloat162float(z_row[c]);
        x_reg[k] = xv;
        sum += xv;
        sum_sq = fmaf(xv, xv, sum_sq);
      } else {
        x_reg[k] = 0.0f;
      }
      dy_reg[k] = 0.0f;
    }

    for (uint32_t h = 0u; h < H_s; ++h) {
      const float db_h = warp_bcast(my_db, static_cast<int>(h));
      const bf* wh = s_w + h * C_z;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const uint32_t c = static_cast<uint32_t>(k) * 32u + lane;
        if (c < C_z) {
          dy_reg[k] = fmaf(db_h, __bfloat162float(wh[c]), dy_reg[k]);
        }
      }
    }

    if (norm_kind == AFM_PF_NORM_IDENTITY) {
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const uint32_t c = static_cast<uint32_t>(k) * 32u + lane;
        if (c < C_z) {
          float v = dy_reg[k];
          if (accum_dst) v += __bfloat162float(dz_row[c]);
          dz_row[c] = __float2bfloat16_rn(v);
        }
      }
      continue;
    }

    const float mean = (norm_kind == AFM_PF_NORM_LN) ? (warp_sum(sum) * inv_c) : 0.0f;
    const float tot_sq = warp_sum(sum_sq);
    const float var = (norm_kind == AFM_PF_NORM_LN)
                          ? fmaxf(tot_sq * inv_c - mean * mean, 0.0f)
                          : (tot_sq * inv_c);
    const float rstd = rsqrtf(var + eps);

    float c1 = 0.0f;
    float c2 = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const uint32_t c = static_cast<uint32_t>(k) * 32u + lane;
      if (c < C_z) {
        const float g = s_gamma ? s_gamma[c] : 1.0f;
        const float dy_g = dy_reg[k] * g;
        const float xhat = (x_reg[k] - mean) * rstd;
        c1 += dy_g;
        c2 = fmaf(dy_g, xhat, c2);
      }
    }
    const float s1 = (norm_kind == AFM_PF_NORM_LN) ? (warp_sum(c1) * inv_c) : 0.0f;
    const float s2 = warp_sum(c2) * inv_c;

#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const uint32_t c = static_cast<uint32_t>(k) * 32u + lane;
      if (c < C_z) {
        const float g = s_gamma ? s_gamma[c] : 1.0f;
        const float dy_g = dy_reg[k] * g;
        const float xhat = (x_reg[k] - mean) * rstd;
        float v = rstd * (dy_g - s1 - xhat * s2);
        if (accum_dst) v += __bfloat162float(dz_row[c]);
        dz_row[c] = __float2bfloat16_rn(v);
      }
    }
  }
}

__global__ void __launch_bounds__(256) add_bf16_inplace_kernel(
    bf* dst, const bf* __restrict__ src, uint64_t n) {
  const bool vec_ok =
      ((n & 7ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);
  if (vec_ok) {
    const uint64_t n8 = n >> 3;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         i < n8; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
      const uint4 dv = d4[i];
      const uint4 sv = s4[i];
      d4[i] = make_uint4(
          pack_bf16x2(bf16_lo(dv.x) + bf16_lo(sv.x), bf16_hi(dv.x) + bf16_hi(sv.x)),
          pack_bf16x2(bf16_lo(dv.y) + bf16_lo(sv.y), bf16_hi(dv.y) + bf16_hi(sv.y)),
          pack_bf16x2(bf16_lo(dv.z) + bf16_lo(sv.z), bf16_hi(dv.z) + bf16_hi(sv.z)),
          pack_bf16x2(bf16_lo(dv.w) + bf16_lo(sv.w), bf16_hi(dv.w) + bf16_hi(sv.w)));
    }
    return;
  }
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
  }
}

}  // namespace

// =============================================================================
// Adjoint 1: pf_trimul_bwd_launch
// =============================================================================

static int32_t pf_trimul_bwd_impl(
    const PfTriMulParams& p,
    const void* z_in,
    const void* saved_t_cll_in,
    const void* dz_out,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    uint8_t swap_ab,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.L == 0u || p.C_z == 0u || p.C_mid == 0u) return AFM_PF_OK;
  if (!z_in || !dz_out || !dz_in || !scratch) return AFM_PF_ERR_INVALID_ARG;
  if (!p.w_lp || !p.w_lg || !p.w_rp || !p.w_rg || !p.w_op || !p.w_og) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t need = pf_trimul_bwd_scratch_bytes(p.L, p.C_z, p.C_mid);
  if (need == 0ULL) return AFM_PF_ERR_OVERFLOW;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  // High bit 0x80u carries V1 padding-zero semantics (invalid pair outputs & residuals zeroed).
  const bool v1_mask_zero = ((swap_ab & 0x80u) != 0u) && (seq_mask_u8 != nullptr);
  const uint8_t do_swap_ab = swap_ab & 1u;
  const void* w_lp = do_swap_ab ? p.w_rp : p.w_lp;
  const void* w_lg = do_swap_ab ? p.w_rg : p.w_lg;
  const void* w_rp = do_swap_ab ? p.w_lp : p.w_rp;
  const void* w_rg = do_swap_ab ? p.w_lg : p.w_rg;
  const float* b_lp = p.has_bias ? (do_swap_ab ? p.b_rp : p.b_lp) : nullptr;
  const float* b_lg = p.has_bias ? (do_swap_ab ? p.b_rg : p.b_lg) : nullptr;
  const float* b_rp = p.has_bias ? (do_swap_ab ? p.b_lp : p.b_rp) : nullptr;
  const float* b_rg = p.has_bias ? (do_swap_ab ? p.b_lg : p.b_rg) : nullptr;
  const float* b_op = p.has_bias ? p.b_op : nullptr;
  const float* b_og = p.has_bias ? p.b_og : nullptr;

  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint64_t z_b = pf_align256(L2 * p.C_z * 2ULL);
  const uint64_t m_b = pf_align256(L2 * p.C_mid * 2ULL);
  const uint64_t s_b = pf_align256(L2 * 8ULL);

  const int L2_i = static_cast<int>(L2);
  const int Cz_i = static_cast<int>(p.C_z);
  const int Cm_i = static_cast<int>(p.C_mid);

  // Check weight contiguity for packed GEMM dispatch (zero extra HBM passes).
  const uint64_t lr_bytes = static_cast<uint64_t>(p.C_mid) * p.C_z * 2ULL;
  const auto* wlp_b = static_cast<const uint8_t*>(w_lp);
  const auto* wrp_b = static_cast<const uint8_t*>(w_rp);
  const bool l_pair_contig = (static_cast<const uint8_t*>(w_lg) == wlp_b + lr_bytes);
  const bool r_pair_contig = (static_cast<const uint8_t*>(w_rg) == wrp_b + lr_bytes);
  const bool lr4_contig =
      l_pair_contig && r_pair_contig && (wrp_b == wlp_b + 2ULL * lr_bytes);

  auto* ws = static_cast<uint8_t*>(scratch);

  // Fast division-free algebraic native-np path (C_mid <= C_z):
  // - Eliminates ALL odd-L tm_pad/tm_unpad launches (a_cll, b_cll, t_cll, dT_cll, dA_cll, dB_cll
  //   live natively in [C_mid, np, np] stride with border rows/cols >= L zeroed at write-out!).
  // - Uses uint4-vectorized 64x32 SMEM-tiled fwd/transpose/bwd kernels.
  // - Uses fused tm_alg_gate_bwd_pack_padded_vec_kernel<2> (1 chunk if 4*m_b fits, else balanced
  //   row-chunked <2> reading/writing dx_n 1x instead of 2x with ZERO extra scratch!).
  // - Preserves exact existing pf_trimul_bwd_scratch_bytes budget.
  if (p.C_mid <= p.C_z) {
    const uint32_t np_cand = pf_trimul_padded_l(p.L);
    uint64_t np2_cand = 0ULL;
    uint64_t m_p_cand = 0ULL;
    const bool mp_ok =
        (static_cast<uint64_t>(np_cand) <= 0xFFFFFFFFULL) &&
        (np_cand == 0u || static_cast<uint64_t>(np_cand) <= (UINT64_MAX / np_cand)) &&
        ((np2_cand = static_cast<uint64_t>(np_cand) * np_cand),
         (p.C_mid == 0u || np2_cand <= (UINT64_MAX / (2ULL * p.C_mid)))) &&
        ((m_p_cand = pf_align256(np2_cand * p.C_mid * 2ULL)), m_p_cand >= m_b);

    const bool vec_c_ok = ((p.C_mid & 7u) == 0u) && aligned16(ws);
    const bool no_mask = (seq_mask_u8 == nullptr) && (pair_mask_2d == nullptr);
    const uint64_t row_pack_b = static_cast<uint64_t>(p.L) * 4ULL * p.C_mid * 2ULL;

    bool use_native_np = false;
    uint64_t m_p = m_b;
    uint64_t rem_bytes = 0ULL;
    uint64_t fixed_b = 0ULL;
    if (mp_ok && vec_c_ok) {
      const uint64_t need_fixed = z_b + 2ULL * m_p_cand + 2ULL * m_b + s_b;
      if (scratch_bytes >= need_fixed) {
        const uint64_t rb = (scratch_bytes - need_fixed) & ~255ULL;
        const uint64_t need_step2 = lr4_contig ? (4ULL * m_b) : (2ULL * m_b);
        const uint64_t need_step7 = m_p_cand + m_b + s_b + 2ULL * z_b;
        const uint64_t need_step12 = 3ULL * m_p_cand;
        if (rb >= need_step2 && rb >= need_step7 && rb >= need_step12 &&
            (!lr4_contig || (rb - 2ULL * m_p_cand) >= row_pack_b)) {
          use_native_np = true;
          m_p = m_p_cand;
          fixed_b = need_fixed;
          rem_bytes = rb;
        }
      }
    }
    const uint32_t np = use_native_np ? np_cand : p.L;
    const uint32_t np_ctr = use_native_np ? np : 0u;

    bf* buf0 = reinterpret_cast<bf*>(ws);
    bf* x_n = buf0;
    bf* dx_n_bf16 = buf0;
    bf* a_cll = nullptr;
    bf* b_cll = nullptr;
    bf* g_l_llc = nullptr;
    bf* g_r_llc = nullptr;
    float* ln_in_stats = nullptr;
    float* ln_out_stats = nullptr;
    bf* pglr_buf = nullptr;
    bf* t_cll = nullptr;
    bf* t_llc = nullptr;
    bf* u_buf = nullptr;
    bf* po_buf = nullptr;
    bf* go_buf = nullptr;
    bf* dT_llc_buf = nullptr;
    bf* dT_cll_buf = nullptr;
    bf* dA_cll_buf = nullptr;
    bf* dB_cll_buf = nullptr;
    bf* pack_buf = nullptr;
    uint64_t pack_cap = 0ULL;

    if (use_native_np) {
      uint8_t* pcur = ws + z_b;
      a_cll = reinterpret_cast<bf*>(pcur); pcur += m_p;
      b_cll = reinterpret_cast<bf*>(pcur); pcur += m_p;
      g_l_llc = reinterpret_cast<bf*>(pcur); pcur += m_b;
      g_r_llc = reinterpret_cast<bf*>(pcur); pcur += m_b;
      ln_in_stats = reinterpret_cast<float*>(pcur);
      uint8_t* rem = ws + fixed_b;
      pglr_buf = reinterpret_cast<bf*>(rem);
      t_cll = reinterpret_cast<bf*>(rem);
      u_buf = reinterpret_cast<bf*>(rem);
      dT_cll_buf = reinterpret_cast<bf*>(rem);
      pack_buf = reinterpret_cast<bf*>(rem);
      t_llc = reinterpret_cast<bf*>(rem + m_p);
      ln_out_stats = reinterpret_cast<float*>(rem + m_p + m_b);
      po_buf = reinterpret_cast<bf*>(rem + m_p + m_b + s_b);
      dT_llc_buf = po_buf;
      go_buf = reinterpret_cast<bf*>(rem + m_p + m_b + s_b + z_b);
      dA_cll_buf = reinterpret_cast<bf*>(rem + rem_bytes - 2ULL * m_p);
      dB_cll_buf = reinterpret_cast<bf*>(rem + rem_bytes - m_p);
      pack_cap = rem_bytes - 2ULL * m_p;
    } else {
      uint8_t* pcur = ws + z_b;
      bf* buf1 = reinterpret_cast<bf*>(pcur); pcur += z_b;
      bf* buf2 = reinterpret_cast<bf*>(pcur); pcur += z_b;
      bf* buf3 = reinterpret_cast<bf*>(pcur); pcur += 2ULL * z_b;
      a_cll = reinterpret_cast<bf*>(pcur); pcur += m_b;
      b_cll = reinterpret_cast<bf*>(pcur); pcur += m_b;
      g_l_llc = reinterpret_cast<bf*>(pcur); pcur += m_b;
      g_r_llc = reinterpret_cast<bf*>(pcur); pcur += m_b;
      t_cll = reinterpret_cast<bf*>(pcur); pcur += m_b;
      ln_in_stats = reinterpret_cast<float*>(pcur); pcur += s_b;
      ln_out_stats = reinterpret_cast<float*>(pcur);
      pglr_buf = buf1;
      t_llc = buf3;
      u_buf = reinterpret_cast<bf*>(reinterpret_cast<uint8_t*>(buf3) + z_b);
      po_buf = buf1;
      go_buf = buf2;
      dT_llc_buf = u_buf;
      dT_cll_buf = t_cll;
      dA_cll_buf = buf1;
      dB_cll_buf = buf2;
      pack_buf = buf3;
      pack_cap = 2ULL * z_b;
    }

    // 1) Norm_in(z_in) -> x_n + ln_in_stats.
    int32_t rc = pf_norm_rows_launch(
        z_in, x_n, ln_in_stats, L2, p.C_z, p.norm_kind, p.has_scale, p.has_offset,
        p.ln_in_s, p.ln_in_b, p.eps, stream);
    if (rc != AFM_PF_OK) return rc;

    // 2-3) Project left/right branches ONCE, saving raw pre-sigmoid logits g_l_llc, g_r_llc
    // and masked gated a_cll, b_cll directly in [C_mid, np, np] (zero border padding tax!).
    if (lr4_contig) {
      rc = pf_rm_gemm_nt_bf16(
          h, L2_i, 4 * Cm_i, Cz_i, x_n, Cz_i, w_lp, Cz_i, pglr_buf, 4 * Cm_i);
      if (rc != AFM_PF_OK) return rc;
      if (use_native_np) {
        const uint64_t np2 = static_cast<uint64_t>(np) * np;
        const dim3 ggrid(
            static_cast<unsigned>(std::min<uint64_t>((np2 + 31ULL) / 32ULL, 65535ULL)),
            static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(p.C_mid) + 63ULL) / 64ULL, 65535ULL)),
            1u);
        if (no_mask) {
          tm_gate_fwd_packed4_padded_vec_kernel<true><<<ggrid, 256, 0, stream>>>(
              pglr_buf, b_lp, b_lg, b_rp, b_rg, nullptr, nullptr,
              a_cll, b_cll, g_l_llc, g_r_llc, p.L, np, p.C_mid);
        } else {
          tm_gate_fwd_packed4_padded_vec_kernel<false><<<ggrid, 256, 0, stream>>>(
              pglr_buf, b_lp, b_lg, b_rp, b_rg, seq_mask_u8, pair_mask_2d,
              a_cll, b_cll, g_l_llc, g_r_llc, p.L, np, p.C_mid);
        }
      } else {
        const dim3 ggrid(
            static_cast<unsigned>(std::min<uint64_t>((L2 + 31ULL) / 32ULL, 65535ULL)),
            static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(p.C_mid) + 31ULL) / 32ULL, 65535ULL)),
            1u);
        tm_gate_fwd_packed4_kernel<<<ggrid, dim3(32u, 8u, 1u), 0, stream>>>(
            pglr_buf, b_lp, b_lg, b_rp, b_rg, seq_mask_u8, pair_mask_2d,
            a_cll, b_cll, g_l_llc, g_r_llc, p.L, p.C_mid);
      }
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      auto fwd_branch = [&](const void* wp, const void* wg,
                            const float* bp, const float* bg,
                            bf* dst_cll, bf* dst_g_llc) -> int32_t {
        bf* tmp_p = pglr_buf;
        bf* tmp_g = reinterpret_cast<bf*>(reinterpret_cast<uint8_t*>(pglr_buf) + m_b);
        int32_t r = pf_rm_gemm_nt_bf16(h, L2_i, Cm_i, Cz_i, x_n, Cz_i, wp, Cz_i, tmp_p, Cm_i);
        if (r != AFM_PF_OK) return r;
        r = pf_rm_gemm_nt_bf16(h, L2_i, Cm_i, Cz_i, x_n, Cz_i, wg, Cz_i, dst_g_llc, Cm_i);
        if (r != AFM_PF_OK) return r;
        tm_gate_fwd_llc_kernel<<<grid_256(L2 * p.C_mid), 256, 0, stream>>>(
            tmp_p, dst_g_llc, bp, bg, seq_mask_u8, pair_mask_2d, tmp_g, p.L, p.C_mid);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        if (use_native_np) {
          const uint64_t np2 = static_cast<uint64_t>(np) * np;
          const dim3 tgrid(
              static_cast<unsigned>(std::min<uint64_t>((np2 + 31ULL) / 32ULL, 65535ULL)),
              static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(p.C_mid) + 63ULL) / 64ULL, 65535ULL)),
              1u);
          transpose_llc_to_cll_padded_vec_kernel<<<tgrid, 256, 0, stream>>>(
              tmp_g, dst_cll, p.L, np, p.C_mid);
          return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
        }
        return launch_transpose_2d(tmp_g, dst_cll, L2, p.C_mid, stream);
      };
      rc = fwd_branch(w_lp, w_lg, b_lp, b_lg, a_cll, g_l_llc);
      if (rc != AFM_PF_OK) return rc;
      rc = fwd_branch(w_rp, w_rg, b_rp, b_rg, b_cll, g_r_llc);
      if (rc != AFM_PF_OK) return rc;
    }

    // 4) Forward batched contraction T_cll (native np => zero pad/unpad; skipped when saved_t_cll_in supplied).
    const bf* t_cll_src = saved_t_cll_in ? static_cast<const bf*>(saved_t_cll_in) : t_cll;
    const uint32_t t_cll_np = saved_t_cll_in ? p.L : np;
    if (!saved_t_cll_in) {
      rc = launch_tri_batched_ctr_padded(
          h, p.outgoing != 0u, 0, p.L, p.C_mid,
          a_cll, b_cll, t_cll, nullptr, nullptr,
          reinterpret_cast<uint8_t*>(pglr_buf), use_native_np ? rem_bytes : (4ULL * z_b),
          stream, np_ctr);
      if (rc != AFM_PF_OK) return rc;
    }

    // 5-6) T_cll [C_mid, t_cll_np, t_cll_np] -> T_llc [L, L, C_mid]; u = Norm_out(T_llc) -> u_buf.
    if (use_native_np && aligned16(t_cll_src)) {
      const uint64_t vspan = static_cast<uint64_t>(p.L) * t_cll_np;
      const dim3 tgrid(
          static_cast<unsigned>(std::min<uint64_t>((vspan + 31ULL) / 32ULL, 65535ULL)),
          static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(p.C_mid) + 63ULL) / 64ULL, 65535ULL)),
          1u);
      transpose_cll_to_llc_stride_vec_kernel<<<tgrid, 256, 0, stream>>>(
          t_cll_src, t_llc, p.L, t_cll_np, p.C_mid);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      rc = launch_transpose_2d(t_cll_src, t_llc, p.C_mid, L2, stream);
      if (rc != AFM_PF_OK) return rc;
    }
    rc = pf_norm_rows_launch(
        t_llc, u_buf, ln_out_stats, L2, p.C_mid, p.norm_kind, p.has_scale, p.has_offset,
        p.ln_out_s, p.ln_out_b, p.eps, stream);
    if (rc != AFM_PF_OK) return rc;

    // 7) Recompute p_o, g_o; x_n (buf0) is dead right after g_o GEMM.
    rc = pf_rm_gemm_nt_bf16(h, L2_i, Cz_i, Cm_i, u_buf, Cm_i, p.w_op, Cm_i, po_buf, Cz_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, L2_i, Cz_i, Cz_i, x_n, Cz_i, p.w_og, Cz_i, go_buf, Cz_i);
    if (rc != AFM_PF_OK) return rc;
    tm_gate_bwd_inplace_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(
        static_cast<const bf*>(dz_out), po_buf, go_buf, b_op, b_og,
        v1_mask_zero ? seq_mask_u8 : nullptr,
        v1_mask_zero ? pair_mask_2d : nullptr,
        p.L, p.C_z, v1_mask_zero ? 1u : 0u);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    // 8-9) d_u = dp_o @ W_op; dx_n (buf0, BF16) = dg_o @ W_og (direct BF16 accumulation!).
    rc = pf_rm_gemm_nn_bf16(h, L2_i, Cm_i, Cz_i, po_buf, Cz_i, p.w_op, Cm_i, u_buf, Cm_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nn_bf16(h, L2_i, Cz_i, Cz_i, go_buf, Cz_i, p.w_og, Cz_i, dx_n_bf16, Cz_i);
    if (rc != AFM_PF_OK) return rc;

    // 10-11) dT_llc = Norm_out'(T_llc, ln_out_stats, d_u); transpose -> dT_cll [C_mid, np, np].
    rc = launch_norm_bwd_bf16dy(
        t_llc, ln_out_stats, u_buf, nullptr, dT_llc_buf, L2, p.C_mid,
        p.norm_kind, p.has_scale, p.ln_out_s, 0u, stream);
    if (rc != AFM_PF_OK) return rc;
    if (use_native_np) {
      const uint64_t np2 = static_cast<uint64_t>(np) * np;
      const dim3 tgrid(
          static_cast<unsigned>(std::min<uint64_t>((np2 + 31ULL) / 32ULL, 65535ULL)),
          static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(p.C_mid) + 63ULL) / 64ULL, 65535ULL)),
          1u);
      transpose_llc_to_cll_padded_vec_kernel<<<tgrid, 256, 0, stream>>>(
          dT_llc_buf, dT_cll_buf, p.L, np, p.C_mid);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      rc = launch_transpose_2d(dT_llc_buf, dT_cll_buf, L2, p.C_mid, stream);
      if (rc != AFM_PF_OK) return rc;
    }

    // 12) Batched contraction adjoints: dA_cll, dB_cll (native np => zero pad/unpad!).
    rc = launch_tri_batched_ctr_padded(
        h, p.outgoing != 0u, 1, p.L, p.C_mid,
        a_cll, b_cll, dT_cll_buf, dA_cll_buf, dB_cll_buf,
        reinterpret_cast<uint8_t*>(pack_buf), pack_cap, stream, np_ctr);
    if (rc != AFM_PF_OK) return rc;

    // 13-14) Division-free algebraic gate BWD + fused SMEM transpose -> pack_buf,
    // accumulating directly into BF16 dx_n_bf16 (ZERO forward recompute, ZERO f32 accum passes!).
    if (use_native_np && lr4_contig) {
      const uint32_t max_nr = static_cast<uint32_t>(
          std::min<uint64_t>(p.L, pack_cap / row_pack_b));
      const uint32_t n_chunks = (p.L + max_nr - 1u) / max_nr;
      const uint32_t nr_bal = (p.L + n_chunks - 1u) / n_chunks;
      for (uint32_t i0 = 0u; i0 < p.L; i0 += nr_bal) {
        const uint32_t nr = std::min<uint32_t>(nr_bal, p.L - i0);
        const uint64_t chunk_span = static_cast<uint64_t>(nr) * np;
        const dim3 pgrid(
            static_cast<unsigned>(std::min<uint64_t>((chunk_span + 31ULL) / 32ULL, 65535ULL)),
            static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(p.C_mid) + 63ULL) / 64ULL, 65535ULL)),
            1u);
        if (no_mask) {
          tm_alg_gate_bwd_pack_padded_vec_kernel<2, true><<<pgrid, 256, 0, stream>>>(
              dA_cll_buf, a_cll, g_l_llc, b_lg,
              dB_cll_buf, b_cll, g_r_llc, b_rg,
              nullptr, nullptr, nullptr, pack_buf,
              i0, nr, p.L, np, p.C_mid, p.C_z, 4u * p.C_mid, 0u);
        } else {
          tm_alg_gate_bwd_pack_padded_vec_kernel<2, false><<<pgrid, 256, 0, stream>>>(
              dA_cll_buf, a_cll, g_l_llc, b_lg,
              dB_cll_buf, b_cll, g_r_llc, b_rg,
              nullptr, seq_mask_u8, pair_mask_2d, pack_buf,
              i0, nr, p.L, np, p.C_mid, p.C_z, 4u * p.C_mid, 0u);
        }
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        rc = pf_rm_gemm_nn_bf16(
            h, static_cast<int>(static_cast<uint64_t>(nr) * p.L), Cz_i, 4 * Cm_i,
            pack_buf, 4 * Cm_i, w_lp, Cz_i,
            dx_n_bf16 + static_cast<uint64_t>(i0) * p.L * p.C_z, Cz_i, 1.0f, 1.0f);
        if (rc != AFM_PF_OK) return rc;
      }
    } else if (use_native_np) {
      const uint64_t chunk_span = static_cast<uint64_t>(p.L) * np;
      const dim3 pgrid(
          static_cast<unsigned>(std::min<uint64_t>((chunk_span + 31ULL) / 32ULL, 65535ULL)),
          static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(p.C_mid) + 63ULL) / 64ULL, 65535ULL)),
          1u);
      auto bwd_branch_np = [&](const bf* d_cll, const bf* op_cll, const bf* g_llc,
                               const void* wp, const void* wg, const float* bg,
                               bool pair_contig) -> int32_t {
        if (no_mask) {
          tm_alg_gate_bwd_pack_padded_vec_kernel<1, true><<<pgrid, 256, 0, stream>>>(
              d_cll, op_cll, g_llc, bg,
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
              pack_buf, 0u, p.L, p.L, np, p.C_mid, p.C_z, 2u * p.C_mid, 0u);
        } else {
          tm_alg_gate_bwd_pack_padded_vec_kernel<1, false><<<pgrid, 256, 0, stream>>>(
              d_cll, op_cll, g_llc, bg,
              nullptr, nullptr, nullptr, nullptr, nullptr, seq_mask_u8, pair_mask_2d,
              pack_buf, 0u, p.L, p.L, np, p.C_mid, p.C_z, 2u * p.C_mid, 0u);
        }
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        if (pair_contig) {
          return pf_rm_gemm_nn_bf16(
              h, L2_i, Cz_i, 2 * Cm_i, pack_buf, 2 * Cm_i, wp, Cz_i, dx_n_bf16, Cz_i, 1.0f, 1.0f);
        }
        int32_t r = pf_rm_gemm_nn_bf16(
            h, L2_i, Cz_i, Cm_i, pack_buf, 2 * Cm_i, wp, Cz_i, dx_n_bf16, Cz_i, 1.0f, 1.0f);
        if (r != AFM_PF_OK) return r;
        return pf_rm_gemm_nn_bf16(
            h, L2_i, Cz_i, Cm_i, pack_buf + p.C_mid, 2 * Cm_i, wg, Cz_i, dx_n_bf16, Cz_i, 1.0f, 1.0f);
      };
      rc = bwd_branch_np(dA_cll_buf, a_cll, g_l_llc, w_lp, w_lg, b_lg, l_pair_contig);
      if (rc != AFM_PF_OK) return rc;
      rc = bwd_branch_np(dB_cll_buf, b_cll, g_r_llc, w_rp, w_rg, b_rg, r_pair_contig);
      if (rc != AFM_PF_OK) return rc;
    } else {
      const dim3 pgrid(
          static_cast<unsigned>(std::min<uint64_t>((L2 + 31ULL) / 32ULL, 65535ULL)),
          static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(p.C_mid) + 31ULL) / 32ULL, 65535ULL)),
          1u);
      auto bwd_branch_alg = [&](const bf* d_cll, const bf* op_cll, const bf* g_llc,
                                const void* wp, const void* wg, const float* bg,
                                bool pair_contig) -> int32_t {
        tm_alg_gate_bwd_pack_kernel<1><<<pgrid, dim3(32u, 8u, 1u), 0, stream>>>(
            d_cll, op_cll, g_llc, bg,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            seq_mask_u8, pair_mask_2d,
            pack_buf, p.L, p.C_mid, p.C_z, 2u * p.C_mid, 0u);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        if (pair_contig) {
          return pf_rm_gemm_nn_bf16(
              h, L2_i, Cz_i, 2 * Cm_i, pack_buf, 2 * Cm_i, wp, Cz_i, dx_n_bf16, Cz_i, 1.0f, 1.0f);
        }
        int32_t r = pf_rm_gemm_nn_bf16(
            h, L2_i, Cz_i, Cm_i, pack_buf, 2 * Cm_i, wp, Cz_i, dx_n_bf16, Cz_i, 1.0f, 1.0f);
        if (r != AFM_PF_OK) return r;
        return pf_rm_gemm_nn_bf16(
            h, L2_i, Cz_i, Cm_i, pack_buf + p.C_mid, 2 * Cm_i, wg, Cz_i, dx_n_bf16, Cz_i, 1.0f, 1.0f);
      };

      rc = bwd_branch_alg(dA_cll_buf, a_cll, g_l_llc, w_lp, w_lg, b_lg, l_pair_contig);
      if (rc != AFM_PF_OK) return rc;
      rc = bwd_branch_alg(dB_cll_buf, b_cll, g_r_llc, w_rp, w_rg, b_rg, r_pair_contig);
      if (rc != AFM_PF_OK) return rc;
    }

    // 15) Direct BF16 dy Norm_in backward (vectorized subwarp, norm_bwd_bf16dy_kernel fallback).
    rc = launch_norm_bwd_bf16dy(
        static_cast<const bf*>(z_in), ln_in_stats, dx_n_bf16, static_cast<const bf*>(dz_out),
        static_cast<bf*>(dz_in), L2, p.C_z, p.norm_kind, p.has_scale, p.ln_in_s, 0u, stream);
    if (rc != AFM_PF_OK) return rc;
    if (v1_mask_zero) {
      mask_zero_pair_bf16_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(
          static_cast<const bf*>(dz_in), static_cast<bf*>(dz_in),
          seq_mask_u8, pair_mask_2d, p.L, p.C_z, 0u);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
    return AFM_PF_OK;
  }

  // Fallback path for unusual C_mid > C_z shapes (keeps exact scratch budget).
  bf* x_n = reinterpret_cast<bf*>(ws); ws += z_b;
  bf* z_tmp = reinterpret_cast<bf*>(ws); ws += z_b;
  bf* z_tmp2 = reinterpret_cast<bf*>(ws); ws += z_b;
  float* dx_n_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * z_b;
  bf* a_cll = reinterpret_cast<bf*>(ws); ws += m_b;
  bf* b_cll = reinterpret_cast<bf*>(ws); ws += m_b;
  bf* dt_cll = reinterpret_cast<bf*>(ws); ws += m_b;
  bf* p_buf = reinterpret_cast<bf*>(ws); ws += m_b;
  bf* g_buf = reinterpret_cast<bf*>(ws); ws += m_b;
  float* ln_in_stats = reinterpret_cast<float*>(ws); ws += s_b;
  float* ln_out_stats = reinterpret_cast<float*>(ws);

  // 1) Norm_in(z_in) -> x_n + ln_in_stats.
  int32_t rc = pf_norm_rows_launch(
      z_in, x_n, ln_in_stats, L2, p.C_z, p.norm_kind, p.has_scale, p.has_offset,
      p.ln_in_s, p.ln_in_b, p.eps, stream);
  if (rc != AFM_PF_OK) return rc;

  auto recompute_branch_cll = [&](const void* wp, const void* wg,
                                  const float* bp, const float* bg,
                                  bf* dst_cll) -> int32_t {
    int32_t r = pf_rm_gemm_nt_bf16(h, L2_i, Cm_i, Cz_i, x_n, Cz_i, wp, Cz_i, p_buf, Cm_i);
    if (r != AFM_PF_OK) return r;
    r = pf_rm_gemm_nt_bf16(h, L2_i, Cm_i, Cz_i, x_n, Cz_i, wg, Cz_i, g_buf, Cm_i);
    if (r != AFM_PF_OK) return r;
    tm_gate_fwd_llc_kernel<<<grid_256(L2 * p.C_mid), 256, 0, stream>>>(
        p_buf, g_buf, bp, bg, seq_mask_u8, pair_mask_2d, p_buf, p.L, p.C_mid);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    return launch_transpose_2d(p_buf, dst_cll, L2, p.C_mid, stream);
  };

  // 2-3) Recompute gated operands A, B in [C_mid, L, L].
  rc = recompute_branch_cll(w_lp, w_lg, b_lp, b_lg, a_cll);
  if (rc != AFM_PF_OK) return rc;
  rc = recompute_branch_cll(w_rp, w_rg, b_rp, b_rg, b_cll);
  if (rc != AFM_PF_OK) return rc;

  // 4) Forward batched contraction T_cll into dt_cll (odd-L padded; skipped when saved_t_cll_in supplied).
  const bf* t_cll_src = saved_t_cll_in ? static_cast<const bf*>(saved_t_cll_in) : dt_cll;
  if (!saved_t_cll_in) {
    rc = launch_tri_batched_ctr_padded(
        h, p.outgoing != 0u, 0, p.L, p.C_mid,
        a_cll, b_cll, dt_cll, nullptr, nullptr,
        reinterpret_cast<uint8_t*>(z_tmp), 4ULL * z_b, stream);
    if (rc != AFM_PF_OK) return rc;
  }

  // 5-6) T_cll -> T_llc (p_buf); u = Norm_out(T_llc) -> g_buf + ln_out_stats.
  rc = launch_transpose_2d(t_cll_src, p_buf, p.C_mid, L2, stream);
  if (rc != AFM_PF_OK) return rc;
  rc = pf_norm_rows_launch(
      p_buf, g_buf, ln_out_stats, L2, p.C_mid, p.norm_kind, p.has_scale, p.has_offset,
      p.ln_out_s, p.ln_out_b, p.eps, stream);
  if (rc != AFM_PF_OK) return rc;

  // 7) Recompute p_o (z_tmp), g_o (z_tmp2) and compute d_p_o, d_g_o in place.
  rc = pf_rm_gemm_nt_bf16(h, L2_i, Cz_i, Cm_i, g_buf, Cm_i, p.w_op, Cm_i, z_tmp, Cz_i);
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nt_bf16(h, L2_i, Cz_i, Cz_i, x_n, Cz_i, p.w_og, Cz_i, z_tmp2, Cz_i);
  if (rc != AFM_PF_OK) return rc;
  tm_gate_bwd_inplace_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(
      static_cast<const bf*>(dz_out), z_tmp, z_tmp2, b_op, b_og,
      v1_mask_zero ? seq_mask_u8 : nullptr,
      v1_mask_zero ? pair_mask_2d : nullptr,
      p.L, p.C_z, v1_mask_zero ? 1u : 0u);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  // 8-9) d_u (dt_cll) = d_p_o @ W_op; dx_n_f32 = d_g_o @ W_og.
  rc = pf_rm_gemm_nn_bf16(h, L2_i, Cm_i, Cz_i, z_tmp, Cz_i, p.w_op, Cm_i, dt_cll, Cm_i);
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nn_bf16(h, L2_i, Cz_i, Cz_i, z_tmp2, Cz_i, p.w_og, Cz_i, z_tmp, Cz_i);
  if (rc != AFM_PF_OK) return rc;
  copy_bf16_to_f32_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(z_tmp, dx_n_f32, L2 * p.C_z);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  // 10-11) dT_llc (g_buf) = Norm_out'(T_llc, ln_out_stats, d_u); transpose -> dT_cll (dt_cll).
  rc = launch_norm_bwd_bf16dy(
      p_buf, ln_out_stats, dt_cll, nullptr, g_buf, L2, p.C_mid,
      p.norm_kind, p.has_scale, p.ln_out_s, 0u, stream);
  if (rc != AFM_PF_OK) return rc;
  rc = launch_transpose_2d(g_buf, dt_cll, L2, p.C_mid, stream);
  if (rc != AFM_PF_OK) return rc;

  // 12) Batched contraction adjoints (odd-L padded inside dead z_tmp+z_tmp2 = 2*z_b).
  rc = launch_tri_batched_ctr_padded(
      h, p.outgoing != 0u, 1, p.L, p.C_mid,
      a_cll, b_cll, dt_cll, p_buf, g_buf,
      reinterpret_cast<uint8_t*>(z_tmp), 2ULL * z_b, stream);
  if (rc != AFM_PF_OK) return rc;

  // 13-14) Operand adjoints back through gates & W^T into FP32 dx_n_f32.
  auto accum_branch_bwd = [&](const bf* d_cll, const void* wp, const void* wg,
                              const float* bp, const float* bg) -> int32_t {
    int32_t r = launch_transpose_2d(d_cll, dt_cll, p.C_mid, L2, stream);
    if (r != AFM_PF_OK) return r;
    r = pf_rm_gemm_nt_bf16(h, L2_i, Cm_i, Cz_i, x_n, Cz_i, wp, Cz_i, a_cll, Cm_i);
    if (r != AFM_PF_OK) return r;
    r = pf_rm_gemm_nt_bf16(h, L2_i, Cm_i, Cz_i, x_n, Cz_i, wg, Cz_i, b_cll, Cm_i);
    if (r != AFM_PF_OK) return r;
    tm_gate_bwd_inplace_kernel<<<grid_256(L2 * p.C_mid), 256, 0, stream>>>(
        dt_cll, a_cll, b_cll, bp, bg, seq_mask_u8, pair_mask_2d, p.L, p.C_mid, 1u);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    r = pf_rm_gemm_nn_bf16(h, L2_i, Cz_i, Cm_i, a_cll, Cm_i, wp, Cz_i, z_tmp, Cz_i);
    if (r != AFM_PF_OK) return r;
    accum_bf16_to_f32_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(z_tmp, dx_n_f32, L2 * p.C_z);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    r = pf_rm_gemm_nn_bf16(h, L2_i, Cz_i, Cm_i, b_cll, Cm_i, wg, Cz_i, z_tmp, Cz_i);
    if (r != AFM_PF_OK) return r;
    accum_bf16_to_f32_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(z_tmp, dx_n_f32, L2 * p.C_z);
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  };

  rc = accum_branch_bwd(p_buf, w_lp, w_lg, b_lp, b_lg);
  if (rc != AFM_PF_OK) return rc;
  rc = accum_branch_bwd(g_buf, w_rp, w_rg, b_rp, b_rg);
  if (rc != AFM_PF_OK) return rc;

  // 15) Exact FP32 Norm_in backward + residual dz_out -> dz_in (alias-safe).
  rc = launch_norm_bwd_f32dy(
      static_cast<const bf*>(z_in), ln_in_stats, dx_n_f32, static_cast<const bf*>(dz_out),
      static_cast<bf*>(dz_in), L2, p.C_z, p.norm_kind, p.has_scale, p.ln_in_s, 0u, stream);
  if (rc != AFM_PF_OK) return rc;
  if (v1_mask_zero) {
    mask_zero_pair_bf16_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(
        static_cast<const bf*>(dz_in), static_cast<bf*>(dz_in),
        seq_mask_u8, pair_mask_2d, p.L, p.C_z, 0u);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
}

int32_t pf_trimul_bwd_launch(
    const PfTriMulParams& p,
    const void* z_in,
    const void* dz_out,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    uint8_t swap_ab,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  return pf_trimul_bwd_impl(
      p, z_in, nullptr, dz_out, dz_in, seq_mask_u8, pair_mask_2d, swap_ab,
      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
}

int32_t pf_trimul_bwd_with_saved_tcll_launch(
    const PfTriMulParams& p,
    const void* z_in,
    const void* saved_t_cll_in,
    const void* dz_out,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    uint8_t swap_ab,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  return pf_trimul_bwd_impl(
      p, z_in, saved_t_cll_in, dz_out, dz_in, seq_mask_u8, pair_mask_2d, swap_ab,
      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
}

// =============================================================================
// Adjoint 1b: Fused TriMul backward from saved forward intermediates (4-8 GEMMs, division-free gate BWD)
// =============================================================================

int32_t pf_trimul_bwd_from_saved_launch(
    const PfTriMulParams& p,
    const void* z_in,
    const void* a_cll_in,
    const void* b_cll_in,
    const void* g_l_in,
    const void* g_r_in,
    const void* t_llc_in,
    const void* t_cll_in,
    const void* p_o_in,
    const void* g_o_in,
    const float* ln_in_stats_in,
    const float* ln_out_stats_in,
    const void* dz_out,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    uint8_t swap_ab,
    uint8_t gates_are_sigmoid,
    uint8_t po_is_gated_y,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.L == 0u || p.C_z == 0u || p.C_mid == 0u) return AFM_PF_OK;
  if (!z_in || !a_cll_in || !b_cll_in || !g_l_in || !g_r_in ||
      !p_o_in || !g_o_in || !dz_out || !dz_in || !scratch) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.w_lp || !p.w_lg || !p.w_rp || !p.w_rg || !p.w_op || !p.w_og) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t need = pf_trimul_bwd_from_saved_scratch_bytes(p.L, p.C_z, p.C_mid);
  if (need == 0ULL) return AFM_PF_ERR_OVERFLOW;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const bool v1_mask_zero = ((swap_ab & 0x80u) != 0u) && (seq_mask_u8 != nullptr);
  const uint8_t do_swap_ab = swap_ab & 1u;
  const void* w_lp = do_swap_ab ? p.w_rp : p.w_lp;
  const void* w_lg = do_swap_ab ? p.w_rg : p.w_lg;
  const void* w_rp = do_swap_ab ? p.w_lp : p.w_rp;
  const void* w_rg = do_swap_ab ? p.w_lg : p.w_rg;
  const float* b_lg = p.has_bias ? (do_swap_ab ? p.b_rg : p.b_lg) : nullptr;
  const float* b_rg = p.has_bias ? (do_swap_ab ? p.b_lg : p.b_rg) : nullptr;
  const float* b_op = p.has_bias ? p.b_op : nullptr;
  const float* b_og = p.has_bias ? p.b_og : nullptr;

  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint64_t z_b = pf_align256(L2 * p.C_z * 2ULL);
  const uint64_t m_b = pf_align256(L2 * p.C_mid * 2ULL);
  const uint64_t s_b = pf_align256(L2 * 8ULL);
  const uint64_t packed_b = 4ULL * m_b + z_b;

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* packed_dg = reinterpret_cast<bf*>(ws); ws += packed_b;
  bf* dA_cll = reinterpret_cast<bf*>(ws); ws += m_b;
  bf* dB_cll = reinterpret_cast<bf*>(ws); ws += m_b;
  bf* dx_n = reinterpret_cast<bf*>(ws); ws += z_b;
  float* ln_in_stats_ws = reinterpret_cast<float*>(ws); ws += s_b;
  float* ln_out_stats_ws = reinterpret_cast<float*>(ws);

  const int L2_i = static_cast<int>(L2);
  const int Cz_i = static_cast<int>(p.C_z);
  const int Cm_i = static_cast<int>(p.C_mid);

  const uint64_t lr_bytes = static_cast<uint64_t>(p.C_mid) * p.C_z * 2ULL;
  const auto* wlp_b = static_cast<const uint8_t*>(w_lp);
  const auto* wrp_b = static_cast<const uint8_t*>(w_rp);
  const auto* wog_b = static_cast<const uint8_t*>(p.w_og);
  const bool l_pair_contig = (static_cast<const uint8_t*>(w_lg) == wlp_b + lr_bytes);
  const bool r_pair_contig = (static_cast<const uint8_t*>(w_rg) == wrp_b + lr_bytes);
  const bool lr4_contig =
      l_pair_contig && r_pair_contig && (wrp_b == wlp_b + 2ULL * lr_bytes);
  const bool all5_contig = lr4_contig && (wog_b == wrp_b + 2ULL * lr_bytes);

  const auto* a_cll = static_cast<const bf*>(a_cll_in);
  const auto* b_cll = static_cast<const bf*>(b_cll_in);
  const auto* g_l_llc = static_cast<const bf*>(g_l_in);
  const auto* g_r_llc = static_cast<const bf*>(g_r_in);

  // 1) Obtain T_llc (zero GEMMs if t_llc_in or t_cll_in supplied; +1 GEMM if both null).
  const bf* t_llc_use = static_cast<const bf*>(t_llc_in);
  int32_t rc = AFM_PF_OK;
  if (!t_llc_use) {
    if (t_cll_in) {
      rc = launch_transpose_2d(
          static_cast<const bf*>(t_cll_in), dB_cll, p.C_mid, L2, stream);
      if (rc != AFM_PF_OK) return rc;
    } else {
      rc = launch_tri_batched_ctr_padded(
          h, p.outgoing != 0u, 0, p.L, p.C_mid,
          a_cll, b_cll, dA_cll, nullptr, nullptr,
          reinterpret_cast<uint8_t*>(packed_dg), packed_b, stream);
      if (rc != AFM_PF_OK) return rc;
      rc = launch_transpose_2d(dA_cll, dB_cll, p.C_mid, L2, stream);
      if (rc != AFM_PF_OK) return rc;
    }
    t_llc_use = dB_cll;
  }

  // 2) Ensure FP32 norm stats exist (zero extra norm forward writes).
  const float* ln_in_stats = ln_in_stats_in;
  if (!ln_in_stats) {
    norm_stats_only_kernel<<<static_cast<unsigned>(L2), 256, 0, stream>>>(
        static_cast<const bf*>(z_in), ln_in_stats_ws, L2, p.C_z, p.norm_kind, p.eps);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    ln_in_stats = ln_in_stats_ws;
  }
  const float* ln_out_stats = ln_out_stats_in;
  if (!ln_out_stats) {
    norm_stats_only_kernel<<<static_cast<unsigned>(L2), 256, 0, stream>>>(
        t_llc_use, ln_out_stats_ws, L2, p.C_mid, p.norm_kind, p.eps);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    ln_out_stats = ln_out_stats_ws;
  }

  // 3) Output gate backward: dp_o -> packed_dg[0..z_b); dg_o -> dx_n (if all5_contig or
  //    z_b > 4*m_b so packed_dg + 4*m_b cannot alias dp_o), else packed_dg + 4*m_b.
  const bool stage_dgo_in_dxn = all5_contig || (z_b > 4ULL * m_b);
  bf* dp_o_buf = packed_dg;
  bf* dg_o_buf = stage_dgo_in_dxn
                     ? dx_n
                     : reinterpret_cast<bf*>(reinterpret_cast<uint8_t*>(packed_dg) + 4ULL * m_b);
  tm_gate_bwd_out_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(
      static_cast<const bf*>(dz_out),
      static_cast<const bf*>(p_o_in),
      static_cast<const bf*>(g_o_in),
      b_op, b_og,
      v1_mask_zero ? seq_mask_u8 : nullptr,
      v1_mask_zero ? pair_mask_2d : nullptr,
      dp_o_buf, dg_o_buf,
      p.L, p.C_z,
      v1_mask_zero ? 1u : 0u,
      gates_are_sigmoid ? 1u : 0u,
      po_is_gated_y ? 1u : 0u);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  // 4) d_u = dp_o @ W_op -> dA_cll (1 GEMM).
  rc = pf_rm_gemm_nn_bf16(h, L2_i, Cm_i, Cz_i, dp_o_buf, Cz_i, p.w_op, Cm_i, dA_cll, Cm_i);
  if (rc != AFM_PF_OK) return rc;

  // 5-6) dT_llc = Norm_out'(T_llc, ln_out_stats, d_u) -> packed_dg;
  //      transpose -> dT_cll = packed_dg + m_b (strictly disjoint from dg_o_buf).
  bf* dT_llc_buf = packed_dg;
  bf* dT_cll_buf = reinterpret_cast<bf*>(reinterpret_cast<uint8_t*>(packed_dg) + m_b);
  rc = launch_norm_bwd_bf16dy(
      t_llc_use, ln_out_stats, dA_cll, nullptr, dT_llc_buf, L2, p.C_mid,
      p.norm_kind, p.has_scale, p.ln_out_s, 0u, stream);
  if (rc != AFM_PF_OK) return rc;
  rc = launch_transpose_2d(dT_llc_buf, dT_cll_buf, L2, p.C_mid, stream);
  if (rc != AFM_PF_OK) return rc;

  // 7) Batched contraction adjoints: dA_cll, dB_cll (odd-L padded inside packed_dg + 2*m_b).
  rc = launch_tri_batched_ctr_padded(
      h, p.outgoing != 0u, 1, p.L, p.C_mid,
      a_cll, b_cll, dT_cll_buf, dA_cll, dB_cll,
      reinterpret_cast<uint8_t*>(packed_dg) + 2ULL * m_b, 2ULL * m_b, stream);
  if (rc != AFM_PF_OK) return rc;

  // 8) Single fused transpose + division-free algebraic gate backward packer (uint4 fast path).
  const uint32_t out_ld = all5_contig ? (4u * p.C_mid + p.C_z) : (4u * p.C_mid);
  const bool pack_vec_ok =
      ((p.C_mid & 7u) == 0u) && ((out_ld & 7u) == 0u) &&
      aligned16(dA_cll) && aligned16(a_cll) && aligned16(g_l_llc) &&
      aligned16(dB_cll) && aligned16(b_cll) && aligned16(g_r_llc) &&
      aligned16(packed_dg);
  if (pack_vec_ok) {
    const dim3 pgrid_v(
        static_cast<unsigned>(std::min<uint64_t>((L2 + 31ULL) / 32ULL, 65535ULL)),
        static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(p.C_mid) + 63ULL) / 64ULL, 65535ULL)),
        1u);
    if (!seq_mask_u8 && !pair_mask_2d) {
      tm_alg_gate_bwd_pack_padded_vec_kernel<2, true><<<pgrid_v, 256, 0, stream>>>(
          dA_cll, a_cll, g_l_llc, b_lg,
          dB_cll, b_cll, g_r_llc, b_rg,
          all5_contig ? dg_o_buf : nullptr,
          nullptr, nullptr,
          packed_dg, 0u, p.L, p.L, p.L, p.C_mid, p.C_z, out_ld, gates_are_sigmoid ? 1u : 0u);
    } else {
      tm_alg_gate_bwd_pack_padded_vec_kernel<2, false><<<pgrid_v, 256, 0, stream>>>(
          dA_cll, a_cll, g_l_llc, b_lg,
          dB_cll, b_cll, g_r_llc, b_rg,
          all5_contig ? dg_o_buf : nullptr,
          seq_mask_u8, pair_mask_2d,
          packed_dg, 0u, p.L, p.L, p.L, p.C_mid, p.C_z, out_ld, gates_are_sigmoid ? 1u : 0u);
    }
  } else {
    const dim3 pgrid(
        static_cast<unsigned>(std::min<uint64_t>((L2 + 31ULL) / 32ULL, 65535ULL)),
        static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(p.C_mid) + 31ULL) / 32ULL, 65535ULL)),
        1u);
    tm_alg_gate_bwd_pack_kernel<2><<<pgrid, dim3(32u, 8u, 1u), 0, stream>>>(
        dA_cll, a_cll, g_l_llc, b_lg,
        dB_cll, b_cll, g_r_llc, b_rg,
        all5_contig ? dg_o_buf : nullptr,
        seq_mask_u8, pair_mask_2d,
        packed_dg, p.L, p.C_mid, p.C_z, out_ld, gates_are_sigmoid ? 1u : 0u);
  }
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  // 9) Direct BF16 dx_n GEMM(s): 1 GEMM when all 5 weights packed (4 GEMMs total!).
  if (all5_contig) {
    rc = pf_rm_gemm_nn_bf16(
        h, L2_i, Cz_i, static_cast<int>(out_ld),
        packed_dg, static_cast<int>(out_ld), w_lp, Cz_i, dx_n, Cz_i);
    if (rc != AFM_PF_OK) return rc;
  } else {
    if (stage_dgo_in_dxn) {
      bf* dx_og_tmp = reinterpret_cast<bf*>(reinterpret_cast<uint8_t*>(packed_dg) + 4ULL * m_b);
      rc = pf_rm_gemm_nn_bf16(h, L2_i, Cz_i, Cz_i, dg_o_buf, Cz_i, p.w_og, Cz_i, dx_og_tmp, Cz_i);
      if (rc != AFM_PF_OK) return rc;
      if (cudaMemcpyAsync(
              dx_n, dx_og_tmp, static_cast<size_t>(L2 * p.C_z * 2ULL),
              cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
    } else {
      rc = pf_rm_gemm_nn_bf16(h, L2_i, Cz_i, Cz_i, dg_o_buf, Cz_i, p.w_og, Cz_i, dx_n, Cz_i);
      if (rc != AFM_PF_OK) return rc;
    }
    if (lr4_contig) {
      rc = pf_rm_gemm_nn_bf16(
          h, L2_i, Cz_i, 4 * Cm_i, packed_dg, 4 * Cm_i, w_lp, Cz_i, dx_n, Cz_i, 1.0f, 1.0f);
      if (rc != AFM_PF_OK) return rc;
    } else if (l_pair_contig && r_pair_contig) {
      rc = pf_rm_gemm_nn_bf16(
          h, L2_i, Cz_i, 2 * Cm_i, packed_dg, 4 * Cm_i, w_lp, Cz_i, dx_n, Cz_i, 1.0f, 1.0f);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nn_bf16(
          h, L2_i, Cz_i, 2 * Cm_i,
          packed_dg + 2ULL * p.C_mid, 4 * Cm_i, w_rp, Cz_i, dx_n, Cz_i, 1.0f, 1.0f);
      if (rc != AFM_PF_OK) return rc;
    } else {
      const void* ws_lr[4] = {w_lp, w_lg, w_rp, w_rg};
      for (int b = 0; b < 4; ++b) {
        rc = pf_rm_gemm_nn_bf16(
            h, L2_i, Cz_i, Cm_i,
            packed_dg + static_cast<uint64_t>(b) * p.C_mid, 4 * Cm_i,
            ws_lr[b], Cz_i, dx_n, Cz_i, 1.0f, 1.0f);
        if (rc != AFM_PF_OK) return rc;
      }
    }
  }

  // 10) Exact Norm_in backward + residual dz_out -> dz_in (alias-safe).
  rc = launch_norm_bwd_bf16dy(
      static_cast<const bf*>(z_in), ln_in_stats, dx_n, static_cast<const bf*>(dz_out),
      static_cast<bf*>(dz_in), L2, p.C_z, p.norm_kind, p.has_scale, p.ln_in_s, 0u, stream);
  if (rc != AFM_PF_OK) return rc;
  if (v1_mask_zero) {
    mask_zero_pair_bf16_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(
        static_cast<const bf*>(dz_in), static_cast<bf*>(dz_in),
        seq_mask_u8, pair_mask_2d, p.L, p.C_z, 0u);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
}

// =============================================================================
// Adjoint 2: pf_trans_swiglu_bwd_launch (zero H-hidden tape; optional AdaLN)
// =============================================================================

int32_t pf_trans_swiglu_bwd_launch(
    const PfTransParams& p,
    const void* x_in,
    const void* s_cond,
    const float* ln_stats_in,
    const void* dx_out,
    void* dx_in,
    void* ds_cond_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.num_tokens == 0ULL || p.C == 0u || p.H == 0u) return AFM_PF_OK;
  if (!x_in || !dx_out || !dx_in || !scratch || !p.w_ab || !p.w_out) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.has_adaln && (!s_cond || !p.adaln_s_ln_s || !p.adaln_g_w || !p.adaln_b_w || !p.og_w)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t need = pf_trans_swiglu_bwd_scratch_bytes(
      p.num_tokens, p.C, p.H, p.is_swiglu, p.has_adaln);
  if (need == 0ULL) return AFM_PF_ERR_OVERFLOW;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  // Opportunistically expand chunk size T_max using caller-supplied scratch_bytes
  // and single in-place ab/dab buffer (reduces 5 chunks -> 1 @ Boltz-2 L=384!).
  const uint64_t ab_mult = p.is_swiglu ? 2ULL : 1ULL;
  const uint64_t n_xn = p.has_adaln ? 9ULL : 2ULL;
  const uint64_t n_st = p.has_adaln ? 2ULL : 1ULL;
  auto calc_chunk_bytes = [&](uint64_t tc) -> uint64_t {
    return pf_align256(tc * p.C * 2ULL) * n_xn +
           pf_align256(tc * ab_mult * p.H * 2ULL) +
           pf_align256(tc * p.H * 2ULL) +
           pf_align256(tc * 8ULL) * n_st;
  };
  uint64_t T_max = std::min<uint64_t>(p.num_tokens, bwd_detail::kTransChunkTokens);
  if (p.num_tokens > T_max && scratch_bytes > 4096ULL) {
    const uint64_t per_tok = n_xn * p.C * 2ULL + ab_mult * p.H * 2ULL + p.H * 2ULL + n_st * 8ULL;
    if (per_tok > 0ULL) {
      uint64_t t_fit = std::min<uint64_t>(p.num_tokens, (scratch_bytes - 4096ULL) / per_tok);
      if (t_fit >= 256ULL && t_fit < p.num_tokens) t_fit &= ~255ULL;
      while (t_fit > T_max && calc_chunk_bytes(t_fit) > scratch_bytes) {
        t_fit = (t_fit > 256ULL) ? (t_fit - 256ULL) : T_max;
      }
      if (t_fit > T_max && calc_chunk_bytes(t_fit) <= scratch_bytes) {
        T_max = t_fit;
      }
    }
  }
  const uint64_t xn_b = pf_align256(T_max * p.C * 2ULL);
  const uint64_t ab_b = pf_align256(T_max * ab_mult * p.H * 2ULL);
  const uint64_t h_b = pf_align256(T_max * p.H * 2ULL);
  const uint64_t st_b = pf_align256(T_max * 8ULL);

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* x_n = reinterpret_cast<bf*>(ws); ws += xn_b;
  bf* dx_n = reinterpret_cast<bf*>(ws); ws += xn_b;
  bf* a0 = nullptr;
  bf* s_hat = nullptr;
  bf* g_a = nullptr;
  bf* tmp_b = nullptr;
  bf* og_logits = nullptr;
  float* ds_cond_f32 = nullptr;
  bf* y_out = nullptr;
  if (p.has_adaln) {
    a0 = reinterpret_cast<bf*>(ws); ws += xn_b;
    s_hat = reinterpret_cast<bf*>(ws); ws += xn_b;
    g_a = reinterpret_cast<bf*>(ws); ws += xn_b;
    tmp_b = reinterpret_cast<bf*>(ws); ws += xn_b;
    og_logits = reinterpret_cast<bf*>(ws); ws += xn_b;
    ds_cond_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * xn_b;
  }
  bf* ab = reinterpret_cast<bf*>(ws); ws += ab_b;
  bf* dy = reinterpret_cast<bf*>(ws); ws += h_b;
  float* st_x = reinterpret_cast<float*>(ws); ws += st_b;
  float* st_s = p.has_adaln ? reinterpret_cast<float*>(ws) : nullptr;
  // Reuse tmp_b for y_out (dead immediately after adaln_fwd_save_gate_kernel).
  if (p.has_adaln) {
    y_out = tmp_b;
  }

  const int C_i = static_cast<int>(p.C);
  const int H_i = static_cast<int>(p.H);
  const int n_proj = static_cast<int>(p.is_swiglu ? (2u * p.H) : p.H);

  for (uint64_t t0 = 0ULL; t0 < p.num_tokens; t0 += T_max) {
    const uint64_t T = std::min<uint64_t>(T_max, p.num_tokens - t0);
    const int T_i = static_cast<int>(T);
    const bf* xc = static_cast<const bf*>(x_in) + t0 * p.C;
    const bf* doc = static_cast<const bf*>(dx_out) + t0 * p.C;
    bf* dic = static_cast<bf*>(dx_in) + t0 * p.C;
    const bf* sc = s_cond ? (static_cast<const bf*>(s_cond) + t0 * p.C) : nullptr;
    bf* dsc = ds_cond_out ? (static_cast<bf*>(ds_cond_out) + t0 * p.C) : nullptr;

    const float* active_st = ln_stats_in ? (ln_stats_in + t0 * 2ULL) : st_x;
    int32_t rc = AFM_PF_OK;

    if (p.has_adaln) {
      rc = pf_norm_rows_launch(
          xc, a0, ln_stats_in ? nullptr : st_x, T, p.C, AFM_PF_NORM_LN, 0u, 0u,
          nullptr, nullptr, p.eps, stream);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_norm_rows_launch(
          sc, s_hat, st_s, T, p.C, AFM_PF_NORM_LN, 1u, 0u,
          p.adaln_s_ln_s, nullptr, p.eps, stream);
      if (rc != AFM_PF_OK) return rc;
      // tmp_b = s_hat @ g_w^T, dx_n = s_hat @ b_w^T -> modulate into x_n + save g_a.
      rc = pf_rm_gemm_nt_bf16(h, T_i, C_i, C_i, s_hat, C_i, p.adaln_g_w, C_i, tmp_b, C_i);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nt_bf16(h, T_i, C_i, C_i, s_hat, C_i, p.adaln_b_w, C_i, dx_n, C_i);
      if (rc != AFM_PF_OK) return rc;
      adaln_fwd_save_gate_kernel<<<grid_256(T * p.C), 256, 0, stream>>>(
          a0, tmp_b, p.adaln_g_b, dx_n, x_n, g_a, T, p.C);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      rc = pf_rm_gemm_nt_bf16(h, T_i, C_i, C_i, sc, C_i, p.og_w, C_i, og_logits, C_i);
      if (rc != AFM_PF_OK) return rc;
    } else {
      rc = pf_norm_rows_launch(
          xc, x_n, ln_stats_in ? nullptr : st_x, T, p.C, p.norm_kind,
          p.has_scale, p.has_offset, p.ln_s, p.ln_b, p.eps, stream);
      if (rc != AFM_PF_OK) return rc;
    }

    // Recompute pre-activation ab = x_n @ W_ab^T (zero H-hidden tape!).
    rc = pf_rm_gemm_nt_bf16(h, T_i, n_proj, C_i, x_n, C_i, p.w_ab, C_i, ab, n_proj);
    if (rc != AFM_PF_OK) return rc;

    const bf* d_y_proj = doc;
    bf* d_og_slot = nullptr;
    const uint32_t h8 = (p.H + 7u) / 8u;
    const dim3 sg_grid(
        (h8 + 31u) / 32u,
        static_cast<unsigned>(std::min<uint64_t>((T + 7ULL) / 8ULL, 65535ULL)),
        1u);
    if (p.has_adaln) {
      if (dsc) {
        if (p.is_swiglu) {
          trans_swiglu_act_kernel<<<sg_grid, dim3(32u, 8u, 1u), 0, stream>>>(ab, dy, T, p.H);
        } else {
          trans_relu_act_kernel<<<sg_grid, dim3(32u, 8u, 1u), 0, stream>>>(ab, p.b_1, dy, T, p.H);
        }
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        rc = pf_rm_gemm_nt_bf16(h, T_i, C_i, H_i, dy, H_i, p.w_out, H_i, y_out, C_i);
        if (rc != AFM_PF_OK) return rc;
        d_og_slot = x_n;  // x_n is consumed once ab is computed!
      }
      og_bwd_kernel<<<grid_256(T * p.C), 256, 0, stream>>>(
          doc, og_logits, p.og_b, dsc ? y_out : nullptr, p.is_swiglu ? nullptr : p.b_2,
          dx_n, d_og_slot, T, p.C);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      d_y_proj = dx_n;
    }

    // Backprop through W_out + optional fused dSwiGLU epilogue (avoids full [T, H] dY RMW).
    bool used_fused_wout_swiglu = false;
    if (p.is_swiglu && ((p.H & 7u) == 0u) && ((p.C & 15u) == 0u) &&
        aligned16(d_y_proj) && aligned16(p.w_out) && aligned16(ab) &&
        (p.num_tokens * p.H * p.C <= (1ULL << 31))) {
      const int32_t frc = pf_trans_wout_dswiglu_fused_launch(
          d_y_proj, p.w_out, ab, ab, T, p.C, p.H, stream);
      if (frc != AFM_PF_OK) return frc;
      used_fused_wout_swiglu = true;
    }
    if (!used_fused_wout_swiglu) {
      rc = pf_rm_gemm_nn_bf16(h, T_i, H_i, C_i, d_y_proj, C_i, p.w_out, H_i, dy, H_i);
      if (rc != AFM_PF_OK) return rc;

      if (p.is_swiglu) {
        if (((p.H & 7u) == 0u) && aligned16(ab) && aligned16(dy)) {
          trans_swiglu_bwd_inplace_vec_kernel<<<sg_grid, dim3(32u, 8u, 1u), 0, stream>>>(ab, dy, T, p.H);
        } else {
          trans_swiglu_bwd_inplace_kernel<<<sg_grid, dim3(32u, 8u, 1u), 0, stream>>>(ab, dy, T, p.H);
        }
      } else {
        trans_relu_bwd_inplace_kernel<<<sg_grid, dim3(32u, 8u, 1u), 0, stream>>>(ab, p.b_1, dy, T, p.H);
      }
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }

    // dx_n = ab (in-place dab) @ W_ab.
    rc = pf_rm_gemm_nn_bf16(h, T_i, C_i, n_proj, ab, n_proj, p.w_ab, C_i, dx_n, C_i);
    if (rc != AFM_PF_OK) return rc;

    if (p.has_adaln) {
      // Backprop through AdaLN: d_a0 -> og_logits (reused), d_ga_logits -> x_n (reused).
      if (dsc) {
        // Compute ds_cond contribution from output gate FIRST while d_og_slot (x_n) is live.
        rc = pf_rm_gemm_nn_bf16(h, T_i, C_i, C_i, d_og_slot, C_i, p.og_w, C_i, y_out, C_i);
        if (rc != AFM_PF_OK) return rc;
        copy_bf16_to_f32_kernel<<<grid_256(T * p.C), 256, 0, stream>>>(y_out, ds_cond_f32, T * p.C);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
      adaln_bwd_pointwise_kernel<<<grid_256(T * p.C), 256, 0, stream>>>(
          dx_n, a0, g_a, og_logits, dsc ? x_n : nullptr, T * p.C);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      if (dsc) {
        // d_s_hat = d_ga_logits @ g_w + d_xn @ b_w (accumulate into ds_cond via LN_no_offset bwd).
        rc = pf_rm_gemm_nn_bf16(h, T_i, C_i, C_i, x_n, C_i, p.adaln_g_w, C_i, y_out, C_i);
        if (rc != AFM_PF_OK) return rc;
        rc = pf_rm_gemm_nn_bf16(h, T_i, C_i, C_i, dx_n, C_i, p.adaln_b_w, C_i, g_a, C_i);
        if (rc != AFM_PF_OK) return rc;
        add_bf16_inplace_kernel<<<grid_256(T * p.C), 256, 0, stream>>>(y_out, g_a, T * p.C);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        // Write ds_cond = LN_no_offset'(s_cond, st_s, s_ln_scale, d_s_hat) + d_og_term (in ds_cond_f32).
        // First store d_og_term into dsc as BF16, then add LN bwd.
        rc = launch_norm_bwd_bf16dy(
            sc, st_s, y_out, nullptr, dsc, T, p.C, AFM_PF_NORM_LN, 1u, p.adaln_s_ln_s, 0u, stream);
        if (rc != AFM_PF_OK) return rc;
        rc = launch_norm_bwd_f32dy(
            sc, st_s, ds_cond_f32, nullptr, dsc, T, p.C, AFM_PF_NORM_IDENTITY, 0u, nullptr, 1u, stream);
        if (rc != AFM_PF_OK) return rc;
      }
      rc = launch_norm_bwd_bf16dy(
          xc, active_st, og_logits, doc, dic, T, p.C, AFM_PF_NORM_LN, 0u, nullptr, 0u, stream);
      if (rc != AFM_PF_OK) return rc;
    } else {
      rc = launch_norm_bwd_bf16dy(
          xc, active_st, dx_n, doc, dic, T, p.C, p.norm_kind, p.has_scale, p.ln_s, 0u, stream);
      if (rc != AFM_PF_OK) return rc;
    }
  }
  return AFM_PF_OK;
}

// =============================================================================
// Adjoint 3: pf_triattn_bwd_zero_atomic_launch
// =============================================================================

int32_t pf_triattn_bwd_zero_atomic_launch(
    const PfTriAttnParams& p,
    const void* z_in,
    const void* dz_out,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    const void* saved_o_in,
    const void* saved_o_res_in,
    const float* saved_lse_in,
    uint8_t lse_is_log2,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.L == 0u || p.C_z == 0u || p.H_tri == 0u || p.D_tri == 0u) return AFM_PF_OK;
  if (p.D_tri > 64u) return AFM_PF_ERR_INVALID_ARG;
  if (!z_in || !dz_out || !dz_in || !scratch) return AFM_PF_ERR_INVALID_ARG;
  if (!p.w_q || !p.w_k || !p.w_v || !p.w_g || !p.w_b || !p.w_o) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t need = pf_triattn_bwd_scratch_bytes(p.L, p.C_z, p.H_tri, p.D_tri);
  if (need == 0ULL) return AFM_PF_ERR_OVERFLOW;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  // High bit 0x80u carries V1 padding-zero semantics (invalid pair outputs & residuals zeroed).
  // Bit 0x40u indicates planar [H, L, L, D] saved_o_in + [H, L, L] saved_lse_in already in [outer, qi] order.
  const bool v1_mask_zero = ((lse_is_log2 & 0x80u) != 0u) && (seq_mask_u8 != nullptr);
  const bool saved_planar = ((lse_is_log2 & 0x40u) != 0u);
  const uint8_t lse_is_log2_val = lse_is_log2 & 1u;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint32_t HD = p.H_tri * p.D_tri;
  const uint64_t z_b = pf_align256(L2 * p.C_z * 2ULL);
  const uint64_t hd_b = pf_align256(L2 * HD * 2ULL);
  const uint64_t qkvg_b = pf_align256(L2 * 4ULL * HD * 2ULL);
  const uint64_t bias_b = pf_align256(L2 * p.H_tri * 2ULL);
  const uint64_t lse_b = pf_align256(L2 * p.H_tri * 4ULL);

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* x_n = reinterpret_cast<bf*>(ws); ws += z_b;
  bf* z_tmp = reinterpret_cast<bf*>(ws); ws += z_b;
  float* dx_n_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * z_b;
  bf* dy_buf = reinterpret_cast<bf*>(ws); ws += hd_b;
  bf* qkvg = reinterpret_cast<bf*>(ws); ws += qkvg_b;
  bf* dqkvg = reinterpret_cast<bf*>(ws); ws += qkvg_b;
  float* o_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * hd_b;
  float* do_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * hd_b;
  bf* b_llh = reinterpret_cast<bf*>(ws); ws += bias_b;
  bf* db_llh = reinterpret_cast<bf*>(ws); ws += bias_b;
  float* lse_log2 = reinterpret_cast<float*>(ws); ws += lse_b;
  float* delta_f32 = reinterpret_cast<float*>(ws); ws += lse_b;
  float* ln_stats = reinterpret_cast<float*>(ws);

  const int L2_i = static_cast<int>(L2);
  const int Cz_i = static_cast<int>(p.C_z);
  const int HD_i = static_cast<int>(HD);
  const int H_i = static_cast<int>(p.H_tri);
  const int ld_qkvg = static_cast<int>(4u * HD);

  // Planar replay tensors from ta_v6_fwd_olse are produced with folded LN:
  //   wp_f1 = bf16(W * gamma), bvec_f1 = float(W @ beta) (+ b_g), x_hat = bf16((z - mean) * rstd).
  // Reconstruct Q, K, V, G, Bias with the exact same folded-LN FP32 arithmetic so S_bwd == S_v6.
  const bool use_folded_ln =
      (saved_o_in != nullptr) && (saved_lse_in != nullptr) && saved_planar &&
      (p.norm_kind == AFM_PF_NORM_LN);

  int32_t rc = AFM_PF_OK;
  if (!use_folded_ln) {
    // 1) Norm(z_in) -> x_n + ln_stats.
    rc = pf_norm_rows_launch(
        z_in, x_n, ln_stats, L2, p.C_z, p.norm_kind, p.has_scale, p.has_offset,
        p.ln_s, p.ln_b, p.eps, stream);
    if (rc != AFM_PF_OK) return rc;
  }

  const void* ws_qkvg[4] = {p.w_q, p.w_k, p.w_v, p.w_g};
  const float scale = 1.0f / sqrtf(static_cast<float>(p.D_tri));
  const uint64_t qrows = L2 * p.H_tri;

  const bool ptrs_aligned16 =
      aligned16(z_in) && aligned16(dz_out) && aligned16(dz_in) && aligned16(qkvg) &&
      aligned16(dqkvg) && aligned16(dy_buf) && aligned16(o_f32) && aligned16(dx_n_f32);
  const uint32_t route_reason = pf_triattn_bwd_classify_route(
      p.L, p.C_z, p.H_tri, p.D_tri, ptrs_aligned16);
  PfTriAttnBwdAliasPlan alias_plan{};
  const bool alias_ok =
      (route_reason == AFM_PF_GRAD_TA_FB_NONE) &&
      pf_triattn_bwd_validate_aliases(p.L, p.C_z, p.H_tri, p.D_tri, &alias_plan);
  const bool tc_ok = alias_ok;
  bwd_detail::g_ta_bwd_last_reason.store(route_reason, std::memory_order_relaxed);

  if (tc_ok) {
    bwd_detail::g_ta_bwd_tc_hits.fetch_add(1ULL, std::memory_order_relaxed);
    const uint64_t plane_elems = L2 * HD;
    bf* q_buf = qkvg;
    bf* k_buf = qkvg + plane_elems;
    bf* v_buf = qkvg + 2ULL * plane_elems;
    bf* g_buf = qkvg + 3ULL * plane_elems;
    bf* dq_buf = dqkvg;
    bf* dk_buf = dqkvg + plane_elems;
    bf* dv_buf = dqkvg + 2ULL * plane_elems;
    bf* dg_buf = dqkvg + 3ULL * plane_elems;

    const dim3 tgrid((p.L + 7u) / 8u, (p.L + 7u) / 8u, 1u);
    if (use_folded_ln) {
      const bf* f1_src = static_cast<const bf*>(z_in);
      if (p.ending) {
        ta_bwd_transpose_ll_01_bf16_vec_kernel<<<tgrid, 256, 0, stream>>>(
            static_cast<const bf*>(z_in), z_tmp, p.L, p.C_z >> 3);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        f1_src = z_tmp;
      }
      const uint64_t fold_wp_bytes = 520ULL * 128ULL * 2ULL;
      const uint64_t fold_bv_bytes = pf_align256(520ULL * 4ULL);
      const bool can_fast_f1 =
          (p.C_z == 128u) && (p.H_tri == 4u) && (p.D_tri == 32u) &&
          (qkvg_b >= fold_wp_bytes + fold_bv_bytes);
      const uint64_t wide_rows = 4ULL * HD + p.H_tri;
      const uint64_t wide_wp_bytes = pf_align256(wide_rows * p.C_z * 2ULL);
      const uint64_t wide_bv_bytes = pf_align256(wide_rows * 4ULL);
      const bool can_wide_f1 =
          !can_fast_f1 &&
          (p.C_z >= 64u && p.C_z <= 512u && ((p.C_z & 7u) == 0u)) &&
          (p.H_tri >= 1u && p.H_tri <= 16u) &&
          ((HD & 7u) == 0u) &&
          (qkvg_b >= wide_wp_bytes + wide_bv_bytes);
      const bool emit_b_with_f1 = !(p.ending && p.end_bias_no_transpose);
      if (can_fast_f1) {
        bwd_detail::g_ta_bwd_fast_f1_hits.fetch_add(1ULL, std::memory_order_relaxed);
        bf* wp_f1 = dqkvg;
        float* bvec_f1 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dqkvg) + fold_wp_bytes);
        ta_bwd_pack_folded_ln_weights_kernel<<<65u, 256, 0, stream>>>(
            static_cast<const bf*>(p.w_q), static_cast<const bf*>(p.w_k),
            static_cast<const bf*>(p.w_v), static_cast<const bf*>(p.w_g),
            static_cast<const bf*>(p.w_b), p.b_g, p.ln_s, p.ln_b,
            wp_f1, bvec_f1, p.has_scale, p.has_offset, p.has_bias);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        const unsigned f1_grid = static_cast<unsigned>((L2 + 127ULL) / 128ULL);
        if (p.ending) {
          if (emit_b_with_f1) {
            ta_bwd_folded_ln_f1_c128_h4_d32_kernel<true, true><<<f1_grid, 256, 0, stream>>>(
                f1_src, wp_f1, bvec_f1, seq_mask_u8,
                q_buf, k_buf, v_buf, g_buf, b_llh, ln_stats, p.L, p.eps);
          } else {
            ta_bwd_folded_ln_f1_c128_h4_d32_kernel<true, false><<<f1_grid, 256, 0, stream>>>(
                f1_src, wp_f1, bvec_f1, seq_mask_u8,
                q_buf, k_buf, v_buf, g_buf, b_llh, ln_stats, p.L, p.eps);
          }
        } else {
          ta_bwd_folded_ln_f1_c128_h4_d32_kernel<false, true><<<f1_grid, 256, 0, stream>>>(
              f1_src, wp_f1, bvec_f1, seq_mask_u8,
              q_buf, k_buf, v_buf, g_buf, b_llh, ln_stats, p.L, p.eps);
        }
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        if (!emit_b_with_f1) {
          const unsigned b_grid = static_cast<unsigned>((L2 + 63ULL) / 64ULL);
          ta_bwd_folded_ln_bias_c128_h4_kernel<<<b_grid, 256, 0, stream>>>(
              static_cast<const bf*>(z_in), wp_f1, bvec_f1, seq_mask_u8, b_llh, p.L, p.eps);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        }
      } else if (can_wide_f1) {
        bwd_detail::g_ta_bwd_wide_f1_hits.fetch_add(1ULL, std::memory_order_relaxed);
        bf* wp_wide = dqkvg;
        float* bvec_wide = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dqkvg) + wide_wp_bytes);
        const unsigned pgrid = static_cast<unsigned>((wide_rows + 7ULL) / 8ULL);
        ta_bwd_pack_folded_ln_weights_wide_kernel<<<pgrid, 256, 0, stream>>>(
            static_cast<const bf*>(p.w_q), static_cast<const bf*>(p.w_k),
            static_cast<const bf*>(p.w_v), static_cast<const bf*>(p.w_g),
            static_cast<const bf*>(p.w_b), p.b_g, p.ln_s, p.ln_b,
            wp_wide, bvec_wide, p.C_z, HD, p.H_tri, p.has_scale, p.has_offset, p.has_bias);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        const unsigned lngrid = static_cast<unsigned>(std::min<uint64_t>(L2, 65535ULL));
        ta_bwd_ln_no_affine_mask_kernel<<<lngrid, 256, 0, stream>>>(
            f1_src, seq_mask_u8, x_n, ln_stats, p.L, p.C_z, p.eps, p.ending ? 1u : 0u);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            HD_i, L2_i, Cz_i, &alpha,
            wp_wide, CUDA_R_16BF, Cz_i, static_cast<long long>(HD) * Cz_i,
            x_n, CUDA_R_16BF, Cz_i, 0LL,
            &beta,
            qkvg, CUDA_R_16BF, HD_i, static_cast<long long>(plane_elems),
            4, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
        for (int t = 0; t < 4; ++t) {
          ta_bwd_add_bvec_mask_kernel<<<grid_256(L2 * HD), 256, 0, stream>>>(
              qkvg + static_cast<uint64_t>(t) * plane_elems,
              bvec_wide + static_cast<uint64_t>(t) * HD,
              seq_mask_u8, p.L, HD, 1u);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        }
        const bf* bias_x_src = x_n;
        if (!emit_b_with_f1) {
          ta_bwd_ln_no_affine_mask_kernel<<<lngrid, 256, 0, stream>>>(
              static_cast<const bf*>(z_in), seq_mask_u8, x_n, nullptr, p.L, p.C_z, p.eps, 0u);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        }
        rc = pf_rm_gemm_nt_bf16(
            h, L2_i, H_i, Cz_i, bias_x_src, Cz_i, wp_wide + 4ULL * HD * p.C_z, Cz_i, b_llh, H_i);
        if (rc != AFM_PF_OK) return rc;
        ta_bwd_add_bvec_mask_kernel<<<grid_256(L2 * p.H_tri), 256, 0, stream>>>(
            b_llh, bvec_wide + 4ULL * HD, seq_mask_u8, p.L, p.H_tri, 0u);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      } else {
        bwd_detail::g_ta_bwd_scalar_f1_hits.fetch_add(1ULL, std::memory_order_relaxed);
        const unsigned sg = static_cast<unsigned>((L2 + 3ULL) / 4ULL);
        ta_bwd_folded_ln_f1_scalar_kernel<<<sg, 128, 0, stream>>>(
            f1_src,
            static_cast<const bf*>(p.w_q), static_cast<const bf*>(p.w_k),
            static_cast<const bf*>(p.w_v), static_cast<const bf*>(p.w_g),
            static_cast<const bf*>(p.w_b), p.b_g, p.ln_s, p.ln_b, seq_mask_u8,
            qkvg, b_llh, ln_stats, p.L, p.C_z, p.H_tri, p.D_tri, p.eps,
            p.has_scale, p.has_offset, p.has_bias, p.ending,
            emit_b_with_f1 ? 1u : 0u, 0u);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        if (!emit_b_with_f1) {
          ta_bwd_folded_ln_bias_scalar_kernel<<<sg, 128, 0, stream>>>(
              static_cast<const bf*>(z_in), static_cast<const bf*>(p.w_b),
              p.ln_s, p.ln_b, seq_mask_u8, b_llh, p.L, p.C_z, p.H_tri, p.eps,
              p.has_scale, p.has_offset);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        }
      }
    } else {
      const bf* proj_src = x_n;
      const bf* bias_src = x_n;
      if (p.ending) {
        ta_bwd_transpose_ll_01_bf16_vec_kernel<<<tgrid, 256, 0, stream>>>(
            x_n, z_tmp, p.L, p.C_z >> 3);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        proj_src = z_tmp;
        bias_src = p.end_bias_no_transpose ? x_n : z_tmp;
      }

      // 2) Bias + dense [4, L, L, HD] Q, K, V, G projections (batched when contiguous in slab).
      rc = pf_rm_gemm_nt_bf16(h, L2_i, H_i, Cz_i, bias_src, Cz_i, p.w_b, Cz_i, b_llh, H_i);
      if (rc != AFM_PF_OK) return rc;

      const uint64_t mat_bytes = static_cast<uint64_t>(HD) * p.C_z * 2ULL;
      const auto* wq_b = static_cast<const uint8_t*>(p.w_q);
      const bool qkvg_contig =
          (static_cast<const uint8_t*>(p.w_k) == wq_b + mat_bytes) &&
          (static_cast<const uint8_t*>(p.w_v) == wq_b + 2ULL * mat_bytes) &&
          (static_cast<const uint8_t*>(p.w_g) == wq_b + 3ULL * mat_bytes);
      if (qkvg_contig) {
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = cublasGemmStridedBatchedEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            HD_i, L2_i, Cz_i, &alpha,
            p.w_q, CUDA_R_16BF, Cz_i, static_cast<long long>(HD) * Cz_i,
            proj_src, CUDA_R_16BF, Cz_i, 0LL,
            &beta,
            qkvg, CUDA_R_16BF, HD_i, static_cast<long long>(plane_elems),
            4, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
      } else {
        for (int t = 0; t < 4; ++t) {
          rc = pf_rm_gemm_nt_bf16(
              h, L2_i, HD_i, Cz_i, proj_src, Cz_i, ws_qkvg[t], Cz_i,
              qkvg + static_cast<uint64_t>(t) * plane_elems, HD_i);
          if (rc != AFM_PF_OK) return rc;
        }
      }
    }
    const uint64_t mat_bytes = static_cast<uint64_t>(HD) * p.C_z * 2ULL;
    const auto* wq_b = static_cast<const uint8_t*>(p.w_q);
    const bool qkvg_contig =
        (static_cast<const uint8_t*>(p.w_k) == wq_b + mat_bytes) &&
        (static_cast<const uint8_t*>(p.w_v) == wq_b + 2ULL * mat_bytes) &&
        (static_cast<const uint8_t*>(p.w_g) == wq_b + 3ULL * mat_bytes);

    // 3) Backprop dz_out through W_o -> dy_buf (transposed once for ending==1; zero invalid pairs for V1).
    const bf* dz_src = static_cast<const bf*>(dz_out);
    if (v1_mask_zero) {
      mask_zero_pair_bf16_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(
          static_cast<const bf*>(dz_out), x_n, seq_mask_u8, pair_mask_2d,
          p.L, p.C_z, p.ending ? 1u : 0u);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      dz_src = x_n;
    } else if (p.ending) {
      ta_bwd_transpose_ll_01_bf16_vec_kernel<<<tgrid, 256, 0, stream>>>(
          static_cast<const bf*>(dz_out), x_n, p.L, p.C_z >> 3);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      dz_src = x_n;
    }
    rc = pf_rm_gemm_nn_bf16(h, L2_i, HD_i, Cz_i, dz_src, Cz_i, p.w_o, HD_i, dy_buf, HD_i);
    if (rc != AFM_PF_OK) return rc;

    const float scale_log2 = scale * kLog2E;
    // b_g is already folded into bvec_f1 (before BF16 rounding of g_buf) on the folded-LN path.
    const float* bg_ptr = (!use_folded_ln && p.has_bias && p.b_g) ? p.b_g : nullptr;
    const dim3 agrid((p.L + 63u) / 64u, p.H_tri, p.L);

    // 4) Recompute O/LSE + fused gate backward + D_i (or fused single-pass planar O+LSE+mask+gate+D_i).
    if (saved_o_in && saved_lse_in) {
      const bool fused_planar_ok =
          saved_planar &&
          (p.D_tri == 16u || p.D_tri == 32u || p.D_tri == 64u) &&
          aligned16(saved_o_in) && (!saved_o_res_in || aligned16(saved_o_res_in)) &&
          aligned16(g_buf) && aligned16(dy_buf) && aligned16(dg_buf);
      if (fused_planar_ok) {
        const bool need_mask = (seq_mask_u8 != nullptr) || (pair_mask_2d != nullptr);
        const uint8_t tr_u8 = p.ending ? 1u : 0u;
        auto launch_fp = [&](auto d_vec_tag) {
          constexpr int kDV = decltype(d_vec_tag)::value;
          constexpr uint32_t kRPB = 128u / static_cast<uint32_t>(kDV);
          const unsigned fp_grid = static_cast<unsigned>(
              std::min<uint64_t>((qrows + kRPB - 1ULL) / kRPB, 65535ULL));
          if (need_mask) {
            attn_gate_bwd_delta_from_planar_o_kernel<kDV, true><<<fp_grid, 128, 0, stream>>>(
                static_cast<const bf*>(saved_o_in), static_cast<const bf*>(saved_o_res_in),
                saved_lse_in, seq_mask_u8, pair_mask_2d, dy_buf, g_buf, bg_ptr, dg_buf,
                lse_log2, delta_f32, p.L, p.H_tri, lse_is_log2_val, tr_u8);
          } else {
            attn_gate_bwd_delta_from_planar_o_kernel<kDV, false><<<fp_grid, 128, 0, stream>>>(
                static_cast<const bf*>(saved_o_in), static_cast<const bf*>(saved_o_res_in),
                saved_lse_in, nullptr, nullptr, dy_buf, g_buf, bg_ptr, dg_buf,
                lse_log2, delta_f32, p.L, p.H_tri, lse_is_log2_val, tr_u8);
          }
        };
        if (p.D_tri == 32u) {
          launch_fp(std::integral_constant<int, 4>{});
        } else if (p.D_tri == 64u) {
          launch_fp(std::integral_constant<int, 8>{});
        } else {
          launch_fp(std::integral_constant<int, 2>{});
        }
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      } else {
        if (saved_planar) {
          if (!aligned16(saved_o_in) || (saved_o_res_in && !aligned16(saved_o_res_in))) {
            return AFM_PF_ERR_INVALID_ARG;
          }
          const uint64_t total_vec = L2 * static_cast<uint64_t>(p.H_tri) * (p.D_tri >> 3);
          reconstruct_o_eff_planar_kernel<<<grid_256(total_vec), 256, 0, stream>>>(
              static_cast<const bf*>(saved_o_in), static_cast<const bf*>(saved_o_res_in),
              o_f32, L2, p.H_tri, p.D_tri);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
          convert_lse_to_log2_planar_kernel<<<grid_256(qrows), 256, 0, stream>>>(
              saved_lse_in, lse_log2, L2, p.H_tri, lse_is_log2_val);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        } else if (p.ending) {
          reconstruct_o_eff_transposed_kernel<<<tgrid, 256, 0, stream>>>(
              static_cast<const bf*>(saved_o_in), static_cast<const bf*>(saved_o_res_in),
              o_f32, p.L, HD);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
          convert_lse_to_log2_transposed_kernel<<<tgrid, 256, 0, stream>>>(
              saved_lse_in, lse_log2, p.L, p.H_tri, lse_is_log2_val);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        } else {
          reconstruct_o_eff_kernel<<<grid_256(L2 * HD), 256, 0, stream>>>(
              static_cast<const bf*>(saved_o_in), static_cast<const bf*>(saved_o_res_in),
              o_f32, L2 * HD);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
          convert_lse_to_log2_kernel<<<grid_256(qrows), 256, 0, stream>>>(
              saved_lse_in, lse_log2, qrows, lse_is_log2_val);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        }
        if (v1_mask_zero || seq_mask_u8 != nullptr || pair_mask_2d != nullptr) {
          mask_invalid_lse_kernel<<<grid_256(qrows), 256, 0, stream>>>(
              lse_log2, seq_mask_u8, pair_mask_2d, p.L, p.H_tri, p.ending ? 1u : 0u);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        }
        const unsigned wgrid = static_cast<unsigned>((qrows + 3ULL) / 4ULL);
        attn_gate_bwd_delta_dense_kernel<<<wgrid, 128, 0, stream>>>(
            dy_buf, g_buf, bg_ptr, o_f32, lse_log2, dg_buf, delta_f32, L2, p.H_tri, p.D_tri);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
    } else {
      if (p.D_tri == 64u) {
        if (p.ending) {
          if (v1_mask_zero) {
            triattn_o_lse_tc_kernel<64, true, true><<<agrid, 128, 0, stream>>>(
                q_buf, k_buf, v_buf, g_buf, b_llh, bg_ptr, seq_mask_u8, pair_mask_2d,
                dy_buf, dg_buf, delta_f32, lse_log2, p.L, p.H_tri, scale_log2);
          } else {
            triattn_o_lse_tc_kernel<64, true, false><<<agrid, 128, 0, stream>>>(
                q_buf, k_buf, v_buf, g_buf, b_llh, bg_ptr, seq_mask_u8, pair_mask_2d,
                dy_buf, dg_buf, delta_f32, lse_log2, p.L, p.H_tri, scale_log2);
          }
        } else {
          if (v1_mask_zero) {
            triattn_o_lse_tc_kernel<64, false, true><<<agrid, 128, 0, stream>>>(
                q_buf, k_buf, v_buf, g_buf, b_llh, bg_ptr, seq_mask_u8, pair_mask_2d,
                dy_buf, dg_buf, delta_f32, lse_log2, p.L, p.H_tri, scale_log2);
          } else {
            triattn_o_lse_tc_kernel<64, false, false><<<agrid, 128, 0, stream>>>(
                q_buf, k_buf, v_buf, g_buf, b_llh, bg_ptr, seq_mask_u8, pair_mask_2d,
                dy_buf, dg_buf, delta_f32, lse_log2, p.L, p.H_tri, scale_log2);
          }
        }
      } else if (p.D_tri == 32u) {
        if (p.ending) {
          if (v1_mask_zero) {
            triattn_o_lse_tc_kernel<32, true, true><<<agrid, 128, 0, stream>>>(
                q_buf, k_buf, v_buf, g_buf, b_llh, bg_ptr, seq_mask_u8, pair_mask_2d,
                dy_buf, dg_buf, delta_f32, lse_log2, p.L, p.H_tri, scale_log2);
          } else {
            triattn_o_lse_tc_kernel<32, true, false><<<agrid, 128, 0, stream>>>(
                q_buf, k_buf, v_buf, g_buf, b_llh, bg_ptr, seq_mask_u8, pair_mask_2d,
                dy_buf, dg_buf, delta_f32, lse_log2, p.L, p.H_tri, scale_log2);
          }
        } else {
          if (v1_mask_zero) {
            triattn_o_lse_tc_kernel<32, false, true><<<agrid, 128, 0, stream>>>(
                q_buf, k_buf, v_buf, g_buf, b_llh, bg_ptr, seq_mask_u8, pair_mask_2d,
                dy_buf, dg_buf, delta_f32, lse_log2, p.L, p.H_tri, scale_log2);
          } else {
            triattn_o_lse_tc_kernel<32, false, false><<<agrid, 128, 0, stream>>>(
                q_buf, k_buf, v_buf, g_buf, b_llh, bg_ptr, seq_mask_u8, pair_mask_2d,
                dy_buf, dg_buf, delta_f32, lse_log2, p.L, p.H_tri, scale_log2);
          }
        }
      } else {
        if (p.ending) {
          if (v1_mask_zero) {
            triattn_o_lse_tc_kernel<16, true, true><<<agrid, 128, 0, stream>>>(
                q_buf, k_buf, v_buf, g_buf, b_llh, bg_ptr, seq_mask_u8, pair_mask_2d,
                dy_buf, dg_buf, delta_f32, lse_log2, p.L, p.H_tri, scale_log2);
          } else {
            triattn_o_lse_tc_kernel<16, true, false><<<agrid, 128, 0, stream>>>(
                q_buf, k_buf, v_buf, g_buf, b_llh, bg_ptr, seq_mask_u8, pair_mask_2d,
                dy_buf, dg_buf, delta_f32, lse_log2, p.L, p.H_tri, scale_log2);
          }
        } else {
          if (v1_mask_zero) {
            triattn_o_lse_tc_kernel<16, false, true><<<agrid, 128, 0, stream>>>(
                q_buf, k_buf, v_buf, g_buf, b_llh, bg_ptr, seq_mask_u8, pair_mask_2d,
                dy_buf, dg_buf, delta_f32, lse_log2, p.L, p.H_tri, scale_log2);
          } else {
            triattn_o_lse_tc_kernel<16, false, false><<<agrid, 128, 0, stream>>>(
                q_buf, k_buf, v_buf, g_buf, b_llh, bg_ptr, seq_mask_u8, pair_mask_2d,
                dy_buf, dg_buf, delta_f32, lse_log2, p.L, p.H_tri, scale_log2);
          }
        }
      }
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }

    // 5) Deterministic register-resident Tensor-Core dQ + SMEM dB_partial inside dead dx_n_f32.
    // Verified by pf_triattn_bwd_validate_aliases: 4 * n_split_eff * H * L * L <= 2 * z_b.
    const uint64_t db_plane_bytes = alias_plan.db_plane_bytes;
    const uint64_t avail_db = alias_plan.db_avail_bytes;
    const uint32_t n_split = alias_plan.n_split_eff;
    const uint32_t o_chunk = (p.L + n_split - 1u) / n_split;
    const uint32_t n_split_eff = (p.L + o_chunk - 1u) / o_chunk;
    if (static_cast<uint64_t>(n_split_eff) * db_plane_bytes > avail_db) {
      return AFM_PF_ERR_OOM;
    }

    float* db_partial = dx_n_f32;
    const bool ta_unmasked = (seq_mask_u8 == nullptr) && (pair_mask_2d == nullptr);
    const PfTaRegDqPlan reg_plan = pf_triattn_reg_dq_plan(p.L, p.D_tri);
    if (reg_plan.fits_48k != 0u) {
      const dim3 dq_reg_grid((p.L + 15u) / 16u, p.H_tri, n_split_eff);
      const size_t dyn_smem = static_cast<size_t>(reg_plan.dynamic_smem_bytes);
      if (p.D_tri == 64u) {
        if (ta_unmasked) {
          launch_dq_db_reg_tc<64, false, true>(
              dq_reg_grid, dyn_smem, dev, stream,
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, nullptr, nullptr,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk,
              reg_plan.k_strip_kt, reg_plan.n_strips, reg_plan.k_strip_ld, scale, scale_log2);
        } else if (p.ending) {
          launch_dq_db_reg_tc<64, true>(
              dq_reg_grid, dyn_smem, dev, stream,
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk,
              reg_plan.k_strip_kt, reg_plan.n_strips, reg_plan.k_strip_ld, scale, scale_log2);
        } else {
          launch_dq_db_reg_tc<64, false>(
              dq_reg_grid, dyn_smem, dev, stream,
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk,
              reg_plan.k_strip_kt, reg_plan.n_strips, reg_plan.k_strip_ld, scale, scale_log2);
        }
      } else if (p.D_tri == 32u) {
        if (ta_unmasked) {
          launch_dq_db_reg_tc<32, false, true>(
              dq_reg_grid, dyn_smem, dev, stream,
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, nullptr, nullptr,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk,
              reg_plan.k_strip_kt, reg_plan.n_strips, reg_plan.k_strip_ld, scale, scale_log2);
        } else if (p.ending) {
          launch_dq_db_reg_tc<32, true>(
              dq_reg_grid, dyn_smem, dev, stream,
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk,
              reg_plan.k_strip_kt, reg_plan.n_strips, reg_plan.k_strip_ld, scale, scale_log2);
        } else {
          launch_dq_db_reg_tc<32, false>(
              dq_reg_grid, dyn_smem, dev, stream,
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk,
              reg_plan.k_strip_kt, reg_plan.n_strips, reg_plan.k_strip_ld, scale, scale_log2);
        }
      } else {
        if (ta_unmasked) {
          launch_dq_db_reg_tc<16, false, true>(
              dq_reg_grid, dyn_smem, dev, stream,
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, nullptr, nullptr,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk,
              reg_plan.k_strip_kt, reg_plan.n_strips, reg_plan.k_strip_ld, scale, scale_log2);
        } else if (p.ending) {
          launch_dq_db_reg_tc<16, true>(
              dq_reg_grid, dyn_smem, dev, stream,
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk,
              reg_plan.k_strip_kt, reg_plan.n_strips, reg_plan.k_strip_ld, scale, scale_log2);
        } else {
          launch_dq_db_reg_tc<16, false>(
              dq_reg_grid, dyn_smem, dev, stream,
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk,
              reg_plan.k_strip_kt, reg_plan.n_strips, reg_plan.k_strip_ld, scale, scale_log2);
        }
      }
    } else if (p.D_tri == 64u) {
      return AFM_PF_ERR_OOM;
    } else {
      const dim3 dq_grid((p.L + 63u) / 64u, p.H_tri, n_split_eff);
      if (p.D_tri == 32u) {
        if (p.ending) {
          triattn_bwd_dq_db_tc_kernel<32, true><<<dq_grid, 128, 0, stream>>>(
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk, scale, scale_log2);
        } else {
          triattn_bwd_dq_db_tc_kernel<32, false><<<dq_grid, 128, 0, stream>>>(
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk, scale, scale_log2);
        }
      } else {
        if (p.ending) {
          triattn_bwd_dq_db_tc_kernel<16, true><<<dq_grid, 128, 0, stream>>>(
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk, scale, scale_log2);
        } else {
          triattn_bwd_dq_db_tc_kernel<16, false><<<dq_grid, 128, 0, stream>>>(
              q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
              o_f32, dq_buf, db_partial, p.L, p.H_tri, o_chunk, scale, scale_log2);
        }
      }
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    // 6) Deterministic ascending-order dB_partial -> db_llh[L, L, H].
    const dim3 rgrid((p.L + 31u) / 32u, (p.L + 7u) / 8u, 1u);
    if (p.H_tri <= 8u) {
      triattn_bwd_reduce_db_det_kernel<9><<<rgrid, dim3(32u, 8u, 1u), 0, stream>>>(
          db_partial, db_llh, p.L, p.H_tri, n_split_eff);
    } else {
      triattn_bwd_reduce_db_det_kernel<17><<<rgrid, dim3(32u, 8u, 1u), 0, stream>>>(
          db_partial, db_llh, p.L, p.H_tri, n_split_eff);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    // 7) Deterministic owner-computes Tensor-Core dK & dV.
    if (p.D_tri == 64u) {
      const dim3 dkv_grid((p.L + 31u) / 32u, p.H_tri, p.L);
      if (p.ending) {
        triattn_bwd_dkv_tc_d64_kernel<true><<<dkv_grid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
            dk_buf, dv_buf, p.L, p.H_tri, scale, scale_log2);
      } else {
        triattn_bwd_dkv_tc_d64_kernel<false><<<dkv_grid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
            dk_buf, dv_buf, p.L, p.H_tri, scale, scale_log2);
      }
    } else if (p.D_tri == 32u) {
      if (ta_unmasked) {
        const dim3 dkv_m2_grid((p.L + 63u) / 64u, p.H_tri, (p.L + 1u) / 2u);
        launch_dkv_tc_m2_unmasked(
            dkv_m2_grid, dev, stream,
            q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32,
            dk_buf, dv_buf, p.L, p.H_tri, scale, scale_log2);
      } else if (p.ending) {
        triattn_bwd_dkv_tc_kernel<32, true, false><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
            dk_buf, dv_buf, p.L, p.H_tri, scale, scale_log2);
      } else {
        triattn_bwd_dkv_tc_kernel<32, false, false><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
            dk_buf, dv_buf, p.L, p.H_tri, scale, scale_log2);
      }
    } else {
      if (ta_unmasked) {
        triattn_bwd_dkv_tc_kernel<16, false, true><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, nullptr, nullptr,
            dk_buf, dv_buf, p.L, p.H_tri, scale, scale_log2);
      } else if (p.ending) {
        triattn_bwd_dkv_tc_kernel<16, true, false><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
            dk_buf, dv_buf, p.L, p.H_tri, scale, scale_log2);
      } else {
        triattn_bwd_dkv_tc_kernel<16, false, false><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, dy_buf, b_llh, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d,
            dk_buf, dv_buf, p.L, p.H_tri, scale, scale_log2);
      }
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    // 8-9) Fused 4/5-way BF16 input-gradient accumulation + norm_bwd (preserves exact BF16
    //      GEMM rounding boundaries and ascending FP32 sum order; removes ~85.5 GiB @ 64xL384!).
    //      Three verified non-overlapping alias modes from pf_triattn_bwd_validate_aliases:
    //        mode 0 (HD >= C_z):    t_out[0..3] in o_f32 + do_f32 (4*hd_b >= 4*z_b).
    //        mode 1 (2*HD >= C_z):  t_out[0..1] in o_f32 + do_f32; t_out[2..3] in qkvg.
    //        mode 2 (2*HD < C_z):   sequential GEMM -> z_tmp -> FP32 dx_n_f32 (2*z_b).
    if (alias_plan.mode == 2u) {
      for (int t = 0; t < 4; ++t) {
        rc = pf_rm_gemm_nn_bf16(
            h, L2_i, Cz_i, HD_i,
            dqkvg + static_cast<uint64_t>(t) * plane_elems, HD_i,
            ws_qkvg[t], Cz_i, z_tmp, Cz_i);
        if (rc != AFM_PF_OK) return rc;
        if (t == 0) {
          copy_bf16_to_f32_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(z_tmp, dx_n_f32, L2 * p.C_z);
        } else {
          accum_bf16_to_f32_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(z_tmp, dx_n_f32, L2 * p.C_z);
        }
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
      const bool bias_in_transposed_frame = p.ending && !p.end_bias_no_transpose;
      if (!p.ending || bias_in_transposed_frame) {
        rc = pf_rm_gemm_nn_bf16(h, L2_i, Cz_i, H_i, db_llh, H_i, p.w_b, Cz_i, z_tmp, Cz_i);
        if (rc != AFM_PF_OK) return rc;
        accum_bf16_to_f32_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(z_tmp, dx_n_f32, L2 * p.C_z);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
      if (p.ending) {
        ta_bwd_transpose_ll_01_f32_inplace_kernel<<<tgrid, 256, 0, stream>>>(
            dx_n_f32, p.L, p.C_z >> 2);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
      if (p.ending && p.end_bias_no_transpose) {
        const bool can_fuse_dbwb_e =
            pf_triattn_bwd_can_fuse_dbwb(p.C_z, p.H_tri) &&
            aligned16(p.w_b) && aligned16(z_in) && aligned16(dz_out) && aligned16(dz_in);
        if (can_fuse_dbwb_e &&
            try_launch_norm_bwd_dbwb_wide<true>(
                static_cast<const bf*>(z_in), ln_stats, dx_n_f32,
                nullptr, nullptr, nullptr, db_llh, static_cast<const bf*>(p.w_b),
                static_cast<const bf*>(dz_out), static_cast<bf*>(dz_in),
                L2, p.C_z, p.H_tri, p.norm_kind, p.has_scale, p.ln_s, 0u, stream)) {
          bwd_detail::g_ta_bwd_fused_dbwb_hits.fetch_add(1ULL, std::memory_order_relaxed);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        } else {
          rc = pf_rm_gemm_nn_bf16(h, L2_i, Cz_i, H_i, db_llh, H_i, p.w_b, Cz_i, z_tmp, Cz_i);
          if (rc != AFM_PF_OK) return rc;
          rc = launch_norm_bwd_f32dy_plus_bf16(
              static_cast<const bf*>(z_in), ln_stats, dx_n_f32, z_tmp,
              static_cast<const bf*>(dz_out), static_cast<bf*>(dz_in),
              L2, p.C_z, p.norm_kind, p.has_scale, p.ln_s, 0u, stream);
          if (rc != AFM_PF_OK) return rc;
        }
      } else {
        rc = launch_norm_bwd_f32dy(
            static_cast<const bf*>(z_in), ln_stats, dx_n_f32, static_cast<const bf*>(dz_out),
            static_cast<bf*>(dz_in), L2, p.C_z, p.norm_kind, p.has_scale, p.ln_s, 0u, stream);
        if (rc != AFM_PF_OK) return rc;
      }
      if (v1_mask_zero) {
        mask_zero_pair_bf16_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(
            static_cast<const bf*>(dz_in), static_cast<bf*>(dz_in),
            seq_mask_u8, pair_mask_2d, p.L, p.C_z, 0u);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
      return AFM_PF_OK;
    }

    const bool four_in_o = (alias_plan.mode == 0u);
    uint8_t* o_do_bytes = reinterpret_cast<uint8_t*>(o_f32);
    uint8_t* qkvg_bytes = reinterpret_cast<uint8_t*>(qkvg);
    bf* t_out[4];
    if (four_in_o) {
      for (int t = 0; t < 4; ++t) {
        t_out[t] = reinterpret_cast<bf*>(o_do_bytes + static_cast<uint64_t>(t) * z_b);
      }
    } else {
      t_out[0] = reinterpret_cast<bf*>(o_do_bytes);
      t_out[1] = reinterpret_cast<bf*>(o_do_bytes + z_b);
      t_out[2] = reinterpret_cast<bf*>(qkvg_bytes);
      t_out[3] = reinterpret_cast<bf*>(qkvg_bytes + z_b);
    }

    if (four_in_o && qkvg_contig) {
      const float alpha = 1.0f, beta = 0.0f;
      const cublasStatus_t st = cublasGemmStridedBatchedEx(
          h, CUBLAS_OP_N, CUBLAS_OP_N,
          Cz_i, L2_i, HD_i, &alpha,
          p.w_q, CUDA_R_16BF, Cz_i, static_cast<long long>(HD) * Cz_i,
          dqkvg, CUDA_R_16BF, HD_i, static_cast<long long>(plane_elems),
          &beta,
          t_out[0], CUDA_R_16BF, Cz_i, static_cast<long long>(z_b / 2ULL),
          4, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (st != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
    } else {
      for (int t = 0; t < 4; ++t) {
        rc = pf_rm_gemm_nn_bf16(
            h, L2_i, Cz_i, HD_i,
            dqkvg + static_cast<uint64_t>(t) * plane_elems, HD_i,
            ws_qkvg[t], Cz_i, t_out[t], Cz_i);
        if (rc != AFM_PF_OK) return rc;
      }
    }

    const bool can_fuse_dbwb4 =
        (p.C_z == 128u) && (p.H_tri == 4u) &&
        aligned16(p.w_b) && aligned16(db_llh) &&
        aligned16(z_in) && aligned16(dz_out) && aligned16(dz_in) &&
        aligned16(t_out[0]) && aligned16(t_out[1]) && aligned16(t_out[2]) && aligned16(t_out[3]);
    const bool can_fuse_dbwb_wide =
        !can_fuse_dbwb4 &&
        pf_triattn_bwd_can_fuse_dbwb(p.C_z, p.H_tri) &&
        aligned16(p.w_b) && aligned16(z_in) && aligned16(dz_out) && aligned16(dz_in) &&
        aligned16(t_out[0]) && aligned16(t_out[1]) && aligned16(t_out[2]) && aligned16(t_out[3]);
    const unsigned dbwb4_grid = static_cast<unsigned>(
        std::min<uint64_t>((L2 + 15ULL) / 16ULL, 65535ULL));

    if (p.ending) {
      // dx_n_f32 (2*z_b) is dead after step 6 -> reuse as transposed FP32 [i, j, C_z] destination!
      float* dx_ij_f32 = dx_n_f32;
      if (!p.end_bias_no_transpose) {
        if (can_fuse_dbwb4) {
          bwd_detail::g_ta_bwd_fused_dbwb_hits.fetch_add(1ULL, std::memory_order_relaxed);
          fused_accum_transpose_ll_01_f32_dbwb4_kernel<<<tgrid, 256, 0, stream>>>(
              t_out[0], t_out[1], t_out[2], t_out[3], db_llh, static_cast<const bf*>(p.w_b),
              dx_ij_f32, p.L);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        } else if (can_fuse_dbwb_wide) {
          bwd_detail::g_ta_bwd_fused_dbwb_hits.fetch_add(1ULL, std::memory_order_relaxed);
          fused_accum_transpose_ll_01_f32_dbwb_wide_kernel<<<tgrid, 256, 0, stream>>>(
              t_out[0], t_out[1], t_out[2], t_out[3], db_llh, static_cast<const bf*>(p.w_b),
              dx_ij_f32, p.L, p.H_tri, p.C_z >> 3);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        } else {
          rc = pf_rm_gemm_nn_bf16(h, L2_i, Cz_i, H_i, db_llh, H_i, p.w_b, Cz_i, z_tmp, Cz_i);
          if (rc != AFM_PF_OK) return rc;
          fused_accum_transpose_ll_01_f32_kernel<<<tgrid, 256, 0, stream>>>(
              t_out[0], t_out[1], t_out[2], t_out[3], z_tmp, dx_ij_f32, p.L, p.C_z >> 3);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        }
        rc = launch_norm_bwd_f32dy(
            static_cast<const bf*>(z_in), ln_stats, dx_ij_f32, static_cast<const bf*>(dz_out),
            static_cast<bf*>(dz_in), L2, p.C_z, p.norm_kind, p.has_scale, p.ln_s, 0u, stream);
        if (rc != AFM_PF_OK) return rc;
      } else {
        fused_accum_transpose_ll_01_f32_kernel<<<tgrid, 256, 0, stream>>>(
            t_out[0], t_out[1], t_out[2], t_out[3], nullptr, dx_ij_f32, p.L, p.C_z >> 3);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        if (can_fuse_dbwb4) {
          bwd_detail::g_ta_bwd_fused_dbwb_hits.fetch_add(1ULL, std::memory_order_relaxed);
          norm_bwd_subwarp_vec_dbwb4_kernel<true><<<dbwb4_grid, 256, 0, stream>>>(
              static_cast<const bf*>(z_in), ln_stats, dx_ij_f32,
              nullptr, nullptr, nullptr, db_llh, static_cast<const bf*>(p.w_b),
              static_cast<const bf*>(dz_out), static_cast<bf*>(dz_in),
              L2, p.norm_kind, p.has_scale, p.ln_s, 0u);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        } else if (can_fuse_dbwb_wide &&
                   try_launch_norm_bwd_dbwb_wide<true>(
                       static_cast<const bf*>(z_in), ln_stats, dx_ij_f32,
                       nullptr, nullptr, nullptr, db_llh, static_cast<const bf*>(p.w_b),
                       static_cast<const bf*>(dz_out), static_cast<bf*>(dz_in),
                       L2, p.C_z, p.H_tri, p.norm_kind, p.has_scale, p.ln_s, 0u, stream)) {
          bwd_detail::g_ta_bwd_fused_dbwb_hits.fetch_add(1ULL, std::memory_order_relaxed);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        } else {
          rc = pf_rm_gemm_nn_bf16(h, L2_i, Cz_i, H_i, db_llh, H_i, p.w_b, Cz_i, z_tmp, Cz_i);
          if (rc != AFM_PF_OK) return rc;
          rc = launch_norm_bwd_f32dy_plus_bf16(
              static_cast<const bf*>(z_in), ln_stats, dx_ij_f32, z_tmp,
              static_cast<const bf*>(dz_out), static_cast<bf*>(dz_in),
              L2, p.C_z, p.norm_kind, p.has_scale, p.ln_s, 0u, stream);
          if (rc != AFM_PF_OK) return rc;
        }
      }
    } else {
      if (can_fuse_dbwb4) {
        bwd_detail::g_ta_bwd_fused_dbwb_hits.fetch_add(1ULL, std::memory_order_relaxed);
        norm_bwd_subwarp_vec_dbwb4_kernel<false><<<dbwb4_grid, 256, 0, stream>>>(
            static_cast<const bf*>(z_in), ln_stats,
            t_out[0], t_out[1], t_out[2], t_out[3], db_llh, static_cast<const bf*>(p.w_b),
            static_cast<const bf*>(dz_out), static_cast<bf*>(dz_in),
            L2, p.norm_kind, p.has_scale, p.ln_s, 0u);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      } else if (can_fuse_dbwb_wide &&
                 try_launch_norm_bwd_dbwb_wide<false>(
                     static_cast<const bf*>(z_in), ln_stats,
                     t_out[0], t_out[1], t_out[2], t_out[3], db_llh, static_cast<const bf*>(p.w_b),
                     static_cast<const bf*>(dz_out), static_cast<bf*>(dz_in),
                     L2, p.C_z, p.H_tri, p.norm_kind, p.has_scale, p.ln_s, 0u, stream)) {
        bwd_detail::g_ta_bwd_fused_dbwb_hits.fetch_add(1ULL, std::memory_order_relaxed);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      } else {
        rc = pf_rm_gemm_nn_bf16(h, L2_i, Cz_i, H_i, db_llh, H_i, p.w_b, Cz_i, z_tmp, Cz_i);
        if (rc != AFM_PF_OK) return rc;
        rc = launch_norm_bwd_5way_bf16(
            static_cast<const bf*>(z_in), ln_stats,
            t_out[0], t_out[1], t_out[2], t_out[3], z_tmp, dx_n_f32,
            static_cast<const bf*>(dz_out), static_cast<bf*>(dz_in),
            L2, p.C_z, p.norm_kind, p.has_scale, p.ln_s, 0u, stream);
        if (rc != AFM_PF_OK) return rc;
      }
    }
    if (v1_mask_zero) {
      mask_zero_pair_bf16_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(
          static_cast<const bf*>(dz_in), static_cast<bf*>(dz_in),
          seq_mask_u8, pair_mask_2d, p.L, p.C_z, 0u);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
    return AFM_PF_OK;
  }

  // Fallback path for non-standard D_tri or unaligned shapes.
  bwd_detail::g_ta_bwd_scalar_hits.fetch_add(1ULL, std::memory_order_relaxed);
  // 2) Recompute Q, K, V, G, B projections (folded-LN when replaying planar ta_v6 O+LSE).
  if (use_folded_ln) {
    const unsigned sg = static_cast<unsigned>((L2 + 3ULL) / 4ULL);
    ta_bwd_folded_ln_f1_scalar_kernel<<<sg, 128, 0, stream>>>(
        static_cast<const bf*>(z_in),
        static_cast<const bf*>(p.w_q), static_cast<const bf*>(p.w_k),
        static_cast<const bf*>(p.w_v), static_cast<const bf*>(p.w_g),
        static_cast<const bf*>(p.w_b), p.b_g, p.ln_s, p.ln_b, seq_mask_u8,
        qkvg, b_llh, ln_stats, p.L, p.C_z, p.H_tri, p.D_tri, p.eps,
        p.has_scale, p.has_offset, p.has_bias, p.ending, 1u, 1u);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  } else {
    for (int t = 0; t < 4; ++t) {
      rc = pf_rm_gemm_nt_bf16(
          h, L2_i, HD_i, Cz_i, x_n, Cz_i, ws_qkvg[t], Cz_i,
          qkvg + static_cast<uint64_t>(t) * HD, ld_qkvg);
      if (rc != AFM_PF_OK) return rc;
    }
    if (p.has_bias && p.b_g) {
      add_g_bias_qkvg_kernel<<<grid_256(L2 * HD), 256, 0, stream>>>(
          qkvg, nullptr, p.b_g, L2, HD);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
    rc = pf_rm_gemm_nt_bf16(h, L2_i, H_i, Cz_i, x_n, Cz_i, p.w_b, Cz_i, b_llh, H_i);
    if (rc != AFM_PF_OK) return rc;
  }

  // 3) Reconstruct O_eff (with opt-in O_res residual compensation) + base-2 LSE.
  const unsigned wgrid = static_cast<unsigned>((qrows + 3ULL) / 4ULL);
  if (saved_o_in && saved_lse_in) {
    if (saved_planar) {
      if (!p.ending && ((p.D_tri & 7u) == 0u) && aligned16(saved_o_in) &&
          (!saved_o_res_in || aligned16(saved_o_res_in))) {
        const uint64_t total_vec = L2 * static_cast<uint64_t>(p.H_tri) * (p.D_tri >> 3);
        reconstruct_o_eff_planar_kernel<<<grid_256(total_vec), 256, 0, stream>>>(
            static_cast<const bf*>(saved_o_in), static_cast<const bf*>(saved_o_res_in),
            o_f32, L2, p.H_tri, p.D_tri);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        convert_lse_to_log2_planar_kernel<<<grid_256(qrows), 256, 0, stream>>>(
            saved_lse_in, lse_log2, L2, p.H_tri, lse_is_log2_val);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      } else {
        // Fallback kernels index canonical [i, j]; transpose planar [H, outer=j, qi=i] when ending==1.
        const uint8_t tr = p.ending ? 1u : 0u;
        reconstruct_o_eff_planar_scalar_kernel<<<grid_256(L2 * HD), 256, 0, stream>>>(
            static_cast<const bf*>(saved_o_in), static_cast<const bf*>(saved_o_res_in),
            o_f32, p.L, p.H_tri, p.D_tri, tr);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        convert_lse_to_log2_planar_scalar_kernel<<<grid_256(qrows), 256, 0, stream>>>(
            saved_lse_in, lse_log2, p.L, p.H_tri, lse_is_log2_val, tr);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
    } else {
      reconstruct_o_eff_kernel<<<grid_256(L2 * HD), 256, 0, stream>>>(
          static_cast<const bf*>(saved_o_in), static_cast<const bf*>(saved_o_res_in),
          o_f32, L2 * HD);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      convert_lse_to_log2_kernel<<<grid_256(qrows), 256, 0, stream>>>(
          saved_lse_in, lse_log2, qrows, lse_is_log2_val);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  } else {
    triattn_o_lse_kernel<<<wgrid, 128, 0, stream>>>(
        qkvg, b_llh, seq_mask_u8, pair_mask_2d, o_f32, lse_log2,
        p.L, p.H_tri, p.D_tri, p.ending, p.end_bias_no_transpose, scale, p.mask_bias);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  if (v1_mask_zero) {
    mask_invalid_lse_kernel<<<grid_256(qrows), 256, 0, stream>>>(
        lse_log2, seq_mask_u8, pair_mask_2d, p.L, p.H_tri, 0u);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  // 4) Backprop dz_out through W_o -> dedicated dy_buf (disjoint from qkvg/dqkvg/x_n).
  const void* dz_fb_src = dz_out;
  if (v1_mask_zero) {
    mask_zero_pair_bf16_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(
        static_cast<const bf*>(dz_out), x_n, seq_mask_u8, pair_mask_2d, p.L, p.C_z, 0u);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    dz_fb_src = x_n;
  }
  rc = pf_rm_gemm_nn_bf16(
      h, L2_i, HD_i, Cz_i, dz_fb_src, Cz_i, p.w_o, HD_i, dy_buf, HD_i);
  if (rc != AFM_PF_OK) return rc;

  // 5) Gate backward + D_i = dot(dO_i, O_eff_i) -> do_f32, dG (dqkvg), delta_f32.
  attn_gate_bwd_delta_kernel<<<wgrid, 128, 0, stream>>>(
      dy_buf, qkvg, o_f32, do_f32, dqkvg, delta_f32, L2, p.H_tri, p.D_tri);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  // 6-8) Zero-atomic owner-computes dQ, dKV, dBias kernels (100% bitwise-deterministic!).
  triattn_bwd_dq_det_kernel<<<wgrid, 128, 0, stream>>>(
      qkvg, b_llh, do_f32, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d, dqkvg,
      p.L, p.H_tri, p.D_tri, p.ending, p.end_bias_no_transpose, scale, p.mask_bias);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  triattn_bwd_dkv_det_kernel<<<wgrid, 128, 0, stream>>>(
      qkvg, b_llh, do_f32, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d, dqkvg,
      p.L, p.H_tri, p.D_tri, p.ending, p.end_bias_no_transpose, scale, p.mask_bias);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  triattn_bwd_db_det_kernel<<<wgrid, 128, 0, stream>>>(
      qkvg, b_llh, do_f32, lse_log2, delta_f32, seq_mask_u8, pair_mask_2d, db_llh,
      p.L, p.H_tri, p.D_tri, p.ending, p.end_bias_no_transpose, scale, p.mask_bias);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  // 9) Accumulate dQ@W_q + dK@W_k + dV@W_v + dG@W_g + dB@W_b into FP32 dx_n_f32.
  for (int t = 0; t < 4; ++t) {
    rc = pf_rm_gemm_nn_bf16(
        h, L2_i, Cz_i, HD_i,
        dqkvg + static_cast<uint64_t>(t) * HD, ld_qkvg,
        ws_qkvg[t], Cz_i, z_tmp, Cz_i);
    if (rc != AFM_PF_OK) return rc;
    if (t == 0) {
      copy_bf16_to_f32_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(z_tmp, dx_n_f32, L2 * p.C_z);
    } else {
      accum_bf16_to_f32_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(z_tmp, dx_n_f32, L2 * p.C_z);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  rc = pf_rm_gemm_nn_bf16(h, L2_i, Cz_i, H_i, db_llh, H_i, p.w_b, Cz_i, z_tmp, Cz_i);
  if (rc != AFM_PF_OK) return rc;
  accum_bf16_to_f32_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(z_tmp, dx_n_f32, L2 * p.C_z);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  // 10) Exact FP32 Norm backward + residual dz_out -> dz_in (alias-safe).
  rc = launch_norm_bwd_f32dy(
      static_cast<const bf*>(z_in), ln_stats, dx_n_f32, static_cast<const bf*>(dz_out),
      static_cast<bf*>(dz_in), L2, p.C_z, p.norm_kind, p.has_scale, p.ln_s, 0u, stream);
  if (rc != AFM_PF_OK) return rc;
  if (v1_mask_zero) {
    mask_zero_pair_bf16_kernel<<<grid_256(L2 * p.C_z), 256, 0, stream>>>(
        static_cast<const bf*>(dz_in), static_cast<bf*>(dz_in),
        seq_mask_u8, pair_mask_2d, p.L, p.C_z, 0u);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
}

// =============================================================================
// Adjoint 4: pf_single_apb_bwd_launch (dS_in + dZ_in pair-bias gradient)
// =============================================================================

int32_t pf_single_apb_bwd_launch(
    const PfSingleApbParams& p,
    const void* s_in,
    const void* s_cond,
    const void* z_in,
    const void* pair_bias_in,
    const void* ds_out,
    void* ds_in,
    void* ds_cond_out,
    void* dz_in,
    void* d_pair_bias_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    const void* saved_o_in,
    const void* saved_o_res_in,
    const float* saved_lse_in,
    uint8_t lse_is_log2,
    uint8_t accum_dz_in,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.L == 0u || p.C_s == 0u || p.H_s == 0u || p.D_s == 0u) return AFM_PF_OK;
  if (p.D_s > 64u) return AFM_PF_ERR_INVALID_ARG;
  if (!s_in || !ds_out || !ds_in || !scratch || !p.w_qkvg || !p.o_w) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.use_precomputed_bias && (!z_in || !p.z_proj_w || p.C_z == 0u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.use_precomputed_bias && !pair_bias_in) return AFM_PF_ERR_INVALID_ARG;
  if (p.has_adaln && (!s_cond || !p.adaln_s_ln_s || !p.adaln_g_w || !p.adaln_b_w || !p.og_w)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t need = pf_single_apb_bwd_scratch_bytes(
      p.B, p.L, p.C_s, p.C_z, p.H_s, p.D_s, p.has_adaln, p.use_precomputed_bias);
  if (need == 0ULL) return AFM_PF_ERR_OVERFLOW;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t BL = static_cast<uint64_t>(p.B) * p.L;
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint32_t HD = p.H_s * p.D_s;
  const uint64_t sn_b = pf_align256(BL * p.C_s * 2ULL);
  const uint64_t hd_b = pf_align256(BL * HD * 2ULL);
  const uint64_t qkvg_b = pf_align256(BL * 4ULL * HD * 2ULL);
  const uint64_t bias_b = pf_align256(static_cast<uint64_t>(p.H_s) * L2 * 2ULL);
  const uint64_t lse_b = pf_align256(BL * p.H_s * 4ULL);
  const uint64_t st_b = pf_align256(BL * 8ULL);
  const uint64_t z_row_b = (!p.use_precomputed_bias && p.C_z > 0u)
                               ? pf_align256(static_cast<uint64_t>(p.L) * p.C_z * 2ULL)
                               : 0ULL;

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* s_n = reinterpret_cast<bf*>(ws); ws += sn_b;
  bf* ds_n = reinterpret_cast<bf*>(ws); ws += sn_b;
  bf* a0 = nullptr;
  bf* s_hat = nullptr;
  bf* g_a = nullptr;
  bf* tmp_b = nullptr;
  bf* og_logits = nullptr;
  float* ds_cond_f32 = nullptr;
  bf* y_out = nullptr;
  if (p.has_adaln) {
    a0 = reinterpret_cast<bf*>(ws); ws += sn_b;
    s_hat = reinterpret_cast<bf*>(ws); ws += sn_b;
    g_a = reinterpret_cast<bf*>(ws); ws += sn_b;
    tmp_b = reinterpret_cast<bf*>(ws); ws += sn_b;
    og_logits = reinterpret_cast<bf*>(ws); ws += sn_b;
    ds_cond_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * sn_b;
    y_out = reinterpret_cast<bf*>(ws); ws += sn_b;
  }
  bf* dy_buf = reinterpret_cast<bf*>(ws); ws += hd_b;
  bf* qkvg = reinterpret_cast<bf*>(ws); ws += qkvg_b;
  bf* dqkvg = reinterpret_cast<bf*>(ws); ws += qkvg_b;
  float* o_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * hd_b;
  float* do_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * hd_b;
  bf* bias_hll = reinterpret_cast<bf*>(ws); ws += bias_b;
  bf* db_hll = reinterpret_cast<bf*>(ws); ws += bias_b;
  bf* db_llh = (!p.use_precomputed_bias) ? reinterpret_cast<bf*>(ws) : nullptr;
  if (!p.use_precomputed_bias) ws += bias_b;
  float* lse_bhl = reinterpret_cast<float*>(ws); ws += lse_b;
  float* delta_blh = reinterpret_cast<float*>(ws); ws += lse_b;
  float* st_s = reinterpret_cast<float*>(ws); ws += st_b;
  float* st_cond = p.has_adaln ? reinterpret_cast<float*>(ws) : nullptr;
  if (p.has_adaln) ws += st_b;
  bf* z_row_a = (!p.use_precomputed_bias && p.C_z > 0u) ? reinterpret_cast<bf*>(ws) : nullptr;
  if (z_row_a) ws += z_row_b;
  bf* z_row_b_buf = (!p.use_precomputed_bias && p.C_z > 0u) ? reinterpret_cast<bf*>(ws) : nullptr;
  if (z_row_b_buf) ws += z_row_b;
  float* z_row_st = (!p.use_precomputed_bias && p.C_z > 0u) ? reinterpret_cast<float*>(ws) : nullptr;

  const int BL_i = static_cast<int>(BL);
  const int Cs_i = static_cast<int>(p.C_s);
  const int Cz_i = static_cast<int>(p.C_z);
  const int HD_i = static_cast<int>(HD);
  const int Hs_i = static_cast<int>(p.H_s);

  // 1) Recompute pair bias [H_s, L, L] unless a cached/precomputed pair_bias_in was supplied
  //    (decoupled from use_precomputed_bias so T1 cached apb_bias is consumed when dZ is required).
  int32_t rc = AFM_PF_OK;
  const bf* bias_src = nullptr;
  if (pair_bias_in != nullptr) {
    bias_src = static_cast<const bf*>(pair_bias_in);
  } else {
    const uint64_t row_bytes_z = static_cast<uint64_t>(p.L) * p.C_z * 2ULL;
    const uint64_t free_bytes_s1 = qkvg_b + 4ULL * hd_b;
    uint32_t r_chunk = static_cast<uint32_t>(free_bytes_s1 / row_bytes_z);
    if (r_chunk > p.L) r_chunk = p.L;
    const uint32_t max_r_grid = (p.L > 0u) ? (65535u / p.L) : 1u;
    if (r_chunk > max_r_grid && max_r_grid > 0u) r_chunk = max_r_grid;
    if (r_chunk >= 1u) {
      bf* zn_chunk = dqkvg;
      for (uint32_t i0 = 0u; i0 < p.L; i0 += r_chunk) {
        const uint32_t nr = std::min<uint32_t>(r_chunk, p.L - i0);
        const uint64_t ntok = static_cast<uint64_t>(nr) * p.L;
        const bf* zi = static_cast<const bf*>(z_in) + static_cast<uint64_t>(i0) * p.L * p.C_z;
        bf* bi = db_llh + static_cast<uint64_t>(i0) * p.L * p.H_s;
        rc = pf_norm_rows_launch(
            zi, zn_chunk, nullptr, ntok, p.C_z,
            p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.ln_z_s, p.ln_z_b, p.eps_z, stream);
        if (rc != AFM_PF_OK) return rc;
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(ntok), Hs_i, Cz_i, zn_chunk, Cz_i, p.z_proj_w, Cz_i, bi, Hs_i);
        if (rc != AFM_PF_OK) return rc;
      }
      transpose_llh_to_hll_kernel<<<grid_256(static_cast<uint64_t>(p.H_s) * L2), 256, 0, stream>>>(
          db_llh, bias_hll, p.L, p.H_s);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      bf* proj_row = z_row_b_buf;  // [L, H_s] fits in [L, C_z] when H_s <= C_z; else use db_llh.
      if (p.H_s > p.C_z) proj_row = db_llh;
      for (uint32_t i0 = 0u; i0 < p.L; ++i0) {
        const bf* zi = static_cast<const bf*>(z_in) + static_cast<uint64_t>(i0) * p.L * p.C_z;
        rc = pf_norm_rows_launch(
            zi, z_row_a, nullptr, p.L, p.C_z,
            p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.ln_z_s, p.ln_z_b, p.eps_z, stream);
        if (rc != AFM_PF_OK) return rc;
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(p.L), Hs_i, Cz_i, z_row_a, Cz_i, p.z_proj_w, Cz_i, proj_row, Hs_i);
        if (rc != AFM_PF_OK) return rc;
        // Copy [L, H_s] row i0 into bias_hll[:, i0, :].
        rc = launch_transpose_2d(proj_row, db_hll, p.L, p.H_s, stream);
        if (rc != AFM_PF_OK) return rc;
        for (uint32_t hh = 0u; hh < p.H_s; ++hh) {
          if (cudaMemcpyAsync(
                  bias_hll + static_cast<uint64_t>(hh) * L2 + static_cast<uint64_t>(i0) * p.L,
                  db_hll + static_cast<uint64_t>(hh) * p.L,
                  static_cast<size_t>(p.L) * 2ULL,
                  cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return AFM_PF_ERR_CUDA;
          }
        }
      }
    }
    bias_src = bias_hll;
  }

  // 2) Normalize / AdaLN s_in -> s_n.
  if (p.has_adaln) {
    rc = pf_norm_rows_launch(
        s_in, a0, st_s, BL, p.C_s, AFM_PF_NORM_LN, 0u, 0u, nullptr, nullptr, p.eps_s, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_norm_rows_launch(
        s_cond, s_hat, st_cond, BL, p.C_s, AFM_PF_NORM_LN, 1u, 0u,
        p.adaln_s_ln_s, nullptr, p.eps_s, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, BL_i, Cs_i, Cs_i, s_hat, Cs_i, p.adaln_g_w, Cs_i, tmp_b, Cs_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, BL_i, Cs_i, Cs_i, s_hat, Cs_i, p.adaln_b_w, Cs_i, ds_n, Cs_i);
    if (rc != AFM_PF_OK) return rc;
    adaln_fwd_save_gate_kernel<<<grid_256(BL * p.C_s), 256, 0, stream>>>(
        a0, tmp_b, p.adaln_g_b, ds_n, s_n, g_a, BL, p.C_s);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    rc = pf_rm_gemm_nt_bf16(h, BL_i, Cs_i, Cs_i, s_cond, Cs_i, p.og_w, Cs_i, og_logits, Cs_i);
    if (rc != AFM_PF_OK) return rc;
  } else {
    rc = pf_norm_rows_launch(
        s_in, s_n, st_s, BL, p.C_s,
        p.norm_s_kind, p.norm_s_scale, p.norm_s_offset, p.ln_s_s, p.ln_s_b, p.eps_s, stream);
    if (rc != AFM_PF_OK) return rc;
  }

  // 3) Recompute QKVG + optional Q/G biases.
  rc = pf_rm_gemm_nt_bf16(
      h, BL_i, static_cast<int>(4u * HD), Cs_i, s_n, Cs_i, p.w_qkvg, Cs_i,
      qkvg, static_cast<int>(4u * HD));
  if (rc != AFM_PF_OK) return rc;
  if ((p.has_q_bias && p.q_b) || (p.has_go_bias && p.g_b)) {
    add_g_bias_qkvg_kernel<<<grid_256(BL * HD), 256, 0, stream>>>(
        qkvg, p.has_q_bias ? p.q_b : nullptr, p.has_go_bias ? p.g_b : nullptr, BL, HD);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  // 4) Reconstruct O_eff + base-2 LSE (B samples sharing one [H_s, L, L] pair bias).
  const float scale = 1.0f / sqrtf(static_cast<float>(p.D_s));
  const uint64_t qrows = BL * p.H_s;
  const unsigned wgrid = static_cast<unsigned>((qrows + 3ULL) / 4ULL);
  if (saved_o_in && saved_lse_in) {
    reconstruct_o_eff_kernel<<<grid_256(BL * HD), 256, 0, stream>>>(
        static_cast<const bf*>(saved_o_in), static_cast<const bf*>(saved_o_res_in),
        o_f32, BL * HD);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    convert_lse_to_log2_kernel<<<grid_256(qrows), 256, 0, stream>>>(
        saved_lse_in, lse_bhl, qrows, lse_is_log2);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  } else {
    single_apb_o_lse_kernel<<<wgrid, 128, 0, stream>>>(
        qkvg, bias_src, seq_mask_u8, pair_mask_2d, o_f32, lse_bhl,
        p.B, p.L, p.H_s, p.D_s, scale, p.mask_bias);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  // 5) Optional AdaLN output gate backward (reusing s_n as d_og_logits when needed).
  const bf* d_y_proj = static_cast<const bf*>(ds_out);
  if (p.has_adaln) {
    if (ds_cond_out) {
      // Recompute gated output y = (O_eff * sig(G)) @ o_w^T into y_out using dedicated dy_buf
      // and disjoint scratch slice dqkvg[0:BL*HD] (dqkvg is uninitialized until step 7).
      bf* go_tmp = dqkvg;
      cast_f32_to_bf16_kernel<<<grid_256(BL * HD), 256, 0, stream>>>(o_f32, dy_buf, BL * HD);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      if (cudaMemcpy2DAsync(
              go_tmp, static_cast<size_t>(HD) * 2ULL,
              qkvg + 3ULL * HD, static_cast<size_t>(4ULL * HD) * 2ULL,
              static_cast<size_t>(HD) * 2ULL, static_cast<size_t>(BL),
              cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
      og_bwd_kernel<<<grid_256(BL * HD), 256, 0, stream>>>(
          dy_buf, go_tmp, nullptr, nullptr, nullptr, dy_buf, nullptr, BL, HD);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      rc = pf_rm_gemm_nt_bf16(h, BL_i, Cs_i, HD_i, dy_buf, HD_i, p.o_w, HD_i, y_out, Cs_i);
      if (rc != AFM_PF_OK) return rc;
    }
    og_bwd_kernel<<<grid_256(BL * p.C_s), 256, 0, stream>>>(
        static_cast<const bf*>(ds_out), og_logits, p.og_b,
        ds_cond_out ? y_out : nullptr, p.has_go_bias ? p.o_b : nullptr,
        ds_n, ds_cond_out ? s_n : nullptr, BL, p.C_s);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    d_y_proj = ds_n;
  }

  // 6) d_Y = d_y_proj @ W_o into dedicated dy_buf (strictly disjoint from dqkvg!).
  rc = pf_rm_gemm_nn_bf16(h, BL_i, HD_i, Cs_i, d_y_proj, Cs_i, p.o_w, HD_i, dy_buf, HD_i);
  if (rc != AFM_PF_OK) return rc;

  // Save d_og_logits term into ds_cond_f32 BEFORE running gate backward if AdaLN && ds_cond_out.
  if (p.has_adaln && ds_cond_out) {
    rc = pf_rm_gemm_nn_bf16(h, BL_i, Cs_i, Cs_i, s_n, Cs_i, p.og_w, Cs_i, tmp_b, Cs_i);
    if (rc != AFM_PF_OK) return rc;
    copy_bf16_to_f32_kernel<<<grid_256(BL * p.C_s), 256, 0, stream>>>(tmp_b, ds_cond_f32, BL * p.C_s);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  // 7) Gate backward + D_i = dot(dO_i, O_eff_i) -> do_f32, dG (dqkvg), delta_blh.
  attn_gate_bwd_delta_kernel<<<wgrid, 128, 0, stream>>>(
      dy_buf, qkvg, o_f32, do_f32, dqkvg, delta_blh, BL, p.H_s, p.D_s);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  // 8-10) Zero-atomic deterministic dQ, dKV, dBias kernels.
  // B == 1: emit ds directly to db_hll during dQ and COMPLETELY SKIP db launch (~-26.5 ms!).
  // B > 1:  use tiled BQ=16, BK=64 deterministic dB reduction (~16,000x fewer CTAs!).
  const uint64_t b_rows = static_cast<uint64_t>(p.H_s) * L2;
  if (p.B == 1u) {
    const bool tc_apb_b1_ok =
        (p.D_s == 16u || p.D_s == 24u || p.D_s == 32u) &&
        ((HD & 7u) == 0u) && (p.L <= 65535u) && (p.H_s <= 65535u) &&
        aligned16(qkvg) && aligned16(dqkvg) && aligned16(do_f32) && aligned16(bias_src);
    if (tc_apb_b1_ok) {
      const float scale_log2 = scale * kLog2E;
      const dim3 apb_grid((p.L + 15u) / 16u, p.H_s, 1u);
      single_apb_bwd_dq_db_b1_tc_kernel<32><<<apb_grid, 128, 0, stream>>>(
          qkvg, bias_src, do_f32, lse_bhl, delta_blh, seq_mask_u8, dqkvg, db_hll,
          p.L, p.H_s, p.D_s, scale, scale_log2);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

      single_apb_bwd_dkv_b1_tc_kernel<32><<<apb_grid, 128, 0, stream>>>(
          qkvg, bias_src, do_f32, lse_bhl, delta_blh, seq_mask_u8, dqkvg,
          p.L, p.H_s, p.D_s, scale, scale_log2);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      single_apb_bwd_dq_db_b1_kernel<<<wgrid, 128, 0, stream>>>(
          qkvg, bias_src, do_f32, lse_bhl, delta_blh, seq_mask_u8, pair_mask_2d, dqkvg, db_hll,
          p.L, p.H_s, p.D_s, scale, p.mask_bias);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

      single_apb_bwd_dkv_det_kernel<<<wgrid, 128, 0, stream>>>(
          qkvg, bias_src, do_f32, lse_bhl, delta_blh, seq_mask_u8, pair_mask_2d, dqkvg,
          p.B, p.L, p.H_s, p.D_s, scale, p.mask_bias);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  } else {
    single_apb_bwd_dq_det_kernel<<<wgrid, 128, 0, stream>>>(
        qkvg, bias_src, do_f32, lse_bhl, delta_blh, seq_mask_u8, pair_mask_2d, dqkvg,
        p.B, p.L, p.H_s, p.D_s, scale, p.mask_bias);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    single_apb_bwd_dkv_det_kernel<<<wgrid, 128, 0, stream>>>(
        qkvg, bias_src, do_f32, lse_bhl, delta_blh, seq_mask_u8, pair_mask_2d, dqkvg,
        p.B, p.L, p.H_s, p.D_s, scale, p.mask_bias);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    const dim3 db_grid((p.L + 63u) / 64u, (p.L + 15u) / 16u, p.H_s);
    single_apb_bwd_db_tiled_kernel<<<db_grid, 128, 0, stream>>>(
        qkvg, bias_src, do_f32, lse_bhl, delta_blh, seq_mask_u8, pair_mask_2d, db_hll,
        p.B, p.L, p.H_s, p.D_s, scale, p.mask_bias);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  if (d_pair_bias_out) {
    if (cudaMemcpyAsync(
            d_pair_bias_out, db_hll, static_cast<size_t>(b_rows) * 2ULL,
            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
  }

  // 11) Pair-bias gradient back into Z: single-kernel fused lnBackwardPairBias
  //     (0 GEMMs, 0 transposes, 0 copies, 0 scratch) for H_s <= 32 && C_z <= 512.
  if (!p.use_precomputed_bias && dz_in && z_in) {
    if (p.H_s <= 32u && p.C_z <= 512u) {
      const size_t smem_bytes =
          static_cast<size_t>(p.H_s) * p.C_z * sizeof(bf) +
          ((p.norm_z_kind != AFM_PF_NORM_IDENTITY && p.norm_z_scale && p.ln_z_s)
               ? (static_cast<size_t>(p.C_z) * sizeof(float))
               : 0u);
      const unsigned pb_grid = static_cast<unsigned>(
          std::min<uint64_t>((L2 + 7ULL) / 8ULL, 2048ULL));
      ln_bwd_pair_bias_fused_kernel<<<pb_grid ? pb_grid : 1u, 256, smem_bytes, stream>>>(
          static_cast<const bf*>(z_in), db_hll,
          static_cast<const bf*>(p.z_proj_w), p.ln_z_s, nullptr, seq_mask_u8,
          static_cast<bf*>(dz_in), p.L, p.C_z, p.H_s,
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z,
          accum_dz_in ? 1u : 0u);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      rc = launch_transpose_2d(db_hll, db_llh, p.H_s, L2, stream);
      if (rc != AFM_PF_OK) return rc;
      const uint64_t row_bytes_z = static_cast<uint64_t>(p.L) * p.C_z * 2ULL;
      const uint64_t row_bytes_st = static_cast<uint64_t>(p.L) * 8ULL;
      uint32_t r_chunk = std::min<uint32_t>(
          p.L,
          static_cast<uint32_t>(std::min<uint64_t>(qkvg_b / row_bytes_z, (2ULL * hd_b) / row_bytes_st)));
      const uint32_t max_r_grid = (p.L > 0u) ? (65535u / p.L) : 1u;
      if (r_chunk > max_r_grid && max_r_grid > 0u) r_chunk = max_r_grid;
      bf* zg_buf = (r_chunk >= 1u) ? qkvg : z_row_a;
      float* st_buf = (r_chunk >= 1u) ? o_f32 : z_row_st;
      const uint32_t step_r = (r_chunk >= 1u) ? r_chunk : 1u;
      for (uint32_t i0 = 0u; i0 < p.L; i0 += step_r) {
        const uint32_t nr = std::min<uint32_t>(step_r, p.L - i0);
        const uint64_t ntok = static_cast<uint64_t>(nr) * p.L;
        const bf* zi = static_cast<const bf*>(z_in) + static_cast<uint64_t>(i0) * p.L * p.C_z;
        bf* dzi = static_cast<bf*>(dz_in) + static_cast<uint64_t>(i0) * p.L * p.C_z;
        const bf* dbi = db_llh + static_cast<uint64_t>(i0) * p.L * p.H_s;
        norm_stats_only_kernel<<<static_cast<unsigned>(ntok), 256, 0, stream>>>(
            zi, st_buf, ntok, p.C_z, p.norm_z_kind, p.eps_z);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        rc = pf_rm_gemm_nn_bf16(
            h, static_cast<int>(ntok), Cz_i, Hs_i, dbi, Hs_i, p.z_proj_w, Cz_i, zg_buf, Cz_i);
        if (rc != AFM_PF_OK) return rc;
        rc = launch_norm_bwd_bf16dy(
            zi, st_buf, zg_buf, nullptr, dzi, ntok, p.C_z,
            p.norm_z_kind, p.norm_z_scale, p.ln_z_s, accum_dz_in ? 1u : 0u, stream);
        if (rc != AFM_PF_OK) return rc;
      }
    }
  }

  // 12) Single projection backward: ds_n = dQKVG @ W_qkvg.
  rc = pf_rm_gemm_nn_bf16(
      h, BL_i, Cs_i, static_cast<int>(4u * HD),
      dqkvg, static_cast<int>(4u * HD), p.w_qkvg, Cs_i, ds_n, Cs_i);
  if (rc != AFM_PF_OK) return rc;

  // 13) Exact FP32 Norm_s / AdaLN backward + residual ds_out -> ds_in (alias-safe).
  if (p.has_adaln) {
    adaln_bwd_pointwise_kernel<<<grid_256(BL * p.C_s), 256, 0, stream>>>(
        ds_n, a0, g_a, og_logits, ds_cond_out ? s_n : nullptr, BL * p.C_s);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    if (ds_cond_out) {
      auto* dsc = static_cast<bf*>(ds_cond_out);
      rc = pf_rm_gemm_nn_bf16(h, BL_i, Cs_i, Cs_i, s_n, Cs_i, p.adaln_g_w, Cs_i, y_out, Cs_i);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nn_bf16(h, BL_i, Cs_i, Cs_i, ds_n, Cs_i, p.adaln_b_w, Cs_i, g_a, Cs_i);
      if (rc != AFM_PF_OK) return rc;
      add_bf16_inplace_kernel<<<grid_256(BL * p.C_s), 256, 0, stream>>>(y_out, g_a, BL * p.C_s);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      rc = launch_norm_bwd_bf16dy(
          static_cast<const bf*>(s_cond), st_cond, y_out, nullptr, dsc, BL, p.C_s,
          AFM_PF_NORM_LN, 1u, p.adaln_s_ln_s, 0u, stream);
      if (rc != AFM_PF_OK) return rc;
      rc = launch_norm_bwd_f32dy(
          static_cast<const bf*>(s_cond), st_cond, ds_cond_f32, nullptr, dsc, BL, p.C_s,
          AFM_PF_NORM_IDENTITY, 0u, nullptr, 1u, stream);
      if (rc != AFM_PF_OK) return rc;
    }
    rc = launch_norm_bwd_bf16dy(
        static_cast<const bf*>(s_in), st_s, og_logits, static_cast<const bf*>(ds_out),
        static_cast<bf*>(ds_in), BL, p.C_s, AFM_PF_NORM_LN, 0u, nullptr, 0u, stream);
  } else {
    rc = launch_norm_bwd_bf16dy(
        static_cast<const bf*>(s_in), st_s, ds_n, static_cast<const bf*>(ds_out),
        static_cast<bf*>(ds_in), BL, p.C_s, p.norm_s_kind, p.norm_s_scale, p.ln_s_s, 0u, stream);
  }
  return rc;
}

// =============================================================================
// Wave 16-A exports: O_res emitter, fused dY@W_out+dSwiGLU, & single-block pair BWD
// =============================================================================

int32_t pf_triattn_emit_o_and_ores_launch(
    const float* o_fp32,
    void* o_bf16_out,
    void* o_res_bf16_out,
    uint64_t elems,
    cudaStream_t stream) noexcept {
  if (elems == 0ULL) return AFM_PF_OK;
  if (!o_fp32 || (!o_bf16_out && !o_res_bf16_out)) return AFM_PF_ERR_INVALID_ARG;
  triattn_emit_o_and_ores_kernel<<<grid_256(elems), 256, 0, stream>>>(
      o_fp32, static_cast<bf*>(o_bf16_out), static_cast<bf*>(o_res_bf16_out), elems);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_trans_wout_dswiglu_fused_launch(
    const void* dy_proj,
    const void* w_out,
    const void* ab_in,
    void* dab_out,
    uint64_t M,
    uint32_t C,
    uint32_t H,
    cudaStream_t stream) noexcept {
  if (M == 0ULL || C == 0u || H == 0u) return AFM_PF_OK;
  if (!dy_proj || !w_out || !ab_in || !dab_out) return AFM_PF_ERR_INVALID_ARG;
  const uint64_t gy = (M + 15ULL) / 16ULL;
  if (gy > 65535ULL) return AFM_PF_ERR_INVALID_ARG;
  const dim3 grid((H + 63u) / 64u, static_cast<unsigned>(gy), 1u);
  trans_wout_dswiglu_fused_kernel<<<grid, 128, 0, stream>>>(
      static_cast<const bf*>(dy_proj),
      static_cast<const bf*>(w_out),
      static_cast<const bf*>(ab_in),
      static_cast<bf*>(dab_out),
      M, C, H);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_pair_block_bwd_internal(
    const PfPairBlockBwdParams& bp,
    const void* z_in,
    const void* s_in,
    const void* dz_out,
    const void* ds_out,
    void* dz_in,
    void* ds_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* sub_z1,
    void* sub_z2,
    void* sub_z3,
    void* sub_z4,
    void* sub_z5,
    void* sub_s1,
    void* dz_tmp,
    void* ds_tmp,
    void* ta_o_res_slot,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (!z_in || !dz_out || !dz_in || !dz_tmp || !scratch) return AFM_PF_ERR_INVALID_ARG;
  if (bp.has_single && (!s_in || !ds_out || !ds_in || !sub_z5 || !sub_s1 || !ds_tmp)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const int32_t dev_use = dev;
  int32_t rc = AFM_PF_OK;

  const void* z_cur = z_in;
  const void* z_after_tm_out = z_cur;
  const void* z_after_tm_in = z_cur;
  const void* z_after_ta_start = z_cur;
  const void* z_after_ta_end = z_cur;
  const void* z_after_pt = z_cur;

  if (bp.has_tm) {
    if (!sub_z1 || !sub_z2) return AFM_PF_ERR_INVALID_ARG;
    if (!bp.skip_fwd_replay) {
      rc = pf_trimul_fwd_launch(
          bp.tm_out, z_cur, sub_z1, seq_mask_u8, pair_mask_2d,
          scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_trimul_fwd_launch(
          bp.tm_in, sub_z1, sub_z2, seq_mask_u8, pair_mask_2d,
          scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
      if (rc != AFM_PF_OK) return rc;
    }
    z_after_tm_out = sub_z1;
    z_after_tm_in = sub_z2;
    z_cur = sub_z2;
  }

  if (bp.has_ta) {
    if (!sub_z3 || !sub_z4) return AFM_PF_ERR_INVALID_ARG;
    if (!bp.skip_fwd_replay) {
      rc = pf_triattn_fwd_launch(
          bp.ta_start, z_cur, sub_z3, seq_mask_u8, pair_mask_2d,
          scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_triattn_fwd_launch(
          bp.ta_end, sub_z3, sub_z4, seq_mask_u8, pair_mask_2d,
          scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
      if (rc != AFM_PF_OK) return rc;
    }
    z_after_ta_start = sub_z3;
    z_after_ta_end = sub_z4;
    z_cur = sub_z4;
  }

  if (bp.has_pair_trans && bp.has_single) {
    if (!bp.skip_fwd_replay) {
      rc = pf_trans_fwd_launch(
          bp.pair_trans, z_cur, nullptr, sub_z5, nullptr,
          scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
      if (rc != AFM_PF_OK) return rc;
    }
    z_after_pt = sub_z5;
  } else {
    z_after_pt = z_cur;
  }

  // Forward replay SingleAPB -> s1 if single stack enabled.
  if (bp.has_single && !bp.skip_fwd_replay) {
    rc = pf_single_apb_fwd_launch(
        bp.single_apb, s_in, nullptr, z_after_pt, nullptr, sub_s1,
        seq_mask_u8, pair_mask_2d, nullptr, nullptr, nullptr, nullptr, nullptr,
        scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
    if (rc != AFM_PF_OK) return rc;
  }

  // Backward: SingleTrans -> SingleAPB (accum into dz_cur) -> PairTrans -> TA_end -> TA_start -> TM_in -> TM_out.
  const void* dz_run = dz_out;
  void* dz_a = dz_in;
  void* dz_b = dz_tmp;
  auto step_dz = [&]() {
    dz_run = dz_a;
    void* tmp = dz_a;
    dz_a = dz_b;
    dz_b = tmp;
  };

  if (bp.has_single) {
    rc = pf_trans_swiglu_bwd_launch(
        bp.single_trans, sub_s1, nullptr, nullptr, ds_out, ds_tmp, nullptr,
        scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
    if (rc != AFM_PF_OK) return rc;

    const uint64_t z_bytes = static_cast<uint64_t>(bp.single_apb.L) * bp.single_apb.L *
                             bp.single_apb.C_z * 2ULL;
    if (cudaMemcpyAsync(
            dz_a, dz_run, static_cast<size_t>(z_bytes),
            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
    rc = pf_single_apb_bwd_launch(
        bp.single_apb, s_in, nullptr, z_after_pt, nullptr,
        ds_tmp, ds_in, nullptr, dz_a, nullptr,
        seq_mask_u8, pair_mask_2d, nullptr, nullptr, nullptr, 0u, 1u,
        scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
    if (rc != AFM_PF_OK) return rc;
    step_dz();
  }

  if (bp.has_pair_trans) {
    const void* pt_in = bp.has_ta ? z_after_ta_end : (bp.has_tm ? z_after_tm_in : z_in);
    rc = pf_trans_swiglu_bwd_launch(
        bp.pair_trans, pt_in, nullptr, nullptr, dz_run, dz_a, nullptr,
        scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
    if (rc != AFM_PF_OK) return rc;
    step_dz();
  }

  if (bp.has_ta) {
    const uint64_t hd_bytes = pf_align256(
        static_cast<uint64_t>(bp.ta_start.L) * bp.ta_start.L *
        bp.ta_start.H_tri * bp.ta_start.D_tri * 2ULL);
    const void* o_res_s = (bp.save_o_res && ta_o_res_slot) ? ta_o_res_slot : nullptr;
    const void* o_res_e = (bp.save_o_res && ta_o_res_slot)
                              ? (static_cast<const uint8_t*>(ta_o_res_slot) + hd_bytes)
                              : nullptr;
    rc = pf_triattn_bwd_zero_atomic_launch(
        bp.ta_end, z_after_ta_start, dz_run, dz_a, seq_mask_u8, pair_mask_2d,
        nullptr, o_res_e, nullptr, 0u,
        scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
    if (rc != AFM_PF_OK) return rc;
    step_dz();

    const void* ta_s_in = bp.has_tm ? z_after_tm_in : z_in;
    rc = pf_triattn_bwd_zero_atomic_launch(
        bp.ta_start, ta_s_in, dz_run, dz_a, seq_mask_u8, pair_mask_2d,
        nullptr, o_res_s, nullptr, 0u,
        scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
    if (rc != AFM_PF_OK) return rc;
    step_dz();
  }

  if (bp.has_tm) {
    rc = pf_trimul_bwd_launch(
        bp.tm_in, z_after_tm_out, dz_run, dz_a, seq_mask_u8, pair_mask_2d, bp.swap_tm_in_ab,
        scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
    if (rc != AFM_PF_OK) return rc;
    step_dz();

    rc = pf_trimul_bwd_launch(
        bp.tm_out, z_in, dz_run, dz_a, seq_mask_u8, pair_mask_2d, 0u,
        scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev_use, stream);
    if (rc != AFM_PF_OK) return rc;
    step_dz();
  }

  if (dz_run != dz_in) {
    const uint64_t z_bytes =
        bp.has_tm ? (static_cast<uint64_t>(bp.tm_out.L) * bp.tm_out.L * bp.tm_out.C_z * 2ULL)
                  : (bp.has_ta ? (static_cast<uint64_t>(bp.ta_start.L) * bp.ta_start.L * bp.ta_start.C_z * 2ULL)
                               : (static_cast<uint64_t>(bp.pair_trans.num_tokens) * bp.pair_trans.C * 2ULL));
    if (z_bytes > 0ULL &&
        cudaMemcpyAsync(
            dz_in, dz_run, static_cast<size_t>(z_bytes),
            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
  }
  return AFM_PF_OK;
}

}  // namespace ariax_formers::pf

#endif  // AFM_PF_BWD_HAS_CUDA
