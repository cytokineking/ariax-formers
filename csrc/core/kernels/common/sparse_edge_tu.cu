// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Multi-arch (sm_80/86/89/90a/120a) CUDA kernels & capture-safe launchers for
// the generalized Sparse Neighborhood / Edge-Attention / Segmented-Reduction
// engine (`ariax_formers::sparse_edge`).
//
// Architectural invariants:
//   - Zero cudaMalloc / cudaFree / cudaDeviceSynchronize / cudaMemcpy.
//   - Zero PyTorch / JAX headers.
//   - <= 4 KiB static SMEM per block across every kernel; targeting 0 B spills.
//   - Strict FP32 distances, RBFs, unit vectors, softmax, reductions, and
//     scattered atomic gradient accumulations even when AFM_EDGE_FLAG_BF16_IO=1.
//   - Every nbr_idx is validated [0, N_k - 1] device-side prior to any read or
//     atomicAdd so invalid indices can never touch out-of-bounds memory.

#ifndef AFM_EDGE_HAS_CUDA
#define AFM_EDGE_HAS_CUDA 1
#endif

#include "../../engine/sparse_edge_engine.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace ariax_formers::sparse_edge {
namespace {

#if defined(__CUDACC__)
#define EDGE_LAUNCH(kernel, grid, block, smem, stream, ...) \
  kernel<<<grid, block, smem, stream>>>(__VA_ARGS__)
#else
#define EDGE_LAUNCH(kernel, grid, block, smem, stream, ...) \
  do {                                                      \
    (void)(grid);                                           \
    (void)(block);                                          \
    (void)(smem);                                           \
    (void)(stream);                                         \
    if (false) {                                            \
      kernel(__VA_ARGS__);                                  \
    }                                                       \
  } while (0)
#endif

constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = kWarpsPerBlock * 32;  // 128 threads
constexpr int kAttnBwdWarps = 2;                    // 64 threads -> <= 3 KiB SMEM, 2x CTAs for H100/A100
constexpr int kAttnBwdThreads = kAttnBwdWarps * 32;
constexpr int kReduceWarps = 2;                     // 64 threads -> 1024 CTAs at B=4, N=512 (H100/A100 saturated)
constexpr int kReduceThreads = kReduceWarps * 32;
constexpr int kKnnTileK = 256;                      // 4 KiB shared key tile

struct alignas(16) EdgeF32x4 {
  float v[4];
};

struct alignas(8) EdgeBf16x4 {
  uint16_t v[4];
};

__device__ __forceinline__ float edge_u16_to_f32(uint16_t bits) {
  __nv_bfloat16 b;
  std::memcpy(&b, &bits, sizeof(b));
  return __bfloat162float(b);
}

__device__ __forceinline__ uint16_t edge_f32_to_u16(float x) {
  __nv_bfloat16 b = __float2bfloat16_rn(x);
  uint16_t bits = 0u;
  std::memcpy(&bits, &b, sizeof(bits));
  return bits;
}

#if defined(__CUDACC__) || defined(__host__)
__host__ __device__
#endif
__forceinline__ bool edge_ptr_aligned_host_or_dev(const void* p, uint64_t a) {
  return (reinterpret_cast<uintptr_t>(p) & (a - 1ULL)) == 0ULL;
}

__device__ __forceinline__ float edge_warp_sum(float v) {
#if defined(__CUDA_ARCH__)
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
#endif
  return v;
}

__device__ __forceinline__ float edge_subwarp16_sum(float v, unsigned mask) {
#if defined(__CUDA_ARCH__)
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(mask, v, offset);
  }
#else
  (void)mask;
#endif
  return v;
}

__device__ __forceinline__ float edge_warp_max(float v) {
#if defined(__CUDA_ARCH__)
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
#endif
  return v;
}

__device__ __forceinline__ float edge_subwarp16_max(float v, unsigned mask) {
#if defined(__CUDA_ARCH__)
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(mask, v, offset));
  }
#else
  (void)mask;
#endif
  return v;
}

template <typename T>
__device__ __forceinline__ T edge_shfl(unsigned mask, T val, int src_lane) {
#if defined(__CUDA_ARCH__)
  return __shfl_sync(mask, val, src_lane);
#else
  (void)mask;
  (void)src_lane;
  return val;
#endif
}

template <bool IsBf16>
__device__ __forceinline__ void edge_load4(const void* base, uint64_t vec_idx, float out[4]) {
  if constexpr (IsBf16) {
    const EdgeBf16x4 p = static_cast<const EdgeBf16x4*>(base)[vec_idx];
#pragma unroll
    for (int k = 0; k < 4; ++k) out[k] = edge_u16_to_f32(p.v[k]);
  } else {
    const EdgeF32x4 p = static_cast<const EdgeF32x4*>(base)[vec_idx];
#pragma unroll
    for (int k = 0; k < 4; ++k) out[k] = p.v[k];
  }
}

template <bool IsBf16>
__device__ __forceinline__ void edge_store4(void* base, uint64_t vec_idx, const float in[4]) {
  if constexpr (IsBf16) {
    EdgeBf16x4 p;
#pragma unroll
    for (int k = 0; k < 4; ++k) p.v[k] = edge_f32_to_u16(in[k]);
    static_cast<EdgeBf16x4*>(base)[vec_idx] = p;
  } else {
    EdgeF32x4 p;
#pragma unroll
    for (int k = 0; k < 4; ++k) p.v[k] = in[k];
    static_cast<EdgeF32x4*>(base)[vec_idx] = p;
  }
}

__device__ __forceinline__ float edge_sigmoid_f32(float x) {
  if (x >= 0.0f) {
    const float z = expf(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = expf(x);
  return z / (1.0f + z);
}

template <bool IsBf16>
__device__ __forceinline__ float edge_load(const void* base, uint64_t idx) {
  if constexpr (IsBf16) {
    return __bfloat162float(static_cast<const __nv_bfloat16*>(base)[idx]);
  } else {
    return static_cast<const float*>(base)[idx];
  }
}

template <bool IsBf16>
__device__ __forceinline__ void edge_store(void* base, uint64_t idx, float val) {
  if constexpr (IsBf16) {
    static_cast<__nv_bfloat16*>(base)[idx] = __float2bfloat16_rn(val);
  } else {
    static_cast<float*>(base)[idx] = val;
  }
}

__device__ __forceinline__ void edge_atomic_add_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__)
  atomicAdd(addr, val);
#else
  *addr += val;
#endif
}

__global__ __launch_bounds__(256) void edge_zero_f32_kernel(
    float* __restrict__ dst,
    uint64_t n) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) && n >= 4ULL) {
    const uint64_t n4 = n >> 2;
    const EdgeF32x4 z{{0.0f, 0.0f, 0.0f, 0.0f}};
    EdgeF32x4* __restrict__ dst4 = reinterpret_cast<EdgeF32x4*>(dst);
    for (uint64_t v = tid; v < n4; v += stride) {
      dst4[v] = z;
    }
    const uint64_t tail = n4 << 2;
    if (tid + tail < n) dst[tid + tail] = 0.0f;
    return;
  }
  for (uint64_t idx = tid; idx < n; idx += stride) {
    dst[idx] = 0.0f;
  }
}

__global__ __launch_bounds__(256) void edge_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint64_t n) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0ULL) && n >= 4ULL) {
    const uint64_t n4 = n >> 2;
    const EdgeF32x4* __restrict__ src4 = reinterpret_cast<const EdgeF32x4*>(src);
    EdgeBf16x4* __restrict__ dst4 = reinterpret_cast<EdgeBf16x4*>(dst);
    for (uint64_t v = tid; v < n4; v += stride) {
      const EdgeF32x4 f = src4[v];
      EdgeBf16x4 b;
#pragma unroll
      for (int k = 0; k < 4; ++k) b.v[k] = edge_f32_to_u16(f.v[k]);
      dst4[v] = b;
    }
    const uint64_t tail = n4 << 2;
    if (tid + tail < n) dst[tid + tail] = __float2bfloat16_rn(src[tid + tail]);
    return;
  }
  for (uint64_t idx = tid; idx < n; idx += stride) {
    dst[idx] = __float2bfloat16_rn(src[idx]);
  }
}

// ============================================================================
// Primitive 1: Deterministic warp-cooperative self/cross kNN + RBF + unit vec
// SMEM: 4 KiB key tile per block (0 B SMEM per warp for top-K registers).
// ============================================================================

#if defined(__CUDA_ARCH__)
__device__ __forceinline__ void edge_knn_insert_sorted(
    float cd2,
    int32_t cj,
    uint32_t K,
    int lane,
    float& d0,
    int32_t& j0,
    float& d1,
    int32_t& j1,
    float& max_d2,
    int32_t& max_j) {
  const uint32_t s0 = static_cast<uint32_t>(lane);
  const uint32_t s1 = s0 + 32u;
  const bool g0 = (s0 < K) && (cd2 < d0 || (cd2 == d0 && cj < j0));
  const bool g1 = (s1 < K) && (cd2 < d1 || (cd2 == d1 && cj < j1));
  const uint32_t m0 = __ballot_sync(0xffffffffu, g0);
  const uint32_t m1 = __ballot_sync(0xffffffffu, g1);
  uint32_t pos = K;
  if (m0 != 0u) {
    pos = static_cast<uint32_t>(__ffs(static_cast<int>(m0)) - 1);
  } else if (m1 != 0u) {
    pos = 32u + static_cast<uint32_t>(__ffs(static_cast<int>(m1)) - 1);
  }
  const float prev_d0 = __shfl_up_sync(0xffffffffu, d0, 1);
  const int32_t prev_j0 = __shfl_up_sync(0xffffffffu, j0, 1);
  const float carry_d = __shfl_sync(0xffffffffu, d0, 31);
  const int32_t carry_j = __shfl_sync(0xffffffffu, j0, 31);
  const float up_d1 = __shfl_up_sync(0xffffffffu, d1, 1);
  const int32_t up_j1 = __shfl_up_sync(0xffffffffu, j1, 1);
  const float prev_d1 = (lane == 0) ? carry_d : up_d1;
  const int32_t prev_j1 = (lane == 0) ? carry_j : up_j1;

  if (pos < K) {
    if (s0 == pos) {
      d0 = cd2;
      j0 = cj;
    } else if (s0 > pos && s0 < K) {
      d0 = prev_d0;
      j0 = prev_j0;
    }
    if (s1 == pos) {
      d1 = cd2;
      j1 = cj;
    } else if (s1 > pos && s1 < K) {
      d1 = prev_d1;
      j1 = prev_j1;
    }
    const int last_lane = static_cast<int>((K <= 32u) ? (K - 1u) : (K - 33u));
    max_d2 = (K <= 32u) ? __shfl_sync(0xffffffffu, d0, last_lane)
                        : __shfl_sync(0xffffffffu, d1, last_lane);
    max_j = (K <= 32u) ? __shfl_sync(0xffffffffu, j0, last_lane)
                       : __shfl_sync(0xffffffffu, j1, last_lane);
  }
}
#endif

__device__ __forceinline__ void edge_knn_write_slot(
    uint64_t slot,
    uint64_t k_base,
    uint32_t N_k,
    bool q_valid,
    float qx,
    float qy,
    float qz,
    int32_t j_val,
    float d2_val,
    float eps,
    bool compute_rbf,
    uint32_t num_rbf,
    float rbf_min,
    float rbf_step,
    float inv_sigma,
    bool compute_unit,
    const float* __restrict__ coords_k,
    int32_t* __restrict__ nbr_idx,
    float* __restrict__ nbr_dist,
    float* __restrict__ nbr_mask,
    float* __restrict__ rbf_out,
    float* __restrict__ unit_vec_out) {
  const bool valid = q_valid && (j_val >= 0) && (static_cast<uint32_t>(j_val) < N_k);
  if (valid) {
    const float dist = sqrtf(d2_val + eps);
    nbr_idx[slot] = j_val;
    nbr_dist[slot] = dist;
    nbr_mask[slot] = 1.0f;
    if (compute_rbf) {
      const uint64_t rbase = slot * num_rbf;
      for (uint32_t r = 0; r < num_rbf; ++r) {
        const float mu = rbf_min + rbf_step * static_cast<float>(r);
        const float t = (dist - mu) * inv_sigma;
        rbf_out[rbase + r] = expf(-t * t);
      }
    }
    if (compute_unit) {
      const uint64_t kj = k_base + static_cast<uint64_t>(j_val);
      const float inv_d = (dist > 0.0f) ? (1.0f / dist) : 0.0f;
      unit_vec_out[slot * 3ULL + 0ULL] = (coords_k[kj * 3ULL + 0ULL] - qx) * inv_d;
      unit_vec_out[slot * 3ULL + 1ULL] = (coords_k[kj * 3ULL + 1ULL] - qy) * inv_d;
      unit_vec_out[slot * 3ULL + 2ULL] = (coords_k[kj * 3ULL + 2ULL] - qz) * inv_d;
    }
  } else {
    nbr_idx[slot] = 0;
    nbr_dist[slot] = 0.0f;
    nbr_mask[slot] = 0.0f;
    if (compute_rbf) {
      const uint64_t rbase = slot * num_rbf;
      for (uint32_t r = 0; r < num_rbf; ++r) {
        rbf_out[rbase + r] = 0.0f;
      }
    }
    if (compute_unit) {
      unit_vec_out[slot * 3ULL + 0ULL] = 0.0f;
      unit_vec_out[slot * 3ULL + 1ULL] = 0.0f;
      unit_vec_out[slot * 3ULL + 2ULL] = 0.0f;
    }
  }
}

__global__ __launch_bounds__(kBlockThreads) void edge_knn_build_kernel(
    uint32_t B,
    uint32_t N_q,
    uint32_t N_k,
    uint32_t K,
    uint32_t num_rbf,
    bool exclude_self,
    bool compute_rbf,
    bool compute_unit,
    float rbf_min,
    float rbf_step,
    float inv_sigma,
    float eps,
    const float* __restrict__ coords_q,
    const float* __restrict__ coords_k,
    const float* __restrict__ mask_q,
    const float* __restrict__ mask_k,
    int32_t* __restrict__ nbr_idx,
    float* __restrict__ nbr_dist,
    float* __restrict__ nbr_mask,
    float* __restrict__ rbf_out,
    float* __restrict__ unit_vec_out) {
  __shared__ float s_kx[kKnnTileK];
  __shared__ float s_ky[kKnnTileK];
  __shared__ float s_kz[kKnnTileK];
  __shared__ uint8_t s_kvalid[kKnnTileK];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float inf = INFINITY;
  const int32_t max_sentinel = 0x7fffffff;

  const uint32_t q_blocks = (N_q + static_cast<uint32_t>(kWarpsPerBlock) - 1u) /
                            static_cast<uint32_t>(kWarpsPerBlock);
  const uint32_t qb_idx = blockIdx.x;
  if (qb_idx >= q_blocks) return;

  const uint32_t i = qb_idx * static_cast<uint32_t>(kWarpsPerBlock) + static_cast<uint32_t>(warp);
  const bool has_q = (i < N_q);

  for (uint32_t b = blockIdx.y; b < B; b += gridDim.y) {
    const uint64_t q_base = static_cast<uint64_t>(b) * N_q;
    const uint64_t k_base = static_cast<uint64_t>(b) * N_k;

    float qx = 0.0f, qy = 0.0f, qz = 0.0f;
    bool q_valid = false;
    if (has_q) {
      const uint64_t qi = q_base + i;
      qx = coords_q[qi * 3ULL + 0ULL];
      qy = coords_q[qi * 3ULL + 1ULL];
      qz = coords_q[qi * 3ULL + 2ULL];
      const bool mq_ok = !mask_q || (isfinite(mask_q[qi]) && mask_q[qi] > 0.0f);
      q_valid = mq_ok && isfinite(qx) && isfinite(qy) && isfinite(qz);
    }

    float d0 = inf, d1 = inf;
    int32_t j0 = max_sentinel, j1 = max_sentinel;
    float max_d2 = inf;
    int32_t max_j = max_sentinel;

    for (uint32_t tile0 = 0; tile0 < N_k; tile0 += static_cast<uint32_t>(kKnnTileK)) {
      const uint32_t rem = N_k - tile0;
      const uint32_t tile_len = (rem < static_cast<uint32_t>(kKnnTileK))
                                    ? rem
                                    : static_cast<uint32_t>(kKnnTileK);

      for (uint32_t t = static_cast<uint32_t>(tid); t < tile_len; t += kBlockThreads) {
        const uint32_t j = tile0 + t;
        const uint64_t kj = k_base + j;
        const float kx = coords_k[kj * 3ULL + 0ULL];
        const float ky = coords_k[kj * 3ULL + 1ULL];
        const float kz = coords_k[kj * 3ULL + 2ULL];
        const bool mk_ok = !mask_k || (isfinite(mask_k[kj]) && mask_k[kj] > 0.0f);
        const bool kv = mk_ok && isfinite(kx) && isfinite(ky) && isfinite(kz);
        s_kx[t] = kx;
        s_ky[t] = ky;
        s_kz[t] = kz;
        s_kvalid[t] = kv ? 1u : 0u;
      }
      __syncthreads();

      if (q_valid) {
        for (uint32_t base = 0; base < tile_len; base += 32u) {
          const uint32_t t = base + static_cast<uint32_t>(lane);
          float d2 = inf;
          int32_t j = max_sentinel;
          bool cand = false;
          if (t < tile_len && s_kvalid[t] != 0u) {
            const uint32_t ju = tile0 + t;
            if (!exclude_self || ju != i) {
              const float dx = s_kx[t] - qx;
              const float dy = s_ky[t] - qy;
              const float dz = s_kz[t] - qz;
              d2 = dx * dx + dy * dy + dz * dz;
              if (isfinite(d2) && isfinite(d2 + eps)) {
                j = static_cast<int32_t>(ju);
                cand = (d2 < max_d2) || (d2 == max_d2 && j < max_j);
              }
            }
          }
#if defined(__CUDA_ARCH__)
          uint32_t hits = __ballot_sync(0xffffffffu, cand);
          while (hits != 0u) {
            const int src_lane = __ffs(static_cast<int>(hits)) - 1;
            hits &= (hits - 1u);
            const float cd2 = __shfl_sync(0xffffffffu, d2, src_lane);
            const int32_t cj = __shfl_sync(0xffffffffu, j, src_lane);
            if (cd2 < max_d2 || (cd2 == max_d2 && cj < max_j)) {
              edge_knn_insert_sorted(cd2, cj, K, lane, d0, j0, d1, j1, max_d2, max_j);
            }
          }
#else
          (void)cand;
#endif
        }
      }
      __syncthreads();
    }

    if (has_q) {
      const uint64_t out_row = (q_base + i) * K;
      const uint32_t s0 = static_cast<uint32_t>(lane);
      const uint32_t s1 = s0 + 32u;
      if (s0 < K) {
        edge_knn_write_slot(
            out_row + s0, k_base, N_k, q_valid, qx, qy, qz, j0, d0, eps,
            compute_rbf, num_rbf, rbf_min, rbf_step, inv_sigma,
            compute_unit, coords_k, nbr_idx, nbr_dist, nbr_mask, rbf_out, unit_vec_out);
      }
      if (s1 < K) {
        edge_knn_write_slot(
            out_row + s1, k_base, N_k, q_valid, qx, qy, qz, j1, d1, eps,
            compute_rbf, num_rbf, rbf_min, rbf_step, inv_sigma,
            compute_unit, coords_k, nbr_idx, nbr_dist, nbr_mask, rbf_out, unit_vec_out);
      }
    }
  }
}

// ============================================================================
// Primitive 2: Fused sparse K-neighbor multi-head attention fwd & bwd
// - D <= 16: 16-lane sub-warp per (b, i, h) row (2 rows/warp, 100% active lanes!)
// - D <= 32: 1 warp per (b, i, h) row (1 elem/lane, zero dead d1 branch)
// - D <= 64: 1 warp per (b, i, h) row (2 elems/lane, 0 B spills)
// - Fused s_logit/s_alpha + parallel preload of nbr_idx/mask/bias & d_edge_bias
//   stores, <= 3 KiB static SMEM per block on bwd (2 warps = 4 sub-warps).
// ============================================================================

template <bool IsBf16, bool HasBias, bool HasMask>
__global__ __launch_bounds__(kBlockThreads) void edge_attn_fwd_sw16_kernel(
    uint32_t N_q,
    uint32_t N_k,
    uint32_t K,
    uint32_t H,
    uint32_t D,
    uint64_t total_rows,
    float scale,
    const void* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const int32_t* __restrict__ nbr_idx,
    const void* __restrict__ edge_bias,
    const float* __restrict__ nbr_mask,
    void* __restrict__ out,
    float* __restrict__ lse) {
  constexpr int kGroupsPerBlock = kBlockThreads / 16;  // 8 sub-warps
  const int group_in_blk = threadIdx.x >> 4;
  const int sub_lane = threadIdx.x & 15;
  const int warp_half = (threadIdx.x & 31) >> 4;
  const unsigned sub_mask = warp_half ? 0xffff0000u : 0x0000ffffu;
  const uint32_t d0 = static_cast<uint32_t>(sub_lane);
  const bool has_d0 = (d0 < D);
  const uint64_t HD = static_cast<uint64_t>(H) * D;
  const uint64_t KH = static_cast<uint64_t>(K) * H;
  const uint64_t row_stride = static_cast<uint64_t>(gridDim.x) * kGroupsPerBlock;

  for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * kGroupsPerBlock + group_in_blk;
       row < total_rows;
       row += row_stride) {
    const uint32_t h = static_cast<uint32_t>(row % H);
    const uint64_t qi = row / H;
    const uint64_t b = qi / N_q;
    const uint64_t k_b_off = b * N_k;
    const uint64_t q_off = qi * HD + static_cast<uint64_t>(h) * D;
    const uint64_t nbr_row = qi * K;
    const uint64_t bias_row = qi * KH;

    const float q0 = has_d0 ? edge_load<IsBf16>(q, q_off + d0) : 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc0 = 0.0f;

    // Preload K <= 64 neighbor indices & masks in parallel across 16 lanes (4/lane).
    int32_t j_cache[4];
    float b_cache[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const uint32_t m = static_cast<uint32_t>(sub_lane + (t << 4));
      int32_t jv = -1;
      float bv = 0.0f;
      if (m < K) {
        const int32_t raw_j = nbr_idx[nbr_row + m];
        bool ok = (raw_j >= 0 && static_cast<uint32_t>(raw_j) < N_k);
        if constexpr (HasMask) {
          if (ok) {
            const float mv = nbr_mask[nbr_row + m];
            if (!isfinite(mv) || mv <= 0.0f) ok = false;
          }
        }
        if (ok) {
          jv = raw_j;
          if constexpr (HasBias) {
            bv = edge_load<IsBf16>(edge_bias, bias_row + static_cast<uint64_t>(m) * H + h);
          }
        }
      }
      j_cache[t] = jv;
      b_cache[t] = bv;
    }

    const int lane_off = warp_half ? 16 : 0;
    for (uint32_t m = 0; m < K; ++m) {
      const int t = static_cast<int>(m >> 4);
      const int src_l = lane_off + static_cast<int>(m & 15u);
      const int32_t j = edge_shfl(
          sub_mask, (t == 0) ? j_cache[0] : (t == 1) ? j_cache[1] : (t == 2) ? j_cache[2] : j_cache[3], src_l);
      if (j < 0) continue;
      const uint64_t kv_off = (k_b_off + static_cast<uint64_t>(j)) * HD + static_cast<uint64_t>(h) * D;
      const float prod = has_d0 ? (q0 * edge_load<IsBf16>(k, kv_off + d0)) : 0.0f;
      float logit = scale * edge_subwarp16_sum(prod, sub_mask);
      if constexpr (HasBias) {
        const float bv = edge_shfl(
            sub_mask, (t == 0) ? b_cache[0] : (t == 1) ? b_cache[1] : (t == 2) ? b_cache[2] : b_cache[3], src_l);
        logit += bv;
      }
      if (!isfinite(logit)) continue;
      const float new_max = fmaxf(m_max, logit);
      const float corr = isfinite(m_max) ? expf(m_max - new_max) : 0.0f;
      const float w = expf(logit - new_max);
      l_sum = l_sum * corr + w;
      if (has_d0) acc0 = acc0 * corr + w * edge_load<IsBf16>(v, kv_off + d0);
      m_max = new_max;
    }

    if (l_sum > 0.0f && isfinite(l_sum)) {
      const float inv_l = 1.0f / l_sum;
      if (has_d0) edge_store<IsBf16>(out, q_off + d0, acc0 * inv_l);
      if (lse && sub_lane == 0) lse[row] = m_max + logf(l_sum);
    } else {
      if (has_d0) edge_store<IsBf16>(out, q_off + d0, 0.0f);
      if (lse && sub_lane == 0) lse[row] = 0.0f;
    }
  }
}

template <bool IsBf16, bool HasBias, bool HasMask, bool UseD1>
__global__ __launch_bounds__(kBlockThreads) void edge_attn_fwd_kernel(
    uint32_t N_q,
    uint32_t N_k,
    uint32_t K,
    uint32_t H,
    uint32_t D,
    uint64_t total_rows,
    float scale,
    const void* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const int32_t* __restrict__ nbr_idx,
    const void* __restrict__ edge_bias,
    const float* __restrict__ nbr_mask,
    void* __restrict__ out,
    float* __restrict__ lse) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint32_t d0 = static_cast<uint32_t>(lane);
  const uint32_t d1 = d0 + 32u;
  const bool has_d0 = (d0 < D);
  const bool has_d1 = UseD1 && (d1 < D);
  const uint64_t HD = static_cast<uint64_t>(H) * D;
  const uint64_t KH = static_cast<uint64_t>(K) * H;
  const uint64_t row_stride = static_cast<uint64_t>(gridDim.x) * kWarpsPerBlock;

  for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * kWarpsPerBlock + warp;
       row < total_rows;
       row += row_stride) {
    const uint32_t h = static_cast<uint32_t>(row % H);
    const uint64_t qi = row / H;
    const uint64_t b = qi / N_q;
    const uint64_t k_b_off = b * N_k;
    const uint64_t q_off = qi * HD + static_cast<uint64_t>(h) * D;
    const uint64_t nbr_row = qi * K;
    const uint64_t bias_row = qi * KH;

    const float q0 = has_d0 ? edge_load<IsBf16>(q, q_off + d0) : 0.0f;
    const float q1 = has_d1 ? edge_load<IsBf16>(q, q_off + d1) : 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    // Parallel preload of K <= 64 neighbor indices, masks, and biases (2/lane).
    int32_t j_reg0 = -1, j_reg1 = -1;
    float b_reg0 = 0.0f, b_reg1 = 0.0f;
    const uint32_t m0 = static_cast<uint32_t>(lane);
    const uint32_t m1 = m0 + 32u;
    if (m0 < K) {
      const int32_t rj = nbr_idx[nbr_row + m0];
      bool ok = (rj >= 0 && static_cast<uint32_t>(rj) < N_k);
      if constexpr (HasMask) {
        if (ok) {
          const float mv = nbr_mask[nbr_row + m0];
          if (!isfinite(mv) || mv <= 0.0f) ok = false;
        }
      }
      if (ok) {
        j_reg0 = rj;
        if constexpr (HasBias) {
          b_reg0 = edge_load<IsBf16>(edge_bias, bias_row + static_cast<uint64_t>(m0) * H + h);
        }
      }
    }
    if (m1 < K) {
      const int32_t rj = nbr_idx[nbr_row + m1];
      bool ok = (rj >= 0 && static_cast<uint32_t>(rj) < N_k);
      if constexpr (HasMask) {
        if (ok) {
          const float mv = nbr_mask[nbr_row + m1];
          if (!isfinite(mv) || mv <= 0.0f) ok = false;
        }
      }
      if (ok) {
        j_reg1 = rj;
        if constexpr (HasBias) {
          b_reg1 = edge_load<IsBf16>(edge_bias, bias_row + static_cast<uint64_t>(m1) * H + h);
        }
      }
    }

    for (uint32_t m = 0; m < K; ++m) {
      const int src_l = static_cast<int>(m & 31u);
      const int32_t j = edge_shfl(0xffffffffu, (m < 32u) ? j_reg0 : j_reg1, src_l);
      if (j < 0) continue;
      const uint64_t kv_off = (k_b_off + static_cast<uint64_t>(j)) * HD + static_cast<uint64_t>(h) * D;
      float prod = 0.0f;
      if (has_d0) prod += q0 * edge_load<IsBf16>(k, kv_off + d0);
      if constexpr (UseD1) {
        if (has_d1) prod += q1 * edge_load<IsBf16>(k, kv_off + d1);
      }
      float logit = scale * edge_warp_sum(prod);
      if constexpr (HasBias) {
        logit += edge_shfl(0xffffffffu, (m < 32u) ? b_reg0 : b_reg1, src_l);
      }
      if (!isfinite(logit)) continue;
      const float new_max = fmaxf(m_max, logit);
      const float corr = isfinite(m_max) ? expf(m_max - new_max) : 0.0f;
      const float w = expf(logit - new_max);
      l_sum = l_sum * corr + w;
      if (has_d0) acc0 = acc0 * corr + w * edge_load<IsBf16>(v, kv_off + d0);
      if constexpr (UseD1) {
        if (has_d1) acc1 = acc1 * corr + w * edge_load<IsBf16>(v, kv_off + d1);
      }
      m_max = new_max;
    }

    if (l_sum > 0.0f && isfinite(l_sum)) {
      const float inv_l = 1.0f / l_sum;
      if (has_d0) edge_store<IsBf16>(out, q_off + d0, acc0 * inv_l);
      if constexpr (UseD1) {
        if (has_d1) edge_store<IsBf16>(out, q_off + d1, acc1 * inv_l);
      }
      if (lse && lane == 0) lse[row] = m_max + logf(l_sum);
    } else {
      if (has_d0) edge_store<IsBf16>(out, q_off + d0, 0.0f);
      if constexpr (UseD1) {
        if (has_d1) edge_store<IsBf16>(out, q_off + d1, 0.0f);
      }
      if (lse && lane == 0) lse[row] = 0.0f;
    }
  }
}

template <bool IsBf16, bool HasBias, bool HasMask>
__global__ __launch_bounds__(kAttnBwdThreads) void edge_attn_bwd_sw16_kernel(
    uint32_t N_q,
    uint32_t N_k,
    uint32_t K,
    uint32_t H,
    uint32_t D,
    uint64_t total_rows,
    float scale,
    const void* __restrict__ d_out,
    const void* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const int32_t* __restrict__ nbr_idx,
    const void* __restrict__ edge_bias,
    const float* __restrict__ nbr_mask,
    const float* __restrict__ lse,
    void* __restrict__ d_q,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    void* __restrict__ d_edge_bias) {
  constexpr int kGroupsPerBlock = kAttnBwdThreads / 16;  // 4 sub-warps -> 3 KiB static SMEM!
  __shared__ int32_t s_j[kGroupsPerBlock][AFM_EDGE_MAX_K];
  __shared__ float s_val[kGroupsPerBlock][AFM_EDGE_MAX_K];     // logit -> alpha (reused in-place!)
  __shared__ float s_dalpha[kGroupsPerBlock][AFM_EDGE_MAX_K];

  const int grp = threadIdx.x >> 4;
  const int sub_lane = threadIdx.x & 15;
  const int warp_half = (threadIdx.x & 31) >> 4;
  const unsigned sub_mask = warp_half ? 0xffff0000u : 0x0000ffffu;
  const uint32_t d0 = static_cast<uint32_t>(sub_lane);
  const bool has_d0 = (d0 < D);
  const uint64_t HD = static_cast<uint64_t>(H) * D;
  const uint64_t KH = static_cast<uint64_t>(K) * H;
  const uint64_t row_stride = static_cast<uint64_t>(gridDim.x) * kGroupsPerBlock;
  (void)lse;

  for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * kGroupsPerBlock + grp;
       row < total_rows;
       row += row_stride) {
    const uint32_t h = static_cast<uint32_t>(row % H);
    const uint64_t qi = row / H;
    const uint64_t b = qi / N_q;
    const uint64_t k_b_off = b * N_k;
    const uint64_t q_off = qi * HD + static_cast<uint64_t>(h) * D;
    const uint64_t nbr_row = qi * K;
    const uint64_t bias_row = qi * KH;

    const float q0 = has_d0 ? edge_load<IsBf16>(q, q_off + d0) : 0.0f;
    const float do0 = has_d0 ? edge_load<IsBf16>(d_out, q_off + d0) : 0.0f;

    // Parallel preload of nbr_idx, nbr_mask, and edge_bias into shared memory.
    for (uint32_t m = static_cast<uint32_t>(sub_lane); m < K; m += 16u) {
      const int32_t rj = nbr_idx[nbr_row + m];
      bool ok = (rj >= 0 && static_cast<uint32_t>(rj) < N_k);
      if constexpr (HasMask) {
        if (ok) {
          const float mv = nbr_mask[nbr_row + m];
          if (!isfinite(mv) || mv <= 0.0f) ok = false;
        }
      }
      s_j[grp][m] = ok ? rj : -1;
      s_val[grp][m] = (ok && HasBias)
                          ? edge_load<IsBf16>(edge_bias, bias_row + static_cast<uint64_t>(m) * H + h)
                          : 0.0f;
    }
    __syncwarp(sub_mask);

    for (uint32_t m = 0; m < K; ++m) {
      const int32_t j = s_j[grp][m];
      if (j < 0) {
        if (sub_lane == 0) {
          s_val[grp][m] = -INFINITY;
          s_dalpha[grp][m] = 0.0f;
        }
        continue;
      }
      const uint64_t kv_off = (k_b_off + static_cast<uint64_t>(j)) * HD + static_cast<uint64_t>(h) * D;
      float p_qk = 0.0f;
      float p_dov = 0.0f;
      if (has_d0) {
        p_qk = q0 * edge_load<IsBf16>(k, kv_off + d0);
        p_dov = do0 * edge_load<IsBf16>(v, kv_off + d0);
      }
      float logit = scale * edge_subwarp16_sum(p_qk, sub_mask);
      const float dalpha = edge_subwarp16_sum(p_dov, sub_mask);
      if constexpr (HasBias) logit += s_val[grp][m];
      if (sub_lane == 0) {
        if (isfinite(logit)) {
          s_val[grp][m] = logit;
          s_dalpha[grp][m] = dalpha;
        } else {
          s_j[grp][m] = -1;
          s_val[grp][m] = -INFINITY;
          s_dalpha[grp][m] = 0.0f;
        }
      }
    }
    __syncwarp(sub_mask);

    float local_max = -INFINITY;
    for (uint32_t m = static_cast<uint32_t>(sub_lane); m < K; m += 16u) {
      if (s_j[grp][m] >= 0 && isfinite(s_val[grp][m])) {
        local_max = fmaxf(local_max, s_val[grp][m]);
      }
    }
    const float row_max = edge_subwarp16_max(local_max, sub_mask);

    if (!isfinite(row_max)) {
      if (d_q && has_d0) edge_store<IsBf16>(d_q, q_off + d0, 0.0f);
      if constexpr (HasBias) {
        if (d_edge_bias) {
          for (uint32_t m = static_cast<uint32_t>(sub_lane); m < K; m += 16u) {
            edge_store<IsBf16>(d_edge_bias, bias_row + static_cast<uint64_t>(m) * H + h, 0.0f);
          }
        }
      }
      continue;
    }

    float local_sum = 0.0f;
    for (uint32_t m = static_cast<uint32_t>(sub_lane); m < K; m += 16u) {
      if (s_j[grp][m] >= 0 && isfinite(s_val[grp][m])) {
        const float e = expf(s_val[grp][m] - row_max);
        s_val[grp][m] = e;
        local_sum += e;
      } else {
        s_val[grp][m] = 0.0f;
      }
    }
    const float l_sum = edge_subwarp16_sum(local_sum, sub_mask);
    if (!(l_sum > 0.0f && isfinite(l_sum))) {
      if (d_q && has_d0) edge_store<IsBf16>(d_q, q_off + d0, 0.0f);
      if constexpr (HasBias) {
        if (d_edge_bias) {
          for (uint32_t m = static_cast<uint32_t>(sub_lane); m < K; m += 16u) {
            edge_store<IsBf16>(d_edge_bias, bias_row + static_cast<uint64_t>(m) * H + h, 0.0f);
          }
        }
      }
      continue;
    }

    const float inv_sum = 1.0f / l_sum;
    float local_delta = 0.0f;
    for (uint32_t m = static_cast<uint32_t>(sub_lane); m < K; m += 16u) {
      const float a = s_val[grp][m] * inv_sum;
      s_val[grp][m] = a;
      if (s_j[grp][m] >= 0) local_delta += a * s_dalpha[grp][m];
    }
    const float delta = edge_subwarp16_sum(local_delta, sub_mask);
    __syncwarp(sub_mask);

    if constexpr (HasBias) {
      if (d_edge_bias) {
        for (uint32_t m = static_cast<uint32_t>(sub_lane); m < K; m += 16u) {
          const float dl = (s_j[grp][m] >= 0) ? (s_val[grp][m] * (s_dalpha[grp][m] - delta)) : 0.0f;
          edge_store<IsBf16>(d_edge_bias, bias_row + static_cast<uint64_t>(m) * H + h, dl);
        }
      }
    }

    float dq0 = 0.0f;
    for (uint32_t m = 0; m < K; ++m) {
      const int32_t j = s_j[grp][m];
      if (j < 0) continue;
      const float alpha = s_val[grp][m];
      const float scale_dl = scale * alpha * (s_dalpha[grp][m] - delta);
      const uint64_t kv_off = (k_b_off + static_cast<uint64_t>(j)) * HD + static_cast<uint64_t>(h) * D;
      if (d_q && has_d0) dq0 += scale_dl * edge_load<IsBf16>(k, kv_off + d0);
      if (dk_f32 && has_d0) edge_atomic_add_f32(&dk_f32[kv_off + d0], scale_dl * q0);
      if (dv_f32 && has_d0) edge_atomic_add_f32(&dv_f32[kv_off + d0], alpha * do0);
    }
    if (d_q && has_d0) edge_store<IsBf16>(d_q, q_off + d0, dq0);
  }
}

template <bool IsBf16, bool HasBias, bool HasMask, bool UseD1>
__global__ __launch_bounds__(kAttnBwdThreads) void edge_attn_bwd_kernel(
    uint32_t N_q,
    uint32_t N_k,
    uint32_t K,
    uint32_t H,
    uint32_t D,
    uint64_t total_rows,
    float scale,
    const void* __restrict__ d_out,
    const void* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const int32_t* __restrict__ nbr_idx,
    const void* __restrict__ edge_bias,
    const float* __restrict__ nbr_mask,
    const float* __restrict__ lse,
    void* __restrict__ d_q,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    void* __restrict__ d_edge_bias) {
  __shared__ int32_t s_j[kAttnBwdWarps][AFM_EDGE_MAX_K];
  __shared__ float s_val[kAttnBwdWarps][AFM_EDGE_MAX_K];     // logit -> alpha (reused in-place!)
  __shared__ float s_dalpha[kAttnBwdWarps][AFM_EDGE_MAX_K];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint32_t d0 = static_cast<uint32_t>(lane);
  const uint32_t d1 = d0 + 32u;
  const bool has_d0 = (d0 < D);
  const bool has_d1 = UseD1 && (d1 < D);
  const uint64_t HD = static_cast<uint64_t>(H) * D;
  const uint64_t KH = static_cast<uint64_t>(K) * H;
  const uint64_t row_stride = static_cast<uint64_t>(gridDim.x) * kAttnBwdWarps;

  (void)lse;
  for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * kAttnBwdWarps + warp;
       row < total_rows;
       row += row_stride) {
    const uint32_t h = static_cast<uint32_t>(row % H);
    const uint64_t qi = row / H;
    const uint64_t b = qi / N_q;
    const uint64_t k_b_off = b * N_k;
    const uint64_t q_off = qi * HD + static_cast<uint64_t>(h) * D;
    const uint64_t nbr_row = qi * K;
    const uint64_t bias_row = qi * KH;

    const float q0 = has_d0 ? edge_load<IsBf16>(q, q_off + d0) : 0.0f;
    const float q1 = has_d1 ? edge_load<IsBf16>(q, q_off + d1) : 0.0f;
    const float do0 = has_d0 ? edge_load<IsBf16>(d_out, q_off + d0) : 0.0f;
    const float do1 = has_d1 ? edge_load<IsBf16>(d_out, q_off + d1) : 0.0f;

    // Parallel preload of nbr_idx, nbr_mask, and edge_bias across 32 lanes (2/lane).
    const uint32_t m0 = static_cast<uint32_t>(lane);
    const uint32_t m1 = m0 + 32u;
    if (m0 < K) {
      const int32_t rj = nbr_idx[nbr_row + m0];
      bool ok = (rj >= 0 && static_cast<uint32_t>(rj) < N_k);
      if constexpr (HasMask) {
        if (ok) {
          const float mv = nbr_mask[nbr_row + m0];
          if (!isfinite(mv) || mv <= 0.0f) ok = false;
        }
      }
      s_j[warp][m0] = ok ? rj : -1;
      s_val[warp][m0] = (ok && HasBias)
                            ? edge_load<IsBf16>(edge_bias, bias_row + static_cast<uint64_t>(m0) * H + h)
                            : 0.0f;
    }
    if (m1 < K) {
      const int32_t rj = nbr_idx[nbr_row + m1];
      bool ok = (rj >= 0 && static_cast<uint32_t>(rj) < N_k);
      if constexpr (HasMask) {
        if (ok) {
          const float mv = nbr_mask[nbr_row + m1];
          if (!isfinite(mv) || mv <= 0.0f) ok = false;
        }
      }
      s_j[warp][m1] = ok ? rj : -1;
      s_val[warp][m1] = (ok && HasBias)
                            ? edge_load<IsBf16>(edge_bias, bias_row + static_cast<uint64_t>(m1) * H + h)
                            : 0.0f;
    }
    __syncwarp();

    for (uint32_t m = 0; m < K; ++m) {
      const int32_t j = s_j[warp][m];
      if (j < 0) {
        if (lane == 0) {
          s_val[warp][m] = -INFINITY;
          s_dalpha[warp][m] = 0.0f;
        }
        continue;
      }
      const uint64_t kv_off = (k_b_off + static_cast<uint64_t>(j)) * HD + static_cast<uint64_t>(h) * D;
      float p_qk = 0.0f;
      float p_dov = 0.0f;
      if (has_d0) {
        p_qk += q0 * edge_load<IsBf16>(k, kv_off + d0);
        p_dov += do0 * edge_load<IsBf16>(v, kv_off + d0);
      }
      if constexpr (UseD1) {
        if (has_d1) {
          p_qk += q1 * edge_load<IsBf16>(k, kv_off + d1);
          p_dov += do1 * edge_load<IsBf16>(v, kv_off + d1);
        }
      }
      float logit = scale * edge_warp_sum(p_qk);
      const float dalpha = edge_warp_sum(p_dov);
      if constexpr (HasBias) logit += s_val[warp][m];
      if (lane == 0) {
        if (isfinite(logit)) {
          s_val[warp][m] = logit;
          s_dalpha[warp][m] = dalpha;
        } else {
          s_j[warp][m] = -1;
          s_val[warp][m] = -INFINITY;
          s_dalpha[warp][m] = 0.0f;
        }
      }
    }
    __syncwarp();

    const bool v0 = (m0 < K) && (s_j[warp][m0] >= 0) && isfinite(s_val[warp][m0]);
    const bool v1 = (m1 < K) && (s_j[warp][m1] >= 0) && isfinite(s_val[warp][m1]);
    const float l0 = v0 ? s_val[warp][m0] : -INFINITY;
    const float l1 = v1 ? s_val[warp][m1] : -INFINITY;
    const float row_max = edge_warp_max(fmaxf(l0, l1));

    if (!isfinite(row_max)) {
      if (d_q) {
        if (has_d0) edge_store<IsBf16>(d_q, q_off + d0, 0.0f);
        if constexpr (UseD1) {
          if (has_d1) edge_store<IsBf16>(d_q, q_off + d1, 0.0f);
        }
      }
      if constexpr (HasBias) {
        if (d_edge_bias) {
          if (m0 < K) edge_store<IsBf16>(d_edge_bias, bias_row + static_cast<uint64_t>(m0) * H + h, 0.0f);
          if (m1 < K) edge_store<IsBf16>(d_edge_bias, bias_row + static_cast<uint64_t>(m1) * H + h, 0.0f);
        }
      }
      continue;
    }

    const float e0 = v0 ? expf(l0 - row_max) : 0.0f;
    const float e1 = v1 ? expf(l1 - row_max) : 0.0f;
    const float l_sum = edge_warp_sum(e0 + e1);
    if (!(l_sum > 0.0f && isfinite(l_sum))) {
      if (d_q) {
        if (has_d0) edge_store<IsBf16>(d_q, q_off + d0, 0.0f);
        if constexpr (UseD1) {
          if (has_d1) edge_store<IsBf16>(d_q, q_off + d1, 0.0f);
        }
      }
      if constexpr (HasBias) {
        if (d_edge_bias) {
          if (m0 < K) edge_store<IsBf16>(d_edge_bias, bias_row + static_cast<uint64_t>(m0) * H + h, 0.0f);
          if (m1 < K) edge_store<IsBf16>(d_edge_bias, bias_row + static_cast<uint64_t>(m1) * H + h, 0.0f);
        }
      }
      continue;
    }

    const float inv_sum = 1.0f / l_sum;
    const float a0 = e0 * inv_sum;
    const float a1 = e1 * inv_sum;
    if (m0 < K) s_val[warp][m0] = a0;
    if (m1 < K) s_val[warp][m1] = a1;
    const float da0 = v0 ? s_dalpha[warp][m0] : 0.0f;
    const float da1 = v1 ? s_dalpha[warp][m1] : 0.0f;
    const float delta = edge_warp_sum(a0 * da0 + a1 * da1);
    __syncwarp();

    if constexpr (HasBias) {
      if (d_edge_bias) {
        if (m0 < K) {
          edge_store<IsBf16>(d_edge_bias, bias_row + static_cast<uint64_t>(m0) * H + h, v0 ? (a0 * (da0 - delta)) : 0.0f);
        }
        if (m1 < K) {
          edge_store<IsBf16>(d_edge_bias, bias_row + static_cast<uint64_t>(m1) * H + h, v1 ? (a1 * (da1 - delta)) : 0.0f);
        }
      }
    }

    float dq0 = 0.0f;
    float dq1 = 0.0f;
    for (uint32_t m = 0; m < K; ++m) {
      const int32_t j = s_j[warp][m];
      if (j < 0) continue;
      const float alpha = s_val[warp][m];
      const float scale_dl = scale * alpha * (s_dalpha[warp][m] - delta);
      const uint64_t kv_off = (k_b_off + static_cast<uint64_t>(j)) * HD + static_cast<uint64_t>(h) * D;
      if (d_q) {
        if (has_d0) dq0 += scale_dl * edge_load<IsBf16>(k, kv_off + d0);
        if constexpr (UseD1) {
          if (has_d1) dq1 += scale_dl * edge_load<IsBf16>(k, kv_off + d1);
        }
      }
      if (dk_f32) {
        if (has_d0) edge_atomic_add_f32(&dk_f32[kv_off + d0], scale_dl * q0);
        if constexpr (UseD1) {
          if (has_d1) edge_atomic_add_f32(&dk_f32[kv_off + d1], scale_dl * q1);
        }
      }
      if (dv_f32) {
        if (has_d0) edge_atomic_add_f32(&dv_f32[kv_off + d0], alpha * do0);
        if constexpr (UseD1) {
          if (has_d1) edge_atomic_add_f32(&dv_f32[kv_off + d1], alpha * do1);
        }
      }
    }

    if (d_q) {
      if (has_d0) edge_store<IsBf16>(d_q, q_off + d0, dq0);
      if constexpr (UseD1) {
        if (has_d1) edge_store<IsBf16>(d_q, q_off + d1, dq1);
      }
    }
  }
}

// ============================================================================
// Primitive 3: Fused neighbor gather + optional edge_feat + gate + reduce
// - Native broadcast scalar gate support (ScalarGate=true: [B,N_q,K]/[B,N_q,K,1]).
// - Vectorized warp-per-(b,i,c_tile=128) EdgeF32x4 / EdgeBf16x4 fast path with
//   register-cached nbr_idx/nbr_mask (0 B SMEM, 16x fewer index reads, 4x wider
//   coalesced memory transactions, single-pass MEAN weight_sum via warp shfl,
//   and atomic-free exact FP32 warp reduction for scalar-gate backward!).
// - Clean scalar fallback for odd C or unaligned pointers.
// ============================================================================

template <bool IsBf16, uint32_t ReduceOp, bool HasMask, bool HasEdgeFeat, bool HasGate, bool GateSigmoid, bool ScalarGate>
__global__ __launch_bounds__(kReduceThreads) void edge_reduce_fwd_vec4_kernel(
    uint32_t N_q,
    uint32_t N_k,
    uint32_t K,
    uint32_t C_vec4,
    uint64_t total_qi,
    const void* __restrict__ src_nodes,
    const int32_t* __restrict__ nbr_idx,
    const void* __restrict__ edge_feat,
    const void* __restrict__ gate,
    const float* __restrict__ nbr_mask,
    void* __restrict__ out,
    int32_t* __restrict__ argmax_idx) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint32_t c_vec = blockIdx.y * 32u + static_cast<uint32_t>(lane);
  const bool has_c = (c_vec < C_vec4);
  const uint64_t qi_stride = static_cast<uint64_t>(gridDim.x) * kReduceWarps;
  const uint32_t m0 = static_cast<uint32_t>(lane);
  const uint32_t m1 = m0 + 32u;

  for (uint64_t qi = static_cast<uint64_t>(blockIdx.x) * kReduceWarps + warp;
       qi < total_qi;
       qi += qi_stride) {
    const uint64_t b = qi / N_q;
    const uint64_t k_b_off = b * N_k;
    const uint64_t nbr_row = qi * K;

    int32_t j_reg0 = -1, j_reg1 = -1;
    float w_reg0 = 0.0f, w_reg1 = 0.0f;
    float g_sc0 = 1.0f, g_sc1 = 1.0f;
    if (m0 < K) {
      const int32_t rj = nbr_idx[nbr_row + m0];
      bool ok = (rj >= 0 && static_cast<uint32_t>(rj) < N_k);
      float w = 1.0f;
      if constexpr (HasMask) {
        if (ok) {
          w = nbr_mask[nbr_row + m0];
          if (!isfinite(w) || w <= 0.0f) ok = false;
        }
      }
      if (ok) {
        j_reg0 = rj;
        w_reg0 = w;
        if constexpr (HasGate && ScalarGate) {
          const float rg = edge_load<IsBf16>(gate, nbr_row + m0);
          g_sc0 = GateSigmoid ? edge_sigmoid_f32(rg) : rg;
        }
      }
    }
    if (m1 < K) {
      const int32_t rj = nbr_idx[nbr_row + m1];
      bool ok = (rj >= 0 && static_cast<uint32_t>(rj) < N_k);
      float w = 1.0f;
      if constexpr (HasMask) {
        if (ok) {
          w = nbr_mask[nbr_row + m1];
          if (!isfinite(w) || w <= 0.0f) ok = false;
        }
      }
      if (ok) {
        j_reg1 = rj;
        w_reg1 = w;
        if constexpr (HasGate && ScalarGate) {
          const float rg = edge_load<IsBf16>(gate, nbr_row + m1);
          g_sc1 = GateSigmoid ? edge_sigmoid_f32(rg) : rg;
        }
      }
    }

    float weight_sum = 0.0f;
    if constexpr (ReduceOp == AFM_EDGE_REDUCE_MEAN) {
      weight_sum = edge_warp_sum(w_reg0 + w_reg1);
    }

    float acc[4];
    int32_t win_m[4] = {-1, -1, -1, -1};
    bool any_valid = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      acc[k] = (ReduceOp == AFM_EDGE_REDUCE_MAX) ? -INFINITY : 0.0f;
    }

    const uint64_t edge_vec_row = qi * K * C_vec4;
    for (uint32_t m = 0; m < K; ++m) {
      const int src_l = static_cast<int>(m & 31u);
      const int32_t j = edge_shfl(0xffffffffu, (m < 32u) ? j_reg0 : j_reg1, src_l);
      if (j < 0) continue;
      any_valid = true;
      float g_sc = 0.0f;
      if constexpr (HasGate && ScalarGate) {
        g_sc = edge_shfl(0xffffffffu, (m < 32u) ? g_sc0 : g_sc1, src_l);
      }
      if (!has_c) continue;
      const uint64_t src_v = (k_b_off + static_cast<uint64_t>(j)) * C_vec4 + c_vec;
      const uint64_t edge_v = edge_vec_row + static_cast<uint64_t>(m) * C_vec4 + c_vec;
      float base[4];
      edge_load4<IsBf16>(src_nodes, src_v, base);
      if constexpr (HasEdgeFeat) {
        float ef[4];
        edge_load4<IsBf16>(edge_feat, edge_v, ef);
#pragma unroll
        for (int k = 0; k < 4; ++k) base[k] += ef[k];
      }
      if constexpr (HasGate) {
        if constexpr (ScalarGate) {
#pragma unroll
          for (int k = 0; k < 4; ++k) base[k] *= g_sc;
        } else {
          float gv[4];
          edge_load4<IsBf16>(gate, edge_v, gv);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float g = GateSigmoid ? edge_sigmoid_f32(gv[k]) : gv[k];
            base[k] *= g;
          }
        }
      }
      if constexpr (ReduceOp == AFM_EDGE_REDUCE_MAX) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (win_m[k] < 0 || base[k] > acc[k]) {
            acc[k] = base[k];
            win_m[k] = static_cast<int32_t>(m);
          }
        }
      } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[k] += base[k];
      }
    }

    if (has_c) {
      float out_v[4];
      if (!any_valid) {
#pragma unroll
        for (int k = 0; k < 4; ++k) out_v[k] = 0.0f;
      } else if constexpr (ReduceOp == AFM_EDGE_REDUCE_MEAN) {
        const float denom = (weight_sum > 0.0f) ? fmaxf(weight_sum, 1.0f) : 0.0f;
        const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) out_v[k] = acc[k] * inv;
      } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) out_v[k] = acc[k];
      }
      edge_store4<IsBf16>(out, qi * C_vec4 + c_vec, out_v);
      if constexpr (ReduceOp == AFM_EDGE_REDUCE_MAX) {
        if (argmax_idx) {
          const uint64_t am_base = (qi * C_vec4 + c_vec) * 4ULL;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            argmax_idx[am_base + k] = any_valid ? win_m[k] : -1;
          }
        }
      }
    }
  }
}

template <bool IsBf16, uint32_t ReduceOp, bool HasMask, bool HasEdgeFeat, bool HasGate, bool GateSigmoid, bool ScalarGate>
__global__ __launch_bounds__(kReduceThreads) void edge_reduce_bwd_vec4_kernel(
    uint32_t N_q,
    uint32_t N_k,
    uint32_t K,
    uint32_t C_vec4,
    uint64_t total_qi,
    const void* __restrict__ d_out,
    const void* __restrict__ src_nodes,
    const int32_t* __restrict__ nbr_idx,
    const void* __restrict__ edge_feat,
    const void* __restrict__ gate,
    const float* __restrict__ nbr_mask,
    const int32_t* __restrict__ argmax_idx,
    float* __restrict__ dsrc_f32,
    void* __restrict__ d_edge_feat,
    void* __restrict__ d_gate) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint64_t qi_stride = static_cast<uint64_t>(gridDim.x) * kReduceWarps;
  const uint32_t m0 = static_cast<uint32_t>(lane);
  const uint32_t m1 = m0 + 32u;
  const uint32_t c_tile_start = ScalarGate ? 0u : (blockIdx.y * 32u);
  const uint32_t c_tile_step = ScalarGate ? 32u : (gridDim.y * 32u);
  const uint32_t c_tile_end =
      ScalarGate ? C_vec4 : (((blockIdx.y + 1u) * 32u < C_vec4) ? ((blockIdx.y + 1u) * 32u) : C_vec4);

  for (uint64_t qi = static_cast<uint64_t>(blockIdx.x) * kReduceWarps + warp;
       qi < total_qi;
       qi += qi_stride) {
    const uint64_t b = qi / N_q;
    const uint64_t k_b_off = b * N_k;
    const uint64_t nbr_row = qi * K;
    const uint64_t edge_vec_row = qi * K * C_vec4;

    int32_t j_reg0 = -1, j_reg1 = -1;
    float w_reg0 = 0.0f, w_reg1 = 0.0f;
    float g_sc0 = 1.0f, dg_sc0 = 0.0f;
    float g_sc1 = 1.0f, dg_sc1 = 0.0f;
    if (m0 < K) {
      const int32_t rj = nbr_idx[nbr_row + m0];
      bool ok = (rj >= 0 && static_cast<uint32_t>(rj) < N_k);
      float w = 1.0f;
      if constexpr (HasMask) {
        if (ok) {
          w = nbr_mask[nbr_row + m0];
          if (!isfinite(w) || w <= 0.0f) ok = false;
        }
      }
      if (ok) {
        j_reg0 = rj;
        w_reg0 = w;
        if constexpr (HasGate && ScalarGate) {
          const float rg = edge_load<IsBf16>(gate, nbr_row + m0);
          if constexpr (GateSigmoid) {
            g_sc0 = edge_sigmoid_f32(rg);
            dg_sc0 = g_sc0 * (1.0f - g_sc0);
          } else {
            g_sc0 = rg;
            dg_sc0 = 1.0f;
          }
        }
      }
    }
    if (m1 < K) {
      const int32_t rj = nbr_idx[nbr_row + m1];
      bool ok = (rj >= 0 && static_cast<uint32_t>(rj) < N_k);
      float w = 1.0f;
      if constexpr (HasMask) {
        if (ok) {
          w = nbr_mask[nbr_row + m1];
          if (!isfinite(w) || w <= 0.0f) ok = false;
        }
      }
      if (ok) {
        j_reg1 = rj;
        w_reg1 = w;
        if constexpr (HasGate && ScalarGate) {
          const float rg = edge_load<IsBf16>(gate, nbr_row + m1);
          if constexpr (GateSigmoid) {
            g_sc1 = edge_sigmoid_f32(rg);
            dg_sc1 = g_sc1 * (1.0f - g_sc1);
          } else {
            g_sc1 = rg;
            dg_sc1 = 1.0f;
          }
        }
      }
    }

    float inv_denom = 1.0f;
    if constexpr (ReduceOp == AFM_EDGE_REDUCE_MEAN) {
      const float weight_sum = edge_warp_sum(w_reg0 + w_reg1);
      inv_denom = (weight_sum > 0.0f) ? (1.0f / fmaxf(weight_sum, 1.0f)) : 0.0f;
    }

    float dg_acc0 = 0.0f, dg_acc1 = 0.0f;
    for (uint32_t c_base = c_tile_start; c_base < c_tile_end; c_base += c_tile_step) {
      const uint32_t c_vec = c_base + static_cast<uint32_t>(lane);
      const bool has_c = (c_vec < c_tile_end);
      float d_scale[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (has_c) {
        float dout[4];
        edge_load4<IsBf16>(d_out, qi * C_vec4 + c_vec, dout);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          d_scale[k] = (ReduceOp == AFM_EDGE_REDUCE_MEAN) ? (dout[k] * inv_denom) : dout[k];
        }
      }

      int32_t win_m[4] = {-1, -1, -1, -1};
      if constexpr (ReduceOp == AFM_EDGE_REDUCE_MAX) {
        if (argmax_idx) {
          if (has_c) {
            const uint64_t am_base = (qi * C_vec4 + c_vec) * 4ULL;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int32_t am = argmax_idx[am_base + k];
              win_m[k] = (am >= 0 && static_cast<uint32_t>(am) < K) ? am : -1;
            }
          }
        } else {
          float best[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
          for (uint32_t m = 0; m < K; ++m) {
            const int src_l = static_cast<int>(m & 31u);
            const int32_t j = edge_shfl(0xffffffffu, (m < 32u) ? j_reg0 : j_reg1, src_l);
            if (j < 0) continue;
            float g_sh = 1.0f;
            if constexpr (HasGate && ScalarGate) {
              g_sh = edge_shfl(0xffffffffu, (m < 32u) ? g_sc0 : g_sc1, src_l);
            }
            if (!has_c) continue;
            const uint64_t src_v = (k_b_off + static_cast<uint64_t>(j)) * C_vec4 + c_vec;
            const uint64_t edge_v = edge_vec_row + static_cast<uint64_t>(m) * C_vec4 + c_vec;
            float base[4];
            edge_load4<IsBf16>(src_nodes, src_v, base);
            if constexpr (HasEdgeFeat) {
              float ef[4];
              edge_load4<IsBf16>(edge_feat, edge_v, ef);
#pragma unroll
              for (int k = 0; k < 4; ++k) base[k] += ef[k];
            }
            if constexpr (HasGate) {
              if constexpr (ScalarGate) {
#pragma unroll
                for (int k = 0; k < 4; ++k) base[k] *= g_sh;
              } else {
                float gv[4];
                edge_load4<IsBf16>(gate, edge_v, gv);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                  base[k] *= GateSigmoid ? edge_sigmoid_f32(gv[k]) : gv[k];
                }
              }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              if (win_m[k] < 0 || base[k] > best[k]) {
                best[k] = base[k];
                win_m[k] = static_cast<int32_t>(m);
              }
            }
          }
        }
      }

      const float zero4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint32_t m = 0; m < K; ++m) {
        const int src_l = static_cast<int>(m & 31u);
        const int32_t j = edge_shfl(0xffffffffu, (m < 32u) ? j_reg0 : j_reg1, src_l);
        const uint64_t edge_v = edge_vec_row + static_cast<uint64_t>(m) * C_vec4 + c_vec;

        if (j < 0) {
          if (has_c) {
            if constexpr (HasEdgeFeat) {
              if (d_edge_feat) edge_store4<IsBf16>(d_edge_feat, edge_v, zero4);
            }
            if constexpr (HasGate && !ScalarGate) {
              if (d_gate) edge_store4<IsBf16>(d_gate, edge_v, zero4);
            }
          }
          continue;
        }

        float g_sh = 1.0f;
        float dgm_sh = 0.0f;
        if constexpr (HasGate && ScalarGate) {
          g_sh = edge_shfl(0xffffffffu, (m < 32u) ? g_sc0 : g_sc1, src_l);
          dgm_sh = edge_shfl(0xffffffffu, (m < 32u) ? dg_sc0 : dg_sc1, src_l);
        }

        float dg_m = 0.0f;
        if (has_c) {
          const uint64_t src_v = (k_b_off + static_cast<uint64_t>(j)) * C_vec4 + c_vec;
          float g_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
          float dgm_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          if constexpr (HasGate) {
            if constexpr (ScalarGate) {
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                g_v[k] = g_sh;
                dgm_v[k] = dgm_sh;
              }
            } else {
              float rg[4];
              edge_load4<IsBf16>(gate, edge_v, rg);
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                if constexpr (GateSigmoid) {
                  const float sg = edge_sigmoid_f32(rg[k]);
                  g_v[k] = sg;
                  dgm_v[k] = sg * (1.0f - sg);
                } else {
                  g_v[k] = rg[k];
                  dgm_v[k] = 1.0f;
                }
              }
            }
          }

          float d_base[4];
          float base[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          const bool need_base_load = (HasGate && d_gate != nullptr);
          if (need_base_load) {
            edge_load4<IsBf16>(src_nodes, src_v, base);
            if constexpr (HasEdgeFeat) {
              float ef[4];
              edge_load4<IsBf16>(edge_feat, edge_v, ef);
#pragma unroll
              for (int k = 0; k < 4; ++k) base[k] += ef[k];
            }
          }
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const bool active_k = (ReduceOp != AFM_EDGE_REDUCE_MAX) || (win_m[k] == static_cast<int32_t>(m));
            d_base[k] = active_k ? (d_scale[k] * g_v[k]) : 0.0f;
            if (dsrc_f32 && active_k) {
              edge_atomic_add_f32(&dsrc_f32[src_v * 4ULL + k], d_base[k]);
            }
            if constexpr (HasGate) {
              if (d_gate && active_k) {
                dg_m += d_scale[k] * base[k] * dgm_v[k];
              }
            }
          }
          if constexpr (HasEdgeFeat) {
            if (d_edge_feat) edge_store4<IsBf16>(d_edge_feat, edge_v, d_base);
          }
          if constexpr (HasGate && !ScalarGate) {
            if (d_gate) {
              float dg_v[4];
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const bool active_k = (ReduceOp != AFM_EDGE_REDUCE_MAX) || (win_m[k] == static_cast<int32_t>(m));
                dg_v[k] = active_k ? (d_scale[k] * base[k] * dgm_v[k]) : 0.0f;
              }
              edge_store4<IsBf16>(d_gate, edge_v, dg_v);
            }
          }
        }
        if constexpr (HasGate && ScalarGate) {
          if (d_gate) {
            const float red = edge_warp_sum(dg_m);
            if (lane == static_cast<int>(m & 31u)) {
              if (m < 32u) dg_acc0 += red;
              else dg_acc1 += red;
            }
          }
        }
      }
    }
    if constexpr (HasGate && ScalarGate) {
      if (d_gate) {
        if (m0 < K) edge_store<IsBf16>(d_gate, nbr_row + m0, dg_acc0);
        if (m1 < K) edge_store<IsBf16>(d_gate, nbr_row + m1, dg_acc1);
      }
    }
  }
}

template <bool IsBf16, uint32_t ReduceOp, bool HasMask, bool HasEdgeFeat, bool HasGate, bool GateSigmoid, bool ScalarGate>
__global__ __launch_bounds__(kBlockThreads) void edge_reduce_fwd_kernel(
    uint32_t N_q,
    uint32_t N_k,
    uint32_t K,
    uint32_t C,
    uint64_t total_elems,
    const void* __restrict__ src_nodes,
    const int32_t* __restrict__ nbr_idx,
    const void* __restrict__ edge_feat,
    const void* __restrict__ gate,
    const float* __restrict__ nbr_mask,
    void* __restrict__ out,
    int32_t* __restrict__ argmax_idx) {
  const uint64_t KC = static_cast<uint64_t>(K) * C;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_elems;
       idx += stride) {
    const uint32_t c = static_cast<uint32_t>(idx % C);
    const uint64_t qi = idx / C;
    const uint64_t b = qi / N_q;
    const uint64_t k_b_off = b * N_k;
    const uint64_t nbr_row = qi * K;
    const uint64_t edge_row = qi * KC;

    float acc = (ReduceOp == AFM_EDGE_REDUCE_MAX) ? -INFINITY : 0.0f;
    float weight_sum = 0.0f;
    uint32_t valid_count = 0u;
    int32_t win_m = -1;

    for (uint32_t m = 0; m < K; ++m) {
      const int32_t j = nbr_idx[nbr_row + m];
      if (j < 0 || static_cast<uint32_t>(j) >= N_k) continue;
      float w = 1.0f;
      if constexpr (HasMask) {
        w = nbr_mask[nbr_row + m];
        if (!isfinite(w) || w <= 0.0f) continue;
      }
      const uint64_t src_idx = (k_b_off + static_cast<uint64_t>(j)) * C + c;
      const uint64_t edge_idx = edge_row + static_cast<uint64_t>(m) * C + c;
      float base = edge_load<IsBf16>(src_nodes, src_idx);
      if constexpr (HasEdgeFeat) {
        base += edge_load<IsBf16>(edge_feat, edge_idx);
      }
      float g = 1.0f;
      if constexpr (HasGate) {
        const uint64_t g_idx = ScalarGate ? (nbr_row + m) : edge_idx;
        g = edge_load<IsBf16>(gate, g_idx);
        if constexpr (GateSigmoid) g = edge_sigmoid_f32(g);
      }
      const float msg = base * g;
      if constexpr (ReduceOp == AFM_EDGE_REDUCE_MAX) {
        if (valid_count == 0u || msg > acc) {
          acc = msg;
          win_m = static_cast<int32_t>(m);
        }
      } else {
        acc += msg;
        weight_sum += w;
      }
      ++valid_count;
    }

    float res = 0.0f;
    if (valid_count > 0u) {
      if constexpr (ReduceOp == AFM_EDGE_REDUCE_SUM) {
        res = acc;
      } else if constexpr (ReduceOp == AFM_EDGE_REDUCE_MEAN) {
        const float denom = (weight_sum > 0.0f) ? fmaxf(weight_sum, 1.0f) : 0.0f;
        res = (denom > 0.0f) ? (acc / denom) : 0.0f;
      } else {
        res = acc;
      }
    }
    edge_store<IsBf16>(out, idx, res);
    if constexpr (ReduceOp == AFM_EDGE_REDUCE_MAX) {
      if (argmax_idx) argmax_idx[idx] = (valid_count > 0u) ? win_m : -1;
    }
  }
}

template <bool IsBf16, uint32_t ReduceOp, bool HasMask, bool HasEdgeFeat, bool HasGate, bool GateSigmoid, bool ScalarGate>
__global__ __launch_bounds__(kBlockThreads) void edge_reduce_bwd_kernel(
    uint32_t N_q,
    uint32_t N_k,
    uint32_t K,
    uint32_t C,
    uint64_t total_qi,
    const void* __restrict__ d_out,
    const void* __restrict__ src_nodes,
    const int32_t* __restrict__ nbr_idx,
    const void* __restrict__ edge_feat,
    const void* __restrict__ gate,
    const float* __restrict__ nbr_mask,
    const int32_t* __restrict__ argmax_idx,
    float* __restrict__ dsrc_f32,
    void* __restrict__ d_edge_feat,
    void* __restrict__ d_gate) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint64_t KC = static_cast<uint64_t>(K) * C;
  const uint64_t qi_stride = static_cast<uint64_t>(gridDim.x) * kWarpsPerBlock;
  const uint32_t m0 = static_cast<uint32_t>(lane);
  const uint32_t m1 = m0 + 32u;

  for (uint64_t qi = static_cast<uint64_t>(blockIdx.x) * kWarpsPerBlock + warp;
       qi < total_qi;
       qi += qi_stride) {
    const uint64_t b = qi / N_q;
    const uint64_t k_b_off = b * N_k;
    const uint64_t nbr_row = qi * K;
    const uint64_t edge_row = qi * KC;

    float inv_denom = 1.0f;
    if constexpr (ReduceOp == AFM_EDGE_REDUCE_MEAN) {
      float w_sum = 0.0f;
      if (m0 < K) {
        const int32_t rj = nbr_idx[nbr_row + m0];
        if (rj >= 0 && static_cast<uint32_t>(rj) < N_k) {
          const float w = HasMask ? nbr_mask[nbr_row + m0] : 1.0f;
          if (isfinite(w) && w > 0.0f) w_sum += w;
        }
      }
      if (m1 < K) {
        const int32_t rj = nbr_idx[nbr_row + m1];
        if (rj >= 0 && static_cast<uint32_t>(rj) < N_k) {
          const float w = HasMask ? nbr_mask[nbr_row + m1] : 1.0f;
          if (isfinite(w) && w > 0.0f) w_sum += w;
        }
      }
      const float ws = edge_warp_sum(w_sum);
      inv_denom = (ws > 0.0f) ? (1.0f / fmaxf(ws, 1.0f)) : 0.0f;
    }

    float dg_acc0 = 0.0f, dg_acc1 = 0.0f;
    for (uint32_t c_base = 0u; c_base < C; c_base += 32u) {
      const uint32_t c = c_base + static_cast<uint32_t>(lane);
      const bool has_c = (c < C);
      const uint64_t out_idx = qi * C + c;
      const float dout = has_c ? edge_load<IsBf16>(d_out, out_idx) : 0.0f;
      const float d_msg_scale = (ReduceOp == AFM_EDGE_REDUCE_MEAN) ? (dout * inv_denom) : dout;

      int32_t win_m = -1;
      if constexpr (ReduceOp == AFM_EDGE_REDUCE_MAX) {
        if (has_c) {
          if (argmax_idx) {
            const int32_t am = argmax_idx[out_idx];
            if (am >= 0 && static_cast<uint32_t>(am) < K) win_m = am;
          } else {
            float best = -INFINITY;
            for (uint32_t m = 0; m < K; ++m) {
              const int32_t j = nbr_idx[nbr_row + m];
              if (j < 0 || static_cast<uint32_t>(j) >= N_k) continue;
              if constexpr (HasMask) {
                const float w = nbr_mask[nbr_row + m];
                if (!isfinite(w) || w <= 0.0f) continue;
              }
              const uint64_t src_idx = (k_b_off + static_cast<uint64_t>(j)) * C + c;
              const uint64_t edge_idx = edge_row + static_cast<uint64_t>(m) * C + c;
              float base = edge_load<IsBf16>(src_nodes, src_idx);
              if constexpr (HasEdgeFeat) base += edge_load<IsBf16>(edge_feat, edge_idx);
              float g = 1.0f;
              if constexpr (HasGate) {
                const uint64_t g_idx = ScalarGate ? (nbr_row + m) : edge_idx;
                g = edge_load<IsBf16>(gate, g_idx);
                if constexpr (GateSigmoid) g = edge_sigmoid_f32(g);
              }
              const float msg = base * g;
              if (win_m < 0 || msg > best) {
                best = msg;
                win_m = static_cast<int32_t>(m);
              }
            }
          }
        }
      }

      for (uint32_t m = 0; m < K; ++m) {
        const uint64_t edge_idx = edge_row + static_cast<uint64_t>(m) * C + c;
        const int32_t j = nbr_idx[nbr_row + m];
        bool active = has_c && (j >= 0 && static_cast<uint32_t>(j) < N_k);
        if constexpr (HasMask) {
          if (active) {
            const float w = nbr_mask[nbr_row + m];
            if (!isfinite(w) || w <= 0.0f) active = false;
          }
        }
        if constexpr (ReduceOp == AFM_EDGE_REDUCE_MAX) {
          if (active && static_cast<int32_t>(m) != win_m) active = false;
        }
        float dg_lane = 0.0f;
        if (!active) {
          if (has_c) {
            if constexpr (HasEdgeFeat) {
              if (d_edge_feat) edge_store<IsBf16>(d_edge_feat, edge_idx, 0.0f);
            }
            if constexpr (HasGate && !ScalarGate) {
              if (d_gate) edge_store<IsBf16>(d_gate, edge_idx, 0.0f);
            }
          }
        } else {
          const uint64_t src_idx = (k_b_off + static_cast<uint64_t>(j)) * C + c;
          float g = 1.0f;
          float d_gate_mult = 0.0f;
          if constexpr (HasGate) {
            const uint64_t g_idx = ScalarGate ? (nbr_row + m) : edge_idx;
            const float raw_g = edge_load<IsBf16>(gate, g_idx);
            if constexpr (GateSigmoid) {
              g = edge_sigmoid_f32(raw_g);
              d_gate_mult = g * (1.0f - g);
            } else {
              g = raw_g;
              d_gate_mult = 1.0f;
            }
          }
          const float d_base = d_msg_scale * g;
          if (dsrc_f32) edge_atomic_add_f32(&dsrc_f32[src_idx], d_base);
          if constexpr (HasEdgeFeat) {
            if (d_edge_feat) edge_store<IsBf16>(d_edge_feat, edge_idx, d_base);
          }
          if constexpr (HasGate) {
            if (d_gate) {
              float base = edge_load<IsBf16>(src_nodes, src_idx);
              if constexpr (HasEdgeFeat) base += edge_load<IsBf16>(edge_feat, edge_idx);
              dg_lane = d_msg_scale * base * d_gate_mult;
              if constexpr (!ScalarGate) {
                edge_store<IsBf16>(d_gate, edge_idx, dg_lane);
              }
            }
          }
        }
        if constexpr (HasGate && ScalarGate) {
          if (d_gate) {
            const float red = edge_warp_sum(dg_lane);
            if (lane == static_cast<int>(m & 31u)) {
              if (m < 32u) dg_acc0 += red;
              else dg_acc1 += red;
            }
          }
        }
      }
    }
    if constexpr (HasGate && ScalarGate) {
      if (d_gate) {
        if (m0 < K) edge_store<IsBf16>(d_gate, nbr_row + m0, dg_acc0);
        if (m1 < K) edge_store<IsBf16>(d_gate, nbr_row + m1, dg_acc1);
      }
    }
  }
}

inline uint32_t capped_blocks_1d(uint64_t work_items, uint32_t items_per_block) noexcept {
  const uint64_t blocks = (work_items + items_per_block - 1ULL) / items_per_block;
  constexpr uint64_t kMaxGridX = 65535ULL;
  return static_cast<uint32_t>(blocks < kMaxGridX ? (blocks > 0ULL ? blocks : 1ULL) : kMaxGridX);
}

inline int32_t check_cuda_launch() noexcept {
  return (cudaGetLastError() == cudaSuccess) ? AFM_EDGE_OK : AFM_EDGE_ERR_CUDA;
}

template <bool IsBf16, bool HasBias, bool HasMask>
int32_t launch_attn_fwd(const AfmEdgeAttnFwdArgsV1& a, cudaStream_t s) noexcept {
  const uint64_t total_rows = static_cast<uint64_t>(a.B) * a.N_q * a.H;
  const float scale = (a.scale > 0.0f) ? a.scale : (1.0f / std::sqrt(static_cast<float>(a.D)));
  if (a.D <= 16u) {
    const uint32_t grid = capped_blocks_1d(total_rows, static_cast<uint32_t>(kBlockThreads / 16));
    EDGE_LAUNCH(
        (edge_attn_fwd_sw16_kernel<IsBf16, HasBias, HasMask>),
        grid, kBlockThreads, 0, s,
        a.N_q, a.N_k, a.K, a.H, a.D, total_rows, scale,
        a.q, a.k, a.v, a.nbr_idx, a.edge_bias, a.nbr_mask, a.out, a.lse);
  } else if (a.D <= 32u) {
    const uint32_t grid = capped_blocks_1d(total_rows, static_cast<uint32_t>(kWarpsPerBlock));
    EDGE_LAUNCH(
        (edge_attn_fwd_kernel<IsBf16, HasBias, HasMask, false>),
        grid, kBlockThreads, 0, s,
        a.N_q, a.N_k, a.K, a.H, a.D, total_rows, scale,
        a.q, a.k, a.v, a.nbr_idx, a.edge_bias, a.nbr_mask, a.out, a.lse);
  } else {
    const uint32_t grid = capped_blocks_1d(total_rows, static_cast<uint32_t>(kWarpsPerBlock));
    EDGE_LAUNCH(
        (edge_attn_fwd_kernel<IsBf16, HasBias, HasMask, true>),
        grid, kBlockThreads, 0, s,
        a.N_q, a.N_k, a.K, a.H, a.D, total_rows, scale,
        a.q, a.k, a.v, a.nbr_idx, a.edge_bias, a.nbr_mask, a.out, a.lse);
  }
  return check_cuda_launch();
}

template <bool IsBf16, bool HasBias, bool HasMask>
int32_t launch_attn_bwd(
    const AfmEdgeAttnBwdArgsV1& a,
    float* dk_f32,
    float* dv_f32,
    cudaStream_t s) noexcept {
  const uint64_t total_rows = static_cast<uint64_t>(a.B) * a.N_q * a.H;
  const float scale = (a.scale > 0.0f) ? a.scale : (1.0f / std::sqrt(static_cast<float>(a.D)));
  if (a.D <= 16u) {
    const uint32_t grid = capped_blocks_1d(total_rows, static_cast<uint32_t>(kAttnBwdThreads / 16));
    EDGE_LAUNCH(
        (edge_attn_bwd_sw16_kernel<IsBf16, HasBias, HasMask>),
        grid, kAttnBwdThreads, 0, s,
        a.N_q, a.N_k, a.K, a.H, a.D, total_rows, scale,
        a.d_out, a.q, a.k, a.v, a.nbr_idx, a.edge_bias, a.nbr_mask, a.lse,
        a.d_q, dk_f32, dv_f32, a.d_edge_bias);
  } else if (a.D <= 32u) {
    const uint32_t grid = capped_blocks_1d(total_rows, static_cast<uint32_t>(kAttnBwdWarps));
    EDGE_LAUNCH(
        (edge_attn_bwd_kernel<IsBf16, HasBias, HasMask, false>),
        grid, kAttnBwdThreads, 0, s,
        a.N_q, a.N_k, a.K, a.H, a.D, total_rows, scale,
        a.d_out, a.q, a.k, a.v, a.nbr_idx, a.edge_bias, a.nbr_mask, a.lse,
        a.d_q, dk_f32, dv_f32, a.d_edge_bias);
  } else {
    const uint32_t grid = capped_blocks_1d(total_rows, static_cast<uint32_t>(kAttnBwdWarps));
    EDGE_LAUNCH(
        (edge_attn_bwd_kernel<IsBf16, HasBias, HasMask, true>),
        grid, kAttnBwdThreads, 0, s,
        a.N_q, a.N_k, a.K, a.H, a.D, total_rows, scale,
        a.d_out, a.q, a.k, a.v, a.nbr_idx, a.edge_bias, a.nbr_mask, a.lse,
        a.d_q, dk_f32, dv_f32, a.d_edge_bias);
  }
  return check_cuda_launch();
}

template <bool IsBf16, uint32_t ReduceOp, bool HM, bool HE, bool HG, bool GS, bool SG>
int32_t launch_reduce_fwd_one(const AfmEdgeReduceFwdArgsV1& a, cudaStream_t s) noexcept {
  const uint64_t align_req = IsBf16 ? 8ULL : 16ULL;
  const bool use_vec4 =
      ((a.C & 3u) == 0u) &&
      edge_ptr_aligned_host_or_dev(a.src_nodes, align_req) &&
      edge_ptr_aligned_host_or_dev(a.out, align_req) &&
      (!HE || edge_ptr_aligned_host_or_dev(a.edge_feat, align_req)) &&
      (!HG || SG || edge_ptr_aligned_host_or_dev(a.gate, align_req));
  if (use_vec4) {
    const uint64_t total_qi = static_cast<uint64_t>(a.B) * a.N_q;
    const uint32_t c_vec4 = a.C >> 2;
    const uint32_t gx = capped_blocks_1d(total_qi, static_cast<uint32_t>(kReduceWarps));
    const uint32_t gy = (c_vec4 + 31u) >> 5;
    const dim3 grid(gx, gy > 0u ? gy : 1u, 1u);
    EDGE_LAUNCH(
        (edge_reduce_fwd_vec4_kernel<IsBf16, ReduceOp, HM, HE, HG, GS, SG>),
        grid, kReduceThreads, 0, s,
        a.N_q, a.N_k, a.K, c_vec4, total_qi,
        a.src_nodes, a.nbr_idx, a.edge_feat, a.gate, a.nbr_mask, a.out, a.argmax_idx);
  } else {
    const uint64_t total = static_cast<uint64_t>(a.B) * a.N_q * a.C;
    const uint32_t grid = capped_blocks_1d(total, static_cast<uint32_t>(kBlockThreads));
    EDGE_LAUNCH(
        (edge_reduce_fwd_kernel<IsBf16, ReduceOp, HM, HE, HG, GS, SG>),
        grid, kBlockThreads, 0, s,
        a.N_q, a.N_k, a.K, a.C, total,
        a.src_nodes, a.nbr_idx, a.edge_feat, a.gate, a.nbr_mask, a.out, a.argmax_idx);
  }
  return check_cuda_launch();
}

template <bool IsBf16, uint32_t ReduceOp, bool HM, bool HE, bool HG, bool GS, bool SG>
int32_t launch_reduce_bwd_one(
    const AfmEdgeReduceBwdArgsV1& a,
    float* dsrc_f32,
    cudaStream_t s) noexcept {
  const uint64_t align_req = IsBf16 ? 8ULL : 16ULL;
  const bool use_vec4 =
      ((a.C & 3u) == 0u) &&
      edge_ptr_aligned_host_or_dev(a.d_out, align_req) &&
      (!a.src_nodes || edge_ptr_aligned_host_or_dev(a.src_nodes, align_req)) &&
      (!dsrc_f32 || edge_ptr_aligned_host_or_dev(dsrc_f32, 16ULL)) &&
      (!HE || (!a.edge_feat || edge_ptr_aligned_host_or_dev(a.edge_feat, align_req))) &&
      (!HE || (!a.d_edge_feat || edge_ptr_aligned_host_or_dev(a.d_edge_feat, align_req))) &&
      (!HG || SG || (edge_ptr_aligned_host_or_dev(a.gate, align_req) &&
                     (!a.d_gate || edge_ptr_aligned_host_or_dev(a.d_gate, align_req))));
  const uint64_t total_qi = static_cast<uint64_t>(a.B) * a.N_q;
  if (use_vec4) {
    const uint32_t c_vec4 = a.C >> 2;
    const uint32_t gx = capped_blocks_1d(total_qi, static_cast<uint32_t>(kReduceWarps));
    const uint32_t gy = SG ? 1u : ((c_vec4 + 31u) >> 5);
    const dim3 grid(gx, gy > 0u ? gy : 1u, 1u);
    EDGE_LAUNCH(
        (edge_reduce_bwd_vec4_kernel<IsBf16, ReduceOp, HM, HE, HG, GS, SG>),
        grid, kReduceThreads, 0, s,
        a.N_q, a.N_k, a.K, c_vec4, total_qi,
        a.d_out, a.src_nodes, a.nbr_idx, a.edge_feat, a.gate, a.nbr_mask,
        a.argmax_idx, dsrc_f32, a.d_edge_feat, a.d_gate);
  } else {
    const uint32_t grid = capped_blocks_1d(total_qi, static_cast<uint32_t>(kWarpsPerBlock));
    EDGE_LAUNCH(
        (edge_reduce_bwd_kernel<IsBf16, ReduceOp, HM, HE, HG, GS, SG>),
        grid, kBlockThreads, 0, s,
        a.N_q, a.N_k, a.K, a.C, total_qi,
        a.d_out, a.src_nodes, a.nbr_idx, a.edge_feat, a.gate, a.nbr_mask,
        a.argmax_idx, dsrc_f32, a.d_edge_feat, a.d_gate);
  }
  return check_cuda_launch();
}

template <bool IsBf16, uint32_t ReduceOp>
int32_t dispatch_reduce_fwd_flags(const AfmEdgeReduceFwdArgsV1& a, cudaStream_t s) noexcept {
  const bool hm = (a.flags & AFM_EDGE_FLAG_HAS_MASK) != 0u;
  const bool he = (a.flags & AFM_EDGE_FLAG_HAS_EDGE_FEAT) != 0u;
  const bool hg = (a.flags & AFM_EDGE_FLAG_HAS_GATE) != 0u;
  const bool gs = (a.flags & AFM_EDGE_FLAG_GATE_SIGMOID) != 0u;
  const bool sg = (a.flags & kEdgeFlagGateScalar) != 0u;
  const int mode = (hm ? 1 : 0) | (he ? 2 : 0) | (hg ? 4 : 0) | (gs ? 8 : 0) | (sg ? 16 : 0);

  switch (mode) {
    case 0:  return launch_reduce_fwd_one<IsBf16, ReduceOp, false, false, false, false, false>(a, s);
    case 1:  return launch_reduce_fwd_one<IsBf16, ReduceOp, true,  false, false, false, false>(a, s);
    case 2:  return launch_reduce_fwd_one<IsBf16, ReduceOp, false, true,  false, false, false>(a, s);
    case 3:  return launch_reduce_fwd_one<IsBf16, ReduceOp, true,  true,  false, false, false>(a, s);
    case 4:  return launch_reduce_fwd_one<IsBf16, ReduceOp, false, false, true,  false, false>(a, s);
    case 5:  return launch_reduce_fwd_one<IsBf16, ReduceOp, true,  false, true,  false, false>(a, s);
    case 6:  return launch_reduce_fwd_one<IsBf16, ReduceOp, false, true,  true,  false, false>(a, s);
    case 7:  return launch_reduce_fwd_one<IsBf16, ReduceOp, true,  true,  true,  false, false>(a, s);
    case 12: return launch_reduce_fwd_one<IsBf16, ReduceOp, false, false, true,  true,  false>(a, s);
    case 13: return launch_reduce_fwd_one<IsBf16, ReduceOp, true,  false, true,  true,  false>(a, s);
    case 14: return launch_reduce_fwd_one<IsBf16, ReduceOp, false, true,  true,  true,  false>(a, s);
    case 15: return launch_reduce_fwd_one<IsBf16, ReduceOp, true,  true,  true,  true,  false>(a, s);
    case 20: return launch_reduce_fwd_one<IsBf16, ReduceOp, false, false, true,  false, true>(a, s);
    case 21: return launch_reduce_fwd_one<IsBf16, ReduceOp, true,  false, true,  false, true>(a, s);
    case 22: return launch_reduce_fwd_one<IsBf16, ReduceOp, false, true,  true,  false, true>(a, s);
    case 23: return launch_reduce_fwd_one<IsBf16, ReduceOp, true,  true,  true,  false, true>(a, s);
    case 28: return launch_reduce_fwd_one<IsBf16, ReduceOp, false, false, true,  true,  true>(a, s);
    case 29: return launch_reduce_fwd_one<IsBf16, ReduceOp, true,  false, true,  true,  true>(a, s);
    case 30: return launch_reduce_fwd_one<IsBf16, ReduceOp, false, true,  true,  true,  true>(a, s);
    case 31: return launch_reduce_fwd_one<IsBf16, ReduceOp, true,  true,  true,  true,  true>(a, s);
    default: return AFM_EDGE_ERR_INVALID_ARG;
  }
}

template <bool IsBf16, uint32_t ReduceOp>
int32_t dispatch_reduce_bwd_flags(
    const AfmEdgeReduceBwdArgsV1& a,
    float* dsrc_f32,
    cudaStream_t s) noexcept {
  const bool hm = (a.flags & AFM_EDGE_FLAG_HAS_MASK) != 0u;
  const bool he = (a.flags & AFM_EDGE_FLAG_HAS_EDGE_FEAT) != 0u;
  const bool hg = (a.flags & AFM_EDGE_FLAG_HAS_GATE) != 0u;
  const bool gs = (a.flags & AFM_EDGE_FLAG_GATE_SIGMOID) != 0u;
  const bool sg = (a.flags & kEdgeFlagGateScalar) != 0u;
  const int mode = (hm ? 1 : 0) | (he ? 2 : 0) | (hg ? 4 : 0) | (gs ? 8 : 0) | (sg ? 16 : 0);

  switch (mode) {
    case 0:  return launch_reduce_bwd_one<IsBf16, ReduceOp, false, false, false, false, false>(a, dsrc_f32, s);
    case 1:  return launch_reduce_bwd_one<IsBf16, ReduceOp, true,  false, false, false, false>(a, dsrc_f32, s);
    case 2:  return launch_reduce_bwd_one<IsBf16, ReduceOp, false, true,  false, false, false>(a, dsrc_f32, s);
    case 3:  return launch_reduce_bwd_one<IsBf16, ReduceOp, true,  true,  false, false, false>(a, dsrc_f32, s);
    case 4:  return launch_reduce_bwd_one<IsBf16, ReduceOp, false, false, true,  false, false>(a, dsrc_f32, s);
    case 5:  return launch_reduce_bwd_one<IsBf16, ReduceOp, true,  false, true,  false, false>(a, dsrc_f32, s);
    case 6:  return launch_reduce_bwd_one<IsBf16, ReduceOp, false, true,  true,  false, false>(a, dsrc_f32, s);
    case 7:  return launch_reduce_bwd_one<IsBf16, ReduceOp, true,  true,  true,  false, false>(a, dsrc_f32, s);
    case 12: return launch_reduce_bwd_one<IsBf16, ReduceOp, false, false, true,  true,  false>(a, dsrc_f32, s);
    case 13: return launch_reduce_bwd_one<IsBf16, ReduceOp, true,  false, true,  true,  false>(a, dsrc_f32, s);
    case 14: return launch_reduce_bwd_one<IsBf16, ReduceOp, false, true,  true,  true,  false>(a, dsrc_f32, s);
    case 15: return launch_reduce_bwd_one<IsBf16, ReduceOp, true,  true,  true,  true,  false>(a, dsrc_f32, s);
    case 20: return launch_reduce_bwd_one<IsBf16, ReduceOp, false, false, true,  false, true>(a, dsrc_f32, s);
    case 21: return launch_reduce_bwd_one<IsBf16, ReduceOp, true,  false, true,  false, true>(a, dsrc_f32, s);
    case 22: return launch_reduce_bwd_one<IsBf16, ReduceOp, false, true,  true,  false, true>(a, dsrc_f32, s);
    case 23: return launch_reduce_bwd_one<IsBf16, ReduceOp, true,  true,  true,  false, true>(a, dsrc_f32, s);
    case 28: return launch_reduce_bwd_one<IsBf16, ReduceOp, false, false, true,  true,  true>(a, dsrc_f32, s);
    case 29: return launch_reduce_bwd_one<IsBf16, ReduceOp, true,  false, true,  true,  true>(a, dsrc_f32, s);
    case 30: return launch_reduce_bwd_one<IsBf16, ReduceOp, false, true,  true,  true,  true>(a, dsrc_f32, s);
    case 31: return launch_reduce_bwd_one<IsBf16, ReduceOp, true,  true,  true,  true,  true>(a, dsrc_f32, s);
    default: return AFM_EDGE_ERR_INVALID_ARG;
  }
}

}  // namespace

int32_t edge_knn_build_cuda(const AfmEdgeKnnArgsV1* args, void* stream) noexcept {
  const AfmEdgeKnnArgsV1& a = *args;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool exclude_self =
      ((a.flags & AFM_EDGE_KNN_EXCLUDE_SELF) != 0u) && (a.N_q == a.N_k);
  const bool compute_rbf =
      ((a.flags & AFM_EDGE_KNN_COMPUTE_RBF) != 0u) && (a.num_rbf > 0u);
  const bool compute_unit = (a.flags & AFM_EDGE_KNN_COMPUTE_UNIT) != 0u;
  const float sigma =
      (a.rbf_sigma > 0.0f)
          ? a.rbf_sigma
          : (compute_rbf ? ((a.rbf_max - a.rbf_min) / static_cast<float>(a.num_rbf)) : 1.0f);
  const float inv_sigma = 1.0f / sigma;
  const float rbf_step =
      (a.num_rbf > 1u) ? ((a.rbf_max - a.rbf_min) / static_cast<float>(a.num_rbf - 1u)) : 0.0f;

  const uint32_t q_blocks = (a.N_q + static_cast<uint32_t>(kWarpsPerBlock) - 1u) /
                            static_cast<uint32_t>(kWarpsPerBlock);
  const uint32_t gy = (a.B < 65535u) ? a.B : 65535u;
  const dim3 grid(q_blocks, gy, 1u);
  EDGE_LAUNCH(
      edge_knn_build_kernel,
      grid, kBlockThreads, 0, s,
      a.B, a.N_q, a.N_k, a.K, a.num_rbf,
      exclude_self, compute_rbf, compute_unit,
      a.rbf_min, rbf_step, inv_sigma, a.eps,
      a.coords_q, a.coords_k, a.mask_q, a.mask_k,
      a.nbr_idx, a.nbr_dist, a.nbr_mask, a.rbf_out, a.unit_vec_out);
  return check_cuda_launch();
}

int32_t edge_attn_fwd_cuda(const AfmEdgeAttnFwdArgsV1* args, void* stream) noexcept {
  const AfmEdgeAttnFwdArgsV1& a = *args;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int mode = ((a.flags & AFM_EDGE_FLAG_BF16_IO) ? 1 : 0) |
                   ((a.flags & AFM_EDGE_FLAG_HAS_EDGE_BIAS) ? 2 : 0) |
                   ((a.flags & AFM_EDGE_FLAG_HAS_MASK) ? 4 : 0);
  switch (mode) {
    case 0: return launch_attn_fwd<false, false, false>(a, s);
    case 1: return launch_attn_fwd<true,  false, false>(a, s);
    case 2: return launch_attn_fwd<false, true,  false>(a, s);
    case 3: return launch_attn_fwd<true,  true,  false>(a, s);
    case 4: return launch_attn_fwd<false, false, true>(a, s);
    case 5: return launch_attn_fwd<true,  false, true>(a, s);
    case 6: return launch_attn_fwd<false, true,  true>(a, s);
    case 7: return launch_attn_fwd<true,  true,  true>(a, s);
    default: return AFM_EDGE_ERR_INVALID_ARG;
  }
}

int32_t edge_attn_bwd_cuda(
    const AfmEdgeAttnBwdArgsV1* args,
    uint64_t dk_f32_off,
    uint64_t dv_f32_off,
    void* stream) noexcept {
  const AfmEdgeAttnBwdArgsV1& a = *args;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool is_bf16 = (a.flags & AFM_EDGE_FLAG_BF16_IO) != 0u;
  const uint64_t bnkhd = static_cast<uint64_t>(a.B) * a.N_k * a.H * a.D;
  const uint32_t vec_grid = capped_blocks_1d(bnkhd, 256u);

  float* dk_f32 = nullptr;
  float* dv_f32 = nullptr;
  if (a.d_k) {
    dk_f32 = is_bf16 ? reinterpret_cast<float*>(static_cast<uint8_t*>(a.scratch) + dk_f32_off)
                     : static_cast<float*>(a.d_k);
    EDGE_LAUNCH(edge_zero_f32_kernel, vec_grid, 256, 0, s, dk_f32, bnkhd);
    const int32_t zrc = check_cuda_launch();
    if (zrc != AFM_EDGE_OK) return zrc;
  }
  if (a.d_v) {
    dv_f32 = is_bf16 ? reinterpret_cast<float*>(static_cast<uint8_t*>(a.scratch) + dv_f32_off)
                     : static_cast<float*>(a.d_v);
    EDGE_LAUNCH(edge_zero_f32_kernel, vec_grid, 256, 0, s, dv_f32, bnkhd);
    const int32_t zrc = check_cuda_launch();
    if (zrc != AFM_EDGE_OK) return zrc;
  }

  const int mode = (is_bf16 ? 1 : 0) |
                   ((a.flags & AFM_EDGE_FLAG_HAS_EDGE_BIAS) ? 2 : 0) |
                   ((a.flags & AFM_EDGE_FLAG_HAS_MASK) ? 4 : 0);
  int32_t rc = AFM_EDGE_OK;
  switch (mode) {
    case 0: rc = launch_attn_bwd<false, false, false>(a, dk_f32, dv_f32, s); break;
    case 1: rc = launch_attn_bwd<true,  false, false>(a, dk_f32, dv_f32, s); break;
    case 2: rc = launch_attn_bwd<false, true,  false>(a, dk_f32, dv_f32, s); break;
    case 3: rc = launch_attn_bwd<true,  true,  false>(a, dk_f32, dv_f32, s); break;
    case 4: rc = launch_attn_bwd<false, false, true>(a, dk_f32, dv_f32, s); break;
    case 5: rc = launch_attn_bwd<true,  false, true>(a, dk_f32, dv_f32, s); break;
    case 6: rc = launch_attn_bwd<false, true,  true>(a, dk_f32, dv_f32, s); break;
    case 7: rc = launch_attn_bwd<true,  true,  true>(a, dk_f32, dv_f32, s); break;
    default: return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (rc != AFM_EDGE_OK) return rc;

  if (is_bf16 && a.d_k) {
    EDGE_LAUNCH(
        edge_f32_to_bf16_kernel, vec_grid, 256, 0, s,
        dk_f32, static_cast<__nv_bfloat16*>(a.d_k), bnkhd);
    rc = check_cuda_launch();
    if (rc != AFM_EDGE_OK) return rc;
  }
  if (is_bf16 && a.d_v) {
    EDGE_LAUNCH(
        edge_f32_to_bf16_kernel, vec_grid, 256, 0, s,
        dv_f32, static_cast<__nv_bfloat16*>(a.d_v), bnkhd);
    rc = check_cuda_launch();
    if (rc != AFM_EDGE_OK) return rc;
  }
  return AFM_EDGE_OK;
}

int32_t edge_reduce_fwd_cuda(const AfmEdgeReduceFwdArgsV1* args, void* stream) noexcept {
  const AfmEdgeReduceFwdArgsV1& a = *args;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool is_bf16 = (a.flags & AFM_EDGE_FLAG_BF16_IO) != 0u;
  if (is_bf16) {
    switch (a.reduce_op) {
      case AFM_EDGE_REDUCE_SUM:  return dispatch_reduce_fwd_flags<true, AFM_EDGE_REDUCE_SUM>(a, s);
      case AFM_EDGE_REDUCE_MEAN: return dispatch_reduce_fwd_flags<true, AFM_EDGE_REDUCE_MEAN>(a, s);
      case AFM_EDGE_REDUCE_MAX:  return dispatch_reduce_fwd_flags<true, AFM_EDGE_REDUCE_MAX>(a, s);
      default: return AFM_EDGE_ERR_INVALID_ARG;
    }
  } else {
    switch (a.reduce_op) {
      case AFM_EDGE_REDUCE_SUM:  return dispatch_reduce_fwd_flags<false, AFM_EDGE_REDUCE_SUM>(a, s);
      case AFM_EDGE_REDUCE_MEAN: return dispatch_reduce_fwd_flags<false, AFM_EDGE_REDUCE_MEAN>(a, s);
      case AFM_EDGE_REDUCE_MAX:  return dispatch_reduce_fwd_flags<false, AFM_EDGE_REDUCE_MAX>(a, s);
      default: return AFM_EDGE_ERR_INVALID_ARG;
    }
  }
}

int32_t edge_reduce_bwd_cuda(
    const AfmEdgeReduceBwdArgsV1* args,
    uint64_t dsrc_f32_off,
    void* stream) noexcept {
  const AfmEdgeReduceBwdArgsV1& a = *args;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool is_bf16 = (a.flags & AFM_EDGE_FLAG_BF16_IO) != 0u;
  const uint64_t bnkc = static_cast<uint64_t>(a.B) * a.N_k * a.C;
  const uint32_t vec_grid = capped_blocks_1d(bnkc, 256u);

  float* dsrc_f32 = nullptr;
  if (a.d_src_nodes) {
    dsrc_f32 = is_bf16 ? reinterpret_cast<float*>(static_cast<uint8_t*>(a.scratch) + dsrc_f32_off)
                       : static_cast<float*>(a.d_src_nodes);
    EDGE_LAUNCH(edge_zero_f32_kernel, vec_grid, 256, 0, s, dsrc_f32, bnkc);
    const int32_t zrc = check_cuda_launch();
    if (zrc != AFM_EDGE_OK) return zrc;
  }

  int32_t rc = AFM_EDGE_OK;
  if (is_bf16) {
    switch (a.reduce_op) {
      case AFM_EDGE_REDUCE_SUM:  rc = dispatch_reduce_bwd_flags<true, AFM_EDGE_REDUCE_SUM>(a, dsrc_f32, s); break;
      case AFM_EDGE_REDUCE_MEAN: rc = dispatch_reduce_bwd_flags<true, AFM_EDGE_REDUCE_MEAN>(a, dsrc_f32, s); break;
      case AFM_EDGE_REDUCE_MAX:  rc = dispatch_reduce_bwd_flags<true, AFM_EDGE_REDUCE_MAX>(a, dsrc_f32, s); break;
      default: return AFM_EDGE_ERR_INVALID_ARG;
    }
  } else {
    switch (a.reduce_op) {
      case AFM_EDGE_REDUCE_SUM:  rc = dispatch_reduce_bwd_flags<false, AFM_EDGE_REDUCE_SUM>(a, dsrc_f32, s); break;
      case AFM_EDGE_REDUCE_MEAN: rc = dispatch_reduce_bwd_flags<false, AFM_EDGE_REDUCE_MEAN>(a, dsrc_f32, s); break;
      case AFM_EDGE_REDUCE_MAX:  rc = dispatch_reduce_bwd_flags<false, AFM_EDGE_REDUCE_MAX>(a, dsrc_f32, s); break;
      default: return AFM_EDGE_ERR_INVALID_ARG;
    }
  }
  if (rc != AFM_EDGE_OK) return rc;

  if (is_bf16 && a.d_src_nodes) {
    EDGE_LAUNCH(
        edge_f32_to_bf16_kernel, vec_grid, 256, 0, s,
        dsrc_f32, static_cast<__nv_bfloat16*>(a.d_src_nodes), bnkc);
    rc = check_cuda_launch();
    if (rc != AFM_EDGE_OK) return rc;
  }
  return AFM_EDGE_OK;
}

}  // namespace ariax_formers::sparse_edge
