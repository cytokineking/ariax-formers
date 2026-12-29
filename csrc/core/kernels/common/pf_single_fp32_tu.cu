// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Translation unit for native fused IEEE FP32 single-sequence track
// (AFM_PF_OP_SINGLE_SEQ_FP32 / AFM_PF_OP_SINGLE_TRANS_FP32) and the tiled
// BF16 transpose+mask helper used by the Hopper sm_90a wide_trimul_proj route.
//
// Guarantees:
//   - Pure IEEE FP32 GEMMs via cublasGemmEx + CUBLAS_COMPUTE_32F_PEDANTIC (no TF32).
//   - Exact 2-pass FP32 LN/RMSNorm with IEEE sqrtf and exact expf softmax/sigmoid/SiLU.
//   - Zero wgmma/tcgen05 intrinsics; builds across sm_80/86/89/90a/120a.
//   - Zero cudaMalloc/cudaFree/sync/getenv; 100% CUDA Graph capture safe.

#include "pf_single_fp32.cuh"

#if (defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)) || defined(__CUDACC__)

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ariax_formers::pf {
namespace {

using bf = __nv_bfloat16;

constexpr uint32_t kFp32TransChunkTokens = 32768u;
constexpr uint32_t kFp32AttnTileK = 32u;

// Row-major IEEE FP32 GEMM: C[M, N] = A[M, K] @ B[N, K]^T (no TF32, no handle mutation).
inline int32_t pf_rm_gemm_nt_f32(
    cublasHandle_t h, int M, int N, int K,
    const float* A, int lda, const float* B, int ldb, float* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f) noexcept {
  if (!h) return AFM_PF_ERR_CAPTURE_UNSAFE;
  const cublasStatus_t st = cublasGemmEx(
      h, CUBLAS_OP_T, CUBLAS_OP_N,
      N, M, K,
      &alpha,
      B, CUDA_R_32F, ldb,
      A, CUDA_R_32F, lda,
      &beta,
      C, CUDA_R_32F, ldc,
      CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
  return (st == CUBLAS_STATUS_SUCCESS) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

inline unsigned grid_256_f32(uint64_t elems) noexcept {
  const uint64_t b = (elems + 255ULL) / 256ULL;
  return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
}

__device__ __forceinline__ float load_as_f32(const float* p, uint64_t idx) {
  return p[idx];
}

__device__ __forceinline__ float load_as_f32(const bf* p, uint64_t idx) {
  return __bfloat162float(p[idx]);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

__device__ __forceinline__ float sigmoid_exact_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_exact_f32(float x) {
  return x / (1.0f + expf(-x));
}

// ---------------------------------------------------------------------------
// 1. Exact 2-pass IEEE FP32 Row Norm (LN / RMSNorm / Identity), 1 warp per row
// ---------------------------------------------------------------------------
template <typename InT>
__global__ void __launch_bounds__(128) norm_rows_to_f32_kernel(
    const InT* __restrict__ x_in,
    float* __restrict__ x_out,
    uint64_t num_rows,
    uint32_t C,
    uint8_t norm_kind,
    uint8_t has_scale,
    uint8_t has_offset,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float eps) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 4ULL;
  const float inv_c = 1.0f / static_cast<float>(C);

  for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
       row < num_rows;
       row += stride) {
    const uint64_t base = row * static_cast<uint64_t>(C);
    if (norm_kind == AFM_PF_NORM_IDENTITY) {
      for (uint32_t c = lane; c < C; c += 32u) {
        x_out[base + c] = load_as_f32(x_in, base + c);
      }
      continue;
    }

    float mean = 0.0f;
    float var = 0.0f;
    if (norm_kind == AFM_PF_NORM_LN) {
      float sum = 0.0f;
      for (uint32_t c = lane; c < C; c += 32u) {
        sum += load_as_f32(x_in, base + c);
      }
      mean = warp_sum_f32(sum) * inv_c;
      float sum_sq = 0.0f;
      for (uint32_t c = lane; c < C; c += 32u) {
        const float d = load_as_f32(x_in, base + c) - mean;
        sum_sq = fmaf(d, d, sum_sq);
      }
      var = warp_sum_f32(sum_sq) * inv_c;
    } else {
      float sum_sq = 0.0f;
      for (uint32_t c = lane; c < C; c += 32u) {
        const float v = load_as_f32(x_in, base + c);
        sum_sq = fmaf(v, v, sum_sq);
      }
      var = warp_sum_f32(sum_sq) * inv_c;
    }
    const float rstd = 1.0f / sqrtf(var + eps);
    for (uint32_t c = lane; c < C; c += 32u) {
      const float v = (load_as_f32(x_in, base + c) - mean) * rstd;
      const float g = (has_scale && gamma) ? gamma[c] : 1.0f;
      const float b = (has_offset && beta && norm_kind == AFM_PF_NORM_LN) ? beta[c] : 0.0f;
      x_out[base + c] = fmaf(v, g, b);
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Fused BF16 z -> exact FP32 LN/RMSNorm -> FP32 z_proj -> [H_s, L, L] FP32
//    (Static SMEM: 8,320 B <= 48 KiB; 1 warp/row, max 16 regs xv for C_z <= 512)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) fused_pair_bias_f32_kernel(
    const bf* __restrict__ z_in,
    const float* __restrict__ z_proj_w,  // [H_s, C_z] FP32
    const float* __restrict__ ln_z_s,
    const float* __restrict__ ln_z_b,
    float* __restrict__ bias_out,        // [H_s, L, L] FP32
    uint64_t L2,
    uint32_t C_z,
    uint32_t H_s,
    uint8_t norm_kind,
    uint8_t has_scale,
    uint8_t has_offset,
    float eps) {
  constexpr uint32_t kTileIJ = 32u;
  constexpr uint32_t kRowsPerPass = 4u;
  __shared__ float sG[512];
  __shared__ float sB[512];
  __shared__ float sOut[32][33];

  const uint32_t tid = threadIdx.x;
  for (uint32_t c = tid; c < C_z; c += 128u) {
    sG[c] = (has_scale && ln_z_s) ? ln_z_s[c] : 1.0f;
    sB[c] = (has_offset && ln_z_b && norm_kind == AFM_PF_NORM_LN) ? ln_z_b[c] : 0.0f;
  }
  __syncthreads();

  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const float inv_c = 1.0f / static_cast<float>(C_z);
  const uint64_t n_tiles = (L2 + kTileIJ - 1ULL) / kTileIJ;

  for (uint64_t t_idx = blockIdx.x; t_idx < n_tiles; t_idx += gridDim.x) {
    const uint64_t ij0 = t_idx * kTileIJ;
    for (uint32_t pass = 0u; pass < kTileIJ; pass += kRowsPerPass) {
      const uint32_t r_loc = pass + wid;
      const uint64_t ij = ij0 + r_loc;
      const bool valid = (ij < L2);

      float xv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) xv[i] = 0.0f;

      float sum = 0.0f;
      float sum_sq = 0.0f;
      if (valid) {
        const bf* row_ptr = z_in + ij * static_cast<uint64_t>(C_z);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const uint32_t c = lane + static_cast<uint32_t>(i) * 32u;
          if (c < C_z) {
            const float v = __bfloat162float(row_ptr[c]);
            xv[i] = v;
            sum += v;
            sum_sq = fmaf(v, v, sum_sq);
          }
        }
      }

      if (norm_kind != AFM_PF_NORM_IDENTITY) {
        sum = warp_sum_f32(sum);
        float mean = (norm_kind == AFM_PF_NORM_LN) ? (sum * inv_c) : 0.0f;
        float var = 0.0f;
        if (norm_kind == AFM_PF_NORM_LN) {
          float v_acc = 0.0f;
          if (valid) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const uint32_t c = lane + static_cast<uint32_t>(i) * 32u;
              if (c < C_z) {
                const float d = xv[i] - mean;
                v_acc = fmaf(d, d, v_acc);
              }
            }
          }
          var = warp_sum_f32(v_acc) * inv_c;
        } else {
          var = warp_sum_f32(sum_sq) * inv_c;
        }
        const float rstd = 1.0f / sqrtf(var + eps);
        if (valid) {
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const uint32_t c = lane + static_cast<uint32_t>(i) * 32u;
            if (c < C_z) {
              xv[i] = fmaf((xv[i] - mean) * rstd, sG[c], sB[c]);
            }
          }
        }
      }

      for (uint32_t h = 0u; h < H_s; ++h) {
        float acc = 0.0f;
        if (valid) {
          const float* w_row = z_proj_w + static_cast<uint64_t>(h) * C_z;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const uint32_t c = lane + static_cast<uint32_t>(i) * 32u;
            if (c < C_z) {
              acc = fmaf(xv[i], __ldg(&w_row[c]), acc);
            }
          }
        }
        acc = warp_sum_f32(acc);
        if (valid && lane == 0u) {
          sOut[h][r_loc] = acc;
        }
      }
    }
    __syncthreads();

    const uint32_t valid_r = (ij0 + kTileIJ <= L2) ? kTileIJ : static_cast<uint32_t>(L2 - ij0);
    const uint32_t out_elems = H_s * kTileIJ;
    for (uint32_t idx = tid; idx < out_elems; idx += 128u) {
      const uint32_t h = idx >> 5;
      const uint32_t r = idx & 31u;
      if (r < valid_r) {
        bias_out[static_cast<uint64_t>(h) * L2 + ij0 + r] = sOut[h][r];
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) transpose_llh_to_hll_f32_kernel(
    const float* __restrict__ src_llh,
    float* __restrict__ dst_hll,
    uint32_t i0,
    uint32_t nr,
    uint32_t L,
    uint32_t H_s) {
  const uint64_t n_pairs = static_cast<uint64_t>(nr) * L;
  const uint64_t tot = n_pairs * H_s;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < tot;
       idx += stride) {
    const uint32_t h = static_cast<uint32_t>(idx % H_s);
    const uint64_t p = idx / H_s;
    dst_hll[static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i0) * L + p] = src_llh[idx];
  }
}

template <typename ExtraT>
__global__ void __launch_bounds__(256) fold_extra_bias_f32_kernel(
    float* __restrict__ bias_hll,
    const ExtraT* __restrict__ extra_ll,
    uint64_t L2,
    uint32_t H_s) {
  const uint64_t tot = static_cast<uint64_t>(H_s) * L2;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < tot;
       idx += stride) {
    const uint64_t ij = idx % L2;
    bias_hll[idx] += load_as_f32(extra_ll, ij);
  }
}

__global__ void __launch_bounds__(256) add_qg_bias_f32_kernel(
    float* __restrict__ qkvg,
    const float* __restrict__ q_b,
    const float* __restrict__ g_b,
    uint64_t BL,
    uint32_t HD) {
  const uint64_t tot = BL * HD;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < tot;
       idx += stride) {
    const uint64_t row = idx / HD;
    const uint32_t col = static_cast<uint32_t>(idx - row * HD);
    float* rptr = qkvg + row * 4ULL * HD;
    if (q_b) rptr[col] += q_b[col];
    if (g_b) rptr[3ULL * HD + col] += g_b[col];
  }
}

// ---------------------------------------------------------------------------
// 3. Exact IEEE FP32 AttentionPairBias (shared-K/V SMEM tile, 0 B spills)
//    Sequence-key-only mask contract matching single_apb_tu.cu.
//    minBlocks=6 caps regs at 80 (sm_80/90a/120a) and prevents sm_90a ptxas
//    from spilling 8 B to chase 32-reg / 16-CTA occupancy.
// ---------------------------------------------------------------------------
template <uint32_t D_MAX>
__global__ void __launch_bounds__(128, 6) single_apb_attn_f32_kernel(
    const float* __restrict__ qkvg,       // [B, L, 4*H*D] FP32
    const float* __restrict__ pair_bias,  // [H, L, L] FP32 (nullable)
    const uint8_t* __restrict__ seq_mask, // [L] U8 (nullable)
    float* __restrict__ out,              // [B, L, H*D] FP32
    uint32_t B,
    uint32_t L,
    uint32_t H,
    uint32_t D,
    float scale) {
  static_assert(D_MAX == 32u || D_MAX == 64u, "D_MAX must be 32 or 64");
  __shared__ float sK[kFp32AttnTileK][D_MAX];
  __shared__ float sV[kFp32AttnTileK][D_MAX];
  __shared__ uint8_t sMask[kFp32AttnTileK];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t i = blockIdx.x * 4u + wid;
  const uint32_t b = blockIdx.y;
  const uint32_t h = blockIdx.z;
  const bool valid_q = (i < L);
  const uint32_t HD = H * D;
  const uint64_t qkvg_stride = 4ULL * HD;
  const uint64_t b_base = static_cast<uint64_t>(b) * L;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;

  const float* bias_row =
      pair_bias ? (pair_bias + static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * L)
                : nullptr;
  float q0 = 0.0f, q1 = 0.0f;
  if (valid_q) {
    const float* q_ptr = qkvg + (b_base + i) * qkvg_stride + h * D;
    if (lane < D) q0 = q_ptr[lane] * scale;
    if constexpr (D_MAX > 32u) {
      if (lane + 32u < D) q1 = q_ptr[lane + 32u] * scale;
    }
  }

  float m = -INFINITY;
  float l = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f;

  // All 4 warps cooperate on sK/sV/sMask tiles before checking valid_q (syncthreads-safe).
  for (uint32_t j0 = 0u; j0 < L; j0 += kFp32AttnTileK) {
    const uint32_t tile_n = (j0 + kFp32AttnTileK <= L) ? kFp32AttnTileK : (L - j0);
    if (tid < tile_n) {
      sMask[tid] = seq_mask ? ((seq_mask[j0 + tid] != 0u) ? 1u : 0u) : 1u;
    }
    const uint32_t kv_elems = tile_n * D;
    for (uint32_t idx = tid; idx < kv_elems; idx += 128u) {
      const uint32_t jr = idx / D;
      const uint32_t d = idx - jr * D;
      const uint64_t k_row = (b_base + j0 + jr) * qkvg_stride + h * D;
      sK[jr][d] = qkvg[k_row + HD + d];
      sV[jr][d] = qkvg[k_row + 2ULL * HD + d];
    }
    __syncthreads();

    if (valid_q) {
      for (uint32_t jr = 0u; jr < tile_n; ++jr) {
        if (sMask[jr] == 0u) continue;
        float dot = 0.0f;
        if (lane < D) dot = fmaf(q0, sK[jr][lane], dot);
        if constexpr (D_MAX > 32u) {
          if (lane + 32u < D) dot = fmaf(q1, sK[jr][lane + 32u], dot);
        }
        dot = warp_sum_f32(dot);
        const float bias_val = bias_row ? bias_row[j0 + jr] : 0.0f;
        const float score = dot + bias_val;
        const float m_new = fmaxf(m, score);
        const float alpha = (isfinite(m) && isfinite(m_new)) ? expf(m - m_new) : 0.0f;
        const float p = isfinite(m_new) ? expf(score - m_new) : 0.0f;
        l = fmaf(l, alpha, p);
        acc0 *= alpha;
        if (lane < D) acc0 = fmaf(p, sV[jr][lane], acc0);
        if constexpr (D_MAX > 32u) {
          acc1 *= alpha;
          if (lane + 32u < D) acc1 = fmaf(p, sV[jr][lane + 32u], acc1);
        }
        m = m_new;
      }
    }
    __syncthreads();
  }

  if (valid_q) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const float* g_ptr = qkvg + (b_base + i) * qkvg_stride + 3ULL * HD + h * D;
    float* o_ptr = out + (b_base + i) * HD + h * D;
    if (lane < D) {
      o_ptr[lane] = (acc0 * inv_l) * sigmoid_exact_f32(g_ptr[lane]);
    }
    if constexpr (D_MAX > 32u) {
      if (lane + 32u < D) {
        o_ptr[lane + 32u] = (acc1 * inv_l) * sigmoid_exact_f32(g_ptr[lane + 32u]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4. FP32 Activations & Residual Kernels (alias-safe for out == res_in)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) swiglu_inplace_f32_kernel(
    float* __restrict__ ab,  // [T, 2*H] FP32 (writes silu(a)*b into [T, 0..H-1])
    uint64_t T,
    uint32_t H) {
  const uint64_t tot = T * H;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < tot;
       idx += stride) {
    const uint64_t r = idx / H;
    const uint32_t c = static_cast<uint32_t>(idx - r * H);
    float* row = ab + r * 2ULL * H;
    row[c] = silu_exact_f32(row[c]) * row[H + c];
  }
}

__global__ void __launch_bounds__(256) relu_bias_inplace_f32_kernel(
    float* __restrict__ h,
    const float* __restrict__ b_1,
    uint64_t T,
    uint32_t H) {
  const uint64_t tot = T * H;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < tot;
       idx += stride) {
    const uint32_t c = static_cast<uint32_t>(idx % H);
    const float v = h[idx] + (b_1 ? b_1[c] : 0.0f);
    h[idx] = fmaxf(0.0f, v);
  }
}

__global__ void __launch_bounds__(256) residual_add_bias_f32_kernel(
    const float* __restrict__ res_in,
    const float* __restrict__ delta_in,
    const float* __restrict__ bias_f32,
    float* __restrict__ out,
    uint64_t T,
    uint32_t C) {
  const uint64_t tot = T * C;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < tot;
       idx += stride) {
    const uint32_t c = static_cast<uint32_t>(idx % C);
    out[idx] = res_in[idx] + delta_in[idx] + (bias_f32 ? bias_f32[c] : 0.0f);
  }
}

__global__ void __launch_bounds__(256) residual_add_bias_bf16_via_f32_kernel(
    const bf* __restrict__ res_in,
    const float* __restrict__ delta_in,
    const float* __restrict__ bias_f32,
    bf* __restrict__ out,
    uint64_t T,
    uint32_t C) {
  const uint64_t tot = T * C;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < tot;
       idx += stride) {
    const uint32_t c = static_cast<uint32_t>(idx % C);
    const float y = __bfloat162float(res_in[idx]) + delta_in[idx] + (bias_f32 ? bias_f32[c] : 0.0f);
    out[idx] = __float2bfloat16_rn(y);
  }
}

// ---------------------------------------------------------------------------
// 5. Tiled 32x32 BF16 transpose + mask: [L*L, C_mid] -> [C_mid, L, L]
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) transpose_mask_lm_to_cll_kernel(
    const bf* __restrict__ in_lm,
    bf* __restrict__ out_cll,
    uint32_t L,
    uint32_t C_mid,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d) {
  __shared__ bf s_tile[32][33];
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t p0 = static_cast<uint64_t>(blockIdx.x) * 32ULL;
  const uint32_t c0 = blockIdx.y * 32u;
  const uint32_t tx = threadIdx.x & 31u;
  const uint32_t ty = threadIdx.x >> 5;  // 0..7
  const bf zero_bf = __float2bfloat16_rn(0.0f);

#pragma unroll
  for (uint32_t r = 0u; r < 32u; r += 8u) {
    const uint64_t ij = p0 + ty + r;
    const uint32_t c = c0 + tx;
    bf val = zero_bf;
    if (ij < L2 && c < C_mid) {
      bool ok = true;
      if (pair_mask_2d) {
        ok = (pair_mask_2d[ij] != 0u);
      }
      if (ok && seq_mask_u8) {
        const uint32_t i = static_cast<uint32_t>(ij / L);
        const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
        ok = (seq_mask_u8[i] != 0u) && (seq_mask_u8[j] != 0u);
      }
      if (ok) val = in_lm[ij * static_cast<uint64_t>(C_mid) + c];
    }
    s_tile[ty + r][tx] = val;
  }
  __syncthreads();

#pragma unroll
  for (uint32_t r = 0u; r < 32u; r += 8u) {
    const uint32_t c = c0 + ty + r;
    const uint64_t ij = p0 + tx;
    if (c < C_mid && ij < L2) {
      out_cll[static_cast<uint64_t>(c) * L2 + ij] = s_tile[tx][ty + r];
    }
  }
}

}  // namespace

int32_t pf_single_apb_fp32_fwd_launch(
    const PfSingleApbParams& p,
    const float* s_in,
    const void* z_in,
    const void* pair_bias_in,
    const void* extra_single_bias,
    uint8_t extra_single_bias_is_bf16,
    float* s_out,
    const uint8_t* seq_mask_u8,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.L == 0u || p.C_s == 0u || p.H_s == 0u || p.D_s == 0u) return AFM_PF_OK;
  if (p.D_s > 64u || p.has_adaln != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (!s_in || !s_out || !p.w_qkvg || !p.o_w || !scratch) return AFM_PF_ERR_INVALID_ARG;
  if (!p.use_precomputed_bias && (!z_in || !p.z_proj_w)) return AFM_PF_ERR_INVALID_ARG;

  uint64_t need = 0ULL;
  if (!pf_single_apb_fp32_scratch_bytes(p.B, p.L, p.C_s, p.C_z, p.H_s, p.D_s, &need)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t BL = static_cast<uint64_t>(p.B) * p.L;
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint32_t HD = p.H_s * p.D_s;
  const uint64_t bias_b = pf_align256(static_cast<uint64_t>(p.H_s) * L2 * 4ULL);
  const uint64_t sn_b = pf_align256(BL * p.C_s * 4ULL);
  const uint64_t qkvg_b = pf_align256(BL * 4ULL * HD * 4ULL);

  auto* ws = static_cast<uint8_t*>(scratch);
  float* bias_buf = reinterpret_cast<float*>(ws);
  ws += bias_b;
  uint8_t* tail_ws = ws;
  const uint64_t tail_bytes = scratch_bytes - bias_b;

  const float* bias_src = nullptr;
  int32_t rc = AFM_PF_OK;
  if (p.use_precomputed_bias && pair_bias_in) {
    if (extra_single_bias) {
      if (cudaMemcpyAsync(
              bias_buf, pair_bias_in,
              static_cast<size_t>(static_cast<uint64_t>(p.H_s) * L2 * 4ULL),
              cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
      bias_src = bias_buf;
    } else {
      bias_src = static_cast<const float*>(pair_bias_in);
    }
  } else if (p.C_z > 0u && z_in && p.z_proj_w) {
    if (p.C_z <= 512u && p.H_s <= 32u) {
      const uint64_t n_tiles = (L2 + 31ULL) / 32ULL;
      const unsigned grid = static_cast<unsigned>(n_tiles < 2048ULL ? n_tiles : 2048ULL);
      fused_pair_bias_f32_kernel<<<grid, 128u, 0, stream>>>(
          static_cast<const bf*>(z_in),
          static_cast<const float*>(p.z_proj_w),
          p.ln_z_s, p.ln_z_b, bias_buf, L2, p.C_z, p.H_s,
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      const uint64_t z_row_b = pf_align256(static_cast<uint64_t>(p.L) * p.C_z * 4ULL);
      const uint64_t p_row_b = pf_align256(static_cast<uint64_t>(p.L) * p.H_s * 4ULL);
      if (tail_bytes < z_row_b + p_row_b) return AFM_PF_ERR_OOM;
      uint64_t proj_rows = std::max<uint64_t>(
          1ULL, std::min<uint64_t>(p.L, tail_bytes / (z_row_b + p_row_b)));
      while (proj_rows > 1ULL) {
        const uint64_t zn_b = pf_align256(proj_rows * static_cast<uint64_t>(p.L) * p.C_z * 4ULL);
        const uint64_t pr_b = pf_align256(proj_rows * static_cast<uint64_t>(p.L) * p.H_s * 4ULL);
        if (zn_b + pr_b <= tail_bytes) break;
        --proj_rows;
      }
      float* z_n = reinterpret_cast<float*>(tail_ws);
      float* proj_llh = reinterpret_cast<float*>(tail_ws + pf_align256(proj_rows * static_cast<uint64_t>(p.L) * p.C_z * 4ULL));
      for (uint64_t i0 = 0ULL; i0 < p.L; i0 += proj_rows) {
        const uint64_t nr = std::min<uint64_t>(proj_rows, p.L - i0);
        const uint64_t n_pairs = nr * p.L;
        const unsigned ngrid = static_cast<unsigned>(std::min<uint64_t>((n_pairs + 3ULL) / 4ULL, 65535ULL));
        const bf* zi = static_cast<const bf*>(z_in) + i0 * p.L * p.C_z;
        norm_rows_to_f32_kernel<bf><<<ngrid, 128u, 0, stream>>>(
            zi, z_n, n_pairs, p.C_z,
            p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.ln_z_s, p.ln_z_b, p.eps_z);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        rc = pf_rm_gemm_nt_f32(
            h, static_cast<int>(n_pairs), static_cast<int>(p.H_s), static_cast<int>(p.C_z),
            z_n, static_cast<int>(p.C_z),
            static_cast<const float*>(p.z_proj_w), static_cast<int>(p.C_z),
            proj_llh, static_cast<int>(p.H_s));
        if (rc != AFM_PF_OK) return rc;
        transpose_llh_to_hll_f32_kernel<<<grid_256_f32(n_pairs * p.H_s), 256u, 0, stream>>>(
            proj_llh, bias_buf, static_cast<uint32_t>(i0), static_cast<uint32_t>(nr), p.L, p.H_s);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
    }
    bias_src = bias_buf;
  } else {
    if (cudaMemsetAsync(
            bias_buf, 0, static_cast<size_t>(static_cast<uint64_t>(p.H_s) * L2 * 4ULL),
            stream) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
    bias_src = bias_buf;
  }

  if (extra_single_bias) {
    const unsigned fgrid = grid_256_f32(static_cast<uint64_t>(p.H_s) * L2);
    if (extra_single_bias_is_bf16) {
      fold_extra_bias_f32_kernel<bf><<<fgrid, 256u, 0, stream>>>(
          bias_buf, static_cast<const bf*>(extra_single_bias), L2, p.H_s);
    } else {
      fold_extra_bias_f32_kernel<float><<<fgrid, 256u, 0, stream>>>(
          bias_buf, static_cast<const float*>(extra_single_bias), L2, p.H_s);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    bias_src = bias_buf;
  }

  float* s_n = reinterpret_cast<float*>(tail_ws);
  float* qkvg = reinterpret_cast<float*>(tail_ws + sn_b);
  float* o_attn = reinterpret_cast<float*>(tail_ws + sn_b + qkvg_b);

  const unsigned sn_grid = static_cast<unsigned>(std::min<uint64_t>((BL + 3ULL) / 4ULL, 65535ULL));
  norm_rows_to_f32_kernel<float><<<sn_grid, 128u, 0, stream>>>(
      s_in, s_n, BL, p.C_s,
      p.norm_s_kind, p.norm_s_scale, p.norm_s_offset, p.ln_s_s, p.ln_s_b, p.eps_s);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  rc = pf_rm_gemm_nt_f32(
      h, static_cast<int>(BL), static_cast<int>(4u * HD), static_cast<int>(p.C_s),
      s_n, static_cast<int>(p.C_s),
      static_cast<const float*>(p.w_qkvg), static_cast<int>(p.C_s),
      qkvg, static_cast<int>(4u * HD));
  if (rc != AFM_PF_OK) return rc;

  if ((p.has_q_bias && p.q_b) || (p.has_go_bias && p.g_b)) {
    add_qg_bias_f32_kernel<<<grid_256_f32(BL * HD), 256u, 0, stream>>>(
        qkvg, p.has_q_bias ? p.q_b : nullptr, p.has_go_bias ? p.g_b : nullptr, BL, HD);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  const float scale = 1.0f / sqrtf(static_cast<float>(p.D_s));
  const dim3 agrid((p.L + 3u) / 4u, p.B, p.H_s);
  if (p.D_s <= 32u) {
    single_apb_attn_f32_kernel<32u><<<agrid, 128u, 0, stream>>>(
        qkvg, bias_src, seq_mask_u8, o_attn, p.B, p.L, p.H_s, p.D_s, scale);
  } else {
    single_apb_attn_f32_kernel<64u><<<agrid, 128u, 0, stream>>>(
        qkvg, bias_src, seq_mask_u8, o_attn, p.B, p.L, p.H_s, p.D_s, scale);
  }
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  rc = pf_rm_gemm_nt_f32(
      h, static_cast<int>(BL), static_cast<int>(p.C_s), static_cast<int>(HD),
      o_attn, static_cast<int>(HD),
      static_cast<const float*>(p.o_w), static_cast<int>(HD),
      s_n, static_cast<int>(p.C_s));
  if (rc != AFM_PF_OK) return rc;

  residual_add_bias_f32_kernel<<<grid_256_f32(BL * p.C_s), 256u, 0, stream>>>(
      s_in, s_n, p.has_go_bias ? p.o_b : nullptr, s_out, BL, p.C_s);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_single_trans_fp32_fwd_launch(
    const PfTransParams& p,
    const void* s_in,
    void* s_out,
    uint8_t s_is_fp32,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.num_tokens == 0ULL || p.C == 0u || p.H == 0u) return AFM_PF_OK;
  if (p.has_adaln != 0u) return AFM_PF_ERR_UNSUPPORTED;
  if (!s_in || !s_out || !p.w_ab || !p.w_out || !scratch) return AFM_PF_ERR_INVALID_ARG;

  uint64_t min_1 = 0ULL;
  if (!pf_single_trans_fp32_scratch_bytes(1ULL, p.C, p.H, p.is_swiglu, &min_1)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  if (scratch_bytes < min_1) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t ab_mult = p.is_swiglu ? 2ULL : 1ULL;
  const uint64_t per_tok_bytes =
      (2ULL * static_cast<uint64_t>(p.C) + ab_mult * static_cast<uint64_t>(p.H)) * 4ULL;
  uint64_t chunk_t = std::min<uint64_t>(
      p.num_tokens,
      std::min<uint64_t>(kFp32TransChunkTokens, std::max<uint64_t>(1ULL, scratch_bytes / (per_tok_bytes + 512ULL))));
  while (chunk_t > 1ULL) {
    uint64_t need = 0ULL;
    if (pf_single_trans_fp32_scratch_bytes(chunk_t, p.C, p.H, p.is_swiglu, &need) &&
        need <= scratch_bytes) {
      break;
    }
    chunk_t >>= 1;
  }
  uint64_t xn_b = 0ULL, ab_b = 0ULL;
  if (!pf_fp32_checked_align256(chunk_t * p.C * 4ULL, &xn_b) ||
      !pf_fp32_checked_align256(chunk_t * ab_mult * p.H * 4ULL, &ab_b) ||
      scratch_bytes < 2ULL * xn_b + ab_b) {
    return AFM_PF_ERR_OOM;
  }

  auto* ws = static_cast<uint8_t*>(scratch);
  float* x_n = reinterpret_cast<float*>(ws);
  float* delta = reinterpret_cast<float*>(ws + xn_b);
  float* ab = reinterpret_cast<float*>(ws + 2ULL * xn_b);

  const auto* w_ab_f = static_cast<const float*>(p.w_ab);
  const auto* w_out_f = static_cast<const float*>(p.w_out);
  const int n_up = static_cast<int>(ab_mult * p.H);
  const int h_ld = static_cast<int>(ab_mult * p.H);

  for (uint64_t t0 = 0ULL; t0 < p.num_tokens; t0 += chunk_t) {
    const uint64_t nt = std::min<uint64_t>(chunk_t, p.num_tokens - t0);
    const unsigned ngrid = static_cast<unsigned>(std::min<uint64_t>((nt + 3ULL) / 4ULL, 65535ULL));

    if (s_is_fp32) {
      const float* si = static_cast<const float*>(s_in) + t0 * p.C;
      norm_rows_to_f32_kernel<float><<<ngrid, 128u, 0, stream>>>(
          si, x_n, nt, p.C, p.norm_kind, p.has_scale, p.has_offset, p.ln_s, p.ln_b, p.eps);
    } else {
      const bf* si = static_cast<const bf*>(s_in) + t0 * p.C;
      norm_rows_to_f32_kernel<bf><<<ngrid, 128u, 0, stream>>>(
          si, x_n, nt, p.C, p.norm_kind, p.has_scale, p.has_offset, p.ln_s, p.ln_b, p.eps);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    int32_t rc = pf_rm_gemm_nt_f32(
        h, static_cast<int>(nt), n_up, static_cast<int>(p.C),
        x_n, static_cast<int>(p.C), w_ab_f, static_cast<int>(p.C), ab, n_up);
    if (rc != AFM_PF_OK) return rc;

    if (p.is_swiglu) {
      swiglu_inplace_f32_kernel<<<grid_256_f32(nt * p.H), 256u, 0, stream>>>(ab, nt, p.H);
    } else {
      relu_bias_inplace_f32_kernel<<<grid_256_f32(nt * p.H), 256u, 0, stream>>>(ab, p.b_1, nt, p.H);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    rc = pf_rm_gemm_nt_f32(
        h, static_cast<int>(nt), static_cast<int>(p.C), static_cast<int>(p.H),
        ab, h_ld, w_out_f, static_cast<int>(p.H), delta, static_cast<int>(p.C));
    if (rc != AFM_PF_OK) return rc;

    const float* b2 = p.is_swiglu ? nullptr : p.b_2;
    if (s_is_fp32) {
      const float* si = static_cast<const float*>(s_in) + t0 * p.C;
      float* so = static_cast<float*>(s_out) + t0 * p.C;
      residual_add_bias_f32_kernel<<<grid_256_f32(nt * p.C), 256u, 0, stream>>>(
          si, delta, b2, so, nt, p.C);
    } else {
      const bf* si = static_cast<const bf*>(s_in) + t0 * p.C;
      bf* so = static_cast<bf*>(s_out) + t0 * p.C;
      residual_add_bias_bf16_via_f32_kernel<<<grid_256_f32(nt * p.C), 256u, 0, stream>>>(
          si, delta, b2, so, nt, p.C);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
}

int32_t pf_transpose_mask_lm_to_cll_launch(
    const void* in_lm,
    void* out_cll,
    uint32_t L,
    uint32_t C_mid,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    cudaStream_t stream) noexcept {
  if (L == 0u || C_mid == 0u) return AFM_PF_OK;
  if (!in_lm || !out_cll) return AFM_PF_ERR_INVALID_ARG;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const dim3 grid(
      static_cast<unsigned>((L2 + 31ULL) / 32ULL),
      static_cast<unsigned>((C_mid + 31u) / 32u),
      1u);
  transpose_mask_lm_to_cll_kernel<<<grid, 256u, 0, stream>>>(
      static_cast<const bf*>(in_lm),
      static_cast<bf*>(out_cll),
      L, C_mid, seq_mask_u8, pair_mask_2d);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

}  // namespace ariax_formers::pf

#endif  // TC2_HAS_CUDA
