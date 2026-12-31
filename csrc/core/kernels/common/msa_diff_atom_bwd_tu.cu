// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 16-A real production-grade CUDA kernels for frozen-weight backward of:
//   - LoRA low-rank adapter hook (dA = scale*(dY@B)^T@X, dB = scale*dY^T@(X@A))
//   - DiffusionTransformer (C_s vs C_s_cond, B_samples broadcast, shared/per-block/proj Z,
//     D=48 & general D<=64, per-head QK-Norm VJP, AdaLN-Zero, SwiGLU/UG/double-gate, post-LN)
//   - MSAModule (tiled 32x256 OPM VJP w/ seq_weights & BIAS_AFTER_MEAN, matrix-free PWA VJP,
//     MSATransition SwiGLU/ReLU VJP, AF3 & Boltz-2/OF3 orderings reusing pf_pair_block_bwd_internal)
//   - AtomWindowAttn (32x128 local window, clamped/masked starts, dual-AdaLN KV,
//     query-owned dQ/dBias + ascending key-owned dK/dV)
//   - AtomSWA (+/-half_window SWA, inverse 3D RoPE transpose, QK-RMSNorm VJP,
//     6-way DiT modulation gradient w/ optional SiLU & broadcast reduction)
//
// Invariants:
//   - Zero floating-point atomics (strict ascending reduction order -> bitwise-deterministic).
//   - Zero cudaMalloc/cudaFree/sync/getenv in exec paths (100% CUDA-Graph capture safe).
//   - Zero masked-NaN leakage; 0 B local register-spill discipline (no runtime-indexed local arrays).

#include "msa_diff_atom_bwd.cuh"

#if AFM_PF_BWD_HAS_CUDA

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace ariax_formers::pf {
namespace {

using bf = __nv_bfloat16;

inline unsigned mda_grid256(uint64_t n) noexcept {
  const uint64_t g = (n + 255ULL) / 256ULL;
  return static_cast<unsigned>(g == 0ULL ? 1ULL : (g > 65535ULL ? 65535ULL : g));
}

__device__ __forceinline__ float mda_bf2f(bf v) {
  return __bfloat162float(v);
}

__device__ __forceinline__ bf mda_f2bf(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float mda_sig(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float mda_silu(float x) {
  return x * mda_sig(x);
}

__device__ __forceinline__ float mda_dsilu(float x) {
  const float s = mda_sig(x);
  return s * (1.0f + x * (1.0f - s));
}

__device__ __forceinline__ float mda_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float mda_warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ float mda_block_sum_256(float v, float* smem) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int wid = static_cast<int>(threadIdx.x >> 5);
  v = mda_warp_sum(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  float s = (threadIdx.x < 8u) ? smem[threadIdx.x] : 0.0f;
  if (wid == 0) s = mda_warp_sum(s);
  if (threadIdx.x == 0u) smem[0] = s;
  __syncthreads();
  const float out = smem[0];
  __syncthreads();
  return out;
}

__device__ __forceinline__ bool mda_atom_ok(
    const uint8_t* mask, uint32_t b, uint32_t idx, uint32_t n_atoms,
    uint64_t mask_batch_stride) {
  if (idx >= n_atoms) return false;
  if (!mask) return true;
  return mask[static_cast<uint64_t>(b) * mask_batch_stride + idx] != 0u;
}

__device__ __forceinline__ bool mda_pair_ok(
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d, uint32_t L, uint32_t i, uint32_t j) {
  if (i >= L || j >= L) return false;
  if (seq_mask && (seq_mask[i] == 0u || seq_mask[j] == 0u)) return false;
  if (pair_mask_2d && pair_mask_2d[static_cast<uint64_t>(i) * L + j] == 0u) return false;
  return true;
}

// =============================================================================
// Shared norm / broadcast / bias / activation / residual kernels (zero atomics)
// =============================================================================

__global__ void __launch_bounds__(256) mda_norm_fwd_kernel(
    const bf* __restrict__ x_in,
    bf* __restrict__ x_out,
    float* __restrict__ stats_out,
    uint64_t rows,
    uint32_t C,
    uint8_t norm_kind,
    uint8_t has_scale,
    uint8_t has_offset,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float eps) {
  __shared__ float s_red[8];
  for (uint64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const bf* xr = x_in + r * C;
    bf* yr = x_out + r * C;
    if (norm_kind == AFM_PF_NORM_IDENTITY) {
      if (threadIdx.x == 0u && stats_out) {
        stats_out[2ULL * r] = 0.0f;
        stats_out[2ULL * r + 1ULL] = 1.0f;
      }
      for (uint32_t c = threadIdx.x; c < C; c += 256u) {
        yr[c] = xr[c];
      }
      continue;
    }
    float mean = 0.0f;
    if (norm_kind == AFM_PF_NORM_LN) {
      float sum = 0.0f;
      for (uint32_t c = threadIdx.x; c < C; c += 256u) sum += mda_bf2f(xr[c]);
      mean = mda_block_sum_256(sum, s_red) / static_cast<float>(C);
    }
    float var = 0.0f;
    for (uint32_t c = threadIdx.x; c < C; c += 256u) {
      const float d = mda_bf2f(xr[c]) - mean;
      var = fmaf(d, d, var);
    }
    const float rstd = rsqrtf(mda_block_sum_256(var, s_red) / static_cast<float>(C) + eps);
    if (threadIdx.x == 0u && stats_out) {
      stats_out[2ULL * r] = mean;
      stats_out[2ULL * r + 1ULL] = rstd;
    }
    for (uint32_t c = threadIdx.x; c < C; c += 256u) {
      float y = (mda_bf2f(xr[c]) - mean) * rstd;
      if (has_scale && gamma) y *= gamma[c];
      if (has_offset && beta) y += beta[c];
      yr[c] = mda_f2bf(y);
    }
  }
}

__global__ void __launch_bounds__(256) mda_norm_bwd_kernel(
    const bf* __restrict__ x_in,
    const float* __restrict__ stats,
    const bf* __restrict__ dy_in,
    const bf* __restrict__ res_in,
    bf* dx_out,
    uint64_t rows,
    uint32_t C,
    uint8_t norm_kind,
    uint8_t has_scale,
    const float* __restrict__ gamma,
    uint8_t accum_dst) {
  __shared__ float s_red[8];
  for (uint64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const bf* xr = x_in + r * C;
    const bf* dyr = dy_in + r * C;
    bf* dxr = dx_out + r * C;
    if (norm_kind == AFM_PF_NORM_IDENTITY) {
      for (uint32_t c = threadIdx.x; c < C; c += 256u) {
        float v = mda_bf2f(dyr[c]);
        if (res_in) v += mda_bf2f(res_in[r * C + c]);
        if (accum_dst) v += mda_bf2f(dxr[c]);
        dxr[c] = mda_f2bf(v);
      }
      continue;
    }
    const float mean = stats[2ULL * r];
    const float rstd = stats[2ULL * r + 1ULL];
    float c1 = 0.0f;
    float c2 = 0.0f;
    for (uint32_t c = threadIdx.x; c < C; c += 256u) {
      const float g = (has_scale && gamma) ? gamma[c] : 1.0f;
      const float dy_g = mda_bf2f(dyr[c]) * g;
      const float xh = (mda_bf2f(xr[c]) - mean) * rstd;
      c1 += dy_g;
      c2 = fmaf(dy_g, xh, c2);
    }
    const float s1 = (norm_kind == AFM_PF_NORM_LN)
                         ? (mda_block_sum_256(c1, s_red) / static_cast<float>(C))
                         : 0.0f;
    const float s2 = mda_block_sum_256(c2, s_red) / static_cast<float>(C);
    for (uint32_t c = threadIdx.x; c < C; c += 256u) {
      const float g = (has_scale && gamma) ? gamma[c] : 1.0f;
      const float dy_g = mda_bf2f(dyr[c]) * g;
      const float xh = (mda_bf2f(xr[c]) - mean) * rstd;
      float v = rstd * (dy_g - s1 - xh * s2);
      if (res_in) v += mda_bf2f(res_in[r * C + c]);
      if (accum_dst) v += mda_bf2f(dxr[c]);
      dxr[c] = mda_f2bf(v);
    }
  }
}

__global__ void __launch_bounds__(256) mda_add_bf16_kernel(
    const bf* __restrict__ a, const bf* __restrict__ b, bf* dst, uint64_t n) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dst[i] = mda_f2bf(mda_bf2f(a[i]) + mda_bf2f(b[i]));
  }
}

__global__ void __launch_bounds__(256) mda_add_bias_bf16_kernel(
    bf* data, const float* __restrict__ bias, uint64_t rows, uint32_t C) {
  const uint64_t total = rows * C;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < total; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c = static_cast<uint32_t>(i % C);
    data[i] = mda_f2bf(mda_bf2f(data[i]) + bias[c]);
  }
}

__global__ void __launch_bounds__(256) mda_add_qkvg_bias_kernel(
    bf* qkvg, const float* __restrict__ q_b, const float* __restrict__ g_b,
    uint64_t rows, uint32_t HD, uint32_t qkv_mult) {
  const uint64_t total = rows * HD;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t r = idx / HD;
    const uint32_t d = static_cast<uint32_t>(idx - r * HD);
    bf* base = qkvg + r * (static_cast<uint64_t>(qkv_mult) * HD);
    if (q_b) base[d] = mda_f2bf(mda_bf2f(base[d]) + q_b[d]);
    if (g_b && qkv_mult == 4u) {
      base[3ULL * HD + d] = mda_f2bf(mda_bf2f(base[3ULL * HD + d]) + g_b[d]);
    }
  }
}

__global__ void __launch_bounds__(256) mda_adaln_fwd_bcast_kernel(
    const bf* __restrict__ a0,
    const bf* __restrict__ g_logits_in,
    const float* __restrict__ g_b,
    const bf* __restrict__ beta_in,
    bf* __restrict__ a_mod_out,
    bf* __restrict__ g_sig_out,
    uint32_t B,
    uint32_t L,
    uint32_t C_s,
    uint8_t bcast_cond) {
  const uint64_t total = static_cast<uint64_t>(B) * L * C_s;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t row = idx / C_s;
    const uint32_t c = static_cast<uint32_t>(idx - row * C_s);
    const uint64_t m_row = bcast_cond ? (row % L) : row;
    const uint64_t m_idx = m_row * C_s + c;
    const float gv = mda_sig(mda_bf2f(g_logits_in[m_idx]) + (g_b ? g_b[c] : 0.0f));
    if (g_sig_out && (!bcast_cond || row < L)) g_sig_out[m_idx] = mda_f2bf(gv);
    a_mod_out[idx] = mda_f2bf(fmaf(gv, mda_bf2f(a0[idx]), mda_bf2f(beta_in[m_idx])));
  }
}

__global__ void __launch_bounds__(256) mda_adaln_bwd_bcast_kernel(
    const bf* __restrict__ da_mod,
    const bf* __restrict__ a0,
    const bf* __restrict__ g_sig,
    bf* __restrict__ da0_out,
    bf* __restrict__ dg_logits_out,
    bf* __restrict__ dbeta_out,
    uint32_t B,
    uint32_t L,
    uint32_t C_s,
    uint8_t bcast_cond) {
  const uint64_t m_rows = bcast_cond ? static_cast<uint64_t>(L) : (static_cast<uint64_t>(B) * L);
  const uint64_t total = m_rows * C_s;
  for (uint64_t m_idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       m_idx < total; m_idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const float gv = mda_bf2f(g_sig[m_idx]);
    if (!bcast_cond) {
      const float dm = mda_bf2f(da_mod[m_idx]);
      const float a0v = mda_bf2f(a0[m_idx]);
      da0_out[m_idx] = mda_f2bf(dm * gv);
      if (dg_logits_out) dg_logits_out[m_idx] = mda_f2bf(dm * a0v * gv * (1.0f - gv));
      if (dbeta_out) dbeta_out[m_idx] = mda_f2bf(dm);
    } else {
      const uint32_t i = static_cast<uint32_t>(m_idx / C_s);
      const uint32_t c = static_cast<uint32_t>(m_idx - static_cast<uint64_t>(i) * C_s);
      float dg_sum = 0.0f;
      float db_sum = 0.0f;
      for (uint32_t b = 0u; b < B; ++b) {
        const uint64_t full = (static_cast<uint64_t>(b) * L + i) * C_s + c;
        const float dm = mda_bf2f(da_mod[full]);
        const float a0v = mda_bf2f(a0[full]);
        da0_out[full] = mda_f2bf(dm * gv);
        dg_sum = fmaf(dm * a0v, gv * (1.0f - gv), dg_sum);
        db_sum += dm;
      }
      if (dg_logits_out) dg_logits_out[m_idx] = mda_f2bf(dg_sum);
      if (dbeta_out) dbeta_out[m_idx] = mda_f2bf(db_sum);
    }
  }
}

__global__ void __launch_bounds__(256) mda_og_fwd_res_kernel(
    const bf* __restrict__ res_in,
    const bf* __restrict__ y_in,
    const bf* __restrict__ og_logits,
    const float* __restrict__ og_b,
    const float* __restrict__ y_b,
    bf* __restrict__ out,
    uint32_t B,
    uint32_t L,
    uint32_t C_s,
    uint8_t bcast_cond) {
  const uint64_t total = static_cast<uint64_t>(B) * L * C_s;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t row = idx / C_s;
    const uint32_t c = static_cast<uint32_t>(idx - row * C_s);
    const uint64_t m_row = bcast_cond ? (row % L) : row;
    const float g = mda_sig(mda_bf2f(og_logits[m_row * C_s + c]) + (og_b ? og_b[c] : 0.0f));
    const float yv = mda_bf2f(y_in[idx]) + (y_b ? y_b[c] : 0.0f);
    out[idx] = mda_f2bf(fmaf(g, yv, mda_bf2f(res_in[idx])));
  }
}

__global__ void __launch_bounds__(256) mda_og_bwd_bcast_kernel(
    const bf* __restrict__ d_out,
    const bf* __restrict__ y_in,
    const bf* __restrict__ og_logits,
    const float* __restrict__ og_b,
    const float* __restrict__ y_b,
    bf* __restrict__ dy_out,
    bf* __restrict__ dog_logits_out,
    uint32_t B,
    uint32_t L,
    uint32_t C_s,
    uint8_t bcast_cond) {
  const uint64_t m_rows = bcast_cond ? static_cast<uint64_t>(L) : (static_cast<uint64_t>(B) * L);
  const uint64_t total = m_rows * C_s;
  for (uint64_t m_idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       m_idx < total; m_idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t i = static_cast<uint32_t>(m_idx / C_s);
    const uint32_t c = static_cast<uint32_t>(m_idx - static_cast<uint64_t>(i) * C_s);
    const float g = mda_sig(mda_bf2f(og_logits[m_idx]) + (og_b ? og_b[c] : 0.0f));
    const float dg_fac = g * (1.0f - g);
    if (!bcast_cond) {
      const float d = mda_bf2f(d_out[m_idx]);
      const float yv = mda_bf2f(y_in[m_idx]) + (y_b ? y_b[c] : 0.0f);
      dy_out[m_idx] = mda_f2bf(d * g);
      if (dog_logits_out) dog_logits_out[m_idx] = mda_f2bf(d * yv * dg_fac);
    } else {
      float sum_dog = 0.0f;
      for (uint32_t b = 0u; b < B; ++b) {
        const uint64_t full = (static_cast<uint64_t>(b) * L + i) * C_s + c;
        const float d = mda_bf2f(d_out[full]);
        const float yv = mda_bf2f(y_in[full]) + (y_b ? y_b[c] : 0.0f);
        dy_out[full] = mda_f2bf(d * g);
        sum_dog = fmaf(d * yv, dg_fac, sum_dog);
      }
      if (dog_logits_out) dog_logits_out[m_idx] = mda_f2bf(sum_dog);
    }
  }
}

__global__ void __launch_bounds__(256) mda_ffn_act_kernel(
    const bf* __restrict__ ab, bf* __restrict__ out, uint64_t rows, uint32_t H, uint32_t ffn_mode) {
  const uint64_t total = rows * H;
  const uint32_t stride = (ffn_mode == 1u) ? (3u * H) : (2u * H);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t r = idx / H;
    const uint32_t h = static_cast<uint32_t>(idx - r * H);
    const bf* row = ab + r * stride;
    if (ffn_mode == 0u) {
      // Standard SwiGLU: silu(a) * b
      out[idx] = mda_f2bf(mda_silu(mda_bf2f(row[h])) * mda_bf2f(row[H + h]));
    } else if (ffn_mode == 2u) {
      // Swapped UG SwiGLU: u * silu(g)
      out[idx] = mda_f2bf(mda_bf2f(row[h]) * mda_silu(mda_bf2f(row[H + h])));
    } else {
      // BoltzGen double-gate: (silu(g) * u) * v where ab = [u; g; v]
      const float u = mda_bf2f(row[h]);
      const float g = mda_bf2f(row[H + h]);
      const float v = mda_bf2f(row[2u * H + h]);
      out[idx] = mda_f2bf((mda_silu(g) * u) * v);
    }
  }
}

__global__ void __launch_bounds__(256) mda_ffn_bwd_kernel(
    const bf* __restrict__ ab, const bf* __restrict__ dy, bf* __restrict__ dab,
    uint64_t rows, uint32_t H, uint32_t ffn_mode) {
  const uint64_t total = rows * H;
  const uint32_t stride = (ffn_mode == 1u) ? (3u * H) : (2u * H);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t r = idx / H;
    const uint32_t h = static_cast<uint32_t>(idx - r * H);
    const bf* row = ab + r * stride;
    bf* dst = dab + r * stride;
    const float d = mda_bf2f(dy[idx]);
    if (ffn_mode == 0u) {
      const float a = mda_bf2f(row[h]);
      const float b = mda_bf2f(row[H + h]);
      dst[h] = mda_f2bf(d * b * mda_dsilu(a));
      dst[H + h] = mda_f2bf(d * mda_silu(a));
    } else if (ffn_mode == 2u) {
      const float u = mda_bf2f(row[h]);
      const float g = mda_bf2f(row[H + h]);
      dst[h] = mda_f2bf(d * mda_silu(g));
      dst[H + h] = mda_f2bf(d * u * mda_dsilu(g));
    } else {
      const float u = mda_bf2f(row[h]);
      const float g = mda_bf2f(row[H + h]);
      const float v = mda_bf2f(row[2u * H + h]);
      const float sg = mda_silu(g);
      dst[h] = mda_f2bf(d * v * sg);
      dst[H + h] = mda_f2bf(d * v * u * mda_dsilu(g));
      dst[2u * H + h] = mda_f2bf(d * sg * u);
    }
  }
}

__global__ void __launch_bounds__(256) mda_qk_norm_fwd_kernel(
    const bf* __restrict__ qkvg_in,
    bf* __restrict__ qkvg_out,
    float* __restrict__ qk_stats_out,  // [BL, 2, H, 2] (q/k mean, rstd)
    uint64_t BL,
    uint32_t H,
    uint32_t D,
    uint32_t qkv_mult,
    uint8_t norm_kind,
    const float* __restrict__ q_s,
    const float* __restrict__ q_b,
    const float* __restrict__ k_s,
    const float* __restrict__ k_b,
    float eps_qk) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total_qh = BL * H;
  const uint32_t HD = H * D;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 8ULL;
  for (uint64_t item = static_cast<uint64_t>(blockIdx.x) * 8ULL + wid;
       item < 2ULL * total_qh; item += stride) {
  const bool is_k = (item >= total_qh);
  const uint64_t qh = is_k ? (item - total_qh) : item;
  const uint64_t tok = qh / H;
  const uint32_t h = static_cast<uint32_t>(qh - tok * H);
  const uint64_t base = tok * (static_cast<uint64_t>(qkv_mult) * HD) +
                        (is_k ? static_cast<uint64_t>(HD) : 0ULL) + static_cast<uint64_t>(h) * D;
  const bf* src = qkvg_in + base;
  bf* dst = qkvg_out + base;
  const float* gam = is_k ? k_s : q_s;
  const float* bet = is_k ? k_b : q_b;

  float mean = 0.0f;
  if (norm_kind == AFM_PF_NORM_LN) {
    float s = 0.0f;
    for (uint32_t d = lane; d < D; d += 32u) s += mda_bf2f(src[d]);
    mean = mda_warp_sum(s) / static_cast<float>(D);
  }
  float var = 0.0f;
  for (uint32_t d = lane; d < D; d += 32u) {
    const float dv = mda_bf2f(src[d]) - mean;
    var = fmaf(dv, dv, var);
  }
  const float rstd = rsqrtf(mda_warp_sum(var) / static_cast<float>(D) + eps_qk);
  if (lane == 0u && qk_stats_out) {
    const uint64_t st_off = (tok * 2ULL + (is_k ? 1ULL : 0ULL)) * H + h;
    qk_stats_out[2ULL * st_off] = mean;
    qk_stats_out[2ULL * st_off + 1ULL] = rstd;
  }
  for (uint32_t d = lane; d < D; d += 32u) {
    float y = (mda_bf2f(src[d]) - mean) * rstd;
    if (gam) y *= gam[d];
    if (bet) y += bet[d];
    dst[d] = mda_f2bf(y);
  }
  }
}

__global__ void __launch_bounds__(256) mda_qk_norm_bwd_kernel(
    const bf* __restrict__ qkvg_raw,
    const float* __restrict__ qk_stats,
    const bf* __restrict__ dqkvg_norm,
    bf* __restrict__ dqkvg_raw,
    uint64_t BL,
    uint32_t H,
    uint32_t D,
    uint32_t qkv_mult,
    uint8_t norm_kind,
    const float* __restrict__ q_s,
    const float* __restrict__ k_s) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total_qh = BL * H;
  const uint32_t HD = H * D;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 8ULL;
  for (uint64_t item = static_cast<uint64_t>(blockIdx.x) * 8ULL + wid;
       item < 2ULL * total_qh; item += stride) {
  const bool is_k = (item >= total_qh);
  const uint64_t qh = is_k ? (item - total_qh) : item;
  const uint64_t tok = qh / H;
  const uint32_t h = static_cast<uint32_t>(qh - tok * H);
  const uint64_t base = tok * (static_cast<uint64_t>(qkv_mult) * HD) +
                        (is_k ? static_cast<uint64_t>(HD) : 0ULL) + static_cast<uint64_t>(h) * D;
  const uint64_t st_off = (tok * 2ULL + (is_k ? 1ULL : 0ULL)) * H + h;
  const float mean = qk_stats[2ULL * st_off];
  const float rstd = qk_stats[2ULL * st_off + 1ULL];
  const float* gam = is_k ? k_s : q_s;
  const bf* xr = qkvg_raw + base;
  const bf* dyr = dqkvg_norm + base;
  bf* dxr = dqkvg_raw + base;

  float c1 = 0.0f;
  float c2 = 0.0f;
  for (uint32_t d = lane; d < D; d += 32u) {
    const float g = gam ? gam[d] : 1.0f;
    const float dy_g = mda_bf2f(dyr[d]) * g;
    const float xh = (mda_bf2f(xr[d]) - mean) * rstd;
    c1 += dy_g;
    c2 = fmaf(dy_g, xh, c2);
  }
  const float s1 = (norm_kind == AFM_PF_NORM_LN) ? (mda_warp_sum(c1) / static_cast<float>(D)) : 0.0f;
  const float s2 = mda_warp_sum(c2) / static_cast<float>(D);
  for (uint32_t d = lane; d < D; d += 32u) {
    const float g = gam ? gam[d] : 1.0f;
    const float dy_g = mda_bf2f(dyr[d]) * g;
    const float xh = (mda_bf2f(xr[d]) - mean) * rstd;
    dxr[d] = mda_f2bf(rstd * (dy_g - s1 - xh * s2));
  }
  }
}

__global__ void __launch_bounds__(256) mda_copy_vg_out_kernel(
    const bf* __restrict__ src_qkvg, bf* __restrict__ dst_qkvg,
    uint64_t BL, uint32_t HD, uint32_t qkv_mult) {
  const uint64_t extra = static_cast<uint64_t>(qkv_mult - 2u) * HD;
  const uint64_t total = BL * extra;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t tok = idx / extra;
    const uint32_t col = static_cast<uint32_t>(idx - tok * extra);
    const uint64_t off = tok * (static_cast<uint64_t>(qkv_mult) * HD) + 2ULL * HD + col;
    dst_qkvg[off] = src_qkvg[off];
  }
}

__global__ void __launch_bounds__(256) mda_transpose_llh_hll_kernel(
    const bf* __restrict__ src_llh, bf* __restrict__ dst_hll, uint32_t L, uint32_t H) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = L2 * H;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t p = idx / H;
    const uint32_t h = static_cast<uint32_t>(idx - p * H);
    dst_hll[static_cast<uint64_t>(h) * L2 + p] = src_llh[idx];
  }
}

__global__ void __launch_bounds__(256) mda_transpose_hll_llh_kernel(
    const bf* __restrict__ src_hll, bf* __restrict__ dst_llh, uint32_t L, uint32_t H) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = L2 * H;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t h = static_cast<uint32_t>(idx / L2);
    const uint64_t p = idx - static_cast<uint64_t>(h) * L2;
    dst_llh[p * H + h] = src_hll[idx];
  }
}

__global__ void __launch_bounds__(256) mda_attn_gate_bwd_delta_kernel(
    const bf* __restrict__ dy_buf,
    const bf* __restrict__ qkvg,
    const float* __restrict__ o_f32,
    float* __restrict__ do_f32,
    bf* __restrict__ dqkvg,
    float* __restrict__ delta_f32,
    uint64_t BL,
    uint32_t T,
    uint32_t H,
    uint32_t D,
    uint8_t has_gate,
    uint32_t qkv_mult) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total = BL * H;
  const uint32_t HD = H * D;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 8ULL;
  for (uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 8ULL + wid;
       qrow < total; qrow += stride) {
    const uint64_t tok = qrow / H;
    const uint32_t h = static_cast<uint32_t>(qrow - tok * H);
    const uint64_t b = tok / T;
    const uint64_t i = tok - b * T;
    const uint64_t base_hd = tok * HD + static_cast<uint64_t>(h) * D;
    const uint64_t base_qkvg = tok * (static_cast<uint64_t>(qkv_mult) * HD) + static_cast<uint64_t>(h) * D;
    float sum = 0.0f;
    for (uint32_t d = lane; d < D; d += 32u) {
      const float dy = mda_bf2f(dy_buf[base_hd + d]);
      const float ov = o_f32[base_hd + d];
      if (has_gate && qkv_mult == 4u) {
        const float g = mda_sig(mda_bf2f(qkvg[base_qkvg + 3ULL * HD + d]));
        const float dov = mda_bf2f(mda_f2bf(dy * g));
        do_f32[base_hd + d] = dov;
        dqkvg[base_qkvg + 3ULL * HD + d] = mda_f2bf(dy * ov * g * (1.0f - g));
        sum = fmaf(dov, ov, sum);
      } else {
        do_f32[base_hd + d] = dy;
        if (qkv_mult == 4u) {
          dqkvg[base_qkvg + 3ULL * HD + d] = mda_f2bf(0.0f);
        }
        sum = fmaf(dy, ov, sum);
      }
    }
    sum = mda_warp_sum(sum);
    if (lane == 0u) delta_f32[(b * H + h) * T + i] = sum;
  }
}

__global__ void __launch_bounds__(256) mda_attn_gate_fwd_kernel(
    const float* __restrict__ o_f32,
    const bf* __restrict__ qkvg,
    bf* __restrict__ y_out,
    uint64_t BL,
    uint32_t HD,
    uint8_t has_gate,
    uint32_t qkv_mult) {
  const uint64_t total = BL * HD;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t tok = idx / HD;
    const uint32_t c = static_cast<uint32_t>(idx - tok * HD);
    float v = o_f32[idx];
    if (has_gate && qkv_mult == 4u) {
      v *= mda_sig(mda_bf2f(qkvg[tok * (4ULL * HD) + 3ULL * HD + c]));
    }
    y_out[idx] = mda_f2bf(v);
  }
}

__global__ void __launch_bounds__(256) mda_mask_zero_rows_kernel(
    bf* data, const uint8_t* __restrict__ mask, uint32_t B, uint32_t N, uint32_t C,
    uint64_t mask_batch_stride) {
  if (!mask) return;
  const uint64_t total = static_cast<uint64_t>(B) * N * C;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t row = idx / C;
    const uint32_t b = static_cast<uint32_t>(row / N);
    const uint32_t i = static_cast<uint32_t>(row - static_cast<uint64_t>(b) * N);
    if (mask[static_cast<uint64_t>(b) * mask_batch_stride + i] == 0u) {
      data[idx] = mda_f2bf(0.0f);
    }
  }
}

__global__ void __launch_bounds__(256) mda_copy_mask_zero_rows_kernel(
    const bf* __restrict__ src, bf* dst, const uint8_t* __restrict__ mask,
    uint32_t B, uint32_t N, uint32_t C, uint64_t mask_batch_stride) {
  const uint64_t total = static_cast<uint64_t>(B) * N * C;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t row = idx / C;
    const uint32_t b = static_cast<uint32_t>(row / N);
    const uint32_t i = static_cast<uint32_t>(row - static_cast<uint64_t>(b) * N);
    dst[idx] = (mask && mask[static_cast<uint64_t>(b) * mask_batch_stride + i] == 0u)
                   ? mda_f2bf(0.0f)
                   : src[idx];
  }
}

__global__ void __launch_bounds__(256) mda_accum_bf16_inplace_kernel(
    bf* dst, const bf* __restrict__ src, uint64_t n, uint8_t accum) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dst[i] = accum ? mda_f2bf(mda_bf2f(dst[i]) + mda_bf2f(src[i])) : src[i];
  }
}

__global__ void __launch_bounds__(256) mda_silu_bwd_inplace_kernel(
    const bf* __restrict__ c_in, bf* __restrict__ dc_out, uint64_t n) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dc_out[i] = mda_f2bf(mda_bf2f(dc_out[i]) * mda_dsilu(mda_bf2f(c_in[i])));
  }
}

__global__ void __launch_bounds__(256) mda_silu_fwd_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, uint64_t n) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dst[i] = mda_f2bf(mda_silu(mda_bf2f(src[i])));
  }
}

// =============================================================================
// Full-sequence Diffusion attention fwd / deterministic owner-computes bwd
// (Handles D_s=48, 24, 32, 64, and any D_s <= 64, shared bias across B samples,
//  zero atomics, zero masked-NaN leakage, 0 B register spills via SMEM staging.)
// =============================================================================

__global__ void __launch_bounds__(128) mda_diff_attn_fwd_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_hll,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    float* __restrict__ o_f32,
    float* __restrict__ lse_f32,
    uint32_t B, uint32_t L, uint32_t H, uint32_t D, float scale, float mask_bias) {
  // 1 warp per (b, h, i), D <= 64 -> max 2 floats/lane, 0 runtime-indexed register arrays.
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total = static_cast<uint64_t>(B) * H * L;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (qrow >= total) return;
  const uint32_t i = static_cast<uint32_t>(qrow % L);
  const uint64_t bh = qrow / L;
  const uint32_t h = static_cast<uint32_t>(bh % H);
  const uint32_t b = static_cast<uint32_t>(bh / H);
  const uint32_t HD = H * D;
  const uint64_t q_off = (static_cast<uint64_t>(b) * L + i) * (4ULL * HD) + static_cast<uint64_t>(h) * D;
  const uint64_t o_off = (static_cast<uint64_t>(b) * L + i) * HD + static_cast<uint64_t>(h) * D;
  const uint64_t b_row = (static_cast<uint64_t>(h) * L + i) * L;
  const uint32_t d0 = lane;
  const uint32_t d1 = lane + 32u;

  if (seq_mask && seq_mask[i] == 0u) {
    if (lane == 0u) lse_f32[qrow] = -INFINITY;
    if (d0 < D) o_f32[o_off + d0] = 0.0f;
    if (d1 < D) o_f32[o_off + d1] = 0.0f;
    return;
  }
  const float q0 = (d0 < D) ? mda_bf2f(qkvg[q_off + d0]) : 0.0f;
  const float q1 = (d1 < D) ? mda_bf2f(qkvg[q_off + d1]) : 0.0f;
  float m_run = -INFINITY;
  float l_run = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint32_t j = 0u; j < L; ++j) {
    if (!mda_pair_ok(seq_mask, pair_mask_2d, L, i, j)) continue;
    const uint64_t kv_off = (static_cast<uint64_t>(b) * L + j) * (4ULL * HD) + static_cast<uint64_t>(h) * D;
    float part = 0.0f;
    if (d0 < D) part = fmaf(q0, mda_bf2f(qkvg[kv_off + HD + d0]), part);
    if (d1 < D) part = fmaf(q1, mda_bf2f(qkvg[kv_off + HD + d1]), part);
    const float lg = fmaf(scale, mda_warp_sum(part), bias_hll ? mda_bf2f(bias_hll[b_row + j]) : 0.0f);
    if (!isfinite(lg)) continue;
    const float m_new = fmaxf(m_run, lg);
    const float alpha = isfinite(m_run) ? expf(m_run - m_new) : 0.0f;
    const float p = expf(lg - m_new);
    l_run = fmaf(l_run, alpha, p);
    m_run = m_new;
    acc0 = acc0 * alpha;
    acc1 = acc1 * alpha;
    if (d0 < D) acc0 = fmaf(p, mda_bf2f(qkvg[kv_off + 2ULL * HD + d0]), acc0);
    if (d1 < D) acc1 = fmaf(p, mda_bf2f(qkvg[kv_off + 2ULL * HD + d1]), acc1);
  }
  (void)mask_bias;
  const bool active = isfinite(m_run) && (l_run > 0.0f) && isfinite(l_run);
  if (lane == 0u) lse_f32[qrow] = active ? (m_run + logf(l_run)) : -INFINITY;
  const float inv_l = active ? (1.0f / l_run) : 0.0f;
  if (d0 < D) o_f32[o_off + d0] = active ? (acc0 * inv_l) : 0.0f;
  if (d1 < D) o_f32[o_off + d1] = active ? (acc1 * inv_l) : 0.0f;
}

__global__ void __launch_bounds__(128) mda_diff_attn_bwd_dq_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_hll,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_f32,
    const float* __restrict__ delta_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg,
    uint32_t B, uint32_t L, uint32_t H, uint32_t D, float scale) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total = static_cast<uint64_t>(B) * H * L;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (qrow >= total) return;
  const uint32_t i = static_cast<uint32_t>(qrow % L);
  const uint64_t bh = qrow / L;
  const uint32_t h = static_cast<uint32_t>(bh % H);
  const uint32_t b = static_cast<uint32_t>(bh / H);
  const uint32_t HD = H * D;
  const uint64_t q_off = (static_cast<uint64_t>(b) * L + i) * (4ULL * HD) + static_cast<uint64_t>(h) * D;
  const uint64_t o_off = (static_cast<uint64_t>(b) * L + i) * HD + static_cast<uint64_t>(h) * D;
  const uint64_t b_row = (static_cast<uint64_t>(h) * L + i) * L;
  const uint32_t d0 = lane;
  const uint32_t d1 = lane + 32u;
  const float lse_i = lse_f32[qrow];
  if ((seq_mask && seq_mask[i] == 0u) || !isfinite(lse_i)) {
    if (d0 < D) dqkvg[q_off + d0] = mda_f2bf(0.0f);
    if (d1 < D) dqkvg[q_off + d1] = mda_f2bf(0.0f);
    return;
  }
  const float q0 = (d0 < D) ? mda_bf2f(qkvg[q_off + d0]) : 0.0f;
  const float q1 = (d1 < D) ? mda_bf2f(qkvg[q_off + d1]) : 0.0f;
  const float do0 = (d0 < D) ? do_f32[o_off + d0] : 0.0f;
  const float do1 = (d1 < D) ? do_f32[o_off + d1] : 0.0f;
  const float di = delta_f32[qrow];
  float dq0 = 0.0f;
  float dq1 = 0.0f;
  for (uint32_t j = 0u; j < L; ++j) {
    if (!mda_pair_ok(seq_mask, pair_mask_2d, L, i, j)) continue;
    const uint64_t kv_off = (static_cast<uint64_t>(b) * L + j) * (4ULL * HD) + static_cast<uint64_t>(h) * D;
    const float k0 = (d0 < D) ? mda_bf2f(qkvg[kv_off + HD + d0]) : 0.0f;
    const float k1 = (d1 < D) ? mda_bf2f(qkvg[kv_off + HD + d1]) : 0.0f;
    const float v0 = (d0 < D) ? mda_bf2f(qkvg[kv_off + 2ULL * HD + d0]) : 0.0f;
    const float v1 = (d1 < D) ? mda_bf2f(qkvg[kv_off + 2ULL * HD + d1]) : 0.0f;
    const float lg = fmaf(scale, mda_warp_sum(fmaf(q0, k0, q1 * k1)),
                          bias_hll ? mda_bf2f(bias_hll[b_row + j]) : 0.0f);
    if (!isfinite(lg)) continue;
    const float p = expf(lg - lse_i);
    const float dp = mda_warp_sum(fmaf(do0, v0, do1 * v1));
    const float ds = scale * p * (dp - di);
    dq0 = fmaf(ds, k0, dq0);
    dq1 = fmaf(ds, k1, dq1);
  }
  if (d0 < D) dqkvg[q_off + d0] = mda_f2bf(dq0);
  if (d1 < D) dqkvg[q_off + d1] = mda_f2bf(dq1);
}

__global__ void __launch_bounds__(128) mda_diff_attn_bwd_dkv_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_hll,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_f32,
    const float* __restrict__ delta_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg,
    uint32_t B, uint32_t L, uint32_t H, uint32_t D, float scale) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total = static_cast<uint64_t>(B) * H * L;
  const uint64_t krow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (krow >= total) return;
  const uint32_t j = static_cast<uint32_t>(krow % L);
  const uint64_t bh = krow / L;
  const uint32_t h = static_cast<uint32_t>(bh % H);
  const uint32_t b = static_cast<uint32_t>(bh / H);
  const uint32_t HD = H * D;
  const uint64_t kv_off = (static_cast<uint64_t>(b) * L + j) * (4ULL * HD) + static_cast<uint64_t>(h) * D;
  const uint32_t d0 = lane;
  const uint32_t d1 = lane + 32u;
  if (seq_mask && seq_mask[j] == 0u) {
    if (d0 < D) {
      dqkvg[kv_off + HD + d0] = mda_f2bf(0.0f);
      dqkvg[kv_off + 2ULL * HD + d0] = mda_f2bf(0.0f);
    }
    if (d1 < D) {
      dqkvg[kv_off + HD + d1] = mda_f2bf(0.0f);
      dqkvg[kv_off + 2ULL * HD + d1] = mda_f2bf(0.0f);
    }
    return;
  }
  const float k0 = (d0 < D) ? mda_bf2f(qkvg[kv_off + HD + d0]) : 0.0f;
  const float k1 = (d1 < D) ? mda_bf2f(qkvg[kv_off + HD + d1]) : 0.0f;
  const float v0 = (d0 < D) ? mda_bf2f(qkvg[kv_off + 2ULL * HD + d0]) : 0.0f;
  const float v1 = (d1 < D) ? mda_bf2f(qkvg[kv_off + 2ULL * HD + d1]) : 0.0f;
  float dk0 = 0.0f, dk1 = 0.0f, dv0 = 0.0f, dv1 = 0.0f;
  for (uint32_t i = 0u; i < L; ++i) {
    if (!mda_pair_ok(seq_mask, pair_mask_2d, L, i, j)) continue;
    const uint64_t qr = (static_cast<uint64_t>(b) * H + h) * L + i;
    const float lse_i = lse_f32[qr];
    if (!isfinite(lse_i)) continue;
    const uint64_t q_off = (static_cast<uint64_t>(b) * L + i) * (4ULL * HD) + static_cast<uint64_t>(h) * D;
    const uint64_t o_off = (static_cast<uint64_t>(b) * L + i) * HD + static_cast<uint64_t>(h) * D;
    const float q0 = (d0 < D) ? mda_bf2f(qkvg[q_off + d0]) : 0.0f;
    const float q1 = (d1 < D) ? mda_bf2f(qkvg[q_off + d1]) : 0.0f;
    const float do0 = (d0 < D) ? do_f32[o_off + d0] : 0.0f;
    const float do1 = (d1 < D) ? do_f32[o_off + d1] : 0.0f;
    const float bval = bias_hll ? mda_bf2f(bias_hll[(static_cast<uint64_t>(h) * L + i) * L + j]) : 0.0f;
    const float lg = fmaf(scale, mda_warp_sum(fmaf(q0, k0, q1 * k1)), bval);
    if (!isfinite(lg)) continue;
    const float p = expf(lg - lse_i);
    const float dp = mda_warp_sum(fmaf(do0, v0, do1 * v1));
    const float ds = scale * p * (dp - delta_f32[qr]);
    dk0 = fmaf(ds, q0, dk0);
    dk1 = fmaf(ds, q1, dk1);
    dv0 = fmaf(p, do0, dv0);
    dv1 = fmaf(p, do1, dv1);
  }
  if (d0 < D) {
    dqkvg[kv_off + HD + d0] = mda_f2bf(dk0);
    dqkvg[kv_off + 2ULL * HD + d0] = mda_f2bf(dv0);
  }
  if (d1 < D) {
    dqkvg[kv_off + HD + d1] = mda_f2bf(dk1);
    dqkvg[kv_off + 2ULL * HD + d1] = mda_f2bf(dv1);
  }
}

__global__ void __launch_bounds__(128) mda_diff_attn_bwd_db_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_hll,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_f32,
    const float* __restrict__ delta_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ db_hll,
    uint32_t B, uint32_t L, uint32_t H, uint32_t D, float scale) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = static_cast<uint64_t>(H) * L2;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (idx >= total) return;
  const uint32_t h = static_cast<uint32_t>(idx / L2);
  const uint64_t ij = idx - static_cast<uint64_t>(h) * L2;
  const uint32_t i = static_cast<uint32_t>(ij / L);
  const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
  if (!mda_pair_ok(seq_mask, pair_mask_2d, L, i, j)) {
    if (lane == 0u) db_hll[idx] = mda_f2bf(0.0f);
    return;
  }
  const uint32_t HD = H * D;
  const uint32_t d0 = lane;
  const uint32_t d1 = lane + 32u;
  const float bval = bias_hll ? mda_bf2f(bias_hll[idx]) : 0.0f;
  float db_acc = 0.0f;
  for (uint32_t b = 0u; b < B; ++b) {
    const uint64_t qr = (static_cast<uint64_t>(b) * H + h) * L + i;
    const float lse_i = lse_f32[qr];
    if (!isfinite(lse_i)) continue;
    const uint64_t q_off = (static_cast<uint64_t>(b) * L + i) * (4ULL * HD) + static_cast<uint64_t>(h) * D;
    const uint64_t kv_off = (static_cast<uint64_t>(b) * L + j) * (4ULL * HD) + static_cast<uint64_t>(h) * D;
    const uint64_t o_off = (static_cast<uint64_t>(b) * L + i) * HD + static_cast<uint64_t>(h) * D;
    const float q0 = (d0 < D) ? mda_bf2f(qkvg[q_off + d0]) : 0.0f;
    const float q1 = (d1 < D) ? mda_bf2f(qkvg[q_off + d1]) : 0.0f;
    const float k0 = (d0 < D) ? mda_bf2f(qkvg[kv_off + HD + d0]) : 0.0f;
    const float k1 = (d1 < D) ? mda_bf2f(qkvg[kv_off + HD + d1]) : 0.0f;
    const float v0 = (d0 < D) ? mda_bf2f(qkvg[kv_off + 2ULL * HD + d0]) : 0.0f;
    const float v1 = (d1 < D) ? mda_bf2f(qkvg[kv_off + 2ULL * HD + d1]) : 0.0f;
    const float do0 = (d0 < D) ? do_f32[o_off + d0] : 0.0f;
    const float do1 = (d1 < D) ? do_f32[o_off + d1] : 0.0f;
    const float lg = fmaf(scale, mda_warp_sum(fmaf(q0, k0, q1 * k1)), bval);
    if (!isfinite(lg)) continue;
    const float p = expf(lg - lse_i);
    const float dp = mda_warp_sum(fmaf(do0, v0, do1 * v1));
    db_acc = fmaf(p, dp - delta_f32[qr], db_acc);
  }
  if (lane == 0u) db_hll[idx] = mda_f2bf(db_acc);
}

// =============================================================================
// OPM tiled 32x256 VJP kernels (zero [L, L, 1024] materialization, zero atomics)
// =============================================================================

__global__ void __launch_bounds__(256) mda_opm_denom_kernel(
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const float* __restrict__ seq_weights,
    float* __restrict__ denom_out,
    uint32_t L, uint32_t N_msa, float eps_denom) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < L2; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t i = static_cast<uint32_t>(idx / L);
    const uint32_t j = static_cast<uint32_t>(idx - static_cast<uint64_t>(i) * L);
    if (!mda_pair_ok(seq_mask, pair_mask_2d, L, i, j)) {
      denom_out[idx] = eps_denom;
      continue;
    }
    float acc = 0.0f;
    for (uint32_t s = 0u; s < N_msa; ++s) {
      const float mi = msa_mask ? (msa_mask[static_cast<uint64_t>(s) * L + i] ? 1.0f : 0.0f) : 1.0f;
      const float mj = msa_mask ? (msa_mask[static_cast<uint64_t>(s) * L + j] ? 1.0f : 0.0f) : 1.0f;
      const float ws = seq_weights ? seq_weights[s] : 1.0f;
      acc = fmaf(ws * mi, mj, acc);
    }
    denom_out[idx] = eps_denom + acc;
  }
}

__global__ void __launch_bounds__(256) mda_opm_scale_dz_tile_kernel(
    const bf* __restrict__ dz_out,
    const float* __restrict__ denom,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dz_tile_out,
    uint32_t L, uint32_t C_z, uint32_t i0, uint32_t ti, uint32_t j0, uint32_t tj,
    uint8_t bias_after_mean) {
  const uint64_t total = static_cast<uint64_t>(ti) * tj * C_z;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t p = idx / C_z;
    const uint32_t c = static_cast<uint32_t>(idx - p * C_z);
    const uint32_t il = static_cast<uint32_t>(p / tj);
    const uint32_t jl = static_cast<uint32_t>(p - static_cast<uint64_t>(il) * tj);
    const uint32_t i = i0 + il;
    const uint32_t j = j0 + jl;
    if (!mda_pair_ok(seq_mask, pair_mask_2d, L, i, j)) {
      dz_tile_out[idx] = mda_f2bf(0.0f);
      continue;
    }
    const uint64_t gij = static_cast<uint64_t>(i) * L + j;
    const float dzv = mda_bf2f(dz_out[gij * C_z + c]);
    // Both bias_after_mean==1 and ==0 divide dZ by denom[i,j] wrt P[i,j,cl,cr].
    (void)bias_after_mean;
    dz_tile_out[idx] = mda_f2bf(dzv / denom[gij]);
  }
}

__global__ void __launch_bounds__(256) mda_opm_apply_lr_mask_kernel(
    bf* l_proj, bf* r_proj, const float* __restrict__ b_l, const float* __restrict__ b_r,
    const uint8_t* __restrict__ seq_mask, const uint8_t* __restrict__ msa_mask,
    uint32_t N_msa, uint32_t L, uint32_t C_opm) {
  const uint64_t total = static_cast<uint64_t>(N_msa) * L * C_opm;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t si = idx / C_opm;
    const uint32_t c = static_cast<uint32_t>(idx - si * C_opm);
    const uint32_t i = static_cast<uint32_t>(si % L);
    const bool ok = (!seq_mask || seq_mask[i] != 0u) && (!msa_mask || msa_mask[si] != 0u);
    if (!ok) {
      l_proj[idx] = mda_f2bf(0.0f);
      r_proj[idx] = mda_f2bf(0.0f);
    } else {
      l_proj[idx] = mda_f2bf(mda_bf2f(l_proj[idx]) + (b_l ? b_l[c] : 0.0f));
      r_proj[idx] = mda_f2bf(mda_bf2f(r_proj[idx]) + (b_r ? b_r[c] : 0.0f));
    }
  }
}

// Deterministic tile accumulation into dL_f32[S, L, C_opm] and dR_f32[S, L, C_opm].
// Owner thread per (s, i, cl) (and (s, j, cr)) -> ZERO atomics, ascending inner sums!
__global__ void __launch_bounds__(256) mda_opm_tile_dl_kernel(
    const bf* __restrict__ dP_tile,     // [ti*tj, C_opm*C_opm]
    const bf* __restrict__ r_proj,      // [S, L, C_opm]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const float* __restrict__ seq_weights,
    float* __restrict__ dL_f32,         // [S, L, C_opm]
    uint32_t N_msa, uint32_t L, uint32_t C_opm,
    uint32_t i0, uint32_t ti, uint32_t j0, uint32_t tj) {
  const uint64_t total = static_cast<uint64_t>(N_msa) * ti * C_opm;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t cl = static_cast<uint32_t>(idx % C_opm);
    const uint64_t sil = idx / C_opm;
    const uint32_t il = static_cast<uint32_t>(sil % ti);
    const uint32_t s = static_cast<uint32_t>(sil / ti);
    const uint32_t i = i0 + il;
    if ((seq_mask && seq_mask[i] == 0u) || (msa_mask && msa_mask[static_cast<uint64_t>(s) * L + i] == 0u)) {
      continue;
    }
    const float ws = seq_weights ? seq_weights[s] : 1.0f;
    float acc = 0.0f;
    for (uint32_t jl = 0u; jl < tj; ++jl) {
      const uint32_t j = j0 + jl;
      if (!mda_pair_ok(seq_mask, pair_mask_2d, L, i, j)) continue;
      if (msa_mask && msa_mask[static_cast<uint64_t>(s) * L + j] == 0u) continue;
      const bf* dp_row = dP_tile + ((static_cast<uint64_t>(il) * tj + jl) * C_opm + cl) * C_opm;
      const bf* r_row = r_proj + (static_cast<uint64_t>(s) * L + j) * C_opm;
      float dot = 0.0f;
      for (uint32_t cr = 0u; cr < C_opm; ++cr) {
        dot = fmaf(mda_bf2f(dp_row[cr]), mda_bf2f(r_row[cr]), dot);
      }
      acc = fmaf(ws, dot, acc);
    }
    dL_f32[(static_cast<uint64_t>(s) * L + i) * C_opm + cl] += acc;
  }
}

__global__ void __launch_bounds__(256) mda_opm_tile_dr_kernel(
    const bf* __restrict__ dP_tile,     // [ti*tj, C_opm*C_opm]
    const bf* __restrict__ l_proj,      // [S, L, C_opm]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const float* __restrict__ seq_weights,
    float* __restrict__ dR_f32,         // [S, L, C_opm]
    uint32_t N_msa, uint32_t L, uint32_t C_opm,
    uint32_t i0, uint32_t ti, uint32_t j0, uint32_t tj) {
  const uint64_t total = static_cast<uint64_t>(N_msa) * tj * C_opm;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t cr = static_cast<uint32_t>(idx % C_opm);
    const uint64_t sjl = idx / C_opm;
    const uint32_t jl = static_cast<uint32_t>(sjl % tj);
    const uint32_t s = static_cast<uint32_t>(sjl / tj);
    const uint32_t j = j0 + jl;
    if ((seq_mask && seq_mask[j] == 0u) || (msa_mask && msa_mask[static_cast<uint64_t>(s) * L + j] == 0u)) {
      continue;
    }
    const float ws = seq_weights ? seq_weights[s] : 1.0f;
    float acc = 0.0f;
    for (uint32_t il = 0u; il < ti; ++il) {
      const uint32_t i = i0 + il;
      if (!mda_pair_ok(seq_mask, pair_mask_2d, L, i, j)) continue;
      if (msa_mask && msa_mask[static_cast<uint64_t>(s) * L + i] == 0u) continue;
      const bf* dp_mat = dP_tile + (static_cast<uint64_t>(il) * tj + jl) * (static_cast<uint64_t>(C_opm) * C_opm);
      const bf* l_row = l_proj + (static_cast<uint64_t>(s) * L + i) * C_opm;
      float dot = 0.0f;
      for (uint32_t cl = 0u; cl < C_opm; ++cl) {
        dot = fmaf(mda_bf2f(dp_mat[static_cast<uint64_t>(cl) * C_opm + cr]), mda_bf2f(l_row[cl]), dot);
      }
      acc = fmaf(ws, dot, acc);
    }
    dR_f32[(static_cast<uint64_t>(s) * L + j) * C_opm + cr] += acc;
  }
}

__global__ void __launch_bounds__(256) mda_cast_f32_to_bf16_kernel(
    const float* __restrict__ src, bf* __restrict__ dst, uint64_t n) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < n; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dst[i] = mda_f2bf(src[i]);
  }
}

__global__ void __launch_bounds__(256) mda_zero_invalid_pair_bf16_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst,
    const uint8_t* __restrict__ seq_mask, const uint8_t* __restrict__ pair_mask_2d,
    uint32_t L, uint32_t C_z, uint8_t preserve_invalid) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = L2 * C_z;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t ij = idx / C_z;
    const uint32_t i = static_cast<uint32_t>(ij / L);
    const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
    if (!preserve_invalid && !mda_pair_ok(seq_mask, pair_mask_2d, L, i, j)) {
      dst[idx] = mda_f2bf(0.0f);
    } else {
      dst[idx] = src[idx];
    }
  }
}

// =============================================================================
// Matrix-free PWA VJP kernels (zero [S, H, L, L] materialization, zero atomics)
// =============================================================================

__global__ void __launch_bounds__(256) mda_pwa_row_softmax_kernel(
    const bf* __restrict__ bias_hll,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    float* __restrict__ p_out,   // [H_m, L, L]
    uint32_t L, uint32_t H_m, float mask_bias) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t rows = static_cast<uint64_t>(H_m) * L;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 8ULL;
  for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * 8ULL + wid;
       r < rows; r += stride) {
    const uint32_t h = static_cast<uint32_t>(r / L);
    const uint32_t i = static_cast<uint32_t>(r - static_cast<uint64_t>(h) * L);
    const uint64_t off = r * L;
    if (seq_mask && seq_mask[i] == 0u) {
      for (uint32_t j = lane; j < L; j += 32u) p_out[off + j] = 0.0f;
      continue;
    }
    float m = -INFINITY;
    for (uint32_t j = lane; j < L; j += 32u) {
      const bool ok = mda_pair_ok(seq_mask, pair_mask_2d, L, i, j);
      const float lg = ok ? mda_bf2f(bias_hll[off + j]) : mask_bias;
      if (ok && isfinite(lg)) m = fmaxf(m, lg);
    }
    m = mda_warp_max(m);
    if (!isfinite(m)) {
      for (uint32_t j = lane; j < L; j += 32u) p_out[off + j] = 0.0f;
      continue;
    }
    float sum = 0.0f;
    for (uint32_t j = lane; j < L; j += 32u) {
      const bool ok = mda_pair_ok(seq_mask, pair_mask_2d, L, i, j);
      const float lg = ok ? mda_bf2f(bias_hll[off + j]) : -INFINITY;
      const float e = (ok && isfinite(lg)) ? expf(lg - m) : 0.0f;
      p_out[off + j] = e;
      sum += e;
    }
    sum = mda_warp_sum(sum);
    const float inv = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
    for (uint32_t j = lane; j < L; j += 32u) p_out[off + j] *= inv;
  }
}

__global__ void __launch_bounds__(256) mda_pwa_gate_bwd_kernel(
    const float* __restrict__ p_hll,
    const bf* __restrict__ vg,     // [S, L, 2*HD]
    const bf* __restrict__ dy_in,  // [S, L, HD]
    bf* __restrict__ do_out,       // [S, L, HD]
    bf* __restrict__ dvg_out,      // [S, L, 2*HD] (writes G half)
    uint32_t S, uint32_t L, uint32_t H_m, uint32_t D_m) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total = static_cast<uint64_t>(S) * L * H_m;
  const uint32_t HD = H_m * D_m;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 8ULL;
  for (uint64_t item = static_cast<uint64_t>(blockIdx.x) * 8ULL + wid;
       item < total; item += stride) {
    const uint32_t h = static_cast<uint32_t>(item % H_m);
    const uint64_t si = item / H_m;
    const uint32_t i = static_cast<uint32_t>(si % L);
    const uint32_t s = static_cast<uint32_t>(si / L);
    const float* p_row = p_hll + (static_cast<uint64_t>(h) * L + i) * L;
    const uint64_t o_base = si * HD + static_cast<uint64_t>(h) * D_m;
    const uint64_t vg_base = si * (2ULL * HD) + static_cast<uint64_t>(h) * D_m;
    for (uint32_t d = lane; d < D_m; d += 32u) {
      float ov = 0.0f;
      for (uint32_t j = 0u; j < L; ++j) {
        const float pv = p_row[j];
        if (pv == 0.0f) continue;
        const uint64_t vj = (static_cast<uint64_t>(s) * L + j) * (2ULL * HD) + static_cast<uint64_t>(h) * D_m + d;
        ov = fmaf(pv, mda_bf2f(vg[vj]), ov);
      }
      const float dyv = mda_bf2f(dy_in[o_base + d]);
      const float gv = mda_sig(mda_bf2f(vg[vg_base + HD + d]));
      do_out[o_base + d] = mda_f2bf(dyv * gv);
      dvg_out[vg_base + HD + d] = mda_f2bf(dyv * ov * gv * (1.0f - gv));
    }
  }
}

// Fixed ascending s=0..S-1 accumulation of dP[h, i, j] = sum_s dot(dO[s,i,h], V[s,j,h]).
__global__ void __launch_bounds__(256) mda_pwa_dp_kernel(
    const bf* __restrict__ do_in,  // [S, L, HD]
    const bf* __restrict__ vg,     // [S, L, 2*HD]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    float* __restrict__ dp_hll,    // [H_m, L, L]
    uint32_t S, uint32_t L, uint32_t H_m, uint32_t D_m) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = static_cast<uint64_t>(H_m) * L2;
  const uint32_t HD = H_m * D_m;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t h = static_cast<uint32_t>(idx / L2);
    const uint64_t ij = idx - static_cast<uint64_t>(h) * L2;
    const uint32_t i = static_cast<uint32_t>(ij / L);
    const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
    if (!mda_pair_ok(seq_mask, pair_mask_2d, L, i, j)) {
      dp_hll[idx] = 0.0f;
      continue;
    }
    float acc = 0.0f;
    for (uint32_t s = 0u; s < S; ++s) {
      const uint64_t oi = (static_cast<uint64_t>(s) * L + i) * HD + static_cast<uint64_t>(h) * D_m;
      const uint64_t vj = (static_cast<uint64_t>(s) * L + j) * (2ULL * HD) + static_cast<uint64_t>(h) * D_m;
      for (uint32_t d = 0u; d < D_m; ++d) {
        acc = fmaf(mda_bf2f(do_in[oi + d]), mda_bf2f(vg[vj + d]), acc);
      }
    }
    dp_hll[idx] = acc;
  }
}

__global__ void __launch_bounds__(256) mda_pwa_softmax_bwd_kernel(
    const float* __restrict__ p_hll,
    const float* __restrict__ dp_hll,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ db_hll,
    uint32_t L, uint32_t H_m) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t rows = static_cast<uint64_t>(H_m) * L;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 8ULL;
  for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * 8ULL + wid;
       r < rows; r += stride) {
    const uint32_t h = static_cast<uint32_t>(r / L);
    const uint32_t i = static_cast<uint32_t>(r - static_cast<uint64_t>(h) * L);
    const uint64_t off = r * L;
    if (seq_mask && seq_mask[i] == 0u) {
      for (uint32_t j = lane; j < L; j += 32u) db_hll[off + j] = mda_f2bf(0.0f);
      continue;
    }
    float dot = 0.0f;
    for (uint32_t j = lane; j < L; j += 32u) {
      dot = fmaf(p_hll[off + j], dp_hll[off + j], dot);
    }
    dot = mda_warp_sum(dot);
    for (uint32_t j = lane; j < L; j += 32u) {
      if (!mda_pair_ok(seq_mask, pair_mask_2d, L, i, j)) {
        db_hll[off + j] = mda_f2bf(0.0f);
      } else {
        db_hll[off + j] = mda_f2bf(p_hll[off + j] * (dp_hll[off + j] - dot));
      }
    }
  }
}

__global__ void __launch_bounds__(256) mda_pwa_dv_kernel(
    const float* __restrict__ p_hll,
    const bf* __restrict__ do_in,  // [S, L, HD]
    bf* __restrict__ dvg_out,      // [S, L, 2*HD] (writes V half)
    uint32_t S, uint32_t L, uint32_t H_m, uint32_t D_m) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total = static_cast<uint64_t>(S) * L * H_m;
  const uint32_t HD = H_m * D_m;
  const uint64_t p_h_stride = static_cast<uint64_t>(L) * L;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 8ULL;
  for (uint64_t item = static_cast<uint64_t>(blockIdx.x) * 8ULL + wid;
       item < total; item += stride) {
    const uint32_t h = static_cast<uint32_t>(item % H_m);
    const uint64_t sj = item / H_m;
    const uint32_t j = static_cast<uint32_t>(sj % L);
    const uint32_t s = static_cast<uint32_t>(sj / L);
    const uint64_t v_base = sj * (2ULL * HD) + static_cast<uint64_t>(h) * D_m;
    const uint64_t p_h = static_cast<uint64_t>(h) * p_h_stride;
    for (uint32_t d = lane; d < D_m; d += 32u) {
      float acc = 0.0f;
      for (uint32_t i = 0u; i < L; ++i) {
        const float pv = p_hll[p_h + static_cast<uint64_t>(i) * L + j];
        if (pv == 0.0f) continue;
        const uint64_t oi = (static_cast<uint64_t>(s) * L + i) * HD + static_cast<uint64_t>(h) * D_m + d;
        acc = fmaf(pv, mda_bf2f(do_in[oi]), acc);
      }
      dvg_out[v_base + d] = mda_f2bf(acc);
    }
  }
}

// =============================================================================
// AtomWindowAttn 32x128 local window fwd / query-owned dQ+dBias / key-owned dK+dV
// =============================================================================

__device__ __forceinline__ int32_t mda_aw_k_start(
    uint32_t w, uint32_t n_atoms, uint8_t clamp_k, const int32_t* k_win_start) {
  if (k_win_start) return k_win_start[w];
  int32_t s = static_cast<int32_t>(w * 32u) - 48;
  if (clamp_k) {
    const int32_t mx = (n_atoms > 128u) ? static_cast<int32_t>(n_atoms - 128u) : 0;
    if (s < 0) s = 0;
    if (s > mx) s = mx;
  }
  return s;
}

__global__ void __launch_bounds__(128) mda_aw_attn_fwd_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_whqk,  // [W, H, 32, 128]
    const int32_t* __restrict__ q_win_start,
    const int32_t* __restrict__ k_win_start,
    const uint8_t* __restrict__ atom_mask,
    float* __restrict__ o_f32,         // [B, N_atoms, H*D]
    float* __restrict__ lse_f32,       // [B, H, N_atoms]
    uint32_t B, uint32_t N_atoms, uint32_t W, uint32_t H, uint32_t D,
    uint8_t clamp_k, uint8_t zero_invalid_q, uint64_t mask_batch_stride, float scale) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total = static_cast<uint64_t>(B) * H * W * 32ULL;
  const uint64_t item = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (item >= total) return;
  const uint32_t q_loc = static_cast<uint32_t>(item & 31u);
  const uint64_t bhw = item >> 5;
  const uint32_t w = static_cast<uint32_t>(bhw % W);
  const uint64_t bh = bhw / W;
  const uint32_t h = static_cast<uint32_t>(bh % H);
  const uint32_t b = static_cast<uint32_t>(bh / H);
  const int32_t qs = q_win_start ? q_win_start[w] : static_cast<int32_t>(w * 32u);
  const int32_t qi = qs + static_cast<int32_t>(q_loc);
  if (qi < 0 || static_cast<uint32_t>(qi) >= N_atoms) return;
  const uint32_t q = static_cast<uint32_t>(qi);
  const uint32_t HD = H * D;
  const uint64_t o_off = (static_cast<uint64_t>(b) * N_atoms + q) * HD + static_cast<uint64_t>(h) * D;
  const uint64_t lse_off = (static_cast<uint64_t>(b) * H + h) * N_atoms + q;
  const uint32_t d0 = lane;
  const uint32_t d1 = lane + 32u;

  if (zero_invalid_q && !mda_atom_ok(atom_mask, b, q, N_atoms, mask_batch_stride)) {
    if (lane == 0u) lse_f32[lse_off] = -INFINITY;
    if (d0 < D) o_f32[o_off + d0] = 0.0f;
    if (d1 < D) o_f32[o_off + d1] = 0.0f;
    return;
  }

  const uint64_t q_off = (static_cast<uint64_t>(b) * N_atoms + q) * (4ULL * HD) + static_cast<uint64_t>(h) * D;
  const float q0 = (d0 < D) ? mda_bf2f(qkvg[q_off + d0]) : 0.0f;
  const float q1 = (d1 < D) ? mda_bf2f(qkvg[q_off + d1]) : 0.0f;
  const int32_t ks = mda_aw_k_start(w, N_atoms, clamp_k, k_win_start);
  const uint64_t b_row = (((static_cast<uint64_t>(w) * H + h) * 32ULL) + q_loc) * 128ULL;

  float m_run = -INFINITY;
  float l_run = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t kl = 0u; kl < 128u; ++kl) {
    const int32_t ki = ks + static_cast<int32_t>(kl);
    if (ki < 0 || !mda_atom_ok(atom_mask, b, static_cast<uint32_t>(ki), N_atoms, mask_batch_stride)) {
      continue;
    }
    const uint64_t kv_off = (static_cast<uint64_t>(b) * N_atoms + static_cast<uint32_t>(ki)) * (4ULL * HD) +
                            static_cast<uint64_t>(h) * D;
    float part = 0.0f;
    if (d0 < D) part = fmaf(q0, mda_bf2f(qkvg[kv_off + HD + d0]), part);
    if (d1 < D) part = fmaf(q1, mda_bf2f(qkvg[kv_off + HD + d1]), part);
    const float bv = bias_whqk ? mda_bf2f(bias_whqk[b_row + kl]) : 0.0f;
    const float lg = fmaf(scale, mda_warp_sum(part), bv);
    if (!isfinite(lg)) continue;
    const float m_new = fmaxf(m_run, lg);
    const float alpha = isfinite(m_run) ? expf(m_run - m_new) : 0.0f;
    const float p = expf(lg - m_new);
    l_run = fmaf(l_run, alpha, p);
    m_run = m_new;
    acc0 *= alpha;
    acc1 *= alpha;
    if (d0 < D) acc0 = fmaf(p, mda_bf2f(qkvg[kv_off + 2ULL * HD + d0]), acc0);
    if (d1 < D) acc1 = fmaf(p, mda_bf2f(qkvg[kv_off + 2ULL * HD + d1]), acc1);
  }
  const bool active = isfinite(m_run) && (l_run > 0.0f) && isfinite(l_run);
  if (lane == 0u) lse_f32[lse_off] = active ? (m_run + logf(l_run)) : -INFINITY;
  const float inv_l = active ? (1.0f / l_run) : 0.0f;
  if (d0 < D) o_f32[o_off + d0] = active ? (acc0 * inv_l) : 0.0f;
  if (d1 < D) o_f32[o_off + d1] = active ? (acc1 * inv_l) : 0.0f;
}

// Query-owned dQ + deterministic ascending-B dBias (1 warp per (w, h, q_loc)).
__global__ void __launch_bounds__(128) mda_aw_bwd_dq_db_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_whqk,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_f32,
    const float* __restrict__ delta_f32,
    const int32_t* __restrict__ q_win_start,
    const int32_t* __restrict__ k_win_start,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ dqkvg,
    bf* __restrict__ dbias_whqk,
    uint32_t B, uint32_t N_atoms, uint32_t W, uint32_t H, uint32_t D,
    uint8_t clamp_k, uint8_t zero_invalid_q, uint64_t mask_batch_stride, float scale) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total = static_cast<uint64_t>(W) * H * 32ULL;
  const uint64_t item = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (item >= total) return;
  const uint32_t q_loc = static_cast<uint32_t>(item & 31u);
  const uint64_t wh = item >> 5;
  const uint32_t h = static_cast<uint32_t>(wh % H);
  const uint32_t w = static_cast<uint32_t>(wh / H);
  const uint64_t b_row = (((static_cast<uint64_t>(w) * H + h) * 32ULL) + q_loc) * 128ULL;
  const int32_t qs = q_win_start ? q_win_start[w] : static_cast<int32_t>(w * 32u);
  const int32_t qi = qs + static_cast<int32_t>(q_loc);
  const int32_t ks = mda_aw_k_start(w, N_atoms, clamp_k, k_win_start);
  if (qi < 0 || static_cast<uint32_t>(qi) >= N_atoms) {
    if (dbias_whqk) {
      for (uint32_t kl = lane; kl < 128u; kl += 32u) dbias_whqk[b_row + kl] = mda_f2bf(0.0f);
    }
    return;
  }
  const uint32_t q = static_cast<uint32_t>(qi);
  const uint32_t HD = H * D;
  const uint32_t d0 = lane;
  const uint32_t d1 = lane + 32u;

  // Stage dBias[128] in SMEM (4 warps x 128 floats = 2 KiB, zero runtime-indexed reg arrays!).
  __shared__ float s_db[4][128];
  for (uint32_t kl = lane; kl < 128u; kl += 32u) s_db[wid][kl] = 0.0f;
  __syncwarp();

  for (uint32_t b = 0u; b < B; ++b) {
    const uint64_t q_off = (static_cast<uint64_t>(b) * N_atoms + q) * (4ULL * HD) + static_cast<uint64_t>(h) * D;
    const uint64_t o_off = (static_cast<uint64_t>(b) * N_atoms + q) * HD + static_cast<uint64_t>(h) * D;
    const uint64_t lse_off = (static_cast<uint64_t>(b) * H + h) * N_atoms + q;
    const float lse_i = lse_f32[lse_off];
    if ((zero_invalid_q && !mda_atom_ok(atom_mask, b, q, N_atoms, mask_batch_stride)) ||
        !isfinite(lse_i)) {
      if (d0 < D) dqkvg[q_off + d0] = mda_f2bf(0.0f);
      if (d1 < D) dqkvg[q_off + d1] = mda_f2bf(0.0f);
      continue;
    }
    const float q0 = (d0 < D) ? mda_bf2f(qkvg[q_off + d0]) : 0.0f;
    const float q1 = (d1 < D) ? mda_bf2f(qkvg[q_off + d1]) : 0.0f;
    const float do0 = (d0 < D) ? do_f32[o_off + d0] : 0.0f;
    const float do1 = (d1 < D) ? do_f32[o_off + d1] : 0.0f;
    const float di = delta_f32[lse_off];
    float dq0 = 0.0f, dq1 = 0.0f;
    for (uint32_t kl = 0u; kl < 128u; ++kl) {
      const int32_t ki = ks + static_cast<int32_t>(kl);
      if (ki < 0 || !mda_atom_ok(atom_mask, b, static_cast<uint32_t>(ki), N_atoms, mask_batch_stride)) {
        continue;
      }
      const uint64_t kv_off = (static_cast<uint64_t>(b) * N_atoms + static_cast<uint32_t>(ki)) * (4ULL * HD) +
                              static_cast<uint64_t>(h) * D;
      const float k0 = (d0 < D) ? mda_bf2f(qkvg[kv_off + HD + d0]) : 0.0f;
      const float k1 = (d1 < D) ? mda_bf2f(qkvg[kv_off + HD + d1]) : 0.0f;
      const float v0 = (d0 < D) ? mda_bf2f(qkvg[kv_off + 2ULL * HD + d0]) : 0.0f;
      const float v1 = (d1 < D) ? mda_bf2f(qkvg[kv_off + 2ULL * HD + d1]) : 0.0f;
      const float bv = bias_whqk ? mda_bf2f(bias_whqk[b_row + kl]) : 0.0f;
      const float lg = fmaf(scale, mda_warp_sum(fmaf(q0, k0, q1 * k1)), bv);
      if (!isfinite(lg)) continue;
      const float p = expf(lg - lse_i);
      const float dp = mda_warp_sum(fmaf(do0, v0, do1 * v1));
      const float dbv = p * (dp - di);
      if (lane == 0u) s_db[wid][kl] += dbv;
      const float ds = scale * dbv;
      dq0 = fmaf(ds, k0, dq0);
      dq1 = fmaf(ds, k1, dq1);
    }
    if (d0 < D) dqkvg[q_off + d0] = mda_f2bf(dq0);
    if (d1 < D) dqkvg[q_off + d1] = mda_f2bf(dq1);
  }
  __syncwarp();
  if (dbias_whqk) {
    for (uint32_t kl = lane; kl < 128u; kl += 32u) dbias_whqk[b_row + kl] = mda_f2bf(s_db[wid][kl]);
  }
}

// Key-owned ascending-order dK/dV (handles clamped & custom k_window_start cleanly, zero atomics).
__global__ void __launch_bounds__(128) mda_aw_bwd_dkv_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ bias_whqk,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_f32,
    const float* __restrict__ delta_f32,
    const int32_t* __restrict__ q_win_start,
    const int32_t* __restrict__ k_win_start,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ dqkvg,
    uint32_t B, uint32_t N_atoms, uint32_t W, uint32_t H, uint32_t D,
    uint8_t clamp_k, uint8_t zero_invalid_q, uint64_t mask_batch_stride, float scale) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total = static_cast<uint64_t>(B) * H * N_atoms;
  const uint64_t item = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (item >= total) return;
  const uint32_t k = static_cast<uint32_t>(item % N_atoms);
  const uint64_t bh = item / N_atoms;
  const uint32_t h = static_cast<uint32_t>(bh % H);
  const uint32_t b = static_cast<uint32_t>(bh / H);
  const uint32_t HD = H * D;
  const uint64_t kv_off = (static_cast<uint64_t>(b) * N_atoms + k) * (4ULL * HD) + static_cast<uint64_t>(h) * D;
  const uint32_t d0 = lane;
  const uint32_t d1 = lane + 32u;
  if (!mda_atom_ok(atom_mask, b, k, N_atoms, mask_batch_stride)) {
    if (d0 < D) {
      dqkvg[kv_off + HD + d0] = mda_f2bf(0.0f);
      dqkvg[kv_off + 2ULL * HD + d0] = mda_f2bf(0.0f);
    }
    if (d1 < D) {
      dqkvg[kv_off + HD + d1] = mda_f2bf(0.0f);
      dqkvg[kv_off + 2ULL * HD + d1] = mda_f2bf(0.0f);
    }
    return;
  }
  const float k0 = (d0 < D) ? mda_bf2f(qkvg[kv_off + HD + d0]) : 0.0f;
  const float k1 = (d1 < D) ? mda_bf2f(qkvg[kv_off + HD + d1]) : 0.0f;
  const float v0 = (d0 < D) ? mda_bf2f(qkvg[kv_off + 2ULL * HD + d0]) : 0.0f;
  const float v1 = (d1 < D) ? mda_bf2f(qkvg[kv_off + 2ULL * HD + d1]) : 0.0f;
  float dk0 = 0.0f, dk1 = 0.0f, dv0 = 0.0f, dv1 = 0.0f;

  for (uint32_t w = 0u; w < W; ++w) {
    const int32_t ks = mda_aw_k_start(w, N_atoms, clamp_k, k_win_start);
    const int32_t kl = static_cast<int32_t>(k) - ks;
    if (kl < 0 || kl >= 128) continue;
    const int32_t qs = q_win_start ? q_win_start[w] : static_cast<int32_t>(w * 32u);
    const uint64_t b_w = (static_cast<uint64_t>(w) * H + h) * 32ULL;
    for (uint32_t q_loc = 0u; q_loc < 32u; ++q_loc) {
      const int32_t qi = qs + static_cast<int32_t>(q_loc);
      if (qi < 0 || static_cast<uint32_t>(qi) >= N_atoms) continue;
      const uint32_t q = static_cast<uint32_t>(qi);
      if (zero_invalid_q && !mda_atom_ok(atom_mask, b, q, N_atoms, mask_batch_stride)) continue;
      const uint64_t lse_off = (static_cast<uint64_t>(b) * H + h) * N_atoms + q;
      const float lse_i = lse_f32[lse_off];
      if (!isfinite(lse_i)) continue;
      const uint64_t q_off = (static_cast<uint64_t>(b) * N_atoms + q) * (4ULL * HD) + static_cast<uint64_t>(h) * D;
      const uint64_t o_off = (static_cast<uint64_t>(b) * N_atoms + q) * HD + static_cast<uint64_t>(h) * D;
      const float q0 = (d0 < D) ? mda_bf2f(qkvg[q_off + d0]) : 0.0f;
      const float q1 = (d1 < D) ? mda_bf2f(qkvg[q_off + d1]) : 0.0f;
      const float do0 = (d0 < D) ? do_f32[o_off + d0] : 0.0f;
      const float do1 = (d1 < D) ? do_f32[o_off + d1] : 0.0f;
      const float bv = bias_whqk ? mda_bf2f(bias_whqk[(b_w + q_loc) * 128ULL + static_cast<uint32_t>(kl)]) : 0.0f;
      const float lg = fmaf(scale, mda_warp_sum(fmaf(q0, k0, q1 * k1)), bv);
      if (!isfinite(lg)) continue;
      const float p = expf(lg - lse_i);
      const float dp = mda_warp_sum(fmaf(do0, v0, do1 * v1));
      const float ds = scale * p * (dp - delta_f32[lse_off]);
      dk0 = fmaf(ds, q0, dk0);
      dk1 = fmaf(ds, q1, dk1);
      dv0 = fmaf(p, do0, dv0);
      dv1 = fmaf(p, do1, dv1);
    }
  }
  if (d0 < D) {
    dqkvg[kv_off + HD + d0] = mda_f2bf(dk0);
    dqkvg[kv_off + 2ULL * HD + d0] = mda_f2bf(dv0);
  }
  if (d1 < D) {
    dqkvg[kv_off + HD + d1] = mda_f2bf(dk1);
    dqkvg[kv_off + 2ULL * HD + d1] = mda_f2bf(dv1);
  }
}

// =============================================================================
// AtomSWA (+/-half_window) 3D RoPE, inverse 3D RoPE transpose, QK-RMSNorm VJP,
// 6-way DiT modulation fwd/bwd, and inclusive +/-half_window SWA fwd/bwd
// =============================================================================

__global__ void __launch_bounds__(256) mda_swa_mod_norm_fwd_kernel(
    const bf* __restrict__ x_in,
    const bf* __restrict__ mod_6way,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ u_out,
    float* __restrict__ stats_out,
    uint32_t B, uint32_t N_atoms, uint32_t C,
    uint32_t shift_p, uint32_t scale_p,
    uint8_t mod_bcast_b, uint8_t mod_silu, uint8_t zero_invalid_q,
    uint64_t mask_batch_stride, float eps) {
  __shared__ float s_red[8];
  const uint64_t rows = static_cast<uint64_t>(B) * N_atoms;
  for (uint64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const uint32_t b = static_cast<uint32_t>(r / N_atoms);
    const uint32_t a = static_cast<uint32_t>(r - static_cast<uint64_t>(b) * N_atoms);
    bf* dst = u_out + r * C;
    if (zero_invalid_q && !mda_atom_ok(atom_mask, b, a, N_atoms, mask_batch_stride)) {
      if (threadIdx.x == 0u && stats_out) { stats_out[2ULL * r] = 0.0f; stats_out[2ULL * r + 1ULL] = 1.0f; }
      for (uint32_t c = threadIdx.x; c < C; c += 256u) dst[c] = mda_f2bf(0.0f);
      continue;
    }
    const bf* src = x_in + r * C;
    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < C; c += 256u) {
      const float v = mda_bf2f(src[c]);
      sum_sq = fmaf(v, v, sum_sq);
    }
    const float rstd = rsqrtf(mda_block_sum_256(sum_sq, s_red) / static_cast<float>(C) + eps);
    if (threadIdx.x == 0u && stats_out) { stats_out[2ULL * r] = 0.0f; stats_out[2ULL * r + 1ULL] = rstd; }
    const uint64_t m_row = mod_bcast_b ? static_cast<uint64_t>(a) : r;
    const bf* mod = mod_6way + m_row * (6ULL * C);
    for (uint32_t c = threadIdx.x; c < C; c += 256u) {
      float sh = mda_bf2f(mod[static_cast<uint64_t>(shift_p) * C + c]);
      float sc = mda_bf2f(mod[static_cast<uint64_t>(scale_p) * C + c]);
      if (mod_silu) { sh = mda_silu(sh); sc = mda_silu(sc); }
      dst[c] = mda_f2bf(fmaf(mda_bf2f(src[c]) * rstd, 1.0f + sc, sh));
    }
  }
}

__global__ void __launch_bounds__(256) mda_swa_mod_norm_bwd_kernel(
    const bf* __restrict__ x_in,
    const float* __restrict__ stats,
    const bf* __restrict__ mod_6way,
    const bf* __restrict__ du_in,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ dx_out,
    bf* __restrict__ dmod_6way,
    uint32_t B, uint32_t N_atoms, uint32_t C,
    uint32_t shift_p, uint32_t scale_p,
    uint8_t mod_bcast_b, uint8_t mod_silu, uint8_t zero_invalid_q,
    uint64_t mask_batch_stride, uint8_t accum_dx) {
  __shared__ float s_red[8];
  // 1) Compute dx_out per (b, a) row (no race on mod_6way!).
  const uint64_t rows = static_cast<uint64_t>(B) * N_atoms;
  for (uint64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const uint32_t b = static_cast<uint32_t>(r / N_atoms);
    const uint32_t a = static_cast<uint32_t>(r - static_cast<uint64_t>(b) * N_atoms);
    bf* dx = dx_out + r * C;
    if (zero_invalid_q && !mda_atom_ok(atom_mask, b, a, N_atoms, mask_batch_stride)) {
      if (!accum_dx) for (uint32_t c = threadIdx.x; c < C; c += 256u) dx[c] = mda_f2bf(0.0f);
      continue;
    }
    const bf* x = x_in + r * C;
    const bf* du = du_in + r * C;
    const float rstd = stats[2ULL * r + 1ULL];
    const uint64_t m_row = mod_bcast_b ? static_cast<uint64_t>(a) : r;
    const bf* mod = mod_6way + m_row * (6ULL * C);
    float c2 = 0.0f;
    for (uint32_t c = threadIdx.x; c < C; c += 256u) {
      float sc = mda_bf2f(mod[static_cast<uint64_t>(scale_p) * C + c]);
      if (mod_silu) sc = mda_silu(sc);
      const float dxn = mda_bf2f(du[c]) * (1.0f + sc);
      c2 = fmaf(dxn, mda_bf2f(x[c]) * rstd, c2);
    }
    const float s2 = mda_block_sum_256(c2, s_red) / static_cast<float>(C);
    for (uint32_t c = threadIdx.x; c < C; c += 256u) {
      float sc = mda_bf2f(mod[static_cast<uint64_t>(scale_p) * C + c]);
      if (mod_silu) sc = mda_silu(sc);
      const float xn = mda_bf2f(x[c]) * rstd;
      const float v = rstd * (mda_bf2f(du[c]) * (1.0f + sc) - xn * s2);
      dx[c] = mda_f2bf(accum_dx ? (mda_bf2f(dx[c]) + v) : v);
    }
  }
  (void)dmod_6way;
  (void)shift_p;
}

// Deterministic zero-atomic accumulation into dmod_6way[U, 6*C] for shift/scale planes.
__global__ void __launch_bounds__(256) mda_swa_dmod_shift_scale_kernel(
    const bf* __restrict__ x_in,
    const float* __restrict__ stats,
    const bf* __restrict__ mod_6way,
    const bf* __restrict__ du_in,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ dmod_6way,
    uint32_t B, uint32_t N_atoms, uint32_t C,
    uint32_t shift_p, uint32_t scale_p,
    uint8_t mod_bcast_b, uint8_t mod_silu, uint8_t zero_invalid_q,
    uint64_t mask_batch_stride) {
  const uint64_t U = mod_bcast_b ? static_cast<uint64_t>(N_atoms) : (static_cast<uint64_t>(B) * N_atoms);
  const uint64_t total = U * C;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t u_row = idx / C;
    const uint32_t c = static_cast<uint32_t>(idx - u_row * C);
    const bf* mod = mod_6way + u_row * (6ULL * C);
    const float sh_raw = mda_bf2f(mod[static_cast<uint64_t>(shift_p) * C + c]);
    const float sc_raw = mda_bf2f(mod[static_cast<uint64_t>(scale_p) * C + c]);
    const float dsh_m = mod_silu ? mda_dsilu(sh_raw) : 1.0f;
    const float dsc_m = mod_silu ? mda_dsilu(sc_raw) : 1.0f;
    float dsh = 0.0f, dsc = 0.0f;
    if (!mod_bcast_b) {
      const uint32_t b = static_cast<uint32_t>(u_row / N_atoms);
      const uint32_t a = static_cast<uint32_t>(u_row - static_cast<uint64_t>(b) * N_atoms);
      if (!zero_invalid_q || mda_atom_ok(atom_mask, b, a, N_atoms, mask_batch_stride)) {
        const float duv = mda_bf2f(du_in[u_row * C + c]);
        const float xnv = mda_bf2f(x_in[u_row * C + c]) * stats[2ULL * u_row + 1ULL];
        dsh = duv * dsh_m;
        dsc = duv * xnv * dsc_m;
      }
    } else {
      const uint32_t a = static_cast<uint32_t>(u_row);
      for (uint32_t b = 0u; b < B; ++b) {
        if (zero_invalid_q && !mda_atom_ok(atom_mask, b, a, N_atoms, mask_batch_stride)) continue;
        const uint64_t r = static_cast<uint64_t>(b) * N_atoms + a;
        const float duv = mda_bf2f(du_in[r * C + c]);
        const float xnv = mda_bf2f(x_in[r * C + c]) * stats[2ULL * r + 1ULL];
        dsh = fmaf(duv, dsh_m, dsh);
        dsc = fmaf(duv * xnv, dsc_m, dsc);
      }
    }
    dmod_6way[u_row * (6ULL * C) + static_cast<uint64_t>(shift_p) * C + c] = mda_f2bf(dsh);
    dmod_6way[u_row * (6ULL * C) + static_cast<uint64_t>(scale_p) * C + c] = mda_f2bf(dsc);
  }
}

__global__ void __launch_bounds__(256) mda_swa_gated_res_fwd_kernel(
    const bf* __restrict__ x_in,
    const bf* __restrict__ delta,
    const bf* __restrict__ mod_6way,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ x_out,
    uint32_t B, uint32_t N_atoms, uint32_t C, uint32_t gate_p,
    uint8_t mod_bcast_b, uint8_t mod_silu, uint8_t zero_invalid_q,
    uint64_t mask_batch_stride) {
  const uint64_t total = static_cast<uint64_t>(B) * N_atoms * C;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t r = idx / C;
    const uint32_t c = static_cast<uint32_t>(idx - r * C);
    const uint32_t b = static_cast<uint32_t>(r / N_atoms);
    const uint32_t a = static_cast<uint32_t>(r - static_cast<uint64_t>(b) * N_atoms);
    if (zero_invalid_q && !mda_atom_ok(atom_mask, b, a, N_atoms, mask_batch_stride)) {
      x_out[idx] = mda_f2bf(0.0f);
      continue;
    }
    const uint64_t m_row = mod_bcast_b ? static_cast<uint64_t>(a) : r;
    float g = mda_bf2f(mod_6way[m_row * (6ULL * C) + static_cast<uint64_t>(gate_p) * C + c]);
    if (mod_silu) g = mda_silu(g);
    x_out[idx] = mda_f2bf(fmaf(g, mda_bf2f(delta[idx]), mda_bf2f(x_in[idx])));
  }
}

__global__ void __launch_bounds__(256) mda_swa_gated_res_bwd_kernel(
    const bf* __restrict__ dx_out,
    const bf* __restrict__ delta,
    const bf* __restrict__ mod_6way,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ ddelta_out,
    bf* __restrict__ dmod_6way,
    uint32_t B, uint32_t N_atoms, uint32_t C, uint32_t gate_p,
    uint8_t mod_bcast_b, uint8_t mod_silu, uint8_t zero_invalid_q,
    uint64_t mask_batch_stride) {
  const uint64_t U = mod_bcast_b ? static_cast<uint64_t>(N_atoms) : (static_cast<uint64_t>(B) * N_atoms);
  const uint64_t total = U * C;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t u_row = idx / C;
    const uint32_t c = static_cast<uint32_t>(idx - u_row * C);
    const float g_raw = mda_bf2f(mod_6way[u_row * (6ULL * C) + static_cast<uint64_t>(gate_p) * C + c]);
    const float g = mod_silu ? mda_silu(g_raw) : g_raw;
    const float dg_m = mod_silu ? mda_dsilu(g_raw) : 1.0f;
    float dgate = 0.0f;
    if (!mod_bcast_b) {
      const uint32_t b = static_cast<uint32_t>(u_row / N_atoms);
      const uint32_t a = static_cast<uint32_t>(u_row - static_cast<uint64_t>(b) * N_atoms);
      const uint64_t full = u_row * C + c;
      if (zero_invalid_q && !mda_atom_ok(atom_mask, b, a, N_atoms, mask_batch_stride)) {
        ddelta_out[full] = mda_f2bf(0.0f);
      } else {
        const float dxv = mda_bf2f(dx_out[full]);
        ddelta_out[full] = mda_f2bf(dxv * g);
        dgate = dxv * mda_bf2f(delta[full]) * dg_m;
      }
    } else {
      const uint32_t a = static_cast<uint32_t>(u_row);
      for (uint32_t b = 0u; b < B; ++b) {
        const uint64_t full = (static_cast<uint64_t>(b) * N_atoms + a) * C + c;
        if (zero_invalid_q && !mda_atom_ok(atom_mask, b, a, N_atoms, mask_batch_stride)) {
          ddelta_out[full] = mda_f2bf(0.0f);
          continue;
        }
        const float dxv = mda_bf2f(dx_out[full]);
        ddelta_out[full] = mda_f2bf(dxv * g);
        dgate = fmaf(dxv * mda_bf2f(delta[full]), dg_m, dgate);
      }
    }
    if (dmod_6way) {
      dmod_6way[u_row * (6ULL * C) + static_cast<uint64_t>(gate_p) * C + c] = mda_f2bf(dgate);
    }
  }
}

// Forward QK-RMSNorm + 3D RoPE (saves rstd stats for exact QK-RMSNorm VJP!).
__global__ void __launch_bounds__(128) mda_swa_qk_rmsnorm_rope_fwd_kernel(
    const bf* __restrict__ qkv_in,
    bf* __restrict__ qkv_out,
    float* __restrict__ qk_stats,  // [BN, 2, H, 2]
    const void* __restrict__ rope_cos,
    const void* __restrict__ rope_sin,
    const float* __restrict__ q_norm_s,
    const float* __restrict__ k_norm_s,
    uint64_t BN, uint32_t N_atoms, uint32_t H, uint32_t D, uint32_t qkv_mult,
    uint8_t rope_bcast_b, uint8_t rope_is_bf16, uint8_t rope_layout,
    uint32_t rope_width, uint8_t qk_norm, float eps_qk) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total_qh = BN * H;
  const uint32_t HD = H * D;
  const uint32_t half_d = D >> 1;
  const uint32_t eff_w = (rope_width > 0u) ? rope_width : ((rope_layout == 1u) ? D : half_d);
  const bool interleaved = (rope_layout == 2u);
  const bool full_w = (!interleaved) && (eff_w == D);
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 4ULL;
  for (uint64_t item = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
       item < 2ULL * total_qh; item += stride) {
    const bool is_k = (item >= total_qh);
    const uint64_t qh = is_k ? (item - total_qh) : item;
    const uint64_t tok = qh / H;
    const uint32_t h = static_cast<uint32_t>(qh - tok * H);
    const uint64_t base = tok * (static_cast<uint64_t>(qkv_mult) * HD) +
                          (is_k ? static_cast<uint64_t>(HD) : 0ULL) + static_cast<uint64_t>(h) * D;
    const bf* src = qkv_in + base;
    bf* dst = qkv_out + base;
    const float* gam = is_k ? k_norm_s : q_norm_s;

    float rstd = 1.0f;
    if (qk_norm) {
      float ssq = 0.0f;
      for (uint32_t d = lane; d < D; d += 32u) {
        const float v = mda_bf2f(src[d]);
        ssq = fmaf(v, v, ssq);
      }
      rstd = rsqrtf(mda_warp_sum(ssq) / static_cast<float>(D) + eps_qk);
    }
    if (lane == 0u && qk_stats) {
      const uint64_t st_off = (tok * 2ULL + (is_k ? 1ULL : 0ULL)) * H + h;
      qk_stats[2ULL * st_off] = 0.0f;
      qk_stats[2ULL * st_off + 1ULL] = rstd;
    }

    const uint64_t r_pos = rope_bcast_b ? static_cast<uint64_t>(tok % N_atoms) : tok;
    const uint64_t r_off = r_pos * eff_w;

    if (rope_cos && rope_sin) {
      for (uint32_t d = lane; d < half_d; d += 32u) {
        const uint32_t j0 = d;
        const uint32_t j1 = full_w ? (d + half_d) : d;
        const float c0 = rope_is_bf16 ? mda_bf2f(static_cast<const bf*>(rope_cos)[r_off + j0])
                                      : static_cast<const float*>(rope_cos)[r_off + j0];
        const float c1 = rope_is_bf16 ? mda_bf2f(static_cast<const bf*>(rope_cos)[r_off + j1])
                                      : static_cast<const float*>(rope_cos)[r_off + j1];
        const float s0 = rope_is_bf16 ? mda_bf2f(static_cast<const bf*>(rope_sin)[r_off + j0])
                                      : static_cast<const float*>(rope_sin)[r_off + j0];
        const float s1 = rope_is_bf16 ? mda_bf2f(static_cast<const bf*>(rope_sin)[r_off + j1])
                                      : static_cast<const float*>(rope_sin)[r_off + j1];
        const uint32_t i0 = interleaved ? (2u * d) : d;
        const uint32_t i1 = interleaved ? (2u * d + 1u) : (d + half_d);
        const float g0 = (qk_norm && gam) ? gam[i0] : 1.0f;
        const float g1 = (qk_norm && gam) ? gam[i1] : 1.0f;
        const float x0 = mda_bf2f(src[i0]) * rstd * g0;
        const float x1 = mda_bf2f(src[i1]) * rstd * g1;
        dst[i0] = mda_f2bf(fmaf(x0, c0, -x1 * s0));
        dst[i1] = mda_f2bf(fmaf(x1, c1, x0 * s1));
      }
    } else {
      for (uint32_t d = lane; d < D; d += 32u) {
        const float g = (qk_norm && gam) ? gam[d] : 1.0f;
        dst[d] = mda_f2bf(mda_bf2f(src[d]) * rstd * g);
      }
    }
  }
}

// Backward inverse 3D RoPE transpose + QK-RMSNorm VJP (exact adjoint!).
__global__ void __launch_bounds__(128) mda_swa_qk_rmsnorm_rope_bwd_kernel(
    const bf* __restrict__ qkv_raw,
    const float* __restrict__ qk_stats,
    const bf* __restrict__ dqkv_rope,
    bf* __restrict__ dqkv_raw,
    const void* __restrict__ rope_cos,
    const void* __restrict__ rope_sin,
    const float* __restrict__ q_norm_s,
    const float* __restrict__ k_norm_s,
    uint64_t BN, uint32_t N_atoms, uint32_t H, uint32_t D, uint32_t qkv_mult,
    uint8_t rope_bcast_b, uint8_t rope_is_bf16, uint8_t rope_layout,
    uint32_t rope_width, uint8_t qk_norm) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  // Stage inverse-RoPE gradient into SMEM (4 warps x max D=64 -> 1 KiB SMEM, 0 B spills!).
  __shared__ float s_dy[4][64];
  if (D > 64u) return;
  const uint64_t total_qh = BN * H;
  const uint32_t HD = H * D;
  const uint32_t half_d = D >> 1;
  const uint32_t eff_w = (rope_width > 0u) ? rope_width : ((rope_layout == 1u) ? D : half_d);
  const bool interleaved = (rope_layout == 2u);
  const bool full_w = (!interleaved) && (eff_w == D);
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 4ULL;
  for (uint64_t item = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
       item < 2ULL * total_qh; item += stride) {
    const bool is_k = (item >= total_qh);
    const uint64_t qh = is_k ? (item - total_qh) : item;
    const uint64_t tok = qh / H;
    const uint32_t h = static_cast<uint32_t>(qh - tok * H);
    const uint64_t base = tok * (static_cast<uint64_t>(qkv_mult) * HD) +
                          (is_k ? static_cast<uint64_t>(HD) : 0ULL) + static_cast<uint64_t>(h) * D;
    const bf* xr = qkv_raw + base;
    const bf* dy_in = dqkv_rope + base;
    bf* dx_out = dqkv_raw + base;
    const float* gam = is_k ? k_norm_s : q_norm_s;
    const uint64_t st_off = (tok * 2ULL + (is_k ? 1ULL : 0ULL)) * H + h;
    const float rstd = qk_stats[2ULL * st_off + 1ULL];

    const uint64_t r_pos = rope_bcast_b ? static_cast<uint64_t>(tok % N_atoms) : tok;
    const uint64_t r_off = r_pos * eff_w;

    if (rope_cos && rope_sin) {
      for (uint32_t d = lane; d < half_d; d += 32u) {
        const uint32_t j0 = d;
        const uint32_t j1 = full_w ? (d + half_d) : d;
        const float c0 = rope_is_bf16 ? mda_bf2f(static_cast<const bf*>(rope_cos)[r_off + j0])
                                      : static_cast<const float*>(rope_cos)[r_off + j0];
        const float c1 = rope_is_bf16 ? mda_bf2f(static_cast<const bf*>(rope_cos)[r_off + j1])
                                      : static_cast<const float*>(rope_cos)[r_off + j1];
        const float s0 = rope_is_bf16 ? mda_bf2f(static_cast<const bf*>(rope_sin)[r_off + j0])
                                      : static_cast<const float*>(rope_sin)[r_off + j0];
        const float s1 = rope_is_bf16 ? mda_bf2f(static_cast<const bf*>(rope_sin)[r_off + j1])
                                      : static_cast<const float*>(rope_sin)[r_off + j1];
        const uint32_t i0 = interleaved ? (2u * d) : d;
        const uint32_t i1 = interleaved ? (2u * d + 1u) : (d + half_d);
        const float dy0 = mda_bf2f(dy_in[i0]);
        const float dy1 = mda_bf2f(dy_in[i1]);
        // Exact transpose of [c0, -s0; s1, c1]: [c0, s1; -s0, c1].
        s_dy[wid][i0] = fmaf(dy0, c0, dy1 * s1);
        s_dy[wid][i1] = fmaf(-dy0, s0, dy1 * c1);
      }
    } else {
      for (uint32_t d = lane; d < D; d += 32u) s_dy[wid][d] = mda_bf2f(dy_in[d]);
    }
    __syncwarp();

    if (!qk_norm) {
      for (uint32_t d = lane; d < D; d += 32u) dx_out[d] = mda_f2bf(s_dy[wid][d]);
      __syncwarp();
      continue;
    }
    float c2 = 0.0f;
    for (uint32_t d = lane; d < D; d += 32u) {
      const float g = gam ? gam[d] : 1.0f;
      const float dy_g = s_dy[wid][d] * g;
      c2 = fmaf(dy_g, mda_bf2f(xr[d]) * rstd, c2);
    }
    const float s2 = mda_warp_sum(c2) / static_cast<float>(D);
    for (uint32_t d = lane; d < D; d += 32u) {
      const float g = gam ? gam[d] : 1.0f;
      const float dy_g = s_dy[wid][d] * g;
      const float xh = mda_bf2f(xr[d]) * rstd;
      dx_out[d] = mda_f2bf(rstd * (dy_g - xh * s2));
    }
    __syncwarp();
  }
}

__global__ void __launch_bounds__(128) mda_swa_attn_fwd_kernel(
    const bf* __restrict__ qkv,
    const uint8_t* __restrict__ atom_mask,
    float* __restrict__ o_f32,
    float* __restrict__ lse_f32,
    uint32_t B, uint32_t N_atoms, uint32_t H, uint32_t D, uint32_t qkv_mult,
    uint32_t half_window, uint8_t zero_invalid_q, uint64_t mask_batch_stride, float scale) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total = static_cast<uint64_t>(B) * H * N_atoms;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (qrow >= total) return;
  const uint32_t i = static_cast<uint32_t>(qrow % N_atoms);
  const uint64_t bh = qrow / N_atoms;
  const uint32_t h = static_cast<uint32_t>(bh % H);
  const uint32_t b = static_cast<uint32_t>(bh / H);
  const uint32_t HD = H * D;
  const uint64_t q_off = (static_cast<uint64_t>(b) * N_atoms + i) * (static_cast<uint64_t>(qkv_mult) * HD) +
                         static_cast<uint64_t>(h) * D;
  const uint64_t o_off = (static_cast<uint64_t>(b) * N_atoms + i) * HD + static_cast<uint64_t>(h) * D;
  const uint32_t d0 = lane, d1 = lane + 32u;
  if (zero_invalid_q && !mda_atom_ok(atom_mask, b, i, N_atoms, mask_batch_stride)) {
    if (lane == 0u) lse_f32[qrow] = -INFINITY;
    if (d0 < D) o_f32[o_off + d0] = 0.0f;
    if (d1 < D) o_f32[o_off + d1] = 0.0f;
    return;
  }
  const float q0 = (d0 < D) ? mda_bf2f(qkv[q_off + d0]) : 0.0f;
  const float q1 = (d1 < D) ? mda_bf2f(qkv[q_off + d1]) : 0.0f;
  const uint32_t j_lo = (i > half_window) ? (i - half_window) : 0u;
  const uint32_t j_hi = (i + half_window < N_atoms - 1u) ? (i + half_window) : (N_atoms - 1u);
  float m_run = -INFINITY, l_run = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t j = j_lo; j <= j_hi; ++j) {
    if (!mda_atom_ok(atom_mask, b, j, N_atoms, mask_batch_stride)) continue;
    const uint64_t kv_off = (static_cast<uint64_t>(b) * N_atoms + j) * (static_cast<uint64_t>(qkv_mult) * HD) +
                            static_cast<uint64_t>(h) * D;
    float part = 0.0f;
    if (d0 < D) part = fmaf(q0, mda_bf2f(qkv[kv_off + HD + d0]), part);
    if (d1 < D) part = fmaf(q1, mda_bf2f(qkv[kv_off + HD + d1]), part);
    const float lg = scale * mda_warp_sum(part);
    if (!isfinite(lg)) continue;
    const float m_new = fmaxf(m_run, lg);
    const float alpha = isfinite(m_run) ? expf(m_run - m_new) : 0.0f;
    const float p = expf(lg - m_new);
    l_run = fmaf(l_run, alpha, p);
    m_run = m_new;
    acc0 *= alpha; acc1 *= alpha;
    if (d0 < D) acc0 = fmaf(p, mda_bf2f(qkv[kv_off + 2ULL * HD + d0]), acc0);
    if (d1 < D) acc1 = fmaf(p, mda_bf2f(qkv[kv_off + 2ULL * HD + d1]), acc1);
  }
  const bool active = isfinite(m_run) && (l_run > 0.0f) && isfinite(l_run);
  if (lane == 0u) lse_f32[qrow] = active ? (m_run + logf(l_run)) : -INFINITY;
  const float inv_l = active ? (1.0f / l_run) : 0.0f;
  if (d0 < D) o_f32[o_off + d0] = active ? (acc0 * inv_l) : 0.0f;
  if (d1 < D) o_f32[o_off + d1] = active ? (acc1 * inv_l) : 0.0f;
}

__global__ void __launch_bounds__(128) mda_swa_attn_bwd_dq_kernel(
    const bf* __restrict__ qkv,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_f32,
    const float* __restrict__ delta_f32,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ dqkv,
    uint32_t B, uint32_t N_atoms, uint32_t H, uint32_t D, uint32_t qkv_mult,
    uint32_t half_window, uint8_t zero_invalid_q, uint64_t mask_batch_stride, float scale) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total = static_cast<uint64_t>(B) * H * N_atoms;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (qrow >= total) return;
  const uint32_t i = static_cast<uint32_t>(qrow % N_atoms);
  const uint64_t bh = qrow / N_atoms;
  const uint32_t h = static_cast<uint32_t>(bh % H);
  const uint32_t b = static_cast<uint32_t>(bh / H);
  const uint32_t HD = H * D;
  const uint64_t q_off = (static_cast<uint64_t>(b) * N_atoms + i) * (static_cast<uint64_t>(qkv_mult) * HD) +
                         static_cast<uint64_t>(h) * D;
  const uint64_t o_off = (static_cast<uint64_t>(b) * N_atoms + i) * HD + static_cast<uint64_t>(h) * D;
  const uint32_t d0 = lane, d1 = lane + 32u;
  const float lse_i = lse_f32[qrow];
  if ((zero_invalid_q && !mda_atom_ok(atom_mask, b, i, N_atoms, mask_batch_stride)) || !isfinite(lse_i)) {
    if (d0 < D) dqkv[q_off + d0] = mda_f2bf(0.0f);
    if (d1 < D) dqkv[q_off + d1] = mda_f2bf(0.0f);
    return;
  }
  const float q0 = (d0 < D) ? mda_bf2f(qkv[q_off + d0]) : 0.0f;
  const float q1 = (d1 < D) ? mda_bf2f(qkv[q_off + d1]) : 0.0f;
  const float do0 = (d0 < D) ? do_f32[o_off + d0] : 0.0f;
  const float do1 = (d1 < D) ? do_f32[o_off + d1] : 0.0f;
  const float di = delta_f32[qrow];
  const uint32_t j_lo = (i > half_window) ? (i - half_window) : 0u;
  const uint32_t j_hi = (i + half_window < N_atoms - 1u) ? (i + half_window) : (N_atoms - 1u);
  float dq0 = 0.0f, dq1 = 0.0f;
  for (uint32_t j = j_lo; j <= j_hi; ++j) {
    if (!mda_atom_ok(atom_mask, b, j, N_atoms, mask_batch_stride)) continue;
    const uint64_t kv_off = (static_cast<uint64_t>(b) * N_atoms + j) * (static_cast<uint64_t>(qkv_mult) * HD) +
                            static_cast<uint64_t>(h) * D;
    const float k0 = (d0 < D) ? mda_bf2f(qkv[kv_off + HD + d0]) : 0.0f;
    const float k1 = (d1 < D) ? mda_bf2f(qkv[kv_off + HD + d1]) : 0.0f;
    const float v0 = (d0 < D) ? mda_bf2f(qkv[kv_off + 2ULL * HD + d0]) : 0.0f;
    const float v1 = (d1 < D) ? mda_bf2f(qkv[kv_off + 2ULL * HD + d1]) : 0.0f;
    const float lg = scale * mda_warp_sum(fmaf(q0, k0, q1 * k1));
    if (!isfinite(lg)) continue;
    const float p = expf(lg - lse_i);
    const float dp = mda_warp_sum(fmaf(do0, v0, do1 * v1));
    const float ds = scale * p * (dp - di);
    dq0 = fmaf(ds, k0, dq0);
    dq1 = fmaf(ds, k1, dq1);
  }
  if (d0 < D) dqkv[q_off + d0] = mda_f2bf(dq0);
  if (d1 < D) dqkv[q_off + d1] = mda_f2bf(dq1);
}

__global__ void __launch_bounds__(128) mda_swa_attn_bwd_dkv_kernel(
    const bf* __restrict__ qkv,
    const float* __restrict__ do_f32,
    const float* __restrict__ lse_f32,
    const float* __restrict__ delta_f32,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ dqkv,
    uint32_t B, uint32_t N_atoms, uint32_t H, uint32_t D, uint32_t qkv_mult,
    uint32_t half_window, uint8_t zero_invalid_q, uint64_t mask_batch_stride, float scale) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total = static_cast<uint64_t>(B) * H * N_atoms;
  const uint64_t krow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (krow >= total) return;
  const uint32_t j = static_cast<uint32_t>(krow % N_atoms);
  const uint64_t bh = krow / N_atoms;
  const uint32_t h = static_cast<uint32_t>(bh % H);
  const uint32_t b = static_cast<uint32_t>(bh / H);
  const uint32_t HD = H * D;
  const uint64_t kv_off = (static_cast<uint64_t>(b) * N_atoms + j) * (static_cast<uint64_t>(qkv_mult) * HD) +
                          static_cast<uint64_t>(h) * D;
  const uint32_t d0 = lane, d1 = lane + 32u;
  if (!mda_atom_ok(atom_mask, b, j, N_atoms, mask_batch_stride)) {
    if (d0 < D) { dqkv[kv_off + HD + d0] = mda_f2bf(0.0f); dqkv[kv_off + 2ULL * HD + d0] = mda_f2bf(0.0f); }
    if (d1 < D) { dqkv[kv_off + HD + d1] = mda_f2bf(0.0f); dqkv[kv_off + 2ULL * HD + d1] = mda_f2bf(0.0f); }
    return;
  }
  const float k0 = (d0 < D) ? mda_bf2f(qkv[kv_off + HD + d0]) : 0.0f;
  const float k1 = (d1 < D) ? mda_bf2f(qkv[kv_off + HD + d1]) : 0.0f;
  const float v0 = (d0 < D) ? mda_bf2f(qkv[kv_off + 2ULL * HD + d0]) : 0.0f;
  const float v1 = (d1 < D) ? mda_bf2f(qkv[kv_off + 2ULL * HD + d1]) : 0.0f;
  const uint32_t i_lo = (j > half_window) ? (j - half_window) : 0u;
  const uint32_t i_hi = (j + half_window < N_atoms - 1u) ? (j + half_window) : (N_atoms - 1u);
  float dk0 = 0.0f, dk1 = 0.0f, dv0 = 0.0f, dv1 = 0.0f;
  for (uint32_t i = i_lo; i <= i_hi; ++i) {
    if (zero_invalid_q && !mda_atom_ok(atom_mask, b, i, N_atoms, mask_batch_stride)) continue;
    const uint64_t qr = (static_cast<uint64_t>(b) * H + h) * N_atoms + i;
    const float lse_i = lse_f32[qr];
    if (!isfinite(lse_i)) continue;
    const uint64_t q_off = (static_cast<uint64_t>(b) * N_atoms + i) * (static_cast<uint64_t>(qkv_mult) * HD) +
                           static_cast<uint64_t>(h) * D;
    const uint64_t o_off = (static_cast<uint64_t>(b) * N_atoms + i) * HD + static_cast<uint64_t>(h) * D;
    const float q0 = (d0 < D) ? mda_bf2f(qkv[q_off + d0]) : 0.0f;
    const float q1 = (d1 < D) ? mda_bf2f(qkv[q_off + d1]) : 0.0f;
    const float do0 = (d0 < D) ? do_f32[o_off + d0] : 0.0f;
    const float do1 = (d1 < D) ? do_f32[o_off + d1] : 0.0f;
    const float lg = scale * mda_warp_sum(fmaf(q0, k0, q1 * k1));
    if (!isfinite(lg)) continue;
    const float p = expf(lg - lse_i);
    const float dp = mda_warp_sum(fmaf(do0, v0, do1 * v1));
    const float ds = scale * p * (dp - delta_f32[qr]);
    dk0 = fmaf(ds, q0, dk0); dk1 = fmaf(ds, q1, dk1);
    dv0 = fmaf(p, do0, dv0); dv1 = fmaf(p, do1, dv1);
  }
  if (d0 < D) { dqkv[kv_off + HD + d0] = mda_f2bf(dk0); dqkv[kv_off + 2ULL * HD + d0] = mda_f2bf(dv0); }
  if (d1 < D) { dqkv[kv_off + HD + d1] = mda_f2bf(dk1); dqkv[kv_off + 2ULL * HD + d1] = mda_f2bf(dv1); }
}

__global__ void __launch_bounds__(256) mda_transpose_2d_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, uint64_t rows, uint64_t cols) {
  const uint64_t total = rows * cols;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t r = idx / cols;
    const uint64_t c = idx - r * cols;
    dst[c * rows + r] = src[idx];
  }
}

inline int32_t mda_zero_buf(void* p, uint64_t bytes, cudaStream_t s) noexcept {
  if (bytes == 0ULL) return AFM_PF_OK;
  return (cudaMemsetAsync(p, 0, static_cast<size_t>(bytes), s) == cudaSuccess)
             ? AFM_PF_OK
             : AFM_PF_ERR_CUDA;
}

}  // namespace

// =============================================================================
// Public Launchers
// =============================================================================

int32_t pf_lora_bwd_launch(
    const AfmPfLoraAdapterDescV1& desc,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (desc.struct_bytes != sizeof(AfmPfLoraAdapterDescV1)) return AFM_PF_ERR_INVALID_ARG;
  if ((desc.flags & ~AFM_PF_LORA_FLAG_VALID_MASK) != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (desc.M == 0u || desc.K == 0u || desc.N == 0u || desc.r == 0u) return AFM_PF_OK;
  if (!desc.x_in || !desc.dy_in || !desc.a_w || !desc.b_w || !desc.da_out || !desc.db_out || !scratch) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t need = pf_lora_bwd_scratch_bytes(desc.M, desc.K, desc.N, desc.r);
  if (need == 0ULL) return AFM_PF_ERR_OVERFLOW;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t mr_b = pf_align256(static_cast<uint64_t>(desc.M) * desc.r * 2ULL);
  auto* ws = static_cast<uint8_t*>(scratch);
  bf* dy_b = reinterpret_cast<bf*>(ws); ws += mr_b;
  bf* x_a = reinterpret_cast<bf*>(ws);

  const int M = static_cast<int>(desc.M);
  const int K = static_cast<int>(desc.K);
  const int N = static_cast<int>(desc.N);
  const int r = static_cast<int>(desc.r);
  const float beta = (desc.flags & AFM_PF_LORA_FLAG_ACCUM) ? 1.0f : 0.0f;

  // T1 = dY[M, N] @ B[N, r] -> [M, r]
  int32_t rc = pf_rm_gemm_nn_bf16(h, M, r, N, desc.dy_in, N, desc.b_w, r, dy_b, r);
  if (rc != AFM_PF_OK) return rc;
  // T2 = X[M, K] @ A[K, r] -> [M, r]
  rc = pf_rm_gemm_nn_bf16(h, M, r, K, desc.x_in, K, desc.a_w, r, x_a, r);
  if (rc != AFM_PF_OK) return rc;
  // dB[N, r] = scale * dY^T[N, M] @ T2[M, r]
  rc = pf_rm_gemm_tn_bf16(h, N, r, M, desc.dy_in, N, x_a, r, desc.db_out, r, desc.scale, beta);
  if (rc != AFM_PF_OK) return rc;
  // dA: default [r, K] = scale * T1^T[r, M] @ X[M, K]; if DA_KR, [K, r] = scale * X^T @ T1.
  if (desc.flags & AFM_PF_LORA_FLAG_DA_KR) {
    rc = pf_rm_gemm_tn_bf16(h, K, r, M, desc.x_in, K, dy_b, r, desc.da_out, r, desc.scale, beta);
  } else {
    rc = pf_rm_gemm_tn_bf16(h, r, K, M, dy_b, r, desc.x_in, K, desc.da_out, K, desc.scale, beta);
  }
  return rc;
}

static int32_t diff_block_run_impl(
    const PfDiffBlockBwdParams& p,
    const void* a_in,
    const void* s_cond,
    const void* z_in,
    const void* pair_bias_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* a_out,
    const void* da_out,
    void* da_in,
    void* ds_cond_out,
    void* dz_in,
    void* d_pair_bias_out,
    bool do_bwd,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.L == 0u || p.C_s == 0u || p.H_s == 0u || p.D_s == 0u || p.H_ffn == 0u) {
    return AFM_PF_OK;
  }
  if (p.D_s > 64u) return AFM_PF_ERR_INVALID_ARG;
  if (!a_in || !s_cond || !scratch || !p.w_qkvg || !p.o_w || !p.ffn_w_ab || !p.ffn_w_out) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.attn_s_ln_s || !p.attn_g_w || !p.attn_b_w || !p.attn_og_w ||
      !p.ffn_s_ln_s || !p.ffn_g_w || !p.ffn_b_w || !p.ffn_og_w) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.precomp_bias && !pair_bias_in) return AFM_PF_ERR_INVALID_ARG;
  if (!p.precomp_bias && (!z_in || !p.z_proj_w || p.C_z == 0u)) return AFM_PF_ERR_INVALID_ARG;
  if (do_bwd && (!da_out || !da_in)) return AFM_PF_ERR_INVALID_ARG;
  if (!do_bwd && !a_out) return AFM_PF_ERR_INVALID_ARG;

  const uint32_t Cc = (p.C_s_cond > 0u) ? p.C_s_cond : p.C_s;
  const uint8_t is_dg = (p.ffn_mode == 1u) ? 1u : 0u;
  const uint64_t need = pf_diff_block_bwd_scratch_bytes(
      p.B, p.L, p.C_s, Cc, p.C_z, p.H_s, p.D_s, p.H_ffn, is_dg, p.precomp_bias);
  if (need == 0ULL) return AFM_PF_ERR_OVERFLOW;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t BL = static_cast<uint64_t>(p.B) * p.L;
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint64_t M_cond = p.s_cond_broadcast_b ? static_cast<uint64_t>(p.L) : BL;
  const uint32_t HD = p.H_s * p.D_s;
  const uint32_t ab_mult = is_dg ? 3u : 2u;

  const uint64_t a_b = pf_align256(BL * p.C_s * 2ULL);
  const uint64_t c_b = pf_align256(BL * Cc * 2ULL);
  const uint64_t qkvg_b = pf_align256(BL * 4ULL * HD * 2ULL);
  const uint64_t hd_b = pf_align256(BL * HD * 2ULL);
  const uint64_t bias_b = pf_align256(static_cast<uint64_t>(p.H_s) * L2 * 2ULL);
  const uint64_t lse_b = pf_align256(BL * p.H_s * 4ULL);
  const uint64_t qkn_st_b = pf_align256(BL * 2ULL * p.H_s * 8ULL);
  const uint64_t st_b = pf_align256(BL * 8ULL);
  const uint64_t ab_b = pf_align256(BL * ab_mult * p.H_ffn * 2ULL);
  const uint64_t h_b = pf_align256(BL * p.H_ffn * 2ULL);
  const uint64_t z_b = (!p.precomp_bias && p.C_z > 0u) ? pf_align256(L2 * p.C_z * 2ULL) : 0ULL;
  const uint64_t z_st_b = (!p.precomp_bias && p.C_z > 0u) ? pf_align256(L2 * 8ULL) : 0ULL;

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* a_mid = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* a0 = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* a_mod = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* g_a = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* beta = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* og_logits = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* y_tmp = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* d_a0 = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* d_tmp = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* d_a_mid = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* post_pre = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* ffn_og_buf = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* ffn_beta_buf = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* s_hat = reinterpret_cast<bf*>(ws); ws += c_b;
  bf* d_s_hat = reinterpret_cast<bf*>(ws); ws += c_b;
  bf* d_s_cond_acc = reinterpret_cast<bf*>(ws); ws += 2ULL * c_b;
  bf* qkvg_raw = reinterpret_cast<bf*>(ws); ws += qkvg_b;
  bf* qkvg = reinterpret_cast<bf*>(ws); ws += qkvg_b;
  bf* dqkvg = reinterpret_cast<bf*>(ws); ws += qkvg_b;
  bf* dqkvg_raw = reinterpret_cast<bf*>(ws); ws += qkvg_b;
  float* o_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * hd_b;
  float* do_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * hd_b;
  bf* dy_hd = reinterpret_cast<bf*>(ws); ws += hd_b;
  bf* bias_hll = reinterpret_cast<bf*>(ws); ws += bias_b;
  bf* db_hll = reinterpret_cast<bf*>(ws); ws += bias_b;
  bf* db_llh = reinterpret_cast<bf*>(ws); ws += bias_b;
  float* lse_f32 = reinterpret_cast<float*>(ws); ws += lse_b;
  float* delta_f32 = reinterpret_cast<float*>(ws); ws += lse_b;
  float* qkn_st = reinterpret_cast<float*>(ws); ws += qkn_st_b;
  float* st_a = reinterpret_cast<float*>(ws); ws += st_b;
  float* st_s = reinterpret_cast<float*>(ws); ws += st_b;
  float* st_post = reinterpret_cast<float*>(ws); ws += st_b;
  float* st_post_ffn = reinterpret_cast<float*>(ws); ws += st_b;
  bf* ab = reinterpret_cast<bf*>(ws); ws += ab_b;
  bf* dab = reinterpret_cast<bf*>(ws); ws += ab_b;
  bf* h_tmp = reinterpret_cast<bf*>(ws); ws += h_b;
  bf* z_n = z_b ? reinterpret_cast<bf*>(ws) : nullptr; ws += z_b;
  bf* dz_tmp = z_b ? reinterpret_cast<bf*>(ws) : nullptr; ws += z_b;
  float* st_z = z_st_b ? reinterpret_cast<float*>(ws) : nullptr;

  const int BL_i = static_cast<int>(BL);
  const int MC_i = static_cast<int>(M_cond);
  const int Cs_i = static_cast<int>(p.C_s);
  const int Cc_i = static_cast<int>(Cc);
  const int Cz_i = static_cast<int>(p.C_z);
  const int Hs_i = static_cast<int>(p.H_s);
  const int HD_i = static_cast<int>(HD);
  const int Hf_i = static_cast<int>(p.H_ffn);
  const int ab_w_rows = static_cast<int>(ab_mult * p.H_ffn);
  const float scale = 1.0f / sqrtf(static_cast<float>(p.D_s));

  // 1) Bias preparation (shared [H_s, L, L] or LN_z(z_in) @ z_proj_w^T).
  const bf* bias_src = static_cast<const bf*>(pair_bias_in);
  int32_t rc = AFM_PF_OK;
  if (!p.precomp_bias) {
    mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(L2, 65535ULL)), 256, 0, stream>>>(
        static_cast<const bf*>(z_in), z_n, st_z, L2, p.C_z,
        p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.ln_z_s, p.ln_z_b, p.eps_z);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    rc = pf_rm_gemm_nt_bf16(h, static_cast<int>(L2), Hs_i, Cz_i, z_n, Cz_i, p.z_proj_w, Cz_i, db_llh, Hs_i);
    if (rc != AFM_PF_OK) return rc;
    mda_transpose_llh_hll_kernel<<<mda_grid256(static_cast<uint64_t>(p.H_s) * L2), 256, 0, stream>>>(
        db_llh, bias_hll, p.L, p.H_s);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    bias_src = bias_hll;
  }

  // 2) Attention AdaLN + QKVG (+ optional QK-Norm) + Attn + OG -> a_mid.
  mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BL, 65535ULL)), 256, 0, stream>>>(
      static_cast<const bf*>(a_in), a0, st_a, BL, p.C_s, AFM_PF_NORM_LN, 0u, 0u, nullptr, nullptr, p.eps_s);
  mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
      static_cast<const bf*>(s_cond), s_hat, st_s, M_cond, Cc, AFM_PF_NORM_LN, 1u, 0u,
      p.attn_s_ln_s, nullptr, p.eps_s);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  rc = pf_rm_gemm_nt_bf16(h, MC_i, Cs_i, Cc_i, s_hat, Cc_i, p.attn_g_w, Cc_i, og_logits, Cs_i);
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nt_bf16(h, MC_i, Cs_i, Cc_i, s_hat, Cc_i, p.attn_b_w, Cc_i, beta, Cs_i);
  if (rc != AFM_PF_OK) return rc;
  mda_adaln_fwd_bcast_kernel<<<mda_grid256(BL * p.C_s), 256, 0, stream>>>(
      a0, og_logits, p.attn_g_b, beta, a_mod, g_a, p.B, p.L, p.C_s, p.s_cond_broadcast_b);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  rc = pf_rm_gemm_nt_bf16(h, BL_i, 4 * HD_i, Cs_i, a_mod, Cs_i, p.w_qkvg, Cs_i, qkvg_raw, 4 * HD_i);
  if (rc != AFM_PF_OK) return rc;
  if ((p.has_q_bias && p.q_b) || (p.has_go_bias && p.g_b)) {
    mda_add_qkvg_bias_kernel<<<mda_grid256(BL * HD), 256, 0, stream>>>(
        qkvg_raw, p.has_q_bias ? p.q_b : nullptr, p.has_go_bias ? p.g_b : nullptr, BL, HD, 4u);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  const bf* qkvg_attn = qkvg_raw;
  if (p.has_qk_norm) {
    const unsigned qkg = static_cast<unsigned>(std::min<uint64_t>((2ULL * BL * p.H_s + 7ULL) / 8ULL, 65535ULL));
    mda_qk_norm_fwd_kernel<<<qkg, 256, 0, stream>>>(
        qkvg_raw, qkvg, qkn_st, BL, p.H_s, p.D_s, 4u, AFM_PF_NORM_LN,
        p.q_norm_s, p.q_norm_b, p.k_norm_s, p.k_norm_b, p.eps_qk);
    mda_copy_vg_out_kernel<<<mda_grid256(BL * 2ULL * HD), 256, 0, stream>>>(
        qkvg_raw, qkvg, BL, HD, 4u);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    qkvg_attn = qkvg;
  }

  const unsigned qgrid = static_cast<unsigned>((static_cast<uint64_t>(p.B) * p.H_s * p.L + 3ULL) / 4ULL);
  mda_diff_attn_fwd_kernel<<<qgrid, 128, 0, stream>>>(
      qkvg_attn, bias_src, seq_mask_u8, pair_mask_2d, o_f32, lse_f32,
      p.B, p.L, p.H_s, p.D_s, scale, p.mask_bias);
  mda_attn_gate_fwd_kernel<<<mda_grid256(BL * HD), 256, 0, stream>>>(
      o_f32, qkvg_attn, dy_hd, BL, HD, p.has_gate, 4u);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  rc = pf_rm_gemm_nt_bf16(h, BL_i, Cs_i, HD_i, dy_hd, HD_i, p.o_w, HD_i, y_tmp, Cs_i);
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nt_bf16(h, MC_i, Cs_i, Cc_i, s_cond, Cc_i, p.attn_og_w, Cc_i, og_logits, Cs_i);
  if (rc != AFM_PF_OK) return rc;
  mda_og_fwd_res_kernel<<<mda_grid256(BL * p.C_s), 256, 0, stream>>>(
      static_cast<const bf*>(a_in), y_tmp, og_logits, p.attn_og_b, p.has_go_bias ? p.o_b : nullptr,
      a_mid, p.B, p.L, p.C_s, p.s_cond_broadcast_b);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  if (!do_bwd) {
    // Complete FFN forward into a_out when called for replay / save.
    mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BL, 65535ULL)), 256, 0, stream>>>(
        a_mid, a0, st_a, BL, p.C_s, AFM_PF_NORM_LN, 0u, 0u, nullptr, nullptr, p.eps_s);
    mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
        static_cast<const bf*>(s_cond), s_hat, st_s, M_cond, Cc, AFM_PF_NORM_LN, 1u, 0u,
        p.ffn_s_ln_s, nullptr, p.eps_s);
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Cs_i, Cc_i, s_hat, Cc_i, p.ffn_g_w, Cc_i, og_logits, Cs_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Cs_i, Cc_i, s_hat, Cc_i, p.ffn_b_w, Cc_i, beta, Cs_i);
    if (rc != AFM_PF_OK) return rc;
    mda_adaln_fwd_bcast_kernel<<<mda_grid256(BL * p.C_s), 256, 0, stream>>>(
        a0, og_logits, p.ffn_g_b, beta, a_mod, nullptr, p.B, p.L, p.C_s, p.s_cond_broadcast_b);
    rc = pf_rm_gemm_nt_bf16(h, BL_i, ab_w_rows, Cs_i, a_mod, Cs_i, p.ffn_w_ab, Cs_i, ab, ab_w_rows);
    if (rc != AFM_PF_OK) return rc;
    mda_ffn_act_kernel<<<mda_grid256(BL * p.H_ffn), 256, 0, stream>>>(
        ab, h_tmp, BL, p.H_ffn, p.ffn_mode);
    rc = pf_rm_gemm_nt_bf16(h, BL_i, Cs_i, Hf_i, h_tmp, Hf_i, p.ffn_w_out, Hf_i, y_tmp, Cs_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Cs_i, Cc_i, s_cond, Cc_i, p.ffn_og_w, Cc_i, og_logits, Cs_i);
    if (rc != AFM_PF_OK) return rc;
    bf* res_dst = p.has_post_ln ? post_pre : static_cast<bf*>(a_out);
    mda_og_fwd_res_kernel<<<mda_grid256(BL * p.C_s), 256, 0, stream>>>(
        a_mid, y_tmp, og_logits, p.ffn_og_b, nullptr, res_dst, p.B, p.L, p.C_s, p.s_cond_broadcast_b);
    if (p.has_post_ln) {
      mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BL, 65535ULL)), 256, 0, stream>>>(
          post_pre, static_cast<bf*>(a_out), st_post, BL, p.C_s, AFM_PF_NORM_LN, 1u, 1u,
          p.post_ln_s, p.post_ln_b, p.eps_post);
    }
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  // ---- BACKWARD: FFN sublayer first (keeps attn intermediates live in separate buffers) ----
  const bf* d_post = static_cast<const bf*>(da_out);
  {
    // Recompute FFN forward into post_pre/a0/ab/y_tmp using dedicated FFN buffers.
    bf* ffn_a0 = d_a0;
    bf* ffn_amod = d_tmp;
    bf* ffn_ga = d_a_mid;
    bf* ffn_og = ffn_og_buf;
    bf* ffn_beta = ffn_beta_buf;
    bf* ffn_shat = d_s_hat;
    bf* ffn_y = reinterpret_cast<bf*>(dqkvg_raw);
    float* ffn_st_a = st_post;
    float* ffn_st_s = reinterpret_cast<float*>(do_f32);
    float* ffn_st_post = st_post_ffn;

    mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BL, 65535ULL)), 256, 0, stream>>>(
        a_mid, ffn_a0, ffn_st_a, BL, p.C_s, AFM_PF_NORM_LN, 0u, 0u, nullptr, nullptr, p.eps_s);
    mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
        static_cast<const bf*>(s_cond), ffn_shat, ffn_st_s, M_cond, Cc, AFM_PF_NORM_LN, 1u, 0u,
        p.ffn_s_ln_s, nullptr, p.eps_s);
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Cs_i, Cc_i, ffn_shat, Cc_i, p.ffn_g_w, Cc_i, ffn_og, Cs_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Cs_i, Cc_i, ffn_shat, Cc_i, p.ffn_b_w, Cc_i, ffn_beta, Cs_i);
    if (rc != AFM_PF_OK) return rc;
    mda_adaln_fwd_bcast_kernel<<<mda_grid256(BL * p.C_s), 256, 0, stream>>>(
        ffn_a0, ffn_og, p.ffn_g_b, ffn_beta, ffn_amod, ffn_ga, p.B, p.L, p.C_s, p.s_cond_broadcast_b);
    rc = pf_rm_gemm_nt_bf16(h, BL_i, ab_w_rows, Cs_i, ffn_amod, Cs_i, p.ffn_w_ab, Cs_i, ab, ab_w_rows);
    if (rc != AFM_PF_OK) return rc;
    mda_ffn_act_kernel<<<mda_grid256(BL * p.H_ffn), 256, 0, stream>>>(
        ab, h_tmp, BL, p.H_ffn, p.ffn_mode);
    rc = pf_rm_gemm_nt_bf16(h, BL_i, Cs_i, Hf_i, h_tmp, Hf_i, p.ffn_w_out, Hf_i, ffn_y, Cs_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Cs_i, Cc_i, s_cond, Cc_i, p.ffn_og_w, Cc_i, ffn_og, Cs_i);
    if (rc != AFM_PF_OK) return rc;

    if (p.has_post_ln) {
      mda_og_fwd_res_kernel<<<mda_grid256(BL * p.C_s), 256, 0, stream>>>(
          a_mid, ffn_y, ffn_og, p.ffn_og_b, nullptr, post_pre, p.B, p.L, p.C_s, p.s_cond_broadcast_b);
      mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BL, 65535ULL)), 256, 0, stream>>>(
          post_pre, ffn_amod, ffn_st_post, BL, p.C_s, AFM_PF_NORM_LN, 1u, 1u,
          p.post_ln_s, p.post_ln_b, p.eps_post);
      mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BL, 65535ULL)), 256, 0, stream>>>(
          post_pre, ffn_st_post, static_cast<const bf*>(da_out), nullptr, ffn_amod,
          BL, p.C_s, AFM_PF_NORM_LN, 1u, p.post_ln_s, 0u);
      d_post = ffn_amod;
    }

    // Output gate backward -> d_y_proj (in post_pre), d_og_logits (in ffn_beta).
    mda_og_bwd_bcast_kernel<<<mda_grid256(M_cond * p.C_s), 256, 0, stream>>>(
        d_post, ffn_y, ffn_og, p.ffn_og_b, nullptr, post_pre,
        ds_cond_out ? ffn_beta : nullptr, p.B, p.L, p.C_s, p.s_cond_broadcast_b);
    if (ds_cond_out) {
      rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Cs_i, ffn_beta, Cs_i, p.ffn_og_w, Cc_i, d_s_cond_acc, Cc_i);
      if (rc != AFM_PF_OK) return rc;
    }
    // FFN linear + act backward -> d_amod (in ffn_y).
    rc = pf_rm_gemm_nn_bf16(h, BL_i, Hf_i, Cs_i, post_pre, Cs_i, p.ffn_w_out, Hf_i, h_tmp, Hf_i);
    if (rc != AFM_PF_OK) return rc;
    mda_ffn_bwd_kernel<<<mda_grid256(BL * p.H_ffn), 256, 0, stream>>>(
        ab, h_tmp, dab, BL, p.H_ffn, p.ffn_mode);
    rc = pf_rm_gemm_nn_bf16(h, BL_i, Cs_i, ab_w_rows, dab, ab_w_rows, p.ffn_w_ab, Cs_i, ffn_y, Cs_i);
    if (rc != AFM_PF_OK) return rc;

    // FFN AdaLN backward -> d_a_mid (accumulating d_post residual) & ds_cond_acc.
    mda_adaln_bwd_bcast_kernel<<<mda_grid256(M_cond * p.C_s), 256, 0, stream>>>(
        ffn_y, ffn_a0, ffn_ga, post_pre,
        ds_cond_out ? ffn_og : nullptr, ds_cond_out ? ffn_beta : nullptr,
        p.B, p.L, p.C_s, p.s_cond_broadcast_b);
    if (ds_cond_out) {
      rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Cs_i, ffn_og, Cs_i, p.ffn_g_w, Cc_i, ffn_shat, Cc_i);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Cs_i, ffn_beta, Cs_i, p.ffn_b_w, Cc_i, ffn_shat, Cc_i, 1.0f, 1.0f);
      if (rc != AFM_PF_OK) return rc;
      // Re-norm s_cond? Actually s_cond wasn't overwritten; recompute ffn_shat? We need s_cond & ffn_st_s.
      mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
          static_cast<const bf*>(s_cond), ffn_st_s, ffn_shat, nullptr, d_s_cond_acc,
          M_cond, Cc, AFM_PF_NORM_LN, 1u, p.ffn_s_ln_s, 1u);
    }
    mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BL, 65535ULL)), 256, 0, stream>>>(
        a_mid, ffn_st_a, post_pre, d_post, d_a_mid, BL, p.C_s, AFM_PF_NORM_LN, 0u, nullptr, 0u);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  // ---- Attention sublayer backward ----
  const bf* qkvg_attn_use = p.has_qk_norm ? qkvg : qkvg_raw;
  mda_og_bwd_bcast_kernel<<<mda_grid256(M_cond * p.C_s), 256, 0, stream>>>(
      d_a_mid, y_tmp, og_logits, p.attn_og_b, p.has_go_bias ? p.o_b : nullptr,
      d_tmp, ds_cond_out ? beta : nullptr, p.B, p.L, p.C_s, p.s_cond_broadcast_b);
  if (ds_cond_out) {
    rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Cs_i, beta, Cs_i, p.attn_og_w, Cc_i, d_s_cond_acc, Cc_i, 1.0f, 1.0f);
    if (rc != AFM_PF_OK) return rc;
  }
  rc = pf_rm_gemm_nn_bf16(h, BL_i, HD_i, Cs_i, d_tmp, Cs_i, p.o_w, HD_i, dy_hd, HD_i);
  if (rc != AFM_PF_OK) return rc;
  const unsigned gate_g = static_cast<unsigned>(std::min<uint64_t>((BL * p.H_s + 7ULL) / 8ULL, 65535ULL));
  mda_attn_gate_bwd_delta_kernel<<<gate_g, 256, 0, stream>>>(
      dy_hd, qkvg_attn_use, o_f32, do_f32, dqkvg, delta_f32, BL, p.L, p.H_s, p.D_s, p.has_gate, 4u);
  mda_diff_attn_bwd_dq_kernel<<<qgrid, 128, 0, stream>>>(
      qkvg_attn_use, bias_src, do_f32, lse_f32, delta_f32, seq_mask_u8, pair_mask_2d,
      dqkvg, p.B, p.L, p.H_s, p.D_s, scale);
  mda_diff_attn_bwd_dkv_kernel<<<qgrid, 128, 0, stream>>>(
      qkvg_attn_use, bias_src, do_f32, lse_f32, delta_f32, seq_mask_u8, pair_mask_2d,
      dqkvg, p.B, p.L, p.H_s, p.D_s, scale);
  if (d_pair_bias_out || (!p.precomp_bias && dz_in)) {
    const unsigned bgrid = static_cast<unsigned>((static_cast<uint64_t>(p.H_s) * L2 + 3ULL) / 4ULL);
    mda_diff_attn_bwd_db_kernel<<<bgrid, 128, 0, stream>>>(
        qkvg_attn_use, bias_src, do_f32, lse_f32, delta_f32, seq_mask_u8, pair_mask_2d,
        db_hll, p.B, p.L, p.H_s, p.D_s, scale);
    if (d_pair_bias_out) {
      mda_accum_bf16_inplace_kernel<<<mda_grid256(static_cast<uint64_t>(p.H_s) * L2), 256, 0, stream>>>(
          static_cast<bf*>(d_pair_bias_out), db_hll, static_cast<uint64_t>(p.H_s) * L2, p.accum_dbias);
    }
    if (!p.precomp_bias && dz_in) {
      mda_transpose_hll_llh_kernel<<<mda_grid256(static_cast<uint64_t>(p.H_s) * L2), 256, 0, stream>>>(
          db_hll, db_llh, p.L, p.H_s);
      rc = pf_rm_gemm_nn_bf16(h, static_cast<int>(L2), Cz_i, Hs_i, db_llh, Hs_i, p.z_proj_w, Cz_i, dz_tmp, Cz_i);
      if (rc != AFM_PF_OK) return rc;
      mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(L2, 65535ULL)), 256, 0, stream>>>(
          static_cast<const bf*>(z_in), st_z, dz_tmp, nullptr, static_cast<bf*>(dz_in),
          L2, p.C_z, p.norm_z_kind, p.norm_z_scale, p.ln_z_s, p.accum_dz);
    }
  }
  const bf* dqkvg_proj = dqkvg;
  if (p.has_qk_norm) {
    const unsigned qkg = static_cast<unsigned>(std::min<uint64_t>((2ULL * BL * p.H_s + 7ULL) / 8ULL, 65535ULL));
    mda_qk_norm_bwd_kernel<<<qkg, 256, 0, stream>>>(
        qkvg_raw, qkn_st, dqkvg, dqkvg_raw, BL, p.H_s, p.D_s, 4u, AFM_PF_NORM_LN,
        p.q_norm_s, p.k_norm_s);
    mda_copy_vg_out_kernel<<<mda_grid256(BL * 2ULL * HD), 256, 0, stream>>>(
        dqkvg, dqkvg_raw, BL, HD, 4u);
    dqkvg_proj = dqkvg_raw;
  }
  rc = pf_rm_gemm_nn_bf16(h, BL_i, Cs_i, 4 * HD_i, dqkvg_proj, 4 * HD_i, p.w_qkvg, Cs_i, a_mod, Cs_i);
  if (rc != AFM_PF_OK) return rc;
  mda_adaln_bwd_bcast_kernel<<<mda_grid256(M_cond * p.C_s), 256, 0, stream>>>(
      a_mod, a0, g_a, d_a0, ds_cond_out ? og_logits : nullptr, ds_cond_out ? beta : nullptr,
      p.B, p.L, p.C_s, p.s_cond_broadcast_b);
  if (ds_cond_out) {
    rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Cs_i, og_logits, Cs_i, p.attn_g_w, Cc_i, d_s_hat, Cc_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Cs_i, beta, Cs_i, p.attn_b_w, Cc_i, d_s_hat, Cc_i, 1.0f, 1.0f);
    if (rc != AFM_PF_OK) return rc;
    mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
        static_cast<const bf*>(s_cond), st_s, d_s_hat, nullptr, d_s_cond_acc,
        M_cond, Cc, AFM_PF_NORM_LN, 1u, p.attn_s_ln_s, 1u);
    mda_accum_bf16_inplace_kernel<<<mda_grid256(M_cond * Cc), 256, 0, stream>>>(
        static_cast<bf*>(ds_cond_out), d_s_cond_acc, M_cond * Cc, p.accum_ds_cond);
  }
  mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BL, 65535ULL)), 256, 0, stream>>>(
      static_cast<const bf*>(a_in), st_a, d_a0, d_a_mid, static_cast<bf*>(da_in),
      BL, p.C_s, AFM_PF_NORM_LN, 0u, nullptr, 0u);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_block_fwd_replay_launch(
    const PfDiffBlockBwdParams& p, const void* a_in, const void* s_cond,
    const void* z_in, const void* pair_bias_in, const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d, void* a_out, void* scratch, uint64_t scratch_bytes,
    void* cublas_ws, uint64_t cublas_ws_bytes, int dev, cudaStream_t stream) noexcept {
  return diff_block_run_impl(
      p, a_in, s_cond, z_in, pair_bias_in, seq_mask_u8, pair_mask_2d, a_out,
      nullptr, nullptr, nullptr, nullptr, nullptr, false,
      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
}

int32_t pf_diff_block_bwd_launch(
    const PfDiffBlockBwdParams& p, const void* a_in, const void* s_cond,
    const void* z_in, const void* pair_bias_in, const void* da_out,
    void* da_in, void* ds_cond_out, void* dz_in, void* d_pair_bias_out,
    const uint8_t* seq_mask_u8, const uint8_t* pair_mask_2d,
    void* scratch, uint64_t scratch_bytes, void* cublas_ws, uint64_t cublas_ws_bytes,
    int dev, cudaStream_t stream) noexcept {
  return diff_block_run_impl(
      p, a_in, s_cond, z_in, pair_bias_in, seq_mask_u8, pair_mask_2d, nullptr,
      da_out, da_in, ds_cond_out, dz_in, d_pair_bias_out, true,
      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
}

int32_t pf_opm_bwd_launch(
    const PfOpmParams& p,
    const void* m_in,
    const void* dz_out,
    void* dm_out,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* msa_mask_u8,
    const uint8_t* pair_mask_2d,
    const float* seq_weights_f32,
    uint8_t accum_dm,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.L == 0u || p.N_msa == 0u || p.C_m == 0u || p.C_z == 0u || p.C_opm == 0u) return AFM_PF_OK;
  if (!m_in || !dz_out || !dm_out || !scratch || !p.w_lr || !p.w_out) return AFM_PF_ERR_INVALID_ARG;
  const uint64_t need = pf_opm_bwd_scratch_bytes(p.L, p.N_msa, p.C_m, p.C_z, p.C_opm);
  if (need == 0ULL) return AFM_PF_ERR_OVERFLOW;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t SL = static_cast<uint64_t>(p.N_msa) * p.L;
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint32_t ti_max = std::min<uint32_t>(p.L, mda_detail::kOpmBwdTileI);
  const uint32_t tj_max = std::min<uint32_t>(p.L, mda_detail::kOpmBwdTileJ);
  const uint64_t t_pairs = static_cast<uint64_t>(ti_max) * tj_max;
  const uint32_t CC = p.C_opm * p.C_opm;

  const uint64_t mn_b = pf_align256(SL * p.C_m * 2ULL);
  const uint64_t lr_b = pf_align256(SL * p.C_opm * 2ULL);
  const uint64_t dlr_f32_b = pf_align256(SL * p.C_opm * 4ULL);
  const uint64_t dp_b = pf_align256(t_pairs * CC * 2ULL);
  const uint64_t dz_tile_b = pf_align256(t_pairs * p.C_z * 2ULL);
  const uint64_t st_b = pf_align256(SL * 8ULL);

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* m_n = reinterpret_cast<bf*>(ws); ws += mn_b;
  bf* dm_n = reinterpret_cast<bf*>(ws); ws += mn_b;
  bf* l_proj = reinterpret_cast<bf*>(ws); ws += lr_b;
  bf* r_proj = reinterpret_cast<bf*>(ws); ws += lr_b;
  bf* dl_bf = reinterpret_cast<bf*>(ws); ws += lr_b;
  bf* dr_bf = reinterpret_cast<bf*>(ws); ws += lr_b;
  float* dl_f32 = reinterpret_cast<float*>(ws); ws += dlr_f32_b;
  float* dr_f32 = reinterpret_cast<float*>(ws); ws += dlr_f32_b;
  bf* dP_tile = reinterpret_cast<bf*>(ws); ws += dp_b;
  bf* dZ_tile = reinterpret_cast<bf*>(ws); ws += dz_tile_b;
  float* m_stats = reinterpret_cast<float*>(ws); ws += st_b;
  float* denom = reinterpret_cast<float*>(ws);

  const auto* w_l = static_cast<const bf*>(p.w_lr);
  const auto* w_r = w_l + static_cast<uint64_t>(p.C_opm) * p.C_m;

  mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(SL, 65535ULL)), 256, 0, stream>>>(
      static_cast<const bf*>(m_in), m_n, m_stats, SL, p.C_m,
      p.norm_kind, p.has_scale, p.has_offset, p.ln_s, p.ln_b, p.eps_norm);
  int32_t rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(SL), static_cast<int>(p.C_opm), static_cast<int>(p.C_m),
      m_n, static_cast<int>(p.C_m), w_l, static_cast<int>(p.C_m), l_proj, static_cast<int>(p.C_opm));
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(SL), static_cast<int>(p.C_opm), static_cast<int>(p.C_m),
      m_n, static_cast<int>(p.C_m), w_r, static_cast<int>(p.C_m), r_proj, static_cast<int>(p.C_opm));
  if (rc != AFM_PF_OK) return rc;
  mda_opm_apply_lr_mask_kernel<<<mda_grid256(SL * p.C_opm), 256, 0, stream>>>(
      l_proj, r_proj, p.b_l, p.b_r, seq_mask_u8, msa_mask_u8, p.N_msa, p.L, p.C_opm);
  mda_opm_denom_kernel<<<mda_grid256(L2), 256, 0, stream>>>(
      seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32, denom, p.L, p.N_msa, p.eps_denom);
  rc = mda_zero_buf(dl_f32, SL * p.C_opm * 4ULL, stream);
  if (rc != AFM_PF_OK) return rc;
  rc = mda_zero_buf(dr_f32, SL * p.C_opm * 4ULL, stream);
  if (rc != AFM_PF_OK) return rc;

  for (uint32_t i0 = 0u; i0 < p.L; i0 += mda_detail::kOpmBwdTileI) {
    const uint32_t ti = std::min<uint32_t>(mda_detail::kOpmBwdTileI, p.L - i0);
    for (uint32_t j0 = 0u; j0 < p.L; j0 += mda_detail::kOpmBwdTileJ) {
      const uint32_t tj = std::min<uint32_t>(mda_detail::kOpmBwdTileJ, p.L - j0);
      const uint64_t npairs = static_cast<uint64_t>(ti) * tj;
      mda_opm_scale_dz_tile_kernel<<<mda_grid256(npairs * p.C_z), 256, 0, stream>>>(
          static_cast<const bf*>(dz_out), denom, seq_mask_u8, pair_mask_2d,
          dZ_tile, p.L, p.C_z, i0, ti, j0, tj, p.bias_after_mean);
      rc = pf_rm_gemm_nn_bf16(
          h, static_cast<int>(npairs), static_cast<int>(CC), static_cast<int>(p.C_z),
          dZ_tile, static_cast<int>(p.C_z), p.w_out, static_cast<int>(CC),
          dP_tile, static_cast<int>(CC));
      if (rc != AFM_PF_OK) return rc;
      mda_opm_tile_dl_kernel<<<mda_grid256(static_cast<uint64_t>(p.N_msa) * ti * p.C_opm), 256, 0, stream>>>(
          dP_tile, r_proj, seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32,
          dl_f32, p.N_msa, p.L, p.C_opm, i0, ti, j0, tj);
      mda_opm_tile_dr_kernel<<<mda_grid256(static_cast<uint64_t>(p.N_msa) * tj * p.C_opm), 256, 0, stream>>>(
          dP_tile, l_proj, seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32,
          dr_f32, p.N_msa, p.L, p.C_opm, i0, ti, j0, tj);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  }
  mda_cast_f32_to_bf16_kernel<<<mda_grid256(SL * p.C_opm), 256, 0, stream>>>(dl_f32, dl_bf, SL * p.C_opm);
  mda_cast_f32_to_bf16_kernel<<<mda_grid256(SL * p.C_opm), 256, 0, stream>>>(dr_f32, dr_bf, SL * p.C_opm);
  rc = pf_rm_gemm_nn_bf16(
      h, static_cast<int>(SL), static_cast<int>(p.C_m), static_cast<int>(p.C_opm),
      dl_bf, static_cast<int>(p.C_opm), w_l, static_cast<int>(p.C_m), dm_n, static_cast<int>(p.C_m));
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nn_bf16(
      h, static_cast<int>(SL), static_cast<int>(p.C_m), static_cast<int>(p.C_opm),
      dr_bf, static_cast<int>(p.C_opm), w_r, static_cast<int>(p.C_m), dm_n, static_cast<int>(p.C_m),
      1.0f, 1.0f);
  if (rc != AFM_PF_OK) return rc;
  mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(SL, 65535ULL)), 256, 0, stream>>>(
      static_cast<const bf*>(m_in), m_stats, dm_n, nullptr, static_cast<bf*>(dm_out),
      SL, p.C_m, p.norm_kind, p.has_scale, p.ln_s, accum_dm);
  if (dz_in) {
    mda_zero_invalid_pair_bf16_kernel<<<mda_grid256(L2 * p.C_z), 256, 0, stream>>>(
        static_cast<const bf*>(dz_out), static_cast<bf*>(dz_in),
        seq_mask_u8, pair_mask_2d, p.L, p.C_z, p.preserve_invalid);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_msa_pwa_bwd_launch(
    const PfMsaPwaParams& p,
    const void* m_in,
    const void* z_in,
    const void* dm_out,
    void* dm_in,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    uint8_t accum_dz,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.L == 0u || p.N_msa == 0u || p.C_m == 0u || p.C_z == 0u || p.H_m == 0u || p.D_m == 0u) {
    return AFM_PF_OK;
  }
  if (!m_in || !z_in || !dm_out || !dm_in || !scratch || !p.z_proj_w || !p.w_vg || !p.w_o) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t need = pf_msa_pwa_bwd_scratch_bytes(p.L, p.N_msa, p.C_m, p.C_z, p.H_m, p.D_m);
  if (need == 0ULL) return AFM_PF_ERR_OVERFLOW;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t SL = static_cast<uint64_t>(p.N_msa) * p.L;
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint32_t HD = p.H_m * p.D_m;
  const uint64_t mn_b = pf_align256(SL * p.C_m * 2ULL);
  const uint64_t vg_b = pf_align256(SL * 2ULL * HD * 2ULL);
  const uint64_t hd_b = pf_align256(SL * HD * 2ULL);
  const uint64_t z_b = pf_align256(L2 * p.C_z * 2ULL);
  const uint64_t p_b = pf_align256(static_cast<uint64_t>(p.H_m) * L2 * 4ULL);
  const uint64_t db_b = pf_align256(static_cast<uint64_t>(p.H_m) * L2 * 2ULL);
  const uint64_t st_m_b = pf_align256(SL * 8ULL);

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* m_n = reinterpret_cast<bf*>(ws); ws += mn_b;
  bf* dm_n = reinterpret_cast<bf*>(ws); ws += mn_b;
  bf* vg = reinterpret_cast<bf*>(ws); ws += vg_b;
  bf* dvg = reinterpret_cast<bf*>(ws); ws += vg_b;
  bf* dy_buf = reinterpret_cast<bf*>(ws); ws += hd_b;
  bf* do_buf = reinterpret_cast<bf*>(ws); ws += hd_b;
  bf* z_n = reinterpret_cast<bf*>(ws); ws += z_b;
  bf* dz_tmp = reinterpret_cast<bf*>(ws); ws += z_b;
  float* p_hll = reinterpret_cast<float*>(ws); ws += p_b;
  float* dp_hll = reinterpret_cast<float*>(ws); ws += p_b;
  bf* bias_hll = reinterpret_cast<bf*>(ws); ws += db_b;
  bf* db_hll = reinterpret_cast<bf*>(ws); ws += db_b;
  bf* db_llh = reinterpret_cast<bf*>(ws); ws += db_b;
  float* st_m = reinterpret_cast<float*>(ws); ws += st_m_b;
  float* st_z = reinterpret_cast<float*>(ws);

  mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(L2, 65535ULL)), 256, 0, stream>>>(
      static_cast<const bf*>(z_in), z_n, st_z, L2, p.C_z,
      p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.ln_z_s, p.ln_z_b, p.eps_z);
  int32_t rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(L2), static_cast<int>(p.H_m), static_cast<int>(p.C_z),
      z_n, static_cast<int>(p.C_z), p.z_proj_w, static_cast<int>(p.C_z), db_llh, static_cast<int>(p.H_m));
  if (rc != AFM_PF_OK) return rc;
  mda_transpose_llh_hll_kernel<<<mda_grid256(static_cast<uint64_t>(p.H_m) * L2), 256, 0, stream>>>(
      db_llh, bias_hll, p.L, p.H_m);
  const unsigned hlg = static_cast<unsigned>(std::min<uint64_t>((static_cast<uint64_t>(p.H_m) * p.L + 7ULL) / 8ULL, 65535ULL));
  mda_pwa_row_softmax_kernel<<<hlg, 256, 0, stream>>>(
      bias_hll, seq_mask_u8, pair_mask_2d, p_hll, p.L, p.H_m, p.mask_bias);

  mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(SL, 65535ULL)), 256, 0, stream>>>(
      static_cast<const bf*>(m_in), m_n, st_m, SL, p.C_m,
      p.norm_m_kind, p.norm_m_scale, p.norm_m_offset, p.ln_m_s, p.ln_m_b, p.eps_m);
  rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(SL), static_cast<int>(2u * HD), static_cast<int>(p.C_m),
      m_n, static_cast<int>(p.C_m), p.w_vg, static_cast<int>(p.C_m), vg, static_cast<int>(2u * HD));
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nn_bf16(
      h, static_cast<int>(SL), static_cast<int>(HD), static_cast<int>(p.C_m),
      dm_out, static_cast<int>(p.C_m), p.w_o, static_cast<int>(HD), dy_buf, static_cast<int>(HD));
  if (rc != AFM_PF_OK) return rc;

  const unsigned slhg = static_cast<unsigned>(std::min<uint64_t>((SL * p.H_m + 7ULL) / 8ULL, 65535ULL));
  mda_pwa_gate_bwd_kernel<<<slhg, 256, 0, stream>>>(
      p_hll, vg, dy_buf, do_buf, dvg, p.N_msa, p.L, p.H_m, p.D_m);
  mda_pwa_dp_kernel<<<mda_grid256(static_cast<uint64_t>(p.H_m) * L2), 256, 0, stream>>>(
      do_buf, vg, seq_mask_u8, pair_mask_2d, dp_hll, p.N_msa, p.L, p.H_m, p.D_m);
  mda_pwa_softmax_bwd_kernel<<<hlg, 256, 0, stream>>>(
      p_hll, dp_hll, seq_mask_u8, pair_mask_2d, db_hll, p.L, p.H_m);
  mda_pwa_dv_kernel<<<slhg, 256, 0, stream>>>(
      p_hll, do_buf, dvg, p.N_msa, p.L, p.H_m, p.D_m);

  if (dz_in) {
    mda_transpose_hll_llh_kernel<<<mda_grid256(static_cast<uint64_t>(p.H_m) * L2), 256, 0, stream>>>(
        db_hll, db_llh, p.L, p.H_m);
    rc = pf_rm_gemm_nn_bf16(
        h, static_cast<int>(L2), static_cast<int>(p.C_z), static_cast<int>(p.H_m),
        db_llh, static_cast<int>(p.H_m), p.z_proj_w, static_cast<int>(p.C_z), dz_tmp, static_cast<int>(p.C_z));
    if (rc != AFM_PF_OK) return rc;
    mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(L2, 65535ULL)), 256, 0, stream>>>(
        static_cast<const bf*>(z_in), st_z, dz_tmp, nullptr, static_cast<bf*>(dz_in),
        L2, p.C_z, p.norm_z_kind, p.norm_z_scale, p.ln_z_s, accum_dz);
  }
  rc = pf_rm_gemm_nn_bf16(
      h, static_cast<int>(SL), static_cast<int>(p.C_m), static_cast<int>(2u * HD),
      dvg, static_cast<int>(2u * HD), p.w_vg, static_cast<int>(p.C_m), dm_n, static_cast<int>(p.C_m));
  if (rc != AFM_PF_OK) return rc;
  mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(SL, 65535ULL)), 256, 0, stream>>>(
      static_cast<const bf*>(m_in), st_m, dm_n, static_cast<const bf*>(dm_out), static_cast<bf*>(dm_in),
      SL, p.C_m, p.norm_m_kind, p.norm_m_scale, p.ln_m_s, 0u);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_msa_block_fwd_replay_launch(
    const PfMsaBlockBwdParams& p,
    const void* m_in, const void* z_in,
    const uint8_t* seq_mask_u8, const uint8_t* msa_mask_u8,
    const uint8_t* pair_mask_2d, const float* seq_weights_f32,
    void* m_out, void* z_out,
    void* scratch, uint64_t scratch_bytes,
    void* cublas_ws, uint64_t cublas_ws_bytes,
    int dev, cudaStream_t stream) noexcept {
  if (!m_in || !z_in || !m_out || !z_out || !scratch) return AFM_PF_ERR_INVALID_ARG;
  const uint64_t z_raw_b = static_cast<uint64_t>(p.opm.L) * p.opm.L * p.opm.C_z * 2ULL;
  const uint64_t m_raw_b = static_cast<uint64_t>(p.opm.N_msa) * p.opm.L * p.opm.C_m * 2ULL;
  const uint64_t z_b = pf_align256(z_raw_b);
  const uint64_t m_b = pf_align256(m_raw_b);
  if (scratch_bytes < 2ULL * z_b + m_b) return AFM_PF_ERR_OOM;
  auto* ws = static_cast<uint8_t*>(scratch);
  void* z_mid = ws; ws += z_b;
  void* z_cur = ws; ws += z_b;
  void* m_mid = ws; ws += m_b;
  uint64_t sub_rem = scratch_bytes - (2ULL * z_b + m_b);

  int32_t rc = AFM_PF_OK;
  auto run_m = [&](const void* z_src) -> int32_t {
    if (p.skip_m_update) {
      return (cudaMemcpyAsync(m_out, m_in, static_cast<size_t>(m_raw_b), cudaMemcpyDeviceToDevice, stream) == cudaSuccess)
                 ? AFM_PF_OK
                 : AFM_PF_ERR_CUDA;
    }
    int32_t r = pf_msa_pwa_fwd_launch(
        p.pwa, m_in, z_src, m_mid, seq_mask_u8, pair_mask_2d,
        ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (r != AFM_PF_OK) return r;
    return pf_trans_fwd_launch(
        p.msa_trans, m_mid, nullptr, m_out, nullptr,
        ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
  };
  if (p.opm_after_pwa) {
    rc = run_m(z_in);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_opm_fwd_launch(
        p.opm, m_out, z_in, z_mid, seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32,
        ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
  } else {
    rc = pf_opm_fwd_launch(
        p.opm, m_in, z_in, z_mid, seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32,
        ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = run_m(z_mid);
  }
  if (rc != AFM_PF_OK) return rc;
  const void* zp = z_mid;
  if (p.pair.has_tm) {
    rc = pf_trimul_fwd_launch(p.pair.tm_out, zp, z_cur, seq_mask_u8, pair_mask_2d, ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_trimul_fwd_launch(p.pair.tm_in, z_cur, z_mid, seq_mask_u8, pair_mask_2d, ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
  }
  if (p.pair.has_ta) {
    rc = pf_triattn_fwd_launch(p.pair.ta_start, zp, z_cur, seq_mask_u8, pair_mask_2d, ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_triattn_fwd_launch(p.pair.ta_end, z_cur, z_mid, seq_mask_u8, pair_mask_2d, ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
  }
  if (p.pair.has_pair_trans) {
    return pf_trans_fwd_launch(p.pair.pair_trans, zp, nullptr, z_out, nullptr, ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
  }
  return (cudaMemcpyAsync(z_out, zp, static_cast<size_t>(z_raw_b), cudaMemcpyDeviceToDevice, stream) == cudaSuccess)
             ? AFM_PF_OK
             : AFM_PF_ERR_CUDA;
}

int32_t pf_msa_block_bwd_launch(
    const PfMsaBlockBwdParams& p,
    const void* m_in, const void* z_in,
    const void* dm_out, const void* dz_out,
    void* dm_in, void* dz_in,
    const uint8_t* seq_mask_u8, const uint8_t* msa_mask_u8,
    const uint8_t* pair_mask_2d, const float* seq_weights_f32,
    void* scratch, uint64_t scratch_bytes,
    void* cublas_ws, uint64_t cublas_ws_bytes,
    int dev, cudaStream_t stream) noexcept {
  if (!m_in || !z_in || !dm_out || !dz_out || !dm_in || !dz_in || !scratch) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t z_raw_b = static_cast<uint64_t>(p.opm.L) * p.opm.L * p.opm.C_z * 2ULL;
  const uint64_t z_b = pf_align256(z_raw_b);
  const uint64_t m_b = pf_align256(static_cast<uint64_t>(p.opm.N_msa) * p.opm.L * p.opm.C_m * 2ULL);
  const uint64_t fixed = 6ULL * z_b + 3ULL * m_b;
  if (scratch_bytes <= fixed) return AFM_PF_ERR_OOM;
  auto* ws = static_cast<uint8_t*>(scratch);
  void* z_after_opm = ws; ws += z_b;
  void* sub_z1 = ws; ws += z_b;
  void* sub_z2 = ws; ws += z_b;
  void* sub_z3 = ws; ws += z_b;
  void* sub_z4 = ws; ws += z_b;
  void* dz_tmp = ws; ws += z_b;
  void* m_mid = ws; ws += m_b;
  void* m_post = ws; ws += m_b;
  void* dm_mid = ws; ws += m_b;
  uint64_t sub_rem = scratch_bytes - fixed;

  int32_t rc = AFM_PF_OK;
  // Replay forward stage order (AF3 vs Boltz-2/OF3).
  if (p.opm_after_pwa) {
    if (!p.skip_m_update) {
      rc = pf_msa_pwa_fwd_launch(p.pwa, m_in, z_in, m_mid, seq_mask_u8, pair_mask_2d, ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_trans_fwd_launch(p.msa_trans, m_mid, nullptr, m_post, nullptr, ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
      if (rc != AFM_PF_OK) return rc;
    }
    rc = pf_opm_fwd_launch(p.opm, p.skip_m_update ? m_in : m_post, z_in, z_after_opm, seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32, ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
  } else {
    rc = pf_opm_fwd_launch(p.opm, m_in, z_in, z_after_opm, seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32, ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    if (!p.skip_m_update) {
      rc = pf_msa_pwa_fwd_launch(p.pwa, m_in, z_after_opm, m_mid, seq_mask_u8, pair_mask_2d, ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
      if (rc != AFM_PF_OK) return rc;
    }
  }

  // Backward stage 1: reuse production pf_pair_block_bwd_internal (zero weight duplication!).
  rc = pf_pair_block_bwd_internal(
      p.pair, z_after_opm, nullptr, dz_out, nullptr, dz_in, nullptr,
      seq_mask_u8, pair_mask_2d, sub_z1, sub_z2, sub_z3, sub_z4, nullptr, nullptr,
      dz_tmp, nullptr, nullptr, ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
  if (rc != AFM_PF_OK) return rc;

  // Backward stage 2: reverse AF3 (MSATrans -> PWA -> OPM) or Boltz-2/OF3 (OPM -> MSATrans -> PWA).
  if (p.opm_after_pwa) {
    rc = pf_opm_bwd_launch(
        p.opm, p.skip_m_update ? m_in : m_post, dz_in, dm_mid, dz_tmp,
        seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32, 0u,
        ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    if (p.skip_m_update) {
      mda_add_bf16_kernel<<<mda_grid256(static_cast<uint64_t>(p.opm.N_msa) * p.opm.L * p.opm.C_m), 256, 0, stream>>>(
          static_cast<const bf*>(dm_out), static_cast<const bf*>(dm_mid), static_cast<bf*>(dm_in),
          static_cast<uint64_t>(p.opm.N_msa) * p.opm.L * p.opm.C_m);
      return (cudaMemcpyAsync(dz_in, dz_tmp, static_cast<size_t>(z_raw_b), cudaMemcpyDeviceToDevice, stream) == cudaSuccess)
                 ? AFM_PF_OK
                 : AFM_PF_ERR_CUDA;
    }
    mda_add_bf16_kernel<<<mda_grid256(static_cast<uint64_t>(p.opm.N_msa) * p.opm.L * p.opm.C_m), 256, 0, stream>>>(
        static_cast<const bf*>(dm_out), static_cast<const bf*>(dm_mid), static_cast<bf*>(m_post),
        static_cast<uint64_t>(p.opm.N_msa) * p.opm.L * p.opm.C_m);
    rc = pf_trans_swiglu_bwd_launch(
        p.msa_trans, m_mid, nullptr, nullptr, m_post, dm_mid, nullptr,
        ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_msa_pwa_bwd_launch(
        p.pwa, m_in, z_in, dm_mid, dm_in, dz_tmp, seq_mask_u8, pair_mask_2d, 1u,
        ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    return (cudaMemcpyAsync(dz_in, dz_tmp, static_cast<size_t>(z_raw_b), cudaMemcpyDeviceToDevice, stream) == cudaSuccess)
               ? AFM_PF_OK
               : AFM_PF_ERR_CUDA;
  } else {
    if (p.skip_m_update) {
      rc = pf_opm_bwd_launch(
          p.opm, m_in, dz_in, dm_mid, dz_tmp,
          seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32, 0u,
          ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
      if (rc != AFM_PF_OK) return rc;
      mda_add_bf16_kernel<<<mda_grid256(static_cast<uint64_t>(p.opm.N_msa) * p.opm.L * p.opm.C_m), 256, 0, stream>>>(
          static_cast<const bf*>(dm_out), static_cast<const bf*>(dm_mid), static_cast<bf*>(dm_in),
          static_cast<uint64_t>(p.opm.N_msa) * p.opm.L * p.opm.C_m);
      return (cudaMemcpyAsync(dz_in, dz_tmp, static_cast<size_t>(z_raw_b), cudaMemcpyDeviceToDevice, stream) == cudaSuccess)
                 ? AFM_PF_OK
                 : AFM_PF_ERR_CUDA;
    }
    rc = pf_trans_swiglu_bwd_launch(
        p.msa_trans, m_mid, nullptr, nullptr, dm_out, dm_mid, nullptr,
        ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_msa_pwa_bwd_launch(
        p.pwa, m_in, z_after_opm, dm_mid, dm_in, dz_in, seq_mask_u8, pair_mask_2d, 1u,
        ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_opm_bwd_launch(
        p.opm, m_in, dz_in, dm_in, dz_tmp,
        seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32, 1u,
        ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    return (cudaMemcpyAsync(dz_in, dz_tmp, static_cast<size_t>(z_raw_b), cudaMemcpyDeviceToDevice, stream) == cudaSuccess)
               ? AFM_PF_OK
               : AFM_PF_ERR_CUDA;
  }
}

static int32_t atom_window_block_run_impl(
    const PfAtomWindowBlockBwdParams& p,
    const void* a_in, const void* s_cond,
    const void* z_atom_in, const void* atom_pair_bias_in,
    const int32_t* q_window_start, const int32_t* k_window_start,
    const uint8_t* atom_mask_u8,
    void* a_out, const void* da_out,
    void* da_in, void* ds_cond_out, void* dz_atom_out, void* d_atom_pair_bias_out,
    bool do_bwd,
    void* scratch, uint64_t scratch_bytes,
    void* cublas_ws, uint64_t cublas_ws_bytes,
    int dev, cudaStream_t stream) noexcept {
  if (p.B == 0u || p.N_atoms == 0u || p.C_atom == 0u || p.H_a == 0u || p.D_a == 0u) return AFM_PF_OK;
  if (p.D_a > 64u) return AFM_PF_ERR_INVALID_ARG;
  if (!a_in || !s_cond || !scratch || !p.w_qkvg || !p.o_w || !p.ffn_w_ab || !p.ffn_w_out) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  // Reject custom q_window_start to prevent overlapping CTA write races / uncovered rows.
  if (q_window_start != nullptr) return AFM_PF_ERR_UNSUPPORTED;
  const uint32_t W = (p.W > 0u) ? p.W : ((p.N_atoms + 31u) / 32u);
  if (W < (p.N_atoms + 31u) / 32u) return AFM_PF_ERR_INVALID_ARG;
  const uint32_t Cc = (p.C_s_cond > 0u) ? p.C_s_cond : p.C_atom;
  const uint32_t Hf = (p.H_ffn > 0u) ? p.H_ffn : (2u * p.C_atom);
  const uint64_t need = pf_atom_window_block_bwd_scratch_bytes(
      p.B, p.N_atoms, W, p.C_atom, Cc, p.C_atompair, p.H_a, p.D_a, Hf,
      p.kv_mode, p.ffn_mode, p.precomp_bias);
  if (need == 0ULL) return AFM_PF_ERR_OVERFLOW;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t BN = static_cast<uint64_t>(p.B) * p.N_atoms;
  const uint64_t M_cond = p.s_cond_broadcast_b ? static_cast<uint64_t>(p.N_atoms) : BN;
  const uint32_t HD = p.H_a * p.D_a;
  const uint32_t ab_mult = (p.ffn_mode == 1u) ? 3u : 2u;
  const uint64_t win_elems = static_cast<uint64_t>(W) * 32ULL * 128ULL;

  const uint64_t a_b = pf_align256(BN * p.C_atom * 2ULL);
  const uint64_t c_b = pf_align256(BN * Cc * 2ULL);
  const uint64_t qkvg_b = pf_align256(BN * 4ULL * HD * 2ULL);
  const uint64_t hd_b = pf_align256(BN * HD * 2ULL);
  const uint64_t bias_b = pf_align256(win_elems * p.H_a * 2ULL);
  const uint64_t lse_b = pf_align256(BN * p.H_a * 4ULL);
  const uint64_t qkn_st_b = pf_align256(BN * 2ULL * p.H_a * 8ULL);
  const uint64_t st_b = pf_align256(BN * 8ULL);
  const uint64_t ab_b = pf_align256(BN * ab_mult * Hf * 2ULL);
  const uint64_t h_b = pf_align256(BN * Hf * 2ULL);
  const uint64_t z_b = (!p.precomp_bias && p.C_atompair > 0u) ? pf_align256(win_elems * p.C_atompair * 2ULL) : 0ULL;
  const uint64_t z_st_b = (!p.precomp_bias && p.C_atompair > 0u) ? pf_align256(win_elems * 8ULL) : 0ULL;

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* a_mid = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* a0 = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* u_q = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* g_q = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* beta = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* og_logits = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* y_tmp = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* d_a0 = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* d_tmp = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* d_a_mid = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* post_pre = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* ffn_og_buf = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* ffn_beta_buf = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* kv0 = (p.kv_mode != 0u) ? reinterpret_cast<bf*>(ws) : nullptr; if (p.kv_mode != 0u) ws += a_b;
  bf* v_kv = (p.kv_mode != 0u) ? reinterpret_cast<bf*>(ws) : nullptr; if (p.kv_mode != 0u) ws += a_b;
  bf* g_kv = (p.kv_mode != 0u) ? reinterpret_cast<bf*>(ws) : nullptr; if (p.kv_mode != 0u) ws += a_b;
  bf* d_kv = (p.kv_mode != 0u) ? reinterpret_cast<bf*>(ws) : nullptr; if (p.kv_mode != 0u) ws += a_b;
  bf* s_hat = reinterpret_cast<bf*>(ws); ws += c_b;
  bf* d_s_hat = reinterpret_cast<bf*>(ws); ws += c_b;
  bf* d_s_cond_acc = reinterpret_cast<bf*>(ws); ws += 2ULL * c_b;
  bf* qkvg_raw = reinterpret_cast<bf*>(ws); ws += qkvg_b;
  bf* qkvg = reinterpret_cast<bf*>(ws); ws += qkvg_b;
  bf* dqkvg = reinterpret_cast<bf*>(ws); ws += qkvg_b;
  bf* dqkvg_raw = reinterpret_cast<bf*>(ws); ws += qkvg_b;
  float* o_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * hd_b;
  float* do_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * hd_b;
  bf* dy_hd = reinterpret_cast<bf*>(ws); ws += hd_b;
  bf* bias_buf = reinterpret_cast<bf*>(ws); ws += bias_b;
  bf* dbias_buf = reinterpret_cast<bf*>(ws); ws += bias_b;
  bf* db_tmp = reinterpret_cast<bf*>(ws); ws += bias_b;
  float* lse_f32 = reinterpret_cast<float*>(ws); ws += lse_b;
  float* delta_f32 = reinterpret_cast<float*>(ws); ws += lse_b;
  float* qkn_st = reinterpret_cast<float*>(ws); ws += qkn_st_b;
  float* st_a = reinterpret_cast<float*>(ws); ws += st_b;
  float* st_kv = reinterpret_cast<float*>(ws); ws += st_b;
  float* st_s = reinterpret_cast<float*>(ws); ws += st_b;
  float* st_post = reinterpret_cast<float*>(ws); ws += st_b;
  bf* ab = reinterpret_cast<bf*>(ws); ws += ab_b;
  bf* dab = reinterpret_cast<bf*>(ws); ws += ab_b;
  bf* h_tmp = reinterpret_cast<bf*>(ws); ws += h_b;
  bf* z_n = z_b ? reinterpret_cast<bf*>(ws) : nullptr; ws += z_b;
  bf* dz_tmp = z_b ? reinterpret_cast<bf*>(ws) : nullptr; ws += z_b;
  float* st_z = z_st_b ? reinterpret_cast<float*>(ws) : nullptr;

  const int BN_i = static_cast<int>(BN);
  const int MC_i = static_cast<int>(M_cond);
  const int Ca_i = static_cast<int>(p.C_atom);
  const int Cc_i = static_cast<int>(Cc);
  const int HD_i = static_cast<int>(HD);
  const int Hf_i = static_cast<int>(Hf);
  const int ab_w_rows = static_cast<int>(ab_mult * Hf);
  const float scale = 1.0f / sqrtf(static_cast<float>(p.D_a));

  const bf* bias_src = static_cast<const bf*>(atom_pair_bias_in);
  int32_t rc = AFM_PF_OK;
  if (!p.precomp_bias) {
    if (!z_atom_in || !p.z_proj_w || p.C_atompair == 0u) return AFM_PF_ERR_INVALID_ARG;
    mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(win_elems, 65535ULL)), 256, 0, stream>>>(
        static_cast<const bf*>(z_atom_in), z_n, st_z, win_elems, p.C_atompair,
        p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.ln_z_s, p.ln_z_b, p.eps_z);
    rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(win_elems), static_cast<int>(p.H_a), static_cast<int>(p.C_atompair),
        z_n, static_cast<int>(p.C_atompair), p.z_proj_w, static_cast<int>(p.C_atompair),
        db_tmp, static_cast<int>(p.H_a));
    if (rc != AFM_PF_OK) return rc;
    // Transpose [W, 32*128, H] -> [W, H, 32*128].
    for (uint32_t w = 0u; w < W; ++w) {
      mda_transpose_2d_kernel<<<mda_grid256(4096ULL * p.H_a), 256, 0, stream>>>(
          db_tmp + static_cast<uint64_t>(w) * 4096ULL * p.H_a,
          bias_buf + static_cast<uint64_t>(w) * 4096ULL * p.H_a, 4096ULL, p.H_a);
    }
    bias_src = bias_buf;
  }

  // Dual-AdaLN attention input modulation (NONE / CHAINED / PARALLEL).
  mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
      static_cast<const bf*>(a_in), a0, st_a, BN, p.C_atom, AFM_PF_NORM_LN, 0u, 0u, nullptr, nullptr, p.eps_a);
  mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
      static_cast<const bf*>(s_cond), s_hat, st_s, M_cond, Cc, AFM_PF_NORM_LN, 1u, 0u,
      p.attn_s_ln_s, nullptr, p.eps_s);
  rc = pf_rm_gemm_nt_bf16(h, MC_i, Ca_i, Cc_i, s_hat, Cc_i, p.attn_g_w, Cc_i, og_logits, Ca_i);
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nt_bf16(h, MC_i, Ca_i, Cc_i, s_hat, Cc_i, p.attn_b_w, Cc_i, beta, Ca_i);
  if (rc != AFM_PF_OK) return rc;
  mda_adaln_fwd_bcast_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
      a0, og_logits, p.attn_g_b, beta, u_q, g_q, p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);

  if (p.kv_mode == 0u) {
    rc = pf_rm_gemm_nt_bf16(h, BN_i, 4 * HD_i, Ca_i, u_q, Ca_i, p.w_qkvg, Ca_i, qkvg_raw, 4 * HD_i);
    if (rc != AFM_PF_OK) return rc;
  } else {
    const bf* kv_src = (p.kv_mode == 1u) ? u_q : static_cast<const bf*>(a_in);
    mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
        kv_src, kv0, st_kv, BN, p.C_atom, AFM_PF_NORM_LN, 0u, 0u, nullptr, nullptr, p.eps_a);
    mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
        static_cast<const bf*>(s_cond), s_hat, st_s, M_cond, Cc, AFM_PF_NORM_LN, 1u, 0u,
        p.kv_s_ln_s, nullptr, p.eps_s);
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Ca_i, Cc_i, s_hat, Cc_i, p.kv_g_w, Cc_i, og_logits, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Ca_i, Cc_i, s_hat, Cc_i, p.kv_b_w, Cc_i, beta, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    mda_adaln_fwd_bcast_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
        kv0, og_logits, p.kv_g_b, beta, v_kv, g_kv, p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);
    // Project Q and G from u_q, K and V from v_kv into packed qkvg_raw [BN, 4*HD].
    const auto* wq = static_cast<const bf*>(p.w_qkvg);
    rc = pf_rm_gemm_nt_bf16(h, BN_i, HD_i, Ca_i, u_q, Ca_i, wq, Ca_i, qkvg_raw, 4 * HD_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, BN_i, 2 * HD_i, Ca_i, v_kv, Ca_i, wq + static_cast<uint64_t>(HD) * Ca_i, Ca_i, qkvg_raw + HD, 4 * HD_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, BN_i, HD_i, Ca_i, u_q, Ca_i, wq + static_cast<uint64_t>(3u * HD) * Ca_i, Ca_i, qkvg_raw + 3ULL * HD, 4 * HD_i);
    if (rc != AFM_PF_OK) return rc;
  }
  if (p.q_b || p.g_b) {
    mda_add_qkvg_bias_kernel<<<mda_grid256(BN * HD), 256, 0, stream>>>(
        qkvg_raw, p.q_b, p.g_b, BN, HD, 4u);
  }
  const bf* qkvg_use = qkvg_raw;
  if (p.has_qk_norm) {
    const unsigned qkg = static_cast<unsigned>(std::min<uint64_t>((2ULL * BN * p.H_a + 7ULL) / 8ULL, 65535ULL));
    mda_qk_norm_fwd_kernel<<<qkg, 256, 0, stream>>>(
        qkvg_raw, qkvg, qkn_st, BN, p.H_a, p.D_a, 4u, AFM_PF_NORM_LN,
        p.q_norm_s, p.q_norm_b, p.k_norm_s, p.k_norm_b, p.eps_qk);
    mda_copy_vg_out_kernel<<<mda_grid256(BN * 2ULL * HD), 256, 0, stream>>>(
        qkvg_raw, qkvg, BN, HD, 4u);
    qkvg_use = qkvg;
  }

  const unsigned aw_fwd_g = static_cast<unsigned>((static_cast<uint64_t>(p.B) * p.H_a * W * 32ULL + 3ULL) / 4ULL);
  mda_aw_attn_fwd_kernel<<<aw_fwd_g, 128, 0, stream>>>(
      qkvg_use, bias_src, q_window_start, k_window_start, atom_mask_u8, o_f32, lse_f32,
      p.B, p.N_atoms, W, p.H_a, p.D_a, p.clamp_k_window, p.zero_invalid_queries, p.mask_batch_stride, scale);
  mda_attn_gate_fwd_kernel<<<mda_grid256(BN * HD), 256, 0, stream>>>(
      o_f32, qkvg_use, dy_hd, BN, HD, p.has_gate, 4u);
  rc = pf_rm_gemm_nt_bf16(h, BN_i, Ca_i, HD_i, dy_hd, HD_i, p.o_w, HD_i, y_tmp, Ca_i);
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nt_bf16(h, MC_i, Ca_i, Cc_i, s_cond, Cc_i, p.attn_og_w, Cc_i, og_logits, Ca_i);
  if (rc != AFM_PF_OK) return rc;
  mda_og_fwd_res_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
      static_cast<const bf*>(a_in), y_tmp, og_logits, p.attn_og_b, p.o_b,
      a_mid, p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);

  if (!do_bwd) {
    mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
        a_mid, d_a0, st_post, BN, p.C_atom, AFM_PF_NORM_LN, 0u, 0u, nullptr, nullptr, p.eps_a);
    mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
        static_cast<const bf*>(s_cond), d_s_hat, st_s, M_cond, Cc, AFM_PF_NORM_LN, 1u, 0u,
        p.ffn_s_ln_s, nullptr, p.eps_s);
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Ca_i, Cc_i, d_s_hat, Cc_i, p.ffn_g_w, Cc_i, og_logits, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Ca_i, Cc_i, d_s_hat, Cc_i, p.ffn_b_w, Cc_i, beta, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    mda_adaln_fwd_bcast_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
        d_a0, og_logits, p.ffn_g_b, beta, d_tmp, nullptr, p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);
    rc = pf_rm_gemm_nt_bf16(h, BN_i, ab_w_rows, Ca_i, d_tmp, Ca_i, p.ffn_w_ab, Ca_i, ab, ab_w_rows);
    if (rc != AFM_PF_OK) return rc;
    mda_ffn_act_kernel<<<mda_grid256(BN * Hf), 256, 0, stream>>>(ab, h_tmp, BN, Hf, p.ffn_mode);
    rc = pf_rm_gemm_nt_bf16(h, BN_i, Ca_i, Hf_i, h_tmp, Hf_i, p.ffn_w_out, Hf_i, y_tmp, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Ca_i, Cc_i, s_cond, Cc_i, p.ffn_og_w, Cc_i, og_logits, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    bf* res_dst = p.has_post_ln ? post_pre : static_cast<bf*>(a_out);
    mda_og_fwd_res_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
        a_mid, y_tmp, og_logits, p.ffn_og_b, nullptr, res_dst, p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);
    if (p.has_post_ln) {
      mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
          post_pre, static_cast<bf*>(a_out), st_post, BN, p.C_atom, AFM_PF_NORM_LN, 1u, 1u,
          p.post_ln_s, p.post_ln_b, p.eps_post);
    }
    if (p.zero_invalid_queries) {
      mda_mask_zero_rows_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
          static_cast<bf*>(a_out), atom_mask_u8, p.B, p.N_atoms, p.C_atom, p.mask_batch_stride);
    }
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  // ---- BACKWARD: FFN -> Attn (local 32x128 query-owned dQ/dBias + key-owned dK/dV) ----
  const bf* d_post = static_cast<const bf*>(da_out);
  {
    bf* ffn_a0 = d_a0;
    bf* ffn_amod = d_tmp;
    bf* ffn_ga = d_a_mid;
    bf* ffn_og = ffn_og_buf;
    bf* ffn_beta = ffn_beta_buf;
    bf* ffn_y = dqkvg_raw;
    mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
        a_mid, ffn_a0, st_post, BN, p.C_atom, AFM_PF_NORM_LN, 0u, 0u, nullptr, nullptr, p.eps_a);
    mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
        static_cast<const bf*>(s_cond), d_s_hat, st_s, M_cond, Cc, AFM_PF_NORM_LN, 1u, 0u,
        p.ffn_s_ln_s, nullptr, p.eps_s);
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Ca_i, Cc_i, d_s_hat, Cc_i, p.ffn_g_w, Cc_i, ffn_og, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Ca_i, Cc_i, d_s_hat, Cc_i, p.ffn_b_w, Cc_i, ffn_beta, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    mda_adaln_fwd_bcast_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
        ffn_a0, ffn_og, p.ffn_g_b, ffn_beta, ffn_amod, ffn_ga, p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);
    rc = pf_rm_gemm_nt_bf16(h, BN_i, ab_w_rows, Ca_i, ffn_amod, Ca_i, p.ffn_w_ab, Ca_i, ab, ab_w_rows);
    if (rc != AFM_PF_OK) return rc;
    mda_ffn_act_kernel<<<mda_grid256(BN * Hf), 256, 0, stream>>>(ab, h_tmp, BN, Hf, p.ffn_mode);
    rc = pf_rm_gemm_nt_bf16(h, BN_i, Ca_i, Hf_i, h_tmp, Hf_i, p.ffn_w_out, Hf_i, ffn_y, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(h, MC_i, Ca_i, Cc_i, s_cond, Cc_i, p.ffn_og_w, Cc_i, ffn_og, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    if (p.has_post_ln) {
      mda_og_fwd_res_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
          a_mid, ffn_y, ffn_og, p.ffn_og_b, nullptr, post_pre, p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);
      mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
          post_pre, ffn_amod, reinterpret_cast<float*>(do_f32), BN, p.C_atom, AFM_PF_NORM_LN, 1u, 1u,
          p.post_ln_s, p.post_ln_b, p.eps_post);
      mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
          post_pre, reinterpret_cast<float*>(do_f32), static_cast<const bf*>(da_out), nullptr, ffn_amod,
          BN, p.C_atom, AFM_PF_NORM_LN, 1u, p.post_ln_s, 0u);
      d_post = ffn_amod;
    }
    if (p.zero_invalid_queries && atom_mask_u8) {
      mda_copy_mask_zero_rows_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
          d_post, ffn_amod, atom_mask_u8, p.B, p.N_atoms, p.C_atom, p.mask_batch_stride);
      d_post = ffn_amod;
    }
    mda_og_bwd_bcast_kernel<<<mda_grid256(M_cond * p.C_atom), 256, 0, stream>>>(
        d_post, ffn_y, ffn_og, p.ffn_og_b, nullptr, post_pre,
        ds_cond_out ? ffn_beta : nullptr, p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);
    if (ds_cond_out) {
      rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Ca_i, ffn_beta, Ca_i, p.ffn_og_w, Cc_i, d_s_cond_acc, Cc_i);
      if (rc != AFM_PF_OK) return rc;
    }
    rc = pf_rm_gemm_nn_bf16(h, BN_i, Hf_i, Ca_i, post_pre, Ca_i, p.ffn_w_out, Hf_i, h_tmp, Hf_i);
    if (rc != AFM_PF_OK) return rc;
    mda_ffn_bwd_kernel<<<mda_grid256(BN * Hf), 256, 0, stream>>>(ab, h_tmp, dab, BN, Hf, p.ffn_mode);
    rc = pf_rm_gemm_nn_bf16(h, BN_i, Ca_i, ab_w_rows, dab, ab_w_rows, p.ffn_w_ab, Ca_i, ffn_y, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    mda_adaln_bwd_bcast_kernel<<<mda_grid256(M_cond * p.C_atom), 256, 0, stream>>>(
        ffn_y, ffn_a0, ffn_ga, post_pre,
        ds_cond_out ? ffn_og : nullptr, ds_cond_out ? ffn_beta : nullptr,
        p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);
    if (ds_cond_out) {
      rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Ca_i, ffn_og, Ca_i, p.ffn_g_w, Cc_i, d_s_hat, Cc_i);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Ca_i, ffn_beta, Ca_i, p.ffn_b_w, Cc_i, d_s_hat, Cc_i, 1.0f, 1.0f);
      if (rc != AFM_PF_OK) return rc;
      mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
          static_cast<const bf*>(s_cond), st_s, d_s_hat, nullptr, d_s_cond_acc,
          M_cond, Cc, AFM_PF_NORM_LN, 1u, p.ffn_s_ln_s, 1u);
    }
    mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
        a_mid, st_post, post_pre, d_post, d_a_mid, BN, p.C_atom, AFM_PF_NORM_LN, 0u, nullptr, 0u);
  }

  // Attention backward (re-run attn s_hat stats if ds_cond needed).
  mda_og_bwd_bcast_kernel<<<mda_grid256(M_cond * p.C_atom), 256, 0, stream>>>(
      d_a_mid, y_tmp, og_logits, p.attn_og_b, p.o_b, d_tmp,
      ds_cond_out ? beta : nullptr, p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);
  if (ds_cond_out) {
    rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Ca_i, beta, Ca_i, p.attn_og_w, Cc_i, d_s_cond_acc, Cc_i, 1.0f, 1.0f);
    if (rc != AFM_PF_OK) return rc;
  }
  rc = pf_rm_gemm_nn_bf16(h, BN_i, HD_i, Ca_i, d_tmp, Ca_i, p.o_w, HD_i, dy_hd, HD_i);
  if (rc != AFM_PF_OK) return rc;
  const unsigned gate_g = static_cast<unsigned>(std::min<uint64_t>((BN * p.H_a + 7ULL) / 8ULL, 65535ULL));
  mda_attn_gate_bwd_delta_kernel<<<gate_g, 256, 0, stream>>>(
      dy_hd, qkvg_use, o_f32, do_f32, dqkvg, delta_f32, BN, p.N_atoms, p.H_a, p.D_a, p.has_gate, 4u);
  const unsigned dqdb_g = static_cast<unsigned>((static_cast<uint64_t>(W) * p.H_a * 32ULL + 3ULL) / 4ULL);
  mda_aw_bwd_dq_db_kernel<<<dqdb_g, 128, 0, stream>>>(
      qkvg_use, bias_src, do_f32, lse_f32, delta_f32, q_window_start, k_window_start, atom_mask_u8,
      dqkvg, (d_atom_pair_bias_out || (!p.precomp_bias && dz_atom_out)) ? dbias_buf : nullptr,
      p.B, p.N_atoms, W, p.H_a, p.D_a, p.clamp_k_window, p.zero_invalid_queries, p.mask_batch_stride, scale);
  const unsigned dkv_g = static_cast<unsigned>((static_cast<uint64_t>(p.B) * p.H_a * p.N_atoms + 3ULL) / 4ULL);
  mda_aw_bwd_dkv_kernel<<<dkv_g, 128, 0, stream>>>(
      qkvg_use, bias_src, do_f32, lse_f32, delta_f32, q_window_start, k_window_start, atom_mask_u8,
      dqkvg, p.B, p.N_atoms, W, p.H_a, p.D_a, p.clamp_k_window, p.zero_invalid_queries, p.mask_batch_stride, scale);

  if (d_atom_pair_bias_out) {
    mda_accum_bf16_inplace_kernel<<<mda_grid256(win_elems * p.H_a), 256, 0, stream>>>(
        static_cast<bf*>(d_atom_pair_bias_out), dbias_buf, win_elems * p.H_a, p.accum_dbias);
  }
  if (!p.precomp_bias && dz_atom_out) {
    for (uint32_t w = 0u; w < W; ++w) {
      mda_transpose_2d_kernel<<<mda_grid256(4096ULL * p.H_a), 256, 0, stream>>>(
          dbias_buf + static_cast<uint64_t>(w) * 4096ULL * p.H_a,
          db_tmp + static_cast<uint64_t>(w) * 4096ULL * p.H_a, p.H_a, 4096ULL);
    }
    rc = pf_rm_gemm_nn_bf16(
        h, static_cast<int>(win_elems), static_cast<int>(p.C_atompair), static_cast<int>(p.H_a),
        db_tmp, static_cast<int>(p.H_a), p.z_proj_w, static_cast<int>(p.C_atompair),
        dz_tmp, static_cast<int>(p.C_atompair));
    if (rc != AFM_PF_OK) return rc;
    mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(win_elems, 65535ULL)), 256, 0, stream>>>(
        static_cast<const bf*>(z_atom_in), st_z, dz_tmp, nullptr, static_cast<bf*>(dz_atom_out),
        win_elems, p.C_atompair, p.norm_z_kind, p.norm_z_scale, p.ln_z_s, p.accum_dz_atom);
  }

  const bf* dqkvg_proj = dqkvg;
  if (p.has_qk_norm) {
    const unsigned qkg = static_cast<unsigned>(std::min<uint64_t>((2ULL * BN * p.H_a + 7ULL) / 8ULL, 65535ULL));
    mda_qk_norm_bwd_kernel<<<qkg, 256, 0, stream>>>(
        qkvg_raw, qkn_st, dqkvg, dqkvg_raw, BN, p.H_a, p.D_a, 4u, AFM_PF_NORM_LN,
        p.q_norm_s, p.k_norm_s);
    mda_copy_vg_out_kernel<<<mda_grid256(BN * 2ULL * HD), 256, 0, stream>>>(
        dqkvg, dqkvg_raw, BN, HD, 4u);
    dqkvg_proj = dqkvg_raw;
  }

  if (p.kv_mode == 0u) {
    rc = pf_rm_gemm_nn_bf16(h, BN_i, Ca_i, 4 * HD_i, dqkvg_proj, 4 * HD_i, p.w_qkvg, Ca_i, u_q, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    mda_adaln_bwd_bcast_kernel<<<mda_grid256(M_cond * p.C_atom), 256, 0, stream>>>(
        u_q, a0, g_q, d_a0, ds_cond_out ? og_logits : nullptr, ds_cond_out ? beta : nullptr,
        p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);
    if (ds_cond_out) {
      rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Ca_i, og_logits, Ca_i, p.attn_g_w, Cc_i, d_s_hat, Cc_i);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Ca_i, beta, Ca_i, p.attn_b_w, Cc_i, d_s_hat, Cc_i, 1.0f, 1.0f);
      if (rc != AFM_PF_OK) return rc;
      mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
          static_cast<const bf*>(s_cond), s_hat, st_s, M_cond, Cc, AFM_PF_NORM_LN, 1u, 0u, p.attn_s_ln_s, nullptr, p.eps_s);
      mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
          static_cast<const bf*>(s_cond), st_s, d_s_hat, nullptr, d_s_cond_acc,
          M_cond, Cc, AFM_PF_NORM_LN, 1u, p.attn_s_ln_s, 1u);
      mda_accum_bf16_inplace_kernel<<<mda_grid256(M_cond * Cc), 256, 0, stream>>>(
          static_cast<bf*>(ds_cond_out), d_s_cond_acc, M_cond * Cc, p.accum_ds_cond);
    }
    mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
        static_cast<const bf*>(a_in), st_a, d_a0, d_a_mid, static_cast<bf*>(da_in),
        BN, p.C_atom, AFM_PF_NORM_LN, 0u, nullptr, 0u);
  } else {
    const auto* wq = static_cast<const bf*>(p.w_qkvg);
    // d_uq from Q and G, d_vkv from K and V.
    rc = pf_rm_gemm_nn_bf16(h, BN_i, Ca_i, HD_i, dqkvg_proj, 4 * HD_i, wq, Ca_i, d_tmp, Ca_i);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nn_bf16(h, BN_i, Ca_i, HD_i, dqkvg_proj + 3ULL * HD, 4 * HD_i, wq + static_cast<uint64_t>(3u * HD) * Ca_i, Ca_i, d_tmp, Ca_i, 1.0f, 1.0f);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nn_bf16(h, BN_i, Ca_i, 2 * HD_i, dqkvg_proj + HD, 4 * HD_i, wq + static_cast<uint64_t>(HD) * Ca_i, Ca_i, d_kv, Ca_i);
    if (rc != AFM_PF_OK) return rc;

    mda_adaln_bwd_bcast_kernel<<<mda_grid256(M_cond * p.C_atom), 256, 0, stream>>>(
        d_kv, kv0, g_kv, v_kv, ds_cond_out ? og_logits : nullptr, ds_cond_out ? beta : nullptr,
        p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);
    if (ds_cond_out) {
      rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Ca_i, og_logits, Ca_i, p.kv_g_w, Cc_i, d_s_hat, Cc_i);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Ca_i, beta, Ca_i, p.kv_b_w, Cc_i, d_s_hat, Cc_i, 1.0f, 1.0f);
      if (rc != AFM_PF_OK) return rc;
      mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
          static_cast<const bf*>(s_cond), s_hat, st_s, M_cond, Cc, AFM_PF_NORM_LN, 1u, 0u, p.kv_s_ln_s, nullptr, p.eps_s);
      mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
          static_cast<const bf*>(s_cond), st_s, d_s_hat, nullptr, d_s_cond_acc,
          M_cond, Cc, AFM_PF_NORM_LN, 1u, p.kv_s_ln_s, 1u);
    }
    const bf* kv_src = (p.kv_mode == 1u) ? u_q : static_cast<const bf*>(a_in);
    mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
        kv_src, st_kv, v_kv, nullptr, d_kv, BN, p.C_atom, AFM_PF_NORM_LN, 0u, nullptr, 0u);
    if (p.kv_mode == 1u) {
      mda_add_bf16_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(d_tmp, d_kv, d_tmp, BN * p.C_atom);
    }
    mda_adaln_bwd_bcast_kernel<<<mda_grid256(M_cond * p.C_atom), 256, 0, stream>>>(
        d_tmp, a0, g_q, d_a0, ds_cond_out ? og_logits : nullptr, ds_cond_out ? beta : nullptr,
        p.B, p.N_atoms, p.C_atom, p.s_cond_broadcast_b);
    if (ds_cond_out) {
      rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Ca_i, og_logits, Ca_i, p.attn_g_w, Cc_i, d_s_hat, Cc_i);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nn_bf16(h, MC_i, Cc_i, Ca_i, beta, Ca_i, p.attn_b_w, Cc_i, d_s_hat, Cc_i, 1.0f, 1.0f);
      if (rc != AFM_PF_OK) return rc;
      mda_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
          static_cast<const bf*>(s_cond), s_hat, st_s, M_cond, Cc, AFM_PF_NORM_LN, 1u, 0u, p.attn_s_ln_s, nullptr, p.eps_s);
      mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(M_cond, 65535ULL)), 256, 0, stream>>>(
          static_cast<const bf*>(s_cond), st_s, d_s_hat, nullptr, d_s_cond_acc,
          M_cond, Cc, AFM_PF_NORM_LN, 1u, p.attn_s_ln_s, 1u);
      mda_accum_bf16_inplace_kernel<<<mda_grid256(M_cond * Cc), 256, 0, stream>>>(
          static_cast<bf*>(ds_cond_out), d_s_cond_acc, M_cond * Cc, p.accum_ds_cond);
    }
    mda_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
        static_cast<const bf*>(a_in), st_a, d_a0, d_a_mid, static_cast<bf*>(da_in),
        BN, p.C_atom, AFM_PF_NORM_LN, 0u, nullptr, 0u);
    if (p.kv_mode == 2u) {
      mda_add_bf16_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
          static_cast<const bf*>(da_in), d_kv, static_cast<bf*>(da_in), BN * p.C_atom);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_atom_window_block_fwd_replay_launch(
    const PfAtomWindowBlockBwdParams& p, const void* a_in, const void* s_cond,
    const void* z_atom_in, const void* atom_pair_bias_in,
    const int32_t* q_window_start, const int32_t* k_window_start,
    const uint8_t* atom_mask_u8, void* a_out,
    void* scratch, uint64_t scratch_bytes, void* cublas_ws, uint64_t cublas_ws_bytes,
    int dev, cudaStream_t stream) noexcept {
  return atom_window_block_run_impl(
      p, a_in, s_cond, z_atom_in, atom_pair_bias_in, q_window_start, k_window_start, atom_mask_u8,
      a_out, nullptr, nullptr, nullptr, nullptr, nullptr, false,
      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
}

int32_t pf_atom_window_block_bwd_launch(
    const PfAtomWindowBlockBwdParams& p, const void* a_in, const void* s_cond,
    const void* z_atom_in, const void* atom_pair_bias_in,
    const int32_t* q_window_start, const int32_t* k_window_start,
    const uint8_t* atom_mask_u8, const void* da_out,
    void* da_in, void* ds_cond_out, void* dz_atom_out, void* d_atom_pair_bias_out,
    void* scratch, uint64_t scratch_bytes, void* cublas_ws, uint64_t cublas_ws_bytes,
    int dev, cudaStream_t stream) noexcept {
  return atom_window_block_run_impl(
      p, a_in, s_cond, z_atom_in, atom_pair_bias_in, q_window_start, k_window_start, atom_mask_u8,
      nullptr, da_out, da_in, ds_cond_out, dz_atom_out, d_atom_pair_bias_out, true,
      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
}

static int32_t atom_swa_block_run_impl(
    const PfAtomSwaBlockBwdParams& p,
    const void* a_in, const void* mod_or_ccond,
    const void* rope_cos, const void* rope_sin, const uint8_t* atom_mask_u8,
    void* a_out, const void* da_out, void* da_in, void* dmod_or_dccond_out,
    bool do_bwd,
    void* scratch, uint64_t scratch_bytes,
    void* cublas_ws, uint64_t cublas_ws_bytes,
    int dev, cudaStream_t stream) noexcept {
  if (p.B == 0u || p.N_atoms == 0u || p.C_atom == 0u || p.H_a == 0u || p.D_a == 0u) return AFM_PF_OK;
  if (p.D_a > 64u || (p.D_a & 1u) != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (p.ffn_mode > 2u) return AFM_PF_ERR_INVALID_ARG;
  if (p.ffn_mode == 1u) return AFM_PF_ERR_UNSUPPORTED;
  if (p.rope_width > 0u) {
    const uint32_t half_d = p.D_a >> 1;
    const bool ok_w =
        (p.rope_layout == 1u) ? (p.rope_width == p.D_a) :
        (p.rope_layout == 2u) ? (p.rope_width == half_d) :
        (p.rope_width == half_d || p.rope_width == p.D_a);
    if (!ok_w) return AFM_PF_ERR_INVALID_ARG;
  }
  if (!a_in || !mod_or_ccond || !scratch || !p.w_qkv || !p.o_w || !p.ffn_w_gate_up || !p.ffn_w_down) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.mod_is_precomputed && !p.mod_w) return AFM_PF_ERR_INVALID_ARG;
  const uint32_t Cc = (p.C_cond > 0u) ? p.C_cond : p.C_atom;
  const uint32_t Hf = (p.H_ffn > 0u) ? p.H_ffn : (2u * p.C_atom);
  const uint64_t need = pf_atom_swa_block_bwd_scratch_bytes(
      p.B, p.N_atoms, p.C_atom, Cc, p.H_a, p.D_a, Hf,
      p.has_gate, p.mod_is_precomputed, p.mod_broadcast_b);
  if (need == 0ULL) return AFM_PF_ERR_OVERFLOW;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t BN = static_cast<uint64_t>(p.B) * p.N_atoms;
  const uint64_t U = p.mod_broadcast_b ? static_cast<uint64_t>(p.N_atoms) : BN;
  const uint32_t HD = p.H_a * p.D_a;
  const uint32_t qkv_mult = p.has_gate ? 4u : 3u;
  const uint64_t a_b = pf_align256(BN * p.C_atom * 2ULL);
  const uint64_t mod_b = pf_align256(U * 6ULL * p.C_atom * 2ULL);
  const uint64_t c_b = pf_align256(U * Cc * 2ULL);
  const uint64_t qkv_b = pf_align256(BN * qkv_mult * HD * 2ULL);
  const uint64_t hd_b = pf_align256(BN * HD * 2ULL);
  const uint64_t lse_b = pf_align256(BN * p.H_a * 4ULL);
  const uint64_t qkn_st_b = pf_align256(BN * 2ULL * p.H_a * 8ULL);
  const uint64_t st_b = pf_align256(BN * 8ULL);
  const uint64_t ab_b = pf_align256(BN * 2ULL * Hf * 2ULL);

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* u_msa = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* a_mid = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* u_mlp = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* delta_msa = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* delta_mlp = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* d_tmp = reinterpret_cast<bf*>(ws); ws += a_b;
  bf* mod_buf = reinterpret_cast<bf*>(ws); ws += mod_b;
  bf* dmod_buf = (!p.mod_is_precomputed) ? reinterpret_cast<bf*>(ws) : nullptr;
  if (!p.mod_is_precomputed) ws += mod_b;
  bf* c_silu = (!p.mod_is_precomputed) ? reinterpret_cast<bf*>(ws) : nullptr;
  if (!p.mod_is_precomputed) ws += c_b;
  bf* qkv_raw = reinterpret_cast<bf*>(ws); ws += qkv_b;
  bf* qkv_rope = reinterpret_cast<bf*>(ws); ws += qkv_b;
  bf* dqkv_rope = reinterpret_cast<bf*>(ws); ws += qkv_b;
  bf* dqkv_raw = reinterpret_cast<bf*>(ws); ws += qkv_b;
  float* o_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * hd_b;
  float* do_f32 = reinterpret_cast<float*>(ws); ws += 2ULL * hd_b;
  bf* dy_hd = reinterpret_cast<bf*>(ws); ws += hd_b;
  float* lse_f32 = reinterpret_cast<float*>(ws); ws += lse_b;
  float* delta_f32 = reinterpret_cast<float*>(ws); ws += lse_b;
  float* qkn_st = reinterpret_cast<float*>(ws); ws += qkn_st_b;
  float* st_msa = reinterpret_cast<float*>(ws); ws += st_b;
  float* st_mlp = reinterpret_cast<float*>(ws); ws += st_b;
  bf* ab = reinterpret_cast<bf*>(ws); ws += ab_b;
  bf* dab = reinterpret_cast<bf*>(ws); ws += ab_b;
  bf* h_tmp = reinterpret_cast<bf*>(ws);

  const int BN_i = static_cast<int>(BN);
  const int U_i = static_cast<int>(U);
  const int Ca_i = static_cast<int>(p.C_atom);
  const int Cc_i = static_cast<int>(Cc);
  const int HD_i = static_cast<int>(HD);
  const int Hf_i = static_cast<int>(Hf);
  const float scale = 1.0f / sqrtf(static_cast<float>(p.D_a));

  const bf* mod_use = static_cast<const bf*>(mod_or_ccond);
  const uint8_t precomp_mod_silu = (p.mod_is_precomputed && p.mod_silu) ? 1u : 0u;
  int32_t rc = AFM_PF_OK;
  if (!p.mod_is_precomputed) {
    const bf* c_in = static_cast<const bf*>(mod_or_ccond);
    if (p.mod_silu) {
      mda_silu_fwd_kernel<<<mda_grid256(U * Cc), 256, 0, stream>>>(c_in, c_silu, U * Cc);
      c_in = c_silu;
    }
    rc = pf_rm_gemm_nt_bf16(h, U_i, 6 * Ca_i, Cc_i, c_in, Cc_i, p.mod_w, Cc_i, mod_buf, 6 * Ca_i);
    if (rc != AFM_PF_OK) return rc;
    if (p.mod_b) {
      mda_add_bias_bf16_kernel<<<mda_grid256(U * 6ULL * p.C_atom), 256, 0, stream>>>(
          mod_buf, p.mod_b, U, 6u * p.C_atom);
    }
    mod_use = mod_buf;
  }

  // Forward MSA + MLP
  mda_swa_mod_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
      static_cast<const bf*>(a_in), mod_use, atom_mask_u8, u_msa, st_msa,
      p.B, p.N_atoms, p.C_atom, 0u, 1u, p.mod_broadcast_b, precomp_mod_silu, p.zero_invalid_queries, p.mask_batch_stride, p.eps);
  rc = pf_rm_gemm_nt_bf16(h, BN_i, static_cast<int>(qkv_mult * HD), Ca_i, u_msa, Ca_i, p.w_qkv, Ca_i, qkv_raw, static_cast<int>(qkv_mult * HD));
  if (rc != AFM_PF_OK) return rc;
  if (p.q_b || p.g_b) {
    mda_add_qkvg_bias_kernel<<<mda_grid256(BN * HD), 256, 0, stream>>>(qkv_raw, p.q_b, p.g_b, BN, HD, qkv_mult);
  }
  const unsigned qkg = static_cast<unsigned>(std::min<uint64_t>((2ULL * BN * p.H_a + 3ULL) / 4ULL, 65535ULL));
  mda_swa_qk_rmsnorm_rope_fwd_kernel<<<qkg, 128, 0, stream>>>(
      qkv_raw, qkv_rope, qkn_st, rope_cos, rope_sin, p.q_norm_s, p.k_norm_s,
      BN, p.N_atoms, p.H_a, p.D_a, qkv_mult, p.rope_broadcast_b, p.rope_is_bf16,
      p.rope_layout, p.rope_width, p.qk_norm, p.eps_qk);
  mda_copy_vg_out_kernel<<<mda_grid256(BN * static_cast<uint64_t>(qkv_mult - 2u) * HD), 256, 0, stream>>>(
      qkv_raw, qkv_rope, BN, HD, qkv_mult);
  const unsigned sg = static_cast<unsigned>((BN * p.H_a + 3ULL) / 4ULL);
  mda_swa_attn_fwd_kernel<<<sg, 128, 0, stream>>>(
      qkv_rope, atom_mask_u8, o_f32, lse_f32,
      p.B, p.N_atoms, p.H_a, p.D_a, qkv_mult, p.half_window, p.zero_invalid_queries, p.mask_batch_stride, scale);
  mda_attn_gate_fwd_kernel<<<mda_grid256(BN * HD), 256, 0, stream>>>(
      o_f32, qkv_rope, dy_hd, BN, HD, p.has_gate, qkv_mult);
  rc = pf_rm_gemm_nt_bf16(h, BN_i, Ca_i, HD_i, dy_hd, HD_i, p.o_w, HD_i, delta_msa, Ca_i);
  if (rc != AFM_PF_OK) return rc;
  if (p.o_b) {
    mda_add_bias_bf16_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(delta_msa, p.o_b, BN, p.C_atom);
  }
  mda_swa_gated_res_fwd_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
      static_cast<const bf*>(a_in), delta_msa, mod_use, atom_mask_u8, a_mid,
      p.B, p.N_atoms, p.C_atom, 2u, p.mod_broadcast_b, precomp_mod_silu, p.zero_invalid_queries, p.mask_batch_stride);
  mda_swa_mod_norm_fwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
      a_mid, mod_use, atom_mask_u8, u_mlp, st_mlp,
      p.B, p.N_atoms, p.C_atom, 3u, 4u, p.mod_broadcast_b, precomp_mod_silu, p.zero_invalid_queries, p.mask_batch_stride, p.eps);
  rc = pf_rm_gemm_nt_bf16(h, BN_i, 2 * Hf_i, Ca_i, u_mlp, Ca_i, p.ffn_w_gate_up, Ca_i, ab, 2 * Hf_i);
  if (rc != AFM_PF_OK) return rc;
  mda_ffn_act_kernel<<<mda_grid256(BN * Hf), 256, 0, stream>>>(ab, h_tmp, BN, Hf, p.ffn_mode);
  rc = pf_rm_gemm_nt_bf16(h, BN_i, Ca_i, Hf_i, h_tmp, Hf_i, p.ffn_w_down, Hf_i, delta_mlp, Ca_i);
  if (rc != AFM_PF_OK) return rc;

  if (!do_bwd) {
    mda_swa_gated_res_fwd_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
        a_mid, delta_mlp, mod_use, atom_mask_u8, static_cast<bf*>(a_out),
        p.B, p.N_atoms, p.C_atom, 5u, p.mod_broadcast_b, precomp_mod_silu, p.zero_invalid_queries, p.mask_batch_stride);
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  bf* dmod_dst = p.mod_is_precomputed ? static_cast<bf*>(dmod_or_dccond_out) : dmod_buf;
  // Backward MLP gated residual -> d_delta_mlp (in d_tmp) + dmod[plane 5].
  mda_swa_gated_res_bwd_kernel<<<mda_grid256(U * p.C_atom), 256, 0, stream>>>(
      static_cast<const bf*>(da_out), delta_mlp, mod_use, atom_mask_u8, d_tmp, dmod_dst,
      p.B, p.N_atoms, p.C_atom, 5u, p.mod_broadcast_b, precomp_mod_silu, p.zero_invalid_queries, p.mask_batch_stride);
  rc = pf_rm_gemm_nn_bf16(h, BN_i, Hf_i, Ca_i, d_tmp, Ca_i, p.ffn_w_down, Hf_i, h_tmp, Hf_i);
  if (rc != AFM_PF_OK) return rc;
  mda_ffn_bwd_kernel<<<mda_grid256(BN * Hf), 256, 0, stream>>>(ab, h_tmp, dab, BN, Hf, p.ffn_mode);
  rc = pf_rm_gemm_nn_bf16(h, BN_i, Ca_i, 2 * Hf_i, dab, 2 * Hf_i, p.ffn_w_gate_up, Ca_i, u_mlp, Ca_i);
  if (rc != AFM_PF_OK) return rc;
  if (dmod_dst) {
    mda_swa_dmod_shift_scale_kernel<<<mda_grid256(U * p.C_atom), 256, 0, stream>>>(
        a_mid, st_mlp, mod_use, u_mlp, atom_mask_u8, dmod_dst,
        p.B, p.N_atoms, p.C_atom, 3u, 4u, p.mod_broadcast_b, precomp_mod_silu, p.zero_invalid_queries, p.mask_batch_stride);
  }
  mda_swa_mod_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
      a_mid, st_mlp, mod_use, u_mlp, atom_mask_u8, delta_mlp, dmod_dst,
      p.B, p.N_atoms, p.C_atom, 3u, 4u, p.mod_broadcast_b, precomp_mod_silu, p.zero_invalid_queries, p.mask_batch_stride, 0u);
  mda_add_bf16_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
      static_cast<const bf*>(da_out), delta_mlp, delta_mlp, BN * p.C_atom);
  if (p.zero_invalid_queries && atom_mask_u8) {
    mda_mask_zero_rows_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
        delta_mlp, atom_mask_u8, p.B, p.N_atoms, p.C_atom, p.mask_batch_stride);
  }

  // Backward MSA gated residual -> d_delta_msa (in d_tmp) + dmod[plane 2].
  mda_swa_gated_res_bwd_kernel<<<mda_grid256(U * p.C_atom), 256, 0, stream>>>(
      delta_mlp, delta_msa, mod_use, atom_mask_u8, d_tmp, dmod_dst,
      p.B, p.N_atoms, p.C_atom, 2u, p.mod_broadcast_b, precomp_mod_silu, p.zero_invalid_queries, p.mask_batch_stride);
  rc = pf_rm_gemm_nn_bf16(h, BN_i, HD_i, Ca_i, d_tmp, Ca_i, p.o_w, HD_i, dy_hd, HD_i);
  if (rc != AFM_PF_OK) return rc;
  const unsigned gate_g = static_cast<unsigned>(std::min<uint64_t>((BN * p.H_a + 7ULL) / 8ULL, 65535ULL));
  mda_attn_gate_bwd_delta_kernel<<<gate_g, 256, 0, stream>>>(
      dy_hd, qkv_rope, o_f32, do_f32, dqkv_rope, delta_f32, BN, p.N_atoms, p.H_a, p.D_a, p.has_gate, qkv_mult);
  mda_swa_attn_bwd_dq_kernel<<<sg, 128, 0, stream>>>(
      qkv_rope, do_f32, lse_f32, delta_f32, atom_mask_u8, dqkv_rope,
      p.B, p.N_atoms, p.H_a, p.D_a, qkv_mult, p.half_window, p.zero_invalid_queries, p.mask_batch_stride, scale);
  mda_swa_attn_bwd_dkv_kernel<<<sg, 128, 0, stream>>>(
      qkv_rope, do_f32, lse_f32, delta_f32, atom_mask_u8, dqkv_rope,
      p.B, p.N_atoms, p.H_a, p.D_a, qkv_mult, p.half_window, p.zero_invalid_queries, p.mask_batch_stride, scale);
  // Inverse 3D RoPE transpose + QK-RMSNorm VJP.
  mda_swa_qk_rmsnorm_rope_bwd_kernel<<<qkg, 128, 0, stream>>>(
      qkv_raw, qkn_st, dqkv_rope, dqkv_raw, rope_cos, rope_sin, p.q_norm_s, p.k_norm_s,
      BN, p.N_atoms, p.H_a, p.D_a, qkv_mult, p.rope_broadcast_b, p.rope_is_bf16,
      p.rope_layout, p.rope_width, p.qk_norm);
  mda_copy_vg_out_kernel<<<mda_grid256(BN * static_cast<uint64_t>(qkv_mult - 2u) * HD), 256, 0, stream>>>(
      dqkv_rope, dqkv_raw, BN, HD, qkv_mult);
  rc = pf_rm_gemm_nn_bf16(h, BN_i, Ca_i, static_cast<int>(qkv_mult * HD), dqkv_raw, static_cast<int>(qkv_mult * HD), p.w_qkv, Ca_i, u_msa, Ca_i);
  if (rc != AFM_PF_OK) return rc;
  if (dmod_dst) {
    mda_swa_dmod_shift_scale_kernel<<<mda_grid256(U * p.C_atom), 256, 0, stream>>>(
        static_cast<const bf*>(a_in), st_msa, mod_use, u_msa, atom_mask_u8, dmod_dst,
        p.B, p.N_atoms, p.C_atom, 0u, 1u, p.mod_broadcast_b, precomp_mod_silu, p.zero_invalid_queries, p.mask_batch_stride);
  }
  mda_swa_mod_norm_bwd_kernel<<<static_cast<unsigned>(std::min<uint64_t>(BN, 65535ULL)), 256, 0, stream>>>(
      static_cast<const bf*>(a_in), st_msa, mod_use, u_msa, atom_mask_u8, static_cast<bf*>(da_in), dmod_dst,
      p.B, p.N_atoms, p.C_atom, 0u, 1u, p.mod_broadcast_b, precomp_mod_silu, p.zero_invalid_queries, p.mask_batch_stride, 0u);
  mda_add_bf16_kernel<<<mda_grid256(BN * p.C_atom), 256, 0, stream>>>(
      delta_mlp, static_cast<const bf*>(da_in), static_cast<bf*>(da_in), BN * p.C_atom);

  if (!p.mod_is_precomputed && dmod_or_dccond_out) {
    rc = pf_rm_gemm_nn_bf16(h, U_i, Cc_i, 6 * Ca_i, dmod_buf, 6 * Ca_i, p.mod_w, Cc_i, c_silu, Cc_i);
    if (rc != AFM_PF_OK) return rc;
    if (p.mod_silu) {
      mda_silu_bwd_inplace_kernel<<<mda_grid256(U * Cc), 256, 0, stream>>>(
          static_cast<const bf*>(mod_or_ccond), c_silu, U * Cc);
    }
    mda_accum_bf16_inplace_kernel<<<mda_grid256(U * Cc), 256, 0, stream>>>(
        static_cast<bf*>(dmod_or_dccond_out), c_silu, U * Cc, p.accum_dc_cond);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_atom_swa_block_fwd_replay_launch(
    const PfAtomSwaBlockBwdParams& p, const void* a_in, const void* mod_or_ccond,
    const void* rope_cos, const void* rope_sin, const uint8_t* atom_mask_u8,
    void* a_out, void* scratch, uint64_t scratch_bytes,
    void* cublas_ws, uint64_t cublas_ws_bytes, int dev, cudaStream_t stream) noexcept {
  return atom_swa_block_run_impl(
      p, a_in, mod_or_ccond, rope_cos, rope_sin, atom_mask_u8,
      a_out, nullptr, nullptr, nullptr, false,
      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
}

int32_t pf_atom_swa_block_bwd_launch(
    const PfAtomSwaBlockBwdParams& p, const void* a_in, const void* mod_or_ccond,
    const void* rope_cos, const void* rope_sin, const uint8_t* atom_mask_u8,
    const void* da_out, void* da_in, void* dmod_or_dccond_out,
    void* scratch, uint64_t scratch_bytes,
    void* cublas_ws, uint64_t cublas_ws_bytes, int dev, cudaStream_t stream) noexcept {
  return atom_swa_block_run_impl(
      p, a_in, mod_or_ccond, rope_cos, rope_sin, atom_mask_u8,
      nullptr, da_out, da_in, dmod_or_dccond_out, true,
      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
}

}  // namespace ariax_formers::pf

#endif  // AFM_PF_BWD_HAS_CUDA
