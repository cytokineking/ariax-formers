// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Standalone CUDA kernels for AF3 MSAModule / MSA Pairformer:
//   - OuterProductMean: 2D-tiled Factorization-B for arbitrary N_msa <= 5120,
//     supporting C_z in {64, 128, 256}, optional seq_weights_f32, and explicit
//     bias_after_mean (AF3 Alg. 9 W(P/n)+b vs AF2 (WP+b)/n).
//   - MSAPairWeightedAveraging: LN_z -> linear -> row_softmax ONCE per block into
//     w[H_m, L, L], chunked LN_m -> (V, G), single cublasGemmStridedBatchedEx
//     (batch = H_m): O = w @ V, fused sigmoid(G) * O -> W_o + residual.

#include "msa_pwa.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace ariax_formers::pf {
namespace {

using bf = __nv_bfloat16;

constexpr uint32_t kOpmTileI = 32u;
constexpr uint32_t kOpmTileJ = 256u;
constexpr uint32_t kPwaChunkTokens = 32768u;

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint32_t opm_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ float opm_bf16_lo(uint32_t v) {
  return __uint_as_float(v << 16);
}

__device__ __forceinline__ float opm_bf16_hi(uint32_t v) {
  return __uint_as_float(v & 0xffff0000u);
}

__device__ __forceinline__ uint32_t opm_pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
#else
  const bf b0 = __float2bfloat16_rn(lo);
  const bf b1 = __float2bfloat16_rn(hi);
  return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&b0)) |
         (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&b1)) << 16);
#endif
}

__device__ __forceinline__ float opm_warp_sum_f32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

__device__ __forceinline__ uint32_t opm_swz4_bc(uint32_t row, uint32_t c8) {
  return (row << 2) + (c8 ^ ((row >> 1) & 3u));
}

__device__ __forceinline__ uint32_t opm_swz128_bc(uint32_t row, uint32_t c8) {
  return (row << 7) + (c8 ^ (row & 7u));
}

__device__ __forceinline__ void opm_cp_async_16b_z(
    uint32_t dst_smem, const void* src_gmem, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t sz = pred ? 16u : 0u;
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(dst_smem), "l"(src_gmem), "r"(sz) : "memory");
#else
  (void)dst_smem;
  (void)src_gmem;
  (void)pred;
#endif
}

__device__ __forceinline__ void opm_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void opm_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void opm_ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
#else
  r[0] = r[1] = r[2] = r[3] = 0u;
  (void)addr;
#endif
}

__device__ __forceinline__ void opm_ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
      : "=r"(r[0]), "=r"(r[1])
      : "r"(addr));
#else
  r[0] = r[1] = 0u;
  (void)addr;
#endif
}

__device__ __forceinline__ void opm_mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
  d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
  (void)a;
  (void)b;
#endif
}

inline bool opm_ptr_aligned16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

// O(1) unweighted/unmasked OPM denominator kernel (eliminates L^2 * N_msa loop!).
__global__ void __launch_bounds__(256) opm_denom_const_kernel(
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    float* __restrict__ n_out,
    uint32_t L, float n_valid, float eps_denom) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  if (idx >= L2) return;
  if (!seq_mask && !pair_mask_2d) {
    n_out[idx] = n_valid;
    return;
  }
  const uint32_t i = static_cast<uint32_t>(idx / L);
  const uint32_t j = static_cast<uint32_t>(idx - static_cast<uint64_t>(i) * L);
  const bool ok = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
                  (!pair_mask_2d || pair_mask_2d[idx] != 0u);
  n_out[idx] = ok ? n_valid : eps_denom;
}

// Compute pairwise OPM denominator n[i, j] = eps_denom + sum_s w_s * M[s, i] * M[s, j].
__global__ void __launch_bounds__(256) opm_denom_kernel(
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const float* __restrict__ seq_weights,
    float* __restrict__ n_out,
    uint32_t L, uint32_t N_msa, float eps_denom) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  if (idx >= L2) return;
  const uint32_t i = static_cast<uint32_t>(idx / L);
  const uint32_t j = static_cast<uint32_t>(idx - static_cast<uint64_t>(i) * L);
  if ((seq_mask && (seq_mask[i] == 0u || seq_mask[j] == 0u)) ||
      (pair_mask_2d && pair_mask_2d[idx] == 0u)) {
    n_out[idx] = eps_denom;
    return;
  }
  if (!msa_mask && !seq_weights) {
    n_out[idx] = static_cast<float>(N_msa) + eps_denom;
    return;
  }
  float acc = 0.0f;
  for (uint32_t s = 0; s < N_msa; ++s) {
    const float mi = msa_mask ? (msa_mask[static_cast<uint64_t>(s) * L + i] ? 1.0f : 0.0f) : 1.0f;
    const float mj = msa_mask ? (msa_mask[static_cast<uint64_t>(s) * L + j] ? 1.0f : 0.0f) : 1.0f;
    const float ws = seq_weights ? seq_weights[s] : 1.0f;
    acc = fmaf(ws, mi * mj, acc);
  }
  n_out[idx] = acc + eps_denom;
}

// Fused LN/RMS/Identity(m_in) + W_lr + b_l/b_r + sqrt(seq_weights) + mask + pack
// directly into L_proj[L, 32, N16] and R_proj[L, 32, N16] for C_opm == 32!
// Eliminates m_n[N_msa, L, C_m], lr_tmp[N_msa*L, 64], cuBLAS call, and cudaMemsetAsync!
// Grid: ((L + 3) / 4, (N_msa + 31) / 32), block: 256 (8 warps).
// SMEM <= 30.5 KiB (17.5 KiB when FULL_W64 == true).
template <bool FULL_W64>
__global__ void __launch_bounds__(256) opm_fused_ln_proj_pack_bf16_kernel(
    const bf* __restrict__ m_in,        // [N_msa, L, C_m]
    const float* __restrict__ ln_s,     // [C_m] (nullable)
    const float* __restrict__ ln_b,     // [C_m] (nullable)
    const bf* __restrict__ w_lr,        // [64, C_m] BF16 (left 32 then right 32)
    const float* __restrict__ b_l,      // [32] FP32 (nullable)
    const float* __restrict__ b_r,      // [32] FP32 (nullable)
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    const float* __restrict__ seq_weights,
    bf* __restrict__ L_proj,            // [L, 32, N16]
    bf* __restrict__ R_proj,            // [L, 32, N16]
    uint32_t L, uint32_t N_msa, uint32_t N16, uint32_t C_m,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset, float eps_norm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr uint32_t kBs = 32u;
  constexpr uint32_t kCo = 32u;
  constexpr uint32_t kMnMaxC8 = FULL_W64 ? 8u : 32u;  // 64 or 256 BF16 max
  constexpr uint32_t kWC8 = FULL_W64 ? 8u : 4u;       // [64, 64] or [64, 32] BF16

  __shared__ alignas(16) uint4 s_mn[kBs * kMnMaxC8];  //  4 KiB (64) or 16 KiB (256)
  __shared__ alignas(16) uint4 s_w[64u * kWC8];       //  8 KiB (64) or  4 KiB (256)
  __shared__ alignas(16) bf s_out[64u][kBs];          //  4 KiB
  __shared__ float s_ln_s[FULL_W64 ? 64u : 256u];     // 256 B or 1 KiB
  __shared__ float s_ln_b[FULL_W64 ? 64u : 256u];     // 256 B or 1 KiB
  __shared__ float s_blr[64];                         // 256 B
  __shared__ float s_ws[kBs];                         // 128 B
  __shared__ uint8_t s_live[kBs];                     //  32 B

  const uint32_t i0 = blockIdx.x * 4u;
  const uint32_t s0 = blockIdx.y * kBs;
  if (i0 >= L || s0 >= N16) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;
  const uint32_t warp_s = wid >> 2;   // 0..1 (s: 0..15 or 16..31)
  const uint32_t warp_c = wid & 3u;   // 0..3 (ch: 16 cols each)

  const uint32_t cm_eff = FULL_W64 ? 64u : C_m;
  const uint32_t cm_c8 = cm_eff >> 3;  // even, 2..32
  const uint32_t m_swz = ((cm_c8 & 7u) == 0u) ? 7u : (((cm_c8 & 3u) == 0u) ? 3u : 1u);
  const float inv_cm = 1.0f / static_cast<float>(cm_eff);

  for (uint32_t c = tid; c < cm_eff; c += 256u) {
    s_ln_s[c] = (has_scale && ln_s && norm_kind != AFM_PF_NORM_IDENTITY) ? ln_s[c] : 1.0f;
    s_ln_b[c] = (has_offset && ln_b && norm_kind == AFM_PF_NORM_LN) ? ln_b[c] : 0.0f;
  }
  if (tid < 64u) {
    s_blr[tid] = (tid < kCo) ? (b_l ? b_l[tid] : 0.0f) : (b_r ? b_r[tid - kCo] : 0.0f);
  }
  if (tid < kBs) {
    const uint32_t sg = s0 + tid;
    s_ws[tid] = (sg < N_msa)
                    ? (seq_weights ? sqrtf(fmaxf(seq_weights[sg], 0.0f)) : 1.0f)
                    : 0.0f;
  }
  if constexpr (FULL_W64) {
    for (uint32_t idx = tid; idx < 64u * 8u; idx += 256u) {
      const uint32_t r = idx >> 3;
      const uint32_t c8 = idx & 7u;
      s_w[(r << 3) + (c8 ^ (r & 7u))] = *reinterpret_cast<const uint4*>(w_lr + r * 64u + (c8 << 3));
    }
  }
  __syncthreads();

  for (uint32_t ii = 0u; ii < 4u; ++ii) {
    const uint32_t ig = i0 + ii;
    if (ig >= L) break;
    const bool i_ok = (!seq_mask || seq_mask[ig] != 0u);
    if (tid < kBs) {
      const uint32_t sg = s0 + tid;
      const bool ok = i_ok && (sg < N_msa) &&
                      (!msa_mask || msa_mask[static_cast<uint64_t>(sg) * L + ig] != 0u);
      s_live[tid] = ok ? 1u : 0u;
    }
    __syncthreads();

    // 1) Normalize 32 MSA rows for token ig into swizzled BF16 s_mn.
    for (uint32_t s_loc = wid; s_loc < kBs; s_loc += 8u) {
      const bool lv = (s_live[s_loc] != 0u);
      const uint32_t row_base = s_loc * cm_c8;
      if (!lv) {
        for (uint32_t c8 = lane; c8 < cm_c8; c8 += 32u) {
          s_mn[row_base + (c8 ^ (s_loc & m_swz))] = make_uint4(0u, 0u, 0u, 0u);
        }
        continue;
      }
      const uint32_t sg = s0 + s_loc;
      const uint4* src_u4 = reinterpret_cast<const uint4*>(
          m_in + (static_cast<uint64_t>(sg) * L + ig) * cm_eff);
      float x[8];
      float sum = 0.0f;
      float sum_sq = 0.0f;
      const bool has_c8 = (lane < cm_c8);
      if (has_c8) {
        const uint4 raw = src_u4[lane];
        x[0] = opm_bf16_lo(raw.x); x[1] = opm_bf16_hi(raw.x);
        x[2] = opm_bf16_lo(raw.y); x[3] = opm_bf16_hi(raw.y);
        x[4] = opm_bf16_lo(raw.z); x[5] = opm_bf16_hi(raw.z);
        x[6] = opm_bf16_lo(raw.w); x[7] = opm_bf16_hi(raw.w);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          if (!isfinite(x[e])) x[e] = 0.0f;
          sum += x[e];
          sum_sq = fmaf(x[e], x[e], sum_sq);
        }
      }
      if (norm_kind != AFM_PF_NORM_IDENTITY) {
        const float mean = (norm_kind == AFM_PF_NORM_LN) ? (opm_warp_sum_f32(sum) * inv_cm) : 0.0f;
        float var = 0.0f;
        if (has_c8) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float d = x[e] - mean;
            x[e] = d;
            var = fmaf(d, d, var);
          }
        }
        const float rstd = rsqrtf(
            ((norm_kind == AFM_PF_NORM_LN) ? opm_warp_sum_f32(var) : opm_warp_sum_f32(sum_sq)) * inv_cm +
            eps_norm);
        if (has_c8) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const uint32_t c = (lane << 3) + static_cast<uint32_t>(e);
            x[e] = x[e] * rstd * s_ln_s[c] + s_ln_b[c];
          }
        }
      }
      if (has_c8) {
        s_mn[row_base + (lane ^ (s_loc & m_swz))] = make_uint4(
            opm_pack_bf16x2(x[0], x[1]), opm_pack_bf16x2(x[2], x[3]),
            opm_pack_bf16x2(x[4], x[5]), opm_pack_bf16x2(x[6], x[7]));
      }
    }
    __syncthreads();

    // 2) Tensor-Core projection: Out[32 s, 64 ch] = s_mn[32, C_m] @ W_lr[64, C_m]^T.
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const uint32_t m_base = warp_s << 4;
    const uint32_t n_base = warp_c << 4;

    if constexpr (FULL_W64) {
#pragma unroll
      for (uint32_t k_sub = 0u; k_sub < 64u; k_sub += 16u) {
        const uint32_t k8 = (k_sub >> 3) + lm_c;
        const uint32_t mr = m_base + lm_r;
        uint32_t af[4];
        opm_ldmatrix_x4(af, opm_smem_u32(&s_mn[mr * 8u + (k8 ^ (mr & 7u))]));
#pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
          const uint32_t nr = n_base + (nt << 3) + (lane & 7u);
          const uint32_t nk8 = (k_sub >> 3) + ((lane >> 3) & 1u);
          uint32_t bf_frag[2];
          opm_ldmatrix_x2(bf_frag, opm_smem_u32(&s_w[(nr << 3) + (nk8 ^ (nr & 7u))]));
          opm_mma_m16n8k16_bf16(acc[nt], af, bf_frag, acc[nt]);
        }
      }
    } else {
      for (uint32_t k0 = 0u; k0 < cm_eff; k0 += 32u) {
        const uint32_t nk = (cm_eff - k0 < 32u) ? (cm_eff - k0) : 32u;
        const uint32_t nk8 = nk >> 3;
        const uint32_t k0_c8 = k0 >> 3;
        for (uint32_t idx = tid; idx < 64u * 4u; idx += 256u) {
          const uint32_t r = idx >> 2;
          const uint32_t c8 = idx & 3u;
          uint4 wv = make_uint4(0u, 0u, 0u, 0u);
          if (c8 < nk8) {
            wv = *reinterpret_cast<const uint4*>(
                w_lr + static_cast<uint64_t>(r) * cm_eff + k0 + (c8 << 3));
          }
          s_w[opm_swz4_bc(r, c8)] = wv;
        }
        __syncthreads();

        for (uint32_t k_sub = 0u; k_sub < nk; k_sub += 16u) {
          const uint32_t k8 = k0_c8 + (k_sub >> 3) + lm_c;
          const uint32_t mr = m_base + lm_r;
          uint32_t af[4];
          opm_ldmatrix_x4(af, opm_smem_u32(&s_mn[mr * cm_c8 + (k8 ^ (mr & m_swz))]));
#pragma unroll
          for (uint32_t nt = 0u; nt < 2u; ++nt) {
            const uint32_t nr = n_base + (nt << 3) + (lane & 7u);
            const uint32_t w_c8 = (k_sub >> 3) + ((lane >> 3) & 1u);
            uint32_t bf_frag[2];
            opm_ldmatrix_x2(bf_frag, opm_smem_u32(&s_w[opm_swz4_bc(nr, w_c8)]));
            opm_mma_m16n8k16_bf16(acc[nt], af, bf_frag, acc[nt]);
          }
        }
        __syncthreads();
      }
    }

    // 3) Add b_l/b_r, scale by sqrt(seq_weight), transpose into s_out[64][32], and emit uint4!
    const uint32_t s_lo = m_base + g;
    const uint32_t s_hi = s_lo + 8u;
    const float w_lo = (s_live[s_lo] != 0u) ? s_ws[s_lo] : 0.0f;
    const float w_hi = (s_live[s_hi] != 0u) ? s_ws[s_hi] : 0.0f;
    const bool lv_lo = (s_live[s_lo] != 0u);
    const bool lv_hi = (s_live[s_hi] != 0u);
#pragma unroll
    for (uint32_t nt = 0u; nt < 2u; ++nt) {
      const uint32_t ch0 = n_base + (nt << 3) + (t << 1);
      const uint32_t ch1 = ch0 + 1u;
      const float b0 = s_blr[ch0];
      const float b1 = s_blr[ch1];
      s_out[ch0][s_lo] = __float2bfloat16_rn(lv_lo ? ((acc[nt][0] + b0) * w_lo) : 0.0f);
      s_out[ch1][s_lo] = __float2bfloat16_rn(lv_lo ? ((acc[nt][1] + b1) * w_lo) : 0.0f);
      s_out[ch0][s_hi] = __float2bfloat16_rn(lv_hi ? ((acc[nt][2] + b0) * w_hi) : 0.0f);
      s_out[ch1][s_hi] = __float2bfloat16_rn(lv_hi ? ((acc[nt][3] + b1) * w_hi) : 0.0f);
    }
    __syncthreads();

    // Exact 1 uint4 per thread (64 * 4 = 256). N16 is multiple of 16 => always full uint4!
    const uint32_t ch = tid >> 2;        // 0..63
    const uint32_t sc8 = tid & 3u;       // 0..3
    const uint32_t s_dst = s0 + (sc8 << 3);
    if (s_dst < N16) {
      const uint4 out_v = *reinterpret_cast<const uint4*>(&s_out[ch][sc8 << 3]);
      if (ch < kCo) {
        const uint64_t off = (static_cast<uint64_t>(ig) * kCo + ch) * N16 + s_dst;
        *reinterpret_cast<uint4*>(L_proj + off) = out_v;
      } else {
        const uint64_t off = (static_cast<uint64_t>(ig) * kCo + (ch - kCo)) * N16 + s_dst;
        *reinterpret_cast<uint4*>(R_proj + off) = out_v;
      }
    }
    __syncthreads();
  }
#else
  (void)m_in; (void)ln_s; (void)ln_b; (void)w_lr; (void)b_l; (void)b_r;
  (void)seq_mask; (void)msa_mask; (void)seq_weights; (void)L_proj; (void)R_proj;
  (void)L; (void)N_msa; (void)N16; (void)C_m; (void)norm_kind; (void)has_scale;
  (void)has_offset; (void)eps_norm;
#endif
}

// SMEM-fused BF16 Tensor-Core OPM forward kernel (C_opm == 32, C_z % 16 == 0):
//   - TI=4 x TJ=4 = 16 pairs/CTA with 2D L2-swizzled block order (8-row groups).
//   - ZERO P_f32, ZERO P_bf16, ZERO delta_z HBM traffic (eliminates 24.1 GB/block @ L=1400!).
//   - O(1) scalar inv_denom_const when msa_mask == nullptr && seq_weights == nullptr.
//   - Phase 1: P_f32[128, 128] = L[128, N16] @ R[128, N16]^T via 2-stage cp.async + mma.m16n8k16
//              accumulated strictly in FP32 registers, scaled by inv_denom iff bias_after_mean==1,
//              rounded to BF16 ONCE into sP[16][1024] (32 KiB union with sL/sR!).
//   - Phase 2: delta_z[16, C_z] = sP[16, 1024] @ W_out[C_z, 1024]^T via 2-stage cp.async + mma.m16n8k16,
//              exact b_out (bias_after_mean in {0,1}), seq_mask + pair_mask_2d zeroing, residual z_in.
//   - Static SMEM = 41,040 B (40.08 KiB <= 44 KiB). Exact alias-safe for z_in == z_out.
__global__ void __launch_bounds__(256) opm_tc_fused_fwd_kernel(
    const bf* __restrict__ L_proj,      // [L, 32, N16]
    const bf* __restrict__ R_proj,      // [L, 32, N16]
    const bf* __restrict__ w_out,       // [C_z, 1024]
    const float* __restrict__ b_out,    // [C_z] (nullable)
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const float* __restrict__ seq_weights,
    const bf* z_in,                     // [L, L, C_z] (may alias z_out)
    bf* z_out,                          // [L, L, C_z]
    uint32_t L, uint32_t N_msa, uint32_t N16, uint32_t C_z,
    float eps_denom, float inv_denom_const, uint8_t bias_after_mean,
    uint8_t preserve_invalid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // 2D L2 swizzle: group 8 adjacent i_tiles per sweep of j_tiles so L_proj (2 MB) & R_proj hit L2!
  constexpr uint32_t kGrp = 8u;
  const uint32_t nx = gridDim.x;
  const uint32_t ny = gridDim.y;
  const uint32_t linear = blockIdx.y * nx + blockIdx.x;
  const uint32_t grp_sz = kGrp * nx;
  const uint32_t grp_id = linear / grp_sz;
  const uint32_t in_grp = linear - grp_id * grp_sz;
  const uint32_t iy_base = grp_id * kGrp;
  const uint32_t gy = (ny - iy_base < kGrp) ? (ny - iy_base) : kGrp;
  const uint32_t bx = in_grp / gy;
  const uint32_t by = iy_base + (in_grp - bx * gy);

  const uint32_t i0 = by << 2;
  const uint32_t j0 = bx << 2;
  if (i0 >= L || j0 >= L) return;

  __shared__ alignas(16) uint4 s_union[2048];     // 32 KiB: sL[2][128][4]+sR[2][128][4] OR sP[16][128]
  __shared__ alignas(16) uint4 s_wout[2][64 * 4]; //  8 KiB: double-buffered [64, 32] BF16
  __shared__ float s_inv[16];                     // 64 B
  __shared__ uint8_t s_live[16];                  // 16 B
  __shared__ uint32_t s_any_live;                 //  4 B

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;

  if (tid == 0u) s_any_live = 0u;
  __syncthreads();

  // Compute liveness and exact inverse denominator for the 16 (i, j) pairs (O(1) when unmasked!).
  for (uint32_t p = wid; p < 16u; p += 8u) {
    const uint32_t ig = i0 + (p >> 2);
    const uint32_t jg = j0 + (p & 3u);
    const bool ok = (ig < L) && (jg < L) &&
                    (!seq_mask || (seq_mask[ig] != 0u && seq_mask[jg] != 0u)) &&
                    (!pair_mask_2d || pair_mask_2d[static_cast<uint64_t>(ig) * L + jg] != 0u);
    float inv_v = 0.0f;
    if (ok) {
      if (!msa_mask && !seq_weights) {
        if (lane == 0u) inv_v = inv_denom_const;
      } else {
        float acc_n = 0.0f;
        for (uint32_t s = lane; s < N_msa; s += 32u) {
          const float mi = msa_mask ? (msa_mask[static_cast<uint64_t>(s) * L + ig] ? 1.0f : 0.0f) : 1.0f;
          const float mj = msa_mask ? (msa_mask[static_cast<uint64_t>(s) * L + jg] ? 1.0f : 0.0f) : 1.0f;
          const float ws = seq_weights ? seq_weights[s] : 1.0f;
          acc_n = fmaf(ws, mi * mj, acc_n);
        }
        acc_n = opm_warp_sum_f32(acc_n);
        if (lane == 0u) {
          const float denom = acc_n + eps_denom;
          inv_v = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        }
      }
    }
    if (lane == 0u) {
      s_live[p] = ok ? 1u : 0u;
      s_inv[p] = inv_v;
      if (ok) atomicOr(&s_any_live, 1u);
    }
  }
  __syncthreads();

  if (s_any_live == 0u) {
    const uint32_t cz_u4 = C_z >> 3;
    for (uint32_t p = wid; p < 16u; p += 8u) {
      const uint32_t ig = i0 + (p >> 2);
      const uint32_t jg = j0 + (p & 3u);
      if (ig >= L || jg >= L) continue;
      const uint64_t row_off = (static_cast<uint64_t>(ig) * L + jg) * C_z;
      uint4* dst = reinterpret_cast<uint4*>(z_out + row_off);
      if (preserve_invalid != 0u) {
        if (z_out != z_in) {
          const uint4* src = reinterpret_cast<const uint4*>(z_in + row_off);
          for (uint32_t ck = lane; ck < cz_u4; ck += 32u) dst[ck] = src[ck];
        }
      } else {
        for (uint32_t ck = lane; ck < cz_u4; ck += 32u) dst[ck] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  // ---- Phase 1: P_f32[128, 128] = L[128, N16] @ R[128, N16]^T ----
  uint4* s_l = s_union;         // [2][128][4] = 1024 uint4
  uint4* s_r = s_union + 1024;  // [2][128][4] = 1024 uint4

  auto issue_load_lr = [&](uint32_t st, uint32_t s0) {
    uint4* s_l_st = s_l + (st << 9);
    uint4* s_r_st = s_r + (st << 9);
#pragma unroll
    for (uint32_t k = 0u; k < 2u; ++k) {
      const uint32_t idx = (k << 8) + tid;  // 0..511
      const uint32_t row = idx >> 2;        // 0..127
      const uint32_t c8 = idx & 3u;         // 0..3
      const uint32_t loc = row >> 5;        // 0..3
      const uint32_t ch = row & 31u;        // 0..31
      const uint32_t s_col = s0 + (c8 << 3);
      const uint32_t ig = i0 + loc;
      const uint32_t jg = j0 + loc;
      const bool pl = (ig < L) && (s_col < N16);
      const bool pr = (jg < L) && (s_col < N16);
      const void* src_l = pl ? static_cast<const void*>(
                                   L_proj + (static_cast<uint64_t>(ig) * 32u + ch) * N16 + s_col)
                             : static_cast<const void*>(L_proj);
      const void* src_r = pr ? static_cast<const void*>(
                                   R_proj + (static_cast<uint64_t>(jg) * 32u + ch) * N16 + s_col)
                             : static_cast<const void*>(R_proj);
      opm_cp_async_16b_z(opm_smem_u32(&s_l_st[opm_swz4_bc(row, c8)]), src_l, pl);
      opm_cp_async_16b_z(opm_smem_u32(&s_r_st[opm_swz4_bc(row, c8)]), src_r, pr);
    }
    opm_cp_async_commit();
  };

  const uint32_t warp_i = wid >> 1;  // 0..3 (owns i_loc = warp_i, all 32 a)
  const uint32_t warp_j = wid & 1u;  // 0..1 (owns 2 j_loc, all 32 b)
  const uint32_t m_base = warp_i << 5;
  const uint32_t n_base = warp_j << 6;

  float acc[2][8][4];
#pragma unroll
  for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
      acc[mt][nt][0] = 0.0f;
      acc[mt][nt][1] = 0.0f;
      acc[mt][nt][2] = 0.0f;
      acc[mt][nt][3] = 0.0f;
    }
  }

  uint32_t stage = 0u;
  issue_load_lr(0u, 0u);
  opm_cp_async_wait0();
  __syncthreads();

  for (uint32_t s0 = 0u; s0 < N16; s0 += 32u) {
    const uint32_t cur = stage;
    const uint32_t nxt = stage ^ 1u;
    const bool has_next = (s0 + 32u < N16);
    if (has_next) issue_load_lr(nxt, s0 + 32u);

    const uint4* s_l_cur = s_l + (cur << 9);
    const uint4* s_r_cur = s_r + (cur << 9);
    const uint32_t s_lim = (N16 - s0 < 32u) ? (N16 - s0) : 32u;
    for (uint32_t k_sub = 0u; k_sub < s_lim; k_sub += 16u) {
      const uint32_t lk8 = (k_sub >> 3) + lm_c;
      const uint32_t rk8 = (k_sub >> 3) + ((lane >> 3) & 1u);
      uint32_t af0[4], af1[4];
      opm_ldmatrix_x4(af0, opm_smem_u32(&s_l_cur[opm_swz4_bc(m_base + lm_r, lk8)]));
      opm_ldmatrix_x4(af1, opm_smem_u32(&s_l_cur[opm_swz4_bc(m_base + 16u + lm_r, lk8)]));
#pragma unroll
      for (uint32_t nt = 0u; nt < 8u; ++nt) {
        uint32_t bf_frag[2];
        opm_ldmatrix_x2(bf_frag, opm_smem_u32(&s_r_cur[opm_swz4_bc(n_base + (nt << 3) + (lane & 7u), rk8)]));
        opm_mma_m16n8k16_bf16(acc[0][nt], af0, bf_frag, acc[0][nt]);
        opm_mma_m16n8k16_bf16(acc[1][nt], af1, bf_frag, acc[1][nt]);
      }
    }

    if (has_next) {
      opm_cp_async_wait0();
      __syncthreads();
      stage = nxt;
    }
  }

  // Transition Phase 1 -> Phase 2: scale by inv_denom iff bias_after_mean==1 and pack into sP[16][1024]!
  __syncthreads();
  uint4* s_p = s_union;
#pragma unroll
  for (uint32_t mt = 0u; mt < 2u; ++mt) {
    const uint32_t a_lo = (mt << 4) + g;
    const uint32_t a_hi = a_lo + 8u;
#pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
      const uint32_t jj = (warp_j << 1) + (nt >> 2);
      const uint32_t p = (warp_i << 2) + jj;
      const float sc = (s_live[p] != 0u) ? (bias_after_mean ? s_inv[p] : 1.0f) : 0.0f;
      const uint32_t b0 = ((nt & 3u) << 3) + (t << 1);
      const uint32_t c8_lo = (a_lo << 2) + (b0 >> 3);
      const uint32_t c8_hi = (a_hi << 2) + (b0 >> 3);
      const uint32_t sub = (b0 & 7u) >> 1;
      reinterpret_cast<uint32_t*>(&s_p[opm_swz128_bc(p, c8_lo)])[sub] =
          opm_pack_bf16x2(acc[mt][nt][0] * sc, acc[mt][nt][1] * sc);
      reinterpret_cast<uint32_t*>(&s_p[opm_swz128_bc(p, c8_hi)])[sub] =
          opm_pack_bf16x2(acc[mt][nt][2] * sc, acc[mt][nt][3] * sc);
    }
  }
  __syncthreads();

  // ---- Phase 2: delta_z[16, C_z] = sP[16, 1024] @ W_out[C_z, 1024]^T + epilogue ----
  const uint32_t wr = tid >> 2;  // 0..63
  const uint32_t wc8 = tid & 3u; // 0..3
  for (uint32_t n0 = 0u; n0 < C_z; n0 += 64u) {
    const uint32_t ng = n0 + wr;
    const bool w_row_ok = (ng < C_z);
    const bf* w_row_ptr = w_row_ok ? (w_out + static_cast<uint64_t>(ng) * 1024ULL) : w_out;

    auto issue_load_w = [&](uint32_t st, uint32_t k0) {
      const void* src = w_row_ok ? static_cast<const void*>(w_row_ptr + k0 + (wc8 << 3))
                                 : static_cast<const void*>(w_out);
      opm_cp_async_16b_z(opm_smem_u32(&s_wout[st][opm_swz4_bc(wr, wc8)]), src, w_row_ok);
      opm_cp_async_commit();
    };

    float acc_z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t wst = 0u;
    issue_load_w(0u, 0u);
    opm_cp_async_wait0();
    __syncthreads();

    for (uint32_t k0 = 0u; k0 < 1024u; k0 += 32u) {
      const uint32_t cur = wst;
      const uint32_t nxt = wst ^ 1u;
      const bool has_next = (k0 + 32u < 1024u);
      if (has_next) issue_load_w(nxt, k0 + 32u);

      const uint32_t k0_c8 = k0 >> 3;
#pragma unroll
      for (uint32_t k_sub = 0u; k_sub < 32u; k_sub += 16u) {
        uint32_t af[4], bf_frag[2];
        opm_ldmatrix_x4(af, opm_smem_u32(&s_p[opm_swz128_bc(lm_r, k0_c8 + (k_sub >> 3) + lm_c)]));
        opm_ldmatrix_x2(bf_frag, opm_smem_u32(&s_wout[cur][opm_swz4_bc((wid << 3) + (lane & 7u), (k_sub >> 3) + ((lane >> 3) & 1u))]));
        opm_mma_m16n8k16_bf16(acc_z, af, bf_frag, acc_z);
      }

      if (has_next) {
        opm_cp_async_wait0();
        __syncthreads();
        wst = nxt;
      }
    }

    const uint32_t col = n0 + (wid << 3) + (t << 1);
    if (col < C_z) {
      const float bv0 = b_out ? b_out[col] : 0.0f;
      const float bv1 = b_out ? b_out[col + 1u] : 0.0f;
      const uint32_t p_lo = g;
      const uint32_t p_hi = g + 8u;
      auto emit = [&](uint32_t p, float v0, float v1) {
        const uint32_t ig = i0 + (p >> 2);
        const uint32_t jg = j0 + (p & 3u);
        if (ig >= L || jg >= L) return;
        const uint64_t z_off = (static_cast<uint64_t>(ig) * L + jg) * C_z + col;
        if (s_live[p] == 0u) {
          *reinterpret_cast<uint32_t*>(z_out + z_off) =
              (preserve_invalid != 0u) ? *reinterpret_cast<const uint32_t*>(z_in + z_off) : 0u;
          return;
        }
        float d0 = v0 + bv0;
        float d1 = v1 + bv1;
        if (!bias_after_mean) {
          const float inv_r = s_inv[p];
          d0 *= inv_r;
          d1 *= inv_r;
        }
        const uint32_t zr = *reinterpret_cast<const uint32_t*>(z_in + z_off);
        float z0 = opm_bf16_lo(zr);
        float z1 = opm_bf16_hi(zr);
        if (!isfinite(z0)) z0 = 0.0f;
        if (!isfinite(z1)) z1 = 0.0f;
        *reinterpret_cast<uint32_t*>(z_out + z_off) = opm_pack_bf16x2(z0 + d0, z1 + d1);
      };
      emit(p_lo, acc_z[0], acc_z[1]);
      emit(p_hi, acc_z[2], acc_z[3]);
    }
    if (n0 + 64u < C_z) __syncthreads();
  }
#else
  (void)L_proj; (void)R_proj; (void)w_out; (void)b_out; (void)seq_mask; (void)msa_mask;
  (void)pair_mask_2d; (void)seq_weights; (void)z_in; (void)z_out; (void)L; (void)N_msa;
  (void)N16; (void)C_z; (void)eps_denom; (void)inv_denom_const; (void)bias_after_mean;
  (void)preserve_invalid;
#endif
}

// Pack left/right projections [ns, L, 2*C_opm] -> [L, C_opm, N16] slice [s0, s0+ns).
// sqrt(seq_weight) is split symmetrically across left and right so L*R reproduces w_s!
__global__ void __launch_bounds__(256) opm_pack_lr_kernel(
    const bf* __restrict__ lr_src,  // [ns, L, 2*C_opm]
    const float* __restrict__ b_l,
    const float* __restrict__ b_r,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    const float* __restrict__ seq_weights,
    bf* __restrict__ L_proj,        // [L, C_opm, N16]
    bf* __restrict__ R_proj,        // [L, C_opm, N16]
    uint32_t L, uint32_t s0, uint32_t ns, uint32_t N16, uint32_t C_opm) {
  const uint64_t total = static_cast<uint64_t>(L) * C_opm * ns;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t s = static_cast<uint32_t>(idx % ns);
    const uint64_t lc = idx / ns;
    const uint32_t c = static_cast<uint32_t>(lc % C_opm);
    const uint32_t i = static_cast<uint32_t>(lc / C_opm);
    const uint64_t dst_idx = lc * N16 + (s0 + s);
    if ((seq_mask && seq_mask[i] == 0u) ||
        (msa_mask && msa_mask[static_cast<uint64_t>(s) * L + i] == 0u)) {
      L_proj[dst_idx] = __float2bfloat16_rn(0.0f);
      R_proj[dst_idx] = __float2bfloat16_rn(0.0f);
      continue;
    }
    const float ws = seq_weights ? sqrtf(fmaxf(seq_weights[s], 0.0f)) : 1.0f;
    const uint64_t base = (static_cast<uint64_t>(s) * L + i) * (2ULL * C_opm);
    const float lv = (__bfloat162float(lr_src[base + c]) + (b_l ? b_l[c] : 0.0f)) * ws;
    const float rv = (__bfloat162float(lr_src[base + C_opm + c]) + (b_r ? b_r[c] : 0.0f)) * ws;
    L_proj[dst_idx] = __float2bfloat16_rn(lv);
    R_proj[dst_idx] = __float2bfloat16_rn(rv);
  }
}

// Reorder FP32 outer product tile [ni*C_opm, nj*C_opm] -> pair-major BF16 [ni*nj, C_opm*C_opm].
// When bias_after_mean == 1 (AF3 Alg. 9), divides by n[i,j] BEFORE the output GEMM so
// the output projection computes W(P/n) + b rather than (WP + b)/n!
__global__ void __launch_bounds__(256) opm_reorder_and_scale_tile_kernel(
    const float* __restrict__ P_f32,
    const float* __restrict__ n_ij,
    bf* __restrict__ P_bf16,
    uint32_t i0, uint32_t j0, uint32_t ni, uint32_t nj,
    uint32_t L, uint32_t C_opm, float inv_denom_const, uint8_t bias_after_mean) {
  const uint32_t CC = C_opm * C_opm;
  const uint64_t total = static_cast<uint64_t>(ni) * nj * CC;
  const uint32_t n_cols = nj * C_opm;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t ab = static_cast<uint32_t>(idx % CC);
    const uint64_t pij = idx / CC;
    const uint32_t ii = static_cast<uint32_t>(pij / nj);
    const uint32_t jj = static_cast<uint32_t>(pij - static_cast<uint64_t>(ii) * nj);
    const uint32_t a = ab / C_opm;
    const uint32_t b = ab - a * C_opm;
    const uint64_t src_row = static_cast<uint64_t>(ii) * C_opm + a;
    const uint64_t src_col = static_cast<uint64_t>(jj) * C_opm + b;
    float v = P_f32[src_row * n_cols + src_col];
    if (bias_after_mean) {
      float inv_d = inv_denom_const;
      if (n_ij) {
        const float denom = n_ij[static_cast<uint64_t>(i0 + ii) * L + (j0 + jj)];
        inv_d = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
      }
      v *= inv_d;
    }
    P_bf16[idx] = __float2bfloat16_rn(v);
  }
}

// Residual add for OPM tile with explicit bias-after-mean vs norm-after-proj semantics
// and exact seq_mask / pair_mask_2d zeroing matching MXFP8 & ExtraMSA OPM contracts.
__global__ void __launch_bounds__(256) opm_epilogue_tile_kernel(
    const bf* z_in,
    const bf* __restrict__ delta_tile,
    const float* __restrict__ b_out,
    const float* __restrict__ n_ij,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* z_out,
    uint32_t i0, uint32_t j0, uint32_t ni, uint32_t nj,
    uint32_t L, uint32_t C_z, float inv_denom_const, uint8_t bias_after_mean,
    uint8_t preserve_invalid) {
  const uint64_t total = static_cast<uint64_t>(ni) * nj * C_z;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c = static_cast<uint32_t>(idx % C_z);
    const uint64_t pij = idx / C_z;
    const uint32_t ii = static_cast<uint32_t>(pij / nj);
    const uint32_t jj = static_cast<uint32_t>(pij - static_cast<uint64_t>(ii) * nj);
    const uint32_t ig = i0 + ii;
    const uint32_t jg = j0 + jj;
    const uint64_t z_row = static_cast<uint64_t>(ig) * L + jg;
    const bool pair_ok =
        (!seq_mask || (seq_mask[ig] != 0u && seq_mask[jg] != 0u)) &&
        (!pair_mask_2d || pair_mask_2d[z_row] != 0u);
    if (!pair_ok) {
      z_out[z_row * C_z + c] =
          (preserve_invalid != 0u) ? z_in[z_row * C_z + c] : __float2bfloat16_rn(0.0f);
      continue;
    }
    float d = __bfloat162float(delta_tile[idx]) + (b_out ? b_out[c] : 0.0f);
    if (!bias_after_mean) {
      float inv_d = inv_denom_const;
      if (n_ij) {
        const float denom = n_ij[z_row];
        inv_d = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
      }
      d *= inv_d;
    }
    const float zr = __bfloat162float(z_in[z_row * C_z + c]);
    z_out[z_row * C_z + c] = __float2bfloat16_rn((isfinite(zr) ? zr : 0.0f) + d);
  }
}

// ============================================================================
// Wave-8 High-Throughput Chunked Factorization-B cuBLAS OPM Kernels
// ============================================================================

__device__ __forceinline__ uint32_t opm_swar_nz4(uint32_t w) {
  const uint32_t nz = (w & 0x7f7f7f7fu) + 0x7f7f7f7fu;
  return ((nz | w) >> 7) & 0x01010101u;
}

__device__ __forceinline__ uint32_t opm_load_mask4_nz(
    const uint8_t* ptr, uint32_t col, uint32_t L) {
  if (col >= L) return 0u;
  const uint8_t* p = ptr + col;
  if ((col + 4u <= L) && ((reinterpret_cast<uintptr_t>(p) & 3ULL) == 0ULL)) {
    return opm_swar_nz4(*reinterpret_cast<const uint32_t*>(p));
  }
  uint32_t out = 0u;
  const uint32_t rem = (L - col < 4u) ? (L - col) : 4u;
#pragma unroll
  for (uint32_t e = 0u; e < 4u; ++e) {
    if (e < rem && p[e] != 0u) out |= (1u << (e << 3));
  }
  return out;
}

__device__ __forceinline__ void opm_load_mask16_nz(
    const uint8_t* row_ptr, uint32_t col, uint32_t L, uint32_t (&w)[4]) {
  if (col + 16u <= L) {
    const uint8_t* p = row_ptr + col;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    if ((addr & 15ULL) == 0ULL) {
      const uint4 v = *reinterpret_cast<const uint4*>(p);
      w[0] = opm_swar_nz4(v.x);
      w[1] = opm_swar_nz4(v.y);
      w[2] = opm_swar_nz4(v.z);
      w[3] = opm_swar_nz4(v.w);
      return;
    }
    if ((addr & 7ULL) == 0ULL) {
      const uint2 v0 = *reinterpret_cast<const uint2*>(p);
      const uint2 v1 = *reinterpret_cast<const uint2*>(p + 8u);
      w[0] = opm_swar_nz4(v0.x);
      w[1] = opm_swar_nz4(v0.y);
      w[2] = opm_swar_nz4(v1.x);
      w[3] = opm_swar_nz4(v1.y);
      return;
    }
  }
#pragma unroll
  for (uint32_t e = 0u; e < 4u; ++e) {
    w[e] = opm_load_mask4_nz(row_ptr, col + (e << 2), L);
  }
}

__device__ __forceinline__ int32_t opm_dp4a_s8(uint32_t a, uint32_t b, int32_t acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(static_cast<int>(a), static_cast<int>(b), acc);
#else
  int32_t r = acc;
#pragma unroll
  for (uint32_t e = 0u; e < 4u; ++e) {
    const uint32_t sh = e << 3;
    r += static_cast<int32_t>((a >> sh) & 1u) * static_cast<int32_t>((b >> sh) & 1u);
  }
  return r;
#endif
}

__device__ __forceinline__ uint4 opm_scale_u4_bf16(uint4 v, float s) {
  return make_uint4(
      opm_pack_bf16x2(opm_bf16_lo(v.x) * s, opm_bf16_hi(v.x) * s),
      opm_pack_bf16x2(opm_bf16_lo(v.y) * s, opm_bf16_hi(v.y) * s),
      opm_pack_bf16x2(opm_bf16_lo(v.z) * s, opm_bf16_hi(v.z) * s),
      opm_pack_bf16x2(opm_bf16_lo(v.w) * s, opm_bf16_hi(v.w) * s));
}

// Vectorized 2D-tiled OPM denominator kernel (BI=8, BJ=128, BS=32):
//   - Coalesced uint4 (16B) / uint2 (8B) / uint32_t (4B) loads along j (16x fewer transactions!).
//   - Warp-shuffle 4x4 bit-byte transpose into s_mj_p[8][128] (4.4 KiB SMEM total).
//   - SWAR nonzero->1 normalization handles arbitrary nonzero uint8_t mask bytes.
//   - __dp4a 4-row-per-instruction accumulation when seq_weights == nullptr.
//   - O(N_msa) single-pass sum when msa_mask == nullptr && seq_weights != nullptr.
// Grid: ((L + 127) / 128, (L + 7) / 8), block: 256.
__global__ void __launch_bounds__(256) opm_denom_vec_kernel(
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const float* __restrict__ seq_weights,
    float* __restrict__ n_out,
    uint32_t L, uint32_t N_msa, float eps_denom) {
  __shared__ uint32_t s_mj_p[8][128];  // 4,096 B (4 MSA rows packed per uint32_t)
  __shared__ uint32_t s_mi_p[8][8];    //   256 B
  __shared__ float s_w[32];            //   128 B
  __shared__ uint8_t s_i_ok[8];        //     8 B
  __shared__ float s_w_sum[1];         //     4 B

  const uint32_t j0 = blockIdx.x << 7;
  const uint32_t i0 = blockIdx.y << 3;
  if (i0 >= L || j0 >= L) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t j_lane = lane & 7u;   // 0..7 (16 j-cols each -> 128 total)
  const uint32_t sr = lane >> 3;       // 0..3 (4 s-rows per warp)

  if (tid < 8u) {
    const uint32_t ig = i0 + tid;
    s_i_ok[tid] = (ig < L && (!seq_mask || seq_mask[ig] != 0u)) ? 1u : 0u;
  }
  __syncthreads();

  const uint32_t i_base = (tid >> 7) << 2;  // 0 or 4
  const uint32_t j_loc = tid & 127u;        // 0..127
  const uint32_t jg = j0 + j_loc;
  const bool j_valid = (jg < L) && (!seq_mask || seq_mask[jg] != 0u);

  const uint8_t any_i = s_i_ok[0] | s_i_ok[1] | s_i_ok[2] | s_i_ok[3] |
                        s_i_ok[4] | s_i_ok[5] | s_i_ok[6] | s_i_ok[7];
  if (!any_i) {
    if (jg < L) {
#pragma unroll
      for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t ig = i0 + i_base + r;
        if (ig < L) n_out[static_cast<uint64_t>(ig) * L + jg] = eps_denom;
      }
    }
    return;
  }

  if (!msa_mask) {
    if (wid == 0u) {
      float acc = 0.0f;
      if (seq_weights) {
        for (uint32_t s = lane; s < N_msa; s += 32u) acc += seq_weights[s];
        acc = opm_warp_sum_f32(acc);
      } else {
        acc = static_cast<float>(N_msa);
      }
      if (lane == 0u) s_w_sum[0] = acc + eps_denom;
    }
    __syncthreads();
    const float n_val = s_w_sum[0];
    if (jg < L) {
#pragma unroll
      for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t il = i_base + r;
        const uint32_t ig = i0 + il;
        if (ig < L) {
          const uint64_t idx = static_cast<uint64_t>(ig) * L + jg;
          const bool ok = j_valid && (s_i_ok[il] != 0u) &&
                          (!pair_mask_2d || pair_mask_2d[idx] != 0u);
          n_out[idx] = ok ? n_val : eps_denom;
        }
      }
    }
    return;
  }

  int32_t acc_i[4] = {0, 0, 0, 0};
  float acc_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const bool has_w = (seq_weights != nullptr);

  for (uint32_t s0 = 0u; s0 < N_msa; s0 += 32u) {
    // 1) Coalesced 16B/8B/4B load of msa_mask[s0..s0+32, j0..j0+128] + warp-shuffle 4x4 transpose.
    const uint32_t sg_row = s0 + (wid << 2) + sr;
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    if (sg_row < N_msa) {
      opm_load_mask16_nz(msa_mask + static_cast<uint64_t>(sg_row) * L, j0 + (j_lane << 4), L, w);
    }
#pragma unroll
    for (uint32_t c_u4 = 0u; c_u4 < 4u; ++c_u4) {
      const uint32_t r0 = __shfl_sync(0xffffffffu, w[c_u4], j_lane);
      const uint32_t r1 = __shfl_sync(0xffffffffu, w[c_u4], j_lane + 8u);
      const uint32_t r2 = __shfl_sync(0xffffffffu, w[c_u4], j_lane + 16u);
      const uint32_t r3 = __shfl_sync(0xffffffffu, w[c_u4], j_lane + 24u);
      const uint32_t sh = sr << 3;
      const uint32_t pack = ((r0 >> sh) & 0xffu) | (((r1 >> sh) & 0xffu) << 8) |
                            (((r2 >> sh) & 0xffu) << 16) | (((r3 >> sh) & 0xffu) << 24);
      s_mj_p[wid][(j_lane << 4) + (c_u4 << 2) + sr] = pack;
    }

    // 2) Load msa_mask[s0..s0+32, i0..i0+8] and optional seq_weights[s0..s0+32].
    if (tid < 64u) {
      const uint32_t sg_blk = tid >> 3;  // 0..7
      const uint32_t il = tid & 7u;      // 0..7
      const uint32_t ig = i0 + il;
      uint32_t pack_i = 0u;
      if (ig < L) {
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
          const uint32_t sg = s0 + (sg_blk << 2) + e;
          if (sg < N_msa && msa_mask[static_cast<uint64_t>(sg) * L + ig] != 0u) {
            pack_i |= (1u << (e << 3));
          }
        }
      }
      s_mi_p[sg_blk][il] = pack_i;
    }
    if (has_w && tid < 32u) {
      const uint32_t sg = s0 + tid;
      s_w[tid] = (sg < N_msa) ? seq_weights[sg] : 0.0f;
    }
    __syncthreads();

    // 3) Accumulate 32 MSA rows (4 per __dp4a when unweighted).
    const uint32_t k_lim = (N_msa - s0 < 32u) ? (N_msa - s0) : 32u;
    const uint32_t n_k = (k_lim + 3u) >> 2;
    if (!has_w) {
      for (uint32_t k = 0u; k < n_k; ++k) {
        const uint32_t mj_p = s_mj_p[k][j_loc];
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
          acc_i[r] = opm_dp4a_s8(s_mi_p[k][i_base + r], mj_p, acc_i[r]);
        }
      }
    } else {
      for (uint32_t k = 0u; k < n_k; ++k) {
        const uint32_t mj_p = s_mj_p[k][j_loc];
        const float w0 = s_w[(k << 2) + 0u];
        const float w1 = s_w[(k << 2) + 1u];
        const float w2 = s_w[(k << 2) + 2u];
        const float w3 = s_w[(k << 2) + 3u];
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
          const uint32_t both = s_mi_p[k][i_base + r] & mj_p;
          if (both != 0u) {
            float inc = 0.0f;
            if ((both & 0x000000ffu) != 0u) inc += w0;
            if ((both & 0x0000ff00u) != 0u) inc += w1;
            if ((both & 0x00ff0000u) != 0u) inc += w2;
            if ((both & 0xff000000u) != 0u) inc += w3;
            acc_f[r] += inc;
          }
        }
      }
    }
    __syncthreads();
  }

  if (jg < L) {
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
      const uint32_t il = i_base + r;
      const uint32_t ig = i0 + il;
      if (ig < L) {
        const uint64_t idx = static_cast<uint64_t>(ig) * L + jg;
        const bool ok = j_valid && (s_i_ok[il] != 0u) &&
                        (!pair_mask_2d || pair_mask_2d[idx] != 0u);
        const float num = has_w ? acc_f[r] : static_cast<float>(acc_i[r]);
        n_out[idx] = ok ? (num + eps_denom) : eps_denom;
      }
    }
  }
}

// Vectorized uint4 SMEM-transposed reorder (+ optional inv_denom scaling) for C_opm == 32:
//   P_raw[ii*32 + a, jj*32 + b] BF16 -> P_out[ii*nj + jj, a*32 + b] BF16.
// Both source rows (stride = nj*32 BF16 = nj*64 B) and destination rows (1024 BF16 = 2 KiB)
// are ALWAYS 64B-aligned for arbitrary ni >= 1, nj >= 1!
// Tile: 1 i-row x 8 j-cols x 32 a x 32 b (SMEM = 16,416 B). Grid: ((nj + 7) / 8, ni), block: 256.
template <bool APPLY_INV_DENOM>
__global__ void __launch_bounds__(256) opm_reorder_scale_bf16_u4_kernel(
    const bf* __restrict__ P_raw,
    const float* __restrict__ n_ij,
    bf* __restrict__ P_out,
    uint32_t i0, uint32_t j0, uint32_t ni, uint32_t nj, uint32_t L) {
  __shared__ alignas(16) uint4 s_t[8u * 32u * 4u];  // 16 KiB
  __shared__ float s_inv[8u];                       //  32 B

  const uint32_t jj0 = blockIdx.x << 3;
  const uint32_t ii = blockIdx.y;
  if (ii >= ni || jj0 >= nj) return;

  const uint32_t tid = threadIdx.x;
  if constexpr (APPLY_INV_DENOM) {
    if (tid < 8u) {
      const uint32_t jj = jj0 + tid;
      float inv_v = 0.0f;
      if (jj < nj) {
        const float d = n_ij[static_cast<uint64_t>(i0 + ii) * L + (j0 + jj)];
        if (d > 0.0f && isfinite(d)) inv_v = 1.0f / d;
      }
      s_inv[tid] = inv_v;
    }
    __syncthreads();
  }

  const uint4* raw_u4 = reinterpret_cast<const uint4*>(P_raw);
  const uint64_t stride_u4 = static_cast<uint64_t>(nj) << 2;
  const uint32_t jb = tid & 31u;
  const uint32_t jj_loc_ld = jb >> 2;  // 0..7
  const uint32_t b_u4 = jb & 3u;       // 0..3
  const uint32_t jj_ld = jj0 + jj_loc_ld;
  const uint32_t a0 = tid >> 5;        // 0..7
  const float sc = APPLY_INV_DENOM ? s_inv[jj_loc_ld] : 1.0f;

#pragma unroll
  for (uint32_t step = 0u; step < 4u; ++step) {
    const uint32_t a = a0 + (step << 3);
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (jj_ld < nj) {
      const uint64_t src_idx =
          (static_cast<uint64_t>(ii) * 32ULL + a) * stride_u4 + (static_cast<uint64_t>(jj_ld) << 2) + b_u4;
      v = raw_u4[src_idx];
      if constexpr (APPLY_INV_DENOM) {
        v = opm_scale_u4_bf16(v, sc);
      }
    }
    s_t[(jj_loc_ld << 7) + (a << 2) + b_u4] = v;
  }
  __syncthreads();

  uint4* out_u4 = reinterpret_cast<uint4*>(P_out);
  const uint32_t ab_u4 = tid & 127u;
  const uint32_t j_half = tid >> 7;
#pragma unroll
  for (uint32_t step = 0u; step < 4u; ++step) {
    const uint32_t jj_loc = (step << 1) + j_half;
    const uint32_t jj = jj0 + jj_loc;
    if (jj < nj) {
      const uint64_t dst_pair = static_cast<uint64_t>(ii) * nj + jj;
      out_u4[(dst_pair << 7) + ab_u4] = s_t[(jj_loc << 7) + ab_u4];
    }
  }
}

// Vectorized uint4 OPM epilogue kernel fusing b_out + seq_mask + pair_mask_2d + inv_denom + z_in.
// Exact alias-safe for z_in == z_out. Precondition: (C_z & 7) == 0, 16B-aligned z_in/z_out/delta_tile.
// Grid: ((nj + 15) / 16, ni), block: 256 (16 pairs/CTA x 16 lanes/pair, zero integer divisions!).
__global__ void __launch_bounds__(256) opm_epilogue_tile_u4_kernel(
    const bf* z_in,
    const bf* __restrict__ delta_tile,
    const float* __restrict__ b_out,
    const float* __restrict__ n_ij,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* z_out,
    uint32_t i0, uint32_t j0, uint32_t ni, uint32_t nj,
    uint32_t L, uint32_t C_z, float inv_denom_const, uint8_t bias_after_mean,
    uint8_t preserve_invalid) {
  const uint32_t tid = threadIdx.x;
  const uint32_t p_loc = tid >> 4;   // 0..15
  const uint32_t sub = tid & 15u;    // 0..15
  const uint32_t jj = (blockIdx.x << 4) + p_loc;
  const uint32_t ii = blockIdx.y;
  if (ii >= ni || jj >= nj) return;

  const uint32_t ig = i0 + ii;
  const uint32_t jg = j0 + jj;
  const uint64_t z_row = static_cast<uint64_t>(ig) * L + jg;
  const uint64_t pij = static_cast<uint64_t>(ii) * nj + jj;
  const uint32_t cz_u4 = C_z >> 3;

  const uint4* z_in_u4 = reinterpret_cast<const uint4*>(z_in) + z_row * cz_u4;
  const uint4* d_u4 = reinterpret_cast<const uint4*>(delta_tile) + pij * cz_u4;
  uint4* z_out_u4 = reinterpret_cast<uint4*>(z_out) + z_row * cz_u4;

  const bool pair_ok =
      (!seq_mask || (seq_mask[ig] != 0u && seq_mask[jg] != 0u)) &&
      (!pair_mask_2d || pair_mask_2d[z_row] != 0u);
  if (!pair_ok) {
    if (preserve_invalid != 0u) {
      if (z_out_u4 != z_in_u4) {
        for (uint32_t c8 = sub; c8 < cz_u4; c8 += 16u) z_out_u4[c8] = z_in_u4[c8];
      }
    } else {
      for (uint32_t c8 = sub; c8 < cz_u4; c8 += 16u) {
        z_out_u4[c8] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  float inv_v = 1.0f;
  if (!bias_after_mean) {
    if (n_ij) {
      const float d = n_ij[z_row];
      inv_v = (d > 0.0f && isfinite(d)) ? (1.0f / d) : 0.0f;
    } else {
      inv_v = inv_denom_const;
    }
  }

  for (uint32_t c8 = sub; c8 < cz_u4; c8 += 16u) {
    const uint4 dv = d_u4[c8];
    const uint4 zv = z_in_u4[c8];
    float b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (b_out) {
      const uint32_t cb = c8 << 3;
#pragma unroll
      for (uint32_t e = 0u; e < 8u; ++e) b[e] = b_out[cb + e];
    }
    float z[8] = {
        opm_bf16_lo(zv.x), opm_bf16_hi(zv.x), opm_bf16_lo(zv.y), opm_bf16_hi(zv.y),
        opm_bf16_lo(zv.z), opm_bf16_hi(zv.z), opm_bf16_lo(zv.w), opm_bf16_hi(zv.w)};
    float d[8] = {
        opm_bf16_lo(dv.x), opm_bf16_hi(dv.x), opm_bf16_lo(dv.y), opm_bf16_hi(dv.y),
        opm_bf16_lo(dv.z), opm_bf16_hi(dv.z), opm_bf16_lo(dv.w), opm_bf16_hi(dv.w)};
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
      const float z_clean = isfinite(z[e]) ? z[e] : 0.0f;
      const float upd = bias_after_mean ? (d[e] + b[e]) : ((d[e] + b[e]) * inv_v);
      z[e] = z_clean + upd;
    }
    z_out_u4[c8] = make_uint4(
        opm_pack_bf16x2(z[0], z[1]), opm_pack_bf16x2(z[2], z[3]),
        opm_pack_bf16x2(z[4], z[5]), opm_pack_bf16x2(z[6], z[7]));
  }
}

// Compute pair-bias row softmax ONCE per block: w[h, i, j] = softmax_j(b[i, j, h] + mask).
__global__ void __launch_bounds__(128) pwa_bias_softmax_kernel(
    const bf* __restrict__ b_llh,  // [L, L, H_m]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ w_hll,        // [H_m, L, L]
    uint32_t L, uint32_t H_m, float mask_bias) {
  const uint64_t row_id = static_cast<uint64_t>(blockIdx.x) * 4ULL + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t total_rows = static_cast<uint64_t>(H_m) * L;
  if (row_id >= total_rows) return;
  const uint32_t i = static_cast<uint32_t>(row_id % L);
  const uint32_t h = static_cast<uint32_t>(row_id / L);
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const bool qi_valid = (!seq_mask || seq_mask[i] != 0u);

  float m_loc = -FLT_MAX;
  for (uint32_t j = lane; j < L; j += 32u) {
    const uint64_t p = static_cast<uint64_t>(i) * L + j;
    const bool ok = (!seq_mask || seq_mask[j] != 0u) && (!pair_mask_2d || pair_mask_2d[p] != 0u);
    const float v = __bfloat162float(b_llh[p * H_m + h]) + (ok ? 0.0f : mask_bias);
    m_loc = fmaxf(m_loc, v);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, o));
  }

  float l_loc = 0.0f;
  for (uint32_t j = lane; j < L; j += 32u) {
    const uint64_t p = static_cast<uint64_t>(i) * L + j;
    const bool ok = (!seq_mask || seq_mask[j] != 0u) && (!pair_mask_2d || pair_mask_2d[p] != 0u);
    const float v = __bfloat162float(b_llh[p * H_m + h]) + (ok ? 0.0f : mask_bias);
    l_loc += __expf(v - m_loc);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    l_loc += __shfl_xor_sync(0xffffffffu, l_loc, o);
  }

  const float inv_l = (l_loc > 0.0f && qi_valid) ? (1.0f / l_loc) : 0.0f;
  bf* dst = w_hll + static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * L;
  for (uint32_t j = lane; j < L; j += 32u) {
    const uint64_t p = static_cast<uint64_t>(i) * L + j;
    const bool ok = (!seq_mask || seq_mask[j] != 0u) && (!pair_mask_2d || pair_mask_2d[p] != 0u);
    const float v = __bfloat162float(b_llh[p * H_m + h]) + (ok ? 0.0f : mask_bias);
    dst[j] = __float2bfloat16_rn(__expf(v - m_loc) * inv_l);
  }
}

// Pack VG[R, L, 2*H_m*D_m] -> V_t[H_m, L, R*D_m] (strided-batched GEMM operand).
__global__ void __launch_bounds__(256) pwa_pack_v_kernel(
    const bf* __restrict__ vg,   // [R, L, 2*H_m*D_m]
    bf* __restrict__ v_t,        // [H_m, L, R*D_m]
    uint32_t R, uint32_t L, uint32_t H_m, uint32_t D_m) {
  const uint32_t HD = H_m * D_m;
  const uint64_t total = static_cast<uint64_t>(R) * L * HD;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t d = static_cast<uint32_t>(idx % D_m);
    const uint64_t rlh = idx / D_m;
    const uint32_t h = static_cast<uint32_t>(rlh % H_m);
    const uint64_t rl = rlh / H_m;
    const uint32_t j = static_cast<uint32_t>(rl % L);
    const uint32_t r = static_cast<uint32_t>(rl / L);
    const uint64_t src = rl * (2ULL * HD) + h * D_m + d;
    const uint64_t dst = ((static_cast<uint64_t>(h) * L + j) * R + r) * D_m + d;
    v_t[dst] = vg[src];
  }
}

// Transpose O_t[H_m, L, R*D_m] back to [R*L, H_m*D_m] fused with sigmoid(G).
__global__ void __launch_bounds__(256) pwa_unpack_gate_kernel(
    const bf* __restrict__ o_t,  // [H_m, L, R*D_m]
    const bf* __restrict__ vg,   // [R, L, 2*H_m*D_m] (second half is G)
    bf* __restrict__ o_gated,    // [R*L, H_m*D_m]
    uint32_t R, uint32_t L, uint32_t H_m, uint32_t D_m) {
  const uint32_t HD = H_m * D_m;
  const uint64_t total = static_cast<uint64_t>(R) * L * HD;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t d = static_cast<uint32_t>(idx % D_m);
    const uint64_t rlh = idx / D_m;
    const uint32_t h = static_cast<uint32_t>(rlh % H_m);
    const uint64_t rl = rlh / H_m;
    const uint32_t i = static_cast<uint32_t>(rl % L);
    const uint32_t r = static_cast<uint32_t>(rl / L);
    const uint64_t o_idx = ((static_cast<uint64_t>(h) * L + i) * R + r) * D_m + d;
    const uint64_t g_idx = rl * (2ULL * HD) + HD + h * D_m + d;
    const float g = sigmoid_f32(__bfloat162float(vg[g_idx]));
    o_gated[idx] = __float2bfloat16_rn(__bfloat162float(o_t[o_idx]) * g);
  }
}

inline unsigned grid_256(uint64_t elems) noexcept {
  const uint64_t b = (elems + 255ULL) / 256ULL;
  return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
}

}  // namespace

int32_t pf_opm_fwd_launch(
    const PfOpmParams& p,
    const void* m_in,
    const void* z_in,
    void* z_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* msa_mask_u8,
    const uint8_t* pair_mask_2d,
    const float* seq_weights_f32,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.L == 0u || p.N_msa == 0u || p.C_m == 0u || p.C_z == 0u) return AFM_PF_OK;
  if (!m_in || !z_in || !z_out || !p.w_lr || !p.w_out || !scratch) return AFM_PF_ERR_INVALID_ARG;

  const uint32_t N16 = (p.N_msa + 15u) & ~15u;
  const uint32_t CC = p.C_opm * p.C_opm;
  const uint32_t I_max = std::min<uint32_t>(p.L, kOpmTileI);
  const uint32_t J_max = std::min<uint32_t>(p.L, kOpmTileJ);
  const uint64_t mn_b = pf_align256(static_cast<uint64_t>(p.N_msa) * p.L * p.C_m * 2ULL);
  const uint64_t lr_b = pf_align256(static_cast<uint64_t>(p.L) * p.C_opm * N16 * 2ULL);
  const uint64_t pf_b = pf_align256(static_cast<uint64_t>(I_max) * J_max * CC * 4ULL);
  const uint64_t pb_b = pf_align256(static_cast<uint64_t>(I_max) * J_max * CC * 2ULL);
  const uint64_t nij_b = pf_align256(static_cast<uint64_t>(p.L) * p.L * 4ULL);
  const uint64_t dz_b = pf_align256(static_cast<uint64_t>(I_max) * J_max * p.C_z * 2ULL);
  const uint64_t need = mn_b + 2ULL * lr_b + pf_b + pb_b + nij_b + dz_b;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  auto* ws = static_cast<uint8_t*>(scratch);
  const bool need_nij = (msa_mask_u8 != nullptr) || (seq_weights_f32 != nullptr);
  const bool can_reuse_mn_layout =
      (p.C_opm == 32u) && (p.C_m >= 16u) && (p.C_m <= 256u) && ((p.C_m & 15u) == 0u) &&
      (p.norm_kind <= AFM_PF_NORM_IDENTITY) &&
      (p.L <= 262140u) && (N16 <= 2097120u) &&
      opm_ptr_aligned16(m_in) && opm_ptr_aligned16(p.w_lr) &&
      opm_ptr_aligned16(ws);

  // When fused LN+L/R runs, m_n is never materialized: place L_proj/R_proj at offset 0 so
  // the freed mn_b (175 MiB at L=1400, N=1024) merges into the chunked Factorization-B pool!
  // Always place live n_ij strictly before pool_ptr so chunked Factorization-B tiles
  // (P_raw_bf16 / P_tile_bf16 / dz_tile) and FP32 fallback tiles can never alias n_ij.
  const uint64_t prefix_b = can_reuse_mn_layout ? (2ULL * lr_b) : (mn_b + 2ULL * lr_b);
  const uint64_t nij_used = need_nij ? nij_b : 0ULL;
  bf* m_n = can_reuse_mn_layout ? nullptr : reinterpret_cast<bf*>(ws);
  bf* L_proj = can_reuse_mn_layout ? reinterpret_cast<bf*>(ws) : reinterpret_cast<bf*>(ws + mn_b);
  bf* R_proj = can_reuse_mn_layout ? reinterpret_cast<bf*>(ws + lr_b) : reinterpret_cast<bf*>(ws + mn_b + lr_b);
  float* n_ij = need_nij ? reinterpret_cast<float*>(ws + prefix_b) : nullptr;
  uint8_t* pool_ptr = ws + prefix_b + nij_used;
  const uint64_t pool_bytes = need - (prefix_b + nij_used);
  float* P_f32 = reinterpret_cast<float*>(pool_ptr);
  bf* P_bf16 = reinterpret_cast<bf*>(pool_ptr + pf_b);
  bf* delta_z = reinterpret_cast<bf*>(pool_ptr + pf_b + pb_b);

  const bool use_fused_ln_proj = can_reuse_mn_layout;

  // Keep SMEM-fused TI=4x4 kernel only for small L < 256; for L >= 256, Chunked
  // Factorization-B cuBLAS reuses W_out 1024x better and hits Blackwell 256x128 TMA tiles!
  const bool use_tc_opm =
      (p.C_opm == 32u) && (p.C_z >= 16u) && ((p.C_z & 15u) == 0u) &&
      (p.L < kOpmFactBCuBlasMinL) &&
      opm_ptr_aligned16(L_proj) && opm_ptr_aligned16(R_proj) &&
      opm_ptr_aligned16(p.w_out) && opm_ptr_aligned16(z_in) && opm_ptr_aligned16(z_out);

  const float denom_c = static_cast<float>(p.N_msa) + p.eps_denom;
  const float inv_denom_const = (denom_c > 0.0f && std::isfinite(denom_c)) ? (1.0f / denom_c) : 0.0f;

  // Zero-cuBLAS fast path when both fused LN+L/R and small-L SMEM-fused TC OPM qualify.
  if (use_fused_ln_proj && use_tc_opm) {
    const dim3 g_lr((p.L + 3u) >> 2, (p.N_msa + 31u) >> 5);
    if (p.C_m == 64u) {
      opm_fused_ln_proj_pack_bf16_kernel<true><<<g_lr, 256, 0, stream>>>(
          static_cast<const bf*>(m_in), p.ln_s, p.ln_b, static_cast<const bf*>(p.w_lr),
          p.b_l, p.b_r, seq_mask_u8, msa_mask_u8, seq_weights_f32,
          L_proj, R_proj, p.L, p.N_msa, N16, p.C_m,
          p.norm_kind, p.has_scale, p.has_offset, p.eps_norm);
    } else {
      opm_fused_ln_proj_pack_bf16_kernel<false><<<g_lr, 256, 0, stream>>>(
          static_cast<const bf*>(m_in), p.ln_s, p.ln_b, static_cast<const bf*>(p.w_lr),
          p.b_l, p.b_r, seq_mask_u8, msa_mask_u8, seq_weights_f32,
          L_proj, R_proj, p.L, p.N_msa, N16, p.C_m,
          p.norm_kind, p.has_scale, p.has_offset, p.eps_norm);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    const dim3 g_opm((p.L + 3u) >> 2, (p.L + 3u) >> 2);
    opm_tc_fused_fwd_kernel<<<g_opm, 256, 0, stream>>>(
        L_proj, R_proj, static_cast<const bf*>(p.w_out), p.b_out,
        seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32,
        static_cast<const bf*>(z_in), static_cast<bf*>(z_out),
        p.L, p.N_msa, N16, p.C_z, p.eps_denom, inv_denom_const, p.bias_after_mean,
        p.preserve_invalid);
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();
  int32_t rc = AFM_PF_OK;

  if (use_fused_ln_proj) {
    const dim3 g_lr((p.L + 3u) >> 2, (p.N_msa + 31u) >> 5);
    if (p.C_m == 64u) {
      opm_fused_ln_proj_pack_bf16_kernel<true><<<g_lr, 256, 0, stream>>>(
          static_cast<const bf*>(m_in), p.ln_s, p.ln_b, static_cast<const bf*>(p.w_lr),
          p.b_l, p.b_r, seq_mask_u8, msa_mask_u8, seq_weights_f32,
          L_proj, R_proj, p.L, p.N_msa, N16, p.C_m,
          p.norm_kind, p.has_scale, p.has_offset, p.eps_norm);
    } else {
      opm_fused_ln_proj_pack_bf16_kernel<false><<<g_lr, 256, 0, stream>>>(
          static_cast<const bf*>(m_in), p.ln_s, p.ln_b, static_cast<const bf*>(p.w_lr),
          p.b_l, p.b_r, seq_mask_u8, msa_mask_u8, seq_weights_f32,
          L_proj, R_proj, p.L, p.N_msa, N16, p.C_m,
          p.norm_kind, p.has_scale, p.has_offset, p.eps_norm);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  } else {
    const uint64_t NL = static_cast<uint64_t>(p.N_msa) * p.L;
    rc = pf_norm_rows_launch(
        m_in, m_n, nullptr, NL, p.C_m, p.norm_kind, p.has_scale, p.has_offset,
        p.ln_s, p.ln_b, p.eps_norm, stream);
    if (rc != AFM_PF_OK) return rc;

    // Reuse P_bf16 / P_f32 transiently to hold [N_msa*L, 2*C_opm] if it fits, else chunk rows.
    const uint64_t lr_row_b = static_cast<uint64_t>(2u * p.C_opm) * 2ULL;
    const uint64_t lr_raw_cap = (pf_b + pb_b) / lr_row_b;
    if (lr_raw_cap < static_cast<uint64_t>(p.L)) return AFM_PF_ERR_OOM;
    bf* lr_tmp = reinterpret_cast<bf*>(P_f32);
    const uint32_t s_chunk = static_cast<uint32_t>(std::min<uint64_t>(p.N_msa, lr_raw_cap / p.L));

    // Project and pack in sequence chunks (zero overflow even at N_msa=5120, L=2048).
    for (uint32_t s0 = 0; s0 < p.N_msa; s0 += s_chunk) {
      const uint32_t ns = std::min<uint32_t>(s_chunk, p.N_msa - s0);
      const uint64_t rows = static_cast<uint64_t>(ns) * p.L;
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(rows), static_cast<int>(2u * p.C_opm), static_cast<int>(p.C_m),
          m_n + static_cast<uint64_t>(s0) * p.L * p.C_m, static_cast<int>(p.C_m),
          p.w_lr, static_cast<int>(p.C_m),
          lr_tmp, static_cast<int>(2u * p.C_opm));
      if (rc != AFM_PF_OK) return rc;
      const uint64_t tot = static_cast<uint64_t>(p.L) * p.C_opm * N16;
      const uint64_t chunk_tot = static_cast<uint64_t>(p.L) * p.C_opm * ns;
      // Clear pad cols once when s0 == 0 iff N_msa is not 16-aligned (otherwise pack overwrites 100%!).
      if (s0 == 0u && p.N_msa != N16) {
        if (cudaMemsetAsync(L_proj, 0, static_cast<size_t>(tot * 2ULL), stream) != cudaSuccess ||
            cudaMemsetAsync(R_proj, 0, static_cast<size_t>(tot * 2ULL), stream) != cudaSuccess) {
          return AFM_PF_ERR_CUDA;
        }
      }
      opm_pack_lr_kernel<<<grid_256(chunk_tot), 256, 0, stream>>>(
          lr_tmp, p.b_l, p.b_r, seq_mask_u8,
          msa_mask_u8 ? (msa_mask_u8 + static_cast<uint64_t>(s0) * p.L) : nullptr,
          seq_weights_f32 ? (seq_weights_f32 + s0) : nullptr,
          L_proj, R_proj, p.L, s0, ns, N16, p.C_opm);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  }

  if (use_tc_opm) {
    const dim3 g_opm((p.L + 3u) >> 2, (p.L + 3u) >> 2);
    opm_tc_fused_fwd_kernel<<<g_opm, 256, 0, stream>>>(
        L_proj, R_proj, static_cast<const bf*>(p.w_out), p.b_out,
        seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32,
        static_cast<const bf*>(z_in), static_cast<bf*>(z_out),
        p.L, p.N_msa, N16, p.C_z, p.eps_denom, inv_denom_const, p.bias_after_mean,
        p.preserve_invalid);
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  if (n_ij != nullptr) {
    if (!msa_mask_u8 && !seq_weights_f32) {
      opm_denom_const_kernel<<<static_cast<unsigned>((L2 + 255ULL) / 256ULL), 256, 0, stream>>>(
          seq_mask_u8, pair_mask_2d, n_ij, p.L, denom_c, p.eps_denom);
    } else if (p.L <= 65535u) {
      const dim3 g_den((p.L + 127u) >> 7, (p.L + 7u) >> 3);
      opm_denom_vec_kernel<<<g_den, 256, 0, stream>>>(
          seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32, n_ij, p.L, p.N_msa, p.eps_denom);
    } else {
      opm_denom_kernel<<<static_cast<unsigned>((L2 + 255ULL) / 256ULL), 256, 0, stream>>>(
          seq_mask_u8, msa_mask_u8, pair_mask_2d, seq_weights_f32, n_ij, p.L, p.N_msa, p.eps_denom);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  // Wave-8 high-throughput Chunked Factorization-B BF16 cuBLAS path (C_opm == 32, C_z % 8 == 0):
  //   - Phase 1: cuBLAS BF16xBF16->FP32->BF16 GEMM directly (2x less HBM vs P_f32!; folds
  //              alpha=inv_denom_const directly when unmasked & bias_after_mean==1!).
  //   - Phase 1.5: uint4 SMEM-transposed opm_reorder_scale_bf16_u4_kernel.
  //   - Phase 2: cuBLAS P_bf16[I_c*J_c, 1024] @ W_out^T (W_out reused across up to 16,384 pairs!);
  //              direct beta=1.0 into z_out when unmasked & J_c==L, else vectorized uint4 epilogue.
  //   - Outer j0 / inner i0 loop order keeps R_proj slice (16 MiB) pinned in L2 (3.7x less DRAM!).
  const bool fold_denom_in_p1 =
      (!need_nij) && ((p.bias_after_mean != 0u) || (!p.b_out));
  const bool allow_direct_beta1 =
      (!p.b_out) && (!seq_mask_u8) && (!pair_mask_2d) && (z_out == z_in) &&
      (fold_denom_in_p1 || (p.bias_after_mean != 0u));
  PfOpmFactBPlan fp{};
  const bool use_factb_bf16 =
      (p.C_opm == 32u) && (p.L <= 65535u) && (N16 <= 2097120u) &&
      ((p.C_z & 7u) == 0u) &&
      opm_ptr_aligned16(L_proj) && opm_ptr_aligned16(R_proj) &&
      opm_ptr_aligned16(p.w_out) && opm_ptr_aligned16(z_in) && opm_ptr_aligned16(z_out) &&
      opm_ptr_aligned16(pool_ptr) &&
      pf_opm_plan_factb_bf16_chunk(p.L, p.C_opm, p.C_z, pool_bytes, allow_direct_beta1, &fp);
  if (use_factb_bf16) {
    bf* P_raw_bf16 = reinterpret_cast<bf*>(pool_ptr);
    bf* P_tile_bf16 = reinterpret_cast<bf*>(pool_ptr + fp.p_raw_bytes);
    bf* dz_tile = fp.direct_beta1 ? nullptr
                                  : reinterpret_cast<bf*>(pool_ptr + fp.p_raw_bytes + fp.p_bf16_bytes);
    const float alpha_p1 = fold_denom_in_p1 ? inv_denom_const : 1.0f;
    const float beta_p1 = 0.0f;
    const bool scale_in_reorder = need_nij && (p.bias_after_mean != 0u);
    const uint8_t ep_bias_after_mean =
        (fold_denom_in_p1 || (p.bias_after_mean != 0u)) ? 1u : 0u;

    for (uint32_t j0 = 0u; j0 < p.L; j0 += fp.j_c) {
      const uint32_t nj = std::min<uint32_t>(fp.j_c, p.L - j0);
      const int N_gemm = static_cast<int>(nj * p.C_opm);
      const bf* B_ptr = R_proj + static_cast<uint64_t>(j0) * p.C_opm * N16;
      for (uint32_t i0 = 0u; i0 < p.L; i0 += fp.i_c) {
        const uint32_t ni = std::min<uint32_t>(fp.i_c, p.L - i0);
        const int M_gemm = static_cast<int>(ni * p.C_opm);
        const bf* A_ptr = L_proj + static_cast<uint64_t>(i0) * p.C_opm * N16;

        // Row-major P_raw_bf16[M_gemm, N_gemm] = A[M_gemm, N16] @ B[N_gemm, N16]^T.
        const cublasStatus_t cst = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            N_gemm, M_gemm, static_cast<int>(N16),
            &alpha_p1,
            B_ptr, CUDA_R_16BF, static_cast<int>(N16),
            A_ptr, CUDA_R_16BF, static_cast<int>(N16),
            &beta_p1,
            P_raw_bf16, CUDA_R_16BF, N_gemm,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;

        const dim3 g_re((nj + 7u) >> 3, ni);
        if (scale_in_reorder) {
          opm_reorder_scale_bf16_u4_kernel<true><<<g_re, 256, 0, stream>>>(
              P_raw_bf16, n_ij, P_tile_bf16, i0, j0, ni, nj, p.L);
        } else {
          opm_reorder_scale_bf16_u4_kernel<false><<<g_re, 256, 0, stream>>>(
              P_raw_bf16, nullptr, P_tile_bf16, i0, j0, ni, nj, p.L);
        }
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

        if (fp.direct_beta1) {
          bf* z_dst = static_cast<bf*>(z_out) + static_cast<uint64_t>(i0) * p.L * p.C_z;
          rc = pf_rm_gemm_nt_bf16(
              h, static_cast<int>(ni * nj), static_cast<int>(p.C_z), static_cast<int>(CC),
              P_tile_bf16, static_cast<int>(CC), p.w_out, static_cast<int>(CC),
              z_dst, static_cast<int>(p.C_z), 1.0f, 1.0f);
          if (rc != AFM_PF_OK) return rc;
        } else {
          rc = pf_rm_gemm_nt_bf16(
              h, static_cast<int>(ni * nj), static_cast<int>(p.C_z), static_cast<int>(CC),
              P_tile_bf16, static_cast<int>(CC), p.w_out, static_cast<int>(CC),
              dz_tile, static_cast<int>(p.C_z));
          if (rc != AFM_PF_OK) return rc;

          const dim3 g_ep((nj + 15u) >> 4, ni);
          opm_epilogue_tile_u4_kernel<<<g_ep, 256, 0, stream>>>(
              static_cast<const bf*>(z_in), dz_tile, p.b_out, n_ij, seq_mask_u8, pair_mask_2d,
              static_cast<bf*>(z_out), i0, j0, ni, nj, p.L, p.C_z, inv_denom_const,
              ep_bias_after_mean, p.preserve_invalid);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        }
      }
    }
    return AFM_PF_OK;
  }

  // 2D-tiled Factorization-B outer product GEMM accumulated in FP32 (general C_opm / unaligned fallback).
  const float alpha = 1.0f, beta = 0.0f;
  for (uint32_t i0 = 0; i0 < p.L; i0 += I_max) {
    const uint32_t ni = std::min<uint32_t>(I_max, p.L - i0);
    const int M_gemm = static_cast<int>(ni * p.C_opm);
    const bf* A_ptr = L_proj + static_cast<uint64_t>(i0) * p.C_opm * N16;
    for (uint32_t j0 = 0; j0 < p.L; j0 += J_max) {
      const uint32_t nj = std::min<uint32_t>(J_max, p.L - j0);
      const int N_gemm = static_cast<int>(nj * p.C_opm);
      const bf* B_ptr = R_proj + static_cast<uint64_t>(j0) * p.C_opm * N16;
      // Row-major P_f32[M, N] = A[M, N16] @ B[N, N16]^T -> col-major P^T = B @ A^T.
      const cublasStatus_t cst = cublasGemmEx(
          h, CUBLAS_OP_T, CUBLAS_OP_N,
          N_gemm, M_gemm, static_cast<int>(N16),
          &alpha,
          B_ptr, CUDA_R_16BF, static_cast<int>(N16),
          A_ptr, CUDA_R_16BF, static_cast<int>(N16),
          &beta,
          P_f32, CUDA_R_32F, N_gemm,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;

      const uint64_t tile_cc = static_cast<uint64_t>(ni) * nj * CC;
      opm_reorder_and_scale_tile_kernel<<<grid_256(tile_cc), 256, 0, stream>>>(
          P_f32, n_ij, P_bf16, i0, j0, ni, nj, p.L, p.C_opm, inv_denom_const, p.bias_after_mean);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(ni * nj), static_cast<int>(p.C_z), static_cast<int>(CC),
          P_bf16, static_cast<int>(CC), p.w_out, static_cast<int>(CC),
          delta_z, static_cast<int>(p.C_z));
      if (rc != AFM_PF_OK) return rc;

      const uint64_t tile_z = static_cast<uint64_t>(ni) * nj * p.C_z;
      opm_epilogue_tile_kernel<<<grid_256(tile_z), 256, 0, stream>>>(
          static_cast<const bf*>(z_in), delta_z, p.b_out, n_ij, seq_mask_u8, pair_mask_2d,
          static_cast<bf*>(z_out), i0, j0, ni, nj, p.L, p.C_z, inv_denom_const, p.bias_after_mean,
          p.preserve_invalid);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  }
  return AFM_PF_OK;
}

int32_t pf_msa_pwa_fwd_launch(
    const PfMsaPwaParams& p,
    const void* m_in,
    const void* z_in,
    void* m_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.L == 0u || p.N_msa == 0u || p.C_m == 0u || p.C_z == 0u || p.H_m == 0u || p.D_m == 0u) {
    return AFM_PF_OK;
  }
  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint32_t HD = p.H_m * p.D_m;
  const uint32_t R_max = static_cast<uint32_t>(
      std::max<uint64_t>(1ULL, std::min<uint64_t>(p.N_msa, std::min<uint64_t>(64ULL, kPwaChunkTokens / p.L))));

  const uint64_t w_b = pf_align256(static_cast<uint64_t>(p.H_m) * L2 * 2ULL);
  const uint64_t zn_b = pf_align256(L2 * p.C_z * 2ULL);
  const uint64_t mch_b = pf_align256(static_cast<uint64_t>(R_max) * p.L * p.C_m * 2ULL);
  const uint64_t vg_b = pf_align256(static_cast<uint64_t>(R_max) * p.L * HD * 2ULL);
  const uint64_t vt_b = pf_align256(static_cast<uint64_t>(p.H_m) * p.L * R_max * p.D_m * 2ULL);
  const uint64_t need = w_b + zn_b + mch_b + 3ULL * vg_b + std::max<uint64_t>(w_b, 2ULL * vt_b);
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* w_hll = reinterpret_cast<bf*>(ws);
  ws += w_b;
  bf* z_n = reinterpret_cast<bf*>(ws);
  ws += zn_b;
  bf* m_ch = reinterpret_cast<bf*>(ws);
  ws += mch_b;
  bf* vg = reinterpret_cast<bf*>(ws);
  ws += 2ULL * vg_b;
  bf* o_gated = reinterpret_cast<bf*>(ws);
  ws += vg_b;
  bf* v_t = reinterpret_cast<bf*>(ws);
  ws += vt_b;
  bf* o_t = reinterpret_cast<bf*>(ws);

  // 1) LN_z(z) -> linear(C_z -> H_m) -> row_softmax ONCE per block!
  int32_t rc = pf_norm_rows_launch(
      z_in, z_n, nullptr, L2, p.C_z,
      p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.ln_z_s, p.ln_z_b, p.eps_z, stream);
  if (rc != AFM_PF_OK) return rc;

  bf* b_llh = reinterpret_cast<bf*>(v_t);  // Transient reuse before chunk loop.
  rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(L2), static_cast<int>(p.H_m), static_cast<int>(p.C_z),
      z_n, static_cast<int>(p.C_z), p.z_proj_w, static_cast<int>(p.C_z),
      b_llh, static_cast<int>(p.H_m));
  if (rc != AFM_PF_OK) return rc;

  const uint64_t total_rows = static_cast<uint64_t>(p.H_m) * p.L;
  pwa_bias_softmax_kernel<<<static_cast<unsigned>((total_rows + 3ULL) / 4ULL), 128, 0, stream>>>(
      b_llh, seq_mask_u8, pair_mask_2d, w_hll, p.L, p.H_m, p.mask_bias);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  // 2) Chunk over MSA rows: LN_m -> VG -> single strided-batched GEMM O = w @ V -> gate -> W_o + res.
  const float alpha = 1.0f, beta = 0.0f;
  for (uint32_t r0 = 0; r0 < p.N_msa; r0 += R_max) {
    const uint32_t R = std::min<uint32_t>(R_max, p.N_msa - r0);
    const uint64_t tok = static_cast<uint64_t>(R) * p.L;
    const bf* m_src = static_cast<const bf*>(m_in) + static_cast<uint64_t>(r0) * p.L * p.C_m;
    bf* m_dst = static_cast<bf*>(m_out) + static_cast<uint64_t>(r0) * p.L * p.C_m;

    rc = pf_norm_rows_launch(
        m_src, m_ch, nullptr, tok, p.C_m,
        p.norm_m_kind, p.norm_m_scale, p.norm_m_offset, p.ln_m_s, p.ln_m_b, p.eps_m, stream);
    if (rc != AFM_PF_OK) return rc;

    rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(tok), static_cast<int>(2u * HD), static_cast<int>(p.C_m),
        m_ch, static_cast<int>(p.C_m), p.w_vg, static_cast<int>(p.C_m),
        vg, static_cast<int>(2u * HD));
    if (rc != AFM_PF_OK) return rc;

    pwa_pack_v_kernel<<<grid_256(tok * HD), 256, 0, stream>>>(vg, v_t, R, p.L, p.H_m, p.D_m);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    // Row-major O[H_m, L, R*D_m] = w[H_m, L, L] @ V[H_m, L, R*D_m]
    // <=> col-major O^T[R*D_m, L] = V^T[R*D_m, L] @ w^T[L, L].
    const int n_rd = static_cast<int>(R * p.D_m);
    const long long stride_w = static_cast<long long>(L2);
    const long long stride_v = static_cast<long long>(p.L) * n_rd;
    const cublasStatus_t cst = cublasGemmStridedBatchedEx(
        h, CUBLAS_OP_N, CUBLAS_OP_N,
        n_rd, static_cast<int>(p.L), static_cast<int>(p.L),
        &alpha,
        v_t, CUDA_R_16BF, n_rd, stride_v,
        w_hll, CUDA_R_16BF, static_cast<int>(p.L), stride_w,
        &beta,
        o_t, CUDA_R_16BF, n_rd, stride_v,
        static_cast<int>(p.H_m),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;

    pwa_unpack_gate_kernel<<<grid_256(tok * HD), 256, 0, stream>>>(o_t, vg, o_gated, R, p.L, p.H_m, p.D_m);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(tok), static_cast<int>(p.C_m), static_cast<int>(HD),
        o_gated, static_cast<int>(HD), p.w_o, static_cast<int>(HD),
        m_ch, static_cast<int>(p.C_m));
    if (rc != AFM_PF_OK) return rc;

    rc = pf_gated_residual_launch(m_src, m_ch, p.b_o, nullptr, nullptr, m_dst, tok, p.C_m, stream);
    if (rc != AFM_PF_OK) return rc;
  }
  return AFM_PF_OK;
}

}  // namespace ariax_formers::pf
