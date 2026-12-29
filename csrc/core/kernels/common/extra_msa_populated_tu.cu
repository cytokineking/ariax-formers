// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Wave-3 populated ExtraMsaStack (E = 1..5120, C_m = 64, C_z = 128) streamed
// CUDA kernels + zero-transpose fused MSAPairWeightedAveraging v2 launcher.
//
// Kernels implemented:
//   1. extra_msa_pair_bias_fwd_kernel + extra_msa_qkvg_fused_kernel +
//      extra_msa_row_attn_fwd_kernel (8x pair-bias SMEM reuse, D=8 warp-group dot,
//      ex2.approx.ftz.f32 online softmax, fused sigmoid(G)+W_o+Res, NaN-safe).
//   2. extra_msa_col_global_attn_fwd_kernel (true O(E*L) 3-pass fused column
//      global attention, 0 B HBM scratch, zero atomics, shared_kv={0,1}).
//   3. extra_msa_trans_fwd_kernel (SMEM-resident C=64, H=256 LN+W1+b1+ReLU+W2+b2+Res,
//      0 B HBM scratch, 1 launch, zero H=256 HBM tensor).
//   4. extra_msa_opm_project_tile_kernel + extra_msa_opm_accum_kernel +
//      extra_msa_opm_proj_epilogue_kernel (chunked E<=512, 32x32 pair-tiled FP32
//      accumulation before W_out + inv_norm + b_out + z_in, <= 6.01 MiB scratch).
//   5. pwa_fused_ln_bias_softmax_kernel + pwa_direct_weighted_sum_gate_kernel
//      (zero z_n, zero b_llh, zero v_t/o_t transpose buffers, 8x w SMEM reuse).
//
// Portable across sm_80/86/89/90a/100a/120a. Zero cudaMalloc/cudaFree/sync/getenv.

#include "extra_msa_populated.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

namespace ariax_formers::pf {
namespace {

using bf = __nv_bfloat16;

// ============================================================================
// Portable Device Math & Reduction Helpers
// ============================================================================

__device__ __forceinline__ float exp2_approx_f32(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float exp_fast_f32(float x) {
  constexpr float kLog2e = 1.44269504088896340736f;
  return exp2_approx_f32(x * kLog2e);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float round_bf16_f32(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float sanitize_f32(float x, bool is_live) {
  return (!is_live && !isfinite(x)) ? 0.0f : x;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  }
  return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

__device__ __forceinline__ bool seq_ok(uint32_t i, const uint8_t* seq_mask) {
  return (seq_mask == nullptr) || (seq_mask[i] != 0u);
}

__device__ __forceinline__ bool msa_ok(
    uint32_t s, uint32_t i, uint32_t L, const uint8_t* msa_mask) {
  return (msa_mask == nullptr) ||
         (msa_mask[static_cast<uint64_t>(s) * L + i] != 0u);
}

// Warp-level norm over 64 channels (2 elements per lane: d0 = 2*lane, d1 = 2*lane+1).
__device__ __forceinline__ void warp_norm64(
    float& x0, float& x1,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    const float* gamma, const float* beta, float eps, uint32_t lane) {
  if (norm_kind == AFM_PF_NORM_IDENTITY) return;
  const float mean = (norm_kind == AFM_PF_NORM_LN)
                         ? (warp_sum_f32(x0 + x1) * (1.0f / 64.0f))
                         : 0.0f;
  const float d0 = x0 - mean;
  const float d1 = x1 - mean;
  const float var = warp_sum_f32(fmaf(d0, d0, d1 * d1)) * (1.0f / 64.0f);
  const float rstd = rsqrtf(var + eps);
  float y0 = d0 * rstd;
  float y1 = d1 * rstd;
  const uint32_t c0 = lane * 2u;
  if (has_scale && gamma) {
    y0 *= gamma[c0];
    y1 *= gamma[c0 + 1u];
  }
  if (has_offset && beta) {
    y0 += beta[c0];
    y1 += beta[c0 + 1u];
  }
  x0 = y0;
  x1 = y1;
}

inline unsigned grid_256_clamped(uint64_t elems) noexcept {
  const uint64_t b = (elems + 255ULL) / 256ULL;
  return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
}

// ============================================================================
// 1. Streamed Extra-MSA MSARowAttentionWithPairBias (C_m=64, H=8, D=8)
// ============================================================================

// Precompute pair_bias[nq, L, 8] BF16 for active query strip [q0, q0+nq).
// Fuses LN_z(z[i, j, 128]) + W_z[8, 128] so LN(z) (1 GiB at L=2048) never hits HBM.
// Grid: (L, nq) -> 256 threads? Actually 1 warp handles 1 (i, j) pair, 8 pairs/CTA!
__global__ void __launch_bounds__(256) extra_msa_pair_bias_fwd_kernel(
    const bf* __restrict__ z_in,       // [L, L, 128]
    const float* __restrict__ ln_z_s,  // [128]
    const float* __restrict__ ln_z_b,  // [128]
    const bf* __restrict__ w_z,        // [8, 128]
    bf* __restrict__ pair_bias,        // [nq, L, 8]
    uint32_t q0, uint32_t nq, uint32_t L,
    uint8_t norm_z_kind, uint8_t norm_z_scale, uint8_t norm_z_offset, float eps_z) {
  __shared__ bf s_wz[kExtraHeads][kExtraCz];   // 2 KiB
  __shared__ float s_ln_s[kExtraCz];           // 512 B
  __shared__ float s_ln_b[kExtraCz];           // 512 B

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31;

  for (uint32_t idx = tid; idx < kExtraHeads * kExtraCz; idx += 256u) {
    s_wz[idx / kExtraCz][idx % kExtraCz] = w_z[idx];
  }
  if (tid < kExtraCz) {
    s_ln_s[tid] = (norm_z_scale && ln_z_s) ? ln_z_s[tid] : 1.0f;
    s_ln_b[tid] = (norm_z_offset && ln_z_b) ? ln_z_b[tid] : 0.0f;
  }
  __syncthreads();

  const uint32_t ii = blockIdx.y;
  if (ii >= nq) return;
  const uint32_t i = q0 + ii;
  const uint32_t j = blockIdx.x * 8u + wid;
  if (j >= L) return;

  const uint64_t z_off = (static_cast<uint64_t>(i) * L + j) * kExtraCz + lane * 4u;
  float v[4];
  float sum = 0.0f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    float x = __bfloat162float(z_in[z_off + e]);
    if (!isfinite(x)) x = 0.0f;
    v[e] = x;
    sum += x;
  }
  if (norm_z_kind != AFM_PF_NORM_IDENTITY) {
    const float mean = (norm_z_kind == AFM_PF_NORM_LN)
                           ? (warp_sum_f32(sum) * (1.0f / 128.0f))
                           : 0.0f;
    float var = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float d = v[e] - mean;
      v[e] = d;
      var = fmaf(d, d, var);
    }
    const float rstd = rsqrtf(warp_sum_f32(var) * (1.0f / 128.0f) + eps_z);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint32_t c = lane * 4u + e;
      v[e] = v[e] * rstd * s_ln_s[c] + s_ln_b[c];
    }
  }

  bf* dst = pair_bias + (static_cast<uint64_t>(ii) * L + j) * kExtraHeads;
#pragma unroll
  for (uint32_t h = 0; h < kExtraHeads; ++h) {
    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc = fmaf(v[e], __bfloat162float(s_wz[h][lane * 4u + e]), acc);
    }
    acc = warp_sum_f32(acc);
    if (lane == 0u) dst[h] = __float2bfloat16_rn(acc);
  }
}

// Fused LN_m + (K, V) across full L and (Q, G) across active q_strip [q0, q0+nq)
// for one extra-MSA strip [e0, e0+ne). Sanitizes NaN-poisoned masked rows!
__global__ void __launch_bounds__(256) extra_msa_qkvg_fused_kernel(
    const bf* __restrict__ m_strip,    // [ne, L, 64]
    const float* __restrict__ ln_m_s,  // [64]
    const float* __restrict__ ln_m_b,  // [64]
    const bf* __restrict__ w_qkvg,     // [256, 64] (Q, K, V, G each [64, 64])
    bf* __restrict__ kv_buf,           // [ne, L, 128]
    bf* __restrict__ qg_buf,           // [ne, nq, 128]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    uint32_t q0, uint32_t nq, uint32_t e0, uint32_t ne, uint32_t L,
    uint8_t norm_m_kind, uint8_t norm_m_scale, uint8_t norm_m_offset, float eps_m) {
  __shared__ bf s_w[4 * kExtraCm][kExtraCm];  // 32 KiB (Q, K, V, G)
  __shared__ float s_ln_s[kExtraCm];          // 256 B
  __shared__ float s_ln_b[kExtraCm];          // 256 B
  __shared__ float s_mn[8][kExtraCm];         // 2 KiB

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31;

  for (uint32_t idx = tid; idx < 4u * kExtraCm * kExtraCm; idx += 256u) {
    s_w[idx / kExtraCm][idx % kExtraCm] = w_qkvg[idx];
  }
  if (tid < kExtraCm) {
    s_ln_s[tid] = (norm_m_scale && ln_m_s) ? ln_m_s[tid] : 1.0f;
    s_ln_b[tid] = (norm_m_offset && ln_m_b) ? ln_m_b[tid] : 0.0f;
  }
  __syncthreads();

  const uint64_t total = static_cast<uint64_t>(ne) * L;
  for (uint64_t t = static_cast<uint64_t>(blockIdx.x) * 8ULL + wid;
       t < total; t += static_cast<uint64_t>(gridDim.x) * 8ULL) {
    const uint32_t s_loc = static_cast<uint32_t>(t / L);
    const uint32_t j = static_cast<uint32_t>(t - static_cast<uint64_t>(s_loc) * L);
    const uint32_t s_glob = e0 + s_loc;
    const bool p_ok = seq_ok(j, seq_mask);
    const bool l_ok = p_ok && msa_ok(s_glob, j, L, msa_mask);
    const bool in_q = (j >= q0 && j < q0 + nq);
    const uint32_t q_loc = j - q0;

    if (!p_ok) {
      bf* kv_dst = kv_buf + t * (2ULL * kExtraCm);
      kv_dst[lane * 2u] = __float2bfloat16_rn(0.0f);
      kv_dst[lane * 2u + 1u] = __float2bfloat16_rn(0.0f);
      kv_dst[kExtraCm + lane * 2u] = __float2bfloat16_rn(0.0f);
      kv_dst[kExtraCm + lane * 2u + 1u] = __float2bfloat16_rn(0.0f);
      if (in_q) {
        bf* qg_dst = qg_buf + (static_cast<uint64_t>(s_loc) * nq + q_loc) * (2ULL * kExtraCm);
        qg_dst[lane * 2u] = __float2bfloat16_rn(0.0f);
        qg_dst[lane * 2u + 1u] = __float2bfloat16_rn(0.0f);
        qg_dst[kExtraCm + lane * 2u] = __float2bfloat16_rn(0.0f);
        qg_dst[kExtraCm + lane * 2u + 1u] = __float2bfloat16_rn(0.0f);
      }
      continue;
    }

    const uint64_t m_off = t * kExtraCm + lane * 2u;
    float x0 = sanitize_f32(__bfloat162float(m_strip[m_off]), l_ok);
    float x1 = sanitize_f32(__bfloat162float(m_strip[m_off + 1u]), l_ok);
    warp_norm64(x0, x1, norm_m_kind, norm_m_scale, norm_m_offset, s_ln_s, s_ln_b, eps_m, lane);
    s_mn[wid][lane * 2u] = x0;
    s_mn[wid][lane * 2u + 1u] = x1;
    __syncwarp();

    bf* kv_dst = kv_buf + t * (2ULL * kExtraCm);
#pragma unroll
    for (uint32_t pass = 0; pass < 2u; ++pass) {
      const uint32_t c0 = lane * 2u;
      const uint32_t r0 = kExtraCm * (1u + pass) + c0;  // K = block 1, V = block 2
      float a0 = 0.0f, a1 = 0.0f;
      for (uint32_t k = 0; k < kExtraCm; ++k) {
        const float mk = s_mn[wid][k];
        a0 = fmaf(mk, __bfloat162float(s_w[r0][k]), a0);
        a1 = fmaf(mk, __bfloat162float(s_w[r0 + 1u][k]), a1);
      }
      kv_dst[pass * kExtraCm + c0] = __float2bfloat16_rn(a0);
      kv_dst[pass * kExtraCm + c0 + 1u] = __float2bfloat16_rn(a1);
    }
    if (in_q) {
      bf* qg_dst = qg_buf + (static_cast<uint64_t>(s_loc) * nq + q_loc) * (2ULL * kExtraCm);
#pragma unroll
      for (uint32_t pass = 0; pass < 2u; ++pass) {
        const uint32_t c0 = lane * 2u;
        const uint32_t r0 = kExtraCm * (pass == 0u ? 0u : 3u) + c0;  // Q = block 0, G = block 3
        float a0 = 0.0f, a1 = 0.0f;
        for (uint32_t k = 0; k < kExtraCm; ++k) {
          const float mk = s_mn[wid][k];
          a0 = fmaf(mk, __bfloat162float(s_w[r0][k]), a0);
          a1 = fmaf(mk, __bfloat162float(s_w[r0 + 1u][k]), a1);
        }
        qg_dst[pass * kExtraCm + c0] = __float2bfloat16_rn(a0);
        qg_dst[pass * kExtraCm + c0 + 1u] = __float2bfloat16_rn(a1);
      }
    }
    __syncwarp();
  }
}

// Streamed Extra-MSA Row Attention kernel:
//   - 8 warps = B_s=8 extra rows sharing ONE pair_bias[4, 32, 8] SMEM tile (8x reuse!).
//   - D=8 register dot + 2-step sub-warp reduction (__shfl_xor 1, 2).
//   - ex2.approx.ftz.f32 online softmax, exact all-logically-masked 1/n_phys guard.
//   - Fused sigmoid(G + gating_b) * attn_out @ W_o + b_o + m_in -> m_out.
__global__ void __launch_bounds__(256) extra_msa_row_attn_fwd_kernel(
    const bf* m_in_strip,              // [ne, L, 64] (aliasable with m_out_strip if single q_strip)
    const bf* __restrict__ kv_buf,     // [ne, L, 128]
    const bf* __restrict__ qg_buf,     // [ne, nq, 128]
    const bf* __restrict__ pair_bias,  // [nq, L, 8]
    const float* __restrict__ g_b,     // [64] (nullable; AF2 default = 1.0f if null? use 0.0f!)
    const bf* __restrict__ w_o,        // [64, 64]
    const float* __restrict__ b_o,     // [64] (nullable)
    bf* m_out_strip,                   // [ne, L, 64]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    uint32_t q0, uint32_t nq, uint32_t e0, uint32_t ne, uint32_t L, float mask_bias) {
  __shared__ alignas(16) bf s_pb[kExtraRowCtaQ][kExtraRowCtaK][kExtraHeads];  // 2 KiB
  __shared__ bf s_wo[kExtraCm][kExtraCm];                         // 8 KiB
  __shared__ float s_bo[kExtraCm];                                // 256 B
  __shared__ float s_gb[kExtraCm];                                // 256 B
  __shared__ float s_og[kExtraRowCtaRows][kExtraCm];              // 2 KiB
  __shared__ uint32_t s_phys[64];                                 // 256 B (L <= 2048)
  __shared__ uint32_t s_live[kExtraRowCtaRows][64];               // 2 KiB
  __shared__ int s_n_phys;
  __shared__ int s_n_live[kExtraRowCtaRows];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t h = lane >> 2;        // 0..7
  const uint32_t dg = lane & 3u;       // 0..3
  const uint32_t d0 = h * kExtraDh + dg * 2u;
  const uint32_t d1 = d0 + 1u;

  const uint32_t q_blk = blockIdx.x * kExtraRowCtaQ;
  const uint32_t s_base = blockIdx.y * kExtraRowCtaRows;
  const uint32_t s_loc = s_base + wid;
  const bool active_row = (s_loc < ne);
  const uint32_t s_glob = e0 + s_loc;

  // Cooperatively cache W_o, b_o, g_b once per CTA.
  for (uint32_t idx = tid; idx < kExtraCm * kExtraCm; idx += 256u) {
    s_wo[idx / kExtraCm][idx % kExtraCm] = w_o[idx];
  }
  if (tid < kExtraCm) {
    s_bo[tid] = b_o ? b_o[tid] : 0.0f;
    s_gb[tid] = g_b ? g_b[tid] : 0.0f;
  }

  // Pack seq_mask (once by warp 0) and per-row msa_mask bitsets into SMEM.
  const uint32_t n_words = (L + 31u) >> 5;
  if (wid == 0u) {
    int np = 0;
    for (uint32_t w = lane; w < n_words; w += 32u) {
      const uint32_t k_start = w << 5;
      const uint32_t rem = (L - k_start < 32u) ? (L - k_start) : 32u;
      uint32_t pm = 0u;
      for (uint32_t b = 0; b < rem; ++b) {
        if (seq_ok(k_start + b, seq_mask)) pm |= (1u << b);
      }
      s_phys[w] = pm;
      np += __popc(pm);
    }
    np = warp_sum_i32(np);
    if (lane == 0u) s_n_phys = np;
  }
  __syncthreads();

  if (active_row) {
    int nl = 0;
    for (uint32_t w = lane; w < n_words; w += 32u) {
      const uint32_t k_start = w << 5;
      const uint32_t rem = (L - k_start < 32u) ? (L - k_start) : 32u;
      const uint32_t pm = s_phys[w];
      uint32_t lm = 0u;
      for (uint32_t b = 0; b < rem; ++b) {
        if (((pm >> b) & 1u) != 0u && msa_ok(s_glob, k_start + b, L, msa_mask)) {
          lm |= (1u << b);
        }
      }
      s_live[wid][w] = lm;
      nl += __popc(lm);
    }
    nl = warp_sum_i32(nl);
    if (lane == 0u) s_n_live[wid] = nl;
  } else if (lane == 0u) {
    s_n_live[wid] = 0;
  }
  __syncthreads();

  const int n_phys = s_n_phys;
  const int n_live = s_n_live[wid];
  const bool all_log_masked = active_row && (n_phys > 0) && (n_live == 0);

  // Load Q[B_q_cta] for this warp into registers.
  float q_reg[kExtraRowCtaQ][2];
  float o0[kExtraRowCtaQ];
  float o1[kExtraRowCtaQ];
  float m_st[kExtraRowCtaQ];
  float l_st[kExtraRowCtaQ];
#pragma unroll
  for (uint32_t qi = 0; qi < kExtraRowCtaQ; ++qi) {
    const uint32_t ql = q_blk + qi;
    if (active_row && ql < nq) {
      const uint64_t qoff = (static_cast<uint64_t>(s_loc) * nq + ql) * (2ULL * kExtraCm);
      q_reg[qi][0] = __bfloat162float(qg_buf[qoff + d0]);
      q_reg[qi][1] = __bfloat162float(qg_buf[qoff + d1]);
    } else {
      q_reg[qi][0] = 0.0f;
      q_reg[qi][1] = 0.0f;
    }
    o0[qi] = 0.0f;
    o1[qi] = 0.0f;
    m_st[qi] = -FLT_MAX;
    l_st[qi] = 0.0f;
  }

  float u0 = 0.0f, u1 = 0.0f;  // Uniform 1/n_phys accumulator for all_log_masked rows.

  // Stream across keys in tiles of kExtraRowCtaK = 32.
  for (uint32_t k0 = 0; k0 < L; k0 += kExtraRowCtaK) {
    const uint32_t nk = (L - k0 < kExtraRowCtaK) ? (L - k0) : kExtraRowCtaK;
    // Cooperatively load pair_bias[B_q_cta, 32, 8] ONCE for all 8 extra rows!
    for (uint32_t idx = tid; idx < kExtraRowCtaQ * kExtraRowCtaK; idx += 256u) {
      const uint32_t qi = idx / kExtraRowCtaK;
      const uint32_t kk = idx - qi * kExtraRowCtaK;
      const uint32_t ql = q_blk + qi;
      const uint32_t kj = k0 + kk;
      if (ql < nq && kj < L) {
        const bf* src = pair_bias + (static_cast<uint64_t>(ql) * L + kj) * kExtraHeads;
        const uint4 v = *reinterpret_cast<const uint4*>(src);
        *reinterpret_cast<uint4*>(&s_pb[qi][kk][0]) = v;
      } else {
        *reinterpret_cast<uint4*>(&s_pb[qi][kk][0]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    if (active_row && n_phys > 0) {
      const uint64_t kv_row_base = static_cast<uint64_t>(s_loc) * L;
      for (uint32_t kk = 0; kk < nk; ++kk) {
        const uint32_t kj = k0 + kk;
        const bool pk = (((s_phys[kj >> 5] >> (kj & 31u)) & 1u) != 0u);
        if (!pk) continue;
        const bool lk = (((s_live[wid][kj >> 5] >> (kj & 31u)) & 1u) != 0u);
        const uint64_t kv_off = (kv_row_base + kj) * (2ULL * kExtraCm);
        const float v0 = sanitize_f32(__bfloat162float(kv_buf[kv_off + kExtraCm + d0]), lk);
        const float v1 = sanitize_f32(__bfloat162float(kv_buf[kv_off + kExtraCm + d1]), lk);

        if (all_log_masked) {
          u0 += v0;
          u1 += v1;
          continue;
        }
        if (!lk) continue;

        const float k0_val = sanitize_f32(__bfloat162float(kv_buf[kv_off + d0]), true);
        const float k1_val = sanitize_f32(__bfloat162float(kv_buf[kv_off + d1]), true);

#pragma unroll
        for (uint32_t qi = 0; qi < kExtraRowCtaQ; ++qi) {
          if (q_blk + qi >= nq) continue;
          float dot = fmaf(q_reg[qi][0], k0_val, q_reg[qi][1] * k1_val);
          dot += __shfl_xor_sync(0xffffffffu, dot, 1);
          dot += __shfl_xor_sync(0xffffffffu, dot, 2);
          const float bias = __bfloat162float(s_pb[qi][kk][h]);
          const float score = fmaf(dot, kExtraInvSqrt8, isfinite(bias) ? bias : 0.0f);
          const float m_prev = m_st[qi];
          const float m_new = fmaxf(m_prev, score);
          const float alpha = (l_st[qi] > 0.0f) ? exp_fast_f32(m_prev - m_new) : 0.0f;
          const float p = exp_fast_f32(score - m_new);
          o0[qi] = fmaf(o0[qi], alpha, p * v0);
          o1[qi] = fmaf(o1[qi], alpha, p * v1);
          l_st[qi] = fmaf(l_st[qi], alpha, p);
          m_st[qi] = m_new;
        }
      }
    }
    __syncthreads();
  }

  (void)mask_bias;  // Masked keys strictly excluded (zero weight) when n_live > 0.
  if (!active_row) return;

  // Epilogue: finalize O_gated -> SMEM -> W_o + b_o + residual -> m_out_strip.
  const float inv_p = all_log_masked ? (1.0f / static_cast<float>(n_phys)) : 0.0f;
  const uint32_t c0 = lane * 2u;
  const uint32_t c1 = c0 + 1u;

#pragma unroll
  for (uint32_t qi = 0; qi < kExtraRowCtaQ; ++qi) {
    const uint32_t ql = q_blk + qi;
    if (ql >= nq) continue;
    const uint32_t qg_col = q0 + ql;
    const uint64_t m_off = (static_cast<uint64_t>(s_loc) * L + qg_col) * kExtraCm;
    if (n_phys == 0 || !(((s_phys[qg_col >> 5] >> (qg_col & 31u)) & 1u) != 0u)) {
      m_out_strip[m_off + c0] = __float2bfloat16_rn(0.0f);
      m_out_strip[m_off + c1] = __float2bfloat16_rn(0.0f);
      continue;
    }

    const bool q_live = (((s_live[wid][qg_col >> 5] >> (qg_col & 31u)) & 1u) != 0u);
    const float r0 = sanitize_f32(__bfloat162float(m_in_strip[m_off + c0]), q_live);
    const float r1 = sanitize_f32(__bfloat162float(m_in_strip[m_off + c1]), q_live);

    float attn0 = 0.0f, attn1 = 0.0f;
    if (all_log_masked) {
      attn0 = u0 * inv_p;
      attn1 = u1 * inv_p;
    } else if (l_st[qi] > 0.0f) {
      const float inv_l = 1.0f / l_st[qi];
      attn0 = o0[qi] * inv_l;
      attn1 = o1[qi] * inv_l;
    }

    const uint64_t g_off = (static_cast<uint64_t>(s_loc) * nq + ql) * (2ULL * kExtraCm) + kExtraCm;
    const float g0 = sanitize_f32(__bfloat162float(qg_buf[g_off + d0]), q_live) + s_gb[d0];
    const float g1 = sanitize_f32(__bfloat162float(qg_buf[g_off + d1]), q_live) + s_gb[d1];
    s_og[wid][d0] = attn0 * sigmoid_f32(g0);
    s_og[wid][d1] = attn1 * sigmoid_f32(g1);
    __syncwarp();

    float y0 = s_bo[c0];
    float y1 = s_bo[c1];
    for (uint32_t k = 0; k < kExtraCm; ++k) {
      const float ogk = s_og[wid][k];
      y0 = fmaf(ogk, __bfloat162float(s_wo[c0][k]), y0);
      y1 = fmaf(ogk, __bfloat162float(s_wo[c1][k]), y1);
    }
    __syncwarp();
    m_out_strip[m_off + c0] = __float2bfloat16_rn(r0 + round_bf16_f32(y0));
    m_out_strip[m_off + c1] = __float2bfloat16_rn(r1 + round_bf16_f32(y1));
  }
}

// ============================================================================
// 2. True O(E * L) Streamed MSAColumnGlobalAttention (C_m=64, H=8, D=8)
// ============================================================================
// One CTA owns column i EXCLUSIVELY (zero atomics, 0 B HBM scratch, alias-safe!).
//   Pass 1 (streamed over E): compute masked query mean q_mean[H, D] and counts.
//   Pass 2 (streamed over E): compute a[s,i,h] = dot(q_mean[h], k[s,i,kh]) / sqrt(8)
//                             + online FP32 softmax -> ctx[H, D].
//   Pass 3 (streamed over E): broadcast ctx * sigmoid(G[s,i] + gb) -> W_o + b_o + m_in.
__global__ void __launch_bounds__(256) extra_msa_col_global_attn_fwd_kernel(
    const bf* m_in,                    // [E, L, 64] (aliasable with m_out)
    const float* __restrict__ ln_s,    // [64]
    const float* __restrict__ ln_b,    // [64]
    const bf* __restrict__ w_q,        // [64, 64]
    const bf* __restrict__ w_k,        // [64, 64] (shared_kv=0) or [8, 64] (shared_kv=1)
    const bf* __restrict__ w_v,        // [64, 64] (shared_kv=0) or [8, 64] (shared_kv=1)
    const bf* __restrict__ w_g,        // [64, 64]
    const float* __restrict__ g_b,     // [64] (nullable)
    const bf* __restrict__ w_o,        // [64, 64]
    const float* __restrict__ b_o,     // [64] (nullable)
    bf* m_out,                         // [E, L, 64]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    uint32_t E, uint32_t L, uint8_t shared_kv,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    float eps_norm, float eps_q, float mask_bias) {
  __shared__ bf s_w0[kExtraCm][kExtraCm];  // 8 KiB (reused: W_q -> W_k -> W_g)
  __shared__ bf s_w1[kExtraCm][kExtraCm];  // 8 KiB (reused: W_v -> W_o)
  __shared__ float s_ln_s[kExtraCm];
  __shared__ float s_ln_b[kExtraCm];
  __shared__ float s_gb[kExtraCm];
  __shared__ float s_bo[kExtraCm];
  __shared__ float s_warp_buf[8][kExtraCm];  // 2 KiB per-warp scratch & reductions
  __shared__ float s_m_part[8][kExtraHeads];
  __shared__ float s_l_part[8][kExtraHeads];
  __shared__ float s_ctx_part[8][kExtraCm];
  __shared__ float s_qmean[kExtraCm];
  __shared__ float s_ctx[kExtraCm];
  __shared__ float s_cnt_part[8];
  __shared__ float s_q_cnt;

  const uint32_t i = blockIdx.x;
  if (i >= L) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t c0 = lane * 2u;
  const uint32_t c1 = c0 + 1u;

  if (!seq_ok(i, seq_mask)) {
    for (uint32_t s = wid; s < E; s += 8u) {
      const uint64_t off = (static_cast<uint64_t>(s) * L + i) * kExtraCm;
      m_out[off + c0] = __float2bfloat16_rn(0.0f);
      m_out[off + c1] = __float2bfloat16_rn(0.0f);
    }
    return;
  }

  if (tid < kExtraCm) {
    s_ln_s[tid] = (has_scale && ln_s) ? ln_s[tid] : 1.0f;
    s_ln_b[tid] = (has_offset && ln_b) ? ln_b[tid] : 0.0f;
    s_gb[tid] = g_b ? g_b[tid] : 0.0f;
    s_bo[tid] = b_o ? b_o[tid] : 0.0f;
  }

  // ---- Pass 1: masked mean of normalized input m_norm -> q_mean = (m_avg @ W_q^T) / sqrt(8) ----
  // By linearity of W_q, averaging LN(m) across masked rows first is exact and E-times cheaper!
  float x_sum0 = 0.0f, x_sum1 = 0.0f;
  float cnt_loc = 0.0f;
  for (uint32_t s = wid; s < E; s += 8u) {
    if (!msa_ok(s, i, L, msa_mask)) continue;
    const uint64_t off = (static_cast<uint64_t>(s) * L + i) * kExtraCm;
    float v0 = __bfloat162float(m_in[off + c0]);
    float v1 = __bfloat162float(m_in[off + c1]);
    if (!isfinite(v0)) v0 = 0.0f;
    if (!isfinite(v1)) v1 = 0.0f;
    warp_norm64(v0, v1, norm_kind, has_scale, has_offset, s_ln_s, s_ln_b, eps_norm, lane);
    x_sum0 += v0;
    x_sum1 += v1;
    cnt_loc += 1.0f;
  }
  s_warp_buf[wid][c0] = x_sum0;
  s_warp_buf[wid][c1] = x_sum1;
  if (lane == 0u) s_cnt_part[wid] = cnt_loc;

  // Load W_q while waiting for Pass 1 reduction.
  for (uint32_t idx = tid; idx < kExtraCm * kExtraCm; idx += 256u) {
    s_w0[idx / kExtraCm][idx % kExtraCm] = w_q[idx];
  }
  __syncthreads();

  if (wid == 0u) {
    float tot_cnt = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) tot_cnt += s_cnt_part[w];
    if (lane == 0u) s_q_cnt = tot_cnt;
    const float inv_q = (tot_cnt > 0.0f) ? (1.0f / (tot_cnt + eps_q)) : 0.0f;
    float avg0 = 0.0f, avg1 = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) {
      avg0 += s_warp_buf[w][c0];
      avg1 += s_warp_buf[w][c1];
    }
    s_ctx_part[0][c0] = avg0 * inv_q;
    s_ctx_part[0][c1] = avg1 * inv_q;
    __syncwarp();
    float q0 = 0.0f, q1 = 0.0f;
    if (tot_cnt > 0.0f) {
      for (uint32_t k = 0; k < kExtraCm; ++k) {
        const float mk = s_ctx_part[0][k];
        q0 = fmaf(mk, __bfloat162float(s_w0[c0][k]), q0);
        q1 = fmaf(mk, __bfloat162float(s_w0[c1][k]), q1);
      }
    }
    s_qmean[c0] = q0 * kExtraInvSqrt8;
    s_qmean[c1] = q1 * kExtraInvSqrt8;
  }
  __syncthreads();

  const bool all_log_masked = (s_q_cnt <= 0.0f);
  const uint32_t kv_rows = shared_kv ? kExtraDh : kExtraCm;
  for (uint32_t idx = tid; idx < kv_rows * kExtraCm; idx += 256u) {
    s_w0[idx / kExtraCm][idx % kExtraCm] = w_k[idx];
    s_w1[idx / kExtraCm][idx % kExtraCm] = w_v[idx];
  }
  __syncthreads();

  // ---- Pass 2: online FP32 softmax across s in [0..E) per warp, then exact warp merge ----
  const uint32_t h = lane >> 2;
  const uint32_t dg = lane & 3u;
  const uint32_t hd0 = h * kExtraDh + dg * 2u;
  const uint32_t hd1 = hd0 + 1u;
  const uint32_t kv_d0 = shared_kv ? (dg * 2u) : hd0;
  const uint32_t kv_d1 = kv_d0 + 1u;

  float m_loc = -FLT_MAX;
  float l_loc = 0.0f;
  float ctx0 = 0.0f, ctx1 = 0.0f;
  const float qm0 = s_qmean[hd0];
  const float qm1 = s_qmean[hd1];

  for (uint32_t s = wid; s < E; s += 8u) {
    const bool lk = msa_ok(s, i, L, msa_mask);
    if (!all_log_masked && !lk) continue;
    const uint64_t off = (static_cast<uint64_t>(s) * L + i) * kExtraCm;
    float v0 = sanitize_f32(__bfloat162float(m_in[off + c0]), lk);
    float v1 = sanitize_f32(__bfloat162float(m_in[off + c1]), lk);
    warp_norm64(v0, v1, norm_kind, has_scale, has_offset, s_ln_s, s_ln_b, eps_norm, lane);
    s_warp_buf[wid][c0] = v0;
    s_warp_buf[wid][c1] = v1;
    __syncwarp();

    // Compute V[s, i, kv_d0..kv_d1] (and K when !all_log_masked).
    float vv0 = 0.0f, vv1 = 0.0f;
    float kk0 = 0.0f, kk1 = 0.0f;
    for (uint32_t k = 0; k < kExtraCm; ++k) {
      const float mk = s_warp_buf[wid][k];
      vv0 = fmaf(mk, __bfloat162float(s_w1[kv_d0][k]), vv0);
      vv1 = fmaf(mk, __bfloat162float(s_w1[kv_d1][k]), vv1);
      if (!all_log_masked) {
        kk0 = fmaf(mk, __bfloat162float(s_w0[kv_d0][k]), kk0);
        kk1 = fmaf(mk, __bfloat162float(s_w0[kv_d1][k]), kk1);
      }
    }
    __syncwarp();

    if (all_log_masked) {
      ctx0 += vv0;
      ctx1 += vv1;
      l_loc += 1.0f;
    } else {
      float score = fmaf(qm0, kk0, qm1 * kk1);
      score += __shfl_xor_sync(0xffffffffu, score, 1);
      score += __shfl_xor_sync(0xffffffffu, score, 2);
      const float m_new = fmaxf(m_loc, score);
      const float alpha = (l_loc > 0.0f) ? expf(m_loc - m_new) : 0.0f;
      const float p = expf(score - m_new);
      ctx0 = fmaf(ctx0, alpha, p * vv0);
      ctx1 = fmaf(ctx1, alpha, p * vv1);
      l_loc = fmaf(l_loc, alpha, p);
      m_loc = m_new;
    }
  }

  s_ctx_part[wid][hd0] = ctx0;
  s_ctx_part[wid][hd1] = ctx1;
  if (dg == 0u) {
    s_m_part[wid][h] = m_loc;
    s_l_part[wid][h] = l_loc;
  }
  __syncthreads();

  if (wid == 0u) {
    if (all_log_masked) {
      float sum_c0 = 0.0f, sum_c1 = 0.0f;
      float tot_l = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < 8u; ++w) {
        sum_c0 += s_ctx_part[w][hd0];
        sum_c1 += s_ctx_part[w][hd1];
        tot_l += s_l_part[w][h];
      }
      const float inv_e = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
      s_ctx[hd0] = sum_c0 * inv_e;
      s_ctx[hd1] = sum_c1 * inv_e;
    } else {
      float mg = -FLT_MAX;
#pragma unroll
      for (uint32_t w = 0; w < 8u; ++w) {
        if (s_l_part[w][h] > 0.0f) mg = fmaxf(mg, s_m_part[w][h]);
      }
      float lg = 0.0f;
      float cg0 = 0.0f, cg1 = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < 8u; ++w) {
        if (s_l_part[w][h] > 0.0f) {
          const float scale = expf(s_m_part[w][h] - mg);
          lg = fmaf(s_l_part[w][h], scale, lg);
          cg0 = fmaf(s_ctx_part[w][hd0], scale, cg0);
          cg1 = fmaf(s_ctx_part[w][hd1], scale, cg1);
        }
      }
      const float inv_lg = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
      s_ctx[hd0] = cg0 * inv_lg;
      s_ctx[hd1] = cg1 * inv_lg;
    }
  }
  (void)mask_bias;

  // Load W_g and W_o for Pass 3.
  for (uint32_t idx = tid; idx < kExtraCm * kExtraCm; idx += 256u) {
    s_w0[idx / kExtraCm][idx % kExtraCm] = w_g[idx];
    s_w1[idx / kExtraCm][idx % kExtraCm] = w_o[idx];
  }
  __syncthreads();

  // ---- Pass 3: broadcast ctx[i] * sigmoid(g[s, i] + gb) -> W_o + b_o + m_in ----
  const float ct0 = s_ctx[c0];
  const float ct1 = s_ctx[c1];
  for (uint32_t s = wid; s < E; s += 8u) {
    const bool lk = msa_ok(s, i, L, msa_mask);
    const uint64_t off = (static_cast<uint64_t>(s) * L + i) * kExtraCm;
    const float r0 = sanitize_f32(__bfloat162float(m_in[off + c0]), lk);
    const float r1 = sanitize_f32(__bfloat162float(m_in[off + c1]), lk);
    float n0 = r0, n1 = r1;
    warp_norm64(n0, n1, norm_kind, has_scale, has_offset, s_ln_s, s_ln_b, eps_norm, lane);
    s_warp_buf[wid][c0] = n0;
    s_warp_buf[wid][c1] = n1;
    __syncwarp();

    float g0 = s_gb[c0];
    float g1 = s_gb[c1];
    for (uint32_t k = 0; k < kExtraCm; ++k) {
      const float mk = s_warp_buf[wid][k];
      g0 = fmaf(mk, __bfloat162float(s_w0[c0][k]), g0);
      g1 = fmaf(mk, __bfloat162float(s_w0[c1][k]), g1);
    }
    __syncwarp();
    s_warp_buf[wid][c0] = ct0 * sigmoid_f32(g0);
    s_warp_buf[wid][c1] = ct1 * sigmoid_f32(g1);
    __syncwarp();

    float y0 = s_bo[c0];
    float y1 = s_bo[c1];
    for (uint32_t k = 0; k < kExtraCm; ++k) {
      const float ogk = s_warp_buf[wid][k];
      y0 = fmaf(ogk, __bfloat162float(s_w1[c0][k]), y0);
      y1 = fmaf(ogk, __bfloat162float(s_w1[c1][k]), y1);
    }
    __syncwarp();
    m_out[off + c0] = __float2bfloat16_rn(r0 + round_bf16_f32(y0));
    m_out[off + c1] = __float2bfloat16_rn(r1 + round_bf16_f32(y1));
  }
}

// ============================================================================
// 3. Fused SMEM-Resident MSATransition (C_m=64, H=256, 0 B HBM Scratch, 1 Launch)
// ============================================================================
// W1[256, 64] (32 KiB) + b1[256] (1 KiB) + s_h[8][256] (4 KiB) + s_mn[8][64] (1 KiB)
// + norms/b2 (768 B) = 38.75 KiB static SMEM (< 48 KiB default, zero opt-in needed!).
// W2[64, 256] (32 KiB) stays L1-resident via __ldg across the persistent token loop.
__global__ void __launch_bounds__(256) extra_msa_trans_fwd_kernel(
    const bf* m_in,                    // [E, L, 64] (aliasable with m_out)
    const float* __restrict__ ln_s,    // [64]
    const float* __restrict__ ln_b,    // [64]
    const bf* __restrict__ w_1,        // [256, 64]
    const float* __restrict__ b_1,     // [256] (nullable)
    const bf* __restrict__ w_2,        // [64, 256]
    const float* __restrict__ b_2,     // [64] (nullable)
    bf* m_out,                         // [E, L, 64]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    uint32_t E, uint32_t L,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset, float eps_norm) {
  __shared__ bf s_w1[kExtraHidden][kExtraCm];  // 32 KiB
  __shared__ float s_b1[kExtraHidden];         // 1 KiB
  __shared__ float s_b2[kExtraCm];             // 256 B
  __shared__ float s_ln_s[kExtraCm];           // 256 B
  __shared__ float s_ln_b[kExtraCm];           // 256 B
  __shared__ bf s_h[8][kExtraHidden];          // 4 KiB
  __shared__ bf s_mn[8][kExtraCm];             // 1 KiB

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t c0 = lane * 2u;
  const uint32_t c1 = c0 + 1u;

  for (uint32_t idx = tid; idx < kExtraHidden * kExtraCm; idx += 256u) {
    s_w1[idx / kExtraCm][idx % kExtraCm] = w_1[idx];
  }
  s_b1[tid] = b_1 ? b_1[tid] : 0.0f;
  if (tid < kExtraCm) {
    s_b2[tid] = b_2 ? b_2[tid] : 0.0f;
    s_ln_s[tid] = (has_scale && ln_s) ? ln_s[tid] : 1.0f;
    s_ln_b[tid] = (has_offset && ln_b) ? ln_b[tid] : 0.0f;
  }
  __syncthreads();

  const uint64_t total = static_cast<uint64_t>(E) * L;
  for (uint64_t t = static_cast<uint64_t>(blockIdx.x) * 8ULL + wid;
       t < total; t += static_cast<uint64_t>(gridDim.x) * 8ULL) {
    const uint32_t s = static_cast<uint32_t>(t / L);
    const uint32_t i = static_cast<uint32_t>(t - static_cast<uint64_t>(s) * L);
    const uint64_t off = t * kExtraCm;
    if (!seq_ok(i, seq_mask)) {
      m_out[off + c0] = __float2bfloat16_rn(0.0f);
      m_out[off + c1] = __float2bfloat16_rn(0.0f);
      continue;
    }

    const bool lk = msa_ok(s, i, L, msa_mask);
    const float r0 = sanitize_f32(__bfloat162float(m_in[off + c0]), lk);
    const float r1 = sanitize_f32(__bfloat162float(m_in[off + c1]), lk);
    float n0 = r0, n1 = r1;
    warp_norm64(n0, n1, norm_kind, has_scale, has_offset, s_ln_s, s_ln_b, eps_norm, lane);
    s_mn[wid][c0] = __float2bfloat16_rn(n0);
    s_mn[wid][c1] = __float2bfloat16_rn(n1);
    __syncwarp();

    for (uint32_t h = lane; h < kExtraHidden; h += 32u) {
      float acc = s_b1[h];
      for (uint32_t k = 0; k < kExtraCm; ++k) {
        acc = fmaf(__bfloat162float(s_mn[wid][k]), __bfloat162float(s_w1[h][k]), acc);
      }
      s_h[wid][h] = __float2bfloat16_rn(acc > 0.0f ? acc : 0.0f);
    }
    __syncwarp();

    float y0 = s_b2[c0];
    float y1 = s_b2[c1];
    const bf* w2_r0 = w_2 + static_cast<uint64_t>(c0) * kExtraHidden;
    const bf* w2_r1 = w_2 + static_cast<uint64_t>(c1) * kExtraHidden;
    for (uint32_t h = 0; h < kExtraHidden; ++h) {
      const float hv = __bfloat162float(s_h[wid][h]);
      y0 = fmaf(hv, __bfloat162float(__ldg(&w2_r0[h])), y0);
      y1 = fmaf(hv, __bfloat162float(__ldg(&w2_r1[h])), y1);
    }
    m_out[off + c0] = __float2bfloat16_rn(r0 + round_bf16_f32(y0));
    m_out[off + c1] = __float2bfloat16_rn(r1 + round_bf16_f32(y1));
  }
}

// ============================================================================
// 4. Chunked-over-E Dual-Contraction OuterProductMean (C_m=64, C_opm=32, C_z=128)
// ============================================================================
// Pair-tile outer loop (32x32), E-chunk inner loop (B_e <= 512) -> <= 6.01 MiB scratch!
// Zero O_raw / O_flat HBM explosion even at E = 5120, L = 2048.

__global__ void __launch_bounds__(256) extra_msa_opm_project_tile_kernel(
    const bf* __restrict__ m_in,       // [E, L, 64]
    const float* __restrict__ ln_s,    // [64]
    const float* __restrict__ ln_b,    // [64]
    const bf* __restrict__ w_lr,       // [64, 64] (left [32, 64], right [32, 64])
    const float* __restrict__ b_l,     // [32] (nullable)
    const float* __restrict__ b_r,     // [32] (nullable)
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    const float* __restrict__ seq_weights,
    bf* __restrict__ out_sub,          // [nt, 32, ns]
    uint32_t t0, uint32_t nt, uint32_t e0, uint32_t ns, uint32_t L,
    uint8_t is_right, uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset, float eps_norm) {
  __shared__ bf s_w[kExtraCo][kExtraCm];  // 4 KiB
  __shared__ float s_b[kExtraCo];         // 128 B
  __shared__ float s_ln_s[kExtraCm];
  __shared__ float s_ln_b[kExtraCm];
  __shared__ float s_mn[8][kExtraCm];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t w_row_base = is_right ? kExtraCo : 0u;
  const float* bias_ptr = is_right ? b_r : b_l;

  for (uint32_t idx = tid; idx < kExtraCo * kExtraCm; idx += 256u) {
    s_w[idx / kExtraCm][idx % kExtraCm] = w_lr[(w_row_base + idx / kExtraCm) * kExtraCm + (idx % kExtraCm)];
  }
  if (tid < kExtraCo) s_b[tid] = bias_ptr ? bias_ptr[tid] : 0.0f;
  if (tid < kExtraCm) {
    s_ln_s[tid] = (has_scale && ln_s) ? ln_s[tid] : 1.0f;
    s_ln_b[tid] = (has_offset && ln_b) ? ln_b[tid] : 0.0f;
  }
  __syncthreads();

  const uint64_t total = static_cast<uint64_t>(ns) * nt;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 8ULL + wid;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 8ULL) {
    const uint32_t e_loc = static_cast<uint32_t>(idx / nt);
    const uint32_t p_loc = static_cast<uint32_t>(idx - static_cast<uint64_t>(e_loc) * nt);
    const uint32_t s_glob = e0 + e_loc;
    const uint32_t pos = t0 + p_loc;

    if (!seq_ok(pos, seq_mask) || !msa_ok(s_glob, pos, L, msa_mask)) {
      out_sub[(static_cast<uint64_t>(p_loc) * kExtraCo + lane) * ns + e_loc] =
          __float2bfloat16_rn(0.0f);
      continue;
    }

    const uint64_t m_off = (static_cast<uint64_t>(s_glob) * L + pos) * kExtraCm;
    float x0 = sanitize_f32(__bfloat162float(m_in[m_off + lane * 2u]), true);
    float x1 = sanitize_f32(__bfloat162float(m_in[m_off + lane * 2u + 1u]), true);
    warp_norm64(x0, x1, norm_kind, has_scale, has_offset, s_ln_s, s_ln_b, eps_norm, lane);
    s_mn[wid][lane * 2u] = x0;
    s_mn[wid][lane * 2u + 1u] = x1;
    __syncwarp();

    float acc = s_b[lane];
    for (uint32_t k = 0; k < kExtraCm; ++k) {
      acc = fmaf(s_mn[wid][k], __bfloat162float(s_w[lane][k]), acc);
    }
    const float ws = seq_weights ? sqrtf(fmaxf(seq_weights[s_glob], 0.0f)) : 1.0f;
    out_sub[(static_cast<uint64_t>(p_loc) * kExtraCo + lane) * ns + e_loc] =
        __float2bfloat16_rn(acc * ws);
    __syncwarp();
  }
}

__global__ void __launch_bounds__(256) extra_msa_opm_denom_accum_kernel(
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    const float* __restrict__ seq_weights,
    float* __restrict__ n_tile,
    uint32_t i0, uint32_t j0, uint32_t ni, uint32_t nj,
    uint32_t e0, uint32_t ns, uint32_t L, uint8_t overwrite) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= ni * nj) return;
  const uint32_t ii = idx / nj;
  const uint32_t jj = idx - ii * nj;
  const uint32_t ig = i0 + ii;
  const uint32_t jg = j0 + jj;
  if (!seq_ok(ig, seq_mask) || !seq_ok(jg, seq_mask)) {
    n_tile[idx] = 0.0f;
    return;
  }
  float acc = overwrite ? 0.0f : n_tile[idx];
  for (uint32_t el = 0; el < ns; ++el) {
    const uint32_t sg = e0 + el;
    const float mi = msa_ok(sg, ig, L, msa_mask) ? 1.0f : 0.0f;
    const float mj = msa_ok(sg, jg, L, msa_mask) ? 1.0f : 0.0f;
    const float ws = seq_weights ? fmaxf(seq_weights[sg], 0.0f) : 1.0f;
    acc = fmaf(ws, mi * mj, acc);
  }
  n_tile[idx] = acc;
}

// Accumulate exact FP32 outer product for chunk [e0, e0+ns) into P_acc[ni*nj, 1024].
// 1 CTA per (ii, jj) pair; 16x16 threads computing 2x2 tiles of (a, b) in [0..32).
__global__ void __launch_bounds__(256) extra_msa_opm_accum_kernel(
    const bf* __restrict__ l_sub,  // [ni, 32, ns]
    const bf* __restrict__ r_sub,  // [nj, 32, ns]
    float* __restrict__ p_acc,     // [ni*nj, 1024]
    uint32_t ni, uint32_t nj, uint32_t ns, uint8_t overwrite) {
  __shared__ float sL[kExtraCo][33];  // 4.125 KiB (padded stride -> bank-conflict-free)
  __shared__ float sR[kExtraCo][33];  // 4.125 KiB

  const uint32_t pair_idx = blockIdx.x;
  if (pair_idx >= ni * nj) return;
  const uint32_t ii = pair_idx / nj;
  const uint32_t jj = pair_idx - ii * nj;
  const uint32_t tid = threadIdx.x;
  const uint32_t tx = tid & 15u;
  const uint32_t ty = tid >> 4;
  const uint32_t a0 = ty * 2u;
  const uint32_t b0 = tx * 2u;

  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  const bf* l_base = l_sub + static_cast<uint64_t>(ii) * kExtraCo * ns;
  const bf* r_base = r_sub + static_cast<uint64_t>(jj) * kExtraCo * ns;

  for (uint32_t k0 = 0; k0 < ns; k0 += 32u) {
    const uint32_t nk = (ns - k0 < 32u) ? (ns - k0) : 32u;
    for (uint32_t idx = tid; idx < kExtraCo * 32u; idx += 256u) {
      const uint32_t c = idx >> 5;
      const uint32_t k = idx & 31u;
      sL[c][k] = (k < nk) ? __bfloat162float(l_base[static_cast<uint64_t>(c) * ns + k0 + k]) : 0.0f;
      sR[c][k] = (k < nk) ? __bfloat162float(r_base[static_cast<uint64_t>(c) * ns + k0 + k]) : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t k = 0; k < 32u; ++k) {
      const float la0 = sL[a0][k];
      const float la1 = sL[a0 + 1u][k];
      const float rb0 = sR[b0][k];
      const float rb1 = sR[b0 + 1u][k];
      acc00 = fmaf(la0, rb0, acc00);
      acc01 = fmaf(la0, rb1, acc01);
      acc10 = fmaf(la1, rb0, acc10);
      acc11 = fmaf(la1, rb1, acc11);
    }
    __syncthreads();
  }

  float* dst = p_acc + static_cast<uint64_t>(pair_idx) * (kExtraCo * kExtraCo);
  const uint32_t o00 = a0 * kExtraCo + b0;
  const uint32_t o01 = o00 + 1u;
  const uint32_t o10 = (a0 + 1u) * kExtraCo + b0;
  const uint32_t o11 = o10 + 1u;
  if (overwrite) {
    dst[o00] = acc00;
    dst[o01] = acc01;
    dst[o10] = acc10;
    dst[o11] = acc11;
  } else {
    dst[o00] += acc00;
    dst[o01] += acc01;
    dst[o10] += acc10;
    dst[o11] += acc11;
  }
}

// Project accumulated FP32 outer product tile [ni*nj, 1024] -> W_out[128, 1024] + b_out + z_in.
// Exact bias_after_mean vs (WP + b)/n semantics and NaN/zero-denom guards.
__global__ void __launch_bounds__(256) extra_msa_opm_proj_epilogue_kernel(
    const float* __restrict__ p_acc,   // [ni*nj, 1024]
    const float* __restrict__ n_tile,  // [ni*nj]
    const bf* __restrict__ w_out,      // [128, 1024]
    const float* __restrict__ b_out,   // [128] (nullable)
    const bf* z_in,                    // [L, L, 128] (aliasable with z_out)
    bf* z_out,                         // [L, L, 128]
    const uint8_t* __restrict__ seq_mask,
    uint32_t i0, uint32_t j0, uint32_t ni, uint32_t nj, uint32_t L,
    float eps_denom_eff, uint8_t bias_after_mean) {
  __shared__ float s_p[kExtraCo * kExtraCo];  // 4 KiB

  const uint32_t pair_idx = blockIdx.x;
  if (pair_idx >= ni * nj) return;
  const uint32_t ii = pair_idx / nj;
  const uint32_t jj = pair_idx - ii * nj;
  const uint32_t ig = i0 + ii;
  const uint32_t jg = j0 + jj;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint64_t z_row = (static_cast<uint64_t>(ig) * L + jg) * kExtraCz;

  if (!seq_ok(ig, seq_mask) || !seq_ok(jg, seq_mask)) {
    if (tid < kExtraCz) z_out[z_row + tid] = __float2bfloat16_rn(0.0f);
    return;
  }

  const float denom = n_tile[pair_idx] + eps_denom_eff;
  const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  const float p_scale = bias_after_mean ? inv_d : 1.0f;
  const float* src = p_acc + static_cast<uint64_t>(pair_idx) * (kExtraCo * kExtraCo);
  for (uint32_t k = tid; k < kExtraCo * kExtraCo; k += 256u) {
    s_p[k] = src[k] * p_scale;
  }
  __syncthreads();

  for (uint32_t c = wid; c < kExtraCz; c += 8u) {
    const bf* wc = w_out + static_cast<uint64_t>(c) * (kExtraCo * kExtraCo);
    float acc = 0.0f;
    for (uint32_t k = lane; k < kExtraCo * kExtraCo; k += 32u) {
      acc = fmaf(s_p[k], __bfloat162float(wc[k]), acc);
    }
    acc = warp_sum_f32(acc);
    if (lane == 0u) {
      float d = acc + (b_out ? b_out[c] : 0.0f);
      if (!bias_after_mean) d *= inv_d;
      const float zr = __bfloat162float(z_in[z_row + c]);
      z_out[z_row + c] = __float2bfloat16_rn((isfinite(zr) ? zr : 0.0f) + d);
    }
  }
}

// ============================================================================
// 5. Zero-Transpose Fused AF3 / Boltz-2 / Protenix MSAPairWeightedAveraging v2
// ============================================================================

__device__ __forceinline__ uint32_t pwa_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ float pwa_bf16_lo(uint32_t v) {
  return __uint_as_float(v << 16);
}

__device__ __forceinline__ float pwa_bf16_hi(uint32_t v) {
  return __uint_as_float(v & 0xffff0000u);
}

__device__ __forceinline__ uint32_t pwa_pack_bf16x2(float lo, float hi) {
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

__device__ __forceinline__ uint32_t pwa_sanitize_bf16x2(uint32_t v) {
  const float lo = pwa_bf16_lo(v);
  const float hi = pwa_bf16_hi(v);
  return pwa_pack_bf16x2(isfinite(lo) ? lo : 0.0f, isfinite(hi) ? hi : 0.0f);
}

__device__ __forceinline__ uint4 pwa_sanitize_u4_bf16(uint4 v) {
  return make_uint4(
      pwa_sanitize_bf16x2(v.x), pwa_sanitize_bf16x2(v.y),
      pwa_sanitize_bf16x2(v.z), pwa_sanitize_bf16x2(v.w));
}

// Bank-conflict-free swizzle for 4-uint4 (32 BF16 = 64B) rows across 8-row ldmatrix groups.
__device__ __forceinline__ uint32_t pwa_swz4_bc(uint32_t row, uint32_t c8) {
  return (row << 2) + (c8 ^ ((row >> 1) & 3u));
}

// Bank-conflict-free swizzle for 16-uint4 (128 BF16 = 256B) rows across 8-row ldmatrix groups.
__device__ __forceinline__ uint32_t pwa_swz16_bc(uint32_t row, uint32_t c8) {
  return (row << 4) + (c8 ^ (row & 7u));
}

__device__ __forceinline__ void pwa_cp_async_16b_z(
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

__device__ __forceinline__ void pwa_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pwa_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pwa_ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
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

__device__ __forceinline__ void pwa_ldmatrix_x2_trans(uint32_t (&r)[2], uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
      : "=r"(r[0]), "=r"(r[1])
      : "r"(addr));
#else
  r[0] = r[1] = 0u;
  (void)addr;
#endif
}

__device__ __forceinline__ void pwa_mma_m16n8k16_bf16(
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

__host__ __device__ __forceinline__ bool pwa_ptr_aligned16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

__device__ __forceinline__ float pwa_subwarp_sum_f32(float v, unsigned mask, int start_off) {
#pragma unroll
  for (int o = start_off; o > 0; o >>= 1) {
    v += __shfl_xor_sync(mask, v, o);
  }
  return v;
}

// Lane-major shared-memory layout for C_z in (256, 512] PWA softmax kernels:
//   H_m <= 8:  8192 + 1024 + 2048 + 2048 + 32 + 32 = 13,376 B (13.0625 KiB).
//   H_m <= 16: 16384 + 2048 + 2048 + 2048 + 64 + 64 = 22,656 B (22.125 KiB).
template <uint32_t MaxHm>
struct alignas(16) Pwa512Smem {
  bf w[MaxHm][512];
  bf logits[MaxHm][64];
  float gamma[16][32];
  float beta[16][32];
  float m[MaxHm];
  float l[MaxHm];
};
static_assert(sizeof(Pwa512Smem<8u>) == 13376u, "Pwa512Smem<8> size mismatch");
static_assert(sizeof(Pwa512Smem<16u>) == 22656u, "Pwa512Smem<16> size mismatch");

// Single fused kernel: LN_z(z[i, j, :]) -> W_z -> online softmax_j -> w_hll[H_m, L, w_stride].
// Eliminates BOTH z_n[L, L, C_z] and b_llh[L, L, H_m]!
// Specializations:
//   - <16, 256, false>: preserves existing C_z <= 256 fast path untouched (12.1 KiB SMEM).
//   - <8,  512, true>:  OpenDDE-v2 vectorized 2x uint4 C_z == 512, H_m <= 8 (13,376 B SMEM).
//   - <16, 512, true>:  vectorized 2x uint4 C_z == 512, H_m <= 16 (22,656 B SMEM).
//   - <8,  512, false>: bounded 16-elem/lane scalar C_z in (256, 512], H_m <= 8.
//   - <16, 512, false>: bounded 16-elem/lane scalar C_z in (256, 512], H_m <= 16.
// Columns [L, w_stride) are zero-filled when w_stride > L (align-8 TC W @ V padding).
template <uint32_t MaxHm, uint32_t MaxCz, bool Vec512 = false>
__global__ void __launch_bounds__(256) pwa_fused_ln_bias_softmax_kernel(
    const bf* __restrict__ z_in,       // [L, L, C_z]
    const float* __restrict__ ln_z_s,  // [C_z]
    const float* __restrict__ ln_z_b,  // [C_z]
    const bf* __restrict__ z_proj_w,   // [H_m, C_z]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ w_hll,            // [H_m, L, w_stride]
    uint32_t L, uint32_t C_z, uint32_t H_m,
    uint8_t norm_z_kind, uint8_t norm_z_scale, uint8_t norm_z_offset,
    float eps_z, float mask_bias, uint32_t w_stride) {
  static_assert(
      (MaxCz == kPwaV2LegacyMaxCz && MaxHm == kPwaV2MaxHm && !Vec512) ||
          (MaxCz == kPwaV2MaxCz && (MaxHm == 8u || MaxHm == kPwaV2MaxHm)),
      "Unsupported pwa_fused_ln_bias_softmax_kernel specialization");
  const uint32_t i = blockIdx.x;
  if (i >= L) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t eff_ws = (w_stride >= L) ? w_stride : L;
  const uint64_t L2 = static_cast<uint64_t>(L) * eff_ws;

  const bool qi_valid = seq_ok(i, seq_mask);
  if (!qi_valid) {
    for (uint32_t h = wid; h < H_m; h += 8u) {
      bf* dst = w_hll + static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * eff_ws;
      for (uint32_t j = lane; j < eff_ws; j += 32u) dst[j] = __float2bfloat16_rn(0.0f);
    }
    return;
  }

  const bool w_vec_ok =
      ((eff_ws & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(w_hll) & 15ULL) == 0ULL);
  const float inv_cz = 1.0f / static_cast<float>(C_z);
  const float mb_bf16 = round_bf16_f32(mask_bias);

  if constexpr (MaxCz == kPwaV2LegacyMaxCz) {
    __shared__ alignas(16) bf s_wz[MaxHm][MaxCz];        // 8 KiB
    __shared__ alignas(16) bf s_logits[MaxHm][64];       // 2 KiB
    __shared__ float s_ln_s[MaxCz];                      // 1 KiB
    __shared__ float s_ln_b[MaxCz];                      // 1 KiB
    __shared__ float s_m[MaxHm];                         // 64 B
    __shared__ float s_l[MaxHm];                         // 64 B

    for (uint32_t idx = tid; idx < H_m * C_z; idx += 256u) {
      s_wz[idx / C_z][idx % C_z] = z_proj_w[idx];
    }
    for (uint32_t c = tid; c < C_z; c += 256u) {
      s_ln_s[c] = (norm_z_scale && ln_z_s) ? ln_z_s[c] : 1.0f;
      s_ln_b[c] = (norm_z_offset && ln_z_b) ? ln_z_b[c] : 0.0f;
    }
    if (tid < H_m) {
      s_m[tid] = -FLT_MAX;
      s_l[tid] = 0.0f;
    }
    __syncthreads();

    const bool z_aligned16 = ((reinterpret_cast<uintptr_t>(z_in) & 15ULL) == 0ULL);
    const bool vec_cz = z_aligned16 && (C_z == 64u || C_z == 128u || C_z == 256u);

    // Phase 1: tile j in chunks of 64, compute LN_z + W_z into s_logits, update online (m, l),
    //          and emit coalesced writes to w_hll[h, i, j0:j0+nj].
    for (uint32_t j0 = 0u; j0 < L; j0 += 64u) {
      const uint32_t nj = (L - j0 < 64u) ? (L - j0) : 64u;
      if (vec_cz) {
        const uint32_t n_vec = C_z >> 3;          // 8, 16, or 32 lanes per pair
        const uint32_t grp_shift = (C_z == 64u) ? 3u : ((C_z == 128u) ? 4u : 5u);
        const uint32_t sub = lane & (n_vec - 1u);
        const uint32_t grp = lane >> grp_shift;   // 0..3 (64), 0..1 (128), 0 (256)
        const uint32_t pairs_per_warp = 32u >> grp_shift;
        const uint32_t pairs_per_cta = pairs_per_warp << 3;
        const uint32_t c_base = sub << 3;
        const int red_start = static_cast<int>(n_vec >> 1);
        const unsigned sub_mask = (n_vec == 32u)
                                      ? 0xffffffffu
                                      : (((1u << n_vec) - 1u) << (grp * n_vec));

        for (uint32_t jj_base = 0u; jj_base < nj; jj_base += pairs_per_cta) {
          const uint32_t jj = jj_base + wid * pairs_per_warp + grp;
          if (jj < nj) {
            const uint32_t j = j0 + jj;
            const uint64_t p = static_cast<uint64_t>(i) * L + j;
            const bool ok = seq_ok(j, seq_mask) && (!pair_mask_2d || pair_mask_2d[p] != 0u);
            if (!ok) {
              for (uint32_t h = sub; h < H_m; h += n_vec) {
                s_logits[h][jj] = __float2bfloat16_rn(mb_bf16);
              }
            } else {
              const uint4 raw = *reinterpret_cast<const uint4*>(z_in + p * C_z + c_base);
              float v[8];
              v[0] = pwa_bf16_lo(raw.x); v[1] = pwa_bf16_hi(raw.x);
              v[2] = pwa_bf16_lo(raw.y); v[3] = pwa_bf16_hi(raw.y);
              v[4] = pwa_bf16_lo(raw.z); v[5] = pwa_bf16_hi(raw.z);
              v[6] = pwa_bf16_lo(raw.w); v[7] = pwa_bf16_hi(raw.w);
              float sum = 0.0f;
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                if (!isfinite(v[e])) v[e] = 0.0f;
                sum += v[e];
              }
              if (norm_z_kind != AFM_PF_NORM_IDENTITY) {
                const float mean = (norm_z_kind == AFM_PF_NORM_LN)
                                       ? (pwa_subwarp_sum_f32(sum, sub_mask, red_start) * inv_cz)
                                       : 0.0f;
                float var = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                  const float d = v[e] - mean;
                  v[e] = d;
                  var = fmaf(d, d, var);
                }
                const float rstd =
                    rsqrtf(pwa_subwarp_sum_f32(var, sub_mask, red_start) * inv_cz + eps_z);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                  const uint32_t c = c_base + static_cast<uint32_t>(e);
                  v[e] = v[e] * rstd * s_ln_s[c] + s_ln_b[c];
                }
              }
              for (uint32_t h = 0u; h < H_m; ++h) {
                const uint4 wv = *reinterpret_cast<const uint4*>(&s_wz[h][c_base]);
                float acc = 0.0f;
                acc = fmaf(v[0], pwa_bf16_lo(wv.x), acc);
                acc = fmaf(v[1], pwa_bf16_hi(wv.x), acc);
                acc = fmaf(v[2], pwa_bf16_lo(wv.y), acc);
                acc = fmaf(v[3], pwa_bf16_hi(wv.y), acc);
                acc = fmaf(v[4], pwa_bf16_lo(wv.z), acc);
                acc = fmaf(v[5], pwa_bf16_hi(wv.z), acc);
                acc = fmaf(v[6], pwa_bf16_lo(wv.w), acc);
                acc = fmaf(v[7], pwa_bf16_hi(wv.w), acc);
                acc = pwa_subwarp_sum_f32(acc, sub_mask, red_start);
                if (sub == 0u) s_logits[h][jj] = __float2bfloat16_rn(acc);
              }
            }
          }
        }
      } else {
        for (uint32_t jj = wid; jj < nj; jj += 8u) {
          const uint32_t j = j0 + jj;
          const uint64_t p = static_cast<uint64_t>(i) * L + j;
          const bool ok = seq_ok(j, seq_mask) && (!pair_mask_2d || pair_mask_2d[p] != 0u);
          if (!ok) {
            if (lane < H_m) s_logits[lane][jj] = __float2bfloat16_rn(mb_bf16);
            continue;
          }
          const bf* zr = z_in + p * C_z;
          float v[8];  // C_z <= 256 => max 8 elems per lane.
          float sum = 0.0f;
          uint32_t cnt = 0u;
          for (uint32_t c = lane; c < C_z; c += 32u) {
            float x = __bfloat162float(zr[c]);
            if (!isfinite(x)) x = 0.0f;
            v[cnt++] = x;
            sum += x;
          }
          if (norm_z_kind != AFM_PF_NORM_IDENTITY) {
            const float mean = (norm_z_kind == AFM_PF_NORM_LN) ? (warp_sum_f32(sum) * inv_cz) : 0.0f;
            float var = 0.0f;
            for (uint32_t e = 0u; e < cnt; ++e) {
              const float d = v[e] - mean;
              v[e] = d;
              var = fmaf(d, d, var);
            }
            const float rstd = rsqrtf(warp_sum_f32(var) * inv_cz + eps_z);
            for (uint32_t e = 0u; e < cnt; ++e) {
              const uint32_t c = lane + e * 32u;
              v[e] = v[e] * rstd * s_ln_s[c] + s_ln_b[c];
            }
          }
          for (uint32_t h = 0u; h < H_m; ++h) {
            float acc = 0.0f;
            for (uint32_t e = 0u; e < cnt; ++e) {
              acc = fmaf(v[e], __bfloat162float(s_wz[h][lane + e * 32u]), acc);
            }
            acc = warp_sum_f32(acc);
            if (lane == 0u) s_logits[h][jj] = __float2bfloat16_rn(acc);
          }
        }
      }
      __syncthreads();

      // Phase 1b: update online softmax state from exact rounded BF16 logits and flush coalesced!
      for (uint32_t h = wid; h < H_m; h += 8u) {
        const float x0 = (lane < nj) ? __bfloat162float(s_logits[h][lane]) : -FLT_MAX;
        const float x1 = (lane + 32u < nj) ? __bfloat162float(s_logits[h][lane + 32u]) : -FLT_MAX;
        const float tm = warp_max_f32(fmaxf(x0, x1));
        const float m_prev = s_m[h];
        const float l_prev = s_l[h];
        const float m_new = fmaxf(m_prev, tm);
        const float tl0 = (lane < nj) ? exp_fast_f32(x0 - m_new) : 0.0f;
        const float tl1 = (lane + 32u < nj) ? exp_fast_f32(x1 - m_new) : 0.0f;
        const float tl = warp_sum_f32(tl0 + tl1);
        if (lane == 0u) {
          const float alpha = (l_prev > 0.0f) ? exp_fast_f32(m_prev - m_new) : 0.0f;
          s_m[h] = m_new;
          s_l[h] = fmaf(l_prev, alpha, tl);
        }

        bf* dst = w_hll + static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * eff_ws + j0;
        if (w_vec_ok && nj == 64u) {
          if (lane < 8u) {
            *reinterpret_cast<uint4*>(dst + (lane << 3)) =
                *reinterpret_cast<const uint4*>(&s_logits[h][lane << 3]);
          }
        } else {
          const uint32_t nj_pad = w_vec_ok ? ((nj + 7u) & ~7u) : nj;
          if (lane < nj) {
            dst[lane] = s_logits[h][lane];
          } else if (lane < nj_pad) {
            dst[lane] = __float2bfloat16_rn(0.0f);
          }
          if (lane + 32u < nj) {
            dst[lane + 32u] = s_logits[h][lane + 32u];
          } else if (lane + 32u < nj_pad) {
            dst[lane + 32u] = __float2bfloat16_rn(0.0f);
          }
        }
      }
      __syncthreads();
    }

    // Phase 2: single-pass normalized softmax writeback (online (m_h, l_h) already exact!).
    for (uint32_t h = wid; h < H_m; h += 8u) {
      bf* row = w_hll + static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * eff_ws;
      const float m_h = s_m[h];
      const float l_h = s_l[h];
      const float inv_l = (l_h > 0.0f) ? (1.0f / l_h) : 0.0f;
      if (w_vec_ok) {
        uint4* row_u4 = reinterpret_cast<uint4*>(row);
        const uint32_t n_u4 = eff_ws >> 3;
        for (uint32_t k = lane; k < n_u4; k += 32u) {
          const uint32_t col0 = k << 3;
          if (col0 + 8u <= L) {
            const uint4 r = row_u4[k];
            const float y0 = exp_fast_f32(pwa_bf16_lo(r.x) - m_h) * inv_l;
            const float y1 = exp_fast_f32(pwa_bf16_hi(r.x) - m_h) * inv_l;
            const float y2 = exp_fast_f32(pwa_bf16_lo(r.y) - m_h) * inv_l;
            const float y3 = exp_fast_f32(pwa_bf16_hi(r.y) - m_h) * inv_l;
            const float y4 = exp_fast_f32(pwa_bf16_lo(r.z) - m_h) * inv_l;
            const float y5 = exp_fast_f32(pwa_bf16_hi(r.z) - m_h) * inv_l;
            const float y6 = exp_fast_f32(pwa_bf16_lo(r.w) - m_h) * inv_l;
            const float y7 = exp_fast_f32(pwa_bf16_hi(r.w) - m_h) * inv_l;
            row_u4[k] = make_uint4(
                pwa_pack_bf16x2(y0, y1), pwa_pack_bf16x2(y2, y3),
                pwa_pack_bf16x2(y4, y5), pwa_pack_bf16x2(y6, y7));
          } else if (col0 < L) {
            const uint4 r = row_u4[k];
            const float y0 = (col0 + 0u < L) ? (exp_fast_f32(pwa_bf16_lo(r.x) - m_h) * inv_l) : 0.0f;
            const float y1 = (col0 + 1u < L) ? (exp_fast_f32(pwa_bf16_hi(r.x) - m_h) * inv_l) : 0.0f;
            const float y2 = (col0 + 2u < L) ? (exp_fast_f32(pwa_bf16_lo(r.y) - m_h) * inv_l) : 0.0f;
            const float y3 = (col0 + 3u < L) ? (exp_fast_f32(pwa_bf16_hi(r.y) - m_h) * inv_l) : 0.0f;
            const float y4 = (col0 + 4u < L) ? (exp_fast_f32(pwa_bf16_lo(r.z) - m_h) * inv_l) : 0.0f;
            const float y5 = (col0 + 5u < L) ? (exp_fast_f32(pwa_bf16_hi(r.z) - m_h) * inv_l) : 0.0f;
            const float y6 = (col0 + 6u < L) ? (exp_fast_f32(pwa_bf16_lo(r.w) - m_h) * inv_l) : 0.0f;
            const float y7 = (col0 + 7u < L) ? (exp_fast_f32(pwa_bf16_hi(r.w) - m_h) * inv_l) : 0.0f;
            row_u4[k] = make_uint4(
                pwa_pack_bf16x2(y0, y1), pwa_pack_bf16x2(y2, y3),
                pwa_pack_bf16x2(y4, y5), pwa_pack_bf16x2(y6, y7));
          } else {
            row_u4[k] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      } else {
        for (uint32_t j = lane; j < eff_ws; j += 32u) {
          row[j] = (j < L)
                       ? __float2bfloat16_rn(exp_fast_f32(__bfloat162float(row[j]) - m_h) * inv_l)
                       : __float2bfloat16_rn(0.0f);
        }
      }
    }
  } else {
    // Specialized C_z == 512 (Vec512=true) or bounded C_z in (256, 512] (Vec512=false).
    __shared__ Pwa512Smem<MaxHm> s;

    if constexpr (Vec512) {
      // Load W_z [H_m, 512] using 16B uint4 copies when 16B aligned.
      if (pwa_ptr_aligned16(z_proj_w)) {
        const uint32_t n_wz_u4 = H_m * 64u;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(z_proj_w);
        uint4* dst_u4 = reinterpret_cast<uint4*>(&s.w[0][0]);
        for (uint32_t idx = tid; idx < n_wz_u4; idx += 256u) {
          dst_u4[idx] = src_u4[idx];
        }
      } else {
        for (uint32_t idx = tid; idx < H_m * 512u; idx += 256u) {
          s.w[idx >> 9][idx & 511u] = z_proj_w[idx];
        }
      }
      // Load gamma/beta into lane-major s.gamma[e][lane] / s.beta[e][lane] so
      //   c_global = 8*lane + (e & 7) + 256*(e >> 3)
      // gives conflict-free consecutive-lane reads during normalization.
      if (norm_z_scale && ln_z_s && pwa_ptr_aligned16(ln_z_s)) {
        if (tid < 128u) {
          const float4 g4 = reinterpret_cast<const float4*>(ln_z_s)[tid];
          const uint32_t c0 = tid << 2;
          const uint32_t lane_g = (c0 & 255u) >> 3;
          const uint32_t e_base = ((c0 >> 8) << 3) | (c0 & 7u);
          s.gamma[e_base + 0u][lane_g] = g4.x;
          s.gamma[e_base + 1u][lane_g] = g4.y;
          s.gamma[e_base + 2u][lane_g] = g4.z;
          s.gamma[e_base + 3u][lane_g] = g4.w;
        }
      } else {
        for (uint32_t c = tid; c < 512u; c += 256u) {
          const uint32_t lane_g = (c & 255u) >> 3;
          const uint32_t e = ((c >> 8) << 3) | (c & 7u);
          s.gamma[e][lane_g] = (norm_z_scale && ln_z_s) ? ln_z_s[c] : 1.0f;
        }
      }
      if (norm_z_offset && ln_z_b && pwa_ptr_aligned16(ln_z_b)) {
        if (tid < 128u) {
          const float4 b4 = reinterpret_cast<const float4*>(ln_z_b)[tid];
          const uint32_t c0 = tid << 2;
          const uint32_t lane_g = (c0 & 255u) >> 3;
          const uint32_t e_base = ((c0 >> 8) << 3) | (c0 & 7u);
          s.beta[e_base + 0u][lane_g] = b4.x;
          s.beta[e_base + 1u][lane_g] = b4.y;
          s.beta[e_base + 2u][lane_g] = b4.z;
          s.beta[e_base + 3u][lane_g] = b4.w;
        }
      } else {
        for (uint32_t c = tid; c < 512u; c += 256u) {
          const uint32_t lane_g = (c & 255u) >> 3;
          const uint32_t e = ((c >> 8) << 3) | (c & 7u);
          s.beta[e][lane_g] = (norm_z_offset && ln_z_b) ? ln_z_b[c] : 0.0f;
        }
      }
    } else {
      for (uint32_t idx = tid; idx < H_m * C_z; idx += 256u) {
        s.w[idx / C_z][idx % C_z] = z_proj_w[idx];
      }
      // For scalar stride-32 reads (c = lane + e*32), gamma[e][lane] is bank-conflict-free!
      for (uint32_t c = tid; c < C_z; c += 256u) {
        const uint32_t e = c >> 5;
        const uint32_t l_idx = c & 31u;
        s.gamma[e][l_idx] = (norm_z_scale && ln_z_s) ? ln_z_s[c] : 1.0f;
        s.beta[e][l_idx] = (norm_z_offset && ln_z_b) ? ln_z_b[c] : 0.0f;
      }
    }
    if (tid < H_m) {
      s.m[tid] = -FLT_MAX;
      s.l[tid] = 0.0f;
    }
    __syncthreads();

    const uint32_t c0_vec = lane << 3;
    const uint32_t c1_vec = 256u + c0_vec;
    constexpr float kInv512 = 1.0f / 512.0f;

    for (uint32_t j0 = 0u; j0 < L; j0 += 64u) {
      const uint32_t nj = (L - j0 < 64u) ? (L - j0) : 64u;
      if constexpr (Vec512) {
        // 8 warps process 64 keys in 8 steps; every warp owns 1 pair uniformly.
        for (uint32_t u = 0u; u < 8u; ++u) {
          const uint32_t jj = wid + (u << 3);
          if (jj >= nj) continue;
          const uint32_t j = j0 + jj;
          const uint64_t p = static_cast<uint64_t>(i) * L + j;
          const bool ok = seq_ok(j, seq_mask) && (!pair_mask_2d || pair_mask_2d[p] != 0u);
          if (!ok) {
            if (lane < H_m) s.logits[lane][jj] = __float2bfloat16_rn(mb_bf16);
            continue;
          }
          const bf* z_pair = z_in + (p << 9);  // p * 512 (always 1024B aligned when z_in is 16B aligned).
          const uint4 raw0 = *reinterpret_cast<const uint4*>(z_pair + c0_vec);
          const uint4 raw1 = *reinterpret_cast<const uint4*>(z_pair + c1_vec);
          float v[16];
          v[0] = pwa_bf16_lo(raw0.x);  v[1] = pwa_bf16_hi(raw0.x);
          v[2] = pwa_bf16_lo(raw0.y);  v[3] = pwa_bf16_hi(raw0.y);
          v[4] = pwa_bf16_lo(raw0.z);  v[5] = pwa_bf16_hi(raw0.z);
          v[6] = pwa_bf16_lo(raw0.w);  v[7] = pwa_bf16_hi(raw0.w);
          v[8] = pwa_bf16_lo(raw1.x);  v[9] = pwa_bf16_hi(raw1.x);
          v[10] = pwa_bf16_lo(raw1.y); v[11] = pwa_bf16_hi(raw1.y);
          v[12] = pwa_bf16_lo(raw1.z); v[13] = pwa_bf16_hi(raw1.z);
          v[14] = pwa_bf16_lo(raw1.w); v[15] = pwa_bf16_hi(raw1.w);
          float sum = 0.0f;
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            if (!isfinite(v[e])) v[e] = 0.0f;
            sum += v[e];
          }
          if (norm_z_kind != AFM_PF_NORM_IDENTITY) {
            const float mean =
                (norm_z_kind == AFM_PF_NORM_LN) ? (warp_sum_f32(sum) * kInv512) : 0.0f;
            float var = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              const float d = v[e] - mean;
              v[e] = d;
              var = fmaf(d, d, var);
            }
            const float rstd = rsqrtf(warp_sum_f32(var) * kInv512 + eps_z);
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              v[e] = fmaf(v[e] * rstd, s.gamma[e][lane], s.beta[e][lane]);
            }
          }
          if constexpr (MaxHm <= 8u) {
            for (uint32_t h = 0u; h < H_m; ++h) {
              const uint4 wv0 = *reinterpret_cast<const uint4*>(&s.w[h][c0_vec]);
              const uint4 wv1 = *reinterpret_cast<const uint4*>(&s.w[h][c1_vec]);
              float acc = 0.0f;
              acc = fmaf(v[0], pwa_bf16_lo(wv0.x), acc);
              acc = fmaf(v[1], pwa_bf16_hi(wv0.x), acc);
              acc = fmaf(v[2], pwa_bf16_lo(wv0.y), acc);
              acc = fmaf(v[3], pwa_bf16_hi(wv0.y), acc);
              acc = fmaf(v[4], pwa_bf16_lo(wv0.z), acc);
              acc = fmaf(v[5], pwa_bf16_hi(wv0.z), acc);
              acc = fmaf(v[6], pwa_bf16_lo(wv0.w), acc);
              acc = fmaf(v[7], pwa_bf16_hi(wv0.w), acc);
              acc = fmaf(v[8], pwa_bf16_lo(wv1.x), acc);
              acc = fmaf(v[9], pwa_bf16_hi(wv1.x), acc);
              acc = fmaf(v[10], pwa_bf16_lo(wv1.y), acc);
              acc = fmaf(v[11], pwa_bf16_hi(wv1.y), acc);
              acc = fmaf(v[12], pwa_bf16_lo(wv1.z), acc);
              acc = fmaf(v[13], pwa_bf16_hi(wv1.z), acc);
              acc = fmaf(v[14], pwa_bf16_lo(wv1.w), acc);
              acc = fmaf(v[15], pwa_bf16_hi(wv1.w), acc);
              acc = warp_sum_f32(acc);
              if (lane == 0u) s.logits[h][jj] = __float2bfloat16_rn(acc);
            }
          } else {
            // Process H_m <= 16 in two groups of 8 to keep register pressure <= 80 regs/thread.
#pragma unroll 1
            for (uint32_t hg = 0u; hg < H_m; hg += 8u) {
              const uint32_t h_end = (hg + 8u < H_m) ? (hg + 8u) : H_m;
              for (uint32_t h = hg; h < h_end; ++h) {
                const uint4 wv0 = *reinterpret_cast<const uint4*>(&s.w[h][c0_vec]);
                const uint4 wv1 = *reinterpret_cast<const uint4*>(&s.w[h][c1_vec]);
                float acc = 0.0f;
                acc = fmaf(v[0], pwa_bf16_lo(wv0.x), acc);
                acc = fmaf(v[1], pwa_bf16_hi(wv0.x), acc);
                acc = fmaf(v[2], pwa_bf16_lo(wv0.y), acc);
                acc = fmaf(v[3], pwa_bf16_hi(wv0.y), acc);
                acc = fmaf(v[4], pwa_bf16_lo(wv0.z), acc);
                acc = fmaf(v[5], pwa_bf16_hi(wv0.z), acc);
                acc = fmaf(v[6], pwa_bf16_lo(wv0.w), acc);
                acc = fmaf(v[7], pwa_bf16_hi(wv0.w), acc);
                acc = fmaf(v[8], pwa_bf16_lo(wv1.x), acc);
                acc = fmaf(v[9], pwa_bf16_hi(wv1.x), acc);
                acc = fmaf(v[10], pwa_bf16_lo(wv1.y), acc);
                acc = fmaf(v[11], pwa_bf16_hi(wv1.y), acc);
                acc = fmaf(v[12], pwa_bf16_lo(wv1.z), acc);
                acc = fmaf(v[13], pwa_bf16_hi(wv1.z), acc);
                acc = fmaf(v[14], pwa_bf16_lo(wv1.w), acc);
                acc = fmaf(v[15], pwa_bf16_hi(wv1.w), acc);
                acc = warp_sum_f32(acc);
                if (lane == 0u) s.logits[h][jj] = __float2bfloat16_rn(acc);
              }
            }
          }
        }
      } else {
        for (uint32_t jj = wid; jj < nj; jj += 8u) {
          const uint32_t j = j0 + jj;
          const uint64_t p = static_cast<uint64_t>(i) * L + j;
          const bool ok = seq_ok(j, seq_mask) && (!pair_mask_2d || pair_mask_2d[p] != 0u);
          if (!ok) {
            if (lane < H_m) s.logits[lane][jj] = __float2bfloat16_rn(mb_bf16);
            continue;
          }
          const bf* zr = z_in + p * C_z;
          float v[16];  // C_z <= 512 => max 16 elems per lane.
          float sum = 0.0f;
          uint32_t cnt = 0u;
          for (uint32_t c = lane; c < C_z; c += 32u) {
            float x = __bfloat162float(zr[c]);
            if (!isfinite(x)) x = 0.0f;
            v[cnt++] = x;
            sum += x;
          }
          if (norm_z_kind != AFM_PF_NORM_IDENTITY) {
            const float mean = (norm_z_kind == AFM_PF_NORM_LN) ? (warp_sum_f32(sum) * inv_cz) : 0.0f;
            float var = 0.0f;
            for (uint32_t e = 0u; e < cnt; ++e) {
              const float d = v[e] - mean;
              v[e] = d;
              var = fmaf(d, d, var);
            }
            const float rstd = rsqrtf(warp_sum_f32(var) * inv_cz + eps_z);
            for (uint32_t e = 0u; e < cnt; ++e) {
              v[e] = fmaf(v[e] * rstd, s.gamma[e][lane], s.beta[e][lane]);
            }
          }
          for (uint32_t h = 0u; h < H_m; ++h) {
            float acc = 0.0f;
            for (uint32_t e = 0u; e < cnt; ++e) {
              acc = fmaf(v[e], __bfloat162float(s.w[h][lane + (e << 5)]), acc);
            }
            acc = warp_sum_f32(acc);
            if (lane == 0u) s.logits[h][jj] = __float2bfloat16_rn(acc);
          }
        }
      }
      __syncthreads();

      for (uint32_t h = wid; h < H_m; h += 8u) {
        const float x0 = (lane < nj) ? __bfloat162float(s.logits[h][lane]) : -FLT_MAX;
        const float x1 = (lane + 32u < nj) ? __bfloat162float(s.logits[h][lane + 32u]) : -FLT_MAX;
        const float tm = warp_max_f32(fmaxf(x0, x1));
        const float m_prev = s.m[h];
        const float l_prev = s.l[h];
        const float m_new = fmaxf(m_prev, tm);
        const float tl0 = (lane < nj) ? exp_fast_f32(x0 - m_new) : 0.0f;
        const float tl1 = (lane + 32u < nj) ? exp_fast_f32(x1 - m_new) : 0.0f;
        const float tl = warp_sum_f32(tl0 + tl1);
        if (lane == 0u) {
          const float alpha = (l_prev > 0.0f) ? exp_fast_f32(m_prev - m_new) : 0.0f;
          s.m[h] = m_new;
          s.l[h] = fmaf(l_prev, alpha, tl);
        }

        bf* dst = w_hll + static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * eff_ws + j0;
        if (w_vec_ok && nj == 64u) {
          if (lane < 8u) {
            *reinterpret_cast<uint4*>(dst + (lane << 3)) =
                *reinterpret_cast<const uint4*>(&s.logits[h][lane << 3]);
          }
        } else {
          const uint32_t nj_pad = w_vec_ok ? ((nj + 7u) & ~7u) : nj;
          if (lane < nj) {
            dst[lane] = s.logits[h][lane];
          } else if (lane < nj_pad) {
            dst[lane] = __float2bfloat16_rn(0.0f);
          }
          if (lane + 32u < nj) {
            dst[lane + 32u] = s.logits[h][lane + 32u];
          } else if (lane + 32u < nj_pad) {
            dst[lane + 32u] = __float2bfloat16_rn(0.0f);
          }
        }
      }
      __syncthreads();
    }

    for (uint32_t h = wid; h < H_m; h += 8u) {
      bf* row = w_hll + static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * eff_ws;
      const float m_h = s.m[h];
      const float l_h = s.l[h];
      const float inv_l = (l_h > 0.0f) ? (1.0f / l_h) : 0.0f;
      if (w_vec_ok) {
        uint4* row_u4 = reinterpret_cast<uint4*>(row);
        const uint32_t n_u4 = eff_ws >> 3;
        for (uint32_t k = lane; k < n_u4; k += 32u) {
          const uint32_t col0 = k << 3;
          if (col0 + 8u <= L) {
            const uint4 r = row_u4[k];
            const float y0 = exp_fast_f32(pwa_bf16_lo(r.x) - m_h) * inv_l;
            const float y1 = exp_fast_f32(pwa_bf16_hi(r.x) - m_h) * inv_l;
            const float y2 = exp_fast_f32(pwa_bf16_lo(r.y) - m_h) * inv_l;
            const float y3 = exp_fast_f32(pwa_bf16_hi(r.y) - m_h) * inv_l;
            const float y4 = exp_fast_f32(pwa_bf16_lo(r.z) - m_h) * inv_l;
            const float y5 = exp_fast_f32(pwa_bf16_hi(r.z) - m_h) * inv_l;
            const float y6 = exp_fast_f32(pwa_bf16_lo(r.w) - m_h) * inv_l;
            const float y7 = exp_fast_f32(pwa_bf16_hi(r.w) - m_h) * inv_l;
            row_u4[k] = make_uint4(
                pwa_pack_bf16x2(y0, y1), pwa_pack_bf16x2(y2, y3),
                pwa_pack_bf16x2(y4, y5), pwa_pack_bf16x2(y6, y7));
          } else if (col0 < L) {
            const uint4 r = row_u4[k];
            const float y0 = (col0 + 0u < L) ? (exp_fast_f32(pwa_bf16_lo(r.x) - m_h) * inv_l) : 0.0f;
            const float y1 = (col0 + 1u < L) ? (exp_fast_f32(pwa_bf16_hi(r.x) - m_h) * inv_l) : 0.0f;
            const float y2 = (col0 + 2u < L) ? (exp_fast_f32(pwa_bf16_lo(r.y) - m_h) * inv_l) : 0.0f;
            const float y3 = (col0 + 3u < L) ? (exp_fast_f32(pwa_bf16_hi(r.y) - m_h) * inv_l) : 0.0f;
            const float y4 = (col0 + 4u < L) ? (exp_fast_f32(pwa_bf16_lo(r.z) - m_h) * inv_l) : 0.0f;
            const float y5 = (col0 + 5u < L) ? (exp_fast_f32(pwa_bf16_hi(r.z) - m_h) * inv_l) : 0.0f;
            const float y6 = (col0 + 6u < L) ? (exp_fast_f32(pwa_bf16_lo(r.w) - m_h) * inv_l) : 0.0f;
            const float y7 = (col0 + 7u < L) ? (exp_fast_f32(pwa_bf16_hi(r.w) - m_h) * inv_l) : 0.0f;
            row_u4[k] = make_uint4(
                pwa_pack_bf16x2(y0, y1), pwa_pack_bf16x2(y2, y3),
                pwa_pack_bf16x2(y4, y5), pwa_pack_bf16x2(y6, y7));
          } else {
            row_u4[k] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      } else {
        for (uint32_t j = lane; j < eff_ws; j += 32u) {
          row[j] = (j < L)
                       ? __float2bfloat16_rn(exp_fast_f32(__bfloat162float(row[j]) - m_h) * inv_l)
                       : __float2bfloat16_rn(0.0f);
        }
      }
    }
  }
}

// Tiled BF16 Tensor-Core zero-transpose weighted sum + sigmoid(G) for DM in {8, 16}:
//   o_gated[r, i, h, d] = (sum_j w_hll[h, i, j] * sanitize(V[r, j, h, d]))
//                         * sigmoid(sanitize(G[r, i, h, d]))
// Tile: BM=64 query rows x BK=32 key cols x BR=(128/DM) MSA rows (BR=16 for D8, BR=8 for D16)
//       => effective GEMM W[64, 32] @ V[32, 128] -> O[64, 128] via mma.sync.m16n8k16.
//   - Double-buffered cp.async swizzled s_w[2][64][32] (8 KiB, BR-way reuse!).
//   - Double-buffered sanitized swizzled s_v[2][32][128] (16 KiB, 64-way reuse!).
//   - Total static SMEM = 24 KiB <= 44 KiB (high occupancy, 0 B spills, sm_80..120a!).
//   - Reuses dead s_v[2] (16 KiB) as contiguous s_o[BR][64][DM] for coalesced uint4 writes.
// Preconditions (enforced by host dispatcher):
//   DM in {8, 16}, H_m <= kPwaV2MaxHm, L >= 16, (L & 7) == 0, 16B-aligned w_hll/vg/o_gated.
template <uint32_t DM>
__global__ void __launch_bounds__(256) pwa_tc_weighted_sum_gate_d8_d16_kernel(
    const bf* __restrict__ w_hll,  // [H_m, L, w_stride]
    const bf* __restrict__ vg,     // [R, L, 2*H_m*DM] (V then G)
    bf* __restrict__ o_gated,      // [R, L, H_m*DM]
    uint32_t R, uint32_t L, uint32_t H_m, uint32_t w_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static_assert(DM == 8u || DM == 16u, "DM must be 8 or 16");
  constexpr uint32_t kBm = 64u;
  constexpr uint32_t kBk = 32u;
  constexpr uint32_t kBn = 128u;
  constexpr uint32_t kBr = kBn / DM;           // 16 (D8) or 8 (D16)
  constexpr uint32_t kC8W = kBk >> 3;          // 4 uint4 per 32-BF16 row
  constexpr uint32_t kC8V = kBn >> 3;          // 16 uint4 per 128-BF16 row
  constexpr uint32_t kDmPairs = DM >> 1;       // 4 (D8) or 8 (D16) uint32_t per (r, i)
  constexpr uint32_t kDmPairShift = (DM == 8u) ? 2u : 3u;
  constexpr uint32_t kDc8Shift = (DM == 8u) ? 0u : 1u;

  __shared__ alignas(16) uint4 s_w[2][kBm * kC8W];  //  8 KiB
  __shared__ alignas(16) uint4 s_v[2][kBk * kC8V];  // 16 KiB

  const uint32_t i0 = blockIdx.x * kBm;
  const uint32_t h = blockIdx.y;
  const uint32_t r0 = blockIdx.z * kBr;
  if (i0 >= L || h >= H_m || r0 >= R) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;          // 0..7
  const uint32_t t = lane & 3u;          // 0..3
  const uint32_t lm_r = lane & 15u;      // 0..15
  const uint32_t lm_c = lane >> 4;       // 0..1
  const uint32_t warp_m = wid & 1u;      // 0..1 (2 warps along BM=64 -> 32 i each = 2 m-tiles)
  const uint32_t warp_n = wid >> 1;      // 0..3 (4 warps along BN=128 -> 32 col each = 4 n-tiles)

  const uint32_t eff_ws = (w_stride >= L) ? w_stride : L;
  const uint32_t HD = H_m * DM;
  const uint64_t two_hd = static_cast<uint64_t>(HD) << 1;
  const uint64_t L2 = static_cast<uint64_t>(L) * eff_ws;
  const uint32_t h_off = h * DM;
  const bf* w_head = w_hll + static_cast<uint64_t>(h) * L2;

  const uint32_t w_row = tid >> 2;       // 0..63
  const uint32_t w_c8 = tid & 3u;        // 0..3
  const uint32_t w_ig = i0 + w_row;
  const bool w_row_ok = (w_ig < L);
  const bf* w_row_ptr = w_row_ok ? (w_head + static_cast<uint64_t>(w_ig) * eff_ws) : w_head;

  auto issue_load_w = [&](uint32_t st, uint32_t j0) {
    const uint32_t jg = j0 + (w_c8 << 3);
    const bool pred = w_row_ok && (jg < L);
    const void* src = pred ? static_cast<const void*>(w_row_ptr + jg)
                           : static_cast<const void*>(w_head);
    pwa_cp_async_16b_z(pwa_smem_u32(&s_w[st][pwa_swz4_bc(w_row, w_c8)]), src, pred);
    pwa_cp_async_commit();
  };

  auto load_sanitize_v = [&](uint32_t st, uint32_t j0) {
#pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
      const uint32_t idx = (p << 8) + tid;       // 0..511
      const uint32_t vj = idx >> 4;              // 0..31
      const uint32_t vc8 = idx & 15u;            // 0..15 (128 BF16)
      const uint32_t vr = (DM == 8u) ? vc8 : (vc8 >> 1);
      const uint32_t vd8 = (DM == 8u) ? 0u : (vc8 & 1u);
      const uint32_t rg = r0 + vr;
      const uint32_t jg = j0 + vj;
      uint4 v_val = make_uint4(0u, 0u, 0u, 0u);
      if (rg < R && jg < L) {
        const uint64_t v_off =
            (static_cast<uint64_t>(rg) * L + jg) * two_hd + h_off + (vd8 << 3);
        v_val = pwa_sanitize_u4_bf16(*reinterpret_cast<const uint4*>(vg + v_off));
      }
      s_v[st][pwa_swz16_bc(vj, vc8)] = v_val;
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      acc[mt][nt][0] = 0.0f;
      acc[mt][nt][1] = 0.0f;
      acc[mt][nt][2] = 0.0f;
      acc[mt][nt][3] = 0.0f;
    }
  }

  uint32_t stage = 0u;
  issue_load_w(0u, 0u);
  load_sanitize_v(0u, 0u);
  pwa_cp_async_wait0();
  __syncthreads();

  const uint32_t m_base = warp_m << 5;
  const uint32_t n8_base = warp_n << 2;
  for (uint32_t j0 = 0u; j0 < L; j0 += kBk) {
    const uint32_t cur = stage;
    const uint32_t nxt = stage ^ 1u;
    const bool has_next = (j0 + kBk < L);
    if (has_next) {
      issue_load_w(nxt, j0 + kBk);
      load_sanitize_v(nxt, j0 + kBk);
    }

#pragma unroll
    for (uint32_t k_sub = 0u; k_sub < kBk; k_sub += 16u) {
      uint32_t af0[4], af1[4];
      pwa_ldmatrix_x4(
          af0, pwa_smem_u32(&s_w[cur][pwa_swz4_bc(m_base + lm_r, (k_sub >> 3) + lm_c)]));
      pwa_ldmatrix_x4(
          af1, pwa_smem_u32(&s_w[cur][pwa_swz4_bc(m_base + 16u + lm_r, (k_sub >> 3) + lm_c)]));
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        uint32_t bf_frag[2];
        pwa_ldmatrix_x2_trans(
            bf_frag, pwa_smem_u32(&s_v[cur][pwa_swz16_bc(k_sub + lm_r, n8_base + nt)]));
        pwa_mma_m16n8k16_bf16(acc[0][nt], af0, bf_frag, acc[0][nt]);
        pwa_mma_m16n8k16_bf16(acc[1][nt], af1, bf_frag, acc[1][nt]);
      }
    }

    if (has_next) {
      pwa_cp_async_wait0();
      __syncthreads();
      stage = nxt;
    }
  }

  // Reuse dead s_v[2][32*16] (16 KiB) as contiguous s_o[BR][64][DM] for coalesced uint4 writes!
  __syncthreads();
  uint32_t* s_o_u32 = reinterpret_cast<uint32_t*>(&s_v[0][0]);

#pragma unroll
  for (uint32_t mt = 0u; mt < 2u; ++mt) {
    const uint32_t i_lo_loc = m_base + (mt << 4) + g;
    const uint32_t i_hi_loc = i_lo_loc + 8u;
    const uint32_t ig_lo = i0 + i_lo_loc;
    const uint32_t ig_hi = i0 + i_hi_loc;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t col_pair = (warp_n << 4) + (nt << 2) + t;
      const uint32_t r_loc = col_pair >> kDmPairShift;
      const uint32_t rg = r0 + r_loc;
      if (rg >= R) continue;
      const uint32_t d_pair = col_pair & (kDmPairs - 1u);
      const uint32_t d_off = d_pair << 1;
      const uint64_t rl_base = static_cast<uint64_t>(rg) * L;
      if (ig_lo < L) {
        const uint32_t g2 = *reinterpret_cast<const uint32_t*>(
            vg + (rl_base + ig_lo) * two_hd + HD + h_off + d_off);
        const float g0 = pwa_bf16_lo(g2);
        const float g1 = pwa_bf16_hi(g2);
        const float o0 = acc[mt][nt][0] * sigmoid_f32(isfinite(g0) ? g0 : 0.0f);
        const float o1 = acc[mt][nt][1] * sigmoid_f32(isfinite(g1) ? g1 : 0.0f);
        s_o_u32[(r_loc * kBm + i_lo_loc) * kDmPairs + d_pair] = pwa_pack_bf16x2(o0, o1);
      }
      if (ig_hi < L) {
        const uint32_t g2 = *reinterpret_cast<const uint32_t*>(
            vg + (rl_base + ig_hi) * two_hd + HD + h_off + d_off);
        const float g0 = pwa_bf16_lo(g2);
        const float g1 = pwa_bf16_hi(g2);
        const float o0 = acc[mt][nt][2] * sigmoid_f32(isfinite(g0) ? g0 : 0.0f);
        const float o1 = acc[mt][nt][3] * sigmoid_f32(isfinite(g1) ? g1 : 0.0f);
        s_o_u32[(r_loc * kBm + i_hi_loc) * kDmPairs + d_pair] = pwa_pack_bf16x2(o0, o1);
      }
    }
  }
  __syncthreads();

  const uint4* s_o_u4 = reinterpret_cast<const uint4*>(&s_v[0][0]);
  for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
    const uint32_t vc8 = (DM == 8u) ? 0u : (idx & 1u);
    const uint32_t vi = (idx >> kDc8Shift) & 63u;
    const uint32_t vr = idx >> (6u + kDc8Shift);
    const uint32_t rg = r0 + vr;
    const uint32_t ig = i0 + vi;
    if (rg < R && ig < L) {
      const uint64_t dst_off =
          (static_cast<uint64_t>(rg) * L + ig) * HD + h_off + (vc8 << 3);
      *reinterpret_cast<uint4*>(o_gated + dst_off) = s_o_u4[idx];
    }
  }
#else
  (void)w_hll;
  (void)vg;
  (void)o_gated;
  (void)R;
  (void)L;
  (void)H_m;
  (void)w_stride;
#endif
}

// Tiled BF16 Tensor-Core zero-transpose weighted sum + sigmoid(G) for D_m == 32:
//   o_gated[r, i, h, d] = (sum_j w_hll[h, i, j] * sanitize(V[r, j, h, d]))
//                         * sigmoid(sanitize(G[r, i, h, d]))
// Tile: BM=64 query rows x BR=8 MSA rows x BK=32 key cols x D_m=32 per head h.
//   - Double-buffered cp.async swizzled sW[2][64][32] (8 KiB, 8x reuse across BR=8!).
//   - Double-buffered sanitized swizzled sV[2][8][32][32] (32 KiB, 64x reuse across BM=64!).
//   - Total static SMEM = 40 KiB <= 44 KiB (0 B spills, works across sm_80..120a!).
//   - Reuses sV[2] as sO_stage[8][64][32] (32 KiB) for coalesced uint4 writes to o_gated!
// Preconditions (enforced by host dispatcher):
//   D_m == 32, H_m <= kPwaV2MaxHm, L >= 16, (L & 7) == 0, 16B-aligned w_hll/vg/o_gated.
__global__ void __launch_bounds__(256) pwa_tc_weighted_sum_gate_kernel(
    const bf* __restrict__ w_hll,  // [H_m, L, w_stride]
    const bf* __restrict__ vg,     // [R, L, 2*H_m*32] (V then G)
    bf* __restrict__ o_gated,      // [R, L, H_m*32]
    uint32_t R, uint32_t L, uint32_t H_m, uint32_t w_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr uint32_t kDm = 32u;
  constexpr uint32_t kBm = 64u;
  constexpr uint32_t kBr = 8u;
  constexpr uint32_t kBk = 32u;
  constexpr uint32_t kC8 = kDm >> 3;  // 4 uint4 chunks per 32-BF16 row

  __shared__ alignas(16) uint4 s_w[2][kBm * kC8];         //  8 KiB
  __shared__ alignas(16) uint4 s_v[2][kBr][kBk * kC8];    // 32 KiB

  const uint32_t i0 = blockIdx.x * kBm;
  const uint32_t h = blockIdx.y;
  const uint32_t r0 = blockIdx.z * kBr;
  if (i0 >= L || h >= H_m || r0 >= R) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;          // 0..7
  const uint32_t t = lane & 3u;          // 0..3
  const uint32_t lm_r = lane & 15u;      // 0..15
  const uint32_t lm_c = lane >> 4;       // 0..1
  const uint32_t warp_m = wid & 3u;      // 0..3 (4 warps along BM=64 -> 16 i each)
  const uint32_t warp_r = wid >> 2;      // 0..1 (2 warps along BR=8 -> 4 r each)

  const uint32_t eff_ws = (w_stride >= L) ? w_stride : L;
  const uint32_t HD = H_m * kDm;
  const uint64_t two_hd = static_cast<uint64_t>(HD) << 1;
  const uint64_t L2 = static_cast<uint64_t>(L) * eff_ws;
  const uint32_t h_off = h * kDm;
  const bf* w_head = w_hll + static_cast<uint64_t>(h) * L2;

  const uint32_t w_row = tid >> 2;       // 0..63
  const uint32_t w_c8 = tid & 3u;        // 0..3
  const uint32_t w_ig = i0 + w_row;
  const bool w_row_ok = (w_ig < L);
  const bf* w_row_ptr = w_row_ok ? (w_head + static_cast<uint64_t>(w_ig) * eff_ws) : w_head;

  auto issue_load_w = [&](uint32_t st, uint32_t j0) {
    const uint32_t jg = j0 + (w_c8 << 3);
    const bool pred = w_row_ok && (jg < L);
    const void* src = pred ? static_cast<const void*>(w_row_ptr + jg)
                           : static_cast<const void*>(w_head);
    pwa_cp_async_16b_z(pwa_smem_u32(&s_w[st][pwa_swz4_bc(w_row, w_c8)]), src, pred);
    pwa_cp_async_commit();
  };

  auto load_sanitize_v = [&](uint32_t st, uint32_t j0) {
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
      const uint32_t idx = (p << 8) + tid;       // 0..1023
      const uint32_t vr = idx >> 7;              // 0..7
      const uint32_t vj = (idx >> 2) & 31u;      // 0..31
      const uint32_t vc8 = idx & 3u;             // 0..3
      const uint32_t rg = r0 + vr;
      const uint32_t jg = j0 + vj;
      uint4 v_val = make_uint4(0u, 0u, 0u, 0u);
      if (rg < R && jg < L) {
        const uint64_t v_off =
            (static_cast<uint64_t>(rg) * L + jg) * two_hd + h_off + (vc8 << 3);
        v_val = pwa_sanitize_u4_bf16(*reinterpret_cast<const uint4*>(vg + v_off));
      }
      s_v[st][vr][pwa_swz4_bc(vj, vc8)] = v_val;
    }
  };

  float acc[4][4][4];
#pragma unroll
  for (uint32_t rr = 0u; rr < 4u; ++rr) {
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      acc[rr][nt][0] = 0.0f;
      acc[rr][nt][1] = 0.0f;
      acc[rr][nt][2] = 0.0f;
      acc[rr][nt][3] = 0.0f;
    }
  }

  uint32_t stage = 0u;
  issue_load_w(0u, 0u);
  load_sanitize_v(0u, 0u);
  pwa_cp_async_wait0();
  __syncthreads();

  for (uint32_t j0 = 0u; j0 < L; j0 += kBk) {
    const uint32_t cur = stage;
    const uint32_t nxt = stage ^ 1u;
    const bool has_next = (j0 + kBk < L);
    if (has_next) {
      issue_load_w(nxt, j0 + kBk);
      load_sanitize_v(nxt, j0 + kBk);
    }

    const uint32_t m_base = warp_m << 4;
#pragma unroll
    for (uint32_t k_sub = 0u; k_sub < kBk; k_sub += 16u) {
      uint32_t af[4];
      pwa_ldmatrix_x4(
          af, pwa_smem_u32(&s_w[cur][pwa_swz4_bc(m_base + lm_r, (k_sub >> 3) + lm_c)]));
#pragma unroll
      for (uint32_t rr = 0u; rr < 4u; ++rr) {
        const uint32_t r_loc = (warp_r << 2) + rr;
#pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
          uint32_t bf_frag[2];
          pwa_ldmatrix_x2_trans(
              bf_frag, pwa_smem_u32(&s_v[cur][r_loc][pwa_swz4_bc(k_sub + lm_r, nt)]));
          pwa_mma_m16n8k16_bf16(acc[rr][nt], af, bf_frag, acc[rr][nt]);
        }
      }
    }

    if (has_next) {
      pwa_cp_async_wait0();
      __syncthreads();
      stage = nxt;
    }
  }

  // Reuse dead s_v[2][8][32][4] (32 KiB) as contiguous s_o[8][64][4] for coalesced uint4 stores!
  __syncthreads();
  uint32_t* s_o_u32 = reinterpret_cast<uint32_t*>(&s_v[0][0][0]);
  const uint32_t i_lo_loc = (warp_m << 4) + g;
  const uint32_t i_hi_loc = i_lo_loc + 8u;
  const uint32_t ig_lo = i0 + i_lo_loc;
  const uint32_t ig_hi = i0 + i_hi_loc;

#pragma unroll
  for (uint32_t rr = 0u; rr < 4u; ++rr) {
    const uint32_t r_loc = (warp_r << 2) + rr;
    const uint32_t rg = r0 + r_loc;
    if (rg >= R) continue;
    const uint64_t rl_lo = static_cast<uint64_t>(rg) * L + ig_lo;
    const uint64_t rl_hi = static_cast<uint64_t>(rg) * L + ig_hi;
    const uint32_t o_base_lo = (r_loc * kBm + i_lo_loc) * 16u;  // in uint32_t (2 BF16) units
    const uint32_t o_base_hi = (r_loc * kBm + i_hi_loc) * 16u;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t d_pair = (nt << 2) + t;
      const uint32_t d_off = d_pair << 1;
      if (ig_lo < L) {
        const uint32_t g2 = *reinterpret_cast<const uint32_t*>(
            vg + rl_lo * two_hd + HD + h_off + d_off);
        const float g0 = pwa_bf16_lo(g2);
        const float g1 = pwa_bf16_hi(g2);
        const float o0 = acc[rr][nt][0] * sigmoid_f32(isfinite(g0) ? g0 : 0.0f);
        const float o1 = acc[rr][nt][1] * sigmoid_f32(isfinite(g1) ? g1 : 0.0f);
        s_o_u32[o_base_lo + d_pair] = pwa_pack_bf16x2(o0, o1);
      }
      if (ig_hi < L) {
        const uint32_t g2 = *reinterpret_cast<const uint32_t*>(
            vg + rl_hi * two_hd + HD + h_off + d_off);
        const float g0 = pwa_bf16_lo(g2);
        const float g1 = pwa_bf16_hi(g2);
        const float o0 = acc[rr][nt][2] * sigmoid_f32(isfinite(g0) ? g0 : 0.0f);
        const float o1 = acc[rr][nt][3] * sigmoid_f32(isfinite(g1) ? g1 : 0.0f);
        s_o_u32[o_base_hi + d_pair] = pwa_pack_bf16x2(o0, o1);
      }
    }
  }
  __syncthreads();

  const uint4* s_o_u4 = reinterpret_cast<const uint4*>(&s_v[0][0][0]);
  for (uint32_t idx = tid; idx < kBr * kBm * kC8; idx += 256u) {
    const uint32_t vr = idx >> 8;             // 0..7
    const uint32_t vi = (idx >> 2) & 63u;     // 0..63
    const uint32_t vc8 = idx & 3u;            // 0..3
    const uint32_t rg = r0 + vr;
    const uint32_t ig = i0 + vi;
    if (rg < R && ig < L) {
      const uint64_t dst_off =
          (static_cast<uint64_t>(rg) * L + ig) * HD + h_off + (vc8 << 3);
      *reinterpret_cast<uint4*>(o_gated + dst_off) = s_o_u4[idx];
    }
  }
#else
  (void)w_hll;
  (void)vg;
  (void)o_gated;
  (void)R;
  (void)L;
  (void)H_m;
  (void)w_stride;
#endif
}

// Direct zero-transpose weighted sum + sigmoid(G):
//   o_gated[r, i, h, d] = (sum_j w_hll[h, i, j] * V[r, j, h, d]) * sigmoid(G[r, i, h, d])
// Reads directly from vg[R, L, 2*H_m*D_m] (NO v_t or o_t transpose buffers!).
// Shares ONE s_w[H_m][64] tile across 8 MSA rows per CTA (8x w reuse!).
__global__ void __launch_bounds__(256) pwa_direct_weighted_sum_gate_kernel(
    const bf* __restrict__ w_hll,  // [H_m, L, w_stride]
    const bf* __restrict__ vg,     // [R, L, 2*H_m*D_m] (V then G)
    bf* __restrict__ o_gated,      // [R, L, H_m*D_m]
    uint32_t R, uint32_t L, uint32_t H_m, uint32_t D_m, uint32_t w_stride) {
  __shared__ bf s_w[kPwaV2MaxHm][64];  // <= 2 KiB

  const uint32_t i = blockIdx.x;
  const uint32_t r0 = blockIdx.y * 8u;
  if (i >= L || H_m == 0u || D_m == 0u) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t r = r0 + wid;
  const bool active_r = (r < R);
  const uint32_t HD = H_m * D_m;
  const uint64_t two_hd = static_cast<uint64_t>(HD) << 1;
  const uint32_t eff_ws = (w_stride >= L) ? w_stride : L;
  const uint64_t L2 = static_cast<uint64_t>(L) * eff_ws;
  const uint32_t tile_n = H_m << 6;
  const bool d_pow2 = (D_m & (D_m - 1u)) == 0u;
  const uint32_t d_shift = d_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int>(D_m)) - 1) : 0u;
  const bf* w_row_i = w_hll + static_cast<uint64_t>(i) * eff_ws;
  const uint64_t rl_base = static_cast<uint64_t>(r) * L;
  const bf* v_row_r = active_r ? (vg + rl_base * two_hd) : nullptr;

  // Each lane handles one hd slice at a time (HD <= 256 typical; loop handles any HD).
  for (uint32_t hd_base = 0u; hd_base < HD; hd_base += 32u) {
    const uint32_t hd = hd_base + lane;
    const bool active_hd = (hd < HD);
    // Avoid runtime 32-bit unsigned integer division (hd / D_m), which spills
    // 16 B on sm_120a ptxas when register pressure peaks around __syncthreads().
    uint32_t h = 0u;
    if (active_hd) {
      if (d_pow2) {
        h = hd >> d_shift;
      } else {
        uint32_t d_rem = hd;
#pragma unroll 1
        while (d_rem >= D_m && h + 1u < H_m) {
          d_rem -= D_m;
          ++h;
        }
      }
    }
    const bf* v_hd_base = (active_r && active_hd) ? (v_row_r + hd) : nullptr;
    const bf* s_wh = &s_w[h][0];
    float acc = 0.0f;

    for (uint32_t j0 = 0u; j0 < L; j0 += 64u) {
      const uint32_t nj = (L - j0 < 64u) ? (L - j0) : 64u;
      const bf* w_tile = w_row_i + j0;
      for (uint32_t idx = tid; idx < tile_n; idx += 256u) {
        const uint32_t hh = idx >> 6;
        const uint32_t jj = idx & 63u;
        s_w[hh][jj] = (jj < nj)
                          ? w_tile[static_cast<uint64_t>(hh) * L2 + jj]
                          : __float2bfloat16_rn(0.0f);
      }
      __syncthreads();

      if (v_hd_base != nullptr) {
        const bf* vp = v_hd_base + static_cast<uint64_t>(j0) * two_hd;
        if (nj == 64u) {
#pragma unroll 4
          for (uint32_t jj = 0u; jj < 64u; ++jj) {
            const float w = __bfloat162float(s_wh[jj]);
            const float vv = __bfloat162float(*vp);
            vp += two_hd;
            acc = fmaf(w, isfinite(vv) ? vv : 0.0f, acc);
          }
        } else {
          for (uint32_t jj = 0u; jj < nj; ++jj) {
            const float w = __bfloat162float(s_wh[jj]);
            const float vv = __bfloat162float(*vp);
            vp += two_hd;
            acc = fmaf(w, isfinite(vv) ? vv : 0.0f, acc);
          }
        }
      }
      __syncthreads();
    }

    if (v_hd_base != nullptr) {
      const uint64_t rl = rl_base + i;
      const float g = __bfloat162float(vg[rl * two_hd + HD + hd]);
      const float gf = isfinite(g) ? g : 0.0f;
      o_gated[rl * HD + hd] = __float2bfloat16_rn(acc * sigmoid_f32(gf));
    }
  }
}

}  // namespace

// ============================================================================
// Host Launchers (100% Capture-Safe, Overflow-Checked, Zero Allocations)
// ============================================================================

int32_t extra_msa_row_attn_fwd_launch(
    const ExtraMsaRowAttnParams& p,
    const void* m_in,
    const void* z_in,
    void* m_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* msa_mask_u8,
    void* scratch,
    uint64_t scratch_bytes,
    cudaStream_t stream) noexcept {
  if (!m_in || !z_in || !m_out || !p.w_z || !p.w_qkvg || !p.w_o || !scratch) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!extra_valid_eps(p.eps_m) || !extra_valid_eps(p.eps_z) ||
      !extra_valid_mask_bias(p.mask_bias)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  ExtraMsaRowPlan rp{};
  int32_t rc = extra_msa_plan_row(p.L, p.E, &rp);
  if (rc != AFM_PF_OK) return rc;
  if (scratch_bytes < rp.total_bytes) return AFM_PF_ERR_OOM;
  if ((reinterpret_cast<uintptr_t>(scratch) & 15ULL) != 0ULL) return AFM_PF_ERR_INVALID_ARG;

  const uint64_t m_bytes = static_cast<uint64_t>(p.E) * p.L * kExtraCm * 2ULL;
  // Exact in-place is safe ONLY when the entire L fits in a single query strip.
  if (!extra_valid_inout_span(m_in, m_out, m_bytes, rp.num_q_strips == 1u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* pair_bias = reinterpret_cast<bf*>(ws);
  ws += rp.pb_bytes;
  bf* kv_buf = reinterpret_cast<bf*>(ws);
  ws += rp.kv_bytes;
  bf* qg_buf = reinterpret_cast<bf*>(ws);

  for (uint32_t q0 = 0; q0 < p.L; q0 += rp.b_q) {
    const uint32_t nq = std::min<uint32_t>(rp.b_q, p.L - q0);
    const dim3 pb_grid((p.L + 7u) / 8u, nq);
    extra_msa_pair_bias_fwd_kernel<<<pb_grid, 256, 0, stream>>>(
        static_cast<const bf*>(z_in), p.ln_z_s, p.ln_z_b, static_cast<const bf*>(p.w_z),
        pair_bias, q0, nq, p.L, p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    for (uint32_t e0 = 0; e0 < p.E; e0 += rp.b_e) {
      const uint32_t ne = std::min<uint32_t>(rp.b_e, p.E - e0);
      const bf* m_src = static_cast<const bf*>(m_in) + static_cast<uint64_t>(e0) * p.L * kExtraCm;
      bf* m_dst = static_cast<bf*>(m_out) + static_cast<uint64_t>(e0) * p.L * kExtraCm;
      const uint64_t tok = static_cast<uint64_t>(ne) * p.L;
      const unsigned proj_grid = static_cast<unsigned>(
          std::min<uint64_t>(65535ULL, std::max<uint64_t>(1ULL, (tok + 7ULL) / 8ULL)));
      extra_msa_qkvg_fused_kernel<<<proj_grid, 256, 0, stream>>>(
          m_src, p.ln_m_s, p.ln_m_b, static_cast<const bf*>(p.w_qkvg),
          kv_buf, qg_buf, seq_mask_u8, msa_mask_u8,
          q0, nq, e0, ne, p.L, p.norm_m_kind, p.norm_m_scale, p.norm_m_offset, p.eps_m);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

      const dim3 attn_grid(
          (nq + kExtraRowCtaQ - 1u) / kExtraRowCtaQ,
          (ne + kExtraRowCtaRows - 1u) / kExtraRowCtaRows);
      extra_msa_row_attn_fwd_kernel<<<attn_grid, 256, 0, stream>>>(
          m_src, kv_buf, qg_buf, pair_bias, p.g_b, static_cast<const bf*>(p.w_o), p.b_o,
          m_dst, seq_mask_u8, msa_mask_u8, q0, nq, e0, ne, p.L, p.mask_bias);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  }
  return AFM_PF_OK;
}

int32_t extra_msa_col_global_attn_fwd_launch(
    const ExtraMsaColGlobalParams& p,
    const void* m_in,
    void* m_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* msa_mask_u8,
    cudaStream_t stream) noexcept {
  if (!m_in || !m_out || !p.w_q || !p.w_k || !p.w_v || !p.w_g || !p.w_o) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.L == 0u || p.L > kExtraMaxL || p.E == 0u || p.E > kExtraMaxE || p.shared_kv > 1u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!extra_valid_eps(p.eps_norm) || !extra_valid_eps(p.eps_q) ||
      !extra_valid_mask_bias(p.mask_bias)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t m_bytes = static_cast<uint64_t>(p.E) * p.L * kExtraCm * 2ULL;
  if (!extra_valid_inout_span(m_in, m_out, m_bytes, true)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  extra_msa_col_global_attn_fwd_kernel<<<p.L, 256, 0, stream>>>(
      static_cast<const bf*>(m_in), p.ln_s, p.ln_b,
      static_cast<const bf*>(p.w_q), static_cast<const bf*>(p.w_k),
      static_cast<const bf*>(p.w_v), static_cast<const bf*>(p.w_g),
      p.g_b, static_cast<const bf*>(p.w_o), p.b_o,
      static_cast<bf*>(m_out), seq_mask_u8, msa_mask_u8,
      p.E, p.L, p.shared_kv, p.norm_kind, p.has_scale, p.has_offset,
      p.eps_norm, p.eps_q, p.mask_bias);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t extra_msa_trans_fwd_launch(
    const ExtraMsaTransParams& p,
    const void* m_in,
    void* m_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* msa_mask_u8,
    cudaStream_t stream) noexcept {
  if (!m_in || !m_out || !p.w_1 || !p.w_2) return AFM_PF_ERR_INVALID_ARG;
  if (p.L == 0u || p.L > kExtraMaxL || p.E == 0u || p.E > kExtraMaxE ||
      !extra_valid_eps(p.eps_norm)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t m_bytes = static_cast<uint64_t>(p.E) * p.L * kExtraCm * 2ULL;
  if (!extra_valid_inout_span(m_in, m_out, m_bytes, true)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t total = static_cast<uint64_t>(p.E) * p.L;
  const unsigned grid = static_cast<unsigned>(
      std::min<uint64_t>(65535ULL, std::max<uint64_t>(1ULL, (total + 7ULL) / 8ULL)));
  extra_msa_trans_fwd_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const bf*>(m_in), p.ln_s, p.ln_b,
      static_cast<const bf*>(p.w_1), p.b_1,
      static_cast<const bf*>(p.w_2), p.b_2,
      static_cast<bf*>(m_out), seq_mask_u8, msa_mask_u8,
      p.E, p.L, p.norm_kind, p.has_scale, p.has_offset, p.eps_norm);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t extra_msa_opm_fwd_launch(
    const ExtraMsaOpmParams& p,
    const void* m_in,
    const void* z_in,
    void* z_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* msa_mask_u8,
    const float* seq_weights_f32,
    void* scratch,
    uint64_t scratch_bytes,
    cudaStream_t stream) noexcept {
  if (!m_in || !z_in || !z_out || !p.w_lr || !p.w_out || !scratch) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!extra_valid_eps(p.eps_norm) || !extra_valid_eps(p.eps_denom) ||
      p.bias_after_mean > 1u || p.use_bf16_denom > 1u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  ExtraMsaOpmPlan op{};
  int32_t rc = extra_msa_plan_opm(p.L, p.E, &op);
  if (rc != AFM_PF_OK) return rc;
  if (scratch_bytes < op.total_bytes) return AFM_PF_ERR_OOM;

  const uint64_t z_bytes = static_cast<uint64_t>(p.L) * p.L * kExtraCz * 2ULL;
  if (!extra_valid_inout_span(z_in, z_out, z_bytes, true)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* l_sub = reinterpret_cast<bf*>(ws);
  ws += op.l_sub_bytes;
  bf* r_sub = reinterpret_cast<bf*>(ws);
  ws += op.r_sub_bytes;
  float* p_acc = reinterpret_cast<float*>(ws);
  ws += op.p_acc_bytes;
  float* n_tile = reinterpret_cast<float*>(ws);

  const float eps_denom_eff =
      p.use_bf16_denom ? __bfloat162float(__float2bfloat16_rn(p.eps_denom)) : p.eps_denom;

  for (uint32_t i0 = 0; i0 < p.L; i0 += op.ni) {
    const uint32_t ni = std::min<uint32_t>(op.ni, p.L - i0);
    for (uint32_t j0 = 0; j0 < p.L; j0 += op.nj) {
      const uint32_t nj = std::min<uint32_t>(op.nj, p.L - j0);
      const unsigned n_pairs = static_cast<unsigned>(ni * nj);
      for (uint32_t e0 = 0; e0 < p.E; e0 += op.b_e) {
        const uint32_t ns = std::min<uint32_t>(op.b_e, p.E - e0);
        const uint8_t overwrite = (e0 == 0u) ? 1u : 0u;
        const unsigned proj_l_grid = static_cast<unsigned>(
            std::min<uint64_t>(65535ULL, std::max<uint64_t>(1ULL, (static_cast<uint64_t>(ns) * ni + 7ULL) / 8ULL)));
        const unsigned proj_r_grid = static_cast<unsigned>(
            std::min<uint64_t>(65535ULL, std::max<uint64_t>(1ULL, (static_cast<uint64_t>(ns) * nj + 7ULL) / 8ULL)));
        extra_msa_opm_project_tile_kernel<<<proj_l_grid, 256, 0, stream>>>(
            static_cast<const bf*>(m_in), p.ln_s, p.ln_b, static_cast<const bf*>(p.w_lr),
            p.b_l, p.b_r, seq_mask_u8, msa_mask_u8, seq_weights_f32,
            l_sub, i0, ni, e0, ns, p.L, 0u, p.norm_kind, p.has_scale, p.has_offset, p.eps_norm);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

        extra_msa_opm_project_tile_kernel<<<proj_r_grid, 256, 0, stream>>>(
            static_cast<const bf*>(m_in), p.ln_s, p.ln_b, static_cast<const bf*>(p.w_lr),
            p.b_l, p.b_r, seq_mask_u8, msa_mask_u8, seq_weights_f32,
            r_sub, j0, nj, e0, ns, p.L, 1u, p.norm_kind, p.has_scale, p.has_offset, p.eps_norm);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

        extra_msa_opm_denom_accum_kernel<<<grid_256_clamped(n_pairs), 256, 0, stream>>>(
            seq_mask_u8, msa_mask_u8, seq_weights_f32, n_tile,
            i0, j0, ni, nj, e0, ns, p.L, overwrite);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

        extra_msa_opm_accum_kernel<<<n_pairs, 256, 0, stream>>>(
            l_sub, r_sub, p_acc, ni, nj, ns, overwrite);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }

      extra_msa_opm_proj_epilogue_kernel<<<n_pairs, 256, 0, stream>>>(
          p_acc, n_tile, static_cast<const bf*>(p.w_out), p.b_out,
          static_cast<const bf*>(z_in), static_cast<bf*>(z_out),
          seq_mask_u8, i0, j0, ni, nj, p.L, eps_denom_eff, p.bias_after_mean);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  }
  return AFM_PF_OK;
}

int32_t extra_msa_populated_block_fwd_launch(
    const ExtraMsaBlockParams& blk,
    const void* m_in,
    const void* z_in,
    void* m_tmp,
    void* m_out,
    void* z_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* msa_mask_u8,
    const float* seq_weights_f32,
    void* scratch,
    uint64_t scratch_bytes,
    cudaStream_t stream) noexcept {
  if (!m_in || !z_in || !m_tmp || !m_out || !z_out || !scratch || blk.opm_first > 1u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint32_t L = blk.row_attn.L;
  const uint32_t E = blk.row_attn.E;
  if (blk.col_global.L != L || blk.col_global.E != E ||
      blk.trans.L != L || blk.trans.E != E ||
      blk.opm.L != L || blk.opm.E != E) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  ExtraMsaScratchLayout lay{};
  int32_t rc = extra_msa_populated_scratch_bytes(L, E, &lay);
  if (rc != AFM_PF_OK) return rc;
  if (scratch_bytes < lay.peak_bytes) return AFM_PF_ERR_OOM;

  const uint64_t m_bytes = static_cast<uint64_t>(E) * L * kExtraCm * 2ULL;
  if (extra_ranges_overlap(m_tmp, m_bytes, m_in, m_bytes) ||
      extra_ranges_overlap(m_tmp, m_bytes, m_out, m_bytes)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  const void* z_for_row = z_in;
  if (blk.opm_first) {
    rc = extra_msa_opm_fwd_launch(
        blk.opm, m_in, z_in, z_out, seq_mask_u8, msa_mask_u8, seq_weights_f32,
        scratch, scratch_bytes, stream);
    if (rc != AFM_PF_OK) return rc;
    z_for_row = z_out;
  }

  // RowAttn writes m_tmp (always disjoint from m_in -> safe even when L > b_q!).
  rc = extra_msa_row_attn_fwd_launch(
      blk.row_attn, m_in, z_for_row, m_tmp, seq_mask_u8, msa_mask_u8,
      scratch, scratch_bytes, stream);
  if (rc != AFM_PF_OK) return rc;

  rc = extra_msa_col_global_attn_fwd_launch(
      blk.col_global, m_tmp, m_tmp, seq_mask_u8, msa_mask_u8, stream);
  if (rc != AFM_PF_OK) return rc;

  rc = extra_msa_trans_fwd_launch(
      blk.trans, m_tmp, m_out, seq_mask_u8, msa_mask_u8, stream);
  if (rc != AFM_PF_OK) return rc;

  if (!blk.opm_first) {
    rc = extra_msa_opm_fwd_launch(
        blk.opm, m_out, z_in, z_out, seq_mask_u8, msa_mask_u8, seq_weights_f32,
        scratch, scratch_bytes, stream);
    if (rc != AFM_PF_OK) return rc;
  }
  return AFM_PF_OK;
}

int32_t pf_msa_pwa_fused_v2_launch(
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
  if (!m_in || !z_in || !m_out || !p.z_proj_w || !p.w_vg || !p.w_o || !scratch) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!extra_valid_eps(p.eps_m) || !extra_valid_eps(p.eps_z) ||
      !extra_valid_mask_bias(p.mask_bias)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  PfMsaPwaV2ScratchLayout lay{};
  int32_t rc = pf_msa_pwa_fused_v2_scratch_bytes(p, &lay);
  if (rc != AFM_PF_OK) return rc;
  if (scratch_bytes < lay.total_bytes) return AFM_PF_ERR_OOM;

  const uint64_t m_bytes = static_cast<uint64_t>(p.N_msa) * p.L * p.C_m * 2ULL;
  if (!extra_valid_inout_span(m_in, m_out, m_bytes, true)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  // Optional align-8 row padding for w_hll so odd L >= 16 (e.g. OpenDDE-v2 L=233)
  // takes the Tensor-Core weighted-sum kernel when caller scratch accommodates it cleanly.
  uint32_t w_stride = p.L;
  uint64_t w_alloc_bytes = lay.w_bytes;
  if ((p.L & 7u) != 0u && p.L >= 16u &&
      (p.D_m == 8u || p.D_m == 16u || p.D_m == 32u) && p.H_m <= kPwaV2MaxHm) {
    const uint32_t l_pad = pwa_align8(p.L);
    uint64_t w_pad_raw = 0ULL;
    if (extra_mul_u64(static_cast<uint64_t>(p.H_m) * p.L, static_cast<uint64_t>(l_pad) * 2ULL, &w_pad_raw) &&
        w_pad_raw <= UINT64_MAX - (AFM_PF_ALIGN - 1ULL)) {
      const uint64_t w_pad_a = extra_align256(w_pad_raw);
      const uint64_t tail_bytes = lay.mch_bytes + lay.vg_bytes + lay.o_gated_bytes;
      if (w_pad_a <= scratch_bytes && tail_bytes <= scratch_bytes - w_pad_a) {
        w_stride = l_pad;
        w_alloc_bytes = w_pad_a;
      }
    }
  }

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* w_hll = reinterpret_cast<bf*>(ws);
  ws += w_alloc_bytes;
  bf* m_ch = reinterpret_cast<bf*>(ws);
  ws += lay.mch_bytes;
  bf* vg = reinterpret_cast<bf*>(ws);
  ws += lay.vg_bytes;
  bf* o_gated = reinterpret_cast<bf*>(ws);

  // 1) Fused LN_z -> W_z -> row_softmax ONCE per block directly into w_hll[H_m, L, w_stride].
  //    Zero z_n[L, L, C_z] and zero b_llh[L, L, H_m] buffers!
  const bool z_aligned16 = pwa_ptr_aligned16(z_in);
  if (p.C_z <= kPwaV2LegacyMaxCz) {
    pwa_fused_ln_bias_softmax_kernel<kPwaV2MaxHm, kPwaV2LegacyMaxCz, false><<<p.L, 256, 0, stream>>>(
        static_cast<const bf*>(z_in), p.ln_z_s, p.ln_z_b, static_cast<const bf*>(p.z_proj_w),
        seq_mask_u8, pair_mask_2d, w_hll, p.L, p.C_z, p.H_m,
        p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z, p.mask_bias, w_stride);
  } else if (p.C_z == 512u && z_aligned16 && p.H_m <= 8u) {
    pwa_fused_ln_bias_softmax_kernel<8u, kPwaV2MaxCz, true><<<p.L, 256, 0, stream>>>(
        static_cast<const bf*>(z_in), p.ln_z_s, p.ln_z_b, static_cast<const bf*>(p.z_proj_w),
        seq_mask_u8, pair_mask_2d, w_hll, p.L, p.C_z, p.H_m,
        p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z, p.mask_bias, w_stride);
  } else if (p.C_z == 512u && z_aligned16) {
    pwa_fused_ln_bias_softmax_kernel<kPwaV2MaxHm, kPwaV2MaxCz, true><<<p.L, 256, 0, stream>>>(
        static_cast<const bf*>(z_in), p.ln_z_s, p.ln_z_b, static_cast<const bf*>(p.z_proj_w),
        seq_mask_u8, pair_mask_2d, w_hll, p.L, p.C_z, p.H_m,
        p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z, p.mask_bias, w_stride);
  } else if (p.H_m <= 8u) {
    pwa_fused_ln_bias_softmax_kernel<8u, kPwaV2MaxCz, false><<<p.L, 256, 0, stream>>>(
        static_cast<const bf*>(z_in), p.ln_z_s, p.ln_z_b, static_cast<const bf*>(p.z_proj_w),
        seq_mask_u8, pair_mask_2d, w_hll, p.L, p.C_z, p.H_m,
        p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z, p.mask_bias, w_stride);
  } else {
    pwa_fused_ln_bias_softmax_kernel<kPwaV2MaxHm, kPwaV2MaxCz, false><<<p.L, 256, 0, stream>>>(
        static_cast<const bf*>(z_in), p.ln_z_s, p.ln_z_b, static_cast<const bf*>(p.z_proj_w),
        seq_mask_u8, pair_mask_2d, w_hll, p.L, p.C_z, p.H_m,
        p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z, p.mask_bias, w_stride);
  }
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  // 2) Chunk over MSA rows: LN_m -> VG -> direct zero-transpose weighted sum + gate -> W_o + res.
  //    Zero v_t / o_t transpose buffers!
  const uint32_t HD = p.H_m * p.D_m;
  for (uint32_t r0 = 0; r0 < p.N_msa; r0 += lay.r_max) {
    const uint32_t R = std::min<uint32_t>(lay.r_max, p.N_msa - r0);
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

    const bool tc_common_ok =
        (p.H_m <= kPwaV2MaxHm) &&
        (p.L >= 16u) && ((w_stride & 7u) == 0u) && (w_stride >= p.L) &&
        (R >= 1u) && (p.L <= 4194240u) &&
        pwa_ptr_aligned16(w_hll) && pwa_ptr_aligned16(vg) && pwa_ptr_aligned16(o_gated);
    if (tc_common_ok && p.D_m == 8u) {
      const dim3 pwa_tc_grid((p.L + 63u) >> 6, p.H_m, (R + 15u) >> 4);
      pwa_tc_weighted_sum_gate_d8_d16_kernel<8u><<<pwa_tc_grid, 256, 0, stream>>>(
          w_hll, vg, o_gated, R, p.L, p.H_m, w_stride);
    } else if (tc_common_ok && p.D_m == 16u) {
      const dim3 pwa_tc_grid((p.L + 63u) >> 6, p.H_m, (R + 7u) >> 3);
      pwa_tc_weighted_sum_gate_d8_d16_kernel<16u><<<pwa_tc_grid, 256, 0, stream>>>(
          w_hll, vg, o_gated, R, p.L, p.H_m, w_stride);
    } else if (tc_common_ok && p.D_m == 32u) {
      const dim3 pwa_tc_grid((p.L + 63u) >> 6, p.H_m, (R + 7u) >> 3);
      pwa_tc_weighted_sum_gate_kernel<<<pwa_tc_grid, 256, 0, stream>>>(
          w_hll, vg, o_gated, R, p.L, p.H_m, w_stride);
    } else {
      const dim3 pwa_grid(p.L, (R + 7u) / 8u);
      pwa_direct_weighted_sum_gate_kernel<<<pwa_grid, 256, 0, stream>>>(
          w_hll, vg, o_gated, R, p.L, p.H_m, p.D_m, w_stride);
    }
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

#endif  // TC2_HAS_CUDA || __CUDACC__
