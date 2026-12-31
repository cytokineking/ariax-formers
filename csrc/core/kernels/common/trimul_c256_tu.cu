// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Standalone CUDA kernels for:
//   - TriMul Out (sum_k A_ikc B_jkc) and In (sum_k A_kic B_kjc, explicit SWAP_AB)
//     supporting ANY C_z, C_z_mid % 64 == 0 in [64, 512] (incl. asymmetric 384->256
//     for RFD4 and 256->128 for Protenix hidden_scale_up=False), bias-free/biased,
//     LN/RMSNorm/Identity, pair_mask_2d_u8 + seq_mask_u8, fused/separate raw packing:
//       * 32x64 SMEM-tiled bank-conflict-free coalesced gate+transpose with odd-L>=127
//         zero-padded np=L+1 contraction grid (kills Volta align1 fallback in cuBLASLt!)
//       * Dense LxLxL (or npxnpxnp) contraction strictly in cuBLASLt
//       * Fused [C_mid, np, np] -> [L, L, C_mid] transpose + FP32 CenterNorm/LN/RMSNorm
//         with SMEM-staged gamma/beta (NEVER float2 regs!) for all C_mid in 64..512
//       * Preloaded-residual/gate streaming BF16 output projection (BN=64, <=20 KiB SMEM)
//         with optional in-place E4M3+UE8M0 output gate t2 under COMP_HBM_STORAGE
//   - TriAttn Start (row, bias b[j,k,h]) and End (col, AF3 b[k,i,h] or OpenFold3
//     v0.4.5 preview-2 b[i,k,h]) supporting C_z % 64 == 0 in [64, 512], arbitrary
//     H_tri (4..16), D_tri in {16, 32, 64}:
//       * Fused ln_norm_heads_bias_kernel emitting x_n + head-major [H, L, align8(L)] bias
//       * Zero axis-01 HBM transposes on ending=1 (direct row_stride = L*HD access!)
//       * Tensor-Core (mma.sync.m16n8k16) double-buffered 16B cp.async Flash-TriAttn
//         across sm_80/86/89/90a/120a + Blackwell sm_120a D in {32, 64} specialization
//       * Fused b_g + sigmoid(G) epilogue + NaN-safe masking (all-masked row -> 0)
//   - v2-safe C_z=128 slab packers for Wave 14-15 TriMulSm80/Sm90 & TriAttnSm80/Sm90
//     honoring explicit swap_in_ab and nullable biases/LN offsets.

#include "trimul_c256.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "../../core/tc2_weight_layout.hpp"
#include "../sm120a/triattn_c256_sm120a.cuh"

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

__device__ __forceinline__ float bf16_round_f(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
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

__device__ __forceinline__ float bf16_lo(uint32_t u) {
  return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi(uint32_t u) {
  return __uint_as_float(u & 0xffff0000u);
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

__device__ __forceinline__ uint32_t tm_shfl_xor_u32(uint32_t v, int lane_mask) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t r = 0u;
  const uint32_t m = static_cast<uint32_t>(lane_mask);
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;\n"
               : "=r"(r) : "r"(v), "r"(m));
  return r;
#else
  (void)lane_mask;
  return v;
#endif
}

__device__ __forceinline__ uint32_t tm_byte_perm(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t r = 0u;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
#else
  uint32_t out = 0u;
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t s = (sel >> (i * 4u)) & 7u;
    const uint32_t src = (s < 4u) ? a : b;
    const uint32_t byte_v = (src >> ((s & 3u) * 8u)) & 0xffu;
    out |= byte_v << (i * 8u);
  }
  return out;
#endif
}

// Host-precomputed magic-multiplier unsigned division (eliminates 64-bit idiv in hot loops).
struct TmFastDiv {
  uint32_t d = 1u;
  uint32_t mult = 0u;
  uint32_t shift = 0u;

  static inline TmFastDiv make(uint32_t u) noexcept {
    if (u <= 1u) return {1u, 0u, 0u};
    if ((u & (u - 1u)) == 0u) {
      uint32_t sh = 0u;
      while ((1u << sh) < u) ++sh;
      return {u, 0u, sh};
    }
    const uint64_t nc = (1ULL << 30) - 1ULL;
    for (uint64_t p = 32ULL; p < 64ULL; ++p) {
      const uint64_t rem = ((1ULL << p) - 1ULL) % u;
      const uint64_t err = u - 1ULL - rem;
      if ((1ULL << p) > nc * err) {
        const uint64_t m = ((1ULL << p) + err) / u;
        if (m < (1ULL << 32)) {
          return {u, static_cast<uint32_t>(m), static_cast<uint32_t>(p - 32ULL)};
        }
      }
    }
    return {u, 1u, 0u};
  }

  __device__ __forceinline__ uint32_t div_u(uint32_t ux, uint32_t& rem) const noexcept {
#if defined(__CUDA_ARCH__)
    uint32_t q;
    if (mult == 0u) {
      q = ux >> shift;
      rem = ux & (d - 1u);
    } else if (mult == 1u) {
      q = ux / d;
      rem = ux - q * d;
    } else {
      q = __umulhi(ux, mult) >> shift;
      rem = ux - q * d;
    }
    return q;
#else
    const uint32_t q = ux / d;
    rem = ux - q * d;
    return q;
#endif
  }
};

__device__ __forceinline__ uint32_t f32_to_u32_bits(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

__device__ __forceinline__ float u32_to_f32_bits(uint32_t u) {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// IEEE-exact E4M3FN <-> FP32 & UE8M0 block-32 scale helpers (zero extra headers, all archs).
__device__ __forceinline__ uint8_t e4m3_encode_f32(float x) {
  const uint32_t bits = f32_to_u32_bits(x);
  const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
  float ax = fabsf(x);
  if (!(ax > 0.0f)) return sign;
  if (ax > 448.0f) ax = 448.0f;
  if (ax < 0.015625f) {
    int m = static_cast<int>(rintf(ax * 512.0f));
    if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
    if (m <= 0) return sign;
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
  }
  const uint32_t abits = f32_to_u32_bits(ax);
  int exp = static_cast<int>((abits >> 23) & 0xffu) - 127;
  const uint32_t mant = abits & 0x7fffffu;
  uint32_t q = mant >> 20;
  const uint32_t rem = mant & 0xfffffu;
  if (rem > 0x80000u || (rem == 0x80000u && (q & 1u) != 0u)) ++q;
  if (q == 8u) {
    q = 0u;
    ++exp;
  }
  if (exp > 8) {
    exp = 8;
    q = 6u;
  }
  return static_cast<uint8_t>(sign | static_cast<uint8_t>(((exp + 7) << 3) | static_cast<int>(q)));
}

__device__ __forceinline__ float e4m3_decode_f32(uint8_t b) {
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0fu;
  const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
  const float sign = (b & 0x80u) ? -1.0f : 1.0f;
  if (e == 0u) return sign * static_cast<float>(m) * (1.0f / 512.0f);
  if (e == 15u && m == 7u) return 0.0f;
  const uint32_t u = ((static_cast<uint32_t>(b) & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
  return u32_to_f32_bits(u);
}

__device__ __forceinline__ uint8_t amax_to_ue8m0_dev(float amax, float& inv_scale) {
  if (!(amax > 1e-30f)) {
    inv_scale = 0.0f;
    return 127u;
  }
  const float need = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
  int exp_u = static_cast<int>((f32_to_u32_bits(need) + 0x007fffffu) >> 23);
  if (exp_u < 1) exp_u = 1;
  if (exp_u > 254) exp_u = 254;
  inv_scale = u32_to_f32_bits(static_cast<uint32_t>(254 - exp_u) << 23);
  return static_cast<uint8_t>(exp_u);
}

__device__ __forceinline__ float ue8m0_to_f32_dev(uint8_t exp_u8) {
  if (exp_u8 == 255u) return 0.0f;
  return u32_to_f32_bits(static_cast<uint32_t>(exp_u8) << 23);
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

__device__ __forceinline__ int v2_f1_channel(int s) {
  return (s & ~63) + 32 * ((s >> 5) & 1) + 8 * ((s >> 1) & 3) + 2 * ((s >> 3) & 3) + (s & 1);
}

// ============================================================================
// Coalesced SMEM-tiled TriMul kernels (eliminates 16x DRAM write amp)
// ============================================================================

// Compute a[c, i, j] = mask_ij * (p_buf[i, j, c] + bp[c]) * sigmoid(g_buf[i, j, c] + bg[c]).
// Coalesced 32x64 SMEM-tiled transpose [nr, L, C_mid] -> [C_mid, np, np] starting at row i0.
// When np > L (odd-L >= 127 -> np = L + 1), single coalesced 128B pass automatically zeroes
// right border column j == L and bottom border row i == L (pass nr_out = nr + 1 on last chunk!).
__global__ void __launch_bounds__(256) trimul_gate_transpose_tiled_kernel(
    const bf* __restrict__ p_llc,
    const bf* __restrict__ g_llc,
    const float* __restrict__ bp,
    const float* __restrict__ bg,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_cll,
    uint32_t i0, uint32_t nr, uint32_t L, uint32_t np_stride, uint32_t C_mid) {
  constexpr uint32_t TC = 32u;
  constexpr uint32_t TP = 64u;
  // Stride 66 BF16 (132B = 33 banks, gcd(33,32)=1) => 32 distinct 32-bit banks (0 bank conflicts).
  __shared__ bf s_tile[TC][TP + 2u];

  const uint32_t c0 = blockIdx.y * TC;
  const uint64_t p0 = static_cast<uint64_t>(blockIdx.x) * TP;
  const uint32_t nr_out = (np_stride > L && i0 + nr == L) ? (nr + (np_stride - L)) : nr;
  const uint64_t np_elems = static_cast<uint64_t>(nr_out) * np_stride;
  const uint64_t plane2 = static_cast<uint64_t>(np_stride) * np_stride;
  const uint64_t g_ij0 = static_cast<uint64_t>(i0) * np_stride + p0;

  const uint32_t tx = threadIdx.x;  // 0..31
  const uint32_t ty = threadIdx.y;  // 0..7
  const uint32_t c = c0 + tx;
  const bool c_ok = (c < C_mid);
  const float bpv = (c_ok && bp) ? bp[c] : 0.0f;
  const float bgv = (c_ok && bg) ? bg[c] : 0.0f;

#pragma unroll
  for (uint32_t py = ty; py < TP; py += 8u) {
    const uint64_t local_p = p0 + py;
    bf out_v = __float2bfloat16_rn(0.0f);
    if (c_ok && local_p < np_elems) {
      const uint32_t li = static_cast<uint32_t>(local_p / np_stride);
      const uint32_t j = static_cast<uint32_t>(local_p - static_cast<uint64_t>(li) * np_stride);
      const uint32_t i = i0 + li;
      if (i < L && j < L) {
        const uint64_t ij = static_cast<uint64_t>(i) * L + j;
        const bool valid = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
                           (!pair_mask_2d || pair_mask_2d[ij] != 0u);
        if (valid) {
          const uint64_t idx = (static_cast<uint64_t>(li) * L + j) * C_mid + c;
          const float pv = __bfloat162float(p_llc[idx]) + bpv;
          const float gv = sigmoid_f32(__bfloat162float(g_llc[idx]) + bgv);
          out_v = __float2bfloat16_rn(pv * gv);
        }
      }
    }
    s_tile[tx][py] = out_v;
  }
  __syncthreads();

  // Coalesced 128B write: 32 threads x 2 halves along contiguous ij (incl. zero-pad borders!).
#pragma unroll
  for (uint32_t c_loc = ty; c_loc < TC; c_loc += 8u) {
    const uint32_t cw = c0 + c_loc;
    if (cw < C_mid) {
      bf* dst_row = out_cll + static_cast<uint64_t>(cw) * plane2 + g_ij0;
      if (p0 + tx < np_elems) dst_row[tx] = s_tile[c_loc][tx];
      if (p0 + 32u + tx < np_elems) dst_row[32u + tx] = s_tile[c_loc][32u + tx];
    }
  }
}

// Fused 4-way TriMul gate+transpose reading packed [nr, L, 4*C_mid] = [lp, lg, rp, rg]
// and emitting BOTH A[C_mid, np, np] and B[C_mid, np, np] in a single kernel launch.
// Eliminates 1 extra kernel launch and 1 extra x_n pass per TriMul sublayer.
// SMEM: 2 * 32 * 66 * 2 B = 8,448 B (0 bank conflicts, 0 B spills).
__global__ void __launch_bounds__(256) trimul_gate_transpose_packed4_kernel(
    const bf* __restrict__ proj4_llc,
    const float* __restrict__ b_lp,
    const float* __restrict__ b_lg,
    const float* __restrict__ b_rp,
    const float* __restrict__ b_rg,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_a_cll,
    bf* __restrict__ out_b_cll,
    uint32_t i0, uint32_t nr, uint32_t L, uint32_t np_stride, uint32_t C_mid) {
  constexpr uint32_t TC = 32u;
  constexpr uint32_t TP = 64u;
  // Stride 66 BF16 (132B = 33 banks, gcd(33,32)=1) => 0 bank conflicts on transpose.
  __shared__ bf s_a[TC][TP + 2u];
  __shared__ bf s_b[TC][TP + 2u];

  const uint32_t c0 = blockIdx.y * TC;
  const uint64_t p0 = static_cast<uint64_t>(blockIdx.x) * TP;
  const uint32_t nr_out = (np_stride > L && i0 + nr == L) ? (nr + (np_stride - L)) : nr;
  const uint64_t np_elems = static_cast<uint64_t>(nr_out) * np_stride;
  const uint64_t plane2 = static_cast<uint64_t>(np_stride) * np_stride;
  const uint64_t g_ij0 = static_cast<uint64_t>(i0) * np_stride + p0;
  const uint64_t row_stride4 = 4ULL * static_cast<uint64_t>(C_mid);

  const uint32_t tx = threadIdx.x;  // 0..31
  const uint32_t ty = threadIdx.y;  // 0..7
  const uint32_t c = c0 + tx;
  const bool c_ok = (c < C_mid);
  const float blpv = (c_ok && b_lp) ? b_lp[c] : 0.0f;
  const float blgv = (c_ok && b_lg) ? b_lg[c] : 0.0f;
  const float brpv = (c_ok && b_rp) ? b_rp[c] : 0.0f;
  const float brgv = (c_ok && b_rg) ? b_rg[c] : 0.0f;

#pragma unroll
  for (uint32_t py = ty; py < TP; py += 8u) {
    const uint64_t local_p = p0 + py;
    bf out_a = __float2bfloat16_rn(0.0f);
    bf out_b = __float2bfloat16_rn(0.0f);
    if (c_ok && local_p < np_elems) {
      const uint32_t li = static_cast<uint32_t>(local_p / np_stride);
      const uint32_t j = static_cast<uint32_t>(local_p - static_cast<uint64_t>(li) * np_stride);
      const uint32_t i = i0 + li;
      if (i < L && j < L) {
        const uint64_t ij = static_cast<uint64_t>(i) * L + j;
        const bool valid = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
                           (!pair_mask_2d || pair_mask_2d[ij] != 0u);
        if (valid) {
          const uint64_t idx = (static_cast<uint64_t>(li) * L + j) * row_stride4 + c;
          const float lp = __bfloat162float(proj4_llc[idx]) + blpv;
          const float lg = sigmoid_f32(__bfloat162float(proj4_llc[idx + C_mid]) + blgv);
          const float rp = __bfloat162float(proj4_llc[idx + 2ULL * C_mid]) + brpv;
          const float rg = sigmoid_f32(__bfloat162float(proj4_llc[idx + 3ULL * C_mid]) + brgv);
          out_a = __float2bfloat16_rn(lp * lg);
          out_b = __float2bfloat16_rn(rp * rg);
        }
      }
    }
    s_a[tx][py] = out_a;
    s_b[tx][py] = out_b;
  }
  __syncthreads();

#pragma unroll
  for (uint32_t c_loc = ty; c_loc < TC; c_loc += 8u) {
    const uint32_t cw = c0 + c_loc;
    if (cw < C_mid) {
      const uint64_t ch_off = static_cast<uint64_t>(cw) * plane2 + g_ij0;
      bf* dst_a = out_a_cll + ch_off;
      bf* dst_b = out_b_cll + ch_off;
      if (p0 + tx < np_elems) {
        dst_a[tx] = s_a[c_loc][tx];
        dst_b[tx] = s_b[c_loc][tx];
      }
      if (p0 + 32u + tx < np_elems) {
        dst_a[32u + tx] = s_a[c_loc][32u + tx];
        dst_b[32u + tx] = s_b[c_loc][32u + tx];
      }
    }
  }
}

// Vectorized 16B (uint4) 32x64 gate+transpose [nr, L, C_mid] -> [C_mid, np, np].
//   - Load: c_u4 = tid & 3 (64B = 2 exact 32B sectors/row), p_loc = tid >> 2 (0..63).
//   - Transpose: 1-step shfl_xor(4) + byte_perm -> 0-bank-conflict st.shared.u32
//     with XOR swizzle p_u4_swz = p_u4 ^ ((c_u4 << 1) | is_odd_p) (4,096 B SMEM).
//   - Store: VEC_STORE=true ((np_stride & 7)==0, incl. odd-L>=127 np=L+1!) emits
//     0-bank-conflict ld.shared.v4.u32 -> 128B full-cache-line uint4 global stores.
//   - Zero 64-bit integer divisions (uses TmFastDiv).
template <bool VEC_STORE>
__global__ void __launch_bounds__(256) trimul_gate_transpose_tiled_vec_kernel(
    const bf* __restrict__ p_llc,
    const bf* __restrict__ g_llc,
    const float* __restrict__ bp,
    const float* __restrict__ bg,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_cll,
    uint32_t i0, uint32_t nr, uint32_t L, uint32_t np_stride, uint32_t C_mid,
    TmFastDiv fd_np) {
  constexpr uint32_t TC = 32u;
  constexpr uint32_t TP = 64u;
  __shared__ __align__(16) uint32_t s_a_u32[TC * (TP >> 1)];  // 4,096 B

  const uint32_t tid = threadIdx.x;  // 0..255
  const uint32_t c0_tile = blockIdx.y * TC;
  const uint64_t p0 = static_cast<uint64_t>(blockIdx.x) * TP;
  const uint32_t nr_out = (np_stride > L && i0 + nr == L) ? (nr + (np_stride - L)) : nr;
  const uint64_t np_elems = static_cast<uint64_t>(nr_out) * np_stride;
  const uint64_t plane2 = static_cast<uint64_t>(np_stride) * np_stride;
  const uint64_t g_ij0 = static_cast<uint64_t>(i0) * np_stride + p0;
  const uint32_t cm_u4 = C_mid >> 3;

  const uint32_t c_u4 = tid & 3u;
  const uint32_t p_loc = tid >> 2;  // 0..63
  const uint32_t c0 = c0_tile + (c_u4 << 3);
  const bool c_ok = (c0 < C_mid);
  const uint64_t local_p = p0 + p_loc;

  uint32_t a_w[4] = {0u, 0u, 0u, 0u};
  if (c_ok && local_p < np_elems) {
    uint32_t j = 0u;
    const uint32_t li = fd_np.div_u(static_cast<uint32_t>(local_p), j);
    const uint32_t i = i0 + li;
    if (i < L && j < L) {
      const uint64_t ij = static_cast<uint64_t>(i) * L + j;
      const bool valid = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
                         (!pair_mask_2d || pair_mask_2d[ij] != 0u);
      if (valid) {
        const uint64_t u4_idx = (static_cast<uint64_t>(li) * L + j) * cm_u4 + (c0 >> 3);
        const uint4 pv = reinterpret_cast<const uint4*>(p_llc)[u4_idx];
        const uint4 gv = reinterpret_cast<const uint4*>(g_llc)[u4_idx];
        const uint32_t pu[4] = {pv.x, pv.y, pv.z, pv.w};
        const uint32_t gu[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const float bp0 = bp ? bp[c0 + w * 2 + 0] : 0.0f;
          const float bp1 = bp ? bp[c0 + w * 2 + 1] : 0.0f;
          const float bg0 = bg ? bg[c0 + w * 2 + 0] : 0.0f;
          const float bg1 = bg ? bg[c0 + w * 2 + 1] : 0.0f;
          a_w[w] = pack_bf16x2(
              (bf16_lo(pu[w]) + bp0) * sigmoid_f32(bf16_lo(gu[w]) + bg0),
              (bf16_hi(pu[w]) + bp1) * sigmoid_f32(bf16_hi(gu[w]) + bg1));
        }
      }
    }
  }

  // Uniform warp shuffle transpose: pair (p_even, p_odd) at same c_u4 via tid ^ 4.
  const uint32_t p_u4 = p_loc >> 3;
  const uint32_t p_sub = p_loc & 7u;
  const uint32_t p_pair = p_sub >> 1;
  const uint32_t is_odd_p = p_sub & 1u;
  const uint32_t c_swz = (c_u4 << 1) | is_odd_p;
  const uint32_t p_u4_swz = p_u4 ^ c_swz;
  const uint32_t sm_col = (p_u4_swz << 2) + p_pair;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t partner = tm_shfl_xor_u32(a_w[w], 4);
    const uint32_t packed = is_odd_p ? tm_byte_perm(partner, a_w[w], 0x7632u)
                                     : tm_byte_perm(a_w[w], partner, 0x5410u);
    const uint32_t c_row = (c_u4 << 3) + static_cast<uint32_t>(w * 2) + is_odd_p;
    s_a_u32[c_row * 32u + sm_col] = packed;
  }
  __syncthreads();

  if constexpr (VEC_STORE) {
    const uint32_t wp_u4 = tid & 7u;
    const uint32_t c_loc = tid >> 3;  // 0..31
    const uint32_t cw = c0_tile + c_loc;
    if (cw < C_mid && (p0 + (wp_u4 << 3)) < np_elems) {
      const uint32_t wc_swz = ((c_loc >> 3) << 1) | (c_loc & 1u);
      const uint32_t wp_swz = wp_u4 ^ wc_swz;
      const uint4 ov = *reinterpret_cast<const uint4*>(&s_a_u32[c_loc * 32u + (wp_swz << 2)]);
      *reinterpret_cast<uint4*>(out_cll + static_cast<uint64_t>(cw) * plane2 + g_ij0 + (wp_u4 << 3)) = ov;
    }
  } else {
    const uint32_t tx = tid & 31u;
    const uint32_t ty = tid >> 5;
    const uint32_t ps0 = tx;
    const uint32_t ps1 = 32u + tx;
#pragma unroll
    for (uint32_t c_loc = ty; c_loc < TC; c_loc += 8u) {
      const uint32_t cw = c0_tile + c_loc;
      if (cw < C_mid) {
        const uint32_t wc_swz = ((c_loc >> 3) << 1) | (c_loc & 1u);
        const bf* sa_row = reinterpret_cast<const bf*>(s_a_u32 + c_loc * 32u);
        bf* dst_row = out_cll + static_cast<uint64_t>(cw) * plane2 + g_ij0;
        if (p0 + ps0 < np_elems) {
          dst_row[ps0] = sa_row[(((ps0 >> 3) ^ wc_swz) << 3) + (ps0 & 7u)];
        }
        if (p0 + ps1 < np_elems) {
          dst_row[ps1] = sa_row[(((ps1 >> 3) ^ wc_swz) << 3) + (ps1 & 7u)];
        }
      }
    }
  }
}

// Vectorized 16B (uint4) fused 4-way TriMul gate+transpose reading packed [nr, L, 4*C_mid]
// and emitting BOTH A[C_mid, np, np] and B[C_mid, np, np] with 0-bank-conflict SMEM transpose
// and 128B full-cache-line uint4 stores (VEC_STORE=true when (np_stride & 7) == 0).
// SMEM: 2 * 32 * 32 * 4 B = 8,192 B (smaller than scalar 8,448 B, 0 bank conflicts, 0 B spills).
template <bool VEC_STORE>
__global__ void __launch_bounds__(256) trimul_gate_transpose_packed4_vec_kernel(
    const bf* __restrict__ proj4_llc,
    const float* __restrict__ b_lp,
    const float* __restrict__ b_lg,
    const float* __restrict__ b_rp,
    const float* __restrict__ b_rg,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_a_cll,
    bf* __restrict__ out_b_cll,
    uint32_t i0, uint32_t nr, uint32_t L, uint32_t np_stride, uint32_t C_mid,
    TmFastDiv fd_np) {
  constexpr uint32_t TC = 32u;
  constexpr uint32_t TP = 64u;
  __shared__ __align__(16) uint32_t s_a_u32[TC * (TP >> 1)];  // 4,096 B
  __shared__ __align__(16) uint32_t s_b_u32[TC * (TP >> 1)];  // 4,096 B

  const uint32_t tid = threadIdx.x;  // 0..255
  const uint32_t c0_tile = blockIdx.y * TC;
  const uint64_t p0 = static_cast<uint64_t>(blockIdx.x) * TP;
  const uint32_t nr_out = (np_stride > L && i0 + nr == L) ? (nr + (np_stride - L)) : nr;
  const uint64_t np_elems = static_cast<uint64_t>(nr_out) * np_stride;
  const uint64_t plane2 = static_cast<uint64_t>(np_stride) * np_stride;
  const uint64_t g_ij0 = static_cast<uint64_t>(i0) * np_stride + p0;
  const uint32_t cm_u4 = C_mid >> 3;
  const uint64_t row_stride4_u4 = 4ULL * static_cast<uint64_t>(cm_u4);

  const uint32_t c_u4 = tid & 3u;
  const uint32_t p_loc = tid >> 2;  // 0..63
  const uint32_t c0 = c0_tile + (c_u4 << 3);
  const bool c_ok = (c0 < C_mid);
  const uint64_t local_p = p0 + p_loc;

  uint32_t a_w[4] = {0u, 0u, 0u, 0u};
  uint32_t b_w[4] = {0u, 0u, 0u, 0u};
  if (c_ok && local_p < np_elems) {
    uint32_t j = 0u;
    const uint32_t li = fd_np.div_u(static_cast<uint32_t>(local_p), j);
    const uint32_t i = i0 + li;
    if (i < L && j < L) {
      const uint64_t ij = static_cast<uint64_t>(i) * L + j;
      const bool valid = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
                         (!pair_mask_2d || pair_mask_2d[ij] != 0u);
      if (valid) {
        const uint4* src4 = reinterpret_cast<const uint4*>(proj4_llc) +
                            (static_cast<uint64_t>(li) * L + j) * row_stride4_u4 + (c0 >> 3);
        const uint4 lp_v = src4[0];
        const uint4 lg_v = src4[cm_u4];
        const uint4 rp_v = src4[2u * cm_u4];
        const uint4 rg_v = src4[3u * cm_u4];
        const uint32_t lpu[4] = {lp_v.x, lp_v.y, lp_v.z, lp_v.w};
        const uint32_t lgu[4] = {lg_v.x, lg_v.y, lg_v.z, lg_v.w};
        const uint32_t rpu[4] = {rp_v.x, rp_v.y, rp_v.z, rp_v.w};
        const uint32_t rgu[4] = {rg_v.x, rg_v.y, rg_v.z, rg_v.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const float blp0 = b_lp ? b_lp[c0 + w * 2 + 0] : 0.0f;
          const float blp1 = b_lp ? b_lp[c0 + w * 2 + 1] : 0.0f;
          const float blg0 = b_lg ? b_lg[c0 + w * 2 + 0] : 0.0f;
          const float blg1 = b_lg ? b_lg[c0 + w * 2 + 1] : 0.0f;
          const float brp0 = b_rp ? b_rp[c0 + w * 2 + 0] : 0.0f;
          const float brp1 = b_rp ? b_rp[c0 + w * 2 + 1] : 0.0f;
          const float brg0 = b_rg ? b_rg[c0 + w * 2 + 0] : 0.0f;
          const float brg1 = b_rg ? b_rg[c0 + w * 2 + 1] : 0.0f;
          a_w[w] = pack_bf16x2(
              (bf16_lo(lpu[w]) + blp0) * sigmoid_f32(bf16_lo(lgu[w]) + blg0),
              (bf16_hi(lpu[w]) + blp1) * sigmoid_f32(bf16_hi(lgu[w]) + blg1));
          b_w[w] = pack_bf16x2(
              (bf16_lo(rpu[w]) + brp0) * sigmoid_f32(bf16_lo(rgu[w]) + brg0),
              (bf16_hi(rpu[w]) + brp1) * sigmoid_f32(bf16_hi(rgu[w]) + brg1));
        }
      }
    }
  }

  // Uniform warp shuffle transpose: pair (p_even, p_odd) at same c_u4 via tid ^ 4.
  const uint32_t p_u4 = p_loc >> 3;
  const uint32_t p_sub = p_loc & 7u;
  const uint32_t p_pair = p_sub >> 1;
  const uint32_t is_odd_p = p_sub & 1u;
  const uint32_t c_swz = (c_u4 << 1) | is_odd_p;
  const uint32_t p_u4_swz = p_u4 ^ c_swz;
  const uint32_t sm_col = (p_u4_swz << 2) + p_pair;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t c_row = (c_u4 << 3) + static_cast<uint32_t>(w * 2) + is_odd_p;
    const uint32_t pa = tm_shfl_xor_u32(a_w[w], 4);
    const uint32_t pb = tm_shfl_xor_u32(b_w[w], 4);
    s_a_u32[c_row * 32u + sm_col] = is_odd_p ? tm_byte_perm(pa, a_w[w], 0x7632u)
                                             : tm_byte_perm(a_w[w], pa, 0x5410u);
    s_b_u32[c_row * 32u + sm_col] = is_odd_p ? tm_byte_perm(pb, b_w[w], 0x7632u)
                                             : tm_byte_perm(b_w[w], pb, 0x5410u);
  }
  __syncthreads();

  if constexpr (VEC_STORE) {
    const uint32_t wp_u4 = tid & 7u;
    const uint32_t c_loc = tid >> 3;  // 0..31
    const uint32_t cw = c0_tile + c_loc;
    if (cw < C_mid && (p0 + (wp_u4 << 3)) < np_elems) {
      const uint32_t wc_swz = ((c_loc >> 3) << 1) | (c_loc & 1u);
      const uint32_t wp_swz = wp_u4 ^ wc_swz;
      const uint32_t s_off = c_loc * 32u + (wp_swz << 2);
      const uint64_t ch_off = static_cast<uint64_t>(cw) * plane2 + g_ij0 + (wp_u4 << 3);
      *reinterpret_cast<uint4*>(out_a_cll + ch_off) = *reinterpret_cast<const uint4*>(&s_a_u32[s_off]);
      *reinterpret_cast<uint4*>(out_b_cll + ch_off) = *reinterpret_cast<const uint4*>(&s_b_u32[s_off]);
    }
  } else {
    const uint32_t tx = tid & 31u;
    const uint32_t ty = tid >> 5;
    const uint32_t ps0 = tx;
    const uint32_t ps1 = 32u + tx;
#pragma unroll
    for (uint32_t c_loc = ty; c_loc < TC; c_loc += 8u) {
      const uint32_t cw = c0_tile + c_loc;
      if (cw < C_mid) {
        const uint32_t wc_swz = ((c_loc >> 3) << 1) | (c_loc & 1u);
        const bf* sa_row = reinterpret_cast<const bf*>(s_a_u32 + c_loc * 32u);
        const bf* sb_row = reinterpret_cast<const bf*>(s_b_u32 + c_loc * 32u);
        const uint64_t ch_off = static_cast<uint64_t>(cw) * plane2 + g_ij0;
        if (p0 + ps0 < np_elems) {
          const uint32_t sm_idx = (((ps0 >> 3) ^ wc_swz) << 3) + (ps0 & 7u);
          out_a_cll[ch_off + ps0] = sa_row[sm_idx];
          out_b_cll[ch_off + ps0] = sb_row[sm_idx];
        }
        if (p0 + ps1 < np_elems) {
          const uint32_t sm_idx = (((ps1 >> 3) ^ wc_swz) << 3) + (ps1 & 7u);
          out_a_cll[ch_off + ps1] = sa_row[sm_idx];
          out_b_cll[ch_off + ps1] = sb_row[sm_idx];
        }
      }
    }
  }
}

// Coalesced [C_mid, np, np] -> [C_mid, L, L] unpad copy when saving T_cll under odd-L padding.
__global__ void __launch_bounds__(256) trimul_unpad_cll_to_saved_kernel(
    const bf* __restrict__ src_cll,
    bf* __restrict__ dst_cll,
    uint32_t L,
    uint32_t np_stride,
    uint32_t c_cnt) {
  const uint32_t j = blockIdx.x * 32u + threadIdx.x;
  const uint32_t i = blockIdx.y * 8u + threadIdx.y;
  if (j >= L || i >= L) return;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t np2 = static_cast<uint64_t>(np_stride) * np_stride;
  const uint64_t src_ij = static_cast<uint64_t>(i) * np_stride + j;
  const uint64_t dst_ij = static_cast<uint64_t>(i) * L + j;
  for (uint32_t c = blockIdx.z; c < c_cnt; c += gridDim.z) {
    dst_cll[static_cast<uint64_t>(c) * L2 + dst_ij] =
        src_cll[static_cast<uint64_t>(c) * np2 + src_ij];
  }
}

// Shared helper: 0-bank-conflict XOR-swizzled [TP=32, C_MID] SMEM read (single SMEM pass,
// register-cached uint4) + exact two-pass (x - mean)^2 FP32 LN/RMSNorm/Identity + 16B uint4 store.
// Preserves SMEM-staged gamma/beta (sG[c0 + k], sB[c0 + k], zero float2 regs!).
template <uint32_t C_MID>
__device__ __forceinline__ void trimul_norm_from_swz_tile(
    const uint32_t* __restrict__ s_tile_u32,
    const float* __restrict__ sG,
    const float* __restrict__ sB,
    bf* __restrict__ dst_llc,
    uint64_t row_base,
    uint32_t row_valid_limit,
    uint8_t norm_kind,
    float eps) {
  constexpr uint32_t TP = 32u;
  constexpr uint32_t kVecs = C_MID / 8u;
  constexpr uint32_t kRowU32 = C_MID >> 1;
  constexpr uint32_t kLanes = (C_MID == 64u) ? 8u : ((C_MID == 128u) ? 16u : 32u);
  constexpr uint32_t kRowsPerPass = 128u / kLanes;
  constexpr uint32_t kIters = (C_MID <= 256u) ? 1u : 2u;
  constexpr float kInvC = 1.0f / static_cast<float>(C_MID);

  const uint32_t tid = threadIdx.x;
  const uint32_t row_in_pass = tid / kLanes;
  const uint32_t lane_c = tid & (kLanes - 1u);

  for (uint32_t pass = 0u; pass < TP; pass += kRowsPerPass) {
    const uint32_t r = pass + row_in_pass;
    const bool valid = (r < row_valid_limit);
    const uint32_t swz_mask = (r >> 3) ^ ((r & 1u) << 2);
    const uint32_t* s_row = s_tile_u32 + r * kRowU32;

    uint4 raw[kIters];
    float sum = 0.0f;
    float sum_sq = 0.0f;
#pragma unroll
    for (uint32_t it = 0u; it < kIters; ++it) {
      const uint32_t v = it * kLanes + lane_c;
      if (valid && v < kVecs) {
        const uint4 rv = *reinterpret_cast<const uint4*>(&s_row[(v ^ swz_mask) << 2]);
        raw[it] = rv;
        if (norm_kind != AFM_PF_NORM_IDENTITY) {
          const uint32_t u[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float a = bf16_lo(u[p]);
            const float b = bf16_hi(u[p]);
            sum += a + b;
            sum_sq = fmaf(a, a, fmaf(b, b, sum_sq));
          }
        }
      } else {
        raw[it] = make_uint4(0u, 0u, 0u, 0u);
      }
    }

    // Separate reduction cleanly with float shuffles (exact two-pass variance for LN).
    float mean = 0.0f;
    float rstd = 1.0f;
    if (norm_kind == AFM_PF_NORM_LN) {
#if defined(__CUDA_ARCH__)
#pragma unroll
      for (int o = static_cast<int>(kLanes >> 1); o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
      }
#endif
      mean = sum * kInvC;
      float var_acc = 0.0f;
#pragma unroll
      for (uint32_t it = 0u; it < kIters; ++it) {
        const uint32_t v = it * kLanes + lane_c;
        if (valid && v < kVecs) {
          const uint32_t u[4] = {raw[it].x, raw[it].y, raw[it].z, raw[it].w};
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float d0 = bf16_lo(u[p]) - mean;
            const float d1 = bf16_hi(u[p]) - mean;
            var_acc = fmaf(d0, d0, fmaf(d1, d1, var_acc));
          }
        }
      }
#if defined(__CUDA_ARCH__)
#pragma unroll
      for (int o = static_cast<int>(kLanes >> 1); o > 0; o >>= 1) {
        var_acc += __shfl_xor_sync(0xffffffffu, var_acc, o);
      }
#endif
      rstd = rsqrtf(var_acc * kInvC + eps);
    } else if (norm_kind == AFM_PF_NORM_RMS) {
#if defined(__CUDA_ARCH__)
#pragma unroll
      for (int o = static_cast<int>(kLanes >> 1); o > 0; o >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
      }
#endif
      rstd = rsqrtf(sum_sq * kInvC + eps);
    }

    if (valid) {
      uint4* dst_row4 = reinterpret_cast<uint4*>(dst_llc + (row_base + r) * C_MID);
#pragma unroll
      for (uint32_t it = 0u; it < kIters; ++it) {
        const uint32_t v = it * kLanes + lane_c;
        if (v < kVecs) {
          uint4 out_v = raw[it];
          if (norm_kind != AFM_PF_NORM_IDENTITY) {
            const uint32_t c0 = v << 3;
            const uint32_t u[4] = {raw[it].x, raw[it].y, raw[it].z, raw[it].w};
            uint32_t ow[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              uint32_t k = static_cast<uint32_t>(p * 2);
              const float y0 = fmaf((bf16_lo(u[p]) - mean) * rstd, sG[c0 + k], sB[c0 + k]);
              ++k;
              const float y1 = fmaf((bf16_hi(u[p]) - mean) * rstd, sG[c0 + k], sB[c0 + k]);
              ow[p] = pack_bf16x2(y0, y1);
            }
            out_v = make_uint4(ow[0], ow[1], ow[2], ow[3]);
          }
          dst_row4[v] = out_v;
        }
      }
    }
  }
}

// Fused [C_mid, np, np] -> [L, L, C_mid] transpose + exact FP32 CenterNorm/LN/RMSNorm/Identity.
// Supports ANY C_MID % 64 == 0 in [64, 512]; stages gamma/beta strictly in SMEM (NEVER float2 regs!).
// Upgraded: 16B uint4 global loads + 0-bank-conflict XOR-swizzled [32, C_MID] SMEM transpose
// + single-SMEM-pass register-cached exact two-pass (x - mean)^2 LN + 16B uint4 stores.
// SMEM: 4.5 KiB (64) .. 36.0 KiB (512) <= 49,152 B (down from 38.9 KiB at C_MID=512!).
template <uint32_t C_MID>
__global__ void __launch_bounds__(128) trimul_transpose_cll_to_llc_norm_kernel(
    const bf* __restrict__ src_cll,
    bf* __restrict__ dst_llc,
    uint32_t L,
    uint32_t np_stride,
    uint8_t norm_kind,
    uint8_t has_scale,
    uint8_t has_offset,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float eps) {
  static_assert(C_MID >= 64u && C_MID <= 512u && (C_MID % 64u) == 0u,
                "C_MID must be a multiple of 64 in [64, 512]");
  constexpr uint32_t TP = 32u;
  constexpr uint32_t kRowU32 = C_MID >> 1;
  constexpr uint32_t kSmemBytes = TP * C_MID * 2u + 2u * C_MID * 4u;
  static_assert(kSmemBytes <= 49152u, "trimul_transpose_cll_to_llc_norm_kernel exceeds 48 KiB");

  __shared__ __align__(16) uint32_t s_tile_u32[TP * kRowU32];
  __shared__ float sG[C_MID];
  __shared__ float sB[C_MID];

  const uint32_t tid = threadIdx.x;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t np2 = static_cast<uint64_t>(np_stride) * np_stride;
  const uint64_t p0 = static_cast<uint64_t>(blockIdx.x) * TP;
  if (p0 >= L2) return;

  for (uint32_t c = tid; c < C_MID; c += 128u) {
    sG[c] = (has_scale && gamma) ? gamma[c] : 1.0f;
    sB[c] = (has_offset && beta && norm_kind == AFM_PF_NORM_LN) ? beta[c] : 0.0f;
  }

  const bool vec_load = (np_stride == L) && ((L2 & 7ULL) == 0ULL) &&
                        (p0 + TP <= L2) &&
                        ((reinterpret_cast<uintptr_t>(src_cll) & 15ULL) == 0ULL);
  if (vec_load) {
    // 100% coalesced 16B uint4 load along contiguous ij + 0-bank-conflict st.shared.u32!
    const uint32_t p_u4 = tid & 3u;
    const uint32_t c_loc = tid >> 2;  // 0..31
    for (uint32_t c = c_loc; c < C_MID; c += 32u) {
      const uint32_t c_u4 = c >> 3;
      const uint32_t c_sub = c & 7u;
      const uint32_t is_odd_c = c_sub & 1u;
      const uint32_t c_pair = c_sub >> 1;
      const uint32_t swz_mask = p_u4 ^ (is_odd_c << 2);
      const uint32_t sm_c = ((c_u4 ^ swz_mask) << 2) + c_pair;
      const uint4 sv = reinterpret_cast<const uint4*>(
          src_cll + static_cast<uint64_t>(c) * np2 + p0)[p_u4];
      const uint32_t w[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
      for (uint32_t kp = 0u; kp < 4u; ++kp) {
        const uint32_t partner = tm_shfl_xor_u32(w[kp], 4);
        const uint32_t packed = is_odd_c ? tm_byte_perm(partner, w[kp], 0x7632u)
                                         : tm_byte_perm(w[kp], partner, 0x5410u);
        const uint32_t r_out = (p_u4 << 3) + (kp << 1) + is_odd_c;
        s_tile_u32[r_out * kRowU32 + sm_c] = packed;
      }
    }
  } else {
    // Exact scalar fallback (tail tile or unaligned odd-L) into identical swizzled SMEM.
    bf* s_tile_bf = reinterpret_cast<bf*>(s_tile_u32);
    const uint32_t p_loc = tid & 31u;
    const uint32_t c_step = tid >> 5;  // 0..3
    const uint32_t swz_mask = (p_loc >> 3) ^ ((p_loc & 1u) << 2);
    const uint64_t ij_r = p0 + p_loc;
    const bool ij_ok = (ij_r < L2);
    uint64_t src_off = ij_r;
    if (ij_ok && np_stride != L) {
      const uint32_t ii = static_cast<uint32_t>(ij_r / L);
      const uint32_t jj = static_cast<uint32_t>(ij_r - static_cast<uint64_t>(ii) * L);
      src_off = static_cast<uint64_t>(ii) * np_stride + jj;
    }
    for (uint32_t c = c_step; c < C_MID; c += 4u) {
      const uint32_t c_swz = (((c >> 3) ^ swz_mask) << 3) + (c & 7u);
      s_tile_bf[p_loc * C_MID + c_swz] = ij_ok ? src_cll[static_cast<uint64_t>(c) * np2 + src_off]
                                               : __float2bfloat16_rn(0.0f);
    }
  }
  __syncthreads();

  const uint32_t row_limit = (p0 + TP <= L2) ? TP : static_cast<uint32_t>(L2 - p0);
  trimul_norm_from_swz_tile<C_MID>(
      s_tile_u32, sG, sB, dst_llc, p0, row_limit, norm_kind, eps);
}

// 2D-tiled fast path for padded odd-L (np_stride != L && (np_stride & 7)==0, e.g., L=335, np=336).
// Eliminates integer division and unlocks full 16B uint4 loads across every interior (i, j0) tile.
template <uint32_t C_MID>
__global__ void __launch_bounds__(128) trimul_transpose_cll_to_llc_norm_vec2d_kernel(
    const bf* __restrict__ src_cll,
    bf* __restrict__ dst_llc,
    uint32_t L,
    uint32_t np_stride,
    uint8_t norm_kind,
    uint8_t has_scale,
    uint8_t has_offset,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float eps) {
  static_assert(C_MID >= 64u && C_MID <= 512u && (C_MID % 64u) == 0u,
                "C_MID must be a multiple of 64 in [64, 512]");
  constexpr uint32_t TP = 32u;
  constexpr uint32_t kRowU32 = C_MID >> 1;
  constexpr uint32_t kSmemBytes = TP * C_MID * 2u + 2u * C_MID * 4u;
  static_assert(kSmemBytes <= 49152u, "trimul_transpose_cll_to_llc_norm_vec2d_kernel exceeds 48 KiB");

  __shared__ __align__(16) uint32_t s_tile_u32[TP * kRowU32];
  __shared__ float sG[C_MID];
  __shared__ float sB[C_MID];

  const uint32_t tid = threadIdx.x;
  const uint32_t i = blockIdx.y;
  const uint32_t j0 = blockIdx.x * TP;
  if (i >= L || j0 >= L) return;

  for (uint32_t c = tid; c < C_MID; c += 128u) {
    sG[c] = (has_scale && gamma) ? gamma[c] : 1.0f;
    sB[c] = (has_offset && beta && norm_kind == AFM_PF_NORM_LN) ? beta[c] : 0.0f;
  }

  const uint64_t np2 = static_cast<uint64_t>(np_stride) * np_stride;
  const uint64_t src_row_off = static_cast<uint64_t>(i) * np_stride + j0;
  if (j0 + TP <= L) {
    const uint32_t p_u4 = tid & 3u;
    const uint32_t c_loc = tid >> 2;
    for (uint32_t c = c_loc; c < C_MID; c += 32u) {
      const uint32_t c_u4 = c >> 3;
      const uint32_t c_sub = c & 7u;
      const uint32_t is_odd_c = c_sub & 1u;
      const uint32_t c_pair = c_sub >> 1;
      const uint32_t swz_mask = p_u4 ^ (is_odd_c << 2);
      const uint32_t sm_c = ((c_u4 ^ swz_mask) << 2) + c_pair;
      const uint4 sv = reinterpret_cast<const uint4*>(
          src_cll + static_cast<uint64_t>(c) * np2 + src_row_off)[p_u4];
      const uint32_t w[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
      for (uint32_t kp = 0u; kp < 4u; ++kp) {
        const uint32_t partner = tm_shfl_xor_u32(w[kp], 4);
        const uint32_t packed = is_odd_c ? tm_byte_perm(partner, w[kp], 0x7632u)
                                         : tm_byte_perm(w[kp], partner, 0x5410u);
        const uint32_t r_out = (p_u4 << 3) + (kp << 1) + is_odd_c;
        s_tile_u32[r_out * kRowU32 + sm_c] = packed;
      }
    }
  } else {
    bf* s_tile_bf = reinterpret_cast<bf*>(s_tile_u32);
    const uint32_t p_loc = tid & 31u;
    const uint32_t c_step = tid >> 5;
    const uint32_t swz_mask = (p_loc >> 3) ^ ((p_loc & 1u) << 2);
    const bool j_ok = (j0 + p_loc < L);
    for (uint32_t c = c_step; c < C_MID; c += 4u) {
      const uint32_t c_swz = (((c >> 3) ^ swz_mask) << 3) + (c & 7u);
      s_tile_bf[p_loc * C_MID + c_swz] = j_ok ? src_cll[static_cast<uint64_t>(c) * np2 + src_row_off + p_loc]
                                              : __float2bfloat16_rn(0.0f);
    }
  }
  __syncthreads();

  const uint32_t row_limit = (j0 + TP <= L) ? TP : (L - j0);
  trimul_norm_from_swz_tile<C_MID>(
      s_tile_u32, sG, sB, dst_llc, static_cast<uint64_t>(i) * L + j0, row_limit, norm_kind, eps);
}

// Coalesced SMEM-tiled fallback transpose [C_mid, L, L] -> [L, L, C_mid].
__global__ void __launch_bounds__(256) trimul_transpose_cll_to_llc_tiled_kernel(
    const bf* __restrict__ src_cll, bf* __restrict__ dst_llc, uint64_t L2, uint32_t C_mid) {
  constexpr uint32_t TC = 32u;
  constexpr uint32_t TP = 64u;
  __shared__ bf s_tile[TP][TC + 2u];

  const uint64_t p0 = static_cast<uint64_t>(blockIdx.x) * TP;
  const uint32_t c0 = blockIdx.y * TC;
  const uint32_t tx = threadIdx.x;  // 0..31
  const uint32_t ty = threadIdx.y;  // 0..7

#pragma unroll
  for (uint32_t c_loc = ty; c_loc < TC; c_loc += 8u) {
    const uint32_t c = c0 + c_loc;
    if (c < C_mid) {
      const bf* src_row = src_cll + static_cast<uint64_t>(c) * L2 + p0;
      s_tile[tx][c_loc] = (p0 + tx < L2) ? src_row[tx] : __float2bfloat16_rn(0.0f);
      s_tile[32u + tx][c_loc] = (p0 + 32u + tx < L2) ? src_row[32u + tx] : __float2bfloat16_rn(0.0f);
    }
  }
  __syncthreads();

  const uint32_t c_w = c0 + tx;
  if (c_w < C_mid) {
#pragma unroll
    for (uint32_t py = ty; py < TP; py += 8u) {
      const uint64_t ij = p0 + py;
      if (ij < L2) {
        dst_llc[ij * C_mid + c_w] = s_tile[py][tx];
      }
    }
  }
}

// Vectorized uint4 Outgoing/Incoming epilogue: z_out = z_in + sigmoid(g_out + b_og) * (p_out + b_op).
__global__ void __launch_bounds__(256) trimul_out_gate_res_vec_kernel(
    const bf* z_in, const bf* __restrict__ p_out, const bf* __restrict__ g_out,
    const float* __restrict__ b_op, const float* __restrict__ b_og,
    bf* z_out, uint64_t L2, uint32_t C_z) {
  const uint64_t vecs_per_row = C_z >> 3;
  const uint64_t total_vecs = L2 * vecs_per_row;
  const bool pow2 = ((vecs_per_row & (vecs_per_row - 1ULL)) == 0ULL);
  const uint64_t mask = vecs_per_row - 1ULL;
  const uint4* z4 = reinterpret_cast<const uint4*>(z_in);
  const uint4* p4 = reinterpret_cast<const uint4*>(p_out);
  const uint4* g4 = reinterpret_cast<const uint4*>(g_out);
  uint4* o4 = reinterpret_cast<uint4*>(z_out);

  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total_vecs; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c0 = static_cast<uint32_t>((pow2 ? (idx & mask) : (idx % vecs_per_row)) << 3);
    const uint4 zv = z4[idx];
    const uint4 pv = p4[idx];
    const uint4 gv = g4[idx];
    const float zf[8] = {bf16_lo(zv.x), bf16_hi(zv.x), bf16_lo(zv.y), bf16_hi(zv.y),
                         bf16_lo(zv.z), bf16_hi(zv.z), bf16_lo(zv.w), bf16_hi(zv.w)};
    const float pf[8] = {bf16_lo(pv.x), bf16_hi(pv.x), bf16_lo(pv.y), bf16_hi(pv.y),
                         bf16_lo(pv.z), bf16_hi(pv.z), bf16_lo(pv.w), bf16_hi(pv.w)};
    const float gf[8] = {bf16_lo(gv.x), bf16_hi(gv.x), bf16_lo(gv.y), bf16_hi(gv.y),
                         bf16_lo(gv.z), bf16_hi(gv.z), bf16_lo(gv.w), bf16_hi(gv.w)};
    float out[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float pval = pf[k] + (b_op ? b_op[c0 + k] : 0.0f);
      const float gval = sigmoid_f32(gf[k] + (b_og ? b_og[c0 + k] : 0.0f));
      out[k] = fmaf(pval, gval, zf[k]);
    }
    uint4 res;
    res.x = pack_bf16x2(out[0], out[1]);
    res.y = pack_bf16x2(out[2], out[3]);
    res.z = pack_bf16x2(out[4], out[5]);
    res.w = pack_bf16x2(out[6], out[7]);
    o4[idx] = res;
  }
}

// Scalar fallback epilogue.
__global__ void __launch_bounds__(256) trimul_out_gate_res_kernel(
    const bf* z_in, const bf* __restrict__ p_out, const bf* __restrict__ g_out,
    const float* __restrict__ b_op, const float* __restrict__ b_og,
    bf* z_out, uint64_t L2, uint32_t C_z) {
  const uint64_t total = L2 * C_z;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c = static_cast<uint32_t>(idx % C_z);
    const float pv = __bfloat162float(p_out[idx]) + (b_op ? b_op[c] : 0.0f);
    const float gv = sigmoid_f32(__bfloat162float(g_out[idx]) + (b_og ? b_og[c] : 0.0f));
    z_out[idx] = __float2bfloat16_rn(__bfloat162float(z_in[idx]) + pv * gv);
  }
}

// In-place post-sigmoid E4M3+UE8M0 output gate t2 packer (COMP_HBM_STORAGE, zero extra alloc!).
// Each 32-BF16 block occupies a disjoint 64-byte slot in t2:
//   slot[0..31] = E4M3FN(sigmoid(g + b_og) / scale), slot[32] = UE8M0 scale byte.
// 100% parallel race-free across all warps; quantizes strictly POST-sigmoid (preserving post-sigmoid quantization precision).
__global__ void __launch_bounds__(256) trimul_quant_gate_e4m3_inplace_kernel(
    uint8_t* __restrict__ t2_bytes,
    const float* __restrict__ b_og,
    uint64_t total_blocks,
    uint32_t blocks_per_row) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t blk = static_cast<uint64_t>(blockIdx.x) * 8ULL + wid;
  if (blk >= total_blocks) return;

  uint8_t* slot = t2_bytes + blk * 64ULL;
  const bf* src = reinterpret_cast<const bf*>(slot);
  const uint32_t c_grp = static_cast<uint32_t>(blk % blocks_per_row);
  const uint32_t c = c_grp * 32u + lane;
  const float sig = sigmoid_f32(__bfloat162float(src[lane]) + (b_og ? b_og[c] : 0.0f));
  // Warp max reduction using __shfl_xor_sync.
  float amax = fabsf(sig);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  }
  float inv_s = 0.0f;
  const uint8_t exp_u8 = amax_to_ue8m0_dev(amax, inv_s);
  const uint8_t q = e4m3_encode_f32(sig * inv_s);
  slot[lane] = q;
  if (lane == 0u) slot[32] = exp_u8;
}

// Streaming BF16 TriMul output projection + fused residual + gate epilogue:
//   z_out = z_in + (ctr_norm @ w_op^T + b_op) * gate
// Preloads residual z_in AND gate t2 (BF16 or in-place E4M3+UE8M0) via cp.async BEFORE
// chunk MMAs so latency is hidden behind the Tensor-Core loop; eliminates p_out HBM round-trip!
// Constant SMEM: 20,480 B (BF16) or 18,496 B (COMP_E4M3) for ALL C_z % 64 == 0 in [64, 512].
template <bool COMP_E4M3>
__global__ void __launch_bounds__(128, 3) trimul_out_proj_fused_kernel(
    const bf* __restrict__ ctr_norm,   // [L2, C_mid] BF16
    const bf* __restrict__ w_op,       // [C_z, C_mid] BF16
    const bf* z_in,                    // [L2, C_z] BF16 (alias-safe w/ z_out)
    const uint8_t* __restrict__ t2,    // [L2, C_z] BF16 or in-place 64B-slot E4M3+UE8M0
    const float* __restrict__ b_op,    // [C_z] FP32 (nullable)
    const float* __restrict__ b_og,    // [C_z] FP32 (nullable, used when !COMP_E4M3)
    bf* z_out,                         // [L2, C_z] BF16
    uint64_t L2, uint32_t C_z, uint32_t C_mid) {
  constexpr int BM = 32;
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int kBkU4 = BK / 8;  // 4
  constexpr int kBnU4 = BN / 8;  // 8

  __shared__ __align__(16) bf sA[2][BM][BK];     // 4,096 B
  __shared__ __align__(16) bf sW[2][BN][BK];     // 8,192 B
  __shared__ __align__(16) bf sRes[BM][BN];      // 4,096 B
  __shared__ __align__(16) uint8_t sGate[COMP_E4M3 ? (BM * BN) : (BM * BN * 2)];
  __shared__ uint8_t sGateSc[COMP_E4M3 ? (BM * 2) : 1];

  const uint32_t n_blks = C_z >> 6;
  const uint64_t tile_idx = static_cast<uint64_t>(blockIdx.x);
  const uint64_t t_blk = tile_idx / n_blks;
  const uint32_t n_blk = static_cast<uint32_t>(tile_idx - t_blk * n_blks);
  const uint64_t t0 = t_blk * BM;
  const uint32_t n0 = n_blk * BN;
  if (t0 >= L2 || n0 >= C_z) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const int wm = static_cast<int>(wid >> 1);  // 0..1 (16 rows)
  const int wn = static_cast<int>(wid & 1u);  // 0..1 (32 cols)
  const int gid = static_cast<int>(lane >> 2);
  const int tid4 = static_cast<int>(lane & 3u);

  const uint32_t n_k = C_mid / BK;
  const uint32_t blocks_per_row = C_z >> 5;
  const uint32_t n_grp0 = n0 >> 5;

  auto issue_aw = [&](int st, uint32_t k0) {
    // sA: 32 * 4 = 128 chunks -> 1 cp.async 16B per thread.
    {
      const int r = static_cast<int>(tid >> 2);
      const int c16 = static_cast<int>(tid & 3u);
      const uint64_t tok = t0 + static_cast<uint64_t>(r);
      const int swz = ta_swz_b32(r, c16);
      if (tok < L2) {
        cp16_nb(smem_u32(&sA[st][r][swz]), ctr_norm + tok * C_mid + k0 + c16 * 8);
      } else {
        *reinterpret_cast<uint4*>(&sA[st][r][swz]) = make_uint4(0, 0, 0, 0);
      }
    }
    // sW: 64 * 4 = 256 chunks -> 2 cp.async 16B per thread.
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it * 128);
      const int r = static_cast<int>(idx >> 2);
      const int c16 = static_cast<int>(idx & 3u);
      const int swz = ta_swz_b32(r, c16);
      cp16_nb(smem_u32(&sW[st][r][swz]), w_op + static_cast<uint64_t>(n0 + r) * C_mid + k0 + c16 * 8);
    }
  };

  auto issue_res_gate = [&]() {
    // Preload residual z_in[32, 64] BF16 (32 * 8 = 256 chunks -> 2/thread).
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it * 128);
      const int r = static_cast<int>(idx / kBnU4);
      const int c8 = static_cast<int>(idx % kBnU4);
      const uint64_t tok = t0 + static_cast<uint64_t>(r);
      if (tok < L2) {
        cp16_nb(smem_u32(&sRes[r][c8 * 8]), z_in + tok * C_z + n0 + c8 * 8);
      } else {
        *reinterpret_cast<uint4*>(&sRes[r][c8 * 8]) = make_uint4(0, 0, 0, 0);
      }
    }
    if constexpr (COMP_E4M3) {
      // Preload in-place E4M3 gate: 32 rows x 2 32-byte blocks = 64 x 2 = 128 16B chunks (1/thread)!
      const int r = static_cast<int>(tid >> 2);          // 0..31
      const int g2 = static_cast<int>((tid >> 1) & 1u);  // 0..1 (which 32-col group in BN=64)
      const int h16 = static_cast<int>(tid & 1u);        // 0..1 (which 16B half of 32B E4M3)
      const uint64_t tok = t0 + static_cast<uint64_t>(r);
      uint8_t* dst = sGate + r * BN + g2 * 32 + h16 * 16;
      if (tok < L2) {
        const uint8_t* slot = t2 + (tok * blocks_per_row + n_grp0 + static_cast<uint32_t>(g2)) * 64ULL;
        cp16_nb(smem_u32(dst), slot + h16 * 16);
        if (h16 == 0) sGateSc[r * 2 + g2] = slot[32];
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        if (h16 == 0) sGateSc[r * 2 + g2] = 127u;
      }
    } else {
      const bf* g_bf = reinterpret_cast<const bf*>(t2);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const uint32_t idx = tid + static_cast<uint32_t>(it * 128);
        const int r = static_cast<int>(idx / kBnU4);
        const int c8 = static_cast<int>(idx % kBnU4);
        const uint64_t tok = t0 + static_cast<uint64_t>(r);
        uint8_t* dst = sGate + (r * BN + c8 * 8) * 2;
        if (tok < L2) {
          cp16_nb(smem_u32(dst), g_bf + tok * C_z + n0 + c8 * 8);
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
      }
    }
  };

  float acc[4][4] = {
      {0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f},
  };

  (void)kBkU4;
  issue_aw(0, 0u);
  cp_commit();

  for (uint32_t kb = 0u; kb < n_k; ++kb) {
    cp_wait<0>();
    __syncthreads();
    const int cur = static_cast<int>(kb & 1u);
    const int nxt = cur ^ 1;
    bool did_issue = false;
    if (kb == 0u) {
      issue_res_gate();
      did_issue = true;
    }
    if (kb + 1u < n_k) {
      issue_aw(nxt, (kb + 1u) * BK);
      did_issue = true;
    }
    if (did_issue) cp_commit();

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int ar = wm * 16 + static_cast<int>(lane & 15u);
      const int ac16 = kk * 2 + static_cast<int>(lane >> 4);
      uint32_t a_f[4];
      ldsm_x4(a_f, smem_u32(&sA[cur][ar][ta_swz_b32(ar, ac16)]));
#pragma unroll
      for (int nt16 = 0; nt16 < 2; ++nt16) {
        const int wr = wn * 32 + nt16 * 16 + static_cast<int>((lane >> 4) * 8u) +
                       static_cast<int>(lane & 7u);
        const int wc16 = kk * 2 + static_cast<int>((lane >> 3) & 1u);
        uint32_t w_f[4];
        ldsm_x4(w_f, smem_u32(&sW[cur][wr][ta_swz_b32(wr, wc16)]));
        mma_m16n8k16(acc[nt16 * 2 + 0], a_f, w_f[0], w_f[1]);
        mma_m16n8k16(acc[nt16 * 2 + 1], a_f, w_f[2], w_f[3]);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  const int r0 = wm * 16 + gid;
  const int r1 = r0 + 8;
  const uint64_t tok0 = t0 + static_cast<uint64_t>(r0);
  const uint64_t tok1 = t0 + static_cast<uint64_t>(r1);

#pragma unroll
  for (int ns = 0; ns < 4; ++ns) {
    const int lc = wn * 32 + ns * 8 + 2 * tid4;
    const uint32_t gc = n0 + static_cast<uint32_t>(lc);
    const float bop0 = b_op ? b_op[gc + 0u] : 0.0f;
    const float bop1 = b_op ? b_op[gc + 1u] : 0.0f;
    const float bog0 = (!COMP_E4M3 && b_og) ? b_og[gc + 0u] : 0.0f;
    const float bog1 = (!COMP_E4M3 && b_og) ? b_og[gc + 1u] : 0.0f;
    if (tok0 < L2) {
      const uint32_t res_u = *reinterpret_cast<const uint32_t*>(&sRes[r0][lc]);
      float g0, g1;
      if constexpr (COMP_E4M3) {
        const float sc = ue8m0_to_f32_dev(sGateSc[r0 * 2 + (lc >> 5)]);
        g0 = e4m3_decode_f32(sGate[r0 * BN + lc + 0]) * sc;
        g1 = e4m3_decode_f32(sGate[r0 * BN + lc + 1]) * sc;
      } else {
        const uint32_t gu = *reinterpret_cast<const uint32_t*>(sGate + (r0 * BN + lc) * 2);
        g0 = sigmoid_f32(bf16_lo(gu) + bog0);
        g1 = sigmoid_f32(bf16_hi(gu) + bog1);
      }
      *reinterpret_cast<uint32_t*>(z_out + tok0 * C_z + gc) = pack_bf16x2(
          fmaf(acc[ns][0] + bop0, g0, bf16_lo(res_u)),
          fmaf(acc[ns][1] + bop1, g1, bf16_hi(res_u)));
    }
    if (tok1 < L2) {
      const uint32_t res_u = *reinterpret_cast<const uint32_t*>(&sRes[r1][lc]);
      float g0, g1;
      if constexpr (COMP_E4M3) {
        const float sc = ue8m0_to_f32_dev(sGateSc[r1 * 2 + (lc >> 5)]);
        g0 = e4m3_decode_f32(sGate[r1 * BN + lc + 0]) * sc;
        g1 = e4m3_decode_f32(sGate[r1 * BN + lc + 1]) * sc;
      } else {
        const uint32_t gu = *reinterpret_cast<const uint32_t*>(sGate + (r1 * BN + lc) * 2);
        g0 = sigmoid_f32(bf16_lo(gu) + bog0);
        g1 = sigmoid_f32(bf16_hi(gu) + bog1);
      }
      *reinterpret_cast<uint32_t*>(z_out + tok1 * C_z + gc) = pack_bf16x2(
          fmaf(acc[ns][2] + bop0, g0, bf16_lo(res_u)),
          fmaf(acc[ns][3] + bop1, g1, bf16_hi(res_u)));
    }
  }
}

// Wide BN=128 specialization for C_z % 128 == 0 in [256, 512] (256 thr, 2x4 warps):
//   - Identical 16 FP32 acc regs/thread as BN=64 (0 B spills at 2 CTAs/SM = 16 warps/SM!)
//   - Halves ctr_norm global/L2 re-reads across C_z (8 -> 4 passes at C_z=512).
//   - Static SMEM: 36,864 B (BF16) or 32,896 B (COMP_E4M3) <= 49,152 B.
template <bool COMP_E4M3>
__global__ void __launch_bounds__(256, 2) trimul_out_proj_fused_bn128_kernel(
    const bf* __restrict__ ctr_norm,   // [L2, C_mid] BF16
    const bf* __restrict__ w_op,       // [C_z, C_mid] BF16
    const bf* z_in,                    // [L2, C_z] BF16 (alias-safe w/ z_out)
    const uint8_t* __restrict__ t2,    // [L2, C_z] BF16 or in-place 64B-slot E4M3+UE8M0
    const float* __restrict__ b_op,    // [C_z] FP32 (nullable)
    const float* __restrict__ b_og,    // [C_z] FP32 (nullable, used when !COMP_E4M3)
    bf* z_out,                         // [L2, C_z] BF16
    uint64_t L2, uint32_t C_z, uint32_t C_mid) {
  constexpr int BM = 32;
  constexpr int BN = 128;
  constexpr int BK = 32;
  constexpr int kBnU4 = BN / 8;  // 16

  __shared__ __align__(16) bf sA[2][BM][BK];     // 4,096 B
  __shared__ __align__(16) bf sW[2][BN][BK];     // 16,384 B
  __shared__ __align__(16) bf sRes[BM][BN];      // 8,192 B
  __shared__ __align__(16) uint8_t sGate[COMP_E4M3 ? (BM * BN) : (BM * BN * 2)];
  __shared__ uint8_t sGateSc[COMP_E4M3 ? (BM * 4) : 1];

  const uint32_t n_blks = C_z >> 7;
  const uint64_t tile_idx = static_cast<uint64_t>(blockIdx.x);
  const uint64_t t_blk = tile_idx / n_blks;
  const uint32_t n_blk = static_cast<uint32_t>(tile_idx - t_blk * n_blks);
  const uint64_t t0 = t_blk * BM;
  const uint32_t n0 = n_blk * BN;
  if (t0 >= L2 || n0 >= C_z) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const int wm = static_cast<int>(wid >> 2);  // 0..1 (16 rows each)
  const int wn = static_cast<int>(wid & 3u);  // 0..3 (32 cols each)
  const int gid = static_cast<int>(lane >> 2);
  const int tid4 = static_cast<int>(lane & 3u);

  const uint32_t n_k = C_mid / BK;
  const uint32_t blocks_per_row = C_z >> 5;
  const uint32_t n_grp0 = n0 >> 5;

  auto issue_aw = [&](int st, uint32_t k0) {
    // sA: 32 * 4 = 128 chunks -> tid < 128 issues 1 cp.async 16B each.
    if (tid < 128u) {
      const int r = static_cast<int>(tid >> 2);
      const int c16 = static_cast<int>(tid & 3u);
      const uint64_t tok = t0 + static_cast<uint64_t>(r);
      const int swz = ta_swz_b32(r, c16);
      if (tok < L2) {
        cp16_nb(smem_u32(&sA[st][r][swz]), ctr_norm + tok * C_mid + k0 + c16 * 8);
      } else {
        *reinterpret_cast<uint4*>(&sA[st][r][swz]) = make_uint4(0, 0, 0, 0);
      }
    }
    // sW: 128 * 4 = 512 chunks -> 2 cp.async 16B per thread.
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it * 256);
      const int r = static_cast<int>(idx >> 2);
      const int c16 = static_cast<int>(idx & 3u);
      const int swz = ta_swz_b32(r, c16);
      cp16_nb(smem_u32(&sW[st][r][swz]), w_op + static_cast<uint64_t>(n0 + r) * C_mid + k0 + c16 * 8);
    }
  };

  auto issue_res_gate = [&]() {
    // Preload residual z_in[32, 128] BF16 (32 * 16 = 512 chunks -> 2/thread).
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it * 256);
      const int r = static_cast<int>(idx / kBnU4);
      const int c8 = static_cast<int>(idx % kBnU4);
      const uint64_t tok = t0 + static_cast<uint64_t>(r);
      if (tok < L2) {
        cp16_nb(smem_u32(&sRes[r][c8 * 8]), z_in + tok * C_z + n0 + c8 * 8);
      } else {
        *reinterpret_cast<uint4*>(&sRes[r][c8 * 8]) = make_uint4(0, 0, 0, 0);
      }
    }
    if constexpr (COMP_E4M3) {
      // Preload in-place E4M3 gate: 32 rows x 4 32B blocks x 2 halves = 256 chunks (1/thread).
      const int r = static_cast<int>(tid >> 3);          // 0..31
      const int g4 = static_cast<int>((tid >> 1) & 3u);  // 0..3 (which 32-col group in BN=128)
      const int h16 = static_cast<int>(tid & 1u);        // 0..1 (which 16B half of 32B E4M3)
      const uint64_t tok = t0 + static_cast<uint64_t>(r);
      uint8_t* dst = sGate + r * BN + g4 * 32 + h16 * 16;
      if (tok < L2) {
        const uint8_t* slot = t2 + (tok * blocks_per_row + n_grp0 + static_cast<uint32_t>(g4)) * 64ULL;
        cp16_nb(smem_u32(dst), slot + h16 * 16);
        if (h16 == 0) sGateSc[r * 4 + g4] = slot[32];
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        if (h16 == 0) sGateSc[r * 4 + g4] = 127u;
      }
    } else {
      const bf* g_bf = reinterpret_cast<const bf*>(t2);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const uint32_t idx = tid + static_cast<uint32_t>(it * 256);
        const int r = static_cast<int>(idx / kBnU4);
        const int c8 = static_cast<int>(idx % kBnU4);
        const uint64_t tok = t0 + static_cast<uint64_t>(r);
        uint8_t* dst = sGate + (r * BN + c8 * 8) * 2;
        if (tok < L2) {
          cp16_nb(smem_u32(dst), g_bf + tok * C_z + n0 + c8 * 8);
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
      }
    }
  };

  float acc[4][4] = {
      {0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f},
  };

  issue_aw(0, 0u);
  cp_commit();

  for (uint32_t kb = 0u; kb < n_k; ++kb) {
    cp_wait<0>();
    __syncthreads();
    const int cur = static_cast<int>(kb & 1u);
    const int nxt = cur ^ 1;
    bool did_issue = false;
    if (kb == 0u) {
      issue_res_gate();
      did_issue = true;
    }
    if (kb + 1u < n_k) {
      issue_aw(nxt, (kb + 1u) * BK);
      did_issue = true;
    }
    if (did_issue) cp_commit();

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int ar = wm * 16 + static_cast<int>(lane & 15u);
      const int ac16 = kk * 2 + static_cast<int>(lane >> 4);
      uint32_t a_f[4];
      ldsm_x4(a_f, smem_u32(&sA[cur][ar][ta_swz_b32(ar, ac16)]));
#pragma unroll
      for (int nt16 = 0; nt16 < 2; ++nt16) {
        const int wr = wn * 32 + nt16 * 16 + static_cast<int>((lane >> 4) * 8u) +
                       static_cast<int>(lane & 7u);
        const int wc16 = kk * 2 + static_cast<int>((lane >> 3) & 1u);
        uint32_t w_f[4];
        ldsm_x4(w_f, smem_u32(&sW[cur][wr][ta_swz_b32(wr, wc16)]));
        mma_m16n8k16(acc[nt16 * 2 + 0], a_f, w_f[0], w_f[1]);
        mma_m16n8k16(acc[nt16 * 2 + 1], a_f, w_f[2], w_f[3]);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  const int r0 = wm * 16 + gid;
  const int r1 = r0 + 8;
  const uint64_t tok0 = t0 + static_cast<uint64_t>(r0);
  const uint64_t tok1 = t0 + static_cast<uint64_t>(r1);

#pragma unroll
  for (int ns = 0; ns < 4; ++ns) {
    const int lc = wn * 32 + ns * 8 + 2 * tid4;
    const uint32_t gc = n0 + static_cast<uint32_t>(lc);
    const float bop0 = b_op ? b_op[gc + 0u] : 0.0f;
    const float bop1 = b_op ? b_op[gc + 1u] : 0.0f;
    const float bog0 = (!COMP_E4M3 && b_og) ? b_og[gc + 0u] : 0.0f;
    const float bog1 = (!COMP_E4M3 && b_og) ? b_og[gc + 1u] : 0.0f;
    if (tok0 < L2) {
      const uint32_t res_u = *reinterpret_cast<const uint32_t*>(&sRes[r0][lc]);
      float g0, g1;
      if constexpr (COMP_E4M3) {
        const float sc = ue8m0_to_f32_dev(sGateSc[r0 * 4 + (lc >> 5)]);
        g0 = e4m3_decode_f32(sGate[r0 * BN + lc + 0]) * sc;
        g1 = e4m3_decode_f32(sGate[r0 * BN + lc + 1]) * sc;
      } else {
        const uint32_t gu = *reinterpret_cast<const uint32_t*>(sGate + (r0 * BN + lc) * 2);
        g0 = sigmoid_f32(bf16_lo(gu) + bog0);
        g1 = sigmoid_f32(bf16_hi(gu) + bog1);
      }
      *reinterpret_cast<uint32_t*>(z_out + tok0 * C_z + gc) = pack_bf16x2(
          fmaf(acc[ns][0] + bop0, g0, bf16_lo(res_u)),
          fmaf(acc[ns][1] + bop1, g1, bf16_hi(res_u)));
    }
    if (tok1 < L2) {
      const uint32_t res_u = *reinterpret_cast<const uint32_t*>(&sRes[r1][lc]);
      float g0, g1;
      if constexpr (COMP_E4M3) {
        const float sc = ue8m0_to_f32_dev(sGateSc[r1 * 4 + (lc >> 5)]);
        g0 = e4m3_decode_f32(sGate[r1 * BN + lc + 0]) * sc;
        g1 = e4m3_decode_f32(sGate[r1 * BN + lc + 1]) * sc;
      } else {
        const uint32_t gu = *reinterpret_cast<const uint32_t*>(sGate + (r1 * BN + lc) * 2);
        g0 = sigmoid_f32(bf16_lo(gu) + bog0);
        g1 = sigmoid_f32(bf16_hi(gu) + bog1);
      }
      *reinterpret_cast<uint32_t*>(z_out + tok1 * C_z + gc) = pack_bf16x2(
          fmaf(acc[ns][2] + bop0, g0, bf16_lo(res_u)),
          fmaf(acc[ns][3] + bop1, g1, bf16_hi(res_u)));
    }
  }
}

// ============================================================================
// Fused LN/RMSNorm/Identity + Head-Major [H, L, bias_ld] TriAttn Bias Kernel
// ============================================================================

// Computes x_n = Norm(z_in) AND head-major 16B-aligned padded b_hll[h, i_dst, k_dst] = dot(x_n, w_b[h])
// in ONE pass while x_n is hot in registers! Eliminates the separate x_n @ w_b^T GEMM,
// re-read of x_n (75.5 MB at C256, L=384; 151 MB at C512!), and separate bias transpose.
// Supports any C_z % 64 == 0 in [64, 512], H <= 16; SMEM <= 20 KiB -> >= 4 CTAs/SM.
__global__ void __launch_bounds__(256) ln_norm_heads_bias_kernel(
    const bf* __restrict__ z_in,       // [L, L, C_z]
    bf* __restrict__ x_n,              // [L, L, C_z]
    bf* __restrict__ b_hll,            // [H, L, bias_ld]
    const float* __restrict__ ln_s,    // [C_z] (nullable)
    const float* __restrict__ ln_b,    // [C_z] (nullable)
    const bf* __restrict__ w_b,        // [H, C_z]
    uint32_t L, uint32_t bias_ld, uint32_t C_z, uint32_t H,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    uint8_t trans_bias, float eps) {
  // Max H=16, C_z=512: 16*512*2 + 2*512*4 = 20,480 B (<= 49,152 B, >= 4 CTAs/SM).
  // Upgraded to 16B uint4 loads/stores (4x fewer global & SMEM instructions, exact 2-pass LN!).
  __shared__ __align__(16) uint8_t smem_raw[20480];
  uint4* sWb_u4 = reinterpret_cast<uint4*>(smem_raw);  // [H, C_z/8] uint4
  const uint32_t c_u4 = C_z >> 3;
  float* sG = reinterpret_cast<float*>(sWb_u4 + static_cast<size_t>(H) * c_u4);
  float* sB = sG + C_z;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wb_total_u4 = H * c_u4;
  const uint4* wb_src4 = reinterpret_cast<const uint4*>(w_b);
  for (uint32_t idx = tid; idx < wb_total_u4; idx += 256u) {
    sWb_u4[idx] = wb_src4[idx];
  }
  for (uint32_t c = tid; c < C_z; c += 256u) {
    sG[c] = (has_scale && ln_s) ? ln_s[c] : 1.0f;
    sB[c] = (has_offset && ln_b && norm_kind == AFM_PF_NORM_LN) ? ln_b[c] : 0.0f;
  }
  __syncthreads();

  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t b_head_stride = static_cast<uint64_t>(L) * bias_ld;
  const uint64_t tok0 = static_cast<uint64_t>(blockIdx.x) * 32ULL;
  const uint32_t k_iters = (C_z <= 256u) ? 1u : 2u;  // 1 or 2 uint4s/lane covers C_z in 64..512.
  const float inv_c = 1.0f / static_cast<float>(C_z);

  for (uint32_t r = wid; r < 32u; r += 8u) {
    const uint64_t tok = tok0 + r;
    if (tok >= L2) break;
    const uint32_t i = static_cast<uint32_t>(tok / L);
    const uint32_t j = static_cast<uint32_t>(tok - static_cast<uint64_t>(i) * L);

    const uint4* z_row4 = reinterpret_cast<const uint4*>(z_in + tok * C_z);
    uint4* xn_row4 = reinterpret_cast<uint4*>(x_n + tok * C_z);
    uint4 xn_reg[2];
    xn_reg[0] = make_uint4(0u, 0u, 0u, 0u);
    xn_reg[1] = make_uint4(0u, 0u, 0u, 0u);
    float sum = 0.0f, sum_sq = 0.0f;
    for (uint32_t k = 0u; k < k_iters; ++k) {
      const uint32_t v = k * 32u + lane;
      if (v < c_u4) {
        const uint4 raw = z_row4[v];
        xn_reg[k] = raw;
        const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float v0 = bf16_lo(u[p]);
          const float v1 = bf16_hi(u[p]);
          sum += v0 + v1;
          sum_sq = fmaf(v0, v0, fmaf(v1, v1, sum_sq));
        }
      }
    }
    if (norm_kind != AFM_PF_NORM_IDENTITY) {
      float mean = 0.0f;
      float var = 0.0f;
      if (norm_kind == AFM_PF_NORM_LN) {
        mean = warp_sum(sum) * inv_c;
        float var_acc = 0.0f;
        for (uint32_t k = 0u; k < k_iters; ++k) {
          const uint32_t v = k * 32u + lane;
          if (v < c_u4) {
            const uint32_t u[4] = {xn_reg[k].x, xn_reg[k].y, xn_reg[k].z, xn_reg[k].w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float d0 = bf16_lo(u[p]) - mean;
              const float d1 = bf16_hi(u[p]) - mean;
              var_acc = fmaf(d0, d0, fmaf(d1, d1, var_acc));
            }
          }
        }
        var = warp_sum(var_acc) * inv_c;
      } else {
        var = warp_sum(sum_sq) * inv_c;
      }
      const float rstd = rsqrtf(var + eps);
      for (uint32_t k = 0u; k < k_iters; ++k) {
        const uint32_t v = k * 32u + lane;
        if (v < c_u4) {
          const uint32_t c0 = v << 3;
          const uint32_t u[4] = {xn_reg[k].x, xn_reg[k].y, xn_reg[k].z, xn_reg[k].w};
          uint32_t ow[4];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const uint32_t k0 = static_cast<uint32_t>(p * 2);
            const uint32_t k1 = k0 + 1u;
            const float y0 = fmaf((bf16_lo(u[p]) - mean) * rstd, sG[c0 + k0], sB[c0 + k0]);
            const float y1 = fmaf((bf16_hi(u[p]) - mean) * rstd, sG[c0 + k1], sB[c0 + k1]);
            ow[p] = pack_bf16x2(y0, y1);
          }
          const uint4 packed = make_uint4(ow[0], ow[1], ow[2], ow[3]);
          xn_reg[k] = packed;
          xn_row4[v] = packed;
        }
      }
    } else {
      for (uint32_t k = 0u; k < k_iters; ++k) {
        const uint32_t v = k * 32u + lane;
        if (v < c_u4) xn_row4[v] = xn_reg[k];
      }
    }

    const uint32_t dst_row = trans_bias ? j : i;
    const uint32_t dst_col = trans_bias ? i : j;
    const uint64_t dst_ij = static_cast<uint64_t>(dst_row) * bias_ld + dst_col;
    const bool zero_tail = (dst_col + 1u == L && bias_ld > L);
    for (uint32_t h = 0u; h < H; ++h) {
      const uint4* wh4 = sWb_u4 + static_cast<size_t>(h) * c_u4;
      float dot = 0.0f;
      for (uint32_t k = 0u; k < k_iters; ++k) {
        const uint32_t v = k * 32u + lane;
        if (v < c_u4) {
          const uint4 wv = wh4[v];
          dot = fmaf(bf16_lo(xn_reg[k].x), bf16_lo(wv.x), dot);
          dot = fmaf(bf16_hi(xn_reg[k].x), bf16_hi(wv.x), dot);
          dot = fmaf(bf16_lo(xn_reg[k].y), bf16_lo(wv.y), dot);
          dot = fmaf(bf16_hi(xn_reg[k].y), bf16_hi(wv.y), dot);
          dot = fmaf(bf16_lo(xn_reg[k].z), bf16_lo(wv.z), dot);
          dot = fmaf(bf16_hi(xn_reg[k].z), bf16_hi(wv.z), dot);
          dot = fmaf(bf16_lo(xn_reg[k].w), bf16_lo(wv.w), dot);
          dot = fmaf(bf16_hi(xn_reg[k].w), bf16_hi(wv.w), dot);
        }
      }
      dot = warp_sum(dot);
      if (lane == 0u) {
        bf* bp = b_hll + static_cast<uint64_t>(h) * b_head_stride;
        bp[dst_ij] = __float2bfloat16_rn(dot);
        if (zero_tail) {
          for (uint32_t p = L; p < bias_ld; ++p) {
            bp[static_cast<uint64_t>(dst_row) * bias_ld + p] = __float2bfloat16_rn(0.0f);
          }
        }
      }
    }
  }
}

// Fallback packer [L, L, H] -> head-major [H, L, bias_ld] (used only when H > 16 or C_z > 512).
__global__ void __launch_bounds__(256) pack_bias_llh_to_hll_pad_kernel(
    const bf* __restrict__ b_llh,
    bf* __restrict__ b_hll,
    uint32_t L, uint32_t bias_ld, uint32_t H, uint8_t trans_bias) {
  const uint64_t b_head_stride = static_cast<uint64_t>(L) * bias_ld;
  const uint64_t total = static_cast<uint64_t>(H) * b_head_stride;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t h = static_cast<uint32_t>(idx / b_head_stride);
    const uint64_t rem = idx - static_cast<uint64_t>(h) * b_head_stride;
    const uint32_t r = static_cast<uint32_t>(rem / bias_ld);
    const uint32_t c = static_cast<uint32_t>(rem - static_cast<uint64_t>(r) * bias_ld);
    if (c >= L) {
      b_hll[idx] = __float2bfloat16_rn(0.0f);
    } else {
      const uint32_t si = trans_bias ? c : r;
      const uint32_t sj = trans_bias ? r : c;
      b_hll[idx] = b_llh[(static_cast<uint64_t>(si) * L + sj) * H + h];
    }
  }
}

// ============================================================================
// Portable Tensor-Core Flash-TriAttn (sm_80/86/89/90a/120a, D in {16, 32, 64})
// ============================================================================

// BQ=64, BK=32, 4 warps/CTA (128 threads), double-buffered 16B cp.async K/V/Bias tiles,
// ex2.approx.ftz.f32 online softmax, fused b_g + sigmoid(G) epilogue, NaN-safe masking.
// SMEM: 12 KiB (D=16), 16 KiB (D=32), 24 KiB (D=64) <= 49,152 B -> >= 2-4 CTAs/SM, 0 B spills!
// UNTRANSPOSED_ENDING=true eliminates both full 75.5 MB axis-01 HBM transposes on ending==1.
template <int D_VAL, bool UNTRANSPOSED_ENDING>
__global__ void __launch_bounds__(128, (D_VAL == 64 ? 2 : 4)) triattn_tc_tiled_fwd_kernel(
    const bf* __restrict__ q_buf,       // [L, L, H*D_VAL]
    const bf* __restrict__ k_buf,       // [L, L, H*D_VAL]
    const bf* __restrict__ v_buf,       // [L, L, H*D_VAL]
    const bf* __restrict__ g_buf,       // [L, L, H*D_VAL]
    const bf* __restrict__ b_hll,       // [H, L, bias_ld] head-major 16B-aligned rows
    uint32_t bias_ld,                   // multiple of 8 >= L
    const float* __restrict__ b_g,      // optional [H*D_VAL] FP32 fused gate bias
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out,               // [L, L, H*D_VAL]
    uint32_t L, uint32_t H, float scale_log2) {
  static_assert(D_VAL == 16 || D_VAL == 32 || D_VAL == 64, "D_VAL must be 16, 32, or 64");
  constexpr int BQ = 64;
  constexpr int BK = 32;
  constexpr int D_CHUNKS16 = D_VAL / 8;    // 2, 4, or 8
  constexpr int D_TILES_K16 = D_VAL / 16;  // 1, 2, or 4
  constexpr int D_TILES_N8 = D_VAL / 8;    // 2, 4, or 8
  constexpr int BIAS_CHUNKS16 = BK / 8;    // 4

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
  const uint32_t outer = blockIdx.z;  // i for starting, j for ending
  if (q0 >= L || h >= H || outer >= L) return;

  const uint32_t HD = H * D_VAL;
  const uint64_t row_base = UNTRANSPOSED_ENDING
                                ? (static_cast<uint64_t>(outer) * HD + h * D_VAL)
                                : (static_cast<uint64_t>(outer) * L * HD + h * D_VAL);
  const uint64_t row_stride = UNTRANSPOSED_ENDING
                                  ? (static_cast<uint64_t>(L) * HD)
                                  : static_cast<uint64_t>(HD);
  const uint64_t b_head_base = static_cast<uint64_t>(h) * L * bias_ld;
  const bf* q_base = q_buf + row_base;
  const bf* k_base = k_buf + row_base;
  const bf* v_base = v_buf + row_base;
  const bf* g_base = g_buf + row_base;
  const bool outer_ok = (!seq_mask || seq_mask[outer] != 0u);

  // 1) Stage Q[q0:q0+64, 0:D_VAL] across sK[0..1] (32 rows each) and load persistent q_reg.
  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * D_CHUNKS16); idx += 128u) {
    const int r = static_cast<int>(idx / D_CHUNKS16);
    const int c16 = static_cast<int>(idx % D_CHUNKS16);
    const int st = r >> 5;
    const int rr = r & 31;
    const uint32_t qi = q0 + static_cast<uint32_t>(r);
    const int swz = ta_swz_d<D_VAL>(rr, c16);
    if (qi < L) {
      cp16_nb(smem_u32(&sK[st][rr][swz]), q_base + static_cast<uint64_t>(qi) * row_stride + c16 * 8);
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
        const uint64_t pm_ij = UNTRANSPOSED_ENDING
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
        const uint64_t pm_ij = UNTRANSPOSED_ENDING
                                   ? (static_cast<uint64_t>(kk) * L + outer)
                                   : (static_cast<uint64_t>(outer) * L + kk);
        kv_ok = (pair_mask_2d[pm_ij] != 0u);
      }
      const int swz = ta_swz_d<D_VAL>(r, c16);
      if (kv_ok) {
        cp16_nb(smem_u32(&sK[st][r][swz]), k_base + static_cast<uint64_t>(kk) * row_stride + c16 * 8);
        cp16_nb(smem_u32(&sV[st][r][swz]), v_base + static_cast<uint64_t>(kk) * row_stride + c16 * 8);
      } else {
        *reinterpret_cast<uint4*>(&sK[st][r][swz]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sV[st][r][swz]) = make_uint4(0, 0, 0, 0);
      }
    }

    // 16-byte coalesced cp.async head-major [H, L, bias_ld] bias staging.
    for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * BIAS_CHUNKS16); idx += 128u) {
      const int r = static_cast<int>(idx / BIAS_CHUNKS16);
      const int c16 = static_cast<int>(idx % BIAS_CHUNKS16);
      const uint32_t qi = q0 + static_cast<uint32_t>(r);
      const uint32_t kk = k0 + static_cast<uint32_t>(c16 * 8);
      const int swz = ta_swz_b32(r, c16);
      if (qi < L && kk < L) {
        cp16_nb(smem_u32(&sBias[st][r][swz]),
                b_hll + b_head_base + static_cast<uint64_t>(qi) * bias_ld + kk);
      } else {
        *reinterpret_cast<uint4*>(&sBias[st][r][swz]) = make_uint4(0, 0, 0, 0);
      }
    }
  };

  float o_reg[D_TILES_N8][4];
#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    o_reg[dn][0] = 0.0f;
    o_reg[dn][1] = 0.0f;
    o_reg[dn][2] = 0.0f;
    o_reg[dn][3] = 0.0f;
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
        {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f},
    };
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
    const bool fin0 = std::isfinite(m_new0);
    const bool fin1 = std::isfinite(m_new1);
    const float alpha0 = (std::isfinite(m_row[0]) && fin0) ? ex2_ftz(m_row[0] - m_new0) : 0.0f;
    const float alpha1 = (std::isfinite(m_row[1]) && fin1) ? ex2_ftz(m_row[1] - m_new1) : 0.0f;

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

  // Fused b_g + sigmoid(G) epilogue (all-masked row -> exact 0.0f even if G has NaN).
  const uint32_t qi0 = q0 + wid * 16u + static_cast<uint32_t>(gid);
  const uint32_t qi1 = qi0 + 8u;
  const bool live0 = (l_row[0] > 0.0f);
  const bool live1 = (l_row[1] > 0.0f);
  const float inv0 = live0 ? (1.0f / l_row[0]) : 0.0f;
  const float inv1 = live1 ? (1.0f / l_row[1]) : 0.0f;
  bf* o_base = out + row_base;

#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    const uint32_t d = static_cast<uint32_t>(dn * 8 + 2 * tid4);
    const float bg0 = b_g ? b_g[h * D_VAL + d] : 0.0f;
    const float bg1 = b_g ? b_g[h * D_VAL + d + 1u] : 0.0f;
    if (qi0 < L) {
      uint32_t out_u = 0u;
      if (live0) {
        const uint32_t gu =
            *reinterpret_cast<const uint32_t*>(g_base + static_cast<uint64_t>(qi0) * row_stride + d);
        const float g0 = sigmoid_f32(bf16_lo(gu) + bg0);
        const float g1 = sigmoid_f32(bf16_hi(gu) + bg1);
        out_u = pack_bf16x2(o_reg[dn][0] * inv0 * g0, o_reg[dn][1] * inv0 * g1);
      }
      *reinterpret_cast<uint32_t*>(o_base + static_cast<uint64_t>(qi0) * row_stride + d) = out_u;
    }
    if (qi1 < L) {
      uint32_t out_u = 0u;
      if (live1) {
        const uint32_t gu =
            *reinterpret_cast<const uint32_t*>(g_base + static_cast<uint64_t>(qi1) * row_stride + d);
        const float g0 = sigmoid_f32(bf16_lo(gu) + bg0);
        const float g1 = sigmoid_f32(bf16_hi(gu) + bg1);
        out_u = pack_bf16x2(o_reg[dn][2] * inv1 * g0, o_reg[dn][3] * inv1 * g1);
      }
      *reinterpret_cast<uint32_t*>(o_base + static_cast<uint64_t>(qi1) * row_stride + d) = out_u;
    }
  }
}

// Fallback exact TriAttn kernel (handles arbitrary D_tri <= 64 or unaligned shapes).
__global__ void __launch_bounds__(128) triattn_c256_kernel(
    const bf* __restrict__ qkvg,   // [L, L, 4*H*D]
    const bf* __restrict__ b_llh,  // [L, L, H]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out,          // [L, L, H*D]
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

  const bf* q_ptr = qkvg + ij * q_stride + h * D;
  const bf* g_ptr = qkvg + ij * q_stride + 3ULL * HD + h * D;
  const float q0 = (lane < D) ? (__bfloat162float(q_ptr[lane]) * scale) : 0.0f;
  const float q1 = (lane + 32u < D) ? (__bfloat162float(q_ptr[lane + 32u]) * scale) : 0.0f;

  (void)mask_bias;
  float m = -INFINITY;
  float l = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f;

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
    const bf* k_ptr = qkvg + kv_ij * q_stride + HD + h * D;
    const bf* v_ptr = qkvg + kv_ij * q_stride + 2ULL * HD + h * D;
    float dot = (lane < D) ? (q0 * __bfloat162float(k_ptr[lane])) : 0.0f;
    if (lane + 32u < D) dot = fmaf(q1, __bfloat162float(k_ptr[lane + 32u]), dot);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, o);
    }
    const float score = dot + __bfloat162float(b_llh[b_ij * H + h]);
    const float m_new = fmaxf(m, score);
    const float alpha = (std::isfinite(m) && std::isfinite(m_new)) ? __expf(m - m_new) : 0.0f;
    const float p = std::isfinite(m_new) ? __expf(score - m_new) : 0.0f;
    l = l * alpha + p;
    acc0 = acc0 * alpha;
    acc1 = acc1 * alpha;
    if (lane < D) acc0 = fmaf(p, __bfloat162float(v_ptr[lane]), acc0);
    if (lane + 32u < D) acc1 = fmaf(p, __bfloat162float(v_ptr[lane + 32u]), acc1);
    m = m_new;
  }

  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  if (lane < D) {
    const float g = (l > 0.0f) ? sigmoid_f32(__bfloat162float(g_ptr[lane])) : 0.0f;
    out[ij * HD + h * D + lane] = __float2bfloat16_rn(acc0 * inv_l * g);
  }
  if (lane + 32u < D) {
    const float g = (l > 0.0f) ? sigmoid_f32(__bfloat162float(g_ptr[lane + 32u])) : 0.0f;
    out[ij * HD + h * D + lane + 32u] = __float2bfloat16_rn(acc1 * inv_l * g);
  }
}

__global__ void __launch_bounds__(256) add_g_bias_ta_kernel(
    bf* qkvg, const float* __restrict__ b_g, uint64_t L2, uint32_t HD) {
  const uint64_t total = L2 * HD;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t p = idx / HD;
    const uint32_t d = static_cast<uint32_t>(idx - p * HD);
    bf* gp = qkvg + p * (4ULL * HD) + 3ULL * HD + d;
    *gp = __float2bfloat16_rn(__bfloat162float(*gp) + b_g[d]);
  }
}

// v2-safe SM80/86/89/120A TriMul packer (explicit swap_ab, nullable bias/offset).
__global__ void __launch_bounds__(256) v2_pack_trimul_sm80_kernel(
    const bf* __restrict__ w_lp, const bf* __restrict__ w_rp,
    const bf* __restrict__ w_lg, const bf* __restrict__ w_rg,
    const float* __restrict__ b_lp, const float* __restrict__ b_rp,
    const float* __restrict__ b_lg, const float* __restrict__ b_rg,
    const bf* __restrict__ wo, const float* __restrict__ bo,
    const bf* __restrict__ wgo, const float* __restrict__ bgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    bf* __restrict__ w1, float* __restrict__ vs, float* __restrict__ vb,
    bf* __restrict__ wo3, float* __restrict__ so, float* __restrict__ eo,
    bf* __restrict__ wg3, float* __restrict__ sg, float* __restrict__ eg,
    bf* __restrict__ wdx, bf* __restrict__ wo_t, float* __restrict__ spx,
    float* __restrict__ eo2, float* __restrict__ ln_out,
    int swap_ab) {
  constexpr int D = 128, Hs = 128, Hc = 128;
  const int item = static_cast<int>(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = threadIdx.x & 31;
  if (item < 4 * Hs) {
    const int r = item;
    const int j = r >> 4;
    const int i = r & 15;
    const int pc = 8 * j + (i & 7);
    const int mapped = swap_ab ? (pc ^ Hs) : pc;
    const bool is_right = (mapped >= Hs);
    const int ch = mapped & (Hs - 1);
    const bool is_gate = (i < 8);
    const bf* src = is_gate ? ((is_right ? w_rg : w_lg) + static_cast<size_t>(ch) * D)
                            : ((is_right ? w_rp : w_lp) + static_cast<size_t>(ch) * D);
    const float* bptr = is_gate ? (is_right ? b_rg : b_lg) : (is_right ? b_rp : b_lp);
    const float bias_add = bptr ? bptr[ch] : 0.0f;
    float s = 0.f, b = 0.f;
    for (int k = lane; k < D; k += 32) {
      const float w = __bfloat162float(src[k]);
      const float gv = gi ? gi[k] : 1.0f;
      const float bv = bi ? bi[k] : 0.0f;
      const float h = bf16_round_f(0.5f * w * gv);
      w1[static_cast<size_t>(r) * D + k] = __float2bfloat16_rn(h);
      wdx[static_cast<size_t>(r) * D + k] = __float2bfloat16_rn(w);
      s += h;
      b = fmaf(w, bv, b);
    }
    s = warp_sum(s);
    b = warp_sum(b);
    if (lane == 0) {
      vs[r] = s;
      vb[r] = 0.5f * (b + bias_add);
    }
  } else if (item < 4 * Hs + D) {
    const int n = item - 4 * Hs;
    const float bias_add = bo ? bo[n] : 0.0f;
    float s = 0.f, b = 0.f, sx = 0.f;
    for (int k = lane; k < Hc; k += 32) {
      const float w = __bfloat162float(wo[static_cast<size_t>(n) * Hc + k]);
      const float gv = go ? go[k] : 1.0f;
      const float bv = bo_ln ? bo_ln[k] : 0.0f;
      const float h = bf16_round_f(0.5f * w * gv);
      wo3[static_cast<size_t>(n) * Hc + k] = __float2bfloat16_rn(h);
      wo_t[static_cast<size_t>(k) * D + n] = __float2bfloat16_rn(w);
      s += h;
      b = fmaf(w, bv, b);
      sx = fmaf(w, gv, sx);
    }
    s = warp_sum(s);
    b = warp_sum(b);
    sx = warp_sum(sx);
    if (lane == 0) {
      const float eov = 0.5f * (b + bias_add);
      so[n] = s;
      eo[n] = eov;
      eo2[n] = 2.0f * eov;
      spx[n] = sx;
    }
  } else if (item < 4 * Hs + 2 * D) {
    const int n = item - 4 * Hs - D;
    const float bias_add = bgo ? bgo[n] : 0.0f;
    float s = 0.f, b = 0.f;
    for (int k = lane; k < D; k += 32) {
      const float w = __bfloat162float(wgo[static_cast<size_t>(n) * D + k]);
      const float gv = gi ? gi[k] : 1.0f;
      const float bv = bi ? bi[k] : 0.0f;
      const float h = bf16_round_f(0.5f * w * gv);
      wg3[static_cast<size_t>(n) * D + k] = __float2bfloat16_rn(h);
      wdx[static_cast<size_t>(4 * Hs + n) * D + k] = __float2bfloat16_rn(w);
      s += h;
      b = fmaf(w, bv, b);
    }
    s = warp_sum(s);
    b = warp_sum(b);
    if (lane == 0) {
      sg[n] = s;
      eg[n] = 0.5f * (b + bias_add);
    }
    if (n == 0) {
      for (int k = lane; k < D; k += 32) {
        ln_out[k] = gi ? gi[k] : 1.0f;
        ln_out[D + k] = bi ? bi[k] : 0.0f;
        ln_out[2 * D + k] = go ? go[k] : 1.0f;
        ln_out[3 * D + k] = bo_ln ? bo_ln[k] : 0.0f;
      }
    }
  }
}

// v2-safe SM90A TriMul packer (explicit swap_ab, nullable bias/offset).
__global__ void __launch_bounds__(256) v2_pack_trimul_sm90_kernel(
    const bf* __restrict__ w_lp, const bf* __restrict__ w_rp,
    const bf* __restrict__ w_lg, const bf* __restrict__ w_rg,
    const float* __restrict__ b_lp, const float* __restrict__ b_rp,
    const float* __restrict__ b_lg, const float* __restrict__ b_rg,
    const bf* __restrict__ wo, const float* __restrict__ bo,
    const bf* __restrict__ wgo, const float* __restrict__ bgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    bf* __restrict__ w1, bf* __restrict__ wt5,
    bf* __restrict__ wo_dst, bf* __restrict__ wgo_dst,
    float* __restrict__ bg_bias, float* __restrict__ bp_bias,
    float* __restrict__ bo_bias, float* __restrict__ bgo_bias,
    float* __restrict__ ln_dst, int swap_ab) {
  constexpr long n_w1 = 512L * 128L;
  constexpr long n_wt = 5L * 128L * 128L;
  constexpr long n_wo = 128L * 128L;
  constexpr long total = n_w1 + n_wt + 2L * n_wo + 256L + 256L + 128L + 128L + 512L;
  for (long i = static_cast<long>(blockIdx.x) * 256 + threadIdx.x;
       i < total; i += static_cast<long>(gridDim.x) * 256) {
    if (i < n_w1) {
      const int row = static_cast<int>(i >> 7);
      const int col = static_cast<int>(i & 127);
      const int blk = row >> 6;
      const int in_blk = row & 63;
      const bool is_gate = (in_blk < 32);
      const int ch = blk * 32 + (in_blk & 31);
      const int mapped = swap_ab ? (ch ^ 128) : ch;
      const bool is_right = (mapped >= 128);
      const int rc = mapped & 127;
      const bf* src = is_gate ? (is_right ? w_rg : w_lg) : (is_right ? w_rp : w_lp);
      w1[i] = src[static_cast<long>(rc) * 128L + col];
    } else if (i < n_w1 + n_wt) {
      const long j = i - n_w1;
      const int t = static_cast<int>(j / (128L * 128L));
      const long e = j - static_cast<long>(t) * 128L * 128L;
      const int r = static_cast<int>(e >> 7);
      const int c = static_cast<int>(e & 127);
      if (t == 4) {
        wt5[j] = wgo[static_cast<long>(c) * 128L + r];
      } else {
        const bool is_gate = (t == 1 || t == 3);
        const int half_ch = (t >= 2) ? 128 : 0;
        const int mapped = swap_ab ? ((half_ch + c) ^ 128) : (half_ch + c);
        const bool is_right = (mapped >= 128);
        const int rc = mapped & 127;
        const bf* src = is_gate ? (is_right ? w_rg : w_lg) : (is_right ? w_rp : w_lp);
        wt5[j] = src[static_cast<long>(rc) * 128L + r];
      }
    } else if (i < n_w1 + n_wt + n_wo) {
      wo_dst[i - n_w1 - n_wt] = wo[i - n_w1 - n_wt];
    } else if (i < n_w1 + n_wt + 2L * n_wo) {
      wgo_dst[i - n_w1 - n_wt - n_wo] = wgo[i - n_w1 - n_wt - n_wo];
    } else if (i < n_w1 + n_wt + 2L * n_wo + 256L) {
      const int j = static_cast<int>(i - n_w1 - n_wt - 2L * n_wo);
      const int mapped = swap_ab ? (j ^ 128) : j;
      const float* bp = (mapped >= 128) ? b_rg : b_lg;
      bg_bias[j] = bp ? bp[mapped & 127] : 0.0f;
    } else if (i < n_w1 + n_wt + 2L * n_wo + 512L) {
      const int j = static_cast<int>(i - n_w1 - n_wt - 2L * n_wo - 256L);
      const int mapped = swap_ab ? (j ^ 128) : j;
      const float* bp = (mapped >= 128) ? b_rp : b_lp;
      bp_bias[j] = bp ? bp[mapped & 127] : 0.0f;
    } else if (i < n_w1 + n_wt + 2L * n_wo + 640L) {
      const int j = static_cast<int>(i - n_w1 - n_wt - 2L * n_wo - 512L);
      bo_bias[j] = bo ? bo[j] : 0.0f;
    } else if (i < n_w1 + n_wt + 2L * n_wo + 768L) {
      const int j = static_cast<int>(i - n_w1 - n_wt - 2L * n_wo - 640L);
      bgo_bias[j] = bgo ? bgo[j] : 0.0f;
    } else {
      const long j = i - n_w1 - n_wt - 2L * n_wo - 768L;
      const int which = static_cast<int>(j >> 7);
      const int c = static_cast<int>(j & 127);
      const float def_v = (which == 0 || which == 2) ? 1.0f : 0.0f;
      const float* src = (which == 0) ? gi : (which == 1) ? bi : (which == 2) ? go : bo_ln;
      ln_dst[j] = src ? src[c] : def_v;
    }
  }
}

// v2-safe SM80/86/89/120A TriAttn packer (nullable gb, bo, beta).
__global__ void __launch_bounds__(256) v2_pack_triattn_sm80_kernel(
    const bf* __restrict__ wq, const bf* __restrict__ wk,
    const bf* __restrict__ wv, const bf* __restrict__ wg,
    const bf* __restrict__ wb, const float* __restrict__ gb,
    const bf* __restrict__ wo, const float* __restrict__ bo,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    bf* __restrict__ wp_fold, bf* __restrict__ w_plain,
    bf* __restrict__ wp_bare, bf* __restrict__ wb_bare, bf* __restrict__ b_bare,
    bf* __restrict__ wp_f1, float* __restrict__ bvec_f1,
    bf* __restrict__ wb_dst, bf* __restrict__ wo_dst,
    float* __restrict__ bo_f32, bf* __restrict__ bo_bf16, bf* __restrict__ gb_bf16,
    float* __restrict__ gamma_dst, float* __restrict__ beta_dst) {
  constexpr int D = 128, H = 4, hd = 32, DHp = 128, Hpad = 8, NR = 4 * DHp + Hpad;
  const int row = static_cast<int>(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = threadIdx.x & 31;
  if (row >= NR) return;

  {
    const bf* src = nullptr;
    float extra_bias = 0.f;
    if (row < 4 * DHp) {
      const int pj = row / DHp;
      const int r = row - pj * DHp;
      const int h = r >> 5;
      const int c = r & 31;
      if (h < H && c < hd) {
        const bf* base = (pj == 0) ? wq : (pj == 1) ? wk : (pj == 2) ? wv : wg;
        src = base + static_cast<size_t>(h * hd + c) * D;
        if (pj == 3 && gb) extra_bias = gb[h * hd + c];
      }
    } else {
      const int h = row - 4 * DHp;
      if (h < H) src = wb + static_cast<size_t>(h) * D;
    }

    float dotb = 0.f;
    for (int c2 = lane; c2 < D / 2; c2 += 32) {
      uint32_t uf = 0u, up = 0u;
      if (src) {
        const uint32_t raw = reinterpret_cast<const uint32_t*>(src)[c2];
        const float w0 = bf16_lo(raw), w1 = bf16_hi(raw);
        const float g0 = gamma ? gamma[2 * c2] : 1.0f;
        const float g1 = gamma ? gamma[2 * c2 + 1] : 1.0f;
        const float b0 = beta ? beta[2 * c2] : 0.0f;
        const float b1 = beta ? beta[2 * c2 + 1] : 0.0f;
        up = raw;
        uf = pack_bf16x2(w0 * g0, w1 * g1);
        dotb = fmaf(w1, b1, fmaf(w0, b0, dotb));
      }
      reinterpret_cast<uint32_t*>(wp_fold + static_cast<size_t>(row) * (D + 8))[c2] = uf;
      if (row < 4 * DHp) {
        reinterpret_cast<uint32_t*>(w_plain + static_cast<size_t>(row) * D)[c2] = up;
        reinterpret_cast<uint32_t*>(wp_bare + static_cast<size_t>(row) * D)[c2] = uf;
      } else {
        reinterpret_cast<uint32_t*>(wb_bare + static_cast<size_t>(row - 4 * DHp) * D)[c2] = uf;
      }
    }
    dotb = warp_sum(dotb) + extra_bias;
    if (lane < 8) {
      const bf hi = __float2bfloat16_rn(dotb);
      const bf lo = __float2bfloat16_rn(dotb - __bfloat162float(hi));
      wp_fold[static_cast<size_t>(row) * (D + 8) + D + lane] =
          (lane == 0) ? hi : (lane == 1 ? lo : __float2bfloat16_rn(0.f));
      if (lane == 0) b_bare[row] = hi;
    }
  }

  {
    const int s = row;
    const int c = (s < 512) ? v2_f1_channel(s) : ((s < 516) ? s : -1);
    const bf* src = nullptr;
    float extra = 0.f;
    if (c >= 0) {
      if (c < 512) {
        const int pj = c >> 7;
        const int o = c & 127;
        src = ((pj == 0) ? wq : (pj == 1) ? wk : (pj == 2) ? wv : wg) + static_cast<size_t>(o) * D;
        if (pj == 3 && gb) extra = gb[o];
      } else {
        src = wb + static_cast<size_t>(c - 512) * D;
      }
    }
    float dotb = 0.f;
    for (int k = lane; k < D; k += 32) {
      const float w = src ? __bfloat162float(src[k]) : 0.0f;
      const float gv = gamma ? gamma[k] : 1.0f;
      const float bv = beta ? beta[k] : 0.0f;
      wp_f1[static_cast<size_t>(s) * D + k] = __float2bfloat16_rn(w * gv);
      dotb = fmaf(w, bv, dotb);
    }
    dotb = warp_sum(dotb) + extra;
    if (lane == 0) bvec_f1[(c >= 0) ? c : s] = dotb;
  }

  if (row < 4) {
    for (int k = lane; k < D; k += 32) {
      wb_dst[static_cast<size_t>(row) * D + k] = wb[static_cast<size_t>(row) * D + k];
    }
  } else if (row >= 4 && row < 4 + D) {
    const int r = row - 4;
    for (int k = lane; k < D; k += 32) {
      wo_dst[static_cast<size_t>(r) * D + k] = wo[static_cast<size_t>(r) * D + k];
    }
    if (r == 0) {
      for (int k = lane; k < D; k += 32) {
        const float bov = bo ? bo[k] : 0.0f;
        const float gbv = gb ? gb[k] : 0.0f;
        bo_f32[k] = bov;
        bo_bf16[k] = __float2bfloat16_rn(bov);
        gb_bf16[k] = __float2bfloat16_rn(gbv);
        gamma_dst[k] = gamma ? gamma[k] : 1.0f;
        beta_dst[k] = beta ? beta[k] : 0.0f;
      }
    }
  }
}

__global__ void __launch_bounds__(256) v2_pack_triattn_b1_sm80_kernel(
    const bf* __restrict__ w_plain, bf* __restrict__ wp_b1) {
  const int row_lin = static_cast<int>(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = threadIdx.x & 31;
  if (row_lin >= 8 * 128) return;
  const int blk = row_lin >> 7;
  const int s = row_lin & 127;
  const int d = v2_f1_channel(s);
  for (int kl = lane; kl < 64; kl += 32) {
    wp_b1[static_cast<size_t>(row_lin) * 64 + kl] =
        w_plain[static_cast<size_t>(blk * 64 + kl) * 128 + d];
  }
}

__global__ void __launch_bounds__(256) v2_pack_triattn_sm90_kernel(
    const bf* __restrict__ wq, const bf* __restrict__ wk,
    const bf* __restrict__ wv, const bf* __restrict__ wg,
    const bf* __restrict__ wb, const float* __restrict__ gb,
    const bf* __restrict__ wo, const float* __restrict__ bo,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    bf* __restrict__ w4, bf* __restrict__ wb16,
    float* __restrict__ wb_f32, float* __restrict__ gb_f32,
    float* __restrict__ bo_f32, bf* __restrict__ wo_dst,
    float* __restrict__ gamma_dst, float* __restrict__ beta_dst) {
  constexpr long n4 = 4L * 128L * 128L;
  constexpr long nb = 16L * 128L;
  constexpr long nwbf = 4L * 128L;
  constexpr long nwo = 128L * 128L;
  constexpr long total = n4 + nb + nwbf + 128L + 128L + nwo + 256L;
  for (long i = static_cast<long>(blockIdx.x) * 256 + threadIdx.x;
       i < total; i += static_cast<long>(gridDim.x) * 256) {
    if (i < n4) {
      const int t = static_cast<int>(i / (128L * 128L));
      const long e = i - static_cast<long>(t) * 128L * 128L;
      const bf* src = (t == 0) ? wq : (t == 1) ? wk : (t == 2) ? wv : wg;
      w4[i] = src[e];
    } else if (i < n4 + nb) {
      const long j = i - n4;
      wb16[j] = (j < nwbf) ? wb[j] : __float2bfloat16_rn(0.f);
    } else if (i < n4 + nb + nwbf) {
      const long j = i - n4 - nb;
      wb_f32[j] = __bfloat162float(wb[j]);
    } else if (i < n4 + nb + nwbf + 128L) {
      const long j = i - n4 - nb - nwbf;
      gb_f32[j] = gb ? gb[j] : 0.0f;
    } else if (i < n4 + nb + nwbf + 256L) {
      const long j = i - n4 - nb - nwbf - 128L;
      bo_f32[j] = bo ? bo[j] : 0.0f;
    } else if (i < n4 + nb + nwbf + 256L + nwo) {
      const long j = i - n4 - nb - nwbf - 256L;
      wo_dst[j] = wo[j];
    } else {
      const long j = i - n4 - nb - nwbf - 256L - nwo;
      if (j < 128L) gamma_dst[j] = gamma ? gamma[j] : 1.0f;
      else beta_dst[j - 128L] = beta ? beta[j - 128L] : 0.0f;
    }
  }
}

inline unsigned grid_256(uint64_t elems) noexcept {
  const uint64_t b = (elems + 255ULL) / 256ULL;
  return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
}

inline bool aligned16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline bool cpy_d2d(void* dst, const void* src, uint64_t bytes, cudaStream_t s) noexcept {
  if (!src || bytes == 0ULL) return true;
  return cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice, s) == cudaSuccess;
}

inline void launch_trimul_gate_transpose(
    const bf* p_llc, const bf* g_llc, const float* bp, const float* bg,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d, bf* dst_cll,
    uint32_t i0, uint32_t nr, uint32_t L, uint32_t np_stride, uint32_t C_mid,
    cudaStream_t stream) noexcept {
  const uint32_t nr_out = (np_stride > L && i0 + nr == L) ? (nr + (np_stride - L)) : nr;
  const uint64_t np_elems = static_cast<uint64_t>(nr_out) * np_stride;
  const dim3 grid(static_cast<unsigned>((np_elems + 63ULL) / 64ULL),
                  static_cast<unsigned>((C_mid + 31u) / 32u), 1u);
  if ((C_mid & 7u) == 0u && np_elems <= 0xffffffffULL &&
      aligned16(p_llc) && aligned16(g_llc) && aligned16(dst_cll)) {
    const TmFastDiv fd_np = TmFastDiv::make(np_stride);
    if ((np_stride & 7u) == 0u) {
      trimul_gate_transpose_tiled_vec_kernel<true><<<grid, 256u, 0, stream>>>(
          p_llc, g_llc, bp, bg, seq_mask, pair_mask_2d, dst_cll, i0, nr, L, np_stride, C_mid, fd_np);
    } else {
      trimul_gate_transpose_tiled_vec_kernel<false><<<grid, 256u, 0, stream>>>(
          p_llc, g_llc, bp, bg, seq_mask, pair_mask_2d, dst_cll, i0, nr, L, np_stride, C_mid, fd_np);
    }
    return;
  }
  const dim3 block(32u, 8u, 1u);
  trimul_gate_transpose_tiled_kernel<<<grid, block, 0, stream>>>(
      p_llc, g_llc, bp, bg, seq_mask, pair_mask_2d, dst_cll, i0, nr, L, np_stride, C_mid);
}

inline void launch_trimul_gate_transpose_packed4(
    const bf* proj4_llc, const float* b_lp, const float* b_lg,
    const float* b_rp, const float* b_rg,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    bf* dst_a_cll, bf* dst_b_cll,
    uint32_t i0, uint32_t nr, uint32_t L, uint32_t np_stride, uint32_t C_mid,
    cudaStream_t stream) noexcept {
  const uint32_t nr_out = (np_stride > L && i0 + nr == L) ? (nr + (np_stride - L)) : nr;
  const uint64_t np_elems = static_cast<uint64_t>(nr_out) * np_stride;
  const dim3 grid(static_cast<unsigned>((np_elems + 63ULL) / 64ULL),
                  static_cast<unsigned>((C_mid + 31u) / 32u), 1u);
  if ((C_mid & 7u) == 0u && np_elems <= 0xffffffffULL &&
      aligned16(proj4_llc) && aligned16(dst_a_cll) && aligned16(dst_b_cll)) {
    const TmFastDiv fd_np = TmFastDiv::make(np_stride);
    if ((np_stride & 7u) == 0u) {
      trimul_gate_transpose_packed4_vec_kernel<true><<<grid, 256u, 0, stream>>>(
          proj4_llc, b_lp, b_lg, b_rp, b_rg, seq_mask, pair_mask_2d,
          dst_a_cll, dst_b_cll, i0, nr, L, np_stride, C_mid, fd_np);
    } else {
      trimul_gate_transpose_packed4_vec_kernel<false><<<grid, 256u, 0, stream>>>(
          proj4_llc, b_lp, b_lg, b_rp, b_rg, seq_mask, pair_mask_2d,
          dst_a_cll, dst_b_cll, i0, nr, L, np_stride, C_mid, fd_np);
    }
    return;
  }
  const dim3 block(32u, 8u, 1u);
  trimul_gate_transpose_packed4_kernel<<<grid, block, 0, stream>>>(
      proj4_llc, b_lp, b_lg, b_rp, b_rg, seq_mask, pair_mask_2d,
      dst_a_cll, dst_b_cll, i0, nr, L, np_stride, C_mid);
}

inline int32_t launch_trimul_transpose_cll_to_llc_norm(
    const bf* src_cll, bf* dst_llc, uint32_t L, uint32_t np, uint32_t C_mid,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    const float* gamma, const float* beta, float eps,
    cudaStream_t stream) noexcept {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const bool use_vec2d = (np != L) && ((np & 7u) == 0u) && (L <= 65535u) &&
                         aligned16(src_cll) && aligned16(dst_llc);
  if (use_vec2d) {
    const dim3 g2d((L + 31u) / 32u, L, 1u);
    switch (C_mid) {
      case 64u:  trimul_transpose_cll_to_llc_norm_vec2d_kernel<64u><<<g2d, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
      case 128u: trimul_transpose_cll_to_llc_norm_vec2d_kernel<128u><<<g2d, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
      case 192u: trimul_transpose_cll_to_llc_norm_vec2d_kernel<192u><<<g2d, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
      case 256u: trimul_transpose_cll_to_llc_norm_vec2d_kernel<256u><<<g2d, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
      case 320u: trimul_transpose_cll_to_llc_norm_vec2d_kernel<320u><<<g2d, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
      case 384u: trimul_transpose_cll_to_llc_norm_vec2d_kernel<384u><<<g2d, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
      case 448u: trimul_transpose_cll_to_llc_norm_vec2d_kernel<448u><<<g2d, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
      case 512u: trimul_transpose_cll_to_llc_norm_vec2d_kernel<512u><<<g2d, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
      default: return AFM_PF_ERR_INVALID_ARG;
    }
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }
  const unsigned tgrid = static_cast<unsigned>((L2 + 31ULL) / 32ULL);
  switch (C_mid) {
    case 64u:  trimul_transpose_cll_to_llc_norm_kernel<64u><<<tgrid, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
    case 128u: trimul_transpose_cll_to_llc_norm_kernel<128u><<<tgrid, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
    case 192u: trimul_transpose_cll_to_llc_norm_kernel<192u><<<tgrid, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
    case 256u: trimul_transpose_cll_to_llc_norm_kernel<256u><<<tgrid, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
    case 320u: trimul_transpose_cll_to_llc_norm_kernel<320u><<<tgrid, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
    case 384u: trimul_transpose_cll_to_llc_norm_kernel<384u><<<tgrid, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
    case 448u: trimul_transpose_cll_to_llc_norm_kernel<448u><<<tgrid, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
    case 512u: trimul_transpose_cll_to_llc_norm_kernel<512u><<<tgrid, 128, 0, stream>>>(src_cll, dst_llc, L, np, norm_kind, has_scale, has_offset, gamma, beta, eps); break;
    default: return AFM_PF_ERR_INVALID_ARG;
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

inline void launch_trimul_out_proj_fused(
    bool comp_e4m3,
    const bf* ctr_norm, const bf* w_op, const bf* z_in,
    const uint8_t* t2, const float* b_op, const float* b_og,
    bf* z_out, uint64_t L2, uint32_t C_z, uint32_t C_mid,
    cudaStream_t stream) noexcept {
  const uint64_t n_t_blks = (L2 + 31ULL) / 32ULL;
  if (C_z >= 256u && (C_z & 127u) == 0u) {
    const unsigned ogrid = static_cast<unsigned>(n_t_blks * static_cast<uint64_t>(C_z >> 7));
    if (comp_e4m3) {
      trimul_out_proj_fused_bn128_kernel<true><<<ogrid, 256, 0, stream>>>(
          ctr_norm, w_op, z_in, t2, b_op, nullptr, z_out, L2, C_z, C_mid);
    } else {
      trimul_out_proj_fused_bn128_kernel<false><<<ogrid, 256, 0, stream>>>(
          ctr_norm, w_op, z_in, t2, b_op, b_og, z_out, L2, C_z, C_mid);
    }
  } else {
    const unsigned ogrid = static_cast<unsigned>(n_t_blks * static_cast<uint64_t>(C_z >> 6));
    if (comp_e4m3) {
      trimul_out_proj_fused_kernel<true><<<ogrid, 128, 0, stream>>>(
          ctr_norm, w_op, z_in, t2, b_op, nullptr, z_out, L2, C_z, C_mid);
    } else {
      trimul_out_proj_fused_kernel<false><<<ogrid, 128, 0, stream>>>(
          ctr_norm, w_op, z_in, t2, b_op, b_og, z_out, L2, C_z, C_mid);
    }
  }
}

inline void launch_trimul_out_gate_res(
    const bf* z_in, const bf* p_out, const bf* g_out,
    const float* b_op, const float* b_og, bf* z_out,
    uint64_t L2, uint32_t C_z, cudaStream_t stream) noexcept {
  if ((C_z & 7u) == 0u && aligned16(z_in) && aligned16(p_out) && aligned16(g_out) && aligned16(z_out)) {
    const uint64_t total_vecs = L2 * (C_z >> 3);
    trimul_out_gate_res_vec_kernel<<<grid_256(total_vecs), 256, 0, stream>>>(
        z_in, p_out, g_out, b_op, b_og, z_out, L2, C_z);
  } else {
    trimul_out_gate_res_kernel<<<grid_256(L2 * C_z), 256, 0, stream>>>(
        z_in, p_out, g_out, b_op, b_og, z_out, L2, C_z);
  }
}

}  // namespace

int32_t pf_trimul_pack_launch(
    uint32_t C_z, uint32_t C_mid, uint8_t has_bias, uint8_t swap_ab,
    const AfmPfTriMulRaw& r, uint8_t* blk_base, const PfTriMulOffsets& o,
    cudaStream_t stream) noexcept {
  const uint64_t cz = C_z;
  const uint64_t cm = C_mid;
  const uint64_t mat_bytes = cm * cz * 2ULL;

  // Source branch pointers supporting BOTH separate (left/right) and fused [2*C_mid, C_z].
  const uint8_t* raw_lp = r.fused_p_w ? static_cast<const uint8_t*>(r.fused_p_w)
                                      : static_cast<const uint8_t*>(r.left_p_w);
  const uint8_t* raw_rp = r.fused_p_w ? (static_cast<const uint8_t*>(r.fused_p_w) + mat_bytes)
                                      : static_cast<const uint8_t*>(r.right_p_w);
  const uint8_t* raw_lg = r.fused_g_w ? static_cast<const uint8_t*>(r.fused_g_w)
                                      : static_cast<const uint8_t*>(r.left_g_w);
  const uint8_t* raw_rg = r.fused_g_w ? (static_cast<const uint8_t*>(r.fused_g_w) + mat_bytes)
                                      : static_cast<const uint8_t*>(r.right_g_w);
  const uint8_t* src_lp = swap_ab ? raw_rp : raw_lp;
  const uint8_t* src_rp = swap_ab ? raw_lp : raw_rp;
  const uint8_t* src_lg = swap_ab ? raw_rg : raw_lg;
  const uint8_t* src_rg = swap_ab ? raw_lg : raw_rg;

  const float* src_blp = swap_ab ? r.right_p_b : r.left_p_b;
  const float* src_brp = swap_ab ? r.left_p_b : r.right_p_b;
  const float* src_blg = swap_ab ? r.right_g_b : r.left_g_b;
  const float* src_brg = swap_ab ? r.left_g_b : r.right_g_b;

  if (!cpy_d2d(blk_base + o.ln_in_s, r.ln_in_scale, cz * 4ULL, stream) ||
      !cpy_d2d(blk_base + o.ln_in_b, r.ln_in_offset, cz * 4ULL, stream) ||
      !cpy_d2d(blk_base + o.ln_out_s, r.ln_out_scale, cm * 4ULL, stream) ||
      !cpy_d2d(blk_base + o.ln_out_b, r.ln_out_offset, cm * 4ULL, stream) ||
      !cpy_d2d(blk_base + o.w_lp, src_lp, mat_bytes, stream) ||
      !cpy_d2d(blk_base + o.w_lg, src_lg, mat_bytes, stream) ||
      !cpy_d2d(blk_base + o.w_rp, src_rp, mat_bytes, stream) ||
      !cpy_d2d(blk_base + o.w_rg, src_rg, mat_bytes, stream) ||
      !cpy_d2d(blk_base + o.w_op, r.out_p_w, cz * cm * 2ULL, stream) ||
      !cpy_d2d(blk_base + o.w_og, r.out_g_w, cz * cz * 2ULL, stream)) {
    return AFM_PF_ERR_CUDA;
  }
  if (has_bias) {
    if (!cpy_d2d(blk_base + o.b_lp, src_blp, cm * 4ULL, stream) ||
        !cpy_d2d(blk_base + o.b_lg, src_blg, cm * 4ULL, stream) ||
        !cpy_d2d(blk_base + o.b_rp, src_brp, cm * 4ULL, stream) ||
        !cpy_d2d(blk_base + o.b_rg, src_brg, cm * 4ULL, stream) ||
        !cpy_d2d(blk_base + o.b_op, r.out_p_b, cz * 4ULL, stream) ||
        !cpy_d2d(blk_base + o.b_og, r.out_g_b, cz * 4ULL, stream)) {
      return AFM_PF_ERR_CUDA;
    }
  }
  return AFM_PF_OK;
}

int32_t pf_triattn_pack_launch(
    uint32_t C_z, uint32_t H_tri, uint32_t D_tri, uint8_t has_bias,
    const AfmPfTriAttnRaw& r, uint8_t* blk_base, const PfTriAttnOffsets& o,
    cudaStream_t stream) noexcept {
  const uint64_t cz = C_z;
  const uint64_t hd = static_cast<uint64_t>(H_tri) * D_tri;
  if (!cpy_d2d(blk_base + o.ln_s, r.ln_scale, cz * 4ULL, stream) ||
      !cpy_d2d(blk_base + o.ln_b, r.ln_offset, cz * 4ULL, stream) ||
      !cpy_d2d(blk_base + o.w_q, r.q_w, hd * cz * 2ULL, stream) ||
      !cpy_d2d(blk_base + o.w_k, r.k_w, hd * cz * 2ULL, stream) ||
      !cpy_d2d(blk_base + o.w_v, r.v_w, hd * cz * 2ULL, stream) ||
      !cpy_d2d(blk_base + o.w_g, r.g_w, hd * cz * 2ULL, stream) ||
      !cpy_d2d(blk_base + o.w_b, r.b_w, static_cast<uint64_t>(H_tri) * cz * 2ULL, stream) ||
      !cpy_d2d(blk_base + o.w_o, r.o_w, cz * hd * 2ULL, stream)) {
    return AFM_PF_ERR_CUDA;
  }
  if (has_bias) {
    if (!cpy_d2d(blk_base + o.b_g, r.g_b, hd * 4ULL, stream) ||
        !cpy_d2d(blk_base + o.b_o, r.o_b, cz * 4ULL, stream)) {
      return AFM_PF_ERR_CUDA;
    }
  }
  return AFM_PF_OK;
}

int32_t pf_pack_v1_pair_c128_launch(
    uint32_t arch_id, uint8_t swap_in_ab,
    const AfmPfTriMulRaw& tm_out, const AfmPfTriMulRaw& tm_in,
    const AfmPfTriAttnRaw& ta_start, const AfmPfTriAttnRaw& ta_end,
    uint8_t* dst_v1_blk, uint64_t dst_bytes, cudaStream_t stream) noexcept {
  const Tc2BlockWeightOffsets raw_off = tc2::trunk::wl_compute_raw_block_offsets(arch_id);
  if (dst_bytes < raw_off.block_total_bytes) return AFM_PF_ERR_OOM;
  const bool sm90 = tc2::trunk::wl_is_sm90_family(arch_id);
  constexpr uint64_t half_bytes = 128ULL * 128ULL * 2ULL;

  for (int d = 0; d < 2; ++d) {
    const AfmPfTriMulRaw& r = (d == 0) ? tm_out : tm_in;
    const bf* w_lp = static_cast<const bf*>(r.fused_p_w ? r.fused_p_w : r.left_p_w);
    const bf* w_rp = r.fused_p_w ? (static_cast<const bf*>(r.fused_p_w) + 128 * 128)
                                 : static_cast<const bf*>(r.right_p_w);
    const bf* w_lg = static_cast<const bf*>(r.fused_g_w ? r.fused_g_w : r.left_g_w);
    const bf* w_rg = r.fused_g_w ? (static_cast<const bf*>(r.fused_g_w) + 128 * 128)
                                 : static_cast<const bf*>(r.right_g_w);
    (void)half_bytes;
    const int swap = (d == 0) ? 0 : static_cast<int>(swap_in_ab);
    uint8_t* p = dst_v1_blk + (d == 0 ? raw_off.trimul_out.offset : raw_off.trimul_in.offset);
    if (sm90) {
      using L = tc2::trunk::TriMulSm90Layout;
      v2_pack_trimul_sm90_kernel<<<580, 256, 0, stream>>>(
          w_lp, w_rp, w_lg, w_rg,
          r.left_p_b, r.right_p_b, r.left_g_b, r.right_g_b,
          static_cast<const bf*>(r.out_p_w), r.out_p_b,
          static_cast<const bf*>(r.out_g_w), r.out_g_b,
          r.ln_in_scale, r.ln_in_offset, r.ln_out_scale, r.ln_out_offset,
          reinterpret_cast<bf*>(p + L::kW1), reinterpret_cast<bf*>(p + L::kWt5),
          reinterpret_cast<bf*>(p + L::kWo), reinterpret_cast<bf*>(p + L::kWgo),
          reinterpret_cast<float*>(p + L::kBgBias), reinterpret_cast<float*>(p + L::kBpBias),
          reinterpret_cast<float*>(p + L::kBoBias), reinterpret_cast<float*>(p + L::kBgoBias),
          reinterpret_cast<float*>(p + L::kGi), swap);
    } else {
      using L = tc2::trunk::TriMulSm80Layout;
      constexpr int items = 4 * 128 + 2 * 128;
      v2_pack_trimul_sm80_kernel<<<(items + 7) / 8, 256, 0, stream>>>(
          w_lp, w_rp, w_lg, w_rg,
          r.left_p_b, r.right_p_b, r.left_g_b, r.right_g_b,
          static_cast<const bf*>(r.out_p_w), r.out_p_b,
          static_cast<const bf*>(r.out_g_w), r.out_g_b,
          r.ln_in_scale, r.ln_in_offset, r.ln_out_scale, r.ln_out_offset,
          reinterpret_cast<bf*>(p + L::kW1), reinterpret_cast<float*>(p + L::kVs),
          reinterpret_cast<float*>(p + L::kVb), reinterpret_cast<bf*>(p + L::kWo3),
          reinterpret_cast<float*>(p + L::kSo), reinterpret_cast<float*>(p + L::kEo),
          reinterpret_cast<bf*>(p + L::kWg3), reinterpret_cast<float*>(p + L::kSg),
          reinterpret_cast<float*>(p + L::kEg), reinterpret_cast<bf*>(p + L::kWdx),
          reinterpret_cast<bf*>(p + L::kWoT), reinterpret_cast<float*>(p + L::kSpx),
          reinterpret_cast<float*>(p + L::kEo2), reinterpret_cast<float*>(p + L::kGi), swap);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  for (int d = 0; d < 2; ++d) {
    const AfmPfTriAttnRaw& r = (d == 0) ? ta_start : ta_end;
    uint8_t* p = dst_v1_blk + (d == 0 ? raw_off.triattn_start.offset : raw_off.triattn_end.offset);
    if (sm90) {
      using L = tc2::trunk::TriAttnSm90Layout;
      v2_pack_triattn_sm90_kernel<<<320, 256, 0, stream>>>(
          static_cast<const bf*>(r.q_w), static_cast<const bf*>(r.k_w),
          static_cast<const bf*>(r.v_w), static_cast<const bf*>(r.g_w),
          static_cast<const bf*>(r.b_w), r.g_b,
          static_cast<const bf*>(r.o_w), r.o_b,
          r.ln_scale, r.ln_offset,
          reinterpret_cast<bf*>(p + L::kW4), reinterpret_cast<bf*>(p + L::kWb16),
          reinterpret_cast<float*>(p + L::kWbF32), reinterpret_cast<float*>(p + L::kGbF32),
          reinterpret_cast<float*>(p + L::kBoF32), reinterpret_cast<bf*>(p + L::kWo),
          reinterpret_cast<float*>(p + L::kGamma), reinterpret_cast<float*>(p + L::kBeta));
    } else {
      using L = tc2::trunk::TriAttnSm80Layout;
      constexpr int NR = 4 * 128 + 8;
      v2_pack_triattn_sm80_kernel<<<(NR + 7) / 8, 256, 0, stream>>>(
          static_cast<const bf*>(r.q_w), static_cast<const bf*>(r.k_w),
          static_cast<const bf*>(r.v_w), static_cast<const bf*>(r.g_w),
          static_cast<const bf*>(r.b_w), r.g_b,
          static_cast<const bf*>(r.o_w), r.o_b,
          r.ln_scale, r.ln_offset,
          reinterpret_cast<bf*>(p + L::kWpFold), reinterpret_cast<bf*>(p + L::kWPlain),
          reinterpret_cast<bf*>(p + L::kWpBare), reinterpret_cast<bf*>(p + L::kWbBare),
          reinterpret_cast<bf*>(p + L::kBBare), reinterpret_cast<bf*>(p + L::kWpF1),
          reinterpret_cast<float*>(p + L::kBvecF1), reinterpret_cast<bf*>(p + L::kWb),
          reinterpret_cast<bf*>(p + L::kWo), reinterpret_cast<float*>(p + L::kBoF32),
          reinterpret_cast<bf*>(p + L::kBoBf16), reinterpret_cast<bf*>(p + L::kGbBf16),
          reinterpret_cast<float*>(p + L::kGamma), reinterpret_cast<float*>(p + L::kBeta));
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      v2_pack_triattn_b1_sm80_kernel<<<(8 * 128 + 7) / 8, 256, 0, stream>>>(
          reinterpret_cast<const bf*>(p + L::kWPlain), reinterpret_cast<bf*>(p + L::kWpB1));
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
}

static int32_t pf_trimul_fwd_impl(
    const PfTriMulParams& p,
    const void* z_in,
    void* z_out,
    void* save_t_cll_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.L == 0u || p.C_z == 0u || p.C_mid == 0u) return AFM_PF_OK;
  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint64_t z_b = pf_align256(L2 * p.C_z * 2ULL);
  const uint64_t m_b = pf_align256(L2 * p.C_mid * 2ULL);
  const uint64_t row_b = 2ULL * static_cast<uint64_t>(p.L) * p.C_mid;
  const uint64_t g_b = std::max(z_b, pf_align256(row_b));
  const uint64_t need = z_b + g_b + 3ULL * m_b;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  // Odd-L >= 127 contraction padding (np = L + 1) eliminates Volta align1 fallback in cuBLASLt
  // even when saving T_cll (unpadded cleanly into caller's [C_mid, L, L] save buffer).
  // Falls back safely to np = L if legacy caller only allocated tight L^2 scratch.
  const uint32_t np_cand = pf_trimul_padded_l(p.L);
  const uint64_t m_b_pad = pf_align256(static_cast<uint64_t>(np_cand) * np_cand * p.C_mid * 2ULL);
  const uint64_t need_pad = z_b + g_b + 3ULL * m_b_pad;
  const bool use_pad = (np_cand > p.L) && (scratch_bytes >= need_pad);
  const uint32_t np = use_pad ? np_cand : p.L;
  const uint64_t np2 = static_cast<uint64_t>(np) * np;
  const uint64_t m_use = use_pad ? m_b_pad : m_b;

  // Layout internal scratch so t_buf + z_tmp are contiguous (m_use + g_b bytes) for
  // consolidated [nr*L, 4*C_mid] K1 GEMM + single packed4 gate+transpose pass!
  auto* ws = static_cast<uint8_t*>(scratch);
  bf* x_n = reinterpret_cast<bf*>(ws);
  ws += z_b;
  bf* a_cll = reinterpret_cast<bf*>(ws);
  ws += m_use;
  bf* b_cll = reinterpret_cast<bf*>(ws);
  ws += m_use;
  bf* t_buf = reinterpret_cast<bf*>(ws);
  ws += m_use;
  bf* z_tmp = reinterpret_cast<bf*>(ws);

  // 1) Vectorized LN_in / RMSNorm(z_in) -> x_n
  int32_t rc = pf_norm_rows_launch(
      z_in, x_n, nullptr, L2, p.C_z, p.norm_kind, p.has_scale, p.has_offset,
      p.ln_in_s, p.ln_in_b, p.eps, stream);
  if (rc != AFM_PF_OK) return rc;

  const uint64_t mat_bytes = static_cast<uint64_t>(p.C_mid) * p.C_z * 2ULL;
  const float* b_lp = p.has_bias ? p.b_lp : nullptr;
  const float* b_lg = p.has_bias ? p.b_lg : nullptr;
  const float* b_rp = p.has_bias ? p.b_rp : nullptr;
  const float* b_rg = p.has_bias ? p.b_rg : nullptr;
  const auto* wlp_u8 = static_cast<const uint8_t*>(p.w_lp);
  const bool w4_contig =
      (static_cast<const uint8_t*>(p.w_lg) == wlp_u8 + mat_bytes) &&
      (static_cast<const uint8_t*>(p.w_rp) == wlp_u8 + 2ULL * mat_bytes) &&
      (static_cast<const uint8_t*>(p.w_rg) == wlp_u8 + 3ULL * mat_bytes);
  const uint64_t avail4 = m_use + g_b;
  const uint64_t row4_bytes = static_cast<uint64_t>(p.L) * 4ULL * p.C_mid * 2ULL;

  // 2) Left & right gated projections -> [C_mid, np, np] planes via coalesced 32x64 tiled transpose.
  //    When weights are packed contiguously [4*C_mid, C_z], consolidate into [nr*L, 4*C_mid] GEMM
  //    + single packed4 gate+transpose pass (reads each x_n row ONCE instead of twice!).
  auto proj_branch_pair = [&](const void* wp, const void* wg,
                              const float* bp, const float* bg,
                              bf* buf0, bf* buf1, bf* dst_cll) -> int32_t {
    bf* p_dst = (buf0 < buf1) ? buf0 : buf1;
    bf* g_dst = (buf0 < buf1) ? buf1 : buf0;
    const bool w_contig =
        (static_cast<const uint8_t*>(wg) == static_cast<const uint8_t*>(wp) + mat_bytes);
    const bool c_contig = (buf0 != buf1);
    if (w_contig && c_contig) {
      const float alpha = 1.0f, beta = 0.0f;
      const long long stride_c = static_cast<long long>(g_dst - p_dst);
      const cublasStatus_t st = cublasGemmStridedBatchedEx(
          h, CUBLAS_OP_T, CUBLAS_OP_N,
          static_cast<int>(p.C_mid), static_cast<int>(L2), static_cast<int>(p.C_z),
          &alpha,
          wp, CUDA_R_16BF, static_cast<int>(p.C_z), static_cast<long long>(p.C_mid) * p.C_z,
          x_n, CUDA_R_16BF, static_cast<int>(p.C_z), 0LL,
          &beta,
          p_dst, CUDA_R_16BF, static_cast<int>(p.C_mid), stride_c,
          2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (st != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
    } else {
      int32_t r1 = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(L2), static_cast<int>(p.C_mid), static_cast<int>(p.C_z),
          x_n, static_cast<int>(p.C_z), wp, static_cast<int>(p.C_z), p_dst, static_cast<int>(p.C_mid));
      if (r1 != AFM_PF_OK) return r1;
      r1 = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(L2), static_cast<int>(p.C_mid), static_cast<int>(p.C_z),
          x_n, static_cast<int>(p.C_z), wg, static_cast<int>(p.C_z), g_dst, static_cast<int>(p.C_mid));
      if (r1 != AFM_PF_OK) return r1;
    }
    launch_trimul_gate_transpose(
        p_dst, g_dst, bp, bg, seq_mask_u8, pair_mask_2d, dst_cll, 0u, p.L, p.L, np, p.C_mid, stream);
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  };

  if (w4_contig && row4_bytes > 0ULL && avail4 >= row4_bytes) {
    const uint32_t r_chunk = static_cast<uint32_t>(
        std::min<uint64_t>(p.L, std::max<uint64_t>(1ULL, avail4 / row4_bytes)));
    const int n4 = static_cast<int>(4u * p.C_mid);
    for (uint32_t i0 = 0; i0 < p.L; i0 += r_chunk) {
      const uint32_t nr = std::min<uint32_t>(r_chunk, p.L - i0);
      const uint64_t np_toks = static_cast<uint64_t>(nr) * p.L;
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(np_toks), n4, static_cast<int>(p.C_z),
          x_n + static_cast<uint64_t>(i0) * p.L * p.C_z, static_cast<int>(p.C_z),
          p.w_lp, static_cast<int>(p.C_z),
          t_buf, n4);
      if (rc != AFM_PF_OK) return rc;
      launch_trimul_gate_transpose_packed4(
          t_buf, b_lp, b_lg, b_rp, b_rg, seq_mask_u8, pair_mask_2d,
          a_cll, b_cll, i0, nr, p.L, np, p.C_mid, stream);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  } else if (p.C_z >= p.C_mid) {
    // Left branch: b_cll and t_buf are both free and disjoint.
    rc = proj_branch_pair(p.w_lp, p.w_lg, b_lp, b_lg, b_cll, t_buf, a_cll);
    if (rc != AFM_PF_OK) return rc;
    // Right branch: t_buf and z_tmp are both free and disjoint.
    rc = proj_branch_pair(p.w_rp, p.w_rg, b_rp, b_rg, t_buf, z_tmp, b_cll);
    if (rc != AFM_PF_OK) return rc;
  } else {
    // General fallback when C_mid > C_z (e.g., C_z=64, C_mid=256): project in row chunks of L.
    const uint32_t r_chunk = static_cast<uint32_t>(
        std::min<uint64_t>(p.L, std::max<uint64_t>(1ULL, g_b / row_b)));
    auto proj_chunked = [&](const void* wp, const void* wg,
                            const float* bp, const float* bg, bf* dst_cll) -> int32_t {
      for (uint32_t i0 = 0; i0 < p.L; i0 += r_chunk) {
        const uint32_t nr = std::min<uint32_t>(r_chunk, p.L - i0);
        const uint64_t np_toks = static_cast<uint64_t>(nr) * p.L;
        int32_t r1 = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(np_toks), static_cast<int>(p.C_mid), static_cast<int>(p.C_z),
            x_n + static_cast<uint64_t>(i0) * p.L * p.C_z, static_cast<int>(p.C_z),
            wp, static_cast<int>(p.C_z), t_buf, static_cast<int>(p.C_mid));
        if (r1 != AFM_PF_OK) return r1;
        r1 = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(np_toks), static_cast<int>(p.C_mid), static_cast<int>(p.C_z),
            x_n + static_cast<uint64_t>(i0) * p.L * p.C_z, static_cast<int>(p.C_z),
            wg, static_cast<int>(p.C_z), z_tmp, static_cast<int>(p.C_mid));
        if (r1 != AFM_PF_OK) return r1;
        launch_trimul_gate_transpose(
            t_buf, z_tmp, bp, bg, seq_mask_u8, pair_mask_2d, dst_cll, i0, nr, p.L, np, p.C_mid, stream);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
      return AFM_PF_OK;
    };
    rc = proj_chunked(p.w_lp, p.w_lg, b_lp, b_lg, a_cll);
    if (rc != AFM_PF_OK) return rc;
    rc = proj_chunked(p.w_rp, p.w_rg, b_rp, b_rg, b_cll);
    if (rc != AFM_PF_OK) return rc;
  }

  // 3) Batched triangular contraction strictly in cuBLASLt (np x np x np, C_mid batches, FP32 accum).
  //    Outgoing: T[i, j] = sum_k A[i, k] B[j, k] => row-major A @ B^T => col-major B @ A^T
  //    Incoming: T[i, j] = sum_k A[k, i] B[k, j] => row-major A^T @ B => col-major B^T @ A
  const float alpha = 1.0f, beta = 0.0f;
  const long long stride = static_cast<long long>(np2);
  const cublasOperation_t op1 = p.outgoing ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op2 = p.outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
  const cublasStatus_t cst = cublasGemmStridedBatchedEx(
      h, op1, op2,
      static_cast<int>(np), static_cast<int>(np), static_cast<int>(np),
      &alpha,
      b_cll, CUDA_R_16BF, static_cast<int>(np), stride,
      a_cll, CUDA_R_16BF, static_cast<int>(np), stride,
      &beta,
      t_buf, CUDA_R_16BF, static_cast<int>(np), stride,
      static_cast<int>(p.C_mid),
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
  if (save_t_cll_out != nullptr) {
    if (np == p.L) {
      if (cudaMemcpyAsync(
              save_t_cll_out, t_buf, static_cast<size_t>(L2 * p.C_mid * 2ULL),
              cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
    } else {
      const dim3 ublock(32u, 8u, 1u);
      const dim3 ugrid((p.L + 31u) / 32u, (p.L + 7u) / 8u, std::min<uint32_t>(p.C_mid, 65535u));
      trimul_unpad_cll_to_saved_kernel<<<ugrid, ublock, 0, stream>>>(
          t_buf, static_cast<bf*>(save_t_cll_out), p.L, np, p.C_mid);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  }

  // 4) Fused transpose [C_mid, np, np] -> [L, L, C_mid] + CenterNorm/LN/RMSNorm directly into b_cll!
  if (pf_is_valid_wide_c(p.C_mid) && aligned16(b_cll)) {
    rc = launch_trimul_transpose_cll_to_llc_norm(
        t_buf, b_cll, p.L, np, p.C_mid, p.norm_kind, p.has_scale, p.has_offset,
        p.ln_out_s, p.ln_out_b, p.eps, stream);
    if (rc != AFM_PF_OK) return rc;
  } else {
    if (np != p.L) {
      // Unlikely non-multiple-of-64 C_mid with odd L>=127: compact [C_mid, np, np] -> [L2, C_mid].
      const dim3 block(32u, 8u, 1u);
      const dim3 grid(static_cast<unsigned>((L2 + 63ULL) / 64ULL),
                      static_cast<unsigned>((p.C_mid + 31u) / 32u), 1u);
      trimul_transpose_cll_to_llc_tiled_kernel<<<grid, block, 0, stream>>>(t_buf, a_cll, np2, p.C_mid);
    } else {
      const dim3 block(32u, 8u, 1u);
      const dim3 grid(static_cast<unsigned>((L2 + 63ULL) / 64ULL),
                      static_cast<unsigned>((p.C_mid + 31u) / 32u), 1u);
      trimul_transpose_cll_to_llc_tiled_kernel<<<grid, block, 0, stream>>>(t_buf, a_cll, L2, p.C_mid);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    rc = pf_norm_rows_launch(
        a_cll, b_cll, nullptr, L2, p.C_mid, p.norm_kind, p.has_scale, p.has_offset,
        p.ln_out_s, p.ln_out_b, p.eps, stream);
    if (rc != AFM_PF_OK) return rc;
  }

  // 5) Compute output gate t2 = x_n @ w_og^T into z_tmp (>= L2*C_z*2B — zero chunking even for C_mid < C_z!).
  //    Then run streaming BF16 output projection + fused preloaded residual/gate (eliminates p_out HBM!).
  //    Under COMP_HBM_STORAGE, quantize post-sigmoid t2 in-place to E4M3+UE8M0 (zero extra scratch!).
  const bool fused_out_ok =
      pf_is_valid_wide_c(p.C_z) && pf_is_valid_wide_c(p.C_mid) &&
      aligned16(z_in) && aligned16(z_out) && aligned16(p.w_op) &&
      aligned16(b_cll) && aligned16(z_tmp);
  if (fused_out_ok) {
    rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(L2), static_cast<int>(p.C_z), static_cast<int>(p.C_z),
        x_n, static_cast<int>(p.C_z), p.w_og, static_cast<int>(p.C_z),
        z_tmp, static_cast<int>(p.C_z));
    if (rc != AFM_PF_OK) return rc;

    if (p.comp_hbm_storage) {
      const uint32_t bpr = p.C_z >> 5;
      const uint64_t total_qblks = L2 * bpr;
      const unsigned qgrid = static_cast<unsigned>((total_qblks + 7ULL) / 8ULL);
      trimul_quant_gate_e4m3_inplace_kernel<<<qgrid, 256, 0, stream>>>(
          reinterpret_cast<uint8_t*>(z_tmp), p.b_og, total_qblks, bpr);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      launch_trimul_out_proj_fused(
          true, b_cll, static_cast<const bf*>(p.w_op), static_cast<const bf*>(z_in),
          reinterpret_cast<const uint8_t*>(z_tmp), p.b_op, nullptr,
          static_cast<bf*>(z_out), L2, p.C_z, p.C_mid, stream);
    } else {
      launch_trimul_out_proj_fused(
          false, b_cll, static_cast<const bf*>(p.w_op), static_cast<const bf*>(z_in),
          reinterpret_cast<const uint8_t*>(z_tmp), p.b_op, p.b_og,
          static_cast<bf*>(z_out), L2, p.C_z, p.C_mid, stream);
    }
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  // Fallback path for non-multiple-of-64 channels or unaligned buffers.
  rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(L2), static_cast<int>(p.C_z), static_cast<int>(p.C_mid),
      b_cll, static_cast<int>(p.C_mid), p.w_op, static_cast<int>(p.C_mid),
      z_tmp, static_cast<int>(p.C_z));
  if (rc != AFM_PF_OK) return rc;

  bf* g_out = reinterpret_cast<bf*>(a_cll);
  if (p.C_mid < p.C_z) {
    const uint32_t r_chunk = std::max<uint32_t>(
        1u, static_cast<uint32_t>((m_use / 2ULL) / (static_cast<uint64_t>(p.L) * p.C_z)));
    for (uint32_t i0 = 0; i0 < p.L; i0 += r_chunk) {
      const uint32_t nr = std::min<uint32_t>(r_chunk, p.L - i0);
      const uint64_t np_toks = static_cast<uint64_t>(nr) * p.L;
      const uint64_t off = static_cast<uint64_t>(i0) * p.L * p.C_z;
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(np_toks), static_cast<int>(p.C_z), static_cast<int>(p.C_z),
          x_n + off, static_cast<int>(p.C_z), p.w_og, static_cast<int>(p.C_z),
          a_cll, static_cast<int>(p.C_z));
      if (rc != AFM_PF_OK) return rc;
      launch_trimul_out_gate_res(
          static_cast<const bf*>(z_in) + off, z_tmp + off, a_cll, p.b_op, p.b_og,
          static_cast<bf*>(z_out) + off, np_toks, p.C_z, stream);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
    return AFM_PF_OK;
  }

  rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(L2), static_cast<int>(p.C_z), static_cast<int>(p.C_z),
      x_n, static_cast<int>(p.C_z), p.w_og, static_cast<int>(p.C_z),
      g_out, static_cast<int>(p.C_z));
  if (rc != AFM_PF_OK) return rc;

  launch_trimul_out_gate_res(
      static_cast<const bf*>(z_in), z_tmp, g_out, p.b_op, p.b_og,
      static_cast<bf*>(z_out), L2, p.C_z, stream);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_trimul_fwd_launch(
    const PfTriMulParams& p,
    const void* z_in,
    void* z_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  return pf_trimul_fwd_impl(
      p, z_in, z_out, nullptr, seq_mask_u8, pair_mask_2d,
      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
}

int32_t pf_trimul_fwd_save_tcll_launch(
    const PfTriMulParams& p,
    const void* z_in,
    void* z_out,
    void* save_t_cll_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  return pf_trimul_fwd_impl(
      p, z_in, z_out, save_t_cll_out, seq_mask_u8, pair_mask_2d,
      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
}

int32_t pf_trimul_fwd_ctr_only_launch(
    const PfTriMulParams& p,
    const void* z_in,
    void* ctr_out_cll,
    uint32_t* out_np,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.L == 0u || p.C_z == 0u || p.C_mid == 0u) return AFM_PF_OK;
  if (!z_in || !ctr_out_cll || !out_np || !scratch) return AFM_PF_ERR_INVALID_ARG;
  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint64_t z_b = pf_align256(L2 * p.C_z * 2ULL);
  const uint64_t row_b = 2ULL * static_cast<uint64_t>(p.L) * p.C_mid;
  const uint64_t g_b = std::max(z_b, pf_align256(row_b));
  uint64_t np = p.L;
  uint64_t m_b = pf_align256(np * np * p.C_mid * 2ULL);
  if ((p.L & 7u) != 0u) {
    const uint64_t np8 = (static_cast<uint64_t>(p.L) + 7ULL) & ~7ULL;
    const uint64_t m8_b = pf_align256(np8 * np8 * p.C_mid * 2ULL);
    if (scratch_bytes >= z_b + g_b + 2ULL * m8_b) {
      np = np8;
      m_b = m8_b;
    }
  }
  if (scratch_bytes < z_b + g_b + 2ULL * m_b) return AFM_PF_ERR_OOM;

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* x_n = reinterpret_cast<bf*>(ws); ws += z_b;
  bf* a_cll = reinterpret_cast<bf*>(ws); ws += m_b;
  bf* b_cll = reinterpret_cast<bf*>(ws); ws += m_b;
  bf* z_tmp = reinterpret_cast<bf*>(ws);

  int32_t rc = pf_norm_rows_launch(
      z_in, x_n, nullptr, L2, p.C_z, p.norm_kind, p.has_scale, p.has_offset,
      p.ln_in_s, p.ln_in_b, p.eps, stream);
  if (rc != AFM_PF_OK) return rc;

  const uint64_t mat_bytes = static_cast<uint64_t>(p.C_mid) * p.C_z * 2ULL;
  const float* b_lp = p.has_bias ? p.b_lp : nullptr;
  const float* b_lg = p.has_bias ? p.b_lg : nullptr;
  const float* b_rp = p.has_bias ? p.b_rp : nullptr;
  const float* b_rg = p.has_bias ? p.b_rg : nullptr;
  const auto* wlp_u8 = static_cast<const uint8_t*>(p.w_lp);
  const bool w4_contig =
      (static_cast<const uint8_t*>(p.w_lg) == wlp_u8 + mat_bytes) &&
      (static_cast<const uint8_t*>(p.w_rp) == wlp_u8 + 2ULL * mat_bytes) &&
      (static_cast<const uint8_t*>(p.w_rg) == wlp_u8 + 3ULL * mat_bytes);
  const uint64_t row4_bytes = static_cast<uint64_t>(p.L) * 4ULL * p.C_mid * 2ULL;

  // Accept ANY relative pointer order between ctr_out_cll and scratch buffers (incl. Seam-1
  // layout where ctr_out_cll < b_cll/z_tmp) by always placing batch 0 at the lower address.
  auto proj_branch_pair = [&](const void* wp, const void* wg,
                              const float* bp, const float* bg,
                              bf* buf0, bf* buf1, bf* dst_cll) -> int32_t {
    bf* p_dst = (buf0 < buf1) ? buf0 : buf1;
    bf* g_dst = (buf0 < buf1) ? buf1 : buf0;
    const bool w_contig =
        (static_cast<const uint8_t*>(wg) == static_cast<const uint8_t*>(wp) + mat_bytes);
    const bool c_contig = (buf0 != buf1);
    if (w_contig && c_contig) {
      const float alpha = 1.0f, beta = 0.0f;
      const long long stride_c = static_cast<long long>(g_dst - p_dst);
      const cublasStatus_t st = cublasGemmStridedBatchedEx(
          h, CUBLAS_OP_T, CUBLAS_OP_N,
          static_cast<int>(p.C_mid), static_cast<int>(L2), static_cast<int>(p.C_z),
          &alpha,
          wp, CUDA_R_16BF, static_cast<int>(p.C_z), static_cast<long long>(p.C_mid) * p.C_z,
          x_n, CUDA_R_16BF, static_cast<int>(p.C_z), 0LL,
          &beta,
          p_dst, CUDA_R_16BF, static_cast<int>(p.C_mid), stride_c,
          2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (st != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
    } else {
      int32_t r1 = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(L2), static_cast<int>(p.C_mid), static_cast<int>(p.C_z),
          x_n, static_cast<int>(p.C_z), wp, static_cast<int>(p.C_z), p_dst, static_cast<int>(p.C_mid));
      if (r1 != AFM_PF_OK) return r1;
      r1 = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(L2), static_cast<int>(p.C_mid), static_cast<int>(p.C_z),
          x_n, static_cast<int>(p.C_z), wg, static_cast<int>(p.C_z), g_dst, static_cast<int>(p.C_mid));
      if (r1 != AFM_PF_OK) return r1;
    }
    launch_trimul_gate_transpose(
        p_dst, g_dst, bp, bg, seq_mask_u8, pair_mask_2d, dst_cll, 0u, p.L, p.L, np, p.C_mid, stream);
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  };
  if (p.C_z < p.C_mid) return AFM_PF_ERR_INVALID_ARG;
  if (w4_contig && row4_bytes > 0ULL && g_b >= 2ULL * m_b && g_b >= row4_bytes) {
    const uint32_t r_chunk = static_cast<uint32_t>(
        std::min<uint64_t>(p.L, std::max<uint64_t>(1ULL, g_b / row4_bytes)));
    const int n4 = static_cast<int>(4u * p.C_mid);
    for (uint32_t i0 = 0; i0 < p.L; i0 += r_chunk) {
      const uint32_t nr = std::min<uint32_t>(r_chunk, p.L - i0);
      const uint64_t np_toks = static_cast<uint64_t>(nr) * p.L;
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(np_toks), n4, static_cast<int>(p.C_z),
          x_n + static_cast<uint64_t>(i0) * p.L * p.C_z, static_cast<int>(p.C_z),
          p.w_lp, static_cast<int>(p.C_z), z_tmp, n4);
      if (rc != AFM_PF_OK) return rc;
      launch_trimul_gate_transpose_packed4(
          z_tmp, b_lp, b_lg, b_rp, b_rg, seq_mask_u8, pair_mask_2d,
          a_cll, b_cll, i0, nr, p.L, np, p.C_mid, stream);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  } else {
    rc = proj_branch_pair(p.w_lp, p.w_lg, b_lp, b_lg, b_cll, static_cast<bf*>(ctr_out_cll), a_cll);
    if (rc != AFM_PF_OK) return rc;
    rc = proj_branch_pair(p.w_rp, p.w_rg, b_rp, b_rg, z_tmp, static_cast<bf*>(ctr_out_cll), b_cll);
    if (rc != AFM_PF_OK) return rc;
  }

  const float alpha = 1.0f, beta = 0.0f;
  const long long stride = static_cast<long long>(np) * np;
  const cublasOperation_t op1 = p.outgoing ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op2 = p.outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
  const cublasStatus_t cst = cublasGemmStridedBatchedEx(
      h, op1, op2,
      static_cast<int>(np), static_cast<int>(np), static_cast<int>(np),
      &alpha,
      b_cll, CUDA_R_16BF, static_cast<int>(np), stride,
      a_cll, CUDA_R_16BF, static_cast<int>(np), stride,
      &beta,
      ctr_out_cll, CUDA_R_16BF, static_cast<int>(np), stride,
      static_cast<int>(p.C_mid),
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
  *out_np = static_cast<uint32_t>(np);
  return AFM_PF_OK;
}

int32_t pf_trimul_fwd_ctr_only_from_ab_backend(
    uint32_t L, uint32_t C_mid, uint8_t outgoing, uint32_t np,
    const void* a_cll_in, const void* b_cll_in, void* ctr_out_cll,
    void* cublas_ws, uint64_t cublas_ws_bytes, int dev, void* stream) noexcept {
  if (L == 0u || C_mid == 0u || np == 0u) return AFM_PF_OK;
  if (!a_cll_in || !b_cll_in || !ctr_out_cll || np < L) return AFM_PF_ERR_INVALID_ARG;
  PfScopedCublas blas(dev, static_cast<cudaStream_t>(stream), cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();
  const float alpha = 1.0f, beta = 0.0f;
  const long long stride = static_cast<long long>(np) * np;
  const cublasOperation_t op1 = outgoing ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op2 = outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
  const cublasStatus_t cst = cublasGemmStridedBatchedEx(
      h, op1, op2,
      static_cast<int>(np), static_cast<int>(np), static_cast<int>(np),
      &alpha,
      b_cll_in, CUDA_R_16BF, static_cast<int>(np), stride,
      a_cll_in, CUDA_R_16BF, static_cast<int>(np), stride,
      &beta,
      ctr_out_cll, CUDA_R_16BF, static_cast<int>(np), stride,
      static_cast<int>(C_mid),
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return (cst == CUBLAS_STATUS_SUCCESS) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_trimul_fwd_from_ab_launch(
    const PfTriMulParams& p,
    const void* z_in,
    const void* a_cll_in,
    const void* b_cll_in,
    uint32_t np,
    void* z_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.L == 0u || p.C_z == 0u || p.C_mid == 0u) return AFM_PF_OK;
  if (!z_in || !a_cll_in || !b_cll_in || !z_out || !scratch) return AFM_PF_ERR_INVALID_ARG;
  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint64_t np2 = static_cast<uint64_t>(np) * np;
  uint64_t z_b = 0ULL, m_b = 0ULL, z2_b = 0ULL, z3_b = 0ULL, ab_tail = 0ULL;
  auto chk_mul = [](uint64_t a, uint64_t b, uint64_t* out) noexcept -> bool {
    if (a != 0ULL && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
  };
  auto chk_add = [](uint64_t a, uint64_t b, uint64_t* out) noexcept -> bool {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
  };
  auto chk_align256 = [](uint64_t v, uint64_t* out) noexcept -> bool {
    const uint64_t rem = v & 255ULL;
    if (rem == 0ULL) { *out = v; return true; }
    if (256ULL - rem > UINT64_MAX - v) return false;
    *out = v + (256ULL - rem);
    return true;
  };
  uint64_t z_tmp_mul = 0ULL, m_tmp_mul = 0ULL;
  if (!chk_mul(L2, p.C_z, &z_tmp_mul) || !chk_mul(z_tmp_mul, 2ULL, &z_b) || !chk_align256(z_b, &z_b) ||
      !chk_mul(np2, p.C_mid, &m_tmp_mul) || !chk_mul(m_tmp_mul, 2ULL, &m_b) || !chk_align256(m_b, &m_b) ||
      !chk_mul(z_b, 2ULL, &z2_b) || !chk_mul(z_b, 3ULL, &z3_b) ||
      !chk_add(z2_b, m_b, &ab_tail)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  // t_buf aliases the LN_in(z_in) scratch buffer after contraction transpose, so require max(2*z_b+m_b, 3*z_b) BEFORE launching contraction.
  const uint64_t need = std::max(ab_tail, z3_b);
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* x_n = reinterpret_cast<bf*>(ws); ws += z_b;
  bf* z_tmp = reinterpret_cast<bf*>(ws); ws += z_b;
  bf* t_buf = reinterpret_cast<bf*>(ws);
  bf* t_llc = reinterpret_cast<bf*>(x_n);

  const float alpha = 1.0f, beta = 0.0f;
  const long long stride = static_cast<long long>(np2);
  const cublasOperation_t op1 = p.outgoing ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op2 = p.outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
  const cublasStatus_t cst = cublasGemmStridedBatchedEx(
      h, op1, op2,
      static_cast<int>(np), static_cast<int>(np), static_cast<int>(np),
      &alpha,
      b_cll_in, CUDA_R_16BF, static_cast<int>(np), stride,
      a_cll_in, CUDA_R_16BF, static_cast<int>(np), stride,
      &beta,
      t_buf, CUDA_R_16BF, static_cast<int>(np), stride,
      static_cast<int>(p.C_mid),
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;

  if (!(pf_is_valid_wide_c(p.C_mid) && pf_is_valid_wide_c(p.C_z) && p.C_mid <= p.C_z &&
        aligned16(t_llc) && aligned16(z_in) && aligned16(z_out) && aligned16(p.w_op) &&
        aligned16(z_tmp))) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  int32_t rc = launch_trimul_transpose_cll_to_llc_norm(
      t_buf, t_llc, p.L, np, p.C_mid, p.norm_kind, p.has_scale, p.has_offset,
      p.ln_out_s, p.ln_out_b, p.eps, stream);
  if (rc != AFM_PF_OK) return rc;

  // t_buf has >= z_b bytes guaranteed by the pre-contraction scratch check above.
  rc = pf_norm_rows_launch(
      z_in, t_buf, nullptr, L2, p.C_z, p.norm_kind, p.has_scale, p.has_offset,
      p.ln_in_s, p.ln_in_b, p.eps, stream);
  if (rc != AFM_PF_OK) return rc;
  rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(L2), static_cast<int>(p.C_z), static_cast<int>(p.C_z),
      t_buf, static_cast<int>(p.C_z), p.w_og, static_cast<int>(p.C_z),
      z_tmp, static_cast<int>(p.C_z));
  if (rc != AFM_PF_OK) return rc;

  if (p.comp_hbm_storage) {
    const uint32_t bpr = p.C_z >> 5;
    const uint64_t total_qblks = L2 * bpr;
    const unsigned qgrid = static_cast<unsigned>((total_qblks + 7ULL) / 8ULL);
    trimul_quant_gate_e4m3_inplace_kernel<<<qgrid, 256, 0, stream>>>(
        reinterpret_cast<uint8_t*>(z_tmp), p.b_og, total_qblks, bpr);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    launch_trimul_out_proj_fused(
        true, t_llc, static_cast<const bf*>(p.w_op), static_cast<const bf*>(z_in),
        reinterpret_cast<const uint8_t*>(z_tmp), p.b_op, nullptr,
        static_cast<bf*>(z_out), L2, p.C_z, p.C_mid, stream);
  } else {
    launch_trimul_out_proj_fused(
        false, t_llc, static_cast<const bf*>(p.w_op), static_cast<const bf*>(z_in),
        reinterpret_cast<const uint8_t*>(z_tmp), p.b_op, p.b_og,
        static_cast<bf*>(z_out), L2, p.C_z, p.C_mid, stream);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_triattn_fwd_launch(
    const PfTriAttnParams& p,
    const void* z_in,
    void* z_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.L == 0u || p.C_z == 0u || p.H_tri == 0u || p.D_tri == 0u) return AFM_PF_OK;
  if (p.D_tri > 64u) return AFM_PF_ERR_INVALID_ARG;
  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint32_t bias_ld = pf_triattn_bias_ld(p.L);
  auto chk_mul = [](uint64_t a, uint64_t b, uint64_t* out) noexcept -> bool {
    if (a != 0ULL && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
  };
  auto chk_add = [](uint64_t a, uint64_t b, uint64_t* out) noexcept -> bool {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
  };
  auto chk_align256 = [](uint64_t v, uint64_t* out) noexcept -> bool {
    const uint64_t rem = v & 255ULL;
    if (rem == 0ULL) { *out = v; return true; }
    if (256ULL - rem > UINT64_MAX - v) return false;
    *out = v + (256ULL - rem);
    return true;
  };
  uint64_t hd_u64 = 0ULL;
  if (!chk_mul(p.H_tri, p.D_tri, &hd_u64) || hd_u64 > UINT32_MAX) {
    return AFM_PF_ERR_OVERFLOW;
  }
  const uint32_t HD = static_cast<uint32_t>(hd_u64);
  const uint64_t o_c = std::max<uint64_t>(p.C_z, hd_u64);
  uint64_t z_b = 0ULL, o_b = 0ULL, qkvg_b = 0ULL, bias_b = 0ULL, bias_pad_b = 0ULL, need = 0ULL;
  uint64_t t0 = 0ULL, t1 = 0ULL, t2 = 0ULL, t3 = 0ULL, t4 = 0ULL;
  if (!chk_mul(L2, p.C_z, &t0) || !chk_mul(t0, 2ULL, &z_b) || !chk_align256(z_b, &z_b) ||
      !chk_mul(L2, o_c, &t1) || !chk_mul(t1, 2ULL, &o_b) || !chk_align256(o_b, &o_b) ||
      !chk_mul(L2, 4ULL * hd_u64, &t2) || !chk_mul(t2, 2ULL, &qkvg_b) || !chk_align256(qkvg_b, &qkvg_b) ||
      !chk_mul(L2, p.H_tri, &t3) || !chk_mul(t3, 2ULL, &bias_b) || !chk_align256(bias_b, &bias_b) ||
      !chk_mul(static_cast<uint64_t>(p.H_tri) * p.L, bias_ld, &t4) ||
      !chk_mul(t4, 2ULL, &bias_pad_b) || !chk_align256(bias_pad_b, &bias_pad_b) ||
      !chk_add(z_b, o_b, &need) || !chk_add(need, qkvg_b, &need) || !chk_add(need, bias_b, &need)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* x_n = reinterpret_cast<bf*>(ws);
  ws += z_b;
  bf* o_buf = reinterpret_cast<bf*>(ws);
  ws += o_b;
  bf* qkvg = reinterpret_cast<bf*>(ws);
  ws += qkvg_b;
  bf* b_llh = reinterpret_cast<bf*>(ws);

  // Fast Tensor-Core head-major Flash-TriAttn path for D_tri in {16, 32, 64}, HD <= C_z, 16B-aligned.
  // Eliminates BOTH full 75.5 MB axis-01 HBM transposes on ending=1 AND stride-8 bias loads!
  const bool tc_ok =
      (p.D_tri == 16u || p.D_tri == 32u || p.D_tri == 64u) &&
      (HD <= p.C_z) &&
      ((HD & 7u) == 0u) &&
      ((p.C_z & 7u) == 0u) &&
      (p.L <= 65535u) && (p.H_tri <= 65535u) &&
      aligned16(z_in) && aligned16(z_out) && aligned16(qkvg);

  if (tc_ok) {
    const uint64_t plane_elems = L2 * HD;
    bf* q_buf = qkvg;
    bf* k_buf = qkvg + plane_elems;
    bf* v_buf = qkvg + 2ULL * plane_elems;
    bf* g_buf = qkvg + 3ULL * plane_elems;
    const uint8_t trans_bias = (p.ending && !p.end_bias_no_transpose) ? 1u : 0u;

    // 1) Fused LN/RMSNorm/Identity + W_b -> head-major padded [H, L, bias_ld] bias!
    //    If bias_pad_b fits in bias_b slot, keep b_hll there and write attn_out -> o_buf;
    //    otherwise alias b_hll into o_buf (proven bias_pad_b <= z_b for all D>=16, HD<=C_z!)
    //    and write attn_out -> x_n (zero extra scratch!).
    const bool use_fused_bias =
        (p.H_tri <= 16u) && (p.C_z >= 64u) && (p.C_z <= 512u) && ((p.C_z & 63u) == 0u) &&
        aligned16(p.w_b);
    const bool bias_in_b_slot = use_fused_bias && (bias_pad_b <= bias_b);
    bf* b_hll = bias_in_b_slot ? b_llh : o_buf;
    bf* attn_out = bias_in_b_slot ? o_buf : x_n;
    bf* wo_out = bias_in_b_slot ? x_n : o_buf;

    if (use_fused_bias) {
      const unsigned ngrid = static_cast<unsigned>((L2 + 31ULL) / 32ULL);
      ln_norm_heads_bias_kernel<<<ngrid, 256, 0, stream>>>(
          static_cast<const bf*>(z_in), x_n, b_hll,
          p.ln_s, p.ln_b, static_cast<const bf*>(p.w_b),
          p.L, bias_ld, p.C_z, p.H_tri, p.norm_kind, p.has_scale, p.has_offset,
          trans_bias, p.eps);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      int32_t rc = pf_norm_rows_launch(
          z_in, x_n, nullptr, L2, p.C_z, p.norm_kind, p.has_scale, p.has_offset,
          p.ln_s, p.ln_b, p.eps, stream);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(L2), static_cast<int>(p.H_tri), static_cast<int>(p.C_z),
          x_n, static_cast<int>(p.C_z), p.w_b, static_cast<int>(p.C_z),
          b_llh, static_cast<int>(p.H_tri));
      if (rc != AFM_PF_OK) return rc;
      const uint64_t b_total = static_cast<uint64_t>(p.H_tri) * p.L * bias_ld;
      pack_bias_llh_to_hll_pad_kernel<<<grid_256(b_total), 256, 0, stream>>>(
          b_llh, b_hll, p.L, bias_ld, p.H_tri, trans_bias);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }

    // 2) Dense [L, L, HD] projections for Q, K, V, G straight from untransposed x_n!
    //    (ZERO axis-01 HBM transpose on ending==1!)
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
          static_cast<int>(HD), static_cast<int>(L2), static_cast<int>(p.C_z),
          &alpha,
          p.w_q, CUDA_R_16BF, static_cast<int>(p.C_z), static_cast<long long>(HD) * p.C_z,
          x_n, CUDA_R_16BF, static_cast<int>(p.C_z), 0LL,
          &beta,
          qkvg, CUDA_R_16BF, static_cast<int>(HD), static_cast<long long>(plane_elems),
          4, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (st != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
    } else {
      const void* ws_qkvg[4] = {p.w_q, p.w_k, p.w_v, p.w_g};
      for (int t = 0; t < 4; ++t) {
        int32_t rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(L2), static_cast<int>(HD), static_cast<int>(p.C_z),
            x_n, static_cast<int>(p.C_z), ws_qkvg[t], static_cast<int>(p.C_z),
            qkvg + static_cast<uint64_t>(t) * plane_elems, static_cast<int>(HD));
        if (rc != AFM_PF_OK) return rc;
      }
    }

    // 3) Head-major 16B cp.async Flash-TriAttn (D in {16, 32, 64}, arbitrary H_tri).
    const float scale_log2 = (1.0f / sqrtf(static_cast<float>(p.D_tri))) * kLog2E;
    const float* bg_ptr = (p.has_bias && p.b_g) ? p.b_g : nullptr;
    const dim3 agrid((p.L + 63u) / 64u, p.H_tri, p.L);

#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID >= 120)
    if (p.D_tri == 32u) {
      if (p.ending) {
        sm120a_triattn::triattn_hm_sm120a_kernel<32, true><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, bg_ptr, seq_mask_u8, pair_mask_2d,
            attn_out, p.L, p.H_tri, scale_log2);
      } else {
        sm120a_triattn::triattn_c256_d32_bk64_sm120a_kernel<false><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, bg_ptr, seq_mask_u8, pair_mask_2d,
            attn_out, p.L, p.H_tri, scale_log2);
      }
    } else if (p.D_tri == 64u) {
      if (p.ending) {
        sm120a_triattn::triattn_hm_sm120a_kernel<64, true><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, bg_ptr, seq_mask_u8, pair_mask_2d,
            attn_out, p.L, p.H_tri, scale_log2);
      } else {
        sm120a_triattn::triattn_hm_sm120a_kernel<64, false><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, bg_ptr, seq_mask_u8, pair_mask_2d,
            attn_out, p.L, p.H_tri, scale_log2);
      }
    } else {
      if (p.ending) {
        triattn_tc_tiled_fwd_kernel<16, true><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, bg_ptr, seq_mask_u8, pair_mask_2d,
            attn_out, p.L, p.H_tri, scale_log2);
      } else {
        triattn_tc_tiled_fwd_kernel<16, false><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, bg_ptr, seq_mask_u8, pair_mask_2d,
            attn_out, p.L, p.H_tri, scale_log2);
      }
    }
#else
    if (p.D_tri == 32u) {
      if (p.ending) {
        triattn_tc_tiled_fwd_kernel<32, true><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, bg_ptr, seq_mask_u8, pair_mask_2d,
            attn_out, p.L, p.H_tri, scale_log2);
      } else {
        triattn_tc_tiled_fwd_kernel<32, false><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, bg_ptr, seq_mask_u8, pair_mask_2d,
            attn_out, p.L, p.H_tri, scale_log2);
      }
    } else if (p.D_tri == 64u) {
      if (p.ending) {
        triattn_tc_tiled_fwd_kernel<64, true><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, bg_ptr, seq_mask_u8, pair_mask_2d,
            attn_out, p.L, p.H_tri, scale_log2);
      } else {
        triattn_tc_tiled_fwd_kernel<64, false><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, bg_ptr, seq_mask_u8, pair_mask_2d,
            attn_out, p.L, p.H_tri, scale_log2);
      }
    } else {
      if (p.ending) {
        triattn_tc_tiled_fwd_kernel<16, true><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, bg_ptr, seq_mask_u8, pair_mask_2d,
            attn_out, p.L, p.H_tri, scale_log2);
      } else {
        triattn_tc_tiled_fwd_kernel<16, false><<<agrid, 128, 0, stream>>>(
            q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, bg_ptr, seq_mask_u8, pair_mask_2d,
            attn_out, p.L, p.H_tri, scale_log2);
      }
    }
#endif
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    // 4) Output projection + optional b_o + residual add directly in [i, j, C_z] order!
    //    (ZERO output axis-01 HBM transpose on ending==1!)
    //    When b_o == nullptr and z_out == z_in, fuse beta=1.0f directly into z_out (eliminates
    //    wo_out write + pf_gated_residual_launch HBM round-trip; masked attn rows emit 0.0f so
    //    invalid z_in residuals are preserved automatically).
    const float* bo_ptr = (p.has_bias && p.b_o) ? p.b_o : nullptr;
    if (bo_ptr == nullptr && z_out == z_in) {
      return pf_rm_gemm_nt_bf16(
          h, static_cast<int>(L2), static_cast<int>(p.C_z), static_cast<int>(HD),
          attn_out, static_cast<int>(HD), p.w_o, static_cast<int>(HD),
          z_out, static_cast<int>(p.C_z), 1.0f, 1.0f);
    }
    int32_t rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(L2), static_cast<int>(p.C_z), static_cast<int>(HD),
        attn_out, static_cast<int>(HD), p.w_o, static_cast<int>(HD),
        wo_out, static_cast<int>(p.C_z));
    if (rc != AFM_PF_OK) return rc;
    return pf_gated_residual_launch(
        z_in, wo_out, bo_ptr, nullptr, nullptr,
        z_out, L2, p.C_z, stream);
  }

  // Fallback path for non-standard D_tri or HD > C_z.
  int32_t rc = pf_norm_rows_launch(
      z_in, x_n, nullptr, L2, p.C_z, p.norm_kind, p.has_scale, p.has_offset,
      p.ln_s, p.ln_b, p.eps, stream);
  if (rc != AFM_PF_OK) return rc;

  // Fallback path for non-standard D_tri or HD > C_z.
  const int ld_qkvg = static_cast<int>(4u * HD);
  const void* ws_qkvg[4] = {p.w_q, p.w_k, p.w_v, p.w_g};
  for (int t = 0; t < 4; ++t) {
    rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(L2), static_cast<int>(HD), static_cast<int>(p.C_z),
        x_n, static_cast<int>(p.C_z), ws_qkvg[t], static_cast<int>(p.C_z),
        qkvg + static_cast<uint64_t>(t) * HD, ld_qkvg);
    if (rc != AFM_PF_OK) return rc;
  }
  if (p.has_bias && p.b_g) {
    add_g_bias_ta_kernel<<<grid_256(L2 * HD), 256, 0, stream>>>(qkvg, p.b_g, L2, HD);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(L2), static_cast<int>(p.H_tri), static_cast<int>(p.C_z),
      x_n, static_cast<int>(p.C_z), p.w_b, static_cast<int>(p.C_z),
      b_llh, static_cast<int>(p.H_tri));
  if (rc != AFM_PF_OK) return rc;

  const float scale = 1.0f / sqrtf(static_cast<float>(p.D_tri));
  const uint64_t qrows = L2 * p.H_tri;
  triattn_c256_kernel<<<static_cast<unsigned>((qrows + 3ULL) / 4ULL), 128, 0, stream>>>(
      qkvg, b_llh, seq_mask_u8, pair_mask_2d, o_buf,
      p.L, p.H_tri, p.D_tri, p.ending, p.end_bias_no_transpose, scale, p.mask_bias);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  const float* bo_ptr = (p.has_bias && p.b_o) ? p.b_o : nullptr;
  if (bo_ptr == nullptr && z_out == z_in) {
    return pf_rm_gemm_nt_bf16(
        h, static_cast<int>(L2), static_cast<int>(p.C_z), static_cast<int>(HD),
        o_buf, static_cast<int>(HD), p.w_o, static_cast<int>(HD),
        z_out, static_cast<int>(p.C_z), 1.0f, 1.0f);
  }
  rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(L2), static_cast<int>(p.C_z), static_cast<int>(HD),
      o_buf, static_cast<int>(HD), p.w_o, static_cast<int>(HD),
      x_n, static_cast<int>(p.C_z));
  if (rc != AFM_PF_OK) return rc;

  return pf_gated_residual_launch(
      z_in, x_n, bo_ptr, nullptr, nullptr,
      z_out, L2, p.C_z, stream);
}

}  // namespace ariax_formers::pf
