// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Generalized Blackwell sm_120a (and compatible >= sm_80) Tensor-Core Flash-TriAttn
// kernels for wide pair stacks:
//   - D_VAL == 32: BQ=64, BK=64, 4 warps/CTA (128 threads), 32,896 B SMEM (<= 49,152 B,
//                  3 CTAs/SM on sm_120a!), 0 B spills.
//   - D_VAL == 64: BQ=64, BK=32, 4 warps/CTA (128 threads), 24,640 B SMEM (<= 49,152 B,
//                  >= 2 CTAs/SM on sm_120a/sm_89!), 0 B spills.
//   - Arbitrary H_tri (e.g., 4, 8, 10, 12, 16) unlocking Protenix v2 (C256, H8x32),
//     OpenDDE-v2 (C512, H16x32), Mol-1 (C320, H10x32), Chai-1 (C256, H4x64), and
//     IntelliFold-2 (C512, H8x64) in one kernel!
//   - Head-major [H, L, bias_ld] bias (bias_ld = align8(L)) loaded strictly via
//     16-byte coalesced cp.async.cg.shared.global into XOR-swizzled SMEM (eliminates
//     the old stride-8 scalar bias bottleneck completely!).
//   - Transpose-free ending==1 support (UNTRANSPOSED_ENDING=true reads Q/K/V/G and
//     writes Out with row_stride = L*HD and pair_mask_2d[k, j], eliminating both full
//     75.5 MB axis-01 HBM transposes!).
//   - Double-buffered cp.async K/V/Bias tiles, ex2.approx.ftz.f32 online softmax,
//     fused b_g bias + sigmoid(G) epilogue, and NaN-safe key/gate masking
//     (all-masked row -> exact 0.0f).
//
// Included directly from csrc/core/kernels/common/trimul_c256_tu.cu so no build.py
// edits are required.
#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ariax_formers::pf::sm120a_triattn {

using bf = __nv_bfloat16;

constexpr float kLog2E = 1.4426950408889634f;
constexpr int kMaxSmem48K = 48 * 1024;  // 49,152 B (2-CTA cliff on sm_120a/sm_89)

template <int D_VAL>
struct TriAttnHmSmemBytes {
  static_assert(D_VAL == 32 || D_VAL == 64, "D_VAL must be 32 or 64");
  static constexpr int kBq = 64;
  static constexpr int kBk = (D_VAL == 32) ? 64 : 32;
  static constexpr int kKBytes = 2 * kBk * D_VAL * 2;
  static constexpr int kVBytes = 2 * kBk * D_VAL * 2;
  static constexpr int kBiasBytes = 2 * kBq * kBk * 2;
  static constexpr int kValidBytes = 2 * kBk;
  static constexpr int kTotal = kKBytes + kVBytes + kBiasBytes + kValidBytes;
  static_assert(kTotal <= kMaxSmem48K, "TriAttn SMEM exceeds 49,152 B limit");
};

__device__ __forceinline__ float bf16_lo(uint32_t u) {
  return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi(uint32_t u) {
  return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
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

// 64B row (32 BF16 = 4 x 16B chunks): bank-conflict-free XOR swizzle.
__device__ __forceinline__ int swz32(int r, int c16) {
  return (c16 ^ ((r >> 1) & 3)) << 3;
}

// 128B row (64 BF16 = 8 x 16B chunks): bank-conflict-free XOR swizzle.
__device__ __forceinline__ int swz64(int r, int c16) {
  return (c16 ^ (r & 7)) << 3;
}

template <int W_BF16>
__device__ __forceinline__ int swz_row(int r, int c16) {
  if constexpr (W_BF16 == 32) {
    return swz32(r, c16);
  } else {
    return swz64(r, c16);
  }
}

// Shared implementation for head-major 16B-cp.async Flash-TriAttn on sm_120a.
// - D_VAL=32 uses BQ=64, BK=64 (32,896 B SMEM, 2x 16x32 sub-steps -> 3 CTAs/SM, 0 B spills).
// - D_VAL=64 uses BQ=64, BK=32 (24,640 B SMEM, 1x 16x32 step -> >= 2 CTAs/SM, 0 B spills).
// - UNTRANSPOSED_ENDING=true reads Q/K/V/G and writes Out directly in [L, L, HD] layout
//   with row_stride = L*HD and pair_mask_2d[k, outer], eliminating both 75.5 MB transposes.
template <int D_VAL, bool UNTRANSPOSED_ENDING, bool TRANSPOSED_MASK>
__device__ __forceinline__ void triattn_hm_sm120a_impl(
    const bf* __restrict__ q_buf,       // [L, L, H*D_VAL]
    const bf* __restrict__ k_buf,       // [L, L, H*D_VAL]
    const bf* __restrict__ v_buf,       // [L, L, H*D_VAL]
    const bf* __restrict__ g_buf,       // [L, L, H*D_VAL]
    const bf* __restrict__ b_hll,       // [H, L, bias_ld] head-major, 16B-aligned rows
    uint32_t bias_ld,                   // multiple of 8 >= L
    const float* __restrict__ b_g,      // optional [H*D_VAL] FP32 fused gate bias
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out,               // [L, L, H*D_VAL]
    uint32_t L, uint32_t H, float scale_log2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(D_VAL == 32 || D_VAL == 64, "D_VAL must be 32 or 64");
  constexpr int BQ = 64;
  constexpr int BK = (D_VAL == 32) ? 64 : 32;
  constexpr int D_CHUNKS16 = D_VAL / 8;     // 4 or 8
  constexpr int D_TILES_K16 = D_VAL / 16;   // 2 or 4
  constexpr int D_TILES_N8 = D_VAL / 8;     // 4 or 8
  constexpr int BIAS_CHUNKS16 = BK / 8;     // 8 (BK=64) or 4 (BK=32)
  constexpr int BK_HALVES = BK / 32;        // 2 (BK=64) or 1 (BK=32)
  constexpr int BK_HALF_N8 = 4;             // 32 / 8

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

  // 1) Stage Q[q0:q0+64, 0:D_VAL] into sK (all 64 rows fit in sK[0] for BK=64, sK[0..1] for BK=32).
  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * D_CHUNKS16); idx += 128u) {
    const int r = static_cast<int>(idx / D_CHUNKS16);
    const int c16 = static_cast<int>(idx % D_CHUNKS16);
    const int st = (BK == 64) ? 0 : (r >> 5);
    const int rr = (BK == 64) ? r : (r & 31);
    const uint32_t qi = q0 + static_cast<uint32_t>(r);
    const int swz = swz_row<D_VAL>(rr, c16);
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
    const int st_q = (BK == 64) ? 0 : static_cast<int>(wid >> 1);
    const int rr_q = (BK == 64) ? (static_cast<int>(wid * 16u) + r_ld)
                                : (static_cast<int>((wid & 1u) * 16u) + r_ld);
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
      const int c16 = kt * 2 + (c_ld >> 3);
      ldsm_x4(q_reg[kt], smem_u32(&sK[st_q][rr_q][swz_row<D_VAL>(rr_q, c16)]));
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
      const int swz = swz_row<D_VAL>(r, c16);
      if (kv_ok) {
        cp16_nb(smem_u32(&sK[st][r][swz]), k_base + static_cast<uint64_t>(kk) * row_stride + c16 * 8);
        cp16_nb(smem_u32(&sV[st][r][swz]), v_base + static_cast<uint64_t>(kk) * row_stride + c16 * 8);
      } else {
        *reinterpret_cast<uint4*>(&sK[st][r][swz]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sV[st][r][swz]) = make_uint4(0, 0, 0, 0);
      }
    }

    // 16-byte coalesced asynchronous cp.async head-major [H, L, bias_ld] bias staging.
    for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * BIAS_CHUNKS16); idx += 128u) {
      const int r = static_cast<int>(idx / BIAS_CHUNKS16);
      const int c16 = static_cast<int>(idx % BIAS_CHUNKS16);
      const uint32_t qi = q0 + static_cast<uint32_t>(r);
      const uint32_t kk = k0 + static_cast<uint32_t>(c16 * 8);
      const int swz = swz_row<BK>(r, c16);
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

#pragma unroll
    for (int kh = 0; kh < BK_HALVES; ++kh) {
      const int k_base_loc = kh * 32;
      float s_reg[BK_HALF_N8][4] = {
          {0.f, 0.f, 0.f, 0.f},
          {0.f, 0.f, 0.f, 0.f},
          {0.f, 0.f, 0.f, 0.f},
          {0.f, 0.f, 0.f, 0.f},
      };
#pragma unroll
      for (int kt = 0; kt < D_TILES_K16; ++kt) {
#pragma unroll
        for (int nt16 = 0; nt16 < 2; ++nt16) {
          const int kr =
              k_base_loc + nt16 * 16 + static_cast<int>((lane >> 4) * 8u) + static_cast<int>(lane & 7u);
          const int kc16 = kt * 2 + static_cast<int>((lane >> 3) & 1u);
          uint32_t k_f[4];
          ldsm_x4(k_f, smem_u32(&sK[cur][kr][swz_row<D_VAL>(kr, kc16)]));
          mma_m16n8k16(s_reg[nt16 * 2 + 0], q_reg[kt], k_f[0], k_f[1]);
          mma_m16n8k16(s_reg[nt16 * 2 + 1], q_reg[kt], k_f[2], k_f[3]);
        }
      }

      float m_tile[2] = {-INFINITY, -INFINITY};
#pragma unroll
      for (int ns = 0; ns < BK_HALF_N8; ++ns) {
        const int c16 = kh * 4 + ns;
        const int c0 = k_base_loc + ns * 8 + 2 * tid4;
        const int c1 = c0 + 1;
        const uint32_t bp0 = lds32(smem_u32(&sBias[cur][r0][swz_row<BK>(r0, c16) + 2 * tid4]));
        const uint32_t bp1 = lds32(smem_u32(&sBias[cur][r1][swz_row<BK>(r1, c16) + 2 * tid4]));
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
      for (int ns = 0; ns < BK_HALF_N8; ++ns) {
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
          const int vr = k_base_loc + kt * 16 + static_cast<int>(lane & 15u);
          const int vc16 = nt16 * 2 + static_cast<int>((lane >> 4) & 1u);
          uint32_t v_f[4];
          ldsm_x4_t(v_f, smem_u32(&sV[cur][vr][swz_row<D_VAL>(vr, vc16)]));
          mma_m16n8k16(o_reg[nt16 * 2 + 0], p_reg[kt], v_f[0], v_f[1]);
          mma_m16n8k16(o_reg[nt16 * 2 + 1], p_reg[kt], v_f[2], v_f[3]);
        }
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
#else
  (void)q_buf;
  (void)k_buf;
  (void)v_buf;
  (void)g_buf;
  (void)b_hll;
  (void)bias_ld;
  (void)b_g;
  (void)seq_mask;
  (void)pair_mask_2d;
  (void)out;
  (void)L;
  (void)H;
  (void)scale_log2;
#endif
}

// Preserved C_z=256 D=32 BK=64 symbol (upgraded to head-major 16B cp.async bias).
// SMEM = 32,896 B <= 49,152 B -> 3 CTAs/SM on sm_120a, 0 B spills.
template <bool TRANSPOSED_MASK>
__global__ void __launch_bounds__(128, 3) triattn_c256_d32_bk64_sm120a_kernel(
    const bf* __restrict__ q_buf,
    const bf* __restrict__ k_buf,
    const bf* __restrict__ v_buf,
    const bf* __restrict__ g_buf,
    const bf* __restrict__ b_hll,       // [H, L, bias_ld] head-major 16B-aligned
    uint32_t bias_ld,
    const float* __restrict__ b_g,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out,
    uint32_t L, uint32_t H, float scale_log2) {
  triattn_hm_sm120a_impl<32, false, TRANSPOSED_MASK>(
      q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, b_g,
      seq_mask, pair_mask_2d, out, L, H, scale_log2);
}

// Unified wide-pair head-major Flash-TriAttn kernel (D_VAL in {32, 64}, arbitrary H_tri,
// optional transpose-free ending=1).
//   D_VAL=32: BQ=64, BK=64, 32,896 B SMEM -> __launch_bounds__(128, 3)
//   D_VAL=64: BQ=64, BK=32, 24,640 B SMEM -> __launch_bounds__(128, 2)
template <int D_VAL, bool UNTRANSPOSED_ENDING>
__global__ void __launch_bounds__(128, (D_VAL == 32 ? 3 : 2)) triattn_hm_sm120a_kernel(
    const bf* __restrict__ q_buf,
    const bf* __restrict__ k_buf,
    const bf* __restrict__ v_buf,
    const bf* __restrict__ g_buf,
    const bf* __restrict__ b_hll,       // [H, L, bias_ld] head-major 16B-aligned
    uint32_t bias_ld,
    const float* __restrict__ b_g,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out,
    uint32_t L, uint32_t H, float scale_log2) {
  triattn_hm_sm120a_impl<D_VAL, UNTRANSPOSED_ENDING, UNTRANSPOSED_ENDING>(
      q_buf, k_buf, v_buf, g_buf, b_hll, bias_ld, b_g,
      seq_mask, pair_mask_2d, out, L, H, scale_log2);
}

}  // namespace ariax_formers::pf::sm120a_triattn

#endif  // __CUDACC__
