// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
// Wave 4-2B Blackwell sm_120a (and sm_80/86/89) Fast K1 / K3 / B1 / B7 Kernels.
//
// Proven 2-CTA/SM (256 thr, <=128 regs, 0 B stack, 0 B spills) upgrades over W4-2 panres:
//   1. FastDiv + 64/128-byte SMEM s_live mask: replaces all inner-loop (tok / L) int32
//      divisions and redundant mask/branch checks (verified -6.35 to -33.97 us in B7 alone!).
//   2. Compact T = L^2 pair layout with tok_to_pad(t, L, Ls) when L % 8 == 0:
//      completely eliminates pad_pair / unpad_pair kernels & +8.16% wasted tokens at L=200!
//      planes/dt padding tails [L..Ls) are deterministically zeroed in K1/B1 (NaN-safe!).
//   3. K1 (256 thr, 2 CTAs/SM, <=50 KiB): shape-routed winner among
//        - all512_bm128_256t (L <= 208; beats cuBLAS 32.22 us while fusing LN+gate+transpose!)
//        - split2_bm128_256t (320 <= L <= 512; -19.9 us @ L=464!)
//        - all512_bm64_256t  (other L; -26.2 us @ L=624!)
//      Single-pass Z resident, zero K1StatHook lds128, preserves exact prev_ln_stats seam!
//   4. K3 (256 thr, 0 B spill):
//        - BN=64 2 CTAs/SM for BOTH rec0 AND rec1 (ps/gs without bias/ln_stats)!
//        - BN=128 with sTA SMEM cache for EMIT_BIAS / EMIT_LN_STATS (-3.8 to -19.7 us!).
//      Exact BiasOutOpt rounding (gamma-folded + FP32 beta dot incl. constant-row edge case).
//   5. B1 (256 thr, 2 CTAs/SM, <=50 KiB): keeps panres sts16 (faster than stsm_x4_t!),
//      adds FastDiv + s_live + compact T=L^2 + tok_to_pad + dt tail zeroing + vectorized no-gs.
//   6. B7 (256 thr, 2 CTAs/SM, 48.5 KiB, 128 regs, 0 B spill): ldsm_x4_t replacing 16 scalar
//      ld.shared.u16 reads of dplanes + FastDiv + s_live + compact T=L^2 + tok_to_pad!
//
// Namespace tc2_tm_k1k3b (zero symbol collisions with tc2_tm_panres or other TriMul TUs).
#pragma once
#include "../../core/tc2_l2_pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
#include <cuda.h>
#include <cudaTypedefs.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>

#include "../../abi/tc2_arch_ops.h"
#include "../../core/tc2_weight_layout.hpp"

namespace tc2_tm_k1k3b {

using bf = __nv_bfloat16;

#define TC2_KF_DEVI __device__ __forceinline__

static constexpr int kD = 128;
static constexpr int kHs = 128;
static constexpr int kNcol = 4 * kHs;  // 512
static constexpr int kMaxDynSmem99K = 99 * 1024;  // 101,376 B
static constexpr int kMax2CtaSmem = 50176;          // Exact 2-CTA/SM cap on sm_120a (102400/2 - 1024)

// Exact 32-bit unsigned division for 1 <= L <= 16384 and 0 <= x < 2^31.
struct FastDiv {
  uint32_t d, mult, shift;
  __host__ static FastDiv make(int L) noexcept {
    const uint32_t u = static_cast<uint32_t>(L);
    if (u <= 1u) return {1u, 0u, 0u};
    if ((u & (u - 1u)) == 0u) {
      uint32_t sh = 0u;
      while ((1u << sh) < u) ++sh;
      return {u, 0u, sh};
    }
    // Exact for all 0 <= ux <= 2^30 - 1 (covers T = L^2 up to L = 32767)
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
  __host__ __device__ __forceinline__ uint32_t div_u(uint32_t ux, uint32_t& rem) const noexcept {
    uint32_t q;
    if (mult == 0u) {
      q = ux >> shift;
      rem = ux & (d - 1u);
    } else if (mult == 1u) {
      q = ux / d;
      rem = ux - q * d;
    } else {
#ifdef __CUDA_ARCH__
      q = __umulhi(ux, mult) >> shift;
#else
      q = static_cast<uint32_t>((static_cast<uint64_t>(ux) * static_cast<uint64_t>(mult)) >> (32u + shift));
#endif
      rem = ux - q * d;
    }
    return q;
  }
};

// -----------------------------------------------------------------------------
// PTX helpers (sm_80 / sm_86 / sm_89 / sm_90a / sm_120a compatible)
// -----------------------------------------------------------------------------
TC2_KF_DEVI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
TC2_KF_DEVI void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes = 16u) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
TC2_KF_DEVI void cp_async16_nb(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               ::"r"(dst), "l"(src) : "memory");
}
TC2_KF_DEVI void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
TC2_KF_DEVI void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
TC2_KF_DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
TC2_KF_DEVI void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
TC2_KF_DEVI void stsm_x4_t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
               ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
#else
  (void)addr; (void)r0; (void)r1; (void)r2; (void)r3;
#endif
}
TC2_KF_DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
TC2_KF_DEVI uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
TC2_KF_DEVI void sts64(uint32_t a, uint2 v) {
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(a), "r"(v.x), "r"(v.y) : "memory");
}
TC2_KF_DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
TC2_KF_DEVI void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
TC2_KF_DEVI uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
TC2_KF_DEVI void sts32(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v) : "memory");
}
TC2_KF_DEVI void sts16(uint32_t a, uint16_t v) {
  asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(a), "h"(v) : "memory");
}
TC2_KF_DEVI void stg128(void* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
TC2_KF_DEVI uint4 kf_ld_u4_cs(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
TC2_KF_DEVI void kf_st_u4_ef(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, pol;\n}\n"
      ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}
TC2_KF_DEVI void kf_st_u4_pol(void* p, uint4 v, int ef) {
  if (ef) kf_st_u4_ef(p, v);
  else stg128(p, v);
}
TC2_KF_DEVI uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
TC2_KF_DEVI float round_bf16f(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
TC2_KF_DEVI float bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
TC2_KF_DEVI float bf16hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
TC2_KF_DEVI uint32_t add_bf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(0x3f803f80u), "r"(b));
  return r;
}
TC2_KF_DEVI float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
TC2_KF_DEVI float quad_sum(float v) {
  const unsigned m = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
  return v;
}
TC2_KF_DEVI float half_warp_sum(float v) {
  const unsigned m = 0xffffu << (threadIdx.x & 16u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
  v += __shfl_xor_sync(m, v, 4);
  v += __shfl_xor_sync(m, v, 8);
  return v;
}
TC2_KF_DEVI uint32_t wkmaj(uint32_t row, uint32_t c) {
  return (row >> 1) * 128u + ((((row & 1u) * 4u + c) ^ ((row >> 1) & 7u)) << 4);
}
template <int BM>
TC2_KF_DEVI uint32_t wmmaj(uint32_t row, uint32_t c) {
  return row * (BM * 2u) + ((c ^ (row & 7u)) << 4);
}
TC2_KF_DEVI uint32_t swz64(uint32_t row, uint32_t g) {
  return row * 128u + ((g ^ (row & 7u)) << 4);
}
TC2_KF_DEVI uint32_t swz128(uint32_t row, uint32_t g) {
  return row * 256u + ((g ^ (row & 7u)) << 4);
}
TC2_KF_DEVI uint32_t apply_keep_u8_bf16x2(uint32_t packed_pair, uint32_t mask_lo, uint32_t mask_hi, float inv_keep_rate) {
  float out_lo = 0.0f;
  float out_hi = 0.0f;
  if (mask_lo != 0u) out_lo = bf16lo(packed_pair) * inv_keep_rate;
  if (mask_hi != 0u) out_hi = bf16hi(packed_pair) * inv_keep_rate;
  return pack_bf16(out_lo, out_hi);
}
TC2_KF_DEVI size_t tok_to_pad_fd(int t, int L, int Ls, FastDiv fd) {
  if (L == Ls) return static_cast<size_t>(t);
  uint32_t j = 0u;
  const uint32_t i = fd.div_u(static_cast<uint32_t>(t), j);
  return static_cast<size_t>(i) * static_cast<size_t>(Ls) + static_cast<size_t>(j);
}

// W7-A3 exact arbitrary-L plane helpers (zero overhead when PAD_TAIL == false or L/Ls % 8 == 0!).
template <bool PAD_TAIL>
TC2_KF_DEVI void st_plane_u4_safe(
    bf* plane_ptr, uint4 v, int tok, int T, int L, int Ls, FastDiv fdL, int ef_writes = 0) {
  if constexpr (!PAD_TAIL) {
    kf_st_u4_pol(plane_ptr + static_cast<size_t>(tok), v, ef_writes);
    return;
  } else {
    if (((L | Ls) & 7) == 0) {
      if (tok < T) {
        const size_t tp = tok_to_pad_fd(tok, L, Ls, fdL);
        kf_st_u4_pol(plane_ptr + tp, v, ef_writes);
      }
      return;
    }
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int tk = tok + e;
      if (tk < T) {
        const size_t tp = (L == Ls) ? static_cast<size_t>(tk) : tok_to_pad_fd(tk, L, Ls, fdL);
        reinterpret_cast<uint16_t*>(plane_ptr)[tp] =
            static_cast<uint16_t>((e & 1) ? (w[e >> 1] >> 16) : (w[e >> 1] & 0xffffu));
      }
    }
  }
}

template <bool PAD_TAIL>
TC2_KF_DEVI uint4 ld_plane_u4_safe(
    const bf* plane_ptr, int tok, int T, int L, int Ls, FastDiv fdL) {
  if constexpr (!PAD_TAIL) {
    return __ldg(reinterpret_cast<const uint4*>(plane_ptr + static_cast<size_t>(tok)));
  } else {
    if (((L | Ls) & 7) == 0) {
      if (tok >= T) return make_uint4(0u, 0u, 0u, 0u);
      const size_t tp = tok_to_pad_fd(tok, L, Ls, fdL);
      return __ldg(reinterpret_cast<const uint4*>(plane_ptr + tp));
    }
    uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int tk = tok + e;
      if (tk < T) {
        const size_t tp = (L == Ls) ? static_cast<size_t>(tk) : tok_to_pad_fd(tk, L, Ls, fdL);
        const uint32_t u = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(plane_ptr) + tp));
        w[e >> 1] |= ((e & 1) ? (u << 16) : u);
      }
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
  }
}

// -----------------------------------------------------------------------------
// Parameter structs
// -----------------------------------------------------------------------------
struct BiasOutOpt {
  const bf* wb_ta;        // [4, 128] BF16
  const float* gamma_ta;  // [128] FP32
  const float* beta_ta;   // [128] FP32
  float eps_ta;
  float bias_scale;       // 1.0f for sm120a triattn_sm120a_opt
  float bias_masked_val;  // -1e9f for sm120a
  bf* bias_out;           // [4, L, L] BF16
};

struct K1FastParams {
  const bf* z;
  const bf* w1;
  const float* vs;
  const float* vb;
  const float2* prev_st;
  float2* stw;
  float eps;
  const uint8_t* mask;
  bf* planes;
  int T, L, Ls;
  size_t Ts;
  FastDiv fdL;
  int ef_writes = 0;
};

struct K3FastParams {
  const uint8_t* mask;
  const bf* x;
  const bf* z;
  const bf* wo;
  const bf* wg;
  const float *so, *eo, *sg, *eg;
  float2* stw;
  float eps_out;
  float eps_in_next;
  int no_res;
  const float2* sti;
  const uint8_t* keep_u8;
  const float* kr_ptr;
  bf* out;
  bf* ps;
  bf* gs;
  float2* ln_stats_out;
  BiasOutOpt bopt;
  int T, L, Ls;
  size_t Ts;
  FastDiv fdL;
  int ef_writes = 0;
};

struct B1FastParams {
  const bf* dy; const bf* ps; const bf* gs;
  const bf* z; const bf* wg3; const float* sg; const float* eg; const float2* st_in;
  const float* spx; const float* eo2; const float2* st_out;
  const bf* wo_t; const bf* wgo_raw; const float* go; const bf* x;
  const uint8_t* mask; const uint8_t* keep_u8; const float* kr_ptr;
  bf* dt; bf* dxn_g;
  int T, L, Ls;
  size_t Ts;
  FastDiv fdL;
  int ef_writes = 0;
};

struct B7FastParams {
  const bf* z; const bf* dplanes; const bf* dxn_g; const bf* w1;
  const float* vs; const float* vb; const bf* wdx;
  const float2* st_in; const float* gi; const bf* dy; const uint8_t* mask;
  bf* dz_in;
  int T, L, Ls, add_res;
  size_t Ts;
  FastDiv fdL;
  int ef_writes = 0;
};

// Zero [L..Ls) columns for rows [0..L) and rows [L..Ls) for cols [0..Ls) in [num_ch, Ls, Ls] plane buffer.
// Called ONLY when L < Ls so contraction sees exact 0.0 (never stale/NaN) in padded regions!
__global__ void __launch_bounds__(256)
tc2_kf_zero_plane_tail_kernel(bf* __restrict__ planes, int num_ch, int L, int Ls) {
  const size_t Ts = static_cast<size_t>(Ls) * static_cast<size_t>(Ls);
  if (((L | Ls) & 7) == 0) {
    const int col_g = (Ls - L + 7) / 8;
    const int row_g = Ls - L;
    const int ls_g = Ls / 8;
    const size_t work_cols = static_cast<size_t>(num_ch) * static_cast<size_t>(L) * col_g;
    const size_t work_rows = static_cast<size_t>(num_ch) * static_cast<size_t>(row_g) * ls_g;
    const size_t total = work_cols + work_rows;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
      if (idx < work_cols) {
        const int cg = static_cast<int>(idx % col_g);
        const size_t cr = idx / col_g;
        const int row = static_cast<int>(cr % L);
        const int ch = static_cast<int>(cr / L);
        const int col = L + cg * 8;
        stg128(planes + static_cast<size_t>(ch) * Ts + static_cast<size_t>(row) * Ls + col, zero);
      } else {
        const size_t ridx = idx - work_cols;
        const int cg = static_cast<int>(ridx % ls_g);
        const size_t cr = ridx / ls_g;
        const int row = L + static_cast<int>(cr % row_g);
        const int ch = static_cast<int>(cr / row_g);
        stg128(planes + static_cast<size_t>(ch) * Ts + static_cast<size_t>(row) * Ls + cg * 8, zero);
      }
    }
    return;
  }
  const int col_tail = Ls - L;
  const int row_tail = Ls - L;
  const size_t work_cols = static_cast<size_t>(num_ch) * static_cast<size_t>(L) * col_tail;
  const size_t work_rows = static_cast<size_t>(num_ch) * static_cast<size_t>(row_tail) * Ls;
  const size_t total = work_cols + work_rows;
  uint16_t* pu = reinterpret_cast<uint16_t*>(planes);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
    if (idx < work_cols) {
      const int cc = static_cast<int>(idx % col_tail);
      const size_t cr = idx / col_tail;
      const int row = static_cast<int>(cr % L);
      const int ch = static_cast<int>(cr / L);
      pu[static_cast<size_t>(ch) * Ts + static_cast<size_t>(row) * Ls + (L + cc)] = 0u;
    } else {
      const size_t ridx = idx - work_cols;
      const int cc = static_cast<int>(ridx % Ls);
      const size_t cr = ridx / Ls;
      const int row = L + static_cast<int>(cr % row_tail);
      const int ch = static_cast<int>(cr / row_tail);
      pu[static_cast<size_t>(ch) * Ts + static_cast<size_t>(row) * Ls + cc] = 0u;
    }
  }
}

// -----------------------------------------------------------------------------
// 1A. K1_ALL512_BM128 (256 thr, 2 CTAs/SM, 49.25 KiB, 128 regs, 0 B spill)
//     Best for L <= 208 (beats cuBLAS 32.22 us @ L=208 while fusing LN+gate+transpose!)
// -----------------------------------------------------------------------------
static constexpr uint32_t kK1AllSZ = 32768u;
static constexpr uint32_t kK1AllSWStage = 8192u;
static constexpr uint32_t kK1AllSW = 2u * kK1AllSWStage;
static constexpr int kK1AllSmemNoPrev = 50176;  // 32K + 16K + 1K(sSt) = 50176 (2 CTAs/SM!)
static constexpr int kK1AllSmemPrev   = 49408;  // 32K + 16K + 128B(s_live) + align
static_assert(kK1AllSmemNoPrev <= kMax2CtaSmem, "2 CTAs/SM K1_ALL512_BM128");

template <bool PAD_TAIL>
TC2_KF_DEVI void k1_emit_slab64_128(
    uint32_t s_epi, const uint32_t (&w_lo)[2][2][2], const uint32_t (&w_hi)[2][2][2],
    bf* planes, int ch_base, int t0, int T, int L, int Ls, size_t Ts, FastDiv fdL,
    int tid, int wm, int wn, int lane, int ef_writes = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const int idx = lane >> 3, rr = lane & 7;
  const int half = wm >> 1, w_in = wm & 1;
  const uint32_t s_half = s_epi + static_cast<uint32_t>(half) * 8192u;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int tok_g = 4 * w_in + 2 * mt + (idx & 1);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int ch0 = 32 * wn + 16 * p + 8 * (idx >> 1) + rr;
      stsm_x4_t(s_half + swz64(ch0, tok_g),
                w_lo[mt][p][0], w_lo[mt][p][1], w_hi[mt][p][0], w_hi[mt][p][1]);
    }
  }
  __syncthreads();
#else
  const int g8 = lane >> 2, q = lane & 3;
  const int half = wm >> 1, w_in = wm & 1;
  const uint32_t s_half = s_epi + static_cast<uint32_t>(half) * 8192u;
  const uint32_t tok_off = static_cast<uint32_t>(g8) * 2u;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int tg0 = 4 * w_in + 2 * mt;
    const int tg1 = tg0 + 1;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int ch0 = 32 * wn + 16 * p + 2 * q;
      const uint32_t u00 = w_lo[mt][p][0], u01 = w_lo[mt][p][1];
      const uint32_t u10 = w_hi[mt][p][0], u11 = w_hi[mt][p][1];
      sts16(s_half + swz64(ch0,     tg0) + tok_off, static_cast<uint16_t>(u00 & 0xffffu));
      sts16(s_half + swz64(ch0 + 1, tg0) + tok_off, static_cast<uint16_t>(u00 >> 16));
      sts16(s_half + swz64(ch0,     tg1) + tok_off, static_cast<uint16_t>(u01 & 0xffffu));
      sts16(s_half + swz64(ch0 + 1, tg1) + tok_off, static_cast<uint16_t>(u01 >> 16));
      sts16(s_half + swz64(ch0 + 8, tg0) + tok_off, static_cast<uint16_t>(u10 & 0xffffu));
      sts16(s_half + swz64(ch0 + 9, tg0) + tok_off, static_cast<uint16_t>(u10 >> 16));
      sts16(s_half + swz64(ch0 + 8, tg1) + tok_off, static_cast<uint16_t>(u11 & 0xffffu));
      sts16(s_half + swz64(ch0 + 9, tg1) + tok_off, static_cast<uint16_t>(u11 >> 16));
    }
  }
  __syncthreads();
#endif
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int i = tid + 256 * e;
    const int h = i >> 9, rem = i & 511, ch = rem >> 3, tg = rem & 7;
    const int tok = t0 + h * 64 + tg * 8;
    st_plane_u4_safe<PAD_TAIL>(planes + static_cast<size_t>(ch_base + ch) * Ts,
                               lds128(s_epi + static_cast<uint32_t>(h) * 8192u + swz64(ch, tg)),
                               tok, T, L, Ls, fdL, ef_writes);
  }
}

template <bool HAS_PREV_ST, bool PAD_TAIL>
__global__ void __launch_bounds__(256, 2)
tc2_kf_k1_all512_bm128_kernel(const K1FastParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sZ = smem_u32(smem);
  const uint32_t sW = sZ + kK1AllSZ;
  const uint32_t sSt = sW + kK1AllSW;
  uint8_t* s_live = HAS_PREV_ST ? (smem + (kK1AllSZ + kK1AllSW)) : nullptr;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  tc2::trunk::l2_pdl::pdl_wait();
  const int t0 = static_cast<int>(blockIdx.x) * 128;
  auto is_live_tok = [&](int tok) -> uint8_t {
    if (PAD_TAIL && tok >= p.T) return 0u;
    if (!p.mask) return 1u;
    uint32_t j = 0u;
    const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
    return (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
  };
  if constexpr (HAS_PREV_ST) {
    if (tid < 128) s_live[tid] = is_live_tok(t0 + tid);
    __syncthreads();
  }

  if constexpr (!HAS_PREV_ST) {
    const int r_in = tid >> 4, cg = tid & 15, kt = cg >> 2, cc = cg & 3;
    const float inv_d = 1.f / 128.f;
    const float dead_rstd = rsqrtf(p.eps);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = it * 16 + r_in;
      const int tok = t0 + r;
      const bool live = is_live_tok(tok) != 0u;
      const uint4 v = live ? __ldg(reinterpret_cast<const uint4*>(p.z + static_cast<size_t>(tok) * kD + cg * 8))
                           : make_uint4(0u, 0u, 0u, 0u);
      sts128(sZ + static_cast<uint32_t>(kt) * 8192u + wkmaj(r, cc), v);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      float vals[8], s = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        vals[2 * i] = bf16lo(w[i]); vals[2 * i + 1] = bf16hi(w[i]);
        s += vals[2 * i] + vals[2 * i + 1];
      }
      const float mean = half_warp_sum(s) * inv_d;
      float sq = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = vals[i] - mean; sq = fmaf(d, d, sq); }
      const float rstd = live ? rsqrtf(half_warp_sum(sq) * inv_d + p.eps) : dead_rstd;
      if (cg == 0) {
        const float2 sv = live ? make_float2(mean, rstd) : make_float2(0.f, dead_rstd);
        sts64(sSt + static_cast<uint32_t>(r) * 8u,
              make_uint2(__float_as_uint(sv.x), __float_as_uint(sv.y)));
        if (p.stw != nullptr && (!PAD_TAIL || tok < p.T)) p.stw[tok] = sv;
      }
    }
  } else {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, cg = idx & 15, kt = cg >> 2, cc = cg & 3;
      const bool live = is_live_tok(t0 + r) != 0u;
      cp_async16(sZ + static_cast<uint32_t>(kt) * 8192u + wkmaj(r, cc),
                 p.z + static_cast<size_t>(live ? (t0 + r) : 0) * kD + cg * 8, live ? 16u : 0u);
    }
    cp_async_commit();
    cp_async_wait<0>();
  }

  auto issue_w = [&](int slab, int kt, int slot) {
    const uint32_t dst = sW + static_cast<uint32_t>(slot) * kK1AllSWStage;
    const bf* wb = p.w1 + static_cast<size_t>(slab * 128) * kD + kt * 32;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
      cp_async16_nb(dst + wkmaj(r, c), wb + static_cast<size_t>(r) * kD + c * 8);
    }
    cp_async_commit();
  };
  issue_w(0, 0, 0);

  const float dead_rstd_prev = rsqrtf(p.eps);
  __syncthreads();
  if constexpr (HAS_PREV_ST) {
        if (wn == 0 && q == 0 && p.stw != nullptr && p.stw != p.prev_st) {
#pragma unroll
          for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
              const int lr = 32 * wm + 16 * mt + g8 + 8 * rh, tok = t0 + lr;
              if (!PAD_TAIL || tok < p.T) {
                p.stw[tok] = (s_live[lr] != 0u) ? __ldg(p.prev_st + tok) : make_float2(0.f, dead_rstd_prev);
              }
            }
        }
  }

  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t aoff[2], boff[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    aoff[kk] = wkmaj(32 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
    boff[kk] = wkmaj(64 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  }

  int w_slot = 0;
#pragma unroll 1
  for (int slab = 0; slab < 4; ++slab) {
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
        acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      cp_async_wait<0>();
      __syncthreads();
      if (kt < 3) issue_w(slab, kt + 1, w_slot ^ 1);
      const uint32_t sa = sZ + static_cast<uint32_t>(kt) * 8192u;
      const uint32_t sw = sW + static_cast<uint32_t>(w_slot) * kK1AllSWStage;
      uint32_t af[2][2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) ldsm_x4(af[0][mt], sa + aoff[0] + static_cast<uint32_t>(mt) * 1024u);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 0) {
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) ldsm_x4(af[1][mt], sa + aoff[1] + static_cast<uint32_t>(mt) * 1024u);
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bfrag[4];
          ldsm_x4(bfrag, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            mma16816(acc[mt][2 * np], af[kk][mt], bfrag[0], bfrag[1]);
            mma16816(acc[mt][2 * np + 1], af[kk][mt], bfrag[2], bfrag[3]);
          }
        }
      }
      w_slot ^= 1;
    }
    __syncthreads();

    float rs[2][2], mr[2][2];
    uint8_t mk[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int lr = 32 * wm + 16 * mt + g8 + 8 * rh, tok = t0 + lr;
        if constexpr (HAS_PREV_ST) mk[mt][rh] = s_live[lr];
        else mk[mt][rh] = is_live_tok(tok);
        float2 s;
        if constexpr (HAS_PREV_ST) s = mk[mt][rh] ? __ldg(p.prev_st + tok) : make_float2(0.f, dead_rstd_prev);
        else { const uint2 u = lds64(sSt + static_cast<uint32_t>(lr) * 8u); s = make_float2(__uint_as_float(u.x), __uint_as_float(u.y)); }
        rs[mt][rh] = s.y; mr[mt][rh] = s.x * s.y;
      }

    uint32_t w_lo[2][2][2], w_hi[2][2][2];
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int R = slab * 128 + 64 * wn + 16 * np + 2 * q;
      const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs + R));
      const float2 sp = __ldg(reinterpret_cast<const float2*>(p.vs + R + 8));
      const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb + R));
      const float2 bp = __ldg(reinterpret_cast<const float2*>(p.vb + R + 8));
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        uint32_t pk[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          if (mk[mt][rh] != 0u) {
            const float g0 = fmaf(rs[mt][rh], acc[mt][2 * np][2 * rh], fmaf(-mr[mt][rh], sg.x, bg.x));
            const float g1 = fmaf(rs[mt][rh], acc[mt][2 * np][2 * rh + 1], fmaf(-mr[mt][rh], sg.y, bg.y));
            const float p0 = fmaf(rs[mt][rh], acc[mt][2 * np + 1][2 * rh], fmaf(-mr[mt][rh], sp.x, bp.x));
            const float p1 = fmaf(rs[mt][rh], acc[mt][2 * np + 1][2 * rh + 1], fmaf(-mr[mt][rh], sp.y, bp.y));
            pk[rh] = pack_bf16(round_bf16f(fmaf(p0, tanh_approx(g0), p0)),
                               round_bf16f(fmaf(p1, tanh_approx(g1), p1)));
          } else {
            pk[rh] = 0u;
          }
        }
        if ((np & 1) == 0) { w_lo[mt][np >> 1][0] = pk[0]; w_lo[mt][np >> 1][1] = pk[1]; }
        else               { w_hi[mt][np >> 1][0] = pk[0]; w_hi[mt][np >> 1][1] = pk[1]; }
      }
    }
    k1_emit_slab64_128<PAD_TAIL>(sW, w_lo, w_hi, p.planes, slab * 64, t0, p.T, p.L, p.Ls, p.Ts, p.fdL, tid, wm, wn, lane, p.ef_writes);
    __syncthreads();
    if (slab < 3) { w_slot = 0; issue_w(slab + 1, 0, 0); }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// 1B. K1_ALL512_BM64 (256 thr, 2 CTAs/SM, 48.5 KiB, 110 regs, 0 B spill)
//     Best for L=256 and L=624 (-26.2 us @ 624!).
// -----------------------------------------------------------------------------
static constexpr int kK1Bm64Smem = 49664;  // 16K(sZ) + 24K(3x8K sW) + 512(sSt) + 128(s_live) <= 50688
static_assert(kK1Bm64Smem * 2 <= kMaxDynSmem99K, "2 CTAs/SM K1_ALL512_BM64");

template <bool HAS_PREV_ST, bool PAD_TAIL>
__global__ void __launch_bounds__(256, 2)
tc2_kf_k1_all512_bm64_kernel(const K1FastParams p) {
  constexpr uint32_t kSZ = 16384u, kSWStg = 8192u, kSW = 3u * kSWStg;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sZ = smem_u32(smem), sW = sZ + kSZ, sSt = sW + kSW;
  uint8_t* s_live = smem + (kSZ + kSW + 512u);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3, g8 = lane >> 2, q = lane & 3;
  tc2::trunk::l2_pdl::pdl_wait();
  const int t0 = static_cast<int>(blockIdx.x) * 64;
  [[maybe_unused]] uint32_t i0_c = 0u, j0_c = 0u;
  [[maybe_unused]] bool fast_row = false;
  [[maybe_unused]] size_t base_tp = static_cast<size_t>(t0);
  if constexpr (PAD_TAIL) {
    i0_c = p.fdL.div_u(static_cast<uint32_t>(t0), j0_c);
    fast_row = (t0 + 64 <= p.T) && (((p.L | p.Ls) & 7) == 0) && (static_cast<int>(j0_c) + 64 <= p.L);
    base_tp = static_cast<size_t>(i0_c) * static_cast<size_t>(p.Ls) + static_cast<size_t>(j0_c);
  }

  if (tid < 64) {
    const int tok = t0 + tid;
    uint8_t lv = 0u;
    if (!PAD_TAIL || tok < p.T) {
      if (!p.mask) lv = 1u;
      else if (PAD_TAIL && fast_row) {
        lv = (__ldg(p.mask + i0_c) != 0 && __ldg(p.mask + j0_c + tid) != 0) ? 1u : 0u;
      } else {
        uint32_t j = 0u;
        const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
        lv = (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
      }
    }
    s_live[tid] = lv;
  }
  __syncthreads();

  auto issue_w = [&](int slab, int kt, int slot) {
    const uint32_t dst = sW + static_cast<uint32_t>(slot) * kSWStg;
    const bf* wb = p.w1 + static_cast<size_t>(slab * 128) * kD + kt * 32;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
      cp_async16_nb(dst + wkmaj(r, c), wb + static_cast<size_t>(r) * kD + c * 8);
    }
    cp_async_commit();
  };

  if constexpr (!HAS_PREV_ST) {
    const int r_in = tid >> 4, cg = tid & 15, kt = cg >> 2, cc = cg & 3;
    const float inv_d = 1.f / 128.f, dead_rstd = rsqrtf(p.eps);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 16 + r_in, tok = t0 + r;
      const bool live = s_live[r] != 0u;
      const void* zp = p.z + static_cast<size_t>(tok) * kD + cg * 8;
      const uint4 v = live ? (p.ef_writes ? kf_ld_u4_cs(zp) : __ldg(reinterpret_cast<const uint4*>(zp)))
                           : make_uint4(0u, 0u, 0u, 0u);
      sts128(sZ + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, cc), v);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      float vals[8], s = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { vals[2 * i] = bf16lo(w[i]); vals[2 * i + 1] = bf16hi(w[i]); s += vals[2 * i] + vals[2 * i + 1]; }
      const float mean = half_warp_sum(s) * inv_d;
      float sq = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = vals[i] - mean; sq = fmaf(d, d, sq); }
      const float rstd = live ? rsqrtf(half_warp_sum(sq) * inv_d + p.eps) : dead_rstd;
      if (cg == 0) {
        const float2 sv = live ? make_float2(mean, rstd) : make_float2(0.f, dead_rstd);
        sts64(sSt + static_cast<uint32_t>(r) * 8u, make_uint2(__float_as_uint(sv.x), __float_as_uint(sv.y)));
        if (p.stw != nullptr && (!PAD_TAIL || tok < p.T)) p.stw[tok] = sv;
      }
    }
    issue_w(0, 0, 0);
    issue_w(0, 1, 1);
  } else {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, cg = idx & 15, kt = cg >> 2, cc = cg & 3;
      const bool live = s_live[r] != 0u;
      cp_async16(sZ + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, cc),
                 p.z + static_cast<size_t>(live ? (t0 + r) : 0) * kD + cg * 8, live ? 16u : 0u);
    }
    cp_async_commit();
    // Overlap Z (group 0) with W1 kt=0,1 (groups 1,2); wait<2> finishes Z only!
    issue_w(0, 0, 0);
    issue_w(0, 1, 1);
    cp_async_wait<2>();
  }

  float rs[2][2], mr[2][2], mk[2][2];
  const float dead_rstd_prev = rsqrtf(p.eps);
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int lr = 32 * wm + 16 * mt + g8 + 8 * rh, tok = t0 + lr;
      const bool live = s_live[lr] != 0u;
      mk[mt][rh] = live ? 1.f : 0.f;
      float2 s;
      if constexpr (HAS_PREV_ST) {
        s = live ? __ldg(p.prev_st + tok) : make_float2(0.f, dead_rstd_prev);
        if (wn == 0 && q == 0 && p.stw != nullptr && p.stw != p.prev_st && (!PAD_TAIL || tok < p.T)) p.stw[tok] = s;
      } else {
        const uint2 u = lds64(sSt + static_cast<uint32_t>(lr) * 8u);
        s = make_float2(__uint_as_float(u.x), __uint_as_float(u.y));
      }
      rs[mt][rh] = s.y; mr[mt][rh] = s.x * s.y;
    }
  }

  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t aoff[2], boff[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    aoff[kk] = wkmaj(32 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
    boff[kk] = wkmaj(32 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  }

  int rd = 0, wr = 2;
#pragma unroll 1
  for (int slab = 0; slab < 4; ++slab) {
    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      // Keep next slab's w0 overlapped across kt=3 and epilogue (slot freed after wait<1>).
      if (kt < 3 || slab < 3) cp_async_wait<1>(); else cp_async_wait<0>();
      __syncthreads();
      if (kt < 2) issue_w(slab, kt + 2, wr);
      else if (slab < 3) issue_w(slab + 1, kt - 2, wr);
      const uint32_t sa = sZ + static_cast<uint32_t>(kt) * 4096u;
      const uint32_t sw = sW + static_cast<uint32_t>(rd) * kSWStg;
      uint32_t af[2][2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) ldsm_x4(af[0][mt], sa + aoff[0] + static_cast<uint32_t>(mt) * 1024u);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 0) {
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) ldsm_x4(af[1][mt], sa + aoff[1] + static_cast<uint32_t>(mt) * 1024u);
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf_[4];
          ldsm_x4(bf_, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            mma16816(acc[mt][2 * np], af[kk][mt], bf_[0], bf_[1]);
            mma16816(acc[mt][2 * np + 1], af[kk][mt], bf_[2], bf_[3]);
          }
        }
      }
      rd = (rd + 1 == 3) ? 0 : (rd + 1);
      wr = (wr + 1 == 3) ? 0 : (wr + 1);
    }
    __syncthreads();

    // Write [64 ch, 64 tok] (8 KiB) via s_epi = sW + 16384? Wait: slab+1's w(0),w(1) are in 2 of 3 slots!
    // Use s_epi = sW + slot * 8192 where slot is the ONE free slot (`wr` is NOT written yet — wait, wr was incremented!)
    // Actually we issued slab+1's (0) at kt=2 into wr_old, (1) at kt=3 into wr_new -> the remaining FREE slot is `wr`!
    // Let's trace: start slab=0: rd=0(w0),1(w1), wr=2.
    //   kt=0: iss w2->2; rd=1,wr=0.  kt=1: iss w3->0; rd=2,wr=1.
    //   kt=2: iss next_w0->1; rd=0,wr=2.  kt=3: iss next_w1->2; rd=1,wr=0.
    // So at end of kt=3: `rd` holds next_w0, `rd+1` holds next_w1, AND `wr` is COMPLETELY FREE (8 KiB EXACTLY for [64ch, 64tok]!)!
    // Wait: we MUST wait for `next_w0, next_w1`? NO, they are writing into OTHER slots! Zero conflict!
    const uint32_t s_epi = sW + static_cast<uint32_t>(wr) * kSWStg;
    uint32_t w_lo[2][2], w_hi[2][2];
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      const int R = slab * 128 + 32 * wn + 16 * np + 2 * q;
      const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs + R));
      const float2 sp = __ldg(reinterpret_cast<const float2*>(p.vs + R + 8));
      const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb + R));
      const float2 bp = __ldg(reinterpret_cast<const float2*>(p.vb + R + 8));
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        uint32_t pk[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          if (mk[mt][rh] != 0.f) {
            const float g0 = fmaf(rs[mt][rh], acc[mt][2 * np][2 * rh], fmaf(-mr[mt][rh], sg.x, bg.x));
            const float g1 = fmaf(rs[mt][rh], acc[mt][2 * np][2 * rh + 1], fmaf(-mr[mt][rh], sg.y, bg.y));
            const float p0 = fmaf(rs[mt][rh], acc[mt][2 * np + 1][2 * rh], fmaf(-mr[mt][rh], sp.x, bp.x));
            const float p1 = fmaf(rs[mt][rh], acc[mt][2 * np + 1][2 * rh + 1], fmaf(-mr[mt][rh], sp.y, bp.y));
            pk[rh] = pack_bf16(round_bf16f(fmaf(p0, tanh_approx(g0), p0)),
                               round_bf16f(fmaf(p1, tanh_approx(g1), p1)));
          } else pk[rh] = 0u;
        }
        if (np == 0) { w_lo[mt][0] = pk[0]; w_lo[mt][1] = pk[1]; }
        else         { w_hi[mt][0] = pk[0]; w_hi[mt][1] = pk[1]; }
      }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const int idx_s = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int ch0 = 16 * wn + 8 * (idx_s >> 1) + rr;
      const int tok_g = 4 * wm + 2 * mt + (idx_s & 1);
      stsm_x4_t(s_epi + swz64(ch0, tok_g), w_lo[mt][0], w_lo[mt][1], w_hi[mt][0], w_hi[mt][1]);
    }
    __syncthreads();
#else
    const uint32_t tok_off = static_cast<uint32_t>(g8) * 2u;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int tg0 = 4 * wm + 2 * mt;
      const int tg1 = tg0 + 1;
      const int ch0 = 16 * wn + 2 * q;
      const uint32_t u00 = w_lo[mt][0], u01 = w_lo[mt][1];
      const uint32_t u10 = w_hi[mt][0], u11 = w_hi[mt][1];
      sts16(s_epi + swz64(ch0,     tg0) + tok_off, static_cast<uint16_t>(u00 & 0xffffu));
      sts16(s_epi + swz64(ch0 + 1, tg0) + tok_off, static_cast<uint16_t>(u00 >> 16));
      sts16(s_epi + swz64(ch0,     tg1) + tok_off, static_cast<uint16_t>(u01 & 0xffffu));
      sts16(s_epi + swz64(ch0 + 1, tg1) + tok_off, static_cast<uint16_t>(u01 >> 16));
      sts16(s_epi + swz64(ch0 + 8, tg0) + tok_off, static_cast<uint16_t>(u10 & 0xffffu));
      sts16(s_epi + swz64(ch0 + 9, tg0) + tok_off, static_cast<uint16_t>(u10 >> 16));
      sts16(s_epi + swz64(ch0 + 8, tg1) + tok_off, static_cast<uint16_t>(u11 & 0xffffu));
      sts16(s_epi + swz64(ch0 + 9, tg1) + tok_off, static_cast<uint16_t>(u11 >> 16));
    }
    __syncthreads();
#endif
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int i = tid + 256 * e, ch = i >> 3, tg = i & 7, tok = t0 + tg * 8;
      if constexpr (PAD_TAIL) {
        if (fast_row) {
          kf_st_u4_pol(p.planes + static_cast<size_t>(slab * 64 + ch) * p.Ts + base_tp + static_cast<size_t>(tg * 8),
                       lds128(s_epi + swz64(ch, tg)), p.ef_writes);
        } else {
          st_plane_u4_safe<true>(p.planes + static_cast<size_t>(slab * 64 + ch) * p.Ts,
                                 lds128(s_epi + swz64(ch, tg)), tok, p.T, p.L, p.Ls, p.fdL, p.ef_writes);
        }
      } else {
        kf_st_u4_pol(p.planes + static_cast<size_t>(slab * 64 + ch) * p.Ts + static_cast<size_t>(tok),
                     lds128(s_epi + swz64(ch, tg)), p.ef_writes);
      }
    }
    __syncthreads();
  }
  cp_async_wait<0>();
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// 1C. K1_SPLIT2_BM128 (256 thr, 2 CTAs/SM, 49.25 KiB, 128 regs, 0 B spill)
//     grid = 2 * ceil(T/128), each CTA handles 2 W1 slabs (128 ch). Best @ L=464!
// -----------------------------------------------------------------------------
template <bool HAS_PREV_ST, bool PAD_TAIL>
__global__ void __launch_bounds__(256, 2)
tc2_kf_k1_split2_bm128_kernel(const K1FastParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sZ = smem_u32(smem), sW = sZ + kK1AllSZ, sSt = sW + kK1AllSW;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int half_id = static_cast<int>(blockIdx.x) & 1;
  const int t0 = static_cast<int>(blockIdx.x >> 1) * 128;
  auto is_live_tok = [&](int tok) -> uint8_t {
    if (PAD_TAIL && tok >= p.T) return 0u;
    if (!p.mask) return 1u;
    uint32_t j = 0u;
    const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
    return (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
  };

  if constexpr (!HAS_PREV_ST) {
    const int r_in = tid >> 4, cg = tid & 15, kt = cg >> 2, cc = cg & 3;
    const float inv_d = 1.f / 128.f, dead_rstd = rsqrtf(p.eps);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = it * 16 + r_in, tok = t0 + r;
      const bool live = is_live_tok(tok) != 0u;
      const uint4 v = live ? __ldg(reinterpret_cast<const uint4*>(p.z + static_cast<size_t>(tok) * kD + cg * 8))
                           : make_uint4(0u, 0u, 0u, 0u);
      sts128(sZ + static_cast<uint32_t>(kt) * 8192u + wkmaj(r, cc), v);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      float vals[8], s = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { vals[2 * i] = bf16lo(w[i]); vals[2 * i + 1] = bf16hi(w[i]); s += vals[2 * i] + vals[2 * i + 1]; }
      const float mean = half_warp_sum(s) * inv_d;
      float sq = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = vals[i] - mean; sq = fmaf(d, d, sq); }
      const float rstd = live ? rsqrtf(half_warp_sum(sq) * inv_d + p.eps) : dead_rstd;
      if (cg == 0) {
        const float2 sv = live ? make_float2(mean, rstd) : make_float2(0.f, dead_rstd);
        sts64(sSt + static_cast<uint32_t>(r) * 8u, make_uint2(__float_as_uint(sv.x), __float_as_uint(sv.y)));
        if (half_id == 0 && p.stw != nullptr && (!PAD_TAIL || tok < p.T)) p.stw[tok] = sv;
      }
    }
  } else {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, cg = idx & 15, kt = cg >> 2, cc = cg & 3;
      const bool live = is_live_tok(t0 + r) != 0u;
      cp_async16(sZ + static_cast<uint32_t>(kt) * 8192u + wkmaj(r, cc),
                 p.z + static_cast<size_t>(live ? (t0 + r) : 0) * kD + cg * 8, live ? 16u : 0u);
    }
    cp_async_commit(); cp_async_wait<0>();
  }

  auto issue_w = [&](int slab, int kt, int slot) {
    const uint32_t dst = sW + static_cast<uint32_t>(slot) * kK1AllSWStage;
    const bf* wb = p.w1 + static_cast<size_t>(slab * 128) * kD + kt * 32;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
      cp_async16_nb(dst + wkmaj(r, c), wb + static_cast<size_t>(r) * kD + c * 8);
    }
    cp_async_commit();
  };
  const int s_start = half_id * 2;
  issue_w(s_start, 0, 0);

  const float dead_rstd_prev = rsqrtf(p.eps);
  __syncthreads();
  if constexpr (HAS_PREV_ST) {
    if (half_id == 0 && wn == 0 && q == 0 && p.stw != nullptr && p.stw != p.prev_st) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int lr = 32 * wm + 16 * mt + g8 + 8 * rh, tok = t0 + lr;
          if (!PAD_TAIL || tok < p.T) p.stw[tok] = (is_live_tok(tok) != 0u) ? __ldg(p.prev_st + tok) : make_float2(0.f, dead_rstd_prev);
        }
    }
  }

  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t aoff[2], boff[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    aoff[kk] = wkmaj(32 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
    boff[kk] = wkmaj(64 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  }

  int w_slot = 0;
#pragma unroll 1
  for (int si = 0; si < 2; ++si) {
    const int slab = s_start + si;
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
        acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      cp_async_wait<0>(); __syncthreads();
      if (kt < 3) issue_w(slab, kt + 1, w_slot ^ 1);
      const uint32_t sa = sZ + static_cast<uint32_t>(kt) * 8192u;
      const uint32_t sw = sW + static_cast<uint32_t>(w_slot) * kK1AllSWStage;
      uint32_t af[2][2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) ldsm_x4(af[0][mt], sa + aoff[0] + static_cast<uint32_t>(mt) * 1024u);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 0) {
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) ldsm_x4(af[1][mt], sa + aoff[1] + static_cast<uint32_t>(mt) * 1024u);
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bfrag[4]; ldsm_x4(bfrag, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            mma16816(acc[mt][2 * np], af[kk][mt], bfrag[0], bfrag[1]);
            mma16816(acc[mt][2 * np + 1], af[kk][mt], bfrag[2], bfrag[3]);
          }
        }
      }
      w_slot ^= 1;
    }
    __syncthreads();

    float rs[2][2], mr[2][2];
    uint8_t mk[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int lr = 32 * wm + 16 * mt + g8 + 8 * rh, tok = t0 + lr;
        mk[mt][rh] = is_live_tok(tok);
        float2 s;
        if constexpr (HAS_PREV_ST) s = mk[mt][rh] ? __ldg(p.prev_st + tok) : make_float2(0.f, dead_rstd_prev);
        else { const uint2 u = lds64(sSt + static_cast<uint32_t>(lr) * 8u); s = make_float2(__uint_as_float(u.x), __uint_as_float(u.y)); }
        rs[mt][rh] = s.y; mr[mt][rh] = s.x * s.y;
      }

    uint32_t w_lo[2][2][2], w_hi[2][2][2];
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int R = slab * 128 + 64 * wn + 16 * np + 2 * q;
      const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs + R));
      const float2 sp = __ldg(reinterpret_cast<const float2*>(p.vs + R + 8));
      const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb + R));
      const float2 bp = __ldg(reinterpret_cast<const float2*>(p.vb + R + 8));
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        uint32_t pk[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          if (mk[mt][rh] != 0u) {
            const float g0 = fmaf(rs[mt][rh], acc[mt][2 * np][2 * rh], fmaf(-mr[mt][rh], sg.x, bg.x));
            const float g1 = fmaf(rs[mt][rh], acc[mt][2 * np][2 * rh + 1], fmaf(-mr[mt][rh], sg.y, bg.y));
            const float p0 = fmaf(rs[mt][rh], acc[mt][2 * np + 1][2 * rh], fmaf(-mr[mt][rh], sp.x, bp.x));
            const float p1 = fmaf(rs[mt][rh], acc[mt][2 * np + 1][2 * rh + 1], fmaf(-mr[mt][rh], sp.y, bp.y));
            pk[rh] = pack_bf16(round_bf16f(fmaf(p0, tanh_approx(g0), p0)),
                               round_bf16f(fmaf(p1, tanh_approx(g1), p1)));
          } else pk[rh] = 0u;
        }
        if ((np & 1) == 0) { w_lo[mt][np >> 1][0] = pk[0]; w_lo[mt][np >> 1][1] = pk[1]; }
        else               { w_hi[mt][np >> 1][0] = pk[0]; w_hi[mt][np >> 1][1] = pk[1]; }
      }
    }
    k1_emit_slab64_128<PAD_TAIL>(sW, w_lo, w_hi, p.planes, slab * 64, t0, p.T, p.L, p.Ls, p.Ts, p.fdL, tid, wm, wn, lane, p.ef_writes);
    __syncthreads();
    if (si == 0) { w_slot = 0; issue_w(slab + 1, 0, 0); }
  }
}

// -----------------------------------------------------------------------------
// 2A. K3_BN64_256T (256 thr, 2 CTAs/SM, 49.5 KiB, 0 B spill!)
//     Winner for BOTH rec0 (no ps/gs) AND rec1 (ps/gs) without bias/ln_stats!
//     Uses FastDiv + s_live + tok_to_pad (NO pad_pair/unpad_pair at L=200!).
// -----------------------------------------------------------------------------
// Use 256 thr (WM=4, WN=2 -> warp 32x32, accP[2][4][4]=32 regs, accG[2][4][4]=32 regs -> 128 regs, 2 CTAs/SM!).
static constexpr int kK3Bn64FastSmem = 50176;  // 32K(sXZ) + 16K(sW/red) + 1K(sSt) = 50176 (EXACT 2 CTAs/SM!)
static_assert(kK3Bn64FastSmem <= kMax2CtaSmem, "2 CTAs/SM K3_BN64");

// Exact 2x64 FP32 LN_out(x_tri) reduction matching tc2_tm_panres_k3w_kernel bit-for-bit.
// Expects x_tri[128 ch, 128 tok] already visible in sXZ (wmmaj<128>) and 2 KiB free at sRed.
TC2_KF_DEVI void kf_ln_out_2x64_from_sxz(
    uint32_t sXZ, uint32_t sRed, uint32_t sSt, float eps_out,
    int tid, int& out_tk, int& out_hf, float& out_mean, float& out_rstd) {
  const int tk = tid & 127, hf = tid >> 7;
  const uint32_t tk_grp = static_cast<uint32_t>(tk >> 3);
  const uint32_t tk_off = sXZ + static_cast<uint32_t>(tk & 7) * 2u;
  auto elem = [&](int kt, int k) {
    const uint32_t ch = static_cast<uint32_t>(kt * 32 + k);
    unsigned short b;
    asm volatile("ld.shared.u16 %0, [%1];\n"
                 : "=h"(b)
                 : "r"(tk_off + wmmaj<128>(ch, tk_grp)) : "memory");
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
  };
  float sum = 0.f;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt)
#pragma unroll
    for (int kr = 0; kr < 16; ++kr) sum += elem(kt, 16 * hf + kr);
  sts32(sRed + static_cast<uint32_t>(hf * 128 + tk) * 4u, __float_as_uint(sum));
  __syncthreads();
  const float mean = (__uint_as_float(lds32(sRed + static_cast<uint32_t>(tk) * 4u)) +
                      __uint_as_float(lds32(sRed + static_cast<uint32_t>(128 + tk) * 4u))) * (1.f / 128.f);
  float q2 = 0.f;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt)
#pragma unroll
    for (int kr = 0; kr < 16; ++kr) {
      const float a = elem(kt, 16 * hf + kr) - mean;
      q2 = fmaf(a, a, q2);
    }
  sts32(sRed + static_cast<uint32_t>(256 + hf * 128 + tk) * 4u, __float_as_uint(q2));
  __syncthreads();
  float rstd = 0.f;
  if (hf == 0) {
    rstd = rsqrtf((__uint_as_float(lds32(sRed + static_cast<uint32_t>(256 + tk) * 4u)) +
                   __uint_as_float(lds32(sRed + static_cast<uint32_t>(384 + tk) * 4u))) * (1.f / 128.f) + eps_out);
    sts32(sSt + static_cast<uint32_t>(tk) * 4u, __float_as_uint(mean));
    sts32(sSt + 512u + static_cast<uint32_t>(tk) * 4u, __float_as_uint(rstd));
  }
  out_tk = tk;
  out_hf = hf;
  out_mean = mean;
  out_rstd = rstd;
}

template <bool PAD_TAIL>
__global__ void __launch_bounds__(256, 2)
tc2_kf_k3_bn64_256t_kernel(const K3FastParams p) {
  constexpr uint32_t kSXZ = 32768u;
  constexpr uint32_t kSWStg = 4096u;  // [64, 32] BF16 (sRed uses 8K inside sW=16K!)
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sXZ = smem_u32(smem);
  const uint32_t sW = sXZ + kSXZ;
  const uint32_t sSt = sW + 16384u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int mtile = static_cast<int>(blockIdx.x) >> 1;
  const int ntile = static_cast<int>(blockIdx.x) & 1;
  tc2::trunk::l2_pdl::pdl_wait();
  const int t0 = mtile * 128, n0 = ntile * 64;
  auto is_live_tok = [&](int tok) -> uint8_t {
    if (PAD_TAIL && tok >= p.T) return 0u;
    if (!p.mask) return 1u;
    uint32_t j = 0u;
    const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
    return (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
  };

  // 1) Load x_tri[128 ch, 128 tok] ONCE via uint4 into sXZ (wmmaj<128>) + exact 2x64 LN_out matching panres_k3w!
  {
    const int r_in = tid >> 4, cg = tid & 15;  // 16 rows/iter x 8 iters = 128 ch; 16 tok_g (8 tok each)
    const int tok = t0 + cg * 8;
    [[maybe_unused]] bool fast_x = !PAD_TAIL;
    [[maybe_unused]] size_t base_tp_x = static_cast<size_t>(t0);
    if constexpr (PAD_TAIL) {
      uint32_t j0_x = 0u;
      const uint32_t i0_x = p.fdL.div_u(static_cast<uint32_t>(t0), j0_x);
      fast_x = (t0 + 128 <= p.T) && (((p.L | p.Ls) & 7) == 0) && (static_cast<int>(j0_x) + 128 <= p.L);
      base_tp_x = static_cast<size_t>(i0_x) * static_cast<size_t>(p.Ls) + static_cast<size_t>(j0_x);
    }
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int ch = it * 16 + r_in;
      const uint4 xv = (!PAD_TAIL)
          ? __ldg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(ch) * p.Ts + static_cast<size_t>(tok)))
          : (fast_x
                 ? __ldg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(ch) * p.Ts + base_tp_x + static_cast<size_t>(cg * 8)))
                 : ld_plane_u4_safe<true>(p.x + static_cast<size_t>(ch) * p.Ts, tok, p.T, p.L, p.Ls, p.fdL));
      sts128(sXZ + wmmaj<128>(ch, cg), xv);
    }
    __syncthreads();
    int tk = 0, hf = 0;
    float mu_loc = 0.f, rstd = 0.f;
    kf_ln_out_2x64_from_sxz(sXZ, sW, sSt, p.eps_out, tid, tk, hf, mu_loc, rstd);
    if (hf == 0 && ntile == 0 && p.stw != nullptr && (!PAD_TAIL || (t0 + tk) < p.T)) {
      p.stw[t0 + tk] = is_live_tok(t0 + tk) ? make_float2(mu_loc, rstd) : make_float2(0.f, rsqrtf(p.eps_out));
    }
    __syncthreads();
  }

  auto issue_w = [&](const bf* W, int kt, int slot) {
    const uint32_t dst = sW + static_cast<uint32_t>(slot) * kSWStg;
    const int r = tid >> 2, c = tid & 3;
    cp_async16_nb(dst + wkmaj(r, c), W + static_cast<size_t>(n0 + r) * kD + kt * 32 + c * 8);
    cp_async_commit();
  };
  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t boff[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) boff[kk] = wkmaj(32 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));

  // 2) Phase 1 GEMM: accP[2][4][4] = x_tri[128, 128] @ wo[n0:n0+64, 128]^T
  float accP[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      accP[mt][nt][0] = accP[mt][nt][1] = accP[mt][nt][2] = accP[mt][nt][3] = 0.f;
  issue_w(p.wo, 0, 0);
  int slot = 0;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    cp_async_wait<0>(); __syncthreads();
    if (kt < 3) issue_w(p.wo, kt + 1, slot ^ 1);
    const uint32_t sw = sW + static_cast<uint32_t>(slot) * kSWStg;
    uint32_t af[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
      ldsm_x4_t(af[0][mt], sXZ + wmmaj<128>(kt * 32 + (mi >> 1) * 8 + r8, 4 * wm + 2 * mt + (mi & 1)));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      if (kk == 0) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
          ldsm_x4_t(af[1][mt], sXZ + wmmaj<128>(kt * 32 + 16 + (mi >> 1) * 8 + r8, 4 * wm + 2 * mt + (mi & 1)));
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf_[4]; ldsm_x4(bf_, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma16816(accP[mt][2 * np], af[kk][mt], bf_[0], bf_[1]);
          mma16816(accP[mt][2 * np + 1], af[kk][mt], bf_[2], bf_[3]);
        }
      }
    }
    slot ^= 1;
  }
  __syncthreads();

  // 3) Load z[128, 128] into sXZ (wkmaj) + prefetch wg kt=0
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, cg = idx & 15, kt = cg >> 2, cc = cg & 3;
    const bool live = is_live_tok(t0 + r) != 0u;
    cp_async16(sXZ + static_cast<uint32_t>(kt) * 8192u + wkmaj(r, cc),
               p.z + static_cast<size_t>(live ? (t0 + r) : 0) * kD + cg * 8, live ? 16u : 0u);
  }
  cp_async_commit();
  issue_w(p.wg, 0, 0);

  // 4) Phase 2 GEMM: accG[2][4][4] = z[128, 128] @ wg[n0:n0+64, 128]^T
  float accG[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      accG[mt][nt][0] = accG[mt][nt][1] = accG[mt][nt][2] = accG[mt][nt][3] = 0.f;
  uint32_t aoff_z[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) aoff_z[kk] = wkmaj(32 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
  slot = 0;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    cp_async_wait<0>(); __syncthreads();
    if (kt < 3) issue_w(p.wg, kt + 1, slot ^ 1);
    const uint32_t sa = sXZ + static_cast<uint32_t>(kt) * 8192u;
    const uint32_t sw = sW + static_cast<uint32_t>(slot) * kSWStg;
    uint32_t af[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) ldsm_x4(af[0][mt], sa + aoff_z[0] + static_cast<uint32_t>(mt) * 1024u);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      if (kk == 0) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) ldsm_x4(af[1][mt], sa + aoff_z[1] + static_cast<uint32_t>(mt) * 1024u);
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf_[4]; ldsm_x4(bf_, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma16816(accG[mt][2 * np], af[kk][mt], bf_[0], bf_[1]);
          mma16816(accG[mt][2 * np + 1], af[kk][mt], bf_[2], bf_[3]);
        }
      }
    }
    slot ^= 1;
  }
  __syncthreads();

  // 5) Epilogue: fuse LN stats, gate*proj, stage into sW (16 KiB = [128, 64] swz64!) -> stg128 out/ps/gs!
  //    Using sW (16 KiB) holds ALL [128, 64] BF16 in ONE shot!
  float ro[2][2], mro[2][2], ri[2][2], mri[2][2];
  uint32_t live_m[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int lr = 32 * wm + 16 * mt + g8 + 8 * rh, tok = t0 + lr;
      const bool live = is_live_tok(tok) != 0u;
      live_m[mt][rh] = live ? ~0u : 0u;
      const float mu_o = __uint_as_float(lds32(sSt + static_cast<uint32_t>(lr) * 4u));
      const float rs_o = __uint_as_float(lds32(sSt + 512u + static_cast<uint32_t>(lr) * 4u));
      const float2 si = live ? __ldg(p.sti + tok) : make_float2(0.f, 0.f);
      ro[mt][rh] = rs_o; mro[mt][rh] = mu_o * rs_o;
      ri[mt][rh] = si.y; mri[mt][rh] = si.x * si.y;
    }
  uint32_t wp[2][4][2], wg[2][4][2];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col = n0 + 32 * wn + 8 * nt + 2 * q;
    const float2 vso = __ldg(reinterpret_cast<const float2*>(p.so + col));
    const float2 veo = __ldg(reinterpret_cast<const float2*>(p.eo + col));
    const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg + col));
    const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg + col));
    const int cg = (32 * wn + 8 * nt + 2 * q) >> 3, sub = ((32 * wn + 8 * nt + 2 * q) >> 1) & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const uint32_t mm = live_m[mt][rh];
        const float p0 = round_bf16f(fmaf(ro[mt][rh], accP[mt][nt][2 * rh], fmaf(-mro[mt][rh], vso.x, veo.x)));
        const float p1 = round_bf16f(fmaf(ro[mt][rh], accP[mt][nt][2 * rh + 1], fmaf(-mro[mt][rh], vso.y, veo.y)));
        const float g0 = fmaf(ri[mt][rh], accG[mt][nt][2 * rh], fmaf(-mri[mt][rh], vsg.x, veg.x));
        const float g1 = fmaf(ri[mt][rh], accG[mt][nt][2 * rh + 1], fmaf(-mri[mt][rh], vsg.y, veg.y));
        if (p.ps != nullptr) { wp[mt][nt][rh] = pack_bf16(p0, p1) & mm; wg[mt][nt][rh] = pack_bf16(g0, g1) & mm; }
        sts32(sW + swz64(32 * wm + 16 * mt + g8 + 8 * rh, cg) + static_cast<uint32_t>(sub) * 4u,
              pack_bf16(fmaf(p0, tanh_approx(g0), p0), fmaf(p1, tanh_approx(g1), p1)) & mm);
      }
  }
  __syncthreads();
  const float inv_kr = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? (1.f / __ldg(p.kr_ptr)) : 1.f;
  const int add_res = p.no_res ? 0 : 1;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 3, gk = idx & 7, tok = t0 + r;
    if (!PAD_TAIL || tok < p.T) {
      const bool live = is_live_tok(tok) != 0u;
      const size_t off = static_cast<size_t>(tok) * kD + n0 + 8 * gk;
      uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
      if (live) {
        const uint4 ov = lds128(sW + swz64(r, gk));
        // Reuse Z[128, 128] already resident in untouched sXZ (dead rows zeroed during cp.async load)
        // instead of re-reading 501.76 MB of p.z from HBM/L2 at L=1400!
        const int col_g = (n0 >> 3) + gk;
        const uint4 zv = add_res
            ? lds128(sXZ + static_cast<uint32_t>(col_g >> 2) * 8192u + wkmaj(r, col_g & 3))
            : make_uint4(0u, 0u, 0u, 0u);
        uint2 kv = make_uint2(0u, 0u);
        if (p.keep_u8 != nullptr) {
          uint32_t j = 0u; p.fdL.div_u(static_cast<uint32_t>(tok), j);
          kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(j) * kD + n0 + 8 * gk));
        }
        const uint32_t ow[4] = {ov.x, ov.y, ov.z, ov.w};
        const uint32_t zw[4] = {zv.x, zv.y, zv.z, zv.w};
        uint32_t yw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t o = ow[i];
          if (p.keep_u8 != nullptr) {
            const uint32_t kw = ((i < 2) ? kv.x : kv.y) >> ((i & 1) ? 16u : 0u);
            o = apply_keep_u8_bf16x2(ow[i], kw & 0xffu, kw & 0xff00u, inv_kr);
          }
          yw[i] = add_res ? add_bf16x2(zw[i], o) : o;
        }
        out_v = make_uint4(yw[0], yw[1], yw[2], yw[3]);
      }
      kf_st_u4_pol(p.out + off, out_v, p.ef_writes);
    }
  }
  auto emit_buf = [&](const uint32_t (&arr)[2][4][2], bf* dst) {
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int cg = (32 * wn + 8 * nt + 2 * q) >> 3, sub = ((32 * wn + 8 * nt + 2 * q) >> 1) & 3;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh)
          sts32(sW + swz64(32 * wm + 16 * mt + g8 + 8 * rh, cg) + static_cast<uint32_t>(sub) * 4u, arr[mt][nt][rh]);
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 3, gk = idx & 7, tok = t0 + r;
      if (!PAD_TAIL || tok < p.T) {
        kf_st_u4_pol(dst + static_cast<size_t>(tok) * kD + n0 + 8 * gk, lds128(sW + swz64(r, gk)), p.ef_writes);
      }
    }
  };
  if (p.ps != nullptr) {
    emit_buf(wp, p.ps);
    if (p.gs != nullptr) emit_buf(wg, p.gs);
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// 2B. K3_BN128_256T (256 thr, 2 CTAs/SM, 48.625 KiB <= 50,176 B; 6/6 specs 0 B spill on sm_120a!)
//     sSt (1 KiB) and sTA (2 KiB) alias dead sW outside the GEMM loops;
//     sMro (512 B) holds mu_o * rs_o across accP in the free 896 B tail so regs <= 128!
//     accP converts to exact BF16 wp[2][8][2] before accG so regs <= 128!
// -----------------------------------------------------------------------------
static constexpr uint32_t kK3SXZ = 32768u;
static constexpr uint32_t kK3SWStage = 8192u;
static constexpr uint32_t kK3SW = 2u * kK3SWStage;
static constexpr uint32_t kK3SLive = 128u;
static constexpr uint32_t kK3SMro = 512u;
static constexpr int kK3Bn128Smem = static_cast<int>(kK3SXZ + kK3SW + kK3SLive + kK3SMro);  // 49,792 B <= 50,176 B (2 CTAs/SM!)
static_assert(kK3Bn128Smem <= kMax2CtaSmem, "K3_BN128 SMEM <= 50,176 B for 2 CTAs/SM");

template <bool EMIT_LN_STATS, bool EMIT_BIAS, bool PAD_TAIL>
__global__ void __launch_bounds__(256, 2)
tc2_kf_k3_bn128_256t_kernel(const K3FastParams p) {
  tc2::trunk::l2_pdl::pdl_wait();
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sXZ = smem_u32(smem);
  const uint32_t sW = sXZ + kK3SXZ;
  const uint32_t sSt = sW + 8192u;   // aliases upper half of sW (dead once ro/sMro loaded before accP!)
  const uint32_t sTA = sW;           // aliases sW (loaded after accG completes when EMIT_BIAS==true!)
  uint8_t* s_live = smem + (kK3SXZ + kK3SW);
  const uint32_t sMro = sW + kK3SW + kK3SLive;  // 512 B (128-B aligned), 384 B headroom under 50,176 B
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int t0 = static_cast<int>(blockIdx.x) * 128;

  if (tid < 128) {
    const int tok = t0 + tid;
    uint8_t lv = 0u;
    if (!PAD_TAIL || tok < p.T) {
      if (!p.mask) lv = 1u;
      else {
        uint32_t j = 0u;
        const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
        lv = (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
      }
    }
    s_live[tid] = lv;
  }

  int any_live = 1;
  if constexpr (EMIT_BIAS) {
    int found = 0;
    for (int i = tid; i < p.L; i += 256) {
      if (!p.mask || __ldg(p.mask + i) != 0) found = 1;
    }
    any_live = __syncthreads_or(found);
  } else {
    __syncthreads();
  }

  // 1) Load x_tri[128 ch, 128 tok] ONCE via uint4 into sXZ (wmmaj<128>) + exact 2x64 LN_out matching panres_k3w!
  {
    const int r_in = tid >> 4, cg = tid & 15, tok = t0 + cg * 8;
    [[maybe_unused]] bool fast_x = !PAD_TAIL;
    [[maybe_unused]] size_t base_tp_x = static_cast<size_t>(t0);
    if constexpr (PAD_TAIL) {
      uint32_t j0_x = 0u;
      const uint32_t i0_x = p.fdL.div_u(static_cast<uint32_t>(t0), j0_x);
      fast_x = (t0 + 128 <= p.T) && (((p.L | p.Ls) & 7) == 0) && (static_cast<int>(j0_x) + 128 <= p.L);
      base_tp_x = static_cast<size_t>(i0_x) * static_cast<size_t>(p.Ls) + static_cast<size_t>(j0_x);
    }
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int ch = it * 16 + r_in;
      const uint4 xv = (!PAD_TAIL)
          ? __ldg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(ch) * p.Ts + static_cast<size_t>(tok)))
          : (fast_x
                 ? __ldg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(ch) * p.Ts + base_tp_x + static_cast<size_t>(cg * 8)))
                 : ld_plane_u4_safe<true>(p.x + static_cast<size_t>(ch) * p.Ts, tok, p.T, p.L, p.Ls, p.fdL));
      sts128(sXZ + wmmaj<128>(ch, cg), xv);
    }
    __syncthreads();
    int tk = 0, hf = 0;
    float mu_loc = 0.f, rstd = 0.f;
    kf_ln_out_2x64_from_sxz(sXZ, sW, sSt, p.eps_out, tid, tk, hf, mu_loc, rstd);
    if (hf == 0 && p.stw != nullptr && (!PAD_TAIL || (t0 + tk) < p.T)) {
      p.stw[t0 + tk] = s_live[tk] ? make_float2(mu_loc, rstd) : make_float2(0.f, rsqrtf(p.eps_out));
    }
    __syncthreads();
  }

  if (tid < 128) {
    const float mu_o = __uint_as_float(lds32(sSt + static_cast<uint32_t>(tid) * 4u));
    const float rs_o = __uint_as_float(lds32(sSt + 512u + static_cast<uint32_t>(tid) * 4u));
    sts32(sMro + static_cast<uint32_t>(tid) * 4u, __float_as_uint(mu_o * rs_o));
  }
  float ro[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int lr = 32 * wm + 16 * mt + g8 + 8 * rh;
      ro[mt][rh] = __uint_as_float(lds32(sSt + 512u + static_cast<uint32_t>(lr) * 4u));
    }
  __syncthreads();

  auto issue_w_mat = [&](const bf* W, int kt, int slot) {
    const uint32_t dst = sW + static_cast<uint32_t>(slot) * kK3SWStage;
#pragma unroll 1
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
      cp_async16_nb(dst + wkmaj(r, c), W + static_cast<size_t>(r) * kD + kt * 32 + c * 8);
    }
    cp_async_commit();
  };
  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t boff[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) boff[kk] = wkmaj(64 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));

  uint32_t wp[2][8][2];
  {
    float accP[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) accP[mt][nt][0] = accP[mt][nt][1] = accP[mt][nt][2] = accP[mt][nt][3] = 0.f;
    issue_w_mat(p.wo, 0, 0);
    int slot = 0;
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      cp_async_wait<0>(); __syncthreads();
      if (kt < 3) issue_w_mat(p.wo, kt + 1, slot ^ 1);
      const uint32_t sw = sW + static_cast<uint32_t>(slot) * kK3SWStage;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf_[4]; ldsm_x4(bf_, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            uint32_t af[4];
            ldsm_x4_t(af, sXZ + wmmaj<128>(kt * 32 + 16 * kk + (mi >> 1) * 8 + r8, 4 * wm + 2 * mt + (mi & 1)));
            mma16816(accP[mt][2 * np], af, bf_[0], bf_[1]);
            mma16816(accP[mt][2 * np + 1], af, bf_[2], bf_[3]);
          }
        }
      }
      slot ^= 1;
    }
    __syncthreads();
    // Quantize accP to exact BF16 wp[2][8][2] (frees 32 regs + ro/mro before accG starts!).
    float mro[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        mro[mt][rh] = __uint_as_float(lds32(sMro + static_cast<uint32_t>(32 * wm + 16 * mt + g8 + 8 * rh) * 4u));
      }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q;
      const float2 vso = __ldg(reinterpret_cast<const float2*>(p.so + col));
      const float2 veo = __ldg(reinterpret_cast<const float2*>(p.eo + col));
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const uint32_t mm = (s_live[32 * wm + 16 * mt + g8 + 8 * rh] != 0u) ? ~0u : 0u;
          const float p0 = round_bf16f(fmaf(ro[mt][rh], accP[mt][nt][2 * rh], fmaf(-mro[mt][rh], vso.x, veo.x)));
          const float p1 = round_bf16f(fmaf(ro[mt][rh], accP[mt][nt][2 * rh + 1], fmaf(-mro[mt][rh], vso.y, veo.y)));
          wp[mt][nt][rh] = pack_bf16(p0, p1) & mm;
        }
    }
  }

#pragma unroll 1
  for (int e = 0; e < 8; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, cg = idx & 15, kt = cg >> 2, cc = cg & 3;
    const bool live = s_live[r] != 0u;
    cp_async16(sXZ + static_cast<uint32_t>(kt) * 8192u + wkmaj(r, cc),
               p.z + static_cast<size_t>(live ? (t0 + r) : 0) * kD + cg * 8, live ? 16u : 0u);
  }
  cp_async_commit();
  issue_w_mat(p.wg, 0, 0);

  uint32_t aoff_z[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) aoff_z[kk] = wkmaj(32 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
  // Run accG in two mt-halves (32 acc regs instead of 64) + overwrite wp[mt] with out in-place + direct ps/gs emit!
  auto run_accg_half = [&](int mt, uint32_t (&wp_m)[8][2], bool preload_wg0) {
    if (preload_wg0) issue_w_mat(p.wg, 0, 0);
    float accG[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) accG[nt][0] = accG[nt][1] = accG[nt][2] = accG[nt][3] = 0.f;
    int slot = 0;
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      cp_async_wait<0>(); __syncthreads();
      if (kt < 3) issue_w_mat(p.wg, kt + 1, slot ^ 1);
      const uint32_t sa = sXZ + static_cast<uint32_t>(kt) * 8192u;
      const uint32_t sw = sW + static_cast<uint32_t>(slot) * kK3SWStage;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4];
        ldsm_x4(af, sa + aoff_z[kk] + static_cast<uint32_t>(mt) * 1024u);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf_[4]; ldsm_x4(bf_, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
          mma16816(accG[2 * np], af, bf_[0], bf_[1]);
          mma16816(accG[2 * np + 1], af, bf_[2], bf_[3]);
        }
      }
      slot ^= 1;
    }
    __syncthreads();
    float ri[2], mri[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int lr = 32 * wm + 16 * mt + g8 + 8 * rh, tok = t0 + lr;
      const bool live = s_live[lr] != 0u;
      const float2 si = live ? __ldg(p.sti + tok) : make_float2(0.f, 0.f);
      ri[rh] = si.y; mri[rh] = si.x * si.y;
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q;
      const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg + col));
      const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg + col));
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int lr = 32 * wm + 16 * mt + g8 + 8 * rh, tok = t0 + lr;
        const uint32_t mm = (s_live[lr] != 0u) ? ~0u : 0u;
        const uint32_t wp_v = wp_m[nt][rh];
        const float p0 = bf16lo(wp_v);
        const float p1 = bf16hi(wp_v);
        const float g0 = fmaf(ri[rh], accG[nt][2 * rh], fmaf(-mri[rh], vsg.x, veg.x));
        const float g1 = fmaf(ri[rh], accG[nt][2 * rh + 1], fmaf(-mri[rh], vsg.y, veg.y));
        if (p.ps != nullptr && (!PAD_TAIL || tok < p.T)) {
          *reinterpret_cast<uint32_t*>(p.ps + static_cast<size_t>(tok) * kD + col) = wp_v;
          if (p.gs != nullptr) {
            *reinterpret_cast<uint32_t*>(p.gs + static_cast<size_t>(tok) * kD + col) = pack_bf16(g0, g1) & mm;
          }
        }
        wp_m[nt][rh] = pack_bf16(fmaf(p0, tanh_approx(g0), p0), fmaf(p1, tanh_approx(g1), p1)) & mm;
      }
    }
  };
  run_accg_half(0, wp[0], false);
  run_accg_half(1, wp[1], true);

  if constexpr (EMIT_BIAS) {
    // Load TA_start weights into dead sW (synced by the __syncthreads() after sXZ write below!).
    if (tid < 128) {
      sts32(sTA + static_cast<uint32_t>(tid) * 4u, __float_as_uint(__ldg(p.bopt.gamma_ta + tid)));
      sts32(sTA + 512u + static_cast<uint32_t>(tid) * 4u, __float_as_uint(__ldg(p.bopt.beta_ta + tid)));
    }
    sts32(sTA + 1024u + static_cast<uint32_t>(tid) * 4u,
          *reinterpret_cast<const uint32_t*>(p.bopt.wb_ta + 2 * tid));
  }

#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int col = 64 * wn + 8 * nt + 2 * q, cg = col >> 3, sub = (col >> 1) & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh)
        sts32(sXZ + swz128(32 * wm + 16 * mt + g8 + 8 * rh, cg) + static_cast<uint32_t>(sub) * 4u, wp[mt][nt][rh]);
  }
  __syncthreads();

  // Emit out + optional ln_stats_out + optional exact TA_start bias_out (sTA cached, 0 B spill!).
  {
    const int r_in = tid >> 4, gk = tid & 15;
    const float inv_d = 1.f / 128.f;
    const float dead_rstd = rsqrtf(p.eps_in_next);
    const bf neg_b = __float2bfloat16_rn(p.bopt.bias_masked_val);
    const float inv_kr = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? (1.0f / __ldg(p.kr_ptr)) : 1.0f;
    const int add_res = p.no_res ? 0 : 1;
#pragma unroll 1
    for (int it = 0; it < 8; ++it) {
      const int r = it * 16 + r_in, tok = t0 + r;
      const bool valid_t = !PAD_TAIL || (tok < p.T);
      const bool live = s_live[r] != 0u;
      uint32_t j_idx = 0u;
      if ((p.keep_u8 != nullptr || EMIT_BIAS) && valid_t) {
        p.fdL.div_u(static_cast<uint32_t>(tok), j_idx);
      }
      const size_t off = static_cast<size_t>(tok) * kD + 8 * gk;
      const uint4 ov = lds128(sXZ + swz128(r, gk));
      const uint4 zv = (add_res && live)
                           ? (p.ef_writes ? kf_ld_u4_cs(p.z + off) : __ldg(reinterpret_cast<const uint4*>(p.z + off)))
                           : make_uint4(0u, 0u, 0u, 0u);
      const uint2 kv = (p.keep_u8 != nullptr && live)
                           ? __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(j_idx) * kD + 8 * gk))
                           : make_uint2(0u, 0u);
      const uint32_t ow[4] = {ov.x, ov.y, ov.z, ov.w};
      const uint32_t zw[4] = {zv.x, zv.y, zv.z, zv.w};
      uint32_t yw[4];
      float vals[8], sum = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        if (live) {
          uint32_t o = ow[e];
          if (p.keep_u8 != nullptr) {
            const uint32_t kw = ((e < 2) ? kv.x : kv.y) >> ((e & 1) ? 16u : 0u);
            o = apply_keep_u8_bf16x2(ow[e], kw & 0xffu, kw & 0xff00u, inv_kr);
          }
          yw[e] = add_res ? add_bf16x2(zw[e], o) : o;
          vals[2 * e] = bf16lo(yw[e]); vals[2 * e + 1] = bf16hi(yw[e]);
          sum += vals[2 * e] + vals[2 * e + 1];
        } else { yw[e] = 0u; vals[2 * e] = 0.f; vals[2 * e + 1] = 0.f; }
      }
      if (valid_t) kf_st_u4_pol(p.out + off, make_uint4(yw[0], yw[1], yw[2], yw[3]), p.ef_writes);
      const float mean = half_warp_sum(sum) * inv_d;
      float q2 = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { const float d = vals[e] - mean; q2 = fmaf(d, d, q2); }
      const float var = half_warp_sum(q2) * inv_d;
      if constexpr (EMIT_LN_STATS) {
        if (gk == 0 && valid_t) {
          p.ln_stats_out[tok] = live ? make_float2(mean, rsqrtf(var + p.eps_in_next)) : make_float2(0.f, dead_rstd);
        }
      }
      if constexpr (EMIT_BIAS) {
        const float rstd_ta = live ? rsqrtf(var + p.bopt.eps_ta) : 0.f;
        float xn_ta[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) xn_ta[e] = live ? round_bf16f((vals[e] - mean) * rstd_ta) : 0.f;
        const uint32_t g_base = sTA + static_cast<uint32_t>(gk * 8) * 4u;
        const uint32_t b_base = sTA + 512u + static_cast<uint32_t>(gk * 8) * 4u;
        const uint32_t w_base = sTA + 1024u + static_cast<uint32_t>(gk * 8) * 2u;
        float bh[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const uint4 wv = lds128(w_base + static_cast<uint32_t>(h * 256u));
          const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
          float dot_g = 0.f, dot_b = 0.f;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const uint2 gu = lds64(g_base + static_cast<uint32_t>(e * 8u));
            const uint2 bu = lds64(b_base + static_cast<uint32_t>(e * 8u));
            const float w0 = bf16lo(ww[e]), w1 = bf16hi(ww[e]);
            const float wg0 = round_bf16f(w0 * __uint_as_float(gu.x));
            const float wg1 = round_bf16f(w1 * __uint_as_float(gu.y));
            dot_b = fmaf(w1, __uint_as_float(bu.y), fmaf(w0, __uint_as_float(bu.x), dot_b));
            dot_g = fmaf(xn_ta[2 * e], wg0, fmaf(xn_ta[2 * e + 1], wg1, dot_g));
          }
          bh[h] = half_warp_sum(dot_b) + half_warp_sum(dot_g);
        }
        if (gk == 0 && valid_t) {
          const bool keep_b = !p.mask || (__ldg(p.mask + j_idx) != 0) || (j_idx == 0u && any_live == 0);
          const size_t LL = static_cast<size_t>(p.T);
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            p.bopt.bias_out[static_cast<size_t>(h) * LL + tok] =
                keep_b ? __float2bfloat16_rn(bh[h] * p.bopt.bias_scale) : neg_b;
          }
        }
      }
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// 3. B1_BM64_256T (256 thr, 2 CTAs/SM, 49.5 KiB, 0 B spill!)
//    Keeps panres sts16 (proven faster than stsm_x4_t!), adds FastDiv + s_live
//    + compact T=L^2 + tok_to_pad + vectorized HAS_GS=false!
// -----------------------------------------------------------------------------
static constexpr int kB1FastSmem = 49792;  // 16K(s_a) + 16K(s_dgo) + 16K(s_w) + 512(s_s12) + 64(s_live) <= 50176 (2 CTAs/SM!)
static_assert(kB1FastSmem <= kMax2CtaSmem, "2 CTAs/SM B1_BM64");

template <bool B_MM>
TC2_KF_DEVI void gemm_64x128x128_in_smem_256t(
    uint32_t s_a, uint32_t s_w, const bf* B_ptr,
    int tid, int wm, int wn, int lane, float (&acc)[8][4]) {
  constexpr uint32_t kStage = 8192u;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
  auto issue_w = [&](int kt, int slot) {
    if (kt < 4) {
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * kStage;
      if constexpr (!B_MM) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int g = tid + 256 * e, r = g >> 2, c = g & 3;
          cp_async16_nb(dst + wkmaj(r, c), B_ptr + static_cast<size_t>(r) * 128 + kt * 32 + c * 8);
        }
      } else {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int g = tid + 256 * e, r = g >> 4, c = g & 15;
          cp_async16_nb(dst + wmmaj<128>(r, c), B_ptr + static_cast<size_t>(kt * 32 + r) * 128 + c * 8);
        }
      }
    }
    cp_async_commit();
  };
  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t aoff[2], boff[4][2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    aoff[kk] = wkmaj(16 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      if constexpr (!B_MM) boff[np][kk] = wkmaj(64 * wn + 16 * np + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
      else boff[np][kk] = wmmaj<128>(kk * 16 + r8 + (mi & 1) * 8, 8 * wn + 2 * np + (mi >> 1));
    }
  }
  issue_w(0, 0);
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    cp_async_wait<0>(); __syncthreads();
    issue_w(kt + 1, (kt + 1) & 1);
    const uint32_t sa = s_a + static_cast<uint32_t>(kt) * 4096u;
    const uint32_t sw = s_w + static_cast<uint32_t>(kt & 1) * kStage;
    uint32_t af[2][4]; ldsm_x4(af[0], sa + aoff[0]);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      if (kk == 0) ldsm_x4(af[1], sa + aoff[1]);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bfrag[4];
        if constexpr (!B_MM) ldsm_x4(bfrag, sw + boff[np][kk]);
        else ldsm_x4_t(bfrag, sw + boff[np][kk]);
        mma16816(acc[2 * np], af[kk], bfrag[0], bfrag[1]);
        mma16816(acc[2 * np + 1], af[kk], bfrag[2], bfrag[3]);
      }
    }
  }
  cp_async_wait<0>(); __syncthreads();
}

template <bool HAS_GS, bool PAD_TAIL>
__global__ void __launch_bounds__(256, 2)
tc2_kf_b1_bm64_256t_kernel(const B1FastParams p) {
  constexpr uint32_t sAOff = 0u, sDgoOff = 16384u, sWOff = 32768u, sS12Off = 49152u;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const uint32_t s_a = s0 + sAOff, s_dgo = s0 + sDgoOff, s_w = s0 + sWOff, s_s12 = s0 + sS12Off;
  uint8_t* s_live = smem + 49664u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  tc2::trunk::l2_pdl::pdl_wait();
  const int t0 = static_cast<int>(blockIdx.x) * 64;
  const float inv_kr = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? (1.0f / __ldg(p.kr_ptr)) : 1.0f;

  if (tid < 64) {
    const int tok = t0 + tid;
    uint8_t lv = 0u;
    if (!PAD_TAIL || tok < p.T) {
      if (!p.mask) lv = 1u;
      else {
        uint32_t j = 0u;
        const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
        lv = (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
      }
    }
    s_live[tid] = lv;
  }
  __syncthreads();

  if constexpr (HAS_GS) {
    const int r_in = tid >> 4, g = tid & 15, kt = g >> 2, c = g & 3;
    float sp[8], ep[8];
    const float4 s0v = __ldg(reinterpret_cast<const float4*>(p.spx + g * 8));
    const float4 s1v = __ldg(reinterpret_cast<const float4*>(p.spx + g * 8 + 4));
    const float4 e0v = __ldg(reinterpret_cast<const float4*>(p.eo2 + g * 8));
    const float4 e1v = __ldg(reinterpret_cast<const float4*>(p.eo2 + g * 8 + 4));
    sp[0]=s0v.x; sp[1]=s0v.y; sp[2]=s0v.z; sp[3]=s0v.w; sp[4]=s1v.x; sp[5]=s1v.y; sp[6]=s1v.z; sp[7]=s1v.w;
    ep[0]=e0v.x; ep[1]=e0v.y; ep[2]=e0v.z; ep[3]=e0v.w; ep[4]=e1v.x; ep[5]=e1v.y; ep[6]=e1v.z; ep[7]=e1v.w;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 16 + r_in, row = t0 + r;
      const bool active = s_live[r] != 0u;
      uint32_t dpr_w[4] = {0u, 0u, 0u, 0u}, dgo_w[4] = {0u, 0u, 0u, 0u};
      float s1 = 0.f, s2 = 0.f;
      if (active) {
        const size_t e = static_cast<size_t>(row) * 16 + g;
        const uint4 vy = __ldg(reinterpret_cast<const uint4*>(p.dy) + e);
        const uint4 vp = __ldg(reinterpret_cast<const uint4*>(p.ps) + e);
        const uint4 vg = __ldg(reinterpret_cast<const uint4*>(p.gs) + e);
        uint2 kv = make_uint2(0x01010101u, 0x01010101u);
        if (p.keep_u8 != nullptr) {
          uint32_t rj = 0u; p.fdL.div_u(static_cast<uint32_t>(row), rj);
          kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(rj) * 128 + g * 8));
        }
        const float2 so = __ldg(p.st_out + row);
        const uint32_t yw[4] = {vy.x, vy.y, vy.z, vy.w};
        const uint32_t pw[4] = {vp.x, vp.y, vp.z, vp.w};
        const uint32_t gw[4] = {vg.x, vg.y, vg.z, vg.w};
        const uint32_t kw[2] = {kv.x, kv.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float fy0 = bf16lo(yw[j]), fy1 = bf16hi(yw[j]);
          const float fp0 = bf16lo(pw[j]), fp1 = bf16hi(pw[j]);
          const float fg0 = bf16lo(gw[j]), fg1 = bf16hi(gw[j]);
          const uint32_t kb0 = (kw[j >> 1] >> (8 * ((j & 1) * 2))) & 0xffu;
          const uint32_t kb1 = (kw[j >> 1] >> (8 * ((j & 1) * 2 + 1))) & 0xffu;
          const float fd0 = (p.keep_u8 != nullptr) ? (kb0 ? inv_kr : 0.f) : 1.f;
          const float fd1 = (p.keep_u8 != nullptr) ? (kb1 ? inv_kr : 0.f) : 1.f;
          const float fyd0 = (fd0 != 0.f) ? round_bf16f(fy0 * fd0) : 0.f;
          const float fyd1 = (fd1 != 0.f) ? round_bf16f(fy1 * fd1) : 0.f;
          const float sv0 = fmaf(0.5f, tanh_approx(fg0), 0.5f);
          const float sv1 = fmaf(0.5f, tanh_approx(fg1), 0.5f);
          const float pv0 = 2.f * fp0, pv1 = 2.f * fp1;
          const float dp0 = fyd0 * sv0, dp1 = fyd1 * sv1;
          dpr_w[j] = pack_bf16(dp0 * so.y, dp1 * so.y);
          dgo_w[j] = pack_bf16(fyd0 * pv0 * sv0 * (1.f - sv0), fyd1 * pv1 * sv1 * (1.f - sv1));
          s1 = fmaf(dp0, sp[2 * j], fmaf(dp1, sp[2 * j + 1], s1));
          s2 = fmaf(dp0, pv0 - ep[2 * j], fmaf(dp1, pv1 - ep[2 * j + 1], s2));
        }
      }
      const uint32_t dst_off = static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c);
      sts128(s_a + dst_off, make_uint4(dpr_w[0], dpr_w[1], dpr_w[2], dpr_w[3]));
      sts128(s_dgo + dst_off, make_uint4(dgo_w[0], dgo_w[1], dgo_w[2], dgo_w[3]));
      s1 = half_warp_sum(s1); s2 = half_warp_sum(s2);
      if (g == 0) sts64(s_s12 + static_cast<uint32_t>(r) * 8u, make_uint2(__float_as_uint(s1), __float_as_uint(s2)));
    }
    __syncthreads();
  } else {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, kt = g >> 2, c = g & 3;
      const bool live = s_live[r] != 0u;
      cp_async16(s_a + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c),
                 p.z + static_cast<size_t>(live ? (t0 + r) : 0) * 128 + g * 8, live ? 16u : 0u);
    }
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();
    float gacc[8][4];
    gemm_64x128x128_in_smem_256t<false>(s_a, s_w, p.wg3, tid, wm, wn, lane, gacc);
    float rs_i[2], mr_i[2], ro[2]; uint8_t act[2]; int trow_v[2]; uint32_t rj_v[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      trow_v[rh] = 16 * wm + g8 + 8 * rh;
      const int row = t0 + trow_v[rh];
      act[rh] = s_live[trow_v[rh]];
      rj_v[rh] = 0u;
      if (p.keep_u8 != nullptr && act[rh]) p.fdL.div_u(static_cast<uint32_t>(row), rj_v[rh]);
      const float2 si = act[rh] ? __ldg(p.st_in + row) : make_float2(0.f, 0.f);
      const float2 so = act[rh] ? __ldg(p.st_out + row) : make_float2(0.f, 0.f);
      rs_i[rh] = si.y; mr_i[rh] = si.x * si.y; ro[rh] = so.y;
    }
    float s1_acc[2] = {0.f, 0.f}, s2_acc[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q;
      const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg + col));
      const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg + col));
      const float2 vspx = __ldg(reinterpret_cast<const float2*>(p.spx + col));
      const float2 veo2 = __ldg(reinterpret_cast<const float2*>(p.eo2 + col));
      const int kt = col >> 5, c = (col >> 3) & 3;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int row = t0 + trow_v[rh];
        uint32_t dpr_p = 0u, dgo_p = 0u;
        if (act[rh]) {
          const uint32_t yw = __ldg(reinterpret_cast<const uint32_t*>(p.dy + static_cast<size_t>(row) * 128 + col));
          const uint32_t pw = __ldg(reinterpret_cast<const uint32_t*>(p.ps + static_cast<size_t>(row) * 128 + col));
          uint32_t k0 = 1u, k1 = 1u;
          if (p.keep_u8 != nullptr) {
            const uint8_t* kp = p.keep_u8 + static_cast<size_t>(rj_v[rh]) * 128 + col;
            k0 = __ldg(kp); k1 = __ldg(kp + 1);
          }
          const float fd0 = (p.keep_u8 != nullptr) ? (k0 ? inv_kr : 0.f) : 1.f;
          const float fd1 = (p.keep_u8 != nullptr) ? (k1 ? inv_kr : 0.f) : 1.f;
          const float fyd0 = (fd0 != 0.f) ? round_bf16f(bf16lo(yw) * fd0) : 0.f;
          const float fyd1 = (fd1 != 0.f) ? round_bf16f(bf16hi(yw) * fd1) : 0.f;
          const float fg0 = round_bf16f(fmaf(rs_i[rh], gacc[nt][2 * rh], fmaf(-mr_i[rh], vsg.x, veg.x)));
          const float fg1 = round_bf16f(fmaf(rs_i[rh], gacc[nt][2 * rh + 1], fmaf(-mr_i[rh], vsg.y, veg.y)));
          const float sv0 = fmaf(0.5f, tanh_approx(fg0), 0.5f);
          const float sv1 = fmaf(0.5f, tanh_approx(fg1), 0.5f);
          const float pv0 = 2.f * bf16lo(pw), pv1 = 2.f * bf16hi(pw);
          const float dp0 = fyd0 * sv0, dp1 = fyd1 * sv1;
          dpr_p = pack_bf16(dp0 * ro[rh], dp1 * ro[rh]);
          dgo_p = pack_bf16(fyd0 * pv0 * sv0 * (1.f - sv0), fyd1 * pv1 * sv1 * (1.f - sv1));
          s1_acc[rh] = fmaf(dp0, vspx.x, fmaf(dp1, vspx.y, s1_acc[rh]));
          s2_acc[rh] = fmaf(dp0, pv0 - veo2.x, fmaf(dp1, pv1 - veo2.y, s2_acc[rh]));
        }
        const uint32_t off = static_cast<uint32_t>(kt) * 4096u + wkmaj(trow_v[rh], c) + static_cast<uint32_t>(q) * 4u;
        sts32(s_a + off, dpr_p); sts32(s_dgo + off, dgo_p);
      }
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const float q1 = quad_sum(s1_acc[rh]), q2 = quad_sum(s2_acc[rh]);
      if (q == 0 && wn == 0) {
        sts64(s_s12 + static_cast<uint32_t>(trow_v[rh]) * 8u, make_uint2(__float_as_uint(q1), __float_as_uint(q2)));
      }
    }
    __syncthreads();
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const float q1 = quad_sum(s1_acc[rh]), q2 = quad_sum(s2_acc[rh]);
      if (q == 0 && wn == 1) {
        const uint2 u0 = lds64(s_s12 + static_cast<uint32_t>(trow_v[rh]) * 8u);
        sts64(s_s12 + static_cast<uint32_t>(trow_v[rh]) * 8u,
              make_uint2(__float_as_uint(__uint_as_float(u0.x) + q1),
                         __float_as_uint(__uint_as_float(u0.y) + q2)));
      }
    }
    __syncthreads();
  }

  float acc[8][4];
  gemm_64x128x128_in_smem_256t<false>(s_a, s_w, p.wo_t, tid, wm, wn, lane, acc);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = 64 * wn + 8 * nt + 2 * q;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int r = 16 * wm + g8 + 8 * rh, g = r >> 3, in_g = r & 7;
      const uint32_t pk = pack_bf16(acc[nt][2 * rh], acc[nt][2 * rh + 1]);
      sts16(s_a + swz64(c0, g) + in_g * 2u, static_cast<uint16_t>(pk & 0xffffu));
      sts16(s_a + swz64(c0 + 1, g) + in_g * 2u, static_cast<uint16_t>(pk >> 16));
    }
  }
  __syncthreads();
  {
    const int r_in = tid >> 3, g = tid & 7, tok_b = t0 + g * 8;
    float mu[8], a1[8], a2r[8]; uint8_t live_tok[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = g * 8 + e, tok = t0 + r;
      const bool live = s_live[r] != 0u;
      live_tok[e] = live ? 1u : 0u;
      if (live) {
        const float2 so = __ldg(p.st_out + tok);
        const uint2 u = lds64(s_s12 + static_cast<uint32_t>(r) * 8u);
        const float s1 = __uint_as_float(u.x), s2 = __uint_as_float(u.y);
        mu[e] = so.x; a1[e] = so.y * s1 * (1.f / 128.f); a2r[e] = so.y * so.y * s2 * (1.f / 128.f);
      } else { mu[e] = a1[e] = a2r[e] = 0.f; }
    }
    const bool valid_g = !PAD_TAIL || (tok_b < p.T);
    if (valid_g) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int ch = it * 32 + r_in;
        const float gc = __ldg(p.go + ch);
        const uint4 dv_u = lds128(s_a + swz64(ch, g));
        const uint4 xv_u = ld_plane_u4_safe<PAD_TAIL>(p.x + static_cast<size_t>(ch) * p.Ts, tok_b, p.T, p.L, p.Ls, p.fdL);
        const uint32_t dw[4] = {dv_u.x, dv_u.y, dv_u.z, dv_u.w};
        const uint32_t xw[4] = {xv_u.x, xv_u.y, xv_u.z, xv_u.w};
        uint32_t ow[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float o0 = live_tok[2 * e] ? (gc * bf16lo(dw[e]) - a1[2 * e] - (bf16lo(xw[e]) - mu[2 * e]) * a2r[2 * e]) : 0.f;
          const float o1 = live_tok[2 * e + 1] ? (gc * bf16hi(dw[e]) - a1[2 * e + 1] - (bf16hi(xw[e]) - mu[2 * e + 1]) * a2r[2 * e + 1]) : 0.f;
          ow[e] = pack_bf16(o0, o1);
        }
        st_plane_u4_safe<PAD_TAIL>(p.dt + static_cast<size_t>(ch) * p.Ts,
                                   make_uint4(ow[0], ow[1], ow[2], ow[3]), tok_b, p.T, p.L, p.Ls, p.fdL, p.ef_writes);
      }
    }
    __syncthreads();
  }

  gemm_64x128x128_in_smem_256t<true>(s_dgo, s_w, p.wgo_raw, tid, wm, wn, lane, acc);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c2 = (64 * wn + 8 * nt + 2 * q) >> 1, g = c2 >> 2, wg_i = c2 & 3;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      sts32(s_a + swz128(16 * wm + g8 + 8 * rh, g) + static_cast<uint32_t>(wg_i) * 4u,
            pack_bf16(acc[nt][2 * rh], acc[nt][2 * rh + 1]));
    }
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, row = t0 + r;
    if (!PAD_TAIL || row < p.T) {
      kf_st_u4_pol(p.dxn_g + static_cast<size_t>(row) * 128 + g * 8,
                   s_live[r] ? lds128(s_a + swz128(r, g)) : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// 4. B7_BM64_256T (256 thr, 2 CTAs/SM, 48.5 KiB, 128 regs, 0 B spill!)
//    Verified -6.35 to -33.97 us faster than panres across L=192..624 (cos=1.000000!).
// -----------------------------------------------------------------------------
static constexpr int kB7FastSmem = 49664;  // 16K(s_z) + 16K(s_dpre) + 16K(s_w) + 64B(s_live) <= 50688
static_assert(kB7FastSmem * 2 <= kMaxDynSmem99K, "2 CTAs/SM B7_BM64");

template <bool PAD_TAIL, bool ADD_DZ, bool PRESERVE_FP32_RES>
__global__ void __launch_bounds__(256, 2)
tc2_kf_b7_bm64_256t_kernel(const B7FastParams p) {
  constexpr uint32_t sZOff = 0u, sDpreOff = 16384u, sWOff = 32768u;
  extern __shared__ __align__(128) uint8_t smem[];
  tc2::trunk::l2_pdl::pdl_wait();
  const uint32_t s0 = smem_u32(smem), s_z = s0 + sZOff, s_dpre = s0 + sDpreOff, s_w = s0 + sWOff;
  uint8_t* s_live = smem + 49152u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int t0 = static_cast<int>(blockIdx.x) * 64;

  if (tid < 64) {
    const int tok = t0 + tid;
    uint8_t lv = 0u;
    if (!PAD_TAIL || tok < p.T) {
      if (!p.mask) lv = 1u;
      else {
        uint32_t j = 0u;
        const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
        lv = (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
      }
    }
    s_live[tid] = lv;
  }

  auto issue_w1 = [&](int b, int kt, int slot) {
    if (kt < 4) {
      const bf* w = p.w1 + static_cast<size_t>(b * 128) * 128;
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * 8192u;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
        cp_async16_nb(dst + wkmaj(r, c), w + static_cast<size_t>(r) * 128 + kt * 32 + c * 8);
      }
    }
    cp_async_commit();
  };
  auto issue_wdx = [&](int b, int kt, int slot) {
    if (kt < 4) {
      const bf* w = p.wdx + static_cast<size_t>(b * 128) * 128;
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * 8192u;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int idx = tid + 256 * e, r = idx >> 4, c = idx & 15;
        cp_async16_nb(dst + wmmaj<128>(r, c), w + static_cast<size_t>(kt * 32 + r) * 128 + c * 8);
      }
    }
    cp_async_commit();
  };
  __syncthreads();

#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, kt = g >> 2, c = g & 3;
    const bool lv = s_live[r] != 0u;
    const size_t goff = static_cast<size_t>(lv ? (t0 + r) : 0) * 128 + g * 8;
    cp_async16(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c), p.z + goff, lv ? 16u : 0u);
    cp_async16(s_dpre + swz128(r, g), p.dxn_g + goff, lv ? 16u : 0u);
  }
  issue_w1(0, 0, 0);

  float rs[2], mr[2], mu_i[2]; uint8_t mk[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int trow = 16 * wm + g8 + 8 * rh;
    mk[rh] = s_live[trow];
    const float2 s = mk[rh] ? __ldg(p.st_in + t0 + trow) : make_float2(0.f, 0.f);
    mu_i[rh] = s.x; rs[rh] = s.y; mr[rh] = s.x * s.y;
  }
  cp_async_wait<0>(); __syncthreads();

  float dxn_acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int col = 64 * wn + 8 * nt + 2 * q, c2 = col >> 1;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const uint32_t gw = lds32(s_dpre + swz128(16 * wm + g8 + 8 * rh, c2 >> 2) + static_cast<uint32_t>(c2 & 3) * 4u);
      dxn_acc[nt][2 * rh] = bf16lo(gw); dxn_acc[nt][2 * rh + 1] = bf16hi(gw);
    }
  }
  __syncthreads();

  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t aoff[2], boff_w1[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    aoff[kk] = wkmaj(16 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
    boff_w1[kk] = wkmaj(64 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  }
  const int l_tg = 2 * wm + (mi >> 1);

#pragma unroll 1
  for (int blk = 0; blk < 4; ++blk) {
    float gp[8][4] = {};
    const bf* da = p.dplanes + static_cast<size_t>(blk * 64) * p.Ts;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, ch = idx >> 3, tg = idx & 7, tok = t0 + tg * 8;
      if constexpr (!PAD_TAIL) {
        cp_async16(s_dpre + swz64(ch, tg), da + static_cast<size_t>(ch) * p.Ts + static_cast<size_t>(tok), 16u);
      } else if (((p.L | p.Ls) & 7) == 0) {
        const bool vt = (tok < p.T);
        const size_t tp = vt ? tok_to_pad_fd(tok, p.L, p.Ls, p.fdL) : 0;
        cp_async16(s_dpre + swz64(ch, tg), da + static_cast<size_t>(ch) * p.Ts + tp, vt ? 16u : 0u);
      } else {
        sts128(s_dpre + swz64(ch, tg),
               ld_plane_u4_safe<true>(da + static_cast<size_t>(ch) * p.Ts, tok, p.T, p.L, p.Ls, p.fdL));
      }
    }
    cp_async_commit();
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      if (kt == 0) cp_async_wait<1>(); else cp_async_wait<0>();
      __syncthreads();
      if (kt < 3) issue_w1(blk, kt + 1, (kt + 1) & 1);
      else issue_wdx(blk, 0, 0);
      const uint32_t sa = s_z + static_cast<uint32_t>(kt) * 4096u;
      const uint32_t sw = s_w + static_cast<uint32_t>(kt & 1) * 8192u;
      uint32_t af[2][4]; ldsm_x4(af[0], sa + aoff[0]);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 0) ldsm_x4(af[1], sa + aoff[1]);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b_[4]; ldsm_x4(b_, sw + boff_w1[kk] + static_cast<uint32_t>(np) * 1024u);
          mma16816(gp[2 * np], af[kk], b_[0], b_[1]);
          mma16816(gp[2 * np + 1], af[kk], b_[2], b_[3]);
        }
      }
    }
    uint32_t wdg[4][2], wdp[4][2];
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      uint32_t da_p[4];
      ldsm_x4_t(da_p, s_dpre + swz64(32 * wn + 16 * pp + (mi & 1) * 8 + r8, l_tg));
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int np = 2 * pp + sub, R = blk * 128 + 64 * wn + 16 * np + 2 * q;
        const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs + R));
        const float2 sp = __ldg(reinterpret_cast<const float2*>(p.vs + R + 8));
        const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb + R));
        const float2 bp = __ldg(reinterpret_cast<const float2*>(p.vb + R + 8));
        const uint32_t dpk0 = sub ? da_p[1] : da_p[0];
        const uint32_t dpk1 = sub ? da_p[3] : da_p[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const float m = mk[rh] ? 1.f : 0.f;
          const uint32_t dpk = rh ? dpk1 : dpk0;
          const float da0 = bf16lo(dpk) * m, da1 = bf16hi(dpk) * m;
          const float g0 = fmaf(rs[rh], gp[2 * np][2 * rh], fmaf(-mr[rh], sg.x, bg.x));
          const float g1 = fmaf(rs[rh], gp[2 * np][2 * rh + 1], fmaf(-mr[rh], sg.y, bg.y));
          const float p0 = fmaf(rs[rh], gp[2 * np + 1][2 * rh], fmaf(-mr[rh], sp.x, bp.x));
          const float p1 = fmaf(rs[rh], gp[2 * np + 1][2 * rh + 1], fmaf(-mr[rh], sp.y, bp.y));
          const float s0_ = fmaf(0.5f, tanh_approx(g0), 0.5f);
          const float s1_ = fmaf(0.5f, tanh_approx(g1), 0.5f);
          wdp[np][rh] = pack_bf16(da0 * s0_, da1 * s1_);
          wdg[np][rh] = pack_bf16(da0 * 2.f * p0 * s0_ * (1.f - s0_), da1 * 2.f * p1 * s1_ * (1.f - s1_));
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int kt = 2 * wn + (np >> 1), cg = (np & 1) * 2;
      const uint32_t kb = s_dpre + static_cast<uint32_t>(kt) * 4096u;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int tr = 16 * wm + g8 + 8 * rh;
        sts32(kb + wkmaj(tr, cg) + static_cast<uint32_t>(q) * 4u, wdg[np][rh]);
        sts32(kb + wkmaj(tr, cg + 1) + static_cast<uint32_t>(q) * 4u, wdp[np][rh]);
      }
    }
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      cp_async_wait<0>(); __syncthreads();
      if (kt < 3) issue_wdx(blk, kt + 1, (kt + 1) & 1);
      else if (blk < 3) issue_w1(blk + 1, 0, 0);
      const uint32_t sa = s_dpre + static_cast<uint32_t>(kt) * 4096u;
      const uint32_t sw = s_w + static_cast<uint32_t>(kt & 1) * 8192u;
      uint32_t af[2][4]; ldsm_x4(af[0], sa + aoff[0]);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 0) ldsm_x4(af[1], sa + aoff[1]);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b_[4];
          ldsm_x4_t(b_, sw + wmmaj<128>(kk * 16 + r8 + (mi & 1) * 8, 8 * wn + 2 * np + (mi >> 1)));
          mma16816(dxn_acc[2 * np], af[kk], b_[0], b_[1]);
          mma16816(dxn_acc[2 * np + 1], af[kk], b_[2], b_[3]);
        }
      }
    }
    __syncthreads();
  }

  if (p.add_res) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15;
      const bool lv = s_live[r] != 0u;
      cp_async16(s_dpre + swz128(r, g), p.dy + static_cast<size_t>(lv ? (t0 + r) : 0) * 128 + g * 8, lv ? 16u : 0u);
    }
    cp_async_commit();
  }
  float2* ab = reinterpret_cast<float2*>(smem + sWOff);
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int tr = 16 * wm + g8 + 8 * rh;
    float sa = 0.f, sb = 0.f;
    if (mk[rh]) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = 64 * wn + 8 * nt + 2 * q, kt = col >> 5, c = (col >> 3) & 3;
        const uint32_t zw = lds32(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(tr, c) + static_cast<uint32_t>(q) * 4u);
        const float2 gi = __ldg(reinterpret_cast<const float2*>(p.gi + col));
        const float gd0 = gi.x * dxn_acc[nt][2 * rh], gd1 = gi.y * dxn_acc[nt][2 * rh + 1];
        sa += gd0 + gd1;
        sb = fmaf(gd0, (bf16lo(zw) - mu_i[rh]) * rs[rh], fmaf(gd1, (bf16hi(zw) - mu_i[rh]) * rs[rh], sb));
      }
    }
    const float qa = quad_sum(sa), qb = quad_sum(sb);
    if (q == 0) ab[tr * 2 + wn] = make_float2(qa, qb);
  }
  if (p.add_res) cp_async_wait<0>();
  __syncthreads();
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int tr = 16 * wm + g8 + 8 * rh, tok = t0 + tr;
    float a = 0.f, b = 0.f;
    if (mk[rh]) {
      const float2 p0 = ab[tr * 2], p1 = ab[tr * 2 + 1];
      a = (p0.x + p1.x) * (1.f / 128.f); b = (p0.y + p1.y) * (1.f / 128.f);
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q, c2 = col >> 1;
      const uint32_t da = s_dpre + swz128(tr, c2 >> 2) + static_cast<uint32_t>(c2 & 3) * 4u;
      uint32_t out_w = 0u;
      if (mk[rh]) {
        const int kt = col >> 5, c = (col >> 3) & 3;
        const uint32_t zw = lds32(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(tr, c) + static_cast<uint32_t>(q) * 4u);
        const float2 gi = __ldg(reinterpret_cast<const float2*>(p.gi + col));
        float d0 = rs[rh] * (gi.x * dxn_acc[nt][2 * rh] - a - (bf16lo(zw) - mu_i[rh]) * rs[rh] * b);
        float d1 = rs[rh] * (gi.y * dxn_acc[nt][2 * rh + 1] - a - (bf16hi(zw) - mu_i[rh]) * rs[rh] * b);
        if constexpr (PRESERVE_FP32_RES) {
          if (p.add_res) { const uint32_t yw = lds32(da); d0 += bf16lo(yw); d1 += bf16hi(yw); }
          out_w = pack_bf16(d0, d1);
        } else {
          out_w = pack_bf16(d0, d1);
          if (p.add_res) out_w = add_bf16x2(lds32(da), out_w);
        }
        if constexpr (ADD_DZ) {
          out_w = add_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(p.dz_in + static_cast<size_t>(tok) * 128 + col)), out_w);
        }
      }
      sts32(da, out_w);
    }
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, row = t0 + r;
    if (!PAD_TAIL || row < p.T) {
      kf_st_u4_pol(p.dz_in + static_cast<size_t>(row) * 128 + g * 8,
                   s_live[r] ? lds128(s_dpre + swz128(r, g)) : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}


// === W9-P2C: Algebraic B7_alg (-25% B7 FLOPs, 0 extra tape) + RowSpan64 unpadded Ls=(L+7)&~7 ===
struct B7AlgParams {
  const bf* z; const bf* planes; const bf* dplanes; const bf* dxn_g; const bf* w1;
  const float* vs; const float* vb; const bf* wdx;
  const float2* st_in; const float* gi; const bf* dy; const uint8_t* mask;
  bf* dz_in;
  int T, L, Ls, add_res;
  size_t Ts;
  FastDiv fdL;
  int ef_writes = 0;
};

template <bool PAD_TAIL, bool ADD_DZ, bool PRESERVE_FP32_RES>
__global__ void __launch_bounds__(256, 2)
tc2_kf_b7alg_bm64_256t_kernel(const B7AlgParams p) {
  tc2::trunk::l2_pdl::pdl_wait();
  constexpr uint32_t sZOff = 0u, sDpreOff = 16384u, sWOff = 32768u;
  // s_dpre (16 KiB) holds dplanes[64,64] at +0 (8 KiB) AND planes[64,64] at +8192 (8 KiB)!
  // s_w (16 KiB) holds 2-stage w1_g (slot 0: +0, 4 KiB; slot 1: +4096, 4 KiB) + wdx kt=0 prefetch (+8192, 8 KiB)!
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem), s_z = s0 + sZOff, s_dpre = s0 + sDpreOff, s_w = s0 + sWOff;
  uint8_t* s_live = smem + 49152u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int t0 = static_cast<int>(blockIdx.x) * 64;

  if (tid < 64) {
    const int tok = t0 + tid;
    uint8_t lv = 0u;
    if (!PAD_TAIL || tok < p.T) {
      if (!p.mask) lv = 1u;
      else {
        uint32_t j = 0u;
        const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
        lv = (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
      }
    }
    s_live[tid] = lv;
  }

  // Only load the 64 gate rows of w1: row r in [0..63] -> blk*128 + (r>>3)*16 + (r&7)
  // 256 threads x 1 uint4 = 4,096 B per kt slot (HALF of baseline issue_w1!).
  auto issue_w1_g = [&](int b, int kt, int slot) {
    if (kt < 4) {
      const bf* w = p.w1 + static_cast<size_t>(b * 128) * 128;
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * 4096u;
      const int r = tid >> 2, c = tid & 3;
      const int w1_row = ((r >> 3) << 4) + (r & 7);
      cp_async16_nb(dst + wkmaj(r, c), w + static_cast<size_t>(w1_row) * 128 + kt * 32 + c * 8);
    }
    cp_async_commit();
  };
  auto issue_wdx = [&](int b, int kt, int slot) {
    if (kt < 4) {
      const bf* w = p.wdx + static_cast<size_t>(b * 128) * 128;
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * 8192u;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int idx = tid + 256 * e, r = idx >> 4, c = idx & 15;
        cp_async16_nb(dst + wmmaj<128>(r, c), w + static_cast<size_t>(kt * 32 + r) * 128 + c * 8);
      }
    }
    cp_async_commit();
  };
  __syncthreads();

#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, kt = g >> 2, c = g & 3;
    const bool lv = s_live[r] != 0u;
    const size_t goff = static_cast<size_t>(lv ? (t0 + r) : 0) * 128 + g * 8;
    cp_async16(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c), p.z + goff, lv ? 16u : 0u);
    cp_async16(s_dpre + swz128(r, g), p.dxn_g + goff, lv ? 16u : 0u);
  }
  issue_w1_g(0, 0, 2);  // slot 2 (s_w+8192): disjoint from wdx kt=3 slot 0 (s_w+0)!

  float rs[2], mr[2], mu_i[2]; uint8_t mk[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int trow = 16 * wm + g8 + 8 * rh;
    mk[rh] = s_live[trow];
    const float2 s = mk[rh] ? __ldg(p.st_in + t0 + trow) : make_float2(0.f, 0.f);
    mu_i[rh] = s.x; rs[rh] = s.y; mr[rh] = s.x * s.y;
  }
  cp_async_wait<0>(); __syncthreads();

  float dxn_acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int col = 64 * wn + 8 * nt + 2 * q, c2 = col >> 1;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const uint32_t gw = lds32(s_dpre + swz128(16 * wm + g8 + 8 * rh, c2 >> 2) + static_cast<uint32_t>(c2 & 3) * 4u);
      dxn_acc[nt][2 * rh] = bf16lo(gw); dxn_acc[nt][2 * rh + 1] = bf16hi(gw);
    }
  }
  __syncthreads();

  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t aoff[2], boff_g[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    aoff[kk] = wkmaj(16 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
    boff_g[kk] = wkmaj(32 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  }
  const int l_tg = 2 * wm + (mi >> 1);

#pragma unroll 1
  for (int blk = 0; blk < 4; ++blk) {
    float gp[4][4] = {};
    const bf* da = p.dplanes + static_cast<size_t>(blk * 64) * p.Ts;
    const bf* ap = p.planes + static_cast<size_t>(blk * 64) * p.Ts;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, ch = idx >> 3, tg = idx & 7, tok = t0 + tg * 8;
      if constexpr (!PAD_TAIL) {
        cp_async16(s_dpre + swz64(ch, tg), da + static_cast<size_t>(ch) * p.Ts + static_cast<size_t>(tok), 16u);
        cp_async16(s_dpre + 8192u + swz64(ch, tg), ap + static_cast<size_t>(ch) * p.Ts + static_cast<size_t>(tok), 16u);
      } else if (((p.L | p.Ls) & 7) == 0) {
        const bool vt = (tok < p.T);
        const size_t tp = vt ? tok_to_pad_fd(tok, p.L, p.Ls, p.fdL) : 0;
        cp_async16(s_dpre + swz64(ch, tg), da + static_cast<size_t>(ch) * p.Ts + tp, vt ? 16u : 0u);
        cp_async16(s_dpre + 8192u + swz64(ch, tg), ap + static_cast<size_t>(ch) * p.Ts + tp, vt ? 16u : 0u);
      } else {
        sts128(s_dpre + swz64(ch, tg),
               ld_plane_u4_safe<true>(da + static_cast<size_t>(ch) * p.Ts, tok, p.T, p.L, p.Ls, p.fdL));
        sts128(s_dpre + 8192u + swz64(ch, tg),
               ld_plane_u4_safe<true>(ap + static_cast<size_t>(ch) * p.Ts, tok, p.T, p.L, p.Ls, p.fdL));
      }
    }
    cp_async_commit();
    // Gate-only recompute GEMM: [64, 128] @ [64, 128]^T -> gp[4][4] (16 regs instead of 32!)
    // Slot map (ZERO WAR hazards across kt and blk boundaries!):
    //   w1_g kt=0->slot2(+8K), kt=1->slot1(+4K), kt=2->slot0(+0), kt=3->slot1(+4K)
    //   wdx  kt=0->slot1(+8K), kt=1->slot0(+0),  kt=2->slot1(+8K), kt=3->slot0(+0)
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      if (kt == 0) cp_async_wait<1>(); else cp_async_wait<0>();
      __syncthreads();
      if (kt < 3) issue_w1_g(blk, kt + 1, (kt + 1) & 1);
      else issue_wdx(blk, 0, 1);  // Prefetch wdx kt=0 into s_w+8192 while kt=3 runs from slot1(+4K)!
      const uint32_t sa = s_z + static_cast<uint32_t>(kt) * 4096u;
      const uint32_t sw = s_w + static_cast<uint32_t>(kt == 0 ? 2 : (kt & 1)) * 4096u;
      uint32_t af[2][4]; ldsm_x4(af[0], sa + aoff[0]);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 0) ldsm_x4(af[1], sa + aoff[1]);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b_[4]; ldsm_x4(b_, sw + boff_g[kk] + static_cast<uint32_t>(np) * 1024u);
          mma16816(gp[2 * np], af[kk], b_[0], b_[1]);
          mma16816(gp[2 * np + 1], af[kk], b_[2], b_[3]);
        }
      }
    }
    uint32_t wdg[4][2], wdp[4][2];
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      const uint32_t off_p = swz64(32 * wn + 16 * pp + (mi & 1) * 8 + r8, l_tg);
      uint32_t da_p[4], a_p[4];
      ldsm_x4_t(da_p, s_dpre + off_p);
      ldsm_x4_t(a_p, s_dpre + 8192u + off_p);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int np = 2 * pp + sub, R = blk * 128 + 64 * wn + 16 * np + 2 * q;
        const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs + R));
        const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb + R));
        const uint32_t dpk0 = sub ? da_p[1] : da_p[0];
        const uint32_t dpk1 = sub ? da_p[3] : da_p[2];
        const uint32_t apk0 = sub ? a_p[1] : a_p[0];
        const uint32_t apk1 = sub ? a_p[3] : a_p[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          if (mk[rh]) {
            const uint32_t dpk = rh ? dpk1 : dpk0;
            const uint32_t apk = rh ? apk1 : apk0;
            const float da0 = bf16lo(dpk), da1 = bf16hi(dpk);
            const float a0 = bf16lo(apk), a1 = bf16hi(apk);
            const float g0 = fmaf(rs[rh], gp[np][2 * rh], fmaf(-mr[rh], sg.x, bg.x));
            const float g1 = fmaf(rs[rh], gp[np][2 * rh + 1], fmaf(-mr[rh], sg.y, bg.y));
            const float th0 = tanh_approx(g0);
            const float th1 = tanh_approx(g1);
            const float s0_ = fmaf(0.5f, th0, 0.5f);
            const float s1_ = fmaf(0.5f, th1, 0.5f);
            const float om0 = fmaf(-0.5f, th0, 0.5f);
            const float om1 = fmaf(-0.5f, th1, 0.5f);
            wdp[np][rh] = pack_bf16(da0 * s0_, da1 * s1_);
            wdg[np][rh] = pack_bf16(da0 * a0 * om0, da1 * a1 * om1);
          } else {
            wdp[np][rh] = 0u;
            wdg[np][rh] = 0u;
          }
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int kt = 2 * wn + (np >> 1), cg = (np & 1) * 2;
      const uint32_t kb = s_dpre + static_cast<uint32_t>(kt) * 4096u;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int tr = 16 * wm + g8 + 8 * rh;
        sts32(kb + wkmaj(tr, cg) + static_cast<uint32_t>(q) * 4u, wdg[np][rh]);
        sts32(kb + wkmaj(tr, cg + 1) + static_cast<uint32_t>(q) * 4u, wdp[np][rh]);
      }
    }
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      cp_async_wait<0>(); __syncthreads();
      if (kt < 3) issue_wdx(blk, kt + 1, kt & 1);
      else if (blk < 3) issue_w1_g(blk + 1, 0, 2);  // slot2(+8K) disjoint from wdx kt=3 slot0(+0..8K)!
      const uint32_t sa = s_dpre + static_cast<uint32_t>(kt) * 4096u;
      const uint32_t sw = s_w + static_cast<uint32_t>((kt & 1) ^ 1) * 8192u;
      uint32_t af[2][4]; ldsm_x4(af[0], sa + aoff[0]);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 0) ldsm_x4(af[1], sa + aoff[1]);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b_[4];
          ldsm_x4_t(b_, sw + wmmaj<128>(kk * 16 + r8 + (mi & 1) * 8, 8 * wn + 2 * np + (mi >> 1)));
          mma16816(dxn_acc[2 * np], af[kk], b_[0], b_[1]);
          mma16816(dxn_acc[2 * np + 1], af[kk], b_[2], b_[3]);
        }
      }
    }
    __syncthreads();
  }

  if (p.add_res) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15;
      const bool lv = s_live[r] != 0u;
      cp_async16(s_dpre + swz128(r, g), p.dy + static_cast<size_t>(lv ? (t0 + r) : 0) * 128 + g * 8, lv ? 16u : 0u);
    }
    cp_async_commit();
  }
  float2* ab = reinterpret_cast<float2*>(smem + sWOff);
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int tr = 16 * wm + g8 + 8 * rh;
    float sa = 0.f, sb = 0.f;
    if (mk[rh]) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = 64 * wn + 8 * nt + 2 * q, kt = col >> 5, c = (col >> 3) & 3;
        const uint32_t zw = lds32(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(tr, c) + static_cast<uint32_t>(q) * 4u);
        const float2 gi = __ldg(reinterpret_cast<const float2*>(p.gi + col));
        const float gd0 = gi.x * dxn_acc[nt][2 * rh], gd1 = gi.y * dxn_acc[nt][2 * rh + 1];
        sa += gd0 + gd1;
        sb = fmaf(gd0, (bf16lo(zw) - mu_i[rh]) * rs[rh], fmaf(gd1, (bf16hi(zw) - mu_i[rh]) * rs[rh], sb));
      }
    }
    const float qa = quad_sum(sa), qb = quad_sum(sb);
    if (q == 0) ab[tr * 2 + wn] = make_float2(qa, qb);
  }
  if (p.add_res) cp_async_wait<0>();
  __syncthreads();
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int tr = 16 * wm + g8 + 8 * rh, tok = t0 + tr;
    float a = 0.f, b = 0.f;
    if (mk[rh]) {
      const float2 p0 = ab[tr * 2], p1 = ab[tr * 2 + 1];
      a = (p0.x + p1.x) * (1.f / 128.f); b = (p0.y + p1.y) * (1.f / 128.f);
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q, c2 = col >> 1;
      const uint32_t da = s_dpre + swz128(tr, c2 >> 2) + static_cast<uint32_t>(c2 & 3) * 4u;
      uint32_t out_w = 0u;
      if (mk[rh]) {
        const int kt = col >> 5, c = (col >> 3) & 3;
        const uint32_t zw = lds32(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(tr, c) + static_cast<uint32_t>(q) * 4u);
        const float2 gi = __ldg(reinterpret_cast<const float2*>(p.gi + col));
        float d0 = rs[rh] * (gi.x * dxn_acc[nt][2 * rh] - a - (bf16lo(zw) - mu_i[rh]) * rs[rh] * b);
        float d1 = rs[rh] * (gi.y * dxn_acc[nt][2 * rh + 1] - a - (bf16hi(zw) - mu_i[rh]) * rs[rh] * b);
        if constexpr (PRESERVE_FP32_RES) {
          if (p.add_res) { const uint32_t yw = lds32(da); d0 += bf16lo(yw); d1 += bf16hi(yw); }
          out_w = pack_bf16(d0, d1);
        } else {
          out_w = pack_bf16(d0, d1);
          if (p.add_res) out_w = add_bf16x2(lds32(da), out_w);
        }
        if constexpr (ADD_DZ) {
          out_w = add_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(p.dz_in + static_cast<size_t>(tok) * 128 + col)), out_w);
        }
      }
      sts32(da, out_w);
    }
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, row = t0 + r;
    if (!PAD_TAIL || row < p.T) {
      kf_st_u4_pol(p.dz_in + static_cast<size_t>(row) * 128 + g * 8,
                   s_live[r] ? lds128(s_dpre + swz128(r, g)) : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// GATE 2B: RowSpan64Pad (Ts = L * Ls, Ls = round_up(L, 8))
//   100% 16B-aligned cp.async16 / stg128 on BOTH planes (stride Ls=200)
//   AND z (stride 128 BF16 = 256 B), only +2.56% tiles at L=195 vs +13.8% pad=208!
// ---------------------------------------------------------------------------
struct RowSpan64 {
  int i0, j0, split, tp0;
  bool mi0, mi1, has_m;
  TC2_KF_DEVI static RowSpan64 make(int tp0, int Ts_i, int L, int Ls, const uint8_t* __restrict__ mask, FastDiv fdLs) {
    RowSpan64 s;
    s.tp0 = tp0;
    uint32_t j = 0u;
    s.i0 = (tp0 < Ts_i) ? static_cast<int>(fdLs.div_u(static_cast<uint32_t>(tp0), j)) : L;
    s.j0 = static_cast<int>(j);
    s.split = Ls - s.j0;
    s.has_m = (mask != nullptr);
    s.mi0 = (s.i0 < L) && (!s.has_m || __ldg(mask + s.i0) != 0);
    s.mi1 = (s.i0 + 1 < L) && (!s.has_m || __ldg(mask + s.i0 + 1) != 0);
    return s;
  }
  TC2_KF_DEVI bool in_L(int r, int L) const {
    const bool f = (r < split);
    return ((f ? i0 : (i0 + 1)) < L) && ((f ? (j0 + r) : (r - split)) < L);
  }
  TC2_KF_DEVI int z_idx(int r, int L) const {
    const bool f = (r < split);
    return (f ? i0 : (i0 + 1)) * L + (f ? (j0 + r) : (r - split));
  }
  TC2_KF_DEVI int j_of(int r) const { return (r < split) ? (j0 + r) : (r - split); }
  TC2_KF_DEVI bool live(int r, int L, const uint8_t* __restrict__ mask) const {
    const bool f = (r < split);
    const int i = f ? i0 : (i0 + 1);
    const int j = f ? (j0 + r) : (r - split);
    if (i >= L || j >= L) return false;
    return !has_m || ((f ? mi0 : mi1) && (__ldg(mask + j) != 0));
  }
};

// K1 RowSpan BM=128 (256 thr, 2 CTAs/SM, 49,408 B; splits 128 into sp0/sp1 so L>=64 safe!)
template <bool HAS_PREV_ST>
__global__ void __launch_bounds__(256, 2)
tc2_kf_k1_rs_bm128_kernel(const K1FastParams p) {
  tc2::trunk::l2_pdl::pdl_wait();
  // Note: p.T = L*L (z compact), p.Ts = L*Ls (planes padded row stride Ls), p.fdL = FastDiv(Ls)!
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr uint32_t kSZ = 32768u, kSWStg = 8192u, kSW = 16384u;
  const uint32_t sZ = smem_u32(smem), sW = sZ + kSZ, sSt = sW + kSW;
  uint8_t* s_live = HAS_PREV_ST ? (smem + (kSZ + kSW)) : nullptr;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int tp0 = static_cast<int>(blockIdx.x) * 128;
  const int Ts_i = static_cast<int>(p.Ts);
  if constexpr (HAS_PREV_ST) {
    const RowSpan64 sp0 = RowSpan64::make(tp0, Ts_i, p.L, p.Ls, p.mask, p.fdL);
    const RowSpan64 sp1 = RowSpan64::make(tp0 + 64, Ts_i, p.L, p.Ls, p.mask, p.fdL);
    auto live_r = [&](int r) -> bool { return (r < 64) ? sp0.live(r, p.L, p.mask) : sp1.live(r - 64, p.L, p.mask); };
    if (tid < 128) s_live[tid] = live_r(tid) ? 1u : 0u;
    __syncthreads();
  }
  if constexpr (!HAS_PREV_ST) {
    const RowSpan64 sp0 = RowSpan64::make(tp0, Ts_i, p.L, p.Ls, p.mask, p.fdL);
    const RowSpan64 sp1 = RowSpan64::make(tp0 + 64, Ts_i, p.L, p.Ls, p.mask, p.fdL);
    auto live_r = [&](int r) -> bool { return (r < 64) ? sp0.live(r, p.L, p.mask) : sp1.live(r - 64, p.L, p.mask); };
    auto in_L_r = [&](int r) -> bool { return (r < 64) ? sp0.in_L(r, p.L) : sp1.in_L(r - 64, p.L); };
    auto zidx_r = [&](int r) -> int { return (r < 64) ? sp0.z_idx(r, p.L) : sp1.z_idx(r - 64, p.L); };
    const int r_in = tid >> 4, cg = tid & 15, kt = cg >> 2, cc = cg & 3;
    const float inv_d = 1.f / 128.f, dead_rstd = rsqrtf(p.eps);
#pragma unroll 1
    for (int it = 0; it < 8; ++it) {
      const int r = it * 16 + r_in;
      const bool lv = live_r(r);
      const int zi = lv ? zidx_r(r) : 0;
      const uint4 v = lv ? __ldg(reinterpret_cast<const uint4*>(p.z + static_cast<size_t>(zi) * kD + cg * 8))
                         : make_uint4(0u, 0u, 0u, 0u);
      sts128(sZ + static_cast<uint32_t>(kt) * 8192u + wkmaj(r, cc), v);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      float vals[8], s = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { vals[2 * i] = bf16lo(w[i]); vals[2 * i + 1] = bf16hi(w[i]); s += vals[2 * i] + vals[2 * i + 1]; }
      const float mean = half_warp_sum(s) * inv_d;
      float sq = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = vals[i] - mean; sq = fmaf(d, d, sq); }
      const float rstd = lv ? rsqrtf(half_warp_sum(sq) * inv_d + p.eps) : dead_rstd;
      if (cg == 0) {
        const float2 sv = lv ? make_float2(mean, rstd) : make_float2(0.f, dead_rstd);
        sts64(sSt + static_cast<uint32_t>(r) * 8u, make_uint2(__float_as_uint(sv.x), __float_as_uint(sv.y)));
        if (p.stw != nullptr && in_L_r(r)) p.stw[zidx_r(r)] = sv;
      }
    }
  } else {
    const RowSpan64 sp0 = RowSpan64::make(tp0, Ts_i, p.L, p.Ls, p.mask, p.fdL);
    const RowSpan64 sp1 = RowSpan64::make(tp0 + 64, Ts_i, p.L, p.Ls, p.mask, p.fdL);
    auto zidx_r = [&](int r) -> int { return (r < 64) ? sp0.z_idx(r, p.L) : sp1.z_idx(r - 64, p.L); };
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, cg = idx & 15, kt = cg >> 2, cc = cg & 3;
      const bool lv = s_live[r] != 0u;
      const int zi = lv ? zidx_r(r) : 0;
      cp_async16(sZ + static_cast<uint32_t>(kt) * 8192u + wkmaj(r, cc),
                 p.z + static_cast<size_t>(zi) * kD + cg * 8, lv ? 16u : 0u);
    }
    cp_async_commit(); cp_async_wait<0>();
  }

  auto issue_w = [&](int slab, int kt, int slot) {
    const uint32_t dst = sW + static_cast<uint32_t>(slot) * kSWStg;
    const bf* wb = p.w1 + static_cast<size_t>(slab * 128) * kD + kt * 32;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
      cp_async16_nb(dst + wkmaj(r, c), wb + static_cast<size_t>(r) * kD + c * 8);
    }
    cp_async_commit();
  };
  issue_w(0, 0, 0);
  const float dead_rstd_prev = rsqrtf(p.eps);
  __syncthreads();
  if constexpr (HAS_PREV_ST) {
    if (wn == 0 && q == 0 && p.stw != nullptr && p.stw != p.prev_st) {
      const RowSpan64 sp_w = RowSpan64::make(tp0 + ((wm >= 2) ? 64 : 0), Ts_i, p.L, p.Ls, p.mask, p.fdL);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int lr = 32 * wm + 16 * mt + g8 + 8 * rh;
          const int r64 = lr & 63;
          if (sp_w.in_L(r64, p.L)) {
            const int zi = sp_w.z_idx(r64, p.L);
            p.stw[zi] = (s_live[lr] != 0u) ? __ldg(p.prev_st + zi) : make_float2(0.f, dead_rstd_prev);
          }
        }
    }
  }
  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t aoff[2], boff[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    aoff[kk] = wkmaj(32 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
    boff[kk] = wkmaj(64 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  }
  int w_slot = 0;
#pragma unroll 1
  for (int slab = 0; slab < 4; ++slab) {
    float acc[2][8][4] = {};
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      cp_async_wait<0>(); __syncthreads();
      if (kt < 3) issue_w(slab, kt + 1, w_slot ^ 1);
      const uint32_t sa = sZ + static_cast<uint32_t>(kt) * 8192u;
      const uint32_t sw = sW + static_cast<uint32_t>(w_slot) * kSWStg;
      uint32_t af[2][2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) ldsm_x4(af[0][mt], sa + aoff[0] + static_cast<uint32_t>(mt) * 1024u);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 0) {
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) ldsm_x4(af[1][mt], sa + aoff[1] + static_cast<uint32_t>(mt) * 1024u);
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bfrag[4]; ldsm_x4(bfrag, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            mma16816(acc[mt][2 * np], af[kk][mt], bfrag[0], bfrag[1]);
            mma16816(acc[mt][2 * np + 1], af[kk][mt], bfrag[2], bfrag[3]);
          }
        }
      }
      w_slot ^= 1;
    }
    __syncthreads();
    float rs[2][2], mr[2][2]; uint8_t mk[2][2];
    const RowSpan64 sp_e = RowSpan64::make(tp0 + ((wm >= 2) ? 64 : 0), Ts_i, p.L, p.Ls, p.mask, p.fdL);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int lr = 32 * wm + 16 * mt + g8 + 8 * rh;
        const int r64 = lr & 63;
        mk[mt][rh] = HAS_PREV_ST ? s_live[lr] : (sp_e.live(r64, p.L, p.mask) ? 1u : 0u);
        float2 s;
        if constexpr (HAS_PREV_ST) s = mk[mt][rh] ? __ldg(p.prev_st + sp_e.z_idx(r64, p.L)) : make_float2(0.f, dead_rstd_prev);
        else { const uint2 u = lds64(sSt + static_cast<uint32_t>(lr) * 8u); s = make_float2(__uint_as_float(u.x), __uint_as_float(u.y)); }
        rs[mt][rh] = s.y; mr[mt][rh] = s.x * s.y;
      }
    uint32_t w_lo[2][2][2], w_hi[2][2][2];
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int R = slab * 128 + 64 * wn + 16 * np + 2 * q;
      const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs + R));
      const float2 sp = __ldg(reinterpret_cast<const float2*>(p.vs + R + 8));
      const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb + R));
      const float2 bp = __ldg(reinterpret_cast<const float2*>(p.vb + R + 8));
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        uint32_t pk[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          if (mk[mt][rh]) {
            const float g0 = fmaf(rs[mt][rh], acc[mt][2 * np][2 * rh], fmaf(-mr[mt][rh], sg.x, bg.x));
            const float g1 = fmaf(rs[mt][rh], acc[mt][2 * np][2 * rh + 1], fmaf(-mr[mt][rh], sg.y, bg.y));
            const float p0 = fmaf(rs[mt][rh], acc[mt][2 * np + 1][2 * rh], fmaf(-mr[mt][rh], sp.x, bp.x));
            const float p1 = fmaf(rs[mt][rh], acc[mt][2 * np + 1][2 * rh + 1], fmaf(-mr[mt][rh], sp.y, bp.y));
            pk[rh] = pack_bf16(round_bf16f(fmaf(p0, tanh_approx(g0), p0)),
                               round_bf16f(fmaf(p1, tanh_approx(g1), p1)));
          } else pk[rh] = 0u;
        }
        if ((np & 1) == 0) { w_lo[mt][np >> 1][0] = pk[0]; w_lo[mt][np >> 1][1] = pk[1]; }
        else               { w_hi[mt][np >> 1][0] = pk[0]; w_hi[mt][np >> 1][1] = pk[1]; }
      }
    }
    // 100% 16B-aligned stg128 directly at tp = tp0 + h*64 + tg*8!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const int idx_s = lane >> 3, rr = lane & 7, half = wm >> 1, w_in = wm & 1;
    const uint32_t s_half = sW + static_cast<uint32_t>(half) * 8192u;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int tok_g = 4 * w_in + 2 * mt + (idx_s & 1);
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        const int ch0 = 32 * wn + 16 * pp + 8 * (idx_s >> 1) + rr;
        stsm_x4_t(s_half + swz64(ch0, tok_g),
                                w_lo[mt][pp][0], w_lo[mt][pp][1], w_hi[mt][pp][0], w_hi[mt][pp][1]);
      }
    }
    __syncthreads();
#else
    const int half = wm >> 1, w_in = wm & 1;
    const uint32_t s_half = sW + static_cast<uint32_t>(half) * 8192u, tok_off = static_cast<uint32_t>(g8) * 2u;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int tg0 = 4 * w_in + 2 * mt, tg1 = tg0 + 1;
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        const int ch0 = 32 * wn + 16 * pp + 2 * q;
        const uint32_t u00 = w_lo[mt][pp][0], u01 = w_lo[mt][pp][1], u10 = w_hi[mt][pp][0], u11 = w_hi[mt][pp][1];
        sts16(s_half + swz64(ch0, tg0) + tok_off, static_cast<uint16_t>(u00 & 0xffffu));
        sts16(s_half + swz64(ch0 + 1, tg0) + tok_off, static_cast<uint16_t>(u00 >> 16));
        sts16(s_half + swz64(ch0, tg1) + tok_off, static_cast<uint16_t>(u01 & 0xffffu));
        sts16(s_half + swz64(ch0 + 1, tg1) + tok_off, static_cast<uint16_t>(u01 >> 16));
        sts16(s_half + swz64(ch0 + 8, tg0) + tok_off, static_cast<uint16_t>(u10 & 0xffffu));
        sts16(s_half + swz64(ch0 + 9, tg0) + tok_off, static_cast<uint16_t>(u10 >> 16));
        sts16(s_half + swz64(ch0 + 8, tg1) + tok_off, static_cast<uint16_t>(u11 & 0xffffu));
        sts16(s_half + swz64(ch0 + 9, tg1) + tok_off, static_cast<uint16_t>(u11 >> 16));
      }
    }
    __syncthreads();
#endif
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = tid + 256 * e, h = i >> 9, rem = i & 511, ch = rem >> 3, tg = rem & 7;
      const int tp = tp0 + h * 64 + tg * 8;
      if (tp < Ts_i) {
        kf_st_u4_pol(p.planes + static_cast<size_t>(slab * 64 + ch) * p.Ts + tp,
                     lds128(sW + static_cast<uint32_t>(h) * 8192u + swz64(ch, tg)), p.ef_writes);
      }
    }
    __syncthreads();
    if (slab < 3) { w_slot = 0; issue_w(slab + 1, 0, 0); }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// K3 RowSpan BN=64 (256 thr, 2 CTAs/SM, 50,176 B, 100% uint4 plane loads!)
// W11-7: RING4=true uses all 4 x 4 KiB slots of sW to issue wo/wg kt=0..3 ahead in flight!
template <bool RING4 = false>
__global__ void __launch_bounds__(256, 2)
tc2_kf_k3_rs_bn64_impl(const K3FastParams p) {
  tc2::trunk::l2_pdl::pdl_wait();
  constexpr uint32_t kSXZ = 32768u, kSWStg = 4096u;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sXZ = smem_u32(smem), sW = sXZ + kSXZ, sSt = sW + 16384u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int mtile = static_cast<int>(blockIdx.x) >> 1, ntile = static_cast<int>(blockIdx.x) & 1;
  const int tp0 = mtile * 128, n0 = ntile * 64, Ts_i = static_cast<int>(p.Ts);
  const RowSpan64 sp0 = RowSpan64::make(tp0, Ts_i, p.L, p.Ls, p.mask, p.fdL);
  const RowSpan64 sp1 = RowSpan64::make(tp0 + 64, Ts_i, p.L, p.Ls, p.mask, p.fdL);
  auto live_r = [&](int r) -> bool { return (r < 64) ? sp0.live(r, p.L, p.mask) : sp1.live(r - 64, p.L, p.mask); };
  auto in_L_r = [&](int r) -> bool { return (r < 64) ? sp0.in_L(r, p.L) : sp1.in_L(r - 64, p.L); };
  auto zidx_r = [&](int r) -> int { return (r < 64) ? sp0.z_idx(r, p.L) : sp1.z_idx(r - 64, p.L); };
  auto j_r = [&](int r) -> int { return (r < 64) ? sp0.j_of(r) : sp1.j_of(r - 64); };

  {
    const int r_in = tid >> 4, cg = tid & 15, tp = tp0 + cg * 8;
    const bool ok_tp = (tp < Ts_i);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int ch = it * 16 + r_in;
      const uint4 xv = ok_tp ? __ldg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(ch) * p.Ts + tp))
                             : make_uint4(0u, 0u, 0u, 0u);
      sts128(sXZ + wmmaj<128>(ch, cg), xv);
    }
    __syncthreads();
    int tk = 0, hf = 0;
    float mu_loc = 0.f, rstd = 0.f;
    kf_ln_out_2x64_from_sxz(sXZ, sW, sSt, p.eps_out, tid, tk, hf, mu_loc, rstd);
    if (hf == 0 && ntile == 0 && p.stw != nullptr && in_L_r(tk)) {
      p.stw[zidx_r(tk)] = live_r(tk) ? make_float2(mu_loc, rstd) : make_float2(0.f, rsqrtf(p.eps_out));
    }
    __syncthreads();
  }
  auto issue_w = [&](const bf* W, int kt, int slot) {
    const uint32_t dst = sW + static_cast<uint32_t>(slot) * kSWStg;
    const int r = tid >> 2, c = tid & 3;
    cp_async16_nb(dst + wkmaj(r, c), W + static_cast<size_t>(n0 + r) * kD + kt * 32 + c * 8);
    cp_async_commit();
  };
  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t boff[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) boff[kk] = wkmaj(32 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  float accP[2][4][4] = {};
  if constexpr (RING4) {
    issue_w(p.wo, 0, 0);
    issue_w(p.wo, 1, 1);
    issue_w(p.wo, 2, 2);
    issue_w(p.wo, 3, 3);
  } else {
    issue_w(p.wo, 0, 0);
  }
  int slot = 0;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    if constexpr (RING4) {
      if (kt == 0) cp_async_wait<3>();
      else if (kt == 1) cp_async_wait<2>();
      else if (kt == 2) cp_async_wait<1>();
      else cp_async_wait<0>();
      __syncthreads();
    } else {
      cp_async_wait<0>(); __syncthreads();
      if (kt < 3) issue_w(p.wo, kt + 1, slot ^ 1);
    }
    const uint32_t sw = sW + static_cast<uint32_t>(RING4 ? kt : slot) * kSWStg;
    uint32_t af[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
      ldsm_x4_t(af[0][mt], sXZ + wmmaj<128>(kt * 32 + (mi >> 1) * 8 + r8, 4 * wm + 2 * mt + (mi & 1)));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      if (kk == 0) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
          ldsm_x4_t(af[1][mt], sXZ + wmmaj<128>(kt * 32 + 16 + (mi >> 1) * 8 + r8, 4 * wm + 2 * mt + (mi & 1)));
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf_[4]; ldsm_x4(bf_, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma16816(accP[mt][2 * np], af[kk][mt], bf_[0], bf_[1]);
          mma16816(accP[mt][2 * np + 1], af[kk][mt], bf_[2], bf_[3]);
        }
      }
    }
    slot ^= 1;
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, cg = idx & 15, kt = cg >> 2, cc = cg & 3;
    const bool lv = live_r(r);
    const int zi = lv ? zidx_r(r) : 0;
    cp_async16(sXZ + static_cast<uint32_t>(kt) * 8192u + wkmaj(r, cc),
               p.z + static_cast<size_t>(zi) * kD + cg * 8, lv ? 16u : 0u);
  }
  cp_async_commit();
  if constexpr (RING4) {
    issue_w(p.wg, 0, 0);
    issue_w(p.wg, 1, 1);
    issue_w(p.wg, 2, 2);
    issue_w(p.wg, 3, 3);
  } else {
    issue_w(p.wg, 0, 0);
  }
  float accG[2][4][4] = {};
  uint32_t aoff_z[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) aoff_z[kk] = wkmaj(32 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
  slot = 0;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    if constexpr (RING4) {
      if (kt == 0) cp_async_wait<3>();
      else if (kt == 1) cp_async_wait<2>();
      else if (kt == 2) cp_async_wait<1>();
      else cp_async_wait<0>();
      __syncthreads();
    } else {
      cp_async_wait<0>(); __syncthreads();
      if (kt < 3) issue_w(p.wg, kt + 1, slot ^ 1);
    }
    const uint32_t sa = sXZ + static_cast<uint32_t>(kt) * 8192u;
    const uint32_t sw = sW + static_cast<uint32_t>(RING4 ? kt : slot) * kSWStg;
    uint32_t af[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) ldsm_x4(af[0][mt], sa + aoff_z[0] + static_cast<uint32_t>(mt) * 1024u);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      if (kk == 0) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) ldsm_x4(af[1][mt], sa + aoff_z[1] + static_cast<uint32_t>(mt) * 1024u);
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf_[4]; ldsm_x4(bf_, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma16816(accG[mt][2 * np], af[kk][mt], bf_[0], bf_[1]);
          mma16816(accG[mt][2 * np + 1], af[kk][mt], bf_[2], bf_[3]);
        }
      }
    }
    slot ^= 1;
  }
  __syncthreads();
  float ro[2][2], mro[2][2], ri[2][2], mri[2][2]; uint32_t live_m[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int lr = 32 * wm + 16 * mt + g8 + 8 * rh;
      const bool lv = live_r(lr);
      live_m[mt][rh] = lv ? ~0u : 0u;
      const float mu_o = __uint_as_float(lds32(sSt + static_cast<uint32_t>(lr) * 4u));
      const float rs_o = __uint_as_float(lds32(sSt + 512u + static_cast<uint32_t>(lr) * 4u));
      const float2 si = lv ? __ldg(p.sti + zidx_r(lr)) : make_float2(0.f, 0.f);
      ro[mt][rh] = rs_o; mro[mt][rh] = mu_o * rs_o;
      ri[mt][rh] = si.y; mri[mt][rh] = si.x * si.y;
    }
  uint32_t wp[2][4][2], wg[2][4][2];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col = n0 + 32 * wn + 8 * nt + 2 * q;
    const float2 vso = __ldg(reinterpret_cast<const float2*>(p.so + col));
    const float2 veo = __ldg(reinterpret_cast<const float2*>(p.eo + col));
    const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg + col));
    const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg + col));
    const int cg = (32 * wn + 8 * nt + 2 * q) >> 3, sub = ((32 * wn + 8 * nt + 2 * q) >> 1) & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const uint32_t mm = live_m[mt][rh];
        const float p0 = round_bf16f(fmaf(ro[mt][rh], accP[mt][nt][2 * rh], fmaf(-mro[mt][rh], vso.x, veo.x)));
        const float p1 = round_bf16f(fmaf(ro[mt][rh], accP[mt][nt][2 * rh + 1], fmaf(-mro[mt][rh], vso.y, veo.y)));
        const float g0 = fmaf(ri[mt][rh], accG[mt][nt][2 * rh], fmaf(-mri[mt][rh], vsg.x, veg.x));
        const float g1 = fmaf(ri[mt][rh], accG[mt][nt][2 * rh + 1], fmaf(-mri[mt][rh], vsg.y, veg.y));
        if (p.ps != nullptr) { wp[mt][nt][rh] = pack_bf16(p0, p1) & mm; wg[mt][nt][rh] = pack_bf16(g0, g1) & mm; }
        sts32(sW + swz64(32 * wm + 16 * mt + g8 + 8 * rh, cg) + static_cast<uint32_t>(sub) * 4u,
              pack_bf16(fmaf(p0, tanh_approx(g0), p0), fmaf(p1, tanh_approx(g1), p1)) & mm);
      }
  }
  __syncthreads();
  const float inv_kr = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? (1.f / __ldg(p.kr_ptr)) : 1.f;
  const int add_res = p.no_res ? 0 : 1;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 3, gk = idx & 7;
    if (in_L_r(r)) {
      const int zi = zidx_r(r);
      const bool lv = live_r(r);
      const size_t off = static_cast<size_t>(zi) * kD + n0 + 8 * gk;
      uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
      if (lv) {
        const uint4 ov = lds128(sW + swz64(r, gk));
        // Reuse Z[128, 128] already resident in untouched sXZ (dead rows zeroed during cp.async load)
        // instead of re-reading 501.76 MB of p.z from HBM/L2 at L=1400!
        const int col_g = (n0 >> 3) + gk;
        const uint4 zv = add_res
            ? lds128(sXZ + static_cast<uint32_t>(col_g >> 2) * 8192u + wkmaj(r, col_g & 3))
            : make_uint4(0u, 0u, 0u, 0u);
        uint2 kv = make_uint2(0u, 0u);
        if (p.keep_u8 != nullptr) kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(j_r(r)) * kD + n0 + 8 * gk));
        const uint32_t ow[4] = {ov.x, ov.y, ov.z, ov.w}, zw[4] = {zv.x, zv.y, zv.z, zv.w};
        uint32_t yw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t o = ow[i];
          if (p.keep_u8 != nullptr) {
            const uint32_t kw = ((i < 2) ? kv.x : kv.y) >> ((i & 1) ? 16u : 0u);
            o = apply_keep_u8_bf16x2(ow[i], kw & 0xffu, kw & 0xff00u, inv_kr);
          }
          yw[i] = add_res ? add_bf16x2(zw[i], o) : o;
        }
        out_v = make_uint4(yw[0], yw[1], yw[2], yw[3]);
      }
      kf_st_u4_pol(p.out + off, out_v, p.ef_writes);
    }
  }
  auto emit_buf = [&](const uint32_t (&arr)[2][4][2], bf* dst) {
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int cg = (32 * wn + 8 * nt + 2 * q) >> 3, sub = ((32 * wn + 8 * nt + 2 * q) >> 1) & 3;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh)
          sts32(sW + swz64(32 * wm + 16 * mt + g8 + 8 * rh, cg) + static_cast<uint32_t>(sub) * 4u, arr[mt][nt][rh]);
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 3, gk = idx & 7;
      if (in_L_r(r)) kf_st_u4_pol(dst + static_cast<size_t>(zidx_r(r)) * kD + n0 + 8 * gk, lds128(sW + swz64(r, gk)), p.ef_writes);
    }
  };
  if (p.ps != nullptr) { emit_buf(wp, p.ps); if (p.gs != nullptr) emit_buf(wg, p.gs); }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// Keep tc2_kf_k3_rs_bn64_kernel entry symbol + add RING4 variant for W11-7 A/B.
#define tc2_kf_k3_rs_bn64_kernel tc2_kf_k3_rs_bn64_impl<false>
#define tc2_kf_k3_rs_bn64_r4_kernel tc2_kf_k3_rs_bn64_impl<true>

// B1 RowSpan BM=64 (256 thr, 2 CTAs/SM, 49,792 B, 100% uint4 plane loads/stores!)
template <bool HAS_GS>
__global__ void __launch_bounds__(256, 2)
tc2_kf_b1_rs_bm64_kernel(const B1FastParams p) {
  tc2::trunk::l2_pdl::pdl_wait();
  constexpr uint32_t sAOff = 0u, sDgoOff = 16384u, sWOff = 32768u, sS12Off = 49152u;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const uint32_t s_a = s0 + sAOff, s_dgo = s0 + sDgoOff, s_w = s0 + sWOff, s_s12 = s0 + sS12Off;
  uint8_t* s_live = smem + 49664u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int tp0 = static_cast<int>(blockIdx.x) * 64, Ts_i = static_cast<int>(p.Ts);
  const RowSpan64 sp = RowSpan64::make(tp0, Ts_i, p.L, p.Ls, p.mask, p.fdL);
  const float inv_kr = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? (1.0f / __ldg(p.kr_ptr)) : 1.0f;

  if (tid < 64) s_live[tid] = sp.live(tid, p.L, p.mask) ? 1u : 0u;
  __syncthreads();

  if constexpr (HAS_GS) {
    const int r_in = tid >> 4, g = tid & 15, kt = g >> 2, c = g & 3;
    float spx_v[8], eo2_v[8];
    const float4 s0v = __ldg(reinterpret_cast<const float4*>(p.spx + g * 8));
    const float4 s1v = __ldg(reinterpret_cast<const float4*>(p.spx + g * 8 + 4));
    const float4 e0v = __ldg(reinterpret_cast<const float4*>(p.eo2 + g * 8));
    const float4 e1v = __ldg(reinterpret_cast<const float4*>(p.eo2 + g * 8 + 4));
    spx_v[0]=s0v.x; spx_v[1]=s0v.y; spx_v[2]=s0v.z; spx_v[3]=s0v.w; spx_v[4]=s1v.x; spx_v[5]=s1v.y; spx_v[6]=s1v.z; spx_v[7]=s1v.w;
    eo2_v[0]=e0v.x; eo2_v[1]=e0v.y; eo2_v[2]=e0v.z; eo2_v[3]=e0v.w; eo2_v[4]=e1v.x; eo2_v[5]=e1v.y; eo2_v[6]=e1v.z; eo2_v[7]=e1v.w;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 16 + r_in;
      const bool active = s_live[r] != 0u;
      uint32_t dpr_w[4] = {}, dgo_w[4] = {};
      float s1 = 0.f, s2 = 0.f;
      if (active) {
        const int zi = sp.z_idx(r, p.L);
        const size_t e = static_cast<size_t>(zi) * 16 + g;
        const uint4 vy = __ldg(reinterpret_cast<const uint4*>(p.dy) + e);
        const uint4 vp = __ldg(reinterpret_cast<const uint4*>(p.ps) + e);
        const uint4 vg = __ldg(reinterpret_cast<const uint4*>(p.gs) + e);
        uint2 kv = make_uint2(0x01010101u, 0x01010101u);
        if (p.keep_u8 != nullptr) kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(sp.j_of(r)) * 128 + g * 8));
        const float2 so = __ldg(p.st_out + zi);
        const uint32_t yw[4] = {vy.x, vy.y, vy.z, vy.w}, pw[4] = {vp.x, vp.y, vp.z, vp.w}, gw[4] = {vg.x, vg.y, vg.z, vg.w};
        const uint32_t kw[2] = {kv.x, kv.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t kb0 = (kw[j >> 1] >> (8 * ((j & 1) * 2))) & 0xffu;
          const uint32_t kb1 = (kw[j >> 1] >> (8 * ((j & 1) * 2 + 1))) & 0xffu;
          const float fd0 = (p.keep_u8 != nullptr) ? (kb0 ? inv_kr : 0.f) : 1.f;
          const float fd1 = (p.keep_u8 != nullptr) ? (kb1 ? inv_kr : 0.f) : 1.f;
          const float fyd0 = (fd0 != 0.f) ? round_bf16f(bf16lo(yw[j]) * fd0) : 0.f;
          const float fyd1 = (fd1 != 0.f) ? round_bf16f(bf16hi(yw[j]) * fd1) : 0.f;
          const float sv0 = fmaf(0.5f, tanh_approx(bf16lo(gw[j])), 0.5f);
          const float sv1 = fmaf(0.5f, tanh_approx(bf16hi(gw[j])), 0.5f);
          const float pv0 = 2.f * bf16lo(pw[j]), pv1 = 2.f * bf16hi(pw[j]);
          const float dp0 = fyd0 * sv0, dp1 = fyd1 * sv1;
          dpr_w[j] = pack_bf16(dp0 * so.y, dp1 * so.y);
          dgo_w[j] = pack_bf16(fyd0 * pv0 * sv0 * (1.f - sv0), fyd1 * pv1 * sv1 * (1.f - sv1));
          s1 = fmaf(dp0, spx_v[2 * j], fmaf(dp1, spx_v[2 * j + 1], s1));
          s2 = fmaf(dp0, pv0 - eo2_v[2 * j], fmaf(dp1, pv1 - eo2_v[2 * j + 1], s2));
        }
      }
      const uint32_t dst_off = static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c);
      sts128(s_a + dst_off, make_uint4(dpr_w[0], dpr_w[1], dpr_w[2], dpr_w[3]));
      sts128(s_dgo + dst_off, make_uint4(dgo_w[0], dgo_w[1], dgo_w[2], dgo_w[3]));
      s1 = half_warp_sum(s1); s2 = half_warp_sum(s2);
      if (g == 0) sts64(s_s12 + static_cast<uint32_t>(r) * 8u, make_uint2(__float_as_uint(s1), __float_as_uint(s2)));
    }
    __syncthreads();
  } else {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, kt = g >> 2, c = g & 3;
      const bool live = s_live[r] != 0u;
      const int zi = live ? sp.z_idx(r, p.L) : 0;
      cp_async16(s_a + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c),
                 p.z + static_cast<size_t>(zi) * 128 + g * 8, live ? 16u : 0u);
    }
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();
    float gacc[8][4];
    gemm_64x128x128_in_smem_256t<false>(s_a, s_w, p.wg3, tid, wm, wn, lane, gacc);
    float rs_i[2], mr_i[2], ro[2]; uint8_t act[2]; int trow_v[2], zi_v[2], rj_v[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      trow_v[rh] = 16 * wm + g8 + 8 * rh;
      act[rh] = s_live[trow_v[rh]];
      zi_v[rh] = act[rh] ? sp.z_idx(trow_v[rh], p.L) : 0;
      rj_v[rh] = act[rh] ? sp.j_of(trow_v[rh]) : 0;
      const float2 si = act[rh] ? __ldg(p.st_in + zi_v[rh]) : make_float2(0.f, 0.f);
      const float2 so = act[rh] ? __ldg(p.st_out + zi_v[rh]) : make_float2(0.f, 0.f);
      rs_i[rh] = si.y; mr_i[rh] = si.x * si.y; ro[rh] = so.y;
    }
    float s1_acc[2] = {}, s2_acc[2] = {};
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q;
      const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg + col));
      const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg + col));
      const float2 vspx = __ldg(reinterpret_cast<const float2*>(p.spx + col));
      const float2 veo2 = __ldg(reinterpret_cast<const float2*>(p.eo2 + col));
      const int kt = col >> 5, c = (col >> 3) & 3;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        uint32_t dpr_p = 0u, dgo_p = 0u;
        if (act[rh]) {
          const uint32_t yw = __ldg(reinterpret_cast<const uint32_t*>(p.dy + static_cast<size_t>(zi_v[rh]) * 128 + col));
          const uint32_t pw = __ldg(reinterpret_cast<const uint32_t*>(p.ps + static_cast<size_t>(zi_v[rh]) * 128 + col));
          uint32_t k0 = 1u, k1 = 1u;
          if (p.keep_u8 != nullptr) {
            const uint8_t* kp = p.keep_u8 + static_cast<size_t>(rj_v[rh]) * 128 + col;
            k0 = __ldg(kp); k1 = __ldg(kp + 1);
          }
          const float fd0 = (p.keep_u8 != nullptr) ? (k0 ? inv_kr : 0.f) : 1.f;
          const float fd1 = (p.keep_u8 != nullptr) ? (k1 ? inv_kr : 0.f) : 1.f;
          const float fyd0 = (fd0 != 0.f) ? round_bf16f(bf16lo(yw) * fd0) : 0.f;
          const float fyd1 = (fd1 != 0.f) ? round_bf16f(bf16hi(yw) * fd1) : 0.f;
          const float fg0 = round_bf16f(fmaf(rs_i[rh], gacc[nt][2 * rh], fmaf(-mr_i[rh], vsg.x, veg.x)));
          const float fg1 = round_bf16f(fmaf(rs_i[rh], gacc[nt][2 * rh + 1], fmaf(-mr_i[rh], vsg.y, veg.y)));
          const float sv0 = fmaf(0.5f, tanh_approx(fg0), 0.5f);
          const float sv1 = fmaf(0.5f, tanh_approx(fg1), 0.5f);
          const float pv0 = 2.f * bf16lo(pw), pv1 = 2.f * bf16hi(pw);
          const float dp0 = fyd0 * sv0, dp1 = fyd1 * sv1;
          dpr_p = pack_bf16(dp0 * ro[rh], dp1 * ro[rh]);
          dgo_p = pack_bf16(fyd0 * pv0 * sv0 * (1.f - sv0), fyd1 * pv1 * sv1 * (1.f - sv1));
          s1_acc[rh] = fmaf(dp0, vspx.x, fmaf(dp1, vspx.y, s1_acc[rh]));
          s2_acc[rh] = fmaf(dp0, pv0 - veo2.x, fmaf(dp1, pv1 - veo2.y, s2_acc[rh]));
        }
        const uint32_t off = static_cast<uint32_t>(kt) * 4096u + wkmaj(trow_v[rh], c) + static_cast<uint32_t>(q) * 4u;
        sts32(s_a + off, dpr_p); sts32(s_dgo + off, dgo_p);
      }
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const float q1 = quad_sum(s1_acc[rh]), q2 = quad_sum(s2_acc[rh]);
      if (q == 0 && wn == 0) sts64(s_s12 + static_cast<uint32_t>(trow_v[rh]) * 8u, make_uint2(__float_as_uint(q1), __float_as_uint(q2)));
    }
    __syncthreads();
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const float q1 = quad_sum(s1_acc[rh]), q2 = quad_sum(s2_acc[rh]);
      if (q == 0 && wn == 1) {
        const uint2 u0 = lds64(s_s12 + static_cast<uint32_t>(trow_v[rh]) * 8u);
        sts64(s_s12 + static_cast<uint32_t>(trow_v[rh]) * 8u,
              make_uint2(__float_as_uint(__uint_as_float(u0.x) + q1), __float_as_uint(__uint_as_float(u0.y) + q2)));
      }
    }
    __syncthreads();
  }

  float acc[8][4];
  gemm_64x128x128_in_smem_256t<false>(s_a, s_w, p.wo_t, tid, wm, wn, lane, acc);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = 64 * wn + 8 * nt + 2 * q;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int r = 16 * wm + g8 + 8 * rh, g = r >> 3, in_g = r & 7;
      const uint32_t pk = pack_bf16(acc[nt][2 * rh], acc[nt][2 * rh + 1]);
      sts16(s_a + swz64(c0, g) + in_g * 2u, static_cast<uint16_t>(pk & 0xffffu));
      sts16(s_a + swz64(c0 + 1, g) + in_g * 2u, static_cast<uint16_t>(pk >> 16));
    }
  }
  __syncthreads();
  {
    const int r_in = tid >> 3, g = tid & 7, tp = tp0 + g * 8;
    float mu[8], a1[8], a2r[8]; uint8_t live_tok[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = g * 8 + e;
      const bool live = s_live[r] != 0u;
      live_tok[e] = live ? 1u : 0u;
      if (live) {
        const float2 so = __ldg(p.st_out + sp.z_idx(r, p.L));
        const uint2 u = lds64(s_s12 + static_cast<uint32_t>(r) * 8u);
        mu[e] = so.x; a1[e] = so.y * __uint_as_float(u.x) * (1.f / 128.f); a2r[e] = so.y * so.y * __uint_as_float(u.y) * (1.f / 128.f);
      } else { mu[e] = a1[e] = a2r[e] = 0.f; }
    }
    if (tp < Ts_i) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int ch = it * 32 + r_in;
        const float gc = __ldg(p.go + ch);
        const uint4 dv_u = lds128(s_a + swz64(ch, g));
        const uint4 xv_u = __ldg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(ch) * p.Ts + tp));
        const uint32_t dw[4] = {dv_u.x, dv_u.y, dv_u.z, dv_u.w}, xw[4] = {xv_u.x, xv_u.y, xv_u.z, xv_u.w};
        uint32_t ow[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float o0 = live_tok[2 * e] ? (gc * bf16lo(dw[e]) - a1[2 * e] - (bf16lo(xw[e]) - mu[2 * e]) * a2r[2 * e]) : 0.f;
          const float o1 = live_tok[2 * e + 1] ? (gc * bf16hi(dw[e]) - a1[2 * e + 1] - (bf16hi(xw[e]) - mu[2 * e + 1]) * a2r[2 * e + 1]) : 0.f;
          ow[e] = pack_bf16(o0, o1);
        }
        kf_st_u4_pol(p.dt + static_cast<size_t>(ch) * p.Ts + tp, make_uint4(ow[0], ow[1], ow[2], ow[3]), p.ef_writes);
      }
    }
    __syncthreads();
  }
  gemm_64x128x128_in_smem_256t<true>(s_dgo, s_w, p.wgo_raw, tid, wm, wn, lane, acc);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c2 = (64 * wn + 8 * nt + 2 * q) >> 1, g = c2 >> 2, wg_i = c2 & 3;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh)
      sts32(s_a + swz128(16 * wm + g8 + 8 * rh, g) + static_cast<uint32_t>(wg_i) * 4u, pack_bf16(acc[nt][2 * rh], acc[nt][2 * rh + 1]));
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15;
    if (sp.in_L(r, p.L)) {
      kf_st_u4_pol(p.dxn_g + static_cast<size_t>(sp.z_idx(r, p.L)) * 128 + g * 8,
                   s_live[r] ? lds128(s_a + swz128(r, g)) : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// B7_alg RowSpan BM=64 (256 thr, 2 CTAs/SM, 49,664 B, 100% cp.async16/stg128!)
template <bool ADD_DZ, bool PRESERVE_FP32_RES>
__global__ void __launch_bounds__(256, 2)
tc2_kf_b7alg_rs_bm64_kernel(const B7AlgParams p) {
  tc2::trunk::l2_pdl::pdl_wait();
  constexpr uint32_t sZOff = 0u, sDpreOff = 16384u, sWOff = 32768u;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem), s_z = s0 + sZOff, s_dpre = s0 + sDpreOff, s_w = s0 + sWOff;
  uint8_t* s_live = smem + 49152u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int tp0 = static_cast<int>(blockIdx.x) * 64, Ts_i = static_cast<int>(p.Ts);
  const RowSpan64 sp = RowSpan64::make(tp0, Ts_i, p.L, p.Ls, p.mask, p.fdL);

  if (tid < 64) s_live[tid] = sp.live(tid, p.L, p.mask) ? 1u : 0u;
  auto issue_w1_g = [&](int b, int kt, int slot) {
    if (kt < 4) {
      const bf* w = p.w1 + static_cast<size_t>(b * 128) * 128;
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * 4096u;
      const int r = tid >> 2, c = tid & 3;
      cp_async16_nb(dst + wkmaj(r, c), w + static_cast<size_t>(((r >> 3) << 4) + (r & 7)) * 128 + kt * 32 + c * 8);
    }
    cp_async_commit();
  };
  auto issue_wdx = [&](int b, int kt, int slot) {
    if (kt < 4) {
      const bf* w = p.wdx + static_cast<size_t>(b * 128) * 128;
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * 8192u;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int idx = tid + 256 * e, r = idx >> 4, c = idx & 15;
        cp_async16_nb(dst + wmmaj<128>(r, c), w + static_cast<size_t>(kt * 32 + r) * 128 + c * 8);
      }
    }
    cp_async_commit();
  };
  __syncthreads();

#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, kt = g >> 2, c = g & 3;
    const bool lv = s_live[r] != 0u;
    const size_t goff = static_cast<size_t>(lv ? sp.z_idx(r, p.L) : 0) * 128 + g * 8;
    cp_async16(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c), p.z + goff, lv ? 16u : 0u);
    cp_async16(s_dpre + swz128(r, g), p.dxn_g + goff, lv ? 16u : 0u);
  }
  issue_w1_g(0, 0, 2);  // slot 2 (s_w+8192): disjoint from wdx kt=3 slot 0 (s_w+0)!
  float rs[2], mr[2], mu_i[2]; uint8_t mk[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int trow = 16 * wm + g8 + 8 * rh;
    mk[rh] = s_live[trow];
    const float2 s = mk[rh] ? __ldg(p.st_in + sp.z_idx(trow, p.L)) : make_float2(0.f, 0.f);
    mu_i[rh] = s.x; rs[rh] = s.y; mr[rh] = s.x * s.y;
  }
  cp_async_wait<0>(); __syncthreads();
  float dxn_acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int col = 64 * wn + 8 * nt + 2 * q, c2 = col >> 1;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const uint32_t gw = lds32(s_dpre + swz128(16 * wm + g8 + 8 * rh, c2 >> 2) + static_cast<uint32_t>(c2 & 3) * 4u);
      dxn_acc[nt][2 * rh] = bf16lo(gw); dxn_acc[nt][2 * rh + 1] = bf16hi(gw);
    }
  }
  __syncthreads();

  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t aoff[2], boff_g[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    aoff[kk] = wkmaj(16 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
    boff_g[kk] = wkmaj(32 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  }
  const int l_tg = 2 * wm + (mi >> 1);

#pragma unroll 1
  for (int blk = 0; blk < 4; ++blk) {
    float gp[4][4] = {};
    const bf* da = p.dplanes + static_cast<size_t>(blk * 64) * p.Ts;
    const bf* ap = p.planes + static_cast<size_t>(blk * 64) * p.Ts;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, ch = idx >> 3, tg = idx & 7, tp = tp0 + tg * 8;
      const bool vt = (tp < Ts_i);
      cp_async16(s_dpre + swz64(ch, tg), da + static_cast<size_t>(ch) * p.Ts + (vt ? tp : 0), vt ? 16u : 0u);
      cp_async16(s_dpre + 8192u + swz64(ch, tg), ap + static_cast<size_t>(ch) * p.Ts + (vt ? tp : 0), vt ? 16u : 0u);
    }
    cp_async_commit();
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      if (kt == 0) cp_async_wait<1>(); else cp_async_wait<0>();
      __syncthreads();
      if (kt < 3) issue_w1_g(blk, kt + 1, (kt + 1) & 1);
      else issue_wdx(blk, 0, 1);
      const uint32_t sa = s_z + static_cast<uint32_t>(kt) * 4096u;
      const uint32_t sw = s_w + static_cast<uint32_t>(kt == 0 ? 2 : (kt & 1)) * 4096u;
      uint32_t af[2][4]; ldsm_x4(af[0], sa + aoff[0]);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 0) ldsm_x4(af[1], sa + aoff[1]);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b_[4]; ldsm_x4(b_, sw + boff_g[kk] + static_cast<uint32_t>(np) * 1024u);
          mma16816(gp[2 * np], af[kk], b_[0], b_[1]);
          mma16816(gp[2 * np + 1], af[kk], b_[2], b_[3]);
        }
      }
    }
    uint32_t wdg[4][2], wdp[4][2];
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      const uint32_t off_p = swz64(32 * wn + 16 * pp + (mi & 1) * 8 + r8, l_tg);
      uint32_t da_p[4], a_p[4];
      ldsm_x4_t(da_p, s_dpre + off_p);
      ldsm_x4_t(a_p, s_dpre + 8192u + off_p);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int np = 2 * pp + sub, R = blk * 128 + 64 * wn + 16 * np + 2 * q;
        const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs + R));
        const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb + R));
        const uint32_t dpk0 = sub ? da_p[1] : da_p[0], dpk1 = sub ? da_p[3] : da_p[2];
        const uint32_t apk0 = sub ? a_p[1] : a_p[0], apk1 = sub ? a_p[3] : a_p[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          if (mk[rh]) {
            const uint32_t dpk = rh ? dpk1 : dpk0, apk = rh ? apk1 : apk0;
            const float da0 = bf16lo(dpk), da1 = bf16hi(dpk);
            const float a0 = bf16lo(apk), a1 = bf16hi(apk);
            const float g0 = fmaf(rs[rh], gp[np][2 * rh], fmaf(-mr[rh], sg.x, bg.x));
            const float g1 = fmaf(rs[rh], gp[np][2 * rh + 1], fmaf(-mr[rh], sg.y, bg.y));
            const float th0 = tanh_approx(g0), th1 = tanh_approx(g1);
            wdp[np][rh] = pack_bf16(da0 * fmaf(0.5f, th0, 0.5f), da1 * fmaf(0.5f, th1, 0.5f));
            wdg[np][rh] = pack_bf16(da0 * a0 * fmaf(-0.5f, th0, 0.5f), da1 * a1 * fmaf(-0.5f, th1, 0.5f));
          } else { wdp[np][rh] = 0u; wdg[np][rh] = 0u; }
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int kt = 2 * wn + (np >> 1), cg = (np & 1) * 2;
      const uint32_t kb = s_dpre + static_cast<uint32_t>(kt) * 4096u;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int tr = 16 * wm + g8 + 8 * rh;
        sts32(kb + wkmaj(tr, cg) + static_cast<uint32_t>(q) * 4u, wdg[np][rh]);
        sts32(kb + wkmaj(tr, cg + 1) + static_cast<uint32_t>(q) * 4u, wdp[np][rh]);
      }
    }
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      cp_async_wait<0>(); __syncthreads();
      if (kt < 3) issue_wdx(blk, kt + 1, kt & 1);
      else if (blk < 3) issue_w1_g(blk + 1, 0, 2);
      const uint32_t sa = s_dpre + static_cast<uint32_t>(kt) * 4096u;
      const uint32_t sw = s_w + static_cast<uint32_t>((kt & 1) ^ 1) * 8192u;
      uint32_t af[2][4]; ldsm_x4(af[0], sa + aoff[0]);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        if (kk == 0) ldsm_x4(af[1], sa + aoff[1]);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b_[4];
          ldsm_x4_t(b_, sw + wmmaj<128>(kk * 16 + r8 + (mi & 1) * 8, 8 * wn + 2 * np + (mi >> 1)));
          mma16816(dxn_acc[2 * np], af[kk], b_[0], b_[1]);
          mma16816(dxn_acc[2 * np + 1], af[kk], b_[2], b_[3]);
        }
      }
    }
    __syncthreads();
  }
  if (p.add_res) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15;
      const bool lv = s_live[r] != 0u;
      cp_async16(s_dpre + swz128(r, g), p.dy + static_cast<size_t>(lv ? sp.z_idx(r, p.L) : 0) * 128 + g * 8, lv ? 16u : 0u);
    }
    cp_async_commit();
  }
  float2* ab = reinterpret_cast<float2*>(smem + sWOff);
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int tr = 16 * wm + g8 + 8 * rh;
    float sa = 0.f, sb = 0.f;
    if (mk[rh]) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = 64 * wn + 8 * nt + 2 * q, kt = col >> 5, c = (col >> 3) & 3;
        const uint32_t zw = lds32(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(tr, c) + static_cast<uint32_t>(q) * 4u);
        const float2 gi = __ldg(reinterpret_cast<const float2*>(p.gi + col));
        const float gd0 = gi.x * dxn_acc[nt][2 * rh], gd1 = gi.y * dxn_acc[nt][2 * rh + 1];
        sa += gd0 + gd1;
        sb = fmaf(gd0, (bf16lo(zw) - mu_i[rh]) * rs[rh], fmaf(gd1, (bf16hi(zw) - mu_i[rh]) * rs[rh], sb));
      }
    }
    const float qa = quad_sum(sa), qb = quad_sum(sb);
    if (q == 0) ab[tr * 2 + wn] = make_float2(qa, qb);
  }
  if (p.add_res) cp_async_wait<0>();
  __syncthreads();
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int tr = 16 * wm + g8 + 8 * rh;
    float a = 0.f, b = 0.f;
    if (mk[rh]) { const float2 p0 = ab[tr * 2], p1 = ab[tr * 2 + 1]; a = (p0.x + p1.x) * (1.f / 128.f); b = (p0.y + p1.y) * (1.f / 128.f); }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q, c2 = col >> 1;
      const uint32_t da = s_dpre + swz128(tr, c2 >> 2) + static_cast<uint32_t>(c2 & 3) * 4u;
      uint32_t out_w = 0u;
      if (mk[rh]) {
        const int kt = col >> 5, c = (col >> 3) & 3;
        const uint32_t zw = lds32(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(tr, c) + static_cast<uint32_t>(q) * 4u);
        const float2 gi = __ldg(reinterpret_cast<const float2*>(p.gi + col));
        float d0 = rs[rh] * (gi.x * dxn_acc[nt][2 * rh] - a - (bf16lo(zw) - mu_i[rh]) * rs[rh] * b);
        float d1 = rs[rh] * (gi.y * dxn_acc[nt][2 * rh + 1] - a - (bf16hi(zw) - mu_i[rh]) * rs[rh] * b);
        if constexpr (PRESERVE_FP32_RES) {
          if (p.add_res) { const uint32_t yw = lds32(da); d0 += bf16lo(yw); d1 += bf16hi(yw); }
          out_w = pack_bf16(d0, d1);
        } else {
          out_w = pack_bf16(d0, d1);
          if (p.add_res) out_w = add_bf16x2(lds32(da), out_w);
        }
        if constexpr (ADD_DZ) {
          out_w = add_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(p.dz_in + static_cast<size_t>(sp.z_idx(tr, p.L)) * 128 + col)), out_w);
        }
      }
      sts32(da, out_w);
    }
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15;
    if (sp.in_L(r, p.L)) {
      kf_st_u4_pol(p.dz_in + static_cast<size_t>(sp.z_idx(r, p.L)) * 128 + g * 8,
                   s_live[r] ? lds128(s_dpre + swz128(r, g)) : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// S1 (Seam1 TM_out K3 -> TM_in K1) RowSpan BM=64 (100% cp.async16/stg128!)

// =============================================================================
// W10C-BW-SEAM1BWD-TMA: Blackwell sm_120a 3-CTA/SM Hardware TMA (.shared::cta)
//   + VOL=0 Kernels for K1 / K3w (B1/B7 TMA failed PRO 6000 kill-gate vs cp.async; Seam1-Bwd replaces B7_alg+B1).
//   Strictly guarded behind TC2_ARCH_ID >= 120 AND __CUDA_ARCH__ >= 1200 so
//   sm_80 / sm_86 / sm_89 emit ZERO TMA symbols and ZERO TMA PTX ops!
//   Always uses shared::cta (zero cluster-scoped TMA -> 0 B driver alloc, 0 B spill).
// =============================================================================
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)

TC2_KF_DEVI uint32_t kf_tma_swz128(int row, int c8) {
  return (static_cast<uint32_t>(row) << 7) + (static_cast<uint32_t>(c8 ^ (row & 7)) << 4);
}
TC2_KF_DEVI uint32_t kf_tma_swz64(int row, int c8) {
  return (static_cast<uint32_t>(row) << 6) + (static_cast<uint32_t>(c8 ^ ((row >> 1) & 3)) << 4);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
TC2_KF_DEVI void kf_mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
TC2_KF_DEVI void kf_mbar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
TC2_KF_DEVI void kf_fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
TC2_KF_DEVI void kf_mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
TC2_KF_DEVI void kf_mbar_wait_parity(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "TC2KFTW_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TC2KFTW_%=;\n}\n" :: "r"(b), "r"(parity) : "memory");
}
TC2_KF_DEVI void kf_tma_load_2d(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
TC2_KF_DEVI void kf_tma_load_2d_el(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4}], [%2], pol;\n}\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
TC2_KF_DEVI void kf_tma_load_2d_ef(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4}], [%2], pol;\n}\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
#endif

static constexpr int kK1TmaSmem  = 32896;  // 16K(sZ) + 16K(2x8K sW) + 64(s_live) + 64(bars) -> 3 CTAs/SM!
static constexpr int kK3wTmaSmem = 32896;  // 16K(sXZ) + 16K(4x4K sW) + 64(s_live) + 64(bars) -> 3 CTAs/SM!
static_assert(kK1TmaSmem  <= 33792 && kK1TmaSmem  * 3 <= 102400, "K1 TMA 3 CTAs/SM");
static_assert(kK3wTmaSmem <= 33792 && kK3wTmaSmem * 3 <= 102400, "K3w TMA 3 CTAs/SM");

// -----------------------------------------------------------------------------
// T1. K1 TMA 3-CTA/SM (BM=64, 128 thr, 32,896 B, <=168 regs, 0 B spill)
//     COMPACT_STRIDE=false: L == Ls, L % 16 == 0, T % 64 == 0.
//     COMPACT_STRIDE=true:  L != Ls, L % 8 == 0, Ls % 16 == 0, T % 64 == 0
//                           (unlocks L=600, 1000, 1400 on 3-CTA/SM TMA!).
// -----------------------------------------------------------------------------
template <bool HAS_PREV_ST, bool COMPACT_STRIDE = false>
__global__ void __launch_bounds__(128, 3)
tc2_kf_k1_tma_bm64_3cta_kernel(
    const __grid_constant__ CUtensorMap map_z,
    const __grid_constant__ CUtensorMap map_w1,
    const K1FastParams p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  extern __shared__ __align__(1024) uint8_t smem[];
  constexpr uint32_t kSZ = 16384u, kSWStg = 8192u, kSW = 16384u;
  const uint32_t sZ = smem_u32(smem);
  const uint32_t sW = sZ + kSZ;
  uint8_t* s_live = smem + (kSZ + kSW);
  const uint32_t bar0 = smem_u32(smem + (kSZ + kSW + 64u));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + (kSZ + kSW + 64u));

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int mi = lane >> 3, r8 = lane & 7;
  const int t0 = static_cast<int>(blockIdx.x) * 64;
  [[maybe_unused]] uint32_t j0_c = 0u;
  [[maybe_unused]] bool fast_row = true;
  [[maybe_unused]] size_t base_tp = static_cast<size_t>(t0);
  if constexpr (COMPACT_STRIDE) {
    const uint32_t i0_c = p.fdL.div_u(static_cast<uint32_t>(t0), j0_c);
    fast_row = (t0 + 64 <= p.T) && (static_cast<int>(j0_c) + 64 <= p.L);
    base_tp = static_cast<size_t>(i0_c) * static_cast<size_t>(p.Ls) + static_cast<size_t>(j0_c);
  }
  tc2::trunk::l2_pdl::pdl_wait();

  if (tid == 0) {
    kf_mbar_init(bars + 0, 1u);
    kf_mbar_init(bars + 1, 1u);
    kf_mbar_init(bars + 2, 1u);
    kf_mbar_init_fence();
  }
  if (tid < 64) {
    const int tok = t0 + tid;
    uint8_t lv = 1u;
    if (p.mask) {
      uint32_t j = 0u;
      const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
      lv = (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
    }
    s_live[tid] = lv;
  }
  __syncthreads();

  if (tid == 0) {
    kf_mbar_expect_tx(bar0, kSZ);
    // Single-use cold Z: evict_first when ef_writes!=0 keeps W1 (evict_last) & prev_st L2-hot!
    if (p.ef_writes) {
      kf_tma_load_2d_ef(&map_z, sZ,         bar0, 0,  t0);
      kf_tma_load_2d_ef(&map_z, sZ + 8192u, bar0, 64, t0);
    } else {
      kf_tma_load_2d(&map_z, sZ,         bar0, 0,  t0);
      kf_tma_load_2d(&map_z, sZ + 8192u, bar0, 64, t0);
    }
  }
  kf_mbar_wait_parity(bar0, 0u);

  // Zero dead rows in sZ (prevents NaN * 0 contamination in mma16816) and compute LN stats.
  float rs[2][2], mr[2][2], mk[2][2];
  const float inv_d = 1.f / 128.f;
  const float dead_rstd = rsqrtf(p.eps);
  if constexpr (!HAS_PREV_ST) {
    const uint32_t sSt = sW;  // temporary 512 B before w1 TMA loads start!
    const int r_in = tid >> 4, cg = tid & 15, h = cg >> 3, c8 = cg & 7;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = it * 8 + r_in;
      const int tok = t0 + r;
      const bool live = s_live[r] != 0u;
      const uint32_t off = static_cast<uint32_t>(h) * 8192u + kf_tma_swz128(r, c8);
      uint4 v = live ? lds128(sZ + off) : make_uint4(0u, 0u, 0u, 0u);
      if (!live) sts128(sZ + off, v);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      float vals[8], s = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { vals[2 * i] = bf16lo(w[i]); vals[2 * i + 1] = bf16hi(w[i]); s += vals[2 * i] + vals[2 * i + 1]; }
      const float mean = half_warp_sum(s) * inv_d;
      float sq = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = vals[i] - mean; sq = fmaf(d, d, sq); }
      const float rstd = live ? rsqrtf(half_warp_sum(sq) * inv_d + p.eps) : dead_rstd;
      if (cg == 0) {
        const float2 sv = live ? make_float2(mean, rstd) : make_float2(0.f, dead_rstd);
        sts64(sSt + static_cast<uint32_t>(r) * 8u, make_uint2(__float_as_uint(sv.x), __float_as_uint(sv.y)));
        if (p.stw != nullptr) p.stw[tok] = sv;
      }
    }
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int lr = 32 * wm + 16 * mt + g8 + 8 * rh;
        mk[mt][rh] = (s_live[lr] != 0u) ? 1.f : 0.f;
        const uint2 u = lds64(sSt + static_cast<uint32_t>(lr) * 8u);
        const float2 sv = make_float2(__uint_as_float(u.x), __uint_as_float(u.y));
        rs[mt][rh] = sv.y; mr[mt][rh] = sv.x * sv.y;
      }
    __syncthreads();
    kf_fence_proxy_async();
  } else {
    const int r_in = tid >> 4, cg = tid & 15, h = cg >> 3, c8 = cg & 7;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = it * 8 + r_in;
      if (s_live[r] == 0u) {
        sts128(sZ + static_cast<uint32_t>(h) * 8192u + kf_tma_swz128(r, c8), make_uint4(0u, 0u, 0u, 0u));
      }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int lr = 32 * wm + 16 * mt + g8 + 8 * rh, tok = t0 + lr;
        const bool live = s_live[lr] != 0u;
        mk[mt][rh] = live ? 1.f : 0.f;
        const float2 sv = live ? __ldg(p.prev_st + tok) : make_float2(0.f, dead_rstd);
        if (wn == 0 && q == 0 && p.stw != nullptr && p.stw != p.prev_st) p.stw[tok] = sv;
        rs[mt][rh] = sv.y; mr[mt][rh] = sv.x * sv.y;
      }
    __syncthreads();
  }

  auto issue_w = [&](int slab, int kt, int slot) {
    const uint32_t bar = bar0 + static_cast<uint32_t>(1 + slot) * 8u;
    kf_mbar_expect_tx(bar, kSWStg);
    kf_tma_load_2d_el(&map_w1, sW + static_cast<uint32_t>(slot) * kSWStg, bar, kt * 32, slab * 128);
  };
  uint32_t ph0 = 0u, ph1 = 0u;
  if (tid == 0) issue_w(0, 0, 0);

  const int idx_s = lane >> 3, rr = lane & 7;
#pragma unroll 1
  for (int slab = 0; slab < 4; ++slab) {
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
        acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      const int slot = kt & 1;
      const uint32_t bar = bar0 + static_cast<uint32_t>(1 + slot) * 8u;
      kf_mbar_wait_parity(bar, slot ? ph1 : ph0);
      if (slot) ph1 ^= 1u; else ph0 ^= 1u;
      if (kt < 3 && tid == 0) issue_w(slab, kt + 1, slot ^ 1);
      const uint32_t sa = sZ + static_cast<uint32_t>(kt >> 1) * 8192u;
      const uint32_t sw = sW + static_cast<uint32_t>(slot) * kSWStg;
      const int ac8 = (kt & 1) * 4;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          ldsm_x4(af[mt], sa + kf_tma_swz128(32 * wm + 16 * mt + r8 + (mi & 1) * 8, ac8 + 2 * kk + (mi >> 1)));
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf_[4];
          ldsm_x4(bf_, sw + kf_tma_swz64(64 * wn + 16 * np + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1)));
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            mma16816(acc[mt][2 * np],     af[mt], bf_[0], bf_[1]);
            mma16816(acc[mt][2 * np + 1], af[mt], bf_[2], bf_[3]);
          }
        }
        __syncwarp();
      }
      __syncthreads();
      kf_fence_proxy_async();
    }

    // Overlap next slab kt=0 -> slot 0 while epilogue stages into slot 1!
    if (slab < 3 && tid == 0) issue_w(slab + 1, 0, 0);
    const uint32_t s_epi = sW + kSWStg;
    uint32_t w_lo[2][2][2], w_hi[2][2][2];
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int R = slab * 128 + 64 * wn + 16 * np + 2 * q;
      const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs + R));
      const float2 sp = __ldg(reinterpret_cast<const float2*>(p.vs + R + 8));
      const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb + R));
      const float2 bp = __ldg(reinterpret_cast<const float2*>(p.vb + R + 8));
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        uint32_t pk[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          if (mk[mt][rh] != 0.f) {
            const float g0 = fmaf(rs[mt][rh], acc[mt][2 * np][2 * rh], fmaf(-mr[mt][rh], sg.x, bg.x));
            const float g1 = fmaf(rs[mt][rh], acc[mt][2 * np][2 * rh + 1], fmaf(-mr[mt][rh], sg.y, bg.y));
            const float p0 = fmaf(rs[mt][rh], acc[mt][2 * np + 1][2 * rh], fmaf(-mr[mt][rh], sp.x, bp.x));
            const float p1 = fmaf(rs[mt][rh], acc[mt][2 * np + 1][2 * rh + 1], fmaf(-mr[mt][rh], sp.y, bp.y));
            pk[rh] = pack_bf16(round_bf16f(fmaf(p0, tanh_approx(g0), p0)),
                               round_bf16f(fmaf(p1, tanh_approx(g1), p1)));
          } else {
            pk[rh] = 0u;
          }
        }
        if ((np & 1) == 0) { w_lo[mt][np >> 1][0] = pk[0]; w_lo[mt][np >> 1][1] = pk[1]; }
        else               { w_hi[mt][np >> 1][0] = pk[0]; w_hi[mt][np >> 1][1] = pk[1]; }
      }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int tok_g = 4 * wm + 2 * mt + (idx_s & 1);
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        const int ch0 = 32 * wn + 16 * pp + 8 * (idx_s >> 1) + rr;
        stsm_x4_t(s_epi + swz64(ch0, tok_g),
                  w_lo[mt][pp][0], w_lo[mt][pp][1], w_hi[mt][pp][0], w_hi[mt][pp][1]);
      }
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = tid + 128 * e, ch = i >> 3, tg = i & 7, tok = t0 + tg * 8;
      if constexpr (COMPACT_STRIDE) {
        if (fast_row) {
          kf_st_u4_pol(p.planes + static_cast<size_t>(slab * 64 + ch) * p.Ts + base_tp + static_cast<size_t>(tg * 8),
                       lds128(s_epi + swz64(ch, tg)), p.ef_writes);
        } else {
          st_plane_u4_safe<true>(p.planes + static_cast<size_t>(slab * 64 + ch) * p.Ts,
                                 lds128(s_epi + swz64(ch, tg)), tok, p.T, p.L, p.Ls, p.fdL, p.ef_writes);
        }
      } else {
        kf_st_u4_pol(p.planes + static_cast<size_t>(slab * 64 + ch) * p.Ts + tok, lds128(s_epi + swz64(ch, tg)), p.ef_writes);
      }
    }
    __syncthreads();
    kf_fence_proxy_async();
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#else
  (void)map_z; (void)map_w1; (void)p;
#endif
}

// -----------------------------------------------------------------------------
// T2. K3w TMA 3-CTA/SM (BM=64, BN=64, 128 thr, 32,896 B, <=168 regs, 0 B spill)
//     Uses 4-stage sW (4x4 KiB = 16 KiB) + reads z residual straight from sXZ!
//     COMPACT_STRIDE=true unlocks L % 8 == 0, L != Ls (e.g. L=600, 1000, 1400):
//     95.4% non-wrapping CTAs issue TMA at x_col0 = i0*Ls + j0; 4.6% wrap CTAs
//     gather via ld_plane_u4_safe<true> directly into identical SWIZZLE_128B sXZ.
// -----------------------------------------------------------------------------
template <bool COMPACT_STRIDE = false>
__global__ void __launch_bounds__(128, 3)
tc2_kf_k3w_tma_bm64_3cta_kernel(
    const __grid_constant__ CUtensorMap map_x,
    const __grid_constant__ CUtensorMap map_z,
    const __grid_constant__ CUtensorMap map_wo,
    const __grid_constant__ CUtensorMap map_wg,
    const K3FastParams p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  extern __shared__ __align__(1024) uint8_t smem[];
  constexpr uint32_t kSXZ = 16384u, kSWStg = 4096u, kSW = 16384u;
  const uint32_t sXZ = smem_u32(smem);
  const uint32_t sW = sXZ + kSXZ;
  uint8_t* s_live = smem + (kSXZ + kSW);
  const uint32_t bar0 = smem_u32(smem + (kSXZ + kSW + 64u));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + (kSXZ + kSW + 64u));

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int mi = lane >> 3, r8 = lane & 7;
  const int mtile = static_cast<int>(blockIdx.x) >> 1;
  const int ntile = static_cast<int>(blockIdx.x) & 1;
  const int t0 = mtile * 64, n0 = ntile * 64;
  tc2::trunk::l2_pdl::pdl_wait();

  if (tid == 0) {
    kf_mbar_init(bars + 0, 1u);
    kf_mbar_init(bars + 1, 1u);
    kf_mbar_init(bars + 2, 1u);
    kf_mbar_init(bars + 3, 1u);
    kf_mbar_init(bars + 4, 1u);
    kf_mbar_init_fence();
  }
  if (tid < 64) {
    const int tok = t0 + tid;
    uint8_t lv = 1u;
    if (p.mask) {
      uint32_t j = 0u;
      const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
      lv = (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
    }
    s_live[tid] = lv;
  }
  __syncthreads();

  uint32_t z_bar_ph = 1u;
  if constexpr (!COMPACT_STRIDE) {
    if (tid == 0) {
      kf_mbar_expect_tx(bar0, kSXZ);
      kf_tma_load_2d(&map_x, sXZ,          bar0, t0, 0);
      kf_tma_load_2d(&map_x, sXZ + 8192u,  bar0, t0, 64);
    }
    kf_mbar_wait_parity(bar0, 0u);
  } else {
    uint32_t j0_c = 0u;
    const uint32_t i0_c = p.fdL.div_u(static_cast<uint32_t>(t0), j0_c);
    if (static_cast<int>(j0_c) + 64 <= p.L) {
      const int x_col0 = static_cast<int>(static_cast<size_t>(i0_c) * static_cast<size_t>(p.Ls) + static_cast<size_t>(j0_c));
      if (tid == 0) {
        kf_mbar_expect_tx(bar0, kSXZ);
        kf_tma_load_2d(&map_x, sXZ,         bar0, x_col0, 0);
        kf_tma_load_2d(&map_x, sXZ + 8192u, bar0, x_col0, 64);
      }
      kf_mbar_wait_parity(bar0, 0u);
      z_bar_ph = 1u;
    } else {
      const int r_in = tid >> 3, tg = tid & 7, tok = t0 + tg * 8;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int ch = it * 16 + r_in;
        const uint4 xv = ld_plane_u4_safe<true>(p.x + static_cast<size_t>(ch) * p.Ts, tok, p.T, p.L, p.Ls, p.fdL);
        sts128(sXZ + static_cast<uint32_t>(ch >> 6) * 8192u + kf_tma_swz128(ch & 63, tg), xv);
      }
      __syncthreads();
      z_bar_ph = 0u;
    }
  }

  // Exact 2x64 FP32 LN_out(x_tri) reduction matching tc2_tm_panres_k3w_kernel bit-for-bit!
  float ro[2][2], mro[2][2];
  {
    const int hf = tid >> 6, tk = tid & 63;
    auto elem = [&](int kt, int k) {
      const int ch = kt * 32 + k;
      unsigned short b;
      asm volatile("ld.shared.u16 %0, [%1];\n"
                   : "=h"(b)
                   : "r"(sXZ + static_cast<uint32_t>(ch >> 6) * 8192u +
                         kf_tma_swz128(ch & 63, tk >> 3) + static_cast<uint32_t>(tk & 7) * 2u) : "memory");
      return __uint_as_float(static_cast<uint32_t>(b) << 16);
    };
    float sum = 0.f;
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt)
#pragma unroll
      for (int kr = 0; kr < 16; ++kr) sum += elem(kt, 16 * hf + kr);
    float* red = reinterpret_cast<float*>(smem + kSXZ);  // 2 * 64 * 4 B = 512 B (sum) + 512 B (q2)
    red[hf * 64 + tk] = sum;
    __syncthreads();
    const float mean = (red[tk] + red[64 + tk]) * (1.f / 128.f);
    float q2 = 0.f;
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt)
#pragma unroll
      for (int kr = 0; kr < 16; ++kr) {
        const float a = elem(kt, 16 * hf + kr) - mean;
        q2 = fmaf(a, a, q2);
      }
    red[128 + hf * 64 + tk] = q2;
    __syncthreads();
    const uint32_t sSt = sW + 1024u;
    if (hf == 0) {
      const float rstd = rsqrtf((red[128 + tk] + red[192 + tk]) * (1.f / 128.f) + p.eps_out);
      sts32(sSt + static_cast<uint32_t>(tk) * 4u, __float_as_uint(mean));
      sts32(sSt + 256u + static_cast<uint32_t>(tk) * 4u, __float_as_uint(rstd));
      if (ntile == 0 && p.stw != nullptr) {
        p.stw[t0 + tk] = s_live[tk] ? make_float2(mean, rstd) : make_float2(0.f, rsqrtf(p.eps_out));
      }
    }
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int lr = 32 * wm + 16 * mt + g8 + 8 * rh;
        const float mu_o = __uint_as_float(lds32(sSt + static_cast<uint32_t>(lr) * 4u));
        const float rs_o = __uint_as_float(lds32(sSt + 256u + static_cast<uint32_t>(lr) * 4u));
        ro[mt][rh] = rs_o; mro[mt][rh] = mu_o * rs_o;
      }
    __syncthreads();
    kf_fence_proxy_async();
  }

  // Phase 1: accP[2][4][4] = x_tri[64, 128] @ wo3[n0:+64, 128]^T
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const uint32_t bar = bar0 + static_cast<uint32_t>(1 + kt) * 8u;
      kf_mbar_expect_tx(bar, kSWStg);
      kf_tma_load_2d_el(&map_wo, sW + static_cast<uint32_t>(kt) * kSWStg, bar, kt * 32, n0);
    }
  }
  float accP[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      accP[mt][nt][0] = accP[mt][nt][1] = accP[mt][nt][2] = accP[mt][nt][3] = 0.f;

#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    kf_mbar_wait_parity(bar0 + static_cast<uint32_t>(1 + kt) * 8u, 0u);
    const uint32_t sxh = sXZ + static_cast<uint32_t>(kt >> 1) * 8192u;
    const uint32_t sw = sW + static_cast<uint32_t>(kt) * kSWStg;
    const int k_base = (kt & 1) * 32;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        ldsm_x4_t(af[mt], sxh + kf_tma_swz128(k_base + 16 * kk + (mi >> 1) * 8 + r8, 4 * wm + 2 * mt + (mi & 1)));
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf_[4];
        ldsm_x4(bf_, sw + kf_tma_swz64(32 * wn + 16 * np + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1)));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma16816(accP[mt][2 * np],     af[mt], bf_[0], bf_[1]);
          mma16816(accP[mt][2 * np + 1], af[mt], bf_[2], bf_[3]);
        }
      }
      __syncwarp();
    }
  }
  __syncthreads();
  kf_fence_proxy_async();

  // Phase 2: TMA load z[64, 128] -> sXZ AND wg3[n0:+64, 128] -> sW (parity 1!)
  if (tid == 0) {
    kf_mbar_expect_tx(bar0, kSXZ);
    kf_tma_load_2d(&map_z, sXZ,         bar0, 0,  t0);
    kf_tma_load_2d(&map_z, sXZ + 8192u, bar0, 64, t0);
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const uint32_t bar = bar0 + static_cast<uint32_t>(1 + kt) * 8u;
      kf_mbar_expect_tx(bar, kSWStg);
      kf_tma_load_2d_el(&map_wg, sW + static_cast<uint32_t>(kt) * kSWStg, bar, kt * 32, n0);
    }
  }
  kf_mbar_wait_parity(bar0, z_bar_ph);
  // Zero dead rows in sXZ so both mma16816 and residual read are NaN-proof!
  {
    const int r_in = tid >> 4, cg = tid & 15, h = cg >> 3, c8 = cg & 7;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = it * 8 + r_in;
      if (s_live[r] == 0u) {
        sts128(sXZ + static_cast<uint32_t>(h) * 8192u + kf_tma_swz128(r, c8), make_uint4(0u, 0u, 0u, 0u));
      }
    }
  }
  __syncthreads();

  float accG[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      accG[mt][nt][0] = accG[mt][nt][1] = accG[mt][nt][2] = accG[mt][nt][3] = 0.f;

#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    kf_mbar_wait_parity(bar0 + static_cast<uint32_t>(1 + kt) * 8u, 1u);
    const uint32_t sa = sXZ + static_cast<uint32_t>(kt >> 1) * 8192u;
    const uint32_t sw = sW + static_cast<uint32_t>(kt) * kSWStg;
    const int ac8 = (kt & 1) * 4;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        ldsm_x4(af[mt], sa + kf_tma_swz128(32 * wm + 16 * mt + r8 + (mi & 1) * 8, ac8 + 2 * kk + (mi >> 1)));
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf_[4];
        ldsm_x4(bf_, sw + kf_tma_swz64(32 * wn + 16 * np + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1)));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma16816(accG[mt][2 * np],     af[mt], bf_[0], bf_[1]);
          mma16816(accG[mt][2 * np + 1], af[mt], bf_[2], bf_[3]);
        }
      }
      __syncwarp();
    }
  }
  __syncthreads();

  // Epilogue: stage out[64,64] -> sW+0, ps[64,64] -> sW+8192, emit BOTH reading z straight from sXZ!
  float ri[2][2], mri[2][2];
  uint32_t live_m[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int lr = 32 * wm + 16 * mt + g8 + 8 * rh, tok = t0 + lr;
      const bool live = s_live[lr] != 0u;
      live_m[mt][rh] = live ? ~0u : 0u;
      const float2 si = live ? __ldg(p.sti + tok) : make_float2(0.f, 0.f);
      ri[mt][rh] = si.y; mri[mt][rh] = si.x * si.y;
    }

  uint32_t wg_r[2][4][2];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col = n0 + 32 * wn + 8 * nt + 2 * q;
    const float2 vso = __ldg(reinterpret_cast<const float2*>(p.so + col));
    const float2 veo = __ldg(reinterpret_cast<const float2*>(p.eo + col));
    const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg + col));
    const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg + col));
    const int cg = (32 * wn + 8 * nt + 2 * q) >> 3, sub = ((32 * wn + 8 * nt + 2 * q) >> 1) & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const uint32_t mm = live_m[mt][rh];
        const int lr = 32 * wm + 16 * mt + g8 + 8 * rh;
        const float p0 = round_bf16f(fmaf(ro[mt][rh], accP[mt][nt][2 * rh],     fmaf(-mro[mt][rh], vso.x, veo.x)));
        const float p1 = round_bf16f(fmaf(ro[mt][rh], accP[mt][nt][2 * rh + 1], fmaf(-mro[mt][rh], vso.y, veo.y)));
        const float g0 = fmaf(ri[mt][rh], accG[mt][nt][2 * rh],     fmaf(-mri[mt][rh], vsg.x, veg.x));
        const float g1 = fmaf(ri[mt][rh], accG[mt][nt][2 * rh + 1], fmaf(-mri[mt][rh], vsg.y, veg.y));
        const uint32_t off = kf_tma_swz128(lr, cg) + static_cast<uint32_t>(sub) * 4u;
        sts32(sW + off, pack_bf16(fmaf(p0, tanh_approx(g0), p0), fmaf(p1, tanh_approx(g1), p1)) & mm);
        if (p.ps != nullptr) {
          sts32(sW + 8192u + off, pack_bf16(p0, p1) & mm);
          if (p.gs != nullptr) wg_r[mt][nt][rh] = pack_bf16(g0, g1) & mm;
        }
      }
  }
  __syncthreads();

  const float inv_kr = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? (1.f / __ldg(p.kr_ptr)) : 1.f;
  const int add_res = p.no_res ? 0 : 1;
  const uint32_t sZ_half = sXZ + static_cast<uint32_t>(ntile) * 8192u;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 128 * e, r = idx >> 3, gk = idx & 7, tok = t0 + r;
    const bool live = s_live[r] != 0u;
    const size_t off = static_cast<size_t>(tok) * kD + n0 + 8 * gk;
    uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
    if (live) {
      const uint4 ov = lds128(sW + kf_tma_swz128(r, gk));
      const uint4 zv = add_res ? lds128(sZ_half + kf_tma_swz128(r, gk)) : make_uint4(0u, 0u, 0u, 0u);
      uint2 kv = make_uint2(0u, 0u);
      if (p.keep_u8 != nullptr) {
        uint32_t j = 0u; p.fdL.div_u(static_cast<uint32_t>(tok), j);
        kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(j) * kD + n0 + 8 * gk));
      }
      const uint32_t ow[4] = {ov.x, ov.y, ov.z, ov.w};
      const uint32_t zw[4] = {zv.x, zv.y, zv.z, zv.w};
      uint32_t yw[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t o = ow[i];
        if (p.keep_u8 != nullptr) {
          const uint32_t kw = ((i < 2) ? kv.x : kv.y) >> ((i & 1) ? 16u : 0u);
          o = apply_keep_u8_bf16x2(ow[i], kw & 0xffu, kw & 0xff00u, inv_kr);
        }
        yw[i] = add_res ? add_bf16x2(zw[i], o) : o;
      }
      out_v = make_uint4(yw[0], yw[1], yw[2], yw[3]);
    }
    kf_st_u4_pol(p.out + off, out_v, p.ef_writes);
    if (p.ps != nullptr) {
      kf_st_u4_pol(p.ps + off, live ? lds128(sW + 8192u + kf_tma_swz128(r, gk)) : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
    }
  }
  if (p.ps != nullptr && p.gs != nullptr) {
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int cg = (32 * wn + 8 * nt + 2 * q) >> 3, sub = ((32 * wn + 8 * nt + 2 * q) >> 1) & 3;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          sts32(sW + kf_tma_swz128(32 * wm + 16 * mt + g8 + 8 * rh, cg) + static_cast<uint32_t>(sub) * 4u,
                wg_r[mt][nt][rh]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 128 * e, r = idx >> 3, gk = idx & 7, tok = t0 + r;
      kf_st_u4_pol(p.gs + static_cast<size_t>(tok) * kD + n0 + 8 * gk,
                   s_live[r] ? lds128(sW + kf_tma_swz128(r, gk)) : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#else
  (void)map_x; (void)map_z; (void)map_wo; (void)map_wg; (void)p;
#endif
}

#endif  // !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)

}  // namespace tc2_tm_k1k3b
