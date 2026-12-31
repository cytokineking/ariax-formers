// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
// Wave 5 (W5-FUSE) Exact-BF16 Cross-Sublayer Pair Fusion Kernels — Blackwell sm_120a
// (also clean 0-spill fallback compilation on sm_80/sm_86/sm_89!).
//
// Three exact-BF16 cross-sublayer seam fusions (100% exact BF16 + FP32 LN/sig/accum,
// exact keep_u8 JAX PRNG dropout, 0 B stack / 0 B spills, zero cudaMalloc, CMDBUF=1 safe):
//   1. SEAM 1: TM_out K3 -> TM_in K1 (Z_mid stays in SMEM/regs — NEVER touches HBM in rec0;
//              optional WRITE_Z_MID writes Z_mid ONCE in rec1 without re-reading!).
//              Supports both BM=64 (2 CTAs/SM, 49.7 KiB) and BM=128 (1 CTA/SM, 81.1 KiB).
//   2. SEAM 2: TA_end F3 -> PairTransition (Z_ta stays in SMEM — NEVER written in rec0;
//              optional WRITE_Z_TA writes Z_ta ONCE in rec1 without re-reading!).
//              Supports both BM=64 (2 CTAs/SM, 48.5 KiB) and BM=128 (1 CTA/SM, 80.5 KiB).
//   3. SEAM 3: PairTransition_bwd -> TA_end B3 (gate_bwd) (dZ_ta stays in SMEM;
//              optional WRITE_DZ_TA writes dZ_ta ONCE for TA_end B1 skip connection!).
//              Full 8-warp utilization across BOTH PT_bwd (FP32 split-H reduce) and B3.
//
// All __global__ kernels live in private namespace `tc2_w5_fuse_sm120` so linking
// alongside W4-1B/W4-2B/W4-6 into one sealed DSO has ZERO duplicate symbols.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tc2_w5_fuse_sm120 {

using bf = __nv_bfloat16;

#define TC2_WF_DEVI __device__ __forceinline__

static constexpr int kD = 128;
static constexpr int kHs = 128;
static constexpr int kH = 512;
static constexpr int kMaskWords = kH / 32;  // 16 uint32/row (64 B)
static constexpr float kInvD = 1.0f / 128.0f;
static constexpr int kMax2CtaSmem = 50176;
static constexpr int kMaxDynSmem99K = 99 * 1024;  // 101,376 B

// Exact 32-bit unsigned division for 1 <= L <= 16384 and 0 <= x < 2^30.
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
// PTX & BF16 helpers (sm_80 / sm_86 / sm_89 / sm_90a / sm_120a safe)
// -----------------------------------------------------------------------------
TC2_WF_DEVI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
TC2_WF_DEVI void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes = 16u) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
TC2_WF_DEVI void cp_async16_nb(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               ::"r"(dst), "l"(src) : "memory");
}
TC2_WF_DEVI void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
TC2_WF_DEVI void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
TC2_WF_DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
TC2_WF_DEVI void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
TC2_WF_DEVI void stsm_x4_t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
               ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
#else
  (void)addr; (void)r0; (void)r1; (void)r2; (void)r3;
#endif
}
TC2_WF_DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
TC2_WF_DEVI uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
TC2_WF_DEVI void sts64(uint32_t a, uint2 v) {
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(a), "r"(v.x), "r"(v.y) : "memory");
}
TC2_WF_DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
TC2_WF_DEVI void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
TC2_WF_DEVI uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
TC2_WF_DEVI void sts32(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v) : "memory");
}
TC2_WF_DEVI void sts16(uint32_t a, uint16_t v) {
  asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(a), "h"(v) : "memory");
}
TC2_WF_DEVI void stg128(void* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
TC2_WF_DEVI void wf_st_u4_ef(void* p, uint4 v) {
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
TC2_WF_DEVI void wf_st_u4_pol(void* p, uint4 v, int ef) {
  if (ef) wf_st_u4_ef(p, v);
  else stg128(p, v);
}
TC2_WF_DEVI void st_cs_u4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
TC2_WF_DEVI void wf_st_u4_cs_pol(void* p, uint4 v, int ef) {
  if (ef) wf_st_u4_ef(p, v);
  else st_cs_u4(p, v);
}
TC2_WF_DEVI void st_cs_u32(void* p, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
TC2_WF_DEVI float safe_inv_kr(const float* kr_ptr) {
  if (kr_ptr == nullptr) return 1.f;
  const float kr = __ldg(kr_ptr);
  return (kr > 0.f) ? (1.f / kr) : 0.f;
}
TC2_WF_DEVI uint4 ldg128(const void* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}
TC2_WF_DEVI uint4 ldg128_cs(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
TC2_WF_DEVI uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
TC2_WF_DEVI float round_bf16f(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
TC2_WF_DEVI float bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
TC2_WF_DEVI float bf16hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
TC2_WF_DEVI uint32_t add_bf16x2_rn(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
#else
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(0x3f803f80u), "r"(b));
  return r;
#endif
}
TC2_WF_DEVI uint32_t bf16_gt0_bit(uint32_t h16) {
  return (((h16 & 0xffffu) - 1u) < 0x7f80u) ? 1u : 0u;
}
TC2_WF_DEVI uint32_t max_bf16x2_zero(uint32_t a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r, z = 0u;
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(z));
  return r;
#else
  uint32_t m_lo = bf16_gt0_bit(a) ? 0x0000ffffu : 0u;
  uint32_t m_hi = bf16_gt0_bit(a >> 16) ? 0xffff0000u : 0u;
  return a & (m_lo | m_hi);
#endif
}
TC2_WF_DEVI float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
TC2_WF_DEVI float sigmoid_f32(float x) {
  return 0.5f + 0.5f * tanh_approx(0.5f * x);
}
TC2_WF_DEVI uint32_t gate_pair(uint32_t o2, uint32_t g2) {
  return pack_bf16(bf16lo(o2) * sigmoid_f32(bf16lo(g2)),
                   bf16hi(o2) * sigmoid_f32(bf16hi(g2)));
}
TC2_WF_DEVI float quad_sum(float v) {
  const unsigned m = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
  return v;
}
TC2_WF_DEVI float half_warp_sum(float v) {
  const unsigned m = 0xffffu << (threadIdx.x & 16u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
  v += __shfl_xor_sync(m, v, 4);
  v += __shfl_xor_sync(m, v, 8);
  return v;
}
TC2_WF_DEVI uint32_t wkmaj(uint32_t row, uint32_t c) {
  return (row >> 1) * 128u + ((((row & 1u) * 4u + c) ^ ((row >> 1) & 7u)) << 4);
}
template <int BM>
TC2_WF_DEVI uint32_t wmmaj(uint32_t row, uint32_t c) {
  return row * (BM * 2u) + ((c ^ (row & 7u)) << 4);
}
TC2_WF_DEVI uint32_t swz64(uint32_t row, uint32_t g) {
  return row * 128u + ((g ^ (row & 7u)) << 4);
}
template <int ROW_CHUNKS>
TC2_WF_DEVI int swz_chunk(int row, int col_chunk) {
  constexpr int kMask = (ROW_CHUNKS >= 8) ? 7 : (ROW_CHUNKS - 1);
  return row * ROW_CHUNKS + (col_chunk ^ (row & kMask));
}
// TriAttn sm_120a exact layout helpers (matching triattn_sm120a_onchip.cuh).
TC2_WF_DEVI int ta_f1_channel(int s) {
  return (s & ~63) + 32 * ((s >> 5) & 1) + 8 * ((s >> 1) & 3) + 2 * ((s >> 3) & 3) + (s & 1);
}
TC2_WF_DEVI uint32_t ta_b1_woff(uint32_t row, uint32_t chunk) {
  return row * 128u + ((chunk ^ (row & 7u)) << 4);
}
TC2_WF_DEVI uint32_t apply_keep_u8_bf16x2(uint32_t packed_pair, uint32_t mask_lo, uint32_t mask_hi, float inv_keep_rate) {
  float out_lo = 0.0f;
  float out_hi = 0.0f;
  if (mask_lo != 0u) out_lo = bf16lo(packed_pair) * inv_keep_rate;
  if (mask_hi != 0u) out_hi = bf16hi(packed_pair) * inv_keep_rate;
  return pack_bf16(out_lo, out_hi);
}
TC2_WF_DEVI uint4 apply_keep_u8_u4(uint4 v, uint2 kv, float inv_kr) {
  return make_uint4(
      apply_keep_u8_bf16x2(v.x, kv.x & 0xffu, kv.x & 0xff00u, inv_kr),
      apply_keep_u8_bf16x2(v.y, (kv.x >> 16) & 0xffu, (kv.x >> 24) & 0xffu, inv_kr),
      apply_keep_u8_bf16x2(v.z, kv.y & 0xffu, kv.y & 0xff00u, inv_kr),
      apply_keep_u8_bf16x2(v.w, (kv.y >> 16) & 0xffu, (kv.y >> 24) & 0xffu, inv_kr));
}
TC2_WF_DEVI size_t tok_to_pad_fd(int t, int L, int Ls, FastDiv fd) {
  if (L == Ls) return static_cast<size_t>(t);
  uint32_t j = 0u;
  const uint32_t i = fd.div_u(static_cast<uint32_t>(t), j);
  return static_cast<size_t>(i) * static_cast<size_t>(Ls) + static_cast<size_t>(j);
}

// =============================================================================
// SEAM 1: TM_out K3 -> TM_in K1 (exact BF16, Z_mid never touches HBM in rec0!)
// =============================================================================
struct Seam1Params {
  // TM_out K3 inputs
  const uint8_t* mask;      // [L] nullable
  const bf* x_tri;          // [128, Ls, Ls] BF16 (compact/padded)
  const bf* z_0;            // [T, 128] BF16
  const bf* wo_out;         // [128, 128] BF16
  const bf* wg_out;         // [128, 128] BF16
  const float* so_out;      // [128] FP32
  const float* eo_out;      // [128] FP32
  const float* sg_out;      // [128] FP32
  const float* eg_out;      // [128] FP32
  const float2* sti_out;    // [T] float2 (TM_out LN_in stats)
  float eps_out_prev;       // TM_out eps_out
  const uint8_t* keep_u8;   // [L, 128] nullable (TM_out dropout)
  const float* kr_ptr;      // device scalar keep_rate nullable
  // Optional TM_out outputs (rec1 tape)
  bf* z_mid_out;            // [T, 128] nullable (nullptr in rec0 / replay -> ZERO HBM write!)
  float2* stw_out_prev;     // [T] nullable (TM_out LN_out stats)
  bf* ps_out_prev;          // [T, 128] nullable (TM_out projected x_tri for rec1 bwd)
  bf* gs_out_prev;          // [T, 128] nullable (TM_out gate logits for rec1 bwd)
  // TM_in K1 inputs
  const bf* w1_in;          // [512, 128] BF16
  const float* vs_in;       // [512] FP32
  const float* vb_in;       // [512] FP32
  float eps_in_next;        // TM_in eps_in
  // TM_in K1 outputs
  float2* stw_in_next;      // [T] nullable (TM_in LN_in stats for TM_in K3!)
  bf* planes_in;            // [256, Ls, Ls] BF16
  int T, L, Ls;
  size_t Ts;
  FastDiv fdL;
  int ef_writes = 0;
};

static constexpr int kSeam1Bm64Smem = 49792;   // 16K(sX) + 16K(sZ) + 16K(sW) + 512(sSt) + 128(s_live) <= 50176 (2 CTAs/SM!)
static constexpr int kSeam1Bm128Smem = 83072;  // 32K(sX) + 32K(sZ) + 16K(sW) + 1024(sSt) + 128(s_live) <= 99K (1 CTA/SM!)
static_assert(kSeam1Bm64Smem * 2 <= kMaxDynSmem99K, "SEAM1 BM=64 fits 2 CTAs/SM");
static_assert(kSeam1Bm128Smem <= kMaxDynSmem99K, "SEAM1 BM=128 fits 99 KiB");

static __global__ void __launch_bounds__(256)
tc2_wf_zero_plane_tail_kernel(bf* __restrict__ planes, int num_ch, int L, int Ls) {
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
        stg128(planes + static_cast<size_t>(ch) * Ts + static_cast<size_t>(row) * Ls + L + cg * 8, zero);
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

template <bool PAD_TAIL>
TC2_WF_DEVI void s1_emit_slab64_bm64(
    uint32_t s_epi, const uint32_t (&w_lo)[2][2], const uint32_t (&w_hi)[2][2],
    bf* planes, int ch_base, int t0, int T, int L, int Ls, size_t Ts, FastDiv fdL,
    int tid, int wm, int wn, int lane, int ef_writes = 0) {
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
  const int g8 = lane >> 2, q = lane & 3;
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
    if (!PAD_TAIL || tok < T) {
      const size_t tp = PAD_TAIL ? tok_to_pad_fd(tok, L, Ls, fdL) : static_cast<size_t>(tok);
      wf_st_u4_pol(planes + static_cast<size_t>(ch_base + ch) * Ts + tp, lds128(s_epi + swz64(ch, tg)), ef_writes);
    }
  }
}

// Exact 2x64 FP32 LN_out(x_tri) reduction matching panres_k3w and trimul_sm120a_k1k3b_fast bit-for-bit.
// Expects x_tri[128 ch, BM tok] already visible in sX (wmmaj<BM>) and 4*BM*4 B free at sRed.
template <int BM>
TC2_WF_DEVI void wf_ln_out_2x64_from_sx(
    uint32_t sX, uint32_t sRed, uint32_t sSt, float eps_out,
    int tid, int& out_tk, int& out_hf, float& out_mean, float& out_rstd) {
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  const bool active = (tid < 2 * BM);
  const int tk = tid & (BM - 1), hf = tid >> (BM == 64 ? 6 : 7);
  const uint32_t tk_grp = static_cast<uint32_t>(tk >> 3);
  const uint32_t tk_off = sX + static_cast<uint32_t>(tk & 7) * 2u;
  auto elem = [&](int kt, int k) {
    const uint32_t ch = static_cast<uint32_t>(kt * 32 + k);
    unsigned short b;
    asm volatile("ld.shared.u16 %0, [%1];\n"
                 : "=h"(b)
                 : "r"(tk_off + wmmaj<BM>(ch, tk_grp)) : "memory");
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
  };
  if (active) {
    float sum = 0.f;
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt)
#pragma unroll
      for (int kr = 0; kr < 16; ++kr) sum += elem(kt, 16 * hf + kr);
    sts32(sRed + static_cast<uint32_t>(hf * BM + tk) * 4u, __float_as_uint(sum));
  }
  __syncthreads();
  float mean = 0.f;
  if (active) {
    mean = (__uint_as_float(lds32(sRed + static_cast<uint32_t>(tk) * 4u)) +
            __uint_as_float(lds32(sRed + static_cast<uint32_t>(BM + tk) * 4u))) * (1.f / 128.f);
    float q2 = 0.f;
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt)
#pragma unroll
      for (int kr = 0; kr < 16; ++kr) {
        const float a = elem(kt, 16 * hf + kr) - mean;
        q2 = fmaf(a, a, q2);
      }
    sts32(sRed + static_cast<uint32_t>(2 * BM + hf * BM + tk) * 4u, __float_as_uint(q2));
  }
  __syncthreads();
  float rstd = 0.f;
  if (active && hf == 0) {
    rstd = rsqrtf((__uint_as_float(lds32(sRed + static_cast<uint32_t>(2 * BM + tk) * 4u)) +
                   __uint_as_float(lds32(sRed + static_cast<uint32_t>(3 * BM + tk) * 4u))) * (1.f / 128.f) + eps_out);
    sts32(sSt + static_cast<uint32_t>(tk) * 4u, __float_as_uint(mean));
    sts32(sSt + static_cast<uint32_t>(BM * 4) + static_cast<uint32_t>(tk) * 4u, __float_as_uint(rstd));
  }
  out_tk = tk;
  out_hf = hf;
  out_mean = mean;
  out_rstd = rstd;
}

template <bool HAS_DROP, bool ADD_RES, bool WRITE_Z_MID, bool PAD_TAIL, bool WRITE_PS_GS = false>
__global__ void __launch_bounds__(256, 2)
tc2_wf_seam1_k3_k1_bm64_kernel(const Seam1Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr uint32_t kSX = 16384u;
  constexpr uint32_t kSZ = 16384u;
  constexpr uint32_t kSWStg = 8192u;  // [128, 32] BF16
  constexpr uint32_t kSW = 2u * kSWStg;
  const uint32_t sX = smem_u32(smem);
  const uint32_t sZ = sX + kSX;
  const uint32_t sW = sZ + kSZ;
  const uint32_t sSt = sW + kSW;  // 512 B: [64] float mu + [64] float rstd (reused for K1!)
  uint8_t* s_live = smem + (kSX + kSZ + kSW + 512u);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, q = lane & 3;
  const int mi = lane >> 3, r8 = lane & 7;
  const int t0 = static_cast<int>(blockIdx.x) * 64;

  // Populate s_live[0..63]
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

  // Overlap: prefetch z_0[64, 128] -> sZ (wkmaj) while loading x_tri[128, 64] -> sX + LN_out(x_tri)!
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, cg = idx & 15, kt = cg >> 2, cc = cg & 3;
    const bool live = s_live[r] != 0u;
    cp_async16(sZ + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, cc),
               p.z_0 + static_cast<size_t>(live ? (t0 + r) : 0) * kD + cg * 8, live ? 16u : 0u);
  }
  cp_async_commit();

  // Load x_tri[128 ch, 64 tok] into sX (wmmaj<64>) using all 256 threads, then compute centered
  // FP32 LN_out(x_tri) via sW scratch using the exact 2x64 reduction order of panres_k3w and
  // trimul_sm120a_k1k3b_fast so S1r0/S1r1 forward and replay match unfused K3 bit-for-bit!
  {
    const int r_in = tid >> 3, cg = tid & 7;  // 32 ch/iter x 4 iters = 128 ch; 8 tok_g (8 tok each = 64 tok)
    const int tok = t0 + cg * 8;
    const bool valid_tok = !PAD_TAIL || (tok < p.T);
    const size_t tp = valid_tok ? (PAD_TAIL ? tok_to_pad_fd(tok, p.L, p.Ls, p.fdL) : static_cast<size_t>(tok)) : 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int ch = it * 32 + r_in;
      const uint4 xv = valid_tok ? __ldg(reinterpret_cast<const uint4*>(p.x_tri + static_cast<size_t>(ch) * p.Ts + tp))
                                 : make_uint4(0u, 0u, 0u, 0u);
      sts128(sX + wmmaj<64>(ch, cg), xv);
    }
    __syncthreads();
    int tk = 0, hf = 0;
    float mu_loc = 0.f, rstd = 0.f;
    wf_ln_out_2x64_from_sx<64>(sX, sW, sSt, p.eps_out_prev, tid, tk, hf, mu_loc, rstd);
    if (hf == 0 && p.stw_out_prev != nullptr && (!PAD_TAIL || (t0 + tk) < p.T)) {
      p.stw_out_prev[t0 + tk] = (s_live[tk] != 0u) ? make_float2(mu_loc, rstd)
                                                   : make_float2(0.f, rsqrtf(p.eps_out_prev));
    }
    __syncthreads();
  }

  // Wait for z_0 cp.async and start streaming wo into sW!
  auto issue_w128_32 = [&](const bf* W, int kt, int slot) {
    const uint32_t dst = sW + static_cast<uint32_t>(slot) * kSWStg;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
      cp_async16_nb(dst + wkmaj(r, c), W + static_cast<size_t>(r) * kD + kt * 32 + c * 8);
    }
    cp_async_commit();
  };

  const int wm3 = warp >> 1;  // 0..3 (16 tok each)
  const int wn3 = warp & 1;   // 0..1 (64 col each)
  uint32_t boff3[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) boff3[kk] = wkmaj(64 * wn3 + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));

  // Wait for z_0 (group 0) after issuing wo kt=0 (group 1)
  issue_w128_32(p.wo_out, 0, 0);

  // K3 Phase 1: accP[8][4] = x_tri[64, 128] @ wo_out[64*wn3:+64, 128]^T
  float accP[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) accP[nt][0] = accP[nt][1] = accP[nt][2] = accP[nt][3] = 0.f;
  int slot = 0;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    cp_async_wait<0>();
    __syncthreads();
    if (kt < 3) issue_w128_32(p.wo_out, kt + 1, slot ^ 1);
    const uint32_t sw = sW + static_cast<uint32_t>(slot) * kSWStg;
    uint32_t af[2][4];
    ldsm_x4_t(af[0], sX + wmmaj<64>(kt * 32 + (mi >> 1) * 8 + r8, 2 * wm3 + (mi & 1)));
    ldsm_x4_t(af[1], sX + wmmaj<64>(kt * 32 + 16 + (mi >> 1) * 8 + r8, 2 * wm3 + (mi & 1)));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bfrag[4];
        ldsm_x4(bfrag, sw + boff3[kk] + static_cast<uint32_t>(np) * 1024u);
        mma16816(accP[2 * np], af[kk], bfrag[0], bfrag[1]);
        mma16816(accP[2 * np + 1], af[kk], bfrag[2], bfrag[3]);
      }
    }
    slot ^= 1;
  }
  __syncthreads();
  // sX is now FREE!

  // K3 Phase 2: accG[8][4] = z_0[64, 128] @ wg_out[64*wn3:+64, 128]^T
  issue_w128_32(p.wg_out, 0, 0);
  float accG[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) accG[nt][0] = accG[nt][1] = accG[nt][2] = accG[nt][3] = 0.f;
  uint32_t aoff_z[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) aoff_z[kk] = wkmaj(16 * wm3 + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
  slot = 0;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    cp_async_wait<0>();
    __syncthreads();
    if (kt < 3) issue_w128_32(p.wg_out, kt + 1, slot ^ 1);
    const uint32_t sa = sZ + static_cast<uint32_t>(kt) * 4096u;
    const uint32_t sw = sW + static_cast<uint32_t>(slot) * kSWStg;
    uint32_t af[2][4];
    ldsm_x4(af[0], sa + aoff_z[0]);
    ldsm_x4(af[1], sa + aoff_z[1]);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bfrag[4];
        ldsm_x4(bfrag, sw + boff3[kk] + static_cast<uint32_t>(np) * 1024u);
        mma16816(accG[2 * np], af[kk], bfrag[0], bfrag[1]);
        mma16816(accG[2 * np + 1], af[kk], bfrag[2], bfrag[3]);
      }
    }
    slot ^= 1;
  }
  __syncthreads();

  // K3 Epilogue: form Z_mid in registers and write DIRECTLY into sX (wkmaj, kt-slabs of 4096 B)!
  // Read z_0 residual straight from sZ (zero HBM reload!).
  {
    const float inv_kr = HAS_DROP ? safe_inv_kr(p.kr_ptr) : 1.f;
    float ro[2], mro[2], ri[2], mri[2];
    bool lv[2];
    uint32_t j_tok[2] = {0u, 0u};
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int lr = 16 * wm3 + g8 + 8 * rh;
      const int tok = t0 + lr;
      lv[rh] = (s_live[lr] != 0u);
      const float mu_o = __uint_as_float(lds32(sSt + static_cast<uint32_t>(lr) * 4u));
      const float rs_o = __uint_as_float(lds32(sSt + 256u + static_cast<uint32_t>(lr) * 4u));
      const float2 si = lv[rh] ? __ldg(p.sti_out + tok) : make_float2(0.f, 0.f);
      ro[rh] = rs_o; mro[rh] = mu_o * rs_o;
      ri[rh] = si.y; mri[rh] = si.x * si.y;
      if constexpr (HAS_DROP) {
        if (lv[rh]) p.fdL.div_u(static_cast<uint32_t>(tok), j_tok[rh]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn3 + 8 * nt + 2 * q;
      const float2 vso = __ldg(reinterpret_cast<const float2*>(p.so_out + col));
      const float2 veo = __ldg(reinterpret_cast<const float2*>(p.eo_out + col));
      const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg_out + col));
      const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg_out + col));
      const uint32_t kt_s = static_cast<uint32_t>(col >> 5);
      const uint32_t cc_s = static_cast<uint32_t>((col >> 3) & 3);
      const uint32_t sub = static_cast<uint32_t>((col >> 1) & 3) * 4u;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int lr = 16 * wm3 + g8 + 8 * rh;
        const uint32_t off_s = kt_s * 4096u + wkmaj(static_cast<uint32_t>(lr), cc_s) + sub;
        const uint32_t z_pk = ADD_RES ? lds32(sZ + off_s) : 0u;
        uint32_t y_pk = 0u, ps_pk = 0u, gs_pk = 0u;
        if (lv[rh]) {
          const float p0 = round_bf16f(fmaf(ro[rh], accP[nt][2 * rh], fmaf(-mro[rh], vso.x, veo.x)));
          const float p1 = round_bf16f(fmaf(ro[rh], accP[nt][2 * rh + 1], fmaf(-mro[rh], vso.y, veo.y)));
          const float g0 = fmaf(ri[rh], accG[nt][2 * rh], fmaf(-mri[rh], vsg.x, veg.x));
          const float g1 = fmaf(ri[rh], accG[nt][2 * rh + 1], fmaf(-mri[rh], vsg.y, veg.y));
          if constexpr (WRITE_PS_GS) {
            ps_pk = pack_bf16(p0, p1);
            gs_pk = pack_bf16(g0, g1);
          }
          uint32_t o_pk = pack_bf16(fmaf(p0, tanh_approx(g0), p0), fmaf(p1, tanh_approx(g1), p1));
          if constexpr (HAS_DROP) {
            const uint16_t k2 = __ldg(reinterpret_cast<const uint16_t*>(p.keep_u8 + static_cast<size_t>(j_tok[rh]) * kD + col));
            o_pk = apply_keep_u8_bf16x2(o_pk, k2 & 0xffu, k2 & 0xff00u, inv_kr);
          }
          y_pk = ADD_RES ? add_bf16x2_rn(z_pk, o_pk) : o_pk;
        }
        sts32(sX + off_s, y_pk);
        if constexpr (WRITE_PS_GS) {
          sts32(sW + off_s, ps_pk);
          if (p.gs_out_prev != nullptr) sts32(sZ + off_s, gs_pk);
        }
      }
    }
  }
  __syncthreads();
  if constexpr (WRITE_PS_GS) {
    const int r_in = tid >> 4, cg = tid & 15, kt = cg >> 2, cc = cg & 3;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 16 + r_in, tok = t0 + r;
      if (!PAD_TAIL || tok < p.T) {
        const uint32_t so = static_cast<uint32_t>(kt) * 4096u + wkmaj(static_cast<uint32_t>(r), static_cast<uint32_t>(cc));
        wf_st_u4_cs_pol(p.ps_out_prev + static_cast<size_t>(tok) * kD + cg * 8, lds128(sW + so), p.ef_writes);
        if (p.gs_out_prev != nullptr) {
          wf_st_u4_cs_pol(p.gs_out_prev + static_cast<size_t>(tok) * kD + cg * 8, lds128(sZ + so), p.ef_writes);
        }
      }
    }
    __syncthreads();
  }

  // From here on, sZ + sW = 32 KiB (4 x 8 KiB slots) is dedicated to K1 weights (slots 0..2) + s_epi (slot 3)!
  const uint32_t sW_k1 = sZ;
  constexpr uint32_t kSWK1Stg = 8192u;
  auto issue_w1 = [&](int slab, int kt, int st_slot) {
    const uint32_t dst = sW_k1 + static_cast<uint32_t>(st_slot) * kSWK1Stg;
    const bf* wb = p.w1_in + static_cast<size_t>(slab * 128) * kD + kt * 32;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
      cp_async16_nb(dst + wkmaj(r, c), wb + static_cast<size_t>(r) * kD + c * 8);
    }
    cp_async_commit();
  };
  // Overlap: start loading W1 slab 0 (kt=0, kt=1) while computing LN(Z_mid) & optional WRITE_Z_MID!
  issue_w1(0, 0, 0);
  issue_w1(0, 1, 1);

  {
    const int r_in = tid >> 4, cg = tid & 15, kt = cg >> 2, cc = cg & 3;
    const float dead_rstd = rsqrtf(p.eps_in_next);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 16 + r_in, tok = t0 + r;
      const bool live = s_live[r] != 0u;
      const uint4 v = live ? lds128(sX + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, cc))
                           : make_uint4(0u, 0u, 0u, 0u);
      if constexpr (WRITE_Z_MID) {
        if (!PAD_TAIL || tok < p.T) {
          wf_st_u4_pol(p.z_mid_out + static_cast<size_t>(tok) * kD + cg * 8, v, p.ef_writes);
        }
      }
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      float vals[8], s = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        vals[2 * i] = bf16lo(w[i]); vals[2 * i + 1] = bf16hi(w[i]);
        s += vals[2 * i] + vals[2 * i + 1];
      }
      const float mean = half_warp_sum(s) * kInvD;
      float sq = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = vals[i] - mean; sq = fmaf(d, d, sq); }
      const float rstd = live ? rsqrtf(half_warp_sum(sq) * kInvD + p.eps_in_next) : dead_rstd;
      if (cg == 0) {
        const float2 sv = live ? make_float2(mean, rstd) : make_float2(0.f, dead_rstd);
        sts64(sSt + static_cast<uint32_t>(r) * 8u, make_uint2(__float_as_uint(sv.x), __float_as_uint(sv.y)));
        if (p.stw_in_next != nullptr && (!PAD_TAIL || tok < p.T)) p.stw_in_next[tok] = sv;
      }
    }
  }
  __syncthreads();

  // K1 Phase: WM=2, WN=4 (32 tok x 32 col per warp) — identical proven 2-CTA/SM K1 ring!
  const int wm = warp >> 2, wn = warp & 3;
  float rs[2][2], mr[2][2], mk[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int lr = 32 * wm + 16 * mt + g8 + 8 * rh;
      mk[mt][rh] = (s_live[lr] != 0u) ? 1.f : 0.f;
      const uint2 u = lds64(sSt + static_cast<uint32_t>(lr) * 8u);
      rs[mt][rh] = __uint_as_float(u.y);
      mr[mt][rh] = __uint_as_float(u.x) * rs[mt][rh];
    }
  }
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
      if (kt < 3) cp_async_wait<1>(); else cp_async_wait<0>();
      __syncthreads();
      if (kt < 2) issue_w1(slab, kt + 2, wr);
      else if (slab < 3) issue_w1(slab + 1, kt - 2, wr);
      const uint32_t sa = sX + static_cast<uint32_t>(kt) * 4096u;
      const uint32_t sw = sW_k1 + static_cast<uint32_t>(rd) * kSWK1Stg;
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
          uint32_t bfrag[4];
          ldsm_x4(bfrag, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            mma16816(acc[mt][2 * np], af[kk][mt], bfrag[0], bfrag[1]);
            mma16816(acc[mt][2 * np + 1], af[kk][mt], bfrag[2], bfrag[3]);
          }
        }
      }
      rd = (rd + 1 == 3) ? 0 : (rd + 1);
      wr = (wr + 1 == 3) ? 0 : (wr + 1);
    }
    __syncthreads();
    const uint32_t s_epi = sW_k1 + static_cast<uint32_t>(wr) * kSWK1Stg;
    uint32_t w_lo[2][2], w_hi[2][2];
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      const int R = slab * 128 + 32 * wn + 16 * np + 2 * q;
      const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs_in + R));
      const float2 sp = __ldg(reinterpret_cast<const float2*>(p.vs_in + R + 8));
      const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb_in + R));
      const float2 bp = __ldg(reinterpret_cast<const float2*>(p.vb_in + R + 8));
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
    s1_emit_slab64_bm64<PAD_TAIL>(s_epi, w_lo, w_hi, p.planes_in, slab * 64, t0, p.T, p.L, p.Ls, p.Ts, p.fdL, tid, wm, wn, lane, p.ef_writes);
    __syncthreads();
  }
  cp_async_wait<0>();
}

// BM=128 variant (1 CTA/SM, 81.1 KiB SMEM — halves Wo/Wg/W1 L2 traffic!)
template <bool PAD_TAIL>
TC2_WF_DEVI void s1_emit_slab64_bm128(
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
    if (!PAD_TAIL || tok < T) {
      const size_t tp = PAD_TAIL ? tok_to_pad_fd(tok, L, Ls, fdL) : static_cast<size_t>(tok);
      wf_st_u4_pol(planes + static_cast<size_t>(ch_base + ch) * Ts + tp,
                   lds128(s_epi + static_cast<uint32_t>(h) * 8192u + swz64(ch, tg)), ef_writes);
    }
  }
}

template <bool HAS_DROP, bool ADD_RES, bool WRITE_Z_MID, bool PAD_TAIL, bool WRITE_PS_GS = false>
__global__ void __launch_bounds__(256, 1)
tc2_wf_seam1_k3_k1_bm128_kernel(const Seam1Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr uint32_t kSX = 32768u;
  constexpr uint32_t kSZ = 32768u;
  constexpr uint32_t kSWStg = 8192u;  // [128, 32] BF16
  constexpr uint32_t kSW = 2u * kSWStg;
  const uint32_t sX = smem_u32(smem);
  const uint32_t sZ = sX + kSX;
  const uint32_t sW = sZ + kSZ;
  const uint32_t sSt = sW + kSW;  // 1024 B
  uint8_t* s_live = smem + (kSX + kSZ + kSW + 1024u);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int mi = lane >> 3, r8 = lane & 7;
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
  __syncthreads();

  // Overlap: prefetch z_0[128, 128] -> sZ while loading x_tri[128, 128] -> sX + LN_out!
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, cg = idx & 15, kt = cg >> 2, cc = cg & 3;
    const bool live = s_live[r] != 0u;
    cp_async16(sZ + static_cast<uint32_t>(kt) * 8192u + wkmaj(r, cc),
               p.z_0 + static_cast<size_t>(live ? (t0 + r) : 0) * kD + cg * 8, live ? 16u : 0u);
  }
  cp_async_commit();

  {
    const int r_in = tid >> 4, cg = tid & 15;
    const int tok = t0 + cg * 8;
    const bool valid_tok = !PAD_TAIL || (tok < p.T);
    const size_t tp = valid_tok ? (PAD_TAIL ? tok_to_pad_fd(tok, p.L, p.Ls, p.fdL) : static_cast<size_t>(tok)) : 0;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int ch = it * 16 + r_in;
      const uint4 xv = valid_tok ? __ldg(reinterpret_cast<const uint4*>(p.x_tri + static_cast<size_t>(ch) * p.Ts + tp))
                                 : make_uint4(0u, 0u, 0u, 0u);
      sts128(sX + wmmaj<128>(ch, cg), xv);
    }
    __syncthreads();
    int tk = 0, hf = 0;
    float mu_loc = 0.f, rstd = 0.f;
    wf_ln_out_2x64_from_sx<128>(sX, sW, sSt, p.eps_out_prev, tid, tk, hf, mu_loc, rstd);
    if (hf == 0 && p.stw_out_prev != nullptr && (!PAD_TAIL || (t0 + tk) < p.T)) {
      p.stw_out_prev[t0 + tk] = (s_live[tk] != 0u) ? make_float2(mu_loc, rstd)
                                                   : make_float2(0.f, rsqrtf(p.eps_out_prev));
    }
    __syncthreads();
  }

  auto issue_w128_32 = [&](const bf* W, int kt, int slot) {
    const uint32_t dst = sW + static_cast<uint32_t>(slot) * kSWStg;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
      cp_async16_nb(dst + wkmaj(r, c), W + static_cast<size_t>(r) * kD + kt * 32 + c * 8);
    }
    cp_async_commit();
  };
  uint32_t boff3[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) boff3[kk] = wkmaj(64 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));

  issue_w128_32(p.wo_out, 0, 0);
  float accP[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
      accP[mt][nt][0] = accP[mt][nt][1] = accP[mt][nt][2] = accP[mt][nt][3] = 0.f;
  int slot = 0;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    cp_async_wait<0>();
    __syncthreads();
    if (kt < 3) issue_w128_32(p.wo_out, kt + 1, slot ^ 1);
    const uint32_t sw = sW + static_cast<uint32_t>(slot) * kSWStg;
    uint32_t af[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
      ldsm_x4_t(af[0][mt], sX + wmmaj<128>(kt * 32 + (mi >> 1) * 8 + r8, 4 * wm + 2 * mt + (mi & 1)));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      if (kk == 0) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
          ldsm_x4_t(af[1][mt], sX + wmmaj<128>(kt * 32 + 16 + (mi >> 1) * 8 + r8, 4 * wm + 2 * mt + (mi & 1)));
      }
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bfrag[4];
        ldsm_x4(bfrag, sw + boff3[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma16816(accP[mt][2 * np], af[kk][mt], bfrag[0], bfrag[1]);
          mma16816(accP[mt][2 * np + 1], af[kk][mt], bfrag[2], bfrag[3]);
        }
      }
    }
    slot ^= 1;
  }
  __syncthreads();

  issue_w128_32(p.wg_out, 0, 0);
  float accG[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
      accG[mt][nt][0] = accG[mt][nt][1] = accG[mt][nt][2] = accG[mt][nt][3] = 0.f;
  uint32_t aoff_z[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) aoff_z[kk] = wkmaj(32 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
  slot = 0;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    cp_async_wait<0>();
    __syncthreads();
    if (kt < 3) issue_w128_32(p.wg_out, kt + 1, slot ^ 1);
    const uint32_t sa = sZ + static_cast<uint32_t>(kt) * 8192u;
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
      for (int np = 0; np < 4; ++np) {
        uint32_t bfrag[4];
        ldsm_x4(bfrag, sw + boff3[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma16816(accG[mt][2 * np], af[kk][mt], bfrag[0], bfrag[1]);
          mma16816(accG[mt][2 * np + 1], af[kk][mt], bfrag[2], bfrag[3]);
        }
      }
    }
    slot ^= 1;
  }
  __syncthreads();

  // Epilogue: Z_mid -> sX (wkmaj, 8192 B per kt slab)
  {
    const float inv_kr = HAS_DROP ? safe_inv_kr(p.kr_ptr) : 1.f;
    float ro[2][2], mro[2][2], ri[2][2], mri[2][2];
    bool lv[2][2];
    uint32_t j_tok[2][2] = {{0u, 0u}, {0u, 0u}};
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int lr = 32 * wm + 16 * mt + g8 + 8 * rh, tok = t0 + lr;
        lv[mt][rh] = (s_live[lr] != 0u);
        const float mu_o = __uint_as_float(lds32(sSt + static_cast<uint32_t>(lr) * 4u));
        const float rs_o = __uint_as_float(lds32(sSt + 512u + static_cast<uint32_t>(lr) * 4u));
        const float2 si = lv[mt][rh] ? __ldg(p.sti_out + tok) : make_float2(0.f, 0.f);
        ro[mt][rh] = rs_o; mro[mt][rh] = mu_o * rs_o;
        ri[mt][rh] = si.y; mri[mt][rh] = si.x * si.y;
        if constexpr (HAS_DROP) {
          if (lv[mt][rh]) p.fdL.div_u(static_cast<uint32_t>(tok), j_tok[mt][rh]);
        }
      }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q;
      const float2 vso = __ldg(reinterpret_cast<const float2*>(p.so_out + col));
      const float2 veo = __ldg(reinterpret_cast<const float2*>(p.eo_out + col));
      const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg_out + col));
      const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg_out + col));
      const uint32_t kt_s = static_cast<uint32_t>(col >> 5);
      const uint32_t cc_s = static_cast<uint32_t>((col >> 3) & 3);
      const uint32_t sub = static_cast<uint32_t>((col >> 1) & 3) * 4u;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int lr = 32 * wm + 16 * mt + g8 + 8 * rh;
          const uint32_t off_s = kt_s * 8192u + wkmaj(static_cast<uint32_t>(lr), cc_s) + sub;
          const uint32_t z_pk = ADD_RES ? lds32(sZ + off_s) : 0u;
          uint32_t y_pk = 0u, ps_pk = 0u, gs_pk = 0u;
          if (lv[mt][rh]) {
            const float p0 = round_bf16f(fmaf(ro[mt][rh], accP[mt][nt][2 * rh], fmaf(-mro[mt][rh], vso.x, veo.x)));
            const float p1 = round_bf16f(fmaf(ro[mt][rh], accP[mt][nt][2 * rh + 1], fmaf(-mro[mt][rh], vso.y, veo.y)));
            const float g0 = fmaf(ri[mt][rh], accG[mt][nt][2 * rh], fmaf(-mri[mt][rh], vsg.x, veg.x));
            const float g1 = fmaf(ri[mt][rh], accG[mt][nt][2 * rh + 1], fmaf(-mri[mt][rh], vsg.y, veg.y));
            if constexpr (WRITE_PS_GS) {
              ps_pk = pack_bf16(p0, p1);
              gs_pk = pack_bf16(g0, g1);
            }
            uint32_t o_pk = pack_bf16(fmaf(p0, tanh_approx(g0), p0), fmaf(p1, tanh_approx(g1), p1));
            if constexpr (HAS_DROP) {
              const uint16_t k2 = __ldg(reinterpret_cast<const uint16_t*>(p.keep_u8 + static_cast<size_t>(j_tok[mt][rh]) * kD + col));
              o_pk = apply_keep_u8_bf16x2(o_pk, k2 & 0xffu, k2 & 0xff00u, inv_kr);
            }
            y_pk = ADD_RES ? add_bf16x2_rn(z_pk, o_pk) : o_pk;
          }
          sts32(sX + off_s, y_pk);
          if constexpr (WRITE_PS_GS) {
            sts32(sZ + off_s, ps_pk);
            if (p.gs_out_prev != nullptr && (!PAD_TAIL || (t0 + lr) < p.T)) {
              st_cs_u32(p.gs_out_prev + static_cast<size_t>(t0 + lr) * kD + col, gs_pk);
            }
          }
        }
    }
  }
  __syncthreads();
  if constexpr (WRITE_PS_GS) {
    const int r_in = tid >> 4, cg = tid & 15, kt = cg >> 2, cc = cg & 3;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = it * 16 + r_in, tok = t0 + r;
      if (!PAD_TAIL || tok < p.T) {
        const uint32_t so = static_cast<uint32_t>(kt) * 8192u + wkmaj(static_cast<uint32_t>(r), static_cast<uint32_t>(cc));
        wf_st_u4_cs_pol(p.ps_out_prev + static_cast<size_t>(tok) * kD + cg * 8, lds128(sZ + so), p.ef_writes);
      }
    }
    __syncthreads();
  }

  // sZ + sW = 48 KiB: use sW_k1 = sZ (16 KiB double-buffered W1 + 16 KiB epi reuse just like K1_ALL512_BM128!)
  const uint32_t sW_k1 = sZ;
  auto issue_w1 = [&](int slab, int kt, int st_slot) {
    const uint32_t dst = sW_k1 + static_cast<uint32_t>(st_slot) * kSWStg;
    const bf* wb = p.w1_in + static_cast<size_t>(slab * 128) * kD + kt * 32;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
      cp_async16_nb(dst + wkmaj(r, c), wb + static_cast<size_t>(r) * kD + c * 8);
    }
    cp_async_commit();
  };
  issue_w1(0, 0, 0);

  {
    const int r_in = tid >> 4, cg = tid & 15, kt = cg >> 2, cc = cg & 3;
    const float dead_rstd = rsqrtf(p.eps_in_next);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = it * 16 + r_in, tok = t0 + r;
      const bool live = s_live[r] != 0u;
      const uint4 v = live ? lds128(sX + static_cast<uint32_t>(kt) * 8192u + wkmaj(r, cc))
                           : make_uint4(0u, 0u, 0u, 0u);
      if constexpr (WRITE_Z_MID) {
        if (!PAD_TAIL || tok < p.T) wf_st_u4_pol(p.z_mid_out + static_cast<size_t>(tok) * kD + cg * 8, v, p.ef_writes);
      }
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      float vals[8], s = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        vals[2 * i] = bf16lo(w[i]); vals[2 * i + 1] = bf16hi(w[i]);
        s += vals[2 * i] + vals[2 * i + 1];
      }
      const float mean = half_warp_sum(s) * kInvD;
      float sq = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = vals[i] - mean; sq = fmaf(d, d, sq); }
      const float rstd = live ? rsqrtf(half_warp_sum(sq) * kInvD + p.eps_in_next) : dead_rstd;
      if (cg == 0) {
        const float2 sv = live ? make_float2(mean, rstd) : make_float2(0.f, dead_rstd);
        sts64(sSt + static_cast<uint32_t>(r) * 8u, make_uint2(__float_as_uint(sv.x), __float_as_uint(sv.y)));
        if (p.stw_in_next != nullptr && (!PAD_TAIL || tok < p.T)) p.stw_in_next[tok] = sv;
      }
    }
  }
  __syncthreads();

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
      if (kt < 3) issue_w1(slab, kt + 1, w_slot ^ 1);
      const uint32_t sa = sX + static_cast<uint32_t>(kt) * 8192u;
      const uint32_t sw = sW_k1 + static_cast<uint32_t>(w_slot) * kSWStg;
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
        for (int np = 0; np < 4; ++np) {
          uint32_t bfrag[4];
          ldsm_x4(bfrag, sw + boff3[kk] + static_cast<uint32_t>(np) * 1024u);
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
    bool lv[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int lr = 32 * wm + 16 * mt + g8 + 8 * rh;
        lv[mt][rh] = (s_live[lr] != 0u);
        const uint2 u = lds64(sSt + static_cast<uint32_t>(lr) * 8u);
        rs[mt][rh] = __uint_as_float(u.y);
        mr[mt][rh] = __uint_as_float(u.x) * rs[mt][rh];
      }
    uint32_t w_lo[2][2][2], w_hi[2][2][2];
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int R = slab * 128 + 64 * wn + 16 * np + 2 * q;
      const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs_in + R));
      const float2 sp = __ldg(reinterpret_cast<const float2*>(p.vs_in + R + 8));
      const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb_in + R));
      const float2 bp = __ldg(reinterpret_cast<const float2*>(p.vb_in + R + 8));
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        uint32_t pk[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          if (lv[mt][rh]) {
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
    s1_emit_slab64_bm128<PAD_TAIL>(sW_k1, w_lo, w_hi, p.planes_in, slab * 64, t0, p.T, p.L, p.Ls, p.Ts, p.fdL, tid, wm, wn, lane, p.ef_writes);
    __syncthreads();
    if (slab < 3) { w_slot = 0; issue_w1(slab + 1, 0, 0); }
  }
}

// =============================================================================
// SEAM 2: TA_end F3 -> PairTransition (exact BF16, Z_ta stays in SMEM!)
//   Processes contiguous module-frame rows drow = blockIdx.x * BM + lr so
//   Z_in, Z_ta_out, Z_out, relu_mask_u32, ln_stats_out, keep_u8 are ALL
//   100% coalesced! O [4, L, L, 32] & G [T, 128] read full 64B/256B cache lines.
// =============================================================================
struct Seam2Params {
  // TA_end F3 inputs
  const bf* o;                  // [4, L, L, 32] compact attention frame
  const bf* g;                  // [T, 128] attention frame
  const bf* wo;                 // [128, 128] BF16 (Ariax Bio f1_channel order)
  const bf* bo_bf16;            // [128] BF16 nullable
  const bf* res;                // [T, 128] module frame nullable (Z_in)
  const uint8_t* seq_mask;      // [L] nullable
  const uint8_t* keep_u8;       // [L, 128] nullable (indexed by bc = tr ? i : j)
  const float* kr_ptr;          // device scalar keep_rate nullable
  // Optional Z_ta write (rec1 tape — written ONCE, never re-read!)
  bf* z_ta_out;                 // [T, 128] module frame nullable
  // PairTransition inputs
  const float* ln_scale;        // [128] FP32
  const float* ln_offset;       // [128] FP32
  const bf* w1;                 // [128, 512] BF16 Haiku [in, out]
  const float* b1;              // [512] FP32
  const bf* w2;                 // [512, 128] BF16 Haiku [in, out]
  const float* b2;              // [128] FP32
  // PairTransition outputs
  bf* z_out;                    // [T, 128] module frame
  uint32_t* relu_mask_u32;      // [T, 16] nullable
  float* tape_ln_stats_out;     // [T, 2] nullable
  int64_t T;
  int L, transposed;
  float eps;
  FastDiv fdL;
};

// Weight-addressing helpers matching triattn_sm120a_onchip.cuh:
// Wo loaded into sb as: row_s = i>>4 (0..127), col_s = i&15 (0..15)
//   dst = sb + row_s*256 + ((col_s ^ ((row_s & 1) << 2)) << 4), src = wo + f1_channel(row_s)*128 + col_s*8
// Warp read: wb[kb] = sb + w32_off(g8, 4*kb + q4) + h_o * 8 * 8 * 256
TC2_WF_DEVI uint32_t f3_w32_off(int r, int c) {
  return static_cast<uint32_t>(r) * 256u + (static_cast<uint32_t>(c ^ ((r & 1) << 2)) << 4);
}
TC2_WF_DEVI uint32_t f3_wb_off(int g8, int c) {
  return static_cast<uint32_t>(g8) * 256u + (static_cast<uint32_t>(c ^ ((g8 & 1) << 2)) << 4);
}

template <int BM, int BH, bool DROP, bool SAVE_MASK, bool WRITE_STATS, bool WRITE_Z_TA, int MIN_BLOCKS>
__global__ void __launch_bounds__((BM / 16) * 32, MIN_BLOCKS)
tc2_wf_seam2_f3_pt_kernel(const Seam2Params p) {
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  static_assert(BH == 32, "BH must be 32");
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kChunksC = kD / 8;     // 16
  constexpr int kChunksH = BH / 8;     // 4
  constexpr int kHSteps = kH / BH;     // 16
  constexpr int kNTilesH = BH / 8;     // 4
  constexpr int kNTilesC = kD / 8;     // 16
  constexpr int kKTilesH = BH / 16;    // 2
  constexpr int kW1Chunks = kD * kChunksH;   // 512 (8 KiB)
  constexpr int kW2Chunks = BH * kChunksC;   // 512 (8 KiB)

  // SMEM layout:
  //   BM=64:  sX_raw(16K) + sX_ln(16K) + sW1(8K) + sW2(8K) + sBo(512B) = 49,664 B <= 50,176 B (2 CTAs/SM!)
  //   BM=128: sX_raw(32K) + sX_ln(32K) + sW1(8K) + sW2(8K) + sBo(512B) = 82,432 B <= 99 KiB (1 CTA/SM!)
  // During F3, sX_ln (first 32 KiB = sX_ln + sW1 + sW2 on BM=64, or just sX_ln on BM=128!) holds Wo[128,128]!
  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sX_raw = reinterpret_cast<uint4*>(smem_raw);
  uint4* sX_ln  = sX_raw + BM * kChunksC;
  uint4* sW1    = sX_ln + BM * kChunksC;
  uint4* sW2    = sW1 + kW1Chunks;
  float* bo_s   = reinterpret_cast<float*>(sW2 + kW2Chunks);
  const uint32_t sb_wo = smem_u32(sX_ln);  // >= 32 KiB contiguous!

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g8 = lane >> 2;
  const int q4 = lane & 3;
  const unsigned L = static_cast<unsigned>(p.L);
  const size_t LL = static_cast<size_t>(L) * static_cast<size_t>(L);
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int row_lo_loc = warp_id * 16 + g8;
  const int row_hi_loc = row_lo_loc + 8;

  // --- Phase 1: Load Wo[128, 128] (32 KiB) & bo_bf16[128] ---
  for (int i = tid; i < 128 * 16; i += kThreads) {
    const int r = i >> 4, c = i & 15;
    cp_async16_nb(sb_wo + f3_w32_off(r, c),
                  p.wo + static_cast<size_t>(ta_f1_channel(r)) * 128u + c * 8);
  }
  for (int i = tid; i < 128; i += kThreads) {
    bo_s[i] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[i]) : 0.f;
  }
  cp_async_commit();

  // Precompute module-frame row coordinates for this warp's 2 rows (g8 and g8+8)
  size_t drow_h[2], tk_h[2];
  unsigned bc_h[2];
  bool valid_h[2], live_h[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int64_t drow = row_base + row_lo_loc + 8 * hh;
    drow_h[hh] = static_cast<size_t>(drow);
    valid_h[hh] = (drow < p.T);
    if (valid_h[hh]) {
      uint32_t j_m = 0u;
      const uint32_t i_m = p.fdL.div_u(static_cast<uint32_t>(drow), j_m);
      live_h[hh] = (!p.seq_mask) || (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
      tk_h[hh] = p.transposed ? (static_cast<size_t>(j_m) * L + i_m) : drow_h[hh];
      bc_h[hh] = p.transposed ? i_m : j_m;
    } else {
      live_h[hh] = false;
      tk_h[hh] = 0u;
      bc_h[hh] = 0u;
    }
  }

  // Load & gate O[4, L, L, 32] * sigmoid(G[T, 128]) directly into registers (a[8][4])!
  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (live_h[hh]) {
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 ov = ldg128(p.o + (static_cast<size_t>(kb) * LL + tk_h[hh]) * 32u + 8 * q4);
        const uint4 gv = ldg128(p.g + tk_h[hh] * 128u + 32 * kb + 8 * q4);
        a[2 * kb][hh]         = gate_pair(ov.x, gv.x);
        a[2 * kb][2 + hh]     = gate_pair(ov.y, gv.y);
        a[2 * kb + 1][hh]     = gate_pair(ov.z, gv.z);
        a[2 * kb + 1][2 + hh] = gate_pair(ov.w, gv.w);
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < 4; ++kb)
        a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
    }
  }

  cp_async_wait<0>();
  __syncthreads();

  // --- Phase 2: F3 GEMM (a @ Wo^T + bo), keep_u8 drop, + res -> sX_raw (swz_chunk<16>) ---
  uint32_t wb[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb[kb] = f3_wb_off(g8, 4 * kb + q4);
  const float inv_kr = DROP ? safe_inv_kr(p.kr_ptr) : 1.f;

#pragma unroll
  for (int h_o = 0; h_o < 2; ++h_o) {
    float acc[8][4];
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = h_o * 2 + ogi;
      const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
      const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
      acc[4 * ogi + 0][0] = acc[4 * ogi + 0][2] = b0.x; acc[4 * ogi + 0][1] = acc[4 * ogi + 0][3] = b0.y;
      acc[4 * ogi + 1][0] = acc[4 * ogi + 1][2] = b0.z; acc[4 * ogi + 1][1] = acc[4 * ogi + 1][3] = b0.w;
      acc[4 * ogi + 2][0] = acc[4 * ogi + 2][2] = b1.x; acc[4 * ogi + 2][1] = acc[4 * ogi + 2][3] = b1.y;
      acc[4 * ogi + 3][0] = acc[4 * ogi + 3][2] = b1.z; acc[4 * ogi + 3][1] = acc[4 * ogi + 3][3] = b1.w;
    }
    const uint32_t w_half = sb_wo + static_cast<uint32_t>(h_o * 8 * 8 * 256);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint4 bc = lds128(w_half + wb[kb] + static_cast<uint32_t>(nt) * 8u * 256u);
        mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int lr = row_lo_loc + 8 * hh;
#pragma unroll
      for (int ogi = 0; ogi < 2; ++ogi) {
        const int og = h_o * 2 + ogi;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (live_h[hh]) {
          v.x = pack_bf16(acc[4 * ogi + 0][2 * hh], acc[4 * ogi + 0][2 * hh + 1]);
          v.y = pack_bf16(acc[4 * ogi + 1][2 * hh], acc[4 * ogi + 1][2 * hh + 1]);
          v.z = pack_bf16(acc[4 * ogi + 2][2 * hh], acc[4 * ogi + 2][2 * hh + 1]);
          v.w = pack_bf16(acc[4 * ogi + 3][2 * hh], acc[4 * ogi + 3][2 * hh + 1]);
          if constexpr (DROP) {
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(bc_h[hh]) * 128u + 32 * og + 8 * q4));
            v = apply_keep_u8_u4(v, kv, inv_kr);
          }
          if (p.res != nullptr) {
            const uint4 rv = ldg128(p.res + drow_h[hh] * 128u + 32 * og + 8 * q4);
            v = make_uint4(add_bf16x2_rn(rv.x, v.x), add_bf16x2_rn(rv.y, v.y),
                           add_bf16x2_rn(rv.z, v.z), add_bf16x2_rn(rv.w, v.w));
          }
        }
        sX_raw[swz_chunk<kChunksC>(lr, 4 * og + q4)] = v;
      }
    }
  }
  __syncthreads();

  // --- Phase 3: Prefetch PT W1[0] into sW1 (overlapping optional WRITE_Z_TA + LN(Z_ta)!) ---
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.w2);
  const int w1_g_stride = kH / 8;  // 64 uint4
#pragma unroll
  for (int idx = tid; idx < kW1Chunks; idx += kThreads) {
    const int k = idx / kChunksH;
    const int n8 = idx & (kChunksH - 1);
    cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(k, n8)]), w1_g4 + k * w1_g_stride + n8);
  }
  cp_async_commit();

  if constexpr (WRITE_Z_TA) {
    for (int idx = tid; idx < BM * kChunksC; idx += kThreads) {
      const int r_loc = idx / kChunksC;
      const int c8 = idx & (kChunksC - 1);
      const int64_t drow = row_base + r_loc;
      if (drow < p.T) {
        st_cs_u4(p.z_ta_out + drow * kD + c8 * 8, sX_raw[swz_chunk<kChunksC>(r_loc, c8)]);
      }
    }
  }

  // Exact per-warp FP32 LayerNorm (centered variance) reading sX_raw -> writing sX_ln!
  {
    float sum_lo = 0.0f, sum_hi = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + q4;
      const uint4 vlo = sX_raw[swz_chunk<kChunksC>(row_lo_loc, c8)];
      const uint4 vhi = sX_raw[swz_chunk<kChunksC>(row_hi_loc, c8)];
      sum_lo += bf16lo(vlo.x) + bf16hi(vlo.x) + bf16lo(vlo.y) + bf16hi(vlo.y)
              + bf16lo(vlo.z) + bf16hi(vlo.z) + bf16lo(vlo.w) + bf16hi(vlo.w);
      sum_hi += bf16lo(vhi.x) + bf16hi(vhi.x) + bf16lo(vhi.y) + bf16hi(vhi.y)
              + bf16lo(vhi.z) + bf16hi(vhi.z) + bf16lo(vhi.w) + bf16hi(vhi.w);
    }
    const float mean_lo = live_h[0] ? (quad_sum(sum_lo) * kInvD) : 0.0f;
    const float mean_hi = live_h[1] ? (quad_sum(sum_hi) * kInvD) : 0.0f;
    float var_lo = 0.0f, var_hi = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + q4;
      const uint4 vlo = sX_raw[swz_chunk<kChunksC>(row_lo_loc, c8)];
      const uint4 vhi = sX_raw[swz_chunk<kChunksC>(row_hi_loc, c8)];
      const uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
      const uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float dl0 = bf16lo(pl[e]) - mean_lo, dl1 = bf16hi(pl[e]) - mean_lo;
        const float dh0 = bf16lo(ph[e]) - mean_hi, dh1 = bf16hi(ph[e]) - mean_hi;
        var_lo = fmaf(dl0, dl0, fmaf(dl1, dl1, var_lo));
        var_hi = fmaf(dh0, dh0, fmaf(dh1, dh1, var_hi));
      }
    }
    const float rstd_lo = live_h[0] ? rsqrtf(quad_sum(var_lo) * kInvD + p.eps) : 0.0f;
    const float rstd_hi = live_h[1] ? rsqrtf(quad_sum(var_hi) * kInvD + p.eps) : 0.0f;

    if constexpr (WRITE_STATS) {
      if (q4 == 0 && p.tape_ln_stats_out != nullptr) {
        if (valid_h[0]) *reinterpret_cast<float2*>(p.tape_ln_stats_out + drow_h[0] * 2) = live_h[0] ? make_float2(mean_lo, rstd_lo) : make_float2(0.f, 0.f);
        if (valid_h[1]) *reinterpret_cast<float2*>(p.tape_ln_stats_out + drow_h[1] * 2) = live_h[1] ? make_float2(mean_hi, rstd_hi) : make_float2(0.f, 0.f);
      }
    }

    const float4* sc4 = reinterpret_cast<const float4*>(p.ln_scale);
    const float4* of4 = reinterpret_cast<const float4*>(p.ln_offset);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + q4;
      const uint4 vlo = sX_raw[swz_chunk<kChunksC>(row_lo_loc, c8)];
      const uint4 vhi = sX_raw[swz_chunk<kChunksC>(row_hi_loc, c8)];
      const uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
      const uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
      const float4 s0 = __ldg(sc4 + c8 * 2 + 0), s1 = __ldg(sc4 + c8 * 2 + 1);
      const float4 o0 = __ldg(of4 + c8 * 2 + 0), o1 = __ldg(of4 + c8 * 2 + 1);
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
      uint32_t out_lo[4], out_hi[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        out_lo[e] = pack_bf16(
            live_h[0] ? ((bf16lo(pl[e]) - mean_lo) * rstd_lo * sv[2 * e] + ov[2 * e]) : 0.f,
            live_h[0] ? ((bf16hi(pl[e]) - mean_lo) * rstd_lo * sv[2 * e + 1] + ov[2 * e + 1]) : 0.f);
        out_hi[e] = pack_bf16(
            live_h[1] ? ((bf16lo(ph[e]) - mean_hi) * rstd_hi * sv[2 * e] + ov[2 * e]) : 0.f,
            live_h[1] ? ((bf16hi(ph[e]) - mean_hi) * rstd_hi * sv[2 * e + 1] + ov[2 * e + 1]) : 0.f);
      }
      sX_ln[swz_chunk<kChunksC>(row_lo_loc, c8)] = make_uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]);
      sX_ln[swz_chunk<kChunksC>(row_hi_loc, c8)] = make_uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  // --- Phase 4: Exact PairTransition (16 steps x BH=32) ---
  const int lm_r = lane & 15;
  const int lm_x_c8 = lane >> 4;
  const int lm_b_r2 = lane & 15;
  const int lm_b_n8 = lane >> 4;
  float acc_y[kNTilesC][4];
#pragma unroll
  for (int n = 0; n < kNTilesC; ++n) acc_y[n][0] = acc_y[n][1] = acc_y[n][2] = acc_y[n][3] = 0.f;

#pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH;
#pragma unroll
    for (int idx = tid; idx < kW2Chunks; idx += kThreads) {
      const int k = idx / kChunksC;
      const int n8 = idx & (kChunksC - 1);
      cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(k, n8)]), w2_g4 + (h0 + k) * kChunksC + n8);
    }
    cp_async_commit();

    float acc_h[kNTilesH][4];
#pragma unroll
    for (int j = 0; j < kNTilesH; ++j) acc_h[j][0] = acc_h[j][1] = acc_h[j][2] = acc_h[j][3] = 0.f;
#pragma unroll
    for (int k16 = 0; k16 < (kD / 16); ++k16) {
      uint32_t af[4];
      ldsm_x4(af, smem_u32(&sX_ln[swz_chunk<kChunksC>(warp_id * 16 + lm_r, k16 * 2 + lm_x_c8)]));
#pragma unroll
      for (int np = 0; np < (BH / 16); ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW1[swz_chunk<kChunksH>(k16 * 16 + lm_b_r2, np * 2 + lm_b_n8)]));
        mma16816(acc_h[np * 2 + 0], af, bp[0], bp[1]);
        mma16816(acc_h[np * 2 + 1], af, bp[2], bp[3]);
      }
    }

    uint32_t h_bf16[kKTilesH][4];
    uint32_t mask_lo = 0u, mask_hi = 0u;
#pragma unroll
    for (int j = 0; j < kNTilesH; ++j) {
      const int c0 = h0 + j * 8 + 2 * q4;
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b1 + c0));
      const uint32_t bb = pack_bf16(bv.x, bv.y);
      const uint32_t p_lo = add_bf16x2_rn(pack_bf16(acc_h[j][0], acc_h[j][1]), bb);
      const uint32_t p_hi = add_bf16x2_rn(pack_bf16(acc_h[j][2], acc_h[j][3]), bb);
      if constexpr (SAVE_MASK) {
        const int bit_base = j * 8 + 2 * q4;
        mask_lo |= (bf16_gt0_bit(p_lo) << bit_base) | (bf16_gt0_bit(p_lo >> 16) << (bit_base + 1));
        mask_hi |= (bf16_gt0_bit(p_hi) << bit_base) | (bf16_gt0_bit(p_hi >> 16) << (bit_base + 1));
      }
      const int kt = j >> 1;
      if ((j & 1) == 0) { h_bf16[kt][0] = max_bf16x2_zero(p_lo); h_bf16[kt][1] = max_bf16x2_zero(p_hi); }
      else              { h_bf16[kt][2] = max_bf16x2_zero(p_lo); h_bf16[kt][3] = max_bf16x2_zero(p_hi); }
    }
    if constexpr (SAVE_MASK) {
      mask_lo |= __shfl_xor_sync(0xffffffffu, mask_lo, 1); mask_lo |= __shfl_xor_sync(0xffffffffu, mask_lo, 2);
      mask_hi |= __shfl_xor_sync(0xffffffffu, mask_hi, 1); mask_hi |= __shfl_xor_sync(0xffffffffu, mask_hi, 2);
      if (q4 == 0 && p.relu_mask_u32 != nullptr) {
        const int wc = h0 >> 5;
        if (valid_h[0]) p.relu_mask_u32[drow_h[0] * kMaskWords + wc] = live_h[0] ? mask_lo : 0u;
        if (valid_h[1]) p.relu_mask_u32[drow_h[1] * kMaskWords + wc] = live_h[1] ? mask_hi : 0u;
      }
    }

    cp_async_wait<0>();
    __syncthreads();
    if (hs + 1 < kHSteps) {
      const int n8_base = ((hs + 1) * BH) >> 3;
#pragma unroll
      for (int idx = tid; idx < kW1Chunks; idx += kThreads) {
        const int k = idx / kChunksH;
        const int n8 = idx & (kChunksH - 1);
        cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(k, n8)]), w1_g4 + k * w1_g_stride + n8_base + n8);
      }
      cp_async_commit();
    }

#pragma unroll
    for (int kt = 0; kt < kKTilesH; ++kt) {
      const int w_k = kt * 16 + lm_b_r2;
#pragma unroll
      for (int np = 0; np < (kD / 16); ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW2[swz_chunk<kChunksC>(w_k, np * 2 + lm_b_n8)]));
        mma16816(acc_y[np * 2 + 0], h_bf16[kt], bp[0], bp[1]);
        mma16816(acc_y[np * 2 + 1], h_bf16[kt], bp[2], bp[3]);
      }
    }
    if (hs + 1 < kHSteps) {
      cp_async_wait<0>();
      __syncthreads();
    }
  }

  // --- Phase 5: Epilogue: b2 + acc_y + Z_ta (from sX_raw!) -> z_out (coalesced uint4 streaming!) ---
  __syncthreads();
#pragma unroll
  for (int n = 0; n < kNTilesC; ++n) {
    const int col = n * 8 + 2 * q4;
    const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b2 + col));
    const uint32_t bb = pack_bf16(bv.x, bv.y);
    *(reinterpret_cast<uint32_t*>(&sX_ln[swz_chunk<kChunksC>(row_lo_loc, n)]) + q4) =
        add_bf16x2_rn(pack_bf16(acc_y[n][0], acc_y[n][1]), bb);
    *(reinterpret_cast<uint32_t*>(&sX_ln[swz_chunk<kChunksC>(row_hi_loc, n)]) + q4) =
        add_bf16x2_rn(pack_bf16(acc_y[n][2], acc_y[n][3]), bb);
  }
  __syncthreads();

#pragma unroll
  for (int idx = tid; idx < BM * kChunksC; idx += kThreads) {
    const int r_loc = idx / kChunksC;
    const int64_t drow = row_base + r_loc;
    if (drow >= p.T) continue;
    const int c8 = idx & (kChunksC - 1);
    uint32_t i_m = 0u, j_m = 0u;
    bool live = true;
    if (p.seq_mask != nullptr) {
      i_m = p.fdL.div_u(static_cast<uint32_t>(drow), j_m);
      live = (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
    }
    uint4 ov = make_uint4(0u, 0u, 0u, 0u);
    if (live) {
      const uint4 pv = sX_ln[swz_chunk<kChunksC>(r_loc, c8)];
      const uint4 rv = sX_raw[swz_chunk<kChunksC>(r_loc, c8)];
      ov.x = add_bf16x2_rn(rv.x, pv.x);
      ov.y = add_bf16x2_rn(rv.y, pv.y);
      ov.z = add_bf16x2_rn(rv.z, pv.z);
      ov.w = add_bf16x2_rn(rv.w, pv.w);
    }
    st_cs_u4(p.z_out + drow * kD + c8 * 8, ov);
  }
}

// =============================================================================
// SEAM 2 v2 (rec0): BM=64, BH=32, 256 thr, 49,664 B -> 2 CTAs/SM, 16 warps/SM!
//   2x warp occupancy vs v1 BM64 (128 thr): F3 split-N (h_o=0,1), PT split-N W2
//   (h_o=0 owns acc_y[0..63], h_o=1 owns acc_y[64..127] -> 16 fewer regs/thr!)
//   with ZERO Z_ta HBM read OR write!
// =============================================================================
template <bool DROP, bool SAVE_MASK, bool WRITE_STATS>
__global__ void __launch_bounds__(256, 2)
tc2_wf_seam2_f3_pt_r0_bm64_256t_kernel(const Seam2Params p) {
  constexpr int BM = 64;
  constexpr int BH = 32;
  constexpr int kThreads = 256;
  constexpr int kChunksC = kD / 8;    // 16
  constexpr int kChunksH = BH / 8;    // 4
  constexpr int kHSteps = kH / BH;    // 16
  constexpr int kW1Chunks = kD * kChunksH;  // 512 (8 KiB)
  constexpr int kW2Chunks = BH * kChunksC;  // 512 (8 KiB)

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sX_raw = reinterpret_cast<uint4*>(smem_raw);       // 16 KiB
  uint4* sX_ln  = sX_raw + BM * kChunksC;                   // 16 KiB
  uint4* sW1    = sX_ln + BM * kChunksC;                    //  8 KiB
  uint4* sW2    = sW1 + kW1Chunks;                          //  8 KiB
  float* bo_s   = reinterpret_cast<float*>(sW2 + kW2Chunks);// 512 B
  const uint32_t sb_wo = smem_u32(sX_ln);

  const int tid = threadIdx.x;
  const int warp_all = tid >> 5;
  const int h_o = warp_all >> 2;   // 0 or 1
  const int warp = warp_all & 3;   // 0..3 (16 rows/warp)
  const int lane = tid & 31;
  const int g8 = lane >> 2;
  const int q4 = lane & 3;
  const unsigned L = static_cast<unsigned>(p.L);
  const size_t LL = static_cast<size_t>(L) * static_cast<size_t>(L);
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int row_lo_loc = warp * 16 + g8;
  const int row_hi_loc = row_lo_loc + 8;

  for (int i = tid; i < 128 * 16; i += kThreads) {
    const int r = i >> 4, c = i & 15;
    cp_async16_nb(sb_wo + f3_w32_off(r, c),
                  p.wo + static_cast<size_t>(ta_f1_channel(r)) * 128u + c * 8);
  }
  if (tid < 128) bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
  cp_async_commit();

  size_t drow_h[2], tk_h[2];
  unsigned bc_h[2];
  bool valid_h[2], live_h[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int64_t drow = row_base + row_lo_loc + 8 * hh;
    drow_h[hh] = static_cast<size_t>(drow);
    valid_h[hh] = (drow < p.T);
    if (valid_h[hh]) {
      uint32_t j_m = 0u;
      const uint32_t i_m = p.fdL.div_u(static_cast<uint32_t>(drow), j_m);
      live_h[hh] = (!p.seq_mask) || (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
      tk_h[hh] = p.transposed ? (static_cast<size_t>(j_m) * L + i_m) : drow_h[hh];
      bc_h[hh] = p.transposed ? i_m : j_m;
    } else {
      live_h[hh] = false; tk_h[hh] = 0u; bc_h[hh] = 0u;
    }
  }

  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (live_h[hh]) {
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 ov = ldg128(p.o + (static_cast<size_t>(kb) * LL + tk_h[hh]) * 32u + 8 * q4);
        const uint4 gv = ldg128(p.g + tk_h[hh] * 128u + 32 * kb + 8 * q4);
        a[2 * kb][hh] = gate_pair(ov.x, gv.x); a[2 * kb][2 + hh] = gate_pair(ov.y, gv.y);
        a[2 * kb + 1][hh] = gate_pair(ov.z, gv.z); a[2 * kb + 1][2 + hh] = gate_pair(ov.w, gv.w);
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < 4; ++kb)
        a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  // Parallel split-N F3 (ALL 8 warps active!)
  uint32_t wb[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb[kb] = f3_wb_off(g8, 4 * kb + q4);
  const float inv_kr = DROP ? safe_inv_kr(p.kr_ptr) : 1.f;
  float acc[8][4];
#pragma unroll
  for (int ogi = 0; ogi < 2; ++ogi) {
    const int og = h_o * 2 + ogi;
    const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
    const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
    acc[4 * ogi + 0][0] = acc[4 * ogi + 0][2] = b0.x; acc[4 * ogi + 0][1] = acc[4 * ogi + 0][3] = b0.y;
    acc[4 * ogi + 1][0] = acc[4 * ogi + 1][2] = b0.z; acc[4 * ogi + 1][1] = acc[4 * ogi + 1][3] = b0.w;
    acc[4 * ogi + 2][0] = acc[4 * ogi + 2][2] = b1.x; acc[4 * ogi + 2][1] = acc[4 * ogi + 2][3] = b1.y;
    acc[4 * ogi + 3][0] = acc[4 * ogi + 3][2] = b1.z; acc[4 * ogi + 3][1] = acc[4 * ogi + 3][3] = b1.w;
  }
  const uint32_t w_half = sb_wo + static_cast<uint32_t>(h_o * 8 * 8 * 256);
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const uint4 bc = lds128(w_half + wb[kb] + static_cast<uint32_t>(nt) * 8u * 256u);
      mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
      mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int lr = row_lo_loc + 8 * hh;
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = h_o * 2 + ogi;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (live_h[hh]) {
        v.x = pack_bf16(acc[4 * ogi + 0][2 * hh], acc[4 * ogi + 0][2 * hh + 1]);
        v.y = pack_bf16(acc[4 * ogi + 1][2 * hh], acc[4 * ogi + 1][2 * hh + 1]);
        v.z = pack_bf16(acc[4 * ogi + 2][2 * hh], acc[4 * ogi + 2][2 * hh + 1]);
        v.w = pack_bf16(acc[4 * ogi + 3][2 * hh], acc[4 * ogi + 3][2 * hh + 1]);
        if constexpr (DROP) {
          const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(bc_h[hh]) * 128u + 32 * og + 8 * q4));
          v = apply_keep_u8_u4(v, kv, inv_kr);
        }
        if (p.res != nullptr) {
          const uint4 rv = ldg128(p.res + drow_h[hh] * 128u + 32 * og + 8 * q4);
          v = make_uint4(add_bf16x2_rn(rv.x, v.x), add_bf16x2_rn(rv.y, v.y),
                         add_bf16x2_rn(rv.z, v.z), add_bf16x2_rn(rv.w, v.w));
        }
      }
      sX_raw[swz_chunk<kChunksC>(lr, 4 * og + q4)] = v;
    }
  }
  __syncthreads();

  // Prefetch W1[0] + W2[0] overlapping LN(Z_ta) (256 threads load 8K+8K in 2 ops/thr!)
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.w2);
  const int w1_g_stride = kH / 8;
#pragma unroll
  for (int idx = tid; idx < kW1Chunks; idx += kThreads)
    cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * w1_g_stride + (idx & (kChunksH - 1)));
#pragma unroll
  for (int idx = tid; idx < kW2Chunks; idx += kThreads)
    cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (idx / kChunksC) * kChunksC + (idx & (kChunksC - 1)));
  cp_async_commit();

  // Half-warp coalesced LN(Z_ta) using all 256 threads (16 rows/iter x 4 = 64 rows!)
  {
    const int ln_c8 = tid & 15, ln_r0 = tid >> 4;
    const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(p.ln_scale) + ln_c8 * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(p.ln_scale) + ln_c8 * 2 + 1);
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(p.ln_offset) + ln_c8 * 2 + 0);
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(p.ln_offset) + ln_c8 * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
    for (int rr = ln_r0; rr < BM; rr += 16) {
      const int64_t rg = row_base + rr;
      bool ok = (rg < p.T);
      if (ok && p.seq_mask != nullptr) {
        uint32_t jm = 0u; const uint32_t im = p.fdL.div_u(static_cast<uint32_t>(rg), jm);
        ok = (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0);
      }
      if (!ok) {
        sX_ln[swz_chunk<kChunksC>(rr, ln_c8)] = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (WRITE_STATS) { if (rg < p.T && ln_c8 == 0 && p.tape_ln_stats_out) *reinterpret_cast<float2*>(p.tape_ln_stats_out + rg * 2) = make_float2(0.f, 0.f); }
        continue;
      }
      const uint4 xv = sX_raw[swz_chunk<kChunksC>(rr, ln_c8)];
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      float xf[8], sum = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] = ((e & 1) == 0) ? bf16lo(xp[e >> 1]) : bf16hi(xp[e >> 1]); sum += xf[e]; }
      sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
      sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
      const float mean = sum * kInvD;
      float var = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] -= mean; var = fmaf(xf[e], xf[e], var); }
      var += __shfl_xor_sync(hw_mask, var, 1); var += __shfl_xor_sync(hw_mask, var, 2);
      var += __shfl_xor_sync(hw_mask, var, 4); var += __shfl_xor_sync(hw_mask, var, 8);
      const float rstd = rsqrtf(var * kInvD + p.eps);
      if constexpr (WRITE_STATS) { if (ln_c8 == 0 && p.tape_ln_stats_out) *reinterpret_cast<float2*>(p.tape_ln_stats_out + rg * 2) = make_float2(mean, rstd); }
      uint4 out4;
      out4.x = pack_bf16(xf[0] * rstd * sv[0] + ov[0], xf[1] * rstd * sv[1] + ov[1]);
      out4.y = pack_bf16(xf[2] * rstd * sv[2] + ov[2], xf[3] * rstd * sv[3] + ov[3]);
      out4.z = pack_bf16(xf[4] * rstd * sv[4] + ov[4], xf[5] * rstd * sv[5] + ov[5]);
      out4.w = pack_bf16(xf[6] * rstd * sv[6] + ov[6], xf[7] * rstd * sv[7] + ov[7]);
      sX_ln[swz_chunk<kChunksC>(rr, ln_c8)] = out4;
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  // PT loop: h_o=0 owns output cols 0..63, h_o=1 owns output cols 64..127 -> acc_y[8][4] (32 regs)!
  const int lm_r = lane & 15, lm_x_c8 = lane >> 4, lm_b_r2 = lane & 15, lm_b_n8 = lane >> 4;
  float acc_y[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) acc_y[n][0] = acc_y[n][1] = acc_y[n][2] = acc_y[n][3] = 0.f;
  const int np_w2_base = h_o * 4;

#pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH;
    float acc_h[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_h[j][0] = acc_h[j][1] = acc_h[j][2] = acc_h[j][3] = 0.f;
#pragma unroll
    for (int k16 = 0; k16 < (kD / 16); ++k16) {
      uint32_t af[4];
      ldsm_x4(af, smem_u32(&sX_ln[swz_chunk<kChunksC>(warp * 16 + lm_r, k16 * 2 + lm_x_c8)]));
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW1[swz_chunk<kChunksH>(k16 * 16 + lm_b_r2, np * 2 + lm_b_n8)]));
        mma16816(acc_h[np * 2 + 0], af, bp[0], bp[1]);
        mma16816(acc_h[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    uint32_t h_bf16[2][4];
    uint32_t mask_lo = 0u, mask_hi = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b1 + h0 + j * 8 + 2 * q4));
      const uint32_t bb = pack_bf16(bv.x, bv.y);
      const uint32_t p_lo = add_bf16x2_rn(pack_bf16(acc_h[j][0], acc_h[j][1]), bb);
      const uint32_t p_hi = add_bf16x2_rn(pack_bf16(acc_h[j][2], acc_h[j][3]), bb);
      if constexpr (SAVE_MASK) {
        if (h_o == 0) {
          const int bit_base = j * 8 + 2 * q4;
          mask_lo |= (bf16_gt0_bit(p_lo) << bit_base) | (bf16_gt0_bit(p_lo >> 16) << (bit_base + 1));
          mask_hi |= (bf16_gt0_bit(p_hi) << bit_base) | (bf16_gt0_bit(p_hi >> 16) << (bit_base + 1));
        }
      }
      const int kt = j >> 1;
      if ((j & 1) == 0) { h_bf16[kt][0] = max_bf16x2_zero(p_lo); h_bf16[kt][1] = max_bf16x2_zero(p_hi); }
      else              { h_bf16[kt][2] = max_bf16x2_zero(p_lo); h_bf16[kt][3] = max_bf16x2_zero(p_hi); }
    }
    if constexpr (SAVE_MASK) {
      if (h_o == 0) {
        mask_lo |= __shfl_xor_sync(0xffffffffu, mask_lo, 1); mask_lo |= __shfl_xor_sync(0xffffffffu, mask_lo, 2);
        mask_hi |= __shfl_xor_sync(0xffffffffu, mask_hi, 1); mask_hi |= __shfl_xor_sync(0xffffffffu, mask_hi, 2);
        if (q4 == 0 && p.relu_mask_u32 != nullptr) {
          const int wc = h0 >> 5;
          if (valid_h[0]) p.relu_mask_u32[drow_h[0] * kMaskWords + wc] = live_h[0] ? mask_lo : 0u;
          if (valid_h[1]) p.relu_mask_u32[drow_h[1] * kMaskWords + wc] = live_h[1] ? mask_hi : 0u;
        }
      }
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int w_k = kt * 16 + lm_b_r2;
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW2[swz_chunk<kChunksC>(w_k, (np_w2_base + np) * 2 + lm_b_n8)]));
        mma16816(acc_y[np * 2 + 0], h_bf16[kt], bp[0], bp[1]);
        mma16816(acc_y[np * 2 + 1], h_bf16[kt], bp[2], bp[3]);
      }
    }
    if (hs + 1 < kHSteps) {
      __syncthreads();
      const int h_next = (hs + 1) * BH;
      const int n8_base = h_next >> 3;
#pragma unroll
      for (int idx = tid; idx < kW1Chunks; idx += kThreads)
        cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * w1_g_stride + n8_base + (idx & (kChunksH - 1)));
#pragma unroll
      for (int idx = tid; idx < kW2Chunks; idx += kThreads)
        cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (h_next + (idx / kChunksC)) * kChunksC + (idx & (kChunksC - 1)));
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
    }
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int ng = h_o * 8 + n;
    const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b2 + ng * 8 + 2 * q4));
    const uint32_t bb = pack_bf16(bv.x, bv.y);
    *(reinterpret_cast<uint32_t*>(&sX_ln[swz_chunk<kChunksC>(row_lo_loc, ng)]) + q4) =
        add_bf16x2_rn(pack_bf16(acc_y[n][0], acc_y[n][1]), bb);
    *(reinterpret_cast<uint32_t*>(&sX_ln[swz_chunk<kChunksC>(row_hi_loc, ng)]) + q4) =
        add_bf16x2_rn(pack_bf16(acc_y[n][2], acc_y[n][3]), bb);
  }
  __syncthreads();
#pragma unroll
  for (int idx = tid; idx < BM * kChunksC; idx += kThreads) {
    const int r_loc = idx / kChunksC, c8 = idx & (kChunksC - 1);
    const int64_t drow = row_base + r_loc;
    if (drow >= p.T) continue;
    bool live = true;
    if (p.seq_mask != nullptr) {
      uint32_t jm = 0u; const uint32_t im = p.fdL.div_u(static_cast<uint32_t>(drow), jm);
      live = (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0);
    }
    uint4 ov = make_uint4(0u, 0u, 0u, 0u);
    if (live) {
      const uint4 pv = sX_ln[swz_chunk<kChunksC>(r_loc, c8)];
      const uint4 rv = sX_raw[swz_chunk<kChunksC>(r_loc, c8)];
      ov = make_uint4(add_bf16x2_rn(rv.x, pv.x), add_bf16x2_rn(rv.y, pv.y),
                      add_bf16x2_rn(rv.z, pv.z), add_bf16x2_rn(rv.w, pv.w));
    }
    st_cs_u4(p.z_out + drow * kD + c8 * 8, ov);
  }
}

// =============================================================================
// SEAM 2 v2 (rec1): BM=128, BH=32, 256 thr, 49,664 B -> 2 CTAs/SM, 16 warps/SM!
//   HALF the W1/W2/Wo L2 traffic vs BM64! Streams Z_ta ONCE to z_ta_out, then
//   overwrites sX in-place with LN(Z_ta) (reads z_ta_out from warm L2 for +Z_ta).
// =============================================================================
template <bool DROP, bool SAVE_MASK, bool WRITE_STATS>
__global__ void __launch_bounds__(256, 2)
tc2_wf_seam2_f3_pt_r1_bm128_kernel(const Seam2Params p) {
  constexpr int BM = 128;
  constexpr int BH = 32;
  constexpr int kThreads = 256;
  constexpr int kChunksC = kD / 8;     // 16
  constexpr int kChunksH = BH / 8;     // 4
  constexpr int kHSteps = kH / BH;     // 16
  constexpr int kW1Chunks = kD * kChunksH;   // 512 (8 KiB)
  constexpr int kW2Chunks = BH * kChunksC;   // 512 (8 KiB)

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sX   = reinterpret_cast<uint4*>(smem_raw);            // 32 KiB
  uint4* sW1  = sX + BM * kChunksC;                            //  8 KiB (reused as Wo[0] 8 KiB)
  uint4* sW2  = sW1 + kW1Chunks;                               //  8 KiB (reused as Wo[1] 8 KiB)
  float* bo_s = reinterpret_cast<float*>(sW2 + kW2Chunks);     // 512 B
  const uint32_t sW_wo = smem_u32(sW1);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g8 = lane >> 2;
  const int q4 = lane & 3;
  const unsigned L = static_cast<unsigned>(p.L);
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int row_lo_loc = warp_id * 16 + g8;
  const int row_hi_loc = row_lo_loc + 8;

  // F3 with double-buffered Wo[32*og : +32, 128] (8 KiB per slot in sW1+sW2!)
  // Scope tk_h/bc_h/drow_h strictly to F3 so PT loop keeps regs <= 128 (0 B spills!).
  auto issue_wo_kt = [&](int kt, int slot) {
    const uint32_t dst = sW_wo + static_cast<uint32_t>(slot) * 8192u;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e;
      const int r = idx >> 4, c = idx & 15;
      cp_async16_nb(dst + f3_w32_off(r, c),
                    p.wo + static_cast<size_t>(ta_f1_channel(kt * 32 + r)) * 128u + c * 8);
    }
    cp_async_commit();
  };
  issue_wo_kt(0, 0);
  if (tid < 128) bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;

  {
    const size_t LL = static_cast<size_t>(L) * static_cast<size_t>(L);
    size_t drow_h[2], tk_h[2];
    unsigned bc_h[2];
    bool valid_h[2], live_h[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int64_t drow = row_base + row_lo_loc + 8 * hh;
      drow_h[hh] = static_cast<size_t>(drow);
      valid_h[hh] = (drow < p.T);
      if (valid_h[hh]) {
        uint32_t j_m = 0u;
        const uint32_t i_m = p.fdL.div_u(static_cast<uint32_t>(drow), j_m);
        live_h[hh] = (!p.seq_mask) || (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
        tk_h[hh] = p.transposed ? (static_cast<size_t>(j_m) * L + i_m) : drow_h[hh];
        bc_h[hh] = p.transposed ? i_m : j_m;
      } else {
        live_h[hh] = false; tk_h[hh] = 0u; bc_h[hh] = 0u;
      }
    }

    uint32_t a[8][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      if (live_h[hh]) {
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const uint4 ov = ldg128(p.o + (static_cast<size_t>(kb) * LL + tk_h[hh]) * 32u + 8 * q4);
          const uint4 gv = ldg128(p.g + tk_h[hh] * 128u + 32 * kb + 8 * q4);
          a[2 * kb][hh] = gate_pair(ov.x, gv.x); a[2 * kb][2 + hh] = gate_pair(ov.y, gv.y);
          a[2 * kb + 1][hh] = gate_pair(ov.z, gv.z); a[2 * kb + 1][2 + hh] = gate_pair(ov.w, gv.w);
        }
      } else {
#pragma unroll
        for (int kb = 0; kb < 4; ++kb)
          a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
      }
    }

    const float inv_kr = DROP ? safe_inv_kr(p.kr_ptr) : 1.f;
    uint32_t wb[4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) wb[kb] = f3_wb_off(g8, 4 * kb + q4);
    int wslot = 0;
#pragma unroll 1
    for (int og = 0; og < 4; ++og) {
      cp_async_wait<0>();
      __syncthreads();  // Guarantees bo_s AND sW[wslot] are visible to all 256 threads!
      if (og < 3) issue_wo_kt(og + 1, wslot ^ 1);
      float acc_og[4][4];
      {
        const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
        const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
        acc_og[0][0] = acc_og[0][2] = b0.x; acc_og[0][1] = acc_og[0][3] = b0.y;
        acc_og[1][0] = acc_og[1][2] = b0.z; acc_og[1][1] = acc_og[1][3] = b0.w;
        acc_og[2][0] = acc_og[2][2] = b1.x; acc_og[2][1] = acc_og[2][3] = b1.y;
        acc_og[3][0] = acc_og[3][2] = b1.z; acc_og[3][1] = acc_og[3][3] = b1.w;
      }
      const uint32_t sw = sW_wo + static_cast<uint32_t>(wslot) * 8192u;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint4 bc = lds128(sw + wb[kb] + static_cast<uint32_t>(nt) * 8u * 256u);
          mma16816(acc_og[nt], a[2 * kb], bc.x, bc.y);
          mma16816(acc_og[nt], a[2 * kb + 1], bc.z, bc.w);
        }
      }
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int lr = row_lo_loc + 8 * hh;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (live_h[hh]) {
          v.x = pack_bf16(acc_og[0][2 * hh], acc_og[0][2 * hh + 1]);
          v.y = pack_bf16(acc_og[1][2 * hh], acc_og[1][2 * hh + 1]);
          v.z = pack_bf16(acc_og[2][2 * hh], acc_og[2][2 * hh + 1]);
          v.w = pack_bf16(acc_og[3][2 * hh], acc_og[3][2 * hh + 1]);
          if constexpr (DROP) {
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(bc_h[hh]) * 128u + 32 * og + 8 * q4));
            v = apply_keep_u8_u4(v, kv, inv_kr);
          }
          if (p.res != nullptr) {
            const uint4 rv = ldg128(p.res + drow_h[hh] * 128u + 32 * og + 8 * q4);
            v = make_uint4(add_bf16x2_rn(rv.x, v.x), add_bf16x2_rn(rv.y, v.y),
                           add_bf16x2_rn(rv.z, v.z), add_bf16x2_rn(rv.w, v.w));
          }
        }
        sX[swz_chunk<kChunksC>(lr, 4 * og + q4)] = v;
        if (valid_h[hh] && p.z_ta_out != nullptr) stg128(p.z_ta_out + drow_h[hh] * 128u + 32 * og + 8 * q4, v);
      }
      wslot ^= 1;
    }
  }
  __syncthreads();

  // Prefetch W1[0] + W2[0] overlapping in-place LN(Z_ta)!
  {
    const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.w1);
    const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.w2);
#pragma unroll
    for (int idx = tid; idx < kW1Chunks; idx += kThreads)
      cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * (kH / 8) + (idx & (kChunksH - 1)));
#pragma unroll
    for (int idx = tid; idx < kW2Chunks; idx += kThreads)
      cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (idx / kChunksC) * kChunksC + (idx & (kChunksC - 1)));
  }
  cp_async_commit();

  // In-place exact per-warp LN(Z_ta) inside sX (zero reload!)
  {
    const int ln_c8 = tid & 15, ln_r0 = tid >> 4;
    const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(p.ln_scale) + ln_c8 * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(p.ln_scale) + ln_c8 * 2 + 1);
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(p.ln_offset) + ln_c8 * 2 + 0);
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(p.ln_offset) + ln_c8 * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
    for (int rr = ln_r0; rr < BM; rr += 16) {
      const int64_t rg = row_base + rr;
      bool ok = (rg < p.T);
      if (ok && p.seq_mask != nullptr) {
        uint32_t jm = 0u; const uint32_t im = p.fdL.div_u(static_cast<uint32_t>(rg), jm);
        ok = (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0);
      }
      if (!ok) {
        sX[swz_chunk<kChunksC>(rr, ln_c8)] = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (WRITE_STATS) { if (rg < p.T && ln_c8 == 0 && p.tape_ln_stats_out) *reinterpret_cast<float2*>(p.tape_ln_stats_out + rg * 2) = make_float2(0.f, 0.f); }
        continue;
      }
      const uint4 xv = sX[swz_chunk<kChunksC>(rr, ln_c8)];
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      float xf[8], sum = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] = ((e & 1) == 0) ? bf16lo(xp[e >> 1]) : bf16hi(xp[e >> 1]); sum += xf[e]; }
      sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
      sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
      const float mean = sum * kInvD;
      float var = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] -= mean; var = fmaf(xf[e], xf[e], var); }
      var += __shfl_xor_sync(hw_mask, var, 1); var += __shfl_xor_sync(hw_mask, var, 2);
      var += __shfl_xor_sync(hw_mask, var, 4); var += __shfl_xor_sync(hw_mask, var, 8);
      const float rstd = rsqrtf(var * kInvD + p.eps);
      if constexpr (WRITE_STATS) { if (ln_c8 == 0 && p.tape_ln_stats_out) *reinterpret_cast<float2*>(p.tape_ln_stats_out + rg * 2) = make_float2(mean, rstd); }
      uint4 out4;
      out4.x = pack_bf16(xf[0] * rstd * sv[0] + ov[0], xf[1] * rstd * sv[1] + ov[1]);
      out4.y = pack_bf16(xf[2] * rstd * sv[2] + ov[2], xf[3] * rstd * sv[3] + ov[3]);
      out4.z = pack_bf16(xf[4] * rstd * sv[4] + ov[4], xf[5] * rstd * sv[5] + ov[5]);
      out4.w = pack_bf16(xf[6] * rstd * sv[6] + ov[6], xf[7] * rstd * sv[7] + ov[7]);
      sX[swz_chunk<kChunksC>(rr, ln_c8)] = out4;
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  // Exact W4-6 pair_trans_fwd_kernel<128, 32> loop (16 warps/SM, ZERO extra SMEM, 0 B spills!)
  float acc_z[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) acc_z[n][0] = acc_z[n][1] = acc_z[n][2] = acc_z[n][3] = 0.f;

#pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH;
    const int wi = static_cast<int>(threadIdx.x) >> 5;
    const int ln = static_cast<int>(threadIdx.x) & 31;
    const int lm_r = ln & 15, lm_x_c8 = ln >> 4, lm_b_r2 = ln & 15, lm_b_n8 = ln >> 4;
    float acc_h[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_h[j][0] = acc_h[j][1] = acc_h[j][2] = acc_h[j][3] = 0.f;
#pragma unroll 1
    for (int k16 = 0; k16 < (kD / 16); ++k16) {
      uint32_t af[4];
      ldsm_x4(af, smem_u32(&sX[swz_chunk<kChunksC>(wi * 16 + lm_r, k16 * 2 + lm_x_c8)]));
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW1[swz_chunk<kChunksH>(k16 * 16 + lm_b_r2, np * 2 + lm_b_n8)]));
        mma16816(acc_h[np * 2 + 0], af, bp[0], bp[1]);
        mma16816(acc_h[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    uint32_t h_bf16[2][4];
    uint32_t mask_lo = 0u, mask_hi = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b1 + h0 + j * 8 + 2 * (ln & 3)));
      const uint32_t bb = pack_bf16(bv.x, bv.y);
      const uint32_t p_lo = add_bf16x2_rn(pack_bf16(acc_h[j][0], acc_h[j][1]), bb);
      const uint32_t p_hi = add_bf16x2_rn(pack_bf16(acc_h[j][2], acc_h[j][3]), bb);
      if constexpr (SAVE_MASK) {
        const int bit_base = j * 8 + 2 * (ln & 3);
        mask_lo |= (bf16_gt0_bit(p_lo) << bit_base) | (bf16_gt0_bit(p_lo >> 16) << (bit_base + 1));
        mask_hi |= (bf16_gt0_bit(p_hi) << bit_base) | (bf16_gt0_bit(p_hi >> 16) << (bit_base + 1));
      }
      const int kt = j >> 1;
      if ((j & 1) == 0) { h_bf16[kt][0] = max_bf16x2_zero(p_lo); h_bf16[kt][1] = max_bf16x2_zero(p_hi); }
      else              { h_bf16[kt][2] = max_bf16x2_zero(p_lo); h_bf16[kt][3] = max_bf16x2_zero(p_hi); }
    }
    if constexpr (SAVE_MASK) {
      mask_lo |= __shfl_xor_sync(0xffffffffu, mask_lo, 1); mask_lo |= __shfl_xor_sync(0xffffffffu, mask_lo, 2);
      mask_hi |= __shfl_xor_sync(0xffffffffu, mask_hi, 1); mask_hi |= __shfl_xor_sync(0xffffffffu, mask_hi, 2);
      if ((ln & 3) == 0 && p.relu_mask_u32 != nullptr) {
        const int wc = h0 >> 5;
        const uint32_t rbase = static_cast<uint32_t>(blockIdx.x) * BM + static_cast<uint32_t>(wi * 16 + (ln >> 2));
        if (rbase < static_cast<uint32_t>(p.T)) {
          uint32_t jm = 0u; const uint32_t im = p.fdL.div_u(rbase, jm);
          const bool lv = (!p.seq_mask) || (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0);
          p.relu_mask_u32[static_cast<size_t>(rbase) * kMaskWords + wc] = lv ? mask_lo : 0u;
        }
        if (rbase + 8u < static_cast<uint32_t>(p.T)) {
          uint32_t jm = 0u; const uint32_t im = p.fdL.div_u(rbase + 8u, jm);
          const bool lv = (!p.seq_mask) || (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0);
          p.relu_mask_u32[static_cast<size_t>(rbase + 8u) * kMaskWords + wc] = lv ? mask_hi : 0u;
        }
      }
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int w_k = kt * 16 + lm_b_r2;
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW2[swz_chunk<kChunksC>(w_k, np * 2 + lm_b_n8)]));
        mma16816(acc_z[np * 2 + 0], h_bf16[kt], bp[0], bp[1]);
        mma16816(acc_z[np * 2 + 1], h_bf16[kt], bp[2], bp[3]);
      }
    }
    if (hs + 1 < kHSteps) {
      __syncthreads();
      const int h_next = (hs + 1) * BH;
      const int n8_base = h_next >> 3;
      const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.w1);
      const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.w2);
#pragma unroll
      for (int idx = static_cast<int>(threadIdx.x); idx < kW1Chunks; idx += kThreads)
        cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * (kH / 8) + n8_base + (idx & (kChunksH - 1)));
#pragma unroll
      for (int idx = static_cast<int>(threadIdx.x); idx < kW2Chunks; idx += kThreads)
        cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (h_next + (idx / kChunksC)) * kChunksC + (idx & (kChunksC - 1)));
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
    }
  }
  // Epilogue: recompute row indices & q4 from thread/block IDs (0 live regs carried across hs -> 0 B spills!).
  const int e_q4 = static_cast<int>(threadIdx.x) & 3;
  const uint32_t e_rlo_u = static_cast<uint32_t>(blockIdx.x) * BM +
      static_cast<uint32_t>((threadIdx.x >> 5) * 16 + ((threadIdx.x & 31) >> 2));
  const uint32_t e_rhi_u = e_rlo_u + 8u;
  const uint32_t T_u = static_cast<uint32_t>(p.T);
  const bool e_vlo = (e_rlo_u < T_u), e_vhi = (e_rhi_u < T_u);
  bool e_llo = e_vlo, e_lhi = e_vhi;
  if (p.seq_mask != nullptr) {
    if (e_vlo) { uint32_t jm = 0u; uint32_t im = p.fdL.div_u(e_rlo_u, jm); e_llo = (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0); }
    if (e_vhi) { uint32_t jm = 0u; uint32_t im = p.fdL.div_u(e_rhi_u, jm); e_lhi = (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0); }
  }
  const size_t e_rlo = static_cast<size_t>(e_rlo_u), e_rhi = static_cast<size_t>(e_rhi_u);
#pragma unroll
  for (int n = 0; n < 16; n += 4) {
    uint32_t plo[4], phi[4];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int ni = n + sub, col = ni * 8 + 2 * e_q4;
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b2 + col));
      const uint32_t bb = pack_bf16(bv.x, bv.y);
      uint32_t y_lo = add_bf16x2_rn(pack_bf16(acc_z[ni][0], acc_z[ni][1]), bb);
      uint32_t y_hi = add_bf16x2_rn(pack_bf16(acc_z[ni][2], acc_z[ni][3]), bb);
      if (e_llo) y_lo = add_bf16x2_rn(*reinterpret_cast<const uint32_t*>(p.z_ta_out + e_rlo * kD + col), y_lo);
      if (e_lhi) y_hi = add_bf16x2_rn(*reinterpret_cast<const uint32_t*>(p.z_ta_out + e_rhi * kD + col), y_hi);
      plo[sub] = e_llo ? y_lo : 0u;
      phi[sub] = e_lhi ? y_hi : 0u;
    }
    if (e_vlo) {
      *reinterpret_cast<uint32_t*>(p.z_out + e_rlo * kD + n * 8 + 2 * e_q4) = plo[0];
      *reinterpret_cast<uint32_t*>(p.z_out + e_rlo * kD + (n + 1) * 8 + 2 * e_q4) = plo[1];
      *reinterpret_cast<uint32_t*>(p.z_out + e_rlo * kD + (n + 2) * 8 + 2 * e_q4) = plo[2];
      *reinterpret_cast<uint32_t*>(p.z_out + e_rlo * kD + (n + 3) * 8 + 2 * e_q4) = plo[3];
    }
    if (e_vhi) {
      *reinterpret_cast<uint32_t*>(p.z_out + e_rhi * kD + n * 8 + 2 * e_q4) = phi[0];
      *reinterpret_cast<uint32_t*>(p.z_out + e_rhi * kD + (n + 1) * 8 + 2 * e_q4) = phi[1];
      *reinterpret_cast<uint32_t*>(p.z_out + e_rhi * kD + (n + 2) * 8 + 2 * e_q4) = phi[2];
      *reinterpret_cast<uint32_t*>(p.z_out + e_rhi * kD + (n + 3) * 8 + 2 * e_q4) = phi[3];
    }
  }
}

// =============================================================================
// SEAM 3 Params (shared by v1 BM=64 and v2 BM=128 kernels)
// =============================================================================
struct Seam3Params {
  // PT_bwd inputs
  const bf* z_ta;               // [T, 128] module frame
  const bf* dz_out;             // [T, 128] module frame (cotangent of PT out)
  const bf* dz_in_prev;         // [T, 128] nullable (for PT_ADD_DZ)
  const uint32_t* relu_mask_u32;// [T, 16]
  const float* pt_ln_scale;     // [128] FP32
  const bf* pt_w1;              // [128, 512] BF16 Haiku [in, out]
  const bf* pt_w2;              // [512, 128] BF16 Haiku [in, out]
  float pt_eps;
  // Optional dZ_ta write (needed by TA_end B1 skip connection; written ONCE, never re-read!)
  bf* dz_ta_out;                // [T, 128] module frame nullable
  // TA_end B3 inputs
  const bf* x_ta;               // [T, 128] module frame (Z_in of TA_end; used when RECOMP_QG=true)
  const bf* o;                  // [4, L, L, 32] compact attention frame
  const bf* g;                  // [T, 128] attention frame (used when RECOMP_QG=false)
  const float* stats;           // [T, 2] attention frame (used when RECOMP_QG=true)
  const bf* wp_f1;              // [520, 128] (used when RECOMP_QG=true)
  const float* bvec_f1;         // [520] FP32 (used when RECOMP_QG=true)
  const bf* wo;                 // [128, 128]
  const bf* wp_b1;              // [8, 128, 64] (blocks 6,7 = W_G)
  const uint8_t* seq_mask;      // [L] nullable
  const uint8_t* keep_u8;       // [L, 128] nullable
  const float* kr_ptr;          // device scalar keep_rate nullable
  // TA_end B3 outputs
  bf* q_out;                    // [4, L, L, 32] nullable (RECOMP_QG=true)
  bf* dov;                      // [4, L, L, 32]
  bf* dxg;                      // [T, 128] attention frame
  float* delta;                 // [4, L, L]
  int64_t T;
  int L, transposed;
  FastDiv fdL;
};

// =============================================================================
// SEAM 3 v2: BM=128, BH=32, 256 thr, 49,152 B -> 2 CTAs/SM, 16 warps/SM!
//   - HALF the W1/W2/Wo/wp_b1 L2 traffic vs v1 BM=64!
//   - ZERO sDxn 32 KiB FP32 reduction!
//   - ZERO sts16 Wo transpose (reads Wo via ldsm_x4_t straight from cp.async tile)!
//   - dZ_ta stays in sAct (32 KiB) — NEVER re-read from HBM!
// =============================================================================
template <bool PT_ADD_RES, bool PT_ADD_DZ, bool DROP, bool WRITE_DZ_TA>
__global__ void __launch_bounds__(256, 2)
tc2_wf_seam3_ptbwd_b3_bm128_kernel(const Seam3Params p) {
  constexpr int BM = 128;
  constexpr int BH = 32;
  constexpr int kThreads = 256;
  constexpr int kChunksC = kD / 8;     // 16
  constexpr int kChunksH = BH / 8;     // 4
  constexpr int kHSteps = kH / BH;     // 16
  constexpr int kW1Chunks = kD * kChunksH;   // 512 (8 KiB)
  constexpr int kW2Chunks = BH * kChunksC;   // 512 (8 KiB)

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sAct = reinterpret_cast<uint4*>(smem_raw);       // 32 KiB (sDY -> dXn -> dZ_ta -> dG!)
  uint4* sW1  = sAct + BM * kChunksC;                     //  8 KiB (reused as double-buf slot 0 in B3)
  uint4* sW2  = sW1 + kW1Chunks;                          //  8 KiB (reused as double-buf slot 1 in B3)
  const uint32_t sW_b3 = smem_u32(sW1);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g8 = lane >> 2;
  const int q4 = lane & 3;
  const unsigned L = static_cast<unsigned>(p.L);
  const size_t LL = static_cast<size_t>(L) * static_cast<size_t>(L);
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  if (row_base >= p.T) return;
  const int row_lo_loc = warp_id * 16 + g8;
  const int row_hi_loc = row_lo_loc + 8;

  const int64_t rlo_g = row_base + row_lo_loc;
  const int64_t rhi_g = row_base + row_hi_loc;
  const bool valid_lo = (rlo_g < p.T);
  const bool valid_hi = (rhi_g < p.T);
  bool live_lo = valid_lo, live_hi = valid_hi;
  if (p.seq_mask != nullptr) {
    if (valid_lo) { uint32_t jm = 0u; uint32_t im = p.fdL.div_u(static_cast<uint32_t>(rlo_g), jm); live_lo = (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0); }
    if (valid_hi) { uint32_t jm = 0u; uint32_t im = p.fdL.div_u(static_cast<uint32_t>(rhi_g), jm); live_hi = (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0); }
  }

  // --- Phase 1: Exact W4-6 pair_trans_bwd_kernel<128, 32> (16 warps/SM, ZERO split-H dup!) ---
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.pt_w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.pt_w2);
  const int w1_g_stride = kH / 8;
#pragma unroll
  for (int idx = tid; idx < BM * kChunksC; idx += kThreads) {
    const int r_loc = idx / kChunksC, c8 = idx & (kChunksC - 1);
    const int64_t rg = row_base + r_loc;
    bool ok = (rg < p.T);
    if (ok && p.seq_mask != nullptr) {
      uint32_t jm = 0u; const uint32_t im = p.fdL.div_u(static_cast<uint32_t>(rg), jm);
      ok = (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0);
    }
    cp_async16(smem_u32(&sAct[swz_chunk<kChunksC>(r_loc, c8)]),
               reinterpret_cast<const uint4*>(p.dz_out + (ok ? rg : 0) * kD) + c8, ok ? 16u : 0u);
  }
#pragma unroll
  for (int idx = tid; idx < kW2Chunks; idx += kThreads)
    cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (idx / kChunksC) * kChunksC + (idx & (kChunksC - 1)));
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15, lm_x_c8 = lane >> 4, bt_n = ((lane >> 4) * 8) + (lane & 7), bt_k8 = (lane >> 3) & 1;
  float acc_dxn[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) acc_dxn[n][0] = acc_dxn[n][1] = acc_dxn[n][2] = acc_dxn[n][3] = 0.f;

#pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH;
    const int n8_base = h0 >> 3;
#pragma unroll
    for (int idx = tid; idx < kW1Chunks; idx += kThreads)
      cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * w1_g_stride + n8_base + (idx & (kChunksH - 1)));
    cp_async_commit();

    float acc_dh[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_dh[j][0] = acc_dh[j][1] = acc_dh[j][2] = acc_dh[j][3] = 0.f;
#pragma unroll 1
    for (int k16 = 0; k16 < (kD / 16); ++k16) {
      uint32_t af[4];
      ldsm_x4(af, smem_u32(&sAct[swz_chunk<kChunksC>(warp_id * 16 + lm_r, k16 * 2 + lm_x_c8)]));
      const int w_c8 = k16 * 2 + bt_k8;
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldsm_x4(bp, smem_u32(&sW2[swz_chunk<kChunksC>(np * 16 + bt_n, w_c8)]));
        mma16816(acc_dh[np * 2 + 0], af, bp[0], bp[1]);
        mma16816(acc_dh[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    uint32_t dh_bf16[2][4];
    const int wc = h0 >> 5;
    const uint32_t ml = live_lo ? __ldg(p.relu_mask_u32 + rlo_g * kMaskWords + wc) : 0u;
    const uint32_t mh = live_hi ? __ldg(p.relu_mask_u32 + rhi_g * kMaskWords + wc) : 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int sh = j * 8 + 2 * q4;
      const uint32_t lo2 = pack_bf16(acc_dh[j][0], acc_dh[j][1]);
      const uint32_t hi2 = pack_bf16(acc_dh[j][2], acc_dh[j][3]);
      const uint32_t keep_lo = (((ml >> sh) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh + 1)) & 1u) ? 0xffff0000u : 0u);
      const uint32_t keep_hi = (((mh >> sh) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh + 1)) & 1u) ? 0xffff0000u : 0u);
      const int kt = j >> 1;
      if ((j & 1) == 0) { dh_bf16[kt][0] = lo2 & keep_lo; dh_bf16[kt][1] = hi2 & keep_hi; }
      else              { dh_bf16[kt][2] = lo2 & keep_lo; dh_bf16[kt][3] = hi2 & keep_hi; }
    }
    cp_async_wait<0>();
    __syncthreads();
    if (hs + 1 < kHSteps) {
      const int h_next = (hs + 1) * BH;
#pragma unroll
      for (int idx = tid; idx < kW2Chunks; idx += kThreads)
        cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (h_next + (idx / kChunksC)) * kChunksC + (idx & (kChunksC - 1)));
      cp_async_commit();
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int w_h8 = kt * 2 + bt_k8;
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bp[4];
        ldsm_x4(bp, smem_u32(&sW1[swz_chunk<kChunksH>(np * 16 + bt_n, w_h8)]));
        mma16816(acc_dxn[np * 2 + 0], dh_bf16[kt], bp[0], bp[1]);
        mma16816(acc_dxn[np * 2 + 1], dh_bf16[kt], bp[2], bp[3]);
      }
    }
    if (hs + 1 < kHSteps) { cp_async_wait<0>(); __syncthreads(); }
  }

  // Stage dXn into swizzled sAct (BF16, exact W4-6!), then prefetch Wo[0:32, :] into sW_b3 slot 0!
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    *(reinterpret_cast<uint32_t*>(&sAct[swz_chunk<kChunksC>(row_lo_loc, j)]) + q4) = pack_bf16(acc_dxn[j][0], acc_dxn[j][1]);
    *(reinterpret_cast<uint32_t*>(&sAct[swz_chunk<kChunksC>(row_hi_loc, j)]) + q4) = pack_bf16(acc_dxn[j][2], acc_dxn[j][3]);
  }
  __syncthreads();

  // p.wo is [k = dZ_ta ch (0..127), c = ta_f1_channel(O ch) (0..127)].
  // Since ta_f1_channel preserves 32-col blocks and swaps (q4, nt) within each 32-col block,
  // loading Wo[:, ko*32:+32] (128x32 = 8 KiB) + ldsm_x4_t produces acc_da[j][2*hh+e] DIRECTLY at
  // coalesced O_ch = ko*32 + 8*q4 + 2*j + e with ZERO sts16, ZERO permute, ZERO shuffles!
  auto issue_wo_ko = [&](int ko, int slot) {
    const uint32_t dst = sW_b3 + static_cast<uint32_t>(slot) * 8192u;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;  // 128 rows x 4 uint4 = 8 KiB!
      cp_async16_nb(dst + static_cast<uint32_t>(swz_chunk<4>(r, c)) * 16u,
                    p.wo + static_cast<size_t>(r) * 128u + ko * 32 + c * 8);
    }
    cp_async_commit();
  };
  issue_wo_ko(0, 0);

  // Half-warp coalesced LN_bwd -> dZ_ta written back into sAct (swz_chunk<16>) + optional WRITE_DZ_TA!
  {
    const int ln_c8 = tid & 15, ln_r0 = tid >> 4;
    const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(p.pt_ln_scale) + ln_c8 * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(p.pt_ln_scale) + ln_c8 * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
    for (int rr = ln_r0; rr < BM; rr += 16) {
      const int64_t rg = row_base + rr;
      if (rg >= p.T) continue;
      bool ok = true;
      if (p.seq_mask != nullptr) {
        uint32_t jm = 0u; const uint32_t im = p.fdL.div_u(static_cast<uint32_t>(rg), jm);
        ok = (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0);
      }
      uint4 out4 = make_uint4(0u, 0u, 0u, 0u);
      if (ok) {
        const uint4 xv = ldg128(p.z_ta + rg * kD + ln_c8 * 8);
        const uint4 dv = sAct[swz_chunk<kChunksC>(rr, ln_c8)];
        const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
        float xf[8], gs[8], sum = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          xf[e] = ((e & 1) == 0) ? bf16lo(xp[e >> 1]) : bf16hi(xp[e >> 1]);
          sum += xf[e];
          gs[e] = (((e & 1) == 0) ? bf16lo(dp[e >> 1]) : bf16hi(dp[e >> 1])) * sv[e];
        }
        sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
        sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
        const float mean = sum * kInvD;
        float var = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { xf[e] -= mean; var = fmaf(xf[e], xf[e], var); }
        var += __shfl_xor_sync(hw_mask, var, 1); var += __shfl_xor_sync(hw_mask, var, 2);
        var += __shfl_xor_sync(hw_mask, var, 4); var += __shfl_xor_sync(hw_mask, var, 8);
        const float rstd = rsqrtf(var * kInvD + p.pt_eps);
        float c1 = 0.f, c2 = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float xh = xf[e] * rstd; xf[e] = xh; c1 += gs[e]; c2 = fmaf(gs[e], xh, c2); }
        c1 += __shfl_xor_sync(hw_mask, c1, 1); c1 += __shfl_xor_sync(hw_mask, c1, 2);
        c1 += __shfl_xor_sync(hw_mask, c1, 4); c1 += __shfl_xor_sync(hw_mask, c1, 8);
        c2 += __shfl_xor_sync(hw_mask, c2, 1); c2 += __shfl_xor_sync(hw_mask, c2, 2);
        c2 += __shfl_xor_sync(hw_mask, c2, 4); c2 += __shfl_xor_sync(hw_mask, c2, 8);
        c1 *= kInvD; c2 *= kInvD;
        out4.x = pack_bf16(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
        out4.y = pack_bf16(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
        out4.z = pack_bf16(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
        out4.w = pack_bf16(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
        if constexpr (PT_ADD_RES) {
          const uint4 rv = ldg128(p.dz_out + rg * kD + ln_c8 * 8);
          out4 = make_uint4(add_bf16x2_rn(rv.x, out4.x), add_bf16x2_rn(rv.y, out4.y),
                            add_bf16x2_rn(rv.z, out4.z), add_bf16x2_rn(rv.w, out4.w));
        }
        if constexpr (PT_ADD_DZ) {
          const uint4 pv = ldg128(p.dz_in_prev + rg * kD + ln_c8 * 8);
          out4 = make_uint4(add_bf16x2_rn(pv.x, out4.x), add_bf16x2_rn(pv.y, out4.y),
                            add_bf16x2_rn(pv.z, out4.z), add_bf16x2_rn(pv.w, out4.w));
        }
      }
      sAct[swz_chunk<kChunksC>(rr, ln_c8)] = out4;
      if constexpr (WRITE_DZ_TA) st_cs_u4(p.dz_ta_out + rg * kD + ln_c8 * 8, out4);
    }
  }

  // --- Phase 2: B3 dA = drop(dZ_ta) @ Wo (double-buffered Wo[:, ko*32:+32] via ldsm_x4_t — ZERO transpose!) ---
  const bool valid_h[2] = {valid_lo, valid_hi};
  const bool live_h[2] = {live_lo, live_hi};
  const float inv_kr = DROP ? safe_inv_kr(p.kr_ptr) : 1.f;
  const unsigned qm = 0xfu << (lane & 28);
  // Scalarized dG registers (0 B stack frame — eliminates 128 B local memory array!)
  uint4 dg00, dg01, dg10, dg11, dg20, dg21, dg30, dg31;
  int wslot = 0;
#pragma unroll 1
  for (int ko = 0; ko < 4; ++ko) {
    cp_async_wait<0>();
    __syncthreads();
    if (ko < 3) issue_wo_ko(ko + 1, wslot ^ 1);
    const uint32_t sw = sW_b3 + static_cast<uint32_t>(wslot) * 8192u;
    float acc_da[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) acc_da[n][0] = acc_da[n][1] = acc_da[n][2] = acc_da[n][3] = 0.f;
#pragma unroll 1
    for (int k16 = 0; k16 < (kD / 16); ++k16) {
      uint32_t af[4];
      ldsm_x4(af, smem_u32(&sAct[swz_chunk<kChunksC>(warp_id * 16 + lm_r, k16 * 2 + lm_x_c8)]));
      if constexpr (DROP) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int hf = e & 1;
          if (!live_h[hf]) { af[e] = 0u; continue; }
          const int64_t drow = hf ? rhi_g : rlo_g;
          uint32_t jm = 0u;
          const uint32_t im = p.fdL.div_u(static_cast<uint32_t>(drow), jm);
          const unsigned bc = p.transposed ? im : jm;
          const int col = k16 * 16 + (e >> 1) * 8 + 2 * q4;
          const uint16_t k2 = __ldg(reinterpret_cast<const uint16_t*>(p.keep_u8 + static_cast<size_t>(bc) * 128u + col));
          af[e] = apply_keep_u8_bf16x2(af[e], k2 & 0xffu, k2 & 0xff00u, inv_kr);
        }
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, sw + static_cast<uint32_t>(swz_chunk<4>(k16 * 16 + lm_r, np * 2 + lm_x_c8)) * 16u);
        mma16816(acc_da[np * 2 + 0], af, bp[0], bp[1]);
        mma16816(acc_da[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    // Exact 4x4 quad register transpose: mma outputs col ko*32 + 8*j + 2*q4 + e,
    // while coalesced O/G/dO uint4 needs col ko*32 + 8*q4 + 2*j + e!
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float x0 = acc_da[0][c], x1 = acc_da[1][c], x2 = acc_da[2][c], x3 = acc_da[3][c];
      const float s0 = (q4 == 0) ? x0 : (q4 == 1) ? x1 : (q4 == 2) ? x2 : x3;
      const float s1 = (q4 == 0) ? x1 : (q4 == 1) ? x0 : (q4 == 2) ? x3 : x2;
      const float s2 = (q4 == 0) ? x2 : (q4 == 1) ? x3 : (q4 == 2) ? x0 : x1;
      const float s3 = (q4 == 0) ? x3 : (q4 == 1) ? x2 : (q4 == 2) ? x1 : x0;
      const float v1 = __shfl_xor_sync(qm, s1, 1);
      const float v2 = __shfl_xor_sync(qm, s2, 2);
      const float v3 = __shfl_xor_sync(qm, s3, 3);
      acc_da[0][c] = (q4 == 0) ? s0 : (q4 == 1) ? v1 : (q4 == 2) ? v2 : v3;
      acc_da[1][c] = (q4 == 0) ? v1 : (q4 == 1) ? s0 : (q4 == 2) ? v3 : v2;
      acc_da[2][c] = (q4 == 0) ? v2 : (q4 == 1) ? v3 : (q4 == 2) ? s0 : v1;
      acc_da[3][c] = (q4 == 0) ? v3 : (q4 == 1) ? v2 : (q4 == 2) ? v1 : s0;
    }
    // Compute dO -> dov, delta -> delta, dG -> scalarized dg registers while Wo[ko+1] streams!
    float dl[2] = {0.f, 0.f};
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      size_t tk = 0u;
      if (valid_h[hh]) {
        const int64_t drow = hh ? rhi_g : rlo_g;
        uint32_t jm = 0u;
        const uint32_t im = p.fdL.div_u(static_cast<uint32_t>(drow), jm);
        tk = p.transposed ? (static_cast<size_t>(jm) * L + im) : static_cast<size_t>(drow);
      }
      uint32_t d_o[4] = {}, d_g[4] = {};
      if (live_h[hh]) {
        const uint4 ou = ldg128_cs(p.o + (static_cast<size_t>(ko) * LL + tk) * 32u + 8 * q4);
        const uint4 gu = ldg128_cs(p.g + tk * 128u + 32 * ko + 8 * q4);
        const uint32_t ow[4] = {ou.x, ou.y, ou.z, ou.w};
        const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float da0 = acc_da[j][2 * hh], da1 = acc_da[j][2 * hh + 1];
          const float o0 = bf16lo(ow[j]), o1 = bf16hi(ow[j]);
          const float s0 = sigmoid_f32(bf16lo(gw[j])), s1 = sigmoid_f32(bf16hi(gw[j]));
          d_o[j] = pack_bf16(da0 * s0, da1 * s1);
          d_g[j] = pack_bf16(da0 * o0 * (s0 * (1.f - s0)), da1 * o1 * (s1 * (1.f - s1)));
          dl[hh] = fmaf(o0, bf16lo(d_o[j]), fmaf(o1, bf16hi(d_o[j]), dl[hh]));
        }
      }
      const float dsum = quad_sum(dl[hh]);
      if (valid_h[hh]) {
        stg128(p.dov + (static_cast<size_t>(ko) * LL + tk) * 32u + 8 * q4, make_uint4(d_o[0], d_o[1], d_o[2], d_o[3]));
        if (p.delta != nullptr && q4 == 0) p.delta[static_cast<size_t>(ko) * LL + tk] = dsum;
      }
      const uint4 dgv = make_uint4(d_g[0], d_g[1], d_g[2], d_g[3]);
      if (ko == 0)      { if (hh == 0) dg00 = dgv; else dg01 = dgv; }
      else if (ko == 1) { if (hh == 0) dg10 = dgv; else dg11 = dgv; }
      else if (ko == 2) { if (hh == 0) dg20 = dgv; else dg21 = dgv; }
      else              { if (hh == 0) dg30 = dgv; else dg31 = dgv; }
    }
    wslot ^= 1;
  }
  __syncthreads();  // Done reading sAct (dZ_ta) AND sW!
  size_t tk_h[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (valid_h[hh]) {
      const int64_t drow = hh ? rhi_g : rlo_g;
      uint32_t jm = 0u;
      const uint32_t im = p.fdL.div_u(static_cast<uint32_t>(drow), jm);
      tk_h[hh] = p.transposed ? (static_cast<size_t>(jm) * L + im) : static_cast<size_t>(drow);
    } else tk_h[hh] = 0u;
  }

  // Write dG into sAct (overwrites dZ_ta in-place!) and prefetch wp_b1[6][0:64, :]!
  // Inside blk (6+b), row = n_out (0..63 for h_o=0, 64..127 for h_o=1), col = k_in (0..63).
  auto issue_wg_half = [&](int b, int ho, int slot) {
    const uint32_t dst = sW_b3 + static_cast<uint32_t>(slot) * 8192u;
    const bf* src = p.wp_b1 + static_cast<size_t>(6 + b) * 128u * 64u + static_cast<size_t>(ho * 64) * 64u;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e;  // 512 x 16B = 8 KiB = [64 rows, 64 cols]!
      cp_async16_nb(dst + ta_b1_woff(idx >> 3, idx & 7), src + static_cast<size_t>(idx >> 3) * 64u + (idx & 7) * 8);
    }
    cp_async_commit();
  };
  issue_wg_half(0, 0, 0);
  if (valid_h[0]) {
    sAct[swz_chunk<kChunksC>(row_lo_loc, 0 + q4)] = dg00;
    sAct[swz_chunk<kChunksC>(row_lo_loc, 4 + q4)] = dg10;
    sAct[swz_chunk<kChunksC>(row_lo_loc, 8 + q4)] = dg20;
    sAct[swz_chunk<kChunksC>(row_lo_loc, 12 + q4)] = dg30;
  }
  if (valid_h[1]) {
    sAct[swz_chunk<kChunksC>(row_hi_loc, 0 + q4)] = dg01;
    sAct[swz_chunk<kChunksC>(row_hi_loc, 4 + q4)] = dg11;
    sAct[swz_chunk<kChunksC>(row_hi_loc, 8 + q4)] = dg21;
    sAct[swz_chunk<kChunksC>(row_hi_loc, 12 + q4)] = dg31;
  }

  // dX_g = dG @ W_G (4 double-buffered 8 KiB tiles: (b=0,h_o=0), (b=1,h_o=0), (b=0,h_o=1), (b=1,h_o=1))
  uint32_t wb_b1[2];
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) wb_b1[kb] = ta_b1_woff(g8, 4 * kb + q4);
  wslot = 0;
  for (int ho = 0; ho < 2; ++ho) {
    float acc_g[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc_g[nt][0] = acc_g[nt][1] = acc_g[nt][2] = acc_g[nt][3] = 0.f;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      cp_async_wait<0>();
      __syncthreads();
      if (b == 0) issue_wg_half(1, ho, wslot ^ 1);
      else if (ho == 0) issue_wg_half(0, 1, wslot ^ 1);
      const uint32_t wbase = sW_b3 + static_cast<uint32_t>(wslot) * 8192u;
      uint32_t ga[4][4];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int lr = row_lo_loc + 8 * hh;
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          const uint4 u = live_h[hh] ? sAct[swz_chunk<kChunksC>(lr, 8 * b + 4 * kb + q4)] : make_uint4(0u, 0u, 0u, 0u);
          ga[2 * kb][hh] = u.x; ga[2 * kb][2 + hh] = u.y;
          ga[2 * kb + 1][hh] = u.z; ga[2 * kb + 1][2 + hh] = u.w;
        }
      }
      uint4 bng = lds128(wbase + wb_b1[0]);
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const uint4 bc = bng;
          if (kb * 8 + nt < 15) {
            const int nxt = kb * 8 + nt + 1;
            bng = lds128(wbase + wb_b1[nxt >> 3] + static_cast<uint32_t>(nxt & 7) * 8u * 128u);
          }
          mma16816(acc_g[nt], ga[2 * kb], bc.x, bc.y);
          mma16816(acc_g[nt], ga[2 * kb + 1], bc.z, bc.w);
        }
      }
      wslot ^= 1;
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      if (!valid_h[hh]) continue;
#pragma unroll
      for (int ogi = 0; ogi < 2; ++ogi) {
        const int og = ho * 2 + ogi;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (live_h[hh]) {
          v.x = pack_bf16(acc_g[4 * ogi + 0][2 * hh], acc_g[4 * ogi + 0][2 * hh + 1]);
          v.y = pack_bf16(acc_g[4 * ogi + 1][2 * hh], acc_g[4 * ogi + 1][2 * hh + 1]);
          v.z = pack_bf16(acc_g[4 * ogi + 2][2 * hh], acc_g[4 * ogi + 2][2 * hh + 1]);
          v.w = pack_bf16(acc_g[4 * ogi + 3][2 * hh], acc_g[4 * ogi + 3][2 * hh + 1]);
        }
        stg128(p.dxg + tk_h[hh] * 128u + 32 * og + 8 * q4, v);
      }
    }
  }
}

// =============================================================================
// SEAM 3: PairTransition_bwd -> TA_end B3 (gate_bwd) (exact BF16, dZ_ta in SMEM!)
//   BM=64, BH=32, 256 thr (8 warps ALL active in BOTH PT_bwd FP32 split-H AND B3!)
//   SMEM = 32K(sW) + 16K(sAct) + 1K(sBv) = 50,176 B <= kMax2CtaSmem (2 CTAs/SM!)
// =============================================================================
static constexpr int kSeam3Smem = 32768 + 16384 + 1024;  // 50,176 B (EXACT 2 CTAs/SM!)
static_assert(kSeam3Smem * 2 <= kMaxDynSmem99K, "SEAM3 fits 2 CTAs/SM");

template <bool PT_ADD_RES, bool PT_ADD_DZ, bool RECOMP_QG, bool DROP, bool WRITE_DZ_TA>
__global__ void __launch_bounds__(256, RECOMP_QG ? 1 : 2)
tc2_wf_seam3_ptbwd_b3_kernel(const Seam3Params p) {
  constexpr int BM = 64;
  constexpr int BH = 32;
  constexpr int kThreads = 256;
  constexpr int kChunksC = kD / 8;       // 16
  constexpr int kChunksH = BH / 8;       // 4
  constexpr int kHStepsHalf = (kH / 2) / BH;  // 8 steps per split-H half!
  constexpr int kNTilesH = BH / 8;       // 4
  constexpr int kNTilesC = kD / 8;       // 16
  constexpr int kKTilesH = BH / 16;      // 2
  constexpr int kW1Chunks = kD * kChunksH;     // 512 (8 KiB)
  constexpr int kW2Chunks = BH * kChunksC;     // 512 (8 KiB)
  constexpr int kB3WBytes = 64 * 256;          // 16,384 B

  extern __shared__ __align__(128) uint8_t smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  // sW [0 .. 32768): split into h_o=0 [0..16384) (sW1_0 + sW2_0) and h_o=1 [16384..32768) (sW1_1 + sW2_1)
  //                  reused as FP32 dXn[64, 128] (32 KiB!), then B3 weights (2 x 16 KiB)!
  // sAct [32768 .. 49152): sDY[64,128] -> dZ_ta[64,128] -> (X_norm -> G if RECOMP_QG) -> dG[64,128]!
  // sBv [49152 .. 50176): 256 floats for RECOMP_QG bias.
  constexpr uint32_t kOffAct = 32768u;
  constexpr uint32_t kOffBv  = 49152u;
  uint4* sAct = reinterpret_cast<uint4*>(smem_raw + kOffAct);
  float* sDxn = reinterpret_cast<float*>(smem_raw);  // 64 * 128 * 4 = 32,768 B exact!
  float* bv   = reinterpret_cast<float*>(smem_raw + kOffBv);

  const int tid = threadIdx.x;
  const int warp_all = tid >> 5;
  const int h_o = warp_all >> 2;   // 0 or 1
  const int warp = warp_all & 3;   // 0..3 (16 rows/warp)
  const int lane = tid & 31;
  const int g8 = lane >> 2;
  const int q4 = lane & 3;

  const unsigned L = static_cast<unsigned>(p.L);
  const size_t LL = static_cast<size_t>(L) * static_cast<size_t>(L);
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  if (row_base >= p.T) return;

  const int row_lo_loc = warp * 16 + g8;
  const int row_hi_loc = row_lo_loc + 8;
  size_t drow_h[2], tk_h[2];
  unsigned bc_h[2];
  bool valid_h[2], live_h[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int64_t drow = row_base + row_lo_loc + 8 * hh;
    drow_h[hh] = static_cast<size_t>(drow);
    valid_h[hh] = (drow < p.T);
    if (valid_h[hh]) {
      uint32_t j_m = 0u;
      const uint32_t i_m = p.fdL.div_u(static_cast<uint32_t>(drow), j_m);
      live_h[hh] = (!p.seq_mask) || (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
      tk_h[hh] = p.transposed ? (static_cast<size_t>(j_m) * L + i_m) : drow_h[hh];
      bc_h[hh] = p.transposed ? i_m : j_m;
    } else {
      live_h[hh] = false; tk_h[hh] = 0u; bc_h[hh] = 0u;
    }
  }

  // =========================================================================
  // PHASE 1: PT_bwd with ALL 8 warps active (h_o=0 does H=0..255, h_o=1 does H=256..511)
  // =========================================================================
  uint4* sW1 = reinterpret_cast<uint4*>(smem_raw + static_cast<size_t>(h_o) * 16384u);
  uint4* sW2 = sW1 + kW1Chunks;
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.pt_w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.pt_w2);
  const int w1_g_stride = kH / 8;
  const int tid_h = tid & 127;  // 0..127 inside each 4-warp half

  // Load dY[64, 128] -> sAct (swz_chunk<16>) using all 256 threads!
#pragma unroll
  for (int idx = tid; idx < BM * kChunksC; idx += kThreads) {
    const int r_loc = idx / kChunksC;
    const int c8 = idx & (kChunksC - 1);
    const int64_t rg = row_base + r_loc;
    bool ok = (rg < p.T);
    if (ok && p.seq_mask != nullptr) {
      uint32_t j_m = 0u;
      const uint32_t i_m = p.fdL.div_u(static_cast<uint32_t>(rg), j_m);
      ok = (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
    }
    const uint4* src = reinterpret_cast<const uint4*>(p.dz_out + (ok ? rg : 0) * kD) + c8;
    cp_async16(smem_u32(&sAct[swz_chunk<kChunksC>(r_loc, c8)]), src, ok ? 16u : 0u);
  }
  // Each half prefetches its own W2[h_o*256 : +32, :] (8 KiB) into its own sW2!
  const int h_base_half = h_o * (kH / 2);
#pragma unroll
  for (int idx = tid_h; idx < kW2Chunks; idx += 128) {
    const int h = idx / kChunksC;
    const int c8 = idx & (kChunksC - 1);
    cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(h, c8)]), w2_g4 + (h_base_half + h) * kChunksC + c8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15;
  const int lm_x_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  float acc_dxn[kNTilesC][4];
#pragma unroll
  for (int n = 0; n < kNTilesC; ++n) acc_dxn[n][0] = acc_dxn[n][1] = acc_dxn[n][2] = acc_dxn[n][3] = 0.f;

#pragma unroll 1
  for (int hs = 0; hs < kHStepsHalf; ++hs) {
    const int h0 = h_base_half + hs * BH;
    const int n8_base = h0 >> 3;
#pragma unroll
    for (int idx = tid_h; idx < kW1Chunks; idx += 128) {
      const int c = idx / kChunksH;
      const int h8 = idx & (kChunksH - 1);
      cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(c, h8)]), w1_g4 + c * w1_g_stride + n8_base + h8);
    }
    cp_async_commit();

    float acc_dh[kNTilesH][4];
#pragma unroll
    for (int j = 0; j < kNTilesH; ++j) acc_dh[j][0] = acc_dh[j][1] = acc_dh[j][2] = acc_dh[j][3] = 0.f;
#pragma unroll 1
    for (int k16 = 0; k16 < (kD / 16); ++k16) {
      uint32_t af[4];
      ldsm_x4(af, smem_u32(&sAct[swz_chunk<kChunksC>(warp * 16 + lm_r, k16 * 2 + lm_x_c8)]));
      const int w_c8 = k16 * 2 + bt_k8;
#pragma unroll
      for (int np = 0; np < (BH / 16); ++np) {
        uint32_t bp[4];
        ldsm_x4(bp, smem_u32(&sW2[swz_chunk<kChunksC>(np * 16 + bt_n, w_c8)]));
        mma16816(acc_dh[np * 2 + 0], af, bp[0], bp[1]);
        mma16816(acc_dh[np * 2 + 1], af, bp[2], bp[3]);
      }
    }

    uint32_t dh_bf16[kKTilesH][4];
    const int wc = h0 >> 5;
    const uint32_t ml = live_h[0] ? __ldg(p.relu_mask_u32 + drow_h[0] * kMaskWords + wc) : 0u;
    const uint32_t mh = live_h[1] ? __ldg(p.relu_mask_u32 + drow_h[1] * kMaskWords + wc) : 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int sh = j * 8 + 2 * q4;
      const uint32_t lo2 = pack_bf16(acc_dh[j][0], acc_dh[j][1]);
      const uint32_t hi2 = pack_bf16(acc_dh[j][2], acc_dh[j][3]);
      const uint32_t keep_lo = (((ml >> sh) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh + 1)) & 1u) ? 0xffff0000u : 0u);
      const uint32_t keep_hi = (((mh >> sh) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh + 1)) & 1u) ? 0xffff0000u : 0u);
      const int kt = j >> 1;
      if ((j & 1) == 0) { dh_bf16[kt][0] = lo2 & keep_lo; dh_bf16[kt][1] = hi2 & keep_hi; }
      else              { dh_bf16[kt][2] = lo2 & keep_lo; dh_bf16[kt][3] = hi2 & keep_hi; }
    }

    cp_async_wait<0>();
    // Per-half sync (only 128 threads — halves barrier stall!)
    asm volatile("bar.sync %0, 128;\n" :: "r"(h_o + 1) : "memory");

    if (hs + 1 < kHStepsHalf) {
      const int h_next = h_base_half + (hs + 1) * BH;
#pragma unroll
      for (int idx = tid_h; idx < kW2Chunks; idx += 128) {
        const int h = idx / kChunksC;
        const int c8 = idx & (kChunksC - 1);
        cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(h, c8)]), w2_g4 + (h_next + h) * kChunksC + c8);
      }
      cp_async_commit();
    }

#pragma unroll
    for (int kt = 0; kt < kKTilesH; ++kt) {
      const int w_h8 = kt * 2 + bt_k8;
#pragma unroll
      for (int np = 0; np < (kD / 16); ++np) {
        uint32_t bp[4];
        ldsm_x4(bp, smem_u32(&sW1[swz_chunk<kChunksH>(np * 16 + bt_n, w_h8)]));
        mma16816(acc_dxn[np * 2 + 0], dh_bf16[kt], bp[0], bp[1]);
        mma16816(acc_dxn[np * 2 + 1], dh_bf16[kt], bp[2], bp[3]);
      }
    }
    if (hs + 1 < kHStepsHalf) {
      cp_async_wait<0>();
      asm volatile("bar.sync %0, 128;\n" :: "r"(h_o + 1) : "memory");
    }
  }

  // Exact FP32 reduction across h_o=0 and h_o=1 in sDxn (32 KiB = 64 x 128 FP32)!
  __syncthreads();
  if (h_o == 0) {
#pragma unroll
    for (int n = 0; n < kNTilesC; ++n) {
      sDxn[row_lo_loc * kD + n * 8 + 2 * q4 + 0] = acc_dxn[n][0];
      sDxn[row_lo_loc * kD + n * 8 + 2 * q4 + 1] = acc_dxn[n][1];
      sDxn[row_hi_loc * kD + n * 8 + 2 * q4 + 0] = acc_dxn[n][2];
      sDxn[row_hi_loc * kD + n * 8 + 2 * q4 + 1] = acc_dxn[n][3];
    }
  }
  __syncthreads();
  if (h_o == 1) {
#pragma unroll
    for (int n = 0; n < kNTilesC; ++n) {
      sDxn[row_lo_loc * kD + n * 8 + 2 * q4 + 0] += acc_dxn[n][0];
      sDxn[row_lo_loc * kD + n * 8 + 2 * q4 + 1] += acc_dxn[n][1];
      sDxn[row_hi_loc * kD + n * 8 + 2 * q4 + 0] += acc_dxn[n][2];
      sDxn[row_hi_loc * kD + n * 8 + 2 * q4 + 1] += acc_dxn[n][3];
    }
  }
  __syncthreads();

  // Half-warp coalesced LN_bwd reading z_ta (__ldg) + sDxn (exact FP32!) -> writing dZ_ta row-major to sAct!
  {
    const int ln_c8 = tid & 15;
    const int ln_r0 = tid >> 4;  // 0..15 (16 rows/iter x 4 = 64 rows!)
    const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(p.pt_ln_scale) + ln_c8 * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(p.pt_ln_scale) + ln_c8 * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
    for (int rr = ln_r0; rr < BM; rr += 16) {
      const int64_t r_glob = row_base + rr;
      if (r_glob >= p.T) continue;
      bool ok = true;
      if (p.seq_mask != nullptr) {
        uint32_t j_m = 0u;
        const uint32_t i_m = p.fdL.div_u(static_cast<uint32_t>(r_glob), j_m);
        ok = (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
      }
      uint4 out4 = make_uint4(0u, 0u, 0u, 0u);
      if (ok) {
        const uint4 xv = ldg128(p.z_ta + r_glob * kD + ln_c8 * 8);
        const float4 df0 = *reinterpret_cast<const float4*>(sDxn + rr * kD + ln_c8 * 8 + 0);
        const float4 df1 = *reinterpret_cast<const float4*>(sDxn + rr * kD + ln_c8 * 8 + 4);
        const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
        const float dv[8] = {df0.x, df0.y, df0.z, df0.w, df1.x, df1.y, df1.z, df1.w};
        float xf[8], gs[8], sum = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          xf[e] = ((e & 1) == 0) ? bf16lo(xp[e >> 1]) : bf16hi(xp[e >> 1]);
          sum += xf[e];
          // Match PT_bwd BF16 rounding of dXn before LN_bwd multiply!
          gs[e] = round_bf16f(dv[e]) * sv[e];
        }
        sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
        sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
        const float mean = sum * kInvD;
        float var = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { xf[e] -= mean; var = fmaf(xf[e], xf[e], var); }
        var += __shfl_xor_sync(hw_mask, var, 1); var += __shfl_xor_sync(hw_mask, var, 2);
        var += __shfl_xor_sync(hw_mask, var, 4); var += __shfl_xor_sync(hw_mask, var, 8);
        const float rstd = rsqrtf(var * kInvD + p.pt_eps);
        float c1 = 0.0f, c2 = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float xh = xf[e] * rstd;
          xf[e] = xh;
          c1 += gs[e];
          c2 = fmaf(gs[e], xh, c2);
        }
        c1 += __shfl_xor_sync(hw_mask, c1, 1); c1 += __shfl_xor_sync(hw_mask, c1, 2);
        c1 += __shfl_xor_sync(hw_mask, c1, 4); c1 += __shfl_xor_sync(hw_mask, c1, 8);
        c2 += __shfl_xor_sync(hw_mask, c2, 1); c2 += __shfl_xor_sync(hw_mask, c2, 2);
        c2 += __shfl_xor_sync(hw_mask, c2, 4); c2 += __shfl_xor_sync(hw_mask, c2, 8);
        c1 *= kInvD; c2 *= kInvD;
        out4.x = pack_bf16(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
        out4.y = pack_bf16(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
        out4.z = pack_bf16(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
        out4.w = pack_bf16(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
        if constexpr (PT_ADD_RES) {
          const uint4 rv = ldg128(p.dz_out + r_glob * kD + ln_c8 * 8);
          out4.x = add_bf16x2_rn(rv.x, out4.x); out4.y = add_bf16x2_rn(rv.y, out4.y);
          out4.z = add_bf16x2_rn(rv.z, out4.z); out4.w = add_bf16x2_rn(rv.w, out4.w);
        }
        if constexpr (PT_ADD_DZ) {
          const uint4 pv = ldg128(p.dz_in_prev + r_glob * kD + ln_c8 * 8);
          out4.x = add_bf16x2_rn(pv.x, out4.x); out4.y = add_bf16x2_rn(pv.y, out4.y);
          out4.z = add_bf16x2_rn(pv.z, out4.z); out4.w = add_bf16x2_rn(pv.w, out4.w);
        }
      }
      // Write dZ_ta in flat row-major layout inside sAct (16 KiB) for immediate B3 read!
      sts128(sbase + kOffAct + static_cast<uint32_t>(rr) * 256u + static_cast<uint32_t>(ln_c8) * 16u, out4);
      if constexpr (WRITE_DZ_TA) {
        st_cs_u4(p.dz_ta_out + r_glob * kD + ln_c8 * 8, out4);
      }
    }
  }
  __syncthreads();  // sW (sDxn) is now 100% FREE; sAct holds dZ_ta!

  // =========================================================================
  // PHASE 2: TA_end B3 (gate_bwd): dA = drop(dZ_ta) @ Wo^T[:, h_o]
  //   dZ_ta is read straight from sAct (ZERO HBM re-read!)
  // =========================================================================
  // Transpose Wo into sW[0..1] (32 KiB) matching b3_fused_kernel verbatim!
  for (int i = tid; i < 128 * 16; i += 256) {
    const int k_out = i >> 4, cg = i & 15;
    const uint4 wv = ldg128(p.wo + static_cast<size_t>(k_out) * 128u + cg * 8);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int c0 = cg * 8 + 2 * e;
      const uint32_t s0 = static_cast<uint32_t>(ta_f1_channel(c0));
      const uint32_t s1 = static_cast<uint32_t>(ta_f1_channel(c0 + 1));
      const uint32_t dst0 = s0 * 256u + (((k_out >> 3) ^ ((s0 & 1u) << 2)) << 4) + static_cast<uint32_t>((k_out & 7) * 2);
      const uint32_t dst1 = s1 * 256u + (((k_out >> 3) ^ ((s1 & 1u) << 2)) << 4) + static_cast<uint32_t>((k_out & 7) * 2);
      sts16(sbase + dst0, static_cast<uint16_t>(ww[e] & 0xffffu));
      sts16(sbase + dst1, static_cast<uint16_t>(ww[e] >> 16));
    }
  }
  __syncthreads();

  float inv_kr = 1.f;
  if constexpr (DROP) inv_kr = safe_inv_kr(p.kr_ptr);

  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int lr = warp * 16 + g8 + 8 * hh;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint4 dv = live_h[hh]
          ? lds128(sbase + kOffAct + static_cast<uint32_t>(lr) * 256u + static_cast<uint32_t>(4 * kb + q4) * 16u)
          : make_uint4(0u, 0u, 0u, 0u);
      if constexpr (DROP) {
        if (live_h[hh]) {
          const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(bc_h[hh]) * 128u + 32 * kb + 8 * q4));
          dv = apply_keep_u8_u4(dv, kv, inv_kr);
        }
      }
      a[2 * kb][hh] = dv.x; a[2 * kb][2 + hh] = dv.y;
      a[2 * kb + 1][hh] = dv.z; a[2 * kb + 1][2 + hh] = dv.w;
    }
  }

  float acc_da[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) acc_da[nt][0] = acc_da[nt][1] = acc_da[nt][2] = acc_da[nt][3] = 0.f;
  uint32_t wb_f1[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb_f1[kb] = f3_wb_off(g8, 4 * kb + q4);
  const uint32_t w_half = sbase + static_cast<uint32_t>(h_o * 8 * 8 * 256);
  uint4 bn = lds128(w_half + wb_f1[0]);
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const uint4 bc = bn;
      if (kb * 8 + nt < 31) {
        const int nxt = kb * 8 + nt + 1;
        bn = lds128(w_half + wb_f1[nxt >> 3] + static_cast<uint32_t>(nxt & 7) * 8u * 256u);
      }
      mma16816(acc_da[nt], a[2 * kb], bc.x, bc.y);
      mma16816(acc_da[nt], a[2 * kb + 1], bc.z, bc.w);
    }
  }
  __syncthreads();  // Done reading Wo^T AND dZ_ta (both sW and sAct are now free!).

  // Optional RECOMP_QG (recomputes Q -> q_out and G -> sAct while acc_da stays live in regs!)
  if constexpr (RECOMP_QG) {
    auto issue_f1_128 = [&](int row0_w) {
      for (int i = tid; i < 128 * 16; i += 256) {
        const int buf = i >> 10;
        const int loc = i & 1023;
        const int r = loc >> 4, c = loc & 15;
        cp_async16_nb(sbase + static_cast<uint32_t>(buf) * kB3WBytes + f3_w32_off(r, c),
                      p.wp_f1 + static_cast<size_t>(row0_w + buf * 64 + r) * 128u + c * 8);
      }
      cp_async_commit();
    };
    bv[tid] = (tid < 128) ? p.bvec_f1[tid] : p.bvec_f1[384 + (tid - 128)];
    issue_f1_128(0);
    if (h_o == 0) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int lr = warp * 16 + g8 + 8 * hh;
        if (live_h[hh]) {
          const float2 st = __ldg(reinterpret_cast<const float2*>(p.stats + 2 * tk_h[hh]));
          const float mean = st.x, rstd = st.y;
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            const uint4 xv = ldg128(p.x_ta + drow_h[hh] * 128u + 32 * kb + 8 * q4);
            uint4 xnv;
            xnv.x = pack_bf16((bf16lo(xv.x) - mean) * rstd, (bf16hi(xv.x) - mean) * rstd);
            xnv.y = pack_bf16((bf16lo(xv.y) - mean) * rstd, (bf16hi(xv.y) - mean) * rstd);
            xnv.z = pack_bf16((bf16lo(xv.z) - mean) * rstd, (bf16hi(xv.z) - mean) * rstd);
            xnv.w = pack_bf16((bf16lo(xv.w) - mean) * rstd, (bf16hi(xv.w) - mean) * rstd);
            sts128(sbase + kOffAct + static_cast<uint32_t>(lr) * 256u + static_cast<uint32_t>(4 * kb + q4) * 16u, xnv);
          }
        } else {
#pragma unroll
          for (int kb = 0; kb < 4; ++kb)
            sts128(sbase + kOffAct + static_cast<uint32_t>(lr) * 256u + static_cast<uint32_t>(4 * kb + q4) * 16u, make_uint4(0u, 0u, 0u, 0u));
        }
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    {
      const uint32_t wbase = sbase + static_cast<uint32_t>(h_o) * kB3WBytes;
      float acc[8][4];
#pragma unroll
      for (int og = 0; og < 2; ++og) {
        const float4 b0 = *reinterpret_cast<const float4*>(bv + 64 * h_o + 32 * og + 8 * q4);
        const float4 b1 = *reinterpret_cast<const float4*>(bv + 64 * h_o + 32 * og + 8 * q4 + 4);
        const float bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[4 * og + j][0] = acc[4 * og + j][2] = bb[2 * j];
          acc[4 * og + j][1] = acc[4 * og + j][3] = bb[2 * j + 1];
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 u0 = lds128(sbase + kOffAct + static_cast<uint32_t>(warp * 16 + g8) * 256u + static_cast<uint32_t>(4 * kb + q4) * 16u);
        const uint4 u1 = lds128(sbase + kOffAct + static_cast<uint32_t>(warp * 16 + g8 + 8) * 256u + static_cast<uint32_t>(4 * kb + q4) * 16u);
        uint32_t a0[4] = {u0.x, u1.x, u0.y, u1.y};
        uint32_t a1[4] = {u0.z, u1.z, u0.w, u1.w};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const uint4 bc = lds128(wbase + wb_f1[kb] + static_cast<uint32_t>(nt) * 8u * 256u);
          mma16816(acc[nt], a0, bc.x, bc.y);
          mma16816(acc[nt], a1, bc.z, bc.w);
        }
      }
      __syncthreads();
      issue_f1_128(384);
      const int h0_q = h_o * 2;
#pragma unroll
      for (int og = 0; og < 2; ++og)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          if (valid_h[hh]) {
            uint4 v;
            v.x = live_h[hh] ? pack_bf16(acc[4 * og + 0][2 * hh], acc[4 * og + 0][2 * hh + 1]) : 0u;
            v.y = live_h[hh] ? pack_bf16(acc[4 * og + 1][2 * hh], acc[4 * og + 1][2 * hh + 1]) : 0u;
            v.z = live_h[hh] ? pack_bf16(acc[4 * og + 2][2 * hh], acc[4 * og + 2][2 * hh + 1]) : 0u;
            v.w = live_h[hh] ? pack_bf16(acc[4 * og + 3][2 * hh], acc[4 * og + 3][2 * hh + 1]) : 0u;
            stg128(p.q_out + (static_cast<size_t>(h0_q + og) * LL + tk_h[hh]) * 32u + 8 * q4, v);
          }
    }
    cp_async_wait<0>();
    __syncthreads();
    uint4 g_reg[2][2];
    {
      const uint32_t wbase = sbase + static_cast<uint32_t>(h_o) * kB3WBytes;
      float acc[8][4];
#pragma unroll
      for (int og = 0; og < 2; ++og) {
        const float4 b0 = *reinterpret_cast<const float4*>(bv + 128 + 64 * h_o + 32 * og + 8 * q4);
        const float4 b1 = *reinterpret_cast<const float4*>(bv + 128 + 64 * h_o + 32 * og + 8 * q4 + 4);
        const float bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[4 * og + j][0] = acc[4 * og + j][2] = bb[2 * j];
          acc[4 * og + j][1] = acc[4 * og + j][3] = bb[2 * j + 1];
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 u0 = lds128(sbase + kOffAct + static_cast<uint32_t>(warp * 16 + g8) * 256u + static_cast<uint32_t>(4 * kb + q4) * 16u);
        const uint4 u1 = lds128(sbase + kOffAct + static_cast<uint32_t>(warp * 16 + g8 + 8) * 256u + static_cast<uint32_t>(4 * kb + q4) * 16u);
        uint32_t a0[4] = {u0.x, u1.x, u0.y, u1.y};
        uint32_t a1[4] = {u0.z, u1.z, u0.w, u1.w};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const uint4 bc = lds128(wbase + wb_f1[kb] + static_cast<uint32_t>(nt) * 8u * 256u);
          mma16816(acc[nt], a0, bc.x, bc.y);
          mma16816(acc[nt], a1, bc.z, bc.w);
        }
      }
#pragma unroll
      for (int og = 0; og < 2; ++og)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          g_reg[hh][og] = make_uint4(
              pack_bf16(acc[4 * og + 0][2 * hh], acc[4 * og + 0][2 * hh + 1]),
              pack_bf16(acc[4 * og + 1][2 * hh], acc[4 * og + 1][2 * hh + 1]),
              pack_bf16(acc[4 * og + 2][2 * hh], acc[4 * og + 2][2 * hh + 1]),
              pack_bf16(acc[4 * og + 3][2 * hh], acc[4 * og + 3][2 * hh + 1]));
    }
    __syncthreads();
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int lr = warp * 16 + g8 + 8 * hh;
        sts128(sbase + kOffAct + static_cast<uint32_t>(lr) * 256u + static_cast<uint32_t>(4 * (h_o * 2 + ogi) + q4) * 16u, g_reg[hh][ogi]);
      }
    __syncthreads();
  }

  // Prefetch wp_b1[6..7] into sW[0..1] overlapping dO/dG/delta math!
  for (int i = tid; i < 2 * 128 * 8; i += 256) {
    const int buf = i >> 10;
    const int loc = i & 1023;
    const bf* src = p.wp_b1 + static_cast<size_t>(6 + buf) * 128u * 64u;
    cp_async16_nb(sbase + static_cast<uint32_t>(buf) * kB3WBytes + ta_b1_woff(loc >> 3, loc & 7),
                  src + static_cast<size_t>(loc >> 3) * 64u + (loc & 7) * 8);
  }
  cp_async_commit();

#pragma unroll
  for (int ogi = 0; ogi < 2; ++ogi) {
    const int og = h_o * 2 + ogi;
    float dl[2] = {0.f, 0.f};
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int lr = warp * 16 + g8 + 8 * hh;
      uint32_t d_o[4] = {}, d_g[4] = {};
      if (live_h[hh]) {
        const uint4 ou = ldg128_cs(p.o + (static_cast<size_t>(og) * LL + tk_h[hh]) * 32u + 8 * q4);
        const uint4 gu = RECOMP_QG
            ? lds128(sbase + kOffAct + static_cast<uint32_t>(lr) * 256u + static_cast<uint32_t>(4 * og + q4) * 16u)
            : ldg128_cs(p.g + tk_h[hh] * 128u + 32 * og + 8 * q4);
        const uint32_t ow[4] = {ou.x, ou.y, ou.z, ou.w};
        const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float da0 = acc_da[4 * ogi + j][2 * hh], da1 = acc_da[4 * ogi + j][2 * hh + 1];
          const float o0 = bf16lo(ow[j]), o1 = bf16hi(ow[j]);
          const float s0 = sigmoid_f32(bf16lo(gw[j])), s1 = sigmoid_f32(bf16hi(gw[j]));
          d_o[j] = pack_bf16(da0 * s0, da1 * s1);
          d_g[j] = pack_bf16(da0 * o0 * (s0 * (1.f - s0)), da1 * o1 * (s1 * (1.f - s1)));
          dl[hh] = fmaf(o0, bf16lo(d_o[j]), fmaf(o1, bf16hi(d_o[j]), dl[hh]));
        }
      }
      const float dsum = quad_sum(dl[hh]);
      if (valid_h[hh]) {
        stg128(p.dov + (static_cast<size_t>(og) * LL + tk_h[hh]) * 32u + 8 * q4, make_uint4(d_o[0], d_o[1], d_o[2], d_o[3]));
        sts128(sbase + kOffAct + static_cast<uint32_t>(lr) * 256u + static_cast<uint32_t>(4 * og + q4) * 16u,
               make_uint4(d_g[0], d_g[1], d_g[2], d_g[3]));
        if (p.delta != nullptr && q4 == 0) p.delta[static_cast<size_t>(og) * LL + tk_h[hh]] = dsum;
      }
    }
  }

  cp_async_wait<0>();
  __syncthreads();

  // dX_g[:, h_o*64..+63] = dG @ W_G[:, h_o*64..+63]
  uint32_t wb_b1[2];
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) wb_b1[kb] = ta_b1_woff(g8, 4 * kb + q4);

#pragma unroll
  for (int nt = 0; nt < 8; ++nt) acc_da[nt][0] = acc_da[nt][1] = acc_da[nt][2] = acc_da[nt][3] = 0.f;
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const uint32_t wbase = sbase + static_cast<uint32_t>(b) * kB3WBytes + static_cast<uint32_t>(h_o * 8 * 8 * 128);
    uint32_t ga[4][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int lr = warp * 16 + g8 + 8 * hh;
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const uint4 u = live_h[hh]
            ? lds128(sbase + kOffAct + static_cast<uint32_t>(lr) * 256u + static_cast<uint32_t>(8 * b + 4 * kb + q4) * 16u)
            : make_uint4(0u, 0u, 0u, 0u);
        ga[2 * kb][hh] = u.x; ga[2 * kb][2 + hh] = u.y;
        ga[2 * kb + 1][hh] = u.z; ga[2 * kb + 1][2 + hh] = u.w;
      }
    }
    uint4 bng = lds128(wbase + wb_b1[0]);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint4 bc = bng;
        if (kb * 8 + nt < 15) {
          const int nxt = kb * 8 + nt + 1;
          bng = lds128(wbase + wb_b1[nxt >> 3] + static_cast<uint32_t>(nxt & 7) * 8u * 128u);
        }
        mma16816(acc_da[nt], ga[2 * kb], bc.x, bc.y);
        mma16816(acc_da[nt], ga[2 * kb + 1], bc.z, bc.w);
      }
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (!valid_h[hh]) continue;
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = h_o * 2 + ogi;
      uint4 v;
      if (live_h[hh]) {
        v.x = pack_bf16(acc_da[4 * ogi + 0][2 * hh], acc_da[4 * ogi + 0][2 * hh + 1]);
        v.y = pack_bf16(acc_da[4 * ogi + 1][2 * hh], acc_da[4 * ogi + 1][2 * hh + 1]);
        v.z = pack_bf16(acc_da[4 * ogi + 2][2 * hh], acc_da[4 * ogi + 2][2 * hh + 1]);
        v.w = pack_bf16(acc_da[4 * ogi + 3][2 * hh], acc_da[4 * ogi + 3][2 * hh + 1]);
      } else {
        v = make_uint4(0u, 0u, 0u, 0u);
      }
      stg128(p.dxg + tk_h[hh] * 128u + 32 * og + 8 * q4, v);
    }
  }
}

// =============================================================================
// SEAM 2 Chunked (attention-frame [row_off, row_off + row_cnt) for v6 L > 256)
//   - o_ring [4, Tc, 32] & g_ring [Tc, 128] are 100% coalesced & L2-hot!
//   - Optional WRITE_O_TAPE streams O from o_ring to o_tape[4, LL, 32] (.cs).
//   - r0 keeps Z_ta in SMEM (NEVER written or read from HBM!).
//   - r1 streams Z_ta ONCE to z_ta_out (never re-read from HBM!) at 2 CTAs/SM.
// =============================================================================
struct Seam2ChunkParams {
  const bf* o;                  // [4, Tc, 32] compact chunk attention frame
  const bf* g;                  // [Tc, 128] chunk attention frame
  const bf* wo;                 // [128, 128] BF16 (Ariax Bio f1_channel order)
  const bf* bo_bf16;            // [128] BF16 nullable
  const bf* res;                // [T, 128] module frame nullable (Z_in)
  const uint8_t* seq_mask;      // [L] nullable
  const uint8_t* keep_u8;       // [L, 128] nullable (indexed by bc)
  const float* kr_ptr;          // device scalar keep_rate nullable
  bf* o_tape;                   // [4, LL, 32] nullable (rec1 O tape stream)
  bf* z_ta_out;                 // [T, 128] module frame nullable (rec1 Z_ta)
  const float* ln_scale;        // [128] FP32
  const float* ln_offset;       // [128] FP32
  const bf* w1;                 // [128, 512] BF16 Haiku [in, out]
  const float* b1;              // [512] FP32
  const bf* w2;                 // [512, 128] BF16 Haiku [in, out]
  const float* b2;              // [128] FP32
  bf* z_out;                    // [T, 128] module frame
  uint32_t* relu_mask_u32;      // [T, 16] nullable
  float* tape_ln_stats_out;     // [T, 2] nullable
  int L, row_off, row_cnt, transposed;
  float eps;
  FastDiv fdL;
};

template <bool DROP, bool WRITE_O_TAPE>
__global__ void __launch_bounds__(128, 2)
tc2_wf_seam2_f3_pt_chunk_r0_bm64_128t_kernel(const Seam2ChunkParams p) {
  constexpr int BM = 64;
  constexpr int BH = 32;
  constexpr int kThreads = 128;
  constexpr int kChunksC = kD / 8;    // 16
  constexpr int kChunksH = BH / 8;    // 4
  constexpr int kHSteps = kH / BH;    // 16
  constexpr int kW1Chunks = kD * kChunksH;
  constexpr int kW2Chunks = BH * kChunksC;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sX_raw = reinterpret_cast<uint4*>(smem_raw);       // 16 KiB
  uint4* sX_ln  = sX_raw + BM * kChunksC;                   // 16 KiB
  uint4* sW1    = sX_ln + BM * kChunksC;                    //  8 KiB
  uint4* sW2    = sW1 + kW1Chunks;                          //  8 KiB
  float* bo_s   = reinterpret_cast<float*>(sW2 + kW2Chunks);// 512 B
  const uint32_t sb_wo = smem_u32(sX_ln);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..3 (16 rows/warp)
  const int lane = tid & 31;
  const int g8 = lane >> 2;
  const int q4 = lane & 3;
  const uint32_t L = static_cast<uint32_t>(p.L);
  const size_t LL = static_cast<size_t>(L) * static_cast<size_t>(L);
  const size_t Tc = static_cast<size_t>(p.row_cnt) * static_cast<size_t>(L);
  const size_t ro_base = static_cast<size_t>(p.row_off) * static_cast<size_t>(L);
  const size_t tk_base = static_cast<size_t>(blockIdx.x) * BM;
  const int row_lo_loc = warp * 16 + g8;
  const int row_hi_loc = row_lo_loc + 8;

  for (int i = tid; i < 128 * 16; i += kThreads) {
    const int r = i >> 4, c = i & 15;
    cp_async16_nb(sb_wo + f3_w32_off(r, c),
                  p.wo + static_cast<size_t>(ta_f1_channel(r)) * 128u + c * 8);
  }
  if (tid < 128) bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
  cp_async_commit();

  size_t drow_h[2], tk_h[2];
  unsigned bc_h[2];
  bool valid_h[2], live_h[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const size_t tk = tk_base + static_cast<size_t>(row_lo_loc + 8 * hh);
    tk_h[hh] = tk;
    valid_h[hh] = (tk < Tc);
    if (valid_h[hh]) {
      const uint32_t gt = static_cast<uint32_t>(ro_base + tk);
      uint32_t bc = 0u;
      const uint32_t ar = p.fdL.div_u(gt, bc);
      live_h[hh] = (!p.seq_mask) || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
      drow_h[hh] = p.transposed ? (static_cast<size_t>(bc) * L + ar) : static_cast<size_t>(gt);
      bc_h[hh] = bc;
    } else {
      live_h[hh] = false; drow_h[hh] = 0u; bc_h[hh] = 0u;
    }
  }

  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (live_h[hh]) {
      const uint32_t gt = static_cast<uint32_t>(ro_base + tk_h[hh]);
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 ov = ldg128(p.o + (static_cast<size_t>(kb) * Tc + tk_h[hh]) * 32u + 8 * q4);
        if constexpr (WRITE_O_TAPE) {
          st_cs_u4(p.o_tape + (static_cast<size_t>(kb) * LL + gt) * 32u + 8 * q4, ov);
        }
        const uint4 gv = ldg128(p.g + tk_h[hh] * 128u + 32 * kb + 8 * q4);
        a[2 * kb][hh] = gate_pair(ov.x, gv.x); a[2 * kb][2 + hh] = gate_pair(ov.y, gv.y);
        a[2 * kb + 1][hh] = gate_pair(ov.z, gv.z); a[2 * kb + 1][2 + hh] = gate_pair(ov.w, gv.w);
      }
    } else {
      if constexpr (WRITE_O_TAPE) {
        if (valid_h[hh]) {
          const uint32_t gt = static_cast<uint32_t>(ro_base + tk_h[hh]);
#pragma unroll
          for (int kb = 0; kb < 4; ++kb)
            st_cs_u4(p.o_tape + (static_cast<size_t>(kb) * LL + gt) * 32u + 8 * q4, make_uint4(0u, 0u, 0u, 0u));
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb)
        a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  uint32_t wb[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb[kb] = f3_wb_off(g8, 4 * kb + q4);
  const float inv_kr = DROP ? safe_inv_kr(p.kr_ptr) : 1.f;
#pragma unroll
  for (int h_o = 0; h_o < 2; ++h_o) {
    float acc[8][4];
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = h_o * 2 + ogi;
      const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
      const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
      acc[4 * ogi + 0][0] = acc[4 * ogi + 0][2] = b0.x; acc[4 * ogi + 0][1] = acc[4 * ogi + 0][3] = b0.y;
      acc[4 * ogi + 1][0] = acc[4 * ogi + 1][2] = b0.z; acc[4 * ogi + 1][1] = acc[4 * ogi + 1][3] = b0.w;
      acc[4 * ogi + 2][0] = acc[4 * ogi + 2][2] = b1.x; acc[4 * ogi + 2][1] = acc[4 * ogi + 2][3] = b1.y;
      acc[4 * ogi + 3][0] = acc[4 * ogi + 3][2] = b1.z; acc[4 * ogi + 3][1] = acc[4 * ogi + 3][3] = b1.w;
    }
    const uint32_t w_half = sb_wo + static_cast<uint32_t>(h_o * 8 * 8 * 256);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint4 bc = lds128(w_half + wb[kb] + static_cast<uint32_t>(nt) * 8u * 256u);
        mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int lr = row_lo_loc + 8 * hh;
#pragma unroll
      for (int ogi = 0; ogi < 2; ++ogi) {
        const int og = h_o * 2 + ogi;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (live_h[hh]) {
          v.x = pack_bf16(acc[4 * ogi + 0][2 * hh], acc[4 * ogi + 0][2 * hh + 1]);
          v.y = pack_bf16(acc[4 * ogi + 1][2 * hh], acc[4 * ogi + 1][2 * hh + 1]);
          v.z = pack_bf16(acc[4 * ogi + 2][2 * hh], acc[4 * ogi + 2][2 * hh + 1]);
          v.w = pack_bf16(acc[4 * ogi + 3][2 * hh], acc[4 * ogi + 3][2 * hh + 1]);
          if constexpr (DROP) {
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(bc_h[hh]) * 128u + 32 * og + 8 * q4));
            v = apply_keep_u8_u4(v, kv, inv_kr);
          }
          if (p.res != nullptr) {
            const uint4 rv = ldg128(p.res + drow_h[hh] * 128u + 32 * og + 8 * q4);
            v = make_uint4(add_bf16x2_rn(rv.x, v.x), add_bf16x2_rn(rv.y, v.y),
                           add_bf16x2_rn(rv.z, v.z), add_bf16x2_rn(rv.w, v.w));
          }
        }
        sX_raw[swz_chunk<kChunksC>(lr, 4 * og + q4)] = v;
      }
    }
  }
  __syncthreads();

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.w2);
  const int w1_g_stride = kH / 8;
#pragma unroll
  for (int idx = tid; idx < kW1Chunks; idx += kThreads)
    cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * w1_g_stride + (idx & (kChunksH - 1)));
  cp_async_commit();

  // Exact r0_128t LN order (matches seam2_f3_pt_kernel<64,32,...,2> bit-for-bit!)
  {
    const uint32_t gmask = (lane & ~3u);
    const uint32_t qmask = 0xfu << gmask;
    float sum_lo = 0.f, sum_hi = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + q4;
      const uint4 vlo = sX_raw[swz_chunk<kChunksC>(row_lo_loc, c8)];
      const uint4 vhi = sX_raw[swz_chunk<kChunksC>(row_hi_loc, c8)];
      const uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
      const uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        sum_lo += bf16lo(pl[e]) + bf16hi(pl[e]);
        sum_hi += bf16lo(ph[e]) + bf16hi(ph[e]);
      }
    }
    sum_lo += __shfl_xor_sync(qmask, sum_lo, 1); sum_lo += __shfl_xor_sync(qmask, sum_lo, 2);
    sum_hi += __shfl_xor_sync(qmask, sum_hi, 1); sum_hi += __shfl_xor_sync(qmask, sum_hi, 2);
    const float mean_lo = live_h[0] ? (sum_lo * kInvD) : 0.f;
    const float mean_hi = live_h[1] ? (sum_hi * kInvD) : 0.f;
    float var_lo = 0.f, var_hi = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + q4;
      const uint4 vlo = sX_raw[swz_chunk<kChunksC>(row_lo_loc, c8)];
      const uint4 vhi = sX_raw[swz_chunk<kChunksC>(row_hi_loc, c8)];
      const uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
      const uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float dl0 = bf16lo(pl[e]) - mean_lo, dl1 = bf16hi(pl[e]) - mean_lo;
        const float dh0 = bf16lo(ph[e]) - mean_hi, dh1 = bf16hi(ph[e]) - mean_hi;
        var_lo = fmaf(dl0, dl0, fmaf(dl1, dl1, var_lo));
        var_hi = fmaf(dh0, dh0, fmaf(dh1, dh1, var_hi));
      }
    }
    var_lo += __shfl_xor_sync(qmask, var_lo, 1); var_lo += __shfl_xor_sync(qmask, var_lo, 2);
    var_hi += __shfl_xor_sync(qmask, var_hi, 1); var_hi += __shfl_xor_sync(qmask, var_hi, 2);
    const float rstd_lo = live_h[0] ? rsqrtf(var_lo * kInvD + p.eps) : 0.f;
    const float rstd_hi = live_h[1] ? rsqrtf(var_hi * kInvD + p.eps) : 0.f;
    const float4* sc4 = reinterpret_cast<const float4*>(p.ln_scale);
    const float4* of4 = reinterpret_cast<const float4*>(p.ln_offset);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + q4;
      const uint4 vlo = sX_raw[swz_chunk<kChunksC>(row_lo_loc, c8)];
      const uint4 vhi = sX_raw[swz_chunk<kChunksC>(row_hi_loc, c8)];
      const uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
      const uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
      const float4 s0 = __ldg(sc4 + c8 * 2 + 0), s1 = __ldg(sc4 + c8 * 2 + 1);
      const float4 o0 = __ldg(of4 + c8 * 2 + 0), o1 = __ldg(of4 + c8 * 2 + 1);
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
      uint32_t out_lo[4], out_hi[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        out_lo[e] = pack_bf16(
            live_h[0] ? ((bf16lo(pl[e]) - mean_lo) * rstd_lo * sv[2 * e] + ov[2 * e]) : 0.f,
            live_h[0] ? ((bf16hi(pl[e]) - mean_lo) * rstd_lo * sv[2 * e + 1] + ov[2 * e + 1]) : 0.f);
        out_hi[e] = pack_bf16(
            live_h[1] ? ((bf16lo(ph[e]) - mean_hi) * rstd_hi * sv[2 * e] + ov[2 * e]) : 0.f,
            live_h[1] ? ((bf16hi(ph[e]) - mean_hi) * rstd_hi * sv[2 * e + 1] + ov[2 * e + 1]) : 0.f);
      }
      sX_ln[swz_chunk<kChunksC>(row_lo_loc, c8)] = make_uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]);
      sX_ln[swz_chunk<kChunksC>(row_hi_loc, c8)] = make_uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15, lm_x_c8 = lane >> 4, lm_b_r2 = lane & 15, lm_b_n8 = lane >> 4;
  float acc_y[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) acc_y[n][0] = acc_y[n][1] = acc_y[n][2] = acc_y[n][3] = 0.f;

#pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH;
#pragma unroll
    for (int idx = tid; idx < kW2Chunks; idx += kThreads)
      cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (h0 + (idx / kChunksC)) * kChunksC + (idx & (kChunksC - 1)));
    cp_async_commit();

    float acc_h[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_h[j][0] = acc_h[j][1] = acc_h[j][2] = acc_h[j][3] = 0.f;
#pragma unroll
    for (int k16 = 0; k16 < (kD / 16); ++k16) {
      uint32_t af[4];
      ldsm_x4(af, smem_u32(&sX_ln[swz_chunk<kChunksC>(warp * 16 + lm_r, k16 * 2 + lm_x_c8)]));
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW1[swz_chunk<kChunksH>(k16 * 16 + lm_b_r2, np * 2 + lm_b_n8)]));
        mma16816(acc_h[np * 2 + 0], af, bp[0], bp[1]);
        mma16816(acc_h[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    uint32_t h_bf16[2][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b1 + h0 + j * 8 + 2 * q4));
      const uint32_t bb = pack_bf16(bv.x, bv.y);
      const uint32_t p_lo = add_bf16x2_rn(pack_bf16(acc_h[j][0], acc_h[j][1]), bb);
      const uint32_t p_hi = add_bf16x2_rn(pack_bf16(acc_h[j][2], acc_h[j][3]), bb);
      const int kt = j >> 1;
      if ((j & 1) == 0) { h_bf16[kt][0] = max_bf16x2_zero(p_lo); h_bf16[kt][1] = max_bf16x2_zero(p_hi); }
      else              { h_bf16[kt][2] = max_bf16x2_zero(p_lo); h_bf16[kt][3] = max_bf16x2_zero(p_hi); }
    }
    cp_async_wait<0>();
    __syncthreads();
    if (hs + 1 < kHSteps) {
      const int n8_base = ((hs + 1) * BH) >> 3;
#pragma unroll
      for (int idx = tid; idx < kW1Chunks; idx += kThreads)
        cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * w1_g_stride + n8_base + (idx & (kChunksH - 1)));
      cp_async_commit();
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int w_k = kt * 16 + lm_b_r2;
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW2[swz_chunk<kChunksC>(w_k, np * 2 + lm_b_n8)]));
        mma16816(acc_y[np * 2 + 0], h_bf16[kt], bp[0], bp[1]);
        mma16816(acc_y[np * 2 + 1], h_bf16[kt], bp[2], bp[3]);
      }
    }
    if (hs + 1 < kHSteps) {
      cp_async_wait<0>();
      __syncthreads();
    }
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b2 + n * 8 + 2 * q4));
    const uint32_t bb = pack_bf16(bv.x, bv.y);
    *(reinterpret_cast<uint32_t*>(&sX_ln[swz_chunk<kChunksC>(row_lo_loc, n)]) + q4) =
        add_bf16x2_rn(pack_bf16(acc_y[n][0], acc_y[n][1]), bb);
    *(reinterpret_cast<uint32_t*>(&sX_ln[swz_chunk<kChunksC>(row_hi_loc, n)]) + q4) =
        add_bf16x2_rn(pack_bf16(acc_y[n][2], acc_y[n][3]), bb);
  }
  __syncthreads();
#pragma unroll
  for (int idx = tid; idx < BM * kChunksC; idx += kThreads) {
    const int r_loc = idx / kChunksC, c8 = idx & (kChunksC - 1);
    const size_t tk = tk_base + static_cast<size_t>(r_loc);
    if (tk >= Tc) continue;
    const uint32_t gt = static_cast<uint32_t>(ro_base + tk);
    uint32_t bc = 0u;
    const uint32_t ar = p.fdL.div_u(gt, bc);
    const bool live = (!p.seq_mask) || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
    const size_t drow = p.transposed ? (static_cast<size_t>(bc) * L + ar) : static_cast<size_t>(gt);
    uint4 ov = make_uint4(0u, 0u, 0u, 0u);
    if (live) {
      const uint4 pv = sX_ln[swz_chunk<kChunksC>(r_loc, c8)];
      const uint4 rv = sX_raw[swz_chunk<kChunksC>(r_loc, c8)];
      ov = make_uint4(add_bf16x2_rn(rv.x, pv.x), add_bf16x2_rn(rv.y, pv.y),
                      add_bf16x2_rn(rv.z, pv.z), add_bf16x2_rn(rv.w, pv.w));
    }
    st_cs_u4(p.z_out + drow * kD + c8 * 8, ov);
  }
}

template <bool DROP, bool WRITE_O_TAPE>
__global__ void __launch_bounds__(256, 2)
tc2_wf_seam2_f3_pt_chunk_r0_bm64_256t_kernel(const Seam2ChunkParams p) {
  constexpr int BM = 64;
  constexpr int BH = 32;
  constexpr int kThreads = 256;
  constexpr int kChunksC = kD / 8;    // 16
  constexpr int kChunksH = BH / 8;    // 4
  constexpr int kHSteps = kH / BH;    // 16
  constexpr int kW1Chunks = kD * kChunksH;
  constexpr int kW2Chunks = BH * kChunksC;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sX_raw = reinterpret_cast<uint4*>(smem_raw);       // 16 KiB
  uint4* sX_ln  = sX_raw + BM * kChunksC;                   // 16 KiB
  uint4* sW1    = sX_ln + BM * kChunksC;                    //  8 KiB
  uint4* sW2    = sW1 + kW1Chunks;                          //  8 KiB
  float* bo_s   = reinterpret_cast<float*>(sW2 + kW2Chunks);// 512 B
  const uint32_t sb_wo = smem_u32(sX_ln);

  const int tid = threadIdx.x;
  const int warp_all = tid >> 5;
  const int h_o = warp_all >> 2;   // 0 or 1
  const int warp = warp_all & 3;   // 0..3 (16 rows/warp)
  const int lane = tid & 31;
  const int g8 = lane >> 2;
  const int q4 = lane & 3;
  const uint32_t L = static_cast<uint32_t>(p.L);
  const size_t LL = static_cast<size_t>(L) * static_cast<size_t>(L);
  const size_t Tc = static_cast<size_t>(p.row_cnt) * static_cast<size_t>(L);
  const size_t ro_base = static_cast<size_t>(p.row_off) * static_cast<size_t>(L);
  const size_t tk_base = static_cast<size_t>(blockIdx.x) * BM;
  const int row_lo_loc = warp * 16 + g8;
  const int row_hi_loc = row_lo_loc + 8;

  for (int i = tid; i < 128 * 16; i += kThreads) {
    const int r = i >> 4, c = i & 15;
    cp_async16_nb(sb_wo + f3_w32_off(r, c),
                  p.wo + static_cast<size_t>(ta_f1_channel(r)) * 128u + c * 8);
  }
  if (tid < 128) bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
  cp_async_commit();

  size_t drow_h[2], tk_h[2];
  unsigned bc_h[2];
  bool valid_h[2], live_h[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const size_t tk = tk_base + static_cast<size_t>(row_lo_loc + 8 * hh);
    tk_h[hh] = tk;
    valid_h[hh] = (tk < Tc);
    if (valid_h[hh]) {
      const uint32_t gt = static_cast<uint32_t>(ro_base + tk);
      uint32_t bc = 0u;
      const uint32_t ar = p.fdL.div_u(gt, bc);
      live_h[hh] = (!p.seq_mask) || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
      drow_h[hh] = p.transposed ? (static_cast<size_t>(bc) * L + ar) : static_cast<size_t>(gt);
      bc_h[hh] = bc;
    } else {
      live_h[hh] = false; drow_h[hh] = 0u; bc_h[hh] = 0u;
    }
  }

  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (live_h[hh]) {
      const uint32_t gt = static_cast<uint32_t>(ro_base + tk_h[hh]);
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 ov = ldg128(p.o + (static_cast<size_t>(kb) * Tc + tk_h[hh]) * 32u + 8 * q4);
        if constexpr (WRITE_O_TAPE) {
          if (h_o == 0) st_cs_u4(p.o_tape + (static_cast<size_t>(kb) * LL + gt) * 32u + 8 * q4, ov);
        }
        const uint4 gv = ldg128(p.g + tk_h[hh] * 128u + 32 * kb + 8 * q4);
        a[2 * kb][hh] = gate_pair(ov.x, gv.x); a[2 * kb][2 + hh] = gate_pair(ov.y, gv.y);
        a[2 * kb + 1][hh] = gate_pair(ov.z, gv.z); a[2 * kb + 1][2 + hh] = gate_pair(ov.w, gv.w);
      }
    } else {
      if constexpr (WRITE_O_TAPE) {
        if (valid_h[hh] && h_o == 0) {
          const uint32_t gt = static_cast<uint32_t>(ro_base + tk_h[hh]);
#pragma unroll
          for (int kb = 0; kb < 4; ++kb)
            st_cs_u4(p.o_tape + (static_cast<size_t>(kb) * LL + gt) * 32u + 8 * q4, make_uint4(0u, 0u, 0u, 0u));
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb)
        a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  uint32_t wb[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb[kb] = f3_wb_off(g8, 4 * kb + q4);
  const float inv_kr = DROP ? safe_inv_kr(p.kr_ptr) : 1.f;
  float acc[8][4];
#pragma unroll
  for (int ogi = 0; ogi < 2; ++ogi) {
    const int og = h_o * 2 + ogi;
    const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
    const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
    acc[4 * ogi + 0][0] = acc[4 * ogi + 0][2] = b0.x; acc[4 * ogi + 0][1] = acc[4 * ogi + 0][3] = b0.y;
    acc[4 * ogi + 1][0] = acc[4 * ogi + 1][2] = b0.z; acc[4 * ogi + 1][1] = acc[4 * ogi + 1][3] = b0.w;
    acc[4 * ogi + 2][0] = acc[4 * ogi + 2][2] = b1.x; acc[4 * ogi + 2][1] = acc[4 * ogi + 2][3] = b1.y;
    acc[4 * ogi + 3][0] = acc[4 * ogi + 3][2] = b1.z; acc[4 * ogi + 3][1] = acc[4 * ogi + 3][3] = b1.w;
  }
  const uint32_t w_half = sb_wo + static_cast<uint32_t>(h_o * 8 * 8 * 256);
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const uint4 bc = lds128(w_half + wb[kb] + static_cast<uint32_t>(nt) * 8u * 256u);
      mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
      mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int lr = row_lo_loc + 8 * hh;
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = h_o * 2 + ogi;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (live_h[hh]) {
        v.x = pack_bf16(acc[4 * ogi + 0][2 * hh], acc[4 * ogi + 0][2 * hh + 1]);
        v.y = pack_bf16(acc[4 * ogi + 1][2 * hh], acc[4 * ogi + 1][2 * hh + 1]);
        v.z = pack_bf16(acc[4 * ogi + 2][2 * hh], acc[4 * ogi + 2][2 * hh + 1]);
        v.w = pack_bf16(acc[4 * ogi + 3][2 * hh], acc[4 * ogi + 3][2 * hh + 1]);
        if constexpr (DROP) {
          const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(bc_h[hh]) * 128u + 32 * og + 8 * q4));
          v = apply_keep_u8_u4(v, kv, inv_kr);
        }
        if (p.res != nullptr) {
          const uint4 rv = ldg128(p.res + drow_h[hh] * 128u + 32 * og + 8 * q4);
          v = make_uint4(add_bf16x2_rn(rv.x, v.x), add_bf16x2_rn(rv.y, v.y),
                         add_bf16x2_rn(rv.z, v.z), add_bf16x2_rn(rv.w, v.w));
        }
      }
      sX_raw[swz_chunk<kChunksC>(lr, 4 * og + q4)] = v;
    }
  }
  __syncthreads();

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.w2);
  const int w1_g_stride = kH / 8;
#pragma unroll
  for (int idx = tid; idx < kW1Chunks; idx += kThreads)
    cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * w1_g_stride + (idx & (kChunksH - 1)));
#pragma unroll
  for (int idx = tid; idx < kW2Chunks; idx += kThreads)
    cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (idx / kChunksC) * kChunksC + (idx & (kChunksC - 1)));
  cp_async_commit();

  {
    const int ln_c8 = tid & 15, ln_r0 = tid >> 4;
    const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(p.ln_scale) + ln_c8 * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(p.ln_scale) + ln_c8 * 2 + 1);
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(p.ln_offset) + ln_c8 * 2 + 0);
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(p.ln_offset) + ln_c8 * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
    for (int rr = ln_r0; rr < BM; rr += 16) {
      const size_t tk = tk_base + static_cast<size_t>(rr);
      bool ok = (tk < Tc);
      if (ok && p.seq_mask != nullptr) {
        uint32_t bc = 0u; const uint32_t ar = p.fdL.div_u(static_cast<uint32_t>(ro_base + tk), bc);
        ok = (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
      }
      if (!ok) {
        sX_ln[swz_chunk<kChunksC>(rr, ln_c8)] = make_uint4(0u, 0u, 0u, 0u);
        continue;
      }
      const uint4 xv = sX_raw[swz_chunk<kChunksC>(rr, ln_c8)];
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      float xf[8], sum = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] = ((e & 1) == 0) ? bf16lo(xp[e >> 1]) : bf16hi(xp[e >> 1]); sum += xf[e]; }
      sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
      sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
      const float mean = sum * kInvD;
      float var = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] -= mean; var = fmaf(xf[e], xf[e], var); }
      var += __shfl_xor_sync(hw_mask, var, 1); var += __shfl_xor_sync(hw_mask, var, 2);
      var += __shfl_xor_sync(hw_mask, var, 4); var += __shfl_xor_sync(hw_mask, var, 8);
      const float rstd = rsqrtf(var * kInvD + p.eps);
      uint4 out4;
      out4.x = pack_bf16(xf[0] * rstd * sv[0] + ov[0], xf[1] * rstd * sv[1] + ov[1]);
      out4.y = pack_bf16(xf[2] * rstd * sv[2] + ov[2], xf[3] * rstd * sv[3] + ov[3]);
      out4.z = pack_bf16(xf[4] * rstd * sv[4] + ov[4], xf[5] * rstd * sv[5] + ov[5]);
      out4.w = pack_bf16(xf[6] * rstd * sv[6] + ov[6], xf[7] * rstd * sv[7] + ov[7]);
      sX_ln[swz_chunk<kChunksC>(rr, ln_c8)] = out4;
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15, lm_x_c8 = lane >> 4, lm_b_r2 = lane & 15, lm_b_n8 = lane >> 4;
  float acc_y[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) acc_y[n][0] = acc_y[n][1] = acc_y[n][2] = acc_y[n][3] = 0.f;
  const int np_w2_base = h_o * 4;

#pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH;
    float acc_h[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_h[j][0] = acc_h[j][1] = acc_h[j][2] = acc_h[j][3] = 0.f;
#pragma unroll
    for (int k16 = 0; k16 < (kD / 16); ++k16) {
      uint32_t af[4];
      ldsm_x4(af, smem_u32(&sX_ln[swz_chunk<kChunksC>(warp * 16 + lm_r, k16 * 2 + lm_x_c8)]));
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW1[swz_chunk<kChunksH>(k16 * 16 + lm_b_r2, np * 2 + lm_b_n8)]));
        mma16816(acc_h[np * 2 + 0], af, bp[0], bp[1]);
        mma16816(acc_h[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    uint32_t h_bf16[2][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b1 + h0 + j * 8 + 2 * q4));
      const uint32_t bb = pack_bf16(bv.x, bv.y);
      const uint32_t p_lo = add_bf16x2_rn(pack_bf16(acc_h[j][0], acc_h[j][1]), bb);
      const uint32_t p_hi = add_bf16x2_rn(pack_bf16(acc_h[j][2], acc_h[j][3]), bb);
      const int kt = j >> 1;
      if ((j & 1) == 0) { h_bf16[kt][0] = max_bf16x2_zero(p_lo); h_bf16[kt][1] = max_bf16x2_zero(p_hi); }
      else              { h_bf16[kt][2] = max_bf16x2_zero(p_lo); h_bf16[kt][3] = max_bf16x2_zero(p_hi); }
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int w_k = kt * 16 + lm_b_r2;
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW2[swz_chunk<kChunksC>(w_k, (np_w2_base + np) * 2 + lm_b_n8)]));
        mma16816(acc_y[np * 2 + 0], h_bf16[kt], bp[0], bp[1]);
        mma16816(acc_y[np * 2 + 1], h_bf16[kt], bp[2], bp[3]);
      }
    }
    if (hs + 1 < kHSteps) {
      __syncthreads();
      const int h_next = (hs + 1) * BH;
      const int n8_base = h_next >> 3;
#pragma unroll
      for (int idx = tid; idx < kW1Chunks; idx += kThreads)
        cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * w1_g_stride + n8_base + (idx & (kChunksH - 1)));
#pragma unroll
      for (int idx = tid; idx < kW2Chunks; idx += kThreads)
        cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (h_next + (idx / kChunksC)) * kChunksC + (idx & (kChunksC - 1)));
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
    }
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int ng = h_o * 8 + n;
    const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b2 + ng * 8 + 2 * q4));
    const uint32_t bb = pack_bf16(bv.x, bv.y);
    *(reinterpret_cast<uint32_t*>(&sX_ln[swz_chunk<kChunksC>(row_lo_loc, ng)]) + q4) =
        add_bf16x2_rn(pack_bf16(acc_y[n][0], acc_y[n][1]), bb);
    *(reinterpret_cast<uint32_t*>(&sX_ln[swz_chunk<kChunksC>(row_hi_loc, ng)]) + q4) =
        add_bf16x2_rn(pack_bf16(acc_y[n][2], acc_y[n][3]), bb);
  }
  __syncthreads();
#pragma unroll
  for (int idx = tid; idx < BM * kChunksC; idx += kThreads) {
    const int r_loc = idx / kChunksC, c8 = idx & (kChunksC - 1);
    const size_t tk = tk_base + static_cast<size_t>(r_loc);
    if (tk >= Tc) continue;
    const uint32_t gt = static_cast<uint32_t>(ro_base + tk);
    uint32_t bc = 0u;
    const uint32_t ar = p.fdL.div_u(gt, bc);
    const bool live = (!p.seq_mask) || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
    const size_t drow = p.transposed ? (static_cast<size_t>(bc) * L + ar) : static_cast<size_t>(gt);
    uint4 ov = make_uint4(0u, 0u, 0u, 0u);
    if (live) {
      const uint4 pv = sX_ln[swz_chunk<kChunksC>(r_loc, c8)];
      const uint4 rv = sX_raw[swz_chunk<kChunksC>(r_loc, c8)];
      ov = make_uint4(add_bf16x2_rn(rv.x, pv.x), add_bf16x2_rn(rv.y, pv.y),
                      add_bf16x2_rn(rv.z, pv.z), add_bf16x2_rn(rv.w, pv.w));
    }
    st_cs_u4(p.z_out + drow * kD + c8 * 8, ov);
  }
}

template <bool DROP, bool WRITE_O_TAPE>
__global__ void __launch_bounds__(256, 1)
tc2_wf_seam2_f3_pt_chunk_r0_bm128_kernel(const Seam2ChunkParams p) {
  constexpr int BM = 128;
  constexpr int BH = 32;
  constexpr int kThreads = 256;
  constexpr int kChunksC = kD / 8;    // 16
  constexpr int kChunksH = BH / 8;    // 4
  constexpr int kHSteps = kH / BH;    // 16
  constexpr int kW1Chunks = kD * kChunksH;
  constexpr int kW2Chunks = BH * kChunksC;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sX_raw = reinterpret_cast<uint4*>(smem_raw);        // 32 KiB
  uint4* sX_ln  = sX_raw + BM * kChunksC;                    // 32 KiB
  uint4* sW1    = sX_ln + BM * kChunksC;                     //  8 KiB
  uint4* sW2    = sW1 + kW1Chunks;                           //  8 KiB
  float* bo_s   = reinterpret_cast<float*>(sW2 + kW2Chunks); // 512 B
  const uint32_t sb_wo = smem_u32(sX_ln);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g8 = lane >> 2;
  const int q4 = lane & 3;
  const uint32_t L = static_cast<uint32_t>(p.L);
  const size_t LL = static_cast<size_t>(L) * static_cast<size_t>(L);
  const size_t Tc = static_cast<size_t>(p.row_cnt) * static_cast<size_t>(L);
  const size_t ro_base = static_cast<size_t>(p.row_off) * static_cast<size_t>(L);
  const size_t tk_base = static_cast<size_t>(blockIdx.x) * BM;
  const int row_lo_loc = warp_id * 16 + g8;
  const int row_hi_loc = row_lo_loc + 8;

  for (int i = tid; i < 128 * 16; i += kThreads) {
    const int r = i >> 4, c = i & 15;
    cp_async16_nb(sb_wo + f3_w32_off(r, c),
                  p.wo + static_cast<size_t>(ta_f1_channel(r)) * 128u + c * 8);
  }
  if (tid < 128) bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
  cp_async_commit();

  size_t drow_h[2], tk_h[2];
  unsigned bc_h[2];
  bool valid_h[2], live_h[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const size_t tk = tk_base + static_cast<size_t>(row_lo_loc + 8 * hh);
    tk_h[hh] = tk;
    valid_h[hh] = (tk < Tc);
    if (valid_h[hh]) {
      const uint32_t gt = static_cast<uint32_t>(ro_base + tk);
      uint32_t bc = 0u;
      const uint32_t ar = p.fdL.div_u(gt, bc);
      live_h[hh] = (!p.seq_mask) || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
      drow_h[hh] = p.transposed ? (static_cast<size_t>(bc) * L + ar) : static_cast<size_t>(gt);
      bc_h[hh] = bc;
    } else {
      live_h[hh] = false; drow_h[hh] = 0u; bc_h[hh] = 0u;
    }
  }

  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (live_h[hh]) {
      const uint32_t gt = static_cast<uint32_t>(ro_base + tk_h[hh]);
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 ov = ldg128(p.o + (static_cast<size_t>(kb) * Tc + tk_h[hh]) * 32u + 8 * q4);
        if constexpr (WRITE_O_TAPE) {
          st_cs_u4(p.o_tape + (static_cast<size_t>(kb) * LL + gt) * 32u + 8 * q4, ov);
        }
        const uint4 gv = ldg128(p.g + tk_h[hh] * 128u + 32 * kb + 8 * q4);
        a[2 * kb][hh] = gate_pair(ov.x, gv.x); a[2 * kb][2 + hh] = gate_pair(ov.y, gv.y);
        a[2 * kb + 1][hh] = gate_pair(ov.z, gv.z); a[2 * kb + 1][2 + hh] = gate_pair(ov.w, gv.w);
      }
    } else {
      if constexpr (WRITE_O_TAPE) {
        if (valid_h[hh]) {
          const uint32_t gt = static_cast<uint32_t>(ro_base + tk_h[hh]);
#pragma unroll
          for (int kb = 0; kb < 4; ++kb)
            st_cs_u4(p.o_tape + (static_cast<size_t>(kb) * LL + gt) * 32u + 8 * q4, make_uint4(0u, 0u, 0u, 0u));
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb)
        a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  uint32_t wb[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb[kb] = f3_wb_off(g8, 4 * kb + q4);
  const float inv_kr = DROP ? safe_inv_kr(p.kr_ptr) : 1.f;
#pragma unroll
  for (int h_o = 0; h_o < 2; ++h_o) {
    float acc[8][4];
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = h_o * 2 + ogi;
      const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
      const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
      acc[4 * ogi + 0][0] = acc[4 * ogi + 0][2] = b0.x; acc[4 * ogi + 0][1] = acc[4 * ogi + 0][3] = b0.y;
      acc[4 * ogi + 1][0] = acc[4 * ogi + 1][2] = b0.z; acc[4 * ogi + 1][1] = acc[4 * ogi + 1][3] = b0.w;
      acc[4 * ogi + 2][0] = acc[4 * ogi + 2][2] = b1.x; acc[4 * ogi + 2][1] = acc[4 * ogi + 2][3] = b1.y;
      acc[4 * ogi + 3][0] = acc[4 * ogi + 3][2] = b1.z; acc[4 * ogi + 3][1] = acc[4 * ogi + 3][3] = b1.w;
    }
    const uint32_t w_half = sb_wo + static_cast<uint32_t>(h_o * 8 * 8 * 256);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint4 bc = lds128(w_half + wb[kb] + static_cast<uint32_t>(nt) * 8u * 256u);
        mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int lr = row_lo_loc + 8 * hh;
#pragma unroll
      for (int ogi = 0; ogi < 2; ++ogi) {
        const int og = h_o * 2 + ogi;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (live_h[hh]) {
          v.x = pack_bf16(acc[4 * ogi + 0][2 * hh], acc[4 * ogi + 0][2 * hh + 1]);
          v.y = pack_bf16(acc[4 * ogi + 1][2 * hh], acc[4 * ogi + 1][2 * hh + 1]);
          v.z = pack_bf16(acc[4 * ogi + 2][2 * hh], acc[4 * ogi + 2][2 * hh + 1]);
          v.w = pack_bf16(acc[4 * ogi + 3][2 * hh], acc[4 * ogi + 3][2 * hh + 1]);
          if constexpr (DROP) {
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(bc_h[hh]) * 128u + 32 * og + 8 * q4));
            v = apply_keep_u8_u4(v, kv, inv_kr);
          }
          if (p.res != nullptr) {
            const uint4 rv = ldg128(p.res + drow_h[hh] * 128u + 32 * og + 8 * q4);
            v = make_uint4(add_bf16x2_rn(rv.x, v.x), add_bf16x2_rn(rv.y, v.y),
                           add_bf16x2_rn(rv.z, v.z), add_bf16x2_rn(rv.w, v.w));
          }
        }
        sX_raw[swz_chunk<kChunksC>(lr, 4 * og + q4)] = v;
      }
    }
  }
  __syncthreads();

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.w2);
  const int w1_g_stride = kH / 8;
#pragma unroll
  for (int idx = tid; idx < kW1Chunks; idx += kThreads)
    cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * w1_g_stride + (idx & (kChunksH - 1)));
#pragma unroll
  for (int idx = tid; idx < kW2Chunks; idx += kThreads)
    cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (idx / kChunksC) * kChunksC + (idx & (kChunksC - 1)));
  cp_async_commit();

  {
    const int ln_c8 = tid & 15, ln_r0 = tid >> 4;
    const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(p.ln_scale) + ln_c8 * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(p.ln_scale) + ln_c8 * 2 + 1);
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(p.ln_offset) + ln_c8 * 2 + 0);
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(p.ln_offset) + ln_c8 * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
    for (int rr = ln_r0; rr < BM; rr += 16) {
      const size_t tk = tk_base + static_cast<size_t>(rr);
      bool ok = (tk < Tc);
      if (ok && p.seq_mask != nullptr) {
        uint32_t bc = 0u; const uint32_t ar = p.fdL.div_u(static_cast<uint32_t>(ro_base + tk), bc);
        ok = (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
      }
      if (!ok) {
        sX_ln[swz_chunk<kChunksC>(rr, ln_c8)] = make_uint4(0u, 0u, 0u, 0u);
        continue;
      }
      const uint4 xv = sX_raw[swz_chunk<kChunksC>(rr, ln_c8)];
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      float xf[8], sum = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] = ((e & 1) == 0) ? bf16lo(xp[e >> 1]) : bf16hi(xp[e >> 1]); sum += xf[e]; }
      sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
      sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
      const float mean = sum * kInvD;
      float var = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] -= mean; var = fmaf(xf[e], xf[e], var); }
      var += __shfl_xor_sync(hw_mask, var, 1); var += __shfl_xor_sync(hw_mask, var, 2);
      var += __shfl_xor_sync(hw_mask, var, 4); var += __shfl_xor_sync(hw_mask, var, 8);
      const float rstd = rsqrtf(var * kInvD + p.eps);
      uint4 out4;
      out4.x = pack_bf16(xf[0] * rstd * sv[0] + ov[0], xf[1] * rstd * sv[1] + ov[1]);
      out4.y = pack_bf16(xf[2] * rstd * sv[2] + ov[2], xf[3] * rstd * sv[3] + ov[3]);
      out4.z = pack_bf16(xf[4] * rstd * sv[4] + ov[4], xf[5] * rstd * sv[5] + ov[5]);
      out4.w = pack_bf16(xf[6] * rstd * sv[6] + ov[6], xf[7] * rstd * sv[7] + ov[7]);
      sX_ln[swz_chunk<kChunksC>(rr, ln_c8)] = out4;
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15, lm_x_c8 = lane >> 4, lm_b_r2 = lane & 15, lm_b_n8 = lane >> 4;
  float acc_y[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) acc_y[n][0] = acc_y[n][1] = acc_y[n][2] = acc_y[n][3] = 0.f;

#pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH;
    float acc_h[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_h[j][0] = acc_h[j][1] = acc_h[j][2] = acc_h[j][3] = 0.f;
#pragma unroll 1
    for (int k16 = 0; k16 < (kD / 16); ++k16) {
      uint32_t af[4];
      ldsm_x4(af, smem_u32(&sX_ln[swz_chunk<kChunksC>(warp_id * 16 + lm_r, k16 * 2 + lm_x_c8)]));
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW1[swz_chunk<kChunksH>(k16 * 16 + lm_b_r2, np * 2 + lm_b_n8)]));
        mma16816(acc_h[np * 2 + 0], af, bp[0], bp[1]);
        mma16816(acc_h[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    uint32_t h_bf16[2][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b1 + h0 + j * 8 + 2 * q4));
      const uint32_t bb = pack_bf16(bv.x, bv.y);
      const uint32_t p_lo = add_bf16x2_rn(pack_bf16(acc_h[j][0], acc_h[j][1]), bb);
      const uint32_t p_hi = add_bf16x2_rn(pack_bf16(acc_h[j][2], acc_h[j][3]), bb);
      const int kt = j >> 1;
      if ((j & 1) == 0) { h_bf16[kt][0] = max_bf16x2_zero(p_lo); h_bf16[kt][1] = max_bf16x2_zero(p_hi); }
      else              { h_bf16[kt][2] = max_bf16x2_zero(p_lo); h_bf16[kt][3] = max_bf16x2_zero(p_hi); }
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int w_k = kt * 16 + lm_b_r2;
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW2[swz_chunk<kChunksC>(w_k, np * 2 + lm_b_n8)]));
        mma16816(acc_y[np * 2 + 0], h_bf16[kt], bp[0], bp[1]);
        mma16816(acc_y[np * 2 + 1], h_bf16[kt], bp[2], bp[3]);
      }
    }
    if (hs + 1 < kHSteps) {
      __syncthreads();
      const int h_next = (hs + 1) * BH;
      const int n8_base = h_next >> 3;
#pragma unroll
      for (int idx = tid; idx < kW1Chunks; idx += kThreads)
        cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * w1_g_stride + n8_base + (idx & (kChunksH - 1)));
#pragma unroll
      for (int idx = tid; idx < kW2Chunks; idx += kThreads)
        cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (h_next + (idx / kChunksC)) * kChunksC + (idx & (kChunksC - 1)));
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
    }
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b2 + n * 8 + 2 * q4));
    const uint32_t bb = pack_bf16(bv.x, bv.y);
    *(reinterpret_cast<uint32_t*>(&sX_ln[swz_chunk<kChunksC>(row_lo_loc, n)]) + q4) =
        add_bf16x2_rn(pack_bf16(acc_y[n][0], acc_y[n][1]), bb);
    *(reinterpret_cast<uint32_t*>(&sX_ln[swz_chunk<kChunksC>(row_hi_loc, n)]) + q4) =
        add_bf16x2_rn(pack_bf16(acc_y[n][2], acc_y[n][3]), bb);
  }
  __syncthreads();
#pragma unroll
  for (int idx = tid; idx < BM * kChunksC; idx += kThreads) {
    const int r_loc = idx / kChunksC, c8 = idx & (kChunksC - 1);
    const size_t tk = tk_base + static_cast<size_t>(r_loc);
    if (tk >= Tc) continue;
    const uint32_t gt = static_cast<uint32_t>(ro_base + tk);
    uint32_t bc = 0u;
    const uint32_t ar = p.fdL.div_u(gt, bc);
    const bool live = (!p.seq_mask) || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
    const size_t drow = p.transposed ? (static_cast<size_t>(bc) * L + ar) : static_cast<size_t>(gt);
    uint4 ov = make_uint4(0u, 0u, 0u, 0u);
    if (live) {
      const uint4 pv = sX_ln[swz_chunk<kChunksC>(r_loc, c8)];
      const uint4 rv = sX_raw[swz_chunk<kChunksC>(r_loc, c8)];
      ov = make_uint4(add_bf16x2_rn(rv.x, pv.x), add_bf16x2_rn(rv.y, pv.y),
                      add_bf16x2_rn(rv.z, pv.z), add_bf16x2_rn(rv.w, pv.w));
    }
    st_cs_u4(p.z_out + drow * kD + c8 * 8, ov);
  }
}

template <bool DROP, bool SAVE_MASK, bool WRITE_STATS, bool WRITE_O_TAPE>
__global__ void __launch_bounds__(256, 2)
tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel(const Seam2ChunkParams p) {
  constexpr int BM = 128;
  constexpr int BH = 32;
  constexpr int kThreads = 256;
  constexpr int kChunksC = kD / 8;    // 16
  constexpr int kChunksH = BH / 8;    // 4
  constexpr int kHSteps = kH / BH;    // 16
  constexpr int kW1Chunks = kD * kChunksH;
  constexpr int kW2Chunks = BH * kChunksC;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sX   = reinterpret_cast<uint4*>(smem_raw);        // 32 KiB
  uint4* sW1  = sX + BM * kChunksC;                        //  8 KiB
  uint4* sW2  = sW1 + kW1Chunks;                           //  8 KiB
  float* bo_s = reinterpret_cast<float*>(sW2 + kW2Chunks); // 512 B
  const uint32_t sW_wo = smem_u32(sW1);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g8 = lane >> 2;
  const int q4 = lane & 3;
  const uint32_t L = static_cast<uint32_t>(p.L);
  const size_t LL = static_cast<size_t>(L) * static_cast<size_t>(L);
  const size_t Tc = static_cast<size_t>(p.row_cnt) * static_cast<size_t>(L);
  const size_t ro_base = static_cast<size_t>(p.row_off) * static_cast<size_t>(L);
  const size_t tk_base = static_cast<size_t>(blockIdx.x) * BM;
  const int row_lo_loc = warp_id * 16 + g8;
  const int row_hi_loc = row_lo_loc + 8;

  auto issue_wo_kt = [&](int kt, int slot) {
    const uint32_t dst = sW_wo + static_cast<uint32_t>(slot) * 8192u;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e;
      const int r = idx >> 4, c = idx & 15;
      cp_async16_nb(dst + f3_w32_off(r, c),
                    p.wo + static_cast<size_t>(ta_f1_channel(kt * 32 + r)) * 128u + c * 8);
    }
    cp_async_commit();
  };
  issue_wo_kt(0, 0);
  if (tid < 128) bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;

  {
    size_t drow_h[2], tk_h[2];
    unsigned bc_h[2];
    bool valid_h[2], live_h[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const size_t tk = tk_base + static_cast<size_t>(row_lo_loc + 8 * hh);
      tk_h[hh] = tk;
      valid_h[hh] = (tk < Tc);
      if (valid_h[hh]) {
        const uint32_t gt = static_cast<uint32_t>(ro_base + tk);
        uint32_t bc = 0u;
        const uint32_t ar = p.fdL.div_u(gt, bc);
        live_h[hh] = (!p.seq_mask) || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
        drow_h[hh] = p.transposed ? (static_cast<size_t>(bc) * L + ar) : static_cast<size_t>(gt);
        bc_h[hh] = bc;
      } else {
        live_h[hh] = false; drow_h[hh] = 0u; bc_h[hh] = 0u;
      }
    }

    uint32_t a[8][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      if (live_h[hh]) {
        const uint32_t gt = static_cast<uint32_t>(ro_base + tk_h[hh]);
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const uint4 ov = ldg128(p.o + (static_cast<size_t>(kb) * Tc + tk_h[hh]) * 32u + 8 * q4);
          if constexpr (WRITE_O_TAPE) {
            st_cs_u4(p.o_tape + (static_cast<size_t>(kb) * LL + gt) * 32u + 8 * q4, ov);
          }
          const uint4 gv = ldg128(p.g + tk_h[hh] * 128u + 32 * kb + 8 * q4);
          a[2 * kb][hh] = gate_pair(ov.x, gv.x); a[2 * kb][2 + hh] = gate_pair(ov.y, gv.y);
          a[2 * kb + 1][hh] = gate_pair(ov.z, gv.z); a[2 * kb + 1][2 + hh] = gate_pair(ov.w, gv.w);
        }
      } else {
        if constexpr (WRITE_O_TAPE) {
          if (valid_h[hh]) {
            const uint32_t gt = static_cast<uint32_t>(ro_base + tk_h[hh]);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb)
              st_cs_u4(p.o_tape + (static_cast<size_t>(kb) * LL + gt) * 32u + 8 * q4, make_uint4(0u, 0u, 0u, 0u));
          }
        }
#pragma unroll
        for (int kb = 0; kb < 4; ++kb)
          a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
      }
    }

    const float inv_kr = DROP ? safe_inv_kr(p.kr_ptr) : 1.f;
    uint32_t wb[4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) wb[kb] = f3_wb_off(g8, 4 * kb + q4);
    int wslot = 0;
#pragma unroll 1
    for (int og = 0; og < 4; ++og) {
      cp_async_wait<0>();
      __syncthreads();
      if (og < 3) issue_wo_kt(og + 1, wslot ^ 1);
      float acc_og[4][4];
      {
        const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
        const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
        acc_og[0][0] = acc_og[0][2] = b0.x; acc_og[0][1] = acc_og[0][3] = b0.y;
        acc_og[1][0] = acc_og[1][2] = b0.z; acc_og[1][1] = acc_og[1][3] = b0.w;
        acc_og[2][0] = acc_og[2][2] = b1.x; acc_og[2][1] = acc_og[2][3] = b1.y;
        acc_og[3][0] = acc_og[3][2] = b1.z; acc_og[3][1] = acc_og[3][3] = b1.w;
      }
      const uint32_t sw = sW_wo + static_cast<uint32_t>(wslot) * 8192u;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint4 bc = lds128(sw + wb[kb] + static_cast<uint32_t>(nt) * 8u * 256u);
          mma16816(acc_og[nt], a[2 * kb], bc.x, bc.y);
          mma16816(acc_og[nt], a[2 * kb + 1], bc.z, bc.w);
        }
      }
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int lr = row_lo_loc + 8 * hh;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (live_h[hh]) {
          v.x = pack_bf16(acc_og[0][2 * hh], acc_og[0][2 * hh + 1]);
          v.y = pack_bf16(acc_og[1][2 * hh], acc_og[1][2 * hh + 1]);
          v.z = pack_bf16(acc_og[2][2 * hh], acc_og[2][2 * hh + 1]);
          v.w = pack_bf16(acc_og[3][2 * hh], acc_og[3][2 * hh + 1]);
          if constexpr (DROP) {
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + static_cast<size_t>(bc_h[hh]) * 128u + 32 * og + 8 * q4));
            v = apply_keep_u8_u4(v, kv, inv_kr);
          }
          if (p.res != nullptr) {
            const uint4 rv = ldg128(p.res + drow_h[hh] * 128u + 32 * og + 8 * q4);
            v = make_uint4(add_bf16x2_rn(rv.x, v.x), add_bf16x2_rn(rv.y, v.y),
                           add_bf16x2_rn(rv.z, v.z), add_bf16x2_rn(rv.w, v.w));
          }
        }
        sX[swz_chunk<kChunksC>(lr, 4 * og + q4)] = v;
        if (valid_h[hh] && p.z_ta_out != nullptr) stg128(p.z_ta_out + drow_h[hh] * 128u + 32 * og + 8 * q4, v);
      }
      wslot ^= 1;
    }
  }
  __syncthreads();

  {
    const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.w1);
    const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.w2);
#pragma unroll
    for (int idx = tid; idx < kW1Chunks; idx += kThreads)
      cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * (kH / 8) + (idx & (kChunksH - 1)));
#pragma unroll
    for (int idx = tid; idx < kW2Chunks; idx += kThreads)
      cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (idx / kChunksC) * kChunksC + (idx & (kChunksC - 1)));
  }
  cp_async_commit();

  {
    const int ln_c8 = tid & 15, ln_r0 = tid >> 4;
    const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(p.ln_scale) + ln_c8 * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(p.ln_scale) + ln_c8 * 2 + 1);
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(p.ln_offset) + ln_c8 * 2 + 0);
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(p.ln_offset) + ln_c8 * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
    for (int rr = ln_r0; rr < BM; rr += 16) {
      const size_t tk = tk_base + static_cast<size_t>(rr);
      bool ok = (tk < Tc);
      uint32_t dr = 0u;
      if (ok) {
        uint32_t bc = 0u; const uint32_t gt = static_cast<uint32_t>(ro_base + tk);
        const uint32_t ar = p.fdL.div_u(gt, bc);
        dr = p.transposed ? (bc * L + ar) : gt;
        if (p.seq_mask != nullptr) ok = (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
      }
      if (!ok) {
        sX[swz_chunk<kChunksC>(rr, ln_c8)] = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (WRITE_STATS) {
          if (tk < Tc && ln_c8 == 0 && p.tape_ln_stats_out) {
            *reinterpret_cast<float2*>(p.tape_ln_stats_out + static_cast<size_t>(dr) * 2u) = make_float2(0.f, 0.f);
          }
        }
        continue;
      }
      const uint4 xv = sX[swz_chunk<kChunksC>(rr, ln_c8)];
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      float xf[8], sum = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] = ((e & 1) == 0) ? bf16lo(xp[e >> 1]) : bf16hi(xp[e >> 1]); sum += xf[e]; }
      sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
      sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
      const float mean = sum * kInvD;
      float var = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] -= mean; var = fmaf(xf[e], xf[e], var); }
      var += __shfl_xor_sync(hw_mask, var, 1); var += __shfl_xor_sync(hw_mask, var, 2);
      var += __shfl_xor_sync(hw_mask, var, 4); var += __shfl_xor_sync(hw_mask, var, 8);
      const float rstd = rsqrtf(var * kInvD + p.eps);
      if constexpr (WRITE_STATS) {
        if (ln_c8 == 0 && p.tape_ln_stats_out) {
          *reinterpret_cast<float2*>(p.tape_ln_stats_out + static_cast<size_t>(dr) * 2u) = make_float2(mean, rstd);
        }
      }
      uint4 out4;
      out4.x = pack_bf16(xf[0] * rstd * sv[0] + ov[0], xf[1] * rstd * sv[1] + ov[1]);
      out4.y = pack_bf16(xf[2] * rstd * sv[2] + ov[2], xf[3] * rstd * sv[3] + ov[3]);
      out4.z = pack_bf16(xf[4] * rstd * sv[4] + ov[4], xf[5] * rstd * sv[5] + ov[5]);
      out4.w = pack_bf16(xf[6] * rstd * sv[6] + ov[6], xf[7] * rstd * sv[7] + ov[7]);
      sX[swz_chunk<kChunksC>(rr, ln_c8)] = out4;
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  float acc_z[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) acc_z[n][0] = acc_z[n][1] = acc_z[n][2] = acc_z[n][3] = 0.f;

#pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH;
    const int wi = static_cast<int>(threadIdx.x) >> 5;
    const int ln = static_cast<int>(threadIdx.x) & 31;
    const int lm_r = ln & 15, lm_x_c8 = ln >> 4, lm_b_r2 = ln & 15, lm_b_n8 = ln >> 4;
    float acc_h[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_h[j][0] = acc_h[j][1] = acc_h[j][2] = acc_h[j][3] = 0.f;
#pragma unroll 1
    for (int k16 = 0; k16 < (kD / 16); ++k16) {
      uint32_t af[4];
      ldsm_x4(af, smem_u32(&sX[swz_chunk<kChunksC>(wi * 16 + lm_r, k16 * 2 + lm_x_c8)]));
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW1[swz_chunk<kChunksH>(k16 * 16 + lm_b_r2, np * 2 + lm_b_n8)]));
        mma16816(acc_h[np * 2 + 0], af, bp[0], bp[1]);
        mma16816(acc_h[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    uint32_t h_bf16[2][4];
    uint32_t mask_lo = 0u, mask_hi = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b1 + h0 + j * 8 + 2 * (ln & 3)));
      const uint32_t bb = pack_bf16(bv.x, bv.y);
      const uint32_t p_lo = add_bf16x2_rn(pack_bf16(acc_h[j][0], acc_h[j][1]), bb);
      const uint32_t p_hi = add_bf16x2_rn(pack_bf16(acc_h[j][2], acc_h[j][3]), bb);
      if constexpr (SAVE_MASK) {
        const int bit_base = j * 8 + 2 * (ln & 3);
        mask_lo |= (bf16_gt0_bit(p_lo) << bit_base) | (bf16_gt0_bit(p_lo >> 16) << (bit_base + 1));
        mask_hi |= (bf16_gt0_bit(p_hi) << bit_base) | (bf16_gt0_bit(p_hi >> 16) << (bit_base + 1));
      }
      const int kt = j >> 1;
      if ((j & 1) == 0) { h_bf16[kt][0] = max_bf16x2_zero(p_lo); h_bf16[kt][1] = max_bf16x2_zero(p_hi); }
      else              { h_bf16[kt][2] = max_bf16x2_zero(p_lo); h_bf16[kt][3] = max_bf16x2_zero(p_hi); }
    }
    if constexpr (SAVE_MASK) {
      mask_lo |= __shfl_xor_sync(0xffffffffu, mask_lo, 1); mask_lo |= __shfl_xor_sync(0xffffffffu, mask_lo, 2);
      mask_hi |= __shfl_xor_sync(0xffffffffu, mask_hi, 1); mask_hi |= __shfl_xor_sync(0xffffffffu, mask_hi, 2);
      if ((ln & 3) == 0 && p.relu_mask_u32 != nullptr) {
        const int wc = h0 >> 5;
        const uint32_t rL = static_cast<uint32_t>(p.L);
        const uint32_t rTc = static_cast<uint32_t>(p.row_cnt) * rL;
        const uint32_t t0 = static_cast<uint32_t>(blockIdx.x) * BM + static_cast<uint32_t>(wi * 16 + (ln >> 2));
        if (t0 < rTc) {
          uint32_t bc = 0u; const uint32_t gt = static_cast<uint32_t>(p.row_off) * rL + t0;
          const uint32_t ar = p.fdL.div_u(gt, bc);
          const bool lv = (!p.seq_mask) || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
          const size_t dr = p.transposed ? (static_cast<size_t>(bc) * rL + ar) : static_cast<size_t>(gt);
          p.relu_mask_u32[dr * kMaskWords + wc] = lv ? mask_lo : 0u;
        }
        if (t0 + 8u < rTc) {
          uint32_t bc = 0u; const uint32_t gt = static_cast<uint32_t>(p.row_off) * rL + t0 + 8u;
          const uint32_t ar = p.fdL.div_u(gt, bc);
          const bool lv = (!p.seq_mask) || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
          const size_t dr = p.transposed ? (static_cast<size_t>(bc) * rL + ar) : static_cast<size_t>(gt);
          p.relu_mask_u32[dr * kMaskWords + wc] = lv ? mask_hi : 0u;
        }
      }
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int w_k = kt * 16 + lm_b_r2;
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bp[4];
        ldsm_x4_t(bp, smem_u32(&sW2[swz_chunk<kChunksC>(w_k, np * 2 + lm_b_n8)]));
        mma16816(acc_z[np * 2 + 0], h_bf16[kt], bp[0], bp[1]);
        mma16816(acc_z[np * 2 + 1], h_bf16[kt], bp[2], bp[3]);
      }
    }
    if (hs + 1 < kHSteps) {
      __syncthreads();
      const int h_next = (hs + 1) * BH;
      const int n8_base = h_next >> 3;
      const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.w1);
      const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.w2);
#pragma unroll
      for (int idx = static_cast<int>(threadIdx.x); idx < kW1Chunks; idx += kThreads)
        cp_async16_nb(smem_u32(&sW1[swz_chunk<kChunksH>(idx / kChunksH, idx & (kChunksH - 1))]), w1_g4 + (idx / kChunksH) * (kH / 8) + n8_base + (idx & (kChunksH - 1)));
#pragma unroll
      for (int idx = static_cast<int>(threadIdx.x); idx < kW2Chunks; idx += kThreads)
        cp_async16_nb(smem_u32(&sW2[swz_chunk<kChunksC>(idx / kChunksC, idx & (kChunksC - 1))]), w2_g4 + (h_next + (idx / kChunksC)) * kChunksC + (idx & (kChunksC - 1)));
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
    }
  }
  const int e_q4 = static_cast<int>(threadIdx.x) & 3;
  const uint32_t e_L = static_cast<uint32_t>(p.L);
  const uint32_t e_ro = static_cast<uint32_t>(p.row_off) * e_L;
  const uint32_t Tc_u = static_cast<uint32_t>(p.row_cnt) * e_L;
  const uint32_t tlo_u = static_cast<uint32_t>(blockIdx.x) * BM +
      static_cast<uint32_t>((threadIdx.x >> 5) * 16 + ((threadIdx.x & 31) >> 2));
  const uint32_t thi_u = tlo_u + 8u;
  const bool e_vlo = (tlo_u < Tc_u), e_vhi = (thi_u < Tc_u);
  bool e_llo = e_vlo, e_lhi = e_vhi;
  uint32_t dlo_u = 0u, dhi_u = 0u;
  if (e_vlo) {
    uint32_t bc = 0u; const uint32_t gt = e_ro + tlo_u;
    const uint32_t ar = p.fdL.div_u(gt, bc);
    if (p.seq_mask != nullptr) e_llo = (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
    dlo_u = p.transposed ? (bc * e_L + ar) : gt;
  }
  if (e_vhi) {
    uint32_t bc = 0u; const uint32_t gt = e_ro + thi_u;
    const uint32_t ar = p.fdL.div_u(gt, bc);
    if (p.seq_mask != nullptr) e_lhi = (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
    dhi_u = p.transposed ? (bc * e_L + ar) : gt;
  }
  const size_t e_rlo = static_cast<size_t>(dlo_u), e_rhi = static_cast<size_t>(dhi_u);
#pragma unroll
  for (int n = 0; n < 16; n += 4) {
    uint32_t plo[4], phi[4];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int ni = n + sub, col = ni * 8 + 2 * e_q4;
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b2 + col));
      const uint32_t bb = pack_bf16(bv.x, bv.y);
      uint32_t y_lo = add_bf16x2_rn(pack_bf16(acc_z[ni][0], acc_z[ni][1]), bb);
      uint32_t y_hi = add_bf16x2_rn(pack_bf16(acc_z[ni][2], acc_z[ni][3]), bb);
      if (e_llo) y_lo = add_bf16x2_rn(*reinterpret_cast<const uint32_t*>(p.z_ta_out + e_rlo * kD + col), y_lo);
      if (e_lhi) y_hi = add_bf16x2_rn(*reinterpret_cast<const uint32_t*>(p.z_ta_out + e_rhi * kD + col), y_hi);
      plo[sub] = e_llo ? y_lo : 0u;
      phi[sub] = e_lhi ? y_hi : 0u;
    }
    if (e_vlo) {
      *reinterpret_cast<uint32_t*>(p.z_out + e_rlo * kD + n * 8 + 2 * e_q4) = plo[0];
      *reinterpret_cast<uint32_t*>(p.z_out + e_rlo * kD + (n + 1) * 8 + 2 * e_q4) = plo[1];
      *reinterpret_cast<uint32_t*>(p.z_out + e_rlo * kD + (n + 2) * 8 + 2 * e_q4) = plo[2];
      *reinterpret_cast<uint32_t*>(p.z_out + e_rlo * kD + (n + 3) * 8 + 2 * e_q4) = plo[3];
    }
    if (e_vhi) {
      *reinterpret_cast<uint32_t*>(p.z_out + e_rhi * kD + n * 8 + 2 * e_q4) = phi[0];
      *reinterpret_cast<uint32_t*>(p.z_out + e_rhi * kD + (n + 1) * 8 + 2 * e_q4) = phi[1];
      *reinterpret_cast<uint32_t*>(p.z_out + e_rhi * kD + (n + 2) * 8 + 2 * e_q4) = phi[2];
      *reinterpret_cast<uint32_t*>(p.z_out + e_rhi * kD + (n + 3) * 8 + 2 * e_q4) = phi[3];
    }
  }
}


// === W9-P2C: RowSpan64 S1 (TM_out K3 -> TM_in K1, exact unpadded Ls=(L+7)&~7) ===
TC2_WF_DEVI uint32_t swz128(uint32_t row, uint32_t g) { return row * 256u + ((g ^ (row & 7u)) << 4); }
struct WfRowSpan64 {
  int i0, j0, split, tp0;
  bool mi0, mi1, has_m;
  TC2_WF_DEVI static WfRowSpan64 make(int tp0, int Ts_i, int L, int Ls, const uint8_t* __restrict__ mask, FastDiv fdLs) {
    WfRowSpan64 s;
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
  TC2_WF_DEVI bool in_L(int r, int L) const {
    const bool f = (r < split);
    return ((f ? i0 : (i0 + 1)) < L) && ((f ? (j0 + r) : (r - split)) < L);
  }
  TC2_WF_DEVI int z_idx(int r, int L) const {
    const bool f = (r < split);
    return (f ? i0 : (i0 + 1)) * L + (f ? (j0 + r) : (r - split));
  }
  TC2_WF_DEVI int j_of(int r) const { return (r < split) ? (j0 + r) : (r - split); }
  TC2_WF_DEVI bool live(int r, int L, const uint8_t* __restrict__ mask) const {
    const bool f = (r < split);
    const int i = f ? i0 : (i0 + 1);
    const int j = f ? (j0 + r) : (r - split);
    if (i >= L || j >= L) return false;
    return !has_m || ((f ? mi0 : mi1) && (__ldg(mask + j) != 0));
  }
};


template <bool HAS_DROP, bool ADD_RES, bool WRITE_Z_MID, bool WRITE_PS_GS>
__global__ void __launch_bounds__(256, 2)
tc2_wf_seam1_rs_bm64_kernel(const Seam1Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr uint32_t kSX = 16384u, kSZ = 16384u, kSWStg = 8192u, kSW = 2u * kSWStg;
  const uint32_t sX = smem_u32(smem), sZ = sX + kSX, sW = sZ + kSZ, sSt = sW + kSW;
  uint8_t* s_live = smem + (kSX + kSZ + kSW + 512u);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, q = lane & 3, mi = lane >> 3, r8 = lane & 7;
  const int tp0 = static_cast<int>(blockIdx.x) * 64, Ts_i = static_cast<int>(p.Ts);
  // Note: reuse FastDiv type by constructing from p.fdL fields
  const FastDiv fdLs{p.fdL.d, p.fdL.mult, p.fdL.shift};
  const WfRowSpan64 sp = WfRowSpan64::make(tp0, Ts_i, p.L, p.Ls, p.mask, fdLs);

  if (tid < 64) s_live[tid] = sp.live(tid, p.L, p.mask) ? 1u : 0u;
  __syncthreads();

#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, cg = idx & 15, kt = cg >> 2, cc = cg & 3;
    const bool lv = s_live[r] != 0u;
    const int zi = lv ? sp.z_idx(r, p.L) : 0;
    cp_async16(sZ + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, cc),
               p.z_0 + static_cast<size_t>(zi) * kD + cg * 8, lv ? 16u : 0u);
  }
  cp_async_commit();
  {
    const int r_in = tid >> 3, cg = tid & 7, tp = tp0 + cg * 8;
    const bool ok_tp = (tp < Ts_i);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int ch = it * 32 + r_in;
      const uint4 xv = ok_tp ? __ldg(reinterpret_cast<const uint4*>(p.x_tri + static_cast<size_t>(ch) * p.Ts + tp))
                             : make_uint4(0u, 0u, 0u, 0u);
      sts128(sX + wmmaj<64>(ch, cg), xv);
    }
    __syncthreads();
    int tk = 0, hf = 0;
    float mu_loc = 0.f, rstd = 0.f;
    wf_ln_out_2x64_from_sx<64>(sX, sW, sSt, p.eps_out_prev, tid, tk, hf, mu_loc, rstd);
    if (hf == 0 && p.stw_out_prev != nullptr && sp.in_L(tk, p.L)) {
      p.stw_out_prev[sp.z_idx(tk, p.L)] = (s_live[tk] != 0u) ? make_float2(mu_loc, rstd) : make_float2(0.f, rsqrtf(p.eps_out_prev));
    }
    __syncthreads();
  }
  auto issue_w128_32 = [&](const bf* W, int kt, int slot) {
    const uint32_t dst = sW + static_cast<uint32_t>(slot) * kSWStg;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
      cp_async16_nb(dst + wkmaj(r, c), W + static_cast<size_t>(r) * kD + kt * 32 + c * 8);
    }
    cp_async_commit();
  };
  const int wm3 = warp >> 1, wn3 = warp & 1;
  uint32_t boff3[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) boff3[kk] = wkmaj(64 * wn3 + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  issue_w128_32(p.wo_out, 0, 0);
  float accP[8][4] = {};
  int slot = 0;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    cp_async_wait<0>(); __syncthreads();
    if (kt < 3) issue_w128_32(p.wo_out, kt + 1, slot ^ 1);
    const uint32_t sw = sW + static_cast<uint32_t>(slot) * kSWStg;
    uint32_t af[2][4];
    ldsm_x4_t(af[0], sX + wmmaj<64>(kt * 32 + (mi >> 1) * 8 + r8, 2 * wm3 + (mi & 1)));
    ldsm_x4_t(af[1], sX + wmmaj<64>(kt * 32 + 16 + (mi >> 1) * 8 + r8, 2 * wm3 + (mi & 1)));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bfrag[4]; ldsm_x4(bfrag, sw + boff3[kk] + static_cast<uint32_t>(np) * 1024u);
        mma16816(accP[2 * np], af[kk], bfrag[0], bfrag[1]);
        mma16816(accP[2 * np + 1], af[kk], bfrag[2], bfrag[3]);
      }
    slot ^= 1;
  }
  __syncthreads();
  issue_w128_32(p.wg_out, 0, 0);
  float accG[8][4] = {};
  uint32_t aoff_z[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) aoff_z[kk] = wkmaj(16 * wm3 + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
  slot = 0;
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    cp_async_wait<0>(); __syncthreads();
    if (kt < 3) issue_w128_32(p.wg_out, kt + 1, slot ^ 1);
    const uint32_t sa = sZ + static_cast<uint32_t>(kt) * 4096u;
    const uint32_t sw = sW + static_cast<uint32_t>(slot) * kSWStg;
    uint32_t af[2][4]; ldsm_x4(af[0], sa + aoff_z[0]); ldsm_x4(af[1], sa + aoff_z[1]);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bfrag[4]; ldsm_x4(bfrag, sw + boff3[kk] + static_cast<uint32_t>(np) * 1024u);
        mma16816(accG[2 * np], af[kk], bfrag[0], bfrag[1]);
        mma16816(accG[2 * np + 1], af[kk], bfrag[2], bfrag[3]);
      }
    slot ^= 1;
  }
  __syncthreads();
  {
    const float inv_kr = (HAS_DROP && p.kr_ptr != nullptr) ? (1.f / __ldg(p.kr_ptr)) : 1.f;
    float ro[2], mro[2], ri[2], mri[2]; bool lv[2]; int rj_tok[2] = {0, 0};
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int lr = 16 * wm3 + g8 + 8 * rh;
      lv[rh] = (s_live[lr] != 0u);
      const float mu_o = __uint_as_float(lds32(sSt + static_cast<uint32_t>(lr) * 4u));
      const float rs_o = __uint_as_float(lds32(sSt + 256u + static_cast<uint32_t>(lr) * 4u));
      const float2 si = lv[rh] ? __ldg(p.sti_out + sp.z_idx(lr, p.L)) : make_float2(0.f, 0.f);
      ro[rh] = rs_o; mro[rh] = mu_o * rs_o; ri[rh] = si.y; mri[rh] = si.x * si.y;
      if constexpr (HAS_DROP) { if (lv[rh]) rj_tok[rh] = sp.j_of(lr); }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn3 + 8 * nt + 2 * q;
      const float2 vso = __ldg(reinterpret_cast<const float2*>(p.so_out + col));
      const float2 veo = __ldg(reinterpret_cast<const float2*>(p.eo_out + col));
      const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg_out + col));
      const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg_out + col));
      const uint32_t kt_s = static_cast<uint32_t>(col >> 5), cc_s = static_cast<uint32_t>((col >> 3) & 3);
      const uint32_t sub = static_cast<uint32_t>((col >> 1) & 3) * 4u;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int lr = 16 * wm3 + g8 + 8 * rh;
        const uint32_t off_s = kt_s * 4096u + wkmaj(static_cast<uint32_t>(lr), cc_s) + sub;
        const uint32_t z_pk = ADD_RES ? lds32(sZ + off_s) : 0u;
        uint32_t y_pk = 0u, ps_pk = 0u, gs_pk = 0u;
        if (lv[rh]) {
          const float p0 = round_bf16f(fmaf(ro[rh], accP[nt][2 * rh], fmaf(-mro[rh], vso.x, veo.x)));
          const float p1 = round_bf16f(fmaf(ro[rh], accP[nt][2 * rh + 1], fmaf(-mro[rh], vso.y, veo.y)));
          const float g0 = fmaf(ri[rh], accG[nt][2 * rh], fmaf(-mri[rh], vsg.x, veg.x));
          const float g1 = fmaf(ri[rh], accG[nt][2 * rh + 1], fmaf(-mri[rh], vsg.y, veg.y));
          if constexpr (WRITE_PS_GS) { ps_pk = pack_bf16(p0, p1); gs_pk = pack_bf16(g0, g1); }
          uint32_t o_pk = pack_bf16(fmaf(p0, tanh_approx(g0), p0), fmaf(p1, tanh_approx(g1), p1));
          if constexpr (HAS_DROP) {
            const uint16_t k2 = __ldg(reinterpret_cast<const uint16_t*>(p.keep_u8 + static_cast<size_t>(rj_tok[rh]) * kD + col));
            o_pk = apply_keep_u8_bf16x2(o_pk, k2 & 0xffu, k2 & 0xff00u, inv_kr);
          }
          y_pk = ADD_RES ? add_bf16x2_rn(z_pk, o_pk) : o_pk;
        }
        sts32(sX + off_s, y_pk);
        if constexpr (WRITE_PS_GS) {
          sts32(sW + off_s, ps_pk);
          if (p.gs_out_prev != nullptr) sts32(sZ + off_s, gs_pk);
        }
      }
    }
  }
  __syncthreads();
  if constexpr (WRITE_PS_GS) {
    const int r_in = tid >> 4, cg = tid & 15, kt = cg >> 2, cc = cg & 3;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 16 + r_in;
      if (sp.in_L(r, p.L)) {
        const uint32_t so = static_cast<uint32_t>(kt) * 4096u + wkmaj(static_cast<uint32_t>(r), static_cast<uint32_t>(cc));
        const int zi = sp.z_idx(r, p.L);
        wf_st_u4_cs_pol(p.ps_out_prev + static_cast<size_t>(zi) * kD + cg * 8, lds128(sW + so), p.ef_writes);
        if (p.gs_out_prev != nullptr) wf_st_u4_cs_pol(p.gs_out_prev + static_cast<size_t>(zi) * kD + cg * 8, lds128(sZ + so), p.ef_writes);
      }
    }
    __syncthreads();
  }
  const uint32_t sW_k1 = sZ;
  auto issue_w1 = [&](int slab, int kt, int st_slot) {
    const uint32_t dst = sW_k1 + static_cast<uint32_t>(st_slot) * 8192u;
    const bf* wb = p.w1_in + static_cast<size_t>(slab * 128) * kD + kt * 32;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, r = idx >> 2, c = idx & 3;
      cp_async16_nb(dst + wkmaj(r, c), wb + static_cast<size_t>(r) * kD + c * 8);
    }
    cp_async_commit();
  };
  issue_w1(0, 0, 0); issue_w1(0, 1, 1);
  {
    const int r_in = tid >> 4, cg = tid & 15, kt = cg >> 2, cc = cg & 3;
    const float dead_rstd = rsqrtf(p.eps_in_next);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 16 + r_in;
      const bool live = s_live[r] != 0u;
      const uint4 v = live ? lds128(sX + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, cc)) : make_uint4(0u, 0u, 0u, 0u);
      if constexpr (WRITE_Z_MID) { if (sp.in_L(r, p.L)) wf_st_u4_pol(p.z_mid_out + static_cast<size_t>(sp.z_idx(r, p.L)) * kD + cg * 8, v, p.ef_writes); }
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      float vals[8], s = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { vals[2 * i] = bf16lo(w[i]); vals[2 * i + 1] = bf16hi(w[i]); s += vals[2 * i] + vals[2 * i + 1]; }
      const float mean = half_warp_sum(s) * (1.f / 128.f);
      float sq = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = vals[i] - mean; sq = fmaf(d, d, sq); }
      const float rstd = live ? rsqrtf(half_warp_sum(sq) * (1.f / 128.f) + p.eps_in_next) : dead_rstd;
      if (cg == 0) {
        const float2 sv = live ? make_float2(mean, rstd) : make_float2(0.f, dead_rstd);
        sts64(sSt + static_cast<uint32_t>(r) * 8u, make_uint2(__float_as_uint(sv.x), __float_as_uint(sv.y)));
        if (p.stw_in_next != nullptr && sp.in_L(r, p.L)) p.stw_in_next[sp.z_idx(r, p.L)] = sv;
      }
    }
  }
  __syncthreads();
  const int wm = warp >> 2, wn = warp & 3;
  struct RowNormState {
    float rstd;
    float mean_rstd;
    float live_f;
  };
  RowNormState rn[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int lr = 32 * wm + 16 * mt + g8 + 8 * rh;
      const uint2 stats_u2 = lds64(sSt + static_cast<uint32_t>(lr) * 8u);
      const float rstd_val = __uint_as_float(stats_u2.y);
      rn[mt][rh] = RowNormState{
          rstd_val,
          __uint_as_float(stats_u2.x) * rstd_val,
          (s_live[lr] != 0u) ? 1.0f : 0.0f};
    }
  }
  uint32_t aoff[2], boff[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    aoff[kk] = wkmaj(32 * wm + r8 + (mi & 1) * 8, 2 * kk + (mi >> 1));
    boff[kk] = wkmaj(32 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  }
  int rd = 0, wr = 2;
#pragma unroll 1
  for (int slab = 0; slab < 4; ++slab) {
    float acc[2][4][4] = {};
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      if (kt < 3) cp_async_wait<1>(); else cp_async_wait<0>();
      __syncthreads();
      if (kt < 2) issue_w1(slab, kt + 2, wr);
      else if (slab < 3) issue_w1(slab + 1, kt - 2, wr);
      const uint32_t sa = sX + static_cast<uint32_t>(kt) * 4096u;
      const uint32_t sw = sW_k1 + static_cast<uint32_t>(rd) * 8192u;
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
          uint32_t bfrag[4]; ldsm_x4(bfrag, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            mma16816(acc[mt][2 * np], af[kk][mt], bfrag[0], bfrag[1]);
            mma16816(acc[mt][2 * np + 1], af[kk][mt], bfrag[2], bfrag[3]);
          }
        }
      }
      rd = (rd + 1 == 3) ? 0 : (rd + 1);
      wr = (wr + 1 == 3) ? 0 : (wr + 1);
    }
    __syncthreads();
    const uint32_t s_epi = sW_k1 + static_cast<uint32_t>(wr) * 8192u;
    uint32_t w_lo[2][2], w_hi[2][2];
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      const int R = slab * 128 + 32 * wn + 16 * np + 2 * q;
      const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs_in + R));
      const float2 spv = __ldg(reinterpret_cast<const float2*>(p.vs_in + R + 8));
      const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb_in + R));
      const float2 bpv = __ldg(reinterpret_cast<const float2*>(p.vb_in + R + 8));
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        uint32_t pk[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          if (rn[mt][rh].live_f != 0.0f) {
            const float g0 = fmaf(rn[mt][rh].rstd, acc[mt][2 * np][2 * rh], fmaf(-rn[mt][rh].mean_rstd, sg.x, bg.x));
            const float g1 = fmaf(rn[mt][rh].rstd, acc[mt][2 * np][2 * rh + 1], fmaf(-rn[mt][rh].mean_rstd, sg.y, bg.y));
            const float p0 = fmaf(rn[mt][rh].rstd, acc[mt][2 * np + 1][2 * rh], fmaf(-rn[mt][rh].mean_rstd, spv.x, bpv.x));
            const float p1 = fmaf(rn[mt][rh].rstd, acc[mt][2 * np + 1][2 * rh + 1], fmaf(-rn[mt][rh].mean_rstd, spv.y, bpv.y));
            pk[rh] = pack_bf16(round_bf16f(fmaf(p0, tanh_approx(g0), p0)), round_bf16f(fmaf(p1, tanh_approx(g1), p1)));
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
      stsm_x4_t(s_epi + swz64(16 * wn + 8 * (idx_s >> 1) + rr, 4 * wm + 2 * mt + (idx_s & 1)),
                              w_lo[mt][0], w_lo[mt][1], w_hi[mt][0], w_hi[mt][1]);
    }
    __syncthreads();
#else
    const uint32_t tok_off = static_cast<uint32_t>(g8) * 2u;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int tg0 = 4 * wm + 2 * mt, tg1 = tg0 + 1, ch0 = 16 * wn + 2 * q;
      const uint32_t u00 = w_lo[mt][0], u01 = w_lo[mt][1], u10 = w_hi[mt][0], u11 = w_hi[mt][1];
      sts16(s_epi + swz64(ch0, tg0) + tok_off, static_cast<uint16_t>(u00 & 0xffffu));
      sts16(s_epi + swz64(ch0 + 1, tg0) + tok_off, static_cast<uint16_t>(u00 >> 16));
      sts16(s_epi + swz64(ch0, tg1) + tok_off, static_cast<uint16_t>(u01 & 0xffffu));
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
      const int i = tid + 256 * e, ch = i >> 3, tg = i & 7, tp = tp0 + tg * 8;
      if (tp < Ts_i) wf_st_u4_pol(p.planes_in + static_cast<size_t>(slab * 64 + ch) * p.Ts + tp, lds128(s_epi + swz64(ch, tg)), p.ef_writes);
    }
    __syncthreads();
  }
  cp_async_wait<0>();
}

// =============================================================================
// W10C-BW-SEAM1BWD: Fused Seam 1 Backward (TM_in B7_alg -> TM_out B1)
//   - dz_mid stays 100% on-chip in s_dpre (wkmaj) — zero HBM re-read!
//   - Optional dz_mid_out write-through for separate TM_out B7_alg residual add.
//   - B1_MODE == 2: cached ps + gs (matches B1 HAS_GS=true half_warp_sum).
//   - B1_MODE == 1: cached ps, recompute gs from z1 @ wg3^T (quad_sum).
//   - B1_MODE == 0: FULL nops recompute (ps from x_tri @ wo3^T, gs from z1 @ wg3^T,
//                   elides BOTH tm_ps & tm_gs = -10.58 GiB @ 457 / -18.6 GiB @ 617!).
//   - 49,792 B SMEM (<= 50,176 B) -> EXACT 2 CTAs/SM on sm_120a / sm_89 / sm_80!
//   - Unconditional warp shuffles + literal 0u/0.f select for dead/NaN tails.
// =============================================================================
struct Seam1BwdParams {
  const uint8_t* mask;         // [L] nullable
  // TM_in B7_alg inputs
  const bf* z2_in;             // [T, 128]
  const bf* dxn_g_in;          // [T, 128]
  const bf* planes_in;         // [256, Ls, Ls]
  const bf* dplanes_in;        // [256, Ls, Ls]
  const bf* dy_in;             // [T, 128]
  const bf* w1_in;             // [512, 128]
  const float* vs_in;          // [512]
  const float* vb_in;          // [512]
  const bf* wdx_in;            // [512, 128]
  const float2* st_in_i;       // [T]
  const float* gi_in;          // [128]
  // TM_out B1 inputs
  const bf* z1_in;             // [T, 128] (required for B1_MODE 0 or 1)
  const bf* tri_out;           // [128, Ls, Ls]
  const bf* ps_out_cache;      // [T, 128] (required for B1_MODE 1 or 2)
  const bf* gs_out_cache;      // [T, 128] (required for B1_MODE 2)
  const bf* wo3_o;             // [128, 128] (required for B1_MODE 0)
  const float* so_o;           // [128]      (required for B1_MODE 0)
  const float* eo_o;           // [128]      (required for B1_MODE 0)
  const bf* wg3_o;             // [128, 128] (required for B1_MODE 0 or 1)
  const float* sg_o;           // [128]      (required for B1_MODE 0 or 1)
  const float* eg_o;           // [128]      (required for B1_MODE 0 or 1)
  const float2* st_in_o;       // [T]        (required for B1_MODE 0 or 1)
  const float2* st_out_o;      // [T]
  const float* spx_o;          // [128]
  const float* eo2_o;          // [128]
  const bf* wo_t_o;            // [128, 128]
  const bf* wgo_raw_o;         // [128, 128]
  const float* go_o;           // [128]
  const uint8_t* keep0_u8;     // [L, 128] nullable
  const float* kr_ptr;         // device scalar nullable
  // Outputs
  bf* dz_mid_out;              // [T, 128] nullable
  bf* dt_out;                  // [128, Ls, Ls]
  bf* dxg_out;                 // [T, 128]
  int T, L, Ls, add_res;
  size_t Ts;
  FastDiv fdL;                 // FastDiv(Ls) if RS64 else FastDiv(L)
  int ef_writes = 0;
};

static constexpr int kSeam1BwdSmem = 49792;  // 16K(s_z) + 16K(s_dpre) + 16K(s_w) + 512(s_s12/ab) + 64(s_live) + pad
static_assert(kSeam1BwdSmem <= kMax2CtaSmem, "SEAM1-BWD fits 2 CTAs/SM");

template <bool PAD_TAIL>
TC2_WF_DEVI void wf_st_plane_u4_safe(
    bf* plane_ptr, uint4 v, int tok, int T, int L, int Ls, FastDiv fdL, int ef_writes = 0) {
  if constexpr (!PAD_TAIL) {
    wf_st_u4_pol(plane_ptr + static_cast<size_t>(tok), v, ef_writes);
    return;
  } else {
    if (((L | Ls) & 7) == 0) {
      if (tok < T) {
        const size_t tp = tok_to_pad_fd(tok, L, Ls, fdL);
        wf_st_u4_pol(plane_ptr + tp, v, ef_writes);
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
TC2_WF_DEVI uint4 wf_ld_plane_u4_safe(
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

template <bool B_MM>
TC2_WF_DEVI void wf_b1_gemm_64x128x128(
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t af[4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      ldsm_x4(af, sa + aoff[kk]);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bfrag[4];
        if constexpr (!B_MM) ldsm_x4(bfrag, sw + boff[np][kk]);
        else ldsm_x4_t(bfrag, sw + boff[np][kk]);
        mma16816(acc[2 * np], af, bfrag[0], bfrag[1]);
        mma16816(acc[2 * np + 1], af, bfrag[2], bfrag[3]);
      }
    }
#else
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
#endif
  }
  cp_async_wait<0>(); __syncthreads();
}

// Recompute p = x_tri[64,128] @ wo3[128,128]^T with x_tri in s_a (wmmaj<64>).
TC2_WF_DEVI void wf_b1_gemm_xtri_wo3_64(
    uint32_t s_a, uint32_t s_w, const bf* wo3,
    int tid, int wm, int wn, int lane, float (&acc)[8][4]) {
  constexpr uint32_t kStage = 8192u;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
  auto issue_w = [&](int kt, int slot) {
    if (kt < 4) {
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * kStage;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int g = tid + 256 * e, r = g >> 2, c = g & 3;
        cp_async16_nb(dst + wkmaj(r, c), wo3 + static_cast<size_t>(r) * 128 + kt * 32 + c * 8);
      }
    }
    cp_async_commit();
  };
  const int mi = lane >> 3, r8 = lane & 7;
  uint32_t boff[2];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) boff[kk] = wkmaj(64 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
  issue_w(0, 0);
#pragma unroll 1
  for (int kt = 0; kt < 4; ++kt) {
    cp_async_wait<0>(); __syncthreads();
    issue_w(kt + 1, (kt + 1) & 1);
    const uint32_t sw = s_w + static_cast<uint32_t>(kt & 1) * kStage;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t af[4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      ldsm_x4_t(af, s_a + wmmaj<64>(kt * 32 + kk * 16 + (mi >> 1) * 8 + r8, 2 * wm + (mi & 1)));
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bfrag[4];
        ldsm_x4(bfrag, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
        mma16816(acc[2 * np], af, bfrag[0], bfrag[1]);
        mma16816(acc[2 * np + 1], af, bfrag[2], bfrag[3]);
      }
    }
#else
    uint32_t af[2][4];
    ldsm_x4_t(af[0], s_a + wmmaj<64>(kt * 32 + (mi >> 1) * 8 + r8, 2 * wm + (mi & 1)));
    ldsm_x4_t(af[1], s_a + wmmaj<64>(kt * 32 + 16 + (mi >> 1) * 8 + r8, 2 * wm + (mi & 1)));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bfrag[4];
        ldsm_x4(bfrag, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
        mma16816(acc[2 * np], af[kk], bfrag[0], bfrag[1]);
        mma16816(acc[2 * np + 1], af[kk], bfrag[2], bfrag[3]);
      }
    }
#endif
  }
  cp_async_wait<0>(); __syncthreads();
}

template <int B1_MODE, bool RS64, bool PAD_TAIL, bool PRESERVE_FP32_RES>
__global__ void __launch_bounds__(256, 2)
tc2_wf_seam1_bwd_b7alg_b1_kernel(const Seam1BwdParams p) {
  static_assert(B1_MODE >= 0 && B1_MODE <= 2, "B1_MODE in {0,1,2}");
  constexpr uint32_t sZOff = 0u, sDpreOff = 16384u, sWOff = 32768u, sS12Off = 49152u;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const uint32_t s_z = s0 + sZOff;
  const uint32_t s_dpre = s0 + sDpreOff;
  const uint32_t s_w = s0 + sWOff;
  const uint32_t s_s12 = s0 + sS12Off;
  uint8_t* s_live = smem + 49664u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int t0 = static_cast<int>(blockIdx.x) * 64;
  const int Ts_i = static_cast<int>(p.Ts);
  const WfRowSpan64 sp = RS64 ? WfRowSpan64::make(t0, Ts_i, p.L, p.Ls, p.mask, p.fdL) : WfRowSpan64{};

  auto row_in_L = [&](int r) -> bool {
    if constexpr (RS64) return sp.in_L(r, p.L);
    else return !PAD_TAIL || ((t0 + r) < p.T);
  };
  auto row_zidx = [&](int r) -> int {
    if constexpr (RS64) return sp.z_idx(r, p.L);
    else return t0 + r;
  };
  auto row_j = [&](int r) -> uint32_t {
    if constexpr (RS64) return static_cast<uint32_t>(sp.j_of(r));
    else {
      uint32_t j = 0u;
      p.fdL.div_u(static_cast<uint32_t>(t0 + r), j);
      return j;
    }
  };

  if (tid < 64) {
    uint8_t lv = 0u;
    if constexpr (RS64) {
      lv = sp.live(tid, p.L, p.mask) ? 1u : 0u;
    } else {
      const int tok = t0 + tid;
      if (!PAD_TAIL || tok < p.T) {
        if (!p.mask) lv = 1u;
        else {
          uint32_t j = 0u;
          const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
          lv = (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
        }
      }
    }
    s_live[tid] = lv;
  }

  // =========================================================================
  // STAGE 1: TM_in B7_alg (exact 4-thread quad_sum LN_bwd + gate math)
  //   Result dz_mid stays in s_dpre in wkmaj layout!
  // =========================================================================
  auto issue_w1_g = [&](int b, int kt, int slot) {
    if (kt < 4) {
      const bf* w = p.w1_in + static_cast<size_t>(b * 128) * 128;
      const uint32_t dst = s_w + static_cast<uint32_t>(slot) * 4096u;
      const int r = tid >> 2, c = tid & 3;
      const int w1_row = ((r >> 3) << 4) + (r & 7);
      cp_async16_nb(dst + wkmaj(r, c), w + static_cast<size_t>(w1_row) * 128 + kt * 32 + c * 8);
    }
    cp_async_commit();
  };
  auto issue_wdx = [&](int b, int kt, int slot) {
    if (kt < 4) {
      const bf* w = p.wdx_in + static_cast<size_t>(b * 128) * 128;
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
    const size_t goff = static_cast<size_t>(lv ? row_zidx(r) : 0) * 128 + g * 8;
    cp_async16(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c), p.z2_in + goff, lv ? 16u : 0u);
    cp_async16(s_dpre + swz128(r, g), p.dxn_g_in + goff, lv ? 16u : 0u);
  }
  issue_w1_g(0, 0, 2);

  float rs[2], mr[2], mu_i[2];
  uint8_t mk[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const int trow = 16 * wm + g8 + 8 * rh;
    mk[rh] = s_live[trow];
    const float2 s = mk[rh] ? __ldg(p.st_in_i + row_zidx(trow)) : make_float2(0.f, 0.f);
    mu_i[rh] = s.x; rs[rh] = s.y; mr[rh] = s.x * s.y;
  }
  cp_async_wait<0>(); __syncthreads();

  float dxn_acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int col = 64 * wn + 8 * nt + 2 * q, c2 = col >> 1;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const uint32_t gw = mk[rh]
          ? lds32(s_dpre + swz128(16 * wm + g8 + 8 * rh, c2 >> 2) + static_cast<uint32_t>(c2 & 3) * 4u)
          : 0u;
      dxn_acc[nt][2 * rh] = bf16lo(gw);
      dxn_acc[nt][2 * rh + 1] = bf16hi(gw);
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
    const bf* da = p.dplanes_in + static_cast<size_t>(blk * 64) * p.Ts;
    const bf* ap = p.planes_in + static_cast<size_t>(blk * 64) * p.Ts;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + 256 * e, ch = idx >> 3, tg = idx & 7, tok = t0 + tg * 8;
      if constexpr (RS64) {
        const bool vt = (tok < Ts_i);
        cp_async16(s_dpre + swz64(ch, tg), da + static_cast<size_t>(ch) * p.Ts + (vt ? tok : 0), vt ? 16u : 0u);
        cp_async16(s_dpre + 8192u + swz64(ch, tg), ap + static_cast<size_t>(ch) * p.Ts + (vt ? tok : 0), vt ? 16u : 0u);
      } else if constexpr (!PAD_TAIL) {
        cp_async16(s_dpre + swz64(ch, tg), da + static_cast<size_t>(ch) * p.Ts + static_cast<size_t>(tok), 16u);
        cp_async16(s_dpre + 8192u + swz64(ch, tg), ap + static_cast<size_t>(ch) * p.Ts + static_cast<size_t>(tok), 16u);
      } else if (((p.L | p.Ls) & 7) == 0) {
        const bool vt = (tok < p.T);
        const size_t tp = vt ? tok_to_pad_fd(tok, p.L, p.Ls, p.fdL) : 0;
        cp_async16(s_dpre + swz64(ch, tg), da + static_cast<size_t>(ch) * p.Ts + tp, vt ? 16u : 0u);
        cp_async16(s_dpre + 8192u + swz64(ch, tg), ap + static_cast<size_t>(ch) * p.Ts + tp, vt ? 16u : 0u);
      } else {
        sts128(s_dpre + swz64(ch, tg),
               wf_ld_plane_u4_safe<true>(da + static_cast<size_t>(ch) * p.Ts, tok, p.T, p.L, p.Ls, p.fdL));
        sts128(s_dpre + 8192u + swz64(ch, tg),
               wf_ld_plane_u4_safe<true>(ap + static_cast<size_t>(ch) * p.Ts, tok, p.T, p.L, p.Ls, p.fdL));
      }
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
      uint32_t af[4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        ldsm_x4(af, sa + aoff[kk]);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b_[4]; ldsm_x4(b_, sw + boff_g[kk] + static_cast<uint32_t>(np) * 1024u);
          mma16816(gp[2 * np], af, b_[0], b_[1]);
          mma16816(gp[2 * np + 1], af, b_[2], b_[3]);
        }
      }
#else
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
#endif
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
        const float2 sg = __ldg(reinterpret_cast<const float2*>(p.vs_in + R));
        const float2 bg = __ldg(reinterpret_cast<const float2*>(p.vb_in + R));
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
    constexpr bool kRefillDy =
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
        true;
#else
        false;
#endif
    auto issue_dy_kt = [&](int kt_r) {
      const int r = tid >> 2, c = tid & 3, g = kt_r * 4 + c;
      const bool lv = s_live[r] != 0u;
      cp_async16(s_dpre + static_cast<uint32_t>(kt_r) * 4096u + wkmaj(r, c),
                 p.dy_in + static_cast<size_t>(lv ? row_zidx(r) : 0) * 128 + g * 8, lv ? 16u : 0u);
    };
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      if constexpr (kRefillDy) {
        if (blk == 3 && kt >= 2 && p.add_res) cp_async_wait<1>();
        else cp_async_wait<0>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      if (kt < 3) issue_wdx(blk, kt + 1, kt & 1);
      else if (blk < 3) issue_w1_g(blk + 1, 0, 2);
      if constexpr (kRefillDy) {
        if (blk == 3 && kt > 0 && p.add_res) {
          issue_dy_kt(kt - 1);
          cp_async_commit();
        }
      }
      const uint32_t sa = s_dpre + static_cast<uint32_t>(kt) * 4096u;
      const uint32_t sw = s_w + static_cast<uint32_t>((kt & 1) ^ 1) * 8192u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
      uint32_t af[4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        ldsm_x4(af, sa + aoff[kk]);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b_[4];
          ldsm_x4_t(b_, sw + wmmaj<128>(kk * 16 + r8 + (mi & 1) * 8, 8 * wn + 2 * np + (mi >> 1)));
          mma16816(dxn_acc[2 * np], af, b_[0], b_[1]);
          mma16816(dxn_acc[2 * np + 1], af, b_[2], b_[3]);
        }
      }
#else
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
#endif
    }
    __syncthreads();
  }

  // Load dy_in into s_dpre in wkmaj layout so dz_mid writes back in-place with zero extra SMEM!
  // On sm_120a+, kt=0..2 were already prefetched into retired 4 KiB chunks during blk==3.
  if (p.add_res) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const int r = tid >> 2, c = tid & 3, g = 3 * 4 + c;
    const bool lv = s_live[r] != 0u;
    cp_async16(s_dpre + 3u * 4096u + wkmaj(r, c),
               p.dy_in + static_cast<size_t>(lv ? row_zidx(r) : 0) * 128 + g * 8, lv ? 16u : 0u);
#else
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, kt = g >> 2, c = g & 3;
      const bool lv = s_live[r] != 0u;
      cp_async16(s_dpre + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c),
                 p.dy_in + static_cast<size_t>(lv ? row_zidx(r) : 0) * 128 + g * 8, lv ? 16u : 0u);
    }
#endif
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
        const float2 gi = __ldg(reinterpret_cast<const float2*>(p.gi_in + col));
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
    if (mk[rh]) {
      const float2 p0 = ab[tr * 2], p1 = ab[tr * 2 + 1];
      a = (p0.x + p1.x) * (1.f / 128.f);
      b = (p0.y + p1.y) * (1.f / 128.f);
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q, kt = col >> 5, c = (col >> 3) & 3;
      const uint32_t da = s_dpre + static_cast<uint32_t>(kt) * 4096u + wkmaj(tr, c) + static_cast<uint32_t>(q) * 4u;
      uint32_t out_w = 0u;
      if (mk[rh]) {
        const uint32_t zw = lds32(s_z + static_cast<uint32_t>(kt) * 4096u + wkmaj(tr, c) + static_cast<uint32_t>(q) * 4u);
        const float2 gi = __ldg(reinterpret_cast<const float2*>(p.gi_in + col));
        float d0 = rs[rh] * (gi.x * dxn_acc[nt][2 * rh] - a - (bf16lo(zw) - mu_i[rh]) * rs[rh] * b);
        float d1 = rs[rh] * (gi.y * dxn_acc[nt][2 * rh + 1] - a - (bf16hi(zw) - mu_i[rh]) * rs[rh] * b);
        if constexpr (PRESERVE_FP32_RES) {
          if (p.add_res) { const uint32_t yw = lds32(da); d0 += bf16lo(yw); d1 += bf16hi(yw); }
          out_w = pack_bf16(d0, d1);
        } else {
          out_w = pack_bf16(d0, d1);
          if (p.add_res) out_w = add_bf16x2_rn(lds32(da), out_w);
        }
      }
      sts32(da, out_w);
    }
  }
  __syncthreads();

  if (p.dz_mid_out != nullptr) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, kt = g >> 2, c = g & 3;
      if (row_in_L(r)) {
        wf_st_u4_pol(p.dz_mid_out + static_cast<size_t>(row_zidx(r)) * 128 + g * 8,
                     s_live[r] ? lds128(s_dpre + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c))
                               : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
      }
    }
    __syncthreads();
  }

  // =========================================================================
  // STAGE 2: TM_out B1 consuming dz_mid straight from s_dpre (wkmaj)
  //   Zero HBM read of dz_mid! s_z (s_a) and s_w are completely FREE.
  // =========================================================================
  const uint32_t s_a = s_z;
  const float inv_kr = (p.keep0_u8 != nullptr && p.kr_ptr != nullptr) ? safe_inv_kr(p.kr_ptr) : 1.f;

  if constexpr (B1_MODE == 2) {
    // Cached ps + gs: exact match to tc2_kf_b1_bm64_256t_kernel<true> (half_warp_sum).
    const int r_in = tid >> 4, g = tid & 15, kt = g >> 2, c = g & 3;
    float spx_v[8], eo2_v[8];
    const float4 s0v = __ldg(reinterpret_cast<const float4*>(p.spx_o + g * 8));
    const float4 s1v = __ldg(reinterpret_cast<const float4*>(p.spx_o + g * 8 + 4));
    const float4 e0v = __ldg(reinterpret_cast<const float4*>(p.eo2_o + g * 8));
    const float4 e1v = __ldg(reinterpret_cast<const float4*>(p.eo2_o + g * 8 + 4));
    spx_v[0]=s0v.x; spx_v[1]=s0v.y; spx_v[2]=s0v.z; spx_v[3]=s0v.w;
    spx_v[4]=s1v.x; spx_v[5]=s1v.y; spx_v[6]=s1v.z; spx_v[7]=s1v.w;
    eo2_v[0]=e0v.x; eo2_v[1]=e0v.y; eo2_v[2]=e0v.z; eo2_v[3]=e0v.w;
    eo2_v[4]=e1v.x; eo2_v[5]=e1v.y; eo2_v[6]=e1v.z; eo2_v[7]=e1v.w;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 16 + r_in;
      const bool active = s_live[r] != 0u;
      const uint32_t dst_off = static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c);
      uint32_t dpr_w[4] = {0u, 0u, 0u, 0u}, dgo_w[4] = {0u, 0u, 0u, 0u};
      float s1 = 0.f, s2 = 0.f;
      if (active) {
        const int zi = row_zidx(r);
        const size_t e = static_cast<size_t>(zi) * 16 + g;
        const uint4 vy = lds128(s_dpre + dst_off);
        const uint4 vp = __ldg(reinterpret_cast<const uint4*>(p.ps_out_cache) + e);
        const uint4 vg = __ldg(reinterpret_cast<const uint4*>(p.gs_out_cache) + e);
        uint2 kv = make_uint2(0x01010101u, 0x01010101u);
        if (p.keep0_u8 != nullptr) {
          kv = __ldg(reinterpret_cast<const uint2*>(p.keep0_u8 + static_cast<size_t>(row_j(r)) * 128 + g * 8));
        }
        const float2 so = __ldg(p.st_out_o + zi);
        const uint32_t yw[4] = {vy.x, vy.y, vy.z, vy.w};
        const uint32_t pw[4] = {vp.x, vp.y, vp.z, vp.w};
        const uint32_t gw[4] = {vg.x, vg.y, vg.z, vg.w};
        const uint32_t kw[2] = {kv.x, kv.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t kb0 = (kw[j >> 1] >> (8 * ((j & 1) * 2))) & 0xffu;
          const uint32_t kb1 = (kw[j >> 1] >> (8 * ((j & 1) * 2 + 1))) & 0xffu;
          const float fd0 = (p.keep0_u8 != nullptr) ? (kb0 ? inv_kr : 0.f) : 1.f;
          const float fd1 = (p.keep0_u8 != nullptr) ? (kb1 ? inv_kr : 0.f) : 1.f;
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
      sts128(s_a + dst_off, make_uint4(dpr_w[0], dpr_w[1], dpr_w[2], dpr_w[3]));
      sts128(s_dpre + dst_off, make_uint4(dgo_w[0], dgo_w[1], dgo_w[2], dgo_w[3]));
      s1 = half_warp_sum(s1);
      s2 = half_warp_sum(s2);
      if (g == 0) sts64(s_s12 + static_cast<uint32_t>(r) * 8u, make_uint2(__float_as_uint(s1), __float_as_uint(s2)));
    }
    __syncthreads();
  } else {
    // B1_MODE == 0 (full nops recompute: ps + gs) or B1_MODE == 1 (recompute gs only).
    // Exact match to tc2_kf_b1_bm64_256t_kernel<false> (4-thread quad_sum + wn=0/1 sum).
    uint32_t wp_reg[8][2];
    if constexpr (B1_MODE == 0) {
      // Load tri_out[128, 64] -> s_a (wmmaj<64>) and compute pacc = tri_out @ wo3^T -> wp_reg[8][2].
      const int r_in = tid >> 3, cg = tid & 7, tok = t0 + cg * 8;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int ch = it * 32 + r_in;
        if constexpr (RS64) {
          const bool ok_tp = (tok < Ts_i);
          cp_async16(s_a + wmmaj<64>(ch, cg),
                     p.tri_out + static_cast<size_t>(ch) * p.Ts + (ok_tp ? tok : 0),
                     ok_tp ? 16u : 0u);
        } else if constexpr (!PAD_TAIL) {
          cp_async16(s_a + wmmaj<64>(ch, cg),
                     p.tri_out + static_cast<size_t>(ch) * p.Ts + static_cast<size_t>(tok), 16u);
        } else if (((p.L | p.Ls) & 7) == 0) {
          const bool vt = (tok < p.T);
          const size_t tp = vt ? tok_to_pad_fd(tok, p.L, p.Ls, p.fdL) : 0;
          cp_async16(s_a + wmmaj<64>(ch, cg),
                     p.tri_out + static_cast<size_t>(ch) * p.Ts + tp, vt ? 16u : 0u);
        } else {
          sts128(s_a + wmmaj<64>(ch, cg),
                 wf_ld_plane_u4_safe<true>(p.tri_out + static_cast<size_t>(ch) * p.Ts, tok, p.T, p.L, p.Ls, p.fdL));
        }
      }
      cp_async_commit(); cp_async_wait<0>(); __syncthreads();
      float pacc[8][4];
      wf_b1_gemm_xtri_wo3_64(s_a, s_w, p.wo3_o, tid, wm, wn, lane, pacc);
      float ro_p[2], mro_p[2];
      uint8_t act_p[2];
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int trow = 16 * wm + g8 + 8 * rh;
        act_p[rh] = s_live[trow];
        const float2 so = act_p[rh] ? __ldg(p.st_out_o + row_zidx(trow)) : make_float2(0.f, 0.f);
        ro_p[rh] = so.y;
        mro_p[rh] = so.x * so.y;
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = 64 * wn + 8 * nt + 2 * q;
        const float2 vso = __ldg(reinterpret_cast<const float2*>(p.so_o + col));
        const float2 veo = __ldg(reinterpret_cast<const float2*>(p.eo_o + col));
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          if (act_p[rh]) {
            const float p0 = round_bf16f(fmaf(ro_p[rh], pacc[nt][2 * rh], fmaf(-mro_p[rh], vso.x, veo.x)));
            const float p1 = round_bf16f(fmaf(ro_p[rh], pacc[nt][2 * rh + 1], fmaf(-mro_p[rh], vso.y, veo.y)));
            wp_reg[nt][rh] = pack_bf16(p0, p1);
          } else {
            wp_reg[nt][rh] = 0u;
          }
        }
      }
    }

#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, kt = g >> 2, c = g & 3;
      const bool live = s_live[r] != 0u;
      const int zi = live ? row_zidx(r) : 0;
      cp_async16(s_a + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c),
                 p.z1_in + static_cast<size_t>(zi) * 128 + g * 8, live ? 16u : 0u);
    }
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();
    float gacc[8][4];
    wf_b1_gemm_64x128x128<false>(s_a, s_w, p.wg3_o, tid, wm, wn, lane, gacc);

    float s1_acc[2] = {0.f, 0.f}, s2_acc[2] = {0.f, 0.f};
    const bool has_keep = (p.keep0_u8 != nullptr);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q;
      const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg_o + col));
      const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg_o + col));
      const float2 vspx = __ldg(reinterpret_cast<const float2*>(p.spx_o + col));
      const float2 veo2 = __ldg(reinterpret_cast<const float2*>(p.eo2_o + col));
      const int kt = col >> 5, c = (col >> 3) & 3;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int trow = 16 * wm + g8 + 8 * rh;
        const uint32_t off = static_cast<uint32_t>(kt) * 4096u + wkmaj(trow, c) + static_cast<uint32_t>(q) * 4u;
        uint32_t dpr_p = 0u, dgo_p = 0u;
        if (s_live[trow] != 0u) {
          const int zi = row_zidx(trow);
          const float2 si = __ldg(p.st_in_o + zi);
          const float2 so = __ldg(p.st_out_o + zi);
          const float rs_i = si.y, mr_i = si.x * si.y, ro = so.y;
          const uint32_t yw = lds32(s_dpre + off);
          uint32_t pw;
          if constexpr (B1_MODE == 0) {
            pw = wp_reg[nt][rh];
          } else {
            pw = __ldg(reinterpret_cast<const uint32_t*>(p.ps_out_cache + static_cast<size_t>(zi) * 128 + col));
          }
          uint32_t k0 = 1u, k1 = 1u;
          if (has_keep) {
            const uint8_t* kp = p.keep0_u8 + static_cast<size_t>(row_j(trow)) * 128 + col;
            k0 = __ldg(kp); k1 = __ldg(kp + 1);
          }
          const float fd0 = has_keep ? (k0 ? inv_kr : 0.f) : 1.f;
          const float fd1 = has_keep ? (k1 ? inv_kr : 0.f) : 1.f;
          const float fyd0 = (fd0 != 0.f) ? round_bf16f(bf16lo(yw) * fd0) : 0.f;
          const float fyd1 = (fd1 != 0.f) ? round_bf16f(bf16hi(yw) * fd1) : 0.f;
          const float fg0 = round_bf16f(fmaf(rs_i, gacc[nt][2 * rh], fmaf(-mr_i, vsg.x, veg.x)));
          const float fg1 = round_bf16f(fmaf(rs_i, gacc[nt][2 * rh + 1], fmaf(-mr_i, vsg.y, veg.y)));
          const float sv0 = fmaf(0.5f, tanh_approx(fg0), 0.5f);
          const float sv1 = fmaf(0.5f, tanh_approx(fg1), 0.5f);
          const float pv0 = 2.f * bf16lo(pw), pv1 = 2.f * bf16hi(pw);
          const float dp0 = fyd0 * sv0, dp1 = fyd1 * sv1;
          dpr_p = pack_bf16(dp0 * ro, dp1 * ro);
          dgo_p = pack_bf16(fyd0 * pv0 * sv0 * (1.f - sv0), fyd1 * pv1 * sv1 * (1.f - sv1));
          s1_acc[rh] = fmaf(dp0, vspx.x, fmaf(dp1, vspx.y, s1_acc[rh]));
          s2_acc[rh] = fmaf(dp0, pv0 - veo2.x, fmaf(dp1, pv1 - veo2.y, s2_acc[rh]));
        }
        sts32(s_a + off, dpr_p);
        sts32(s_dpre + off, dgo_p);
      }
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const float q1 = quad_sum(s1_acc[rh]), q2 = quad_sum(s2_acc[rh]);
      if (q == 0 && wn == 0) {
        sts64(s_s12 + static_cast<uint32_t>(16 * wm + g8 + 8 * rh) * 8u, make_uint2(__float_as_uint(q1), __float_as_uint(q2)));
      }
    }
    __syncthreads();
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const float q1 = quad_sum(s1_acc[rh]), q2 = quad_sum(s2_acc[rh]);
      if (q == 0 && wn == 1) {
        const uint32_t trow_off = static_cast<uint32_t>(16 * wm + g8 + 8 * rh) * 8u;
        const uint2 u0 = lds64(s_s12 + trow_off);
        sts64(s_s12 + trow_off,
              make_uint2(__float_as_uint(__uint_as_float(u0.x) + q1),
                         __float_as_uint(__uint_as_float(u0.y) + q2)));
      }
    }
    __syncthreads();
  }

  float acc[8][4];
  wf_b1_gemm_64x128x128<false>(s_a, s_w, p.wo_t_o, tid, wm, wn, lane, acc);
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
    float mu[8], a1[8], a2r[8];
    uint8_t live_tok[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = g * 8 + e;
      const bool live = s_live[r] != 0u;
      live_tok[e] = live ? 1u : 0u;
      if (live) {
        const float2 so = __ldg(p.st_out_o + row_zidx(r));
        const uint2 u = lds64(s_s12 + static_cast<uint32_t>(r) * 8u);
        mu[e] = so.x;
        a1[e] = so.y * __uint_as_float(u.x) * (1.f / 128.f);
        a2r[e] = so.y * so.y * __uint_as_float(u.y) * (1.f / 128.f);
      } else {
        mu[e] = a1[e] = a2r[e] = 0.f;
      }
    }
    const bool valid_g = RS64 ? (tok_b < Ts_i) : (!PAD_TAIL || (tok_b < p.T));
    if (valid_g) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int ch = it * 32 + r_in;
        const float gc = __ldg(p.go_o + ch);
        const uint4 dv_u = lds128(s_a + swz64(ch, g));
        const uint4 xv_u = RS64
            ? __ldg(reinterpret_cast<const uint4*>(p.tri_out + static_cast<size_t>(ch) * p.Ts + tok_b))
            : wf_ld_plane_u4_safe<PAD_TAIL>(p.tri_out + static_cast<size_t>(ch) * p.Ts, tok_b, p.T, p.L, p.Ls, p.fdL);
        const uint32_t dw[4] = {dv_u.x, dv_u.y, dv_u.z, dv_u.w};
        const uint32_t xw[4] = {xv_u.x, xv_u.y, xv_u.z, xv_u.w};
        uint32_t ow[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float o0 = live_tok[2 * e] ? (gc * bf16lo(dw[e]) - a1[2 * e] - (bf16lo(xw[e]) - mu[2 * e]) * a2r[2 * e]) : 0.f;
          const float o1 = live_tok[2 * e + 1] ? (gc * bf16hi(dw[e]) - a1[2 * e + 1] - (bf16hi(xw[e]) - mu[2 * e + 1]) * a2r[2 * e + 1]) : 0.f;
          ow[e] = pack_bf16(o0, o1);
        }
        if constexpr (RS64) {
          wf_st_u4_pol(p.dt_out + static_cast<size_t>(ch) * p.Ts + tok_b, make_uint4(ow[0], ow[1], ow[2], ow[3]), p.ef_writes);
        } else {
          wf_st_plane_u4_safe<PAD_TAIL>(p.dt_out + static_cast<size_t>(ch) * p.Ts,
                                        make_uint4(ow[0], ow[1], ow[2], ow[3]), tok_b, p.T, p.L, p.Ls, p.fdL, p.ef_writes);
        }
      }
    }
    __syncthreads();
  }

  wf_b1_gemm_64x128x128<true>(s_dpre, s_w, p.wgo_raw_o, tid, wm, wn, lane, acc);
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
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15;
    if (row_in_L(r)) {
      wf_st_u4_pol(p.dxg_out + static_cast<size_t>(row_zidx(r)) * 128 + g * 8,
                   s_live[r] ? lds128(s_a + swz128(r, g)) : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
    }
  }
}

}  // namespace tc2_w5_fuse_sm120
