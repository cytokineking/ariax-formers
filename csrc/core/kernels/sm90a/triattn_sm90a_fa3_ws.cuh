// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
//
// W14-1: Exact 16-Bit BF16 Hopper sm_90a TriAttn B2 Accelerated Pipeline
//   (C=128, NH=4, D=32, FP32 dBias, BC2_CUDA_FP8=0, zero cluster=4, zero cudaMalloc, kMaxL=2048).
//
// Note on architecture selection (empirically gated on 700 W H100 SXM5):
//   - 3-WG setmaxnreg(40,232) WS, S=4 dBias slices, Dual-Pipe exp2, BK=256, and KR=3
//     were benchmarked and rejected in Stage-1 (0.37x-0.88x vs Turn 89 kr2_bk128).
//   - The winning exact-BF16 architecture combines 4 orthogonal upgrades on 2-WG kr2_bk128:
//       1. FULL_K (removes per-element ko0/ko1 from inner loop; keeps scale*dp pre-pack to avoid
//          FP32 dK overflow while matching canonical kr2_bk128 scaling)
//       2. Split true FP32 dQ merge (sDQ_r0[2] + sDQ_w0r1 = 24 KiB + double-buffered
//          sDQ_bf16[2] = 16 KiB -> 219 KiB total <= 227 KiB): both WGs spill r=0 FP32 partials
//          immediately to free 16 regs (0 B spills, r=254!), then after 1 CTA sync w=0 merges
//          r=0 and w=1 merges r=1 in FP32 in parallel before 1x BF16 TMA reduce_add_3d each
//          (avoids fa3.cuh#L879 BF16 rounding cancellation at ~230 TF).
//       3. Packed native-fragment FP32 dB layout (8x st/ld.shared.v4.f32) + in-place unpack
//       4. Vectorized uint4 LSE/DELTA nonfinite + mask-prefix scan (scan_nonfin_u4) writing
//          a per-(device,stream,dbias_out) 16 B slot in static .bss, hoisting row_has_nonfin_u64
//          out of the hot loop while keeping exact fallback to canonical kr2_bk128 whenever
//          any live nonfinite or internal mask hole is present (zero host sync, CUDA-graph safe).
//
//   Achieves 1.11x-1.24x (212-235 TF @ L=512..1024) incl. memset+scan+edge+unpack+fallback guard,
//   with 0 B spills, 0 B stack, and 0 C751x/C752x warnings on the hot kernel.
#pragma once

#include "triattn_sm90a_fa3.cuh"

namespace tc2::sm90a_fa3::b2_ws {

using namespace ta;

// Internal C++ linkage entry points implemented in triattn_sm90a_fa3_ws_tu.cu
// (keeps the exported C symbol surface unchanged at exp=96).
int warmup();
int try_launch(
    int dev, int sms, int L, int bias_ld, int dbias_ld, int lse_ld,
    const uint8_t* mask_u8,
    const CUtensorMap& qm, const CUtensorMap& dm, const CUtensorMap& km,
    const CUtensorMap& vm, const CUtensorMap& bm, const CUtensorMap& dbm,
    const CUtensorMap& dqm,
    const float* lse_buf, const float* delta_buf,
    void* dq_out, void* dk_out, void* dv_out, float* dbias_out,
    bool dbias_prezeroed, bool dq_prezeroed, cudaStream_t stream);

// ---------------------------------------------------------------------------
// Native-fragment packed FP32 dB SW128 helpers (4,096-coord bijection verified)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t sdb_v4_base(uint32_t dbb, int T) {
  const uint32_t r = static_cast<uint32_t>(T >> 3);
  const uint32_t c8 = static_cast<uint32_t>(T & 7);
  return dbb + r * 128u + ((c8 ^ (r & 7u)) << 4);
}
__device__ __forceinline__ void sdb_st32_v4_ptx(uint32_t b, const float (&dp)[32]) {
  asm("st.shared.v4.f32 [%0 + 0],     {%1,%2,%3,%4};\n"  :: "r"(b), "f"(dp[0]),  "f"(dp[1]),  "f"(dp[2]),  "f"(dp[3])  : "memory");
  asm("st.shared.v4.f32 [%0 + 2048],  {%1,%2,%3,%4};\n"  :: "r"(b), "f"(dp[4]),  "f"(dp[5]),  "f"(dp[6]),  "f"(dp[7])  : "memory");
  asm("st.shared.v4.f32 [%0 + 4096],  {%1,%2,%3,%4};\n"  :: "r"(b), "f"(dp[8]),  "f"(dp[9]),  "f"(dp[10]), "f"(dp[11]) : "memory");
  asm("st.shared.v4.f32 [%0 + 6144],  {%1,%2,%3,%4};\n"  :: "r"(b), "f"(dp[12]), "f"(dp[13]), "f"(dp[14]), "f"(dp[15]) : "memory");
  asm("st.shared.v4.f32 [%0 + 8192],  {%1,%2,%3,%4};\n"  :: "r"(b), "f"(dp[16]), "f"(dp[17]), "f"(dp[18]), "f"(dp[19]) : "memory");
  asm("st.shared.v4.f32 [%0 + 10240], {%1,%2,%3,%4};\n"  :: "r"(b), "f"(dp[20]), "f"(dp[21]), "f"(dp[22]), "f"(dp[23]) : "memory");
  asm("st.shared.v4.f32 [%0 + 12288], {%1,%2,%3,%4};\n"  :: "r"(b), "f"(dp[24]), "f"(dp[25]), "f"(dp[26]), "f"(dp[27]) : "memory");
  asm("st.shared.v4.f32 [%0 + 14336], {%1,%2,%3,%4};\n"  :: "r"(b), "f"(dp[28]), "f"(dp[29]), "f"(dp[30]), "f"(dp[31]) : "memory");
}
__device__ __forceinline__ void sdb_rmw32_v4_ptx(uint32_t b, const float (&dp)[32]) {
  {
    float4 a0, a1, a2, a3;
    asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 0];\n"    : "=f"(a0.x), "=f"(a0.y), "=f"(a0.z), "=f"(a0.w) : "r"(b) : "memory");
    asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 2048];\n" : "=f"(a1.x), "=f"(a1.y), "=f"(a1.z), "=f"(a1.w) : "r"(b) : "memory");
    asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 4096];\n" : "=f"(a2.x), "=f"(a2.y), "=f"(a2.z), "=f"(a2.w) : "r"(b) : "memory");
    asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 6144];\n" : "=f"(a3.x), "=f"(a3.y), "=f"(a3.z), "=f"(a3.w) : "r"(b) : "memory");
    asm("st.shared.v4.f32 [%0 + 0],    {%1,%2,%3,%4};\n" :: "r"(b), "f"(a0.x + dp[0]),  "f"(a0.y + dp[1]),  "f"(a0.z + dp[2]),  "f"(a0.w + dp[3])  : "memory");
    asm("st.shared.v4.f32 [%0 + 2048], {%1,%2,%3,%4};\n" :: "r"(b), "f"(a1.x + dp[4]),  "f"(a1.y + dp[5]),  "f"(a1.z + dp[6]),  "f"(a1.w + dp[7])  : "memory");
    asm("st.shared.v4.f32 [%0 + 4096], {%1,%2,%3,%4};\n" :: "r"(b), "f"(a2.x + dp[8]),  "f"(a2.y + dp[9]),  "f"(a2.z + dp[10]), "f"(a2.w + dp[11]) : "memory");
    asm("st.shared.v4.f32 [%0 + 6144], {%1,%2,%3,%4};\n" :: "r"(b), "f"(a3.x + dp[12]), "f"(a3.y + dp[13]), "f"(a3.z + dp[14]), "f"(a3.w + dp[15]) : "memory");
  }
  {
    float4 a0, a1, a2, a3;
    asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 8192];\n"  : "=f"(a0.x), "=f"(a0.y), "=f"(a0.z), "=f"(a0.w) : "r"(b) : "memory");
    asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 10240];\n" : "=f"(a1.x), "=f"(a1.y), "=f"(a1.z), "=f"(a1.w) : "r"(b) : "memory");
    asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 12288];\n" : "=f"(a2.x), "=f"(a2.y), "=f"(a2.z), "=f"(a2.w) : "r"(b) : "memory");
    asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 14336];\n" : "=f"(a3.x), "=f"(a3.y), "=f"(a3.z), "=f"(a3.w) : "r"(b) : "memory");
    asm("st.shared.v4.f32 [%0 + 8192],  {%1,%2,%3,%4};\n" :: "r"(b), "f"(a0.x + dp[16]), "f"(a0.y + dp[17]), "f"(a0.z + dp[18]), "f"(a0.w + dp[19]) : "memory");
    asm("st.shared.v4.f32 [%0 + 10240], {%1,%2,%3,%4};\n" :: "r"(b), "f"(a1.x + dp[20]), "f"(a1.y + dp[21]), "f"(a1.z + dp[22]), "f"(a1.w + dp[23]) : "memory");
    asm("st.shared.v4.f32 [%0 + 12288], {%1,%2,%3,%4};\n" :: "r"(b), "f"(a2.x + dp[24]), "f"(a2.y + dp[25]), "f"(a2.z + dp[26]), "f"(a2.w + dp[27]) : "memory");
    asm("st.shared.v4.f32 [%0 + 14336], {%1,%2,%3,%4};\n" :: "r"(b), "f"(a3.x + dp[28]), "f"(a3.y + dp[29]), "f"(a3.z + dp[30]), "f"(a3.w + dp[31]) : "memory");
  }
}

__device__ __forceinline__ void smx_fast_pr0(
    float (&st)[32], float (&dp)[32],
    uint32_t sL_a, uint32_t sDl_a, int t4, float scl) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c0 = 8 * i + 2 * t4;
    const float2 ls = lds64f(sL_a + c0 * 4), dl = lds64f(sDl_a + c0 * 4);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float pr = ex2f(fmaf(st[4 * i + e], scl, -((e & 1) ? ls.y : ls.x)));
      st[4 * i + e] = pr;
      dp[4 * i + e] = (pr != 0.f) ? (pr * (dp[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
    }
  }
}

__device__ __forceinline__ void store_dkdv_full(
    bf* __restrict__ DK, bf* __restrict__ DV,
    int L, int n, int h, int kt, int k_base_t, int t4, int lane,
    const float (&dk)[16], const float (&dv)[16]) {
  const int k0 = kt * 64 + k_base_t;
  const long rbase = static_cast<long>(n) * L + k0;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    uint32_t ink[4], inv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ink[i] = pack2(dk[4 * i + 2 * hf], dk[4 * i + 2 * hf + 1]);
      inv[i] = pack2(dv[4 * i + 2 * hf], dv[4 * i + 2 * hf + 1]);
    }
    const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
    *reinterpret_cast<uint4*>(DK + off) = quad_transpose_m(ink, lane);
    *reinterpret_cast<uint4*>(DV + off) = quad_transpose_m(inv, lane);
  }
}

__device__ __forceinline__ void st_f32_16(uint32_t base, int T, const float (&d)[16]) {
  const uint32_t b = base + static_cast<uint32_t>(T) * 16u;
  asm volatile("st.shared.v4.f32 [%0 + 0],    {%1,%2,%3,%4};\n" :: "r"(b), "f"(d[0]),  "f"(d[1]),  "f"(d[2]),  "f"(d[3])  : "memory");
  asm volatile("st.shared.v4.f32 [%0 + 2048], {%1,%2,%3,%4};\n" :: "r"(b), "f"(d[4]),  "f"(d[5]),  "f"(d[6]),  "f"(d[7])  : "memory");
  asm volatile("st.shared.v4.f32 [%0 + 4096], {%1,%2,%3,%4};\n" :: "r"(b), "f"(d[8]),  "f"(d[9]),  "f"(d[10]), "f"(d[11]) : "memory");
  asm volatile("st.shared.v4.f32 [%0 + 6144], {%1,%2,%3,%4};\n" :: "r"(b), "f"(d[12]), "f"(d[13]), "f"(d[14]), "f"(d[15]) : "memory");
}

__device__ __forceinline__ void mg_f32_16(
    uint32_t src_r, uint32_t dst_bf, int T, int st_r, int st_c8, const float (&d)[16],
    bool qv0 = true, bool qv1 = true) {
  const uint32_t br = src_r + static_cast<uint32_t>(T) * 16u;
  float4 a0, a1;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 0];\n"    : "=f"(a0.x), "=f"(a0.y), "=f"(a0.z), "=f"(a0.w) : "r"(br) : "memory");
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 2048];\n" : "=f"(a1.x), "=f"(a1.y), "=f"(a1.z), "=f"(a1.w) : "r"(br) : "memory");
  stsm_x4(sw64_off(dst_bf, st_r, st_c8),
          qv0 ? pack2(a0.x + d[0], a0.y + d[1]) : 0u,
          qv1 ? pack2(a0.z + d[2], a0.w + d[3]) : 0u,
          qv0 ? pack2(a1.x + d[4], a1.y + d[5]) : 0u,
          qv1 ? pack2(a1.z + d[6], a1.w + d[7]) : 0u);
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 4096];\n" : "=f"(a0.x), "=f"(a0.y), "=f"(a0.z), "=f"(a0.w) : "r"(br) : "memory");
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 6144];\n" : "=f"(a1.x), "=f"(a1.y), "=f"(a1.z), "=f"(a1.w) : "r"(br) : "memory");
  stsm_x4(sw64_off(dst_bf, st_r, 2 + st_c8),
          qv0 ? pack2(a0.x + d[8],  a0.y + d[9])  : 0u,
          qv1 ? pack2(a0.z + d[10], a0.w + d[11]) : 0u,
          qv0 ? pack2(a1.x + d[12], a1.y + d[13]) : 0u,
          qv1 ? pack2(a1.z + d[14], a1.w + d[15]) : 0u);
}

__device__ __forceinline__ void mg_f32_2src(
    uint32_t src_w0, uint32_t src_w1, uint32_t dst_bf, int T, int st_r, int st_c8,
    bool qv0 = true, bool qv1 = true) {
  const uint32_t b0 = src_w0 + static_cast<uint32_t>(T) * 16u;
  const uint32_t b1 = src_w1 + static_cast<uint32_t>(T) * 16u;
  float4 x0, y0, x1, y1;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 0];\n"    : "=f"(x0.x), "=f"(x0.y), "=f"(x0.z), "=f"(x0.w) : "r"(b0) : "memory");
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 0];\n"    : "=f"(y0.x), "=f"(y0.y), "=f"(y0.z), "=f"(y0.w) : "r"(b1) : "memory");
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 2048];\n" : "=f"(x1.x), "=f"(x1.y), "=f"(x1.z), "=f"(x1.w) : "r"(b0) : "memory");
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 2048];\n" : "=f"(y1.x), "=f"(y1.y), "=f"(y1.z), "=f"(y1.w) : "r"(b1) : "memory");
  stsm_x4(sw64_off(dst_bf, st_r, st_c8),
          qv0 ? pack2(x0.x + y0.x, x0.y + y0.y) : 0u,
          qv1 ? pack2(x0.z + y0.z, x0.w + y0.w) : 0u,
          qv0 ? pack2(x1.x + y1.x, x1.y + y1.y) : 0u,
          qv1 ? pack2(x1.z + y1.z, x1.w + y1.w) : 0u);
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 4096];\n" : "=f"(x0.x), "=f"(x0.y), "=f"(x0.z), "=f"(x0.w) : "r"(b0) : "memory");
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 4096];\n" : "=f"(y0.x), "=f"(y0.y), "=f"(y0.z), "=f"(y0.w) : "r"(b1) : "memory");
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 6144];\n" : "=f"(x1.x), "=f"(x1.y), "=f"(x1.z), "=f"(x1.w) : "r"(b0) : "memory");
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4 + 6144];\n" : "=f"(y1.x), "=f"(y1.y), "=f"(y1.z), "=f"(y1.w) : "r"(b1) : "memory");
  stsm_x4(sw64_off(dst_bf, st_r, 2 + st_c8),
          qv0 ? pack2(x0.x + y0.x, x0.y + y0.y) : 0u,
          qv1 ? pack2(x0.z + y0.z, x0.w + y0.w) : 0u,
          qv0 ? pack2(x1.x + y1.x, x1.y + y1.y) : 0u,
          qv1 ? pack2(x1.z + y1.z, x1.w + y1.w) : 0u);
}

__device__ __forceinline__ void sanitize_tail_rows(uint8_t* tile_sm, int valid_rows, int T_) {
  if (T_ >= valid_rows && T_ < 64) {
    uint4* p = reinterpret_cast<uint4*>(tile_sm + T_ * 64);
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    p[0] = z; p[1] = z; p[2] = z; p[3] = z;
  }
}

__device__ __forceinline__ void sanitize_tile64_range(
    uint8_t* tile_sm, int base, int valid_cnt, int hole_lo, int hole_hi, int T_) {
  if (T_ < 64) {
    const int idx = base + T_;
    if (T_ >= valid_cnt || (idx >= hole_lo && idx < hole_hi)) {
      uint4* p = reinterpret_cast<uint4*>(tile_sm + T_ * 64);
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      p[0] = z; p[1] = z; p[2] = z; p[3] = z;
    }
  }
}

// ---------------------------------------------------------------------------
// 1. Exact LSE/DELTA nonfinite + contiguous / single-internal-gap mask classifier
//    g_info[0]: 0 = eligible for fast dv4/edge path, 1 = fallback to canonical kr2_bk128
//    g_info[1]: L_eff (end of last live residue + 1; L if mask_u8 == nullptr)
//    g_info[2]: qt_full = L_eff / 64
//    g_info[3]: kt_full = (L_eff / 128) * 2
//    g_info[4]: hole_lo (L_eff if no internal hole; else 0 < hole_lo < hole_hi < L_eff)
//    g_info[5]: hole_hi (L_eff if no internal hole; else hole_lo < hole_hi < L_eff)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) scan_nonfin_mask_u4(
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK, int L, int lse_ld,
    uint32_t* __restrict__ g_info) {
  __shared__ int s_leff;
  __shared__ int s_hlo;
  __shared__ int s_hhi;
  __shared__ int s_fb;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    int leff = L;
    int hole_lo = L;
    int hole_hi = L;
    int fb = 0;
    if (MASK != nullptr) {
      const int nwords = (L + 31) >> 5;
      // state: 0=prefix 1s, 1=first 0-run, 2=second 1-run, 3=trailing 0-run
      int state = 0;
      leff = 0;
      hole_lo = L;
      hole_hi = L;
      for (int wi = 0; wi < nwords; ++wi) {
        const int idx = wi * 32 + lane;
        const bool live = (idx < L) && (__ldg(MASK + idx) != 0u);
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, live);
        if (lane == 0 && fb == 0) {
          const int w_len = min(32, L - wi * 32);
          int bit = 0;
          while (bit < w_len) {
            const uint32_t shifted = m >> bit;
            const int avail = w_len - bit;
            if ((state & 1) == 0) {
              const uint32_t inv = ~shifted;
              const int run = (inv == 0u) ? avail : min(avail, __ffs(inv) - 1);
              if (run == avail) {
                bit = w_len;
              } else {
                const int pos = wi * 32 + bit + run;
                if (state == 0) {
                  if (pos == 0) { fb = 1; break; }  // leading zeros unsupported
                  hole_lo = pos;
                  state = 1;
                } else {
                  leff = pos;
                  state = 3;
                }
                bit += run;
              }
            } else {
              const int run = (shifted == 0u) ? avail : min(avail, __ffs(shifted) - 1);
              if (run == avail) {
                bit = w_len;
              } else {
                const int pos = wi * 32 + bit + run;
                if (state == 1) {
                  hole_hi = pos;
                  state = 2;
                } else {
                  fb = 1;  // >= 2 internal zero gaps
                  break;
                }
                bit += run;
              }
            }
          }
        }
      }
      if (lane == 0 && fb == 0) {
        if (state == 0) {
          leff = L;
          hole_lo = L;
          hole_hi = L;
        } else if (state == 1) {
          leff = hole_lo;
          hole_lo = leff;
          hole_hi = leff;
        } else if (state == 2) {
          leff = L;
        }
        if (leff < 128) fb = 1;
      }
      fb = __shfl_sync(0xFFFFFFFFu, fb, 0);
      leff = __shfl_sync(0xFFFFFFFFu, leff, 0);
      hole_lo = __shfl_sync(0xFFFFFFFFu, hole_lo, 0);
      hole_hi = __shfl_sync(0xFFFFFFFFu, hole_hi, 0);
    }
    if (lane == 0) {
      s_leff = leff;
      s_hlo = hole_lo;
      s_hhi = hole_hi;
      s_fb = fb;
      if (blockIdx.x == 0) {
        if (fb) {
          atomicOr(g_info, 1u);
        } else {
          g_info[1] = static_cast<uint32_t>(leff);
          g_info[2] = static_cast<uint32_t>(leff >> 6);
          g_info[3] = static_cast<uint32_t>((leff >> 7) << 1);
          g_info[4] = static_cast<uint32_t>(hole_lo);
          g_info[5] = static_cast<uint32_t>(hole_hi);
        }
      }
    }
  }
  __syncthreads();
  if (s_fb != 0) return;

  const int leff = s_leff;
  const int hole_lo = s_hlo;
  const int hole_hi = s_hhi;
  const int rows = leff * NH;
  const int vec_len = (leff + 3) >> 2;
  const long total_vec = static_cast<long>(rows) * vec_len;
  const long stride = static_cast<long>(gridDim.x) * blockDim.x;
  uint32_t bad = 0u;
  for (long idx = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total_vec; idx += stride) {
    const int r = static_cast<int>(idx / vec_len);
    const int n_row = r / NH;
    if (n_row >= hole_lo && n_row < hole_hi) continue;
    const int c4 = static_cast<int>(idx - static_cast<long>(r) * vec_len) << 2;
    const long off = static_cast<long>(r) * lse_ld + c4;
    const uint4 l = *reinterpret_cast<const uint4*>(LSE + off);
    const uint4 d = *reinterpret_cast<const uint4*>(DELTA + off);
    if (c4 + 0 < leff && !(c4 + 0 >= hole_lo && c4 + 0 < hole_hi)) bad |= ((l.x & 0x7F800000u) == 0x7F800000u) | ((d.x & 0x7F800000u) == 0x7F800000u);
    if (c4 + 1 < leff && !(c4 + 1 >= hole_lo && c4 + 1 < hole_hi)) bad |= ((l.y & 0x7F800000u) == 0x7F800000u) | ((d.y & 0x7F800000u) == 0x7F800000u);
    if (c4 + 2 < leff && !(c4 + 2 >= hole_lo && c4 + 2 < hole_hi)) bad |= ((l.z & 0x7F800000u) == 0x7F800000u) | ((d.z & 0x7F800000u) == 0x7F800000u);
    if (c4 + 3 < leff && !(c4 + 3 >= hole_lo && c4 + 3 < hole_hi)) bad |= ((l.w & 0x7F800000u) == 0x7F800000u) | ((d.w & 0x7F800000u) == 0x7F800000u);
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u)) {
    if ((threadIdx.x & 31) == 0) atomicOr(g_info, 1u);
  }
}

// ---------------------------------------------------------------------------
// 2. Fast guarded interior kernel (2-WG KR=2 BK=128, dir_dq, late_wait, v4 dB)
//    HAS_TAIL=false: L_eff == L && (L % 128) == 0 (0 B spills, r=250, 0 C75xx!)
//    HAS_TAIL=true:  also executes qt == qt_full in the same CTA so dK/dV stay
//                    100% FP32-exact across all qt (preserves P1-1 cancellation!).
// ---------------------------------------------------------------------------
namespace k2_dir {
constexpr int KR = 2, BQ = 64, QT = 4096, BT = 8192, DB = 16384, KV_ALL = 32768;
constexpr int QDO_STG = KR * (2 * QT + 512);
constexpr int OFF_KV = 0, OFF_DB = 32768, OFF_B = 98304, OFF_DS = 131072, OFF_DQ = 147456;
constexpr int OFF_QDO = 147456 + 40960;  // 24 KiB f32 (sDQ_r0[2] + sDQ_w0r1) + 16 KiB bf16[2]
constexpr int OFF_BAR = OFF_QDO + ((2 * QDO_STG + 1023) & ~1023);
constexpr int SMEM = OFF_BAR + 1024;  // 219 KiB <= 227 KiB
static_assert(SMEM <= kMaxSmem, "k2_dir exceeds SMEM");
}  // namespace k2_dir

template <bool HAS_TAIL>
__global__ void __launch_bounds__(256, 1) kr2_dv4_fast_guarded(
    int L, int lse_ld,
    float scl, float scale,
    const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap, const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap, const __grid_constant__ CUtensorMap dbmap,
    const __grid_constant__ CUtensorMap dqmap,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    const uint32_t* __restrict__ g_info,
    bf* __restrict__ DK, bf* __restrict__ DV) {
  if (__ldg(g_info + 0) != 0u) return;
  const int leff0 = static_cast<int>(__ldg(g_info + 1));
  if (leff0 < 128 || leff0 > L) return;
  const int qt_full0 = static_cast<int>(__ldg(g_info + 2));
  const int kt_full0 = static_cast<int>(__ldg(g_info + 3));
  const int hlo0 = HAS_TAIL ? static_cast<int>(__ldg(g_info + 4)) : leff0;
  const int hhi0 = HAS_TAIL ? static_cast<int>(__ldg(g_info + 5)) : leff0;
  if (HAS_TAIL && (hlo0 < 0 || hlo0 > hhi0 || hhi0 > leff0)) return;
  {
    const int kg_full0 = kt_full0 >> 1;
    const int g_full0 = leff0 >> 1;
    const bool hh0 = HAS_TAIL && (hlo0 < hhi0);
    const int h_kg_n0 = hh0 ? (min((hhi0 + 127) >> 7, kg_full0) - min(hlo0 >> 7, kg_full0)) : 0;
    const int h_g_n0 = hh0 ? (min((hhi0 + 1) >> 1, g_full0) - min(hlo0 >> 1, g_full0)) : 0;
    if ((g_full0 - h_g_n0) * NH * (kg_full0 - h_kg_n0) <= 0) return;
  }

  using namespace k2_dir;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  auto sK = [&](int r, int w) { return sBase + OFF_KV + (r * 2 + w) * 2 * QT; };
  auto sV = [&](int r, int w) { return sK(r, w) + QT; };
  auto sDB = [&](int w, int d) { return sBase + OFF_DB + (w * 2 + d) * DB; };
  auto sB = [&](int w, int d) { return sBase + OFF_B + (w * 2 + d) * BT; };
  auto sDS = [&](int w) { return sBase + OFF_DS + w * BT; };
  auto sDQ_r0 = [&](int ww) { return sBase + OFF_DQ + ww * 8192; };
  auto sDQ_w0r1 = [&]() { return sBase + OFF_DQ + 16384; };
  auto sDQ_bf16 = [&](int d, int r) { return sBase + OFF_DQ + 24576 + (d * KR + r) * QT; };
  auto sQ = [&](int s, int r) { return sBase + OFF_QDO + s * QDO_STG + r * (2 * QT + 512); };
  auto sD = [&](int s, int r) { return sQ(s, r) + QT; };
  auto sL = [&](int s, int r) { return sQ(s, r) + 2 * QT; };
  auto sDl = [&](int s, int r) { return sL(s, r) + 256; };
  const uint32_t bar0 = sBase + OFF_BAR, kvf = bar0;
  auto qdf = [&](int s) { return bar0 + 8u * (1 + s); };
  auto bfb = [&](int w, int d) { return bar0 + 8u * (3 + w * 2 + d); };
  // Use unused tail of OFF_BAR [256..320) to keep HAS_TAIL bounds out of registers across the hot loop.
  int* s_ctx = HAS_TAIL ? reinterpret_cast<int*>(raw + OFF_BAR + 256) : nullptr;
  const int tid = threadIdx.x, w = tid >> 7, T = tid & 127;
  const int wi = T >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const int st_r = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), st_c8 = lane >> 4;
  const int k_base_t = 16 * wi + g8;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + OFF_BAR);
    for (int i = 0; i < 7; ++i) bar_init(bars + i, 1);
    bar_init_fence();
    if constexpr (HAS_TAIL) {
      const int kg_full = kt_full0 >> 1, g_full = leff0 >> 1;
      const bool hh = (hlo0 < hhi0);
      const int h_kg_lo = hh ? min(hlo0 >> 7, kg_full) : kg_full;
      const int h_kg_n = hh ? (min((hhi0 + 127) >> 7, kg_full) - h_kg_lo) : 0;
      const int h_g_lo = hh ? min(hlo0 >> 1, g_full) : g_full;
      const int h_g_n = hh ? (min((hhi0 + 1) >> 1, g_full) - h_g_lo) : 0;
      const int h_qt_lo = hh ? min(hlo0 >> 6, qt_full0) : qt_full0;
      const int h_qt_hi = hh ? min((hhi0 + 63) >> 6, qt_full0) : qt_full0;
      const int n_kg_fast = kg_full - h_kg_n;
      const int n_g_fast = g_full - h_g_n;
      s_ctx[0] = n_g_fast * NH * n_kg_fast;  // ntasks
      s_ctx[1] = n_kg_fast;
      s_ctx[2] = h_kg_lo;
      s_ctx[3] = h_kg_n;
      s_ctx[4] = h_g_lo;
      s_ctx[5] = h_g_n;
      s_ctx[6] = h_qt_lo;
      s_ctx[7] = h_qt_hi;
      s_ctx[8] = qt_full0;
      s_ctx[9] = leff0;
      s_ctx[10] = hlo0;
      s_ctx[11] = hhi0;
    }
  }
  __syncthreads();
  const int ntasks = HAS_TAIL ? s_ctx[0] : ((leff0 >> 1) * NH * (kt_full0 >> 1));
  int kv_ph = 0, q_ph0 = 0, q_ph1 = 0, b_ph0 = 0, b_ph1 = 0, bd_seq = 0;
  bool db_in0 = false, db_in1 = false, dq_in0 = false, dq_in1 = false;
  auto fire_qd_full = [&](int g, int h, int qt, int s) {
    if (tid == 0) {
      expect_tx(qdf(s), static_cast<uint32_t>(KR * (2 * QT + 512)));
      for (int r = 0; r < KR; ++r) {
        const int n = g * KR + r;
        load_3d(&qmap, sQ(s, r), qdf(s), h * D, qt * BQ, n);
        load_3d(&dmap, sD(s, r), qdf(s), h * D, qt * BQ, n);
        const long li = (static_cast<long>(n) * NH + h) * lse_ld + qt * BQ;
        load_1d_bulk(sL(s, r), LSE + li, 256u, qdf(s));
        load_1d_bulk(sDl(s, r), DELTA + li, 256u, qdf(s));
      }
    }
  };
  auto fire_b = [&](int h, int kt, int qt, int d) {
    if (T == 0) {
      expect_tx(bfb(w, d), BT);
      load_3d(&bmap, sB(w, d), bfb(w, d), kt * 64, qt * BQ, h);
    }
  };

  for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
    const int n_kg_f = HAS_TAIL ? s_ctx[1] : (kt_full0 >> 1);
    const int kg_i = t % n_kg_f;
    const int kg = HAS_TAIL ? ((kg_i < s_ctx[2]) ? kg_i : (kg_i + s_ctx[3])) : kg_i;
    const int rr = t / n_kg_f, h = rr % NH;
    const int g_i = rr / NH;
    const int g = HAS_TAIL ? ((g_i < s_ctx[4]) ? g_i : (g_i + s_ctx[5])) : g_i;
    const int kt = kg * 2 + w;
    if (tid == 0) {
      expect_tx(kvf, KV_ALL);
      for (int r = 0; r < KR; ++r) {
        for (int ww = 0; ww < 2; ++ww) {
          load_3d(&kmap, sK(r, ww), kvf, h * D, (kg * 2 + ww) * 64, g * KR + r);
          load_3d(&vmap, sV(r, ww), kvf, h * D, (kg * 2 + ww) * 64, g * KR + r);
        }
      }
    }
    wait(kvf, kv_ph);
    kv_ph ^= 1;
    float dk[2][16] = {}, dv[2][16] = {};
    // Strictly ascending query-tile order (0..qt_e-1) with in-loop hole sanitization
    // (0 extra pipeline drains, 0 unpipelined hole loop, full v4 dB on all qt < qt_full!).
    const int qt_full_l = HAS_TAIL ? s_ctx[8] : qt_full0;
    if (qt_full_l > 0) {
      fire_qd_full(g, h, 0, 0);
      fire_b(h, kt, 0, 0);
    }
    for (int qt = 0; qt < qt_full_l; ++qt) {
      const int ds = qt & 1, nds = ds ^ 1, bs = bd_seq & 1;
      wait(qdf(ds), ds ? q_ph1 : q_ph0);
      if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
      wait(bfb(w, ds), ds ? b_ph1 : b_ph0);
      if (ds) b_ph1 ^= 1; else b_ph0 ^= 1;
      bool synced = false;
      if constexpr (HAS_TAIL) {
        if (__builtin_expect(qt >= s_ctx[6] && qt < s_ctx[7], 0)) {
          const int hlo_e = s_ctx[10], hhi_e = s_ctx[11];
          sanitize_tile64_range(raw + (sQ(ds, w) - sBase), qt * BQ, BQ, hlo_e, hhi_e, T);
          sanitize_tile64_range(raw + (sD(ds, w) - sBase), qt * BQ, BQ, hlo_e, hhi_e, T);
          if (T < 64) {
            const int qabs = qt * BQ + T;
            if (qabs >= hlo_e && qabs < hhi_e) {
              reinterpret_cast<float*>(raw + (sL(ds, w) - sBase))[T] = __int_as_float(0x7f7fffff);
              reinterpret_cast<float*>(raw + (sDl(ds, w) - sBase))[T] = 0.f;
              uint4* bp = reinterpret_cast<uint4*>(raw + (sB(w, ds) - sBase) + T * 128);
              const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
              for (int j = 0; j < 8; ++j) bp[j] = z;
            }
          }
          fence_proxy_async();
          __syncthreads();
          synced = true;
        }
      }
      // CTA sync before BOTH next-slot prefetch AND final-iter sDQ_r0/sDQ_w0r1 overwrite (P0 fix).
      if (qt >= 1 && !synced) __syncthreads();
      if (qt + 1 < qt_full_l) {
        fire_qd_full(g, h, qt + 1, nds);
        fire_b(h, kt, qt + 1, nds);
      }
      const uint32_t bt = sB(w, ds), dbb = sDB(w, bs), dsw = sDS(w);
      float st0[32], dp0[32], st1[32], dp1[32], dq_cur[16], b_reg[32];
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2) {
        const int qr = 16 * i2 + tq;
        uint32_t r4[4];
        ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
        const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
        b_reg[8 * i2] = a0.x; b_reg[8 * i2 + 1] = a0.y; b_reg[8 * i2 + 2] = a1.x; b_reg[8 * i2 + 3] = a1.y;
        b_reg[8 * i2 + 4] = a2.x; b_reg[8 * i2 + 5] = a2.y; b_reg[8 * i2 + 6] = a3.x; b_reg[8 * i2 + 7] = a3.y;
      }
#pragma unroll
      for (int i = 0; i < 32; ++i) st0[i] = b_reg[i];
      wg_fence();
      mma_ss_n64<0, 0>(st0, desc_k64(sK(0, w)), desc_k64(sQ(ds, 0)), 1u);
      mma_ss_n64<0, 0>(st0, desc_k64(sK(0, w) + 32), desc_k64(sQ(ds, 0) + 32), 1u);
      mma_ss_n64<0, 0>(dp0, desc_k64(sV(0, w)), desc_k64(sD(ds, 0)), 0u);
      mma_ss_n64<0, 0>(dp0, desc_k64(sV(0, w) + 32), desc_k64(sD(ds, 0) + 32), 1u);
      wg_commit();
#pragma unroll
      for (int i = 0; i < 32; ++i) st1[i] = b_reg[i];
      wg_fence();
      mma_ss_n64<0, 0>(st1, desc_k64(sK(1, w)), desc_k64(sQ(ds, 1)), 1u);
      mma_ss_n64<0, 0>(st1, desc_k64(sK(1, w) + 32), desc_k64(sQ(ds, 1) + 32), 1u);
      mma_ss_n64<0, 0>(dp1, desc_k64(sV(1, w)), desc_k64(sD(ds, 1)), 0u);
      mma_ss_n64<0, 0>(dp1, desc_k64(sV(1, w) + 32), desc_k64(sD(ds, 1) + 32), 1u);
      wg_commit();
      wg_wait<1>();
      smx_fast_pr0(st0, dp0, sL(ds, 0), sDl(ds, 0), t4, scl);
      if (bd_seq >= 2 && T == 0) bulk_wait_read<3>();
      named_sync(1 + w, 128);
      sdb_st32_v4_ptx(sdb_v4_base(dbb, T), dp0);
      uint32_t pa0[16], sa0[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        pa0[i] = pack2(st0[2 * i], st0[2 * i + 1]);
        sa0[i] = pack2(dp0[2 * i] * scale, dp0[2 * i + 1] * scale);
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]);
      }
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t ap[4] = {pa0[4 * kk], pa0[4 * kk + 1], pa0[4 * kk + 2], pa0[4 * kk + 3]};
        uint32_t as[4] = {sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]};
        mma_rs_n32<1>(dv[0], ap, desc_mn64(sD(ds, 0) + kk * 1024, QT), 1u);
        mma_rs_n32<1>(dk[0], as, desc_mn64(sQ(ds, 0) + kk * 1024, QT), 1u);
      }
      wg_commit();
      fence_proxy_async();
      named_sync(1 + w, 128);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(0, w) + kk * 1024, QT), kk ? 1u : 0u);
      }
      wg_commit();
      wg_wait<2>();
      smx_fast_pr0(st1, dp1, sL(ds, 1), sDl(ds, 1), t4, scl);
      sdb_rmw32_v4_ptx(sdb_v4_base(dbb, T), dp1);
      fence_proxy_async();
      named_sync(1 + w, 128);
      if (T == 0) {
        reduce_add_3d(&dbmap, dbb, kt * 64, qt * BQ, h);
        reduce_add_3d(&dbmap, dbb + 8192, kt * 64 + 32, qt * BQ, h);
        bulk_commit();
      }
      if (bs) db_in1 = true; else db_in0 = true;
      uint32_t pa1[16], sa1[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        pa1[i] = pack2(st1[2 * i], st1[2 * i + 1]);
        sa1[i] = pack2(dp1[2 * i] * scale, dp1[2 * i + 1] * scale);
      }
      wg_wait<0>();
      st_f32_16(sDQ_r0(w), T, dq_cur);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]);
      }
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t ap[4] = {pa1[4 * kk], pa1[4 * kk + 1], pa1[4 * kk + 2], pa1[4 * kk + 3]};
        uint32_t as[4] = {sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]};
        mma_rs_n32<1>(dv[1], ap, desc_mn64(sD(ds, 1) + kk * 1024, QT), 1u);
        mma_rs_n32<1>(dk[1], as, desc_mn64(sQ(ds, 1) + kk * 1024, QT), 1u);
      }
      wg_commit();
      fence_proxy_async();
      named_sync(1 + w, 128);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(1, w) + kk * 1024, QT), kk ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      if (w == 0) st_f32_16(sDQ_w0r1(), T, dq_cur);
      if (bd_seq >= 2 && T == 0) bulk_wait_read<3>();
      __syncthreads();
      if (w == 0) mg_f32_2src(sDQ_r0(0), sDQ_r0(1), sDQ_bf16(bs, 0), T, st_r, st_c8);
      else        mg_f32_16(sDQ_w0r1(), sDQ_bf16(bs, 1), T, st_r, st_c8, dq_cur);
      fence_proxy_async();
      named_sync(1 + w, 128);
      if (T == 0) {
        reduce_add_3d(&dqmap, sDQ_bf16(bs, w), h * D, qt * BQ, g * KR + w);
        bulk_commit();
      }
      if (bs) dq_in1 = true; else dq_in0 = true;
      ++bd_seq;
    }

    if constexpr (HAS_TAIL) {
      const int leff_e = s_ctx[9];
      const int hlo_e = s_ctx[10];
      const int hhi_e = s_ctx[11];
      const int qt_full = s_ctx[8];
      const int rem_eff = leff_e - qt_full * BQ;
      if (rem_eff > 0) {
        // Single trailing tile qt_full in the same CTA so DK/DV match canonical FP32 order!
        if (db_in0 || db_in1 || dq_in0 || dq_in1) {
          if (T == 0) bulk_wait_read<0>();
        }
        __syncthreads();
        bd_seq = 0;
        db_in0 = db_in1 = dq_in0 = dq_in1 = false;
        uint32_t db_o00 = 0, db_o01 = 0, db_o10 = 0, db_o11 = 0;
        sdb_offsets(k_base_t, t4, db_o00, db_o01, db_o10, db_o11);
        const int qt = qt_full;
        const int ds = 0;
        const int qlen = rem_eff;
        if (tid == 0) {
          const uint32_t lb_t = static_cast<uint32_t>(((qlen + 3) & ~3) * 4);
          expect_tx(qdf(ds), static_cast<uint32_t>(KR * (2 * QT + 2 * lb_t)));
          for (int r = 0; r < KR; ++r) {
            const int n = g * KR + r;
            load_3d(&qmap, sQ(ds, r), qdf(ds), h * D, qt * BQ, n);
            load_3d(&dmap, sD(ds, r), qdf(ds), h * D, qt * BQ, n);
            const long li = (static_cast<long>(n) * NH + h) * lse_ld + qt * BQ;
            load_1d_bulk(sL(ds, r), LSE + li, lb_t, qdf(ds));
            load_1d_bulk(sDl(ds, r), DELTA + li, lb_t, qdf(ds));
          }
        }
        fire_b(h, kt, qt, ds);
        wait(qdf(ds), ds ? q_ph1 : q_ph0);
        if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
        wait(bfb(w, ds), ds ? b_ph1 : b_ph0);
        if (ds) b_ph1 ^= 1; else b_ph0 ^= 1;
        if (w == 0) {
          sanitize_tile64_range(raw + (sQ(ds, 0) - sBase), qt * BQ, qlen, hlo_e, hhi_e, T);
          sanitize_tile64_range(raw + (sD(ds, 0) - sBase), qt * BQ, qlen, hlo_e, hhi_e, T);
        } else {
          sanitize_tile64_range(raw + (sQ(ds, 1) - sBase), qt * BQ, qlen, hlo_e, hhi_e, T);
          sanitize_tile64_range(raw + (sD(ds, 1) - sBase), qt * BQ, qlen, hlo_e, hhi_e, T);
        }
        fence_proxy_async();
        __syncthreads();
        const uint32_t bt = sB(w, ds), dbb = sDB(w, ds), dsw = sDS(w);
        float dq_cur[16] = {};
#pragma unroll 1
        for (int r = 0; r < 2; ++r) {
          float st_[32], dp[32];
#pragma unroll
          for (int i2 = 0; i2 < 4; ++i2) {
            const int qr = 16 * i2 + tq;
            uint32_t r4[4];
            ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
            const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
            st_[8 * i2] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
            st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
          }
          wg_fence();
          mma_ss_n64<0, 0>(st_, desc_k64(sK(r, w)), desc_k64(sQ(ds, r)), 1u);
          mma_ss_n64<0, 0>(st_, desc_k64(sK(r, w) + 32), desc_k64(sQ(ds, r) + 32), 1u);
          mma_ss_n64<0, 0>(dp, desc_k64(sV(r, w)), desc_k64(sD(ds, r)), 0u);
          mma_ss_n64<0, 0>(dp, desc_k64(sV(r, w) + 32), desc_k64(sD(ds, r) + 32), 1u);
          wg_commit();
          wg_wait<0>();
          uint32_t pa[16], sa_[16];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const int q_abs0 = qt * BQ + c0, q_abs1 = q_abs0 + 1;
            const bool b0 = (c0 < qlen) && !(q_abs0 >= hlo_e && q_abs0 < hhi_e);
            const bool b1 = (c0 + 1 < qlen) && !(q_abs1 >= hlo_e && q_abs1 < hhi_e);
            const float2 ls = (c0 < qlen) ? lds64f(sL(ds, r) + c0 * 4) : make_float2(0.f, 0.f);
            const float2 dl = (c0 < qlen) ? lds64f(sDl(ds, r) + c0 * 4) : make_float2(0.f, 0.f);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = (e & 1) ? b1 : b0;
              const float pr = ok ? ex2f(fmaf(st_[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st_[4 * i + e] = pr;
              dp[4 * i + e] = (ok && pr != 0.f) ? (pr * (dp[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
            const int ib = i * 1024;
            const uint32_t p00 = dbb + db_o00 + ib, p01 = dbb + db_o01 + ib;
            const uint32_t p10 = dbb + db_o10 + ib, p11 = dbb + db_o11 + ib;
            st_s_f32_ptx(p00, (r ? ld_s_f32_ptx(p00) : 0.f) + dp[4 * i + 0]);
            st_s_f32_ptx(p01, (r ? ld_s_f32_ptx(p01) : 0.f) + dp[4 * i + 1]);
            st_s_f32_ptx(p10, (r ? ld_s_f32_ptx(p10) : 0.f) + dp[4 * i + 2]);
            st_s_f32_ptx(p11, (r ? ld_s_f32_ptx(p11) : 0.f) + dp[4 * i + 3]);
            pa[2 * i] = pack2(st_[4 * i], st_[4 * i + 1]);
            pa[2 * i + 1] = pack2(st_[4 * i + 2], st_[4 * i + 3]);
            sa_[2 * i] = pack2(dp[4 * i] * scale, dp[4 * i + 1] * scale);
            sa_[2 * i + 1] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
          }
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                    sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]);
          }
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t ap[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
            uint32_t as[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
            if (r == 0) {
              mma_rs_n32<1>(dv[0], ap, desc_mn64(sD(ds, 0) + kk * 1024, QT), 1u);
              mma_rs_n32<1>(dk[0], as, desc_mn64(sQ(ds, 0) + kk * 1024, QT), 1u);
            } else {
              mma_rs_n32<1>(dv[1], ap, desc_mn64(sD(ds, 1) + kk * 1024, QT), 1u);
              mma_rs_n32<1>(dk[1], as, desc_mn64(sQ(ds, 1) + kk * 1024, QT), 1u);
            }
          }
          wg_commit();
          fence_proxy_async();
          named_sync(1 + w, 128);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(r, w) + kk * 1024, QT), kk ? 1u : 0u);
          }
          wg_commit();
          wg_wait<0>();
          if (r == 0) st_f32_16(sDQ_r0(w), T, dq_cur);
        }
        fence_proxy_async();
        named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&dbmap, dbb, kt * 64, qt * BQ, h);
          reduce_add_3d(&dbmap, dbb + 8192, kt * 64 + 32, qt * BQ, h);
          bulk_commit();
        }
        const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
        const bool qv0 = (q0 < leff_e) && !(q0 >= hlo_e && q0 < hhi_e);
        const bool qv1 = (q1 < leff_e) && !(q1 >= hlo_e && q1 < hhi_e);
        if (w == 0) st_f32_16(sDQ_w0r1(), T, dq_cur);
        __syncthreads();
        if (w == 0) mg_f32_2src(sDQ_r0(0), sDQ_r0(1), sDQ_bf16(ds, 0), T, st_r, st_c8, qv0, qv1);
        else        mg_f32_16(sDQ_w0r1(), sDQ_bf16(ds, 1), T, st_r, st_c8, dq_cur, qv0, qv1);
        fence_proxy_async();
        named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&dqmap, sDQ_bf16(ds, w), h * D, qt * BQ, g * KR + w);
          bulk_commit();
        }
        if (T == 0) bulk_wait_read<0>();
        __syncthreads();
      }
    }

    store_dkdv_full(DK, DV, L, g * KR, h, kt, k_base_t, t4, lane, dk[0], dv[0]);
    store_dkdv_full(DK, DV, L, g * KR + 1, h, kt, k_base_t, t4, lane, dk[1], dv[1]);
    __syncthreads();
  }
  if ((db_in0 || db_in1 || dq_in0 || dq_in1) && T == 0) bulk_wait_read<0>();
  __syncthreads();
}

// ---------------------------------------------------------------------------
// 3. Guarded disjoint edge kernel: covers ONLY (kg >= kg_full || g >= g_full)
//    across [0, L_eff), plus zeroes DK/DV rows n in [L_eff, L) and cols k in [L_eff, L).
//    Writes packed v4 dB when (qt < qt_full && kt < kt_full) (odd row n = L_eff - 1)
//    and canonical dB on all other tiles.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1) kr2_dv4_edge_guarded(
    int L, int lse_ld,
    float scl, float scale,
    const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap, const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap, const __grid_constant__ CUtensorMap dbmap,
    const __grid_constant__ CUtensorMap dqmap,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    const uint32_t* __restrict__ g_info,
    bf* __restrict__ DK, bf* __restrict__ DV) {
  if (__ldg(g_info + 0) != 0u) return;
  const int leff0 = static_cast<int>(__ldg(g_info + 1));
  if (leff0 < 128 || leff0 > L) return;
  const int qt_full0 = static_cast<int>(__ldg(g_info + 2));
  const int kt_full0 = static_cast<int>(__ldg(g_info + 3));
  const int hlo0 = static_cast<int>(__ldg(g_info + 4));
  const int hhi0 = static_cast<int>(__ldg(g_info + 5));
  if (hlo0 < 0 || hlo0 > hhi0 || hhi0 > leff0) return;
  if (hlo0 == hhi0 && qt_full0 * 64 == L && kt_full0 * 64 == L && (leff0 >> 1) * 2 == L) return;

  using namespace k2_dir;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  auto sK = [&](int r, int w) { return sBase + OFF_KV + (r * 2 + w) * 2 * QT; };
  auto sV = [&](int r, int w) { return sK(r, w) + QT; };
  auto sDB = [&](int w, int d) { return sBase + OFF_DB + (w * 2 + d) * DB; };
  auto sB = [&](int w, int d) { return sBase + OFF_B + (w * 2 + d) * BT; };
  auto sDS = [&](int w) { return sBase + OFF_DS + w * BT; };
  auto sDQ_r0 = [&](int ww) { return sBase + OFF_DQ + ww * 8192; };
  auto sDQ_w0r1 = [&]() { return sBase + OFF_DQ + 16384; };
  auto sDQ_bf16 = [&](int d, int r) { return sBase + OFF_DQ + 24576 + (d * KR + r) * QT; };
  auto sQ = [&](int s, int r) { return sBase + OFF_QDO + s * QDO_STG + r * (2 * QT + 512); };
  auto sD = [&](int s, int r) { return sQ(s, r) + QT; };
  auto sL = [&](int s, int r) { return sQ(s, r) + 2 * QT; };
  auto sDl = [&](int s, int r) { return sL(s, r) + 256; };
  const uint32_t bar0 = sBase + OFF_BAR, kvf = bar0;
  auto qdf = [&](int s) { return bar0 + 8u * (1 + s); };
  auto bfb = [&](int w, int d) { return bar0 + 8u * (3 + w * 2 + d); };
  // Use unused tail of OFF_BAR [256..340) to keep edge/hole bounds out of registers across hot loop.
  int* s_ctx = reinterpret_cast<int*>(raw + OFF_BAR + 256);
  const int tid = threadIdx.x, w = tid >> 7, T = tid & 127;
  const int wi = T >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const int st_r = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), st_c8 = lane >> 4;
  const int k_base_t = 16 * wi + g8;
  uint32_t db_o00, db_o01, db_o10, db_o11;
  sdb_offsets(k_base_t, t4, db_o00, db_o01, db_o10, db_o11);
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + OFF_BAR);
    for (int i = 0; i < 7; ++i) bar_init(bars + i, 1);
    bar_init_fence();
    const bool hh = (hlo0 < hhi0);
    const int kg_full = kt_full0 >> 1, g_full = leff0 >> 1;
    const int kg_e = (leff0 + 127) >> 7, g_e = (leff0 + 1) >> 1, qt_e = (leff0 + 63) >> 6;
    const int h_kg_lo = hh ? min(hlo0 >> 7, kg_full) : kg_full;
    const int h_kg_n = hh ? (min((hhi0 + 127) >> 7, kg_full) - h_kg_lo) : 0;
    const int h_g_lo = hh ? min(hlo0 >> 1, g_full) : g_full;
    const int h_g_n = hh ? (min((hhi0 + 1) >> 1, g_full) - h_g_lo) : 0;
    const int h_qt_lo = hh ? min(hlo0 >> 6, qt_full0) : qt_full0;
    const int h_qt_hi = hh ? min((hhi0 + 63) >> 6, qt_full0) : qt_full0;
    const int n_kg_fast = kg_full - h_kg_n;
    const int n_kg_edge = h_kg_n + (kg_e - kg_full);
    const int n_g_edge = h_g_n + (g_e - g_full);
    const int nt_k = g_e * NH * n_kg_edge;
    const int nt_g = n_g_edge * NH * n_kg_fast;
    s_ctx[0] = nt_k;
    s_ctx[1] = nt_k + nt_g;
    s_ctx[2] = n_kg_edge;
    s_ctx[3] = n_kg_fast;
    s_ctx[4] = h_kg_lo;
    s_ctx[5] = h_kg_n;
    s_ctx[6] = h_g_lo;
    s_ctx[7] = h_g_n;
    s_ctx[8] = kg_full;
    s_ctx[9] = g_full;
    s_ctx[10] = h_qt_lo;
    s_ctx[11] = h_qt_hi;
    s_ctx[12] = qt_full0;
    s_ctx[13] = qt_e;
    s_ctx[14] = kt_full0;
    s_ctx[15] = leff0;
    s_ctx[16] = hlo0;
    s_ctx[17] = hhi0;
    s_ctx[18] = h_kg_lo << 1;
    s_ctx[19] = (h_kg_lo + h_kg_n) << 1;
  }
  __syncthreads();
  int kv_ph = 0, q_ph0 = 0, q_ph1 = 0, b_ph0 = 0, b_ph1 = 0;
  bool db_in0 = false, db_in1 = false, dq_in0 = false, dq_in1 = false;

  for (int t = blockIdx.x; t < s_ctx[1]; t += gridDim.x) {
    int kg = 0, h = 0, g = 0;
    if (t < s_ctx[0]) {
      const int n_ke = s_ctx[2];
      const int kg_i = t % n_ke;
      kg = (kg_i < s_ctx[5]) ? (s_ctx[4] + kg_i) : (s_ctx[8] + (kg_i - s_ctx[5]));
      const int rr = t / n_ke;
      h = rr % NH;
      g = rr / NH;
    } else {
      const int tg = t - s_ctx[0];
      const int n_kf = s_ctx[3];
      const int kg_i = tg % n_kf;
      kg = (kg_i < s_ctx[4]) ? kg_i : (kg_i + s_ctx[5]);
      const int rr = tg / n_kf;
      h = rr % NH;
      const int g_i = rr / NH;
      g = (g_i < s_ctx[7]) ? (s_ctx[6] + g_i) : (s_ctx[9] + (g_i - s_ctx[7]));
    }
    const int leff = s_ctx[15], hole_lo = s_ctx[16], hole_hi = s_ctx[17];
    const int kt = kg * 2 + w;
    const bool has_k = (kt * 64 < leff);
    const int kv_valid = has_k ? min(64, leff - kt * 64) : 0;
    const int two_k = (kv_valid > 32) ? 1 : 0;
    const int n0 = g * KR, n1 = g * KR + 1;
    const bool rl0 = (n0 < leff) && !(n0 >= hole_lo && n0 < hole_hi);
    const bool rl1 = (n1 < leff) && !(n1 >= hole_lo && n1 < hole_hi);
    const int k_abs0 = kt * 64 + k_base_t;
    const int k_abs1 = k_abs0 + 8;
    const bool ko0 = (k_base_t < kv_valid) && !(k_abs0 >= hole_lo && k_abs0 < hole_hi);
    const bool ko1 = (k_base_t + 8 < kv_valid) && !(k_abs1 >= hole_lo && k_abs1 < hole_hi);
    if (!rl0 && !rl1) {
      if (has_k) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int n = g * KR + r;
          if (n >= leff) continue;
          const long rbase = static_cast<long>(n) * L + k_abs0;
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            if (k_abs0 + 8 * hf >= leff) continue;
            const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
            *reinterpret_cast<uint4*>(DK + off) = z;
            *reinterpret_cast<uint4*>(DV + off) = z;
          }
        }
      }
      continue;
    }
    if (tid == 0) {
      expect_tx(kvf, KV_ALL);
      for (int r = 0; r < KR; ++r) {
        const int n = min(g * KR + r, leff - 1);
        for (int ww = 0; ww < 2; ++ww) {
          const int ktile = min(kg * 2 + ww, (leff - 1) >> 6);
          load_3d(&kmap, sK(r, ww), kvf, h * D, ktile * 64, n);
          load_3d(&vmap, sV(r, ww), kvf, h * D, ktile * 64, n);
        }
      }
    }
    wait(kvf, kv_ph);
    kv_ph ^= 1;
    if (has_k && (kv_valid < 64 || (kt * 64 < hole_hi && kt * 64 + 64 > hole_lo))) {
      if (rl0) {
        sanitize_tile64_range(raw + (sK(0, w) - sBase), kt * 64, kv_valid, hole_lo, hole_hi, T);
        sanitize_tile64_range(raw + (sV(0, w) - sBase), kt * 64, kv_valid, hole_lo, hole_hi, T);
      }
      if (rl1) {
        sanitize_tile64_range(raw + (sK(1, w) - sBase), kt * 64, kv_valid, hole_lo, hole_hi, T);
        sanitize_tile64_range(raw + (sV(1, w) - sBase), kt * 64, kv_valid, hole_lo, hole_hi, T);
      }
    }
    fence_proxy_async();
    __syncthreads();

    float dk[2][16] = {}, dv[2][16] = {};
    auto fire_qd_e = [&](int qt, int s) {
      if (tid == 0) {
        const int qlen = min(BQ, leff - qt * BQ);
        const uint32_t lb = static_cast<uint32_t>(((qlen + 3) & ~3) * 4);
        expect_tx(qdf(s), static_cast<uint32_t>(KR * (2 * QT + 2 * lb)));
        for (int r = 0; r < KR; ++r) {
          const int n = min(g * KR + r, leff - 1);
          load_3d(&qmap, sQ(s, r), qdf(s), h * D, qt * BQ, n);
          load_3d(&dmap, sD(s, r), qdf(s), h * D, qt * BQ, n);
          const long li = (static_cast<long>(n) * NH + h) * lse_ld + qt * BQ;
          load_1d_bulk(sL(s, r), LSE + li, lb, qdf(s));
          load_1d_bulk(sDl(s, r), DELTA + li, lb, qdf(s));
        }
      }
    };
    auto fire_b_e = [&](int qt, int d) {
      if (T == 0 && has_k) {
        expect_tx(bfb(w, d), BT);
        load_3d(&bmap, sB(w, d), bfb(w, d), kt * 64, qt * BQ, h);
      }
    };

    int bd_seq = 0;
    const bool use_fast_edge = (rl0 && rl1 && s_ctx[12] > 0);
    // Strict ascending qt order (0..qt_e-1) with in-loop hole sanitization (0 extra pipeline drains!).
    if (use_fast_edge) {
      const int qt_full_e = s_ctx[12];
      fire_qd_e(0, 0);
      fire_b_e(0, 0);
      for (int qt = 0; qt < qt_full_e; ++qt) {
        const int ds = qt & 1, nds = ds ^ 1, bs = bd_seq & 1;
        wait(qdf(ds), ds ? q_ph1 : q_ph0);
        if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
        if (has_k) {
          wait(bfb(w, ds), ds ? b_ph1 : b_ph0);
          if (ds) b_ph1 ^= 1; else b_ph0 ^= 1;
        }
        bool synced = false;
        if (__builtin_expect(qt >= s_ctx[10] && qt < s_ctx[11], 0)) {
          const int hlo_e = s_ctx[16], hhi_e = s_ctx[17];
          sanitize_tile64_range(raw + (sQ(ds, w) - sBase), qt * BQ, BQ, hlo_e, hhi_e, T);
          sanitize_tile64_range(raw + (sD(ds, w) - sBase), qt * BQ, BQ, hlo_e, hhi_e, T);
          if (T < 64) {
            const int qabs = qt * BQ + T;
            if (qabs >= hlo_e && qabs < hhi_e) {
              reinterpret_cast<float*>(raw + (sL(ds, w) - sBase))[T] = __int_as_float(0x7f7fffff);
              reinterpret_cast<float*>(raw + (sDl(ds, w) - sBase))[T] = 0.f;
              if (has_k) {
                uint4* bp = reinterpret_cast<uint4*>(raw + (sB(w, ds) - sBase) + T * 128);
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int j = 0; j < 8; ++j) bp[j] = z;
              }
            }
          }
          fence_proxy_async();
          __syncthreads();
          synced = true;
        }
        // CTA sync before BOTH next-slot prefetch AND final-iter sDQ_r0/sDQ_w0r1 overwrite (P0 fix).
        if (qt >= 1 && !synced) __syncthreads();
        if (qt + 1 < qt_full_e) {
          fire_qd_e(qt + 1, nds);
          fire_b_e(qt + 1, nds);
        }
        float dq_cur[16] = {};
        if (has_k) {
          const uint32_t bt = sB(w, ds), dbb = sDB(w, bs), dsw = sDS(w);
          float st0[32], dp0[32], st1[32], dp1[32], b_reg[32];
#pragma unroll
          for (int i2 = 0; i2 < 4; ++i2) {
            const int qr = 16 * i2 + tq;
            uint32_t r4[4];
            ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
            const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
            b_reg[8 * i2] = a0.x; b_reg[8 * i2 + 1] = a0.y; b_reg[8 * i2 + 2] = a1.x; b_reg[8 * i2 + 3] = a1.y;
            b_reg[8 * i2 + 4] = a2.x; b_reg[8 * i2 + 5] = a2.y; b_reg[8 * i2 + 6] = a3.x; b_reg[8 * i2 + 7] = a3.y;
          }
#pragma unroll
          for (int i = 0; i < 32; ++i) st0[i] = b_reg[i];
          wg_fence();
          mma_ss_n64<0, 0>(st0, desc_k64(sK(0, w)), desc_k64(sQ(ds, 0)), 1u);
          mma_ss_n64<0, 0>(st0, desc_k64(sK(0, w) + 32), desc_k64(sQ(ds, 0) + 32), 1u);
          mma_ss_n64<0, 0>(dp0, desc_k64(sV(0, w)), desc_k64(sD(ds, 0)), 0u);
          mma_ss_n64<0, 0>(dp0, desc_k64(sV(0, w) + 32), desc_k64(sD(ds, 0) + 32), 1u);
          wg_commit();
#pragma unroll
          for (int i = 0; i < 32; ++i) st1[i] = b_reg[i];
          wg_fence();
          mma_ss_n64<0, 0>(st1, desc_k64(sK(1, w)), desc_k64(sQ(ds, 1)), 1u);
          mma_ss_n64<0, 0>(st1, desc_k64(sK(1, w) + 32), desc_k64(sQ(ds, 1) + 32), 1u);
          mma_ss_n64<0, 0>(dp1, desc_k64(sV(1, w)), desc_k64(sD(ds, 1)), 0u);
          mma_ss_n64<0, 0>(dp1, desc_k64(sV(1, w) + 32), desc_k64(sD(ds, 1) + 32), 1u);
          wg_commit();
          wg_wait<1>();
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 0) + c0 * 4), dl = lds64f(sDl(ds, 0) + c0 * 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = (e & 2) ? ko1 : ko0;
              const float pr = ok ? ex2f(fmaf(st0[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st0[4 * i + e] = pr;
              dp0[4 * i + e] = (ok && pr != 0.f) ? (pr * (dp0[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
          if (bd_seq >= 2 && T == 0) bulk_wait_read<3>();
          named_sync(1 + w, 128);
          // t < nt_k has kt >= kt_full, so always canonical sDB here!
          sdb_st32_ptx(dbb, db_o00, db_o01, db_o10, db_o11, dp0);
          uint32_t pa0[16], sa0[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            pa0[i] = pack2(st0[2 * i], st0[2 * i + 1]);
            sa0[i] = pack2(dp0[2 * i] * scale, dp0[2 * i + 1] * scale);
          }
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                    sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]);
          }
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t ap[4] = {pa0[4 * kk], pa0[4 * kk + 1], pa0[4 * kk + 2], pa0[4 * kk + 3]};
            uint32_t as[4] = {sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]};
            mma_rs_n32<1>(dv[0], ap, desc_mn64(sD(ds, 0) + kk * 1024, QT), 1u);
            mma_rs_n32<1>(dk[0], as, desc_mn64(sQ(ds, 0) + kk * 1024, QT), 1u);
          }
          wg_commit();
          fence_proxy_async();
          named_sync(1 + w, 128);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(0, w) + kk * 1024, QT), kk ? 1u : 0u);
          }
          wg_commit();
          wg_wait<2>();
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 1) + c0 * 4), dl = lds64f(sDl(ds, 1) + c0 * 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = (e & 2) ? ko1 : ko0;
              const float pr = ok ? ex2f(fmaf(st1[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st1[4 * i + e] = pr;
              dp1[4 * i + e] = (ok && pr != 0.f) ? (pr * (dp1[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
          sdb_rmw32_bat4_ptx(dbb, db_o00, db_o01, db_o10, db_o11, dp1);
          fence_proxy_async();
          named_sync(1 + w, 128);
          if (T == 0) {
            reduce_add_3d(&dbmap, dbb, kt * 64, qt * BQ, h);
            if (two_k) reduce_add_3d(&dbmap, dbb + 8192, kt * 64 + 32, qt * BQ, h);
            bulk_commit();
          }
          if (bs) db_in1 = true; else db_in0 = true;
          uint32_t pa1[16], sa1[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            pa1[i] = pack2(st1[2 * i], st1[2 * i + 1]);
            sa1[i] = pack2(dp1[2 * i] * scale, dp1[2 * i + 1] * scale);
          }
          wg_wait<0>();
          st_f32_16(sDQ_r0(w), T, dq_cur);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                    sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]);
          }
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t ap[4] = {pa1[4 * kk], pa1[4 * kk + 1], pa1[4 * kk + 2], pa1[4 * kk + 3]};
            uint32_t as[4] = {sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]};
            mma_rs_n32<1>(dv[1], ap, desc_mn64(sD(ds, 1) + kk * 1024, QT), 1u);
            mma_rs_n32<1>(dk[1], as, desc_mn64(sQ(ds, 1) + kk * 1024, QT), 1u);
          }
          wg_commit();
          fence_proxy_async();
          named_sync(1 + w, 128);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(1, w) + kk * 1024, QT), kk ? 1u : 0u);
          }
          wg_commit();
          wg_wait<0>();
        } else {
          st_f32_16(sDQ_r0(w), T, dq_cur);
        }
        if (w == 0) st_f32_16(sDQ_w0r1(), T, dq_cur);
        if (bd_seq >= 2 && T == 0) {
          if (has_k) bulk_wait_read<3>();
          else       bulk_wait_read<1>();
        }
        __syncthreads();
        if (w == 0) mg_f32_2src(sDQ_r0(0), sDQ_r0(1), sDQ_bf16(bs, 0), T, st_r, st_c8);
        else        mg_f32_16(sDQ_w0r1(), sDQ_bf16(bs, 1), T, st_r, st_c8, dq_cur);
        fence_proxy_async();
        named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&dqmap, sDQ_bf16(bs, w), h * D, qt * BQ, g * KR + w);
          bulk_commit();
        }
        if (bs) dq_in1 = true; else dq_in0 = true;
        ++bd_seq;
      }
        if (T == 0) bulk_wait_read<0>();
        db_in0 = db_in1 = dq_in0 = dq_in1 = false;
        bd_seq = 0;
        __syncthreads();
      }

      const int m_lo = use_fast_edge ? s_ctx[12] : 0;
      const int m_hi = s_ctx[13];
      for (int qt = m_lo; qt < m_hi; ++qt) {
        const int ds = (qt - m_lo) & 1;
        const int q_valid = min(BQ, s_ctx[15] - qt * BQ);
      fire_qd_e(qt, ds);
      fire_b_e(qt, ds);
      wait(qdf(ds), ds ? q_ph1 : q_ph0);
      if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
      if (has_k) {
        wait(bfb(w, ds), ds ? b_ph1 : b_ph0);
        if (ds) b_ph1 ^= 1; else b_ph0 ^= 1;
      }
      if (q_valid < 64 || (qt * BQ < s_ctx[17] && qt * BQ + BQ > s_ctx[16])) {
        if (w == 0 && rl0) {
          sanitize_tile64_range(raw + (sQ(ds, 0) - sBase), qt * BQ, q_valid, s_ctx[16], s_ctx[17], T);
          sanitize_tile64_range(raw + (sD(ds, 0) - sBase), qt * BQ, q_valid, s_ctx[16], s_ctx[17], T);
        } else if (w == 1 && rl1) {
          sanitize_tile64_range(raw + (sQ(ds, 1) - sBase), qt * BQ, q_valid, s_ctx[16], s_ctx[17], T);
          sanitize_tile64_range(raw + (sD(ds, 1) - sBase), qt * BQ, q_valid, s_ctx[16], s_ctx[17], T);
        }
        fence_proxy_async();
      }
      if ((ds ? db_in1 : db_in0) && T == 0) bulk_wait_read<0>();
      if ((ds ? dq_in1 : dq_in0) && T == 0) bulk_wait_read<0>();
      __syncthreads();
      float dq_cur[16] = {};
      if (has_k) {
        const uint32_t bt = sB(w, ds), dbb = sDB(w, ds), dsw = sDS(w);
        const bool is_v4_tile = (qt < s_ctx[12] && kt < s_ctx[14]) &&
                                !(kt >= s_ctx[18] && kt < s_ctx[19]);
        const uint32_t v4b = sdb_v4_base(dbb, T);
        bool db_written = false;
#pragma unroll 1
        for (int r = 0; r < 2; ++r) {
          const bool rl = r ? rl1 : rl0;
          if (!rl) continue;
          float st_[32], dp[32];
#pragma unroll
          for (int i2 = 0; i2 < 4; ++i2) {
            const int qr = 16 * i2 + tq;
            uint32_t r4[4];
            ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
            const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
            st_[8 * i2] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
            st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
          }
          wg_fence();
          mma_ss_n64<0, 0>(st_, desc_k64(sK(r, w)), desc_k64(sQ(ds, r)), 1u);
          mma_ss_n64<0, 0>(st_, desc_k64(sK(r, w) + 32), desc_k64(sQ(ds, r) + 32), 1u);
          mma_ss_n64<0, 0>(dp, desc_k64(sV(r, w)), desc_k64(sD(ds, r)), 0u);
          mma_ss_n64<0, 0>(dp, desc_k64(sV(r, w) + 32), desc_k64(sD(ds, r) + 32), 1u);
          wg_commit();
          wg_wait<0>();
          uint32_t pa[16], sa_[16];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const int q_abs0 = qt * BQ + c0, q_abs1 = q_abs0 + 1;
            const bool b0 = (c0 < q_valid) && !(q_abs0 >= hole_lo && q_abs0 < hole_hi);
            const bool b1 = (c0 + 1 < q_valid) && !(q_abs1 >= hole_lo && q_abs1 < hole_hi);
            const float2 ls = (c0 < q_valid) ? lds64f(sL(ds, r) + c0 * 4) : make_float2(0.f, 0.f);
            const float2 dl = (c0 < q_valid) ? lds64f(sDl(ds, r) + c0 * 4) : make_float2(0.f, 0.f);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = ((e & 2) ? ko1 : ko0) && ((e & 1) ? b1 : b0);
              const float pr = ok ? ex2f(fmaf(st_[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st_[4 * i + e] = pr;
              dp[4 * i + e] = (ok && pr != 0.f) ? (pr * (dp[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
            pa[2 * i] = pack2(st_[4 * i], st_[4 * i + 1]);
            pa[2 * i + 1] = pack2(st_[4 * i + 2], st_[4 * i + 3]);
            sa_[2 * i] = pack2(dp[4 * i] * scale, dp[4 * i + 1] * scale);
            sa_[2 * i + 1] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
          }
          if (is_v4_tile) {
            if (!db_written) sdb_st32_v4_ptx(v4b, dp);
            else             sdb_rmw32_v4_ptx(v4b, dp);
          } else {
            if (!db_written) sdb_st32_ptx(dbb, db_o00, db_o01, db_o10, db_o11, dp);
            else             sdb_rmw32_bat4_ptx(dbb, db_o00, db_o01, db_o10, db_o11, dp);
          }
          db_written = true;
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                    sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]);
          }
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t ap[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
            uint32_t as[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
            if (r == 0) {
              mma_rs_n32<1>(dv[0], ap, desc_mn64(sD(ds, 0) + kk * 1024, QT), 1u);
              mma_rs_n32<1>(dk[0], as, desc_mn64(sQ(ds, 0) + kk * 1024, QT), 1u);
            } else {
              mma_rs_n32<1>(dv[1], ap, desc_mn64(sD(ds, 1) + kk * 1024, QT), 1u);
              mma_rs_n32<1>(dk[1], as, desc_mn64(sQ(ds, 1) + kk * 1024, QT), 1u);
            }
          }
          wg_commit();
          fence_proxy_async();
          named_sync(1 + w, 128);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(r, w) + kk * 1024, QT), kk ? 1u : 0u);
          }
          wg_commit();
          wg_wait<0>();
          if (r == 0) st_f32_16(sDQ_r0(w), T, dq_cur);
        }
        fence_proxy_async();
        named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&dbmap, dbb, kt * 64, qt * BQ, h);
          if (two_k) reduce_add_3d(&dbmap, dbb + 8192, kt * 64 + 32, qt * BQ, h);
          bulk_commit();
        }
        if (ds) db_in1 = true; else db_in0 = true;
      } else {
        if (rl0) st_f32_16(sDQ_r0(w), T, dq_cur);
      }
      const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
      const bool qv0 = (q0 < leff) && !(q0 >= hole_lo && q0 < hole_hi);
      const bool qv1 = (q1 < leff) && !(q1 >= hole_lo && q1 < hole_hi);
      if (w == 0 && rl1) st_f32_16(sDQ_w0r1(), T, dq_cur);
      __syncthreads();
      if (w == 0 && rl0) {
        mg_f32_2src(sDQ_r0(0), sDQ_r0(1), sDQ_bf16(ds, 0), T, st_r, st_c8, qv0, qv1);
      } else if (w == 1 && rl1) {
        mg_f32_16(sDQ_w0r1(), sDQ_bf16(ds, 1), T, st_r, st_c8, dq_cur, qv0, qv1);
      }
      fence_proxy_async();
      named_sync(1 + w, 128);
      if (T == 0) {
        if (w == 0 && rl0) {
          reduce_add_3d(&dqmap, sDQ_bf16(ds, 0), h * D, qt * BQ, g * KR);
          bulk_commit();
        } else if (w == 1 && rl1) {
          reduce_add_3d(&dqmap, sDQ_bf16(ds, 1), h * D, qt * BQ, g * KR + 1);
          bulk_commit();
        }
      }
      if ((w == 0 && rl0) || (w == 1 && rl1)) { if (ds) dq_in1 = true; else dq_in0 = true; }
      __syncthreads();
    }
    if (has_k) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int n = g * KR + r;
        if (n >= leff) continue;
        const bool rl = r ? rl1 : rl0;
        const int k0 = kt * 64 + k_base_t;
        const long rbase = static_cast<long>(n) * L + k0;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kc = k0 + 8 * hf;
          if (kc >= leff) continue;
          const bool kl = rl && (hf ? ko1 : ko0);
          uint32_t ink[4], inv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            ink[i] = kl ? pack2(dk[r][4 * i + 2 * hf], dk[r][4 * i + 2 * hf + 1]) : 0u;
            inv[i] = kl ? pack2(dv[r][4 * i + 2 * hf], dv[r][4 * i + 2 * hf + 1]) : 0u;
          }
          const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
          *reinterpret_cast<uint4*>(DK + off) = quad_transpose_m(ink, lane);
          *reinterpret_cast<uint4*>(DV + off) = quad_transpose_m(inv, lane);
        }
      }
    }
    if ((db_in0 || db_in1 || dq_in0 || dq_in1) && T == 0) bulk_wait_read<0>();
    db_in0 = db_in1 = dq_in0 = dq_in1 = false;
    __syncthreads();
  }
  if ((db_in0 || db_in1 || dq_in0 || dq_in1) && T == 0) bulk_wait_read<0>();
  // Zero trailing DK/DV rows n in [leff, L) and cols k in [leff, L) across all kt/h
  // that were not visited by the edge tasks above.
  const int leff_z = s_ctx[15];
  if (leff_z < L) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    const int n_dead_rows = L - leff_z;
    const long row_u4 = static_cast<long>(n_dead_rows) * L * (C / 8);
    for (long idx = static_cast<long>(blockIdx.x) * blockDim.x + tid; idx < row_u4;
         idx += static_cast<long>(gridDim.x) * blockDim.x) {
      reinterpret_cast<uint4*>(DK + static_cast<long>(leff_z) * L * C)[idx] = z;
      reinterpret_cast<uint4*>(DV + static_cast<long>(leff_z) * L * C)[idx] = z;
    }
    const int n_dead_cols = L - leff_z;
    const long col_u4 = static_cast<long>(leff_z) * n_dead_cols * (C / 8);
    const int row_stride_u4 = n_dead_cols * (C / 8);
    for (long idx = static_cast<long>(blockIdx.x) * blockDim.x + tid; idx < col_u4;
         idx += static_cast<long>(gridDim.x) * blockDim.x) {
      const int n = static_cast<int>(idx / row_stride_u4);
      const int rem = static_cast<int>(idx - static_cast<long>(n) * row_stride_u4);
      const int kc = leff_z + (rem / (C / 8));
      const int c8 = rem & (C / 8 - 1);
      const long off = (static_cast<long>(n) * L + kc) * C + c8 * 8;
      *reinterpret_cast<uint4*>(DK + off) = z;
      *reinterpret_cast<uint4*>(DV + off) = z;
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// 4. In-place canonical unpack of full packed FP32 dB tiles (qt < qt_full, kt < kt_full)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4) unpack_dbias_v4_guarded(
    float* __restrict__ DB, int L, int db_ld, int max_kt,
    const uint32_t* __restrict__ g_info) {
  if (__ldg(g_info + 0) != 0u) return;
  const int leff = static_cast<int>(__ldg(g_info + 1));
  const int qt_full = static_cast<int>(__ldg(g_info + 2));
  const int kt_full = static_cast<int>(__ldg(g_info + 3));
  const int hole_lo = static_cast<int>(__ldg(g_info + 4));
  const int hole_hi = static_cast<int>(__ldg(g_info + 5));
  if (leff < 128 || leff > L || qt_full * 64 > L || kt_full * 64 > L || kt_full > max_kt) return;
  if (hole_lo < 0 || hole_lo > hole_hi || hole_hi > leff) return;
  const int tk = blockIdx.x, h = blockIdx.y;
  const int kt = tk % max_kt, qt = tk / max_kt;
  if (qt >= qt_full || kt >= kt_full) return;
  if (hole_lo < hole_hi) {
    const int kg_full = kt_full >> 1;
    const int h_kg_lo = min(hole_lo >> 7, kg_full);
    const int h_kg_hi = min((hole_hi + 127) >> 7, kg_full);
    if (kt >= (h_kg_lo << 1) && kt < (h_kg_hi << 1)) return;
  }

  __shared__ float s_tile[64][65];
  const int T = threadIdx.x;
  const int r0 = T >> 3, c0 = (T & 7) * 4;
  float* base = DB + (static_cast<long>(h) * L + qt * 64) * db_ld + kt * 64;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int half = i >> 2, r = r0 + 16 * (i & 3);
    const float4 v = *reinterpret_cast<const float4*>(base + static_cast<long>(r) * db_ld + half * 32 + c0);
    const int k_base = 16 * (T >> 5) + ((T >> 2) & 7);
    const int q_base = 8 * i + 2 * (T & 3);
    s_tile[q_base + 0][k_base + 0] = v.x;
    s_tile[q_base + 1][k_base + 0] = v.y;
    s_tile[q_base + 0][k_base + 8] = v.z;
    s_tile[q_base + 1][k_base + 8] = v.w;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int half = i >> 2, r = r0 + 16 * (i & 3);
    const float4 out = make_float4(
        s_tile[r][half * 32 + c0 + 0], s_tile[r][half * 32 + c0 + 1],
        s_tile[r][half * 32 + c0 + 2], s_tile[r][half * 32 + c0 + 3]);
    *reinterpret_cast<float4*>(base + static_cast<long>(r) * db_ld + half * 32 + c0) = out;
  }
}

// ---------------------------------------------------------------------------
// 5. Guarded exact fallback using the canonical register-clean fa3_b2_kr2_bk128_kernel
//    body (0 B stack, 0 B spills, 0 C7520, 1.00x speed; fires ONLY when g_info[0] != 0u
//    — live nonfinite or >= 2 internal mask gaps).
// ---------------------------------------------------------------------------
template <int QT_TAIL, bool HAS_DEAD>
__global__ void __launch_bounds__(256, 1) kr2_nf_fallback_guarded(
    int L, int lse_ld, int kg_total, int qt_full, int rem_q, int ntasks,
    float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,
    const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,
    const __grid_constant__ CUtensorMap dbmap,
    const __grid_constant__ CUtensorMap dqmap,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK,
    const uint32_t* __restrict__ g_info,
    bf* __restrict__ DK,
    bf* __restrict__ DV) {
  if (__ldg(g_info + 0) == 0u) return;
  using namespace fa3_b2_k2;
  constexpr bool HAS_TAIL = (QT_TAIL > 0);
  const int qt_total = qt_full + (HAS_TAIL ? 1 : 0);

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  auto sK  = [&](int r, int w) { return sBase + OFF_KV + (r * 2 + w) * 2 * QT; };
  auto sV  = [&](int r, int w) { return sK(r, w) + QT; };
  auto sDB = [&](int w, int d) { return sBase + OFF_DB + (w * 2 + d) * DB; };
  auto sB  = [&](int w, int d) { return sBase + OFF_B  + (w * 2 + d) * BT; };
  auto sDS = [&](int w)        { return sBase + OFF_DS + w * BT; };
  auto sDQ = [&](int d, int r) { return sBase + OFF_DQ + (d * KR + r) * QT; };
  auto sQ  = [&](int s, int r) { return sBase + OFF_QDO + s * QDO_STG + r * (2 * QT + 512); };
  auto sD  = [&](int s, int r) { return sQ(s, r) + QT; };
  auto sL  = [&](int s, int r) { return sQ(s, r) + 2 * QT; };
  auto sDl = [&](int s, int r) { return sL(s, r) + 256; };
  const uint32_t bar0 = sBase + OFF_BAR;
  const uint32_t kvf = bar0;
  auto qdf = [&](int s) { return bar0 + 8u * (1 + s); };
  auto bfb = [&](int w, int d) { return bar0 + 8u * (3 + w * 2 + d); };
  uint32_t* s_m = HAS_DEAD ? reinterpret_cast<uint32_t*>(raw + (OFF_BAR + 256u)) : nullptr;

  const int tid = threadIdx.x, w = tid >> 7, T = tid & 127;
  const int wi = T >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const int st_r = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), st_c8 = lane >> 4;
  const int k_base_t = 16 * wi + g8;
  uint32_t db_o00, db_o01, db_o10, db_o11;
  sdb_offsets(k_base_t, t4, db_o00, db_o01, db_o10, db_o11);

  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    for (int i = 0; i < 7; ++i) bar_init(bars + i, 1);
    bar_init_fence();
  }
  if constexpr (HAS_DEAD) init_mask_bits(s_m, L, MASK, tid);
  __syncthreads();
  const bool has_dead = HAS_DEAD && (s_m[kMaskWords] != 0u);

  int kv_ph = 0, q_ph0 = 0, q_ph1 = 0, b_ph0 = 0, b_ph1 = 0;
  bool db_in0 = false, db_in1 = false, dq_in0 = false, dq_in1 = false;

  auto fire_qd = [&](int g, int h, int qt, int s) {
    if (tid == 0) {
      const int qlen = min(BQ, L - qt * BQ);
      const uint32_t lb = static_cast<uint32_t>(((qlen + 3) & ~3) * 4);
      expect_tx(qdf(s), static_cast<uint32_t>(KR * (2 * QT + 2 * lb)));
      for (int r = 0; r < KR; ++r) {
        const int n = min(g * KR + r, L - 1);
        load_3d(&qmap, sQ(s, r), qdf(s), h * D, qt * BQ, n);
        load_3d(&dmap, sD(s, r), qdf(s), h * D, qt * BQ, n);
        const long li = (static_cast<long>(n) * NH + h) * lse_ld + qt * BQ;
        load_1d_bulk(sL(s, r), LSE + li, lb, qdf(s));
        load_1d_bulk(sDl(s, r), DELTA + li, lb, qdf(s));
      }
    }
  };
  auto fire_b = [&](int h, int kt, int qt, int d) {
    if (T == 0 && kt * 64 < L) {
      expect_tx(bfb(w, d), BT);
      load_3d(&bmap, sB(w, d), bfb(w, d), kt * 64, qt * BQ, h);
    }
  };

  for (int t = static_cast<int>(blockIdx.x); t < ntasks; t += static_cast<int>(gridDim.x)) {
    const int kg = t % kg_total, rr = t / kg_total, h = rr % NH, g = rr / NH;
    const int kt = kg * 2 + w;
    const bool has_k = (kt * 64 < L);
    const int kv_valid = has_k ? min(64, L - kt * 64) : 0;
    const int two_k = (kv_valid > 32) ? 1 : 0;
    const bool rl0 = HAS_DEAD ? (!has_dead || mask_bit(s_m, g * KR)) : true;
    const bool rl1 = (g * KR + 1 < L) && (!HAS_DEAD || !has_dead || mask_bit(s_m, g * KR + 1));
    const bool ko0 = (k_base_t < kv_valid) && (!HAS_DEAD || !has_dead || mask_bit(s_m, kt * 64 + k_base_t));
    const bool ko1 = (k_base_t + 8 < kv_valid) && (!HAS_DEAD || !has_dead || mask_bit(s_m, kt * 64 + k_base_t + 8));

    if constexpr (HAS_DEAD) {
      if (__builtin_expect(!rl0 && !rl1, 0)) {
        if (has_k) {
          for (int r = 0; r < KR; ++r) {
            const int n = g * KR + r;
            if (n >= L) continue;
            const int k0 = kt * 64 + k_base_t;
            const long rbase = static_cast<long>(n) * L + k0;
            for (int hf = 0; hf < 2; ++hf) {
              if (k0 + 8 * hf >= L) continue;
              const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
              *reinterpret_cast<uint4*>(DK + off) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(DV + off) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        continue;
      }
    }

    if (tid == 0) {
      expect_tx(kvf, KV_ALL);
      for (int r = 0; r < KR; ++r) {
        const int n = min(g * KR + r, L - 1);
        for (int ww = 0; ww < 2; ++ww) {
          const int kk = min(kg * 2 + ww, (L - 1) / 64);
          load_3d(&kmap, sK(r, ww), kvf, h * D, kk * 64, n);
          load_3d(&vmap, sV(r, ww), kvf, h * D, kk * 64, n);
        }
      }
    }
    fire_qd(g, h, 0, 0);
    fire_b(h, kt, 0, 0);
    wait(kvf, kv_ph); kv_ph ^= 1;
    if constexpr (HAS_DEAD) {
      if (__builtin_expect(has_dead && has_k, 0)) {
        const uint32_t m0 = s_m[2 * kt], m1 = s_m[2 * kt + 1];
        if (!rl0 || !rl1 || (m0 & m1) != 0xFFFFFFFFu) {
          for (int r = 0; r < KR; ++r) {
            const bool rl = r ? rl1 : rl0;
            sanitize_tile64(raw + (sK(r, w) - sBase), rl ? m0 : 0u, rl ? m1 : 0u, T);
            sanitize_tile64(raw + (sV(r, w) - sBase), rl ? m0 : 0u, rl ? m1 : 0u, T);
          }
          fence_proxy_async();
          named_sync(1 + w, 128);
        }
      }
    }

    float dk[2][16] = {}, dv[2][16] = {};

    for (int qt = 0; qt < qt_full; ++qt) {
      const int ds = qt & 1, nds = ds ^ 1;
      wait(qdf(ds), ds ? q_ph1 : q_ph0);
      if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
      if (has_k) {
        wait(bfb(w, ds), ds ? b_ph1 : b_ph0);
        if (ds) b_ph1 ^= 1; else b_ph0 ^= 1;
      }
      if constexpr (HAS_DEAD) {
        const uint32_t qm0 = s_m[2 * qt], qm1 = s_m[2 * qt + 1];
        if (__builtin_expect(has_dead && (!rl0 || !rl1 || (qm0 & qm1) != 0xFFFFFFFFu), 0)) {
          const bool rl = w ? rl1 : rl0;
          sanitize_tile64(raw + (sQ(ds, w) - sBase), rl ? qm0 : 0u, rl ? qm1 : 0u, T);
          sanitize_tile64(raw + (sD(ds, w) - sBase), rl ? qm0 : 0u, rl ? qm1 : 0u, T);
          if (T < 64) {
            float* slp = reinterpret_cast<float*>(raw + (sL(ds, w) - sBase));
            float* sdp = reinterpret_cast<float*>(raw + (sDl(ds, w) - sBase));
            const bool qok = rl && ((((T < 32 ? qm0 : qm1) >> (T & 31)) & 1u) != 0u);
            if (!qok) { slp[T] = __int_as_float(rl ? 0x7f7fffff : 0x7f800000); sdp[T] = 0.f; }
          }
          if (has_k) zero_dead_b_rows(raw, sB(w, ds) - sBase, qm0, qm1, T);
          fence_proxy_async();
          __syncthreads();
        }
      }
      if (qt + 1 < qt_total) { fire_qd(g, h, qt + 1, nds); fire_b(h, kt, qt + 1, nds); }
      if ((ds ? db_in1 : db_in0) && T == 0) bulk_wait_read<0>();
      if ((ds ? dq_in1 : dq_in0) && tid == 0) bulk_wait_read<0>();
      named_sync(1 + w, 128);

      const uint32_t bt = sB(w, ds), dbb = sDB(w, ds), dsw = sDS(w);
      float dq_out[2][16];
      if (has_k) {
        float st0[32], dp0[32], st1[32], dp1[32], b_reg[32];
#pragma unroll
        for (int i2 = 0; i2 < 4; ++i2) {
          const int qr = 16 * i2 + tq; uint32_t r4[4];
          ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
          const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
          b_reg[8 * i2 + 0] = a0.x; b_reg[8 * i2 + 1] = a0.y; b_reg[8 * i2 + 2] = a1.x; b_reg[8 * i2 + 3] = a1.y;
          b_reg[8 * i2 + 4] = a2.x; b_reg[8 * i2 + 5] = a2.y; b_reg[8 * i2 + 6] = a3.x; b_reg[8 * i2 + 7] = a3.y;
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) st0[i] = b_reg[i];
        wg_fence();
        mma_ss_n64<0, 0>(st0, desc_k64(sK(0, w)), desc_k64(sQ(ds, 0)), 1u);
        mma_ss_n64<0, 0>(st0, desc_k64(sK(0, w) + 32), desc_k64(sQ(ds, 0) + 32), 1u);
        mma_ss_n64<0, 0>(dp0, desc_k64(sV(0, w)), desc_k64(sD(ds, 0)), 0u);
        mma_ss_n64<0, 0>(dp0, desc_k64(sV(0, w) + 32), desc_k64(sD(ds, 0) + 32), 1u);
        wg_commit();
#pragma unroll
        for (int i = 0; i < 32; ++i) st1[i] = b_reg[i];
        wg_fence();
        mma_ss_n64<0, 0>(st1, desc_k64(sK(1, w)), desc_k64(sQ(ds, 1)), 1u);
        mma_ss_n64<0, 0>(st1, desc_k64(sK(1, w) + 32), desc_k64(sQ(ds, 1) + 32), 1u);
        mma_ss_n64<0, 0>(dp1, desc_k64(sV(1, w)), desc_k64(sD(ds, 1)), 0u);
        mma_ss_n64<0, 0>(dp1, desc_k64(sV(1, w) + 32), desc_k64(sD(ds, 1) + 32), 1u);
        wg_commit();
        const bool bad0 = row_has_nonfin_u64(sL(ds, 0), sDl(ds, 0), lane);
        const bool bad1 = row_has_nonfin_u64(sL(ds, 1), sDl(ds, 1), lane);
        wg_wait<1>();

        uint32_t pa0[16], sa0[16];
        if (__builtin_expect(!bad0, 1)) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 0) + c0 * 4), dl = lds64f(sDl(ds, 0) + c0 * 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = (e & 2) ? ko1 : ko0;
              const float pr = ok ? ex2f(fmaf(st0[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st0[4 * i + e] = pr;
              dp0[4 * i + e] = (pr != 0.f) ? (pr * (dp0[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 0) + c0 * 4), dl = lds64f(sDl(ds, 0) + c0 * 4);
            const bool lf0 = isfin_fast(ls.x), lf1 = isfin_fast(ls.y);
            const bool df0 = isfin_fast(dl.x), df1 = isfin_fast(dl.y);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = ((e & 2) ? ko1 : ko0) && ((e & 1) ? lf1 : lf0);
              const bool ds_ok = ok && ((e & 1) ? df1 : df0);
              const float pr = ok ? ex2f(fmaf(st0[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st0[4 * i + e] = pr;
              dp0[4 * i + e] = (ds_ok && pr != 0.f) ? (pr * (dp0[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
        }
        sdb_st32_ptx(dbb, db_o00, db_o01, db_o10, db_o11, dp0);
#pragma unroll
        for (int i = 0; i < 16; ++i) { pa0[i] = pack2(st0[2 * i], st0[2 * i + 1]); sa0[i] = pack2(dp0[2 * i] * scale, dp0[2 * i + 1] * scale); }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4), sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t ap[4] = {pa0[4 * kk], pa0[4 * kk + 1], pa0[4 * kk + 2], pa0[4 * kk + 3]};
          uint32_t as[4] = {sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]};
          mma_rs_n32<1>(dv[0], ap, desc_mn64(sD(ds, 0) + kk * 1024, QT), 1u);
          mma_rs_n32<1>(dk[0], as, desc_mn64(sQ(ds, 0) + kk * 1024, QT), 1u);
        }
        wg_commit(); fence_proxy_async(); named_sync(1 + w, 128); wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_ss_n32<1, 1>(dq_out[0], desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(0, w) + kk * 1024, QT), kk ? 1u : 0u);
        wg_commit(); wg_wait<2>();

        uint32_t pa1[16], sa1[16];
        if (__builtin_expect(!bad1, 1)) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 1) + c0 * 4), dl = lds64f(sDl(ds, 1) + c0 * 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = (e & 2) ? ko1 : ko0;
              const float pr = ok ? ex2f(fmaf(st1[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st1[4 * i + e] = pr;
              dp1[4 * i + e] = (pr != 0.f) ? (pr * (dp1[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 1) + c0 * 4), dl = lds64f(sDl(ds, 1) + c0 * 4);
            const bool lf0 = isfin_fast(ls.x), lf1 = isfin_fast(ls.y);
            const bool df0 = isfin_fast(dl.x), df1 = isfin_fast(dl.y);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = ((e & 2) ? ko1 : ko0) && ((e & 1) ? lf1 : lf0);
              const bool ds_ok = ok && ((e & 1) ? df1 : df0);
              const float pr = ok ? ex2f(fmaf(st1[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st1[4 * i + e] = pr;
              dp1[4 * i + e] = (ds_ok && pr != 0.f) ? (pr * (dp1[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
        }
        if (__builtin_expect(rl1, 1)) {
          sdb_rmw32_bat4_ptx(dbb, db_o00, db_o01, db_o10, db_o11, dp1);
        }
        fence_proxy_async(); named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&dbmap, dbb, kt * 64, qt * BQ, h);
          if (two_k) reduce_add_3d(&dbmap, dbb + 8192, kt * 64 + 32, qt * BQ, h);
          bulk_commit();
        }
        if (ds) db_in1 = true; else db_in0 = true;
#pragma unroll
        for (int i = 0; i < 16; ++i) { pa1[i] = pack2(st1[2 * i], st1[2 * i + 1]); sa1[i] = pack2(dp1[2 * i] * scale, dp1[2 * i + 1] * scale); }
        wg_wait<0>();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4), sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t ap[4] = {pa1[4 * kk], pa1[4 * kk + 1], pa1[4 * kk + 2], pa1[4 * kk + 3]};
          uint32_t as[4] = {sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]};
          mma_rs_n32<1>(dv[1], ap, desc_mn64(sD(ds, 1) + kk * 1024, QT), 1u);
          mma_rs_n32<1>(dk[1], as, desc_mn64(sQ(ds, 1) + kk * 1024, QT), 1u);
        }
        wg_commit(); fence_proxy_async(); named_sync(1 + w, 128); wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_ss_n32<1, 1>(dq_out[1], desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(1, w) + kk * 1024, QT), kk ? 1u : 0u);
        wg_commit(); wg_wait<0>();
      } else {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int i = 0; i < 16; ++i) dq_out[r][i] = 0.f;
      }

      if (w == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int i2 = 0; i2 < 2; ++i2)
            stsm_x4(sw64_off(sDQ(ds, r), st_r, 2 * i2 + st_c8),
                    pack2(dq_out[r][8 * i2 + 0], dq_out[r][8 * i2 + 1]),
                    pack2(dq_out[r][8 * i2 + 2], dq_out[r][8 * i2 + 3]),
                    pack2(dq_out[r][8 * i2 + 4], dq_out[r][8 * i2 + 5]),
                    pack2(dq_out[r][8 * i2 + 6], dq_out[r][8 * i2 + 7]));
      }
      __syncthreads();
      if (w == 1 && has_k) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int i2 = 0; i2 < 2; ++i2) {
            uint32_t old[4]; ldsm_x4(sw64_off(sDQ(ds, r), st_r, 2 * i2 + st_c8), old);
            const float2 a0 = bf2f(old[0]), a1 = bf2f(old[1]), a2 = bf2f(old[2]), a3 = bf2f(old[3]);
            stsm_x4(sw64_off(sDQ(ds, r), st_r, 2 * i2 + st_c8),
                    pack2(a0.x + dq_out[r][8 * i2 + 0], a0.y + dq_out[r][8 * i2 + 1]),
                    pack2(a1.x + dq_out[r][8 * i2 + 2], a1.y + dq_out[r][8 * i2 + 3]),
                    pack2(a2.x + dq_out[r][8 * i2 + 4], a2.y + dq_out[r][8 * i2 + 5]),
                    pack2(a3.x + dq_out[r][8 * i2 + 6], a3.y + dq_out[r][8 * i2 + 7]));
          }
      }
      fence_proxy_async(); __syncthreads();
      if (tid == 0) {
        if (rl0) reduce_add_3d(&dqmap, sDQ(ds, 0), h * D, qt * BQ, g * KR);
        if (rl1) reduce_add_3d(&dqmap, sDQ(ds, 1), h * D, qt * BQ, g * KR + 1);
        bulk_commit();
      }
      if (ds) dq_in1 = true; else dq_in0 = true;
    }

    // Single trailing Q tile: QT_TAIL in {8, 16, 64}.
    if constexpr (HAS_TAIL) {
      const int qt = qt_full, ds = qt & 1, q_valid = rem_q;
      wait(qdf(ds), ds ? q_ph1 : q_ph0);
      if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
      if (has_k) {
        wait(bfb(w, ds), ds ? b_ph1 : b_ph0);
        if (ds) b_ph1 ^= 1; else b_ph0 ^= 1;
      }
      const uint32_t qm0 = HAS_DEAD ? s_m[2 * qt] : 0xFFFFFFFFu;
      const uint32_t qm1 = HAS_DEAD ? s_m[2 * qt + 1] : 0xFFFFFFFFu;
      if constexpr (HAS_DEAD) {
        if (__builtin_expect(has_dead && (!rl0 || !rl1 || (qm0 & qm1) != 0xFFFFFFFFu), 0)) {
          const bool rl = w ? rl1 : rl0;
          sanitize_tile64(raw + (sQ(ds, w) - sBase), rl ? qm0 : 0u, rl ? qm1 : 0u, T);
          sanitize_tile64(raw + (sD(ds, w) - sBase), rl ? qm0 : 0u, rl ? qm1 : 0u, T);
          if (T < 64) {
            float* slp = reinterpret_cast<float*>(raw + (sL(ds, w) - sBase));
            float* sdp = reinterpret_cast<float*>(raw + (sDl(ds, w) - sBase));
            const bool qok = rl && ((((T < 32 ? qm0 : qm1) >> (T & 31)) & 1u) != 0u);
            if (!qok) { slp[T] = __int_as_float(rl ? 0x7f7fffff : 0x7f800000); sdp[T] = 0.f; }
          }
          if (has_k) zero_dead_b_rows(raw, sB(w, ds) - sBase, qm0, qm1, T);
          fence_proxy_async();
          __syncthreads();
        }
      }
      if ((ds ? db_in1 : db_in0) && T == 0) bulk_wait_read<0>();
      if ((ds ? dq_in1 : dq_in0) && tid == 0) bulk_wait_read<0>();
      named_sync(1 + w, 128);
      float dq_out[2][16] = {};
      if (has_k) {
        constexpr int NT = QT_TAIL, NE = NT / 2, NI2 = (NT + 15) / 16;
        constexpr int NKK = (NT == 64) ? 4 : 1;
        const uint32_t bt = sB(w, ds), bt_pa = sB(w, ds ^ 1), dbb = sDB(w, ds), dsw = sDS(w);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const bool rl = r ? rl1 : rl0;
          float st_[NE], dp[NE];
#pragma unroll
          for (int i2 = 0; i2 < NI2; ++i2) {
            const int qr = 16 * i2 + tq; uint32_t r4[4];
            ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
            const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
            st_[8 * i2] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
            if constexpr (NT > 8) {
              st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
            }
          }
          wg_fence();
          if constexpr (NT == 8) {
            mma_ss_n8<0, 0>(st_, desc_k64(sK(r, w)), desc_k64(sQ(ds, r)), 1u);
            mma_ss_n8<0, 0>(st_, desc_k64(sK(r, w) + 32), desc_k64(sQ(ds, r) + 32), 1u);
            mma_ss_n8<0, 0>(dp, desc_k64(sV(r, w)), desc_k64(sD(ds, r)), 0u);
            mma_ss_n8<0, 0>(dp, desc_k64(sV(r, w) + 32), desc_k64(sD(ds, r) + 32), 1u);
          } else if constexpr (NT == 16) {
            mma_ss_n16<0, 0>(st_, desc_k64(sK(r, w)), desc_k64(sQ(ds, r)), 1u);
            mma_ss_n16<0, 0>(st_, desc_k64(sK(r, w) + 32), desc_k64(sQ(ds, r) + 32), 1u);
            mma_ss_n16<0, 0>(dp, desc_k64(sV(r, w)), desc_k64(sD(ds, r)), 0u);
            mma_ss_n16<0, 0>(dp, desc_k64(sV(r, w) + 32), desc_k64(sD(ds, r) + 32), 1u);
          } else {
            mma_ss_n64<0, 0>(st_, desc_k64(sK(r, w)), desc_k64(sQ(ds, r)), 1u);
            mma_ss_n64<0, 0>(st_, desc_k64(sK(r, w) + 32), desc_k64(sQ(ds, r) + 32), 1u);
            mma_ss_n64<0, 0>(dp, desc_k64(sV(r, w)), desc_k64(sD(ds, r)), 0u);
            mma_ss_n64<0, 0>(dp, desc_k64(sV(r, w) + 32), desc_k64(sD(ds, r) + 32), 1u);
          }
          wg_commit(); wg_wait<0>();
#pragma unroll
          for (int kk = 0; kk < NKK; ++kk) {
            uint32_t pa4[4] = {}, sa4[4] = {};
            const int jlim = (NT == 8) ? 1 : 2;
#pragma unroll
            for (int j = 0; j < jlim; ++j) {
              const int i = 2 * kk + j, c0 = 8 * i + 2 * t4;
              const float2 ls = (c0 < q_valid) ? lds64f(sL(ds, r) + c0 * 4) : make_float2(0.f, 0.f);
              const float2 dl = (c0 < q_valid) ? lds64f(sDl(ds, r) + c0 * 4) : make_float2(0.f, 0.f);
              const uint32_t qmw = (i < 4) ? qm0 : qm1;
              const bool b0 = rl && (c0 < q_valid) && (!HAS_DEAD || (((qmw >> (c0 & 31)) & 1u) != 0u)) && isfin_fast(ls.x);
              const bool b1 = rl && (c0 + 1 < q_valid) && (!HAS_DEAD || (((qmw >> ((c0 + 1) & 31)) & 1u) != 0u)) && isfin_fast(ls.y);
              const bool df0 = isfin_fast(dl.x), df1 = isfin_fast(dl.y);
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const bool ok = ((e & 2) ? ko1 : ko0) && ((e & 1) ? b1 : b0);
                const bool ds_ok = ok && ((e & 1) ? df1 : df0);
                const float pr = ok ? ex2f(fmaf(st_[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
                st_[4 * i + e] = pr;
                dp[4 * i + e] = (ds_ok && pr != 0.f) ? (pr * (dp[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
              }
              {
                const int ib = i * 1024;
                const uint32_t p00 = dbb + db_o00 + ib, p01 = dbb + db_o01 + ib;
                const uint32_t p10 = dbb + db_o10 + ib, p11 = dbb + db_o11 + ib;
                const float x00 = r ? ld_s_f32_ptx(p00) : 0.f;
                const float x01 = r ? ld_s_f32_ptx(p01) : 0.f;
                const float x10 = r ? ld_s_f32_ptx(p10) : 0.f;
                const float x11 = r ? ld_s_f32_ptx(p11) : 0.f;
                st_s_f32_ptx(p00, x00 + dp[4 * i + 0]);
                st_s_f32_ptx(p01, x01 + dp[4 * i + 1]);
                st_s_f32_ptx(p10, x10 + dp[4 * i + 2]);
                st_s_f32_ptx(p11, x11 + dp[4 * i + 3]);
              }
              pa4[2 * j + 0] = pack2(st_[4 * i + 0], st_[4 * i + 1]);
              pa4[2 * j + 1] = pack2(st_[4 * i + 2], st_[4 * i + 3]);
              sa4[2 * j + 0] = pack2(dp[4 * i + 0] * scale, dp[4 * i + 1] * scale);
              sa4[2 * j + 1] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
            }
            const uint32_t sm_off = st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4);
            stsm_x4(bt_pa + sm_off, pa4[0], pa4[1], pa4[2], pa4[3]);
            stsm_x4(dsw + sm_off, sa4[0], sa4[1], sa4[2], sa4[3]);
          }
          fence_proxy_async(); named_sync(1 + w, 128);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < NKK; ++kk) {
            mma_ss_n32<0, 1>(dv[r], desc_k128(bt_pa + kk * 32), desc_mn64(sD(ds, r) + kk * 1024, QT), 1u);
            mma_ss_n32<0, 1>(dk[r], desc_k128(dsw + kk * 32), desc_mn64(sQ(ds, r) + kk * 1024, QT), 1u);
          }
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            mma_ss_n32<1, 1>(dq_out[r], desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(r, w) + kk * 1024, QT), kk ? 1u : 0u);
          wg_commit(); wg_wait<0>();
        }
        fence_proxy_async(); named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&dbmap, dbb, kt * 64, qt * BQ, h);
          if (two_k) reduce_add_3d(&dbmap, dbb + 8192, kt * 64 + 32, qt * BQ, h);
          bulk_commit();
        }
        if (ds) db_in1 = true; else db_in0 = true;
      }
      if (w == 0) {
        const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
        const bool qv0 = (q0 < L), qv1 = (q1 < L);
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int i2 = 0; i2 < 2; ++i2)
            stsm_x4(sw64_off(sDQ(ds, r), st_r, 2 * i2 + st_c8),
                    qv0 ? pack2(dq_out[r][8 * i2], dq_out[r][8 * i2 + 1]) : 0u,
                    qv1 ? pack2(dq_out[r][8 * i2 + 2], dq_out[r][8 * i2 + 3]) : 0u,
                    qv0 ? pack2(dq_out[r][8 * i2 + 4], dq_out[r][8 * i2 + 5]) : 0u,
                    qv1 ? pack2(dq_out[r][8 * i2 + 6], dq_out[r][8 * i2 + 7]) : 0u);
      }
      __syncthreads();
      if (w == 1 && has_k) {
        const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
        const bool qv0 = (q0 < L), qv1 = (q1 < L);
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int i2 = 0; i2 < 2; ++i2) {
            uint32_t old[4]; ldsm_x4(sw64_off(sDQ(ds, r), st_r, 2 * i2 + st_c8), old);
            const float2 a0 = bf2f(old[0]), a1 = bf2f(old[1]), a2 = bf2f(old[2]), a3 = bf2f(old[3]);
            stsm_x4(sw64_off(sDQ(ds, r), st_r, 2 * i2 + st_c8),
                    qv0 ? pack2(a0.x + dq_out[r][8 * i2], a0.y + dq_out[r][8 * i2 + 1]) : 0u,
                    qv1 ? pack2(a1.x + dq_out[r][8 * i2 + 2], a1.y + dq_out[r][8 * i2 + 3]) : 0u,
                    qv0 ? pack2(a2.x + dq_out[r][8 * i2 + 4], a2.y + dq_out[r][8 * i2 + 5]) : 0u,
                    qv1 ? pack2(a3.x + dq_out[r][8 * i2 + 6], a3.y + dq_out[r][8 * i2 + 7]) : 0u);
          }
      }
      fence_proxy_async(); __syncthreads();
      if (tid == 0) {
        if (rl0) reduce_add_3d(&dqmap, sDQ(ds, 0), h * D, qt * BQ, g * KR);
        if (rl1) reduce_add_3d(&dqmap, sDQ(ds, 1), h * D, qt * BQ, g * KR + 1);
        bulk_commit();
      }
      if (ds) dq_in1 = true; else dq_in0 = true;
    }

    if (has_k) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int n = g * KR + r;
        if (n >= L) continue;
        const bool rl = r ? rl1 : rl0;
        const int k0 = kt * 64 + k_base_t;
        const long rbase = static_cast<long>(n) * L + k0;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kc = k0 + 8 * hf;
          if (kc >= L) continue;
          const bool kl = rl && (hf ? ko1 : ko0);
          uint32_t ink[4], inv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            ink[i] = kl ? pack2(dk[r][4 * i + 2 * hf], dk[r][4 * i + 2 * hf + 1]) : 0u;
            inv[i] = kl ? pack2(dv[r][4 * i + 2 * hf], dv[r][4 * i + 2 * hf + 1]) : 0u;
          }
          const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
          *reinterpret_cast<uint4*>(DK + off) = quad_transpose_m(ink, lane);
          *reinterpret_cast<uint4*>(DV + off) = quad_transpose_m(inv, lane);
        }
      }
    }
    __syncthreads();
  }
  if ((db_in0 || db_in1 || dq_in0 || dq_in1) && T == 0) bulk_wait_read<0>();
  __syncthreads();
}

// ---------------------------------------------------------------------------
// 6. W16-1: Accelerated Hopper sm_90a TriAttn B2 Edge-K64 & Zero-Drain Edge Tail
//    - Keeps 0-spill kr2_dv4_fast_guarded<false>/<true> (0 C75xx, 1.10-1.11x on %128).
//    - kr2_dv4_edge_k64_guarded: 2-g BK=64 edge kernel when 0 < (leff & 127) <= 64
//      (w=0 -> g0=2*gp, w=1 -> g1=2*gp+1 sharing kt=kt_full & sB[2][8 KiB],
//       2x fewer edge CTAs, 2x less sB TMA, no cross-WG dQ merge, zero-drain tail).
//    - kr2_dv4_edge_v2_guarded: disjoint complement (excludes kg==kg_full when use_k64)
//      with zero-drain ping-pong qt==qt_full tail in use_fast_edge.
//    - Opt-out: TC2_TRUNK_SM90_TA_B2_TAIL_OPT=0 reverts cleanly to W14-1-HOTFIX kernels.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void stsm_dq_bf16(
    uint32_t dst_bf, int st_r, int st_c8, const float (&d)[16],
    bool qv0 = true, bool qv1 = true) {
  stsm_x4(sw64_off(dst_bf, st_r, st_c8),
          qv0 ? pack2(d[0], d[1]) : 0u,
          qv1 ? pack2(d[2], d[3]) : 0u,
          qv0 ? pack2(d[4], d[5]) : 0u,
          qv1 ? pack2(d[6], d[7]) : 0u);
  stsm_x4(sw64_off(dst_bf, st_r, 2 + st_c8),
          qv0 ? pack2(d[8],  d[9])  : 0u,
          qv1 ? pack2(d[10], d[11]) : 0u,
          qv0 ? pack2(d[12], d[13]) : 0u,
          qv1 ? pack2(d[14], d[15]) : 0u);
}

// ---------------------------------------------------------------------------
// 7. W16-1: 2-g BK=64 Edge Kernel (handles kt = kt_full0 when 0 < (leff & 127) <= 64)
//    w=0 -> g0 = 2*gp, w=1 -> g1 = 2*gp + 1 sharing kt = kt_full0 and sB[2][8 KiB].
//    213 KiB SMEM <= 227 KiB, zero cross-WG dQ merge, zero-drain qt_full tail.
//    Reads loop invariants from s_ctx and computes sdb_offsets locally -> 0 B spills!
// ---------------------------------------------------------------------------
namespace k2_e64 {
constexpr int KR = 2, BQ = 64, QT = 4096, BT = 8192, DB = 16384, KV_ALL = 32768;
constexpr int QDO_STG_W = KR * (2 * QT + 512);  // 17 KiB per WG per stage
constexpr int OFF_KV = 0;                       // 32 KiB: [w][r]{K,V}
constexpr int OFF_DB = OFF_KV + KV_ALL;         // 64 KiB: [w][bs]
constexpr int OFF_B = OFF_DB + 4 * DB;          // 16 KiB: [ds] SHARED across w=0,1!
constexpr int OFF_DS = OFF_B + 2 * BT;          // 16 KiB: [w]
constexpr int OFF_DQ = OFF_DS + 2 * BT;         // 16 KiB: [w][r] 1-stage BF16 (direct, no merge!)
constexpr int OFF_QDO = OFF_DQ + 4 * QT;        // 68 KiB: [ds][w][r]{Q,D,L,Dl}
constexpr int OFF_BAR = OFF_QDO + ((4 * QDO_STG_W + 1023) & ~1023);
constexpr int SMEM = OFF_BAR + 1024;            // 213 KiB <= 227 KiB
static_assert(SMEM <= kMaxSmem, "k2_e64 exceeds SMEM");
}  // namespace k2_e64

__global__ void __launch_bounds__(256, 1) kr2_dv4_edge_k64_guarded(
    int L, int lse_ld,
    float scl, float scale,
    const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap, const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap, const __grid_constant__ CUtensorMap dbmap,
    const __grid_constant__ CUtensorMap dqmap,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    const uint32_t* __restrict__ g_info,
    bf* __restrict__ DK, bf* __restrict__ DV) {
  if (__ldg(g_info + 0) != 0u) return;
  const int leff0 = static_cast<int>(__ldg(g_info + 1));
  if (leff0 < 128 || leff0 > L) return;
  const int qt_full0 = static_cast<int>(__ldg(g_info + 2));
  const int kt_full0 = static_cast<int>(__ldg(g_info + 3));
  const int rem_k0 = leff0 - (kt_full0 << 6);
  if (rem_k0 <= 0 || rem_k0 > 64) return;
  const int hlo0 = static_cast<int>(__ldg(g_info + 4));
  const int hhi0 = static_cast<int>(__ldg(g_info + 5));
  if (hlo0 < 0 || hlo0 > hhi0 || hhi0 > leff0) return;

  using namespace k2_e64;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  auto sK = [&](int w, int r) { return sBase + OFF_KV + (w * 2 + r) * 2 * QT; };
  auto sV = [&](int w, int r) { return sK(w, r) + QT; };
  auto sDB = [&](int w, int bs) { return sBase + OFF_DB + (w * 2 + bs) * DB; };
  auto sB = [&](int ds) { return sBase + OFF_B + ds * BT; };
  auto sDS = [&](int w) { return sBase + OFF_DS + w * BT; };
  auto sDQ = [&](int w, int r) { return sBase + OFF_DQ + (w * KR + r) * QT; };
  auto sQ = [&](int ds, int w, int r) {
    return sBase + OFF_QDO + (ds * 2 + w) * QDO_STG_W + r * (2 * QT + 512);
  };
  auto sD = [&](int ds, int w, int r) { return sQ(ds, w, r) + QT; };
  auto sL = [&](int ds, int w, int r) { return sQ(ds, w, r) + 2 * QT; };
  auto sDl = [&](int ds, int w, int r) { return sL(ds, w, r) + 256; };
  const uint32_t bar0 = sBase + OFF_BAR, kvf = bar0;
  auto qdf = [&](int s) { return bar0 + 8u * (1 + s); };
  auto bfb = [&](int s) { return bar0 + 8u * (3 + s); };
  int* s_ctx = reinterpret_cast<int*>(raw + OFF_BAR + 256);

  const int tid = threadIdx.x, w = tid >> 7, T = tid & 127;
  const int wi = T >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const int st_r = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), st_c8 = lane >> 4;
  const int k_base_t = 16 * wi + g8;

  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + OFF_BAR);
    for (int i = 0; i < 5; ++i) bar_init(bars + i, 1);
    bar_init_fence();
    const int g_e = (leff0 + 1) >> 1;
    const int n_gp = (g_e + 1) >> 1;
    const int qt_e = (leff0 + 63) >> 6;
    const bool hh = (hlo0 < hhi0);
    const int h_qt_lo = hh ? min(hlo0 >> 6, qt_full0) : qt_full0;
    const int h_qt_hi = hh ? min((hhi0 + 63) >> 6, qt_full0) : qt_full0;
    s_ctx[0] = n_gp * NH;
    s_ctx[1] = g_e;
    s_ctx[2] = kt_full0;
    s_ctx[3] = rem_k0;
    s_ctx[4] = qt_full0;
    s_ctx[5] = qt_e;
    s_ctx[6] = h_qt_lo;
    s_ctx[7] = h_qt_hi;
    s_ctx[8] = leff0;
    s_ctx[9] = hlo0;
    s_ctx[10] = hhi0;
    s_ctx[11] = leff0 - (qt_full0 << 6);
  }
  __syncthreads();

  int kv_ph = 0, q_ph0 = 0, q_ph1 = 0, b_ph0 = 0, b_ph1 = 0;

  auto fire_qd_e64 = [&](int gp, int h, int qt, int s) {
    if (tid == 0) {
      const int leff_l = s_ctx[8];
      const uint32_t lb = (qt == s_ctx[4])
                              ? static_cast<uint32_t>(((s_ctx[11] + 3) & ~3) * 4)
                              : 256u;
      expect_tx(qdf(s), static_cast<uint32_t>(2 * KR * (2 * QT + 2 * lb)));
      for (int ww = 0; ww < 2; ++ww) {
        const int gw = gp * 2 + ww;
        for (int r = 0; r < KR; ++r) {
          const int n = min(gw * KR + r, leff_l - 1);
          load_3d(&qmap, sQ(s, ww, r), qdf(s), h * D, qt * BQ, n);
          load_3d(&dmap, sD(s, ww, r), qdf(s), h * D, qt * BQ, n);
          const long li = (static_cast<long>(n) * NH + h) * lse_ld + qt * BQ;
          load_1d_bulk(sL(s, ww, r), LSE + li, lb, qdf(s));
          load_1d_bulk(sDl(s, ww, r), DELTA + li, lb, qdf(s));
        }
      }
    }
  };
  auto fire_b_e64 = [&](int h, int qt, int s) {
    if (tid == 0) {
      expect_tx(bfb(s), BT);
      load_3d(&bmap, sB(s), bfb(s), s_ctx[2] * 64, qt * BQ, h);
    }
  };

  for (int t = blockIdx.x; t < s_ctx[0]; t += gridDim.x) {
    const int h = t % NH;
    const int gp = t / NH;
    const int g = gp * 2 + w;
    bool rl0 = false, rl1 = false, ko0 = false, ko1 = false;
    {
      const int g_e = s_ctx[1];
      const int leff = s_ctx[8], hole_lo = s_ctx[9], hole_hi = s_ctx[10];
      const int kt = s_ctx[2], kv_valid = s_ctx[3];
      const int n0 = g * KR, n1 = n0 + 1;
      const bool g_ok = (g < g_e);
      rl0 = g_ok && (n0 < leff) && !(n0 >= hole_lo && n0 < hole_hi);
      rl1 = g_ok && (n1 < leff) && !(n1 >= hole_lo && n1 < hole_hi);
      const int g0 = gp * 2, g1 = g0 + 1;
      const bool any_live =
          ((g0 * KR < leff) && !(g0 * KR >= hole_lo && g0 * KR < hole_hi)) ||
          ((g0 * KR + 1 < leff) && !(g0 * KR + 1 >= hole_lo && g0 * KR + 1 < hole_hi)) ||
          ((g1 < g_e) && (((g1 * KR < leff) && !(g1 * KR >= hole_lo && g1 * KR < hole_hi)) ||
                          ((g1 * KR + 1 < leff) && !(g1 * KR + 1 >= hole_lo && g1 * KR + 1 < hole_hi))));

      const int k_abs0_i = kt * 64 + k_base_t;
      ko0 = (k_base_t < kv_valid) && !(k_abs0_i >= hole_lo && k_abs0_i < hole_hi);
      ko1 = (k_base_t + 8 < kv_valid) && !(k_abs0_i + 8 >= hole_lo && k_abs0_i + 8 < hole_hi);
      if (g_ok && !rl0 && !rl1) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int n = g * KR + r;
          if (n >= leff) continue;
          const long rbase = static_cast<long>(n) * L + k_abs0_i;
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            if (k_abs0_i + 8 * hf >= leff) continue;
            const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
            *reinterpret_cast<uint4*>(DK + off) = z;
            *reinterpret_cast<uint4*>(DV + off) = z;
          }
        }
      }
      if (!any_live) continue;

      if (tid == 0) {
        expect_tx(kvf, KV_ALL);
        for (int ww = 0; ww < 2; ++ww) {
          const int gw = gp * 2 + ww;
          for (int r = 0; r < KR; ++r) {
            const int n = min(gw * KR + r, leff - 1);
            load_3d(&kmap, sK(ww, r), kvf, h * D, kt * 64, n);
            load_3d(&vmap, sV(ww, r), kvf, h * D, kt * 64, n);
          }
        }
      }
      wait(kvf, kv_ph);
      kv_ph ^= 1;
      if ((kv_valid < 64) || (kt * 64 < hole_hi && kt * 64 + 64 > hole_lo)) {
        if (rl0) {
          sanitize_tile64_range(raw + (sK(w, 0) - sBase), kt * 64, kv_valid, hole_lo, hole_hi, T);
          sanitize_tile64_range(raw + (sV(w, 0) - sBase), kt * 64, kv_valid, hole_lo, hole_hi, T);
        }
        if (rl1) {
          sanitize_tile64_range(raw + (sK(w, 1) - sBase), kt * 64, kv_valid, hole_lo, hole_hi, T);
          sanitize_tile64_range(raw + (sV(w, 1) - sBase), kt * 64, kv_valid, hole_lo, hole_hi, T);
        }
        fence_proxy_async();
        __syncthreads();
      }
    }

    float dk[2][16] = {}, dv[2][16] = {};
    const bool wg_fast = (rl0 && rl1);
    const bool wg_any = (rl0 || rl1);
    bool tma_in = false;
    int bd_seq = 0;

    if (s_ctx[5] > 0) {
      fire_qd_e64(gp, h, 0, 0);
      fire_b_e64(h, 0, 0);
    }
    for (int qt = 0; qt < s_ctx[5]; ++qt) {
      const int ds = qt & 1, nds = ds ^ 1, bs = bd_seq & 1;
      wait(qdf(ds), ds ? q_ph1 : q_ph0);
      if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
      wait(bfb(ds), ds ? b_ph1 : b_ph0);
      if (ds) b_ph1 ^= 1; else b_ph0 ^= 1;
      const bool is_tail_qt = (qt == s_ctx[4]);
      const bool in_hole_qt = (qt >= s_ctx[6] && qt < s_ctx[7]);
      bool synced = false;
      if (__builtin_expect(is_tail_qt || in_hole_qt, 0)) {
        const int hlo_l = s_ctx[9], hhi_l = s_ctx[10];
        const int q_valid = is_tail_qt ? s_ctx[11] : BQ;
        if (rl0) {
          sanitize_tile64_range(raw + (sQ(ds, w, 0) - sBase), qt * BQ, q_valid, hlo_l, hhi_l, T);
          sanitize_tile64_range(raw + (sD(ds, w, 0) - sBase), qt * BQ, q_valid, hlo_l, hhi_l, T);
        }
        if (rl1) {
          sanitize_tile64_range(raw + (sQ(ds, w, 1) - sBase), qt * BQ, q_valid, hlo_l, hhi_l, T);
          sanitize_tile64_range(raw + (sD(ds, w, 1) - sBase), qt * BQ, q_valid, hlo_l, hhi_l, T);
        }
        if (T < 64) {
          const int qabs = qt * BQ + T;
          if (T >= q_valid || (qabs >= hlo_l && qabs < hhi_l)) {
            const float fmax = __int_as_float(0x7f7fffff);
            if (rl0) {
              reinterpret_cast<float*>(raw + (sL(ds, w, 0) - sBase))[T] = fmax;
              reinterpret_cast<float*>(raw + (sDl(ds, w, 0) - sBase))[T] = 0.f;
            }
            if (rl1) {
              reinterpret_cast<float*>(raw + (sL(ds, w, 1) - sBase))[T] = fmax;
              reinterpret_cast<float*>(raw + (sDl(ds, w, 1) - sBase))[T] = 0.f;
            }
            if (w == 0) {
              uint4* bp = reinterpret_cast<uint4*>(raw + (sB(ds) - sBase) + T * 128);
              const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
              for (int j = 0; j < 8; ++j) bp[j] = z;
            }
          }
        }
        fence_proxy_async();
        __syncthreads();
        synced = true;
      }
      if (qt >= 1 && !synced) __syncthreads();
      if (qt + 1 < s_ctx[5]) {
        fire_qd_e64(gp, h, qt + 1, nds);
        fire_b_e64(h, qt + 1, nds);
      }

      if (__builtin_expect(wg_fast, 1)) {
        const uint32_t bt = sB(ds), dbb = sDB(w, bs), dsw = sDS(w);
        float st0[32], dp0[32], st1[32], dp1[32], dq_cur[16], b_reg[32];
#pragma unroll
        for (int i2 = 0; i2 < 4; ++i2) {
          const int qr = 16 * i2 + tq;
          uint32_t r4[4];
          ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
          const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
          b_reg[8 * i2] = a0.x; b_reg[8 * i2 + 1] = a0.y; b_reg[8 * i2 + 2] = a1.x; b_reg[8 * i2 + 3] = a1.y;
          b_reg[8 * i2 + 4] = a2.x; b_reg[8 * i2 + 5] = a2.y; b_reg[8 * i2 + 6] = a3.x; b_reg[8 * i2 + 7] = a3.y;
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) st0[i] = b_reg[i];
        wg_fence();
        mma_ss_n64<0, 0>(st0, desc_k64(sK(w, 0)), desc_k64(sQ(ds, w, 0)), 1u);
        mma_ss_n64<0, 0>(st0, desc_k64(sK(w, 0) + 32), desc_k64(sQ(ds, w, 0) + 32), 1u);
        mma_ss_n64<0, 0>(dp0, desc_k64(sV(w, 0)), desc_k64(sD(ds, w, 0)), 0u);
        mma_ss_n64<0, 0>(dp0, desc_k64(sV(w, 0) + 32), desc_k64(sD(ds, w, 0) + 32), 1u);
        wg_commit();
#pragma unroll
        for (int i = 0; i < 32; ++i) st1[i] = b_reg[i];
        wg_fence();
        mma_ss_n64<0, 0>(st1, desc_k64(sK(w, 1)), desc_k64(sQ(ds, w, 1)), 1u);
        mma_ss_n64<0, 0>(st1, desc_k64(sK(w, 1) + 32), desc_k64(sQ(ds, w, 1) + 32), 1u);
        mma_ss_n64<0, 0>(dp1, desc_k64(sV(w, 1)), desc_k64(sD(ds, w, 1)), 0u);
        mma_ss_n64<0, 0>(dp1, desc_k64(sV(w, 1) + 32), desc_k64(sD(ds, w, 1) + 32), 1u);
        wg_commit();
        wg_wait<1>();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c0 = 8 * i + 2 * t4;
          const float2 ls = lds64f(sL(ds, w, 0) + c0 * 4), dl = lds64f(sDl(ds, w, 0) + c0 * 4);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const bool ok = (e & 2) ? ko1 : ko0;
            const float pr = ok ? ex2f(fmaf(st0[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
            st0[4 * i + e] = pr;
            dp0[4 * i + e] = (ok && pr != 0.f) ? (pr * (dp0[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
          }
        }
        // sDB(w, bs) was drained by bd_seq-1's bulk_wait_read<2>() before sDQ(w, 0).
        {
          uint32_t o00, o01, o10, o11;
          sdb_offsets(k_base_t, t4, o00, o01, o10, o11);
          sdb_st32_ptx(dbb, o00, o01, o10, o11, dp0);
        }
        uint32_t pa0[16], sa0[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          pa0[i] = pack2(st0[2 * i], st0[2 * i + 1]);
          sa0[i] = pack2(dp0[2 * i] * scale, dp0[2 * i + 1] * scale);
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                  sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]);
        }
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t ap[4] = {pa0[4 * kk], pa0[4 * kk + 1], pa0[4 * kk + 2], pa0[4 * kk + 3]};
          uint32_t as[4] = {sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]};
          mma_rs_n32<1>(dv[0], ap, desc_mn64(sD(ds, w, 0) + kk * 1024, QT), 1u);
          mma_rs_n32<1>(dk[0], as, desc_mn64(sQ(ds, w, 0) + kk * 1024, QT), 1u);
        }
        wg_commit();
        fence_proxy_async();
        named_sync(1 + w, 128);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(w, 0) + kk * 1024, QT), kk ? 1u : 0u);
        }
        wg_commit();
        wg_wait<2>();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c0 = 8 * i + 2 * t4;
          const float2 ls = lds64f(sL(ds, w, 1) + c0 * 4), dl = lds64f(sDl(ds, w, 1) + c0 * 4);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const bool ok = (e & 2) ? ko1 : ko0;
            const float pr = ok ? ex2f(fmaf(st1[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
            st1[4 * i + e] = pr;
            dp1[4 * i + e] = (ok && pr != 0.f) ? (pr * (dp1[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
          }
        }
        {
          uint32_t o00, o01, o10, o11;
          sdb_offsets(k_base_t, t4, o00, o01, o10, o11);
          sdb_rmw32_bat4_ptx(dbb, o00, o01, o10, o11, dp1);
        }
        fence_proxy_async();
        named_sync(1 + w, 128);
        if (T == 0) {
          const int kt_l = s_ctx[2];
          reduce_add_3d(&dbmap, dbb, kt_l * 64, qt * BQ, h);
          if (s_ctx[3] > 32) reduce_add_3d(&dbmap, dbb + 8192, kt_l * 64 + 32, qt * BQ, h);
          bulk_commit();
        }
        tma_in = true;
        uint32_t pa1[16], sa1[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          pa1[i] = pack2(st1[2 * i], st1[2 * i + 1]);
          sa1[i] = pack2(dp1[2 * i] * scale, dp1[2 * i + 1] * scale);
        }
        wg_wait<0>();
        if (bd_seq >= 1) {
          if (T == 0) bulk_wait_read<2>();
          named_sync(1 + w, 128);
        }
        {
          const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
          const int leff_l = s_ctx[8], hlo_l = s_ctx[9], hhi_l = s_ctx[10];
          const bool qv0 = !is_tail_qt || ((q0 < leff_l) && !(q0 >= hlo_l && q0 < hhi_l));
          const bool qv1 = !is_tail_qt || ((q1 < leff_l) && !(q1 >= hlo_l && q1 < hhi_l));
          stsm_dq_bf16(sDQ(w, 0), st_r, st_c8, dq_cur, qv0, qv1);
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                  sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]);
        }
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t ap[4] = {pa1[4 * kk], pa1[4 * kk + 1], pa1[4 * kk + 2], pa1[4 * kk + 3]};
          uint32_t as[4] = {sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]};
          mma_rs_n32<1>(dv[1], ap, desc_mn64(sD(ds, w, 1) + kk * 1024, QT), 1u);
          mma_rs_n32<1>(dk[1], as, desc_mn64(sQ(ds, w, 1) + kk * 1024, QT), 1u);
        }
        wg_commit();
        fence_proxy_async();
        named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&dqmap, sDQ(w, 0), h * D, qt * BQ, g * KR);
          bulk_commit();
        }
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(w, 1) + kk * 1024, QT), kk ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        if (bd_seq >= 1) {
          if (T == 0) bulk_wait_read<2>();
          named_sync(1 + w, 128);
        }
        {
          const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
          const int leff_l = s_ctx[8], hlo_l = s_ctx[9], hhi_l = s_ctx[10];
          const bool qv0 = !is_tail_qt || ((q0 < leff_l) && !(q0 >= hlo_l && q0 < hhi_l));
          const bool qv1 = !is_tail_qt || ((q1 < leff_l) && !(q1 >= hlo_l && q1 < hhi_l));
          stsm_dq_bf16(sDQ(w, 1), st_r, st_c8, dq_cur, qv0, qv1);
        }
        fence_proxy_async();
        named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&dqmap, sDQ(w, 1), h * D, qt * BQ, g * KR + 1);
          bulk_commit();
        }
        ++bd_seq;
      } else if (wg_any) {
        if (tma_in && T == 0) bulk_wait_read<0>();
        named_sync(1 + w, 128);
        const uint32_t bt = sB(ds), dbb = sDB(w, 0), dsw = sDS(w);
        const int r_live = rl0 ? 0 : 1;
        const int q_valid = is_tail_qt ? s_ctx[11] : BQ;
        const int leff_l = s_ctx[8], hlo_l = s_ctx[9], hhi_l = s_ctx[10];
        float st_[32], dp[32], dq_cur[16];
#pragma unroll
        for (int i2 = 0; i2 < 4; ++i2) {
          const int qr = 16 * i2 + tq;
          uint32_t r4[4];
          ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
          const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
          st_[8 * i2] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
          st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
        }
        wg_fence();
        mma_ss_n64<0, 0>(st_, desc_k64(sK(w, r_live)), desc_k64(sQ(ds, w, r_live)), 1u);
        mma_ss_n64<0, 0>(st_, desc_k64(sK(w, r_live) + 32), desc_k64(sQ(ds, w, r_live) + 32), 1u);
        mma_ss_n64<0, 0>(dp, desc_k64(sV(w, r_live)), desc_k64(sD(ds, w, r_live)), 0u);
        mma_ss_n64<0, 0>(dp, desc_k64(sV(w, r_live) + 32), desc_k64(sD(ds, w, r_live) + 32), 1u);
        wg_commit();
        wg_wait<0>();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c0 = 8 * i + 2 * t4;
          const int qa0 = qt * BQ + c0, qa1 = qa0 + 1;
          const bool b0 = (c0 < q_valid) && !(qa0 >= hlo_l && qa0 < hhi_l);
          const bool b1 = (c0 + 1 < q_valid) && !(qa1 >= hlo_l && qa1 < hhi_l);
          const float2 ls = (c0 < q_valid) ? lds64f(sL(ds, w, r_live) + c0 * 4) : make_float2(0.f, 0.f);
          const float2 dl = (c0 < q_valid) ? lds64f(sDl(ds, w, r_live) + c0 * 4) : make_float2(0.f, 0.f);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const bool ok = ((e & 2) ? ko1 : ko0) && ((e & 1) ? b1 : b0);
            const float pr = ok ? ex2f(fmaf(st_[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
            st_[4 * i + e] = pr;
            dp[4 * i + e] = (ok && pr != 0.f) ? (pr * (dp[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
          }
        }
        {
          uint32_t o00, o01, o10, o11;
          sdb_offsets(k_base_t, t4, o00, o01, o10, o11);
          sdb_st32_ptx(dbb, o00, o01, o10, o11, dp);
        }
        uint32_t pa[16], sa_[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          pa[i] = pack2(st_[2 * i], st_[2 * i + 1]);
          sa_[i] = pack2(dp[2 * i] * scale, dp[2 * i + 1] * scale);
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                  sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]);
        }
        if (r_live == 0) {
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t ap[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
            uint32_t as[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
            mma_rs_n32<1>(dv[0], ap, desc_mn64(sD(ds, w, 0) + kk * 1024, QT), 1u);
            mma_rs_n32<1>(dk[0], as, desc_mn64(sQ(ds, w, 0) + kk * 1024, QT), 1u);
          }
          wg_commit();
        } else {
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t ap[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
            uint32_t as[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
            mma_rs_n32<1>(dv[1], ap, desc_mn64(sD(ds, w, 1) + kk * 1024, QT), 1u);
            mma_rs_n32<1>(dk[1], as, desc_mn64(sQ(ds, w, 1) + kk * 1024, QT), 1u);
          }
          wg_commit();
        }
        fence_proxy_async();
        named_sync(1 + w, 128);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(w, r_live) + kk * 1024, QT), kk ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
        const bool qv0 = (q0 < leff_l) && !(q0 >= hlo_l && q0 < hhi_l);
        const bool qv1 = (q1 < leff_l) && !(q1 >= hlo_l && q1 < hhi_l);
        stsm_dq_bf16(sDQ(w, r_live), st_r, st_c8, dq_cur, qv0, qv1);
        fence_proxy_async();
        named_sync(1 + w, 128);
        if (T == 0) {
          const int kt_l = s_ctx[2];
          reduce_add_3d(&dbmap, dbb, kt_l * 64, qt * BQ, h);
          if (s_ctx[3] > 32) reduce_add_3d(&dbmap, dbb + 8192, kt_l * 64 + 32, qt * BQ, h);
          reduce_add_3d(&dqmap, sDQ(w, r_live), h * D, qt * BQ, g * KR + r_live);
          bulk_commit();
          bulk_wait_read<0>();
        }
        named_sync(1 + w, 128);
      }
    }

    if (wg_any) {
      const int leff_l = s_ctx[8], k_abs0 = s_ctx[2] * 64 + k_base_t;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int n = g * KR + r;
        if (n >= leff_l) continue;
        const bool rl = r ? rl1 : rl0;
        const long rbase = static_cast<long>(n) * L + k_abs0;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kc = k_abs0 + 8 * hf;
          if (kc >= leff_l) continue;
          const bool kl = rl && (hf ? ko1 : ko0);
          uint32_t ink[4], inv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            ink[i] = kl ? pack2(dk[r][4 * i + 2 * hf], dk[r][4 * i + 2 * hf + 1]) : 0u;
            inv[i] = kl ? pack2(dv[r][4 * i + 2 * hf], dv[r][4 * i + 2 * hf + 1]) : 0u;
          }
          const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
          *reinterpret_cast<uint4*>(DK + off) = quad_transpose_m(ink, lane);
          *reinterpret_cast<uint4*>(DV + off) = quad_transpose_m(inv, lane);
        }
      }
    }
    if (tma_in && T == 0) bulk_wait_read<0>();
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 8. W16-1: Disjoint Edge Complement (skips kg == kg_full when use_k64 is true;
//    zero-drain qt == qt_full tail & r=1 dV/dK overlap in use_fast_edge).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1) kr2_dv4_edge_v2_guarded(
    int L, int lse_ld,
    float scl, float scale,
    const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap, const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap, const __grid_constant__ CUtensorMap dbmap,
    const __grid_constant__ CUtensorMap dqmap,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    const uint32_t* __restrict__ g_info,
    bf* __restrict__ DK, bf* __restrict__ DV) {
  if (__ldg(g_info + 0) != 0u) return;
  const int leff0 = static_cast<int>(__ldg(g_info + 1));
  if (leff0 < 128 || leff0 > L) return;
  const int qt_full0 = static_cast<int>(__ldg(g_info + 2));
  const int kt_full0 = static_cast<int>(__ldg(g_info + 3));
  const int hlo0 = static_cast<int>(__ldg(g_info + 4));
  const int hhi0 = static_cast<int>(__ldg(g_info + 5));
  if (hlo0 < 0 || hlo0 > hhi0 || hhi0 > leff0) return;
  if (hlo0 == hhi0 && qt_full0 * 64 == L && kt_full0 * 64 == L && (leff0 >> 1) * 2 == L) return;
  const int rem_k0 = leff0 - (kt_full0 << 6);
  const bool use_k64_0 = (rem_k0 > 0 && rem_k0 <= 64);
  if (hlo0 == hhi0 && use_k64_0 && (leff0 >> 1) * 2 == leff0 && leff0 == L) return;

  using namespace k2_dir;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  auto sK = [&](int r, int w) { return sBase + OFF_KV + (r * 2 + w) * 2 * QT; };
  auto sV = [&](int r, int w) { return sK(r, w) + QT; };
  auto sDB = [&](int w, int d) { return sBase + OFF_DB + (w * 2 + d) * DB; };
  auto sB = [&](int w, int d) { return sBase + OFF_B + (w * 2 + d) * BT; };
  auto sDS = [&](int w) { return sBase + OFF_DS + w * BT; };
  auto sDQ_r0 = [&](int ww) { return sBase + OFF_DQ + ww * 8192; };
  auto sDQ_w0r1 = [&]() { return sBase + OFF_DQ + 16384; };
  auto sDQ_bf16 = [&](int d, int r) { return sBase + OFF_DQ + 24576 + (d * KR + r) * QT; };
  auto sQ = [&](int s, int r) { return sBase + OFF_QDO + s * QDO_STG + r * (2 * QT + 512); };
  auto sD = [&](int s, int r) { return sQ(s, r) + QT; };
  auto sL = [&](int s, int r) { return sQ(s, r) + 2 * QT; };
  auto sDl = [&](int s, int r) { return sL(s, r) + 256; };
  const uint32_t bar0 = sBase + OFF_BAR, kvf = bar0;
  auto qdf = [&](int s) { return bar0 + 8u * (1 + s); };
  auto bfb = [&](int w, int d) { return bar0 + 8u * (3 + w * 2 + d); };
  int* s_ctx = reinterpret_cast<int*>(raw + OFF_BAR + 256);
  const int tid = threadIdx.x, w = tid >> 7, T = tid & 127;
  const int wi = T >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const int st_r = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), st_c8 = lane >> 4;
  const int k_base_t = 16 * wi + g8;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + OFF_BAR);
    for (int i = 0; i < 7; ++i) bar_init(bars + i, 1);
    bar_init_fence();
    const bool hh = (hlo0 < hhi0);
    const int kg_full = kt_full0 >> 1, g_full = leff0 >> 1;
    const int kg_e = use_k64_0 ? kg_full : ((leff0 + 127) >> 7);
    const int g_e = (leff0 + 1) >> 1, qt_e = (leff0 + 63) >> 6;
    const int h_kg_lo = hh ? min(hlo0 >> 7, kg_full) : kg_full;
    const int h_kg_n = hh ? (min((hhi0 + 127) >> 7, kg_full) - h_kg_lo) : 0;
    const int h_g_lo = hh ? min(hlo0 >> 1, g_full) : g_full;
    const int h_g_n = hh ? (min((hhi0 + 1) >> 1, g_full) - h_g_lo) : 0;
    const int h_qt_lo = hh ? min(hlo0 >> 6, qt_full0) : qt_full0;
    const int h_qt_hi = hh ? min((hhi0 + 63) >> 6, qt_full0) : qt_full0;
    const int n_kg_fast = kg_full - h_kg_n;
    const int n_kg_edge = h_kg_n + (kg_e - kg_full);
    const int n_g_edge = h_g_n + (g_e - g_full);
    const int nt_k = g_e * NH * n_kg_edge;
    const int nt_g = n_g_edge * NH * n_kg_fast;
    s_ctx[0] = nt_k;
    s_ctx[1] = nt_k + nt_g;
    s_ctx[2] = n_kg_edge;
    s_ctx[3] = n_kg_fast;
    s_ctx[4] = h_kg_lo;
    s_ctx[5] = h_kg_n;
    s_ctx[6] = h_g_lo;
    s_ctx[7] = h_g_n;
    s_ctx[8] = kg_full;
    s_ctx[9] = g_full;
    s_ctx[10] = h_qt_lo;
    s_ctx[11] = h_qt_hi;
    s_ctx[12] = qt_full0;
    s_ctx[13] = qt_e;
    s_ctx[14] = kt_full0;
    s_ctx[15] = leff0;
    s_ctx[16] = hlo0;
    s_ctx[17] = hhi0;
    s_ctx[18] = h_kg_lo << 1;
    s_ctx[19] = (h_kg_lo + h_kg_n) << 1;
    s_ctx[20] = leff0 - (qt_full0 << 6);
  }
  __syncthreads();
  int kv_ph = 0, q_ph0 = 0, q_ph1 = 0, b_ph0 = 0, b_ph1 = 0;

  for (int t = blockIdx.x; t < s_ctx[1]; t += gridDim.x) {
    int kg = 0, h = 0, g = 0;
    if (t < s_ctx[0]) {
      const int n_ke = s_ctx[2];
      const int kg_i = t % n_ke;
      kg = (kg_i < s_ctx[5]) ? (s_ctx[4] + kg_i) : (s_ctx[8] + (kg_i - s_ctx[5]));
      const int rr = t / n_ke;
      h = rr % NH;
      g = rr / NH;
    } else {
      const int tg = t - s_ctx[0];
      const int n_kf = s_ctx[3];
      const int kg_i = tg % n_kf;
      kg = (kg_i < s_ctx[4]) ? kg_i : (kg_i + s_ctx[5]);
      const int rr = tg / n_kf;
      h = rr % NH;
      const int g_i = rr / NH;
      g = (g_i < s_ctx[7]) ? (s_ctx[6] + g_i) : (s_ctx[9] + (g_i - s_ctx[7]));
    }
    const int kt = kg * 2 + w;
    bool has_k = false, rl0 = false, rl1 = false, ko0 = false, ko1 = false;
    {
      const int leff = s_ctx[15], hole_lo = s_ctx[16], hole_hi = s_ctx[17];
      has_k = (kt * 64 < leff);
      const int kv_valid = has_k ? min(64, leff - kt * 64) : 0;
      const int n0 = g * KR, n1 = g * KR + 1;
      rl0 = (n0 < leff) && !(n0 >= hole_lo && n0 < hole_hi);
      rl1 = (n1 < leff) && !(n1 >= hole_lo && n1 < hole_hi);
      const int k_abs0 = kt * 64 + k_base_t;
      const int k_abs1 = k_abs0 + 8;
      ko0 = (k_base_t < kv_valid) && !(k_abs0 >= hole_lo && k_abs0 < hole_hi);
      ko1 = (k_base_t + 8 < kv_valid) && !(k_abs1 >= hole_lo && k_abs1 < hole_hi);
      if (!rl0 && !rl1) {
        if (has_k) {
          const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int n = g * KR + r;
            if (n >= leff) continue;
            const long rbase = static_cast<long>(n) * L + k_abs0;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              if (k_abs0 + 8 * hf >= leff) continue;
              const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
              *reinterpret_cast<uint4*>(DK + off) = z;
              *reinterpret_cast<uint4*>(DV + off) = z;
            }
          }
        }
        continue;
      }
      if (tid == 0) {
        expect_tx(kvf, KV_ALL);
        for (int r = 0; r < KR; ++r) {
          const int n = min(g * KR + r, leff - 1);
          for (int ww = 0; ww < 2; ++ww) {
            const int ktile = min(kg * 2 + ww, (leff - 1) >> 6);
            load_3d(&kmap, sK(r, ww), kvf, h * D, ktile * 64, n);
            load_3d(&vmap, sV(r, ww), kvf, h * D, ktile * 64, n);
          }
        }
      }
      wait(kvf, kv_ph);
      kv_ph ^= 1;
      if (has_k && (kv_valid < 64 || (kt * 64 < hole_hi && kt * 64 + 64 > hole_lo))) {
        if (rl0) {
          sanitize_tile64_range(raw + (sK(0, w) - sBase), kt * 64, kv_valid, hole_lo, hole_hi, T);
          sanitize_tile64_range(raw + (sV(0, w) - sBase), kt * 64, kv_valid, hole_lo, hole_hi, T);
        }
        if (rl1) {
          sanitize_tile64_range(raw + (sK(1, w) - sBase), kt * 64, kv_valid, hole_lo, hole_hi, T);
          sanitize_tile64_range(raw + (sV(1, w) - sBase), kt * 64, kv_valid, hole_lo, hole_hi, T);
        }
      }
      fence_proxy_async();
      __syncthreads();
    }

    float dk[2][16] = {}, dv[2][16] = {};
    auto fire_qd_e = [&](int qt, int s) {
      if (tid == 0) {
        const int leff_l = s_ctx[15];
        const int qlen = min(BQ, leff_l - qt * BQ);
        const uint32_t lb = static_cast<uint32_t>(((qlen + 3) & ~3) * 4);
        expect_tx(qdf(s), static_cast<uint32_t>(KR * (2 * QT + 2 * lb)));
        for (int r = 0; r < KR; ++r) {
          const int n = min(g * KR + r, leff_l - 1);
          load_3d(&qmap, sQ(s, r), qdf(s), h * D, qt * BQ, n);
          load_3d(&dmap, sD(s, r), qdf(s), h * D, qt * BQ, n);
          const long li = (static_cast<long>(n) * NH + h) * lse_ld + qt * BQ;
          load_1d_bulk(sL(s, r), LSE + li, lb, qdf(s));
          load_1d_bulk(sDl(s, r), DELTA + li, lb, qdf(s));
        }
      }
    };
    auto fire_b_e = [&](int qt, int d) {
      if (T == 0 && has_k) {
        expect_tx(bfb(w, d), BT);
        load_3d(&bmap, sB(w, d), bfb(w, d), kt * 64, qt * BQ, h);
      }
    };

    const bool use_fast_edge = (rl0 && rl1 && s_ctx[13] > 0);
    if (use_fast_edge) {
      int bd_seq = 0;
      fire_qd_e(0, 0);
      fire_b_e(0, 0);
      for (int qt = 0; qt < s_ctx[12]; ++qt) {
        const int ds = qt & 1, nds = ds ^ 1, bs = bd_seq & 1;
        wait(qdf(ds), ds ? q_ph1 : q_ph0);
        if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
        if (has_k) {
          wait(bfb(w, ds), ds ? b_ph1 : b_ph0);
          if (ds) b_ph1 ^= 1; else b_ph0 ^= 1;
        }
        bool synced = false;
        if (__builtin_expect(qt >= s_ctx[10] && qt < s_ctx[11], 0)) {
          const int hlo_e = s_ctx[16], hhi_e = s_ctx[17];
          sanitize_tile64_range(raw + (sQ(ds, w) - sBase), qt * BQ, BQ, hlo_e, hhi_e, T);
          sanitize_tile64_range(raw + (sD(ds, w) - sBase), qt * BQ, BQ, hlo_e, hhi_e, T);
          if (T < 64) {
            const int qabs = qt * BQ + T;
            if (qabs >= hlo_e && qabs < hhi_e) {
              reinterpret_cast<float*>(raw + (sL(ds, w) - sBase))[T] = __int_as_float(0x7f7fffff);
              reinterpret_cast<float*>(raw + (sDl(ds, w) - sBase))[T] = 0.f;
              if (has_k) {
                uint4* bp = reinterpret_cast<uint4*>(raw + (sB(w, ds) - sBase) + T * 128);
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int j = 0; j < 8; ++j) bp[j] = z;
              }
            }
          }
          fence_proxy_async();
          __syncthreads();
          synced = true;
        }
        if (qt >= 1 && !synced) __syncthreads();
        if (qt + 1 < s_ctx[13]) {
          fire_qd_e(qt + 1, nds);
          fire_b_e(qt + 1, nds);
        }
        float dq_cur[16] = {};
        if (has_k) {
          const uint32_t bt = sB(w, ds), dbb = sDB(w, bs), dsw = sDS(w);
          float st0[32], dp0[32], st1[32], dp1[32], b_reg[32];
#pragma unroll
          for (int i2 = 0; i2 < 4; ++i2) {
            const int qr = 16 * i2 + tq;
            uint32_t r4[4];
            ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
            const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
            b_reg[8 * i2] = a0.x; b_reg[8 * i2 + 1] = a0.y; b_reg[8 * i2 + 2] = a1.x; b_reg[8 * i2 + 3] = a1.y;
            b_reg[8 * i2 + 4] = a2.x; b_reg[8 * i2 + 5] = a2.y; b_reg[8 * i2 + 6] = a3.x; b_reg[8 * i2 + 7] = a3.y;
          }
#pragma unroll
          for (int i = 0; i < 32; ++i) st0[i] = b_reg[i];
          wg_fence();
          mma_ss_n64<0, 0>(st0, desc_k64(sK(0, w)), desc_k64(sQ(ds, 0)), 1u);
          mma_ss_n64<0, 0>(st0, desc_k64(sK(0, w) + 32), desc_k64(sQ(ds, 0) + 32), 1u);
          mma_ss_n64<0, 0>(dp0, desc_k64(sV(0, w)), desc_k64(sD(ds, 0)), 0u);
          mma_ss_n64<0, 0>(dp0, desc_k64(sV(0, w) + 32), desc_k64(sD(ds, 0) + 32), 1u);
          wg_commit();
#pragma unroll
          for (int i = 0; i < 32; ++i) st1[i] = b_reg[i];
          wg_fence();
          mma_ss_n64<0, 0>(st1, desc_k64(sK(1, w)), desc_k64(sQ(ds, 1)), 1u);
          mma_ss_n64<0, 0>(st1, desc_k64(sK(1, w) + 32), desc_k64(sQ(ds, 1) + 32), 1u);
          mma_ss_n64<0, 0>(dp1, desc_k64(sV(1, w)), desc_k64(sD(ds, 1)), 0u);
          mma_ss_n64<0, 0>(dp1, desc_k64(sV(1, w) + 32), desc_k64(sD(ds, 1) + 32), 1u);
          wg_commit();
          wg_wait<1>();
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 0) + c0 * 4), dl = lds64f(sDl(ds, 0) + c0 * 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = (e & 2) ? ko1 : ko0;
              const float pr = ok ? ex2f(fmaf(st0[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st0[4 * i + e] = pr;
              dp0[4 * i + e] = (ok && pr != 0.f) ? (pr * (dp0[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
          if (bd_seq >= 2 && T == 0) bulk_wait_read<3>();
          named_sync(1 + w, 128);
          {
            uint32_t o00, o01, o10, o11;
            sdb_offsets(k_base_t, t4, o00, o01, o10, o11);
            sdb_st32_ptx(dbb, o00, o01, o10, o11, dp0);
          }
          uint32_t pa0[16], sa0[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            pa0[i] = pack2(st0[2 * i], st0[2 * i + 1]);
            sa0[i] = pack2(dp0[2 * i] * scale, dp0[2 * i + 1] * scale);
          }
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                    sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]);
          }
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t ap[4] = {pa0[4 * kk], pa0[4 * kk + 1], pa0[4 * kk + 2], pa0[4 * kk + 3]};
            uint32_t as[4] = {sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]};
            mma_rs_n32<1>(dv[0], ap, desc_mn64(sD(ds, 0) + kk * 1024, QT), 1u);
            mma_rs_n32<1>(dk[0], as, desc_mn64(sQ(ds, 0) + kk * 1024, QT), 1u);
          }
          wg_commit();
          fence_proxy_async();
          named_sync(1 + w, 128);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(0, w) + kk * 1024, QT), kk ? 1u : 0u);
          }
          wg_commit();
          wg_wait<2>();
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 1) + c0 * 4), dl = lds64f(sDl(ds, 1) + c0 * 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = (e & 2) ? ko1 : ko0;
              const float pr = ok ? ex2f(fmaf(st1[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st1[4 * i + e] = pr;
              dp1[4 * i + e] = (ok && pr != 0.f) ? (pr * (dp1[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
          {
            uint32_t o00, o01, o10, o11;
            sdb_offsets(k_base_t, t4, o00, o01, o10, o11);
            sdb_rmw32_bat4_ptx(dbb, o00, o01, o10, o11, dp1);
          }
          fence_proxy_async();
          named_sync(1 + w, 128);
          if (T == 0) {
            reduce_add_3d(&dbmap, dbb, kt * 64, qt * BQ, h);
            if (s_ctx[15] - kt * 64 > 32) reduce_add_3d(&dbmap, dbb + 8192, kt * 64 + 32, qt * BQ, h);
            bulk_commit();
          }
          uint32_t pa1[16], sa1[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            pa1[i] = pack2(st1[2 * i], st1[2 * i + 1]);
            sa1[i] = pack2(dp1[2 * i] * scale, dp1[2 * i + 1] * scale);
          }
          wg_wait<0>();
          st_f32_16(sDQ_r0(w), T, dq_cur);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                    sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]);
          }
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t ap[4] = {pa1[4 * kk], pa1[4 * kk + 1], pa1[4 * kk + 2], pa1[4 * kk + 3]};
            uint32_t as[4] = {sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]};
            mma_rs_n32<1>(dv[1], ap, desc_mn64(sD(ds, 1) + kk * 1024, QT), 1u);
            mma_rs_n32<1>(dk[1], as, desc_mn64(sQ(ds, 1) + kk * 1024, QT), 1u);
          }
          wg_commit();
          fence_proxy_async();
          named_sync(1 + w, 128);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(1, w) + kk * 1024, QT), kk ? 1u : 0u);
          }
          wg_commit();
          wg_wait<0>();
        } else {
          st_f32_16(sDQ_r0(w), T, dq_cur);
        }
        if (w == 0) st_f32_16(sDQ_w0r1(), T, dq_cur);
        if (bd_seq >= 2 && T == 0) {
          if (has_k) bulk_wait_read<3>();
          else       bulk_wait_read<1>();
        }
        __syncthreads();
        if (w == 0) mg_f32_2src(sDQ_r0(0), sDQ_r0(1), sDQ_bf16(bs, 0), T, st_r, st_c8);
        else        mg_f32_16(sDQ_w0r1(), sDQ_bf16(bs, 1), T, st_r, st_c8, dq_cur);
        fence_proxy_async();
        named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&dqmap, sDQ_bf16(bs, w), h * D, qt * BQ, g * KR + w);
          bulk_commit();
        }
        ++bd_seq;
      }
      // Zero-drain prefetched qt == qt_full tail (full r0/r1 ping-pong, canonical batched sDB!).
      if (s_ctx[20] > 0) {
        const int qt = s_ctx[12];
        const int ds = qt & 1, bs = bd_seq & 1;
        wait(qdf(ds), ds ? q_ph1 : q_ph0);
        if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
        if (has_k) {
          wait(bfb(w, ds), ds ? b_ph1 : b_ph0);
          if (ds) b_ph1 ^= 1; else b_ph0 ^= 1;
        }
        {
          const int q_valid = s_ctx[20], hlo_t = s_ctx[16], hhi_t = s_ctx[17];
          sanitize_tile64_range(raw + (sQ(ds, w) - sBase), qt * BQ, q_valid, hlo_t, hhi_t, T);
          sanitize_tile64_range(raw + (sD(ds, w) - sBase), qt * BQ, q_valid, hlo_t, hhi_t, T);
          if (T < 64) {
            const int qabs = qt * BQ + T;
            if (T >= q_valid || (qabs >= hlo_t && qabs < hhi_t)) {
              reinterpret_cast<float*>(raw + (sL(ds, w) - sBase))[T] = __int_as_float(0x7f7fffff);
              reinterpret_cast<float*>(raw + (sDl(ds, w) - sBase))[T] = 0.f;
              if (has_k) {
                uint4* bp = reinterpret_cast<uint4*>(raw + (sB(w, ds) - sBase) + T * 128);
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int j = 0; j < 8; ++j) bp[j] = z;
              }
            }
          }
        }
        fence_proxy_async();
        __syncthreads();
        float dq_cur[16] = {};
        if (has_k) {
          const uint32_t bt = sB(w, ds), dbb = sDB(w, bs), dsw = sDS(w);
          float st0[32], dp0[32], st1[32], dp1[32], b_reg[32];
#pragma unroll
          for (int i2 = 0; i2 < 4; ++i2) {
            const int qr = 16 * i2 + tq;
            uint32_t r4[4];
            ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
            const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
            b_reg[8 * i2] = a0.x; b_reg[8 * i2 + 1] = a0.y; b_reg[8 * i2 + 2] = a1.x; b_reg[8 * i2 + 3] = a1.y;
            b_reg[8 * i2 + 4] = a2.x; b_reg[8 * i2 + 5] = a2.y; b_reg[8 * i2 + 6] = a3.x; b_reg[8 * i2 + 7] = a3.y;
          }
#pragma unroll
          for (int i = 0; i < 32; ++i) st0[i] = b_reg[i];
          wg_fence();
          mma_ss_n64<0, 0>(st0, desc_k64(sK(0, w)), desc_k64(sQ(ds, 0)), 1u);
          mma_ss_n64<0, 0>(st0, desc_k64(sK(0, w) + 32), desc_k64(sQ(ds, 0) + 32), 1u);
          mma_ss_n64<0, 0>(dp0, desc_k64(sV(0, w)), desc_k64(sD(ds, 0)), 0u);
          mma_ss_n64<0, 0>(dp0, desc_k64(sV(0, w) + 32), desc_k64(sD(ds, 0) + 32), 1u);
          wg_commit();
#pragma unroll
          for (int i = 0; i < 32; ++i) st1[i] = b_reg[i];
          wg_fence();
          mma_ss_n64<0, 0>(st1, desc_k64(sK(1, w)), desc_k64(sQ(ds, 1)), 1u);
          mma_ss_n64<0, 0>(st1, desc_k64(sK(1, w) + 32), desc_k64(sQ(ds, 1) + 32), 1u);
          mma_ss_n64<0, 0>(dp1, desc_k64(sV(1, w)), desc_k64(sD(ds, 1)), 0u);
          mma_ss_n64<0, 0>(dp1, desc_k64(sV(1, w) + 32), desc_k64(sD(ds, 1) + 32), 1u);
          wg_commit();
          wg_wait<1>();
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 0) + c0 * 4), dl = lds64f(sDl(ds, 0) + c0 * 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = (e & 2) ? ko1 : ko0;
              const float pr = ok ? ex2f(fmaf(st0[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st0[4 * i + e] = pr;
              dp0[4 * i + e] = (ok && pr != 0.f) ? (pr * (dp0[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
          if (bd_seq >= 2 && T == 0) bulk_wait_read<3>();
          named_sync(1 + w, 128);
          {
            uint32_t o00, o01, o10, o11;
            sdb_offsets(k_base_t, t4, o00, o01, o10, o11);
            sdb_st32_ptx(dbb, o00, o01, o10, o11, dp0);
          }
          uint32_t pa0[16], sa0[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            pa0[i] = pack2(st0[2 * i], st0[2 * i + 1]);
            sa0[i] = pack2(dp0[2 * i] * scale, dp0[2 * i + 1] * scale);
          }
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                    sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]);
          }
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t ap[4] = {pa0[4 * kk], pa0[4 * kk + 1], pa0[4 * kk + 2], pa0[4 * kk + 3]};
            uint32_t as[4] = {sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]};
            mma_rs_n32<1>(dv[0], ap, desc_mn64(sD(ds, 0) + kk * 1024, QT), 1u);
            mma_rs_n32<1>(dk[0], as, desc_mn64(sQ(ds, 0) + kk * 1024, QT), 1u);
          }
          wg_commit();
          fence_proxy_async();
          named_sync(1 + w, 128);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(0, w) + kk * 1024, QT), kk ? 1u : 0u);
          }
          wg_commit();
          wg_wait<2>();
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 1) + c0 * 4), dl = lds64f(sDl(ds, 1) + c0 * 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = (e & 2) ? ko1 : ko0;
              const float pr = ok ? ex2f(fmaf(st1[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st1[4 * i + e] = pr;
              dp1[4 * i + e] = (ok && pr != 0.f) ? (pr * (dp1[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
          {
            uint32_t o00, o01, o10, o11;
            sdb_offsets(k_base_t, t4, o00, o01, o10, o11);
            sdb_rmw32_bat4_ptx(dbb, o00, o01, o10, o11, dp1);
          }
          fence_proxy_async();
          named_sync(1 + w, 128);
          if (T == 0) {
            reduce_add_3d(&dbmap, dbb, kt * 64, qt * BQ, h);
            if (s_ctx[15] - kt * 64 > 32) reduce_add_3d(&dbmap, dbb + 8192, kt * 64 + 32, qt * BQ, h);
            bulk_commit();
          }
          uint32_t pa1[16], sa1[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            pa1[i] = pack2(st1[2 * i], st1[2 * i + 1]);
            sa1[i] = pack2(dp1[2 * i] * scale, dp1[2 * i + 1] * scale);
          }
          wg_wait<0>();
          st_f32_16(sDQ_r0(w), T, dq_cur);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                    sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]);
          }
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t ap[4] = {pa1[4 * kk], pa1[4 * kk + 1], pa1[4 * kk + 2], pa1[4 * kk + 3]};
            uint32_t as[4] = {sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]};
            mma_rs_n32<1>(dv[1], ap, desc_mn64(sD(ds, 1) + kk * 1024, QT), 1u);
            mma_rs_n32<1>(dk[1], as, desc_mn64(sQ(ds, 1) + kk * 1024, QT), 1u);
          }
          wg_commit();
          fence_proxy_async();
          named_sync(1 + w, 128);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(1, w) + kk * 1024, QT), kk ? 1u : 0u);
          }
          wg_commit();
          wg_wait<0>();
        } else {
          st_f32_16(sDQ_r0(w), T, dq_cur);
        }
        if (w == 0) st_f32_16(sDQ_w0r1(), T, dq_cur);
        if (bd_seq >= 2 && T == 0) {
          if (has_k) bulk_wait_read<3>();
          else       bulk_wait_read<1>();
        }
        __syncthreads();
        const int leff_t = s_ctx[15], hlo_t = s_ctx[16], hhi_t = s_ctx[17];
        const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
        const bool qv0 = (q0 < leff_t) && !(q0 >= hlo_t && q0 < hhi_t);
        const bool qv1 = (q1 < leff_t) && !(q1 >= hlo_t && q1 < hhi_t);
        if (w == 0) mg_f32_2src(sDQ_r0(0), sDQ_r0(1), sDQ_bf16(bs, 0), T, st_r, st_c8, qv0, qv1);
        else        mg_f32_16(sDQ_w0r1(), sDQ_bf16(bs, 1), T, st_r, st_c8, dq_cur, qv0, qv1);
        fence_proxy_async();
        named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&dqmap, sDQ_bf16(bs, w), h * D, qt * BQ, g * KR + w);
          bulk_commit();
        }
        ++bd_seq;
      }
      if (T == 0 && bd_seq > 0) bulk_wait_read<0>();
      __syncthreads();
    } else {
      bool any_in = false;
      const int m_hi = s_ctx[13];
      for (int qt = 0; qt < m_hi; ++qt) {
        const int ds = qt & 1;
        const int leff_e = s_ctx[15], hlo_e = s_ctx[16], hhi_e = s_ctx[17];
        const int q_valid = min(BQ, leff_e - qt * BQ);
        fire_qd_e(qt, ds);
        fire_b_e(qt, ds);
        wait(qdf(ds), ds ? q_ph1 : q_ph0);
        if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
        if (has_k) {
          wait(bfb(w, ds), ds ? b_ph1 : b_ph0);
          if (ds) b_ph1 ^= 1; else b_ph0 ^= 1;
        }
        if (q_valid < 64 || (qt * BQ < hhi_e && qt * BQ + BQ > hlo_e)) {
          if (w == 0 && rl0) {
            sanitize_tile64_range(raw + (sQ(ds, 0) - sBase), qt * BQ, q_valid, hlo_e, hhi_e, T);
            sanitize_tile64_range(raw + (sD(ds, 0) - sBase), qt * BQ, q_valid, hlo_e, hhi_e, T);
          } else if (w == 1 && rl1) {
            sanitize_tile64_range(raw + (sQ(ds, 1) - sBase), qt * BQ, q_valid, hlo_e, hhi_e, T);
            sanitize_tile64_range(raw + (sD(ds, 1) - sBase), qt * BQ, q_valid, hlo_e, hhi_e, T);
          }
          fence_proxy_async();
        }
        if (any_in && T == 0) bulk_wait_read<0>();
        __syncthreads();
        any_in = false;
        float dq_cur[16] = {};
        if (has_k) {
          const uint32_t bt = sB(w, ds), dbb = sDB(w, ds), dsw = sDS(w);
          const bool is_v4_tile = (qt < s_ctx[12] && kt < s_ctx[14]) &&
                                  !(kt >= s_ctx[18] && kt < s_ctx[19]);
          const uint32_t v4b = sdb_v4_base(dbb, T);
          bool db_written = false;
#pragma unroll 1
          for (int r = 0; r < 2; ++r) {
            const bool rl = r ? rl1 : rl0;
            if (!rl) continue;
            float st_[32], dp[32];
#pragma unroll
            for (int i2 = 0; i2 < 4; ++i2) {
              const int qr = 16 * i2 + tq;
              uint32_t r4[4];
              ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
              const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
              st_[8 * i2] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
              st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
            }
            wg_fence();
            mma_ss_n64<0, 0>(st_, desc_k64(sK(r, w)), desc_k64(sQ(ds, r)), 1u);
            mma_ss_n64<0, 0>(st_, desc_k64(sK(r, w) + 32), desc_k64(sQ(ds, r) + 32), 1u);
            mma_ss_n64<0, 0>(dp, desc_k64(sV(r, w)), desc_k64(sD(ds, r)), 0u);
            mma_ss_n64<0, 0>(dp, desc_k64(sV(r, w) + 32), desc_k64(sD(ds, r) + 32), 1u);
            wg_commit();
            wg_wait<0>();
            uint32_t pa[16], sa_[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int c0 = 8 * i + 2 * t4;
              const int q_abs0 = qt * BQ + c0, q_abs1 = q_abs0 + 1;
              const bool b0 = (c0 < q_valid) && !(q_abs0 >= hlo_e && q_abs0 < hhi_e);
              const bool b1 = (c0 + 1 < q_valid) && !(q_abs1 >= hlo_e && q_abs1 < hhi_e);
              const float2 ls = (c0 < q_valid) ? lds64f(sL(ds, r) + c0 * 4) : make_float2(0.f, 0.f);
              const float2 dl = (c0 < q_valid) ? lds64f(sDl(ds, r) + c0 * 4) : make_float2(0.f, 0.f);
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const bool ok = ((e & 2) ? ko1 : ko0) && ((e & 1) ? b1 : b0);
                const float pr = ok ? ex2f(fmaf(st_[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
                st_[4 * i + e] = pr;
                dp[4 * i + e] = (ok && pr != 0.f) ? (pr * (dp[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
              }
              pa[2 * i] = pack2(st_[4 * i], st_[4 * i + 1]);
              pa[2 * i + 1] = pack2(st_[4 * i + 2], st_[4 * i + 3]);
              sa_[2 * i] = pack2(dp[4 * i] * scale, dp[4 * i + 1] * scale);
              sa_[2 * i + 1] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
            }
            if (is_v4_tile) {
              if (!db_written) sdb_st32_v4_ptx(v4b, dp);
              else             sdb_rmw32_v4_ptx(v4b, dp);
            } else {
              uint32_t o00, o01, o10, o11;
              sdb_offsets(k_base_t, t4, o00, o01, o10, o11);
              if (!db_written) sdb_st32_ptx(dbb, o00, o01, o10, o11, dp);
              else             sdb_rmw32_bat4_ptx(dbb, o00, o01, o10, o11, dp);
            }
            db_written = true;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                      sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]);
            }
            wg_fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              uint32_t ap[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
              uint32_t as[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
              if (r == 0) {
                mma_rs_n32<1>(dv[0], ap, desc_mn64(sD(ds, 0) + kk * 1024, QT), 1u);
                mma_rs_n32<1>(dk[0], as, desc_mn64(sQ(ds, 0) + kk * 1024, QT), 1u);
              } else {
                mma_rs_n32<1>(dv[1], ap, desc_mn64(sD(ds, 1) + kk * 1024, QT), 1u);
                mma_rs_n32<1>(dk[1], as, desc_mn64(sQ(ds, 1) + kk * 1024, QT), 1u);
              }
            }
            wg_commit();
            fence_proxy_async();
            named_sync(1 + w, 128);
            wg_fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              mma_ss_n32<1, 1>(dq_cur, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(r, w) + kk * 1024, QT), kk ? 1u : 0u);
            }
            wg_commit();
            wg_wait<0>();
            if (r == 0) st_f32_16(sDQ_r0(w), T, dq_cur);
          }
          fence_proxy_async();
          named_sync(1 + w, 128);
          if (T == 0) {
            reduce_add_3d(&dbmap, dbb, kt * 64, qt * BQ, h);
            if (leff_e - kt * 64 > 32) reduce_add_3d(&dbmap, dbb + 8192, kt * 64 + 32, qt * BQ, h);
            bulk_commit();
          }
          any_in = true;
        } else {
          if (rl0) st_f32_16(sDQ_r0(w), T, dq_cur);
        }
        const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
        const bool qv0 = (q0 < leff_e) && !(q0 >= hlo_e && q0 < hhi_e);
        const bool qv1 = (q1 < leff_e) && !(q1 >= hlo_e && q1 < hhi_e);
        if (w == 0 && rl1) st_f32_16(sDQ_w0r1(), T, dq_cur);
        __syncthreads();
        if (w == 0 && rl0) {
          mg_f32_2src(sDQ_r0(0), sDQ_r0(1), sDQ_bf16(ds, 0), T, st_r, st_c8, qv0, qv1);
        } else if (w == 1 && rl1) {
          mg_f32_16(sDQ_w0r1(), sDQ_bf16(ds, 1), T, st_r, st_c8, dq_cur, qv0, qv1);
        }
        fence_proxy_async();
        named_sync(1 + w, 128);
        if (T == 0) {
          if (w == 0 && rl0) {
            reduce_add_3d(&dqmap, sDQ_bf16(ds, 0), h * D, qt * BQ, g * KR);
            bulk_commit();
          } else if (w == 1 && rl1) {
            reduce_add_3d(&dqmap, sDQ_bf16(ds, 1), h * D, qt * BQ, g * KR + 1);
            bulk_commit();
          }
        }
        if ((w == 0 && rl0) || (w == 1 && rl1)) any_in = true;
        __syncthreads();
      }
      if (any_in && T == 0) bulk_wait_read<0>();
    }

    if (has_k) {
      const int leff_s = s_ctx[15];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int n = g * KR + r;
        if (n >= leff_s) continue;
        const bool rl = r ? rl1 : rl0;
        const int k0 = kt * 64 + k_base_t;
        const long rbase = static_cast<long>(n) * L + k0;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kc = k0 + 8 * hf;
          if (kc >= leff_s) continue;
          const bool kl = rl && (hf ? ko1 : ko0);
          uint32_t ink[4], inv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            ink[i] = kl ? pack2(dk[r][4 * i + 2 * hf], dk[r][4 * i + 2 * hf + 1]) : 0u;
            inv[i] = kl ? pack2(dv[r][4 * i + 2 * hf], dv[r][4 * i + 2 * hf + 1]) : 0u;
          }
          const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
          *reinterpret_cast<uint4*>(DK + off) = quad_transpose_m(ink, lane);
          *reinterpret_cast<uint4*>(DV + off) = quad_transpose_m(inv, lane);
        }
      }
    }
    __syncthreads();
  }
  const int leff_z = s_ctx[15];
  if (leff_z < L) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    const int n_dead_rows = L - leff_z;
    const long row_u4 = static_cast<long>(n_dead_rows) * L * (C / 8);
    for (long idx = static_cast<long>(blockIdx.x) * blockDim.x + tid; idx < row_u4;
         idx += static_cast<long>(gridDim.x) * blockDim.x) {
      reinterpret_cast<uint4*>(DK + static_cast<long>(leff_z) * L * C)[idx] = z;
      reinterpret_cast<uint4*>(DV + static_cast<long>(leff_z) * L * C)[idx] = z;
    }
    const int n_dead_cols = L - leff_z;
    const long col_u4 = static_cast<long>(leff_z) * n_dead_cols * (C / 8);
    const int row_stride_u4 = n_dead_cols * (C / 8);
    for (long idx = static_cast<long>(blockIdx.x) * blockDim.x + tid; idx < col_u4;
         idx += static_cast<long>(gridDim.x) * blockDim.x) {
      const int n = static_cast<int>(idx / row_stride_u4);
      const int rem = static_cast<int>(idx - static_cast<long>(n) * row_stride_u4);
      const int kc = leff_z + (rem / (C / 8));
      const int c8 = rem & (C / 8 - 1);
      const long off = (static_cast<long>(n) * L + kc) * C + c8 * 8;
      *reinterpret_cast<uint4*>(DK + off) = z;
      *reinterpret_cast<uint4*>(DV + off) = z;
    }
  }
  __syncthreads();
}

}  // namespace tc2::sm90a_fa3::b2_ws
