// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Hopper (sm_90a) WGMMA + Weight-Pinned Persistent + PDL kernels for
// C=64 TemplatePairStack PairTransition (64 -> 128 -> 64, no dropout).
// Cherry-picked strictly from verified W10B-COMMON-WGMMA winner:
//   - t64_pt_sm90_fwd_kernel (-29.8% @ 195, -36.9% @ 464, 0 B spills)
//   - t64_pt_sm90_bwd_kernel (-16.5% @ 195, -24.9% @ 464, 0 B spills)
// Zero TC2_EXPORTs. Zero raw allocations. Zero cuBLAS calls.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <atomic>
#include <mutex>

#include "../../abi/tc2_trunk_abi.h"
#include "../../core/tc2_l2_pdl.cuh"

namespace tc2_tmpl64_sm90_pt {

using bf = __nv_bfloat16;

static constexpr int kCt = 64;
static constexpr int kPtH = 128;
static constexpr int kPtMaskWords = kPtH / 32;  // 4
static constexpr float kInv64 = 1.0f / 64.0f;
static constexpr int kPt64Smem = 48 * 1024;  // W1(16) + W2(16) + X(16) = 48 KiB (+ ~1 KiB static)

static constexpr uint64_t a256(uint64_t n) noexcept { return (n + 255ULL) & ~255ULL; }

struct Pt64Lay {
  static constexpr uint64_t kLn = 0ULL;
  static constexpr uint64_t kW1 = kLn + a256(2ULL * 64ULL * 4ULL);
  static constexpr uint64_t kB1 = kW1 + a256(64ULL * 128ULL * 2ULL);
  static constexpr uint64_t kW2 = kB1 + a256(128ULL * 4ULL);
  static constexpr uint64_t kB2 = kW2 + a256(128ULL * 64ULL * 2ULL);
  static constexpr uint64_t kTotalBytes = kB2 + a256(64ULL * 4ULL);
};
static_assert(Pt64Lay::kTotalBytes == 34048ULL, "Pt64 weight size");

// Matches tc2_tmpl64::Tmpl64BlockWeightLayout::kPt (2*51712 + 2*42496 = 188416).
static constexpr uint64_t kBlkPtOffset = 188416ULL;

struct Pt64W {
  const float* ln_s;
  const float* ln_o;
  const bf* w1;
  const float* b1;
  const bf* w2;
  const float* b2;
};

inline Pt64W unpack_pt64(const uint8_t* p) noexcept {
  return {
      reinterpret_cast<const float*>(p + Pt64Lay::kLn),
      reinterpret_cast<const float*>(p + Pt64Lay::kLn) + kCt,
      reinterpret_cast<const bf*>(p + Pt64Lay::kW1),
      reinterpret_cast<const float*>(p + Pt64Lay::kB1),
      reinterpret_cast<const bf*>(p + Pt64Lay::kW2),
      reinterpret_cast<const float*>(p + Pt64Lay::kB2),
  };
}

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
        if (m < (1ULL << 32)) return {u, static_cast<uint32_t>(m), static_cast<uint32_t>(p - 32ULL)};
      }
    }
    return {u, 1u, 0u};
  }
  __device__ __forceinline__ uint32_t div_u(uint32_t ux, uint32_t& rem) const noexcept {
    uint32_t q;
    if (mult == 0u) { q = ux >> shift; rem = ux & (d - 1u); }
    else if (mult == 1u) { q = ux / d; rem = ux - q * d; }
    else { q = __umulhi(ux, mult) >> shift; rem = ux - q * d; }
    return q;
  }
};

inline int cached_sm_count(int dev) {
  static std::atomic<int> cache[64]{};
  if (dev >= 0 && dev < 64) {
    const int c = cache[dev].load(std::memory_order_relaxed);
    if (c > 0) return c;
  }
  int n = 0;
  if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
    return 132;
  }
  if (dev >= 0 && dev < 64) cache[dev].store(n, std::memory_order_relaxed);
  return n;
}

template <typename Fn>
inline cudaError_t ensure_smem(Fn kernel, int bytes) {
  static std::mutex mtx;
  struct Entry { const void* fn; int dev; int bytes; };
  static Entry entries[64];
  static int n = 0;
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return e;
  const void* k = reinterpret_cast<const void*>(kernel);
  std::lock_guard<std::mutex> lk(mtx);
  for (int i = 0; i < n; ++i) {
    if (entries[i].fn == k && entries[i].dev == dev && entries[i].bytes >= bytes) return cudaSuccess;
  }
  e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (e != cudaSuccess) return e;
  for (int i = 0; i < n; ++i) {
    if (entries[i].fn == k && entries[i].dev == dev) {
      entries[i].bytes = bytes;
      return cudaSuccess;
    }
  }
  if (n < 64) entries[n++] = {k, dev, bytes};
  return cudaSuccess;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

__device__ __forceinline__ uint32_t sa(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int swz64(int row, int c8) { return row * 8 + (c8 ^ (row & 7)); }
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ float rbf(float x) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;\n" : "=r"(r) : "f"(x));
  return __uint_as_float(r << 16);
}
__device__ __forceinline__ uint32_t add2_rn(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t max2_z(uint32_t a) {
  uint32_t r, z = 0u;
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(z));
  return r;
}
__device__ __forceinline__ uint32_t gt0_bit(uint32_t h16) {
  return (((h16 & 0xffffu) - 1u) < 0x7f80u) ? 1u : 0u;
}
__device__ __forceinline__ float shfl_sum4(float v) {
  const uint32_t m4 = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(m4, v, 1);
  v += __shfl_xor_sync(m4, v, 2);
  return v;
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16_z(uint32_t dst, const void* src, bool pred) {
  const uint32_t sb = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sb) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void fence_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t swz) {
  uint64_t d = static_cast<uint64_t>((saddr >> 4) & 0x3fffu);
  d |= static_cast<uint64_t>((lbo >> 4) & 0x3fffu) << 16;
  d |= static_cast<uint64_t>((sbo >> 4) & 0x3fffu) << 32;
  d |= static_cast<uint64_t>(swz & 3u) << 62;
  return d;
}
__device__ __forceinline__ uint64_t dk128(uint32_t s) { return gdesc(s, 16u, 1024u, 1u); }
__device__ __forceinline__ uint64_t dmn128(uint32_t s, uint32_t lbo = 16u) { return gdesc(s, lbo, 1024u, 1u); }

#define T64PT_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define T64PT_D16(b) T64PT_D8(b), T64PT_D8(b+8)
#define T64PT_D32(b) T64PT_D16(b), T64PT_D16(b+16)
#define T64PT_D64(b) T64PT_D32(b), T64PT_D32(b+32)
#define T64PT_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define T64PT_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int TA, int TB, int SD>
__device__ __forceinline__ void wg_n64_ss(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " T64PT_L32 ", %32, %33, %34, 1, 1, %35, %36;\n"
               : T64PT_D32(0) : "l"(a), "l"(b), "n"(SD), "n"(TA), "n"(TB));
}
template <int TB, int SD>
__device__ __forceinline__ void wg_n64_rs(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " T64PT_L32 ", {%32,%33,%34,%35}, %36, %37, 1, 1, %38;\n"
               : T64PT_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "n"(SD), "n"(TB));
}
template <int TA, int TB, int SD>
__device__ __forceinline__ void wg_n128_ss(float (&d)[64], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " T64PT_L64 ", %64, %65, %66, 1, 1, %67, %68;\n"
               : T64PT_D64(0) : "l"(a), "l"(b), "n"(SD), "n"(TA), "n"(TB));
}

#undef T64PT_L64
#undef T64PT_L32
#undef T64PT_D64
#undef T64PT_D32
#undef T64PT_D16
#undef T64PT_D8

__device__ __forceinline__ bool live_pair_fd(
    uint32_t r, uint32_t T, FastDiv fdL, const uint8_t* __restrict__ seq_mask) {
  if (r >= T) return false;
  if (!seq_mask) return true;
  uint32_t j = 0u;
  const uint32_t i = fdL.div_u(r, j);
  return seq_mask[i] != 0u && seq_mask[j] != 0u;
}

template <bool WRITE_ST>
__device__ __forceinline__ void ln64_inplace_256t(
    uint4* sX, const uint8_t* s_vrow, uint32_t rb, uint32_t T,
    const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    float eps, float* st_out, int tid) {
  const int r = tid >> 2;
  const int t = tid & 3;
  const bool valid = (s_vrow[r] != 0u);
  const uint32_t rg = rb + static_cast<uint32_t>(r);
  const uint4 a = sX[swz64(r, t)];
  const uint4 b = sX[swz64(r, t + 4)];
  float sum = bf_lo(a.x) + bf_hi(a.x) + bf_lo(a.y) + bf_hi(a.y) +
              bf_lo(a.z) + bf_hi(a.z) + bf_lo(a.w) + bf_hi(a.w) +
              bf_lo(b.x) + bf_hi(b.x) + bf_lo(b.y) + bf_hi(b.y) +
              bf_lo(b.z) + bf_hi(b.z) + bf_lo(b.w) + bf_hi(b.w);
  sum = shfl_sum4(sum);
  const float mean = valid ? (sum * kInv64) : 0.f;
  const uint32_t pa[4] = {a.x, a.y, a.z, a.w};
  const uint32_t pb[4] = {b.x, b.y, b.z, b.w};
  float vv = 0.f;
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float d0 = bf_lo(pa[q]) - mean, d1 = bf_hi(pa[q]) - mean;
    const float d2 = bf_lo(pb[q]) - mean, d3 = bf_hi(pb[q]) - mean;
    vv += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
  }
  vv = shfl_sum4(vv);
  const float rstd = valid ? rsqrtf(vv * kInv64 + eps) : 0.f;
  if constexpr (WRITE_ST) {
    if (t == 0 && st_out && rg < T) {
      *reinterpret_cast<float2*>(st_out + static_cast<size_t>(rg) * 2) =
          valid ? make_float2(mean, rstd) : make_float2(0.f, 0.f);
    }
  }
  const float4* g4 = reinterpret_cast<const float4*>(ln_s);
  const float4* o4 = reinterpret_cast<const float4*>(ln_o);
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const uint4 cur = (u == 0) ? a : b;
    const uint32_t pc[4] = {cur.x, cur.y, cur.z, cur.w};
    const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
    const float4 o0 = __ldg(o4 + c8 * 2 + 0), o1 = __ldg(o4 + c8 * 2 + 1);
    const float gv[8] = {rbf(g0.x), rbf(g0.y), rbf(g0.z), rbf(g0.w), rbf(g1.x), rbf(g1.y), rbf(g1.z), rbf(g1.w)};
    const float ov[8] = {rbf(o0.x), rbf(o0.y), rbf(o0.z), rbf(o0.w), rbf(o1.x), rbf(o1.y), rbf(o1.z), rbf(o1.w)};
    uint32_t out[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      out[q] = valid
          ? pack2((bf_lo(pc[q]) - mean) * rstd * gv[2 * q] + ov[2 * q],
                  (bf_hi(pc[q]) - mean) * rstd * gv[2 * q + 1] + ov[2 * q + 1])
          : 0u;
    }
    sX[swz64(r, c8)] = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

template <bool ADD_RES, bool ADD_DZ>
__device__ __forceinline__ void ln64_bwd_256t(
    const uint4* sDX, const bf* __restrict__ z_in, const bf* __restrict__ dy_res,
    bf* __restrict__ dz_in, const uint8_t* s_vrow,
    const float* __restrict__ st_in, const float* __restrict__ ln_s,
    uint32_t rb, uint32_t T, float eps, int tid) {
  const int c8 = tid & 7;
  const int r0 = tid >> 3;
  const uint32_t m8 = 0xffu << (tid & 24u);
  const float4 g0 = __ldg(reinterpret_cast<const float4*>(ln_s) + c8 * 2 + 0);
  const float4 g1 = __ldg(reinterpret_cast<const float4*>(ln_s) + c8 * 2 + 1);
  const float gv[8] = {rbf(g0.x), rbf(g0.y), rbf(g0.z), rbf(g0.w), rbf(g1.x), rbf(g1.y), rbf(g1.z), rbf(g1.w)};
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int rr = r0 + pass * 32;
    const uint32_t rg = rb + static_cast<uint32_t>(rr);
    if (rg >= T) continue;
    if (!s_vrow[rr]) {
      st_cs_u4(dz_in + static_cast<size_t>(rg) * kCt + c8 * 8, make_uint4(0u, 0u, 0u, 0u));
      continue;
    }
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCt) + c8);
    const uint4 dv = sDX[swz64(rr, c8)];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    float xf[8], gs[8];
    float mean = 0.f, rstd = 0.f;
    if (st_in) {
      const float2 st = __ldg(reinterpret_cast<const float2*>(st_in + static_cast<size_t>(rg) * 2));
      mean = st.x; rstd = st.y;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        xf[e] = (((e & 1) == 0) ? bf_lo(xp[e >> 1]) : bf_hi(xp[e >> 1])) - mean;
        gs[e] = (((e & 1) == 0) ? bf_lo(dp[e >> 1]) : bf_hi(dp[e >> 1])) * gv[e];
      }
    } else {
      float sum = 0.f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        xf[e] = ((e & 1) == 0) ? bf_lo(xp[e >> 1]) : bf_hi(xp[e >> 1]);
        sum += xf[e];
        gs[e] = (((e & 1) == 0) ? bf_lo(dp[e >> 1]) : bf_hi(dp[e >> 1])) * gv[e];
      }
      sum += __shfl_xor_sync(m8, sum, 1); sum += __shfl_xor_sync(m8, sum, 2); sum += __shfl_xor_sync(m8, sum, 4);
      mean = sum * kInv64;
      float var = 0.f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
      var += __shfl_xor_sync(m8, var, 1); var += __shfl_xor_sync(m8, var, 2); var += __shfl_xor_sync(m8, var, 4);
      rstd = rsqrtf(var * kInv64 + eps);
    }
    float c1 = 0.f, c2 = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { const float xh = xf[e] * rstd; xf[e] = xh; c1 += gs[e]; c2 += gs[e] * xh; }
    c1 += __shfl_xor_sync(m8, c1, 1); c1 += __shfl_xor_sync(m8, c1, 2); c1 += __shfl_xor_sync(m8, c1, 4);
    c2 += __shfl_xor_sync(m8, c2, 1); c2 += __shfl_xor_sync(m8, c2, 2); c2 += __shfl_xor_sync(m8, c2, 4);
    c1 *= kInv64; c2 *= kInv64;
    float out_f[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) out_f[e] = rstd * (gs[e] - c1 - xf[e] * c2);
    if constexpr (ADD_RES) {
      const uint4 rv = __ldg(reinterpret_cast<const uint4*>(dy_res + static_cast<size_t>(rg) * kCt) + c8);
      const uint32_t rp[4] = {rv.x, rv.y, rv.z, rv.w};
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        out_f[2 * q]     += bf_lo(rp[q]);
        out_f[2 * q + 1] += bf_hi(rp[q]);
      }
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + static_cast<size_t>(rg) * kCt + c8 * 8);
      const uint32_t pp[4] = {pv.x, pv.y, pv.z, pv.w};
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        out_f[2 * q]     += bf_lo(pp[q]);
        out_f[2 * q + 1] += bf_hi(pp[q]);
      }
    }
    uint4 out4;
    out4.x = pack2(out_f[0], out_f[1]);
    out4.y = pack2(out_f[2], out_f[3]);
    out4.z = pack2(out_f[4], out_f[5]);
    out4.w = pack2(out_f[6], out_f[7]);
    st_cs_u4(dz_in + static_cast<size_t>(rg) * kCt + c8 * 8, out4);
  }
}

#endif  // __CUDA_ARCH__ == 900

template <bool SAVE_MASK, bool ADD_RES, bool ENABLE_PDL>
__global__ void __launch_bounds__(256, 2)
t64_pt_sm90_fwd_kernel(
    const bf* __restrict__ z_in_base, int64_t z_in_stride_bf,
    bf* __restrict__ z_out_base, int64_t z_out_stride_bf,
    uint32_t* __restrict__ relu_base, int64_t relu_t_stride_u32,
    float* __restrict__ st_base, int64_t st_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    const bf* __restrict__ w1, const float* __restrict__ b1,
    const bf* __restrict__ w2, const float* __restrict__ b2,
    uint32_t T, FastDiv fdL, int N_tmpl, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  extern __shared__ __align__(1024) unsigned char raw[];
  uint4* sW1 = reinterpret_cast<uint4*>(raw);                  // 16 KiB (2 strips [64x64])
  uint4* sW2 = reinterpret_cast<uint4*>(raw + 16384u);         // 16 KiB (2 chunks [64x64])
  uint4* sX  = reinterpret_cast<uint4*>(raw + 32768u);         // 16 KiB (2 WGs x 64x64) -> 48 KiB
  __shared__ uint8_t s_vrow[128];
  __shared__ float s_b1[128], s_b2[64];

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int rlo = w_in * 16 + g, rhi = rlo + 8;

  const uint4* w14 = reinterpret_cast<const uint4*>(w1);
  const uint4* w24 = reinterpret_cast<const uint4*>(w2);
  #pragma unroll
  for (int i = tid; i < 64 * 16; i += 256) {
    const int k = i >> 4, n16 = i & 15;
    cp16(sa(sW1 + (n16 >> 3) * 512 + swz64(k, n16 & 7)), w14 + k * 16 + n16);
  }
  #pragma unroll
  for (int i = tid; i < 128 * 8; i += 256) {
    const int k = i >> 3, n8 = i & 7;
    cp16(sa(sW2 + (k >> 6) * 512 + swz64(k & 63, n8)), w24 + k * 8 + n8);
  }
  cp_commit();
  if (tid < 128) s_b1[tid] = rbf(__ldg(b1 + tid));
  if (tid < 64) s_b2[tid] = rbf(__ldg(b2 + tid));
  cp_wait<0>();
  fence_async();
  __syncthreads();

  tc2::trunk::l2_pdl::pdl_wait_if<ENABLE_PDL>();

  const uint32_t gr = (T + 127u) / 128u;
  const uint32_t total = gr * static_cast<uint32_t>(N_tmpl);
  for (uint32_t tile = blockIdx.x; tile < total; tile += gridDim.x) {
    const uint32_t ti = tile / gr, rb = (tile - ti * gr) * 128u;
    const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_stride_bf;
    bf* z_out = z_out_base + static_cast<int64_t>(ti) * z_out_stride_bf;
    uint32_t* relu = (SAVE_MASK && relu_base) ? (relu_base + static_cast<int64_t>(ti) * relu_t_stride_u32) : nullptr;
    float* st_out = (SAVE_MASK && st_base) ? (st_base + static_cast<int64_t>(ti) * st_t_stride_f32) : nullptr;

    if (tid < 128) s_vrow[tid] = live_pair_fd(rb + static_cast<uint32_t>(tid), T, fdL, seq_mask) ? 1u : 0u;
    __syncthreads();
    for (int i = tid; i < 128 * 8; i += 256) {
      const int r = i >> 3, c8 = i & 7;
      const bool ok = (s_vrow[r] != 0u);
      cp16_z(sa(sX + (r >> 6) * 512 + swz64(r & 63, c8)),
             reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(ok ? (rb + r) : 0u) * kCt) + c8, ok);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    ln64_inplace_256t<SAVE_MASK>(sX,       s_vrow,      rb,       T, ln_s, ln_o, eps, st_out, tid);
    ln64_inplace_256t<SAVE_MASK>(sX + 512, s_vrow + 64, rb + 64u, T, ln_s, ln_o, eps, st_out, tid);
    fence_async();
    __syncthreads();

    const uint32_t xb = sa(sX + wg * 512);
    const uint32_t w1b = sa(sW1);
    float ah[64];
    wg_fence();
    wg_n128_ss<0, 1, 0>(ah, dk128(xb + 0u),  dmn128(w1b + 0u,    8192u));
    wg_n128_ss<0, 1, 1>(ah, dk128(xb + 32u), dmn128(w1b + 2048u, 8192u));
    wg_n128_ss<0, 1, 1>(ah, dk128(xb + 64u), dmn128(w1b + 4096u, 8192u));
    wg_n128_ss<0, 1, 1>(ah, dk128(xb + 96u), dmn128(w1b + 6144u, 8192u));
    wg_commit();
    wg_wait<0>();

    const uint32_t rlo_g = rb + static_cast<uint32_t>(wg * 64 + rlo);
    const uint32_t rhi_g = rb + static_cast<uint32_t>(wg * 64 + rhi);
    const bool vlo = (s_vrow[wg * 64 + rlo] != 0u), vhi = (s_vrow[wg * 64 + rhi] != 0u);
    uint32_t ha[8][4];
    #pragma unroll
    for (int wc = 0; wc < 4; ++wc) {
      uint32_t ml = 0u, mh = 0u;
      #pragma unroll
      for (int j0 = 0; j0 < 4; ++j0) {
        const int j = wc * 4 + j0;
        const int col = j * 8 + 2 * t;
        const uint32_t bb = pack2(s_b1[col], s_b1[col + 1]);
        const uint32_t p_lo = add2_rn(pack2(ah[j * 4], ah[j * 4 + 1]), bb);
        const uint32_t p_hi = add2_rn(pack2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
        if constexpr (SAVE_MASK) {
          const int sh = j0 * 8 + 2 * t;
          ml |= (gt0_bit(p_lo) << sh) | (gt0_bit(p_lo >> 16) << (sh + 1));
          mh |= (gt0_bit(p_hi) << sh) | (gt0_bit(p_hi >> 16) << (sh + 1));
        }
        const int kt = j >> 1;
        if ((j & 1) == 0) { ha[kt][0] = max2_z(p_lo); ha[kt][1] = max2_z(p_hi); }
        else              { ha[kt][2] = max2_z(p_lo); ha[kt][3] = max2_z(p_hi); }
      }
      if constexpr (SAVE_MASK) {
        ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
        mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
        if (t == 0 && relu) {
          if (rlo_g < T) relu[static_cast<size_t>(rlo_g) * kPtMaskWords + wc] = vlo ? ml : 0u;
          if (rhi_g < T) relu[static_cast<size_t>(rhi_g) * kPtMaskWords + wc] = vhi ? mh : 0u;
        }
      }
    }

    const uint32_t w20 = sa(sW2), w21 = w20 + 8192u;
    float ay[32];
    wg_fence();
    wg_n64_rs<1, 0>(ay, ha[0], dmn128(w20 + 0u,    16u));
    wg_n64_rs<1, 1>(ay, ha[1], dmn128(w20 + 2048u, 16u));
    wg_n64_rs<1, 1>(ay, ha[2], dmn128(w20 + 4096u, 16u));
    wg_n64_rs<1, 1>(ay, ha[3], dmn128(w20 + 6144u, 16u));
    wg_n64_rs<1, 1>(ay, ha[4], dmn128(w21 + 0u,    16u));
    wg_n64_rs<1, 1>(ay, ha[5], dmn128(w21 + 2048u, 16u));
    wg_n64_rs<1, 1>(ay, ha[6], dmn128(w21 + 4096u, 16u));
    wg_n64_rs<1, 1>(ay, ha[7], dmn128(w21 + 6144u, 16u));
    wg_commit();
    wg_wait<0>();

    uint4* sXw = sX + wg * 512;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + 2 * t;
      const uint32_t bb = pack2(s_b2[col], s_b2[col + 1]);
      *(reinterpret_cast<uint32_t*>(&sXw[swz64(rlo, j)]) + t) = add2_rn(pack2(ay[j * 4], ay[j * 4 + 1]), bb);
      *(reinterpret_cast<uint32_t*>(&sXw[swz64(rhi, j)]) + t) = add2_rn(pack2(ay[j * 4 + 2], ay[j * 4 + 3]), bb);
    }
    __syncthreads();
    if (tile + gridDim.x >= total) tc2::trunk::l2_pdl::pdl_launch_dependents_if<ENABLE_PDL>();
    for (int i = tid; i < 128 * 8; i += 256) {
      const int r = i >> 3, c8 = i & 7;
      const uint32_t rg = rb + static_cast<uint32_t>(r);
      if (rg >= T) continue;
      if (!s_vrow[r]) {
        st_cs_u4(z_out + static_cast<size_t>(rg) * kCt + c8 * 8, make_uint4(0u, 0u, 0u, 0u));
        continue;
      }
      uint4 ov = sX[(r >> 6) * 512 + swz64(r & 63, c8)];
      if constexpr (ADD_RES) {
        const uint4 rv = __ldg(reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCt) + c8);
        ov.x = add2_rn(rv.x, ov.x); ov.y = add2_rn(rv.y, ov.y);
        ov.z = add2_rn(rv.z, ov.z); ov.w = add2_rn(rv.w, ov.w);
      }
      st_cs_u4(z_out + static_cast<size_t>(rg) * kCt + c8 * 8, ov);
    }
    __syncthreads();
  }
#else
  (void)z_in_base; (void)z_in_stride_bf; (void)z_out_base; (void)z_out_stride_bf;
  (void)relu_base; (void)relu_t_stride_u32; (void)st_base; (void)st_t_stride_f32;
  (void)seq_mask; (void)ln_s; (void)ln_o; (void)w1; (void)b1; (void)w2; (void)b2;
  (void)T; (void)fdL; (void)N_tmpl; (void)eps;
#endif
}

template <bool ADD_RES, bool ADD_DZ, bool ENABLE_PDL>
__global__ void __launch_bounds__(256, 2)
t64_pt_sm90_bwd_kernel(
    const bf* __restrict__ z_in_base, int64_t z_in_stride_bf,
    const bf* __restrict__ dy_base, int64_t dy_t_stride_bf,
    const uint32_t* __restrict__ relu_base, int64_t relu_t_stride_u32,
    const float* __restrict__ st_base, int64_t st_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const bf* __restrict__ w1, const bf* __restrict__ w2,
    bf* __restrict__ dz_base, int64_t dz_t_stride_bf,
    uint32_t T, FastDiv fdL, int N_tmpl, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  extern __shared__ __align__(1024) unsigned char raw[];
  uint4* sW2 = reinterpret_cast<uint4*>(raw);                  // 16 KiB: 2 strips [64_h, 64_c]
  uint4* sW1 = reinterpret_cast<uint4*>(raw + 16384u);         // 16 KiB: 2 chunks [64_c, 64_h]
  uint4* sDY = reinterpret_cast<uint4*>(raw + 32768u);         // 16 KiB: 2 WGs x 64x64 -> 48 KiB
  __shared__ uint8_t s_vrow[128];

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int rlo = w_in * 16 + g, rhi = rlo + 8;

  const uint4* w24 = reinterpret_cast<const uint4*>(w2);
  const uint4* w14 = reinterpret_cast<const uint4*>(w1);
  #pragma unroll
  for (int i = tid; i < 128 * 8; i += 256) {
    const int h = i >> 3, c8 = i & 7;
    cp16(sa(sW2 + (h >> 6) * 512 + swz64(h & 63, c8)), w24 + h * 8 + c8);
  }
  #pragma unroll
  for (int i = tid; i < 64 * 16; i += 256) {
    const int c = i >> 4, h16 = i & 15;
    cp16(sa(sW1 + (h16 >> 3) * 512 + swz64(c, h16 & 7)), w14 + c * 16 + h16);
  }
  cp_commit();
  cp_wait<0>();
  fence_async();
  __syncthreads();

  tc2::trunk::l2_pdl::pdl_wait_if<ENABLE_PDL>();

  const uint32_t gr = (T + 127u) / 128u;
  const uint32_t total = gr * static_cast<uint32_t>(N_tmpl);
  for (uint32_t tile = blockIdx.x; tile < total; tile += gridDim.x) {
    const uint32_t ti = tile / gr, rb = (tile - ti * gr) * 128u;
    const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_stride_bf;
    const bf* dy_in = dy_base + static_cast<int64_t>(ti) * dy_t_stride_bf;
    const uint32_t* relu = relu_base + static_cast<int64_t>(ti) * relu_t_stride_u32;
    const float* st_in = st_base ? (st_base + static_cast<int64_t>(ti) * st_t_stride_f32) : nullptr;
    bf* dz_in = dz_base + static_cast<int64_t>(ti) * dz_t_stride_bf;

    if (tid < 128) s_vrow[tid] = live_pair_fd(rb + static_cast<uint32_t>(tid), T, fdL, seq_mask) ? 1u : 0u;
    __syncthreads();
    for (int i = tid; i < 128 * 8; i += 256) {
      const int r = i >> 3, c8 = i & 7;
      const bool ok = (s_vrow[r] != 0u);
      cp16_z(sa(sDY + (r >> 6) * 512 + swz64(r & 63, c8)),
             reinterpret_cast<const uint4*>(dy_in + static_cast<size_t>(ok ? (rb + r) : 0u) * kCt) + c8, ok);
    }
    cp_commit();
    cp_wait<0>();
    fence_async();
    __syncthreads();

    const uint32_t dyb = sa(sDY + wg * 512);
    const uint32_t rlo_g = rb + static_cast<uint32_t>(wg * 64 + rlo);
    const uint32_t rhi_g = rb + static_cast<uint32_t>(wg * 64 + rhi);
    const bool vlo = (s_vrow[wg * 64 + rlo] != 0u), vhi = (s_vrow[wg * 64 + rhi] != 0u);
    const uint4 ml4 = vlo ? __ldg(reinterpret_cast<const uint4*>(relu + static_cast<size_t>(rlo_g) * kPtMaskWords)) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 mh4 = vhi ? __ldg(reinterpret_cast<const uint4*>(relu + static_cast<size_t>(rhi_g) * kPtMaskWords)) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t mla[4] = {ml4.x, ml4.y, ml4.z, ml4.w}, mha[4] = {mh4.x, mh4.y, mh4.z, mh4.w};

    uint32_t dha[8][4];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t w2b = sa(sW2 + half * 512);
      float dh[32];
      wg_fence();
      wg_n64_ss<0, 0, 0>(dh, dk128(dyb + 0u),  dk128(w2b + 0u));
      wg_n64_ss<0, 0, 1>(dh, dk128(dyb + 32u), dk128(w2b + 32u));
      wg_n64_ss<0, 0, 1>(dh, dk128(dyb + 64u), dk128(w2b + 64u));
      wg_n64_ss<0, 0, 1>(dh, dk128(dyb + 96u), dk128(w2b + 96u));
      wg_commit();
      wg_wait<0>();
      #pragma unroll
      for (int wc0 = 0; wc0 < 2; ++wc0) {
        const uint32_t ml = mla[half * 2 + wc0], mh = mha[half * 2 + wc0];
        #pragma unroll
        for (int kt0 = 0; kt0 < 2; ++kt0) {
          const int j0 = wc0 * 4 + kt0 * 2, j1 = j0 + 1;
          const int sh0 = kt0 * 16 + 2 * t, sh1 = sh0 + 8;
          const uint32_t kl0 = (((ml >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
          const uint32_t kh0 = (((mh >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
          const uint32_t kl1 = (((ml >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
          const uint32_t kh1 = (((mh >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
          const int kt = half * 4 + wc0 * 2 + kt0;
          dha[kt][0] = pack2(dh[j0 * 4], dh[j0 * 4 + 1]) & kl0;
          dha[kt][1] = pack2(dh[j0 * 4 + 2], dh[j0 * 4 + 3]) & kh0;
          dha[kt][2] = pack2(dh[j1 * 4], dh[j1 * 4 + 1]) & kl1;
          dha[kt][3] = pack2(dh[j1 * 4 + 2], dh[j1 * 4 + 3]) & kh1;
        }
      }
    }

    const uint32_t w10 = sa(sW1), w11 = w10 + 8192u;
    float ad[32];
    wg_fence();
    wg_n64_rs<0, 0>(ad, dha[0], dk128(w10 + 0u));
    wg_n64_rs<0, 1>(ad, dha[1], dk128(w10 + 32u));
    wg_n64_rs<0, 1>(ad, dha[2], dk128(w10 + 64u));
    wg_n64_rs<0, 1>(ad, dha[3], dk128(w10 + 96u));
    wg_n64_rs<0, 1>(ad, dha[4], dk128(w11 + 0u));
    wg_n64_rs<0, 1>(ad, dha[5], dk128(w11 + 32u));
    wg_n64_rs<0, 1>(ad, dha[6], dk128(w11 + 64u));
    wg_n64_rs<0, 1>(ad, dha[7], dk128(w11 + 96u));
    wg_commit();
    wg_wait<0>();

    uint4* sDXw = sDY + wg * 512;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      *(reinterpret_cast<uint32_t*>(&sDXw[swz64(rlo, j)]) + t) = pack2(ad[j * 4], ad[j * 4 + 1]);
      *(reinterpret_cast<uint32_t*>(&sDXw[swz64(rhi, j)]) + t) = pack2(ad[j * 4 + 2], ad[j * 4 + 3]);
    }
    __syncthreads();
    if (tile + gridDim.x >= total) tc2::trunk::l2_pdl::pdl_launch_dependents_if<ENABLE_PDL>();
    ln64_bwd_256t<ADD_RES, ADD_DZ>(sDY,       z_in, dy_in, dz_in, s_vrow,      st_in, ln_s, rb,       T, eps, tid);
    ln64_bwd_256t<ADD_RES, ADD_DZ>(sDY + 512, z_in, dy_in, dz_in, s_vrow + 64, st_in, ln_s, rb + 64u, T, eps, tid);
    __syncthreads();
  }
#else
  (void)z_in_base; (void)z_in_stride_bf; (void)dy_base; (void)dy_t_stride_bf;
  (void)relu_base; (void)relu_t_stride_u32; (void)st_base; (void)st_t_stride_f32;
  (void)seq_mask; (void)ln_s; (void)w1; (void)w2; (void)dz_base; (void)dz_t_stride_bf;
  (void)T; (void)fdL; (void)N_tmpl; (void)eps;
#endif
}

// Internal C++ entrypoints (implemented in template_c64_pt_sm90a_tu.cu; zero TC2_EXPORTs).
bool enabled() noexcept;
cudaError_t warmup(int dev) noexcept;
Tc2Status launch_fwd_batch(
    void* stream_v, int dev, const void* w_block_ptr, uint8_t add_res, uint8_t save,
    const void* z_in, int64_t z_in_t_stride_bf,
    void* z_out, int64_t z_out_t_stride_bf,
    const uint8_t* seq_mask,
    void* relu_1bit, int64_t relu_t_stride_u32,
    void* st_in, int64_t st_t_stride_f32,
    int L, int N_tmpl, float eps) noexcept;
Tc2Status launch_bwd_batch(
    void* stream_v, int dev, const void* w_block_ptr, uint8_t add_res, uint8_t add_dz,
    const void* z_in, int64_t z_in_t_stride_bf,
    const void* dy_in, int64_t dy_t_stride_bf,
    void* dz_in, int64_t dz_t_stride_bf,
    const uint8_t* seq_mask,
    const void* relu_1bit, int64_t relu_t_stride_u32,
    const void* st_in, int64_t st_t_stride_f32,
    int L, int N_tmpl, float eps) noexcept;

}  // namespace tc2_tmpl64_sm90_pt
