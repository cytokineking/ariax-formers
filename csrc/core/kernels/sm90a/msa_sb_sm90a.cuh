// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Hopper (sm_90a) Stream-B MSA Transition kernels (W14-7 — pruned to silicon winners):
//   1. sb_mt_fwd_2wg_kernel<SAVE_MASK, H_SPLIT> + sb_mt_reduce_fwd_kernel<H_SPLIT>:
//      - 2-warpgroup (256 threads, 96 KiB, 0 B spills) SS m64n32k16 GEMM1 + in-register
//        ReLU 1-bit mask + RS 2x m64n64k16 GEMM2 sharing sXn & sW1 across both WGs.
//      - Adaptive H_SPLIT=4 (M>=1152: halves partial FP32 traffic!) or H_SPLIT=8 (M<1152).
//   2. sb_mt_bwd_2wg_kernel<H_SPLIT> + sb_mt_reduce_ln_bwd_kernel<H_SPLIT, ADD_RES>:
//      - Matching 2-warpgroup SS m64n32k16 GEMM2^T + 1-bit mask + RS 2x m64n64k16 GEMM1^T
//        with deterministic [H_SPLIT, M, 256] FP32 partials (zero atomics, zero memsets).
//
// Note: mr_v2_pair_ln_proj_fwd_kernel (4 CTAs/SM, 2300 GB/s) and mr_v2_pair_ln_bwd_kernel
// (2675 GB/s = 89% D2D) strictly beat Hopper TMA+WGMMA and streaming .cs variants on
// randomized BF16 data (H100 700 W), so MR pair LN stays on the existing baseline kernels.
//
// Zero TC2_EXPORTs. Zero raw allocations. Zero cuBLAS calls.
#pragma once

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <mutex>

#include "../../abi/tc2_trunk_abi.h"

namespace tc2::trunk::sb_sm90a {

using bf = __nv_bfloat16;

static constexpr int kCm = 256;
static constexpr int kMsaH = 1024;
static constexpr int kMsaMaskWords = kMsaH / 32;  // 32 uint32/row
static constexpr int kMtSmemBytes = 96 * 1024;  // sXn/sDY(32K) + sW1(32K) + sW2(32K) (2 CTAs/SM)

inline const void* current_cu_context() noexcept {
  using Fn = CUresult(CUDAAPI*)(CUcontext*);
  static const Fn fn = []() noexcept -> Fn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    auto st = cudaGetDriverEntryPointByVersion(
        "cuCtxGetCurrent", &p, 12000, cudaEnableDefault, &qr);
#else
    auto st = cudaGetDriverEntryPoint(
        "cuCtxGetCurrent", &p, cudaEnableDefault, &qr);
#endif
    return (st == cudaSuccess && qr == cudaDriverEntryPointSuccess)
               ? reinterpret_cast<Fn>(p)
               : nullptr;
  }();
  if (!fn) return nullptr;
  CUcontext ctx = nullptr;
  return (fn(&ctx) == CUDA_SUCCESS) ? static_cast<const void*>(ctx) : nullptr;
}

template <typename Fn>
inline cudaError_t ensure_smem(Fn kernel, int bytes) noexcept {
  static std::mutex mtx;
  struct Entry { const void* fn; const void* ctx; int dev; int bytes; };
  static constexpr int kCap = 256;
  static Entry entries[kCap];
  static int n = 0;
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return e;
  const void* k = reinterpret_cast<const void*>(kernel);
  const void* ctx = current_cu_context();
  std::lock_guard<std::mutex> lk(mtx);
  if (ctx != nullptr) {
    for (int i = 0; i < n; ++i) {
      if (entries[i].fn == k && entries[i].dev == dev && entries[i].ctx == ctx && entries[i].bytes >= bytes) {
        return cudaSuccess;
      }
    }
  }
  e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (e != cudaSuccess) return e;
  if (ctx != nullptr) {
    for (int i = 0; i < n; ++i) {
      if (entries[i].fn == k && entries[i].dev == dev && entries[i].ctx == ctx) {
        entries[i].bytes = bytes;
        return cudaSuccess;
      }
    }
    if (n < kCap) entries[n++] = {k, ctx, dev, bytes};
  }
  return cudaSuccess;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

__device__ __forceinline__ uint32_t sa(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int swz64(int row, int c8) { return row * 8 + (c8 ^ (row & 7)); }
__device__ __forceinline__ int swz32(int row, int c4) { return row * 4 + (c4 ^ ((row >> 1) & 3)); }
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
__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}
__device__ __forceinline__ bool seq_ok(int i, const uint8_t* __restrict__ seq_mask) {
  return (seq_mask == nullptr) || (seq_mask[i] != 0u);
}
__device__ __forceinline__ void cp16_z(uint32_t dst, const void* src, bool pred) {
  const uint32_t sb = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sb) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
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
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t swz) {
  uint64_t d = static_cast<uint64_t>((saddr >> 4) & 0x3fffu);
  d |= static_cast<uint64_t>((lbo >> 4) & 0x3fffu) << 16;
  d |= static_cast<uint64_t>((sbo >> 4) & 0x3fffu) << 32;
  d |= static_cast<uint64_t>(swz & 3u) << 62;
  return d;
}

#define SB90_D4(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3])
#define SB90_D8(b) SB90_D4(b), SB90_D4(b+4)
#define SB90_D16(b) SB90_D8(b), SB90_D8(b+8)
#define SB90_D32(b) SB90_D16(b), SB90_D16(b+16)
#define SB90_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define SB90_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"

template <int TA, int TB, int SD>
__device__ __forceinline__ void wg_n32_ss(float (&d)[16], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " SB90_L16 ", %16, %17, %18, 1, 1, %19, %20;\n"
               : SB90_D16(0) : "l"(a), "l"(b), "n"(SD), "n"(TA), "n"(TB));
}
template <int TB, int SD>
__device__ __forceinline__ void wg_n64_rs(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " SB90_L32 ", {%32,%33,%34,%35}, %36, %37, 1, 1, %38;\n"
               : SB90_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "n"(SD), "n"(TB));
}

#undef SB90_L32
#undef SB90_L16
#undef SB90_D32
#undef SB90_D16
#undef SB90_D8
#undef SB90_D4

#endif  // __CUDA_ARCH__ == 900

// ============================================================================
// 1A. 2-WG MT Forward (256 threads, 96 KiB, 0 B spills, N_SPLIT=1)
//     Grid: (ceil(M / 64), H_SPLIT), Block: 256 threads (2 WGs sharing sXn & sW1).
// ============================================================================
template <bool SAVE_MASK, int H_SPLIT>
__global__ void __launch_bounds__(256, 2)
sb_mt_fwd_2wg_kernel(
    const bf* __restrict__ m_in,           // [M, 256]
    const float* __restrict__ ln_scale,    // [256]
    const float* __restrict__ ln_offset,   // [256]
    const bf* __restrict__ w1,             // [256, 1024]
    const float* __restrict__ b1,          // [1024]
    const bf* __restrict__ w2,             // [1024, 256]
    float* __restrict__ y_f32,             // [H_SPLIT, M, 256]
    uint32_t* __restrict__ relu_mask_u32,  // [M, 32] or nullptr
    const uint8_t* __restrict__ seq_mask,
    int L, int M, float eps, int64_t part_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  static_assert(H_SPLIT == 4 || H_SPLIT == 8, "H_SPLIT must be 4 or 8");
  constexpr int kHPerCta = kMsaH / H_SPLIT;
  constexpr int kHS = kHPerCta / 32;

  extern __shared__ __align__(1024) unsigned char raw[];
  uint4* sXn = reinterpret_cast<uint4*>(raw);           // 32 KiB [4][64, 64] SWIZZLE_128B
  uint4* sW1 = reinterpret_cast<uint4*>(raw + 32768u);  // 32 KiB [2][256, 32] SWIZZLE_64B
  uint4* sW2 = reinterpret_cast<uint4*>(raw + 65536u);  // 32 KiB [2][4][32, 64] SWIZZLE_128B

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int ltid = tid & 127;
  const int warp_id = ltid >> 5;
  const int lane = ltid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = blockIdx.x * 64;
  const int h_cta = blockIdx.y * kHPerCta;
  const int n_wg = wg_id * 128;
  const int rlo = r0 + warp_id * 16 + g;
  const int rhi = rlo + 8;
  const bool vlo = (rlo < M) && seq_ok(rlo % L, seq_mask);
  const bool vhi = (rhi < M) && seq_ok(rhi % L, seq_mask);

  for (int rl = (tid >> 5); rl < 64; rl += 8) {
    const int rg = r0 + rl;
    const bool ok = (rg < M) && seq_ok(rg % L, seq_mask);
    float vals[8];
    float sum = 0.0f;
    if (!ok) {
      #pragma unroll
      for (int e = 0; e < 8; ++e) vals[e] = 0.0f;
    } else {
      const uint4 xv = *reinterpret_cast<const uint4*>(
          m_in + static_cast<int64_t>(rg) * kCm + lane * 8);
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        vals[e] = ((e & 1) == 0) ? bf_lo(xp[e >> 1]) : bf_hi(xp[e >> 1]);
        sum += vals[e];
      }
    }
    const float mean = warp_sum(sum) * (1.0f / 256.0f);
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
    const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
    uint32_t out[4] = {0u, 0u, 0u, 0u};
    if (ok) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = lane * 8 + q * 2;
        out[q] = pack2(
            vals[q * 2 + 0] * rstd * __ldg(ln_scale + c) + __ldg(ln_offset + c),
            vals[q * 2 + 1] * rstd * __ldg(ln_scale + c + 1) + __ldg(ln_offset + c + 1));
      }
    }
    sXn[(lane >> 3) * 512 + swz64(rl, lane & 7)] = make_uint4(out[0], out[1], out[2], out[3]);
  }

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);
  auto issue_w1 = [&](int buf, int h0) {
    uint4* dst = sW1 + buf * 1024;
    const int n8b = h0 >> 3;
    #pragma unroll
    for (int idx = tid; idx < 256 * 4; idx += 256) {
      const int k = idx >> 2;
      const int n8 = idx & 3;
      cp16(sa(dst + swz32(k, n8)), w1_g4 + static_cast<int64_t>(k) * (kMsaH / 8) + n8b + n8);
    }
    cp_commit();
  };
  issue_w1(0, h_cta);
  cp_wait<0>();
  fence_async();
  __syncthreads();

  float acc_y[64];
  #pragma unroll
  for (int q = 0; q < 64; ++q) acc_y[q] = 0.0f;
  const uint32_t xnb[4] = {sa(sXn), sa(sXn + 512), sa(sXn + 1024), sa(sXn + 1536)};

  #pragma unroll 1
  for (int hs = 0; hs < kHS; ++hs) {
    const int st = hs & 1;
    const int h0 = h_cta + hs * 32;
    uint4* sw1c = sW1 + st * 1024;
    uint4* sw2c = sW2 + st * 1024;
    #pragma unroll
    for (int idx = tid; idx < 32 * 32; idx += 256) {
      const int k = idx >> 5;
      const int c8 = idx & 31;
      cp16(sa(sw2c + (c8 >> 3) * 256 + swz64(k, c8 & 7)),
           w2_g4 + static_cast<int64_t>(h0 + k) * (kCm / 8) + c8);
    }
    cp_commit();

    float ah[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) ah[i] = 0.0f;
    const uint32_t w1b = sa(sw1c);
    wg_fence();
    #pragma unroll
    for (int k16 = 0; k16 < 16; ++k16) {
      const uint64_t da = gdesc(xnb[k16 >> 2] + static_cast<uint32_t>((k16 & 3) * 32), 16u, 1024u, 1u);
      const uint64_t db = gdesc(w1b + static_cast<uint32_t>(k16 * 1024), 16u, 512u, 2u);
      if (k16 == 0) wg_n32_ss<0, 1, 0>(ah, da, db);
      else          wg_n32_ss<0, 1, 1>(ah, da, db);
    }
    wg_commit();
    wg_wait<0>();

    uint32_t ha[2][4];
    uint32_t ml = 0u, mh = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = h0 + j * 8 + 2 * t;
      const float bv0 = rbf(__ldg(b1 + c0));
      const float bv1 = rbf(__ldg(b1 + c0 + 1));
      const float p0 = rbf(rbf(ah[j * 4 + 0]) + bv0);
      const float p1 = rbf(rbf(ah[j * 4 + 1]) + bv1);
      const float p2 = rbf(rbf(ah[j * 4 + 2]) + bv0);
      const float p3 = rbf(rbf(ah[j * 4 + 3]) + bv1);
      const uint32_t a0 = (p0 > 0.0f) ? 1u : 0u;
      const uint32_t a1 = (p1 > 0.0f) ? 1u : 0u;
      const uint32_t a2 = (p2 > 0.0f) ? 1u : 0u;
      const uint32_t a3 = (p3 > 0.0f) ? 1u : 0u;
      if constexpr (SAVE_MASK) {
        if (wg_id == 0) {
          const int sh = j * 8 + 2 * t;
          ml |= (a0 << sh) | (a1 << (sh + 1));
          mh |= (a2 << sh) | (a3 << (sh + 1));
        }
      }
      const int kt = j >> 1;
      const uint32_t lo2 = pack2(a0 ? p0 : 0.0f, a1 ? p1 : 0.0f);
      const uint32_t hi2 = pack2(a2 ? p2 : 0.0f, a3 ? p3 : 0.0f);
      if ((j & 1) == 0) { ha[kt][0] = lo2; ha[kt][1] = hi2; }
      else              { ha[kt][2] = lo2; ha[kt][3] = hi2; }
    }
    if constexpr (SAVE_MASK) {
      if (wg_id == 0) {
        ml |= __shfl_xor_sync(0xffffffffu, ml, 1);
        ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
        mh |= __shfl_xor_sync(0xffffffffu, mh, 1);
        mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
        if (t == 0) {
          const int wc = h0 >> 5;
          if (rlo < M) relu_mask_u32[static_cast<int64_t>(rlo) * kMsaMaskWords + wc] = vlo ? ml : 0u;
          if (rhi < M) relu_mask_u32[static_cast<int64_t>(rhi) * kMsaMaskWords + wc] = vhi ? mh : 0u;
        }
      }
    }

    cp_wait<0>();
    fence_async();
    __syncthreads();
    if (hs + 1 < kHS) issue_w1(st ^ 1, h_cta + (hs + 1) * 32);

    const uint32_t w2p0 = sa(sw2c + wg_id * 512);
    const uint32_t w2p1 = w2p0 + 4096u;
    float (&ay0)[32] = *reinterpret_cast<float (*)[32]>(&acc_y[0]);
    float (&ay1)[32] = *reinterpret_cast<float (*)[32]>(&acc_y[32]);
    wg_fence();
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const uint32_t off = static_cast<uint32_t>(kt * 2048);
      wg_n64_rs<1, 1>(ay0, ha[kt], gdesc(w2p0 + off, 16u, 1024u, 1u));
      wg_n64_rs<1, 1>(ay1, ha[kt], gdesc(w2p1 + off, 16u, 1024u, 1u));
    }
    wg_commit();
    if (hs + 1 < kHS) {
      cp_wait<0>();
      fence_async();
      __syncthreads();
    }
  }
  wg_wait<0>();

  const int64_t pb = static_cast<int64_t>(blockIdx.y) * part_stride;
  #pragma unroll
  for (int q = 0; q < 16; ++q) {
    const int c = n_wg + q * 8 + 2 * t;
    if (rlo < M) {
      *reinterpret_cast<float2*>(y_f32 + pb + static_cast<int64_t>(rlo) * kCm + c) =
          vlo ? make_float2(acc_y[q * 4 + 0], acc_y[q * 4 + 1]) : make_float2(0.0f, 0.0f);
    }
    if (rhi < M) {
      *reinterpret_cast<float2*>(y_f32 + pb + static_cast<int64_t>(rhi) * kCm + c) =
          vhi ? make_float2(acc_y[q * 4 + 2], acc_y[q * 4 + 3]) : make_float2(0.0f, 0.0f);
    }
  }
#else
  (void)m_in; (void)ln_scale; (void)ln_offset; (void)w1; (void)b1; (void)w2;
  (void)y_f32; (void)relu_mask_u32; (void)seq_mask; (void)L; (void)M; (void)eps; (void)part_stride;
#endif
}

template <int H_SPLIT>
__global__ void sb_mt_reduce_fwd_kernel(
    const bf* __restrict__ m_in,
    const float* __restrict__ y_f32,
    const float* __restrict__ bias,
    bf* __restrict__ m_out,
    const uint8_t* __restrict__ seq_mask,
    int L, int M, bool add_res, int64_t part_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  const int64_t i4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(M) * kCm;
  if (i4 * 4 >= total) return;
  const int row = static_cast<int>((i4 * 4) >> 8);
  const int c = static_cast<int>((i4 * 4) & 255);
  if (!seq_ok(row % L, seq_mask)) {
    *reinterpret_cast<uint2*>(m_out + i4 * 4) = make_uint2(0u, 0u);
    return;
  }
  float4 y4 = *reinterpret_cast<const float4*>(y_f32 + i4 * 4);
  #pragma unroll
  for (int s = 1; s < H_SPLIT; ++s) {
    const float4 p = *reinterpret_cast<const float4*>(
        y_f32 + static_cast<int64_t>(s) * part_stride + i4 * 4);
    y4.x += p.x; y4.y += p.y; y4.z += p.z; y4.w += p.w;
  }
  const float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + c));
  float v0 = rbf(rbf(y4.x) + rbf(b4.x));
  float v1 = rbf(rbf(y4.y) + rbf(b4.y));
  float v2 = rbf(rbf(y4.z) + rbf(b4.z));
  float v3 = rbf(rbf(y4.w) + rbf(b4.w));
  if (add_res) {
    const uint2 r2 = *reinterpret_cast<const uint2*>(m_in + i4 * 4);
    v0 = bf_lo(r2.x) + v0; v1 = bf_hi(r2.x) + v1;
    v2 = bf_lo(r2.y) + v2; v3 = bf_hi(r2.y) + v3;
  }
  *reinterpret_cast<uint2*>(m_out + i4 * 4) = make_uint2(pack2(v0, v1), pack2(v2, v3));
#else
  (void)m_in; (void)y_f32; (void)bias; (void)m_out; (void)seq_mask;
  (void)L; (void)M; (void)add_res; (void)part_stride;
#endif
}

// ============================================================================
// 1B. 2-WG MT Backward (256 threads, 96 KiB, 0 B spills, N_SPLIT=1)
//     Grid: (ceil(M / 64), H_SPLIT), Block: 256 threads.
// ============================================================================
template <int H_SPLIT>
__global__ void __launch_bounds__(256, 2)
sb_mt_bwd_2wg_kernel(
    const bf* __restrict__ dm_out,               // [M, 256]
    const bf* __restrict__ w1,                   // [256, 1024]
    const bf* __restrict__ w2,                   // [1024, 256]
    const uint32_t* __restrict__ relu_mask_u32,  // [M, 32]
    float* __restrict__ dmn_f32,                 // [H_SPLIT, M, 256]
    const uint8_t* __restrict__ seq_mask,
    int L, int M, int64_t part_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  static_assert(H_SPLIT == 4 || H_SPLIT == 8, "H_SPLIT must be 4 or 8");
  constexpr int kHPerCta = kMsaH / H_SPLIT;
  constexpr int kHS = kHPerCta / 32;

  extern __shared__ __align__(1024) unsigned char raw[];
  uint4* sDY = reinterpret_cast<uint4*>(raw);           // 32 KiB [4][64, 64] SWIZZLE_128B
  uint4* sW2 = reinterpret_cast<uint4*>(raw + 32768u);  // 32 KiB [2][4][32, 64] SWIZZLE_128B
  uint4* sW1 = reinterpret_cast<uint4*>(raw + 65536u);  // 32 KiB [2][4][64, 32] SWIZZLE_64B

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int ltid = tid & 127;
  const int warp_id = ltid >> 5;
  const int lane = ltid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = blockIdx.x * 64;
  const int h_cta = blockIdx.y * kHPerCta;
  const int n_wg = wg_id * 128;
  const int rlo = r0 + warp_id * 16 + g;
  const int rhi = rlo + 8;
  const bool vlo = (rlo < M) && seq_ok(rlo % L, seq_mask);
  const bool vhi = (rhi < M) && seq_ok(rhi % L, seq_mask);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);
  #pragma unroll
  for (int idx = tid; idx < 64 * 32; idx += 256) {
    const int r = idx >> 5;
    const int c8 = idx & 31;
    const int rg = r0 + r;
    const bool ok = (rg < M) && seq_ok(rg % L, seq_mask);
    cp16_z(sa(sDY + (c8 >> 3) * 512 + swz64(r, c8 & 7)),
           dm_out + static_cast<int64_t>(ok ? rg : 0) * kCm + c8 * 8, ok);
  }
  auto issue_w2 = [&](int buf, int h0) {
    uint4* dst = sW2 + buf * 1024;
    #pragma unroll
    for (int idx = tid; idx < 32 * 32; idx += 256) {
      const int h = idx >> 5;
      const int c8 = idx & 31;
      cp16(sa(dst + (c8 >> 3) * 256 + swz64(h, c8 & 7)),
           w2_g4 + static_cast<int64_t>(h0 + h) * (kCm / 8) + c8);
    }
    cp_commit();
  };
  issue_w2(0, h_cta);
  cp_wait<0>();
  fence_async();
  __syncthreads();

  float acc_dx[64];
  #pragma unroll
  for (int q = 0; q < 64; ++q) acc_dx[q] = 0.0f;
  const uint32_t dyb[4] = {sa(sDY), sa(sDY + 512), sa(sDY + 1024), sa(sDY + 1536)};

  #pragma unroll 1
  for (int hs = 0; hs < kHS; ++hs) {
    const int st = hs & 1;
    const int h0 = h_cta + hs * 32;
    uint4* sw2c = sW2 + st * 1024;
    uint4* sw1c = sW1 + st * 1024;
    const int h8b = h0 >> 3;
    #pragma unroll
    for (int idx = tid; idx < 256 * 4; idx += 256) {
      const int c = idx >> 2;
      const int h8 = idx & 3;
      cp16(sa(sw1c + (c >> 6) * 256 + swz32(c & 63, h8)),
           w1_g4 + static_cast<int64_t>(c) * (kMsaH / 8) + h8b + h8);
    }
    cp_commit();

    float adh[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) adh[i] = 0.0f;
    const uint32_t w2b[4] = {sa(sw2c), sa(sw2c + 256), sa(sw2c + 512), sa(sw2c + 768)};
    wg_fence();
    #pragma unroll
    for (int k16 = 0; k16 < 16; ++k16) {
      const uint32_t off = static_cast<uint32_t>((k16 & 3) * 32);
      const uint64_t da = gdesc(dyb[k16 >> 2] + off, 16u, 1024u, 1u);
      const uint64_t db = gdesc(w2b[k16 >> 2] + off, 16u, 1024u, 1u);
      if (k16 == 0) wg_n32_ss<0, 0, 0>(adh, da, db);
      else          wg_n32_ss<0, 0, 1>(adh, da, db);
    }
    wg_commit();
    wg_wait<0>();

    const int wc = h0 >> 5;
    const uint32_t ml = vlo ? __ldg(relu_mask_u32 + static_cast<int64_t>(rlo) * kMsaMaskWords + wc) : 0u;
    const uint32_t mh = vhi ? __ldg(relu_mask_u32 + static_cast<int64_t>(rhi) * kMsaMaskWords + wc) : 0u;
    uint32_t dha[2][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int sh = j * 8 + 2 * t;
      const uint32_t lo2 = pack2(
          ((ml >> sh) & 1u) ? rbf(adh[j * 4 + 0]) : 0.0f,
          ((ml >> (sh + 1)) & 1u) ? rbf(adh[j * 4 + 1]) : 0.0f);
      const uint32_t hi2 = pack2(
          ((mh >> sh) & 1u) ? rbf(adh[j * 4 + 2]) : 0.0f,
          ((mh >> (sh + 1)) & 1u) ? rbf(adh[j * 4 + 3]) : 0.0f);
      const int kt = j >> 1;
      if ((j & 1) == 0) { dha[kt][0] = lo2; dha[kt][1] = hi2; }
      else              { dha[kt][2] = lo2; dha[kt][3] = hi2; }
    }

    cp_wait<0>();
    fence_async();
    __syncthreads();
    if (hs + 1 < kHS) issue_w2(st ^ 1, h_cta + (hs + 1) * 32);

    const uint32_t w1p0 = sa(sw1c + wg_id * 512);
    const uint32_t w1p1 = w1p0 + 4096u;
    float (&ax0)[32] = *reinterpret_cast<float (*)[32]>(&acc_dx[0]);
    float (&ax1)[32] = *reinterpret_cast<float (*)[32]>(&acc_dx[32]);
    wg_fence();
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const uint32_t off = static_cast<uint32_t>(kt * 32);
      wg_n64_rs<0, 1>(ax0, dha[kt], gdesc(w1p0 + off, 16u, 512u, 2u));
      wg_n64_rs<0, 1>(ax1, dha[kt], gdesc(w1p1 + off, 16u, 512u, 2u));
    }
    wg_commit();
    if (hs + 1 < kHS) {
      cp_wait<0>();
      fence_async();
      __syncthreads();
    }
  }
  wg_wait<0>();

  const int64_t pb = static_cast<int64_t>(blockIdx.y) * part_stride;
  #pragma unroll
  for (int q = 0; q < 16; ++q) {
    const int c = n_wg + q * 8 + 2 * t;
    if (rlo < M) {
      *reinterpret_cast<float2*>(dmn_f32 + pb + static_cast<int64_t>(rlo) * kCm + c) =
          vlo ? make_float2(acc_dx[q * 4 + 0], acc_dx[q * 4 + 1]) : make_float2(0.0f, 0.0f);
    }
    if (rhi < M) {
      *reinterpret_cast<float2*>(dmn_f32 + pb + static_cast<int64_t>(rhi) * kCm + c) =
          vhi ? make_float2(acc_dx[q * 4 + 2], acc_dx[q * 4 + 3]) : make_float2(0.0f, 0.0f);
    }
  }
#else
  (void)dm_out; (void)w1; (void)w2; (void)relu_mask_u32; (void)dmn_f32;
  (void)seq_mask; (void)L; (void)M; (void)part_stride;
#endif
}

template <int H_SPLIT, bool ADD_RES>
__global__ void sb_mt_reduce_ln_bwd_kernel(
    const bf* __restrict__ x,
    const float* __restrict__ dmn_f32,
    const bf* __restrict__ dy_res,
    bf* __restrict__ dx_out,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ seq_mask,
    int L, int num_rows, float eps, int64_t part_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= num_rows) return;
  const int lane = threadIdx.x & 31;
  const int64_t row_off = static_cast<int64_t>(row) * kCm + lane * 8;
  if (!seq_ok(row % L, seq_mask)) {
    *reinterpret_cast<uint4*>(dx_out + row_off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const uint4 xv = *reinterpret_cast<const uint4*>(x + row_off);
  const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
  float4 d0 = *reinterpret_cast<const float4*>(dmn_f32 + row_off);
  float4 d1 = *reinterpret_cast<const float4*>(dmn_f32 + row_off + 4);
  #pragma unroll
  for (int ps = 1; ps < H_SPLIT; ++ps) {
    const float* base = dmn_f32 + static_cast<int64_t>(ps) * part_stride + row_off;
    const float4 p0 = *reinterpret_cast<const float4*>(base);
    const float4 p1 = *reinterpret_cast<const float4*>(base + 4);
    d0.x += p0.x; d0.y += p0.y; d0.z += p0.z; d0.w += p0.w;
    d1.x += p1.x; d1.y += p1.y; d1.z += p1.z; d1.w += p1.w;
  }
  const float dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
  float vals[8], g_s[8];
  float sum = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float v = ((e & 1) == 0) ? bf_lo(xp[e >> 1]) : bf_hi(xp[e >> 1]);
    vals[e] = v;
    sum += v;
    g_s[e] = rbf(dv[e]) * __ldg(scale + lane * 8 + e);
  }
  const float mean = warp_sum(sum) * (1.0f / 256.0f);
  float var = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
  const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
  float c1 = 0.0f, c2 = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float xh = vals[e] * rstd;
    vals[e] = xh;
    c1 += g_s[e];
    c2 += g_s[e] * xh;
  }
  c1 = warp_sum(c1) * (1.0f / 256.0f);
  c2 = warp_sum(c2) * (1.0f / 256.0f);
  const uint4 rv = ADD_RES ? *reinterpret_cast<const uint4*>(dy_res + row_off) : make_uint4(0u, 0u, 0u, 0u);
  const uint32_t rp[4] = {rv.x, rv.y, rv.z, rv.w};
  float out[8];
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    float dx = rbf(rstd * (g_s[e] - c1 - vals[e] * c2));
    if constexpr (ADD_RES) {
      const float dr = ((e & 1) == 0) ? bf_lo(rp[e >> 1]) : bf_hi(rp[e >> 1]);
      dx = rbf(dr + dx);
    }
    out[e] = dx;
  }
  *reinterpret_cast<uint4*>(dx_out + row_off) = make_uint4(
      pack2(out[0], out[1]), pack2(out[2], out[3]),
      pack2(out[4], out[5]), pack2(out[6], out[7]));
#else
  (void)x; (void)dmn_f32; (void)dy_res; (void)dx_out; (void)scale;
  (void)seq_mask; (void)L; (void)num_rows; (void)eps; (void)part_stride;
#endif
}

}  // namespace tc2::trunk::sb_sm90a

// Strong extern "C" hidden entrypoints (implemented in msa_sb_sm90a_tu.cu; zero TC2_EXPORTs).
extern "C" {
bool tc2_sb_sm90_enabled() noexcept;
cudaError_t tc2_sb_sm90_warmup(int dev) noexcept;
Tc2Status tc2_sb_sm90_mt_fwd(
    cudaStream_t stream,
    const __nv_bfloat16* m_in,
    const float* ln_scale,
    const float* ln_offset,
    const __nv_bfloat16* w1,
    const float* b1,
    const __nv_bfloat16* w2,
    const float* b2,
    float* y_f32,
    __nv_bfloat16* m_out,
    uint32_t* relu_mask_u32,
    const uint8_t* seq_mask,
    int L, int M, float eps, bool add_res, int64_t part_stride) noexcept;
Tc2Status tc2_sb_sm90_mt_bwd(
    cudaStream_t stream,
    const __nv_bfloat16* m_in,
    const __nv_bfloat16* dm_out,
    const float* ln_scale,
    const __nv_bfloat16* w1,
    const __nv_bfloat16* w2,
    const uint32_t* relu_mask_u32,
    float* dmn_f32,
    __nv_bfloat16* dm_in,
    const uint8_t* seq_mask,
    int L, int M, float eps, bool add_res, int64_t part_stride) noexcept;
}  // extern "C"
