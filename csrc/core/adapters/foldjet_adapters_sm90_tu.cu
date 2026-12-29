// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0 AND MIT
// Typed, zero-ScratchPool, zero-cudaMalloc stream-ordered TriMul & TriAttn adapters for Hopper sm_90a.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "kernel_runtime.cuh"
#include "sm90_runtime.cuh"
#include "tc2_fj_capture_safe.cuh"

#include "../core/tc2_trunk_internal.hpp"
#include "../core/tc2_weight_layout.hpp"
#include "adapter_warmup.cuh"

// Extern declarations matching bindcraft/cuda_foldjet/{trimul,triattn}_sm90_*_tu.cu.
namespace tc2_sm90_tm {
cudaError_t warmup_k1k3();
cudaError_t warmup_b1();
cudaError_t warmup_b7();
int max_b7_clusters(int dev, cudaStream_t stream);
cudaError_t launch_k1(
    int L, float eps_in, bool emit_xn,
    const __nv_bfloat16* z, const uint8_t* mask_u8,
    const __nv_bfloat16* w1, const float* gi, const float* bi,
    const float* bg_bias, const float* bp_bias,
    __nv_bfloat16* planes, __nv_bfloat16* xn, cudaStream_t stream);
cudaError_t launch_k3(
    int L, float eps_out, bool add_res,
    const __nv_bfloat16* z, const uint8_t* mask_u8, const __nv_bfloat16* tri,
    const __nv_bfloat16* wo, const __nv_bfloat16* wgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias,
    __nv_bfloat16* out, cudaStream_t stream);
cudaError_t launch_b1(
    int L,
    const __nv_bfloat16* x, const __nv_bfloat16* xn, const __nv_bfloat16* tri,
    const __nv_bfloat16* dy, const __nv_bfloat16* wo, const __nv_bfloat16* wgo,
    const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias, const uint8_t* mask_u8,
    __nv_bfloat16* dg, __nv_bfloat16* dt, cudaStream_t stream);
cudaError_t launch_b7(
    int L, bool add_res,
    const __nv_bfloat16* x, const __nv_bfloat16* xn,
    const __nv_bfloat16* w1, const __nv_bfloat16* wt5,
    const __nv_bfloat16* dl, const __nv_bfloat16* dr,
    const __nv_bfloat16* dg, const __nv_bfloat16* dy,
    const uint8_t* mask_u8,
    const float* gi, const float* bi,
    const float* bg_bias, const float* bp_bias,
    __nv_bfloat16* dx,
    uint8_t* ring_ws, unsigned* flags_ws, int clusters_alloc, cudaStream_t stream);
}  // namespace tc2_sm90_tm

namespace tc2_sm90_ta {
cudaError_t warmup_core();
cudaError_t warmup_mod();
cudaError_t warmup_bwd();
int slab_count(int B, int N, int H, int S, int dev);
cudaError_t launch_front(
    int B, int L, int S_pad, float eps, float inv_scale, int trans,
    const __nv_bfloat16* x, const __nv_bfloat16* w4, const __nv_bfloat16* wb16,
    const float* lnw, const float* lnb,
    const uint8_t* mask_u8, const int* any_live,
    __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, __nv_bfloat16* g,
    __nv_bfloat16* sbias, cudaStream_t stream);
cudaError_t launch_core_fwd(
    int B, int N, int H, int S, int L_valid, float scale,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sbias,
    __nv_bfloat16* out, float* lse,
    int* flags_ws, int* sched_ws, int* fix_ws, cudaStream_t stream);
cudaError_t launch_tail(
    int B, int L, int S_pad, int trans, bool add_res,
    const __nv_bfloat16* g, const __nv_bfloat16* o, const __nv_bfloat16* x,
    const __nv_bfloat16* wo, const float* bo_f32, const float* gb_f32,
    const uint8_t* row_valid, __nv_bfloat16* out, cudaStream_t stream);
cudaError_t launch_gate_bwd(
    int B, int L, int S_pad, int trans, bool add_res,
    const __nv_bfloat16* dy, const __nv_bfloat16* g, const __nv_bfloat16* o,
    const __nv_bfloat16* wo, const float* gb_f32, const uint8_t* row_valid,
    __nv_bfloat16* dO, __nv_bfloat16* dG, __nv_bfloat16* seed,
    float* delta, cudaStream_t stream);
cudaError_t launch_bwd_kv(
    int B, int N, int H, int S, int L_valid, float scale,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sbias, const __nv_bfloat16* dout,
    const float* lse, const float* delta,
    __nv_bfloat16* dk, __nv_bfloat16* dv, cudaStream_t stream);
cudaError_t launch_bwd_q(
    int B, int N, int H, int S, int L_valid, float scale,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sbias, const __nv_bfloat16* dout,
    const float* lse, const float* delta,
    float* slab_ws, float* dbias, __nv_bfloat16* dq, int P_alloc, cudaStream_t stream);
cudaError_t launch_head_bwd(
    int B, int L, int S_pad, float eps, int trans, bool add_res,
    const __nv_bfloat16* dq, const __nv_bfloat16* dk, const __nv_bfloat16* dv, const __nv_bfloat16* dg,
    const float* dbias, const __nv_bfloat16* x, const __nv_bfloat16* w4,
    const float* wb_f32, const float* lnw_f32, const uint8_t* row_valid,
    __nv_bfloat16* dpair, cudaStream_t stream);
}  // namespace tc2_sm90_ta

namespace tc2::trunk {
namespace {

using bf = __nv_bfloat16;

constexpr uint64_t align256(uint64_t n) noexcept {
  return (n + 255ULL) & ~255ULL;
}

struct Sm90ScratchBump {
  uint8_t* base = nullptr;
  uint64_t cap = 0;
  uint64_t cur = 0;
  template <typename T>
  T* take(uint64_t count) noexcept {
    const uint64_t bytes = count * sizeof(T);
    const uint64_t start = align256(cur);
    const uint64_t end = start + bytes;
    if (!base || end < start || end > cap) return nullptr;
    cur = end;
    return reinterpret_cast<T*>(base + start);
  }
};

__global__ void sm90_any_live_kernel(const uint8_t* __restrict__ mask_u8, int L, int* __restrict__ out) {
  int live = 0;
  for (int i = threadIdx.x; i < L; i += blockDim.x) {
    if (mask_u8[i] != 0) live = 1;
  }
  live = __syncthreads_or(live);
  if (threadIdx.x == 0) out[0] = live;
}

__global__ void __launch_bounds__(256) sm90_pad_pair_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, int L, int Lp) {
  constexpr int D = 128;
  const size_t total = static_cast<size_t>(Lp) * Lp;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
    const int i = static_cast<int>(idx / Lp);
    const int j = static_cast<int>(idx - static_cast<size_t>(i) * Lp);
    uint4* dp = reinterpret_cast<uint4*>(dst + idx * D);
    if (i < L && j < L) {
      const uint4* sp = reinterpret_cast<const uint4*>(
          src + (static_cast<size_t>(i) * L + j) * D);
#pragma unroll
      for (int c = 0; c < D / 8; ++c) dp[c] = sp[c];
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int c = 0; c < D / 8; ++c) dp[c] = z;
    }
  }
}

__global__ void __launch_bounds__(256) sm90_unpad_pair_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, int L, int Lp) {
  constexpr int D = 128;
  const size_t total = static_cast<size_t>(L) * L;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * 256) {
    const int i = static_cast<int>(idx / L);
    const int j = static_cast<int>(idx - static_cast<size_t>(i) * L);
    const uint4* sp = reinterpret_cast<const uint4*>(
        src + (static_cast<size_t>(i) * Lp + j) * D);
    uint4* dp = reinterpret_cast<uint4*>(dst + idx * D);
#pragma unroll
    for (int c = 0; c < D / 8; ++c) dp[c] = sp[c];
  }
}

__global__ void sm90_pad_mask_kernel(
    const uint8_t* __restrict__ m_in, uint8_t* __restrict__ m_out, int L, int Lp) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < Lp) m_out[i] = (i < L && m_in) ? m_in[i] : 0u;
}

__global__ void sm90_pad_mask_keep_kernel(
    const uint8_t* __restrict__ m_in, uint8_t* __restrict__ m_out,
    const uint8_t* __restrict__ k_in, uint8_t* __restrict__ k_out,
    int L, int Lp) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < Lp) {
    m_out[i] = (i < L && m_in) ? m_in[i] : 0u;
    if (k_out) {
      for (int c = 0; c < 128; ++c) {
        k_out[static_cast<size_t>(i) * 128 + c] =
            (i < L && k_in) ? k_in[static_cast<size_t>(i) * 128 + c] : 0u;
      }
    }
  }
}

template <bool ENDING, bool ADD_RES>
__global__ void __launch_bounds__(256) sm90_drop_res_fwd_kernel(
    const bf* sub, const bf* res, bf* out,
    const uint8_t* __restrict__ mask_u8, const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr, int L) {
  const uint64_t total = static_cast<uint64_t>(L) * static_cast<uint64_t>(L) * 128ULL;
  const float kr = __bfloat162float(__float2bfloat16_rn(*kr_ptr));
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t row = idx >> 7;
    const int c = static_cast<int>(idx & 127ULL);
    const int i = static_cast<int>(row / static_cast<uint64_t>(L));
    const int j = static_cast<int>(row - static_cast<uint64_t>(i) * static_cast<uint64_t>(L));
    if (mask_u8 && (!mask_u8[i] || !mask_u8[j])) {
      out[idx] = __float2bfloat16_rn(0.0f);
      continue;
    }
    const int ki = ENDING ? i : j;
    const float sv = __bfloat162float(sub[idx]);
    const float dv = keep_u8[static_cast<size_t>(ki) * 128ULL + static_cast<size_t>(c)]
                         ? __bfloat162float(__float2bfloat16_rn(__fdiv_rn(sv, kr)))
                         : 0.0f;
    if constexpr (ADD_RES) {
      out[idx] = __float2bfloat16_rn(__bfloat162float(res[idx]) + dv);
    } else {
      out[idx] = __float2bfloat16_rn(dv);
    }
  }
}

template <bool ENDING>
__global__ void __launch_bounds__(256) sm90_drop_bwd_kernel(
    const bf* __restrict__ dy, bf* __restrict__ dsub,
    const uint8_t* __restrict__ mask_u8, const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr, int L) {
  const uint64_t total = static_cast<uint64_t>(L) * static_cast<uint64_t>(L) * 128ULL;
  const float kr = __bfloat162float(__float2bfloat16_rn(*kr_ptr));
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t row = idx >> 7;
    const int c = static_cast<int>(idx & 127ULL);
    const int i = static_cast<int>(row / static_cast<uint64_t>(L));
    const int j = static_cast<int>(row - static_cast<uint64_t>(i) * static_cast<uint64_t>(L));
    if (mask_u8 && (!mask_u8[i] || !mask_u8[j])) {
      dsub[idx] = __float2bfloat16_rn(0.0f);
      continue;
    }
    const int ki = ENDING ? i : j;
    const float gv = __bfloat162float(dy[idx]);
    dsub[idx] = keep_u8[static_cast<size_t>(ki) * 128ULL + static_cast<size_t>(c)]
                    ? __float2bfloat16_rn(__fdiv_rn(gv, kr))
                    : __float2bfloat16_rn(0.0f);
  }
}

__global__ void __launch_bounds__(256) sm90_res_add_bwd_kernel(
    bf* dx, const bf* __restrict__ dy, const uint8_t* __restrict__ mask_u8, int L) {
  const uint64_t total = static_cast<uint64_t>(L) * static_cast<uint64_t>(L) * 128ULL;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t row = idx >> 7;
    const int i = static_cast<int>(row / static_cast<uint64_t>(L));
    const int j = static_cast<int>(row - static_cast<uint64_t>(i) * static_cast<uint64_t>(L));
    if (mask_u8 && (!mask_u8[i] || !mask_u8[j])) {
      dx[idx] = __float2bfloat16_rn(0.0f);
      continue;
    }
    dx[idx] = __float2bfloat16_rn(__bfloat162float(dx[idx]) + __bfloat162float(dy[idx]));
  }
}

__device__ __forceinline__ __nv_bfloat162 unpack_bf16x2_u32(uint32_t u) {
  return __halves2bfloat162(
      __ushort_as_bfloat16(static_cast<unsigned short>(u & 0xffffu)),
      __ushort_as_bfloat16(static_cast<unsigned short>(u >> 16)));
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(__nv_bfloat162 v) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(v.x)) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(v.y)) << 16);
}

__device__ __forceinline__ uint32_t drop_bwd_pair_u32(
    uint32_t g_u32, uint32_t k0, uint32_t k1, float kr) {
  const float2 gf = __bfloat1622float2(unpack_bf16x2_u32(g_u32));
  const __nv_bfloat16 d0 = k0 ? __float2bfloat16_rn(__fdiv_rn(gf.x, kr)) : __float2bfloat16_rn(0.0f);
  const __nv_bfloat16 d1 = k1 ? __float2bfloat16_rn(__fdiv_rn(gf.y, kr)) : __float2bfloat16_rn(0.0f);
  return pack_bf16x2_u32(__halves2bfloat162(d0, d1));
}

template <bool ADD_RES>
__device__ __forceinline__ uint32_t drop_res_pair_u32(
    uint32_t s_u32, uint32_t r_u32, uint32_t k0, uint32_t k1, float kr) {
  if constexpr (!ADD_RES) {
    return drop_bwd_pair_u32(s_u32, k0, k1, kr);
  } else {
    const float2 sf = __bfloat1622float2(unpack_bf16x2_u32(s_u32));
    const float d0 = k0 ? __bfloat162float(__float2bfloat16_rn(__fdiv_rn(sf.x, kr))) : 0.0f;
    const float d1 = k1 ? __bfloat162float(__float2bfloat16_rn(__fdiv_rn(sf.y, kr))) : 0.0f;
    const float2 rf = __bfloat1622float2(unpack_bf16x2_u32(r_u32));
    return pack_bf16x2_u32(__float22bfloat162_rn(make_float2(rf.x + d0, rf.y + d1)));
  }
}

__device__ __forceinline__ uint32_t res_add_pair_u32(uint32_t x_u32, uint32_t y_u32) {
  const float2 xf = __bfloat1622float2(unpack_bf16x2_u32(x_u32));
  const float2 yf = __bfloat1622float2(unpack_bf16x2_u32(y_u32));
  return pack_bf16x2_u32(__float22bfloat162_rn(make_float2(xf.x + yf.x, xf.y + yf.y)));
}

// 16 lanes (half-warp) per 128-channel pair row: 8 BF16 (uint4, 16 B) per lane.
// One 256-thread CTA processes 16 pairs (4 KiB contiguous burst) with zero 64-bit integer divisions.
template <bool ENDING, bool ADD_RES>
__global__ void __launch_bounds__(256) sm90_drop_res_fwd_vec_kernel(
    const bf* sub, const bf* res, bf* out,
    const uint8_t* __restrict__ mask_u8, const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr, int L) {
  const int pair_in_blk = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const int c0 = lane16 * 8;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t stride_u4 = l64 * 16ULL;
  const float kr = __bfloat162float(__float2bfloat16_rn(*kr_ptr));
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  const uint4* sub4 = reinterpret_cast<const uint4*>(sub);
  const uint4* res4 = reinterpret_cast<const uint4*>(res);
  uint4* out4 = reinterpret_cast<uint4*>(out);

  if constexpr (ENDING) {
    for (int i = static_cast<int>(blockIdx.y); i < L; i += static_cast<int>(gridDim.y)) {
      const bool mi = !mask_u8 || mask_u8[i] != 0u;
      uint2 kv = make_uint2(0u, 0u);
      if (mi) {
        kv = *reinterpret_cast<const uint2*>(
            keep_u8 + static_cast<size_t>(i) * 128ULL + static_cast<size_t>(c0));
      }
      const uint64_t row_off = static_cast<uint64_t>(i) * stride_u4;
      for (int j = static_cast<int>(blockIdx.x) * 16 + pair_in_blk;
           j < L; j += static_cast<int>(gridDim.x) * 16) {
        const uint64_t off = row_off + static_cast<uint64_t>(j) * 16ULL + static_cast<uint64_t>(lane16);
        if (!mi || (mask_u8 && mask_u8[j] == 0u)) {
          out4[off] = zero;
          continue;
        }
        const uint4 sv = sub4[off];
        const uint4 rv = ADD_RES ? res4[off] : zero;
        uint4 ov;
        ov.x = drop_res_pair_u32<ADD_RES>(sv.x, rv.x, kv.x & 0xffu, (kv.x >> 8) & 0xffu, kr);
        ov.y = drop_res_pair_u32<ADD_RES>(sv.y, rv.y, (kv.x >> 16) & 0xffu, kv.x >> 24, kr);
        ov.z = drop_res_pair_u32<ADD_RES>(sv.z, rv.z, kv.y & 0xffu, (kv.y >> 8) & 0xffu, kr);
        ov.w = drop_res_pair_u32<ADD_RES>(sv.w, rv.w, (kv.y >> 16) & 0xffu, kv.y >> 24, kr);
        out4[off] = ov;
      }
    }
  } else {
    // 1 warp (32 threads) per 128-channel pair row: 4 BF16 (uint2, 8 B) per lane.
    // Measured ~5.5% faster than uint4 for ENDING=false on H100 (3.19-3.32 TB/s).
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = lane * 4;
    const uint64_t stride_u2 = l64 * 32ULL;
    const uint2 zero2 = make_uint2(0u, 0u);
    const uint2* sub2 = reinterpret_cast<const uint2*>(sub);
    const uint2* res2 = reinterpret_cast<const uint2*>(res);
    uint2* out2 = reinterpret_cast<uint2*>(out);
    for (int j = static_cast<int>(blockIdx.x) * 8 + warp_in_blk;
         j < L; j += static_cast<int>(gridDim.x) * 8) {
      const bool mj = !mask_u8 || mask_u8[j] != 0u;
      uint32_t kv = 0u;
      if (mj) {
        kv = *reinterpret_cast<const uint32_t*>(
            keep_u8 + static_cast<size_t>(j) * 128ULL + static_cast<size_t>(c0));
      }
      const uint64_t col_off = static_cast<uint64_t>(j) * 32ULL + static_cast<uint64_t>(lane);
      for (int i = static_cast<int>(blockIdx.y); i < L; i += static_cast<int>(gridDim.y)) {
        const uint64_t off = static_cast<uint64_t>(i) * stride_u2 + col_off;
        if (!mj || (mask_u8 && mask_u8[i] == 0u)) {
          out2[off] = zero2;
          continue;
        }
        const uint2 sv = sub2[off];
        const uint2 rv = ADD_RES ? res2[off] : zero2;
        uint2 ov;
        ov.x = drop_res_pair_u32<ADD_RES>(sv.x, rv.x, kv & 0xffu, (kv >> 8) & 0xffu, kr);
        ov.y = drop_res_pair_u32<ADD_RES>(sv.y, rv.y, (kv >> 16) & 0xffu, kv >> 24, kr);
        out2[off] = ov;
      }
    }
  }
}

template <bool ENDING>
__global__ void __launch_bounds__(256) sm90_drop_bwd_vec_kernel(
    const bf* dy, bf* dsub,
    const uint8_t* __restrict__ mask_u8, const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr, int L) {
  const int pair_in_blk = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const int c0 = lane16 * 8;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t stride_u4 = l64 * 16ULL;
  const float kr = __bfloat162float(__float2bfloat16_rn(*kr_ptr));
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  const uint4* dy4 = reinterpret_cast<const uint4*>(dy);
  uint4* dsub4 = reinterpret_cast<uint4*>(dsub);

  if constexpr (ENDING) {
    for (int i = static_cast<int>(blockIdx.y); i < L; i += static_cast<int>(gridDim.y)) {
      const bool mi = !mask_u8 || mask_u8[i] != 0u;
      uint2 kv = make_uint2(0u, 0u);
      if (mi) {
        kv = *reinterpret_cast<const uint2*>(
            keep_u8 + static_cast<size_t>(i) * 128ULL + static_cast<size_t>(c0));
      }
      const uint64_t row_off = static_cast<uint64_t>(i) * stride_u4;
      for (int j = static_cast<int>(blockIdx.x) * 16 + pair_in_blk;
           j < L; j += static_cast<int>(gridDim.x) * 16) {
        const uint64_t off = row_off + static_cast<uint64_t>(j) * 16ULL + static_cast<uint64_t>(lane16);
        if (!mi || (mask_u8 && mask_u8[j] == 0u)) {
          dsub4[off] = zero;
          continue;
        }
        const uint4 gv = dy4[off];
        uint4 ov;
        ov.x = drop_bwd_pair_u32(gv.x, kv.x & 0xffu, (kv.x >> 8) & 0xffu, kr);
        ov.y = drop_bwd_pair_u32(gv.y, (kv.x >> 16) & 0xffu, kv.x >> 24, kr);
        ov.z = drop_bwd_pair_u32(gv.z, kv.y & 0xffu, (kv.y >> 8) & 0xffu, kr);
        ov.w = drop_bwd_pair_u32(gv.w, (kv.y >> 16) & 0xffu, kv.y >> 24, kr);
        dsub4[off] = ov;
      }
    }
  } else {
    for (int j = static_cast<int>(blockIdx.x) * 16 + pair_in_blk;
         j < L; j += static_cast<int>(gridDim.x) * 16) {
      const bool mj = !mask_u8 || mask_u8[j] != 0u;
      uint2 kv = make_uint2(0u, 0u);
      if (mj) {
        kv = *reinterpret_cast<const uint2*>(
            keep_u8 + static_cast<size_t>(j) * 128ULL + static_cast<size_t>(c0));
      }
      const uint64_t col_off = static_cast<uint64_t>(j) * 16ULL + static_cast<uint64_t>(lane16);
      for (int i = static_cast<int>(blockIdx.y); i < L; i += static_cast<int>(gridDim.y)) {
        const uint64_t off = static_cast<uint64_t>(i) * stride_u4 + col_off;
        if (!mj || (mask_u8 && mask_u8[i] == 0u)) {
          dsub4[off] = zero;
          continue;
        }
        const uint4 gv = dy4[off];
        uint4 ov;
        ov.x = drop_bwd_pair_u32(gv.x, kv.x & 0xffu, (kv.x >> 8) & 0xffu, kr);
        ov.y = drop_bwd_pair_u32(gv.y, (kv.x >> 16) & 0xffu, kv.x >> 24, kr);
        ov.z = drop_bwd_pair_u32(gv.z, kv.y & 0xffu, (kv.y >> 8) & 0xffu, kr);
        ov.w = drop_bwd_pair_u32(gv.w, (kv.y >> 16) & 0xffu, kv.y >> 24, kr);
        dsub4[off] = ov;
      }
    }
  }
}

__global__ void __launch_bounds__(256) sm90_res_add_bwd_vec_kernel(
    bf* dx, const bf* dy, const uint8_t* __restrict__ mask_u8, int L) {
  const int pair_in_blk = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t stride_u4 = l64 * 16ULL;
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  uint4* dx4 = reinterpret_cast<uint4*>(dx);
  const uint4* dy4 = reinterpret_cast<const uint4*>(dy);
  for (int i = static_cast<int>(blockIdx.y); i < L; i += static_cast<int>(gridDim.y)) {
    const bool mi = !mask_u8 || mask_u8[i] != 0u;
    const uint64_t row_off = static_cast<uint64_t>(i) * stride_u4;
    for (int j = static_cast<int>(blockIdx.x) * 16 + pair_in_blk;
         j < L; j += static_cast<int>(gridDim.x) * 16) {
      const uint64_t off = row_off + static_cast<uint64_t>(j) * 16ULL + static_cast<uint64_t>(lane16);
      if (!mi || (mask_u8 && mask_u8[j] == 0u)) {
        dx4[off] = zero;
        continue;
      }
      const uint4 xv = dx4[off];
      const uint4 yv = dy4[off];
      uint4 ov;
      ov.x = res_add_pair_u32(xv.x, yv.x);
      ov.y = res_add_pair_u32(xv.y, yv.y);
      ov.z = res_add_pair_u32(xv.z, yv.z);
      ov.w = res_add_pair_u32(xv.w, yv.w);
      dx4[off] = ov;
    }
  }
}

template <bool ENDING>
inline dim3 drop_vec_grid(int L) noexcept {
  constexpr unsigned kTargetCtas = 1056u;  // 8 CTAs/SM * 132 SMs
  const unsigned gx = static_cast<unsigned>(std::max(1, (L + 15) / 16));
  const unsigned gx_clamped = std::min(gx, 65535u);
  if constexpr (ENDING) {
    const unsigned gy = static_cast<unsigned>(std::min(L, 65535));
    const unsigned j_groups = std::min(gx_clamped, std::max(1u, (kTargetCtas + gy - 1u) / gy));
    return dim3(j_groups, gy, 1u);
  } else {
    const unsigned gy = static_cast<unsigned>(
        std::min(L, std::max(1, static_cast<int>(kTargetCtas / gx_clamped))));
    return dim3(gx_clamped, gy, 1u);
  }
}

inline dim3 drop_vec_grid_u2(int L) noexcept {
  constexpr unsigned kTargetCtas = 1056u;  // 8 CTAs/SM * 132 SMs
  const unsigned gx = static_cast<unsigned>(std::max(1, (L + 7) / 8));
  const unsigned gx_clamped = std::min(gx, 65535u);
  const unsigned gy = static_cast<unsigned>(
      std::min(L, std::max(1, static_cast<int>(kTargetCtas / gx_clamped))));
  return dim3(gx_clamped, gy, 1u);
}

template <bool ENDING, bool ADD_RES>
inline void launch_drop_res_fwd(
    const bf* sub, const bf* res, bf* out,
    const uint8_t* mask_u8, const uint8_t* keep_u8,
    const float* kr_ptr, int L, cudaStream_t stream) {
  const bool aligned = ((reinterpret_cast<uintptr_t>(sub) & 15ULL) == 0ULL) &&
                       (!ADD_RES || (reinterpret_cast<uintptr_t>(res) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(out) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(keep_u8) & 7ULL) == 0ULL);
  if (aligned) {
    const dim3 grid = ENDING ? drop_vec_grid<true>(L) : drop_vec_grid_u2(L);
    sm90_drop_res_fwd_vec_kernel<ENDING, ADD_RES><<<grid, 256, 0, stream>>>(
        sub, res, out, mask_u8, keep_u8, kr_ptr, L);
  } else {
    const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
    const uint64_t blocks = (T * 128ULL + 255ULL) / 256ULL;
    const unsigned grid = static_cast<unsigned>(blocks > 65535ULL ? 65535ULL : blocks);
    sm90_drop_res_fwd_kernel<ENDING, ADD_RES><<<grid, 256, 0, stream>>>(
        sub, res, out, mask_u8, keep_u8, kr_ptr, L);
  }
}

template <bool ENDING>
inline void launch_drop_bwd(
    const bf* dy, bf* dsub,
    const uint8_t* mask_u8, const uint8_t* keep_u8,
    const float* kr_ptr, int L, cudaStream_t stream) {
  const bool aligned = ((reinterpret_cast<uintptr_t>(dy) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(dsub) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(keep_u8) & 7ULL) == 0ULL);
  if (aligned) {
    const dim3 grid = drop_vec_grid<ENDING>(L);
    sm90_drop_bwd_vec_kernel<ENDING><<<grid, 256, 0, stream>>>(
        dy, dsub, mask_u8, keep_u8, kr_ptr, L);
  } else {
    const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
    const uint64_t blocks = (T * 128ULL + 255ULL) / 256ULL;
    const unsigned grid = static_cast<unsigned>(blocks > 65535ULL ? 65535ULL : blocks);
    sm90_drop_bwd_kernel<ENDING><<<grid, 256, 0, stream>>>(
        dy, dsub, mask_u8, keep_u8, kr_ptr, L);
  }
}

inline void launch_res_add_bwd(
    bf* dx, const bf* dy, const uint8_t* mask_u8, int L, cudaStream_t stream) {
  const bool aligned = ((reinterpret_cast<uintptr_t>(dx) & 15ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(dy) & 15ULL) == 0ULL);
  if (aligned) {
    const dim3 grid = drop_vec_grid<false>(L);
    sm90_res_add_bwd_vec_kernel<<<grid, 256, 0, stream>>>(dx, dy, mask_u8, L);
  } else {
    const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
    const uint64_t blocks = (T * 128ULL + 255ULL) / 256ULL;
    const unsigned grid = static_cast<unsigned>(blocks > 65535ULL ? 65535ULL : blocks);
    sm90_res_add_bwd_kernel<<<grid, 256, 0, stream>>>(dx, dy, mask_u8, L);
  }
}

// Capture-safe 1-thread head-start delay on main_stream after ev_fork so high-priority
// dQ on side_stream finishes its dbias memset and claims its 32/40 SMs before persistent dKV
// sweeps the remaining SMs. Leaves 131/132 SMs completely open during the wait.
__global__ void __launch_bounds__(32) sm90_kv_headstart_kernel(uint32_t delay_ns) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    unsigned long long t0 = 0ULL, t1 = 0ULL;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
      __nanosleep(4096u);
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while ((t1 - t0) < static_cast<unsigned long long>(delay_ns));
  }
}

// Per-(device, main_stream) mutex-protected stream/event slots for capture-safe concurrent dQ + dKV.
// Concurrent callers or graph captures on different streams never share ev_fork/ev_join or side_stream;
// concurrent callers on the same stream serialize fork/join via slot->mu.
struct BwdSyncSlot {
  std::mutex mu;
  cudaStream_t side_stream = nullptr;
  cudaEvent_t ev_fork = nullptr;
  cudaEvent_t ev_join = nullptr;
  bool owns_stream = false;
};
struct BwdStreamKey {
  int dev;
  uintptr_t stream;
  bool operator==(const BwdStreamKey& o) const noexcept {
    return dev == o.dev && stream == o.stream;
  }
};
struct BwdStreamKeyHash {
  size_t operator()(const BwdStreamKey& k) const noexcept {
    return std::hash<int>{}(k.dev) ^ (std::hash<uintptr_t>{}(k.stream) * 0x9e3779b97f4a7c15ULL);
  }
};
// Intentionally leaked singletons to avoid cudaStreamDestroy/cudaEventDestroy during static teardown.
inline std::mutex& bwd_sync_mu() {
  static auto* m = new std::mutex();
  return *m;
}
inline std::unordered_map<BwdStreamKey, BwdSyncSlot*, BwdStreamKeyHash>& bwd_sync_slots() {
  static auto* map = new std::unordered_map<BwdStreamKey, BwdSyncSlot*, BwdStreamKeyHash>();
  return *map;
}

constexpr size_t kMaxBwdSyncSlots = 64u;

inline cudaError_t ensure_bwd_sync(
    int dev, cudaStream_t main_stream, cudaStream_t opt_side,
    BwdSyncSlot** out_slot, bool allow_create, bool* out_capturing = nullptr) {
  if (out_slot) *out_slot = nullptr;
  if (out_capturing) *out_capturing = false;
  if (dev < 0 || dev >= 64) return cudaErrorInvalidDevice;
  if (opt_side && opt_side == main_stream) return cudaErrorInvalidValue;
  if (main_stream == cudaStreamPerThread) {
    // cudaStreamPerThread shares one handle value across threads; fall back to serial.
    return cudaSuccess;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const cudaError_t cap_err = cudaStreamIsCapturing(main_stream, &cap);
  if (cap_err != cudaSuccess) {
    return cap_err;
  }
  if (out_capturing) *out_capturing = (cap != cudaStreamCaptureStatusNone);
  if ((main_stream == nullptr || main_stream == cudaStreamLegacy) &&
      cap != cudaStreamCaptureStatusNone) {
    // Default/legacy stream handles can collide across threads during capture; fall back to serial.
    return cudaSuccess;
  }
  const BwdStreamKey key{dev, reinterpret_cast<uintptr_t>(main_stream)};
  const auto side_in_use_locked = [&]() {
    if (!opt_side) return false;
    for (const auto& [other, slot] : bwd_sync_slots()) {
      if (other.dev == dev && other.stream != key.stream && slot->side_stream == opt_side) {
        return true;
      }
    }
    return false;
  };
  {
    std::lock_guard<std::mutex> lk(bwd_sync_mu());
    if (side_in_use_locked()) return cudaErrorInvalidValue;
    auto it = bwd_sync_slots().find(key);
    if (it != bwd_sync_slots().end()) {
      if (out_slot) *out_slot = it->second;
      return cudaSuccess;
    }
    if (!allow_create || bwd_sync_slots().size() >= kMaxBwdSyncSlots) {
      return cudaSuccess;
    }
  }
  if (cap != cudaStreamCaptureStatusNone) {
    // Inside graph capture with an unregistered stream: gracefully fall back to serial launch.
    return cudaSuccess;
  }
  auto* fresh = new BwdSyncSlot();
  cudaError_t e = cudaSuccess;
  if (opt_side) {
    fresh->side_stream = opt_side;
    fresh->owns_stream = false;
  } else {
    int least_prio = 0, greatest_prio = 0;
    if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess) {
      e = cudaStreamCreateWithPriority(&fresh->side_stream, cudaStreamNonBlocking, greatest_prio);
    } else {
      e = cudaStreamCreateWithFlags(&fresh->side_stream, cudaStreamNonBlocking);
    }
    if (e != cudaSuccess) {
      delete fresh;
      return e;
    }
    fresh->owns_stream = true;
  }
  e = cudaEventCreateWithFlags(&fresh->ev_fork, cudaEventDisableTiming);
  if (e != cudaSuccess) {
    if (fresh->owns_stream) cudaStreamDestroy(fresh->side_stream);
    delete fresh;
    return e;
  }
  e = cudaEventCreateWithFlags(&fresh->ev_join, cudaEventDisableTiming);
  if (e != cudaSuccess) {
    cudaEventDestroy(fresh->ev_fork);
    if (fresh->owns_stream) cudaStreamDestroy(fresh->side_stream);
    delete fresh;
    return e;
  }
  std::lock_guard<std::mutex> lk(bwd_sync_mu());
  const bool conflict = side_in_use_locked();
  const bool at_cap = (bwd_sync_slots().find(key) == bwd_sync_slots().end()) &&
                      (bwd_sync_slots().size() >= kMaxBwdSyncSlots);
  if (!conflict && !at_cap) {
    auto [it, inserted] = bwd_sync_slots().emplace(key, fresh);
    if (out_slot) *out_slot = it->second;
    if (inserted) return cudaSuccess;
  }
  cudaEventDestroy(fresh->ev_fork);
  cudaEventDestroy(fresh->ev_join);
  if (fresh->owns_stream) cudaStreamDestroy(fresh->side_stream);
  delete fresh;
  return conflict ? cudaErrorInvalidValue : cudaSuccess;
}

inline cudaError_t bmm_bf16(
    cublasHandle_t h, cublasOperation_t opA, cublasOperation_t opB,
    const bf* A, const bf* B, bf* C, int L, int batch) {
  const float alpha = 1.0f, beta = 0.0f;
  const long long stride = static_cast<long long>(L) * static_cast<long long>(L);
  const cublasStatus_t st = cublasGemmStridedBatchedEx(
      h, opA, opB, L, L, L,
      &alpha, A, CUDA_R_16BF, L, stride,
      B, CUDA_R_16BF, L, stride,
      &beta, C, CUDA_R_16BF, L, stride,
      batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}

}  // namespace

Tc2Status tc2_sm90a_warmup_all() {
  return static_cast<Tc2Status>(
      warm_matching_devices(TC2_ARCH_ID, [](int dev) -> cudaError_t {
        if (!tc2_sm90::encoder()) return cudaErrorInitializationError;
        auto e = tc2_fj_runtime::load_kernels(
            sm90_any_live_kernel, sm90_pad_pair_kernel, sm90_unpad_pair_kernel,
            sm90_pad_mask_kernel, sm90_pad_mask_keep_kernel,
            sm90_drop_res_fwd_kernel<false, true>, sm90_drop_res_fwd_kernel<false, false>,
            sm90_drop_res_fwd_kernel<true, true>, sm90_drop_res_fwd_kernel<true, false>,
            sm90_drop_bwd_kernel<false>, sm90_drop_bwd_kernel<true>,
            sm90_res_add_bwd_kernel,
            sm90_drop_res_fwd_vec_kernel<false, true>, sm90_drop_res_fwd_vec_kernel<false, false>,
            sm90_drop_res_fwd_vec_kernel<true, true>, sm90_drop_res_fwd_vec_kernel<true, false>,
            sm90_drop_bwd_vec_kernel<false>, sm90_drop_bwd_vec_kernel<true>,
            sm90_res_add_bwd_vec_kernel, sm90_kv_headstart_kernel);
        if (e == cudaSuccess) e = ensure_bwd_sync(dev, nullptr, nullptr, nullptr, /*allow_create=*/true);
        if (e == cudaSuccess) e = tc2_sm90_tm::warmup_k1k3();
        if (e == cudaSuccess) e = tc2_sm90_tm::warmup_b1();
        if (e == cudaSuccess) e = tc2_sm90_tm::warmup_b7();
        if (e == cudaSuccess) e = tc2_sm90_ta::warmup_core();
        if (e == cudaSuccess) e = tc2_sm90_ta::warmup_mod();
        if (e == cudaSuccess) e = tc2_sm90_ta::warmup_bwd();
        if (e == cudaSuccess) e = tc2::sm90a_short::warmup_trimul_small(nullptr);
        if (e == cudaSuccess) e = tc2::sm90a_short::warmup_triattn_short(nullptr);
        if (e == cudaSuccess) e = tc2::sm90a_fused_tm::warmup_trimul_fused(nullptr);
        if (e == cudaSuccess) e = tc2::sm90a_fused_ta::warmup_triattn_fused_bwd(nullptr);
        if (e == cudaSuccess && tc2_trunk_pt_warmup_sm90a(dev) != TC2_OK) e = cudaErrorInitializationError;
        if (e == cudaSuccess && tc2_trunk_msa_opm_warmup(dev) != TC2_OK) e = cudaErrorInitializationError;
        if (e == cudaSuccess && tc2_w5_warmup_arch_device(dev, nullptr) != TC2_OK) e = cudaErrorInitializationError;
        if (e == cudaSuccess) e = tc2_fj_runtime::ScopedCublasHandle::warmup(dev);
        return e;
      }) == cudaSuccess ? TC2_OK : TC2_ERR_CUDA);
}

Tc2Status tc2_sm90a_trimul_fwd(const Tc2TriMulFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->keep_u8 != nullptr || args->keep_rate_ptr != nullptr) {
    return TC2_ERR_INVALID_ARG;  // W3A-4 adds fused SM90A dropout.
  }
  if (args->eps_in != 1e-5f || args->eps_out != 1e-5f) {
    return TC2_ERR_INVALID_ARG;  // SM90A TriMul bwd hardcodes eps=1e-5 until W3A-4 parameterizes it.
  }
  const int L = static_cast<int>(args->dims->L);
  const int Lp = static_cast<int>(args->tape->tm_l_pad);
  if (L <= 0 || Lp < L || (Lp % 64) != 0) return TC2_ERR_INVALID_ARG;
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const int dir_idx = args->outgoing ? 0 : 1;

  const auto* wp = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  const auto* w1 = reinterpret_cast<const bf*>(wp + TriMulSm90Layout::kW1);
  const auto* wo = reinterpret_cast<const bf*>(wp + TriMulSm90Layout::kWo);
  const auto* wgo = reinterpret_cast<const bf*>(wp + TriMulSm90Layout::kWgo);
  const auto* bg_bias = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBgBias);
  const auto* bp_bias = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBpBias);
  const auto* bo_bias = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBoBias);
  const auto* bgo_bias = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBgoBias);
  const auto* gi = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kGi);
  const auto* bi = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBi);
  const auto* go = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kGo);
  const auto* bo_ln = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBoLn);

  Sm90ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  const bf* z_src = static_cast<const bf*>(args->z_in.ptr);
  bf* z_dst = static_cast<bf*>(args->z_out.ptr);
  const uint8_t* m_ptr = args->masks->seq_mask_u8;
  const bool need_pad = (Lp != L);
  if (need_pad) {
    const size_t Tp = static_cast<size_t>(Lp) * Lp;
    bf* zp = sc.take<bf>(Tp * 128ULL);
    bf* op = sc.take<bf>(Tp * 128ULL);
    uint8_t* mp = sc.take<uint8_t>(static_cast<uint64_t>(Lp));
    if (!zp || !op || !mp) return TC2_ERR_OOM;
    sm90_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255) / 256), 256, 0, stream>>>(z_src, zp, L, Lp);
    sm90_pad_mask_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(m_ptr, mp, L, Lp);
    z_src = zp;
    z_dst = op;
    m_ptr = mp;
  }

  auto* tape_u8 = static_cast<uint8_t*>(args->ctx->tape_base);
  const size_t plane_elems = 128ULL * static_cast<size_t>(Lp) * static_cast<size_t>(Lp);
  bf* planes = (args->save_for_bwd && args->tape->tm_planes[dir_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->tm_planes[dir_idx].offset)
      : sc.take<bf>(2ULL * plane_elems);
  bf* tri = (args->save_for_bwd && args->tape->tm_tri[dir_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->tm_tri[dir_idx].offset)
      : sc.take<bf>(plane_elems);
  bf* xn = (args->save_for_bwd && args->tape->tm_ps[dir_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->tm_ps[dir_idx].offset)
      : nullptr;
  if (!planes || !tri) return TC2_ERR_OOM;

  cudaError_t err = tc2_sm90_tm::launch_k1(
      Lp, args->eps_in, xn != nullptr, z_src, m_ptr, w1, gi, bi, bg_bias, bp_bias, planes, xn, stream);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  {
    tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
    if (!ch.get()) return TC2_ERR_CUDA;
    const bf* A = planes;
    const bf* B = planes + plane_elems;
    err = args->outgoing
        ? bmm_bf16(ch.get(), CUBLAS_OP_T, CUBLAS_OP_N, B, A, tri, Lp, 128)
        : bmm_bf16(ch.get(), CUBLAS_OP_N, CUBLAS_OP_T, B, A, tri, Lp, 128);
    if (err != cudaSuccess) return TC2_ERR_CUDA;
  }

  err = tc2_sm90_tm::launch_k3(
      Lp, args->eps_out, args->add_residual != 0, z_src, m_ptr, tri,
      wo, wgo, gi, bi, go, bo_ln, bo_bias, bgo_bias, z_dst, stream);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  if (need_pad) {
    sm90_unpad_pair_kernel<<<(L * L + 255) / 256, 256, 0, stream>>>(
        z_dst, static_cast<bf*>(args->z_out.ptr), L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

Tc2Status tc2_sm90a_trimul_bwd(const Tc2TriMulBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->keep_u8 != nullptr || args->keep_rate_ptr != nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->eps_in != 1e-5f || args->eps_out != 1e-5f) {
    return TC2_ERR_INVALID_ARG;  // SM90A TriMul bwd hardcodes eps=1e-5 until W3A-4 parameterizes it.
  }
  if (args->z_in.ptr == args->dz_in.ptr || args->dz_out.ptr == args->dz_in.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  const int L = static_cast<int>(args->dims->L);
  const int Lp = static_cast<int>(args->tape->tm_l_pad);
  if (L <= 0 || Lp < L || (Lp % 64) != 0) return TC2_ERR_INVALID_ARG;
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const int dir_idx = args->outgoing ? 0 : 1;

  const auto* wp = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  const auto* w1 = reinterpret_cast<const bf*>(wp + TriMulSm90Layout::kW1);
  const auto* wt5 = reinterpret_cast<const bf*>(wp + TriMulSm90Layout::kWt5);
  const auto* wo = reinterpret_cast<const bf*>(wp + TriMulSm90Layout::kWo);
  const auto* wgo = reinterpret_cast<const bf*>(wp + TriMulSm90Layout::kWgo);
  const auto* bg_bias = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBgBias);
  const auto* bp_bias = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBpBias);
  const auto* bo_bias = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBoBias);
  const auto* bgo_bias = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBgoBias);
  const auto* gi = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kGi);
  const auto* bi = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBi);
  const auto* go = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kGo);
  const auto* bo_ln = reinterpret_cast<const float*>(wp + TriMulSm90Layout::kBoLn);

  const auto* tape_u8 = static_cast<const uint8_t*>(args->ctx->tape_base);
  const auto& td = *args->tape;
  if (td.tm_planes[dir_idx].bytes == 0 || td.tm_tri[dir_idx].bytes == 0 ||
      td.tm_ps[dir_idx].bytes == 0) {
    return TC2_ERR_INVALID_ARG;
  }
  const auto* planes = reinterpret_cast<const bf*>(tape_u8 + td.tm_planes[dir_idx].offset);
  const auto* tri = reinterpret_cast<const bf*>(tape_u8 + td.tm_tri[dir_idx].offset);
  const auto* xn = reinterpret_cast<const bf*>(tape_u8 + td.tm_ps[dir_idx].offset);

  Sm90ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  const bf* z_src = static_cast<const bf*>(args->z_in.ptr);
  const bf* dy_src = static_cast<const bf*>(args->dz_out.ptr);
  bf* dx_dst = static_cast<bf*>(args->dz_in.ptr);
  const uint8_t* m_ptr = args->masks->seq_mask_u8;
  const bool need_pad = (Lp != L);
  const size_t Tp = static_cast<size_t>(Lp) * Lp;
  if (need_pad) {
    bf* zp = sc.take<bf>(Tp * 128ULL);
    bf* dyp = sc.take<bf>(Tp * 128ULL);
    bf* dxp = sc.take<bf>(Tp * 128ULL);
    uint8_t* mp = sc.take<uint8_t>(static_cast<uint64_t>(Lp));
    if (!zp || !dyp || !dxp || !mp) return TC2_ERR_OOM;
    sm90_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255) / 256), 256, 0, stream>>>(z_src, zp, L, Lp);
    sm90_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255) / 256), 256, 0, stream>>>(dy_src, dyp, L, Lp);
    sm90_pad_mask_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(m_ptr, mp, L, Lp);
    z_src = zp;
    dy_src = dyp;
    dx_dst = dxp;
    m_ptr = mp;
  }

  const int clusters = std::max(1, tc2_sm90_tm::max_b7_clusters(dev, stream));
  bf* dg_ws = sc.take<bf>(Tp * 128ULL);
  bf* dt_ws = sc.take<bf>(128ULL * Tp);
  bf* dl_ws = sc.take<bf>(128ULL * Tp);
  bf* dr_ws = sc.take<bf>(128ULL * Tp);
  uint8_t* ring_ws = sc.take<uint8_t>(static_cast<uint64_t>(clusters) * 8ULL * 65536ULL);
  unsigned* flags_ws = sc.take<unsigned>(static_cast<uint64_t>(clusters) * 8ULL * 10ULL);
  if (!dg_ws || !dt_ws || !dl_ws || !dr_ws || !ring_ws || !flags_ws) return TC2_ERR_OOM;

  cudaError_t err = tc2_sm90_tm::launch_b1(
      Lp, z_src, xn, tri, dy_src, wo, wgo, go, bo_ln, bo_bias, bgo_bias, m_ptr, dg_ws, dt_ws, stream);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  {
    tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
    if (!ch.get()) return TC2_ERR_CUDA;
    const bf* A = planes;
    const bf* B = planes + 128ULL * Tp;
    if (args->outgoing) {
      err = bmm_bf16(ch.get(), CUBLAS_OP_N, CUBLAS_OP_N, B, dt_ws, dl_ws, Lp, 128);
      if (err == cudaSuccess) err = bmm_bf16(ch.get(), CUBLAS_OP_N, CUBLAS_OP_T, A, dt_ws, dr_ws, Lp, 128);
    } else {
      err = bmm_bf16(ch.get(), CUBLAS_OP_T, CUBLAS_OP_N, dt_ws, B, dl_ws, Lp, 128);
      if (err == cudaSuccess) err = bmm_bf16(ch.get(), CUBLAS_OP_N, CUBLAS_OP_N, dt_ws, A, dr_ws, Lp, 128);
    }
    if (err != cudaSuccess) return TC2_ERR_CUDA;
  }

  err = tc2_sm90_tm::launch_b7(
      Lp, args->add_residual != 0, z_src, xn, w1, wt5, dl_ws, dr_ws, dg_ws, dy_src,
      m_ptr, gi, bi, bg_bias, bp_bias, dx_dst, ring_ws, flags_ws, clusters, stream);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  if (need_pad) {
    sm90_unpad_pair_kernel<<<(L * L + 255) / 256, 256, 0, stream>>>(
        dx_dst, static_cast<bf*>(args->dz_in.ptr), L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

Tc2Status tc2_sm90a_triattn_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->keep_u8 != nullptr || args->keep_rate_ptr != nullptr) {
    return TC2_ERR_INVALID_ARG;  // W3A-4 adds fused SM90A dropout.
  }
  const int L = static_cast<int>(args->dims->L);
  const int S_pad = static_cast<int>(args->tape->ta_s_pad);
  if (L <= 0 || S_pad < L || (S_pad % 64) != 0) return TC2_ERR_INVALID_ARG;
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int end_idx = args->ending ? 1 : 0;
  const uint64_t t_dim = static_cast<uint64_t>(L) * static_cast<uint64_t>(S_pad);
  const uint64_t ntasks = 4ULL * static_cast<uint64_t>((L + 1) / 2) * static_cast<uint64_t>(S_pad / 64);

  const auto* wp = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  const auto* w4 = reinterpret_cast<const bf*>(wp + TriAttnSm90Layout::kW4);
  const auto* wb16 = reinterpret_cast<const bf*>(wp + TriAttnSm90Layout::kWb16);
  const auto* gb_f32 = reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kGbF32);
  const auto* bo_f32 = reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kBoF32);
  const auto* wo = reinterpret_cast<const bf*>(wp + TriAttnSm90Layout::kWo);
  const auto* gamma = reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kGamma);
  const auto* beta = reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kBeta);

  Sm90ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  auto* tape_u8 = static_cast<uint8_t*>(args->ctx->tape_base);
  bf* qkvg = (args->save_for_bwd && args->tape->ta_qkvg[end_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->ta_qkvg[end_idx].offset)
      : sc.take<bf>(4ULL * t_dim * 128ULL);
  bf* sbias = (args->save_for_bwd && args->tape->ta_bias[end_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->ta_bias[end_idx].offset)
      : sc.take<bf>(4ULL * t_dim);
  bf* o = (args->save_for_bwd && args->tape->ta_o[end_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->ta_o[end_idx].offset)
      : sc.take<bf>(t_dim * 128ULL);
  float* lse = (args->save_for_bwd && args->tape->ta_lse[end_idx].bytes > 0)
      ? reinterpret_cast<float*>(tape_u8 + args->tape->ta_lse[end_idx].offset)
      : sc.take<float>(4ULL * t_dim);
  int* flags_ws = sc.take<int>(2ULL);
  int* sched_ws = sc.take<int>(1ULL);
  int* fix_ws = sc.take<int>(1ULL + ntasks);
  int* any_live_ws = sc.take<int>(1ULL);
  if (!qkvg || !sbias || !o || !lse || !flags_ws || !sched_ws || !fix_ws || !any_live_ws) {
    return TC2_ERR_OOM;
  }
  bf* q = qkvg;
  bf* k = qkvg + t_dim * 128ULL;
  bf* v = qkvg + 2ULL * t_dim * 128ULL;
  bf* g = qkvg + 3ULL * t_dim * 128ULL;

  constexpr float kScale = 0.17677669529663689f;
  constexpr float kInvScale = 5.656854249492381f;
  sm90_any_live_kernel<<<1, 128, 0, stream>>>(args->masks->seq_mask_u8, L, any_live_ws);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  cudaError_t err = tc2_sm90_ta::launch_front(
      1, L, S_pad, args->eps, kInvScale, end_idx,
      static_cast<const bf*>(args->z_in.ptr), w4, wb16, gamma, beta,
      args->masks->seq_mask_u8, any_live_ws, q, k, v, g, sbias, stream);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  err = tc2_sm90_ta::launch_core_fwd(
      1, L, 4, S_pad, L, kScale, q, k, v, sbias, o, lse, flags_ws, sched_ws, fix_ws, stream);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  err = tc2_sm90_ta::launch_tail(
      1, L, S_pad, end_idx, args->add_residual != 0,
      g, o, static_cast<const bf*>(args->z_in.ptr), wo, bo_f32, gb_f32,
      args->masks->seq_mask_u8, static_cast<bf*>(args->z_out.ptr), stream);
  return err == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status tc2_sm90a_triattn_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->keep_u8 != nullptr || args->keep_rate_ptr != nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->z_in.ptr == args->dz_in.ptr || args->dz_out.ptr == args->dz_in.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  const int L = static_cast<int>(args->dims->L);
  const int S_pad = static_cast<int>(args->tape->ta_s_pad);
  if (L <= 0 || S_pad < L || (S_pad % 64) != 0) return TC2_ERR_INVALID_ARG;
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const int end_idx = args->ending ? 1 : 0;
  const uint64_t t_dim = static_cast<uint64_t>(L) * static_cast<uint64_t>(S_pad);

  const auto* wp = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  const auto* w4 = reinterpret_cast<const bf*>(wp + TriAttnSm90Layout::kW4);
  const auto* wb_f32 = reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kWbF32);
  const auto* gb_f32 = reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kGbF32);
  const auto* wo = reinterpret_cast<const bf*>(wp + TriAttnSm90Layout::kWo);
  const auto* gamma = reinterpret_cast<const float*>(wp + TriAttnSm90Layout::kGamma);

  const auto* tape_u8 = static_cast<const uint8_t*>(args->ctx->tape_base);
  const auto& td = *args->tape;
  if (td.ta_qkvg[end_idx].bytes == 0 || td.ta_bias[end_idx].bytes == 0 ||
      td.ta_o[end_idx].bytes == 0 || td.ta_lse[end_idx].bytes == 0) {
    return TC2_ERR_INVALID_ARG;
  }
  const auto* qkvg = reinterpret_cast<const bf*>(tape_u8 + td.ta_qkvg[end_idx].offset);
  const auto* q = qkvg;
  const auto* k = qkvg + t_dim * 128ULL;
  const auto* v = qkvg + 2ULL * t_dim * 128ULL;
  const auto* g = qkvg + 3ULL * t_dim * 128ULL;
  const auto* sbias = reinterpret_cast<const bf*>(tape_u8 + td.ta_bias[end_idx].offset);
  const auto* o = reinterpret_cast<const bf*>(tape_u8 + td.ta_o[end_idx].offset);
  const auto* lse = reinterpret_cast<const float*>(tape_u8 + td.ta_lse[end_idx].offset);

  Sm90ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  // Matches tc2_tape_planner.cpp:728 (single slab keeps H100 L=256 within 90 MiB scratch).
  constexpr int p_slabs = 1;
  const uint64_t s_sq4 = 4ULL * static_cast<uint64_t>(S_pad) * static_cast<uint64_t>(S_pad);
  bf* dO_ws = sc.take<bf>(t_dim * 128ULL);
  bf* dG_ws = sc.take<bf>(t_dim * 128ULL);
  bf* dq_ws = sc.take<bf>(t_dim * 128ULL);
  bf* dk_ws = sc.take<bf>(t_dim * 128ULL);
  bf* dv_ws = sc.take<bf>(t_dim * 128ULL);
  float* delta_ws = sc.take<float>(4ULL * t_dim);
  float* dbias_ws = sc.take<float>(s_sq4);
  float* slab_ws = sc.take<float>(static_cast<uint64_t>(p_slabs) * s_sq4);
  if (!dO_ws || !dG_ws || !dq_ws || !dk_ws || !dv_ws || !delta_ws || !dbias_ws || !slab_ws) {
    return TC2_ERR_OOM;
  }

  constexpr float kScale = 0.17677669529663689f;
  cudaError_t err = tc2_sm90_ta::launch_gate_bwd(
      1, L, S_pad, end_idx, args->add_residual != 0,
      static_cast<const bf*>(args->dz_out.ptr), g, o, wo, gb_f32, args->masks->seq_mask_u8,
      dO_ws, dG_ws, static_cast<bf*>(args->dz_in.ptr), delta_ws, stream);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  bool ran_concurrent = false;
  if (p_slabs == 1 && L >= 256) {
    BwdSyncSlot* slot = nullptr;
    bool is_capturing = false;
    const cudaError_t eq = ensure_bwd_sync(
        dev, stream, nullptr, &slot, /*allow_create=*/true, &is_capturing);
    if (eq != cudaSuccess) return TC2_ERR_CUDA;
    if (slot && slot->side_stream && slot->ev_fork && slot->ev_join) {
      std::lock_guard<std::mutex> slk(slot->mu);
      cudaError_t ef = cudaEventRecord(slot->ev_fork, stream);
      if (ef != cudaSuccess) return TC2_ERR_CUDA;
      ef = cudaStreamWaitEvent(slot->side_stream, slot->ev_fork, 0);
      if (ef != cudaSuccess) return TC2_ERR_CUDA;
      // Launch dQ (32 CTAs @ S=512, 40 CTAs @ S=640) FIRST on high-priority side_stream and
      // give its dbias memset a 50 us globaltimer head-start so persistent dKV (132 CTAs) runs
      // on the remaining SMs instead of starving dQ out of the GPU.
      constexpr uint32_t kKvHeadstartNs = 50000u;
      const cudaError_t eq_l = tc2_sm90_ta::launch_bwd_q(
          1, L, 4, S_pad, L, kScale, q, k, v, sbias, dO_ws, lse, delta_ws,
          slab_ws, dbias_ws, dq_ws, p_slabs, slot->side_stream);
      sm90_kv_headstart_kernel<<<1, 1, 0, stream>>>(kKvHeadstartNs);
      const cudaError_t eh_l = cudaGetLastError();
      const cudaError_t ekv_l = tc2_sm90_ta::launch_bwd_kv(
          1, L, 4, S_pad, L, kScale, q, k, v, sbias, dO_ws, lse, delta_ws, dk_ws, dv_ws, stream);
      const cudaError_t ej = cudaEventRecord(slot->ev_join, slot->side_stream);
      // Do not wait on ev_join if recording it failed (avoids waiting on a stale/empty event).
      const cudaError_t ew = (ej == cudaSuccess)
                                 ? cudaStreamWaitEvent(stream, slot->ev_join, 0)
                                 : ej;
      if (eq_l != cudaSuccess || eh_l != cudaSuccess || ekv_l != cudaSuccess ||
          ej != cudaSuccess || ew != cudaSuccess) {
        if ((ej != cudaSuccess || ew != cudaSuccess) && !is_capturing) {
          cudaStreamSynchronize(slot->side_stream);
        }
        return TC2_ERR_CUDA;
      }
      ran_concurrent = true;
    }
  }
  if (!ran_concurrent) {
    err = tc2_sm90_ta::launch_bwd_kv(
        1, L, 4, S_pad, L, kScale, q, k, v, sbias, dO_ws, lse, delta_ws, dk_ws, dv_ws, stream);
    if (err != cudaSuccess) return TC2_ERR_CUDA;

    err = tc2_sm90_ta::launch_bwd_q(
        1, L, 4, S_pad, L, kScale, q, k, v, sbias, dO_ws, lse, delta_ws,
        slab_ws, dbias_ws, dq_ws, p_slabs, stream);
    if (err != cudaSuccess) return TC2_ERR_CUDA;
  }

  err = tc2_sm90_ta::launch_head_bwd(
      1, L, S_pad, args->eps, end_idx, args->add_residual != 0,
      dq_ws, dk_ws, dv_ws, dG_ws, dbias_ws, static_cast<const bf*>(args->z_in.ptr),
      w4, wb_f32, gamma, args->masks->seq_mask_u8, static_cast<bf*>(args->dz_in.ptr), stream);
  return err == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status tc2_sm90a_trimul_dispatch_fwd(const Tc2TriMulFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L <= 0 || args->dims->C_z != 128u || !args->z_in.ptr || !args->z_out.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L >= 128 && L <= 256 && (L % 8) == 0) {
    return tc2::sm90a_fused_tm::tc2_sm90a_trimul_fused_fwd(args);
  }
  const int Lp = (L + 7) & ~7;
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  if (L <= 256 && Lp >= 128 && Lp <= 256 && static_cast<uint32_t>(Lp) <= args->tape->tm_l_pad) {
    const uint64_t Tp = static_cast<uint64_t>(Lp) * static_cast<uint64_t>(Lp);
    Sm90ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
    bf* z_pad = sc.take<bf>(Tp * 128ULL);
    bf* o_pad = sc.take<bf>(Tp * 128ULL);
    uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp));
    uint8_t* k_pad = args->keep_u8 ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * 128ULL) : nullptr;
    if (!z_pad || !o_pad || !m_pad || (args->keep_u8 && !k_pad)) return TC2_ERR_OOM;
    sm90_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255) / 256), 256, 0, stream>>>(
        static_cast<const bf*>(args->z_in.ptr), z_pad, L, Lp);
    sm90_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(
        args->masks->seq_mask_u8, m_pad, args->keep_u8, k_pad, L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    const uint64_t used = align256(sc.cur);
    Tc2ExecContext sub_ctx = *args->ctx;
    sub_ctx.scratch_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + used;
    sub_ctx.scratch_bytes = (args->ctx->scratch_bytes > used) ? (args->ctx->scratch_bytes - used) : 0ULL;
    Tc2Dims dims_p = *args->dims; dims_p.L = static_cast<uint32_t>(Lp);
    Tc2MaskViews masks_p = *args->masks; masks_p.seq_mask_u8 = m_pad; masks_p.L = static_cast<uint32_t>(Lp);
    Tc2TriMulFwdArgs a_p = *args;
    a_p.ctx = &sub_ctx; a_p.dims = &dims_p; a_p.masks = &masks_p;
    a_p.z_in = Tc2ConstTensorView{z_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
    a_p.z_out = Tc2TensorView{o_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
    a_p.keep_u8 = k_pad;
    const Tc2Status st = tc2::sm90a_fused_tm::tc2_sm90a_trimul_fused_fwd(&a_p);
    if (st != TC2_OK) return st;
    sm90_unpad_pair_kernel<<<static_cast<unsigned>((static_cast<uint64_t>(L) * L + 255) / 256), 256, 0, stream>>>(
        o_pad, static_cast<bf*>(args->z_out.ptr), L, Lp);
    return cudaGetLastError() == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
  }
  if (!args->keep_u8) {
    return tc2_sm90a_trimul_fwd(args);
  }
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  Sm90ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  bf* sub_ws = sc.take<bf>(T * 128ULL);
  if (!sub_ws) return TC2_ERR_OOM;
  const uint64_t used = align256(sc.cur);
  Tc2ExecContext sub_ctx = *args->ctx;
  sub_ctx.scratch_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + used;
  sub_ctx.scratch_bytes = (args->ctx->scratch_bytes > used) ? (args->ctx->scratch_bytes - used) : 0ULL;
  Tc2TriMulFwdArgs a_f = *args;
  a_f.ctx = &sub_ctx;
  a_f.z_out = Tc2TensorView{sub_ws, T, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_f.keep_u8 = nullptr; a_f.keep_rate_ptr = nullptr; a_f.add_residual = 0u;
  const Tc2Status st = tc2_sm90a_trimul_fwd(&a_f);
  if (st != TC2_OK) return st;
  if (args->add_residual) {
    launch_drop_res_fwd<false, true>(
        sub_ws, static_cast<const bf*>(args->z_in.ptr), static_cast<bf*>(args->z_out.ptr),
        args->masks->seq_mask_u8, args->keep_u8, args->keep_rate_ptr, L, stream);
  } else {
    launch_drop_res_fwd<false, false>(
        sub_ws, nullptr, static_cast<bf*>(args->z_out.ptr),
        args->masks->seq_mask_u8, args->keep_u8, args->keep_rate_ptr, L, stream);
  }
  return cudaGetLastError() == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status tc2_sm90a_trimul_dispatch_bwd(const Tc2TriMulBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L <= 0 || args->dims->C_z != 128u || !args->z_in.ptr || !args->dz_out.ptr || !args->dz_in.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L >= 128 && L <= 256 && (L % 8) == 0) {
    return tc2::sm90a_fused_tm::tc2_sm90a_trimul_fused_bwd(args);
  }
  const int Lp = (L + 7) & ~7;
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  if (L <= 256 && Lp >= 128 && Lp <= 256 && static_cast<uint32_t>(Lp) <= args->tape->tm_l_pad) {
    const uint64_t Tp = static_cast<uint64_t>(Lp) * static_cast<uint64_t>(Lp);
    Sm90ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
    bf* z_pad = sc.take<bf>(Tp * 128ULL);
    bf* dy_pad = sc.take<bf>(Tp * 128ULL);
    bf* dx_pad = sc.take<bf>(Tp * 128ULL);
    uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp));
    uint8_t* k_pad = args->keep_u8 ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * 128ULL) : nullptr;
    if (!z_pad || !dy_pad || !dx_pad || !m_pad || (args->keep_u8 && !k_pad)) return TC2_ERR_OOM;
    sm90_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255) / 256), 256, 0, stream>>>(
        static_cast<const bf*>(args->z_in.ptr), z_pad, L, Lp);
    sm90_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255) / 256), 256, 0, stream>>>(
        static_cast<const bf*>(args->dz_out.ptr), dy_pad, L, Lp);
    sm90_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(
        args->masks->seq_mask_u8, m_pad, args->keep_u8, k_pad, L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    const uint64_t used = align256(sc.cur);
    Tc2ExecContext sub_ctx = *args->ctx;
    sub_ctx.scratch_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + used;
    sub_ctx.scratch_bytes = (args->ctx->scratch_bytes > used) ? (args->ctx->scratch_bytes - used) : 0ULL;
    Tc2Dims dims_p = *args->dims; dims_p.L = static_cast<uint32_t>(Lp);
    Tc2MaskViews masks_p = *args->masks; masks_p.seq_mask_u8 = m_pad; masks_p.L = static_cast<uint32_t>(Lp);
    Tc2TriMulBwdArgs a_p = *args;
    a_p.ctx = &sub_ctx; a_p.dims = &dims_p; a_p.masks = &masks_p;
    a_p.z_in = Tc2ConstTensorView{z_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
    a_p.dz_out = Tc2ConstTensorView{dy_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
    a_p.dz_in = Tc2TensorView{dx_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
    a_p.keep_u8 = k_pad;
    const Tc2Status st = tc2::sm90a_fused_tm::tc2_sm90a_trimul_fused_bwd(&a_p);
    if (st != TC2_OK) return st;
    sm90_unpad_pair_kernel<<<static_cast<unsigned>((static_cast<uint64_t>(L) * L + 255) / 256), 256, 0, stream>>>(
        dx_pad, static_cast<bf*>(args->dz_in.ptr), L, Lp);
    return cudaGetLastError() == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
  }
  if (!args->keep_u8) {
    return tc2_sm90a_trimul_bwd(args);
  }
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  Sm90ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  bf* dsub_ws = sc.take<bf>(T * 128ULL);
  if (!dsub_ws) return TC2_ERR_OOM;
  launch_drop_bwd<false>(
      static_cast<const bf*>(args->dz_out.ptr), dsub_ws,
      args->masks->seq_mask_u8, args->keep_u8, args->keep_rate_ptr, L, stream);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  const uint64_t used = align256(sc.cur);
  Tc2ExecContext sub_ctx = *args->ctx;
  sub_ctx.scratch_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + used;
  sub_ctx.scratch_bytes = (args->ctx->scratch_bytes > used) ? (args->ctx->scratch_bytes - used) : 0ULL;
  Tc2TriMulBwdArgs a_b = *args;
  a_b.ctx = &sub_ctx;
  a_b.dz_out = Tc2ConstTensorView{dsub_ws, T, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_b.keep_u8 = nullptr; a_b.keep_rate_ptr = nullptr; a_b.add_residual = 0u;
  const Tc2Status st = tc2_sm90a_trimul_bwd(&a_b);
  if (st != TC2_OK) return st;
  if (args->add_residual) {
    launch_res_add_bwd(
        static_cast<bf*>(args->dz_in.ptr), static_cast<const bf*>(args->dz_out.ptr),
        args->masks->seq_mask_u8, L, stream);
  }
  return cudaGetLastError() == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status tc2_sm90a_triattn_dispatch_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L <= 0 || args->dims->C_z != 128u || !args->z_in.ptr || !args->z_out.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L >= 64 && L <= 256 && (L % 8) == 0) {
    return tc2::sm90a_short::tc2_sm90a_triattn_short_fwd(args);
  }
  const int Lp = (L + 7) & ~7;
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  if (L <= 256 && Lp >= 64 && Lp <= 256 &&
      (args->tape->ta_s_pad == 0u || static_cast<uint32_t>(Lp) == args->tape->ta_s_pad)) {
    const uint64_t Tp = static_cast<uint64_t>(Lp) * static_cast<uint64_t>(Lp);
    Sm90ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
    bf* z_pad = sc.take<bf>(Tp * 128ULL);
    bf* o_pad = sc.take<bf>(Tp * 128ULL);
    uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp));
    uint8_t* k_pad = args->keep_u8 ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * 128ULL) : nullptr;
    if (!z_pad || !o_pad || !m_pad || (args->keep_u8 && !k_pad)) return TC2_ERR_OOM;
    sm90_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255) / 256), 256, 0, stream>>>(
        static_cast<const bf*>(args->z_in.ptr), z_pad, L, Lp);
    sm90_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(
        args->masks->seq_mask_u8, m_pad, args->keep_u8, k_pad, L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    const uint64_t used = align256(sc.cur);
    Tc2ExecContext sub_ctx = *args->ctx;
    sub_ctx.scratch_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + used;
    sub_ctx.scratch_bytes = (args->ctx->scratch_bytes > used) ? (args->ctx->scratch_bytes - used) : 0ULL;
    Tc2Dims dims_p = *args->dims; dims_p.L = static_cast<uint32_t>(Lp);
    Tc2MaskViews masks_p = *args->masks; masks_p.seq_mask_u8 = m_pad; masks_p.L = static_cast<uint32_t>(Lp);
    Tc2TriAttnFwdArgs a_p = *args;
    a_p.ctx = &sub_ctx; a_p.dims = &dims_p; a_p.masks = &masks_p;
    a_p.z_in = Tc2ConstTensorView{z_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
    a_p.z_out = Tc2TensorView{o_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
    a_p.keep_u8 = k_pad;
    const Tc2Status st = tc2::sm90a_short::tc2_sm90a_triattn_short_fwd(&a_p);
    if (st != TC2_OK) return st;
    sm90_unpad_pair_kernel<<<static_cast<unsigned>((static_cast<uint64_t>(L) * L + 255) / 256), 256, 0, stream>>>(
        o_pad, static_cast<bf*>(args->z_out.ptr), L, Lp);
    return cudaGetLastError() == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
  }
  if (!args->keep_u8) {
    return tc2_sm90a_triattn_fwd(args);
  }
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  Sm90ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  bf* sub_ws = sc.take<bf>(T * 128ULL);
  if (!sub_ws) return TC2_ERR_OOM;
  const uint64_t used = align256(sc.cur);
  Tc2ExecContext sub_ctx = *args->ctx;
  sub_ctx.scratch_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + used;
  sub_ctx.scratch_bytes = (args->ctx->scratch_bytes > used) ? (args->ctx->scratch_bytes - used) : 0ULL;
  Tc2TriAttnFwdArgs a_f = *args;
  a_f.ctx = &sub_ctx;
  a_f.z_out = Tc2TensorView{sub_ws, T, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_f.keep_u8 = nullptr; a_f.keep_rate_ptr = nullptr; a_f.add_residual = 0u;
  const Tc2Status st = tc2_sm90a_triattn_fwd(&a_f);
  if (st != TC2_OK) return st;
  if (args->ending) {
    if (args->add_residual) {
      launch_drop_res_fwd<true, true>(
          sub_ws, static_cast<const bf*>(args->z_in.ptr), static_cast<bf*>(args->z_out.ptr),
          args->masks->seq_mask_u8, args->keep_u8, args->keep_rate_ptr, L, stream);
    } else {
      launch_drop_res_fwd<true, false>(
          sub_ws, nullptr, static_cast<bf*>(args->z_out.ptr),
          args->masks->seq_mask_u8, args->keep_u8, args->keep_rate_ptr, L, stream);
    }
  } else {
    if (args->add_residual) {
      launch_drop_res_fwd<false, true>(
          sub_ws, static_cast<const bf*>(args->z_in.ptr), static_cast<bf*>(args->z_out.ptr),
          args->masks->seq_mask_u8, args->keep_u8, args->keep_rate_ptr, L, stream);
    } else {
      launch_drop_res_fwd<false, false>(
          sub_ws, nullptr, static_cast<bf*>(args->z_out.ptr),
          args->masks->seq_mask_u8, args->keep_u8, args->keep_rate_ptr, L, stream);
    }
  }
  return cudaGetLastError() == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status tc2_sm90a_triattn_dispatch_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L <= 0 || args->dims->C_z != 128u || !args->z_in.ptr || !args->dz_out.ptr || !args->dz_in.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L >= 64 && L <= 256 && (L % 8) == 0) {
    if (args->tape->ta_s_pad == 0u || args->tape->ta_s_pad == static_cast<uint32_t>(L)) {
      return tc2::sm90a_fused_ta::tc2_sm90a_triattn_fused_bwd(args);
    }
    return tc2::sm90a_short::tc2_sm90a_triattn_short_bwd(args);
  }
  const int Lp = (L + 7) & ~7;
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  if (L <= 256 && Lp >= 64 && Lp <= 256 &&
      (args->tape->ta_s_pad == 0u || static_cast<uint32_t>(Lp) == args->tape->ta_s_pad)) {
    const uint64_t Tp = static_cast<uint64_t>(Lp) * static_cast<uint64_t>(Lp);
    Sm90ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
    bf* z_pad = sc.take<bf>(Tp * 128ULL);
    bf* dy_pad = sc.take<bf>(Tp * 128ULL);
    bf* dx_pad = sc.take<bf>(Tp * 128ULL);
    uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp));
    uint8_t* k_pad = args->keep_u8 ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * 128ULL) : nullptr;
    if (!z_pad || !dy_pad || !dx_pad || !m_pad || (args->keep_u8 && !k_pad)) return TC2_ERR_OOM;
    sm90_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255) / 256), 256, 0, stream>>>(
        static_cast<const bf*>(args->z_in.ptr), z_pad, L, Lp);
    sm90_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255) / 256), 256, 0, stream>>>(
        static_cast<const bf*>(args->dz_out.ptr), dy_pad, L, Lp);
    sm90_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(
        args->masks->seq_mask_u8, m_pad, args->keep_u8, k_pad, L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    const uint64_t used = align256(sc.cur);
    Tc2ExecContext sub_ctx = *args->ctx;
    sub_ctx.scratch_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + used;
    sub_ctx.scratch_bytes = (args->ctx->scratch_bytes > used) ? (args->ctx->scratch_bytes - used) : 0ULL;
    Tc2Dims dims_p = *args->dims; dims_p.L = static_cast<uint32_t>(Lp);
    Tc2MaskViews masks_p = *args->masks; masks_p.seq_mask_u8 = m_pad; masks_p.L = static_cast<uint32_t>(Lp);
    Tc2TriAttnBwdArgs a_p = *args;
    a_p.ctx = &sub_ctx; a_p.dims = &dims_p; a_p.masks = &masks_p;
    a_p.z_in = Tc2ConstTensorView{z_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
    a_p.dz_out = Tc2ConstTensorView{dy_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
    a_p.dz_in = Tc2TensorView{dx_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
    a_p.keep_u8 = k_pad;
    const Tc2Status st = (a_p.tape->ta_s_pad == 0u || a_p.tape->ta_s_pad == static_cast<uint32_t>(Lp))
                             ? tc2::sm90a_fused_ta::tc2_sm90a_triattn_fused_bwd(&a_p)
                             : tc2::sm90a_short::tc2_sm90a_triattn_short_bwd(&a_p);
    if (st != TC2_OK) return st;
    sm90_unpad_pair_kernel<<<static_cast<unsigned>((static_cast<uint64_t>(L) * L + 255) / 256), 256, 0, stream>>>(
        dx_pad, static_cast<bf*>(args->dz_in.ptr), L, Lp);
    return cudaGetLastError() == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
  }
  if (!args->keep_u8) {
    return tc2_sm90a_triattn_bwd(args);
  }
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  Sm90ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  bf* dsub_ws = sc.take<bf>(T * 128ULL);
  if (!dsub_ws) return TC2_ERR_OOM;
  if (args->ending) {
    launch_drop_bwd<true>(
        static_cast<const bf*>(args->dz_out.ptr), dsub_ws,
        args->masks->seq_mask_u8, args->keep_u8, args->keep_rate_ptr, L, stream);
  } else {
    launch_drop_bwd<false>(
        static_cast<const bf*>(args->dz_out.ptr), dsub_ws,
        args->masks->seq_mask_u8, args->keep_u8, args->keep_rate_ptr, L, stream);
  }
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  const uint64_t used = align256(sc.cur);
  Tc2ExecContext sub_ctx = *args->ctx;
  sub_ctx.scratch_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + used;
  sub_ctx.scratch_bytes = (args->ctx->scratch_bytes > used) ? (args->ctx->scratch_bytes - used) : 0ULL;
  Tc2TriAttnBwdArgs a_b = *args;
  a_b.ctx = &sub_ctx;
  a_b.dz_out = Tc2ConstTensorView{dsub_ws, T, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_b.keep_u8 = nullptr; a_b.keep_rate_ptr = nullptr; a_b.add_residual = 0u;
  const Tc2Status st = tc2_sm90a_triattn_bwd(&a_b);
  if (st != TC2_OK) return st;
  if (args->add_residual) {
    launch_res_add_bwd(
        static_cast<bf*>(args->dz_in.ptr), static_cast<const bf*>(args->dz_out.ptr),
        args->masks->seq_mask_u8, L, stream);
  }
  return cudaGetLastError() == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
}

}  // namespace tc2::trunk
