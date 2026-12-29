// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Typed, zero-ScratchPool, zero-cudaMalloc stream-ordered TriAttn adapter for SM120A/SM80/SM86/SM89.
// Separate TU from TriMul to prevent vendor/trimul_sm80 vs vendor/triattn_sm80 sm80_common.cuh collision
// and preserve per-TU nvcc register heuristics.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "kernel_runtime.cuh"
#include "tc2_fj_capture_safe.cuh"
#include "triattn_gen_sm80.cuh"
#include "vendor/triattn_sm80/attn_bwd_dq_sm80.cuh"
#include "vendor/triattn_sm80/attn_bwd_dkv_sm80.cuh"

#include "../core/tc2_trunk_internal.hpp"
#include "../core/tc2_weight_layout.hpp"
#include "adapter_warmup.cuh"

namespace tc2::trunk {
namespace {

using bf = __nv_bfloat16;

constexpr uint64_t align256(uint64_t n) noexcept {
  return (n + 255ULL) & ~255ULL;
}

inline int current_device(const Tc2ExecContext* ctx) noexcept {
  if (ctx) return static_cast<int>(ctx->device_ordinal);
  int dev = 0;
  cudaGetDevice(&dev);
  return dev;
}

struct TaScratchBump {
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

__global__ void __launch_bounds__(256) ta_pad_pair_kernel(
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

__global__ void __launch_bounds__(256) ta_unpad_pair_kernel(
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

__global__ void ta_pad_mask_keep_kernel(
    const uint8_t* __restrict__ mask_in, uint8_t* __restrict__ mask_out,
    const uint8_t* __restrict__ keep_in, uint8_t* __restrict__ keep_out,
    int L, int Lp) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < Lp) {
    mask_out[i] = (i < L && mask_in) ? mask_in[i] : 0u;
    if (keep_out) {
      for (int c = 0; c < 128; ++c) {
        keep_out[static_cast<size_t>(i) * 128 + c] =
            (i < L && keep_in) ? keep_in[static_cast<size_t>(i) * 128 + c] : 0u;
      }
    }
  }
}

__global__ void ta_compute_any_live_kernel(
    const uint8_t* __restrict__ mask, int* __restrict__ any_live, int L) {
  int found = 0;
  for (int i = threadIdx.x; i < L; i += blockDim.x) {
    if (mask[i] != 0) found = 1;
  }
  found = __syncthreads_or(found);
  if (threadIdx.x == 0) *any_live = found;
}

__global__ void __launch_bounds__(256) ta_bias_planes_devguard_kernel(
    const bf* __restrict__ y, const uint8_t* __restrict__ mask,
    const int* __restrict__ any_live, bf* __restrict__ bias,
    int64_t ldy, int col0, int H, int L) {
  const size_t LL = static_cast<size_t>(L) * L;
  const size_t t = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (t >= LL) return;
  const size_t b = t % L;
  const bool keep = (mask == nullptr) || (mask[b] != 0) || (b == 0 && (*any_live == 0));
  const bf neg = __float2bfloat16_rn(a100::bf16_min_f());
  for (int h = 0; h < H; ++h) {
    bias[static_cast<size_t>(h) * LL + t] = keep ? y[t * ldy + col0 + h] : neg;
  }
}

__global__ void __launch_bounds__(512) ta_gate_rows_guarded_kernel(
    const bf* __restrict__ o, const bf* __restrict__ g, const uint8_t* __restrict__ row_valid,
    bf* __restrict__ a, int64_t ldg, size_t T, int DHp, int L) {
  const size_t t = static_cast<size_t>(blockIdx.x) * 8 + threadIdx.y;
  if (t >= T) return;
  const int c = threadIdx.x;
  if (row_valid && (!row_valid[t / L] || !row_valid[t % L])) {
    a100::stg128(a + t * DHp + c * 8, make_uint4(0u, 0u, 0u, 0u));
    return;
  }
  const uint4 ov = a100::ldg128(o + t * DHp + c * 8);
  const uint4 gv = a100::ldg128(g + t * ldg + c * 8);
  a100::stg128(a + t * DHp + c * 8, make_uint4(
      a100::gate_pair(ov.x, gv.x), a100::gate_pair(ov.y, gv.y),
      a100::gate_pair(ov.z, gv.z), a100::gate_pair(ov.w, gv.w)));
}

__global__ void __launch_bounds__(512) ta_out_rows_bias_kernel(
    const bf* __restrict__ y, const bf* __restrict__ bo, const bf* __restrict__ res,
    bf* __restrict__ out, size_t T, int L, int D, int transposed, const uint8_t* row_valid,
    const uint8_t* keep_u8, const float* kr_ptr) {
  const size_t t = static_cast<size_t>(blockIdx.x) * 8 + threadIdx.y;
  if (t >= T) return;
  const int c = threadIdx.x;
  const size_t row = a100::module_row(t, L, transposed);
  if (row_valid && (!row_valid[t / L] || !row_valid[t % L])) {
    a100::stg128(out + row * D + c * 8, make_uint4(0u, 0u, 0u, 0u));
    return;
  }
  uint4 yv = a100::ldg128(y + t * D + c * 8);
  if (bo != nullptr) {
    const uint4 bv = a100::ldg128(bo + c * 8);
    yv = make_uint4(a100::add_bf16x2(yv.x, bv.x), a100::add_bf16x2(yv.y, bv.y),
                    a100::add_bf16x2(yv.z, bv.z), a100::add_bf16x2(yv.w, bv.w));
  }
  if (keep_u8 != nullptr && kr_ptr != nullptr) {
    const float inv_kr = 1.0f / __ldg(kr_ptr);
    const size_t bcol = t % static_cast<size_t>(L);
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(keep_u8 + bcol * D + c * 8));
    yv = tc2_a100::apply_keep_u8_u4(yv, kv, inv_kr);
  }
  if (res != nullptr) {
    const uint4 rv = a100::ldg128(res + row * D + c * 8);
    yv = make_uint4(
        a100::add_bf16x2(rv.x, yv.x), a100::add_bf16x2(rv.y, yv.y),
        a100::add_bf16x2(rv.z, yv.z), a100::add_bf16x2(rv.w, yv.w));
  }
  a100::stg128(out + row * D + c * 8, yv);
}

__global__ void __launch_bounds__(512) ta_dy_rows_drop_kernel(
    const bf* __restrict__ dout, const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr, const uint8_t* __restrict__ row_valid,
    bf* __restrict__ dy, size_t T, int L, int D, int transposed) {
  const size_t t = static_cast<size_t>(blockIdx.x) * 8 + threadIdx.y;
  if (t >= T) return;
  const int c = threadIdx.x;
  if (row_valid && (!row_valid[t / L] || !row_valid[t % L])) {
    a100::stg128(dy + t * D + c * 8, make_uint4(0u, 0u, 0u, 0u));
    return;
  }
  const size_t row = a100::module_row(t, L, transposed);
  uint4 v = a100::ldg128(dout + row * D + c * 8);
  if (keep_u8 != nullptr && kr_ptr != nullptr) {
    const float inv_kr = 1.0f / __ldg(kr_ptr);
    const size_t bcol = t % static_cast<size_t>(L);
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(keep_u8 + bcol * D + c * 8));
    v = tc2_a100::apply_keep_u8_u4(v, kv, inv_kr);
  }
  a100::stg128(dy + t * D + c * 8, v);
}

inline cudaError_t ta_gemm_bf16(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const bf* A, int lda, const bf* B, int ldb, bf* C, int ldc) {
  const float alpha = 1.0f, beta = 0.0f;
  const cublasStatus_t st = cublasGemmEx(
      handle, transa, transb, m, n, k,
      &alpha, A, CUDA_R_16BF, lda,
      B, CUDA_R_16BF, ldb,
      &beta, C, CUDA_R_16BF, ldc,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}

inline int pick_bm_fwd(int L) noexcept {
  if ((L % 128) == 64 && L <= 192) return 64;
  return 128;
}

inline int pick_bm_bwd(int L) noexcept {
  return (L <= 640) ? 64 : 128;
}

inline cudaError_t dispatch_attn_fwd(
    const a100::Attn2Params& ap, int L, int bm, cudaStream_t stream, bool warmup = false) {
  const bool qtail64 = (L % 64) != 0 || (L % 4) != 0;
  const bool qtail128 = (L % 128) != 0 || (L % 2) != 0;
  const bool ktail = (L % 32) != 0;
  if (bm == 64) {
    if (!qtail64 && !ktail) {
      using G = tc2_a100::AttnGenCfg<64, 32, 4, 4, 32, 2, false, false>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_fwd_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_fwd_gen_kernel<G><<<dim3((L + 63) / 64, (L + G::R - 1) / G::R, ap.H), G::NTHR, G::SMEM, stream>>>(ap);
    } else if (!ktail) {
      using G = tc2_a100::AttnGenCfg<64, 32, 4, 4, 32, 2, true, false>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_fwd_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_fwd_gen_kernel<G><<<dim3((L + 63) / 64, (L + G::R - 1) / G::R, ap.H), G::NTHR, G::SMEM, stream>>>(ap);
    } else {
      using G = tc2_a100::AttnGenCfg<64, 32, 4, 4, 32, 2, true, true>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_fwd_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_fwd_gen_kernel<G><<<dim3((L + 63) / 64, (L + G::R - 1) / G::R, ap.H), G::NTHR, G::SMEM, stream>>>(ap);
    }
  } else {
    if (!qtail128 && !ktail) {
      using G = a100::Attn2Cfg<32, 2, 4, 32, 2, false, 0>;
      auto e = tc2_fj_runtime::set_smem((const void*)a100::attn2_fwd_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      a100::attn2_fwd_kernel<G><<<dim3(L / 128, L / 2, ap.H), G::NTHR, G::SMEM, stream>>>(ap);
    } else if (!ktail) {
      using G = tc2_a100::AttnGenCfg<128, 32, 2, 4, 32, 2, true, false>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_fwd_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_fwd_gen_kernel<G><<<dim3((L + 127) / 128, (L + G::R - 1) / G::R, ap.H), G::NTHR, G::SMEM, stream>>>(ap);
    } else {
      using G = tc2_a100::AttnGenCfg<128, 32, 2, 4, 32, 2, true, true>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_fwd_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_fwd_gen_kernel<G><<<dim3((L + 127) / 128, (L + G::R - 1) / G::R, ap.H), G::NTHR, G::SMEM, stream>>>(ap);
    }
  }
  return cudaGetLastError();
}

template <bool DB_ATOMIC>
inline cudaError_t dispatch_attn_dq(
    const tc2_a100::DqGenParams& dqp, int L, int bm, cudaStream_t stream, bool warmup = false) {
  const bool qtail64 = (L % 64) != 0 || (L % 4) != 0;
  const bool qtail128 = (L % 128) != 0 || (L % 4) != 0;
  const bool ktail = (L % 32) != 0;
  if (bm == 64) {
    if (!qtail64 && !ktail) {
      using G = tc2_a100::DqGenCfg<64, 32, 4, 2, 32, 2, false, false, DB_ATOMIC>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dq_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_bwd_dq_gen_kernel<G><<<dim3((L + 63) / 64, (L + 3) / 4, dqp.H), G::NTHR, G::SMEM, stream>>>(dqp);
    } else if (!ktail) {
      using G = tc2_a100::DqGenCfg<64, 32, 4, 2, 32, 2, true, false, DB_ATOMIC>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dq_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_bwd_dq_gen_kernel<G><<<dim3((L + 63) / 64, (L + 3) / 4, dqp.H), G::NTHR, G::SMEM, stream>>>(dqp);
    } else {
      using G = tc2_a100::DqGenCfg<64, 32, 4, 2, 32, 2, true, true, DB_ATOMIC>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dq_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_bwd_dq_gen_kernel<G><<<dim3((L + 63) / 64, (L + 3) / 4, dqp.H), G::NTHR, G::SMEM, stream>>>(dqp);
    }
  } else {
    if (!qtail128 && !ktail && !DB_ATOMIC) {
      using G = a100::Dq2Cfg<32, 4, 3, 32, 1, false>;
      auto e = tc2_fj_runtime::set_smem((const void*)a100::attn2_bwd_dq_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      a100::Dq2Params orig{};
      orig.q = dqp.q; orig.k = dqp.k; orig.v = dqp.v;
      orig.dov = dqp.dov; orig.bias = dqp.bias; orig.rowmask = nullptr;
      orig.lse = dqp.lse; orig.delta = dqp.delta; orig.dq = dqp.dq; orig.dbp = dqp.dbp;
      orig.lq = dqp.lq; orig.lk = dqp.lk; orig.lv = dqp.lv; orig.ld = dqp.ld; orig.ldq = dqp.ldq;
      orig.L = dqp.L; orig.H = dqp.H; orig.ZH = dqp.ZH; orig.scl = dqp.scl; orig.sm_scale = dqp.sm_scale;
      a100::attn2_bwd_dq_kernel<G><<<dim3(L / 128, L / 4, dqp.H), G::NTHR, G::SMEM, stream>>>(orig);
    } else if (!qtail128 && !ktail) {
      using G = tc2_a100::DqGenCfg<128, 32, 4, 3, 32, 1, false, false, DB_ATOMIC>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dq_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_bwd_dq_gen_kernel<G><<<dim3((L + 127) / 128, (L + 3) / 4, dqp.H), G::NTHR, G::SMEM, stream>>>(dqp);
    } else if (!ktail) {
      using G = tc2_a100::DqGenCfg<128, 32, 4, 3, 32, 1, true, false, DB_ATOMIC>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dq_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_bwd_dq_gen_kernel<G><<<dim3((L + 127) / 128, (L + 3) / 4, dqp.H), G::NTHR, G::SMEM, stream>>>(dqp);
    } else {
      using G = tc2_a100::DqGenCfg<128, 32, 4, 3, 32, 1, true, true, DB_ATOMIC>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dq_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_bwd_dq_gen_kernel<G><<<dim3((L + 127) / 128, (L + 3) / 4, dqp.H), G::NTHR, G::SMEM, stream>>>(dqp);
    }
  }
  return cudaGetLastError();
}

inline cudaError_t dispatch_attn_dkv(
    const a100::Dkv2Params& dkcp, int L, int bm, cudaStream_t stream, bool warmup = false) {
  const bool qtail64 = (L % 64) != 0;
  const bool qtail128 = (L % 128) != 0;
  const bool ktail = (L % 32) != 0;
  if (bm == 64) {
    if (!qtail64 && !ktail) {
      using G = tc2_a100::DkvGenCfg<64, 32, 4, 32, 2, false, false>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dkv_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_bwd_dkv_gen_kernel<G><<<dim3((L + 63) / 64, L, dkcp.H), G::NTHR, G::SMEM, stream>>>(dkcp);
    } else if (!ktail) {
      using G = tc2_a100::DkvGenCfg<64, 32, 4, 32, 2, true, false>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dkv_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_bwd_dkv_gen_kernel<G><<<dim3((L + 63) / 64, L, dkcp.H), G::NTHR, G::SMEM, stream>>>(dkcp);
    } else {
      using G = tc2_a100::DkvGenCfg<64, 32, 4, 32, 2, true, true>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dkv_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_bwd_dkv_gen_kernel<G><<<dim3((L + 63) / 64, L, dkcp.H), G::NTHR, G::SMEM, stream>>>(dkcp);
    }
  } else {
    if (!qtail128 && !ktail) {
      using G = a100::Dkv2Cfg<32, 4, 32, 2, false>;
      auto e = tc2_fj_runtime::set_smem((const void*)a100::attn2_bwd_dkv_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      a100::attn2_bwd_dkv_kernel<G><<<dim3(L / 128, L, dkcp.H), G::NTHR, G::SMEM, stream>>>(dkcp);
    } else if (!ktail) {
      using G = tc2_a100::DkvGenCfg<128, 32, 4, 32, 2, true, false>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dkv_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_bwd_dkv_gen_kernel<G><<<dim3((L + 127) / 128, L, dkcp.H), G::NTHR, G::SMEM, stream>>>(dkcp);
    } else {
      using G = tc2_a100::DkvGenCfg<128, 32, 4, 32, 2, true, true>;
      auto e = tc2_fj_runtime::set_smem((const void*)tc2_a100::attn2_bwd_dkv_gen_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess || warmup) return e;
      tc2_a100::attn2_bwd_dkv_gen_kernel<G><<<dim3((L + 127) / 128, L, dkcp.H), G::NTHR, G::SMEM, stream>>>(dkcp);
    }
  }
  return cudaGetLastError();
}

}  // namespace

Tc2Status tc2_sm120a_triattn_warmup() {
  return static_cast<Tc2Status>(
      warm_matching_devices(TC2_ARCH_ID, [](int dev) -> cudaError_t {
        auto err = tc2_fj_runtime::load_kernels(
            a100::ln_rows_kernel<128, 0>, a100::ln_rows_kernel<128, 8>,
            ta_pad_pair_kernel, ta_unpad_pair_kernel, ta_pad_mask_keep_kernel,
            ta_compute_any_live_kernel, ta_bias_planes_devguard_kernel,
            tc2_a100::f3_bias_guarded_kernel<4, 2, false>,
            tc2_a100::f3_bias_guarded_kernel<4, 2, true>,
            tc2_a100::f3_bias_guarded_kernel<8, 2, false>,
            tc2_a100::f3_bias_guarded_kernel<8, 2, true>,
            ta_gate_rows_guarded_kernel, ta_out_rows_bias_kernel, ta_dy_rows_drop_kernel,
            tc2_a100::b3_sm120_fused_kernel<4>,
            a100::dy_rows_kernel, tc2_a100::gate_bwd_rows_guarded_damod_kernel,
            a100::db_reduce_kernel,
            tc2_a100::bias_transpose_gen_kernel<true>,
            tc2_a100::bias_transpose_gen_kernel<false>,
            tc2_a100::b1_sm120_fused_kernel<8, true>,
            tc2_a100::b1_sm120_fused_kernel<8, false>,
            tc2_a100::ln_bwd_rows_gen_kernel<128, true>,
            tc2_a100::ln_bwd_rows_gen_kernel<128, false>);
        if (err != cudaSuccess) return err;
        err = tc2_fj_runtime::set_smem(
            (const void*)tc2_a100::f1_sm120_guarded_kernel<1, 2>, tc2_a100::F1_SM120_SMEM);
        if (err != cudaSuccess) return err;
        err = tc2_fj_runtime::set_smem(
            (const void*)tc2_a100::f1_sm120_guarded_kernel<2, 2>, tc2_a100::F1_SM120_SMEM);
        if (err != cudaSuccess) return err;
        for (int bm : {64, 128}) {
          for (int L : {128, 96, 72}) {
            err = dispatch_attn_fwd({}, L, bm, nullptr, true);
            if (err == cudaSuccess) err = dispatch_attn_dq<false>({}, L, bm, nullptr, true);
            if (err == cudaSuccess) err = dispatch_attn_dq<true>({}, L, bm, nullptr, true);
            if (err == cudaSuccess) err = dispatch_attn_dkv({}, L, bm, nullptr, true);
            if (err != cudaSuccess) return err;
          }
        }
        if (err == cudaSuccess) err = tc2_fj_runtime::ScopedCublasHandle::warmup(dev);
        if (err == cudaSuccess && tc2_sm120a_triattn_opt_warmup(nullptr) != 0) {
          err = cudaErrorInitializationError;
        }
        if (err == cudaSuccess && tc2_trunk_pt_warmup_sm120a(dev) != TC2_OK) {
          err = cudaErrorInitializationError;
        }
        if (err == cudaSuccess && tc2_trunk_msa_opm_warmup(dev) != TC2_OK) {
          err = cudaErrorInitializationError;
        }
        return err;
      }) == cudaSuccess ? TC2_OK : TC2_ERR_CUDA);
}

Tc2Status tc2_sm120a_triattn_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!args->ctx->weight_slab_base || !args->masks->seq_mask_u8 ||
      !args->z_in.ptr || !args->z_out.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->C_z != 128u) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->keep_u8 != nullptr && !args->add_residual) {
    return TC2_ERR_INVALID_ARG;
  }

  constexpr int D = 128, H = 4, DHp = 128, N = 520, hd = 32;
  const int L = static_cast<int>(args->dims->L);
  const int Lp = static_cast<int>(args->tape->ta_s_pad);
  if (L <= 0 || Lp < 64 || Lp < L || (Lp % 8) != 0) return TC2_ERR_INVALID_ARG;
  const size_t T = static_cast<size_t>(Lp) * Lp;

  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = current_device(args->ctx);
  const int nsm = tc2_fj_runtime::sm_count(dev);
  const int end_idx = args->ending ? 1 : 0;

  // Match planner layout exactly: 512 -> fused F1 (+ F3 on SM120), 520 -> unfused ln_rows + GEMM.
  const bool use_f1 = (args->tape->ta_y_cols == 512u);
#ifdef TRIATTN_SM120
  const bool use_f3 = (args->ctx->arch_id == TC2_ARCH_SM120A);
#else
  const bool use_f3 = false;
#endif
  const int y_ld = use_f1 ? 512 : 520;
  const int bm = pick_bm_fwd(Lp);

  const auto* wp = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  const auto* wp_fold = reinterpret_cast<const bf*>(wp + TriAttnSm80Layout::kWpFold);
  const auto* wp_f1 = reinterpret_cast<const bf*>(wp + TriAttnSm80Layout::kWpF1);
  const auto* bvec_f1 = reinterpret_cast<const float*>(wp + TriAttnSm80Layout::kBvecF1);
  const auto* bo = reinterpret_cast<const bf*>(wp + TriAttnSm80Layout::kBoBf16);
  const auto* wo = reinterpret_cast<const bf*>(wp + TriAttnSm80Layout::kWo);

  TaScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  const bf* x_src = static_cast<const bf*>(args->z_in.ptr);
  bf* x_dst = static_cast<bf*>(args->z_out.ptr);
  const uint8_t* mask_ptr = args->masks->seq_mask_u8;
  const uint8_t* keep_ptr = args->keep_u8;

  const bool need_pad = (Lp != L);
  if (need_pad) {
    bf* x_pad = sc.take<bf>(T * D);
    bf* o_pad = sc.take<bf>(T * D);
    uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp));
    uint8_t* k_pad = keep_ptr ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * D) : nullptr;
    if (!x_pad || !o_pad || !m_pad || (keep_ptr && !k_pad)) return TC2_ERR_OOM;
    ta_pad_pair_kernel<<<static_cast<unsigned>((T + 255) / 256), 256, 0, stream>>>(x_src, x_pad, L, Lp);
    ta_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(mask_ptr, m_pad, keep_ptr, k_pad, L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    x_src = x_pad;
    x_dst = o_pad;
    mask_ptr = m_pad;
    keep_ptr = k_pad;
  }

  auto* tape_u8 = static_cast<uint8_t*>(args->ctx->tape_base);
  bf* y = (args->save_for_bwd && args->tape->ta_qkvg[end_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->ta_qkvg[end_idx].offset)
      : sc.take<bf>(T * y_ld);
  bf* bias = (args->save_for_bwd && args->tape->ta_bias[end_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->ta_bias[end_idx].offset)
      : sc.take<bf>(T * H);
  bf* o = (args->save_for_bwd && args->tape->ta_o[end_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->ta_o[end_idx].offset)
      : sc.take<bf>(T * DHp);
  float* lse = (args->save_for_bwd && args->tape->ta_lse[end_idx].bytes > 0)
      ? reinterpret_cast<float*>(tape_u8 + args->tape->ta_lse[end_idx].offset)
      : sc.take<float>(T * H);
  float* stats = (args->save_for_bwd && args->tape->ta_st_in[end_idx].bytes > 0)
      ? reinterpret_cast<float*>(tape_u8 + args->tape->ta_st_in[end_idx].offset)
      : sc.take<float>(T * 2ULL);
  if (!y || !bias || !o || !lse || !stats) return TC2_ERR_OOM;

  bf* xh_ws = nullptr;
  bf* a_ws = nullptr;
  bf* yo_ws = nullptr;
  int* any_live_ws = nullptr;
  if (!use_f1) {
    const uint64_t xh_elems = static_cast<uint64_t>(T) * 136ULL;
    const uint64_t ayo_elems = use_f3 ? 0ULL : static_cast<uint64_t>(T) * 128ULL;
    bf* shared = sc.take<bf>(std::max(xh_elems, ayo_elems));
    if (!shared) return TC2_ERR_OOM;
    xh_ws = shared;
    if (!use_f3) {
      a_ws = shared;
      yo_ws = sc.take<bf>(T * 128ULL);
      if (!yo_ws) return TC2_ERR_OOM;
    }
    any_live_ws = sc.take<int>(1ULL);
    if (!any_live_ws) return TC2_ERR_OOM;
  } else if (!use_f3) {
    a_ws = sc.take<bf>(T * 128ULL);
    yo_ws = sc.take<bf>(T * 128ULL);
    if (!a_ws || !yo_ws) return TC2_ERR_OOM;
  }

  cudaError_t err = cudaSuccess;
  if (use_f1) {
    tc2_a100::F1Sm120Params fp{};
    fp.x = x_src; fp.wp_f1 = wp_f1; fp.bvec_f1 = bvec_f1;
    fp.mask = mask_ptr; fp.y = y; fp.bias = bias;
    fp.stats = args->save_for_bwd ? stats : nullptr;
    fp.T = T; fp.L = Lp; fp.transposed = end_idx; fp.eps = args->eps;
    constexpr size_t TOK_PER_CTA = static_cast<size_t>(tc2_a100::F1_SM120_NW) * 16u;
    const unsigned grid_f1 = static_cast<unsigned>((T + TOK_PER_CTA - 1) / TOK_PER_CTA);
    err = tc2_fj_runtime::set_smem(
        (const void*)tc2_a100::f1_sm120_guarded_kernel<1, 2>, tc2_a100::F1_SM120_SMEM, stream);
    if (err != cudaSuccess) return TC2_ERR_CUDA;
    tc2_a100::f1_sm120_guarded_kernel<1, 2><<<grid_f1, tc2_a100::F1_SM120_NTHR, tc2_a100::F1_SM120_SMEM, stream>>>(fp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  } else {
    using S = a100::RowShape<D>;
    const unsigned ln_grid = static_cast<unsigned>(
        std::min<int64_t>((static_cast<int64_t>(T) + 8 * S::RPW - 1) / (8 * S::RPW), static_cast<int64_t>(nsm) * 16));
    a100::LnRowsParams lp{};
    lp.x = x_src; lp.live = mask_ptr; lp.xh = xh_ws;
    lp.stats = args->save_for_bwd ? stats : nullptr;
    lp.T = T; lp.L = Lp; lp.transposed = end_idx; lp.eps = args->eps;
    a100::ln_rows_kernel<D, 8><<<ln_grid, 256, 0, stream>>>(lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

    {
      tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
      if (!ch.get()) return TC2_ERR_CUDA;
      err = ta_gemm_bf16(
          ch.get(), CUBLAS_OP_T, CUBLAS_OP_N, N, static_cast<int>(T), D + 8,
          wp_fold, D + 8, xh_ws, D + 8, y, N);
      if (err != cudaSuccess) return TC2_ERR_CUDA;
    }
    ta_compute_any_live_kernel<<<1, 128, 0, stream>>>(mask_ptr, any_live_ws, Lp);
    ta_bias_planes_devguard_kernel<<<static_cast<unsigned>((T + 255) / 256), 256, 0, stream>>>(
        y, mask_ptr, any_live_ws, bias, N, 4 * DHp, H, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  a100::Lay ly{y_ld, static_cast<long long>(Lp) * y_ld, static_cast<long long>(T) * y_ld, 32};
  a100::Lay lo{DHp, static_cast<long long>(Lp) * DHp, static_cast<long long>(T) * DHp, 32};
  a100::Attn2Params ap{};
  ap.q = y; ap.k = y + DHp; ap.v = y + 2 * DHp;
  ap.bias = bias; ap.rowmask = nullptr;
  ap.out = o; ap.lse = args->save_for_bwd ? lse : nullptr;
  ap.lq = ly; ap.lk = ly; ap.lv = ly; ap.lo = lo;
  ap.L = Lp; ap.H = H;
  ap.scl = 1.4426950408889634f / std::sqrt(static_cast<float>(hd));
  ap.key_tiles = nullptr;
  err = dispatch_attn_fwd(ap, Lp, bm, stream);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  if (use_f3) {
    tc2_a100::F3BiasParams f3p{};
    f3p.o = o; f3p.g = y + 3 * DHp; f3p.wo = wo; f3p.bo = bo;
    f3p.res = args->add_residual ? x_src : nullptr;
    f3p.row_valid = mask_ptr;
    f3p.out = x_dst; f3p.ldg = y_ld; f3p.ntile = T / 16u;
    f3p.L = Lp; f3p.transposed = end_idx;
    f3p.keep_u8 = keep_ptr; f3p.kr_ptr = args->keep_rate_ptr;
    constexpr int F3_SMEM = 128 * 256 + 128 * 4;
    if (Lp <= 384) {
      const unsigned grid_f3 = static_cast<unsigned>(std::min<size_t>((f3p.ntile + 3) / 4, static_cast<size_t>(nsm) * 16));
      if (keep_ptr) tc2_a100::f3_bias_guarded_kernel<4, 2, true><<<grid_f3, 128, F3_SMEM, stream>>>(f3p);
      else tc2_a100::f3_bias_guarded_kernel<4, 2, false><<<grid_f3, 128, F3_SMEM, stream>>>(f3p);
    } else {
      const unsigned grid_f3 = static_cast<unsigned>(std::min<size_t>((f3p.ntile + 7) / 8, static_cast<size_t>(nsm) * 8));
      if (keep_ptr) tc2_a100::f3_bias_guarded_kernel<8, 2, true><<<grid_f3, 256, F3_SMEM, stream>>>(f3p);
      else tc2_a100::f3_bias_guarded_kernel<8, 2, false><<<grid_f3, 256, F3_SMEM, stream>>>(f3p);
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  } else {
    ta_gate_rows_guarded_kernel<<<static_cast<unsigned>((T + 7) / 8), dim3(DHp / 8, 8), 0, stream>>>(
        o, y + 3 * DHp, mask_ptr, a_ws, y_ld, T, DHp, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    {
      tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
      if (!ch.get()) return TC2_ERR_CUDA;
      err = ta_gemm_bf16(
          ch.get(), CUBLAS_OP_T, CUBLAS_OP_N, D, static_cast<int>(T), DHp,
          wo, DHp, a_ws, DHp, yo_ws, D);
      if (err != cudaSuccess) return TC2_ERR_CUDA;
    }
    ta_out_rows_bias_kernel<<<static_cast<unsigned>((T + 7) / 8), dim3(D / 8, 8), 0, stream>>>(
        yo_ws, bo, args->add_residual ? x_src : nullptr, x_dst, T, Lp, D, end_idx, mask_ptr,
        keep_ptr, args->keep_rate_ptr);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  if (need_pad) {
    ta_unpad_pair_kernel<<<(L * L + 255) / 256, 256, 0, stream>>>(
        x_dst, static_cast<bf*>(args->z_out.ptr), L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

Tc2Status tc2_sm120a_triattn_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!args->ctx->weight_slab_base || !args->ctx->tape_base || !args->masks->seq_mask_u8 ||
      !args->z_in.ptr || !args->dz_out.ptr || !args->dz_in.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->z_in.ptr == args->dz_in.ptr || args->dz_out.ptr == args->dz_in.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->C_z != 128u) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }

  constexpr int D = 128, H = 4, DHp = 128, hd = 32, ROWS = 4;
  const int L = static_cast<int>(args->dims->L);
  const int Lp = static_cast<int>(args->tape->ta_s_pad);
  if (L <= 0 || Lp < 64 || Lp < L || (Lp % 8) != 0) return TC2_ERR_INVALID_ARG;
  const size_t T = static_cast<size_t>(Lp) * Lp;
  const size_t groups = static_cast<size_t>((Lp + ROWS - 1) / ROWS);

  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = current_device(args->ctx);
  const int nsm = tc2_fj_runtime::sm_count(dev);
  const int end_idx = args->ending ? 1 : 0;
  const int y_ld = static_cast<int>(args->tape->ta_y_cols);
  const bool db_atomic = (args->tape->db_atomic != 0u);
#ifdef TRIATTN_SM120
  const bool use_b3 = (args->ctx->arch_id == TC2_ARCH_SM120A);
  const bool use_b1 = (args->ctx->arch_id == TC2_ARCH_SM120A);
#else
  const bool use_b3 = false;
  const bool use_b1 = false;
#endif
  const bool has_drop = (args->keep_u8 != nullptr);
  const bool no_dy_copy = (!has_drop) || use_b3;
  const int bm = pick_bm_bwd(Lp);

  const auto* wp = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  const auto* w_plain = reinterpret_cast<const bf*>(wp + TriAttnSm80Layout::kWPlain);
  const auto* wp_b1 = reinterpret_cast<const bf*>(wp + TriAttnSm80Layout::kWpB1);
  const auto* wb = reinterpret_cast<const bf*>(wp + TriAttnSm80Layout::kWb);
  const auto* wo = reinterpret_cast<const bf*>(wp + TriAttnSm80Layout::kWo);
  const auto* gamma = reinterpret_cast<const float*>(wp + TriAttnSm80Layout::kGamma);

  const auto* tape_u8 = static_cast<const uint8_t*>(args->ctx->tape_base);
  const auto& td = *args->tape;
  if (td.ta_qkvg[end_idx].bytes == 0 || td.ta_bias[end_idx].bytes == 0 ||
      td.ta_o[end_idx].bytes == 0 || td.ta_lse[end_idx].bytes == 0 ||
      td.ta_st_in[end_idx].bytes == 0) {
    return TC2_ERR_INVALID_ARG;
  }
  const auto* y = reinterpret_cast<const bf*>(tape_u8 + td.ta_qkvg[end_idx].offset);
  const auto* bias = reinterpret_cast<const bf*>(tape_u8 + td.ta_bias[end_idx].offset);
  const auto* o = reinterpret_cast<const bf*>(tape_u8 + td.ta_o[end_idx].offset);
  const auto* lse = reinterpret_cast<const float*>(tape_u8 + td.ta_lse[end_idx].offset);
  const auto* stats = reinterpret_cast<const float*>(tape_u8 + td.ta_st_in[end_idx].offset);

  TaScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  const bf* x_src = static_cast<const bf*>(args->z_in.ptr);
  const bf* dout_src = static_cast<const bf*>(args->dz_out.ptr);
  bf* dpair_dst = static_cast<bf*>(args->dz_in.ptr);
  const uint8_t* mask_ptr = args->masks->seq_mask_u8;
  const uint8_t* keep_ptr = args->keep_u8;

  const bool need_pad = (Lp != L);
  if (need_pad) {
    bf* x_pad = sc.take<bf>(T * D);
    bf* do_pad = sc.take<bf>(T * D);
    bf* dp_pad = sc.take<bf>(T * D);
    uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp));
    uint8_t* k_pad = keep_ptr ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * D) : nullptr;
    if (!x_pad || !do_pad || !dp_pad || !m_pad || (keep_ptr && !k_pad)) return TC2_ERR_OOM;
    ta_pad_pair_kernel<<<static_cast<unsigned>((T + 255) / 256), 256, 0, stream>>>(x_src, x_pad, L, Lp);
    ta_pad_pair_kernel<<<static_cast<unsigned>((T + 255) / 256), 256, 0, stream>>>(dout_src, do_pad, L, Lp);
    ta_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(mask_ptr, m_pad, keep_ptr, k_pad, L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    x_src = x_pad;
    dout_src = do_pad;
    dpair_dst = dp_pad;
    mask_ptr = m_pad;
    keep_ptr = k_pad;
  }

  bf* dy_ws = no_dy_copy ? nullptr : sc.take<bf>(T * 128ULL);
  bf* da_dxn_ws = (use_b3 && use_b1) ? nullptr : sc.take<bf>(T * DHp);
  bf* dqkvg = sc.take<bf>(T * (4 * DHp));
  bf* dov = sc.take<bf>(T * DHp);
  float* delta = sc.take<float>(static_cast<uint64_t>(H) * T);
  bf* bias_t = sc.take<bf>(static_cast<uint64_t>(H) * T);
  float* db_f32 = db_atomic ? sc.take<float>(static_cast<uint64_t>(H) * T) : nullptr;
  bf* dbp = db_atomic ? nullptr : sc.take<bf>(groups * H * T);
  bf* db = db_atomic ? nullptr : sc.take<bf>(static_cast<uint64_t>(H) * T);
  if ((!no_dy_copy && !dy_ws) || (!(use_b3 && use_b1) && !da_dxn_ws) ||
      !dqkvg || !dov || !delta || !bias_t ||
      (db_atomic && !db_f32) || (!db_atomic && (!dbp || !db))) {
    return TC2_ERR_OOM;
  }

  cudaError_t err = cudaSuccess;
  const bf* dy_in = dout_src;
  if (use_b3) {
    tc2_a100::B3Sm120Params b3p{};
    b3p.dout = dout_src; b3p.o = o; b3p.g = y + 3 * DHp; b3p.wo = wo;
    b3p.row_valid = mask_ptr;
    b3p.dov = dov; b3p.dg = dqkvg + 3 * DHp; b3p.delta = delta;
    b3p.ldg = y_ld; b3p.lddg = 4 * DHp; b3p.ntile = T / 16u;
    b3p.L = Lp; b3p.transposed = end_idx;
    b3p.keep_u8 = keep_ptr; b3p.kr_ptr = args->keep_rate_ptr;
    const unsigned grid_b3 = static_cast<unsigned>(std::min<size_t>((b3p.ntile + 3) / 4, static_cast<size_t>(nsm) * 16));
    tc2_a100::b3_sm120_fused_kernel<4><<<grid_b3, 128, 128 * 256, stream>>>(b3p);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  } else {
    if (!no_dy_copy && (end_idx || has_drop)) {
      if (has_drop) {
        ta_dy_rows_drop_kernel<<<static_cast<unsigned>((T + 7) / 8), dim3(D / 8, 8), 0, stream>>>(
            dout_src, keep_ptr, args->keep_rate_ptr, mask_ptr, dy_ws, T, Lp, D, end_idx);
      } else {
        a100::DyRowsParams dp{};
        dp.dout = dout_src; dp.ds = nullptr; dp.dy = dy_ws;
        dp.T = T; dp.L = Lp; dp.D = D; dp.transposed = 1;
        a100::dy_rows_kernel<<<static_cast<unsigned>((T + 7) / 8), dim3(D / 8, 8), 0, stream>>>(dp);
      }
      if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
      dy_in = dy_ws;
    }
    {
      tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
      if (!ch.get()) return TC2_ERR_CUDA;
      err = ta_gemm_bf16(
          ch.get(), CUBLAS_OP_N, CUBLAS_OP_N, DHp, static_cast<int>(T), D,
          wo, DHp, dy_in, D, da_dxn_ws, DHp);
      if (err != cudaSuccess) return TC2_ERR_CUDA;
    }
    const int da_transposed = (no_dy_copy && end_idx) ? 1 : 0;
    tc2_a100::gate_bwd_rows_guarded_damod_kernel<<<static_cast<unsigned>((T + 7) / 8), dim3(DHp / 8, 8), H * 8 * sizeof(float), stream>>>(
        da_dxn_ws, o, y + 3 * DHp, mask_ptr,
        dqkvg + 3 * DHp, dov, nullptr, delta,
        y_ld, 4 * DHp, T, DHp, Lp, H, da_transposed);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const float scl = 1.4426950408889634f * sm_scale;
  a100::Lay ly{y_ld, static_cast<long long>(Lp) * y_ld, static_cast<long long>(T) * y_ld, 32};
  a100::Lay lo{DHp, static_cast<long long>(Lp) * DHp, static_cast<long long>(T) * DHp, 32};
  a100::Lay ld{4 * DHp, static_cast<long long>(Lp) * 4 * DHp, static_cast<long long>(T) * 4 * DHp, 32};

  if (db_atomic) {
    err = cudaMemsetAsync(db_f32, 0, static_cast<size_t>(H) * T * sizeof(float), stream);
    if (err != cudaSuccess) return TC2_ERR_CUDA;
  }

  tc2_a100::DqGenParams dqp{};
  dqp.q = y; dqp.k = y + DHp; dqp.v = y + 2 * DHp;
  dqp.dov = dov; dqp.bias = bias; dqp.lse = lse; dqp.delta = delta;
  dqp.dq = dqkvg; dqp.dbp = dbp; dqp.db_f32 = db_f32;
  dqp.lq = ly; dqp.lk = ly; dqp.lv = ly; dqp.ld = lo; dqp.ldq = ld;
  dqp.L = Lp; dqp.H = H; dqp.ZH = H; dqp.scl = scl; dqp.sm_scale = sm_scale;

  err = db_atomic ? dispatch_attn_dq<true>(dqp, Lp, bm, stream)
                  : dispatch_attn_dq<false>(dqp, Lp, bm, stream);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  if (!db_atomic) {
    const long long plane8 = (static_cast<long long>(H) * static_cast<long long>(T)) / 8;
    a100::db_reduce_kernel<<<static_cast<unsigned>((plane8 + 255) / 256), 256, 0, stream>>>(
        dbp, db, static_cast<int>(groups), plane8);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  const dim3 bt_grid(static_cast<unsigned>((Lp + 31) / 32), static_cast<unsigned>((Lp + 31) / 32), H);
  if ((Lp % 32) == 0) tc2_a100::bias_transpose_gen_kernel<true><<<bt_grid, 256, 0, stream>>>(bias, bias_t, Lp);
  else tc2_a100::bias_transpose_gen_kernel<false><<<bt_grid, 256, 0, stream>>>(bias, bias_t, Lp);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  a100::Dkv2Params dkcp{};
  dkcp.q = y; dkcp.k = y + DHp; dkcp.v = y + 2 * DHp;
  dkcp.dov = dov; dkcp.bias_t = bias_t; dkcp.rowmask = nullptr;
  dkcp.lse = lse; dkcp.delta = delta;
  dkcp.dk = dqkvg + DHp; dkcp.dv = dqkvg + 2 * DHp;
  dkcp.lq = ly; dkcp.lk = ly; dkcp.lv = ly; dkcp.ld = lo; dkcp.ldk = ld; dkcp.ldv = ld;
  dkcp.L = Lp; dkcp.H = H; dkcp.scl = scl; dkcp.sm_scale = sm_scale;
  err = dispatch_attn_dkv(dkcp, Lp, bm, stream);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  if (use_b1) {
    tc2_a100::B1Sm120Params b1p{};
    b1p.row_valid = mask_ptr;
    b1p.dqkvg = dqkvg; b1p.wp_b1 = wp_b1;
    b1p.db_bf16 = db; b1p.db_f32 = db_f32;
    b1p.wb = wb; b1p.x = x_src; b1p.stats = stats;
    b1p.dout_res = args->add_residual ? dout_src : nullptr;
    b1p.gamma = gamma; b1p.dpair = dpair_dst;
    b1p.ntile = T / 16u; b1p.L = Lp; b1p.transposed = end_idx;
    const unsigned grid_b1 = static_cast<unsigned>((b1p.ntile + 7) / 8);
    if (db_atomic) {
      tc2_a100::b1_sm120_fused_kernel<8, true><<<grid_b1, 256, tc2_a100::B1_SM120_SMEM, stream>>>(b1p);
    } else {
      tc2_a100::b1_sm120_fused_kernel<8, false><<<grid_b1, 256, tc2_a100::B1_SM120_SMEM, stream>>>(b1p);
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  } else {
    {
      tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
      if (!ch.get()) return TC2_ERR_CUDA;
      err = ta_gemm_bf16(
          ch.get(), CUBLAS_OP_N, CUBLAS_OP_N, D, static_cast<int>(T), 4 * DHp,
          w_plain, D, dqkvg, 4 * DHp, da_dxn_ws, D);
      if (err != cudaSuccess) return TC2_ERR_CUDA;
    }
    tc2_a100::LnBwdGenParams lbp{};
    lbp.row_valid = mask_ptr; lbp.dxn = da_dxn_ws; lbp.db_bf16 = db; lbp.db_f32 = db_f32;
    lbp.wb = wb; lbp.x = x_src; lbp.stats = stats;
    lbp.dout_res = args->add_residual ? dout_src : nullptr;
    lbp.gamma = gamma; lbp.dpair = dpair_dst;
    lbp.T = T; lbp.L = Lp; lbp.H = H; lbp.transposed = end_idx;
    using S = a100::RowShape<D>;
    const unsigned ln_grid = static_cast<unsigned>(
        std::min<int64_t>((static_cast<int64_t>(T) + 8 * S::RPW - 1) / (8 * S::RPW), static_cast<int64_t>(nsm) * 16));
    if (db_atomic) tc2_a100::ln_bwd_rows_gen_kernel<D, true><<<ln_grid, 256, H * D * sizeof(bf), stream>>>(lbp);
    else tc2_a100::ln_bwd_rows_gen_kernel<D, false><<<ln_grid, 256, H * D * sizeof(bf), stream>>>(lbp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  if (need_pad) {
    ta_unpad_pair_kernel<<<(L * L + 255) / 256, 256, 0, stream>>>(
        dpair_dst, static_cast<bf*>(args->dz_in.ptr), L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

Tc2Status tc2_sm120a_triattn_opt_dispatch_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->tape && args->tape->ta_y_cols == 520u) {
    return tc2_sm120a_triattn_fwd(args);
  }
  const int L = static_cast<int>(args->dims->L);
  if (L <= 0 || args->dims->C_z != 128u || !args->z_in.ptr || !args->z_out.ptr ||
      !args->masks->seq_mask_u8) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L >= 64 && (L % 8) == 0) {
    return tc2_sm120a_triattn_opt_fwd(args);
  }
  const int Lp = args->tape ? static_cast<int>(args->tape->ta_s_pad)
                            : std::max(64, (L + 7) & ~7);
  if (Lp < 64 || Lp < L || (Lp % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t Tp = static_cast<uint64_t>(Lp) * static_cast<uint64_t>(Lp);
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  TaScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  bf* x_pad = sc.take<bf>(Tp * 128ULL);
  bf* o_pad = sc.take<bf>(Tp * 128ULL);
  uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp));
  uint8_t* k_pad = args->keep_u8 ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * 128ULL) : nullptr;
  if (!x_pad || !o_pad || !m_pad || (args->keep_u8 && !k_pad)) return TC2_ERR_OOM;

  ta_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255) / 256), 256, 0, stream>>>(
      static_cast<const bf*>(args->z_in.ptr), x_pad, L, Lp);
  ta_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(
      args->masks->seq_mask_u8, m_pad, args->keep_u8, k_pad, L, Lp);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  const uint64_t used = align256(sc.cur);
  Tc2ExecContext sub_ctx = *args->ctx;
  sub_ctx.scratch_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + used;
  sub_ctx.scratch_bytes = (args->ctx->scratch_bytes > used) ? (args->ctx->scratch_bytes - used) : 0ULL;
  Tc2Dims dims_p = *args->dims;
  dims_p.L = static_cast<uint32_t>(Lp);
  Tc2MaskViews masks_p = *args->masks;
  masks_p.seq_mask_u8 = m_pad;
  masks_p.L = static_cast<uint32_t>(Lp);

  Tc2TriAttnFwdArgs a_p = *args;
  a_p.ctx = &sub_ctx;
  a_p.dims = &dims_p;
  a_p.masks = &masks_p;
  a_p.z_in = Tc2ConstTensorView{x_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_p.z_out = Tc2TensorView{o_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_p.keep_u8 = k_pad;
  const Tc2Status st = tc2_sm120a_triattn_opt_fwd(&a_p);
  if (st != TC2_OK) return st;

  ta_unpad_pair_kernel<<<static_cast<unsigned>((static_cast<uint64_t>(L) * L + 255) / 256), 256, 0, stream>>>(
      o_pad, static_cast<bf*>(args->z_out.ptr), L, Lp);
  return cudaGetLastError() == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status tc2_sm120a_triattn_opt_dispatch_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->tape->ta_y_cols == 520u) {
    return tc2_sm120a_triattn_bwd(args);
  }
  const int L = static_cast<int>(args->dims->L);
  if (L <= 0 || args->dims->C_z != 128u || !args->z_in.ptr || !args->dz_out.ptr ||
      !args->dz_in.ptr || !args->masks->seq_mask_u8) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L >= 64 && (L % 8) == 0) {
    return tc2_sm120a_triattn_opt_bwd(args);
  }
  const int Lp = static_cast<int>(args->tape->ta_s_pad);
  if (Lp < 64 || Lp < L || (Lp % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t Tp = static_cast<uint64_t>(Lp) * static_cast<uint64_t>(Lp);
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  TaScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  bf* x_pad = sc.take<bf>(Tp * 128ULL);
  bf* dy_pad = sc.take<bf>(Tp * 128ULL);
  bf* dx_pad = sc.take<bf>(Tp * 128ULL);
  uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp));
  uint8_t* k_pad = args->keep_u8 ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * 128ULL) : nullptr;
  if (!x_pad || !dy_pad || !dx_pad || !m_pad || (args->keep_u8 && !k_pad)) return TC2_ERR_OOM;

  ta_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255) / 256), 256, 0, stream>>>(
      static_cast<const bf*>(args->z_in.ptr), x_pad, L, Lp);
  ta_pad_pair_kernel<<<static_cast<unsigned>((Tp + 255) / 256), 256, 0, stream>>>(
      static_cast<const bf*>(args->dz_out.ptr), dy_pad, L, Lp);
  ta_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(
      args->masks->seq_mask_u8, m_pad, args->keep_u8, k_pad, L, Lp);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  const uint64_t used = align256(sc.cur);
  Tc2ExecContext sub_ctx = *args->ctx;
  sub_ctx.scratch_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + used;
  sub_ctx.scratch_bytes = (args->ctx->scratch_bytes > used) ? (args->ctx->scratch_bytes - used) : 0ULL;
  Tc2Dims dims_p = *args->dims;
  dims_p.L = static_cast<uint32_t>(Lp);
  Tc2MaskViews masks_p = *args->masks;
  masks_p.seq_mask_u8 = m_pad;
  masks_p.L = static_cast<uint32_t>(Lp);

  Tc2TriAttnBwdArgs a_p = *args;
  a_p.ctx = &sub_ctx;
  a_p.dims = &dims_p;
  a_p.masks = &masks_p;
  a_p.z_in = Tc2ConstTensorView{x_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_p.dz_out = Tc2ConstTensorView{dy_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_p.dz_in = Tc2TensorView{dx_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_p.keep_u8 = k_pad;
  const Tc2Status st = tc2_sm120a_triattn_opt_bwd(&a_p);
  if (st != TC2_OK) return st;

  ta_unpad_pair_kernel<<<static_cast<unsigned>((static_cast<uint64_t>(L) * L + 255) / 256), 256, 0, stream>>>(
      dx_pad, static_cast<bf*>(args->dz_in.ptr), L, Lp);
  return cudaGetLastError() == cudaSuccess ? TC2_OK : TC2_ERR_CUDA;
}

}  // namespace tc2::trunk
