// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Typed, zero-ScratchPool, zero-cudaMalloc stream-ordered TriMul adapter for SM120A/SM80/SM86/SM89.
// Wraps vendored FoldJet MIT headers directly (never calls legacy *_cabi shims).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cstdint>
#include <optional>

#include "kernel_runtime.cuh"
#include "tc2_fj_capture_safe.cuh"
#include "vendor/trimul_sm80/wide_k1.cuh"
#include "vendor/trimul_sm80/wide_k3.cuh"
#include "vendor/trimul_sm80/wide_rows.cuh"
#include "vendor/trimul_sm80/wide_bwd.cuh"
#include "vendor/trimul_sm80/wide_k1b.cuh"
#include "vendor/trimul_sm80/contract_tuned_core.cuh"

#include "../core/tc2_trunk_internal.hpp"
#include "../core/tc2_weight_layout.hpp"
#include "adapter_warmup.cuh"

namespace tc2::trunk {
namespace {

using bf = __nv_bfloat16;

constexpr uint64_t align256(uint64_t n) noexcept {
  return (n + 255ULL) & ~255ULL;
}

inline int rows_per_pass_bf16(int D) noexcept {
  const int g = D / 8;
  const int lpr = g < 32 ? g : 32;
  return 8 * (32 / lpr);
}

inline int gate_bwd_blocks_bf16(int T, int D, int nsm) noexcept {
  const int rpp = rows_per_pass_bf16(D);
  return std::max(1, std::min((T + rpp - 1) / rpp, 4 * nsm));
}

inline int lnin_bwd_blocks_bf16(int T, int D, int nsm) noexcept {
  const int rpp = 2 * rows_per_pass_bf16(D);
  return std::max(1, std::min((T + rpp - 1) / rpp, 4 * nsm));
}

inline int current_device(const Tc2ExecContext* ctx) noexcept {
  if (ctx) return static_cast<int>(ctx->device_ordinal);
  int dev = 0;
  cudaGetDevice(&dev);
  return dev;
}

__global__ void __launch_bounds__(256) pad_pair_kernel(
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

__global__ void __launch_bounds__(256) unpad_pair_kernel(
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

__global__ void pad_mask_keep_kernel(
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

// Plane contraction: out[c] = op(a[c]) @ op(b[c]), mode 0 NT, 1 TN, 2 NN, 3 TT.
inline cudaError_t contract_planes(
    int mode, const bf* a, const bf* b, bf* out, int ch, int L,
    cudaStream_t stream, int dev, cublasHandle_t caller_handle, void* cublas_ws) {
  const int tile_cfg = a100_contract::sm120_tile_for(mode, ch, L);
  if (tile_cfg >= 0 && (L % 32 == 0)) {
    return a100_contract::run(a, b, out, L, ch, 0, mode, tile_cfg, 0, stream);
  }
  std::optional<tc2_fj_runtime::ScopedCublasHandle> owned;
  if (!caller_handle) {
    owned.emplace(dev, stream, cublas_ws);
    caller_handle = owned->get();
  }
  if (!caller_handle) return cudaErrorInitializationError;
  const cublasOperation_t opB = (mode == 0 || mode == 3) ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t opA = (mode == 1 || mode == 3) ? CUBLAS_OP_T : CUBLAS_OP_N;
  const float alpha = 1.0f, beta = 0.0f;
  const long long stride = static_cast<long long>(L) * L;
  const cublasStatus_t st = cublasGemmStridedBatchedEx(
      caller_handle, opB, opA, L, L, L,
      &alpha, b, CUDA_R_16BF, L, stride,
      a, CUDA_R_16BF, L, stride,
      &beta, out, CUDA_R_16BF, L, stride,
      ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}

inline cudaError_t gemm_bf16_bf16(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const bf* A, int lda, const bf* B, int ldb,
    bf* C, int ldc, float alpha = 1.0f) {
  const float beta = 0.0f;
  const cublasStatus_t st = cublasGemmEx(
      handle, transa, transb, m, n, k,
      &alpha, A, CUDA_R_16BF, lda,
      B, CUDA_R_16BF, ldb,
      &beta, C, CUDA_R_16BF, ldc,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}

// Bump helper over caller-owned scratch_ptr with strict 256B alignment and bounds checking.
struct ScratchBump {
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

}  // namespace

Tc2Status tc2_sm120a_trimul_warmup() {
  return static_cast<Tc2Status>(
      warm_matching_devices(TC2_ARCH_ID, [](int dev) -> cudaError_t {
        auto e = tc2_fj_runtime::load_kernels(
            a100::ln_apply_kernel<128, a100::Bf16>,
            a100::gate_bwd_kernel<128, a100::Bf16>,
            a100::lnout_bwd_kernel<a100::Bf16>,
            a100::lnin_bwd_kernel<128, a100::Bf16>,
            pad_pair_kernel, unpad_pair_kernel, pad_mask_keep_kernel);
        if (e != cudaSuccess) return e;
        e = tc2_fj_runtime::set_smem(
            (const void*)a100::k1w_kernel<true, false, true>, a100::K1W_STATS_SMEM);
        if (e != cudaSuccess) return e;
        e = tc2_fj_runtime::set_smem(
            (const void*)a100::k3w_kernel<128, true>, a100::K3wCfg<128>::SMEM_X);
        if (e != cudaSuccess) return e;
#ifdef MWE_SM120
        e = tc2_fj_runtime::set_smem(
            (const void*)a100::k3w_kernel<64, true, 4, false, true>,
            a100::K3wCfg<64, 4, true>::SMEM_X);
        if (e != cudaSuccess) return e;
#endif
        e = tc2_fj_runtime::set_smem(
            (const void*)a100::k1wb_kernel, a100::K1WB_SMEM);
        if (e == cudaSuccess) e = a100_contract::preconfigure_sm120();
        if (e == cudaSuccess && tc2_sm120a_trimul_opt_warmup(nullptr) != 0) {
          e = cudaErrorInitializationError;
        }
        if (e == cudaSuccess && tc2_w5_warmup_arch_device(dev, nullptr) != TC2_OK) {
          e = cudaErrorInitializationError;
        }
        if (e == cudaSuccess) e = tc2_fj_runtime::ScopedCublasHandle::warmup(dev);
        return e;
      }) == cudaSuccess ? TC2_OK : TC2_ERR_CUDA);
}

Tc2Status tc2_sm120a_trimul_warmup_blas(void* cublas_ws, uint64_t bytes, Tc2StreamHandle stream) {
  if (!cublas_ws || bytes < TC2_CUBLAS_WS_BYTES || !stream) return TC2_ERR_INVALID_ARG;
  const int rc = tc2_sm120a_trimul_opt_warmup_blas(cublas_ws, static_cast<size_t>(bytes), stream);
  if (rc != 0) return TC2_ERR_CUDA;
  return tc2_w5_warmup_blas_device(cublas_ws, bytes, stream);
}

Tc2Status tc2_sm120a_trimul_fwd(const Tc2TriMulFwdArgs* args) {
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

  constexpr int D = 128, Hs = 128, ncol = 4 * Hs;
  const int L = static_cast<int>(args->dims->L);
  const int Lp = static_cast<int>(args->tape->tm_l_pad);
  if (L <= 0 || Lp < L || (Lp % 16) != 0) return TC2_ERR_INVALID_ARG;
  const int T = Lp * Lp;
  if ((T % 256) != 0) return TC2_ERR_INVALID_ARG;

  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = current_device(args->ctx);
  const int dir = args->outgoing ? 1 : 2;
  const int dir_idx = args->outgoing ? 0 : 1;

  const auto* wp = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  const auto* w1 = reinterpret_cast<const bf*>(wp + TriMulSm80Layout::kW1);
  const auto* vs = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kVs);
  const auto* vb = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kVb);
  const auto* wo3 = reinterpret_cast<const bf*>(wp + TriMulSm80Layout::kWo3);
  const auto* so = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kSo);
  const auto* eo = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kEo);
  const auto* wg3 = reinterpret_cast<const bf*>(wp + TriMulSm80Layout::kWg3);
  const auto* sg = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kSg);
  const auto* eg = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kEg);

  ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  const bf* z_src = static_cast<const bf*>(args->z_in.ptr);
  bf* z_dst = static_cast<bf*>(args->z_out.ptr);
  const uint8_t* mask_ptr = args->masks->seq_mask_u8;
  const uint8_t* keep_ptr = args->keep_u8;

  const bool need_pad = (Lp != L);
  if (need_pad) {
    bf* z_pad = sc.take<bf>(static_cast<uint64_t>(T) * D);
    bf* out_pad = sc.take<bf>(static_cast<uint64_t>(T) * D);
    uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp));
    uint8_t* k_pad = keep_ptr ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * D) : nullptr;
    if (!z_pad || !out_pad || !m_pad || (keep_ptr && !k_pad)) return TC2_ERR_OOM;
    pad_pair_kernel<<<(T + 255) / 256, 256, 0, stream>>>(z_src, z_pad, L, Lp);
    pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(mask_ptr, m_pad, keep_ptr, k_pad, L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    z_src = z_pad;
    z_dst = out_pad;
    mask_ptr = m_pad;
    keep_ptr = k_pad;
  }

  auto* tape_u8 = static_cast<uint8_t*>(args->ctx->tape_base);
  bf* planes = (args->save_for_bwd && args->tape->tm_planes[dir_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->tm_planes[dir_idx].offset)
      : sc.take<bf>(static_cast<uint64_t>(2 * Hs) * T);
  bf* x_tri = (args->save_for_bwd && args->tape->tm_tri[dir_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->tm_tri[dir_idx].offset)
      : sc.take<bf>(static_cast<uint64_t>(Hs) * T);
  float* st_in = (args->save_for_bwd && args->tape->tm_st_in[dir_idx].bytes > 0)
      ? reinterpret_cast<float*>(tape_u8 + args->tape->tm_st_in[dir_idx].offset)
      : sc.take<float>(static_cast<uint64_t>(T) * 2ULL);
  float* st_out = (args->save_for_bwd && args->tape->tm_st_out[dir_idx].bytes > 0)
      ? reinterpret_cast<float*>(tape_u8 + args->tape->tm_st_out[dir_idx].offset)
      : sc.take<float>(static_cast<uint64_t>(T) * 2ULL);
  bf* ps = (args->save_for_bwd && args->tape->tm_ps[dir_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->tm_ps[dir_idx].offset)
      : nullptr;
  bf* gs = (args->save_for_bwd && args->tape->tm_gs[dir_idx].bytes > 0)
      ? reinterpret_cast<bf*>(tape_u8 + args->tape->tm_gs[dir_idx].offset)
      : nullptr;
  if (!planes || !x_tri || !st_in || !st_out) return TC2_ERR_OOM;

  cudaError_t e = tc2_fj_runtime::set_smem(
      (const void*)a100::k1w_kernel<true, false, true>, a100::K1W_STATS_SMEM, stream);
  if (e != cudaSuccess) return TC2_ERR_CUDA;
  e = tc2_fj_runtime::set_smem(
      (const void*)a100::k3w_kernel<128, true>, a100::K3wCfg<128>::SMEM_X, stream);
  if (e != cudaSuccess) return TC2_ERR_CUDA;
#ifdef MWE_SM120
  e = tc2_fj_runtime::set_smem(
      (const void*)a100::k3w_kernel<64, true, 4, false, true>,
      a100::K3wCfg<64, 4, true>::SMEM_X, stream);
  if (e != cudaSuccess) return TC2_ERR_CUDA;
#endif

  a100::K1wParams kp{};
  kp.z = z_src; kp.w1 = w1; kp.vs = vs; kp.vb = vb;
  kp.st = nullptr; kp.stw = reinterpret_cast<float2*>(st_in);
  kp.eps = args->eps_in; kp.mask = mask_ptr; kp.planes = planes;
  kp.T = T; kp.L = Lp; kp.D = D; kp.ncol = ncol; kp.tr = 0;
  a100::k1w_kernel<true, false, true><<<(T / 128) * (ncol / 128), 128, a100::K1W_STATS_SMEM, stream>>>(kp);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  const int mode = (dir == 1) ? 0 : 1;
  e = contract_planes(
      mode, planes, planes + static_cast<size_t>(Hs) * T, x_tri,
      Hs, Lp, stream, dev, nullptr, args->ctx->cublas_ws_ptr);
  if (e != cudaSuccess) return TC2_ERR_CUDA;

  a100::K3wParams k3p{};
  k3p.mask = mask_ptr; k3p.x = x_tri; k3p.z = z_src;
  k3p.wo = wo3; k3p.wg = wg3;
  k3p.so = so; k3p.eo = eo; k3p.sg = sg; k3p.eg = eg;
  k3p.sto = nullptr; k3p.stw = reinterpret_cast<float2*>(st_out);
  k3p.eps = args->eps_out; k3p.no_res = args->add_residual ? 0 : 1;
  k3p.sti = reinterpret_cast<const float2*>(st_in);
  k3p.ds = nullptr; k3p.keep_u8 = keep_ptr; k3p.kr_ptr = args->keep_rate_ptr;
  k3p.out = z_dst;
  k3p.ps = ps;
  k3p.gs = (ps != nullptr) ? gs : nullptr;
  k3p.T = T; k3p.L = Lp; k3p.D = D; k3p.Hc = Hs;
#ifdef MWE_SM120
  if (ps == nullptr) {
    a100::k3w_kernel<64, true, 4, false, true><<<(T / 128) * 2, a100::K3wCfg<64, 4, true>::NTHR, a100::K3wCfg<64, 4, true>::SMEM_X, stream>>>(k3p);
  } else {
    a100::k3w_kernel<128, true><<<(T / 128) * (D / 128), a100::K3wCfg<128>::NTHR, a100::K3wCfg<128>::SMEM_X, stream>>>(k3p);
  }
#else
  a100::k3w_kernel<128, true><<<(T / 128) * (D / 128), a100::K3wCfg<128>::NTHR, a100::K3wCfg<128>::SMEM_X, stream>>>(k3p);
#endif
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  if (need_pad) {
    unpad_pair_kernel<<<(L * L + 255) / 256, 256, 0, stream>>>(
        z_dst, static_cast<bf*>(args->z_out.ptr), L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

Tc2Status tc2_sm120a_trimul_bwd(const Tc2TriMulBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!args->ctx->weight_slab_base || !args->ctx->tape_base || !args->masks->seq_mask_u8 ||
      !args->z_in.ptr || !args->dz_out.ptr || !args->dz_in.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->z_in.ptr == args->dz_in.ptr || args->dz_out.ptr == args->dz_in.ptr) {
    return TC2_ERR_INVALID_ARG;  // Honor __restrict__ strictly.
  }
  if (args->dims->C_z != 128u) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }

  constexpr int D = 128, Hs = 128, ncol = 4 * Hs, Kcat = ncol + D;
  const int L = static_cast<int>(args->dims->L);
  const int Lp = static_cast<int>(args->tape->tm_l_pad);
  if (L <= 0 || Lp < L || (Lp % 16) != 0) return TC2_ERR_INVALID_ARG;
  const int T = Lp * Lp;
  if ((T % 256) != 0) return TC2_ERR_INVALID_ARG;

  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = current_device(args->ctx);
  const int nsm = tc2_fj_runtime::sm_count(dev);
  const int dir = args->outgoing ? 1 : 2;
  const int dir_idx = args->outgoing ? 0 : 1;

  const auto* wp = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  const auto* w1 = reinterpret_cast<const bf*>(wp + TriMulSm80Layout::kW1);
  const auto* vs = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kVs);
  const auto* vb = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kVb);
  const auto* wdx = reinterpret_cast<const bf*>(wp + TriMulSm80Layout::kWdx);
  const auto* wo_t = reinterpret_cast<const bf*>(wp + TriMulSm80Layout::kWoT);
  const auto* spx = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kSpx);
  const auto* eo2 = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kEo2);
  const auto* gi = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kGi);
  const auto* bi = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kBi);
  const auto* go = reinterpret_cast<const float*>(wp + TriMulSm80Layout::kGo);
  const bf* wgo_raw = wdx + static_cast<size_t>(4 * Hs) * D;

  const auto* tape_u8 = static_cast<const uint8_t*>(args->ctx->tape_base);
  const auto& td = *args->tape;
  if (td.tm_planes[dir_idx].bytes == 0 || td.tm_tri[dir_idx].bytes == 0 ||
      td.tm_st_in[dir_idx].bytes == 0 || td.tm_st_out[dir_idx].bytes == 0 ||
      td.tm_ps[dir_idx].bytes == 0) {
    return TC2_ERR_INVALID_ARG;
  }
  const auto* planes = reinterpret_cast<const bf*>(tape_u8 + td.tm_planes[dir_idx].offset);
  const auto* x_tri = reinterpret_cast<const bf*>(tape_u8 + td.tm_tri[dir_idx].offset);
  const auto* st_in = reinterpret_cast<const float*>(tape_u8 + td.tm_st_in[dir_idx].offset);
  const auto* st_out = reinterpret_cast<const float*>(tape_u8 + td.tm_st_out[dir_idx].offset);
  const auto* ps = reinterpret_cast<const bf*>(tape_u8 + td.tm_ps[dir_idx].offset);
  const bf* gs_in = (td.tm_gs[dir_idx].bytes > 0)
      ? reinterpret_cast<const bf*>(tape_u8 + td.tm_gs[dir_idx].offset)
      : nullptr;

  ScratchBump sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  const bf* z_src = static_cast<const bf*>(args->z_in.ptr);
  const bf* dy_src = static_cast<const bf*>(args->dz_out.ptr);
  bf* dx_dst = static_cast<bf*>(args->dz_in.ptr);
  const uint8_t* mask_ptr = args->masks->seq_mask_u8;
  const uint8_t* keep_ptr = args->keep_u8;

  const bool need_pad = (Lp != L);
  if (need_pad) {
    bf* z_pad = sc.take<bf>(static_cast<uint64_t>(T) * D);
    bf* dy_pad = sc.take<bf>(static_cast<uint64_t>(T) * D);
    bf* dx_pad = sc.take<bf>(static_cast<uint64_t>(T) * D);
    uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp));
    uint8_t* k_pad = keep_ptr ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * D) : nullptr;
    if (!z_pad || !dy_pad || !dx_pad || !m_pad || (keep_ptr && !k_pad)) return TC2_ERR_OOM;
    pad_pair_kernel<<<(T + 255) / 256, 256, 0, stream>>>(z_src, z_pad, L, Lp);
    pad_pair_kernel<<<(T + 255) / 256, 256, 0, stream>>>(dy_src, dy_pad, L, Lp);
    pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(mask_ptr, m_pad, keep_ptr, k_pad, L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    z_src = z_pad;
    dy_src = dy_pad;
    dx_dst = dx_pad;
    mask_ptr = m_pad;
    keep_ptr = k_pad;
  }

  // Exact FoldJet scratch layout matching tc2_tape_planner.cpp:675-706.
  bf* dpr = sc.take<bf>(static_cast<uint64_t>(T) * D);
  bf* dcat = sc.take<bf>(static_cast<uint64_t>(T) * Kcat);
  bf* dor = sc.take<bf>(static_cast<uint64_t>(Hs) * T);
  bf* dt = sc.take<bf>(static_cast<uint64_t>(Hs) * T);
  bf* dplanes = sc.take<bf>(static_cast<uint64_t>(2 * Hs) * T);
  bf* dxn = sc.take<bf>(static_cast<uint64_t>(T) * D);
  float* s12 = sc.take<float>(static_cast<uint64_t>(T) * 2ULL);
  float* part_o = sc.take<float>(static_cast<uint64_t>(T / 256) * 256ULL);
  const int nb_gb = gate_bwd_blocks_bf16(T, D, nsm);
  const int nb_li = lnin_bwd_blocks_bf16(T, D, nsm);
  float* part_gb = sc.take<float>(static_cast<uint64_t>(nb_gb) * 256ULL);
  float* part_i = sc.take<float>(static_cast<uint64_t>(nb_li) * 256ULL);
  if (!dpr || !dcat || !dor || !dt || !dplanes || !dxn ||
      !s12 || !part_o || !part_gb || !part_i) {
    return TC2_ERR_OOM;
  }

  tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
  cublasHandle_t handle = ch.get();
  if (!handle) return TC2_ERR_CUDA;

  cudaError_t err = tc2_fj_runtime::set_smem(
      (const void*)a100::k1wb_kernel, a100::K1WB_SMEM, stream);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  // Optional gs recompute reusing dcat[0..128*T] (xn) and dcat[128*T..256*T] (gs)
  // while step 1 writes dcat[512*T..640*T] — strictly disjoint.
  const bf* gs = gs_in;
  if (!gs) {
    bf* xn_buf = dcat;
    bf* gs_buf = dcat + static_cast<size_t>(T) * D;
    a100::ln_apply_kernel<D, a100::Bf16><<<nsm * 8, 256, 0, stream>>>(
        z_src, reinterpret_cast<const float2*>(st_in), gi, bi, xn_buf, T);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    err = gemm_bf16_bf16(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, D, T, D,
        wgo_raw, D, xn_buf, D, gs_buf, D, 0.5f);
    if (err != cudaSuccess) return TC2_ERR_CUDA;
    gs = gs_buf;
  }

  a100::gate_bwd_kernel<D, a100::Bf16><<<nb_gb, 256, 0, stream>>>(
      dy_src, ps, gs, nullptr, spx, eo2, reinterpret_cast<const float2*>(st_out),
      dpr, dcat + ncol, Kcat, reinterpret_cast<float2*>(s12), part_gb, T, mask_ptr, Lp,
      keep_ptr, args->keep_rate_ptr);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  err = gemm_bf16_bf16(handle, CUBLAS_OP_T, CUBLAS_OP_N, T, Hs, D, dpr, D, wo_t, D, dor, T);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  a100::lnout_bwd_kernel<a100::Bf16><<<dim3(T / 256, Hs / a100::LOB_CH), 256, 0, stream>>>(
      dor, x_tri, reinterpret_cast<const float2*>(st_out), reinterpret_cast<const float2*>(s12),
      go, dt, part_o, T, Hs, mask_ptr, Lp);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  const bf* a_pl = planes;
  const bf* b_pl = planes + static_cast<size_t>(Hs) * T;
  bf* da_pl = dplanes;
  bf* db_pl = dplanes + static_cast<size_t>(Hs) * T;
  if (dir == 1) {
    err = contract_planes(2, dt, b_pl, da_pl, Hs, Lp, stream, dev, handle, args->ctx->cublas_ws_ptr);
    if (err == cudaSuccess) {
      err = contract_planes(1, dt, a_pl, db_pl, Hs, Lp, stream, dev, handle, args->ctx->cublas_ws_ptr);
    }
  } else {
    err = contract_planes(0, b_pl, dt, da_pl, Hs, Lp, stream, dev, handle, args->ctx->cublas_ws_ptr);
    if (err == cudaSuccess) {
      err = contract_planes(2, a_pl, dt, db_pl, Hs, Lp, stream, dev, handle, args->ctx->cublas_ws_ptr);
    }
  }
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  a100::K1wbParams bp{};
  bp.z = z_src; bp.w1 = w1; bp.vs = vs; bp.vb = vb;
  bp.st = reinterpret_cast<const float2*>(st_in);
  bp.mask = mask_ptr; bp.da = dplanes; bp.dpre = dcat;
  bp.T = T; bp.L = Lp; bp.D = D; bp.ncol = ncol; bp.ldd = Kcat;
  a100::k1wb_kernel<<<(T / 128) * (ncol / 128), 128, a100::K1WB_SMEM, stream>>>(bp);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  err = gemm_bf16_bf16(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, T, Kcat, wdx, D, dcat, Kcat, dxn, D);
  if (err != cudaSuccess) return TC2_ERR_CUDA;

  a100::lnin_bwd_kernel<D, a100::Bf16><<<nb_li, 256, 0, stream>>>(
      dxn, z_src, dy_src, reinterpret_cast<const float2*>(st_in), gi, dx_dst, part_i, T, mask_ptr, Lp,
      args->add_residual ? 1 : 0);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  if (need_pad) {
    unpad_pair_kernel<<<(L * L + 255) / 256, 256, 0, stream>>>(
        dx_dst, static_cast<bf*>(args->dz_in.ptr), L, Lp);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

}  // namespace tc2::trunk
