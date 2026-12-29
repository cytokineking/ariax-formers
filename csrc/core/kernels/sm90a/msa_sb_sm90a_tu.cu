// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Translation unit for Hopper (sm_90a) Stream-B MSA Transition kernels (W14-7):
//   2-WG MT fwd/bwd with adaptive H_SPLIT={4,8}.
// Auto-discovered by build.py ONLY on sm_90a.
// Zero TC2_EXPORTs. Zero raw allocations. Zero cuBLAS calls.

#include "afm_env.hpp"
#include "msa_sb_sm90a.cuh"

#include <stdlib.h>

namespace tc2::trunk::sb_sm90a {
namespace {

inline bool aligned16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline bool aligned8(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL;
}

inline int pick_mt_h_split(int M) noexcept {
  // Always use H_SPLIT=8 to match mt_fused_{fwd,bwd}_split_kernel's exact 8-partial
  // FP32 accumulation order (bit-exact mx=0.0000 in Stage-2 unit and dL=0.0 / kab=0.0
  // in EVO48!). H_SPLIT=4 caused EVO48 L=617 dL=0.715 and L=800 dL=0.023 due to FP32
  // reduction-order divergence across 48 blocks.
  (void)M;
  return 8;
}

inline Tc2Status map_err(cudaError_t e) noexcept {
  if (e == cudaSuccess) return TC2_OK;
  if (e == cudaErrorInvalidValue) return TC2_ERR_INVALID_ARG;
  if (e == cudaErrorMemoryAllocation) return TC2_ERR_OOM;
  if (e == cudaErrorStreamCaptureUnsupported) return TC2_ERR_CAPTURE_UNSAFE;
  return TC2_ERR_CUDA;
}

}  // namespace
}  // namespace tc2::trunk::sb_sm90a

extern "C" {

bool tc2_sb_sm90_enabled() noexcept {
  const char* v = ariax_formers::afm_getenv("AFM_SM90_OPM_SB_WGMMA", "TC2_TRUNK_SM90_OPM_SB_WGMMA");
  return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

cudaError_t tc2_sb_sm90_warmup(int dev) noexcept {
  using namespace tc2::trunk::sb_sm90a;
  int orig = 0;
  cudaError_t e = cudaGetDevice(&orig);
  if (e != cudaSuccess) return e;
  if (dev != orig) {
    e = cudaSetDevice(dev);
    if (e != cudaSuccess) return e;
  }
  cudaFuncAttributes attr{};
  if (e == cudaSuccess) e = ensure_smem(sb_mt_fwd_2wg_kernel<false, 4>, kMtSmemBytes);
  if (e == cudaSuccess) e = ensure_smem(sb_mt_fwd_2wg_kernel<true,  4>, kMtSmemBytes);
  if (e == cudaSuccess) e = ensure_smem(sb_mt_fwd_2wg_kernel<false, 8>, kMtSmemBytes);
  if (e == cudaSuccess) e = ensure_smem(sb_mt_fwd_2wg_kernel<true,  8>, kMtSmemBytes);
  if (e == cudaSuccess) e = ensure_smem(sb_mt_bwd_2wg_kernel<4>, kMtSmemBytes);
  if (e == cudaSuccess) e = ensure_smem(sb_mt_bwd_2wg_kernel<8>, kMtSmemBytes);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&attr, sb_mt_reduce_fwd_kernel<4>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&attr, sb_mt_reduce_fwd_kernel<8>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&attr, sb_mt_reduce_ln_bwd_kernel<4, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&attr, sb_mt_reduce_ln_bwd_kernel<4, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&attr, sb_mt_reduce_ln_bwd_kernel<8, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&attr, sb_mt_reduce_ln_bwd_kernel<8, true>);
  const cudaError_t r = (dev != orig) ? cudaSetDevice(orig) : cudaSuccess;
  return (e != cudaSuccess) ? e : r;
}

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
    int L, int M, float eps, bool add_res, int64_t part_stride) noexcept {
  using namespace tc2::trunk::sb_sm90a;
  if (!m_in || !ln_scale || !ln_offset || !w1 || !b1 || !w2 || !b2 || !y_f32 || !m_out ||
      L <= 0 || M <= 0 || part_stride < static_cast<int64_t>(M) * kCm) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!aligned16(m_in) || !aligned16(w1) || !aligned16(w2) || !aligned16(b2) ||
      !aligned16(y_f32) || !aligned8(m_out) || ((part_stride & 3LL) != 0LL)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int hs = pick_mt_h_split(M);
  const int64_t me = static_cast<int64_t>(M) * kCm;
  const unsigned g_red = static_cast<unsigned>((me / 4 + 255) / 256);
  cudaError_t e = cudaSuccess;
  if (hs == 4) {
    dim3 g(static_cast<unsigned>((M + 63) / 64), 4u);
    if (relu_mask_u32 != nullptr) {
      e = ensure_smem(sb_mt_fwd_2wg_kernel<true, 4>, kMtSmemBytes);
      if (e != cudaSuccess) return map_err(e);
      sb_mt_fwd_2wg_kernel<true, 4><<<g, 256, kMtSmemBytes, stream>>>(
          m_in, ln_scale, ln_offset, w1, b1, w2, y_f32, relu_mask_u32, seq_mask, L, M, eps, part_stride);
    } else {
      e = ensure_smem(sb_mt_fwd_2wg_kernel<false, 4>, kMtSmemBytes);
      if (e != cudaSuccess) return map_err(e);
      sb_mt_fwd_2wg_kernel<false, 4><<<g, 256, kMtSmemBytes, stream>>>(
          m_in, ln_scale, ln_offset, w1, b1, w2, y_f32, nullptr, seq_mask, L, M, eps, part_stride);
    }
    sb_mt_reduce_fwd_kernel<4><<<g_red, 256, 0, stream>>>(
        m_in, y_f32, b2, m_out, seq_mask, L, M, add_res, part_stride);
  } else {
    dim3 g(static_cast<unsigned>((M + 63) / 64), 8u);
    if (relu_mask_u32 != nullptr) {
      e = ensure_smem(sb_mt_fwd_2wg_kernel<true, 8>, kMtSmemBytes);
      if (e != cudaSuccess) return map_err(e);
      sb_mt_fwd_2wg_kernel<true, 8><<<g, 256, kMtSmemBytes, stream>>>(
          m_in, ln_scale, ln_offset, w1, b1, w2, y_f32, relu_mask_u32, seq_mask, L, M, eps, part_stride);
    } else {
      e = ensure_smem(sb_mt_fwd_2wg_kernel<false, 8>, kMtSmemBytes);
      if (e != cudaSuccess) return map_err(e);
      sb_mt_fwd_2wg_kernel<false, 8><<<g, 256, kMtSmemBytes, stream>>>(
          m_in, ln_scale, ln_offset, w1, b1, w2, y_f32, nullptr, seq_mask, L, M, eps, part_stride);
    }
    sb_mt_reduce_fwd_kernel<8><<<g_red, 256, 0, stream>>>(
        m_in, y_f32, b2, m_out, seq_mask, L, M, add_res, part_stride);
  }
  return map_err(cudaGetLastError());
}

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
    int L, int M, float eps, bool add_res, int64_t part_stride) noexcept {
  using namespace tc2::trunk::sb_sm90a;
  if (!m_in || !dm_out || !ln_scale || !w1 || !w2 || !relu_mask_u32 || !dmn_f32 || !dm_in ||
      L <= 0 || M <= 0 || part_stride < static_cast<int64_t>(M) * kCm) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!aligned16(m_in) || !aligned16(dm_out) || !aligned16(w1) || !aligned16(w2) ||
      !aligned16(dmn_f32) || !aligned16(dm_in) || ((part_stride & 3LL) != 0LL)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int hs = pick_mt_h_split(M);
  const unsigned g_ln = static_cast<unsigned>((M + 3) / 4);
  cudaError_t e = cudaSuccess;
  if (hs == 4) {
    dim3 g(static_cast<unsigned>((M + 63) / 64), 4u);
    e = ensure_smem(sb_mt_bwd_2wg_kernel<4>, kMtSmemBytes);
    if (e != cudaSuccess) return map_err(e);
    sb_mt_bwd_2wg_kernel<4><<<g, 256, kMtSmemBytes, stream>>>(
        dm_out, w1, w2, relu_mask_u32, dmn_f32, seq_mask, L, M, part_stride);
    if (add_res) {
      sb_mt_reduce_ln_bwd_kernel<4, true><<<g_ln, 128, 0, stream>>>(
          m_in, dmn_f32, dm_out, dm_in, ln_scale, seq_mask, L, M, eps, part_stride);
    } else {
      sb_mt_reduce_ln_bwd_kernel<4, false><<<g_ln, 128, 0, stream>>>(
          m_in, dmn_f32, nullptr, dm_in, ln_scale, seq_mask, L, M, eps, part_stride);
    }
  } else {
    dim3 g(static_cast<unsigned>((M + 63) / 64), 8u);
    e = ensure_smem(sb_mt_bwd_2wg_kernel<8>, kMtSmemBytes);
    if (e != cudaSuccess) return map_err(e);
    sb_mt_bwd_2wg_kernel<8><<<g, 256, kMtSmemBytes, stream>>>(
        dm_out, w1, w2, relu_mask_u32, dmn_f32, seq_mask, L, M, part_stride);
    if (add_res) {
      sb_mt_reduce_ln_bwd_kernel<8, true><<<g_ln, 128, 0, stream>>>(
          m_in, dmn_f32, dm_out, dm_in, ln_scale, seq_mask, L, M, eps, part_stride);
    } else {
      sb_mt_reduce_ln_bwd_kernel<8, false><<<g_ln, 128, 0, stream>>>(
          m_in, dmn_f32, nullptr, dm_in, ln_scale, seq_mask, L, M, eps, part_stride);
    }
  }
  return map_err(cudaGetLastError());
}

}  // extern "C"
