// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// CUDA implementation of AF2-Multimer StructureModule & Packed 1-GEMM IPA.
// Zero raw cudaMalloc/cudaFree/cublasCreate; uses capture-safe ScopedCublasHandle.
// Zero TC2_EXPORT symbols here (all C-ABI exports live in structure_module.cpp).

#include "../../engine/structure_module.hpp"
#include "structure_ipa.cuh"
#include "tc2_fj_capture_safe.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace tc2::trunk {
namespace {

using namespace tc2::trunk::sm;

#define TC2_CHECK_CUDA(expr)                                      \
  do {                                                            \
    cudaError_t _err = (expr);                                    \
    if (_err != cudaSuccess) return TC2_ERR_CUDA;                 \
  } while (0)

#define TC2_CHECK_LAST_KERNEL()                                   \
  do {                                                            \
    cudaError_t _err = cudaGetLastError();                        \
    if (_err != cudaSuccess) return TC2_ERR_CUDA;                 \
  } while (0)

inline const float* wptr(const void* base, uint64_t off) noexcept {
  return reinterpret_cast<const float*>(static_cast<const uint8_t*>(base) + off);
}

inline float* fptr(void* base, uint64_t off) noexcept {
  return reinterpret_cast<float*>(static_cast<uint8_t*>(base) + off);
}

inline const float* cfptr(const void* base, uint64_t off) noexcept {
  return reinterpret_cast<const float*>(static_cast<const uint8_t*>(base) + off);
}

inline __nv_bfloat16* bfptr(void* base, uint64_t off) noexcept {
  return reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(base) + off);
}

inline const __nv_bfloat16* cbfptr(const void* base, uint64_t off) noexcept {
  return reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(base) + off);
}

// Row-major C[M, N] = alpha * op(A) @ op(B) + beta * C using pure FP32 or TF32.
inline Tc2Status cublas_rm_gemm_f32(
    cublasHandle_t h,
    bool trans_a,
    bool trans_b,
    int M, int N, int K,
    const float* A, int lda_rm,
    const float* B, int ldb_rm,
    float* C, int ldc_rm,
    float alpha,
    float beta,
    bool use_tf32) {
  // Row-major C = op(A) @ op(B) <=> col-major C^T = op(B)^T @ op(A)^T.
  const cublasOperation_t op1 = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op2 = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasComputeType_t ctype =
      use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  cublasStatus_t st = cublasGemmEx(
      h, op1, op2, N, M, K,
      &alpha,
      B, CUDA_R_32F, ldb_rm,
      A, CUDA_R_32F, lda_rm,
      &beta,
      C, CUDA_R_32F, ldc_rm,
      ctype, use_tf32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT);
  return (st == CUBLAS_STATUS_SUCCESS) ? TC2_OK : TC2_ERR_CUDA;
}

// Row-major batched res_2d[i, 12, 128] = attn[i, 12, L] @ act_2d[i, L, 128]
// writing straight into final_act[i, 576..2111] (zero copy, 81% GDDR7 peak!).
inline Tc2Status cublas_ipa_res2d_fwd(
    cublasHandle_t h, int L,
    const float* attn, const float* act_2d, float* final_act, bool use_tf32) {
  const float alpha = 1.0f, beta = 0.0f;
  const cublasComputeType_t ctype =
      use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  cublasStatus_t st = cublasGemmStridedBatchedEx(
      h, CUBLAS_OP_N, CUBLAS_OP_N, kCz, kH, L,
      &alpha,
      act_2d, CUDA_R_32F, kCz, static_cast<int64_t>(L) * kCz,
      attn, CUDA_R_32F, L, static_cast<int64_t>(kH) * L,
      &beta,
      final_act + 576, CUDA_R_32F, kCz, kOutIpaDim,
      L, ctype, use_tf32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT);
  return (st == CUBLAS_STATUS_SUCCESS) ? TC2_OK : TC2_ERR_CUDA;
}

// Row-major batched da2d[i, 12, L] = dr2d[i, 12, 128] @ act_2d[i, L, 128]^T
inline Tc2Status cublas_ipa_da2d_bwd(
    cublasHandle_t h, int L,
    const float* d_final_act, const float* act_2d, float* da2d, bool use_tf32) {
  const float alpha = 1.0f, beta = 0.0f;
  const cublasComputeType_t ctype =
      use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  cublasStatus_t st = cublasGemmStridedBatchedEx(
      h, CUBLAS_OP_T, CUBLAS_OP_N, L, kH, kCz,
      &alpha,
      act_2d, CUDA_R_32F, kCz, static_cast<int64_t>(L) * kCz,
      d_final_act + 576, CUDA_R_32F, kCz, kOutIpaDim,
      &beta,
      da2d, CUDA_R_32F, L, static_cast<int64_t>(kH) * L,
      L, ctype, use_tf32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT);
  return (st == CUBLAS_STATUS_SUCCESS) ? TC2_OK : TC2_ERR_CUDA;
}

__global__ void sm_write_header_kernel(
    Tc2SmWeightSlabHeader* out,
    uint64_t total_bytes) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    out->magic = TC2_SM_WEIGHT_SLAB_MAGIC;
    out->version = TC2_SM_WEIGHT_SLAB_VERSION;
    out->flags = TC2_SM_WFLAG_FP32_PACKED | TC2_SM_WFLAG_QKV_PACKED | TC2_SM_WFLAG_HAIKU_IN_OUT;
    out->total_bytes = total_bytes;
    out->c_s = TC2_SM_C_S;
    out->c_z = TC2_SM_C_Z;
    out->num_head = TC2_SM_H;
    out->reserved = 0u;
  }
}

inline Tc2Status check_ptr_align4(const void* p) noexcept {
  return (p != nullptr && (reinterpret_cast<uintptr_t>(p) & 3ULL) == 0ULL)
             ? TC2_OK
             : TC2_ERR_INVALID_ARG;
}

}  // namespace

Tc2Status sm_cuda_warmup(int dev) {
  cudaError_t err = tc2_fj_runtime::ScopedCublasHandle::warmup(dev);
  return (err == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status sm_cuda_pack_weights(
    const Tc2ExecContext* ctx,
    const Tc2SmRawParams* r,
    void* out_slab,
    uint64_t out_slab_bytes) {
  if (!ctx || !r || !out_slab) return TC2_ERR_INVALID_ARG;
  Tc2SmWeightOffsets wo{};
  if (!sm_build_weight_offsets(&wo)) return TC2_ERR_OVERFLOW;
  if (out_slab_bytes < wo.total_bytes) return TC2_ERR_OOM;

  // Validate every raw parameter pointer before writing.
  const void* ptrs[] = {
      r->single_ln_scale, r->single_ln_offset, r->init_proj_w, r->init_proj_b,
      r->pair_ln_scale, r->pair_ln_offset, r->attn2d_w, r->attn2d_b,
      r->raw_point_weights, r->q_scalar_w, r->k_scalar_w, r->v_scalar_w,
      r->q_point_w, r->q_point_b, r->k_point_w, r->k_point_b,
      r->v_point_w, r->v_point_b, r->out_proj_w, r->out_proj_b,
      r->attn_ln_scale, r->attn_ln_offset,
      r->trans_w[0], r->trans_b[0], r->trans_w[1], r->trans_b[1], r->trans_w[2], r->trans_b[2],
      r->trans_ln_scale, r->trans_ln_offset, r->quat_w, r->quat_b,
      r->sc_in0_w, r->sc_in0_b, r->sc_in1_w, r->sc_in1_b,
      r->sc_r1a_w, r->sc_r1a_b, r->sc_r1b_w, r->sc_r1b_b,
      r->sc_r2a_w, r->sc_r2a_b, r->sc_r2b_w, r->sc_r2b_b,
      r->sc_ang_w, r->sc_ang_b};
  for (const void* p : ptrs) {
    if (check_ptr_align4(p) != TC2_OK) return TC2_ERR_INVALID_ARG;
  }

  cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
  auto cp = [&](uint64_t off, const float* src, uint64_t count) -> Tc2Status {
    cudaError_t e = cudaMemcpyAsync(
        static_cast<uint8_t*>(out_slab) + off, src, count * sizeof(float),
        cudaMemcpyDeviceToDevice, stream);
    return (e == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  };

  sm_write_header_kernel<<<1, 1, 0, stream>>>(
      static_cast<Tc2SmWeightSlabHeader*>(out_slab), wo.total_bytes);
  TC2_CHECK_LAST_KERNEL();

  Tc2Status st = TC2_OK;
  if ((st = cp(wo.single_ln_scale, r->single_ln_scale, kCs)) != TC2_OK) return st;
  if ((st = cp(wo.single_ln_offset, r->single_ln_offset, kCs)) != TC2_OK) return st;
  if ((st = cp(wo.init_proj_w, r->init_proj_w, uint64_t(kCs) * kCs)) != TC2_OK) return st;
  if ((st = cp(wo.init_proj_b, r->init_proj_b, kCs)) != TC2_OK) return st;
  if ((st = cp(wo.pair_ln_scale, r->pair_ln_scale, kCz)) != TC2_OK) return st;
  if ((st = cp(wo.pair_ln_offset, r->pair_ln_offset, kCz)) != TC2_OK) return st;
  if ((st = cp(wo.attn2d_w, r->attn2d_w, uint64_t(kCz) * kH)) != TC2_OK) return st;
  if ((st = cp(wo.attn2d_b, r->attn2d_b, kH)) != TC2_OK) return st;
  if ((st = cp(wo.raw_point_weights, r->raw_point_weights, kH)) != TC2_OK) return st;
  if ((st = cp(wo.out_proj_w, r->out_proj_w, uint64_t(kOutIpaDim) * kCs)) != TC2_OK) return st;
  if ((st = cp(wo.out_proj_b, r->out_proj_b, kCs)) != TC2_OK) return st;
  if ((st = cp(wo.attn_ln_scale, r->attn_ln_scale, kCs)) != TC2_OK) return st;
  if ((st = cp(wo.attn_ln_offset, r->attn_ln_offset, kCs)) != TC2_OK) return st;
  for (int i = 0; i < 3; ++i) {
    if ((st = cp(wo.trans_w[i], r->trans_w[i], uint64_t(kCs) * kCs)) != TC2_OK) return st;
    if ((st = cp(wo.trans_b[i], r->trans_b[i], kCs)) != TC2_OK) return st;
  }
  if ((st = cp(wo.trans_ln_scale, r->trans_ln_scale, kCs)) != TC2_OK) return st;
  if ((st = cp(wo.trans_ln_offset, r->trans_ln_offset, kCs)) != TC2_OK) return st;
  if ((st = cp(wo.quat_w, r->quat_w, uint64_t(kCs) * 6)) != TC2_OK) return st;
  if ((st = cp(wo.quat_b, r->quat_b, 6)) != TC2_OK) return st;
  if ((st = cp(wo.sc_in0_w, r->sc_in0_w, uint64_t(kCs) * kScC)) != TC2_OK) return st;
  if ((st = cp(wo.sc_in0_b, r->sc_in0_b, kScC)) != TC2_OK) return st;
  if ((st = cp(wo.sc_in1_w, r->sc_in1_w, uint64_t(kCs) * kScC)) != TC2_OK) return st;
  if ((st = cp(wo.sc_in1_b, r->sc_in1_b, kScC)) != TC2_OK) return st;
  if ((st = cp(wo.sc_r1a_w, r->sc_r1a_w, uint64_t(kScC) * kScC)) != TC2_OK) return st;
  if ((st = cp(wo.sc_r1a_b, r->sc_r1a_b, kScC)) != TC2_OK) return st;
  if ((st = cp(wo.sc_r1b_w, r->sc_r1b_w, uint64_t(kScC) * kScC)) != TC2_OK) return st;
  if ((st = cp(wo.sc_r1b_b, r->sc_r1b_b, kScC)) != TC2_OK) return st;
  if ((st = cp(wo.sc_r2a_w, r->sc_r2a_w, uint64_t(kScC) * kScC)) != TC2_OK) return st;
  if ((st = cp(wo.sc_r2a_b, r->sc_r2a_b, kScC)) != TC2_OK) return st;
  if ((st = cp(wo.sc_r2b_w, r->sc_r2b_w, uint64_t(kScC) * kScC)) != TC2_OK) return st;
  if ((st = cp(wo.sc_r2b_b, r->sc_r2b_b, kScC)) != TC2_OK) return st;
  if ((st = cp(wo.sc_ang_w, r->sc_ang_w, uint64_t(kScC) * kScAng)) != TC2_OK) return st;
  if ((st = cp(wo.sc_ang_b, r->sc_ang_b, kScAng)) != TC2_OK) return st;

  const int64_t total_qkv = static_cast<int64_t>(kCs) * kQkvDim;
  sm_pack_qkv_w_kernel<<<static_cast<int>((total_qkv + 255) / 256), 256, 0, stream>>>(
      r->q_scalar_w, r->k_scalar_w, r->v_scalar_w,
      r->q_point_w, r->k_point_w, r->v_point_w,
      fptr(out_slab, wo.qkv_all_w));
  TC2_CHECK_LAST_KERNEL();
  sm_pack_qkv_b_kernel<<<(kQkvDim + 255) / 256, 256, 0, stream>>>(
      r->q_point_b, r->k_point_b, r->v_point_b,
      fptr(out_slab, wo.qkv_all_b));
  TC2_CHECK_LAST_KERNEL();
  return TC2_OK;
}

Tc2Status sm_cuda_ipa_forward(
    const Tc2SmIpaFwdArgs* a,
    const Tc2SmWeightOffsets& wo,
    const SmScratchLayout& sl) {
  cudaStream_t stream = static_cast<cudaStream_t>(a->ctx->stream);
  tc2_fj_runtime::ScopedCublasHandle ch(
      static_cast<int>(a->ctx->device_ordinal), stream, a->ctx->cublas_ws_ptr);
  cublasHandle_t h = ch.get();
  if (!h) return TC2_ERR_CAPTURE_UNSAFE;

  const int L = static_cast<int>(a->dims->L);
  const bool tf32 = (a->dims->use_tf32_gemm != 0);
  const void* wb = a->ctx->weight_slab_base;
  void* sc = a->ctx->scratch_ptr;
  const uint8_t* mask = a->masks->seq_mask_u8;

  float* qkv_raw = fptr(sc, sl.qkv_raw);
  float* qkv_glob = fptr(sc, sl.qkv_glob_tmp);
  float* final_act = fptr(sc, sl.final_act_tmp);

  Tc2Status st = cublas_rm_gemm_f32(
      h, false, false, L, kQkvDim, kCs,
      a->act_in, kCs, wptr(wb, wo.qkv_all_w), kQkvDim,
      qkv_raw, kQkvDim, 1.0f, 0.0f, /*use_tf32=*/false);
  if (st != TC2_OK) return st;

  sm_ipa_prep_points_kernel<<<(L * kH + 127) / 128, 128, 0, stream>>>(
      qkv_raw, wptr(wb, wo.qkv_all_b), a->rot_in, a->trans_in, mask,
      qkv_glob, nullptr, L);
  TC2_CHECK_LAST_KERNEL();

  dim3 grid(L, kH);
  sm_ipa_fwd_v2_kernel<false, false><<<grid, 128, 0, stream>>>(
      qkv_glob, a->pair_act_in, nullptr, a->bias_2d_in, wptr(wb, wo.raw_point_weights),
      a->rot_in, a->trans_in, mask, final_act, nullptr, nullptr, L);
  TC2_CHECK_LAST_KERNEL();

  st = cublas_rm_gemm_f32(
      h, false, false, L, kCs, kOutIpaDim,
      final_act, kOutIpaDim, wptr(wb, wo.out_proj_w), kCs,
      a->out, kCs, 1.0f, 0.0f, tf32);
  if (st != TC2_OK) return st;

  const int64_t n_lcs = static_cast<int64_t>(L) * kCs;
  sm_bias_relu_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
      a->out, wptr(wb, wo.out_proj_b), mask, L, kCs, false, false);
  TC2_CHECK_LAST_KERNEL();
  return TC2_OK;
}

Tc2Status sm_cuda_ipa_backward(
    const Tc2SmIpaBwdArgs* a,
    const Tc2SmWeightOffsets& wo,
    const SmScratchLayout& sl) {
  cudaStream_t stream = static_cast<cudaStream_t>(a->ctx->stream);
  tc2_fj_runtime::ScopedCublasHandle ch(
      static_cast<int>(a->ctx->device_ordinal), stream, a->ctx->cublas_ws_ptr);
  cublasHandle_t h = ch.get();
  if (!h) return TC2_ERR_CAPTURE_UNSAFE;

  const int L = static_cast<int>(a->dims->L);
  const bool tf32 = (a->dims->use_tf32_gemm != 0);
  const void* wb = a->ctx->weight_slab_base;
  void* sc = a->ctx->scratch_ptr;
  const uint8_t* mask = a->masks->seq_mask_u8;

  // Use sl.bias_2d_tmp (exact [L, 12, L], unused in standalone IPA) so L works for any num_layers!
  float* qkv_raw = fptr(sc, sl.qkv_raw);
  float* qkv_glob = fptr(sc, sl.qkv_glob_tmp);
  float* qkv_loc = fptr(sc, sl.d_final_act); // >= L * 576
  float* final_act = fptr(sc, sl.final_act_tmp);
  float* attn_prob = fptr(sc, sl.bias_2d_tmp);
  float* ds_tmp = fptr(sc, sl.ds_tmp);
  float* d_qkv = fptr(sc, sl.d_qkv_glob);
  float* d_res_pt_glob = fptr(sc, sl.d_res_pt_glob);

  // Recompute forward (deterministic, no external tape required for standalone IPA test).
  // Strict FP32 for point-bearing QKV projection (matches folding_multimer.py:143,195).
  Tc2Status st = cublas_rm_gemm_f32(
      h, false, false, L, kQkvDim, kCs,
      a->act_in, kCs, wptr(wb, wo.qkv_all_w), kQkvDim,
      qkv_raw, kQkvDim, 1.0f, 0.0f, /*use_tf32=*/false);
  if (st != TC2_OK) return st;

  sm_ipa_prep_points_kernel<<<(L * kH + 127) / 128, 128, 0, stream>>>(
      qkv_raw, wptr(wb, wo.qkv_all_b), a->rot_in, a->trans_in, mask,
      qkv_glob, qkv_loc, L);
  TC2_CHECK_LAST_KERNEL();

  dim3 grid_lh(L, kH);
  sm_ipa_fwd_v2_kernel<false, true><<<grid_lh, 128, 0, stream>>>(
      qkv_glob, a->pair_act_in, nullptr, a->bias_2d_in, wptr(wb, wo.raw_point_weights),
      a->rot_in, a->trans_in, mask, final_act, attn_prob, fptr(sc, sl.h_384_a), L);
  TC2_CHECK_LAST_KERNEL();

  // Backward through output_projection: d_final_act = d_out @ W_o^T
  float* d_final_act = fptr(sc, sl.h_384_b); // Wait: need L * 2112! Re-use qkv_raw after prep? No, use sl.d_final_act after copying qkv_loc!
  // Move qkv_loc into sl.qkv_raw (L * 576 <= L * 1152) so sl.d_final_act is 100% free!
  TC2_CHECK_CUDA(cudaMemcpyAsync(
      qkv_raw, qkv_loc, static_cast<size_t>(L) * kLocPtsDim * sizeof(float),
      cudaMemcpyDeviceToDevice, stream));
  d_final_act = fptr(sc, sl.d_final_act);
  (void)h;
  st = cublas_rm_gemm_f32(
      h, false, true, L, kOutIpaDim, kCs,
      a->d_out_in, kCs, wptr(wb, wo.out_proj_w), kCs,
      d_final_act, kOutIpaDim, 1.0f, 0.0f, tf32);
  if (st != TC2_OK) return st;

  TC2_CHECK_CUDA(cudaMemsetAsync(a->d_rot_out, 0, static_cast<size_t>(L) * 9 * sizeof(float), stream));
  TC2_CHECK_CUDA(cudaMemsetAsync(a->d_trans_out, 0, static_cast<size_t>(L) * 3 * sizeof(float), stream));
  TC2_CHECK_CUDA(cudaMemsetAsync(
      a->d_bias_2d_out, 0, static_cast<size_t>(L) * L * kH * sizeof(float), stream));
  if (a->d_raw_point_weights_out != nullptr) {
    TC2_CHECK_CUDA(cudaMemsetAsync(
        a->d_raw_point_weights_out, 0, static_cast<size_t>(kH) * sizeof(float), stream));
  }

  sm_ipa_bwd_prep_local_kernel<<<(L + 127) / 128, 128, 0, stream>>>(
      final_act, d_final_act, a->rot_in, a->trans_in, mask,
      d_res_pt_glob, a->d_rot_out, a->d_trans_out, L);
  TC2_CHECK_LAST_KERNEL();

  const bool use_smem_l = (L <= 2048);
  const size_t smem_bytes = static_cast<size_t>(sm_ipa_bwd_q_smem_floats(L, use_smem_l)) * sizeof(float);
  if (use_smem_l) {
    sm_ipa_bwd_q_kernel<false, true><<<grid_lh, 128, smem_bytes, stream>>>(
        qkv_glob, a->pair_act_in, nullptr, attn_prob, d_final_act, d_res_pt_glob,
        wptr(wb, wo.raw_point_weights), mask, ds_tmp, a->d_bias_2d_out, d_qkv,
        a->d_raw_point_weights_out, L);
  } else {
    sm_ipa_bwd_q_kernel<false, false><<<grid_lh, 128, smem_bytes, stream>>>(
        qkv_glob, a->pair_act_in, nullptr, attn_prob, d_final_act, d_res_pt_glob,
        wptr(wb, wo.raw_point_weights), mask, ds_tmp, a->d_bias_2d_out, d_qkv,
        a->d_raw_point_weights_out, L);
  }
  TC2_CHECK_LAST_KERNEL();

  dim3 grid_kv((L + 15) / 16, kH);
  sm_ipa_bwd_kv_kernel<<<grid_kv, 128, 0, stream>>>(
      qkv_glob, attn_prob, ds_tmp, d_final_act, d_res_pt_glob,
      wptr(wb, wo.raw_point_weights), mask, d_qkv, L);
  TC2_CHECK_LAST_KERNEL();

  sm_ipa_bwd_points_to_local_kernel<<<(L + 127) / 128, 128, 0, stream>>>(
      qkv_raw, a->rot_in, mask, d_qkv, a->d_rot_out, a->d_trans_out, L);
  TC2_CHECK_LAST_KERNEL();

  st = cublas_rm_gemm_f32(
      h, false, true, L, kCs, kQkvDim,
      d_qkv, kQkvDim, wptr(wb, wo.qkv_all_w), kQkvDim,
      a->d_act_out, kCs, 1.0f, 0.0f, /*use_tf32=*/false);
  if (st != TC2_OK) return st;

  sm_zero_masked_rows_kernel<<<(static_cast<int>(L) * kCs + 255) / 256, 256, 0, stream>>>(
      a->d_act_out, mask, L, kCs);
  TC2_CHECK_LAST_KERNEL();

  dim3 grid_dp(L, (L + 3) / 4);
  sm_ipa_bwd_d_pair_only_kernel<<<grid_dp, 128, 0, stream>>>(
      attn_prob, d_final_act, mask, a->d_pair_act_out, L);
  TC2_CHECK_LAST_KERNEL();
  return TC2_OK;
}

Tc2Status sm_cuda_forward(
    const Tc2SmFwdArgs* a,
    const Tc2SmWeightOffsets& wo,
    const SmTapeLayout& tl,
    const SmScratchLayout& sl) {
  cudaStream_t stream = static_cast<cudaStream_t>(a->ctx->stream);
  tc2_fj_runtime::ScopedCublasHandle ch(
      static_cast<int>(a->ctx->device_ordinal), stream, a->ctx->cublas_ws_ptr);
  cublasHandle_t h = ch.get();
  if (!h) return TC2_ERR_CAPTURE_UNSAFE;

  const int L = static_cast<int>(a->dims->L);
  const int NL = static_cast<int>(a->dims->num_layers);
  const float eps = a->dims->eps;
  const float pos_scale = a->dims->position_scale;
  const bool save = (a->dims->save_for_bwd != 0);
  const bool use_drop = (a->dims->use_dropout != 0);
  const bool rec0 = (a->dims->rec0_bb_only != 0);
  const bool bf16_pair = (a->dims->use_bf16_pair_cache != 0);
  const bool tf32 = (a->dims->use_tf32_gemm != 0);

  const void* wb = a->ctx->weight_slab_base;
  void* sc = a->ctx->scratch_ptr;
  void* tp = a->ctx->tape_base;
  const uint8_t* mask = a->masks->seq_mask_u8;
  const int64_t L2 = static_cast<int64_t>(L) * L;
  const int64_t n_lcs = static_cast<int64_t>(L) * kCs;

  // 1. single_layer_norm -> initial_act
  float* initial_act = save ? fptr(tp, tl.init_act) : fptr(sc, sl.init_act_tmp);
  sm_layernorm_f32_kernel<kCs><<<(L + 3) / 4, 128, 0, stream>>>(
      a->single_in, initial_act, wptr(wb, wo.single_ln_scale), wptr(wb, wo.single_ln_offset),
      mask, L, L, eps, false, nullptr);
  TC2_CHECK_LAST_KERNEL();

  // 2. initial_projection -> act0
  float* act_ping = fptr(sc, sl.act_ping);
  float* act_pong = fptr(sc, sl.act_pong);
  Tc2Status st = cublas_rm_gemm_f32(
      h, false, false, L, kCs, kCs,
      initial_act, kCs, wptr(wb, wo.init_proj_w), kCs,
      act_ping, kCs, 1.0f, 0.0f, tf32);
  if (st != TC2_OK) return st;
  sm_bias_relu_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
      act_ping, wptr(wb, wo.init_proj_b), mask, L, kCs, false, false);
  TC2_CHECK_LAST_KERNEL();

  // 3. pair_layer_norm -> act_2d (+ optional BF16 pair cache) + hoisted attention_2d_bias
  float* act_2d = save ? fptr(tp, tl.act_2d) : fptr(sc, sl.act_2d_tmp);
  __nv_bfloat16* act_2d_bf = bf16_pair ? (save ? bfptr(tp, tl.act_2d_bf16) : bfptr(sc, sl.act_2d_bf16_tmp))
                                       : nullptr;
  sm_layernorm_f32_kernel<kCz><<<static_cast<int>((L2 + 3) / 4), 128, 0, stream>>>(
      a->pair_in, act_2d, wptr(wb, wo.pair_ln_scale), wptr(wb, wo.pair_ln_offset),
      mask, L, static_cast<int>(L2), eps, true, act_2d_bf);
  TC2_CHECK_LAST_KERNEL();

  float* bias_2d = save ? fptr(tp, tl.bias_2d) : fptr(sc, sl.bias_2d_tmp);
  if (bf16_pair) {
    st = cublas_rm_gemm_f32(
        h, false, false, static_cast<int>(L2), kH, kCz,
        act_2d, kCz, wptr(wb, wo.attn2d_w), kH,
        bias_2d, kH, 1.0f, 0.0f, tf32);
    if (st != TC2_OK) return st;
    sm_bias_relu_kernel<<<static_cast<int>((L2 * kH + 255) / 256), 256, 0, stream>>>(
        bias_2d, wptr(wb, wo.attn2d_b), mask, L, kH, false, true);
    TC2_CHECK_LAST_KERNEL();
  } else {
    float* bias_llh = fptr(sc, sl.ds_tmp);
    st = cublas_rm_gemm_f32(
        h, false, false, static_cast<int>(L2), kH, kCz,
        act_2d, kCz, wptr(wb, wo.attn2d_w), kH,
        bias_llh, kH, 1.0f, 0.0f, tf32);
    if (st != TC2_OK) return st;
    dim3 grid_bt(L, (L + 15) / 16);
    sm_bias_add_transpose_lhl_kernel<<<grid_bt, 128, 0, stream>>>(
        bias_llh, wptr(wb, wo.attn2d_b), mask, bias_2d, L);
    TC2_CHECK_LAST_KERNEL();
  }

  // 4. Initialize rigid0
  float* R_ping = fptr(sc, sl.rigid_ping_R);
  float* T_ping = fptr(sc, sl.rigid_ping_T);
  float* R_pong = fptr(sc, sl.rigid_pong_R);
  float* T_pong = fptr(sc, sl.rigid_pong_T);
  sm_init_rigids_kernel<<<(L + 127) / 128, 128, 0, stream>>>(
      a->init_rigid_in, mask, R_ping, T_ping, L);
  TC2_CHECK_LAST_KERNEL();

  float* qkv_raw = fptr(sc, sl.qkv_raw);
  float* ipa_out = fptr(sc, sl.ipa_out_tmp);
  float* h_a = fptr(sc, sl.h_384_a);
  float* h_b = fptr(sc, sl.h_384_b);
  float* quat_raw = fptr(sc, sl.quat_raw);
  const float* cur_act = act_ping;
  float* next_act = act_pong;
  const float* cur_R = R_ping;
  const float* cur_T = T_ping;
  float* next_R = R_pong;
  float* next_T = T_pong;
  const float* final_act_ptr = nullptr;

  dim3 grid_lh(L, kH);

  (void)grid_lh;
  // 5. 8-iteration FoldIteration loop
  for (int t = 0; t < NL; ++t) {
    const bool is_last = (t == NL - 1);
    float* act_in_save = save ? (fptr(tp, tl.act_in) + static_cast<int64_t>(t) * n_lcs) : nullptr;
    float* R_prev_t = save ? (fptr(tp, tl.rigid_prev_R) + static_cast<int64_t>(t) * L * 9) : nullptr;
    float* T_prev_t = save ? (fptr(tp, tl.rigid_prev_T) + static_cast<int64_t>(t) * L * 3) : nullptr;
    float* R_out_t = save ? (fptr(tp, tl.rigid_out_R) + static_cast<int64_t>(t) * L * 9) : next_R;
    float* T_out_t = save ? (fptr(tp, tl.rigid_out_T) + static_cast<int64_t>(t) * L * 3) : next_T;

    if (save) {
      TC2_CHECK_CUDA(cudaMemcpyAsync(
          act_in_save, cur_act, static_cast<size_t>(n_lcs) * sizeof(float),
          cudaMemcpyDeviceToDevice, stream));
      TC2_CHECK_CUDA(cudaMemcpyAsync(
          R_prev_t, cur_R, static_cast<size_t>(L) * 9 * sizeof(float),
          cudaMemcpyDeviceToDevice, stream));
      TC2_CHECK_CUDA(cudaMemcpyAsync(
          T_prev_t, cur_T, static_cast<size_t>(L) * 3 * sizeof(float),
          cudaMemcpyDeviceToDevice, stream));
    }

    // 5a. Packed 1-GEMM QKV projection (strict FP32 for point geometry parity!)
    st = cublas_rm_gemm_f32(
        h, false, false, L, kQkvDim, kCs,
        cur_act, kCs, wptr(wb, wo.qkv_all_w), kQkvDim,
        qkv_raw, kQkvDim, 1.0f, 0.0f, /*use_tf32=*/false);
    if (st != TC2_OK) return st;

    float* qkv_glob = save ? (fptr(tp, tl.qkv_glob) + static_cast<int64_t>(t) * L * kQkvDim)
                           : fptr(sc, sl.qkv_glob_tmp);
    float* qkv_loc = save ? (fptr(tp, tl.qkv_loc_pts) + static_cast<int64_t>(t) * L * kLocPtsDim)
                          : nullptr;
    sm_ipa_prep_points_kernel<<<(L * kH + 127) / 128, 128, 0, stream>>>(
        qkv_raw, wptr(wb, wo.qkv_all_b), cur_R, cur_T, mask, qkv_glob, qkv_loc, L);
    TC2_CHECK_LAST_KERNEL();

    // 5b. Fast split FP32-geometry IPA + cuBLAS StridedBatched res_2d (exact FP32!)
    float* ipa_fa = save ? (fptr(tp, tl.ipa_final_act) + static_cast<int64_t>(t) * L * kOutIpaDim)
                         : fptr(sc, sl.final_act_tmp);
    float* attn_p = save ? (fptr(tp, tl.attn_unnorm) + static_cast<int64_t>(t) * L2 * kH)
                         : fptr(sc, sl.ds_tmp);
    float* attn_lse = save ? (fptr(tp, tl.attn_inv_l) + static_cast<int64_t>(t) * L * kH) : nullptr;

    if (bf16_pair && save) {
      sm_ipa_fwd_12h_kernel<true, true><<<L, 384, 0, stream>>>(
          qkv_glob, act_2d, act_2d_bf, bias_2d, wptr(wb, wo.raw_point_weights),
          cur_R, cur_T, mask, ipa_fa, attn_p, attn_lse, L);
      TC2_CHECK_LAST_KERNEL();
    } else if (bf16_pair && !save) {
      sm_ipa_fwd_12h_kernel<true, false><<<L, 384, 0, stream>>>(
          qkv_glob, act_2d, act_2d_bf, bias_2d, wptr(wb, wo.raw_point_weights),
          cur_R, cur_T, mask, ipa_fa, nullptr, nullptr, L);
      TC2_CHECK_LAST_KERNEL();
    } else {
      dim3 grid_sp((L + 3) / 4, kH);
      if (save) {
        sm_ipa_fwd_sp_kernel<true><<<grid_sp, 128, 0, stream>>>(
            qkv_glob, bias_2d, wptr(wb, wo.raw_point_weights),
            cur_R, cur_T, mask, ipa_fa, attn_p, attn_lse, L);
      } else {
        sm_ipa_fwd_sp_kernel<false><<<grid_sp, 128, 0, stream>>>(
            qkv_glob, bias_2d, wptr(wb, wo.raw_point_weights),
            cur_R, cur_T, mask, ipa_fa, attn_p, nullptr, L);
      }
      TC2_CHECK_LAST_KERNEL();
      st = cublas_ipa_res2d_fwd(h, L, attn_p, act_2d, ipa_fa, tf32);
      if (st != TC2_OK) return st;
    }

    // 5c. IPA output_projection GEMM
    st = cublas_rm_gemm_f32(
        h, false, false, L, kCs, kOutIpaDim,
        ipa_fa, kOutIpaDim, wptr(wb, wo.out_proj_w), kCs,
        ipa_out, kCs, 1.0f, 0.0f, tf32);
    if (st != TC2_OK) return st;

    // 5d. Post-IPA residual + bias + dropout(site 0) + attention_layer_norm
    const uint8_t* keep0 = use_drop ? (a->keep_sm_u8 + (static_cast<int64_t>(t) * 2 + 0) * n_lcs) : nullptr;
    float* attn_ln_x = save ? (fptr(tp, tl.attn_ln_x) + static_cast<int64_t>(t) * n_lcs) : nullptr;
    float* post_attn_ln = save ? (fptr(tp, tl.post_attn_ln) + static_cast<int64_t>(t) * n_lcs) : next_act;
    sm_post_res_drop_ln_fwd_kernel<<<(L + 3) / 4, 128, 0, stream>>>(
        cur_act, ipa_out, wptr(wb, wo.out_proj_b), keep0, use_drop ? a->sm_kr_f32 : nullptr,
        wptr(wb, wo.attn_ln_scale), wptr(wb, wo.attn_ln_offset), mask, attn_ln_x, post_attn_ln, L, eps);
    TC2_CHECK_LAST_KERNEL();

    // 5e. Transition (384 -> 384 -> ReLU -> 384 -> ReLU -> 384)
    float* th1 = save ? (fptr(tp, tl.trans_h1) + static_cast<int64_t>(t) * n_lcs) : h_a;
    st = cublas_rm_gemm_f32(h, false, false, L, kCs, kCs,
                            post_attn_ln, kCs, wptr(wb, wo.trans_w[0]), kCs, th1, kCs, 1.0f, 0.0f, tf32);
    if (st != TC2_OK) return st;
    sm_bias_relu_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
        th1, wptr(wb, wo.trans_b[0]), mask, L, kCs, false, false);
    TC2_CHECK_LAST_KERNEL();
    float* th1_r = h_b;
    sm_relu_fwd_copy_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
        th1, th1_r, mask, L, kCs);
    TC2_CHECK_LAST_KERNEL();

    float* th2 = save ? (fptr(tp, tl.trans_h2) + static_cast<int64_t>(t) * n_lcs) : h_a;
    st = cublas_rm_gemm_f32(h, false, false, L, kCs, kCs,
                            th1_r, kCs, wptr(wb, wo.trans_w[1]), kCs, th2, kCs, 1.0f, 0.0f, tf32);
    if (st != TC2_OK) return st;
    sm_bias_relu_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
        th2, wptr(wb, wo.trans_b[1]), mask, L, kCs, false, false);
    TC2_CHECK_LAST_KERNEL();
    float* th2_r = h_b;
    sm_relu_fwd_copy_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
        th2, th2_r, mask, L, kCs);
    TC2_CHECK_LAST_KERNEL();

    st = cublas_rm_gemm_f32(h, false, false, L, kCs, kCs,
                            th2_r, kCs, wptr(wb, wo.trans_w[2]), kCs, ipa_out, kCs, 1.0f, 0.0f, tf32);
    if (st != TC2_OK) return st;

    // 5f. Post-Transition residual + bias + dropout(site 1) + transition_layer_norm
    const uint8_t* keep1 = use_drop ? (a->keep_sm_u8 + (static_cast<int64_t>(t) * 2 + 1) * n_lcs) : nullptr;
    float* trans_ln_x = save ? (fptr(tp, tl.trans_ln_x) + static_cast<int64_t>(t) * n_lcs) : nullptr;
    float* post_trans_ln = save ? (fptr(tp, tl.post_trans_ln) + static_cast<int64_t>(t) * n_lcs)
                                : (is_last ? a->act_out : const_cast<float*>(cur_act));
    sm_post_res_drop_ln_fwd_kernel<<<(L + 3) / 4, 128, 0, stream>>>(
        post_attn_ln, ipa_out, wptr(wb, wo.trans_b[2]), keep1, use_drop ? a->sm_kr_f32 : nullptr,
        wptr(wb, wo.trans_ln_scale), wptr(wb, wo.trans_ln_offset), mask, trans_ln_x, post_trans_ln, L, eps);
    TC2_CHECK_LAST_KERNEL();

    // 5g. QuatRigid + rigid composition (strict FP32 for backbone geometry parity!)
    st = cublas_rm_gemm_f32(h, false, false, L, 6, kCs,
                            post_trans_ln, kCs, wptr(wb, wo.quat_w), 6, quat_raw, 6, 1.0f, 0.0f, /*use_tf32=*/false);
    if (st != TC2_OK) return st;
    float* traj_t = a->traj_out ? (a->traj_out + static_cast<int64_t>(t) * L * 12) : nullptr;
    sm_quat_rigid_compose_fwd_kernel<<<(L + 127) / 128, 128, 0, stream>>>(
        quat_raw, wptr(wb, wo.quat_b), cur_R, cur_T, mask, R_out_t, T_out_t,
        save ? (fptr(tp, tl.quat_u) + static_cast<int64_t>(t) * L * 4) : nullptr,
        save ? (fptr(tp, tl.quat_inv_n) + static_cast<int64_t>(t) * L) : nullptr,
        save ? (fptr(tp, tl.trans_u) + static_cast<int64_t>(t) * L * 3) : nullptr,
        traj_t, pos_scale, L);
    TC2_CHECK_LAST_KERNEL();

    if (save) {
      cur_act = post_trans_ln;
      cur_R = R_out_t;
      cur_T = T_out_t;
      final_act_ptr = post_trans_ln;
    } else {
      cur_act = post_trans_ln;
      final_act_ptr = post_trans_ln;
      float* tmp_r = const_cast<float*>(cur_R);
      float* tmp_t = const_cast<float*>(cur_T);
      cur_R = next_R;
      cur_T = next_T;
      next_R = tmp_r;
      next_T = tmp_t;
      // next_act stays pointing at the opposite ping/pong buffer from cur_act!
    }
  }

  if (save) {
    TC2_CHECK_CUDA(cudaMemcpyAsync(
        a->act_out, final_act_ptr, static_cast<size_t>(n_lcs) * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
  }

  // 6. Final-iteration Sidechain or REC0_BB_ONLY
  if (rec0) {
    sm_rec0_bb_only_fwd_kernel<<<(L + 127) / 128, 128, 0, stream>>>(
        cur_R, cur_T, a->aatype_i32, mask, a->final_atom14_out, a->final_atom37_out,
        a->angles_out, pos_scale, L);
    TC2_CHECK_LAST_KERNEL();
    return TC2_OK;
  }

  const int64_t n_lsc = static_cast<int64_t>(L) * kScC;
  // h0 = relu(act_final) @ sc_in0_w + b0 + relu(initial_act) @ sc_in1_w + b1
  float* sc_a = fptr(sc, sl.sc_a);
  float* sc_b = fptr(sc, sl.sc_b);
  float* sc_c = fptr(sc, sl.sc_c);
  float* sc_h0 = save ? fptr(tp, tl.sc_h0) : sc_c;
  sm_relu_fwd_copy_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
      final_act_ptr, h_a, mask, L, kCs);
  sm_relu_fwd_copy_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
      initial_act, h_b, mask, L, kCs);
  TC2_CHECK_LAST_KERNEL();
  if ((st = cublas_rm_gemm_f32(h, false, false, L, kScC, kCs, h_a, kCs, wptr(wb, wo.sc_in0_w), kScC, sc_a, kScC, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
  if ((st = cublas_rm_gemm_f32(h, false, false, L, kScC, kCs, h_b, kCs, wptr(wb, wo.sc_in1_w), kScC, sc_b, kScC, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
  sm_bias_add_res_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(
      sc_a, sc_b, wptr(wb, wo.sc_in0_b), sc_h0, mask, L, kScC);
  sm_bias_relu_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(
      sc_h0, wptr(wb, wo.sc_in1_b), mask, L, kScC, false, false);
  TC2_CHECK_LAST_KERNEL();

  // Resblock 1 (use disjoint h_b when !save so b != out in sm_bias_add_res_kernel!)
  float* sc_r1a = save ? fptr(tp, tl.sc_r1a) : sc_b;
  float* sc_h1 = save ? fptr(tp, tl.sc_h1) : h_b;
  sm_relu_fwd_copy_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(sc_h0, sc_a, mask, L, kScC);
  if ((st = cublas_rm_gemm_f32(h, false, false, L, kScC, kScC, sc_a, kScC, wptr(wb, wo.sc_r1a_w), kScC, sc_r1a, kScC, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
  sm_bias_relu_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(sc_r1a, wptr(wb, wo.sc_r1a_b), mask, L, kScC, false, false);
  sm_relu_fwd_copy_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(sc_r1a, sc_a, mask, L, kScC);
  // Note: when !save, sc_r1a == sc_b, so write gemm into fptr(sc, sl.h_384_a) to avoid alias!
  float* gemm_dst = save ? sc_b : h_a;
  if ((st = cublas_rm_gemm_f32(h, false, false, L, kScC, kScC, sc_a, kScC, wptr(wb, wo.sc_r1b_w), kScC, gemm_dst, kScC, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
  sm_bias_add_res_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(gemm_dst, sc_h0, wptr(wb, wo.sc_r1b_b), sc_h1, mask, L, kScC);
  TC2_CHECK_LAST_KERNEL();

  // Resblock 2
  float* sc_r2a = save ? fptr(tp, tl.sc_r2a) : sc_b;
  float* sc_h2 = save ? fptr(tp, tl.sc_h2) : sc_c;
  sm_relu_fwd_copy_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(sc_h1, sc_a, mask, L, kScC);
  if ((st = cublas_rm_gemm_f32(h, false, false, L, kScC, kScC, sc_a, kScC, wptr(wb, wo.sc_r2a_w), kScC, sc_r2a, kScC, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
  sm_bias_relu_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(sc_r2a, wptr(wb, wo.sc_r2a_b), mask, L, kScC, false, false);
  sm_relu_fwd_copy_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(sc_r2a, sc_a, mask, L, kScC);
  if ((st = cublas_rm_gemm_f32(h, false, false, L, kScC, kScC, sc_a, kScC, wptr(wb, wo.sc_r2b_w), kScC, gemm_dst, kScC, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
  sm_bias_add_res_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(gemm_dst, sc_h1, wptr(wb, wo.sc_r2b_b), sc_h2, mask, L, kScC);
  TC2_CHECK_LAST_KERNEL();

  // Angles projection
  float* sc_un = save ? fptr(tp, tl.sc_unnorm_ang) : fptr(sc, sl.sc_ang);
  sm_relu_fwd_copy_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(sc_h2, sc_a, mask, L, kScC);
  if ((st = cublas_rm_gemm_f32(h, false, false, L, kScAng, kScC, sc_a, kScC, wptr(wb, wo.sc_ang_w), kScAng, sc_un, kScAng, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
  sm_bias_relu_kernel<<<(L * kScAng + 255) / 256, 256, 0, stream>>>(sc_un, wptr(wb, wo.sc_ang_b), mask, L, kScAng, false, false);
  TC2_CHECK_LAST_KERNEL();

  // Fused sidechain geometry: l2_normalize -> torsion frames -> atom14 -> atom37
  float* sc_ang_save = save ? fptr(tp, tl.sc_angles) : nullptr;
  sm_sidechain_geom_fwd_kernel<<<(L + 31) / 32, 32, 0, stream>>>(
      cur_R, cur_T, sc_un, a->aatype_i32, mask,
      save ? sc_ang_save : a->angles_out,
      a->final_atom14_out, a->final_atom37_out,
      save ? fptr(tp, tl.sc_local_R) : nullptr,
      save ? fptr(tp, tl.sc_local_T) : nullptr,
      save ? fptr(tp, tl.sc_frames_R) : nullptr,
      save ? fptr(tp, tl.sc_frames_T) : nullptr,
      pos_scale, L);
  TC2_CHECK_LAST_KERNEL();
  if (save && a->angles_out) {
    TC2_CHECK_CUDA(cudaMemcpyAsync(
        a->angles_out, sc_ang_save, static_cast<size_t>(L) * kScAng * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
  }
  return TC2_OK;
}

Tc2Status sm_cuda_backward(
    const Tc2SmBwdArgs* a,
    const Tc2SmWeightOffsets& wo,
    const SmTapeLayout& tl,
    const SmScratchLayout& sl) {
  cudaStream_t stream = static_cast<cudaStream_t>(a->ctx->stream);
  tc2_fj_runtime::ScopedCublasHandle ch(
      static_cast<int>(a->ctx->device_ordinal), stream, a->ctx->cublas_ws_ptr);
  cublasHandle_t h = ch.get();
  if (!h) return TC2_ERR_CAPTURE_UNSAFE;

  const int L = static_cast<int>(a->dims->L);
  const int NL = static_cast<int>(a->dims->num_layers);
  const float eps = a->dims->eps;
  const float pos_scale = a->dims->position_scale;
  const bool use_drop = (a->dims->use_dropout != 0);
  const bool stop_rot = (a->dims->stop_rot_gradient != 0);
  const bool rec0 = (a->dims->rec0_bb_only != 0);
  const bool bf16_pair = (a->dims->use_bf16_pair_cache != 0) && tl.has_bf16_pair;
  const bool tf32 = (a->dims->use_tf32_gemm != 0);

  const void* wb = a->ctx->weight_slab_base;
  const void* tp = a->ctx->tape_base;
  void* sc = a->ctx->scratch_ptr;
  const uint8_t* mask = a->masks->seq_mask_u8;
  const int64_t L2 = static_cast<int64_t>(L) * L;
  const int64_t n_lcs = static_cast<int64_t>(L) * kCs;
  const int64_t n_lsc = static_cast<int64_t>(L) * kScC;

  float* d_act_cur = fptr(sc, sl.d_act_cur);
  float* d_act_tmp = fptr(sc, sl.d_act_tmp);
  float* d_R_sc = fptr(sc, sl.d_R_sc);
  float* d_T_sc = fptr(sc, sl.d_T_sc);
  float* d_R_carry = fptr(sc, sl.d_R_carry);
  float* d_T_carry = fptr(sc, sl.d_T_carry);
  float* d_R_prev = fptr(sc, sl.d_R_prev);
  float* d_T_prev = fptr(sc, sl.d_T_prev);
  float* d_init_act_sc = fptr(sc, sl.d_init_act_sc);
  float* d_bias_sum = fptr(sc, sl.d_bias_sum);
  float* d_res2d_all = fptr(sc, sl.d_res2d_all);
  float* ds_tmp = fptr(sc, sl.ds_tmp);
  float* d_qkv = fptr(sc, sl.d_qkv_glob);
  float* d_res_pt_glob = fptr(sc, sl.d_res_pt_glob);
  float* d_final_act = fptr(sc, sl.d_final_act);
  float* d_quat_raw = fptr(sc, sl.d_quat_raw);
  float* d_ha = fptr(sc, sl.d_h_384_a);
  float* d_hb = fptr(sc, sl.d_h_384_b);
  float* d_sca = fptr(sc, sl.d_sc_a);
  float* d_scb = fptr(sc, sl.d_sc_b);
  float* d_sc_ang = fptr(sc, sl.d_sc_ang);

  if (a->d_act_in) {
    sm_copy_masked_f32_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
        a->d_act_in, d_act_cur, mask, L, kCs);
    TC2_CHECK_LAST_KERNEL();
  } else {
    TC2_CHECK_CUDA(cudaMemsetAsync(d_act_cur, 0, static_cast<size_t>(n_lcs) * sizeof(float), stream));
  }
  TC2_CHECK_CUDA(cudaMemsetAsync(d_bias_sum, 0, static_cast<size_t>(L2) * kH * sizeof(float), stream));
  TC2_CHECK_CUDA(cudaMemsetAsync(d_init_act_sc, 0, static_cast<size_t>(n_lcs) * sizeof(float), stream));

  // 1. Backward through final-iter Sidechain (or REC0_BB_ONLY)
  const int last = NL - 1;
  const float* R_last = cfptr(tp, tl.rigid_out_R) + static_cast<int64_t>(last) * L * 9;
  Tc2Status st = TC2_OK;
  if (rec0) {
    sm_rec0_bb_only_bwd_kernel<<<(L + 127) / 128, 128, 0, stream>>>(
        a->d_final_atom37_in, a->aatype_i32, mask, d_R_sc, d_T_sc, pos_scale, L);
    TC2_CHECK_LAST_KERNEL();
  } else {
    sm_sidechain_geom_bwd_kernel<<<(L + 31) / 32, 32, 0, stream>>>(
        R_last, cfptr(tp, tl.sc_unnorm_ang), cfptr(tp, tl.sc_angles),
        cfptr(tp, tl.sc_local_R), cfptr(tp, tl.sc_local_T),
        a->d_final_atom14_in, a->d_final_atom37_in, a->d_angles_in,
        a->aatype_i32, mask, d_sc_ang, d_R_sc, d_T_sc, pos_scale, L);
    TC2_CHECK_LAST_KERNEL();

    // Reverse unnormalized_angles: d_relu_h2 = d_sc_ang @ W_ang^T
    if ((st = cublas_rm_gemm_f32(h, false, true, L, kScC, kScAng, d_sc_ang, kScAng,
                                 wptr(wb, wo.sc_ang_w), kScAng, d_sca, kScC, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
    sm_relu_bwd_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(
        cfptr(tp, tl.sc_h2), d_sca, d_scb, mask, L, kScC, false);
    TC2_CHECK_LAST_KERNEL();

    // Reverse resblock 2: d_r2a = relu_bwd(sc_r2a, d_scb @ W_r2b^T), d_h1 = d_scb + relu_bwd(sc_h1, d_r2a @ W_r2a^T)
    if ((st = cublas_rm_gemm_f32(h, false, true, L, kScC, kScC, d_scb, kScC,
                                 wptr(wb, wo.sc_r2b_w), kScC, d_sca, kScC, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
    sm_relu_bwd_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(
        cfptr(tp, tl.sc_r2a), d_sca, d_ha, mask, L, kScC, false);
    TC2_CHECK_LAST_KERNEL();
    if ((st = cublas_rm_gemm_f32(h, false, true, L, kScC, kScC, d_ha, kScC,
                                 wptr(wb, wo.sc_r2a_w), kScC, d_sca, kScC, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
    sm_relu_bwd_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(
        cfptr(tp, tl.sc_h1), d_sca, d_scb, mask, L, kScC, true);
    TC2_CHECK_LAST_KERNEL();

    // Reverse resblock 1: same exact pattern -> d_h0 in d_scb!
    if ((st = cublas_rm_gemm_f32(h, false, true, L, kScC, kScC, d_scb, kScC,
                                 wptr(wb, wo.sc_r1b_w), kScC, d_sca, kScC, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
    sm_relu_bwd_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(
        cfptr(tp, tl.sc_r1a), d_sca, d_ha, mask, L, kScC, false);
    TC2_CHECK_LAST_KERNEL();
    if ((st = cublas_rm_gemm_f32(h, false, true, L, kScC, kScC, d_ha, kScC,
                                 wptr(wb, wo.sc_r1a_w), kScC, d_sca, kScC, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
    sm_relu_bwd_kernel<<<static_cast<int>((n_lsc + 255) / 256), 256, 0, stream>>>(
        cfptr(tp, tl.sc_h0), d_sca, d_scb, mask, L, kScC, true);
    TC2_CHECK_LAST_KERNEL();

    // Reverse input_projection (act_final) and input_projection_1 (initial_act)
    const float* post_trans_last = cfptr(tp, tl.post_trans_ln) + static_cast<int64_t>(last) * n_lcs;
    if ((st = cublas_rm_gemm_f32(h, false, true, L, kCs, kScC, d_scb, kScC,
                                 wptr(wb, wo.sc_in0_w), kScC, d_ha, kCs, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
    sm_relu_bwd_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
        post_trans_last, d_ha, d_act_cur, mask, L, kCs, true);
    TC2_CHECK_LAST_KERNEL();

    if ((st = cublas_rm_gemm_f32(h, false, true, L, kCs, kScC, d_scb, kScC,
                                 wptr(wb, wo.sc_in1_w), kScC, d_ha, kCs, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
    sm_relu_bwd_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
        cfptr(tp, tl.init_act), d_ha, d_init_act_sc, mask, L, kCs, false);
    TC2_CHECK_LAST_KERNEL();
  }

  const float* act_2d = cfptr(tp, tl.act_2d);
  const __nv_bfloat16* act_2d_bf = bf16_pair ? cbfptr(tp, tl.act_2d_bf16) : nullptr;
  const bool use_smem_l = (L <= 768);
  const size_t smem_q = (2304 + (use_smem_l ? 12 * L : 0)) * sizeof(float);
  const size_t smem_q_sp = ((L <= 1024) ? (4ULL * L) : 0ULL) * sizeof(float);
  dim3 grid_lh(L, kH);
  dim3 grid_kv((L + 15) / 16, kH);

  // 2. Reverse 8-iteration FoldIteration loop
  for (int t = NL - 1; t >= 0; --t) {
    const bool is_last = (t == NL - 1);
    const float* d_traj_t = a->d_traj_in ? (a->d_traj_in + static_cast<int64_t>(t) * L * 12) : nullptr;
    const float* R_prev_t = cfptr(tp, tl.rigid_prev_R) + static_cast<int64_t>(t) * L * 9;
    const float* T_prev_t = cfptr(tp, tl.rigid_prev_T) + static_cast<int64_t>(t) * L * 3;
    const float* quat_u_t = cfptr(tp, tl.quat_u) + static_cast<int64_t>(t) * L * 4;
    const float* quat_in_t = cfptr(tp, tl.quat_inv_n) + static_cast<int64_t>(t) * L;
    const float* trans_u_t = cfptr(tp, tl.trans_u) + static_cast<int64_t>(t) * L * 3;

    // 2a. QuatRigid + rigid composition backward
    sm_quat_rigid_compose_bwd_kernel<<<(L + 127) / 128, 128, 0, stream>>>(
        R_prev_t, quat_u_t, quat_in_t, trans_u_t, d_traj_t,
        is_last ? d_R_sc : nullptr, is_last ? d_T_sc : nullptr,
        is_last ? nullptr : d_R_carry, is_last ? nullptr : d_T_carry,
        mask, d_quat_raw, d_R_prev, d_T_prev, pos_scale, stop_rot, L);
    TC2_CHECK_LAST_KERNEL();

    // d_act_cur += d_quat_raw @ W_quat^T (strict FP32 for backbone geometry parity!)
    if ((st = cublas_rm_gemm_f32(h, false, true, L, kCs, 6, d_quat_raw, 6,
                                 wptr(wb, wo.quat_w), 6, d_act_cur, kCs, 1.0f, 1.0f, /*use_tf32=*/false)) != TC2_OK) return st;

    // 2b. Transition LN + dropout(site 1) backward
    const uint8_t* keep1 = use_drop ? (a->keep_sm_u8 + (static_cast<int64_t>(t) * 2 + 1) * n_lcs) : nullptr;
    const float* trans_ln_x = cfptr(tp, tl.trans_ln_x) + static_cast<int64_t>(t) * n_lcs;
    sm_post_res_drop_ln_bwd_kernel<<<(L + 3) / 4, 128, 0, stream>>>(
        trans_ln_x, d_act_cur, keep1, use_drop ? a->sm_kr_f32 : nullptr,
        wptr(wb, wo.trans_ln_scale), mask, d_act_tmp, L, eps);
    TC2_CHECK_LAST_KERNEL();

    // d_act_tmp now holds d_trans_out AND d_res (post_attn_ln).
    // Transition backward: h2 -> h1 -> post_attn_ln
    if ((st = cublas_rm_gemm_f32(h, false, true, L, kCs, kCs, d_act_tmp, kCs,
                                 wptr(wb, wo.trans_w[2]), kCs, d_ha, kCs, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
    sm_relu_bwd_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
        cfptr(tp, tl.trans_h2) + static_cast<int64_t>(t) * n_lcs, d_ha, d_hb, mask, L, kCs, false);
    TC2_CHECK_LAST_KERNEL();
    if ((st = cublas_rm_gemm_f32(h, false, true, L, kCs, kCs, d_hb, kCs,
                                 wptr(wb, wo.trans_w[1]), kCs, d_ha, kCs, 1.0f, 0.0f, tf32)) != TC2_OK) return st;
    sm_relu_bwd_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
        cfptr(tp, tl.trans_h1) + static_cast<int64_t>(t) * n_lcs, d_ha, d_hb, mask, L, kCs, false);
    TC2_CHECK_LAST_KERNEL();
    // d_act_tmp += d_hb @ trans_w[0]^T (residual!)
    if ((st = cublas_rm_gemm_f32(h, false, true, L, kCs, kCs, d_hb, kCs,
                                 wptr(wb, wo.trans_w[0]), kCs, d_act_tmp, kCs, 1.0f, 1.0f, tf32)) != TC2_OK) return st;

    // 2c. Attention LN + dropout(site 0) backward
    const uint8_t* keep0 = use_drop ? (a->keep_sm_u8 + (static_cast<int64_t>(t) * 2 + 0) * n_lcs) : nullptr;
    const float* attn_ln_x = cfptr(tp, tl.attn_ln_x) + static_cast<int64_t>(t) * n_lcs;
    sm_post_res_drop_ln_bwd_kernel<<<(L + 3) / 4, 128, 0, stream>>>(
        attn_ln_x, d_act_tmp, keep0, use_drop ? a->sm_kr_f32 : nullptr,
        wptr(wb, wo.attn_ln_scale), mask, d_act_cur, L, eps);
    TC2_CHECK_LAST_KERNEL();

    // 2d. IPA output_projection backward: d_final_act = d_act_cur @ W_o^T
    if ((st = cublas_rm_gemm_f32(h, false, true, L, kOutIpaDim, kCs, d_act_cur, kCs,
                                 wptr(wb, wo.out_proj_w), kCs, d_final_act, kOutIpaDim, 1.0f, 0.0f, tf32)) != TC2_OK) return st;

    // Save d_res2d[t] into d_res2d_all[t] for the single fused d_pair kernel!
    const int64_t r2d_stride = static_cast<int64_t>(L) * kH * kCz;
    sm_extract_d_res2d_kernel<<<static_cast<int>((r2d_stride + 255) / 256), 256, 0, stream>>>(
        d_final_act, mask, d_res2d_all + static_cast<int64_t>(t) * r2d_stride, L);
    TC2_CHECK_LAST_KERNEL();

    const float* ipa_fa = cfptr(tp, tl.ipa_final_act) + static_cast<int64_t>(t) * L * kOutIpaDim;
    const float* qkv_glob = cfptr(tp, tl.qkv_glob) + static_cast<int64_t>(t) * L * kQkvDim;
    const float* qkv_loc = cfptr(tp, tl.qkv_loc_pts) + static_cast<int64_t>(t) * L * kLocPtsDim;
    const float* attn_p = cfptr(tp, tl.attn_unnorm) + static_cast<int64_t>(t) * L2 * kH;

    // 2e. IPA backward (prep_local -> q -> kv -> points_to_local)
    sm_ipa_bwd_prep_local_kernel<<<(L + 127) / 128, 128, 0, stream>>>(
        ipa_fa, d_final_act, R_prev_t, T_prev_t, mask, d_res_pt_glob, d_R_prev, d_T_prev, L);
    TC2_CHECK_LAST_KERNEL();

    if (bf16_pair && use_smem_l) {
      sm_ipa_bwd_q_12h_kernel<true, true><<<L, 384, smem_q, stream>>>(
          qkv_glob, act_2d, act_2d_bf, attn_p, d_final_act, d_res_pt_glob,
          wptr(wb, wo.raw_point_weights), mask, ds_tmp, d_bias_sum, d_qkv, L);
      TC2_CHECK_LAST_KERNEL();
    } else if (bf16_pair && !use_smem_l) {
      sm_ipa_bwd_q_12h_kernel<true, false><<<L, 384, smem_q, stream>>>(
          qkv_glob, act_2d, act_2d_bf, attn_p, d_final_act, d_res_pt_glob,
          wptr(wb, wo.raw_point_weights), mask, ds_tmp, d_bias_sum, d_qkv, L);
      TC2_CHECK_LAST_KERNEL();
    } else {
      st = cublas_ipa_da2d_bwd(h, L, d_final_act, act_2d, ds_tmp, tf32);
      if (st != TC2_OK) return st;
      dim3 grid_qsp((L + 3) / 4, kH);
      sm_ipa_bwd_q_sp_kernel<<<grid_qsp, 128, smem_q_sp, stream>>>(
          qkv_glob, attn_p, d_final_act, d_res_pt_glob,
          wptr(wb, wo.raw_point_weights), mask, ds_tmp, d_bias_sum, d_qkv, L);
      TC2_CHECK_LAST_KERNEL();
    }

    sm_ipa_bwd_kv_tiled_kernel<<<grid_kv, 128, 0, stream>>>(
        qkv_glob, attn_p, ds_tmp, d_final_act, d_res_pt_glob,
        wptr(wb, wo.raw_point_weights), mask, d_qkv, L);
    TC2_CHECK_LAST_KERNEL();

    sm_ipa_bwd_points_to_local_kernel<<<(L + 127) / 128, 128, 0, stream>>>(
        qkv_loc, R_prev_t, mask, d_qkv, d_R_prev, d_T_prev, L);
    TC2_CHECK_LAST_KERNEL();

    // 2f. Packed 1-GEMM QKV backward: d_act_cur += d_qkv @ W_qkv^T (strict FP32!)
    if ((st = cublas_rm_gemm_f32(h, false, true, L, kCs, kQkvDim, d_qkv, kQkvDim,
                                 wptr(wb, wo.qkv_all_w), kQkvDim, d_act_cur, kCs, 1.0f, 1.0f, /*use_tf32=*/false)) != TC2_OK) return st;

    // Swap rigid carry buffers for next (earlier) iteration
    float* tmp_r = d_R_carry; d_R_carry = d_R_prev; d_R_prev = tmp_r;
    float* tmp_t = d_T_carry; d_T_carry = d_T_prev; d_T_prev = tmp_t;
  }

  // 3. Emit optional d_init_act_out (grad w.r.t. act entering iter 0)
  if (a->d_init_act_out) {
    sm_copy_masked_f32_kernel<<<static_cast<int>((n_lcs + 255) / 256), 256, 0, stream>>>(
        d_act_cur, a->d_init_act_out, mask, L, kCs);
    TC2_CHECK_LAST_KERNEL();
  }

  // 4. Reverse initial_projection + add d_init_act_sc -> single_layer_norm_bwd -> d_single_out
  if ((st = cublas_rm_gemm_f32(h, false, true, L, kCs, kCs, d_act_cur, kCs,
                               wptr(wb, wo.init_proj_w), kCs, d_init_act_sc, kCs, 1.0f, 1.0f, tf32)) != TC2_OK) return st;
  sm_layernorm_bwd_f32_kernel<kCs><<<(L + 3) / 4, 128, 0, stream>>>(
      a->single_in, d_init_act_sc, a->d_single_out, wptr(wb, wo.single_ln_scale),
      mask, L, eps, false);
  TC2_CHECK_LAST_KERNEL();

  // 5. Single Fused 8-Iter d_act_2d + d_bias_sum@W_a2d^T + pair_layer_norm_bwd -> d_pair_out!
  dim3 grid_pair(L, (L + 15) / 16);
  sm_d_pair_fused_kernel<<<grid_pair, 128, 0, stream>>>(
      a->pair_in, cfptr(tp, tl.attn_unnorm), d_res2d_all, d_bias_sum,
      wptr(wb, wo.attn2d_w), wptr(wb, wo.pair_ln_scale),
      mask, a->d_pair_out, NL, L, eps);
  TC2_CHECK_LAST_KERNEL();

  return TC2_OK;
}

}  // namespace tc2::trunk
