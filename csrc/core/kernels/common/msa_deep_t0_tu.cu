// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Phase 2A Deep-MSA T0 forward sublayer launchers (S in [9, 512], C_m=256, C_z=128, L <= 2048).
// Uses existing 48-block BF16 weight slab layouts (OpmSublayerLayout, MsaRowSublayerLayout,
// MsaColSublayerLayout, MsaTransSublayerLayout), capture-safe ScopedCublasHandle, and
// zero raw CUDA allocations.

#include "msa_deep_t0.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../../abi/tc2_trunk_abi.h"
#include "../../core/tc2_weight_layout.hpp"
#include "../../engine/deep_msa_fwd.hpp"
#include "../../core/afm_cuda_runtime.cuh"

namespace tc2::trunk {
namespace {

using namespace tc2::trunk::deep_msa;

inline cublasStatus_t deep_cublas_rm_gemm_bf16(
    cublasHandle_t h, bool trans_a, bool trans_b,
    int M, int N, int K,
    const __nv_bfloat16* A, int lda_rm,
    const __nv_bfloat16* B, int ldb_rm,
    void* C, cudaDataType_t c_type, int ldc_rm,
    float beta = 0.0f) {
  const float alpha = 1.0f;
  const cublasOperation_t op1 = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op2 = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  return cublasGemmEx(
      h, op1, op2, N, M, K,
      &alpha,
      B, CUDA_R_16BF, ldb_rm,
      A, CUDA_R_16BF, lda_rm,
      &beta,
      C, c_type, ldc_rm,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

inline cublasStatus_t deep_cublas_rm_strided_gemm_bf16(
    cublasHandle_t h, bool trans_a, bool trans_b,
    int M, int N, int K,
    const __nv_bfloat16* A, int lda_rm, int64_t stride_a,
    const __nv_bfloat16* B, int ldb_rm, int64_t stride_b,
    __nv_bfloat16* C, int ldc_rm, int64_t stride_c,
    int batch_count, float beta = 0.0f) {
  const float alpha = 1.0f;
  const cublasOperation_t op1 = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op2 = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  return cublasGemmStridedBatchedEx(
      h, op1, op2, N, M, K,
      &alpha,
      B, CUDA_R_16BF, ldb_rm, stride_b,
      A, CUDA_R_16BF, lda_rm, stride_a,
      &beta,
      C, CUDA_R_16BF, ldc_rm, stride_c,
      batch_count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

inline unsigned div_up_u64(uint64_t n, uint64_t d) noexcept {
  return static_cast<unsigned>((n + d - 1ULL) / d);
}

}  // namespace

Tc2Status deep_msa_precompute_opm_inv_norm(
    cudaStream_t stream,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    float* inv_norm_out,
    int S, int L) {
  if (!inv_norm_out || S < 1 || L < 1) return TC2_ERR_INVALID_ARG;
  dim3 grid(static_cast<unsigned>((L + 15) / 16), static_cast<unsigned>((L + 15) / 16));
  dim3 block(16u, 16u);
  deep_opm_inv_norm_kernel<<<grid, block, 0, stream>>>(seq_mask, msa_mask, inv_norm_out, S, L);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status deep_msa_opm_fwd(
    const Tc2ExecContext& ctx,
    const DeepMsaT0Layout& lay,
    const Tc2SublayerWeightDesc& w_desc,
    const __nv_bfloat16* m_in,
    const __nv_bfloat16* z_in,
    __nv_bfloat16* z_out,
    const float* inv_norm,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    void* union_ptr,
    float eps,
    bool use_v2) {
  if (w_desc.layout_kind != TC2_WLAYOUT_OPM_BF16 || w_desc.bytes < OpmSublayerLayout::kTotalBytes) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* wb = static_cast<const uint8_t*>(ctx.weight_slab_base) + w_desc.offset;
  const float* ln_s = reinterpret_cast<const float*>(wb + OpmSublayerLayout::kLn);
  const float* ln_o = ln_s + kCm;
  const __nv_bfloat16* w_l = reinterpret_cast<const __nv_bfloat16*>(wb + OpmSublayerLayout::kLeftW);
  const __nv_bfloat16* w_r = reinterpret_cast<const __nv_bfloat16*>(wb + OpmSublayerLayout::kRightW);
  const float* b_l = reinterpret_cast<const float*>(wb + OpmSublayerLayout::kLeftRightB);
  const float* b_r = b_l + kCo;
  const __nv_bfloat16* w_out = reinterpret_cast<const __nv_bfloat16*>(wb + OpmSublayerLayout::kOutW);
  const float* b_out = reinterpret_cast<const float*>(wb + OpmSublayerLayout::kOutB);

  uint8_t* u = static_cast<uint8_t*>(union_ptr);
  __nv_bfloat16* L_buf = reinterpret_cast<__nv_bfloat16*>(u);
  __nv_bfloat16* R_buf = reinterpret_cast<__nv_bfloat16*>(u + lay.opm_l_bytes);
  cudaStream_t stream = static_cast<cudaStream_t>(ctx.stream);

  const int L = static_cast<int>(lay.L);
  const int S = static_cast<int>(lay.S);
  const int N16 = static_cast<int>(lay.N16);

  if (use_v2) {
    // V2 Fused OPM: 2 launches/block, zero cuBLAS, zero O_raw/O_flat/mn_tmp/l_tmp/r_tmp in HBM/L2!
    dim3 g0(static_cast<unsigned>((N16 + 31) / 32), static_cast<unsigned>(L));
    deep_opm_fused_ln_proj_pack_kernel<<<g0, 128, 0, stream>>>(
        m_in, ln_s, ln_o, w_l, w_r, b_l, b_r, L_buf, R_buf, seq_mask, msa_mask, S, N16, L, eps);
    const unsigned n_it = static_cast<unsigned>((L + 7) >> 3);
    const unsigned n_jt = static_cast<unsigned>((L + 7) >> 3);
    deep_opm_fused_dual_mma_kernel<<<n_it * n_jt, 256, 0, stream>>>(
        L_buf, R_buf, w_out, b_out, inv_norm, z_in, z_out, seq_mask, L, N16, true);
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }

  uint8_t* tile_base = u + lay.opm_l_bytes + lay.opm_r_bytes;

  // Step 0 temporary slices reuse tile_base (dead before the (i0, j0) loop).
  __nv_bfloat16* mn_tmp = reinterpret_cast<__nv_bfloat16*>(tile_base);
  __nv_bfloat16* l_tmp = reinterpret_cast<__nv_bfloat16*>(tile_base + lay.opm_mn_tmp_bytes);
  __nv_bfloat16* r_tmp = reinterpret_cast<__nv_bfloat16*>(tile_base + lay.opm_mn_tmp_bytes + lay.opm_lr_tmp_bytes);

  if (ctx.cublas_ws_ptr != nullptr && ctx.cublas_ws_bytes < afm::cuda::kCublasWsBytes) {
    return TC2_ERR_INVALID_ARG;
  }
  afm::cuda::ScopedCublasHandle ch(static_cast<int>(ctx.device_ordinal), stream, ctx.cublas_ws_ptr);
  cublasHandle_t cub = ch.get();
  if (!cub) return TC2_ERR_CAPTURE_UNSAFE;

  const int R_opm = static_cast<int>(lay.R_opm);
  const int I_tile = static_cast<int>(lay.I_tile);
  const int J_tile = static_cast<int>(lay.J_tile);

  // Zero pad slots [S, N16) once per OPM call (no cudaMemsetAsync).
  if (N16 > S) {
    const uint64_t pad_total = static_cast<uint64_t>(N16 - S) * L * kCo;
    deep_opm_zero_pad_kernel<<<div_up_u64(pad_total, 256ULL), 256, 0, stream>>>(
        L_buf, R_buf, S, N16, L);
  }

  for (int s0 = 0; s0 < S; s0 += R_opm) {
    const int R_cur = (S - s0 < R_opm) ? (S - s0) : R_opm;
    const int M_c = R_cur * L;
    const int64_t row_off = static_cast<int64_t>(s0) * L;
    deep_ln_256_bf16_kernel<false, false><<<static_cast<unsigned>((M_c + 3) / 4), 128, 0, stream>>>(
        m_in + row_off * kCm, mn_tmp, ln_s, ln_o, seq_mask, nullptr, L, row_off, M_c, eps);
    if (deep_cublas_rm_gemm_bf16(
            cub, false, false, M_c, kCo, kCm,
            mn_tmp, kCm, w_l, kCo, l_tmp, CUDA_R_16BF, kCo, 0.0f) != CUBLAS_STATUS_SUCCESS ||
        deep_cublas_rm_gemm_bf16(
            cub, false, false, M_c, kCo, kCm,
            mn_tmp, kCm, w_r, kCo, r_tmp, CUDA_R_16BF, kCo, 0.0f) != CUBLAS_STATUS_SUCCESS) {
      return TC2_ERR_CUDA;
    }
    const uint64_t total_lr = static_cast<uint64_t>(M_c) * kCo;
    deep_opm_pack_lr_kernel<<<div_up_u64(total_lr, 256ULL), 256, 0, stream>>>(
        l_tmp, r_tmp, b_l, b_r, L_buf, R_buf, seq_mask, msa_mask, s0, R_cur, S, N16, L);
  }

  // Step 1: 2D-tiled outer contraction [I*32, N16] @ [N16, J*32] -> FP32 -> BF16 -> [I*J, 1024] @ [1024, 128] -> FP32.
  float* O_raw = reinterpret_cast<float*>(tile_base);
  __nv_bfloat16* O_flat = reinterpret_cast<__nv_bfloat16*>(tile_base + lay.opm_o_raw_bytes);

  for (int i0 = 0; i0 < L; i0 += I_tile) {
    const int I_cur = (L - i0 < I_tile) ? (L - i0) : I_tile;
    const __nv_bfloat16* A = L_buf + static_cast<int64_t>(i0) * kCo * N16;
    for (int j0 = 0; j0 < L; j0 += J_tile) {
      const int J_cur = (L - j0 < J_tile) ? (L - j0) : J_tile;
      const __nv_bfloat16* B = R_buf + static_cast<int64_t>(j0) * kCo;
      if (deep_cublas_rm_gemm_bf16(
              cub, false, false, I_cur * kCo, J_cur * kCo, N16,
              A, N16, B, L * kCo, O_raw, CUDA_R_32F, J_cur * kCo, 0.0f) != CUBLAS_STATUS_SUCCESS) {
        return TC2_ERR_CUDA;
      }
      const uint64_t n_rows_re = static_cast<uint64_t>(I_cur) * J_cur * kCo;
      deep_opm_reorder_f32_to_bf16_kernel<<<div_up_u64(n_rows_re, 4ULL), 128, 0, stream>>>(
          O_raw, O_flat, seq_mask, i0, j0, I_cur, J_cur);

      // O_raw is dead after reorder; safely reuse its front for dz_tile[I_cur*J_cur, 128] FP32!
      float* dz_tile = O_raw;
      if (deep_cublas_rm_gemm_bf16(
              cub, false, false, I_cur * J_cur, kCz, kHidden,
              O_flat, kHidden, w_out, kCz, dz_tile, CUDA_R_32F, kCz, 0.0f) != CUBLAS_STATUS_SUCCESS) {
        return TC2_ERR_CUDA;
      }
      const uint64_t total_z = static_cast<uint64_t>(I_cur) * J_cur * kCz;
      deep_opm_epilogue_kernel<<<div_up_u64(total_z, 256ULL), 256, 0, stream>>>(
          dz_tile, b_out, inv_norm, z_in, z_out, seq_mask, i0, j0, I_cur, J_cur, L, true);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status deep_msa_row_fwd(
    const Tc2ExecContext& ctx,
    const DeepMsaT0Layout& lay,
    const Tc2SublayerWeightDesc& w_desc,
    __nv_bfloat16* m_work,
    const __nv_bfloat16* z_cur,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    void* union_ptr,
    float eps,
    bool use_v2) {
  if (w_desc.layout_kind != TC2_WLAYOUT_MSA_ROW_BF16 || w_desc.bytes < MsaRowSublayerLayout::kTotalBytes) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* wb = static_cast<const uint8_t*>(ctx.weight_slab_base) + w_desc.offset;
  const float* ln_m_s = reinterpret_cast<const float*>(wb + MsaRowSublayerLayout::kLnM);
  const float* ln_m_o = ln_m_s + kCm;
  const float* ln_z_s = reinterpret_cast<const float*>(wb + MsaRowSublayerLayout::kLnZ);
  const float* ln_z_o = ln_z_s + kCz;
  const __nv_bfloat16* w_q = reinterpret_cast<const __nv_bfloat16*>(wb + MsaRowSublayerLayout::kQkvg);
  const __nv_bfloat16* w_f2d = reinterpret_cast<const __nv_bfloat16*>(wb + MsaRowSublayerLayout::kFeat2d);
  const float* gb = reinterpret_cast<const float*>(wb + MsaRowSublayerLayout::kGb);
  const __nv_bfloat16* w_o = reinterpret_cast<const __nv_bfloat16*>(wb + MsaRowSublayerLayout::kWo);
  const float* b_o = reinterpret_cast<const float*>(wb + MsaRowSublayerLayout::kBo);

  uint8_t* u = static_cast<uint8_t*>(union_ptr);
  __nv_bfloat16* pair_bias = reinterpret_cast<__nv_bfloat16*>(u);
  __nv_bfloat16* mn_chunk = reinterpret_cast<__nv_bfloat16*>(u + lay.pair_bias_bytes);
  __nv_bfloat16* qkvg = reinterpret_cast<__nv_bfloat16*>(u + lay.pair_bias_bytes + lay.row_act_bytes);
  __nv_bfloat16* o_chunk = reinterpret_cast<__nv_bfloat16*>(u + lay.pair_bias_bytes + 5ULL * lay.row_act_bytes);

  cudaStream_t stream = static_cast<cudaStream_t>(ctx.stream);
  const int L = static_cast<int>(lay.L);
  const int L8 = static_cast<int>(lay.L8);
  const int S = static_cast<int>(lay.S);
  const int R = static_cast<int>(lay.R);

  // Materialize shared pair_bias[8, L, L8] BF16 ONCE per block.
  dim3 pb_grid(static_cast<unsigned>((L8 + 3) / 4), static_cast<unsigned>(L));
  deep_pair_ln_proj_pb_kernel<<<pb_grid, 128, 0, stream>>>(
      z_cur, ln_z_s, ln_z_o, w_f2d, pair_bias, seq_mask, L, L8, eps);

  if (ctx.cublas_ws_ptr != nullptr && ctx.cublas_ws_bytes < afm::cuda::kCublasWsBytes) {
    return TC2_ERR_INVALID_ARG;
  }
  afm::cuda::ScopedCublasHandle ch(static_cast<int>(ctx.device_ordinal), stream, ctx.cublas_ws_ptr);
  cublasHandle_t cub = ch.get();
  if (!cub) return TC2_ERR_CAPTURE_UNSAFE;

  for (int s0 = 0; s0 < S; s0 += R) {
    const int R_cur = (S - s0 < R) ? (S - s0) : R;
    const int M_c = R_cur * L;
    const int64_t row_off = static_cast<int64_t>(s0) * L;
    const int64_t me = static_cast<int64_t>(M_c) * kCm;
    __nv_bfloat16* m_slice = m_work + row_off * kCm;

    deep_ln_256_bf16_kernel<true, true><<<static_cast<unsigned>((M_c + 3) / 4), 128, 0, stream>>>(
        m_slice, mn_chunk, ln_m_s, ln_m_o, seq_mask, msa_mask, L, row_off, M_c, eps);

    if (deep_cublas_rm_strided_gemm_bf16(
            cub, false, false, M_c, kCm, kCm,
            mn_chunk, kCm, 0, w_q, kCm, static_cast<int64_t>(kCm) * kCm,
            qkvg, kCm, me, 4, 0.0f) != CUBLAS_STATUS_SUCCESS) {
      return TC2_ERR_CUDA;
    }

    if (use_v2) {
      dim3 ga(static_cast<unsigned>((R_cur + 3) / 4),
              static_cast<unsigned>((L + 15) / 16),
              static_cast<unsigned>(kHeads));
      deep_msa_row_attn_gate_fwd_v2_kernel<<<ga, 128, 0, stream>>>(
          qkvg, qkvg + me, qkvg + 2LL * me, qkvg + 3LL * me,
          gb, pair_bias, o_chunk, seq_mask, msa_mask, s0, R_cur, L, L8);
    } else {
      dim3 ga(static_cast<unsigned>(R_cur),
              static_cast<unsigned>((L + 31) / 32),
              static_cast<unsigned>(kHeads));
      deep_msa_row_attn_gate_fwd_kernel<<<ga, 64, 0, stream>>>(
          qkvg, qkvg + me, qkvg + 2LL * me, qkvg + 3LL * me,
          gb, pair_bias, o_chunk, seq_mask, msa_mask, s0, L, L8);
    }

    // mn_chunk is dead after QKVG GEMMs; safely reuse for op_chunk!
    __nv_bfloat16* op_chunk = mn_chunk;
    if (deep_cublas_rm_gemm_bf16(
            cub, false, false, M_c, kCm, kCm,
            o_chunk, kCm, w_o, kCm, op_chunk, CUDA_R_16BF, kCm, 0.0f) != CUBLAS_STATUS_SUCCESS) {
      return TC2_ERR_CUDA;
    }

    if (use_v2) {
      deep_msa_add_bias_res_inplace_v2_kernel<true><<<static_cast<unsigned>((M_c + 3) / 4), 128, 0, stream>>>(
          m_slice, op_chunk, b_o, seq_mask, msa_mask, L, row_off, M_c);
    } else {
      deep_msa_add_bias_res_inplace_kernel<true><<<div_up_u64(static_cast<uint64_t>(me), 256ULL), 256, 0, stream>>>(
          m_slice, op_chunk, b_o, seq_mask, msa_mask, L, row_off, M_c);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status deep_msa_col_fwd(
    const Tc2ExecContext& ctx,
    const DeepMsaT0Layout& lay,
    const Tc2SublayerWeightDesc& w_desc,
    __nv_bfloat16* m_work,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    void* union_ptr,
    float eps,
    bool use_v2) {
  if (w_desc.layout_kind != TC2_WLAYOUT_MSA_COL_BF16 || w_desc.bytes < MsaColSublayerLayout::kTotalBytes) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* wb = static_cast<const uint8_t*>(ctx.weight_slab_base) + w_desc.offset;
  const float* ln_m_s = reinterpret_cast<const float*>(wb + MsaColSublayerLayout::kLnM);
  const float* ln_m_o = ln_m_s + kCm;
  const __nv_bfloat16* w_q = reinterpret_cast<const __nv_bfloat16*>(wb + MsaColSublayerLayout::kQkvg);
  const float* gb = reinterpret_cast<const float*>(wb + MsaColSublayerLayout::kGb);
  const __nv_bfloat16* w_o = reinterpret_cast<const __nv_bfloat16*>(wb + MsaColSublayerLayout::kWo);
  const float* b_o = reinterpret_cast<const float*>(wb + MsaColSublayerLayout::kBo);

  uint8_t* u = static_cast<uint8_t*>(union_ptr);
  __nv_bfloat16* xn_T = reinterpret_cast<__nv_bfloat16*>(u);
  __nv_bfloat16* qkvg_T = reinterpret_cast<__nv_bfloat16*>(u + lay.col_act_bytes);
  __nv_bfloat16* o_T = reinterpret_cast<__nv_bfloat16*>(u + 5ULL * lay.col_act_bytes);

  cudaStream_t stream = static_cast<cudaStream_t>(ctx.stream);
  if (ctx.cublas_ws_ptr != nullptr && ctx.cublas_ws_bytes < afm::cuda::kCublasWsBytes) {
    return TC2_ERR_INVALID_ARG;
  }
  afm::cuda::ScopedCublasHandle ch(static_cast<int>(ctx.device_ordinal), stream, ctx.cublas_ws_ptr);
  cublasHandle_t cub = ch.get();
  if (!cub) return TC2_ERR_CAPTURE_UNSAFE;

  const int L = static_cast<int>(lay.L);
  const int S = static_cast<int>(lay.S);
  const int U = static_cast<int>(lay.U);

  for (int l0 = 0; l0 < L; l0 += U) {
    const int U_cur = (L - l0 < U) ? (L - l0) : U;
    const int M_u = U_cur * S;
    const int64_t me = static_cast<int64_t>(M_u) * kCm;

    if (use_v2) {
      dim3 g_tr(static_cast<unsigned>((U_cur + 3) / 4), static_cast<unsigned>(S));
      deep_msacol_ln_transpose_in_v2_kernel<<<g_tr, 128, 0, stream>>>(
          m_work, xn_T, ln_m_s, ln_m_o, seq_mask, msa_mask, l0, U_cur, S, L, eps);
    } else {
      deep_msacol_ln_transpose_in_kernel<<<static_cast<unsigned>((M_u + 3) / 4), 128, 0, stream>>>(
          m_work, xn_T, ln_m_s, ln_m_o, seq_mask, msa_mask, l0, U_cur, S, L, eps);
    }

    if (deep_cublas_rm_strided_gemm_bf16(
            cub, false, false, M_u, kCm, kCm,
            xn_T, kCm, 0, w_q, kCm, static_cast<int64_t>(kCm) * kCm,
            qkvg_T, kCm, me, 4, 0.0f) != CUBLAS_STATUS_SUCCESS) {
      return TC2_ERR_CUDA;
    }

    if (use_v2) {
      dim3 ga(static_cast<unsigned>((S + 63) / 64), static_cast<unsigned>(U_cur * kHeads));
      deep_msa_col_attn_gate_fwd_v2_kernel<<<ga, 128, 0, stream>>>(
          qkvg_T, qkvg_T + me, qkvg_T + 2LL * me, qkvg_T + 3LL * me,
          gb, o_T, seq_mask, msa_mask, l0, S, L);
    } else {
      dim3 ga(static_cast<unsigned>((S + 31) / 32), static_cast<unsigned>(U_cur * kHeads));
      deep_msa_col_attn_gate_fwd_kernel<<<ga, 64, 0, stream>>>(
          qkvg_T, qkvg_T + me, qkvg_T + 2LL * me, qkvg_T + 3LL * me,
          gb, o_T, seq_mask, msa_mask, l0, S, L);
    }

    // xn_T is dead after QKVG GEMMs; safely reuse for op_T!
    __nv_bfloat16* op_T = xn_T;
    if (deep_cublas_rm_gemm_bf16(
            cub, false, false, M_u, kCm, kCm,
            o_T, kCm, w_o, kCm, op_T, CUDA_R_16BF, kCm, 0.0f) != CUBLAS_STATUS_SUCCESS) {
      return TC2_ERR_CUDA;
    }

    if (use_v2) {
      dim3 g_out(static_cast<unsigned>((U_cur + 3) / 4), static_cast<unsigned>(S));
      deep_msacol_bias_res_transpose_out_v2_kernel<<<g_out, 128, 0, stream>>>(
          op_T, b_o, m_work, seq_mask, msa_mask, l0, U_cur, S, L);
    } else {
      deep_msacol_bias_res_transpose_out_kernel<<<div_up_u64(static_cast<uint64_t>(me), 256ULL), 256, 0, stream>>>(
          op_T, b_o, m_work, seq_mask, msa_mask, l0, U_cur, S, L);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status deep_msa_trans_fwd(
    const Tc2ExecContext& ctx,
    const DeepMsaT0Layout& lay,
    const Tc2SublayerWeightDesc& w_desc,
    __nv_bfloat16* m_work,
    const uint8_t* seq_mask,
    void* union_ptr,
    float eps,
    bool use_v2) {
  if (w_desc.layout_kind != TC2_WLAYOUT_MSA_TRANS_BF16 || w_desc.bytes < MsaTransSublayerLayout::kTotalBytes) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* wb = static_cast<const uint8_t*>(ctx.weight_slab_base) + w_desc.offset;
  const float* ln_s = reinterpret_cast<const float*>(wb + MsaTransSublayerLayout::kLnM);
  const float* ln_o = ln_s + kCm;
  const __nv_bfloat16* w1 = reinterpret_cast<const __nv_bfloat16*>(wb + MsaTransSublayerLayout::kW1);
  const float* b1 = reinterpret_cast<const float*>(wb + MsaTransSublayerLayout::kB1);
  const __nv_bfloat16* w2 = reinterpret_cast<const __nv_bfloat16*>(wb + MsaTransSublayerLayout::kW2);
  const float* b2 = reinterpret_cast<const float*>(wb + MsaTransSublayerLayout::kB2);

  cudaStream_t stream = static_cast<cudaStream_t>(ctx.stream);
  const int L = static_cast<int>(lay.L);
  const int64_t total_rows = static_cast<int64_t>(lay.S) * lay.L;

  if (use_v2) {
    // V2 Fused MSATrans: 1 launch/block, zero cuBLAS, zero H=1024 HBM buffer!
    deep_msa_trans_fused_mma_kernel<<<div_up_u64(static_cast<uint64_t>(total_rows), 32ULL), 256, 0, stream>>>(
        m_work, ln_s, ln_o, w1, b1, w2, b2, seq_mask, total_rows, L, eps);
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }

  uint8_t* u = static_cast<uint8_t*>(union_ptr);
  __nv_bfloat16* mn_t = reinterpret_cast<__nv_bfloat16*>(u);
  __nv_bfloat16* h_t = reinterpret_cast<__nv_bfloat16*>(u + lay.trans_act_bytes);

  if (ctx.cublas_ws_ptr != nullptr && ctx.cublas_ws_bytes < afm::cuda::kCublasWsBytes) {
    return TC2_ERR_INVALID_ARG;
  }
  afm::cuda::ScopedCublasHandle ch(static_cast<int>(ctx.device_ordinal), stream, ctx.cublas_ws_ptr);
  cublasHandle_t cub = ch.get();
  if (!cub) return TC2_ERR_CAPTURE_UNSAFE;

  const int64_t T_tok = static_cast<int64_t>(lay.T_tok);

  for (int64_t t0 = 0; t0 < total_rows; t0 += T_tok) {
    const int T_cur = static_cast<int>((total_rows - t0 < T_tok) ? (total_rows - t0) : T_tok);
    __nv_bfloat16* m_slice = m_work + t0 * kCm;

    deep_ln_256_bf16_kernel<false, false><<<static_cast<unsigned>((T_cur + 3) / 4), 128, 0, stream>>>(
        m_slice, mn_t, ln_s, ln_o, seq_mask, nullptr, L, t0, T_cur, eps);

    if (deep_cublas_rm_gemm_bf16(
            cub, false, false, T_cur, kHidden, kCm,
            mn_t, kCm, w1, kHidden, h_t, CUDA_R_16BF, kHidden, 0.0f) != CUBLAS_STATUS_SUCCESS) {
      return TC2_ERR_CUDA;
    }

    const uint64_t he = static_cast<uint64_t>(T_cur) * kHidden;
    deep_msa_trans_bias_relu_kernel<<<div_up_u64(he, 256ULL), 256, 0, stream>>>(
        h_t, b1, seq_mask, L, t0, T_cur);

    // mn_t is dead after W1 GEMM; safely reuse for op_t!
    __nv_bfloat16* op_t = mn_t;
    if (deep_cublas_rm_gemm_bf16(
            cub, false, false, T_cur, kCm, kHidden,
            h_t, kHidden, w2, kCm, op_t, CUDA_R_16BF, kCm, 0.0f) != CUBLAS_STATUS_SUCCESS) {
      return TC2_ERR_CUDA;
    }

    const uint64_t me = static_cast<uint64_t>(T_cur) * kCm;
    deep_msa_add_bias_res_inplace_kernel<false><<<div_up_u64(me, 256ULL), 256, 0, stream>>>(
        m_slice, op_t, b2, seq_mask, nullptr, L, t0, T_cur);
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

}  // namespace tc2::trunk
