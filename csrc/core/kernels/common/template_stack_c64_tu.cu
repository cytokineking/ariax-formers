// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Translation unit for native C=64 TemplatePairStack + empty-Extra-MSA helpers.
// Compiles cleanly with -std=c++17 on sm_80, sm_86, sm_89, sm_90a, and sm_120a.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <type_traits>

#include "../../engine/aux_evo_engine.hpp"
#include "tc2_fj_capture_safe.cuh"
#include "template_stack_c64.cuh"

#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
namespace tc2_tmpl64_sm90_pt {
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
#endif

namespace {

using namespace tc2_tmpl64;

constexpr int kBm = 64;
constexpr int kTmK1Smem = (kBm * 8 + 64 * 8 + 64 * 8) * static_cast<int>(sizeof(uint4));        // 24 KiB
constexpr int kTmK3Smem = (kBm * 8 + kBm * 8 + 64 * 8 + 64 * 8) * static_cast<int>(sizeof(uint4)); // 32 KiB
constexpr int kTmBwdBSmem = (kBm * 8 * 3 + 64 * 8 * 2) * static_cast<int>(sizeof(uint4));         // 40 KiB
constexpr int kTaF1Smem = (kBm * 8 + 64 * 8) * static_cast<int>(sizeof(uint4));                 // 16 KiB
constexpr int kTaFwdSmem = (64 * 2 + 32 * 2 + 32 * 2 + 64 * 4) * static_cast<int>(sizeof(uint4));  // 8 KiB
constexpr int kTaDqSmem = (64 * 2 + 64 * 2 + 32 * 2 + 32 * 2 + 64 * 4) * static_cast<int>(sizeof(uint4)); // 10 KiB
constexpr int kTaDkvSmem = (64 * 2 + 64 * 2 + 32 * 2 + 32 * 2 + 32 * 8) * static_cast<int>(sizeof(uint4)); // 10 KiB
constexpr int kPt64Smem = (kBm * 8 + 64 * 16 + 128 * 8) * static_cast<int>(sizeof(uint4));      // 40 KiB
constexpr int kTmK3V2Smem = (64 * 8 * 4) * static_cast<int>(sizeof(uint4));                     // 32 KiB
constexpr int kTmBwdAV2Smem = (64 * 8 * 4) * static_cast<int>(sizeof(uint4));                   // 32 KiB
constexpr int kTmBwdBV2Smem = (64 * 8 * 5) * static_cast<int>(sizeof(uint4));                   // 40 KiB
constexpr int kTaF3V2Smem = (64 * 8 * 3) * static_cast<int>(sizeof(uint4));                     // 24 KiB
constexpr int kTaDq4hSmem = (2 * 32 * 8 * 4 + 4 * 32 * 4) * static_cast<int>(sizeof(uint4));    // 40 KiB
constexpr int kTaB1V2Smem = (64 * 8 * 4) * static_cast<int>(sizeof(uint4));                     // 32 KiB
constexpr int kPt64V2Smem = (64 * 8 + 64 * 16 + 128 * 8) * static_cast<int>(sizeof(uint4));     // 40 KiB
constexpr int kTaFwd4hV3Smem = (64 * 8 + 2 * 32 * 8 + 2 * 32 * 8 + 4 * 64 * 4) * static_cast<int>(sizeof(uint4)); // 40 KiB
constexpr int kTaFusedBwd4hSmem = (32 * 8 * 4 + 4 * 32 * 4 + 8 * 16 * 2) * static_cast<int>(sizeof(uint4));      // 28 KiB
constexpr int kTmK1V3Smem = (64 * 8 * 5) * static_cast<int>(sizeof(uint4));                                       // 40 KiB
constexpr int kTaF1V3Smem = (64 * 8 * 5) * static_cast<int>(sizeof(uint4));                                       // 40 KiB
constexpr int kTaDkv4hV3Smem = (2 * 32 * 8 * 2 + 2 * 4 * 32 * 4) * static_cast<int>(sizeof(uint4));                // 32 KiB
constexpr int kTaDq4hV3Smem = (64 * 8 * 2 + 32 * 8 * 2 + 4 * 64 * 4) * static_cast<int>(sizeof(uint4));            // 40 KiB
constexpr int kTaFwdBq32V4Smem = (32 * 8 + 2 * 32 * 8 + 2 * 32 * 8 + 4 * 32 * 4) * static_cast<int>(sizeof(uint4)); // 28 KiB
constexpr int kTaDkv4hV4Smem = (32 * 8 * 2 + 4 * 32 * 4) * static_cast<int>(sizeof(uint4));                         // 16 KiB

static inline bool tmpl_w12_opt_enabled() noexcept {
  static int cached = -1;
  int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
  if (v < 0) {
    const char* env = getenv("TC2_TRUNK_TMPL_W12_OPT");
    v = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
  }
  return v != 0;
}

static inline bool is_sm90_dev(int dev) noexcept {
#if defined(TC2_ARCH_ID)
  (void)dev;
  return (TC2_ARCH_ID == 90);
#else
  static int cached[64] = {};
  if (dev >= 0 && dev < 64) {
    const int c = __atomic_load_n(&cached[dev], __ATOMIC_RELAXED);
    if (c > 0) return c == 2;
  }
  int maj = 0, min = 0;
  const bool ok = (dev >= 0 &&
                   cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                   cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                   maj == 9 && min == 0);
  if (dev >= 0 && dev < 64) {
    __atomic_store_n(&cached[dev], ok ? 2 : 1, __ATOMIC_RELAXED);
  }
  return ok;
#endif
}

// Win B: default-ON for (L % 8) == 0 (verified 1.05-1.17x on H100 @ 64 regs, 0 B spills, 0 bit-diffs).
// Win A: 1-head BK=128 1-pass TA64 bwd (0 B spills).
// Explicit =0 forces OFF on all arches; explicit =1 forces ON on all arches.
// Unset/default: ON on Hopper (sm_90a / cc == 9.0, 4/4 lengths faster in V16-QUAL-H100),
// OFF on sm_80/86/89/120a (PRO 6000 L=195 +29% tmpl_bwd, 5090 neutral).
static inline bool t64_ta_1pass_enabled(int dev) noexcept {
  static int cached = -2;
  int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
  if (v == -2) {
    const char* env = getenv("TC2_TRUNK_T64_TA_1PASS");
    if (env && env[0] == '0' && env[1] == '\0') v = 0;
    else if (env && env[0] == '1' && env[1] == '\0') v = 1;
    else v = -1;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
  }
  if (v >= 0) return v != 0;
  return is_sm90_dev(dev);
}

static inline int t64_ta_1pass_nb() noexcept {
  static int cached = -1;
  int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
  if (v < 0) {
    const char* env = getenv("TC2_TRUNK_T64_TA_1PASS_NB");
    v = (env && env[0] == '1' && env[1] == '\0') ? 1 : 2;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
  }
  return v;
}

static inline bool t64_ta_f2f3_enabled() noexcept {
  static int cached = -1;
  int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
  if (v < 0) {
    const char* env = getenv("TC2_TRUNK_T64_TA_F2F3");
    v = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
  }
  return v != 0;
}

static constexpr int kTa1Pass1hBk128Smem = (2 * 32 * 2 * 2 + 32 * 16 + 8 * 32 * 16 / 4 + 32 * 128 / 4) * static_cast<int>(sizeof(uint4)); // 44 KiB
static constexpr int kTaB1Part1Smem = (64 * 8 * 4) * static_cast<int>(sizeof(uint4));                                            // 32 KiB
static constexpr int kTaF2F3Bq32Smem = kTaFwdBq32V4Smem;                                                                          // 28 KiB

static inline Tc2Status map_err(cudaError_t e) noexcept {
  if (e == cudaSuccess) return TC2_OK;
  if (e == cudaErrorInvalidValue) return TC2_ERR_INVALID_ARG;
  if (e == cudaErrorMemoryAllocation) return TC2_ERR_OOM;
  if (e == cudaErrorStreamCaptureUnsupported) return TC2_ERR_CAPTURE_UNSAFE;
  return TC2_ERR_CUDA;
}

static inline cublasStatus_t cublas_contract_c64(
    cublasHandle_t h, bool op_a_t, bool op_b_t, int L,
    const bf* A, const bf* B, bf* C, int batch) {
  const float alpha = 1.0f, beta = 0.0f;
  const long long stride = static_cast<long long>(L) * L;
  // Row-major C = opA(A) @ opB(B) <=> col-major C^T = opB(B)^T @ opA(A)^T.
  const cublasOperation_t op1 = op_b_t ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op2 = op_a_t ? CUBLAS_OP_T : CUBLAS_OP_N;
  return cublasGemmStridedBatchedEx(
      h, op1, op2, L, L, L,
      &alpha,
      B, CUDA_R_16BF, L, stride,
      A, CUDA_R_16BF, L, stride,
      &beta,
      C, CUDA_R_16BF, L, stride,
      batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

static inline cublasStatus_t cublas_rm_gemm_bf16(
    cublasHandle_t h, bool op_a_t, bool op_b_t,
    int M, int N, int K,
    const bf* A, int lda, const bf* B, int ldb, bf* C, int ldc) {
  const float alpha = 1.0f, beta = 0.0f;
  const cublasOperation_t op1 = op_b_t ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op2 = op_a_t ? CUBLAS_OP_T : CUBLAS_OP_N;
  return cublasGemmEx(
      h, op1, op2, N, M, K,
      &alpha,
      B, CUDA_R_16BF, ldb,
      A, CUDA_R_16BF, lda,
      &beta,
      C, CUDA_R_16BF, ldc,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

static inline int grid_rows(int64_t T) noexcept {
  return static_cast<int>((T + kBm - 1) / kBm);
}

static inline bool ws_valid(const void* cublas_ws, uint64_t cublas_ws_bytes) noexcept {
  if (!cublas_ws || cublas_ws_bytes < TC2_CUBLAS_WS_BYTES) return false;
  const uintptr_t p = reinterpret_cast<uintptr_t>(cublas_ws);
  if ((p & (static_cast<uintptr_t>(TC2_CACHE_ALIGN) - 1ULL)) != 0ULL) return false;
  return cublas_ws_bytes <= static_cast<uint64_t>(~uintptr_t{0} - p);
}

// W15-HF1: Capture-safe vectorized TMPL64_PAD8 kernels (replaces cudaMemcpy2DAsync/
// cudaMemset2DAsync/cudaMemsetAsync which break cudaGraphExecUpdate across model switches).
// Each (i, j) pair in c64 BF16 is 128 B = 8 x uint4; 8 consecutive lanes coalesce 1 full 128 B line.
__global__ void __launch_bounds__(256) t64_pad_c64_batch_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst,
    int L, int Lp, int nt) {
  const int row_L_u4 = L * 8;
  const int row_Lp_u4 = Lp * 8;
  const int64_t s_stride_u4 = static_cast<int64_t>(L) * row_L_u4;
  const int64_t d_stride_u4 = static_cast<int64_t>(Lp) * row_Lp_u4;
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  for (int ti = static_cast<int>(blockIdx.z); ti < nt; ti += static_cast<int>(gridDim.z)) {
    const uint4* s_t = src + static_cast<int64_t>(ti) * s_stride_u4;
    uint4* d_t = dst + static_cast<int64_t>(ti) * d_stride_u4;
    for (int i = static_cast<int>(blockIdx.y); i < Lp; i += static_cast<int>(gridDim.y)) {
      const bool i_live = (i < L);
      const uint4* s_row = i_live ? (s_t + static_cast<int64_t>(i) * row_L_u4) : nullptr;
      uint4* d_row = d_t + static_cast<int64_t>(i) * row_Lp_u4;
      for (int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
           col < row_Lp_u4; col += static_cast<int>(gridDim.x) * 256) {
        d_row[col] = (i_live && col < row_L_u4) ? s_row[col] : zero;
      }
    }
  }
}

__global__ void __launch_bounds__(256) t64_unpad_c64_batch_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst,
    int L, int Lp, int nt) {
  const int row_L_u4 = L * 8;
  const int row_Lp_u4 = Lp * 8;
  const int64_t s_stride_u4 = static_cast<int64_t>(Lp) * row_Lp_u4;
  const int64_t d_stride_u4 = static_cast<int64_t>(L) * row_L_u4;
  for (int ti = static_cast<int>(blockIdx.z); ti < nt; ti += static_cast<int>(gridDim.z)) {
    const uint4* s_t = src + static_cast<int64_t>(ti) * s_stride_u4;
    uint4* d_t = dst + static_cast<int64_t>(ti) * d_stride_u4;
    for (int i = static_cast<int>(blockIdx.y); i < L; i += static_cast<int>(gridDim.y)) {
      const uint4* s_row = s_t + static_cast<int64_t>(i) * row_Lp_u4;
      uint4* d_row = d_t + static_cast<int64_t>(i) * row_L_u4;
      for (int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
           col < row_L_u4; col += static_cast<int>(gridDim.x) * 256) {
        d_row[col] = s_row[col];
      }
    }
  }
}

// 32x8 block coalesces 32-byte row segments of uint8 pair_mask_2d without alignment assumptions.
__global__ void __launch_bounds__(256) t64_pad_pm2d_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
    int L, int Lp) {
  for (int i = static_cast<int>(blockIdx.y) * 8 + static_cast<int>(threadIdx.y);
       i < Lp; i += static_cast<int>(gridDim.y) * 8) {
    const bool i_live = (i < L);
    const uint8_t* s_row = i_live ? (src + static_cast<int64_t>(i) * L) : nullptr;
    uint8_t* d_row = dst + static_cast<int64_t>(i) * Lp;
    for (int j = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
         j < Lp; j += static_cast<int>(gridDim.x) * 32) {
      d_row[j] = (i_live && j < L) ? s_row[j] : uint8_t{0};
    }
  }
}

// keep_tmpl_u8 is guaranteed 8 B aligned with row stride 64 B (8 x uint2 per logical position).
__global__ void __launch_bounds__(256) t64_pad_keep_kernel(
    const uint2* __restrict__ src, uint2* __restrict__ dst,
    int L, int Lp, int n_slices) {
  const int row_L_u2 = L * 8;
  const int row_Lp_u2 = Lp * 8;
  const uint2 zero = make_uint2(0u, 0u);
  for (int s = static_cast<int>(blockIdx.y); s < n_slices; s += static_cast<int>(gridDim.y)) {
    const uint2* s_row = src + static_cast<int64_t>(s) * row_L_u2;
    uint2* d_row = dst + static_cast<int64_t>(s) * row_Lp_u2;
    for (int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
         col < row_Lp_u2; col += static_cast<int>(gridDim.x) * 256) {
      d_row[col] = (col < row_L_u2) ? s_row[col] : zero;
    }
  }
}

// seq_mask_u8 == nullptr => ones on [0, L) and zeros on [L, Lp); otherwise copy [0, L) and zero [L, Lp).
__global__ void __launch_bounds__(256) t64_pad_mask_kernel(
    const uint8_t* __restrict__ mask_in, uint8_t* __restrict__ mask_out,
    int L, int Lp) {
  for (int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
       i < Lp; i += static_cast<int>(gridDim.x) * 256) {
    mask_out[i] = (i < L) ? (mask_in ? mask_in[i] : uint8_t{1}) : uint8_t{0};
  }
}

}  // namespace

extern "C" {

TC2_EXPORT Tc2Status tc2_trunk_tmpl64_warmup(
    int dev, void* cublas_ws, uint64_t cublas_ws_bytes, void* stream_v) {
  (void)stream_v;
  if (!ws_valid(cublas_ws, cublas_ws_bytes)) {
    return (!cublas_ws || (reinterpret_cast<uintptr_t>(cublas_ws) & (TC2_CACHE_ALIGN - 1ULL)) != 0ULL)
               ? TC2_ERR_INVALID_ARG
               : TC2_ERR_OOM;
  }
  int orig_dev = 0;
  if (cudaGetDevice(&orig_dev) != cudaSuccess) return TC2_ERR_CUDA;
  if (dev != orig_dev && cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;

  // Touch every kernel attribute once outside capture so graph recording never triggers lazy module load.
  cudaError_t e = cudaSuccess;
  auto touch = [&](const void* fn) {
    if (e == cudaSuccess) {
      cudaFuncAttributes attr{};
      e = cudaFuncGetAttributes(&attr, fn);
    }
  };
  touch((const void*)tm64_k1_fwd_kernel<kBm, false>);
  touch((const void*)tm64_k1_fwd_kernel<kBm, true>);
  touch((const void*)tm64_k3_fwd_kernel<kBm, false, true, false>);
  touch((const void*)tm64_k3_fwd_kernel<kBm, false, true, true>);
  touch((const void*)tm64_k3_fwd_kernel<kBm, true, true, false>);
  touch((const void*)tm64_k3_fwd_kernel<kBm, true, true, true>);
  touch((const void*)tm64_k3_fwd_kernel<kBm, false, false, false>);
  touch((const void*)tm64_k3_fwd_kernel<kBm, true, false, false>);
  touch((const void*)tm64_bwd_a_kernel<kBm, false>);
  touch((const void*)tm64_bwd_a_kernel<kBm, true>);
  touch((const void*)tm64_bwd_b_kernel<kBm, true, false>);
  touch((const void*)tm64_bwd_b_kernel<kBm, true, true>);
  touch((const void*)tm64_bwd_b_kernel<kBm, false, false>);
  touch((const void*)tm64_bwd_b_kernel<kBm, false, true>);
  touch((const void*)ta64_f1_fwd_kernel<kBm, false, false>);
  touch((const void*)ta64_f1_fwd_kernel<kBm, false, true>);
  touch((const void*)ta64_f1_fwd_kernel<kBm, true, false>);
  touch((const void*)ta64_f1_fwd_kernel<kBm, true, true>);
  touch((const void*)ta64_attn_fwd_kernel<false, false, true>);
  touch((const void*)ta64_attn_fwd_kernel<false, true, true>);
  touch((const void*)ta64_attn_fwd_kernel<true, false, true>);
  touch((const void*)ta64_attn_fwd_kernel<true, true, true>);
  touch((const void*)ta64_attn_fwd_kernel<false, false, false>);
  touch((const void*)ta64_attn_fwd_kernel<false, true, false>);
  touch((const void*)ta64_attn_fwd_kernel<true, false, false>);
  touch((const void*)ta64_attn_fwd_kernel<true, true, false>);
  touch((const void*)ta64_f3_fwd_kernel<kBm, false, true, false>);
  touch((const void*)ta64_f3_fwd_kernel<kBm, false, true, true>);
  touch((const void*)ta64_f3_fwd_kernel<kBm, true, true, false>);
  touch((const void*)ta64_f3_fwd_kernel<kBm, true, true, true>);
  touch((const void*)ta64_f3_fwd_kernel<kBm, false, false, false>);
  touch((const void*)ta64_f3_fwd_kernel<kBm, true, false, false>);
  touch((const void*)ta64_b3_bwd_kernel<kBm, false, false>);
  touch((const void*)ta64_b3_bwd_kernel<kBm, false, true>);
  touch((const void*)ta64_b3_bwd_kernel<kBm, true, false>);
  touch((const void*)ta64_b3_bwd_kernel<kBm, true, true>);
  touch((const void*)ta64_attn_bwd_dq_kernel<false, true>);
  touch((const void*)ta64_attn_bwd_dq_kernel<true, true>);
  touch((const void*)ta64_attn_bwd_dq_kernel<false, false>);
  touch((const void*)ta64_attn_bwd_dq_kernel<true, false>);
  touch((const void*)ta64_attn_bwd_dkv_kernel<false, true>);
  touch((const void*)ta64_attn_bwd_dkv_kernel<true, true>);
  touch((const void*)ta64_attn_bwd_dkv_kernel<false, false>);
  touch((const void*)ta64_attn_bwd_dkv_kernel<true, false>);
  touch((const void*)ta64_b1_bwd_kernel<kBm, false, true, false>);
  touch((const void*)ta64_b1_bwd_kernel<kBm, false, true, true>);
  touch((const void*)ta64_b1_bwd_kernel<kBm, true, true, false>);
  touch((const void*)ta64_b1_bwd_kernel<kBm, true, true, true>);
  touch((const void*)ta64_b1_bwd_kernel<kBm, false, false, false>);
  touch((const void*)ta64_b1_bwd_kernel<kBm, true, false, false>);
  touch((const void*)pt64_fwd_kernel<kBm, false, true>);
  touch((const void*)pt64_fwd_kernel<kBm, true, true>);
  touch((const void*)pt64_fwd_kernel<kBm, false, false>);
  touch((const void*)pt64_fwd_kernel<kBm, true, false>);
  touch((const void*)pt64_bwd_kernel<kBm, true, false>);
  touch((const void*)pt64_bwd_kernel<kBm, true, true>);
  touch((const void*)pt64_bwd_kernel<kBm, false, false>);
  touch((const void*)pt64_bwd_kernel<kBm, false, true>);
  touch((const void*)c64_ln_fwd_kernel);
  touch((const void*)c64_ln_bwd_kernel);
  touch((const void*)c128_add_opm_bias_kernel);
  touch((const void*)c128_pad_pair_kernel);
  touch((const void*)c128_unpad_pair_kernel);
  touch((const void*)c128_pad_mask_keep_kernel);
  touch((const void*)c128_check_empty_mask_kernel);
  touch((const void*)c128_gate_on_flag_kernel);
  touch((const void*)c128_cond_accum_bf16_kernel);
  touch((const void*)tm64_sanitize_planes_kernel);
  touch((const void*)c64_masked_copy_kernel);
  touch((const void*)c64_avg_relu_kernel);
  touch((const void*)c64_avg_relu_bwd_kernel);
  touch((const void*)c64_add_bf16_kernel);
  touch((const void*)c64_bias_add_mask_kernel);
  // W4-4 v2 batched kernels (must be loaded before CUDA Graph capture).
  touch((const void*)tm64_k1_fwd_v2_kernel<false>);
  touch((const void*)tm64_k1_fwd_v2_kernel<true>);
  touch((const void*)tm64_k3_fwd_v2_kernel<false, true, false>);
  touch((const void*)tm64_k3_fwd_v2_kernel<false, true, true>);
  touch((const void*)tm64_k3_fwd_v2_kernel<true, true, false>);
  touch((const void*)tm64_k3_fwd_v2_kernel<true, true, true>);
  touch((const void*)tm64_k3_fwd_v2_kernel<false, false, false>);
  touch((const void*)tm64_k3_fwd_v2_kernel<true, false, false>);
  touch((const void*)tm64_bwd_a_v2_kernel<false>);
  touch((const void*)tm64_bwd_a_v2_kernel<true>);
  touch((const void*)tm64_bwd_b_v2_kernel<true, false>);
  touch((const void*)tm64_bwd_b_v2_kernel<true, true>);
  touch((const void*)tm64_bwd_b_v2_kernel<false, false>);
  touch((const void*)tm64_bwd_b_v2_kernel<false, true>);
  touch((const void*)ta64_f1_fwd_v2_kernel<false, false>);
  touch((const void*)ta64_f1_fwd_v2_kernel<false, true>);
  touch((const void*)ta64_f1_fwd_v2_kernel<true, false>);
  touch((const void*)ta64_f1_fwd_v2_kernel<true, true>);
  touch((const void*)ta64_attn_fwd_4h_kernel<false, false, true>);
  touch((const void*)ta64_attn_fwd_4h_kernel<false, true, true>);
  touch((const void*)ta64_attn_fwd_4h_kernel<true, false, true>);
  touch((const void*)ta64_attn_fwd_4h_kernel<true, true, true>);
  touch((const void*)ta64_attn_fwd_4h_kernel<false, false, false>);
  touch((const void*)ta64_attn_fwd_4h_kernel<false, true, false>);
  touch((const void*)ta64_attn_fwd_4h_kernel<true, false, false>);
  touch((const void*)ta64_attn_fwd_4h_kernel<true, true, false>);
  touch((const void*)ta64_f3_fwd_v2_kernel<false, true, false>);
  touch((const void*)ta64_f3_fwd_v2_kernel<false, true, true>);
  touch((const void*)ta64_f3_fwd_v2_kernel<true, true, false>);
  touch((const void*)ta64_f3_fwd_v2_kernel<true, true, true>);
  touch((const void*)ta64_f3_fwd_v2_kernel<false, false, false>);
  touch((const void*)ta64_f3_fwd_v2_kernel<true, false, false>);
  touch((const void*)ta64_b3_bwd_v2_kernel<false, false>);
  touch((const void*)ta64_b3_bwd_v2_kernel<false, true>);
  touch((const void*)ta64_b3_bwd_v2_kernel<true, false>);
  touch((const void*)ta64_b3_bwd_v2_kernel<true, true>);
  touch((const void*)ta64_attn_bwd_dq_4h_kernel<false, true, 2>);
  touch((const void*)ta64_attn_bwd_dq_4h_kernel<true, true, 2>);
  touch((const void*)ta64_attn_bwd_dq_4h_kernel<false, false, 2>);
  touch((const void*)ta64_attn_bwd_dq_4h_kernel<true, false, 2>);
  touch((const void*)ta64_attn_bwd_dq_4h_kernel<false, true, 4>);
  touch((const void*)ta64_attn_bwd_dq_4h_kernel<true, true, 4>);
  touch((const void*)ta64_attn_bwd_dq_4h_kernel<false, false, 4>);
  touch((const void*)ta64_attn_bwd_dq_4h_kernel<true, false, 4>);
  touch((const void*)ta64_attn_bwd_dkv_4h_kernel<false, true, 1>);
  touch((const void*)ta64_attn_bwd_dkv_4h_kernel<true, true, 1>);
  touch((const void*)ta64_attn_bwd_dkv_4h_kernel<false, false, 1>);
  touch((const void*)ta64_attn_bwd_dkv_4h_kernel<true, false, 1>);
  touch((const void*)ta64_attn_bwd_dkv_4h_kernel<false, true, 2>);
  touch((const void*)ta64_attn_bwd_dkv_4h_kernel<true, true, 2>);
  touch((const void*)ta64_attn_bwd_dkv_4h_kernel<false, false, 2>);
  touch((const void*)ta64_attn_bwd_dkv_4h_kernel<true, false, 2>);
  touch((const void*)ta64_b1_bwd_v2_kernel<false, true, false>);
  touch((const void*)ta64_b1_bwd_v2_kernel<false, true, true>);
  touch((const void*)ta64_b1_bwd_v2_kernel<true, true, false>);
  touch((const void*)ta64_b1_bwd_v2_kernel<true, true, true>);
  touch((const void*)ta64_b1_bwd_v2_kernel<false, false, false>);
  touch((const void*)ta64_b1_bwd_v2_kernel<true, false, false>);
  touch((const void*)pt64_fwd_v2_kernel<false, true>);
  touch((const void*)pt64_fwd_v2_kernel<true, true>);
  touch((const void*)pt64_fwd_v2_kernel<false, false>);
  touch((const void*)pt64_fwd_v2_kernel<true, false>);
  touch((const void*)pt64_bwd_v2_kernel<true, false>);
  touch((const void*)pt64_bwd_v2_kernel<true, true>);
  touch((const void*)pt64_bwd_v2_kernel<false, false>);
  touch((const void*)pt64_bwd_v2_kernel<false, true>);
  touch((const void*)tm64_sanitize_planes_batch_kernel);
  touch((const void*)tm64_build_gemm_ptrs_kernel);
  touch((const void*)c64_masked_copy_batch_kernel);
  touch((const void*)c64_tail_ln_avg_relu_kernel);
  touch((const void*)c64_ln_bwd_batch_kernel);
  touch((const void*)c128_pad_keep_batch_kernel);
  // W4-4 v3 kernels
  touch((const void*)ta64_attn_fwd_4h_v3_kernel<false, false, true>);
  touch((const void*)ta64_attn_fwd_4h_v3_kernel<false, true, true>);
  touch((const void*)ta64_attn_fwd_4h_v3_kernel<true, false, true>);
  touch((const void*)ta64_attn_fwd_4h_v3_kernel<true, true, true>);
  touch((const void*)ta64_attn_fwd_4h_v3_kernel<false, false, false>);
  touch((const void*)ta64_attn_fwd_4h_v3_kernel<false, true, false>);
  touch((const void*)ta64_attn_fwd_4h_v3_kernel<true, false, false>);
  touch((const void*)ta64_attn_fwd_4h_v3_kernel<true, true, false>);
  touch((const void*)ta64_attn_bwd_fused_4h_kernel<false, true>);
  touch((const void*)ta64_attn_bwd_fused_4h_kernel<false, false>);
  touch((const void*)ta64_attn_bwd_fused_4h_kernel<true, true>);
  touch((const void*)ta64_attn_bwd_fused_4h_kernel<true, false>);
  touch((const void*)tm64_k1_fwd_v3_kernel<false>);
  touch((const void*)tm64_k1_fwd_v3_kernel<true>);
  touch((const void*)ta64_f1_fwd_v3_kernel<false, false>);
  touch((const void*)ta64_f1_fwd_v3_kernel<false, true>);
  touch((const void*)ta64_f1_fwd_v3_kernel<true, false>);
  touch((const void*)ta64_f1_fwd_v3_kernel<true, true>);
  touch((const void*)pt64_fwd_v3_kernel<false, true>);
  touch((const void*)pt64_fwd_v3_kernel<true, true>);
  touch((const void*)pt64_fwd_v3_kernel<false, false>);
  touch((const void*)pt64_fwd_v3_kernel<true, false>);
  // W4-4 v4 TriAttn bwd kernels (pinned K/V double-buffered dkv + BQ=64 dq)
  touch((const void*)ta64_attn_bwd_dkv_4h_v3_kernel<false, true>);
  touch((const void*)ta64_attn_bwd_dkv_4h_v3_kernel<false, false>);
  touch((const void*)ta64_attn_bwd_dkv_4h_v3_kernel<true, true>);
  touch((const void*)ta64_attn_bwd_dkv_4h_v3_kernel<true, false>);
  touch((const void*)ta64_attn_bwd_dq_4h_v3_kernel<false, true, 2>);
  touch((const void*)ta64_attn_bwd_dq_4h_v3_kernel<false, false, 2>);
  touch((const void*)ta64_attn_bwd_dq_4h_v3_kernel<true, true, 2>);
  touch((const void*)ta64_attn_bwd_dq_4h_v3_kernel<true, false, 2>);
  // W12-6 cross-arch fast TriAttn C=64 + vectorized sanitize kernels
  touch((const void*)ta64_attn_fwd_bq32_v4_kernel<false, false, true>);
  touch((const void*)ta64_attn_fwd_bq32_v4_kernel<false, true, true>);
  touch((const void*)ta64_attn_fwd_bq32_v4_kernel<true, false, true>);
  touch((const void*)ta64_attn_fwd_bq32_v4_kernel<true, true, true>);
  touch((const void*)ta64_attn_fwd_bq32_v4_kernel<false, false, false>);
  touch((const void*)ta64_attn_fwd_bq32_v4_kernel<false, true, false>);
  touch((const void*)ta64_attn_fwd_bq32_v4_kernel<true, false, false>);
  touch((const void*)ta64_attn_fwd_bq32_v4_kernel<true, true, false>);
  touch((const void*)ta64_attn_bwd_dq_4h_v4_kernel<false, true, 4>);
  touch((const void*)ta64_attn_bwd_dq_4h_v4_kernel<false, false, 4>);
  touch((const void*)ta64_attn_bwd_dq_4h_v4_kernel<true, true, 4>);
  touch((const void*)ta64_attn_bwd_dq_4h_v4_kernel<true, false, 4>);
  touch((const void*)ta64_attn_bwd_dq_4h_v4_kernel<false, true, 2>);
  touch((const void*)ta64_attn_bwd_dq_4h_v4_kernel<false, false, 2>);
  touch((const void*)ta64_attn_bwd_dq_4h_v4_kernel<true, true, 2>);
  touch((const void*)ta64_attn_bwd_dq_4h_v4_kernel<true, false, 2>);
  touch((const void*)ta64_attn_bwd_dkv_4h_v4_kernel<false, true>);
  touch((const void*)ta64_attn_bwd_dkv_4h_v4_kernel<false, false>);
  touch((const void*)ta64_attn_bwd_dkv_4h_v4_kernel<true, true>);
  touch((const void*)ta64_attn_bwd_dkv_4h_v4_kernel<true, false>);
  touch((const void*)tm64_sanitize_planes_batch_v4_kernel);
  // W15-HF1 capture-safe TMPL64_PAD8 kernels.
  touch((const void*)t64_pad_c64_batch_kernel);
  touch((const void*)t64_unpad_c64_batch_kernel);
  touch((const void*)t64_pad_pm2d_kernel);
  touch((const void*)t64_pad_keep_kernel);
  touch((const void*)t64_pad_mask_kernel);
  // W16-6 cross-arch exact fused TA64 F2+F3 (default-ON) and opt-in 1-head BK=128 1-pass TA64 bwd.
  touch((const void*)ta64_attn_bwd_1pass_1h_bk128_kernel<false, false, 1>);
  touch((const void*)ta64_attn_bwd_1pass_1h_bk128_kernel<false, true, 1>);
  touch((const void*)ta64_attn_bwd_1pass_1h_bk128_kernel<true, false, 1>);
  touch((const void*)ta64_attn_bwd_1pass_1h_bk128_kernel<true, true, 1>);
  touch((const void*)ta64_attn_bwd_1pass_1h_bk128_kernel<false, false, 2>);
  touch((const void*)ta64_attn_bwd_1pass_1h_bk128_kernel<false, true, 2>);
  touch((const void*)ta64_attn_bwd_1pass_1h_bk128_kernel<true, false, 2>);
  touch((const void*)ta64_attn_bwd_1pass_1h_bk128_kernel<true, true, 2>);
  touch((const void*)ta64_b3_bwd_chunk_kernel<false, false>);
  touch((const void*)ta64_b3_bwd_chunk_kernel<false, true>);
  touch((const void*)ta64_b3_bwd_chunk_kernel<true, false>);
  touch((const void*)ta64_b3_bwd_chunk_kernel<true, true>);
  touch((const void*)ta64_b1_part1_f32_kernel);
  touch((const void*)ta64_b1_part2_ln_kernel<false, false, false>);
  touch((const void*)ta64_b1_part2_ln_kernel<false, true, false>);
  touch((const void*)ta64_b1_part2_ln_kernel<false, false, true>);
  touch((const void*)ta64_b1_part2_ln_kernel<false, true, true>);
  touch((const void*)ta64_b1_part2_ln_kernel<true, false, false>);
  touch((const void*)ta64_b1_part2_ln_kernel<true, true, false>);
  touch((const void*)ta64_b1_part2_ln_kernel<true, false, true>);
  touch((const void*)ta64_b1_part2_ln_kernel<true, true, true>);
  touch((const void*)ta64_b1_bwd_chunk_kernel<false, false, false>);
  touch((const void*)ta64_b1_bwd_chunk_kernel<false, true, false>);
  touch((const void*)ta64_b1_bwd_chunk_kernel<false, false, true>);
  touch((const void*)ta64_b1_bwd_chunk_kernel<false, true, true>);
  touch((const void*)ta64_b1_bwd_chunk_kernel<true, false, false>);
  touch((const void*)ta64_b1_bwd_chunk_kernel<true, true, false>);
  touch((const void*)ta64_b1_bwd_chunk_kernel<true, false, true>);
  touch((const void*)ta64_b1_bwd_chunk_kernel<true, true, true>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<false, false, false, false, false>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<false, false, false, false, true>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<false, false, true, false, false>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<false, false, true, false, true>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<false, false, true, true, false>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<false, false, true, true, true>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<false, true, false, false, false>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<false, true, false, false, true>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<false, true, true, false, false>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<false, true, true, false, true>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<false, true, true, true, false>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<false, true, true, true, true>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<true, false, false, false, false>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<true, false, false, false, true>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<true, false, true, false, false>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<true, false, true, false, true>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<true, false, true, true, false>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<true, false, true, true, true>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<true, true, false, false, false>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<true, true, false, false, true>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<true, true, true, false, false>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<true, true, true, false, true>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<true, true, true, true, false>);
  touch((const void*)ta64_attn_fwd_f2f3_bq32_kernel<true, true, true, true, true>);

  if (e == cudaSuccess) {
    e = tc2_fj_runtime::ScopedCublasHandle::warmup(dev);
  }
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
  if (e == cudaSuccess) {
    e = tc2_tmpl64_sm90_pt::warmup(dev);
  }
#endif
  (void)t64_ta_1pass_enabled(dev);
  (void)t64_ta_f2f3_enabled();
  const cudaError_t rest = (dev != orig_dev) ? cudaSetDevice(orig_dev) : cudaSuccess;
  if (e != cudaSuccess) return map_err(e);
  return map_err(rest);
}

Tc2Status tc2_t64_launch_tm_fwd(
    void* stream_v, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    const void* w_block_ptr, uint8_t outgoing, uint8_t add_res, uint8_t save,
    const void* z_in, void* z_out,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* planes, void* tri, void* st_in, void* st_out, void* ps, void* gs,
    int L, float eps_in, float eps_out) {
  if (!ws_valid(cublas_ws, cublas_ws_bytes)) {
    return (!cublas_ws || (reinterpret_cast<uintptr_t>(cublas_ws) & (TC2_CACHE_ALIGN - 1ULL)) != 0ULL)
               ? TC2_ERR_INVALID_ARG
               : TC2_ERR_OOM;
  }
  const int64_t T = static_cast<int64_t>(L) * L;
  const int gr = grid_rows(T);
  auto stream = static_cast<cudaStream_t>(stream_v);
  const auto* wp = static_cast<const uint8_t*>(w_block_ptr) +
                   (outgoing ? Tmpl64BlockWeightLayout::kTmOut : Tmpl64BlockWeightLayout::kTmIn);
  const Tm64WeightPtrs w = unpack_tm64(wp);

  if (save) {
    tm64_k1_fwd_kernel<kBm, true><<<gr, 128, kTmK1Smem, stream>>>(
        static_cast<const bf*>(z_in), static_cast<bf*>(planes), static_cast<float*>(st_in),
        seq_mask, pair_mask_2d, w.ln_in_s, w.ln_in_o, w.w_proj, w.b_proj, w.w_gate, w.b_gate,
        T, L, eps_in);
  } else {
    tm64_k1_fwd_kernel<kBm, false><<<gr, 128, kTmK1Smem, stream>>>(
        static_cast<const bf*>(z_in), static_cast<bf*>(planes), nullptr,
        seq_mask, pair_mask_2d, w.ln_in_s, w.ln_in_o, w.w_proj, w.b_proj, w.w_gate, w.b_gate,
        T, L, eps_in);
  }
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return map_err(e);

  {
    tc2_fj_runtime::ScopedCublasHandle blas(dev, stream, cublas_ws);
    cublasHandle_t h = blas.get();
    if (!h) return TC2_ERR_CUDA;
    const bf* a_pl = static_cast<const bf*>(planes);
    const bf* b_pl = a_pl + static_cast<int64_t>(kTmH) * T;
    // Outgoing: 'ikc,jkc->ijc' => A @ B^T.
    // Incoming: 'kjc,kic->ijc' => B^T @ A (exact order, zero double-swap!).
    const cublasStatus_t cs = outgoing
        ? cublas_contract_c64(h, false, true, L, a_pl, b_pl, static_cast<bf*>(tri), kTmH)
        : cublas_contract_c64(h, true, false, L, b_pl, a_pl, static_cast<bf*>(tri), kTmH);
    if (cs != CUBLAS_STATUS_SUCCESS) return TC2_ERR_CUDA;
  }

  const bool has_drop = (keep_u8 != nullptr && kr_ptr != nullptr);
  const float* st_in_r = save ? static_cast<const float*>(st_in) : nullptr;
  if (save) {
    if (add_res && has_drop) {
      tm64_k3_fwd_kernel<kBm, true, true, true><<<gr, 128, kTmK3Smem, stream>>>(
          static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<bf*>(z_out),
          static_cast<bf*>(ps), static_cast<bf*>(gs), static_cast<float*>(st_out), st_in_r,
          seq_mask, keep_u8, kr_ptr, w.ln_in_s, w.ln_in_o, w.ln_c_s, w.ln_c_o,
          w.w_out, w.b_out, w.w_go, w.b_go, T, L, eps_in, eps_out);
    } else if (add_res && !has_drop) {
      tm64_k3_fwd_kernel<kBm, true, true, false><<<gr, 128, kTmK3Smem, stream>>>(
          static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<bf*>(z_out),
          static_cast<bf*>(ps), static_cast<bf*>(gs), static_cast<float*>(st_out), st_in_r,
          seq_mask, nullptr, nullptr, w.ln_in_s, w.ln_in_o, w.ln_c_s, w.ln_c_o,
          w.w_out, w.b_out, w.w_go, w.b_go, T, L, eps_in, eps_out);
    } else {
      tm64_k3_fwd_kernel<kBm, true, false, false><<<gr, 128, kTmK3Smem, stream>>>(
          static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<bf*>(z_out),
          static_cast<bf*>(ps), static_cast<bf*>(gs), static_cast<float*>(st_out), st_in_r,
          seq_mask, nullptr, nullptr, w.ln_in_s, w.ln_in_o, w.ln_c_s, w.ln_c_o,
          w.w_out, w.b_out, w.w_go, w.b_go, T, L, eps_in, eps_out);
    }
  } else {
    if (add_res && has_drop) {
      tm64_k3_fwd_kernel<kBm, false, true, true><<<gr, 128, kTmK3Smem, stream>>>(
          static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<bf*>(z_out),
          nullptr, nullptr, nullptr, nullptr,
          seq_mask, keep_u8, kr_ptr, w.ln_in_s, w.ln_in_o, w.ln_c_s, w.ln_c_o,
          w.w_out, w.b_out, w.w_go, w.b_go, T, L, eps_in, eps_out);
    } else if (add_res && !has_drop) {
      tm64_k3_fwd_kernel<kBm, false, true, false><<<gr, 128, kTmK3Smem, stream>>>(
          static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<bf*>(z_out),
          nullptr, nullptr, nullptr, nullptr,
          seq_mask, nullptr, nullptr, w.ln_in_s, w.ln_in_o, w.ln_c_s, w.ln_c_o,
          w.w_out, w.b_out, w.w_go, w.b_go, T, L, eps_in, eps_out);
    } else {
      tm64_k3_fwd_kernel<kBm, false, false, false><<<gr, 128, kTmK3Smem, stream>>>(
          static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<bf*>(z_out),
          nullptr, nullptr, nullptr, nullptr,
          seq_mask, nullptr, nullptr, w.ln_in_s, w.ln_in_o, w.ln_c_s, w.ln_c_o,
          w.w_out, w.b_out, w.w_go, w.b_go, T, L, eps_in, eps_out);
    }
  }
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_tm_bwd(
    void* stream_v, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    const void* w_block_ptr, uint8_t outgoing, uint8_t add_res, uint8_t add_dz,
    const void* z_in, const void* dy_in, void* dz_in,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_u8, const float* kr_ptr,
    const void* planes, const void* tri, const void* st_in, const void* st_out,
    const void* ps, const void* gs,
    void* d_tri, void* d_lnx_g, void* d_planes, void* planes_san,
    int L, float eps_in, float eps_out) {
  if (!ws_valid(cublas_ws, cublas_ws_bytes)) {
    return (!cublas_ws || (reinterpret_cast<uintptr_t>(cublas_ws) & (TC2_CACHE_ALIGN - 1ULL)) != 0ULL)
               ? TC2_ERR_INVALID_ARG
               : TC2_ERR_OOM;
  }
  if (!planes_san) return TC2_ERR_INVALID_ARG;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int gr = grid_rows(T);
  auto stream = static_cast<cudaStream_t>(stream_v);
  const auto* wp = static_cast<const uint8_t*>(w_block_ptr) +
                   (outgoing ? Tmpl64BlockWeightLayout::kTmOut : Tmpl64BlockWeightLayout::kTmIn);
  const Tm64WeightPtrs w = unpack_tm64(wp);
  const bool has_drop = (keep_u8 != nullptr && kr_ptr != nullptr);

  if (has_drop) {
    tm64_bwd_a_kernel<kBm, true><<<gr, 128, kTmK3Smem, stream>>>(
        static_cast<const bf*>(dy_in), static_cast<const bf*>(ps), static_cast<const bf*>(gs),
        static_cast<const bf*>(tri), static_cast<const float*>(st_out),
        seq_mask, keep_u8, kr_ptr, w.ln_c_s, w.w_out, w.w_go,
        static_cast<bf*>(d_tri), static_cast<bf*>(d_lnx_g), T, L, eps_out);
  } else {
    tm64_bwd_a_kernel<kBm, false><<<gr, 128, kTmK3Smem, stream>>>(
        static_cast<const bf*>(dy_in), static_cast<const bf*>(ps), static_cast<const bf*>(gs),
        static_cast<const bf*>(tri), static_cast<const float*>(st_out),
        seq_mask, nullptr, nullptr, w.ln_c_s, w.w_out, w.w_go,
        static_cast<bf*>(d_tri), static_cast<bf*>(d_lnx_g), T, L, eps_out);
  }
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return map_err(e);

  // Zero-select physically AND logically dead saved planes into planes_san before cuBLAS contractions.
  const dim3 san_grid(static_cast<unsigned int>((T + 255) / 256), 16u, 1u);
  tm64_sanitize_planes_kernel<<<san_grid, 256, 0, stream>>>(
      static_cast<const bf*>(planes), static_cast<bf*>(planes_san), seq_mask, pair_mask_2d, T, L);
  if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);

  {
    tc2_fj_runtime::ScopedCublasHandle blas(dev, stream, cublas_ws);
    cublasHandle_t h = blas.get();
    if (!h) return TC2_ERR_CUDA;
    const bf* a_pl = static_cast<const bf*>(planes_san);
    const bf* b_pl = a_pl + static_cast<int64_t>(kTmH) * T;
    const bf* dt_pl = static_cast<const bf*>(d_tri);
    bf* da_pl = static_cast<bf*>(d_planes);
    bf* db_pl = da_pl + static_cast<int64_t>(kTmH) * T;
    cublasStatus_t cs1, cs2;
    if (outgoing) {
      // O = A @ B^T => dA = dO @ B (NN), dB = dO^T @ A (TN)
      cs1 = cublas_contract_c64(h, false, false, L, dt_pl, b_pl, da_pl, kTmH);
      cs2 = cublas_contract_c64(h, true, false, L, dt_pl, a_pl, db_pl, kTmH);
    } else {
      // O = B^T @ A => dA = B @ dO (NN), dB = A @ dO^T (NT)
      cs1 = cublas_contract_c64(h, false, false, L, b_pl, dt_pl, da_pl, kTmH);
      cs2 = cublas_contract_c64(h, false, true, L, a_pl, dt_pl, db_pl, kTmH);
    }
    if (cs1 != CUBLAS_STATUS_SUCCESS || cs2 != CUBLAS_STATUS_SUCCESS) return TC2_ERR_CUDA;
  }

  if (add_res && add_dz) {
    tm64_bwd_b_kernel<kBm, true, true><<<gr, 128, kTmBwdBSmem, stream>>>(
        static_cast<const bf*>(d_planes), static_cast<const bf*>(d_lnx_g),
        static_cast<const bf*>(z_in), static_cast<const float*>(st_in),
        static_cast<const bf*>(dy_in), seq_mask, pair_mask_2d,
        w.ln_in_s, w.ln_in_o, w.w_proj, w.b_proj, w.w_gate, w.b_gate,
        static_cast<bf*>(dz_in), T, L, eps_in);
  } else if (add_res && !add_dz) {
    tm64_bwd_b_kernel<kBm, true, false><<<gr, 128, kTmBwdBSmem, stream>>>(
        static_cast<const bf*>(d_planes), static_cast<const bf*>(d_lnx_g),
        static_cast<const bf*>(z_in), static_cast<const float*>(st_in),
        static_cast<const bf*>(dy_in), seq_mask, pair_mask_2d,
        w.ln_in_s, w.ln_in_o, w.w_proj, w.b_proj, w.w_gate, w.b_gate,
        static_cast<bf*>(dz_in), T, L, eps_in);
  } else if (!add_res && add_dz) {
    tm64_bwd_b_kernel<kBm, false, true><<<gr, 128, kTmBwdBSmem, stream>>>(
        static_cast<const bf*>(d_planes), static_cast<const bf*>(d_lnx_g),
        static_cast<const bf*>(z_in), static_cast<const float*>(st_in),
        static_cast<const bf*>(dy_in), seq_mask, pair_mask_2d,
        w.ln_in_s, w.ln_in_o, w.w_proj, w.b_proj, w.w_gate, w.b_gate,
        static_cast<bf*>(dz_in), T, L, eps_in);
  } else {
    tm64_bwd_b_kernel<kBm, false, false><<<gr, 128, kTmBwdBSmem, stream>>>(
        static_cast<const bf*>(d_planes), static_cast<const bf*>(d_lnx_g),
        static_cast<const bf*>(z_in), static_cast<const float*>(st_in),
        static_cast<const bf*>(dy_in), seq_mask, pair_mask_2d,
        w.ln_in_s, w.ln_in_o, w.w_proj, w.b_proj, w.w_gate, w.b_gate,
        static_cast<bf*>(dz_in), T, L, eps_in);
  }
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_ta_fwd(
    void* stream_v, const void* w_block_ptr, uint8_t ending, uint8_t add_res, uint8_t save,
    const void* z_in, void* z_out,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* qkvg, void* bias, void* o_buf, void* lse, void* st_in,
    int L, float eps) {
  const int64_t T = static_cast<int64_t>(L) * L;
  const int gr = grid_rows(T);
  auto stream = static_cast<cudaStream_t>(stream_v);
  const auto* wp = static_cast<const uint8_t*>(w_block_ptr) +
                   (ending ? Tmpl64BlockWeightLayout::kTaEnd : Tmpl64BlockWeightLayout::kTaStart);
  const Ta64WeightPtrs w = unpack_ta64(wp);
  const bool align8 = ((L % 8) == 0);
  const bool has_drop = (keep_u8 != nullptr && kr_ptr != nullptr);

  if (ending) {
    if (save) ta64_f1_fwd_kernel<kBm, true, true><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(z_in), static_cast<bf*>(qkvg), static_cast<bf*>(bias),
        static_cast<float*>(st_in), seq_mask, w.ln_s, w.ln_o, w.w_qkvg, w.w_b, L, eps);
    else ta64_f1_fwd_kernel<kBm, true, false><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(z_in), static_cast<bf*>(qkvg), static_cast<bf*>(bias),
        nullptr, seq_mask, w.ln_s, w.ln_o, w.w_qkvg, w.w_b, L, eps);
  } else {
    if (save) ta64_f1_fwd_kernel<kBm, false, true><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(z_in), static_cast<bf*>(qkvg), static_cast<bf*>(bias),
        static_cast<float*>(st_in), seq_mask, w.ln_s, w.ln_o, w.w_qkvg, w.w_b, L, eps);
    else ta64_f1_fwd_kernel<kBm, false, false><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(z_in), static_cast<bf*>(qkvg), static_cast<bf*>(bias),
        nullptr, seq_mask, w.ln_s, w.ln_o, w.w_qkvg, w.w_b, L, eps);
  }
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return map_err(e);

  const dim3 agrid((L + 63) / 64, L, kHeads);
  if (ending) {
    if (save && align8) ta64_attn_fwd_kernel<true, true, true><<<agrid, 128, kTaFwdSmem, stream>>>(
        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), static_cast<float*>(lse), L);
    else if (save && !align8) ta64_attn_fwd_kernel<true, true, false><<<agrid, 128, kTaFwdSmem, stream>>>(
        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), static_cast<float*>(lse), L);
    else if (!save && align8) ta64_attn_fwd_kernel<true, false, true><<<agrid, 128, kTaFwdSmem, stream>>>(
        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), nullptr, L);
    else ta64_attn_fwd_kernel<true, false, false><<<agrid, 128, kTaFwdSmem, stream>>>(
        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), nullptr, L);
  } else {
    if (save && align8) ta64_attn_fwd_kernel<false, true, true><<<agrid, 128, kTaFwdSmem, stream>>>(
        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), static_cast<float*>(lse), L);
    else if (save && !align8) ta64_attn_fwd_kernel<false, true, false><<<agrid, 128, kTaFwdSmem, stream>>>(
        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), static_cast<float*>(lse), L);
    else if (!save && align8) ta64_attn_fwd_kernel<false, false, true><<<agrid, 128, kTaFwdSmem, stream>>>(
        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), nullptr, L);
    else ta64_attn_fwd_kernel<false, false, false><<<agrid, 128, kTaFwdSmem, stream>>>(
        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), nullptr, L);
  }
  e = cudaGetLastError();
  if (e != cudaSuccess) return map_err(e);

  if (ending) {
    if (add_res && has_drop) ta64_f3_fwd_kernel<kBm, true, true, true><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(o_buf), static_cast<const bf*>(qkvg), static_cast<const bf*>(z_in),
        static_cast<bf*>(z_out), seq_mask, keep_u8, kr_ptr, w.b_g, w.w_o, w.b_o, L);
    else if (add_res) ta64_f3_fwd_kernel<kBm, true, true, false><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(o_buf), static_cast<const bf*>(qkvg), static_cast<const bf*>(z_in),
        static_cast<bf*>(z_out), seq_mask, nullptr, nullptr, w.b_g, w.w_o, w.b_o, L);
    else ta64_f3_fwd_kernel<kBm, true, false, false><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(o_buf), static_cast<const bf*>(qkvg), static_cast<const bf*>(z_in),
        static_cast<bf*>(z_out), seq_mask, nullptr, nullptr, w.b_g, w.w_o, w.b_o, L);
  } else {
    if (add_res && has_drop) ta64_f3_fwd_kernel<kBm, false, true, true><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(o_buf), static_cast<const bf*>(qkvg), static_cast<const bf*>(z_in),
        static_cast<bf*>(z_out), seq_mask, keep_u8, kr_ptr, w.b_g, w.w_o, w.b_o, L);
    else if (add_res) ta64_f3_fwd_kernel<kBm, false, true, false><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(o_buf), static_cast<const bf*>(qkvg), static_cast<const bf*>(z_in),
        static_cast<bf*>(z_out), seq_mask, nullptr, nullptr, w.b_g, w.w_o, w.b_o, L);
    else ta64_f3_fwd_kernel<kBm, false, false, false><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(o_buf), static_cast<const bf*>(qkvg), static_cast<const bf*>(z_in),
        static_cast<bf*>(z_out), seq_mask, nullptr, nullptr, w.b_g, w.w_o, w.b_o, L);
  }
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_ta_bwd(
    void* stream_v, const void* w_block_ptr, uint8_t ending, uint8_t add_res, uint8_t add_dz,
    const void* z_in, const void* dy_in, void* dz_in,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_u8, const float* kr_ptr,
    const void* qkvg, const void* bias, const void* o_buf, const void* lse, const void* st_in,
    void* dqkvg, void* do_buf, void* delta, void* dbias_f32,
    int L, float eps) {
  const int64_t T = static_cast<int64_t>(L) * L;
  const int gr = grid_rows(T);
  auto stream = static_cast<cudaStream_t>(stream_v);
  const auto* wp = static_cast<const uint8_t*>(w_block_ptr) +
                   (ending ? Tmpl64BlockWeightLayout::kTaEnd : Tmpl64BlockWeightLayout::kTaStart);
  const Ta64WeightPtrs w = unpack_ta64(wp);
  const bool align8 = ((L % 8) == 0);
  const bool has_drop = (keep_u8 != nullptr && kr_ptr != nullptr);

  // Zero dbias_f32 asynchronously on stream (capture-safe!).
  cudaError_t e = cudaMemsetAsync(dbias_f32, 0, static_cast<size_t>(kHeads) * T * sizeof(float), stream);
  if (e != cudaSuccess) return map_err(e);

  if (ending) {
    if (has_drop) ta64_b3_bwd_kernel<kBm, true, true><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(dy_in), static_cast<const bf*>(o_buf), static_cast<const bf*>(qkvg),
        seq_mask, keep_u8, kr_ptr, w.b_g, w.w_o,
        static_cast<bf*>(do_buf), static_cast<bf*>(dqkvg), static_cast<float*>(delta), L);
    else ta64_b3_bwd_kernel<kBm, true, false><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(dy_in), static_cast<const bf*>(o_buf), static_cast<const bf*>(qkvg),
        seq_mask, nullptr, nullptr, w.b_g, w.w_o,
        static_cast<bf*>(do_buf), static_cast<bf*>(dqkvg), static_cast<float*>(delta), L);
  } else {
    if (has_drop) ta64_b3_bwd_kernel<kBm, false, true><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(dy_in), static_cast<const bf*>(o_buf), static_cast<const bf*>(qkvg),
        seq_mask, keep_u8, kr_ptr, w.b_g, w.w_o,
        static_cast<bf*>(do_buf), static_cast<bf*>(dqkvg), static_cast<float*>(delta), L);
    else ta64_b3_bwd_kernel<kBm, false, false><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(dy_in), static_cast<const bf*>(o_buf), static_cast<const bf*>(qkvg),
        seq_mask, nullptr, nullptr, w.b_g, w.w_o,
        static_cast<bf*>(do_buf), static_cast<bf*>(dqkvg), static_cast<float*>(delta), L);
  }
  if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);

  const dim3 agrid((L + 63) / 64, L, kHeads);
  if (ending) {
    if (align8) {
      ta64_attn_bwd_dq_kernel<true, true><<<agrid, 128, kTaDqSmem, stream>>>(
          static_cast<const bf*>(qkvg), static_cast<const bf*>(do_buf), static_cast<const bf*>(bias),
          static_cast<const float*>(lse), static_cast<const float*>(delta), seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), static_cast<float*>(dbias_f32), L);
      ta64_attn_bwd_dkv_kernel<true, true><<<agrid, 128, kTaDkvSmem, stream>>>(
          static_cast<const bf*>(qkvg), static_cast<const bf*>(do_buf), static_cast<const bf*>(bias),
          static_cast<const float*>(lse), static_cast<const float*>(delta), seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), L);
    } else {
      ta64_attn_bwd_dq_kernel<true, false><<<agrid, 128, kTaDqSmem, stream>>>(
          static_cast<const bf*>(qkvg), static_cast<const bf*>(do_buf), static_cast<const bf*>(bias),
          static_cast<const float*>(lse), static_cast<const float*>(delta), seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), static_cast<float*>(dbias_f32), L);
      ta64_attn_bwd_dkv_kernel<true, false><<<agrid, 128, kTaDkvSmem, stream>>>(
          static_cast<const bf*>(qkvg), static_cast<const bf*>(do_buf), static_cast<const bf*>(bias),
          static_cast<const float*>(lse), static_cast<const float*>(delta), seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), L);
    }
  } else {
    if (align8) {
      ta64_attn_bwd_dq_kernel<false, true><<<agrid, 128, kTaDqSmem, stream>>>(
          static_cast<const bf*>(qkvg), static_cast<const bf*>(do_buf), static_cast<const bf*>(bias),
          static_cast<const float*>(lse), static_cast<const float*>(delta), seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), static_cast<float*>(dbias_f32), L);
      ta64_attn_bwd_dkv_kernel<false, true><<<agrid, 128, kTaDkvSmem, stream>>>(
          static_cast<const bf*>(qkvg), static_cast<const bf*>(do_buf), static_cast<const bf*>(bias),
          static_cast<const float*>(lse), static_cast<const float*>(delta), seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), L);
    } else {
      ta64_attn_bwd_dq_kernel<false, false><<<agrid, 128, kTaDqSmem, stream>>>(
          static_cast<const bf*>(qkvg), static_cast<const bf*>(do_buf), static_cast<const bf*>(bias),
          static_cast<const float*>(lse), static_cast<const float*>(delta), seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), static_cast<float*>(dbias_f32), L);
      ta64_attn_bwd_dkv_kernel<false, false><<<agrid, 128, kTaDkvSmem, stream>>>(
          static_cast<const bf*>(qkvg), static_cast<const bf*>(do_buf), static_cast<const bf*>(bias),
          static_cast<const float*>(lse), static_cast<const float*>(delta), seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), L);
    }
  }
  if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);

  if (ending) {
    if (add_res && add_dz) ta64_b1_bwd_kernel<kBm, true, true, true><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(dqkvg), static_cast<const float*>(dbias_f32),
        static_cast<const bf*>(z_in), static_cast<const float*>(st_in),
        static_cast<const bf*>(dy_in), seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), L, eps);
    else if (add_res) ta64_b1_bwd_kernel<kBm, true, true, false><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(dqkvg), static_cast<const float*>(dbias_f32),
        static_cast<const bf*>(z_in), static_cast<const float*>(st_in),
        static_cast<const bf*>(dy_in), seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), L, eps);
    else if (add_dz) ta64_b1_bwd_kernel<kBm, true, false, true><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(dqkvg), static_cast<const float*>(dbias_f32),
        static_cast<const bf*>(z_in), static_cast<const float*>(st_in),
        static_cast<const bf*>(dy_in), seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), L, eps);
    else ta64_b1_bwd_kernel<kBm, true, false, false><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(dqkvg), static_cast<const float*>(dbias_f32),
        static_cast<const bf*>(z_in), static_cast<const float*>(st_in),
        static_cast<const bf*>(dy_in), seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), L, eps);
  } else {
    if (add_res && add_dz) ta64_b1_bwd_kernel<kBm, false, true, true><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(dqkvg), static_cast<const float*>(dbias_f32),
        static_cast<const bf*>(z_in), static_cast<const float*>(st_in),
        static_cast<const bf*>(dy_in), seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), L, eps);
    else if (add_res) ta64_b1_bwd_kernel<kBm, false, true, false><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(dqkvg), static_cast<const float*>(dbias_f32),
        static_cast<const bf*>(z_in), static_cast<const float*>(st_in),
        static_cast<const bf*>(dy_in), seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), L, eps);
    else if (add_dz) ta64_b1_bwd_kernel<kBm, false, false, true><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(dqkvg), static_cast<const float*>(dbias_f32),
        static_cast<const bf*>(z_in), static_cast<const float*>(st_in),
        static_cast<const bf*>(dy_in), seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), L, eps);
    else ta64_b1_bwd_kernel<kBm, false, false, false><<<gr, 128, kTaF1Smem, stream>>>(
        static_cast<const bf*>(dqkvg), static_cast<const float*>(dbias_f32),
        static_cast<const bf*>(z_in), static_cast<const float*>(st_in),
        static_cast<const bf*>(dy_in), seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), L, eps);
  }
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_pt_fwd(
    void* stream_v, const void* w_block_ptr, uint8_t add_res, uint8_t save,
    const void* z_in, void* z_out, const uint8_t* seq_mask,
    void* relu_1bit, void* st_in, int L, float eps) {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
  if (tc2_tmpl64_sm90_pt::enabled() && w_block_ptr && z_in && z_out && L > 0 && L <= 2048) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      const Tc2Status st90 = tc2_tmpl64_sm90_pt::launch_fwd_batch(
          stream_v, dev, w_block_ptr, add_res, save, z_in, 0, z_out, 0,
          seq_mask, relu_1bit, 0, st_in, 0, L, 1, eps);
      if (st90 != TC2_ERR_INVALID_ARG) return st90;
    }
  }
#endif
  const int64_t T = static_cast<int64_t>(L) * L;
  const int gr = grid_rows(T);
  auto stream = static_cast<cudaStream_t>(stream_v);
  const Pt64WeightPtrs w = unpack_pt64(
      static_cast<const uint8_t*>(w_block_ptr) + Tmpl64BlockWeightLayout::kPt);
  if (save) {
    if (add_res) pt64_fwd_kernel<kBm, true, true><<<gr, 128, kPt64Smem, stream>>>(
        static_cast<const bf*>(z_in), static_cast<bf*>(z_out),
        static_cast<uint32_t*>(relu_1bit), static_cast<float*>(st_in),
        seq_mask, w.ln_s, w.ln_o, w.w1, w.b1, w.w2, w.b2, T, L, eps);
    else pt64_fwd_kernel<kBm, true, false><<<gr, 128, kPt64Smem, stream>>>(
        static_cast<const bf*>(z_in), static_cast<bf*>(z_out),
        static_cast<uint32_t*>(relu_1bit), static_cast<float*>(st_in),
        seq_mask, w.ln_s, w.ln_o, w.w1, w.b1, w.w2, w.b2, T, L, eps);
  } else {
    if (add_res) pt64_fwd_kernel<kBm, false, true><<<gr, 128, kPt64Smem, stream>>>(
        static_cast<const bf*>(z_in), static_cast<bf*>(z_out), nullptr, nullptr,
        seq_mask, w.ln_s, w.ln_o, w.w1, w.b1, w.w2, w.b2, T, L, eps);
    else pt64_fwd_kernel<kBm, false, false><<<gr, 128, kPt64Smem, stream>>>(
        static_cast<const bf*>(z_in), static_cast<bf*>(z_out), nullptr, nullptr,
        seq_mask, w.ln_s, w.ln_o, w.w1, w.b1, w.w2, w.b2, T, L, eps);
  }
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_pt_bwd(
    void* stream_v, const void* w_block_ptr, uint8_t add_res, uint8_t add_dz,
    const void* z_in, const void* dy_in, void* dz_in, const uint8_t* seq_mask,
    const void* relu_1bit, const void* st_in, int L, float eps) {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
  if (tc2_tmpl64_sm90_pt::enabled() && w_block_ptr && z_in && dy_in && dz_in && relu_1bit &&
      L > 0 && L <= 2048) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      const Tc2Status st90 = tc2_tmpl64_sm90_pt::launch_bwd_batch(
          stream_v, dev, w_block_ptr, add_res, add_dz, z_in, 0, dy_in, 0, dz_in, 0,
          seq_mask, relu_1bit, 0, st_in, 0, L, 1, eps);
      if (st90 != TC2_ERR_INVALID_ARG) return st90;
    }
  }
#endif
  const int64_t T = static_cast<int64_t>(L) * L;
  const int gr = grid_rows(T);
  auto stream = static_cast<cudaStream_t>(stream_v);
  const Pt64WeightPtrs w = unpack_pt64(
      static_cast<const uint8_t*>(w_block_ptr) + Tmpl64BlockWeightLayout::kPt);
  if (add_res && add_dz) pt64_bwd_kernel<kBm, true, true><<<gr, 128, kPt64Smem, stream>>>(
      static_cast<const bf*>(z_in), static_cast<const bf*>(dy_in),
      static_cast<const uint32_t*>(relu_1bit), static_cast<const float*>(st_in),
      seq_mask, w.ln_s, w.w1, w.w2, static_cast<bf*>(dz_in), T, L, eps);
  else if (add_res) pt64_bwd_kernel<kBm, true, false><<<gr, 128, kPt64Smem, stream>>>(
      static_cast<const bf*>(z_in), static_cast<const bf*>(dy_in),
      static_cast<const uint32_t*>(relu_1bit), static_cast<const float*>(st_in),
      seq_mask, w.ln_s, w.w1, w.w2, static_cast<bf*>(dz_in), T, L, eps);
  else if (add_dz) pt64_bwd_kernel<kBm, false, true><<<gr, 128, kPt64Smem, stream>>>(
      static_cast<const bf*>(z_in), static_cast<const bf*>(dy_in),
      static_cast<const uint32_t*>(relu_1bit), static_cast<const float*>(st_in),
      seq_mask, w.ln_s, w.w1, w.w2, static_cast<bf*>(dz_in), T, L, eps);
  else pt64_bwd_kernel<kBm, false, false><<<gr, 128, kPt64Smem, stream>>>(
      static_cast<const bf*>(z_in), static_cast<const bf*>(dy_in),
      static_cast<const uint32_t*>(relu_1bit), static_cast<const float*>(st_in),
      seq_mask, w.ln_s, w.w1, w.w2, static_cast<bf*>(dz_in), T, L, eps);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_ln_fwd(
    void* stream_v, const void* gamma_f32, const void* beta_f32,
    const void* x_in, void* y_out, void* st_out,
    const uint8_t* seq_mask, int L, float eps) {
  const int64_t T = static_cast<int64_t>(L) * L;
  c64_ln_fwd_kernel<<<static_cast<int>((T + 63) / 64), 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(x_in), static_cast<bf*>(y_out), static_cast<float*>(st_out),
      seq_mask, static_cast<const float*>(gamma_f32), static_cast<const float*>(beta_f32), T, L, eps);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_ln_bwd(
    void* stream_v, const void* gamma_f32,
    const void* x_in, const void* dy_in, const void* st_in, void* dx_out,
    const uint8_t* seq_mask, int L) {
  const int64_t T = static_cast<int64_t>(L) * L;
  c64_ln_bwd_kernel<<<static_cast<int>((T + 63) / 64), 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(x_in), static_cast<const bf*>(dy_in), static_cast<const float*>(st_in),
      seq_mask, static_cast<const float*>(gamma_f32), static_cast<bf*>(dx_out), T, L);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_tail_fwd(
    void* stream_v, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    const void* w_tail_ptr, const void* summed_in, void* avg_relu_buf,
    void* gemm_tmp, void* out_128, const uint8_t* seq_mask, int L, int N_tmpl) {
  if (!ws_valid(cublas_ws, cublas_ws_bytes) || N_tmpl <= 0) return TC2_ERR_INVALID_ARG;
  const int64_t T = static_cast<int64_t>(L) * L;
  auto stream = static_cast<cudaStream_t>(stream_v);
  const float inv_nt = 1.0f / static_cast<float>(N_tmpl);
  const int g64 = static_cast<int>((T * 8 + 255) / 256);
  c64_avg_relu_kernel<<<g64, 256, 0, stream>>>(
      static_cast<const bf*>(summed_in), static_cast<bf*>(avg_relu_buf), seq_mask, T, L, inv_nt);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return map_err(e);

  const auto* wt = static_cast<const uint8_t*>(w_tail_ptr);
  const auto* w_lin = reinterpret_cast<const bf*>(wt + Tmpl64TailWeightLayout::kOutW);
  const auto* b_lin = reinterpret_cast<const float*>(wt + Tmpl64TailWeightLayout::kOutB);
  {
    tc2_fj_runtime::ScopedCublasHandle blas(dev, stream, cublas_ws);
    cublasHandle_t h = blas.get();
    if (!h) return TC2_ERR_CUDA;
    if (cublas_rm_gemm_bf16(h, false, false, static_cast<int>(T), kCz, kCt,
                            static_cast<const bf*>(avg_relu_buf), kCt,
                            w_lin, kCz, static_cast<bf*>(gemm_tmp), kCz) != CUBLAS_STATUS_SUCCESS) {
      return TC2_ERR_CUDA;
    }
  }
  const int g128 = static_cast<int>((T * 16 + 255) / 256);
  c64_bias_add_mask_kernel<<<g128, 256, 0, stream>>>(
      static_cast<const bf*>(gemm_tmp), b_lin, static_cast<bf*>(out_128), seq_mask, T, L);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_tail_bwd(
    void* stream_v, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    const void* w_tail_ptr, const void* summed_in, const void* dout_128,
    void* d_relu_buf, void* d_tmpl_out, const uint8_t* seq_mask, int L, int N_tmpl) {
  if (!ws_valid(cublas_ws, cublas_ws_bytes) || N_tmpl <= 0) return TC2_ERR_INVALID_ARG;
  const int64_t T = static_cast<int64_t>(L) * L;
  auto stream = static_cast<cudaStream_t>(stream_v);
  const auto* wt = static_cast<const uint8_t*>(w_tail_ptr);
  const auto* w_lin = reinterpret_cast<const bf*>(wt + Tmpl64TailWeightLayout::kOutW);
  {
    tc2_fj_runtime::ScopedCublasHandle blas(dev, stream, cublas_ws);
    cublasHandle_t h = blas.get();
    if (!h) return TC2_ERR_CUDA;
    // d_relu[T, 64] = dout_128[T, 128] @ w_lin[64, 128]^T
    if (cublas_rm_gemm_bf16(h, false, true, static_cast<int>(T), kCt, kCz,
                            static_cast<const bf*>(dout_128), kCz,
                            w_lin, kCz, static_cast<bf*>(d_relu_buf), kCt) != CUBLAS_STATUS_SUCCESS) {
      return TC2_ERR_CUDA;
    }
  }
  const float inv_nt = 1.0f / static_cast<float>(N_tmpl);
  const int g64 = static_cast<int>((T * 8 + 255) / 256);
  c64_avg_relu_bwd_kernel<<<g64, 256, 0, stream>>>(
      static_cast<const bf*>(summed_in), static_cast<const bf*>(d_relu_buf),
      static_cast<bf*>(d_tmpl_out), seq_mask, T, L, inv_nt);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_add_bf16(
    void* stream_v, const void* a, const void* b, void* out,
    const uint8_t* seq_mask, int L) {
  const int64_t T = static_cast<int64_t>(L) * L;
  const int g = static_cast<int>((T * 8 + 255) / 256);
  c64_add_bf16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(a), static_cast<const bf*>(b), static_cast<bf*>(out), seq_mask, T, L);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_opm_bias_add(
    void* stream_v, const void* z_in, const float* opm_out_b_f32,
    const uint8_t* seq_mask, const uint8_t* extra_msa_mask, uint32_t* dev_err_flag,
    void* z_out, int L, int N_extra, uint8_t use_bf16_denom) {
  const int64_t T = static_cast<int64_t>(L) * L;
  const int g = static_cast<int>((T * 16 + 255) / 256);
  c128_add_opm_bias_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(z_in), opm_out_b_f32, seq_mask, extra_msa_mask, dev_err_flag,
      static_cast<bf*>(z_out), T, L, N_extra, use_bf16_denom ? 1 : 0);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_check_empty_mask(
    void* stream_v, const uint8_t* extra_msa_mask, uint32_t* dev_err_flag,
    uint64_t total_bytes, uint8_t reset_flag) {
  if (!extra_msa_mask || !dev_err_flag || total_bytes == 0 ||
      total_bytes > static_cast<uint64_t>(INT64_MAX) ||
      ((reinterpret_cast<uintptr_t>(dev_err_flag) & 3ULL) != 0ULL) ||
      reset_flag > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  auto stream = static_cast<cudaStream_t>(stream_v);
  // Reset ONCE at forward entry; backward passes reset_flag=0 so forward errors are preserved!
  if (reset_flag) {
    cudaError_t e = cudaMemsetAsync(dev_err_flag, 0, sizeof(uint32_t), stream);
    if (e != cudaSuccess) return map_err(e);
  }
  const int g = static_cast<int>(total_bytes > 65536ULL ? 256ULL : ((total_bytes + 255ULL) / 256ULL));
  c128_check_empty_mask_kernel<<<g, 256, 0, stream>>>(
      extra_msa_mask, dev_err_flag, static_cast<int64_t>(total_bytes));
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_cond_accum_bf16(
    void* stream_v, void* dst, const void* src, const uint32_t* dev_err_flag, uint64_t total_elems) {
  if (total_elems == 0) return TC2_OK;
  if (!dst || !src || total_elems > static_cast<uint64_t>(INT64_MAX)) return TC2_ERR_INVALID_ARG;
  if (dev_err_flag && ((reinterpret_cast<uintptr_t>(dev_err_flag) & 3ULL) != 0ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t u4 = (total_elems + 7ULL) >> 3;
  const uint64_t blocks = (u4 + 255ULL) / 256ULL;
  const int g = static_cast<int>(blocks > 2048ULL ? 2048ULL : (blocks == 0ULL ? 1ULL : blocks));
  c128_cond_accum_bf16_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<bf*>(dst), static_cast<const bf*>(src), dev_err_flag, static_cast<int64_t>(total_elems));
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_gate_on_flag(
    void* stream_v, void* buf, uint64_t bytes, const uint32_t* dev_err_flag) {
  if (!dev_err_flag || ((reinterpret_cast<uintptr_t>(dev_err_flag) & 3ULL) != 0ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (bytes == 0) return TC2_OK;
  if (!buf) return TC2_ERR_INVALID_ARG;
  const uint64_t blocks = (bytes + 4095ULL) / 4096ULL;
  const int g = static_cast<int>(blocks > 2048ULL ? 2048ULL : (blocks == 0ULL ? 1ULL : blocks));
  c128_gate_on_flag_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<uint8_t*>(buf), bytes, dev_err_flag);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_masked_copy_bf16(
    void* stream_v, void* dst, const void* src, const uint8_t* seq_mask, int L) {
  if (!dst || !src || L <= 0) return TC2_ERR_INVALID_ARG;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t total_u4 = T * 8;
  const int g = static_cast<int>((total_u4 + 255) / 256);
  c64_masked_copy_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(src), static_cast<bf*>(dst), seq_mask, T, L);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_c128_pad_pair(
    void* stream_v, const void* src, void* dst, const uint8_t* seq_mask, int L, int Lp) {
  const int64_t total = static_cast<int64_t>(Lp) * Lp;
  c128_pad_pair_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(src), static_cast<bf*>(dst), seq_mask, L, Lp);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_c128_unpad_pair(
    void* stream_v, const void* src, void* dst, const uint8_t* seq_mask, int L, int Lp) {
  const int64_t total = static_cast<int64_t>(L) * L;
  c128_unpad_pair_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(src), static_cast<bf*>(dst), seq_mask, L, Lp);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_c128_pad_mask_keep(
    void* stream_v, const uint8_t* mask_in, uint8_t* mask_out,
    const uint8_t* keep_in, uint8_t* keep_out, int L, int Lp) {
  c128_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      mask_in, mask_out, keep_in, keep_out, L, Lp);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_copy_async(
    void* stream_v, void* dst, const void* src, uint64_t bytes) {
  if (bytes == 0) return TC2_OK;
  return map_err(cudaMemcpyAsync(
      dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice,
      static_cast<cudaStream_t>(stream_v)));
}

Tc2Status tc2_t64_launch_zero_async(
    void* stream_v, void* dst, uint64_t bytes) {
  if (bytes == 0) return TC2_OK;
  return map_err(cudaMemsetAsync(
      dst, 0, static_cast<size_t>(bytes), static_cast<cudaStream_t>(stream_v)));
}

// ===========================================================================
// W4-4 Batched v2 C=64 TemplatePairStack launchers
// ===========================================================================
static inline cublasStatus_t cublas_contract_c64_batched_ptrs(
    cublasHandle_t h, bool op_a_t, bool op_b_t, int L,
    const void* const* op1_arr, const void* const* op2_arr, void* const* c_arr, int batch) {
  const float alpha = 1.0f, beta = 0.0f;
  const cublasOperation_t op1 = op_b_t ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op2 = op_a_t ? CUBLAS_OP_T : CUBLAS_OP_N;
  return cublasGemmBatchedEx(
      h, op1, op2, L, L, L,
      &alpha,
      op1_arr, CUDA_R_16BF, L,
      op2_arr, CUDA_R_16BF, L,
      &beta,
      c_arr, CUDA_R_16BF, L,
      batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

Tc2Status tc2_t64_launch_tm_fwd_batch(
    void* stream_v, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    void* gemm_ptrs_ws, uint64_t gemm_ptrs_bytes,
    const void* w_block_ptr, uint8_t outgoing, uint8_t add_res, uint8_t save,
    const void* z_in, int64_t z_in_t_stride_bf,
    void* z_out, int64_t z_out_t_stride_bf,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_base, int64_t keep_t_stride_u8, const float* kr_ptr,
    void* planes, int64_t planes_b_stride_bf, int64_t planes_t_stride_bf,
    void* tri, int64_t tri_t_stride_bf,
    void* st_in, int64_t st_in_t_stride_f32,
    void* st_out, int64_t st_out_t_stride_f32,
    void* ps, int64_t ps_t_stride_bf,
    void* gs, int64_t gs_t_stride_bf,
    int L, int N_tmpl, float eps_in, float eps_out) {
  if (!ws_valid(cublas_ws, cublas_ws_bytes)) {
    return (!cublas_ws || (reinterpret_cast<uintptr_t>(cublas_ws) & (TC2_CACHE_ALIGN - 1ULL)) != 0ULL)
               ? TC2_ERR_INVALID_ARG
               : TC2_ERR_OOM;
  }
  if (N_tmpl <= 0 || L <= 0) return TC2_ERR_INVALID_ARG;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int gr = grid_rows(T);
  auto stream = static_cast<cudaStream_t>(stream_v);
  const auto* wp = static_cast<const uint8_t*>(w_block_ptr) +
                   (outgoing ? Tmpl64BlockWeightLayout::kTmOut : Tmpl64BlockWeightLayout::kTmIn);
  const Tm64WeightPtrs w = unpack_tm64(wp);

  const dim3 k1g(static_cast<unsigned int>(gr), static_cast<unsigned int>(N_tmpl), 1u);
  if (save) {
    tm64_k1_fwd_v3_kernel<true><<<k1g, 256, kTmK1V3Smem, stream>>>(
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(planes), planes_b_stride_bf, planes_t_stride_bf,
        static_cast<float*>(st_in), st_in_t_stride_f32,
        seq_mask, pair_mask_2d, w.ln_in_s, w.ln_in_o, w.w_proj, w.b_proj, w.w_gate, w.b_gate,
        T, L, eps_in);
  } else {
    tm64_k1_fwd_v3_kernel<false><<<k1g, 256, kTmK1V3Smem, stream>>>(
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(planes), planes_b_stride_bf, planes_t_stride_bf,
        nullptr, 0,
        seq_mask, pair_mask_2d, w.ln_in_s, w.ln_in_o, w.w_proj, w.b_proj, w.w_gate, w.b_gate,
        T, L, eps_in);
  }
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return map_err(e);

  const int64_t c64T = static_cast<int64_t>(kTmH) * T;
  const bool contiguous_all =
      (N_tmpl == 1) ||
      (planes_t_stride_bf == c64T && planes_b_stride_bf == static_cast<int64_t>(N_tmpl) * c64T &&
       tri_t_stride_bf == c64T);
  const uint64_t need_ptr_bytes = static_cast<uint64_t>(3 * kTmH * N_tmpl) * sizeof(void*);
  const bool use_ptr_batched = !contiguous_all && gemm_ptrs_ws != nullptr && gemm_ptrs_bytes >= need_ptr_bytes;

  if (use_ptr_batched) {
    auto* ptr_base = static_cast<uint8_t*>(gemm_ptrs_ws);
    const int total = kTmH * N_tmpl;
    const bf** op1_arr = reinterpret_cast<const bf**>(ptr_base);
    const bf** op2_arr = reinterpret_cast<const bf**>(ptr_base + static_cast<size_t>(total) * sizeof(void*));
    bf** c_arr = reinterpret_cast<bf**>(ptr_base + static_cast<size_t>(2 * total) * sizeof(void*));
    tm64_build_gemm_ptrs_kernel<<<1, 256, 0, stream>>>(
        static_cast<const bf*>(planes), planes_b_stride_bf, planes_t_stride_bf,
        static_cast<bf*>(tri), tri_t_stride_bf,
        op1_arr, op2_arr, c_arr, T, N_tmpl, outgoing);
    if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);
  }

  {
    tc2_fj_runtime::ScopedCublasHandle blas(dev, stream, cublas_ws);
    cublasHandle_t h = blas.get();
    if (!h) return TC2_ERR_CUDA;
    cublasStatus_t cs = CUBLAS_STATUS_SUCCESS;
    if (contiguous_all) {
      const bf* a_pl = static_cast<const bf*>(planes);
      const bf* b_pl = a_pl + planes_b_stride_bf;
      cs = outgoing
               ? cublas_contract_c64(h, false, true, L, a_pl, b_pl, static_cast<bf*>(tri), kTmH * N_tmpl)
               : cublas_contract_c64(h, true, false, L, b_pl, a_pl, static_cast<bf*>(tri), kTmH * N_tmpl);
    } else if (use_ptr_batched) {
      auto* ptr_base = static_cast<uint8_t*>(gemm_ptrs_ws);
      const int total = kTmH * N_tmpl;
      const void* const* op1_arr = reinterpret_cast<const void* const*>(ptr_base);
      const void* const* op2_arr = reinterpret_cast<const void* const*>(ptr_base + static_cast<size_t>(total) * sizeof(void*));
      void* const* c_arr = reinterpret_cast<void* const*>(ptr_base + static_cast<size_t>(2 * total) * sizeof(void*));
      cs = outgoing
               ? cublas_contract_c64_batched_ptrs(h, false, true, L, op1_arr, op2_arr, c_arr, total)
               : cublas_contract_c64_batched_ptrs(h, true, false, L, op1_arr, op2_arr, c_arr, total);
    } else {
      for (int ti = 0; ti < N_tmpl && cs == CUBLAS_STATUS_SUCCESS; ++ti) {
        const bf* a_pl = static_cast<const bf*>(planes) + static_cast<int64_t>(ti) * planes_t_stride_bf;
        const bf* b_pl = a_pl + planes_b_stride_bf;
        bf* c_pl = static_cast<bf*>(tri) + static_cast<int64_t>(ti) * tri_t_stride_bf;
        cs = outgoing
                 ? cublas_contract_c64(h, false, true, L, a_pl, b_pl, c_pl, kTmH)
                 : cublas_contract_c64(h, true, false, L, b_pl, a_pl, c_pl, kTmH);
      }
    }
    if (cs != CUBLAS_STATUS_SUCCESS) return TC2_ERR_CUDA;
  }

  const bool has_drop = (keep_base != nullptr && kr_ptr != nullptr);
  const float* st_in_r = save ? static_cast<const float*>(st_in) : nullptr;
  if (save) {
    if (add_res && has_drop) {
      tm64_k3_fwd_v2_kernel<true, true, true><<<gr, 256, kTmK3V2Smem, stream>>>(
          static_cast<const bf*>(tri), tri_t_stride_bf,
          static_cast<const bf*>(z_in), z_in_t_stride_bf,
          static_cast<bf*>(z_out), z_out_t_stride_bf,
          static_cast<bf*>(ps), ps_t_stride_bf,
          static_cast<bf*>(gs), gs_t_stride_bf,
          static_cast<float*>(st_out), st_out_t_stride_f32,
          st_in_r, st_in_t_stride_f32,
          seq_mask, keep_base, keep_t_stride_u8, kr_ptr,
          w.ln_in_s, w.ln_in_o, w.ln_c_s, w.ln_c_o,
          w.w_out, w.b_out, w.w_go, w.b_go, T, L, N_tmpl, eps_in, eps_out);
    } else if (add_res) {
      tm64_k3_fwd_v2_kernel<true, true, false><<<gr, 256, kTmK3V2Smem, stream>>>(
          static_cast<const bf*>(tri), tri_t_stride_bf,
          static_cast<const bf*>(z_in), z_in_t_stride_bf,
          static_cast<bf*>(z_out), z_out_t_stride_bf,
          static_cast<bf*>(ps), ps_t_stride_bf,
          static_cast<bf*>(gs), gs_t_stride_bf,
          static_cast<float*>(st_out), st_out_t_stride_f32,
          st_in_r, st_in_t_stride_f32,
          seq_mask, nullptr, 0, nullptr,
          w.ln_in_s, w.ln_in_o, w.ln_c_s, w.ln_c_o,
          w.w_out, w.b_out, w.w_go, w.b_go, T, L, N_tmpl, eps_in, eps_out);
    } else {
      tm64_k3_fwd_v2_kernel<true, false, false><<<gr, 256, kTmK3V2Smem, stream>>>(
          static_cast<const bf*>(tri), tri_t_stride_bf,
          static_cast<const bf*>(z_in), z_in_t_stride_bf,
          static_cast<bf*>(z_out), z_out_t_stride_bf,
          static_cast<bf*>(ps), ps_t_stride_bf,
          static_cast<bf*>(gs), gs_t_stride_bf,
          static_cast<float*>(st_out), st_out_t_stride_f32,
          st_in_r, st_in_t_stride_f32,
          seq_mask, nullptr, 0, nullptr,
          w.ln_in_s, w.ln_in_o, w.ln_c_s, w.ln_c_o,
          w.w_out, w.b_out, w.w_go, w.b_go, T, L, N_tmpl, eps_in, eps_out);
    }
  } else {
    if (add_res && has_drop) {
      tm64_k3_fwd_v2_kernel<false, true, true><<<gr, 256, kTmK3V2Smem, stream>>>(
          static_cast<const bf*>(tri), tri_t_stride_bf,
          static_cast<const bf*>(z_in), z_in_t_stride_bf,
          static_cast<bf*>(z_out), z_out_t_stride_bf,
          nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0,
          seq_mask, keep_base, keep_t_stride_u8, kr_ptr,
          w.ln_in_s, w.ln_in_o, w.ln_c_s, w.ln_c_o,
          w.w_out, w.b_out, w.w_go, w.b_go, T, L, N_tmpl, eps_in, eps_out);
    } else if (add_res) {
      tm64_k3_fwd_v2_kernel<false, true, false><<<gr, 256, kTmK3V2Smem, stream>>>(
          static_cast<const bf*>(tri), tri_t_stride_bf,
          static_cast<const bf*>(z_in), z_in_t_stride_bf,
          static_cast<bf*>(z_out), z_out_t_stride_bf,
          nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0,
          seq_mask, nullptr, 0, nullptr,
          w.ln_in_s, w.ln_in_o, w.ln_c_s, w.ln_c_o,
          w.w_out, w.b_out, w.w_go, w.b_go, T, L, N_tmpl, eps_in, eps_out);
    } else {
      tm64_k3_fwd_v2_kernel<false, false, false><<<gr, 256, kTmK3V2Smem, stream>>>(
          static_cast<const bf*>(tri), tri_t_stride_bf,
          static_cast<const bf*>(z_in), z_in_t_stride_bf,
          static_cast<bf*>(z_out), z_out_t_stride_bf,
          nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0,
          seq_mask, nullptr, 0, nullptr,
          w.ln_in_s, w.ln_in_o, w.ln_c_s, w.ln_c_o,
          w.w_out, w.b_out, w.w_go, w.b_go, T, L, N_tmpl, eps_in, eps_out);
    }
  }
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_tm_bwd_batch(
    void* stream_v, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    const void* w_block_ptr, uint8_t outgoing, uint8_t add_res, uint8_t add_dz,
    const void* z_in, int64_t z_in_t_stride_bf,
    const void* dy_in, int64_t dy_t_stride_bf,
    void* dz_in, int64_t dz_t_stride_bf,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_base, int64_t keep_t_stride_u8, const float* kr_ptr,
    const void* planes, int64_t planes_b_stride_bf, int64_t planes_t_stride_bf,
    const void* tri, int64_t tri_t_stride_bf,
    const void* st_in, int64_t st_in_t_stride_f32,
    const void* st_out, int64_t st_out_t_stride_f32,
    const void* ps, int64_t ps_t_stride_bf,
    const void* gs, int64_t gs_t_stride_bf,
    void* d_tri, void* d_lnx_g, void* d_planes, void* planes_san,
    int L, int N_tmpl, float eps_in, float eps_out, uint8_t skip_sanitize) {
  if (!ws_valid(cublas_ws, cublas_ws_bytes)) {
    return (!cublas_ws || (reinterpret_cast<uintptr_t>(cublas_ws) & (TC2_CACHE_ALIGN - 1ULL)) != 0ULL)
               ? TC2_ERR_INVALID_ARG
               : TC2_ERR_OOM;
  }
  if (!planes_san || N_tmpl <= 0 || L <= 0) return TC2_ERR_INVALID_ARG;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t c64T = static_cast<int64_t>(kTmH) * T;
  const int64_t san_b_stride = static_cast<int64_t>(N_tmpl) * c64T;
  const int gr = grid_rows(T);
  auto stream = static_cast<cudaStream_t>(stream_v);
  const auto* wp = static_cast<const uint8_t*>(w_block_ptr) +
                   (outgoing ? Tmpl64BlockWeightLayout::kTmOut : Tmpl64BlockWeightLayout::kTmIn);
  const Tm64WeightPtrs w = unpack_tm64(wp);
  const bool has_drop = (keep_base != nullptr && kr_ptr != nullptr);

  if (has_drop) {
    tm64_bwd_a_v2_kernel<true><<<gr, 256, kTmBwdAV2Smem, stream>>>(
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        static_cast<const bf*>(ps), ps_t_stride_bf,
        static_cast<const bf*>(gs), gs_t_stride_bf,
        static_cast<const bf*>(tri), tri_t_stride_bf,
        static_cast<const float*>(st_out), st_out_t_stride_f32,
        seq_mask, keep_base, keep_t_stride_u8, kr_ptr,
        w.ln_c_s, w.w_out, w.w_go,
        static_cast<bf*>(d_tri), c64T,
        static_cast<bf*>(d_lnx_g), c64T,
        T, L, N_tmpl, eps_out);
  } else {
    tm64_bwd_a_v2_kernel<false><<<gr, 256, kTmBwdAV2Smem, stream>>>(
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        static_cast<const bf*>(ps), ps_t_stride_bf,
        static_cast<const bf*>(gs), gs_t_stride_bf,
        static_cast<const bf*>(tri), tri_t_stride_bf,
        static_cast<const float*>(st_out), st_out_t_stride_f32,
        seq_mask, nullptr, 0, nullptr,
        w.ln_c_s, w.w_out, w.w_go,
        static_cast<bf*>(d_tri), c64T,
        static_cast<bf*>(d_lnx_g), c64T,
        T, L, N_tmpl, eps_out);
  }
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return map_err(e);

  // Skip sanitize/repack ONLY when caller guarantees private internal replay_buf already in [2, nt, 64, T] layout.
  const bool do_skip_san = (skip_sanitize != 0u) &&
      (planes_t_stride_bf == c64T && planes_b_stride_bf == san_b_stride);
  const void* san_ptr = do_skip_san ? planes : planes_san;
  if (!do_skip_san) {
    const bool vec_san = tmpl_w12_opt_enabled() &&
        ((T & 7LL) == 0LL) &&
        ((c64T & 7LL) == 0LL) &&
        ((san_b_stride & 7LL) == 0LL) &&
        ((planes_t_stride_bf & 7LL) == 0LL) &&
        ((planes_b_stride_bf & 7LL) == 0LL) &&
        ((reinterpret_cast<uintptr_t>(planes) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(planes_san) & 15ULL) == 0ULL);
    if (vec_san) {
      const dim3 san_grid(static_cast<unsigned int>(((T >> 3) + 255) / 256), 16u, static_cast<unsigned int>(N_tmpl));
      tm64_sanitize_planes_batch_v4_kernel<<<san_grid, 256, 0, stream>>>(
          static_cast<const bf*>(planes), planes_b_stride_bf, planes_t_stride_bf,
          static_cast<bf*>(planes_san), san_b_stride, c64T,
          seq_mask, pair_mask_2d, T, L);
    } else {
      const dim3 san_grid(static_cast<unsigned int>((T + 255) / 256), 16u, static_cast<unsigned int>(N_tmpl));
      tm64_sanitize_planes_batch_kernel<<<san_grid, 256, 0, stream>>>(
          static_cast<const bf*>(planes), planes_b_stride_bf, planes_t_stride_bf,
          static_cast<bf*>(planes_san), san_b_stride, c64T,
          seq_mask, pair_mask_2d, T, L);
    }
    if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);
  }

  {
    tc2_fj_runtime::ScopedCublasHandle blas(dev, stream, cublas_ws);
    cublasHandle_t h = blas.get();
    if (!h) return TC2_ERR_CUDA;
    const bf* a_pl = static_cast<const bf*>(san_ptr);
    const bf* b_pl = a_pl + san_b_stride;
    const bf* dt_pl = static_cast<const bf*>(d_tri);
    bf* da_pl = static_cast<bf*>(d_planes);
    bf* db_pl = da_pl + san_b_stride;
    const int batch = kTmH * N_tmpl;
    cublasStatus_t cs1, cs2;
    if (outgoing) {
      cs1 = cublas_contract_c64(h, false, false, L, dt_pl, b_pl, da_pl, batch);
      cs2 = cublas_contract_c64(h, true, false, L, dt_pl, a_pl, db_pl, batch);
    } else {
      cs1 = cublas_contract_c64(h, false, false, L, b_pl, dt_pl, da_pl, batch);
      cs2 = cublas_contract_c64(h, false, true, L, a_pl, dt_pl, db_pl, batch);
    }
    if (cs1 != CUBLAS_STATUS_SUCCESS || cs2 != CUBLAS_STATUS_SUCCESS) return TC2_ERR_CUDA;
  }

  const dim3 bgrid(static_cast<unsigned int>(gr), static_cast<unsigned int>(N_tmpl), 1u);
  if (add_res && add_dz) {
    tm64_bwd_b_v2_kernel<true, true><<<bgrid, 256, kTmBwdBV2Smem, stream>>>(
        static_cast<const bf*>(d_planes), san_b_stride, c64T,
        static_cast<const bf*>(d_lnx_g), c64T,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<const float*>(st_in), st_in_t_stride_f32,
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        seq_mask, pair_mask_2d,
        w.ln_in_s, w.ln_in_o, w.w_proj, w.b_proj, w.w_gate, w.b_gate,
        static_cast<bf*>(dz_in), dz_t_stride_bf, T, L, eps_in);
  } else if (add_res) {
    tm64_bwd_b_v2_kernel<true, false><<<bgrid, 256, kTmBwdBV2Smem, stream>>>(
        static_cast<const bf*>(d_planes), san_b_stride, c64T,
        static_cast<const bf*>(d_lnx_g), c64T,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<const float*>(st_in), st_in_t_stride_f32,
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        seq_mask, pair_mask_2d,
        w.ln_in_s, w.ln_in_o, w.w_proj, w.b_proj, w.w_gate, w.b_gate,
        static_cast<bf*>(dz_in), dz_t_stride_bf, T, L, eps_in);
  } else if (add_dz) {
    tm64_bwd_b_v2_kernel<false, true><<<bgrid, 256, kTmBwdBV2Smem, stream>>>(
        static_cast<const bf*>(d_planes), san_b_stride, c64T,
        static_cast<const bf*>(d_lnx_g), c64T,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<const float*>(st_in), st_in_t_stride_f32,
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        seq_mask, pair_mask_2d,
        w.ln_in_s, w.ln_in_o, w.w_proj, w.b_proj, w.w_gate, w.b_gate,
        static_cast<bf*>(dz_in), dz_t_stride_bf, T, L, eps_in);
  } else {
    tm64_bwd_b_v2_kernel<false, false><<<bgrid, 256, kTmBwdBV2Smem, stream>>>(
        static_cast<const bf*>(d_planes), san_b_stride, c64T,
        static_cast<const bf*>(d_lnx_g), c64T,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<const float*>(st_in), st_in_t_stride_f32,
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        seq_mask, pair_mask_2d,
        w.ln_in_s, w.ln_in_o, w.w_proj, w.b_proj, w.w_gate, w.b_gate,
        static_cast<bf*>(dz_in), dz_t_stride_bf, T, L, eps_in);
  }
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_ta_fwd_batch(
    void* stream_v, const void* w_block_ptr, uint8_t ending, uint8_t add_res, uint8_t save,
    const void* z_in, int64_t z_in_t_stride_bf,
    void* z_out, int64_t z_out_t_stride_bf,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_base, int64_t keep_t_stride_u8, const float* kr_ptr,
    void* qkvg, int64_t qkvg_t_stride_bf,
    void* bias, int64_t bias_t_stride_bf,
    void* o_buf, int64_t o_t_stride_bf,
    void* lse, int64_t lse_t_stride_f32,
    void* st_in, int64_t st_in_t_stride_f32,
    int L, int N_tmpl, float eps) {
  if (N_tmpl <= 0 || L <= 0) return TC2_ERR_INVALID_ARG;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int gr = grid_rows(T);
  auto stream = static_cast<cudaStream_t>(stream_v);
  const auto* wp = static_cast<const uint8_t*>(w_block_ptr) +
                   (ending ? Tmpl64BlockWeightLayout::kTaEnd : Tmpl64BlockWeightLayout::kTaStart);
  const Ta64WeightPtrs w = unpack_ta64(wp);
  const bool align8 = ((L % 8) == 0);
  const bool has_drop = (keep_base != nullptr && kr_ptr != nullptr);

  const dim3 f1g(static_cast<unsigned int>(gr), static_cast<unsigned int>(N_tmpl), 1u);
  if (ending) {
    if (save) ta64_f1_fwd_v3_kernel<true, true><<<f1g, 256, kTaF1V3Smem, stream>>>(
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<bf*>(bias), bias_t_stride_bf,
        static_cast<float*>(st_in), st_in_t_stride_f32,
        seq_mask, w.ln_s, w.ln_o, w.w_qkvg, w.w_b, L, eps);
    else ta64_f1_fwd_v3_kernel<true, false><<<f1g, 256, kTaF1V3Smem, stream>>>(
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<bf*>(bias), bias_t_stride_bf,
        nullptr, 0,
        seq_mask, w.ln_s, w.ln_o, w.w_qkvg, w.w_b, L, eps);
  } else {
    if (save) ta64_f1_fwd_v3_kernel<false, true><<<f1g, 256, kTaF1V3Smem, stream>>>(
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<bf*>(bias), bias_t_stride_bf,
        static_cast<float*>(st_in), st_in_t_stride_f32,
        seq_mask, w.ln_s, w.ln_o, w.w_qkvg, w.w_b, L, eps);
    else ta64_f1_fwd_v3_kernel<false, false><<<f1g, 256, kTaF1V3Smem, stream>>>(
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<bf*>(bias), bias_t_stride_bf,
        nullptr, 0,
        seq_mask, w.ln_s, w.ln_o, w.w_qkvg, w.w_b, L, eps);
  }
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return map_err(e);

  // W16-HF-PERF: Gate fused TA64 F2+F3 on (L % 8) == 0; unpadded L % 8 != 0 (e.g. TMPL64_PAD8=0
  // at L=700) diverges (dL=0.6214, kab=2.962 A) and falls back cleanly to exact unfused path.
  if (align8 && t64_ta_f2f3_enabled()) {
    const dim3 g32(static_cast<unsigned int>((L + 31) / 32), static_cast<unsigned int>(L), static_cast<unsigned int>(N_tmpl));
    auto launch_f2f3 = [&](auto end_tag, auto save_tag, auto res_tag, auto drop_tag, auto aln_tag) {
      constexpr bool kEnd = decltype(end_tag)::value;
      constexpr bool kSave = decltype(save_tag)::value;
      constexpr bool kRes = decltype(res_tag)::value;
      constexpr bool kDrop = decltype(drop_tag)::value;
      constexpr bool kAln = decltype(aln_tag)::value;
      ta64_attn_fwd_f2f3_bq32_kernel<kEnd, kSave, kRes, kDrop, kAln><<<g32, 256, kTaF2F3Bq32Smem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          static_cast<const bf*>(z_in), z_in_t_stride_bf,
          static_cast<bf*>(z_out), z_out_t_stride_bf,
          seq_mask, pair_mask_2d,
          kDrop ? keep_base : nullptr, kDrop ? keep_t_stride_u8 : 0, kDrop ? kr_ptr : nullptr,
          w.b_g, w.w_o, w.b_o,
          kSave ? static_cast<bf*>(o_buf) : nullptr, kSave ? o_t_stride_bf : 0,
          kSave ? static_cast<float*>(lse) : nullptr, kSave ? lse_t_stride_f32 : 0, L);
    };
    auto d_aln = [&](auto e_t, auto s_t, auto r_t, auto d_t) {
      if (align8) launch_f2f3(e_t, s_t, r_t, d_t, std::true_type{});
      else        launch_f2f3(e_t, s_t, r_t, d_t, std::false_type{});
    };
    auto d_rd = [&](auto e_t, auto s_t) {
      if (add_res && has_drop) d_aln(e_t, s_t, std::true_type{}, std::true_type{});
      else if (add_res)        d_aln(e_t, s_t, std::true_type{}, std::false_type{});
      else                     d_aln(e_t, s_t, std::false_type{}, std::false_type{});
    };
    auto d_s = [&](auto e_t) {
      if (save) d_rd(e_t, std::true_type{});
      else      d_rd(e_t, std::false_type{});
    };
    if (ending) d_s(std::true_type{});
    else        d_s(std::false_type{});
    return map_err(cudaGetLastError());
  }

  if (tmpl_w12_opt_enabled() && (!align8 || L <= 512)) {
    const dim3 agrid32(static_cast<unsigned int>((L + 31) / 32), static_cast<unsigned int>(L), static_cast<unsigned int>(N_tmpl));
    if (ending) {
      if (save && align8) ta64_attn_fwd_bq32_v4_kernel<true, true, true><<<agrid32, 256, kTaFwdBq32V4Smem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(o_buf), o_t_stride_bf,
          static_cast<float*>(lse), lse_t_stride_f32, L);
      else if (save && !align8) ta64_attn_fwd_bq32_v4_kernel<true, true, false><<<agrid32, 256, kTaFwdBq32V4Smem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(o_buf), o_t_stride_bf,
          static_cast<float*>(lse), lse_t_stride_f32, L);
      else if (!save && align8) ta64_attn_fwd_bq32_v4_kernel<true, false, true><<<agrid32, 256, kTaFwdBq32V4Smem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(o_buf), o_t_stride_bf, nullptr, 0, L);
      else ta64_attn_fwd_bq32_v4_kernel<true, false, false><<<agrid32, 256, kTaFwdBq32V4Smem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(o_buf), o_t_stride_bf, nullptr, 0, L);
    } else {
      if (save && align8) ta64_attn_fwd_bq32_v4_kernel<false, true, true><<<agrid32, 256, kTaFwdBq32V4Smem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(o_buf), o_t_stride_bf,
          static_cast<float*>(lse), lse_t_stride_f32, L);
      else if (save && !align8) ta64_attn_fwd_bq32_v4_kernel<false, true, false><<<agrid32, 256, kTaFwdBq32V4Smem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(o_buf), o_t_stride_bf,
          static_cast<float*>(lse), lse_t_stride_f32, L);
      else if (!save && align8) ta64_attn_fwd_bq32_v4_kernel<false, false, true><<<agrid32, 256, kTaFwdBq32V4Smem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(o_buf), o_t_stride_bf, nullptr, 0, L);
      else ta64_attn_fwd_bq32_v4_kernel<false, false, false><<<agrid32, 256, kTaFwdBq32V4Smem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(o_buf), o_t_stride_bf, nullptr, 0, L);
    }
  } else {
  const dim3 agrid(static_cast<unsigned int>((L + 63) / 64), static_cast<unsigned int>(L), static_cast<unsigned int>(N_tmpl));
  if (ending) {
    if (save && align8) ta64_attn_fwd_4h_v3_kernel<true, true, true><<<agrid, 256, kTaFwd4hV3Smem, stream>>>(
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(bias), bias_t_stride_bf,
        seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), o_t_stride_bf,
        static_cast<float*>(lse), lse_t_stride_f32, L);
    else if (save && !align8) ta64_attn_fwd_4h_v3_kernel<true, true, false><<<agrid, 256, kTaFwd4hV3Smem, stream>>>(
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(bias), bias_t_stride_bf,
        seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), o_t_stride_bf,
        static_cast<float*>(lse), lse_t_stride_f32, L);
    else if (!save && align8) ta64_attn_fwd_4h_v3_kernel<true, false, true><<<agrid, 256, kTaFwd4hV3Smem, stream>>>(
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(bias), bias_t_stride_bf,
        seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), o_t_stride_bf, nullptr, 0, L);
    else ta64_attn_fwd_4h_v3_kernel<true, false, false><<<agrid, 256, kTaFwd4hV3Smem, stream>>>(
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(bias), bias_t_stride_bf,
        seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), o_t_stride_bf, nullptr, 0, L);
  } else {
    if (save && align8) ta64_attn_fwd_4h_v3_kernel<false, true, true><<<agrid, 256, kTaFwd4hV3Smem, stream>>>(
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(bias), bias_t_stride_bf,
        seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), o_t_stride_bf,
        static_cast<float*>(lse), lse_t_stride_f32, L);
    else if (save && !align8) ta64_attn_fwd_4h_v3_kernel<false, true, false><<<agrid, 256, kTaFwd4hV3Smem, stream>>>(
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(bias), bias_t_stride_bf,
        seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), o_t_stride_bf,
        static_cast<float*>(lse), lse_t_stride_f32, L);
    else if (!save && align8) ta64_attn_fwd_4h_v3_kernel<false, false, true><<<agrid, 256, kTaFwd4hV3Smem, stream>>>(
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(bias), bias_t_stride_bf,
        seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), o_t_stride_bf, nullptr, 0, L);
    else ta64_attn_fwd_4h_v3_kernel<false, false, false><<<agrid, 256, kTaFwd4hV3Smem, stream>>>(
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(bias), bias_t_stride_bf,
        seq_mask, pair_mask_2d,
        static_cast<bf*>(o_buf), o_t_stride_bf, nullptr, 0, L);
  }
  }
  if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);

  if (ending) {
    if (add_res && has_drop) ta64_f3_fwd_v2_kernel<true, true, true><<<gr, 256, kTaF3V2Smem, stream>>>(
        static_cast<const bf*>(o_buf), o_t_stride_bf,
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(z_out), z_out_t_stride_bf,
        seq_mask, keep_base, keep_t_stride_u8, kr_ptr, w.b_g, w.w_o, w.b_o, L, N_tmpl);
    else if (add_res) ta64_f3_fwd_v2_kernel<true, true, false><<<gr, 256, kTaF3V2Smem, stream>>>(
        static_cast<const bf*>(o_buf), o_t_stride_bf,
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(z_out), z_out_t_stride_bf,
        seq_mask, nullptr, 0, nullptr, w.b_g, w.w_o, w.b_o, L, N_tmpl);
    else ta64_f3_fwd_v2_kernel<true, false, false><<<gr, 256, kTaF3V2Smem, stream>>>(
        static_cast<const bf*>(o_buf), o_t_stride_bf,
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(z_out), z_out_t_stride_bf,
        seq_mask, nullptr, 0, nullptr, w.b_g, w.w_o, w.b_o, L, N_tmpl);
  } else {
    if (add_res && has_drop) ta64_f3_fwd_v2_kernel<false, true, true><<<gr, 256, kTaF3V2Smem, stream>>>(
        static_cast<const bf*>(o_buf), o_t_stride_bf,
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(z_out), z_out_t_stride_bf,
        seq_mask, keep_base, keep_t_stride_u8, kr_ptr, w.b_g, w.w_o, w.b_o, L, N_tmpl);
    else if (add_res) ta64_f3_fwd_v2_kernel<false, true, false><<<gr, 256, kTaF3V2Smem, stream>>>(
        static_cast<const bf*>(o_buf), o_t_stride_bf,
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(z_out), z_out_t_stride_bf,
        seq_mask, nullptr, 0, nullptr, w.b_g, w.w_o, w.b_o, L, N_tmpl);
    else ta64_f3_fwd_v2_kernel<false, false, false><<<gr, 256, kTaF3V2Smem, stream>>>(
        static_cast<const bf*>(o_buf), o_t_stride_bf,
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(z_out), z_out_t_stride_bf,
        seq_mask, nullptr, 0, nullptr, w.b_g, w.w_o, w.b_o, L, N_tmpl);
  }
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_ta_bwd_batch(
    void* stream_v, const void* w_block_ptr, uint8_t ending, uint8_t add_res, uint8_t add_dz,
    const void* z_in, int64_t z_in_t_stride_bf,
    const void* dy_in, int64_t dy_t_stride_bf,
    void* dz_in, int64_t dz_t_stride_bf,
    const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const uint8_t* keep_base, int64_t keep_t_stride_u8, const float* kr_ptr,
    const void* qkvg, int64_t qkvg_t_stride_bf,
    const void* bias, int64_t bias_t_stride_bf,
    const void* o_buf, int64_t o_t_stride_bf,
    const void* lse, int64_t lse_t_stride_f32,
    const void* st_in, int64_t st_in_t_stride_f32,
    void* dqkvg, void* do_buf, void* delta, void* dbias_f32,
    int L, int N_tmpl, float eps, void* dq_f32) {
  if (N_tmpl <= 0 || L <= 0) return TC2_ERR_INVALID_ARG;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t c64T = static_cast<int64_t>(kCt) * T;
  const int64_t c256T = static_cast<int64_t>(4 * kCt) * T;
  const int64_t c4T = static_cast<int64_t>(kHeads) * T;
  const int gr = grid_rows(T);
  auto stream = static_cast<cudaStream_t>(stream_v);
  const auto* wp = static_cast<const uint8_t*>(w_block_ptr) +
                   (ending ? Tmpl64BlockWeightLayout::kTaEnd : Tmpl64BlockWeightLayout::kTaStart);
  const Ta64WeightPtrs w = unpack_ta64(wp);
  const bool align8 = ((L % 8) == 0);
  const bool has_drop = (keep_base != nullptr && kr_ptr != nullptr);
  const bool use_fused = (dq_f32 != nullptr);
  bool allow_1pass = false;
  {
    int dev = 0;
    const bool got_dev = (cudaGetDevice(&dev) == cudaSuccess);
    allow_1pass = got_dev ? t64_ta_1pass_enabled(dev) : t64_ta_1pass_enabled(-1);
  }
  const bool use_1pass = allow_1pass && (use_fused || (L >= 4 && (L & 1) == 0));

  if (use_1pass) {
    cudaError_t e = cudaMemsetAsync(
        dbias_f32, 0, static_cast<size_t>(N_tmpl) * static_cast<size_t>(c4T) * sizeof(float), stream);
    if (e != cudaSuccess) return map_err(e);

    const int nb1p = t64_ta_1pass_nb();
    auto launch_b3_chunk = [&](int64_t r_off, int64_t r_end, bf* dqk_c, int64_t dqk_s, float* dqf_c, int64_t dqf_s) {
      const int gr_c = static_cast<int>(((r_end - r_off) + 63) / 64);
      if (ending) {
        if (has_drop) ta64_b3_bwd_chunk_kernel<true, true><<<gr_c, 256, kTaF3V2Smem, stream>>>(
            static_cast<const bf*>(dy_in), dy_t_stride_bf, static_cast<const bf*>(o_buf), o_t_stride_bf,
            static_cast<const bf*>(qkvg), qkvg_t_stride_bf, seq_mask, keep_base, keep_t_stride_u8, kr_ptr,
            w.b_g, w.w_o, static_cast<bf*>(do_buf), c64T, dqk_c, dqk_s,
            static_cast<float*>(delta), c4T, dqf_c, dqf_s, r_off, r_end, L, N_tmpl);
        else ta64_b3_bwd_chunk_kernel<true, false><<<gr_c, 256, kTaF3V2Smem, stream>>>(
            static_cast<const bf*>(dy_in), dy_t_stride_bf, static_cast<const bf*>(o_buf), o_t_stride_bf,
            static_cast<const bf*>(qkvg), qkvg_t_stride_bf, seq_mask, nullptr, 0, nullptr,
            w.b_g, w.w_o, static_cast<bf*>(do_buf), c64T, dqk_c, dqk_s,
            static_cast<float*>(delta), c4T, dqf_c, dqf_s, r_off, r_end, L, N_tmpl);
      } else {
        if (has_drop) ta64_b3_bwd_chunk_kernel<false, true><<<gr_c, 256, kTaF3V2Smem, stream>>>(
            static_cast<const bf*>(dy_in), dy_t_stride_bf, static_cast<const bf*>(o_buf), o_t_stride_bf,
            static_cast<const bf*>(qkvg), qkvg_t_stride_bf, seq_mask, keep_base, keep_t_stride_u8, kr_ptr,
            w.b_g, w.w_o, static_cast<bf*>(do_buf), c64T, dqk_c, dqk_s,
            static_cast<float*>(delta), c4T, dqf_c, dqf_s, r_off, r_end, L, N_tmpl);
        else ta64_b3_bwd_chunk_kernel<false, false><<<gr_c, 256, kTaF3V2Smem, stream>>>(
            static_cast<const bf*>(dy_in), dy_t_stride_bf, static_cast<const bf*>(o_buf), o_t_stride_bf,
            static_cast<const bf*>(qkvg), qkvg_t_stride_bf, seq_mask, nullptr, 0, nullptr,
            w.b_g, w.w_o, static_cast<bf*>(do_buf), c64T, dqk_c, dqk_s,
            static_cast<float*>(delta), c4T, dqf_c, dqf_s, r_off, r_end, L, N_tmpl);
      }
    };
    auto launch_1pass_chunk = [&](int b_start, int b_cnt, bf* dqk_c, int64_t dqk_s, float* dqf_c, int64_t dqf_s) {
      const int eff_nb = (nb1p == 1) ? 1 : 2;
      const dim3 fg(static_cast<unsigned int>((L + 127) / 128),
                    static_cast<unsigned int>((b_cnt + eff_nb - 1) / eff_nb),
                    static_cast<unsigned int>(N_tmpl * kHeads));
      auto go = [&](auto end_t, auto aln_t) {
        constexpr bool kEnd = decltype(end_t)::value;
        constexpr bool kAln = decltype(aln_t)::value;
        if (eff_nb == 1) {
          ta64_attn_bwd_1pass_1h_bk128_kernel<kEnd, kAln, 1><<<fg, 256, kTa1Pass1hBk128Smem, stream>>>(
              static_cast<const bf*>(qkvg), qkvg_t_stride_bf, static_cast<const bf*>(do_buf), c64T,
              static_cast<const bf*>(bias), bias_t_stride_bf, static_cast<const float*>(lse), lse_t_stride_f32,
              static_cast<const float*>(delta), c4T, seq_mask, pair_mask_2d,
              dqf_c, dqf_s, dqk_c, dqk_s, static_cast<float*>(dbias_f32), c4T, b_start, b_cnt, L);
        } else {
          ta64_attn_bwd_1pass_1h_bk128_kernel<kEnd, kAln, 2><<<fg, 256, kTa1Pass1hBk128Smem, stream>>>(
              static_cast<const bf*>(qkvg), qkvg_t_stride_bf, static_cast<const bf*>(do_buf), c64T,
              static_cast<const bf*>(bias), bias_t_stride_bf, static_cast<const float*>(lse), lse_t_stride_f32,
              static_cast<const float*>(delta), c4T, seq_mask, pair_mask_2d,
              dqf_c, dqf_s, dqk_c, dqk_s, static_cast<float*>(dbias_f32), c4T, b_start, b_cnt, L);
        }
      };
      if (ending && align8) go(std::true_type{}, std::true_type{});
      else if (ending)      go(std::true_type{}, std::false_type{});
      else if (align8)      go(std::false_type{}, std::true_type{});
      else                  go(std::false_type{}, std::false_type{});
    };
    auto launch_b1_chunk = [&](int64_t r_off, int64_t r_end, const bf* dqk_c, int64_t dqk_s, const float* dqf_c, int64_t dqf_s) {
      const int gr_c = static_cast<int>(((r_end - r_off) + 63) / 64);
      const dim3 bg(static_cast<unsigned int>(gr_c), static_cast<unsigned int>(N_tmpl), 1u);
      auto go = [&](auto end_t, auto res_t, auto dz_t) {
        constexpr bool kEnd = decltype(end_t)::value;
        constexpr bool kRes = decltype(res_t)::value;
        constexpr bool kDz = decltype(dz_t)::value;
        ta64_b1_bwd_chunk_kernel<kEnd, kRes, kDz><<<bg, 256, kTaB1V2Smem, stream>>>(
            dqk_c, dqk_s, static_cast<const float*>(dbias_f32), c4T,
            static_cast<const bf*>(z_in), z_in_t_stride_bf,
            static_cast<const float*>(st_in), st_in_t_stride_f32,
            static_cast<const bf*>(dy_in), dy_t_stride_bf,
            seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), dz_t_stride_bf,
            L, dqf_c, dqf_s, r_off, r_end);
      };
      auto drd = [&](auto e_t) {
        if (add_res && add_dz) go(e_t, std::true_type{}, std::true_type{});
        else if (add_res)      go(e_t, std::true_type{}, std::false_type{});
        else if (add_dz)       go(e_t, std::false_type{}, std::true_type{});
        else                   go(e_t, std::false_type{}, std::false_type{});
      };
      if (ending) drd(std::true_type{});
      else        drd(std::false_type{});
    };

    if (use_fused) {
      // Single-chunk direct path when caller supplies dq_f32 scratch.
      launch_b3_chunk(0, T, static_cast<bf*>(dqkvg), c256T, static_cast<float*>(dq_f32), c64T);
      if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);
      launch_1pass_chunk(0, L, static_cast<bf*>(dqkvg), c256T, static_cast<float*>(dq_f32), c64T);
      if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);
      launch_b1_chunk(0, T, static_cast<const bf*>(dqkvg), c256T, static_cast<const float*>(dq_f32), c64T);
      return map_err(cudaGetLastError());
    } else {
      // Zero-extra-scratch exact FP32 2-chunk partition of existing dqkvg (N_tmpl * L * L * 512 B):
      //   [0, 1/4): d_qkvg_0 (FP32, N_tmpl * c * L * 64 floats)
      //   [1/4, 3/4): dqkvg_c (BF16, N_tmpl * c * L * 256 bf16)
      //   [3/4, 1): dq_f32_c (FP32, N_tmpl * c * L * 64 floats)
      const int c = L / 2;
      const int64_t cL = static_cast<int64_t>(c) * L;
      const int64_t d_qkvg_s = static_cast<int64_t>(64) * cL;
      const int64_t dqk_c_s = static_cast<int64_t>(256) * cL;
      const int64_t dqf_c_s = static_cast<int64_t>(64) * cL;
      auto* raw_dqkvg = static_cast<uint8_t*>(dqkvg);
      float* d_qkvg_0 = reinterpret_cast<float*>(raw_dqkvg);
      const size_t slot1_off = static_cast<size_t>(N_tmpl) * static_cast<size_t>(d_qkvg_s) * sizeof(float);
      const size_t slot2_off = slot1_off + static_cast<size_t>(N_tmpl) * static_cast<size_t>(dqk_c_s) * sizeof(bf);
      bf* dqk_c = reinterpret_cast<bf*>(raw_dqkvg + slot1_off);
      float* dqf_c = reinterpret_cast<float*>(raw_dqkvg + slot2_off);

      // Chunk 0: [0, c) -> B3_0 (zeroes dqf_c) -> 1pass_0 -> B1_part1_0 (saves exact FP32 d_qkvg_0).
      launch_b3_chunk(0, cL, dqk_c, dqk_c_s, dqf_c, dqf_c_s);
      if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);
      launch_1pass_chunk(0, c, dqk_c, dqk_c_s, dqf_c, dqf_c_s);
      if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);
      {
        const dim3 p1g(static_cast<unsigned int>((cL + 63) / 64), static_cast<unsigned int>(N_tmpl), 1u);
        ta64_b1_part1_f32_kernel<<<p1g, 256, kTaB1Part1Smem, stream>>>(
            dqk_c, dqk_c_s, dqf_c, dqf_c_s, w.w_qkvg, d_qkvg_0, d_qkvg_s, 0, cL);
        if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);
      }

      // Chunk 1: [c, L) -> B3_1 (zeroes dqf_c) -> 1pass_1 (finishes dbias_f32!) -> full B1_1.
      launch_b3_chunk(cL, T, dqk_c, dqk_c_s, dqf_c, dqf_c_s);
      if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);
      launch_1pass_chunk(c, L - c, dqk_c, dqk_c_s, dqf_c, dqf_c_s);
      if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);
      launch_b1_chunk(cL, T, dqk_c, dqk_c_s, dqf_c, dqf_c_s);
      if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);

      // Finalize Chunk 0: add completed dbias_f32 @ Wb^T to exact FP32 d_qkvg_0 + exact LN_bwd.
      {
        const dim3 p2g(static_cast<unsigned int>((cL + 63) / 64), static_cast<unsigned int>(N_tmpl), 1u);
        auto go2 = [&](auto end_t, auto res_t, auto dz_t) {
          constexpr bool kEnd = decltype(end_t)::value;
          constexpr bool kRes = decltype(res_t)::value;
          constexpr bool kDz = decltype(dz_t)::value;
          ta64_b1_part2_ln_kernel<kEnd, kRes, kDz><<<p2g, 128, 0, stream>>>(
              d_qkvg_0, d_qkvg_s, static_cast<const float*>(dbias_f32), c4T,
              static_cast<const bf*>(z_in), z_in_t_stride_bf,
              static_cast<const float*>(st_in), st_in_t_stride_f32,
              static_cast<const bf*>(dy_in), dy_t_stride_bf,
              seq_mask, w.ln_s, w.w_b, static_cast<bf*>(dz_in), dz_t_stride_bf, 0, cL, L);
        };
        auto drd2 = [&](auto e_t) {
          if (add_res && add_dz) go2(e_t, std::true_type{}, std::true_type{});
          else if (add_res)      go2(e_t, std::true_type{}, std::false_type{});
          else if (add_dz)       go2(e_t, std::false_type{}, std::true_type{});
          else                   go2(e_t, std::false_type{}, std::false_type{});
        };
        if (ending) drd2(std::true_type{});
        else        drd2(std::false_type{});
      }
      return map_err(cudaGetLastError());
    }
  }

  cudaError_t e = cudaMemsetAsync(
      dbias_f32, 0, static_cast<size_t>(N_tmpl) * static_cast<size_t>(c4T) * sizeof(float), stream);
  if (e != cudaSuccess) return map_err(e);
  if (use_fused) {
    e = cudaMemsetAsync(
        dq_f32, 0, static_cast<size_t>(N_tmpl) * static_cast<size_t>(c64T) * sizeof(float), stream);
    if (e != cudaSuccess) return map_err(e);
  }

  if (ending) {
    if (has_drop) ta64_b3_bwd_v2_kernel<true, true><<<gr, 256, kTaF3V2Smem, stream>>>(
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        static_cast<const bf*>(o_buf), o_t_stride_bf,
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        seq_mask, keep_base, keep_t_stride_u8, kr_ptr, w.b_g, w.w_o,
        static_cast<bf*>(do_buf), c64T,
        static_cast<bf*>(dqkvg), c256T,
        static_cast<float*>(delta), c4T, L, N_tmpl);
    else ta64_b3_bwd_v2_kernel<true, false><<<gr, 256, kTaF3V2Smem, stream>>>(
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        static_cast<const bf*>(o_buf), o_t_stride_bf,
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        seq_mask, nullptr, 0, nullptr, w.b_g, w.w_o,
        static_cast<bf*>(do_buf), c64T,
        static_cast<bf*>(dqkvg), c256T,
        static_cast<float*>(delta), c4T, L, N_tmpl);
  } else {
    if (has_drop) ta64_b3_bwd_v2_kernel<false, true><<<gr, 256, kTaF3V2Smem, stream>>>(
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        static_cast<const bf*>(o_buf), o_t_stride_bf,
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        seq_mask, keep_base, keep_t_stride_u8, kr_ptr, w.b_g, w.w_o,
        static_cast<bf*>(do_buf), c64T,
        static_cast<bf*>(dqkvg), c256T,
        static_cast<float*>(delta), c4T, L, N_tmpl);
    else ta64_b3_bwd_v2_kernel<false, false><<<gr, 256, kTaF3V2Smem, stream>>>(
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        static_cast<const bf*>(o_buf), o_t_stride_bf,
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
        seq_mask, nullptr, 0, nullptr, w.b_g, w.w_o,
        static_cast<bf*>(do_buf), c64T,
        static_cast<bf*>(dqkvg), c256T,
        static_cast<float*>(delta), c4T, L, N_tmpl);
  }
  if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);

  const int nb_dq = (L >= 192) ? 4 : 2;
  const int nb_dkv = (L >= 192) ? 2 : 1;
  const dim3 g_dq(static_cast<unsigned int>((L + 31) / 32), static_cast<unsigned int>((L + nb_dq - 1) / nb_dq), static_cast<unsigned int>(N_tmpl));
  const dim3 g_dkv(static_cast<unsigned int>((L + 31) / 32), static_cast<unsigned int>((L + nb_dkv - 1) / nb_dkv), static_cast<unsigned int>(N_tmpl));

  const bool w12_opt = tmpl_w12_opt_enabled();
  auto launch_dq = [&](auto end_tag, auto aln_tag) {
    constexpr bool kEnd = decltype(end_tag)::value;
    constexpr bool kAln = decltype(aln_tag)::value;
    if (w12_opt && !align8 && nb_dq == 4) {
      ta64_attn_bwd_dq_4h_v4_kernel<kEnd, kAln, 4><<<g_dq, 256, kTaDq4hSmem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(do_buf), c64T,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          static_cast<const float*>(lse), lse_t_stride_f32,
          static_cast<const float*>(delta), c4T,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), c256T,
          static_cast<float*>(dbias_f32), c4T, L);
    } else if (w12_opt && !align8) {
      // Preserve identical NB=2 dBias reduction grouping below L=192.
      ta64_attn_bwd_dq_4h_v4_kernel<kEnd, kAln, 2><<<g_dq, 256, kTaDq4hSmem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(do_buf), c64T,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          static_cast<const float*>(lse), lse_t_stride_f32,
          static_cast<const float*>(delta), c4T,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), c256T,
          static_cast<float*>(dbias_f32), c4T, L);
    } else if (nb_dq == 4) {
      ta64_attn_bwd_dq_4h_kernel<kEnd, kAln, 4><<<g_dq, 256, kTaDq4hSmem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(do_buf), c64T,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          static_cast<const float*>(lse), lse_t_stride_f32,
          static_cast<const float*>(delta), c4T,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), c256T,
          static_cast<float*>(dbias_f32), c4T, L);
    } else {
      const dim3 g_dq64(static_cast<unsigned int>((L + 63) / 64), static_cast<unsigned int>((L + 1) / 2), static_cast<unsigned int>(N_tmpl));
      ta64_attn_bwd_dq_4h_v3_kernel<kEnd, kAln, 2><<<g_dq64, 256, kTaDq4hV3Smem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(do_buf), c64T,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          static_cast<const float*>(lse), lse_t_stride_f32,
          static_cast<const float*>(delta), c4T,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), c256T,
          static_cast<float*>(dbias_f32), c4T, L);
    }
  };
  auto launch_dkv = [&](auto end_tag, auto aln_tag) {
    constexpr bool kEnd = decltype(end_tag)::value;
    constexpr bool kAln = decltype(aln_tag)::value;
    const dim3 g_dkv3(static_cast<unsigned int>((L + 31) / 32), static_cast<unsigned int>(L), static_cast<unsigned int>(N_tmpl));
    if (w12_opt && !align8) {
      ta64_attn_bwd_dkv_4h_v4_kernel<kEnd, kAln><<<g_dkv3, 256, kTaDkv4hV4Smem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(do_buf), c64T,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          static_cast<const float*>(lse), lse_t_stride_f32,
          static_cast<const float*>(delta), c4T,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), c256T, L);
    } else {
      ta64_attn_bwd_dkv_4h_v3_kernel<kEnd, kAln><<<g_dkv3, 256, kTaDkv4hV3Smem, stream>>>(
          static_cast<const bf*>(qkvg), qkvg_t_stride_bf,
          static_cast<const bf*>(do_buf), c64T,
          static_cast<const bf*>(bias), bias_t_stride_bf,
          static_cast<const float*>(lse), lse_t_stride_f32,
          static_cast<const float*>(delta), c4T,
          seq_mask, pair_mask_2d,
          static_cast<bf*>(dqkvg), c256T, L);
    }
  };
  if (use_fused) {
    const dim3 fg(static_cast<unsigned int>((L + 31) / 32), static_cast<unsigned int>(L), static_cast<unsigned int>(N_tmpl));
    if (ending && align8) ta64_attn_bwd_fused_4h_kernel<true, true><<<fg, 256, kTaFusedBwd4hSmem, stream>>>(
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf, static_cast<const bf*>(do_buf), c64T,
        static_cast<const bf*>(bias), bias_t_stride_bf, static_cast<const float*>(lse), lse_t_stride_f32,
        static_cast<const float*>(delta), c4T, seq_mask, pair_mask_2d,
        static_cast<float*>(dq_f32), c64T, static_cast<bf*>(dqkvg), c256T, static_cast<float*>(dbias_f32), c4T, L);
    else if (ending) ta64_attn_bwd_fused_4h_kernel<true, false><<<fg, 256, kTaFusedBwd4hSmem, stream>>>(
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf, static_cast<const bf*>(do_buf), c64T,
        static_cast<const bf*>(bias), bias_t_stride_bf, static_cast<const float*>(lse), lse_t_stride_f32,
        static_cast<const float*>(delta), c4T, seq_mask, pair_mask_2d,
        static_cast<float*>(dq_f32), c64T, static_cast<bf*>(dqkvg), c256T, static_cast<float*>(dbias_f32), c4T, L);
    else if (align8) ta64_attn_bwd_fused_4h_kernel<false, true><<<fg, 256, kTaFusedBwd4hSmem, stream>>>(
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf, static_cast<const bf*>(do_buf), c64T,
        static_cast<const bf*>(bias), bias_t_stride_bf, static_cast<const float*>(lse), lse_t_stride_f32,
        static_cast<const float*>(delta), c4T, seq_mask, pair_mask_2d,
        static_cast<float*>(dq_f32), c64T, static_cast<bf*>(dqkvg), c256T, static_cast<float*>(dbias_f32), c4T, L);
    else ta64_attn_bwd_fused_4h_kernel<false, false><<<fg, 256, kTaFusedBwd4hSmem, stream>>>(
        static_cast<const bf*>(qkvg), qkvg_t_stride_bf, static_cast<const bf*>(do_buf), c64T,
        static_cast<const bf*>(bias), bias_t_stride_bf, static_cast<const float*>(lse), lse_t_stride_f32,
        static_cast<const float*>(delta), c4T, seq_mask, pair_mask_2d,
        static_cast<float*>(dq_f32), c64T, static_cast<bf*>(dqkvg), c256T, static_cast<float*>(dbias_f32), c4T, L);
  } else if (ending) {
    if (align8) {
      launch_dq(std::true_type{}, std::true_type{});
      launch_dkv(std::true_type{}, std::true_type{});
    } else {
      launch_dq(std::true_type{}, std::false_type{});
      launch_dkv(std::true_type{}, std::false_type{});
    }
  } else {
    if (align8) {
      launch_dq(std::false_type{}, std::true_type{});
      launch_dkv(std::false_type{}, std::true_type{});
    } else {
      launch_dq(std::false_type{}, std::false_type{});
      launch_dkv(std::false_type{}, std::false_type{});
    }
  }
  if ((e = cudaGetLastError()) != cudaSuccess) return map_err(e);

  const float* dq_f32_r = use_fused ? static_cast<const float*>(dq_f32) : nullptr;
  const int64_t dq_f32_s = use_fused ? c64T : 0;
  const dim3 bgrid(static_cast<unsigned int>(gr), static_cast<unsigned int>(N_tmpl), 1u);
  if (ending) {
    if (add_res && add_dz) ta64_b1_bwd_v2_kernel<true, true, true><<<bgrid, 256, kTaB1V2Smem, stream>>>(
        static_cast<const bf*>(dqkvg), c256T, static_cast<const float*>(dbias_f32), c4T,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<const float*>(st_in), st_in_t_stride_f32,
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), dz_t_stride_bf, L, eps, dq_f32_r, dq_f32_s);
    else if (add_res) ta64_b1_bwd_v2_kernel<true, true, false><<<bgrid, 256, kTaB1V2Smem, stream>>>(
        static_cast<const bf*>(dqkvg), c256T, static_cast<const float*>(dbias_f32), c4T,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<const float*>(st_in), st_in_t_stride_f32,
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), dz_t_stride_bf, L, eps, dq_f32_r, dq_f32_s);
    else if (add_dz) ta64_b1_bwd_v2_kernel<true, false, true><<<bgrid, 256, kTaB1V2Smem, stream>>>(
        static_cast<const bf*>(dqkvg), c256T, static_cast<const float*>(dbias_f32), c4T,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<const float*>(st_in), st_in_t_stride_f32,
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), dz_t_stride_bf, L, eps, dq_f32_r, dq_f32_s);
    else ta64_b1_bwd_v2_kernel<true, false, false><<<bgrid, 256, kTaB1V2Smem, stream>>>(
        static_cast<const bf*>(dqkvg), c256T, static_cast<const float*>(dbias_f32), c4T,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<const float*>(st_in), st_in_t_stride_f32,
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), dz_t_stride_bf, L, eps, dq_f32_r, dq_f32_s);
  } else {
    if (add_res && add_dz) ta64_b1_bwd_v2_kernel<false, true, true><<<bgrid, 256, kTaB1V2Smem, stream>>>(
        static_cast<const bf*>(dqkvg), c256T, static_cast<const float*>(dbias_f32), c4T,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<const float*>(st_in), st_in_t_stride_f32,
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), dz_t_stride_bf, L, eps, dq_f32_r, dq_f32_s);
    else if (add_res) ta64_b1_bwd_v2_kernel<false, true, false><<<bgrid, 256, kTaB1V2Smem, stream>>>(
        static_cast<const bf*>(dqkvg), c256T, static_cast<const float*>(dbias_f32), c4T,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<const float*>(st_in), st_in_t_stride_f32,
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), dz_t_stride_bf, L, eps, dq_f32_r, dq_f32_s);
    else if (add_dz) ta64_b1_bwd_v2_kernel<false, false, true><<<bgrid, 256, kTaB1V2Smem, stream>>>(
        static_cast<const bf*>(dqkvg), c256T, static_cast<const float*>(dbias_f32), c4T,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<const float*>(st_in), st_in_t_stride_f32,
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), dz_t_stride_bf, L, eps, dq_f32_r, dq_f32_s);
    else ta64_b1_bwd_v2_kernel<false, false, false><<<bgrid, 256, kTaB1V2Smem, stream>>>(
        static_cast<const bf*>(dqkvg), c256T, static_cast<const float*>(dbias_f32), c4T,
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<const float*>(st_in), st_in_t_stride_f32,
        static_cast<const bf*>(dy_in), dy_t_stride_bf,
        seq_mask, w.ln_s, w.w_qkvg, w.w_b, static_cast<bf*>(dz_in), dz_t_stride_bf, L, eps, dq_f32_r, dq_f32_s);
  }
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_pt_fwd_batch(
    void* stream_v, const void* w_block_ptr, uint8_t add_res, uint8_t save,
    const void* z_in, int64_t z_in_t_stride_bf,
    void* z_out, int64_t z_out_t_stride_bf,
    const uint8_t* seq_mask,
    void* relu_1bit, int64_t relu_t_stride_u32,
    void* st_in, int64_t st_t_stride_f32,
    int L, int N_tmpl, float eps) {
  if (N_tmpl <= 0 || L <= 0) return TC2_ERR_INVALID_ARG;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
  if (tc2_tmpl64_sm90_pt::enabled() && L <= 2048) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      const Tc2Status st90 = tc2_tmpl64_sm90_pt::launch_fwd_batch(
          stream_v, dev, w_block_ptr, add_res, save, z_in, z_in_t_stride_bf,
          z_out, z_out_t_stride_bf, seq_mask, relu_1bit, relu_t_stride_u32,
          st_in, st_t_stride_f32, L, N_tmpl, eps);
      if (st90 != TC2_ERR_INVALID_ARG) return st90;
    }
  }
#endif
  const int64_t T = static_cast<int64_t>(L) * L;
  const int gr = grid_rows(T);
  auto stream = static_cast<cudaStream_t>(stream_v);
  const Pt64WeightPtrs w = unpack_pt64(
      static_cast<const uint8_t*>(w_block_ptr) + Tmpl64BlockWeightLayout::kPt);
  const dim3 pfg(static_cast<unsigned int>(gr), static_cast<unsigned int>(N_tmpl), 1u);
  if (save) {
    if (add_res) pt64_fwd_v3_kernel<true, true><<<pfg, 256, kPt64V2Smem, stream>>>(
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(z_out), z_out_t_stride_bf,
        static_cast<uint32_t*>(relu_1bit), relu_t_stride_u32,
        static_cast<float*>(st_in), st_t_stride_f32,
        seq_mask, w.ln_s, w.ln_o, w.w1, w.b1, w.w2, w.b2, T, L, eps);
    else pt64_fwd_v3_kernel<true, false><<<pfg, 256, kPt64V2Smem, stream>>>(
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(z_out), z_out_t_stride_bf,
        static_cast<uint32_t*>(relu_1bit), relu_t_stride_u32,
        static_cast<float*>(st_in), st_t_stride_f32,
        seq_mask, w.ln_s, w.ln_o, w.w1, w.b1, w.w2, w.b2, T, L, eps);
  } else {
    if (add_res) pt64_fwd_v3_kernel<false, true><<<pfg, 256, kPt64V2Smem, stream>>>(
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(z_out), z_out_t_stride_bf,
        nullptr, 0, nullptr, 0,
        seq_mask, w.ln_s, w.ln_o, w.w1, w.b1, w.w2, w.b2, T, L, eps);
    else pt64_fwd_v3_kernel<false, false><<<pfg, 256, kPt64V2Smem, stream>>>(
        static_cast<const bf*>(z_in), z_in_t_stride_bf,
        static_cast<bf*>(z_out), z_out_t_stride_bf,
        nullptr, 0, nullptr, 0,
        seq_mask, w.ln_s, w.ln_o, w.w1, w.b1, w.w2, w.b2, T, L, eps);
  }
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_pt_bwd_batch(
    void* stream_v, const void* w_block_ptr, uint8_t add_res, uint8_t add_dz,
    const void* z_in, int64_t z_in_t_stride_bf,
    const void* dy_in, int64_t dy_t_stride_bf,
    void* dz_in, int64_t dz_t_stride_bf,
    const uint8_t* seq_mask,
    const void* relu_1bit, int64_t relu_t_stride_u32,
    const void* st_in, int64_t st_t_stride_f32,
    int L, int N_tmpl, float eps) {
  if (N_tmpl <= 0 || L <= 0) return TC2_ERR_INVALID_ARG;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
  if (tc2_tmpl64_sm90_pt::enabled() && L <= 2048) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      const Tc2Status st90 = tc2_tmpl64_sm90_pt::launch_bwd_batch(
          stream_v, dev, w_block_ptr, add_res, add_dz, z_in, z_in_t_stride_bf,
          dy_in, dy_t_stride_bf, dz_in, dz_t_stride_bf, seq_mask, relu_1bit,
          relu_t_stride_u32, st_in, st_t_stride_f32, L, N_tmpl, eps);
      if (st90 != TC2_ERR_INVALID_ARG) return st90;
    }
  }
#endif
  const int64_t T = static_cast<int64_t>(L) * L;
  const int gr = grid_rows(T);
  auto stream = static_cast<cudaStream_t>(stream_v);
  const Pt64WeightPtrs w = unpack_pt64(
      static_cast<const uint8_t*>(w_block_ptr) + Tmpl64BlockWeightLayout::kPt);
  const dim3 bgrid(static_cast<unsigned int>(gr), static_cast<unsigned int>(N_tmpl), 1u);
  if (add_res && add_dz) pt64_bwd_v2_kernel<true, true><<<bgrid, 256, kPt64V2Smem, stream>>>(
      static_cast<const bf*>(z_in), z_in_t_stride_bf,
      static_cast<const bf*>(dy_in), dy_t_stride_bf,
      static_cast<const uint32_t*>(relu_1bit), relu_t_stride_u32,
      static_cast<const float*>(st_in), st_t_stride_f32,
      seq_mask, w.ln_s, w.w1, w.w2, static_cast<bf*>(dz_in), dz_t_stride_bf, T, L, eps);
  else if (add_res) pt64_bwd_v2_kernel<true, false><<<bgrid, 256, kPt64V2Smem, stream>>>(
      static_cast<const bf*>(z_in), z_in_t_stride_bf,
      static_cast<const bf*>(dy_in), dy_t_stride_bf,
      static_cast<const uint32_t*>(relu_1bit), relu_t_stride_u32,
      static_cast<const float*>(st_in), st_t_stride_f32,
      seq_mask, w.ln_s, w.w1, w.w2, static_cast<bf*>(dz_in), dz_t_stride_bf, T, L, eps);
  else if (add_dz) pt64_bwd_v2_kernel<false, true><<<bgrid, 256, kPt64V2Smem, stream>>>(
      static_cast<const bf*>(z_in), z_in_t_stride_bf,
      static_cast<const bf*>(dy_in), dy_t_stride_bf,
      static_cast<const uint32_t*>(relu_1bit), relu_t_stride_u32,
      static_cast<const float*>(st_in), st_t_stride_f32,
      seq_mask, w.ln_s, w.w1, w.w2, static_cast<bf*>(dz_in), dz_t_stride_bf, T, L, eps);
  else pt64_bwd_v2_kernel<false, false><<<bgrid, 256, kPt64V2Smem, stream>>>(
      static_cast<const bf*>(z_in), z_in_t_stride_bf,
      static_cast<const bf*>(dy_in), dy_t_stride_bf,
      static_cast<const uint32_t*>(relu_1bit), relu_t_stride_u32,
      static_cast<const float*>(st_in), st_t_stride_f32,
      seq_mask, w.ln_s, w.w1, w.w2, static_cast<bf*>(dz_in), dz_t_stride_bf, T, L, eps);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_masked_copy_batch(
    void* stream_v, void* dst, int64_t dst_t_stride_bf,
    const void* src, int64_t src_t_stride_bf,
    const uint8_t* seq_mask, int L, int N_tmpl) {
  if (!dst || !src || L <= 0 || N_tmpl <= 0) return TC2_ERR_INVALID_ARG;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t total_u4 = T * 8;
  const dim3 g(static_cast<unsigned int>((total_u4 + 255) / 256), static_cast<unsigned int>(N_tmpl), 1u);
  c64_masked_copy_batch_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(src), src_t_stride_bf,
      static_cast<bf*>(dst), dst_t_stride_bf, seq_mask, T, L);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_tail_fwd_batch(
    void* stream_v, int dev, void* cublas_ws, uint64_t cublas_ws_bytes,
    const void* w_tail_ptr,
    const void* z_final_base, int64_t z_t_stride_bf,
    void* t_pre_base, int64_t pre_t_stride_bf,
    void* t_st_base, int64_t st_t_stride_f32,
    void* sum_tape_out, void* avg_relu_buf,
    void* gemm_tmp, void* out_128,
    const uint8_t* seq_mask, int L, int N_tmpl, float eps_out_ln) {
  if (!ws_valid(cublas_ws, cublas_ws_bytes) || N_tmpl <= 0 || L <= 0) return TC2_ERR_INVALID_ARG;
  const int64_t T = static_cast<int64_t>(L) * L;
  auto stream = static_cast<cudaStream_t>(stream_v);
  const auto* wt = static_cast<const uint8_t*>(w_tail_ptr);
  const auto* ln_g = reinterpret_cast<const float*>(wt);
  const auto* ln_b = ln_g + kCt;
  c64_tail_ln_avg_relu_kernel<<<static_cast<int>((T + 63) / 64), 256, 0, stream>>>(
      static_cast<const bf*>(z_final_base), z_t_stride_bf,
      static_cast<bf*>(t_pre_base), pre_t_stride_bf,
      static_cast<float*>(t_st_base), st_t_stride_f32,
      static_cast<bf*>(sum_tape_out), static_cast<bf*>(avg_relu_buf),
      seq_mask, ln_g, ln_b, T, L, N_tmpl, eps_out_ln);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return map_err(e);

  const auto* w_lin = reinterpret_cast<const bf*>(wt + Tmpl64TailWeightLayout::kOutW);
  const auto* b_lin = reinterpret_cast<const float*>(wt + Tmpl64TailWeightLayout::kOutB);
  {
    tc2_fj_runtime::ScopedCublasHandle blas(dev, stream, cublas_ws);
    cublasHandle_t h = blas.get();
    if (!h) return TC2_ERR_CUDA;
    if (cublas_rm_gemm_bf16(h, false, false, static_cast<int>(T), kCz, kCt,
                            static_cast<const bf*>(avg_relu_buf), kCt,
                            w_lin, kCz, static_cast<bf*>(gemm_tmp), kCz) != CUBLAS_STATUS_SUCCESS) {
      return TC2_ERR_CUDA;
    }
  }
  const int g128 = static_cast<int>((T * 16 + 255) / 256);
  c64_bias_add_mask_kernel<<<g128, 256, 0, stream>>>(
      static_cast<const bf*>(gemm_tmp), b_lin, static_cast<bf*>(out_128), seq_mask, T, L);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_ln_bwd_batch(
    void* stream_v, const void* gamma_f32,
    const void* x_base, int64_t x_t_stride_bf,
    const void* dy_in,
    const void* st_base, int64_t st_t_stride_f32,
    void* dx_base, int64_t dx_t_stride_bf,
    const uint8_t* seq_mask, int L, int N_tmpl) {
  if (N_tmpl <= 0 || L <= 0) return TC2_ERR_INVALID_ARG;
  const int64_t T = static_cast<int64_t>(L) * L;
  const dim3 g(static_cast<unsigned int>((T + 63) / 64), static_cast<unsigned int>(N_tmpl), 1u);
  c64_ln_bwd_batch_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(x_base), x_t_stride_bf,
      static_cast<const bf*>(dy_in),
      static_cast<const float*>(st_base), st_t_stride_f32,
      seq_mask, static_cast<const float*>(gamma_f32),
      static_cast<bf*>(dx_base), dx_t_stride_bf, T, L);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_c128_pad_keep_batch(
    void* stream_v, const uint8_t* keep_in, uint8_t* keep_out,
    int L, int Lp, int n_slices) {
  if (!keep_in || !keep_out || L <= 0 || Lp < L || n_slices <= 0) return TC2_ERR_INVALID_ARG;
  const dim3 g(static_cast<unsigned int>((Lp + 255) / 256), static_cast<unsigned int>(n_slices), 1u);
  c128_pad_keep_batch_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      keep_in, keep_out, L, Lp, n_slices);
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_pad_c64_batch(
    void* stream_v, const void* src, void* dst,
    uint32_t L, uint32_t Lp, uint32_t nt) {
  if (nt == 0u) return TC2_OK;
  if (!src || !dst || L == 0u || Lp < L ||
      Lp > static_cast<uint32_t>(INT32_MAX / 8) ||
      nt > static_cast<uint32_t>(INT32_MAX) ||
      ((reinterpret_cast<uintptr_t>(src) & 15ULL) != 0ULL) ||
      ((reinterpret_cast<uintptr_t>(dst) & 15ULL) != 0ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L == Lp && src == dst) return TC2_OK;
  const uint32_t gx_raw = (Lp * 8u + 255u) / 256u;
  const unsigned int gx = gx_raw > 65535u ? 65535u : static_cast<unsigned int>(gx_raw);
  const unsigned int gy = Lp > 65535u ? 65535u : static_cast<unsigned int>(Lp);
  const unsigned int gz = nt > 65535u ? 65535u : static_cast<unsigned int>(nt);
  t64_pad_c64_batch_kernel<<<dim3(gx, gy, gz), 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const uint4*>(src), static_cast<uint4*>(dst),
      static_cast<int>(L), static_cast<int>(Lp), static_cast<int>(nt));
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_unpad_c64_batch(
    void* stream_v, const void* src, void* dst,
    uint32_t L, uint32_t Lp, uint32_t nt) {
  if (nt == 0u) return TC2_OK;
  if (!src || !dst || L == 0u || Lp < L ||
      Lp > static_cast<uint32_t>(INT32_MAX / 8) ||
      nt > static_cast<uint32_t>(INT32_MAX) ||
      ((reinterpret_cast<uintptr_t>(src) & 15ULL) != 0ULL) ||
      ((reinterpret_cast<uintptr_t>(dst) & 15ULL) != 0ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L == Lp && src == dst) return TC2_OK;
  const uint32_t gx_raw = (L * 8u + 255u) / 256u;
  const unsigned int gx = gx_raw > 65535u ? 65535u : static_cast<unsigned int>(gx_raw);
  const unsigned int gy = L > 65535u ? 65535u : static_cast<unsigned int>(L);
  const unsigned int gz = nt > 65535u ? 65535u : static_cast<unsigned int>(nt);
  t64_unpad_c64_batch_kernel<<<dim3(gx, gy, gz), 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const uint4*>(src), static_cast<uint4*>(dst),
      static_cast<int>(L), static_cast<int>(Lp), static_cast<int>(nt));
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_pad_pm2d(
    void* stream_v, const uint8_t* src, uint8_t* dst,
    uint32_t L, uint32_t Lp) {
  if (!src || !dst || L == 0u || Lp < L || Lp > static_cast<uint32_t>(INT32_MAX)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L == Lp && src == dst) return TC2_OK;
  const uint32_t gx_raw = (Lp + 31u) / 32u;
  const uint32_t gy_raw = (Lp + 7u) / 8u;
  const unsigned int gx = gx_raw > 65535u ? 65535u : static_cast<unsigned int>(gx_raw);
  const unsigned int gy = gy_raw > 65535u ? 65535u : static_cast<unsigned int>(gy_raw);
  t64_pad_pm2d_kernel<<<dim3(gx, gy, 1u), dim3(32u, 8u, 1u), 0, static_cast<cudaStream_t>(stream_v)>>>(
      src, dst, static_cast<int>(L), static_cast<int>(Lp));
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_pad_keep(
    void* stream_v, const uint8_t* src, uint8_t* dst,
    uint32_t L, uint32_t Lp, uint32_t n_slices) {
  if (n_slices == 0u) return TC2_OK;
  if (!src || !dst || L == 0u || Lp < L ||
      Lp > static_cast<uint32_t>(INT32_MAX / 8) ||
      n_slices > static_cast<uint32_t>(INT32_MAX) ||
      ((reinterpret_cast<uintptr_t>(src) & 7ULL) != 0ULL) ||
      ((reinterpret_cast<uintptr_t>(dst) & 7ULL) != 0ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L == Lp && src == dst) return TC2_OK;
  const uint32_t gx_raw = (Lp * 8u + 255u) / 256u;
  const unsigned int gx = gx_raw > 65535u ? 65535u : static_cast<unsigned int>(gx_raw);
  const unsigned int gy = n_slices > 65535u ? 65535u : static_cast<unsigned int>(n_slices);
  t64_pad_keep_kernel<<<dim3(gx, gy, 1u), 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      reinterpret_cast<const uint2*>(src), reinterpret_cast<uint2*>(dst),
      static_cast<int>(L), static_cast<int>(Lp), static_cast<int>(n_slices));
  return map_err(cudaGetLastError());
}

Tc2Status tc2_t64_launch_pad_mask(
    void* stream_v, const uint8_t* seq_mask_u8, uint8_t* m_pad,
    uint32_t L, uint32_t Lp) {
  if (!m_pad || L == 0u || Lp < L || Lp > static_cast<uint32_t>(INT32_MAX)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L == Lp && seq_mask_u8 == m_pad) return TC2_OK;
  const uint32_t gx_raw = (Lp + 255u) / 256u;
  const unsigned int gx = gx_raw > 65535u ? 65535u : static_cast<unsigned int>(gx_raw);
  t64_pad_mask_kernel<<<gx, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      seq_mask_u8, m_pad, static_cast<int>(L), static_cast<int>(Lp));
  return map_err(cudaGetLastError());
}

}  // extern "C"
