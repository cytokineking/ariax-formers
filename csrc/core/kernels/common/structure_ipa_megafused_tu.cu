// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Mega-Fused Exact-IEEE-FP32 StructureModule & IPA launcher TU (W5-SM).
// - Zero raw cudaMalloc/cudaFree/cublasCreate; zero atomics in hot path.
// - Drop-in ABI match with engine/structure_module.hpp (reuses exact weight slab,
//   tape layout, scratch layout, and hardened host validation!).
// - Optional bf16_pair diagnostic cleanly delegates to tc2::trunk::sm_cuda_*.

#include "../../engine/structure_module.hpp"
#include "tc2_l2_pdl.cuh"
#include "structure_ipa_megafused.cuh"
#include "tc2_fj_capture_safe.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

namespace tc2::trunk {
namespace {

using namespace tc2::trunk::sm_mf;

#define TC2_MF_CHECK_LAST_KERNEL()                                \
  do {                                                            \
    cudaError_t _err = cudaGetLastError();                        \
    if (_err != cudaSuccess) return TC2_ERR_CUDA;                 \
  } while (0)

#define TC2_MF_CHECK_CUDA_ERR(...)                               \
  do {                                                            \
    cudaError_t _err = (__VA_ARGS__);                                    \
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

inline Tc2Status cublas_ipa_res2d_fwd_mf(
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

inline Tc2Status cublas_ipa_da2d_bwd_mf(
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

// Host validation mirrors structure_module.cpp for standalone IPA entrypoints.
struct MfRange {
  uintptr_t lo = 0, hi = 0;
  bool writable = false;
};
inline bool mf_aligned(const void* p, uint64_t a) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (a - 1ULL)) == 0ULL;
}
inline bool mf_push(std::vector<MfRange>& rs, const void* p, uint64_t bytes, bool w) noexcept {
  if (!p || bytes == 0) return true;
  const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
  if (bytes > static_cast<uint64_t>(std::numeric_limits<uintptr_t>::max() - lo)) return false;
  rs.push_back(MfRange{lo, lo + static_cast<uintptr_t>(bytes), w});
  return true;
}
inline bool mf_no_overlap(const std::vector<MfRange>& rs) noexcept {
  for (size_t i = 0; i < rs.size(); ++i) {
    for (size_t j = i + 1; j < rs.size(); ++j) {
      if (!rs[i].writable && !rs[j].writable) continue;
      if (rs[i].lo < rs[j].hi && rs[j].lo < rs[i].hi) return false;
    }
  }
  return true;
}

inline Tc2Status mf_validate_ipa_common(
    const Tc2ExecContext* ctx, const Tc2SmDims* d, const Tc2MaskViews* m,
    const Tc2SmWeightSlabDesc* wd, Tc2SmWeightOffsets* wo_out, SmScratchLayout* sl_out) noexcept {
  if (!ctx || !d || !m || !wd) return TC2_ERR_INVALID_ARG;
  if (d->L == 0 || d->num_layers == 0 || d->num_layers > TC2_SM_MAX_LAYERS) return TC2_ERR_INVALID_ARG;
  if (d->c_s != TC2_SM_C_S || d->c_z != TC2_SM_C_Z || d->num_head != TC2_SM_H) return TC2_ERR_INVALID_ARG;
  if (d->use_dropout > 1 || d->stop_rot_gradient > 1 || d->rec0_bb_only > 1 ||
      d->save_for_bwd > 1 || d->use_bf16_pair_cache > 1 || d->use_tf32_gemm > 1) return TC2_ERR_INVALID_ARG;
  if (!m->seq_mask_u8 || m->L != d->L) return TC2_ERR_INVALID_ARG;
  const uint64_t L = d->L;
  uint64_t L2 = 0, tmp = 0;
  if (!sm_checked_mul(L, L, &L2) || !sm_checked_mul(L2, TC2_SM_C_Z, &tmp)) return TC2_ERR_OVERFLOW;
  if (L > static_cast<uint64_t>(INT32_MAX) / TC2_SM_C_OUT_IPA ||
      L2 > static_cast<uint64_t>(INT32_MAX) / TC2_SM_C_Z) return TC2_ERR_OVERFLOW;
  Tc2SmWeightOffsets wo{};
  if (!sm_build_weight_offsets(&wo)) return TC2_ERR_OVERFLOW;
  SmScratchLayout sl = sm_build_scratch_layout(*d);
  if (!sl.valid) return TC2_ERR_OVERFLOW;
  const uint32_t req_flags = TC2_SM_WFLAG_FP32_PACKED | TC2_SM_WFLAG_QKV_PACKED | TC2_SM_WFLAG_HAIKU_IN_OUT;
  if (!ctx->weight_slab_base || !mf_aligned(ctx->weight_slab_base, TC2_SM_SLAB_ALIGN)) return TC2_ERR_INVALID_ARG;
  if ((wd->flags & req_flags) != req_flags || wd->slab_bytes < wo.total_bytes) return TC2_ERR_INVALID_ARG;
  if (wd->expected_magic != 0u && wd->expected_magic != TC2_SM_WEIGHT_SLAB_VERSION) return TC2_ERR_INVALID_ARG;
  if (!ctx->scratch_ptr || !mf_aligned(ctx->scratch_ptr, TC2_SM_SLAB_ALIGN)) return TC2_ERR_INVALID_ARG;
  if (ctx->scratch_bytes < sl.total_bytes) return TC2_ERR_OOM;
  if (!ctx->cublas_ws_ptr || !mf_aligned(ctx->cublas_ws_ptr, TC2_SM_SLAB_ALIGN)) return TC2_ERR_INVALID_ARG;
  if (ctx->cublas_ws_bytes < TC2_CUBLAS_WS_BYTES) return TC2_ERR_OOM;
  *wo_out = wo;
  *sl_out = sl;
  return TC2_OK;
}

inline bool sm_w11_opt_enabled() noexcept {
  static const bool enabled = []() {
    const char* v = std::getenv("TC2_TRUNK_SM_W11_OPT");
    if (!v || !*v) return true;
    return !(v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
}

// Default-ON above L=512 (W14-10 qualified: 0/380689 flipped recycle dgram pairs @ L=617,
// 0 D-isomers, ca_rmsd <= 0.000183 A, -1.6 to -2.4 ms across L=624..800; opt-out =0).
inline bool sm_w11_longl_enabled() noexcept {
  static const bool enabled = []() {
    const char* v = std::getenv("TC2_TRUNK_SM_W11_LONGL");
    if (!v || !*v) return true;
    return !(v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
}

inline bool sm_w11_active_for_l(int L) noexcept {
  return sm_w11_opt_enabled() && (L <= 512 || sm_w11_longl_enabled());
}

inline bool sm_pdl_enabled() noexcept {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
  static const bool enabled = []() {
    if (!tc2::trunk::l2_pdl::pdl_enabled_cached()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM_PDL");
    if (!v || !*v) return true;
    return !(v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
#else
  return false;
#endif
}

template <bool TB, int SK, int BK>
constexpr size_t wsk_16x32_smem() noexcept {
  const size_t st = static_cast<size_t>(SK) * 2ULL *
                    (16ULL * (BK + 4ULL) + (TB ? 32ULL : static_cast<size_t>(BK)) * (TB ? (BK + 4ULL) : 36ULL)) *
                    sizeof(float);
  const size_t red = static_cast<size_t>(SK) * 16ULL * 32ULL * sizeof(float);
  return (st > red) ? st : red;
}

template <bool TB, int SK>
constexpr size_t wsk_16x64_smem() noexcept {
  const size_t st = static_cast<size_t>(SK) * 2ULL *
                    (16ULL * 12ULL + (TB ? 64ULL : 8ULL) * (TB ? 12ULL : 68ULL)) *
                    sizeof(float);
  const size_t red = static_cast<size_t>(SK) * 16ULL * 64ULL * sizeof(float);
  return (st > red) ? st : red;
}

template <typename Fn>
inline cudaError_t set_dyn_smem_if_needed(Fn fn, size_t bytes) noexcept {
  if (bytes > 49152ULL) {
    return cudaFuncSetAttribute(
        reinterpret_cast<const void*>(fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(bytes));
  }
  return cudaSuccess;
}

// Dispatch helper: W11-5 1-warp-per-slice in-SMEM Split-K (default-on, opt-out TC2_TRUNK_SM_W11_OPT=0).
// Zero global partials, zero atomics, zero cross-warp bar.sync in K-loop; 100% pure IEEE FP32!
template <int EPI, bool TRANS_B, bool RELU_A>
inline cudaError_t launch_mf_gemm(
    cudaStream_t stream,
    const float* A, const float* B, const float* aux, const float* res,
    const uint8_t* keep_u8, const float* kr_f32, const uint8_t* mask,
    float* C, int M, int N, int K) {
  if (sm_w11_active_for_l(M) && (N % 32 == 0) && (K % 16 == 0) && K >= 64) {
    // Keep old 16x32 sk4 for tiny sc_r (128x128): measured 2.90 vs 3.11 us in-graph.
    if (!TRANS_B && N == 128 && K == 128) {
      dim3 g(N / 32, (M + 15) / 16);
      mf_gemm16x32_sk4_f32_kernel<EPI, TRANS_B, RELU_A><<<g, 256, 0, stream>>>(
          A, B, aux, res, keep_u8, kr_f32, mask, C, M, N, K);
      return cudaGetLastError();
    }
    const bool pdl = sm_pdl_enabled();
    // True in-graph H100 winners (100% pure IEEE FP32, zero global partials):
    //   - 16x64 s4: !TRANS_B && N >= 1024 && M >= 320 (L=457 qkv_fwd: 18.12 vs 21.08 us)
    //   - 16x64 s8: !TRANS_B && N == 384 && K == 384 && M >= 560 (L=624 trans_fwd: 10.90 vs 12.15 us)
    //   - 16x32 s8k16: trans_fwd M<=320 (6.78 vs 8.21), trans_bwd M<=320 (7.53 vs 8.87), sc_in (4.90 vs 5.40; 6.99 vs 8.27)
    //   - 16x32 s4k16: trans_fwd/bwd M>320 (9.5-11.9 vs 12.4-12.7)
    const bool use_16x64_s4 = (!TRANS_B) && (N % 64 == 0) && (N >= 1024 && M >= 320);
    const bool use_16x64_s8 = (!TRANS_B) && (N % 64 == 0) && (N == 384 && K == 384 && M >= 560);
    const bool use_s8 = (K >= 128) && (
        (M <= 320 && K >= 384 && !(TRANS_B && N >= 1024)) ||
        (N == 128 && K == 384));
    auto launch_32 = [&](auto sk_tag) -> cudaError_t {
      constexpr int SK = decltype(sk_tag)::value;
      const dim3 g(N / 32, (M + 15) / 16);
      constexpr size_t sm = wsk_16x32_smem<TRANS_B, SK, 16>();
      const uint8_t pdl_u8 = pdl ? 1u : 0u;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
      if (pdl) {
        return tc2::trunk::l2_pdl::launch_kernel_pdl(
            g, dim3(SK * 32), sm, stream, true,
            mf_wsk_16x32_f32_kernel<EPI, TRANS_B, RELU_A, SK, 16>,
            A, B, aux, res, keep_u8, kr_f32, mask, C, M, N, K, pdl_u8);
      }
#endif
      mf_wsk_16x32_f32_kernel<EPI, TRANS_B, RELU_A, SK, 16><<<g, SK * 32, sm, stream>>>(
          A, B, aux, res, keep_u8, kr_f32, mask, C, M, N, K, pdl_u8);
      return cudaGetLastError();
    };
    if (use_16x64_s4) {
      const dim3 g(N / 64, (M + 15) / 16);
      constexpr size_t sm = wsk_16x64_smem<TRANS_B, 4>();
      const uint8_t pdl_u8 = pdl ? 1u : 0u;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
      if (pdl) {
        return tc2::trunk::l2_pdl::launch_kernel_pdl(
            g, dim3(4 * 32), sm, stream, true,
            mf_wsk_16x64_f32_kernel<EPI, TRANS_B, RELU_A, 4>,
            A, B, aux, res, keep_u8, kr_f32, mask, C, M, N, K, pdl_u8);
      }
#endif
      mf_wsk_16x64_f32_kernel<EPI, TRANS_B, RELU_A, 4><<<g, 4 * 32, sm, stream>>>(
          A, B, aux, res, keep_u8, kr_f32, mask, C, M, N, K, pdl_u8);
      return cudaGetLastError();
    }
    if (use_16x64_s8) {
      const dim3 g(N / 64, (M + 15) / 16);
      constexpr size_t sm = wsk_16x64_smem<TRANS_B, 8>();
      const uint8_t pdl_u8 = pdl ? 1u : 0u;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
      if (pdl) {
        return tc2::trunk::l2_pdl::launch_kernel_pdl(
            g, dim3(8 * 32), sm, stream, true,
            mf_wsk_16x64_f32_kernel<EPI, TRANS_B, RELU_A, 8>,
            A, B, aux, res, keep_u8, kr_f32, mask, C, M, N, K, pdl_u8);
      }
#endif
      mf_wsk_16x64_f32_kernel<EPI, TRANS_B, RELU_A, 8><<<g, 8 * 32, sm, stream>>>(
          A, B, aux, res, keep_u8, kr_f32, mask, C, M, N, K, pdl_u8);
      return cudaGetLastError();
    }
    if (use_s8) {
      return launch_32(std::integral_constant<int, 8>{});
    }
    return launch_32(std::integral_constant<int, 4>{});
  }
  const bool use_32x64 =
      (N % 64 == 0) && ((TRANS_B && (M >= 400 || N >= 1152)) || (!TRANS_B && M >= 400 && K < 2000));
  if (use_32x64) {
    dim3 g(N / 64, (M + 31) / 32);
    mf_gemm32x64_f32_kernel<EPI, TRANS_B, RELU_A><<<g, 128, 0, stream>>>(
        A, B, aux, res, keep_u8, kr_f32, mask, C, M, N, K);
  } else {
    dim3 g(N / 32, (M + 15) / 16);
    mf_gemm16x32_sk4_f32_kernel<EPI, TRANS_B, RELU_A><<<g, 256, 0, stream>>>(
        A, B, aux, res, keep_u8, kr_f32, mask, C, M, N, K);
  }
  return cudaGetLastError();
}

__global__ void mf_bias_add_transpose_lhl_ipa_kernel(
    const float* __restrict__ in_llh,
    const uint8_t* __restrict__ seq_mask,
    float* __restrict__ out_lhl,
    int L) {
  const int i = blockIdx.x;
  const int j0 = blockIdx.y * 16;
  const int tid = threadIdx.x;
  const bool i_ok = mf_seq_ok(i, seq_mask);
  __shared__ float s_tile[12][17];
  const int j_cnt = min(16, L - j0);
  for (int idx = tid; idx < j_cnt * 12; idx += 128) {
    int jj = idx / 12;
    int hh = idx - jj * 12;
    bool ok = i_ok && mf_seq_ok(j0 + jj, seq_mask);
    s_tile[hh][jj] = ok ? in_llh[(static_cast<int64_t>(i) * L + j0 + jj) * kH + hh] : 0.0f;
  }
  __syncthreads();
  for (int idx = tid; idx < 12 * j_cnt; idx += 128) {
    int hh = idx / j_cnt;
    int jj = idx - hh * j_cnt;
    out_lhl[(static_cast<int64_t>(i) * kH + hh) * L + j0 + jj] = s_tile[hh][jj];
  }
}

__global__ void mf_transpose_lhl_to_llh_kernel(
    const float* __restrict__ in_lhl,
    const uint8_t* __restrict__ seq_mask,
    float* __restrict__ out_llh,
    int L) {
  const int i = blockIdx.x;
  const int j0 = blockIdx.y * 16;
  const int tid = threadIdx.x;
  const bool i_ok = mf_seq_ok(i, seq_mask);
  __shared__ float s_tile[12][17];
  const int j_cnt = min(16, L - j0);
  for (int idx = tid; idx < 12 * j_cnt; idx += 128) {
    int hh = idx / j_cnt;
    int jj = idx - hh * j_cnt;
    bool ok = i_ok && mf_seq_ok(j0 + jj, seq_mask);
    s_tile[hh][jj] = ok ? in_lhl[(static_cast<int64_t>(i) * kH + hh) * L + j0 + jj] : 0.0f;
  }
  __syncthreads();
  for (int idx = tid; idx < j_cnt * 12; idx += 128) {
    int jj = idx / 12;
    int hh = idx - jj * 12;
    out_llh[(static_cast<int64_t>(i) * L + j0 + jj) * kH + hh] = s_tile[hh][jj];
  }
}

__global__ void mf_d_pair_only_kernel(
    const float* __restrict__ attn_prob,
    const float* __restrict__ d_final_act,
    const uint8_t* __restrict__ seq_mask,
    float* __restrict__ d_pair_act_out,
    int L) {
  __shared__ float s_dr[12][128];
  const int i = blockIdx.x;
  const int j0 = blockIdx.y * 4;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c0 = lane * 4;
  const int j = j0 + warp;
  if (!mf_seq_ok(i, seq_mask)) {
    if (j < L) {
      *reinterpret_cast<float4*>(d_pair_act_out + (static_cast<int64_t>(i) * L + j) * kCz + c0) =
          make_float4(0, 0, 0, 0);
    }
    return;
  }
  const float* dfa = d_final_act + static_cast<int64_t>(i) * kOutIpaDim + 576;
  for (int idx = tid * 4; idx < 12 * 128; idx += 512) {
    *reinterpret_cast<float4*>(s_dr[0] + idx) = *reinterpret_cast<const float4*>(dfa + idx);
  }
  __syncthreads();
  if (j >= L) return;
  const int64_t off = (static_cast<int64_t>(i) * L + j) * kCz + c0;
  if (!mf_seq_ok(j, seq_mask)) {
    *reinterpret_cast<float4*>(d_pair_act_out + off) = make_float4(0, 0, 0, 0);
    return;
  }
  float4 acc = make_float4(0, 0, 0, 0);
  const float* arow = attn_prob + static_cast<int64_t>(i) * kH * L;
#pragma unroll
  for (int h = 0; h < 12; ++h) {
    const float a = arow[static_cast<int64_t>(h) * L + j];
    const float4 r = *reinterpret_cast<const float4*>(&s_dr[h][c0]);
    acc.x = fmaf(a, r.x, acc.x); acc.y = fmaf(a, r.y, acc.y);
    acc.z = fmaf(a, r.z, acc.z); acc.w = fmaf(a, r.w, acc.w);
  }
  *reinterpret_cast<float4*>(d_pair_act_out + off) = acc;
}

}  // namespace

}  // namespace tc2::trunk

extern "C" {

TC2_EXPORT Tc2Status tc2_trunk_sm_mf_warmup(int dev) {
  int prev = 0;
  bool switched = false;
  if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
    if (cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
    switched = true;
  }
  cudaError_t err = tc2_fj_runtime::ScopedCublasHandle::warmup(dev);
  if (err != cudaSuccess) {
    if (switched) (void)cudaSetDevice(prev);
    return TC2_ERR_CUDA;
  }
  cudaFuncAttributes attr{};
  err = cudaFuncGetAttributes(
      &attr, reinterpret_cast<const void*>(tc2::trunk::sm_mf::mf_res2d_c64_128t_f4_kernel<false, false>));
  if (err == cudaSuccess) {
    err = cudaFuncGetAttributes(
        &attr, reinterpret_cast<const void*>(tc2::trunk::sm_mf::mf_res2d_c64_128t_f4_kernel<true, true>));
  }
  auto prep_s8 = [&](auto fn) {
    if (err == cudaSuccess) err = tc2::trunk::set_dyn_smem_if_needed(fn, tc2::trunk::wsk_16x32_smem<false, 8, 16>());
  };
  auto prep_s8t = [&](auto fn) {
    if (err == cudaSuccess) err = tc2::trunk::set_dyn_smem_if_needed(fn, tc2::trunk::wsk_16x32_smem<true, 8, 16>());
  };
  prep_s8(tc2::trunk::sm_mf::mf_wsk_16x32_f32_kernel<0, false, false, 8, 16>);
  prep_s8(tc2::trunk::sm_mf::mf_wsk_16x32_f32_kernel<1, false, false, 8, 16>);
  prep_s8(tc2::trunk::sm_mf::mf_wsk_16x32_f32_kernel<1, false, true, 8, 16>);
  prep_s8(tc2::trunk::sm_mf::mf_wsk_16x32_f32_kernel<3, false, false, 8, 16>);
  prep_s8(tc2::trunk::sm_mf::mf_wsk_16x32_f32_kernel<3, false, true, 8, 16>);
  prep_s8t(tc2::trunk::sm_mf::mf_wsk_16x32_f32_kernel<0, true, false, 8, 16>);
  prep_s8t(tc2::trunk::sm_mf::mf_wsk_16x32_f32_kernel<2, true, false, 8, 16>);
  prep_s8t(tc2::trunk::sm_mf::mf_wsk_16x32_f32_kernel<4, true, false, 8, 16>);
  prep_s8t(tc2::trunk::sm_mf::mf_wsk_16x32_f32_kernel<5, true, false, 8, 16>);
  if (err == cudaSuccess) err = cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(tc2::trunk::sm_mf::mf_wsk_16x48_qkv_prep_fwd_kernel<false>));
  if (err == cudaSuccess) err = cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(tc2::trunk::sm_mf::mf_wsk_16x48_qkv_prep_fwd_kernel<true>));
  if (switched) (void)cudaSetDevice(prev);
  return (err == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_sm_mf_forward(const Tc2SmFwdArgs* a) {
  Tc2Status vst = tc2_trunk_sm_validate_fwd_args(a);
  if (vst != TC2_OK) return vst;

  Tc2SmWeightOffsets wo{};
  if (!tc2::trunk::sm_build_weight_offsets(&wo)) return TC2_ERR_OVERFLOW;
  const tc2::trunk::SmTapeLayout tl = tc2::trunk::sm_build_tape_layout(*a->dims);
  const tc2::trunk::SmScratchLayout sl = tc2::trunk::sm_build_scratch_layout(*a->dims);
  if (!tl.valid || !sl.valid) return TC2_ERR_OVERFLOW;

  // Optional diagnostic BF16 pair cache cleanly reuses W3C-2/W4-4 implementation.
  if (a->dims->use_bf16_pair_cache != 0) {
    return tc2::trunk::sm_cuda_forward(a, wo, tl, sl);
  }

  using namespace tc2::trunk;
  using namespace tc2::trunk::sm_mf;
  cudaStream_t stream = static_cast<cudaStream_t>(a->ctx->stream);
  // Capture-safety gate: fail closed with TC2_ERR_CAPTURE_UNSAFE if called cold during capture.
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
  const bool tf32 = (a->dims->use_tf32_gemm != 0);
  const bool reg_l256 = (L <= 256);

  const void* wb = a->ctx->weight_slab_base;
  void* sc = a->ctx->scratch_ptr;
  void* tp = a->ctx->tape_base;
  const uint8_t* mask = a->masks->seq_mask_u8;
  const int64_t L2 = static_cast<int64_t>(L) * L;
  const int64_t n_lcs = static_cast<int64_t>(L) * kCs;

  // 1. single_layer_norm -> initial_act
  float* initial_act = save ? fptr(tp, tl.init_act) : fptr(sc, sl.init_act_tmp);
  mf_single_ln_fwd_kernel<<<(L + 3) / 4, 128, 0, stream>>>(
      a->single_in, initial_act, wptr(wb, wo.single_ln_scale), wptr(wb, wo.single_ln_offset),
      mask, L, eps);
  TC2_MF_CHECK_LAST_KERNEL();

  // 2. initial_projection -> writes directly into tape act_in[0] when save (ZERO memcpy!)
  float* act_ping = fptr(sc, sl.act_ping);
  float* act_pong = fptr(sc, sl.act_pong);
  float* act0_dst = save ? fptr(tp, tl.act_in) : act_ping;
  (void)tf32;
  TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<0, false, false>(
      stream, initial_act, wptr(wb, wo.init_proj_w), wptr(wb, wo.init_proj_b),
      nullptr, nullptr, nullptr, mask, act0_dst, L, kCs, kCs));

  // 3. Mega-Fused pair_layer_norm + attention_2d + bias + transpose -> act_2d + bias_2d[L,12,L]
  float* act_2d = save ? fptr(tp, tl.act_2d) : fptr(sc, sl.act_2d_tmp);
  float* bias_2d = save ? fptr(tp, tl.bias_2d) : fptr(sc, sl.bias_2d_tmp);
  if (sm_w11_active_for_l(L) && L >= 256) {
    dim3 grid_p(L, (L + 31) / 32);
    mf_pair_ln_attn2d_lhl_fwd_j32_kernel<<<grid_p, 128, 0, stream>>>(
        a->pair_in, wptr(wb, wo.pair_ln_scale), wptr(wb, wo.pair_ln_offset),
        wptr(wb, wo.attn2d_w), wptr(wb, wo.attn2d_b), mask, act_2d, bias_2d, L, eps);
  } else {
    dim3 grid_p(L, (L + 15) / 16);
    mf_pair_ln_attn2d_lhl_fwd_kernel<<<grid_p, 128, 0, stream>>>(
        a->pair_in, wptr(wb, wo.pair_ln_scale), wptr(wb, wo.pair_ln_offset),
        wptr(wb, wo.attn2d_w), wptr(wb, wo.attn2d_b), mask, act_2d, bias_2d, L, eps);
  }
  TC2_MF_CHECK_LAST_KERNEL();

  // 4. Initialize rigid0 directly into tape rigid_prev[0] when save (ZERO memcpy!)
  float* R_ping = fptr(sc, sl.rigid_ping_R);
  float* T_ping = fptr(sc, sl.rigid_ping_T);
  float* R_pong = fptr(sc, sl.rigid_pong_R);
  float* T_pong = fptr(sc, sl.rigid_pong_T);
  float* R0_dst = save ? fptr(tp, tl.rigid_prev_R) : R_ping;
  float* T0_dst = save ? fptr(tp, tl.rigid_prev_T) : T_ping;
  mf_init_rigids_kernel<<<(L + 127) / 128, 128, 0, stream>>>(
      a->init_rigid_in, mask, R0_dst, T0_dst, L);
  TC2_MF_CHECK_LAST_KERNEL();

  float* h_a = fptr(sc, sl.h_384_a);
  float* h_b = fptr(sc, sl.h_384_b);
  const float* cur_act = act0_dst;
  const float* cur_R = R0_dst;
  const float* cur_T = T0_dst;
  float* next_R = R_pong;
  float* next_T = T_pong;
  const float* final_act_ptr = nullptr;

  dim3 grid_qkv(24, (L + 31) / 32);
  dim3 grid_sp((L + 3) / 4, kH);
  const bool use_w11 = sm_w11_active_for_l(L);
  const bool use_pdl = sm_pdl_enabled();
  const bool use_sk_fwd = (NL >= 3) && (L < 400);
  float* sk_ws = fptr(sc, sl.d_res2d_all);  // Unused backward scratch: NL*L*1536 floats (>= 4*L*1152 & 8*L*384 when NL>=3).

  // 5. 8-iteration FoldIteration loop (ZERO cudaMemcpyAsync, ZERO bias_relu/relu_copy!)
  for (int t = 0; t < NL; ++t) {
    const bool is_last = (t == NL - 1);
    float* R_out_t = save ? (fptr(tp, tl.rigid_out_R) + static_cast<int64_t>(t) * L * 9) : next_R;
    float* T_out_t = save ? (fptr(tp, tl.rigid_out_T) + static_cast<int64_t>(t) * L * 3) : next_T;
    float* R_next_prev = (save && !is_last) ? (fptr(tp, tl.rigid_prev_R) + static_cast<int64_t>(t + 1) * L * 9) : nullptr;
    float* T_next_prev = (save && !is_last) ? (fptr(tp, tl.rigid_prev_T) + static_cast<int64_t>(t + 1) * L * 3) : nullptr;

    // 5a. Mega-Fused QKV GEMM:
    //   - W11-5 in-graph winners: 224<=L<400 -> wsk_16x48 (0 global partials);
    //     L<224 or L>=400 (NL>=3) -> sk4_32x64 + sk4_qkv_reduce_prep (beats prep32x48 by 18.6 us @ L=624!).
    float* qkv_glob = save ? (fptr(tp, tl.qkv_glob) + static_cast<int64_t>(t) * L * kQkvDim)
                           : fptr(sc, sl.qkv_glob_tmp);
    float* qkv_loc = save ? (fptr(tp, tl.qkv_loc_pts) + static_cast<int64_t>(t) * L * kLocPtsDim)
                          : nullptr;
    const bool use_qkv_wsk48 = use_w11 && (L >= 224 && L < 400);
    const bool use_qkv_sk4 = (NL >= 3) && (use_w11 ? !use_qkv_wsk48 : (L < 400));
    if (use_qkv_wsk48) {
      const dim3 g_qkv16(24, (L + 15) / 16);
      const uint8_t pdl_u8 = use_pdl ? 1u : 0u;
      if (save) {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
        if (use_pdl) {
          TC2_MF_CHECK_CUDA_ERR(tc2::trunk::l2_pdl::launch_kernel_pdl(
              g_qkv16, dim3(128), 0, stream, true,
              mf_wsk_16x48_qkv_prep_fwd_kernel<true>,
              cur_act, wptr(wb, wo.qkv_all_w), wptr(wb, wo.qkv_all_b), cur_R, cur_T, mask,
              qkv_glob, qkv_loc, L, pdl_u8));
        } else
#endif
        {
          mf_wsk_16x48_qkv_prep_fwd_kernel<true><<<g_qkv16, 128, 0, stream>>>(
              cur_act, wptr(wb, wo.qkv_all_w), wptr(wb, wo.qkv_all_b), cur_R, cur_T, mask,
              qkv_glob, qkv_loc, L, pdl_u8);
        }
      } else {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
        if (use_pdl) {
          TC2_MF_CHECK_CUDA_ERR(tc2::trunk::l2_pdl::launch_kernel_pdl(
              g_qkv16, dim3(128), 0, stream, true,
              mf_wsk_16x48_qkv_prep_fwd_kernel<false>,
              cur_act, wptr(wb, wo.qkv_all_w), wptr(wb, wo.qkv_all_b), cur_R, cur_T, mask,
              qkv_glob, nullptr, L, pdl_u8));
        } else
#endif
        {
          mf_wsk_16x48_qkv_prep_fwd_kernel<false><<<g_qkv16, 128, 0, stream>>>(
              cur_act, wptr(wb, wo.qkv_all_w), wptr(wb, wo.qkv_all_b), cur_R, cur_T, mask,
              qkv_glob, nullptr, L, pdl_u8);
        }
      }
    } else if (use_qkv_sk4) {
      mf_gemm32x64_skp_f32_kernel<false><<<dim3(kQkvDim / 64, (L + 31) / 32, 4), 128, 0, stream>>>(
          cur_act, wptr(wb, wo.qkv_all_w), mask, sk_ws, L, kQkvDim, kCs, 4);
      TC2_MF_CHECK_LAST_KERNEL();
      if (save) {
        mf_sk4_qkv_reduce_prep_kernel<true><<<L, 192, 0, stream>>>(
            sk_ws, wptr(wb, wo.qkv_all_b), cur_R, cur_T, mask, qkv_glob, qkv_loc, L);
      } else {
        mf_sk4_qkv_reduce_prep_kernel<false><<<L, 192, 0, stream>>>(
            sk_ws, wptr(wb, wo.qkv_all_b), cur_R, cur_T, mask, qkv_glob, nullptr, L);
      }
    } else if (save) {
      mf_qkv_prep_fwd_kernel<true><<<grid_qkv, 192, 0, stream>>>(
          cur_act, wptr(wb, wo.qkv_all_w), wptr(wb, wo.qkv_all_b), cur_R, cur_T, mask,
          qkv_glob, qkv_loc, L);
    } else {
      mf_qkv_prep_fwd_kernel<false><<<grid_qkv, 192, 0, stream>>>(
          cur_act, wptr(wb, wo.qkv_all_w), wptr(wb, wo.qkv_all_b), cur_R, cur_T, mask,
          qkv_glob, nullptr, L);
    }
    TC2_MF_CHECK_LAST_KERNEL();

    // 5b. Fast Register-Logit (L<=256) IPA + 1.0x-act_2d float4 res_2d (exact IEEE FP32!)
    float* ipa_fa = save ? (fptr(tp, tl.ipa_final_act) + static_cast<int64_t>(t) * L * kOutIpaDim)
                         : fptr(sc, sl.final_act_tmp);
    float* attn_p = save ? (fptr(tp, tl.attn_unnorm) + static_cast<int64_t>(t) * L2 * kH)
                         : fptr(sc, sl.ds_tmp);
    float* attn_lse = save ? (fptr(tp, tl.attn_inv_l) + static_cast<int64_t>(t) * L * kH) : nullptr;
    // W11-5: Single-expf mf_ipa_fwd_v2_kernel wins strictly for L <= 256 (registers, 0 extra pass:
    // -0.177 ms @ L=195, -0.190 ms @ L=208). Keep mf_ipa_fwd_sp_kernel for L > 256 (W14-10 measured
    // 4-CTA/SM sp beats 3-CTA/SM dynamic-SMEM single-expf v3 by 0.8-2.6% across L=457..800).
    if (use_w11 && save && reg_l256) {
      mf_ipa_fwd_v2_kernel<true, true><<<grid_sp, 128, 0, stream>>>(
          qkv_glob, bias_2d, wptr(wb, wo.raw_point_weights), cur_R, cur_T, mask,
          ipa_fa, attn_p, attn_lse, L);
    } else if (use_w11 && !save && reg_l256) {
      mf_ipa_fwd_v2_kernel<false, true><<<grid_sp, 128, 0, stream>>>(
          qkv_glob, bias_2d, wptr(wb, wo.raw_point_weights), cur_R, cur_T, mask,
          ipa_fa, attn_p, nullptr, L);
    } else if (save && reg_l256) {
      mf_ipa_fwd_sp_kernel<true, true><<<grid_sp, 128, 0, stream>>>(
          qkv_glob, bias_2d, wptr(wb, wo.raw_point_weights), cur_R, cur_T, mask,
          ipa_fa, attn_p, attn_lse, L);
    } else if (save && !reg_l256) {
      mf_ipa_fwd_sp_kernel<true, false><<<grid_sp, 128, 0, stream>>>(
          qkv_glob, bias_2d, wptr(wb, wo.raw_point_weights), cur_R, cur_T, mask,
          ipa_fa, attn_p, attn_lse, L);
    } else if (!save && reg_l256) {
      mf_ipa_fwd_sp_kernel<false, true><<<grid_sp, 128, 0, stream>>>(
          qkv_glob, bias_2d, wptr(wb, wo.raw_point_weights), cur_R, cur_T, mask,
          ipa_fa, attn_p, nullptr, L);
    } else {
      mf_ipa_fwd_sp_kernel<false, false><<<grid_sp, 128, 0, stream>>>(
          qkv_glob, bias_2d, wptr(wb, wo.raw_point_weights), cur_R, cur_T, mask,
          ipa_fa, attn_p, nullptr, L);
    }
    TC2_MF_CHECK_LAST_KERNEL();

    // W11-5: In-graph H100 proved exact IEEE FP32 cuBLAS res2d beats mf_res2d_c64 by 1.67x-3.59x
    // across L=195..457 (saving -0.18ms @ 195, -0.41ms @ 244, -2.42ms @ 457!).
    // Safe for masked NaNs here because act_2d & attn_p are freshly zeroed on masked rows/cols!
    if (!use_w11 && !tf32 && L <= 520) {
      launch_mf_res2d_exact(attn_p, act_2d, mask, ipa_fa, L, stream);
      TC2_MF_CHECK_LAST_KERNEL();
    } else {
      Tc2Status st = cublas_ipa_res2d_fwd_mf(h, L, attn_p, act_2d, ipa_fa, tf32);
      if (st != TC2_OK) return st;
    }

    // 5c+5d. Fused IPA output_projection + bias + residual + dropout(site 0) + attention_layer_norm!
    const uint8_t* keep0 = use_drop ? (a->keep_sm_u8 + (static_cast<int64_t>(t) * 2 + 0) * n_lcs) : nullptr;
    float* attn_ln_x = save ? (fptr(tp, tl.attn_ln_x) + static_cast<int64_t>(t) * n_lcs) : fptr(sc, sl.ipa_out_tmp);
    float* post_attn_ln = save ? (fptr(tp, tl.post_attn_ln) + static_cast<int64_t>(t) * n_lcs) : act_pong;
    if (use_sk_fwd) {
      mf_gemm32x64_skp_f32_kernel<false><<<dim3(kCs / 64, (L + 31) / 32, 8), 128, 0, stream>>>(
          ipa_fa, wptr(wb, wo.out_proj_w), mask, sk_ws, L, kCs, kOutIpaDim, 8);
      TC2_MF_CHECK_LAST_KERNEL();
      mf_sk8_out_proj_ln_fwd_kernel<<<(L + 3) / 4, 128, 0, stream>>>(
          sk_ws, wptr(wb, wo.out_proj_b), cur_act, keep0, use_drop ? a->sm_kr_f32 : nullptr,
          wptr(wb, wo.attn_ln_scale), wptr(wb, wo.attn_ln_offset), mask, attn_ln_x, post_attn_ln, L, eps);
      TC2_MF_CHECK_LAST_KERNEL();
    } else if (L >= 400) {
      // Exact IEEE FP32 cuBLAS beats sk4/32x64 on large-M out_proj (624x384x2112: 38.45 vs 46.30 us).
      float* proj_tmp = fptr(sc, sl.ipa_out_tmp);
      const float alpha = 1.0f, beta = 0.0f;
      const cublasComputeType_t ctype =
          tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
      cublasStatus_t cst = cublasGemmEx(
          h, CUBLAS_OP_N, CUBLAS_OP_N, kCs, L, kOutIpaDim, &alpha,
          wptr(wb, wo.out_proj_w), CUDA_R_32F, kCs,
          ipa_fa, CUDA_R_32F, kOutIpaDim, &beta,
          proj_tmp, CUDA_R_32F, kCs, ctype,
          tf32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT);
      if (cst != CUBLAS_STATUS_SUCCESS) return TC2_ERR_CUDA;
      mf_post_res_drop_ln_fwd_kernel<<<(L + 3) / 4, 128, 0, stream>>>(
          proj_tmp, cur_act, wptr(wb, wo.out_proj_b), keep0, use_drop ? a->sm_kr_f32 : nullptr,
          wptr(wb, wo.attn_ln_scale), wptr(wb, wo.attn_ln_offset), mask,
          save ? attn_ln_x : nullptr, post_attn_ln, L, eps);
      TC2_MF_CHECK_LAST_KERNEL();
    } else {
      TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<3, false, false>(
          stream, ipa_fa, wptr(wb, wo.out_proj_w), wptr(wb, wo.out_proj_b),
          cur_act, keep0, use_drop ? a->sm_kr_f32 : nullptr, mask,
          attn_ln_x, L, kCs, kOutIpaDim));
      mf_ln384_inplace_or_copy_fwd_kernel<<<(L + 3) / 4, 128, 0, stream>>>(
          attn_ln_x, wptr(wb, wo.attn_ln_scale), wptr(wb, wo.attn_ln_offset), mask, post_attn_ln, L, eps);
      TC2_MF_CHECK_LAST_KERNEL();
    }

    // 5e. Transition (3 fused GEMMs: NO bias_relu, NO relu_fwd_copy!)
    float* th1 = save ? (fptr(tp, tl.trans_h1) + static_cast<int64_t>(t) * n_lcs) : h_a;
    TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<1, false, false>(
        stream, post_attn_ln, wptr(wb, wo.trans_w[0]), wptr(wb, wo.trans_b[0]),
        nullptr, nullptr, nullptr, mask, th1, L, kCs, kCs));

    float* th2 = save ? (fptr(tp, tl.trans_h2) + static_cast<int64_t>(t) * n_lcs) : h_b;
    TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<1, false, true>(
        stream, th1, wptr(wb, wo.trans_w[1]), wptr(wb, wo.trans_b[1]),
        nullptr, nullptr, nullptr, mask, th2, L, kCs, kCs));

    const uint8_t* keep1 = use_drop ? (a->keep_sm_u8 + (static_cast<int64_t>(t) * 2 + 1) * n_lcs) : nullptr;
    float* trans_ln_x = save ? (fptr(tp, tl.trans_ln_x) + static_cast<int64_t>(t) * n_lcs) : fptr(sc, sl.ipa_out_tmp);
    TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<3, false, true>(
        stream, th2, wptr(wb, wo.trans_w[2]), wptr(wb, wo.trans_b[2]),
        post_attn_ln, keep1, use_drop ? a->sm_kr_f32 : nullptr, mask,
        trans_ln_x, L, kCs, kCs));

    // 5f. Mega-Fused trans_ln + quat_rigid(384->6) + rigid_compose + dual saves (act_in[t+1] / act_out / R_prev[t+1])!
    float* post_trans_ln = save ? (fptr(tp, tl.post_trans_ln) + static_cast<int64_t>(t) * n_lcs)
                                : (is_last ? a->act_out : act_ping);
    float* post_dup = save ? (is_last ? a->act_out
                                      : (fptr(tp, tl.act_in) + static_cast<int64_t>(t + 1) * n_lcs))
                           : nullptr;
    float* traj_t = a->traj_out ? (a->traj_out + static_cast<int64_t>(t) * L * 12) : nullptr;
    mf_ln_quat_compose_fwd_kernel<<<(L + 3) / 4, 128, 0, stream>>>(
        trans_ln_x, wptr(wb, wo.trans_ln_scale), wptr(wb, wo.trans_ln_offset),
        wptr(wb, wo.quat_w), wptr(wb, wo.quat_b),
        cur_R, cur_T, mask, post_trans_ln, post_dup,
        R_out_t, T_out_t, R_next_prev, T_next_prev,
        save ? (fptr(tp, tl.quat_u) + static_cast<int64_t>(t) * L * 4) : nullptr,
        save ? (fptr(tp, tl.quat_inv_n) + static_cast<int64_t>(t) * L) : nullptr,
        save ? (fptr(tp, tl.trans_u) + static_cast<int64_t>(t) * L * 3) : nullptr,
        traj_t, pos_scale, eps, L);
    TC2_MF_CHECK_LAST_KERNEL();

    cur_act = post_trans_ln;
    final_act_ptr = post_trans_ln;
    if (save) {
      cur_R = R_out_t;
      cur_T = T_out_t;
    } else {
      float* tr = const_cast<float*>(cur_R);
      float* tt = const_cast<float*>(cur_T);
      cur_R = next_R; cur_T = next_T;
      next_R = tr; next_T = tt;
    }
  }

  // 6. Final-iter REC0_BB_ONLY or 6 cp.async sk4 GEMMs + tiny Sidechain Geometry!
  if (rec0) {
    mf_rec0_bb_only_fwd_kernel<<<(L + 127) / 128, 128, 0, stream>>>(
        cur_R, cur_T, a->aatype_i32, mask, a->final_atom14_out, a->final_atom37_out,
        a->angles_out, pos_scale, L);
    TC2_MF_CHECK_LAST_KERNEL();
    return TC2_OK;
  }

  float* sc_h0 = save ? fptr(tp, tl.sc_h0) : h_b;
  float* sc_r1a = save ? fptr(tp, tl.sc_r1a) : fptr(sc, sl.ipa_out_tmp);
  float* sc_h1 = save ? fptr(tp, tl.sc_h1) : h_a;
  float* sc_r2a = save ? fptr(tp, tl.sc_r2a) : fptr(sc, sl.ipa_out_tmp);
  float* sc_h2 = save ? fptr(tp, tl.sc_h2) : h_b;
  float* sc_in0_tmp = save ? fptr(tp, tl.sc_r1a) : h_a;

  TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<1, false, true>(
      stream, final_act_ptr, wptr(wb, wo.sc_in0_w), wptr(wb, wo.sc_in0_b),
      nullptr, nullptr, nullptr, mask, sc_in0_tmp, L, kScC, kCs));
  TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<3, false, true>(
      stream, initial_act, wptr(wb, wo.sc_in1_w), wptr(wb, wo.sc_in1_b),
      sc_in0_tmp, nullptr, nullptr, mask, sc_h0, L, kScC, kCs));
  TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<1, false, true>(
      stream, sc_h0, wptr(wb, wo.sc_r1a_w), wptr(wb, wo.sc_r1a_b),
      nullptr, nullptr, nullptr, mask, sc_r1a, L, kScC, kScC));
  TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<3, false, true>(
      stream, sc_r1a, wptr(wb, wo.sc_r1b_w), wptr(wb, wo.sc_r1b_b),
      sc_h0, nullptr, nullptr, mask, sc_h1, L, kScC, kScC));
  TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<1, false, true>(
      stream, sc_h1, wptr(wb, wo.sc_r2a_w), wptr(wb, wo.sc_r2a_b),
      nullptr, nullptr, nullptr, mask, sc_r2a, L, kScC, kScC));
  TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<3, false, true>(
      stream, sc_r2a, wptr(wb, wo.sc_r2b_w), wptr(wb, wo.sc_r2b_b),
      sc_h1, nullptr, nullptr, mask, sc_h2, L, kScC, kScC));

  if (save) {
    mf_sidechain_geom_fwd_kernel<true><<<L, 128, 0, stream>>>(
        sc_h2, cur_R, cur_T, a->aatype_i32, mask,
        wptr(wb, wo.sc_ang_w), wptr(wb, wo.sc_ang_b),
        a->angles_out, a->final_atom14_out, a->final_atom37_out,
        fptr(tp, tl.sc_unnorm_ang), fptr(tp, tl.sc_angles),
        fptr(tp, tl.sc_local_R), fptr(tp, tl.sc_local_T),
        fptr(tp, tl.sc_frames_R), fptr(tp, tl.sc_frames_T),
        pos_scale, L);
  } else {
    mf_sidechain_geom_fwd_kernel<false><<<L, 128, 0, stream>>>(
        sc_h2, cur_R, cur_T, a->aatype_i32, mask,
        wptr(wb, wo.sc_ang_w), wptr(wb, wo.sc_ang_b),
        a->angles_out, a->final_atom14_out, a->final_atom37_out,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        pos_scale, L);
  }
  TC2_MF_CHECK_LAST_KERNEL();
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_sm_mf_backward(const Tc2SmBwdArgs* a) {
  Tc2Status vst = tc2_trunk_sm_validate_bwd_args(a);
  if (vst != TC2_OK) return vst;

  Tc2SmWeightOffsets wo{};
  if (!tc2::trunk::sm_build_weight_offsets(&wo)) return TC2_ERR_OVERFLOW;
  const tc2::trunk::SmTapeLayout tl = tc2::trunk::sm_build_tape_layout(*a->dims);
  const tc2::trunk::SmScratchLayout sl = tc2::trunk::sm_build_scratch_layout(*a->dims);
  if (!tl.valid || !sl.valid) return TC2_ERR_OVERFLOW;

  if (a->dims->use_bf16_pair_cache != 0) {
    return tc2::trunk::sm_cuda_backward(a, wo, tl, sl);
  }

  using namespace tc2::trunk;
  using namespace tc2::trunk::sm_mf;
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
  const bool tf32 = (a->dims->use_tf32_gemm != 0);
  const bool reg_l256 = (L <= 256);

  const void* wb = a->ctx->weight_slab_base;
  const void* tp = a->ctx->tape_base;
  void* sc = a->ctx->scratch_ptr;
  const uint8_t* mask = a->masks->seq_mask_u8;
  const int64_t L2 = static_cast<int64_t>(L) * L;
  const int64_t n_lcs = static_cast<int64_t>(L) * kCs;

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
  float* d_ha = fptr(sc, sl.d_h_384_a);
  float* d_hb = fptr(sc, sl.d_h_384_b);

  // 1. Sidechain Geom Bwd + 6 cp.async sk4 GEMMs (or REC0_BB_ONLY Bwd) — ZERO memsets/copies!
  const int last = NL - 1;
  if (rec0) {
    mf_rec0_bb_only_bwd_init_kernel<<<L, 128, 0, stream>>>(
        a->d_final_atom37_in, a->d_act_in, a->aatype_i32, mask,
        d_R_sc, d_T_sc, d_act_cur, d_init_act_sc, pos_scale, L);
    TC2_MF_CHECK_LAST_KERNEL();
  } else {
    const float* R_last = cfptr(tp, tl.rigid_out_R) + static_cast<int64_t>(last) * L * 9;
    const float* post_trans_last = cfptr(tp, tl.post_trans_ln) + static_cast<int64_t>(last) * n_lcs;
    mf_sidechain_geom_bwd_kernel<<<L, 128, 0, stream>>>(
        R_last, cfptr(tp, tl.sc_h2), cfptr(tp, tl.sc_unnorm_ang), cfptr(tp, tl.sc_angles),
        cfptr(tp, tl.sc_local_R), cfptr(tp, tl.sc_local_T),
        a->d_final_atom14_in, a->d_final_atom37_in, a->d_angles_in,
        a->aatype_i32, mask, wptr(wb, wo.sc_ang_w),
        d_R_sc, d_T_sc, d_ha, pos_scale, L);
    TC2_MF_CHECK_LAST_KERNEL();
    TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<2, true, false>(
        stream, d_ha, wptr(wb, wo.sc_r2b_w), cfptr(tp, tl.sc_r2a), nullptr,
        nullptr, nullptr, mask, d_hb, L, kScC, kScC));
    TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<5, true, false>(
        stream, d_hb, wptr(wb, wo.sc_r2a_w), cfptr(tp, tl.sc_h1), nullptr,
        nullptr, nullptr, mask, d_ha, L, kScC, kScC));
    TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<2, true, false>(
        stream, d_ha, wptr(wb, wo.sc_r1b_w), cfptr(tp, tl.sc_r1a), nullptr,
        nullptr, nullptr, mask, d_hb, L, kScC, kScC));
    TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<5, true, false>(
        stream, d_hb, wptr(wb, wo.sc_r1a_w), cfptr(tp, tl.sc_h0), nullptr,
        nullptr, nullptr, mask, d_ha, L, kScC, kScC));
    if (a->d_act_in) {
      TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<5, true, false>(
          stream, d_ha, wptr(wb, wo.sc_in0_w), post_trans_last, a->d_act_in,
          nullptr, nullptr, mask, d_act_cur, L, kCs, kScC));
    } else {
      TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<2, true, false>(
          stream, d_ha, wptr(wb, wo.sc_in0_w), post_trans_last, nullptr,
          nullptr, nullptr, mask, d_act_cur, L, kCs, kScC));
    }
    TC2_MF_CHECK_LAST_KERNEL();
    TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<2, true, false>(
        stream, d_ha, wptr(wb, wo.sc_in1_w), cfptr(tp, tl.init_act), nullptr,
        nullptr, nullptr, mask, d_init_act_sc, L, kCs, kScC));
    TC2_MF_CHECK_LAST_KERNEL();
  }

  const float* act_2d = cfptr(tp, tl.act_2d);
  float* sk_bwd_ws = fptr(sc, sl.act_2d_tmp);  // Forward-only scratch: L*L*128 floats (fits 4*L*2112 when L>=66, 4*L*384 when L>=12).
  const bool cache_p_q_sp = sm_w11_active_for_l(L) && !reg_l256 && L <= 1024;
  const size_t smem_q_sp = ((!reg_l256 && L <= 1024) ? ((cache_p_q_sp ? 8ULL : 4ULL) * L) : 0ULL) * sizeof(float);
  dim3 grid_qsp((L + 3) / 4, kH);
  dim3 grid_kv((L + 7) / 8, kH);
  dim3 grid_kv16((L + 15) / 16, kH);

  // 2. Reverse 8-iteration FoldIteration loop
  for (int t = NL - 1; t >= 0; --t) {
    const bool is_last = (t == NL - 1);
    const float* d_traj_t = a->d_traj_in ? (a->d_traj_in + static_cast<int64_t>(t) * L * 12) : nullptr;
    const float* R_prev_t = cfptr(tp, tl.rigid_prev_R) + static_cast<int64_t>(t) * L * 9;
    const float* T_prev_t = cfptr(tp, tl.rigid_prev_T) + static_cast<int64_t>(t) * L * 3;
    const float* quat_u_t = cfptr(tp, tl.quat_u) + static_cast<int64_t>(t) * L * 4;
    const float* quat_in_t = cfptr(tp, tl.quat_inv_n) + static_cast<int64_t>(t) * L;
    const float* trans_u_t = cfptr(tp, tl.trans_u) + static_cast<int64_t>(t) * L * 3;
    const uint8_t* keep1 = use_drop ? (a->keep_sm_u8 + (static_cast<int64_t>(t) * 2 + 1) * n_lcs) : nullptr;
    const float* trans_ln_x = cfptr(tp, tl.trans_ln_x) + static_cast<int64_t>(t) * n_lcs;

    // 2a. Mega-Fused QuatRigid+Compose Bwd + d_act_cur += d_quat@W^T + Trans LN+Drop Bwd!
    mf_quat_compose_ln_bwd_kernel<<<(L + 3) / 4, 128, 0, stream>>>(
        R_prev_t, quat_u_t, quat_in_t, trans_u_t, d_traj_t,
        is_last ? d_R_sc : nullptr, is_last ? d_T_sc : nullptr,
        is_last ? nullptr : d_R_carry, is_last ? nullptr : d_T_carry,
        wptr(wb, wo.quat_w), trans_ln_x, d_act_cur,
        keep1, use_drop ? a->sm_kr_f32 : nullptr,
        wptr(wb, wo.trans_ln_scale), mask,
        d_R_prev, d_T_prev, d_act_tmp, pos_scale, stop_rot, eps, L);
    TC2_MF_CHECK_LAST_KERNEL();

    // 2b. Transition backward (3 fused GEMMs: ZERO relu_bwd kernels!)
    TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<2, true, false>(
        stream, d_act_tmp, wptr(wb, wo.trans_w[2]),
        cfptr(tp, tl.trans_h2) + static_cast<int64_t>(t) * n_lcs,
        nullptr, nullptr, nullptr, mask, d_ha, L, kCs, kCs));
    TC2_MF_CHECK_LAST_KERNEL();

    TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<2, true, false>(
        stream, d_ha, wptr(wb, wo.trans_w[1]),
        cfptr(tp, tl.trans_h1) + static_cast<int64_t>(t) * n_lcs,
        nullptr, nullptr, nullptr, mask, d_hb, L, kCs, kCs));
    TC2_MF_CHECK_LAST_KERNEL();

    TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<4, true, false>(
        stream, d_hb, wptr(wb, wo.trans_w[0]), nullptr, nullptr,
        nullptr, nullptr, mask, d_act_tmp, L, kCs, kCs));
    TC2_MF_CHECK_LAST_KERNEL();

    // 2c. Attention LN + dropout(site 0) backward
    const uint8_t* keep0 = use_drop ? (a->keep_sm_u8 + (static_cast<int64_t>(t) * 2 + 0) * n_lcs) : nullptr;
    const float* attn_ln_x = cfptr(tp, tl.attn_ln_x) + static_cast<int64_t>(t) * n_lcs;
    mf_post_res_drop_ln_bwd_kernel<<<(L + 3) / 4, 128, 0, stream>>>(
        attn_ln_x, d_act_tmp, keep0, use_drop ? a->sm_kr_f32 : nullptr,
        wptr(wb, wo.attn_ln_scale), mask, d_act_cur, L, eps);
    TC2_MF_CHECK_LAST_KERNEL();

    // 2d. IPA output_projection backward: d_final_act = d_act_cur @ W_o^T
    //     W11-5: exact IEEE FP32 cuBLAS beats sk4/wsk4/32x64 across L=195..624 (zero global Split-K workspace!).
    if (sm_w11_active_for_l(L) && L >= 64) {
      const float alpha = 1.0f, beta = 0.0f;
      const cublasComputeType_t ctype =
          tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
      cublasStatus_t cst = cublasGemmEx(
          h, CUBLAS_OP_T, CUBLAS_OP_N, kOutIpaDim, L, kCs, &alpha,
          wptr(wb, wo.out_proj_w), CUDA_R_32F, kCs,
          d_act_cur, CUDA_R_32F, kCs, &beta,
          d_final_act, CUDA_R_32F, kOutIpaDim, ctype,
          tf32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT);
      if (cst != CUBLAS_STATUS_SUCCESS) return TC2_ERR_CUDA;
    } else if (L >= 66 && L < 400) {
      mf_gemm32x64_skp_f32_kernel<true><<<dim3(kOutIpaDim / 64, (L + 31) / 32, 4), 128, 0, stream>>>(
          d_act_cur, wptr(wb, wo.out_proj_w), mask, sk_bwd_ws, L, kOutIpaDim, kCs, 4);
      TC2_MF_CHECK_LAST_KERNEL();
      const int n4_fa = (L * kOutIpaDim) >> 2;
      mf_sk_reduce_kernel<4, 0><<<(n4_fa + 255) / 256, 256, 0, stream>>>(
          sk_bwd_ws, mask, d_final_act, L, kOutIpaDim);
    } else {
      TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<0, true, false>(
          stream, d_act_cur, wptr(wb, wo.out_proj_w), nullptr, nullptr,
          nullptr, nullptr, mask, d_final_act, L, kOutIpaDim, kCs));
    }
    TC2_MF_CHECK_LAST_KERNEL();

    const float* ipa_fa = cfptr(tp, tl.ipa_final_act) + static_cast<int64_t>(t) * L * kOutIpaDim;
    const float* qkv_glob = cfptr(tp, tl.qkv_glob) + static_cast<int64_t>(t) * L * kQkvDim;
    const float* qkv_loc = cfptr(tp, tl.qkv_loc_pts) + static_cast<int64_t>(t) * L * kLocPtsDim;
    const float* attn_p = cfptr(tp, tl.attn_unnorm) + static_cast<int64_t>(t) * L2 * kH;
    const int64_t r2d_stride = static_cast<int64_t>(L) * kH * kCz;

    // 2e. 1-point-per-thread prep_local FUSED with d_res2d extract (46x faster!)
    mf_ipa_bwd_prep_local_extract_kernel<<<L, 128, 0, stream>>>(
        ipa_fa, d_final_act, R_prev_t, mask, d_res_pt_glob,
        d_res2d_all + static_cast<int64_t>(t) * r2d_stride, d_R_prev, d_T_prev, L);
    TC2_MF_CHECK_LAST_KERNEL();

    // 2f. Sub-warp Exact-FP32 1.0x-act_2d da2d_bwd (beats cuBLAS even at L=624: 120.9 vs 142.9 us!)
    if (!tf32 && L <= 224) {
      mf_da2d_v4_kernel<64, 8, 8><<<dim3(L, (L + 63) / 64), 256, 0, stream>>>(
          d_final_act, act_2d, mask, ds_tmp, L);
      TC2_MF_CHECK_LAST_KERNEL();
    } else if (!tf32 && (sm_w11_active_for_l(L) || L <= 520)) {
      mf_da2d_v4_kernel<32, 4, 4><<<dim3(L, (L + 31) / 32), 128, 0, stream>>>(
          d_final_act, act_2d, mask, ds_tmp, L);
      TC2_MF_CHECK_LAST_KERNEL();
    } else {
      Tc2Status st = cublas_ipa_da2d_bwd_mf(h, L, d_final_act, act_2d, ds_tmp, tf32);
      if (st != TC2_OK) return st;
    }

    // 2g. Fast register-resident bwd_q (is_last overwrites d_bias_sum -> ZERO memset!)
    if (is_last && reg_l256) {
      mf_ipa_bwd_q_sp_kernel<true, true><<<grid_qsp, 128, smem_q_sp, stream>>>(
          qkv_glob, attn_p, d_final_act, d_res_pt_glob, wptr(wb, wo.raw_point_weights),
          mask, ds_tmp, d_bias_sum, d_qkv, nullptr, L);
    } else if (is_last && cache_p_q_sp) {
      mf_ipa_bwd_q_sp_kernel<true, false, true><<<grid_qsp, 128, smem_q_sp, stream>>>(
          qkv_glob, attn_p, d_final_act, d_res_pt_glob, wptr(wb, wo.raw_point_weights),
          mask, ds_tmp, d_bias_sum, d_qkv, nullptr, L);
    } else if (is_last && !reg_l256) {
      mf_ipa_bwd_q_sp_kernel<true, false><<<grid_qsp, 128, smem_q_sp, stream>>>(
          qkv_glob, attn_p, d_final_act, d_res_pt_glob, wptr(wb, wo.raw_point_weights),
          mask, ds_tmp, d_bias_sum, d_qkv, nullptr, L);
    } else if (!is_last && reg_l256) {
      mf_ipa_bwd_q_sp_kernel<false, true><<<grid_qsp, 128, smem_q_sp, stream>>>(
          qkv_glob, attn_p, d_final_act, d_res_pt_glob, wptr(wb, wo.raw_point_weights),
          mask, ds_tmp, d_bias_sum, d_qkv, nullptr, L);
    } else if (!is_last && cache_p_q_sp) {
      mf_ipa_bwd_q_sp_kernel<false, false, true><<<grid_qsp, 128, smem_q_sp, stream>>>(
          qkv_glob, attn_p, d_final_act, d_res_pt_glob, wptr(wb, wo.raw_point_weights),
          mask, ds_tmp, d_bias_sum, d_qkv, nullptr, L);
    } else {
      mf_ipa_bwd_q_sp_kernel<false, false><<<grid_qsp, 128, smem_q_sp, stream>>>(
          qkv_glob, attn_p, d_final_act, d_res_pt_glob, wptr(wb, wo.raw_point_weights),
          mask, ds_tmp, d_bias_sum, d_qkv, nullptr, L);
    }
    TC2_MF_CHECK_LAST_KERNEL();

    // 2h. Zero-divergence 5-warp BJ=16 (W14-10, L>=256) / BJ=8 BI=32 IPA backward KV (0 div/mod, 0 atomics!)
    if (sm_w11_active_for_l(L) && L >= 256) {
      mf_ipa_bwd_kv_bj16_kernel<<<grid_kv16, 160, 0, stream>>>(
          qkv_glob, attn_p, ds_tmp, d_final_act, d_res_pt_glob,
          wptr(wb, wo.raw_point_weights), mask, d_qkv, L);
    } else {
      mf_ipa_bwd_kv_bj8_kernel<<<grid_kv, 160, 0, stream>>>(
          qkv_glob, attn_p, ds_tmp, d_final_act, d_res_pt_glob,
          wptr(wb, wo.raw_point_weights), mask, d_qkv, L);
    }
    TC2_MF_CHECK_LAST_KERNEL();

    // 2i. 1-point-per-thread points_to_local (46x faster!)
    mf_ipa_bwd_points_to_local_kernel<<<L, 192, 0, stream>>>(
        qkv_loc, R_prev_t, mask, d_qkv, d_R_prev, d_T_prev, L);
    TC2_MF_CHECK_LAST_KERNEL();

    // 2j. Packed 1-GEMM QKV backward: d_act_cur += d_qkv @ W_qkv^T
    //     W11-5: exact IEEE FP32 cuBLAS beta=1.0 beats sk4+red/32x64 across L=195..624 (-12.3 us @ L=624!).
    //     Masked rows are strictly 0.0f in both d_qkv and d_act_cur (exact 0.0f preserved).
    if (sm_w11_active_for_l(L) && L >= 64) {
      const float alpha = 1.0f, beta = 1.0f;
      // Match legacy structure_ipa_tu.cu: QKV backward stays exact IEEE FP32.
      cublasStatus_t cst = cublasGemmEx(
          h, CUBLAS_OP_T, CUBLAS_OP_N, kCs, L, kQkvDim, &alpha,
          wptr(wb, wo.qkv_all_w), CUDA_R_32F, kQkvDim,
          d_qkv, CUDA_R_32F, kQkvDim, &beta,
          d_act_cur, CUDA_R_32F, kCs, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
      if (cst != CUBLAS_STATUS_SUCCESS) return TC2_ERR_CUDA;
    } else if (L >= 12 && L <= 512) {
      mf_gemm32x64_skp_f32_kernel<true><<<dim3(kCs / 64, (L + 31) / 32, 4), 128, 0, stream>>>(
          d_qkv, wptr(wb, wo.qkv_all_w), mask, sk_bwd_ws, L, kCs, kQkvDim, 4);
      TC2_MF_CHECK_LAST_KERNEL();
      const int n4_cs = (L * kCs) >> 2;
      mf_sk_reduce_kernel<4, 4><<<(n4_cs + 255) / 256, 256, 0, stream>>>(
          sk_bwd_ws, mask, d_act_cur, L, kCs);
    } else {
      TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<4, true, false>(
          stream, d_qkv, wptr(wb, wo.qkv_all_w), nullptr, nullptr,
          nullptr, nullptr, mask, d_act_cur, L, kCs, kQkvDim));
    }
    TC2_MF_CHECK_LAST_KERNEL();

    float* tmp_r = d_R_carry; d_R_carry = d_R_prev; d_R_prev = tmp_r;
    float* tmp_t = d_T_carry; d_T_carry = d_T_prev; d_T_prev = tmp_t;
  }

  // 3. Optional d_init_act_out (already masked by launch_mf_gemm<4>)
  if (a->d_init_act_out) {
    cudaError_t ce = cudaMemcpyAsync(
        a->d_init_act_out, d_act_cur, static_cast<size_t>(n_lcs) * sizeof(float),
        cudaMemcpyDeviceToDevice, stream);
    if (ce != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 4. Reverse initial_projection + add d_init_act_sc -> single_ln_bwd -> d_single_out
  TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<4, true, false>(
      stream, d_act_cur, wptr(wb, wo.init_proj_w), nullptr, nullptr,
      nullptr, nullptr, mask, d_init_act_sc, L, kCs, kCs));
  TC2_MF_CHECK_LAST_KERNEL();
  mf_single_ln_bwd_kernel<<<(L + 3) / 4, 128, 0, stream>>>(
      a->single_in, d_init_act_sc, a->d_single_out, wptr(wb, wo.single_ln_scale),
      mask, L, eps);
  TC2_MF_CHECK_LAST_KERNEL();

  // 5. Fast Fused 8-iter d_pair + pair_ln_bwd -> d_pair_out
  if (sm_w11_active_for_l(L) && L > 256) {
    dim3 grid_pair((L + 31) / 32, L);
    mf_d_pair_fused_w8_kernel<<<grid_pair, 256, 0, stream>>>(
        a->pair_in, cfptr(tp, tl.attn_unnorm), d_res2d_all, d_bias_sum,
        wptr(wb, wo.attn2d_w), wptr(wb, wo.pair_ln_scale),
        mask, a->d_pair_out, NL, L, eps);
  } else {
    dim3 grid_pair(L, (L + 31) / 32);
    mf_d_pair_fused_kernel<<<grid_pair, 128, 0, stream>>>(
        a->pair_in, cfptr(tp, tl.attn_unnorm), d_res2d_all, d_bias_sum,
        wptr(wb, wo.attn2d_w), wptr(wb, wo.pair_ln_scale),
        mask, a->d_pair_out, NL, L, eps);
  }
  TC2_MF_CHECK_LAST_KERNEL();
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_sm_mf_ipa_forward(const Tc2SmIpaFwdArgs* a) {
  using namespace tc2::trunk;
  using namespace tc2::trunk::sm_mf;
  if (!a) return TC2_ERR_INVALID_ARG;
  if (!a->act_in || !a->pair_act_in || !a->bias_2d_in || !a->rot_in || !a->trans_in || !a->out) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!mf_aligned(a->act_in, 16) || !mf_aligned(a->pair_act_in, 16) || !mf_aligned(a->bias_2d_in, 16) ||
      !mf_aligned(a->rot_in, 4) || !mf_aligned(a->trans_in, 4) || !mf_aligned(a->out, 16)) {
    return TC2_ERR_INVALID_ARG;
  }
  Tc2SmWeightOffsets wo{};
  SmScratchLayout sl{};
  Tc2Status st = mf_validate_ipa_common(a->ctx, a->dims, a->masks, a->weight_desc, &wo, &sl);
  if (st != TC2_OK) return st;
  const uint64_t L = a->dims->L, L2 = L * L;
  std::vector<MfRange> rs;
  bool ok = mf_push(rs, a->ctx->weight_slab_base, a->weight_desc->slab_bytes, false) &&
            mf_push(rs, a->ctx->scratch_ptr, sl.total_bytes, true) &&
            mf_push(rs, a->ctx->cublas_ws_ptr, a->ctx->cublas_ws_bytes, true) &&
            mf_push(rs, a->masks->seq_mask_u8, L, false) &&
            mf_push(rs, a->act_in, L * kCs * 4ULL, false) &&
            mf_push(rs, a->pair_act_in, L2 * kCz * 4ULL, false) &&
            mf_push(rs, a->bias_2d_in, L2 * kH * 4ULL, false) &&
            mf_push(rs, a->rot_in, L * 9ULL * 4ULL, false) &&
            mf_push(rs, a->trans_in, L * 3ULL * 4ULL, false) &&
            mf_push(rs, a->out, L * kCs * 4ULL, true);
  if (!ok) return TC2_ERR_OVERFLOW;
  if (!mf_no_overlap(rs)) return TC2_ERR_INVALID_ARG;

  cudaStream_t stream = static_cast<cudaStream_t>(a->ctx->stream);
  tc2_fj_runtime::ScopedCublasHandle ch(
      static_cast<int>(a->ctx->device_ordinal), stream, a->ctx->cublas_ws_ptr);
  cublasHandle_t h = ch.get();
  if (!h) return TC2_ERR_CAPTURE_UNSAFE;

  const int Li = static_cast<int>(L);
  const void* wb = a->ctx->weight_slab_base;
  void* sc = a->ctx->scratch_ptr;
  const uint8_t* mask = a->masks->seq_mask_u8;
  float* qkv_glob = fptr(sc, sl.qkv_glob_tmp);
  float* bias_lhl = fptr(sc, sl.bias_2d_tmp);
  float* attn_p = fptr(sc, sl.ds_tmp);
  float* final_act = fptr(sc, sl.final_act_tmp);

  mf_qkv_prep_fwd_kernel<false><<<dim3(24, (Li + 31) / 32), 192, 0, stream>>>(
      a->act_in, wptr(wb, wo.qkv_all_w), wptr(wb, wo.qkv_all_b), a->rot_in, a->trans_in, mask,
      qkv_glob, nullptr, Li);
  TC2_MF_CHECK_LAST_KERNEL();
  mf_bias_add_transpose_lhl_ipa_kernel<<<dim3(Li, (Li + 15) / 16), 128, 0, stream>>>(
      a->bias_2d_in, mask, bias_lhl, Li);
  TC2_MF_CHECK_LAST_KERNEL();
  if (Li <= 256) {
    mf_ipa_fwd_sp_kernel<false, true><<<dim3((Li + 3) / 4, kH), 128, 0, stream>>>(
        qkv_glob, bias_lhl, wptr(wb, wo.raw_point_weights), a->rot_in, a->trans_in, mask,
        final_act, attn_p, nullptr, Li);
  } else {
    mf_ipa_fwd_sp_kernel<false, false><<<dim3((Li + 3) / 4, kH), 128, 0, stream>>>(
        qkv_glob, bias_lhl, wptr(wb, wo.raw_point_weights), a->rot_in, a->trans_in, mask,
        final_act, attn_p, nullptr, Li);
  }
  TC2_MF_CHECK_LAST_KERNEL();
  // Standalone IPA always uses mask-aware res_2d kernel so masked NaNs in pair_act_in never contaminate live rows (even for L > 520).
  (void)h;
  launch_mf_res2d_exact(attn_p, a->pair_act_in, mask, final_act, Li, stream);
  TC2_MF_CHECK_LAST_KERNEL();
  TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<0, false, false>(
      stream, final_act, wptr(wb, wo.out_proj_w), wptr(wb, wo.out_proj_b),
      nullptr, nullptr, nullptr, mask, a->out, Li, kCs, kOutIpaDim));
  TC2_MF_CHECK_LAST_KERNEL();
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_sm_mf_ipa_backward(const Tc2SmIpaBwdArgs* a) {
  using namespace tc2::trunk;
  using namespace tc2::trunk::sm_mf;
  if (!a) return TC2_ERR_INVALID_ARG;
  if (!a->act_in || !a->pair_act_in || !a->bias_2d_in || !a->rot_in || !a->trans_in ||
      !a->d_out_in || !a->d_act_out || !a->d_pair_act_out || !a->d_bias_2d_out ||
      !a->d_rot_out || !a->d_trans_out) return TC2_ERR_INVALID_ARG;
  if (!mf_aligned(a->act_in, 16) || !mf_aligned(a->pair_act_in, 16) || !mf_aligned(a->bias_2d_in, 16) ||
      !mf_aligned(a->rot_in, 4) || !mf_aligned(a->trans_in, 4) || !mf_aligned(a->d_out_in, 16) ||
      !mf_aligned(a->d_act_out, 16) || !mf_aligned(a->d_pair_act_out, 16) ||
      !mf_aligned(a->d_bias_2d_out, 16) || !mf_aligned(a->d_rot_out, 4) || !mf_aligned(a->d_trans_out, 4) ||
      (a->d_raw_point_weights_out && !mf_aligned(a->d_raw_point_weights_out, 4))) {
    return TC2_ERR_INVALID_ARG;
  }
  Tc2SmWeightOffsets wo{};
  SmScratchLayout sl{};
  Tc2Status st = mf_validate_ipa_common(a->ctx, a->dims, a->masks, a->weight_desc, &wo, &sl);
  if (st != TC2_OK) return st;
  const uint64_t L = a->dims->L, L2 = L * L;
  std::vector<MfRange> rs;
  bool ok = mf_push(rs, a->ctx->weight_slab_base, a->weight_desc->slab_bytes, false) &&
            mf_push(rs, a->ctx->scratch_ptr, sl.total_bytes, true) &&
            mf_push(rs, a->ctx->cublas_ws_ptr, a->ctx->cublas_ws_bytes, true) &&
            mf_push(rs, a->masks->seq_mask_u8, L, false) &&
            mf_push(rs, a->act_in, L * kCs * 4ULL, false) &&
            mf_push(rs, a->pair_act_in, L2 * kCz * 4ULL, false) &&
            mf_push(rs, a->bias_2d_in, L2 * kH * 4ULL, false) &&
            mf_push(rs, a->rot_in, L * 9ULL * 4ULL, false) &&
            mf_push(rs, a->trans_in, L * 3ULL * 4ULL, false) &&
            mf_push(rs, a->d_out_in, L * kCs * 4ULL, false) &&
            mf_push(rs, a->d_act_out, L * kCs * 4ULL, true) &&
            mf_push(rs, a->d_pair_act_out, L2 * kCz * 4ULL, true) &&
            mf_push(rs, a->d_bias_2d_out, L2 * kH * 4ULL, true) &&
            mf_push(rs, a->d_rot_out, L * 9ULL * 4ULL, true) &&
            mf_push(rs, a->d_trans_out, L * 3ULL * 4ULL, true) &&
            (!a->d_raw_point_weights_out || mf_push(rs, a->d_raw_point_weights_out, kH * 4ULL, true));
  if (!ok) return TC2_ERR_OVERFLOW;
  if (!mf_no_overlap(rs)) return TC2_ERR_INVALID_ARG;

  cudaStream_t stream = static_cast<cudaStream_t>(a->ctx->stream);
  tc2_fj_runtime::ScopedCublasHandle ch(
      static_cast<int>(a->ctx->device_ordinal), stream, a->ctx->cublas_ws_ptr);
  cublasHandle_t h = ch.get();
  if (!h) return TC2_ERR_CAPTURE_UNSAFE;

  const int Li = static_cast<int>(L);
  const void* wb = a->ctx->weight_slab_base;
  void* sc = a->ctx->scratch_ptr;
  const uint8_t* mask = a->masks->seq_mask_u8;

  // Deterministic scratch mapping (disjoint!):
  //   qkv_raw (L*1152) holds qkv_loc_pts (L*576)
  //   bias_2d_tmp (L*12*L) holds bias_lhl
  //   d_bias_sum (L*12*L) holds attn_prob
  //   ds_tmp (L*12*L) holds da2d -> ds
  //   d_res2d_all (L*12*128, since num_layers>=1) holds db_lhl? No, use d_bias_2d_out for db_llh
  //   and reuse bias_lhl (bias_2d_tmp) for db_lhl after fwd finishes!
  float* qkv_loc = fptr(sc, sl.qkv_raw);
  float* qkv_glob = fptr(sc, sl.qkv_glob_tmp);
  float* final_act = fptr(sc, sl.final_act_tmp);
  float* bias_lhl = fptr(sc, sl.bias_2d_tmp);
  float* attn_p = fptr(sc, sl.d_bias_sum);
  float* ds_tmp = fptr(sc, sl.ds_tmp);
  float* d_final_act = fptr(sc, sl.d_final_act);
  float* d_res_pt_glob = fptr(sc, sl.d_res_pt_glob);
  float* d_qkv = fptr(sc, sl.d_qkv_glob);

  mf_qkv_prep_fwd_kernel<true><<<dim3(24, (Li + 31) / 32), 192, 0, stream>>>(
      a->act_in, wptr(wb, wo.qkv_all_w), wptr(wb, wo.qkv_all_b), a->rot_in, a->trans_in, mask,
      qkv_glob, qkv_loc, Li);
  TC2_MF_CHECK_LAST_KERNEL();
  mf_bias_add_transpose_lhl_ipa_kernel<<<dim3(Li, (Li + 15) / 16), 128, 0, stream>>>(
      a->bias_2d_in, mask, bias_lhl, Li);
  TC2_MF_CHECK_LAST_KERNEL();
  if (Li <= 256) {
    mf_ipa_fwd_sp_kernel<false, true><<<dim3((Li + 3) / 4, kH), 128, 0, stream>>>(
        qkv_glob, bias_lhl, wptr(wb, wo.raw_point_weights), a->rot_in, a->trans_in, mask,
        final_act, attn_p, nullptr, Li);
  } else {
    mf_ipa_fwd_sp_kernel<false, false><<<dim3((Li + 3) / 4, kH), 128, 0, stream>>>(
        qkv_glob, bias_lhl, wptr(wb, wo.raw_point_weights), a->rot_in, a->trans_in, mask,
        final_act, attn_p, nullptr, Li);
  }
  TC2_MF_CHECK_LAST_KERNEL();
  // Standalone IPA always uses mask-aware res_2d kernel so masked NaNs in pair_act_in never leak for L > 520.
  (void)h;
  launch_mf_res2d_exact(attn_p, a->pair_act_in, mask, final_act, Li, stream);
  TC2_MF_CHECK_LAST_KERNEL();

  float* sk_ipa_ws = fptr(sc, sl.act_2d_tmp);
  if (Li >= 66 && Li < 400) {
    mf_gemm32x64_skp_f32_kernel<true><<<dim3(kOutIpaDim / 64, (Li + 31) / 32, 4), 128, 0, stream>>>(
        a->d_out_in, wptr(wb, wo.out_proj_w), mask, sk_ipa_ws, Li, kOutIpaDim, kCs, 4);
    TC2_MF_CHECK_LAST_KERNEL();
    mf_sk_reduce_kernel<4, 0><<<(((Li * kOutIpaDim) >> 2) + 255) / 256, 256, 0, stream>>>(
        sk_ipa_ws, mask, d_final_act, Li, kOutIpaDim);
  } else {
    TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<0, true, false>(
        stream, a->d_out_in, wptr(wb, wo.out_proj_w), nullptr, nullptr,
        nullptr, nullptr, mask, d_final_act, Li, kOutIpaDim, kCs));
  }
  TC2_MF_CHECK_LAST_KERNEL();

  if (cudaMemsetAsync(a->d_rot_out, 0, static_cast<size_t>(L) * 9 * sizeof(float), stream) != cudaSuccess) return TC2_ERR_CUDA;
  if (cudaMemsetAsync(a->d_trans_out, 0, static_cast<size_t>(L) * 3 * sizeof(float), stream) != cudaSuccess) return TC2_ERR_CUDA;
  if (a->d_raw_point_weights_out) {
    if (cudaMemsetAsync(a->d_raw_point_weights_out, 0, kH * sizeof(float), stream) != cudaSuccess) return TC2_ERR_CUDA;
  }

  mf_ipa_bwd_prep_local_extract_kernel<<<Li, 128, 0, stream>>>(
      final_act, d_final_act, a->rot_in, mask, d_res_pt_glob, nullptr, a->d_rot_out, a->d_trans_out, Li);
  TC2_MF_CHECK_LAST_KERNEL();

  // Standalone IPA always uses mask-aware da2d_bwd kernel so masked NaNs in pair_act_in never leak for L > 520.
  if (Li <= 224) {
    mf_da2d_v4_kernel<64, 8, 8><<<dim3(Li, (Li + 63) / 64), 256, 0, stream>>>(
        d_final_act, a->pair_act_in, mask, ds_tmp, Li);
  } else {
    mf_da2d_v4_kernel<32, 4, 4><<<dim3(Li, (Li + 31) / 32), 128, 0, stream>>>(
        d_final_act, a->pair_act_in, mask, ds_tmp, Li);
  }
  TC2_MF_CHECK_LAST_KERNEL();

  // Reuse bias_lhl (no longer needed!) for db_lhl -> overwrite directly (zero memset!)
  float* db_lhl = bias_lhl;
  const size_t smem_q_sp = ((Li > 256 && Li <= 1024) ? (4ULL * Li) : 0ULL) * sizeof(float);
  if (Li <= 256) {
    mf_ipa_bwd_q_sp_kernel<true, true><<<dim3((Li + 3) / 4, kH), 128, smem_q_sp, stream>>>(
        qkv_glob, attn_p, d_final_act, d_res_pt_glob, wptr(wb, wo.raw_point_weights),
        mask, ds_tmp, db_lhl, d_qkv, a->d_raw_point_weights_out, Li);
  } else {
    mf_ipa_bwd_q_sp_kernel<true, false><<<dim3((Li + 3) / 4, kH), 128, smem_q_sp, stream>>>(
        qkv_glob, attn_p, d_final_act, d_res_pt_glob, wptr(wb, wo.raw_point_weights),
        mask, ds_tmp, db_lhl, d_qkv, a->d_raw_point_weights_out, Li);
  }
  TC2_MF_CHECK_LAST_KERNEL();

  // Transpose db_lhl [L, 12, L] -> d_bias_2d_out [L, L, 12]
  mf_transpose_lhl_to_llh_kernel<<<dim3(Li, (Li + 15) / 16), 128, 0, stream>>>(
      db_lhl, mask, a->d_bias_2d_out, Li);
  TC2_MF_CHECK_LAST_KERNEL();

  mf_ipa_bwd_kv_bj8_kernel<<<dim3((Li + 7) / 8, kH), 160, 0, stream>>>(
      qkv_glob, attn_p, ds_tmp, d_final_act, d_res_pt_glob,
      wptr(wb, wo.raw_point_weights), mask, d_qkv, Li);
  TC2_MF_CHECK_LAST_KERNEL();

  mf_ipa_bwd_points_to_local_kernel<<<Li, 192, 0, stream>>>(
      qkv_loc, a->rot_in, mask, d_qkv, a->d_rot_out, a->d_trans_out, Li);
  TC2_MF_CHECK_LAST_KERNEL();

  TC2_MF_CHECK_CUDA_ERR(launch_mf_gemm<0, true, false>(
      stream, d_qkv, wptr(wb, wo.qkv_all_w), nullptr, nullptr,
      nullptr, nullptr, mask, a->d_act_out, Li, kCs, kQkvDim));

  mf_d_pair_only_kernel<<<dim3(Li, (Li + 3) / 4), 128, 0, stream>>>(
      attn_p, d_final_act, mask, a->d_pair_act_out, Li);
  TC2_MF_CHECK_LAST_KERNEL();
  return TC2_OK;
}

}  // extern "C"
