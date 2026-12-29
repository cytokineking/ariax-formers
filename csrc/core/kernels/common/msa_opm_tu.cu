// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Native shallow-MSA (N_msa in [1, 8]) & factored frozen-weight OPM kernels
// conforming to abi/tc2_arch_ops.h (C_m=256, C_z=128, C_o=32, H=8, D=32).
//
// Uses capture-safe cublasGemmEx / cublasGemmStridedBatchedEx BF16 Tensor-Core
// GEMMs via tc2_fj_runtime::ScopedCublasHandle (zero raw cublasCreate/cudaMalloc
// in hot or captured paths; caller must invoke tc2_trunk_msa_opm_warmup(dev)
// outside capture and supply the XLA-owned 32 MiB ctx->cublas_ws_ptr for graph
// recording).
//
// Weight slab sublayer layouts (256B-aligned, matching tc2_weight_layout.hpp
// and weight_pack_tu.cu:pack_aux_sublayers raw copy-through in Haiku [in, out]
// order — distinct from FoldJet [out, in] TriMul/TriAttn views):
//   OPM (297,728 B):
//     +0x00000: ln_scale[256] f32 + ln_offset[256] f32      (2,048 B)
//     +0x00800: w_l[256, 32] bf16                           (16,384 B)
//     +0x04800: w_r[256, 32] bf16                           (16,384 B)
//     +0x08800: b_l[32] f32 + b_r[32] f32                   (256 B)
//     +0x08900: output_w[32, 32, 128] bf16 [cl, cr, f]      (262,144 B)
//     +0x48900: output_b[128] f32                           (512 B)
//   MSARowAttentionWithPairBias (662,528 B):
//     +0x00000: ln_m_scale[256] f32 + ln_m_offset[256] f32  (2,048 B)
//     +0x00800: ln_z_scale[128] f32 + ln_z_offset[128] f32  (1,024 B)
//     +0x00c00: qkvg[4, 256, 256] bf16 (w_q, w_k, w_v, w_g) (524,288 B)
//     +0x80c00: w_feat2d[128, 8] bf16                       (2,048 B)
//     +0x81400: gating_b[256] f32                           (1,024 B)
//     +0x81800: w_o[256, 256] bf16                          (131,072 B)
//     +0xa1800: b_o[256] f32                                (1,024 B)
//   MSAColumnAttention (659,456 B):
//     +0x00000: ln_m_scale[256] f32 + ln_m_offset[256] f32  (2,048 B)
//     +0x00800: qkvg[4, 256, 256] bf16                      (524,288 B)
//     +0x80800: gating_b[256] f32                           (1,024 B)
//     +0x80c00: w_o[256, 256] bf16                          (131,072 B)
//     +0xa0c00: b_o[256] f32                                (1,024 B)
//   MSATransition (1,055,744 B):
//     +0x00000: ln_scale[256] f32 + ln_offset[256] f32      (2,048 B)
//     +0x00800: w1[256, 1024] bf16                          (524,288 B)
//     +0x80800: b1[1024] f32                                (4,096 B)
//     +0x81800: w2[1024, 256] bf16                          (524,288 B)
//     +0x101800: b2[256] f32                                (1,024 B)

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "abi/tc2_arch_ops.h"
#include "abi/tc2_weights_abi.h"
#include "msa_opm_mxfp8.hpp"
#include "tc2_fj_capture_safe.cuh"

#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
namespace tc2::trunk::opm_sm90a {
bool enabled() noexcept;
cudaError_t warmup(int dev) noexcept;
Tc2Status launch_fwd_s2(
    cudaStream_t stream,
    const __nv_bfloat16* L_proj,
    const __nv_bfloat16* T_flat,
    const __nv_bfloat16* z_in,
    __nv_bfloat16* z_out,
    const float* b_out,
    const float* opm_inv_norm,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    int L, bool add_res, bool use_inv_norm,
    const float* mr_ln_z_scale,
    const float* mr_ln_z_offset,
    const __nv_bfloat16* mr_w_feat2d,
    __nv_bfloat16* mr_pb_out,
    float mr_eps) noexcept;
Tc2Status launch_bwd_dual_s2(
    cudaStream_t stream,
    const __nv_bfloat16* L_proj,
    const __nv_bfloat16* T_flat,
    const __nv_bfloat16* dz_out_a,
    const __nv_bfloat16* dz_out_b,
    __nv_bfloat16* dz_in,
    const float* opm_inv_norm,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    float* dL_f32,
    __nv_bfloat16* dT_out,
    int L, bool write_dz, bool has_dz2,
    bool use_inv_norm, bool add_res, bool add_dz) noexcept;
}  // namespace tc2::trunk::opm_sm90a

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
#endif

namespace tc2::trunk {
namespace {

constexpr int kCm = 256;
constexpr int kCz = 128;
constexpr int kCo = 32;
constexpr int kHeads = 8;
constexpr int kDh = 32;
constexpr int kMsaH = 1024;
constexpr int kMsaMaskWords = kMsaH / 32;  // 32 uint32 per MSA row (128 B)
constexpr int kMaxShallowMsa = 8;
constexpr float kLogitClip = 1e8f;
constexpr float kMaskBias = -1e9f;
constexpr float kOpmEps = 1e-3f;
constexpr float kAttnScale = 0.17677669529663689f;  // 1 / sqrt(32)

// Weight slab sizes & offsets.
constexpr uint64_t kOpmBytes = 297728ULL;
constexpr uint64_t kMsaRowBytes = 662528ULL;
constexpr uint64_t kMsaColBytes = 659456ULL;
constexpr uint64_t kMsaTransBytes = 1055744ULL;

// Small bump allocator over XLA-owned ctx->scratch_ptr (strict 256B alignment).
struct ScratchBump {
  uint8_t* base;
  uint64_t cap;
  uint64_t cur;

  ScratchBump(void* ptr, uint64_t bytes)
      : base(static_cast<uint8_t*>(ptr)), cap(bytes), cur(0) {}

  template <typename T>
  bool alloc(uint64_t count, T** out) {
    if (count > 0 && (!base || (reinterpret_cast<uintptr_t>(base) & 255ULL) != 0ULL)) return false;
    if (count > UINT64_MAX / sizeof(T)) return false;
    uint64_t bytes = count * sizeof(T);
    uint64_t aligned_cur = (cur + 255ULL) & ~255ULL;
    if (aligned_cur < cur || bytes > cap || aligned_cur > cap - bytes) return false;
    *out = reinterpret_cast<T*>(base + aligned_cur);
    cur = aligned_cur + bytes;
    return true;
  }
};

inline bool scratch_add_bytes(uint64_t* cur, uint64_t count, uint64_t elem_size) noexcept {
  if (count > UINT64_MAX / elem_size) return false;
  const uint64_t bytes = count * elem_size;
  const uint64_t aligned = (*cur + 255ULL) & ~255ULL;
  if (aligned < *cur || bytes > UINT64_MAX - aligned) return false;
  *cur = aligned + bytes;
  return true;
}

// ============================================================================
// Host Validation & Capture-Safe cuBLAS Helpers
// ============================================================================

inline bool ranges_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return (pa < pb + b_bytes) && (pb < pa + a_bytes);
}

struct MemRange {
  const void* ptr;
  uint64_t bytes;
};

inline bool has_any_overlap(
    const MemRange* writable, int n_w, const MemRange* readable, int n_r) noexcept {
  for (int i = 0; i < n_w; ++i) {
    if (!writable[i].ptr || writable[i].bytes == 0) continue;
    for (int j = i + 1; j < n_w; ++j) {
      if (ranges_overlap(writable[i].ptr, writable[i].bytes, writable[j].ptr, writable[j].bytes)) {
        return true;
      }
    }
    for (int j = 0; j < n_r; ++j) {
      if (ranges_overlap(writable[i].ptr, writable[i].bytes, readable[j].ptr, readable[j].bytes)) {
        return true;
      }
    }
  }
  return false;
}

inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

inline bool span_valid(const void* p, uint64_t bytes) noexcept {
  if (!p) return false;
  return bytes <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(p);
}

inline MemRange tape_span(const Tc2ExecContext* ctx) noexcept {
  if (!ctx || !ctx->tape_base || ctx->tape_bytes == 0) return {nullptr, 0ULL};
  return {ctx->tape_base, ctx->tape_bytes};
}

inline bool env_flag_default_on(const char* name) noexcept {
  const char* v = getenv(name);
  return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

inline bool env_flag_default_off(const char* name) noexcept {
  const char* v = getenv(name);
  return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

enum TapeAuthField {
  kAuthNone = 0,
  kAuthZ0 = 1,
  kAuthMsaColIn = 2,
  kAuthMsaTransIn = 3,
  kAuthOpmIn = 4,
};

inline bool slice_overlaps_range(
    const Tc2ExecContext* ctx, const Tc2TapeSlice& s,
    const void* out_ptr, uint64_t out_bytes) noexcept {
  if (s.bytes == 0) return false;
  if (!ctx->tape_base || s.offset > ctx->tape_bytes || s.bytes > ctx->tape_bytes - s.offset) {
    return true;  // fail closed on corrupt tape descriptor
  }
  const uint8_t* sp = static_cast<const uint8_t*>(ctx->tape_base) + s.offset;
  return ranges_overlap(out_ptr, out_bytes, sp, s.bytes);
}

// Authorize writing out_ptr[0..out_bytes) into ctx->tape_base IFF it matches
// the caller-supplied auth_slice in *bt exactly and does NOT overlap any other
// live slice of *bt (strictly preserving W3B-4 unauthorized tape_base rejection).
inline bool is_authorized_tape_out(
    const Tc2ExecContext* ctx,
    const Tc2BlockTapeDesc* bt,
    const Tc2TapeSlice& auth_slice,
    const void* out_ptr,
    uint64_t out_bytes,
    TapeAuthField auth_field) noexcept {
  if (!ctx || !ctx->tape_base || ctx->tape_bytes == 0 || !out_ptr || out_bytes == 0) return true;
  if (!ranges_overlap(out_ptr, out_bytes, ctx->tape_base, ctx->tape_bytes)) return true;
  if (!bt || auth_field == kAuthNone || auth_slice.bytes < out_bytes) return false;
  if ((auth_slice.offset & (TC2_CACHE_ALIGN - 1ULL)) != 0ULL) return false;
  if (!span_valid(ctx->tape_base, ctx->tape_bytes)) return false;
  if (auth_slice.offset > ctx->tape_bytes || auth_slice.bytes > ctx->tape_bytes - auth_slice.offset) {
    return false;
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->tape_base);
  if (auth_slice.offset > UINTPTR_MAX - base || auth_slice.bytes > UINTPTR_MAX - (base + auth_slice.offset)) {
    return false;
  }
  const void* auth_ptr = static_cast<const uint8_t*>(ctx->tape_base) + auth_slice.offset;
  if (out_ptr != auth_ptr) return false;

  const auto same_slice = [&](const Tc2TapeSlice& s) noexcept {
    return s.offset == auth_slice.offset && s.bytes == auth_slice.bytes;
  };
  const auto check_other = [&](const Tc2TapeSlice& s, bool allow_exact_alias = false) noexcept {
    if (allow_exact_alias && same_slice(s)) return true;
    return !slice_overlaps_range(ctx, s, out_ptr, out_bytes);
  };

  if (!check_other(bt->pair_in, auth_field == kAuthZ0 && bt->opm_first != 0u)) return false;
  if (!check_other(bt->msa_in, false)) return false;
  for (int i = 0; i < 5; ++i) {
    if (auth_field == kAuthZ0 && i == 0) continue;
    if (!check_other(bt->z_bounds[i])) return false;
  }
  if (!check_other(bt->msa_row_in, false)) return false;
  if (auth_field != kAuthMsaColIn && !check_other(bt->msa_col_in)) return false;
  if (auth_field != kAuthMsaTransIn && !check_other(bt->msa_trans_in)) return false;
  if (!check_other(bt->msa_trans_relu_1bit)) return false;
  if (auth_field != kAuthOpmIn && !check_other(bt->opm_in)) return false;
  if (!check_other(bt->opm_left_proj)) return false;
  if (!check_other(bt->opm_right_proj)) return false;
  for (int d = 0; d < 2; ++d) {
    if (!check_other(bt->tm_tri[d]) || !check_other(bt->tm_st_in[d]) ||
        !check_other(bt->tm_st_out[d]) || !check_other(bt->tm_ps[d]) ||
        !check_other(bt->tm_gs[d]) || !check_other(bt->tm_planes[d]) ||
        !check_other(bt->ta_o[d]) || !check_other(bt->ta_lse[d]) ||
        !check_other(bt->ta_st_in[d]) || !check_other(bt->ta_qkvg[d]) ||
        !check_other(bt->ta_bias[d])) {
      return false;
    }
  }
  if (!check_other(bt->pt_relu_1bit)) return false;
  for (int i = 0; i < 5; ++i) {
    if (!check_other(bt->ln_stats[i])) return false;
  }
  return true;
}

template <typename ViewT>
inline bool validate_dense_bf16(const ViewT& v, uint64_t rows, uint64_t cols) noexcept {
  if (v.ptr == nullptr || v.dtype != TC2_DTYPE_BF16 ||
      v.rows != rows || v.cols != cols || v.ld != cols || !ptr_aligned(v.ptr, 16ULL)) {
    return false;
  }
  if (cols > 0 && rows > UINT64_MAX / cols) return false;
  const uint64_t elems = rows * cols;
  if (elems > UINT64_MAX / 2ULL) return false;
  return span_valid(v.ptr, elems * 2ULL);
}

inline bool validate_inv_norm_view(const Tc2ConstTensorView& v, uint64_t L) noexcept {
  if (v.ptr == nullptr) return true;
  if (v.dtype != TC2_DTYPE_F32 || v.rows != L || v.cols != L || v.ld != L ||
      !ptr_aligned(v.ptr, 4ULL)) {
    return false;
  }
  if (L > UINT64_MAX / L) return false;
  const uint64_t elems = L * L;
  if (elems > UINT64_MAX / 4ULL) return false;
  return span_valid(v.ptr, elems * 4ULL);
}

inline bool validate_ln_stats_out(const Tc2LnStatsOut& s, uint64_t T) noexcept {
  if (s.valid == 0) return true;
  if (s.ptr == nullptr || s.num_rows != T || s.cols != 2ULL || s.byte_stride != 8ULL ||
      !ptr_aligned(s.ptr, 8ULL)) {
    return false;
  }
  if (T > UINT64_MAX / 8ULL) return false;
  return span_valid(s.ptr, T * 8ULL);
}

inline Tc2Status validate_tape_slice(
    const Tc2ExecContext* ctx, const Tc2TapeSlice& s,
    uint64_t req_bytes, uint64_t align, void** out_ptr) noexcept {
  *out_ptr = nullptr;
  if (s.bytes == 0) return TC2_OK;
  if (!ctx->tape_base) return TC2_ERR_INVALID_ARG;
  if (!span_valid(ctx->tape_base, ctx->tape_bytes)) return TC2_ERR_OVERFLOW;
  if ((s.offset & (align - 1ULL)) != 0ULL) return TC2_ERR_INVALID_ARG;
  if (s.offset > ctx->tape_bytes) return TC2_ERR_INVALID_ARG;
  if (s.bytes < req_bytes || s.bytes > ctx->tape_bytes - s.offset) return TC2_ERR_INVALID_ARG;
  const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->tape_base);
  if (s.offset > UINTPTR_MAX - base || s.bytes > UINTPTR_MAX - (base + s.offset)) {
    return TC2_ERR_OVERFLOW;
  }
  void* p = static_cast<uint8_t*>(ctx->tape_base) + s.offset;
  if (!ptr_aligned(p, align)) return TC2_ERR_INVALID_ARG;
  *out_ptr = p;
  return TC2_OK;
}

inline Tc2Status validate_weight_desc(
    const Tc2ExecContext* ctx, const Tc2SublayerWeightDesc* w,
    uint32_t expected_layout, uint64_t req_bytes, const uint8_t** out_base) noexcept {
  if (!ctx->weight_slab_base || !w) return TC2_ERR_INVALID_ARG;
  if (w->layout_kind != expected_layout || w->bytes < req_bytes || (w->offset & 255ULL) != 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->weight_slab_base);
  if (w->offset > UINTPTR_MAX - base || w->bytes > UINTPTR_MAX - (base + w->offset)) {
    return TC2_ERR_OVERFLOW;
  }
  const uint8_t* p = static_cast<const uint8_t*>(ctx->weight_slab_base) + w->offset;
  if (!ptr_aligned(p, 16ULL)) return TC2_ERR_INVALID_ARG;
  *out_base = p;
  return TC2_OK;
}

inline Tc2Status validate_common_dims_and_masks(
    const Tc2Dims* d, const Tc2MaskViews* masks) noexcept {
  if (!d || d->L == 0 || d->L > 2048 || d->N_msa == 0 || d->N_msa > kMaxShallowMsa) return TC2_ERR_INVALID_ARG;
  if (d->C_m != kCm || d->C_z != kCz) return TC2_ERR_INVALID_ARG;
  const uint64_t L = d->L;
  const uint64_t S = d->N_msa;
  if (L > UINT64_MAX / L) return TC2_ERR_OVERFLOW;
  const uint64_t T = L * L;
  if (T > static_cast<uint64_t>(INT32_MAX) / kCz ||
      T > UINT64_MAX / (static_cast<uint64_t>(kCz) * 2ULL) ||
      S * L > static_cast<uint64_t>(INT32_MAX) / kMsaH) {
    return TC2_ERR_OVERFLOW;
  }
  if (masks != nullptr) {
    if (masks->seq_mask_u8 != nullptr) {
      if (masks->L != d->L) return TC2_ERR_INVALID_ARG;
      if (!span_valid(masks->seq_mask_u8, L)) return TC2_ERR_OVERFLOW;
    }
    if (masks->msa_mask_u8 != nullptr) {
      if (masks->L != d->L || masks->N_msa != d->N_msa) return TC2_ERR_INVALID_ARG;
      if (!span_valid(masks->msa_mask_u8, S * L)) return TC2_ERR_OVERFLOW;
    }
  }
  return TC2_OK;
}

inline Tc2Status validate_cublas_ws(const Tc2ExecContext* ctx) noexcept {
  if (ctx->cublas_ws_ptr != nullptr) {
    if (!ptr_aligned(ctx->cublas_ws_ptr, 256ULL)) return TC2_ERR_INVALID_ARG;
    if (ctx->cublas_ws_bytes < TC2_CUBLAS_WS_BYTES) return TC2_ERR_OOM;
    if (!span_valid(ctx->cublas_ws_ptr, ctx->cublas_ws_bytes)) return TC2_ERR_OVERFLOW;
  }
  if (ctx->scratch_ptr != nullptr && ctx->scratch_bytes > 0) {
    if (!ptr_aligned(ctx->scratch_ptr, 256ULL)) return TC2_ERR_INVALID_ARG;
    if (!span_valid(ctx->scratch_ptr, ctx->scratch_bytes)) return TC2_ERR_OVERFLOW;
  }
  if (ctx->tape_base != nullptr && ctx->tape_bytes > 0) {
    if (!span_valid(ctx->tape_base, ctx->tape_bytes)) return TC2_ERR_OVERFLOW;
  }
  return TC2_OK;
}

// Row-major C[M, N] = A[M, K] @ B (trans_b ? B[N, K]^T : B[K, N]) via cuBLAS Tensor Cores.
inline cublasStatus_t cublas_rm_gemm_bf16(
    cublasHandle_t h, bool trans_a, bool trans_b,
    int M, int N, int K,
    const __nv_bfloat16* A, int lda_rm,
    const __nv_bfloat16* B, int ldb_rm,
    void* C, cudaDataType_t c_type, int ldc_rm,
    float beta = 0.0f) {
  const float alpha = 1.0f;
  // Row-major C = op(A) @ op(B) <=> col-major C^T = op(B)^T @ op(A)^T.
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

inline cublasStatus_t cublas_rm_strided_gemm_bf16(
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

// ============================================================================
// Common Device Helpers
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void* p) {
  uint32_t r;
  asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ void st_cs_u32(void* p, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;\n" : : "l"(p), "r"(v));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float round_bf16(float x) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;\n" : "=r"(r) : "f"(x));
  return __uint_as_float(r << 16);
}

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

__device__ __forceinline__ uint32_t sanitize_bf16x2(uint32_t v) {
  const float lo = bf16_lo(v);
  const float hi = bf16_hi(v);
  return pack_bf16x2(isfinite(lo) ? lo : 0.0f, isfinite(hi) ? hi : 0.0f);
}

__device__ __forceinline__ uint4 sanitize_u4_bf16(uint4 v) {
  return make_uint4(
      sanitize_bf16x2(v.x), sanitize_bf16x2(v.y),
      sanitize_bf16x2(v.z), sanitize_bf16x2(v.w));
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ bool seq_ok(int i, const uint8_t* __restrict__ seq_mask) {
  return (seq_mask == nullptr) || (seq_mask[i] != 0);
}

__device__ __forceinline__ bool msa_ok(int s, int i, int L, const uint8_t* __restrict__ msa_mask) {
  return (msa_mask == nullptr) || (msa_mask[s * L + i] != 0);
}

// Exact IEEE BF16 multiply/divide matching prng_pack.py:47-120 (0 ULP across all 65,536 values!).
__device__ __forceinline__ float bf16_drop_fwd(float x_bf16, bool keep, float kr_bf16) {
  if (!keep) return 0.0f;
  return round_bf16(__fdiv_rn(x_bf16, kr_bf16));
}

__device__ __forceinline__ float bf16_drop_bwd(float g_bf16, bool keep, float kr_bf16) {
  if (!keep) return 0.0f;
  return round_bf16(__fdiv_rn(g_bf16, kr_bf16));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

template <int ROW_CHUNKS>
__device__ __forceinline__ int swz(int row, int c8) {
  constexpr int kMask = (ROW_CHUNKS >= 8) ? 7 : (ROW_CHUNKS - 1);
  return row * ROW_CHUNKS + (c8 ^ (row & kMask));
}

__device__ __forceinline__ void cp_async_16b_z(uint32_t dst_smem, const void* src_gmem, bool pred) {
  uint32_t sz = pred ? 16u : 0u;
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(dst_smem), "l"(src_gmem), "r"(sz) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// ============================================================================
// Generic Fast BF16 LayerNorm (Width 128 or 256, 1 warp per row, NaN-safe!)
// ============================================================================

template <int WIDTH, bool GUARD_MSA_MASK, bool GUARD_NONFINITE_MASKED>
__global__ void layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ scale,
    const float* __restrict__ offset,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L,
    int num_rows,
    float eps) {
  constexpr int kElems = WIDTH / 32;  // 4 (C=128) or 8 (C=256)
  constexpr float kInv = 1.0f / static_cast<float>(WIDTH);
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= num_rows) return;
  const int lane = threadIdx.x & 31;
  const int i = row % L;
  const int s = row / L;

  const bool p_valid = seq_ok(i, seq_mask);
  const bool m_valid = (!GUARD_MSA_MASK) || msa_ok(s, i, L, msa_mask);

  float vals[kElems];
  if (!p_valid) {
    #pragma unroll
    for (int e = 0; e < kElems; ++e) vals[e] = 0.0f;
  } else if constexpr (GUARD_NONFINITE_MASKED) {
    #pragma unroll
    for (int e = 0; e < kElems; ++e) {
      float v = bf16_to_f32(x[row * WIDTH + lane * kElems + e]);
      vals[e] = (m_valid || isfinite(v)) ? v : 0.0f;
    }
  } else if (!m_valid) {
    #pragma unroll
    for (int e = 0; e < kElems; ++e) vals[e] = 0.0f;
  } else {
    #pragma unroll
    for (int e = 0; e < kElems; ++e) {
      vals[e] = bf16_to_f32(x[row * WIDTH + lane * kElems + e]);
    }
  }

  float sum = 0.0f;
  #pragma unroll
  for (int e = 0; e < kElems; ++e) sum += vals[e];
  const float mean = warp_sum(sum) * kInv;

  float var = 0.0f;
  #pragma unroll
  for (int e = 0; e < kElems; ++e) {
    float d = vals[e] - mean;
    vals[e] = d;
    var += d * d;
  }
  const float rstd = rsqrtf(warp_sum(var) * kInv + eps);

  // For physically dead rows emit exact 0.0 (never leak beta bias!).
  // For logically masked rows when GUARD_NONFINITE_MASKED is true, preserve
  // normalized finite values matching modules.py (incl. MSACol2 all-masked 0.5).
  const bool emit_zero = (!p_valid) || (GUARD_MSA_MASK && !GUARD_NONFINITE_MASKED && !m_valid);
  #pragma unroll
  for (int e = 0; e < kElems; ++e) {
    const int c = lane * kElems + e;
    float out = emit_zero ? 0.0f : (vals[e] * rstd * __ldg(scale + c) + __ldg(offset + c));
    y[row * WIDTH + c] = f32_to_bf16(out);
  }
}

// LayerNorm backward with optional residual add and optional fused 2/4-way
// reduction over strided batched projection gradients [NBATCH, num_rows, WIDTH].
// When GUARD_NONFINITE_MASKED is true (MSACol), keeps normalized cotangents
// during LN backward and applies the nonfinite->0 select strictly AFTER residual!
template <int WIDTH, bool ADD_RES, bool ADD_DM, bool GUARD_MSA_MASK,
          bool GUARD_NONFINITE_MASKED, int NBATCH>
__global__ void layernorm_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dy_n,
    const __nv_bfloat16* __restrict__ dy_res,
    __nv_bfloat16* dx_out,
    const float* __restrict__ scale,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L,
    int num_rows,
    float eps) {
  constexpr int kElems = WIDTH / 32;
  constexpr float kInv = 1.0f / static_cast<float>(WIDTH);
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= num_rows) return;
  const int lane = threadIdx.x & 31;
  const int i = row % L;
  const int s = row / L;
  const bool p_valid = seq_ok(i, seq_mask);
  const bool m_valid = (!GUARD_MSA_MASK) || msa_ok(s, i, L, msa_mask);
  const bool live = p_valid && ((!GUARD_MSA_MASK) || GUARD_NONFINITE_MASKED || m_valid);
  const int64_t b_stride = static_cast<int64_t>(num_rows) * WIDTH;

  if (!p_valid) {
    #pragma unroll
    for (int e = 0; e < kElems; ++e) dx_out[row * WIDTH + lane * kElems + e] = f32_to_bf16(0.0f);
    return;
  }

  float raw_x[kElems];
  float vals[kElems];
  float g_s[kElems];
  float sum = 0.0f;
  #pragma unroll
  for (int e = 0; e < kElems; ++e) {
    const int c = lane * kElems + e;
    const int64_t off = static_cast<int64_t>(row) * WIDTH + c;
    float rv = bf16_to_f32(x[off]);
    raw_x[e] = rv;
    float v = rv;
    if constexpr (GUARD_NONFINITE_MASKED) {
      if (!m_valid && !isfinite(v)) v = 0.0f;
    } else if (!live) {
      v = 0.0f;
    }
    vals[e] = v;
    sum += v;
    float dv = 0.0f;
    if (live) {
      #pragma unroll
      for (int b = 0; b < NBATCH; ++b) {
        float db = bf16_to_f32(dy_n[static_cast<int64_t>(b) * b_stride + off]);
        if constexpr (GUARD_NONFINITE_MASKED) {
          if (!isfinite(db)) db = 0.0f;
        }
        dv += db;
      }
      if constexpr (NBATCH > 1) dv = round_bf16(dv);
    }
    // Keep normalized cotangent intact during LN backward for GUARD_NONFINITE_MASKED!
    g_s[e] = dv * __ldg(scale + c);
  }
  const float mean = warp_sum(sum) * kInv;
  float var = 0.0f;
  #pragma unroll
  for (int e = 0; e < kElems; ++e) {
    vals[e] -= mean;
    var += vals[e] * vals[e];
  }
  const float rstd = rsqrtf(warp_sum(var) * kInv + eps);

  float c1 = 0.0f, c2 = 0.0f;
  #pragma unroll
  for (int e = 0; e < kElems; ++e) {
    float xh = vals[e] * rstd;
    vals[e] = xh;
    c1 += g_s[e];
    c2 += g_s[e] * xh;
  }
  c1 = warp_sum(c1) * kInv;
  c2 = warp_sum(c2) * kInv;

  #pragma unroll
  for (int e = 0; e < kElems; ++e) {
    const int c = lane * kElems + e;
    const int64_t off = static_cast<int64_t>(row) * WIDTH + c;
    float dx = live ? round_bf16(rstd * (g_s[e] - c1 - vals[e] * c2)) : 0.0f;
    if constexpr (ADD_RES) {
      float dr = bf16_to_f32(dy_res[off]);
      if constexpr (GUARD_NONFINITE_MASKED) {
        if (!m_valid && !isfinite(dr)) dr = 0.0f;
      }
      dx = round_bf16(dr + dx);
    }
    if constexpr (GUARD_NONFINITE_MASKED) {
      // Zero-select nonfinite masked entries strictly after residual addition.
      if (!m_valid && !isfinite(raw_x[e])) dx = 0.0f;
    }
    if constexpr (ADD_DM) {
      dx = bf16_to_f32(dx_out[off]) + dx;
    }
    dx_out[off] = f32_to_bf16(dx);
  }
}

// ============================================================================
// 1. Factored Frozen-Weight OuterProductMean (N_msa in [1, 8])
// ============================================================================

struct OpmWeights {
  const float* ln_scale;
  const float* ln_offset;
  const __nv_bfloat16* w_l;   // [256, 32]
  const __nv_bfloat16* w_r;   // [256, 32]
  const float* b_l;           // [32]
  const float* b_r;           // [32]
  const __nv_bfloat16* w_out; // [32, 32, 128]
  const float* b_out;         // [128]
};

__host__ inline OpmWeights unpack_opm_weights(const void* slab, uint64_t off) {
  const uint8_t* p = static_cast<const uint8_t*>(slab) + off;
  OpmWeights w{};
  w.ln_scale = reinterpret_cast<const float*>(p);
  w.ln_offset = w.ln_scale + kCm;
  w.w_l = reinterpret_cast<const __nv_bfloat16*>(p + 2048ULL);
  w.w_r = reinterpret_cast<const __nv_bfloat16*>(p + 18432ULL);
  w.b_l = reinterpret_cast<const float*>(p + 34816ULL);
  w.b_r = w.b_l + kCo;
  w.w_out = reinterpret_cast<const __nv_bfloat16*>(p + 35072ULL);
  w.b_out = reinterpret_cast<const float*>(p + 297216ULL);
  return w;
}

// Empty extra-MSA fast bias-only path: out = (bf16(b_out) / 1e-3) (+ z_in) * valid_ij
__global__ void opm_empty_fwd_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    const float* __restrict__ b_out,
    const uint8_t* __restrict__ seq_mask,
    float* __restrict__ ln_stats_out,
    int L, float eps, bool add_res) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int64_t T = static_cast<int64_t>(L) * L;
  if (r >= T) return;
  const int lane = threadIdx.x & 31;
  const int i = static_cast<int>(r / L);
  const int j = static_cast<int>(r - static_cast<int64_t>(i) * L);
  const bool valid = seq_ok(i, seq_mask) && seq_ok(j, seq_mask);

  float v[4];
  float sum = 0.0f;
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int c = lane * 4 + e;
    const float b_bf16 = round_bf16(__ldg(b_out + c));
    float bias_div = valid ? round_bf16(__fdiv_rn(b_bf16, kOpmEps)) : 0.0f;
    float val = (valid && add_res) ? round_bf16(bf16_to_f32(z_in[r * kCz + c]) + bias_div) : bias_div;
    v[e] = val;
    sum += val;
    z_out[r * kCz + c] = f32_to_bf16(val);
  }
  if (ln_stats_out != nullptr) {
    float mean = valid ? (warp_sum(sum) * (1.0f / 128.0f)) : 0.0f;
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) { float d = v[e] - mean; var += d * d; }
    float rstd = valid ? rsqrtf(warp_sum(var) * (1.0f / 128.0f) + eps) : 0.0f;
    if (lane == 0) *reinterpret_cast<float2*>(ln_stats_out + r * 2) = make_float2(mean, rstd);
  }
}

// Pack L_buf [S, L, 32] -> L_t [L, S*32] and optionally sanitize dead rows of
// saved tape R_buf [S, L, 32] -> R_san [S, L, 32] in a single launch.
__global__ void opm_pack_lt_kernel(
    const __nv_bfloat16* __restrict__ L_buf,
    __nv_bfloat16* __restrict__ L_t,
    const __nv_bfloat16* __restrict__ R_buf,
    __nv_bfloat16* __restrict__ R_san,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(S) * L * kCo;
  if (idx >= total) return;
  const int cl = static_cast<int>(idx & 31);
  const int row = static_cast<int>(idx >> 5);
  const int s = row / L;
  const int i = row - s * L;
  const bool ok = seq_ok(i, seq_mask) && msa_ok(s, i, L, msa_mask);
  L_t[static_cast<int64_t>(i) * (S * kCo) + s * kCo + cl] = ok ? L_buf[idx] : f32_to_bf16(0.0f);
  if (R_san != nullptr) {
    R_san[idx] = ok ? R_buf[idx] : f32_to_bf16(0.0f);
  }
}

// OPM Step 2 (fused, ZERO Z_raw HBM materialization!):
//   Z_out[i, j, f] = valid_ij ? bf16((sum_{s,cl} L[s,i,cl]*T[s,cl,j,f] + bf16(b_out[f])) * inv_norm[i,j] + (add_res ? Z_in : 0)) : 0
// Upgraded to BN=128 (full j row = 256B coalesced cacheline!), 4 warps (2x2 -> 16x64/warp, 10 KiB SMEM).
template <bool ADD_RES>
__global__ void __launch_bounds__(128, 4) opm_factor_z_fwd_kernel(
    const __nv_bfloat16* __restrict__ L_proj,    // [S, L, 32]
    const __nv_bfloat16* __restrict__ T_buf,     // [S*32, L*128]
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    const float* __restrict__ b_out,
    const float* __restrict__ opm_inv_norm,      // optional [L, L]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L, bool use_inv_norm) {
  // Grid: (ceil(L / 32), L) -> consecutive CTAs share the SAME j (8 KiB of T_buf hot in L1/L2)!
  __shared__ uint4 sA[32 * 4];   // [32, 32] bf16 = 2 KiB
  __shared__ uint4 sB[32 * 16];  // [32, 128] bf16 = 8 KiB

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int wy = warp_id >> 1;  // 0..1 (16 i rows each)
  const int wx = warp_id & 1;   // 0..1 (64 f cols each)
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int i0 = blockIdx.x * 32;
  const int j = blockIdx.y;
  const int N = L * kCz;
  const int jf0 = j * kCz;
  const bool j_ok = (j < L) && seq_ok(j, seq_mask);

  float acc[8][4];
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    acc[q][0] = 0.0f; acc[q][1] = 0.0f; acc[q][2] = 0.0f; acc[q][3] = 0.0f;
  }

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;

  for (int s = 0; s < S; ++s) {
    const int ar = tid >> 2;
    const int ac8 = tid & 3;
    const int i_g = i0 + ar;
    const bool a_ok = (i_g < L) && seq_ok(i_g, seq_mask);
    cp_async_16b_z(
        smem_u32(&sA[swz<4>(ar, ac8)]),
        reinterpret_cast<const uint4*>(L_proj + (s * L + (a_ok ? i_g : 0)) * kCo) + ac8, a_ok);

    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int br = idx >> 4;
      const int bc8 = idx & 15;
      cp_async_16b_z(
          smem_u32(&sB[swz<16>(br, bc8)]),
          reinterpret_cast<const uint4*>(T_buf + static_cast<int64_t>(s * kCo + br) * N + jf0) + bc8,
          j_ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sA[swz<4>(wy * 16 + lm_r, kk * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sB[swz<16>(kk * 16 + lm_r, wx * 8 + np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]};
        uint32_t b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc[np * 2 + 0], af, b0, acc[np * 2 + 0]);
        mma_m16n8k16_bf16(acc[np * 2 + 1], af, b1, acc[np * 2 + 1]);
      }
    }
    __syncthreads();
  }

  const int i_lo = i0 + wy * 16 + g;
  const int i_hi = i_lo + 8;
  auto compute_inv = [&](int i_idx) -> float {
    if (use_inv_norm) return __ldg(opm_inv_norm + static_cast<int64_t>(i_idx) * L + j);
    float norm = 0.0f;
    for (int s = 0; s < S; ++s) {
      float mi = msa_ok(s, i_idx, L, msa_mask) ? 1.0f : 0.0f;
      float mj = msa_ok(s, j, L, msa_mask) ? 1.0f : 0.0f;
      norm += mi * mj;
    }
    return 1.0f / (kOpmEps + norm);
  };

  const bool lo_live = (i_lo < L) && seq_ok(i_lo, seq_mask) && j_ok;
  const bool hi_live = (i_hi < L) && seq_ok(i_hi, seq_mask) && j_ok;
  const float inv_lo = lo_live ? compute_inv(i_lo) : 0.0f;
  const float inv_hi = hi_live ? compute_inv(i_hi) : 0.0f;

  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int f = wx * 64 + q * 8 + 2 * t;
    const float bv0 = round_bf16(__ldg(b_out + f));
    const float bv1 = round_bf16(__ldg(b_out + f + 1));
    if (i_lo < L && j < L) {
      const int64_t off = (static_cast<int64_t>(i_lo) * L + j) * kCz + f;
      float y0 = lo_live ? round_bf16((acc[q][0] + bv0) * inv_lo) : 0.0f;
      float y1 = lo_live ? round_bf16((acc[q][1] + bv1) * inv_lo) : 0.0f;
      if constexpr (ADD_RES) {
        if (lo_live) {
          uint32_t zv = ld_cs_u32(z_in + off);
          y0 = bf16_lo(zv) + y0;
          y1 = bf16_hi(zv) + y1;
        }
      }
      st_cs_u32(z_out + off, lo_live ? pack_bf16x2(y0, y1) : 0u);
    }
    if (i_hi < L && j < L) {
      const int64_t off = (static_cast<int64_t>(i_hi) * L + j) * kCz + f;
      float y2 = hi_live ? round_bf16((acc[q][2] + bv0) * inv_hi) : 0.0f;
      float y3 = hi_live ? round_bf16((acc[q][3] + bv1) * inv_hi) : 0.0f;
      if constexpr (ADD_RES) {
        if (hi_live) {
          uint32_t zv = ld_cs_u32(z_in + off);
          y2 = bf16_lo(zv) + y2;
          y3 = bf16_hi(zv) + y3;
        }
      }
      st_cs_u32(z_out + off, hi_live ? pack_bf16x2(y2, y3) : 0u);
    }
  }
}

__global__ void pair_ln_stats_only_kernel(
    const __nv_bfloat16* __restrict__ z,
    float* __restrict__ stats_out,
    const uint8_t* __restrict__ seq_mask,
    int L, float eps) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int64_t T = static_cast<int64_t>(L) * L;
  if (r >= T) return;
  const int lane = threadIdx.x & 31;
  const int i = static_cast<int>(r / L);
  const int j = static_cast<int>(r - static_cast<int64_t>(i) * L);
  const bool valid = seq_ok(i, seq_mask) && seq_ok(j, seq_mask);
  if (!valid) {
    if (lane == 0) *reinterpret_cast<float2*>(stats_out + r * 2) = make_float2(0.0f, 0.0f);
    return;
  }
  float v[4];
  float sum = 0.0f;
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    v[e] = bf16_to_f32(z[r * kCz + lane * 4 + e]);
    sum += v[e];
  }
  float mean = warp_sum(sum) * (1.0f / 128.0f);
  float var = 0.0f;
  #pragma unroll
  for (int e = 0; e < 4; ++e) { float d = v[e] - mean; var += d * d; }
  float rstd = rsqrtf(warp_sum(var) * (1.0f / 128.0f) + eps);
  if (lane == 0) *reinterpret_cast<float2*>(stats_out + r * 2) = make_float2(mean, rstd);
}

// Fused OPM backward prep: reads dz_out ONCE (saves 55 MB HBM at L=464!),
// writes g_buf = valid ? dz_out * inv_norm : 0 AND optionally updates dz_in!
template <bool WRITE_G, bool WRITE_DZ>
__global__ void opm_bwd_prep_g_and_dz_kernel(
    const __nv_bfloat16* __restrict__ dz_out,
    const float* __restrict__ opm_inv_norm,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    __nv_bfloat16* __restrict__ g_out,
    __nv_bfloat16* dz_in,
    int S, int L, bool use_inv_norm, bool add_res, bool add_dz) {
  const int tid = threadIdx.x;
  const int64_t r = static_cast<int64_t>(blockIdx.x) * 8 + (tid >> 4);
  const int64_t T = static_cast<int64_t>(L) * L;
  if (r >= T) return;
  const int f8 = tid & 15;
  bool valid = true;
  float inv_n = 0.0f;
  if (seq_mask != nullptr || (WRITE_G && !use_inv_norm && msa_mask != nullptr)) {
    const int i = static_cast<int>(r / L);
    const int j = static_cast<int>(r - static_cast<int64_t>(i) * L);
    valid = seq_ok(i, seq_mask) && seq_ok(j, seq_mask);
    if (valid && WRITE_G) {
      if (use_inv_norm) {
        inv_n = __ldg(opm_inv_norm + r);
      } else {
        float norm = 0.0f;
        for (int ss = 0; ss < S; ++ss) {
          if (msa_ok(ss, i, L, msa_mask) && msa_ok(ss, j, L, msa_mask)) norm += 1.0f;
        }
        inv_n = 1.0f / (kOpmEps + norm);
      }
    }
  } else if (WRITE_G) {
    inv_n = use_inv_norm ? __ldg(opm_inv_norm + r) : (1.0f / (kOpmEps + static_cast<float>(S)));
  }

  const int64_t base = r * kCz + f8 * 8;
  if (!valid) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (WRITE_G) *reinterpret_cast<uint4*>(g_out + base) = z;
    if constexpr (WRITE_DZ) *reinterpret_cast<uint4*>(dz_in + base) = z;
    return;
  }

  const uint4 v = ld_cs_u4(dz_out + base);
  if constexpr (WRITE_G) {
    // Keep g_buf in L2 for immediate dL_t + dT_buf GEMMs!
    *reinterpret_cast<uint4*>(g_out + base) = make_uint4(
        pack_bf16x2(bf16_lo(v.x) * inv_n, bf16_hi(v.x) * inv_n),
        pack_bf16x2(bf16_lo(v.y) * inv_n, bf16_hi(v.y) * inv_n),
        pack_bf16x2(bf16_lo(v.z) * inv_n, bf16_hi(v.z) * inv_n),
        pack_bf16x2(bf16_lo(v.w) * inv_n, bf16_hi(v.w) * inv_n));
  }
  if constexpr (WRITE_DZ) {
    uint4 out_v = add_res ? v : make_uint4(0u, 0u, 0u, 0u);
    if (add_dz) {
      const uint4 pv = ld_cs_u4(dz_in + base);
      out_v = make_uint4(
          pack_bf16x2(bf16_lo(out_v.x) + bf16_lo(pv.x), bf16_hi(out_v.x) + bf16_hi(pv.x)),
          pack_bf16x2(bf16_lo(out_v.y) + bf16_lo(pv.y), bf16_hi(out_v.y) + bf16_hi(pv.y)),
          pack_bf16x2(bf16_lo(out_v.z) + bf16_lo(pv.z), bf16_hi(out_v.z) + bf16_hi(pv.z)),
          pack_bf16x2(bf16_lo(out_v.w) + bf16_lo(pv.w), bf16_hi(out_v.w) + bf16_hi(pv.w)));
    }
    // Streaming evict-first store prevents dz_in (55 MB) from evicting g_buf (55 MB) from L2!
    st_cs_u4(dz_in + base, out_v);
  }
}

// 100% uint4-coalesced dR[s, j, cr] = mask[s, j] * sum_{cl, f} dT[s, cl, j, f] * W_out[cl, cr, f]
__global__ void __launch_bounds__(128, 4) opm_bwd_dr_kernel(
    const __nv_bfloat16* __restrict__ dT_buf,  // [S*32, L*128]
    const __nv_bfloat16* __restrict__ w_out,   // [cl=32, cr=32, f=128]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    float* __restrict__ dR_f32,                // [S, L, 32] f32
    int S, int L) {
  __shared__ uint4 sDT[kCo * 16];  // [32 cl, 16 uint4] = 8 KiB
  const int row = blockIdx.x;
  if (row >= S * L) return;
  const int s = row / L;
  const int j = row - s * L;
  const int tid = threadIdx.x;
  if (!seq_ok(j, seq_mask) || !msa_ok(s, j, L, msa_mask)) {
    if (tid < kCo) dR_f32[row * kCo + tid] = 0.0f;
    return;
  }
  const int N = L * kCz;
  #pragma unroll
  for (int idx = tid; idx < kCo * 16; idx += 128) {
    const int cl = idx >> 4;
    const int f8 = idx & 15;
    sDT[idx] = ld_cs_u4(dT_buf + static_cast<int64_t>(s * kCo + cl) * N + j * kCz + f8 * 8);
  }
  __syncthreads();

  const int sub = tid >> 4;   // 0..7
  const int f8 = tid & 15;    // 0..15 -> 8 bf16 each
  const uint4* w_g4 = reinterpret_cast<const uint4*>(w_out);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int cl = 0; cl < kCo; ++cl) {
    uint4 dt = sDT[cl * 16 + f8];
    const float d0 = bf16_lo(dt.x), d1 = bf16_hi(dt.x), d2 = bf16_lo(dt.y), d3 = bf16_hi(dt.y);
    const float d4 = bf16_lo(dt.z), d5 = bf16_hi(dt.z), d6 = bf16_lo(dt.w), d7 = bf16_hi(dt.w);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int cr = sub * 4 + k;
      uint4 wv = __ldg(w_g4 + (cl * kCo + cr) * 16 + f8);
      acc[k] += d0 * bf16_lo(wv.x) + d1 * bf16_hi(wv.x) +
                d2 * bf16_lo(wv.y) + d3 * bf16_hi(wv.y) +
                d4 * bf16_lo(wv.z) + d5 * bf16_hi(wv.z) +
                d6 * bf16_lo(wv.w) + d7 * bf16_hi(wv.w);
    }
  }
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    float v = acc[k];
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    if (f8 == 0) dR_f32[row * kCo + sub * 4 + k] = v;
  }
}

// SMEM-tiled OPM dM_n[s, i, c] = dL[s, i] @ w_l[c, :]^T + dR[s, i] @ w_r[c, :]^T fused with LN bwd!
// Loads w_l/w_r (16 KiB + 16 KiB = 32 KiB) ONCE per 8 rows -> ~10x faster than scalar 1-warp kernel!
__global__ void __launch_bounds__(128, 2) opm_bwd_dm_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    const float* __restrict__ dL_t_f32,     // [L, S*32] f32
    const float* __restrict__ dR_f32,       // [S, L, 32] f32
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w_l,  // [256, 32]
    const __nv_bfloat16* __restrict__ w_r,  // [256, 32]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    __nv_bfloat16* __restrict__ dm_in,
    int S, int L, float eps) {
  __shared__ uint4 sWL[kCm * 4];  // 16 KiB
  __shared__ uint4 sWR[kCm * 4];  // 16 KiB
  __shared__ float sSc[kCm];      // 1 KiB
  __shared__ float sDL[4][kCo];
  __shared__ float sDR[4][kCo];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..3
  const int lane = tid & 31;
  const uint4* wl4 = reinterpret_cast<const uint4*>(w_l);
  const uint4* wr4 = reinterpret_cast<const uint4*>(w_r);
  #pragma unroll
  for (int idx = tid; idx < kCm * 4; idx += 128) {
    sWL[idx] = __ldg(wl4 + idx);
    sWR[idx] = __ldg(wr4 + idx);
  }
  sSc[tid] = __ldg(ln_scale + tid);
  sSc[tid + 128] = __ldg(ln_scale + tid + 128);
  __syncthreads();

  const int total_rows = S * L;
  const int r_base = blockIdx.x * 8;
  for (int half = 0; half < 2; ++half) {
    const int row = r_base + half * 4 + warp;
    if (row >= total_rows) continue;
    const int s = row / L;
    const int i = row - s * L;
    const bool valid = seq_ok(i, seq_mask) && msa_ok(s, i, L, msa_mask);
    if (!valid) {
      #pragma unroll
      for (int e = 0; e < 8; ++e) dm_in[row * kCm + lane * 8 + e] = f32_to_bf16(0.0f);
      continue;
    }
    sDL[warp][lane] = dL_t_f32[static_cast<int64_t>(i) * (S * kCo) + s * kCo + lane];
    sDR[warp][lane] = dR_f32[row * kCo + lane];
    __syncwarp();

    float x[8], g_s[8];
    float sum = 0.0f;
    const uint4 xv4 = *reinterpret_cast<const uint4*>(m_in + row * kCm + lane * 8);
    const uint32_t xp[4] = {xv4.x, xv4.y, xv4.z, xv4.w};
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int c = lane * 8 + e;
      const float xv = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      x[e] = xv;
      sum += xv;
      float dot = 0.0f;
      #pragma unroll
      for (int o4 = 0; o4 < 4; ++o4) {
        const uint4 lw = sWL[c * 4 + o4];
        const uint4 rw = sWR[c * 4 + o4];
        const int o = o4 * 8;
        dot += sDL[warp][o + 0] * bf16_lo(lw.x) + sDR[warp][o + 0] * bf16_lo(rw.x)
             + sDL[warp][o + 1] * bf16_hi(lw.x) + sDR[warp][o + 1] * bf16_hi(rw.x)
             + sDL[warp][o + 2] * bf16_lo(lw.y) + sDR[warp][o + 2] * bf16_lo(rw.y)
             + sDL[warp][o + 3] * bf16_hi(lw.y) + sDR[warp][o + 3] * bf16_hi(rw.y)
             + sDL[warp][o + 4] * bf16_lo(lw.z) + sDR[warp][o + 4] * bf16_lo(rw.z)
             + sDL[warp][o + 5] * bf16_hi(lw.z) + sDR[warp][o + 5] * bf16_hi(rw.z)
             + sDL[warp][o + 6] * bf16_lo(lw.w) + sDR[warp][o + 6] * bf16_lo(rw.w)
             + sDL[warp][o + 7] * bf16_hi(lw.w) + sDR[warp][o + 7] * bf16_hi(rw.w);
      }
      g_s[e] = dot * sSc[c];
    }
    const float mean = warp_sum(sum) * (1.0f / 256.0f);
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { x[e] -= mean; var += x[e] * x[e]; }
    const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      float xh = x[e] * rstd;
      x[e] = xh;
      c1 += g_s[e];
      c2 += g_s[e] * xh;
    }
    c1 = warp_sum(c1) * (1.0f / 256.0f);
    c2 = warp_sum(c2) * (1.0f / 256.0f);
    *reinterpret_cast<uint4*>(dm_in + row * kCm + lane * 8) = make_uint4(
        pack_bf16x2(rstd * (g_s[0] - c1 - x[0] * c2), rstd * (g_s[1] - c1 - x[1] * c2)),
        pack_bf16x2(rstd * (g_s[2] - c1 - x[2] * c2), rstd * (g_s[3] - c1 - x[3] * c2)),
        pack_bf16x2(rstd * (g_s[4] - c1 - x[4] * c2), rstd * (g_s[5] - c1 - x[5] * c2)),
        pack_bf16x2(rstd * (g_s[6] - c1 - x[6] * c2), rstd * (g_s[7] - c1 - x[7] * c2)));
  }
}

// ============================================================================
// 2. MSARowAttentionWithPairBias (C_m=256, C_z=128, H=8, D=32)
// ============================================================================

struct MsaRowWeights {
  const float* ln_m_scale;
  const float* ln_m_offset;
  const float* ln_z_scale;
  const float* ln_z_offset;
  const __nv_bfloat16* w_q;
  const __nv_bfloat16* w_k;
  const __nv_bfloat16* w_v;
  const __nv_bfloat16* w_g;
  const __nv_bfloat16* w_feat2d;  // [128, 8]
  const float* gating_b;          // [256]
  const __nv_bfloat16* w_o;       // [256, 256]
  const float* b_o;               // [256]
};

__host__ inline MsaRowWeights unpack_msa_row_weights(const void* slab, uint64_t off) {
  const uint8_t* p = static_cast<const uint8_t*>(slab) + off;
  MsaRowWeights w{};
  w.ln_m_scale = reinterpret_cast<const float*>(p);
  w.ln_m_offset = w.ln_m_scale + kCm;
  w.ln_z_scale = reinterpret_cast<const float*>(p + 2048ULL);
  w.ln_z_offset = w.ln_z_scale + kCz;
  w.w_q = reinterpret_cast<const __nv_bfloat16*>(p + 3072ULL);
  w.w_k = reinterpret_cast<const __nv_bfloat16*>(p + 134144ULL);
  w.w_v = reinterpret_cast<const __nv_bfloat16*>(p + 265216ULL);
  w.w_g = reinterpret_cast<const __nv_bfloat16*>(p + 396288ULL);
  w.w_feat2d = reinterpret_cast<const __nv_bfloat16*>(p + 527360ULL);
  w.gating_b = reinterpret_cast<const float*>(p + 529408ULL);
  w.w_o = reinterpret_cast<const __nv_bfloat16*>(p + 530432ULL);
  w.b_o = reinterpret_cast<const float*>(p + 661504ULL);
  return w;
}

__global__ void __launch_bounds__(256, 4) pair_ln_proj_bhs_fwd_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w_feat2d,
    __nv_bfloat16* __restrict__ pair_bias,
    const uint8_t* __restrict__ seq_mask,
    int L, float eps) {
  __shared__ float sW[kHeads][kCz];
  __shared__ float sSc[kCz], sOf[kCz];
  __shared__ __nv_bfloat16 sOut[kHeads][16];
  const int tid = threadIdx.x;
  #pragma unroll
  for (int idx = tid; idx < kCz * kHeads; idx += 256) {
    sW[idx & 7][idx >> 3] = bf16_to_f32(w_feat2d[idx]);
  }
  if (tid < kCz) { sSc[tid] = ln_scale[tid]; sOf[tid] = ln_offset[tid]; }
  __syncthreads();

  const int row_loc = tid >> 4;
  const int c8 = tid & 15;
  const int T = L * L;
  const int r = static_cast<int>(blockIdx.x) * 16 + row_loc;
  const int r_base = static_cast<int>(blockIdx.x) * 16;
  bool valid = (r < T);
  if (valid && seq_mask != nullptr) {
    const int i = r / L;
    const int j = r - i * L;
    valid = seq_ok(i, seq_mask) && seq_ok(j, seq_mask);
  }

  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float sum = 0.0f;
  if (valid) {
    uint4 u = *reinterpret_cast<const uint4*>(z_in + static_cast<int64_t>(r) * kCz + c8 * 8);
    uint32_t pk[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      v[q * 2 + 0] = bf16_lo(pk[q]);
      v[q * 2 + 1] = bf16_hi(pk[q]);
      sum += v[q * 2 + 0] + v[q * 2 + 1];
    }
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  sum += __shfl_xor_sync(0xffffffffu, sum, 8);
  const float mean = valid ? (sum * (1.0f / 128.0f)) : 0.0f;

  float var = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) { float d = v[e] - mean; v[e] = d; var += d * d; }
  var += __shfl_xor_sync(0xffffffffu, var, 1);
  var += __shfl_xor_sync(0xffffffffu, var, 2);
  var += __shfl_xor_sync(0xffffffffu, var, 4);
  var += __shfl_xor_sync(0xffffffffu, var, 8);
  const float rstd = valid ? rsqrtf(var * (1.0f / 128.0f) + eps) : 0.0f;

  const float4 sc0 = *reinterpret_cast<const float4*>(&sSc[c8 * 8]);
  const float4 sc1 = *reinterpret_cast<const float4*>(&sSc[c8 * 8 + 4]);
  const float4 of0 = *reinterpret_cast<const float4*>(&sOf[c8 * 8]);
  const float4 of1 = *reinterpret_cast<const float4*>(&sOf[c8 * 8 + 4]);
  const float xn[8] = {
      valid ? round_bf16(v[0] * rstd * sc0.x + of0.x) : 0.0f,
      valid ? round_bf16(v[1] * rstd * sc0.y + of0.y) : 0.0f,
      valid ? round_bf16(v[2] * rstd * sc0.z + of0.z) : 0.0f,
      valid ? round_bf16(v[3] * rstd * sc0.w + of0.w) : 0.0f,
      valid ? round_bf16(v[4] * rstd * sc1.x + of1.x) : 0.0f,
      valid ? round_bf16(v[5] * rstd * sc1.y + of1.y) : 0.0f,
      valid ? round_bf16(v[6] * rstd * sc1.z + of1.z) : 0.0f,
      valid ? round_bf16(v[7] * rstd * sc1.w + of1.w) : 0.0f,
  };

  #pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    const float4 w0 = *reinterpret_cast<const float4*>(&sW[h][c8 * 8]);
    const float4 w1 = *reinterpret_cast<const float4*>(&sW[h][c8 * 8 + 4]);
    float dot = xn[0] * w0.x + xn[1] * w0.y + xn[2] * w0.z + xn[3] * w0.w +
                xn[4] * w1.x + xn[5] * w1.y + xn[6] * w1.z + xn[7] * w1.w;
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
    if (c8 == 0) sOut[h][row_loc] = f32_to_bf16(valid ? dot : 0.0f);
  }
  __syncthreads();
  if (tid < kHeads * 16) {
    const int h = tid >> 4;
    const int rl = tid & 15;
    if (r_base + rl < T) pair_bias[static_cast<int64_t>(h) * T + r_base + rl] = sOut[h][rl];
  }
}

__global__ void __launch_bounds__(256, 4) pair_ln_proj_bhs_bwd_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ dS_s,  // [S, 8, L, L] bf16 (fits L2 w/ z_in + P_s!)
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w_feat2d,
    __nv_bfloat16* dz_in,
    const uint8_t* __restrict__ seq_mask,
    int S, int L, float eps, bool add_dz) {
  __shared__ float sW[kHeads][kCz];
  __shared__ float sSc[kCz];
  __shared__ float sDB[16][kHeads];
  const int tid = threadIdx.x;
  #pragma unroll
  for (int idx = tid; idx < kCz * kHeads; idx += 256) {
    sW[idx & 7][idx >> 3] = bf16_to_f32(w_feat2d[idx]);
  }
  if (tid < kCz) sSc[tid] = ln_scale[tid];

  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t s_stride = static_cast<int64_t>(kHeads) * T;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * 16;
  const int row_loc = tid >> 4;
  const int c8 = tid & 15;

  for (int64_t r_base = static_cast<int64_t>(blockIdx.x) * 16; r_base < T; r_base += grid_stride) {
    if (tid < kHeads * 16) {
      const int h = tid >> 4;
      const int rl = tid & 15;
      const int64_t rg = r_base + rl;
      float sum_s = 0.0f;
      if (rg < T) {
        const __nv_bfloat16* p = dS_s + static_cast<int64_t>(h) * T + rg;
        for (int s = 0; s < S; ++s) sum_s += bf16_to_f32(__ldg(p + static_cast<int64_t>(s) * s_stride));
      }
      sDB[rl][h] = sum_s;
    }
    __syncthreads();
    const float4 sc0 = *reinterpret_cast<const float4*>(&sSc[c8 * 8]);
    const float4 sc1 = *reinterpret_cast<const float4*>(&sSc[c8 * 8 + 4]);

    const int64_t r = r_base + row_loc;
    bool valid = (r < T);
    if (valid && seq_mask != nullptr) {
      const int i = static_cast<int>(r / L);
      const int j = static_cast<int>(r - static_cast<int64_t>(i) * L);
      valid = seq_ok(i, seq_mask) && seq_ok(j, seq_mask);
    }

    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float gs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float sum = 0.0f;
    if (valid) {
      uint4 u = *reinterpret_cast<const uint4*>(z_in + r * kCz + c8 * 8);
      uint32_t pk[4] = {u.x, u.y, u.z, u.w};
      float dzn[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      #pragma unroll
      for (int h = 0; h < kHeads; ++h) {
        const float dbh = sDB[row_loc][h];
        const float4 w0 = *reinterpret_cast<const float4*>(&sW[h][c8 * 8]);
        const float4 w1 = *reinterpret_cast<const float4*>(&sW[h][c8 * 8 + 4]);
        dzn[0] += dbh * w0.x; dzn[1] += dbh * w0.y; dzn[2] += dbh * w0.z; dzn[3] += dbh * w0.w;
        dzn[4] += dbh * w1.x; dzn[5] += dbh * w1.y; dzn[6] += dbh * w1.z; dzn[7] += dbh * w1.w;
      }
      const float sv[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        v[e] = ((e & 1) == 0) ? bf16_lo(pk[e >> 1]) : bf16_hi(pk[e >> 1]);
        sum += v[e];
        gs[e] = round_bf16(dzn[e]) * sv[e];
      }
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    const float mean = valid ? (sum * (1.0f / 128.0f)) : 0.0f;

    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { v[e] -= mean; var += v[e] * v[e]; }
    var += __shfl_xor_sync(0xffffffffu, var, 1);
    var += __shfl_xor_sync(0xffffffffu, var, 2);
    var += __shfl_xor_sync(0xffffffffu, var, 4);
    var += __shfl_xor_sync(0xffffffffu, var, 8);
    const float rstd = valid ? rsqrtf(var * (1.0f / 128.0f) + eps) : 0.0f;

    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      float xh = v[e] * rstd;
      v[e] = xh;
      c1 += gs[e];
      c2 += gs[e] * xh;
    }
    c1 += __shfl_xor_sync(0xffffffffu, c1, 1);
    c1 += __shfl_xor_sync(0xffffffffu, c1, 2);
    c1 += __shfl_xor_sync(0xffffffffu, c1, 4);
    c1 += __shfl_xor_sync(0xffffffffu, c1, 8);
    c2 += __shfl_xor_sync(0xffffffffu, c2, 1);
    c2 += __shfl_xor_sync(0xffffffffu, c2, 2);
    c2 += __shfl_xor_sync(0xffffffffu, c2, 4);
    c2 += __shfl_xor_sync(0xffffffffu, c2, 8);
    c1 *= (1.0f / 128.0f);
    c2 *= (1.0f / 128.0f);

    if (r < T) {
      if (!valid) {
        st_cs_u4(dz_in + r * kCz + c8 * 8, make_uint4(0u, 0u, 0u, 0u));
      } else {
        float out_f[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) out_f[e] = rstd * (gs[e] - c1 - v[e] * c2);
        if (add_dz) {
          uint4 prev = ld_cs_u4(dz_in + r * kCz + c8 * 8);
          uint32_t pp[4] = {prev.x, prev.y, prev.z, prev.w};
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            out_f[e] += ((e & 1) == 0) ? bf16_lo(pp[e >> 1]) : bf16_hi(pp[e >> 1]);
          }
        }
        st_cs_u4(dz_in + r * kCz + c8 * 8, make_uint4(
            pack_bf16x2(out_f[0], out_f[1]), pack_bf16x2(out_f[2], out_f[3]),
            pack_bf16x2(out_f[4], out_f[5]), pack_bf16x2(out_f[6], out_f[7])));
      }
    }
    __syncthreads();
  }
}

// Helper: count physically valid keys (seq_mask!=0) and logically live keys (seq_mask!=0 && msa_mask!=0)
// for MSA row s across [0, L). Runs identically across all lanes of a warp (< 0.2 us in L1).
__device__ __forceinline__ void count_row_keys(
    int s, int L, int lane,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int* out_n_phys, int* out_n_live) {
  if (seq_mask == nullptr && msa_mask == nullptr) {
    *out_n_phys = L;
    *out_n_live = L;
    return;
  }
  int np = 0, nl = 0;
  for (int base = 0; base < L; base += 32) {
    const int k = base + lane;
    const bool p = (k < L) && seq_ok(k, seq_mask);
    const bool l = p && msa_ok(s, k, L, msa_mask);
    np += __popc(__ballot_sync(0xffffffffu, p));
    nl += __popc(__ballot_sync(0xffffffffu, l));
  }
  *out_n_phys = np;
  *out_n_live = nl;
}

// Tensor Core FlashAttention for MSARowAttentionWithPairBias (BM=32, BK=32, D=32, 2 warps!).
// Explicitly:
//   - Excludes physically padded keys (seq_mask==0) from softmax normalization (P=0).
//   - Handles all-logically-masked rows (n_phys>0 && n_live==0) with exact uniform 1/n_phys attention!
__global__ void __launch_bounds__(64, 4) msa_row_attn_gate_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    const __nv_bfloat16* __restrict__ pair_bias,
    __nv_bfloat16* __restrict__ O_gated,
    float* __restrict__ lse_out,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L) {
  __shared__ uint4 sK[32 * 4];
  __shared__ uint4 sV[32 * 4];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int sh = blockIdx.y;
  const int s = sh >> 3;
  const int h = sh & 7;
  const int q_blk = blockIdx.x * 32;
  const int q_row = q_blk + warp_id * 16;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t s_row_base = static_cast<int64_t>(s) * L;
  const int hd_off = h * kDh;

  int n_phys = 0, n_live = 0;
  count_row_keys(s, L, lane, seq_mask, msa_mask, &n_phys, &n_live);
  const bool all_log_masked = (n_phys > 0) && (n_live == 0);

  const int r_lo = q_row + g;
  const int r_hi = r_lo + 8;
  const bool lo_ok = (r_lo < L) && seq_ok(r_lo, seq_mask);
  const bool hi_ok = (r_hi < L) && seq_ok(r_hi, seq_mask);

  if (n_phys == 0) {
    if (lse_out && t == 0) {
      if (r_lo < L) lse_out[static_cast<int64_t>(sh) * L + r_lo] = 0.0f;
      if (r_hi < L) lse_out[static_cast<int64_t>(sh) * L + r_hi] = 0.0f;
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      if (r_lo < L) *reinterpret_cast<uint32_t*>(O_gated + (s_row_base + r_lo) * kCm + hd_off + d0) = 0u;
      if (r_hi < L) *reinterpret_cast<uint32_t*>(O_gated + (s_row_base + r_hi) * kCm + hd_off + d0) = 0u;
    }
    return;
  }

  // Exact uniform finite-value attention for all-logically-masked rows (avoids -1e8 + log(L) rounding!).
  if (all_log_masked) {
    const float inv_p = 1.0f / static_cast<float>(n_phys);
    float acc_u[4][2];
    #pragma unroll
    for (int q = 0; q < 4; ++q) { acc_u[q][0] = 0.0f; acc_u[q][1] = 0.0f; }
    for (int kj = 0; kj < L; ++kj) {
      if (!seq_ok(kj, seq_mask)) continue;
      const int64_t v_row = (s_row_base + kj) * kCm + hd_off;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        const uint32_t vv = *reinterpret_cast<const uint32_t*>(V + v_row + d0);
        float v0 = bf16_lo(vv), v1 = bf16_hi(vv);
        acc_u[q][0] += isfinite(v0) ? v0 : 0.0f;
        acc_u[q][1] += isfinite(v1) ? v1 : 0.0f;
      }
    }
    if (lse_out && t == 0) {
      if (r_lo < L) lse_out[static_cast<int64_t>(sh) * L + r_lo] = -INFINITY;
      if (r_hi < L) lse_out[static_cast<int64_t>(sh) * L + r_hi] = -INFINITY;
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
      const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
      const float o0 = acc_u[q][0] * inv_p;
      const float o1 = acc_u[q][1] * inv_p;
      if (r_lo < L) {
        const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
        uint32_t out = 0u;
        if (lo_ok) {
          uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
          out = pack_bf16x2(o0 * sigmoidf_fast(bf16_lo(gv) + gb0),
                            o1 * sigmoidf_fast(bf16_hi(gv) + gb1));
        }
        *reinterpret_cast<uint32_t*>(O_gated + off) = out;
      }
      if (r_hi < L) {
        const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
        uint32_t out = 0u;
        if (hi_ok) {
          uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
          out = pack_bf16x2(o0 * sigmoidf_fast(bf16_lo(gv) + gb0),
                            o1 * sigmoidf_fast(bf16_hi(gv) + gb1));
        }
        *reinterpret_cast<uint32_t*>(O_gated + off) = out;
      }
    }
    return;
  }

  #pragma unroll
  for (int idx = tid; idx < 32 * 4; idx += 64) {
    const int r = idx >> 2;
    const int c8 = idx & 3;
    const int qi = q_blk + r;
    const bool ok = (qi < L) && seq_ok(qi, seq_mask);
    sK[swz<4>(r, c8)] = ok ? *reinterpret_cast<const uint4*>(
                                  Q + (s_row_base + qi) * kCm + hd_off + c8 * 8)
                           : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  uint32_t q_frag[2][4];
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    ldmatrix_x4(q_frag[kk], smem_u32(&sK[swz<4>(warp_id * 16 + lm_r, kk * 2 + lm_c8)]));
  }
  __syncthreads();

  float acc_o[4][4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) acc_o[q][0] = acc_o[q][1] = acc_o[q][2] = acc_o[q][3] = 0.0f;
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;

  const __nv_bfloat16* pb_lo = pair_bias + static_cast<int64_t>(h) * T + static_cast<int64_t>(lo_ok ? r_lo : 0) * L;
  const __nv_bfloat16* pb_hi = pair_bias + static_cast<int64_t>(h) * T + static_cast<int64_t>(hi_ok ? r_hi : 0) * L;

  for (int k0 = 0; k0 < L; k0 += 32) {
    #pragma unroll
    for (int idx = tid; idx < 32 * 4; idx += 64) {
      const int r = idx >> 2;
      const int c8 = idx & 3;
      const int kj = k0 + r;
      const bool p_ok = (kj < L) && seq_ok(kj, seq_mask);
      const bool l_ok = p_ok && msa_ok(s, kj, L, msa_mask);
      const int64_t off = (s_row_base + (p_ok ? kj : 0)) * kCm + hd_off + c8 * 8;
      // Load K/V only for logically live keys when n_live > 0 (masked keys contribute logit -1e8 -> exp=0).
      sK[swz<4>(r, c8)] = l_ok ? *reinterpret_cast<const uint4*>(K + off) : make_uint4(0u, 0u, 0u, 0u);
      sV[swz<4>(r, c8)] = l_ok ? *reinterpret_cast<const uint4*>(V + off) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float acc_s[4][4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) acc_s[q][0] = acc_s[q][1] = acc_s[q][2] = acc_s[q][3] = 0.0f;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(&sK[swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_s[np * 2 + 0], q_frag[kk], b0, acc_s[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_s[np * 2 + 1], q_frag[kk], b1, acc_s[np * 2 + 1]);
      }
    }

    float rmax_lo = -INFINITY, rmax_hi = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kg0 = k0 + j * 8 + 2 * t;
      const int kg1 = kg0 + 1;
      const bool p0 = (kg0 < L) && seq_ok(kg0, seq_mask);
      const bool p1 = (kg1 < L) && seq_ok(kg1, seq_mask);
      const float mb0 = (p0 && msa_ok(s, kg0, L, msa_mask)) ? 0.0f : kMaskBias;
      const float mb1 = (p1 && msa_ok(s, kg1, L, msa_mask)) ? 0.0f : kMaskBias;
      // Physically padded keys are strictly excluded from softmax via -INFINITY!
      float s0 = p0 ? fminf(fmaxf(acc_s[j][0] * kAttnScale + (lo_ok ? bf16_to_f32(__ldg(pb_lo + kg0)) : 0.0f) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
      float s1 = p1 ? fminf(fmaxf(acc_s[j][1] * kAttnScale + (lo_ok ? bf16_to_f32(__ldg(pb_lo + kg1)) : 0.0f) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
      float s2 = p0 ? fminf(fmaxf(acc_s[j][2] * kAttnScale + (hi_ok ? bf16_to_f32(__ldg(pb_hi + kg0)) : 0.0f) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
      float s3 = p1 ? fminf(fmaxf(acc_s[j][3] * kAttnScale + (hi_ok ? bf16_to_f32(__ldg(pb_hi + kg1)) : 0.0f) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
      acc_s[j][0] = s0; acc_s[j][1] = s1; acc_s[j][2] = s2; acc_s[j][3] = s3;
      rmax_lo = fmaxf(rmax_lo, fmaxf(s0, s1));
      rmax_hi = fmaxf(rmax_hi, fmaxf(s2, s3));
    }
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));
    const float m_new_lo = fmaxf(m_lo, rmax_lo);
    const float m_new_hi = fmaxf(m_hi, rmax_hi);
    const float alpha_lo = (m_lo == -INFINITY || m_new_lo == -INFINITY) ? 0.0f : expf(m_lo - m_new_lo);
    const float alpha_hi = (m_hi == -INFINITY || m_new_hi == -INFINITY) ? 0.0f : expf(m_hi - m_new_hi);
    l_lo *= alpha_lo; l_hi *= alpha_hi;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      acc_o[q][0] *= alpha_lo; acc_o[q][1] *= alpha_lo;
      acc_o[q][2] *= alpha_hi; acc_o[q][3] *= alpha_hi;
    }

    uint32_t p_frag[2][4];
    float lsum_lo = 0.0f, lsum_hi = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kg0 = k0 + j * 8 + 2 * t;
      const int kg1 = kg0 + 1;
      const bool p0_ok = (kg0 < L) && seq_ok(kg0, seq_mask);
      const bool p1_ok = (kg1 < L) && seq_ok(kg1, seq_mask);
      float p0 = (p0_ok && m_new_lo > -INFINITY) ? round_bf16(expf(acc_s[j][0] - m_new_lo)) : 0.0f;
      float p1 = (p1_ok && m_new_lo > -INFINITY) ? round_bf16(expf(acc_s[j][1] - m_new_lo)) : 0.0f;
      float p2 = (p0_ok && m_new_hi > -INFINITY) ? round_bf16(expf(acc_s[j][2] - m_new_hi)) : 0.0f;
      float p3 = (p1_ok && m_new_hi > -INFINITY) ? round_bf16(expf(acc_s[j][3] - m_new_hi)) : 0.0f;
      lsum_lo += p0 + p1;
      lsum_hi += p2 + p3;
      const int kt = j >> 1;
      if ((j & 1) == 0) {
        p_frag[kt][0] = pack_bf16x2(p0, p1);
        p_frag[kt][1] = pack_bf16x2(p2, p3);
      } else {
        p_frag[kt][2] = pack_bf16x2(p0, p1);
        p_frag[kt][3] = pack_bf16x2(p2, p3);
      }
    }
    lsum_lo += __shfl_xor_sync(0xffffffffu, lsum_lo, 1);
    lsum_lo += __shfl_xor_sync(0xffffffffu, lsum_lo, 2);
    lsum_hi += __shfl_xor_sync(0xffffffffu, lsum_hi, 1);
    lsum_hi += __shfl_xor_sync(0xffffffffu, lsum_hi, 2);
    l_lo += lsum_lo; l_hi += lsum_hi;
    m_lo = m_new_lo; m_hi = m_new_hi;

    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sV[swz<4>(kt * 16 + lm_r, np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_o[np * 2 + 0], p_frag[kt], b0, acc_o[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_o[np * 2 + 1], p_frag[kt], b1, acc_o[np * 2 + 1]);
      }
    }
    __syncthreads();
  }

  const float inv_l_lo = (lo_ok && l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv_l_hi = (hi_ok && l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  if (lse_out && t == 0) {
    if (r_lo < L) lse_out[static_cast<int64_t>(sh) * L + r_lo] = lo_ok ? (m_lo + logf(fmaxf(l_lo, 1e-30f))) : 0.0f;
    if (r_hi < L) lse_out[static_cast<int64_t>(sh) * L + r_hi] = hi_ok ? (m_hi + logf(fmaxf(l_hi, 1e-30f))) : 0.0f;
  }
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int d0 = q * 8 + 2 * t;
    const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
    const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
    if (r_lo < L) {
      const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
      uint32_t out = 0u;
      if (lo_ok) {
        uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
        out = pack_bf16x2(acc_o[q][0] * inv_l_lo * sigmoidf_fast(bf16_lo(gv) + gb0),
                          acc_o[q][1] * inv_l_lo * sigmoidf_fast(bf16_hi(gv) + gb1));
      }
      *reinterpret_cast<uint32_t*>(O_gated + off) = out;
    }
    if (r_hi < L) {
      const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
      uint32_t out = 0u;
      if (hi_ok) {
        uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
        out = pack_bf16x2(acc_o[q][2] * inv_l_hi * sigmoidf_fast(bf16_lo(gv) + gb0),
                          acc_o[q][3] * inv_l_hi * sigmoidf_fast(bf16_hi(gv) + gb1));
      }
      *reinterpret_cast<uint32_t*>(O_gated + off) = out;
    }
  }
}

// MSARow epilogue: bf16(o_proj + bf16(b_o)) -> exact 0-ULP BF16 dropout -> + residual -> seq_mask!
__global__ void msa_row_bias_drop_res_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    const __nv_bfloat16* __restrict__ o_proj,
    const float* __restrict__ b_o,
    __nv_bfloat16* __restrict__ m_out,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ keep_rate_ptr,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L, bool add_res) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(S) * L * kCm;
  if (idx >= total) return;
  const int c = static_cast<int>(idx & 255);
  const int row = static_cast<int>(idx >> 8);
  const int s = row / L;
  const int i = row - s * L;
  if (!seq_ok(i, seq_mask)) {
    m_out[idx] = f32_to_bf16(0.0f);
    return;
  }
  float val = round_bf16(bf16_to_f32(o_proj[idx]) + round_bf16(__ldg(b_o + c)));
  if (keep_u8 != nullptr) {
    float kr = round_bf16(*keep_rate_ptr);
    bool keep = (keep_u8[i * kCm + c] != 0);
    val = (kr > 0.0f) ? bf16_drop_fwd(val, keep, kr) : 0.0f;
  }
  if (add_res) {
    float r = bf16_to_f32(m_in[idx]);
    if (!msa_ok(s, i, L, msa_mask) && !isfinite(r)) r = 0.0f;
    val = r + val;
  }
  m_out[idx] = f32_to_bf16(val);
}

__global__ void msa_row_drop_bwd_kernel(
    const __nv_bfloat16* __restrict__ dm_out,
    __nv_bfloat16* __restrict__ d_delta,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ keep_rate_ptr,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(S) * L * kCm;
  if (idx >= total) return;
  const int c = static_cast<int>(idx & 255);
  const int row = static_cast<int>(idx >> 8);
  const int s = row / L;
  const int i = row - s * L;
  if (!seq_ok(i, seq_mask)) {
    d_delta[idx] = f32_to_bf16(0.0f);
    return;
  }
  float g = bf16_to_f32(dm_out[idx]);
  if (!msa_ok(s, i, L, msa_mask) && !isfinite(g)) g = 0.0f;
  if (keep_u8 != nullptr) {
    float kr = round_bf16(*keep_rate_ptr);
    bool keep = (keep_u8[i * kCm + c] != 0);
    g = (kr > 0.0f) ? bf16_drop_bwd(g, keep, kr) : 0.0f;
  }
  d_delta[idx] = f32_to_bf16(g);
}

// Zero physically dead seq_mask rows and sanitize nonfinite logically masked rows
// before cuBLAS backward contractions (reuses dead scratch buffer -> 0 extra bytes).
template <bool GUARD_NONFINITE_MASKED>
__global__ void sanitize_dm_out_kernel(
    const __nv_bfloat16* __restrict__ dm_out,
    __nv_bfloat16* __restrict__ dm_san,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(S) * L * kCm;
  if (idx >= total) return;
  const int row = static_cast<int>(idx >> 8);
  const int s = row / L;
  const int i = row - s * L;
  if (!seq_ok(i, seq_mask)) {
    dm_san[idx] = f32_to_bf16(0.0f);
    return;
  }
  float g = bf16_to_f32(dm_out[idx]);
  if constexpr (GUARD_NONFINITE_MASKED) {
    if (!msa_ok(s, i, L, msa_mask) && !isfinite(g)) g = 0.0f;
  }
  dm_san[idx] = f32_to_bf16(g);
}

// Alignment-safe store helpers for odd-L [S, 8, L, L] rows (P0 #4).
__device__ __forceinline__ void store_pair_bf16(__nv_bfloat16* row, int col, float v0, float v1, bool v1_ok, bool row_aligned) {
  if (v1_ok && row_aligned) {
    *reinterpret_cast<uint32_t*>(row + col) = pack_bf16x2(v0, v1);
  } else {
    row[col] = f32_to_bf16(v0);
    if (v1_ok) row[col + 1] = f32_to_bf16(v1);
  }
}

// FlashAttention-2 fused MSARow backward (eliminates separate attn_fwd + O_gated + lse + Pass1 dP!):
//   - Pass 1 runs online softmax to compute exact (lse, O = sum P * V) in registers,
//     then forms dG and exact delta = sum_d (dWA[d] * O[d]) = sum_j P_ij * dP_ij!
//   - Pass 2 writes BOTH P_s (BF16) and dS_s (BF16 -> halves HBM, fits RTX 5090 96 MB L2!)
//     alignment-safely for odd L, and accumulates dQ = scale * dS @ K.
//   - Explicit all-logically-masked path (P = 1/n_phys, dS = 0, dQ = 0) & singleton (dS = 0, dQ = 0).
__global__ void __launch_bounds__(64, 4) msa_row_attn_gate_bwd_q_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    const __nv_bfloat16* __restrict__ pair_bias,
    const __nv_bfloat16* __restrict__ d_ogated,
    __nv_bfloat16* __restrict__ dQ,
    __nv_bfloat16* __restrict__ dG,
    __nv_bfloat16* __restrict__ dS_s,
    __nv_bfloat16* __restrict__ P_s,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L) {
  __shared__ uint4 sK[32 * 4];
  __shared__ uint4 sV[32 * 4];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int sh = blockIdx.y;
  const int s = sh >> 3;
  const int h = sh & 7;
  const int q_blk = blockIdx.x * 32;
  const int q_row = q_blk + warp_id * 16;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t s_row_base = static_cast<int64_t>(s) * L;
  const int hd_off = h * kDh;

  int n_phys = 0, n_live = 0;
  count_row_keys(s, L, lane, seq_mask, msa_mask, &n_phys, &n_live);
  const bool all_log_masked = (n_phys > 0) && (n_live == 0);
  const bool singleton_live = (n_live == 1);

  const int r_lo = q_row + g;
  const int r_hi = r_lo + 8;
  const bool lo_ok = (r_lo < L) && seq_ok(r_lo, seq_mask);
  const bool hi_ok = (r_hi < L) && seq_ok(r_hi, seq_mask);

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  // Stage Q -> q_frag (sanitizing nonfinite logically masked queries).
  #pragma unroll
  for (int idx = tid; idx < 32 * 4; idx += 64) {
    const int r = idx >> 2;
    const int c8 = idx & 3;
    const int qi = q_blk + r;
    const bool ok = (qi < L) && seq_ok(qi, seq_mask);
    const int64_t off = (s_row_base + (ok ? qi : 0)) * kCm + hd_off + c8 * 8;
    uint4 qv = ok ? *reinterpret_cast<const uint4*>(Q + off) : make_uint4(0u, 0u, 0u, 0u);
    if (ok && !msa_ok(s, qi, L, msa_mask)) qv = sanitize_u4_bf16(qv);
    sK[swz<4>(r, c8)] = qv;
  }
  __syncthreads();
  uint32_t q_frag[2][4];
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    ldmatrix_x4(q_frag[kk], smem_u32(&sK[swz<4>(warp_id * 16 + lm_r, kk * 2 + lm_c8)]));
  }
  __syncthreads();

  const __nv_bfloat16* pb_lo = pair_bias + static_cast<int64_t>(h) * T + static_cast<int64_t>(lo_ok ? r_lo : 0) * L;
  const __nv_bfloat16* pb_hi = pair_bias + static_cast<int64_t>(h) * T + static_cast<int64_t>(hi_ok ? r_hi : 0) * L;
  __nv_bfloat16* ds_lo_row = dS_s + static_cast<int64_t>(sh) * T + static_cast<int64_t>(r_lo < L ? r_lo : 0) * L;
  __nv_bfloat16* ds_hi_row = dS_s + static_cast<int64_t>(sh) * T + static_cast<int64_t>(r_hi < L ? r_hi : 0) * L;
  __nv_bfloat16* p_lo_row = P_s + static_cast<int64_t>(sh) * T + static_cast<int64_t>(r_lo < L ? r_lo : 0) * L;
  __nv_bfloat16* p_hi_row = P_s + static_cast<int64_t>(sh) * T + static_cast<int64_t>(r_hi < L ? r_hi : 0) * L;
  const bool ds_lo_al = ((reinterpret_cast<uintptr_t>(ds_lo_row) & 3u) == 0u);
  const bool ds_hi_al = ((reinterpret_cast<uintptr_t>(ds_hi_row) & 3u) == 0u);
  const bool p_lo_al = ((reinterpret_cast<uintptr_t>(p_lo_row) & 3u) == 0u);
  const bool p_hi_al = ((reinterpret_cast<uintptr_t>(p_hi_row) & 3u) == 0u);

  // --- Pass 1: online softmax -> exact (lse, O = sum P * V) in registers (zero dP MMA, zero P_s write!) ---
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;
  float acc_o[4][4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) acc_o[q][0] = acc_o[q][1] = acc_o[q][2] = acc_o[q][3] = 0.0f;

  if (n_phys > 0) {
    for (int k0 = 0; k0 < L; k0 += 32) {
      #pragma unroll
      for (int idx = tid; idx < 32 * 4; idx += 64) {
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int kj = k0 + r;
        const bool l_ok = (kj < L) && seq_ok(kj, seq_mask) && (all_log_masked || msa_ok(s, kj, L, msa_mask));
        const int64_t off = (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8;
        sK[swz<4>(r, c8)] = (!all_log_masked && l_ok) ? *reinterpret_cast<const uint4*>(K + off) : make_uint4(0u, 0u, 0u, 0u);
        sV[swz<4>(r, c8)] = l_ok ? *reinterpret_cast<const uint4*>(V + off) : make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();

      uint32_t p_frag[2][4];
      if (all_log_masked) {
        const float pu = 1.0f / static_cast<float>(n_phys);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kg0 = k0 + j * 8 + 2 * t;
          const int kg1 = kg0 + 1;
          const float pv0 = (kg0 < L && seq_ok(kg0, seq_mask)) ? pu : 0.0f;
          const float pv1 = (kg1 < L && seq_ok(kg1, seq_mask)) ? pu : 0.0f;
          const uint32_t pl = pack_bf16x2(lo_ok ? pv0 : 0.0f, lo_ok ? pv1 : 0.0f);
          const uint32_t ph = pack_bf16x2(hi_ok ? pv0 : 0.0f, hi_ok ? pv1 : 0.0f);
          const int kt = j >> 1;
          if ((j & 1) == 0) { p_frag[kt][0] = pl; p_frag[kt][1] = ph; }
          else              { p_frag[kt][2] = pl; p_frag[kt][3] = ph; }
        }
        l_lo = 1.0f; l_hi = 1.0f;
      } else {
        float acc_s[4][4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) acc_s[q][0] = acc_s[q][1] = acc_s[q][2] = acc_s[q][3] = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          #pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t bk[4];
            ldmatrix_x4(bk, smem_u32(&sK[swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
            uint32_t bk0[2] = {bk[0], bk[1]}, bk1[2] = {bk[2], bk[3]};
            mma_m16n8k16_bf16(acc_s[np * 2 + 0], q_frag[kk], bk0, acc_s[np * 2 + 0]);
            mma_m16n8k16_bf16(acc_s[np * 2 + 1], q_frag[kk], bk1, acc_s[np * 2 + 1]);
          }
        }
        float mt_lo = -INFINITY, mt_hi = -INFINITY;
        float sc_l0[4], sc_l1[4], sc_h0[4], sc_h1[4];
        bool ok_p0[4], ok_p1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kg0 = k0 + j * 8 + 2 * t;
          const int kg1 = kg0 + 1;
          ok_p0[j] = (kg0 < L) && seq_ok(kg0, seq_mask);
          ok_p1[j] = (kg1 < L) && seq_ok(kg1, seq_mask);
          const float mb0 = (ok_p0[j] && msa_ok(s, kg0, L, msa_mask)) ? 0.0f : kMaskBias;
          const float mb1 = (ok_p1[j] && msa_ok(s, kg1, L, msa_mask)) ? 0.0f : kMaskBias;
          sc_l0[j] = ok_p0[j] ? fminf(fmaxf(acc_s[j][0] * kAttnScale + (lo_ok ? bf16_to_f32(__ldg(pb_lo + kg0)) : 0.0f) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
          sc_l1[j] = ok_p1[j] ? fminf(fmaxf(acc_s[j][1] * kAttnScale + (lo_ok ? bf16_to_f32(__ldg(pb_lo + kg1)) : 0.0f) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
          sc_h0[j] = ok_p0[j] ? fminf(fmaxf(acc_s[j][2] * kAttnScale + (hi_ok ? bf16_to_f32(__ldg(pb_hi + kg0)) : 0.0f) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
          sc_h1[j] = ok_p1[j] ? fminf(fmaxf(acc_s[j][3] * kAttnScale + (hi_ok ? bf16_to_f32(__ldg(pb_hi + kg1)) : 0.0f) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
          mt_lo = fmaxf(mt_lo, fmaxf(sc_l0[j], sc_l1[j]));
          mt_hi = fmaxf(mt_hi, fmaxf(sc_h0[j], sc_h1[j]));
        }
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 1));
        mt_lo = fmaxf(mt_lo, __shfl_xor_sync(0xffffffffu, mt_lo, 2));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 1));
        mt_hi = fmaxf(mt_hi, __shfl_xor_sync(0xffffffffu, mt_hi, 2));
        const float mn_lo = fmaxf(m_lo, mt_lo);
        const float mn_hi = fmaxf(m_hi, mt_hi);
        const float a_lo = (m_lo > -INFINITY && mn_lo > -INFINITY) ? expf(m_lo - mn_lo) : 0.0f;
        const float a_hi = (m_hi > -INFINITY && mn_hi > -INFINITY) ? expf(m_hi - mn_hi) : 0.0f;
        l_lo *= a_lo; l_hi *= a_hi;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          acc_o[q][0] *= a_lo; acc_o[q][1] *= a_lo;
          acc_o[q][2] *= a_hi; acc_o[q][3] *= a_hi;
        }
        float sl_lo = 0.0f, sl_hi = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float pl0 = (lo_ok && ok_p0[j] && mn_lo > -INFINITY) ? round_bf16(expf(sc_l0[j] - mn_lo)) : 0.0f;
          const float pl1 = (lo_ok && ok_p1[j] && mn_lo > -INFINITY) ? round_bf16(expf(sc_l1[j] - mn_lo)) : 0.0f;
          const float ph0 = (hi_ok && ok_p0[j] && mn_hi > -INFINITY) ? round_bf16(expf(sc_h0[j] - mn_hi)) : 0.0f;
          const float ph1 = (hi_ok && ok_p1[j] && mn_hi > -INFINITY) ? round_bf16(expf(sc_h1[j] - mn_hi)) : 0.0f;
          sl_lo += pl0 + pl1; sl_hi += ph0 + ph1;
          const int kt = j >> 1;
          if ((j & 1) == 0) { p_frag[kt][0] = pack_bf16x2(pl0, pl1); p_frag[kt][1] = pack_bf16x2(ph0, ph1); }
          else              { p_frag[kt][2] = pack_bf16x2(pl0, pl1); p_frag[kt][3] = pack_bf16x2(ph0, ph1); }
        }
        sl_lo += __shfl_xor_sync(0xffffffffu, sl_lo, 1);
        sl_lo += __shfl_xor_sync(0xffffffffu, sl_lo, 2);
        sl_hi += __shfl_xor_sync(0xffffffffu, sl_hi, 1);
        sl_hi += __shfl_xor_sync(0xffffffffu, sl_hi, 2);
        l_lo += sl_lo; l_hi += sl_hi;
        m_lo = mn_lo; m_hi = mn_hi;
      }

      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bv[4];
          ldmatrix_x4_trans(bv, smem_u32(&sV[swz<4>(kt * 16 + lm_r, np * 2 + lm_c8)]));
          uint32_t bv0[2] = {bv[0], bv[1]}, bv1[2] = {bv[2], bv[3]};
          mma_m16n8k16_bf16(acc_o[np * 2 + 0], p_frag[kt], bv0, acc_o[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_o[np * 2 + 1], p_frag[kt], bv1, acc_o[np * 2 + 1]);
        }
      }
      __syncthreads();
    }
  }

  const float inv_l_lo = (lo_ok && l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv_l_hi = (hi_ok && l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

  // Form dG, dwa_frag, AND exact delta = sum_d dWA_d * O_d (= sum_j P_ij * dP_ij)!
  uint32_t dwa_frag[2][4];
  float delta_lo = 0.0f, delta_hi = 0.0f;
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int d0 = q * 8 + 2 * t;
    const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
    const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    if (r_lo < L) {
      const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
      uint32_t dgo = 0u;
      if (lo_ok) {
        uint32_t dog = *reinterpret_cast<const uint32_t*>(d_ogated + off);
        uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
        float gs0 = sigmoidf_fast(bf16_lo(gv) + gb0);
        float gs1 = sigmoidf_fast(bf16_hi(gv) + gb1);
        float o0 = acc_o[q][0] * inv_l_lo;
        float o1 = acc_o[q][1] * inv_l_lo;
        w0 = round_bf16(bf16_lo(dog) * gs0); w1 = round_bf16(bf16_hi(dog) * gs1);
        delta_lo += w0 * o0 + w1 * o1;
        dgo = pack_bf16x2(bf16_lo(dog) * round_bf16(o0 * gs0) * (1.0f - gs0),
                          bf16_hi(dog) * round_bf16(o1 * gs1) * (1.0f - gs1));
      }
      *reinterpret_cast<uint32_t*>(dG + off) = dgo;
    }
    if (r_hi < L) {
      const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
      uint32_t dgo = 0u;
      if (hi_ok) {
        uint32_t dog = *reinterpret_cast<const uint32_t*>(d_ogated + off);
        uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
        float gs0 = sigmoidf_fast(bf16_lo(gv) + gb0);
        float gs1 = sigmoidf_fast(bf16_hi(gv) + gb1);
        float o2 = acc_o[q][2] * inv_l_hi;
        float o3 = acc_o[q][3] * inv_l_hi;
        w2 = round_bf16(bf16_lo(dog) * gs0); w3 = round_bf16(bf16_hi(dog) * gs1);
        delta_hi += w2 * o2 + w3 * o3;
        dgo = pack_bf16x2(bf16_lo(dog) * round_bf16(o2 * gs0) * (1.0f - gs0),
                          bf16_hi(dog) * round_bf16(o3 * gs1) * (1.0f - gs1));
      }
      *reinterpret_cast<uint32_t*>(dG + off) = dgo;
    }
    const int kt = q >> 1;
    if ((q & 1) == 0) {
      dwa_frag[kt][0] = pack_bf16x2(w0, w1);
      dwa_frag[kt][1] = pack_bf16x2(w2, w3);
    } else {
      dwa_frag[kt][2] = pack_bf16x2(w0, w1);
      dwa_frag[kt][3] = pack_bf16x2(w2, w3);
    }
  }
  delta_lo += __shfl_xor_sync(0xffffffffu, delta_lo, 1);
  delta_lo += __shfl_xor_sync(0xffffffffu, delta_lo, 2);
  delta_hi += __shfl_xor_sync(0xffffffffu, delta_hi, 1);
  delta_hi += __shfl_xor_sync(0xffffffffu, delta_hi, 2);

  if (n_phys == 0 || all_log_masked) {
    const float pu = (all_log_masked) ? (1.0f / static_cast<float>(n_phys)) : 0.0f;
    for (int k0 = 0; k0 < L; k0 += 32) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kg0 = k0 + j * 8 + 2 * t;
        const int kg1 = kg0 + 1;
        const bool v0 = (kg0 < L), v1 = (kg1 < L);
        const float pv0 = (v0 && seq_ok(kg0, seq_mask)) ? pu : 0.0f;
        const float pv1 = (v1 && seq_ok(kg1, seq_mask)) ? pu : 0.0f;
        if (r_lo < L && v0) {
          store_pair_bf16(ds_lo_row, kg0, 0.0f, 0.0f, v1, ds_lo_al);
          store_pair_bf16(p_lo_row, kg0, lo_ok ? pv0 : 0.0f, lo_ok ? pv1 : 0.0f, v1, p_lo_al);
        }
        if (r_hi < L && v0) {
          store_pair_bf16(ds_hi_row, kg0, 0.0f, 0.0f, v1, ds_hi_al);
          store_pair_bf16(p_hi_row, kg0, hi_ok ? pv0 : 0.0f, hi_ok ? pv1 : 0.0f, v1, p_hi_al);
        }
      }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      if (r_lo < L) *reinterpret_cast<uint32_t*>(dQ + (s_row_base + r_lo) * kCm + hd_off + d0) = 0u;
      if (r_hi < L) *reinterpret_cast<uint32_t*>(dQ + (s_row_base + r_hi) * kCm + hd_off + d0) = 0u;
    }
    return;
  }

  // --- Pass 2: single pass writing P_s (BF16) + dS_s (BF16) & accumulating dQ = scale * dS @ K ---
  float acc_dq[4][4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) acc_dq[q][0] = acc_dq[q][1] = acc_dq[q][2] = acc_dq[q][3] = 0.0f;

  for (int k0 = 0; k0 < L; k0 += 32) {
    #pragma unroll
    for (int idx = tid; idx < 32 * 4; idx += 64) {
      const int r = idx >> 2;
      const int c8 = idx & 3;
      const int kj = k0 + r;
      const bool l_ok = (kj < L) && seq_ok(kj, seq_mask) && msa_ok(s, kj, L, msa_mask);
      const int64_t off = (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8;
      sK[swz<4>(r, c8)] = l_ok ? *reinterpret_cast<const uint4*>(K + off) : make_uint4(0u, 0u, 0u, 0u);
      sV[swz<4>(r, c8)] = (!singleton_live && l_ok) ? *reinterpret_cast<const uint4*>(V + off) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float acc_s[4][4], acc_dp[4][4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      acc_s[q][0] = acc_s[q][1] = acc_s[q][2] = acc_s[q][3] = 0.0f;
      acc_dp[q][0] = acc_dp[q][1] = acc_dp[q][2] = acc_dp[q][3] = 0.0f;
    }
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bk[4];
        ldmatrix_x4(bk, smem_u32(&sK[swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
        uint32_t bk0[2] = {bk[0], bk[1]}, bk1[2] = {bk[2], bk[3]};
        mma_m16n8k16_bf16(acc_s[np * 2 + 0], q_frag[kk], bk0, acc_s[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_s[np * 2 + 1], q_frag[kk], bk1, acc_s[np * 2 + 1]);
        if (!singleton_live) {
          uint32_t bv[4];
          ldmatrix_x4(bv, smem_u32(&sV[swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t bv0[2] = {bv[0], bv[1]}, bv1[2] = {bv[2], bv[3]};
          mma_m16n8k16_bf16(acc_dp[np * 2 + 0], dwa_frag[kk], bv0, acc_dp[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_dp[np * 2 + 1], dwa_frag[kk], bv1, acc_dp[np * 2 + 1]);
        }
      }
    }

    uint32_t ds_frag[2][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kg0 = k0 + j * 8 + 2 * t;
      const int kg1 = kg0 + 1;
      const bool v0 = (kg0 < L), v1 = (kg1 < L);
      const bool p0_ok = v0 && seq_ok(kg0, seq_mask);
      const bool p1_ok = v1 && seq_ok(kg1, seq_mask);
      const float mb0 = (p0_ok && msa_ok(s, kg0, L, msa_mask)) ? 0.0f : kMaskBias;
      const float mb1 = (p1_ok && msa_ok(s, kg1, L, msa_mask)) ? 0.0f : kMaskBias;
      float raw_l0 = acc_s[j][0] * kAttnScale + (lo_ok && p0_ok ? bf16_to_f32(__ldg(pb_lo + kg0)) : 0.0f) + mb0;
      float raw_l1 = acc_s[j][1] * kAttnScale + (lo_ok && p1_ok ? bf16_to_f32(__ldg(pb_lo + kg1)) : 0.0f) + mb1;
      float raw_h0 = acc_s[j][2] * kAttnScale + (hi_ok && p0_ok ? bf16_to_f32(__ldg(pb_hi + kg0)) : 0.0f) + mb0;
      float raw_h1 = acc_s[j][3] * kAttnScale + (hi_ok && p1_ok ? bf16_to_f32(__ldg(pb_hi + kg1)) : 0.0f) + mb1;
      // Match Pass 1 BF16-rounded expf(sc - m) / l exactly so delta and dS stay consistent (sum dS == 0).
      float p_l0 = (lo_ok && p0_ok && m_lo > -INFINITY) ? (round_bf16(expf(fminf(fmaxf(raw_l0, -kLogitClip), kLogitClip) - m_lo)) * inv_l_lo) : 0.0f;
      float p_l1 = (lo_ok && p1_ok && m_lo > -INFINITY) ? (round_bf16(expf(fminf(fmaxf(raw_l1, -kLogitClip), kLogitClip) - m_lo)) * inv_l_lo) : 0.0f;
      float p_h0 = (hi_ok && p0_ok && m_hi > -INFINITY) ? (round_bf16(expf(fminf(fmaxf(raw_h0, -kLogitClip), kLogitClip) - m_hi)) * inv_l_hi) : 0.0f;
      float p_h1 = (hi_ok && p1_ok && m_hi > -INFINITY) ? (round_bf16(expf(fminf(fmaxf(raw_h1, -kLogitClip), kLogitClip) - m_hi)) * inv_l_hi) : 0.0f;
      float ds_l0 = (!singleton_live && lo_ok && p0_ok && raw_l0 >= -kLogitClip && raw_l0 <= kLogitClip) ? (p_l0 * (acc_dp[j][0] - delta_lo)) : 0.0f;
      float ds_l1 = (!singleton_live && lo_ok && p1_ok && raw_l1 >= -kLogitClip && raw_l1 <= kLogitClip) ? (p_l1 * (acc_dp[j][1] - delta_lo)) : 0.0f;
      float ds_h0 = (!singleton_live && hi_ok && p0_ok && raw_h0 >= -kLogitClip && raw_h0 <= kLogitClip) ? (p_h0 * (acc_dp[j][2] - delta_hi)) : 0.0f;
      float ds_h1 = (!singleton_live && hi_ok && p1_ok && raw_h1 >= -kLogitClip && raw_h1 <= kLogitClip) ? (p_h1 * (acc_dp[j][3] - delta_hi)) : 0.0f;

      if (r_lo < L && v0) {
        store_pair_bf16(p_lo_row, kg0, p_l0, p_l1, v1, p_lo_al);
        store_pair_bf16(ds_lo_row, kg0, ds_l0, ds_l1, v1, ds_lo_al);
      }
      if (r_hi < L && v0) {
        store_pair_bf16(p_hi_row, kg0, p_h0, p_h1, v1, p_hi_al);
        store_pair_bf16(ds_hi_row, kg0, ds_h0, ds_h1, v1, ds_hi_al);
      }

      if (!singleton_live) {
        const int kt = j >> 1;
        if ((j & 1) == 0) {
          ds_frag[kt][0] = pack_bf16x2(ds_l0, ds_l1);
          ds_frag[kt][1] = pack_bf16x2(ds_h0, ds_h1);
        } else {
          ds_frag[kt][2] = pack_bf16x2(ds_l0, ds_l1);
          ds_frag[kt][3] = pack_bf16x2(ds_h0, ds_h1);
        }
      }
    }

    if (!singleton_live) {
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4_trans(bf, smem_u32(&sK[swz<4>(kt * 16 + lm_r, np * 2 + lm_c8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_dq[np * 2 + 0], ds_frag[kt], b0, acc_dq[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_dq[np * 2 + 1], ds_frag[kt], b1, acc_dq[np * 2 + 1]);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int d0 = q * 8 + 2 * t;
    if (r_lo < L) {
      *reinterpret_cast<uint32_t*>(dQ + (s_row_base + r_lo) * kCm + hd_off + d0) =
          (!singleton_live && lo_ok) ? pack_bf16x2(acc_dq[q][0] * kAttnScale, acc_dq[q][1] * kAttnScale) : 0u;
    }
    if (r_hi < L) {
      *reinterpret_cast<uint32_t*>(dQ + (s_row_base + r_hi) * kCm + hd_off + d0) =
          (!singleton_live && hi_ok) ? pack_bf16x2(acc_dq[q][2] * kAttnScale, acc_dq[q][3] * kAttnScale) : 0u;
    }
  }
}

__global__ void __launch_bounds__(64, 4) msa_row_attn_bwd_kv_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    const __nv_bfloat16* __restrict__ d_ogated,
    const __nv_bfloat16* __restrict__ dS_s,
    const __nv_bfloat16* __restrict__ P_s,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    const uint8_t* __restrict__ seq_mask,
    int S, int L) {
  __shared__ __nv_bfloat16 sDSt[32][40];
  __shared__ __nv_bfloat16 sPt[32][40];
  __shared__ uint4 sQ[32 * 4];
  __shared__ uint4 sDWA[32 * 4];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int sh = blockIdx.y;
  const int s = sh >> 3;
  const int h = sh & 7;
  const int j_blk = blockIdx.x * 32;
  const int j_row = j_blk + warp_id * 16;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t s_row_base = static_cast<int64_t>(s) * L;
  const int hd_off = h * kDh;
  const __nv_bfloat16* ds_sh = dS_s + static_cast<int64_t>(sh) * T;
  const __nv_bfloat16* p_sh = P_s + static_cast<int64_t>(sh) * T;

  float acc_dk[4][4], acc_dv[4][4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    acc_dk[q][0] = acc_dk[q][1] = acc_dk[q][2] = acc_dk[q][3] = 0.0f;
    acc_dv[q][0] = acc_dv[q][1] = acc_dv[q][2] = acc_dv[q][3] = 0.0f;
  }

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  for (int q0 = 0; q0 < L; q0 += 32) {
    #pragma unroll
    for (int idx = tid; idx < 32 * 32; idx += 64) {
      const int ql = idx >> 5;
      const int jl = idx & 31;
      const int qi = q0 + ql;
      const int kj = j_blk + jl;
      const bool ok = (qi < L) && (kj < L) && seq_ok(qi, seq_mask) && seq_ok(kj, seq_mask);
      sDSt[jl][ql] = ok ? __ldg(ds_sh + static_cast<int64_t>(qi) * L + kj) : f32_to_bf16(0.0f);
      sPt[jl][ql] = ok ? __ldg(p_sh + static_cast<int64_t>(qi) * L + kj) : f32_to_bf16(0.0f);
    }
    #pragma unroll
    for (int idx = tid; idx < 32 * 4; idx += 64) {
      const int ql = idx >> 2;
      const int c8 = idx & 3;
      const int qi = q0 + ql;
      const bool ok = (qi < L) && seq_ok(qi, seq_mask);
      if (!ok) {
        sQ[swz<4>(ql, c8)] = make_uint4(0u, 0u, 0u, 0u);
        sDWA[swz<4>(ql, c8)] = make_uint4(0u, 0u, 0u, 0u);
      } else {
        const int64_t off = (s_row_base + qi) * kCm + hd_off + c8 * 8;
        sQ[swz<4>(ql, c8)] = *reinterpret_cast<const uint4*>(Q + off);
        uint4 dog = *reinterpret_cast<const uint4*>(d_ogated + off);
        uint4 gv = *reinterpret_cast<const uint4*>(G + off);
        const float4 gb0 = *reinterpret_cast<const float4*>(gating_b + hd_off + c8 * 8);
        const float4 gb1 = *reinterpret_cast<const float4*>(gating_b + hd_off + c8 * 8 + 4);
        uint32_t w0 = pack_bf16x2(bf16_lo(dog.x) * sigmoidf_fast(bf16_lo(gv.x) + round_bf16(gb0.x)),
                                  bf16_hi(dog.x) * sigmoidf_fast(bf16_hi(gv.x) + round_bf16(gb0.y)));
        uint32_t w1 = pack_bf16x2(bf16_lo(dog.y) * sigmoidf_fast(bf16_lo(gv.y) + round_bf16(gb0.z)),
                                  bf16_hi(dog.y) * sigmoidf_fast(bf16_hi(gv.y) + round_bf16(gb0.w)));
        uint32_t w2 = pack_bf16x2(bf16_lo(dog.z) * sigmoidf_fast(bf16_lo(gv.z) + round_bf16(gb1.x)),
                                  bf16_hi(dog.z) * sigmoidf_fast(bf16_hi(gv.z) + round_bf16(gb1.y)));
        uint32_t w3 = pack_bf16x2(bf16_lo(dog.w) * sigmoidf_fast(bf16_lo(gv.w) + round_bf16(gb1.z)),
                                  bf16_hi(dog.w) * sigmoidf_fast(bf16_hi(gv.w) + round_bf16(gb1.w)));
        sDWA[swz<4>(ql, c8)] = make_uint4(w0, w1, w2, w3);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int r0 = warp_id * 16 + g;
      const int r1 = r0 + 8;
      const int c0 = kk * 16 + 2 * t;
      uint32_t af_ds[4] = {
          pack_bf16x2(bf16_to_f32(sDSt[r0][c0]), bf16_to_f32(sDSt[r0][c0 + 1])),
          pack_bf16x2(bf16_to_f32(sDSt[r1][c0]), bf16_to_f32(sDSt[r1][c0 + 1])),
          pack_bf16x2(bf16_to_f32(sDSt[r0][c0 + 8]), bf16_to_f32(sDSt[r0][c0 + 9])),
          pack_bf16x2(bf16_to_f32(sDSt[r1][c0 + 8]), bf16_to_f32(sDSt[r1][c0 + 9]))};
      uint32_t af_p[4] = {
          pack_bf16x2(bf16_to_f32(sPt[r0][c0]), bf16_to_f32(sPt[r0][c0 + 1])),
          pack_bf16x2(bf16_to_f32(sPt[r1][c0]), bf16_to_f32(sPt[r1][c0 + 1])),
          pack_bf16x2(bf16_to_f32(sPt[r0][c0 + 8]), bf16_to_f32(sPt[r0][c0 + 9])),
          pack_bf16x2(bf16_to_f32(sPt[r1][c0 + 8]), bf16_to_f32(sPt[r1][c0 + 9]))};
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bq[4], bd[4];
        ldmatrix_x4_trans(bq, smem_u32(&sQ[swz<4>(kk * 16 + lm_r, np * 2 + lm_c8)]));
        ldmatrix_x4_trans(bd, smem_u32(&sDWA[swz<4>(kk * 16 + lm_r, np * 2 + lm_c8)]));
        uint32_t bq0[2] = {bq[0], bq[1]}, bq1[2] = {bq[2], bq[3]};
        uint32_t bd0[2] = {bd[0], bd[1]}, bd1[2] = {bd[2], bd[3]};
        mma_m16n8k16_bf16(acc_dk[np * 2 + 0], af_ds, bq0, acc_dk[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_dk[np * 2 + 1], af_ds, bq1, acc_dk[np * 2 + 1]);
        mma_m16n8k16_bf16(acc_dv[np * 2 + 0], af_p, bd0, acc_dv[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_dv[np * 2 + 1], af_p, bd1, acc_dv[np * 2 + 1]);
      }
    }
    __syncthreads();
  }

  const int r_lo = j_row + g;
  const int r_hi = r_lo + 8;
  const bool lo_ok = (r_lo < L) && seq_ok(r_lo, seq_mask);
  const bool hi_ok = (r_hi < L) && seq_ok(r_hi, seq_mask);
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int d0 = q * 8 + 2 * t;
    if (r_lo < L) {
      const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
      *reinterpret_cast<uint32_t*>(dK + off) = lo_ok ? pack_bf16x2(acc_dk[q][0] * kAttnScale, acc_dk[q][1] * kAttnScale) : 0u;
      *reinterpret_cast<uint32_t*>(dV + off) = lo_ok ? pack_bf16x2(acc_dv[q][0], acc_dv[q][1]) : 0u;
    }
    if (r_hi < L) {
      const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
      *reinterpret_cast<uint32_t*>(dK + off) = hi_ok ? pack_bf16x2(acc_dk[q][2] * kAttnScale, acc_dk[q][3] * kAttnScale) : 0u;
      *reinterpret_cast<uint32_t*>(dV + off) = hi_ok ? pack_bf16x2(acc_dv[q][2], acc_dv[q][3]) : 0u;
    }
  }
}

// ============================================================================
// 3. MSAColumnAttention (Specialized N_msa==1, N_msa==2 exact 0.5, general <=8)
// ============================================================================

struct MsaColWeights {
  const float* ln_m_scale;
  const float* ln_m_offset;
  const __nv_bfloat16* w_q;
  const __nv_bfloat16* w_k;
  const __nv_bfloat16* w_v;
  const __nv_bfloat16* w_g;
  const float* gating_b;
  const __nv_bfloat16* w_o;
  const float* b_o;
};

__host__ inline MsaColWeights unpack_msa_col_weights(const void* slab, uint64_t off) {
  const uint8_t* p = static_cast<const uint8_t*>(slab) + off;
  MsaColWeights w{};
  w.ln_m_scale = reinterpret_cast<const float*>(p);
  w.ln_m_offset = w.ln_m_scale + kCm;
  w.w_q = reinterpret_cast<const __nv_bfloat16*>(p + 2048ULL);
  w.w_k = reinterpret_cast<const __nv_bfloat16*>(p + 133120ULL);
  w.w_v = reinterpret_cast<const __nv_bfloat16*>(p + 264192ULL);
  w.w_g = reinterpret_cast<const __nv_bfloat16*>(p + 395264ULL);
  w.gating_b = reinterpret_cast<const float*>(p + 526336ULL);
  w.w_o = reinterpret_cast<const __nv_bfloat16*>(p + 527360ULL);
  w.b_o = reinterpret_cast<const float*>(p + 658432ULL);
  return w;
}

__global__ void msacol1_gate_fwd_kernel(
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    __nv_bfloat16* __restrict__ O,
    const uint8_t* __restrict__ seq_mask,
    int L) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<int64_t>(L) * kCm) return;
  const int i = static_cast<int>(idx >> 8);
  const int c = static_cast<int>(idx & 255);
  if (!seq_ok(i, seq_mask)) { O[idx] = f32_to_bf16(0.0f); return; }
  float gv = sigmoidf_fast(bf16_to_f32(G[idx]) + round_bf16(__ldg(gating_b + c)));
  O[idx] = f32_to_bf16(bf16_to_f32(V[idx]) * gv);
}

__global__ void msacol1_gate_bwd_kernel(
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    const __nv_bfloat16* __restrict__ dO,
    __nv_bfloat16* __restrict__ dV,
    __nv_bfloat16* __restrict__ dG,
    const uint8_t* __restrict__ seq_mask,
    int L) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<int64_t>(L) * kCm) return;
  const int i = static_cast<int>(idx >> 8);
  const int c = static_cast<int>(idx & 255);
  if (!seq_ok(i, seq_mask)) { dV[idx] = f32_to_bf16(0.0f); dG[idx] = f32_to_bf16(0.0f); return; }
  float v = bf16_to_f32(V[idx]);
  float gv = sigmoidf_fast(bf16_to_f32(G[idx]) + round_bf16(__ldg(gating_b + c)));
  float d_o = bf16_to_f32(dO[idx]);
  dV[idx] = f32_to_bf16(d_o * gv);
  dG[idx] = f32_to_bf16(d_o * v * gv * (1.0f - gv));
}

// N_msa == 2 exact closed-form sigmoid collapse matching modules.py:995-1012 (incl. 0.5 all-masked!).
__global__ void msacol2_attn_gate_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    __nv_bfloat16* __restrict__ O,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L) {
  const int ih = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (ih >= L * kHeads) return;
  const int i = ih >> 3;
  const int h = ih & 7;
  const int d = threadIdx.x & 31;
  const int64_t o0 = static_cast<int64_t>(i) * kCm + h * kDh + d;
  const int64_t o1 = static_cast<int64_t>(L + i) * kCm + h * kDh + d;
  if (!seq_ok(i, seq_mask)) {
    O[o0] = f32_to_bf16(0.0f);
    O[o1] = f32_to_bf16(0.0f);
    return;
  }
  const bool m0 = msa_ok(0, i, L, msa_mask);
  const bool m1 = msa_ok(1, i, L, msa_mask);
  float k0 = bf16_to_f32(K[o0]), k1 = bf16_to_f32(K[o1]);
  float v0 = bf16_to_f32(V[o0]), v1 = bf16_to_f32(V[o1]);
  if (!m0 && !isfinite(k0)) k0 = 0.0f;
  if (!m1 && !isfinite(k1)) k1 = 0.0f;
  if (!m0 && !isfinite(v0)) v0 = 0.0f;
  if (!m1 && !isfinite(v1)) v1 = 0.0f;
  const float kdiff = k0 - k1;
  const bool both = m0 && m1;
  const bool xor_m = m0 ^ m1;
  const float sing = m0 ? v0 : v1;
  const float gb = round_bf16(__ldg(gating_b + h * kDh + d));

  #pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int64_t os = (s == 0) ? o0 : o1;
    const bool ms = (s == 0) ? m0 : m1;
    float qr = bf16_to_f32(Q[os]);
    if (!ms && !isfinite(qr)) qr = 0.0f;
    const float qs = qr * kAttnScale;
    const float d_raw = warp_sum(qs * kdiff);
    const float logit = fminf(fmaxf(d_raw, -kLogitClip), kLogitClip);
    const float p0 = both ? sigmoidf_fast(logit) : 0.5f;
    const float blend = round_bf16(p0 * v0 + (1.0f - p0) * v1);
    const float wa = xor_m ? sing : blend;
    float gr = bf16_to_f32(G[os]);
    if (!ms && !isfinite(gr)) gr = 0.0f;
    const float gv = sigmoidf_fast(gr + gb);
    O[os] = f32_to_bf16(wa * gv);
  }
}

__global__ void msacol2_attn_gate_bwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    const __nv_bfloat16* __restrict__ dO,
    __nv_bfloat16* __restrict__ dQ,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    __nv_bfloat16* __restrict__ dG,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L) {
  const int ih = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (ih >= L * kHeads) return;
  const int i = ih >> 3;
  const int h = ih & 7;
  const int d = threadIdx.x & 31;
  const int64_t o0 = static_cast<int64_t>(i) * kCm + h * kDh + d;
  const int64_t o1 = static_cast<int64_t>(L + i) * kCm + h * kDh + d;
  if (!seq_ok(i, seq_mask)) {
    dQ[o0] = dQ[o1] = dK[o0] = dK[o1] = dV[o0] = dV[o1] = dG[o0] = dG[o1] = f32_to_bf16(0.0f);
    return;
  }
  const bool m0 = msa_ok(0, i, L, msa_mask);
  const bool m1 = msa_ok(1, i, L, msa_mask);
  const bool both = m0 && m1;
  const bool xor_m = m0 ^ m1;
  float k0 = bf16_to_f32(K[o0]), k1 = bf16_to_f32(K[o1]);
  float v0 = bf16_to_f32(V[o0]), v1 = bf16_to_f32(V[o1]);
  if (!m0 && !isfinite(k0)) k0 = 0.0f;
  if (!m1 && !isfinite(k1)) k1 = 0.0f;
  if (!m0 && !isfinite(v0)) v0 = 0.0f;
  if (!m1 && !isfinite(v1)) v1 = 0.0f;
  const float kdiff = k0 - k1;
  const float sing = m0 ? v0 : v1;
  const float gb = round_bf16(__ldg(gating_b + h * kDh + d));

  float dk0 = 0.0f, dv0 = 0.0f, dv1 = 0.0f;
  #pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int64_t os = (s == 0) ? o0 : o1;
    const bool ms = (s == 0) ? m0 : m1;
    float q_unscaled = bf16_to_f32(Q[os]);
    if (!ms && !isfinite(q_unscaled)) q_unscaled = 0.0f;
    const float qs = q_unscaled * kAttnScale;
    const float d_raw = warp_sum(qs * kdiff);
    const bool unclipped = (d_raw >= -kLogitClip && d_raw <= kLogitClip);
    const float logit = fminf(fmaxf(d_raw, -kLogitClip), kLogitClip);
    const float p0 = both ? sigmoidf_fast(logit) : 0.5f;
    const float blend = round_bf16(p0 * v0 + (1.0f - p0) * v1);
    const float wa = xor_m ? sing : blend;
    float gr = bf16_to_f32(G[os]);
    if (!ms && !isfinite(gr)) gr = 0.0f;
    const float gv = sigmoidf_fast(gr + gb);
    float d_o = bf16_to_f32(dO[os]);
    if (!ms && !isfinite(d_o)) d_o = 0.0f;
    const float d_wa = d_o * gv;
    dG[os] = f32_to_bf16(d_o * wa * gv * (1.0f - gv));

    if (xor_m) {
      if (m0) dv0 += d_wa; else dv1 += d_wa;
      dQ[os] = f32_to_bf16(0.0f);
    } else {
      dv0 += p0 * d_wa;
      dv1 += (1.0f - p0) * d_wa;
      if (both && unclipped) {
        const float dp0 = warp_sum(d_wa * (v0 - v1));
        const float dlog = dp0 * p0 * (1.0f - p0);
        dQ[os] = f32_to_bf16(dlog * kAttnScale * kdiff);
        dk0 += dlog * qs;
      } else {
        dQ[os] = f32_to_bf16(0.0f);
      }
    }
  }
  dK[o0] = f32_to_bf16(dk0);
  dK[o1] = f32_to_bf16(-dk0);
  dV[o0] = f32_to_bf16(dv0);
  dV[o1] = f32_to_bf16(dv1);
}

// General shallow MSAColumnAttention (3 <= N_msa <= 8, 1 warp per (i, h), D=32!).
// Unrolled static S<=8 bounds -> 0 B stack frame, handles all-logically-masked
// (exact uniform 1/S, dS=0), singleton live (dS=0), and masked nonfinite inputs!
__global__ void msacol_gen_attn_gate_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    __nv_bfloat16* __restrict__ O,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L) {
  const int ih = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (ih >= L * kHeads) return;
  const int i = ih >> 3;
  const int h = ih & 7;
  const int d = threadIdx.x & 31;
  if (!seq_ok(i, seq_mask)) {
    for (int s = 0; s < S; ++s) O[(s * L + i) * kCm + h * kDh + d] = f32_to_bf16(0.0f);
    return;
  }
  const float gb = round_bf16(__ldg(gating_b + h * kDh + d));
  float ks[kMaxShallowMsa], vs[kMaxShallowMsa];
  bool ms[kMaxShallowMsa];
  int n_live = 0;
  #pragma unroll
  for (int t = 0; t < kMaxShallowMsa; ++t) {
    if (t < S) {
      const int64_t off = (static_cast<int64_t>(t) * L + i) * kCm + h * kDh + d;
      float kv = bf16_to_f32(K[off]);
      float vv = bf16_to_f32(V[off]);
      bool mt = msa_ok(t, i, L, msa_mask);
      ks[t] = (!mt && !isfinite(kv)) ? 0.0f : kv;
      vs[t] = (!mt && !isfinite(vv)) ? 0.0f : vv;
      ms[t] = mt;
      n_live += mt ? 1 : 0;
    } else {
      ks[t] = 0.0f; vs[t] = 0.0f; ms[t] = false;
    }
  }
  const bool all_masked = (n_live == 0);
  const float inv_s = 1.0f / static_cast<float>(S);
  for (int s = 0; s < S; ++s) {
    const int64_t os = (static_cast<int64_t>(s) * L + i) * kCm + h * kDh + d;
    float wa = 0.0f;
    if (all_masked) {
      #pragma unroll
      for (int t = 0; t < kMaxShallowMsa; ++t) {
        if (t < S) wa += vs[t];
      }
      wa *= inv_s;
    } else {
      float qv = bf16_to_f32(Q[os]);
      if (!msa_ok(s, i, L, msa_mask) && !isfinite(qv)) qv = 0.0f;
      const float qs = qv * kAttnScale;
      float logits[kMaxShallowMsa];
      float mx = -INFINITY;
      #pragma unroll
      for (int t = 0; t < kMaxShallowMsa; ++t) {
        if (t < S) {
          float dot = warp_sum(qs * ks[t]);
          float lg = fminf(fmaxf(dot + (ms[t] ? 0.0f : kMaskBias), -kLogitClip), kLogitClip);
          logits[t] = lg;
          mx = fmaxf(mx, lg);
        } else {
          logits[t] = -INFINITY;
        }
      }
      float ls = 0.0f;
      #pragma unroll
      for (int t = 0; t < kMaxShallowMsa; ++t) {
        if (t < S) {
          float p = __expf(logits[t] - mx);
          ls += p;
          wa += p * vs[t];
        }
      }
      wa *= (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    }
    float gv_raw = bf16_to_f32(G[os]);
    if (!msa_ok(s, i, L, msa_mask) && !isfinite(gv_raw)) gv_raw = 0.0f;
    float gv = sigmoidf_fast(gv_raw + gb);
    O[os] = f32_to_bf16(wa * gv);
  }
}

__global__ void msacol_gen_attn_gate_bwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    const __nv_bfloat16* __restrict__ dO,
    __nv_bfloat16* __restrict__ dQ,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    __nv_bfloat16* __restrict__ dG,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L) {
  const int ih = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (ih >= L * kHeads) return;
  const int i = ih >> 3;
  const int h = ih & 7;
  const int d = threadIdx.x & 31;
  if (!seq_ok(i, seq_mask)) {
    for (int s = 0; s < S; ++s) {
      const int64_t os = (static_cast<int64_t>(s) * L + i) * kCm + h * kDh + d;
      dQ[os] = dK[os] = dV[os] = dG[os] = f32_to_bf16(0.0f);
    }
    return;
  }
  const float gb = round_bf16(__ldg(gating_b + h * kDh + d));
  float ks[kMaxShallowMsa], vs[kMaxShallowMsa];
  float dks[kMaxShallowMsa], dvs[kMaxShallowMsa];
  bool ms[kMaxShallowMsa];
  int n_live = 0;
  #pragma unroll
  for (int t = 0; t < kMaxShallowMsa; ++t) {
    dks[t] = 0.0f; dvs[t] = 0.0f;
    if (t < S) {
      const int64_t off = (static_cast<int64_t>(t) * L + i) * kCm + h * kDh + d;
      float kv = bf16_to_f32(K[off]);
      float vv = bf16_to_f32(V[off]);
      bool mt = msa_ok(t, i, L, msa_mask);
      ks[t] = (!mt && !isfinite(kv)) ? 0.0f : kv;
      vs[t] = (!mt && !isfinite(vv)) ? 0.0f : vv;
      ms[t] = mt;
      n_live += mt ? 1 : 0;
    } else {
      ks[t] = 0.0f; vs[t] = 0.0f; ms[t] = false;
    }
  }
  const bool all_masked = (n_live == 0);
  const bool singleton = (n_live == 1);
  const float inv_s = 1.0f / static_cast<float>(S);
  for (int s = 0; s < S; ++s) {
    const int64_t os = (static_cast<int64_t>(s) * L + i) * kCm + h * kDh + d;
    float qv = bf16_to_f32(Q[os]);
    if (!msa_ok(s, i, L, msa_mask) && !isfinite(qv)) qv = 0.0f;
    const float qs = qv * kAttnScale;
    float gv_raw = bf16_to_f32(G[os]);
    if (!msa_ok(s, i, L, msa_mask) && !isfinite(gv_raw)) gv_raw = 0.0f;
    const float gv = sigmoidf_fast(gv_raw + gb);
    float d_o = bf16_to_f32(dO[os]);
    if (!isfinite(d_o)) d_o = 0.0f;
    const float d_wa = d_o * gv;

    float ps[kMaxShallowMsa];
    bool unclip[kMaxShallowMsa];
    float wa = 0.0f;
    if (all_masked) {
      #pragma unroll
      for (int t = 0; t < kMaxShallowMsa; ++t) {
        ps[t] = (t < S) ? inv_s : 0.0f;
        unclip[t] = false;
        if (t < S) wa += inv_s * vs[t];
      }
    } else {
      float logits[kMaxShallowMsa];
      float mx = -INFINITY;
      #pragma unroll
      for (int t = 0; t < kMaxShallowMsa; ++t) {
        if (t < S) {
          float raw = warp_sum(qs * ks[t]) + (ms[t] ? 0.0f : kMaskBias);
          unclip[t] = (!singleton) && (raw >= -kLogitClip && raw <= kLogitClip);
          float lg = fminf(fmaxf(raw, -kLogitClip), kLogitClip);
          logits[t] = lg;
          mx = fmaxf(mx, lg);
        } else {
          logits[t] = -INFINITY;
          unclip[t] = false;
        }
      }
      float ls = 0.0f;
      #pragma unroll
      for (int t = 0; t < kMaxShallowMsa; ++t) {
        ps[t] = (t < S) ? __expf(logits[t] - mx) : 0.0f;
        ls += ps[t];
      }
      const float inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
      #pragma unroll
      for (int t = 0; t < kMaxShallowMsa; ++t) {
        ps[t] *= inv_l;
        wa += ps[t] * vs[t];
      }
    }

    dG[os] = f32_to_bf16(d_o * wa * gv * (1.0f - gv));
    float delta = warp_sum(d_wa * wa);
    float dq = 0.0f;
    #pragma unroll
    for (int t = 0; t < kMaxShallowMsa; ++t) {
      if (t < S) {
        float dp = warp_sum(d_wa * vs[t]);
        float ds = unclip[t] ? (ps[t] * (dp - delta)) : 0.0f;
        dq += ds * ks[t] * kAttnScale;
        dks[t] += ds * qs;
        dvs[t] += ps[t] * d_wa;
      }
    }
    dQ[os] = f32_to_bf16(dq);
  }
  #pragma unroll
  for (int t = 0; t < kMaxShallowMsa; ++t) {
    if (t < S) {
      const int64_t off = (static_cast<int64_t>(t) * L + i) * kCm + h * kDh + d;
      dK[off] = f32_to_bf16(dks[t]);
      dV[off] = f32_to_bf16(dvs[t]);
    }
  }
}

// Residual add + BF16-rounded bias + seq_mask epilogue for MSACol / MSATrans.
template <bool GUARD_NONFINITE_MASKED>
__global__ void msa_add_bias_res_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    const __nv_bfloat16* __restrict__ proj,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ m_out,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int S, int L, bool add_res) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<int64_t>(S) * L * kCm) return;
  const int c = static_cast<int>(idx & 255);
  const int row = static_cast<int>(idx >> 8);
  const int s = row / L;
  const int i = row - s * L;
  if (!seq_ok(i, seq_mask)) { m_out[idx] = f32_to_bf16(0.0f); return; }
  float y = round_bf16(bf16_to_f32(proj[idx]) + round_bf16(__ldg(bias + c)));
  if (add_res) {
    float r = bf16_to_f32(m_in[idx]);
    if constexpr (GUARD_NONFINITE_MASKED) {
      if (!msa_ok(s, i, L, msa_mask) && !isfinite(r)) r = 0.0f;
    }
    y = r + y;
  }
  m_out[idx] = f32_to_bf16(y);
}

// ============================================================================
// 4. cuBLAS-Accelerated 1-bit-Mask MSATransition (256 -> 1024 -> 256)
// ============================================================================

struct MsaTransWeights {
  const float* ln_scale;
  const float* ln_offset;
  const __nv_bfloat16* w1;  // [256, 1024]
  const float* b1;          // [1024]
  const __nv_bfloat16* w2;  // [1024, 256]
  const float* b2;          // [256]
};

__host__ inline MsaTransWeights unpack_msa_trans_weights(const void* slab, uint64_t off) {
  const uint8_t* p = static_cast<const uint8_t*>(slab) + off;
  MsaTransWeights w{};
  w.ln_scale = reinterpret_cast<const float*>(p);
  w.ln_offset = w.ln_scale + kCm;
  w.w1 = reinterpret_cast<const __nv_bfloat16*>(p + 2048ULL);
  w.b1 = reinterpret_cast<const float*>(p + 526336ULL);
  w.w2 = reinterpret_cast<const __nv_bfloat16*>(p + 530432ULL);
  w.b2 = reinterpret_cast<const float*>(p + 1054720ULL);
  return w;
}

// 1 warp handles 1 uint32 word (32 cols) of one MSA row: BF16-rounds b1, applies
// ReLU, emits exact LSB-first 1-bit mask [rows, 32] (skipped when SAVE_MASK=false).
template <bool SAVE_MASK>
__global__ void msa_trans_relu_1bit_fwd_kernel(
    __nv_bfloat16* __restrict__ h_buf,      // [rows, 1024] in-place!
    const float* __restrict__ b1,           // [1024]
    uint32_t* __restrict__ relu_mask_u32,   // [rows, 32] or nullptr
    const uint8_t* __restrict__ seq_mask,
    int rows, int L) {
  const int64_t word_idx = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int64_t total_words = static_cast<int64_t>(rows) * kMsaMaskWords;
  if (word_idx >= total_words) return;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(word_idx >> 5);
  const int w_col = static_cast<int>(word_idx & 31);
  const int col = w_col * 32 + lane;
  const bool ok = seq_ok(row % L, seq_mask);
  const int64_t off = static_cast<int64_t>(row) * kMsaH + col;
  float v = 0.0f;
  bool active = false;
  if (ok) {
    const float bv = round_bf16(__ldg(b1 + col));
    v = round_bf16(bf16_to_f32(h_buf[off]) + bv);
    active = (v > 0.0f);
  }
  h_buf[off] = f32_to_bf16(active ? v : 0.0f);
  if constexpr (SAVE_MASK) {
    uint32_t m = __ballot_sync(0xffffffffu, active);
    if (lane == 0) relu_mask_u32[word_idx] = ok ? m : 0u;
  }
}

__global__ void msa_trans_mask_bwd_kernel(
    __nv_bfloat16* __restrict__ dh_buf,     // [rows, 1024] in-place!
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask,
    int rows, int L) {
  const int64_t word_idx = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int64_t total_words = static_cast<int64_t>(rows) * kMsaMaskWords;
  if (word_idx >= total_words) return;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(word_idx >> 5);
  const int w_col = static_cast<int>(word_idx & 31);
  const bool ok = seq_ok(row % L, seq_mask);
  const uint32_t m = ok ? __ldg(relu_mask_u32 + word_idx) : 0u;
  const int64_t off = static_cast<int64_t>(row) * kMsaH + w_col * 32 + lane;
  if (((m >> lane) & 1u) == 0u) dh_buf[off] = f32_to_bf16(0.0f);
}

#include "msa_opm_fast.cuh"

// ============================================================================
// W7-A4: S=2 Exact Algebraic MSA+OPM Collapse, OPM->MR Bias Epilogue &
//        Dual-Read OPM Backward (zero extra TC2_EXPORTs, zero atomics on MC/MT)
// ============================================================================

inline int w7_a4_opm_z_tiles_per_cta() noexcept {
  static const int v = []() {
    const char* s = getenv("TC2_W7_A4_OPM_TILES");
    if (s != nullptr) {
      int k = atoi(s);
      if (k >= 1 && k <= 64) return k;
    }
    return 4;  // default: 4 x 32 = 128 i-rows/CTA (2 CTAs/j @ L=200 -> 3.5x fewer T_flat loads!)
  }();
  return v;
}

__device__ __forceinline__ void opm_red_v2_f32(float* p, float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
               :: "l"(p), "f"(v0), "f"(v1) : "memory");
#else
  atomicAdd(p, v0);
  atomicAdd(p + 1, v1);
#endif
}

// High-parallelism S=2 OPM LN + L/R projection: grid (ceil(L/8), 4) = 100 CTAs @ L=200!
// Splits K=256 across 4 warps (no __syncthreads() in K loop, 16 KiB static SMEM).
__global__ void __launch_bounds__(128, 4) opm_ln_lr_fwd_s2_fast_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    __nv_bfloat16* __restrict__ l_out,
    __nv_bfloat16* __restrict__ r_out,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w_l,
    const __nv_bfloat16* __restrict__ w_r,
    const float* __restrict__ b_l,
    const float* __restrict__ b_r,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L, float eps) {
  __shared__ uint4 sXn[16 * 32];      // [16, 256] bf16 = 8 KiB (reused as sRed[4][16][16] = 4 KiB)
  __shared__ uint4 sW[2][4][32 * 2];  // 2 stages x 4 warps x [32, 16] bf16 = 8 KiB (16 KiB total)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int i0 = blockIdx.x * 8;
  const int out_idx = blockIdx.y;  // 0: L[0:16], 1: L[16:32], 2: R[0:16], 3: R[16:32]
  const bool is_r = (out_idx >= 2);
  const int n0 = (out_idx & 1) * 16;

  // 1. Exact LN(m_in) for [S=2, i0:i0+8, 256] -> panel-swizzled sXn!
  for (int rl = warp; rl < 16; rl += 4) {
    const int s = rl >> 3;
    const int ig = i0 + (rl & 7);
    const bool ok = (ig < L) && seq_ok(ig, seq_mask) && msa_ok(s, ig, L, msa_mask);
    uint32_t out[4] = {0u, 0u, 0u, 0u};
    if (ok) {
      const uint4 xv = *reinterpret_cast<const uint4*>(
          m_in + (static_cast<int64_t>(s) * L + ig) * kCm + lane * 8);
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      float vals[8];
      float sum = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        vals[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
        sum += vals[e];
      }
      const float mean = warp_sum(sum) * (1.0f / 256.0f);
      float var = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
      const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = lane * 8 + q * 2;
        out[q] = pack_bf16x2(
            vals[q * 2 + 0] * rstd * __ldg(ln_scale + c) + __ldg(ln_offset + c),
            vals[q * 2 + 1] * rstd * __ldg(ln_scale + c + 1) + __ldg(ln_offset + c + 1));
      }
    }
    sXn[(lane >> 3) * (16 * 8) + swz<8>(rl, lane & 7)] = make_uint4(out[0], out[1], out[2], out[3]);
  }
  __syncthreads();

  // 2. 4-way split-K across K=256 (64 per warp = 2 stages of BK=32, 2-stage cp.async!).
  const __nv_bfloat16* w_ptr = is_r ? w_r : w_l;
  const int k_warp = warp * 64;
  auto issue_w = [&](int buf, int k0) {
    #pragma unroll
    for (int idx = lane; idx < 32 * 2; idx += 32) {
      const int kr = idx >> 1;
      const int c8 = idx & 1;
      cp_async_16b_z(smem_u32(&sW[buf][warp][kr * 2 + c8]),
                     w_ptr + static_cast<int64_t>(k0 + kr) * kCo + n0 + c8 * 8, true);
    }
    cp_async_commit();
  };

  float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  issue_w(0, k_warp);
  issue_w(1, k_warp + 32);
  #pragma unroll
  for (int st = 0; st < 2; ++st) {
    if (st == 0) cp_async_wait<1>(); else cp_async_wait<0>();
    __syncwarp();
    const int panel = k_warp >> 6;
    const int kc_base = st * 4;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4], bf[4];
      ldmatrix_x4(af, smem_u32(&sXn[panel * (16 * 8) + swz<8>(lm_r, kc_base + kk * 2 + lm_c8)]));
      ldmatrix_x4_trans(bf, smem_u32(&sW[st][warp][(kk * 16 + lm_r) * 2 + lm_c8]));
      uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
      mma_m16n8k16_bf16(acc[0], af, b0, acc[0]);
      mma_m16n8k16_bf16(acc[1], af, b1, acc[1]);
    }
  }
  __syncthreads();

  float (*sRed)[16][16] = reinterpret_cast<float (*)[16][16]>(sXn);
  #pragma unroll
  for (int np = 0; np < 2; ++np) {
    const int cl = np * 8 + 2 * t;
    sRed[warp][g][cl] = acc[np][0];     sRed[warp][g][cl + 1] = acc[np][1];
    sRed[warp][g + 8][cl] = acc[np][2]; sRed[warp][g + 8][cl + 1] = acc[np][3];
  }
  __syncthreads();

  if (warp == 0) {
    const float* b_ptr = is_r ? b_r : b_l;
    __nv_bfloat16* dst = is_r ? r_out : l_out;
    const int s0 = g >> 3, ig0 = i0 + (g & 7);
    const int s1 = (g + 8) >> 3, ig1 = i0 + ((g + 8) & 7);
    const bool ok0 = (ig0 < L) && seq_ok(ig0, seq_mask) && msa_ok(s0, ig0, L, msa_mask);
    const bool ok1 = (ig1 < L) && seq_ok(ig1, seq_mask) && msa_ok(s1, ig1, L, msa_mask);
    #pragma unroll
    for (int np = 0; np < 2; ++np) {
      const int cl = np * 8 + 2 * t;
      const int col = n0 + cl;
      const float bv0 = round_bf16(__ldg(b_ptr + col));
      const float bv1 = round_bf16(__ldg(b_ptr + col + 1));
      const float v00 = (sRed[0][g][cl] + sRed[1][g][cl]) + (sRed[2][g][cl] + sRed[3][g][cl]);
      const float v01 = (sRed[0][g][cl + 1] + sRed[1][g][cl + 1]) + (sRed[2][g][cl + 1] + sRed[3][g][cl + 1]);
      const float v10 = (sRed[0][g + 8][cl] + sRed[1][g + 8][cl]) + (sRed[2][g + 8][cl] + sRed[3][g + 8][cl]);
      const float v11 = (sRed[0][g + 8][cl + 1] + sRed[1][g + 8][cl + 1]) + (sRed[2][g + 8][cl + 1] + sRed[3][g + 8][cl + 1]);
      if (ig0 < L) {
        *reinterpret_cast<uint32_t*>(dst + (static_cast<int64_t>(s0) * L + ig0) * kCo + col) =
            ok0 ? pack_bf16x2(round_bf16(v00) + bv0, round_bf16(v01) + bv1) : 0u;
      }
      if (ig1 < L) {
        *reinterpret_cast<uint32_t*>(dst + (static_cast<int64_t>(s1) * L + ig1) * kCo + col) =
            ok1 ? pack_bf16x2(round_bf16(v10) + bv0, round_bf16(v11) + bv1) : 0u;
      }
    }
  }
}

// Persistent-j S=2 OPM z-consumer with optional fused MR pair-bias epilogue!
// Loads T_flat[2, j, 32, 128] (16 KiB) ONCE into SMEM across `tiles_per_cta` i-tiles
// (cutting T_flat L2 reads by 3.5x-7x!). When EMIT_PB=true, computes exact BF16
// LN(z1) @ mr_w_feat2d -> mr_pb_out[8, L, L] straight from SMEM (ZERO z1 re-read!).
template <bool ADD_RES, bool EMIT_PB>
__global__ void __launch_bounds__(128, 3) opm_factor_z_fwd_s2_kernel(
    const __nv_bfloat16* __restrict__ L_proj,    // [2, L, 32]
    const __nv_bfloat16* __restrict__ T_flat,    // [2, L, 32, 128]
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    const float* __restrict__ b_out,
    const float* __restrict__ opm_inv_norm,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L, bool use_inv_norm, int tiles_per_cta,
    const float* __restrict__ mr_ln_z_scale,
    const float* __restrict__ mr_ln_z_offset,
    const __nv_bfloat16* __restrict__ mr_w_feat2d,
    __nv_bfloat16* __restrict__ mr_pb_out,
    float mr_eps) {
  __shared__ uint4 sT[2][32 * 16];             // 16 KiB (resident across all i-tiles!)
  __shared__ uint4 sA[2][32 * 4];              // 4 KiB (reused as sPB[8][32] when EMIT_PB)
  __shared__ uint4 sOut[32 * 16];              // 8 KiB (z1 -> in-place swizzled LN(z1))
  __shared__ uint4 sWt[EMIT_PB ? (8 * 16) : 1]; // 2 KiB when EMIT_PB (total 28 or 30 KiB)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int wy = warp_id >> 1;
  const int wx = warp_id & 1;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = lane & 7;
  const int bt_k8 = (lane >> 3) & 1;
  const int hw = lane >> 4;
  const int c8 = lane & 15;
  const uint32_t hw_mask = hw ? 0xffff0000u : 0x0000ffffu;

  const int j = blockIdx.y;
  if (j >= L) return;
  const int n_itiles = (L + 31) / 32;
  const int it_start = blockIdx.x * tiles_per_cta;
  const int it_end = min(n_itiles, it_start + tiles_per_cta);
  if (it_start >= it_end) return;

  const int64_t T_len = static_cast<int64_t>(L) * L;
  const bool j_ok = seq_ok(j, seq_mask);
  if (!j_ok) {
    const int r_b = tid >> 4;
    const int f8 = tid & 15;
    const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
    for (int it = it_start; it < it_end; ++it) {
      const int i0 = it * 32;
      #pragma unroll
      for (int rr = r_b; rr < 32; rr += 8) {
        const int ig = i0 + rr;
        if (ig < L) {
          *reinterpret_cast<uint4*>(z_out + (static_cast<int64_t>(ig) * L + j) * kCz + f8 * 8) = z0;
        }
      }
      if constexpr (EMIT_PB) {
        #pragma unroll
        for (int hh = warp_id; hh < kHeads; hh += 4) {
          const int ig = i0 + lane;
          if (ig < L) {
            mr_pb_out[static_cast<int64_t>(hh) * T_len + static_cast<int64_t>(ig) * L + j] =
                f32_to_bf16(0.0f);
          }
        }
      }
    }
    return;
  }

  // Load T_flat[s=0..1, j, 32, 128] ONCE!
  const bool m0_j = msa_ok(0, j, L, msa_mask);
  const bool m1_j = msa_ok(1, j, L, msa_mask);
  #pragma unroll
  for (int s = 0; s < 2; ++s) {
    const bool b_s_ok = (s == 0) ? m0_j : m1_j;
    const __nv_bfloat16* t_sj = T_flat + (static_cast<int64_t>(s) * L + j) * (kCo * kCz);
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int br = idx >> 4;
      const int bc8 = idx & 15;
      cp_async_16b_z(smem_u32(&sT[s][swz<16>(br, bc8)]),
                     reinterpret_cast<const uint4*>(t_sj + br * kCz) + bc8, b_s_ok);
    }
  }
  if constexpr (EMIT_PB) {
    uint16_t* sWt_u16 = reinterpret_cast<uint16_t*>(sWt);
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(mr_w_feat2d) + tid);
    const uint32_t wp[4] = {wv.x, wv.y, wv.z, wv.w};
    const int c_off = tid & 7;
    const int c_blk = tid >> 3;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      sWt_u16[swz<16>(p * 2 + 0, c_blk) * 8 + c_off] = static_cast<uint16_t>(wp[p] & 0xffffu);
      sWt_u16[swz<16>(p * 2 + 1, c_blk) * 8 + c_off] = static_cast<uint16_t>(wp[p] >> 16);
    }
  }
  float4 sc0, sc1, of0, of1;
  if constexpr (EMIT_PB) {
    sc0 = __ldg(reinterpret_cast<const float4*>(mr_ln_z_scale) + c8 * 2 + 0);
    sc1 = __ldg(reinterpret_cast<const float4*>(mr_ln_z_scale) + c8 * 2 + 1);
    of0 = __ldg(reinterpret_cast<const float4*>(mr_ln_z_offset) + c8 * 2 + 0);
    of1 = __ldg(reinterpret_cast<const float4*>(mr_ln_z_offset) + c8 * 2 + 1);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  for (int it = it_start; it < it_end; ++it) {
    const int i0 = it * 32;
    {
      const int ar = tid >> 2;
      const int ac8 = tid & 3;
      const int i_g = i0 + ar;
      const bool i_live = (i_g < L) && seq_ok(i_g, seq_mask);
      const bool a0_ok = i_live && msa_ok(0, i_g, L, msa_mask);
      const bool a1_ok = i_live && msa_ok(1, i_g, L, msa_mask);
      cp_async_16b_z(
          smem_u32(&sA[0][swz<4>(ar, ac8)]),
          reinterpret_cast<const uint4*>(L_proj + static_cast<int64_t>(a0_ok ? i_g : 0) * kCo) + ac8, a0_ok);
      cp_async_16b_z(
          smem_u32(&sA[1][swz<4>(ar, ac8)]),
          reinterpret_cast<const uint4*>(L_proj + (static_cast<int64_t>(L) + (a1_ok ? i_g : 0)) * kCo) + ac8, a1_ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float acc[8][4];
    #pragma unroll
    for (int q = 0; q < 8; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.0f;
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4];
        ldmatrix_x4(af, smem_u32(&sA[s][swz<4>(wy * 16 + lm_r, kk * 2 + lm_c8)]));
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf[4];
          ldmatrix_x4_trans(bf, smem_u32(&sT[s][swz<16>(kk * 16 + lm_r, wx * 8 + np * 2 + lm_c8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc[np * 2 + 0], af, b0, acc[np * 2 + 0]);
          mma_m16n8k16_bf16(acc[np * 2 + 1], af, b1, acc[np * 2 + 1]);
        }
      }
    }

    const int i_lo_loc = wy * 16 + g;
    const int i_hi_loc = i_lo_loc + 8;
    const int i_lo = i0 + i_lo_loc;
    const int i_hi = i0 + i_hi_loc;
    auto compute_inv = [&](int i_idx) -> float {
      if (use_inv_norm) return __ldg(opm_inv_norm + static_cast<int64_t>(i_idx) * L + j);
      float norm = 0.0f;
      if (m0_j && msa_ok(0, i_idx, L, msa_mask)) norm += 1.0f;
      if (m1_j && msa_ok(1, i_idx, L, msa_mask)) norm += 1.0f;
      return 1.0f / (kOpmEps + norm);
    };
    const bool lo_live = (i_lo < L) && seq_ok(i_lo, seq_mask);
    const bool hi_live = (i_hi < L) && seq_ok(i_hi, seq_mask);
    const float inv_lo = lo_live ? compute_inv(i_lo) : 0.0f;
    const float inv_hi = hi_live ? compute_inv(i_hi) : 0.0f;

    uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(sOut);
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int f = wx * 64 + q * 8 + 2 * t;
      const float bv0 = round_bf16(__ldg(b_out + f));
      const float bv1 = round_bf16(__ldg(b_out + f + 1));
      sOut_u32[i_lo_loc * 64 + (f >> 1)] = lo_live
          ? pack_bf16x2(round_bf16((acc[q][0] + bv0) * inv_lo),
                        round_bf16((acc[q][1] + bv1) * inv_lo)) : 0u;
      sOut_u32[i_hi_loc * 64 + (f >> 1)] = hi_live
          ? pack_bf16x2(round_bf16((acc[q][2] + bv0) * inv_hi),
                        round_bf16((acc[q][3] + bv1) * inv_hi)) : 0u;
    }
    __syncthreads();

    // Epilogue: ADD_RES z_in -> store z_out (L2-hot for TM_out!) + optional in-place LN(z1) -> swz<16>!
    #pragma unroll
    for (int rr_it = 0; rr_it < 4; ++rr_it) {
      const int rl = warp_id * 8 + rr_it * 2 + hw;
      const int ig = i0 + rl;
      const bool ok = (ig < L) && seq_ok(ig, seq_mask);
      uint4 ov = ok ? sOut[rl * 16 + c8] : make_uint4(0u, 0u, 0u, 0u);
      if (ig < L) {
        const int64_t off = (static_cast<int64_t>(ig) * L + j) * kCz + c8 * 8;
        if (ok) {
          if constexpr (ADD_RES) {
            const uint4 zv = ld_cs_u4(z_in + off);
            ov = make_uint4(
                pack_bf16x2(bf16_lo(zv.x) + bf16_lo(ov.x), bf16_hi(zv.x) + bf16_hi(ov.x)),
                pack_bf16x2(bf16_lo(zv.y) + bf16_lo(ov.y), bf16_hi(zv.y) + bf16_hi(ov.y)),
                pack_bf16x2(bf16_lo(zv.z) + bf16_lo(ov.z), bf16_hi(zv.z) + bf16_hi(ov.z)),
                pack_bf16x2(bf16_lo(zv.w) + bf16_lo(ov.w), bf16_hi(zv.w) + bf16_hi(ov.w)));
          }
          *reinterpret_cast<uint4*>(z_out + off) = ov;
        } else {
          *reinterpret_cast<uint4*>(z_out + off) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if constexpr (EMIT_PB) {
        __syncwarp(hw_mask);
        if (!ok) {
          sOut[swz<16>(rl, c8)] = make_uint4(0u, 0u, 0u, 0u);
        } else {
          float v[8] = {bf16_lo(ov.x), bf16_hi(ov.x), bf16_lo(ov.y), bf16_hi(ov.y),
                        bf16_lo(ov.z), bf16_hi(ov.z), bf16_lo(ov.w), bf16_hi(ov.w)};
          float sum = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
          sum += __shfl_xor_sync(hw_mask, sum, 1);
          sum += __shfl_xor_sync(hw_mask, sum, 2);
          sum += __shfl_xor_sync(hw_mask, sum, 4);
          sum += __shfl_xor_sync(hw_mask, sum, 8);
          const float mean = sum * (1.0f / 128.0f);
          float var = 0.0f;
          #pragma unroll
          for (int e = 0; e < 8; ++e) { float d = v[e] - mean; v[e] = d; var += d * d; }
          var += __shfl_xor_sync(hw_mask, var, 1);
          var += __shfl_xor_sync(hw_mask, var, 2);
          var += __shfl_xor_sync(hw_mask, var, 4);
          var += __shfl_xor_sync(hw_mask, var, 8);
          const float rstd = rsqrtf(var * (1.0f / 128.0f) + mr_eps);
          sOut[swz<16>(rl, c8)] = make_uint4(
              pack_bf16x2(v[0] * rstd * sc0.x + of0.x, v[1] * rstd * sc0.y + of0.y),
              pack_bf16x2(v[2] * rstd * sc0.z + of0.z, v[3] * rstd * sc0.w + of0.w),
              pack_bf16x2(v[4] * rstd * sc1.x + of1.x, v[5] * rstd * sc1.y + of1.y),
              pack_bf16x2(v[6] * rstd * sc1.z + of1.z, v[7] * rstd * sc1.w + of1.w));
        }
      }
    }

    if constexpr (EMIT_PB) {
      __syncthreads();
      __nv_bfloat16 (*sPB)[32] = reinterpret_cast<__nv_bfloat16 (*)[32]>(sA);  // 512 B <= 4 KiB
      if (warp_id < 2) {
        const int rl_base = warp_id * 16;
        float acc_pb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          uint32_t af[4], b0[2];
          ldmatrix_x4(af, smem_u32(&sOut[swz<16>(rl_base + lm_r, kk * 2 + lm_c8)]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                       : "=r"(b0[0]), "=r"(b0[1])
                       : "r"(smem_u32(&sWt[swz<16>(bt_n, kk * 2 + bt_k8)])));
          mma_m16n8k16_bf16(acc_pb, af, b0, acc_pb);
        }
        sPB[2 * t + 0][rl_base + g]     = f32_to_bf16(acc_pb[0]);
        sPB[2 * t + 1][rl_base + g]     = f32_to_bf16(acc_pb[1]);
        sPB[2 * t + 0][rl_base + g + 8] = f32_to_bf16(acc_pb[2]);
        sPB[2 * t + 1][rl_base + g + 8] = f32_to_bf16(acc_pb[3]);
      }
      __syncthreads();
      const int ig = i0 + lane;
      if (ig < L) {
        const bool ok_ig = seq_ok(ig, seq_mask);
        #pragma unroll
        for (int hh = warp_id; hh < kHeads; hh += 4) {
          mr_pb_out[static_cast<int64_t>(hh) * T_len + static_cast<int64_t>(ig) * L + j] =
              ok_ig ? sPB[hh][lane] : f32_to_bf16(0.0f);
        }
      }
    }
    if (it + 1 < it_end) __syncthreads();
  }
}

// Cross-arch coalesced row-major j-tiled S=2 OPM z-consumer + optional inline
// LayerNorm(Z1) @ mr_w_feat2d -> mr_pb_out[8, L, L] BF16 (ALL 5 GPUs: sm_80/86/89/90a/120a!).
// Fixes the 16x write-amplification of stride-L 2B stores in opm_factor_z_fwd_s2_kernel<*, true>:
// stages sPB[8][64][16] (16 KiB) and flushes 32 B full-sector coalesced bursts per (head, i) row.
// Static SMEM <= 43 KiB (zero dynamic SMEM, zero TMA, zero spills across all 5 arches).
template <bool ADD_RES, bool EMIT_PB>
__global__ void __launch_bounds__(128, 2) opm_factor_z_fwd_mrbias_s2_kernel(
    const __nv_bfloat16* __restrict__ L_proj,    // [2, L, 32]
    const __nv_bfloat16* __restrict__ T_flat,    // [2, L, 32, 128]
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    const float* __restrict__ b_out,
    const float* __restrict__ opm_inv_norm,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L, int bj, bool use_inv_norm,
    const float* __restrict__ mr_ln_z_scale,
    const float* __restrict__ mr_ln_z_offset,
    const __nv_bfloat16* __restrict__ mr_w_feat2d,
    __nv_bfloat16* __restrict__ mr_pb_out,
    float mr_eps) {
  constexpr int kBm = 64;
  constexpr int kBjMax = 8;
  __shared__ uint4 sL[2][kBm * 4];                                     //  8 KiB (pinned across j loop)
  __shared__ uint4 sT[2][kCo * 16];                                    // 16 KiB (L2-hot per j)
  __shared__ uint4 sOut[32 * 16];                                      //  8 KiB (coalesced uint4 z_in/z_out staging!)
  __shared__ __nv_bfloat16 sPB[EMIT_PB ? (kHeads * kBm * kBjMax) : 1]; //  8 KiB (16B-aligned uint4 flush for bj=8!)
  __shared__ uint8_t s_vrow[kBm];
  __shared__ uint8_t s_mi[2][kBm];
  __shared__ float s_b[kCz];
  __shared__ float s_sc[EMIT_PB ? kCz : 1];
  __shared__ float s_of[EMIT_PB ? kCz : 1];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // 0..3 -> 16 i-rows each, ALL 128 f-cols!
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int hw = lane >> 4;
  const int c8_h = lane & 15;
  const uint32_t hw_mask = hw ? 0xffff0000u : 0x0000ffffu;

  const int i0 = blockIdx.x * kBm;
  const int j0 = blockIdx.y * bj;
  const int j_cnt = min(bj, L - j0);
  if (i0 >= L || j_cnt <= 0) return;

  s_b[tid] = round_bf16(__ldg(b_out + tid));
  uint32_t w_frag[8][2];
  if constexpr (EMIT_PB) {
    s_sc[tid] = __ldg(mr_ln_z_scale + tid);
    s_of[tid] = __ldg(mr_ln_z_offset + tid);
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int k0 = ks * 16 + 2 * t;
      const int k1 = k0 + 8;
      w_frag[ks][0] = pack_bf16x2(bf16_to_f32(__ldg(mr_w_feat2d + k0 * kHeads + g)),
                                  bf16_to_f32(__ldg(mr_w_feat2d + (k0 + 1) * kHeads + g)));
      w_frag[ks][1] = pack_bf16x2(bf16_to_f32(__ldg(mr_w_feat2d + k1 * kHeads + g)),
                                  bf16_to_f32(__ldg(mr_w_feat2d + (k1 + 1) * kHeads + g)));
    }
  }
  if (tid < kBm) {
    const int ig = i0 + tid;
    const bool ok = (ig < L) && seq_ok(ig, seq_mask);
    s_vrow[tid] = ok ? 1u : 0u;
    s_mi[0][tid] = (ok && msa_ok(0, ig, L, msa_mask)) ? 1u : 0u;
    s_mi[1][tid] = (ok && msa_ok(1, ig, L, msa_mask)) ? 1u : 0u;
  }
  __syncthreads();

  #pragma unroll
  for (int s = 0; s < 2; ++s) {
    #pragma unroll
    for (int idx = tid; idx < kBm * 4; idx += 128) {
      const int r = idx >> 2;
      const int c8 = idx & 3;
      const bool ok = (s_mi[s][r] != 0u);
      cp_async_16b_z(
          smem_u32(&sL[s][swz<4>(r, c8)]),
          reinterpret_cast<const uint4*>(L_proj + (static_cast<int64_t>(s) * L + (ok ? (i0 + r) : 0)) * kCo) + c8,
          ok);
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int i_lo_loc = warp_id * 16 + g;
  const int i_hi_loc = i_lo_loc + 8;
  const int i_lo = i0 + i_lo_loc;
  const int i_hi = i0 + i_hi_loc;
  const bool lo_live = (s_vrow[i_lo_loc] != 0u);
  const bool hi_live = (s_vrow[i_hi_loc] != 0u);
  const bool lo_m0 = (s_mi[0][i_lo_loc] != 0u);
  const bool lo_m1 = (s_mi[1][i_lo_loc] != 0u);
  const bool hi_m0 = (s_mi[0][i_hi_loc] != 0u);
  const bool hi_m1 = (s_mi[1][i_hi_loc] != 0u);
  const float4 sc0 = EMIT_PB ? *reinterpret_cast<const float4*>(&s_sc[c8_h * 8]) : make_float4(0, 0, 0, 0);
  const float4 sc1 = EMIT_PB ? *reinterpret_cast<const float4*>(&s_sc[c8_h * 8 + 4]) : make_float4(0, 0, 0, 0);
  const float4 of0 = EMIT_PB ? *reinterpret_cast<const float4*>(&s_of[c8_h * 8]) : make_float4(0, 0, 0, 0);
  const float4 of1 = EMIT_PB ? *reinterpret_cast<const float4*>(&s_of[c8_h * 8 + 4]) : make_float4(0, 0, 0, 0);

  for (int it = 0; it < j_cnt; ++it) {
    const int jg = j0 + it;
    const bool jok = seq_ok(jg, seq_mask);
    if (!jok) {
      const int r_base = tid >> 4;
      const int f8 = tid & 15;
      const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int rr = r_base; rr < kBm; rr += 8) {
        const int ig = i0 + rr;
        if (ig < L) {
          st_cs_u4(z_out + (static_cast<int64_t>(ig) * L + jg) * kCz + f8 * 8, z0);
        }
      }
      if constexpr (EMIT_PB) {
        if (t == 0) {
          const __nv_bfloat16 bf0 = f32_to_bf16(0.0f);
          #pragma unroll
          for (int hh = 0; hh < kHeads; ++hh) {
            sPB[(hh * kBm + i_lo_loc) * kBjMax + it] = bf0;
            sPB[(hh * kBm + i_hi_loc) * kBjMax + it] = bf0;
          }
        }
      }
      continue;
    }

    const bool m0_j = msa_ok(0, jg, L, msa_mask);
    const bool m1_j = msa_ok(1, jg, L, msa_mask);
    if (m0_j || m1_j) {
      if (m0_j) {
        const __nv_bfloat16* t0 = T_flat + static_cast<int64_t>(jg) * (kCo * kCz);
        #pragma unroll
        for (int idx = tid; idx < kCo * 16; idx += 128) {
          const int br = idx >> 4;
          const int bc8 = idx & 15;
          cp_async_16b_z(smem_u32(&sT[0][swz<16>(br, bc8)]),
                         reinterpret_cast<const uint4*>(t0 + br * kCz) + bc8, true);
        }
      }
      if (m1_j) {
        const __nv_bfloat16* t1 = T_flat + (static_cast<int64_t>(L) + jg) * (kCo * kCz);
        #pragma unroll
        for (int idx = tid; idx < kCo * 16; idx += 128) {
          const int br = idx >> 4;
          const int bc8 = idx & 15;
          cp_async_16b_z(smem_u32(&sT[1][swz<16>(br, bc8)]),
                         reinterpret_cast<const uint4*>(t1 + br * kCz) + bc8, true);
        }
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
    }

    float acc[16][4];
    #pragma unroll
    for (int q = 0; q < 16; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.0f;

    if (m0_j) {
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4];
        ldmatrix_x4(af, smem_u32(&sL[0][swz<4>(warp_id * 16 + lm_r, kk * 2 + lm_c8)]));
        #pragma unroll
        for (int np = 0; np < 8; ++np) {
          uint32_t bf[4];
          ldmatrix_x4_trans(bf, smem_u32(&sT[0][swz<16>(kk * 16 + lm_r, np * 2 + lm_c8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc[np * 2 + 0], af, b0, acc[np * 2 + 0]);
          mma_m16n8k16_bf16(acc[np * 2 + 1], af, b1, acc[np * 2 + 1]);
        }
      }
    }
    if (m1_j) {
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4];
        ldmatrix_x4(af, smem_u32(&sL[1][swz<4>(warp_id * 16 + lm_r, kk * 2 + lm_c8)]));
        #pragma unroll
        for (int np = 0; np < 8; ++np) {
          uint32_t bf[4];
          ldmatrix_x4_trans(bf, smem_u32(&sT[1][swz<16>(kk * 16 + lm_r, np * 2 + lm_c8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc[np * 2 + 0], af, b0, acc[np * 2 + 0]);
          mma_m16n8k16_bf16(acc[np * 2 + 1], af, b1, acc[np * 2 + 1]);
        }
      }
    }

    float inv_lo = 0.0f, inv_hi = 0.0f;
    if (lo_live) {
      if (use_inv_norm) inv_lo = __ldg(opm_inv_norm + static_cast<int64_t>(i_lo) * L + jg);
      else inv_lo = 1.0f / (kOpmEps + ((m0_j && lo_m0) ? 1.0f : 0.0f) + ((m1_j && lo_m1) ? 1.0f : 0.0f));
    }
    if (hi_live) {
      if (use_inv_norm) inv_hi = __ldg(opm_inv_norm + static_cast<int64_t>(i_hi) * L + jg);
      else inv_hi = 1.0f / (kOpmEps + ((m0_j && hi_m0) ? 1.0f : 0.0f) + ((m1_j && hi_m1) ? 1.0f : 0.0f));
    }

    // Two 32-row halves using sOut[32][16 uint4] (8 KiB) for 100% coalesced uint4 z_in/z_out
    // + exact 16-lane LayerNorm + 8 x mma.sync.m16n8k16 pair_bias!
    uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(sOut);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      if ((warp_id >> 1) == h) {
        const int r_loc0 = (warp_id & 1) * 16 + g;
        const int r_loc1 = r_loc0 + 8;
        #pragma unroll
        for (int q = 0; q < 16; ++q) {
          const int col = q * 8 + 2 * t;
          const float bv0 = s_b[col];
          const float bv1 = s_b[col + 1];
          sOut_u32[r_loc0 * 64 + (col >> 1)] = lo_live
              ? pack_bf16x2(round_bf16((acc[q][0] + bv0) * inv_lo),
                            round_bf16((acc[q][1] + bv1) * inv_lo)) : 0u;
          sOut_u32[r_loc1 * 64 + (col >> 1)] = hi_live
              ? pack_bf16x2(round_bf16((acc[q][2] + bv0) * inv_hi),
                            round_bf16((acc[q][3] + bv1) * inv_hi)) : 0u;
        }
      }
      __syncthreads();

      #pragma unroll
      for (int rr_it = 0; rr_it < 4; ++rr_it) {
        const int rl = warp_id * 8 + rr_it * 2 + hw;
        const int r_abs = h * 32 + rl;
        const int ig = i0 + r_abs;
        const bool ok = (s_vrow[r_abs] != 0u);
        uint4 ov = ok ? sOut[rl * 16 + c8_h] : make_uint4(0u, 0u, 0u, 0u);
        if (ig < L) {
          const int64_t off = (static_cast<int64_t>(ig) * L + jg) * kCz + c8_h * 8;
          if (ok) {
            if constexpr (ADD_RES) {
              const uint4 zv = ld_cs_u4(z_in + off);
              ov = make_uint4(
                  pack_bf16x2(bf16_lo(zv.x) + bf16_lo(ov.x), bf16_hi(zv.x) + bf16_hi(ov.x)),
                  pack_bf16x2(bf16_lo(zv.y) + bf16_lo(ov.y), bf16_hi(zv.y) + bf16_hi(ov.y)),
                  pack_bf16x2(bf16_lo(zv.z) + bf16_lo(ov.z), bf16_hi(zv.z) + bf16_hi(ov.z)),
                  pack_bf16x2(bf16_lo(zv.w) + bf16_lo(ov.w), bf16_hi(zv.w) + bf16_hi(ov.w)));
            }
            *reinterpret_cast<uint4*>(z_out + off) = ov;
          } else {
            *reinterpret_cast<uint4*>(z_out + off) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        if constexpr (EMIT_PB) {
          __syncwarp(hw_mask);
          if (!ok) {
            sOut[rl * 16 + c8_h] = make_uint4(0u, 0u, 0u, 0u);
          } else {
            float v[8] = {bf16_lo(ov.x), bf16_hi(ov.x), bf16_lo(ov.y), bf16_hi(ov.y),
                          bf16_lo(ov.z), bf16_hi(ov.z), bf16_lo(ov.w), bf16_hi(ov.w)};
            float sum = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
            sum += __shfl_xor_sync(hw_mask, sum, 1);
            sum += __shfl_xor_sync(hw_mask, sum, 2);
            sum += __shfl_xor_sync(hw_mask, sum, 4);
            sum += __shfl_xor_sync(hw_mask, sum, 8);
            const float mean = sum * (1.0f / 128.0f);
            float var = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) { float d = v[e] - mean; v[e] = d; var += d * d; }
            var += __shfl_xor_sync(hw_mask, var, 1);
            var += __shfl_xor_sync(hw_mask, var, 2);
            var += __shfl_xor_sync(hw_mask, var, 4);
            var += __shfl_xor_sync(hw_mask, var, 8);
            const float rstd = rsqrtf(var * (1.0f / 128.0f) + mr_eps);
            sOut[rl * 16 + c8_h] = make_uint4(
                pack_bf16x2(v[0] * rstd * sc0.x + of0.x, v[1] * rstd * sc0.y + of0.y),
                pack_bf16x2(v[2] * rstd * sc0.z + of0.z, v[3] * rstd * sc0.w + of0.w),
                pack_bf16x2(v[4] * rstd * sc1.x + of1.x, v[5] * rstd * sc1.y + of1.y),
                pack_bf16x2(v[6] * rstd * sc1.z + of1.z, v[7] * rstd * sc1.w + of1.w));
          }
        }
      }
      if constexpr (EMIT_PB) {
        __syncthreads();
        if (warp_id < 2) {
          const int rl0 = warp_id * 16 + g;
          const int rl1 = rl0 + 8;
          const int ra0 = h * 32 + rl0;
          const int ra1 = h * 32 + rl1;
          const bool ok0 = (s_vrow[ra0] != 0u);
          const bool ok1 = (s_vrow[ra1] != 0u);
          float pb_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          #pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            const int c0 = (ks * 2 + 0) * 4 + t;
            const int c1 = (ks * 2 + 1) * 4 + t;
            uint32_t a_f[4] = {
                sOut_u32[rl0 * 64 + c0], sOut_u32[rl1 * 64 + c0],
                sOut_u32[rl0 * 64 + c1], sOut_u32[rl1 * 64 + c1],
            };
            mma_m16n8k16_bf16(pb_d, a_f, w_frag[ks], pb_d);
          }
          const __nv_bfloat16 z0 = f32_to_bf16(0.0f);
          sPB[((2 * t + 0) * kBm + ra0) * kBjMax + it] = ok0 ? f32_to_bf16(pb_d[0]) : z0;
          sPB[((2 * t + 1) * kBm + ra0) * kBjMax + it] = ok0 ? f32_to_bf16(pb_d[1]) : z0;
          sPB[((2 * t + 0) * kBm + ra1) * kBjMax + it] = ok1 ? f32_to_bf16(pb_d[2]) : z0;
          sPB[((2 * t + 1) * kBm + ra1) * kBjMax + it] = ok1 ? f32_to_bf16(pb_d[3]) : z0;
        }
      }
      __syncthreads();
    }
  }

  if constexpr (EMIT_PB) {
    // Ensure all threads' sPB writes (incl. masked !jok tail iterations that continue) are visible.
    __syncthreads();
    const int64_t T_len = static_cast<int64_t>(L) * L;
    const bool full_aligned =
        (j_cnt == kBjMax) && ((L & 7) == 0) && ((j0 & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(mr_pb_out) & 15ULL) == 0ULL);
    if (full_aligned) {
      #pragma unroll
      for (int idx = tid; idx < kHeads * kBm; idx += 128) {
        const int hh = idx >> 6;
        const int r = idx & 63;
        const int ig = i0 + r;
        if (ig >= L) continue;
        const int64_t dst_off = static_cast<int64_t>(hh) * T_len + static_cast<int64_t>(ig) * L + j0;
        *reinterpret_cast<uint4*>(mr_pb_out + dst_off) =
            *reinterpret_cast<const uint4*>(&sPB[(hh * kBm + r) * kBjMax]);
      }
    } else {
      for (int hh = 0; hh < kHeads; ++hh) {
        const int64_t h_base = static_cast<int64_t>(hh) * T_len;
        for (int r = warp_id; r < kBm; r += 4) {
          const int ig = i0 + r;
          if (ig >= L) continue;
          if (lane < j_cnt) {
            mr_pb_out[h_base + static_cast<int64_t>(ig) * L + j0 + lane] =
                sPB[(hh * kBm + r) * kBjMax + lane];
          }
        }
      }
    }
  }
}

// Dual-read OPM backward (folds dz_pair + dz_mr directly, killing add_bf16_kernel!)
// Uses vectorized red.relaxed.gpu.global.add.v2.f32 on sm_90+/sm_120a (CUDA 12.9/13.0/13.5 safe)!
template <int S_FIX, bool WRITE_DZ, bool HAS_DZ2>
__global__ void __launch_bounds__(128, 2) opm_fused_bwd_s_flat_dual_kernel(
    const __nv_bfloat16* __restrict__ L_proj,    // [S, L, 32]
    const __nv_bfloat16* __restrict__ T_flat,    // [S, L, 32, 128]
    const __nv_bfloat16* __restrict__ dz_out_a,  // [L, L, 128]
    const __nv_bfloat16* __restrict__ dz_out_b,  // [L, L, 128] or nullptr
    __nv_bfloat16* dz_in,                        // [L, L, 128] or nullptr
    const float* __restrict__ opm_inv_norm,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    float* __restrict__ dL_f32,                  // [S, L, 32] pre-zeroed!
    __nv_bfloat16* __restrict__ dT_out,          // [S, L, 32, 128]
    int L, bool use_inv_norm, bool add_res, bool add_dz) {
  __shared__ uint4 sT[S_FIX * 32 * 16];
  __shared__ uint4 sG[32 * 16];
  __shared__ uint4 sL[S_FIX * 32 * 4];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int wy = warp_id >> 1;
  const int wx = warp_id & 1;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int j = blockIdx.x;
  if (j >= L) return;
  const bool j_ok = seq_ok(j, seq_mask);

  if (!j_ok) {
    if constexpr (WRITE_DZ) {
      const int r0 = tid >> 4;
      const int f8 = tid & 15;
      const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
      for (int i = r0; i < L; i += 8) {
        *reinterpret_cast<uint4*>(dz_in + (static_cast<int64_t>(i) * L + j) * kCz + f8 * 8) = z0;
      }
    }
    return;
  }

  bool mj_ok[S_FIX];
  #pragma unroll
  for (int s = 0; s < S_FIX; ++s) {
    mj_ok[s] = msa_ok(s, j, L, msa_mask);
    uint4* sTs = sT + s * (32 * 16);
    const __nv_bfloat16* t_sj = T_flat + (static_cast<int64_t>(s) * L + j) * (kCo * kCz);
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int cl = idx >> 4;
      const int f8 = idx & 15;
      cp_async_16b_z(
          smem_u32(&sTs[swz<16>(cl, f8)]),
          reinterpret_cast<const uint4*>(t_sj + cl * kCz) + f8, mj_ok[s]);
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  float dT_acc[S_FIX][8][4];
  #pragma unroll
  for (int s = 0; s < S_FIX; ++s) {
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      dT_acc[s][q][0] = dT_acc[s][q][1] = dT_acc[s][q][2] = dT_acc[s][q][3] = 0.0f;
    }
  }

  const int n_itiles = (L + 31) / 32;
  const int r_base = tid >> 4;
  const int f8 = tid & 15;

  for (int step = 0; step < n_itiles; ++step) {
    const int it = (step + j) % n_itiles;
    const int i0 = it * 32;

    #pragma unroll
    for (int rr = r_base; rr < 32; rr += 8) {
      const int ig = i0 + rr;
      const bool i_ok = (ig < L) && seq_ok(ig, seq_mask);
      if (!i_ok) {
        sG[swz<16>(rr, f8)] = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (WRITE_DZ) {
          if (ig < L) {
            *reinterpret_cast<uint4*>(dz_in + (static_cast<int64_t>(ig) * L + j) * kCz + f8 * 8) =
                make_uint4(0u, 0u, 0u, 0u);
          }
        }
      } else {
        const int64_t off = (static_cast<int64_t>(ig) * L + j) * kCz + f8 * 8;
        uint4 v = ld_cs_u4(dz_out_a + off);
        if constexpr (HAS_DZ2) {
          const uint4 v2 = ld_cs_u4(dz_out_b + off);
          v = make_uint4(
              pack_bf16x2(bf16_lo(v.x) + bf16_lo(v2.x), bf16_hi(v.x) + bf16_hi(v2.x)),
              pack_bf16x2(bf16_lo(v.y) + bf16_lo(v2.y), bf16_hi(v.y) + bf16_hi(v2.y)),
              pack_bf16x2(bf16_lo(v.z) + bf16_lo(v2.z), bf16_hi(v.z) + bf16_hi(v2.z)),
              pack_bf16x2(bf16_lo(v.w) + bf16_lo(v2.w), bf16_hi(v.w) + bf16_hi(v2.w)));
        }
        float inv_n;
        if (use_inv_norm) {
          inv_n = __ldg(opm_inv_norm + static_cast<int64_t>(ig) * L + j);
        } else {
          float norm = 0.0f;
          #pragma unroll
          for (int s = 0; s < S_FIX; ++s) {
            if (mj_ok[s] && msa_ok(s, ig, L, msa_mask)) norm += 1.0f;
          }
          inv_n = 1.0f / (kOpmEps + norm);
        }
        sG[swz<16>(rr, f8)] = make_uint4(
            pack_bf16x2(bf16_lo(v.x) * inv_n, bf16_hi(v.x) * inv_n),
            pack_bf16x2(bf16_lo(v.y) * inv_n, bf16_hi(v.y) * inv_n),
            pack_bf16x2(bf16_lo(v.z) * inv_n, bf16_hi(v.z) * inv_n),
            pack_bf16x2(bf16_lo(v.w) * inv_n, bf16_hi(v.w) * inv_n));
        if constexpr (WRITE_DZ) {
          uint4 out_v = add_res ? v : make_uint4(0u, 0u, 0u, 0u);
          if (add_dz) {
            const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + off);
            out_v = make_uint4(
                pack_bf16x2(bf16_lo(out_v.x) + bf16_lo(pv.x), bf16_hi(out_v.x) + bf16_hi(pv.x)),
                pack_bf16x2(bf16_lo(out_v.y) + bf16_lo(pv.y), bf16_hi(out_v.y) + bf16_hi(pv.y)),
                pack_bf16x2(bf16_lo(out_v.z) + bf16_lo(pv.z), bf16_hi(out_v.z) + bf16_hi(pv.z)),
                pack_bf16x2(bf16_lo(out_v.w) + bf16_lo(pv.w), bf16_hi(out_v.w) + bf16_hi(pv.w)));
          }
          *reinterpret_cast<uint4*>(dz_in + off) = out_v;
        }
      }
    }

    const int lr = tid >> 2;
    const int lc8 = tid & 3;
    const int ig_l = i0 + lr;
    #pragma unroll
    for (int s = 0; s < S_FIX; ++s) {
      const bool lok = (ig_l < L) && seq_ok(ig_l, seq_mask) && msa_ok(s, ig_l, L, msa_mask);
      cp_async_16b_z(
          smem_u32(&sL[s * (32 * 4) + swz<4>(lr, lc8)]),
          reinterpret_cast<const uint4*>(L_proj + (static_cast<int64_t>(s) * L + (lok ? ig_l : 0)) * kCo) + lc8, lok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < S_FIX; ++s) {
      const uint4* sTs = sT + s * (32 * 16);
      const uint4* sLs = sL + s * (32 * 4);
      if (mj_ok[s]) {
        float dl[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          uint32_t ag[4], bt[4];
          ldmatrix_x4(ag, smem_u32(&sG[swz<16>(wy * 16 + lm_r, kk * 2 + lm_c8)]));
          ldmatrix_x4(bt, smem_u32(&sTs[swz<16>(wx * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t b0[2] = {bt[0], bt[1]}, b1[2] = {bt[2], bt[3]};
          mma_m16n8k16_bf16(dl[0], ag, b0, dl[0]);
          mma_m16n8k16_bf16(dl[1], ag, b1, dl[1]);
        }
        const int il0 = i0 + wy * 16 + g;
        const int il1 = il0 + 8;
        const bool ok0 = (il0 < L) && seq_ok(il0, seq_mask) && msa_ok(s, il0, L, msa_mask);
        const bool ok1 = (il1 < L) && seq_ok(il1, seq_mask) && msa_ok(s, il1, L, msa_mask);
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int cl0 = wx * 16 + np * 8 + 2 * t;
          if (ok0) opm_red_v2_f32(dL_f32 + (static_cast<int64_t>(s) * L + il0) * kCo + cl0, dl[np][0], dl[np][1]);
          if (ok1) opm_red_v2_f32(dL_f32 + (static_cast<int64_t>(s) * L + il1) * kCo + cl0, dl[np][2], dl[np][3]);
        }
      }
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t al[4];
        ldmatrix_x4_trans(al, smem_u32(&sLs[swz<4>(kk * 16 + lm_r, wy * 2 + lm_c8)]));
        uint32_t al_tmp = al[1]; al[1] = al[2]; al[2] = al_tmp;
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bg[4];
          ldmatrix_x4_trans(bg, smem_u32(&sG[swz<16>(kk * 16 + lm_r, wx * 8 + np * 2 + lm_c8)]));
          uint32_t b0[2] = {bg[0], bg[1]}, b1[2] = {bg[2], bg[3]};
          mma_m16n8k16_bf16(dT_acc[s][np * 2 + 0], al, b0, dT_acc[s][np * 2 + 0]);
          mma_m16n8k16_bf16(dT_acc[s][np * 2 + 1], al, b1, dT_acc[s][np * 2 + 1]);
        }
      }
    }
    __syncthreads();
  }

  uint32_t* sDT_u32 = reinterpret_cast<uint32_t*>(sT);
  const int cl_lo = wy * 16 + g;
  const int cl_hi = cl_lo + 8;
  #pragma unroll
  for (int s = 0; s < S_FIX; ++s) {
    if (!mj_ok[s]) continue;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int f = wx * 64 + q * 8 + 2 * t;
      sDT_u32[cl_lo * 64 + (f >> 1)] = pack_bf16x2(dT_acc[s][q][0], dT_acc[s][q][1]);
      sDT_u32[cl_hi * 64 + (f >> 1)] = pack_bf16x2(dT_acc[s][q][2], dT_acc[s][q][3]);
    }
    __syncthreads();
    __nv_bfloat16* dst_base = dT_out + (static_cast<int64_t>(s) * L + j) * (kCo * kCz);
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      *reinterpret_cast<uint4*>(dst_base + idx * 8) = sT[idx];
    }
    __syncthreads();
  }
}

// High-parallelism OPM dM_in = LN_bwd(dL@W_l^T + dR@W_r^T) (+ optional dm_res_add from MR_bwd!).
// Grid: (ceil(M/16), 1), uses 1x LN_bwd with optional fused add_bf16 (kills 2nd add_bf16_kernel!).
template <bool HAS_DM_ADD>
__global__ void __launch_bounds__(128, 2) opm_bwd_dm_mma_dual_kernel(
    const __nv_bfloat16* __restrict__ m_in,
    const float* __restrict__ dL_f32,
    const float* __restrict__ dR_f32,
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w_l,
    const __nv_bfloat16* __restrict__ w_r,
    const __nv_bfloat16* __restrict__ dm_res_add,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    __nv_bfloat16* __restrict__ dm_in,
    int S, int L, float eps) {
  __shared__ uint4 sWL[kCm * 4];
  __shared__ uint4 sWR[kCm * 4];
  __shared__ uint4 sDL[16 * 4];
  __shared__ uint4 sDR[16 * 4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int r0 = blockIdx.x * 16;
  const int total_rows = S * L;
  const uint4* wl4 = reinterpret_cast<const uint4*>(w_l);
  const uint4* wr4 = reinterpret_cast<const uint4*>(w_r);
  #pragma unroll
  for (int idx = tid; idx < kCm * 4; idx += 128) {
    const int k = idx >> 2;
    const int n8 = idx & 3;
    sWL[swz<4>(k, n8)] = __ldg(wl4 + idx);
    sWR[swz<4>(k, n8)] = __ldg(wr4 + idx);
  }
  __nv_bfloat16* sDL_b = reinterpret_cast<__nv_bfloat16*>(sDL);
  __nv_bfloat16* sDR_b = reinterpret_cast<__nv_bfloat16*>(sDR);
  for (int idx = tid; idx < 16 * kCo; idx += 128) {
    const int rl = idx >> 5;
    const int cl = idx & 31;
    const int rg = r0 + rl;
    bool ok = false;
    if (rg < total_rows) {
      const int s = rg / L;
      const int i = rg - s * L;
      ok = seq_ok(i, seq_mask) && msa_ok(s, i, L, msa_mask);
    }
    const int c8 = cl >> 3;
    const int off_in = (swz<4>(rl, c8) << 3) + (cl & 7);
    sDL_b[off_in] = ok ? f32_to_bf16(dL_f32[static_cast<int64_t>(rg) * kCo + cl]) : f32_to_bf16(0.0f);
    sDR_b[off_in] = ok ? f32_to_bf16(dR_f32[static_cast<int64_t>(rg) * kCo + cl]) : f32_to_bf16(0.0f);
  }
  __syncthreads();

  float acc[8][4];
  #pragma unroll
  for (int q = 0; q < 8; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.0f;
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    uint32_t al[4], ar[4];
    ldmatrix_x4(al, smem_u32(&sDL[swz<4>(lm_r, kk * 2 + lm_c8)]));
    ldmatrix_x4(ar, smem_u32(&sDR[swz<4>(lm_r, kk * 2 + lm_c8)]));
    #pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int c_blk = warp * 64 + np * 16;
      uint32_t bl[4], br[4];
      ldmatrix_x4(bl, smem_u32(&sWL[swz<4>(c_blk + bt_n, kk * 2 + bt_k8)]));
      ldmatrix_x4(br, smem_u32(&sWR[swz<4>(c_blk + bt_n, kk * 2 + bt_k8)]));
      uint32_t bl0[2] = {bl[0], bl[1]}, bl1[2] = {bl[2], bl[3]};
      uint32_t br0[2] = {br[0], br[1]}, br1[2] = {br[2], br[3]};
      mma_m16n8k16_bf16(acc[np * 2 + 0], al, bl0, acc[np * 2 + 0]);
      mma_m16n8k16_bf16(acc[np * 2 + 1], al, bl1, acc[np * 2 + 1]);
      mma_m16n8k16_bf16(acc[np * 2 + 0], ar, br0, acc[np * 2 + 0]);
      mma_m16n8k16_bf16(acc[np * 2 + 1], ar, br1, acc[np * 2 + 1]);
    }
  }
  __syncthreads();

  uint32_t* sDM_u32 = reinterpret_cast<uint32_t*>(sWL);
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int c = warp * 64 + q * 8 + 2 * t;
    sDM_u32[g * 128 + (c >> 1)] = pack_bf16x2(acc[q][0], acc[q][1]);
    sDM_u32[(g + 8) * 128 + (c >> 1)] = pack_bf16x2(acc[q][2], acc[q][3]);
  }
  __syncthreads();

  for (int rl = warp; rl < 16; rl += 4) {
    const int row = r0 + rl;
    if (row >= total_rows) continue;
    const int s = row / L;
    const int i = row - s * L;
    const int64_t off = static_cast<int64_t>(row) * kCm + lane * 8;
    const bool p_valid = seq_ok(i, seq_mask);
    const bool valid = p_valid && msa_ok(s, i, L, msa_mask);
    if (!valid) {
      uint4 out_z = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (HAS_DM_ADD) {
        // Preserve dm_res_add (e.g. MR_bwd normalized residual) on logically masked live seq rows!
        if (p_valid) out_z = *reinterpret_cast<const uint4*>(dm_res_add + off);
      }
      *reinterpret_cast<uint4*>(dm_in + off) = out_z;
      continue;
    }
    const uint4 xv = *reinterpret_cast<const uint4*>(m_in + off);
    const uint4 dv = reinterpret_cast<const uint4*>(sWL)[rl * 32 + lane];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    float xf[8], gs[8];
    float sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float xval = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      const float dval = ((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1]);
      xf[e] = xval;
      sum += xval;
      gs[e] = dval * __ldg(ln_scale + lane * 8 + e);
    }
    const float mean = warp_sum(sum) * (1.0f / 256.0f);
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
    const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float xh = xf[e] * rstd;
      xf[e] = xh;
      c1 += gs[e];
      c2 += gs[e] * xh;
    }
    c1 = warp_sum(c1) * (1.0f / 256.0f);
    c2 = warp_sum(c2) * (1.0f / 256.0f);
    float out_f[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      out_f[e] = round_bf16(rstd * (gs[e] - c1 - xf[e] * c2));
    }
    if constexpr (HAS_DM_ADD) {
      const uint4 rv = *reinterpret_cast<const uint4*>(dm_res_add + off);
      const uint32_t rp[4] = {rv.x, rv.y, rv.z, rv.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_f[e] += ((e & 1) == 0) ? bf16_lo(rp[e >> 1]) : bf16_hi(rp[e >> 1]);
      }
    }
    *reinterpret_cast<uint4*>(dm_in + off) = make_uint4(
        pack_bf16x2(out_f[0], out_f[1]), pack_bf16x2(out_f[2], out_f[3]),
        pack_bf16x2(out_f[4], out_f[5]), pack_bf16x2(out_f[6], out_f[7]));
  }
}

// ============================================================================
// Ultra-compact SMEM-resident S=2 fused MC2 + MT Forward & Backward!
// BM_i = 8 columns (16 rows = s=0..1 x 8 cols). Grid: (ceil(L / 8), 1), 256t.
// Eliminates O_out, y_f32 (3.2 MB), m2 read, dmn_f32 (3.2 MB), dm2 HBM,
// all atomics, all memsets, and collapses 4 launches -> 1 launch per direction!
// ============================================================================

template <bool SAVE_MASK>
__global__ void __launch_bounds__(256, 2) mc2_mt_fused_fwd_s2_kernel(
    const __nv_bfloat16* __restrict__ m1_in,
    const float* __restrict__ mc_ln_scale,
    const float* __restrict__ mc_ln_offset,
    const __nv_bfloat16* __restrict__ mc_w_q,  // [4, 256, 256]
    const float* __restrict__ mc_gating_b,
    const __nv_bfloat16* __restrict__ mc_w_o,  // [256, 256]
    const float* __restrict__ mc_b_o,
    __nv_bfloat16* __restrict__ m2_out,        // [2, L, 256] (saved on tape for MT bwd!)
    const float* __restrict__ mt_ln_scale,
    const float* __restrict__ mt_ln_offset,
    const __nv_bfloat16* __restrict__ mt_w1,   // [256, 1024]
    const float* __restrict__ mt_b1,           // [1024]
    const __nv_bfloat16* __restrict__ mt_w2,   // [1024, 256]
    const float* __restrict__ mt_b2,           // [256]
    __nv_bfloat16* __restrict__ m3_out,        // [2, L, 256]
    uint32_t* __restrict__ relu_mask_u32,      // [2*L, 32] or nullptr
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L, float mc_eps, float mt_eps, bool mc_add_res, bool mt_add_res) {
  __shared__ uint4 sXn[16 * 32];             // 8 KiB (m1_norm -> m2_norm, panel-swizzled)
  __shared__ uint4 sO[16 * 32];              // 8 KiB (O_gated -> sH, panel-swizzled)
  __shared__ __nv_bfloat16 sQKVG[2][4][16][32]; // 8 KiB (reused as raw sM2[16][32 uint4])
  __shared__ uint4 sW[2][8][16 * 4];         // 16 KiB (2-stage cp.async, 40 KiB total!)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;  // 0..7
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int i0 = blockIdx.x * 8;

  // 1. Exact GUARD_NONFINITE_MASKED LayerNorm on m1[2, 8, 256] -> sXn!
  for (int r_loc = warp_id; r_loc < 16; r_loc += 8) {
    const int s = r_loc >> 3;
    const int ig = i0 + (r_loc & 7);
    const bool p_ok = (ig < L) && seq_ok(ig, seq_mask);
    const bool m_ok = p_ok && msa_ok(s, ig, L, msa_mask);
    uint32_t out[4] = {0u, 0u, 0u, 0u};
    if (p_ok) {
      const uint4 xv = *reinterpret_cast<const uint4*>(
          m1_in + (static_cast<int64_t>(s) * L + ig) * kCm + lane * 8);
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      float vals[8];
      float sum = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        float v = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
        vals[e] = (m_ok || isfinite(v)) ? v : 0.0f;
        sum += vals[e];
      }
      const float mean = warp_sum(sum) * (1.0f / 256.0f);
      float var = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
      const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + mc_eps);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = lane * 8 + q * 2;
        out[q] = pack_bf16x2(
            vals[q * 2 + 0] * rstd * __ldg(mc_ln_scale + c) + __ldg(mc_ln_offset + c),
            vals[q * 2 + 1] * rstd * __ldg(mc_ln_scale + c + 1) + __ldg(mc_ln_offset + c + 1));
      }
    }
    sXn[(lane >> 3) * (16 * 8) + swz<8>(r_loc, lane & 7)] = make_uint4(out[0], out[1], out[2], out[3]);
  }
  __syncthreads();

  // 2. MC2 QKVG + exact closed-form 2x2 attention + gate (2 heads/iter x 4 iters -> sO!)
  __nv_bfloat16* sO_bf16 = reinterpret_cast<__nv_bfloat16*>(sO);
  const int h_loc = warp_id >> 2;  // 0..1
  const int p_id = warp_id & 3;    // 0..3 (Q, K, V, G)
  const int w_sub = warp_id & 3;
  #pragma unroll 1
  for (int hb = 0; hb < 4; ++hb) {
    const int h_q = hb * 2 + h_loc;
    const __nv_bfloat16* w_my = mc_w_q + static_cast<int64_t>(p_id) * (kCm * kCm) + h_q * kDh;
    float acc[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    auto issue_wq = [&](int buf, int k0) {
      #pragma unroll
      for (int idx = lane; idx < 16 * 4; idx += 32) {
        const int kr = idx >> 2;
        const int c8 = idx & 3;
        cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(kr, c8)]),
                       w_my + static_cast<int64_t>(k0 + kr) * kCm + c8 * 8, true);
      }
      cp_async_commit();
    };
    issue_wq(0, 0);
    #pragma unroll 1
    for (int st = 0; st < 16; ++st) {
      const int cur = st & 1;
      if (st + 1 < 16) {
        issue_wq(cur ^ 1, (st + 1) * 16);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();
      const int k0 = st * 16;
      const int panel = k0 >> 6;
      const int kc_base = (k0 & 48) >> 3;
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sXn[panel * (16 * 8) + swz<8>(lm_r, kc_base + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sW[cur][warp_id][swz<4>(lm_r, np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc[np * 2 + 0], af, b0, acc[np * 2 + 0]);
        mma_m16n8k16_bf16(acc[np * 2 + 1], af, b1, acc[np * 2 + 1]);
      }
      __syncwarp();
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c = q * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sQKVG[h_loc][p_id][g][c]) = pack_bf16x2(acc[q][0], acc[q][1]);
      *reinterpret_cast<uint32_t*>(&sQKVG[h_loc][p_id][g + 8][c]) = pack_bf16x2(acc[q][2], acc[q][3]);
    }
    __syncthreads();

    const int h_glob = hb * 2 + h_loc;
    const int panel_o = h_glob >> 1;
    const int c8_o = ((h_glob & 1) << 2) + (lane >> 3);
    const int e8_o = lane & 7;
    const float gb = round_bf16(__ldg(mc_gating_b + h_glob * kDh + lane));
    #pragma unroll
    for (int il = w_sub; il < 8; il += 4) {
      const int ig = i0 + il;
      if (ig >= L || !seq_ok(ig, seq_mask)) {
        sO_bf16[(panel_o * (16 * 8) + swz<8>(il, c8_o)) * 8 + e8_o] = f32_to_bf16(0.0f);
        sO_bf16[(panel_o * (16 * 8) + swz<8>(8 + il, c8_o)) * 8 + e8_o] = f32_to_bf16(0.0f);
        continue;
      }
      const bool m0 = msa_ok(0, ig, L, msa_mask);
      const bool m1 = msa_ok(1, ig, L, msa_mask);
      const bool both = m0 && m1;
      const bool xor_m = m0 ^ m1;
      const float kdiff = bf16_to_f32(sQKVG[h_loc][1][il][lane]) - bf16_to_f32(sQKVG[h_loc][1][8 + il][lane]);
      const float v0 = bf16_to_f32(sQKVG[h_loc][2][il][lane]);
      const float v1 = bf16_to_f32(sQKVG[h_loc][2][8 + il][lane]);
      const float sing = m0 ? v0 : v1;
      #pragma unroll
      for (int s = 0; s < 2; ++s) {
        const float qs = bf16_to_f32(sQKVG[h_loc][0][s * 8 + il][lane]) * kAttnScale;
        const float logit = fminf(fmaxf(warp_sum(qs * kdiff), -kLogitClip), kLogitClip);
        const float p0 = both ? sigmoidf_fast(logit) : 0.5f;
        const float blend = round_bf16(p0 * v0 + (1.0f - p0) * v1);
        const float wa = xor_m ? sing : blend;
        const float gv = sigmoidf_fast(bf16_to_f32(sQKVG[h_loc][3][s * 8 + il][lane]) + gb);
        sO_bf16[(panel_o * (16 * 8) + swz<8>(s * 8 + il, c8_o)) * 8 + e8_o] = f32_to_bf16(wa * gv);
      }
    }
    __syncthreads();
  }

  // 3. MC2 W_o + b_o + res -> m2_out & sM2 (reusing sQKVG = 8 KiB)!
  uint32_t* sM2_u32 = reinterpret_cast<uint32_t*>(sQKVG);
  uint4* sM2_u4 = reinterpret_cast<uint4*>(sQKVG);
  {
    const int n0 = warp_id * 32;
    float acc_o[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    auto issue_wo = [&](int buf, int k0) {
      #pragma unroll
      for (int idx = lane; idx < 16 * 4; idx += 32) {
        const int kr = idx >> 2;
        const int c8 = idx & 3;
        cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(kr, c8)]),
                       mc_w_o + static_cast<int64_t>(k0 + kr) * kCm + n0 + c8 * 8, true);
      }
      cp_async_commit();
    };
    issue_wo(0, 0);
    #pragma unroll 1
    for (int st = 0; st < 16; ++st) {
      const int cur = st & 1;
      if (st + 1 < 16) {
        issue_wo(cur ^ 1, (st + 1) * 16);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();
      const int k0 = st * 16;
      const int panel = k0 >> 6;
      const int kc_base = (k0 & 48) >> 3;
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sO[panel * (16 * 8) + swz<8>(lm_r, kc_base + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sW[cur][warp_id][swz<4>(lm_r, np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_o[np * 2 + 0], af, b0, acc_o[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_o[np * 2 + 1], af, b1, acc_o[np * 2 + 1]);
      }
      __syncwarp();
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c = n0 + q * 8 + 2 * t;
      const float bv0 = round_bf16(__ldg(mc_b_o + c));
      const float bv1 = round_bf16(__ldg(mc_b_o + c + 1));
      #pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int rl = g + rh * 8;
        const int s = rl >> 3;
        const int ig = i0 + (rl & 7);
        uint32_t out_u32 = 0u;
        if (ig < L && seq_ok(ig, seq_mask)) {
          float y0 = round_bf16(round_bf16(acc_o[q][rh * 2 + 0]) + bv0);
          float y1 = round_bf16(round_bf16(acc_o[q][rh * 2 + 1]) + bv1);
          if (mc_add_res) {
            const uint32_t rv = *reinterpret_cast<const uint32_t*>(
                m1_in + (static_cast<int64_t>(s) * L + ig) * kCm + c);
            float r0v = bf16_lo(rv), r1v = bf16_hi(rv);
            if (!msa_ok(s, ig, L, msa_mask)) {
              if (!isfinite(r0v)) r0v = 0.0f;
              if (!isfinite(r1v)) r1v = 0.0f;
            }
            y0 = r0v + y0; y1 = r1v + y1;
          }
          out_u32 = pack_bf16x2(y0, y1);
        }
        sM2_u32[rl * 128 + (c >> 1)] = out_u32;
        if (m2_out != nullptr && ig < L) {
          *reinterpret_cast<uint32_t*>(m2_out + (static_cast<int64_t>(s) * L + ig) * kCm + c) = out_u32;
        }
      }
    }
  }
  __syncthreads();

  // 4. MT: LN(sM2) -> sXn, then loop h0 = 0..1023 step 256 (0 y_f32, 0 atomics!)
  for (int rl = warp_id; rl < 16; rl += 8) {
    const int ig = i0 + (rl & 7);
    const bool ok = (ig < L) && seq_ok(ig, seq_mask);
    uint32_t out[4] = {0u, 0u, 0u, 0u};
    if (ok) {
      const uint4 xv = sM2_u4[rl * 32 + lane];
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      float vals[8];
      float sum = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        vals[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
        sum += vals[e];
      }
      const float mean = warp_sum(sum) * (1.0f / 256.0f);
      float var = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
      const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + mt_eps);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = lane * 8 + q * 2;
        out[q] = pack_bf16x2(
            vals[q * 2 + 0] * rstd * __ldg(mt_ln_scale + c) + __ldg(mt_ln_offset + c),
            vals[q * 2 + 1] * rstd * __ldg(mt_ln_scale + c + 1) + __ldg(mt_ln_offset + c + 1));
      }
    }
    sXn[(lane >> 3) * (16 * 8) + swz<8>(rl, lane & 7)] = make_uint4(out[0], out[1], out[2], out[3]);
  }
  __syncthreads();

  float acc_y[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  uint32_t* sH_u32 = reinterpret_cast<uint32_t*>(sO);
  const int c_w = warp_id * 32;
  const int panel_h = warp_id >> 1;
  const int c8_h_base = (warp_id & 1) << 2;
  const int s0 = g >> 3, ig0 = i0 + (g & 7);
  const int s1 = (g + 8) >> 3, ig1 = i0 + ((g + 8) & 7);

  #pragma unroll 1
  for (int h0 = 0; h0 < kMsaH; h0 += 256) {
    const int hw0 = h0 + warp_id * 32;
    float acc_h[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    auto issue_w1 = [&](int buf, int k0) {
      #pragma unroll
      for (int idx = lane; idx < 16 * 4; idx += 32) {
        const int kr = idx >> 2;
        const int c8 = idx & 3;
        cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(kr, c8)]),
                       mt_w1 + static_cast<int64_t>(k0 + kr) * kMsaH + hw0 + c8 * 8, true);
      }
      cp_async_commit();
    };
    issue_w1(0, 0);
    #pragma unroll 1
    for (int st = 0; st < 16; ++st) {
      const int cur = st & 1;
      if (st + 1 < 16) {
        issue_w1(cur ^ 1, (st + 1) * 16);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();
      const int k0 = st * 16;
      const int panel = k0 >> 6;
      const int kc_base = (k0 & 48) >> 3;
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sXn[panel * (16 * 8) + swz<8>(lm_r, kc_base + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sW[cur][warp_id][swz<4>(lm_r, np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_h[np * 2 + 0], af, b0, acc_h[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_h[np * 2 + 1], af, b1, acc_h[np * 2 + 1]);
      }
      __syncwarp();
    }

    uint32_t m_lo = 0u, m_hi = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int sh = j * 8 + 2 * t;
      const int hg = hw0 + sh;
      const float bv0 = round_bf16(__ldg(mt_b1 + hg));
      const float bv1 = round_bf16(__ldg(mt_b1 + hg + 1));
      const float p0 = round_bf16(round_bf16(acc_h[j][0]) + bv0);
      const float p1 = round_bf16(round_bf16(acc_h[j][1]) + bv1);
      const float p2 = round_bf16(round_bf16(acc_h[j][2]) + bv0);
      const float p3 = round_bf16(round_bf16(acc_h[j][3]) + bv1);
      const uint32_t a0 = (p0 > 0.0f) ? 1u : 0u;
      const uint32_t a1 = (p1 > 0.0f) ? 1u : 0u;
      const uint32_t a2 = (p2 > 0.0f) ? 1u : 0u;
      const uint32_t a3 = (p3 > 0.0f) ? 1u : 0u;
      if constexpr (SAVE_MASK) {
        m_lo |= (a0 << sh) | (a1 << (sh + 1));
        m_hi |= (a2 << sh) | (a3 << (sh + 1));
      }
      const int c8_h = c8_h_base + j;
      sH_u32[(panel_h * (16 * 8) + swz<8>(g, c8_h)) * 4 + t] = pack_bf16x2(a0 ? p0 : 0.0f, a1 ? p1 : 0.0f);
      sH_u32[(panel_h * (16 * 8) + swz<8>(g + 8, c8_h)) * 4 + t] = pack_bf16x2(a2 ? p2 : 0.0f, a3 ? p3 : 0.0f);
    }
    if constexpr (SAVE_MASK) {
      m_lo |= __shfl_xor_sync(0xffffffffu, m_lo, 1);
      m_lo |= __shfl_xor_sync(0xffffffffu, m_lo, 2);
      m_hi |= __shfl_xor_sync(0xffffffffu, m_hi, 1);
      m_hi |= __shfl_xor_sync(0xffffffffu, m_hi, 2);
      if (t == 0) {
        const int w_col = hw0 >> 5;
        if (ig0 < L) {
          relu_mask_u32[(static_cast<int64_t>(s0) * L + ig0) * kMsaMaskWords + w_col] =
              seq_ok(ig0, seq_mask) ? m_lo : 0u;
        }
        if (ig1 < L) {
          relu_mask_u32[(static_cast<int64_t>(s1) * L + ig1) * kMsaMaskWords + w_col] =
              seq_ok(ig1, seq_mask) ? m_hi : 0u;
        }
      }
    }
    __syncthreads();

    auto issue_w2 = [&](int buf, int k0) {
      #pragma unroll
      for (int idx = lane; idx < 16 * 4; idx += 32) {
        const int hr = idx >> 2;
        const int c8 = idx & 3;
        cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(hr, c8)]),
                       mt_w2 + static_cast<int64_t>(h0 + k0 + hr) * kCm + c_w + c8 * 8, true);
      }
      cp_async_commit();
    };
    issue_w2(0, 0);
    #pragma unroll 1
    for (int st = 0; st < 16; ++st) {
      const int cur = st & 1;
      if (st + 1 < 16) {
        issue_w2(cur ^ 1, (st + 1) * 16);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();
      const int k0 = st * 16;
      const int panel = k0 >> 6;
      const int kc_base = (k0 & 48) >> 3;
      uint32_t ah[4];
      ldmatrix_x4(ah, smem_u32(&sO[panel * (16 * 8) + swz<8>(lm_r, kc_base + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sW[cur][warp_id][swz<4>(lm_r, np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_y[np * 2 + 0], ah, b0, acc_y[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_y[np * 2 + 1], ah, b1, acc_y[np * 2 + 1]);
      }
      __syncwarp();
    }
    __syncthreads();
  }

  // 5. Epilogue: add b2 + m2 (from sM2!) -> m3_out!
  const bool ok0 = (ig0 < L) && seq_ok(ig0, seq_mask);
  const bool ok1 = (ig1 < L) && seq_ok(ig1, seq_mask);
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = c_w + q * 8 + 2 * t;
    const float bv0 = round_bf16(__ldg(mt_b2 + c));
    const float bv1 = round_bf16(__ldg(mt_b2 + c + 1));
    if (ig0 < L) {
      float v0 = ok0 ? round_bf16(round_bf16(acc_y[q][0]) + bv0) : 0.0f;
      float v1 = ok0 ? round_bf16(round_bf16(acc_y[q][1]) + bv1) : 0.0f;
      if (ok0 && mt_add_res) {
        const uint32_t r2 = sM2_u32[g * 128 + (c >> 1)];
        v0 = bf16_lo(r2) + v0; v1 = bf16_hi(r2) + v1;
      }
      *reinterpret_cast<uint32_t*>(m3_out + (static_cast<int64_t>(s0) * L + ig0) * kCm + c) =
          pack_bf16x2(v0, v1);
    }
    if (ig1 < L) {
      float v0 = ok1 ? round_bf16(round_bf16(acc_y[q][2]) + bv0) : 0.0f;
      float v1 = ok1 ? round_bf16(round_bf16(acc_y[q][3]) + bv1) : 0.0f;
      if (ok1 && mt_add_res) {
        const uint32_t r2 = sM2_u32[(g + 8) * 128 + (c >> 1)];
        v0 = bf16_lo(r2) + v0; v1 = bf16_hi(r2) + v1;
      }
      *reinterpret_cast<uint32_t*>(m3_out + (static_cast<int64_t>(s1) * L + ig1) * kCm + c) =
          pack_bf16x2(v0, v1);
    }
  }
}

// Ultra-compact SMEM-resident S=2 fused MT_bwd + MC2_bwd!
// Static SMEM = 45 KiB (<= 48 KiB, 2 CTAs/SM). Zero dmn_f32, zero dm2 HBM, zero atomics!
__global__ void __launch_bounds__(256, 2) mt_mc2_fused_bwd_s2_kernel(
    const __nv_bfloat16* __restrict__ m2_in,
    const __nv_bfloat16* __restrict__ dm3_out,
    const float* __restrict__ mt_ln_scale,
    const __nv_bfloat16* __restrict__ mt_w1,    // [256, 1024]
    const __nv_bfloat16* __restrict__ mt_w2,    // [1024, 256]
    const uint32_t* __restrict__ relu_mask_u32, // [2*L, 32]
    const __nv_bfloat16* __restrict__ m1_in,
    const float* __restrict__ mc_ln_scale,
    const float* __restrict__ mc_ln_offset,
    const __nv_bfloat16* __restrict__ mc_w_q,   // [4, 256, 256]
    const __nv_bfloat16* __restrict__ mc_w_o,   // [256, 256]
    const float* __restrict__ mc_gating_b,
    __nv_bfloat16* __restrict__ dm1_in,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L, float mt_eps, float mc_eps, bool mt_add_res, bool mc_add_res) {
  __shared__ uint4 sM2[16 * 32];             // 8 KiB (dm3 swizzled -> dm2_san swizzled)
  __shared__ uint4 sXn[16 * 32];             // 8 KiB (m2 raw -> dm2_raw raw)
  __shared__ uint4 sO[16 * 32];              // 8 KiB (sDH swz -> dmn_mt raw -> m1_norm swz -> dmn_mc raw)
  __shared__ uint4 sW[2][8][16 * 4];         // 16 KiB (2-stage cp.async)
  __shared__ __nv_bfloat16 sQKVG[4][16][32]; // 4 KiB
  __shared__ __nv_bfloat16 sDO[16][32];      // 1 KiB (45 KiB total!)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;
  const int i0 = blockIdx.x * 8;

  // 1. Load dm3[2, 8, 256] -> panel-swizzled sM2, m2[2, 8, 256] -> raw sXn.
  for (int idx = tid; idx < 16 * 32; idx += 256) {
    const int rl = idx >> 5;
    const int c8_all = idx & 31;
    const int s = rl >> 3;
    const int ig = i0 + (rl & 7);
    const bool ok = (ig < L) && seq_ok(ig, seq_mask);
    const int64_t off = (static_cast<int64_t>(s) * L + (ok ? ig : 0)) * kCm + c8_all * 8;
    cp_async_16b_z(smem_u32(&sM2[(c8_all >> 3) * (16 * 8) + swz<8>(rl, c8_all & 7)]), dm3_out + off, ok);
    cp_async_16b_z(smem_u32(&sXn[rl * 32 + c8_all]), m2_in + off, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  // 2. MT bwd: loop h0 = 0..1023 step 256 -> accumulate dmn_mt[16, 32] per warp in 16 FP32 regs!
  float acc_dmn_mt[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  uint32_t* sDH_u32 = reinterpret_cast<uint32_t*>(sO);
  const int panel_h = warp_id >> 1;
  const int c8_h_base = (warp_id & 1) << 2;
  const int c_w = warp_id * 32;
  const int s0 = g >> 3, ig0 = i0 + (g & 7);
  const int s1 = (g + 8) >> 3, ig1 = i0 + ((g + 8) & 7);

  #pragma unroll
  for (int h0 = 0; h0 < kMsaH; h0 += 256) {
    const int hw0 = h0 + warp_id * 32;
    float acc_dh[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    auto issue_w2 = [&](int buf, int k0) {
      #pragma unroll
      for (int idx = lane; idx < 32 * 2; idx += 32) {
        const int hr = idx >> 1;
        const int k8 = idx & 1;
        cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<2>(hr, k8)]),
                       mt_w2 + static_cast<int64_t>(hw0 + hr) * kCm + k0 + k8 * 8, true);
      }
      cp_async_commit();
    };
    issue_w2(0, 0);
    #pragma unroll 1
    for (int st = 0; st < 16; ++st) {
      const int cur = st & 1;
      if (st + 1 < 16) {
        issue_w2(cur ^ 1, (st + 1) * 16);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();
      const int k0 = st * 16;
      const int panel = k0 >> 6;
      const int kc_base = (k0 & 48) >> 3;
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sM2[panel * (16 * 8) + swz<8>(lm_r, kc_base + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(&sW[cur][warp_id][swz<2>(np * 16 + bt_n, bt_k8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_dh[np * 2 + 0], af, b0, acc_dh[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_dh[np * 2 + 1], af, b1, acc_dh[np * 2 + 1]);
      }
      __syncwarp();
    }

    const int w_col = hw0 >> 5;
    const uint32_t ml = (ig0 < L && seq_ok(ig0, seq_mask))
        ? __ldg(relu_mask_u32 + (static_cast<int64_t>(s0) * L + ig0) * kMsaMaskWords + w_col) : 0u;
    const uint32_t mh = (ig1 < L && seq_ok(ig1, seq_mask))
        ? __ldg(relu_mask_u32 + (static_cast<int64_t>(s1) * L + ig1) * kMsaMaskWords + w_col) : 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int sh = j * 8 + 2 * t;
      const int c8_h = c8_h_base + j;
      sDH_u32[(panel_h * (16 * 8) + swz<8>(g, c8_h)) * 4 + t] = pack_bf16x2(
          ((ml >> sh) & 1u) ? round_bf16(acc_dh[j][0]) : 0.0f,
          ((ml >> (sh + 1)) & 1u) ? round_bf16(acc_dh[j][1]) : 0.0f);
      sDH_u32[(panel_h * (16 * 8) + swz<8>(g + 8, c8_h)) * 4 + t] = pack_bf16x2(
          ((mh >> sh) & 1u) ? round_bf16(acc_dh[j][2]) : 0.0f,
          ((mh >> (sh + 1)) & 1u) ? round_bf16(acc_dh[j][3]) : 0.0f);
    }
    __syncthreads();

    auto issue_w1 = [&](int buf, int k0) {
      #pragma unroll
      for (int idx = lane; idx < 32 * 2; idx += 32) {
        const int cr = idx >> 1;
        const int h8 = idx & 1;
        cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<2>(cr, h8)]),
                       mt_w1 + static_cast<int64_t>(c_w + cr) * kMsaH + h0 + k0 + h8 * 8, true);
      }
      cp_async_commit();
    };
    issue_w1(0, 0);
    #pragma unroll
    for (int st = 0; st < 16; ++st) {
      const int cur = st & 1;
      if (st + 1 < 16) {
        issue_w1(cur ^ 1, (st + 1) * 16);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();
      const int k0 = st * 16;
      const int panel = k0 >> 6;
      const int kc_base = (k0 & 48) >> 3;
      uint32_t ah[4];
      ldmatrix_x4(ah, smem_u32(&sO[panel * (16 * 8) + swz<8>(lm_r, kc_base + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(&sW[cur][warp_id][swz<2>(np * 16 + bt_n, bt_k8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_dmn_mt[np * 2 + 0], ah, b0, acc_dmn_mt[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_dmn_mt[np * 2 + 1], ah, b1, acc_dmn_mt[np * 2 + 1]);
      }
      __syncwarp();
    }
    __syncthreads();
  }

  // Write dmn_mt raw -> sO[16, 128] u32.
  uint32_t* sO_u32 = reinterpret_cast<uint32_t*>(sO);
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = c_w + q * 8 + 2 * t;
    sO_u32[g * 128 + (c >> 1)] = pack_bf16x2(acc_dmn_mt[q][0], acc_dmn_mt[q][1]);
    sO_u32[(g + 8) * 128 + (c >> 1)] = pack_bf16x2(acc_dmn_mt[q][2], acc_dmn_mt[q][3]);
  }
  __syncthreads();

  // 3. MT LN_bwd + residual -> dm2_raw (sXn) and sanitized dm2_san (panel-swizzled sM2)!
  for (int rl = warp_id; rl < 16; rl += 8) {
    const int s = rl >> 3;
    const int ig = i0 + (rl & 7);
    const bool p_ok = (ig < L) && seq_ok(ig, seq_mask);
    uint4 raw_dm2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 san_dm2 = make_uint4(0u, 0u, 0u, 0u);
    if (p_ok) {
      const uint4 xv = sXn[rl * 32 + lane];
      const uint4 dv = sO[rl * 32 + lane];
      const uint4 resv = mt_add_res ? sM2[(lane >> 3) * (16 * 8) + swz<8>(rl, lane & 7)]
                                    : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
      const uint32_t rp[4] = {resv.x, resv.y, resv.z, resv.w};
      float vals[8], gs[8];
      float sum = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float rv = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
        const float dval = ((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1]);
        vals[e] = rv;
        sum += rv;
        gs[e] = dval * __ldg(mt_ln_scale + lane * 8 + e);
      }
      const float mean = warp_sum(sum) * (1.0f / 256.0f);
      float var = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
      const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + mt_eps);
      float c1 = 0.0f, c2 = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float xh = vals[e] * rstd;
        vals[e] = xh;
        c1 += gs[e];
        c2 += gs[e] * xh;
      }
      c1 = warp_sum(c1) * (1.0f / 256.0f);
      c2 = warp_sum(c2) * (1.0f / 256.0f);
      float out_f[8];
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        float dx = round_bf16(rstd * (gs[e] - c1 - vals[e] * c2));
        if (mt_add_res) {
          dx = round_bf16((((e & 1) == 0) ? bf16_lo(rp[e >> 1]) : bf16_hi(rp[e >> 1])) + dx);
        }
        out_f[e] = dx;
      }
      raw_dm2 = make_uint4(pack_bf16x2(out_f[0], out_f[1]), pack_bf16x2(out_f[2], out_f[3]),
                           pack_bf16x2(out_f[4], out_f[5]), pack_bf16x2(out_f[6], out_f[7]));
      san_dm2 = msa_ok(s, ig, L, msa_mask) ? raw_dm2 : sanitize_u4_bf16(raw_dm2);
    }
    __syncwarp();
    sXn[rl * 32 + lane] = raw_dm2;
    sM2[(lane >> 3) * (16 * 8) + swz<8>(rl, lane & 7)] = san_dm2;
  }
  __syncthreads();

  // 4. MC2 bwd: load m1 -> exact GUARD_NONFINITE_MASKED LN(m1) -> panel-swizzled sO!
  for (int rl = warp_id; rl < 16; rl += 8) {
    const int s = rl >> 3;
    const int ig = i0 + (rl & 7);
    const bool p_ok = (ig < L) && seq_ok(ig, seq_mask);
    const bool m_ok = p_ok && msa_ok(s, ig, L, msa_mask);
    uint32_t out[4] = {0u, 0u, 0u, 0u};
    if (p_ok) {
      const uint4 xv = *reinterpret_cast<const uint4*>(
          m1_in + (static_cast<int64_t>(s) * L + ig) * kCm + lane * 8);
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
      float vals[8];
      float sum = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        float v = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
        vals[e] = (m_ok || isfinite(v)) ? v : 0.0f;
        sum += vals[e];
      }
      const float mean = warp_sum(sum) * (1.0f / 256.0f);
      float var = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
      const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + mc_eps);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = lane * 8 + q * 2;
        out[q] = pack_bf16x2(
            vals[q * 2 + 0] * rstd * __ldg(mc_ln_scale + c) + __ldg(mc_ln_offset + c),
            vals[q * 2 + 1] * rstd * __ldg(mc_ln_scale + c + 1) + __ldg(mc_ln_offset + c + 1));
      }
    }
    sO[(lane >> 3) * (16 * 8) + swz<8>(rl, lane & 7)] = make_uint4(out[0], out[1], out[2], out[3]);
  }
  __syncthreads();

  // 5. Loop h = 0..7: warps 0..3 compute Q/K/V/G, warps 4..7 compute dO_h in parallel!
  float acc_dmn_mc[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  #pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    const int hd_off = h * kDh;
    if (warp_id < 4) {
      const __nv_bfloat16* w_my = mc_w_q + static_cast<int64_t>(warp_id) * (kCm * kCm) + hd_off;
      float acc[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
      auto issue_wq = [&](int buf, int k0) {
        #pragma unroll
        for (int idx = lane; idx < 16 * 4; idx += 32) {
          const int kr = idx >> 2;
          const int c8 = idx & 3;
          cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<4>(kr, c8)]),
                         w_my + static_cast<int64_t>(k0 + kr) * kCm + c8 * 8, true);
        }
        cp_async_commit();
      };
      issue_wq(0, 0);
      #pragma unroll
      for (int st = 0; st < 16; ++st) {
        const int cur = st & 1;
        if (st + 1 < 16) {
          issue_wq(cur ^ 1, (st + 1) * 16);
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncwarp();
        const int k0 = st * 16;
        const int panel = k0 >> 6;
        const int kc_base = (k0 & 48) >> 3;
        uint32_t af[4];
        ldmatrix_x4(af, smem_u32(&sO[panel * (16 * 8) + swz<8>(lm_r, kc_base + lm_c8)]));
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4_trans(bf, smem_u32(&sW[cur][warp_id][swz<4>(lm_r, np * 2 + lm_c8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc[np * 2 + 0], af, b0, acc[np * 2 + 0]);
          mma_m16n8k16_bf16(acc[np * 2 + 1], af, b1, acc[np * 2 + 1]);
        }
        __syncwarp();
      }
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = q * 8 + 2 * t;
        *reinterpret_cast<uint32_t*>(&sQKVG[warp_id][g][c]) = pack_bf16x2(acc[q][0], acc[q][1]);
        *reinterpret_cast<uint32_t*>(&sQKVG[warp_id][g + 8][c]) = pack_bf16x2(acc[q][2], acc[q][3]);
      }
    } else {
      const int ws = warp_id - 4;
      float d_o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      auto issue_wo = [&](int buf, int k0) {
        #pragma unroll
        for (int idx = lane; idx < 8 * 2; idx += 32) {
          const int nr = idx >> 1;
          const int k8 = idx & 1;
          cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<2>(nr, k8)]),
                         mc_w_o + static_cast<int64_t>(hd_off + ws * 8 + nr) * kCm + k0 + k8 * 8, true);
        }
        cp_async_commit();
      };
      issue_wo(0, 0);
      #pragma unroll
      for (int st = 0; st < 16; ++st) {
        const int cur = st & 1;
        if (st + 1 < 16) {
          issue_wo(cur ^ 1, (st + 1) * 16);
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncwarp();
        const int k0 = st * 16;
        const int panel = k0 >> 6;
        const int kc_base = (k0 & 48) >> 3;
        uint32_t af[4], bf[2];
        ldmatrix_x4(af, smem_u32(&sM2[panel * (16 * 8) + swz<8>(lm_r, kc_base + lm_c8)]));
        const int nr = lane & 7;
        const int k8 = (lane >> 3) & 1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(bf[0]), "=r"(bf[1])
                     : "r"(smem_u32(&sW[cur][warp_id][swz<2>(nr, k8)])));
        mma_m16n8k16_bf16(d_o_acc, af, bf, d_o_acc);
        __syncwarp();
      }
      const int c = ws * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sDO[g][c]) = pack_bf16x2(d_o_acc[0], d_o_acc[1]);
      *reinterpret_cast<uint32_t*>(&sDO[g + 8][c]) = pack_bf16x2(d_o_acc[2], d_o_acc[3]);
    }
    __syncthreads();

    // 1 column il per warp (all 8 warps active!) exact closed-form 2x2 attn+gate bwd.
    {
      const int il = warp_id;
      const int ig = i0 + il;
      if (ig >= L || !seq_ok(ig, seq_mask)) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          sQKVG[p][il][lane] = f32_to_bf16(0.0f);
          sQKVG[p][8 + il][lane] = f32_to_bf16(0.0f);
        }
      } else {
        const float gb = round_bf16(__ldg(mc_gating_b + hd_off + lane));
        const bool m0 = msa_ok(0, ig, L, msa_mask);
        const bool m1 = msa_ok(1, ig, L, msa_mask);
        const bool both = m0 && m1;
        const bool xor_m = m0 ^ m1;
        const float q0 = bf16_to_f32(sQKVG[0][il][lane]);
        const float q1 = bf16_to_f32(sQKVG[0][8 + il][lane]);
        const float kdiff = bf16_to_f32(sQKVG[1][il][lane]) - bf16_to_f32(sQKVG[1][8 + il][lane]);
        const float v0 = bf16_to_f32(sQKVG[2][il][lane]);
        const float v1 = bf16_to_f32(sQKVG[2][8 + il][lane]);
        const float g0 = bf16_to_f32(sQKVG[3][il][lane]);
        const float g1 = bf16_to_f32(sQKVG[3][8 + il][lane]);
        const float sing = m0 ? v0 : v1;
        float dk0 = 0.0f, dv0 = 0.0f, dv1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
          const float qs = ((s == 0) ? q0 : q1) * kAttnScale;
          const float d_raw = warp_sum(qs * kdiff);
          const bool unclip = (d_raw >= -kLogitClip && d_raw <= kLogitClip);
          const float logit = fminf(fmaxf(d_raw, -kLogitClip), kLogitClip);
          const float p0 = both ? sigmoidf_fast(logit) : 0.5f;
          const float blend = round_bf16(p0 * v0 + (1.0f - p0) * v1);
          const float wa = xor_m ? sing : blend;
          const float gv = sigmoidf_fast(((s == 0) ? g0 : g1) + gb);
          const float d_o = bf16_to_f32(sDO[s * 8 + il][lane]);
          const float d_wa = d_o * gv;
          sQKVG[3][s * 8 + il][lane] = f32_to_bf16(d_o * wa * gv * (1.0f - gv));
          if (xor_m) {
            if (m0) dv0 += d_wa; else dv1 += d_wa;
            sQKVG[0][s * 8 + il][lane] = f32_to_bf16(0.0f);
          } else {
            dv0 += p0 * d_wa;
            dv1 += (1.0f - p0) * d_wa;
            if (both && unclip) {
              const float dp0 = warp_sum(d_wa * (v0 - v1));
              const float dlog = dp0 * p0 * (1.0f - p0);
              sQKVG[0][s * 8 + il][lane] = f32_to_bf16(dlog * kAttnScale * kdiff);
              dk0 += dlog * qs;
            } else {
              sQKVG[0][s * 8 + il][lane] = f32_to_bf16(0.0f);
            }
          }
        }
        sQKVG[1][il][lane] = f32_to_bf16(dk0);
        sQKVG[1][8 + il][lane] = f32_to_bf16(-dk0);
        sQKVG[2][il][lane] = f32_to_bf16(dv0);
        sQKVG[2][8 + il][lane] = f32_to_bf16(dv1);
      }
    }
    __syncthreads();

    // Pipelined 8-stage (p=0..3, kk=0..1) dmn_mc += sum_p dProj_p @ W_p[c_w:+32, hd_off:+32]^T!
    auto issue_wp = [&](int buf, int st) {
      const int p = st >> 1;
      const int kk = st & 1;
      const __nv_bfloat16* wp = mc_w_q + static_cast<int64_t>(p) * (kCm * kCm) + hd_off + kk * 16;
      #pragma unroll
      for (int idx = lane; idx < 32 * 2; idx += 32) {
        const int cr = idx >> 1;
        const int k8 = idx & 1;
        cp_async_16b_z(smem_u32(&sW[buf][warp_id][swz<2>(cr, k8)]),
                       wp + static_cast<int64_t>(c_w + cr) * kCm + k8 * 8, true);
      }
      cp_async_commit();
    };
    issue_wp(0, 0);
    #pragma unroll
    for (int st = 0; st < 8; ++st) {
      const int cur = st & 1;
      if (st + 1 < 8) {
        issue_wp(cur ^ 1, st + 1);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();
      const int p = st >> 1;
      const int kk = st & 1;
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(reinterpret_cast<uint4*>(&sQKVG[p][lm_r][kk * 16 + lm_c8 * 8])));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(&sW[cur][warp_id][swz<2>(np * 16 + bt_n, bt_k8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_dmn_mc[np * 2 + 0], af, b0, acc_dmn_mc[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_dmn_mc[np * 2 + 1], af, b1, acc_dmn_mc[np * 2 + 1]);
      }
      __syncwarp();
    }
    __syncthreads();
  }

  // 6. Store dmn_mc -> sO, then exact GUARD_NONFINITE_MASKED LN_bwd(m1, dmn_mc) + dm2_raw -> dm1_in!
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = c_w + q * 8 + 2 * t;
    sO_u32[g * 128 + (c >> 1)] = pack_bf16x2(acc_dmn_mc[q][0], acc_dmn_mc[q][1]);
    sO_u32[(g + 8) * 128 + (c >> 1)] = pack_bf16x2(acc_dmn_mc[q][2], acc_dmn_mc[q][3]);
  }
  __syncthreads();

  for (int rl = warp_id; rl < 16; rl += 8) {
    const int s = rl >> 3;
    const int ig = i0 + (rl & 7);
    if (ig >= L) continue;
    const int64_t off = (static_cast<int64_t>(s) * L + ig) * kCm + lane * 8;
    if (!seq_ok(ig, seq_mask)) {
      *reinterpret_cast<uint4*>(dm1_in + off) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const bool m_valid = msa_ok(s, ig, L, msa_mask);
    const uint4 xv = *reinterpret_cast<const uint4*>(m1_in + off);
    const uint4 dv = sO[rl * 32 + lane];
    const uint4 rv = mc_add_res ? sXn[rl * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    const uint32_t rp[4] = {rv.x, rv.y, rv.z, rv.w};
    float raw_x[8], vals[8], gs[8];
    float sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float xrv = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      raw_x[e] = xrv;
      const float v = (!m_valid && !isfinite(xrv)) ? 0.0f : xrv;
      vals[e] = v;
      sum += v;
      float dval = ((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1]);
      if (!isfinite(dval)) dval = 0.0f;
      gs[e] = dval * __ldg(mc_ln_scale + lane * 8 + e);
    }
    const float mean = warp_sum(sum) * (1.0f / 256.0f);
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { vals[e] -= mean; var += vals[e] * vals[e]; }
    const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + mc_eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float xh = vals[e] * rstd;
      vals[e] = xh;
      c1 += gs[e];
      c2 += gs[e] * xh;
    }
    c1 = warp_sum(c1) * (1.0f / 256.0f);
    c2 = warp_sum(c2) * (1.0f / 256.0f);
    float out_f[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      float dx = round_bf16(rstd * (gs[e] - c1 - vals[e] * c2));
      if (mc_add_res) {
        float dr = ((e & 1) == 0) ? bf16_lo(rp[e >> 1]) : bf16_hi(rp[e >> 1]);
        if (!m_valid && !isfinite(dr)) dr = 0.0f;
        dx = round_bf16(dr + dx);
      }
      if (!m_valid && !isfinite(raw_x[e])) dx = 0.0f;
      out_f[e] = dx;
    }
    *reinterpret_cast<uint4*>(dm1_in + off) = make_uint4(
        pack_bf16x2(out_f[0], out_f[1]), pack_bf16x2(out_f[2], out_f[3]),
        pack_bf16x2(out_f[4], out_f[5]), pack_bf16x2(out_f[6], out_f[7]));
  }
}

}  // namespace

// ============================================================================
// Public (internal namespace tc2::trunk) Op Implementations
// ============================================================================

Tc2Status opm_fwd_native(const Tc2OpmFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_OPM_BF16, kOpmBytes, &w_base);
  if (st != TC2_OK) return st;
  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t T_u64 = L_u64 * L_u64;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t z_bytes = T_u64 * kCz * 2ULL;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t st_bytes = T_u64 * 8ULL;
  const uint64_t inv_bytes = T_u64 * 4ULL;
  const uint64_t proj_elems = M_u64 * kCo;
  const uint64_t proj_bytes = proj_elems * 2ULL;

  if (args->add_residual > 1u || args->save_for_bwd > 1u || args->dims->empty_extra_msa > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool add_res = (args->add_residual != 0);
  if (!validate_dense_bf16(args->z_out, T_u64, kCz) ||
      (add_res && !validate_dense_bf16(args->z_in, T_u64, kCz)) ||
      !validate_inv_norm_view(args->opm_inv_norm, L_u64) ||
      !validate_ln_stats_out(args->ln_stats_out, T_u64)) {
    return TC2_ERR_INVALID_ARG;
  }

  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  float* st_out = (args->ln_stats_out.valid != 0) ? args->ln_stats_out.ptr : nullptr;
  if (args->ctx->tape_base != nullptr && args->ctx->tape_bytes > 0 &&
      !span_valid(args->ctx->tape_base, args->ctx->tape_bytes)) {
    return TC2_ERR_OVERFLOW;
  }
  const Tc2TapeSlice auth_z0 = args->tape ? args->tape->z_bounds[0] : Tc2TapeSlice{0, 0};
  const bool z_out_tape_ok = is_authorized_tape_out(
      args->ctx, args->tape, auth_z0, args->z_out.ptr, z_bytes, kAuthZ0);
  if (!z_out_tape_ok) return TC2_ERR_INVALID_ARG;
  const MemRange opm_e_w[] = {
      {args->z_out.ptr, z_bytes},
      {st_out, st_bytes},
  };
  const MemRange opm_e_r[] = {
      {add_res ? args->z_in.ptr : nullptr, z_bytes},
      {args->opm_inv_norm.ptr, inv_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kOpmBytes},
  };
  const MemRange opm_e_nt_w[] = {{st_out, st_bytes}};
  const MemRange opm_e_tape_r[] = {tape_span(args->ctx)};
  if (has_any_overlap(opm_e_w, 2, opm_e_r, 5) ||
      has_any_overlap(opm_e_nt_w, 1, opm_e_tape_r, 1)) {
    return TC2_ERR_INVALID_ARG;
  }

  const int L = static_cast<int>(L_u64);
  const int S = static_cast<int>(S_u64);
  const OpmWeights w = unpack_opm_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);

  if (args->dims->empty_extra_msa != 0) {
    opm_empty_fwd_kernel<<<static_cast<unsigned>((T_u64 + 3) / 4), 128, 0, stream>>>(
        add_res ? static_cast<const __nv_bfloat16*>(args->z_in.ptr) : nullptr,
        static_cast<__nv_bfloat16*>(args->z_out.ptr),
        w.b_out, seq_m, st_out, L, args->eps, add_res);
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }

  if (!validate_dense_bf16(args->m_in, M_u64, kCm)) return TC2_ERR_INVALID_ARG;
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;

  __nv_bfloat16* L_buf = nullptr;
  __nv_bfloat16* R_buf = nullptr;
  if (args->save_for_bwd != 0 && args->tape != nullptr) {
    void* lp = nullptr;
    void* rp = nullptr;
    st = validate_tape_slice(args->ctx, args->tape->opm_left_proj, proj_bytes, TC2_CACHE_ALIGN, &lp);
    if (st != TC2_OK) return st;
    st = validate_tape_slice(args->ctx, args->tape->opm_right_proj, proj_bytes, TC2_CACHE_ALIGN, &rp);
    if (st != TC2_OK) return st;
    if ((lp != nullptr) != (rp != nullptr)) return TC2_ERR_INVALID_ARG;
    L_buf = static_cast<__nv_bfloat16*>(lp);
    R_buf = static_cast<__nv_bfloat16*>(rp);
  }
  const MemRange opm_f_w[] = {
      {args->z_out.ptr, z_bytes},
      {st_out, st_bytes},
      {L_buf, proj_bytes},
      {R_buf, proj_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange opm_f_r[] = {
      {args->m_in.ptr, m_bytes},
      {add_res ? args->z_in.ptr : nullptr, z_bytes},
      {args->opm_inv_norm.ptr, inv_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kOpmBytes},
  };
  const MemRange opm_f_nontape_w[] = {
      {st_out, st_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange opm_f_tape_r[] = {tape_span(args->ctx)};
  if (has_any_overlap(opm_f_w, 6, opm_f_r, 6) ||
      has_any_overlap(opm_f_nontape_w, 3, opm_f_tape_r, 1)) {
    return TC2_ERR_INVALID_ARG;
  }

  ScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);
  if (!L_buf) {
    if (!sb.alloc(proj_elems, &L_buf) || !sb.alloc(proj_elems, &R_buf)) return TC2_ERR_OOM;
  }
  __nv_bfloat16* T_buf = nullptr;
  if (!sb.alloc(S_u64 * kCo * L_u64 * kCz, &T_buf)) return TC2_ERR_OOM;

  if (S == 2 && env_flag_default_on("TC2_W7_A4_FAST")) {
    dim3 glr(static_cast<unsigned>((L + 7) / 8), 4u);
    opm_ln_lr_fwd_s2_fast_kernel<<<glr, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), L_buf, R_buf,
        w.ln_scale, w.ln_offset, w.w_l, w.w_r, w.b_l, w.b_r, seq_m, msa_m, L, args->eps);
  } else {
    opm_ln_lr_fwd_mma_kernel<<<static_cast<unsigned>((S * L + 15) / 16), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), L_buf, R_buf,
        w.ln_scale, w.ln_offset, w.w_l, w.w_r, w.b_l, w.b_r, seq_m, msa_m, S, L, args->eps);
  }

  const bool use_factored = env_flag_default_on("TC2_OPM_USE_FACTORED");
  dim3 gz(static_cast<unsigned>((L + 31) / 32), static_cast<unsigned>(L));
  const bool use_inv = (args->opm_inv_norm.ptr != nullptr);
  const float* inv_p = static_cast<const float*>(args->opm_inv_norm.ptr);

  if (use_factored) {
    // Factored [S*L, 32] @ [32, 4096] -> T_flat[S, L, 32, 128] (0 cuBLAS, contiguous 8 KiB/sj!).
    dim3 grw(static_cast<unsigned>((S * L + 31) / 32), static_cast<unsigned>(kCo));
    opm_r_times_w_factored_kernel<<<grw, 128, 0, stream>>>(
        R_buf, w.w_out, T_buf, seq_m, msa_m, S, L);
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
    if (S == 2 && L > 256 && opm_sm90a::enabled()) {
      const Tc2Status st90 = opm_sm90a::launch_fwd_s2(
          stream, L_buf, T_buf,
          add_res ? static_cast<const __nv_bfloat16*>(args->z_in.ptr) : nullptr,
          static_cast<__nv_bfloat16*>(args->z_out.ptr),
          w.b_out, inv_p, seq_m, msa_m, L, add_res, use_inv,
          nullptr, nullptr, nullptr, nullptr, 0.0f);
      if (st90 == TC2_OK) {
        if (st_out != nullptr) {
          pair_ln_stats_only_kernel<<<static_cast<unsigned>((T_u64 + 3) / 4), 128, 0, stream>>>(
              static_cast<const __nv_bfloat16*>(args->z_out.ptr), st_out, seq_m, L, args->eps);
        }
        return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
      }
      if (st90 != TC2_ERR_INVALID_ARG) return st90;
    }
#endif
    if (S == 2 && env_flag_default_on("TC2_W7_A4_FAST") && L > 256) {
      const int n_it = (L + 31) / 32;
      const int tpc = w7_a4_opm_z_tiles_per_cta();
      dim3 gz_s2(static_cast<unsigned>((n_it + tpc - 1) / tpc), static_cast<unsigned>(L));
      if (add_res) {
        opm_factor_z_fwd_s2_kernel<true, false><<<gz_s2, 128, 0, stream>>>(
            L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->z_in.ptr),
            static_cast<__nv_bfloat16*>(args->z_out.ptr),
            w.b_out, inv_p, seq_m, msa_m, L, use_inv, tpc,
            nullptr, nullptr, nullptr, nullptr, 0.0f);
      } else {
        opm_factor_z_fwd_s2_kernel<false, false><<<gz_s2, 128, 0, stream>>>(
            L_buf, T_buf, nullptr, static_cast<__nv_bfloat16*>(args->z_out.ptr),
            w.b_out, inv_p, seq_m, msa_m, L, use_inv, tpc,
            nullptr, nullptr, nullptr, nullptr, 0.0f);
      }
    } else if (add_res) {
      opm_factor_z_fwd_coal_flat_kernel<true><<<gz, 128, 0, stream>>>(
          L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->z_in.ptr),
          static_cast<__nv_bfloat16*>(args->z_out.ptr),
          w.b_out, inv_p, seq_m, msa_m, S, L, use_inv);
    } else {
      opm_factor_z_fwd_coal_flat_kernel<false><<<gz, 128, 0, stream>>>(
          L_buf, T_buf, nullptr, static_cast<__nv_bfloat16*>(args->z_out.ptr),
          w.b_out, inv_p, seq_m, msa_m, S, L, use_inv);
    }
  } else {
    const int dev = static_cast<int>(args->ctx->device_ordinal);
    tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
    cublasHandle_t cub = ch.get();
    if (!cub) return TC2_ERR_CAPTURE_UNSAFE;
    for (int s = 0; s < S; ++s) {
      if (cublas_rm_strided_gemm_bf16(
              cub, false, false, L, kCz, kCo,
              R_buf + static_cast<int64_t>(s) * L * kCo, kCo, 0,
              w.w_out, kCz, kCo * kCz,
              T_buf + static_cast<int64_t>(s) * kCo * L * kCz, kCz, static_cast<int64_t>(L) * kCz,
              kCo, 0.0f) != CUBLAS_STATUS_SUCCESS) {
        return TC2_ERR_CUDA;
      }
    }
    if (add_res) {
      opm_factor_z_fwd_coal_kernel<true><<<gz, 128, 0, stream>>>(
          L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->z_in.ptr),
          static_cast<__nv_bfloat16*>(args->z_out.ptr),
          w.b_out, inv_p, seq_m, msa_m, S, L, use_inv);
    } else {
      opm_factor_z_fwd_coal_kernel<false><<<gz, 128, 0, stream>>>(
          L_buf, T_buf, nullptr, static_cast<__nv_bfloat16*>(args->z_out.ptr),
          w.b_out, inv_p, seq_m, msa_m, S, L, use_inv);
    }
  }
  if (st_out != nullptr) {
    pair_ln_stats_only_kernel<<<static_cast<unsigned>((T_u64 + 3) / 4), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->z_out.ptr), st_out, seq_m, L, args->eps);
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

// Split OPM Forward Part A (for 2-stream DAG next-block lookahead on sB):
// Runs LN(m_in) -> (l_out, r_out) and factored R @ W_out -> t_flat_out with ZERO cuBLAS calls!
Tc2Status opm_fwd_precompute_lr_t_native(
    const Tc2OpmFwdArgs* args,
    void* t_flat_out, uint64_t t_flat_bytes,
    void* l_out, void* r_out, uint64_t proj_bytes_in) {
  if (!args || !args->ctx || !args->dims || !args->weights || !t_flat_out || !l_out || !r_out) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->empty_extra_msa != 0) return TC2_ERR_INVALID_ARG;
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_OPM_BF16, kOpmBytes, &w_base);
  if (st != TC2_OK) return st;
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;
  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t proj_bytes = M_u64 * kCo * 2ULL;
  const uint64_t req_t_bytes = M_u64 * kCo * kCz * 2ULL;
  if (!validate_dense_bf16(args->m_in, M_u64, kCm) ||
      t_flat_bytes < req_t_bytes || proj_bytes_in < proj_bytes ||
      !ptr_aligned(t_flat_out, 256ULL) || !ptr_aligned(l_out, 256ULL) || !ptr_aligned(r_out, 256ULL) ||
      !span_valid(t_flat_out, req_t_bytes) || !span_valid(l_out, proj_bytes) ||
      !span_valid(r_out, proj_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const MemRange t_r[] = {tape_span(args->ctx)};
  const bool l_in_tape = ranges_overlap(l_out, proj_bytes, t_r[0].ptr, t_r[0].bytes);
  const bool r_in_tape = ranges_overlap(r_out, proj_bytes, t_r[0].ptr, t_r[0].bytes);
  if (l_in_tape != r_in_tape) return TC2_ERR_INVALID_ARG;
  if (l_in_tape) {
    if (!args->tape) return TC2_ERR_INVALID_ARG;
    void* lp = nullptr;
    void* rp = nullptr;
    st = validate_tape_slice(args->ctx, args->tape->opm_left_proj, proj_bytes, TC2_CACHE_ALIGN, &lp);
    if (st != TC2_OK) return st;
    st = validate_tape_slice(args->ctx, args->tape->opm_right_proj, proj_bytes, TC2_CACHE_ALIGN, &rp);
    if (st != TC2_OK) return st;
    if (!lp || !rp || l_out != lp || r_out != rp) return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  const MemRange wr[] = {
      {t_flat_out, req_t_bytes},
      {l_out, proj_bytes},
      {r_out, proj_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange rd[] = {
      {args->m_in.ptr, m_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kOpmBytes},
  };
  const MemRange nt_w[] = {
      {t_flat_out, req_t_bytes},
      {l_in_tape ? nullptr : l_out, proj_bytes},
      {r_in_tape ? nullptr : r_out, proj_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  if (has_any_overlap(wr, 5, rd, 4) || has_any_overlap(nt_w, 5, t_r, 1)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int L = static_cast<int>(L_u64);
  const int S = static_cast<int>(S_u64);
  const OpmWeights w = unpack_opm_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  if (S == 2 && env_flag_default_on("TC2_W7_A4_FAST")) {
    dim3 glr(static_cast<unsigned>((L + 7) / 8), 4u);
    opm_ln_lr_fwd_s2_fast_kernel<<<glr, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr),
        static_cast<__nv_bfloat16*>(l_out),
        static_cast<__nv_bfloat16*>(r_out),
        w.ln_scale, w.ln_offset, w.w_l, w.w_r, w.b_l, w.b_r, seq_m, msa_m, L, args->eps);
  } else {
    opm_ln_lr_fwd_mma_kernel<<<static_cast<unsigned>((S * L + 15) / 16), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr),
        static_cast<__nv_bfloat16*>(l_out),
        static_cast<__nv_bfloat16*>(r_out),
        w.ln_scale, w.ln_offset, w.w_l, w.w_r, w.b_l, w.b_r, seq_m, msa_m, S, L, args->eps);
  }
  dim3 grw(static_cast<unsigned>((S * L + 31) / 32), static_cast<unsigned>(kCo));
  opm_r_times_w_factored_kernel<<<grw, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(r_out), w.w_out,
      static_cast<__nv_bfloat16*>(t_flat_out), seq_m, msa_m, S, L);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

// Split OPM Forward Part B (runs on sA right after sB -> sA join):
// Consumes precomputed (l_in, t_flat_in) into z_out (+ residual z_in) with ZERO cuBLAS calls!
Tc2Status opm_fwd_consume_z_native(
    const Tc2OpmFwdArgs* args,
    const void* t_flat_in, uint64_t t_flat_bytes,
    const void* l_in, uint64_t proj_bytes_in) {
  if (!args || !args->ctx || !args->dims || !args->weights || !t_flat_in || !l_in) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->empty_extra_msa != 0 || args->add_residual > 1u) return TC2_ERR_INVALID_ARG;
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_OPM_BF16, kOpmBytes, &w_base);
  if (st != TC2_OK) return st;
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;
  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t T_u64 = L_u64 * L_u64;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t z_bytes = T_u64 * kCz * 2ULL;
  const uint64_t st_bytes = T_u64 * 8ULL;
  const uint64_t inv_bytes = T_u64 * 4ULL;
  const uint64_t proj_bytes = M_u64 * kCo * 2ULL;
  const uint64_t req_t_bytes = M_u64 * kCo * kCz * 2ULL;
  const bool add_res = (args->add_residual != 0);
  if (!validate_dense_bf16(args->z_out, T_u64, kCz) ||
      (add_res && !validate_dense_bf16(args->z_in, T_u64, kCz)) ||
      !validate_inv_norm_view(args->opm_inv_norm, L_u64) ||
      !validate_ln_stats_out(args->ln_stats_out, T_u64) ||
      t_flat_bytes < req_t_bytes || proj_bytes_in < proj_bytes ||
      !ptr_aligned(t_flat_in, 16ULL) || !ptr_aligned(l_in, 16ULL) ||
      !span_valid(t_flat_in, req_t_bytes) || !span_valid(l_in, proj_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2TapeSlice auth_z0 = args->tape ? args->tape->z_bounds[0] : Tc2TapeSlice{0, 0};
  if (!is_authorized_tape_out(args->ctx, args->tape, auth_z0, args->z_out.ptr, z_bytes, kAuthZ0)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  float* st_out = (args->ln_stats_out.valid != 0) ? args->ln_stats_out.ptr : nullptr;
  const MemRange wr[] = {
      {args->z_out.ptr, z_bytes},
      {st_out, st_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange rd[] = {
      {add_res ? args->z_in.ptr : nullptr, z_bytes},
      {t_flat_in, req_t_bytes},
      {l_in, proj_bytes},
      {args->opm_inv_norm.ptr, inv_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kOpmBytes},
  };
  const MemRange nt_w[] = {
      {st_out, st_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange t_r[] = {tape_span(args->ctx)};
  if (has_any_overlap(wr, 4, rd, 7) || has_any_overlap(nt_w, 3, t_r, 1)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int L = static_cast<int>(L_u64);
  const int S = static_cast<int>(S_u64);
  const OpmWeights w = unpack_opm_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  dim3 gz(static_cast<unsigned>((L + 31) / 32), static_cast<unsigned>(L));
  const bool use_inv = (args->opm_inv_norm.ptr != nullptr);
  const float* inv_p = static_cast<const float*>(args->opm_inv_norm.ptr);
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
  if (S == 2 && L > 256 && opm_sm90a::enabled()) {
    const Tc2Status st90 = opm_sm90a::launch_fwd_s2(
        stream, static_cast<const __nv_bfloat16*>(l_in),
        static_cast<const __nv_bfloat16*>(t_flat_in),
        add_res ? static_cast<const __nv_bfloat16*>(args->z_in.ptr) : nullptr,
        static_cast<__nv_bfloat16*>(args->z_out.ptr),
        w.b_out, inv_p, seq_m, msa_m, L, add_res, use_inv,
        nullptr, nullptr, nullptr, nullptr, 0.0f);
    if (st90 == TC2_OK) {
      if (st_out != nullptr) {
        pair_ln_stats_only_kernel<<<static_cast<unsigned>((T_u64 + 3) / 4), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args->z_out.ptr), st_out, seq_m, L, args->eps);
      }
      return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
    }
    if (st90 != TC2_ERR_INVALID_ARG) return st90;
  }
#endif
  if (S == 2 && env_flag_default_on("TC2_W7_A4_FAST") && L > 256) {
    const int n_it = (L + 31) / 32;
    const int tpc = w7_a4_opm_z_tiles_per_cta();
    dim3 gz_s2(static_cast<unsigned>((n_it + tpc - 1) / tpc), static_cast<unsigned>(L));
    if (add_res) {
      opm_factor_z_fwd_s2_kernel<true, false><<<gz_s2, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(l_in),
          static_cast<const __nv_bfloat16*>(t_flat_in),
          static_cast<const __nv_bfloat16*>(args->z_in.ptr),
          static_cast<__nv_bfloat16*>(args->z_out.ptr),
          w.b_out, inv_p, seq_m, msa_m, L, use_inv, tpc,
          nullptr, nullptr, nullptr, nullptr, 0.0f);
    } else {
      opm_factor_z_fwd_s2_kernel<false, false><<<gz_s2, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(l_in),
          static_cast<const __nv_bfloat16*>(t_flat_in),
          nullptr, static_cast<__nv_bfloat16*>(args->z_out.ptr),
          w.b_out, inv_p, seq_m, msa_m, L, use_inv, tpc,
          nullptr, nullptr, nullptr, nullptr, 0.0f);
    }
  } else if (add_res) {
    opm_factor_z_fwd_coal_flat_kernel<true><<<gz, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(l_in),
        static_cast<const __nv_bfloat16*>(t_flat_in),
        static_cast<const __nv_bfloat16*>(args->z_in.ptr),
        static_cast<__nv_bfloat16*>(args->z_out.ptr),
        w.b_out, inv_p, seq_m, msa_m, S, L, use_inv);
  } else {
    opm_factor_z_fwd_coal_flat_kernel<false><<<gz, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(l_in),
        static_cast<const __nv_bfloat16*>(t_flat_in),
        nullptr, static_cast<__nv_bfloat16*>(args->z_out.ptr),
        w.b_out, inv_p, seq_m, msa_m, S, L, use_inv);
  }
  if (st_out != nullptr) {
    pair_ln_stats_only_kernel<<<static_cast<unsigned>((T_u64 + 3) / 4), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->z_out.ptr), st_out, seq_m, L, args->eps);
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

namespace {

Tc2Status opm_launch_consume_z_mr_bias_s2(
    cudaStream_t stream,
    const __nv_bfloat16* l_in,
    const __nv_bfloat16* t_flat_in,
    const __nv_bfloat16* z_in,
    __nv_bfloat16* z_out,
    const float* b_out,
    const float* inv_p,
    const uint8_t* seq_m,
    const uint8_t* msa_m,
    float* st_out,
    int L, bool add_res, bool use_inv, float opm_eps,
    const uint8_t* mr_w_base,
    __nv_bfloat16* mr_pb_out,
    float mr_eps) {
  const uint64_t T_u64 = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const float* mr_ln_z_scale = reinterpret_cast<const float*>(mr_w_base + 2048ULL);
  const float* mr_ln_z_offset = mr_ln_z_scale + kCz;
  const __nv_bfloat16* mr_w_feat2d = reinterpret_cast<const __nv_bfloat16*>(mr_w_base + 527360ULL);
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
  if (opm_sm90a::enabled()) {
    const Tc2Status st90 = opm_sm90a::launch_fwd_s2(
        stream, l_in, t_flat_in,
        add_res ? z_in : nullptr, z_out,
        b_out, inv_p, seq_m, msa_m, L, add_res, use_inv,
        mr_ln_z_scale, mr_ln_z_offset, mr_w_feat2d, mr_pb_out, mr_eps);
    if (st90 == TC2_OK) {
      if (st_out != nullptr) {
        pair_ln_stats_only_kernel<<<static_cast<unsigned>((T_u64 + 3) / 4), 128, 0, stream>>>(
            z_out, st_out, seq_m, L, opm_eps);
      }
      return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
    }
    if (st90 != TC2_ERR_INVALID_ARG) return st90;
  }
#endif
  // Default to coalesced-T 3-CTA/SM opm_factor_z_fwd_s2_kernel (faster than rowmaj_cross on BOTH
  // H100 [151/248 vs 211/321 us] and RTX 5090 [98/177 vs 156/240 us]); keep rowmaj_cross opt-in.
  if (env_flag_default_off("TC2_TRUNK_OPM_MRBIAS_ROWMAJOR")) {
    const int bj_env = []() {
      const char* s = getenv("TC2_TRUNK_OPM_MRBIAS_BJ");
      if (s != nullptr) { int k = atoi(s); if (k == 1 || k == 2 || k == 4 || k == 8) return k; }
      return 0;
    }();
    const int bj = (bj_env > 0) ? bj_env : ((L <= 256) ? 4 : 8);
    dim3 grm(static_cast<unsigned>((L + 63) / 64), static_cast<unsigned>((L + bj - 1) / bj));
    if (add_res) {
      opm_factor_z_fwd_mrbias_s2_kernel<true, true><<<grm, 128, 0, stream>>>(
          l_in, t_flat_in, z_in, z_out,
          b_out, inv_p, seq_m, msa_m, L, bj, use_inv,
          mr_ln_z_scale, mr_ln_z_offset, mr_w_feat2d, mr_pb_out, mr_eps);
    } else {
      opm_factor_z_fwd_mrbias_s2_kernel<false, true><<<grm, 128, 0, stream>>>(
          l_in, t_flat_in, nullptr, z_out,
          b_out, inv_p, seq_m, msa_m, L, bj, use_inv,
          mr_ln_z_scale, mr_ln_z_offset, mr_w_feat2d, mr_pb_out, mr_eps);
    }
    if (st_out != nullptr) {
      pair_ln_stats_only_kernel<<<static_cast<unsigned>((T_u64 + 3) / 4), 128, 0, stream>>>(
          z_out, st_out, seq_m, L, opm_eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }
  const int n_it = (L + 31) / 32;
  const int tpc_env = []() {
    const char* s = getenv("TC2_W7_A4_OPM_TILES");
    if (s != nullptr) { int k = atoi(s); if (k >= 1 && k <= 64) return k; }
    return 0;
  }();
  const int tpc = (tpc_env > 0) ? tpc_env : 2;
  dim3 gz_s2(static_cast<unsigned>((n_it + tpc - 1) / tpc), static_cast<unsigned>(L));
  if (add_res) {
    opm_factor_z_fwd_s2_kernel<true, true><<<gz_s2, 128, 0, stream>>>(
        l_in, t_flat_in, z_in, z_out,
        b_out, inv_p, seq_m, msa_m, L, use_inv, tpc,
        mr_ln_z_scale, mr_ln_z_offset, mr_w_feat2d, mr_pb_out, mr_eps);
  } else {
    opm_factor_z_fwd_s2_kernel<false, true><<<gz_s2, 128, 0, stream>>>(
        l_in, t_flat_in, nullptr, z_out,
        b_out, inv_p, seq_m, msa_m, L, use_inv, tpc,
        mr_ln_z_scale, mr_ln_z_offset, mr_w_feat2d, mr_pb_out, mr_eps);
  }
  if (st_out != nullptr) {
    pair_ln_stats_only_kernel<<<static_cast<unsigned>((T_u64 + 3) / 4), 128, 0, stream>>>(
        z_out, st_out, seq_m, L, opm_eps);
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

}  // namespace

// W7-A4: Split OPM Forward Part B with fused MR pair-bias epilogue (zero z1 HBM re-read!).
Tc2Status opm_fwd_consume_z_mr_bias_native(
    const Tc2OpmFwdArgs* args,
    const void* t_flat_in, uint64_t t_flat_bytes,
    const void* l_in, uint64_t proj_bytes_in,
    const Tc2SublayerWeightDesc* mr_weights,
    void* mr_pb_out, uint64_t mr_pb_bytes, float mr_eps) {
  if (!mr_weights && !mr_pb_out) {
    return (mr_pb_bytes == 0ULL)
        ? opm_fwd_consume_z_native(args, t_flat_in, t_flat_bytes, l_in, proj_bytes_in)
        : TC2_ERR_INVALID_ARG;
  }
  if (!mr_weights || !mr_pb_out) return TC2_ERR_INVALID_ARG;
  if (!args || !args->ctx || !args->dims || !args->weights || !t_flat_in || !l_in) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->empty_extra_msa != 0 || args->dims->N_msa != 2u || args->add_residual > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_OPM_BF16, kOpmBytes, &w_base);
  if (st != TC2_OK) return st;
  const uint8_t* mr_w_base = nullptr;
  st = validate_weight_desc(args->ctx, mr_weights, TC2_WLAYOUT_MSA_ROW_BF16, kMsaRowBytes, &mr_w_base);
  if (st != TC2_OK) return st;
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;

  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t T_u64 = L_u64 * L_u64;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t z_bytes = T_u64 * kCz * 2ULL;
  const uint64_t pb_bytes = static_cast<uint64_t>(kHeads) * T_u64 * 2ULL;
  const uint64_t st_bytes = T_u64 * 8ULL;
  const uint64_t inv_bytes = T_u64 * 4ULL;
  const uint64_t proj_bytes = M_u64 * kCo * 2ULL;
  const uint64_t req_t_bytes = M_u64 * kCo * kCz * 2ULL;
  const bool add_res = (args->add_residual != 0);
  if (!validate_dense_bf16(args->z_out, T_u64, kCz) ||
      (add_res && !validate_dense_bf16(args->z_in, T_u64, kCz)) ||
      !validate_inv_norm_view(args->opm_inv_norm, L_u64) ||
      !validate_ln_stats_out(args->ln_stats_out, T_u64) ||
      t_flat_bytes < req_t_bytes || proj_bytes_in < proj_bytes ||
      mr_pb_bytes < pb_bytes ||
      !ptr_aligned(t_flat_in, 16ULL) || !ptr_aligned(l_in, 16ULL) ||
      !ptr_aligned(mr_pb_out, 16ULL) ||
      !span_valid(t_flat_in, req_t_bytes) || !span_valid(l_in, proj_bytes) ||
      !span_valid(mr_pb_out, pb_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2TapeSlice auth_z0 = args->tape ? args->tape->z_bounds[0] : Tc2TapeSlice{0, 0};
  if (!is_authorized_tape_out(args->ctx, args->tape, auth_z0, args->z_out.ptr, z_bytes, kAuthZ0)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  float* st_out = (args->ln_stats_out.valid != 0) ? args->ln_stats_out.ptr : nullptr;
  const MemRange wr[] = {
      {args->z_out.ptr, z_bytes},
      {mr_pb_out, pb_bytes},
      {st_out, st_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange rd[] = {
      {add_res ? args->z_in.ptr : nullptr, z_bytes},
      {t_flat_in, req_t_bytes},
      {l_in, proj_bytes},
      {args->opm_inv_norm.ptr, inv_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kOpmBytes},
      {mr_w_base, kMsaRowBytes},
  };
  const MemRange nt_w[] = {
      {mr_pb_out, pb_bytes},
      {st_out, st_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange t_r[] = {tape_span(args->ctx)};
  if (has_any_overlap(wr, 5, rd, 8) || has_any_overlap(nt_w, 4, t_r, 1)) {
    return TC2_ERR_INVALID_ARG;
  }
  const OpmWeights w = unpack_opm_weights(args->ctx->weight_slab_base, args->weights->offset);
  return opm_launch_consume_z_mr_bias_s2(
      static_cast<cudaStream_t>(args->ctx->stream),
      static_cast<const __nv_bfloat16*>(l_in),
      static_cast<const __nv_bfloat16*>(t_flat_in),
      add_res ? static_cast<const __nv_bfloat16*>(args->z_in.ptr) : nullptr,
      static_cast<__nv_bfloat16*>(args->z_out.ptr),
      w.b_out,
      static_cast<const float*>(args->opm_inv_norm.ptr),
      seq_m, msa_m, st_out,
      static_cast<int>(L_u64), add_res, args->opm_inv_norm.ptr != nullptr, args->eps,
      mr_w_base, static_cast<__nv_bfloat16*>(mr_pb_out), mr_eps);
}

// W10C: Non-split full OPM forward with inline fused MR pair_bias[8, L, L] epilogue
// (zero z1 HBM re-read; works on ALL 5 GPUs for S=2, all L). Zero new TC2_EXPORTs!
Tc2Status opm_fwd_mr_bias_native(
    const Tc2OpmFwdArgs* args,
    const Tc2SublayerWeightDesc* mr_weights,
    void* mr_pb_out, uint64_t mr_pb_bytes, float mr_eps) {
  if (!mr_weights && !mr_pb_out) {
    return (mr_pb_bytes == 0ULL) ? opm_fwd_native(args) : TC2_ERR_INVALID_ARG;
  }
  if (!mr_weights || !mr_pb_out || !args || !args->ctx || !args->dims || !args->weights) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->empty_extra_msa != 0 || args->dims->N_msa != 2u || args->add_residual > 1u ||
      args->save_for_bwd > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_OPM_BF16, kOpmBytes, &w_base);
  if (st != TC2_OK) return st;
  const uint8_t* mr_w_base = nullptr;
  st = validate_weight_desc(args->ctx, mr_weights, TC2_WLAYOUT_MSA_ROW_BF16, kMsaRowBytes, &mr_w_base);
  if (st != TC2_OK) return st;
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;

  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t T_u64 = L_u64 * L_u64;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t z_bytes = T_u64 * kCz * 2ULL;
  const uint64_t pb_bytes = static_cast<uint64_t>(kHeads) * T_u64 * 2ULL;
  const uint64_t st_bytes = T_u64 * 8ULL;
  const uint64_t inv_bytes = T_u64 * 4ULL;
  const uint64_t proj_elems = M_u64 * kCo;
  const uint64_t proj_bytes = proj_elems * 2ULL;
  const bool add_res = (args->add_residual != 0);
  if (!validate_dense_bf16(args->m_in, M_u64, kCm) ||
      !validate_dense_bf16(args->z_out, T_u64, kCz) ||
      (add_res && !validate_dense_bf16(args->z_in, T_u64, kCz)) ||
      !validate_inv_norm_view(args->opm_inv_norm, L_u64) ||
      !validate_ln_stats_out(args->ln_stats_out, T_u64) ||
      mr_pb_bytes < pb_bytes || !ptr_aligned(mr_pb_out, 16ULL) || !span_valid(mr_pb_out, pb_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2TapeSlice auth_z0 = args->tape ? args->tape->z_bounds[0] : Tc2TapeSlice{0, 0};
  if (!is_authorized_tape_out(args->ctx, args->tape, auth_z0, args->z_out.ptr, z_bytes, kAuthZ0)) {
    return TC2_ERR_INVALID_ARG;
  }
  __nv_bfloat16* L_buf = nullptr;
  __nv_bfloat16* R_buf = nullptr;
  if (args->save_for_bwd != 0 && args->tape != nullptr) {
    void* lp = nullptr;
    void* rp = nullptr;
    st = validate_tape_slice(args->ctx, args->tape->opm_left_proj, proj_bytes, TC2_CACHE_ALIGN, &lp);
    if (st != TC2_OK) return st;
    st = validate_tape_slice(args->ctx, args->tape->opm_right_proj, proj_bytes, TC2_CACHE_ALIGN, &rp);
    if (st != TC2_OK) return st;
    if ((lp != nullptr) != (rp != nullptr)) return TC2_ERR_INVALID_ARG;
    L_buf = static_cast<__nv_bfloat16*>(lp);
    R_buf = static_cast<__nv_bfloat16*>(rp);
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  float* st_out = (args->ln_stats_out.valid != 0) ? args->ln_stats_out.ptr : nullptr;
  const MemRange wr[] = {
      {args->z_out.ptr, z_bytes},
      {mr_pb_out, pb_bytes},
      {st_out, st_bytes},
      {L_buf, proj_bytes},
      {R_buf, proj_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange rd[] = {
      {args->m_in.ptr, m_bytes},
      {add_res ? args->z_in.ptr : nullptr, z_bytes},
      {args->opm_inv_norm.ptr, inv_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kOpmBytes},
      {mr_w_base, kMsaRowBytes},
  };
  const MemRange nt_w[] = {
      {mr_pb_out, pb_bytes},
      {st_out, st_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange t_r[] = {tape_span(args->ctx)};
  if (has_any_overlap(wr, 7, rd, 7) || has_any_overlap(nt_w, 4, t_r, 1)) {
    return TC2_ERR_INVALID_ARG;
  }

  ScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);
  if (!L_buf) {
    if (!sb.alloc(proj_elems, &L_buf) || !sb.alloc(proj_elems, &R_buf)) return TC2_ERR_OOM;
  }
  __nv_bfloat16* T_buf = nullptr;
  if (!sb.alloc(S_u64 * kCo * L_u64 * kCz, &T_buf)) return TC2_ERR_OOM;

  const int L = static_cast<int>(L_u64);
  const int S = 2;
  const OpmWeights w = unpack_opm_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  dim3 glr(static_cast<unsigned>((L + 7) / 8), 4u);
  opm_ln_lr_fwd_s2_fast_kernel<<<glr, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->m_in.ptr), L_buf, R_buf,
      w.ln_scale, w.ln_offset, w.w_l, w.w_r, w.b_l, w.b_r, seq_m, msa_m, L, args->eps);
  dim3 grw(static_cast<unsigned>((S * L + 31) / 32), static_cast<unsigned>(kCo));
  opm_r_times_w_factored_kernel<<<grw, 128, 0, stream>>>(
      R_buf, w.w_out, T_buf, seq_m, msa_m, S, L);
  return opm_launch_consume_z_mr_bias_s2(
      stream, L_buf, T_buf,
      add_res ? static_cast<const __nv_bfloat16*>(args->z_in.ptr) : nullptr,
      static_cast<__nv_bfloat16*>(args->z_out.ptr),
      w.b_out,
      static_cast<const float*>(args->opm_inv_norm.ptr),
      seq_m, msa_m, st_out,
      L, add_res, args->opm_inv_norm.ptr != nullptr, args->eps,
      mr_w_base, static_cast<__nv_bfloat16*>(mr_pb_out), mr_eps);
}

Tc2Status opm_bwd_native(const Tc2OpmBwdArgs* args);

// W7-A4: Dual-read OPM backward folding dz_pair + dz_mr (and optional dm_res_add from MR_bwd)
// so BOTH standalone add_bf16_kernel calls disappear!
Tc2Status opm_bwd_dual_native(
    const Tc2OpmBwdArgs* args,
    const void* dz_out_b_ptr,
    uint64_t dz_out_b_bytes,
    const void* dm_res_add_ptr,
    uint64_t dm_res_add_bytes) {
  if (dz_out_b_ptr == nullptr && dm_res_add_ptr == nullptr) {
    return (dz_out_b_bytes == 0ULL && dm_res_add_bytes == 0ULL)
        ? opm_bwd_native(args)
        : TC2_ERR_INVALID_ARG;
  }
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->dims->empty_extra_msa != 0 || args->dims->N_msa != 2u) return TC2_ERR_INVALID_ARG;
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_OPM_BF16, kOpmBytes, &w_base);
  if (st != TC2_OK) return st;
  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t T_u64 = L_u64 * L_u64;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t z_bytes = T_u64 * kCz * 2ULL;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t inv_bytes = T_u64 * 4ULL;
  const uint64_t proj_elems = M_u64 * kCo;
  const uint64_t proj_bytes = proj_elems * 2ULL;
  if (args->add_residual > 1u || args->cotangent.add_dz > 1u) return TC2_ERR_INVALID_ARG;
  const bool has_dz_in = (args->dz_in.ptr != nullptr);
  if (!validate_dense_bf16(args->m_in, M_u64, kCm) ||
      !validate_dense_bf16(args->dz_out, T_u64, kCz) ||
      !validate_dense_bf16(args->dm_in, M_u64, kCm) ||
      (has_dz_in && !validate_dense_bf16(args->dz_in, T_u64, kCz)) ||
      !validate_inv_norm_view(args->opm_inv_norm, L_u64)) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((dz_out_b_ptr != nullptr && (dz_out_b_bytes < z_bytes || !ptr_aligned(dz_out_b_ptr, 16ULL) || !span_valid(dz_out_b_ptr, z_bytes))) ||
      (dm_res_add_ptr != nullptr && (dm_res_add_bytes < m_bytes || !ptr_aligned(dm_res_add_ptr, 16ULL) || !span_valid(dm_res_add_ptr, m_bytes)))) {
    return TC2_ERR_INVALID_ARG;
  }
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;
  __nv_bfloat16* L_buf = nullptr;
  __nv_bfloat16* R_buf = nullptr;
  if (args->tape != nullptr) {
    void* lp = nullptr;
    void* rp = nullptr;
    st = validate_tape_slice(args->ctx, args->tape->opm_left_proj, proj_bytes, TC2_CACHE_ALIGN, &lp);
    if (st != TC2_OK) return st;
    st = validate_tape_slice(args->ctx, args->tape->opm_right_proj, proj_bytes, TC2_CACHE_ALIGN, &rp);
    if (st != TC2_OK) return st;
    if ((lp != nullptr) != (rp != nullptr)) return TC2_ERR_INVALID_ARG;
    L_buf = static_cast<__nv_bfloat16*>(lp);
    R_buf = static_cast<__nv_bfloat16*>(rp);
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  const MemRange wr[] = {
      {args->dm_in.ptr, m_bytes},
      {args->dz_in.ptr, z_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange rd[] = {
      {args->m_in.ptr, m_bytes},
      {args->dz_out.ptr, z_bytes},
      {dz_out_b_ptr, z_bytes},
      {dm_res_add_ptr, m_bytes},
      {L_buf, proj_bytes},
      {R_buf, proj_bytes},
      {args->opm_inv_norm.ptr, inv_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kOpmBytes},
      tape_span(args->ctx),
  };
  if (has_any_overlap(wr, 4, rd, 11) || ranges_overlap(L_buf, proj_bytes, R_buf, proj_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }

  ScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);
  const bool have_tape_lr = (L_buf != nullptr && R_buf != nullptr);
  if (!have_tape_lr) {
    if (!sb.alloc(proj_elems, &L_buf) || !sb.alloc(proj_elems, &R_buf)) return TC2_ERR_OOM;
  }
  const uint64_t t_elems = S_u64 * kCo * L_u64 * kCz;
  __nv_bfloat16 *T_buf = nullptr, *dT_j = nullptr;
  float *dL_f32 = nullptr, *dR = nullptr;
  if (!sb.alloc(t_elems, &T_buf) || !sb.alloc(t_elems, &dT_j) ||
      !sb.alloc(proj_elems, &dL_f32) || !sb.alloc(proj_elems, &dR)) {
    return TC2_ERR_OOM;
  }
  const int L = static_cast<int>(L_u64);
  const int S = 2;
  const OpmWeights w = unpack_opm_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  if (!have_tape_lr) {
    dim3 glr(static_cast<unsigned>((L + 7) / 8), 4u);
    opm_ln_lr_fwd_s2_fast_kernel<<<glr, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), L_buf, R_buf,
        w.ln_scale, w.ln_offset, w.w_l, w.w_r, w.b_l, w.b_r, seq_m, msa_m, L, args->eps);
  }
  dim3 grw(static_cast<unsigned>((S * L + 31) / 32), static_cast<unsigned>(kCo));
  opm_r_times_w_factored_kernel<<<grw, 128, 0, stream>>>(
      R_buf, w.w_out, T_buf, seq_m, msa_m, S, L);
  const uint64_t dl_dr_span =
      static_cast<uint64_t>(reinterpret_cast<uint8_t*>(dR) - reinterpret_cast<uint8_t*>(dL_f32)) +
      proj_elems * sizeof(float);
  if (cudaMemsetAsync(dL_f32, 0, static_cast<size_t>(dl_dr_span), stream) != cudaSuccess) {
    return TC2_ERR_CUDA;
  }
  const bool use_inv = (args->opm_inv_norm.ptr != nullptr);
  const float* inv_p = static_cast<const float*>(args->opm_inv_norm.ptr);
  const bool add_res = (args->add_residual != 0);
  const bool add_dz = (args->cotangent.add_dz != 0);
  bool launched_bwd = false;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
  if (opm_sm90a::enabled()) {
    const Tc2Status st90 = opm_sm90a::launch_bwd_dual_s2(
        stream, L_buf, T_buf,
        static_cast<const __nv_bfloat16*>(args->dz_out.ptr),
        static_cast<const __nv_bfloat16*>(dz_out_b_ptr),
        has_dz_in ? static_cast<__nv_bfloat16*>(args->dz_in.ptr) : nullptr,
        inv_p, seq_m, msa_m, dL_f32, dT_j, L,
        has_dz_in, dz_out_b_ptr != nullptr, use_inv, add_res, add_dz);
    if (st90 == TC2_OK) launched_bwd = true;
    else if (st90 != TC2_ERR_INVALID_ARG) return st90;
  }
#endif
  if (!launched_bwd && has_dz_in) {
    if (dz_out_b_ptr != nullptr) {
      opm_fused_bwd_s_flat_dual_kernel<2, true, true><<<static_cast<unsigned>(L), 128, 0, stream>>>(
          L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->dz_out.ptr),
          static_cast<const __nv_bfloat16*>(dz_out_b_ptr),
          static_cast<__nv_bfloat16*>(args->dz_in.ptr), inv_p, seq_m, msa_m,
          dL_f32, dT_j, L, use_inv, add_res, add_dz);
    } else {
      opm_fused_bwd_s_flat_dual_kernel<2, true, false><<<static_cast<unsigned>(L), 128, 0, stream>>>(
          L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->dz_out.ptr), nullptr,
          static_cast<__nv_bfloat16*>(args->dz_in.ptr), inv_p, seq_m, msa_m,
          dL_f32, dT_j, L, use_inv, add_res, add_dz);
    }
  } else if (!launched_bwd) {
    if (dz_out_b_ptr != nullptr) {
      opm_fused_bwd_s_flat_dual_kernel<2, false, true><<<static_cast<unsigned>(L), 128, 0, stream>>>(
          L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->dz_out.ptr),
          static_cast<const __nv_bfloat16*>(dz_out_b_ptr), nullptr, inv_p, seq_m, msa_m,
          dL_f32, dT_j, L, use_inv, add_res, add_dz);
    } else {
      opm_fused_bwd_s_flat_dual_kernel<2, false, false><<<static_cast<unsigned>(L), 128, 0, stream>>>(
          L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->dz_out.ptr), nullptr,
          nullptr, inv_p, seq_m, msa_m, dL_f32, dT_j, L, use_inv, add_res, add_dz);
    }
  }
  dim3 gdr(static_cast<unsigned>((L + 15) / 16), static_cast<unsigned>(S * 4));
  opm_bwd_dr_mma_kernel<<<gdr, 128, 0, stream>>>(dT_j, w.w_out, seq_m, msa_m, dR, S, L);
  if (dm_res_add_ptr != nullptr) {
    opm_bwd_dm_mma_dual_kernel<true><<<static_cast<unsigned>((S * L + 15) / 16), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), dL_f32, dR, w.ln_scale,
        w.w_l, w.w_r, static_cast<const __nv_bfloat16*>(dm_res_add_ptr),
        seq_m, msa_m, static_cast<__nv_bfloat16*>(args->dm_in.ptr), S, L, args->eps);
  } else {
    opm_bwd_dm_mma_dual_kernel<false><<<static_cast<unsigned>((S * L + 15) / 16), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), dL_f32, dR, w.ln_scale,
        w.w_l, w.w_r, nullptr, seq_m, msa_m,
        static_cast<__nv_bfloat16*>(args->dm_in.ptr), S, L, args->eps);
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

// W7-A4: Fused S=2 MC2 -> MT Forward (1 launch, 0 O_out, 0 y_f32, 0 atomics, 0 memsets!).
Tc2Status msa_col_trans_fwd_s2_native(
    const Tc2MsaColFwdArgs* col_args,
    const Tc2MsaTransFwdArgs* trans_args) {
  if (!col_args || !trans_args || !col_args->ctx || !col_args->dims ||
      !col_args->weights || !trans_args->weights) {
    return TC2_ERR_INVALID_ARG;
  }
  if (col_args->is_global != 0 || col_args->dims->N_msa != 2u ||
      col_args->add_residual > 1u || trans_args->add_residual > 1u ||
      trans_args->save_for_bwd > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  Tc2Status st = validate_common_dims_and_masks(col_args->dims, col_args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* mc_wb = nullptr;
  const uint8_t* mt_wb = nullptr;
  st = validate_weight_desc(col_args->ctx, col_args->weights, TC2_WLAYOUT_MSA_COL_BF16, kMsaColBytes, &mc_wb);
  if (st != TC2_OK) return st;
  st = validate_weight_desc(col_args->ctx, trans_args->weights, TC2_WLAYOUT_MSA_TRANS_BF16, kMsaTransBytes, &mt_wb);
  if (st != TC2_OK) return st;
  const uint64_t L_u64 = col_args->dims->L;
  const uint64_t M_u64 = 2ULL * L_u64;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t mask_bytes = M_u64 * kMsaMaskWords * sizeof(uint32_t);
  if (!validate_dense_bf16(col_args->m_in, M_u64, kCm) ||
      !validate_dense_bf16(col_args->m_out, M_u64, kCm) ||
      !validate_dense_bf16(trans_args->m_out, M_u64, kCm)) {
    return TC2_ERR_INVALID_ARG;
  }
  uint32_t* relu_mask = nullptr;
  if (trans_args->save_for_bwd != 0 && trans_args->tape != nullptr) {
    void* mp = nullptr;
    st = validate_tape_slice(col_args->ctx, trans_args->tape->msa_trans_relu_1bit, mask_bytes, TC2_CACHE_ALIGN, &mp);
    if (st != TC2_OK) return st;
    relu_mask = static_cast<uint32_t*>(mp);
  }
  const Tc2TapeSlice auth_trans = col_args->tape ? col_args->tape->msa_trans_in : Tc2TapeSlice{0, 0};
  if (!is_authorized_tape_out(col_args->ctx, col_args->tape, auth_trans, col_args->m_out.ptr, m_bytes, kAuthMsaTransIn)) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2TapeSlice auth_opm = trans_args->tape ? trans_args->tape->opm_in : Tc2TapeSlice{0, 0};
  if (!is_authorized_tape_out(col_args->ctx, trans_args->tape, auth_opm, trans_args->m_out.ptr, m_bytes, kAuthOpmIn)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = col_args->masks ? col_args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = col_args->masks ? col_args->masks->msa_mask_u8 : nullptr;
  const MemRange wr[] = {
      {col_args->m_out.ptr, m_bytes},
      {trans_args->m_out.ptr, m_bytes},
      {relu_mask, mask_bytes},
  };
  const MemRange rd[] = {
      {col_args->m_in.ptr, m_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {mc_wb, kMsaColBytes},
      {mt_wb, kMsaTransBytes},
  };
  if (has_any_overlap(wr, 3, rd, 5)) return TC2_ERR_INVALID_ARG;

  const int L = static_cast<int>(L_u64);
  const MsaColWeights mc_w = unpack_msa_col_weights(col_args->ctx->weight_slab_base, col_args->weights->offset);
  const MsaTransWeights mt_w = unpack_msa_trans_weights(col_args->ctx->weight_slab_base, trans_args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(col_args->ctx->stream);
  const unsigned g_i = static_cast<unsigned>((L + 7) / 8);
  if (relu_mask != nullptr) {
    mc2_mt_fused_fwd_s2_kernel<true><<<g_i, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(col_args->m_in.ptr),
        mc_w.ln_m_scale, mc_w.ln_m_offset, mc_w.w_q, mc_w.gating_b, mc_w.w_o, mc_w.b_o,
        static_cast<__nv_bfloat16*>(col_args->m_out.ptr),
        mt_w.ln_scale, mt_w.ln_offset, mt_w.w1, mt_w.b1, mt_w.w2, mt_w.b2,
        static_cast<__nv_bfloat16*>(trans_args->m_out.ptr), relu_mask,
        seq_m, msa_m, L, col_args->eps, trans_args->eps,
        col_args->add_residual != 0, trans_args->add_residual != 0);
  } else {
    mc2_mt_fused_fwd_s2_kernel<false><<<g_i, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(col_args->m_in.ptr),
        mc_w.ln_m_scale, mc_w.ln_m_offset, mc_w.w_q, mc_w.gating_b, mc_w.w_o, mc_w.b_o,
        static_cast<__nv_bfloat16*>(col_args->m_out.ptr),
        mt_w.ln_scale, mt_w.ln_offset, mt_w.w1, mt_w.b1, mt_w.w2, mt_w.b2,
        static_cast<__nv_bfloat16*>(trans_args->m_out.ptr), nullptr,
        seq_m, msa_m, L, col_args->eps, trans_args->eps,
        col_args->add_residual != 0, trans_args->add_residual != 0);
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

// W7-A4: Fused S=2 MT -> MC2 Backward (1 launch, 0 dmn_f32, 0 dm2 HBM, 0 atomics, 0 memsets!).
Tc2Status msa_trans_col_bwd_s2_native(
    const Tc2MsaTransBwdArgs* trans_args,
    const Tc2MsaColBwdArgs* col_args) {
  if (!trans_args || !col_args || !trans_args->ctx || !trans_args->dims ||
      !trans_args->weights || !trans_args->tape || !col_args->weights) {
    return TC2_ERR_INVALID_ARG;
  }
  if (col_args->is_global != 0 || trans_args->dims->N_msa != 2u ||
      trans_args->add_residual > 1u || col_args->add_residual > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  Tc2Status st = validate_common_dims_and_masks(trans_args->dims, trans_args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* mt_wb = nullptr;
  const uint8_t* mc_wb = nullptr;
  st = validate_weight_desc(trans_args->ctx, trans_args->weights, TC2_WLAYOUT_MSA_TRANS_BF16, kMsaTransBytes, &mt_wb);
  if (st != TC2_OK) return st;
  st = validate_weight_desc(trans_args->ctx, col_args->weights, TC2_WLAYOUT_MSA_COL_BF16, kMsaColBytes, &mc_wb);
  if (st != TC2_OK) return st;
  const uint64_t L_u64 = trans_args->dims->L;
  const uint64_t M_u64 = 2ULL * L_u64;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t mask_bytes = M_u64 * kMsaMaskWords * sizeof(uint32_t);
  if (!validate_dense_bf16(trans_args->m_in, M_u64, kCm) ||
      !validate_dense_bf16(trans_args->dm_out, M_u64, kCm) ||
      !validate_dense_bf16(col_args->m_in, M_u64, kCm) ||
      !validate_dense_bf16(col_args->dm_in, M_u64, kCm)) {
    return TC2_ERR_INVALID_ARG;
  }
  void* mask_ptr = nullptr;
  st = validate_tape_slice(trans_args->ctx, trans_args->tape->msa_trans_relu_1bit, mask_bytes, TC2_CACHE_ALIGN, &mask_ptr);
  if (st != TC2_OK || mask_ptr == nullptr) return (st != TC2_OK) ? st : TC2_ERR_INVALID_ARG;
  const uint8_t* seq_m = trans_args->masks ? trans_args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = trans_args->masks ? trans_args->masks->msa_mask_u8 : nullptr;
  const MemRange wr[] = {{col_args->dm_in.ptr, m_bytes}};
  const MemRange rd[] = {
      {trans_args->m_in.ptr, m_bytes},
      {trans_args->dm_out.ptr, m_bytes},
      {col_args->m_in.ptr, m_bytes},
      {mask_ptr, mask_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {mt_wb, kMsaTransBytes},
      {mc_wb, kMsaColBytes},
      tape_span(trans_args->ctx),
  };
  if (has_any_overlap(wr, 1, rd, 9)) return TC2_ERR_INVALID_ARG;

  const int L = static_cast<int>(L_u64);
  const MsaTransWeights mt_w = unpack_msa_trans_weights(trans_args->ctx->weight_slab_base, trans_args->weights->offset);
  const MsaColWeights mc_w = unpack_msa_col_weights(trans_args->ctx->weight_slab_base, col_args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(trans_args->ctx->stream);
  const unsigned g_i = static_cast<unsigned>((L + 7) / 8);
  mt_mc2_fused_bwd_s2_kernel<<<g_i, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(trans_args->m_in.ptr),
      static_cast<const __nv_bfloat16*>(trans_args->dm_out.ptr),
      mt_w.ln_scale, mt_w.w1, mt_w.w2, static_cast<const uint32_t*>(mask_ptr),
      static_cast<const __nv_bfloat16*>(col_args->m_in.ptr),
      mc_w.ln_m_scale, mc_w.ln_m_offset, mc_w.w_q, mc_w.w_o, mc_w.gating_b,
      static_cast<__nv_bfloat16*>(col_args->dm_in.ptr),
      seq_m, msa_m, L, trans_args->eps, col_args->eps,
      trans_args->add_residual != 0, col_args->add_residual != 0);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status opm_bwd_native(const Tc2OpmBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_OPM_BF16, kOpmBytes, &w_base);
  if (st != TC2_OK) return st;
  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t T_u64 = L_u64 * L_u64;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t z_bytes = T_u64 * kCz * 2ULL;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t inv_bytes = T_u64 * 4ULL;
  const uint64_t proj_elems = M_u64 * kCo;
  const uint64_t proj_bytes = proj_elems * 2ULL;

  if (args->add_residual > 1u || args->cotangent.add_dz > 1u || args->dims->empty_extra_msa > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool has_dz_in = (args->dz_in.ptr != nullptr);
  if (!validate_dense_bf16(args->dz_out, T_u64, kCz) ||
      !validate_dense_bf16(args->dm_in, M_u64, kCm) ||
      (has_dz_in && !validate_dense_bf16(args->dz_in, T_u64, kCz)) ||
      !validate_inv_norm_view(args->opm_inv_norm, L_u64)) {
    return TC2_ERR_INVALID_ARG;
  }

  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  if (args->ctx->tape_base != nullptr && args->ctx->tape_bytes > 0 &&
      !span_valid(args->ctx->tape_base, args->ctx->tape_bytes)) {
    return TC2_ERR_OVERFLOW;
  }
  const MemRange opm_be_w[] = {
      {args->dm_in.ptr, m_bytes},
      {args->dz_in.ptr, z_bytes},
  };
  const MemRange opm_be_r[] = {
      {args->dz_out.ptr, z_bytes},
      {args->opm_inv_norm.ptr, inv_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kOpmBytes},
      tape_span(args->ctx),
  };
  if (has_any_overlap(opm_be_w, 2, opm_be_r, 6)) return TC2_ERR_INVALID_ARG;

  const int L = static_cast<int>(L_u64);
  const int S = static_cast<int>(S_u64);
  const bool add_res = (args->add_residual != 0);
  const bool add_dz = (args->cotangent.add_dz != 0);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  const OpmWeights w = unpack_opm_weights(args->ctx->weight_slab_base, args->weights->offset);

  if (args->dims->empty_extra_msa != 0) {
    if (has_dz_in) {
      opm_bwd_prep_g_and_dz_kernel<false, true><<<static_cast<unsigned>((T_u64 + 7) / 8), 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->dz_out.ptr), nullptr, seq_m, msa_m,
          nullptr, static_cast<__nv_bfloat16*>(args->dz_in.ptr), S, L, false, add_res, add_dz);
    }
    cudaMemsetAsync(args->dm_in.ptr, 0, static_cast<size_t>(m_bytes), stream);
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }

  if (!validate_dense_bf16(args->m_in, M_u64, kCm)) return TC2_ERR_INVALID_ARG;
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;

  __nv_bfloat16* L_buf = nullptr;
  __nv_bfloat16* R_buf = nullptr;
  if (args->tape != nullptr) {
    void* lp = nullptr;
    void* rp = nullptr;
    st = validate_tape_slice(args->ctx, args->tape->opm_left_proj, proj_bytes, TC2_CACHE_ALIGN, &lp);
    if (st != TC2_OK) return st;
    st = validate_tape_slice(args->ctx, args->tape->opm_right_proj, proj_bytes, TC2_CACHE_ALIGN, &rp);
    if (st != TC2_OK) return st;
    if ((lp != nullptr) != (rp != nullptr)) return TC2_ERR_INVALID_ARG;
    L_buf = static_cast<__nv_bfloat16*>(lp);
    R_buf = static_cast<__nv_bfloat16*>(rp);
  }
  const MemRange opm_b_w[] = {
      {args->dm_in.ptr, m_bytes},
      {args->dz_in.ptr, z_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange opm_b_r[] = {
      {args->m_in.ptr, m_bytes},
      {args->dz_out.ptr, z_bytes},
      {L_buf, proj_bytes},
      {R_buf, proj_bytes},
      {args->opm_inv_norm.ptr, inv_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kOpmBytes},
      tape_span(args->ctx),
  };
  if (has_any_overlap(opm_b_w, 4, opm_b_r, 9) ||
      ranges_overlap(L_buf, proj_bytes, R_buf, proj_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }

  ScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);
  const bool have_tape_lr = (L_buf != nullptr && R_buf != nullptr);
  if (!have_tape_lr) {
    if (!sb.alloc(proj_elems, &L_buf) || !sb.alloc(proj_elems, &R_buf)) return TC2_ERR_OOM;
  }
  const uint64_t t_elems = S_u64 * kCo * L_u64 * kCz;
  const uint64_t g_elems = T_u64 * kCz;
  const bool use_inv = (args->opm_inv_norm.ptr != nullptr);
  const float* inv_p = static_cast<const float*>(args->opm_inv_norm.ptr);
  const int dev = static_cast<int>(args->ctx->device_ordinal);

  // Thread-safe arch dispatch from validated ctx->arch_id (no static device cache).
  const bool is_sm90 = (args->ctx->arch_id == TC2_ARCH_SM90A);
  const bool use_factored = env_flag_default_on("TC2_OPM_USE_FACTORED");
  const bool use_hopper_fused_bwd = env_flag_default_on("TC2_OPM_BWD_HOPPER_FUSED");
  if (S <= 2 && (!is_sm90 || use_hopper_fused_bwd)) {
    __nv_bfloat16 *T_buf = nullptr, *dT_j = nullptr;
    float *dL_f32 = nullptr, *dR = nullptr;
    if (!sb.alloc(t_elems, &T_buf) || !sb.alloc(t_elems, &dT_j) ||
        !sb.alloc(proj_elems, &dL_f32) || !sb.alloc(proj_elems, &dR)) {
      return TC2_ERR_OOM;
    }
    if (!have_tape_lr) {
      if (S == 2 && env_flag_default_on("TC2_W7_A4_FAST")) {
        dim3 glr(static_cast<unsigned>((L + 7) / 8), 4u);
        opm_ln_lr_fwd_s2_fast_kernel<<<glr, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args->m_in.ptr), L_buf, R_buf,
            w.ln_scale, w.ln_offset, w.w_l, w.w_r, w.b_l, w.b_r, seq_m, msa_m, L, args->eps);
      } else {
        opm_ln_lr_fwd_mma_kernel<<<static_cast<unsigned>((S * L + 15) / 16), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args->m_in.ptr), L_buf, R_buf,
            w.ln_scale, w.ln_offset, w.w_l, w.w_r, w.b_l, w.b_r, seq_m, msa_m, S, L, args->eps);
      }
    }
    if (use_factored) {
      dim3 grw(static_cast<unsigned>((S * L + 31) / 32), static_cast<unsigned>(kCo));
      opm_r_times_w_factored_kernel<<<grw, 128, 0, stream>>>(
          R_buf, w.w_out, T_buf, seq_m, msa_m, S, L);
    } else {
      tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
      cublasHandle_t cub = ch.get();
      if (!cub) return TC2_ERR_CAPTURE_UNSAFE;
      for (int s = 0; s < S; ++s) {
        if (cublas_rm_strided_gemm_bf16(
                cub, false, false, L, kCz, kCo,
                R_buf + static_cast<int64_t>(s) * L * kCo, kCo, 0,
                w.w_out, kCz, kCo * kCz,
                T_buf + static_cast<int64_t>(s) * kCo * L * kCz, kCz, static_cast<int64_t>(L) * kCz,
                kCo, 0.0f) != CUBLAS_STATUS_SUCCESS) {
          return TC2_ERR_CUDA;
        }
      }
    }
    const uint64_t dl_dr_span =
        static_cast<uint64_t>(reinterpret_cast<uint8_t*>(dR) - reinterpret_cast<uint8_t*>(dL_f32)) +
        proj_elems * sizeof(float);
    if (cudaMemsetAsync(dL_f32, 0, static_cast<size_t>(dl_dr_span), stream) != cudaSuccess) {
      return TC2_ERR_CUDA;
    }
    if (use_factored) {
      bool launched_bwd = false;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
      if (S == 2 && opm_sm90a::enabled()) {
        const Tc2Status st90 = opm_sm90a::launch_bwd_dual_s2(
            stream, L_buf, T_buf,
            static_cast<const __nv_bfloat16*>(args->dz_out.ptr), nullptr,
            has_dz_in ? static_cast<__nv_bfloat16*>(args->dz_in.ptr) : nullptr,
            inv_p, seq_m, msa_m, dL_f32, dT_j, L,
            has_dz_in, false, use_inv, add_res, add_dz);
        if (st90 == TC2_OK) launched_bwd = true;
        else if (st90 != TC2_ERR_INVALID_ARG) return st90;
      }
#endif
      if (!launched_bwd && S == 2 && env_flag_default_on("TC2_W7_A4_FAST")) {
        if (has_dz_in) {
          opm_fused_bwd_s_flat_dual_kernel<2, true, false><<<static_cast<unsigned>(L), 128, 0, stream>>>(
              L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->dz_out.ptr), nullptr,
              static_cast<__nv_bfloat16*>(args->dz_in.ptr), inv_p, seq_m, msa_m,
              dL_f32, dT_j, L, use_inv, add_res, add_dz);
        } else {
          opm_fused_bwd_s_flat_dual_kernel<2, false, false><<<static_cast<unsigned>(L), 128, 0, stream>>>(
              L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->dz_out.ptr), nullptr,
              nullptr, inv_p, seq_m, msa_m, dL_f32, dT_j, L, use_inv, add_res, add_dz);
        }
      } else if (!launched_bwd && S == 1) {
        if (has_dz_in) {
          opm_fused_bwd_s_flat_kernel<1, true><<<static_cast<unsigned>(L), 128, 0, stream>>>(
              L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->dz_out.ptr),
              static_cast<__nv_bfloat16*>(args->dz_in.ptr), inv_p, seq_m, msa_m,
              dL_f32, dT_j, L, use_inv, add_res, add_dz);
        } else {
          opm_fused_bwd_s_flat_kernel<1, false><<<static_cast<unsigned>(L), 128, 0, stream>>>(
              L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->dz_out.ptr),
              nullptr, inv_p, seq_m, msa_m, dL_f32, dT_j, L, use_inv, add_res, add_dz);
        }
      } else if (!launched_bwd) {
        if (has_dz_in) {
          opm_fused_bwd_s_flat_kernel<2, true><<<static_cast<unsigned>(L), 128, 0, stream>>>(
              L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->dz_out.ptr),
              static_cast<__nv_bfloat16*>(args->dz_in.ptr), inv_p, seq_m, msa_m,
              dL_f32, dT_j, L, use_inv, add_res, add_dz);
        } else {
          opm_fused_bwd_s_flat_kernel<2, false><<<static_cast<unsigned>(L), 128, 0, stream>>>(
              L_buf, T_buf, static_cast<const __nv_bfloat16*>(args->dz_out.ptr),
              nullptr, inv_p, seq_m, msa_m, dL_f32, dT_j, L, use_inv, add_res, add_dz);
        }
      }
    } else if (S == 1) {
      if (has_dz_in) {
        opm_fused_bwd_s_kernel<1, true><<<static_cast<unsigned>(L), 128, 0, stream>>>(
            L_buf, T_buf, w.w_out, static_cast<const __nv_bfloat16*>(args->dz_out.ptr),
            static_cast<__nv_bfloat16*>(args->dz_in.ptr), inv_p, seq_m, msa_m,
            dL_f32, dT_j, L, use_inv, add_res, add_dz);
      } else {
        opm_fused_bwd_s_kernel<1, false><<<static_cast<unsigned>(L), 128, 0, stream>>>(
            L_buf, T_buf, w.w_out, static_cast<const __nv_bfloat16*>(args->dz_out.ptr),
            nullptr, inv_p, seq_m, msa_m, dL_f32, dT_j, L, use_inv, add_res, add_dz);
      }
    } else {
      if (has_dz_in) {
        opm_fused_bwd_s_kernel<2, true><<<static_cast<unsigned>(L), 128, 0, stream>>>(
            L_buf, T_buf, w.w_out, static_cast<const __nv_bfloat16*>(args->dz_out.ptr),
            static_cast<__nv_bfloat16*>(args->dz_in.ptr), inv_p, seq_m, msa_m,
            dL_f32, dT_j, L, use_inv, add_res, add_dz);
      } else {
        opm_fused_bwd_s_kernel<2, false><<<static_cast<unsigned>(L), 128, 0, stream>>>(
            L_buf, T_buf, w.w_out, static_cast<const __nv_bfloat16*>(args->dz_out.ptr),
            nullptr, inv_p, seq_m, msa_m, dL_f32, dT_j, L, use_inv, add_res, add_dz);
      }
    }
    dim3 gdr(static_cast<unsigned>((L + 15) / 16), static_cast<unsigned>(S * 4));
    opm_bwd_dr_mma_kernel<<<gdr, 128, 0, stream>>>(dT_j, w.w_out, seq_m, msa_m, dR, S, L);
    opm_bwd_dm_mma_kernel<<<static_cast<unsigned>((S * L + 15) / 16), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), dL_f32, dR, w.ln_scale,
        w.w_l, w.w_r, seq_m, msa_m, static_cast<__nv_bfloat16*>(args->dm_in.ptr), S, L, args->eps);
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }

  // Reuse initially dead dT_buf prefix for R_san (proj_elems <= t_elems, overwritten only after T GEMMs finish!).
  __nv_bfloat16 *L_t = nullptr, *T_buf = nullptr, *dT_buf = nullptr, *g_buf = nullptr;
  float *dL_t = nullptr, *dR = nullptr;
  if (!sb.alloc(proj_elems, &L_t) || !sb.alloc(t_elems, &T_buf) || !sb.alloc(t_elems, &dT_buf) ||
      !sb.alloc(g_elems, &g_buf) || !sb.alloc(proj_elems, &dL_t) || !sb.alloc(proj_elems, &dR)) {
    return TC2_ERR_OOM;
  }
  __nv_bfloat16* R_san = have_tape_lr ? dT_buf : nullptr;

  if (!have_tape_lr) {
    opm_ln_lr_fwd_mma_kernel<<<static_cast<unsigned>((S * L + 15) / 16), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), L_buf, R_buf,
        w.ln_scale, w.ln_offset, w.w_l, w.w_r, w.b_l, w.b_r, seq_m, msa_m, S, L, args->eps);
  }
  opm_pack_lt_kernel<<<static_cast<unsigned>((proj_elems + 255) / 256), 256, 0, stream>>>(
      L_buf, L_t, R_buf, have_tape_lr ? R_san : nullptr, seq_m, msa_m, S, L);
  const __nv_bfloat16* R_use = have_tape_lr ? R_san : R_buf;

  // Single fused pass over dz_out (reads 55 MB ONCE instead of twice at L=464!).
  if (has_dz_in) {
    opm_bwd_prep_g_and_dz_kernel<true, true><<<static_cast<unsigned>((T_u64 + 7) / 8), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->dz_out.ptr), inv_p, seq_m, msa_m,
        g_buf, static_cast<__nv_bfloat16*>(args->dz_in.ptr), S, L, use_inv, add_res, add_dz);
  } else {
    opm_bwd_prep_g_and_dz_kernel<true, false><<<static_cast<unsigned>((T_u64 + 7) / 8), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->dz_out.ptr), inv_p, seq_m, msa_m,
        g_buf, nullptr, S, L, use_inv, add_res, add_dz);
  }

  // Recompute T_buf via cuBLAS strided-batched Tensor-Core GEMMs!
  tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
  cublasHandle_t cub = ch.get();
  if (!cub) return TC2_ERR_CAPTURE_UNSAFE;
  for (int s = 0; s < S; ++s) {
    if (cublas_rm_strided_gemm_bf16(
            cub, false, false, L, kCz, kCo,
            R_use + static_cast<int64_t>(s) * L * kCo, kCo, 0,
            w.w_out, kCz, kCo * kCz,
            T_buf + static_cast<int64_t>(s) * kCo * L * kCz, kCz, static_cast<int64_t>(L) * kCz,
            kCo, 0.0f) != CUBLAS_STATUS_SUCCESS) {
      return TC2_ERR_CUDA;
    }
  }

  // dL_t [L, S*32] (FP32) = g_buf [L, L*128] @ T_buf [S*32, L*128]^T
  if (cublas_rm_gemm_bf16(
          cub, false, true, L, S * kCo, L * kCz,
          g_buf, L * kCz, T_buf, L * kCz, dL_t, CUDA_R_32F, S * kCo, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }
  // dT_buf [S*32, L*128] (BF16) = L_t [L, S*32]^T @ g_buf [L, L*128]
  if (cublas_rm_gemm_bf16(
          cub, true, false, S * kCo, L * kCz, L,
          L_t, S * kCo, g_buf, L * kCz, dT_buf, CUDA_R_16BF, L * kCz, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  opm_bwd_dr_kernel<<<S * L, 128, 0, stream>>>(dT_buf, w.w_out, seq_m, msa_m, dR, S, L);
  opm_bwd_dm_kernel<<<static_cast<unsigned>((S * L + 7) / 8), 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->m_in.ptr), dL_t, dR, w.ln_scale,
      w.w_l, w.w_r, seq_m, msa_m, static_cast<__nv_bfloat16*>(args->dm_in.ptr), S, L, args->eps);

  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status msa_row_fwd_native(const Tc2MsaRowFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_MSA_ROW_BF16, kMsaRowBytes, &w_base);
  if (st != TC2_OK) return st;
  if ((args->keep_u8 != nullptr) != (args->keep_rate_ptr != nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr != nullptr && !ptr_aligned(args->keep_rate_ptr, 4ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->add_residual > 1u || args->save_for_bwd > 1u) return TC2_ERR_INVALID_ARG;
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;

  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t T_u64 = L_u64 * L_u64;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t z_bytes = T_u64 * kCz * 2ULL;
  if (!validate_dense_bf16(args->m_in, M_u64, kCm) ||
      !validate_dense_bf16(args->z_in, T_u64, kCz) ||
      !validate_dense_bf16(args->m_out, M_u64, kCm)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  const Tc2TapeSlice auth_col = args->tape ? args->tape->msa_col_in : Tc2TapeSlice{0, 0};
  if (!is_authorized_tape_out(args->ctx, args->tape, auth_col, args->m_out.ptr, m_bytes, kAuthMsaColIn)) {
    return TC2_ERR_INVALID_ARG;
  }
  const MemRange mr_f_w[] = {
      {args->m_out.ptr, m_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  if (args->keep_u8 != nullptr && !span_valid(args->keep_u8, L_u64 * kCm)) return TC2_ERR_OVERFLOW;
  if (args->keep_rate_ptr != nullptr && !span_valid(args->keep_rate_ptr, 4ULL)) return TC2_ERR_OVERFLOW;
  const MemRange mr_f_r[] = {
      {args->m_in.ptr, m_bytes},
      {args->z_in.ptr, z_bytes},
      {args->keep_u8, L_u64 * kCm},
      {args->keep_rate_ptr, 4ULL},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kMsaRowBytes},
  };
  const MemRange mr_f_nt_w[] = {
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange mr_f_tape_r[] = {tape_span(args->ctx)};
  if (has_any_overlap(mr_f_w, 3, mr_f_r, 7) ||
      has_any_overlap(mr_f_nt_w, 2, mr_f_tape_r, 1)) {
    return TC2_ERR_INVALID_ARG;
  }

  const int L = static_cast<int>(L_u64);
  const int S = static_cast<int>(S_u64);
  const int M = static_cast<int>(M_u64);
  const uint64_t me = M_u64 * kCm;
  const uint64_t pe = static_cast<uint64_t>(kHeads) * T_u64;

  ScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);
  __nv_bfloat16 *mn = nullptr, *qkvg = nullptr, *pb = nullptr, *og = nullptr, *op = nullptr;
  if (!sb.alloc(me, &mn) || !sb.alloc(4ULL * me, &qkvg) || !sb.alloc(pe, &pb) ||
      !sb.alloc(me, &og) || !sb.alloc(me, &op)) {
    return TC2_ERR_OOM;
  }
  __nv_bfloat16* q = qkvg;
  __nv_bfloat16* k = qkvg + me;
  __nv_bfloat16* v = qkvg + 2ULL * me;
  __nv_bfloat16* g = qkvg + 3ULL * me;

  const MsaRowWeights w = unpack_msa_row_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
  cublasHandle_t cub = ch.get();
  if (!cub) return TC2_ERR_CAPTURE_UNSAFE;

  layernorm_bf16_kernel<kCm, true, true><<<(M + 3) / 4, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->m_in.ptr), mn, w.ln_m_scale, w.ln_m_offset,
      seq_m, msa_m, L, M, args->eps);

  dim3 ln_grid(static_cast<unsigned>(L), static_cast<unsigned>(L <= 256 ? 4 : 2));
  pair_ln_proj_bhs_fwd_fast_kernel<<<ln_grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->z_in.ptr), w.ln_z_scale, w.ln_z_offset,
      w.w_feat2d, pb, seq_m, L, args->eps);

  // Single strided-batched Tensor-Core GEMM for all 4 Q, K, V, G projections!
  if (cublas_rm_strided_gemm_bf16(
          cub, false, false, M, kCm, kCm,
          mn, kCm, 0, w.w_q, kCm, kCm * kCm,
          qkvg, kCm, static_cast<int64_t>(me), 4, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  dim3 ga(static_cast<unsigned>((L + 15) / 16), static_cast<unsigned>(S * kHeads));
  if (L <= 256) {
    msa_row_attn_gate_fwd_splitk_kernel<1><<<ga, 256, 0, stream>>>(
        q, k, v, g, w.gating_b, pb, og, seq_m, msa_m, S, L);
  } else if (L <= 512) {
    msa_row_attn_gate_fwd_splitk_kernel<2><<<ga, 256, 0, stream>>>(
        q, k, v, g, w.gating_b, pb, og, seq_m, msa_m, S, L);
  } else if (L <= 768) {
    msa_row_attn_gate_fwd_splitk_kernel<3><<<ga, 256, 0, stream>>>(
        q, k, v, g, w.gating_b, pb, og, seq_m, msa_m, S, L);
  } else {
    msa_row_attn_gate_fwd_splitk_kernel<0><<<ga, 256, 0, stream>>>(
        q, k, v, g, w.gating_b, pb, og, seq_m, msa_m, S, L);
  }

  if (cublas_rm_gemm_bf16(
          cub, false, false, M, kCm, kCm,
          og, kCm, w.w_o, kCm, op, CUDA_R_16BF, kCm, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  msa_row_bias_drop_res_kernel<<<static_cast<unsigned>((me + 255) / 256), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->m_in.ptr), op, w.b_o,
      static_cast<__nv_bfloat16*>(args->m_out.ptr),
      args->keep_u8, args->keep_rate_ptr, seq_m, msa_m, S, L, args->add_residual != 0);

  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status msa_row_bwd_native(const Tc2MsaRowBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_MSA_ROW_BF16, kMsaRowBytes, &w_base);
  if (st != TC2_OK) return st;
  if ((args->keep_u8 != nullptr) != (args->keep_rate_ptr != nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr != nullptr && !ptr_aligned(args->keep_rate_ptr, 4ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->add_residual > 1u || args->cotangent.add_dz > 1u) return TC2_ERR_INVALID_ARG;
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;

  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t T_u64 = L_u64 * L_u64;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t z_bytes = T_u64 * kCz * 2ULL;
  if (!validate_dense_bf16(args->m_in, M_u64, kCm) ||
      !validate_dense_bf16(args->z_in, T_u64, kCz) ||
      !validate_dense_bf16(args->dm_out, M_u64, kCm) ||
      !validate_dense_bf16(args->dm_in, M_u64, kCm) ||
      !validate_dense_bf16(args->dz_in, T_u64, kCz)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  const MemRange mr_b_w[] = {
      {args->dm_in.ptr, m_bytes},
      {args->dz_in.ptr, z_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  if (args->keep_u8 != nullptr && !span_valid(args->keep_u8, L_u64 * kCm)) return TC2_ERR_OVERFLOW;
  if (args->keep_rate_ptr != nullptr && !span_valid(args->keep_rate_ptr, 4ULL)) return TC2_ERR_OVERFLOW;
  const MemRange mr_b_r[] = {
      {args->m_in.ptr, m_bytes},
      {args->z_in.ptr, z_bytes},
      {args->dm_out.ptr, m_bytes},
      {args->keep_u8, L_u64 * kCm},
      {args->keep_rate_ptr, 4ULL},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kMsaRowBytes},
      tape_span(args->ctx),
  };
  if (has_any_overlap(mr_b_w, 4, mr_b_r, 9)) return TC2_ERR_INVALID_ARG;

  const int L = static_cast<int>(L_u64);
  const int S = static_cast<int>(S_u64);
  const int M = static_cast<int>(M_u64);
  const uint64_t me = M_u64 * kCm;
  const uint64_t pe = static_cast<uint64_t>(kHeads) * T_u64;
  const uint64_t spe = S_u64 * pe;

  // Preflight aligned fused vs legacy scratch bytes so callers sized for legacy
  // (e.g. 672 KiB) cleanly fall back instead of OOMing on fused (e.g. 800 KiB).
  uint64_t base_need = 0;
  if (!scratch_add_bytes(&base_need, me, sizeof(__nv_bfloat16)) ||
      !scratch_add_bytes(&base_need, 4ULL * me, sizeof(__nv_bfloat16)) ||
      !scratch_add_bytes(&base_need, 4ULL * me, sizeof(__nv_bfloat16)) ||
      !scratch_add_bytes(&base_need, 4ULL * me, sizeof(__nv_bfloat16)) ||
      !scratch_add_bytes(&base_need, pe, sizeof(__nv_bfloat16)) ||
      !scratch_add_bytes(&base_need, me, sizeof(__nv_bfloat16)) ||
      !scratch_add_bytes(&base_need, me, sizeof(__nv_bfloat16))) {
    return TC2_ERR_OVERFLOW;
  }
  uint64_t fused_need = base_need;
  const bool use_fused_mr_bwd = (L <= 768) &&
      scratch_add_bytes(&fused_need, me, sizeof(float)) &&
      scratch_add_bytes(&fused_need, me, sizeof(float)) &&
      scratch_add_bytes(&fused_need, pe, sizeof(float)) &&
      (args->ctx->scratch_bytes >= fused_need);

  ScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);
  __nv_bfloat16 *mn = nullptr, *qkvg = nullptr, *dqkvg = nullptr, *dmn4 = nullptr;
  __nv_bfloat16 *pb = nullptr, *ddel = nullptr, *dog = nullptr, *P_s = nullptr, *dS_s = nullptr;
  float *dK_f32 = nullptr, *dV_f32 = nullptr, *dB_f32 = nullptr;
  if (!sb.alloc(me, &mn) || !sb.alloc(4ULL * me, &qkvg) || !sb.alloc(4ULL * me, &dqkvg) ||
      !sb.alloc(4ULL * me, &dmn4) || !sb.alloc(pe, &pb) ||
      !sb.alloc(me, &ddel) || !sb.alloc(me, &dog)) {
    return TC2_ERR_OOM;
  }
  if (use_fused_mr_bwd) {
    if (!sb.alloc(me, &dK_f32) || !sb.alloc(me, &dV_f32) || !sb.alloc(pe, &dB_f32)) {
      return TC2_ERR_OOM;
    }
  } else {
    if (!sb.alloc(spe, &P_s) || !sb.alloc(spe, &dS_s)) {
      return TC2_ERR_OOM;
    }
  }
  __nv_bfloat16* q = qkvg; __nv_bfloat16* k = qkvg + me;
  __nv_bfloat16* v = qkvg + 2ULL * me; __nv_bfloat16* g = qkvg + 3ULL * me;
  __nv_bfloat16* dq = dqkvg; __nv_bfloat16* dk = dqkvg + me;
  __nv_bfloat16* dv = dqkvg + 2ULL * me; __nv_bfloat16* dg = dqkvg + 3ULL * me;

  const MsaRowWeights w = unpack_msa_row_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
  cublasHandle_t cub = ch.get();
  if (!cub) return TC2_ERR_CAPTURE_UNSAFE;

  layernorm_bf16_kernel<kCm, true, true><<<(M + 3) / 4, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->m_in.ptr), mn, w.ln_m_scale, w.ln_m_offset,
      seq_m, msa_m, L, M, args->eps);

  dim3 ln_grid(static_cast<unsigned>(L), static_cast<unsigned>(L <= 256 ? 4 : 2));
  pair_ln_proj_bhs_fwd_fast_kernel<<<ln_grid, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->z_in.ptr), w.ln_z_scale, w.ln_z_offset,
      w.w_feat2d, pb, seq_m, L, args->eps);

  if (cublas_rm_strided_gemm_bf16(
          cub, false, false, M, kCm, kCm,
          mn, kCm, 0, w.w_q, kCm, kCm * kCm,
          qkvg, kCm, static_cast<int64_t>(me), 4, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  msa_row_drop_bwd_kernel<<<static_cast<unsigned>((me + 255) / 256), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->dm_out.ptr), ddel,
      args->keep_u8, args->keep_rate_ptr, seq_m, msa_m, S, L);

  if (cublas_rm_gemm_bf16(
          cub, false, true, M, kCm, kCm,
          ddel, kCm, w.w_o, kCm, dog, CUDA_R_16BF, kCm, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  if (use_fused_mr_bwd) {
    const uint64_t span_bytes =
        static_cast<uint64_t>(reinterpret_cast<uint8_t*>(dB_f32) - reinterpret_cast<uint8_t*>(dK_f32)) +
        pe * sizeof(float);
    if (cudaMemsetAsync(dK_f32, 0, static_cast<size_t>(span_bytes), stream) != cudaSuccess) {
      return TC2_ERR_CUDA;
    }
    dim3 ga_f(static_cast<unsigned>((L + 15) / 16), static_cast<unsigned>(S * kHeads));
    if (L <= 256) {
      msa_row_attn_bwd_fused_qkv_kernel<1><<<ga_f, 256, 0, stream>>>(
          q, k, v, g, w.gating_b, pb, dog, dq, dg, dK_f32, dV_f32, dB_f32, seq_m, msa_m, S, L);
    } else if (L <= 512) {
      msa_row_attn_bwd_fused_qkv_kernel<2><<<ga_f, 256, 0, stream>>>(
          q, k, v, g, w.gating_b, pb, dog, dq, dg, dK_f32, dV_f32, dB_f32, seq_m, msa_m, S, L);
    } else {
      msa_row_attn_bwd_fused_qkv_kernel<3><<<ga_f, 256, 0, stream>>>(
          q, k, v, g, w.gating_b, pb, dog, dq, dg, dK_f32, dV_f32, dB_f32, seq_m, msa_m, S, L);
    }
    cast_dkv_f32_to_bf16_kernel<<<static_cast<unsigned>((me / 4 + 255) / 256), 256, 0, stream>>>(
        dK_f32, dV_f32, dk, dv, static_cast<int64_t>(me));
    dim3 ln_bwd_grid(static_cast<unsigned>(L), static_cast<unsigned>(L <= 256 ? 4 : 2));
    pair_ln_proj_bhs_bwd_f32_kernel<<<ln_bwd_grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->z_in.ptr), dB_f32, w.ln_z_scale, w.w_feat2d,
        static_cast<__nv_bfloat16*>(args->dz_in.ptr), seq_m, L, args->eps, args->cotangent.add_dz != 0);
  } else {
    dim3 ga(static_cast<unsigned>((L + 31) / 32), static_cast<unsigned>(S * kHeads));
    msa_row_attn_gate_bwd_q_kernel<<<ga, 64, 0, stream>>>(
        q, k, v, g, w.gating_b, pb, dog, dq, dg, dS_s, P_s, seq_m, msa_m, S, L);
    msa_row_attn_bwd_kv_kernel<<<ga, 64, 0, stream>>>(
        q, g, w.gating_b, dog, dS_s, P_s, dk, dv, seq_m, S, L);
    const unsigned ln_bwd_grid = static_cast<unsigned>((T_u64 + 15) / 16 < 1024 ? (T_u64 + 15) / 16 : 1024);
    pair_ln_proj_bhs_bwd_kernel<<<ln_bwd_grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->z_in.ptr), dS_s, w.ln_z_scale, w.w_feat2d,
        static_cast<__nv_bfloat16*>(args->dz_in.ptr), seq_m, S, L, args->eps, args->cotangent.add_dz != 0);
  }

  // Single strided-batched GEMM for dQ@wq^T, dK@wk^T, dV@wv^T, dG@wg^T -> fused 4-way sum in LN bwd!
  if (cublas_rm_strided_gemm_bf16(
          cub, false, true, M, kCm, kCm,
          dqkvg, kCm, static_cast<int64_t>(me), w.w_q, kCm, kCm * kCm,
          dmn4, kCm, static_cast<int64_t>(me), 4, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  if (args->add_residual != 0) {
    layernorm_bwd_bf16_kernel<kCm, true, false, true, true, 4><<<(M + 3) / 4, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), dmn4,
        static_cast<const __nv_bfloat16*>(args->dm_out.ptr),
        static_cast<__nv_bfloat16*>(args->dm_in.ptr),
        w.ln_m_scale, seq_m, msa_m, L, M, args->eps);
  } else {
    layernorm_bwd_bf16_kernel<kCm, false, false, true, true, 4><<<(M + 3) / 4, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), dmn4, nullptr,
        static_cast<__nv_bfloat16*>(args->dm_in.ptr),
        w.ln_m_scale, seq_m, msa_m, L, M, args->eps);
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status msa_col_fwd_native(const Tc2MsaColFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->is_global != 0) return TC2_ERR_INVALID_ARG;
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_MSA_COL_BF16, kMsaColBytes, &w_base);
  if (st != TC2_OK) return st;
  if (args->add_residual > 1u || args->save_for_bwd > 1u) return TC2_ERR_INVALID_ARG;
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;

  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  if (!validate_dense_bf16(args->m_in, M_u64, kCm) ||
      !validate_dense_bf16(args->m_out, M_u64, kCm)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  const Tc2TapeSlice auth_trans = args->tape ? args->tape->msa_trans_in : Tc2TapeSlice{0, 0};
  if (!is_authorized_tape_out(args->ctx, args->tape, auth_trans, args->m_out.ptr, m_bytes, kAuthMsaTransIn)) {
    return TC2_ERR_INVALID_ARG;
  }
  const MemRange mc_f_w[] = {
      {args->m_out.ptr, m_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange mc_f_r[] = {
      {args->m_in.ptr, m_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kMsaColBytes},
  };
  const MemRange mc_f_nt_w[] = {
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange mc_f_tape_r[] = {tape_span(args->ctx)};
  if (has_any_overlap(mc_f_w, 3, mc_f_r, 4) ||
      has_any_overlap(mc_f_nt_w, 2, mc_f_tape_r, 1)) {
    return TC2_ERR_INVALID_ARG;
  }

  const int L = static_cast<int>(L_u64);
  const int S = static_cast<int>(S_u64);
  const int M = static_cast<int>(M_u64);
  const uint64_t me = M_u64 * kCm;

  const MsaColWeights w = unpack_msa_col_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  ScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);

  // Wire fused S==2 MC2 kernels (BM_i=8 -> 200 CTAs @ L=200, BN=32 -> 200 CTAs, 0 cuBLAS!).
  if (S == 2 && env_flag_default_on("TC2_MSA_USE_FUSED")) {
    __nv_bfloat16* O_buf = nullptr;
    if (!sb.alloc(me, &O_buf)) return TC2_ERR_OOM;
    dim3 gmc(static_cast<unsigned>((L + 7) / 8), static_cast<unsigned>(kHeads));
    mc2_ln_qkvg_attn_fwd_kernel<<<gmc, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr),
        w.ln_m_scale, w.ln_m_offset, w.w_q, w.gating_b, O_buf, seq_m, msa_m, L, args->eps);
    dim3 gmp(static_cast<unsigned>((M + 15) / 16), 8u);
    msa_proj256_bias_res_kernel<true><<<gmp, 128, 0, stream>>>(
        O_buf, w.w_o, w.b_o,
        static_cast<const __nv_bfloat16*>(args->m_in.ptr),
        static_cast<__nv_bfloat16*>(args->m_out.ptr),
        seq_m, msa_m, S, L, M, args->add_residual != 0);
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }

  __nv_bfloat16 *mn = nullptr, *qkvg = nullptr, *o = nullptr, *op = nullptr;
  const int n_proj = (S == 1) ? 2 : 4;
  if (!sb.alloc(me, &mn) || !sb.alloc(static_cast<uint64_t>(n_proj) * me, &qkvg) ||
      !sb.alloc(me, &o) || !sb.alloc(me, &op)) {
    return TC2_ERR_OOM;
  }

  const int dev = static_cast<int>(args->ctx->device_ordinal);
  tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
  cublasHandle_t cub = ch.get();
  if (!cub) return TC2_ERR_CAPTURE_UNSAFE;

  // Apply masked-nonfinite sanitizer across ALL shallow-MSA depths (S=1..8, P0 #8).
  layernorm_bf16_kernel<kCm, true, true><<<(M + 3) / 4, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->m_in.ptr), mn, w.ln_m_scale, w.ln_m_offset,
      seq_m, msa_m, L, M, args->eps);

  const __nv_bfloat16* w_start = (S == 1) ? w.w_v : w.w_q;
  if (cublas_rm_strided_gemm_bf16(
          cub, false, false, M, kCm, kCm,
          mn, kCm, 0, w_start, kCm, kCm * kCm,
          qkvg, kCm, static_cast<int64_t>(me), n_proj, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  if (S == 1) {
    msacol1_gate_fwd_kernel<<<static_cast<unsigned>((me + 255) / 256), 256, 0, stream>>>(
        qkvg, qkvg + me, w.gating_b, o, seq_m, L);
  } else if (S == 2) {
    msacol2_attn_gate_fwd_kernel<<<(L * kHeads + 3) / 4, 128, 0, stream>>>(
        qkvg, qkvg + me, qkvg + 2ULL * me, qkvg + 3ULL * me, w.gating_b, o, seq_m, msa_m, L);
  } else {
    msacol_gen_attn_gate_fwd_kernel<<<(L * kHeads + 3) / 4, 128, 0, stream>>>(
        qkvg, qkvg + me, qkvg + 2ULL * me, qkvg + 3ULL * me, w.gating_b, o, seq_m, msa_m, S, L);
  }

  if (cublas_rm_gemm_bf16(
          cub, false, false, M, kCm, kCm,
          o, kCm, w.w_o, kCm, op, CUDA_R_16BF, kCm, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }
  msa_add_bias_res_kernel<true><<<static_cast<unsigned>((me + 255) / 256), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->m_in.ptr), op, w.b_o,
      static_cast<__nv_bfloat16*>(args->m_out.ptr), seq_m, msa_m, S, L, args->add_residual != 0);

  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status msa_col_bwd_native(const Tc2MsaColBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->is_global != 0) return TC2_ERR_INVALID_ARG;
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_MSA_COL_BF16, kMsaColBytes, &w_base);
  if (st != TC2_OK) return st;
  if (args->add_residual > 1u) return TC2_ERR_INVALID_ARG;
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;

  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  if (!validate_dense_bf16(args->m_in, M_u64, kCm) ||
      !validate_dense_bf16(args->dm_out, M_u64, kCm) ||
      !validate_dense_bf16(args->dm_in, M_u64, kCm)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  const MemRange mc_b_w[] = {
      {args->dm_in.ptr, m_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange mc_b_r[] = {
      {args->m_in.ptr, m_bytes},
      {args->dm_out.ptr, m_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kMsaColBytes},
      tape_span(args->ctx),
  };
  if (has_any_overlap(mc_b_w, 3, mc_b_r, 6)) return TC2_ERR_INVALID_ARG;

  const int L = static_cast<int>(L_u64);
  const int S = static_cast<int>(S_u64);
  const int M = static_cast<int>(M_u64);
  const uint64_t me = M_u64 * kCm;
  const int n_proj = (S == 1) ? 2 : 4;

  const MsaColWeights w = unpack_msa_col_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  ScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);

  // Wire fused S==2 MC2 backward (BM_i=8 -> 200 CTAs @ L=200, deterministic [8,M,256] when scratch allows, 0 cuBLAS!).
  if (S == 2 && env_flag_default_on("TC2_MSA_USE_FUSED")) {
    float* dmn_f32 = nullptr;
    int64_t part_stride = 0;
    if (sb.alloc(8ULL * me, &dmn_f32)) {
      part_stride = static_cast<int64_t>(me);
    } else if (sb.alloc(me, &dmn_f32)) {
      if (cudaMemsetAsync(dmn_f32, 0, static_cast<size_t>(me * sizeof(float)), stream) != cudaSuccess) {
        return TC2_ERR_CUDA;
      }
    }
    if (dmn_f32 != nullptr) {
      dim3 gmc(static_cast<unsigned>((L + 7) / 8), static_cast<unsigned>(kHeads));
      mc2_bwd_fused_kernel<<<gmc, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->m_in.ptr),
          static_cast<const __nv_bfloat16*>(args->dm_out.ptr),
          w.ln_m_scale, w.ln_m_offset, w.w_q, w.w_o, w.gating_b,
          dmn_f32, seq_m, msa_m, L, args->eps, part_stride);
      if (args->add_residual != 0) {
        layernorm_bwd_f32in_256_kernel<true, true, true><<<static_cast<unsigned>((M + 3) / 4), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args->m_in.ptr), dmn_f32,
            static_cast<const __nv_bfloat16*>(args->dm_out.ptr),
            static_cast<__nv_bfloat16*>(args->dm_in.ptr),
            w.ln_m_scale, seq_m, msa_m, L, M, args->eps, part_stride);
      } else {
        layernorm_bwd_f32in_256_kernel<false, true, true><<<static_cast<unsigned>((M + 3) / 4), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args->m_in.ptr), dmn_f32, nullptr,
            static_cast<__nv_bfloat16*>(args->dm_in.ptr),
            w.ln_m_scale, seq_m, msa_m, L, M, args->eps, part_stride);
      }
      return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
    }
  }

  __nv_bfloat16 *mn = nullptr, *qkvg = nullptr, *dqkvg = nullptr, *dmn_b = nullptr, *d_o = nullptr;
  if (!sb.alloc(me, &mn) || !sb.alloc(static_cast<uint64_t>(n_proj) * me, &qkvg) ||
      !sb.alloc(static_cast<uint64_t>(n_proj) * me, &dqkvg) ||
      !sb.alloc(static_cast<uint64_t>(n_proj) * me, &dmn_b) ||
      !sb.alloc(me, &d_o)) {
    return TC2_ERR_OOM;
  }

  const int dev = static_cast<int>(args->ctx->device_ordinal);
  tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
  cublasHandle_t cub = ch.get();
  if (!cub) return TC2_ERR_CAPTURE_UNSAFE;

  layernorm_bf16_kernel<kCm, true, true><<<(M + 3) / 4, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->m_in.ptr), mn, w.ln_m_scale, w.ln_m_offset,
      seq_m, msa_m, L, M, args->eps);

  const __nv_bfloat16* w_start = (S == 1) ? w.w_v : w.w_q;
  if (cublas_rm_strided_gemm_bf16(
          cub, false, false, M, kCm, kCm,
          mn, kCm, 0, w_start, kCm, kCm * kCm,
          qkvg, kCm, static_cast<int64_t>(me), n_proj, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }
  // Zero dead sequence rows & sanitize nonfinite masked rows in dm_out before cuBLAS (reuses dmn_b!).
  sanitize_dm_out_kernel<true><<<static_cast<unsigned>((me + 255) / 256), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->dm_out.ptr), dmn_b, seq_m, msa_m, S, L);
  if (cublas_rm_gemm_bf16(
          cub, false, true, M, kCm, kCm,
          dmn_b, kCm, w.w_o, kCm, d_o, CUDA_R_16BF, kCm, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  if (S == 1) {
    msacol1_gate_bwd_kernel<<<static_cast<unsigned>((me + 255) / 256), 256, 0, stream>>>(
        qkvg, qkvg + me, w.gating_b, d_o, dqkvg, dqkvg + me, seq_m, L);
  } else if (S == 2) {
    msacol2_attn_gate_bwd_kernel<<<(L * kHeads + 3) / 4, 128, 0, stream>>>(
        qkvg, qkvg + me, qkvg + 2ULL * me, qkvg + 3ULL * me, w.gating_b, d_o,
        dqkvg, dqkvg + me, dqkvg + 2ULL * me, dqkvg + 3ULL * me, seq_m, msa_m, L);
  } else {
    msacol_gen_attn_gate_bwd_kernel<<<(L * kHeads + 3) / 4, 128, 0, stream>>>(
        qkvg, qkvg + me, qkvg + 2ULL * me, qkvg + 3ULL * me, w.gating_b, d_o,
        dqkvg, dqkvg + me, dqkvg + 2ULL * me, dqkvg + 3ULL * me, seq_m, msa_m, S, L);
  }

  if (cublas_rm_strided_gemm_bf16(
          cub, false, true, M, kCm, kCm,
          dqkvg, kCm, static_cast<int64_t>(me), w_start, kCm, kCm * kCm,
          dmn_b, kCm, static_cast<int64_t>(me), n_proj, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  if (S == 1) {
    if (args->add_residual != 0) {
      layernorm_bwd_bf16_kernel<kCm, true, false, true, true, 2><<<(M + 3) / 4, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->m_in.ptr), dmn_b,
          static_cast<const __nv_bfloat16*>(args->dm_out.ptr),
          static_cast<__nv_bfloat16*>(args->dm_in.ptr),
          w.ln_m_scale, seq_m, msa_m, L, M, args->eps);
    } else {
      layernorm_bwd_bf16_kernel<kCm, false, false, true, true, 2><<<(M + 3) / 4, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->m_in.ptr), dmn_b, nullptr,
          static_cast<__nv_bfloat16*>(args->dm_in.ptr),
          w.ln_m_scale, seq_m, msa_m, L, M, args->eps);
    }
  } else {
    if (args->add_residual != 0) {
      layernorm_bwd_bf16_kernel<kCm, true, false, true, true, 4><<<(M + 3) / 4, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->m_in.ptr), dmn_b,
          static_cast<const __nv_bfloat16*>(args->dm_out.ptr),
          static_cast<__nv_bfloat16*>(args->dm_in.ptr),
          w.ln_m_scale, seq_m, msa_m, L, M, args->eps);
    } else {
      layernorm_bwd_bf16_kernel<kCm, false, false, true, true, 4><<<(M + 3) / 4, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->m_in.ptr), dmn_b, nullptr,
          static_cast<__nv_bfloat16*>(args->dm_in.ptr),
          w.ln_m_scale, seq_m, msa_m, L, M, args->eps);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status msa_trans_fwd_native(const Tc2MsaTransFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_MSA_TRANS_BF16, kMsaTransBytes, &w_base);
  if (st != TC2_OK) return st;
  if (args->add_residual > 1u || args->save_for_bwd > 1u) return TC2_ERR_INVALID_ARG;
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;

  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t mask_bytes = M_u64 * kMsaMaskWords * sizeof(uint32_t);
  if (!validate_dense_bf16(args->m_in, M_u64, kCm) ||
      !validate_dense_bf16(args->m_out, M_u64, kCm)) {
    return TC2_ERR_INVALID_ARG;
  }

  uint32_t* relu_mask = nullptr;
  if (args->save_for_bwd != 0 && args->tape != nullptr) {
    void* mp = nullptr;
    st = validate_tape_slice(args->ctx, args->tape->msa_trans_relu_1bit, mask_bytes, TC2_CACHE_ALIGN, &mp);
    if (st != TC2_OK) return st;
    relu_mask = static_cast<uint32_t*>(mp);
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const Tc2TapeSlice auth_opm_in = args->tape ? args->tape->opm_in : Tc2TapeSlice{0, 0};
  if (!is_authorized_tape_out(args->ctx, args->tape, auth_opm_in, args->m_out.ptr, m_bytes, kAuthOpmIn)) {
    return TC2_ERR_INVALID_ARG;
  }
  const MemRange mt_f_w[] = {
      {args->m_out.ptr, m_bytes},
      {relu_mask, mask_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange mt_f_r[] = {
      {args->m_in.ptr, m_bytes},
      {seq_m, L_u64},
      {w_base, kMsaTransBytes},
  };
  const MemRange mt_f_nontape_w[] = {
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange mt_f_tape_r[] = {tape_span(args->ctx)};
  if (has_any_overlap(mt_f_w, 4, mt_f_r, 3) ||
      has_any_overlap(mt_f_nontape_w, 2, mt_f_tape_r, 1)) {
    return TC2_ERR_INVALID_ARG;
  }

  const int L = static_cast<int>(L_u64);
  const int S = static_cast<int>(S_u64);
  const int rows = static_cast<int>(M_u64);
  const uint64_t me = M_u64 * kCm;
  const uint64_t he = M_u64 * kMsaH;

  const MsaTransWeights w = unpack_msa_trans_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  ScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);

  // Wire fused H_split=8 MT forward (200 CTAs @ S=2, L=200, deterministic [8,M,256] when scratch allows, 0 cuBLAS!).
  if (S <= 2 && env_flag_default_on("TC2_MSA_USE_FUSED")) {
    float* y_f32 = nullptr;
    int64_t part_stride = 0;
    if (sb.alloc(8ULL * me, &y_f32)) {
      part_stride = static_cast<int64_t>(me);
    } else if (sb.alloc(me, &y_f32)) {
      if (cudaMemsetAsync(y_f32, 0, static_cast<size_t>(me * sizeof(float)), stream) != cudaSuccess) {
        return TC2_ERR_CUDA;
      }
    }
    if (y_f32 != nullptr) {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
      if (S == 2 && part_stride > 0 && L >= 257 && tc2_sb_sm90_enabled()) {
        const Tc2Status st90 = tc2_sb_sm90_mt_fwd(
            stream,
            static_cast<const __nv_bfloat16*>(args->m_in.ptr),
            w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2,
            y_f32, static_cast<__nv_bfloat16*>(args->m_out.ptr),
            relu_mask, seq_m, L, rows, args->eps, args->add_residual != 0, part_stride);
        if (st90 == TC2_OK) return TC2_OK;
        if (st90 != TC2_ERR_INVALID_ARG) return st90;
      }
#endif
      dim3 gmt(static_cast<unsigned>((rows + 15) / 16), 8u);
      if (relu_mask != nullptr) {
        mt_fused_fwd_split_kernel<true><<<gmt, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args->m_in.ptr),
            w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2,
            y_f32, relu_mask, seq_m, L, rows, args->eps, part_stride);
      } else {
        mt_fused_fwd_split_kernel<false><<<gmt, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args->m_in.ptr),
            w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2,
            y_f32, nullptr, seq_m, L, rows, args->eps, part_stride);
      }
      mt_add_bias_res_f32_kernel<<<static_cast<unsigned>((me / 4 + 255) / 256), 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->m_in.ptr), y_f32, w.b2,
          static_cast<__nv_bfloat16*>(args->m_out.ptr), seq_m, L, rows, args->add_residual != 0, part_stride);
      return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
    }
  }

  __nv_bfloat16 *mn = nullptr, *h = nullptr, *op = nullptr;
  if (!sb.alloc(me, &mn) || !sb.alloc(he, &h) || !sb.alloc(me, &op)) return TC2_ERR_OOM;

  const int dev = static_cast<int>(args->ctx->device_ordinal);
  tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
  cublasHandle_t cub = ch.get();
  if (!cub) return TC2_ERR_CAPTURE_UNSAFE;

  layernorm_bf16_kernel<kCm, false, false><<<(rows + 3) / 4, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->m_in.ptr), mn, w.ln_scale, w.ln_offset,
      seq_m, nullptr, L, rows, args->eps);

  if (cublas_rm_gemm_bf16(
          cub, false, false, rows, kMsaH, kCm,
          mn, kCm, w.w1, kMsaH, h, CUDA_R_16BF, kMsaH, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  const uint64_t total_words = M_u64 * kMsaMaskWords;
  const unsigned w_grid = static_cast<unsigned>((total_words + 3) / 4);
  if (relu_mask != nullptr) {
    msa_trans_relu_1bit_fwd_kernel<true><<<w_grid, 128, 0, stream>>>(
        h, w.b1, relu_mask, seq_m, rows, L);
  } else {
    msa_trans_relu_1bit_fwd_kernel<false><<<w_grid, 128, 0, stream>>>(
        h, w.b1, nullptr, seq_m, rows, L);
  }

  if (cublas_rm_gemm_bf16(
          cub, false, false, rows, kCm, kMsaH,
          h, kMsaH, w.w2, kCm, op, CUDA_R_16BF, kCm, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  msa_add_bias_res_kernel<false><<<static_cast<unsigned>((me + 255) / 256), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->m_in.ptr), op, w.b2,
      static_cast<__nv_bfloat16*>(args->m_out.ptr), seq_m, nullptr, S, L, args->add_residual != 0);

  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status msa_trans_bwd_native(const Tc2MsaTransBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  Tc2Status st = validate_common_dims_and_masks(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = validate_weight_desc(args->ctx, args->weights, TC2_WLAYOUT_MSA_TRANS_BF16, kMsaTransBytes, &w_base);
  if (st != TC2_OK) return st;
  if (args->add_residual > 1u) return TC2_ERR_INVALID_ARG;
  st = validate_cublas_ws(args->ctx);
  if (st != TC2_OK) return st;

  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t mask_bytes = M_u64 * kMsaMaskWords * sizeof(uint32_t);
  if (!validate_dense_bf16(args->m_in, M_u64, kCm) ||
      !validate_dense_bf16(args->dm_out, M_u64, kCm) ||
      !validate_dense_bf16(args->dm_in, M_u64, kCm)) {
    return TC2_ERR_INVALID_ARG;
  }
  void* mask_ptr = nullptr;
  st = validate_tape_slice(args->ctx, args->tape->msa_trans_relu_1bit, mask_bytes, TC2_CACHE_ALIGN, &mask_ptr);
  if (st != TC2_OK || mask_ptr == nullptr) return (st != TC2_OK) ? st : TC2_ERR_INVALID_ARG;

  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const MemRange mt_b_w[] = {
      {args->dm_in.ptr, m_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MemRange mt_b_r[] = {
      {args->m_in.ptr, m_bytes},
      {args->dm_out.ptr, m_bytes},
      {mask_ptr, mask_bytes},
      {seq_m, L_u64},
      {w_base, kMsaTransBytes},
      tape_span(args->ctx),
  };
  if (has_any_overlap(mt_b_w, 3, mt_b_r, 6)) return TC2_ERR_INVALID_ARG;

  const int L = static_cast<int>(L_u64);
  const int rows = static_cast<int>(M_u64);
  const uint64_t me = M_u64 * kCm;
  const uint64_t he = M_u64 * kMsaH;

  const MsaTransWeights w = unpack_msa_trans_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  ScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);

  // Wire fused H_split=8 MT backward (200 CTAs @ S=2, L=200, deterministic [8,M,256] when scratch allows, 0 cuBLAS!).
  if (S_u64 <= 2ULL && env_flag_default_on("TC2_MSA_USE_FUSED")) {
    float* dmn_f32 = nullptr;
    int64_t part_stride = 0;
    if (sb.alloc(8ULL * me, &dmn_f32)) {
      part_stride = static_cast<int64_t>(me);
    } else if (sb.alloc(me, &dmn_f32)) {
      if (cudaMemsetAsync(dmn_f32, 0, static_cast<size_t>(me * sizeof(float)), stream) != cudaSuccess) {
        return TC2_ERR_CUDA;
      }
    }
    if (dmn_f32 != nullptr) {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
      if (S_u64 == 2ULL && part_stride > 0 && L >= 257 && tc2_sb_sm90_enabled()) {
        const Tc2Status st90 = tc2_sb_sm90_mt_bwd(
            stream,
            static_cast<const __nv_bfloat16*>(args->m_in.ptr),
            static_cast<const __nv_bfloat16*>(args->dm_out.ptr),
            w.ln_scale, w.w1, w.w2, static_cast<const uint32_t*>(mask_ptr),
            dmn_f32, static_cast<__nv_bfloat16*>(args->dm_in.ptr),
            seq_m, L, rows, args->eps, args->add_residual != 0, part_stride);
        if (st90 == TC2_OK) return TC2_OK;
        if (st90 != TC2_ERR_INVALID_ARG) return st90;
      }
#endif
      dim3 gmt(static_cast<unsigned>((rows + 15) / 16), 8u);
      mt_fused_bwd_split_kernel<<<gmt, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->dm_out.ptr),
          w.w1, w.w2, static_cast<const uint32_t*>(mask_ptr),
          dmn_f32, seq_m, L, rows, part_stride);
      if (args->add_residual != 0) {
        layernorm_bwd_f32in_256_kernel<true, false, false><<<static_cast<unsigned>((rows + 3) / 4), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args->m_in.ptr), dmn_f32,
            static_cast<const __nv_bfloat16*>(args->dm_out.ptr),
            static_cast<__nv_bfloat16*>(args->dm_in.ptr),
            w.ln_scale, seq_m, nullptr, L, rows, args->eps, part_stride);
      } else {
        layernorm_bwd_f32in_256_kernel<false, false, false><<<static_cast<unsigned>((rows + 3) / 4), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args->m_in.ptr), dmn_f32, nullptr,
            static_cast<__nv_bfloat16*>(args->dm_in.ptr),
            w.ln_scale, seq_m, nullptr, L, rows, args->eps, part_stride);
      }
      return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
    }
  }

  __nv_bfloat16 *dh = nullptr, *dmn = nullptr;
  if (!sb.alloc(he, &dh) || !sb.alloc(me, &dmn)) return TC2_ERR_OOM;

  const int dev = static_cast<int>(args->ctx->device_ordinal);
  tc2_fj_runtime::ScopedCublasHandle ch(dev, stream, args->ctx->cublas_ws_ptr);
  cublasHandle_t cub = ch.get();
  if (!cub) return TC2_ERR_CAPTURE_UNSAFE;

  // Zero dead sequence rows in dm_out before cuBLAS contraction (reuses dmn!).
  sanitize_dm_out_kernel<false><<<static_cast<unsigned>((me + 255) / 256), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->dm_out.ptr), dmn, seq_m, nullptr, static_cast<int>(S_u64), L);
  if (cublas_rm_gemm_bf16(
          cub, false, true, rows, kMsaH, kCm,
          dmn, kCm, w.w2, kCm, dh, CUDA_R_16BF, kMsaH, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  const uint64_t total_words = M_u64 * kMsaMaskWords;
  msa_trans_mask_bwd_kernel<<<static_cast<unsigned>((total_words + 3) / 4), 128, 0, stream>>>(
      dh, static_cast<const uint32_t*>(mask_ptr), seq_m, rows, L);

  if (cublas_rm_gemm_bf16(
          cub, false, true, rows, kCm, kMsaH,
          dh, kMsaH, w.w1, kMsaH, dmn, CUDA_R_16BF, kCm, 0.0f) != CUBLAS_STATUS_SUCCESS) {
    return TC2_ERR_CUDA;
  }

  if (args->add_residual != 0) {
    layernorm_bwd_bf16_kernel<kCm, true, false, false, false, 1><<<(rows + 3) / 4, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), dmn,
        static_cast<const __nv_bfloat16*>(args->dm_out.ptr),
        static_cast<__nv_bfloat16*>(args->dm_in.ptr),
        w.ln_scale, seq_m, nullptr, L, rows, args->eps);
  } else {
    layernorm_bwd_bf16_kernel<kCm, false, false, false, false, 1><<<(rows + 3) / 4, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), dmn, nullptr,
        static_cast<__nv_bfloat16*>(args->dm_in.ptr),
        w.ln_scale, seq_m, nullptr, L, rows, args->eps);
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

// ============================================================================
// W5-MXFP8 Target B: Fused Blackwell sm_120a MXFP8 OPM Launcher
//   Supports C_m in {64, 128, 192, 256}, C_opm = 32, C_z in {64, 128, 256, 384, 448, 512}.
//   Strict opt-in precision_mode == 1 (kPrecisionMxFp8F32); native kind::mxf8f6f4 on
//   sm_120a+ with clean pure-FP32 fallback on non-sm_120a GPUs.
//   Performance guard: opmFusedH16K stays OFF on sm_120a.
// ============================================================================
// MxFp8FusedOpmParams and opm_mx_* helpers are declared in msa_opm_mxfp8.hpp.
static_assert(!kOpmMxEnableH16KOnSm120, "Performance guard: opmFusedH16K must stay OFF on sm_120a");

inline int32_t opm_mx_cached_cc(int dev) noexcept {
  static std::atomic<int> s_cc[32]{};
  if (dev < 0 || dev >= 32) return -1;
  const int cached = s_cc[dev].load(std::memory_order_acquire);
  if (cached > 0) return cached;
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return -1;
  }
  const int cc = maj * 10 + minr;
  if (cc > 0) s_cc[dev].store(cc, std::memory_order_release);
  return cc;
}

int32_t launch_mxfp8_prepack_wout(
    uint32_t c_z,
    uint8_t w_out_is_clcrf,
    const void* w_out_bf16,
    uint8_t* w_out_q_dst,
    uint8_t* sw_out_dst,
    int32_t device_ordinal,
    void* stream_v) noexcept {
  if (!opm_mx_is_valid_cz(static_cast<int32_t>(c_z)) || w_out_is_clcrf > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!w_out_bf16 || !w_out_q_dst || !sw_out_dst) return TC2_ERR_INVALID_ARG;
  if (!ptr_aligned(w_out_bf16, 16ULL) || !ptr_aligned(w_out_q_dst, 16ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t w_bf16_bytes = static_cast<uint64_t>(c_z) * 1024ULL * 2ULL;
  const uint64_t w_q_bytes = opm_mx_wout_q_bytes(static_cast<int32_t>(c_z));
  const uint64_t sw_bytes = opm_mx_sw_out_bytes(static_cast<int32_t>(c_z));
  if (ranges_overlap(w_out_q_dst, w_q_bytes, w_out_bf16, w_bf16_bytes) ||
      ranges_overlap(sw_out_dst, sw_bytes, w_out_bf16, w_bf16_bytes) ||
      ranges_overlap(w_out_q_dst, w_q_bytes, sw_out_dst, sw_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
#if defined(__CUDACC__)
  (void)device_ordinal;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  opm_mxfp8_quant_wout_kernel<<<c_z, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(w_out_bf16),
      w_out_q_dst, sw_out_dst, c_z, w_out_is_clcrf);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
#else
  (void)device_ordinal;
  (void)stream_v;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

int32_t launch_mxfp8_fused_opm(
    int32_t precision_mode,
    const MxFp8FusedOpmParams& p,
    int32_t device_ordinal,
    void* stream_v) noexcept {
  if (precision_mode == 0) return TC2_ERR_UNSUPPORTED_ARCH;
  if (precision_mode != 1) return TC2_ERR_INVALID_ARG;
  if (p.S == 0u || p.S > 5120u || p.L == 0u || p.L > 2048u) return TC2_ERR_INVALID_ARG;
  if (!opm_mx_is_valid_cm(static_cast<int32_t>(p.c_m)) ||
      p.c_opm != static_cast<uint32_t>(kOpmMxC) ||
      !opm_mx_is_valid_cz(static_cast<int32_t>(p.c_z))) {
    return TC2_ERR_INVALID_ARG;
  }
  if (p.norm_kind > 2u || p.norm_has_scale > 1u || p.norm_has_offset > 1u ||
      p.w_out_cache_valid > 1u || p.w_out_is_clcrf > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  if (p.norm_kind == 1u && p.norm_has_offset != 0u) return TC2_ERR_INVALID_ARG;
  if (p.norm_kind == 2u && (p.norm_has_scale != 0u || p.norm_has_offset != 0u)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!std::isfinite(p.eps) || p.eps <= 0.0f) return TC2_ERR_INVALID_ARG;
  // Reject half-supplied pre-quantized or cache pointer pairs.
  if ((p.w_out_q != nullptr) != (p.sw_out != nullptr)) return TC2_ERR_INVALID_ARG;
  if ((p.w_out_q_cache != nullptr) != (p.sw_out_cache != nullptr)) return TC2_ERR_INVALID_ARG;
  const bool has_preq_wout = (p.w_out_q != nullptr && p.sw_out != nullptr);
  const bool has_wout_cache = !has_preq_wout && (p.w_out_q_cache != nullptr && p.sw_out_cache != nullptr);
  const bool reuse_cached_wout = has_wout_cache && (p.w_out_cache_valid != 0u);
  const bool need_wout_quant_launch = !has_preq_wout && !reuse_cached_wout;
  if (!p.m_in || !p.w_l || !p.w_r || !p.z_out || (p.add_res && !p.z_in)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (need_wout_quant_launch && !p.w_out_bf16) return TC2_ERR_INVALID_ARG;
  if (!ptr_aligned(p.m_in, 16ULL) || !ptr_aligned(p.w_l, 16ULL) || !ptr_aligned(p.w_r, 16ULL) ||
      !ptr_aligned(p.z_out, 16ULL) || (p.z_in && !ptr_aligned(p.z_in, 16ULL)) ||
      (p.w_out_q && !ptr_aligned(p.w_out_q, 16ULL)) ||
      (p.w_out_q_cache && !ptr_aligned(p.w_out_q_cache, 16ULL)) ||
      (p.w_out_bf16 && !ptr_aligned(p.w_out_bf16, 16ULL)) ||
      !ptr_aligned(p.scratch, 256ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool need_wout_q_scratch = !has_preq_wout && !has_wout_cache;
  uint64_t req_scratch = 0ULL;
  if (!opm_mx_scratch_bytes(p.S, p.L, static_cast<int32_t>(p.c_z), need_wout_q_scratch, &req_scratch)) {
    return TC2_ERR_OVERFLOW;
  }
  if (!p.scratch || p.scratch_bytes < req_scratch) return TC2_ERR_OOM;

  const uint64_t z_bytes = static_cast<uint64_t>(p.L) * p.L * p.c_z * 2ULL;
  if (ranges_overlap(p.scratch, p.scratch_bytes, p.z_out, z_bytes) ||
      (p.z_in && ranges_overlap(p.scratch, p.scratch_bytes, p.z_in, z_bytes))) {
    return TC2_ERR_INVALID_ARG;
  }

  ScratchBump sb(p.scratch, p.scratch_bytes);
  const uint32_t S_pad32 = opm_mx_pad_s32(p.S);
  const uint64_t lc = static_cast<uint64_t>(p.L) * kOpmMxC;
  const uint64_t n_s32 = static_cast<uint64_t>(S_pad32 >> 5);
  uint8_t *a_q = nullptr, *b_q = nullptr, *a_s = nullptr, *b_s = nullptr;
  if (!sb.alloc(lc * S_pad32, &a_q) ||
      !sb.alloc(lc * S_pad32, &b_q) ||
      !sb.alloc(lc * n_s32, &a_s) ||
      !sb.alloc(lc * n_s32, &b_s)) {
    return TC2_ERR_OOM;
  }
  const uint64_t active_ws_bytes = sb.cur;
  const uint64_t w_q_bytes = opm_mx_wout_q_bytes(static_cast<int32_t>(p.c_z));
  const uint64_t sw_bytes = opm_mx_sw_out_bytes(static_cast<int32_t>(p.c_z));
  if (has_preq_wout) {
    if (ranges_overlap(p.scratch, active_ws_bytes, p.w_out_q, w_q_bytes) ||
        ranges_overlap(p.scratch, active_ws_bytes, p.sw_out, sw_bytes)) {
      return TC2_ERR_INVALID_ARG;
    }
  } else if (has_wout_cache) {
    if (ranges_overlap(p.scratch, active_ws_bytes, p.w_out_q_cache, w_q_bytes) ||
        ranges_overlap(p.scratch, active_ws_bytes, p.sw_out_cache, sw_bytes) ||
        ranges_overlap(p.w_out_q_cache, w_q_bytes, p.z_out, z_bytes) ||
        ranges_overlap(p.sw_out_cache, sw_bytes, p.z_out, z_bytes) ||
        (p.z_in && (ranges_overlap(p.w_out_q_cache, w_q_bytes, p.z_in, z_bytes) ||
                    ranges_overlap(p.sw_out_cache, sw_bytes, p.z_in, z_bytes))) ||
        ranges_overlap(p.w_out_q_cache, w_q_bytes, p.sw_out_cache, sw_bytes)) {
      return TC2_ERR_INVALID_ARG;
    }
    if (need_wout_quant_launch &&
        (ranges_overlap(p.w_out_q_cache, w_q_bytes, p.w_out_bf16, w_q_bytes * 2ULL) ||
         ranges_overlap(p.sw_out_cache, sw_bytes, p.w_out_bf16, w_q_bytes * 2ULL))) {
      return TC2_ERR_INVALID_ARG;
    }
  }

  const uint8_t* w_out_q = p.w_out_q;
  const uint8_t* sw_out = p.sw_out;
  uint8_t *w_out_q_dst = nullptr, *sw_out_dst = nullptr;
  if (has_wout_cache) {
    w_out_q_dst = p.w_out_q_cache;
    sw_out_dst = p.sw_out_cache;
    w_out_q = w_out_q_dst;
    sw_out = sw_out_dst;
  } else if (need_wout_q_scratch) {
    if (!sb.alloc(w_q_bytes, &w_out_q_dst) ||
        !sb.alloc(sw_bytes, &sw_out_dst)) {
      return TC2_ERR_OOM;
    }
    w_out_q = w_out_q_dst;
    sw_out = sw_out_dst;
  }

#if defined(__CUDACC__)
  int dev = device_ordinal;
  if (dev < 0) {
    if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  }
  const int32_t cc = opm_mx_cached_cc(dev);
  if (cc < 0) return TC2_ERR_CUDA;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);

  const dim3 g_proj(p.L, static_cast<unsigned>(n_s32), 1u);
  const size_t smem_proj = static_cast<size_t>(opm_mx_smem_bytes_proj(static_cast<int32_t>(p.c_m)));
  opm_mxfp8_proj_quant_kernel<<<g_proj, 256, smem_proj, stream>>>(
      static_cast<const __nv_bfloat16*>(p.m_in), p.ln_s, p.ln_b,
      static_cast<const __nv_bfloat16*>(p.w_l),
      static_cast<const __nv_bfloat16*>(p.w_r),
      p.b_l, p.b_r, p.seq_mask_u8, p.msa_mask_u8,
      a_q, b_q, a_s, b_s,
      p.S, S_pad32, p.L, p.c_m,
      p.norm_kind, p.norm_has_scale, p.norm_has_offset, p.eps);

  if (need_wout_quant_launch) {
    opm_mxfp8_quant_wout_kernel<<<p.c_z, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(p.w_out_bf16),
        w_out_q_dst, sw_out_dst, p.c_z, p.w_out_is_clcrf);
  }

  const bool use_sm120_mxfp8 =
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 120)
      false;
#else
      (cc >= 120);
#endif
  if (use_sm120_mxfp8) {
    const dim3 g_fwd((p.L + 15u) >> 4, p.L, 1u);
    const size_t smem_fwd = static_cast<size_t>(opm_mx_smem_bytes_fwd(static_cast<int32_t>(p.c_z)));
    #define LAUNCH_OPM_MX(CZ) do { \
      opm_mxfp8_fused_fwd_sm120a_kernel<CZ><<<g_fwd, 256, smem_fwd, stream>>>( \
          a_q, b_q, a_s, b_s, w_out_q, sw_out, p.b_out, p.opm_inv_norm, \
          p.seq_mask_u8, p.msa_mask_u8, p.pair_mask_2d, \
          static_cast<const __nv_bfloat16*>(p.z_in), \
          static_cast<__nv_bfloat16*>(p.z_out), \
          p.S, S_pad32, p.L, p.bias_after_mean, p.add_res); \
    } while (0)
    switch (p.c_z) {
      case 64:  LAUNCH_OPM_MX(64); break;
      case 128: LAUNCH_OPM_MX(128); break;
      case 256: LAUNCH_OPM_MX(256); break;
      case 384: LAUNCH_OPM_MX(384); break;
      case 448: LAUNCH_OPM_MX(448); break;
      case 512: LAUNCH_OPM_MX(512); break;
      default: return TC2_ERR_INVALID_ARG;
    }
    #undef LAUNCH_OPM_MX
  } else {
    const dim3 g_fb(p.L, p.L, 1u);
    opm_mxfp8_fallback_fwd_kernel<<<g_fb, 256, 0, stream>>>(
        a_q, b_q, a_s, b_s, w_out_q, sw_out, p.b_out, p.opm_inv_norm,
        p.seq_mask_u8, p.msa_mask_u8, p.pair_mask_2d,
        static_cast<const __nv_bfloat16*>(p.z_in),
        static_cast<__nv_bfloat16*>(p.z_out),
        p.S, S_pad32, p.L, p.c_z, p.bias_after_mean, p.add_res);
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
#else
  (void)a_q; (void)b_q; (void)a_s; (void)b_s; (void)w_out_q; (void)sw_out;
  (void)w_out_q_dst; (void)sw_out_dst; (void)device_ordinal; (void)stream_v;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

}  // namespace tc2::trunk

extern "C" {
__attribute__((weak)) Tc2Status tc2_trunk_fork_dag_prealloc(int dev, Tc2StreamHandle stream);

TC2_EXPORT Tc2Status tc2_trunk_msa_opm_warmup(int dev) {
  int orig_dev = 0;
  if (cudaGetDevice(&orig_dev) != cudaSuccess) return TC2_ERR_CUDA;
  if (dev != orig_dev && cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
  cudaError_t err = tc2_fj_runtime::ScopedCublasHandle::warmup(dev);
  Tc2Status fork_st = TC2_OK;
  if (err == cudaSuccess) {
    cudaFuncAttributes attr{};
    auto touch = [&](auto k) {
      if (err == cudaSuccess) err = cudaFuncGetAttributes(&attr, k);
    };
    touch(tc2::trunk::opm_ln_lr_fwd_s2_fast_kernel);
    touch(tc2::trunk::opm_factor_z_fwd_s2_kernel<true, false>);
    touch(tc2::trunk::opm_factor_z_fwd_s2_kernel<false, false>);
    touch(tc2::trunk::opm_factor_z_fwd_s2_kernel<true, true>);
    touch(tc2::trunk::opm_factor_z_fwd_s2_kernel<false, true>);
    touch(tc2::trunk::opm_factor_z_fwd_mrbias_s2_kernel<true, false>);
    touch(tc2::trunk::opm_factor_z_fwd_mrbias_s2_kernel<false, false>);
    touch(tc2::trunk::opm_factor_z_fwd_mrbias_s2_kernel<true, true>);
    touch(tc2::trunk::opm_factor_z_fwd_mrbias_s2_kernel<false, true>);
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90)
    if (err == cudaSuccess) err = tc2::trunk::opm_sm90a::warmup(dev);
    if (err == cudaSuccess) err = tc2_sb_sm90_warmup(dev);
#endif
    touch(tc2::trunk::opm_fused_bwd_s_flat_dual_kernel<2, true, false>);
    touch(tc2::trunk::opm_fused_bwd_s_flat_dual_kernel<2, true, true>);
    touch(tc2::trunk::opm_fused_bwd_s_flat_dual_kernel<2, false, false>);
    touch(tc2::trunk::opm_fused_bwd_s_flat_dual_kernel<2, false, true>);
    touch(tc2::trunk::opm_bwd_dm_mma_dual_kernel<false>);
    touch(tc2::trunk::opm_bwd_dm_mma_dual_kernel<true>);
    touch(tc2::trunk::mc2_mt_fused_fwd_s2_kernel<false>);
    touch(tc2::trunk::mc2_mt_fused_fwd_s2_kernel<true>);
    touch(tc2::trunk::mt_mc2_fused_bwd_s2_kernel);
  }
  if (err == cudaSuccess && tc2_trunk_fork_dag_prealloc != nullptr) {
    fork_st = tc2_trunk_fork_dag_prealloc(dev, nullptr);
  }
  const cudaError_t r = (dev != orig_dev) ? cudaSetDevice(orig_dev) : cudaSuccess;
  if (err != cudaSuccess) return TC2_ERR_CUDA;
  if (fork_st != TC2_OK) return fork_st;
  return (r == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}
}
