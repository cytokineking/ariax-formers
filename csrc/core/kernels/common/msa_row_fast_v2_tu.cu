// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// W5-MR: Zero-cuBLAS, zero-mutex, zero-atomicAdd drop-in MSARowAttentionWithPairBias
// C-ABI launcher TU exporting tc2_trunk_mr_v2_{warmup,fwd,bwd}.
// Reuses exact weight slab layout (TC2_WLAYOUT_MSA_ROW_BF16, 662,528 B), hardened
// host validation & W4-3 tape-backed output overlap rules, and cleanly delegates
// out-of-range shapes (L < 16 || L > 1920 || S > 8 || tight scratch) to native.

#include "msa_row_fast_v2.cuh"

#include "../../abi/tc2_arch_ops.h"
#include "../../abi/tc2_weights_abi.h"
#include "../../core/tc2_trunk_internal.hpp"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

namespace tc2::trunk {
namespace {

inline bool mr_env_flag_default_off(const char* name) noexcept {
  const char* v = std::getenv(name);
  return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

using namespace tc2::trunk::mr_v2;

constexpr uint64_t kMrMsaRowBytes = 662528ULL;

struct MrScratchBump {
  uint8_t* base;
  uint64_t cap;
  uint64_t cur;

  MrScratchBump(void* ptr, uint64_t bytes)
      : base(static_cast<uint8_t*>(ptr)), cap(bytes), cur(0) {}

  template <typename T>
  bool alloc(uint64_t count, T** out) noexcept {
    if (count > 0 && (!base || (reinterpret_cast<uintptr_t>(base) & 255ULL) != 0ULL)) return false;
    if (count > UINT64_MAX / sizeof(T)) return false;
    const uint64_t bytes = count * sizeof(T);
    const uint64_t aligned_cur = (cur + 255ULL) & ~255ULL;
    if (aligned_cur < cur || bytes > cap || aligned_cur > cap - bytes) return false;
    *out = reinterpret_cast<T*>(base + aligned_cur);
    cur = aligned_cur + bytes;
    return true;
  }
};

inline bool mr_add_bytes(uint64_t* cur, uint64_t count, uint64_t elem_size) noexcept {
  if (count > UINT64_MAX / elem_size) return false;
  const uint64_t bytes = count * elem_size;
  const uint64_t aligned = (*cur + 255ULL) & ~255ULL;
  if (aligned < *cur || bytes > UINT64_MAX - aligned) return false;
  *cur = aligned + bytes;
  return true;
}

inline bool mr_ranges_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return (pa < pb + b_bytes) && (pb < pa + a_bytes);
}

struct MrRange {
  const void* ptr;
  uint64_t bytes;
};

inline bool mr_has_any_overlap(
    const MrRange* writable, int n_w, const MrRange* readable, int n_r) noexcept {
  for (int i = 0; i < n_w; ++i) {
    if (!writable[i].ptr || writable[i].bytes == 0) continue;
    for (int j = i + 1; j < n_w; ++j) {
      if (mr_ranges_overlap(writable[i].ptr, writable[i].bytes, writable[j].ptr, writable[j].bytes)) {
        return true;
      }
    }
    for (int j = 0; j < n_r; ++j) {
      if (mr_ranges_overlap(writable[i].ptr, writable[i].bytes, readable[j].ptr, readable[j].bytes)) {
        return true;
      }
    }
  }
  return false;
}

inline bool mr_ptr_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

inline bool mr_span_valid(const void* p, uint64_t bytes) noexcept {
  if (!p) return false;
  return bytes <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(p);
}

inline MrRange mr_tape_span(const Tc2ExecContext* ctx) noexcept {
  if (!ctx || !ctx->tape_base || ctx->tape_bytes == 0) return {nullptr, 0ULL};
  return {ctx->tape_base, ctx->tape_bytes};
}

inline bool mr_slice_overlaps(
    const Tc2ExecContext* ctx, const Tc2TapeSlice& s,
    const void* out_ptr, uint64_t out_bytes) noexcept {
  if (s.bytes == 0) return false;
  if (!ctx->tape_base || s.offset > ctx->tape_bytes || s.bytes > ctx->tape_bytes - s.offset) {
    return true;  // fail closed on corrupt tape descriptor
  }
  const uint8_t* sp = static_cast<const uint8_t*>(ctx->tape_base) + s.offset;
  return mr_ranges_overlap(out_ptr, out_bytes, sp, s.bytes);
}

// Exact W4-3 authorized tape-backed m_out check matching msa_opm_tu.cu:184-242.
inline bool mr_is_authorized_msa_col_tape_out(
    const Tc2ExecContext* ctx,
    const Tc2BlockTapeDesc* bt,
    const Tc2TapeSlice& auth_slice,
    const void* out_ptr,
    uint64_t out_bytes) noexcept {
  if (!ctx || !ctx->tape_base || ctx->tape_bytes == 0 || !out_ptr || out_bytes == 0) return true;
  if (!mr_ranges_overlap(out_ptr, out_bytes, ctx->tape_base, ctx->tape_bytes)) return true;
  if (!bt || auth_slice.bytes < out_bytes) return false;
  if ((auth_slice.offset & (TC2_CACHE_ALIGN - 1ULL)) != 0ULL) return false;
  if (!mr_span_valid(ctx->tape_base, ctx->tape_bytes)) return false;
  if (auth_slice.offset > ctx->tape_bytes || auth_slice.bytes > ctx->tape_bytes - auth_slice.offset) {
    return false;
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->tape_base);
  if (auth_slice.offset > UINTPTR_MAX - base || auth_slice.bytes > UINTPTR_MAX - (base + auth_slice.offset)) {
    return false;
  }
  const void* auth_ptr = static_cast<const uint8_t*>(ctx->tape_base) + auth_slice.offset;
  if (out_ptr != auth_ptr) return false;

  const auto check_other = [&](const Tc2TapeSlice& s) noexcept {
    return !mr_slice_overlaps(ctx, s, out_ptr, out_bytes);
  };
  if (!check_other(bt->pair_in) || !check_other(bt->msa_in)) return false;
  for (int i = 0; i < 5; ++i) {
    if (!check_other(bt->z_bounds[i])) return false;
  }
  if (!check_other(bt->msa_row_in) || !check_other(bt->msa_trans_in) ||
      !check_other(bt->msa_trans_relu_1bit) || !check_other(bt->opm_in) ||
      !check_other(bt->opm_left_proj) || !check_other(bt->opm_right_proj)) {
    return false;
  }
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

inline bool mr_is_authorized_mr_cache_tape_out(
    const Tc2ExecContext* ctx,
    const Tc2BlockTapeDesc* bt,
    const void* save_pb_out, uint64_t pb_bytes,
    const void* save_qkvg_out, uint64_t qkvg_bytes) noexcept {
  if (!ctx || !ctx->tape_base || ctx->tape_bytes == 0) return true;
  const bool pb_in = (save_pb_out != nullptr && pb_bytes > 0) &&
                     mr_ranges_overlap(save_pb_out, pb_bytes, ctx->tape_base, ctx->tape_bytes);
  const bool q_in = (save_qkvg_out != nullptr && qkvg_bytes > 0) &&
                    mr_ranges_overlap(save_qkvg_out, qkvg_bytes, ctx->tape_base, ctx->tape_bytes);
  if (!pb_in && !q_in) return true;
  if (!bt || !mr_span_valid(ctx->tape_base, ctx->tape_bytes)) return false;
  if (bt->block_offset > ctx->tape_bytes || bt->block_bytes > ctx->tape_bytes - bt->block_offset) {
    return false;
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->tape_base);
  if (bt->block_offset > UINTPTR_MAX - base || bt->block_bytes > UINTPTR_MAX - (base + bt->block_offset)) {
    return false;
  }
  const uintptr_t blk_lo = base + bt->block_offset;
  const uintptr_t blk_hi = blk_lo + bt->block_bytes;
  auto check_ptr_in_blk = [&](const void* p, uint64_t bytes) noexcept {
    if (!mr_ptr_aligned(p, TC2_CACHE_ALIGN) || !mr_span_valid(p, bytes)) return false;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(p);
    if (pa < blk_lo || pa > blk_hi || bytes > blk_hi - pa) return false;
    const auto check_other = [&](const Tc2TapeSlice& s) noexcept {
      return !mr_slice_overlaps(ctx, s, p, bytes);
    };
    if (!check_other(bt->pair_in) || !check_other(bt->msa_in)) return false;
    for (int i = 0; i < 5; ++i) {
      if (!check_other(bt->z_bounds[i])) return false;
    }
    if (!check_other(bt->msa_row_in) || !check_other(bt->msa_col_in) ||
        !check_other(bt->msa_trans_in) || !check_other(bt->msa_trans_relu_1bit) ||
        !check_other(bt->opm_in) || !check_other(bt->opm_left_proj) ||
        !check_other(bt->opm_right_proj)) {
      return false;
    }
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
  };
  if (pb_in && !check_ptr_in_blk(save_pb_out, pb_bytes)) return false;
  if (q_in && !check_ptr_in_blk(save_qkvg_out, qkvg_bytes)) return false;
  if (pb_in && q_in && mr_ranges_overlap(save_pb_out, pb_bytes, save_qkvg_out, qkvg_bytes)) {
    return false;
  }
  return true;
}

template <typename ViewT>
inline bool mr_validate_dense_bf16(const ViewT& v, uint64_t rows, uint64_t cols) noexcept {
  if (v.ptr == nullptr || v.dtype != TC2_DTYPE_BF16 ||
      v.rows != rows || v.cols != cols || v.ld != cols || !mr_ptr_aligned(v.ptr, 16ULL)) {
    return false;
  }
  if (cols > 0 && rows > UINT64_MAX / cols) return false;
  const uint64_t elems = rows * cols;
  if (elems > UINT64_MAX / 2ULL) return false;
  return mr_span_valid(v.ptr, elems * 2ULL);
}

inline Tc2Status mr_validate_weights(
    const Tc2ExecContext* ctx, const Tc2SublayerWeightDesc* w, const uint8_t** out_base) noexcept {
  if (!ctx->weight_slab_base || !w) return TC2_ERR_INVALID_ARG;
  if (w->layout_kind != TC2_WLAYOUT_MSA_ROW_BF16 || w->bytes < kMrMsaRowBytes ||
      (w->offset & 255ULL) != 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->weight_slab_base);
  if (w->offset > UINTPTR_MAX - base || w->bytes > UINTPTR_MAX - (base + w->offset)) {
    return TC2_ERR_OVERFLOW;
  }
  const uint8_t* p = static_cast<const uint8_t*>(ctx->weight_slab_base) + w->offset;
  if (!mr_ptr_aligned(p, 16ULL)) return TC2_ERR_INVALID_ARG;
  *out_base = p;
  return TC2_OK;
}

inline Tc2Status mr_validate_common(const Tc2Dims* d, const Tc2MaskViews* masks) noexcept {
  if (!d || d->L == 0 || d->L > 2048 || d->N_msa == 0 || d->N_msa > kMaxShallowMsa) {
    return TC2_ERR_INVALID_ARG;
  }
  if (d->C_m != kCm || d->C_z != kCz) return TC2_ERR_INVALID_ARG;
  const uint64_t L = d->L;
  const uint64_t S = d->N_msa;
  if (L > UINT64_MAX / L) return TC2_ERR_OVERFLOW;
  const uint64_t T = L * L;
  if (T > static_cast<uint64_t>(INT32_MAX) / kCz ||
      T > UINT64_MAX / (static_cast<uint64_t>(kCz) * 2ULL) ||
      S * L > static_cast<uint64_t>(INT32_MAX) / 1024ULL) {
    return TC2_ERR_OVERFLOW;
  }
  if (masks != nullptr) {
    if (masks->seq_mask_u8 != nullptr) {
      if (masks->L != d->L) return TC2_ERR_INVALID_ARG;
      if (!mr_span_valid(masks->seq_mask_u8, L)) return TC2_ERR_OVERFLOW;
    }
    if (masks->msa_mask_u8 != nullptr) {
      if (masks->L != d->L || masks->N_msa != d->N_msa) return TC2_ERR_INVALID_ARG;
      if (!mr_span_valid(masks->msa_mask_u8, S * L)) return TC2_ERR_OVERFLOW;
    }
  }
  return TC2_OK;
}

inline Tc2Status mr_validate_ws(const Tc2ExecContext* ctx) noexcept {
  if (ctx->cublas_ws_ptr != nullptr) {
    if (!mr_ptr_aligned(ctx->cublas_ws_ptr, 256ULL)) return TC2_ERR_INVALID_ARG;
    if (ctx->cublas_ws_bytes < TC2_CUBLAS_WS_BYTES) return TC2_ERR_OOM;
    if (!mr_span_valid(ctx->cublas_ws_ptr, ctx->cublas_ws_bytes)) return TC2_ERR_OVERFLOW;
  }
  if (ctx->scratch_ptr != nullptr && ctx->scratch_bytes > 0) {
    if (!mr_ptr_aligned(ctx->scratch_ptr, 256ULL)) return TC2_ERR_INVALID_ARG;
    if (!mr_span_valid(ctx->scratch_ptr, ctx->scratch_bytes)) return TC2_ERR_OVERFLOW;
  }
  if (ctx->tape_base != nullptr && ctx->tape_bytes > 0) {
    if (!mr_span_valid(ctx->tape_base, ctx->tape_bytes)) return TC2_ERR_OVERFLOW;
  }
  return TC2_OK;
}

struct MrWeights {
  const float* ln_m_scale;
  const float* ln_m_offset;
  const float* ln_z_scale;
  const float* ln_z_offset;
  const __nv_bfloat16* w_qkvg;    // [4, 256, 256] contiguous
  const __nv_bfloat16* w_feat2d;  // [128, 8]
  const float* gating_b;          // [256]
  const __nv_bfloat16* w_o;       // [256, 256]
  const float* b_o;               // [256]
};

inline MrWeights unpack_mr_weights(const void* slab, uint64_t off) noexcept {
  const uint8_t* p = static_cast<const uint8_t*>(slab) + off;
  MrWeights w{};
  w.ln_m_scale = reinterpret_cast<const float*>(p);
  w.ln_m_offset = w.ln_m_scale + kCm;
  w.ln_z_scale = reinterpret_cast<const float*>(p + 2048ULL);
  w.ln_z_offset = w.ln_z_scale + kCz;
  w.w_qkvg = reinterpret_cast<const __nv_bfloat16*>(p + 3072ULL);
  w.w_feat2d = reinterpret_cast<const __nv_bfloat16*>(p + 527360ULL);
  w.gating_b = reinterpret_cast<const float*>(p + 529408ULL);
  w.w_o = reinterpret_cast<const __nv_bfloat16*>(p + 530432ULL);
  w.b_o = reinterpret_cast<const float*>(p + 661504ULL);
  return w;
}

inline bool mr_fast_shape_ok(const Tc2Dims* d) noexcept {
  return d->L >= 16u && d->L <= 1920u &&
         d->N_msa >= 1u && d->N_msa <= static_cast<uint32_t>(kMaxShallowMsa) &&
         d->C_m == static_cast<uint32_t>(kCm) &&
         d->C_z == static_cast<uint32_t>(kCz);
}

}  // namespace
}  // namespace tc2::trunk

namespace tc2::trunk {
Tc2Status tc2_trunk_mr_v2_pair_bias_only(
    const Tc2MsaRowFwdArgs* args, void* mr_pb_out, uint64_t mr_pb_bytes);
Tc2Status tc2_trunk_mr_v2_fwd_ex(
    const Tc2MsaRowFwdArgs* args,
    const void* precomputed_pb, uint64_t precomputed_pb_bytes,
    void* save_pb_out, uint64_t save_pb_bytes,
    void* save_qkvg_out, uint64_t save_qkvg_bytes);
Tc2Status tc2_trunk_mr_v2_bwd_ex(
    const Tc2MsaRowBwdArgs* args,
    const void* saved_pb_in, uint64_t saved_pb_bytes,
    const void* saved_qkvg_in, uint64_t saved_qkvg_bytes);
}  // namespace tc2::trunk

extern "C" {
Tc2Status tc2_trunk_msa_opm_warmup(int dev);

TC2_EXPORT Tc2Status tc2_trunk_mr_v2_warmup(int dev) {
  int orig_dev = 0;
  if (cudaGetDevice(&orig_dev) != cudaSuccess) return TC2_ERR_CUDA;
  if (dev != orig_dev && cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
  // Ensure fallback native cuBLAS handles are warmed up too and propagate failures.
  Tc2Status nat_st = tc2_trunk_msa_opm_warmup(dev);
  cudaError_t err = cudaSuccess;
  if (nat_st == TC2_OK) {
    cudaFuncAttributes attr{};
    auto touch = [&](auto k) {
      if (err == cudaSuccess) err = cudaFuncGetAttributes(&attr, k);
    };
    using namespace tc2::trunk::mr_v2;
    touch(mr_v2_ln_m_kernel);
    touch(mr_v2_pack_meta_only_kernel);
    touch(mr_v2_ln_qkvg_s2_fwd_kernel<false>);
    touch(mr_v2_ln_qkvg_s2_fwd_kernel<true>);
    touch(mr_v2_pair_ln_proj_fwd_kernel);
    touch(mr_v2_qkvg_gemm_kernel);
    touch(mr_v2_attn_gate_fwd_kernel<1>);
    touch(mr_v2_attn_gate_fwd_kernel<2>);
    touch(mr_v2_attn_gate_fwd_kernel<3>);
    touch(mr_v2_attn_gate_fwd_kernel<0>);
    touch(mr_v2_wo_drop_res_fwd_kernel<32>);
    touch(mr_v2_wo_drop_res_fwd_kernel<64>);
    touch(mr_v2_drop_bwd_kernel);
    touch(mr_v2_drop_bwd_pack_meta_kernel);
    touch(mr_v2_wo_t_bwd_kernel);
    touch(mr_v2_attn_bwd_q_pass_kernel<1>);
    touch(mr_v2_attn_bwd_q_pass_kernel<2>);
    touch(mr_v2_attn_bwd_q_pass_kernel<3>);
    touch(mr_v2_attn_bwd_q_pass_kernel<0>);
    touch(mr_v2_attn_bwd_kv_pass_kernel);
    touch(mr_v2_db_bwd_inplace_kernel);
    touch(mr_v2_db_bwd_ro_kernel);
    touch(mr_v2_pair_ln_bwd_kernel);
    touch(mr_v2_dqkvg_wt_bwd_kernel);
    touch(mr_v2_ln_bwd_res_kernel<false>);
    touch(mr_v2_ln_bwd_res_kernel<true>);
  }
  const cudaError_t r = (dev != orig_dev) ? cudaSetDevice(orig_dev) : cudaSuccess;
  if (nat_st != TC2_OK) return nat_st;
  if (err != cudaSuccess) return TC2_ERR_CUDA;
  return (r == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_mr_v2_fwd(const Tc2MsaRowFwdArgs* args) {
  return tc2::trunk::tc2_trunk_mr_v2_fwd_ex(args, nullptr, 0ULL, nullptr, 0ULL, nullptr, 0ULL);
}

TC2_EXPORT Tc2Status tc2_trunk_mr_v2_bwd(const Tc2MsaRowBwdArgs* args) {
  return tc2::trunk::tc2_trunk_mr_v2_bwd_ex(args, nullptr, 0ULL, nullptr, 0ULL);
}

}  // extern "C"

namespace tc2::trunk {

// W7-A4 internal C++ entrypoints (zero extra TC2_EXPORTs, preserving W5-MR export contract).
// precomputed_pb: optional [8, L, L] BF16 emitted by opm_factor_z_fwd (skips pair_ln_proj_fwd!).
// save_pb_out:    optional [8, L, L] BF16 destination for rec1 cache (may equal precomputed_pb).
// save_qkvg_out:  optional [4, S*L, 256] BF16 destination for rec1 cache (written directly by qkvg GEMM).
Tc2Status tc2_trunk_mr_v2_fwd_ex(
    const Tc2MsaRowFwdArgs* args,
    const void* precomputed_pb, uint64_t precomputed_pb_bytes,
    void* save_pb_out, uint64_t save_pb_bytes,
    void* save_qkvg_out, uint64_t save_qkvg_bytes) {
  using namespace tc2::trunk::mr_v2;
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (!mr_fast_shape_ok(args->dims)) {
    if (precomputed_pb != nullptr || save_pb_out != nullptr || save_qkvg_out != nullptr) {
      return TC2_ERR_INVALID_ARG;
    }
    return msa_row_fwd_native(args);
  }
  Tc2Status st = mr_validate_common(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = mr_validate_weights(args->ctx, args->weights, &w_base);
  if (st != TC2_OK) return st;
  if ((args->keep_u8 != nullptr) != (args->keep_rate_ptr != nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr != nullptr && !mr_ptr_aligned(args->keep_rate_ptr, 4ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->add_residual > 1u || args->save_for_bwd > 1u) return TC2_ERR_INVALID_ARG;
  st = mr_validate_ws(args->ctx);
  if (st != TC2_OK) return st;

  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t T_u64 = L_u64 * L_u64;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t z_bytes = T_u64 * kCz * 2ULL;
  const uint64_t pb_bytes = static_cast<uint64_t>(kHeads) * T_u64 * 2ULL;
  const uint64_t qkvg_bytes = 4ULL * M_u64 * kCm * 2ULL;
  if (!mr_validate_dense_bf16(args->m_in, M_u64, kCm) ||
      !mr_validate_dense_bf16(args->z_in, T_u64, kCz) ||
      !mr_validate_dense_bf16(args->m_out, M_u64, kCm)) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((precomputed_pb != nullptr && (precomputed_pb_bytes < pb_bytes || !mr_ptr_aligned(precomputed_pb, 16ULL) || !mr_span_valid(precomputed_pb, pb_bytes))) ||
      (save_pb_out != nullptr && (save_pb_bytes < pb_bytes || !mr_ptr_aligned(save_pb_out, 16ULL) || !mr_span_valid(save_pb_out, pb_bytes))) ||
      (save_qkvg_out != nullptr && (save_qkvg_bytes < qkvg_bytes || !mr_ptr_aligned(save_qkvg_out, 16ULL) || !mr_span_valid(save_qkvg_out, qkvg_bytes)))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  const Tc2TapeSlice auth_col = args->tape ? args->tape->msa_col_in : Tc2TapeSlice{0, 0};
  if (!mr_is_authorized_msa_col_tape_out(args->ctx, args->tape, auth_col, args->m_out.ptr, m_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->keep_u8 != nullptr && !mr_span_valid(args->keep_u8, L_u64 * kCm)) return TC2_ERR_OVERFLOW;
  if (args->keep_rate_ptr != nullptr && !mr_span_valid(args->keep_rate_ptr, 4ULL)) return TC2_ERR_OVERFLOW;
  const bool need_write_save_pb = (save_pb_out != nullptr) && (save_pb_out != precomputed_pb);
  if (!mr_is_authorized_mr_cache_tape_out(
          args->ctx, args->tape, need_write_save_pb ? save_pb_out : nullptr, pb_bytes,
          save_qkvg_out, qkvg_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const MrRange mr_f_w[] = {
      {args->m_out.ptr, m_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
      {need_write_save_pb ? save_pb_out : nullptr, pb_bytes},
      {save_qkvg_out, qkvg_bytes},
  };
  const MrRange mr_f_r[] = {
      {args->m_in.ptr, m_bytes},
      {args->z_in.ptr, z_bytes},
      {args->keep_u8, L_u64 * kCm},
      {args->keep_rate_ptr, 4ULL},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kMrMsaRowBytes},
      {precomputed_pb, pb_bytes},
  };
  const MrRange mr_f_nt_w[] = {
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MrRange mr_f_tape_r[] = {mr_tape_span(args->ctx)};
  const MrRange mr_f_mout[] = {{args->m_out.ptr, m_bytes}};
  const MrRange mr_f_cache_pb[] = {{need_write_save_pb ? save_pb_out : nullptr, pb_bytes}};
  const MrRange mr_f_cache_q[] = {{save_qkvg_out, qkvg_bytes}};
  if (mr_has_any_overlap(mr_f_w, 5, mr_f_r, 8) ||
      mr_has_any_overlap(mr_f_nt_w, 2, mr_f_tape_r, 1) ||
      mr_has_any_overlap(mr_f_cache_pb, 1, mr_f_cache_q, 1) ||
      mr_has_any_overlap(mr_f_mout, 1, mr_f_cache_pb, 1) ||
      mr_has_any_overlap(mr_f_mout, 1, mr_f_cache_q, 1)) {
    return TC2_ERR_INVALID_ARG;
  }

  const uint64_t me = M_u64 * kCm;
  const uint64_t pe = static_cast<uint64_t>(kHeads) * T_u64;
  uint64_t need = 0;
  if ((save_qkvg_out == nullptr && !mr_add_bytes(&need, 4ULL * me, sizeof(__nv_bfloat16))) ||
      (precomputed_pb == nullptr && save_pb_out == nullptr && !mr_add_bytes(&need, pe, sizeof(__nv_bfloat16))) ||
      !mr_add_bytes(&need, me, sizeof(__nv_bfloat16)) ||
      !mr_add_bytes(&need, 1ULL, sizeof(MrMaskMeta))) {
    return TC2_ERR_OVERFLOW;
  }
  if (args->ctx->scratch_bytes < need) {
    if (precomputed_pb != nullptr || save_pb_out != nullptr || save_qkvg_out != nullptr) {
      return TC2_ERR_OOM;
    }
    return msa_row_fwd_native(args);
  }

  MrScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);
  __nv_bfloat16 *qkvg = static_cast<__nv_bfloat16*>(save_qkvg_out);
  __nv_bfloat16 *pb_mut = static_cast<__nv_bfloat16*>(save_pb_out);
  __nv_bfloat16 *og = nullptr;
  MrMaskMeta* mask_meta = nullptr;
  if ((qkvg == nullptr && !sb.alloc(4ULL * me, &qkvg)) ||
      (precomputed_pb == nullptr && pb_mut == nullptr && !sb.alloc(pe, &pb_mut)) ||
      !sb.alloc(me, &og) ||
      !sb.alloc(1ULL, &mask_meta)) {
    return TC2_ERR_OOM;
  }
  __nv_bfloat16* q = qkvg;
  __nv_bfloat16* k = qkvg + me;
  __nv_bfloat16* v = qkvg + 2ULL * me;
  __nv_bfloat16* g = qkvg + 3ULL * me;

  const int L = static_cast<int>(L_u64);
  const int S = static_cast<int>(S_u64);
  const int M = static_cast<int>(M_u64);
  const MrWeights w = unpack_mr_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);

  const bool use_fused_ln_qkvg = (S <= 2) && mr_env_flag_default_off("TC2_W7_A4_LN_QKVG");
  const __nv_bfloat16* pb_use = (precomputed_pb != nullptr)
      ? static_cast<const __nv_bfloat16*>(precomputed_pb)
      : pb_mut;

  if (use_fused_ln_qkvg) {
    // 1. Fused 1x LN(M_in) + block-0 MrMaskMeta pack + pure cp.async QKVG (kills mr_v2_ln_m launch!).
    dim3 g_qkvg(static_cast<unsigned>((M + 15) / 16), 4u, 4u);
    mr_v2_ln_qkvg_s2_fwd_kernel<true><<<g_qkvg, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr),
        w.ln_m_scale, w.ln_m_offset, w.w_qkvg, qkvg, seq_m, msa_m, mask_meta, S, L, args->eps);
    if (precomputed_pb == nullptr) {
      dim3 g_pb(static_cast<unsigned>(L), static_cast<unsigned>((L + 63) / 64));
      mr_v2_pair_ln_proj_fwd_kernel<<<g_pb, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->z_in.ptr), w.ln_z_scale, w.ln_z_offset,
          w.w_feat2d, pb_mut, mask_meta, L, args->eps);
    } else if (need_write_save_pb) {
      if (cudaMemcpyAsync(save_pb_out, precomputed_pb, static_cast<size_t>(pb_bytes),
                          cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return TC2_ERR_CUDA;
      }
    }
  } else {
    // 1a. 1x LN(M_in) + block-0 MrMaskMeta bitmask pack (reusing dead og scratch!).
    mr_v2_ln_m_kernel<<<static_cast<unsigned>((M + 3) / 4), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), og,
        w.ln_m_scale, w.ln_m_offset, seq_m, msa_m, mask_meta, S, L, args->eps);

    // 1b. Pair LN + projection (skipped entirely when OPM epilogue emitted precomputed_pb!).
    if (precomputed_pb == nullptr) {
      dim3 g_pb(static_cast<unsigned>(L), static_cast<unsigned>((L + 63) / 64));
      mr_v2_pair_ln_proj_fwd_kernel<<<g_pb, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->z_in.ptr), w.ln_z_scale, w.ln_z_offset,
          w.w_feat2d, pb_mut, mask_meta, L, args->eps);
    } else if (need_write_save_pb) {
      if (cudaMemcpyAsync(save_pb_out, precomputed_pb, static_cast<size_t>(pb_bytes),
                          cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return TC2_ERR_CUDA;
      }
    }

    // 2. Pure cp.async QKVG Tensor-Core GEMM!
    dim3 g_qkvg(static_cast<unsigned>((M + 15) / 16), 4u, 4u);
    mr_v2_qkvg_gemm_kernel<<<g_qkvg, 128, 0, stream>>>(og, w.w_qkvg, qkvg, M);
  }

  // 3. Exact global-max 8-warp Tensor-Core FA2 + fused sigmoid gate.
  dim3 g_attn(static_cast<unsigned>((L + 15) / 16), static_cast<unsigned>(S * kHeads));
  if (L <= 256) {
    mr_v2_attn_gate_fwd_kernel<1><<<g_attn, 256, 0, stream>>>(
        q, k, v, g, w.gating_b, pb_use, og, mask_meta, S, L);
  } else if (L <= 512) {
    mr_v2_attn_gate_fwd_kernel<2><<<g_attn, 256, 0, stream>>>(
        q, k, v, g, w.gating_b, pb_use, og, mask_meta, S, L);
  } else if (L <= 768) {
    mr_v2_attn_gate_fwd_kernel<3><<<g_attn, 256, 0, stream>>>(
        q, k, v, g, w.gating_b, pb_use, og, mask_meta, S, L);
  } else {
    mr_v2_attn_gate_fwd_kernel<0><<<g_attn, 256, 0, stream>>>(
        q, k, v, g, w.gating_b, pb_use, og, mask_meta, S, L);
  }

  // 4. Fused W_o + b_o + dropout + residual (0 op HBM, 0 cuBLAS!).
  if (M <= 512) {
    dim3 g_wo(static_cast<unsigned>((M + 15) / 16), 8u);
    mr_v2_wo_drop_res_fwd_kernel<32><<<g_wo, 128, 0, stream>>>(
        og, w.w_o, w.b_o, static_cast<const __nv_bfloat16*>(args->m_in.ptr),
        static_cast<__nv_bfloat16*>(args->m_out.ptr),
        args->keep_u8, args->keep_rate_ptr, seq_m, msa_m, S, L, args->add_residual != 0);
  } else {
    dim3 g_wo(static_cast<unsigned>((M + 15) / 16), 4u);
    mr_v2_wo_drop_res_fwd_kernel<64><<<g_wo, 128, 0, stream>>>(
        og, w.w_o, w.b_o, static_cast<const __nv_bfloat16*>(args->m_in.ptr),
        static_cast<__nv_bfloat16*>(args->m_out.ptr),
        args->keep_u8, args->keep_rate_ptr, seq_m, msa_m, S, L, args->add_residual != 0);
  }

  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

// W7-A4 internal C++ backward entrypoint supporting optional rec1 cached pair_bias and QKVG.
// When saved_pb_in != nullptr, skips mr_v2_pair_ln_proj_fwd_kernel and keeps saved_pb_in read-only.
// When BOTH saved_pb_in and saved_qkvg_in are non-null, skips ln_m, pair_ln_proj_fwd, AND qkvg_gemm!
Tc2Status tc2_trunk_mr_v2_bwd_ex(
    const Tc2MsaRowBwdArgs* args,
    const void* saved_pb_in, uint64_t saved_pb_bytes,
    const void* saved_qkvg_in, uint64_t saved_qkvg_bytes) {
  using namespace tc2::trunk::mr_v2;
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (!mr_fast_shape_ok(args->dims)) {
    if (saved_pb_in != nullptr || saved_qkvg_in != nullptr) return TC2_ERR_INVALID_ARG;
    return msa_row_bwd_native(args);
  }
  Tc2Status st = mr_validate_common(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = mr_validate_weights(args->ctx, args->weights, &w_base);
  if (st != TC2_OK) return st;
  if ((args->keep_u8 != nullptr) != (args->keep_rate_ptr != nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr != nullptr && !mr_ptr_aligned(args->keep_rate_ptr, 4ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->add_residual > 1u || args->cotangent.add_dz > 1u) return TC2_ERR_INVALID_ARG;
  st = mr_validate_ws(args->ctx);
  if (st != TC2_OK) return st;

  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t T_u64 = L_u64 * L_u64;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t m_bytes = M_u64 * kCm * 2ULL;
  const uint64_t z_bytes = T_u64 * kCz * 2ULL;
  const uint64_t pb_bytes = static_cast<uint64_t>(kHeads) * T_u64 * 2ULL;
  const uint64_t qkvg_bytes = 4ULL * M_u64 * kCm * 2ULL;
  if (!mr_validate_dense_bf16(args->m_in, M_u64, kCm) ||
      !mr_validate_dense_bf16(args->z_in, T_u64, kCz) ||
      !mr_validate_dense_bf16(args->dm_out, M_u64, kCm) ||
      !mr_validate_dense_bf16(args->dm_in, M_u64, kCm) ||
      !mr_validate_dense_bf16(args->dz_in, T_u64, kCz)) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((saved_pb_in != nullptr && (saved_pb_bytes < pb_bytes || !mr_ptr_aligned(saved_pb_in, 16ULL) || !mr_span_valid(saved_pb_in, pb_bytes))) ||
      (saved_qkvg_in != nullptr && (saved_qkvg_bytes < qkvg_bytes || !mr_ptr_aligned(saved_qkvg_in, 16ULL) || !mr_span_valid(saved_qkvg_in, qkvg_bytes)))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  if (args->keep_u8 != nullptr && !mr_span_valid(args->keep_u8, L_u64 * kCm)) return TC2_ERR_OVERFLOW;
  if (args->keep_rate_ptr != nullptr && !mr_span_valid(args->keep_rate_ptr, 4ULL)) return TC2_ERR_OVERFLOW;
  const MrRange mr_b_w[] = {
      {args->dm_in.ptr, m_bytes},
      {args->dz_in.ptr, z_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MrRange mr_b_r[] = {
      {args->m_in.ptr, m_bytes},
      {args->z_in.ptr, z_bytes},
      {args->dm_out.ptr, m_bytes},
      {args->keep_u8, L_u64 * kCm},
      {args->keep_rate_ptr, 4ULL},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kMrMsaRowBytes},
      {saved_pb_in, pb_bytes},
      {saved_qkvg_in, qkvg_bytes},
      mr_tape_span(args->ctx),
  };
  if (mr_has_any_overlap(mr_b_w, 4, mr_b_r, 11)) return TC2_ERR_INVALID_ARG;

  const uint64_t me = M_u64 * kCm;
  const uint64_t pe = static_cast<uint64_t>(kHeads) * T_u64;
  const uint64_t shl = S_u64 * kHeads * L_u64;
  uint64_t need = 0;
  if ((saved_qkvg_in == nullptr && !mr_add_bytes(&need, 4ULL * me, sizeof(__nv_bfloat16))) ||
      !mr_add_bytes(&need, 4ULL * me, sizeof(__nv_bfloat16)) ||
      !mr_add_bytes(&need, pe, sizeof(__nv_bfloat16)) ||
      !mr_add_bytes(&need, me, sizeof(__nv_bfloat16)) ||
      !mr_add_bytes(&need, me, sizeof(__nv_bfloat16)) ||
      !mr_add_bytes(&need, shl, sizeof(float)) ||
      !mr_add_bytes(&need, shl, sizeof(float)) ||
      !mr_add_bytes(&need, shl, sizeof(float)) ||
      !mr_add_bytes(&need, 1ULL, sizeof(MrMaskMeta))) {
    return TC2_ERR_OVERFLOW;
  }
  if (args->ctx->scratch_bytes < need) {
    if (saved_pb_in != nullptr || saved_qkvg_in != nullptr) return TC2_ERR_OOM;
    return msa_row_bwd_native(args);
  }

  MrScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);
  __nv_bfloat16 *qkvg_mut = nullptr, *dqkvg = nullptr, *pb_scratch = nullptr, *dog = nullptr, *dwa = nullptr;
  float *m_f32 = nullptr, *inv_l_f32 = nullptr, *delta_f32 = nullptr;
  MrMaskMeta* mask_meta = nullptr;
  if ((saved_qkvg_in == nullptr && !sb.alloc(4ULL * me, &qkvg_mut)) ||
      !sb.alloc(4ULL * me, &dqkvg) ||
      !sb.alloc(pe, &pb_scratch) || !sb.alloc(me, &dog) || !sb.alloc(me, &dwa) ||
      !sb.alloc(shl, &m_f32) || !sb.alloc(shl, &inv_l_f32) || !sb.alloc(shl, &delta_f32) ||
      !sb.alloc(1ULL, &mask_meta)) {
    return TC2_ERR_OOM;
  }
  const __nv_bfloat16* qkvg = (saved_qkvg_in != nullptr)
      ? static_cast<const __nv_bfloat16*>(saved_qkvg_in)
      : qkvg_mut;
  const __nv_bfloat16* q = qkvg;
  const __nv_bfloat16* k = qkvg + me;
  const __nv_bfloat16* v = qkvg + 2ULL * me;
  const __nv_bfloat16* g = qkvg + 3ULL * me;
  __nv_bfloat16* dq = dqkvg;
  __nv_bfloat16* dk = dqkvg + me;
  __nv_bfloat16* dv = dqkvg + 2ULL * me;
  __nv_bfloat16* dg = dqkvg + 3ULL * me;
  const __nv_bfloat16* pb_use = (saved_pb_in != nullptr)
      ? static_cast<const __nv_bfloat16*>(saved_pb_in)
      : pb_scratch;

  const int L = static_cast<int>(L_u64);
  const int S = static_cast<int>(S_u64);
  const int M = static_cast<int>(M_u64);
  const MrWeights w = unpack_mr_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);

  const bool have_full_cache = (saved_pb_in != nullptr && saved_qkvg_in != nullptr);
  const bool use_fused_ln_qkvg = (S <= 2) && (saved_qkvg_in == nullptr) && mr_env_flag_default_off("TC2_W7_A4_LN_QKVG");

  if (have_full_cache) {
    // Cached rec1 path: pack MrMaskMeta inside drop_bwd -> skips ln_m, pair_ln_proj_fwd, AND qkvg_gemm!
    mr_v2_drop_bwd_pack_meta_kernel<<<static_cast<unsigned>((M + 3) / 4), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->dm_out.ptr), dwa,
        args->keep_u8, args->keep_rate_ptr, seq_m, msa_m, mask_meta, S, L);
  } else if (use_fused_ln_qkvg) {
    dim3 g_qkvg(static_cast<unsigned>((M + 15) / 16), 4u, 4u);
    mr_v2_ln_qkvg_s2_fwd_kernel<true><<<g_qkvg, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr),
        w.ln_m_scale, w.ln_m_offset, w.w_qkvg, qkvg_mut, seq_m, msa_m, mask_meta, S, L, args->eps);
    if (saved_pb_in == nullptr) {
      dim3 g_pb(static_cast<unsigned>(L), static_cast<unsigned>((L + 63) / 64));
      mr_v2_pair_ln_proj_fwd_kernel<<<g_pb, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->z_in.ptr), w.ln_z_scale, w.ln_z_offset,
          w.w_feat2d, pb_scratch, mask_meta, L, args->eps);
    }
    mr_v2_drop_bwd_kernel<<<static_cast<unsigned>((M + 3) / 4), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->dm_out.ptr), dwa,
        args->keep_u8, args->keep_rate_ptr, seq_m, msa_m, S, L);
  } else {
    if (saved_qkvg_in == nullptr) {
      mr_v2_ln_m_kernel<<<static_cast<unsigned>((M + 3) / 4), 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->m_in.ptr), dwa,
          w.ln_m_scale, w.ln_m_offset, seq_m, msa_m, mask_meta, S, L, args->eps);
      dim3 g_qkvg(static_cast<unsigned>((M + 15) / 16), 4u, 4u);
      mr_v2_qkvg_gemm_kernel<<<g_qkvg, 128, 0, stream>>>(dwa, w.w_qkvg, qkvg_mut, M);
    }
    if (saved_pb_in == nullptr) {
      if (saved_qkvg_in != nullptr) {
        // Need meta before pair_ln_proj_fwd.
        mr_v2_drop_bwd_pack_meta_kernel<<<static_cast<unsigned>((M + 3) / 4), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(args->dm_out.ptr), dwa,
            args->keep_u8, args->keep_rate_ptr, seq_m, msa_m, mask_meta, S, L);
      }
      dim3 g_pb(static_cast<unsigned>(L), static_cast<unsigned>((L + 63) / 64));
      mr_v2_pair_ln_proj_fwd_kernel<<<g_pb, 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->z_in.ptr), w.ln_z_scale, w.ln_z_offset,
          w.w_feat2d, pb_scratch, mask_meta, L, args->eps);
    }
    if (saved_qkvg_in == nullptr) {
      mr_v2_drop_bwd_kernel<<<static_cast<unsigned>((M + 3) / 4), 128, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(args->dm_out.ptr), dwa,
          args->keep_u8, args->keep_rate_ptr, seq_m, msa_m, S, L);
    }
  }

  dim3 g_wo(static_cast<unsigned>((M + 15) / 16), 8u);
  mr_v2_wo_t_bwd_kernel<<<g_wo, 128, 0, stream>>>(dwa, w.w_o, dog, M);

  dim3 g_attn(static_cast<unsigned>((L + 15) / 16), static_cast<unsigned>(S * kHeads));
  if (L <= 256) {
    mr_v2_attn_bwd_q_pass_kernel<1><<<g_attn, 256, 0, stream>>>(
        q, k, v, g, w.gating_b, pb_use, dog, dq, dg, dwa, m_f32, inv_l_f32, delta_f32, mask_meta, S, L);
  } else if (L <= 512) {
    mr_v2_attn_bwd_q_pass_kernel<2><<<g_attn, 256, 0, stream>>>(
        q, k, v, g, w.gating_b, pb_use, dog, dq, dg, dwa, m_f32, inv_l_f32, delta_f32, mask_meta, S, L);
  } else if (L <= 768) {
    mr_v2_attn_bwd_q_pass_kernel<3><<<g_attn, 256, 0, stream>>>(
        q, k, v, g, w.gating_b, pb_use, dog, dq, dg, dwa, m_f32, inv_l_f32, delta_f32, mask_meta, S, L);
  } else {
    mr_v2_attn_bwd_q_pass_kernel<0><<<g_attn, 256, 0, stream>>>(
        q, k, v, g, w.gating_b, pb_use, dog, dq, dg, dwa, m_f32, inv_l_f32, delta_f32, mask_meta, S, L);
  }

  mr_v2_attn_bwd_kv_pass_kernel<<<g_attn, 128, 0, stream>>>(
      q, k, v, dwa, pb_use, m_f32, inv_l_f32, delta_f32, dk, dv, mask_meta, S, L);

  dim3 g_db(static_cast<unsigned>((L + 15) / 16), static_cast<unsigned>((L + 15) / 16));
  if (saved_pb_in != nullptr) {
    mr_v2_db_bwd_ro_kernel<<<g_db, 256, 0, stream>>>(
        q, k, v, dwa, pb_use, pb_scratch, m_f32, inv_l_f32, delta_f32, mask_meta, S, L);
  } else {
    mr_v2_db_bwd_inplace_kernel<<<g_db, 256, 0, stream>>>(
        q, k, v, dwa, pb_scratch, m_f32, inv_l_f32, delta_f32, mask_meta, S, L);
  }
  dim3 g_lnz(static_cast<unsigned>(L), static_cast<unsigned>((L + 63) / 64));
  mr_v2_pair_ln_bwd_kernel<<<g_lnz, 128, 0, stream>>>(
      pb_scratch, static_cast<const __nv_bfloat16*>(args->z_in.ptr), w.ln_z_scale, w.w_feat2d,
      static_cast<__nv_bfloat16*>(args->dz_in.ptr), mask_meta, L, args->eps,
      args->cotangent.add_dz != 0);

  dim3 g_dqkvg(static_cast<unsigned>((M + 15) / 16), 16u);
  mr_v2_dqkvg_wt_bwd_kernel<<<g_dqkvg, 128, 0, stream>>>(
      dqkvg, w.w_qkvg, dog, mask_meta, S, L);

  const unsigned g_ln = static_cast<unsigned>((M + 3) / 4);
  if (args->add_residual != 0) {
    mr_v2_ln_bwd_res_kernel<true><<<g_ln, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), dog,
        static_cast<const __nv_bfloat16*>(args->dm_out.ptr),
        static_cast<__nv_bfloat16*>(args->dm_in.ptr),
        w.ln_m_scale, seq_m, msa_m, L, M, args->eps);
  } else {
    mr_v2_ln_bwd_res_kernel<false><<<g_ln, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args->m_in.ptr), dog, nullptr,
        static_cast<__nv_bfloat16*>(args->dm_in.ptr),
        w.ln_m_scale, seq_m, msa_m, L, M, args->eps);
  }

  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

// W7-A4: L2-hot coalesced pair_ln_proj_fwd only (called immediately after OPM_consume on sA
// while z1 sits warm in L2, avoiding HBM contention with TM_out/TM_in on sB!).
Tc2Status tc2_trunk_mr_v2_pair_bias_only(
    const Tc2MsaRowFwdArgs* args, void* mr_pb_out, uint64_t mr_pb_bytes) {
  using namespace tc2::trunk::mr_v2;
  if (!args || !args->ctx || !args->dims || !args->weights || !mr_pb_out) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!mr_fast_shape_ok(args->dims)) return TC2_ERR_INVALID_ARG;
  Tc2Status st = mr_validate_common(args->dims, args->masks);
  if (st != TC2_OK) return st;
  const uint8_t* w_base = nullptr;
  st = mr_validate_weights(args->ctx, args->weights, &w_base);
  if (st != TC2_OK) return st;
  st = mr_validate_ws(args->ctx);
  if (st != TC2_OK) return st;

  const uint64_t L_u64 = args->dims->L;
  const uint64_t S_u64 = args->dims->N_msa;
  const uint64_t T_u64 = L_u64 * L_u64;
  const uint64_t M_u64 = S_u64 * L_u64;
  const uint64_t z_bytes = T_u64 * kCz * 2ULL;
  const uint64_t pb_bytes = static_cast<uint64_t>(kHeads) * T_u64 * 2ULL;
  if (!mr_validate_dense_bf16(args->z_in, T_u64, kCz) ||
      mr_pb_bytes < pb_bytes ||
      !mr_ptr_aligned(mr_pb_out, 16ULL) || !mr_span_valid(mr_pb_out, pb_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const uint8_t* msa_m = args->masks ? args->masks->msa_mask_u8 : nullptr;
  const MrRange wr[] = {
      {mr_pb_out, pb_bytes},
      {args->ctx->scratch_ptr, args->ctx->scratch_bytes},
      {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes},
  };
  const MrRange rd[] = {
      {args->z_in.ptr, z_bytes},
      {seq_m, L_u64},
      {msa_m, M_u64},
      {w_base, kMrMsaRowBytes},
  };
  const MrRange t_r[] = {mr_tape_span(args->ctx)};
  if (mr_has_any_overlap(wr, 3, rd, 4) || mr_has_any_overlap(wr, 3, t_r, 1)) {
    return TC2_ERR_INVALID_ARG;
  }

  MrScratchBump sb(args->ctx->scratch_ptr, args->ctx->scratch_bytes);
  MrMaskMeta* mask_meta = nullptr;
  if (!sb.alloc(1ULL, &mask_meta)) return TC2_ERR_OOM;

  const int L = static_cast<int>(L_u64);
  const int S = static_cast<int>(S_u64);
  const MrWeights w = unpack_mr_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  mr_v2_pack_meta_only_kernel<<<1, 128, 0, stream>>>(seq_m, msa_m, mask_meta, S, L);
  dim3 g_pb(static_cast<unsigned>(L), static_cast<unsigned>((L + 63) / 64));
  mr_v2_pair_ln_proj_fwd_kernel<<<g_pb, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(args->z_in.ptr), w.ln_z_scale, w.ln_z_offset,
      w.w_feat2d, static_cast<__nv_bfloat16*>(mr_pb_out), mask_meta, L, args->eps);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

}  // namespace tc2::trunk
