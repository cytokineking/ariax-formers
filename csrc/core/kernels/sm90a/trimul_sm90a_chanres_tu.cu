// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0
// Isolated device TU for Wave 4-2 Hopper sm_90a 1-CTA/Channel Full-Plane-Resident TriMul.
// Conforms to frozen Tc2TriMulFwdArgs / Tc2TriMulBwdArgs ABI (zero cudaMalloc, CMDBUF=1 capture-safe).
#include "trimul_sm90a_chanres.cuh"

#include "tc2_arch_ops.h"
#include "tc2_raii.hpp"
#include "tc2_tape_abi.h"
#include "tc2_trunk_abi.h"
#include "tc2_weight_layout.hpp"
#include "tc2_weights_abi.h"

namespace tc2::sm90a_chanres {
namespace {

constexpr float kTaStartBiasScale = 5.656854249492381f;  // sqrt(32)

inline bool is_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

inline uint64_t align_up_256(uint64_t x) noexcept {
  uint64_t out = 0;
  return tc2::trunk::CheckedOffset::checked_align_up(x, TC2_CACHE_ALIGN, &out) ? out : UINT64_MAX;
}

inline int round_up_16(int x) noexcept { return ((x + 15) / 16) * 16; }
inline int round_up_64(int x) noexcept { return ((x + 63) / 64) * 64; }

inline bool range_valid(const void* p, uint64_t bytes) noexcept {
  if (!p) return bytes == 0;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  return bytes <= (UINT64_MAX - static_cast<uint64_t>(addr));
}

inline bool ranges_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa <= pb) return static_cast<uint64_t>(pb - pa) < a_bytes;
  return static_cast<uint64_t>(pa - pb) < b_bytes;
}

struct LiveRange {
  const void* ptr;
  uint64_t bytes;
  bool writable;
};

inline bool validate_live_ranges(const LiveRange* rs, int n) noexcept {
  for (int i = 0; i < n; ++i) {
    if (!range_valid(rs[i].ptr, rs[i].bytes)) return false;
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if ((rs[i].writable || rs[j].writable) &&
          ranges_overlap(rs[i].ptr, rs[i].bytes, rs[j].ptr, rs[j].bytes)) {
        return false;
      }
    }
  }
  return true;
}

struct TmSm90Weights {
  const bf* w1;
  const bf* wt5;
  const bf* wo;
  const bf* wgo;
  const float* bg_bias;
  const float* bp_bias;
  const float* bo_bias;
  const float* bgo_bias;
  const float* gi;
  const float* bi;
  const float* go;
  const float* bo_ln;
};

inline bool unpack_weights(
    const Tc2ExecContext* ctx, const Tc2Dims* dims, const Tc2SublayerWeightDesc* wdesc,
    int outgoing, TmSm90Weights* out, uint64_t* out_slab_bytes = nullptr, uint32_t* out_blk_idx = nullptr) {
  if (!ctx || !ctx->weight_slab_base || !dims || !wdesc || !out) return false;
  if (ctx->arch_id != TC2_ARCH_SM90A) return false;
  if (dims->N_blocks == 0u || dims->N_blocks > TC2_MAX_EVOFORMER_BLOCKS) return false;
  if (!is_aligned(ctx->weight_slab_base, TC2_WEIGHT_SLAB_ALIGN)) return false;

  const bool raw_blk = (wdesc->flags & TC2_WFLAG_RAW_BLOCK_PAYLOAD) != 0u;
  if (raw_blk && dims->N_blocks != 1u) return false;
  const uint64_t data_off = raw_blk ? 0ULL : tc2::trunk::wl_data_offset(dims->N_blocks);
  const uint64_t blk_bytes = tc2::trunk::wl_block_bytes(TC2_ARCH_SM90A);
  const uint64_t total_slab = raw_blk ? blk_bytes : tc2::trunk::wl_total_slab_bytes(TC2_ARCH_SM90A, dims->N_blocks);
  if (!range_valid(ctx->weight_slab_base, total_slab)) return false;
  if ((wdesc->offset % TC2_WEIGHT_SLAB_ALIGN) != 0ULL) return false;
  if (wdesc->offset < data_off || wdesc->offset > total_slab || wdesc->bytes > total_slab - wdesc->offset) {
    return false;
  }
  const uint64_t blk_idx = raw_blk ? 0ULL : ((wdesc->offset - data_off) / blk_bytes);
  if (blk_idx >= dims->N_blocks) return false;
  const Tc2BlockWeightOffsets expected_blk = raw_blk
      ? tc2::trunk::wl_compute_raw_block_offsets(TC2_ARCH_SM90A)
      : tc2::trunk::wl_compute_block_offsets(TC2_ARCH_SM90A, dims->N_blocks, static_cast<uint32_t>(blk_idx));
  const Tc2SublayerWeightDesc& exp = outgoing ? expected_blk.trimul_out : expected_blk.trimul_in;
  if (wdesc->offset != exp.offset || wdesc->bytes != exp.bytes ||
      wdesc->layout_kind != exp.layout_kind || wdesc->flags != exp.flags ||
      exp.layout_kind != TC2_WLAYOUT_SM90_TRIMUL_BF16 ||
      exp.bytes != tc2::trunk::TriMulSm90Layout::kTotalBytes) {
    return false;
  }
  if (out_slab_bytes) *out_slab_bytes = total_slab;
  if (out_blk_idx) *out_blk_idx = static_cast<uint32_t>(blk_idx);

  const uint8_t* base = static_cast<const uint8_t*>(ctx->weight_slab_base) + wdesc->offset;
  using L = tc2::trunk::TriMulSm90Layout;
  out->w1 = reinterpret_cast<const bf*>(base + L::kW1);
  out->wt5 = reinterpret_cast<const bf*>(base + L::kWt5);
  out->wo = reinterpret_cast<const bf*>(base + L::kWo);
  out->wgo = reinterpret_cast<const bf*>(base + L::kWgo);
  out->bg_bias = reinterpret_cast<const float*>(base + L::kBgBias);
  out->bp_bias = reinterpret_cast<const float*>(base + L::kBpBias);
  out->bo_bias = reinterpret_cast<const float*>(base + L::kBoBias);
  out->bgo_bias = reinterpret_cast<const float*>(base + L::kBgoBias);
  out->gi = reinterpret_cast<const float*>(base + L::kGi);
  out->bi = reinterpret_cast<const float*>(base + L::kBi);
  out->go = reinterpret_cast<const float*>(base + L::kGo);
  out->bo_ln = reinterpret_cast<const float*>(base + L::kBoLn);
  return true;
}

inline bool slice_in_bounds(const Tc2ExecContext* ctx, const Tc2TapeSlice& sl, uint64_t need) noexcept {
  if (!ctx || !ctx->tape_base || !is_aligned(ctx->tape_base, TC2_CACHE_ALIGN)) return false;
  if (!range_valid(ctx->tape_base, ctx->tape_bytes)) return false;
  return (sl.offset % TC2_CACHE_ALIGN == 0ULL) &&
         sl.offset <= ctx->tape_bytes && need <= sl.bytes && sl.bytes <= ctx->tape_bytes - sl.offset;
}

inline bool validate_block_tape(
    const Tc2ExecContext* ctx, const Tc2Dims* dims, const Tc2BlockTapeDesc* tape,
    uint32_t expected_blk_idx) noexcept {
  if (!ctx || !dims || !tape) return false;
  if (!ctx->tape_base || !is_aligned(ctx->tape_base, TC2_CACHE_ALIGN)) return false;
  if (!range_valid(ctx->tape_base, ctx->tape_bytes)) return false;
  if (tape->block_index >= dims->N_blocks || tape->block_index != expected_blk_idx) return false;
  if ((tape->block_offset % TC2_CACHE_ALIGN) != 0ULL ||
      tape->block_offset > ctx->tape_bytes ||
      tape->block_bytes > ctx->tape_bytes - tape->block_offset) {
    return false;
  }
  struct Span { uint64_t off, len; };
  constexpr int kMaxSpans = 42;
  Span spans[kMaxSpans];
  int n = 0;
  auto add = [&](const Tc2TapeSlice& sl) -> bool {
    if (sl.bytes == 0ULL) return true;
    if ((sl.offset % TC2_CACHE_ALIGN) != 0ULL) return false;
    if (sl.offset < tape->block_offset) return false;
    const uint64_t rel = sl.offset - tape->block_offset;
    if (rel > tape->block_bytes || sl.bytes > tape->block_bytes - rel) return false;
    if (n >= kMaxSpans) return false;
    spans[n++] = {sl.offset, sl.bytes};
    return true;
  };
  const bool alias_pair_in = (tape->opm_first != 0u) && ((tape->save_mask & TC2_SAVE_Z_BOUNDS) != 0u) &&
                             tape->pair_in.offset == tape->z_bounds[0].offset &&
                             tape->pair_in.bytes == tape->z_bounds[0].bytes;
  const bool alias_msa_in = ((tape->save_mask & TC2_SAVE_M_TRACK) != 0u) &&
                            tape->msa_in.offset == tape->msa_row_in.offset &&
                            tape->msa_in.bytes == tape->msa_row_in.bytes;
  if ((!alias_pair_in && !add(tape->pair_in)) || (!alias_msa_in && !add(tape->msa_in))) return false;
  for (int i = 0; i < 5; ++i) if (!add(tape->z_bounds[i])) return false;
  if (!add(tape->msa_row_in) || !add(tape->msa_col_in) || !add(tape->msa_trans_in) ||
      !add(tape->msa_trans_relu_1bit) || !add(tape->opm_in) || !add(tape->opm_left_proj) ||
      !add(tape->opm_right_proj) || !add(tape->pt_relu_1bit)) {
    return false;
  }
  for (int d = 0; d < 2; ++d) {
    if (!add(tape->tm_tri[d]) || !add(tape->tm_st_in[d]) || !add(tape->tm_st_out[d]) ||
        !add(tape->tm_ps[d]) || !add(tape->tm_gs[d]) || !add(tape->tm_planes[d]) ||
        !add(tape->ta_o[d]) || !add(tape->ta_lse[d]) || !add(tape->ta_st_in[d]) ||
        !add(tape->ta_qkvg[d]) || !add(tape->ta_bias[d])) {
      return false;
    }
  }
  for (int i = 0; i < 5; ++i) if (!add(tape->ln_stats[i])) return false;
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const bool ov = (spans[i].off <= spans[j].off)
                          ? (spans[j].off - spans[i].off) < spans[i].len
                          : (spans[i].off - spans[j].off) < spans[j].len;
      if (ov) return false;
    }
  }
  return true;
}

inline bool extract_seq_mask(const Tc2MaskViews* masks, uint32_t L, const uint8_t** out_mask) noexcept {
  *out_mask = nullptr;
  if (!masks) return true;
  if (masks->L != L) return false;
  if ((masks->mask_flags & TC2_MASK_PHYSICAL_PAD) != 0u && masks->seq_mask_u8 == nullptr) return false;
  *out_mask = masks->seq_mask_u8;
  return true;
}

inline bool pair_view_ok(const Tc2TensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && is_aligned(v.ptr, 16ULL) && v.dtype == TC2_DTYPE_BF16 &&
         v.rows >= T && v.cols == 128ULL && v.ld == 128ULL;
}

inline bool pair_view_ok(const Tc2ConstTensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && is_aligned(v.ptr, 16ULL) && v.dtype == TC2_DTYPE_BF16 &&
         v.rows >= T && v.cols == 128ULL && v.ld == 128ULL;
}

struct Bump {
  uint8_t* ptr;
  uint64_t off;
  uint64_t cap;
  void* alloc(uint64_t bytes) {
    uint64_t a = 0;
    if (!tc2::trunk::CheckedOffset::checked_align_up(bytes, TC2_CACHE_ALIGN, &a)) return nullptr;
    if (off > cap || a > cap - off) return nullptr;
    void* p = ptr + off;
    off += a;
    return p;
  }
};

inline bool make_plane_maps_208(
    PlaneMaps208* out, const void* base, uint64_t l64, uint64_t ls64, uint64_t ts64, const char* tag) {
  return make_map<3>(&out->m64, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, tag, CU_TENSOR_MAP_SWIZZLE_128B) &&
         make_map<3>(&out->mr16, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 16, 1}, tag, CU_TENSOR_MAP_SWIZZLE_128B) &&
         make_map<3>(&out->mc16, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {16, 64, 1}, tag, CU_TENSOR_MAP_SWIZZLE_32B) &&
         make_map<3>(&out->mcor, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {16, 16, 1}, tag, CU_TENSOR_MAP_SWIZZLE_32B);
}

inline bool bias_opt_valid(const BiasOutOpt* bopt) noexcept {
  if (!bopt || !bopt->bias_out) return true;
  return bopt->wb_ta && bopt->gamma_ta && bopt->beta_ta &&
         bopt->eps_ta > 0.f &&
         is_aligned(bopt->wb_ta, 16) && is_aligned(bopt->gamma_ta, 4) &&
         is_aligned(bopt->beta_ta, 4) && is_aligned(bopt->bias_out, 16);
}

}  // namespace

cudaError_t warmup_trimul_chanres(cudaStream_t stream) {
  cudaError_t e = ensure_smem(tm_chanres_k1_2cta<true>, k1_2c::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_k1_2cta<false>, k1_2c::SMEM, stream);
  if (e != cudaSuccess) return e;
  // 1-CTA/channel L <= 192
  e = ensure_smem(tm_chanres_ctr192<0, 0, false, true, 0, 0, true>, cr192::SMEM_FWD, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr192<0, 0, false, true, 0, 0, false>, cr192::SMEM_FWD, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr192<1, 1, false, true, 1, 1, true>, cr192::SMEM_FWD, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr192<1, 1, false, true, 1, 1, false>, cr192::SMEM_FWD, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr192<0, 1, true, true, 1, 1, true>, cr192::SMEM_BWD, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr192<0, 1, true, true, 1, 1, false>, cr192::SMEM_BWD, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr192<0, 0, true, false, 0, 1, true>, cr192::SMEM_BWD, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr192<0, 0, true, false, 0, 1, false>, cr192::SMEM_BWD, stream);
  if (e != cudaSuccess) return e;
  // 1-CTA/channel 192 < L <= 208
  e = ensure_smem(tm_chanres_ctr208<0, 0, false, true, 0, 0, true>, cr208::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr208<0, 0, false, true, 0, 0, false>, cr208::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr208<1, 1, false, true, 1, 1, true>, cr208::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr208<1, 1, false, true, 1, 1, false>, cr208::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr208<0, 1, true, true, 1, 1, true>, cr208::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr208<0, 1, true, true, 1, 1, false>, cr208::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr208<0, 0, true, false, 0, 1, true>, cr208::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_ctr208<0, 0, true, false, 0, 1, false>, cr208::SMEM, stream);
  if (e != cudaSuccess) return e;
  // Fallback 208 < L <= 256
  e = ensure_smem(tm_chanres_contract64<0, 0, false, false>, ct::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_contract64<0, 0, false, true>, ct::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_contract64<1, 1, false, false>, ct::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_contract64<1, 1, false, true>, ct::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_contract64<0, 1, true, false>, ct::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_contract64<0, 1, true, true>, ct::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_contract64<0, 0, true, false>, ct::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_contract64<0, 0, true, true>, ct::SMEM, stream);
  if (e != cudaSuccess) return e;
  // K3 (with and without fused TA_start pair-bias emission)
  e = ensure_smem(tm_chanres_k3_2cta<false, false, false>, k3_2c::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_k3_2cta<false, true, false>, k3_2c::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_k3_2cta<true, false, false>, k3_2c::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_k3_2cta<true, true, false>, k3_2c::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_k3_2cta<false, false, true>, k3_2c::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_k3_2cta<false, true, true>, k3_2c::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_k3_2cta<true, false, true>, k3_2c::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_k3_2cta<true, true, true>, k3_2c::SMEM, stream);
  if (e != cudaSuccess) return e;
  // B1 / B7
  e = ensure_smem(tm_chanres_b1_res<false>, b1r::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_b1_res<true>, b1r::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_b7_final<false, false, false>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_b7_final<true, false, false>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_b7_final<false, true, false>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_b7_final<true, true, false>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_b7_final<false, false, true>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_b7_final<true, false, true>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(tm_chanres_b7_final<false, true, true>, b7f::SMEM, stream);
  if (e != cudaSuccess) return e;
  return ensure_smem(tm_chanres_b7_final<true, true, true>, b7f::SMEM, stream);
}

Tc2Status launch_trimul_chanres_fwd_raw(
    int L, int Ls, float eps_in, float eps_out, int outgoing, bool add_res, bool save_for_bwd,
    const bf* z, const uint8_t* mask_u8, const TmSm90Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* planes_buf, bf* tri_buf, bf* xn_buf,
    bf* out, const BiasOutOpt* bias_opt, int force_fallback, cudaStream_t stream) {
  if (L < 128 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  if (Ls < L || (Ls % 8) != 0) return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!z || !out || !planes_buf || !tri_buf) return TC2_ERR_INVALID_ARG;
  if (save_for_bwd && !xn_buf) return TC2_ERR_INVALID_ARG;
  if (!bias_opt_valid(bias_opt)) return TC2_ERR_INVALID_ARG;
  if (!is_aligned(z, 16) || !is_aligned(out, 16) || !is_aligned(planes_buf, 16) || !is_aligned(tri_buf, 16) ||
      (save_for_bwd && !is_aligned(xn_buf, 16)) ||
      !is_aligned(w.w1, 16) || !is_aligned(w.wo, 16) || !is_aligned(w.wgo, 16) ||
      !is_aligned(w.bg_bias, 8) || !is_aligned(w.bp_bias, 8) ||
      !is_aligned(w.bo_bias, 8) || !is_aligned(w.bgo_bias, 8) ||
      !is_aligned(w.gi, 4) || !is_aligned(w.bi, 4) || !is_aligned(w.go, 4) || !is_aligned(w.bo_ln, 4) ||
      (keep_rate_ptr && !is_aligned(keep_rate_ptr, alignof(float)))) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool has_drop = (keep_u8 != nullptr);
  const bool emit_bias = (bias_opt != nullptr && bias_opt->bias_out != nullptr);
  const int T = L * L;
  const long Ts = static_cast<long>(L) * static_cast<long>(Ls);
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t ls64 = static_cast<uint64_t>(Ls);
  const uint64_t t64 = static_cast<uint64_t>(T);
  const uint64_t ts64 = static_cast<uint64_t>(Ts);
  const bool aligned_64 = (L == Ls) && ((L & 63) == 0);
  const bool aligned_192 = (L == 192);
  const bool use_cr192 = (force_fallback == 0) && (L <= 192) && (L >= 128);
  const bool use_cr208 = (force_fallback == 0) && (L > 192 && L <= 208);

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int sms = sm_count(dev);

  const bf* A = planes_buf;
  const bf* B = planes_buf + 128ULL * ts64;
  CUtensorMap tm_z{}, tm_w1{}, tm_xn{}, ma{}, mb{}, mo{}, tm_wo{}, tm_wg{}, tm_out{};
  PlaneMaps208 mp0{}, mp1{}, mp_dummy{};
  if (!make_map<2>(&tm_z, z, {128ULL, t64}, {256ULL}, {64, 64}, "cr_k1_z") ||
      !make_map<2>(&tm_w1, w.w1, {128ULL, 512ULL}, {256ULL}, {64, 64}, "cr_k1_w") ||
      (save_for_bwd && !make_map<2>(&tm_xn, xn_buf, {128ULL, t64}, {256ULL}, {64, 64}, "cr_k1_xn")) ||
      !make_map<2>(&tm_wo, w.wo, {128ULL, 128ULL}, {256ULL}, {64, 128}, "cr_k3_wo") ||
      !make_map<2>(&tm_wg, w.wgo, {128ULL, 128ULL}, {256ULL}, {64, 128}, "cr_k3_wg") ||
      !make_map<2>(&tm_out, out, {128ULL, t64}, {256ULL}, {64, 64}, "cr_k3_out")) {
    return TC2_ERR_INVALID_ARG;
  }
  if (use_cr208) {
    if (!make_plane_maps_208(&mp0, A, l64, ls64, ts64, "cr208_a") ||
        !make_plane_maps_208(&mp1, B, l64, ls64, ts64, "cr208_b") ||
        !make_map<3>(&mo, tri_buf, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "cr208_o")) {
      return TC2_ERR_INVALID_ARG;
    }
  } else {
    if (!make_map<3>(&ma, A, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "cr_ct_a") ||
        !make_map<3>(&mb, B, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "cr_ct_b") ||
        (use_cr192 && !make_map<3>(&mo, tri_buf, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "cr192_o"))) {
      return TC2_ERR_INVALID_ARG;
    }
  }

  cudaError_t se = save_for_bwd ? ensure_smem(tm_chanres_k1_2cta<true>, k1_2c::SMEM, stream)
                                : ensure_smem(tm_chanres_k1_2cta<false>, k1_2c::SMEM, stream);
  if (se != cudaSuccess) return TC2_ERR_CUDA;
  if (use_cr192) {
    se = outgoing
             ? (aligned_192 ? ensure_smem(tm_chanres_ctr192<0, 0, false, true, 0, 0, true>, cr192::SMEM_FWD, stream)
                            : ensure_smem(tm_chanres_ctr192<0, 0, false, true, 0, 0, false>, cr192::SMEM_FWD, stream))
             : (aligned_192 ? ensure_smem(tm_chanres_ctr192<1, 1, false, true, 1, 1, true>, cr192::SMEM_FWD, stream)
                            : ensure_smem(tm_chanres_ctr192<1, 1, false, true, 1, 1, false>, cr192::SMEM_FWD, stream));
  } else if (use_cr208) {
    const bool n8 = (L <= 200);
    se = outgoing
             ? (n8 ? ensure_smem(tm_chanres_ctr208<0, 0, false, true, 0, 0, true>, cr208::SMEM, stream)
                   : ensure_smem(tm_chanres_ctr208<0, 0, false, true, 0, 0, false>, cr208::SMEM, stream))
             : (n8 ? ensure_smem(tm_chanres_ctr208<1, 1, false, true, 1, 1, true>, cr208::SMEM, stream)
                   : ensure_smem(tm_chanres_ctr208<1, 1, false, true, 1, 1, false>, cr208::SMEM, stream));
  } else {
    se = outgoing ? (aligned_64 ? ensure_smem(tm_chanres_contract64<0, 0, false, true>, ct::SMEM, stream)
                                : ensure_smem(tm_chanres_contract64<0, 0, false, false>, ct::SMEM, stream))
                  : (aligned_64 ? ensure_smem(tm_chanres_contract64<1, 1, false, true>, ct::SMEM, stream)
                                : ensure_smem(tm_chanres_contract64<1, 1, false, false>, ct::SMEM, stream));
  }
  if (se != cudaSuccess) return TC2_ERR_CUDA;

  auto prep_k3 = [&]() -> cudaError_t {
    if (!emit_bias) {
      return add_res ? (has_drop ? ensure_smem(tm_chanres_k3_2cta<true, true, false>, k3_2c::SMEM, stream)
                                 : ensure_smem(tm_chanres_k3_2cta<true, false, false>, k3_2c::SMEM, stream))
                     : (has_drop ? ensure_smem(tm_chanres_k3_2cta<false, true, false>, k3_2c::SMEM, stream)
                                 : ensure_smem(tm_chanres_k3_2cta<false, false, false>, k3_2c::SMEM, stream));
    }
    return add_res ? (has_drop ? ensure_smem(tm_chanres_k3_2cta<true, true, true>, k3_2c::SMEM, stream)
                               : ensure_smem(tm_chanres_k3_2cta<true, false, true>, k3_2c::SMEM, stream))
                   : (has_drop ? ensure_smem(tm_chanres_k3_2cta<false, true, true>, k3_2c::SMEM, stream)
                               : ensure_smem(tm_chanres_k3_2cta<false, false, true>, k3_2c::SMEM, stream));
  };
  if (prep_k3() != cudaSuccess) return TC2_ERR_CUDA;

  const int nchunks = T / 64;
  const int grid_2c = std::min(nchunks, sms * 2);

  // 1. K1
  if (save_for_bwd) {
    tm_chanres_k1_2cta<true><<<grid_2c, k1_2c::NTHR, k1_2c::SMEM, stream>>>(
        L, Ls, T, Ts, nchunks, eps_in, tm_z, tm_w1, tm_xn,
        mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, planes_buf);
  } else {
    tm_chanres_k1_2cta<false><<<grid_2c, k1_2c::NTHR, k1_2c::SMEM, stream>>>(
        L, Ls, T, Ts, nchunks, eps_in, tm_z, tm_w1, tm_z,
        mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, planes_buf);
  }
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  // 2. Contraction (1 CTA/channel full-plane-resident for L <= 208; 2 CTA/SM fallback for L > 208)
  if (use_cr192) {
    if (outgoing) {
      if (aligned_192) {
        tm_chanres_ctr192<0, 0, false, true, 0, 0, true><<<128, cr192::NTHR, cr192::SMEM_FWD, stream>>>(
            L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, tri_buf, nullptr);
      } else {
        tm_chanres_ctr192<0, 0, false, true, 0, 0, false><<<128, cr192::NTHR, cr192::SMEM_FWD, stream>>>(
            L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, tri_buf, nullptr);
      }
    } else {
      if (aligned_192) {
        tm_chanres_ctr192<1, 1, false, true, 1, 1, true><<<128, cr192::NTHR, cr192::SMEM_FWD, stream>>>(
            L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, tri_buf, nullptr);
      } else {
        tm_chanres_ctr192<1, 1, false, true, 1, 1, false><<<128, cr192::NTHR, cr192::SMEM_FWD, stream>>>(
            L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, tri_buf, nullptr);
      }
    }
  } else if (use_cr208) {
    const bool n8 = (L <= 200);
    if (outgoing) {
      if (n8) {
        tm_chanres_ctr208<0, 0, false, true, 0, 0, true><<<128, cr208::NTHR, cr208::SMEM, stream>>>(
            L, Ls, Ts, mp0, mp1, mp_dummy, mo, mo, nullptr, tri_buf, nullptr);
      } else {
        tm_chanres_ctr208<0, 0, false, true, 0, 0, false><<<128, cr208::NTHR, cr208::SMEM, stream>>>(
            L, Ls, Ts, mp0, mp1, mp_dummy, mo, mo, nullptr, tri_buf, nullptr);
      }
    } else {
      if (n8) {
        tm_chanres_ctr208<1, 1, false, true, 1, 1, true><<<128, cr208::NTHR, cr208::SMEM, stream>>>(
            L, Ls, Ts, mp0, mp1, mp_dummy, mo, mo, nullptr, tri_buf, nullptr);
      } else {
        tm_chanres_ctr208<1, 1, false, true, 1, 1, false><<<128, cr208::NTHR, cr208::SMEM, stream>>>(
            L, Ls, Ts, mp0, mp1, mp_dummy, mo, mo, nullptr, tri_buf, nullptr);
      }
    }
  } else {
    const int mt = (L + 63) / 64, nt = (L + 63) / 64;
    const int ntiles_ct = 128 * mt * nt;
    const int grid_ct = std::min(ntiles_ct, sms * 2);
    if (outgoing) {
      if (aligned_64) {
        tm_chanres_contract64<0, 0, false, true><<<grid_ct, ct::NTHR, ct::SMEM, stream>>>(
            L, Ls, Ts, mt, nt, ntiles_ct, ma, mb, ma, mb, nullptr, tri_buf, nullptr);
      } else {
        tm_chanres_contract64<0, 0, false, false><<<grid_ct, ct::NTHR, ct::SMEM, stream>>>(
            L, Ls, Ts, mt, nt, ntiles_ct, ma, mb, ma, mb, nullptr, tri_buf, nullptr);
      }
    } else {
      if (aligned_64) {
        tm_chanres_contract64<1, 1, false, true><<<grid_ct, ct::NTHR, ct::SMEM, stream>>>(
            L, Ls, Ts, mt, nt, ntiles_ct, ma, mb, ma, mb, nullptr, tri_buf, nullptr);
      } else {
        tm_chanres_contract64<1, 1, false, false><<<grid_ct, ct::NTHR, ct::SMEM, stream>>>(
            L, Ls, Ts, mt, nt, ntiles_ct, ma, mb, ma, mb, nullptr, tri_buf, nullptr);
      }
    }
  }
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  // 3. K3 (optional TM_in -> TA_start fused pair-bias emission)
  BiasOutOpt bopt{};
  if (emit_bias) bopt = *bias_opt;
  auto run_k3 = [&](auto kfn) -> cudaError_t {
    kfn<<<grid_2c, k3_2c::NTHR, k3_2c::SMEM, stream>>>(
        L, Ls, T, Ts, nchunks, eps_in, eps_out, tm_wo, tm_wg, tm_z, tm_out,
        tri_buf, z, mask_u8, w.gi, w.bi, w.go, w.bo_ln, w.bo_bias, w.bgo_bias, keep_u8, keep_rate_ptr, bopt);
    return cudaGetLastError();
  };
  cudaError_t e = cudaSuccess;
  if (!emit_bias) {
    e = add_res
            ? (has_drop ? run_k3(tm_chanres_k3_2cta<true, true, false>) : run_k3(tm_chanres_k3_2cta<true, false, false>))
            : (has_drop ? run_k3(tm_chanres_k3_2cta<false, true, false>) : run_k3(tm_chanres_k3_2cta<false, false, false>));
  } else {
    e = add_res
            ? (has_drop ? run_k3(tm_chanres_k3_2cta<true, true, true>) : run_k3(tm_chanres_k3_2cta<true, false, true>))
            : (has_drop ? run_k3(tm_chanres_k3_2cta<false, true, true>) : run_k3(tm_chanres_k3_2cta<false, false, true>));
  }
  return (e == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status launch_trimul_chanres_bwd_raw(
    int L, int Ls, float eps_in, float eps_out, int outgoing, bool add_res, bool add_dz, bool preserve_fp32_res,
    const bf* x, const bf* dy, const uint8_t* mask_u8, const TmSm90Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const bf* planes_buf, const bf* tri_buf, const bf* xn_buf,
    bf* dg_ws, bf* dt_ws, bf* dl_ws, bf* dr_ws,
    bf* dx_out, int force_fallback, cudaStream_t stream) {
  if (L < 128 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  if (Ls < L || (Ls % 8) != 0) return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!x || !dy || !dx_out || !planes_buf || !tri_buf || !xn_buf || !dg_ws || !dt_ws || !dl_ws || !dr_ws) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_aligned(x, 16) || !is_aligned(dy, 16) || !is_aligned(dx_out, 16) ||
      !is_aligned(planes_buf, 16) || !is_aligned(tri_buf, 16) || !is_aligned(xn_buf, 16) ||
      !is_aligned(dg_ws, 16) || !is_aligned(dt_ws, 16) || !is_aligned(dl_ws, 16) || !is_aligned(dr_ws, 16) ||
      !is_aligned(w.w1, 16) || !is_aligned(w.wt5, 16) || !is_aligned(w.wo, 16) || !is_aligned(w.wgo, 16) ||
      !is_aligned(w.bg_bias, 8) || !is_aligned(w.bp_bias, 8) ||
      !is_aligned(w.bo_bias, 8) || !is_aligned(w.bgo_bias, 8) ||
      !is_aligned(w.gi, 4) || !is_aligned(w.bi, 4) || !is_aligned(w.go, 4) || !is_aligned(w.bo_ln, 4) ||
      (keep_rate_ptr && !is_aligned(keep_rate_ptr, alignof(float)))) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool has_drop = (keep_u8 != nullptr);
  const int T = L * L;
  const long Ts = static_cast<long>(L) * static_cast<long>(Ls);
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t ls64 = static_cast<uint64_t>(Ls);
  const uint64_t t64 = static_cast<uint64_t>(T);
  const uint64_t ts64 = static_cast<uint64_t>(Ts);
  const bool aligned_64 = (L == Ls) && ((L & 63) == 0);
  const bool aligned_192 = (L == 192);
  const bool use_cr192 = (force_fallback == 0) && (L <= 192) && (L >= 128);
  const bool use_cr208 = (force_fallback == 0) && (L > 192 && L <= 208);

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int sms = sm_count(dev);

  const bf* A = planes_buf;
  const bf* B = planes_buf + 128ULL * ts64;
  CUtensorMap tm_wo{}, tm_wg{}, tm_xn{}, tm_dy{}, tm_dg{}, mdt{}, ma{}, mb{}, mdl{}, mdr{}, tm_w1{}, tm_wt5{}, tm_x{}, tm_dx{};
  PlaneMaps208 mp0{}, mp1{}, mp2{};
  if (!make_map<2>(&tm_wo, w.wo, {128ULL, 128ULL}, {256ULL}, {64, 128}, "cr_b1_wo") ||
      !make_map<2>(&tm_wg, w.wgo, {128ULL, 128ULL}, {256ULL}, {64, 128}, "cr_b1_wg") ||
      !make_map<2>(&tm_xn, xn_buf, {128ULL, t64}, {256ULL}, {64, 64}, "cr_b1_xn") ||
      !make_map<2>(&tm_dy, dy, {128ULL, t64}, {256ULL}, {64, 64}, "cr_b1_dy") ||
      !make_map<2>(&tm_dg, dg_ws, {128ULL, t64}, {256ULL}, {64, 64}, "cr_b1_dg") ||
      !make_map<2>(&tm_w1, w.w1, {128ULL, 512ULL}, {256ULL}, {64, 64}, "cr_b7_w1") ||
      !make_map<2>(&tm_wt5, w.wt5, {128ULL, 640ULL}, {256ULL}, {64, 128}, "cr_b7_wt5") ||
      !make_map<2>(&tm_x, x, {128ULL, t64}, {256ULL}, {64, 64}, "cr_b7_x") ||
      !make_map<2>(&tm_dx, dx_out, {128ULL, t64}, {256ULL}, {64, 64}, "cr_b7_dx")) {
    return TC2_ERR_INVALID_ARG;
  }
  if (use_cr208) {
    if (!make_plane_maps_208(&mp0, dt_ws, l64, ls64, ts64, "cr208_dt") ||
        !make_plane_maps_208(&mp1, B, l64, ls64, ts64, "cr208_b") ||
        !make_plane_maps_208(&mp2, A, l64, ls64, ts64, "cr208_a") ||
        !make_map<3>(&mdl, dl_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "cr208_dl") ||
        !make_map<3>(&mdr, dr_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "cr208_dr")) {
      return TC2_ERR_INVALID_ARG;
    }
  } else {
    if (!make_map<3>(&mdt, dt_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "cr_bc_dt") ||
        !make_map<3>(&ma, A, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "cr_bc_a") ||
        !make_map<3>(&mb, B, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "cr_bc_b") ||
        (use_cr192 && !make_map<3>(&mdl, dl_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "cr192_dl")) ||
        (use_cr192 && !make_map<3>(&mdr, dr_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "cr192_dr"))) {
      return TC2_ERR_INVALID_ARG;
    }
  }

  cudaError_t se = has_drop ? ensure_smem(tm_chanres_b1_res<true>, b1r::SMEM, stream)
                            : ensure_smem(tm_chanres_b1_res<false>, b1r::SMEM, stream);
  if (se != cudaSuccess) return TC2_ERR_CUDA;
  if (use_cr192) {
    se = outgoing
             ? (aligned_192 ? ensure_smem(tm_chanres_ctr192<0, 1, true, true, 1, 1, true>, cr192::SMEM_BWD, stream)
                            : ensure_smem(tm_chanres_ctr192<0, 1, true, true, 1, 1, false>, cr192::SMEM_BWD, stream))
             : (aligned_192 ? ensure_smem(tm_chanres_ctr192<0, 0, true, false, 0, 1, true>, cr192::SMEM_BWD, stream)
                            : ensure_smem(tm_chanres_ctr192<0, 0, true, false, 0, 1, false>, cr192::SMEM_BWD, stream));
  } else if (use_cr208) {
    const bool n8 = (L <= 200);
    se = outgoing
             ? (n8 ? ensure_smem(tm_chanres_ctr208<0, 1, true, true, 1, 1, true>, cr208::SMEM, stream)
                   : ensure_smem(tm_chanres_ctr208<0, 1, true, true, 1, 1, false>, cr208::SMEM, stream))
             : (n8 ? ensure_smem(tm_chanres_ctr208<0, 0, true, false, 0, 1, true>, cr208::SMEM, stream)
                   : ensure_smem(tm_chanres_ctr208<0, 0, true, false, 0, 1, false>, cr208::SMEM, stream));
  } else {
    se = outgoing ? (aligned_64 ? ensure_smem(tm_chanres_contract64<0, 1, true, true>, ct::SMEM, stream)
                                : ensure_smem(tm_chanres_contract64<0, 1, true, false>, ct::SMEM, stream))
                  : (aligned_64 ? ensure_smem(tm_chanres_contract64<0, 0, true, true>, ct::SMEM, stream)
                                : ensure_smem(tm_chanres_contract64<0, 0, true, false>, ct::SMEM, stream));
  }
  if (se != cudaSuccess) return TC2_ERR_CUDA;
  if (preserve_fp32_res) {
    se = add_res ? (add_dz ? ensure_smem(tm_chanres_b7_final<true, true, true>, b7f::SMEM, stream)
                           : ensure_smem(tm_chanres_b7_final<true, false, true>, b7f::SMEM, stream))
                 : (add_dz ? ensure_smem(tm_chanres_b7_final<false, true, true>, b7f::SMEM, stream)
                           : ensure_smem(tm_chanres_b7_final<false, false, true>, b7f::SMEM, stream));
  } else {
    se = add_res ? (add_dz ? ensure_smem(tm_chanres_b7_final<true, true, false>, b7f::SMEM, stream)
                           : ensure_smem(tm_chanres_b7_final<true, false, false>, b7f::SMEM, stream))
                 : (add_dz ? ensure_smem(tm_chanres_b7_final<false, true, false>, b7f::SMEM, stream)
                           : ensure_smem(tm_chanres_b7_final<false, false, false>, b7f::SMEM, stream));
  }
  if (se != cudaSuccess) return TC2_ERR_CUDA;

  const int nchunks = T / 64;
  const int ntiles = (nchunks + 1) / 2;
  const int grid_res = std::min(ntiles, sms);
  const int grid_tok = std::min(nchunks, sms * 2);

  // 1. B1
  if (has_drop) {
    tm_chanres_b1_res<true><<<grid_res, b1r::NTHR, b1r::SMEM, stream>>>(
        L, Ls, T, Ts, nchunks, ntiles, eps_out, tm_wo, tm_wg, tm_xn, tm_dy, tm_dg,
        tri_buf, w.go, w.bo_ln, w.bo_bias, w.bgo_bias, mask_u8, keep_u8, keep_rate_ptr, dt_ws);
  } else {
    tm_chanres_b1_res<false><<<grid_res, b1r::NTHR, b1r::SMEM, stream>>>(
        L, Ls, T, Ts, nchunks, ntiles, eps_out, tm_wo, tm_wg, tm_xn, tm_dy, tm_dg,
        tri_buf, w.go, w.bo_ln, w.bo_bias, w.bgo_bias, mask_u8, nullptr, nullptr, dt_ws);
  }
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  // 2. 1-CTA/channel backward contraction (dC pinned, B -> A loaded ONCE!)
  if (use_cr192) {
    // Outgoing: op0 = (dC, B, 0, 1) -> dl, op1 = (dC, A, 1, 1) -> dr (SLOT0_IS_A=true)
    // Incoming (W3A-1 pre-swapped A=right, B=left): op0 = (B, dC, 0, 0) -> dl, op1 = (A, dC, 0, 1) -> dr (SLOT0_IS_A=false)
    if (outgoing) {
      if (aligned_192) {
        tm_chanres_ctr192<0, 1, true, true, 1, 1, true><<<128, cr192::NTHR, cr192::SMEM_BWD, stream>>>(
            L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dl_ws, dr_ws);
      } else {
        tm_chanres_ctr192<0, 1, true, true, 1, 1, false><<<128, cr192::NTHR, cr192::SMEM_BWD, stream>>>(
            L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dl_ws, dr_ws);
      }
    } else {
      if (aligned_192) {
        tm_chanres_ctr192<0, 0, true, false, 0, 1, true><<<128, cr192::NTHR, cr192::SMEM_BWD, stream>>>(
            L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dl_ws, dr_ws);
      } else {
        tm_chanres_ctr192<0, 0, true, false, 0, 1, false><<<128, cr192::NTHR, cr192::SMEM_BWD, stream>>>(
            L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dl_ws, dr_ws);
      }
    }
  } else if (use_cr208) {
    const bool n8 = (L <= 200);
    if (outgoing) {
      if (n8) {
        tm_chanres_ctr208<0, 1, true, true, 1, 1, true><<<128, cr208::NTHR, cr208::SMEM, stream>>>(
            L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws);
      } else {
        tm_chanres_ctr208<0, 1, true, true, 1, 1, false><<<128, cr208::NTHR, cr208::SMEM, stream>>>(
            L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws);
      }
    } else {
      if (n8) {
        tm_chanres_ctr208<0, 0, true, false, 0, 1, true><<<128, cr208::NTHR, cr208::SMEM, stream>>>(
            L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws);
      } else {
        tm_chanres_ctr208<0, 0, true, false, 0, 1, false><<<128, cr208::NTHR, cr208::SMEM, stream>>>(
            L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws);
      }
    }
  } else {
    const int mt = (L + 63) / 64, nt = (L + 63) / 64;
    const int ntiles_ct = 128 * mt * nt;
    const int grid_ct = std::min(2 * ntiles_ct, sms * 2);
    if (outgoing) {
      if (aligned_64) {
        tm_chanres_contract64<0, 1, true, true><<<grid_ct, ct::NTHR, ct::SMEM, stream>>>(
            L, Ls, Ts, mt, nt, ntiles_ct, mdt, mb, mdt, ma, mask_u8, dl_ws, dr_ws);
      } else {
        tm_chanres_contract64<0, 1, true, false><<<grid_ct, ct::NTHR, ct::SMEM, stream>>>(
            L, Ls, Ts, mt, nt, ntiles_ct, mdt, mb, mdt, ma, mask_u8, dl_ws, dr_ws);
      }
    } else {
      if (aligned_64) {
        tm_chanres_contract64<0, 0, true, true><<<grid_ct, ct::NTHR, ct::SMEM, stream>>>(
            L, Ls, Ts, mt, nt, ntiles_ct, mb, mdt, ma, mdt, mask_u8, dl_ws, dr_ws);
      } else {
        tm_chanres_contract64<0, 0, true, false><<<grid_ct, ct::NTHR, ct::SMEM, stream>>>(
            L, Ls, Ts, mt, nt, ntiles_ct, mb, mdt, ma, mdt, mask_u8, dl_ws, dr_ws);
      }
    }
  }
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  // 3. B7
  auto run_b7 = [&](auto kfn) -> cudaError_t {
    kfn<<<grid_tok, b7f::NTHR, b7f::SMEM, stream>>>(
        L, Ls, T, Ts, nchunks, eps_in, tm_w1, tm_wt5, tm_xn, tm_dg, tm_x, tm_dx,
        dl_ws, dr_ws, dy, mask_u8, w.gi, w.bi, w.bg_bias, w.bp_bias, dx_out);
    return cudaGetLastError();
  };
  cudaError_t e = cudaSuccess;
  if (preserve_fp32_res) {
    e = add_res
            ? (add_dz ? run_b7(tm_chanres_b7_final<true, true, true>) : run_b7(tm_chanres_b7_final<true, false, true>))
            : (add_dz ? run_b7(tm_chanres_b7_final<false, true, true>) : run_b7(tm_chanres_b7_final<false, false, true>));
  } else {
    e = add_res
            ? (add_dz ? run_b7(tm_chanres_b7_final<true, true, false>) : run_b7(tm_chanres_b7_final<true, false, false>))
            : (add_dz ? run_b7(tm_chanres_b7_final<false, true, false>) : run_b7(tm_chanres_b7_final<false, false, false>));
  }
  return (e == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

// ---------------------------------------------------------------------------
// Frozen ABI entrypoints (Tc2TriMulFwdArgs / Tc2TriMulBwdArgs)
// ---------------------------------------------------------------------------
Tc2Status tc2_sm90a_trimul_chanres_fwd(const Tc2TriMulFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->ctx->arch_id != TC2_ARCH_SM90A) return TC2_ERR_UNSUPPORTED_ARCH;
  if (args->ln_stats_out.valid != 0) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != C) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L < 128 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t T = l64 * l64;
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->z_out, T)) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr && !is_aligned(args->keep_rate_ptr, alignof(float))) return TC2_ERR_INVALID_ARG;

  const uint8_t* mask_u8 = nullptr;
  if (!extract_seq_mask(args->masks, static_cast<uint32_t>(L), &mask_u8)) return TC2_ERR_INVALID_ARG;

  const int outgoing = args->outgoing ? 1 : 0;
  const int dir = outgoing ? 0 : 1;
  TmSm90Weights w{};
  uint64_t total_slab_bytes = 0;
  uint32_t w_blk_idx = 0;
  if (!unpack_weights(args->ctx, args->dims, args->weights, outgoing, &w, &total_slab_bytes, &w_blk_idx)) {
    return TC2_ERR_INVALID_ARG;
  }

  const int Ls_pad64 = round_up_64(L);
  const int Ls_pad16 = round_up_16(L);
  const uint64_t tri_bytes_min = T * C * 2ULL;
  const uint64_t pl_bytes_min = T * 2ULL * C * 2ULL;
  const uint64_t tri_bytes_pad16 = l64 * static_cast<uint64_t>(Ls_pad16) * C * 2ULL;
  const uint64_t pl_bytes_pad16 = 2ULL * tri_bytes_pad16;
  const uint64_t tri_bytes_pad64 = l64 * static_cast<uint64_t>(Ls_pad64) * C * 2ULL;
  const uint64_t pl_bytes_pad64 = 2ULL * tri_bytes_pad64;
  const bool save = (args->save_for_bwd != 0);
  bool effective_save = save;
  int Ls = L;
  uint64_t pl_span = pl_bytes_min;
  uint64_t tri_span = tri_bytes_min;
  uint64_t xn_span = 0ULL;

  bf* planes = nullptr;
  bf* tri = nullptr;
  bf* xn = nullptr;
  if (save) {
    if (!args->tape) return TC2_ERR_INVALID_ARG;
    const Tc2TapeSlice& s_pl = args->tape->tm_planes[dir];
    const Tc2TapeSlice& s_tri = args->tape->tm_tri[dir];
    const Tc2TapeSlice& s_ps = args->tape->tm_ps[dir];
    if (args->tape->save_mask == TC2_SAVE_MASK_TIER_1_ENTRY) {
      if (s_pl.bytes != 0 || s_tri.bytes != 0 || s_ps.bytes != 0) return TC2_ERR_INVALID_ARG;
      effective_save = false;
    } else {
      const uint32_t req_mask = TC2_SAVE_TRIMUL_TRI | TC2_SAVE_TM_PROJ_GATE | TC2_SAVE_TM_PLANES;
      if ((args->tape->save_mask & req_mask) != req_mask) return TC2_ERR_INVALID_ARG;
      if (args->tape->tm_gs[dir].bytes != 0ULL || args->tape->tm_st_in[dir].bytes != 0ULL ||
          args->tape->tm_st_out[dir].bytes != 0ULL) {
        return TC2_ERR_INVALID_ARG;
      }
      const uint32_t tm_l_pad = args->tape->tm_l_pad;
      if (tm_l_pad != static_cast<uint32_t>(L) &&
          tm_l_pad != static_cast<uint32_t>(Ls_pad16) &&
          tm_l_pad != static_cast<uint32_t>(Ls_pad64)) {
        return TC2_ERR_INVALID_ARG;
      }
      if (!validate_block_tape(args->ctx, args->dims, args->tape, w_blk_idx)) return TC2_ERR_INVALID_ARG;
      const uint64_t tm_T_abi = static_cast<uint64_t>(tm_l_pad) * static_cast<uint64_t>(tm_l_pad);
      const uint64_t need_tri_abi = tm_T_abi * C * 2ULL;
      const uint64_t need_pl_abi = 2ULL * need_tri_abi;
      if (!slice_in_bounds(args->ctx, s_pl, need_pl_abi) ||
          !slice_in_bounds(args->ctx, s_tri, need_tri_abi) ||
          !slice_in_bounds(args->ctx, s_ps, need_tri_abi)) {
        return TC2_ERR_INVALID_ARG;
      }
      uint8_t* tape_base = static_cast<uint8_t*>(args->ctx->tape_base);
      Ls = static_cast<int>(tm_l_pad);
      planes = reinterpret_cast<bf*>(tape_base + s_pl.offset);
      tri = reinterpret_cast<bf*>(tape_base + s_tri.offset);
      xn = reinterpret_cast<bf*>(tape_base + s_ps.offset);
      pl_span = s_pl.bytes;
      tri_span = s_tri.bytes;
      xn_span = s_ps.bytes;
    }
  }
  if (!effective_save) {
    if (!args->ctx->scratch_ptr) return TC2_ERR_OOM;
    if (!is_aligned(args->ctx->scratch_ptr, TC2_CACHE_ALIGN)) return TC2_ERR_INVALID_ARG;
    Bump scratch{static_cast<uint8_t*>(args->ctx->scratch_ptr), 0, args->ctx->scratch_bytes};
    if (L <= 208 && Ls_pad16 > L &&
        scratch.cap >= align_up_256(pl_bytes_pad16) + align_up_256(tri_bytes_pad16)) {
      Ls = Ls_pad16;
      pl_span = pl_bytes_pad16;
      tri_span = tri_bytes_pad16;
    } else if (Ls_pad64 > L &&
               scratch.cap >= align_up_256(pl_bytes_pad64) + align_up_256(tri_bytes_pad64)) {
      Ls = Ls_pad64;
      pl_span = pl_bytes_pad64;
      tri_span = tri_bytes_pad64;
    } else {
      Ls = L;
      pl_span = pl_bytes_min;
      tri_span = tri_bytes_min;
    }
    planes = static_cast<bf*>(scratch.alloc(pl_span));
    tri = static_cast<bf*>(scratch.alloc(tri_span));
  }
  if (!planes || !tri) return TC2_ERR_OOM;

  const LiveRange ranges[] = {
      {args->z_in.ptr, tri_bytes_min, false},
      {args->z_out.ptr, tri_bytes_min, true},
      {planes, pl_span, true},
      {tri, tri_span, true},
      {xn, xn_span, true},
      {args->ctx->weight_slab_base, total_slab_bytes, false},
      {mask_u8, mask_u8 ? l64 : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? (l64 * C) : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL, false},
  };
  if (!validate_live_ranges(ranges, static_cast<int>(sizeof(ranges) / sizeof(ranges[0])))) {
    return TC2_ERR_INVALID_ARG;
  }

  return launch_trimul_chanres_fwd_raw(
      L, Ls, args->eps_in, args->eps_out, outgoing, args->add_residual != 0, effective_save,
      static_cast<const bf*>(args->z_in.ptr), mask_u8, w,
      args->keep_u8, args->keep_rate_ptr,
      planes, tri, xn,
      static_cast<bf*>(args->z_out.ptr),
      nullptr, 0,
      static_cast<cudaStream_t>(args->ctx->stream));
}

Tc2Status tc2_sm90a_trimul_chanres_bwd(const Tc2TriMulBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) return TC2_ERR_INVALID_ARG;
  if (args->ctx->arch_id != TC2_ARCH_SM90A) return TC2_ERR_UNSUPPORTED_ARCH;
  if (args->dims->C_z != C) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L < 128 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t T = l64 * l64;
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->dz_out, T) || !pair_view_ok(args->dz_in, T)) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr && !is_aligned(args->keep_rate_ptr, alignof(float))) return TC2_ERR_INVALID_ARG;

  const uint8_t* mask_u8 = nullptr;
  if (!extract_seq_mask(args->masks, static_cast<uint32_t>(L), &mask_u8)) return TC2_ERR_INVALID_ARG;

  const int outgoing = args->outgoing ? 1 : 0;
  const int dir = outgoing ? 0 : 1;
  TmSm90Weights w{};
  uint64_t total_slab_bytes = 0;
  uint32_t w_blk_idx = 0;
  if (!unpack_weights(args->ctx, args->dims, args->weights, outgoing, &w, &total_slab_bytes, &w_blk_idx)) {
    return TC2_ERR_INVALID_ARG;
  }

  const uint32_t req_mask = TC2_SAVE_TRIMUL_TRI | TC2_SAVE_TM_PROJ_GATE | TC2_SAVE_TM_PLANES;
  if ((args->tape->save_mask & req_mask) != req_mask) return TC2_ERR_INVALID_ARG;
  if (args->tape->tm_gs[dir].bytes != 0ULL || args->tape->tm_st_in[dir].bytes != 0ULL ||
      args->tape->tm_st_out[dir].bytes != 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }

  const int Ls_pad16 = round_up_16(L);
  const int Ls_pad64 = round_up_64(L);
  const uint32_t tm_l_pad = args->tape->tm_l_pad;
  if (tm_l_pad != static_cast<uint32_t>(L) &&
      tm_l_pad != static_cast<uint32_t>(Ls_pad16) &&
      tm_l_pad != static_cast<uint32_t>(Ls_pad64)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!validate_block_tape(args->ctx, args->dims, args->tape, w_blk_idx)) return TC2_ERR_INVALID_ARG;
  const int Ls = static_cast<int>(tm_l_pad);

  const uint64_t tri_bytes_min = T * C * 2ULL;
  const uint64_t tri_bytes_pad = l64 * static_cast<uint64_t>(Ls) * C * 2ULL;
  const uint64_t tm_T_abi = static_cast<uint64_t>(tm_l_pad) * static_cast<uint64_t>(tm_l_pad);
  const uint64_t need_tri_abi = tm_T_abi * C * 2ULL;
  const uint64_t need_pl_abi = 2ULL * need_tri_abi;

  const Tc2TapeSlice& s_pl = args->tape->tm_planes[dir];
  const Tc2TapeSlice& s_tri = args->tape->tm_tri[dir];
  const Tc2TapeSlice& s_ps = args->tape->tm_ps[dir];
  if (!slice_in_bounds(args->ctx, s_pl, need_pl_abi) ||
      !slice_in_bounds(args->ctx, s_tri, need_tri_abi) ||
      !slice_in_bounds(args->ctx, s_ps, need_tri_abi)) {
    return TC2_ERR_INVALID_ARG;
  }
  uint8_t* tape_base = static_cast<uint8_t*>(args->ctx->tape_base);
  const uint64_t ws_pad = (Ls > L) ? tri_bytes_pad : tri_bytes_min;
  if (!args->ctx->scratch_ptr) return TC2_ERR_OOM;
  if (!is_aligned(args->ctx->scratch_ptr, TC2_CACHE_ALIGN)) return TC2_ERR_INVALID_ARG;
  if (args->ctx->scratch_bytes < (align_up_256(tri_bytes_min) + 3ULL * align_up_256(ws_pad))) {
    return TC2_ERR_OOM;
  }
  const bf* planes = reinterpret_cast<const bf*>(tape_base + s_pl.offset);
  const bf* tri = reinterpret_cast<const bf*>(tape_base + s_tri.offset);
  const bf* xn = reinterpret_cast<const bf*>(tape_base + s_ps.offset);

  Bump scratch{static_cast<uint8_t*>(args->ctx->scratch_ptr), 0, args->ctx->scratch_bytes};
  bf* dg_ws = static_cast<bf*>(scratch.alloc(tri_bytes_min));
  bf* dt_ws = static_cast<bf*>(scratch.alloc(ws_pad));
  bf* dl_ws = static_cast<bf*>(scratch.alloc(ws_pad));
  bf* dr_ws = static_cast<bf*>(scratch.alloc(ws_pad));
  if (!dg_ws || !dt_ws || !dl_ws || !dr_ws) return TC2_ERR_OOM;

  const LiveRange ranges[] = {
      {args->z_in.ptr, tri_bytes_min, false},
      {args->dz_out.ptr, tri_bytes_min, false},
      {args->dz_in.ptr, tri_bytes_min, true},
      {planes, s_pl.bytes, false},
      {tri, s_tri.bytes, false},
      {xn, s_ps.bytes, false},
      {dg_ws, tri_bytes_min, true},
      {dt_ws, ws_pad, true},
      {dl_ws, ws_pad, true},
      {dr_ws, ws_pad, true},
      {args->ctx->weight_slab_base, total_slab_bytes, false},
      {mask_u8, mask_u8 ? l64 : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? (l64 * C) : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL, false},
  };
  if (!validate_live_ranges(ranges, static_cast<int>(sizeof(ranges) / sizeof(ranges[0])))) {
    return TC2_ERR_INVALID_ARG;
  }

  return launch_trimul_chanres_bwd_raw(
      L, Ls, args->eps_in, args->eps_out, outgoing, args->add_residual != 0,
      args->cotangent.add_dz != 0, args->cotangent.preserve_fp32_res_round != 0,
      static_cast<const bf*>(args->z_in.ptr),
      static_cast<const bf*>(args->dz_out.ptr), mask_u8, w,
      args->keep_u8, args->keep_rate_ptr,
      planes, tri, xn, dg_ws, dt_ws, dl_ws, dr_ws,
      static_cast<bf*>(args->dz_in.ptr), 0,
      static_cast<cudaStream_t>(args->ctx->stream));
}

}  // namespace tc2::sm90a_chanres

// Optional standalone test/benchmark C-ABI (excluded from sealed tc2_trunk_*.so by tc2_trunk.ver).
#ifdef TC2_SM90A_CHANRES_TEST_API
#define TC2_W4_2_H100_EXPORT __attribute__((visibility("default")))
extern "C" TC2_W4_2_H100_EXPORT int tc2_w4_2_h100_warmup() {
  return static_cast<int>(tc2::sm90a_chanres::warmup_trimul_chanres(nullptr));
}
extern "C" TC2_W4_2_H100_EXPORT int tc2_w4_2_h100_tm_fwd(
    int L, int Ls, float eps_in, float eps_out, int outgoing, int add_res, int save_for_bwd,
    const void* z, const uint8_t* mask_u8,
    const void* w1, const void* wt5, const void* wo, const void* wgo,
    const float* bg_bias, const float* bp_bias, const float* bo_bias, const float* bgo_bias,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    void* planes_buf, void* tri_buf, void* xn_buf,
    void* out,
    const void* wb_ta, const float* gamma_ta, const float* beta_ta, float eps_ta,
    float bias_scale, float bias_masked_val, void* bias_out,
    int force_fallback, void* stream) {
  tc2::sm90a_chanres::TmSm90Weights w{
      static_cast<const tc2::sm90a_chanres::bf*>(w1),
      static_cast<const tc2::sm90a_chanres::bf*>(wt5),
      static_cast<const tc2::sm90a_chanres::bf*>(wo),
      static_cast<const tc2::sm90a_chanres::bf*>(wgo),
      bg_bias, bp_bias, bo_bias, bgo_bias, gi, bi, go, bo_ln};
  tc2::sm90a_chanres::BiasOutOpt bopt{
      static_cast<const tc2::sm90a_chanres::bf*>(wb_ta),
      gamma_ta, beta_ta, eps_ta,
      (bias_scale > 0.f ? bias_scale : tc2::sm90a_chanres::kTaStartBiasScale),
      bias_masked_val,
      static_cast<tc2::sm90a_chanres::bf*>(bias_out)};
  return static_cast<int>(tc2::sm90a_chanres::launch_trimul_chanres_fwd_raw(
      L, Ls, eps_in, eps_out, outgoing, add_res != 0, save_for_bwd != 0,
      static_cast<const tc2::sm90a_chanres::bf*>(z), mask_u8, w, keep_u8, keep_rate_ptr,
      static_cast<tc2::sm90a_chanres::bf*>(planes_buf),
      static_cast<tc2::sm90a_chanres::bf*>(tri_buf),
      static_cast<tc2::sm90a_chanres::bf*>(xn_buf),
      static_cast<tc2::sm90a_chanres::bf*>(out),
      bias_out ? &bopt : nullptr,
      force_fallback,
      static_cast<cudaStream_t>(stream)));
}
extern "C" TC2_W4_2_H100_EXPORT int tc2_w4_2_h100_tm_bwd(
    int L, int Ls, float eps_in, float eps_out, int outgoing, int add_res, int add_dz, int preserve_fp32_res,
    const void* x, const void* dy, const uint8_t* mask_u8,
    const void* w1, const void* wt5, const void* wo, const void* wgo,
    const float* bg_bias, const float* bp_bias, const float* bo_bias, const float* bgo_bias,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const void* planes_buf, const void* tri_buf, const void* xn_buf,
    void* dg_ws, void* dt_ws, void* dl_ws, void* dr_ws,
    void* dx_out, int force_fallback, void* stream) {
  tc2::sm90a_chanres::TmSm90Weights w{
      static_cast<const tc2::sm90a_chanres::bf*>(w1),
      static_cast<const tc2::sm90a_chanres::bf*>(wt5),
      static_cast<const tc2::sm90a_chanres::bf*>(wo),
      static_cast<const tc2::sm90a_chanres::bf*>(wgo),
      bg_bias, bp_bias, bo_bias, bgo_bias, gi, bi, go, bo_ln};
  return static_cast<int>(tc2::sm90a_chanres::launch_trimul_chanres_bwd_raw(
      L, Ls, eps_in, eps_out, outgoing, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
      static_cast<const tc2::sm90a_chanres::bf*>(x),
      static_cast<const tc2::sm90a_chanres::bf*>(dy), mask_u8, w, keep_u8, keep_rate_ptr,
      static_cast<const tc2::sm90a_chanres::bf*>(planes_buf),
      static_cast<const tc2::sm90a_chanres::bf*>(tri_buf),
      static_cast<const tc2::sm90a_chanres::bf*>(xn_buf),
      static_cast<tc2::sm90a_chanres::bf*>(dg_ws),
      static_cast<tc2::sm90a_chanres::bf*>(dt_ws),
      static_cast<tc2::sm90a_chanres::bf*>(dl_ws),
      static_cast<tc2::sm90a_chanres::bf*>(dr_ws),
      static_cast<tc2::sm90a_chanres::bf*>(dx_out),
      force_fallback,
      static_cast<cudaStream_t>(stream)));
}
extern "C" TC2_W4_2_H100_EXPORT int tc2_w4_2_h100_tm_fwd_abi(const Tc2TriMulFwdArgs* args) {
  return static_cast<int>(tc2::sm90a_chanres::tc2_sm90a_trimul_chanres_fwd(args));
}
extern "C" TC2_W4_2_H100_EXPORT int tc2_w4_2_h100_tm_bwd_abi(const Tc2TriMulBwdArgs* args) {
  return static_cast<int>(tc2::sm90a_chanres::tc2_sm90a_trimul_chanres_bwd(args));
}
extern "C" TC2_W4_2_H100_EXPORT int tc2_w4_2_h100_ctr_only(
    int L, int Ls, int outgoing, int is_bwd, const void* a_or_dt, const void* b, const void* a_bwd,
    const uint8_t* mask_u8, void* out0, void* out1, int force_fallback, void* stream) {
  using namespace tc2::sm90a_chanres;
  if (L < 128 || L > 256 || (L % 8) != 0 || Ls < L || (Ls % 8) != 0) return TC2_ERR_INVALID_ARG;
  const long Ts = static_cast<long>(L) * static_cast<long>(Ls);
  const uint64_t l64 = static_cast<uint64_t>(L), ls64 = static_cast<uint64_t>(Ls), ts64 = static_cast<uint64_t>(Ts);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  int dev = 0; cudaGetDevice(&dev);
  const int sms = sm_count(dev);
  const bool aligned_64 = (L == Ls) && ((L & 63) == 0);
  const bool aligned_192 = (L == 192);
  const bool use_cr192 = (force_fallback == 0) && (L <= 192);
  const bool use_cr208 = (force_fallback == 0) && (L > 192 && L <= 208);

  if (use_cr208) {
    PlaneMaps208 mp0{}, mp1{}, mp2{};
    CUtensorMap mo0{}, mo1{};
    if (!make_plane_maps_208(&mp0, a_or_dt, l64, ls64, ts64, "co208_0") ||
        !make_plane_maps_208(&mp1, b, l64, ls64, ts64, "co208_1") ||
        (is_bwd && !make_plane_maps_208(&mp2, a_bwd, l64, ls64, ts64, "co208_2")) ||
        !make_map<3>(&mo0, out0, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "co208_o0") ||
        (is_bwd && !make_map<3>(&mo1, out1, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "co208_o1"))) {
      return TC2_ERR_INVALID_ARG;
    }
    const bool n8 = (L <= 200);
    if (!is_bwd) {
      if (outgoing) {
        if (n8) { ensure_smem(tm_chanres_ctr208<0,0,false,true,0,0,true>, cr208::SMEM, s); tm_chanres_ctr208<0,0,false,true,0,0,true><<<128, cr208::NTHR, cr208::SMEM, s>>>(L, Ls, Ts, mp0, mp1, mp2, mo0, mo1, nullptr, (bf*)out0, nullptr); }
        else { ensure_smem(tm_chanres_ctr208<0,0,false,true,0,0,false>, cr208::SMEM, s); tm_chanres_ctr208<0,0,false,true,0,0,false><<<128, cr208::NTHR, cr208::SMEM, s>>>(L, Ls, Ts, mp0, mp1, mp2, mo0, mo1, nullptr, (bf*)out0, nullptr); }
      } else {
        if (n8) { ensure_smem(tm_chanres_ctr208<1,1,false,true,1,1,true>, cr208::SMEM, s); tm_chanres_ctr208<1,1,false,true,1,1,true><<<128, cr208::NTHR, cr208::SMEM, s>>>(L, Ls, Ts, mp0, mp1, mp2, mo0, mo1, nullptr, (bf*)out0, nullptr); }
        else { ensure_smem(tm_chanres_ctr208<1,1,false,true,1,1,false>, cr208::SMEM, s); tm_chanres_ctr208<1,1,false,true,1,1,false><<<128, cr208::NTHR, cr208::SMEM, s>>>(L, Ls, Ts, mp0, mp1, mp2, mo0, mo1, nullptr, (bf*)out0, nullptr); }
      }
    } else {
      if (outgoing) {
        if (n8) { ensure_smem(tm_chanres_ctr208<0,1,true,true,1,1,true>, cr208::SMEM, s); tm_chanres_ctr208<0,1,true,true,1,1,true><<<128, cr208::NTHR, cr208::SMEM, s>>>(L, Ls, Ts, mp0, mp1, mp2, mo0, mo1, mask_u8, (bf*)out0, (bf*)out1); }
        else { ensure_smem(tm_chanres_ctr208<0,1,true,true,1,1,false>, cr208::SMEM, s); tm_chanres_ctr208<0,1,true,true,1,1,false><<<128, cr208::NTHR, cr208::SMEM, s>>>(L, Ls, Ts, mp0, mp1, mp2, mo0, mo1, mask_u8, (bf*)out0, (bf*)out1); }
      } else {
        if (n8) { ensure_smem(tm_chanres_ctr208<0,0,true,false,0,1,true>, cr208::SMEM, s); tm_chanres_ctr208<0,0,true,false,0,1,true><<<128, cr208::NTHR, cr208::SMEM, s>>>(L, Ls, Ts, mp0, mp1, mp2, mo0, mo1, mask_u8, (bf*)out0, (bf*)out1); }
        else { ensure_smem(tm_chanres_ctr208<0,0,true,false,0,1,false>, cr208::SMEM, s); tm_chanres_ctr208<0,0,true,false,0,1,false><<<128, cr208::NTHR, cr208::SMEM, s>>>(L, Ls, Ts, mp0, mp1, mp2, mo0, mo1, mask_u8, (bf*)out0, (bf*)out1); }
      }
    }
  } else if (use_cr192) {
    CUtensorMap m0{}, m1{}, m2{}, mo0{}, mo1{};
    if (!make_map<3>(&m0, a_or_dt, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "co192_0") ||
        !make_map<3>(&m1, b, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "co192_1") ||
        (is_bwd && !make_map<3>(&m2, a_bwd, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "co192_2")) ||
        !make_map<3>(&mo0, out0, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "co192_o0") ||
        (is_bwd && !make_map<3>(&mo1, out1, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "co192_o1"))) {
      return TC2_ERR_INVALID_ARG;
    }
    if (!is_bwd) {
      if (outgoing) {
        if (aligned_192) { ensure_smem(tm_chanres_ctr192<0,0,false,true,0,0,true>, cr192::SMEM_FWD, s); tm_chanres_ctr192<0,0,false,true,0,0,true><<<128, cr192::NTHR, cr192::SMEM_FWD, s>>>(L, Ls, Ts, m0, m1, m0, mo0, mo0, nullptr, (bf*)out0, nullptr); }
        else { ensure_smem(tm_chanres_ctr192<0,0,false,true,0,0,false>, cr192::SMEM_FWD, s); tm_chanres_ctr192<0,0,false,true,0,0,false><<<128, cr192::NTHR, cr192::SMEM_FWD, s>>>(L, Ls, Ts, m0, m1, m0, mo0, mo0, nullptr, (bf*)out0, nullptr); }
      } else {
        if (aligned_192) { ensure_smem(tm_chanres_ctr192<1,1,false,true,1,1,true>, cr192::SMEM_FWD, s); tm_chanres_ctr192<1,1,false,true,1,1,true><<<128, cr192::NTHR, cr192::SMEM_FWD, s>>>(L, Ls, Ts, m0, m1, m0, mo0, mo0, nullptr, (bf*)out0, nullptr); }
        else { ensure_smem(tm_chanres_ctr192<1,1,false,true,1,1,false>, cr192::SMEM_FWD, s); tm_chanres_ctr192<1,1,false,true,1,1,false><<<128, cr192::NTHR, cr192::SMEM_FWD, s>>>(L, Ls, Ts, m0, m1, m0, mo0, mo0, nullptr, (bf*)out0, nullptr); }
      }
    } else {
      if (outgoing) {
        if (aligned_192) { ensure_smem(tm_chanres_ctr192<0,1,true,true,1,1,true>, cr192::SMEM_BWD, s); tm_chanres_ctr192<0,1,true,true,1,1,true><<<128, cr192::NTHR, cr192::SMEM_BWD, s>>>(L, Ls, Ts, m0, m1, m2, mo0, mo1, mask_u8, (bf*)out0, (bf*)out1); }
        else { ensure_smem(tm_chanres_ctr192<0,1,true,true,1,1,false>, cr192::SMEM_BWD, s); tm_chanres_ctr192<0,1,true,true,1,1,false><<<128, cr192::NTHR, cr192::SMEM_BWD, s>>>(L, Ls, Ts, m0, m1, m2, mo0, mo1, mask_u8, (bf*)out0, (bf*)out1); }
      } else {
        if (aligned_192) { ensure_smem(tm_chanres_ctr192<0,0,true,false,0,1,true>, cr192::SMEM_BWD, s); tm_chanres_ctr192<0,0,true,false,0,1,true><<<128, cr192::NTHR, cr192::SMEM_BWD, s>>>(L, Ls, Ts, m0, m1, m2, mo0, mo1, mask_u8, (bf*)out0, (bf*)out1); }
        else { ensure_smem(tm_chanres_ctr192<0,0,true,false,0,1,false>, cr192::SMEM_BWD, s); tm_chanres_ctr192<0,0,true,false,0,1,false><<<128, cr192::NTHR, cr192::SMEM_BWD, s>>>(L, Ls, Ts, m0, m1, m2, mo0, mo1, mask_u8, (bf*)out0, (bf*)out1); }
      }
    }
  } else {
    CUtensorMap m0{}, m1{}, m2{};
    if (!make_map<3>(&m0, a_or_dt, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "co64_0") ||
        !make_map<3>(&m1, b, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "co64_1") ||
        (is_bwd && !make_map<3>(&m2, a_bwd, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "co64_2"))) {
      return TC2_ERR_INVALID_ARG;
    }
    const int mt = (L + 63) / 64, nt = (L + 63) / 64, ntiles_ct = 128 * mt * nt;
    const int grid_ct = std::min((is_bwd ? 2 : 1) * ntiles_ct, sms * 2);
    if (!is_bwd) {
      if (outgoing) {
        if (aligned_64) { ensure_smem(tm_chanres_contract64<0,0,false,true>, ct::SMEM, s); tm_chanres_contract64<0,0,false,true><<<grid_ct, ct::NTHR, ct::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles_ct, m0, m1, m0, m1, nullptr, (bf*)out0, nullptr); }
        else { ensure_smem(tm_chanres_contract64<0,0,false,false>, ct::SMEM, s); tm_chanres_contract64<0,0,false,false><<<grid_ct, ct::NTHR, ct::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles_ct, m0, m1, m0, m1, nullptr, (bf*)out0, nullptr); }
      } else {
        if (aligned_64) { ensure_smem(tm_chanres_contract64<1,1,false,true>, ct::SMEM, s); tm_chanres_contract64<1,1,false,true><<<grid_ct, ct::NTHR, ct::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles_ct, m0, m1, m0, m1, nullptr, (bf*)out0, nullptr); }
        else { ensure_smem(tm_chanres_contract64<1,1,false,false>, ct::SMEM, s); tm_chanres_contract64<1,1,false,false><<<grid_ct, ct::NTHR, ct::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles_ct, m0, m1, m0, m1, nullptr, (bf*)out0, nullptr); }
      }
    } else {
      if (outgoing) {
        if (aligned_64) { ensure_smem(tm_chanres_contract64<0,1,true,true>, ct::SMEM, s); tm_chanres_contract64<0,1,true,true><<<grid_ct, ct::NTHR, ct::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles_ct, m0, m1, m0, m2, mask_u8, (bf*)out0, (bf*)out1); }
        else { ensure_smem(tm_chanres_contract64<0,1,true,false>, ct::SMEM, s); tm_chanres_contract64<0,1,true,false><<<grid_ct, ct::NTHR, ct::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles_ct, m0, m1, m0, m2, mask_u8, (bf*)out0, (bf*)out1); }
      } else {
        if (aligned_64) { ensure_smem(tm_chanres_contract64<0,0,true,true>, ct::SMEM, s); tm_chanres_contract64<0,0,true,true><<<grid_ct, ct::NTHR, ct::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles_ct, m1, m0, m2, m0, mask_u8, (bf*)out0, (bf*)out1); }
        else { ensure_smem(tm_chanres_contract64<0,0,true,false>, ct::SMEM, s); tm_chanres_contract64<0,0,true,false><<<grid_ct, ct::NTHR, ct::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles_ct, m1, m0, m2, m0, mask_u8, (bf*)out0, (bf*)out1); }
      }
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}
#endif
