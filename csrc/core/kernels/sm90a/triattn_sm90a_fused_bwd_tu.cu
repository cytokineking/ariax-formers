// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Isolated device TU for Hopper sm_90a single-pass fused dQ+dKV TriangleAttention backward.
// Conforms to frozen Tc2TriAttnBwdArgs ABI (zero cudaMalloc, CMDBUF=1 capture-safe).
#include "triattn_sm90a_fused_bwd.cuh"

#include "tc2_arch_ops.h"
#include "tc2_raii.hpp"
#include "tc2_tape_abi.h"
#include "tc2_trunk_abi.h"
#include "tc2_weight_layout.hpp"
#include "tc2_weights_abi.h"

namespace tc2::sm90a_fused_ta {
namespace {

inline bool is_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

inline uint64_t align_up_256(uint64_t x) noexcept {
  uint64_t out = 0;
  return tc2::trunk::CheckedOffset::checked_align_up(x, TC2_CACHE_ALIGN, &out) ? out : UINT64_MAX;
}

inline uint64_t round_up_64(uint64_t x) noexcept {
  return ((x + 63ULL) / 64ULL) * 64ULL;
}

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

struct TaSm90Weights {
  const bf* w4;
  const bf* wb16;
  const float* wb_f32;
  const float* gb_f32;
  const float* bo_f32;
  const bf* wo;
  const float* gamma;
  const float* beta;
};

// Exact SM90A TriAttn sublayer validation via wl_compute_block_offsets + canonical flags.
// Validates integer offsets and full slab bounds BEFORE forming any pointer.
inline bool unpack_weights(
    const Tc2ExecContext* ctx, const Tc2Dims* dims, const Tc2SublayerWeightDesc* wdesc,
    int dir, TaSm90Weights* out, uint64_t* out_slab_bytes = nullptr, uint32_t* out_blk_idx = nullptr) {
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
  const Tc2BlockWeightOffsets b0 = raw_blk
      ? tc2::trunk::wl_compute_raw_block_offsets(TC2_ARCH_SM90A)
      : tc2::trunk::wl_compute_block_offsets(TC2_ARCH_SM90A, dims->N_blocks, 0u);
  const Tc2SublayerWeightDesc& rel0 = dir ? b0.triattn_end : b0.triattn_start;
  const Tc2BlockWeightOffsets expected_blk = raw_blk
      ? b0
      : tc2::trunk::wl_compute_block_offsets(TC2_ARCH_SM90A, dims->N_blocks, static_cast<uint32_t>(blk_idx));
  const Tc2SublayerWeightDesc& exp = dir ? expected_blk.triattn_end : expected_blk.triattn_start;
  if (wdesc->offset != exp.offset || wdesc->bytes != exp.bytes ||
      wdesc->layout_kind != exp.layout_kind || wdesc->flags != exp.flags ||
      exp.layout_kind != TC2_WLAYOUT_SM90_TRIATTN_BF16 ||
      exp.bytes != tc2::trunk::TriAttnSm90Layout::kTotalBytes ||
      exp.bytes != rel0.bytes) {
    return false;
  }
  if (out_slab_bytes) *out_slab_bytes = total_slab;
  if (out_blk_idx) *out_blk_idx = static_cast<uint32_t>(blk_idx);

  const uint8_t* base = static_cast<const uint8_t*>(ctx->weight_slab_base) + wdesc->offset;
  using L = tc2::trunk::TriAttnSm90Layout;
  out->w4 = reinterpret_cast<const bf*>(base + L::kW4);
  out->wb16 = reinterpret_cast<const bf*>(base + L::kWb16);
  out->wb_f32 = reinterpret_cast<const float*>(base + L::kWbF32);
  out->gb_f32 = reinterpret_cast<const float*>(base + L::kGbF32);
  out->bo_f32 = reinterpret_cast<const float*>(base + L::kBoF32);
  out->wo = reinterpret_cast<const bf*>(base + L::kWo);
  out->gamma = reinterpret_cast<const float*>(base + L::kGamma);
  out->beta = reinterpret_cast<const float*>(base + L::kBeta);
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
  if ((masks->mask_flags & TC2_MASK_PHYSICAL_PAD) != 0u && masks->seq_mask_u8 == nullptr) {
    return false;
  }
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

}  // namespace

// Variant codes (all KR=2, NS=4, sDB+TMA, 0 B spills, clean sequential WGMMA):
//   0 = DQ_F32=true  (v2.f32), SKIP_TAIL_K16=false
//   1 = DQ_F32=true  (v2.f32), SKIP_TAIL_K16=true
//   2 = DQ_F32=false (bf16x2), SKIP_TAIL_K16=false
//   3 = DQ_F32=false (bf16x2), SKIP_TAIL_K16=true
cudaError_t warmup_triattn_fused_bwd(cudaStream_t stream) {
  cudaError_t e = ensure_smem(ta_fused_gate_bwd_wgmma<false, false, false>, gb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_fused_gate_bwd_wgmma<false, true, false>, gb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_fused_gate_bwd_wgmma<true, false, false>, gb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_fused_gate_bwd_wgmma<true, true, false>, gb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_fused_gate_bwd_wgmma<true, false, false>, gb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_fused_gate_bwd_wgmma<true, true, false>, gb::SMEM, stream);
  if (e != cudaSuccess) return e;

  e = ensure_smem(ta_fused_dq_dkv<4, true, false>, FusedCfg<4>::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_fused_dq_dkv<4, true, true>, FusedCfg<4>::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_fused_dq_dkv<4, false, false>, FusedCfg<4>::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_fused_dq_dkv<4, false, true>, FusedCfg<4>::SMEM, stream);
  if (e != cudaSuccess) return e;

  e = ensure_smem(ta_fused_head_bwd_wgmma<false, true, false>, hb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_fused_head_bwd_wgmma<true, true, false>, hb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_fused_head_bwd_wgmma<true, true, true>, hb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_fused_head_bwd_wgmma<false, false, false>, hb::SMEM, stream);
  if (e != cudaSuccess) return e;
  e = ensure_smem(ta_fused_head_bwd_wgmma<true, false, false>, hb::SMEM, stream);
  if (e != cudaSuccess) return e;
  return ensure_smem(ta_fused_head_bwd_wgmma<true, false, true>, hb::SMEM, stream);
}

static inline cudaError_t launch_fused_core_dispatch(
    int variant, int L, int jb_used, int ks_total, int sms,
    const CUtensorMap& cqm, const CUtensorMap& cdm, const CUtensorMap& ckm,
    const CUtensorMap& cvm, const CUtensorMap& cbm, const CUtensorMap& dbm,
    const float* lse_buf, float* delta_ws, const uint8_t* mask_u8,
    float* dbias_ws, void* dq_ws, bf* dk_ws, bf* dv_ws,
    long ld, cudaStream_t stream) {
  (void)dbias_ws;
  auto run_v = [&](auto kfn) -> cudaError_t {
    const int smem_bytes = FusedCfg<4>::SMEM;
    const long ntasks = static_cast<long>(NH) * ((L + 1) / 2) * jb_used;
    const int grid = static_cast<int>(std::min<long>(ntasks, sms));
    kfn<<<grid, 384, smem_bytes, stream>>>(
        L, NH, L, jb_used, ks_total, static_cast<int>(ntasks),
        kScale * kLog2e, kScale,
        cqm, cdm, ckm, cvm, cbm, dbm,
        lse_buf, delta_ws, mask_u8, dq_ws, dk_ws, dv_ws, ld);
    return cudaGetLastError();
  };
  switch (variant) {
    case 0: return run_v(ta_fused_dq_dkv<4, true, false>);
    case 1: return run_v(ta_fused_dq_dkv<4, true, true>);
    case 2: return run_v(ta_fused_dq_dkv<4, false, false>);
    case 3: return run_v(ta_fused_dq_dkv<4, false, true>);
    default: return cudaErrorInvalidValue;
  }
}

Tc2Status launch_triattn_fused_bwd_raw(
    int L, float eps, int ending, bool add_res, bool add_dz, int variant,
    const bf* x, const bf* dy, const uint8_t* mask_u8,
    const TaSm90Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const bf* q_buf, const bf* k_buf, const bf* v_buf, const bf* g_buf,
    const bf* sbias_buf, const bf* o_buf, const float* lse_buf,
    bf* dO_ws, bf* dG_ws, void* dq_ws, bf* dk_ws, bf* dv_ws,
    float* delta_ws, float* dbias_ws,
    bf* dx_out, cudaStream_t stream) {
  if (L < 64 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  if (variant < 0 || variant > 3) return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!x || !dy || !dx_out || !q_buf || !k_buf || !v_buf || !g_buf || !sbias_buf || !o_buf || !lse_buf ||
      !dO_ws || !dG_ws || !dq_ws || !dk_ws || !dv_ws || !delta_ws || !dbias_ws) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_aligned(x, 16) || !is_aligned(dy, 16) || !is_aligned(dx_out, 16) ||
      !is_aligned(q_buf, 16) || !is_aligned(k_buf, 16) || !is_aligned(v_buf, 16) || !is_aligned(g_buf, 16) ||
      !is_aligned(sbias_buf, 16) || !is_aligned(o_buf, 16) || !is_aligned(lse_buf, 16) ||
      !is_aligned(dO_ws, 16) || !is_aligned(dG_ws, 16) || !is_aligned(dq_ws, 16) ||
      !is_aligned(dk_ws, 16) || !is_aligned(dv_ws, 16) ||
      !is_aligned(delta_ws, 16) || !is_aligned(dbias_ws, 16) ||
      !is_aligned(w.w4, 16) || !is_aligned(w.wo, 16) || !is_aligned(w.gb_f32, 8) ||
      !is_aligned(w.wb_f32, 4) || !is_aligned(w.gamma, 4) ||
      (keep_rate_ptr && !is_aligned(keep_rate_ptr, alignof(float)))) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool dq_f32 = (variant < 2);
  const bool has_drop = (keep_u8 != nullptr);
  const int tr = ending ? 1 : 0;
  const int jb_used = (L + 63) / 64;
  const int ks_total = jb_used;
  const bool add_dy_before_seed = add_res && add_dz;
  const bool gb_add_res = add_res && !add_dz;
  const bool hb_add_seed = add_res || add_dz;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int sms = sm_count(dev);

  auto make_pair = [&](CUtensorMap* out_m, const void* ptr, const char* nm) -> bool {
    if (!tr) return make_map<3>(out_m, ptr, {static_cast<uint64_t>(C), static_cast<uint64_t>(L), static_cast<uint64_t>(L)}, {static_cast<uint64_t>(C), static_cast<uint64_t>(L) * C}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
    return make_map<4>(out_m, ptr, {static_cast<uint64_t>(C), static_cast<uint64_t>(L), static_cast<uint64_t>(L), 1ULL}, {static_cast<uint64_t>(L) * C, static_cast<uint64_t>(C), static_cast<uint64_t>(L) * L * C}, {64, 64, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  };
  auto make_l = [&](CUtensorMap* out_m, const void* ptr, const char* nm) -> bool {
    return make_map<3>(out_m, ptr, {static_cast<uint64_t>(C), static_cast<uint64_t>(L), static_cast<uint64_t>(L)}, {static_cast<uint64_t>(C), static_cast<uint64_t>(L) * C}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  };

  // Hoist ALL descriptor encoding and dynamic-SMEM checks BEFORE the first mutating launch!
  CUtensorMap dym{}, gm{}, om{}, wom{}, dom{}, dgm{}, sm_{};
  CUtensorMap cqm{}, cdm{}, ckm{}, cvm{}, cbm{}, dbm{};
  CUtensorMap hd0{}, hd1{}, hd2{}, hd3{}, hxm{}, hwm{}, hpm{};
  const uint64_t ld = static_cast<uint64_t>(NH * D);
  const uint64_t l64 = static_cast<uint64_t>(L);
  if (!make_pair(&dym, dy, "ft_gb_dy") || !make_pair(&sm_, dx_out, "ft_gb_sd") ||
      !make_l(&gm, g_buf, "ft_gb_g") || !make_l(&om, o_buf, "ft_gb_o") ||
      !make_l(&dom, dO_ws, "ft_gb_do") || !make_l(&dgm, dG_ws, "ft_gb_dg") ||
      !make_map<2>(&wom, w.wo, {static_cast<uint64_t>(C), static_cast<uint64_t>(C)}, {static_cast<uint64_t>(C)}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "ft_gb_wo") ||
      !make_map<3>(&cqm, q_buf, {ld, l64, l64}, {ld, l64 * ld}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B, "ft_q") ||
      !make_map<3>(&cdm, dO_ws, {ld, l64, l64}, {ld, l64 * ld}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B, "ft_do") ||
      !make_map<3>(&ckm, k_buf, {ld, l64, l64}, {ld, l64 * ld}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B, "ft_k") ||
      !make_map<3>(&cvm, v_buf, {ld, l64, l64}, {ld, l64 * ld}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B, "ft_v") ||
      !make_map<3>(&cbm, sbias_buf, {l64, l64, static_cast<uint64_t>(NH)}, {l64, l64 * l64}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "ft_b") ||
      !make_map<3>(&dbm, dbias_ws, {l64, l64, static_cast<uint64_t>(NH)}, {l64, l64 * l64}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "ft_db", CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4) ||
      (!dq_f32 && !make_l(&hd0, dq_ws, "ft_hb_dq")) ||
      !make_l(&hd1, dk_ws, "ft_hb_dk") || !make_l(&hd2, dv_ws, "ft_hb_dv") || !make_l(&hd3, dG_ws, "ft_hb_dg") ||
      !make_pair(&hxm, x, "ft_hb_x") || !make_pair(&hpm, dx_out, "ft_hb_dp") ||
      !make_map<2>(&hwm, w.w4, {static_cast<uint64_t>(C), static_cast<uint64_t>(4 * C)}, {static_cast<uint64_t>(C)}, {64, 256}, CU_TENSOR_MAP_SWIZZLE_128B, "ft_hb_w4")) {
    return TC2_ERR_INVALID_ARG;
  }

  cudaError_t se = cudaSuccess;
  if (jb_used > 0) {
    se = gb_add_res
             ? (has_drop ? ensure_smem(ta_fused_gate_bwd_wgmma<true, true, false>, gb::SMEM, stream)
                         : ensure_smem(ta_fused_gate_bwd_wgmma<true, false, false>, gb::SMEM, stream))
             : (has_drop ? ensure_smem(ta_fused_gate_bwd_wgmma<false, true, false>, gb::SMEM, stream)
                         : ensure_smem(ta_fused_gate_bwd_wgmma<false, false, false>, gb::SMEM, stream));
    if (se != cudaSuccess) return TC2_ERR_CUDA;
    switch (variant) {
      case 0: se = ensure_smem(ta_fused_dq_dkv<4, true, false>, FusedCfg<4>::SMEM, stream); break;
      case 1: se = ensure_smem(ta_fused_dq_dkv<4, true, true>, FusedCfg<4>::SMEM, stream); break;
      case 2: se = ensure_smem(ta_fused_dq_dkv<4, false, false>, FusedCfg<4>::SMEM, stream); break;
      case 3: se = ensure_smem(ta_fused_dq_dkv<4, false, true>, FusedCfg<4>::SMEM, stream); break;
    }
    if (se != cudaSuccess) return TC2_ERR_CUDA;
    se = dq_f32
             ? (add_dy_before_seed ? ensure_smem(ta_fused_head_bwd_wgmma<true, true, true>, hb::SMEM, stream)
                                   : (hb_add_seed ? ensure_smem(ta_fused_head_bwd_wgmma<true, true, false>, hb::SMEM, stream)
                                                  : ensure_smem(ta_fused_head_bwd_wgmma<false, true, false>, hb::SMEM, stream)))
             : (add_dy_before_seed ? ensure_smem(ta_fused_head_bwd_wgmma<true, false, true>, hb::SMEM, stream)
                                   : (hb_add_seed ? ensure_smem(ta_fused_head_bwd_wgmma<true, false, false>, hb::SMEM, stream)
                                                  : ensure_smem(ta_fused_head_bwd_wgmma<false, false, false>, hb::SMEM, stream)));
    if (se != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 0. Wipe dead positions (including NaN seeds) before ADD_DZ reduce-add passes.
  if (add_dz && mask_u8 != nullptr) {
    const long nthreads = static_cast<long>(L) * static_cast<long>(L) * 16L;
    const int zgrid = static_cast<int>((nthreads + 255L) / 256L);
    ta_fused_zero_dead_pair<<<zgrid, 256, 0, stream>>>(L, mask_u8, dx_out);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 1. Gate backward (with exact T15 keep_u8 fused dropout; skips seedmap write when add_res && add_dz
  //    so head_bwd adds dy onto BF16-rounded branch gradient BEFORE accumulating seed!).
  if (jb_used > 0) {
    const int nchunks = L * jb_used;
    const int ntiles = (nchunks + 1) / 2;
    const int grid = std::min(ntiles, sms);
    auto run_gb = [&](auto kfn) -> cudaError_t {
      kfn<<<grid, gb::THREADS, gb::SMEM, stream>>>(
          L, jb_used, nchunks, ntiles, tr, dym, gm, om, wom, dom, dgm, sm_,
          delta_ws, w.gb_f32, mask_u8, keep_u8, keep_rate_ptr);
      return cudaGetLastError();
    };
    cudaError_t e = gb_add_res
                        ? (has_drop ? run_gb(ta_fused_gate_bwd_wgmma<true, true, false>)
                                    : run_gb(ta_fused_gate_bwd_wgmma<true, false, false>))
                        : (has_drop ? run_gb(ta_fused_gate_bwd_wgmma<false, true, false>)
                                    : run_gb(ta_fused_gate_bwd_wgmma<false, false, false>));
    if (e != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 2. Zero dbias_ws and dq_ws before fused atomic accumulation.
  const uint64_t T = l64 * l64;
  const uint64_t db_bytes = T * NH * sizeof(float);
  const uint64_t dq_bytes = T * C * (dq_f32 ? sizeof(float) : sizeof(bf));
  if (cudaMemsetAsync(dbias_ws, 0, db_bytes, stream) != cudaSuccess) return TC2_ERR_CUDA;
  if (cudaMemsetAsync(dq_ws, 0, dq_bytes, stream) != cudaSuccess) return TC2_ERR_CUDA;

  // 3. Single-pass fused dQ + dKV + dBias core backward (3D TMA + physical mask sanitization)!
  if (launch_fused_core_dispatch(
          variant, L, jb_used, ks_total, sms, cqm, cdm, ckm, cvm, cbm, dbm,
          lse_buf, delta_ws, mask_u8, dbias_ws, dq_ws, dk_ws, dv_ws, static_cast<long>(ld), stream) != cudaSuccess) {
    return TC2_ERR_CUDA;
  }

  // 4. Head backward (consumes dq_f32 directly in registers when DQ_F32=true -> ZERO cast pass!).
  if (jb_used > 0) {
    const int nchunks = L * jb_used;
    const int ntiles = (nchunks + 1) / 2;
    const int grid = std::min(ntiles, sms);
    auto run_hb = [&](auto kfn) -> cudaError_t {
      kfn<<<grid, hb::THREADS, hb::SMEM, stream>>>(
          L, jb_used, nchunks, ntiles, eps, tr, hd0, hd1, hd2, hd3, hxm, hwm, hpm,
          dq_f32 ? static_cast<const float*>(dq_ws) : nullptr,
          dbias_ws, w.wb_f32, w.gamma, mask_u8, add_dy_before_seed ? dy : nullptr);
      return cudaGetLastError();
    };
    cudaError_t e = dq_f32
                        ? (add_dy_before_seed ? run_hb(ta_fused_head_bwd_wgmma<true, true, true>)
                                              : (hb_add_seed ? run_hb(ta_fused_head_bwd_wgmma<true, true, false>)
                                                             : run_hb(ta_fused_head_bwd_wgmma<false, true, false>)))
                        : (add_dy_before_seed ? run_hb(ta_fused_head_bwd_wgmma<true, false, true>)
                                              : (hb_add_seed ? run_hb(ta_fused_head_bwd_wgmma<true, false, false>)
                                                             : run_hb(ta_fused_head_bwd_wgmma<false, false, false>)));
    if (e != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

// ---------------------------------------------------------------------------
// Frozen ABI entrypoint (Tc2TriAttnBwdArgs)
// ---------------------------------------------------------------------------
Tc2Status tc2_sm90a_triattn_fused_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) return TC2_ERR_INVALID_ARG;
  if (args->ctx->arch_id != TC2_ARCH_SM90A) return TC2_ERR_UNSUPPORTED_ARCH;
  if (args->dims->C_z != C) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L < 64 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t T = l64 * l64;
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->dz_out, T) || !pair_view_ok(args->dz_in, T)) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr && !is_aligned(args->keep_rate_ptr, alignof(float))) return TC2_ERR_INVALID_ARG;

  const uint8_t* mask_u8 = nullptr;
  if (!extract_seq_mask(args->masks, static_cast<uint32_t>(L), &mask_u8)) return TC2_ERR_INVALID_ARG;

  const int dir = args->ending ? 1 : 0;
  TaSm90Weights w{};
  uint64_t total_slab_bytes = 0;
  uint32_t w_blk_idx = 0;
  if (!unpack_weights(args->ctx, args->dims, args->weights, dir, &w, &total_slab_bytes, &w_blk_idx)) {
    return TC2_ERR_INVALID_ARG;
  }

  const uint32_t req_mask = TC2_SAVE_TRIATTN_O_LSE | TC2_SAVE_TA_QKVG;
  if ((args->tape->save_mask & req_mask) != req_mask) return TC2_ERR_INVALID_ARG;
  if (args->tape->ta_y_cols != 512u) return TC2_ERR_INVALID_ARG;
  // Kernel uses compact L^2 addressing; reject padded ta_s_pad rather than silently misreading!
  if (args->tape->ta_s_pad != 0u && args->tape->ta_s_pad != static_cast<uint32_t>(L)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->tape->ta_st_in[dir].bytes != 0ULL) return TC2_ERR_INVALID_ARG;
  if (!validate_block_tape(args->ctx, args->dims, args->tape, w_blk_idx)) return TC2_ERR_INVALID_ARG;

  const uint64_t pair_bytes = T * C * 2ULL;
  const uint64_t bias_bytes = T * NH * 2ULL;
  const uint64_t lse_bytes = T * NH * 4ULL;
  const uint64_t need_qkvg = T * 4ULL * C * 2ULL;

  const Tc2TapeSlice& s_qkvg = args->tape->ta_qkvg[dir];
  const Tc2TapeSlice& s_bias = args->tape->ta_bias[dir];
  const Tc2TapeSlice& s_o = args->tape->ta_o[dir];
  const Tc2TapeSlice& s_lse = args->tape->ta_lse[dir];
  if (!slice_in_bounds(args->ctx, s_qkvg, need_qkvg) ||
      !slice_in_bounds(args->ctx, s_bias, bias_bytes) ||
      !slice_in_bounds(args->ctx, s_o, pair_bytes) ||
      !slice_in_bounds(args->ctx, s_lse, lse_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  uint8_t* tape_base = static_cast<uint8_t*>(args->ctx->tape_base);
  const bf* qkvg = reinterpret_cast<const bf*>(tape_base + s_qkvg.offset);
  const bf* sbias = reinterpret_cast<const bf*>(tape_base + s_bias.offset);
  const bf* o_buf = reinterpret_cast<const bf*>(tape_base + s_o.offset);
  const float* lse_buf = reinterpret_cast<const float*>(tape_base + s_lse.offset);

  if (!args->ctx->scratch_ptr) return TC2_ERR_OOM;
  if (!is_aligned(args->ctx->scratch_ptr, TC2_CACHE_ALIGN)) return TC2_ERR_INVALID_ARG;
  Bump scratch{static_cast<uint8_t*>(args->ctx->scratch_ptr), 0, args->ctx->scratch_bytes};
  const bool use_f32 = false;  // bf16x2 saves 16.8 MB scratch & +11..20 us; verified via stress parity!
  bf* dO_ws = static_cast<bf*>(scratch.alloc(pair_bytes));
  bf* dG_ws = static_cast<bf*>(scratch.alloc(pair_bytes));
  const uint64_t dq_bytes = use_f32 ? (2ULL * pair_bytes) : pair_bytes;
  void* dq_ws = scratch.alloc(dq_bytes);
  bf* dk_ws = static_cast<bf*>(scratch.alloc(pair_bytes));
  bf* dv_ws = static_cast<bf*>(scratch.alloc(pair_bytes));
  float* delta_ws = static_cast<float*>(scratch.alloc(lse_bytes));
  float* dbias_ws = static_cast<float*>(scratch.alloc(lse_bytes));
  if (!dO_ws || !dG_ws || !dq_ws || !dk_ws || !dv_ws || !delta_ws || !dbias_ws) return TC2_ERR_OOM;

  const LiveRange ranges[] = {
      {args->z_in.ptr, pair_bytes, false},
      {args->dz_out.ptr, pair_bytes, false},
      {args->dz_in.ptr, pair_bytes, true},
      {qkvg, s_qkvg.bytes, false},
      {sbias, s_bias.bytes, false},
      {o_buf, s_o.bytes, false},
      {lse_buf, s_lse.bytes, false},
      {dO_ws, pair_bytes, true},
      {dG_ws, pair_bytes, true},
      {dq_ws, dq_bytes, true},
      {dk_ws, pair_bytes, true},
      {dv_ws, pair_bytes, true},
      {delta_ws, lse_bytes, true},
      {dbias_ws, lse_bytes, true},
      {args->ctx->weight_slab_base, total_slab_bytes, false},
      {mask_u8, mask_u8 ? l64 : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? (l64 * C) : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL, false},
  };
  if (!validate_live_ranges(ranges, static_cast<int>(sizeof(ranges) / sizeof(ranges[0])))) {
    return TC2_ERR_INVALID_ARG;
  }

  // Default variant: KR=2, NS=4, sDB+TMA, bf16x2 (0 B spills, 1.08-1.19x vs W3A-4!).
  const int variant = use_f32 ? 0 : 2;
  return launch_triattn_fused_bwd_raw(
      L, args->eps, dir, args->add_residual != 0, args->cotangent.add_dz != 0, variant,
      static_cast<const bf*>(args->z_in.ptr),
      static_cast<const bf*>(args->dz_out.ptr), mask_u8, w,
      args->keep_u8, args->keep_rate_ptr,
      qkvg, qkvg + T * C, qkvg + 2ULL * T * C, qkvg + 3ULL * T * C,
      sbias, o_buf, lse_buf,
      dO_ws, dG_ws, dq_ws, dk_ws, dv_ws, delta_ws, dbias_ws,
      static_cast<bf*>(args->dz_in.ptr),
      static_cast<cudaStream_t>(args->ctx->stream));
}

}  // namespace tc2::sm90a_fused_ta

// Optional standalone test/benchmark C-ABI (excluded from sealed tc2_trunk_*.so by tc2_trunk.ver).
#ifdef TC2_SM90A_FUSED_TEST_API
#define TC2_W3D1B_EXPORT __attribute__((visibility("default")))
extern "C" TC2_W3D1B_EXPORT int tc2_w3d1b_ta_warmup() {
  return static_cast<int>(tc2::sm90a_fused_ta::warmup_triattn_fused_bwd(nullptr));
}
extern "C" TC2_W3D1B_EXPORT int tc2_w3d1b_ta_bwd(
    int L, float eps, int ending, int add_res, int add_dz, int variant,
    const void* x, const void* dy, const uint8_t* mask_u8,
    const void* w4, const void* wb16, const float* wb_f32, const float* gb_f32, const float* bo_f32,
    const void* wo, const float* gamma, const float* beta,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const void* q_buf, const void* k_buf, const void* v_buf, const void* g_buf,
    const void* sbias_buf, const void* o_buf, const float* lse_buf,
    void* dO_ws, void* dG_ws, void* dq_ws, void* dk_ws, void* dv_ws,
    float* delta_ws, float* dbias_ws,
    void* dx_out, void* stream) {
  tc2::sm90a_fused_ta::TaSm90Weights w{
      static_cast<const tc2::sm90a_fused_ta::bf*>(w4),
      static_cast<const tc2::sm90a_fused_ta::bf*>(wb16),
      wb_f32, gb_f32, bo_f32,
      static_cast<const tc2::sm90a_fused_ta::bf*>(wo),
      gamma, beta};
  return static_cast<int>(tc2::sm90a_fused_ta::launch_triattn_fused_bwd_raw(
      L, eps, ending, add_res != 0, add_dz != 0, variant,
      static_cast<const tc2::sm90a_fused_ta::bf*>(x),
      static_cast<const tc2::sm90a_fused_ta::bf*>(dy), mask_u8, w,
      keep_u8, keep_rate_ptr,
      static_cast<const tc2::sm90a_fused_ta::bf*>(q_buf),
      static_cast<const tc2::sm90a_fused_ta::bf*>(k_buf),
      static_cast<const tc2::sm90a_fused_ta::bf*>(v_buf),
      static_cast<const tc2::sm90a_fused_ta::bf*>(g_buf),
      static_cast<const tc2::sm90a_fused_ta::bf*>(sbias_buf),
      static_cast<const tc2::sm90a_fused_ta::bf*>(o_buf),
      lse_buf,
      static_cast<tc2::sm90a_fused_ta::bf*>(dO_ws),
      static_cast<tc2::sm90a_fused_ta::bf*>(dG_ws),
      dq_ws,
      static_cast<tc2::sm90a_fused_ta::bf*>(dk_ws),
      static_cast<tc2::sm90a_fused_ta::bf*>(dv_ws),
      delta_ws, dbias_ws,
      static_cast<tc2::sm90a_fused_ta::bf*>(dx_out),
      static_cast<cudaStream_t>(stream)));
}
extern "C" TC2_W3D1B_EXPORT int tc2_w3d1b_ta_bwd_core_only(
    int L, int variant,
    const void* q_buf, const void* k_buf, const void* v_buf, const void* dO_ws,
    const void* sbias_buf, const float* lse_buf, float* delta_ws, const uint8_t* mask_u8,
    void* dq_ws, void* dk_ws, void* dv_ws, float* dbias_ws, void* stream) {
  using namespace tc2::sm90a_fused_ta;
  if (L < 64 || L > 256 || (L % 8) != 0 || variant < 0 || variant > 3) return TC2_ERR_INVALID_ARG;
  if (!q_buf || !k_buf || !v_buf || !dO_ws || !sbias_buf || !lse_buf || !delta_ws ||
      !dq_ws || !dk_ws || !dv_ws || !dbias_ws) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_aligned(q_buf, 16) || !is_aligned(k_buf, 16) || !is_aligned(v_buf, 16) ||
      !is_aligned(dO_ws, 16) || !is_aligned(sbias_buf, 16) || !is_aligned(lse_buf, 16) ||
      !is_aligned(delta_ws, 16) || !is_aligned(dq_ws, 16) || !is_aligned(dk_ws, 16) ||
      !is_aligned(dv_ws, 16) || !is_aligned(dbias_ws, 16)) {
    return TC2_ERR_INVALID_ARG;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int sms = sm_count(dev);
  const int jb_used = (L + 63) / 64;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t rows = l64 * l64;
  const uint64_t ld = static_cast<uint64_t>(NH * D);
  CUtensorMap cqm{}, cdm{}, ckm{}, cvm{}, cbm{}, dbm{};
  if (!make_map<3>(&cqm, q_buf, {ld, l64, l64}, {ld, l64 * ld}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B, "ftc_q") ||
      !make_map<3>(&cdm, dO_ws, {ld, l64, l64}, {ld, l64 * ld}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B, "ftc_do") ||
      !make_map<3>(&ckm, k_buf, {ld, l64, l64}, {ld, l64 * ld}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B, "ftc_k") ||
      !make_map<3>(&cvm, v_buf, {ld, l64, l64}, {ld, l64 * ld}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B, "ftc_v") ||
      !make_map<3>(&cbm, sbias_buf, {l64, l64, static_cast<uint64_t>(NH)},
                   {l64, rows}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "ftc_b") ||
      !make_map<3>(&dbm, dbias_ws, {l64, l64, static_cast<uint64_t>(NH)},
                   {l64, rows}, {32, 64, 1},
                   CU_TENSOR_MAP_SWIZZLE_128B, "ftc_db", CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4)) {
    return TC2_ERR_INVALID_ARG;
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  cudaError_t se = cudaSuccess;
  switch (variant) {
    case 0: se = ensure_smem(ta_fused_dq_dkv<4, true, false>, FusedCfg<4>::SMEM, st); break;
    case 1: se = ensure_smem(ta_fused_dq_dkv<4, true, true>, FusedCfg<4>::SMEM, st); break;
    case 2: se = ensure_smem(ta_fused_dq_dkv<4, false, false>, FusedCfg<4>::SMEM, st); break;
    case 3: se = ensure_smem(ta_fused_dq_dkv<4, false, true>, FusedCfg<4>::SMEM, st); break;
  }
  if (se != cudaSuccess) return TC2_ERR_CUDA;
  const bool dq_f32 = (variant < 2);
  if (cudaMemsetAsync(dbias_ws, 0, rows * NH * sizeof(float), st) != cudaSuccess) return TC2_ERR_CUDA;
  if (cudaMemsetAsync(dq_ws, 0, rows * C * (dq_f32 ? sizeof(float) : sizeof(bf)), st) != cudaSuccess) return TC2_ERR_CUDA;
  return launch_fused_core_dispatch(
             variant, L, jb_used, jb_used, sms, cqm, cdm, ckm, cvm, cbm, dbm,
             lse_buf, delta_ws, mask_u8, dbias_ws, dq_ws, static_cast<bf*>(dk_ws), static_cast<bf*>(dv_ws),
             static_cast<long>(ld), st) == cudaSuccess
             ? TC2_OK
             : TC2_ERR_CUDA;
}
extern "C" TC2_W3D1B_EXPORT int tc2_w3d1b_ta_bwd_abi(const Tc2TriAttnBwdArgs* args) {
  return static_cast<int>(tc2::sm90a_fused_ta::tc2_sm90a_triattn_fused_bwd(args));
}
#endif
