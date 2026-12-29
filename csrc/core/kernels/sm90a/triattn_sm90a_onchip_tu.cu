// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Isolated device TU for Hopper sm_90a On-Chip Row-Resident & Flattened-L^2 TriangleAttention (W4-1A).
// Conforms to frozen Tc2TriAttnFwdArgs / Tc2TriAttnBwdArgs ABI (zero cudaMalloc, CMDBUF=1 capture-safe).
#include "triattn_sm90a_onchip.cuh"

#include "tc2_arch_ops.h"
#include "tc2_raii.hpp"
#include "tc2_tape_abi.h"
#include "tc2_trunk_abi.h"
#include "tc2_weight_layout.hpp"
#include "tc2_weights_abi.h"

namespace tc2::sm90a_onchip {
namespace {

inline bool is_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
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
  const ta::bf* w4;
  const ta::bf* wb16;
  const float* wb_f32;
  const float* gb_f32;
  const float* bo_f32;
  const ta::bf* wo;
  const float* gamma;
  const float* beta;
};

struct BiasOutSeam {
  ta::bf* bias_out;
  const float* gamma_next;
  const float* beta_next;
  const ta::bf* wb16_next;
  float eps_next;
  int bias_out_tr;
};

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
  const Tc2BlockWeightOffsets expected_blk = raw_blk
      ? tc2::trunk::wl_compute_raw_block_offsets(TC2_ARCH_SM90A)
      : tc2::trunk::wl_compute_block_offsets(TC2_ARCH_SM90A, dims->N_blocks, static_cast<uint32_t>(blk_idx));
  const Tc2SublayerWeightDesc& exp = dir ? expected_blk.triattn_end : expected_blk.triattn_start;
  if (wdesc->offset != exp.offset || wdesc->bytes != exp.bytes ||
      wdesc->layout_kind != exp.layout_kind || wdesc->flags != exp.flags ||
      exp.layout_kind != TC2_WLAYOUT_SM90_TRIATTN_BF16 ||
      exp.bytes != tc2::trunk::TriAttnSm90Layout::kTotalBytes) {
    return false;
  }
  if (out_slab_bytes) *out_slab_bytes = total_slab;
  if (out_blk_idx) *out_blk_idx = static_cast<uint32_t>(blk_idx);

  const uint8_t* base = static_cast<const uint8_t*>(ctx->weight_slab_base) + wdesc->offset;
  using L = tc2::trunk::TriAttnSm90Layout;
  out->w4 = reinterpret_cast<const ta::bf*>(base + L::kW4);
  out->wb16 = reinterpret_cast<const ta::bf*>(base + L::kWb16);
  out->wb_f32 = reinterpret_cast<const float*>(base + L::kWbF32);
  out->gb_f32 = reinterpret_cast<const float*>(base + L::kGbF32);
  out->bo_f32 = reinterpret_cast<const float*>(base + L::kBoF32);
  out->wo = reinterpret_cast<const ta::bf*>(base + L::kWo);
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

inline bool pair_view_ok(const Tc2TensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && is_aligned(v.ptr, 16ULL) && v.dtype == TC2_DTYPE_BF16 &&
         v.rows >= T && v.cols == 128ULL && v.ld == 128ULL;
}
inline bool pair_view_ok(const Tc2ConstTensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && is_aligned(v.ptr, 16ULL) && v.dtype == TC2_DTYPE_BF16 &&
         v.rows >= T && v.cols == 128ULL && v.ld == 128ULL;
}

inline bool extract_seq_mask(const Tc2MaskViews* masks, uint32_t L, const uint8_t** out_mask) noexcept {
  *out_mask = nullptr;
  if (!masks) return true;
  if (masks->L != L) return false;
  if ((masks->mask_flags & TC2_MASK_PHYSICAL_PAD) != 0u && masks->seq_mask_u8 == nullptr) return false;
  *out_mask = masks->seq_mask_u8;
  return true;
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

inline bool make_w128_map(CUtensorMap* out, const ta::bf* w, const char* nm) {
  return ta::make_map<2>(out, w, {static_cast<uint64_t>(ta::C), static_cast<uint64_t>(ta::C)},
                         {static_cast<uint64_t>(ta::C)}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
}

inline bool make_pair_tma(CUtensorMap* out, const void* ptr, int L, int tr, const char* nm) {
  const uint64_t l64 = static_cast<uint64_t>(L);
  if (!tr) {
    return ta::make_map<3>(out, ptr, {static_cast<uint64_t>(ta::C), l64, l64},
                           {static_cast<uint64_t>(ta::C), l64 * ta::C}, {64, 64, 1},
                           CU_TENSOR_MAP_SWIZZLE_128B, nm);
  }
  return ta::make_map<4>(out, ptr, {static_cast<uint64_t>(ta::C), l64, l64, 1ULL},
                         {l64 * ta::C, static_cast<uint64_t>(ta::C), l64 * l64 * ta::C},
                         {64, 64, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
}

inline bool make_flat_pair_tma(CUtensorMap* out, const void* ptr, int T, const char* nm) {
  return ta::make_map<2>(out, ptr, {static_cast<uint64_t>(ta::C), static_cast<uint64_t>(T)},
                         {static_cast<uint64_t>(ta::C)}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
}

inline bool make_head_tma(CUtensorMap* out, const void* ptr, int L, const char* nm) {
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t ld = static_cast<uint64_t>(ta::NH * ta::D);
  return ta::make_map<3>(out, ptr, {ld, l64, l64}, {ld, l64 * ld}, {32, 64, 1},
                         CU_TENSOR_MAP_SWIZZLE_64B, nm);
}

inline bool make_bias_tma(CUtensorMap* out, const void* ptr, int L, const char* nm) {
  const uint64_t l64 = static_cast<uint64_t>(L);
  return ta::make_map<3>(out, ptr, {l64, l64, static_cast<uint64_t>(ta::NH)},
                         {l64, l64 * l64}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
}

#ifdef TC2_W41A_EXPERIMENTAL
template <int TAIL_N>
inline cudaError_t launch_rrf_t(
    int L, int tr, int add_res, float eps, float eps_next, int bias_out_tr,
    const CUtensorMap& xm, const CUtensorMap& ym,
    const CUtensorMap& wqm, const CUtensorMap& wkm, const CUtensorMap& wvm,
    const CUtensorMap& wgm, const CUtensorMap& wom, const CUtensorMap& bm,
    const TaSm90Weights& w, const uint8_t* mask_u8, const int* any_live_ws,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const ta::bf* x_raw, const ta::bf* bias_raw, ta::bf* y_raw,
    const BiasOutSeam* seam,
    ta::bf* q_buf, ta::bf* k_buf, ta::bf* v_buf, ta::bf* g_buf, ta::bf* o_buf, float* lse_buf,
    int* flags_ws, cudaStream_t stream) {
  using namespace ta;
  auto kfn = ta_onchip_fwd_row_resident<TAIL_N>;
  cudaError_t e = ensure_smem(kfn, rrf::SMEM, stream);
  if (e != cudaSuccess) return e;
  kfn<<<L, rrf::THREADS, rrf::SMEM, stream>>>(
      L, tr, add_res, eps, kInvScale, kScale * kLog2e, eps_next, bias_out_tr,
      xm, ym, wqm, wkm, wvm, wgm, wom, bm,
      w.gamma, w.beta, w.gb_f32, w.bo_f32, mask_u8, any_live_ws, keep_u8, keep_rate_ptr,
      x_raw, bias_raw, y_raw,
      seam ? seam->gamma_next : nullptr,
      seam ? seam->beta_next : nullptr,
      seam ? seam->wb16_next : nullptr,
      seam ? seam->bias_out : nullptr,
      q_buf, k_buf, v_buf, g_buf, o_buf, lse_buf, flags_ws);
  return cudaGetLastError();
}

inline cudaError_t dispatch_rrf_flags(
    int save_mode, bool add_res, bool has_drop, bool emit_bias,
    int L, int tr, float eps, const BiasOutSeam* seam,
    const CUtensorMap& xm, const CUtensorMap& ym,
    const CUtensorMap& wqm, const CUtensorMap& wkm, const CUtensorMap& wvm,
    const CUtensorMap& wgm, const CUtensorMap& wom, const CUtensorMap& bm,
    const TaSm90Weights& w, const uint8_t* mask_u8, const int* any_live_ws,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const ta::bf* x_raw, const ta::bf* bias_raw, ta::bf* y_raw,
    ta::bf* q_buf, ta::bf* k_buf, ta::bf* v_buf, ta::bf* g_buf, ta::bf* o_buf, float* lse_buf,
    int* flags_ws, cudaStream_t stream) {
  const float eps_n = (emit_bias && seam) ? seam->eps_next : 0.f;
  const int btr_n = (emit_bias && seam) ? seam->bias_out_tr : 0;
  const BiasOutSeam* s_use = emit_bias ? seam : nullptr;
  const uint8_t* kp = has_drop ? keep_u8 : nullptr;
  const float* krp = has_drop ? keep_rate_ptr : nullptr;
  ta::bf* qb = (save_mode == 2) ? q_buf : nullptr;
  ta::bf* kb = (save_mode == 2) ? k_buf : nullptr;
  ta::bf* vb = (save_mode == 2) ? v_buf : nullptr;
  ta::bf* gb = (save_mode == 2) ? g_buf : nullptr;
  ta::bf* ob = (save_mode >= 1) ? o_buf : nullptr;
  float* lb = (save_mode >= 1) ? lse_buf : nullptr;
  const int ar = add_res ? 1 : 0;
  const int nk_full = (L >= 192) ? 3 : 2;
  const int tail = L - nk_full * 64;
  if (tail == 0)
    return launch_rrf_t<0>(L, tr, ar, eps, eps_n, btr_n, xm, ym, wqm, wkm, wvm, wgm, wom, bm, w, mask_u8, any_live_ws, kp, krp, x_raw, bias_raw, y_raw, s_use, qb, kb, vb, gb, ob, lb, flags_ws, stream);
  if (tail <= 8)
    return launch_rrf_t<8>(L, tr, ar, eps, eps_n, btr_n, xm, ym, wqm, wkm, wvm, wgm, wom, bm, w, mask_u8, any_live_ws, kp, krp, x_raw, bias_raw, y_raw, s_use, qb, kb, vb, gb, ob, lb, flags_ws, stream);
  if (tail <= 16)
    return launch_rrf_t<16>(L, tr, ar, eps, eps_n, btr_n, xm, ym, wqm, wkm, wvm, wgm, wom, bm, w, mask_u8, any_live_ws, kp, krp, x_raw, bias_raw, y_raw, s_use, qb, kb, vb, gb, ob, lb, flags_ws, stream);
  return launch_rrf_t<64>(L, tr, ar, eps, eps_n, btr_n, xm, ym, wqm, wkm, wvm, wgm, wom, bm, w, mask_u8, any_live_ws, kp, krp, x_raw, bias_raw, y_raw, s_use, qb, kb, vb, gb, ob, lb, flags_ws, stream);
}

template <bool USE_SDB_TMA>
inline cudaError_t dispatch_afb_split(
    int L, int nqt, int sms,
    const CUtensorMap& qm, const CUtensorMap& dom, const CUtensorMap& km, const CUtensorMap& vm,
    const CUtensorMap& bm, const CUtensorMap& dbm,
    const ta::bf* bias_raw, const float* lse, const float* delta, const uint8_t* mask_u8,
    float* dbias_f32, ta::bf* dq_out, ta::bf* dk_out, ta::bf* dv_out, cudaStream_t stream) {
  using namespace ta;
  const int smem = USE_SDB_TMA ? afb::SMEM_SDB : afb::SMEM_DIRECT;
  const int grid = std::min(L * NH, sms);
  auto run = [&](auto ka, auto kb) -> cudaError_t {
    auto kfn = ta_onchip_bwd_core_atomicfree<USE_SDB_TMA, decltype(ka)::value, decltype(kb)::value>;
    cudaError_t e = ensure_smem(kfn, smem, stream);
    if (e != cudaSuccess) return e;
    kfn<<<grid, afb::THREADS, smem, stream>>>(
        L, nqt, kScale * kLog2e, kScale, qm, dom, km, vm, bm, dbm,
        bias_raw, lse, delta, mask_u8, dbias_f32, dq_out, dk_out, dv_out);
    return cudaGetLastError();
  };
  if (L <= 184) return run(std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{});
  if (L <= 192) return run(std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{});
  if (L <= 200) return run(std::integral_constant<int, 32>{}, std::integral_constant<int, 40>{});
  if (L <= 208) return run(std::integral_constant<int, 40>{}, std::integral_constant<int, 40>{});
  return run(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{});
}

inline cudaError_t dispatch_afb2_split(
    int L, int nqt, int sms,
    const CUtensorMap& qm, const CUtensorMap& dom, const CUtensorMap& km, const CUtensorMap& vm,
    const CUtensorMap& bm, const CUtensorMap& dbm,
    const ta::bf* bias_raw, const float* lse, const float* delta, const uint8_t* mask_u8,
    float* dbias_f32, ta::bf* dq_out, ta::bf* dk_out, ta::bf* dv_out, cudaStream_t stream) {
  using namespace ta;
  const int grid = std::min(L * NH, sms);
  auto run = [&](auto ka, auto kb, auto qt) -> cudaError_t {
    auto kfn = ta_onchip_bwd_core_af_v2<decltype(ka)::value, decltype(kb)::value, decltype(qt)::value>;
    cudaError_t e = ensure_smem(kfn, afb2::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<grid, afb2::THREADS, afb2::SMEM, stream>>>(
        L, nqt, kScale * kLog2e, kScale, qm, dom, km, vm, bm, dbm,
        bias_raw, lse, delta, mask_u8, dbias_f32, dq_out, dk_out, dv_out);
    return cudaGetLastError();
  };
  if (L <= 184) return run(std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 0>{});
  if (L <= 192) return run(std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 0>{});
  if (L <= 200) return run(std::integral_constant<int, 32>{}, std::integral_constant<int, 40>{}, std::integral_constant<int, 8>{});
  return run(std::integral_constant<int, 40>{}, std::integral_constant<int, 40>{}, std::integral_constant<int, 16>{});
}

inline cudaError_t dispatch_w3df(
    int L, int sms,
    const CUtensorMap& qm, const CUtensorMap& dom, const CUtensorMap& km, const CUtensorMap& vm,
    const CUtensorMap& bm, const CUtensorMap& dbm,
    const ta::bf* q_raw, const ta::bf* do_raw, const ta::bf* k_raw, const ta::bf* v_raw,
    const ta::bf* bias_raw, const float* lse, const float* delta, const uint8_t* mask_u8,
    float* dbias_f32, ta::bf* dq_out, ta::bf* dk_out, ta::bf* dv_out, cudaStream_t stream) {
  using namespace ta;
  const int ntasks = NH * ((L + w3df::KR - 1) / w3df::KR) * 3;
  const int grid = std::min(ntasks, sms);
  auto run = [&](auto kfn, auto ktail_fn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, w3df::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<grid, w3df::THREADS, w3df::SMEM, stream>>>(
        L, ntasks, kScale * kLog2e, kScale,
        qm, dom, km, vm, bm, dbm,
        q_raw, do_raw, k_raw, v_raw, bias_raw, lse, delta, mask_u8, dbias_f32, dq_out, dk_out, dv_out);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    ktail_fn<<<L * NH, 256, 0, stream>>>(
        L, kScale * kLog2e, kScale, q_raw, do_raw, k_raw, v_raw, bias_raw, lse, delta, mask_u8,
        dbias_f32, dq_out, dk_out, dv_out);
    return cudaGetLastError();
  };
  return (L == 200) ? run(ta_onchip_bwd_core_w3d_fold<8>, ta_bwd_ktail<8>)
                    : run(ta_onchip_bwd_core_w3d_fold<16>, ta_bwd_ktail<16>);
}
#endif  // TC2_W41A_EXPERIMENTAL

inline cudaError_t dispatch_w3df_ship(
    int L, int sms,
    const CUtensorMap& qm, const CUtensorMap& dom, const CUtensorMap& km, const CUtensorMap& vm,
    const CUtensorMap& bm, const CUtensorMap& dbm,
    const ta::bf* q_raw, const ta::bf* do_raw, const ta::bf* k_raw, const ta::bf* v_raw,
    const ta::bf* bias_raw, const float* lse, const float* delta, const uint8_t* mask_u8,
    float* dbias_f32, ta::bf* dq_out, ta::bf* dk_out, ta::bf* dv_out, cudaStream_t stream) {
  using namespace ta;
  const int ntasks = NH * ((L + w3df::KR - 1) / w3df::KR) * 3;
  const int grid = std::min(ntasks, sms);
  auto run = [&](auto kfn, auto ktail_fn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, w3df::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<grid, w3df::THREADS, w3df::SMEM, stream>>>(
        L, ntasks, kScale * kLog2e, kScale,
        qm, dom, km, vm, bm, dbm,
        q_raw, do_raw, k_raw, v_raw, bias_raw, lse, delta, mask_u8, dbias_f32, dq_out, dk_out, dv_out);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    ktail_fn<<<L * NH, 256, 0, stream>>>(
        L, kScale * kLog2e, kScale, q_raw, do_raw, k_raw, v_raw, bias_raw, lse, delta, mask_u8,
        dbias_f32, dq_out, dk_out, dv_out);
    return cudaGetLastError();
  };
  return (L == 200) ? run(ta_onchip_bwd_core_w3d_fold<8>, ta_bwd_ktail<8>)
                    : run(ta_onchip_bwd_core_w3d_fold<16>, ta_bwd_ktail<16>);
}

inline cudaError_t dispatch_w3dp(
    int L, int kt_used, int qs_total, int sms,
    const CUtensorMap& qm, const CUtensorMap& dom, const CUtensorMap& km, const CUtensorMap& vm,
    const CUtensorMap& bm, const CUtensorMap& dbm,
    const float* lse, const float* delta, const uint8_t* mask_u8,
    ta::bf* dq_out, ta::bf* dk_out, ta::bf* dv_out, cudaStream_t stream) {
  using namespace ta;
  const int ntasks = NH * ((L + w3dp::KR - 1) / w3dp::KR) * kt_used;
  const int grid = std::min(ntasks, sms);
  auto run = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, w3dp::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<grid, w3dp::THREADS, w3dp::SMEM, stream>>>(
        L, kt_used, qs_total, ntasks, kScale * kLog2e, kScale,
        qm, dom, km, vm, bm, dbm, lse, delta, mask_u8, dq_out, dk_out, dv_out);
    return cudaGetLastError();
  };
  const int tail = L % 64;
  if (tail == 8) return run(ta_onchip_bwd_core_w3d_fast<8>);
  if (tail == 16) return run(ta_onchip_bwd_core_w3d_fast<16>);
  return run(ta_onchip_bwd_core_w3d_fast<0>);
}

#ifdef TC2_W41A_EXPERIMENTAL
inline cudaError_t launch_kvres_core_dispatch(
    int L, int nk_full, int tail_k, bool save_lse,
    const CUtensorMap& qm, const CUtensorMap& km, const CUtensorMap& vm, const CUtensorMap& bm,
    const ta::bf* bias_raw, ta::bf* o_ptr, float* lse_ptr, int* flags_ws, int sms, cudaStream_t stream) {
  using namespace ta;
  const int ntasks = NH * ((L + kvres::R - 1) / kvres::R);
  const int grid = std::min(ntasks, sms);
  const float scl = kScale * kLog2e;
  auto run = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, kvres::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<grid, kvres::THREADS, kvres::SMEM, stream>>>(
        L, nk_full, tail_k, ntasks, scl, qm, km, vm, bm, bias_raw, o_ptr, lse_ptr, flags_ws);
    return cudaGetLastError();
  };
  if (tail_k == 0) return save_lse ? run(ta_flat_fwd_core_kvres<0, true>) : run(ta_flat_fwd_core_kvres<0, false>);
  if (tail_k <= 8) return save_lse ? run(ta_flat_fwd_core_kvres<8, true>) : run(ta_flat_fwd_core_kvres<8, false>);
  if (tail_k <= 16) return save_lse ? run(ta_flat_fwd_core_kvres<16, true>) : run(ta_flat_fwd_core_kvres<16, false>);
  return save_lse ? run(ta_flat_fwd_core_kvres<64, true>) : run(ta_flat_fwd_core_kvres<64, false>);
}
#endif  // TC2_W41A_EXPERIMENTAL

inline cudaError_t launch_flat_core_dispatch(
    int L, int qt_used, int nk_full, int tail_k, bool save_lse,
    const CUtensorMap& qm, const CUtensorMap& km, const CUtensorMap& vm, const CUtensorMap& bm,
    ta::bf* o_ptr, float* lse_ptr, int* flags_ws, int grid, cudaStream_t stream) {
  using namespace ta;
  const long ntasks = static_cast<long>(NH) * ((L + f64::R - 1) / f64::R) * qt_used;
  const float scl = kScale * kLog2e;
  auto run = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, f64::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<grid, f64::THREADS, f64::SMEM, stream>>>(
        L, NH, L, qt_used, nk_full, tail_k, static_cast<int>(ntasks), scl,
        qm, km, vm, bm, o_ptr, lse_ptr, flags_ws);
    return cudaGetLastError();
  };
  if (tail_k == 0) return save_lse ? run(ta_flat_fwd_core_wgmma64<0, true>) : run(ta_flat_fwd_core_wgmma64<0, false>);
  if (tail_k <= 8) return save_lse ? run(ta_flat_fwd_core_wgmma64<8, true>) : run(ta_flat_fwd_core_wgmma64<8, false>);
  if (tail_k <= 16) return save_lse ? run(ta_flat_fwd_core_wgmma64<16, true>) : run(ta_flat_fwd_core_wgmma64<16, false>);
  if (tail_k <= 32) return save_lse ? run(ta_flat_fwd_core_wgmma64<32, true>) : run(ta_flat_fwd_core_wgmma64<32, false>);
  return save_lse ? run(ta_flat_fwd_core_wgmma64<64, true>) : run(ta_flat_fwd_core_wgmma64<64, false>);
}

}  // namespace

// ---------------------------------------------------------------------------
// Public raw launchers (used by frozen ABI wrappers & standalone test C-ABI)
//   fwd_mode: 0 = auto (row-resident <= 208, flat 209..256), 1 = force row-resident, 2 = force flat L^2
//   save_mode: 0 = rec0 nosave, 1 = save O+LSE (no QKVG), 2 = save QKVG+O+LSE
// ---------------------------------------------------------------------------
Tc2Status launch_triattn_onchip_fwd_raw(
    int L, float eps, int ending, bool add_res, int save_mode, int fwd_mode,
    const ta::bf* x, const uint8_t* mask_u8,
    const TaSm90Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const ta::bf* bias_in_opt, const BiasOutSeam* bias_out_seam,
    ta::bf* q_buf, ta::bf* k_buf, ta::bf* v_buf, ta::bf* g_buf,
    ta::bf* sbias_buf, ta::bf* o_buf, float* lse_buf,
    int* flags_ws, int* any_live_ws,
    ta::bf* out, cudaStream_t stream) {
  using namespace ta;
  if (L < 64 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  if (save_mode < 0 || save_mode > 2) return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (keep_rate_ptr && !is_aligned(keep_rate_ptr, alignof(float))) return TC2_ERR_INVALID_ARG;
  if (!x || !out || !flags_ws || !any_live_ws) return TC2_ERR_INVALID_ARG;
  if (!is_aligned(x, 16ULL) || !is_aligned(out, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (!bias_in_opt && !sbias_buf) return TC2_ERR_INVALID_ARG;
  if (bias_in_opt && !is_aligned(bias_in_opt, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (sbias_buf && !is_aligned(sbias_buf, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (save_mode >= 1 && (!o_buf || !lse_buf)) return TC2_ERR_INVALID_ARG;
  if (lse_buf && !is_aligned(lse_buf, alignof(float))) return TC2_ERR_INVALID_ARG;
  if (save_mode == 2 && (!q_buf || !k_buf || !v_buf || !g_buf)) return TC2_ERR_INVALID_ARG;
  const bool emit_bias = (bias_out_seam != nullptr && bias_out_seam->bias_out != nullptr);
  if (emit_bias && (!bias_out_seam->gamma_next || !bias_out_seam->beta_next || !bias_out_seam->wb16_next)) {
    return TC2_ERR_INVALID_ARG;
  }
#ifdef TC2_W41A_EXPERIMENTAL
  const bool use_rrf = (fwd_mode == 1);
  if (use_rrf && (L < 128 || L > 208)) return TC2_ERR_INVALID_ARG;
  if (!use_rrf && (!q_buf || !k_buf || !v_buf || !g_buf || !o_buf)) return TC2_ERR_INVALID_ARG;
#else
  if (fwd_mode == 1 || fwd_mode == 3) return TC2_ERR_UNSUPPORTED_ARCH;
  const bool use_rrf = false;
  if (!q_buf || !k_buf || !v_buf || !g_buf || !o_buf) return TC2_ERR_INVALID_ARG;
#endif

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int sms = sm_count(dev);
  const int tr = ending ? 1 : 0;
  const bool has_drop = (keep_u8 != nullptr);
  const bf* bias_src = bias_in_opt ? bias_in_opt : sbias_buf;

  ta_onchip_any_live<<<1, 128, 0, stream>>>(mask_u8, L, any_live_ws);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

#ifdef TC2_W41A_EXPERIMENTAL
  if (use_rrf) {
    if (!bias_in_opt) {
      const int total_rows = L * L;
      const int bgrid = (total_rows + 31) / 32;
      ta_onchip_bias_proj<<<bgrid, 128, 0, stream>>>(
          L, tr, eps, kInvScale, x, w.wb16, w.gamma, w.beta, mask_u8, any_live_ws, sbias_buf);
      if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    }
    if (cudaMemsetAsync(flags_ws, 0, sizeof(int), stream) != cudaSuccess) return TC2_ERR_CUDA;
    CUtensorMap xm{}, ym{}, wqm{}, wkm{}, wvm{}, wgm{}, wom{}, bm{};
    if (!make_pair_tma(&xm, x, L, tr, "oc_x") ||
        !make_pair_tma(&ym, out, L, tr, "oc_y") ||
        !make_w128_map(&wqm, w.w4 + 0 * C * C, "oc_wq") ||
        !make_w128_map(&wkm, w.w4 + 1 * C * C, "oc_wk") ||
        !make_w128_map(&wvm, w.w4 + 2 * C * C, "oc_wv") ||
        !make_w128_map(&wgm, w.w4 + 3 * C * C, "oc_wg") ||
        !make_w128_map(&wom, w.wo, "oc_wo") ||
        !make_bias_tma(&bm, bias_src, L, "oc_b")) {
      return TC2_ERR_INVALID_ARG;
    }
    cudaError_t e = dispatch_rrf_flags(
        save_mode, add_res, has_drop, emit_bias, L, tr, eps, emit_bias ? bias_out_seam : nullptr,
        xm, ym, wqm, wkm, wvm, wgm, wom, bm,
        w, mask_u8, any_live_ws, keep_u8, keep_rate_ptr,
        x, bias_src, out, q_buf, k_buf, v_buf, g_buf, o_buf, lse_buf, flags_ws, stream);
    return (e == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }
#endif  // TC2_W41A_EXPERIMENTAL

  // Flattened L^2 path for tr=0 (625 chunks @ L=200); hardware 4D/3D TMA transpose path for tr=1!
  const int T = L * L;
  const int nchunks = tr ? (L * ((L + 63) / 64)) : (T / 64);
  const int ntiles = (nchunks + 1) / 2;
  const int pgrid = std::min(ntiles, sms);
  auto mk_io = [&](CUtensorMap* m, const void* p, const char* nm) {
    return tr ? make_pair_tma(m, p, L, 1, nm) : make_flat_pair_tma(m, p, T, nm);
  };
  auto mk_act = [&](CUtensorMap* m, const void* p, const char* nm) {
    return tr ? make_pair_tma(m, p, L, 0, nm) : make_flat_pair_tma(m, p, T, nm);
  };
  CUtensorMap xm{}, ym{}, wm{}, wbm{}, qm{}, km{}, vm{}, gm{}, om{}, wom{};
  if (!mk_io(&xm, x, "fl_x") || !mk_io(&ym, out, "fl_y") ||
      !mk_act(&qm, q_buf, "fl_q") || !mk_act(&km, k_buf, "fl_k") ||
      !mk_act(&vm, v_buf, "fl_v") || !mk_act(&gm, g_buf, "fl_g") ||
      !mk_act(&om, o_buf, "fl_o") ||
      !make_map<2>(&wm, w.w4, {static_cast<uint64_t>(C), static_cast<uint64_t>(4 * C)}, {static_cast<uint64_t>(C)}, {64, 256}, CU_TENSOR_MAP_SWIZZLE_128B, "fl_w4") ||
      !make_map<2>(&wbm, w.wb16, {static_cast<uint64_t>(C), 16ULL}, {static_cast<uint64_t>(C)}, {64, 16}, CU_TENSOR_MAP_SWIZZLE_128B, "fl_wb") ||
      !make_map<2>(&wom, w.wo, {static_cast<uint64_t>(C), static_cast<uint64_t>(C)}, {static_cast<uint64_t>(C)}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "fl_wo")) {
    return TC2_ERR_INVALID_ARG;
  }
  if (bias_in_opt) {
    cudaError_t e = ensure_smem(ta_flat_front_wgmma<true>, flat_fr::SMEM, stream);
    if (e != cudaSuccess) return TC2_ERR_CUDA;
    ta_flat_front_wgmma<true><<<pgrid, flat_fr::THREADS, flat_fr::SMEM, stream>>>(
        L, T, nchunks, ntiles, eps, kInvScale, tr, xm, wm, wbm, x, w.gamma, w.beta, mask_u8,
        qm, km, vm, gm, nullptr, any_live_ws);
  } else {
    cudaError_t e = ensure_smem(ta_flat_front_wgmma<false>, flat_fr::SMEM, stream);
    if (e != cudaSuccess) return TC2_ERR_CUDA;
    ta_flat_front_wgmma<false><<<pgrid, flat_fr::THREADS, flat_fr::SMEM, stream>>>(
        L, T, nchunks, ntiles, eps, kInvScale, tr, xm, wm, wbm, x, w.gamma, w.beta, mask_u8,
        qm, km, vm, gm, sbias_buf, any_live_ws);
  }
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  CUtensorMap cqm{}, ckm{}, cvm{}, cbm{};
  if (!make_head_tma(&cqm, q_buf, L, "fl_cq") || !make_head_tma(&ckm, k_buf, L, "fl_ck") ||
      !make_head_tma(&cvm, v_buf, L, "fl_cv") || !make_bias_tma(&cbm, bias_src, L, "fl_cb")) {
    return TC2_ERR_INVALID_ARG;
  }
  if (cudaMemsetAsync(flags_ws, 0, sizeof(int), stream) != cudaSuccess) return TC2_ERR_CUDA;
  const int nk_full = L / 64;
  const int tail_k = L - nk_full * 64;
  const int qt_used = nk_full + (tail_k > 0 ? 1 : 0);
  const long ntasks = static_cast<long>(NH) * ((L + f64::R - 1) / f64::R) * qt_used;
  const int cgrid = static_cast<int>(std::min<long>(ntasks, sms));
#ifdef TC2_W41A_EXPERIMENTAL
  cudaError_t ec_core = (fwd_mode == 3 && L <= 208)
                            ? launch_kvres_core_dispatch(L, nk_full, tail_k, save_mode >= 1, cqm, ckm, cvm, cbm, bias_src, o_buf, lse_buf, flags_ws, sms, stream)
                            : launch_flat_core_dispatch(L, qt_used, nk_full, tail_k, save_mode >= 1, cqm, ckm, cvm, cbm, o_buf, lse_buf, flags_ws, cgrid, stream);
#else
  cudaError_t ec_core = launch_flat_core_dispatch(L, qt_used, nk_full, tail_k, save_mode >= 1, cqm, ckm, cvm, cbm, o_buf, lse_buf, flags_ws, cgrid, stream);
#endif
  if (ec_core != cudaSuccess) return TC2_ERR_CUDA;
  auto run_tl = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, flat_tl::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<pgrid, flat_tl::THREADS, flat_tl::SMEM, stream>>>(
        L, T, nchunks, ntiles, tr, emit_bias ? bias_out_seam->eps_next : 0.f, kInvScale,
        emit_bias ? bias_out_seam->bias_out_tr : 0,
        w.bo_f32, w.gb_f32, keep_u8, keep_rate_ptr, x, out,
        gm, om, xm, wom, ym, mask_u8, any_live_ws,
        emit_bias ? bias_out_seam->gamma_next : nullptr,
        emit_bias ? bias_out_seam->beta_next : nullptr,
        emit_bias ? bias_out_seam->wb16_next : nullptr,
        emit_bias ? bias_out_seam->bias_out : nullptr);
    return cudaGetLastError();
  };
  cudaError_t e;
  if (emit_bias) {
    e = add_res ? (has_drop ? run_tl(ta_flat_tail_wgmma<true, true, true>) : run_tl(ta_flat_tail_wgmma<true, false, true>))
                : (has_drop ? run_tl(ta_flat_tail_wgmma<false, true, true>) : run_tl(ta_flat_tail_wgmma<false, false, true>));
  } else {
    e = add_res ? (has_drop ? run_tl(ta_flat_tail_wgmma<true, true, false>) : run_tl(ta_flat_tail_wgmma<true, false, false>))
                : (has_drop ? run_tl(ta_flat_tail_wgmma<false, true, false>) : run_tl(ta_flat_tail_wgmma<false, false, false>));
  }
  return (e == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

// bwd_mode:
//   0 = full QKVG tape + flat gate_bwd + atomic-free 1-CTA/(i,h) core (direct red_add_f32 dBias) + flat head_bwd
//   1 = full QKVG tape + flat gate_bwd + atomic-free 1-CTA/(i,h) core (sDB dBias) + flat head_bwd
//   2 = NO-QKVG selective recompute (split): flat recompute_qkvg + flat gate_bwd + atomic-free core + flat head_bwd
//   3 = NO-QKVG selective recompute (fully row-resident fused, L <= 208): ta_onchip_bwd_row_fused + epilogue
//   4 = full QKVG tape + flat gate_bwd + afb2 (sDB+TMA+qt_tail) + flat head_bwd (L<=208)
//   5 = NO-QKVG split recompute + flat gate_bwd + afb2 + flat head_bwd (L<=208)
//   6 = full QKVG tape + flat gate_bwd + w3dp (KR=2, sDB, mma_rs, N=8/16 qt_tail, SKIP_TAIL_K16) + flat head_bwd
//   7 = NO-QKVG split recompute + flat gate_bwd + w3dp + flat head_bwd
//   8 = full QKVG tape + flat gate_bwd + w3d_fold (9-tile folded L=200/208!) + flat head_bwd
//   9 = NO-QKVG split recompute + flat gate_bwd + w3d_fold + flat head_bwd
Tc2Status launch_triattn_onchip_bwd_raw(
    int L, float eps, int ending, bool add_res, bool add_dz, int bwd_mode,
    const ta::bf* x, const ta::bf* dy, const uint8_t* mask_u8,
    const TaSm90Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    ta::bf* q_buf, ta::bf* k_buf, ta::bf* v_buf, ta::bf* g_buf,
    const ta::bf* sbias_buf, const ta::bf* o_buf, const float* lse_buf,
    ta::bf* dO_ws, ta::bf* dG_ws, ta::bf* dq_ws, ta::bf* dk_ws, ta::bf* dv_ws,
    float* delta_ws, float* dbias_ws,
    ta::bf* dx_out, cudaStream_t stream,
    bool recompute_bias = false, ta::bf* sbias_ws = nullptr, int* any_live_ws = nullptr) {
  using namespace ta;
  if (L < 64 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  if (bwd_mode < 0 || bwd_mode > 9) return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (keep_rate_ptr && !is_aligned(keep_rate_ptr, alignof(float))) return TC2_ERR_INVALID_ARG;
  const bf* bias_ptr = recompute_bias ? sbias_ws : sbias_buf;
  if (!x || !dy || !dx_out || !bias_ptr || !o_buf || !lse_buf || !dbias_ws) return TC2_ERR_INVALID_ARG;
  if (recompute_bias && !any_live_ws) return TC2_ERR_INVALID_ARG;
  if (!is_aligned(x, 16ULL) || !is_aligned(dy, 16ULL) || !is_aligned(dx_out, 16ULL) ||
      !is_aligned(bias_ptr, 16ULL) || !is_aligned(o_buf, 16ULL) ||
      !is_aligned(lse_buf, alignof(float)) || !is_aligned(dbias_ws, alignof(float))) {
    return TC2_ERR_INVALID_ARG;
  }
#ifndef TC2_W41A_EXPERIMENTAL
  if (bwd_mode < 6) return TC2_ERR_UNSUPPORTED_ARCH;
#endif
  if ((bwd_mode == 3 || bwd_mode == 4 || bwd_mode == 5) && L > 208) return TC2_ERR_INVALID_ARG;
  if ((bwd_mode == 8 || bwd_mode == 9) && (L != 200 && L != 208)) return TC2_ERR_INVALID_ARG;
  if (bwd_mode != 3 && (!q_buf || !k_buf || !v_buf || !g_buf || !dO_ws || !dG_ws || !dq_ws || !dk_ws || !dv_ws || !delta_ws)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (bwd_mode == 3 && !dO_ws) return TC2_ERR_INVALID_ARG;  // dO_ws reused as GZ_WS!

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const int sms = sm_count(dev);
  const int tr = ending ? 1 : 0;
  const bool has_drop = (keep_u8 != nullptr);
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t T_u64 = l64 * l64;
  const int T = L * L;
  const int nchunks = tr ? (L * ((L + 63) / 64)) : (T / 64);
  const int ntiles = (nchunks + 1) / 2;
  const int pgrid = std::min(ntiles, sms);

  if (cudaMemsetAsync(dbias_ws, 0, T_u64 * NH * sizeof(float), stream) != cudaSuccess) return TC2_ERR_CUDA;
  if (bwd_mode >= 6) {
    if (cudaMemsetAsync(dq_ws, 0, T_u64 * C * sizeof(ta::bf), stream) != cudaSuccess) return TC2_ERR_CUDA;
  }

#ifdef TC2_W41A_EXPERIMENTAL
  if (bwd_mode == 3) {
    // Fully row-resident fused NO-QKVG backward + tiny race-free epilogue!
    const int rgrid = std::min(L, sms);
    cudaError_t e;
    const uint8_t* kp = has_drop ? keep_u8 : nullptr;
    const float* krp = has_drop ? keep_rate_ptr : nullptr;
    auto run_rf_m = [&](auto kfn) -> cudaError_t {
      cudaError_t er = ensure_smem(kfn, rrb::SMEM, stream);
      if (er != cudaSuccess) return er;
      kfn<<<rgrid, rrb::THREADS, rrb::SMEM, stream>>>(
          L, tr, eps, kScale * kLog2e, kScale, x, dy, o_buf, sbias_buf, lse_buf,
          w.w4, w.wo, w.wb_f32, w.gb_f32, w.gamma, w.beta,
          mask_u8, kp, krp, dbias_ws, dO_ws);
      return cudaGetLastError();
    };
    if (L <= 192) e = run_rf_m(ta_onchip_bwd_row_fused<32, 32>);
    else if (L <= 200) e = run_rf_m(ta_onchip_bwd_row_fused<32, 40>);
    else e = run_rf_m(ta_onchip_bwd_row_fused<40, 40>);
    if (e != cudaSuccess) return TC2_ERR_CUDA;
    const int egrid = (T + 3) / 4;
    if (add_res && add_dz) ta_onchip_row_fused_epilogue<true, true><<<egrid, 128, 0, stream>>>(L, tr, eps, dO_ws, x, dy, dbias_ws, w.wb_f32, w.gamma, mask_u8, dx_out);
    else if (add_res) ta_onchip_row_fused_epilogue<true, false><<<egrid, 128, 0, stream>>>(L, tr, eps, dO_ws, x, dy, dbias_ws, w.wb_f32, w.gamma, mask_u8, dx_out);
    else if (add_dz) ta_onchip_row_fused_epilogue<false, true><<<egrid, 128, 0, stream>>>(L, tr, eps, dO_ws, x, dy, dbias_ws, w.wb_f32, w.gamma, mask_u8, dx_out);
    else ta_onchip_row_fused_epilogue<false, false><<<egrid, 128, 0, stream>>>(L, tr, eps, dO_ws, x, dy, dbias_ws, w.wb_f32, w.gamma, mask_u8, dx_out);
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }
#endif  // TC2_W41A_EXPERIMENTAL

  // Split flattened L^2 (tr=0) / hardware 4D/3D TMA transpose (tr=1) + atomic-free core!
  auto mk_io = [&](CUtensorMap* m, const void* p, const char* nm) {
    return tr ? make_pair_tma(m, p, L, 1, nm) : make_flat_pair_tma(m, p, T, nm);
  };
  auto mk_act = [&](CUtensorMap* m, const void* p, const char* nm) {
    return tr ? make_pair_tma(m, p, L, 0, nm) : make_flat_pair_tma(m, p, T, nm);
  };
  CUtensorMap xm{}, dym{}, gm{}, om{}, wom{}, dom{}, dgm{}, sm_{}, wm4{};
  CUtensorMap cqm{}, cdom{}, ckm{}, cvm{}, cbm{}, dbm{};
  CUtensorMap hd0{}, hd1{}, hd2{}, hd3{}, hpm{};
  if (!mk_io(&xm, x, "fb_x") || !mk_io(&dym, dy, "fb_dy") ||
      !mk_act(&gm, g_buf, "fb_g") || !mk_act(&om, o_buf, "fb_o") ||
      !mk_act(&dom, dO_ws, "fb_do") || !mk_act(&dgm, dG_ws, "fb_dg") ||
      !mk_io(&sm_, dx_out, "fb_sd") ||
      !make_map<2>(&wom, w.wo, {static_cast<uint64_t>(C), static_cast<uint64_t>(C)}, {static_cast<uint64_t>(C)}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, "fb_wo") ||
      !make_map<2>(&wm4, w.w4, {static_cast<uint64_t>(C), static_cast<uint64_t>(4 * C)}, {static_cast<uint64_t>(C)}, {64, 256}, CU_TENSOR_MAP_SWIZZLE_128B, "fb_w4") ||
      !make_head_tma(&cqm, q_buf, L, "fb_cq") || !make_head_tma(&cdom, dO_ws, L, "fb_cdo") ||
      !make_head_tma(&ckm, k_buf, L, "fb_ck") || !make_head_tma(&cvm, v_buf, L, "fb_cv") ||
      !make_bias_tma(&cbm, bias_ptr, L, "fb_cb") ||
      !make_map<3>(&dbm, dbias_ws, {l64, l64, static_cast<uint64_t>(NH)}, {l64, T_u64}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, "fb_db", CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4) ||
      !mk_act(&hd0, dq_ws, "fb_hdq") || !mk_act(&hd1, dk_ws, "fb_hdk") ||
      !mk_act(&hd2, dv_ws, "fb_hdv") || !mk_act(&hd3, dG_ws, "fb_hdg") ||
      !mk_io(&hpm, dx_out, "fb_hp")) {
    return TC2_ERR_INVALID_ARG;
  }

  // Selective recompute (bwd_mode==2, 5, 7, or 9): recompute Q/K/V/G (and bias if compact Tier 2/3 tape) from Z!
  const bool need_qkvg_recomp = (bwd_mode == 2 || bwd_mode == 5 || bwd_mode == 7 || bwd_mode == 9);
  if (recompute_bias) {
    ta_onchip_any_live<<<1, 128, 0, stream>>>(mask_u8, L, any_live_ws);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  if (need_qkvg_recomp) {
    CUtensorMap rqm{}, rkm{}, rvm{}, rgm{};
    if (!mk_act(&rqm, q_buf, "rc_q") || !mk_act(&rkm, k_buf, "rc_k") ||
        !mk_act(&rvm, v_buf, "rc_v") || !mk_act(&rgm, g_buf, "rc_g")) {
      return TC2_ERR_INVALID_ARG;
    }
    if (recompute_bias) {
      CUtensorMap wbm{};
      if (!make_map<2>(&wbm, w.wb16, {static_cast<uint64_t>(C), 16ULL}, {static_cast<uint64_t>(C)}, {64, 16}, CU_TENSOR_MAP_SWIZZLE_128B, "rc_wb")) {
        return TC2_ERR_INVALID_ARG;
      }
      if (ensure_smem(ta_flat_front_wgmma<false>, flat_fr::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
      ta_flat_front_wgmma<false><<<pgrid, flat_fr::THREADS, flat_fr::SMEM, stream>>>(
          L, T, nchunks, ntiles, eps, kInvScale, tr, xm, wm4, wbm, x, w.gamma, w.beta, mask_u8,
          rqm, rkm, rvm, rgm, sbias_ws, any_live_ws);
    } else {
      if (ensure_smem(ta_flat_recompute_qkvg_wgmma, flat_fr::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
      ta_flat_recompute_qkvg_wgmma<<<pgrid, flat_fr::THREADS, flat_fr::SMEM, stream>>>(
          L, T, nchunks, ntiles, eps, tr, xm, wm4, x, w.gamma, w.beta, mask_u8, rqm, rkm, rvm, rgm);
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  } else if (recompute_bias) {
    const int bgrid = (T + 31) / 32;
    ta_onchip_bias_proj<<<bgrid, 128, 0, stream>>>(
        L, tr, eps, kInvScale, x, w.wb16, w.gamma, w.beta, mask_u8, any_live_ws, sbias_ws);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  // 1) Flattened gate_bwd
  const bool add_dy_before_seed = add_res && add_dz;
  const bool gb_add_res = add_res && !add_dz;
  const bool hb_add_seed = add_res || add_dz;
  auto run_gb = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, flat_gb::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<pgrid, flat_gb::THREADS, flat_gb::SMEM, stream>>>(
        L, T, nchunks, ntiles, tr, dym, gm, om, wom, dom, dgm, sm_,
        dy, dx_out, delta_ws, w.gb_f32, mask_u8, keep_u8, keep_rate_ptr);
    return cudaGetLastError();
  };
  cudaError_t eg = gb_add_res
                       ? (has_drop ? run_gb(ta_flat_gate_bwd_wgmma<true, true, false>) : run_gb(ta_flat_gate_bwd_wgmma<true, false, false>))
                       : (has_drop ? run_gb(ta_flat_gate_bwd_wgmma<false, true, false>) : run_gb(ta_flat_gate_bwd_wgmma<false, false, false>));
  if (eg != cudaSuccess) return TC2_ERR_CUDA;

  // 2) Core backward: winning w3d_fold + ta_bwd_ktail (L=200/208) or w3dp (KR=2, sDB, mma_rs, bf16x2).
  const int nqt = (L + 63) / 64;
#ifdef TC2_W41A_EXPERIMENTAL
  cudaError_t ec = (bwd_mode == 8 || bwd_mode == 9)
                       ? dispatch_w3df_ship(L, sms, cqm, cdom, ckm, cvm, cbm, dbm, q_buf, dO_ws, k_buf, v_buf, bias_ptr, lse_buf, delta_ws, mask_u8, dbias_ws, dq_ws, dk_ws, dv_ws, stream)
                       : (bwd_mode == 6 || bwd_mode == 7)
                             ? dispatch_w3dp(L, nqt, nqt, sms, cqm, cdom, ckm, cvm, cbm, dbm, lse_buf, delta_ws, mask_u8, dq_ws, dk_ws, dv_ws, stream)
                             : (bwd_mode == 4 || bwd_mode == 5)
                                   ? dispatch_afb2_split(L, nqt, sms, cqm, cdom, ckm, cvm, cbm, dbm, bias_ptr, lse_buf, delta_ws, mask_u8, dbias_ws, dq_ws, dk_ws, dv_ws, stream)
                                   : (bwd_mode == 1)
                                         ? dispatch_afb_split<true>(L, nqt, sms, cqm, cdom, ckm, cvm, cbm, dbm, bias_ptr, lse_buf, delta_ws, mask_u8, dbias_ws, dq_ws, dk_ws, dv_ws, stream)
                                         : dispatch_afb_split<false>(L, nqt, sms, cqm, cdom, ckm, cvm, cbm, dbm, bias_ptr, lse_buf, delta_ws, mask_u8, dbias_ws, dq_ws, dk_ws, dv_ws, stream);
#else
  cudaError_t ec = (bwd_mode == 8 || bwd_mode == 9)
                       ? dispatch_w3df_ship(L, sms, cqm, cdom, ckm, cvm, cbm, dbm, q_buf, dO_ws, k_buf, v_buf, bias_ptr, lse_buf, delta_ws, mask_u8, dbias_ws, dq_ws, dk_ws, dv_ws, stream)
                       : dispatch_w3dp(L, nqt, nqt, sms, cqm, cdom, ckm, cvm, cbm, dbm, lse_buf, delta_ws, mask_u8, dq_ws, dk_ws, dv_ws, stream);
#endif
  if (ec != cudaSuccess) return TC2_ERR_CUDA;

  // 3) Flattened head_bwd
  auto run_hb = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, flat_hb::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<pgrid, flat_hb::THREADS, flat_hb::SMEM, stream>>>(
        L, T, nchunks, ntiles, eps, tr, hd0, hd1, hd2, hd3, xm, wm4, hpm,
        x, dx_out, dbias_ws, w.wb_f32, w.gamma, mask_u8, add_dy_before_seed ? dy : nullptr);
    return cudaGetLastError();
  };
  cudaError_t eh = add_dy_before_seed
                       ? run_hb(ta_flat_head_bwd_wgmma<true, true>)
                       : (hb_add_seed ? run_hb(ta_flat_head_bwd_wgmma<true, false>)
                                      : run_hb(ta_flat_head_bwd_wgmma<false, false>));
  return (eh == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

// ---------------------------------------------------------------------------
// Frozen ABI entrypoints (Tc2TriAttnFwdArgs / Tc2TriAttnBwdArgs)
// ---------------------------------------------------------------------------
Tc2Status tc2_sm90a_triattn_onchip_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->ctx->arch_id != TC2_ARCH_SM90A) return TC2_ERR_UNSUPPORTED_ARCH;
  if (args->ln_stats_out.valid != 0 || args->dims->C_z != ta::C) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L < 64 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t l64 = static_cast<uint64_t>(L), T = l64 * l64;
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->z_out, T)) return TC2_ERR_INVALID_ARG;
  const uint8_t* mask_u8 = nullptr;
  if (!extract_seq_mask(args->masks, static_cast<uint32_t>(L), &mask_u8)) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr && (!is_aligned(args->keep_rate_ptr, alignof(float)) || !range_valid(args->keep_rate_ptr, sizeof(float)))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t keep_bytes = l64 * static_cast<uint64_t>(ta::C);
  if (args->keep_u8 && !range_valid(args->keep_u8, keep_bytes)) return TC2_ERR_INVALID_ARG;
  if (args->ctx->scratch_bytes > 0 &&
      (!args->ctx->scratch_ptr || !is_aligned(args->ctx->scratch_ptr, TC2_CACHE_ALIGN) ||
       !range_valid(args->ctx->scratch_ptr, args->ctx->scratch_bytes))) {
    return TC2_ERR_INVALID_ARG;
  }
  const int dir = args->ending ? 1 : 0;
  TaSm90Weights w{};
  uint64_t total_slab = 0;
  if (!unpack_weights(args->ctx, args->dims, args->weights, dir, &w, &total_slab)) return TC2_ERR_INVALID_ARG;

  const uint64_t pair_bytes = T * ta::C * 2ULL;
  const uint64_t bias_bytes = T * ta::NH * 2ULL;
  const uint64_t lse_bytes = T * ta::NH * 4ULL;
  bool save = (args->save_for_bwd != 0);
  int save_mode = 0;
  ta::bf *q = nullptr, *k = nullptr, *v = nullptr, *g = nullptr, *sbias = nullptr, *o = nullptr;
  float* lse = nullptr;
  Bump scratch{static_cast<uint8_t*>(args->ctx->scratch_ptr), 0, args->ctx->scratch_bytes};
  if (save) {
    if (!args->tape) return TC2_ERR_INVALID_ARG;
    if (args->tape->save_mask == TC2_SAVE_MASK_TIER_1_ENTRY) {
      save = false;
      save_mode = 0;
    } else {
      if (!slice_in_bounds(args->ctx, args->tape->ta_o[dir], pair_bytes) ||
          !slice_in_bounds(args->ctx, args->tape->ta_lse[dir], lse_bytes)) {
        return TC2_ERR_INVALID_ARG;
      }
      if (args->tape->ta_bias[dir].bytes != 0ULL &&
          !slice_in_bounds(args->ctx, args->tape->ta_bias[dir], bias_bytes)) {
        return TC2_ERR_INVALID_ARG;
      }
      if (args->tape->ta_qkvg[dir].bytes != 0ULL &&
          !slice_in_bounds(args->ctx, args->tape->ta_qkvg[dir], 4ULL * pair_bytes)) {
        return TC2_ERR_INVALID_ARG;
      }
      uint8_t* tb = static_cast<uint8_t*>(args->ctx->tape_base);
      if (args->tape->ta_bias[dir].bytes != 0ULL) {
        sbias = reinterpret_cast<ta::bf*>(tb + args->tape->ta_bias[dir].offset);
      }
      o = reinterpret_cast<ta::bf*>(tb + args->tape->ta_o[dir].offset);
      lse = reinterpret_cast<float*>(tb + args->tape->ta_lse[dir].offset);
      if (args->tape->ta_qkvg[dir].bytes != 0ULL) {
        ta::bf* qkvg = reinterpret_cast<ta::bf*>(tb + args->tape->ta_qkvg[dir].offset);
        q = qkvg; k = qkvg + T * ta::C; v = qkvg + 2ULL * T * ta::C; g = qkvg + 3ULL * T * ta::C;
        save_mode = 2;
      } else {
        save_mode = 1;
      }
    }
  }
  if (!sbias) sbias = static_cast<ta::bf*>(scratch.alloc(bias_bytes));
  if (!q) {
    ta::bf* qkvg = static_cast<ta::bf*>(scratch.alloc(4ULL * pair_bytes));
    if (!qkvg) return TC2_ERR_OOM;
    q = qkvg; k = qkvg + T * ta::C; v = qkvg + 2ULL * T * ta::C; g = qkvg + 3ULL * T * ta::C;
  }
  if (!o) o = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  int* flags_ws = static_cast<int*>(scratch.alloc(2ULL * sizeof(int)));
  int* any_live_ws = static_cast<int*>(scratch.alloc(sizeof(int)));
  if (!sbias || !o || !flags_ws || !any_live_ws) return TC2_ERR_OOM;
  const LiveRange lr[] = {
      {args->z_in.ptr, pair_bytes, false},
      {args->z_out.ptr, pair_bytes, true},
      {args->ctx->weight_slab_base, total_slab, false},
      {mask_u8, mask_u8 ? l64 : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? keep_bytes : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL, false},
      {sbias, bias_bytes, true},
      {q, pair_bytes, true}, {k, pair_bytes, true}, {v, pair_bytes, true}, {g, pair_bytes, true},
      {o, pair_bytes, true},
      {lse, lse ? lse_bytes : 0ULL, true},
      {flags_ws, 2ULL * sizeof(int), true},
      {any_live_ws, sizeof(int), true},
  };
  if (!validate_live_ranges(lr, static_cast<int>(sizeof(lr) / sizeof(lr[0])))) return TC2_ERR_INVALID_ARG;
  return launch_triattn_onchip_fwd_raw(
      L, args->eps, dir, args->add_residual != 0, save_mode, 2,
      static_cast<const ta::bf*>(args->z_in.ptr), mask_u8, w, args->keep_u8, args->keep_rate_ptr,
      nullptr, nullptr, q, k, v, g, sbias, o, lse, flags_ws, any_live_ws,
      static_cast<ta::bf*>(args->z_out.ptr), static_cast<cudaStream_t>(args->ctx->stream));
}

Tc2Status tc2_sm90a_triattn_onchip_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) return TC2_ERR_INVALID_ARG;
  if (args->ctx->arch_id != TC2_ARCH_SM90A) return TC2_ERR_UNSUPPORTED_ARCH;
  if (args->dims->C_z != ta::C) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L < 64 || L > 256 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  const uint64_t l64 = static_cast<uint64_t>(L), T = l64 * l64;
  if (!pair_view_ok(args->z_in, T) || !pair_view_ok(args->dz_out, T) || !pair_view_ok(args->dz_in, T)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* mask_u8 = nullptr;
  if (!extract_seq_mask(args->masks, static_cast<uint32_t>(L), &mask_u8)) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_rate_ptr && (!is_aligned(args->keep_rate_ptr, alignof(float)) || !range_valid(args->keep_rate_ptr, sizeof(float)))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t keep_bytes = l64 * static_cast<uint64_t>(ta::C);
  if (args->keep_u8 && !range_valid(args->keep_u8, keep_bytes)) return TC2_ERR_INVALID_ARG;
  if (args->ctx->scratch_bytes > 0 &&
      (!args->ctx->scratch_ptr || !is_aligned(args->ctx->scratch_ptr, TC2_CACHE_ALIGN) ||
       !range_valid(args->ctx->scratch_ptr, args->ctx->scratch_bytes))) {
    return TC2_ERR_INVALID_ARG;
  }
  const int dir = args->ending ? 1 : 0;
  TaSm90Weights w{};
  uint64_t total_slab = 0;
  if (!unpack_weights(args->ctx, args->dims, args->weights, dir, &w, &total_slab)) return TC2_ERR_INVALID_ARG;

  const uint64_t pair_bytes = T * ta::C * 2ULL;
  const uint64_t bias_bytes = T * ta::NH * 2ULL;
  const uint64_t lse_bytes = T * ta::NH * 4ULL;
  if (!slice_in_bounds(args->ctx, args->tape->ta_o[dir], pair_bytes) ||
      !slice_in_bounds(args->ctx, args->tape->ta_lse[dir], lse_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->tape->ta_bias[dir].bytes != 0ULL &&
      !slice_in_bounds(args->ctx, args->tape->ta_bias[dir], bias_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->tape->ta_qkvg[dir].bytes != 0ULL &&
      !slice_in_bounds(args->ctx, args->tape->ta_qkvg[dir], 4ULL * pair_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  uint8_t* tb = static_cast<uint8_t*>(args->ctx->tape_base);
  const bool has_bias = (args->tape->ta_bias[dir].bytes != 0ULL);
  const bool has_qkvg = (args->tape->ta_qkvg[dir].bytes != 0ULL);
  const ta::bf* sbias_tape = has_bias ? reinterpret_cast<const ta::bf*>(tb + args->tape->ta_bias[dir].offset) : nullptr;
  const ta::bf* o = reinterpret_cast<const ta::bf*>(tb + args->tape->ta_o[dir].offset);
  const float* lse = reinterpret_cast<const float*>(tb + args->tape->ta_lse[dir].offset);

  Bump scratch{static_cast<uint8_t*>(args->ctx->scratch_ptr), 0, args->ctx->scratch_bytes};
  ta::bf *q = nullptr, *k = nullptr, *v = nullptr, *g = nullptr;
  if (has_qkvg) {
    ta::bf* qkvg = reinterpret_cast<ta::bf*>(tb + args->tape->ta_qkvg[dir].offset);
    q = qkvg; k = qkvg + T * ta::C; v = qkvg + 2ULL * T * ta::C; g = qkvg + 3ULL * T * ta::C;
  }
  ta::bf* dO_ws = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  float* dbias_ws = static_cast<float*>(scratch.alloc(lse_bytes));
  if (!dO_ws || !dbias_ws) return TC2_ERR_OOM;

  ta::bf* sbias_ws = nullptr;
  int* any_live_ws = nullptr;
  if (!has_bias) {
    sbias_ws = static_cast<ta::bf*>(scratch.alloc(bias_bytes));
    any_live_ws = static_cast<int*>(scratch.alloc(sizeof(int)));
    if (!sbias_ws || !any_live_ws) return TC2_ERR_OOM;
  }
  if (!has_qkvg) {
    q = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
    k = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
    v = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
    g = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  }
  ta::bf* dG_ws = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  ta::bf* dq_ws = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  ta::bf* dk_ws = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  ta::bf* dv_ws = static_cast<ta::bf*>(scratch.alloc(pair_bytes));
  float* delta_ws = static_cast<float*>(scratch.alloc(lse_bytes));
  if (!q || !k || !v || !g || !dG_ws || !dq_ws || !dk_ws || !dv_ws || !delta_ws) return TC2_ERR_OOM;

  const LiveRange lr[] = {
      {args->z_in.ptr, pair_bytes, false},
      {args->dz_out.ptr, pair_bytes, false},
      {args->dz_in.ptr, pair_bytes, true},
      {args->ctx->weight_slab_base, total_slab, false},
      {mask_u8, mask_u8 ? l64 : 0ULL, false},
      {args->keep_u8, args->keep_u8 ? keep_bytes : 0ULL, false},
      {args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL, false},
      {o, pair_bytes, false},
      {lse, lse_bytes, false},
      {has_bias ? static_cast<const void*>(sbias_tape) : static_cast<const void*>(sbias_ws), bias_bytes, !has_bias},
      {any_live_ws, any_live_ws ? sizeof(int) : 0ULL, true},
      {q, pair_bytes, !has_qkvg}, {k, pair_bytes, !has_qkvg},
      {v, pair_bytes, !has_qkvg}, {g, pair_bytes, !has_qkvg},
      {dO_ws, pair_bytes, true},
      {dG_ws, pair_bytes, true},
      {dq_ws, pair_bytes, true},
      {dk_ws, pair_bytes, true},
      {dv_ws, pair_bytes, true},
      {delta_ws, lse_bytes, true},
      {dbias_ws, lse_bytes, true},
  };
  if (!validate_live_ranges(lr, static_cast<int>(sizeof(lr) / sizeof(lr[0])))) return TC2_ERR_INVALID_ARG;

  const int bwd_mode = (L == 200) ? (has_qkvg ? 8 : 9) : (has_qkvg ? 6 : 7);
  return launch_triattn_onchip_bwd_raw(
      L, args->eps, dir, args->add_residual != 0, args->cotangent.add_dz != 0, bwd_mode,
      static_cast<const ta::bf*>(args->z_in.ptr), static_cast<const ta::bf*>(args->dz_out.ptr),
      mask_u8, w, args->keep_u8, args->keep_rate_ptr,
      q, k, v, g, sbias_tape, o, lse,
      dO_ws, dG_ws, dq_ws, dk_ws, dv_ws, delta_ws, dbias_ws,
      static_cast<ta::bf*>(args->dz_in.ptr), static_cast<cudaStream_t>(args->ctx->stream),
      !has_bias, sbias_ws, any_live_ws);
}

}  // namespace tc2::sm90a_onchip

// Optional standalone test/benchmark C-ABI (excluded from sealed tc2_trunk_*.so by tc2_trunk.ver).
#ifdef TC2_SM90A_ONCHIP_TEST_API
#define TC2_W41A_EXPORT __attribute__((visibility("default")))
extern "C" TC2_W41A_EXPORT int tc2_w41a_ta_warmup() {
  using namespace tc2::sm90a_onchip::ta;
  cudaError_t e = ensure_smem(ta_flat_front_wgmma<false>, flat_fr::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_front_wgmma<true>, flat_fr::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_recompute_qkvg_wgmma, flat_fr::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  // Prewarm ALL reachable flat fwd-core specializations (tail_k in {0,8,16,32,64} x save_lse).
  e = ensure_smem(ta_flat_fwd_core_wgmma64<0, false>, f64::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_fwd_core_wgmma64<0, true>, f64::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_fwd_core_wgmma64<8, false>, f64::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_fwd_core_wgmma64<8, true>, f64::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_fwd_core_wgmma64<16, false>, f64::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_fwd_core_wgmma64<16, true>, f64::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_fwd_core_wgmma64<32, false>, f64::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_fwd_core_wgmma64<32, true>, f64::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_fwd_core_wgmma64<64, false>, f64::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_fwd_core_wgmma64<64, true>, f64::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  // Prewarm ALL reachable flat tail (add_res x has_drop x emit_bias) specializations.
  e = ensure_smem(ta_flat_tail_wgmma<false, false, false>, flat_tl::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_tail_wgmma<false, true, false>, flat_tl::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_tail_wgmma<true, false, false>, flat_tl::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_tail_wgmma<true, true, false>, flat_tl::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_tail_wgmma<false, false, true>, flat_tl::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_tail_wgmma<false, true, true>, flat_tl::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_tail_wgmma<true, false, true>, flat_tl::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_tail_wgmma<true, true, true>, flat_tl::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  // Prewarm ALL reachable flat gate_bwd (gb_add_res x has_drop) specializations.
  e = ensure_smem(ta_flat_gate_bwd_wgmma<false, false, false>, flat_gb::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_gate_bwd_wgmma<false, true, false>, flat_gb::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_gate_bwd_wgmma<true, false, false>, flat_gb::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_gate_bwd_wgmma<true, true, false>, flat_gb::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_onchip_bwd_core_w3d_fast<0>, w3dp::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_onchip_bwd_core_w3d_fast<8>, w3dp::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_onchip_bwd_core_w3d_fast<16>, w3dp::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_onchip_bwd_core_w3d_fold<8>, w3df::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_onchip_bwd_core_w3d_fold<16>, w3df::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_head_bwd_wgmma<false, false>, flat_hb::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_head_bwd_wgmma<true, false>, flat_hb::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_smem(ta_flat_head_bwd_wgmma<true, true>, flat_hb::SMEM);
  if (e != cudaSuccess) return static_cast<int>(e);
  return 0;
}

extern "C" TC2_W41A_EXPORT int tc2_w41a_ta_fwd(
    int L, float eps, int ending, int add_res, int save_mode, int fwd_mode,
    const void* x, const uint8_t* mask_u8,
    const void* w4, const void* wb16, const float* wb_f32, const float* gb_f32, const float* bo_f32,
    const void* wo, const float* gamma, const float* beta,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const void* bias_in_opt,
    void* bias_out_opt, const float* gamma_next, const float* beta_next, const void* wb16_next,
    float eps_next, int bias_out_tr,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* sbias_buf, void* o_buf, float* lse_buf,
    int* flags_ws, int* any_live_ws,
    void* out, void* stream) {
  tc2::sm90a_onchip::TaSm90Weights w{
      static_cast<const tc2::sm90a_onchip::ta::bf*>(w4),
      static_cast<const tc2::sm90a_onchip::ta::bf*>(wb16),
      wb_f32, gb_f32, bo_f32,
      static_cast<const tc2::sm90a_onchip::ta::bf*>(wo),
      gamma, beta};
  tc2::sm90a_onchip::BiasOutSeam seam{
      static_cast<tc2::sm90a_onchip::ta::bf*>(bias_out_opt),
      gamma_next, beta_next,
      static_cast<const tc2::sm90a_onchip::ta::bf*>(wb16_next),
      eps_next, bias_out_tr};
  return static_cast<int>(tc2::sm90a_onchip::launch_triattn_onchip_fwd_raw(
      L, eps, ending, add_res != 0, save_mode, fwd_mode,
      static_cast<const tc2::sm90a_onchip::ta::bf*>(x), mask_u8, w, keep_u8, keep_rate_ptr,
      static_cast<const tc2::sm90a_onchip::ta::bf*>(bias_in_opt),
      bias_out_opt ? &seam : nullptr,
      static_cast<tc2::sm90a_onchip::ta::bf*>(q_buf),
      static_cast<tc2::sm90a_onchip::ta::bf*>(k_buf),
      static_cast<tc2::sm90a_onchip::ta::bf*>(v_buf),
      static_cast<tc2::sm90a_onchip::ta::bf*>(g_buf),
      static_cast<tc2::sm90a_onchip::ta::bf*>(sbias_buf),
      static_cast<tc2::sm90a_onchip::ta::bf*>(o_buf),
      lse_buf, flags_ws, any_live_ws,
      static_cast<tc2::sm90a_onchip::ta::bf*>(out),
      static_cast<cudaStream_t>(stream)));
}

extern "C" TC2_W41A_EXPORT int tc2_w41a_ta_bwd(
    int L, float eps, int ending, int add_res, int add_dz, int bwd_mode,
    const void* x, const void* dy, const uint8_t* mask_u8,
    const void* w4, const void* wb16, const float* wb_f32, const float* gb_f32, const float* bo_f32,
    const void* wo, const float* gamma, const float* beta,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    const void* sbias_buf, const void* o_buf, const float* lse_buf,
    void* dO_ws, void* dG_ws, void* dq_ws, void* dk_ws, void* dv_ws,
    float* delta_ws, float* dbias_ws,
    void* dx_out, void* stream) {
  tc2::sm90a_onchip::TaSm90Weights w{
      static_cast<const tc2::sm90a_onchip::ta::bf*>(w4),
      static_cast<const tc2::sm90a_onchip::ta::bf*>(wb16),
      wb_f32, gb_f32, bo_f32,
      static_cast<const tc2::sm90a_onchip::ta::bf*>(wo),
      gamma, beta};
  return static_cast<int>(tc2::sm90a_onchip::launch_triattn_onchip_bwd_raw(
      L, eps, ending, add_res != 0, add_dz != 0, bwd_mode,
      static_cast<const tc2::sm90a_onchip::ta::bf*>(x),
      static_cast<const tc2::sm90a_onchip::ta::bf*>(dy), mask_u8, w, keep_u8, keep_rate_ptr,
      static_cast<tc2::sm90a_onchip::ta::bf*>(q_buf),
      static_cast<tc2::sm90a_onchip::ta::bf*>(k_buf),
      static_cast<tc2::sm90a_onchip::ta::bf*>(v_buf),
      static_cast<tc2::sm90a_onchip::ta::bf*>(g_buf),
      static_cast<const tc2::sm90a_onchip::ta::bf*>(sbias_buf),
      static_cast<const tc2::sm90a_onchip::ta::bf*>(o_buf),
      lse_buf,
      static_cast<tc2::sm90a_onchip::ta::bf*>(dO_ws),
      static_cast<tc2::sm90a_onchip::ta::bf*>(dG_ws),
      static_cast<tc2::sm90a_onchip::ta::bf*>(dq_ws),
      static_cast<tc2::sm90a_onchip::ta::bf*>(dk_ws),
      static_cast<tc2::sm90a_onchip::ta::bf*>(dv_ws),
      delta_ws, dbias_ws,
      static_cast<tc2::sm90a_onchip::ta::bf*>(dx_out),
      static_cast<cudaStream_t>(stream)));
}

extern "C" TC2_W41A_EXPORT int tc2_w41a_ta_fwd_abi(const Tc2TriAttnFwdArgs* args) {
  return static_cast<int>(tc2::sm90a_onchip::tc2_sm90a_triattn_onchip_fwd(args));
}
extern "C" TC2_W41A_EXPORT int tc2_w41a_ta_bwd_abi(const Tc2TriAttnBwdArgs* args) {
  return static_cast<int>(tc2::sm90a_onchip::tc2_sm90a_triattn_onchip_bwd(args));
}
#endif
