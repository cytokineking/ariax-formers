// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Thin XLA FFI adapter for libariax_formers_jax_ffi_*.so (Option-1 Dual-DSO Split).
// Architectural invariants:
//   - ZERO CUDA headers, ZERO direct GPU runtime or cuBLAS calls.
//   - ZERO csrc/core/core/ or csrc/core/engine/ headers.
//   - Delegates 100% of compute, planning, warmup, profiling, slab packing, and
//     device launches to afm_core_* entrypoints in singleton core DSO via $ORIGIN.
//   - Preserves all 31 tc2_trunk_*_ffi handler symbols and CMDBUF=1 compatibility.

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>

#include "afm_core_api.h"

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && !defined(TC2_NO_XLA_FFI)
#include <xla/ffi/api/c_api.h>
#include <xla/ffi/api/ffi.h>
namespace ffi = xla::ffi;

// Forward-declared opaque stream handle (zero CUDA toolkit header dependency).
struct CUstream_st;
using cudaStream_t = CUstream_st*;

namespace afm::jax_ffi {

inline Tc2StreamHandle to_stream_handle(cudaStream_t stream) noexcept {
  return static_cast<Tc2StreamHandle>(stream);
}

inline ffi::Error check_core_api_version() {
  const uint32_t got = afm_core_api_version();
  if (got != AFM_CORE_API_VERSION) {
    return ffi::Error::InvalidArgument(
        "afm_core_api_version mismatch: loaded " + std::to_string(got) +
        ", expected " + std::to_string(AFM_CORE_API_VERSION));
  }
  return ffi::Error::Success();
}

inline ffi::Error to_ffi_err(Tc2Status st, const char* where) {
  if (st == TC2_OK) return ffi::Error::Success();
  std::string msg = std::string(where) + ": " + afm_core_status_str(st);
  if (st == TC2_ERR_INVALID_ARG) return ffi::Error::InvalidArgument(msg);
  if (st == TC2_ERR_OOM) return ffi::Error::Internal(msg);
  return ffi::Error::Internal(msg);
}

inline bool ffi_ranges_overlap(
    const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return (pa < pb + b_bytes) && (pb < pa + a_bytes);
}

inline bool ffi_checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out) return false;
  if (a != 0 && b > UINT64_MAX / a) return false;
  *out = a * b;
  return true;
}

template <typename BufT>
inline bool ffi_buf_span_ok(const BufT& buf, uint64_t align = 0, uint64_t* out_bytes = nullptr) noexcept {
  uint64_t elems = 1ULL;
  for (int64_t d : buf.dimensions()) {
    if (d < 0) return false;
    if (!ffi_checked_mul_u64(elems, static_cast<uint64_t>(d), &elems)) return false;
  }
  const uint64_t elem_bytes = static_cast<uint64_t>(sizeof(*buf.typed_data()));
  uint64_t nbytes = 0ULL;
  if (!ffi_checked_mul_u64(elems, elem_bytes, &nbytes)) return false;
  if (static_cast<uint64_t>(buf.size_bytes()) != nbytes) return false;
  const void* p = buf.typed_data();
  if (nbytes > 0ULL && !p) return false;
  if (p) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(p);
    if (base > UINTPTR_MAX - nbytes) return false;
    if (align > 0ULL && (base & (align - 1ULL)) != 0ULL) return false;
  }
  if (out_bytes) *out_bytes = nbytes;
  return true;
}

template <typename BufT>
inline bool ffi_align_u8_buf(
    const BufT& buf, uint64_t align, uint64_t min_bytes,
    void** out_ptr, uint64_t* out_bytes) noexcept {
  if (!out_ptr || !out_bytes || align == 0ULL || (align & (align - 1ULL)) != 0ULL) return false;
  uint64_t raw_bytes = 0ULL;
  if (!ffi_buf_span_ok(buf, 1ULL, &raw_bytes)) return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(buf.typed_data());
  if (base == 0ULL) return false;
  const uintptr_t mask = static_cast<uintptr_t>(align - 1ULL);
  const uint64_t pad = static_cast<uint64_t>((align - (base & mask)) & mask);
  if (pad > raw_bytes) return false;
  const uint64_t avail = raw_bytes - pad;
  if (avail < min_bytes) return false;
  *out_ptr = reinterpret_cast<void*>(base + pad);
  *out_bytes = avail;
  return true;
}

template <typename BufT>
inline bool ffi_align_const_u8_buf(
    const BufT& buf, uint64_t align, uint64_t min_bytes,
    const void** out_ptr, uint64_t* out_bytes) noexcept {
  if (!out_ptr || !out_bytes || align == 0ULL || (align & (align - 1ULL)) != 0ULL) return false;
  uint64_t raw_bytes = 0ULL;
  if (!ffi_buf_span_ok(buf, 1ULL, &raw_bytes)) return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(buf.typed_data());
  if (base == 0ULL) return false;
  const uintptr_t mask = static_cast<uintptr_t>(align - 1ULL);
  const uint64_t pad = static_cast<uint64_t>((align - (base & mask)) & mask);
  if (pad > raw_bytes) return false;
  const uint64_t avail = raw_bytes - pad;
  if (avail < min_bytes) return false;
  *out_ptr = reinterpret_cast<const void*>(base + pad);
  *out_bytes = avail;
  return true;
}

template <typename BufT>
inline bool ffi_align_slab_buf(
    const BufT& buf, uint64_t align, uint64_t exact_bytes,
    void** out_ptr, uint64_t* out_bytes) noexcept {
  if (!out_ptr || !out_bytes || exact_bytes == 0ULL) return false;
  uint64_t raw_bytes = 0ULL;
  if (!ffi_buf_span_ok(buf, 1ULL, &raw_bytes)) return false;
  if (raw_bytes != exact_bytes && raw_bytes != exact_bytes + align) return false;
  if (!ffi_align_u8_buf(buf, align, exact_bytes, out_ptr, out_bytes)) return false;
  *out_bytes = exact_bytes;
  return true;
}

template <typename BufT>
inline bool ffi_align_const_slab_buf(
    const BufT& buf, uint64_t align, uint64_t exact_bytes,
    const void** out_ptr, uint64_t* out_bytes) noexcept {
  if (!out_ptr || !out_bytes || exact_bytes == 0ULL) return false;
  uint64_t raw_bytes = 0ULL;
  if (!ffi_buf_span_ok(buf, 1ULL, &raw_bytes)) return false;
  if (raw_bytes != exact_bytes && raw_bytes != exact_bytes + align) return false;
  if (!ffi_align_const_u8_buf(buf, align, exact_bytes, out_ptr, out_bytes)) return false;
  *out_bytes = exact_bytes;
  return true;
}

inline bool ffi_i64_to_u32(int64_t v, uint32_t* out) noexcept {
  if (!out || v < 0 || v > static_cast<int64_t>(UINT32_MAX)) return false;
  *out = static_cast<uint32_t>(v);
  return true;
}

inline bool ffi_ptr_aligned(const void* p, uint64_t align) noexcept {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

struct MemRange {
  const void* ptr;
  uint64_t bytes;
};

inline bool check_disjoint_ranges(
    std::initializer_list<MemRange> writables,
    std::initializer_list<MemRange> read_onlys) noexcept {
  size_t wi = 0;
  for (const MemRange& a : writables) {
    size_t wj = 0;
    for (const MemRange& b : writables) {
      if (wj > wi && ffi_ranges_overlap(a.ptr, a.bytes, b.ptr, b.bytes)) return false;
      ++wj;
    }
    for (const MemRange& r : read_onlys) {
      if (ffi_ranges_overlap(a.ptr, a.bytes, r.ptr, r.bytes)) return false;
    }
    ++wi;
  }
  return true;
}

inline ffi::Error check_full_evo_slab_meta(
    cudaStream_t stream, const void* slab_ptr, uint64_t slab_bytes,
    uint64_t need_bytes, int32_t slab_is_full_evo) {
  if (slab_bytes != need_bytes) {
    return ffi::Error::InvalidArgument("evo: weight slab size must match exact wl_total_slab_bytes");
  }
  if (!ffi_ptr_aligned(slab_ptr, TC2_WEIGHT_SLAB_ALIGN)) {
    return ffi::Error::InvalidArgument("evo: weight slab base must be 256B-aligned");
  }
  if (slab_is_full_evo != 1) {
    return ffi::Error::InvalidArgument(
        "evo: slab provenance is not FULL_EVO (PAIR_ONLY slab rejected without D2H sync)");
  }
  const Tc2Status st = afm_core_check_full_evo_slab(
      to_stream_handle(stream), slab_ptr, slab_bytes, need_bytes, slab_is_full_evo);
  if (st == TC2_OK) return ffi::Error::Success();
  if (st == TC2_ERR_INVALID_ARG) {
    return ffi::Error::InvalidArgument("evo: weight slab provenance check failed");
  }
  return ffi::Error::Internal("evo: stream capture status query failed");
}

template <typename BufT>
inline bool check_dims(const BufT& buf, std::initializer_list<int64_t> expected) {
  const auto dims = buf.dimensions();
  if (dims.size() != expected.size()) return false;
  size_t i = 0;
  for (int64_t d : expected) {
    if (dims[i++] != d) return false;
  }
  return true;
}

static ffi::Error PackSlabImpl(
    cudaStream_t stream,
    // TriMul outgoing (12)
    ffi::Buffer<ffi::BF16> to_wp, ffi::Buffer<ffi::BF16> to_bp,
    ffi::Buffer<ffi::BF16> to_wg, ffi::Buffer<ffi::BF16> to_bg,
    ffi::Buffer<ffi::BF16> to_wo, ffi::Buffer<ffi::BF16> to_bo,
    ffi::Buffer<ffi::BF16> to_wgo, ffi::Buffer<ffi::BF16> to_bgo,
    ffi::Buffer<ffi::F32> to_gi, ffi::Buffer<ffi::F32> to_bi,
    ffi::Buffer<ffi::F32> to_go, ffi::Buffer<ffi::F32> to_bo_ln,
    // TriMul incoming (12)
    ffi::Buffer<ffi::BF16> ti_wp, ffi::Buffer<ffi::BF16> ti_bp,
    ffi::Buffer<ffi::BF16> ti_wg, ffi::Buffer<ffi::BF16> ti_bg,
    ffi::Buffer<ffi::BF16> ti_wo, ffi::Buffer<ffi::BF16> ti_bo,
    ffi::Buffer<ffi::BF16> ti_wgo, ffi::Buffer<ffi::BF16> ti_bgo,
    ffi::Buffer<ffi::F32> ti_gi, ffi::Buffer<ffi::F32> ti_bi,
    ffi::Buffer<ffi::F32> ti_go, ffi::Buffer<ffi::F32> ti_bo_ln,
    // TriAttn starting (10)
    ffi::Buffer<ffi::BF16> ts_wq, ffi::Buffer<ffi::BF16> ts_wk,
    ffi::Buffer<ffi::BF16> ts_wv, ffi::Buffer<ffi::BF16> ts_wg,
    ffi::Buffer<ffi::BF16> ts_wb, ffi::Buffer<ffi::BF16> ts_gb,
    ffi::Buffer<ffi::BF16> ts_wo, ffi::Buffer<ffi::BF16> ts_bo,
    ffi::Buffer<ffi::F32> ts_gamma, ffi::Buffer<ffi::F32> ts_beta,
    // TriAttn ending (10)
    ffi::Buffer<ffi::BF16> te_wq, ffi::Buffer<ffi::BF16> te_wk,
    ffi::Buffer<ffi::BF16> te_wv, ffi::Buffer<ffi::BF16> te_wg,
    ffi::Buffer<ffi::BF16> te_wb, ffi::Buffer<ffi::BF16> te_gb,
    ffi::Buffer<ffi::BF16> te_wo, ffi::Buffer<ffi::BF16> te_bo,
    ffi::Buffer<ffi::F32> te_gamma, ffi::Buffer<ffi::F32> te_beta,
    int32_t arch_id, int32_t num_blocks, int32_t fp_lo, int32_t fp_hi,
    ffi::ResultBuffer<ffi::U8> out_slab) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (num_blocks <= 0 || num_blocks > static_cast<int32_t>(TC2_MAX_EVOFORMER_BLOCKS)) {
    return ffi::Error::InvalidArgument("num_blocks out of range");
  }
  const int64_t nb64 = static_cast<int64_t>(num_blocks);
  const auto check_tm = [nb64](const auto& wp, const auto& bp, const auto& wg, const auto& bg,
                               const auto& wo, const auto& bo, const auto& wgo, const auto& bgo,
                               const auto& gi, const auto& bi, const auto& go, const auto& bo_ln) {
    return check_dims(wp, {nb64, 256, 128}) && check_dims(bp, {nb64, 256}) &&
           check_dims(wg, {nb64, 256, 128}) && check_dims(bg, {nb64, 256}) &&
           check_dims(wo, {nb64, 128, 128}) && check_dims(bo, {nb64, 128}) &&
           check_dims(wgo, {nb64, 128, 128}) && check_dims(bgo, {nb64, 128}) &&
           check_dims(gi, {nb64, 128}) && check_dims(bi, {nb64, 128}) &&
           check_dims(go, {nb64, 128}) && check_dims(bo_ln, {nb64, 128});
  };
  const auto check_ta = [nb64](const auto& wq, const auto& wk, const auto& wv, const auto& wg,
                               const auto& wb, const auto& gb, const auto& wo, const auto& bo,
                               const auto& gamma, const auto& beta) {
    return check_dims(wq, {nb64, 128, 128}) && check_dims(wk, {nb64, 128, 128}) &&
           check_dims(wv, {nb64, 128, 128}) && check_dims(wg, {nb64, 128, 128}) &&
           check_dims(wb, {nb64, 4, 128}) && check_dims(gb, {nb64, 128}) &&
           check_dims(wo, {nb64, 128, 128}) && check_dims(bo, {nb64, 128}) &&
           check_dims(gamma, {nb64, 128}) && check_dims(beta, {nb64, 128});
  };
  if (!check_tm(to_wp, to_bp, to_wg, to_bg, to_wo, to_bo, to_wgo, to_bgo, to_gi, to_bi, to_go, to_bo_ln) ||
      !check_tm(ti_wp, ti_bp, ti_wg, ti_bg, ti_wo, ti_bo, ti_wgo, ti_bgo, ti_gi, ti_bi, ti_go, ti_bo_ln) ||
      !check_ta(ts_wq, ts_wk, ts_wv, ts_wg, ts_wb, ts_gb, ts_wo, ts_bo, ts_gamma, ts_beta) ||
      !check_ta(te_wq, te_wk, te_wv, te_wg, te_wb, te_gb, te_wo, te_bo, te_gamma, te_beta)) {
    return ffi::Error::InvalidArgument("pack_slab: stacked weight buffer shape mismatch");
  }
  const uint32_t aid = static_cast<uint32_t>(arch_id);
  const uint32_t nb = static_cast<uint32_t>(num_blocks);
  const uint64_t need = afm_core_weight_slab_bytes(aid, nb);
  void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  if (out_slab->dimensions().size() != 1 ||
      !ffi_align_slab_buf(*out_slab, TC2_CACHE_ALIGN, need, &slab_p, &slab_b)) {
    return ffi::Error::InvalidArgument("pack_slab: out_slab size/alignment mismatch");
  }
  AfmEvoSlabPackArgs args{};
  args.tm_out = {
      to_wp.typed_data(), to_bp.typed_data(), to_wg.typed_data(), to_bg.typed_data(),
      to_wo.typed_data(), to_bo.typed_data(), to_wgo.typed_data(), to_bgo.typed_data(),
      to_gi.typed_data(), to_bi.typed_data(), to_go.typed_data(), to_bo_ln.typed_data()};
  args.tm_in = {
      ti_wp.typed_data(), ti_bp.typed_data(), ti_wg.typed_data(), ti_bg.typed_data(),
      ti_wo.typed_data(), ti_bo.typed_data(), ti_wgo.typed_data(), ti_bgo.typed_data(),
      ti_gi.typed_data(), ti_bi.typed_data(), ti_go.typed_data(), ti_bo_ln.typed_data()};
  args.ta_start = {
      ts_wq.typed_data(), ts_wk.typed_data(), ts_wv.typed_data(), ts_wg.typed_data(),
      ts_wb.typed_data(), ts_gb.typed_data(), ts_wo.typed_data(), ts_bo.typed_data(),
      ts_gamma.typed_data(), ts_beta.typed_data()};
  args.ta_end = {
      te_wq.typed_data(), te_wk.typed_data(), te_wv.typed_data(), te_wg.typed_data(),
      te_wb.typed_data(), te_gb.typed_data(), te_wo.typed_data(), te_bo.typed_data(),
      te_gamma.typed_data(), te_beta.typed_data()};
  args.out_slab = slab_p;
  args.out_slab_bytes = need;
  args.arch_id = aid;
  args.num_blocks = nb;
  args.fp_lo = static_cast<uint32_t>(fp_lo);
  args.fp_hi = static_cast<uint32_t>(fp_hi);
  return to_ffi_err(afm_core_pack_evo_slab(to_stream_handle(stream), &args, 0u), "afm_core_pack_evo_slab");
}

static ffi::Error PairFwdCommon(
    cudaStream_t stream,
    bool save_for_bwd,
    ffi::Buffer<ffi::BF16> z_in,
    ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_pair_u8,
    ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset,
    int32_t use_dropout, int32_t custom_save_mask, int32_t opm_first,
    int32_t ta_layout_mode, int32_t ta_db_atomic_mode,
    float eps_tm_in, float eps_tm_out, float eps_ta, int32_t block_tap_idx, int32_t run_flags,
    int32_t raw_block_payload, int32_t include_pair_trans,
    ffi::ResultBuffer<ffi::BF16> z_out,
    ffi::ResultBuffer<ffi::U8>* tape_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    ffi::ResultBuffer<ffi::U8> cublas_ws,
    ffi::ResultBuffer<ffi::BF16>* tap_out,
    ffi::ResultBuffer<ffi::F32>* block_summary) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (num_blocks <= 0 || num_blocks > static_cast<int32_t>(TC2_MAX_EVOFORMER_BLOCKS)) {
    return ffi::Error::InvalidArgument("pair_fwd: num_blocks out of range");
  }
  if (z_in.dimensions().size() != 3 || z_in.dimensions()[0] <= 0 ||
      z_in.dimensions()[0] > 2048 ||
      z_in.dimensions()[0] != z_in.dimensions()[1] || z_in.dimensions()[2] != 128) {
    return ffi::Error::InvalidArgument("pair_fwd: z_in must have shape [L in 1..2048, L, 128]");
  }
  const int64_t L64 = z_in.dimensions()[0];
  const int64_t nb64 = static_cast<int64_t>(num_blocks);
  if (!check_dims(*z_out, {L64, L64, 128}) ||
      !check_dims(seq_mask_u8, {L64}) ||
      slab.dimensions().size() != 1 ||
      scratch_ws->dimensions().size() != 1 ||
      cublas_ws->dimensions().size() != 1 ||
      (tape_out && (*tape_out)->dimensions().size() != 1)) {
    return ffi::Error::InvalidArgument("pair_fwd: operand/output shape mismatch");
  }
  void* tape_p = nullptr;
  uint64_t tape_b = 0ULL;
  void* sc_p = nullptr;
  uint64_t sc_b = 0ULL;
  void* ws_p = nullptr;
  uint64_t ws_b = 0ULL;
  if (!ffi_align_u8_buf(*scratch_ws, TC2_CACHE_ALIGN, 1ULL, &sc_p, &sc_b) ||
      !ffi_align_u8_buf(*cublas_ws, TC2_CACHE_ALIGN, TC2_CUBLAS_WS_BYTES, &ws_p, &ws_b) ||
      (tape_out && !ffi_align_u8_buf(**tape_out, TC2_CACHE_ALIGN, 1ULL, &tape_p, &tape_b))) {
    return ffi::Error::InvalidArgument("pair_fwd: workspace/tape buffer alignment or size violation");
  }
  if (use_dropout && (!check_dims(keep_pair_u8, {nb64, 4, L64, 128}) || !check_dims(pair_kr_f32, {1}))) {
    return ffi::Error::InvalidArgument("pair_fwd: dropout keep/kr shape mismatch");
  }
  if (tap_out && !check_dims(**tap_out, {L64, L64, 128})) {
    return ffi::Error::InvalidArgument("pair_fwd: tap_out must have shape [L, L, 128]");
  }
  if (block_summary && !check_dims(**block_summary, {nb64, 2})) {
    return ffi::Error::InvalidArgument("pair_fwd: block_summary must have shape [num_blocks, 2]");
  }
  if (save_for_bwd && preset == static_cast<int32_t>(TC2_TAPE_TIER_0_NONE)) {
    return ffi::Error::InvalidArgument("pair_fwd: save_for_bwd cannot use TIER_0_NONE");
  }
  if (save_for_bwd && preset == static_cast<int32_t>(TC2_TAPE_TIER_AUTO)) {
    return ffi::Error::InvalidArgument("pair_fwd: AUTO preset must be resolved before FFI");
  }
  if (block_tap_idx < -1 || block_tap_idx >= num_blocks) {
    return ffi::Error::InvalidArgument("pair_fwd: block_tap_idx out of range");
  }
  const uint32_t aid = static_cast<uint32_t>(arch_id);
  const uint32_t nb = static_cast<uint32_t>(num_blocks);
  if (raw_block_payload < 0 || raw_block_payload > 1 ||
      include_pair_trans < 0 || include_pair_trans > 1) {
    return ffi::Error::InvalidArgument("pair_fwd: raw_block_payload/include_pair_trans must be 0 or 1");
  }
  if (raw_block_payload != 0 && nb != 1u) {
    return ffi::Error::InvalidArgument("pair_fwd: raw_block_payload requires num_blocks == 1");
  }
  const uint64_t expected_slab =
      (raw_block_payload != 0) ? afm_core_block_weight_bytes(aid) : afm_core_weight_slab_bytes(aid, nb);
  const void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  if (raw_block_payload != 0) {
    if (expected_slab == 0ULL || static_cast<uint64_t>(slab.size_bytes()) != expected_slab) {
      return ffi::Error::InvalidArgument("pair_fwd: weight slab size mismatch");
    }
    slab_p = slab.typed_data();
    slab_b = expected_slab;
  } else {
    if (expected_slab == 0ULL ||
        !ffi_align_const_slab_buf(slab, TC2_CACHE_ALIGN, expected_slab, &slab_p, &slab_b)) {
      return ffi::Error::InvalidArgument("pair_fwd: weight slab size/alignment mismatch");
    }
    slab_b = expected_slab;
  }
  AfmEvoFwdArgs args{};
  args.z_in = z_in.typed_data();
  args.seq_mask_u8 = seq_mask_u8.typed_data();
  args.slab = slab_p;
  args.slab_bytes = slab_b;
  args.keep_pair_u8 = use_dropout ? keep_pair_u8.typed_data() : nullptr;
  args.pair_kr_f32 = use_dropout ? pair_kr_f32.typed_data() : nullptr;
  args.z_out = z_out->typed_data();
  args.tape_out = tape_p;
  args.tape_bytes = tape_b;
  args.scratch_ws = sc_p;
  args.scratch_bytes = sc_b;
  args.cublas_ws = ws_p;
  args.cublas_ws_bytes = ws_b;
  args.tap_out = tap_out ? (*tap_out)->typed_data() : nullptr;
  args.block_summary = block_summary ? (*block_summary)->typed_data() : nullptr;
  args.arch_id = aid;
  args.L = static_cast<uint32_t>(L64);
  args.N_msa = 1u;
  args.num_blocks = nb;
  args.preset = save_for_bwd ? static_cast<uint32_t>(preset) : static_cast<uint32_t>(TC2_TAPE_TIER_0_NONE);
  args.custom_save_mask = save_for_bwd ? static_cast<uint32_t>(custom_save_mask) : 0u;
  args.run_flags = static_cast<uint32_t>(run_flags);
  args.block_tap_idx = block_tap_idx;
  args.eps_tm_in = eps_tm_in;
  args.eps_tm_out = eps_tm_out;
  args.eps_ta = eps_ta;
  args.eps_pt = eps_ta;
  args.is_full_evo = 0u;
  args.save_for_bwd = save_for_bwd ? 1u : 0u;
  args.use_dropout = use_dropout ? 1u : 0u;
  args.opm_first = opm_first ? 1u : 0u;
  args.ta_layout_mode = static_cast<uint8_t>(ta_layout_mode);
  args.ta_db_atomic_mode = static_cast<uint8_t>(ta_db_atomic_mode);
  args.raw_block_payload = raw_block_payload ? 1u : 0u;
  args.include_pair_trans = include_pair_trans ? 1u : 0u;
  return to_ffi_err(afm_core_evo_fwd(to_stream_handle(stream), &args), "afm_core_evo_fwd(PAIR_ONLY)");
}

static ffi::Error PairFwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z_in, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> slab, ffi::Buffer<ffi::U8> keep_pair_u8,
    ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset,
    int32_t use_dropout, int32_t custom_save_mask, int32_t opm_first,
    int32_t ta_layout_mode, int32_t ta_db_atomic_mode,
    float eps_tm_in, float eps_tm_out, float eps_ta, int32_t block_tap_idx, int32_t run_flags,
    int32_t raw_block_payload, int32_t include_pair_trans,
    ffi::ResultBuffer<ffi::BF16> z_out,
    ffi::ResultBuffer<ffi::U8> tape_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return PairFwdCommon(
      stream, true, z_in, seq_mask_u8, slab, keep_pair_u8, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, custom_save_mask, opm_first,
      ta_layout_mode, ta_db_atomic_mode, eps_tm_in, eps_tm_out, eps_ta, block_tap_idx, run_flags,
      raw_block_payload, include_pair_trans,
      z_out, &tape_out, scratch_ws, cublas_ws, nullptr, nullptr);
}

static ffi::Error PairFwdDiagImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z_in, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> slab, ffi::Buffer<ffi::U8> keep_pair_u8,
    ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset,
    int32_t use_dropout, int32_t custom_save_mask, int32_t opm_first,
    int32_t ta_layout_mode, int32_t ta_db_atomic_mode,
    float eps_tm_in, float eps_tm_out, float eps_ta, int32_t block_tap_idx, int32_t run_flags,
    ffi::ResultBuffer<ffi::BF16> z_out,
    ffi::ResultBuffer<ffi::U8> tape_out,
    ffi::ResultBuffer<ffi::BF16> tap_out,
    ffi::ResultBuffer<ffi::F32> block_summary,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return PairFwdCommon(
      stream, true, z_in, seq_mask_u8, slab, keep_pair_u8, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, custom_save_mask, opm_first,
      ta_layout_mode, ta_db_atomic_mode, eps_tm_in, eps_tm_out, eps_ta, block_tap_idx, run_flags,
      0, 0,
      z_out, &tape_out, scratch_ws, cublas_ws, &tap_out, &block_summary);
}

static ffi::Error PairFwdNoSaveImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z_in, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> slab, ffi::Buffer<ffi::U8> keep_pair_u8,
    ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset,
    int32_t use_dropout, int32_t custom_save_mask, int32_t opm_first,
    int32_t ta_layout_mode, int32_t ta_db_atomic_mode,
    float eps_tm_in, float eps_tm_out, float eps_ta, int32_t block_tap_idx, int32_t run_flags,
    int32_t raw_block_payload, int32_t include_pair_trans,
    ffi::ResultBuffer<ffi::BF16> z_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return PairFwdCommon(
      stream, false, z_in, seq_mask_u8, slab, keep_pair_u8, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, custom_save_mask, opm_first,
      ta_layout_mode, ta_db_atomic_mode, eps_tm_in, eps_tm_out, eps_ta, block_tap_idx, run_flags,
      raw_block_payload, include_pair_trans,
      z_out, nullptr, scratch_ws, cublas_ws, nullptr, nullptr);
}

static ffi::Error PairBwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> dz_out, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> slab, ffi::Buffer<ffi::U8> tape_in,
    ffi::Buffer<ffi::U8> keep_pair_u8, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset,
    int32_t use_dropout, int32_t custom_save_mask, int32_t opm_first,
    int32_t ta_layout_mode, int32_t ta_db_atomic_mode,
    float eps_tm_in, float eps_tm_out, float eps_ta, int32_t block_tap_idx, int32_t run_flags,
    int32_t raw_block_payload, int32_t include_pair_trans,
    ffi::ResultBuffer<ffi::BF16> dz_in,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (num_blocks <= 0 || num_blocks > static_cast<int32_t>(TC2_MAX_EVOFORMER_BLOCKS)) {
    return ffi::Error::InvalidArgument("pair_bwd: num_blocks out of range");
  }
  if (dz_out.dimensions().size() != 3 || dz_out.dimensions()[0] <= 0 ||
      dz_out.dimensions()[0] > 2048 ||
      dz_out.dimensions()[0] != dz_out.dimensions()[1] || dz_out.dimensions()[2] != 128) {
    return ffi::Error::InvalidArgument("pair_bwd: dz_out must have shape [L in 1..2048, L, 128]");
  }
  const int64_t L64 = dz_out.dimensions()[0];
  const int64_t nb64 = static_cast<int64_t>(num_blocks);
  if (!check_dims(*dz_in, {L64, L64, 128}) ||
      !check_dims(seq_mask_u8, {L64}) ||
      slab.dimensions().size() != 1 ||
      tape_in.dimensions().size() != 1 ||
      scratch_ws->dimensions().size() != 1 ||
      cublas_ws->dimensions().size() != 1) {
    return ffi::Error::InvalidArgument("pair_bwd: operand/output shape mismatch");
  }
  const void* tape_p = nullptr;
  uint64_t tape_b = 0ULL;
  void* sc_p = nullptr;
  uint64_t sc_b = 0ULL;
  void* ws_p = nullptr;
  uint64_t ws_b = 0ULL;
  if (!ffi_align_const_u8_buf(tape_in, TC2_CACHE_ALIGN, 1ULL, &tape_p, &tape_b) ||
      !ffi_align_u8_buf(*scratch_ws, TC2_CACHE_ALIGN, 1ULL, &sc_p, &sc_b) ||
      !ffi_align_u8_buf(*cublas_ws, TC2_CACHE_ALIGN, TC2_CUBLAS_WS_BYTES, &ws_p, &ws_b)) {
    return ffi::Error::InvalidArgument("pair_bwd: workspace/tape buffer alignment or size violation");
  }
  if (use_dropout && (!check_dims(keep_pair_u8, {nb64, 4, L64, 128}) || !check_dims(pair_kr_f32, {1}))) {
    return ffi::Error::InvalidArgument("pair_bwd: dropout keep/kr shape mismatch");
  }
  if (preset == static_cast<int32_t>(TC2_TAPE_TIER_AUTO)) {
    return ffi::Error::InvalidArgument("pair_bwd: AUTO preset must be resolved before FFI");
  }
  if (block_tap_idx < -1 || block_tap_idx >= num_blocks) {
    return ffi::Error::InvalidArgument("pair_bwd: block_tap_idx out of range");
  }
  const uint32_t aid = static_cast<uint32_t>(arch_id);
  const uint32_t nb = static_cast<uint32_t>(num_blocks);
  if (raw_block_payload < 0 || raw_block_payload > 1 ||
      include_pair_trans < 0 || include_pair_trans > 1) {
    return ffi::Error::InvalidArgument("pair_bwd: raw_block_payload/include_pair_trans must be 0 or 1");
  }
  if (raw_block_payload != 0 && nb != 1u) {
    return ffi::Error::InvalidArgument("pair_bwd: raw_block_payload requires num_blocks == 1");
  }
  const uint64_t expected_slab =
      (raw_block_payload != 0) ? afm_core_block_weight_bytes(aid) : afm_core_weight_slab_bytes(aid, nb);
  const void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  if (raw_block_payload != 0) {
    if (expected_slab == 0ULL || static_cast<uint64_t>(slab.size_bytes()) != expected_slab) {
      return ffi::Error::InvalidArgument("pair_bwd: weight slab size mismatch");
    }
    slab_p = slab.typed_data();
    slab_b = expected_slab;
  } else {
    if (expected_slab == 0ULL ||
        !ffi_align_const_slab_buf(slab, TC2_CACHE_ALIGN, expected_slab, &slab_p, &slab_b)) {
      return ffi::Error::InvalidArgument("pair_bwd: weight slab size/alignment mismatch");
    }
    slab_b = expected_slab;
  }
  AfmEvoBwdArgs args{};
  args.dz_out = dz_out.typed_data();
  args.seq_mask_u8 = seq_mask_u8.typed_data();
  args.slab = slab_p;
  args.slab_bytes = slab_b;
  args.tape_in = tape_p;
  args.tape_bytes = tape_b;
  args.keep_pair_u8 = use_dropout ? keep_pair_u8.typed_data() : nullptr;
  args.pair_kr_f32 = use_dropout ? pair_kr_f32.typed_data() : nullptr;
  args.dz_in = dz_in->typed_data();
  args.scratch_ws = sc_p;
  args.scratch_bytes = sc_b;
  args.cublas_ws = ws_p;
  args.cublas_ws_bytes = ws_b;
  args.arch_id = aid;
  args.L = static_cast<uint32_t>(L64);
  args.N_msa = 1u;
  args.num_blocks = nb;
  args.preset = static_cast<uint32_t>(preset);
  args.custom_save_mask = static_cast<uint32_t>(custom_save_mask);
  args.run_flags = static_cast<uint32_t>(run_flags);
  args.block_tap_idx = block_tap_idx;
  args.eps_tm_in = eps_tm_in;
  args.eps_tm_out = eps_tm_out;
  args.eps_ta = eps_ta;
  args.eps_pt = eps_ta;
  args.is_full_evo = 0u;
  args.use_dropout = use_dropout ? 1u : 0u;
  args.opm_first = opm_first ? 1u : 0u;
  args.ta_layout_mode = static_cast<uint8_t>(ta_layout_mode);
  args.ta_db_atomic_mode = static_cast<uint8_t>(ta_db_atomic_mode);
  args.raw_block_payload = raw_block_payload ? 1u : 0u;
  args.include_pair_trans = include_pair_trans ? 1u : 0u;
  return to_ffi_err(afm_core_evo_bwd(to_stream_handle(stream), &args), "afm_core_evo_bwd(PAIR_ONLY)");
}

static ffi::Error PackFullSlabImpl(
    cudaStream_t stream,
    // TriMul outgoing (12)
    ffi::Buffer<ffi::BF16> to_wp, ffi::Buffer<ffi::BF16> to_bp,
    ffi::Buffer<ffi::BF16> to_wg, ffi::Buffer<ffi::BF16> to_bg,
    ffi::Buffer<ffi::BF16> to_wo, ffi::Buffer<ffi::BF16> to_bo,
    ffi::Buffer<ffi::BF16> to_wgo, ffi::Buffer<ffi::BF16> to_bgo,
    ffi::Buffer<ffi::F32> to_gi, ffi::Buffer<ffi::F32> to_bi,
    ffi::Buffer<ffi::F32> to_go, ffi::Buffer<ffi::F32> to_bo_ln,
    // TriMul incoming (12)
    ffi::Buffer<ffi::BF16> ti_wp, ffi::Buffer<ffi::BF16> ti_bp,
    ffi::Buffer<ffi::BF16> ti_wg, ffi::Buffer<ffi::BF16> ti_bg,
    ffi::Buffer<ffi::BF16> ti_wo, ffi::Buffer<ffi::BF16> ti_bo,
    ffi::Buffer<ffi::BF16> ti_wgo, ffi::Buffer<ffi::BF16> ti_bgo,
    ffi::Buffer<ffi::F32> ti_gi, ffi::Buffer<ffi::F32> ti_bi,
    ffi::Buffer<ffi::F32> ti_go, ffi::Buffer<ffi::F32> ti_bo_ln,
    // TriAttn starting (10)
    ffi::Buffer<ffi::BF16> ts_wq, ffi::Buffer<ffi::BF16> ts_wk,
    ffi::Buffer<ffi::BF16> ts_wv, ffi::Buffer<ffi::BF16> ts_wg,
    ffi::Buffer<ffi::BF16> ts_wb, ffi::Buffer<ffi::BF16> ts_gb,
    ffi::Buffer<ffi::BF16> ts_wo, ffi::Buffer<ffi::BF16> ts_bo,
    ffi::Buffer<ffi::F32> ts_gamma, ffi::Buffer<ffi::F32> ts_beta,
    // TriAttn ending (10)
    ffi::Buffer<ffi::BF16> te_wq, ffi::Buffer<ffi::BF16> te_wk,
    ffi::Buffer<ffi::BF16> te_wv, ffi::Buffer<ffi::BF16> te_wg,
    ffi::Buffer<ffi::BF16> te_wb, ffi::Buffer<ffi::BF16> te_gb,
    ffi::Buffer<ffi::BF16> te_wo, ffi::Buffer<ffi::BF16> te_bo,
    ffi::Buffer<ffi::F32> te_gamma, ffi::Buffer<ffi::F32> te_beta,
    // OPM (8)
    ffi::Buffer<ffi::F32> opm_ln_s, ffi::Buffer<ffi::F32> opm_ln_o,
    ffi::Buffer<ffi::BF16> opm_lw, ffi::Buffer<ffi::BF16> opm_rw,
    ffi::Buffer<ffi::F32> opm_lb, ffi::Buffer<ffi::F32> opm_rb,
    ffi::Buffer<ffi::BF16> opm_ow, ffi::Buffer<ffi::F32> opm_ob,
    // MSA row (9)
    ffi::Buffer<ffi::F32> mr_ln_ms, ffi::Buffer<ffi::F32> mr_ln_mo,
    ffi::Buffer<ffi::F32> mr_ln_zs, ffi::Buffer<ffi::F32> mr_ln_zo,
    ffi::Buffer<ffi::BF16> mr_qkvg, ffi::Buffer<ffi::BF16> mr_feat2d,
    ffi::Buffer<ffi::F32> mr_gb, ffi::Buffer<ffi::BF16> mr_wo, ffi::Buffer<ffi::F32> mr_bo,
    // MSA col (6)
    ffi::Buffer<ffi::F32> mc_ln_ms, ffi::Buffer<ffi::F32> mc_ln_mo,
    ffi::Buffer<ffi::BF16> mc_qkvg, ffi::Buffer<ffi::F32> mc_gb,
    ffi::Buffer<ffi::BF16> mc_wo, ffi::Buffer<ffi::F32> mc_bo,
    // MSA trans (6)
    ffi::Buffer<ffi::F32> mt_ln_s, ffi::Buffer<ffi::F32> mt_ln_o,
    ffi::Buffer<ffi::BF16> mt_w1, ffi::Buffer<ffi::F32> mt_b1,
    ffi::Buffer<ffi::BF16> mt_w2, ffi::Buffer<ffi::F32> mt_b2,
    // Pair trans (6)
    ffi::Buffer<ffi::F32> pt_ln_s, ffi::Buffer<ffi::F32> pt_ln_o,
    ffi::Buffer<ffi::BF16> pt_w1, ffi::Buffer<ffi::F32> pt_b1,
    ffi::Buffer<ffi::BF16> pt_w2, ffi::Buffer<ffi::F32> pt_b2,
    int32_t arch_id, int32_t num_blocks, int32_t fp_lo, int32_t fp_hi,
    ffi::ResultBuffer<ffi::U8> out_slab) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (num_blocks <= 0 || num_blocks > static_cast<int32_t>(TC2_MAX_EVOFORMER_BLOCKS)) {
    return ffi::Error::InvalidArgument("pack_full_slab: num_blocks out of range");
  }
  const int64_t nb64 = static_cast<int64_t>(num_blocks);
  const auto check_tm = [nb64](const auto& wp, const auto& bp, const auto& wg, const auto& bg,
                               const auto& wo, const auto& bo, const auto& wgo, const auto& bgo,
                               const auto& gi, const auto& bi, const auto& go, const auto& bo_ln) {
    return check_dims(wp, {nb64, 256, 128}) && check_dims(bp, {nb64, 256}) &&
           check_dims(wg, {nb64, 256, 128}) && check_dims(bg, {nb64, 256}) &&
           check_dims(wo, {nb64, 128, 128}) && check_dims(bo, {nb64, 128}) &&
           check_dims(wgo, {nb64, 128, 128}) && check_dims(bgo, {nb64, 128}) &&
           check_dims(gi, {nb64, 128}) && check_dims(bi, {nb64, 128}) &&
           check_dims(go, {nb64, 128}) && check_dims(bo_ln, {nb64, 128});
  };
  const auto check_ta = [nb64](const auto& wq, const auto& wk, const auto& wv, const auto& wg,
                               const auto& wb, const auto& gb, const auto& wo, const auto& bo,
                               const auto& gamma, const auto& beta) {
    return check_dims(wq, {nb64, 128, 128}) && check_dims(wk, {nb64, 128, 128}) &&
           check_dims(wv, {nb64, 128, 128}) && check_dims(wg, {nb64, 128, 128}) &&
           check_dims(wb, {nb64, 4, 128}) && check_dims(gb, {nb64, 128}) &&
           check_dims(wo, {nb64, 128, 128}) && check_dims(bo, {nb64, 128}) &&
           check_dims(gamma, {nb64, 128}) && check_dims(beta, {nb64, 128});
  };
  if (!check_tm(to_wp, to_bp, to_wg, to_bg, to_wo, to_bo, to_wgo, to_bgo, to_gi, to_bi, to_go, to_bo_ln) ||
      !check_tm(ti_wp, ti_bp, ti_wg, ti_bg, ti_wo, ti_bo, ti_wgo, ti_bgo, ti_gi, ti_bi, ti_go, ti_bo_ln) ||
      !check_ta(ts_wq, ts_wk, ts_wv, ts_wg, ts_wb, ts_gb, ts_wo, ts_bo, ts_gamma, ts_beta) ||
      !check_ta(te_wq, te_wk, te_wv, te_wg, te_wb, te_gb, te_wo, te_bo, te_gamma, te_beta) ||
      !check_dims(opm_ln_s, {nb64, 256}) || !check_dims(opm_ln_o, {nb64, 256}) ||
      !check_dims(opm_lw, {nb64, 256, 32}) || !check_dims(opm_rw, {nb64, 256, 32}) ||
      !check_dims(opm_lb, {nb64, 32}) || !check_dims(opm_rb, {nb64, 32}) ||
      !check_dims(opm_ow, {nb64, 32, 32, 128}) || !check_dims(opm_ob, {nb64, 128}) ||
      !check_dims(mr_ln_ms, {nb64, 256}) || !check_dims(mr_ln_mo, {nb64, 256}) ||
      !check_dims(mr_ln_zs, {nb64, 128}) || !check_dims(mr_ln_zo, {nb64, 128}) ||
      !check_dims(mr_qkvg, {nb64, 4, 256, 256}) || !check_dims(mr_feat2d, {nb64, 128, 8}) ||
      !check_dims(mr_gb, {nb64, 256}) || !check_dims(mr_wo, {nb64, 256, 256}) || !check_dims(mr_bo, {nb64, 256}) ||
      !check_dims(mc_ln_ms, {nb64, 256}) || !check_dims(mc_ln_mo, {nb64, 256}) ||
      !check_dims(mc_qkvg, {nb64, 4, 256, 256}) || !check_dims(mc_gb, {nb64, 256}) ||
      !check_dims(mc_wo, {nb64, 256, 256}) || !check_dims(mc_bo, {nb64, 256}) ||
      !check_dims(mt_ln_s, {nb64, 256}) || !check_dims(mt_ln_o, {nb64, 256}) ||
      !check_dims(mt_w1, {nb64, 256, 1024}) || !check_dims(mt_b1, {nb64, 1024}) ||
      !check_dims(mt_w2, {nb64, 1024, 256}) || !check_dims(mt_b2, {nb64, 256}) ||
      !check_dims(pt_ln_s, {nb64, 128}) || !check_dims(pt_ln_o, {nb64, 128}) ||
      !check_dims(pt_w1, {nb64, 128, 512}) || !check_dims(pt_b1, {nb64, 512}) ||
      !check_dims(pt_w2, {nb64, 512, 128}) || !check_dims(pt_b2, {nb64, 128})) {
    return ffi::Error::InvalidArgument("pack_full_slab: stacked weight buffer shape mismatch");
  }
  const uint32_t aid = static_cast<uint32_t>(arch_id);
  const uint32_t nb = static_cast<uint32_t>(num_blocks);
  const uint64_t need = afm_core_weight_slab_bytes(aid, nb);
  void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  if (out_slab->dimensions().size() != 1 ||
      !ffi_align_slab_buf(*out_slab, TC2_CACHE_ALIGN, need, &slab_p, &slab_b)) {
    return ffi::Error::InvalidArgument("pack_full_slab: out_slab size/alignment mismatch");
  }
  AfmEvoSlabPackArgs args{};
  args.tm_out = {
      to_wp.typed_data(), to_bp.typed_data(), to_wg.typed_data(), to_bg.typed_data(),
      to_wo.typed_data(), to_bo.typed_data(), to_wgo.typed_data(), to_bgo.typed_data(),
      to_gi.typed_data(), to_bi.typed_data(), to_go.typed_data(), to_bo_ln.typed_data()};
  args.tm_in = {
      ti_wp.typed_data(), ti_bp.typed_data(), ti_wg.typed_data(), ti_bg.typed_data(),
      ti_wo.typed_data(), ti_bo.typed_data(), ti_wgo.typed_data(), ti_bgo.typed_data(),
      ti_gi.typed_data(), ti_bi.typed_data(), ti_go.typed_data(), ti_bo_ln.typed_data()};
  args.ta_start = {
      ts_wq.typed_data(), ts_wk.typed_data(), ts_wv.typed_data(), ts_wg.typed_data(),
      ts_wb.typed_data(), ts_gb.typed_data(), ts_wo.typed_data(), ts_bo.typed_data(),
      ts_gamma.typed_data(), ts_beta.typed_data()};
  args.ta_end = {
      te_wq.typed_data(), te_wk.typed_data(), te_wv.typed_data(), te_wg.typed_data(),
      te_wb.typed_data(), te_gb.typed_data(), te_wo.typed_data(), te_bo.typed_data(),
      te_gamma.typed_data(), te_beta.typed_data()};
  args.opm_ln_s = opm_ln_s.typed_data();
  args.opm_ln_o = opm_ln_o.typed_data();
  args.opm_lw = opm_lw.typed_data();
  args.opm_rw = opm_rw.typed_data();
  args.opm_lb = opm_lb.typed_data();
  args.opm_rb = opm_rb.typed_data();
  args.opm_ow = opm_ow.typed_data();
  args.opm_ob = opm_ob.typed_data();
  args.mr_ln_ms = mr_ln_ms.typed_data();
  args.mr_ln_mo = mr_ln_mo.typed_data();
  args.mr_ln_zs = mr_ln_zs.typed_data();
  args.mr_ln_zo = mr_ln_zo.typed_data();
  args.mr_qkvg = mr_qkvg.typed_data();
  args.mr_feat2d = mr_feat2d.typed_data();
  args.mr_gb = mr_gb.typed_data();
  args.mr_wo = mr_wo.typed_data();
  args.mr_bo = mr_bo.typed_data();
  args.mc_ln_ms = mc_ln_ms.typed_data();
  args.mc_ln_mo = mc_ln_mo.typed_data();
  args.mc_qkvg = mc_qkvg.typed_data();
  args.mc_gb = mc_gb.typed_data();
  args.mc_wo = mc_wo.typed_data();
  args.mc_bo = mc_bo.typed_data();
  args.mt_ln_s = mt_ln_s.typed_data();
  args.mt_ln_o = mt_ln_o.typed_data();
  args.mt_w1 = mt_w1.typed_data();
  args.mt_b1 = mt_b1.typed_data();
  args.mt_w2 = mt_w2.typed_data();
  args.mt_b2 = mt_b2.typed_data();
  args.pt_ln_s = pt_ln_s.typed_data();
  args.pt_ln_o = pt_ln_o.typed_data();
  args.pt_w1 = pt_w1.typed_data();
  args.pt_b1 = pt_b1.typed_data();
  args.pt_w2 = pt_w2.typed_data();
  args.pt_b2 = pt_b2.typed_data();
  args.out_slab = slab_p;
  args.out_slab_bytes = need;
  args.arch_id = aid;
  args.num_blocks = nb;
  args.fp_lo = static_cast<uint32_t>(fp_lo);
  args.fp_hi = static_cast<uint32_t>(fp_hi);
  return to_ffi_err(
      afm_core_pack_evo_slab(to_stream_handle(stream), &args, 1u),
      "afm_core_pack_evo_slab(FULL_EVO)");
}

inline uint64_t pack_epoch_u64(int32_t lo, int32_t hi) noexcept {
  return (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(lo));
}

static ffi::Error EvoFwdCommon(
    cudaStream_t stream,
    bool save_for_bwd,
    ffi::Buffer<ffi::BF16> m_in,
    ffi::Buffer<ffi::BF16> z_in,
    ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> msa_mask_u8,
    ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_msa_u8,
    ffi::Buffer<ffi::U8> keep_pair_u8,
    ffi::Buffer<ffi::F32> msa_kr_f32,
    ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset,
    int32_t use_dropout, int32_t custom_save_mask,
    int32_t graded_full_blocks, int32_t graded_high_preset, int32_t high_save_mask,
    int32_t opm_first,
    int32_t ta_layout_mode, int32_t ta_db_atomic_mode,
    float eps_tm_in, float eps_tm_out, float eps_ta,
    float eps_pt, float eps_msa, int32_t block_tap_idx, int32_t slab_is_full_evo, int32_t run_flags,
    ffi::ResultBuffer<ffi::BF16> m_out,
    ffi::ResultBuffer<ffi::BF16> z_out,
    ffi::ResultBuffer<ffi::U8>* tape_out,
    ffi::ResultBuffer<ffi::U64>* ext_token_out,
    int32_t ext_slot,
    uint64_t ext_epoch,
    uint64_t mxfp8_epoch,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (num_blocks <= 0 || num_blocks > static_cast<int32_t>(TC2_MAX_EVOFORMER_BLOCKS)) {
    return ffi::Error::InvalidArgument("evo_fwd: num_blocks out of range");
  }
  if (z_in.dimensions().size() != 3 || z_in.dimensions()[0] <= 0 ||
      z_in.dimensions()[0] > 2048 ||
      z_in.dimensions()[0] != z_in.dimensions()[1] || z_in.dimensions()[2] != 128) {
    return ffi::Error::InvalidArgument("evo_fwd: z_in must have shape [L in 1..2048, L, 128]");
  }
  const int64_t L64 = z_in.dimensions()[0];
  const bool allow_deep_t0 =
      (!save_for_bwd) && (preset == static_cast<int32_t>(TC2_TAPE_TIER_0_NONE)) && !use_dropout;
  const int64_t max_s = allow_deep_t0 ? 512 : 8;
  if (m_in.dimensions().size() != 3 || m_in.dimensions()[0] < 1 || m_in.dimensions()[0] > max_s ||
      m_in.dimensions()[1] != L64 || m_in.dimensions()[2] != 256) {
    return ffi::Error::InvalidArgument(
        allow_deep_t0
            ? "evo_fwd: m_in must have shape [N_msa in 1..512, L, 256] for T0 forward-only"
            : "evo_fwd: m_in must have shape [N_msa in 1..8, L, 256]");
  }
  const int64_t S64 = m_in.dimensions()[0];
  const int64_t nb64 = static_cast<int64_t>(num_blocks);
  if (!check_dims(*m_out, {S64, L64, 256}) ||
      !check_dims(*z_out, {L64, L64, 128}) ||
      !check_dims(seq_mask_u8, {L64}) ||
      !check_dims(msa_mask_u8, {S64, L64}) ||
      slab.dimensions().size() != 1 ||
      scratch_ws->dimensions().size() != 1 ||
      cublas_ws->dimensions().size() != 1 ||
      (tape_out && (*tape_out)->dimensions().size() != 1) ||
      (ext_token_out && (!check_dims(**ext_token_out, {1}) || !ffi_buf_span_ok(**ext_token_out, 8)))) {
    return ffi::Error::InvalidArgument("evo_fwd: operand/output shape mismatch");
  }
  if (tape_out && ext_token_out) {
    return ffi::Error::InvalidArgument("evo_fwd: cannot specify both JAX tape and external tape token");
  }
  if (ext_token_out && (ext_slot < 0 || static_cast<uint32_t>(ext_slot) >= AFM_EXT_TAPE_MAX_SLOTS)) {
    return ffi::Error::InvalidArgument("evo_fwd: ext_slot out of range");
  }
  if (use_dropout &&
      (!check_dims(keep_msa_u8, {nb64, L64, 256}) ||
       !check_dims(keep_pair_u8, {nb64, 4, L64, 128}) ||
       !check_dims(msa_kr_f32, {1}) ||
       !check_dims(pair_kr_f32, {1}))) {
    return ffi::Error::InvalidArgument("evo_fwd: dropout keep/kr shape mismatch");
  }
  if (save_for_bwd && preset == static_cast<int32_t>(TC2_TAPE_TIER_0_NONE)) {
    return ffi::Error::InvalidArgument("evo_fwd: save_for_bwd cannot use TIER_0_NONE");
  }
  if (save_for_bwd && preset == static_cast<int32_t>(TC2_TAPE_TIER_AUTO)) {
    return ffi::Error::InvalidArgument("evo_fwd: AUTO preset must be resolved before FFI");
  }
  if (graded_full_blocks < 0 || graded_full_blocks > num_blocks ||
      graded_high_preset < 0 || high_save_mask < 0) {
    return ffi::Error::InvalidArgument("evo_fwd: invalid graded plan parameters");
  }
  if (block_tap_idx < -1 || block_tap_idx >= num_blocks) {
    return ffi::Error::InvalidArgument("evo_fwd: block_tap_idx out of range");
  }
  const uint32_t L = static_cast<uint32_t>(L64);
  const uint32_t S = static_cast<uint32_t>(S64);
  const uint32_t aid = static_cast<uint32_t>(arch_id);
  const uint32_t nb = static_cast<uint32_t>(num_blocks);
  const uint64_t need_slab = afm_core_weight_slab_bytes(aid, nb);
  const void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  if (!ffi_align_const_slab_buf(slab, TC2_CACHE_ALIGN, need_slab, &slab_p, &slab_b)) {
    return ffi::Error::InvalidArgument("evo_fwd: weight slab size/alignment mismatch");
  }
  if (auto herr = check_full_evo_slab_meta(
          stream, slab_p, need_slab, need_slab, slab_is_full_evo);
      herr.failure()) {
    return herr;
  }
  uint64_t t_elems = 0, m_rows = 0, z_bytes = 0, m_bytes = 0;
  if (!ffi_checked_mul_u64(L, L, &t_elems) ||
      !ffi_checked_mul_u64(S, L, &m_rows) ||
      !ffi_checked_mul_u64(t_elems, 128ULL * 2ULL, &z_bytes) ||
      !ffi_checked_mul_u64(m_rows, 256ULL * 2ULL, &m_bytes)) {
    return ffi::Error::InvalidArgument("evo_fwd: byte size overflow");
  }
  if (!ffi_ptr_aligned(m_in.typed_data(), 16ULL) || !ffi_ptr_aligned(z_in.typed_data(), 16ULL) ||
      !ffi_ptr_aligned((*m_out).typed_data(), 16ULL) || !ffi_ptr_aligned((*z_out).typed_data(), 16ULL)) {
    return ffi::Error::InvalidArgument("evo_fwd: buffer alignment violation");
  }
  void* tape_p = nullptr;
  uint64_t tape_b = 0ULL;
  void* sc_p = nullptr;
  uint64_t sc_b = 0ULL;
  void* ws_p = nullptr;
  uint64_t ws_b = 0ULL;
  if (!ffi_align_u8_buf(*scratch_ws, TC2_CACHE_ALIGN, 1ULL, &sc_p, &sc_b) ||
      !ffi_align_u8_buf(*cublas_ws, TC2_CACHE_ALIGN, TC2_CUBLAS_WS_BYTES, &ws_p, &ws_b) ||
      (tape_out && !ffi_align_u8_buf(**tape_out, TC2_CACHE_ALIGN, 1ULL, &tape_p, &tape_b))) {
    return ffi::Error::InvalidArgument("evo_fwd: workspace/tape buffer alignment or size violation");
  }
  void* raw_tape_p = tape_out ? (*tape_out)->typed_data() : nullptr;
  const uint64_t raw_tape_b = tape_out ? static_cast<uint64_t>((*tape_out)->size_bytes()) : 0ULL;
  const bool disjoint = check_disjoint_ranges(
      {
          {(*m_out).typed_data(), m_bytes},
          {(*z_out).typed_data(), z_bytes},
          {raw_tape_p, raw_tape_b},
          {ext_token_out ? (*ext_token_out)->typed_data() : nullptr, ext_token_out ? sizeof(uint64_t) : 0ULL},
          {scratch_ws->typed_data(), static_cast<uint64_t>(scratch_ws->size_bytes())},
          {cublas_ws->typed_data(), static_cast<uint64_t>(cublas_ws->size_bytes())},
      },
      {
          {m_in.typed_data(), m_bytes},
          {z_in.typed_data(), z_bytes},
          {seq_mask_u8.typed_data(), static_cast<uint64_t>(seq_mask_u8.size_bytes())},
          {msa_mask_u8.typed_data(), static_cast<uint64_t>(msa_mask_u8.size_bytes())},
          {slab.typed_data(), static_cast<uint64_t>(slab.size_bytes())},
          {use_dropout ? keep_msa_u8.typed_data() : nullptr, use_dropout ? static_cast<uint64_t>(keep_msa_u8.size_bytes()) : 0ULL},
          {use_dropout ? keep_pair_u8.typed_data() : nullptr, use_dropout ? static_cast<uint64_t>(keep_pair_u8.size_bytes()) : 0ULL},
          {use_dropout ? msa_kr_f32.typed_data() : nullptr, use_dropout ? static_cast<uint64_t>(msa_kr_f32.size_bytes()) : 0ULL},
          {use_dropout ? pair_kr_f32.typed_data() : nullptr, use_dropout ? static_cast<uint64_t>(pair_kr_f32.size_bytes()) : 0ULL},
      });
  if (!disjoint) {
    return ffi::Error::InvalidArgument("evo_fwd: overlapping live buffer ranges");
  }
  AfmEvoFwdArgs args{};
  args.m_in = m_in.typed_data();
  args.z_in = z_in.typed_data();
  args.seq_mask_u8 = seq_mask_u8.typed_data();
  args.msa_mask_u8 = msa_mask_u8.typed_data();
  args.slab = slab_p;
  args.slab_bytes = need_slab;
  args.keep_msa_u8 = use_dropout ? keep_msa_u8.typed_data() : nullptr;
  args.keep_pair_u8 = use_dropout ? keep_pair_u8.typed_data() : nullptr;
  args.msa_kr_f32 = use_dropout ? msa_kr_f32.typed_data() : nullptr;
  args.pair_kr_f32 = use_dropout ? pair_kr_f32.typed_data() : nullptr;
  args.m_out = (*m_out).typed_data();
  args.z_out = (*z_out).typed_data();
  args.tape_out = tape_p;
  args.tape_bytes = tape_b;
  args.scratch_ws = sc_p;
  args.scratch_bytes = sc_b;
  args.cublas_ws = ws_p;
  args.cublas_ws_bytes = ws_b;
  args.arch_id = aid;
  args.L = L;
  args.N_msa = S;
  args.num_blocks = nb;
  args.preset = save_for_bwd ? static_cast<uint32_t>(preset) : static_cast<uint32_t>(TC2_TAPE_TIER_0_NONE);
  args.custom_save_mask = save_for_bwd ? static_cast<uint32_t>(custom_save_mask) : 0u;
  args.graded_full_blocks = save_for_bwd ? static_cast<uint32_t>(graded_full_blocks) : 0u;
  args.graded_high_preset = save_for_bwd ? static_cast<uint32_t>(graded_high_preset) : 0u;
  args.high_save_mask = save_for_bwd ? static_cast<uint32_t>(high_save_mask) : 0u;
  args.run_flags = static_cast<uint32_t>(run_flags);
  args.block_tap_idx = block_tap_idx;
  args.eps_tm_in = eps_tm_in;
  args.eps_tm_out = eps_tm_out;
  args.eps_ta = eps_ta;
  args.eps_pt = eps_pt;
  args.eps_msa = eps_msa;
  args.is_full_evo = 1u;
  args.save_for_bwd = save_for_bwd ? 1u : 0u;
  args.use_dropout = use_dropout ? 1u : 0u;
  args.opm_first = opm_first ? 1u : 0u;
  args.ta_layout_mode = static_cast<uint8_t>(ta_layout_mode);
  args.ta_db_atomic_mode = static_cast<uint8_t>(ta_db_atomic_mode);
  args.mxfp8_slab_epoch = mxfp8_epoch;
  if (ext_token_out) {
    return to_ffi_err(
        afm_core_evo_fwd_ext(
            to_stream_handle(stream), &args, ext_slot, ext_epoch, (*ext_token_out)->typed_data()),
        "afm_core_evo_fwd_ext(FULL_EVO)");
  }
  return to_ffi_err(afm_core_evo_fwd(to_stream_handle(stream), &args), "afm_core_evo_fwd(FULL_EVO)");
}

static ffi::Error EvoFwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> m_in, ffi::Buffer<ffi::BF16> z_in,
    ffi::Buffer<ffi::U8> seq_mask_u8, ffi::Buffer<ffi::U8> msa_mask_u8, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_msa_u8, ffi::Buffer<ffi::U8> keep_pair_u8,
    ffi::Buffer<ffi::F32> msa_kr_f32, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset,
    int32_t use_dropout, int32_t custom_save_mask,
    int32_t graded_full_blocks, int32_t graded_high_preset, int32_t high_save_mask,
    int32_t opm_first,
    int32_t ta_layout_mode, int32_t ta_db_atomic_mode,
    float eps_tm_in, float eps_tm_out, float eps_ta,
    float eps_pt, float eps_msa, int32_t block_tap_idx, int32_t slab_is_full_evo, int32_t run_flags,
    int32_t mxfp8_epoch_lo, int32_t mxfp8_epoch_hi,
    ffi::ResultBuffer<ffi::BF16> m_out, ffi::ResultBuffer<ffi::BF16> z_out,
    ffi::ResultBuffer<ffi::U8> tape_out, ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return EvoFwdCommon(
      stream, true, m_in, z_in, seq_mask_u8, msa_mask_u8, slab,
      keep_msa_u8, keep_pair_u8, msa_kr_f32, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, custom_save_mask,
      graded_full_blocks, graded_high_preset, high_save_mask, opm_first,
      ta_layout_mode, ta_db_atomic_mode, eps_tm_in, eps_tm_out, eps_ta, eps_pt, eps_msa, block_tap_idx,
      slab_is_full_evo, run_flags, m_out, z_out, &tape_out, nullptr, 0, 0ULL,
      pack_epoch_u64(mxfp8_epoch_lo, mxfp8_epoch_hi), scratch_ws, cublas_ws);
}

static ffi::Error EvoFwdExtImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> m_in, ffi::Buffer<ffi::BF16> z_in,
    ffi::Buffer<ffi::U8> seq_mask_u8, ffi::Buffer<ffi::U8> msa_mask_u8, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_msa_u8, ffi::Buffer<ffi::U8> keep_pair_u8,
    ffi::Buffer<ffi::F32> msa_kr_f32, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset,
    int32_t use_dropout, int32_t custom_save_mask,
    int32_t graded_full_blocks, int32_t graded_high_preset, int32_t high_save_mask,
    int32_t opm_first,
    int32_t ta_layout_mode, int32_t ta_db_atomic_mode,
    float eps_tm_in, float eps_tm_out, float eps_ta,
    float eps_pt, float eps_msa, int32_t block_tap_idx, int32_t slab_is_full_evo, int32_t run_flags,
    int32_t mxfp8_epoch_lo, int32_t mxfp8_epoch_hi,
    int32_t ext_slot, int32_t ext_epoch_lo, int32_t ext_epoch_hi,
    ffi::ResultBuffer<ffi::BF16> m_out, ffi::ResultBuffer<ffi::BF16> z_out,
    ffi::ResultBuffer<ffi::U64> token_out, ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return EvoFwdCommon(
      stream, true, m_in, z_in, seq_mask_u8, msa_mask_u8, slab,
      keep_msa_u8, keep_pair_u8, msa_kr_f32, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, custom_save_mask,
      graded_full_blocks, graded_high_preset, high_save_mask, opm_first,
      ta_layout_mode, ta_db_atomic_mode, eps_tm_in, eps_tm_out, eps_ta, eps_pt, eps_msa, block_tap_idx,
      slab_is_full_evo, run_flags, m_out, z_out, nullptr, &token_out, ext_slot,
      pack_epoch_u64(ext_epoch_lo, ext_epoch_hi),
      pack_epoch_u64(mxfp8_epoch_lo, mxfp8_epoch_hi), scratch_ws, cublas_ws);
}

static ffi::Error EvoFwdNoSaveImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> m_in, ffi::Buffer<ffi::BF16> z_in,
    ffi::Buffer<ffi::U8> seq_mask_u8, ffi::Buffer<ffi::U8> msa_mask_u8, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_msa_u8, ffi::Buffer<ffi::U8> keep_pair_u8,
    ffi::Buffer<ffi::F32> msa_kr_f32, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset,
    int32_t use_dropout, int32_t custom_save_mask,
    int32_t graded_full_blocks, int32_t graded_high_preset, int32_t high_save_mask,
    int32_t opm_first,
    int32_t ta_layout_mode, int32_t ta_db_atomic_mode,
    float eps_tm_in, float eps_tm_out, float eps_ta,
    float eps_pt, float eps_msa, int32_t block_tap_idx, int32_t slab_is_full_evo, int32_t run_flags,
    int32_t mxfp8_epoch_lo, int32_t mxfp8_epoch_hi,
    ffi::ResultBuffer<ffi::BF16> m_out, ffi::ResultBuffer<ffi::BF16> z_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return EvoFwdCommon(
      stream, false, m_in, z_in, seq_mask_u8, msa_mask_u8, slab,
      keep_msa_u8, keep_pair_u8, msa_kr_f32, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, custom_save_mask,
      graded_full_blocks, graded_high_preset, high_save_mask, opm_first,
      ta_layout_mode, ta_db_atomic_mode, eps_tm_in, eps_tm_out, eps_ta, eps_pt, eps_msa, block_tap_idx,
      slab_is_full_evo, run_flags, m_out, z_out, nullptr, nullptr, 0, 0ULL,
      pack_epoch_u64(mxfp8_epoch_lo, mxfp8_epoch_hi), scratch_ws, cublas_ws);
}

static ffi::Error WarmupBlasImpl(
    cudaStream_t stream,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  void* ws_p = nullptr;
  uint64_t ws_b = 0ULL;
  if (!ffi_align_u8_buf(*cublas_ws, TC2_CACHE_ALIGN, TC2_CUBLAS_WS_BYTES, &ws_p, &ws_b)) {
    return ffi::Error::InvalidArgument("warmup_blas: cublas_ws must be >= 32 MiB (256B-aligned span)");
  }
  return to_ffi_err(
      afm_core_warmup_blas(to_stream_handle(stream), ws_p, ws_b),
      "afm_core_warmup_blas");
}

static ffi::Error EvoBwdCommon(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> dm_out, ffi::Buffer<ffi::BF16> dz_out,
    ffi::Buffer<ffi::U8> seq_mask_u8, ffi::Buffer<ffi::U8> msa_mask_u8,
    ffi::Buffer<ffi::U8> slab,
    const ffi::Buffer<ffi::U8>* tape_in,
    const ffi::Buffer<ffi::U64>* ext_token_in,
    int32_t ext_slot,
    uint64_t ext_epoch,
    uint64_t mxfp8_epoch,
    ffi::Buffer<ffi::U8> keep_msa_u8, ffi::Buffer<ffi::U8> keep_pair_u8,
    ffi::Buffer<ffi::F32> msa_kr_f32, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset,
    int32_t use_dropout, int32_t custom_save_mask,
    int32_t graded_full_blocks, int32_t graded_high_preset, int32_t high_save_mask,
    int32_t opm_first,
    int32_t ta_layout_mode, int32_t ta_db_atomic_mode,
    float eps_tm_in, float eps_tm_out, float eps_ta,
    float eps_pt, float eps_msa, int32_t block_tap_idx, int32_t slab_is_full_evo, int32_t run_flags,
    ffi::ResultBuffer<ffi::BF16> dm_in, ffi::ResultBuffer<ffi::BF16> dz_in,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (num_blocks <= 0 || num_blocks > static_cast<int32_t>(TC2_MAX_EVOFORMER_BLOCKS)) {
    return ffi::Error::InvalidArgument("evo_bwd: num_blocks out of range");
  }
  if (dz_out.dimensions().size() != 3 || dz_out.dimensions()[0] <= 0 ||
      dz_out.dimensions()[0] > 2048 ||
      dz_out.dimensions()[0] != dz_out.dimensions()[1] || dz_out.dimensions()[2] != 128) {
    return ffi::Error::InvalidArgument("evo_bwd: dz_out must have shape [L in 1..2048, L, 128]");
  }
  const int64_t L64 = dz_out.dimensions()[0];
  if (dm_out.dimensions().size() != 3 || dm_out.dimensions()[0] < 1 || dm_out.dimensions()[0] > 8 ||
      dm_out.dimensions()[1] != L64 || dm_out.dimensions()[2] != 256) {
    return ffi::Error::InvalidArgument("evo_bwd: dm_out must have shape [N_msa in 1..8, L, 256]");
  }
  const int64_t S64 = dm_out.dimensions()[0];
  const int64_t nb64 = static_cast<int64_t>(num_blocks);
  if (!check_dims(*dm_in, {S64, L64, 256}) ||
      !check_dims(*dz_in, {L64, L64, 128}) ||
      !check_dims(seq_mask_u8, {L64}) ||
      !check_dims(msa_mask_u8, {S64, L64}) ||
      slab.dimensions().size() != 1 ||
      (tape_in && tape_in->dimensions().size() != 1) ||
      (ext_token_in && (!check_dims(*ext_token_in, {1}) || !ffi_buf_span_ok(*ext_token_in, 8))) ||
      (!tape_in && !ext_token_in) ||
      (tape_in && ext_token_in) ||
      scratch_ws->dimensions().size() != 1 ||
      cublas_ws->dimensions().size() != 1) {
    return ffi::Error::InvalidArgument("evo_bwd: operand/output shape mismatch");
  }
  if (ext_token_in && (ext_slot < 0 || static_cast<uint32_t>(ext_slot) >= AFM_EXT_TAPE_MAX_SLOTS)) {
    return ffi::Error::InvalidArgument("evo_bwd: ext_slot out of range");
  }
  if (use_dropout &&
      (!check_dims(keep_msa_u8, {nb64, L64, 256}) ||
       !check_dims(keep_pair_u8, {nb64, 4, L64, 128}) ||
       !check_dims(msa_kr_f32, {1}) ||
       !check_dims(pair_kr_f32, {1}))) {
    return ffi::Error::InvalidArgument("evo_bwd: dropout keep/kr shape mismatch");
  }
  if (preset == static_cast<int32_t>(TC2_TAPE_TIER_AUTO)) {
    return ffi::Error::InvalidArgument("evo_bwd: AUTO preset must be resolved before FFI");
  }
  if (graded_full_blocks < 0 || graded_full_blocks > num_blocks ||
      graded_high_preset < 0 || high_save_mask < 0) {
    return ffi::Error::InvalidArgument("evo_bwd: invalid graded plan parameters");
  }
  if (block_tap_idx < -1 || block_tap_idx >= num_blocks) {
    return ffi::Error::InvalidArgument("evo_bwd: block_tap_idx out of range");
  }
  const uint32_t L = static_cast<uint32_t>(L64);
  const uint32_t S = static_cast<uint32_t>(S64);
  const uint32_t aid = static_cast<uint32_t>(arch_id);
  const uint32_t nb = static_cast<uint32_t>(num_blocks);
  const uint64_t need_slab = afm_core_weight_slab_bytes(aid, nb);
  const void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  if (!ffi_align_const_slab_buf(slab, TC2_CACHE_ALIGN, need_slab, &slab_p, &slab_b)) {
    return ffi::Error::InvalidArgument("evo_bwd: weight slab size/alignment mismatch");
  }
  if (auto herr = check_full_evo_slab_meta(
          stream, slab_p, need_slab, need_slab, slab_is_full_evo);
      herr.failure()) {
    return herr;
  }
  uint64_t t_elems = 0, m_rows = 0, z_bytes = 0, m_bytes = 0;
  if (!ffi_checked_mul_u64(L, L, &t_elems) ||
      !ffi_checked_mul_u64(S, L, &m_rows) ||
      !ffi_checked_mul_u64(t_elems, 128ULL * 2ULL, &z_bytes) ||
      !ffi_checked_mul_u64(m_rows, 256ULL * 2ULL, &m_bytes)) {
    return ffi::Error::InvalidArgument("evo_bwd: byte size overflow");
  }
  if (!ffi_ptr_aligned(dm_out.typed_data(), 16ULL) || !ffi_ptr_aligned(dz_out.typed_data(), 16ULL) ||
      !ffi_ptr_aligned((*dm_in).typed_data(), 16ULL) || !ffi_ptr_aligned((*dz_in).typed_data(), 16ULL)) {
    return ffi::Error::InvalidArgument("evo_bwd: buffer alignment violation");
  }
  const void* tape_p = nullptr;
  uint64_t tape_b = 0ULL;
  void* sc_p = nullptr;
  uint64_t sc_b = 0ULL;
  void* ws_p = nullptr;
  uint64_t ws_b = 0ULL;
  if ((tape_in && !ffi_align_const_u8_buf(*tape_in, TC2_CACHE_ALIGN, 1ULL, &tape_p, &tape_b)) ||
      !ffi_align_u8_buf(*scratch_ws, TC2_CACHE_ALIGN, 1ULL, &sc_p, &sc_b) ||
      !ffi_align_u8_buf(*cublas_ws, TC2_CACHE_ALIGN, TC2_CUBLAS_WS_BYTES, &ws_p, &ws_b)) {
    return ffi::Error::InvalidArgument("evo_bwd: workspace/tape buffer alignment or size violation");
  }
  const bool disjoint = check_disjoint_ranges(
      {
          {(*dm_in).typed_data(), m_bytes},
          {(*dz_in).typed_data(), z_bytes},
          {scratch_ws->typed_data(), static_cast<uint64_t>(scratch_ws->size_bytes())},
          {cublas_ws->typed_data(), static_cast<uint64_t>(cublas_ws->size_bytes())},
      },
      {
          {dm_out.typed_data(), m_bytes},
          {dz_out.typed_data(), z_bytes},
          {seq_mask_u8.typed_data(), static_cast<uint64_t>(seq_mask_u8.size_bytes())},
          {msa_mask_u8.typed_data(), static_cast<uint64_t>(msa_mask_u8.size_bytes())},
          {slab.typed_data(), static_cast<uint64_t>(slab.size_bytes())},
          {tape_in ? tape_in->typed_data() : nullptr, tape_in ? static_cast<uint64_t>(tape_in->size_bytes()) : 0ULL},
          {ext_token_in ? ext_token_in->typed_data() : nullptr, ext_token_in ? sizeof(uint64_t) : 0ULL},
          {use_dropout ? keep_msa_u8.typed_data() : nullptr, use_dropout ? static_cast<uint64_t>(keep_msa_u8.size_bytes()) : 0ULL},
          {use_dropout ? keep_pair_u8.typed_data() : nullptr, use_dropout ? static_cast<uint64_t>(keep_pair_u8.size_bytes()) : 0ULL},
          {use_dropout ? msa_kr_f32.typed_data() : nullptr, use_dropout ? static_cast<uint64_t>(msa_kr_f32.size_bytes()) : 0ULL},
          {use_dropout ? pair_kr_f32.typed_data() : nullptr, use_dropout ? static_cast<uint64_t>(pair_kr_f32.size_bytes()) : 0ULL},
      });
  if (!disjoint) {
    return ffi::Error::InvalidArgument("evo_bwd: overlapping live buffer ranges");
  }
  AfmEvoBwdArgs args{};
  args.dm_out = dm_out.typed_data();
  args.dz_out = dz_out.typed_data();
  args.seq_mask_u8 = seq_mask_u8.typed_data();
  args.msa_mask_u8 = msa_mask_u8.typed_data();
  args.slab = slab_p;
  args.slab_bytes = need_slab;
  args.tape_in = tape_p;
  args.tape_bytes = tape_b;
  args.keep_msa_u8 = use_dropout ? keep_msa_u8.typed_data() : nullptr;
  args.keep_pair_u8 = use_dropout ? keep_pair_u8.typed_data() : nullptr;
  args.msa_kr_f32 = use_dropout ? msa_kr_f32.typed_data() : nullptr;
  args.pair_kr_f32 = use_dropout ? pair_kr_f32.typed_data() : nullptr;
  args.dm_in = dm_in->typed_data();
  args.dz_in = dz_in->typed_data();
  args.scratch_ws = sc_p;
  args.scratch_bytes = sc_b;
  args.cublas_ws = ws_p;
  args.cublas_ws_bytes = ws_b;
  args.arch_id = aid;
  args.L = L;
  args.N_msa = S;
  args.num_blocks = nb;
  args.preset = static_cast<uint32_t>(preset);
  args.custom_save_mask = static_cast<uint32_t>(custom_save_mask);
  args.graded_full_blocks = static_cast<uint32_t>(graded_full_blocks);
  args.graded_high_preset = static_cast<uint32_t>(graded_high_preset);
  args.high_save_mask = static_cast<uint32_t>(high_save_mask);
  args.run_flags = static_cast<uint32_t>(run_flags);
  args.block_tap_idx = block_tap_idx;
  args.eps_tm_in = eps_tm_in;
  args.eps_tm_out = eps_tm_out;
  args.eps_ta = eps_ta;
  args.eps_pt = eps_pt;
  args.eps_msa = eps_msa;
  args.is_full_evo = 1u;
  args.use_dropout = use_dropout ? 1u : 0u;
  args.opm_first = opm_first ? 1u : 0u;
  args.ta_layout_mode = static_cast<uint8_t>(ta_layout_mode);
  args.ta_db_atomic_mode = static_cast<uint8_t>(ta_db_atomic_mode);
  args.mxfp8_slab_epoch = mxfp8_epoch;
  if (ext_token_in) {
    return to_ffi_err(
        afm_core_evo_bwd_ext(
            to_stream_handle(stream), &args, ext_slot, ext_epoch, ext_token_in->typed_data()),
        "afm_core_evo_bwd_ext(FULL_EVO)");
  }
  return to_ffi_err(afm_core_evo_bwd(to_stream_handle(stream), &args), "afm_core_evo_bwd(FULL_EVO)");
}

static ffi::Error EvoBwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> dm_out, ffi::Buffer<ffi::BF16> dz_out,
    ffi::Buffer<ffi::U8> seq_mask_u8, ffi::Buffer<ffi::U8> msa_mask_u8,
    ffi::Buffer<ffi::U8> slab, ffi::Buffer<ffi::U8> tape_in,
    ffi::Buffer<ffi::U8> keep_msa_u8, ffi::Buffer<ffi::U8> keep_pair_u8,
    ffi::Buffer<ffi::F32> msa_kr_f32, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset,
    int32_t use_dropout, int32_t custom_save_mask,
    int32_t graded_full_blocks, int32_t graded_high_preset, int32_t high_save_mask,
    int32_t opm_first,
    int32_t ta_layout_mode, int32_t ta_db_atomic_mode,
    float eps_tm_in, float eps_tm_out, float eps_ta,
    float eps_pt, float eps_msa, int32_t block_tap_idx, int32_t slab_is_full_evo, int32_t run_flags,
    int32_t mxfp8_epoch_lo, int32_t mxfp8_epoch_hi,
    ffi::ResultBuffer<ffi::BF16> dm_in, ffi::ResultBuffer<ffi::BF16> dz_in,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return EvoBwdCommon(
      stream, dm_out, dz_out, seq_mask_u8, msa_mask_u8, slab, &tape_in, nullptr, 0, 0ULL,
      pack_epoch_u64(mxfp8_epoch_lo, mxfp8_epoch_hi),
      keep_msa_u8, keep_pair_u8, msa_kr_f32, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, custom_save_mask,
      graded_full_blocks, graded_high_preset, high_save_mask, opm_first,
      ta_layout_mode, ta_db_atomic_mode, eps_tm_in, eps_tm_out, eps_ta, eps_pt, eps_msa,
      block_tap_idx, slab_is_full_evo, run_flags, dm_in, dz_in, scratch_ws, cublas_ws);
}

static ffi::Error EvoBwdExtImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> dm_out, ffi::Buffer<ffi::BF16> dz_out,
    ffi::Buffer<ffi::U8> seq_mask_u8, ffi::Buffer<ffi::U8> msa_mask_u8,
    ffi::Buffer<ffi::U8> slab, ffi::Buffer<ffi::U64> token_in,
    ffi::Buffer<ffi::U8> keep_msa_u8, ffi::Buffer<ffi::U8> keep_pair_u8,
    ffi::Buffer<ffi::F32> msa_kr_f32, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset,
    int32_t use_dropout, int32_t custom_save_mask,
    int32_t graded_full_blocks, int32_t graded_high_preset, int32_t high_save_mask,
    int32_t opm_first,
    int32_t ta_layout_mode, int32_t ta_db_atomic_mode,
    float eps_tm_in, float eps_tm_out, float eps_ta,
    float eps_pt, float eps_msa, int32_t block_tap_idx, int32_t slab_is_full_evo, int32_t run_flags,
    int32_t mxfp8_epoch_lo, int32_t mxfp8_epoch_hi,
    int32_t ext_slot, int32_t ext_epoch_lo, int32_t ext_epoch_hi,
    ffi::ResultBuffer<ffi::BF16> dm_in, ffi::ResultBuffer<ffi::BF16> dz_in,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return EvoBwdCommon(
      stream, dm_out, dz_out, seq_mask_u8, msa_mask_u8, slab, nullptr, &token_in,
      ext_slot, pack_epoch_u64(ext_epoch_lo, ext_epoch_hi),
      pack_epoch_u64(mxfp8_epoch_lo, mxfp8_epoch_hi),
      keep_msa_u8, keep_pair_u8, msa_kr_f32, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, custom_save_mask,
      graded_full_blocks, graded_high_preset, high_save_mask, opm_first,
      ta_layout_mode, ta_db_atomic_mode, eps_tm_in, eps_tm_out, eps_ta, eps_pt, eps_msa,
      block_tap_idx, slab_is_full_evo, run_flags, dm_in, dz_in, scratch_ws, cublas_ws);
}

static ffi::Error WarmupAuxImpl(
    cudaStream_t stream,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  void* ws_p = nullptr;
  uint64_t ws_b = 0ULL;
  if (!ffi_align_u8_buf(*cublas_ws, TC2_CACHE_ALIGN, TC2_CUBLAS_WS_BYTES, &ws_p, &ws_b)) {
    return ffi::Error::InvalidArgument("warmup_aux: cublas_ws must be >= 32 MiB (256B-aligned span)");
  }
  return to_ffi_err(
      afm_core_warmup_aux(to_stream_handle(stream), ws_p, ws_b),
      "afm_core_warmup_aux");
}

// ---------------------------------------------------------------------------
// W3C-1: C=64 TemplatePairStack + tail XLA FFI handlers
// ---------------------------------------------------------------------------
static ffi::Error PackTmpl64SlabImpl(
    cudaStream_t stream,
    // tm_out (12)
    ffi::Buffer<ffi::F32> to_ln_is, ffi::Buffer<ffi::F32> to_ln_io,
    ffi::Buffer<ffi::BF16> to_wp, ffi::Buffer<ffi::F32> to_bp,
    ffi::Buffer<ffi::BF16> to_wg, ffi::Buffer<ffi::F32> to_bg,
    ffi::Buffer<ffi::F32> to_ln_cs, ffi::Buffer<ffi::F32> to_ln_co,
    ffi::Buffer<ffi::BF16> to_wo, ffi::Buffer<ffi::F32> to_bo,
    ffi::Buffer<ffi::BF16> to_wgo, ffi::Buffer<ffi::F32> to_bgo,
    // tm_in (12)
    ffi::Buffer<ffi::F32> ti_ln_is, ffi::Buffer<ffi::F32> ti_ln_io,
    ffi::Buffer<ffi::BF16> ti_wp, ffi::Buffer<ffi::F32> ti_bp,
    ffi::Buffer<ffi::BF16> ti_wg, ffi::Buffer<ffi::F32> ti_bg,
    ffi::Buffer<ffi::F32> ti_ln_cs, ffi::Buffer<ffi::F32> ti_ln_co,
    ffi::Buffer<ffi::BF16> ti_wo, ffi::Buffer<ffi::F32> ti_bo,
    ffi::Buffer<ffi::BF16> ti_wgo, ffi::Buffer<ffi::F32> ti_bgo,
    // ta_start (7)
    ffi::Buffer<ffi::F32> ts_ln_s, ffi::Buffer<ffi::F32> ts_ln_o,
    ffi::Buffer<ffi::BF16> ts_wqkvg, ffi::Buffer<ffi::BF16> ts_wb,
    ffi::Buffer<ffi::F32> ts_bg, ffi::Buffer<ffi::BF16> ts_wo, ffi::Buffer<ffi::F32> ts_bo,
    // ta_end (7)
    ffi::Buffer<ffi::F32> te_ln_s, ffi::Buffer<ffi::F32> te_ln_o,
    ffi::Buffer<ffi::BF16> te_wqkvg, ffi::Buffer<ffi::BF16> te_wb,
    ffi::Buffer<ffi::F32> te_bg, ffi::Buffer<ffi::BF16> te_wo, ffi::Buffer<ffi::F32> te_bo,
    // pt (6)
    ffi::Buffer<ffi::F32> pt_ln_s, ffi::Buffer<ffi::F32> pt_ln_o,
    ffi::Buffer<ffi::BF16> pt_w1, ffi::Buffer<ffi::F32> pt_b1,
    ffi::Buffer<ffi::BF16> pt_w2, ffi::Buffer<ffi::F32> pt_b2,
    // tail (4)
    ffi::Buffer<ffi::F32> out_ln_s, ffi::Buffer<ffi::F32> out_ln_o,
    ffi::Buffer<ffi::BF16> out_w, ffi::Buffer<ffi::F32> out_b,
    int32_t num_blocks,
    ffi::ResultBuffer<ffi::U8> out_slab) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (num_blocks <= 0 || num_blocks > static_cast<int32_t>(TC2_MAX_TEMPLATE_BLOCKS)) {
    return ffi::Error::InvalidArgument("pack_tmpl64: num_blocks out of range");
  }
  const int64_t nb = static_cast<int64_t>(num_blocks);
  const auto chk_tm = [nb](const auto& lis, const auto& lio, const auto& wp, const auto& bp,
                           const auto& wg, const auto& bg, const auto& lcs, const auto& lco,
                           const auto& wo, const auto& bo, const auto& wgo, const auto& bgo) {
    return check_dims(lis, {nb, 64}) && check_dims(lio, {nb, 64}) &&
           check_dims(wp, {nb, 64, 128}) && check_dims(bp, {nb, 128}) &&
           check_dims(wg, {nb, 64, 128}) && check_dims(bg, {nb, 128}) &&
           check_dims(lcs, {nb, 64}) && check_dims(lco, {nb, 64}) &&
           check_dims(wo, {nb, 64, 64}) && check_dims(bo, {nb, 64}) &&
           check_dims(wgo, {nb, 64, 64}) && check_dims(bgo, {nb, 64});
  };
  const auto chk_ta = [nb](const auto& ls, const auto& lo, const auto& wq, const auto& wb,
                           const auto& bg, const auto& wo, const auto& bo) {
    return check_dims(ls, {nb, 64}) && check_dims(lo, {nb, 64}) &&
           check_dims(wq, {nb, 64, 256}) && check_dims(wb, {nb, 64, 4}) &&
           check_dims(bg, {nb, 64}) && check_dims(wo, {nb, 64, 64}) && check_dims(bo, {nb, 64});
  };
  if (!chk_tm(to_ln_is, to_ln_io, to_wp, to_bp, to_wg, to_bg, to_ln_cs, to_ln_co, to_wo, to_bo, to_wgo, to_bgo) ||
      !chk_tm(ti_ln_is, ti_ln_io, ti_wp, ti_bp, ti_wg, ti_bg, ti_ln_cs, ti_ln_co, ti_wo, ti_bo, ti_wgo, ti_bgo) ||
      !chk_ta(ts_ln_s, ts_ln_o, ts_wqkvg, ts_wb, ts_bg, ts_wo, ts_bo) ||
      !chk_ta(te_ln_s, te_ln_o, te_wqkvg, te_wb, te_bg, te_wo, te_bo) ||
      !check_dims(pt_ln_s, {nb, 64}) || !check_dims(pt_ln_o, {nb, 64}) ||
      !check_dims(pt_w1, {nb, 64, 128}) || !check_dims(pt_b1, {nb, 128}) ||
      !check_dims(pt_w2, {nb, 128, 64}) || !check_dims(pt_b2, {nb, 64}) ||
      !check_dims(out_ln_s, {64}) || !check_dims(out_ln_o, {64}) ||
      !check_dims(out_w, {64, 128}) || !check_dims(out_b, {128})) {
    return ffi::Error::InvalidArgument("pack_tmpl64: weight shape mismatch");
  }
  const uint64_t need = static_cast<uint64_t>(num_blocks) * AFM_TMPL64_BLK_BYTES + AFM_TMPL64_TAIL_BYTES;
  void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  if (out_slab->dimensions().size() != 1 ||
      !ffi_align_slab_buf(*out_slab, TC2_CACHE_ALIGN, need, &slab_p, &slab_b)) {
    return ffi::Error::InvalidArgument("pack_tmpl64: out_slab size/alignment mismatch");
  }
  const auto chk_span = [](const auto& b, uint64_t a = 0) { return ffi_buf_span_ok(b, a); };
  if (!chk_span(to_ln_is, 4) || !chk_span(to_ln_io, 4) || !chk_span(to_wp, 2) || !chk_span(to_bp, 4) ||
      !chk_span(to_wg, 2) || !chk_span(to_bg, 4) || !chk_span(to_ln_cs, 4) || !chk_span(to_ln_co, 4) ||
      !chk_span(to_wo, 2) || !chk_span(to_bo, 4) || !chk_span(to_wgo, 2) || !chk_span(to_bgo, 4) ||
      !chk_span(ti_ln_is, 4) || !chk_span(ti_ln_io, 4) || !chk_span(ti_wp, 2) || !chk_span(ti_bp, 4) ||
      !chk_span(ti_wg, 2) || !chk_span(ti_bg, 4) || !chk_span(ti_ln_cs, 4) || !chk_span(ti_ln_co, 4) ||
      !chk_span(ti_wo, 2) || !chk_span(ti_bo, 4) || !chk_span(ti_wgo, 2) || !chk_span(ti_bgo, 4) ||
      !chk_span(ts_ln_s, 4) || !chk_span(ts_ln_o, 4) || !chk_span(ts_wqkvg, 2) || !chk_span(ts_wb, 2) ||
      !chk_span(ts_bg, 4) || !chk_span(ts_wo, 2) || !chk_span(ts_bo, 4) ||
      !chk_span(te_ln_s, 4) || !chk_span(te_ln_o, 4) || !chk_span(te_wqkvg, 2) || !chk_span(te_wb, 2) ||
      !chk_span(te_bg, 4) || !chk_span(te_wo, 2) || !chk_span(te_bo, 4) ||
      !chk_span(pt_ln_s, 4) || !chk_span(pt_ln_o, 4) || !chk_span(pt_w1, 2) || !chk_span(pt_b1, 4) ||
      !chk_span(pt_w2, 2) || !chk_span(pt_b2, 4) ||
      !chk_span(out_ln_s, 4) || !chk_span(out_ln_o, 4) || !chk_span(out_w, 2) || !chk_span(out_b, 4)) {
    return ffi::Error::InvalidArgument("pack_tmpl64: input span/alignment invalid");
  }
  const auto ro = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  if (!check_disjoint_ranges(
          {{out_slab->typed_data(), static_cast<uint64_t>(out_slab->size_bytes())}},
          {ro(to_ln_is), ro(to_ln_io), ro(to_wp), ro(to_bp), ro(to_wg), ro(to_bg),
           ro(to_ln_cs), ro(to_ln_co), ro(to_wo), ro(to_bo), ro(to_wgo), ro(to_bgo),
           ro(ti_ln_is), ro(ti_ln_io), ro(ti_wp), ro(ti_bp), ro(ti_wg), ro(ti_bg),
           ro(ti_ln_cs), ro(ti_ln_co), ro(ti_wo), ro(ti_bo), ro(ti_wgo), ro(ti_bgo),
           ro(ts_ln_s), ro(ts_ln_o), ro(ts_wqkvg), ro(ts_wb), ro(ts_bg), ro(ts_wo), ro(ts_bo),
           ro(te_ln_s), ro(te_ln_o), ro(te_wqkvg), ro(te_wb), ro(te_bg), ro(te_wo), ro(te_bo),
           ro(pt_ln_s), ro(pt_ln_o), ro(pt_w1), ro(pt_b1), ro(pt_w2), ro(pt_b2),
           ro(out_ln_s), ro(out_ln_o), ro(out_w), ro(out_b)})) {
    return ffi::Error::InvalidArgument("pack_tmpl64: out_slab overlaps input buffer");
  }
  AfmTmpl64SlabPackArgs args{};
  args.tm_out = {
      to_ln_is.typed_data(), to_ln_io.typed_data(), to_wp.typed_data(), to_bp.typed_data(),
      to_wg.typed_data(), to_bg.typed_data(), to_ln_cs.typed_data(), to_ln_co.typed_data(),
      to_wo.typed_data(), to_bo.typed_data(), to_wgo.typed_data(), to_bgo.typed_data()};
  args.tm_in = {
      ti_ln_is.typed_data(), ti_ln_io.typed_data(), ti_wp.typed_data(), ti_bp.typed_data(),
      ti_wg.typed_data(), ti_bg.typed_data(), ti_ln_cs.typed_data(), ti_ln_co.typed_data(),
      ti_wo.typed_data(), ti_bo.typed_data(), ti_wgo.typed_data(), ti_bgo.typed_data()};
  args.ta_start = {
      ts_ln_s.typed_data(), ts_ln_o.typed_data(), ts_wqkvg.typed_data(), ts_wb.typed_data(),
      ts_bg.typed_data(), ts_wo.typed_data(), ts_bo.typed_data()};
  args.ta_end = {
      te_ln_s.typed_data(), te_ln_o.typed_data(), te_wqkvg.typed_data(), te_wb.typed_data(),
      te_bg.typed_data(), te_wo.typed_data(), te_bo.typed_data()};
  args.pt_ln_s = pt_ln_s.typed_data();
  args.pt_ln_o = pt_ln_o.typed_data();
  args.pt_w1 = pt_w1.typed_data();
  args.pt_b1 = pt_b1.typed_data();
  args.pt_w2 = pt_w2.typed_data();
  args.pt_b2 = pt_b2.typed_data();
  args.out_ln_s = out_ln_s.typed_data();
  args.out_ln_o = out_ln_o.typed_data();
  args.out_w = out_w.typed_data();
  args.out_b = out_b.typed_data();
  args.out_slab = slab_p;
  args.out_slab_bytes = need;
  args.num_blocks = static_cast<uint32_t>(num_blocks);
  return to_ffi_err(
      afm_core_pack_tmpl64_slab(to_stream_handle(stream), &args),
      "afm_core_pack_tmpl64_slab");
}

static ffi::Error Tmpl64FwdCommon(
    cudaStream_t stream,
    bool save_for_bwd,
    ffi::Buffer<ffi::BF16> tmpl_in,
    ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> pair_mask_2d_u8,
    ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_tmpl_u8,
    ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t num_blocks, int32_t use_dropout, int32_t full_save, int32_t has_pair_mask_2d,
    int32_t ta_first, int32_t has_tail,
    float eps_tm_in, float eps_tm_out, float eps_ta, float eps_pt, float eps_out_ln,
    ffi::ResultBuffer<ffi::BF16> tmpl_out,
    ffi::ResultBuffer<ffi::U8>* tape_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (tmpl_in.dimensions().size() != 4 || tmpl_in.dimensions()[0] <= 0 ||
      tmpl_in.dimensions()[1] <= 0 || tmpl_in.dimensions()[1] != tmpl_in.dimensions()[2] ||
      tmpl_in.dimensions()[3] != 64 || num_blocks <= 0 ||
      num_blocks > static_cast<int32_t>(TC2_MAX_TEMPLATE_BLOCKS) ||
      ta_first < 0 || ta_first > 1 || has_tail < 0 || has_tail > 1) {
    return ffi::Error::InvalidArgument("tmpl64_fwd: shape mismatch");
  }
  const int64_t NT = tmpl_in.dimensions()[0];
  const int64_t L64 = tmpl_in.dimensions()[1];
  uint32_t L32 = 0u, NT32 = 0u, nb32 = 0u;
  const bool out_ok = has_tail ? check_dims(*tmpl_out, {L64, L64, 128})
                               : check_dims(*tmpl_out, {NT, L64, L64, 64});
  if (L64 > 2048 || !ffi_i64_to_u32(L64, &L32) || !ffi_i64_to_u32(NT, &NT32) ||
      !ffi_i64_to_u32(num_blocks, &nb32) ||
      !out_ok ||
      !check_dims(seq_mask_u8, {L64}) ||
      (has_pair_mask_2d && !check_dims(pair_mask_2d_u8, {L64, L64})) ||
      (use_dropout && (!check_dims(keep_tmpl_u8, {NT, num_blocks, 4, L64, 64}) || !check_dims(pair_kr_f32, {1}))) ||
      !ffi_buf_span_ok(tmpl_in, 2) || !ffi_buf_span_ok(seq_mask_u8, 1) ||
      (has_pair_mask_2d && !ffi_buf_span_ok(pair_mask_2d_u8, 1)) ||
      (use_dropout && (!ffi_buf_span_ok(keep_tmpl_u8, 1) || !ffi_buf_span_ok(pair_kr_f32, 4))) ||
      !ffi_buf_span_ok(*tmpl_out, 2)) {
    return ffi::Error::InvalidArgument("tmpl64_fwd: operand shape/span/alignment mismatch");
  }
  void* tape_p = nullptr;
  uint64_t tape_b = 0ULL;
  void* sc_p = nullptr;
  uint64_t sc_b = 0ULL;
  void* ws_p = nullptr;
  uint64_t ws_b = 0ULL;
  const uint64_t need_slab = static_cast<uint64_t>(nb32) * AFM_TMPL64_BLK_BYTES + AFM_TMPL64_TAIL_BYTES;
  const void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  if (!ffi_align_const_slab_buf(slab, TC2_CACHE_ALIGN, need_slab, &slab_p, &slab_b) ||
      !ffi_align_u8_buf(*scratch_ws, TC2_CACHE_ALIGN, 1ULL, &sc_p, &sc_b) ||
      !ffi_align_u8_buf(*cublas_ws, TC2_CACHE_ALIGN, TC2_CUBLAS_WS_BYTES, &ws_p, &ws_b) ||
      (tape_out && !ffi_align_u8_buf(**tape_out, TC2_CACHE_ALIGN, 1ULL, &tape_p, &tape_b))) {
    return ffi::Error::InvalidArgument("tmpl64_fwd: workspace/tape/slab buffer alignment or size violation");
  }
  const auto rng = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  const MemRange tape_r = tape_out ? rng(**tape_out) : MemRange{nullptr, 0ULL};
  if (!check_disjoint_ranges(
          {rng(*tmpl_out), tape_r, rng(*scratch_ws), rng(*cublas_ws)},
          {rng(tmpl_in), rng(seq_mask_u8),
           has_pair_mask_2d ? rng(pair_mask_2d_u8) : MemRange{nullptr, 0ULL},
           rng(slab),
           use_dropout ? rng(keep_tmpl_u8) : MemRange{nullptr, 0ULL},
           use_dropout ? rng(pair_kr_f32) : MemRange{nullptr, 0ULL}})) {
    return ffi::Error::InvalidArgument("tmpl64_fwd: writable/input range overlap");
  }
  AfmTmpl64FwdArgs args{};
  args.tmpl_in = tmpl_in.typed_data();
  args.seq_mask_u8 = seq_mask_u8.typed_data();
  args.pair_mask_2d_u8 = has_pair_mask_2d ? pair_mask_2d_u8.typed_data() : nullptr;
  args.slab = slab_p;
  args.slab_bytes = need_slab;
  args.keep_tmpl_u8 = use_dropout ? keep_tmpl_u8.typed_data() : nullptr;
  args.pair_kr_f32 = use_dropout ? pair_kr_f32.typed_data() : nullptr;
  args.tmpl_out = tmpl_out->typed_data();
  args.tape_out = tape_p;
  args.tape_bytes = tape_b;
  args.scratch_ws = sc_p;
  args.scratch_bytes = sc_b;
  args.cublas_ws = ws_p;
  args.cublas_ws_bytes = ws_b;
  args.L = L32;
  args.num_templates = NT32;
  args.num_blocks = nb32;
  args.eps_tm_in = eps_tm_in;
  args.eps_tm_out = eps_tm_out;
  args.eps_ta = eps_ta;
  args.eps_pt = eps_pt;
  args.eps_out_ln = eps_out_ln;
  args.use_dropout = use_dropout ? 1u : 0u;
  args.save_for_bwd = save_for_bwd ? 1u : 0u;
  args.full_save = full_save ? 1u : 0u;
  args.has_pair_mask_2d = has_pair_mask_2d ? 1u : 0u;
  args.ta_first = ta_first ? 1u : 0u;
  args.no_tail = has_tail ? 0u : 1u;
  return to_ffi_err(afm_core_tmpl64_fwd(to_stream_handle(stream), &args), "afm_core_tmpl64_fwd");
}

static ffi::Error Tmpl64FwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> tmpl_in, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> pair_mask_2d_u8, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_tmpl_u8, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t num_blocks, int32_t use_dropout, int32_t full_save, int32_t has_pair_mask_2d,
    int32_t ta_first, int32_t has_tail,
    float eps_tm_in, float eps_tm_out, float eps_ta, float eps_pt, float eps_out_ln,
    ffi::ResultBuffer<ffi::BF16> tmpl_out, ffi::ResultBuffer<ffi::U8> tape_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  return Tmpl64FwdCommon(
      stream, true, tmpl_in, seq_mask_u8, pair_mask_2d_u8, slab, keep_tmpl_u8, pair_kr_f32,
      num_blocks, use_dropout, full_save, has_pair_mask_2d, ta_first, has_tail,
      eps_tm_in, eps_tm_out, eps_ta, eps_pt, eps_out_ln,
      tmpl_out, &tape_out, scratch_ws, cublas_ws);
}

static ffi::Error Tmpl64FwdNoSaveImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> tmpl_in, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> pair_mask_2d_u8, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_tmpl_u8, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t num_blocks, int32_t use_dropout, int32_t full_save, int32_t has_pair_mask_2d,
    int32_t ta_first, int32_t has_tail,
    float eps_tm_in, float eps_tm_out, float eps_ta, float eps_pt, float eps_out_ln,
    ffi::ResultBuffer<ffi::BF16> tmpl_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  return Tmpl64FwdCommon(
      stream, false, tmpl_in, seq_mask_u8, pair_mask_2d_u8, slab, keep_tmpl_u8, pair_kr_f32,
      num_blocks, use_dropout, full_save, has_pair_mask_2d, ta_first, has_tail,
      eps_tm_in, eps_tm_out, eps_ta, eps_pt, eps_out_ln,
      tmpl_out, nullptr, scratch_ws, cublas_ws);
}

static ffi::Error Tmpl64BwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> dout, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> pair_mask_2d_u8, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> tape_in,
    ffi::Buffer<ffi::U8> keep_tmpl_u8, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t num_templates, int32_t num_blocks, int32_t use_dropout, int32_t full_save,
    int32_t has_pair_mask_2d, int32_t ta_first, int32_t has_tail,
    float eps_tm_in, float eps_tm_out, float eps_ta, float eps_pt, float eps_out_ln,
    ffi::ResultBuffer<ffi::BF16> din,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (ta_first < 0 || ta_first > 1 || has_tail < 0 || has_tail > 1 ||
      num_templates <= 0 || num_blocks <= 0 ||
      num_blocks > static_cast<int32_t>(TC2_MAX_TEMPLATE_BLOCKS)) {
    return ffi::Error::InvalidArgument("tmpl64_bwd: shape mismatch");
  }
  const int64_t NT = static_cast<int64_t>(num_templates);
  const bool dout_ok = has_tail
                           ? (dout.dimensions().size() == 3 && dout.dimensions()[0] > 0 &&
                              dout.dimensions()[0] == dout.dimensions()[1] && dout.dimensions()[2] == 128)
                           : (dout.dimensions().size() == 4 && dout.dimensions()[0] == NT &&
                              dout.dimensions()[1] > 0 && dout.dimensions()[1] == dout.dimensions()[2] &&
                              dout.dimensions()[3] == 64);
  if (!dout_ok) {
    return ffi::Error::InvalidArgument("tmpl64_bwd: dout shape mismatch");
  }
  const int64_t L64 = has_tail ? dout.dimensions()[0] : dout.dimensions()[1];
  uint32_t L32 = 0u, NT32 = 0u, nb32 = 0u;
  if (L64 > 2048 || !ffi_i64_to_u32(L64, &L32) || !ffi_i64_to_u32(NT, &NT32) ||
      !ffi_i64_to_u32(num_blocks, &nb32) ||
      !check_dims(*din, {NT, L64, L64, 64}) ||
      !check_dims(seq_mask_u8, {L64}) ||
      (has_pair_mask_2d && !check_dims(pair_mask_2d_u8, {L64, L64})) ||
      (use_dropout && (!check_dims(keep_tmpl_u8, {NT, num_blocks, 4, L64, 64}) || !check_dims(pair_kr_f32, {1}))) ||
      !ffi_buf_span_ok(dout, 2) || !ffi_buf_span_ok(seq_mask_u8, 1) ||
      (has_pair_mask_2d && !ffi_buf_span_ok(pair_mask_2d_u8, 1)) ||
      (use_dropout && (!ffi_buf_span_ok(keep_tmpl_u8, 1) || !ffi_buf_span_ok(pair_kr_f32, 4))) ||
      !ffi_buf_span_ok(*din, 2)) {
    return ffi::Error::InvalidArgument("tmpl64_bwd: operand shape/span/alignment mismatch");
  }
  const void* tape_p = nullptr;
  uint64_t tape_b = 0ULL;
  void* sc_p = nullptr;
  uint64_t sc_b = 0ULL;
  void* ws_p = nullptr;
  uint64_t ws_b = 0ULL;
  const uint64_t need_slab = static_cast<uint64_t>(nb32) * AFM_TMPL64_BLK_BYTES + AFM_TMPL64_TAIL_BYTES;
  const void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  if (!ffi_align_const_slab_buf(slab, TC2_CACHE_ALIGN, need_slab, &slab_p, &slab_b) ||
      !ffi_align_const_u8_buf(tape_in, TC2_CACHE_ALIGN, 1ULL, &tape_p, &tape_b) ||
      !ffi_align_u8_buf(*scratch_ws, TC2_CACHE_ALIGN, 1ULL, &sc_p, &sc_b) ||
      !ffi_align_u8_buf(*cublas_ws, TC2_CACHE_ALIGN, TC2_CUBLAS_WS_BYTES, &ws_p, &ws_b)) {
    return ffi::Error::InvalidArgument("tmpl64_bwd: workspace/tape/slab buffer alignment or size violation");
  }
  const auto rng = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  if (!check_disjoint_ranges(
          {rng(*din), rng(*scratch_ws), rng(*cublas_ws)},
          {rng(dout), rng(seq_mask_u8),
           has_pair_mask_2d ? rng(pair_mask_2d_u8) : MemRange{nullptr, 0ULL},
           rng(slab), rng(tape_in),
           use_dropout ? rng(keep_tmpl_u8) : MemRange{nullptr, 0ULL},
           use_dropout ? rng(pair_kr_f32) : MemRange{nullptr, 0ULL}})) {
    return ffi::Error::InvalidArgument("tmpl64_bwd: writable/input range overlap");
  }
  AfmTmpl64BwdArgs args{};
  args.dout = dout.typed_data();
  args.seq_mask_u8 = seq_mask_u8.typed_data();
  args.pair_mask_2d_u8 = has_pair_mask_2d ? pair_mask_2d_u8.typed_data() : nullptr;
  args.slab = slab_p;
  args.slab_bytes = need_slab;
  args.tape_in = tape_p;
  args.tape_bytes = tape_b;
  args.keep_tmpl_u8 = use_dropout ? keep_tmpl_u8.typed_data() : nullptr;
  args.pair_kr_f32 = use_dropout ? pair_kr_f32.typed_data() : nullptr;
  args.din = din->typed_data();
  args.scratch_ws = sc_p;
  args.scratch_bytes = sc_b;
  args.cublas_ws = ws_p;
  args.cublas_ws_bytes = ws_b;
  args.L = L32;
  args.num_templates = NT32;
  args.num_blocks = nb32;
  args.eps_tm_in = eps_tm_in;
  args.eps_tm_out = eps_tm_out;
  args.eps_ta = eps_ta;
  args.eps_pt = eps_pt;
  args.eps_out_ln = eps_out_ln;
  args.use_dropout = use_dropout ? 1u : 0u;
  args.full_save = full_save ? 1u : 0u;
  args.has_pair_mask_2d = has_pair_mask_2d ? 1u : 0u;
  args.ta_first = ta_first ? 1u : 0u;
  args.no_tail = has_tail ? 0u : 1u;
  return to_ffi_err(afm_core_tmpl64_bwd(to_stream_handle(stream), &args), "afm_core_tmpl64_bwd");
}

// ---------------------------------------------------------------------------
// W3C-1: 4-block empty-Extra-MSA XLA FFI handlers
// ---------------------------------------------------------------------------
static ffi::Error PackExtraMsaSlabImpl(
    cudaStream_t stream,
    // TriMul out (12)
    ffi::Buffer<ffi::BF16> to_wp, ffi::Buffer<ffi::BF16> to_bp,
    ffi::Buffer<ffi::BF16> to_wg, ffi::Buffer<ffi::BF16> to_bg,
    ffi::Buffer<ffi::BF16> to_wo, ffi::Buffer<ffi::BF16> to_bo,
    ffi::Buffer<ffi::BF16> to_wgo, ffi::Buffer<ffi::BF16> to_bgo,
    ffi::Buffer<ffi::F32> to_gi, ffi::Buffer<ffi::F32> to_bi,
    ffi::Buffer<ffi::F32> to_go, ffi::Buffer<ffi::F32> to_bo_ln,
    // TriMul in (12)
    ffi::Buffer<ffi::BF16> ti_wp, ffi::Buffer<ffi::BF16> ti_bp,
    ffi::Buffer<ffi::BF16> ti_wg, ffi::Buffer<ffi::BF16> ti_bg,
    ffi::Buffer<ffi::BF16> ti_wo, ffi::Buffer<ffi::BF16> ti_bo,
    ffi::Buffer<ffi::BF16> ti_wgo, ffi::Buffer<ffi::BF16> ti_bgo,
    ffi::Buffer<ffi::F32> ti_gi, ffi::Buffer<ffi::F32> ti_bi,
    ffi::Buffer<ffi::F32> ti_go, ffi::Buffer<ffi::F32> ti_bo_ln,
    // TriAttn start (10)
    ffi::Buffer<ffi::BF16> ts_wq, ffi::Buffer<ffi::BF16> ts_wk,
    ffi::Buffer<ffi::BF16> ts_wv, ffi::Buffer<ffi::BF16> ts_wg,
    ffi::Buffer<ffi::BF16> ts_wb, ffi::Buffer<ffi::BF16> ts_gb,
    ffi::Buffer<ffi::BF16> ts_wo, ffi::Buffer<ffi::BF16> ts_bo,
    ffi::Buffer<ffi::F32> ts_gamma, ffi::Buffer<ffi::F32> ts_beta,
    // TriAttn end (10)
    ffi::Buffer<ffi::BF16> te_wq, ffi::Buffer<ffi::BF16> te_wk,
    ffi::Buffer<ffi::BF16> te_wv, ffi::Buffer<ffi::BF16> te_wg,
    ffi::Buffer<ffi::BF16> te_wb, ffi::Buffer<ffi::BF16> te_gb,
    ffi::Buffer<ffi::BF16> te_wo, ffi::Buffer<ffi::BF16> te_bo,
    ffi::Buffer<ffi::F32> te_gamma, ffi::Buffer<ffi::F32> te_beta,
    // Pair trans (6)
    ffi::Buffer<ffi::F32> pt_ln_s, ffi::Buffer<ffi::F32> pt_ln_o,
    ffi::Buffer<ffi::BF16> pt_w1, ffi::Buffer<ffi::F32> pt_b1,
    ffi::Buffer<ffi::BF16> pt_w2, ffi::Buffer<ffi::F32> pt_b2,
    // OPM output_b (1) + caller-owned zero dummy buffers for unused C_e=64 MSA/OPM slots (2)
    ffi::Buffer<ffi::F32> opm_ob,
    ffi::Buffer<ffi::BF16> dummy_bf16,
    ffi::Buffer<ffi::F32> dummy_f32,
    int32_t arch_id, int32_t num_blocks,
    ffi::ResultBuffer<ffi::U8> out_slab) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (num_blocks <= 0 || num_blocks > static_cast<int32_t>(TC2_MAX_EXTRA_MSA_BLOCKS)) {
    return ffi::Error::InvalidArgument("pack_extra_msa: num_blocks out of range");
  }
  const int64_t nb64 = static_cast<int64_t>(num_blocks);
  const auto check_tm = [nb64](const auto& wp, const auto& bp, const auto& wg, const auto& bg,
                               const auto& wo, const auto& bo, const auto& wgo, const auto& bgo,
                               const auto& gi, const auto& bi, const auto& go, const auto& bo_ln) {
    return check_dims(wp, {nb64, 256, 128}) && check_dims(bp, {nb64, 256}) &&
           check_dims(wg, {nb64, 256, 128}) && check_dims(bg, {nb64, 256}) &&
           check_dims(wo, {nb64, 128, 128}) && check_dims(bo, {nb64, 128}) &&
           check_dims(wgo, {nb64, 128, 128}) && check_dims(bgo, {nb64, 128}) &&
           check_dims(gi, {nb64, 128}) && check_dims(bi, {nb64, 128}) &&
           check_dims(go, {nb64, 128}) && check_dims(bo_ln, {nb64, 128});
  };
  const auto check_ta = [nb64](const auto& wq, const auto& wk, const auto& wv, const auto& wg,
                               const auto& wb, const auto& gb, const auto& wo, const auto& bo,
                               const auto& gamma, const auto& beta) {
    return check_dims(wq, {nb64, 128, 128}) && check_dims(wk, {nb64, 128, 128}) &&
           check_dims(wv, {nb64, 128, 128}) && check_dims(wg, {nb64, 128, 128}) &&
           check_dims(wb, {nb64, 4, 128}) && check_dims(gb, {nb64, 128}) &&
           check_dims(wo, {nb64, 128, 128}) && check_dims(bo, {nb64, 128}) &&
           check_dims(gamma, {nb64, 128}) && check_dims(beta, {nb64, 128});
  };
  if (!check_tm(to_wp, to_bp, to_wg, to_bg, to_wo, to_bo, to_wgo, to_bgo, to_gi, to_bi, to_go, to_bo_ln) ||
      !check_tm(ti_wp, ti_bp, ti_wg, ti_bg, ti_wo, ti_bo, ti_wgo, ti_bgo, ti_gi, ti_bi, ti_go, ti_bo_ln) ||
      !check_ta(ts_wq, ts_wk, ts_wv, ts_wg, ts_wb, ts_gb, ts_wo, ts_bo, ts_gamma, ts_beta) ||
      !check_ta(te_wq, te_wk, te_wv, te_wg, te_wb, te_gb, te_wo, te_bo, te_gamma, te_beta) ||
      !check_dims(pt_ln_s, {nb64, 128}) || !check_dims(pt_ln_o, {nb64, 128}) ||
      !check_dims(pt_w1, {nb64, 128, 512}) || !check_dims(pt_b1, {nb64, 512}) ||
      !check_dims(pt_w2, {nb64, 512, 128}) || !check_dims(pt_b2, {nb64, 128}) ||
      !check_dims(opm_ob, {nb64, 128}) ||
      dummy_bf16.element_count() < 4 * 256 * 256 ||
      dummy_f32.element_count() < 1024) {
    return ffi::Error::InvalidArgument("pack_extra_msa: weight buffer shape mismatch");
  }
  const uint32_t aid = static_cast<uint32_t>(arch_id);
  const uint32_t nb = static_cast<uint32_t>(num_blocks);
  const uint64_t need = afm_core_weight_slab_bytes(aid, nb);
  void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  if (out_slab->dimensions().size() != 1 ||
      !ffi_align_slab_buf(*out_slab, TC2_CACHE_ALIGN, need, &slab_p, &slab_b)) {
    return ffi::Error::InvalidArgument("pack_extra_msa: out_slab size/alignment mismatch");
  }
  const auto sp = [](const auto& b, uint64_t a = 0) { return ffi_buf_span_ok(b, a); };
  if (!sp(to_wp, 2) || !sp(to_bp, 2) || !sp(to_wg, 2) || !sp(to_bg, 2) || !sp(to_wo, 2) || !sp(to_bo, 2) ||
      !sp(to_wgo, 2) || !sp(to_bgo, 2) || !sp(to_gi, 4) || !sp(to_bi, 4) || !sp(to_go, 4) || !sp(to_bo_ln, 4) ||
      !sp(ti_wp, 2) || !sp(ti_bp, 2) || !sp(ti_wg, 2) || !sp(ti_bg, 2) || !sp(ti_wo, 2) || !sp(ti_bo, 2) ||
      !sp(ti_wgo, 2) || !sp(ti_bgo, 2) || !sp(ti_gi, 4) || !sp(ti_bi, 4) || !sp(ti_go, 4) || !sp(ti_bo_ln, 4) ||
      !sp(ts_wq, 2) || !sp(ts_wk, 2) || !sp(ts_wv, 2) || !sp(ts_wg, 2) || !sp(ts_wb, 2) || !sp(ts_gb, 2) ||
      !sp(ts_wo, 2) || !sp(ts_bo, 2) || !sp(ts_gamma, 4) || !sp(ts_beta, 4) ||
      !sp(te_wq, 2) || !sp(te_wk, 2) || !sp(te_wv, 2) || !sp(te_wg, 2) || !sp(te_wb, 2) || !sp(te_gb, 2) ||
      !sp(te_wo, 2) || !sp(te_bo, 2) || !sp(te_gamma, 4) || !sp(te_beta, 4) ||
      !sp(pt_ln_s, 4) || !sp(pt_ln_o, 4) || !sp(pt_w1, 2) || !sp(pt_b1, 4) || !sp(pt_w2, 2) || !sp(pt_b2, 4) ||
      !sp(opm_ob, 4) || !sp(dummy_bf16, 2) || !sp(dummy_f32, 4)) {
    return ffi::Error::InvalidArgument("pack_extra_msa: input span/alignment invalid");
  }
  const auto ro = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  if (!check_disjoint_ranges(
          {{out_slab->typed_data(), static_cast<uint64_t>(out_slab->size_bytes())}},
          {ro(to_wp), ro(to_bp), ro(to_wg), ro(to_bg), ro(to_wo), ro(to_bo), ro(to_wgo), ro(to_bgo),
           ro(to_gi), ro(to_bi), ro(to_go), ro(to_bo_ln),
           ro(ti_wp), ro(ti_bp), ro(ti_wg), ro(ti_bg), ro(ti_wo), ro(ti_bo), ro(ti_wgo), ro(ti_bgo),
           ro(ti_gi), ro(ti_bi), ro(ti_go), ro(ti_bo_ln),
           ro(ts_wq), ro(ts_wk), ro(ts_wv), ro(ts_wg), ro(ts_wb), ro(ts_gb), ro(ts_wo), ro(ts_bo),
           ro(ts_gamma), ro(ts_beta),
           ro(te_wq), ro(te_wk), ro(te_wv), ro(te_wg), ro(te_wb), ro(te_gb), ro(te_wo), ro(te_bo),
           ro(te_gamma), ro(te_beta),
           ro(pt_ln_s), ro(pt_ln_o), ro(pt_w1), ro(pt_b1), ro(pt_w2), ro(pt_b2),
           ro(opm_ob), ro(dummy_bf16), ro(dummy_f32)})) {
    return ffi::Error::InvalidArgument("pack_extra_msa: out_slab overlaps input buffer");
  }
  AfmEvoSlabPackArgs args{};
  args.tm_out = {
      to_wp.typed_data(), to_bp.typed_data(), to_wg.typed_data(), to_bg.typed_data(),
      to_wo.typed_data(), to_bo.typed_data(), to_wgo.typed_data(), to_bgo.typed_data(),
      to_gi.typed_data(), to_bi.typed_data(), to_go.typed_data(), to_bo_ln.typed_data()};
  args.tm_in = {
      ti_wp.typed_data(), ti_bp.typed_data(), ti_wg.typed_data(), ti_bg.typed_data(),
      ti_wo.typed_data(), ti_bo.typed_data(), ti_wgo.typed_data(), ti_bgo.typed_data(),
      ti_gi.typed_data(), ti_bi.typed_data(), ti_go.typed_data(), ti_bo_ln.typed_data()};
  args.ta_start = {
      ts_wq.typed_data(), ts_wk.typed_data(), ts_wv.typed_data(), ts_wg.typed_data(),
      ts_wb.typed_data(), ts_gb.typed_data(), ts_wo.typed_data(), ts_bo.typed_data(),
      ts_gamma.typed_data(), ts_beta.typed_data()};
  args.ta_end = {
      te_wq.typed_data(), te_wk.typed_data(), te_wv.typed_data(), te_wg.typed_data(),
      te_wb.typed_data(), te_gb.typed_data(), te_wo.typed_data(), te_bo.typed_data(),
      te_gamma.typed_data(), te_beta.typed_data()};
  args.pt_ln_s = pt_ln_s.typed_data();
  args.pt_ln_o = pt_ln_o.typed_data();
  args.pt_w1 = pt_w1.typed_data();
  args.pt_b1 = pt_b1.typed_data();
  args.pt_w2 = pt_w2.typed_data();
  args.pt_b2 = pt_b2.typed_data();
  args.opm_ob = opm_ob.typed_data();
  args.dummy_bf16 = dummy_bf16.typed_data();
  args.dummy_f32 = dummy_f32.typed_data();
  args.out_slab = slab_p;
  args.out_slab_bytes = need;
  args.arch_id = aid;
  args.num_blocks = nb;
  return to_ffi_err(
      afm_core_pack_extra_msa_slab(to_stream_handle(stream), &args),
      "afm_core_pack_extra_msa_slab");
}

static ffi::Error ExtraMsaFwdCommon(
    cudaStream_t stream,
    bool save_for_bwd,
    ffi::Buffer<ffi::BF16> z_in,
    ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> extra_msa_mask_u8,
    ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_extra_pair_u8,
    ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset, int32_t use_dropout,
    int32_t use_bf16_opm_denom, int32_t opm_first,
    float eps_tm_in, float eps_tm_out, float eps_ta, float eps_pt,
    ffi::ResultBuffer<ffi::BF16> z_out,
    ffi::ResultBuffer<ffi::U32> dev_err_flag_out,
    ffi::ResultBuffer<ffi::U8>* tape_out,
    ffi::ResultBuffer<ffi::U64>* ext_token_out,
    int32_t ext_slot,
    uint64_t ext_epoch,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (opm_first < 0 || opm_first > 1) {
    return ffi::Error::InvalidArgument("extra_msa_fwd: opm_first must be 0 or 1");
  }
  if (z_in.dimensions().size() != 3 || z_in.dimensions()[0] <= 0 || z_in.dimensions()[0] > 2048 ||
      z_in.dimensions()[0] != z_in.dimensions()[1] || z_in.dimensions()[2] != 128 ||
      num_blocks <= 0 || num_blocks > static_cast<int32_t>(TC2_MAX_EXTRA_MSA_BLOCKS) ||
      extra_msa_mask_u8.dimensions().size() != 2 || extra_msa_mask_u8.dimensions()[0] <= 0 ||
      extra_msa_mask_u8.dimensions()[1] != z_in.dimensions()[0]) {
    return ffi::Error::InvalidArgument("extra_msa_fwd: shape mismatch");
  }
  const int64_t L64 = z_in.dimensions()[0];
  const int64_t Ne64 = extra_msa_mask_u8.dimensions()[0];
  uint32_t L32 = 0u, Ne32 = 0u, nb32 = 0u;
  if (!ffi_i64_to_u32(L64, &L32) || !ffi_i64_to_u32(Ne64, &Ne32) || !ffi_i64_to_u32(num_blocks, &nb32) ||
      !check_dims(*z_out, {L64, L64, 128}) ||
      !check_dims(seq_mask_u8, {L64}) ||
      !check_dims(*dev_err_flag_out, {1}) ||
      (use_dropout && (!check_dims(keep_extra_pair_u8, {num_blocks, 4, L64, 128}) || !check_dims(pair_kr_f32, {1}))) ||
      !ffi_buf_span_ok(z_in, 2) || !ffi_buf_span_ok(seq_mask_u8, 1) ||
      !ffi_buf_span_ok(extra_msa_mask_u8, 1) ||
      (use_dropout && (!ffi_buf_span_ok(keep_extra_pair_u8, 1) || !ffi_buf_span_ok(pair_kr_f32, 4))) ||
      !ffi_buf_span_ok(*z_out, 2) || !ffi_buf_span_ok(*dev_err_flag_out, 4) ||
      (ext_token_out && (!check_dims(**ext_token_out, {1}) || !ffi_buf_span_ok(**ext_token_out, 8))) ||
      (tape_out && ext_token_out)) {
    return ffi::Error::InvalidArgument("extra_msa_fwd: operand shape/span/alignment mismatch");
  }
  const uint32_t aid = static_cast<uint32_t>(arch_id);
  const uint32_t nb = nb32;
  const uint64_t need_slab = afm_core_weight_slab_bytes(aid, nb);
  const void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  void* tape_p = nullptr;
  uint64_t tape_b = 0ULL;
  void* sc_p = nullptr;
  uint64_t sc_b = 0ULL;
  void* ws_p = nullptr;
  uint64_t ws_b = 0ULL;
  if (!ffi_align_const_slab_buf(slab, TC2_CACHE_ALIGN, need_slab, &slab_p, &slab_b) ||
      !ffi_align_u8_buf(*scratch_ws, TC2_CACHE_ALIGN, 1ULL, &sc_p, &sc_b) ||
      !ffi_align_u8_buf(*cublas_ws, TC2_CACHE_ALIGN, TC2_CUBLAS_WS_BYTES, &ws_p, &ws_b) ||
      (tape_out && !ffi_align_u8_buf(**tape_out, TC2_CACHE_ALIGN, 1ULL, &tape_p, &tape_b))) {
    return ffi::Error::InvalidArgument("extra_msa_fwd: workspace/tape/slab buffer alignment or size violation");
  }
  if (ext_token_out && (ext_slot < 0 || static_cast<uint32_t>(ext_slot) >= AFM_EXT_TAPE_MAX_SLOTS)) {
    return ffi::Error::InvalidArgument("extra_msa_fwd: ext_slot out of range");
  }
  const uint32_t eff_preset = save_for_bwd ? static_cast<uint32_t>(preset) : static_cast<uint32_t>(TC2_TAPE_TIER_0_NONE);
  uint64_t need_tape = 0ULL, need_sc = 0ULL;
  const Tc2Status pst = afm_core_extra_msa_plan_sizes_v2(
      aid, L32, nb, eff_preset, static_cast<uint8_t>(opm_first), &need_tape, &need_sc);
  if (pst != TC2_OK) return to_ffi_err(pst, "extra_msa_fwd plan");
  if (sc_b < need_sc ||
      (tape_out && tape_b < need_tape)) {
    return ffi::Error::InvalidArgument("extra_msa_fwd: buffer too small for plan/slab");
  }
  const auto rng = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  if (!check_disjoint_ranges(
          {rng(*z_out), rng(*dev_err_flag_out),
           tape_out ? rng(**tape_out) : MemRange{nullptr, 0ULL},
           ext_token_out ? MemRange{(*ext_token_out)->typed_data(), sizeof(uint64_t)} : MemRange{nullptr, 0ULL},
           rng(*scratch_ws), rng(*cublas_ws)},
          {rng(z_in), rng(seq_mask_u8), rng(extra_msa_mask_u8), rng(slab),
           use_dropout ? rng(keep_extra_pair_u8) : MemRange{nullptr, 0ULL},
           use_dropout ? rng(pair_kr_f32) : MemRange{nullptr, 0ULL}})) {
    return ffi::Error::InvalidArgument("extra_msa_fwd: writable/input range overlap");
  }
  AfmExtraMsaFwdArgs args{};
  args.z_in = z_in.typed_data();
  args.seq_mask_u8 = seq_mask_u8.typed_data();
  args.extra_msa_mask_u8 = extra_msa_mask_u8.typed_data();
  args.slab = slab_p;
  args.slab_bytes = need_slab;
  args.keep_extra_pair_u8 = use_dropout ? keep_extra_pair_u8.typed_data() : nullptr;
  args.pair_kr_f32 = use_dropout ? pair_kr_f32.typed_data() : nullptr;
  args.z_out = z_out->typed_data();
  args.dev_err_flag_out = dev_err_flag_out->typed_data();
  args.tape_out = tape_p;
  args.tape_bytes = tape_b;
  args.scratch_ws = sc_p;
  args.scratch_bytes = sc_b;
  args.cublas_ws = ws_p;
  args.cublas_ws_bytes = ws_b;
  args.arch_id = aid;
  args.L = L32;
  args.N_extra_msa = Ne32;
  args.num_blocks = nb;
  args.preset = eff_preset;
  args.eps_tm_in = eps_tm_in;
  args.eps_tm_out = eps_tm_out;
  args.eps_ta = eps_ta;
  args.eps_pt = eps_pt;
  args.use_dropout = use_dropout ? 1u : 0u;
  args.save_for_bwd = save_for_bwd ? 1u : 0u;
  args.use_bf16_opm_denom = use_bf16_opm_denom ? 1u : 0u;
  args.opm_not_first = opm_first ? 0u : 1u;
  if (ext_token_out) {
    return to_ffi_err(
        afm_core_extra_msa_fwd_ext(
            to_stream_handle(stream), &args, ext_slot, ext_epoch, (*ext_token_out)->typed_data()),
        "afm_core_extra_msa_fwd_ext");
  }
  return to_ffi_err(
      afm_core_extra_msa_fwd(to_stream_handle(stream), &args),
      "afm_core_extra_msa_fwd");
}

static ffi::Error ExtraMsaFwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z_in, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> extra_msa_mask_u8, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_extra_pair_u8, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset, int32_t use_dropout,
    int32_t use_bf16_opm_denom, int32_t opm_first,
    float eps_tm_in, float eps_tm_out, float eps_ta, float eps_pt,
    ffi::ResultBuffer<ffi::BF16> z_out, ffi::ResultBuffer<ffi::U32> dev_err_flag_out,
    ffi::ResultBuffer<ffi::U8> tape_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return ExtraMsaFwdCommon(
      stream, true, z_in, seq_mask_u8, extra_msa_mask_u8, slab, keep_extra_pair_u8, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, use_bf16_opm_denom, opm_first,
      eps_tm_in, eps_tm_out, eps_ta, eps_pt,
      z_out, dev_err_flag_out, &tape_out, nullptr, 0, 0ULL, scratch_ws, cublas_ws);
}

static ffi::Error ExtraMsaFwdExtImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z_in, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> extra_msa_mask_u8, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_extra_pair_u8, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset, int32_t use_dropout,
    int32_t use_bf16_opm_denom, int32_t opm_first,
    float eps_tm_in, float eps_tm_out, float eps_ta, float eps_pt,
    int32_t ext_slot, int32_t ext_epoch_lo, int32_t ext_epoch_hi,
    ffi::ResultBuffer<ffi::BF16> z_out, ffi::ResultBuffer<ffi::U32> dev_err_flag_out,
    ffi::ResultBuffer<ffi::U64> token_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return ExtraMsaFwdCommon(
      stream, true, z_in, seq_mask_u8, extra_msa_mask_u8, slab, keep_extra_pair_u8, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, use_bf16_opm_denom, opm_first,
      eps_tm_in, eps_tm_out, eps_ta, eps_pt,
      z_out, dev_err_flag_out, nullptr, &token_out, ext_slot,
      pack_epoch_u64(ext_epoch_lo, ext_epoch_hi), scratch_ws, cublas_ws);
}

static ffi::Error ExtraMsaFwdNoSaveImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z_in, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> extra_msa_mask_u8, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_extra_pair_u8, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset, int32_t use_dropout,
    int32_t use_bf16_opm_denom, int32_t opm_first,
    float eps_tm_in, float eps_tm_out, float eps_ta, float eps_pt,
    ffi::ResultBuffer<ffi::BF16> z_out, ffi::ResultBuffer<ffi::U32> dev_err_flag_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return ExtraMsaFwdCommon(
      stream, false, z_in, seq_mask_u8, extra_msa_mask_u8, slab, keep_extra_pair_u8, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, use_bf16_opm_denom, opm_first,
      eps_tm_in, eps_tm_out, eps_ta, eps_pt,
      z_out, dev_err_flag_out, nullptr, nullptr, 0, 0ULL, scratch_ws, cublas_ws);
}

static ffi::Error ExtraMsaBwdCommon(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> dz_out, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> extra_msa_mask_u8, ffi::Buffer<ffi::U8> slab,
    const ffi::Buffer<ffi::U8>* tape_in,
    const ffi::Buffer<ffi::U64>* ext_token_in,
    int32_t ext_slot,
    uint64_t ext_epoch,
    ffi::Buffer<ffi::U32> dev_err_flag_in,
    ffi::Buffer<ffi::U8> keep_extra_pair_u8, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset, int32_t use_dropout,
    int32_t use_bf16_opm_denom, int32_t opm_first,
    float eps_tm_in, float eps_tm_out, float eps_ta, float eps_pt,
    ffi::ResultBuffer<ffi::BF16> dz_in, ffi::ResultBuffer<ffi::U32> dev_err_flag_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (opm_first < 0 || opm_first > 1) {
    return ffi::Error::InvalidArgument("extra_msa_bwd: opm_first must be 0 or 1");
  }
  if (dz_out.dimensions().size() != 3 || dz_out.dimensions()[0] <= 0 || dz_out.dimensions()[0] > 2048 ||
      dz_out.dimensions()[0] != dz_out.dimensions()[1] || dz_out.dimensions()[2] != 128 ||
      num_blocks <= 0 || num_blocks > static_cast<int32_t>(TC2_MAX_EXTRA_MSA_BLOCKS) ||
      extra_msa_mask_u8.dimensions().size() != 2 || extra_msa_mask_u8.dimensions()[0] <= 0 ||
      extra_msa_mask_u8.dimensions()[1] != dz_out.dimensions()[0]) {
    return ffi::Error::InvalidArgument("extra_msa_bwd: shape mismatch");
  }
  const int64_t L64 = dz_out.dimensions()[0];
  const int64_t Ne64 = extra_msa_mask_u8.dimensions()[0];
  uint32_t L32 = 0u, Ne32 = 0u, nb32 = 0u;
  if (!ffi_i64_to_u32(L64, &L32) || !ffi_i64_to_u32(Ne64, &Ne32) || !ffi_i64_to_u32(num_blocks, &nb32) ||
      !check_dims(*dz_in, {L64, L64, 128}) ||
      !check_dims(seq_mask_u8, {L64}) ||
      !check_dims(dev_err_flag_in, {1}) ||
      !check_dims(*dev_err_flag_out, {1}) ||
      (use_dropout && (!check_dims(keep_extra_pair_u8, {num_blocks, 4, L64, 128}) || !check_dims(pair_kr_f32, {1}))) ||
      !ffi_buf_span_ok(dz_out, 2) || !ffi_buf_span_ok(seq_mask_u8, 1) ||
      !ffi_buf_span_ok(extra_msa_mask_u8, 1) ||
      (ext_token_in && (!check_dims(*ext_token_in, {1}) || !ffi_buf_span_ok(*ext_token_in, 8))) ||
      (!tape_in && !ext_token_in) ||
      (tape_in && ext_token_in) ||
      !ffi_buf_span_ok(dev_err_flag_in, 4) ||
      (use_dropout && (!ffi_buf_span_ok(keep_extra_pair_u8, 1) || !ffi_buf_span_ok(pair_kr_f32, 4))) ||
      !ffi_buf_span_ok(*dz_in, 2) || !ffi_buf_span_ok(*dev_err_flag_out, 4)) {
    return ffi::Error::InvalidArgument("extra_msa_bwd: operand shape/span/alignment mismatch");
  }
  const uint32_t aid = static_cast<uint32_t>(arch_id);
  const uint32_t nb = nb32;
  const uint64_t need_slab = afm_core_weight_slab_bytes(aid, nb);
  const void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  const void* tape_p = nullptr;
  uint64_t tape_b = 0ULL;
  void* sc_p = nullptr;
  uint64_t sc_b = 0ULL;
  void* ws_p = nullptr;
  uint64_t ws_b = 0ULL;
  if (!ffi_align_const_slab_buf(slab, TC2_CACHE_ALIGN, need_slab, &slab_p, &slab_b) ||
      (tape_in && !ffi_align_const_u8_buf(*tape_in, TC2_CACHE_ALIGN, 1ULL, &tape_p, &tape_b)) ||
      !ffi_align_u8_buf(*scratch_ws, TC2_CACHE_ALIGN, 1ULL, &sc_p, &sc_b) ||
      !ffi_align_u8_buf(*cublas_ws, TC2_CACHE_ALIGN, TC2_CUBLAS_WS_BYTES, &ws_p, &ws_b)) {
    return ffi::Error::InvalidArgument("extra_msa_bwd: workspace/tape/slab buffer alignment or size violation");
  }
  if (ext_token_in && (ext_slot < 0 || static_cast<uint32_t>(ext_slot) >= AFM_EXT_TAPE_MAX_SLOTS)) {
    return ffi::Error::InvalidArgument("extra_msa_bwd: ext_slot out of range");
  }
  uint64_t need_tape = 0ULL, need_sc = 0ULL;
  const Tc2Status pst = afm_core_extra_msa_plan_sizes_v2(
      aid, L32, nb, static_cast<uint32_t>(preset), static_cast<uint8_t>(opm_first),
      &need_tape, &need_sc);
  if (pst != TC2_OK) return to_ffi_err(pst, "extra_msa_bwd plan");
  if (sc_b < need_sc ||
      (tape_in && tape_b < need_tape)) {
    return ffi::Error::InvalidArgument("extra_msa_bwd: buffer too small for plan/slab");
  }
  const auto rng = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  if (!check_disjoint_ranges(
          {rng(*dz_in), rng(*dev_err_flag_out), rng(*scratch_ws), rng(*cublas_ws)},
          {rng(dz_out), rng(seq_mask_u8), rng(extra_msa_mask_u8), rng(slab),
           tape_in ? rng(*tape_in) : MemRange{nullptr, 0ULL},
           ext_token_in ? MemRange{ext_token_in->typed_data(), sizeof(uint64_t)} : MemRange{nullptr, 0ULL},
           rng(dev_err_flag_in),
           use_dropout ? rng(keep_extra_pair_u8) : MemRange{nullptr, 0ULL},
           use_dropout ? rng(pair_kr_f32) : MemRange{nullptr, 0ULL}})) {
    return ffi::Error::InvalidArgument("extra_msa_bwd: writable/input range overlap");
  }
  AfmExtraMsaBwdArgs args{};
  args.dz_out = dz_out.typed_data();
  args.seq_mask_u8 = seq_mask_u8.typed_data();
  args.extra_msa_mask_u8 = extra_msa_mask_u8.typed_data();
  args.slab = slab_p;
  args.slab_bytes = need_slab;
  args.tape_in = tape_p;
  args.tape_bytes = tape_b;
  args.dev_err_flag_in = dev_err_flag_in.typed_data();
  args.keep_extra_pair_u8 = use_dropout ? keep_extra_pair_u8.typed_data() : nullptr;
  args.pair_kr_f32 = use_dropout ? pair_kr_f32.typed_data() : nullptr;
  args.dz_in = dz_in->typed_data();
  args.dev_err_flag_out = dev_err_flag_out->typed_data();
  args.scratch_ws = sc_p;
  args.scratch_bytes = sc_b;
  args.cublas_ws = ws_p;
  args.cublas_ws_bytes = ws_b;
  args.arch_id = aid;
  args.L = L32;
  args.N_extra_msa = Ne32;
  args.num_blocks = nb;
  args.preset = static_cast<uint32_t>(preset);
  args.eps_tm_in = eps_tm_in;
  args.eps_tm_out = eps_tm_out;
  args.eps_ta = eps_ta;
  args.eps_pt = eps_pt;
  args.use_dropout = use_dropout ? 1u : 0u;
  args.use_bf16_opm_denom = use_bf16_opm_denom ? 1u : 0u;
  args.opm_not_first = opm_first ? 0u : 1u;
  if (ext_token_in) {
    return to_ffi_err(
        afm_core_extra_msa_bwd_ext(
            to_stream_handle(stream), &args, ext_slot, ext_epoch, ext_token_in->typed_data()),
        "afm_core_extra_msa_bwd_ext");
  }
  return to_ffi_err(
      afm_core_extra_msa_bwd(to_stream_handle(stream), &args),
      "afm_core_extra_msa_bwd");
}

static ffi::Error ExtraMsaBwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> dz_out, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> extra_msa_mask_u8, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> tape_in, ffi::Buffer<ffi::U32> dev_err_flag_in,
    ffi::Buffer<ffi::U8> keep_extra_pair_u8, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset, int32_t use_dropout,
    int32_t use_bf16_opm_denom, int32_t opm_first,
    float eps_tm_in, float eps_tm_out, float eps_ta, float eps_pt,
    ffi::ResultBuffer<ffi::BF16> dz_in, ffi::ResultBuffer<ffi::U32> dev_err_flag_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return ExtraMsaBwdCommon(
      stream, dz_out, seq_mask_u8, extra_msa_mask_u8, slab, &tape_in, nullptr, 0, 0ULL,
      dev_err_flag_in, keep_extra_pair_u8, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, use_bf16_opm_denom, opm_first,
      eps_tm_in, eps_tm_out, eps_ta, eps_pt,
      dz_in, dev_err_flag_out, scratch_ws, cublas_ws);
}

static ffi::Error ExtraMsaBwdExtImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> dz_out, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> extra_msa_mask_u8, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U64> token_in, ffi::Buffer<ffi::U32> dev_err_flag_in,
    ffi::Buffer<ffi::U8> keep_extra_pair_u8, ffi::Buffer<ffi::F32> pair_kr_f32,
    int32_t arch_id, int32_t num_blocks, int32_t preset, int32_t use_dropout,
    int32_t use_bf16_opm_denom, int32_t opm_first,
    float eps_tm_in, float eps_tm_out, float eps_ta, float eps_pt,
    int32_t ext_slot, int32_t ext_epoch_lo, int32_t ext_epoch_hi,
    ffi::ResultBuffer<ffi::BF16> dz_in, ffi::ResultBuffer<ffi::U32> dev_err_flag_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return ExtraMsaBwdCommon(
      stream, dz_out, seq_mask_u8, extra_msa_mask_u8, slab, nullptr, &token_in,
      ext_slot, pack_epoch_u64(ext_epoch_lo, ext_epoch_hi),
      dev_err_flag_in, keep_extra_pair_u8, pair_kr_f32,
      arch_id, num_blocks, preset, use_dropout, use_bf16_opm_denom, opm_first,
      eps_tm_in, eps_tm_out, eps_ta, eps_pt,
      dz_in, dev_err_flag_out, scratch_ws, cublas_ws);
}

// ---------------------------------------------------------------------------
// W3C-2: StructureModule + packed FP32 IPA XLA FFI handlers
// ---------------------------------------------------------------------------
static ffi::Error PackSmSlabImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> single_ln_s, ffi::Buffer<ffi::F32> single_ln_o,
    ffi::Buffer<ffi::F32> init_proj_w, ffi::Buffer<ffi::F32> init_proj_b,
    ffi::Buffer<ffi::F32> pair_ln_s, ffi::Buffer<ffi::F32> pair_ln_o,
    ffi::Buffer<ffi::F32> attn2d_w, ffi::Buffer<ffi::F32> attn2d_b,
    ffi::Buffer<ffi::F32> raw_pt_w,
    ffi::Buffer<ffi::F32> q_sc_w, ffi::Buffer<ffi::F32> k_sc_w, ffi::Buffer<ffi::F32> v_sc_w,
    ffi::Buffer<ffi::F32> q_pt_w, ffi::Buffer<ffi::F32> q_pt_b,
    ffi::Buffer<ffi::F32> k_pt_w, ffi::Buffer<ffi::F32> k_pt_b,
    ffi::Buffer<ffi::F32> v_pt_w, ffi::Buffer<ffi::F32> v_pt_b,
    ffi::Buffer<ffi::F32> out_proj_w, ffi::Buffer<ffi::F32> out_proj_b,
    ffi::Buffer<ffi::F32> attn_ln_s, ffi::Buffer<ffi::F32> attn_ln_o,
    ffi::Buffer<ffi::F32> trans_w0, ffi::Buffer<ffi::F32> trans_b0,
    ffi::Buffer<ffi::F32> trans_w1, ffi::Buffer<ffi::F32> trans_b1,
    ffi::Buffer<ffi::F32> trans_w2, ffi::Buffer<ffi::F32> trans_b2,
    ffi::Buffer<ffi::F32> trans_ln_s, ffi::Buffer<ffi::F32> trans_ln_o,
    ffi::Buffer<ffi::F32> quat_w, ffi::Buffer<ffi::F32> quat_b,
    ffi::Buffer<ffi::F32> sc_in0_w, ffi::Buffer<ffi::F32> sc_in0_b,
    ffi::Buffer<ffi::F32> sc_in1_w, ffi::Buffer<ffi::F32> sc_in1_b,
    ffi::Buffer<ffi::F32> sc_r1a_w, ffi::Buffer<ffi::F32> sc_r1a_b,
    ffi::Buffer<ffi::F32> sc_r1b_w, ffi::Buffer<ffi::F32> sc_r1b_b,
    ffi::Buffer<ffi::F32> sc_r2a_w, ffi::Buffer<ffi::F32> sc_r2a_b,
    ffi::Buffer<ffi::F32> sc_r2b_w, ffi::Buffer<ffi::F32> sc_r2b_b,
    ffi::Buffer<ffi::F32> sc_ang_w, ffi::Buffer<ffi::F32> sc_ang_b,
    ffi::Buffer<ffi::F32> q_sc_b, ffi::Buffer<ffi::F32> k_sc_b, ffi::Buffer<ffi::F32> v_sc_b,
    int32_t has_scalar_bias,
    ffi::ResultBuffer<ffi::U8> out_slab) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (has_scalar_bias < 0 || has_scalar_bias > 1) {
    return ffi::Error::InvalidArgument("pack_sm: has_scalar_bias must be 0 or 1");
  }
  const auto chk_f = [](const auto& b, std::initializer_list<int64_t> expected) {
    return check_dims(b, expected) && ffi_buf_span_ok(b, 4);
  };
  if (!chk_f(single_ln_s, {384}) || !chk_f(single_ln_o, {384}) ||
      !chk_f(init_proj_w, {384, 384}) || !chk_f(init_proj_b, {384}) ||
      !chk_f(pair_ln_s, {128}) || !chk_f(pair_ln_o, {128}) ||
      !chk_f(attn2d_w, {128, 12}) || !chk_f(attn2d_b, {12}) ||
      !chk_f(raw_pt_w, {12}) ||
      !chk_f(q_sc_w, {384, 12, 16}) || !chk_f(k_sc_w, {384, 12, 16}) || !chk_f(v_sc_w, {384, 12, 16}) ||
      !chk_f(q_pt_w, {384, 12, 12}) || !chk_f(q_pt_b, {12, 12}) ||
      !chk_f(k_pt_w, {384, 12, 12}) || !chk_f(k_pt_b, {12, 12}) ||
      !chk_f(v_pt_w, {384, 12, 24}) || !chk_f(v_pt_b, {12, 24}) ||
      !chk_f(out_proj_w, {2112, 384}) || !chk_f(out_proj_b, {384}) ||
      !chk_f(attn_ln_s, {384}) || !chk_f(attn_ln_o, {384}) ||
      !chk_f(trans_w0, {384, 384}) || !chk_f(trans_b0, {384}) ||
      !chk_f(trans_w1, {384, 384}) || !chk_f(trans_b1, {384}) ||
      !chk_f(trans_w2, {384, 384}) || !chk_f(trans_b2, {384}) ||
      !chk_f(trans_ln_s, {384}) || !chk_f(trans_ln_o, {384}) ||
      !chk_f(quat_w, {384, 6}) || !chk_f(quat_b, {6}) ||
      !chk_f(sc_in0_w, {384, 128}) || !chk_f(sc_in0_b, {128}) ||
      !chk_f(sc_in1_w, {384, 128}) || !chk_f(sc_in1_b, {128}) ||
      !chk_f(sc_r1a_w, {128, 128}) || !chk_f(sc_r1a_b, {128}) ||
      !chk_f(sc_r1b_w, {128, 128}) || !chk_f(sc_r1b_b, {128}) ||
      !chk_f(sc_r2a_w, {128, 128}) || !chk_f(sc_r2a_b, {128}) ||
      !chk_f(sc_r2b_w, {128, 128}) || !chk_f(sc_r2b_b, {128}) ||
      !chk_f(sc_ang_w, {128, 14}) || !chk_f(sc_ang_b, {14}) ||
      (has_scalar_bias && (!chk_f(q_sc_b, {192}) || !chk_f(k_sc_b, {192}) || !chk_f(v_sc_b, {192})))) {
    return ffi::Error::InvalidArgument("pack_sm: parameter shape/span/alignment mismatch");
  }
  uint64_t need_slab = 0ULL;
  const Tc2Status qst = afm_core_sm_weight_slab_bytes(&need_slab);
  if (qst != TC2_OK) return to_ffi_err(qst, "pack_sm query_sizes");
  void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  if (out_slab->dimensions().size() != 1 ||
      !ffi_align_slab_buf(*out_slab, TC2_CACHE_ALIGN, need_slab, &slab_p, &slab_b)) {
    return ffi::Error::InvalidArgument("pack_sm: out_slab size/alignment mismatch");
  }
  const uint64_t out_bytes = static_cast<uint64_t>(out_slab->size_bytes());
  const auto ro = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  if (!check_disjoint_ranges(
          {{out_slab->typed_data(), out_bytes}},
          {ro(single_ln_s), ro(single_ln_o), ro(init_proj_w), ro(init_proj_b),
           ro(pair_ln_s), ro(pair_ln_o), ro(attn2d_w), ro(attn2d_b), ro(raw_pt_w),
           ro(q_sc_w), ro(k_sc_w), ro(v_sc_w),
           ro(q_pt_w), ro(q_pt_b), ro(k_pt_w), ro(k_pt_b), ro(v_pt_w), ro(v_pt_b),
           ro(out_proj_w), ro(out_proj_b), ro(attn_ln_s), ro(attn_ln_o),
           ro(trans_w0), ro(trans_b0), ro(trans_w1), ro(trans_b1), ro(trans_w2), ro(trans_b2),
           ro(trans_ln_s), ro(trans_ln_o), ro(quat_w), ro(quat_b),
           ro(sc_in0_w), ro(sc_in0_b), ro(sc_in1_w), ro(sc_in1_b),
           ro(sc_r1a_w), ro(sc_r1a_b), ro(sc_r1b_w), ro(sc_r1b_b),
           ro(sc_r2a_w), ro(sc_r2a_b), ro(sc_r2b_w), ro(sc_r2b_b),
           ro(sc_ang_w), ro(sc_ang_b),
           has_scalar_bias ? ro(q_sc_b) : MemRange{nullptr, 0ULL},
           has_scalar_bias ? ro(k_sc_b) : MemRange{nullptr, 0ULL},
           has_scalar_bias ? ro(v_sc_b) : MemRange{nullptr, 0ULL}})) {
    return ffi::Error::InvalidArgument("pack_sm: out_slab overlaps input buffer");
  }
  AfmSmSlabPackArgs args{};
  args.single_ln_scale = single_ln_s.typed_data();
  args.single_ln_offset = single_ln_o.typed_data();
  args.init_proj_w = init_proj_w.typed_data();
  args.init_proj_b = init_proj_b.typed_data();
  args.pair_ln_scale = pair_ln_s.typed_data();
  args.pair_ln_offset = pair_ln_o.typed_data();
  args.attn2d_w = attn2d_w.typed_data();
  args.attn2d_b = attn2d_b.typed_data();
  args.raw_point_weights = raw_pt_w.typed_data();
  args.q_scalar_w = q_sc_w.typed_data();
  args.k_scalar_w = k_sc_w.typed_data();
  args.v_scalar_w = v_sc_w.typed_data();
  args.q_scalar_b = has_scalar_bias ? q_sc_b.typed_data() : nullptr;
  args.k_scalar_b = has_scalar_bias ? k_sc_b.typed_data() : nullptr;
  args.v_scalar_b = has_scalar_bias ? v_sc_b.typed_data() : nullptr;
  args.q_point_w = q_pt_w.typed_data();
  args.q_point_b = q_pt_b.typed_data();
  args.k_point_w = k_pt_w.typed_data();
  args.k_point_b = k_pt_b.typed_data();
  args.v_point_w = v_pt_w.typed_data();
  args.v_point_b = v_pt_b.typed_data();
  args.out_proj_w = out_proj_w.typed_data();
  args.out_proj_b = out_proj_b.typed_data();
  args.attn_ln_scale = attn_ln_s.typed_data();
  args.attn_ln_offset = attn_ln_o.typed_data();
  args.trans_w[0] = trans_w0.typed_data(); args.trans_b[0] = trans_b0.typed_data();
  args.trans_w[1] = trans_w1.typed_data(); args.trans_b[1] = trans_b1.typed_data();
  args.trans_w[2] = trans_w2.typed_data(); args.trans_b[2] = trans_b2.typed_data();
  args.trans_ln_scale = trans_ln_s.typed_data();
  args.trans_ln_offset = trans_ln_o.typed_data();
  args.quat_w = quat_w.typed_data();
  args.quat_b = quat_b.typed_data();
  args.sc_in0_w = sc_in0_w.typed_data(); args.sc_in0_b = sc_in0_b.typed_data();
  args.sc_in1_w = sc_in1_w.typed_data(); args.sc_in1_b = sc_in1_b.typed_data();
  args.sc_r1a_w = sc_r1a_w.typed_data(); args.sc_r1a_b = sc_r1a_b.typed_data();
  args.sc_r1b_w = sc_r1b_w.typed_data(); args.sc_r1b_b = sc_r1b_b.typed_data();
  args.sc_r2a_w = sc_r2a_w.typed_data(); args.sc_r2a_b = sc_r2a_b.typed_data();
  args.sc_r2b_w = sc_r2b_w.typed_data(); args.sc_r2b_b = sc_r2b_b.typed_data();
  args.sc_ang_w = sc_ang_w.typed_data(); args.sc_ang_b = sc_ang_b.typed_data();
  args.out_slab = slab_p;
  args.out_slab_bytes = need_slab;
  return to_ffi_err(
      afm_core_pack_sm_slab(to_stream_handle(stream), &args),
      "afm_core_pack_sm_slab");
}

static ffi::Error SmFwdCommon(
    cudaStream_t stream,
    bool save_for_bwd,
    ffi::Buffer<ffi::F32> single_in, ffi::Buffer<ffi::F32> pair_in,
    ffi::Buffer<ffi::S32> aatype_i32, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::F32> init_rigid_in,
    ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_sm_u8, ffi::Buffer<ffi::F32> sm_kr_f32,
    int32_t num_layers, int32_t use_dropout, int32_t stop_rot_gradient,
    int32_t rec0_bb_only, int32_t has_init_rigid, int32_t use_tf32_gemm,
    int32_t has_scalar_bias,
    float eps, float position_scale,
    ffi::ResultBuffer<ffi::F32> traj_out,
    ffi::ResultBuffer<ffi::F32> atom14_out,
    ffi::ResultBuffer<ffi::F32> atom37_out,
    ffi::ResultBuffer<ffi::F32> angles_out,
    ffi::ResultBuffer<ffi::F32> act_out,
    ffi::ResultBuffer<ffi::U8>* tape_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (single_in.dimensions().size() != 2 || single_in.dimensions()[0] <= 0 ||
      single_in.dimensions()[1] != AFM_SM_C_S ||
      num_layers <= 0 || num_layers > static_cast<int32_t>(AFM_SM_MAX_LAYERS)) {
    return ffi::Error::InvalidArgument("sm_fwd: shape mismatch");
  }
  const int64_t L64 = single_in.dimensions()[0];
  const int64_t NL64 = static_cast<int64_t>(num_layers);
  uint32_t L32 = 0u, nl32 = 0u;
  if (L64 > 2048 || !ffi_i64_to_u32(L64, &L32) || !ffi_i64_to_u32(num_layers, &nl32) ||
      !check_dims(pair_in, {L64, L64, AFM_SM_C_Z}) ||
      !check_dims(aatype_i32, {L64}) ||
      !check_dims(seq_mask_u8, {L64}) ||
      (has_init_rigid && !check_dims(init_rigid_in, {L64, 3, 4})) ||
      (use_dropout && (!check_dims(keep_sm_u8, {NL64, 2, L64, AFM_SM_C_S}) || !check_dims(sm_kr_f32, {1}))) ||
      !check_dims(*traj_out, {NL64, L64, 3, 4}) ||
      !check_dims(*atom14_out, {L64, 14, 3}) ||
      !check_dims(*atom37_out, {L64, 37, 3}) ||
      !check_dims(*angles_out, {L64, 7, 2}) ||
      !check_dims(*act_out, {L64, AFM_SM_C_S}) ||
      !ffi_buf_span_ok(single_in, 4) || !ffi_buf_span_ok(pair_in, 4) ||
      !ffi_buf_span_ok(aatype_i32, 4) || !ffi_buf_span_ok(seq_mask_u8, 1) ||
      (has_init_rigid && !ffi_buf_span_ok(init_rigid_in, 4)) ||
      (use_dropout && (!ffi_buf_span_ok(keep_sm_u8, 1) || !ffi_buf_span_ok(sm_kr_f32, 4))) ||
      !ffi_buf_span_ok(*traj_out, 4) || !ffi_buf_span_ok(*atom14_out, 4) ||
      !ffi_buf_span_ok(*atom37_out, 4) || !ffi_buf_span_ok(*angles_out, 4) ||
      !ffi_buf_span_ok(*act_out, 4)) {
    return ffi::Error::InvalidArgument("sm_fwd: operand shape/span/alignment mismatch");
  }
  uint64_t need_slab = 0ULL;
  const Tc2Status qst = afm_core_sm_weight_slab_bytes(&need_slab);
  if (qst != TC2_OK) return to_ffi_err(qst, "sm_fwd query_sizes");
  const void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  void* tape_p = nullptr;
  uint64_t tape_b = 0ULL;
  void* sc_p = nullptr;
  uint64_t sc_b = 0ULL;
  void* ws_p = nullptr;
  uint64_t ws_b = 0ULL;
  if (!ffi_align_const_slab_buf(slab, TC2_CACHE_ALIGN, need_slab, &slab_p, &slab_b) ||
      !ffi_align_u8_buf(*scratch_ws, TC2_CACHE_ALIGN, 1ULL, &sc_p, &sc_b) ||
      !ffi_align_u8_buf(*cublas_ws, TC2_CACHE_ALIGN, TC2_CUBLAS_WS_BYTES, &ws_p, &ws_b) ||
      (tape_out && !ffi_align_u8_buf(**tape_out, TC2_CACHE_ALIGN, 1ULL, &tape_p, &tape_b))) {
    return ffi::Error::InvalidArgument("sm_fwd: workspace/tape/slab buffer alignment or size violation");
  }
  const auto rng = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  if (!check_disjoint_ranges(
          {rng(*traj_out), rng(*atom14_out), rng(*atom37_out), rng(*angles_out), rng(*act_out),
           tape_out ? rng(**tape_out) : MemRange{nullptr, 0ULL},
           rng(*scratch_ws), rng(*cublas_ws)},
          {rng(single_in), rng(pair_in), rng(aatype_i32), rng(seq_mask_u8),
           has_init_rigid ? rng(init_rigid_in) : MemRange{nullptr, 0ULL},
           rng(slab),
           use_dropout ? rng(keep_sm_u8) : MemRange{nullptr, 0ULL},
           use_dropout ? rng(sm_kr_f32) : MemRange{nullptr, 0ULL}})) {
    return ffi::Error::InvalidArgument("sm_fwd: writable/input range overlap");
  }
  AfmSmFwdArgs args{};
  args.single_in = single_in.typed_data();
  args.pair_in = pair_in.typed_data();
  args.aatype_i32 = aatype_i32.typed_data();
  args.seq_mask_u8 = seq_mask_u8.typed_data();
  args.init_rigid_in = has_init_rigid ? init_rigid_in.typed_data() : nullptr;
  args.slab = slab_p;
  args.slab_bytes = need_slab;
  args.keep_sm_u8 = use_dropout ? keep_sm_u8.typed_data() : nullptr;
  args.sm_kr_f32 = use_dropout ? sm_kr_f32.typed_data() : nullptr;
  args.traj_out = traj_out->typed_data();
  args.atom14_out = atom14_out->typed_data();
  args.atom37_out = atom37_out->typed_data();
  args.angles_out = angles_out->typed_data();
  args.act_out = act_out->typed_data();
  args.tape_out = tape_p;
  args.tape_bytes = tape_b;
  args.scratch_ws = sc_p;
  args.scratch_bytes = sc_b;
  args.cublas_ws = ws_p;
  args.cublas_ws_bytes = ws_b;
  args.L = L32;
  args.num_layers = nl32;
  args.eps = eps;
  args.position_scale = position_scale;
  args.use_dropout = use_dropout ? 1u : 0u;
  args.stop_rot_gradient = stop_rot_gradient ? 1u : 0u;
  args.rec0_bb_only = rec0_bb_only ? 1u : 0u;
  args.has_init_rigid = has_init_rigid ? 1u : 0u;
  args.save_for_bwd = save_for_bwd ? 1u : 0u;
  args.use_tf32_gemm = use_tf32_gemm ? 1u : 0u;
  args.has_scalar_bias = has_scalar_bias ? 1u : 0u;
  return to_ffi_err(afm_core_sm_fwd(to_stream_handle(stream), &args), "afm_core_sm_fwd");
}

static ffi::Error SmFwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> single_in, ffi::Buffer<ffi::F32> pair_in,
    ffi::Buffer<ffi::S32> aatype_i32, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::F32> init_rigid_in, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_sm_u8, ffi::Buffer<ffi::F32> sm_kr_f32,
    int32_t num_layers, int32_t use_dropout, int32_t stop_rot_gradient,
    int32_t rec0_bb_only, int32_t has_init_rigid, int32_t use_tf32_gemm,
    int32_t has_scalar_bias,
    float eps, float position_scale,
    ffi::ResultBuffer<ffi::F32> traj_out, ffi::ResultBuffer<ffi::F32> atom14_out,
    ffi::ResultBuffer<ffi::F32> atom37_out, ffi::ResultBuffer<ffi::F32> angles_out,
    ffi::ResultBuffer<ffi::F32> act_out, ffi::ResultBuffer<ffi::U8> tape_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return SmFwdCommon(
      stream, true, single_in, pair_in, aatype_i32, seq_mask_u8, init_rigid_in, slab,
      keep_sm_u8, sm_kr_f32, num_layers, use_dropout, stop_rot_gradient, rec0_bb_only,
      has_init_rigid, use_tf32_gemm, has_scalar_bias, eps, position_scale,
      traj_out, atom14_out, atom37_out, angles_out, act_out, &tape_out, scratch_ws, cublas_ws);
}

static ffi::Error SmFwdNoSaveImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> single_in, ffi::Buffer<ffi::F32> pair_in,
    ffi::Buffer<ffi::S32> aatype_i32, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::F32> init_rigid_in, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> keep_sm_u8, ffi::Buffer<ffi::F32> sm_kr_f32,
    int32_t num_layers, int32_t use_dropout, int32_t stop_rot_gradient,
    int32_t rec0_bb_only, int32_t has_init_rigid, int32_t use_tf32_gemm,
    int32_t has_scalar_bias,
    float eps, float position_scale,
    ffi::ResultBuffer<ffi::F32> traj_out, ffi::ResultBuffer<ffi::F32> atom14_out,
    ffi::ResultBuffer<ffi::F32> atom37_out, ffi::ResultBuffer<ffi::F32> angles_out,
    ffi::ResultBuffer<ffi::F32> act_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws, ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  return SmFwdCommon(
      stream, false, single_in, pair_in, aatype_i32, seq_mask_u8, init_rigid_in, slab,
      keep_sm_u8, sm_kr_f32, num_layers, use_dropout, stop_rot_gradient, rec0_bb_only,
      has_init_rigid, use_tf32_gemm, has_scalar_bias, eps, position_scale,
      traj_out, atom14_out, atom37_out, angles_out, act_out, nullptr, scratch_ws, cublas_ws);
}

static ffi::Error SmBwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> single_in, ffi::Buffer<ffi::F32> pair_in,
    ffi::Buffer<ffi::S32> aatype_i32, ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::F32> init_rigid_in, ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> tape_in,
    ffi::Buffer<ffi::U8> keep_sm_u8, ffi::Buffer<ffi::F32> sm_kr_f32,
    ffi::Buffer<ffi::F32> d_traj_in, ffi::Buffer<ffi::F32> d_atom14_in,
    ffi::Buffer<ffi::F32> d_atom37_in, ffi::Buffer<ffi::F32> d_angles_in,
    ffi::Buffer<ffi::F32> d_act_in,
    int32_t num_layers, int32_t use_dropout, int32_t stop_rot_gradient,
    int32_t rec0_bb_only, int32_t has_init_rigid, int32_t use_tf32_gemm,
    int32_t has_scalar_bias,
    float eps, float position_scale,
    ffi::ResultBuffer<ffi::F32> d_single_out,
    ffi::ResultBuffer<ffi::F32> d_pair_out,
    ffi::ResultBuffer<ffi::U8> scratch_ws,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (single_in.dimensions().size() != 2 || single_in.dimensions()[0] <= 0 ||
      single_in.dimensions()[1] != AFM_SM_C_S ||
      num_layers <= 0 || num_layers > static_cast<int32_t>(AFM_SM_MAX_LAYERS)) {
    return ffi::Error::InvalidArgument("sm_bwd: shape mismatch");
  }
  const int64_t L64 = single_in.dimensions()[0];
  const int64_t NL64 = static_cast<int64_t>(num_layers);
  uint32_t L32 = 0u, nl32 = 0u;
  if (L64 > 2048 || !ffi_i64_to_u32(L64, &L32) || !ffi_i64_to_u32(num_layers, &nl32) ||
      !check_dims(pair_in, {L64, L64, AFM_SM_C_Z}) ||
      !check_dims(aatype_i32, {L64}) ||
      !check_dims(seq_mask_u8, {L64}) ||
      (has_init_rigid && !check_dims(init_rigid_in, {L64, 3, 4})) ||
      (use_dropout && (!check_dims(keep_sm_u8, {NL64, 2, L64, AFM_SM_C_S}) || !check_dims(sm_kr_f32, {1}))) ||
      !check_dims(d_traj_in, {NL64, L64, 3, 4}) ||
      !check_dims(d_atom14_in, {L64, 14, 3}) ||
      !check_dims(d_atom37_in, {L64, 37, 3}) ||
      !check_dims(d_angles_in, {L64, 7, 2}) ||
      !check_dims(d_act_in, {L64, AFM_SM_C_S}) ||
      !check_dims(*d_single_out, {L64, AFM_SM_C_S}) ||
      !check_dims(*d_pair_out, {L64, L64, AFM_SM_C_Z}) ||
      !ffi_buf_span_ok(single_in, 4) || !ffi_buf_span_ok(pair_in, 4) ||
      !ffi_buf_span_ok(aatype_i32, 4) || !ffi_buf_span_ok(seq_mask_u8, 1) ||
      (has_init_rigid && !ffi_buf_span_ok(init_rigid_in, 4)) ||
      (use_dropout && (!ffi_buf_span_ok(keep_sm_u8, 1) || !ffi_buf_span_ok(sm_kr_f32, 4))) ||
      !ffi_buf_span_ok(d_traj_in, 4) || !ffi_buf_span_ok(d_atom14_in, 4) ||
      !ffi_buf_span_ok(d_atom37_in, 4) || !ffi_buf_span_ok(d_angles_in, 4) ||
      !ffi_buf_span_ok(d_act_in, 4) ||
      !ffi_buf_span_ok(*d_single_out, 4) || !ffi_buf_span_ok(*d_pair_out, 4)) {
    return ffi::Error::InvalidArgument("sm_bwd: operand shape/span/alignment mismatch");
  }
  uint64_t need_slab = 0ULL;
  const Tc2Status qst = afm_core_sm_weight_slab_bytes(&need_slab);
  if (qst != TC2_OK) return to_ffi_err(qst, "sm_bwd query_sizes");
  const void* slab_p = nullptr;
  uint64_t slab_b = 0ULL;
  const void* tape_p = nullptr;
  uint64_t tape_b = 0ULL;
  void* sc_p = nullptr;
  uint64_t sc_b = 0ULL;
  void* ws_p = nullptr;
  uint64_t ws_b = 0ULL;
  if (!ffi_align_const_slab_buf(slab, TC2_CACHE_ALIGN, need_slab, &slab_p, &slab_b) ||
      !ffi_align_const_u8_buf(tape_in, TC2_CACHE_ALIGN, 1ULL, &tape_p, &tape_b) ||
      !ffi_align_u8_buf(*scratch_ws, TC2_CACHE_ALIGN, 1ULL, &sc_p, &sc_b) ||
      !ffi_align_u8_buf(*cublas_ws, TC2_CACHE_ALIGN, TC2_CUBLAS_WS_BYTES, &ws_p, &ws_b)) {
    return ffi::Error::InvalidArgument("sm_bwd: workspace/tape/slab buffer alignment or size violation");
  }
  const auto rng = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  if (!check_disjoint_ranges(
          {rng(*d_single_out), rng(*d_pair_out), rng(*scratch_ws), rng(*cublas_ws)},
          {rng(single_in), rng(pair_in), rng(aatype_i32), rng(seq_mask_u8),
           has_init_rigid ? rng(init_rigid_in) : MemRange{nullptr, 0ULL},
           rng(slab), rng(tape_in),
           use_dropout ? rng(keep_sm_u8) : MemRange{nullptr, 0ULL},
           use_dropout ? rng(sm_kr_f32) : MemRange{nullptr, 0ULL},
           rng(d_traj_in), rng(d_atom14_in), rng(d_atom37_in), rng(d_angles_in), rng(d_act_in)})) {
    return ffi::Error::InvalidArgument("sm_bwd: writable/input range overlap");
  }
  AfmSmBwdArgs args{};
  args.single_in = single_in.typed_data();
  args.pair_in = pair_in.typed_data();
  args.aatype_i32 = aatype_i32.typed_data();
  args.seq_mask_u8 = seq_mask_u8.typed_data();
  args.init_rigid_in = has_init_rigid ? init_rigid_in.typed_data() : nullptr;
  args.slab = slab_p;
  args.slab_bytes = need_slab;
  args.tape_in = tape_p;
  args.tape_bytes = tape_b;
  args.keep_sm_u8 = use_dropout ? keep_sm_u8.typed_data() : nullptr;
  args.sm_kr_f32 = use_dropout ? sm_kr_f32.typed_data() : nullptr;
  args.d_traj_in = d_traj_in.typed_data();
  args.d_atom14_in = d_atom14_in.typed_data();
  args.d_atom37_in = d_atom37_in.typed_data();
  args.d_angles_in = d_angles_in.typed_data();
  args.d_act_in = d_act_in.typed_data();
  args.d_single_out = d_single_out->typed_data();
  args.d_pair_out = d_pair_out->typed_data();
  args.scratch_ws = sc_p;
  args.scratch_bytes = sc_b;
  args.cublas_ws = ws_p;
  args.cublas_ws_bytes = ws_b;
  args.L = L32;
  args.num_layers = nl32;
  args.eps = eps;
  args.position_scale = position_scale;
  args.use_dropout = use_dropout ? 1u : 0u;
  args.stop_rot_gradient = stop_rot_gradient ? 1u : 0u;
  args.rec0_bb_only = rec0_bb_only ? 1u : 0u;
  args.has_init_rigid = has_init_rigid ? 1u : 0u;
  args.use_tf32_gemm = use_tf32_gemm ? 1u : 0u;
  args.has_scalar_bias = has_scalar_bias ? 1u : 0u;
  return to_ffi_err(afm_core_sm_bwd(to_stream_handle(stream), &args), "afm_core_sm_bwd");
}

static ffi::Error ThreefryEvoImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::U32> root_key,
    ffi::Buffer<ffi::F32> msa_p,
    ffi::Buffer<ffi::F32> pair_p,
    int32_t L, int32_t num_blocks, int32_t c_m, int32_t c_z,
    int32_t opm_first, int32_t write_msa, int32_t write_pair,
    ffi::ResultBuffer<ffi::U32> carry_out,
    ffi::ResultBuffer<ffi::U8> keep_msa_u8,
    ffi::ResultBuffer<ffi::U8> keep_pair_u8) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (L <= 0 || L > 2048 || num_blocks <= 0 || num_blocks > static_cast<int32_t>(TC2_MAX_EVOFORMER_BLOCKS) ||
      c_m <= 0 || c_z <= 0 || (write_msa == 0 && write_pair == 0) ||
      !check_dims(root_key, {2}) || !check_dims(msa_p, {1}) || !check_dims(pair_p, {1}) ||
      !check_dims(*carry_out, {2}) ||
      !ffi_buf_span_ok(root_key, 4) || !ffi_buf_span_ok(msa_p, 4) || !ffi_buf_span_ok(pair_p, 4) ||
      !ffi_buf_span_ok(*carry_out, 4) || !ffi_buf_span_ok(*keep_msa_u8, 1) || !ffi_buf_span_ok(*keep_pair_u8, 1)) {
    return ffi::Error::InvalidArgument("threefry_evo: invalid shape/attr/alignment");
  }
  const uint64_t l_u64 = static_cast<uint64_t>(L);
  uint64_t tmp_elems = 0ULL;
  if ((write_msa != 0 && (!ffi_checked_mul_u64(l_u64, static_cast<uint64_t>(c_m), &tmp_elems) || tmp_elems > UINT32_MAX)) ||
      (write_pair != 0 && (!ffi_checked_mul_u64(l_u64, static_cast<uint64_t>(c_z), &tmp_elems) || tmp_elems > UINT32_MAX))) {
    return ffi::Error::InvalidArgument("threefry_evo: L*C overflows uint32");
  }
  const int64_t l64 = L, nb64 = num_blocks, cm64 = c_m, cz64 = c_z;
  if ((write_msa != 0 && !check_dims(*keep_msa_u8, {nb64, l64, cm64})) ||
      (write_pair != 0 && !check_dims(*keep_pair_u8, {nb64, 4, l64, cz64}))) {
    return ffi::Error::InvalidArgument("threefry_evo: output mask shape mismatch");
  }
  const auto rng = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  if (!check_disjoint_ranges(
          {rng(*carry_out), rng(*keep_msa_u8), rng(*keep_pair_u8)},
          {rng(root_key), rng(msa_p), rng(pair_p)})) {
    return ffi::Error::InvalidArgument("threefry_evo: overlapping buffers");
  }
  const Tc2Status st = afm_core_threefry_evo_masks(
      to_stream_handle(stream), root_key.typed_data(), msa_p.typed_data(), pair_p.typed_data(),
      static_cast<uint32_t>(L), static_cast<uint32_t>(num_blocks),
      static_cast<uint32_t>(c_m), static_cast<uint32_t>(c_z),
      opm_first, write_msa, write_pair,
      carry_out->typed_data(),
      (write_msa != 0) ? keep_msa_u8->typed_data() : nullptr,
      (write_pair != 0) ? keep_pair_u8->typed_data() : nullptr);
  return to_ffi_err(st, "afm_core_threefry_evo_masks");
}

static ffi::Error ThreefryTmplImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::U32> tmpl_key,
    ffi::Buffer<ffi::U32> mono_tmpl_keys,
    ffi::Buffer<ffi::F32> pair_p,
    int32_t L, int32_t num_templates, int32_t num_tmpl_blocks, int32_t c_t,
    int32_t multimer_mode,
    ffi::ResultBuffer<ffi::U8> keep_tmpl_u8) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (L <= 0 || L > 2048 || num_templates <= 0 || num_tmpl_blocks <= 0 || c_t <= 0 ||
      !check_dims(tmpl_key, {2}) || !check_dims(pair_p, {1}) ||
      !ffi_buf_span_ok(tmpl_key, 4) || !ffi_buf_span_ok(mono_tmpl_keys, 4) ||
      !ffi_buf_span_ok(pair_p, 4) || !ffi_buf_span_ok(*keep_tmpl_u8, 1)) {
    return ffi::Error::InvalidArgument("threefry_tmpl: invalid shape/attr/alignment");
  }
  uint64_t tb_u64 = 0ULL, lct_u64 = 0ULL;
  if (!ffi_checked_mul_u64(static_cast<uint64_t>(num_templates), static_cast<uint64_t>(num_tmpl_blocks), &tb_u64) ||
      tb_u64 == 0ULL || tb_u64 > 65535ULL ||
      !ffi_checked_mul_u64(static_cast<uint64_t>(L), static_cast<uint64_t>(c_t), &lct_u64) ||
      lct_u64 > UINT32_MAX) {
    return ffi::Error::InvalidArgument("threefry_tmpl: grid/L*C overflow");
  }
  const int64_t nt64 = num_templates, nb64 = num_tmpl_blocks, l64 = L, ct64 = c_t;
  if ((multimer_mode == 0 && !check_dims(mono_tmpl_keys, {nt64, 2})) ||
      !check_dims(*keep_tmpl_u8, {nt64, nb64, 4, l64, ct64})) {
    return ffi::Error::InvalidArgument("threefry_tmpl: output/mono_keys shape mismatch");
  }
  const auto rng = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  if (!check_disjoint_ranges(
          {rng(*keep_tmpl_u8)},
          {rng(tmpl_key), rng(mono_tmpl_keys), rng(pair_p)})) {
    return ffi::Error::InvalidArgument("threefry_tmpl: overlapping buffers");
  }
  const Tc2Status st = afm_core_threefry_tmpl_masks(
      to_stream_handle(stream), tmpl_key.typed_data(),
      (multimer_mode == 0) ? mono_tmpl_keys.typed_data() : nullptr,
      pair_p.typed_data(),
      static_cast<uint32_t>(L), static_cast<uint32_t>(num_templates),
      static_cast<uint32_t>(num_tmpl_blocks), static_cast<uint32_t>(c_t),
      multimer_mode, keep_tmpl_u8->typed_data());
  return to_ffi_err(st, "afm_core_threefry_tmpl_masks");
}

static ffi::Error ThreefrySmImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::U32> sm_key,
    ffi::Buffer<ffi::F32> sm_p,
    int32_t L, int32_t num_sm_layers, int32_t c_s,
    ffi::ResultBuffer<ffi::U8> keep_sm_u8) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  uint64_t lcs_u64 = 0ULL;
  if (static_cast<uint64_t>(num_sm_layers) > 65535ULL ||
      !ffi_checked_mul_u64(static_cast<uint64_t>(L), static_cast<uint64_t>(c_s), &lcs_u64) ||
      lcs_u64 > UINT32_MAX) {
    return ffi::Error::InvalidArgument("threefry_sm: grid/L*C overflow");
  }
  if (L <= 0 || L > 2048 || num_sm_layers <= 0 || c_s <= 0 ||
      !check_dims(sm_key, {2}) || !check_dims(sm_p, {1}) ||
      !check_dims(*keep_sm_u8, {static_cast<int64_t>(num_sm_layers), 2, static_cast<int64_t>(L), static_cast<int64_t>(c_s)}) ||
      !ffi_buf_span_ok(sm_key, 4) || !ffi_buf_span_ok(sm_p, 4) || !ffi_buf_span_ok(*keep_sm_u8, 1)) {
    return ffi::Error::InvalidArgument("threefry_sm: invalid shape/attr/alignment");
  }
  const auto rng = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  if (!check_disjoint_ranges({rng(*keep_sm_u8)}, {rng(sm_key), rng(sm_p)})) {
    return ffi::Error::InvalidArgument("threefry_sm: overlapping buffers");
  }
  const Tc2Status st = afm_core_threefry_sm_masks(
      to_stream_handle(stream), sm_key.typed_data(), sm_p.typed_data(),
      static_cast<uint32_t>(L), static_cast<uint32_t>(num_sm_layers),
      static_cast<uint32_t>(c_s), keep_sm_u8->typed_data());
  return to_ffi_err(st, "afm_core_threefry_sm_masks");
}

static ffi::Error GenAllMasksThreefryImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::U32> evo_root,
    ffi::Buffer<ffi::U32> sm_root,
    ffi::Buffer<ffi::U32> mono_tmpl_keys,
    ffi::Buffer<ffi::F32> msa_p,
    ffi::Buffer<ffi::F32> pair_p,
    ffi::Buffer<ffi::F32> sm_p,
    int32_t L,
    int32_t num_main_blocks, int32_t num_extra_blocks,
    int32_t num_templates, int32_t num_tmpl_blocks, int32_t num_sm_layers,
    int32_t c_m, int32_t c_z, int32_t c_e, int32_t c_t, int32_t c_s,
    int32_t opm_first, int32_t multimer_mode, int32_t include_af_split, int32_t template_enabled,
    int32_t has_extra_msa, int32_t has_tmpl, int32_t has_sm,
    ffi::ResultBuffer<ffi::U8> keep_main_msa_u8,
    ffi::ResultBuffer<ffi::U8> keep_main_pair_u8,
    ffi::ResultBuffer<ffi::U8> keep_extra_pair_u8,
    ffi::ResultBuffer<ffi::U8> keep_extra_msa_u8,
    ffi::ResultBuffer<ffi::U8> keep_tmpl_u8,
    ffi::ResultBuffer<ffi::U8> keep_sm_u8) {
  if (auto abi_err = check_core_api_version(); abi_err.failure()) return abi_err;
  if (L <= 0 || L > 2048 || num_main_blocks < 0 || num_extra_blocks < 0 ||
      num_templates < 0 || num_tmpl_blocks < 0 || num_sm_layers < 0 ||
      c_m <= 0 || c_z <= 0 ||
      !check_dims(evo_root, {2}) || !check_dims(sm_root, {2}) ||
      !check_dims(msa_p, {1}) || !check_dims(pair_p, {1}) || !check_dims(sm_p, {1}) ||
      !ffi_buf_span_ok(evo_root, 4) || !ffi_buf_span_ok(sm_root, 4) || !ffi_buf_span_ok(mono_tmpl_keys, 4) ||
      !ffi_buf_span_ok(msa_p, 4) || !ffi_buf_span_ok(pair_p, 4) || !ffi_buf_span_ok(sm_p, 4) ||
      !ffi_buf_span_ok(*keep_main_msa_u8, 1) || !ffi_buf_span_ok(*keep_main_pair_u8, 1) ||
      !ffi_buf_span_ok(*keep_extra_pair_u8, 1) || !ffi_buf_span_ok(*keep_extra_msa_u8, 1) ||
      !ffi_buf_span_ok(*keep_tmpl_u8, 1) || !ffi_buf_span_ok(*keep_sm_u8, 1)) {
    return ffi::Error::InvalidArgument("gen_all_masks_threefry: invalid shape/attr/alignment");
  }
  const uint64_t l_u64 = static_cast<uint64_t>(L);
  uint64_t e_tmp = 0ULL, t_cnt = 0ULL, s_main = 0ULL, s_extra = 0ULL, s_tmpl = 0ULL, s_sm = 0ULL;
  const bool main_ok = ffi_checked_mul_u64(l_u64, static_cast<uint64_t>(c_m), &e_tmp) && e_tmp <= UINT32_MAX &&
                       ffi_checked_mul_u64(l_u64, static_cast<uint64_t>(c_z), &e_tmp) && e_tmp <= UINT32_MAX;
  const bool extra_ok = (has_extra_msa == 0) ||
                        (c_e > 0 && ffi_checked_mul_u64(l_u64, static_cast<uint64_t>(c_e), &e_tmp) && e_tmp <= UINT32_MAX);
  const bool tmpl_ok = (has_tmpl == 0) ||
                       (c_t > 0 && ffi_checked_mul_u64(l_u64, static_cast<uint64_t>(c_t), &e_tmp) && e_tmp <= UINT32_MAX &&
                        ffi_checked_mul_u64(static_cast<uint64_t>(num_templates), static_cast<uint64_t>(num_tmpl_blocks), &t_cnt) &&
                        ffi_checked_mul_u64(t_cnt, 4ULL, &s_tmpl));
  const bool sm_ok = (has_sm == 0) ||
                     (c_s > 0 && ffi_checked_mul_u64(l_u64, static_cast<uint64_t>(c_s), &e_tmp) && e_tmp <= UINT32_MAX &&
                      ffi_checked_mul_u64(static_cast<uint64_t>(num_sm_layers), 2ULL, &s_sm));
  if (!main_ok || !extra_ok || !tmpl_ok || !sm_ok ||
      !ffi_checked_mul_u64(static_cast<uint64_t>(num_main_blocks), 5ULL, &s_main) ||
      !ffi_checked_mul_u64(static_cast<uint64_t>(num_extra_blocks), has_extra_msa != 0 ? 5ULL : 4ULL, &s_extra) ||
      s_main > 65535ULL || s_extra > 65535ULL - s_main ||
      s_tmpl > 65535ULL - (s_main + s_extra) ||
      s_sm > 65535ULL - (s_main + s_extra + s_tmpl) ||
      (s_main + s_extra + s_tmpl + s_sm) == 0ULL) {
    return ffi::Error::InvalidArgument("gen_all_masks_threefry: grid/L*C overflow");
  }
  const int64_t l64 = L;
  if ((num_main_blocks > 0 && (!check_dims(*keep_main_msa_u8, {num_main_blocks, l64, c_m}) ||
                               !check_dims(*keep_main_pair_u8, {num_main_blocks, 4, l64, c_z}))) ||
      (num_extra_blocks > 0 && !check_dims(*keep_extra_pair_u8, {num_extra_blocks, 4, l64, c_z})) ||
      (has_extra_msa != 0 && (c_e <= 0 || num_extra_blocks <= 0 || !check_dims(*keep_extra_msa_u8, {num_extra_blocks, l64, c_e}))) ||
      (has_tmpl != 0 && (c_t <= 0 || num_templates <= 0 || num_tmpl_blocks <= 0 || !check_dims(*keep_tmpl_u8, {num_templates, num_tmpl_blocks, 4, l64, c_t}))) ||
      (has_tmpl != 0 && multimer_mode == 0 && !check_dims(mono_tmpl_keys, {num_templates, 2})) ||
      (has_sm != 0 && (c_s <= 0 || num_sm_layers <= 0 || !check_dims(*keep_sm_u8, {num_sm_layers, 2, l64, c_s})))) {
    return ffi::Error::InvalidArgument("gen_all_masks_threefry: output mask shape mismatch");
  }
  const auto rng = [](const auto& b) { return MemRange{b.typed_data(), static_cast<uint64_t>(b.size_bytes())}; };
  if (!check_disjoint_ranges(
          {rng(*keep_main_msa_u8), rng(*keep_main_pair_u8), rng(*keep_extra_pair_u8),
           rng(*keep_extra_msa_u8), rng(*keep_tmpl_u8), rng(*keep_sm_u8)},
          {rng(evo_root), rng(sm_root), rng(mono_tmpl_keys), rng(msa_p), rng(pair_p), rng(sm_p)})) {
    return ffi::Error::InvalidArgument("gen_all_masks_threefry: overlapping buffers");
  }
  AfmThreefryAllArgs args{};
  args.evo_root = evo_root.typed_data();
  args.sm_root = sm_root.typed_data();
  args.mono_tmpl_keys = (has_tmpl != 0 && multimer_mode == 0) ? mono_tmpl_keys.typed_data() : nullptr;
  args.msa_p = msa_p.typed_data();
  args.pair_p = pair_p.typed_data();
  args.sm_p = sm_p.typed_data();
  args.L = static_cast<uint32_t>(L);
  args.num_main_blocks = static_cast<uint32_t>(num_main_blocks);
  args.num_extra_blocks = static_cast<uint32_t>(num_extra_blocks);
  args.num_templates = static_cast<uint32_t>(num_templates);
  args.num_tmpl_blocks = static_cast<uint32_t>(num_tmpl_blocks);
  args.num_sm_layers = static_cast<uint32_t>(num_sm_layers);
  args.c_m = static_cast<uint32_t>(c_m);
  args.c_z = static_cast<uint32_t>(c_z);
  args.c_e = static_cast<uint32_t>(c_e);
  args.c_t = static_cast<uint32_t>(c_t);
  args.c_s = static_cast<uint32_t>(c_s);
  args.opm_first = opm_first;
  args.multimer_mode = multimer_mode;
  args.include_af_split = include_af_split;
  args.template_enabled = template_enabled;
  args.has_extra_msa = has_extra_msa;
  args.has_tmpl = has_tmpl;
  args.has_sm = has_sm;
  args.keep_main_msa_u8 = keep_main_msa_u8->typed_data();
  args.keep_main_pair_u8 = keep_main_pair_u8->typed_data();
  args.keep_extra_pair_u8 = keep_extra_pair_u8->typed_data();
  args.keep_extra_msa_u8 = (has_extra_msa != 0) ? keep_extra_msa_u8->typed_data() : nullptr;
  args.keep_tmpl_u8 = (has_tmpl != 0) ? keep_tmpl_u8->typed_data() : nullptr;
  args.keep_sm_u8 = (has_sm != 0) ? keep_sm_u8->typed_data() : nullptr;
  return to_ffi_err(
      afm_core_threefry_all_masks(to_stream_handle(stream), &args),
      "afm_core_threefry_all_masks");
}

}  // namespace afm::jax_ffi

// Explicit default-visibility declarations matching afm_jax_ffi.ver (31 handlers).
extern "C" {
TC2_EXPORT XLA_FFI_Error* tc2_trunk_pack_slab_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_pack_full_slab_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_pair_fwd_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_pair_fwd_diag_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_pair_fwd_nosave_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_pair_bwd_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_warmup_blas_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_warmup_aux_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_evo_fwd_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_evo_fwd_ext_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_evo_fwd_nosave_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_evo_bwd_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_evo_bwd_ext_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_pack_tmpl64_slab_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_tmpl64_fwd_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_tmpl64_fwd_nosave_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_tmpl64_bwd_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_pack_extra_msa_slab_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_extra_msa_fwd_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_extra_msa_fwd_ext_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_extra_msa_fwd_nosave_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_extra_msa_bwd_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_extra_msa_bwd_ext_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_pack_sm_slab_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_sm_fwd_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_sm_fwd_nosave_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_sm_bwd_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_threefry_evo_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_threefry_tmpl_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_threefry_sm_ffi(XLA_FFI_CallFrame* call_frame);
TC2_EXPORT XLA_FFI_Error* tc2_trunk_gen_all_masks_threefry_ffi(XLA_FFI_CallFrame* call_frame);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_warmup_aux_ffi, afm::jax_ffi::WarmupAuxImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_warmup_blas_ffi, afm::jax_ffi::WarmupBlasImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_pack_slab_ffi, afm::jax_ffi::PackSlabImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        // TriMul out (12)
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        // TriMul in (12)
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        // TriAttn start (10)
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        // TriAttn end (10)
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id")
        .Attr<int32_t>("num_blocks")
        .Attr<int32_t>("fp_lo")
        .Attr<int32_t>("fp_hi")
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_pair_fwd_ffi, afm::jax_ffi::PairFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("custom_save_mask").Attr<int32_t>("opm_first")
        .Attr<int32_t>("ta_layout_mode").Attr<int32_t>("ta_db_atomic_mode")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta")
        .Attr<int32_t>("block_tap_idx").Attr<int32_t>("run_flags")
        .Attr<int32_t>("raw_block_payload").Attr<int32_t>("include_pair_trans")
        .Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_pair_fwd_diag_ffi, afm::jax_ffi::PairFwdDiagImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("custom_save_mask").Attr<int32_t>("opm_first")
        .Attr<int32_t>("ta_layout_mode").Attr<int32_t>("ta_db_atomic_mode")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta")
        .Attr<int32_t>("block_tap_idx").Attr<int32_t>("run_flags")
        .Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_pair_fwd_nosave_ffi, afm::jax_ffi::PairFwdNoSaveImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("custom_save_mask").Attr<int32_t>("opm_first")
        .Attr<int32_t>("ta_layout_mode").Attr<int32_t>("ta_db_atomic_mode")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta")
        .Attr<int32_t>("block_tap_idx").Attr<int32_t>("run_flags")
        .Attr<int32_t>("raw_block_payload").Attr<int32_t>("include_pair_trans")
        .Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_pair_bwd_ffi, afm::jax_ffi::PairBwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("custom_save_mask").Attr<int32_t>("opm_first")
        .Attr<int32_t>("ta_layout_mode").Attr<int32_t>("ta_db_atomic_mode")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta")
        .Attr<int32_t>("block_tap_idx").Attr<int32_t>("run_flags")
        .Attr<int32_t>("raw_block_payload").Attr<int32_t>("include_pair_trans")
        .Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_pack_full_slab_ffi, afm::jax_ffi::PackFullSlabImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        // TriMul out (12)
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        // TriMul in (12)
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        // TriAttn start (10)
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        // TriAttn end (10)
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        // OPM (8)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        // MSA row (9)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        // MSA col (6)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        // MSA trans (6)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        // Pair trans (6)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id")
        .Attr<int32_t>("num_blocks")
        .Attr<int32_t>("fp_lo")
        .Attr<int32_t>("fp_hi")
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_evo_fwd_ffi, afm::jax_ffi::EvoFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("custom_save_mask")
        .Attr<int32_t>("graded_full_blocks").Attr<int32_t>("graded_high_preset").Attr<int32_t>("high_save_mask")
        .Attr<int32_t>("opm_first")
        .Attr<int32_t>("ta_layout_mode").Attr<int32_t>("ta_db_atomic_mode")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta")
        .Attr<float>("eps_pt").Attr<float>("eps_msa").Attr<int32_t>("block_tap_idx").Attr<int32_t>("slab_is_full_evo").Attr<int32_t>("run_flags")
        .Attr<int32_t>("mxfp8_epoch_lo").Attr<int32_t>("mxfp8_epoch_hi")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_evo_fwd_ext_ffi, afm::jax_ffi::EvoFwdExtImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("custom_save_mask")
        .Attr<int32_t>("graded_full_blocks").Attr<int32_t>("graded_high_preset").Attr<int32_t>("high_save_mask")
        .Attr<int32_t>("opm_first")
        .Attr<int32_t>("ta_layout_mode").Attr<int32_t>("ta_db_atomic_mode")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta")
        .Attr<float>("eps_pt").Attr<float>("eps_msa").Attr<int32_t>("block_tap_idx").Attr<int32_t>("slab_is_full_evo").Attr<int32_t>("run_flags")
        .Attr<int32_t>("mxfp8_epoch_lo").Attr<int32_t>("mxfp8_epoch_hi")
        .Attr<int32_t>("ext_slot").Attr<int32_t>("ext_epoch_lo").Attr<int32_t>("ext_epoch_hi")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::U64>>().Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_evo_fwd_nosave_ffi, afm::jax_ffi::EvoFwdNoSaveImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("custom_save_mask")
        .Attr<int32_t>("graded_full_blocks").Attr<int32_t>("graded_high_preset").Attr<int32_t>("high_save_mask")
        .Attr<int32_t>("opm_first")
        .Attr<int32_t>("ta_layout_mode").Attr<int32_t>("ta_db_atomic_mode")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta")
        .Attr<float>("eps_pt").Attr<float>("eps_msa").Attr<int32_t>("block_tap_idx").Attr<int32_t>("slab_is_full_evo").Attr<int32_t>("run_flags")
        .Attr<int32_t>("mxfp8_epoch_lo").Attr<int32_t>("mxfp8_epoch_hi")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_evo_bwd_ffi, afm::jax_ffi::EvoBwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("custom_save_mask")
        .Attr<int32_t>("graded_full_blocks").Attr<int32_t>("graded_high_preset").Attr<int32_t>("high_save_mask")
        .Attr<int32_t>("opm_first")
        .Attr<int32_t>("ta_layout_mode").Attr<int32_t>("ta_db_atomic_mode")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta")
        .Attr<float>("eps_pt").Attr<float>("eps_msa").Attr<int32_t>("block_tap_idx").Attr<int32_t>("slab_is_full_evo").Attr<int32_t>("run_flags")
        .Attr<int32_t>("mxfp8_epoch_lo").Attr<int32_t>("mxfp8_epoch_hi")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_evo_bwd_ext_ffi, afm::jax_ffi::EvoBwdExtImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U64>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("custom_save_mask")
        .Attr<int32_t>("graded_full_blocks").Attr<int32_t>("graded_high_preset").Attr<int32_t>("high_save_mask")
        .Attr<int32_t>("opm_first")
        .Attr<int32_t>("ta_layout_mode").Attr<int32_t>("ta_db_atomic_mode")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta")
        .Attr<float>("eps_pt").Attr<float>("eps_msa").Attr<int32_t>("block_tap_idx").Attr<int32_t>("slab_is_full_evo").Attr<int32_t>("run_flags")
        .Attr<int32_t>("mxfp8_epoch_lo").Attr<int32_t>("mxfp8_epoch_hi")
        .Attr<int32_t>("ext_slot").Attr<int32_t>("ext_epoch_lo").Attr<int32_t>("ext_epoch_hi")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_pack_tmpl64_slab_ffi, afm::jax_ffi::PackTmpl64SlabImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        // tm_out (12)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        // tm_in (12)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        // ta_start (7)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        // ta_end (7)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        // pt (6)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        // tail (4)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("num_blocks")
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_tmpl64_fwd_ffi, afm::jax_ffi::Tmpl64FwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("num_blocks").Attr<int32_t>("use_dropout")
        .Attr<int32_t>("full_save").Attr<int32_t>("has_pair_mask_2d")
        .Attr<int32_t>("ta_first").Attr<int32_t>("has_tail")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta")
        .Attr<float>("eps_pt").Attr<float>("eps_out_ln")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_tmpl64_fwd_nosave_ffi, afm::jax_ffi::Tmpl64FwdNoSaveImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("num_blocks").Attr<int32_t>("use_dropout")
        .Attr<int32_t>("full_save").Attr<int32_t>("has_pair_mask_2d")
        .Attr<int32_t>("ta_first").Attr<int32_t>("has_tail")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta")
        .Attr<float>("eps_pt").Attr<float>("eps_out_ln")
        .Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_tmpl64_bwd_ffi, afm::jax_ffi::Tmpl64BwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("num_templates").Attr<int32_t>("num_blocks").Attr<int32_t>("use_dropout")
        .Attr<int32_t>("full_save").Attr<int32_t>("has_pair_mask_2d")
        .Attr<int32_t>("ta_first").Attr<int32_t>("has_tail")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta")
        .Attr<float>("eps_pt").Attr<float>("eps_out_ln")
        .Ret<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_pack_extra_msa_slab_ffi, afm::jax_ffi::PackExtraMsaSlabImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        // TriMul out (12)
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        // TriMul in (12)
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        // TriAttn start (10)
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        // TriAttn end (10)
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        // Pair trans (6)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        // OPM output_b (1) + dummy bf16/f32 (2)
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks")
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_extra_msa_fwd_ffi, afm::jax_ffi::ExtraMsaFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("use_bf16_opm_denom").Attr<int32_t>("opm_first")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta").Attr<float>("eps_pt")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_extra_msa_fwd_ext_ffi, afm::jax_ffi::ExtraMsaFwdExtImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("use_bf16_opm_denom").Attr<int32_t>("opm_first")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta").Attr<float>("eps_pt")
        .Attr<int32_t>("ext_slot").Attr<int32_t>("ext_epoch_lo").Attr<int32_t>("ext_epoch_hi")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::U64>>().Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_extra_msa_fwd_nosave_ffi, afm::jax_ffi::ExtraMsaFwdNoSaveImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("use_bf16_opm_denom").Attr<int32_t>("opm_first")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta").Attr<float>("eps_pt")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_extra_msa_bwd_ffi, afm::jax_ffi::ExtraMsaBwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("use_bf16_opm_denom").Attr<int32_t>("opm_first")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta").Attr<float>("eps_pt")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_extra_msa_bwd_ext_ffi, afm::jax_ffi::ExtraMsaBwdExtImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U64>>().Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("arch_id").Attr<int32_t>("num_blocks").Attr<int32_t>("preset")
        .Attr<int32_t>("use_dropout").Attr<int32_t>("use_bf16_opm_denom").Attr<int32_t>("opm_first")
        .Attr<float>("eps_tm_in").Attr<float>("eps_tm_out").Attr<float>("eps_ta").Attr<float>("eps_pt")
        .Attr<int32_t>("ext_slot").Attr<int32_t>("ext_epoch_lo").Attr<int32_t>("ext_epoch_hi")
        .Ret<ffi::Buffer<ffi::BF16>>().Ret<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_pack_sm_slab_ffi, afm::jax_ffi::PackSmSlabImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("has_scalar_bias")
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_sm_fwd_ffi, afm::jax_ffi::SmFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("num_layers").Attr<int32_t>("use_dropout").Attr<int32_t>("stop_rot_gradient")
        .Attr<int32_t>("rec0_bb_only").Attr<int32_t>("has_init_rigid").Attr<int32_t>("use_tf32_gemm")
        .Attr<int32_t>("has_scalar_bias")
        .Attr<float>("eps").Attr<float>("position_scale")
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_sm_fwd_nosave_ffi, afm::jax_ffi::SmFwdNoSaveImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("num_layers").Attr<int32_t>("use_dropout").Attr<int32_t>("stop_rot_gradient")
        .Attr<int32_t>("rec0_bb_only").Attr<int32_t>("has_init_rigid").Attr<int32_t>("use_tf32_gemm")
        .Attr<int32_t>("has_scalar_bias")
        .Attr<float>("eps").Attr<float>("position_scale")
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_sm_bwd_ffi, afm::jax_ffi::SmBwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U8>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("num_layers").Attr<int32_t>("use_dropout").Attr<int32_t>("stop_rot_gradient")
        .Attr<int32_t>("rec0_bb_only").Attr<int32_t>("has_init_rigid").Attr<int32_t>("use_tf32_gemm")
        .Attr<int32_t>("has_scalar_bias")
        .Attr<float>("eps").Attr<float>("position_scale")
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_threefry_evo_ffi, afm::jax_ffi::ThreefryEvoImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("L").Attr<int32_t>("num_blocks")
        .Attr<int32_t>("c_m").Attr<int32_t>("c_z")
        .Attr<int32_t>("opm_first").Attr<int32_t>("write_msa").Attr<int32_t>("write_pair")
        .Ret<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_threefry_tmpl_ffi, afm::jax_ffi::ThreefryTmplImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("L").Attr<int32_t>("num_templates")
        .Attr<int32_t>("num_tmpl_blocks").Attr<int32_t>("c_t")
        .Attr<int32_t>("multimer_mode")
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_threefry_sm_ffi, afm::jax_ffi::ThreefrySmImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("L").Attr<int32_t>("num_sm_layers").Attr<int32_t>("c_s")
        .Ret<ffi::Buffer<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    tc2_trunk_gen_all_masks_threefry_ffi, afm::jax_ffi::GenAllMasksThreefryImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("L")
        .Attr<int32_t>("num_main_blocks").Attr<int32_t>("num_extra_blocks")
        .Attr<int32_t>("num_templates").Attr<int32_t>("num_tmpl_blocks").Attr<int32_t>("num_sm_layers")
        .Attr<int32_t>("c_m").Attr<int32_t>("c_z").Attr<int32_t>("c_e").Attr<int32_t>("c_t").Attr<int32_t>("c_s")
        .Attr<int32_t>("opm_first").Attr<int32_t>("multimer_mode")
        .Attr<int32_t>("include_af_split").Attr<int32_t>("template_enabled")
        .Attr<int32_t>("has_extra_msa").Attr<int32_t>("has_tmpl").Attr<int32_t>("has_sm")
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>().Ret<ffi::Buffer<ffi::U8>>());

#endif  // defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && !defined(TC2_NO_XLA_FFI)
