// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Thin XLA FFI adapter for AlphaFold 3 / Pairformer C-ABI v2.1 handlers
// (Option-1 Dual-DSO Split).
//
// Architectural invariants:
//   - ZERO CUDA headers, ZERO PyTorch headers, ZERO direct GPU runtime or cuBLAS calls.
//   - ZERO csrc/core/core/ or csrc/core/engine/ headers.
//   - Delegates 100% of compute, sizing, validation, and device launches to
//     afm_pf_* entrypoints in singleton libariax_formers_core via $ORIGIN.
//   - Registers 5 JAX XLA FFI handlers:
//       afm_jax_pf_pairformer_fwd
//       afm_jax_pf_pair_only_fwd
//       afm_jax_pf_msa_module_fwd
//       afm_jax_pf_diff_transformer_fwd
//       afm_jax_pf_pairformer_bwd

#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>

#include "../core/abi/afm_pairformer_v2_api.h"

namespace afm::jax_ffi::pf {

inline constexpr const char* kPfHandlerNames[5] = {
    "afm_jax_pf_pairformer_fwd",
    "afm_jax_pf_pair_only_fwd",
    "afm_jax_pf_msa_module_fwd",
    "afm_jax_pf_diff_transformer_fwd",
    "afm_jax_pf_pairformer_bwd",
};

inline uint64_t pack_u64(int32_t lo, int32_t hi) noexcept {
  return (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(lo));
}

inline const char* pf_status_str(int32_t st) noexcept {
  switch (st) {
    case AFM_PF_OK:
      return "AFM_PF_OK";
    case AFM_PF_ERR_INVALID_ARG:
      return "AFM_PF_ERR_INVALID_ARG";
    case AFM_PF_ERR_UNSUPPORTED_ARCH:
      return "AFM_PF_ERR_UNSUPPORTED_ARCH";
    case AFM_PF_ERR_OOM:
      return "AFM_PF_ERR_OOM";
    case AFM_PF_ERR_OVERFLOW:
      return "AFM_PF_ERR_OVERFLOW";
    case AFM_PF_ERR_CAPTURE_UNSAFE:
      return "AFM_PF_ERR_CAPTURE_UNSAFE";
    case AFM_PF_ERR_CUDA:
      return "AFM_PF_ERR_CUDA";
    case AFM_PF_ERR_UNSUPPORTED:
      return "AFM_PF_ERR_UNSUPPORTED";
    default:
      return "AFM_PF_ERR_UNKNOWN";
  }
}

inline bool is_valid_arch_id(uint32_t arch_id) noexcept {
  return arch_id == 80u || arch_id == 86u || arch_id == 89u ||
         arch_id == 90u || arch_id == 100u || arch_id == 120u;
}

inline bool is_valid_model_kind(uint32_t model_kind) noexcept {
  return model_kind >= static_cast<uint32_t>(AFM_PF_MODEL_AF3) &&
         model_kind <= static_cast<uint32_t>(AFM_PF_MODEL_DIFFUSION);
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out) return false;
  if (a != 0ULL && b > UINT64_MAX / a) return false;
  *out = a * b;
  return true;
}

inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

inline bool ranges_overlap(
    const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0ULL || b_bytes == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return (pa < pb + b_bytes) && (pb < pa + a_bytes);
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
      if (wj > wi && ranges_overlap(a.ptr, a.bytes, b.ptr, b.bytes)) return false;
      ++wj;
    }
    for (const MemRange& r : read_onlys) {
      if (ranges_overlap(a.ptr, a.bytes, r.ptr, r.bytes)) return false;
    }
    ++wi;
  }
  return true;
}

inline bool i32_nonneg_to_u32(int32_t v, uint32_t* out) noexcept {
  if (!out || v < 0) return false;
  *out = static_cast<uint32_t>(v);
  return true;
}

inline bool build_pf_config(
    int32_t arch_id,
    int32_t model_kind,
    int32_t op_flags_lo,
    int32_t op_flags_hi,
    int32_t num_blocks,
    int32_t seq_len,
    int32_t b_samples,
    int32_t n_msa,
    int32_t c_z,
    int32_t c_z_mid,
    int32_t c_s,
    int32_t c_m,
    int32_t h_tri,
    int32_t d_tri,
    int32_t h_s,
    int32_t d_s,
    int32_t h_m,
    int32_t d_m,
    int32_t trans_factor,
    float ln_eps_f32,
    int32_t norm_kind,
    int32_t norm_has_offset,
    AfmPfConfig* out_cfg,
    std::string* err_msg,
    int32_t vram_budget_lo = 0,
    int32_t vram_budget_hi = 0) {
  if (!out_cfg) {
    if (err_msg) *err_msg = "internal: null out_cfg";
    return false;
  }
  AfmPfConfig cfg{};
  cfg.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfConfig));
  if (!i32_nonneg_to_u32(arch_id, &cfg.arch_id) || !is_valid_arch_id(cfg.arch_id)) {
    if (err_msg) *err_msg = "invalid arch_id";
    return false;
  }
  if (!i32_nonneg_to_u32(model_kind, &cfg.model_kind) || !is_valid_model_kind(cfg.model_kind)) {
    if (err_msg) *err_msg = "invalid model_kind";
    return false;
  }
  const uint64_t op_flags = pack_u64(op_flags_lo, op_flags_hi);
  if ((op_flags & ~AFM_PF_OP_VALID_MASK) != 0ULL) {
    if (err_msg) *err_msg = "unknown bit set in op_flags";
    return false;
  }
  if ((op_flags & (AFM_PF_OP_SINGLE_SEQ_FP32 | AFM_PF_OP_SINGLE_TRANS_FP32)) != 0ULL) {
    if (err_msg) {
      *err_msg = "AFM_PF_OP_SINGLE_SEQ_FP32 and AFM_PF_OP_SINGLE_TRANS_FP32 are not supported by JAX BF16 FFI handlers";
    }
    return false;
  }
  if (!i32_nonneg_to_u32(num_blocks, &cfg.num_blocks) ||
      cfg.num_blocks == 0u || cfg.num_blocks > AFM_PF_MAX_BLOCKS) {
    if (err_msg) *err_msg = "num_blocks out of range [1..64]";
    return false;
  }
  if (!i32_nonneg_to_u32(seq_len, &cfg.L) || cfg.L == 0u || cfg.L > AFM_PF_MAX_L) {
    if (err_msg) *err_msg = "L out of range [1..2048]";
    return false;
  }
  if (!i32_nonneg_to_u32(b_samples, &cfg.B_samples) ||
      cfg.B_samples == 0u || cfg.B_samples > AFM_PF_MAX_BATCH) {
    if (err_msg) *err_msg = "B_samples out of range [1..64]";
    return false;
  }
  if (!i32_nonneg_to_u32(n_msa, &cfg.N_msa) || cfg.N_msa > AFM_PF_MAX_MSA) {
    if (err_msg) *err_msg = "N_msa out of range [0..5120]";
    return false;
  }
  if (!i32_nonneg_to_u32(c_z, &cfg.C_z) ||
      !i32_nonneg_to_u32(c_z_mid, &cfg.C_z_mid) ||
      !i32_nonneg_to_u32(c_s, &cfg.C_s) ||
      !i32_nonneg_to_u32(c_m, &cfg.C_m) ||
      !i32_nonneg_to_u32(h_tri, &cfg.H_tri) ||
      !i32_nonneg_to_u32(d_tri, &cfg.D_tri) ||
      !i32_nonneg_to_u32(h_s, &cfg.H_s) ||
      !i32_nonneg_to_u32(d_s, &cfg.D_s) ||
      !i32_nonneg_to_u32(h_m, &cfg.H_m) ||
      !i32_nonneg_to_u32(d_m, &cfg.D_m) ||
      !i32_nonneg_to_u32(trans_factor, &cfg.trans_factor)) {
    if (err_msg) *err_msg = "negative dimension attribute";
    return false;
  }
  if (cfg.trans_factor != 2u && cfg.trans_factor != 4u) {
    if (err_msg) *err_msg = "trans_factor must be 2 or 4";
    return false;
  }
  if (!std::isfinite(ln_eps_f32) || ln_eps_f32 <= 0.0f) {
    if (err_msg) *err_msg = "ln_eps_f32 must be finite and > 0";
    return false;
  }
  if (norm_kind < static_cast<int32_t>(AFM_PF_NORM_LN) ||
      norm_kind > static_cast<int32_t>(AFM_PF_NORM_IDENTITY)) {
    if (err_msg) *err_msg = "invalid norm_kind";
    return false;
  }
  if (norm_has_offset != 0 && norm_has_offset != 1) {
    if (err_msg) *err_msg = "norm_has_offset must be 0 or 1";
    return false;
  }
  if (norm_kind != static_cast<int32_t>(AFM_PF_NORM_LN) && norm_has_offset != 0) {
    if (err_msg) *err_msg = "norm_has_offset must be 0 for RMS/Identity norms";
    return false;
  }

  cfg.op_flags = op_flags;
  cfg.ln_eps_f32 = ln_eps_f32;
  cfg._pad0 = 0u;

  const uint8_t nk = static_cast<uint8_t>(norm_kind);
  const uint8_t has_scale = (nk == static_cast<uint8_t>(AFM_PF_NORM_IDENTITY)) ? 0u : 1u;
  const uint8_t has_off = static_cast<uint8_t>(norm_has_offset);
  const uint8_t is_adaln = ((op_flags & AFM_PF_OP_SINGLE_ADALN) != 0ULL) ? 1u : 0u;

  cfg.norm_pair = {nk, has_scale, has_off, 0u, ln_eps_f32};
  cfg.norm_single = {nk, has_scale, has_off, is_adaln, ln_eps_f32};
  cfg.norm_msa = {nk, has_scale, has_off, 0u, ln_eps_f32};
  std::memset(cfg.reserved, 0, sizeof(cfg.reserved));
  afm_pf_set_vram_budget_bytes(&cfg, pack_u64(vram_budget_lo, vram_budget_hi));
  *out_cfg = cfg;
  return true;
}

}  // namespace afm::jax_ffi::pf

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && !defined(TC2_NO_XLA_FFI)
#include <xla/ffi/api/c_api.h>
#include <xla/ffi/api/ffi.h>
namespace ffi = xla::ffi;

// Forward-declared opaque stream handle (zero CUDA toolkit header dependency).
struct CUstream_st;
using cudaStream_t = CUstream_st*;

namespace afm::jax_ffi::pf {

inline void* to_stream_ptr(cudaStream_t stream) noexcept {
  return static_cast<void*>(stream);
}

inline ffi::Error check_pf_api_version() {
  const uint32_t got = afm_pf_api_version();
  if (got != AFM_PF_API_VERSION) {
    return ffi::Error::InvalidArgument(
        "afm_pf_api_version mismatch: loaded " + std::to_string(got) +
        ", expected " + std::to_string(AFM_PF_API_VERSION));
  }
  return ffi::Error::Success();
}

inline ffi::Error to_ffi_err(int32_t st, const char* where) {
  if (st == AFM_PF_OK) return ffi::Error::Success();
  std::string msg = std::string(where) + ": " + pf_status_str(st);
  if (st == AFM_PF_ERR_INVALID_ARG || st == AFM_PF_ERR_UNSUPPORTED_ARCH ||
      st == AFM_PF_ERR_UNSUPPORTED) {
    return ffi::Error::InvalidArgument(msg);
  }
  return ffi::Error::Internal(msg);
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

template <typename BufT>
inline bool is_empty_1d(const BufT& buf) {
  const auto dims = buf.dimensions();
  return dims.size() == 1 && dims[0] == 0;
}

template <typename BufT>
inline bool buf_span_ok(const BufT& buf, uint64_t align = 0ULL, uint64_t* out_bytes = nullptr) noexcept {
  uint64_t elems = 1ULL;
  for (int64_t d : buf.dimensions()) {
    if (d < 0) return false;
    if (!checked_mul_u64(elems, static_cast<uint64_t>(d), &elems)) return false;
  }
  const uint64_t elem_bytes = static_cast<uint64_t>(sizeof(*buf.typed_data()));
  uint64_t nbytes = 0ULL;
  if (!checked_mul_u64(elems, elem_bytes, &nbytes)) return false;
  if (static_cast<uint64_t>(buf.size_bytes()) != nbytes) return false;
  const void* p = buf.typed_data();
  if (nbytes > 0ULL && !p) return false;
  if (nbytes > 0ULL && p) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(p);
    if (base > UINTPTR_MAX - nbytes) return false;
    if (align > 0ULL && (base & (align - 1ULL)) != 0ULL) return false;
  }
  if (out_bytes) *out_bytes = nbytes;
  return true;
}

inline ffi::Error query_sizes_checked(const AfmPfConfig& cfg, AfmPfSizes* out_sizes, const char* where) {
  if (!out_sizes) return ffi::Error::Internal("internal: null out_sizes");
  std::memset(out_sizes, 0, sizeof(AfmPfSizes));
  out_sizes->struct_bytes = static_cast<uint32_t>(sizeof(AfmPfSizes));
  const int32_t rc = afm_pf_query_sizes(&cfg, out_sizes);
  if (rc != AFM_PF_OK) return to_ffi_err(rc, where);
  if (out_sizes->status != AFM_PF_OK) return to_ffi_err(out_sizes->status, where);
  return ffi::Error::Success();
}

inline ffi::Error validate_slab_and_ws(
    const ffi::Buffer<ffi::U8>& slab,
    const ffi::ResultBuffer<ffi::U8>& scratch,
    const ffi::ResultBuffer<ffi::U8>& cublas_ws,
    const AfmPfSizes& sizes,
    uint64_t min_scratch_bytes,
    const char* where) {
  uint64_t slab_b = 0, scratch_b = 0, ws_b = 0;
  if (slab.dimensions().size() != 1 || !buf_span_ok(slab, AFM_PF_ALIGN, &slab_b) ||
      slab_b != sizes.slab_bytes) {
    return ffi::Error::InvalidArgument(std::string(where) + ": weight slab size/alignment mismatch");
  }
  if (scratch->dimensions().size() != 1 || !buf_span_ok(*scratch, AFM_PF_ALIGN, &scratch_b) ||
      scratch_b < min_scratch_bytes) {
    return ffi::Error::InvalidArgument(std::string(where) + ": scratch size/alignment mismatch");
  }
  const uint64_t need_ws =
      (sizes.cublas_ws_bytes > AFM_PF_CUBLAS_WS_BYTES) ? sizes.cublas_ws_bytes : AFM_PF_CUBLAS_WS_BYTES;
  if (cublas_ws->dimensions().size() != 1 || !buf_span_ok(*cublas_ws, AFM_PF_ALIGN, &ws_b) ||
      ws_b < need_ws) {
    return ffi::Error::InvalidArgument(std::string(where) + ": cublas_ws size/alignment mismatch");
  }
  return ffi::Error::Success();
}

// ---------------------------------------------------------------------------
// 1. afm_jax_pf_pairformer_fwd
// ---------------------------------------------------------------------------
static ffi::Error PairformerFwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> s_in,
    ffi::Buffer<ffi::BF16> z_in,
    ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> pair_mask_2d_u8,
    ffi::Buffer<ffi::U8> slab,
    int32_t arch_id, int32_t model_kind, int32_t op_flags_lo, int32_t op_flags_hi,
    int32_t num_blocks, int32_t c_z_mid, int32_t h_tri, int32_t d_tri,
    int32_t h_s, int32_t d_s, int32_t trans_factor, float ln_eps_f32,
    int32_t norm_kind, int32_t norm_has_offset, int32_t save_for_bwd,
    int32_t vram_budget_lo, int32_t vram_budget_hi,
    ffi::ResultBuffer<ffi::BF16> s_out,
    ffi::ResultBuffer<ffi::BF16> z_out,
    ffi::ResultBuffer<ffi::U8> tape_out,
    ffi::ResultBuffer<ffi::U8> scratch,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  constexpr const char* kWhere = "afm_jax_pf_pairformer_fwd";
  if (auto err = check_pf_api_version(); err.failure()) return err;
  if (z_in.dimensions().size() != 3 || z_in.dimensions()[0] <= 0 ||
      z_in.dimensions()[0] != z_in.dimensions()[1] || z_in.dimensions()[2] <= 0) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_fwd: z_in must be [L, L, C_z]");
  }
  const int64_t L64 = z_in.dimensions()[0];
  const int64_t Cz64 = z_in.dimensions()[2];
  const uint64_t op_flags = pack_u64(op_flags_lo, op_flags_hi);
  const bool has_single = (op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL;
  int64_t Cs64 = 0;
  if (has_single) {
    if (s_in.dimensions().size() != 2 || s_in.dimensions()[0] != L64 || s_in.dimensions()[1] <= 0) {
      return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_fwd: s_in must be [L, C_s]");
    }
    Cs64 = s_in.dimensions()[1];
    if (!check_dims(*s_out, {L64, Cs64})) {
      return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_fwd: s_out shape mismatch");
    }
  } else {
    if (!is_empty_1d(s_in) || !is_empty_1d(*s_out)) {
      return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_fwd: s_in/s_out must be [0] when !SINGLE_APB");
    }
  }
  if (!check_dims(*z_out, {L64, L64, Cz64})) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_fwd: z_out shape mismatch");
  }
  const bool has_sm = !is_empty_1d(seq_mask_u8);
  const bool has_pm = !is_empty_1d(pair_mask_2d_u8);
  if ((has_sm && !check_dims(seq_mask_u8, {L64})) ||
      (has_pm && !check_dims(pair_mask_2d_u8, {L64, L64}))) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_fwd: mask shape mismatch");
  }
  if (save_for_bwd != 0 && save_for_bwd != 1) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_fwd: save_for_bwd must be 0 or 1");
  }

  AfmPfConfig cfg{};
  std::string err_msg;
  if (!build_pf_config(
          arch_id, model_kind, op_flags_lo, op_flags_hi, num_blocks,
          static_cast<int32_t>(L64), /*b_samples=*/1, /*n_msa=*/0,
          static_cast<int32_t>(Cz64), c_z_mid, static_cast<int32_t>(Cs64), /*c_m=*/0,
          h_tri, d_tri, has_single ? h_s : 0, has_single ? d_s : 0, /*h_m=*/0, /*d_m=*/0,
          trans_factor, ln_eps_f32, norm_kind, norm_has_offset, &cfg, &err_msg,
          vram_budget_lo, vram_budget_hi)) {
    return ffi::Error::InvalidArgument(std::string(kWhere) + ": " + err_msg);
  }
  AfmPfSizes sizes{};
  if (auto err = query_sizes_checked(cfg, &sizes, kWhere); err.failure()) return err;
  if (auto err = validate_slab_and_ws(slab, scratch, cublas_ws, sizes, sizes.fwd_scratch_bytes, kWhere);
      err.failure()) {
    return err;
  }

  uint64_t z_in_b = 0, z_out_b = 0, s_in_b = 0, s_out_b = 0, tape_b = 0;
  if (!buf_span_ok(z_in, 16ULL, &z_in_b) || !buf_span_ok(*z_out, 16ULL, &z_out_b) ||
      (has_single && (!buf_span_ok(s_in, 16ULL, &s_in_b) || !buf_span_ok(*s_out, 16ULL, &s_out_b)))) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_fwd: activation buffer alignment/span error");
  }
  if (tape_out->dimensions().size() != 1 || !buf_span_ok(*tape_out, AFM_PF_ALIGN, &tape_b)) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_fwd: tape_out must be 256B-aligned 1D U8");
  }
  if (save_for_bwd != 0 && tape_b < sizes.bwd_tape_bytes) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_fwd: tape_out smaller than bwd_tape_bytes");
  }
  if (!check_disjoint_ranges(
          {{s_out->typed_data(), s_out_b},
           {z_out->typed_data(), z_out_b},
           {tape_out->typed_data(), tape_b},
           {scratch->typed_data(), static_cast<uint64_t>(scratch->size_bytes())},
           {cublas_ws->typed_data(), static_cast<uint64_t>(cublas_ws->size_bytes())}},
          {{s_in.typed_data(), s_in_b},
           {z_in.typed_data(), z_in_b},
           {slab.typed_data(), static_cast<uint64_t>(slab.size_bytes())},
           {seq_mask_u8.typed_data(), has_sm ? static_cast<uint64_t>(seq_mask_u8.size_bytes()) : 0ULL},
           {pair_mask_2d_u8.typed_data(), has_pm ? static_cast<uint64_t>(pair_mask_2d_u8.size_bytes()) : 0ULL}})) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_fwd: overlapping writable/input buffers");
  }

  AfmPfPairformerFwdArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfPairformerFwdArgs));
  args.cfg = cfg;
  args.s_in = has_single ? s_in.typed_data() : nullptr;
  args.s_out = has_single ? s_out->typed_data() : nullptr;
  args.z_in = z_in.typed_data();
  args.z_out = z_out->typed_data();
  args.seq_mask_u8 = has_sm ? seq_mask_u8.typed_data() : nullptr;
  args.pair_mask_2d_u8 = has_pm ? pair_mask_2d_u8.typed_data() : nullptr;
  args.slab = slab.typed_data();
  args.slab_bytes = static_cast<uint64_t>(slab.size_bytes());
  args.scratch = scratch->typed_data();
  args.scratch_bytes = static_cast<uint64_t>(scratch->size_bytes());
  args.cublas_ws = cublas_ws->typed_data();
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws->size_bytes());
  args.tape_out = (save_for_bwd != 0 && tape_b > 0ULL) ? tape_out->typed_data() : nullptr;
  args.tape_bytes = (save_for_bwd != 0) ? tape_b : 0ULL;
  args.save_for_bwd = static_cast<uint32_t>(save_for_bwd);
  args.flags = 0u;
  return to_ffi_err(afm_pf_pairformer_fwd(&args, to_stream_ptr(stream)), kWhere);
}

// ---------------------------------------------------------------------------
// 2. afm_jax_pf_pair_only_fwd
// ---------------------------------------------------------------------------
static ffi::Error PairOnlyFwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> z_in,
    ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> pair_mask_2d_u8,
    ffi::Buffer<ffi::U8> slab,
    int32_t arch_id, int32_t model_kind, int32_t op_flags_lo, int32_t op_flags_hi,
    int32_t num_blocks, int32_t c_z_mid, int32_t h_tri, int32_t d_tri,
    int32_t trans_factor, float ln_eps_f32, int32_t norm_kind, int32_t norm_has_offset,
    ffi::ResultBuffer<ffi::BF16> z_out,
    ffi::ResultBuffer<ffi::U8> scratch,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  constexpr const char* kWhere = "afm_jax_pf_pair_only_fwd";
  if (auto err = check_pf_api_version(); err.failure()) return err;
  if (z_in.dimensions().size() != 3 || z_in.dimensions()[0] <= 0 ||
      z_in.dimensions()[0] != z_in.dimensions()[1] || z_in.dimensions()[2] <= 0) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pair_only_fwd: z_in must be [L, L, C_z]");
  }
  const int64_t L64 = z_in.dimensions()[0];
  const int64_t Cz64 = z_in.dimensions()[2];
  const uint64_t op_flags = pack_u64(op_flags_lo, op_flags_hi);
  if ((op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pair_only_fwd: AFM_PF_OP_SINGLE_APB must be cleared");
  }
  if (!check_dims(*z_out, {L64, L64, Cz64})) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pair_only_fwd: z_out shape mismatch");
  }
  const bool has_sm = !is_empty_1d(seq_mask_u8);
  const bool has_pm = !is_empty_1d(pair_mask_2d_u8);
  if ((has_sm && !check_dims(seq_mask_u8, {L64})) ||
      (has_pm && !check_dims(pair_mask_2d_u8, {L64, L64}))) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pair_only_fwd: mask shape mismatch");
  }

  AfmPfConfig cfg{};
  std::string err_msg;
  if (!build_pf_config(
          arch_id, model_kind, op_flags_lo, op_flags_hi, num_blocks,
          static_cast<int32_t>(L64), /*b_samples=*/1, /*n_msa=*/0,
          static_cast<int32_t>(Cz64), c_z_mid, /*c_s=*/0, /*c_m=*/0,
          h_tri, d_tri, /*h_s=*/0, /*d_s=*/0, /*h_m=*/0, /*d_m=*/0,
          trans_factor, ln_eps_f32, norm_kind, norm_has_offset, &cfg, &err_msg)) {
    return ffi::Error::InvalidArgument(std::string(kWhere) + ": " + err_msg);
  }
  AfmPfSizes sizes{};
  if (auto err = query_sizes_checked(cfg, &sizes, kWhere); err.failure()) return err;
  if (auto err = validate_slab_and_ws(slab, scratch, cublas_ws, sizes, sizes.fwd_scratch_bytes, kWhere);
      err.failure()) {
    return err;
  }

  uint64_t z_in_b = 0, z_out_b = 0;
  if (!buf_span_ok(z_in, 16ULL, &z_in_b) || !buf_span_ok(*z_out, 16ULL, &z_out_b)) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pair_only_fwd: activation buffer alignment/span error");
  }
  if (!check_disjoint_ranges(
          {{z_out->typed_data(), z_out_b},
           {scratch->typed_data(), static_cast<uint64_t>(scratch->size_bytes())},
           {cublas_ws->typed_data(), static_cast<uint64_t>(cublas_ws->size_bytes())}},
          {{z_in.typed_data(), z_in_b},
           {slab.typed_data(), static_cast<uint64_t>(slab.size_bytes())},
           {seq_mask_u8.typed_data(), has_sm ? static_cast<uint64_t>(seq_mask_u8.size_bytes()) : 0ULL},
           {pair_mask_2d_u8.typed_data(), has_pm ? static_cast<uint64_t>(pair_mask_2d_u8.size_bytes()) : 0ULL}})) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pair_only_fwd: overlapping writable/input buffers");
  }

  AfmPfPairformerFwdArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfPairformerFwdArgs));
  args.cfg = cfg;
  args.s_in = nullptr;
  args.s_out = nullptr;
  args.z_in = z_in.typed_data();
  args.z_out = z_out->typed_data();
  args.seq_mask_u8 = has_sm ? seq_mask_u8.typed_data() : nullptr;
  args.pair_mask_2d_u8 = has_pm ? pair_mask_2d_u8.typed_data() : nullptr;
  args.slab = slab.typed_data();
  args.slab_bytes = static_cast<uint64_t>(slab.size_bytes());
  args.scratch = scratch->typed_data();
  args.scratch_bytes = static_cast<uint64_t>(scratch->size_bytes());
  args.cublas_ws = cublas_ws->typed_data();
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws->size_bytes());
  args.tape_out = nullptr;
  args.tape_bytes = 0ULL;
  args.save_for_bwd = 0u;
  args.flags = 0u;
  return to_ffi_err(afm_pf_pairformer_fwd(&args, to_stream_ptr(stream)), kWhere);
}

// ---------------------------------------------------------------------------
// 3. afm_jax_pf_msa_module_fwd
// ---------------------------------------------------------------------------
static ffi::Error MsaModuleFwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> m_in,
    ffi::Buffer<ffi::BF16> z_in,
    ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> msa_mask_u8,
    ffi::Buffer<ffi::U8> pair_mask_2d_u8,
    ffi::Buffer<ffi::F32> seq_weights_f32,
    ffi::Buffer<ffi::U8> slab,
    int32_t arch_id, int32_t model_kind, int32_t op_flags_lo, int32_t op_flags_hi,
    int32_t num_blocks, int32_t c_z_mid, int32_t h_tri, int32_t d_tri,
    int32_t h_m, int32_t d_m, int32_t trans_factor, float ln_eps_f32,
    int32_t norm_kind, int32_t norm_has_offset,
    ffi::ResultBuffer<ffi::BF16> m_out,
    ffi::ResultBuffer<ffi::BF16> z_out,
    ffi::ResultBuffer<ffi::U8> scratch,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  constexpr const char* kWhere = "afm_jax_pf_msa_module_fwd";
  if (auto err = check_pf_api_version(); err.failure()) return err;
  if (m_in.dimensions().size() != 3 || m_in.dimensions()[0] <= 0 ||
      m_in.dimensions()[1] <= 0 || m_in.dimensions()[2] <= 0) {
    return ffi::Error::InvalidArgument("afm_jax_pf_msa_module_fwd: m_in must be [N_msa, L, C_m]");
  }
  const int64_t S64 = m_in.dimensions()[0];
  const int64_t L64 = m_in.dimensions()[1];
  const int64_t Cm64 = m_in.dimensions()[2];
  if (!check_dims(z_in, {L64, L64, z_in.dimensions().size() == 3 ? z_in.dimensions()[2] : -1}) ||
      z_in.dimensions()[2] <= 0) {
    return ffi::Error::InvalidArgument("afm_jax_pf_msa_module_fwd: z_in must be [L, L, C_z]");
  }
  const int64_t Cz64 = z_in.dimensions()[2];
  const bool has_m_out = !is_empty_1d(*m_out);
  if (has_m_out && !check_dims(*m_out, {S64, L64, Cm64})) {
    return ffi::Error::InvalidArgument("afm_jax_pf_msa_module_fwd: m_out shape mismatch");
  }
  if (!check_dims(*z_out, {L64, L64, Cz64})) {
    return ffi::Error::InvalidArgument("afm_jax_pf_msa_module_fwd: z_out shape mismatch");
  }
  const bool has_sm = !is_empty_1d(seq_mask_u8);
  const bool has_mm = !is_empty_1d(msa_mask_u8);
  const bool has_pm = !is_empty_1d(pair_mask_2d_u8);
  const bool has_sw = !is_empty_1d(seq_weights_f32);
  if ((has_sm && !check_dims(seq_mask_u8, {L64})) ||
      (has_mm && !check_dims(msa_mask_u8, {S64, L64})) ||
      (has_pm && !check_dims(pair_mask_2d_u8, {L64, L64})) ||
      (has_sw && !check_dims(seq_weights_f32, {S64}))) {
    return ffi::Error::InvalidArgument("afm_jax_pf_msa_module_fwd: mask/weights shape mismatch");
  }

  AfmPfConfig cfg{};
  std::string err_msg;
  if (!build_pf_config(
          arch_id, model_kind, op_flags_lo, op_flags_hi, num_blocks,
          static_cast<int32_t>(L64), /*b_samples=*/1, static_cast<int32_t>(S64),
          static_cast<int32_t>(Cz64), c_z_mid, /*c_s=*/0, static_cast<int32_t>(Cm64),
          h_tri, d_tri, /*h_s=*/0, /*d_s=*/0, h_m, d_m,
          trans_factor, ln_eps_f32, norm_kind, norm_has_offset, &cfg, &err_msg)) {
    return ffi::Error::InvalidArgument(std::string(kWhere) + ": " + err_msg);
  }
  AfmPfSizes sizes{};
  if (auto err = query_sizes_checked(cfg, &sizes, kWhere); err.failure()) return err;
  if (auto err = validate_slab_and_ws(slab, scratch, cublas_ws, sizes, sizes.fwd_scratch_bytes, kWhere);
      err.failure()) {
    return err;
  }

  uint64_t m_in_b = 0, m_out_b = 0, z_in_b = 0, z_out_b = 0;
  if (!buf_span_ok(m_in, 16ULL, &m_in_b) ||
      (has_m_out && !buf_span_ok(*m_out, 16ULL, &m_out_b)) ||
      !buf_span_ok(z_in, 16ULL, &z_in_b) ||
      !buf_span_ok(*z_out, 16ULL, &z_out_b)) {
    return ffi::Error::InvalidArgument("afm_jax_pf_msa_module_fwd: activation buffer alignment/span error");
  }
  if (!check_disjoint_ranges(
          {{m_out->typed_data(), m_out_b},
           {z_out->typed_data(), z_out_b},
           {scratch->typed_data(), static_cast<uint64_t>(scratch->size_bytes())},
           {cublas_ws->typed_data(), static_cast<uint64_t>(cublas_ws->size_bytes())}},
          {{m_in.typed_data(), m_in_b},
           {z_in.typed_data(), z_in_b},
           {slab.typed_data(), static_cast<uint64_t>(slab.size_bytes())},
           {seq_mask_u8.typed_data(), has_sm ? static_cast<uint64_t>(seq_mask_u8.size_bytes()) : 0ULL},
           {msa_mask_u8.typed_data(), has_mm ? static_cast<uint64_t>(msa_mask_u8.size_bytes()) : 0ULL},
           {pair_mask_2d_u8.typed_data(), has_pm ? static_cast<uint64_t>(pair_mask_2d_u8.size_bytes()) : 0ULL},
           {seq_weights_f32.typed_data(), has_sw ? static_cast<uint64_t>(seq_weights_f32.size_bytes()) : 0ULL}})) {
    return ffi::Error::InvalidArgument("afm_jax_pf_msa_module_fwd: overlapping writable/input buffers");
  }

  AfmPfMsaModuleFwdArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfMsaModuleFwdArgs));
  args.cfg = cfg;
  args.m_in = m_in.typed_data();
  args.m_out = has_m_out ? m_out->typed_data() : nullptr;
  args.z_in = z_in.typed_data();
  args.z_out = z_out->typed_data();
  args.seq_mask_u8 = has_sm ? seq_mask_u8.typed_data() : nullptr;
  args.msa_mask_u8 = has_mm ? msa_mask_u8.typed_data() : nullptr;
  args.pair_mask_2d_u8 = has_pm ? pair_mask_2d_u8.typed_data() : nullptr;
  args.seq_weights_f32 = has_sw ? seq_weights_f32.typed_data() : nullptr;
  args.slab = slab.typed_data();
  args.slab_bytes = static_cast<uint64_t>(slab.size_bytes());
  args.scratch = scratch->typed_data();
  args.scratch_bytes = static_cast<uint64_t>(scratch->size_bytes());
  args.cublas_ws = cublas_ws->typed_data();
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws->size_bytes());
  args.flags = 0u;
  return to_ffi_err(afm_pf_msa_module_fwd(&args, to_stream_ptr(stream)), kWhere);
}

// ---------------------------------------------------------------------------
// 4. afm_jax_pf_diff_transformer_fwd
// ---------------------------------------------------------------------------
static ffi::Error DiffTransformerFwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> a_in,
    ffi::Buffer<ffi::BF16> s_cond,
    ffi::Buffer<ffi::BF16> z_in,
    ffi::Buffer<ffi::BF16> pair_bias_in,
    ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> pair_mask_2d_u8,
    ffi::Buffer<ffi::U8> slab,
    int32_t arch_id, int32_t model_kind, int32_t op_flags_lo, int32_t op_flags_hi,
    int32_t num_blocks, int32_t h_s, int32_t d_s,
    int32_t trans_factor, float ln_eps_f32, int32_t norm_kind, int32_t norm_has_offset,
    ffi::ResultBuffer<ffi::BF16> a_out,
    ffi::ResultBuffer<ffi::U8> scratch,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  constexpr const char* kWhere = "afm_jax_pf_diff_transformer_fwd";
  if (auto err = check_pf_api_version(); err.failure()) return err;
  if (a_in.dimensions().size() != 3 || a_in.dimensions()[0] <= 0 ||
      a_in.dimensions()[1] <= 0 || a_in.dimensions()[2] <= 0) {
    return ffi::Error::InvalidArgument("afm_jax_pf_diff_transformer_fwd: a_in must be [B, L, C_s]");
  }
  const int64_t B64 = a_in.dimensions()[0];
  const int64_t L64 = a_in.dimensions()[1];
  const int64_t Cs64 = a_in.dimensions()[2];
  if (!check_dims(s_cond, {B64, L64, Cs64}) || !check_dims(*a_out, {B64, L64, Cs64})) {
    return ffi::Error::InvalidArgument("afm_jax_pf_diff_transformer_fwd: s_cond/a_out shape mismatch");
  }
  const uint64_t op_flags = pack_u64(op_flags_lo, op_flags_hi);
  const bool precomp_bias = (op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL;
  const bool per_blk_bias = (op_flags & AFM_PF_OP_SINGLE_PER_BLOCK_BIAS) != 0ULL;
  const bool has_z = !is_empty_1d(z_in);
  const bool has_bias = !is_empty_1d(pair_bias_in);
  int64_t Cz64 = 0;
  if (has_z) {
    if (z_in.dimensions().size() != 3 || z_in.dimensions()[0] != L64 ||
        z_in.dimensions()[1] != L64 || z_in.dimensions()[2] <= 0) {
      return ffi::Error::InvalidArgument("afm_jax_pf_diff_transformer_fwd: z_in must be [L, L, C_z]");
    }
    Cz64 = z_in.dimensions()[2];
  } else if (!precomp_bias) {
    return ffi::Error::InvalidArgument("afm_jax_pf_diff_transformer_fwd: z_in required without PRECOMPUTED_BIAS");
  }
  if (has_bias) {
    const int64_t Hs64 = static_cast<int64_t>(h_s);
    const int64_t nb64 = static_cast<int64_t>(num_blocks);
    const bool bias_ok = per_blk_bias ? check_dims(pair_bias_in, {nb64, Hs64, L64, L64})
                                      : check_dims(pair_bias_in, {Hs64, L64, L64});
    if (!bias_ok) {
      return ffi::Error::InvalidArgument("afm_jax_pf_diff_transformer_fwd: pair_bias_in shape mismatch");
    }
  } else if (precomp_bias) {
    return ffi::Error::InvalidArgument("afm_jax_pf_diff_transformer_fwd: pair_bias_in required with PRECOMPUTED_BIAS");
  }
  const bool has_sm = !is_empty_1d(seq_mask_u8);
  const bool has_pm = !is_empty_1d(pair_mask_2d_u8);
  if ((has_sm && !check_dims(seq_mask_u8, {L64})) ||
      (has_pm && !check_dims(pair_mask_2d_u8, {L64, L64}))) {
    return ffi::Error::InvalidArgument("afm_jax_pf_diff_transformer_fwd: mask shape mismatch");
  }

  AfmPfConfig cfg{};
  std::string err_msg;
  if (!build_pf_config(
          arch_id, model_kind, op_flags_lo, op_flags_hi, num_blocks,
          static_cast<int32_t>(L64), static_cast<int32_t>(B64), /*n_msa=*/0,
          static_cast<int32_t>(Cz64), /*c_z_mid=*/0, static_cast<int32_t>(Cs64), /*c_m=*/0,
          /*h_tri=*/0, /*d_tri=*/0, h_s, d_s, /*h_m=*/0, /*d_m=*/0,
          trans_factor, ln_eps_f32, norm_kind, norm_has_offset, &cfg, &err_msg)) {
    return ffi::Error::InvalidArgument(std::string(kWhere) + ": " + err_msg);
  }
  AfmPfSizes sizes{};
  if (auto err = query_sizes_checked(cfg, &sizes, kWhere); err.failure()) return err;
  if (auto err = validate_slab_and_ws(slab, scratch, cublas_ws, sizes, sizes.fwd_scratch_bytes, kWhere);
      err.failure()) {
    return err;
  }

  uint64_t a_in_b = 0, s_cond_b = 0, a_out_b = 0, z_in_b = 0, bias_b = 0;
  if (!buf_span_ok(a_in, 16ULL, &a_in_b) ||
      !buf_span_ok(s_cond, 16ULL, &s_cond_b) ||
      !buf_span_ok(*a_out, 16ULL, &a_out_b) ||
      (has_z && !buf_span_ok(z_in, 16ULL, &z_in_b)) ||
      (has_bias && !buf_span_ok(pair_bias_in, 16ULL, &bias_b))) {
    return ffi::Error::InvalidArgument("afm_jax_pf_diff_transformer_fwd: activation buffer alignment/span error");
  }
  if (!check_disjoint_ranges(
          {{a_out->typed_data(), a_out_b},
           {scratch->typed_data(), static_cast<uint64_t>(scratch->size_bytes())},
           {cublas_ws->typed_data(), static_cast<uint64_t>(cublas_ws->size_bytes())}},
          {{a_in.typed_data(), a_in_b},
           {s_cond.typed_data(), s_cond_b},
           {z_in.typed_data(), z_in_b},
           {pair_bias_in.typed_data(), bias_b},
           {slab.typed_data(), static_cast<uint64_t>(slab.size_bytes())},
           {seq_mask_u8.typed_data(), has_sm ? static_cast<uint64_t>(seq_mask_u8.size_bytes()) : 0ULL},
           {pair_mask_2d_u8.typed_data(), has_pm ? static_cast<uint64_t>(pair_mask_2d_u8.size_bytes()) : 0ULL}})) {
    return ffi::Error::InvalidArgument("afm_jax_pf_diff_transformer_fwd: overlapping writable/input buffers");
  }

  AfmPfDiffFwdArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfDiffFwdArgs));
  args.cfg = cfg;
  args.a_in = a_in.typed_data();
  args.a_out = a_out->typed_data();
  args.s_cond = s_cond.typed_data();
  args.z_in = has_z ? z_in.typed_data() : nullptr;
  args.pair_bias_in = has_bias ? pair_bias_in.typed_data() : nullptr;
  args.seq_mask_u8 = has_sm ? seq_mask_u8.typed_data() : nullptr;
  args.pair_mask_2d_u8 = has_pm ? pair_mask_2d_u8.typed_data() : nullptr;
  args.slab = slab.typed_data();
  args.slab_bytes = static_cast<uint64_t>(slab.size_bytes());
  args.scratch = scratch->typed_data();
  args.scratch_bytes = static_cast<uint64_t>(scratch->size_bytes());
  args.cublas_ws = cublas_ws->typed_data();
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws->size_bytes());
  args.flags = 0u;
  return to_ffi_err(afm_pf_diff_transformer_fwd(&args, to_stream_ptr(stream)), kWhere);
}

// ---------------------------------------------------------------------------
// 5. afm_jax_pf_pairformer_bwd
// ---------------------------------------------------------------------------
static ffi::Error PairformerBwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> ds_out,
    ffi::Buffer<ffi::BF16> dz_out,
    ffi::Buffer<ffi::U8> seq_mask_u8,
    ffi::Buffer<ffi::U8> pair_mask_2d_u8,
    ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::U8> tape_in,
    int32_t arch_id, int32_t model_kind, int32_t op_flags_lo, int32_t op_flags_hi,
    int32_t num_blocks, int32_t c_z_mid, int32_t h_tri, int32_t d_tri,
    int32_t h_s, int32_t d_s, int32_t trans_factor, float ln_eps_f32,
    int32_t norm_kind, int32_t norm_has_offset,
    int32_t vram_budget_lo, int32_t vram_budget_hi,
    ffi::ResultBuffer<ffi::BF16> ds_in,
    ffi::ResultBuffer<ffi::BF16> dz_in,
    ffi::ResultBuffer<ffi::U8> scratch,
    ffi::ResultBuffer<ffi::U8> cublas_ws) {
  constexpr const char* kWhere = "afm_jax_pf_pairformer_bwd";
  if (auto err = check_pf_api_version(); err.failure()) return err;
  if (dz_out.dimensions().size() != 3 || dz_out.dimensions()[0] <= 0 ||
      dz_out.dimensions()[0] != dz_out.dimensions()[1] || dz_out.dimensions()[2] <= 0) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_bwd: dz_out must be [L, L, C_z]");
  }
  const int64_t L64 = dz_out.dimensions()[0];
  const int64_t Cz64 = dz_out.dimensions()[2];
  const uint64_t op_flags = pack_u64(op_flags_lo, op_flags_hi);
  const bool has_single = (op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL;
  int64_t Cs64 = 0;
  if (has_single) {
    if (ds_out.dimensions().size() != 2 || ds_out.dimensions()[0] != L64 || ds_out.dimensions()[1] <= 0) {
      return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_bwd: ds_out must be [L, C_s]");
    }
    Cs64 = ds_out.dimensions()[1];
    if (!check_dims(*ds_in, {L64, Cs64})) {
      return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_bwd: ds_in shape mismatch");
    }
  } else {
    if (!is_empty_1d(ds_out) || !is_empty_1d(*ds_in)) {
      return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_bwd: ds_out/ds_in must be [0] when !SINGLE_APB");
    }
  }
  if (!check_dims(*dz_in, {L64, L64, Cz64})) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_bwd: dz_in shape mismatch");
  }
  const bool has_sm = !is_empty_1d(seq_mask_u8);
  const bool has_pm = !is_empty_1d(pair_mask_2d_u8);
  if ((has_sm && !check_dims(seq_mask_u8, {L64})) ||
      (has_pm && !check_dims(pair_mask_2d_u8, {L64, L64}))) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_bwd: mask shape mismatch");
  }

  AfmPfConfig cfg{};
  std::string err_msg;
  if (!build_pf_config(
          arch_id, model_kind, op_flags_lo, op_flags_hi, num_blocks,
          static_cast<int32_t>(L64), /*b_samples=*/1, /*n_msa=*/0,
          static_cast<int32_t>(Cz64), c_z_mid, static_cast<int32_t>(Cs64), /*c_m=*/0,
          h_tri, d_tri, has_single ? h_s : 0, has_single ? d_s : 0, /*h_m=*/0, /*d_m=*/0,
          trans_factor, ln_eps_f32, norm_kind, norm_has_offset, &cfg, &err_msg,
          vram_budget_lo, vram_budget_hi)) {
    return ffi::Error::InvalidArgument(std::string(kWhere) + ": " + err_msg);
  }
  AfmPfSizes sizes{};
  if (auto err = query_sizes_checked(cfg, &sizes, kWhere); err.failure()) return err;
  if (auto err = validate_slab_and_ws(slab, scratch, cublas_ws, sizes, sizes.bwd_scratch_bytes, kWhere);
      err.failure()) {
    return err;
  }

  uint64_t dz_out_b = 0, dz_in_b = 0, ds_out_b = 0, ds_in_b = 0, tape_b = 0;
  if (!buf_span_ok(dz_out, 16ULL, &dz_out_b) || !buf_span_ok(*dz_in, 16ULL, &dz_in_b) ||
      (has_single && (!buf_span_ok(ds_out, 16ULL, &ds_out_b) || !buf_span_ok(*ds_in, 16ULL, &ds_in_b)))) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_bwd: activation buffer alignment/span error");
  }
  if (tape_in.dimensions().size() != 1 || !buf_span_ok(tape_in, AFM_PF_ALIGN, &tape_b) ||
      tape_b < sizes.bwd_tape_bytes) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_bwd: tape_in size/alignment mismatch");
  }
  if (!check_disjoint_ranges(
          {{ds_in->typed_data(), ds_in_b},
           {dz_in->typed_data(), dz_in_b},
           {scratch->typed_data(), static_cast<uint64_t>(scratch->size_bytes())},
           {cublas_ws->typed_data(), static_cast<uint64_t>(cublas_ws->size_bytes())}},
          {{ds_out.typed_data(), ds_out_b},
           {dz_out.typed_data(), dz_out_b},
           {slab.typed_data(), static_cast<uint64_t>(slab.size_bytes())},
           {tape_in.typed_data(), tape_b},
           {seq_mask_u8.typed_data(), has_sm ? static_cast<uint64_t>(seq_mask_u8.size_bytes()) : 0ULL},
           {pair_mask_2d_u8.typed_data(), has_pm ? static_cast<uint64_t>(pair_mask_2d_u8.size_bytes()) : 0ULL}})) {
    return ffi::Error::InvalidArgument("afm_jax_pf_pairformer_bwd: overlapping writable/input buffers");
  }

  AfmPfPairformerBwdArgs args{};
  args.struct_bytes = static_cast<uint32_t>(sizeof(AfmPfPairformerBwdArgs));
  args.cfg = cfg;
  args.ds_out = has_single ? ds_out.typed_data() : nullptr;
  args.dz_out = dz_out.typed_data();
  args.ds_in = has_single ? ds_in->typed_data() : nullptr;
  args.dz_in = dz_in->typed_data();
  args.seq_mask_u8 = has_sm ? seq_mask_u8.typed_data() : nullptr;
  args.pair_mask_2d_u8 = has_pm ? pair_mask_2d_u8.typed_data() : nullptr;
  args.slab = slab.typed_data();
  args.slab_bytes = static_cast<uint64_t>(slab.size_bytes());
  args.tape_in = (tape_b > 0ULL) ? tape_in.typed_data() : nullptr;
  args.tape_bytes = tape_b;
  args.scratch = scratch->typed_data();
  args.scratch_bytes = static_cast<uint64_t>(scratch->size_bytes());
  args.cublas_ws = cublas_ws->typed_data();
  args.cublas_ws_bytes = static_cast<uint64_t>(cublas_ws->size_bytes());
  args.flags = 0u;
  return to_ffi_err(afm_pf_pairformer_bwd(&args, to_stream_ptr(stream)), kWhere);
}

}  // namespace afm::jax_ffi::pf

extern "C" {
AFM_PF_EXPORT XLA_FFI_Error* afm_jax_pf_pairformer_fwd(XLA_FFI_CallFrame* call_frame);
AFM_PF_EXPORT XLA_FFI_Error* afm_jax_pf_pair_only_fwd(XLA_FFI_CallFrame* call_frame);
AFM_PF_EXPORT XLA_FFI_Error* afm_jax_pf_msa_module_fwd(XLA_FFI_CallFrame* call_frame);
AFM_PF_EXPORT XLA_FFI_Error* afm_jax_pf_diff_transformer_fwd(XLA_FFI_CallFrame* call_frame);
AFM_PF_EXPORT XLA_FFI_Error* afm_jax_pf_pairformer_bwd(XLA_FFI_CallFrame* call_frame);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    afm_jax_pf_pairformer_fwd,
    afm::jax_ffi::pf::PairformerFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>()  // s_in
        .Arg<ffi::Buffer<ffi::BF16>>()  // z_in
        .Arg<ffi::Buffer<ffi::U8>>()    // seq_mask_u8
        .Arg<ffi::Buffer<ffi::U8>>()    // pair_mask_2d_u8
        .Arg<ffi::Buffer<ffi::U8>>()    // slab
        .Attr<int32_t>("arch_id")
        .Attr<int32_t>("model_kind")
        .Attr<int32_t>("op_flags_lo")
        .Attr<int32_t>("op_flags_hi")
        .Attr<int32_t>("num_blocks")
        .Attr<int32_t>("c_z_mid")
        .Attr<int32_t>("h_tri")
        .Attr<int32_t>("d_tri")
        .Attr<int32_t>("h_s")
        .Attr<int32_t>("d_s")
        .Attr<int32_t>("trans_factor")
        .Attr<float>("ln_eps_f32")
        .Attr<int32_t>("norm_kind")
        .Attr<int32_t>("norm_has_offset")
        .Attr<int32_t>("save_for_bwd")
        .Attr<int32_t>("vram_budget_lo")
        .Attr<int32_t>("vram_budget_hi")
        .Ret<ffi::Buffer<ffi::BF16>>()  // s_out
        .Ret<ffi::Buffer<ffi::BF16>>()  // z_out
        .Ret<ffi::Buffer<ffi::U8>>()    // tape_out
        .Ret<ffi::Buffer<ffi::U8>>()    // scratch
        .Ret<ffi::Buffer<ffi::U8>>());  // cublas_ws

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    afm_jax_pf_pair_only_fwd,
    afm::jax_ffi::pf::PairOnlyFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>()  // z_in
        .Arg<ffi::Buffer<ffi::U8>>()    // seq_mask_u8
        .Arg<ffi::Buffer<ffi::U8>>()    // pair_mask_2d_u8
        .Arg<ffi::Buffer<ffi::U8>>()    // slab
        .Attr<int32_t>("arch_id")
        .Attr<int32_t>("model_kind")
        .Attr<int32_t>("op_flags_lo")
        .Attr<int32_t>("op_flags_hi")
        .Attr<int32_t>("num_blocks")
        .Attr<int32_t>("c_z_mid")
        .Attr<int32_t>("h_tri")
        .Attr<int32_t>("d_tri")
        .Attr<int32_t>("trans_factor")
        .Attr<float>("ln_eps_f32")
        .Attr<int32_t>("norm_kind")
        .Attr<int32_t>("norm_has_offset")
        .Ret<ffi::Buffer<ffi::BF16>>()  // z_out
        .Ret<ffi::Buffer<ffi::U8>>()    // scratch
        .Ret<ffi::Buffer<ffi::U8>>());  // cublas_ws

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    afm_jax_pf_msa_module_fwd,
    afm::jax_ffi::pf::MsaModuleFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>()  // m_in
        .Arg<ffi::Buffer<ffi::BF16>>()  // z_in
        .Arg<ffi::Buffer<ffi::U8>>()    // seq_mask_u8
        .Arg<ffi::Buffer<ffi::U8>>()    // msa_mask_u8
        .Arg<ffi::Buffer<ffi::U8>>()    // pair_mask_2d_u8
        .Arg<ffi::Buffer<ffi::F32>>()   // seq_weights_f32
        .Arg<ffi::Buffer<ffi::U8>>()    // slab
        .Attr<int32_t>("arch_id")
        .Attr<int32_t>("model_kind")
        .Attr<int32_t>("op_flags_lo")
        .Attr<int32_t>("op_flags_hi")
        .Attr<int32_t>("num_blocks")
        .Attr<int32_t>("c_z_mid")
        .Attr<int32_t>("h_tri")
        .Attr<int32_t>("d_tri")
        .Attr<int32_t>("h_m")
        .Attr<int32_t>("d_m")
        .Attr<int32_t>("trans_factor")
        .Attr<float>("ln_eps_f32")
        .Attr<int32_t>("norm_kind")
        .Attr<int32_t>("norm_has_offset")
        .Ret<ffi::Buffer<ffi::BF16>>()  // m_out
        .Ret<ffi::Buffer<ffi::BF16>>()  // z_out
        .Ret<ffi::Buffer<ffi::U8>>()    // scratch
        .Ret<ffi::Buffer<ffi::U8>>());  // cublas_ws

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    afm_jax_pf_diff_transformer_fwd,
    afm::jax_ffi::pf::DiffTransformerFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>()  // a_in
        .Arg<ffi::Buffer<ffi::BF16>>()  // s_cond
        .Arg<ffi::Buffer<ffi::BF16>>()  // z_in
        .Arg<ffi::Buffer<ffi::BF16>>()  // pair_bias_in
        .Arg<ffi::Buffer<ffi::U8>>()    // seq_mask_u8
        .Arg<ffi::Buffer<ffi::U8>>()    // pair_mask_2d_u8
        .Arg<ffi::Buffer<ffi::U8>>()    // slab
        .Attr<int32_t>("arch_id")
        .Attr<int32_t>("model_kind")
        .Attr<int32_t>("op_flags_lo")
        .Attr<int32_t>("op_flags_hi")
        .Attr<int32_t>("num_blocks")
        .Attr<int32_t>("h_s")
        .Attr<int32_t>("d_s")
        .Attr<int32_t>("trans_factor")
        .Attr<float>("ln_eps_f32")
        .Attr<int32_t>("norm_kind")
        .Attr<int32_t>("norm_has_offset")
        .Ret<ffi::Buffer<ffi::BF16>>()  // a_out
        .Ret<ffi::Buffer<ffi::U8>>()    // scratch
        .Ret<ffi::Buffer<ffi::U8>>());  // cublas_ws

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    afm_jax_pf_pairformer_bwd,
    afm::jax_ffi::pf::PairformerBwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>()  // ds_out
        .Arg<ffi::Buffer<ffi::BF16>>()  // dz_out
        .Arg<ffi::Buffer<ffi::U8>>()    // seq_mask_u8
        .Arg<ffi::Buffer<ffi::U8>>()    // pair_mask_2d_u8
        .Arg<ffi::Buffer<ffi::U8>>()    // slab
        .Arg<ffi::Buffer<ffi::U8>>()    // tape_in
        .Attr<int32_t>("arch_id")
        .Attr<int32_t>("model_kind")
        .Attr<int32_t>("op_flags_lo")
        .Attr<int32_t>("op_flags_hi")
        .Attr<int32_t>("num_blocks")
        .Attr<int32_t>("c_z_mid")
        .Attr<int32_t>("h_tri")
        .Attr<int32_t>("d_tri")
        .Attr<int32_t>("h_s")
        .Attr<int32_t>("d_s")
        .Attr<int32_t>("trans_factor")
        .Attr<float>("ln_eps_f32")
        .Attr<int32_t>("norm_kind")
        .Attr<int32_t>("norm_has_offset")
        .Attr<int32_t>("vram_budget_lo")
        .Attr<int32_t>("vram_budget_hi")
        .Ret<ffi::Buffer<ffi::BF16>>()  // ds_in
        .Ret<ffi::Buffer<ffi::BF16>>()  // dz_in
        .Ret<ffi::Buffer<ffi::U8>>()    // scratch
        .Ret<ffi::Buffer<ffi::U8>>());  // cublas_ws

#endif  // defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && !defined(TC2_NO_XLA_FFI)
