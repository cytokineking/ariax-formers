// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Thin XLA FFI adapter for the native CUDA ProteinMPNN / SolubleMPNN /
// LigandMPNN-decoder C-ABI engine (`afm_mpnn_*`, Option-1 Dual-DSO Split).
//
// Architectural invariants:
//   - ZERO CUDA headers, ZERO PyTorch headers, ZERO direct GPU runtime calls.
//   - ZERO csrc/core/core/ or csrc/core/engine/ headers.
//   - ZERO host allocations on the execution path, ZERO cudaMalloc, ZERO syncs
//     (100% CUDA-Graph and jax.jit capture safe).
//   - Delegates 100% of compute, sizing, and kernel launches to afm_mpnn_*
//     entrypoints in singleton libariax_formers_core via $ORIGIN.
//   - Registers 1 JAX XLA FFI handler:
//       afm_jax_mpnn_sample_fwd

#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>

#include "../core/abi/afm_mpnn_api.h"

namespace afm::jax_ffi::mpnn {

inline constexpr const char* kMpnnHandlerNames[1] = {
    "afm_jax_mpnn_sample_fwd",
};

inline uint64_t pack_u64(int32_t lo, int32_t hi) noexcept {
  return (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(lo));
}

inline const char* mpnn_status_str(int32_t st) noexcept {
  switch (st) {
    case AFM_MPNN_OK:
      return "AFM_MPNN_OK";
    case AFM_MPNN_ERR_INVALID_ARG:
      return "AFM_MPNN_ERR_INVALID_ARG";
    case AFM_MPNN_ERR_UNSUPPORTED_ARCH:
      return "AFM_MPNN_ERR_UNSUPPORTED_ARCH";
    case AFM_MPNN_ERR_OOM:
      return "AFM_MPNN_ERR_OOM";
    case AFM_MPNN_ERR_OVERFLOW:
      return "AFM_MPNN_ERR_OVERFLOW";
    case AFM_MPNN_ERR_CAPTURE_UNSAFE:
      return "AFM_MPNN_ERR_CAPTURE_UNSAFE";
    case AFM_MPNN_ERR_CUDA:
      return "AFM_MPNN_ERR_CUDA";
    case AFM_MPNN_ERR_UNSUPPORTED:
      return "AFM_MPNN_ERR_UNSUPPORTED";
    default:
      return "AFM_MPNN_ERR_UNKNOWN";
  }
}

inline bool is_valid_arch_id(uint32_t arch_id) noexcept {
  return arch_id == 0u || arch_id == 80u || arch_id == 86u ||
         arch_id == 89u || arch_id == 90u || arch_id == 100u ||
         arch_id == 120u;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out) return false;
  if (a != 0ULL && b > UINT64_MAX / a) return false;
  *out = a * b;
  return true;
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

inline bool build_mpnn_config(
    int32_t arch_id,
    int64_t batch_size,
    int64_t seq_len,
    int32_t k_neighbors,
    int32_t sample_mode,
    int32_t flags_lo,
    int32_t flags_hi,
    float scale,
    float eps,
    AfmMpnnConfig* out_cfg,
    std::string* err_msg) {
  if (!out_cfg) {
    if (err_msg) *err_msg = "internal: null out_cfg";
    return false;
  }
  AfmMpnnConfig cfg{};
  cfg.struct_bytes = static_cast<uint32_t>(sizeof(AfmMpnnConfig));
  cfg.version = AFM_MPNN_API_VERSION;
  if (!i32_nonneg_to_u32(arch_id, &cfg.arch_id) || !is_valid_arch_id(cfg.arch_id)) {
    if (err_msg) *err_msg = "invalid arch_id";
    return false;
  }
  if (batch_size <= 0 || batch_size > static_cast<int64_t>(AFM_MPNN_MAX_BATCH)) {
    if (err_msg) *err_msg = "B out of range [1..64]";
    return false;
  }
  if (seq_len <= 0 || seq_len > static_cast<int64_t>(AFM_MPNN_MAX_L)) {
    if (err_msg) *err_msg = "L out of range [1..2048]";
    return false;
  }
  cfg.B = static_cast<uint32_t>(batch_size);
  cfg.L = static_cast<uint32_t>(seq_len);
  if (!i32_nonneg_to_u32(k_neighbors, &cfg.K) ||
      cfg.K == 0u || cfg.K > AFM_MPNN_MAX_K || cfg.K > cfg.L) {
    if (err_msg) *err_msg = "k_neighbors out of range [1..min(64, L)]";
    return false;
  }
  cfg.C = AFM_MPNN_C;
  cfg.num_enc = AFM_MPNN_NUM_ENC;
  cfg.num_dec = AFM_MPNN_NUM_DEC;
  cfg.num_rbf = AFM_MPNN_NUM_RBF;
  cfg.vocab = AFM_MPNN_VOCAB;
  if (!i32_nonneg_to_u32(sample_mode, &cfg.sample_mode) ||
      cfg.sample_mode > static_cast<uint32_t>(AFM_MPNN_SAMPLE_MODE_JAX_GUMBEL)) {
    if (err_msg) *err_msg = "invalid sample_mode (expected 0, 1, or 2)";
    return false;
  }
  if (!std::isfinite(scale) || scale <= 0.0f) {
    if (err_msg) *err_msg = "scale must be finite and > 0";
    return false;
  }
  if (!std::isfinite(eps) || eps <= 0.0f) {
    if (err_msg) *err_msg = "eps must be finite and > 0";
    return false;
  }
  const uint64_t flags = pack_u64(flags_lo, flags_hi);
  if ((flags & ~AFM_MPNN_FLAG_VALID_MASK) != 0ULL) {
    if (err_msg) *err_msg = "unknown bit set in flags";
    return false;
  }
  cfg.scale = scale;
  cfg.eps = eps;
  cfg.flags = flags;
  *out_cfg = cfg;
  return true;
}

}  // namespace afm::jax_ffi::mpnn

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && !defined(TC2_NO_XLA_FFI)
#include <xla/ffi/api/c_api.h>
#include <xla/ffi/api/ffi.h>
namespace ffi = xla::ffi;

// Forward-declared opaque stream handle (zero CUDA toolkit header dependency).
struct CUstream_st;
using cudaStream_t = CUstream_st*;

namespace afm::jax_ffi::mpnn {

inline void* to_stream_ptr(cudaStream_t stream) noexcept {
  return static_cast<void*>(stream);
}

inline ffi::Error check_mpnn_api_version() {
  const uint32_t got = afm_mpnn_api_version();
  if (got != AFM_MPNN_API_VERSION) {
    return ffi::Error::InvalidArgument(
        "afm_mpnn_api_version mismatch: loaded " + std::to_string(got) +
        ", expected " + std::to_string(AFM_MPNN_API_VERSION));
  }
  return ffi::Error::Success();
}

inline ffi::Error to_ffi_err(int32_t st, const char* where) {
  if (st == AFM_MPNN_OK) return ffi::Error::Success();
  std::string msg = std::string(where) + ": " + mpnn_status_str(st);
  if (st == AFM_MPNN_ERR_INVALID_ARG || st == AFM_MPNN_ERR_UNSUPPORTED_ARCH ||
      st == AFM_MPNN_ERR_UNSUPPORTED) {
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

// ---------------------------------------------------------------------------
// afm_jax_mpnn_sample_fwd
// ---------------------------------------------------------------------------
static ffi::Error MpnnSampleFwdImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::U8> slab,
    ffi::Buffer<ffi::F32> X_backbone,
    ffi::Buffer<ffi::F32> mask,
    ffi::Buffer<ffi::S32> residue_idx,
    ffi::Buffer<ffi::S32> chain_labels,
    ffi::Buffer<ffi::F32> chain_mask,
    ffi::Buffer<ffi::S32> S_true,
    ffi::Buffer<ffi::S32> decoding_order,
    ffi::Buffer<ffi::F32> bias_per_res,
    ffi::Buffer<ffi::F32> temperature_per_res,
    ffi::Buffer<ffi::U8> omit_mask,
    ffi::Buffer<ffi::S32> group_offsets,
    ffi::Buffer<ffi::S32> group_nodes,
    ffi::Buffer<ffi::F32> group_weights,
    ffi::Buffer<ffi::F32> external_u_or_gumbel,
    int32_t arch_id,
    int32_t k_neighbors,
    int32_t sample_mode,
    int32_t flags_lo,
    int32_t flags_hi,
    int32_t num_groups,
    int32_t seed_lo,
    int32_t seed_hi,
    int32_t rng_offset_lo,
    int32_t rng_offset_hi,
    float scale,
    float eps,
    ffi::ResultBuffer<ffi::S32> S_out,
    ffi::ResultBuffer<ffi::F32> probs_out,
    ffi::ResultBuffer<ffi::F32> log_probs_out,
    ffi::ResultBuffer<ffi::U8> ws) {
  constexpr const char* kWhere = "afm_jax_mpnn_sample_fwd";
  if (auto err = check_mpnn_api_version(); err.failure()) return err;

  if (S_true.dimensions().size() != 2 || S_true.dimensions()[0] <= 0 || S_true.dimensions()[1] <= 0) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: S_true must be [B, L]");
  }
  const int64_t B64 = S_true.dimensions()[0];
  const int64_t L64 = S_true.dimensions()[1];

  AfmMpnnConfig cfg{};
  std::string err_msg;
  if (!build_mpnn_config(
          arch_id, B64, L64, k_neighbors, sample_mode, flags_lo, flags_hi,
          scale, eps, &cfg, &err_msg)) {
    return ffi::Error::InvalidArgument(std::string(kWhere) + ": " + err_msg);
  }

  const bool shared_graph = (cfg.flags & AFM_MPNN_FLAG_SHARED_GRAPH) != 0ULL;
  const bool tie_groups = (cfg.flags & AFM_MPNN_FLAG_TIE_GROUPS) != 0ULL;
  const bool ext_noise = (cfg.flags & AFM_MPNN_FLAG_EXTERNAL_NOISE) != 0ULL;
  const bool ret_probs = (cfg.flags & AFM_MPNN_FLAG_RETURN_PROBS) != 0ULL;
  const bool ret_log_probs = (cfg.flags & AFM_MPNN_FLAG_RETURN_LOG_PROBS) != 0ULL;
  const int64_t G64 = shared_graph ? 1 : B64;
  constexpr int64_t V64 = static_cast<int64_t>(AFM_MPNN_VOCAB);

  if (!check_dims(X_backbone, {G64, L64, 4, 3}) ||
      !check_dims(mask, {G64, L64}) ||
      !check_dims(residue_idx, {G64, L64}) ||
      !check_dims(chain_labels, {G64, L64}) ||
      !check_dims(chain_mask, {B64, L64})) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: backbone/mask/index shape mismatch");
  }

  const bool has_dord = !is_empty_1d(decoding_order);
  if (tie_groups) {
    if (has_dord && !check_dims(decoding_order, {B64, L64})) {
      return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: decoding_order must be [0] or [B, L]");
    }
  } else if (!check_dims(decoding_order, {B64, L64})) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: decoding_order must be [B, L] when !TIE_GROUPS");
  }

  uint32_t eff_num_groups = 0u;
  const bool has_goff = !is_empty_1d(group_offsets);
  const bool has_gnod = !is_empty_1d(group_nodes);
  const bool has_gwt = !is_empty_1d(group_weights);
  if (tie_groups) {
    if (!i32_nonneg_to_u32(num_groups, &eff_num_groups) ||
        eff_num_groups == 0u || eff_num_groups > cfg.L) {
      return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: num_groups out of range [1..L]");
    }
    if (!check_dims(group_offsets, {static_cast<int64_t>(eff_num_groups) + 1}) ||
        !check_dims(group_nodes, {L64}) ||
        (has_gwt && !check_dims(group_weights, {L64}))) {
      return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: tied CSR buffer shape mismatch");
    }
  } else if (has_goff || has_gnod || has_gwt) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: tied CSR buffers must be [0] when !TIE_GROUPS");
  }

  const bool has_bias = !is_empty_1d(bias_per_res);
  const bool has_temp = !is_empty_1d(temperature_per_res);
  const bool has_omit = !is_empty_1d(omit_mask);
  const bool has_ext = !is_empty_1d(external_u_or_gumbel);
  if ((has_bias && !check_dims(bias_per_res, {B64, L64, V64})) ||
      (has_temp && !check_dims(temperature_per_res, {B64, L64})) ||
      (has_omit && !check_dims(omit_mask, {B64, L64, V64}))) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: bias/temp/omit shape mismatch");
  }
  if (ext_noise) {
    if (!check_dims(external_u_or_gumbel, {B64, L64, V64})) {
      return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: external_u_or_gumbel must be [B, L, 21]");
    }
  } else if (has_ext) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: external_u_or_gumbel must be [0] when !EXTERNAL_NOISE");
  }

  if (!check_dims(*S_out, {B64, L64})) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: S_out must be [B, L]");
  }
  if (ret_probs) {
    if (!check_dims(*probs_out, {B64, L64, V64})) {
      return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: probs_out must be [B, L, 21]");
    }
  } else if (!is_empty_1d(*probs_out)) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: probs_out must be [0] when !RETURN_PROBS");
  }
  if (ret_log_probs) {
    if (!check_dims(*log_probs_out, {B64, L64, V64})) {
      return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: log_probs_out must be [B, L, 21]");
    }
  } else if (!is_empty_1d(*log_probs_out)) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: log_probs_out must be [0] when !RETURN_LOG_PROBS");
  }

  uint64_t slab_need = 0ULL;
  uint64_t ws_need = 0ULL;
  const int32_t qrc = afm_mpnn_query_sizes(&cfg, &slab_need, &ws_need);
  if (qrc != AFM_MPNN_OK) return to_ffi_err(qrc, kWhere);

  uint64_t slab_b = 0ULL, ws_b = 0ULL;
  if (slab.dimensions().size() != 1 || !buf_span_ok(slab, AFM_MPNN_ALIGN, &slab_b) ||
      slab_b < slab_need) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: slab size/alignment mismatch");
  }
  if (ws->dimensions().size() != 1 || !buf_span_ok(*ws, AFM_MPNN_ALIGN, &ws_b) ||
      ws_b < ws_need) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: ws size/alignment mismatch");
  }

  uint64_t x_b = 0, mask_b = 0, ridx_b = 0, clbl_b = 0, cm_b = 0, st_b = 0;
  uint64_t dord_b = 0, bias_b = 0, temp_b = 0, omit_b = 0;
  uint64_t goff_b = 0, gnod_b = 0, gwt_b = 0, ext_b = 0;
  uint64_t sout_b = 0, p_b = 0, lp_b = 0;
  if (!buf_span_ok(X_backbone, 0ULL, &x_b) ||
      !buf_span_ok(mask, 0ULL, &mask_b) ||
      !buf_span_ok(residue_idx, 0ULL, &ridx_b) ||
      !buf_span_ok(chain_labels, 0ULL, &clbl_b) ||
      !buf_span_ok(chain_mask, 0ULL, &cm_b) ||
      !buf_span_ok(S_true, 0ULL, &st_b) ||
      !buf_span_ok(decoding_order, 0ULL, &dord_b) ||
      !buf_span_ok(bias_per_res, 0ULL, &bias_b) ||
      !buf_span_ok(temperature_per_res, 0ULL, &temp_b) ||
      !buf_span_ok(omit_mask, 0ULL, &omit_b) ||
      !buf_span_ok(group_offsets, 0ULL, &goff_b) ||
      !buf_span_ok(group_nodes, 0ULL, &gnod_b) ||
      !buf_span_ok(group_weights, 0ULL, &gwt_b) ||
      !buf_span_ok(external_u_or_gumbel, 0ULL, &ext_b) ||
      !buf_span_ok(*S_out, 0ULL, &sout_b) ||
      !buf_span_ok(*probs_out, 0ULL, &p_b) ||
      !buf_span_ok(*log_probs_out, 0ULL, &lp_b)) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: buffer span error");
  }

  if (!check_disjoint_ranges(
          {{S_out->typed_data(), sout_b},
           {probs_out->typed_data(), p_b},
           {log_probs_out->typed_data(), lp_b},
           {ws->typed_data(), ws_b}},
          {{slab.typed_data(), slab_b},
           {X_backbone.typed_data(), x_b},
           {mask.typed_data(), mask_b},
           {residue_idx.typed_data(), ridx_b},
           {chain_labels.typed_data(), clbl_b},
           {chain_mask.typed_data(), cm_b},
           {S_true.typed_data(), st_b},
           {decoding_order.typed_data(), has_dord ? dord_b : 0ULL},
           {bias_per_res.typed_data(), has_bias ? bias_b : 0ULL},
           {temperature_per_res.typed_data(), has_temp ? temp_b : 0ULL},
           {omit_mask.typed_data(), has_omit ? omit_b : 0ULL},
           {group_offsets.typed_data(), (tie_groups && has_goff) ? goff_b : 0ULL},
           {group_nodes.typed_data(), (tie_groups && has_gnod) ? gnod_b : 0ULL},
           {group_weights.typed_data(), (tie_groups && has_gwt) ? gwt_b : 0ULL},
           {external_u_or_gumbel.typed_data(), ext_noise ? ext_b : 0ULL}})) {
    return ffi::Error::InvalidArgument("afm_jax_mpnn_sample_fwd: overlapping writable/input buffers");
  }

  const uint64_t seed = pack_u64(seed_lo, seed_hi);
  const uint64_t rng_offset = pack_u64(rng_offset_lo, rng_offset_hi);
  const int32_t rc = afm_mpnn_sample_fwd(
      to_stream_ptr(stream),
      &cfg,
      slab.typed_data(),
      X_backbone.typed_data(),
      mask.typed_data(),
      residue_idx.typed_data(),
      chain_labels.typed_data(),
      chain_mask.typed_data(),
      S_true.typed_data(),
      has_dord ? decoding_order.typed_data() : nullptr,
      has_bias ? bias_per_res.typed_data() : nullptr,
      has_temp ? temperature_per_res.typed_data() : nullptr,
      has_omit ? omit_mask.typed_data() : nullptr,
      eff_num_groups,
      (tie_groups && has_goff) ? group_offsets.typed_data() : nullptr,
      (tie_groups && has_gnod) ? group_nodes.typed_data() : nullptr,
      (tie_groups && has_gwt) ? group_weights.typed_data() : nullptr,
      ext_noise ? external_u_or_gumbel.typed_data() : nullptr,
      seed,
      rng_offset,
      S_out->typed_data(),
      ret_probs ? probs_out->typed_data() : nullptr,
      ret_log_probs ? log_probs_out->typed_data() : nullptr,
      ws->typed_data());
  return to_ffi_err(rc, kWhere);
}

}  // namespace afm::jax_ffi::mpnn

extern "C" {
AFM_MPNN_EXPORT XLA_FFI_Error* afm_jax_mpnn_sample_fwd(XLA_FFI_CallFrame* call_frame);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    afm_jax_mpnn_sample_fwd,
    afm::jax_ffi::mpnn::MpnnSampleFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::U8>>()   // slab
        .Arg<ffi::Buffer<ffi::F32>>()  // X_backbone
        .Arg<ffi::Buffer<ffi::F32>>()  // mask
        .Arg<ffi::Buffer<ffi::S32>>()  // residue_idx
        .Arg<ffi::Buffer<ffi::S32>>()  // chain_labels
        .Arg<ffi::Buffer<ffi::F32>>()  // chain_mask
        .Arg<ffi::Buffer<ffi::S32>>()  // S_true
        .Arg<ffi::Buffer<ffi::S32>>()  // decoding_order
        .Arg<ffi::Buffer<ffi::F32>>()  // bias_per_res
        .Arg<ffi::Buffer<ffi::F32>>()  // temperature_per_res
        .Arg<ffi::Buffer<ffi::U8>>()   // omit_mask
        .Arg<ffi::Buffer<ffi::S32>>()  // group_offsets
        .Arg<ffi::Buffer<ffi::S32>>()  // group_nodes
        .Arg<ffi::Buffer<ffi::F32>>()  // group_weights
        .Arg<ffi::Buffer<ffi::F32>>()  // external_u_or_gumbel
        .Attr<int32_t>("arch_id")
        .Attr<int32_t>("k_neighbors")
        .Attr<int32_t>("sample_mode")
        .Attr<int32_t>("flags_lo")
        .Attr<int32_t>("flags_hi")
        .Attr<int32_t>("num_groups")
        .Attr<int32_t>("seed_lo")
        .Attr<int32_t>("seed_hi")
        .Attr<int32_t>("rng_offset_lo")
        .Attr<int32_t>("rng_offset_hi")
        .Attr<float>("scale")
        .Attr<float>("eps")
        .Ret<ffi::Buffer<ffi::S32>>()   // S_out
        .Ret<ffi::Buffer<ffi::F32>>()   // probs_out
        .Ret<ffi::Buffer<ffi::F32>>()   // log_probs_out
        .Ret<ffi::Buffer<ffi::U8>>());  // ws

#endif  // defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && !defined(TC2_NO_XLA_FFI)
