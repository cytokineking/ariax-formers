// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Host C++20 StructureModule validation, deterministic sizing, and C-ABI dispatch.
// Zero raw CUDA allocations; all memory comes from caller/XLA-owned buffers.

#include "structure_module.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace tc2::trunk {
namespace {

struct AddrRange {
  uintptr_t lo = 0;
  uintptr_t hi = 0;
  bool writable = false;
  const char* name = "";
};

inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

inline bool make_range(
    const void* p, uint64_t bytes, bool writable, const char* name, AddrRange* out) noexcept {
  if (!p || bytes == 0) return true;
  const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
  if (bytes > static_cast<uint64_t>(std::numeric_limits<uintptr_t>::max() - lo)) {
    return false;
  }
  out->lo = lo;
  out->hi = lo + static_cast<uintptr_t>(bytes);
  out->writable = writable;
  out->name = name;
  return true;
}

inline bool push_range(
    std::vector<AddrRange>& rs, const void* p, uint64_t bytes, bool writable,
    const char* name) noexcept {
  if (!p || bytes == 0) return true;
  AddrRange r{};
  if (!make_range(p, bytes, writable, name, &r)) return false;
  rs.push_back(r);
  return true;
}

inline bool check_pairwise_no_writable_overlap(const std::vector<AddrRange>& rs) noexcept {
  for (size_t i = 0; i < rs.size(); ++i) {
    for (size_t j = i + 1; j < rs.size(); ++j) {
      if (!rs[i].writable && !rs[j].writable) continue;
      if (rs[i].lo < rs[j].hi && rs[j].lo < rs[i].hi) return false;
    }
  }
  return true;
}

inline Tc2Status validate_sm_dims(const Tc2SmDims* d) noexcept {
  if (!d) return TC2_ERR_INVALID_ARG;
  if (d->L == 0 || d->num_layers == 0 || d->num_layers > TC2_SM_MAX_LAYERS) {
    return TC2_ERR_INVALID_ARG;
  }
  if (d->c_s != TC2_SM_C_S || d->c_z != TC2_SM_C_Z || d->num_head != TC2_SM_H) {
    return TC2_ERR_INVALID_ARG;
  }
  if (d->use_dropout > 1 || d->stop_rot_gradient > 1 || d->rec0_bb_only > 1 ||
      d->save_for_bwd > 1 || d->use_bf16_pair_cache > 1 || d->use_tf32_gemm > 1 ||
      d->has_scalar_bias > 1) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!(std::isfinite(d->eps) && d->eps > 0.0f) ||
      !(std::isfinite(d->position_scale) && d->position_scale > 0.0f)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t L = d->L;
  uint64_t L2 = 0, tmp = 0;
  if (!sm_checked_mul(L, L, &L2) || !sm_checked_mul(L2, TC2_SM_C_Z, &tmp)) {
    return TC2_ERR_OVERFLOW;
  }
  if (L > static_cast<uint64_t>(INT32_MAX) / TC2_SM_C_OUT_IPA ||
      L2 > static_cast<uint64_t>(INT32_MAX) / TC2_SM_C_Z) {
    return TC2_ERR_OVERFLOW;
  }
  return TC2_OK;
}

inline Tc2Status validate_common_ctx_and_weights(
    const Tc2ExecContext* ctx,
    const Tc2SmWeightSlabDesc* wdesc,
    const Tc2SmWeightOffsets& wo,
    uint64_t req_scratch,
    uint64_t req_tape,
    bool need_tape) noexcept {
  if (!ctx || !wdesc) return TC2_ERR_INVALID_ARG;
  if (!ctx->weight_slab_base || !ptr_aligned(ctx->weight_slab_base, TC2_SM_SLAB_ALIGN)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t req_flags =
      TC2_SM_WFLAG_FP32_PACKED | TC2_SM_WFLAG_QKV_PACKED | TC2_SM_WFLAG_HAIKU_IN_OUT;
  if ((wdesc->flags & req_flags) != req_flags || wdesc->slab_bytes < wo.total_bytes) {
    return TC2_ERR_INVALID_ARG;
  }
  if (wdesc->expected_magic != 0u && wdesc->expected_magic != TC2_SM_WEIGHT_SLAB_VERSION) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!ctx->scratch_ptr || !ptr_aligned(ctx->scratch_ptr, TC2_SM_SLAB_ALIGN)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (ctx->scratch_bytes < req_scratch) return TC2_ERR_OOM;
  if (need_tape) {
    if (!ctx->tape_base || !ptr_aligned(ctx->tape_base, TC2_SM_SLAB_ALIGN)) {
      return TC2_ERR_INVALID_ARG;
    }
    if (ctx->tape_bytes < req_tape) return TC2_ERR_OOM;
  }
  if (!ctx->cublas_ws_ptr || !ptr_aligned(ctx->cublas_ws_ptr, TC2_SM_SLAB_ALIGN)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (ctx->cublas_ws_bytes < TC2_CUBLAS_WS_BYTES) return TC2_ERR_OOM;
  return TC2_OK;
}

inline Tc2Status validate_fwd_impl(
    const Tc2SmFwdArgs* a,
    Tc2SmWeightOffsets* out_wo,
    SmTapeLayout* out_tl,
    SmScratchLayout* out_sl) noexcept {
  if (!a || !a->ctx || !a->dims || !a->masks || !a->weight_desc) return TC2_ERR_INVALID_ARG;
  Tc2Status st = validate_sm_dims(a->dims);
  if (st != TC2_OK) return st;
  if (!a->masks->seq_mask_u8 || a->masks->L != a->dims->L) return TC2_ERR_INVALID_ARG;
  if (!a->aatype_i32 || !ptr_aligned(a->aatype_i32, 4ULL)) return TC2_ERR_INVALID_ARG;
  if (!a->single_in || !ptr_aligned(a->single_in, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (!a->pair_in || !ptr_aligned(a->pair_in, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (a->init_rigid_in && !ptr_aligned(a->init_rigid_in, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (!a->final_atom14_out || !ptr_aligned(a->final_atom14_out, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (!a->final_atom37_out || !ptr_aligned(a->final_atom37_out, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (!a->act_out || !ptr_aligned(a->act_out, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (a->traj_out && !ptr_aligned(a->traj_out, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (a->angles_out && !ptr_aligned(a->angles_out, 4ULL)) return TC2_ERR_INVALID_ARG;
  if (a->dims->use_dropout) {
    if (!a->keep_sm_u8 || !a->sm_kr_f32 || !ptr_aligned(a->sm_kr_f32, 4ULL)) {
      return TC2_ERR_INVALID_ARG;
    }
  } else if ((a->keep_sm_u8 != nullptr) != (a->sm_kr_f32 != nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }

  Tc2SmWeightOffsets wo{};
  if (!sm_build_weight_offsets(&wo)) return TC2_ERR_OVERFLOW;
  const SmTapeLayout tl = sm_build_tape_layout(*a->dims);
  const SmScratchLayout sl = sm_build_scratch_layout(*a->dims);
  if (!tl.valid || !sl.valid) return TC2_ERR_OVERFLOW;

  const bool need_tape = (a->dims->save_for_bwd != 0);
  st = validate_common_ctx_and_weights(
      a->ctx, a->weight_desc, wo, sl.total_bytes, tl.total_bytes, need_tape);
  if (st != TC2_OK) return st;

  const uint64_t L = a->dims->L;
  const uint64_t NL = a->dims->num_layers;
  const uint64_t L2 = L * L;
  std::vector<AddrRange> rs;
  rs.reserve(16);
  bool ok = true;
  ok &= push_range(rs, a->ctx->weight_slab_base, a->weight_desc->slab_bytes, false, "weights");
  ok &= push_range(rs, a->ctx->scratch_ptr, sl.total_bytes, true, "scratch");
  if (need_tape) ok &= push_range(rs, a->ctx->tape_base, tl.total_bytes, true, "tape");
  if (a->ctx->cublas_ws_ptr) {
    ok &= push_range(rs, a->ctx->cublas_ws_ptr, a->ctx->cublas_ws_bytes, true, "cublas_ws");
  }
  ok &= push_range(rs, a->masks->seq_mask_u8, L, false, "seq_mask");
  ok &= push_range(rs, a->aatype_i32, L * 4ULL, false, "aatype");
  ok &= push_range(rs, a->single_in, L * TC2_SM_C_S * 4ULL, false, "single_in");
  ok &= push_range(rs, a->pair_in, L2 * TC2_SM_C_Z * 4ULL, false, "pair_in");
  if (a->init_rigid_in) ok &= push_range(rs, a->init_rigid_in, L * 12ULL * 4ULL, false, "init_rigid");
  if (a->dims->use_dropout) {
    ok &= push_range(rs, a->keep_sm_u8, NL * 2ULL * L * TC2_SM_C_S, false, "keep_sm_u8");
    ok &= push_range(rs, a->sm_kr_f32, 4ULL, false, "sm_kr_f32");
  }
  if (a->traj_out) ok &= push_range(rs, a->traj_out, NL * L * 12ULL * 4ULL, true, "traj_out");
  ok &= push_range(rs, a->final_atom14_out, L * 14ULL * 3ULL * 4ULL, true, "atom14_out");
  ok &= push_range(rs, a->final_atom37_out, L * 37ULL * 3ULL * 4ULL, true, "atom37_out");
  if (a->angles_out) ok &= push_range(rs, a->angles_out, L * 14ULL * 4ULL, true, "angles_out");
  ok &= push_range(rs, a->act_out, L * TC2_SM_C_S * 4ULL, true, "act_out");
  if (!ok) return TC2_ERR_OVERFLOW;
  if (!check_pairwise_no_writable_overlap(rs)) return TC2_ERR_INVALID_ARG;

  if (out_wo) *out_wo = wo;
  if (out_tl) *out_tl = tl;
  if (out_sl) *out_sl = sl;
  return TC2_OK;
}

inline Tc2Status validate_bwd_impl(
    const Tc2SmBwdArgs* a,
    Tc2SmWeightOffsets* out_wo,
    SmTapeLayout* out_tl,
    SmScratchLayout* out_sl) noexcept {
  if (!a || !a->ctx || !a->dims || !a->masks || !a->weight_desc) return TC2_ERR_INVALID_ARG;
  Tc2Status st = validate_sm_dims(a->dims);
  if (st != TC2_OK) return st;
  if (!a->masks->seq_mask_u8 || a->masks->L != a->dims->L) return TC2_ERR_INVALID_ARG;
  if (!a->aatype_i32 || !ptr_aligned(a->aatype_i32, 4ULL)) return TC2_ERR_INVALID_ARG;
  if (!a->single_in || !ptr_aligned(a->single_in, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (!a->pair_in || !ptr_aligned(a->pair_in, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (a->init_rigid_in && !ptr_aligned(a->init_rigid_in, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (!a->d_single_out || !ptr_aligned(a->d_single_out, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (!a->d_pair_out || !ptr_aligned(a->d_pair_out, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (a->d_init_act_out && !ptr_aligned(a->d_init_act_out, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (a->d_traj_in && !ptr_aligned(a->d_traj_in, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (a->d_final_atom14_in && !ptr_aligned(a->d_final_atom14_in, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (a->d_final_atom37_in && !ptr_aligned(a->d_final_atom37_in, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (a->d_angles_in && !ptr_aligned(a->d_angles_in, 4ULL)) return TC2_ERR_INVALID_ARG;
  if (a->d_act_in && !ptr_aligned(a->d_act_in, 16ULL)) return TC2_ERR_INVALID_ARG;
  if (a->dims->use_dropout) {
    if (!a->keep_sm_u8 || !a->sm_kr_f32 || !ptr_aligned(a->sm_kr_f32, 4ULL)) {
      return TC2_ERR_INVALID_ARG;
    }
  } else if ((a->keep_sm_u8 != nullptr) != (a->sm_kr_f32 != nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }

  if (a->dims->save_for_bwd == 0) return TC2_ERR_INVALID_ARG;
  Tc2SmWeightOffsets wo{};
  if (!sm_build_weight_offsets(&wo)) return TC2_ERR_OVERFLOW;
  const SmTapeLayout tl = sm_build_tape_layout(*a->dims);
  const SmScratchLayout sl = sm_build_scratch_layout(*a->dims);
  if (!tl.valid || !sl.valid) return TC2_ERR_OVERFLOW;

  st = validate_common_ctx_and_weights(
      a->ctx, a->weight_desc, wo, sl.total_bytes, tl.total_bytes, true);
  if (st != TC2_OK) return st;

  const uint64_t L = a->dims->L;
  const uint64_t NL = a->dims->num_layers;
  const uint64_t L2 = L * L;
  std::vector<AddrRange> rs;
  rs.reserve(20);
  bool ok = true;
  ok &= push_range(rs, a->ctx->weight_slab_base, a->weight_desc->slab_bytes, false, "weights");
  ok &= push_range(rs, a->ctx->tape_base, tl.total_bytes, false, "tape_ro");
  ok &= push_range(rs, a->ctx->scratch_ptr, sl.total_bytes, true, "scratch");
  if (a->ctx->cublas_ws_ptr) {
    ok &= push_range(rs, a->ctx->cublas_ws_ptr, a->ctx->cublas_ws_bytes, true, "cublas_ws");
  }
  ok &= push_range(rs, a->masks->seq_mask_u8, L, false, "seq_mask");
  ok &= push_range(rs, a->aatype_i32, L * 4ULL, false, "aatype");
  ok &= push_range(rs, a->single_in, L * TC2_SM_C_S * 4ULL, false, "single_in");
  ok &= push_range(rs, a->pair_in, L2 * TC2_SM_C_Z * 4ULL, false, "pair_in");
  if (a->init_rigid_in) ok &= push_range(rs, a->init_rigid_in, L * 12ULL * 4ULL, false, "init_rigid");
  if (a->dims->use_dropout) {
    ok &= push_range(rs, a->keep_sm_u8, NL * 2ULL * L * TC2_SM_C_S, false, "keep_sm_u8");
    ok &= push_range(rs, a->sm_kr_f32, 4ULL, false, "sm_kr_f32");
  }
  if (a->d_traj_in) ok &= push_range(rs, a->d_traj_in, NL * L * 12ULL * 4ULL, false, "d_traj_in");
  if (a->d_final_atom14_in) {
    ok &= push_range(rs, a->d_final_atom14_in, L * 14ULL * 3ULL * 4ULL, false, "d_atom14_in");
  }
  if (a->d_final_atom37_in) {
    ok &= push_range(rs, a->d_final_atom37_in, L * 37ULL * 3ULL * 4ULL, false, "d_atom37_in");
  }
  if (a->d_angles_in) ok &= push_range(rs, a->d_angles_in, L * 14ULL * 4ULL, false, "d_angles_in");
  if (a->d_act_in) ok &= push_range(rs, a->d_act_in, L * TC2_SM_C_S * 4ULL, false, "d_act_in");
  ok &= push_range(rs, a->d_single_out, L * TC2_SM_C_S * 4ULL, true, "d_single_out");
  ok &= push_range(rs, a->d_pair_out, L2 * TC2_SM_C_Z * 4ULL, true, "d_pair_out");
  if (a->d_init_act_out) {
    ok &= push_range(rs, a->d_init_act_out, L * TC2_SM_C_S * 4ULL, true, "d_init_act_out");
  }
  if (!ok) return TC2_ERR_OVERFLOW;
  if (!check_pairwise_no_writable_overlap(rs)) return TC2_ERR_INVALID_ARG;

  if (out_wo) *out_wo = wo;
  if (out_tl) *out_tl = tl;
  if (out_sl) *out_sl = sl;
  return TC2_OK;
}

}  // namespace
}  // namespace tc2::trunk

extern "C" {

TC2_EXPORT Tc2Status tc2_trunk_sm_get_weight_offsets(Tc2SmWeightOffsets* out) {
  if (!out) return TC2_ERR_INVALID_ARG;
  return tc2::trunk::sm_build_weight_offsets(out) ? TC2_OK : TC2_ERR_OVERFLOW;
}

TC2_EXPORT Tc2Status tc2_trunk_sm_query_sizes(const Tc2SmDims* dims, Tc2SmSizes* out_sizes) {
  if (!dims || !out_sizes) return TC2_ERR_INVALID_ARG;
  Tc2Status st = tc2::trunk::validate_sm_dims(dims);
  if (st != TC2_OK) return st;
  Tc2SmWeightOffsets wo{};
  if (!tc2::trunk::sm_build_weight_offsets(&wo)) return TC2_ERR_OVERFLOW;
  const tc2::trunk::SmTapeLayout tl = tc2::trunk::sm_build_tape_layout(*dims);
  const tc2::trunk::SmScratchLayout sl = tc2::trunk::sm_build_scratch_layout(*dims);
  if (!tl.valid || !sl.valid) return TC2_ERR_OVERFLOW;
  out_sizes->weight_slab_bytes = wo.total_bytes;
  out_sizes->tape_bytes = tl.total_bytes;
  out_sizes->scratch_bytes = sl.total_bytes;
  out_sizes->cublas_ws_bytes = TC2_CUBLAS_WS_BYTES;
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_sm_validate_fwd_args(const Tc2SmFwdArgs* args) {
  return tc2::trunk::validate_fwd_impl(args, nullptr, nullptr, nullptr);
}

TC2_EXPORT Tc2Status tc2_trunk_sm_validate_bwd_args(const Tc2SmBwdArgs* args) {
  return tc2::trunk::validate_bwd_impl(args, nullptr, nullptr, nullptr);
}

TC2_EXPORT Tc2Status tc2_trunk_sm_warmup(int dev) {
#ifdef TC2_HAS_CUDA
  return tc2::trunk::sm_cuda_warmup(dev);
#else
  (void)dev;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

TC2_EXPORT Tc2Status tc2_trunk_sm_pack_weights(
    const Tc2ExecContext* ctx,
    const Tc2SmRawParams* raw,
    void* out_slab,
    uint64_t out_slab_bytes) {
#ifdef TC2_HAS_CUDA
  if (!ctx || !raw || !out_slab) return TC2_ERR_INVALID_ARG;
  if (!tc2::trunk::ptr_aligned(out_slab, TC2_SM_SLAB_ALIGN)) return TC2_ERR_INVALID_ARG;
  Tc2SmWeightOffsets wo{};
  if (!tc2::trunk::sm_build_weight_offsets(&wo)) return TC2_ERR_OVERFLOW;
  if (out_slab_bytes < wo.total_bytes) return TC2_ERR_OOM;
  std::vector<tc2::trunk::AddrRange> rs;
  rs.reserve(48);
  bool ok = tc2::trunk::push_range(rs, out_slab, wo.total_bytes, true, "out_slab");
  const std::pair<const void*, uint64_t> rps[] = {
      {raw->single_ln_scale, 384ULL * 4}, {raw->single_ln_offset, 384ULL * 4},
      {raw->init_proj_w, 384ULL * 384 * 4}, {raw->init_proj_b, 384ULL * 4},
      {raw->pair_ln_scale, 128ULL * 4}, {raw->pair_ln_offset, 128ULL * 4},
      {raw->attn2d_w, 128ULL * 12 * 4}, {raw->attn2d_b, 12ULL * 4},
      {raw->raw_point_weights, 12ULL * 4},
      {raw->q_scalar_w, 384ULL * 192 * 4}, {raw->k_scalar_w, 384ULL * 192 * 4},
      {raw->v_scalar_w, 384ULL * 192 * 4},
      {raw->q_point_w, 384ULL * 144 * 4}, {raw->q_point_b, 144ULL * 4},
      {raw->k_point_w, 384ULL * 144 * 4}, {raw->k_point_b, 144ULL * 4},
      {raw->v_point_w, 384ULL * 288 * 4}, {raw->v_point_b, 288ULL * 4},
      {raw->out_proj_w, 2112ULL * 384 * 4}, {raw->out_proj_b, 384ULL * 4},
      {raw->attn_ln_scale, 384ULL * 4}, {raw->attn_ln_offset, 384ULL * 4},
      {raw->trans_w[0], 384ULL * 384 * 4}, {raw->trans_b[0], 384ULL * 4},
      {raw->trans_w[1], 384ULL * 384 * 4}, {raw->trans_b[1], 384ULL * 4},
      {raw->trans_w[2], 384ULL * 384 * 4}, {raw->trans_b[2], 384ULL * 4},
      {raw->trans_ln_scale, 384ULL * 4}, {raw->trans_ln_offset, 384ULL * 4},
      {raw->quat_w, 384ULL * 6 * 4}, {raw->quat_b, 6ULL * 4},
      {raw->sc_in0_w, 384ULL * 128 * 4}, {raw->sc_in0_b, 128ULL * 4},
      {raw->sc_in1_w, 384ULL * 128 * 4}, {raw->sc_in1_b, 128ULL * 4},
      {raw->sc_r1a_w, 128ULL * 128 * 4}, {raw->sc_r1a_b, 128ULL * 4},
      {raw->sc_r1b_w, 128ULL * 128 * 4}, {raw->sc_r1b_b, 128ULL * 4},
      {raw->sc_r2a_w, 128ULL * 128 * 4}, {raw->sc_r2a_b, 128ULL * 4},
      {raw->sc_r2b_w, 128ULL * 128 * 4}, {raw->sc_r2b_b, 128ULL * 4},
      {raw->sc_ang_w, 128ULL * 14 * 4}, {raw->sc_ang_b, 14ULL * 4},
  };
  for (const auto& [p, bytes] : rps) {
    if (!p || !tc2::trunk::ptr_aligned(p, 4ULL)) return TC2_ERR_INVALID_ARG;
    ok &= tc2::trunk::push_range(rs, p, bytes, false, "raw_param");
  }
  if (!ok) return TC2_ERR_OVERFLOW;
  if (!tc2::trunk::check_pairwise_no_writable_overlap(rs)) return TC2_ERR_INVALID_ARG;
  return tc2::trunk::sm_cuda_pack_weights(ctx, raw, out_slab, out_slab_bytes);
#else
  (void)ctx;
  (void)raw;
  (void)out_slab;
  (void)out_slab_bytes;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

TC2_EXPORT Tc2Status tc2_trunk_sm_forward(const Tc2SmFwdArgs* args) {
  Tc2SmWeightOffsets wo{};
  tc2::trunk::SmTapeLayout tl{};
  tc2::trunk::SmScratchLayout sl{};
  Tc2Status st = tc2::trunk::validate_fwd_impl(args, &wo, &tl, &sl);
  if (st != TC2_OK) return st;
#ifdef TC2_HAS_CUDA
  return tc2::trunk::sm_cuda_forward(args, wo, tl, sl);
#else
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

TC2_EXPORT Tc2Status tc2_trunk_sm_backward(const Tc2SmBwdArgs* args) {
  Tc2SmWeightOffsets wo{};
  tc2::trunk::SmTapeLayout tl{};
  tc2::trunk::SmScratchLayout sl{};
  Tc2Status st = tc2::trunk::validate_bwd_impl(args, &wo, &tl, &sl);
  if (st != TC2_OK) return st;
#ifdef TC2_HAS_CUDA
  return tc2::trunk::sm_cuda_backward(args, wo, tl, sl);
#else
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

TC2_EXPORT Tc2Status tc2_trunk_sm_ipa_forward(const Tc2SmIpaFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weight_desc) {
    return TC2_ERR_INVALID_ARG;
  }
  Tc2Status st = tc2::trunk::validate_sm_dims(args->dims);
  if (st != TC2_OK) return st;
  if (!args->masks->seq_mask_u8 || args->masks->L != args->dims->L) return TC2_ERR_INVALID_ARG;
  if (!args->act_in || !args->pair_act_in || !args->bias_2d_in || !args->rot_in ||
      !args->trans_in || !args->out) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!tc2::trunk::ptr_aligned(args->act_in, 16ULL) ||
      !tc2::trunk::ptr_aligned(args->pair_act_in, 16ULL) ||
      !tc2::trunk::ptr_aligned(args->bias_2d_in, 16ULL) ||
      !tc2::trunk::ptr_aligned(args->rot_in, 4ULL) ||
      !tc2::trunk::ptr_aligned(args->trans_in, 4ULL) ||
      !tc2::trunk::ptr_aligned(args->out, 16ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  Tc2SmWeightOffsets wo{};
  if (!tc2::trunk::sm_build_weight_offsets(&wo)) return TC2_ERR_OVERFLOW;
  const tc2::trunk::SmScratchLayout sl = tc2::trunk::sm_build_scratch_layout(*args->dims);
  if (!sl.valid) return TC2_ERR_OVERFLOW;
  st = tc2::trunk::validate_common_ctx_and_weights(
      args->ctx, args->weight_desc, wo, sl.total_bytes, 0, false);
  if (st != TC2_OK) return st;
  const uint64_t L = args->dims->L;
  const uint64_t L2 = L * L;
  std::vector<tc2::trunk::AddrRange> rs;
  bool ok = true;
  ok &= tc2::trunk::push_range(rs, args->ctx->weight_slab_base, args->weight_desc->slab_bytes, false, "w");
  ok &= tc2::trunk::push_range(rs, args->ctx->scratch_ptr, sl.total_bytes, true, "sc");
  if (args->ctx->cublas_ws_ptr) {
    ok &= tc2::trunk::push_range(rs, args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes, true, "ws");
  }
  ok &= tc2::trunk::push_range(rs, args->masks->seq_mask_u8, L, false, "m");
  ok &= tc2::trunk::push_range(rs, args->act_in, L * TC2_SM_C_S * 4ULL, false, "a");
  ok &= tc2::trunk::push_range(rs, args->pair_act_in, L2 * TC2_SM_C_Z * 4ULL, false, "p");
  ok &= tc2::trunk::push_range(rs, args->bias_2d_in, L2 * TC2_SM_H * 4ULL, false, "b");
  ok &= tc2::trunk::push_range(rs, args->rot_in, L * 9ULL * 4ULL, false, "r");
  ok &= tc2::trunk::push_range(rs, args->trans_in, L * 3ULL * 4ULL, false, "t");
  ok &= tc2::trunk::push_range(rs, args->out, L * TC2_SM_C_S * 4ULL, true, "o");
  if (!ok) return TC2_ERR_OVERFLOW;
  if (!tc2::trunk::check_pairwise_no_writable_overlap(rs)) return TC2_ERR_INVALID_ARG;
#ifdef TC2_HAS_CUDA
  return tc2::trunk::sm_cuda_ipa_forward(args, wo, sl);
#else
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

TC2_EXPORT Tc2Status tc2_trunk_sm_ipa_backward(const Tc2SmIpaBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weight_desc) {
    return TC2_ERR_INVALID_ARG;
  }
  Tc2Status st = tc2::trunk::validate_sm_dims(args->dims);
  if (st != TC2_OK) return st;
  if (!args->masks->seq_mask_u8 || args->masks->L != args->dims->L) return TC2_ERR_INVALID_ARG;
  if (!args->act_in || !args->pair_act_in || !args->bias_2d_in || !args->rot_in ||
      !args->trans_in || !args->d_out_in || !args->d_act_out || !args->d_pair_act_out ||
      !args->d_bias_2d_out || !args->d_rot_out || !args->d_trans_out) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!tc2::trunk::ptr_aligned(args->act_in, 16ULL) ||
      !tc2::trunk::ptr_aligned(args->pair_act_in, 16ULL) ||
      !tc2::trunk::ptr_aligned(args->bias_2d_in, 16ULL) ||
      !tc2::trunk::ptr_aligned(args->rot_in, 4ULL) ||
      !tc2::trunk::ptr_aligned(args->trans_in, 4ULL) ||
      !tc2::trunk::ptr_aligned(args->d_out_in, 16ULL) ||
      !tc2::trunk::ptr_aligned(args->d_act_out, 16ULL) ||
      !tc2::trunk::ptr_aligned(args->d_pair_act_out, 16ULL) ||
      !tc2::trunk::ptr_aligned(args->d_bias_2d_out, 16ULL) ||
      !tc2::trunk::ptr_aligned(args->d_rot_out, 4ULL) ||
      !tc2::trunk::ptr_aligned(args->d_trans_out, 4ULL) ||
      (args->d_raw_point_weights_out != nullptr &&
       !tc2::trunk::ptr_aligned(args->d_raw_point_weights_out, 4ULL))) {
    return TC2_ERR_INVALID_ARG;
  }
  Tc2SmWeightOffsets wo{};
  if (!tc2::trunk::sm_build_weight_offsets(&wo)) return TC2_ERR_OVERFLOW;
  const tc2::trunk::SmScratchLayout sl = tc2::trunk::sm_build_scratch_layout(*args->dims);
  if (!sl.valid) return TC2_ERR_OVERFLOW;
  st = tc2::trunk::validate_common_ctx_and_weights(
      args->ctx, args->weight_desc, wo, sl.total_bytes, 0, false);
  if (st != TC2_OK) return st;
  const uint64_t L = args->dims->L;
  const uint64_t L2 = L * L;
  std::vector<tc2::trunk::AddrRange> rs;
  bool ok = true;
  ok &= tc2::trunk::push_range(rs, args->ctx->weight_slab_base, args->weight_desc->slab_bytes, false, "w");
  ok &= tc2::trunk::push_range(rs, args->ctx->scratch_ptr, sl.total_bytes, true, "sc");
  if (args->ctx->cublas_ws_ptr) {
    ok &= tc2::trunk::push_range(rs, args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes, true, "ws");
  }
  ok &= tc2::trunk::push_range(rs, args->masks->seq_mask_u8, L, false, "m");
  ok &= tc2::trunk::push_range(rs, args->act_in, L * TC2_SM_C_S * 4ULL, false, "a");
  ok &= tc2::trunk::push_range(rs, args->pair_act_in, L2 * TC2_SM_C_Z * 4ULL, false, "p");
  ok &= tc2::trunk::push_range(rs, args->bias_2d_in, L2 * TC2_SM_H * 4ULL, false, "b");
  ok &= tc2::trunk::push_range(rs, args->rot_in, L * 9ULL * 4ULL, false, "r");
  ok &= tc2::trunk::push_range(rs, args->trans_in, L * 3ULL * 4ULL, false, "t");
  ok &= tc2::trunk::push_range(rs, args->d_out_in, L * TC2_SM_C_S * 4ULL, false, "do");
  ok &= tc2::trunk::push_range(rs, args->d_act_out, L * TC2_SM_C_S * 4ULL, true, "da");
  ok &= tc2::trunk::push_range(rs, args->d_pair_act_out, L2 * TC2_SM_C_Z * 4ULL, true, "dp");
  ok &= tc2::trunk::push_range(rs, args->d_bias_2d_out, L2 * TC2_SM_H * 4ULL, true, "db");
  ok &= tc2::trunk::push_range(rs, args->d_rot_out, L * 9ULL * 4ULL, true, "dr");
  ok &= tc2::trunk::push_range(rs, args->d_trans_out, L * 3ULL * 4ULL, true, "dt");
  if (args->d_raw_point_weights_out != nullptr) {
    ok &= tc2::trunk::push_range(
        rs, args->d_raw_point_weights_out, TC2_SM_H * 4ULL, true, "drpw");
  }
  if (!ok) return TC2_ERR_OVERFLOW;
  if (!tc2::trunk::check_pairwise_no_writable_overlap(rs)) return TC2_ERR_INVALID_ARG;
#ifdef TC2_HAS_CUDA
  return tc2::trunk::sm_cuda_ipa_backward(args, wo, sl);
#else
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

}  // extern "C"
