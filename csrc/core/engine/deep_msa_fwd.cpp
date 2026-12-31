// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Phase 2A bounded-scratch T0 forward Evoformer driver (9 <= S <= 512, C_m=256, C_z=128, L <= 2048).
// Updates a single private m_work[S, L, 256] BF16 state in-place across independent chunk axes,
// precomputes opm_inv_norm[L, L] FP32 once per call, supports both opm_first=1 (multimer) and
// opm_first=0 (monomer), and dispatches the 5 pair sublayers via evoformer_48.cpp's T0 fast path.

#include "deep_msa_fwd.hpp"

#include "../core/tc2_trunk_internal.hpp"
#include "../core/tc2_weight_layout.hpp"

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace tc2::trunk {

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
namespace {
constexpr int kDeepMsaV2Opm = 1 << 0;
constexpr int kDeepMsaV2Row = 1 << 1;
constexpr int kDeepMsaV2Col = 1 << 2;
constexpr int kDeepMsaV2Trans = 1 << 3;
constexpr int kDeepMsaV2All = kDeepMsaV2Opm | kDeepMsaV2Row | kDeepMsaV2Col | kDeepMsaV2Trans;

// Evaluated once per process (zero getenv inside hot execution / CUDA graph capture).
inline const char* read_env_once(const char* name) noexcept {
  return std::getenv(name);
}

inline bool deep_msa_v2_enabled() noexcept {
  static const bool kEnabled = []() noexcept {
    const char* e = read_env_once("AFM_DEEP_MSA_V2");
    return !(e && e[0] == '0' && e[1] == '\0');
  }();
  return kEnabled;
}

// Granular per-sublayer V2 bitmask (bit0=OPM, bit1=MSARow, bit2=MSACol, bit3=MSATrans).
// Defaults to 0xF when AFM_DEEP_MSA_V2 is enabled, or 0x0 when AFM_DEEP_MSA_V2=0.
// When AFM_DEEP_MSA_V2_MASK is set to a valid decimal/hex integer (e.g. "0x1"), it overrides.
inline int deep_msa_v2_mask() noexcept {
  static const int kMask = []() noexcept {
    const int fallback = deep_msa_v2_enabled() ? kDeepMsaV2All : 0;
    const char* e = read_env_once("AFM_DEEP_MSA_V2_MASK");
    if (!e || e[0] == '\0') return fallback;
    char* end = nullptr;
    const long parsed = std::strtol(e, &end, 0);
    if (end == e || *end != '\0') return fallback;
    return static_cast<int>(parsed & kDeepMsaV2All);
  }();
  return kMask;
}
}  // namespace

// Defined in kernels/common/msa_deep_t0_tu.cu.
Tc2Status deep_msa_precompute_opm_inv_norm(
    cudaStream_t stream,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    float* inv_norm_out,
    int S, int L);
Tc2Status deep_msa_opm_fwd(
    const Tc2ExecContext& ctx,
    const DeepMsaT0Layout& lay,
    const Tc2SublayerWeightDesc& w_desc,
    const __nv_bfloat16* m_in,
    const __nv_bfloat16* z_in,
    __nv_bfloat16* z_out,
    const float* inv_norm,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    void* union_ptr,
    float eps,
    bool use_v2);
Tc2Status deep_msa_row_fwd(
    const Tc2ExecContext& ctx,
    const DeepMsaT0Layout& lay,
    const Tc2SublayerWeightDesc& w_desc,
    __nv_bfloat16* m_work,
    const __nv_bfloat16* z_cur,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    void* union_ptr,
    float eps,
    bool use_v2);
Tc2Status deep_msa_col_fwd(
    const Tc2ExecContext& ctx,
    const DeepMsaT0Layout& lay,
    const Tc2SublayerWeightDesc& w_desc,
    __nv_bfloat16* m_work,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    void* union_ptr,
    float eps,
    bool use_v2);
Tc2Status deep_msa_trans_fwd(
    const Tc2ExecContext& ctx,
    const DeepMsaT0Layout& lay,
    const Tc2SublayerWeightDesc& w_desc,
    __nv_bfloat16* m_work,
    const uint8_t* seq_mask,
    void* union_ptr,
    float eps,
    bool use_v2);
#endif

Tc2Status run_deep_msa_t0_fwd(
    const Tc2ExecContext& ctx,
    const Tc2Dims& dims,
    const Tc2MaskViews& masks,
    const Tc2TapePlan& plan,
    const DeepMsaFwdParams& params,
    Tc2ConstTensorView m_in,
    Tc2ConstTensorView z_in,
    Tc2TensorView m_out,
    Tc2TensorView z_out,
    void* tap_out_ptr,
    float* block_summary_ptr,
    DeepMsaPairStepFn pair_step_fn,
    void* pair_step_user_data) {
  if (!m_in.ptr || !z_in.ptr || !m_out.ptr || !z_out.ptr ||
      !masks.seq_mask_u8 || !masks.msa_mask_u8 || !pair_step_fn) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_deep_msa_t0_shape(dims.L, dims.N_msa) ||
      dims.C_m != kDeepMsaCm || dims.C_z != kDeepMsaCz ||
      dims.N_blocks == 0u || dims.N_blocks > TC2_MAX_EVOFORMER_BLOCKS ||
      plan.preset_effective != TC2_TAPE_TIER_0_NONE ||
      plan.num_blocks > TC2_MAX_EVOFORMER_BLOCKS || dims.N_blocks > plan.num_blocks ||
      plan.abi_version != TC2_TRUNK_ABI_VERSION || plan.arch_id != ctx.arch_id ||
      plan.L != dims.L || plan.N_msa != dims.N_msa) {
    return TC2_ERR_INVALID_ARG;
  }
  if (params.use_dropout != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!ctx.cublas_ws_ptr || ctx.cublas_ws_bytes < TC2_CUBLAS_WS_BYTES) {
    return TC2_ERR_INVALID_ARG;
  }
  const int32_t effective_tap =
      (params.block_tap_idx == -1) ? static_cast<int32_t>(dims.N_blocks - 1u) : params.block_tap_idx;
  if (effective_tap < 0 || effective_tap >= static_cast<int32_t>(dims.N_blocks)) {
    return TC2_ERR_INVALID_ARG;
  }

  uint64_t pair_extra = 0ULL;
  if (!compute_deep_msa_pair_extra_bytes(plan.arch_id, dims.L, &pair_extra)) {
    return TC2_ERR_OVERFLOW;
  }
  if (plan.peak_scratch_bytes < pair_extra) {
    return TC2_ERR_INVALID_ARG;
  }
  // Recover pair_peak_t0_bytes from plan by verifying against exact DeepMsaT0Layout.
  DeepMsaT0Layout base_lay{};
  if (!compute_deep_msa_t0_layout(plan.arch_id, dims.L, dims.N_msa, 0ULL, 0ULL, &base_lay)) {
    return TC2_ERR_OVERFLOW;
  }
  if (!ctx.scratch_ptr || ctx.scratch_bytes < plan.peak_scratch_bytes ||
      plan.peak_scratch_bytes < base_lay.total_scratch_bytes) {
    return TC2_ERR_OOM;
  }
  // Compute exact union capacity available after persistent region.
  const uint64_t avail_union =
      (ctx.scratch_bytes & ~(static_cast<uint64_t>(TC2_CACHE_ALIGN) - 1ULL)) - base_lay.union_off;
  if (avail_union < base_lay.union_bytes) {
    return TC2_ERR_OOM;
  }
  DeepMsaT0Layout lay = base_lay;
  lay.union_bytes = avail_union;
  lay.total_scratch_bytes = lay.union_off + lay.union_bytes;

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
  uint64_t m_raw_bytes = 0ULL, z_raw_bytes = 0ULL;
  if (!deep_msa_mul4(2ULL, dims.N_msa, dims.L, kDeepMsaCm, &m_raw_bytes) ||
      !deep_msa_mul4(2ULL, dims.L, dims.L, kDeepMsaCz, &z_raw_bytes)) {
    return TC2_ERR_OVERFLOW;
  }
  auto* scratch_u8 = static_cast<uint8_t*>(ctx.scratch_ptr);
  auto* m_work = reinterpret_cast<__nv_bfloat16*>(scratch_u8 + lay.m_work_off);
  auto* z_ping = reinterpret_cast<__nv_bfloat16*>(scratch_u8 + lay.z_ping_off);
  auto* z_pong = reinterpret_cast<__nv_bfloat16*>(scratch_u8 + lay.z_pong_off);
  auto* ln_stats = reinterpret_cast<float*>(scratch_u8 + lay.ln_stats_off);
  auto* opm_inv_norm = reinterpret_cast<float*>(scratch_u8 + lay.opm_inv_norm_off);
  void* union_ptr = scratch_u8 + lay.union_off;

  // 1. Copy m_in -> single private mutable m_work (zero m ping-pong; m_in stays read-only).
  Tc2Status st = tc2_trunk_copy_async(m_work, m_in.ptr, m_raw_bytes, ctx.stream);
  if (st != TC2_OK) return st;

  // 2. Precompute opm_inv_norm[L, L] FP32 ONCE for all 48 blocks (msa_mask is invariant).
  st = deep_msa_precompute_opm_inv_norm(
      static_cast<cudaStream_t>(ctx.stream),
      masks.seq_mask_u8, masks.msa_mask_u8, opm_inv_norm,
      static_cast<int>(dims.N_msa), static_cast<int>(dims.L));
  if (st != TC2_OK) return st;

  Tc2ExecContext pair_ctx = ctx;
  pair_ctx.scratch_ptr = union_ptr;
  pair_ctx.scratch_bytes = avail_union;

  const __nv_bfloat16* z_cur = static_cast<const __nv_bfloat16*>(z_in.ptr);
  const bool opm_first = (params.opm_first != 0u);
  const int v2_mask = deep_msa_v2_mask();
  const bool use_opm_v2 = (v2_mask & kDeepMsaV2Opm) != 0;
  const bool use_row_v2 = (v2_mask & kDeepMsaV2Row) != 0;
  const bool use_col_v2 = (v2_mask & kDeepMsaV2Col) != 0;
  const bool use_trans_v2 = (v2_mask & kDeepMsaV2Trans) != 0;

  for (uint32_t b = 0; b < dims.N_blocks; ++b) {
    const Tc2BlockWeightOffsets bw = wl_compute_block_offsets(ctx.arch_id, dims.N_blocks, b);
    const Tc2BlockTapeDesc& bt = plan.blocks[b];
    const bool last_blk = (b + 1u == dims.N_blocks);

    // Choose non-aliasing z_next and z_other strictly within {z_ping, z_pong}.
    __nv_bfloat16* z_next = (z_cur == z_pong) ? z_ping : z_pong;
    __nv_bfloat16* z_other = (z_next == z_pong) ? z_ping : z_pong;
    void* z_blk_out = last_blk ? z_out.ptr : static_cast<void*>(z_other);

    if (opm_first) {
      st = deep_msa_opm_fwd(
          ctx, lay, bw.opm, m_work, z_cur, z_next, opm_inv_norm,
          masks.seq_mask_u8, masks.msa_mask_u8, union_ptr, params.eps_msa, use_opm_v2);
      if (st != TC2_OK) return st;
      st = deep_msa_row_fwd(
          ctx, lay, bw.msa_row, m_work, z_next,
          masks.seq_mask_u8, masks.msa_mask_u8, union_ptr, params.eps_msa, use_row_v2);
      if (st != TC2_OK) return st;
      st = deep_msa_col_fwd(
          ctx, lay, bw.msa_col, m_work,
          masks.seq_mask_u8, masks.msa_mask_u8, union_ptr, params.eps_msa, use_col_v2);
      if (st != TC2_OK) return st;
      st = deep_msa_trans_fwd(
          ctx, lay, bw.msa_trans, m_work,
          masks.seq_mask_u8, union_ptr, params.eps_msa, use_trans_v2);
      if (st != TC2_OK) return st;
    } else {
      st = deep_msa_row_fwd(
          ctx, lay, bw.msa_row, m_work, z_cur,
          masks.seq_mask_u8, masks.msa_mask_u8, union_ptr, params.eps_msa, use_row_v2);
      if (st != TC2_OK) return st;
      st = deep_msa_col_fwd(
          ctx, lay, bw.msa_col, m_work,
          masks.seq_mask_u8, masks.msa_mask_u8, union_ptr, params.eps_msa, use_col_v2);
      if (st != TC2_OK) return st;
      st = deep_msa_trans_fwd(
          ctx, lay, bw.msa_trans, m_work,
          masks.seq_mask_u8, union_ptr, params.eps_msa, use_trans_v2);
      if (st != TC2_OK) return st;
      st = deep_msa_opm_fwd(
          ctx, lay, bw.opm, m_work, z_cur, z_next, opm_inv_norm,
          masks.seq_mask_u8, masks.msa_mask_u8, union_ptr, params.eps_msa, use_opm_v2);
      if (st != TC2_OK) return st;
    }

    st = pair_step_fn(
        pair_step_user_data, b, bw, bt, pair_ctx, ln_stats, z_next, z_other, z_blk_out);
    if (st != TC2_OK) return st;

    if (tap_out_ptr && effective_tap == static_cast<int32_t>(b)) {
      st = tc2_trunk_copy_async(tap_out_ptr, z_blk_out, z_raw_bytes, ctx.stream);
      if (st != TC2_OK) return st;
    }
    if (block_summary_ptr) {
      st = tc2_trunk_pair_summary_async(
          z_blk_out, static_cast<uint64_t>(dims.L) * dims.L * dims.C_z,
          block_summary_ptr + static_cast<size_t>(b) * 2, ctx.stream);
      if (st != TC2_OK) return st;
    }
    z_cur = static_cast<const __nv_bfloat16*>(z_blk_out);
  }

  // Copy final in-place MSA state -> caller-owned m_out.
  return tc2_trunk_copy_async(m_out.ptr, m_work, m_raw_bytes, ctx.stream);
#else
  (void)tap_out_ptr;
  (void)block_summary_ptr;
  (void)pair_step_fn;
  (void)pair_step_user_data;
  (void)lay;
  return TC2_ERR_UNSUPPORTED_ARCH;
#endif
}

}  // namespace tc2::trunk
