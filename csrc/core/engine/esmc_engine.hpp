// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Internal ESMC-300M / ESMC-600M / ESMC-6B / ESM2-3B Transformer engine API and
// single-source-of-truth 256B-aligned slab, compact/resident tape, and
// scratch layout planner.
// ZERO XLA, JAX, PyTorch, pybind11, or CUDA headers permitted.
#pragma once

#include <cstdint>

#include "../abi/afm_esmc_api.h"

namespace ariax_formers::esmc {

constexpr uint64_t kEsmcSlabMagic = 0x41464D45534D4331ULL;  // "AFMESMC1"

struct EsmcSlabHeader {
  uint64_t magic;
  uint32_t api_version;
  uint32_t arch_id;
  uint32_t n_layers;
  uint32_t d_model;
  uint32_t n_heads;
  uint32_t head_dim;
  uint32_t ff_hidden;
  uint32_t eff_fp8_mode;       // 0=BF16, 1=row-wise E4M3, 2=block-32 MXFP8 (sm_120a)
  uint8_t attn_ln_has_bias;
  uint8_t ffn_ln_has_bias;
  uint8_t act_is_gelu;
  uint8_t fp8_bf16_endpoints;
  uint8_t no_qk_ln;
  uint8_t has_proj_bias;
  uint8_t _pad[2];
  uint64_t data_offset;
  uint64_t block_stride_bytes;
  uint64_t total_slab_bytes;
  uint64_t reserved[23];
};
static_assert(sizeof(EsmcSlabHeader) == AFM_ESMC_ALIGN, "EsmcSlabHeader must be 256 bytes");

struct EsmcBlockOffsets {
  uint64_t attn_ln_w = 0;    // [d] FP32
  uint64_t attn_ln_b = 0;    // [d] FP32 (0 iff !eff_attn_ln_has_bias)
  uint64_t w_qkv = 0;        // [3*d, d] BF16 or E4M3
  uint64_t w_qkv_scale = 0;  // eff_fp8==1: [3*d] FP32; eff_fp8==2: [3*d, d/32] UE8M0; 0 iff BF16
  uint64_t q_ln_w = 0;       // [d] FP32 (bias-free full-dim Q-LN gamma)
  uint64_t k_ln_w = 0;       // [d] FP32 (bias-free full-dim K-LN gamma)
  uint64_t w_o = 0;          // [d, d] BF16 or E4M3
  uint64_t w_o_scale = 0;    // eff_fp8==1: [d] FP32; eff_fp8==2: [d, d/32] UE8M0
  uint64_t ffn_ln_w = 0;     // [d] FP32
  uint64_t ffn_ln_b = 0;     // [d] FP32 (0 iff !eff_ffn_ln_has_bias)
  uint64_t w_12 = 0;         // [ff_in, d] BF16 or E4M3 (ff_in = is_gelu ? ff : 2*ff)
  uint64_t w_12_scale = 0;   // eff_fp8==1: [ff_in] FP32; eff_fp8==2: [ff_in, d/32] UE8M0
  uint64_t w_3 = 0;          // [d, ff] BF16 or E4M3
  uint64_t w_3_scale = 0;    // eff_fp8==1: [d] FP32; eff_fp8==2: [d, ff/32] UE8M0
  uint64_t b_qkv = 0;        // [3*d] FP32 (0 iff !has_proj_bias)
  uint64_t b_o = 0;          // [d] FP32 (0 iff !has_proj_bias)
  uint64_t b_up = 0;         // [ff_in] FP32 (0 iff !has_proj_bias)
  uint64_t b_down = 0;       // [d] FP32 (0 iff !has_proj_bias)
  uint64_t block_stride_bytes = 0;
  uint64_t bf16_block_stride_bytes = 0;  // Used for layer 0 / n_layers-1 when fp8_bf16_endpoints==1
  uint64_t data_offset = 0;
  uint64_t total_slab_bytes = 0;
  uint8_t eff_fp8_mode = 0;              // 0=BF16, 1=row-wise E4M3, 2=block-32 MXFP8
  uint8_t fp8_bf16_endpoints = 0;
  uint8_t act_is_gelu = 0;
  uint8_t eff_attn_ln_has_bias = 0;
  uint8_t eff_ffn_ln_has_bias = 0;
  uint8_t no_qk_ln = 0;
  uint8_t has_proj_bias = 0;
  uint8_t _pad[1] = {};
};

// Backward tape layout:
//   - T0_COMPACT:  x_in[n_layers, B, L, d] FP32 + lse[n_layers, B, H, L] FP32
//                  (ESMC-6B B=4, L=127: 396.9 MiB + 6.2 MiB = 403.1 MiB)
//   - T1_RESIDENT: BF16 (xh_attn, xh_ffn, qkv, o_bhl, ffn_ab) + FP32 (lse, rstd_attn, rstd_ffn)
//                  (ESMC-6B B=4, L=127: ~2.215 GiB; skips all 4 fwd recompute ops in bwd
//                  and preserves exact FP32 LayerNorm derivative statistics!)
struct EsmcTapeLayout {
  uint8_t tape_tier = AFM_ESMC_TAPE_T0_COMPACT;
  uint8_t _pad[7] = {};
  uint64_t x_in_off = 0;         // T0: FP32 x_in; T1: BF16 normalized xh_attn
  uint64_t x_mid_off = 0;        // T1: BF16 normalized xh_ffn
  uint64_t qkv_off = 0;
  uint64_t o_bhl_off = 0;
  uint64_t ffn_ab_off = 0;
  uint64_t lse_off = 0;
  uint64_t rstd_attn_off = 0;    // T1: FP32 [n_layers, B*L] pre-attn LN rstd
  uint64_t rstd_ffn_off = 0;     // T1: FP32 [n_layers, B*L] pre-FFN LN rstd
  uint64_t x_layer_stride_bytes = 0;       // T0: align256(M*d*4); T1: align256(M*d*2)
  uint64_t x_mid_layer_stride_bytes = 0;   // T1: align256(M*d*2)
  uint64_t qkv_layer_stride_bytes = 0;     // T1: align256(M*3*d*2)
  uint64_t o_bhl_layer_stride_bytes = 0;   // T1: align256(B*H*L*64*2)
  uint64_t ffn_ab_layer_stride_bytes = 0;  // T1: align256(M*ff_in*2)
  uint64_t lse_layer_stride_bytes = 0;     // align256(B*H*L*4)
  uint64_t rstd_layer_stride_bytes = 0;    // T1: align256(M*4)
  uint64_t total_bytes = 0;
};

struct EsmcScratchLayout {
  uint32_t m_pad = 0;  // (B * L + 31) & ~31 (32-token aligned for FP8/MXFP8 Tensor Cores)
  uint32_t _pad0 = 0;

  // Forward scratch offsets (256B aligned).
  uint64_t x_res_fp32 = 0;    // [M, d] FP32
  uint64_t x_norm = 0;        // [M, d] BF16
  uint64_t qkv = 0;           // [M, 3*d] BF16
  uint64_t q_bhl = 0;         // [B*H*L, 64] BF16
  uint64_t k_bhl = 0;         // [B*H*L, 64] BF16
  uint64_t v_bhl = 0;         // [B*H*L, 64] BF16
  uint64_t o_bhl = 0;         // [B*H*L, 64] BF16
  uint64_t ffn_ab = 0;        // [M, ff_in] BF16 (ff_in = is_gelu ? ff : 2*ff)
  uint64_t ffn_h = 0;         // [M, ff] BF16
  uint64_t delta = 0;         // [M, d] BF16
  uint64_t rope_cos_sin = 0;  // [L, 64] FP32 (cos[L,32], sin[L,32] precomputed once/call)
  uint64_t act_e4m3 = 0;      // [m_pad, max_dim] uint8 (eff_fp8 != 0; ZERO BF16 w_deq!)
  uint64_t act_scale = 0;     // [m_pad] FP32 (eff_fp8 == 1)
  uint64_t act_ue8m0 = 0;     // [m_pad, max_dim/32] uint8 (eff_fp8 == 2)
  uint64_t gemm_out_tmp = 0;  // [m_pad, max_dim] BF16 (eff_fp8 == 1)
  uint64_t fwd_bytes = 0;

  // Backward scratch offsets (256B aligned; disjoint from saved tape).
  uint64_t bwd_dx_res_fp32 = 0;   // [M, d] FP32
  uint64_t bwd_x_mid_fp32 = 0;    // [M, d] FP32 (T0 only; 0 in T1_RESIDENT)
  uint64_t bwd_x_norm = 0;        // [M, d] BF16
  uint64_t bwd_qkv = 0;           // [M, 3*d] BF16 (T0 only; 0 in T1_RESIDENT)
  uint64_t bwd_q_bhl = 0;         // [B*H*L, 64] BF16
  uint64_t bwd_k_bhl = 0;         // [B*H*L, 64] BF16
  uint64_t bwd_v_bhl = 0;         // [B*H*L, 64] BF16
  uint64_t bwd_o_bhl = 0;         // [B*H*L, 64] BF16 (T0 only; 0 in T1_RESIDENT)
  uint64_t bwd_do_bhl = 0;        // [B*H*L, 64] BF16
  uint64_t bwd_dq_bhl = 0;        // [B*H*L, 64] BF16
  uint64_t bwd_dk_bhl = 0;        // [B*H*L, 64] BF16
  uint64_t bwd_dv_bhl = 0;        // [B*H*L, 64] BF16
  uint64_t bwd_delta_i = 0;       // [B*H*L] FP32 (rowsum(O * dO))
  uint64_t bwd_dqkv = 0;          // [M, 3*d] BF16
  uint64_t bwd_ffn_ab = 0;        // [M, ff_in] BF16 (T0 only; 0 in T1_RESIDENT)
  uint64_t bwd_ffn_dab = 0;       // [M, ff_in] BF16
  uint64_t bwd_ffn_h = 0;         // [M, ff] BF16
  uint64_t bwd_delta = 0;         // [M, d] BF16
  uint64_t bwd_rope_cos_sin = 0;  // [L, 64] FP32 (cos[L,32], sin[L,32] precomputed once/call)
  uint64_t bwd_act_e4m3 = 0;      // [m_pad, max_dim] uint8 (eff_fp8 != 0)
  uint64_t bwd_act_scale = 0;     // [m_pad] FP32 (eff_fp8 == 1)
  uint64_t bwd_act_ue8m0 = 0;     // [m_pad, max_dim/32] uint8 (eff_fp8 == 2)
  uint64_t bwd_gemm_out_tmp = 0;  // [m_pad, max_dim] BF16 (eff_fp8 == 1)
  uint64_t bwd_w_t_e4m3 = 0;      // max(3*d*d, ff_in*d) uint8 (eff_fp8 != 0; 1B/wt transpose, NO BF16 dequant!)
  uint64_t bwd_w_t_ue8m0 = 0;     // max(3*d*d, ff_in*d)/32 uint8 (eff_fp8 == 2)
  uint64_t bwd_bytes = 0;
};

inline bool esmc_act_is_gelu(const AfmEsmcConfig& cfg) noexcept {
  return (cfg.op_flags & AFM_ESMC_FLAG_ACT_GELU) != 0ULL;
}

inline bool esmc_use_qk_ln(const AfmEsmcConfig& cfg) noexcept {
  return (cfg.op_flags & AFM_ESMC_FLAG_NO_QK_LN) == 0ULL;
}

inline bool esmc_has_proj_bias(const AfmEsmcConfig& cfg) noexcept {
  return (cfg.op_flags & AFM_ESMC_FLAG_PROJ_BIAS) != 0ULL;
}

inline uint8_t esmc_eff_attn_ln_has_bias(const AfmEsmcConfig& cfg) noexcept {
  return (cfg.attn_ln_has_bias != 0u || (cfg.op_flags & AFM_ESMC_FLAG_LN_BIAS) != 0ULL) ? 1u : 0u;
}

inline uint8_t esmc_eff_ffn_ln_has_bias(const AfmEsmcConfig& cfg) noexcept {
  return (cfg.ffn_ln_has_bias != 0u || (cfg.op_flags & AFM_ESMC_FLAG_LN_BIAS) != 0ULL) ? 1u : 0u;
}

inline uint8_t esmc_effective_fp8_mode(const AfmEsmcConfig& cfg) noexcept {
  if (cfg.arch_id < 89u) return AFM_ESMC_FP8_OFF;
  if (cfg.fp8_weight_mode == AFM_ESMC_FP8_MXFP8_BLK32) {
    if (cfg.arch_id >= 120u && (cfg.ff_hidden % 32u) == 0u && (cfg.d_model % 32u) == 0u) {
      return AFM_ESMC_FP8_MXFP8_BLK32;
    }
    return AFM_ESMC_FP8_WEIGHT_E4M3;
  }
  return (cfg.fp8_weight_mode == AFM_ESMC_FP8_WEIGHT_E4M3) ? AFM_ESMC_FP8_WEIGHT_E4M3 : AFM_ESMC_FP8_OFF;
}

inline int32_t esmc_validate_device_arch(
    const AfmEsmcConfig& cfg, const EsmcBlockOffsets& blk, uint32_t dev_sm) noexcept {
  if (dev_sm == 0u) return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
  if (cfg.arch_id > dev_sm) return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
  if (blk.eff_fp8_mode == AFM_ESMC_FP8_MXFP8_BLK32 && dev_sm < 120u) {
    return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
  }
  if (blk.eff_fp8_mode == AFM_ESMC_FP8_WEIGHT_E4M3 && dev_sm < 89u) {
    return AFM_ESMC_ERR_UNSUPPORTED_ARCH;
  }
  return AFM_ESMC_OK;
}

inline bool esmc_slab_header_matches(
    const EsmcSlabHeader& hdr, const AfmEsmcConfig& cfg, const EsmcBlockOffsets& blk) noexcept {
  return hdr.magic == kEsmcSlabMagic &&
         hdr.api_version == AFM_ESMC_API_VERSION &&
         hdr.n_layers == cfg.n_layers &&
         hdr.d_model == cfg.d_model &&
         hdr.n_heads == cfg.n_heads &&
         hdr.head_dim == cfg.head_dim &&
         hdr.ff_hidden == cfg.ff_hidden &&
         hdr.eff_fp8_mode == blk.eff_fp8_mode &&
         hdr.attn_ln_has_bias == blk.eff_attn_ln_has_bias &&
         hdr.ffn_ln_has_bias == blk.eff_ffn_ln_has_bias &&
         hdr.act_is_gelu == blk.act_is_gelu &&
         hdr.fp8_bf16_endpoints == blk.fp8_bf16_endpoints &&
         hdr.no_qk_ln == blk.no_qk_ln &&
         hdr.has_proj_bias == blk.has_proj_bias &&
         hdr.data_offset == blk.data_offset &&
         hdr.block_stride_bytes == blk.block_stride_bytes &&
         hdr.total_slab_bytes == blk.total_slab_bytes;
}

inline uint8_t esmc_layer_fp8_mode(
    const EsmcBlockOffsets& blk, uint32_t n_layers, uint32_t layer_idx) noexcept {
  if (!blk.eff_fp8_mode) return 0u;
  if (blk.fp8_bf16_endpoints && (layer_idx == 0u || layer_idx + 1u == n_layers)) return 0u;
  return blk.eff_fp8_mode;
}

inline uint64_t esmc_block_offset(
    const EsmcBlockOffsets& blk, uint32_t n_layers, uint32_t layer_idx) noexcept {
  if (!blk.fp8_bf16_endpoints || !blk.eff_fp8_mode) {
    return blk.data_offset + static_cast<uint64_t>(layer_idx) * blk.block_stride_bytes;
  }
  if (layer_idx == 0u) return blk.data_offset;
  if (layer_idx + 1u == n_layers) {
    const uint64_t n_interior = (n_layers > 2u) ? static_cast<uint64_t>(n_layers - 2u) : 0ULL;
    return blk.data_offset + blk.bf16_block_stride_bytes + n_interior * blk.block_stride_bytes;
  }
  return blk.data_offset + blk.bf16_block_stride_bytes +
         static_cast<uint64_t>(layer_idx - 1u) * blk.block_stride_bytes;
}

int32_t esmc_validate_config(const AfmEsmcConfig& cfg) noexcept;
int32_t esmc_compute_block_offsets(
    const AfmEsmcConfig& cfg, uint8_t eff_fp8, EsmcBlockOffsets* out_blk) noexcept;
int32_t esmc_compute_layout(
    const AfmEsmcConfig& cfg,
    EsmcBlockOffsets* out_blk,
    EsmcTapeLayout* out_tape,
    EsmcScratchLayout* out_scratch,
    AfmEsmcSizes* out_sizes) noexcept;

// Optional additive streaming esm_s_combine descriptor (zero afm_esmc_api.h edit).
// When combine_weights != nullptr and combine_out != nullptr, esmc_fwd_with_combine
// accumulates combine_out += w_l * h_l on the fly for l = 0..n_layers (h_0 = x_in,
// h_{l+1} = post-layer-l unnormalized residual, matching all_hidden_out[0..n_layers])
// without allocating [n_layers+1, B, L, d_model] in VRAM.
struct EsmcCombineArgs {
  const float* combine_weights = nullptr;  // [n_layers + 1] FP32 device weights.
  void* combine_out = nullptr;             // [B, L, d_model] FP32 or BF16 device output.
  uint8_t combine_out_is_fp32 = 1u;        // 1=FP32 (recommended), 0=BF16.
  uint8_t _pad[7] = {};
};

int32_t esmc_pack_slab(const AfmEsmcPackSlabArgs* args, void* stream) noexcept;
int32_t esmc_pack_slab_v2(const AfmEsmcPackSlabV2Args* args, void* stream) noexcept;
int32_t esmc_fwd(const AfmEsmcFwdArgs* args, void* stream) noexcept;
int32_t esmc_fwd_with_combine(
    const AfmEsmcFwdArgs* args,
    const EsmcCombineArgs* combine,
    void* stream) noexcept;
int32_t esmc_bwd(const AfmEsmcBwdArgs* args, void* stream) noexcept;

}  // namespace ariax_formers::esmc
