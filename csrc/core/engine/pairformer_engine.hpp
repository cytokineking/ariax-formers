// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Internal Pairformer / MSAModule / ESMFold2 / DiffusionTransformer engine API
// and single-source-of-truth 256B-aligned slab, scratch, and tape layout planner.
// ZERO XLA, JAX, PyTorch, or pybind11 headers permitted.
#pragma once

#include <cstdint>

#include "../abi/afm_pairformer_v2_api.h"

namespace ariax_formers::pf {

constexpr uint64_t kPfSlabMagic = 0x41464D5046563231ULL;  // "AFMPFV21"
constexpr uint64_t kPfNoOffset = UINT64_MAX;
constexpr uint32_t kPfOpmC = 32u;
constexpr uint32_t kPfTransChunkTokens = 32768u;
constexpr uint32_t kPfOpmTileI = 32u;
constexpr uint32_t kPfOpmTileJ = 256u;
constexpr uint32_t kPfPwaChunkTokens = 32768u;

template <typename T = void>
inline const T* pf_off_ptr(const uint8_t* base, uint64_t off) noexcept {
  return (off != kPfNoOffset) ? reinterpret_cast<const T*>(base + off) : nullptr;
}

struct PfSlabHeader {
  uint64_t magic;
  uint32_t api_version;
  uint32_t arch_id;
  uint32_t model_kind;
  uint32_t num_blocks;
  uint32_t C_z;
  uint32_t C_z_mid;
  uint32_t C_s;
  uint32_t C_m;
  uint32_t H_tri;
  uint32_t D_tri;
  uint32_t H_s;
  uint32_t D_s;
  uint32_t H_m;
  uint32_t D_m;
  uint32_t trans_factor;
  uint32_t _pad0;
  uint64_t op_flags;
  uint64_t data_offset;
  uint64_t block_stride_bytes;
  uint64_t total_slab_bytes;
  uint32_t C_s_cond;  // 0u => C_s (backward-compatible with legacy slabs)
  uint32_t _pad1;
  uint64_t reserved[18];
};
static_assert(sizeof(PfSlabHeader) == AFM_PF_ALIGN, "PfSlabHeader must be 256 bytes");

struct PfTriMulOffsets {
  uint64_t base_off = 0;
  uint64_t total_bytes = 0;
  uint64_t ln_in_s = kPfNoOffset;
  uint64_t ln_in_b = kPfNoOffset;
  uint64_t ln_out_s = kPfNoOffset;
  uint64_t ln_out_b = kPfNoOffset;
  uint64_t w_lp = kPfNoOffset;
  uint64_t w_lg = kPfNoOffset;
  uint64_t w_rp = kPfNoOffset;
  uint64_t w_rg = kPfNoOffset;
  uint64_t b_lp = kPfNoOffset;
  uint64_t b_lg = kPfNoOffset;
  uint64_t b_rp = kPfNoOffset;
  uint64_t b_rg = kPfNoOffset;
  uint64_t w_op = kPfNoOffset;
  uint64_t w_og = kPfNoOffset;
  uint64_t b_op = kPfNoOffset;
  uint64_t b_og = kPfNoOffset;
  uint8_t has_mxfp8 = 0;
  uint8_t _pad[7] = {};
  uint64_t w_lp_q = kPfNoOffset;  // Optional sm_120a MXFP8 E4M3 [C_mid, C_z].
  uint64_t w_lg_q = kPfNoOffset;
  uint64_t w_rp_q = kPfNoOffset;
  uint64_t w_rg_q = kPfNoOffset;
  uint64_t sw_lp = kPfNoOffset;   // Optional UE8M0 block-32 scales [C_mid, C_z/32].
  uint64_t sw_lg = kPfNoOffset;
  uint64_t sw_rp = kPfNoOffset;
  uint64_t sw_rg = kPfNoOffset;
};

struct PfTriAttnOffsets {
  uint64_t base_off = 0;
  uint64_t total_bytes = 0;
  uint64_t ln_s = kPfNoOffset;
  uint64_t ln_b = kPfNoOffset;
  uint64_t w_q = kPfNoOffset;
  uint64_t w_k = kPfNoOffset;
  uint64_t w_v = kPfNoOffset;
  uint64_t w_g = kPfNoOffset;
  uint64_t w_b = kPfNoOffset;
  uint64_t w_o = kPfNoOffset;
  uint64_t b_g = kPfNoOffset;
  uint64_t b_o = kPfNoOffset;
};

struct PfTransOffsets {
  uint64_t base_off = 0;
  uint64_t total_bytes = 0;
  uint32_t C = 0;
  uint32_t H = 0;
  uint8_t is_swiglu = 0;
  uint8_t has_adaln = 0;
  uint8_t has_mxfp8 = 0;
  uint8_t is_double_gate = 0;
  uint8_t has_post_ln = 0;
  uint8_t _pad[3] = {};
  uint32_t C_cond = 0;            // 0u => C
  uint32_t _pad_c = 0;
  uint64_t ln_s = kPfNoOffset;
  uint64_t ln_b = kPfNoOffset;
  uint64_t w_ab = kPfNoOffset;   // SwiGLU: [2*H, C] BF16 (g then u); DoubleGate: [3*H, C] (u, g, v); ReLU: [H, C].
  uint64_t w_out = kPfNoOffset;  // [C, H] BF16.
  uint64_t b_1 = kPfNoOffset;    // [H] FP32 (ReLU only; kPfNoOffset when SwiGLU).
  uint64_t b_2 = kPfNoOffset;    // [C] FP32 (ReLU only; kPfNoOffset when SwiGLU).
  uint64_t adaln_s_ln_s = kPfNoOffset;
  uint64_t adaln_g_w = kPfNoOffset;
  uint64_t adaln_g_b = kPfNoOffset;
  uint64_t adaln_b_w = kPfNoOffset;
  uint64_t og_w = kPfNoOffset;
  uint64_t og_b = kPfNoOffset;
  uint64_t w_a_q = kPfNoOffset;   // Optional sm_120a MXFP8 E4M3 [H, C].
  uint64_t w_b_q = kPfNoOffset;   // Optional sm_120a MXFP8 E4M3 [H, C].
  uint64_t w_v_q = kPfNoOffset;   // Optional sm_120a MXFP8 E4M3 [H, C] (double-gate V branch).
  uint64_t w_out_q = kPfNoOffset; // Optional sm_120a MXFP8 E4M3 [C, H].
  uint64_t sw_a = kPfNoOffset;    // Optional UE8M0 block-32 scales [H, C/32].
  uint64_t sw_b = kPfNoOffset;    // Optional UE8M0 block-32 scales [H, C/32].
  uint64_t sw_v = kPfNoOffset;    // Optional UE8M0 block-32 scales [H, C/32] (double-gate V branch).
  uint64_t sw_out = kPfNoOffset;  // Optional UE8M0 block-32 scales [C, H/32].
  uint64_t post_ln_s = kPfNoOffset;  // Optional [C] FP32 post-transition LayerNorm scale.
  uint64_t post_ln_b = kPfNoOffset;  // Optional [C] FP32 post-transition LayerNorm bias.
};

struct PfSingleApbOffsets {
  uint64_t base_off = 0;
  uint64_t total_bytes = 0;
  uint8_t has_z_proj = 0;
  uint8_t has_adaln = 0;
  uint8_t has_q_bias = 0;
  uint8_t has_go_bias = 0;
  uint8_t has_qk_norm = 0;
  uint8_t has_kv_adaln = 0;
  uint8_t has_swa_mod = 0;
  uint8_t _pad[1] = {};
  uint32_t C_cond = 0;              // 0u => C_s
  uint32_t _pad_c = 0;
  uint64_t ln_s_s = kPfNoOffset;
  uint64_t ln_s_b = kPfNoOffset;
  uint64_t ln_z_s = kPfNoOffset;
  uint64_t ln_z_b = kPfNoOffset;
  uint64_t z_proj_w = kPfNoOffset;  // [H_s, C_z] BF16.
  uint64_t w_qkvg = kPfNoOffset;    // [4*H_s*D_s, C_s] BF16 (Q, K, V, G).
  uint64_t q_b = kPfNoOffset;       // [H_s*D_s] FP32.
  uint64_t g_b = kPfNoOffset;       // [H_s*D_s] FP32.
  uint64_t o_w = kPfNoOffset;       // [C_s, H_s*D_s] BF16.
  uint64_t o_b = kPfNoOffset;       // [C_s] FP32.
  uint64_t adaln_s_ln_s = kPfNoOffset;
  uint64_t adaln_g_w = kPfNoOffset;
  uint64_t adaln_g_b = kPfNoOffset;
  uint64_t adaln_b_w = kPfNoOffset;
  uint64_t og_w = kPfNoOffset;
  uint64_t og_b = kPfNoOffset;
  uint64_t q_norm_s = kPfNoOffset;  // Optional [D_s] FP32.
  uint64_t q_norm_b = kPfNoOffset;  // Optional [D_s] FP32.
  uint64_t k_norm_s = kPfNoOffset;  // Optional [D_s] FP32.
  uint64_t k_norm_b = kPfNoOffset;  // Optional [D_s] FP32.
  uint64_t kv_adaln_s_ln_s = kPfNoOffset;  // Optional [C_cond] FP32 (dual-AdaLN KV).
  uint64_t kv_adaln_g_w = kPfNoOffset;     // Optional [C_s, C_cond] BF16.
  uint64_t kv_adaln_g_b = kPfNoOffset;     // Optional [C_s] FP32.
  uint64_t kv_adaln_b_w = kPfNoOffset;     // Optional [C_s, C_cond] BF16.
  uint64_t swa_mod_w = kPfNoOffset;        // Optional [6*C_s, C_cond] BF16 (raw SWA mod).
  uint64_t swa_mod_b = kPfNoOffset;        // Optional [6*C_s] FP32.
};

struct PfMsaOpmOffsets {
  uint64_t base_off = 0;
  uint64_t total_bytes = 0;
  uint64_t ln_s = kPfNoOffset;
  uint64_t ln_b = kPfNoOffset;
  uint64_t w_lr = kPfNoOffset;   // [64, C_m] BF16 (left [32, C_m], right [32, C_m]).
  uint64_t b_l = kPfNoOffset;    // [32] FP32.
  uint64_t b_r = kPfNoOffset;    // [32] FP32.
  uint64_t w_out = kPfNoOffset;  // [C_z, 1024] BF16.
  uint64_t b_out = kPfNoOffset;  // [C_z] FP32.
};

struct PfMsaPwaOffsets {
  uint64_t base_off = 0;
  uint64_t total_bytes = 0;
  uint64_t ln_m_s = kPfNoOffset;
  uint64_t ln_m_b = kPfNoOffset;
  uint64_t ln_z_s = kPfNoOffset;
  uint64_t ln_z_b = kPfNoOffset;
  uint64_t z_proj_w = kPfNoOffset;  // [H_m, C_z] BF16.
  uint64_t w_vg = kPfNoOffset;      // [2*H_m*D_m, C_m] BF16 (V then G).
  uint64_t w_o = kPfNoOffset;       // [C_m, H_m*D_m] BF16.
  uint64_t b_o = kPfNoOffset;       // [C_m] FP32.
};

struct PfBlockLayout {
  uint64_t data_offset = 0;
  uint64_t block_stride_bytes = 0;
  uint64_t total_slab_bytes = 0;
  uint64_t v1_pair_off = 0;
  uint64_t v1_pair_bytes = 0;
  uint8_t has_tm = 0;
  uint8_t has_ta = 0;
  uint8_t has_v1_pair_c128 = 0;
  uint8_t has_pair_trans = 0;
  uint8_t has_single = 0;
  uint8_t has_msa = 0;
  uint8_t bwd_supported = 0;
  uint8_t _pad = 0;
  PfTriMulOffsets tm_out;
  PfTriMulOffsets tm_in;
  PfTriAttnOffsets ta_start;
  PfTriAttnOffsets ta_end;
  PfTransOffsets pair_trans;
  PfSingleApbOffsets single_apb;
  PfTransOffsets single_trans;
  PfMsaOpmOffsets msa_opm;
  PfMsaPwaOffsets msa_pwa;
  PfTransOffsets msa_trans;
};

struct PfBlockTapeLayout {
  uint64_t block_stride_bytes = 0;
  uint64_t z_bounds[5] = {};
  uint64_t z_bytes = 0;
  uint64_t ln_stats_pair[5] = {};
  uint64_t ln_stats_pair_bytes = 0;
  uint64_t tm_tri[2] = {};
  uint64_t ta_o[2] = {};
  uint64_t ta_lse[2] = {};
  uint64_t ta_lse_bytes = 0;
  uint64_t s_in = 0;
  uint64_t s_post_apb = 0;
  uint64_t s_bytes = 0;
  uint64_t apb_ln_stats = 0;
  uint64_t st_ln_stats = 0;
  uint64_t s_stats_bytes = 0;
  uint64_t pair_bias = 0;
  uint64_t pair_bias_bytes = 0;
  uint64_t apb_qkvg = 0;
  uint64_t apb_o = 0;
  uint64_t apb_lse = 0;
  uint64_t apb_lse_bytes = 0;
  uint8_t is_t0_boundary = 0;
  uint8_t _pad[3] = {};
  uint32_t bwd_tier_mask = 0;
  uint32_t bwd_k_full_blocks = 0;
  uint32_t bwd_num_t1_blocks = 0;
};

struct PairMaskResolution {
  const uint8_t* eff_seq_mask = nullptr;
  const uint8_t* eff_pair_mask = nullptr;
  bool all_valid = false;
  bool sep_padded = false;
  bool preserve_invalid = false;
};

struct PfPairRouteDecision {
  bool use_v1 = false;
  uint32_t route_kind = AFM_PF_ROUTE_NONE;
  uint32_t fallback_reason = AFM_PF_FALLBACK_NONE;
};

PairMaskResolution pf_resolve_pair_masks(
    uint64_t op_flags,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d_u8) noexcept;

PfPairRouteDecision pf_decide_pair_route(
    const AfmPfConfig& cfg,
    const PfBlockLayout& blk,
    const PairMaskResolution& pm) noexcept;

struct PfRouteStatsV2 {
  AfmPfRouteStats base{};
  uint32_t v1_trimul_blocks = 0;
  uint32_t v1_triattn_blocks = 0;
  uint32_t seam1_blocks = 0;
  uint32_t seam25_blocks = 0;
  uint32_t pairtrans_bf16_blocks = 0;
  uint32_t pairtrans_mxfp8_blocks = 0;
  uint32_t trimul_mxfp8_blocks = 0;
  uint32_t tape_tier = 0;
  uint64_t tape_bytes = 0;
};

int32_t pf_get_last_route_stats(AfmPfRouteStats* out_stats) noexcept;
int32_t pf_get_last_route_stats_v2(PfRouteStatsV2* out_stats) noexcept;

int32_t pf_validate_config(const AfmPfConfig& cfg) noexcept;
int32_t pf_compute_layout(
    const AfmPfConfig& cfg,
    PfBlockLayout* out_blk,
    AfmPfSizes* out_sizes,
    PfBlockTapeLayout* out_tape = nullptr) noexcept;

int32_t pf_pack_block_weights(const AfmPfPackBlockArgs* args, void* stream) noexcept;
int32_t pf_pairformer_fwd(const AfmPfPairformerFwdArgs* args, void* stream) noexcept;
int32_t pf_msa_module_fwd(const AfmPfMsaModuleFwdArgs* args, void* stream) noexcept;
int32_t pf_diff_transformer_fwd(const AfmPfDiffFwdArgs* args, void* stream) noexcept;
int32_t pf_pairformer_bwd(const AfmPfPairformerBwdArgs* args, void* stream) noexcept;

int32_t pf_boltzgen_mini_trimul_query_sizes(
    const AfmPfBoltzGenMiniTriMulConfig& cfg, AfmPfBoltzGenSizes* out_sizes) noexcept;
int32_t pf_boltzgen_mini_trimul_fwd(
    const AfmPfBoltzGenMiniTriMulArgs* args, void* stream) noexcept;
int32_t pf_boltzgen_miniformer_query_sizes(
    const AfmPfBoltzGenMiniformerConfig& cfg, AfmPfBoltzGenSizes* out_sizes) noexcept;
int32_t pf_boltzgen_miniformer_fwd(
    const AfmPfBoltzGenMiniformerArgs* args, void* stream) noexcept;
int32_t pf_boltzgen_cond_trans_query_sizes(
    const AfmPfBoltzGenCondTransConfig& cfg, AfmPfBoltzGenSizes* out_sizes) noexcept;
int32_t pf_boltzgen_cond_trans_fwd(
    const AfmPfBoltzGenCondTransArgs* args, void* stream) noexcept;
int32_t pf_atom_window_attn_fwd(
    const AfmPfAtomWindowAttnArgs* args, void* stream) noexcept;
int32_t pf_diff_precompute_biases(
    const AfmPfDiffPrecomputeBiasArgs* args, void* stream) noexcept;
int32_t pf_kabsch_align_fwd(
    const AfmPfKabschAlignArgs* args, void* stream) noexcept;
int32_t pf_diff_edm_step_update(
    const AfmPfDiffEdmStepArgs* args, void* stream) noexcept;
int32_t pf_atom_transformer_fwd(
    const AfmPfAtomTransformerFwdArgs* args, void* stream) noexcept;
int32_t pf_atom_swa_transformer_fwd(
    const AfmPfAtomSwaFwdArgs* args, void* stream) noexcept;

// Wave 12 v2.3 internal declarations.
uint64_t pf_capabilities_v2() noexcept;
int32_t pf_compute_atom_layout(
    const AfmPfConfig& cfg,
    bool has_kv_adaln,
    bool has_swa_mod,
    bool has_swa_mod_bias,
    PfBlockLayout* out_blk,
    AfmPfSizes* out_sizes) noexcept;
int32_t pf_bias_projection_bytes_v2(
    const AfmPfBiasProjectionV2* desc,
    uint64_t* block_stride,
    uint64_t* projection_bytes) noexcept;
int32_t pf_bias_projection_pack_v2(
    const AfmPfBiasProjPackArgsV2* args, void* stream) noexcept;
int32_t pf_diff_precompute_biases_v2(
    const AfmPfBiasProjectionV2* desc,
    const AfmPfDiffPrecomputeBiasArgs* args,
    void* stream) noexcept;
int32_t pf_boltzgen_cond_trans_f32_query_sizes(
    const AfmPfBoltzGenCondTransConfig& cfg, AfmPfBoltzGenSizes* out_sizes) noexcept;
int32_t pf_boltzgen_cond_trans_f32_fwd(
    const AfmPfBoltzGenCondTransArgs* args, void* stream) noexcept;
int32_t pf_atom_query_v2(
    const AfmPfAtomSpecV2* spec, AfmPfAtomLayoutV2* out_layout) noexcept;
int32_t pf_atom_fwd_v2(
    const AfmPfAtomCallV2* call, void* stream) noexcept;

// Weak extension hooks overridden by atom_window_attn_tu.cu.
int32_t pf_atom_transformer_fwd_backend(
    const AfmPfAtomTransformerFwdArgs* args, void* stream) noexcept;
int32_t pf_atom_swa_transformer_fwd_backend(
    const AfmPfAtomSwaFwdArgs* args, void* stream) noexcept;
int32_t pf_atom_fwd_v2_backend(
    const AfmPfAtomCallV2* call, void* stream) noexcept;

// Wave 13 split EDM V2 PRE / POST declarations & weak backend hooks.
int32_t pf_diff_edm_pre_v2(
    const AfmPfDiffEdmPreV2Args* args, void* stream) noexcept;
int32_t pf_diff_edm_post_v2(
    const AfmPfDiffEdmPostV2Args* args, void* stream) noexcept;
int32_t pf_diff_edm_pre_v2_backend(
    const AfmPfDiffEdmPreV2Args* args, void* stream) noexcept;
int32_t pf_trimul_fwd_ctr_only_from_ab_backend(
    uint32_t L, uint32_t C_mid, uint8_t outgoing, uint32_t np,
    const void* a_cll_in, const void* b_cll_in, void* ctr_out_cll,
    void* cublas_ws, uint64_t cublas_ws_bytes, int dev, void* stream) noexcept;
struct PfSeamTmInPtArgs {
  uint32_t L = 0u;
  uint32_t Ls = 0u;
  uint32_t C_z = 0u;
  uint32_t C_mid_in = 0u;
  uint32_t H = 0u;
  uint8_t norm_kind_pair = 0u;
  uint8_t norm_has_scale_pair = 1u;
  uint8_t norm_has_offset_pair = 0u;
  uint8_t add_res = 1u;
  float eps_pair = 1e-5f;
  const void* ctr_out = nullptr;
  const void* z_mid1_in = nullptr;
  const float* tm_ln_out_s = nullptr;
  const float* tm_ln_out_b = nullptr;
  const float* tm_ln_in_s = nullptr;
  const float* tm_ln_in_b = nullptr;
  const void* w_op = nullptr;
  const void* w_og = nullptr;
  const float* b_op = nullptr;
  const float* b_og = nullptr;
  const float* pt_ln_s = nullptr;
  const float* pt_ln_b = nullptr;
  const void* w_a = nullptr;
  const void* w_b = nullptr;
  const void* w_out = nullptr;
  const uint8_t* seq_mask_u8 = nullptr;
  const uint8_t* pair_mask_2d = nullptr;
  void* z_out = nullptr;
};
int32_t pf_seam_tmin_k3_to_pt_backend(
    const PfSeamTmInPtArgs& args, int dev, void* stream) noexcept;

}  // namespace ariax_formers::pf
