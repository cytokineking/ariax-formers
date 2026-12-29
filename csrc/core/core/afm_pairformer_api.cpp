// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Thin C-ABI v2.1 export wrapper for libariax_formers_core_*.so (afm_pf_*).
// ZERO XLA, JAX, PyTorch, pybind11, or CUDA headers permitted in this TU.

#include "../abi/afm_pairformer_v2_api.h"
#include "../engine/pairformer_engine.hpp"

#include <type_traits>

static_assert(std::is_standard_layout_v<AfmPfNormDesc>);
static_assert(std::is_standard_layout_v<AfmPfConfig>);
static_assert(std::is_standard_layout_v<AfmPfSizes>);
static_assert(std::is_standard_layout_v<AfmPfPackBlockArgs>);
static_assert(std::is_standard_layout_v<AfmPfPairformerFwdArgs>);
static_assert(std::is_standard_layout_v<AfmPfMsaModuleFwdArgs>);
static_assert(std::is_standard_layout_v<AfmPfDiffFwdArgs>);
static_assert(std::is_standard_layout_v<AfmPfPairformerBwdArgs>);
static_assert(std::is_standard_layout_v<AfmPfRouteStats>);
static_assert(std::is_standard_layout_v<AfmPfBoltzGenSizes>);
static_assert(std::is_standard_layout_v<AfmPfBoltzGenMiniTriMulConfig>);
static_assert(std::is_standard_layout_v<AfmPfBoltzGenMiniTriMulArgs>);
static_assert(std::is_standard_layout_v<AfmPfBoltzGenMiniformerConfig>);
static_assert(std::is_standard_layout_v<AfmPfBoltzGenMiniformerLayerRaw>);
static_assert(std::is_standard_layout_v<AfmPfBoltzGenMiniformerArgs>);
static_assert(std::is_standard_layout_v<AfmPfBoltzGenCondTransConfig>);
static_assert(std::is_standard_layout_v<AfmPfBoltzGenCondTransArgs>);
static_assert(std::is_standard_layout_v<AfmPfAtomWindowAttnArgs>);
static_assert(std::is_standard_layout_v<AfmPfDiffPrecomputeBiasArgs>);
static_assert(std::is_standard_layout_v<AfmPfKabschAlignArgs>);
static_assert(std::is_standard_layout_v<AfmPfDiffEdmStepArgs>);
static_assert(std::is_standard_layout_v<AfmPfAtomTransformerFwdArgs>);
static_assert(std::is_standard_layout_v<AfmPfAtomSwaFwdArgs>);
static_assert(std::is_standard_layout_v<AfmPfPackBlockArgsV2>);
static_assert(std::is_standard_layout_v<AfmPfPairformerFwdArgsV2>);
static_assert(std::is_standard_layout_v<AfmPfDiffEdmStepArgsV2>);
static_assert(std::is_standard_layout_v<AfmPfBiasProjectionV2>);
static_assert(std::is_standard_layout_v<AfmPfBiasProjPackArgsV2>);
static_assert(std::is_standard_layout_v<AfmPfAtomSpecV2>);
static_assert(std::is_standard_layout_v<AfmPfAtomLayoutV2>);
static_assert(std::is_standard_layout_v<AfmPfAtomCallV2>);
static_assert(std::is_standard_layout_v<AfmPfDiffEdmPreV2Args>);
static_assert(std::is_standard_layout_v<AfmPfDiffEdmPostV2Args>);

extern "C" {

AFM_PF_EXPORT uint32_t afm_pf_api_version(void) {
  return AFM_PF_API_VERSION;
}

AFM_PF_EXPORT int32_t afm_pf_query_sizes(const AfmPfConfig* cfg, AfmPfSizes* out_sizes) {
  if (!cfg || !out_sizes) return AFM_PF_ERR_INVALID_ARG;
  return ariax_formers::pf::pf_compute_layout(*cfg, nullptr, out_sizes);
}

AFM_PF_EXPORT int32_t afm_pf_pack_block_weights(const AfmPfPackBlockArgs* args, void* stream) {
  return ariax_formers::pf::pf_pack_block_weights(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_pairformer_fwd(const AfmPfPairformerFwdArgs* args, void* stream) {
  return ariax_formers::pf::pf_pairformer_fwd(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_msa_module_fwd(const AfmPfMsaModuleFwdArgs* args, void* stream) {
  return ariax_formers::pf::pf_msa_module_fwd(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_diff_transformer_fwd(const AfmPfDiffFwdArgs* args, void* stream) {
  return ariax_formers::pf::pf_diff_transformer_fwd(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_pairformer_bwd(const AfmPfPairformerBwdArgs* args, void* stream) {
  return ariax_formers::pf::pf_pairformer_bwd(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_get_last_route_stats(AfmPfRouteStats* out_stats) {
  return ariax_formers::pf::pf_get_last_route_stats(out_stats);
}

AFM_PF_EXPORT int32_t afm_pf_boltzgen_mini_trimul_query_sizes(
    const AfmPfBoltzGenMiniTriMulConfig* cfg, AfmPfBoltzGenSizes* out_sizes) {
  if (!cfg || !out_sizes) return AFM_PF_ERR_INVALID_ARG;
  return ariax_formers::pf::pf_boltzgen_mini_trimul_query_sizes(*cfg, out_sizes);
}

AFM_PF_EXPORT int32_t afm_pf_boltzgen_mini_trimul_fwd(
    const AfmPfBoltzGenMiniTriMulArgs* args, void* stream) {
  return ariax_formers::pf::pf_boltzgen_mini_trimul_fwd(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_boltzgen_miniformer_query_sizes(
    const AfmPfBoltzGenMiniformerConfig* cfg, AfmPfBoltzGenSizes* out_sizes) {
  if (!cfg || !out_sizes) return AFM_PF_ERR_INVALID_ARG;
  return ariax_formers::pf::pf_boltzgen_miniformer_query_sizes(*cfg, out_sizes);
}

AFM_PF_EXPORT int32_t afm_pf_boltzgen_miniformer_fwd(
    const AfmPfBoltzGenMiniformerArgs* args, void* stream) {
  return ariax_formers::pf::pf_boltzgen_miniformer_fwd(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_boltzgen_cond_trans_query_sizes(
    const AfmPfBoltzGenCondTransConfig* cfg, AfmPfBoltzGenSizes* out_sizes) {
  if (!cfg || !out_sizes) return AFM_PF_ERR_INVALID_ARG;
  return ariax_formers::pf::pf_boltzgen_cond_trans_query_sizes(*cfg, out_sizes);
}

AFM_PF_EXPORT int32_t afm_pf_boltzgen_cond_trans_fwd(
    const AfmPfBoltzGenCondTransArgs* args, void* stream) {
  return ariax_formers::pf::pf_boltzgen_cond_trans_fwd(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_atom_window_attn_fwd(
    const AfmPfAtomWindowAttnArgs* args, void* stream) {
  return ariax_formers::pf::pf_atom_window_attn_fwd(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_diff_precompute_biases(
    const AfmPfDiffPrecomputeBiasArgs* args, void* stream) {
  return ariax_formers::pf::pf_diff_precompute_biases(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_kabsch_align_fwd(
    const AfmPfKabschAlignArgs* args, void* stream) {
  return ariax_formers::pf::pf_kabsch_align_fwd(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_diff_edm_step_update(
    const AfmPfDiffEdmStepArgs* args, void* stream) {
  return ariax_formers::pf::pf_diff_edm_step_update(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_atom_transformer_fwd(
    const AfmPfAtomTransformerFwdArgs* args, void* stream) {
  return ariax_formers::pf::pf_atom_transformer_fwd(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_atom_swa_transformer_fwd(
    const AfmPfAtomSwaFwdArgs* args, void* stream) {
  return ariax_formers::pf::pf_atom_swa_transformer_fwd(args, stream);
}

AFM_PF_EXPORT uint64_t afm_pf_capabilities_v2(void) {
  return ariax_formers::pf::pf_capabilities_v2();
}

AFM_PF_EXPORT int32_t afm_pf_bias_projection_bytes_v2(
    const AfmPfBiasProjectionV2* desc, uint64_t* block_stride, uint64_t* projection_bytes) {
  return ariax_formers::pf::pf_bias_projection_bytes_v2(desc, block_stride, projection_bytes);
}

AFM_PF_EXPORT int32_t afm_pf_bias_projection_pack_v2(
    const AfmPfBiasProjPackArgsV2* args, void* stream) {
  return ariax_formers::pf::pf_bias_projection_pack_v2(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_diff_precompute_biases_v2(
    const AfmPfBiasProjectionV2* desc, const AfmPfDiffPrecomputeBiasArgs* args, void* stream) {
  return ariax_formers::pf::pf_diff_precompute_biases_v2(desc, args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_boltzgen_cond_trans_f32_query_sizes(
    const AfmPfBoltzGenCondTransConfig* cfg, AfmPfBoltzGenSizes* out_sizes) {
  if (!cfg || !out_sizes) return AFM_PF_ERR_INVALID_ARG;
  return ariax_formers::pf::pf_boltzgen_cond_trans_f32_query_sizes(*cfg, out_sizes);
}

AFM_PF_EXPORT int32_t afm_pf_boltzgen_cond_trans_f32_fwd(
    const AfmPfBoltzGenCondTransArgs* args, void* stream) {
  return ariax_formers::pf::pf_boltzgen_cond_trans_f32_fwd(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_atom_query_v2(
    const AfmPfAtomSpecV2* spec, AfmPfAtomLayoutV2* out_layout) {
  return ariax_formers::pf::pf_atom_query_v2(spec, out_layout);
}

AFM_PF_EXPORT int32_t afm_pf_atom_fwd_v2(
    const AfmPfAtomCallV2* call, void* stream) {
  return ariax_formers::pf::pf_atom_fwd_v2(call, stream);
}

AFM_PF_EXPORT int32_t afm_pf_diff_edm_pre_v2(
    const AfmPfDiffEdmPreV2Args* args, void* stream) {
  return ariax_formers::pf::pf_diff_edm_pre_v2(args, stream);
}

AFM_PF_EXPORT int32_t afm_pf_diff_edm_post_v2(
    const AfmPfDiffEdmPostV2Args* args, void* stream) {
  return ariax_formers::pf::pf_diff_edm_post_v2(args, stream);
}

}  // extern "C"
