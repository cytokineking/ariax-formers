// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2

#include "../abi/tc2_arch_ops.h"
#include "../core/tc2_trunk_internal.hpp"
#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 90)
#include "../kernels/sm90a/pf_wide_diff_sm90a.cuh"
#endif

namespace tc2::trunk {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
// W5-WIRE dispatchers defined in engine/evoformer_48.cpp.
Tc2Status tc2_w5_sm90a_trimul_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_w5_sm90a_trimul_bwd(const Tc2TriMulBwdArgs* args);
Tc2Status tc2_w5_sm90a_triattn_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_w5_sm90a_triattn_bwd(const Tc2TriAttnBwdArgs* args);
#endif
namespace {

Tc2ArchOps g_sm90a_ops = []() {
  Tc2ArchOps o{};
  o.abi_version = TC2_TRUNK_ABI_VERSION;
  o.arch_id = TC2_ARCH_SM90A;
  o.fusion_caps =
      TC2_CAP_TRIMUL_BF16 | TC2_CAP_TRIATTN_BF16 | TC2_CAP_FUSED_DROP_BF16 |
      TC2_CAP_PAIR_TRANS_1BIT | TC2_CAP_MSA_OPM_NATIVE | TC2_CAP_TMA | TC2_CAP_WGMMA;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
  o.pack_evo_block = &tc2_trunk_pack_block_sm90;
  o.trimul_fwd = &tc2_w5_sm90a_trimul_fwd;
  o.trimul_bwd = &tc2_w5_sm90a_trimul_bwd;
  o.triattn_fwd = &tc2_w5_sm90a_triattn_fwd;
  o.triattn_bwd = &tc2_w5_sm90a_triattn_bwd;
  o.pair_trans_fwd = &pair_trans_sm90a_fwd;
  o.pair_trans_bwd = &pair_trans_sm90a_bwd;
  o.opm_fwd = &opm_fwd_native;
  o.opm_bwd = &opm_bwd_native;
  o.msa_row_fwd = &tc2_v7_msa_row_fwd;
  o.msa_row_bwd = &tc2_v7_msa_row_bwd;
  o.msa_col_fwd = &msa_col_fwd_native;
  o.msa_col_bwd = &msa_col_bwd_native;
  o.msa_trans_fwd = &msa_trans_fwd_native;
  o.msa_trans_bwd = &msa_trans_bwd_native;
#endif
  return o;
}();

}  // namespace

const Tc2ArchOps* tc2_get_arch_ops_sm90a() noexcept {
  return &g_sm90a_ops;
}

Tc2Status tc2_sm90a_override_ops(const Tc2ArchOps& patch) noexcept {
  if (patch.trimul_fwd) g_sm90a_ops.trimul_fwd = patch.trimul_fwd;
  if (patch.trimul_bwd) g_sm90a_ops.trimul_bwd = patch.trimul_bwd;
  if (patch.triattn_fwd) g_sm90a_ops.triattn_fwd = patch.triattn_fwd;
  if (patch.triattn_bwd) g_sm90a_ops.triattn_bwd = patch.triattn_bwd;
  if (patch.pair_trans_fwd) g_sm90a_ops.pair_trans_fwd = patch.pair_trans_fwd;
  if (patch.pair_trans_bwd) g_sm90a_ops.pair_trans_bwd = patch.pair_trans_bwd;
  if (patch.opm_fwd) g_sm90a_ops.opm_fwd = patch.opm_fwd;
  if (patch.opm_bwd) g_sm90a_ops.opm_bwd = patch.opm_bwd;
  if (patch.msa_row_fwd) g_sm90a_ops.msa_row_fwd = patch.msa_row_fwd;
  if (patch.msa_row_bwd) g_sm90a_ops.msa_row_bwd = patch.msa_row_bwd;
  if (patch.msa_col_fwd) g_sm90a_ops.msa_col_fwd = patch.msa_col_fwd;
  if (patch.msa_col_bwd) g_sm90a_ops.msa_col_bwd = patch.msa_col_bwd;
  if (patch.msa_trans_fwd) g_sm90a_ops.msa_trans_fwd = patch.msa_trans_fwd;
  if (patch.msa_trans_bwd) g_sm90a_ops.msa_trans_bwd = patch.msa_trans_bwd;
  g_sm90a_ops.fusion_caps |= patch.fusion_caps;
  return TC2_OK;
}

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 90)
struct Sm90aWideDiffOps {
  int32_t (*wide_swiglu_up)(
      const ariax_formers::pf::AfmSm90aWideSwigluParams&, void*) noexcept;
  int32_t (*wide_trimul_proj)(
      const ariax_formers::pf::AfmSm90aWideTrimulParams&, void*) noexcept;
  int32_t (*diff_ffn)(
      const ariax_formers::pf::AfmSm90aDiffFfnParams&, void*) noexcept;
};

namespace {
const Sm90aWideDiffOps g_sm90a_wide_diff_ops{
    &ariax_formers::pf::afm_sm90a_wide_swiglu_up,
    &ariax_formers::pf::afm_sm90a_wide_trimul_proj,
    &ariax_formers::pf::afm_sm90a_diff_ffn,
};
}  // namespace

const Sm90aWideDiffOps* tc2_get_sm90a_wide_diff_ops() noexcept {
  return &g_sm90a_wide_diff_ops;
}
#endif

}  // namespace tc2::trunk
