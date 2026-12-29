// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1

#include "../abi/tc2_arch_ops.h"
#include "../core/tc2_trunk_internal.hpp"

namespace tc2::trunk {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID != 90 && TC2_ARCH_ID != 100)
// W5-WIRE dispatchers defined in engine/evoformer_48.cpp.
Tc2Status tc2_w5_sm120a_trimul_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_w5_sm120a_trimul_bwd(const Tc2TriMulBwdArgs* args);
Tc2Status tc2_w5_sm120a_triattn_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_w5_sm120a_triattn_bwd(const Tc2TriAttnBwdArgs* args);
#endif
namespace {

Tc2ArchOps g_sm120a_ops = []() {
  Tc2ArchOps o{};
  o.abi_version = TC2_TRUNK_ABI_VERSION;
  o.arch_id = TC2_ARCH_SM120A;
  o.fusion_caps =
      TC2_CAP_TRIMUL_BF16 | TC2_CAP_TRIATTN_BF16 | TC2_CAP_FUSED_DROP_BF16 |
      TC2_CAP_PAIR_TRANS_1BIT | TC2_CAP_MSA_OPM_NATIVE | TC2_CAP_LN_STATS_EPILOGUE;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID != 90 && TC2_ARCH_ID != 100)
  o.pack_evo_block = &tc2_trunk_pack_block_sm120;
  o.trimul_fwd = &tc2_w5_sm120a_trimul_fwd;
  o.trimul_bwd = &tc2_w5_sm120a_trimul_bwd;
  o.triattn_fwd = &tc2_w5_sm120a_triattn_fwd;
  o.triattn_bwd = &tc2_w5_sm120a_triattn_bwd;
  o.pair_trans_fwd = &pair_trans_sm120a_fwd;
  o.pair_trans_bwd = &pair_trans_sm120a_bwd;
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

const Tc2ArchOps* tc2_get_arch_ops_sm120a() noexcept {
  return &g_sm120a_ops;
}

// Clean registration hook so W3A-2/3 plug in with 2-line edits and zero merge conflicts.
Tc2Status tc2_sm120a_override_ops(const Tc2ArchOps& patch) noexcept {
  if (patch.trimul_fwd) g_sm120a_ops.trimul_fwd = patch.trimul_fwd;
  if (patch.trimul_bwd) g_sm120a_ops.trimul_bwd = patch.trimul_bwd;
  if (patch.triattn_fwd) g_sm120a_ops.triattn_fwd = patch.triattn_fwd;
  if (patch.triattn_bwd) g_sm120a_ops.triattn_bwd = patch.triattn_bwd;
  if (patch.pair_trans_fwd) g_sm120a_ops.pair_trans_fwd = patch.pair_trans_fwd;
  if (patch.pair_trans_bwd) g_sm120a_ops.pair_trans_bwd = patch.pair_trans_bwd;
  if (patch.opm_fwd) g_sm120a_ops.opm_fwd = patch.opm_fwd;
  if (patch.opm_bwd) g_sm120a_ops.opm_bwd = patch.opm_bwd;
  if (patch.msa_row_fwd) g_sm120a_ops.msa_row_fwd = patch.msa_row_fwd;
  if (patch.msa_row_bwd) g_sm120a_ops.msa_row_bwd = patch.msa_row_bwd;
  if (patch.msa_col_fwd) g_sm120a_ops.msa_col_fwd = patch.msa_col_fwd;
  if (patch.msa_col_bwd) g_sm120a_ops.msa_col_bwd = patch.msa_col_bwd;
  if (patch.msa_trans_fwd) g_sm120a_ops.msa_trans_fwd = patch.msa_trans_fwd;
  if (patch.msa_trans_bwd) g_sm120a_ops.msa_trans_bwd = patch.msa_trans_bwd;
  g_sm120a_ops.fusion_caps |= patch.fusion_caps;
  return TC2_OK;
}

}  // namespace tc2::trunk
