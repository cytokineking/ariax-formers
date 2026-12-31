// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2

#include "../abi/tc2_arch_ops.h"
#include "../core/tc2_trunk_internal.hpp"

namespace tc2::trunk {
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID != 90 && TC2_ARCH_ID != 100)
// W5-WIRE dispatchers (k1k3b/panres TriMul + onchip/v6 TriAttn) defined in engine/evoformer_48.cpp.
Tc2Status tc2_w5_sm120a_trimul_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_w5_sm120a_trimul_bwd(const Tc2TriMulBwdArgs* args);
Tc2Status tc2_w5_sm120a_triattn_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_w5_sm120a_triattn_bwd(const Tc2TriAttnBwdArgs* args);
#endif
namespace {

Tc2ArchOps make_sm80_family(uint32_t arch_id) noexcept {
  Tc2ArchOps o{};
  o.abi_version = TC2_TRUNK_ABI_VERSION;
  o.arch_id = arch_id;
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
}

Tc2ArchOps g_sm80_ops = make_sm80_family(TC2_ARCH_SM80);
Tc2ArchOps g_sm86_ops = make_sm80_family(TC2_ARCH_SM86);
Tc2ArchOps g_sm89_ops = make_sm80_family(TC2_ARCH_SM89);

}  // namespace

const Tc2ArchOps* tc2_get_arch_ops_sm80(uint32_t arch_id) noexcept {
  switch (arch_id) {
    case TC2_ARCH_SM80:
      return &g_sm80_ops;
    case TC2_ARCH_SM86:
      return &g_sm86_ops;
    case TC2_ARCH_SM89:
      return &g_sm89_ops;
    default:
      return nullptr;
  }
}

Tc2Status tc2_sm80_override_ops(uint32_t arch_id, const Tc2ArchOps& patch) noexcept {
  Tc2ArchOps* dst = (arch_id == TC2_ARCH_SM80) ? &g_sm80_ops
                  : (arch_id == TC2_ARCH_SM86) ? &g_sm86_ops
                  : (arch_id == TC2_ARCH_SM89) ? &g_sm89_ops
                                               : nullptr;
  if (!dst) return TC2_ERR_UNSUPPORTED_ARCH;
  if (patch.trimul_fwd) dst->trimul_fwd = patch.trimul_fwd;
  if (patch.trimul_bwd) dst->trimul_bwd = patch.trimul_bwd;
  if (patch.triattn_fwd) dst->triattn_fwd = patch.triattn_fwd;
  if (patch.triattn_bwd) dst->triattn_bwd = patch.triattn_bwd;
  if (patch.pair_trans_fwd) dst->pair_trans_fwd = patch.pair_trans_fwd;
  if (patch.pair_trans_bwd) dst->pair_trans_bwd = patch.pair_trans_bwd;
  if (patch.opm_fwd) dst->opm_fwd = patch.opm_fwd;
  if (patch.opm_bwd) dst->opm_bwd = patch.opm_bwd;
  if (patch.msa_row_fwd) dst->msa_row_fwd = patch.msa_row_fwd;
  if (patch.msa_row_bwd) dst->msa_row_bwd = patch.msa_row_bwd;
  if (patch.msa_col_fwd) dst->msa_col_fwd = patch.msa_col_fwd;
  if (patch.msa_col_bwd) dst->msa_col_bwd = patch.msa_col_bwd;
  if (patch.msa_trans_fwd) dst->msa_trans_fwd = patch.msa_trans_fwd;
  if (patch.msa_trans_bwd) dst->msa_trans_bwd = patch.msa_trans_bwd;
  dst->fusion_caps |= patch.fusion_caps;
  return TC2_OK;
}

}  // namespace tc2::trunk
