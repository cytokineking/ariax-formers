// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
#pragma once

#include <cstdint>

#include "../abi/tc2_trunk_abi.h"
#include "../abi/tc2_weights_abi.h"

namespace tc2::trunk {

// Must match tc2_tape_planner.cpp compute_block_weight_slab_bytes() byte-for-byte.
constexpr uint64_t wl_align256(uint64_t n) noexcept {
  return (n + (TC2_WEIGHT_SLAB_ALIGN - 1ULL)) & ~(uint64_t(TC2_WEIGHT_SLAB_ALIGN) - 1ULL);
}

constexpr bool wl_is_sm90_family(uint32_t arch_id) noexcept {
  return arch_id == TC2_ARCH_SM90A || arch_id == TC2_ARCH_SM100A;
}

// ---------------------------------------------------------------------------
// Relative byte offsets inside each 256B-aligned sublayer payload
// ---------------------------------------------------------------------------

struct OpmSublayerLayout {
  static constexpr uint64_t kLn = 0;                                         // [2*256] F32
  static constexpr uint64_t kLeftW = kLn + wl_align256(2ULL * 256ULL * 4ULL);   // [256*32] BF16
  static constexpr uint64_t kRightW = kLeftW + wl_align256(256ULL * 32ULL * 2ULL);
  static constexpr uint64_t kLeftRightB = kRightW + wl_align256(256ULL * 32ULL * 2ULL); // [2*32] F32
  static constexpr uint64_t kOutW = kLeftRightB + wl_align256(2ULL * 32ULL * 4ULL);     // [32*32*128] BF16
  static constexpr uint64_t kOutB = kOutW + wl_align256(32ULL * 32ULL * 128ULL * 2ULL); // [128] F32
  static constexpr uint64_t kTotalBytes = kOutB + wl_align256(128ULL * 4ULL);
};

struct MsaRowSublayerLayout {
  static constexpr uint64_t kLnM = 0;                                         // [2*256] F32
  static constexpr uint64_t kLnZ = kLnM + wl_align256(2ULL * 256ULL * 4ULL);  // [2*128] F32
  static constexpr uint64_t kQkvg = kLnZ + wl_align256(2ULL * 128ULL * 4ULL); // [4*256*256] BF16
  static constexpr uint64_t kFeat2d = kQkvg + wl_align256(4ULL * 256ULL * 256ULL * 2ULL); // [128*8] BF16
  static constexpr uint64_t kGb = kFeat2d + wl_align256(128ULL * 8ULL * 2ULL);            // [256] F32
  static constexpr uint64_t kWo = kGb + wl_align256(256ULL * 4ULL);           // [256*256] BF16
  static constexpr uint64_t kBo = kWo + wl_align256(256ULL * 256ULL * 2ULL);  // [256] F32
  static constexpr uint64_t kTotalBytes = kBo + wl_align256(256ULL * 4ULL);
};

struct MsaColSublayerLayout {
  static constexpr uint64_t kLnM = 0;                                         // [2*256] F32
  static constexpr uint64_t kQkvg = kLnM + wl_align256(2ULL * 256ULL * 4ULL); // [4*256*256] BF16
  static constexpr uint64_t kGb = kQkvg + wl_align256(4ULL * 256ULL * 256ULL * 2ULL); // [256] F32
  static constexpr uint64_t kWo = kGb + wl_align256(256ULL * 4ULL);           // [256*256] BF16
  static constexpr uint64_t kBo = kWo + wl_align256(256ULL * 256ULL * 2ULL);  // [256] F32
  static constexpr uint64_t kTotalBytes = kBo + wl_align256(256ULL * 4ULL);
};

struct MsaTransSublayerLayout {
  static constexpr uint64_t kLnM = 0;                                         // [2*256] F32
  static constexpr uint64_t kW1 = kLnM + wl_align256(2ULL * 256ULL * 4ULL);   // [256*1024] BF16
  static constexpr uint64_t kB1 = kW1 + wl_align256(256ULL * 1024ULL * 2ULL); // [1024] F32
  static constexpr uint64_t kW2 = kB1 + wl_align256(1024ULL * 4ULL);          // [1024*256] BF16
  static constexpr uint64_t kB2 = kW2 + wl_align256(1024ULL * 256ULL * 2ULL); // [256] F32
  static constexpr uint64_t kTotalBytes = kB2 + wl_align256(256ULL * 4ULL);
};

struct PairTransSublayerLayout {
  static constexpr uint64_t kLnZ = 0;                                         // [2*128] F32
  static constexpr uint64_t kW1 = kLnZ + wl_align256(2ULL * 128ULL * 4ULL);   // [128*512] BF16
  static constexpr uint64_t kB1 = kW1 + wl_align256(128ULL * 512ULL * 2ULL);  // [512] F32
  static constexpr uint64_t kW2 = kB1 + wl_align256(512ULL * 4ULL);           // [512*128] BF16
  static constexpr uint64_t kB2 = kW2 + wl_align256(512ULL * 128ULL * 2ULL);  // [128] F32
  static constexpr uint64_t kTotalBytes = kB2 + wl_align256(128ULL * 4ULL);
};

// SM80/86/89/120A TriMul sublayer payload (incoming half-swap + pretransposed bwd baked in).
struct TriMulSm80Layout {
  static constexpr uint64_t kW1 = 0;                                          // [512, 128] BF16
  static constexpr uint64_t kVs = kW1 + wl_align256(512ULL * 128ULL * 2ULL);  // [512] F32
  static constexpr uint64_t kVb = kVs + wl_align256(512ULL * 4ULL);           // [512] F32
  static constexpr uint64_t kWo3 = kVb + wl_align256(512ULL * 4ULL);          // [128, 128] BF16
  static constexpr uint64_t kSo = kWo3 + wl_align256(128ULL * 128ULL * 2ULL); // [128] F32
  static constexpr uint64_t kEo = kSo + wl_align256(128ULL * 4ULL);           // [128] F32
  static constexpr uint64_t kWg3 = kEo + wl_align256(128ULL * 4ULL);          // [128, 128] BF16
  static constexpr uint64_t kSg = kWg3 + wl_align256(128ULL * 128ULL * 2ULL); // [128] F32
  static constexpr uint64_t kEg = kSg + wl_align256(128ULL * 4ULL);           // [128] F32
  static constexpr uint64_t kWdx = kEg + wl_align256(128ULL * 4ULL);          // [640, 128] BF16 (last 128 rows = wgo_raw!)
  static constexpr uint64_t kWoT = kWdx + wl_align256(640ULL * 128ULL * 2ULL);// [128, 128] BF16
  static constexpr uint64_t kSpx = kWoT + wl_align256(128ULL * 128ULL * 2ULL);// [128] F32
  static constexpr uint64_t kEo2 = kSpx + wl_align256(128ULL * 4ULL);         // [128] F32
  static constexpr uint64_t kGi = kEo2 + wl_align256(128ULL * 4ULL);          // [128] F32
  static constexpr uint64_t kBi = kGi + 128ULL * 4ULL;                        // [128] F32
  static constexpr uint64_t kGo = kBi + 128ULL * 4ULL;                        // [128] F32
  static constexpr uint64_t kBoLn = kGo + 128ULL * 4ULL;                      // [128] F32
  static constexpr uint64_t kTotalBytes = kGi + wl_align256(4ULL * 128ULL * 4ULL);
};

// SM90A TriMul sublayer payload.
struct TriMulSm90Layout {
  static constexpr uint64_t kW1 = 0;                                             // [512, 128] BF16
  static constexpr uint64_t kWt5 = kW1 + wl_align256(512ULL * 128ULL * 2ULL);    // [5, 128, 128] BF16
  static constexpr uint64_t kWo = kWt5 + wl_align256(5ULL * 128ULL * 128ULL * 2ULL); // [128, 128] BF16
  static constexpr uint64_t kWgo = kWo + wl_align256(128ULL * 128ULL * 2ULL);    // [128, 128] BF16
  static constexpr uint64_t kBgBias = kWgo + wl_align256(128ULL * 128ULL * 2ULL);// [256] F32
  static constexpr uint64_t kBpBias = kBgBias + wl_align256(256ULL * 4ULL);      // [256] F32
  static constexpr uint64_t kBoBias = kBpBias + wl_align256(256ULL * 4ULL);      // [128] F32
  static constexpr uint64_t kBgoBias = kBoBias + wl_align256(128ULL * 4ULL);     // [128] F32
  static constexpr uint64_t kGi = kBgoBias + wl_align256(128ULL * 4ULL);         // [128] F32
  static constexpr uint64_t kBi = kGi + 128ULL * 4ULL;                           // [128] F32
  static constexpr uint64_t kGo = kBi + 128ULL * 4ULL;                           // [128] F32
  static constexpr uint64_t kBoLn = kGo + 128ULL * 4ULL;                         // [128] F32
  static constexpr uint64_t kTotalBytes = kGi + wl_align256(4ULL * 128ULL * 4ULL);
};

// SM80/86/89/120A TriAttn sublayer payload.
// Fits exact planner budget: bo(512) + gb(512) = bo_f32(512) + bo_bf16(256) + gb_bf16(256).
struct TriAttnSm80Layout {
  static constexpr uint64_t kWpFold = 0;                                            // [520, 136] BF16
  static constexpr uint64_t kWPlain = kWpFold + wl_align256(520ULL * 136ULL * 2ULL);// [512, 128] BF16
  static constexpr uint64_t kWpBare = kWPlain + wl_align256(512ULL * 128ULL * 2ULL);// [512, 128] BF16
  static constexpr uint64_t kWbBare = kWpBare + wl_align256(512ULL * 128ULL * 2ULL);// [8, 128] BF16
  static constexpr uint64_t kBBare = kWbBare + wl_align256(8ULL * 128ULL * 2ULL);   // [520] BF16
  static constexpr uint64_t kWpF1 = kBBare + wl_align256(520ULL * 2ULL);            // [520, 128] BF16
  static constexpr uint64_t kBvecF1 = kWpF1 + wl_align256(520ULL * 128ULL * 2ULL);  // [520] F32
  static constexpr uint64_t kWpB1 = kBvecF1 + wl_align256(520ULL * 4ULL);           // [1024, 64] BF16
  static constexpr uint64_t kWb = kWpB1 + wl_align256(1024ULL * 64ULL * 2ULL);      // [4, 128] BF16
  static constexpr uint64_t kWo = kWb + wl_align256(4ULL * 128ULL * 2ULL);          // [128, 128] BF16
  static constexpr uint64_t kBoF32 = kWo + wl_align256(128ULL * 128ULL * 2ULL);     // [128] F32
  static constexpr uint64_t kBoBf16 = kBoF32 + wl_align256(128ULL * 4ULL);          // [128] BF16
  static constexpr uint64_t kGbBf16 = kBoBf16 + wl_align256(128ULL * 2ULL);         // [128] BF16
  static constexpr uint64_t kGamma = kGbBf16 + wl_align256(128ULL * 2ULL);          // [128] F32
  static constexpr uint64_t kBeta = kGamma + 128ULL * 4ULL;                         // [128] F32
  static constexpr uint64_t kTotalBytes = kGamma + wl_align256(2ULL * 128ULL * 4ULL);
};

// SM90A TriAttn sublayer payload.
struct TriAttnSm90Layout {
  static constexpr uint64_t kW4 = 0;                                             // [512, 128] BF16
  static constexpr uint64_t kWb16 = kW4 + wl_align256(512ULL * 128ULL * 2ULL);   // [16, 128] BF16
  static constexpr uint64_t kWbF32 = kWb16 + wl_align256(16ULL * 128ULL * 2ULL); // [4, 128] F32
  static constexpr uint64_t kGbF32 = kWbF32 + wl_align256(4ULL * 128ULL * 4ULL); // [128] F32
  static constexpr uint64_t kBoF32 = kGbF32 + wl_align256(128ULL * 4ULL);        // [128] F32
  static constexpr uint64_t kWo = kBoF32 + wl_align256(128ULL * 4ULL);           // [128, 128] BF16
  static constexpr uint64_t kGamma = kWo + wl_align256(128ULL * 128ULL * 2ULL);  // [128] F32
  static constexpr uint64_t kBeta = kGamma + 128ULL * 4ULL;                      // [128] F32
  static constexpr uint64_t kTotalBytes = kGamma + wl_align256(2ULL * 128ULL * 4ULL);
};

static_assert(TriMulSm80Layout::kTotalBytes == 402432ULL, "SM80 TriMul slab size mismatch");
static_assert(TriMulSm90Layout::kTotalBytes == 365568ULL, "SM90 TriMul slab size mismatch");
static_assert(TriAttnSm80Layout::kTotalBytes == 709376ULL, "SM80 TriAttn slab size mismatch");
static_assert(TriAttnSm90Layout::kTotalBytes == 172032ULL, "SM90 TriAttn slab size mismatch");

constexpr uint64_t wl_block_bytes(uint32_t arch_id) noexcept {
  const uint64_t tm = wl_is_sm90_family(arch_id) ? TriMulSm90Layout::kTotalBytes : TriMulSm80Layout::kTotalBytes;
  const uint64_t ta = wl_is_sm90_family(arch_id) ? TriAttnSm90Layout::kTotalBytes : TriAttnSm80Layout::kTotalBytes;
  return OpmSublayerLayout::kTotalBytes + MsaRowSublayerLayout::kTotalBytes +
         MsaColSublayerLayout::kTotalBytes + MsaTransSublayerLayout::kTotalBytes +
         2ULL * tm + 2ULL * ta + PairTransSublayerLayout::kTotalBytes;
}

constexpr uint64_t wl_table_offset() noexcept {
  return wl_align256(sizeof(Tc2WeightSlabHeader));
}

constexpr uint64_t wl_data_offset(uint32_t num_blocks) noexcept {
  return wl_table_offset() + wl_align256(static_cast<uint64_t>(sizeof(Tc2BlockWeightOffsets)) * num_blocks);
}

constexpr uint64_t wl_total_slab_bytes(uint32_t arch_id, uint32_t num_blocks) noexcept {
  return wl_data_offset(num_blocks) + wl_block_bytes(arch_id) * num_blocks;
}

constexpr Tc2BlockWeightOffsets wl_compute_block_offsets(uint32_t arch_id, uint32_t num_blocks, uint32_t block_idx) noexcept {
  const bool sm90 = wl_is_sm90_family(arch_id);
  const uint64_t blk_bytes = wl_block_bytes(arch_id);
  const uint64_t base = wl_data_offset(num_blocks) + static_cast<uint64_t>(block_idx) * blk_bytes;
  const uint32_t common_flags =
      TC2_WFLAG_BF16_GEMMS | TC2_WFLAG_FP32_LN_BIAS | TC2_WFLAG_ZERO_FP32_GEMM_DUP;
  const uint32_t tm_in_flags = common_flags | TC2_WFLAG_HALF_SWAPPED_INCOMING |
                               (sm90 ? TC2_WFLAG_PRETRANSPOSED_BWD : TC2_WFLAG_PRETRANSPOSED_BWD);
  const uint32_t tm_out_flags = common_flags | TC2_WFLAG_PRETRANSPOSED_BWD;

  uint64_t cur = base;
  Tc2BlockWeightOffsets o{};
  o.block_base_offset = base;
  o.block_total_bytes = blk_bytes;
  o.block_index = block_idx;
  o.arch_layout_id = arch_id;

  o.opm = {cur, OpmSublayerLayout::kTotalBytes, TC2_WLAYOUT_OPM_BF16, common_flags};
  cur += o.opm.bytes;
  o.msa_row = {cur, MsaRowSublayerLayout::kTotalBytes, TC2_WLAYOUT_MSA_ROW_BF16, common_flags};
  cur += o.msa_row.bytes;
  o.msa_col = {cur, MsaColSublayerLayout::kTotalBytes, TC2_WLAYOUT_MSA_COL_BF16, common_flags};
  cur += o.msa_col.bytes;
  o.msa_trans = {cur, MsaTransSublayerLayout::kTotalBytes, TC2_WLAYOUT_MSA_TRANS_BF16, common_flags};
  cur += o.msa_trans.bytes;

  const uint64_t tm_sz = sm90 ? TriMulSm90Layout::kTotalBytes : TriMulSm80Layout::kTotalBytes;
  const uint32_t tm_lay = sm90 ? TC2_WLAYOUT_SM90_TRIMUL_BF16 : TC2_WLAYOUT_SM80_TRIMUL_BF16;
  o.trimul_out = {cur, tm_sz, tm_lay, tm_out_flags};
  cur += tm_sz;
  o.trimul_in = {cur, tm_sz, tm_lay, tm_in_flags};
  cur += tm_sz;

  const uint64_t ta_sz = sm90 ? TriAttnSm90Layout::kTotalBytes : TriAttnSm80Layout::kTotalBytes;
  const uint32_t ta_lay = sm90 ? TC2_WLAYOUT_SM90_TRIATTN_BF16 : TC2_WLAYOUT_SM80_TRIATTN_BF16;
  o.triattn_start = {cur, ta_sz, ta_lay, common_flags};
  cur += ta_sz;
  o.triattn_end = {cur, ta_sz, ta_lay, common_flags};
  cur += ta_sz;

  o.pair_trans = {cur, PairTransSublayerLayout::kTotalBytes, TC2_WLAYOUT_PAIR_TRANS_BF16, common_flags};
  return o;
}

// Rebased offsets for an unwrapped single-block payload slice (base=0, block_idx=0).
// Every sublayer carries TC2_WFLAG_RAW_BLOCK_PAYLOAD so unpackers validate raw mode strictly.
constexpr Tc2BlockWeightOffsets wl_compute_raw_block_offsets(uint32_t arch_id) noexcept {
  Tc2BlockWeightOffsets bw = wl_compute_block_offsets(arch_id, 0u, 0u);
  const uint64_t shift = bw.block_base_offset;
  bw.block_base_offset = 0ULL;
  bw.opm.offset -= shift;
  bw.opm.flags |= TC2_WFLAG_RAW_BLOCK_PAYLOAD;
  bw.msa_row.offset -= shift;
  bw.msa_row.flags |= TC2_WFLAG_RAW_BLOCK_PAYLOAD;
  bw.msa_col.offset -= shift;
  bw.msa_col.flags |= TC2_WFLAG_RAW_BLOCK_PAYLOAD;
  bw.msa_trans.offset -= shift;
  bw.msa_trans.flags |= TC2_WFLAG_RAW_BLOCK_PAYLOAD;
  bw.trimul_out.offset -= shift;
  bw.trimul_out.flags |= TC2_WFLAG_RAW_BLOCK_PAYLOAD;
  bw.trimul_in.offset -= shift;
  bw.trimul_in.flags |= TC2_WFLAG_RAW_BLOCK_PAYLOAD;
  bw.triattn_start.offset -= shift;
  bw.triattn_start.flags |= TC2_WFLAG_RAW_BLOCK_PAYLOAD;
  bw.triattn_end.offset -= shift;
  bw.triattn_end.flags |= TC2_WFLAG_RAW_BLOCK_PAYLOAD;
  bw.pair_trans.offset -= shift;
  bw.pair_trans.flags |= TC2_WFLAG_RAW_BLOCK_PAYLOAD;
  return bw;
}

// Per-block device pointer views passed via Tc2PackBlockArgs::raw_params_ptr.
// Raw weights follow FoldJet's [out, in] layout (transposed from Haiku [in, out]).
// TriMul incoming halves are in ORIGINAL AF2 order; weight_pack_tu swaps them!
struct RawTriMulViews {
  const void* wp;    // [256, 128] BF16
  const void* bp;    // [256] BF16
  const void* wg;    // [256, 128] BF16
  const void* bg;    // [256] BF16
  const void* wo;    // [128, 128] BF16
  const void* bo;    // [128] BF16
  const void* wgo;   // [128, 128] BF16
  const void* bgo;   // [128] BF16
  const float* gi;   // [128] F32
  const float* bi;   // [128] F32
  const float* go;   // [128] F32
  const float* bo_ln;// [128] F32
};

struct RawTriAttnViews {
  const void* wq;    // [128, 128] BF16
  const void* wk;    // [128, 128] BF16
  const void* wv;    // [128, 128] BF16
  const void* wg;    // [128, 128] BF16
  const void* wb;    // [4, 128] BF16
  const void* gb;    // [128] BF16
  const void* wo;    // [128, 128] BF16
  const void* bo;    // [128] BF16
  const float* gamma;// [128] F32
  const float* beta; // [128] F32
};

struct RawOpmViews {
  const float* ln_scale;  // [256] F32 (nullable)
  const float* ln_offset; // [256] F32 (nullable)
  const void* left_w;     // [256*32] BF16 (nullable)
  const void* right_w;    // [256*32] BF16 (nullable)
  const float* left_b;    // [32] F32 (nullable)
  const float* right_b;   // [32] F32 (nullable)
  const void* out_w;      // [32*32*128] BF16 (nullable)
  const float* out_b;     // [128] F32 (nullable)
};

struct RawMsaAttnViews {
  const float* ln_m_scale;  // [256] F32 (nullable)
  const float* ln_m_offset; // [256] F32 (nullable)
  const float* ln_z_scale;  // [128] F32 (nullable; msa_row only)
  const float* ln_z_offset; // [128] F32 (nullable; msa_row only)
  const void* qkvg;         // [4*256*256] BF16 (nullable)
  const void* feat_2d;      // [128*8] BF16 (nullable; msa_row only)
  const float* gb;          // [256] F32 (nullable)
  const void* wo;           // [256*256] BF16 (nullable)
  const float* bo;          // [256] F32 (nullable)
};

struct RawTransitionViews {
  const float* ln_scale;  // [C] F32 (nullable)
  const float* ln_offset; // [C] F32 (nullable)
  const void* w1;         // [C*4C] BF16 (nullable)
  const float* b1;        // [4C] F32 (nullable)
  const void* w2;         // [4C*C] BF16 (nullable)
  const float* b2;        // [C] F32 (nullable)
};

struct RawEvoBlockViews {
  RawTriMulViews tm_out;
  RawTriMulViews tm_in;
  RawTriAttnViews ta_start;
  RawTriAttnViews ta_end;
  RawOpmViews opm;
  RawMsaAttnViews msa_row;
  RawMsaAttnViews msa_col;
  RawTransitionViews msa_trans;
  RawTransitionViews pair_trans;
};

}  // namespace tc2::trunk
