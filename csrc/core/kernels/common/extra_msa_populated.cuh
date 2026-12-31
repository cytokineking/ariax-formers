// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave-3 populated ExtraMsaStack (E = 1..5120, C_m = 64, C_z = 128) streamed
// CUDA kernel declarations + host-verifiable bounded-scratch planners, plus
// zero-transpose fused AF3/Boltz-2/Protenix MSAPairWeightedAveraging v2 and
// explicit OPM_AFTER_PWA block ordering contract helpers.
//
// Invariants:
//   - Hard scratch ceiling: < 64 MiB for ALL E in [1, 5120], L in [1, 2048].
//   - Never materializes E x L^2 row-attention scores or E x E column matrices.
//   - Capture-safe (CMDBUF=1): zero cudaMalloc/cudaFree/cudaDeviceSynchronize/getenv.
//   - NaN-safe on masked rows/columns/pairs with exact all-masked 1/n_phys fallback.
//   - Supports BOTH MSA block orderings:
//       * AF3 / Protenix / OF3: OPM(m_in, z_in) -> PWA(m_in, z_mid) -> MSATrans -> Pair
//       * Boltz-2 / BoltzGen:   PWA(m_in, z_in) -> MSATrans -> OPM(m_out, z_in) -> Pair
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "../../abi/afm_pairformer_v2_api.h"
#include "msa_pwa.cuh"

namespace ariax_formers::pf {

// ============================================================================
// Populated ExtraMsaStack Constants (AF2 / ColabFold C_m=64, C_z=128)
// ============================================================================

inline constexpr uint32_t kExtraCm = 64u;
inline constexpr uint32_t kExtraCz = 128u;
inline constexpr uint32_t kExtraCo = 32u;
inline constexpr uint32_t kExtraHeads = 8u;
inline constexpr uint32_t kExtraDh = 8u;
inline constexpr uint32_t kExtraHidden = 256u;
inline constexpr uint32_t kExtraMaxE = 5120u;
inline constexpr uint32_t kExtraMaxL = 2048u;

inline constexpr uint64_t kExtraRowPbCapBytes = 8ULL << 20;   // 8 MiB pair-bias strip cap.
inline constexpr uint64_t kExtraRowKvCapBytes = 32ULL << 20;  // 32 MiB KV strip cap.
inline constexpr uint32_t kExtraRowMaxBe = 128u;
inline constexpr uint32_t kExtraRowCtaRows = 8u;              // 8x pair-bias reuse per CTA.
inline constexpr uint32_t kExtraRowCtaQ = 4u;
inline constexpr uint32_t kExtraRowCtaK = 32u;

inline constexpr uint32_t kExtraOpmTileI = 32u;
inline constexpr uint32_t kExtraOpmTileJ = 32u;
inline constexpr uint32_t kExtraOpmChunkE = 512u;

inline constexpr uint64_t kExtraScratchBudgetBytes = 64ULL << 20;  // Hard < 64 MiB bound.

inline constexpr uint32_t kPwaV2LegacyMaxCz = 256u;
inline constexpr uint32_t kPwaV2MaxCz = 512u;
inline constexpr uint32_t kPwaV2MaxHm = 16u;
inline constexpr uint32_t kPwaV2ChunkTokens = 32768u;

inline constexpr float kExtraInvSqrt8 = 0.35355339059327379f;  // 1 / sqrt(8)
inline constexpr float kExtraDefaultMaskBias = -1e9f;
inline constexpr float kExtraDefaultOpmEps = 1e-3f;
inline constexpr float kExtraDefaultColQMeanEps = 1e-10f;

// ============================================================================
// Block Ordering Contract (AF3/Protenix/OF3 vs Boltz-2/BoltzGen vs AF2 ExtraMSA)
// ============================================================================

enum class MsaBlockOrder : uint8_t {
  kOpmBeforePwa = 0,  // AF3 / Protenix / OF3: OPM -> PWA -> MSATrans -> Pair
  kOpmAfterPwa = 1,   // Boltz-2 / BoltzGen:   PWA -> MSATrans -> OPM -> Pair
};

inline MsaBlockOrder msa_block_order_from_op_flags(uint64_t op_flags) noexcept {
  return ((op_flags & AFM_PF_OP_MSA_OPM_AFTER_PWA) != 0ULL)
             ? MsaBlockOrder::kOpmAfterPwa
             : MsaBlockOrder::kOpmBeforePwa;
}

// ============================================================================
// Pure-Host Overflow-Checked Bounded-Scratch Planners
// ============================================================================

inline uint64_t extra_align256(uint64_t n) noexcept {
  return (n + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
}

inline bool extra_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a != 0ULL && b > UINT64_MAX / a) return false;
  *out = a * b;
  return true;
}

inline bool extra_add_align256_u64(uint64_t* acc, uint64_t bytes) noexcept {
  if (bytes > UINT64_MAX - (AFM_PF_ALIGN - 1ULL)) return false;
  const uint64_t ab = extra_align256(bytes);
  if (ab > UINT64_MAX - *acc) return false;
  *acc += ab;
  return true;
}

inline bool extra_valid_eps(float eps) noexcept {
  return std::isfinite(eps) && eps > 0.0f;
}

inline bool extra_valid_mask_bias(float bias) noexcept {
  return std::isfinite(bias) && bias < 0.0f;
}

inline bool extra_ranges_overlap(
    const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0ULL || b_bytes == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return (pa < pb + b_bytes) && (pb < pa + a_bytes);
}

// Reject partial overlap; allow exact equality only when caller explicitly enables it.
inline bool extra_valid_inout_span(
    const void* in_ptr, const void* out_ptr, uint64_t bytes, bool allow_exact_inplace) noexcept {
  if (!in_ptr || !out_ptr || bytes == 0ULL) return false;
  if (in_ptr == out_ptr) return allow_exact_inplace;
  return !extra_ranges_overlap(in_ptr, bytes, out_ptr, bytes);
}

struct ExtraMsaRowPlan {
  uint32_t b_q = 0;           // Query strip rows (<= L; single pass when b_q == L).
  uint32_t b_e = 0;           // Extra-MSA row strip size (<= 128; 64..128 for E>=64, L<=2048).
  uint32_t num_q_strips = 0;
  uint32_t num_e_strips = 0;
  uint64_t pb_bytes = 0;      // [b_q, L, 8] BF16 (aligned 256B).
  uint64_t kv_bytes = 0;      // [b_e, L, 2*64] BF16 (aligned 256B).
  uint64_t qg_bytes = 0;      // [b_e, b_q, 2*64] BF16 (aligned 256B).
  uint64_t total_bytes = 0;
};

struct ExtraMsaOpmPlan {
  uint32_t ni = 0;            // Pair tile height (<= 32).
  uint32_t nj = 0;            // Pair tile width (<= 32).
  uint32_t b_e = 0;           // Extra-MSA chunk depth (<= 512).
  uint64_t l_sub_bytes = 0;   // [ni, 32, b_e] BF16 (aligned 256B).
  uint64_t r_sub_bytes = 0;   // [nj, 32, b_e] BF16 (aligned 256B).
  uint64_t p_acc_bytes = 0;   // [ni*nj, 1024] FP32 (aligned 256B).
  uint64_t n_tile_bytes = 0;  // [ni*nj] FP32 (aligned 256B).
  uint64_t total_bytes = 0;
};

struct ExtraMsaScratchLayout {
  ExtraMsaRowPlan row;
  ExtraMsaOpmPlan opm;
  uint64_t col_global_bytes = 0;  // 0 B (single-CTA-per-column fused 3-pass kernel).
  uint64_t trans_bytes = 0;       // 0 B (SMEM-resident fused LN+W1+ReLU+W2+Res kernel).
  uint64_t peak_bytes = 0;        // max(row, col_global, trans, opm) — strictly < 64 MiB.
};

struct PfMsaPwaV2ScratchLayout {
  uint32_t r_max = 0;
  uint64_t w_bytes = 0;        // [H_m, L, L] BF16 (single softmax buffer; zero z_n / b_llh).
  uint64_t mch_bytes = 0;      // [r_max, L, C_m] BF16.
  uint64_t vg_bytes = 0;       // [r_max, L, 2*H_m*D_m] BF16.
  uint64_t o_gated_bytes = 0;  // [r_max, L, H_m*D_m] BF16 (zero v_t / o_t transpose buffers!).
  uint64_t total_bytes = 0;
};

inline int32_t extra_msa_plan_row(uint32_t L, uint32_t E, ExtraMsaRowPlan* out) noexcept {
  if (!out || L == 0u || L > kExtraMaxL || E == 0u || E > kExtraMaxE) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t pb_row_bytes = static_cast<uint64_t>(L) * kExtraHeads * 2ULL;
  uint32_t b_q = static_cast<uint32_t>(
      std::min<uint64_t>(L, std::max<uint64_t>(1ULL, kExtraRowPbCapBytes / pb_row_bytes)));
  if (b_q >= 16u && b_q < L) b_q &= ~15u;

  const uint64_t kv_row_bytes = static_cast<uint64_t>(L) * 2ULL * kExtraCm * 2ULL;
  uint32_t b_e = static_cast<uint32_t>(std::min<uint64_t>(
      E, std::max<uint64_t>(1ULL, std::min<uint64_t>(kExtraRowMaxBe, kExtraRowKvCapBytes / kv_row_bytes))));
  if (b_e >= 8u && b_e < E) b_e &= ~7u;

  uint64_t pb_raw = 0, kv_raw = 0, qg_raw = 0, tot = 0;
  if (!extra_mul_u64(b_q, pb_row_bytes, &pb_raw) ||
      !extra_mul_u64(b_e, kv_row_bytes, &kv_raw) ||
      !extra_mul_u64(static_cast<uint64_t>(b_e) * b_q, 2ULL * kExtraCm * 2ULL, &qg_raw)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  const uint64_t pb_a = extra_align256(pb_raw);
  const uint64_t kv_a = extra_align256(kv_raw);
  const uint64_t qg_a = extra_align256(qg_raw);
  if (!extra_add_align256_u64(&tot, pb_a) ||
      !extra_add_align256_u64(&tot, kv_a) ||
      !extra_add_align256_u64(&tot, qg_a)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  if (tot >= kExtraScratchBudgetBytes) return AFM_PF_ERR_OOM;

  out->b_q = b_q;
  out->b_e = b_e;
  out->num_q_strips = (L + b_q - 1u) / b_q;
  out->num_e_strips = (E + b_e - 1u) / b_e;
  out->pb_bytes = pb_a;
  out->kv_bytes = kv_a;
  out->qg_bytes = qg_a;
  out->total_bytes = tot;
  return AFM_PF_OK;
}

inline int32_t extra_msa_plan_opm(uint32_t L, uint32_t E, ExtraMsaOpmPlan* out) noexcept {
  if (!out || L == 0u || L > kExtraMaxL || E == 0u || E > kExtraMaxE) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint32_t ni = std::min<uint32_t>(L, kExtraOpmTileI);
  const uint32_t nj = std::min<uint32_t>(L, kExtraOpmTileJ);
  const uint32_t b_e = std::min<uint32_t>(E, kExtraOpmChunkE);

  const uint64_t l_sub = extra_align256(static_cast<uint64_t>(ni) * kExtraCo * b_e * 2ULL);
  const uint64_t r_sub = extra_align256(static_cast<uint64_t>(nj) * kExtraCo * b_e * 2ULL);
  const uint64_t p_acc =
      extra_align256(static_cast<uint64_t>(ni) * nj * kExtraCo * kExtraCo * 4ULL);
  const uint64_t n_tile = extra_align256(static_cast<uint64_t>(ni) * nj * 4ULL);
  const uint64_t tot = l_sub + r_sub + p_acc + n_tile;
  if (tot >= kExtraScratchBudgetBytes) return AFM_PF_ERR_OOM;

  out->ni = ni;
  out->nj = nj;
  out->b_e = b_e;
  out->l_sub_bytes = l_sub;
  out->r_sub_bytes = r_sub;
  out->p_acc_bytes = p_acc;
  out->n_tile_bytes = n_tile;
  out->total_bytes = tot;
  return AFM_PF_OK;
}

inline int32_t extra_msa_populated_scratch_bytes(
    uint32_t L, uint32_t E, ExtraMsaScratchLayout* out) noexcept {
  if (!out) return AFM_PF_ERR_INVALID_ARG;
  ExtraMsaScratchLayout lay{};
  int32_t rc = extra_msa_plan_row(L, E, &lay.row);
  if (rc != AFM_PF_OK) return rc;
  rc = extra_msa_plan_opm(L, E, &lay.opm);
  if (rc != AFM_PF_OK) return rc;
  lay.col_global_bytes = 0ULL;
  lay.trans_bytes = 0ULL;
  lay.peak_bytes = std::max<uint64_t>(lay.row.total_bytes, lay.opm.total_bytes);
  if (lay.peak_bytes >= kExtraScratchBudgetBytes) return AFM_PF_ERR_OOM;
  *out = lay;
  return AFM_PF_OK;
}

inline uint32_t pwa_align8(uint32_t n) noexcept {
  return (n + 7u) & ~7u;
}

inline int32_t pf_msa_pwa_fused_v2_scratch_bytes(
    const PfMsaPwaParams& p, PfMsaPwaV2ScratchLayout* out) noexcept {
  if (!out) return AFM_PF_ERR_INVALID_ARG;
  if (p.L == 0u || p.L > AFM_PF_MAX_L || p.N_msa == 0u || p.N_msa > AFM_PF_MAX_MSA ||
      p.C_m == 0u || p.C_z == 0u || p.C_z > kPwaV2MaxCz ||
      p.H_m == 0u || p.H_m > kPwaV2MaxHm || p.D_m == 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  uint64_t l2 = 0, hd = 0, w_raw = 0, mch_raw = 0, vg_raw = 0, og_raw = 0;
  if (!extra_mul_u64(p.L, p.L, &l2) || !extra_mul_u64(p.H_m, p.D_m, &hd) ||
      !extra_mul_u64(p.H_m, l2 * 2ULL, &w_raw)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  uint32_t r_max = static_cast<uint32_t>(
      std::max<uint64_t>(1ULL, std::min<uint64_t>(p.N_msa, std::min<uint64_t>(64ULL, kPwaV2ChunkTokens / p.L))));
  if (p.D_m == 8u) {
    if (r_max >= 16u && r_max < p.N_msa) r_max &= ~15u;  // Align to BR=16 D8 TC tile to eliminate chunk tails.
  } else {
    if (r_max >= 8u && r_max < p.N_msa) r_max &= ~7u;    // Align to BR=8 TC tile to eliminate chunk tails.
  }
  const uint64_t tok = static_cast<uint64_t>(r_max) * p.L;
  if (!extra_mul_u64(tok, static_cast<uint64_t>(p.C_m) * 2ULL, &mch_raw) ||
      !extra_mul_u64(tok, hd * 4ULL, &vg_raw) ||
      !extra_mul_u64(tok, hd * 2ULL, &og_raw)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  uint64_t tot = 0;
  if (!extra_add_align256_u64(&tot, w_raw) ||
      !extra_add_align256_u64(&tot, mch_raw) ||
      !extra_add_align256_u64(&tot, vg_raw) ||
      !extra_add_align256_u64(&tot, og_raw)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  out->r_max = r_max;
  out->w_bytes = extra_align256(w_raw);
  out->mch_bytes = extra_align256(mch_raw);
  out->vg_bytes = extra_align256(vg_raw);
  out->o_gated_bytes = extra_align256(og_raw);
  out->total_bytes = tot;
  return AFM_PF_OK;
}

// ============================================================================
// Sublayer Parameter Descriptors (Raw PyTorch [out_features, in_features] BF16)
// ============================================================================

struct ExtraMsaRowAttnParams {
  uint32_t E = 0;                // Extra-MSA depth [1..5120].
  uint32_t L = 0;                // Sequence length [1..2048].
  uint8_t norm_m_kind = AFM_PF_NORM_LN;
  uint8_t norm_m_scale = 1;
  uint8_t norm_m_offset = 1;
  uint8_t norm_z_kind = AFM_PF_NORM_LN;
  uint8_t norm_z_scale = 1;
  uint8_t norm_z_offset = 1;
  uint8_t _pad[2] = {};
  float eps_m = 1e-5f;
  float eps_z = 1e-5f;
  float mask_bias = kExtraDefaultMaskBias;
  const float* ln_m_s = nullptr;  // [64] FP32
  const float* ln_m_b = nullptr;  // [64] FP32
  const float* ln_z_s = nullptr;  // [128] FP32
  const float* ln_z_b = nullptr;  // [128] FP32
  const void* w_z = nullptr;      // [8, 128] BF16
  const void* w_qkvg = nullptr;   // [256, 64] BF16 (Q, K, V, G each [64, 64])
  const float* g_b = nullptr;     // [64] FP32 (nullable; AF2 default = 1.0f)
  const void* w_o = nullptr;      // [64, 64] BF16
  const float* b_o = nullptr;     // [64] FP32 (nullable)
};

struct ExtraMsaColGlobalParams {
  uint32_t E = 0;                // Extra-MSA depth [1..5120].
  uint32_t L = 0;                // Sequence length [1..2048].
  uint8_t shared_kv = 0;         // 0 = per-head K/V ([64,64]); 1 = AF2 MQA shared K/V ([8,64]).
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t has_scale = 1;
  uint8_t has_offset = 1;
  float eps_norm = 1e-5f;
  float eps_q = kExtraDefaultColQMeanEps;
  float mask_bias = kExtraDefaultMaskBias;
  const float* ln_s = nullptr;   // [64] FP32
  const float* ln_b = nullptr;   // [64] FP32
  const void* w_q = nullptr;     // [64, 64] BF16
  const void* w_k = nullptr;     // [64, 64] (shared_kv=0) or [8, 64] (shared_kv=1) BF16
  const void* w_v = nullptr;     // [64, 64] (shared_kv=0) or [8, 64] (shared_kv=1) BF16
  const void* w_g = nullptr;     // [64, 64] BF16
  const float* g_b = nullptr;    // [64] FP32 (nullable)
  const void* w_o = nullptr;     // [64, 64] BF16
  const float* b_o = nullptr;    // [64] FP32 (nullable)
};

struct ExtraMsaTransParams {
  uint32_t E = 0;                // Extra-MSA depth [1..5120].
  uint32_t L = 0;                // Sequence length [1..2048].
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t has_scale = 1;
  uint8_t has_offset = 1;
  uint8_t _pad = 0;
  float eps_norm = 1e-5f;
  const float* ln_s = nullptr;   // [64] FP32
  const float* ln_b = nullptr;   // [64] FP32
  const void* w_1 = nullptr;     // [256, 64] BF16
  const float* b_1 = nullptr;    // [256] FP32 (nullable)
  const void* w_2 = nullptr;     // [64, 256] BF16
  const float* b_2 = nullptr;    // [64] FP32 (nullable)
};

struct ExtraMsaOpmParams {
  uint32_t E = 0;                // Extra-MSA depth [1..5120].
  uint32_t L = 0;                // Sequence length [1..2048].
  uint8_t bias_after_mean = 0;   // 0 = AF2 (W*P + b)/n; 1 = AF3 W*(P/n) + b.
  uint8_t use_bf16_denom = 0;    // 1 = round_bf16(eps_denom) (matches AF2 bf16 mask).
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t has_scale = 1;
  uint8_t has_offset = 1;
  uint8_t _pad[3] = {};
  float eps_norm = 1e-5f;
  float eps_denom = kExtraDefaultOpmEps;
  const float* ln_s = nullptr;   // [64] FP32
  const float* ln_b = nullptr;   // [64] FP32
  const void* w_lr = nullptr;    // [64, 64] BF16 (left [32, 64], right [32, 64])
  const float* b_l = nullptr;    // [32] FP32 (nullable)
  const float* b_r = nullptr;    // [32] FP32 (nullable)
  const void* w_out = nullptr;   // [128, 1024] BF16
  const float* b_out = nullptr;  // [128] FP32 (nullable)
};

struct ExtraMsaBlockParams {
  uint8_t opm_first = 0;         // 0 = Row -> ColGlobal -> Trans -> OPM (AF2); 1 = OPM first.
  uint8_t _pad[7] = {};
  ExtraMsaRowAttnParams row_attn;
  ExtraMsaColGlobalParams col_global;
  ExtraMsaTransParams trans;
  ExtraMsaOpmParams opm;
};

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

// Streamed ExtraMsaStack sublayer launchers (100% zero-cuBLAS, capture-safe).
int32_t extra_msa_row_attn_fwd_launch(
    const ExtraMsaRowAttnParams& p,
    const void* m_in,              // [E, L, 64] BF16
    const void* z_in,              // [L, L, 128] BF16
    void* m_out,                   // [E, L, 64] BF16 (exact inplace allowed only if single q_strip)
    const uint8_t* seq_mask_u8,    // [L] U8 (nullable)
    const uint8_t* msa_mask_u8,    // [E, L] U8 (nullable)
    void* scratch,
    uint64_t scratch_bytes,
    cudaStream_t stream) noexcept;

int32_t extra_msa_col_global_attn_fwd_launch(
    const ExtraMsaColGlobalParams& p,
    const void* m_in,              // [E, L, 64] BF16
    void* m_out,                   // [E, L, 64] BF16 (exact inplace allowed)
    const uint8_t* seq_mask_u8,    // [L] U8 (nullable)
    const uint8_t* msa_mask_u8,    // [E, L] U8 (nullable)
    cudaStream_t stream) noexcept;

int32_t extra_msa_trans_fwd_launch(
    const ExtraMsaTransParams& p,
    const void* m_in,              // [E, L, 64] BF16
    void* m_out,                   // [E, L, 64] BF16 (exact inplace allowed)
    const uint8_t* seq_mask_u8,    // [L] U8 (nullable)
    const uint8_t* msa_mask_u8,    // [E, L] U8 (nullable)
    cudaStream_t stream) noexcept;

int32_t extra_msa_opm_fwd_launch(
    const ExtraMsaOpmParams& p,
    const void* m_in,              // [E, L, 64] BF16
    const void* z_in,              // [L, L, 128] BF16
    void* z_out,                   // [L, L, 128] BF16 (exact inplace allowed)
    const uint8_t* seq_mask_u8,    // [L] U8 (nullable)
    const uint8_t* msa_mask_u8,    // [E, L] U8 (nullable)
    const float* seq_weights_f32,  // [E] FP32 (nullable)
    void* scratch,
    uint64_t scratch_bytes,
    cudaStream_t stream) noexcept;

int32_t extra_msa_populated_block_fwd_launch(
    const ExtraMsaBlockParams& blk,
    const void* m_in,              // [E, L, 64] BF16
    const void* z_in,              // [L, L, 128] BF16
    void* m_tmp,                   // [E, L, 64] BF16 ping-pong buffer (disjoint from m_in/m_out)
    void* m_out,                   // [E, L, 64] BF16
    void* z_out,                   // [L, L, 128] BF16 (exact inplace allowed)
    const uint8_t* seq_mask_u8,
    const uint8_t* msa_mask_u8,
    const float* seq_weights_f32,
    void* scratch,
    uint64_t scratch_bytes,
    cudaStream_t stream) noexcept;

// Zero-transpose fused AF3 / Boltz-2 / Protenix MSAPairWeightedAveraging v2.
// Drop-in replacement for pf_msa_pwa_fwd_launch: eliminates z_n, b_llh, v_t, and o_t.
int32_t pf_msa_pwa_fused_v2_launch(
    const PfMsaPwaParams& p,
    const void* m_in,              // [N_msa, L, C_m] BF16
    const void* z_in,              // [L, L, C_z] BF16
    void* m_out,                   // [N_msa, L, C_m] BF16 (exact inplace allowed)
    const uint8_t* seq_mask_u8,    // [L] U8 (nullable)
    const uint8_t* pair_mask_2d,   // [L, L] U8 (nullable)
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

#endif  // TC2_HAS_CUDA || __CUDACC__

}  // namespace ariax_formers::pf
