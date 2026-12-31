// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Standalone BoltzGen-specific CUDA primitives (sm_80/86/89/90a/120a, capture-safe):
//   1. Fused MiniTriangularUpdate (boltzgen/model/layers/triangular.py:MiniTriangularUpdate):
//      - Exact BoltzGen math:
//          x_n = LN_in(z)
//          x   = (p_in(x_n) * sigmoid(g_in(x_n))) * pair_mask
//          a1, b1, a2, b2 = chunk(x, 4, dim=-1)      // C_b = C_mid / 2 (= C_z / 4)
//          x1[i,j,d] = sum_k a1[i,k,d] * b1[j,k,d]   // outgoing, FP32 accum
//          x2[i,j,d] = sum_k a2[k,i,d] * b2[k,j,d]   // incoming, FP32 accum
//          y_n = LN_out(cat([x1, x2]))               // dim C_mid (= C_z / 2)
//          delta = p_out(y_n) * sigmoid(g_out(y_n))  // NOTE: g_out takes y_n, NOT x_n!
//          z_out = (add_residual ? z_in : 0) + delta (+ optional post_ln)
//      - Fast SMEM-resident Tensor-Core (mma.sync.m16n8k16) fused input & output stages
//        for C_z in {64, 128, 256} (C_mid = C_z / 2): 4.1x HBM cut, SMEM <= 35.1 KiB,
//        zero NaN leakage across masked pairs, alias-safe z_out == z_in.
//   2. Fused s_to_z broadcast outer sum (MiniformerLayer, ConfidenceModule, AffinityModule):
//          z_out[b,i,j,c] = (add_residual ? z_in : 0) + (s @ W_1^T)[b,i,c] + (s @ W_2^T)[b,j,c]
//   3. Fused MiniformerLayer / MiniformerNoSeqLayer + full stack launcher:
//      Exact forward order: [optional s_to_z] -> MiniTriangularUpdate -> Transition_z ->
//      [if has_single: pre_norm_s + AttentionPairBias (+ optional qk_norm) -> Transition_s ->
//      optional s_post_norm] / [else: optional z_post_norm].
//   4. Fused BoltzGen Double-Gated ConditionedTransitionBlock
//      (boltzgen/model/modules/transformers.py:ConditionedTransitionBlock + utils.py:SwiGLU):
//      - Exact lucidrains / BoltzGen math:
//          a_hat   = LN_no_affine(a)
//          s_hat   = LN_no_offset(s)                 // weight only, no bias
//          a_tilde = sigmoid(W_scale * s_hat + b_scale) * a_hat + W_bias * s_hat
//          [u, g]  = W_swish * a_tilde               // NOTE utils.py SwiGLU: u FIRST, g SECOND!
//          v       = W_ab * a_tilde
//          b       = (silu(g) * u) * v               // 3-way double-gated hidden!
//          og      = sigmoid(W_og * s + b_og)        // NOTE: RAW s, NOT s_hat!
//          y       = (res_in ? res_in : 0) + og * (W_ba * b)
//          a_out   = has_post_ln ? LN_post(y) : y
//      - Single-launch SMEM-resident Tensor-Core kernel for C_a == C_cond == 128 (Atom
//        Encoder/Decoder: 28.5 KiB SMEM, 0 B scratch, 0 cuBLAS calls, ~12x HBM cut!).
//      - Fused cuBLAS + vectorized uint4 path for C_a in {384, 768} & arbitrary (C_a, C_cond, H),
//        including OutTokenFeatUpdate (C_a=768, C_cond=1024).
//   5. Optional in-place QK LayerNorm on packed [B*L, 4*H*D] QKVG buffer (use_qk_norm=True).
//
// Invariants:
//   - 100% CUDA-Graph capture-safe (CMDBUF=1): zero cudaMalloc/cudaFree/sync/getenv/atomicAdd
//   - Multi-arch clean (sm_80/86/89/90a/120a), all static SMEM <= 49,152 B (48 KiB)
//   - Pure C++20 host-includable when TC2_HAS_CUDA=0 (all structs + exact scratch sizers visible)
#pragma once

#include <algorithm>
#include <cstdint>

#include "pair_swiglu.cuh"
#include "single_apb.cuh"

namespace ariax_formers::pf {

inline constexpr uint64_t kBgCondTransChunkTokens = 16384ULL;
inline constexpr uint32_t kBgMaxSmemBytes = 49152u;  // 48 KiB => >= 2 CTAs/SM on sm_89/120a

inline constexpr uint64_t bg_align256(uint64_t n) noexcept {
  return (n + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
}

// ============================================================================
// 1. MiniTriangularUpdate parameters & exact scratch sizer
// ============================================================================

struct PfBoltzGenMiniTriMulParams {
  uint32_t B = 1;                 // Batch count (>= 1; e.g. 1 for trunk, B*T for templates).
  uint32_t L = 0;                 // Sequence / token length.
  uint32_t C_z = 128;             // Pair channels (TC fast path: 64, 128, 256; arbitrary fallback).
  uint32_t C_mid = 0;             // Concatenated contraction dim (0 => C_z / 2; even, >= 2).
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t has_scale = 1;
  uint8_t has_offset = 1;         // BoltzGen nn.LayerNorm has weight & bias.
  uint8_t add_residual = 1;       // 1: z_out = z_in + delta; 0: z_out = delta.
  uint8_t has_post_ln = 0;        // 1: apply optional post_ln(z_out).
  uint8_t batched_masks = 0;      // 0: shared [L]/[L,L] masks across B; 1: per-batch [B,L]/[B,L,L].
  uint8_t _pad[2] = {};
  float eps_in = 1e-5f;
  float eps_out = 1e-5f;
  float eps_post = 1e-5f;
  // norm_in: [C_z] FP32
  const float* ln_in_s = nullptr;
  const float* ln_in_b = nullptr;
  // Input projections (PyTorch row-major [out, in] BF16):
  //   Fused w_pg_in [4*C_mid, C_z] (= [w_p_in; w_g_in]) takes precedence when non-null;
  //   otherwise separate w_p_in [2*C_mid, C_z] and w_g_in [2*C_mid, C_z].
  //   The 4 equal quarters (width C_b = C_mid / 2) are [a1, b1, a2, b2] matching
  //   torch.chunk(x, 4, dim=-1): x1 = einsum("bikd,bjkd->bijd", a1, b1),
  //                              x2 = einsum("bkid,bkjd->bijd", a2, b2).
  const void* w_pg_in = nullptr;
  const void* w_p_in = nullptr;
  const void* w_g_in = nullptr;
  const float* b_p_in = nullptr;  // Optional [2*C_mid] FP32 (nullptr for BoltzGen bias=False).
  const float* b_g_in = nullptr;  // Optional [2*C_mid] FP32.
  // norm_out: [C_mid] FP32
  const float* ln_out_s = nullptr;
  const float* ln_out_b = nullptr;
  // Output projections (PyTorch row-major [out, in] BF16):
  //   BOTH p_out and g_out take y_n = norm_out(cat([x1, x2])) of dim C_mid!
  //   Fused w_pg_out [2*C_z, C_mid] (= [w_p_out; w_g_out]) takes precedence when non-null;
  //   otherwise separate w_p_out [C_z, C_mid] and w_g_out [C_z, C_mid].
  const void* w_pg_out = nullptr;
  const void* w_p_out = nullptr;
  const void* w_g_out = nullptr;
  const float* b_p_out = nullptr; // Optional [C_z] FP32.
  const float* b_g_out = nullptr; // Optional [C_z] FP32.
  // Optional post_ln: [C_z] FP32 (applied iff has_post_ln == 1).
  const float* ln_post_s = nullptr;
  const float* ln_post_b = nullptr;
};

inline constexpr uint64_t pf_boltzgen_mini_trimul_scratch_bytes(
    uint32_t L, uint32_t C_z, uint32_t C_mid = 0u) noexcept {
  if (L == 0u || C_z == 0u) return 0ULL;
  const uint32_t cm = (C_mid > 0u) ? C_mid : (C_z >> 1);
  if (cm < 2u || (cm & 1u) != 0u) return 0ULL;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t ab_b = bg_align256(2ULL * cm * L2 * 2ULL);  // [2*C_mid, L, L] BF16
  const uint64_t t_b = bg_align256(static_cast<uint64_t>(cm) * L2 * 2ULL);  // [C_mid, L, L] BF16
  const uint64_t max_c = (C_z > 2u * cm) ? static_cast<uint64_t>(C_z) : static_cast<uint64_t>(2u * cm);
  const uint64_t row_ws = bg_align256(static_cast<uint64_t>(L) * C_z * 2ULL) +
                          2ULL * bg_align256(static_cast<uint64_t>(L) * max_c * 2ULL);
  return ab_b + t_b + row_ws;
}

// ============================================================================
// 2. s_to_z broadcast outer sum parameters & exact scratch sizer
// ============================================================================

struct PfBoltzGenSToZParams {
  uint32_t B = 1;
  uint32_t L = 0;
  uint32_t C_s = 0;
  uint32_t C_z = 0;
  uint8_t add_residual = 1;  // 1: z_out = z_in + a[:,None] + b[None,:]; 0: z_out = a[:,None] + b[None,:].
  uint8_t _pad[7] = {};
  // Fused w_12 [2*C_z, C_s] (= [w_1; w_2]) takes precedence when non-null;
  // otherwise separate w_1 [C_z, C_s] (row/i broadcast) and w_2 [C_z, C_s] (col/j broadcast).
  const void* w_12 = nullptr;
  const void* w_1 = nullptr;
  const void* w_2 = nullptr;
  const float* b_1 = nullptr;  // Optional [C_z] FP32.
  const float* b_2 = nullptr;  // Optional [C_z] FP32.
};

inline constexpr uint64_t pf_boltzgen_s_to_z_scratch_bytes(
    uint32_t B, uint32_t L, uint32_t C_z) noexcept {
  if (B == 0u || L == 0u || C_z == 0u) return 0ULL;
  return bg_align256(static_cast<uint64_t>(B) * L * C_z * 2ULL) * 2ULL;
}

// ============================================================================
// 3. Optional QK LayerNorm on packed [B*L, 4*H*D] QKVG buffer
// ============================================================================

struct PfBoltzGenQkNormParams {
  uint64_t num_tokens = 0;  // B * L
  uint32_t H = 0;           // Attention heads
  uint32_t D = 0;           // Head dim (e.g. 24, 32, 48, 64)
  float eps = 1e-5f;
  uint32_t _pad = 0;
  const float* q_norm_s = nullptr;  // [D] FP32 (nullable => unit scale)
  const float* q_norm_b = nullptr;  // [D] FP32 (nullable => zero bias)
  const float* k_norm_s = nullptr;  // [D] FP32 (nullable => unit scale)
  const float* k_norm_b = nullptr;  // [D] FP32 (nullable => zero bias)
};

// ============================================================================
// 4. Fused MiniformerLayer / MiniformerNoSeqLayer parameters & scratch sizer
// ============================================================================

struct PfBoltzGenMiniformerLayerParams {
  uint32_t B = 1;
  uint32_t L = 0;
  uint32_t C_z = 128;
  uint32_t C_s = 0;           // 0 when has_single == 0 (MiniformerNoSeqLayer).
  uint8_t has_single = 1;     // 1: MiniformerLayer; 0: MiniformerNoSeqLayer.
  uint8_t has_s_to_z = 0;     // 1: run s_to_z outer sum before MiniTriangularUpdate.
  uint8_t has_s_post_norm = 0;// 1: apply s_post_norm (LayerNorm(C_s)) when has_single == 1.
  uint8_t has_z_post_norm = 0;// 1: apply z_post_norm (LayerNorm(C_z)) when has_single == 0.
  uint8_t batched_masks = 0;  // 0: shared [L]/[L,L] masks; 1: per-batch [B,L]/[B,L,L].
  uint8_t _pad[3] = {};
  float eps_post_s = 1e-5f;
  float eps_post_z = 1e-5f;

  PfBoltzGenSToZParams s_to_z{};
  PfBoltzGenMiniTriMulParams mini_trimul{};
  PfTransParams trans_z{};
  PfSingleApbParams apb{};
  PfTransParams trans_s{};

  const float* s_post_ln_s = nullptr;  // [C_s] FP32
  const float* s_post_ln_b = nullptr;  // [C_s] FP32
  const float* z_post_ln_s = nullptr;  // [C_z] FP32
  const float* z_post_ln_b = nullptr;  // [C_z] FP32
};

inline constexpr uint64_t pf_boltzgen_miniformer_layer_scratch_bytes(
    uint32_t B,
    uint32_t L,
    uint32_t C_z,
    uint32_t C_mid,
    uint32_t C_s,
    uint32_t H_s,
    uint32_t D_s,
    uint32_t H_z_trans,
    uint32_t H_s_trans,
    uint8_t has_single,
    uint8_t has_s_to_z) noexcept {
  if (B == 0u || L == 0u || C_z == 0u) return 0ULL;
  uint64_t need = pf_boltzgen_mini_trimul_scratch_bytes(L, C_z, C_mid);
  if (has_single && has_s_to_z) {
    const uint64_t s2z = pf_boltzgen_s_to_z_scratch_bytes(B, L, C_z);
    if (s2z > need) need = s2z;
  }
  // Pair transition scratch: always reserve worst-case fallback scratch so
  // misaligned (e.g., offset-1 BF16) inputs never OOM when bypassing SMEM fusion.
  if (H_z_trans > 0u) {
    const uint64_t tot = static_cast<uint64_t>(B) * L * L;
    const uint64_t t_max = (tot < 32768ULL) ? tot : 32768ULL;
    const uint64_t tz_b = 2ULL * bg_align256(t_max * C_z * 2ULL) +
                          bg_align256(t_max * 2ULL * H_z_trans * 2ULL) +
                          bg_align256(t_max * H_z_trans * 2ULL);
    if (tz_b > need) need = tz_b;
  }
  if (has_single && C_s > 0u) {
    // AttentionPairBias runs per batch item b (B_apb = 1) when B > 1 so each batch uses its own z[b].
    const uint64_t L2 = static_cast<uint64_t>(L) * L;
    const uint64_t hd = static_cast<uint64_t>(H_s) * D_s;
    const uint64_t apb_b = bg_align256(static_cast<uint64_t>(H_s) * L2 * 2ULL) +
                           bg_align256(static_cast<uint64_t>(L) * C_s * 2ULL) +
                           bg_align256(static_cast<uint64_t>(L) * 4ULL * hd * 2ULL) +
                           bg_align256(static_cast<uint64_t>(L) * hd * 2ULL);
    if (apb_b > need) need = apb_b;
    // Single transition scratch.
    if (H_s_trans > 0u) {
      const uint64_t bl = static_cast<uint64_t>(B) * L;
      const uint64_t t_max = (bl < 32768ULL) ? bl : 32768ULL;
      const uint64_t ts_b = 2ULL * bg_align256(t_max * C_s * 2ULL) +
                            bg_align256(t_max * 2ULL * H_s_trans * 2ULL) +
                            bg_align256(t_max * H_s_trans * 2ULL);
      if (ts_b > need) need = ts_b;
    }
  }
  return need;
}

// ============================================================================
// 5. BoltzGen Double-Gated ConditionedTransitionBlock parameters & scratch sizer
// ============================================================================

struct PfBoltzGenCondTransParams {
  uint64_t num_tokens = 0;    // Total tokens T (= B * L or B * N_atoms).
  uint32_t C_a = 0;           // Input/output feature dim (e.g. 128, 384, 768).
  uint32_t C_cond = 0;        // Conditioning dim (0 => C_a; e.g. 1024 for OutTokenFeatUpdate).
  uint32_t H = 0;             // Inner dim (= expansion_factor * C_a, default 2 * C_a).
  uint8_t has_post_ln = 0;    // 1: fuse DiffusionTransformerLayer.post_lnorm(res + delta).
  uint8_t _pad[3] = {};
  float eps_a = 1e-5f;        // AdaLN a_norm epsilon.
  float eps_s = 1e-5f;        // AdaLN s_norm epsilon.
  float eps_post = 1e-5f;     // Optional post_lnorm epsilon.
  // AdaLN(a, s):
  //   a_hat = LN_no_affine(a, eps_a)
  //   s_hat = LN_no_offset(s, adaln_s_ln_s, eps_s)   (scale only, bias=False)
  //   a_tilde = sigmoid(s_hat @ adaln_scale_w^T + adaln_scale_b) * a_hat + (s_hat @ adaln_bias_w^T)
  const float* adaln_s_ln_s = nullptr;  // [C_cond] FP32
  const void* w_adaln_sb = nullptr;     // Optional fused [2*C_a, C_cond] BF16 ([scale; bias]).
  const void* adaln_scale_w = nullptr;  // [C_a, C_cond] BF16 (used when w_adaln_sb == nullptr).
  const float* adaln_scale_b = nullptr; // [C_a] FP32 (HAS bias!).
  const void* adaln_bias_w = nullptr;   // [C_a, C_cond] BF16 (bias=False).
  // Lucidrains double-gated hidden (transformers.py:45-50, utils.py:29-35):
  //   [u, g] = a_tilde @ w_swish^T   (u = [0:H] linear, g = [H:2*H] SiLU-gated!)
  //   v      = a_tilde @ w_ab^T      (v = [0:H] linear)
  //   b      = (silu(g) * u) * v     (exact 3-way product!)
  //   y_lin  = b @ w_ba^T            ([C_a, H] BF16)
  //   Optional fused w_ugv [3*H, C_a] (= [w_u; w_g; w_ab]) takes precedence when non-null;
  //   otherwise w_swish [2*H, C_a] (= swish_gate[0].weight) and w_ab [H, C_a] (= a_to_b.weight).
  const void* w_ugv = nullptr;          // Optional fused [3*H, C_a] BF16.
  const void* w_swish = nullptr;        // [2*H, C_a] BF16 (first H = u, second H = g).
  const void* w_ab = nullptr;           // [H, C_a] BF16 (a_to_b).
  const void* w_ba = nullptr;           // [C_a, H] BF16 (b_to_a).
  // Output gate on RAW (un-normalized!) s_cond:
  //   og = sigmoid(s_cond @ og_w^T + og_b)
  const void* og_w = nullptr;           // [C_a, C_cond] BF16
  const float* og_b = nullptr;          // [C_a] FP32 (init -2.0)
  // Optional DiffusionTransformerLayer.post_lnorm (applied iff has_post_ln == 1):
  const float* post_ln_s = nullptr;     // [C_a] FP32
  const float* post_ln_b = nullptr;     // [C_a] FP32
  // Optional broadcast conditioning period (0 => non-broadcast [num_tokens, C_cond];
  // >0 => s_cond is [cond_L, C_cond] broadcast across num_tokens / cond_L samples).
  uint64_t cond_L = 0ULL;
};

inline constexpr uint64_t kBgCondTransF32ChunkTokens = 4096ULL;

inline constexpr uint64_t pf_boltzgen_cond_trans_f32_scratch_bytes(
    uint64_t num_tokens, uint32_t C_a, uint32_t C_cond, uint32_t H) noexcept {
  if (num_tokens == 0ULL || C_a == 0u || H == 0u) return 0ULL;
  const uint32_t cc = (C_cond > 0u) ? C_cond : C_a;
  const uint64_t r = (num_tokens < kBgCondTransF32ChunkTokens) ? num_tokens : kBgCondTransF32ChunkTokens;
  const uint64_t ca_b = bg_align256(r * C_a * 4ULL);
  const uint64_t cc_b = bg_align256(r * cc * 4ULL);
  const uint64_t h_b = bg_align256(r * H * 4ULL);
  // 6*ca_b + cc_b + 4*h_b (a_hat, s_scale, s_bias, og_logits, down, res_stage; s_hat; u,g,v,b)
  return 6ULL * ca_b + cc_b + 4ULL * h_b;
}

inline constexpr uint64_t pf_boltzgen_cond_trans_scratch_bytes(
    uint64_t num_tokens, uint32_t C_a, uint32_t C_cond, uint32_t H) noexcept {
  if (num_tokens == 0ULL || C_a == 0u || H == 0u) return 0ULL;
  const uint32_t cc = (C_cond > 0u) ? C_cond : C_a;
  // Single-kernel SMEM-resident Tensor-Core path for C_a == C_cond == 128, H % 32 == 0: 0 B scratch!
  if (C_a == 128u && cc == 128u && ((H & 31u) == 0u)) return 0ULL;
  const uint64_t T = (num_tokens < kBgCondTransChunkTokens) ? num_tokens : kBgCondTransChunkTokens;
  const uint64_t ca_b = bg_align256(T * C_a * 2ULL);
  const uint64_t cc_b = bg_align256(T * cc * 2ULL);
  const uint64_t h_b = bg_align256(T * H * 2ULL);
  // a_hat (ca_b) + s_hat (cc_b) + sb_buf (2*ca_b) + ugv_buf (3*h_b) + b_act (h_b)
  return 3ULL * ca_b + cc_b + 4ULL * h_b;
}

// ============================================================================
// 6. Small-M (M <= 512) fused gated SwiGLU / double-gate Tensor-Core kernel
// ============================================================================

enum PfGatedSwigluMode : uint32_t {
  AFM_PF_SWIGLU_GATE_UP = 0u,      // [gate, up]: silu(w_0 @ x) * (w_1 @ x)
  AFM_PF_SWIGLU_UP_GATE = 1u,      // [up, gate]: (w_0 @ x) * silu(w_1 @ x)
  AFM_PF_SWIGLU_DOUBLE_GATE = 2u,  // [u, g, v]:  (silu(w_1 @ x) * (w_0 @ x)) * (w_2 @ x)
};

inline constexpr uint32_t kBgSmallMMaxTokens = 512u;
inline constexpr uint32_t kBgSmallMSmemSingleGate = 20480u;  // 2 * (32 + 2*64) * 32 * 2 B
inline constexpr uint32_t kBgSmallMSmemDoubleGate = 28672u;  // 2 * (32 + 3*64) * 32 * 2 B

inline constexpr bool pf_boltzgen_small_m_gated_swiglu_eligible(
    uint64_t M, uint32_t K, uint32_t H, uint32_t max_m = kBgSmallMMaxTokens) noexcept {
  return (M > 0ULL) && (M <= static_cast<uint64_t>(max_m)) &&
         (K >= 32u) && ((K & 31u) == 0u) &&
         (H >= 64u) && ((H & 63u) == 0u);
}

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

// Fused MiniTriangularUpdate (alias-safe z_out == z_in; NaN-safe on masked pairs).
int32_t pf_boltzgen_mini_trimul_fwd_launch(
    const PfBoltzGenMiniTriMulParams& p,
    const void* z_in,             // [B, L, L, C_z] BF16
    void* z_out,                  // [B, L, L, C_z] BF16 (may alias z_in)
    const uint8_t* seq_mask_u8,   // Optional [L] or [B, L] U8
    const uint8_t* pair_mask_2d,  // Optional [L, L] or [B, L, L] U8
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Fused s_to_z broadcast outer sum (alias-safe z_out == z_in).
int32_t pf_boltzgen_s_to_z_add_launch(
    const PfBoltzGenSToZParams& p,
    const void* s_in,             // [B, L, C_s] BF16
    const void* z_in,             // [B, L, L, C_z] BF16 (nullable when add_residual == 0)
    void* z_out,                  // [B, L, L, C_z] BF16 (may alias z_in)
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// In-place per-head FP32 LayerNorm on Q and K inside packed [num_tokens, 4*H*D] QKVG BF16.
int32_t pf_boltzgen_qk_norm_packed_qkvg_launch(
    const PfBoltzGenQkNormParams& p,
    void* qkvg_inplace,           // [num_tokens, 4*H*D] BF16
    cudaStream_t stream) noexcept;

// Full fused MiniformerLayer (has_single=1) or MiniformerNoSeqLayer (has_single=0).
// Alias-safe for s_out == s_in and z_out == z_in.
int32_t pf_boltzgen_miniformer_layer_fwd_launch(
    const PfBoltzGenMiniformerLayerParams& p,
    const void* s_in,             // [B, L, C_s] BF16 (nullable when has_single == 0)
    const void* z_in,             // [B, L, L, C_z] BF16
    void* s_out,                  // [B, L, C_s] BF16 (nullable when has_single == 0; may alias s_in)
    void* z_out,                  // [B, L, L, C_z] BF16 (may alias z_in)
    const uint8_t* seq_mask_u8,   // Optional [L] or [B, L] U8
    const uint8_t* pair_mask_2d,  // Optional [L, L] or [B, L, L] U8
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Multi-block MiniformerModule / MiniformerNoSeqModule stack dispatcher.
int32_t pf_boltzgen_miniformer_stack_fwd_launch(
    const PfBoltzGenMiniformerLayerParams* layers,  // Host array of length num_blocks
    uint32_t num_blocks,
    const void* s_in,
    const void* z_in,
    void* s_out,
    void* z_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Fused BoltzGen double-gated ConditionedTransitionBlock (+ optional residual + optional post_lnorm).
// res_in == nullptr: writes delta directly (standalone ConditionedTransitionBlock.forward).
// res_in == a_in:    writes a_in + delta (DiffusionTransformerLayer; alias-safe a_out == a_in).
// res_in != a_in:    writes res_in + delta (OutTokenFeatUpdate; alias-safe a_out == res_in).
int32_t pf_boltzgen_cond_trans_fwd_launch(
    const PfBoltzGenCondTransParams& p,
    const void* a_in,             // [num_tokens, C_a] BF16
    const void* s_cond,           // [num_tokens, C_cond] BF16 (RAW un-normalized!)
    const void* res_in,           // Optional [num_tokens, C_a] BF16 (nullable; may alias a_in/a_out)
    void* a_out,                  // [num_tokens, C_a] BF16 (may alias a_in and/or res_in)
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Small-M (M <= 512) fused SMEM-tiled 32x64x32 Tensor-Core gated SwiGLU / double-gate projection.
// Eliminates global [M, 2*H] / [M, 3*H] materialization; zero scratch; 100% capture-safe.
// Returns AFM_PF_ERR_UNSUPPORTED when shape/alignment does not qualify (caller falls back to cuBLAS).
int32_t pf_boltzgen_small_m_gated_swiglu_tc_launch(
    const void* x_in,             // [M, K] BF16 (16B aligned)
    const void* w_0,              // [H, K] BF16 (gate for GATE_UP; u for UP_GATE / DOUBLE_GATE)
    const void* w_1,              // [H, K] BF16 (up for GATE_UP; g for UP_GATE / DOUBLE_GATE)
    const void* w_2,              // [H, K] BF16 (v for DOUBLE_GATE; nullable otherwise)
    void* y_out,                  // [M, H] BF16 (16B aligned; must not alias x_in)
    uint64_t M,
    uint32_t K,
    uint32_t H,
    uint32_t mode,                // PfGatedSwigluMode
    cudaStream_t stream) noexcept;

// Exported wrapper for large-M fused down-projection + gated residual TC kernel.
// Returns AFM_PF_ERR_UNSUPPORTED when shape/wave/alignment selector declines.
int32_t pf_boltzgen_try_downproj_gated_res_tc_launch(
    const void* act,
    const void* w_down,
    const void* residual,
    const void* og_logits,
    const float* og_bias,
    void* out,
    uint64_t rows,
    uint32_t F,
    uint32_t C,
    uint32_t sm_count,
    cudaStream_t stream) noexcept;

// Strict FP32 double-gated ConditionedTransitionBlock (zero intermediate BF16 rounding; TF32 off).
int32_t pf_boltzgen_cond_trans_f32_fwd_launch(
    const PfBoltzGenCondTransParams& p,
    const void* a_in,             // [num_tokens, C_a] FP32
    const void* s_cond,           // [num_tokens or cond_L, C_cond] FP32
    const void* res_in,           // Optional [num_tokens, C_a] FP32
    void* a_out,                  // [num_tokens, C_a] FP32 (alias-safe)
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

#endif  // TC2_HAS_CUDA || __CUDACC__

}  // namespace ariax_formers::pf
