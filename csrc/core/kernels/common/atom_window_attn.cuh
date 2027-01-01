// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Fused 32x128 block-sparse AtomWindowAttention for AF3 Alg. 7/24, Boltz-2,
// Protenix-v2, ESMFold2, and Protein-Hunter:
//   - Query window N_q = 32, Key/Value window N_k = 128 (W = ceil(N_atoms / 32))
//   - Default centered window: k in [w*32 - 48, w*32 + 80), clamped or masked to [0, N_atoms)
//   - Optional explicit q_window_start[W] / k_window_start[W] index tables
//   - Shared atom_pair_bias[W, H, 32, 128] (BF16) loaded ONCE into SMEM (8 KiB)
//     and reused across B_tile diffusion samples (B in [1..64])
//   - 1-pass mma.sync.m16n8k16 + ping-pong cp.async + online FP32 softmax
//     (ex2.approx.ftz.f32) + fused sigmoid(G) gate with ZERO HBM score materialization
//   - Fused LN/RMSNorm(z_atom) @ W_b atom-pair bias precomputation kernel
//   - 100% capture-safe (CMDBUF=1): zero alloc/free/sync/getenv in exec paths
#pragma once

#include <cstdint>

#include "boltzgen_ops.cuh"
#include "pair_swiglu.cuh"

namespace ariax_formers::pf {

inline constexpr uint32_t kAtomWinQ = 32u;
inline constexpr uint32_t kAtomWinK = 128u;
inline constexpr uint32_t kAtomWinDefaultOffset = 48u;
inline constexpr uint32_t kAtomWinSmemBytesB4 = 32768u;  // 8 bias + 8 Q + 8 K + 8 V KiB
inline constexpr uint32_t kAtomWinSmemBytesB1 = 35328u;  // 8 bias + 2 Q + 8 K + 8 V + 8.5 merge KiB
// W5-DIFF: 4-window K/V sharing (75% overlap, 16->7 K/V tiles) + OSTR=136 STS.64 bank fix
// + packed 512 B/atom (128ch x 4 x 1B E4M3 Q,K,V,G) mode.
inline constexpr uint32_t kAtomWinShareCount = 4u;
inline constexpr uint32_t kAtomWinShareKTiles = 7u;        // 4 + (4 - 1) tiles of 32 = 224 atoms
inline constexpr uint32_t kAtomWinOStr = 136u;             // 128 + 8 pad: 1-way STS.64 (was 132 -> 2-way)
inline constexpr uint32_t kAtomWinPackedBytesPerAtom = 512u;  // 4 x 128 x 1B E4M3FN
inline constexpr uint32_t kAtomWinSmemBytes4Win = 41984u;  // 8 Bias + 8 Q + 4 K + 4 V + 17 O (OSTR=136)
inline constexpr uint32_t kAtomWinSmemBytesE4m3B4 = 32768u;
// W11: D=48 TC fast path (also used for zero-padded ProMera-2 D=36->48) & ESMFold2 +-64 SWA TC.
inline constexpr uint32_t kAtomWinD48 = 48u;
inline constexpr uint32_t kAtomWinSmemBytesD48B1 = 48640u;  // 8 bias + 3 Q + 12 K + 12 V + 12.5 merge KiB
inline constexpr uint32_t kAtomWinSmemBytesD48B4 = 45056u;  // 8 bias + 12 Q + 12 K + 12 V KiB
inline constexpr uint32_t kAtomSwaHalfWindow = 64u;
inline constexpr uint32_t kAtomSwaWinQ = 32u;
inline constexpr uint32_t kAtomSwaWinKTiles = 5u;           // 32 + 2*64 = 160 atoms = 5 x 32 tiles
inline constexpr uint32_t kAtomSwaSmemBytes32x160 = 31232u; // 2 Q + 10 K + 10 V + 8.5 merge KiB

inline constexpr uint64_t aw_align256_const(uint64_t n) noexcept {
  return (n + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
}

inline constexpr int32_t aw_compute_window_k_start(
    uint32_t w, uint32_t N_atoms, uint8_t clamp_k_window) noexcept {
  int32_t s = static_cast<int32_t>(w * kAtomWinQ) - static_cast<int32_t>(kAtomWinDefaultOffset);
  if (clamp_k_window) {
    const int32_t max_start =
        (N_atoms > kAtomWinK) ? static_cast<int32_t>(N_atoms - kAtomWinK) : 0;
    if (s < 0) s = 0;
    if (s > max_start) s = max_start;
  }
  return s;
}

// Dual-AdaLN KV modes for AF3-family 32x128 AtomTransformer (exact upstream parity):
//   - ATOM_KV_NONE     (0): Boltz-2 / BoltzGen / ProMera-2 — u = AdaLN_a(a, s); Q,K,V,G from u.
//   - ATOM_KV_CHAINED  (1): OpenDDE / Protenix — u = AdaLN_a(a, s); v = AdaLN_kv(u, s) (chained!).
//   - ATOM_KV_PARALLEL (2): OpenFold-3 — u = AdaLN_q(a, s); v = AdaLN_k(a, s) (parallel on raw a!).
enum PfAtomKvMode : uint32_t {
  ATOM_KV_NONE = 0u,
  ATOM_KV_CHAINED = 1u,
  ATOM_KV_PARALLEL = 2u,
};

// FFN transition modes for AtomTransformer:
//   - ATOM_FFN_SWIGLU      (0): Standard AF3 SwiGLU (silu(a) * b).
//   - ATOM_FFN_DOUBLE_GATE (1): Boltz-2 / BoltzGen 3-way double-gated ConditionedTransitionBlock.
//   - ATOM_FFN_SWIGLU_UG   (2): Swapped (u, g) SwiGLU (u * silu(g), e.g. ProMera-2).
enum PfAtomFfnMode : uint32_t {
  ATOM_FFN_SWIGLU = 0u,
  ATOM_FFN_DOUBLE_GATE = 1u,
  ATOM_FFN_SWIGLU_UG = 2u,
};

struct PfAtomBiasProjDesc {
  const float* ln_z_s = nullptr;    // [C_atompair] FP32 (nullable)
  const float* ln_z_b = nullptr;    // [C_atompair] FP32 (nullable)
  const void* z_proj_w = nullptr;   // [H_a, C_atompair] BF16 (PyTorch row-major)
  const float* z_proj_b = nullptr;  // [H_a] FP32 (nullable)
};

struct PfAtomTransformerBlockWeights {
  // Attention AdaLN #1 (query / self-attention):
  const float* attn_a_ln_s = nullptr;     // Optional [C_atom] FP32 (nullptr => weightless LN)
  const float* attn_s_ln_s = nullptr;     // [C_s_cond] FP32 (scale-only LN)
  const void* attn_g_w = nullptr;         // [C_atom, C_s_cond] BF16
  const float* attn_g_b = nullptr;        // [C_atom] FP32 (nullable)
  const void* attn_b_w = nullptr;         // [C_atom, C_s_cond] BF16 (bias-free)
  // Optional Attention AdaLN #2 (KV for ATOM_KV_CHAINED or ATOM_KV_PARALLEL):
  const float* attn_kv_a_ln_s = nullptr;  // Optional [C_atom] FP32 (nullptr => weightless LN)
  const float* attn_kv_s_ln_s = nullptr;  // [C_s_cond] FP32 (scale-only LN)
  const void* attn_kv_g_w = nullptr;      // [C_atom, C_s_cond] BF16
  const float* attn_kv_g_b = nullptr;     // [C_atom] FP32 (nullable)
  const void* attn_kv_b_w = nullptr;      // [C_atom, C_s_cond] BF16 (bias-free)
  // Attention projections (row-major BF16):
  //   Self-attn: w_qkvg [4*H_a*D_a, C_atom] (or separate w_qg + w_kv).
  //   Dual-AdaLN: w_qg [2*H_a*D_a, C_atom] ([Q; G]) + w_kv [2*H_a*D_a, C_atom] ([K; V])
  //               (or w_qkvg [4*H_a*D_a, C_atom] laid out as [Q; K; V; G]).
  const void* w_qkvg = nullptr;
  const void* w_qg = nullptr;
  const void* w_kv = nullptr;
  const float* q_b = nullptr;             // [H_a*D_a] FP32 (nullable)
  const float* g_b = nullptr;             // [H_a*D_a] FP32 (nullable)
  const void* o_w = nullptr;              // [C_atom, H_a*D_a] BF16
  const float* o_b = nullptr;             // [C_atom] FP32 (nullable)
  // Attention output gate (applied to RAW un-normalized s_cond!):
  const void* attn_og_w = nullptr;        // [C_atom, C_s_cond] BF16
  const float* attn_og_b = nullptr;       // [C_atom] FP32 (nullable)
  // Per-block atom pair bias projection (used iff precomputed bias == nullptr):
  PfAtomBiasProjDesc z_bias{};
  // FFN (ConditionedTransitionBlock — standard SwiGLU, swapped UG, or BoltzGen double-gate):
  const float* ffn_s_ln_s = nullptr;      // [C_s_cond] FP32 (scale-only LN)
  const void* ffn_g_w = nullptr;          // [C_atom, C_s_cond] BF16
  const float* ffn_g_b = nullptr;         // [C_atom] FP32 (nullable)
  const void* ffn_b_w = nullptr;          // [C_atom, C_s_cond] BF16
  const void* ffn_w_ugv = nullptr;        // Double-gate: [3*H_ffn, C_atom]; SwiGLU: [2*H_ffn, C_atom]
  const void* ffn_w_swish = nullptr;      // Split fallback: [2*H_ffn, C_atom] BF16
  const void* ffn_w_ab = nullptr;         // Double-gate split fallback: [H_ffn, C_atom] BF16
  const void* ffn_w_out = nullptr;        // [C_atom, H_ffn] BF16
  const void* ffn_og_w = nullptr;         // [C_atom, C_s_cond] BF16 (RAW s_cond!)
  const float* ffn_og_b = nullptr;        // [C_atom] FP32 (nullable)
  // Optional post-LayerNorm applied after FFN residual when has_post_ln != 0:
  const float* post_ln_s = nullptr;       // [C_atom] FP32 (nullable)
  const float* post_ln_b = nullptr;       // [C_atom] FP32 (nullable)
  // Optional per-head Q/K LayerNorm(D_a) weights when has_qk_norm != 0:
  const float* q_norm_s = nullptr;        // [D_a] FP32 (nullable)
  const float* q_norm_b = nullptr;        // [D_a] FP32 (nullable)
  const float* k_norm_s = nullptr;        // [D_a] FP32 (nullable)
  const float* k_norm_b = nullptr;        // [D_a] FP32 (nullable)
};

// Self-contained configuration for multi-block AF3-family 32x128 AtomWindowTransformer.
// Pure C++20 host-includable (for Track A afm_pf_atom_transformer_fwd integration).
struct PfAtomTransformerParams {
  uint32_t B_samples = 1u;                // Diffusion samples [1..AFM_PF_MAX_BATCH].
  uint32_t N_atoms = 0u;                  // Total atoms (arbitrary, non-multiple of 32 allowed).
  uint32_t W = 0u;                        // Window count; 0 => ceil(N_atoms / 32).
  uint32_t n_blocks = 3u;                 // Number of blocks (typically 3 enc / 3 dec).
  uint32_t C_atom = 128u;                 // Hidden dim (64 / 128 / 144 / 256 or arbitrary).
  uint32_t H_a = 4u;                      // Attention heads (default 4).
  uint32_t D_a = 32u;                     // Head dim (32 TC; 36->48 padded TC; 48 TC; <=64 scalar).
  uint32_t H_ffn = 0u;                    // FFN hidden dim (0 => 2 * C_atom).
  uint32_t C_s_cond = 128u;               // Conditioning width (arbitrary: 128/384/512/768; 0 => C_atom).
  uint32_t C_atompair = 16u;              // Atom-pair channels for on-the-fly bias precompute.
  uint32_t kv_mode = ATOM_KV_NONE;        // PfAtomKvMode (0=NONE, 1=CHAINED, 2=PARALLEL).
  uint32_t ffn_mode = ATOM_FFN_SWIGLU;    // PfAtomFfnMode (0=SWIGLU, 1=DOUBLE_GATE, 2=SWIGLU_UG).
  uint8_t norm_z_kind = AFM_PF_NORM_LN;
  uint8_t norm_z_scale = 1u;
  uint8_t norm_z_offset = 0u;
  uint8_t clamp_k_window = 0u;            // 0: centered [32w-48, 32w+80) masked; 1: clamped.
  uint8_t has_gate = 1u;
  uint8_t has_post_ln = 0u;
  uint8_t s_cond_broadcast_b = 0u;        // 1: s_cond is [N_atoms, C_s_cond] broadcast over B_samples.
  uint8_t share_4win = 0u;                // 0: auto (1-win fast default); 1: force 4-win; 2: 1-win.
  uint8_t use_e4m3_qkvg = 0u;
  uint8_t _pad[3] = {};
  float eps_a = 1e-5f;
  float eps_s = 1e-5f;
  float eps_post = 1e-5f;
  float eps_z = 1e-5f;
  float scale_override = 0.0f;            // 0.0f => 1/sqrt(D_a).
  float mask_bias = -1e9f;
  const PfAtomTransformerBlockWeights* blocks = nullptr;  // Host array [n_blocks].
  // Wave 12 extensions (defaults preserve 100% W11 compatibility):
  uint8_t has_qk_norm = 0u;               // 1: apply centered per-head Q/K LayerNorm(D_a) on QKVG.
  uint8_t zero_invalid_queries = 0u;      // 0: key-only mask parity (default); 1: legacy zero query rows.
  uint8_t _pad_w12[6] = {};
  uint64_t bias_block_stride = UINT64_MAX;// UINT64_MAX => auto W*H_a*32*128; 0 => shared [W,H_a,32,128].
  uint64_t mask_batch_stride = 0ULL;      // 0 => shared [N_atoms]; N_atoms => per-sample [B, N_atoms].
  float eps_qk = 1e-5f;
};

inline constexpr uint64_t pf_atom_transformer_scratch_bytes(
    const PfAtomTransformerParams& p, bool has_precomputed_bias = true) noexcept {
  if (p.B_samples == 0u || p.N_atoms == 0u || p.n_blocks == 0u ||
      p.C_atom == 0u || p.H_a == 0u || p.D_a == 0u) {
    return 0ULL;
  }
  const uint32_t W = (p.W > 0u) ? p.W : ((p.N_atoms + kAtomWinQ - 1u) / kAtomWinQ);
  const uint64_t BN = static_cast<uint64_t>(p.B_samples) * p.N_atoms;
  const uint32_t C_a = p.C_atom;
  const uint32_t C_s = (p.C_s_cond > 0u) ? p.C_s_cond : C_a;
  const uint32_t H_f = (p.H_ffn > 0u) ? p.H_ffn : (2u * C_a);
  const uint32_t HD = p.H_a * p.D_a;
  const bool pad_d48 = (p.D_a > 32u && p.D_a < 48u);
  const uint32_t HD_pad = pad_d48 ? (p.H_a * kAtomWinD48) : HD;
  const uint64_t s_rows = p.s_cond_broadcast_b ? static_cast<uint64_t>(p.N_atoms) : BN;

  const uint64_t bias_b = has_precomputed_bias
                              ? 0ULL
                              : aw_align256_const(static_cast<uint64_t>(p.n_blocks) * W * p.H_a *
                                                  kAtomWinQ * kAtomWinK * 2ULL);
  const uint64_t ping_b = (p.n_blocks > 1u) ? aw_align256_const(BN * C_a * 2ULL) : 0ULL;
  const uint64_t u_b = aw_align256_const(BN * C_a * 2ULL);
  const uint64_t v_b = (p.kv_mode != ATOM_KV_NONE) ? aw_align256_const(BN * C_a * 2ULL) : 0ULL;
  const uint64_t s_hat_b = aw_align256_const(s_rows * C_s * 2ULL);
  const uint64_t sb_b = aw_align256_const(s_rows * 2ULL * C_a * 2ULL);

  const uint64_t attn_ws =
      v_b +
      aw_align256_const(BN * 4ULL * HD * 2ULL) +
      (p.use_e4m3_qkvg
           ? (aw_align256_const(BN * 4ULL * HD) +
              aw_align256_const(static_cast<uint64_t>(4u * p.H_a) * 4ULL))
           : 0ULL) +
      aw_align256_const(BN * HD * 2ULL) +
      (pad_d48 ? (aw_align256_const(BN * 4ULL * HD_pad * 2ULL) +
                  aw_align256_const(BN * HD_pad * 2ULL))
               : 0ULL);

  const uint64_t ffn_ws =
      (p.ffn_mode == ATOM_FFN_DOUBLE_GATE)
          ? ((p.s_cond_broadcast_b && p.B_samples > 1u && C_a == 128u && C_s == 128u && ((H_f & 31u) == 0u))
                 ? (3ULL * aw_align256_const(((BN < kBgCondTransChunkTokens) ? BN : kBgCondTransChunkTokens) * C_a * 2ULL) +
                    aw_align256_const(((BN < kBgCondTransChunkTokens) ? BN : kBgCondTransChunkTokens) * C_s * 2ULL) +
                    4ULL * aw_align256_const(((BN < kBgCondTransChunkTokens) ? BN : kBgCondTransChunkTokens) * H_f * 2ULL))
                 : pf_boltzgen_cond_trans_scratch_bytes(BN, C_a, C_s, H_f))
          : (aw_align256_const(BN * 2ULL * H_f * 2ULL) + aw_align256_const(BN * H_f * 2ULL));
  const uint64_t phase_ws = (attn_ws > ffn_ws) ? attn_ws : ffn_ws;
  return bias_b + ping_b + u_b + s_hat_b + sb_b + phase_ws;
}

// ---------------------------------------------------------------------------
// W11: Biohub ESMFold2 +-64 Sliding-Window + 3D-RoPE Atom Transformer
// ---------------------------------------------------------------------------
struct PfAtomSwaBlockWeights {
  // Attention projections (row-major BF16):
  //   ESMFold2 has no per-head attention gate (w_qkv [3*H_a*D_a, C_atom]).
  //   When has_gate != 0, w_qkvg [4*H_a*D_a, C_atom] is used instead.
  const void* w_qkv = nullptr;            // [3*H_a*D_a, C_atom] BF16 (or [4*H_a*D_a, C_atom] if gated)
  const float* q_b = nullptr;             // [H_a*D_a] FP32 (nullable)
  const float* k_b = nullptr;             // [H_a*D_a] FP32 (nullable)
  const float* v_b = nullptr;             // [H_a*D_a] FP32 (nullable)
  const float* g_b = nullptr;             // [H_a*D_a] FP32 (nullable, used iff has_gate != 0)
  const void* o_w = nullptr;              // [C_atom, H_a*D_a] BF16
  const float* o_b = nullptr;             // [C_atom] FP32 (nullable)
  // SwiGLU MLP projections (row-major BF16):
  const void* ffn_w_gate_up = nullptr;    // [2*H_ffn, C_atom] BF16 ([gate; up] or [up; gate] per ffn_mode)
  const void* ffn_w_down = nullptr;       // [C_atom, H_ffn] BF16
  const float* ffn_down_b = nullptr;      // [C_atom] FP32 (nullable)
  // Cached step-invariant 6-way DiT adaLN-Zero modulation:
  //   [B_mod, N_atoms, 6*C_atom] BF16: (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
  //   where B_mod == 1 if mod_broadcast_b != 0 else B_samples.
  const void* mod_6way = nullptr;
  // Wave 12 optional learned QK-RMSNorm weights & raw modulation linear [6*C_atom, C_cond]:
  const float* q_norm_s = nullptr;        // [D_a] FP32 (nullable => weightless RMSNorm)
  const float* k_norm_s = nullptr;        // [D_a] FP32 (nullable => weightless RMSNorm)
  const void* mod_w = nullptr;            // [6*C_atom, C_cond] BF16 (when mod_is_precomputed == 0)
  const float* mod_b = nullptr;           // [6*C_atom] FP32 (nullable)
};

struct PfAtomSwaParams {
  uint32_t B_samples = 1u;
  uint32_t N_atoms = 0u;
  uint32_t n_blocks = 3u;
  uint32_t C_atom = 128u;
  uint32_t H_a = 4u;
  uint32_t D_a = 32u;
  uint32_t H_ffn = 0u;                    // 0 => 2 * C_atom
  uint32_t half_window = kAtomSwaHalfWindow;  // Inclusive radius: j in [i-half_window, i+half_window].
  uint32_t ffn_mode = ATOM_FFN_SWIGLU;    // ATOM_FFN_SWIGLU (gate,up) or ATOM_FFN_SWIGLU_UG (up,gate).
  uint8_t mod_broadcast_b = 1u;           // 1: mod_6way is [N_atoms, 6*C_atom] shared across B_samples.
  uint8_t rope_broadcast_b = 1u;          // 1: rope_cos/sin are [N_atoms, rope_width] shared across B_samples.
  uint8_t rope_is_bf16 = 0u;              // 0: FP32 rope_cos/sin; 1: BF16 rope_cos/sin.
  uint8_t rope_interleaved = 0u;          // 0: rotate-half (d, d+D/2); 1: adjacent pairs (2d, 2d+1).
  uint8_t has_gate = 0u;                  // 0: standard ESMFold2 QKV; 1: QKVG with sigmoid(G).
  uint8_t mod_is_precomputed = 1u;        // 1: mod_6way precomputed; 0: compute from c_cond @ mod_w^T + mod_b.
  uint8_t mod_silu = 0u;                  // 1: apply SiLU(c_cond) before mod GEMM when mod_is_precomputed==0.
  uint8_t qk_norm = 1u;                   // 1: apply QK-RMSNorm (with optional q_norm_s/k_norm_s).
  float eps = 1e-6f;                      // Weightless RMSNorm epsilon.
  float eps_qk = 1e-6f;                   // QK-RMSNorm epsilon.
  float scale_override = 0.0f;            // 0.0f => 1/sqrt(D_a).
  const PfAtomSwaBlockWeights* blocks = nullptr;
  // Wave 12 extensions (defaults preserve W11 compatibility):
  uint32_t C_cond = 0u;                   // 0 => C_atom.
  uint32_t rope_width = 0u;               // 0 => auto (D_a/2 for half/interleaved, D_a for full).
  uint64_t mask_batch_stride = 0ULL;      // 0 => shared [N_atoms]; N_atoms => per-sample [B, N_atoms].
  uint8_t rope_layout = 0u;               // 0=half_D_rot_half, 1=full_D_rot_half, 2=interleaved.
  uint8_t zero_invalid_queries = 0u;      // 0: key-only mask parity (default); 1: legacy zero query rows.
  uint8_t mod_w_contiguous = 0u;          // 1: blocks[0].mod_w packs [n_blocks*6*C_atom, C_cond] -> 1 GEMM!
  uint8_t zero_invalid_attn_only = 0u;    // 1: zero attn_out & o_proj delta on invalid rows; keep residual + FFN.
  uint8_t _pad_swa_w12[4] = {};
};

inline constexpr uint64_t pf_atom_swa_scratch_bytes(const PfAtomSwaParams& p) noexcept {
  if (p.B_samples == 0u || p.N_atoms == 0u || p.n_blocks == 0u ||
      p.C_atom == 0u || p.H_a == 0u || p.D_a == 0u) {
    return 0ULL;
  }
  const uint64_t BN = static_cast<uint64_t>(p.B_samples) * p.N_atoms;
  const uint64_t U = p.mod_broadcast_b ? static_cast<uint64_t>(p.N_atoms) : BN;
  const uint32_t C_s = (p.C_cond > 0u) ? p.C_cond : p.C_atom;
  const uint32_t HD = p.H_a * p.D_a;
  const uint32_t H_f = (p.H_ffn > 0u) ? p.H_ffn : (2u * p.C_atom);
  const uint32_t qkv_mult = p.has_gate ? 4u : 3u;
  const uint64_t ping_b = (p.n_blocks > 1u) ? aw_align256_const(BN * p.C_atom * 2ULL) : 0ULL;
  const uint64_t u_b = aw_align256_const(BN * p.C_atom * 2ULL);
  const uint64_t raw_mod_b =
      p.mod_is_precomputed
          ? 0ULL
          : (aw_align256_const((p.mod_w_contiguous ? static_cast<uint64_t>(p.n_blocks) : 1ULL) *
                               U * 6ULL * p.C_atom * 2ULL) +
             (p.mod_silu ? aw_align256_const(U * C_s * 2ULL) : 0ULL));
  const uint64_t attn_ws = aw_align256_const(BN * static_cast<uint64_t>(qkv_mult) * HD * 2ULL) +
                           aw_align256_const(BN * HD * 2ULL);
  const uint64_t ffn_ws = aw_align256_const(BN * 2ULL * H_f * 2ULL) +
                          aw_align256_const(BN * H_f * 2ULL);
  return ping_b + u_b + raw_mod_b + ((attn_ws > ffn_ws) ? attn_ws : ffn_ws);
}

// ---------------------------------------------------------------------------
// W11: Deterministic Atomic-Free CSR Atom <-> Token Scatter/Gather params
// ---------------------------------------------------------------------------
struct PfAtomPoolParams {
  uint32_t B_samples = 1u;
  uint32_t L_tokens = 0u;
  uint32_t N_atoms = 0u;
  uint32_t C = 0u;
  uint8_t apply_relu = 0u;     // 1: apply ReLU(atom_in) before pooling (Boltz-2 / PH / ESMFold2).
  uint8_t _pad[3] = {};
  float denom_eps = 0.0f;      // Added to valid atom count when inv_count == nullptr (e.g. 1e-6f for PH).
};

struct PfTokenBroadcastParams {
  uint32_t B_samples = 1u;
  uint32_t L_tokens = 0u;
  uint32_t N_atoms = 0u;
  uint32_t C = 0u;
};

struct PfAtomWindowAttnParams {
  uint32_t B = 1;               // Diffusion samples [1..64].
  uint32_t N_atoms = 0;         // Total atom count (arbitrary, non-multiple of 32 allowed).
  uint32_t W = 0;               // Window count; 0 => ceil(N_atoms / 32).
  uint32_t H = 4;               // Attention heads (optimized for 4, 8; any H >= 1 supported).
  uint32_t D = 32;              // Head dim (32 = TC fast path; <= 64 scalar fallback).
  uint32_t C_atompair = 0;      // Atom-pair channels for fused pair-bias projection.
  uint32_t C_atom = 0;          // Atom hidden dim for optional QKVG / O GEMMs (0 => pre-projected).
  uint8_t norm_z_kind = AFM_PF_NORM_LN;
  uint8_t norm_z_scale = 1;
  uint8_t norm_z_offset = 0;
  uint8_t clamp_k_window = 0;   // 0: centered [w*32-48, w*32+80) masked; 1: clamped into [0, N_atoms).
  uint8_t has_gate = 1;         // 1: apply fused sigmoid(G) gate when G != nullptr.
  uint8_t packed_qkvg = 0;      // 1: q_in is [B, N_atoms, 4*H*D] packed QKVG; 0: separate Q,K,V,G.
  uint8_t _pad[2] = {};
  float eps_z = 1e-5f;
  float scale_override = 0.0f;  // 0.0f => exact 1/sqrt(D).
  float mask_bias = -1e9f;
  const float* ln_z_s = nullptr;    // [C_atompair] FP32 (nullable).
  const float* ln_z_b = nullptr;    // [C_atompair] FP32 (nullable).
  const void* z_proj_w = nullptr;   // [H, C_atompair] BF16 (PyTorch row-major).
  const float* z_proj_b = nullptr;  // [H] FP32 (nullable).
  const void* w_qkvg = nullptr;     // [4*H*D, C_atom] BF16 (optional full projection path).
  const float* q_b = nullptr;       // [H*D] FP32 (optional).
  const float* g_b = nullptr;       // [H*D] FP32 (optional).
  const void* o_w = nullptr;        // [C_atom, H*D] BF16 (optional).
  const float* o_b = nullptr;       // [C_atom] FP32 (optional).
};

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

// Fused atom-pair bias projection:
//   bias[W, H, 32, 128] = Norm(z_atom[W, 32, 128, C_atompair]) @ W_b[H, C_atompair]^T (+ z_proj_b)
// Zero scratch required; precompute ONCE before denoising step 0.
int32_t pf_atom_window_pair_bias_proj_launch(
    const PfAtomWindowAttnParams& p,
    const void* z_atom,           // [W, 32, 128, C_atompair] BF16
    void* atom_pair_bias_out,     // [W, H, 32, 128] BF16
    cudaStream_t stream) noexcept;

// Core 1-pass 32x128 block-sparse AtomWindowAttention over pre-projected Q, K, V, (optional G).
// When p.packed_qkvg == 1, q_in points to [B, N_atoms, 4*H*D] and k_in/v_in/g_in are ignored.
// When p.packed_qkvg == 0, q_in/k_in/v_in/(optional g_in) are each [B, N_atoms, H*D] BF16.
// Zero scratch required; zero cuBLAS handle required.
int32_t pf_atom_window_attn_core_launch(
    const PfAtomWindowAttnParams& p,
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* g_in,
    const void* atom_pair_bias,     // [W, H, 32, 128] BF16
    const int32_t* q_window_start,  // optional [W] I32 (nullable => w*32)
    const int32_t* k_window_start,  // optional [W] I32 (nullable => centered/clamped w*32-48)
    const uint8_t* atom_mask_u8,    // optional [N_atoms] U8 (nullable)
    void* out,                      // [B, N_atoms, H*D] BF16
    float* lse_out,                 // optional [B, H, N_atoms] FP32
    cudaStream_t stream) noexcept;

// Full launcher reusing PfScopedCublas for QKVG and O projections (when p.C_atom > 0).
// If atom_pair_bias_in == nullptr and z_atom_in != nullptr, fuses pair-bias projection
// into scratch before attention; when atom_pair_bias_in != nullptr, reads it directly.
int32_t pf_atom_window_attn_fwd_launch(
    const PfAtomWindowAttnParams& p,
    const void* a_in,               // [B, N_atoms, C_atom] BF16
    const void* z_atom_in,          // [W, 32, 128, C_atompair] BF16 (nullable if bias provided)
    const void* atom_pair_bias_in,  // [W, H, 32, 128] BF16 (nullable if z_atom_in provided)
    const int32_t* q_window_start,  // optional [W] I32
    const int32_t* k_window_start,  // optional [W] I32
    const uint8_t* atom_mask_u8,    // optional [N_atoms] U8
    void* a_out,                    // [B, N_atoms, C_atom] BF16
    void* save_bias_out,            // optional [W, H, 32, 128] BF16
    float* save_lse_out,            // optional [B, H, N_atoms] FP32
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// ---------------------------------------------------------------------------
// W5-DIFF V2 Entrypoints: Packed 512 B/atom E4M3 (Q,K,V,G) +
//                         4-window K/V sharing (75% overlap) + OSTR=136
// ---------------------------------------------------------------------------

// Pack BF16 Q, K, V, (optional G) into 512 B/atom (when H*D=128) OCP E4M3FN uint8
// buffer [B, N_atoms, 4*H*D] + FP32 scales[4*H] (layout: [Q_h, K_h, V_h, G_h],
// each entry = amax / 448.0f). If per_tensor != 0, computes one scale per projection
// and broadcasts across all H entries in scales_out[4*H].
int32_t pf_atom_window_pack_qkvg_e4m3_launch(
    const PfAtomWindowAttnParams& p,
    const void* q_in,               // packed [B, N_atoms, 4*H*D] or separate [B, N_atoms, H*D] BF16
    const void* k_in,               // nullable when p.packed_qkvg == 1
    const void* v_in,               // nullable when p.packed_qkvg == 1
    const void* g_in,               // nullable when p.packed_qkvg == 1 or !p.has_gate
    uint8_t* qkvg_e4m3_out,         // [B, N_atoms, 4*H*D] uint8_t (512 B/atom for H*D=128)
    float* scales_4h_out,           // [4*H] FP32 (Q, K, V, G scales)
    uint8_t per_tensor,             // 0: per-head scale; 1: per-tensor scale broadcast to [4*H]
    cudaStream_t stream) noexcept;

// V2 32x128 AtomWindowAttention supporting:
//   - qkvg_is_e4m3 == 1: reads packed 512 B/atom E4M3 Q,K,V,G + scales_4h[4*H]
//     (exact E4M3->BF16 register decode; full 16-bit MMA + FP32 softmax + FP32 sigmoid gate!)
//   - share_4win == 1 (or auto when default centered windows): shares K,V tiles across
//     4 adjacent 32x128 windows (16->7 K/V tile loads = 2.29x reduction!), staging output
//     through OSTR=136 (1-way STS.64, eliminating 2-way conflict at OSTR=132).
// Zero scratch, zero allocations, 100% capture-safe (CMDBUF=1).
int32_t pf_atom_window_attn_core_v2_launch(
    const PfAtomWindowAttnParams& p,
    const void* q_in,               // BF16 or packed uint8_t E4M3 [B, N_atoms, 4*H*D]
    const void* k_in,               // nullable when packed_qkvg == 1 or qkvg_is_e4m3 == 1
    const void* v_in,               // nullable when packed_qkvg == 1 or qkvg_is_e4m3 == 1
    const void* g_in,               // nullable when packed_qkvg == 1 or !has_gate
    const float* scales_4h,         // [4*H] FP32 (required when qkvg_is_e4m3 == 1)
    uint8_t qkvg_is_e4m3,           // 0: BF16 path; 1: packed E4M3 512 B/atom path
    uint8_t share_4win,             // 0: auto; 1: force 4-window K/V share; 2: single-window
    const void* atom_pair_bias,     // [W, H, 32, 128] BF16
    const int32_t* q_window_start,  // optional [W] I32
    const int32_t* k_window_start,  // optional [W] I32
    const uint8_t* atom_mask_u8,    // optional [N_atoms] U8
    void* out,                      // [B, N_atoms, H*D] BF16
    float* lse_out,                 // optional [B, H, N_atoms] FP32
    cudaStream_t stream) noexcept;

// Full V2 launcher supporting COMP_HBM_STORAGE packed 512 B/atom E4M3 Q,K,V,G
// and 4-window K/V sharing + OSTR=136.
int32_t pf_atom_window_attn_fwd_v2_launch(
    const PfAtomWindowAttnParams& p,
    uint8_t use_e4m3_qkvg,          // 1: pack QKVG -> E4M3 + run core_v2 E4M3 path
    uint8_t share_4win,             // 0: auto; 1: force 4-window K/V share; 2: single-window
    const void* a_in,
    const void* z_atom_in,
    const void* atom_pair_bias_in,
    const int32_t* q_window_start,
    const int32_t* k_window_start,
    const uint8_t* atom_mask_u8,
    void* a_out,
    void* save_bias_out,
    float* save_lse_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// ---------------------------------------------------------------------------
// W11 Entrypoints: Precomputed Multi-Block Biases, Fused AF3 Atom Transformer,
//                  ESMFold2 +-64 SWA + 3D-RoPE Atom Transformer, & Deterministic
//                  Atomic-Free CSR Atom <-> Token Pool / Broadcast
// ---------------------------------------------------------------------------

// Precompute [n_blocks, W, H_a, 32, 128] BF16 atom pair biases from raw
// z_atom [W, 32, 128, C_atompair] BF16 ONCE before denoising step 0
// (reads z_atom once across all blocks for C_atompair <= 128; 16->4 HBM cut!).
int32_t pf_atom_precompute_window_biases_launch(
    uint32_t W,
    uint32_t H_a,
    uint32_t C_atompair,
    uint32_t n_blocks,
    uint8_t norm_z_kind,
    uint8_t norm_z_scale,
    uint8_t norm_z_offset,
    float eps_z,
    const PfAtomBiasProjDesc* block_descs,  // Host array [n_blocks]
    const void* z_atom,                     // [W, 32, 128, C_atompair] BF16
    void* biases_out,                       // [n_blocks, W, H_a, 32, 128] BF16
    cudaStream_t stream) noexcept;

// Fused multi-block 32x128 AF3-family Atom Window Transformer (3x enc / 3x dec):
//   - Supports ATOM_KV_NONE (0), ATOM_KV_CHAINED (1), and ATOM_KV_PARALLEL (2).
//   - Supports ATOM_FFN_SWIGLU (0), ATOM_FFN_DOUBLE_GATE (1), ATOM_FFN_SWIGLU_UG (2).
//   - Supports hoisted [n_blocks, W, H_a, 32, 128] BF16 bias OR on-the-fly z_atom precompute.
//   - Supports D=32 TC, D=36->48 padded TC (ProMera-2), D=48 TC, and arbitrary D<=64 scalar.
//   - Alias-safe a_out == a_in, NaN-safe for non-multiple-of-32 N_atoms & atom_mask_u8,
//     zero cudaMalloc, 100% CUDA-Graph capture safe.
int32_t pf_atom_window_transformer_fwd_launch(
    const PfAtomTransformerParams& p,
    const void* a_in,                       // [B_samples, N_atoms, C_atom] BF16
    const void* s_cond,                     // [B_samples or 1, N_atoms, C_s_cond] BF16 (RAW!)
    const void* z_atom_in,                  // Nullable if atom_pair_biases_in != nullptr
    const void* atom_pair_biases_in,        // Optional [n_blocks, W, H_a, 32, 128] BF16
    const int32_t* q_window_start,          // Optional [W] I32
    const int32_t* k_window_start,          // Optional [W] I32
    const uint8_t* atom_mask_u8,            // Optional [N_atoms] U8
    void* a_out,                            // [B_samples, N_atoms, C_atom] BF16 (may alias a_in)
    void* save_biases_out,                  // Optional [n_blocks, W, H_a, 32, 128] BF16
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Fused Biohub ESMFold2 +-64 Sliding-Window + 3D-RoPE Atom Transformer:
//   - Weightless RMSNorm + cached 6-way DiT adaLN-Zero modulation (step-invariant!).
//   - Weightless QK-RMSNorm + cached 3D RoPE (rotate-half or interleaved; FP32 or BF16).
//   - +-64 inclusive bidirectional SWA (SMEM-tiled 32x160 TC kernel for D==32, half_window==64).
//   - SwiGLU MLP + raw gated residual; zero pair bias; zero cudaMalloc; capture-safe.
int32_t pf_atom_swa_transformer_fwd_launch(
    const PfAtomSwaParams& p,
    const void* a_in,                       // [B_samples, N_atoms, C_atom] BF16
    const void* rope_cos,                   // [B_samples or 1, N_atoms, rope_width] FP32 or BF16
    const void* rope_sin,                   // [B_samples or 1, N_atoms, rope_width] FP32 or BF16
    const uint8_t* atom_mask_u8,            // Optional [N_atoms] or [B_samples, N_atoms] U8
    void* a_out,                            // [B_samples, N_atoms, C_atom] BF16 (may alias a_in)
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream,
    const void* c_cond = nullptr) noexcept;

// Deterministic atomic-free CSR atom -> token mean-pooling (optional fused ReLU + skip add).
// Bit-exact across runs, zero atomicAdd, empty-token & NaN-mask safe, capture-safe.
int32_t pf_atom_to_token_pool_fwd(
    const PfAtomPoolParams& p,
    const void* atom_in,                    // [B_samples, N_atoms, C] BF16
    const void* skip_in,                    // Optional [B_samples, L_tokens, C] BF16 (may alias out)
    const int32_t* token_atom_offsets,      // [L_tokens + 1] I32 CSR offsets
    const int32_t* token_atom_indices,      // [N_atoms] I32 atom indices
    const uint8_t* atom_mask_u8,            // Optional [N_atoms] U8
    const float* inv_count,                 // Optional [L_tokens] FP32 override
    void* token_out,                        // [B_samples, L_tokens, C] BF16
    cudaStream_t stream) noexcept;

// Deterministic atomic-free reverse token -> atom gather-add.
// atom_out[b, a, c] = (mask[a] ? ((skip_in ? skip_in[b, a, c] : 0) + token_in[b, atom_to_token[a], c]) : 0).
int32_t pf_token_to_atom_broadcast_fwd(
    const PfTokenBroadcastParams& p,
    const void* token_in,                   // [B_samples, L_tokens, C] BF16
    const void* skip_in,                    // Optional [B_samples, N_atoms, C] BF16 (may alias out)
    const int32_t* atom_to_token,           // [N_atoms] I32 token index (<0 or >=L => zero token)
    const uint8_t* atom_mask_u8,            // Optional [N_atoms] U8
    void* atom_out,                         // [B_samples, N_atoms, C] BF16
    cudaStream_t stream) noexcept;

#endif  // TC2_HAS_CUDA || __CUDACC__

}  // namespace ariax_formers::pf
