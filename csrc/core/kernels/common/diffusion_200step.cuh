// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Whole-Denoiser 200-Step Persistent Multi-Sample (B=1..64) Diffusion Primitives:
//   1. pf_diff_precompute_all_biases_launch:
//      Fuses LN/RMSNorm/Identity(z[L, L, C_z]) @ W_z[H_s, C_z]^T -> all_pair_bias[num_blocks, H_s, L, L]
//      ONCE before denoising step 0 (zero chunked scratch, 0 pair-bias FLOPs across all 200 steps).
//   2. pf_diff_multisample_apb_attn_launch:
//      Shared-bias Tensor-Core (mma.sync.m16n8k16) multi-sample attention kernel specialized
//      for DiffusionTransformer (D_s=48 padded 48->64 in SMEM with exact 1/sqrt(48) scaling,
//      plus D_s in {24, 32, 64}). Double-buffered cp.async K/V and pair_bias[BQ=32, BK=32],
//      ex2.approx.ftz.f32 online softmax, fused sigmoid(G) gate, static SMEM <= 44 KiB.
//   3. pf_diff_edm_step_update_launch (+ pf_diff_step_idx_advance_launch):
//      In-device AF3/Boltz-2 EDM stochastic noise injection + Euler step update in FP32
//      with deterministic Threefry-2x32 Box-Muller Gaussian noise and device-side schedule
//      + step_idx counter — ZERO host syncs (no sigma.item()) across all 200 steps!
//
// Invariants:
//   - 100% capture-safe (CMDBUF=1): zero cudaMalloc/cudaFree/sync/getenv in exec paths
//   - Multi-arch clean (sm_80/86/89/90a/120a)
#pragma once

#include <cstdint>

#include "pair_swiglu.cuh"

namespace ariax_formers::pf {

inline constexpr uint32_t kDiffBq = 32u;
inline constexpr uint32_t kDiffBk = 32u;
inline constexpr uint32_t kDiffBTile = 4u;
inline constexpr uint32_t kDiffSmemBytesD32 = 45056u;  // 44 KiB: 4 bias + 8 Q + 16 Kx2 + 16 Vx2
inline constexpr uint32_t kDiffSmemBytesD64 = 45056u;  // 44 KiB: 4 bias + 8 Q + 16 Kx2 + 16 Vx2
// W5-DIFF native D=48 (3x16 MMA, BK=48, zero 48->64 padding) SMEM budgets (all <= 49,152 B).
inline constexpr uint32_t kDiffD48Bq = 16u;
inline constexpr uint32_t kDiffD48Bk = 48u;
inline constexpr uint32_t kDiffD48SmemBytesB5Bf16 = 49152u;  // 23,040 K + 23,040 V + 3,072 Bias x2
inline constexpr uint32_t kDiffD48SmemBytesB5E4m3 = 47616u;  // 23,040 K + 23,040 V + 1,536 Bias x2
inline constexpr uint32_t kDiffD48SmemBytes8wBf16 = 43008u;  // 18,432 K + 18,432 V + 6,144 Bias x2
inline constexpr uint32_t kDiffD48SmemBytes8wE4m3 = 39936u;  // 18,432 K + 18,432 V + 3,072 Bias x2
// W6-DIFF-FUSION: B=1 (BQ=32, BK=48, 2 warps, 100% active) & B=5 (BQ=32, BK=32, 10 warps, 2x less K/V).
inline constexpr uint32_t kDiffD48SmemBytesB1Bf16 = 24576u;      // 9,216 Kx2 + 9,216 Vx2 + 6,144 Bias x2
inline constexpr uint32_t kDiffD48SmemBytesB1E4m3 = 21504u;      // 9,216 Kx2 + 9,216 Vx2 + 3,072 Bias x2
inline constexpr uint32_t kDiffD48SmemBytesBq32B5Bf16 = 34816u;  // 15,360 K + 15,360 V + 4,096 Bias x2
inline constexpr uint32_t kDiffD48SmemBytesBq32B5E4m3 = 32768u;  // 15,360 K + 15,360 V + 2,048 Bias x2
// W7-E: 2-stage cp.async double-buffered BQ=32, BK=32, D=48, B=5, 10 warps for long-L (L > 512).
// Dynamic SMEM (<= 64 KiB; 1 CTA/SM sm_86/89/120a, 2 CTAs/SM sm_80, 3 CTAs/SM sm_90a),
// 1 __syncthreads() per BK=32 tile, 2x fewer K/V HBM reads vs BQ=16.
inline constexpr uint32_t kDiffD48Bq32B5DbMinL = 513u;
inline constexpr uint32_t kDiffD48SmemBytesBq32B5DbBf16 = 65536u;  // 30,720 Kx2 + 30,720 Vx2 + 4,096 Bias x2
inline constexpr uint32_t kDiffD48SmemBytesBq32B5DbE4m3 = 63488u;  // 30,720 Kx2 + 30,720 Vx2 + 2,048 Bias x2
// W9-C: BQ=64, BK=32, D=48 sample-split (B_CHUNK=3 => 3+2 for B=5, 12 warps = 384 thr,
// static SMEM <= 44 KiB => 2 CTAs/SM = 24 warps/SM, 2x less K/V traffic vs BQ=32) plus
// opt-in BQ=64, BK=32, B=5, 10-warp (64/68 KiB dyn SMEM, 1x bias read, 2x Q/warp).
inline constexpr uint32_t kDiffD48Bq64B3DbMinL = 512u;
inline constexpr uint32_t kDiffD48SmemBytesBq64B3DbBf16 = 45056u;  // 8,192 Biasx2 + 18,432 Kx2 + 18,432 Vx2
inline constexpr uint32_t kDiffD48SmemBytesBq64B3DbE4m3 = 40960u;  // 4,096 Biasx2 + 18,432 Kx2 + 18,432 Vx2
inline constexpr uint32_t kDiffD48SmemBytesBq64B5DbBf16 = 69632u;  // 8,192 Biasx2 + 30,720 Kx2 + 30,720 Vx2
inline constexpr uint32_t kDiffD48SmemBytesBq64B5DbE4m3 = 65536u;  // 4,096 Biasx2 + 30,720 Kx2 + 30,720 Vx2
// W10-E: BQ=64, BK=64, D=48, B=5, 10-warp (sK[2] + sV[1] + sBiasHalf[2] <= 98 KiB <= 99 KiB,
// halves K-tiles 44 -> 22 & softmax rescaling, fully overlapped V+BiasHalf[1] behind qi=0 QK+softmax
// and K[nxt]+BiasHalf[0] behind qi=0 PV + qi=1 QK+softmax+PV).
inline constexpr uint32_t kDiffD48SmemBytesBq64Bk64B5Bf16 = 100352u;  // 8,192 BiasHalfx2 + 61,440 Kx2 + 30,720 Vx1
inline constexpr uint32_t kDiffD48SmemBytesBq64Bk64B5E4m3 = 96256u;   // 4,096 BiasHalfx2 + 61,440 Kx2 + 30,720 Vx1
inline constexpr uint32_t kDiffSmallCardSmThreshold = 114u;  // #318: 8-warp variant below 114 SMs.

inline constexpr uint32_t pf_diff_d48_bq32_b5_db_smem_bytes(bool is_e4m3) noexcept {
  return is_e4m3 ? kDiffD48SmemBytesBq32B5DbE4m3 : kDiffD48SmemBytesBq32B5DbBf16;
}

inline constexpr bool pf_diff_use_d48_bq32_b5_db_long_l(uint32_t B, uint32_t L) noexcept {
  return (B >= 5u) && (L >= kDiffD48Bq32B5DbMinL);
}

inline constexpr uint32_t pf_diff_d48_bq64_b3_db_smem_bytes(bool is_e4m3) noexcept {
  return is_e4m3 ? kDiffD48SmemBytesBq64B3DbE4m3 : kDiffD48SmemBytesBq64B3DbBf16;
}

inline constexpr uint32_t pf_diff_d48_bq64_b5_db_smem_bytes(bool is_e4m3) noexcept {
  return is_e4m3 ? kDiffD48SmemBytesBq64B5DbE4m3 : kDiffD48SmemBytesBq64B5DbBf16;
}

inline constexpr uint32_t pf_diff_d48_bq64_bk64_b5_smem_bytes(bool is_e4m3) noexcept {
  return is_e4m3 ? kDiffD48SmemBytesBq64Bk64B5E4m3 : kDiffD48SmemBytesBq64Bk64B5Bf16;
}

inline constexpr bool pf_diff_use_d48_bq64_split(uint32_t B, uint32_t L) noexcept {
  return (B == 5u) && (L >= kDiffD48Bq64B3DbMinL);
}

enum PfDiffEdmPhase : uint32_t {
  AFM_DIFF_EDM_PRE_NOISE = 0u,   // x_hat = x + noise_scale * sqrt(t_hat^2 - t^2) * eps
  AFM_DIFF_EDM_POST_EULER = 1u,  // x_next = x_hat + step_scale * (t_next - t_hat) * (x_hat - x_denoised) / t_hat
  AFM_DIFF_EDM_INIT_NOISE = 2u,  // x_0 = sigmas[0] * noise_scale * eps
};

struct PfDiffBiasBlockWeights {
  const float* ln_z_s = nullptr;    // [C_z] FP32 (nullable).
  const float* ln_z_b = nullptr;    // [C_z] FP32 (nullable).
  const void* z_proj_w = nullptr;   // [H_s, C_z] BF16 (PyTorch row-major).
  const float* z_proj_b = nullptr;  // [H_s] FP32 (nullable).
};

struct PfDiffPrecomputeBiasParams {
  uint32_t num_blocks = 0;
  uint32_t L = 0;
  uint32_t C_z = 0;
  uint32_t H_s = 0;
  uint8_t norm_z_kind = AFM_PF_NORM_LN;
  uint8_t norm_z_scale = 1;
  uint8_t norm_z_offset = 0;
  uint8_t _pad[5] = {};
  float eps_z = 1e-5f;
};

struct PfDiffAttnParams {
  uint32_t B = 1;               // Diffusion samples [1..64].
  uint32_t L = 0;               // Token count.
  uint32_t H_s = 16;            // Attention heads.
  uint32_t D_s = 48;            // Head dim (24/32/48/64 TC fast path; exact 1/sqrt(D_s)).
  uint8_t has_gate = 1;         // 1: apply fused sigmoid(G) gate when G != nullptr.
  uint8_t packed_qkvg = 1;      // 1: q_in is [B, L, 4*H_s*D_s]; 0: separate Q,K,V,G.
  uint8_t _pad[6] = {};
  float scale_override = 0.0f;  // 0.0f => exact 1/sqrt(D_s).
  float mask_bias = -1e9f;
};

struct PfDiffAttnV2Params {
  PfDiffAttnParams base{};
  uint8_t bias_is_e4m3 = 0u;   // 1: pair_bias_in is uint8_t E4M3FN + bias_scales[H_s] FP32.
  uint8_t force_8warp = 0u;    // 1: force 8-warp small-card D=48 kernel (BQ=32, B_SUB=4).
  uint8_t _pad_v2[2] = {};
  uint32_t sm_count = 0u;      // 0 => unknown; (0, 114) => auto-select 8-warp variant on sm_120.
};

struct PfDiffEdmStepParams {
  uint64_t num_elems = 0;               // Total FP32 elements (e.g. B * N_atoms * 3).
  uint32_t num_steps = 200u;            // Total denoising steps N_step.
  uint32_t phase = AFM_DIFF_EDM_PRE_NOISE;
  uint32_t step_idx_imm = 0u;           // Used iff step_idx_ptr == nullptr.
  uint32_t seed_k0 = 0u;                // Root Threefry-2x32 key word 0.
  uint32_t seed_k1 = 0u;                // Root Threefry-2x32 key word 1.
  uint32_t _pad0 = 0u;
  float step_scale = 1.5f;              // Euler step scale (e.g. AF3 1.5).
  float noise_scale = 1.003f;           // Noise scale (e.g. AF3 1.003; set 1.0 for pure EDM).
  const float* step_scale_ptr = nullptr;   // Optional device scalar override.
  const float* noise_scale_ptr = nullptr;  // Optional device scalar override.
  const uint32_t* step_idx_ptr = nullptr;  // Optional device step counter [0..num_steps-1].
  const float* sigmas = nullptr;        // [num_steps + 1] FP32 device schedule.
  const float* gammas = nullptr;        // [num_steps] FP32 device schedule.
  const float* noise = nullptr;         // Optional [num_elems] FP32 caller-supplied Gaussian noise.
  float gamma0 = 0.0f;                  // Optional churn gamma when gammas == nullptr.
  float gamma_min = 0.0f;               // Minimum sigma threshold for gamma0 churn.
  uint32_t gamma_policy = 0u;           // 0=AFM_EDM_GAMMA_CURRENT, 1=AFM_EDM_GAMMA_NEXT.
};

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

// Precompute all_pair_bias[num_blocks, H_s, L, L] BF16 ONCE before denoising step 0.
// Single fused LN/RMSNorm/Identity(z_in) @ W_z^T kernel per block; zero scratch.
int32_t pf_diff_precompute_all_biases_launch(
    const PfDiffPrecomputeBiasParams& p,
    const void* z_in,                           // [L, L, C_z] BF16
    const PfDiffBiasBlockWeights* block_weights,// host array of length p.num_blocks
    void* all_pair_bias_out,                    // [num_blocks, H_s, L, L] BF16
    cudaStream_t stream) noexcept;

// Multi-sample B=1..64 shared-bias Tensor-Core AttentionPairBias (D_s=48 padded->64,
// plus D_s=24/32/64) with exact 1/sqrt(D_s) scaling, seq_mask_u8, pair_mask_2d, and
// fused sigmoid(G) gate.
int32_t pf_diff_multisample_apb_attn_launch(
    const PfDiffAttnParams& p,
    const void* q_in,             // packed [B, L, 4*H*D] or separate [B, L, H*D] BF16
    const void* k_in,             // nullable when packed_qkvg == 1
    const void* v_in,             // nullable when packed_qkvg == 1
    const void* g_in,             // nullable when packed_qkvg == 1 or !has_gate
    const void* pair_bias_in,     // [H_s, L, L] BF16 (shared across ALL B samples)
    const uint8_t* seq_mask_u8,   // optional [L] U8 (nullable)
    const uint8_t* pair_mask_2d,  // optional [L, L] U8 (nullable)
    void* out,                    // [B, L, H_s*D_s] BF16
    float* lse_out,               // optional [B, H_s, L] FP32
    cudaStream_t stream) noexcept;

// In-device EDM / Euler step update + deterministic Threefry-2x32 Box-Muller noise (FP32).
//   PRE_NOISE:  x_a = x_in, x_b = nullptr, x_out = x_hat (may alias x_in), t_hat_out optional.
//   POST_EULER: x_a = x_hat, x_b = x_denoised, x_out = x_next (may alias x_hat).
//   INIT_NOISE: x_a = nullptr, x_b = nullptr, x_out = x_0, t_hat_out optional (writes sigmas[0]).
int32_t pf_diff_edm_step_update_launch(
    const PfDiffEdmStepParams& p,
    const float* x_a,
    const float* x_b,
    float* x_out,
    float* t_hat_out,
    cudaStream_t stream) noexcept;

// Race-free device-side step counter advance for CUDA-graph looped 200-step execution:
//   *step_idx_ptr = (*step_idx_ptr + 1 < num_steps) ? (*step_idx_ptr + 1) : 0;
int32_t pf_diff_step_idx_advance_launch(
    uint32_t* step_idx_ptr,
    uint32_t num_steps,
    cudaStream_t stream) noexcept;

// ---------------------------------------------------------------------------
// W5-DIFF V2 Entrypoints (existing signatures above preserved 100% unchanged)
// ---------------------------------------------------------------------------

// Precompute all_pair_bias_e4m3_out[num_blocks, H_s, L, L] as 1-byte E4M3FN
// + per-(blk, head) FP32 scale = amax / 448.0f (-50% bias VRAM & HBM traffic;
// -750 MiB at N_blk=24, H_s=16, L=1400).
// If bf16_scratch != nullptr (size >= H_s*L*L*2 bytes), fuses LN(z)@W_z^T -> BF16
// once per block and quantizes; if nullptr, uses zero-scratch 2-pass kernel.
int32_t pf_diff_precompute_all_biases_e4m3_launch(
    const PfDiffPrecomputeBiasParams& p,
    const void* z_in,                           // [L, L, C_z] BF16
    const PfDiffBiasBlockWeights* block_weights,// host array of length p.num_blocks
    uint8_t* all_pair_bias_e4m3_out,            // [num_blocks, H_s, L, L] E4M3FN uint8
    float* scales_out,                          // [num_blocks, H_s] FP32 (amax / 448.0f)
    void* bf16_scratch,                         // optional [H_s, L, L] BF16 (nullable)
    cudaStream_t stream) noexcept;

// Transpose flat [n_pairs, H_s] BF16 slice into [H_s, L*L] BF16 at offset p_off.
int32_t pf_diff_transpose_llh_to_hll_launch(
    const void* src_llh,
    void* dst_hll,
    uint64_t p_off,
    uint64_t n_pairs,
    uint64_t L2,
    uint32_t H_s,
    cudaStream_t stream) noexcept;

// Quantize a single block [H_s, L*L] BF16 bias buffer to E4M3FN + per-head FP32 scales.
int32_t pf_diff_bf16_bias_to_e4m3_launch(
    const void* bias_bf16,
    uint8_t* bias_e4m3_out,
    float* scales_out,
    uint32_t H_s,
    uint64_t L2,
    cudaStream_t stream) noexcept;

// Native D=48 (3x16 MMA, BK=48, zero 48->64 padding), B_SUB up to 5 shared-bias
// (+ 8-warp small-card variant for sm_120 <114 SMs, #318), optional q_b addition,
// and optional E4M3FN pair-bias register decode (keeping full 16-bit/FP32 math).
// Also dispatches D_s in {24, 32, 64} and unaligned/odd D_s <= 64 with full q_b &
// E4M3 bias support.
int32_t pf_diff_multisample_apb_attn_v2_launch(
    const PfDiffAttnV2Params& p,
    const void* q_in,             // packed [B, L, 4*H*D] or separate [B, L, H*D] BF16
    const void* k_in,             // nullable when packed_qkvg == 1
    const void* v_in,             // nullable when packed_qkvg == 1
    const void* g_in,             // nullable when packed_qkvg == 1 or !has_gate
    const float* q_b,             // optional [H_s*D_s] FP32 query bias (nullable)
    const void* pair_bias_in,     // [H_s, L, L] BF16 or uint8_t E4M3FN (shared across B)
    const float* bias_scales,     // optional [H_s] FP32 scales (required if bias_is_e4m3 == 1)
    const uint8_t* seq_mask_u8,   // optional [L] U8 (nullable)
    const uint8_t* pair_mask_2d,  // optional [L, L] U8 (nullable)
    void* out,                    // [B, L, H_s*D_s] BF16
    float* lse_out,               // optional [B, H_s, L] FP32
    cudaStream_t stream) noexcept;

// Explicit benchmark/opt-in launcher for the W7-E 2-stage cp.async double-buffered
// BQ=32, BK=32, D=48, B=5, 10-warp kernel (benchmarkable across L >= 400; automatically
// selected for B >= 5 && L > 512 in v1/v2 launchers when dynamic SMEM is pre-configured).
// Preserves all existing launcher signatures and struct layouts 100% unchanged.
int32_t pf_diff_multisample_apb_attn_d48_bq32_db_launch(
    const PfDiffAttnV2Params& p,
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* g_in,
    const float* q_b,
    const void* pair_bias_in,
    const float* bias_scales,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* out,
    float* lse_out,
    cudaStream_t stream) noexcept;

// Explicit benchmark/opt-in launcher for the W9-C BQ=64, BK=32, D=48, B_CHUNK=3
// sample-split kernel (3+2 CTAs for B=5, 12 warps, <=44 KiB static SMEM => 2 CTAs/SM,
// 2x fewer K/V HBM reads vs BQ=32). Existing launcher signatures stay 100% unchanged.
int32_t pf_diff_multisample_apb_attn_d48_bq64_split_launch(
    const PfDiffAttnV2Params& p,
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* g_in,
    const float* q_b,
    const void* pair_bias_in,
    const float* bias_scales,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* out,
    float* lse_out,
    cudaStream_t stream) noexcept;

// ---------------------------------------------------------------------------
// Wave 11: Channels-Last Bias Unpack, Extra-Bias/Mask Fold-In,
//          & Sync-Free FP64-Register 3x3 Jacobi Kabsch SVD Alignment
// ---------------------------------------------------------------------------

// Unpack channels-last [L, L, num_blocks*H_s] BF16 -> [num_blocks, H_s, L, L] BF16.
int32_t pf_diff_unpack_llbh_to_bhll_launch(
    const void* src_llbh,
    void* dst_bhll,
    uint32_t num_blocks,
    uint32_t H_s,
    uint32_t L,
    cudaStream_t stream) noexcept;

// In-place fold optional extra_attn_bias [L, L] (BF16 or FP32) and optional
// seq_mask_u8 [L] / pair_mask_2d_u8 [L, L] into [num_blocks, H_s, L, L] BF16.
int32_t pf_diff_fold_extra_and_mask_bf16_launch(
    void* bias_bhll,
    uint32_t num_blocks,
    uint32_t H_s,
    uint32_t L,
    const void* extra_attn_bias,
    uint8_t extra_bias_is_bf16,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d_u8,
    float mask_bias,
    cudaStream_t stream) noexcept;

// Sync-free FP64-register 3x3 Jacobi Kabsch SVD rigid alignment:
//   x_aligned[b, i] = R_b * (x_src[b, i] - p_bar_b) + q_bar_b,  det(R_b) = +1.
// Zero cuSOLVER calls, zero host syncs, alias-safe, 100% CUDA-Graph capture safe.
int32_t pf_kabsch_align_fwd_launch(
    const float* x_src,
    const float* x_tgt,
    const float* weights,
    float* x_aligned,
    uint32_t B,
    uint32_t N,
    cudaStream_t stream) noexcept;

#endif  // TC2_HAS_CUDA || __CUDACC__

// ---------------------------------------------------------------------------
// Wave 16-B: Odd-L Even-Grid Pad, Exact-Zero Dead-Weight Skip, POKO #213
//            sm_120a cuBLASLt Tile 20/24 Heuristic Cache, Grouped AdaLN
//            Projections, & CUDA 12.4+/13.0 Conditional WHILE Graph Hooks
//
// Invariants:
//   - ZERO Hopper async-WG instructions in kernels/common/ (sm_80 clean!)
//   - Default exact mode: exact-zero check uses strict max_abs == 0.0f ONLY
//   - Never over-pad already-even L to 8 in attention even-grid padding
//   - 100% capture-safe (zero alloc/free/sync/getenv inside graph capture)
// ---------------------------------------------------------------------------

// Pure host/device-safe odd-L even-grid padding helpers:
//   pf_diff_even_grid_pad_l: pads odd L (L & 1) to L + 1; leaves even L untouched.
//   pf_diff_row_gemm_pad_8:  opt-in row-GEMM alignment to ceil_8(rows) where safe.
inline constexpr uint32_t pf_diff_even_grid_pad_l(uint32_t L) noexcept {
  return ((L & 1u) != 0u) ? (L + 1u) : L;
}

inline constexpr uint32_t pf_diff_row_gemm_pad_8(uint32_t rows) noexcept {
  return ((rows & 7u) != 0u) ? ((rows + 7u) & ~7u) : rows;
}

// Strict exact-zero dead-weight branch check (NO epsilon threshold in exact mode!).
inline constexpr bool pf_diff_branch_is_exact_zero_f32(float max_abs) noexcept {
  return max_abs == 0.0f;
}

inline bool pf_diff_is_exact_zero_bf16_host(const uint16_t* data, uint64_t n) noexcept {
  if (!data || n == 0ULL) return true;
  for (uint64_t i = 0ULL; i < n; ++i) {
    if ((data[i] & 0x7FFFu) != 0u) return false;
  }
  return true;
}

inline bool pf_diff_is_exact_zero_f32_host(const float* data, uint64_t n) noexcept {
  if (!data || n == 0ULL) return true;
  for (uint64_t i = 0ULL; i < n; ++i) {
    uint32_t bits = 0u;
    __builtin_memcpy(&bits, &data[i], sizeof(bits));
    if ((bits & 0x7FFFFFFFu) != 0u) return false;
  }
  return true;
}

// Parse AFM_ROLLOUT_STEPS ("1", "4", "8", "while"); returns 0 for "while", else 1/4/8.
inline uint32_t pf_diff_parse_rollout_steps(const char* raw) noexcept {
  if (!raw || raw[0] == '\0') return 1u;
  if (raw[0] == '4' && raw[1] == '\0') return 4u;
  if (raw[0] == '8' && raw[1] == '\0') return 8u;
  if ((raw[0] == 'w' || raw[0] == 'W') &&
      (raw[1] == 'h' || raw[1] == 'H') &&
      (raw[2] == 'i' || raw[2] == 'I') &&
      (raw[3] == 'l' || raw[3] == 'L') &&
      (raw[4] == 'e' || raw[4] == 'E') &&
      raw[5] == '\0') {
    return 0u;
  }
  return 1u;
}

// Key for POKO #213 sm_120a cuBLASLt Tile 20/24 heuristic cache.
struct PfDiffLtAlgoKey {
  int32_t dev = 0;
  int32_t M = 0;
  int32_t N = 0;
  int32_t K = 0;
  int32_t dtype = 0;   // 0=BF16, 1=FP32, 2=FP16
  int32_t transA = 0;
  int32_t transB = 0;
  int32_t arch = 0;    // e.g. 120 for sm_120a
  int32_t lda = 0;
  int32_t ldb = 0;
  int32_t ldc = 0;

  bool operator==(const PfDiffLtAlgoKey& o) const noexcept {
    return dev == o.dev && M == o.M && N == o.N && K == o.K &&
           dtype == o.dtype && transA == o.transA && transB == o.transB &&
           arch == o.arch && lda == o.lda && ldb == o.ldb && ldc == o.ldc;
  }

  bool operator<(const PfDiffLtAlgoKey& o) const noexcept {
    if (dev != o.dev) return dev < o.dev;
    if (M != o.M) return M < o.M;
    if (N != o.N) return N < o.N;
    if (K != o.K) return K < o.K;
    if (dtype != o.dtype) return dtype < o.dtype;
    if (transA != o.transA) return transA < o.transA;
    if (transB != o.transB) return transB < o.transB;
    if (arch != o.arch) return arch < o.arch;
    if (lda != o.lda) return lda < o.lda;
    if (ldb != o.ldb) return ldb < o.ldb;
    return ldc < o.ldc;
  }
};

// Grouped AdaLN conditioning projections descriptor:
// preserves strictly distinct input sources for normalized s_cond affine
// projections vs raw output-gate projections (2 grouped GEMMs per 4/8/24 window).
struct PfDiffGroupedAdalnSpec {
  uint32_t num_blocks = 0u;
  uint32_t tokens = 0u;
  uint32_t C_s_cond = 0u;
  uint32_t C_affine_out = 0u;
  uint32_t C_gate_out = 0u;
  uint32_t window_size = 8u;  // 4, 8, or 24-block window.
  const void* norm_s_cond = nullptr;       // [tokens, C_s_cond] BF16 (normalized source)
  const void* raw_s_cond = nullptr;        // [tokens, C_s_cond] BF16 (distinct raw source!)
  const void* const* w_affine = nullptr;   // [num_blocks] of [C_affine_out, C_s_cond] BF16
  void* const* out_affine = nullptr;       // [num_blocks] of [tokens, C_affine_out] BF16
  const void* const* w_gate = nullptr;     // [num_blocks] of [C_gate_out, C_s_cond] BF16
  void* const* out_gate = nullptr;         // [num_blocks] of [tokens, C_gate_out] BF16
};

// CUDA 12.4+/13.0 conditional WHILE rollout handle state.
struct PfDiffWhileRolloutState {
  uint32_t* d_step_idx = nullptr;
  uint32_t max_steps = 0u;
  uint32_t steps_per_iter = 1u;
  uint64_t cond_handle_raw = 0ULL;
};

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

// Control POKO #213 tile 20/24 heuristic cache (called at init from core/env.py).
void pf_diff_set_tile_cache_enabled(int enabled) noexcept;
uint32_t pf_diff_lt_tile_cache_size() noexcept;

// POKO #213 sm_120a cuBLASLt top-8 heuristic cache preferring tile 20/24 when
// faster & bit-exact BF16 (CUBLAS_COMPUTE_32F). Bypasses cleanly if
// AFM_DIFF_TILE_CACHE=0 or uncached during CUDA Graph capture.
int32_t pf_diff_lt_select_and_gemm(
    int32_t dev,
    int32_t arch_id,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dtype,
    int32_t transA,
    int32_t transB,
    const void* A,
    int32_t lda,
    const void* B,
    int32_t ldb,
    void* C,
    int32_t ldc,
    float alpha,
    float beta,
    void* ws,
    uint64_t ws_bytes,
    cudaStream_t stream) noexcept;

// Odd-L even-grid pad/unpad (strictly zeros pad rows/cols; no-op when L_pad == L).
int32_t pf_diff_pad_rows_bf16_launch(
    const void* src,
    void* dst,
    uint32_t L,
    uint32_t L_pad,
    uint32_t C,
    cudaStream_t stream) noexcept;

int32_t pf_diff_unpad_rows_bf16_launch(
    const void* src,
    void* dst,
    uint32_t L,
    uint32_t L_pad,
    uint32_t C,
    cudaStream_t stream) noexcept;

int32_t pf_diff_pad_pair_bf16_launch(
    const void* src,
    void* dst,
    uint32_t L,
    uint32_t L_pad,
    uint32_t C,
    cudaStream_t stream) noexcept;

int32_t pf_diff_unpad_pair_bf16_launch(
    const void* src,
    void* dst,
    uint32_t L,
    uint32_t L_pad,
    uint32_t C,
    cudaStream_t stream) noexcept;

// GPU exact-zero weight check (strict max_abs == 0.0f; writes uint32_t 1 iff exact zero).
int32_t pf_diff_check_exact_zero_bf16_launch(
    const void* weights,
    uint64_t num_elems,
    uint32_t* out_nonzero_flag,
    cudaStream_t stream) noexcept;

// Grouped AdaLN projections: 2 grouped BF16->FP32 GEMMs per 4/8/24-block window,
// keeping normalized s_cond affine inputs strictly distinct from raw output-gate inputs.
int32_t pf_diff_grouped_adaln_proj_launch(
    const PfDiffGroupedAdalnSpec& spec,
    void* cublas_handle_opaque,
    void* device_ptr_ws,
    uint64_t device_ptr_ws_bytes,
    cudaStream_t stream) noexcept;

#endif  // TC2_HAS_CUDA || __CUDACC__

// C-callable hooks for CUDA 12.4+/13.0 conditional WHILE rollout graphs.
// Return AFM_PF_ERR_UNSUPPORTED on toolkits < CUDA 12.4 or non-CUDA builds.
extern "C" {
AFM_PF_EXPORT int32_t afm_diff_while_graph_step_check(
    uint32_t* step_idx_ptr,
    uint32_t max_steps,
    uint64_t cond_handle_raw,
    void* stream) noexcept;

AFM_PF_EXPORT int32_t afm_diff_while_graph_build_hook(
    void* outer_graph_ptr,
    uint32_t* step_idx_ptr,
    uint32_t max_steps,
    void* out_body_graph_ptr,
    uint64_t* out_cond_handle_raw) noexcept;
}

}  // namespace ariax_formers::pf
