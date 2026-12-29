// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Wave-2 (W2-MEGA-MXFP8) Native sm_120a Block-Scaled MXFP8 (UE8M0) +
// Overflow-Proof FP8-f16 (qmax=22, BK=64) + Bet-3 Register-Decoded E4M3/UE8M0
// Compressed HBM Storage (1.03125 B/elem vs 2.0 B/elem BF16).
//
// Strict Opt-In Policy:
//   - Every launcher requires explicit opt-in precision_mode:
//       1 = kPrecisionMxFp8F32             (requires sm_120a+, 500 TF MXFP8->FP32)
//       2 = kPrecisionFp8F16               (requires sm_89+,  1,000 TF FP8->FP16)
//       3 = kPrecisionCompStorageBf16Math  (requires sm_89+,  BF16 math + 1.03125 B/elem HBM)
//   - precision_mode == 0 or unsupported arch returns AFM_PF_ERR_UNSUPPORTED_ARCH.
//   - ZERO getenv / cudaMalloc / cudaFree / cudaDeviceSynchronize (100% CMDBUF=1 capture-safe).
//   - Every kernel <= 48 KiB (49,152 B) SMEM (zero cudaFuncSetAttribute required).
//   - Private namespace: ariax_formers::pf::mxfp8 (zero symbol collisions).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../../abi/afm_pairformer_v2_api.h"

#if (defined(TC2_HAS_CUDA) && TC2_HAS_CUDA) || defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace ariax_formers::pf::mxfp8 {

// Strict opt-in precision modes.
enum PrecisionMode : int32_t {
  kPrecisionBf16Exact = 0,
  kPrecisionMxFp8F32 = 1,
  kPrecisionFp8F16 = 2,
  kPrecisionCompStorageBf16Math = 3,
};

constexpr int kMaxSmem48K = 48 * 1024;  // 49,152 B
constexpr float kInv448 = 1.0f / 448.0f;
constexpr float kUe8m0AmaxFloor = 1e-12f;

// Blackwell sm_120a E4M3 triangle plane mod-32 alignment (PR #246):
// padding to 16 tokens puts ~50% of lengths off a 32-byte row boundary,
// causing a 20-28% cublasLt slowdown on sm_120.
inline constexpr uint32_t pad_np32(uint32_t L) noexcept {
  return (L + 31u) & ~31u;
}
inline constexpr bool is_valid_cz_64(int32_t c) noexcept {
  return c >= 64 && c <= 512 && (c & 63) == 0;
}
inline constexpr bool is_valid_cs_64(int32_t c) noexcept {
  return c >= 64 && c <= 1024 && (c & 63) == 0;
}

// Architecture constraint: Diffusion QKVg and OutProj MUST NOT use MXFP8 — FFW only.
enum DiffusionMxfp8Target : int32_t {
  kDiffTargetFfw = 0,
  kDiffTargetQkvg = 1,
  kDiffTargetOutProj = 2,
};
inline constexpr bool is_mxfp8_allowed_diffusion_target(int32_t target) noexcept {
  return target == kDiffTargetFfw;
}

// In-place E4M3 TriMul output-gate t2 buffer layout (post-sigmoid quantization invariant):
// Stores contiguous post-sigmoid E4M3 gate in [0, num_elems) and block-32 UE8M0
// scales in [scale_off, scale_off + ceil(num_elems / 32)) directly inside the
// existing BF16 t2 buffer (1.03125 B/elem <= 2.0 B/elem; ZERO extra allocation!).
inline constexpr uint64_t t2_gate_inplace_scale_offset(uint64_t num_elems) noexcept {
  return (num_elems + 15ULL) & ~15ULL;
}
inline constexpr uint64_t t2_gate_inplace_total_bytes(uint64_t num_elems) noexcept {
  return t2_gate_inplace_scale_offset(num_elems) + ((num_elems + 31ULL) >> 5);
}

// Overflow-proof FP8 E4M3 -> FP16 accumulator constants (verified for ANY L):
//   |a_q| <= 22, |b_q| <= 22  =>  |sum_{k=0}^{BK-1} a_q * b_q| <= 64 * 484 = 30,976 < 65,504.
constexpr float kFp8F16Qmax = 22.0f;
constexpr int kFp8F16BK = 64;
constexpr float kFp16MaxFinite = 65504.0f;
static_assert(kFp8F16BK * 22 * 22 == 30976 && 30976 < 65504,
              "FP8-f16 BK=64, qmax=22 must be mathematically overflow-free in FP16");

// Bet-3 compressed storage sizing: 1 B E4M3/elem + 1 B UE8M0/32 elems = 1.03125 B/elem.
inline uint64_t comp_storage_data_bytes(uint64_t num_elems) noexcept {
  return num_elems;
}
inline uint64_t comp_storage_scale_bytes(uint64_t num_elems) noexcept {
  return (num_elems + 31ULL) >> 5;
}
inline uint64_t comp_storage_total_bytes(uint64_t num_elems) noexcept {
  return comp_storage_data_bytes(num_elems) + comp_storage_scale_bytes(num_elems);
}

// Host-side UE8M0 block scale encoding (matches device amax_to_ue8m0 bit-for-bit).
// Uses strict 1e-12 floor to avoid subnormal/denormal blowup and guarantee zero NaN.
inline uint8_t amax_to_ue8m0_host(float amax, float& inv_s) noexcept {
  if (!(amax > kUe8m0AmaxFloor) || !std::isfinite(amax)) {
    inv_s = 0.0f;
    return 127u;
  }
  const float need = amax * kInv448;
  uint32_t need_bits = 0u;
  std::memcpy(&need_bits, &need, sizeof(need_bits));
  uint32_t exp = (need_bits + 0x007FFFFFu) >> 23;
  if (exp < 1u) exp = 1u;
  if (exp > 254u) exp = 254u;
  const uint32_t inv_bits = (exp == 254u) ? 0x00400000u : ((254u - exp) << 23);
  std::memcpy(&inv_s, &inv_bits, sizeof(inv_s));
  return static_cast<uint8_t>(exp);
}

inline float ue8m0_to_f32_host(uint8_t e) noexcept {
  if (e == 255u) return 0.0f;
  const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
  float r = 0.0f;
  std::memcpy(&r, &bits, sizeof(r));
  return r;
}

// SMEM budget assertions (ALL <= 48 KiB, 512-byte base alignment!).
template <int C_MID>
struct MxFp8TriMulK1SmemBytes {
  static_assert(C_MID >= 64 && C_MID <= 512 && (C_MID % 64) == 0,
                "C_MID must be a multiple of 64 in [64, 512]");
  // sZ [32, C_Z<=256] e4m3 (8K) + sW 2x[64,64] e4m3 (8K) + sTmp [32,32] f32 (4K) + sMeta (1K)
  static constexpr int kTotal = 8192 + 8192 + 4096 + 1024;  // 21 KiB
  static_assert(kTotal <= kMaxSmem48K, "MXFP8 TriMul K1 SMEM exceeds 48 KiB");
};

template <int C_MID, int C_Z>
struct MxFp8TriMulK1SmemBytesZ {
  static_assert(C_MID >= 64 && C_MID <= 512 && (C_MID % 64) == 0,
                "C_MID must be a multiple of 64 in [64, 512]");
  static_assert(C_Z >= 64 && C_Z <= 512 && (C_Z % 64) == 0,
                "C_Z must be a multiple of 64 in [64, 512]");
  static constexpr int kTotal = (32 * C_Z) + 8192 + 4096 + 1024;  // <= 29 KiB
  static_assert(kTotal <= kMaxSmem48K, "MXFP8 TriMul K1(C_Z) SMEM exceeds 48 KiB");
};

template <int C_MID>
struct MxFp8TriMulCtrSmemBytes {
  static_assert(C_MID >= 64 && C_MID <= 512 && (C_MID % 64) == 0,
                "C_MID must be a multiple of 64 in [64, 512]");
  // BM=128, BN=128, BK=64, STAGES=2:
  // sA: 2*128*64 = 16 KiB, sB: 2*128*64 = 16 KiB, sSa/sSb: 1 KiB -> 33 KiB
  static constexpr int kTotal = (2 * 128 * 64) + (2 * 128 * 64) + 1024;
  static_assert(kTotal <= kMaxSmem48K, "MXFP8 TriMul Ctr SMEM exceeds 48 KiB");
};

template <int C_Z>
struct MxFp8SwiGluSmemBytes {
  static_assert(C_Z >= 64 && C_Z <= 512 && (C_Z % 64) == 0,
                "C_Z must be a multiple of 64 in [64, 512]");
  // Aliased sWa+sWb / sWo[2] = 8 KiB!
  // W10.5 silicon-proven occupancy: 256 thr / minBlocks=2 (2 CTAs/SM) beats 512 thr / minBlocks=1
  // by 47 ms on OpenDDE C=512 (720.3 ms vs 767.3 ms) while retaining the fixed non-overlapping sSh offset.
  static constexpr int kBM = (C_Z <= 192) ? 64 : 32;
  static constexpr int kThreads = 256;
  static constexpr int kMinBlocks = 2;
  static constexpr int kMeta = ((kBM * (C_Z / 32) + kBM * 2) + 255) & ~255;
  static constexpr int kTotal = (kBM * C_Z) + 8192 + (kBM * 64) + kMeta;
  static_assert(kTotal <= kMaxSmem48K, "MXFP8 PairTrans SwiGLU SMEM exceeds 48 KiB");
};

template <int C_S>
struct MxFp8DiffFfwSmemBytes {
  static_assert(C_S >= 64 && C_S <= 1024 && (C_S % 64) == 0,
                "C_S must be a multiple of 64 in [64, 1024]");
  // Aliased sWa+sWb / sWo[2] = 8 KiB!
  // C_S <= 128: BM=64 (4x2), 129..512: BM=32 (2x4), 576..1024: BM=16 (1x8).
  static constexpr int kBM = (C_S <= 128) ? 64 : ((C_S <= 512) ? 32 : 16);
  static constexpr int kTotal = (kBM * C_S) + 8192 + (kBM * 64) + 1024;
  static_assert(kTotal <= kMaxSmem48K, "MXFP8 Diffusion FFW SMEM exceeds 48 KiB");
};

struct Fp8F16TriMulCtrSmemBytes {
  // BM=64, BN=64, BK=64, STAGES=2: sA 8 KiB + sB 8 KiB = 16 KiB
  static constexpr int kTotal = (2 * 64 * 64) + (2 * 64 * 64);
  static_assert(kTotal <= kMaxSmem48K, "FP8-f16 TriMul Ctr SMEM exceeds 48 KiB");
};

template <int C_Z>
struct Fp8F16SwiGluSmemBytes {
  static_assert(C_Z >= 64 && C_Z <= 512 && (C_Z % 64) == 0,
                "C_Z must be a multiple of 64 in [64, 512]");
  static constexpr int kBM = (C_Z <= 128) ? 64 : 32;
  static constexpr int kTotal = (kBM * C_Z) + 8192 + (kBM * 64) + 1024;
  static_assert(kTotal <= kMaxSmem48K, "FP8-f16 PairTrans SwiGLU SMEM exceeds 48 KiB");
};

// Host launch parameter structs.
struct MxFp8TriMulK1Params {
  uint32_t L = 0u;
  uint32_t Lp64 = 0u;               // Mod-32 padded K stride >= pad_np32(L) (accepts multiples of 64 too).
  uint8_t outgoing = 1u;
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t norm_has_scale = 1u;
  uint8_t norm_has_offset = 0u;
  float eps = 1e-5f;
  const void* z_in = nullptr;       // [L*L, C_Z] BF16
  const float* ln_s = nullptr;      // [C_Z] FP32 (nullable)
  const float* ln_b = nullptr;      // [C_Z] FP32 (nullable)
  const uint8_t* w_lp_q = nullptr;  // [C_MID, C_Z] E4M3
  const uint8_t* w_lg_q = nullptr;  // [C_MID, C_Z] E4M3
  const uint8_t* w_rp_q = nullptr;  // [C_MID, C_Z] E4M3
  const uint8_t* w_rg_q = nullptr;  // [C_MID, C_Z] E4M3
  const uint8_t* sw_lp = nullptr;   // [C_MID, C_Z/32] UE8M0
  const uint8_t* sw_lg = nullptr;   // [C_MID, C_Z/32] UE8M0
  const uint8_t* sw_rp = nullptr;   // [C_MID, C_Z/32] UE8M0
  const uint8_t* sw_rg = nullptr;   // [C_MID, C_Z/32] UE8M0
  const float* b_lp = nullptr;      // [C_MID] FP32 (nullable)
  const float* b_lg = nullptr;      // [C_MID] FP32 (nullable)
  const float* b_rp = nullptr;      // [C_MID] FP32 (nullable)
  const float* b_rg = nullptr;      // [C_MID] FP32 (nullable)
  const uint8_t* seq_mask_u8 = nullptr;
  const uint8_t* pair_mask_2d = nullptr;
  uint8_t* out_a_q = nullptr;       // [C_MID, L, Lp64] E4M3
  uint8_t* out_b_q = nullptr;       // [C_MID, L, Lp64] E4M3
  uint8_t* out_sa_u8 = nullptr;     // [C_MID, L, Lp64/32] UE8M0
  uint8_t* out_sb_u8 = nullptr;     // [C_MID, L, Lp64/32] UE8M0
};

struct MxFp8TriMulCtrParams {
  uint32_t L = 0u;
  uint32_t Lp64 = 0u;               // Mod-32 padded K stride >= pad_np32(L) (accepts multiples of 64 too).
  const uint8_t* a_q = nullptr;     // [C_MID, L, Lp64] E4M3
  const uint8_t* b_q = nullptr;     // [C_MID, L, Lp64] E4M3
  const uint8_t* s_a_u8 = nullptr;  // [C_MID, L, Lp64/32] UE8M0
  const uint8_t* s_b_u8 = nullptr;  // [C_MID, L, Lp64/32] UE8M0
  const void* residual_bf16 = nullptr; // optional [C_MID, L, L] BF16
  void* out_bf16 = nullptr;         // [C_MID, L, L] BF16
};

struct MxFp8PairSwiGluParams {
  uint32_t num_tokens = 0u;
  uint32_t H = 0u;                  // 512 or 1024 (multiple of 64)
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t norm_has_scale = 1u;
  uint8_t norm_has_offset = 0u;
  uint8_t add_res = 1u;
  float eps = 1e-5f;
  const void* z_in = nullptr;       // [num_tokens, C_Z] BF16
  const float* ln_s = nullptr;      // [C_Z] FP32 (nullable)
  const float* ln_b = nullptr;      // [C_Z] FP32 (nullable)
  const uint8_t* w_a_q = nullptr;   // [H, C_Z] E4M3
  const uint8_t* w_b_q = nullptr;   // [H, C_Z] E4M3
  const uint8_t* w_out_q = nullptr; // [C_Z, H] E4M3
  const uint8_t* sw_a = nullptr;    // [H, C_Z/32] UE8M0
  const uint8_t* sw_b = nullptr;    // [H, C_Z/32] UE8M0
  const uint8_t* sw_out = nullptr;  // [C_Z, H/32] UE8M0
  void* z_out = nullptr;            // [num_tokens, C_Z] BF16
};

struct Fp8F16TriMulCtrParams {
  uint32_t L = 0u;
  uint32_t Lp64 = 0u;               // Mod-32 padded K stride >= pad_np32(L) (accepts multiples of 64 too).
  const uint8_t* a_q = nullptr;     // [C_MID, L, Lp64] E4M3 (bounded by qmax=22.0f)
  const uint8_t* b_q = nullptr;     // [C_MID, L, Lp64] E4M3 (bounded by qmax=22.0f)
  const float* s_a_row = nullptr;   // [C_MID, L] FP32
  const float* s_b_row = nullptr;   // [C_MID, L] FP32
  const void* residual_bf16 = nullptr; // optional [C_MID, L, L] BF16
  void* out_bf16 = nullptr;         // [C_MID, L, L] BF16
};

struct Fp8F16PairSwiGluParams {
  uint32_t num_tokens = 0u;
  uint32_t H = 0u;                  // 512 or 1024 (multiple of 64)
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t norm_has_scale = 1u;
  uint8_t norm_has_offset = 0u;
  uint8_t add_res = 1u;
  float eps = 1e-5f;
  const void* z_in = nullptr;       // [num_tokens, C_Z] BF16
  const float* ln_s = nullptr;      // [C_Z] FP32 (nullable)
  const float* ln_b = nullptr;      // [C_Z] FP32 (nullable)
  const uint8_t* w_a_q = nullptr;   // [H, C_Z] E4M3 (qmax=22.0f)
  const uint8_t* w_b_q = nullptr;   // [H, C_Z] E4M3 (qmax=22.0f)
  const uint8_t* w_out_q = nullptr; // [C_Z, H] E4M3 (qmax=22.0f)
  const float* sw_a = nullptr;      // [H] FP32
  const float* sw_b = nullptr;      // [H] FP32
  const float* sw_out = nullptr;    // [C_Z] FP32
  void* z_out = nullptr;            // [num_tokens, C_Z] BF16
};

// Target A: Diffusion FFW (Up+SwiGLU+Down) with optional fused AdaLN (g_c, b_c)
// and gated residual a += sigmoid(og + og_b) * out. Pure FP32 cross-slab accum!
// Architecture constraint: Diffusion QKVg and OutProj MUST NOT use MXFP8 — FFW only.
struct MxFp8DiffFfwSwiGluParams {
  uint32_t num_tokens = 0u;
  uint32_t H = 0u;                   // Multiple of 64 (e.g. 1536 for C_s=768)
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t norm_has_scale = 0u;       // AF3 Alg. 26 AdaLN typically uses affine-free LN
  uint8_t norm_has_offset = 0u;
  uint8_t add_res = 1u;
  uint8_t has_adaln = 0u;            // 1 to apply sigmoid(g_c + g_c_bias) * x_n + b_c
  uint8_t adaln_is_per_token = 1u;   // 1: [num_tokens, C_s] BF16, 0: [C_s] BF16 broadcast
  uint8_t adaln_pre_sigmoid = 0u;    // 0: apply sigmoid(g_c + g_c_bias), 1: g_c already in [0,1]
  uint8_t og_is_per_token = 1u;      // 1: [num_tokens, C_s] BF16, 0: [C_s] BF16 broadcast
  float eps = 1e-5f;
  const void* a_in = nullptr;        // [num_tokens, C_s] BF16
  const float* ln_s = nullptr;       // [C_s] FP32 (nullable)
  const float* ln_b = nullptr;       // [C_s] FP32 (nullable)
  const void* g_c = nullptr;         // optional AdaLN gate logits BF16
  const float* g_c_bias = nullptr;   // optional AdaLN gate bias [C_s] FP32
  const void* b_c = nullptr;         // optional AdaLN shift BF16
  const uint8_t* w_a_q = nullptr;    // [H, C_s] E4M3
  const uint8_t* w_b_q = nullptr;    // [H, C_s] E4M3
  const uint8_t* w_out_q = nullptr;  // [C_s, H] E4M3
  const uint8_t* sw_a = nullptr;     // [H, C_s/32] UE8M0
  const uint8_t* sw_b = nullptr;     // [H, C_s/32] UE8M0
  const uint8_t* sw_out = nullptr;   // [C_s, H/32] UE8M0
  const void* og = nullptr;          // optional output gate logits BF16
  const float* og_b = nullptr;       // optional output gate bias [C_s] FP32
  void* a_out = nullptr;             // [num_tokens, C_s] BF16 (may alias a_in)
  uint64_t cond_L = 0ULL;            // 0 => per-token [num_tokens, C_s]; >0 => (t0 + tok) % cond_L broadcast
  uint8_t is_double_gate = 0u;       // 1: 3-way double-gate (silu(G)*U)*V (w_a=G, w_b=U, w_v=V)
  uint8_t _pad_dg[7] = {};
  const uint8_t* w_v_q = nullptr;    // [H, C_s] E4M3 (double-gate V branch)
  const uint8_t* sw_v = nullptr;     // [H, C_s/32] UE8M0 (double-gate V branch)
};

// Host C++ launcher declarations (strict opt-in precision_mode!).
int32_t launch_mxfp8_trimul_k1_producer(
    int32_t precision_mode, int32_t c_mid, int32_t c_z,
    const MxFp8TriMulK1Params& p, int32_t device_ordinal, void* stream_v) noexcept;

int32_t launch_mxfp8_trimul_contraction(
    int32_t precision_mode, int32_t c_mid,
    const MxFp8TriMulCtrParams& p, int32_t device_ordinal, void* stream_v) noexcept;

int32_t launch_mxfp8_pair_swiglu(
    int32_t precision_mode, int32_t c_z,
    const MxFp8PairSwiGluParams& p, int32_t device_ordinal, void* stream_v) noexcept;

int32_t launch_mxfp8_diff_ffw_swiglu(
    int32_t precision_mode, int32_t c_s,
    const MxFp8DiffFfwSwiGluParams& p, int32_t device_ordinal, void* stream_v) noexcept;

// High-occupancy multi-CTA 2-stage cp.async native sm_120a MXFP8 Diffusion FFW launcher
// (Up+SwiGLU+block32-quant fused, Down+OG+residual fused). Eliminates the BM=16 24-CTA
// bottleneck at BL=384..12288! Supports interleaved out_gb via gb_stride = 2*C_s.
// Workspace >= align256(T_c*C_s) + align256(T_c*C_s/32) + align256(T_c*H) + align256(T_c*H/32).
int32_t launch_mxfp8_diff_ffw_swiglu_ws(
    int32_t precision_mode, int32_t c_s,
    const MxFp8DiffFfwSwiGluParams& p, uint64_t gb_stride,
    void* ws, uint64_t ws_bytes,
    int32_t device_ordinal, void* stream_v) noexcept;

int32_t launch_t2_gate_write_inplace_e4m3(
    int32_t precision_mode, const void* src_bf16, uint8_t* t2_buf,
    uint64_t num_elems, uint8_t apply_sigmoid,
    int32_t device_ordinal, void* stream_v) noexcept;

int32_t launch_t2_gate_read_inplace_e4m3_to_bf16(
    int32_t precision_mode, const uint8_t* t2_buf, void* dst_bf16,
    uint64_t num_elems, int32_t device_ordinal, void* stream_v) noexcept;

int32_t launch_fp8_f16_trimul_contraction(
    int32_t precision_mode, int32_t c_mid,
    const Fp8F16TriMulCtrParams& p, int32_t device_ordinal, void* stream_v) noexcept;

int32_t launch_fp8_f16_pair_swiglu(
    int32_t precision_mode, int32_t c_z,
    const Fp8F16PairSwiGluParams& p, int32_t device_ordinal, void* stream_v) noexcept;

int32_t launch_pack_bf16_to_mxfp8_hbm(
    int32_t precision_mode, const void* src_bf16,
    uint8_t* dst_e4m3, uint8_t* dst_ue8m0, uint64_t num_elems,
    int32_t device_ordinal, void* stream_v) noexcept;

int32_t launch_unpack_mxfp8_hbm_to_bf16(
    int32_t precision_mode, const uint8_t* src_e4m3, const uint8_t* src_ue8m0,
    void* dst_bf16, uint64_t num_elems,
    int32_t device_ordinal, void* stream_v) noexcept;

#if defined(__CUDACC__)

using bf = __nv_bfloat16;

// ============================================================================
// Device PTX Primitives (matching proven mxfp8_sm120a.cuh / trimul_fp8_v2)
// ============================================================================
__device__ __forceinline__ uint32_t mx_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ float mx_bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float mx_bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ uint32_t mx_pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t mx_add_bf16x2_rn(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
#else
  return mx_pack_bf16x2(mx_bf16_lo(a) + mx_bf16_lo(b), mx_bf16_hi(a) + mx_bf16_hi(b));
#endif
}
__device__ __forceinline__ float2 mx_half2_to_f2(uint32_t h2) {
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}
__device__ __forceinline__ float mx_tanh_approx(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float mx_sigmoid_f32(float x) {
  return 0.5f + 0.5f * mx_tanh_approx(0.5f * x);
}
__device__ __forceinline__ float mx_silu_f32(float x) {
  return x * mx_sigmoid_f32(x);
}
__device__ __forceinline__ float mx_quad_sum(float v) {
  const unsigned mask = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(mask, v, 1);
  v += __shfl_xor_sync(mask, v, 2);
  return v;
}
__device__ __forceinline__ float mx_quad_max(float v) {
  const unsigned mask = 0xfu << (threadIdx.x & 28u);
  v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
  v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
  return v;
}
__device__ __forceinline__ float mx_warp_max(float v) {
  #pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  }
  return v;
}
__device__ __forceinline__ float mx_warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}
__device__ __forceinline__ float mx_safe_inv_s(float amax, float qmax) {
  return (amax > 1e-12f && isfinite(amax)) ? (qmax / amax) : 0.0f;
}
__device__ __forceinline__ float mx_safe_s(float amax, float qmax) {
  return (amax > 1e-12f && isfinite(amax)) ? (amax / qmax) : 0.0f;
}
__device__ __forceinline__ uint32_t mx_pack_e4m3x2(float a0, float a1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t h = 0u;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(h) : "f"(a0), "f"(a1));
  return static_cast<uint32_t>(h);
#else
  (void)a0; (void)a1;
  return 0u;
#endif
}
__device__ __forceinline__ uint32_t mx_pack_e4m3x4(float a0, float a1, float a2, float a3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t r;
  asm("{\n.reg .b16 t0, t1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 t0, %2, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 t1, %4, %3;\n"
      "mov.b32 %0, {t0, t1};\n}\n"
      : "=r"(r) : "f"(a0), "f"(a1), "f"(a2), "f"(a3));
  return r;
#else
  (void)a0; (void)a1; (void)a2; (void)a3;
  return 0u;
#endif
}
__device__ __forceinline__ uint8_t mx_amax_to_ue8m0(float amax, float& inv_s) {
  if (!(amax > kUe8m0AmaxFloor) || !isfinite(amax)) {
    inv_s = 0.0f;
    return 127u;  // 2^0 = 1.0f safe exponent
  }
  const float need = amax * kInv448;
  uint32_t exp = (__float_as_uint(need) + 0x007FFFFFu) >> 23;
  exp = max(1u, min(exp, 254u));
  inv_s = (exp == 254u) ? __uint_as_float(0x00400000u) : __uint_as_float((254u - exp) << 23);
  return static_cast<uint8_t>(exp);
}
__device__ __forceinline__ float mx_ue8m0_to_f32(uint8_t e) {
  if (e == 255u) return 0.0f;
  if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127
  return __uint_as_float(static_cast<uint32_t>(e) << 23);
}
__device__ __forceinline__ uint32_t mx_pack_sfa_1x(uint8_t lo, uint8_t hi, int t) {
  const uint8_t b0 = (t & 1) ? hi : lo;
  return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(hi) << 8);
}
__device__ __forceinline__ uint32_t mx_pack_sfa_u32_byte(
    uint32_t lo4, uint32_t hi4, int byte_idx, int t) {
  const uint32_t src = (t & 1) ? hi4 : lo4;
  const uint32_t b0 = __byte_perm(src, 0u, static_cast<uint32_t>(byte_idx));
  const uint32_t b1 = __byte_perm(hi4, 0u, static_cast<uint32_t>(byte_idx));
  return (b0 & 0xffu) | ((b1 & 0xffu) << 8);
}
__device__ __forceinline__ uint32_t mx_pack_sfb_u32_byte(uint32_t row4, int byte_idx) {
  return __byte_perm(row4, row4, static_cast<uint32_t>(byte_idx) * 0x1111u);
}
__device__ __forceinline__ uint32_t mx_pack_sfb_1x(uint8_t c) {
  return static_cast<uint32_t>(c) | (static_cast<uint32_t>(c) << 8);
}
__device__ __forceinline__ void mx_cp_async16(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mx_cp_async16_nb(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void mx_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void mx_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void mx_ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mx_ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
template <int ROW_CHUNKS>
__device__ __forceinline__ int mx_swz(int row, int ck) {
  // Largest power-of-two factor dividing ROW_CHUNKS, capped at 7 (safe for 20, 24, 28, ...).
  constexpr int kMask = ((ROW_CHUNKS & 7) == 0) ? 7
                      : (((ROW_CHUNKS & 3) == 0) ? 3
                      : (((ROW_CHUNKS & 1) == 0) ? 1 : 0));
  return row * ROW_CHUNKS + (ck ^ (row & kMask));
}

// Verified Blackwell sm_120a hardware block-scaled MXFP8 MMA (500 TF).
__device__ __forceinline__ void mx_mma16832_mxfp8_ue8m0(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, uint16_t bid_a = 0, uint16_t tid_a = 0,
    uint16_t bid_b = 0, uint16_t tid_b = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
      "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "r"(sfa), "h"(bid_a), "h"(tid_a),
        "r"(sfb), "h"(bid_b), "h"(tid_b));
#else
  (void)d; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
  (void)bid_a; (void)tid_a; (void)bid_b; (void)tid_b;
#endif
}

// Verified Ada/Blackwell FP8 E4M3 -> FP16 MMA (1,000 TF on sm_120a).
__device__ __forceinline__ void mx_mma16832_e4m3_f16(
    uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// ============================================================================
// BET 3: Register-Decoded E4M3 + UE8M0 -> BF16 (2-instruction exponent scale!)
//   1.03125 B/elem HBM storage (~48.4% VRAM cut, ~1.94x effective HBM BW)
//   while preserving 100% BF16xBF16->FP32 Tensor-Core math downstream.
// ============================================================================
__device__ __forceinline__ uint32_t pf_dequant_e4m3x2_ue8m0_to_bf16x2_reg(
    uint16_t e2, uint8_t ue8m0_exp) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  if (ue8m0_exp == 255u) return 0u;
  uint32_t h2 = 0u;
  // Inst 1: exact E4M3x2 -> FP16x2 (every E4M3 finite value is exact in FP16!).
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(e2));
  const float2 f = mx_half2_to_f2(h2);
  // Inst 2: exact power-of-two UE8M0 exponent scaling (no FP16 exponent overflow/underflow!).
  const float s = (ue8m0_exp == 0u) ? __uint_as_float(0x00400000u)
                                    : __uint_as_float(static_cast<uint32_t>(ue8m0_exp) << 23);
  return mx_pack_bf16x2(f.x * s, f.y * s);
#else
  (void)e2; (void)ue8m0_exp;
  return 0u;
#endif
}

__device__ __forceinline__ void pf_dequant_mxfp8_32_to_bf16_reg(
    const uint32_t (&q_u32)[8], uint8_t ue8m0_exp, uint32_t (&out_bf16x2)[16]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint16_t lo = static_cast<uint16_t>(q_u32[i] & 0xffffu);
    const uint16_t hi = static_cast<uint16_t>(q_u32[i] >> 16);
    out_bf16x2[i * 2 + 0] = pf_dequant_e4m3x2_ue8m0_to_bf16x2_reg(lo, ue8m0_exp);
    out_bf16x2[i * 2 + 1] = pf_dequant_e4m3x2_ue8m0_to_bf16x2_reg(hi, ue8m0_exp);
  }
}

// Coalesced HBM packer: BF16[N] -> E4M3[N] + UE8M0[N/32] (1.03125 B/elem!).
// 1 warp processes 8 blocks of 32 = 256 contiguous BF16 elements (512 B -> 256 B + 8 B).
__global__ void __launch_bounds__(256)
pf_pack_bf16_to_mxfp8_hbm_kernel(
    const bf* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_e4m3,
    uint8_t* __restrict__ dst_ue8m0,
    uint64_t num_blocks32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
  const uint64_t quad_id = tid >> 2;
  if (quad_id >= num_blocks32) return;
  const uint32_t t = threadIdx.x & 3u;
  const uint64_t base = quad_id * 32ULL;

  // Each thread loads 8 contiguous BF16 elements (16 B uint4).
  const uint4 vv = __ldg(reinterpret_cast<const uint4*>(src_bf16 + base) + t);
  const uint32_t pk[4] = {vv.x, vv.y, vv.z, vv.w};
  float vals[8];
  float am = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    vals[i * 2 + 0] = mx_bf16_lo(pk[i]);
    vals[i * 2 + 1] = mx_bf16_hi(pk[i]);
    am = fmaxf(am, fmaxf(fabsf(vals[i * 2 + 0]), fabsf(vals[i * 2 + 1])));
  }
  am = mx_quad_max(am);
  float inv_s = 0.0f;
  const uint8_t sc = mx_amax_to_ue8m0(am, inv_s);
  if (t == 0u) dst_ue8m0[quad_id] = sc;
  const uint2 q8 = make_uint2(
      mx_pack_e4m3x4(vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s),
      mx_pack_e4m3x4(vals[4] * inv_s, vals[5] * inv_s, vals[6] * inv_s, vals[7] * inv_s));
  reinterpret_cast<uint2*>(dst_e4m3 + base)[t] = q8;
#else
  (void)src_bf16; (void)dst_e4m3; (void)dst_ue8m0; (void)num_blocks32;
#endif
}

// Coalesced HBM unpacker exercising pf_dequant_mxfp8_32_to_bf16_reg directly.
__global__ void __launch_bounds__(256)
pf_unpack_mxfp8_hbm_to_bf16_kernel(
    const uint8_t* __restrict__ src_e4m3,
    const uint8_t* __restrict__ src_ue8m0,
    bf* __restrict__ dst_bf16,
    uint64_t num_blocks32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint64_t blk = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
  if (blk >= num_blocks32) return;
  const uint64_t base = blk * 32ULL;
  uint32_t q_u32[8];
  const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(src_e4m3 + base) + 0);
  const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(src_e4m3 + base) + 1);
  q_u32[0] = q0.x; q_u32[1] = q0.y; q_u32[2] = q0.z; q_u32[3] = q0.w;
  q_u32[4] = q1.x; q_u32[5] = q1.y; q_u32[6] = q1.z; q_u32[7] = q1.w;
  const uint8_t sc = __ldg(src_ue8m0 + blk);
  uint32_t out_bf2[16];
  pf_dequant_mxfp8_32_to_bf16_reg(q_u32, sc, out_bf2);
  uint4* dp4 = reinterpret_cast<uint4*>(dst_bf16 + base);
  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    dp4[u] = make_uint4(
        out_bf2[u * 4 + 0], out_bf2[u * 4 + 1],
        out_bf2[u * 4 + 2], out_bf2[u * 4 + 3]);
  }
#else
  (void)src_e4m3; (void)src_ue8m0; (void)dst_bf16; (void)num_blocks32;
#endif
}

// ============================================================================
// In-Place E4M3 TriMul Output-Gate t2 Writer / Reader (post-sigmoid quantization invariant)
//   Stores contiguous post-sigmoid E4M3 values in [0, num_elems) and block-32
//   UE8M0 scales in [scale_off, scale_off + num_elems/32) directly inside the
//   existing BF16 t2 buffer (1.03125 B/elem <= 2.0 B/elem; ZERO extra alloc!).
// ============================================================================
__device__ __forceinline__ void mx_write_t2_gate_e4m3_inplace_block32(
    uint8_t* t2_buf, uint64_t num_elems, uint64_t blk32,
    const float (&vals)[8], int q_lane) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  float am = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(vals[i]));
  am = mx_quad_max(am);
  float inv_s = 0.0f;
  const uint8_t sc = mx_amax_to_ue8m0(am, inv_s);
  const uint64_t scale_off = t2_gate_inplace_scale_offset(num_elems);
  if (q_lane == 0) t2_buf[scale_off + blk32] = sc;
  const uint64_t base = blk32 * 32ULL;
  reinterpret_cast<uint2*>(t2_buf + base)[q_lane] = make_uint2(
      mx_pack_e4m3x4(vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s),
      mx_pack_e4m3x4(vals[4] * inv_s, vals[5] * inv_s, vals[6] * inv_s, vals[7] * inv_s));
#else
  (void)t2_buf; (void)num_elems; (void)blk32; (void)vals; (void)q_lane;
#endif
}

__device__ __forceinline__ void mx_read_t2_gate_e4m3_inplace_block32(
    const uint8_t* t2_buf, uint64_t num_elems, uint64_t blk32,
    uint32_t (&out_bf16x2)[16]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint64_t base = blk32 * 32ULL;
  const uint64_t scale_off = t2_gate_inplace_scale_offset(num_elems);
  uint32_t q_u32[8];
  const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(t2_buf + base) + 0);
  const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(t2_buf + base) + 1);
  q_u32[0] = q0.x; q_u32[1] = q0.y; q_u32[2] = q0.z; q_u32[3] = q0.w;
  q_u32[4] = q1.x; q_u32[5] = q1.y; q_u32[6] = q1.z; q_u32[7] = q1.w;
  const uint8_t sc = __ldg(t2_buf + scale_off + blk32);
  pf_dequant_mxfp8_32_to_bf16_reg(q_u32, sc, out_bf16x2);
#else
  (void)t2_buf; (void)num_elems; (void)blk32; (void)out_bf16x2;
#endif
}

__global__ void __launch_bounds__(256)
pf_t2_gate_write_inplace_e4m3_kernel(
    const bf* __restrict__ src_bf16,
    uint8_t* __restrict__ t2_buf,
    uint64_t num_elems,
    uint64_t num_blocks32,
    uint8_t apply_sigmoid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
  const uint64_t blk32 = tid >> 2;
  if (blk32 >= num_blocks32) return;
  const int t = static_cast<int>(threadIdx.x & 3u);
  const uint64_t base = blk32 * 32ULL;
  const uint4 vv = __ldg(reinterpret_cast<const uint4*>(src_bf16 + base) + t);
  const uint32_t pk[4] = {vv.x, vv.y, vv.z, vv.w};
  float vals[8];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float v0 = mx_bf16_lo(pk[i]);
    float v1 = mx_bf16_hi(pk[i]);
    if (apply_sigmoid) {
      v0 = mx_sigmoid_f32(v0);
      v1 = mx_sigmoid_f32(v1);
    }
    vals[i * 2 + 0] = v0;
    vals[i * 2 + 1] = v1;
  }
  mx_write_t2_gate_e4m3_inplace_block32(t2_buf, num_elems, blk32, vals, t);
#else
  (void)src_bf16; (void)t2_buf; (void)num_elems; (void)num_blocks32; (void)apply_sigmoid;
#endif
}

__global__ void __launch_bounds__(256)
pf_t2_gate_read_inplace_e4m3_to_bf16_kernel(
    const uint8_t* __restrict__ t2_buf,
    bf* __restrict__ dst_bf16,
    uint64_t num_elems,
    uint64_t num_blocks32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint64_t blk32 = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
  if (blk32 >= num_blocks32) return;
  uint32_t out_bf2[16];
  mx_read_t2_gate_e4m3_inplace_block32(t2_buf, num_elems, blk32, out_bf2);
  uint4* dp4 = reinterpret_cast<uint4*>(dst_bf16 + blk32 * 32ULL);
  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    dp4[u] = make_uint4(
        out_bf2[u * 4 + 0], out_bf2[u * 4 + 1],
        out_bf2[u * 4 + 2], out_bf2[u * 4 + 3]);
  }
#else
  (void)t2_buf; (void)dst_bf16; (void)num_elems; (void)num_blocks32;
#endif
}

// ============================================================================
// TIER FAST-EXACT 1A: Fused TriMul K1 Producer with Block-32 UE8M0 Scales
//   ZERO standalone quantize kernel! Computes Norm_in + left/right gated proj
//   + block-32 UE8M0+E4M3 output directly into mod-32 padded planes [C_MID, L, Lp32].
// ============================================================================
template <int C_Z, bool OUTGOING>
__device__ __forceinline__ void pf_mxfp8_trimul_k1_producer_impl(
    uint32_t c_mid,
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const uint8_t* __restrict__ w_lp_q,
    const uint8_t* __restrict__ w_lg_q,
    const uint8_t* __restrict__ w_rp_q,
    const uint8_t* __restrict__ w_rg_q,
    const uint8_t* __restrict__ sw_lp,
    const uint8_t* __restrict__ sw_lg,
    const uint8_t* __restrict__ sw_rp,
    const uint8_t* __restrict__ sw_rg,
    const float* __restrict__ b_lp,
    const float* __restrict__ b_lg,
    const float* __restrict__ b_rp,
    const float* __restrict__ b_rg,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d,
    uint8_t* __restrict__ out_a_q,
    uint8_t* __restrict__ out_b_q,
    uint8_t* __restrict__ out_sa_u8,
    uint8_t* __restrict__ out_sb_u8,
    uint32_t L, uint32_t Lp32,
    uint8_t norm_kind, uint8_t norm_has_scale, uint8_t norm_has_offset, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(C_Z >= 64 && C_Z <= 512 && (C_Z % 64) == 0,
                "C_Z must be a multiple of 64 in [64, 512]");
  constexpr int BM = 32;
  constexpr int kCk = C_Z / 16;          // uint4 E4M3 chunks/row (4..32)
  constexpr int kZBlocks = C_Z / 32;     // 2..16
  constexpr int kWStCk = 4;              // 64 bytes = 4 uint4 chunks for K=64 E4M3

  extern __shared__ __align__(512) uint8_t smem_raw[];
  uint4* sZ = reinterpret_cast<uint4*>(smem_raw);                    // 32 * C_Z <= 16 KiB
  uint4* sW = sZ + BM * kCk;                                         // 2 x 4 KiB = 8 KiB
  float* sTmp = reinterpret_cast<float*>(sW + 2 * 64 * kWStCk);      // [32, 32] FP32 = 4 KiB
  uint8_t* sSz = reinterpret_cast<uint8_t*>(sTmp + 32 * 32);         // [32, 16] UE8M0 <= 512 B
  uint8_t* sLive = sSz + 512;                                        // 32 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;              // 0..1 (16 k-tokens each)
  const int wn = warp & 3;               // 0..3 (16 channels of 64-ch strip)
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
  const int lm_bk = (lane >> 3) & 1;

  const uint32_t i = blockIdx.x;
  const uint32_t k0 = blockIdx.y * BM;
  const uint32_t n_k32_out = Lp32 >> 5;
  if (i >= L || c_mid < 64u || c_mid > 512u || (c_mid & 63u) != 0u) return;
  const bool live_i = (!seq_mask_u8) || (__ldg(seq_mask_u8 + i) != 0u);

  if (tid < BM) {
    const uint32_t kk = k0 + static_cast<uint32_t>(tid);
    uint8_t lv = (live_i && kk < L) ? 1u : 0u;
    if (lv && seq_mask_u8 && __ldg(seq_mask_u8 + kk) == 0u) lv = 0u;
    if (lv && pair_mask_2d) {
      const uint64_t ij = OUTGOING ? (static_cast<uint64_t>(i) * L + kk)
                                   : (static_cast<uint64_t>(kk) * L + i);
      if (__ldg(pair_mask_2d + ij) == 0u) lv = 0u;
    }
    sLive[tid] = lv;
  }
  __syncthreads();

  // Fused Norm_in + block-32 UE8M0 quantization of z_in -> sZ + sSz (0 spills for C_Z up to 512!).
  const float inv_cz = 1.0f / static_cast<float>(C_Z);
  constexpr int kU = C_Z / 32;
  for (int r = warp; r < BM; r += 8) {
    const uint32_t kk = k0 + static_cast<uint32_t>(r);
    const bool lv = (sLive[r] != 0u);
    const uint64_t tok = OUTGOING ? (static_cast<uint64_t>(i) * L + kk)
                                  : (static_cast<uint64_t>(kk) * L + i);
    float sum = 0.0f, sum_sq = 0.0f;
    if (lv && norm_kind != AFM_PF_NORM_IDENTITY) {
      for (int c = lane; c < C_Z; c += 32) {
        const float v = __bfloat162float(__ldg(z_in + tok * C_Z + c));
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
      }
    }
    float mu = 0.0f, rs = 0.0f;
    if (norm_kind == AFM_PF_NORM_IDENTITY) {
      rs = lv ? 1.0f : 0.0f;
    } else {
      mu = (norm_kind == AFM_PF_NORM_LN && lv) ? (mx_warp_sum(sum) * inv_cz) : 0.0f;
      float var = 0.0f;
      if (norm_kind == AFM_PF_NORM_LN && lv) {
        for (int c = lane; c < C_Z; c += 32) {
          const float d = __bfloat162float(__ldg(z_in + tok * C_Z + c)) - mu;
          var = fmaf(d, d, var);
        }
        var = mx_warp_sum(var) * inv_cz;
      } else if (lv) {
        var = mx_warp_sum(sum_sq) * inv_cz;
      }
      rs = lv ? rsqrtf(var + eps) : 0.0f;
    }
    for (int u = 0; u < kU; ++u) {
      const int c = u * 32 + lane;
      float y = 0.0f;
      if (lv) {
        const float gv = (norm_has_scale && ln_s && norm_kind != AFM_PF_NORM_IDENTITY) ? __ldg(ln_s + c) : 1.0f;
        const float bv = (norm_has_offset && ln_b && norm_kind == AFM_PF_NORM_LN) ? __ldg(ln_b + c) : 0.0f;
        y = (__bfloat162float(__ldg(z_in + tok * C_Z + c)) - mu) * rs * gv + bv;
      }
      const float am = mx_warp_max(fabsf(y));
      float inv_s = 0.0f;
      const uint8_t sc = mx_amax_to_ue8m0(am, inv_s);
      if (lane == 0) sSz[r * kZBlocks + u] = sc;
      const uint32_t q0 = mx_pack_e4m3x2(y * inv_s, 0.0f) & 0xffu;
      const uint32_t b1 = __shfl_down_sync(0xffffffffu, q0, 1);
      const uint32_t b2 = __shfl_down_sync(0xffffffffu, q0, 2);
      const uint32_t b3 = __shfl_down_sync(0xffffffffu, q0, 3);
      if ((lane & 3) == 0) {
        const uint32_t q4 = q0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        reinterpret_cast<uint32_t*>(&sZ[mx_swz<kCk>(r, u * 2 + (lane >> 4))])[(lane & 15) >> 2] = q4;
      }
    }
  }
  __syncthreads();

  auto issue_w64x64 = [&](const uint8_t* W, uint32_t n0, int k_off, int slot) {
    uint4* dst = sW + slot * 64 * kWStCk;
    for (int idx = tid; idx < 64 * kWStCk; idx += 256) {
      const int nr = idx / kWStCk;
      const int cc = idx & (kWStCk - 1);
      mx_cp_async16_nb(mx_smem_u32(&dst[mx_swz<kWStCk>(nr, cc)]),
                       reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0 + nr) * C_Z + k_off) + cc);
    }
    mx_cp_async_commit();
  };

  auto run_branch = [&](const uint8_t* wp, const uint8_t* wg,
                        const uint8_t* swp, const uint8_t* swg,
                        const float* bp, const float* bg,
                        uint8_t* dst_q, uint8_t* dst_su8) {
    const int r_lo = wm * 16 + g;
    const int r_hi = r_lo + 8;
    const bool lv_lo = (sLive[r_lo] != 0u);
    const bool lv_hi = (sLive[r_hi] != 0u);
    constexpr int kNK64 = C_Z / 64;

    for (uint32_t n0 = 0u; n0 < c_mid; n0 += 64u) {
      float acc_p[2][4] = {};
      float acc_g[2][4] = {};
      issue_w64x64(wp, n0, 0, 0);
      for (int kb = 0; kb < kNK64; ++kb) {
        mx_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb + 1 < kNK64) issue_w64x64(wp, n0, (kb + 1) * 64, st ^ 1);
        const uint4* sw = sW + st * 64 * kWStCk;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int k32 = kb * 2 + ks;
          uint32_t af[4], bf_f[4];
          mx_ldsm_x4(af, mx_smem_u32(&sZ[mx_swz<kCk>(wm * 16 + lm_r, k32 * 2 + lm_c)]));
          mx_ldsm_x4(bf_f, mx_smem_u32(&sw[mx_swz<kWStCk>(wn * 16 + lm_bn, ks * 2 + lm_bk)]));
          const uint32_t sfa = mx_pack_sfa_1x(
              sSz[r_lo * kZBlocks + k32], sSz[r_hi * kZBlocks + k32], t);
          const uint32_t sfb0 = mx_pack_sfb_1x(__ldg(swp + (n0 + wn * 16 + g) * kZBlocks + k32));
          const uint32_t sfb1 = mx_pack_sfb_1x(__ldg(swp + (n0 + wn * 16 + 8 + g) * kZBlocks + k32));
          mx_mma16832_mxfp8_ue8m0(acc_p[0], af, bf_f[0], bf_f[1], sfa, sfb0);
          mx_mma16832_mxfp8_ue8m0(acc_p[1], af, bf_f[2], bf_f[3], sfa, sfb1);
        }
      }
      __syncthreads();
      issue_w64x64(wg, n0, 0, 0);
      for (int kb = 0; kb < kNK64; ++kb) {
        mx_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb + 1 < kNK64) issue_w64x64(wg, n0, (kb + 1) * 64, st ^ 1);
        const uint4* sw = sW + st * 64 * kWStCk;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int k32 = kb * 2 + ks;
          uint32_t af[4], bf_f[4];
          mx_ldsm_x4(af, mx_smem_u32(&sZ[mx_swz<kCk>(wm * 16 + lm_r, k32 * 2 + lm_c)]));
          mx_ldsm_x4(bf_f, mx_smem_u32(&sw[mx_swz<kWStCk>(wn * 16 + lm_bn, ks * 2 + lm_bk)]));
          const uint32_t sfa = mx_pack_sfa_1x(
              sSz[r_lo * kZBlocks + k32], sSz[r_hi * kZBlocks + k32], t);
          const uint32_t sfb0 = mx_pack_sfb_1x(__ldg(swg + (n0 + wn * 16 + g) * kZBlocks + k32));
          const uint32_t sfb1 = mx_pack_sfb_1x(__ldg(swg + (n0 + wn * 16 + 8 + g) * kZBlocks + k32));
          mx_mma16832_mxfp8_ue8m0(acc_g[0], af, bf_f[0], bf_f[1], sfa, sfb0);
          mx_mma16832_mxfp8_ue8m0(acc_g[1], af, bf_f[2], bf_f[3], sfa, sfb1);
        }
      }
      #pragma unroll
      for (int ch_half = 0; ch_half < 2; ++ch_half) {
        if ((wn >> 1) == ch_half) {
          const int ch_base = (wn & 1) * 16;
          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int cl = ch_base + sub * 8 + 2 * t;
            const uint32_t gch = n0 + static_cast<uint32_t>(ch_half * 32 + cl);
            const float2 vbp = bp ? __ldg(reinterpret_cast<const float2*>(bp + gch)) : make_float2(0.f, 0.f);
            const float2 vbg = bg ? __ldg(reinterpret_cast<const float2*>(bg + gch)) : make_float2(0.f, 0.f);
            sTmp[(cl + 0) * 32 + r_lo] = lv_lo ? ((acc_p[sub][0] + vbp.x) * mx_sigmoid_f32(acc_g[sub][0] + vbg.x)) : 0.f;
            sTmp[(cl + 1) * 32 + r_lo] = lv_lo ? ((acc_p[sub][1] + vbp.y) * mx_sigmoid_f32(acc_g[sub][1] + vbg.y)) : 0.f;
            sTmp[(cl + 0) * 32 + r_hi] = lv_hi ? ((acc_p[sub][2] + vbp.x) * mx_sigmoid_f32(acc_g[sub][2] + vbg.x)) : 0.f;
            sTmp[(cl + 1) * 32 + r_hi] = lv_hi ? ((acc_p[sub][3] + vbp.y) * mx_sigmoid_f32(acc_g[sub][3] + vbg.y)) : 0.f;
          }
        }
        __syncthreads();
        for (int cl = warp; cl < 32; cl += 8) {
          const uint32_t gch = n0 + static_cast<uint32_t>(ch_half * 32 + cl);
          const float v = sTmp[cl * 32 + lane];
          const float am = mx_warp_max(fabsf(v));
          float inv_s = 0.0f;
          const uint8_t sc = mx_amax_to_ue8m0(am, inv_s);
          if (lane == 0) {
            dst_su8[(static_cast<uint64_t>(gch) * L + i) * n_k32_out + blockIdx.y] = sc;
          }
          const uint8_t q = static_cast<uint8_t>(mx_pack_e4m3x2(v * inv_s, 0.0f) & 0xffu);
          dst_q[(static_cast<uint64_t>(gch) * L + i) * Lp32 + k0 + lane] = q;
        }
        __syncthreads();
      }
    }
  };

  run_branch(w_lp_q, w_lg_q, sw_lp, sw_lg, b_lp, b_lg, out_a_q, out_sa_u8);
  run_branch(w_rp_q, w_rg_q, sw_rp, sw_rg, b_rp, b_rg, out_b_q, out_sb_u8);
#else
  (void)c_mid; (void)z_in; (void)ln_s; (void)ln_b;
  (void)w_lp_q; (void)w_lg_q; (void)w_rp_q; (void)w_rg_q;
  (void)sw_lp; (void)sw_lg; (void)sw_rp; (void)sw_rg;
  (void)b_lp; (void)b_lg; (void)b_rp; (void)b_rg;
  (void)seq_mask_u8; (void)pair_mask_2d;
  (void)out_a_q; (void)out_b_q; (void)out_sa_u8; (void)out_sb_u8;
  (void)L; (void)Lp32; (void)norm_kind; (void)norm_has_scale; (void)norm_has_offset; (void)eps;
#endif
}

template <int C_Z, bool OUTGOING>
__global__ void __launch_bounds__(256, 2)
pf_mxfp8_trimul_k1_producer_dyn_kernel(
    uint32_t c_mid,
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const uint8_t* __restrict__ w_lp_q,
    const uint8_t* __restrict__ w_lg_q,
    const uint8_t* __restrict__ w_rp_q,
    const uint8_t* __restrict__ w_rg_q,
    const uint8_t* __restrict__ sw_lp,
    const uint8_t* __restrict__ sw_lg,
    const uint8_t* __restrict__ sw_rp,
    const uint8_t* __restrict__ sw_rg,
    const float* __restrict__ b_lp,
    const float* __restrict__ b_lg,
    const float* __restrict__ b_rp,
    const float* __restrict__ b_rg,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d,
    uint8_t* __restrict__ out_a_q,
    uint8_t* __restrict__ out_b_q,
    uint8_t* __restrict__ out_sa_u8,
    uint8_t* __restrict__ out_sb_u8,
    uint32_t L, uint32_t Lp32,
    uint8_t norm_kind, uint8_t norm_has_scale, uint8_t norm_has_offset, float eps) {
  pf_mxfp8_trimul_k1_producer_impl<C_Z, OUTGOING>(
      c_mid, z_in, ln_s, ln_b,
      w_lp_q, w_lg_q, w_rp_q, w_rg_q,
      sw_lp, sw_lg, sw_rp, sw_rg,
      b_lp, b_lg, b_rp, b_rg,
      seq_mask_u8, pair_mask_2d,
      out_a_q, out_b_q, out_sa_u8, out_sb_u8,
      L, Lp32, norm_kind, norm_has_scale, norm_has_offset, eps);
}

template <int C_MID, int C_Z, bool OUTGOING>
__global__ void __launch_bounds__(256, 2)
pf_mxfp8_trimul_k1_producer_kernel(
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const uint8_t* __restrict__ w_lp_q,
    const uint8_t* __restrict__ w_lg_q,
    const uint8_t* __restrict__ w_rp_q,
    const uint8_t* __restrict__ w_rg_q,
    const uint8_t* __restrict__ sw_lp,
    const uint8_t* __restrict__ sw_lg,
    const uint8_t* __restrict__ sw_rp,
    const uint8_t* __restrict__ sw_rg,
    const float* __restrict__ b_lp,
    const float* __restrict__ b_lg,
    const float* __restrict__ b_rp,
    const float* __restrict__ b_rg,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d,
    uint8_t* __restrict__ out_a_q,
    uint8_t* __restrict__ out_b_q,
    uint8_t* __restrict__ out_sa_u8,
    uint8_t* __restrict__ out_sb_u8,
    uint32_t L, uint32_t Lp32,
    uint8_t norm_kind, uint8_t norm_has_scale, uint8_t norm_has_offset, float eps) {
  static_assert(C_MID >= 64 && C_MID <= 512 && (C_MID % 64) == 0,
                "C_MID must be a multiple of 64 in [64, 512]");
  pf_mxfp8_trimul_k1_producer_impl<C_Z, OUTGOING>(
      static_cast<uint32_t>(C_MID), z_in, ln_s, ln_b,
      w_lp_q, w_lg_q, w_rp_q, w_rg_q,
      sw_lp, sw_lg, sw_rp, sw_rg,
      b_lp, b_lg, b_rp, b_rg,
      seq_mask_u8, pair_mask_2d,
      out_a_q, out_b_q, out_sa_u8, out_sb_u8,
      L, Lp32, norm_kind, norm_has_scale, norm_has_offset, eps);
}

// ============================================================================
// TIER FAST-EXACT 1B: Hardware MXFP8 -> FP32 TriMul Contraction (500 TF)
//   BM=128, BN=128, BK=64, STAGES=2 (33 KiB SMEM <= 48 KiB), FP32 accum, BF16 res.
// ============================================================================
template <int C_MID>
__global__ void __launch_bounds__(256, 2)
pf_mxfp8_trimul_contraction_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ b_q,
    const uint8_t* __restrict__ s_a_u8,
    const uint8_t* __restrict__ s_b_u8,
    const bf* __restrict__ residual_bf16,
    bf* __restrict__ out_bf16,
    uint32_t L, uint32_t Lp32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(C_MID >= 64 && C_MID <= 512 && (C_MID % 64) == 0,
                "C_MID must be a multiple of 64 in [64, 512]");
  constexpr int BM = 128, BN = 128, BK = 64, kCk = 4, STAGES = 2;

  extern __shared__ __align__(512) uint8_t smem_raw[];
  uint4* sA = reinterpret_cast<uint4*>(smem_raw);                    // 2 x 8 KiB = 16 KiB
  uint4* sB = sA + STAGES * BM * kCk;                                // 2 x 8 KiB = 16 KiB
  uint16_t* sSa = reinterpret_cast<uint16_t*>(sB + STAGES * BN * kCk); // 2 x 128 x 2 B = 512 B
  uint16_t* sSb = sSa + STAGES * BM;                                 // 2 x 128 x 2 B = 512 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;              // 0..3 (32 rows each)
  const int wn = warp & 1;               // 0..1 (64 cols each)
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
  const int lm_bk = (lane >> 3) & 1;

  const uint32_t m0 = blockIdx.y * BM;
  const uint32_t n0 = blockIdx.x * BN;
  const uint32_t ch = blockIdx.z;
  const uint32_t n_k32 = Lp32 >> 5;
  // Support ANY mod-32 padded plane stride (including odd n_k32 like L=200 -> Lp32=224!).
  const uint32_t n_k64 = (Lp32 + 63u) >> 6;

  const uint8_t* Ap = a_q + static_cast<uint64_t>(ch) * L * Lp32;
  const uint8_t* Bp = b_q + static_cast<uint64_t>(ch) * L * Lp32;
  const uint8_t* sAp = s_a_u8 + static_cast<uint64_t>(ch) * L * n_k32;
  const uint8_t* sBp = s_b_u8 + static_cast<uint64_t>(ch) * L * n_k32;

  auto issue_k = [&](uint32_t step, int slot) {
    const uint32_t k0 = step * BK;
    const uint32_t ks0 = step * 2u;
    uint4* sa = sA + slot * BM * kCk;
    uint4* sb = sB + slot * BN * kCk;
    uint16_t* ssa = sSa + slot * BM;
    uint16_t* ssb = sSb + slot * BN;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 2;
      const int c16 = idx & 3;
      const uint32_t gm = m0 + static_cast<uint32_t>(r);
      const uint32_t gn = n0 + static_cast<uint32_t>(r);
      const uint32_t gk = k0 + static_cast<uint32_t>(c16 * 16);
      const bool a_ok = (gm < L && gk < Lp32);
      const bool b_ok = (gn < L && gk < Lp32);
      // Pass base pointer when src-size == 0 so sanitizers never flag OOB src addresses.
      mx_cp_async16(mx_smem_u32(&sa[mx_swz<kCk>(r, c16)]),
                    a_ok ? (Ap + static_cast<uint64_t>(gm) * Lp32 + gk) : Ap,
                    a_ok ? 16u : 0u);
      mx_cp_async16(mx_smem_u32(&sb[mx_swz<kCk>(r, c16)]),
                    b_ok ? (Bp + static_cast<uint64_t>(gn) * Lp32 + gk) : Bp,
                    b_ok ? 16u : 0u);
    }
    if (tid < BM) {
      const uint32_t gm = m0 + static_cast<uint32_t>(tid);
      const uint32_t gn = n0 + static_cast<uint32_t>(tid);
      // Byte-safe scale loads prevent misaligned uint16_t faults when n_k32 is odd!
      const uint8_t sa0 = (gm < L && ks0 < n_k32) ? __ldg(sAp + static_cast<uint64_t>(gm) * n_k32 + ks0) : 127u;
      const uint8_t sa1 = (gm < L && (ks0 + 1u) < n_k32) ? __ldg(sAp + static_cast<uint64_t>(gm) * n_k32 + ks0 + 1u) : 127u;
      const uint8_t sb0 = (gn < L && ks0 < n_k32) ? __ldg(sBp + static_cast<uint64_t>(gn) * n_k32 + ks0) : 127u;
      const uint8_t sb1 = (gn < L && (ks0 + 1u) < n_k32) ? __ldg(sBp + static_cast<uint64_t>(gn) * n_k32 + ks0 + 1u) : 127u;
      ssa[tid] = static_cast<uint16_t>(sa0) | (static_cast<uint16_t>(sa1) << 8);
      ssb[tid] = static_cast<uint16_t>(sb0) | (static_cast<uint16_t>(sb1) << 8);
    }
    mx_cp_async_commit();
  };

  float acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;
    }
  }

  if (n_k64 > 0u) issue_k(0u, 0);
  for (uint32_t step = 0u; step < n_k64; ++step) {
    mx_cp_async_wait<0>();
    __syncthreads();
    const int st = static_cast<int>(step & 1u);
    if (step + 1u < n_k64) issue_k(step + 1u, st ^ 1);
    const uint4* sa = sA + st * BM * kCk;
    const uint4* sb = sB + st * BN * kCk;
    const uint16_t* ssa = sSa + st * BM;
    const uint16_t* ssb = sSb + st * BN;

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af0[4], af1[4];
      mx_ldsm_x4(af0, mx_smem_u32(&sa[mx_swz<kCk>(wm * 32 + 0 + lm_r, ks * 2 + lm_c)]));
      mx_ldsm_x4(af1, mx_smem_u32(&sa[mx_swz<kCk>(wm * 32 + 16 + lm_r, ks * 2 + lm_c)]));
      const uint32_t sfa0 = mx_pack_sfa_u32_byte(ssa[wm * 32 + 0 + g], ssa[wm * 32 + 8 + g], ks, t);
      const uint32_t sfa1 = mx_pack_sfa_u32_byte(ssa[wm * 32 + 16 + g], ssa[wm * 32 + 24 + g], ks, t);
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bf_f[4];
        mx_ldsm_x4(bf_f, mx_smem_u32(&sb[mx_swz<kCk>(wn * 64 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
        const uint32_t sfb0 = mx_pack_sfb_u32_byte(ssb[wn * 64 + np * 16 + 0 + g], ks);
        const uint32_t sfb1 = mx_pack_sfb_u32_byte(ssb[wn * 64 + np * 16 + 8 + g], ks);
        mx_mma16832_mxfp8_ue8m0(acc[0][np * 2 + 0], af0, bf_f[0], bf_f[1], sfa0, sfb0);
        mx_mma16832_mxfp8_ue8m0(acc[0][np * 2 + 1], af0, bf_f[2], bf_f[3], sfa0, sfb1);
        mx_mma16832_mxfp8_ue8m0(acc[1][np * 2 + 0], af1, bf_f[0], bf_f[1], sfa1, sfb0);
        mx_mma16832_mxfp8_ue8m0(acc[1][np * 2 + 1], af1, bf_f[2], bf_f[3], sfa1, sfb1);
      }
    }
  }

  bf* dst = out_bf16 + static_cast<uint64_t>(ch) * L * L;
  const bf* res = residual_bf16 ? (residual_bf16 + static_cast<uint64_t>(ch) * L * L) : nullptr;
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const uint32_t rlo = m0 + static_cast<uint32_t>(wm * 32 + mi * 16 + g);
    const uint32_t rhi = rlo + 8u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t c0 = n0 + static_cast<uint32_t>(wn * 64 + j * 8 + 2 * t);
      if (c0 < L) {
        if (rlo < L) {
          float v0 = acc[mi][j][0], v1 = acc[mi][j][1];
          if (res) {
            v0 += __bfloat162float(res[static_cast<uint64_t>(rlo) * L + c0]);
            if (c0 + 1u < L) v1 += __bfloat162float(res[static_cast<uint64_t>(rlo) * L + c0 + 1u]);
          }
          dst[static_cast<uint64_t>(rlo) * L + c0] = __float2bfloat16_rn(v0);
          if (c0 + 1u < L) dst[static_cast<uint64_t>(rlo) * L + c0 + 1u] = __float2bfloat16_rn(v1);
        }
        if (rhi < L) {
          float v2 = acc[mi][j][2], v3 = acc[mi][j][3];
          if (res) {
            v2 += __bfloat162float(res[static_cast<uint64_t>(rhi) * L + c0]);
            if (c0 + 1u < L) v3 += __bfloat162float(res[static_cast<uint64_t>(rhi) * L + c0 + 1u]);
          }
          dst[static_cast<uint64_t>(rhi) * L + c0] = __float2bfloat16_rn(v2);
          if (c0 + 1u < L) dst[static_cast<uint64_t>(rhi) * L + c0 + 1u] = __float2bfloat16_rn(v3);
        }
      }
    }
  }
#else
  (void)a_q; (void)b_q; (void)s_a_u8; (void)s_b_u8;
  (void)residual_bf16; (void)out_bf16; (void)L; (void)Lp32;
#endif
}

// ============================================================================
// TIER FAST-EXACT 2 & Target A (Diffusion FFW):
//   Hardware MXFP8 SwiGLU with PURE FP32 Cross-Slab Accumulation!
//   - Fixes P0.5 accuracy bug (768 compounding BF16 roundings -> 1 round at end!)
//   - Aliased sWa+sWb / sWo[2] = 8 KiB, 512-byte SMEM base align, <= 28 KiB SMEM
//   - BM=64 (4x2 warps) for C<=128, BM=32 (2x4) for 128<C<=512, BM=16 (1x8) for 512<C<=1024
//   - Guarantees <= 64 FP32 accumulator regs/thread (0 B spills at 2 CTAs/SM!)
// ============================================================================
template <int C_VAL, bool ALLOW_ADALN_OG,
          int BM_OVERRIDE = 0, int NTHREADS_OVERRIDE = 256>
__device__ __forceinline__ void pf_mxfp8_swiglu_body(
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const bf* __restrict__ g_c,
    const float* __restrict__ g_c_bias,
    const bf* __restrict__ b_c,
    const uint8_t* __restrict__ w_a_q,
    const uint8_t* __restrict__ w_b_q,
    const uint8_t* __restrict__ w_out_q,
    const uint8_t* __restrict__ sw_a,
    const uint8_t* __restrict__ sw_b,
    const uint8_t* __restrict__ sw_out,
    const bf* __restrict__ og,
    const float* __restrict__ og_b,
    bf* __restrict__ z_out,
    uint32_t num_tokens, uint32_t H,
    uint8_t norm_kind, uint8_t norm_has_scale, uint8_t norm_has_offset,
    uint8_t add_res, uint8_t has_adaln, uint8_t adaln_is_per_token,
    uint8_t adaln_pre_sigmoid, uint8_t og_is_per_token, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(C_VAL >= 64 && C_VAL <= 1024 && (C_VAL % 64) == 0,
                "C_VAL must be a multiple of 64 in [64, 1024]");
  constexpr int BH = 64;
  constexpr int BM = (BM_OVERRIDE > 0) ? BM_OVERRIDE
                                       : ((C_VAL <= 128) ? 64 : ((C_VAL <= 512) ? 32 : 16));
  constexpr int kThreads = NTHREADS_OVERRIDE;
  static_assert(kThreads == 256 || kThreads == 512, "kThreads must be 256 or 512");
  constexpr int kWarps = kThreads / 32;
  constexpr int WARP_M = BM / 16;          // 4, 2, or 1
  constexpr int WARP_N = kWarps / WARP_M;  // 2, 4, or 8
  static_assert(WARP_M * WARP_N == kWarps && (WARP_N & (WARP_N - 1)) == 0 && WARP_N <= 8,
                "Invalid warp grid for pf_mxfp8_swiglu_body");
  constexpr int kN8PerStrip = 64 / (WARP_N * 8);  // 4, 2, or 1
  constexpr int kWarpsPerHalf = 4 / kN8PerStrip;  // 1, 2, or 4
  constexpr int kCk = C_VAL / 16;
  constexpr int kZBlocks = C_VAL / 32;
  constexpr int kHCk = BH / 16;            // 4
  constexpr int kNStrips = C_VAL / 64;

  extern __shared__ __align__(512) uint8_t smem_raw[];
  uint4* sX = reinterpret_cast<uint4*>(smem_raw);                    // BM * C_VAL
  // Disjoint lifetimes: sWa+sWb (8 KiB) aliased with double-buffered sWo[2] (8 KiB)!
  uint4* sW_union = sX + BM * kCk;
  uint4* sWa = sW_union;                                             // 4 KiB
  uint4* sWb = sW_union + BH * kHCk;                                 // 4 KiB
  uint4* sWo = sW_union;                                             // 2 x 4 KiB = 8 KiB
  uint4* sH = sW_union + 2 * 64 * kHCk;                              // BM * 64
  uint8_t* sSx = reinterpret_cast<uint8_t*>(sH + BM * kHCk);         // BM * (C_VAL/32)
  uint8_t* sSh = sSx + BM * kZBlocks;                                // BM * 2
  float* sAmTmp = reinterpret_cast<float*>(sWa);                     // BM * WARP_N floats (<= 1 KiB, dead sWa)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = (WARP_M == 1) ? 0 : (warp / WARP_N);
  const int wn = (WARP_M == 1) ? warp : (warp & (WARP_N - 1));
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
  const int lm_bk = (lane >> 3) & 1;

  const uint32_t tok0 = blockIdx.x * BM;
  const float inv_cz = 1.0f / static_cast<float>(C_VAL);
  constexpr int kU = C_VAL / 32;

  // 1) Load z_in -> Norm (+ optional fused AdaLN) -> block-32 UE8M0 quant into sX + sSx.
  for (int r = warp; r < BM; r += kWarps) {
    const uint32_t tok = tok0 + static_cast<uint32_t>(r);
    const bool lv = (tok < num_tokens);
    float sum = 0.0f, sum_sq = 0.0f;
    if (lv && norm_kind != AFM_PF_NORM_IDENTITY) {
      for (int c = lane; c < C_VAL; c += 32) {
        const float v = __bfloat162float(__ldg(z_in + static_cast<uint64_t>(tok) * C_VAL + c));
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
      }
    }
    float mu = 0.0f, rs = 0.0f;
    if (norm_kind == AFM_PF_NORM_IDENTITY) {
      rs = lv ? 1.0f : 0.0f;
    } else {
      mu = (norm_kind == AFM_PF_NORM_LN && lv) ? (mx_warp_sum(sum) * inv_cz) : 0.0f;
      float var = 0.0f;
      if (norm_kind == AFM_PF_NORM_LN && lv) {
        for (int c = lane; c < C_VAL; c += 32) {
          const float d = __bfloat162float(__ldg(z_in + static_cast<uint64_t>(tok) * C_VAL + c)) - mu;
          var = fmaf(d, d, var);
        }
        var = mx_warp_sum(var) * inv_cz;
      } else if (lv) {
        var = mx_warp_sum(sum_sq) * inv_cz;
      }
      rs = lv ? rsqrtf(var + eps) : 0.0f;
    }
    for (int u = 0; u < kU; ++u) {
      const int c = u * 32 + lane;
      float y = 0.0f;
      if (lv) {
        const float gv = (norm_has_scale && ln_s && norm_kind != AFM_PF_NORM_IDENTITY) ? __ldg(ln_s + c) : 1.0f;
        const float bv = (norm_has_offset && ln_b && norm_kind == AFM_PF_NORM_LN) ? __ldg(ln_b + c) : 0.0f;
        y = (__bfloat162float(__ldg(z_in + static_cast<uint64_t>(tok) * C_VAL + c)) - mu) * rs * gv + bv;
        if constexpr (ALLOW_ADALN_OG) {
          if (has_adaln && g_c && b_c) {
            const uint64_t m_off = adaln_is_per_token
                ? (static_cast<uint64_t>(tok) * C_VAL + static_cast<uint64_t>(c))
                : static_cast<uint64_t>(c);
            float g_val = __bfloat162float(__ldg(g_c + m_off));
            if (!adaln_pre_sigmoid) {
              g_val = mx_sigmoid_f32(g_val + (g_c_bias ? __ldg(g_c_bias + c) : 0.0f));
            }
            const float b_val = __bfloat162float(__ldg(b_c + m_off));
            y = fmaf(g_val, y, b_val);
          }
        }
      }
      const float am = mx_warp_max(fabsf(y));
      float inv_s = 0.0f;
      const uint8_t sc = mx_amax_to_ue8m0(am, inv_s);
      if (lane == 0) sSx[r * kZBlocks + u] = sc;
      const uint32_t q0 = mx_pack_e4m3x2(y * inv_s, 0.0f) & 0xffu;
      const uint32_t b1 = __shfl_down_sync(0xffffffffu, q0, 1);
      const uint32_t b2 = __shfl_down_sync(0xffffffffu, q0, 2);
      const uint32_t b3 = __shfl_down_sync(0xffffffffu, q0, 3);
      if ((lane & 3) == 0) {
        const uint32_t q4 = q0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        reinterpret_cast<uint32_t*>(&sX[mx_swz<kCk>(r, u * 2 + (lane >> 4))])[(lane & 15) >> 2] = q4;
      }
    }
  }
  __syncthreads();

  const int r_lo = wm * 16 + g;
  const int r_hi = r_lo + 8;
  const uint32_t n_h_blk = H >> 5;  // H / 32

  // PURE FP32 cross-slab accumulator (<= 64 regs/thread -> ZERO spills, 1 BF16 round at end!).
  float acc_y[kNStrips][kN8PerStrip][4];
  #pragma unroll
  for (int ns = 0; ns < kNStrips; ++ns) {
    #pragma unroll
    for (int u = 0; u < kN8PerStrip; ++u) {
      acc_y[ns][u][0] = acc_y[ns][u][1] = acc_y[ns][u][2] = acc_y[ns][u][3] = 0.0f;
    }
  }

  for (uint32_t h0 = 0u; h0 < H; h0 += BH) {
    float acc_a[kN8PerStrip][4] = {};
    float acc_b[kN8PerStrip][4] = {};
    constexpr int kNK64 = C_VAL / 64;
    for (int kb = 0; kb < kNK64; ++kb) {
      if constexpr (kThreads == 512) {
        constexpr int kTotW = 64 * kHCk;
        if (tid < kTotW) {
          const int nr = tid / kHCk;
          const int cc = tid & (kHCk - 1);
          mx_cp_async16_nb(mx_smem_u32(&sWa[mx_swz<kHCk>(nr, cc)]),
                           reinterpret_cast<const uint4*>(w_a_q + static_cast<uint64_t>(h0 + nr) * C_VAL + kb * 64) + cc);
        } else {
          const int idx = tid - kTotW;
          const int nr = idx / kHCk;
          const int cc = idx & (kHCk - 1);
          mx_cp_async16_nb(mx_smem_u32(&sWb[mx_swz<kHCk>(nr, cc)]),
                           reinterpret_cast<const uint4*>(w_b_q + static_cast<uint64_t>(h0 + nr) * C_VAL + kb * 64) + cc);
        }
      } else {
        for (int idx = tid; idx < 64 * kHCk; idx += kThreads) {
          const int nr = idx / kHCk;
          const int cc = idx & (kHCk - 1);
          mx_cp_async16_nb(mx_smem_u32(&sWa[mx_swz<kHCk>(nr, cc)]),
                           reinterpret_cast<const uint4*>(w_a_q + static_cast<uint64_t>(h0 + nr) * C_VAL + kb * 64) + cc);
          mx_cp_async16_nb(mx_smem_u32(&sWb[mx_swz<kHCk>(nr, cc)]),
                           reinterpret_cast<const uint4*>(w_b_q + static_cast<uint64_t>(h0 + nr) * C_VAL + kb * 64) + cc);
        }
      }
      mx_cp_async_commit();
      mx_cp_async_wait<0>();
      __syncthreads();
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k32 = kb * 2 + ks;
        uint32_t af[4];
        mx_ldsm_x4(af, mx_smem_u32(&sX[mx_swz<kCk>(wm * 16 + lm_r, k32 * 2 + lm_c)]));
        const uint32_t sfa = mx_pack_sfa_1x(
            sSx[r_lo * kZBlocks + k32], sSx[r_hi * kZBlocks + k32], t);
        if constexpr (kN8PerStrip == 1) {
          uint32_t ba[2], bb[2];
          mx_ldsm_x2(ba, mx_smem_u32(&sWa[mx_swz<kHCk>(wn * 8 + (lane & 7), ks * 2 + ((lane >> 3) & 1))]));
          mx_ldsm_x2(bb, mx_smem_u32(&sWb[mx_swz<kHCk>(wn * 8 + (lane & 7), ks * 2 + ((lane >> 3) & 1))]));
          const uint32_t h_r0 = h0 + static_cast<uint32_t>(wn * 8 + g);
          mx_mma16832_mxfp8_ue8m0(acc_a[0], af, ba[0], ba[1], sfa,
                                  mx_pack_sfb_1x(__ldg(sw_a + h_r0 * kZBlocks + k32)));
          mx_mma16832_mxfp8_ue8m0(acc_b[0], af, bb[0], bb[1], sfa,
                                  mx_pack_sfb_1x(__ldg(sw_b + h_r0 * kZBlocks + k32)));
        } else {
          constexpr int kNp = kN8PerStrip / 2;
          #pragma unroll
          for (int np = 0; np < kNp; ++np) {
            uint32_t ba[4], bb[4];
            const int row_b = wn * (kN8PerStrip * 8) + np * 16;
            mx_ldsm_x4(ba, mx_smem_u32(&sWa[mx_swz<kHCk>(row_b + lm_bn, ks * 2 + lm_bk)]));
            mx_ldsm_x4(bb, mx_smem_u32(&sWb[mx_swz<kHCk>(row_b + lm_bn, ks * 2 + lm_bk)]));
            const uint32_t h_r0 = h0 + static_cast<uint32_t>(row_b + g);
            const uint32_t h_r1 = h_r0 + 8u;
            mx_mma16832_mxfp8_ue8m0(acc_a[np * 2 + 0], af, ba[0], ba[1], sfa,
                                    mx_pack_sfb_1x(__ldg(sw_a + h_r0 * kZBlocks + k32)));
            mx_mma16832_mxfp8_ue8m0(acc_a[np * 2 + 1], af, ba[2], ba[3], sfa,
                                    mx_pack_sfb_1x(__ldg(sw_a + h_r1 * kZBlocks + k32)));
            mx_mma16832_mxfp8_ue8m0(acc_b[np * 2 + 0], af, bb[0], bb[1], sfa,
                                    mx_pack_sfb_1x(__ldg(sw_b + h_r0 * kZBlocks + k32)));
            mx_mma16832_mxfp8_ue8m0(acc_b[np * 2 + 1], af, bb[2], bb[3], sfa,
                                    mx_pack_sfb_1x(__ldg(sw_b + h_r1 * kZBlocks + k32)));
          }
        }
      }
      __syncthreads();
    }

    // FP32 SiLU(a) * b + exact block-32 UE8M0 quantization into sH[BM, 64] + sSh[BM, 2].
    float am_lo = 0.0f, am_hi = 0.0f;
    float y_lo[kN8PerStrip * 2], y_hi[kN8PerStrip * 2];
    #pragma unroll
    for (int j = 0; j < kN8PerStrip; ++j) {
      y_lo[j * 2 + 0] = mx_silu_f32(acc_a[j][0]) * acc_b[j][0];
      y_lo[j * 2 + 1] = mx_silu_f32(acc_a[j][1]) * acc_b[j][1];
      y_hi[j * 2 + 0] = mx_silu_f32(acc_a[j][2]) * acc_b[j][2];
      y_hi[j * 2 + 1] = mx_silu_f32(acc_a[j][3]) * acc_b[j][3];
      am_lo = fmaxf(am_lo, fmaxf(fabsf(y_lo[j * 2 + 0]), fabsf(y_lo[j * 2 + 1])));
      am_hi = fmaxf(am_hi, fmaxf(fabsf(y_hi[j * 2 + 0]), fabsf(y_hi[j * 2 + 1])));
    }
    am_lo = mx_quad_max(am_lo);
    am_hi = mx_quad_max(am_hi);
    const int half = (wn * kN8PerStrip) >> 2;  // 0 for cols 0..31, 1 for cols 32..63
    if constexpr (kWarpsPerHalf > 1) {
      if (t == 0) {
        sAmTmp[r_lo * WARP_N + wn] = am_lo;
        sAmTmp[r_hi * WARP_N + wn] = am_hi;
      }
      __syncthreads();
      float ml = 0.0f, mh = 0.0f;
      #pragma unroll
      for (int w_i = 0; w_i < kWarpsPerHalf; ++w_i) {
        ml = fmaxf(ml, sAmTmp[r_lo * WARP_N + half * kWarpsPerHalf + w_i]);
        mh = fmaxf(mh, sAmTmp[r_hi * WARP_N + half * kWarpsPerHalf + w_i]);
      }
      am_lo = ml;
      am_hi = mh;
    }
    float inv_hl = 0.0f, inv_hh = 0.0f;
    const uint8_t sh_lo = mx_amax_to_ue8m0(am_lo, inv_hl);
    const uint8_t sh_hi = mx_amax_to_ue8m0(am_hi, inv_hh);
    if ((wn & (kWarpsPerHalf - 1)) == 0 && t == 0) {
      sSh[r_lo * 2 + half] = sh_lo;
      sSh[r_hi * 2 + half] = sh_hi;
    }
    #pragma unroll
    for (int j = 0; j < kN8PerStrip; ++j) {
      const int c_off = wn * (kN8PerStrip * 8) + j * 8 + 2 * t;
      const uint16_t ql = static_cast<uint16_t>(mx_pack_e4m3x2(y_lo[j * 2 + 0] * inv_hl, y_lo[j * 2 + 1] * inv_hl));
      const uint16_t qh = static_cast<uint16_t>(mx_pack_e4m3x2(y_hi[j * 2 + 0] * inv_hh, y_hi[j * 2 + 1] * inv_hh));
      reinterpret_cast<uint16_t*>(&sH[mx_swz<kHCk>(r_lo, c_off >> 4)])[(c_off & 15) >> 1] = ql;
      reinterpret_cast<uint16_t*>(&sH[mx_swz<kHCk>(r_hi, c_off >> 4)])[(c_off & 15) >> 1] = qh;
    }
    __syncthreads();

    // GEMM2: stream W_out[64, 64] tiles across C_VAL in strips of 64 (pure FP32 accumulate!).
    const uint32_t h_blk0 = h0 >> 5;
    for (int n0 = 0; n0 < C_VAL; n0 += 64) {
      const int n_grp = n0 >> 6;
      const int slot = n_grp & 1;
      uint4* swo = sWo + slot * 64 * kHCk;
      for (int idx = tid; idx < 64 * kHCk; idx += kThreads) {
        const int nr = idx / kHCk;
        const int cc = idx & (kHCk - 1);
        mx_cp_async16_nb(mx_smem_u32(&swo[mx_swz<kHCk>(nr, cc)]),
                         reinterpret_cast<const uint4*>(w_out_q + static_cast<uint64_t>(n0 + nr) * H + h0) + cc);
      }
      mx_cp_async_commit();
      mx_cp_async_wait<0>();
      __syncthreads();

      const int wn_cols = wn * (kN8PerStrip * 8);
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af[4];
        mx_ldsm_x4(af, mx_smem_u32(&sH[mx_swz<kHCk>(wm * 16 + lm_r, ks * 2 + lm_c)]));
        const uint32_t sfa = mx_pack_sfa_1x(sSh[r_lo * 2 + ks], sSh[r_hi * 2 + ks], t);
        if constexpr (kN8PerStrip == 1) {
          uint32_t bo[2];
          mx_ldsm_x2(bo, mx_smem_u32(&swo[mx_swz<kHCk>(wn_cols + (lane & 7), ks * 2 + ((lane >> 3) & 1))]));
          const uint32_t or0 = static_cast<uint32_t>(n0 + wn_cols + g);
          mx_mma16832_mxfp8_ue8m0(acc_y[n_grp][0], af, bo[0], bo[1], sfa,
                                  mx_pack_sfb_1x(__ldg(sw_out + or0 * n_h_blk + h_blk0 + ks)));
        } else {
          constexpr int kNp = kN8PerStrip / 2;
          #pragma unroll
          for (int np = 0; np < kNp; ++np) {
            uint32_t bo[4];
            mx_ldsm_x4(bo, mx_smem_u32(&swo[mx_swz<kHCk>(wn_cols + np * 16 + lm_bn, ks * 2 + lm_bk)]));
            const uint32_t or0 = static_cast<uint32_t>(n0 + wn_cols + np * 16 + g);
            const uint32_t or1 = or0 + 8u;
            mx_mma16832_mxfp8_ue8m0(acc_y[n_grp][np * 2 + 0], af, bo[0], bo[1], sfa,
                                    mx_pack_sfb_1x(__ldg(sw_out + or0 * n_h_blk + h_blk0 + ks)));
            mx_mma16832_mxfp8_ue8m0(acc_y[n_grp][np * 2 + 1], af, bo[2], bo[3], sfa,
                                    mx_pack_sfb_1x(__ldg(sw_out + or1 * n_h_blk + h_blk0 + ks)));
          }
        }
      }
      __syncthreads();
    }
  }

  // Epilogue: OPTIONAL sigmoid output gate + residual add in FP32, rounded to BF16 ONCE!
  const uint32_t tok_lo = tok0 + static_cast<uint32_t>(r_lo);
  const uint32_t tok_hi = tok0 + static_cast<uint32_t>(r_hi);
  for (int n_grp = 0; n_grp < kNStrips; ++n_grp) {
    #pragma unroll
    for (int u = 0; u < kN8PerStrip; ++u) {
      const int col = n_grp * 64 + wn * (kN8PerStrip * 8) + u * 8 + 2 * t;
      auto emit_pair = [&](uint32_t tok, float v0, float v1) {
        if constexpr (ALLOW_ADALN_OG) {
          if (og != nullptr) {
            const uint64_t og_off = og_is_per_token
                ? (static_cast<uint64_t>(tok) * C_VAL + static_cast<uint64_t>(col))
                : static_cast<uint64_t>(col);
            const uint32_t og2 = *reinterpret_cast<const uint32_t*>(og + og_off);
            const float b0 = og_b ? __ldg(og_b + col) : 0.0f;
            const float b1 = og_b ? __ldg(og_b + col + 1) : 0.0f;
            v0 *= mx_sigmoid_f32(mx_bf16_lo(og2) + b0);
            v1 *= mx_sigmoid_f32(mx_bf16_hi(og2) + b1);
          }
        }
        if (add_res) {
          const uint32_t zr = *reinterpret_cast<const uint32_t*>(z_in + static_cast<uint64_t>(tok) * C_VAL + col);
          v0 += mx_bf16_lo(zr);
          v1 += mx_bf16_hi(zr);
        }
        *reinterpret_cast<uint32_t*>(z_out + static_cast<uint64_t>(tok) * C_VAL + col) = mx_pack_bf16x2(v0, v1);
      };
      if (tok_lo < num_tokens) emit_pair(tok_lo, acc_y[n_grp][u][0], acc_y[n_grp][u][1]);
      if (tok_hi < num_tokens) emit_pair(tok_hi, acc_y[n_grp][u][2], acc_y[n_grp][u][3]);
    }
  }
#else
  (void)z_in; (void)ln_s; (void)ln_b; (void)g_c; (void)g_c_bias; (void)b_c;
  (void)w_a_q; (void)w_b_q; (void)w_out_q; (void)sw_a; (void)sw_b; (void)sw_out;
  (void)og; (void)og_b; (void)z_out; (void)num_tokens; (void)H;
  (void)norm_kind; (void)norm_has_scale; (void)norm_has_offset;
  (void)add_res; (void)has_adaln; (void)adaln_is_per_token; (void)adaln_pre_sigmoid;
  (void)og_is_per_token; (void)eps;
#endif
}

template <int C_Z>
__global__ void __launch_bounds__(MxFp8SwiGluSmemBytes<C_Z>::kThreads,
                                  MxFp8SwiGluSmemBytes<C_Z>::kMinBlocks)
pf_mxfp8_pair_swiglu_kernel(
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const uint8_t* __restrict__ w_a_q,
    const uint8_t* __restrict__ w_b_q,
    const uint8_t* __restrict__ w_out_q,
    const uint8_t* __restrict__ sw_a,
    const uint8_t* __restrict__ sw_b,
    const uint8_t* __restrict__ sw_out,
    bf* __restrict__ z_out,
    uint32_t num_tokens, uint32_t H,
    uint8_t norm_kind, uint8_t norm_has_scale, uint8_t norm_has_offset,
    uint8_t add_res, float eps) {
  pf_mxfp8_swiglu_body<C_Z, false,
                       MxFp8SwiGluSmemBytes<C_Z>::kBM,
                       MxFp8SwiGluSmemBytes<C_Z>::kThreads>(
      z_in, ln_s, ln_b, nullptr, nullptr, nullptr,
      w_a_q, w_b_q, w_out_q, sw_a, sw_b, sw_out,
      nullptr, nullptr, z_out, num_tokens, H,
      norm_kind, norm_has_scale, norm_has_offset,
      add_res, 0u, 0u, 0u, 0u, eps);
}

// Target A: Diffusion FFW (Up+SwiGLU+Down) with optional fused AdaLN & gated residual!
// Architecture constraint: Diffusion QKVg and OutProj MUST NOT use MXFP8 — FFW only.
template <int C_S>
__global__ void __launch_bounds__(256, 2)
pf_mxfp8_diff_ffw_swiglu_kernel(
    const bf* __restrict__ a_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const bf* __restrict__ g_c,
    const float* __restrict__ g_c_bias,
    const bf* __restrict__ b_c,
    const uint8_t* __restrict__ w_a_q,
    const uint8_t* __restrict__ w_b_q,
    const uint8_t* __restrict__ w_out_q,
    const uint8_t* __restrict__ sw_a,
    const uint8_t* __restrict__ sw_b,
    const uint8_t* __restrict__ sw_out,
    const bf* __restrict__ og,
    const float* __restrict__ og_b,
    bf* __restrict__ a_out,
    uint32_t num_tokens, uint32_t H,
    uint8_t norm_kind, uint8_t norm_has_scale, uint8_t norm_has_offset,
    uint8_t add_res, uint8_t has_adaln, uint8_t adaln_is_per_token,
    uint8_t adaln_pre_sigmoid, uint8_t og_is_per_token, float eps) {
  pf_mxfp8_swiglu_body<C_S, true>(
      a_in, ln_s, ln_b, g_c, g_c_bias, b_c,
      w_a_q, w_b_q, w_out_q, sw_a, sw_b, sw_out,
      og, og_b, a_out, num_tokens, H,
      norm_kind, norm_has_scale, norm_has_offset,
      add_res, has_adaln, adaln_is_per_token, adaln_pre_sigmoid, og_is_per_token, eps);
}

// ============================================================================
// Multi-CTA 2-stage cp.async Native sm_120a MXFP8 Diffusion FFW Pipeline
//   1) pf_mxfp8_diff_norm_adaln_quant_kernel: 4 warps/token -> x_q + sx (fills all SMs!)
//   2) pf_mxfp8_diff_up_swiglu_quant_kernel<BM>: 2D (m_tile, h_tile), BN=64, BK=64,
//      fused FP32 SiLU(a)*b + warp-quad UE8M0 quant -> h_q + sh (zero BF16 HBM roundtrip!)
//   3) pf_mxfp8_diff_down_og_res_kernel<BM>: 2D (m_tile, c_tile), BN=64, BK=64,
//      fused sigmoid(og+og_b)*y + residual -> a_out (alias-safe w/ a_in!)
// ============================================================================
__global__ void __launch_bounds__(128)
pf_mxfp8_diff_norm_adaln_quant_kernel(
    const bf* __restrict__ a_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const bf* __restrict__ g_c,
    const float* __restrict__ g_c_bias,
    const bf* __restrict__ b_c,
    uint64_t gb_stride,
    uint8_t* __restrict__ x_q,
    uint8_t* __restrict__ sx,
    uint32_t num_tokens, uint32_t C_s,
    uint8_t norm_kind, uint8_t norm_has_scale, uint8_t norm_has_offset,
    uint8_t has_adaln, uint8_t adaln_is_per_token, uint8_t adaln_pre_sigmoid,
    float eps,
    uint64_t cond_L = 0ULL,
    uint64_t cond_tok_off = 0ULL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  __shared__ float s_red[8];
  __shared__ float s_mean;
  __shared__ float s_rstd;

  const uint32_t tok = blockIdx.x;
  if (tok >= num_tokens) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const bf* ar = a_in + static_cast<uint64_t>(tok) * C_s;
  const float inv_c = 1.0f / static_cast<float>(C_s);

  if (norm_kind == AFM_PF_NORM_IDENTITY) {
    if (tid == 0u) {
      s_mean = 0.0f;
      s_rstd = 1.0f;
    }
  } else {
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint32_t c = tid; c < C_s; c += 128u) {
      const float v = __bfloat162float(__ldg(ar + c));
      sum += v;
      sum_sq = fmaf(v, v, sum_sq);
    }
    sum = mx_warp_sum(sum);
    sum_sq = mx_warp_sum(sum_sq);
    if (lane == 0u) {
      s_red[wid] = sum;
      s_red[4u + wid] = sum_sq;
    }
    __syncthreads();
    if (wid == 0u) {
      const float ts = s_red[0] + s_red[1] + s_red[2] + s_red[3];
      const float mu = (norm_kind == AFM_PF_NORM_LN) ? (ts * inv_c) : 0.0f;
      if (lane == 0u) s_mean = mu;
    }
    __syncthreads();
    if (norm_kind == AFM_PF_NORM_LN) {
      const float mu = s_mean;
      float var = 0.0f;
      for (uint32_t c = tid; c < C_s; c += 128u) {
        const float d = __bfloat162float(__ldg(ar + c)) - mu;
        var = fmaf(d, d, var);
      }
      var = mx_warp_sum(var);
      if (lane == 0u) s_red[wid] = var;
      __syncthreads();
      if (tid == 0u) {
        const float tv = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_rstd = rsqrtf(tv * inv_c + eps);
      }
    } else {
      if (tid == 0u) {
        const float tsq = s_red[4] + s_red[5] + s_red[6] + s_red[7];
        s_rstd = rsqrtf(tsq * inv_c + eps);
      }
    }
  }
  __syncthreads();

  const float mu = s_mean;
  const float rs = s_rstd;
  const uint32_t n_k32 = C_s >> 5;
  uint8_t* xr = x_q + static_cast<uint64_t>(tok) * C_s;
  uint8_t* sr = sx + static_cast<uint64_t>(tok) * n_k32;
  const uint64_t ctok = (cond_L > 0ULL) ? ((cond_tok_off + static_cast<uint64_t>(tok)) % cond_L)
                                        : static_cast<uint64_t>(tok);
  const uint64_t gb_row = adaln_is_per_token ? (ctok * gb_stride) : 0ULL;

  for (uint32_t blk32 = wid; blk32 < n_k32; blk32 += 4u) {
    const uint32_t c = blk32 * 32u + lane;
    float y = (__bfloat162float(__ldg(ar + c)) - mu) * rs;
    if (norm_kind != AFM_PF_NORM_IDENTITY) {
      if (norm_has_scale && ln_s) y *= __ldg(ln_s + c);
      if (norm_has_offset && ln_b && norm_kind == AFM_PF_NORM_LN) y += __ldg(ln_b + c);
    }
    if (has_adaln && g_c && b_c) {
      float gv = __bfloat162float(__ldg(g_c + gb_row + c));
      if (!adaln_pre_sigmoid) {
        gv = mx_sigmoid_f32(gv + (g_c_bias ? __ldg(g_c_bias + c) : 0.0f));
      }
      const float bv = __bfloat162float(__ldg(b_c + gb_row + c));
      y = fmaf(gv, y, bv);
    }
    const float am = mx_warp_max(fabsf(y));
    float inv_s = 0.0f;
    const uint8_t sc = mx_amax_to_ue8m0(am, inv_s);
    xr[c] = static_cast<uint8_t>(mx_pack_e4m3x2(y * inv_s, 0.0f) & 0xffu);
    if (lane == 0u) sr[blk32] = sc;
  }
#else
  (void)a_in; (void)ln_s; (void)ln_b; (void)g_c; (void)g_c_bias; (void)b_c;
  (void)gb_stride; (void)x_q; (void)sx; (void)num_tokens; (void)C_s;
  (void)norm_kind; (void)norm_has_scale; (void)norm_has_offset;
  (void)has_adaln; (void)adaln_is_per_token; (void)adaln_pre_sigmoid; (void)eps;
  (void)cond_L; (void)cond_tok_off;
#endif
}

// ============================================================================
// W6-DIFF-FUSION: Single-read uint4 1-warp/token MXFP8 Norm+AdaLN+Quant kernel
//   - 4 tokens/CTA (128 thr), ZERO __syncthreads(), 1 global read of a_in
//   - 4 consecutive lanes = 32 elements = 1 UE8M0 block (mx_quad_max)
//   - Coalesced 8-byte uint2 E4M3 stores to x_q!
// ============================================================================
template <uint32_t C_S>
__global__ void __launch_bounds__(128, 4)
pf_mxfp8_diff_norm_adaln_quant_vec_kernel(
    const bf* __restrict__ a_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const bf* __restrict__ g_c,
    const float* __restrict__ g_c_bias,
    const bf* __restrict__ b_c,
    uint64_t gb_stride,
    uint8_t* __restrict__ x_q,
    uint8_t* __restrict__ sx,
    uint32_t num_tokens,
    uint8_t norm_kind, uint8_t norm_has_scale, uint8_t norm_has_offset,
    uint8_t has_adaln, uint8_t adaln_is_per_token, uint8_t adaln_pre_sigmoid,
    float eps,
    uint64_t cond_L = 0ULL,
    uint64_t cond_tok_off = 0ULL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(C_S == 64u || C_S == 128u || C_S == 256u || C_S == 384u ||
                C_S == 512u || C_S == 768u || C_S == 1024u,
                "C_S must be a supported power-of-2-subwarp multiple of 32");
  constexpr uint32_t kVecs = C_S / 8u;
  constexpr uint32_t kLanes = (kVecs < 32u) ? kVecs : 32u;
  constexpr uint32_t kRowsPerCta = 128u / kLanes;
  constexpr uint32_t kIters = kVecs / kLanes;  // Exact integer for all listed C_S (except 384/768 handled below).
  constexpr uint32_t kItersCeil = (kVecs + kLanes - 1u) / kLanes;
  constexpr float kInvC = 1.0f / static_cast<float>(C_S);
  constexpr uint32_t kNK32 = C_S >> 5;
  (void)kIters;

  const uint32_t row_in_cta = threadIdx.x / kLanes;
  const uint32_t lane_c = threadIdx.x & (kLanes - 1u);
  const uint32_t tok = blockIdx.x * kRowsPerCta + row_in_cta;
  const bool valid = (tok < num_tokens);

  const uint4* a4 = valid ? reinterpret_cast<const uint4*>(a_in + static_cast<uint64_t>(tok) * C_S) : nullptr;
  uint4 av[kItersCeil];
  float sum = 0.0f;
  float sum_sq = 0.0f;
  #pragma unroll
  for (uint32_t it = 0u; it < kItersCeil; ++it) {
    const uint32_t vi = lane_c + it * kLanes;
    if (valid && vi < kVecs) {
      const uint4 v = a4[vi];
      av[it] = v;
      const float f0 = mx_bf16_lo(v.x), f1 = mx_bf16_hi(v.x);
      const float f2 = mx_bf16_lo(v.y), f3 = mx_bf16_hi(v.y);
      const float f4 = mx_bf16_lo(v.z), f5 = mx_bf16_hi(v.z);
      const float f6 = mx_bf16_lo(v.w), f7 = mx_bf16_hi(v.w);
      sum += (f0 + f1) + (f2 + f3) + (f4 + f5) + (f6 + f7);
      sum_sq = fmaf(f0, f0, sum_sq); sum_sq = fmaf(f1, f1, sum_sq);
      sum_sq = fmaf(f2, f2, sum_sq); sum_sq = fmaf(f3, f3, sum_sq);
      sum_sq = fmaf(f4, f4, sum_sq); sum_sq = fmaf(f5, f5, sum_sq);
      sum_sq = fmaf(f6, f6, sum_sq); sum_sq = fmaf(f7, f7, sum_sq);
    } else {
      av[it] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  #pragma unroll
  for (int o = static_cast<int>(kLanes >> 1); o > 0; o >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, o);
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
  }
  if (!valid) return;

  const float mu = (norm_kind == AFM_PF_NORM_LN) ? (sum * kInvC) : 0.0f;
  const float var = (norm_kind == AFM_PF_NORM_LN)
                        ? fmaxf(sum_sq * kInvC - mu * mu, 0.0f)
                        : (sum_sq * kInvC);
  const float rs = (norm_kind == AFM_PF_NORM_IDENTITY) ? 1.0f : rsqrtf(var + eps);

  const uint64_t ctok = (cond_L > 0ULL) ? ((cond_tok_off + static_cast<uint64_t>(tok)) % cond_L)
                                        : static_cast<uint64_t>(tok);
  const uint64_t gb_row = adaln_is_per_token ? (ctok * gb_stride) : 0ULL;
  const uint4* g4 = (has_adaln && g_c) ? reinterpret_cast<const uint4*>(g_c + gb_row) : nullptr;
  const uint4* b4 = (has_adaln && b_c) ? reinterpret_cast<const uint4*>(b_c + gb_row) : nullptr;
  uint8_t* xr = x_q + static_cast<uint64_t>(tok) * C_S;
  uint8_t* sr = sx + static_cast<uint64_t>(tok) * kNK32;

  #pragma unroll
  for (uint32_t it = 0u; it < kItersCeil; ++it) {
    const uint32_t vi = lane_c + it * kLanes;
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float am = 0.0f;
    if (vi < kVecs) {
      const uint32_t c0 = vi * 8u;
      const uint4 v = av[it];
      const float af[8] = {mx_bf16_lo(v.x), mx_bf16_hi(v.x), mx_bf16_lo(v.y), mx_bf16_hi(v.y),
                           mx_bf16_lo(v.z), mx_bf16_hi(v.z), mx_bf16_lo(v.w), mx_bf16_hi(v.w)};
      const bool use_adaln = (has_adaln && g4 && b4);
      const uint4 gv = use_adaln ? __ldg(g4 + vi) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 bv = use_adaln ? __ldg(b4 + vi) : make_uint4(0u, 0u, 0u, 0u);
      const float gf[8] = {mx_bf16_lo(gv.x), mx_bf16_hi(gv.x), mx_bf16_lo(gv.y), mx_bf16_hi(gv.y),
                           mx_bf16_lo(gv.z), mx_bf16_hi(gv.z), mx_bf16_lo(gv.w), mx_bf16_hi(gv.w)};
      const float bf_v[8] = {mx_bf16_lo(bv.x), mx_bf16_hi(bv.x), mx_bf16_lo(bv.y), mx_bf16_hi(bv.y),
                             mx_bf16_lo(bv.z), mx_bf16_hi(bv.z), mx_bf16_lo(bv.w), mx_bf16_hi(bv.w)};
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        float val = (af[k] - mu) * rs;
        if (norm_kind != AFM_PF_NORM_IDENTITY) {
          if (norm_has_scale && ln_s) val *= __ldg(ln_s + c0 + k);
          if (norm_has_offset && ln_b && norm_kind == AFM_PF_NORM_LN) val += __ldg(ln_b + c0 + k);
        }
        if (use_adaln) {
          float g_val = gf[k];
          if (!adaln_pre_sigmoid) {
            g_val = mx_sigmoid_f32(g_val + (g_c_bias ? __ldg(g_c_bias + c0 + k) : 0.0f));
          }
          val = fmaf(g_val, val, bf_v[k]);
        }
        y[k] = val;
        am = fmaxf(am, fabsf(val));
      }
    }
    // 4 consecutive lanes hold 4 * 8 = 32 channels = exactly 1 UE8M0 block-32!
    am = mx_quad_max(am);
    float inv_s = 0.0f;
    const uint8_t sc = mx_amax_to_ue8m0(am, inv_s);
    if (vi < kVecs) {
      const uint32_t c0 = vi * 8u;
      uint2 q2;
      q2.x = mx_pack_e4m3x4(y[0] * inv_s, y[1] * inv_s, y[2] * inv_s, y[3] * inv_s);
      q2.y = mx_pack_e4m3x4(y[4] * inv_s, y[5] * inv_s, y[6] * inv_s, y[7] * inv_s);
      *reinterpret_cast<uint2*>(xr + c0) = q2;
      if ((lane_c & 3u) == 0u) sr[vi >> 2] = sc;
    }
  }
#else
  (void)a_in; (void)ln_s; (void)ln_b; (void)g_c; (void)g_c_bias; (void)b_c;
  (void)gb_stride; (void)x_q; (void)sx; (void)num_tokens;
  (void)norm_kind; (void)norm_has_scale; (void)norm_has_offset;
  (void)has_adaln; (void)adaln_is_per_token; (void)adaln_pre_sigmoid; (void)eps;
  (void)cond_L; (void)cond_tok_off;
#endif
}

template <int BM>
__global__ void __launch_bounds__(128, 2)
pf_mxfp8_diff_up_swiglu_quant_kernel(
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ sx,
    const uint8_t* __restrict__ w_a_q,
    const uint8_t* __restrict__ w_b_q,
    const uint8_t* __restrict__ sw_a,
    const uint8_t* __restrict__ sw_b,
    uint8_t* __restrict__ h_q,
    uint8_t* __restrict__ sh,
    uint32_t T, uint32_t C_s, uint32_t H) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
  constexpr int kMI = BM / 32;  // 1 (BM=32) or 2 (BM=64)
  constexpr int kMR = BM / 2;   // rows per warp-row (16 or 32)
  constexpr int kXLoadIt = (BM == 64) ? 2 : 1;

  __shared__ __align__(16) uint4 sX[2][BM * 4];
  __shared__ __align__(16) uint4 sWa[2][64 * 4];
  __shared__ __align__(16) uint4 sWb[2][64 * 4];
  __shared__ uint8_t sSX[2][BM * 2];
  __shared__ uint8_t sSWa[2][64 * 2];
  __shared__ uint8_t sSWb[2][64 * 2];

  // L2-friendly grid: blockIdx.x = m_tile, blockIdx.y = h_tile (shares W_a/W_b across M-tiles!).
  const uint32_t m0 = blockIdx.x * static_cast<uint32_t>(BM);
  const uint32_t h0 = blockIdx.y * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 1;  // 0..1
  const uint32_t wn = wid & 1u;  // 0..1 (each owns 32 consecutive H-cols = 1 UE8M0 blk32!)
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;
  const uint32_t lm_bn = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t lm_bk = (lane >> 3) & 1u;

  const uint32_t n_k32 = C_s >> 5;
  const uint32_t n_h32 = H >> 5;
  const uint32_t num_kb = C_s >> 6;

  float acc_a[kMI][4][4];
  float acc_b[kMI][4][4];
  #pragma unroll
  for (int mi = 0; mi < kMI; ++mi) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc_a[mi][j][0] = acc_a[mi][j][1] = acc_a[mi][j][2] = acc_a[mi][j][3] = 0.0f;
      acc_b[mi][j][0] = acc_b[mi][j][1] = acc_b[mi][j][2] = acc_b[mi][j][3] = 0.0f;
    }
  }

  auto issue_load = [&](int buf, uint32_t k_off) {
    #pragma unroll
    for (int it = 0; it < kXLoadIt; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 128u;
      const uint32_t r = idx >> 2;
      const uint32_t cc = idx & 3u;
      const uint32_t gm = m0 + r;
      const uint32_t sw = static_cast<uint32_t>(mx_swz<4>(static_cast<int>(r), static_cast<int>(cc)));
      const bool vx = (gm < T);
      mx_cp_async16(mx_smem_u32(sX[buf] + sw),
                    vx ? (x_q + static_cast<uint64_t>(gm) * C_s + k_off + cc * 16u) : x_q,
                    vx ? 16u : 0u);
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 128u;
      const uint32_t r = idx >> 2;
      const uint32_t cc = idx & 3u;
      const uint32_t gh = h0 + r;
      const uint32_t sw = static_cast<uint32_t>(mx_swz<4>(static_cast<int>(r), static_cast<int>(cc)));
      const bool vw = (gh < H);
      const uint64_t off = static_cast<uint64_t>(gh) * C_s + k_off + cc * 16u;
      mx_cp_async16(mx_smem_u32(sWa[buf] + sw), vw ? (w_a_q + off) : w_a_q, vw ? 16u : 0u);
      mx_cp_async16(mx_smem_u32(sWb[buf] + sw), vw ? (w_b_q + off) : w_b_q, vw ? 16u : 0u);
    }
    const uint32_t r_w = tid & 63u;
    const uint32_t ks = tid >> 6;
    const uint32_t k32 = (k_off >> 5) + ks;
    const uint32_t gh_s = h0 + r_w;
    sSWa[buf][r_w * 2u + ks] =
        (gh_s < H) ? __ldg(sw_a + static_cast<uint64_t>(gh_s) * n_k32 + k32) : 127u;
    sSWb[buf][r_w * 2u + ks] =
        (gh_s < H) ? __ldg(sw_b + static_cast<uint64_t>(gh_s) * n_k32 + k32) : 127u;
    if (r_w < static_cast<uint32_t>(BM)) {
      const uint32_t gm_s = m0 + r_w;
      sSX[buf][r_w * 2u + ks] =
          (gm_s < T) ? __ldg(sx + static_cast<uint64_t>(gm_s) * n_k32 + k32) : 127u;
    }
    mx_cp_async_commit();
  };

  if (num_kb > 0u) issue_load(0, 0u);

  for (uint32_t kb = 0u; kb < num_kb; ++kb) {
    const int cur = static_cast<int>(kb & 1u);
    const int nxt = cur ^ 1;
    if (kb + 1u < num_kb) {
      issue_load(nxt, (kb + 1u) * 64u);
      mx_cp_async_wait<1>();
    } else {
      mx_cp_async_wait<0>();
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[kMI][4];
      uint32_t sfa[kMI];
      #pragma unroll
      for (int mi = 0; mi < kMI; ++mi) {
        const uint32_t row = wm * static_cast<uint32_t>(kMR) + static_cast<uint32_t>(mi * 16) + lm_r;
        mx_ldsm_x4(af[mi], mx_smem_u32(sX[cur] + mx_swz<4>(static_cast<int>(row), ks * 2 + static_cast<int>(lm_c))));
        const uint32_t r_lo = wm * static_cast<uint32_t>(kMR) + static_cast<uint32_t>(mi * 16) + g;
        sfa[mi] = mx_pack_sfa_1x(sSX[cur][r_lo * 2u + static_cast<uint32_t>(ks)],
                                 sSX[cur][(r_lo + 8u) * 2u + static_cast<uint32_t>(ks)],
                                 static_cast<int>(t));
      }
      #pragma unroll
      for (int np16 = 0; np16 < 2; ++np16) {
        const uint32_t nrow = wn * 32u + static_cast<uint32_t>(np16 * 16) + lm_bn;
        const uint32_t n_s0 = wn * 32u + static_cast<uint32_t>(np16 * 16) + g;
        const int sw_b = mx_swz<4>(static_cast<int>(nrow), ks * 2 + static_cast<int>(lm_bk));
        {
          uint32_t ba[4];
          mx_ldsm_x4(ba, mx_smem_u32(sWa[cur] + sw_b));
          const uint32_t sfba0 = mx_pack_sfb_1x(sSWa[cur][n_s0 * 2u + static_cast<uint32_t>(ks)]);
          const uint32_t sfba1 = mx_pack_sfb_1x(sSWa[cur][(n_s0 + 8u) * 2u + static_cast<uint32_t>(ks)]);
          #pragma unroll
          for (int mi = 0; mi < kMI; ++mi) {
            mx_mma16832_mxfp8_ue8m0(acc_a[mi][np16 * 2 + 0], af[mi], ba[0], ba[1], sfa[mi], sfba0);
            mx_mma16832_mxfp8_ue8m0(acc_a[mi][np16 * 2 + 1], af[mi], ba[2], ba[3], sfa[mi], sfba1);
          }
        }
        {
          uint32_t bb[4];
          mx_ldsm_x4(bb, mx_smem_u32(sWb[cur] + sw_b));
          const uint32_t sfbb0 = mx_pack_sfb_1x(sSWb[cur][n_s0 * 2u + static_cast<uint32_t>(ks)]);
          const uint32_t sfbb1 = mx_pack_sfb_1x(sSWb[cur][(n_s0 + 8u) * 2u + static_cast<uint32_t>(ks)]);
          #pragma unroll
          for (int mi = 0; mi < kMI; ++mi) {
            mx_mma16832_mxfp8_ue8m0(acc_b[mi][np16 * 2 + 0], af[mi], bb[0], bb[1], sfa[mi], sfbb0);
            mx_mma16832_mxfp8_ue8m0(acc_b[mi][np16 * 2 + 1], af[mi], bb[2], bb[3], sfa[mi], sfbb1);
          }
        }
      }
    }
    __syncthreads();
  }

  // Exact per-block-32 UE8M0 quantization inside each 4-lane quad (zero SMEM, zero barriers!).
  const uint32_t h_blk = (h0 >> 5) + wn;
  const uint32_t hc0 = h0 + wn * 32u + 2u * t;
  #pragma unroll
  for (int mi = 0; mi < kMI; ++mi) {
    float y_lo[8], y_hi[8];
    float am_lo = 0.0f, am_hi = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      y_lo[j * 2 + 0] = mx_silu_f32(acc_a[mi][j][0]) * acc_b[mi][j][0];
      y_lo[j * 2 + 1] = mx_silu_f32(acc_a[mi][j][1]) * acc_b[mi][j][1];
      y_hi[j * 2 + 0] = mx_silu_f32(acc_a[mi][j][2]) * acc_b[mi][j][2];
      y_hi[j * 2 + 1] = mx_silu_f32(acc_a[mi][j][3]) * acc_b[mi][j][3];
      am_lo = fmaxf(am_lo, fmaxf(fabsf(y_lo[j * 2 + 0]), fabsf(y_lo[j * 2 + 1])));
      am_hi = fmaxf(am_hi, fmaxf(fabsf(y_hi[j * 2 + 0]), fabsf(y_hi[j * 2 + 1])));
    }
    am_lo = mx_quad_max(am_lo);
    am_hi = mx_quad_max(am_hi);
    float inv_lo = 0.0f, inv_hi = 0.0f;
    const uint8_t sc_lo = mx_amax_to_ue8m0(am_lo, inv_lo);
    const uint8_t sc_hi = mx_amax_to_ue8m0(am_hi, inv_hi);
    const uint32_t mr0 = m0 + wm * static_cast<uint32_t>(kMR) + static_cast<uint32_t>(mi * 16) + g;
    const uint32_t mr1 = mr0 + 8u;
    if (mr0 < T) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint16_t q = static_cast<uint16_t>(
            mx_pack_e4m3x2(y_lo[j * 2 + 0] * inv_lo, y_lo[j * 2 + 1] * inv_lo));
        *reinterpret_cast<uint16_t*>(h_q + static_cast<uint64_t>(mr0) * H + hc0 + static_cast<uint32_t>(j * 8)) = q;
      }
      if (t == 0u) sh[static_cast<uint64_t>(mr0) * n_h32 + h_blk] = sc_lo;
    }
    if (mr1 < T) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint16_t q = static_cast<uint16_t>(
            mx_pack_e4m3x2(y_hi[j * 2 + 0] * inv_hi, y_hi[j * 2 + 1] * inv_hi));
        *reinterpret_cast<uint16_t*>(h_q + static_cast<uint64_t>(mr1) * H + hc0 + static_cast<uint32_t>(j * 8)) = q;
      }
      if (t == 0u) sh[static_cast<uint64_t>(mr1) * n_h32 + h_blk] = sc_hi;
    }
  }
#else
  (void)x_q; (void)sx; (void)w_a_q; (void)w_b_q; (void)sw_a; (void)sw_b;
  (void)h_q; (void)sh; (void)T; (void)C_s; (void)H;
#endif
}

// W12: sm_120a Double-Gated MXFP8 Up+Act+Quant kernel (BM=32, BN=64, BK=64, 128 thr).
//   a = X * G^T, b = X * U^T, v = X * V^T, h = (silu(a) * b) * v -> UE8M0 block-32 E4M3.
//   Static SMEM: 2 * (32 + 3*64) * (64 + 2) = 29,568 B <= 48 KiB.
__global__ void __launch_bounds__(128, 2)
pf_mxfp8_diff_up_double_gate_quant_kernel(
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ sx,
    const uint8_t* __restrict__ w_g_q,
    const uint8_t* __restrict__ w_u_q,
    const uint8_t* __restrict__ w_v_q,
    const uint8_t* __restrict__ sw_g,
    const uint8_t* __restrict__ sw_u,
    const uint8_t* __restrict__ sw_v,
    uint8_t* __restrict__ h_q,
    uint8_t* __restrict__ sh,
    uint32_t T, uint32_t C_s, uint32_t H) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr uint32_t kDgSmemBytes = 2u * (32u + 3u * 64u) * (64u + 2u);
  static_assert(kDgSmemBytes == 29568u && kDgSmemBytes <= kMaxSmem48K,
                "MXFP8 double-gate SMEM must be 29,568 B <= 48 KiB");

  __shared__ __align__(16) uint4 sX[2][32 * 4];
  __shared__ __align__(16) uint4 sWg[2][64 * 4];
  __shared__ __align__(16) uint4 sWu[2][64 * 4];
  __shared__ __align__(16) uint4 sWv[2][64 * 4];
  __shared__ uint8_t sSX[2][32 * 2];
  __shared__ uint8_t sSWg[2][64 * 2];
  __shared__ uint8_t sSWu[2][64 * 2];
  __shared__ uint8_t sSWv[2][64 * 2];

  const uint32_t m0 = blockIdx.x * 32u;
  const uint32_t h0 = blockIdx.y * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 1;
  const uint32_t wn = wid & 1u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;
  const uint32_t lm_bn = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t lm_bk = (lane >> 3) & 1u;

  const uint32_t n_k32 = C_s >> 5;
  const uint32_t n_h32 = H >> 5;
  const uint32_t num_kb = C_s >> 6;

  float acc_g[4][4] = {};
  float acc_u[4][4] = {};
  float acc_v[4][4] = {};

  auto issue_load = [&](int buf, uint32_t k_off) {
    {
      const uint32_t r = tid >> 2;
      const uint32_t cc = tid & 3u;
      const uint32_t gm = m0 + r;
      const uint32_t sw = static_cast<uint32_t>(mx_swz<4>(static_cast<int>(r), static_cast<int>(cc)));
      const bool vx = (gm < T);
      mx_cp_async16(mx_smem_u32(sX[buf] + sw),
                    vx ? (x_q + static_cast<uint64_t>(gm) * C_s + k_off + cc * 16u) : x_q,
                    vx ? 16u : 0u);
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 128u;
      const uint32_t r = idx >> 2;
      const uint32_t cc = idx & 3u;
      const uint32_t gh = h0 + r;
      const uint32_t sw = static_cast<uint32_t>(mx_swz<4>(static_cast<int>(r), static_cast<int>(cc)));
      const bool vw = (gh < H);
      const uint64_t off = static_cast<uint64_t>(gh) * C_s + k_off + cc * 16u;
      mx_cp_async16(mx_smem_u32(sWg[buf] + sw), vw ? (w_g_q + off) : w_g_q, vw ? 16u : 0u);
      mx_cp_async16(mx_smem_u32(sWu[buf] + sw), vw ? (w_u_q + off) : w_u_q, vw ? 16u : 0u);
      mx_cp_async16(mx_smem_u32(sWv[buf] + sw), vw ? (w_v_q + off) : w_v_q, vw ? 16u : 0u);
    }
    const uint32_t r_w = tid & 63u;
    const uint32_t ks = tid >> 6;
    const uint32_t k32 = (k_off >> 5) + ks;
    const uint32_t gh_s = h0 + r_w;
    sSWg[buf][r_w * 2u + ks] = (gh_s < H) ? __ldg(sw_g + static_cast<uint64_t>(gh_s) * n_k32 + k32) : 127u;
    sSWu[buf][r_w * 2u + ks] = (gh_s < H) ? __ldg(sw_u + static_cast<uint64_t>(gh_s) * n_k32 + k32) : 127u;
    sSWv[buf][r_w * 2u + ks] = (gh_s < H) ? __ldg(sw_v + static_cast<uint64_t>(gh_s) * n_k32 + k32) : 127u;
    if (r_w < 32u) {
      const uint32_t gm_s = m0 + r_w;
      sSX[buf][r_w * 2u + ks] = (gm_s < T) ? __ldg(sx + static_cast<uint64_t>(gm_s) * n_k32 + k32) : 127u;
    }
    mx_cp_async_commit();
  };

  if (num_kb > 0u) issue_load(0, 0u);
  for (uint32_t kb = 0u; kb < num_kb; ++kb) {
    const int cur = static_cast<int>(kb & 1u);
    if (kb + 1u < num_kb) {
      issue_load(cur ^ 1, (kb + 1u) * 64u);
      mx_cp_async_wait<1>();
    } else {
      mx_cp_async_wait<0>();
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[4];
      const uint32_t row = wm * 16u + lm_r;
      mx_ldsm_x4(af, mx_smem_u32(sX[cur] + mx_swz<4>(static_cast<int>(row), ks * 2 + static_cast<int>(lm_c))));
      const uint32_t r_lo = wm * 16u + g;
      const uint32_t sfa = mx_pack_sfa_1x(
          sSX[cur][r_lo * 2u + static_cast<uint32_t>(ks)],
          sSX[cur][(r_lo + 8u) * 2u + static_cast<uint32_t>(ks)],
          static_cast<int>(t));
      #pragma unroll
      for (int np16 = 0; np16 < 2; ++np16) {
        const uint32_t nrow = wn * 32u + static_cast<uint32_t>(np16 * 16) + lm_bn;
        const uint32_t n_s0 = wn * 32u + static_cast<uint32_t>(np16 * 16) + g;
        const int sw_b = mx_swz<4>(static_cast<int>(nrow), ks * 2 + static_cast<int>(lm_bk));
        {
          uint32_t bg[4];
          mx_ldsm_x4(bg, mx_smem_u32(sWg[cur] + sw_b));
          const uint32_t sfg0 = mx_pack_sfb_1x(sSWg[cur][n_s0 * 2u + static_cast<uint32_t>(ks)]);
          const uint32_t sfg1 = mx_pack_sfb_1x(sSWg[cur][(n_s0 + 8u) * 2u + static_cast<uint32_t>(ks)]);
          mx_mma16832_mxfp8_ue8m0(acc_g[np16 * 2 + 0], af, bg[0], bg[1], sfa, sfg0);
          mx_mma16832_mxfp8_ue8m0(acc_g[np16 * 2 + 1], af, bg[2], bg[3], sfa, sfg1);
        }
        {
          uint32_t bu[4];
          mx_ldsm_x4(bu, mx_smem_u32(sWu[cur] + sw_b));
          const uint32_t sfu0 = mx_pack_sfb_1x(sSWu[cur][n_s0 * 2u + static_cast<uint32_t>(ks)]);
          const uint32_t sfu1 = mx_pack_sfb_1x(sSWu[cur][(n_s0 + 8u) * 2u + static_cast<uint32_t>(ks)]);
          mx_mma16832_mxfp8_ue8m0(acc_u[np16 * 2 + 0], af, bu[0], bu[1], sfa, sfu0);
          mx_mma16832_mxfp8_ue8m0(acc_u[np16 * 2 + 1], af, bu[2], bu[3], sfa, sfu1);
        }
        {
          uint32_t bv[4];
          mx_ldsm_x4(bv, mx_smem_u32(sWv[cur] + sw_b));
          const uint32_t sfv0 = mx_pack_sfb_1x(sSWv[cur][n_s0 * 2u + static_cast<uint32_t>(ks)]);
          const uint32_t sfv1 = mx_pack_sfb_1x(sSWv[cur][(n_s0 + 8u) * 2u + static_cast<uint32_t>(ks)]);
          mx_mma16832_mxfp8_ue8m0(acc_v[np16 * 2 + 0], af, bv[0], bv[1], sfa, sfv0);
          mx_mma16832_mxfp8_ue8m0(acc_v[np16 * 2 + 1], af, bv[2], bv[3], sfa, sfv1);
        }
      }
    }
    __syncthreads();
  }

  const uint32_t h_blk = (h0 >> 5) + wn;
  const uint32_t hc0 = h0 + wn * 32u + 2u * t;
  float y_lo[8], y_hi[8];
  float am_lo = 0.0f, am_hi = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    y_lo[j * 2 + 0] = (mx_silu_f32(acc_g[j][0]) * acc_u[j][0]) * acc_v[j][0];
    y_lo[j * 2 + 1] = (mx_silu_f32(acc_g[j][1]) * acc_u[j][1]) * acc_v[j][1];
    y_hi[j * 2 + 0] = (mx_silu_f32(acc_g[j][2]) * acc_u[j][2]) * acc_v[j][2];
    y_hi[j * 2 + 1] = (mx_silu_f32(acc_g[j][3]) * acc_u[j][3]) * acc_v[j][3];
    am_lo = fmaxf(am_lo, fmaxf(fabsf(y_lo[j * 2 + 0]), fabsf(y_lo[j * 2 + 1])));
    am_hi = fmaxf(am_hi, fmaxf(fabsf(y_hi[j * 2 + 0]), fabsf(y_hi[j * 2 + 1])));
  }
  am_lo = mx_quad_max(am_lo);
  am_hi = mx_quad_max(am_hi);
  float inv_lo = 0.0f, inv_hi = 0.0f;
  const uint8_t sc_lo = mx_amax_to_ue8m0(am_lo, inv_lo);
  const uint8_t sc_hi = mx_amax_to_ue8m0(am_hi, inv_hi);
  const uint32_t mr0 = m0 + wm * 16u + g;
  const uint32_t mr1 = mr0 + 8u;
  if (mr0 < T) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint16_t q = static_cast<uint16_t>(
          mx_pack_e4m3x2(y_lo[j * 2 + 0] * inv_lo, y_lo[j * 2 + 1] * inv_lo));
      *reinterpret_cast<uint16_t*>(h_q + static_cast<uint64_t>(mr0) * H + hc0 + static_cast<uint32_t>(j * 8)) = q;
    }
    if (t == 0u) sh[static_cast<uint64_t>(mr0) * n_h32 + h_blk] = sc_lo;
  }
  if (mr1 < T) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint16_t q = static_cast<uint16_t>(
          mx_pack_e4m3x2(y_hi[j * 2 + 0] * inv_hi, y_hi[j * 2 + 1] * inv_hi));
      *reinterpret_cast<uint16_t*>(h_q + static_cast<uint64_t>(mr1) * H + hc0 + static_cast<uint32_t>(j * 8)) = q;
    }
    if (t == 0u) sh[static_cast<uint64_t>(mr1) * n_h32 + h_blk] = sc_hi;
  }
#else
  (void)x_q; (void)sx; (void)w_g_q; (void)w_u_q; (void)w_v_q;
  (void)sw_g; (void)sw_u; (void)sw_v;
  (void)h_q; (void)sh; (void)T; (void)C_s; (void)H;
#endif
}

// ============================================================================
// W10-E: High-Throughput BM=128, BN=128, BK=32 3-Stage 16-Warp MXFP8 Up+SwiGLU+Quant
//   - Mirrors W9 pf_mxfp8_diff_down_og_res_128x128_kernel while keeping exact 0 B spills
//     for dual-accumulator (acc_a + acc_b) SwiGLU:
//       * 4x4 warps (512 thr, minBlocks=1 -> 16 warps/SM, <= 128 regs/thr)
//       * 32 rows x 32 cols per warp => 32 regs acc_a + 32 regs acc_b = 64 FP32 acc regs!
//       * 1 warp owns exactly 32 consecutive H-cols = 1 UE8M0 blk32 (zero SMEM reduction)
//       * 3-stage cp.async pipeline on BK=32: 3 * (4K X + 4K Wa + 4K Wb + 384B scales)
//         = 38,016 B (37.1 KiB <= 48 KiB static SMEM; zero cudaFuncSetAttribute needed!)
//       * Bank-conflict-free swz_bk32: row*2 + (cc ^ ((row >> 2) & 1)) (32/32 banks!)
//       * 2.0x fewer total X+Wa+Wb HBM/L2 bytes vs W8 <64> (388.5 MB vs 777 MB @ T=7000)
//       * 4.0x fewer total CTA barriers vs W8 <64> (31,680 vs 126,720 @ T=7000, C_s=768)
//       * L2-friendly grid: blockIdx.x = h_tile, blockIdx.y = m_tile (shares X across H!)
//       * Software-prefetched UE8M0 scales via __ldg behind MMA.
// ============================================================================
__device__ __forceinline__ uint32_t mx_swz_bk32(uint32_t row, uint32_t cc) {
  return (row << 1) + (cc ^ ((row >> 2) & 1u));
}

__global__ void __launch_bounds__(512, 1)
pf_mxfp8_diff_up_swiglu_quant_128x128_kernel(
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ sx,
    const uint8_t* __restrict__ w_a_q,
    const uint8_t* __restrict__ w_b_q,
    const uint8_t* __restrict__ sw_a,
    const uint8_t* __restrict__ sw_b,
    uint8_t* __restrict__ h_q,
    uint8_t* __restrict__ sh,
    uint32_t T, uint32_t C_s, uint32_t H) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  __shared__ __align__(16) uint4 sX[3][128 * 2];   // 12,288 B
  __shared__ __align__(16) uint4 sWa[3][128 * 2];  // 12,288 B
  __shared__ __align__(16) uint4 sWb[3][128 * 2];  // 12,288 B
  __shared__ uint8_t sSX[3][128];                  //    384 B
  __shared__ uint8_t sSWa[3][128];                 //    384 B
  __shared__ uint8_t sSWb[3][128];                 //    384 B
  static_assert(sizeof(sX) + sizeof(sWa) + sizeof(sWb) +
                sizeof(sSX) + sizeof(sSWa) + sizeof(sSWb) == 38016u,
                "128x128 up SMEM mismatch");
  static_assert(38016u <= static_cast<uint32_t>(kMaxSmem48K),
                "128x128 up static SMEM exceeds 48 KiB");

  // L2-friendly grid: blockIdx.x = h_tile (shares X[m0:m0+128, :] across H tiles!).
  const uint32_t h0 = blockIdx.x * 128u;
  const uint32_t m0 = blockIdx.y * 128u;
  const uint32_t tid = threadIdx.x;   // 0..511
  const uint32_t wid = tid >> 5;      // 0..15
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 2;       // 0..3 (32 rows each)
  const uint32_t wn = wid & 3u;       // 0..3 (32 cols each = 1 UE8M0 blk32!)
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;
  const uint32_t lm_bn = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t lm_bk = (lane >> 3) & 1u;

  const uint32_t n_k32 = C_s >> 5;
  const uint32_t n_h32 = H >> 5;
  const uint32_t num_kb = n_k32;

  const uint32_t rs_s = tid & 127u;
  const uint32_t grp_s = tid >> 7;    // 0=X, 1=Wa, 2=Wb, 3=idle (warp-aligned!)
  const uint32_t gm_s = m0 + rs_s;
  const uint32_t gh_s = h0 + rs_s;
  const bool valid_m_s = (gm_s < T);
  const bool valid_h_s = (gh_s < H);

  const uint32_t ld_idx = tid & 255u;
  const uint32_t ld_r = ld_idx >> 1;  // 0..127
  const uint32_t ld_c = ld_idx & 1u;  // 0..1 (16 B each -> 32 B/row)
  const uint32_t ld_sw = mx_swz_bk32(ld_r, ld_c);
  const uint32_t ld_gm = m0 + ld_r;
  const uint32_t ld_gh = h0 + ld_r;
  const bool ld_vx = (ld_gm < T);
  const bool ld_vh = (ld_gh < H);

  float acc_a[2][4][4];
  float acc_b[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc_a[mi][j][0] = acc_a[mi][j][1] = acc_a[mi][j][2] = acc_a[mi][j][3] = 0.0f;
      acc_b[mi][j][0] = acc_b[mi][j][1] = acc_b[mi][j][2] = acc_b[mi][j][3] = 0.0f;
    }
  }

  auto issue_data_async = [&](int slot, uint32_t k_off) {
    if (tid < 256u) {
      mx_cp_async16(
          mx_smem_u32(sX[slot] + ld_sw),
          ld_vx ? (x_q + static_cast<uint64_t>(ld_gm) * C_s + k_off + ld_c * 16u) : x_q,
          ld_vx ? 16u : 0u);
      mx_cp_async16(
          mx_smem_u32(sWb[slot] + ld_sw),
          ld_vh ? (w_b_q + static_cast<uint64_t>(ld_gh) * C_s + k_off + ld_c * 16u) : w_b_q,
          ld_vh ? 16u : 0u);
    } else {
      mx_cp_async16(
          mx_smem_u32(sWa[slot] + ld_sw),
          ld_vh ? (w_a_q + static_cast<uint64_t>(ld_gh) * C_s + k_off + ld_c * 16u) : w_a_q,
          ld_vh ? 16u : 0u);
    }
    mx_cp_async_commit();
  };

  auto load_scale_reg = [&](uint32_t k32) -> uint8_t {
    if (grp_s == 0u) return valid_m_s ? __ldg(sx + static_cast<uint64_t>(gm_s) * n_k32 + k32) : 127u;
    if (grp_s == 1u) return valid_h_s ? __ldg(sw_a + static_cast<uint64_t>(gh_s) * n_k32 + k32) : 127u;
    if (grp_s == 2u) return valid_h_s ? __ldg(sw_b + static_cast<uint64_t>(gh_s) * n_k32 + k32) : 127u;
    return 127u;
  };

  auto store_scale_smem = [&](int slot, uint8_t v) {
    if (grp_s == 0u) sSX[slot][rs_s] = v;
    else if (grp_s == 1u) sSWa[slot][rs_s] = v;
    else if (grp_s == 2u) sSWb[slot][rs_s] = v;
  };

  if (num_kb > 0u) {
    issue_data_async(0, 0u);
    store_scale_smem(0, load_scale_reg(0u));
    if (num_kb > 1u) {
      issue_data_async(1, 32u);
      store_scale_smem(1, load_scale_reg(1u));
      mx_cp_async_wait<1>();
    } else {
      mx_cp_async_wait<0>();
    }
    __syncthreads();
  }

  int cur = 0;
  for (uint32_t kb = 0u; kb < num_kb; ++kb) {
    const bool has_pf = (kb + 2u < num_kb);
    const bool has_next = (kb + 1u < num_kb);
    const int pf_slot = (cur == 0) ? 2 : (cur - 1);
    uint8_t pf_sc = 127u;
    if (has_pf) {
      const uint32_t k_pf = kb + 2u;
      issue_data_async(pf_slot, k_pf << 5);
      // Prefetch UE8M0 scale via __ldg into register so latency hides behind MMA below.
      pf_sc = load_scale_reg(k_pf);
    }

    uint32_t af[2][4];
    uint32_t sfa[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const uint32_t row = wm * 32u + static_cast<uint32_t>(mi * 16) + lm_r;
      mx_ldsm_x4(af[mi], mx_smem_u32(sX[cur] + mx_swz_bk32(row, lm_c)));
      const uint32_t r_lo = wm * 32u + static_cast<uint32_t>(mi * 16) + g;
      sfa[mi] = mx_pack_sfa_1x(sSX[cur][r_lo], sSX[cur][r_lo + 8u], static_cast<int>(t));
    }
    #pragma unroll
    for (int np16 = 0; np16 < 2; ++np16) {
      const uint32_t nrow = wn * 32u + static_cast<uint32_t>(np16 * 16) + lm_bn;
      const uint32_t n_s0 = wn * 32u + static_cast<uint32_t>(np16 * 16) + g;
      const uint32_t sw_b = mx_swz_bk32(nrow, lm_bk);
      {
        uint32_t ba[4];
        mx_ldsm_x4(ba, mx_smem_u32(sWa[cur] + sw_b));
        const uint32_t sfba0 = mx_pack_sfb_1x(sSWa[cur][n_s0]);
        const uint32_t sfba1 = mx_pack_sfb_1x(sSWa[cur][n_s0 + 8u]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mx_mma16832_mxfp8_ue8m0(acc_a[mi][np16 * 2 + 0], af[mi], ba[0], ba[1], sfa[mi], sfba0);
          mx_mma16832_mxfp8_ue8m0(acc_a[mi][np16 * 2 + 1], af[mi], ba[2], ba[3], sfa[mi], sfba1);
        }
      }
      {
        uint32_t bb[4];
        mx_ldsm_x4(bb, mx_smem_u32(sWb[cur] + sw_b));
        const uint32_t sfbb0 = mx_pack_sfb_1x(sSWb[cur][n_s0]);
        const uint32_t sfbb1 = mx_pack_sfb_1x(sSWb[cur][n_s0 + 8u]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mx_mma16832_mxfp8_ue8m0(acc_b[mi][np16 * 2 + 0], af[mi], bb[0], bb[1], sfa[mi], sfbb0);
          mx_mma16832_mxfp8_ue8m0(acc_b[mi][np16 * 2 + 1], af[mi], bb[2], bb[3], sfa[mi], sfbb1);
        }
      }
    }

    if (has_pf) {
      store_scale_smem(pf_slot, pf_sc);
      mx_cp_async_wait<1>();
      __syncthreads();
    } else if (has_next) {
      mx_cp_async_wait<0>();
      __syncthreads();
    }
    cur = (cur == 2) ? 0 : (cur + 1);
  }

  // Exact 1-pass fused SwiGLU + block-32 UE8M0 quantization inside each 4-lane quad.
  const uint32_t h_blk = (h0 >> 5) + wn;
  const uint32_t hc0 = h0 + wn * 32u + 2u * t;
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    float y_lo[8], y_hi[8];
    float am_lo = 0.0f, am_hi = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      y_lo[j * 2 + 0] = mx_silu_f32(acc_a[mi][j][0]) * acc_b[mi][j][0];
      y_lo[j * 2 + 1] = mx_silu_f32(acc_a[mi][j][1]) * acc_b[mi][j][1];
      y_hi[j * 2 + 0] = mx_silu_f32(acc_a[mi][j][2]) * acc_b[mi][j][2];
      y_hi[j * 2 + 1] = mx_silu_f32(acc_a[mi][j][3]) * acc_b[mi][j][3];
      am_lo = fmaxf(am_lo, fmaxf(fabsf(y_lo[j * 2 + 0]), fabsf(y_lo[j * 2 + 1])));
      am_hi = fmaxf(am_hi, fmaxf(fabsf(y_hi[j * 2 + 0]), fabsf(y_hi[j * 2 + 1])));
    }
    am_lo = mx_quad_max(am_lo);
    am_hi = mx_quad_max(am_hi);
    float inv_lo = 0.0f, inv_hi = 0.0f;
    const uint8_t sc_lo = mx_amax_to_ue8m0(am_lo, inv_lo);
    const uint8_t sc_hi = mx_amax_to_ue8m0(am_hi, inv_hi);
    const uint32_t mr0 = m0 + wm * 32u + static_cast<uint32_t>(mi * 16) + g;
    const uint32_t mr1 = mr0 + 8u;
    if (mr0 < T) {
      const uint64_t row_off = static_cast<uint64_t>(mr0) * H + hc0;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint16_t q = static_cast<uint16_t>(
            mx_pack_e4m3x2(y_lo[j * 2 + 0] * inv_lo, y_lo[j * 2 + 1] * inv_lo));
        *reinterpret_cast<uint16_t*>(h_q + row_off + static_cast<uint32_t>(j * 8)) = q;
      }
      if (t == 0u) sh[static_cast<uint64_t>(mr0) * n_h32 + h_blk] = sc_lo;
    }
    if (mr1 < T) {
      const uint64_t row_off = static_cast<uint64_t>(mr1) * H + hc0;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint16_t q = static_cast<uint16_t>(
            mx_pack_e4m3x2(y_hi[j * 2 + 0] * inv_hi, y_hi[j * 2 + 1] * inv_hi));
        *reinterpret_cast<uint16_t*>(h_q + row_off + static_cast<uint32_t>(j * 8)) = q;
      }
      if (t == 0u) sh[static_cast<uint64_t>(mr1) * n_h32 + h_blk] = sc_hi;
    }
  }
#else
  (void)x_q; (void)sx; (void)w_a_q; (void)w_b_q; (void)sw_a; (void)sw_b;
  (void)h_q; (void)sh; (void)T; (void)C_s; (void)H;
#endif
}

template <int BM>
__global__ void __launch_bounds__(128, 2)
pf_mxfp8_diff_down_og_res_kernel(
    const uint8_t* __restrict__ h_q,
    const uint8_t* __restrict__ sh,
    const uint8_t* __restrict__ w_out_q,
    const uint8_t* __restrict__ sw_out,
    const bf* a_in,
    const bf* __restrict__ og,
    const float* __restrict__ og_b,
    bf* a_out,
    uint32_t T, uint32_t H, uint32_t C_s,
    uint8_t add_res, uint8_t og_is_per_token,
    uint64_t cond_L = 0ULL,
    uint64_t cond_tok_off = 0ULL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
  constexpr int kMI = BM / 32;
  constexpr int kMR = BM / 2;
  constexpr int kXLoadIt = (BM == 64) ? 2 : 1;

  __shared__ __align__(16) uint4 sH[2][BM * 4];
  __shared__ __align__(16) uint4 sW[2][64 * 4];
  __shared__ uint8_t sSH[2][BM * 2];
  __shared__ uint8_t sSW[2][64 * 2];

  const uint32_t m0 = blockIdx.x * static_cast<uint32_t>(BM);
  const uint32_t c0 = blockIdx.y * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 1;
  const uint32_t wn = wid & 1u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;
  const uint32_t lm_bn = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t lm_bk = (lane >> 3) & 1u;

  const uint32_t n_h32 = H >> 5;
  const uint32_t num_kb = H >> 6;

  float acc[kMI][4][4];
  #pragma unroll
  for (int mi = 0; mi < kMI; ++mi) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;
    }
  }

  auto issue_load = [&](int buf, uint32_t k_off) {
    #pragma unroll
    for (int it = 0; it < kXLoadIt; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 128u;
      const uint32_t r = idx >> 2;
      const uint32_t cc = idx & 3u;
      const uint32_t gm = m0 + r;
      const uint32_t sw = static_cast<uint32_t>(mx_swz<4>(static_cast<int>(r), static_cast<int>(cc)));
      const bool vx = (gm < T);
      mx_cp_async16(mx_smem_u32(sH[buf] + sw),
                    vx ? (h_q + static_cast<uint64_t>(gm) * H + k_off + cc * 16u) : h_q,
                    vx ? 16u : 0u);
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 128u;
      const uint32_t r = idx >> 2;
      const uint32_t cc = idx & 3u;
      const uint32_t gc = c0 + r;
      const uint32_t sw = static_cast<uint32_t>(mx_swz<4>(static_cast<int>(r), static_cast<int>(cc)));
      const bool vw = (gc < C_s);
      mx_cp_async16(mx_smem_u32(sW[buf] + sw),
                    vw ? (w_out_q + static_cast<uint64_t>(gc) * H + k_off + cc * 16u) : w_out_q,
                    vw ? 16u : 0u);
    }
    const uint32_t r_w = tid & 63u;
    const uint32_t ks = tid >> 6;
    const uint32_t k32 = (k_off >> 5) + ks;
    const uint32_t gc_s = c0 + r_w;
    sSW[buf][r_w * 2u + ks] =
        (gc_s < C_s) ? __ldg(sw_out + static_cast<uint64_t>(gc_s) * n_h32 + k32) : 127u;
    if (r_w < static_cast<uint32_t>(BM)) {
      const uint32_t gm_s = m0 + r_w;
      sSH[buf][r_w * 2u + ks] =
          (gm_s < T) ? __ldg(sh + static_cast<uint64_t>(gm_s) * n_h32 + k32) : 127u;
    }
    mx_cp_async_commit();
  };

  if (num_kb > 0u) issue_load(0, 0u);

  for (uint32_t kb = 0u; kb < num_kb; ++kb) {
    const int cur = static_cast<int>(kb & 1u);
    const int nxt = cur ^ 1;
    if (kb + 1u < num_kb) {
      issue_load(nxt, (kb + 1u) * 64u);
      mx_cp_async_wait<1>();
    } else {
      mx_cp_async_wait<0>();
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[kMI][4];
      uint32_t sfa[kMI];
      #pragma unroll
      for (int mi = 0; mi < kMI; ++mi) {
        const uint32_t row = wm * static_cast<uint32_t>(kMR) + static_cast<uint32_t>(mi * 16) + lm_r;
        mx_ldsm_x4(af[mi], mx_smem_u32(sH[cur] + mx_swz<4>(static_cast<int>(row), ks * 2 + static_cast<int>(lm_c))));
        const uint32_t r_lo = wm * static_cast<uint32_t>(kMR) + static_cast<uint32_t>(mi * 16) + g;
        sfa[mi] = mx_pack_sfa_1x(sSH[cur][r_lo * 2u + static_cast<uint32_t>(ks)],
                                 sSH[cur][(r_lo + 8u) * 2u + static_cast<uint32_t>(ks)],
                                 static_cast<int>(t));
      }
      #pragma unroll
      for (int np16 = 0; np16 < 2; ++np16) {
        uint32_t bf_f[4];
        const uint32_t nrow = wn * 32u + static_cast<uint32_t>(np16 * 16) + lm_bn;
        mx_ldsm_x4(bf_f, mx_smem_u32(sW[cur] + mx_swz<4>(static_cast<int>(nrow), ks * 2 + static_cast<int>(lm_bk))));
        const uint32_t n_s0 = wn * 32u + static_cast<uint32_t>(np16 * 16) + g;
        const uint32_t sfb0 = mx_pack_sfb_1x(sSW[cur][n_s0 * 2u + static_cast<uint32_t>(ks)]);
        const uint32_t sfb1 = mx_pack_sfb_1x(sSW[cur][(n_s0 + 8u) * 2u + static_cast<uint32_t>(ks)]);
        #pragma unroll
        for (int mi = 0; mi < kMI; ++mi) {
          mx_mma16832_mxfp8_ue8m0(acc[mi][np16 * 2 + 0], af[mi], bf_f[0], bf_f[1], sfa[mi], sfb0);
          mx_mma16832_mxfp8_ue8m0(acc[mi][np16 * 2 + 1], af[mi], bf_f[2], bf_f[3], sfa[mi], sfb1);
        }
      }
    }
    __syncthreads();
  }

  // Fused output gate + residual epilogue (alias-safe when a_out == a_in).
  #pragma unroll
  for (int mi = 0; mi < kMI; ++mi) {
    const uint32_t mr0 = m0 + wm * static_cast<uint32_t>(kMR) + static_cast<uint32_t>(mi * 16) + g;
    const uint32_t mr1 = mr0 + 8u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t col = c0 + wn * 32u + static_cast<uint32_t>(j * 8) + 2u * t;
      if (col + 1u < C_s) {
        const float b0 = (og && og_b) ? __ldg(og_b + col) : 0.0f;
        const float b1 = (og && og_b) ? __ldg(og_b + col + 1u) : 0.0f;
        if (mr0 < T) {
          float v0 = acc[mi][j][0], v1 = acc[mi][j][1];
          const uint64_t off = static_cast<uint64_t>(mr0) * C_s + col;
          if (og != nullptr) {
            const uint64_t ctok0 = (cond_L > 0ULL)
                                       ? ((cond_tok_off + static_cast<uint64_t>(mr0)) % cond_L)
                                       : static_cast<uint64_t>(mr0);
            const uint64_t og_off = og_is_per_token ? (ctok0 * C_s + col) : static_cast<uint64_t>(col);
            const uint32_t ov = *reinterpret_cast<const uint32_t*>(og + og_off);
            v0 *= mx_sigmoid_f32(mx_bf16_lo(ov) + b0);
            v1 *= mx_sigmoid_f32(mx_bf16_hi(ov) + b1);
          }
          if (add_res) {
            const uint32_t rv = *reinterpret_cast<const uint32_t*>(a_in + off);
            v0 += mx_bf16_lo(rv);
            v1 += mx_bf16_hi(rv);
          }
          *reinterpret_cast<uint32_t*>(a_out + off) = mx_pack_bf16x2(v0, v1);
        }
        if (mr1 < T) {
          float v2 = acc[mi][j][2], v3 = acc[mi][j][3];
          const uint64_t off = static_cast<uint64_t>(mr1) * C_s + col;
          if (og != nullptr) {
            const uint64_t ctok1 = (cond_L > 0ULL)
                                       ? ((cond_tok_off + static_cast<uint64_t>(mr1)) % cond_L)
                                       : static_cast<uint64_t>(mr1);
            const uint64_t og_off = og_is_per_token ? (ctok1 * C_s + col) : static_cast<uint64_t>(col);
            const uint32_t ov = *reinterpret_cast<const uint32_t*>(og + og_off);
            v2 *= mx_sigmoid_f32(mx_bf16_lo(ov) + b0);
            v3 *= mx_sigmoid_f32(mx_bf16_hi(ov) + b1);
          }
          if (add_res) {
            const uint32_t rv = *reinterpret_cast<const uint32_t*>(a_in + off);
            v2 += mx_bf16_lo(rv);
            v3 += mx_bf16_hi(rv);
          }
          *reinterpret_cast<uint32_t*>(a_out + off) = mx_pack_bf16x2(v2, v3);
        }
      }
    }
  }
#else
  (void)h_q; (void)sh; (void)w_out_q; (void)sw_out; (void)a_in; (void)og; (void)og_b;
  (void)a_out; (void)T; (void)H; (void)C_s; (void)add_res; (void)og_is_per_token;
  (void)cond_L; (void)cond_tok_off;
#endif
}

// W6-DIFF-FUSION: High-occupancy BM=32, BN=32, BK=64 MXFP8 Down+OG+Res kernel
// (8.25 KiB SMEM, 4+ CTAs/SM; fills all 188 SMs at BL=384, C_s=768 -> 288 CTAs vs 144!).
// Alias-safe: a_in and a_out are NOT __restrict__!
__global__ void __launch_bounds__(128, 4)
pf_mxfp8_diff_down_og_res_bn32_kernel(
    const uint8_t* __restrict__ h_q,
    const uint8_t* __restrict__ sh,
    const uint8_t* __restrict__ w_out_q,
    const uint8_t* __restrict__ sw_out,
    const bf* a_in,
    const bf* __restrict__ og,
    const float* __restrict__ og_b,
    bf* a_out,
    uint32_t T, uint32_t H, uint32_t C_s,
    uint8_t add_res, uint8_t og_is_per_token,
    uint64_t cond_L = 0ULL,
    uint64_t cond_tok_off = 0ULL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  __shared__ __align__(16) uint4 sH[2][32 * 4];  // 4,096 B
  __shared__ __align__(16) uint4 sW[2][32 * 4];  // 4,096 B
  __shared__ uint8_t sSH[2][32 * 2];             // 128 B
  __shared__ uint8_t sSW[2][32 * 2];             // 128 B

  const uint32_t m0 = blockIdx.x * 32u;
  const uint32_t c0 = blockIdx.y * 32u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 1;  // 0..1 (16 rows)
  const uint32_t wn = wid & 1u;  // 0..1 (16 cols)
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;
  const uint32_t lm_bn = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t lm_bk = (lane >> 3) & 1u;

  const uint32_t n_h32 = H >> 5;
  const uint32_t num_kb = H >> 6;

  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  auto issue_load = [&](int buf, uint32_t k_off) {
    const uint32_t r = tid >> 2;
    const uint32_t cc = tid & 3u;
    const int sw = mx_swz<4>(static_cast<int>(r), static_cast<int>(cc));
    const uint32_t gm = m0 + r;
    const bool vx = (gm < T);
    mx_cp_async16(mx_smem_u32(sH[buf] + sw),
                  vx ? (h_q + static_cast<uint64_t>(gm) * H + k_off + cc * 16u) : h_q,
                  vx ? 16u : 0u);
    const uint32_t gc = c0 + r;
    const bool vw = (gc < C_s);
    mx_cp_async16(mx_smem_u32(sW[buf] + sw),
                  vw ? (w_out_q + static_cast<uint64_t>(gc) * H + k_off + cc * 16u) : w_out_q,
                  vw ? 16u : 0u);
    if (tid < 64u) {
      const uint32_t rs = tid & 31u;
      const uint32_t ks = tid >> 5;
      const uint32_t k32 = (k_off >> 5) + ks;
      const uint32_t gm_s = m0 + rs;
      const uint32_t gc_s = c0 + rs;
      sSH[buf][rs * 2u + ks] = (gm_s < T) ? __ldg(sh + static_cast<uint64_t>(gm_s) * n_h32 + k32) : 127u;
      sSW[buf][rs * 2u + ks] = (gc_s < C_s) ? __ldg(sw_out + static_cast<uint64_t>(gc_s) * n_h32 + k32) : 127u;
    }
    mx_cp_async_commit();
  };

  if (num_kb > 0u) issue_load(0, 0u);

  for (uint32_t kb = 0u; kb < num_kb; ++kb) {
    const int cur = static_cast<int>(kb & 1u);
    const int nxt = cur ^ 1;
    if (kb + 1u < num_kb) {
      issue_load(nxt, (kb + 1u) * 64u);
      mx_cp_async_wait<1>();
    } else {
      mx_cp_async_wait<0>();
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[4];
      const uint32_t row = wm * 16u + lm_r;
      mx_ldsm_x4(af, mx_smem_u32(sH[cur] + mx_swz<4>(static_cast<int>(row), ks * 2 + static_cast<int>(lm_c))));
      const uint32_t r_lo = wm * 16u + g;
      const uint32_t sfa = mx_pack_sfa_1x(
          sSH[cur][r_lo * 2u + static_cast<uint32_t>(ks)],
          sSH[cur][(r_lo + 8u) * 2u + static_cast<uint32_t>(ks)],
          static_cast<int>(t));
      uint32_t bf_f[4];
      const uint32_t nrow = wn * 16u + lm_bn;
      mx_ldsm_x4(bf_f, mx_smem_u32(sW[cur] + mx_swz<4>(static_cast<int>(nrow), ks * 2 + static_cast<int>(lm_bk))));
      const uint32_t n_s0 = wn * 16u + g;
      const uint32_t sfb0 = mx_pack_sfb_1x(sSW[cur][n_s0 * 2u + static_cast<uint32_t>(ks)]);
      const uint32_t sfb1 = mx_pack_sfb_1x(sSW[cur][(n_s0 + 8u) * 2u + static_cast<uint32_t>(ks)]);
      mx_mma16832_mxfp8_ue8m0(acc[0], af, bf_f[0], bf_f[1], sfa, sfb0);
      mx_mma16832_mxfp8_ue8m0(acc[1], af, bf_f[2], bf_f[3], sfa, sfb1);
    }
    __syncthreads();
  }

  const uint32_t mr0 = m0 + wm * 16u + g;
  const uint32_t mr1 = mr0 + 8u;
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    const uint32_t col = c0 + wn * 16u + static_cast<uint32_t>(j * 8) + 2u * t;
    if (col + 1u < C_s) {
      const float b0 = (og && og_b) ? __ldg(og_b + col) : 0.0f;
      const float b1 = (og && og_b) ? __ldg(og_b + col + 1u) : 0.0f;
      if (mr0 < T) {
        float v0 = acc[j][0], v1 = acc[j][1];
        const uint64_t off = static_cast<uint64_t>(mr0) * C_s + col;
        if (og != nullptr) {
          const uint64_t ctok0 = (cond_L > 0ULL)
                                     ? ((cond_tok_off + static_cast<uint64_t>(mr0)) % cond_L)
                                     : static_cast<uint64_t>(mr0);
          const uint64_t og_off = og_is_per_token ? (ctok0 * C_s + col) : static_cast<uint64_t>(col);
          const uint32_t ov = *reinterpret_cast<const uint32_t*>(og + og_off);
          v0 *= mx_sigmoid_f32(mx_bf16_lo(ov) + b0);
          v1 *= mx_sigmoid_f32(mx_bf16_hi(ov) + b1);
        }
        if (add_res) {
          const uint32_t rv = *reinterpret_cast<const uint32_t*>(a_in + off);
          v0 += mx_bf16_lo(rv);
          v1 += mx_bf16_hi(rv);
        }
        *reinterpret_cast<uint32_t*>(a_out + off) = mx_pack_bf16x2(v0, v1);
      }
      if (mr1 < T) {
        float v2 = acc[j][2], v3 = acc[j][3];
        const uint64_t off = static_cast<uint64_t>(mr1) * C_s + col;
        if (og != nullptr) {
          const uint64_t ctok1 = (cond_L > 0ULL)
                                     ? ((cond_tok_off + static_cast<uint64_t>(mr1)) % cond_L)
                                     : static_cast<uint64_t>(mr1);
          const uint64_t og_off = og_is_per_token ? (ctok1 * C_s + col) : static_cast<uint64_t>(col);
          const uint32_t ov = *reinterpret_cast<const uint32_t*>(og + og_off);
          v2 *= mx_sigmoid_f32(mx_bf16_lo(ov) + b0);
          v3 *= mx_sigmoid_f32(mx_bf16_hi(ov) + b1);
        }
        if (add_res) {
          const uint32_t rv = *reinterpret_cast<const uint32_t*>(a_in + off);
          v2 += mx_bf16_lo(rv);
          v3 += mx_bf16_hi(rv);
        }
        *reinterpret_cast<uint32_t*>(a_out + off) = mx_pack_bf16x2(v2, v3);
      }
    }
  }
#else
  (void)h_q; (void)sh; (void)w_out_q; (void)sw_out; (void)a_in; (void)og; (void)og_b;
  (void)a_out; (void)T; (void)H; (void)C_s; (void)add_res; (void)og_is_per_token;
  (void)cond_L; (void)cond_tok_off;
#endif
}

// ============================================================================
// W9-C: High-Throughput BM=128, BN=128, BK=64 8-Warp MXFP8 Down+OG+Res Kernel
//   - Fixes the 206 TF/s bottleneck of BM=64xBN=64xBK=64 (1.320 CTAs, 96 barriers,
//     12x H re-reads, 8x redundant 64-bit % cond_L modulos in epilogue):
//       * 4x fewer CTA barriers (31,680 vs 126,720 per block at T=7000, C_s=768, H=3072)
//       * 2x fewer SMEM/L2 H+W bytes loaded (253 MB vs 507 MB per block)
//       * 33 KiB static SMEM (<= 48 KiB) -> 2 CTAs/SM (16 warps/SM, <= 128 regs/thr, 0 spills)
//       * Single-wave fill at T=7000, C_s=768 (55 x 6 = 330 <= 376 slots on 188 SMs!)
//       * L2-friendly grid: blockIdx.x = c_tile, blockIdx.y = m_tile (shares H slice across N!)
//       * Software-prefetched UE8M0 scales overlapped across MMA (zero stall on wait<1>)
//       * Hoisted % cond_L outside the j=0..7 loop; alias-safe (a_out == a_in).
// ============================================================================
__global__ void __launch_bounds__(256, 2)
pf_mxfp8_diff_down_og_res_128x128_kernel(
    const uint8_t* __restrict__ h_q,
    const uint8_t* __restrict__ sh,
    const uint8_t* __restrict__ w_out_q,
    const uint8_t* __restrict__ sw_out,
    const bf* a_in,
    const bf* __restrict__ og,
    const float* __restrict__ og_b,
    bf* a_out,
    uint32_t T, uint32_t H, uint32_t C_s,
    uint8_t add_res, uint8_t og_is_per_token,
    uint64_t cond_L = 0ULL,
    uint64_t cond_tok_off = 0ULL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  __shared__ __align__(16) uint4 sH[2][128 * 4];  // 16,384 B
  __shared__ __align__(16) uint4 sW[2][128 * 4];  // 16,384 B
  __shared__ uint8_t sSH[2][128 * 2];             //    512 B
  __shared__ uint8_t sSW[2][128 * 2];             //    512 B
  static_assert(sizeof(sH) + sizeof(sW) + sizeof(sSH) + sizeof(sSW) == 33792u,
                "128x128 down SMEM mismatch");

  // L2-friendly grid: blockIdx.x = c_tile (shares H[m0:m0+128, :] across all C_s tiles!).
  const uint32_t c0 = blockIdx.x * 128u;
  const uint32_t m0 = blockIdx.y * 128u;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;   // 0..7
  const uint32_t lane = tid & 31u;
  const uint32_t wm = wid >> 1;    // 0..3 (32 rows each)
  const uint32_t wn = wid & 1u;    // 0..1 (64 cols each)
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c = lane >> 4;
  const uint32_t lm_bn = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t lm_bk = (lane >> 3) & 1u;

  const uint32_t n_h32 = H >> 5;
  const uint32_t num_kb = H >> 6;
  const uint32_t rs_s = tid & 127u;
  const uint32_t ks_s = tid >> 7;
  const uint32_t gm_s = m0 + rs_s;
  const uint32_t gc_s = c0 + rs_s;

  float acc[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;
    }
  }

  auto issue_data_async = [&](int buf, uint32_t k_off) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t idx = tid + static_cast<uint32_t>(it) * 256u;
      const uint32_t r = idx >> 2;
      const uint32_t cc = idx & 3u;
      const uint32_t sw = static_cast<uint32_t>(mx_swz<4>(static_cast<int>(r), static_cast<int>(cc)));
      const uint32_t gm = m0 + r;
      const bool vx = (gm < T);
      mx_cp_async16(mx_smem_u32(sH[buf] + sw),
                    vx ? (h_q + static_cast<uint64_t>(gm) * H + k_off + cc * 16u) : h_q,
                    vx ? 16u : 0u);
      const uint32_t gc = c0 + r;
      const bool vw = (gc < C_s);
      mx_cp_async16(mx_smem_u32(sW[buf] + sw),
                    vw ? (w_out_q + static_cast<uint64_t>(gc) * H + k_off + cc * 16u) : w_out_q,
                    vw ? 16u : 0u);
    }
    mx_cp_async_commit();
  };

  if (num_kb > 0u) {
    issue_data_async(0, 0u);
    sSH[0][rs_s * 2u + ks_s] =
        (gm_s < T) ? __ldg(sh + static_cast<uint64_t>(gm_s) * n_h32 + ks_s) : 127u;
    sSW[0][rs_s * 2u + ks_s] =
        (gc_s < C_s) ? __ldg(sw_out + static_cast<uint64_t>(gc_s) * n_h32 + ks_s) : 127u;
  }

  for (uint32_t kb = 0u; kb < num_kb; ++kb) {
    const int cur = static_cast<int>(kb & 1u);
    const int nxt = cur ^ 1;
    const bool has_next = (kb + 1u < num_kb);
    uint8_t next_sh_r = 127u;
    uint8_t next_sw_r = 127u;
    if (has_next) {
      const uint32_t k_next = (kb + 1u) * 64u;
      const uint32_t k32_n = (k_next >> 5) + ks_s;
      issue_data_async(nxt, k_next);
      // Issue scalar UE8M0 prefetches into regs so latency hides behind MMA below.
      next_sh_r = (gm_s < T) ? __ldg(sh + static_cast<uint64_t>(gm_s) * n_h32 + k32_n) : 127u;
      next_sw_r = (gc_s < C_s) ? __ldg(sw_out + static_cast<uint64_t>(gc_s) * n_h32 + k32_n) : 127u;
      mx_cp_async_wait<1>();
    } else {
      mx_cp_async_wait<0>();
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[2][4];
      uint32_t sfa[2];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t row = wm * 32u + static_cast<uint32_t>(mi * 16) + lm_r;
        mx_ldsm_x4(af[mi], mx_smem_u32(sH[cur] + mx_swz<4>(static_cast<int>(row), ks * 2 + static_cast<int>(lm_c))));
        const uint32_t r_lo = wm * 32u + static_cast<uint32_t>(mi * 16) + g;
        sfa[mi] = mx_pack_sfa_1x(
            sSH[cur][r_lo * 2u + static_cast<uint32_t>(ks)],
            sSH[cur][(r_lo + 8u) * 2u + static_cast<uint32_t>(ks)],
            static_cast<int>(t));
      }
      #pragma unroll
      for (int np16 = 0; np16 < 4; ++np16) {
        uint32_t bf_f[4];
        const uint32_t nrow = wn * 64u + static_cast<uint32_t>(np16 * 16) + lm_bn;
        mx_ldsm_x4(bf_f, mx_smem_u32(sW[cur] + mx_swz<4>(static_cast<int>(nrow), ks * 2 + static_cast<int>(lm_bk))));
        const uint32_t n_s0 = wn * 64u + static_cast<uint32_t>(np16 * 16) + g;
        const uint32_t sfb0 = mx_pack_sfb_1x(sSW[cur][n_s0 * 2u + static_cast<uint32_t>(ks)]);
        const uint32_t sfb1 = mx_pack_sfb_1x(sSW[cur][(n_s0 + 8u) * 2u + static_cast<uint32_t>(ks)]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mx_mma16832_mxfp8_ue8m0(acc[mi][np16 * 2 + 0], af[mi], bf_f[0], bf_f[1], sfa[mi], sfb0);
          mx_mma16832_mxfp8_ue8m0(acc[mi][np16 * 2 + 1], af[mi], bf_f[2], bf_f[3], sfa[mi], sfb1);
        }
      }
    }
    if (has_next) {
      sSH[nxt][rs_s * 2u + ks_s] = next_sh_r;
      sSW[nxt][rs_s * 2u + ks_s] = next_sw_r;
      __syncthreads();
    }
  }

  // Fused output gate + residual epilogue (alias-safe when a_out == a_in).
  // Hoist % cond_L modulo outside the j=0..7 loop (8x fewer 64-bit divisions!).
  const uint64_t cs_u = static_cast<uint64_t>(C_s);
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const uint32_t mr0 = m0 + wm * 32u + static_cast<uint32_t>(mi * 16) + g;
    const uint32_t mr1 = mr0 + 8u;
    const bool v0 = (mr0 < T);
    const bool v1 = (mr1 < T);
    const uint64_t row_off0 = static_cast<uint64_t>(mr0) * cs_u;
    const uint64_t row_off1 = static_cast<uint64_t>(mr1) * cs_u;
    uint64_t og_row0 = 0ULL;
    uint64_t og_row1 = 0ULL;
    if (og != nullptr && og_is_per_token) {
      if (v0) {
        const uint64_t ctok0 = (cond_L > 0ULL)
                                   ? ((cond_tok_off + static_cast<uint64_t>(mr0)) % cond_L)
                                   : static_cast<uint64_t>(mr0);
        og_row0 = ctok0 * cs_u;
      }
      if (v1) {
        const uint64_t ctok1 = (cond_L > 0ULL)
                                   ? ((cond_tok_off + static_cast<uint64_t>(mr1)) % cond_L)
                                   : static_cast<uint64_t>(mr1);
        og_row1 = ctok1 * cs_u;
      }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t col = c0 + wn * 64u + static_cast<uint32_t>(j * 8) + 2u * t;
      if (col + 1u < C_s) {
        const float b0 = (og && og_b) ? __ldg(og_b + col) : 0.0f;
        const float b1 = (og && og_b) ? __ldg(og_b + col + 1u) : 0.0f;
        if (v0) {
          float v_0 = acc[mi][j][0], v_1 = acc[mi][j][1];
          const uint64_t off = row_off0 + col;
          if (og != nullptr) {
            const uint32_t ov = *reinterpret_cast<const uint32_t*>(og + og_row0 + col);
            v_0 *= mx_sigmoid_f32(mx_bf16_lo(ov) + b0);
            v_1 *= mx_sigmoid_f32(mx_bf16_hi(ov) + b1);
          }
          if (add_res) {
            const uint32_t rv = *reinterpret_cast<const uint32_t*>(a_in + off);
            v_0 += mx_bf16_lo(rv);
            v_1 += mx_bf16_hi(rv);
          }
          *reinterpret_cast<uint32_t*>(a_out + off) = mx_pack_bf16x2(v_0, v_1);
        }
        if (v1) {
          float v_2 = acc[mi][j][2], v_3 = acc[mi][j][3];
          const uint64_t off = row_off1 + col;
          if (og != nullptr) {
            const uint32_t ov = *reinterpret_cast<const uint32_t*>(og + og_row1 + col);
            v_2 *= mx_sigmoid_f32(mx_bf16_lo(ov) + b0);
            v_3 *= mx_sigmoid_f32(mx_bf16_hi(ov) + b1);
          }
          if (add_res) {
            const uint32_t rv = *reinterpret_cast<const uint32_t*>(a_in + off);
            v_2 += mx_bf16_lo(rv);
            v_3 += mx_bf16_hi(rv);
          }
          *reinterpret_cast<uint32_t*>(a_out + off) = mx_pack_bf16x2(v_2, v_3);
        }
      }
    }
  }
#else
  (void)h_q; (void)sh; (void)w_out_q; (void)sw_out; (void)a_in; (void)og; (void)og_b;
  (void)a_out; (void)T; (void)H; (void)C_s; (void)add_res; (void)og_is_per_token;
  (void)cond_L; (void)cond_tok_off;
#endif
}

// ============================================================================
// W9-C Path B Support (Hybrid Asymmetric Precision: MXFP8 Up + BF16 Down)
//   1. pf_mxfp8_dequant_rows_to_bf16_vec_kernel: uint2 E4M3 -> uint4 BF16
//      (4 threads per block-32, hardware cvt.rn.f16x2.e4m3x2 + UE8M0 scale).
//   2. pf_diff_og_res_vec_u4_kernel: vectorized uint4 gated-residual epilogue
//      a_out = (add_res ? a_in : 0) + (og ? sigmoid(og[ctok] + og_b) : 1) * delta
//      (alias-safe when a_out == a_in; hoisted % cond_L per row).
// ============================================================================
__global__ void __launch_bounds__(256)
pf_mxfp8_dequant_rows_to_bf16_vec_kernel(
    const uint8_t* __restrict__ src_q,
    const uint8_t* __restrict__ src_s,
    bf* __restrict__ dst_bf16,
    uint64_t num_blk32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint64_t total_thr = num_blk32 << 2;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total_thr; idx += stride) {
    const uint64_t blk = idx >> 2;
    const uint32_t sub = static_cast<uint32_t>(idx & 3u);
    const uint8_t e = __ldg(src_s + blk);
    const uint64_t elem_off = (blk << 5) + (static_cast<uint64_t>(sub) << 3);
    const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(src_q + elem_off));
    uint4 out_u;
    out_u.x = pf_dequant_e4m3x2_ue8m0_to_bf16x2_reg(static_cast<uint16_t>(q2.x & 0xffffu), e);
    out_u.y = pf_dequant_e4m3x2_ue8m0_to_bf16x2_reg(static_cast<uint16_t>(q2.x >> 16), e);
    out_u.z = pf_dequant_e4m3x2_ue8m0_to_bf16x2_reg(static_cast<uint16_t>(q2.y & 0xffffu), e);
    out_u.w = pf_dequant_e4m3x2_ue8m0_to_bf16x2_reg(static_cast<uint16_t>(q2.y >> 16), e);
    *reinterpret_cast<uint4*>(dst_bf16 + elem_off) = out_u;
  }
#else
  (void)src_q; (void)src_s; (void)dst_bf16; (void)num_blk32;
#endif
}

__global__ void __launch_bounds__(256)
pf_diff_og_res_vec_u4_kernel(
    const bf* __restrict__ delta,
    const bf* a_in,
    const bf* __restrict__ og,
    const float* __restrict__ og_b,
    bf* a_out,
    uint32_t T, uint32_t C_s,
    uint8_t add_res, uint8_t og_is_per_token,
    uint8_t og_u4_ok, uint8_t og_b_u4_ok,
    uint64_t cond_L, uint64_t cond_tok_off) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t n_vec = C_s >> 3;  // C_s % 64 == 0 => n_vec % 8 == 0
  const uint64_t total_vec = static_cast<uint64_t>(T) * n_vec;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ULL;
  for (uint64_t vid = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       vid < total_vec; vid += stride) {
    const uint32_t row = static_cast<uint32_t>(vid / n_vec);
    const uint32_t cv = static_cast<uint32_t>(vid - static_cast<uint64_t>(row) * n_vec);
    const uint32_t col = cv << 3;
    const uint64_t off = vid << 3;

    const uint4 dv = __ldg(reinterpret_cast<const uint4*>(delta + off));
    float f[8] = {mx_bf16_lo(dv.x), mx_bf16_hi(dv.x),
                  mx_bf16_lo(dv.y), mx_bf16_hi(dv.y),
                  mx_bf16_lo(dv.z), mx_bf16_hi(dv.z),
                  mx_bf16_lo(dv.w), mx_bf16_hi(dv.w)};
    if (og != nullptr) {
      const uint64_t ctok = og_is_per_token
                                ? ((cond_L > 0ULL) ? ((cond_tok_off + row) % cond_L) : static_cast<uint64_t>(row))
                                : 0ULL;
      const uint64_t og_off = ctok * static_cast<uint64_t>(C_s) + col;
      uint4 gv;
      if (og_u4_ok) {
        gv = __ldg(reinterpret_cast<const uint4*>(og + og_off));
      } else {
        const uint32_t* gp32 = reinterpret_cast<const uint32_t*>(og + og_off);
        gv = make_uint4(__ldg(gp32 + 0), __ldg(gp32 + 1), __ldg(gp32 + 2), __ldg(gp32 + 3));
      }
      float bv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (og_b != nullptr) {
        if (og_b_u4_ok) {
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(og_b + col));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(og_b + col + 4u));
          bv[0] = b0.x; bv[1] = b0.y; bv[2] = b0.z; bv[3] = b0.w;
          bv[4] = b1.x; bv[5] = b1.y; bv[6] = b1.z; bv[7] = b1.w;
        } else {
          #pragma unroll
          for (int k = 0; k < 8; ++k) bv[k] = __ldg(og_b + col + static_cast<uint32_t>(k));
        }
      }
      f[0] *= mx_sigmoid_f32(mx_bf16_lo(gv.x) + bv[0]);
      f[1] *= mx_sigmoid_f32(mx_bf16_hi(gv.x) + bv[1]);
      f[2] *= mx_sigmoid_f32(mx_bf16_lo(gv.y) + bv[2]);
      f[3] *= mx_sigmoid_f32(mx_bf16_hi(gv.y) + bv[3]);
      f[4] *= mx_sigmoid_f32(mx_bf16_lo(gv.z) + bv[4]);
      f[5] *= mx_sigmoid_f32(mx_bf16_hi(gv.z) + bv[5]);
      f[6] *= mx_sigmoid_f32(mx_bf16_lo(gv.w) + bv[6]);
      f[7] *= mx_sigmoid_f32(mx_bf16_hi(gv.w) + bv[7]);
    }
    if (add_res) {
      const uint4 rv = *reinterpret_cast<const uint4*>(a_in + off);
      f[0] += mx_bf16_lo(rv.x); f[1] += mx_bf16_hi(rv.x);
      f[2] += mx_bf16_lo(rv.y); f[3] += mx_bf16_hi(rv.y);
      f[4] += mx_bf16_lo(rv.z); f[5] += mx_bf16_hi(rv.z);
      f[6] += mx_bf16_lo(rv.w); f[7] += mx_bf16_hi(rv.w);
    }
    uint4 out_u;
    out_u.x = mx_pack_bf16x2(f[0], f[1]);
    out_u.y = mx_pack_bf16x2(f[2], f[3]);
    out_u.z = mx_pack_bf16x2(f[4], f[5]);
    out_u.w = mx_pack_bf16x2(f[6], f[7]);
    *reinterpret_cast<uint4*>(a_out + off) = out_u;
  }
#else
  (void)delta; (void)a_in; (void)og; (void)og_b; (void)a_out;
  (void)T; (void)C_s; (void)add_res; (void)og_is_per_token;
  (void)og_u4_ok; (void)og_b_u4_ok; (void)cond_L; (void)cond_tok_off;
#endif
}

// ============================================================================
// TIER FAST-TURBO 1: Overflow-Proof FP8-f16 TriMul Contraction (1,000 TF)
//   qmax=22.0f, BK=64 FP16 flush -> 64 * 22^2 = 30,976 < 65,504 for ANY L!
//   SMEM: 16 KiB (BM=64, BN=64, BK=64, STAGES=2).
// ============================================================================
template <int C_MID>
__global__ void __launch_bounds__(256, 4)
pf_fp8_f16_trimul_contraction_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ b_q,
    const float* __restrict__ s_a_row,
    const float* __restrict__ s_b_row,
    const bf* __restrict__ residual_bf16,
    bf* __restrict__ out_bf16,
    uint32_t L, uint32_t Lp32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  static_assert(C_MID >= 64 && C_MID <= 512 && (C_MID % 64) == 0,
                "C_MID must be a multiple of 64 in [64, 512]");
  constexpr int BM = 64, BN = 64, BK = kFp8F16BK, kCk = 4;

  extern __shared__ __align__(512) uint8_t smem_raw[];
  uint4* sA = reinterpret_cast<uint4*>(smem_raw);       // 2 x 4 KiB = 8 KiB
  uint4* sB = sA + 2 * BM * kCk;                        // 2 x 4 KiB = 8 KiB

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
  const int lm_bk = (lane >> 3) & 1;

  const uint32_t m0 = blockIdx.y * BM;
  const uint32_t n0 = blockIdx.x * BN;
  const uint32_t ch = blockIdx.z;

  const uint8_t* Ap = a_q + static_cast<uint64_t>(ch) * L * Lp32;
  const uint8_t* Bp = b_q + static_cast<uint64_t>(ch) * L * Lp32;
  const float* sAp = s_a_row + static_cast<uint64_t>(ch) * L;
  const float* sBp = s_b_row + static_cast<uint64_t>(ch) * L;

  auto issue_k = [&](uint32_t k0, int slot) {
    uint4* sa = sA + slot * BM * kCk;
    uint4* sb = sB + slot * BN * kCk;
    const int r = tid >> 2;
    const int c16 = tid & 3;
    const uint32_t gm = m0 + static_cast<uint32_t>(r);
    const uint32_t gn = n0 + static_cast<uint32_t>(r);
    const uint32_t gk = k0 + static_cast<uint32_t>(c16 * 16);
    mx_cp_async16(mx_smem_u32(&sa[mx_swz<kCk>(r, c16)]),
                  Ap + static_cast<uint64_t>(gm < L ? gm : 0u) * Lp32 + gk,
                  (gm < L && gk < Lp32) ? 16u : 0u);
    mx_cp_async16(mx_smem_u32(&sb[mx_swz<kCk>(r, c16)]),
                  Bp + static_cast<uint64_t>(gn < L ? gn : 0u) * Lp32 + gk,
                  (gn < L && gk < Lp32) ? 16u : 0u);
    mx_cp_async_commit();
  };

  float acc[4][4] = {};
  const uint32_t rlo = m0 + static_cast<uint32_t>(wm * 16 + g);
  const uint32_t rhi = rlo + 8u;
  const float sal = (rlo < L) ? __ldg(sAp + rlo) : 0.0f;
  const float sah = (rhi < L) ? __ldg(sAp + rhi) : 0.0f;

  if (Lp32 > 0u) issue_k(0u, 0);
  for (uint32_t k0 = 0u, step = 0u; k0 < Lp32; k0 += BK, ++step) {
    mx_cp_async_wait<0>();
    __syncthreads();
    const int st = static_cast<int>(step & 1u);
    if (k0 + BK < Lp32) issue_k(k0 + BK, st ^ 1);
    const uint4* sa = sA + st * BM * kCk;
    const uint4* sb = sB + st * BN * kCk;

    // BK=64 FP16 accumulation -> mathematically guaranteed <= 30,976 < 65,504!
    uint32_t d16[4][2] = {};
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[4];
      mx_ldsm_x4(af, mx_smem_u32(&sa[mx_swz<kCk>(wm * 16 + lm_r, ks * 2 + lm_c)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf_f[4];
        mx_ldsm_x4(bf_f, mx_smem_u32(&sb[mx_swz<kCk>(wn * 32 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
        mx_mma16832_e4m3_f16(d16[np * 2 + 0], af, bf_f[0], bf_f[1]);
        mx_mma16832_e4m3_f16(d16[np * 2 + 1], af, bf_f[2], bf_f[3]);
      }
    }
    // Flush FP16 partial sums to FP32 every BK=64 step -> overflow-free for ANY L!
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t c0 = n0 + static_cast<uint32_t>(wn * 32 + j * 8 + 2 * t);
      const float sb0 = (c0 < L) ? __ldg(sBp + c0) : 0.0f;
      const float sb1 = (c0 + 1u < L) ? __ldg(sBp + c0 + 1u) : 0.0f;
      const float2 f0 = mx_half2_to_f2(d16[j][0]);
      const float2 f1 = mx_half2_to_f2(d16[j][1]);
      acc[j][0] = fmaf(f0.x, sal * sb0, acc[j][0]);
      acc[j][1] = fmaf(f0.y, sal * sb1, acc[j][1]);
      acc[j][2] = fmaf(f1.x, sah * sb0, acc[j][2]);
      acc[j][3] = fmaf(f1.y, sah * sb1, acc[j][3]);
    }
  }

  bf* dst = out_bf16 + static_cast<uint64_t>(ch) * L * L;
  const bf* res = residual_bf16 ? (residual_bf16 + static_cast<uint64_t>(ch) * L * L) : nullptr;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t c0 = n0 + static_cast<uint32_t>(wn * 32 + j * 8 + 2 * t);
    if (c0 < L) {
      if (rlo < L) {
        float v0 = acc[j][0], v1 = acc[j][1];
        if (res) {
          v0 += __bfloat162float(res[static_cast<uint64_t>(rlo) * L + c0]);
          if (c0 + 1u < L) v1 += __bfloat162float(res[static_cast<uint64_t>(rlo) * L + c0 + 1u]);
        }
        dst[static_cast<uint64_t>(rlo) * L + c0] = __float2bfloat16_rn(v0);
        if (c0 + 1u < L) dst[static_cast<uint64_t>(rlo) * L + c0 + 1u] = __float2bfloat16_rn(v1);
      }
      if (rhi < L) {
        float v2 = acc[j][2], v3 = acc[j][3];
        if (res) {
          v2 += __bfloat162float(res[static_cast<uint64_t>(rhi) * L + c0]);
          if (c0 + 1u < L) v3 += __bfloat162float(res[static_cast<uint64_t>(rhi) * L + c0 + 1u]);
        }
        dst[static_cast<uint64_t>(rhi) * L + c0] = __float2bfloat16_rn(v2);
        if (c0 + 1u < L) dst[static_cast<uint64_t>(rhi) * L + c0 + 1u] = __float2bfloat16_rn(v3);
      }
    }
  }
#else
  (void)a_q; (void)b_q; (void)s_a_row; (void)s_b_row;
  (void)residual_bf16; (void)out_bf16; (void)L; (void)Lp32;
#endif
}

// ============================================================================
// TIER FAST-TURBO 2: Overflow-Proof FP8-f16 PairTrans SwiGLU (1,000 TF)
//   C_Z % 64 == 0 in [64, 512], qmax=22.0f, BK=64 FP16->FP32 flush,
//   PURE FP32 cross-slab acc_y (1 BF16 round at epilogue!), aliased sW = 8 KiB.
// ============================================================================
template <int C_Z>
__global__ void __launch_bounds__(256, (C_Z <= 384) ? 2 : 1)
pf_fp8_f16_pair_swiglu_kernel(
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const uint8_t* __restrict__ w_a_q,
    const uint8_t* __restrict__ w_b_q,
    const uint8_t* __restrict__ w_out_q,
    const float* __restrict__ sw_a,
    const float* __restrict__ sw_b,
    const float* __restrict__ sw_out,
    bf* __restrict__ z_out,
    uint32_t num_tokens, uint32_t H,
    uint8_t norm_kind, uint8_t norm_has_scale, uint8_t norm_has_offset,
    uint8_t add_res, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  static_assert(C_Z >= 64 && C_Z <= 512 && (C_Z % 64) == 0,
                "C_Z must be a multiple of 64 in [64, 512]");
  constexpr int BH = 64;
  constexpr int BM = (C_Z <= 128) ? 64 : 32;
  constexpr int WARP_M = BM / 16;          // 4 or 2
  constexpr int WARP_N = 8 / WARP_M;       // 2 or 4
  constexpr int kN8PerStrip = 64 / (WARP_N * 8);  // 4 or 2
  constexpr int kNp = kN8PerStrip / 2;     // 2 or 1
  constexpr int kCk = C_Z / 16;
  constexpr int kHCk = BH / 16;
  constexpr int kNStrips = C_Z / 64;

  extern __shared__ __align__(512) uint8_t smem_raw[];
  uint4* sX = reinterpret_cast<uint4*>(smem_raw);
  uint4* sW_union = sX + BM * kCk;
  uint4* sWa = sW_union;
  uint4* sWb = sW_union + BH * kHCk;
  uint4* sWo = sW_union;
  uint4* sH = sW_union + 2 * 64 * kHCk;
  float* sSx = reinterpret_cast<float*>(sH + BM * kHCk);  // BM * 4 B <= 256 B
  float* sSh = sSx + BM;                                  // BM * 4 B <= 256 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / WARP_N;
  const int wn = warp & (WARP_N - 1);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
  const int lm_bk = (lane >> 3) & 1;

  const uint32_t tok0 = blockIdx.x * BM;
  const float inv_cz = 1.0f / static_cast<float>(C_Z);

  // 1) Norm + per-row dynamic E4M3 quantization with qmax=22.0f -> sX + sSx (0 spills!).
  for (int r = warp; r < BM; r += 8) {
    const uint32_t tok = tok0 + static_cast<uint32_t>(r);
    const bool lv = (tok < num_tokens);
    float sum = 0.0f, sum_sq = 0.0f;
    if (lv && norm_kind != AFM_PF_NORM_IDENTITY) {
      for (int c = lane; c < C_Z; c += 32) {
        const float v = __bfloat162float(__ldg(z_in + static_cast<uint64_t>(tok) * C_Z + c));
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
      }
    }
    float mu = 0.0f, rs = 0.0f;
    if (norm_kind == AFM_PF_NORM_IDENTITY) {
      rs = lv ? 1.0f : 0.0f;
    } else {
      mu = (norm_kind == AFM_PF_NORM_LN && lv) ? (mx_warp_sum(sum) * inv_cz) : 0.0f;
      float var = 0.0f;
      if (norm_kind == AFM_PF_NORM_LN && lv) {
        for (int c = lane; c < C_Z; c += 32) {
          const float d = __bfloat162float(__ldg(z_in + static_cast<uint64_t>(tok) * C_Z + c)) - mu;
          var = fmaf(d, d, var);
        }
        var = mx_warp_sum(var) * inv_cz;
      } else if (lv) {
        var = mx_warp_sum(sum_sq) * inv_cz;
      }
      rs = lv ? rsqrtf(var + eps) : 0.0f;
    }
    float am = 0.0f;
    if (lv) {
      for (int c = lane; c < C_Z; c += 32) {
        const float gv = (norm_has_scale && ln_s && norm_kind != AFM_PF_NORM_IDENTITY) ? __ldg(ln_s + c) : 1.0f;
        const float bv = (norm_has_offset && ln_b && norm_kind == AFM_PF_NORM_LN) ? __ldg(ln_b + c) : 0.0f;
        const float y = (__bfloat162float(__ldg(z_in + static_cast<uint64_t>(tok) * C_Z + c)) - mu) * rs * gv + bv;
        am = fmaxf(am, fabsf(y));
      }
    }
    am = mx_warp_max(am);
    const float inv_s = mx_safe_inv_s(am, kFp8F16Qmax);
    if (lane == 0) sSx[r] = mx_safe_s(am, kFp8F16Qmax);
    for (int u = 0; u < C_Z / 32; ++u) {
      const int c = u * 32 + lane;
      float y = 0.0f;
      if (lv) {
        const float gv = (norm_has_scale && ln_s && norm_kind != AFM_PF_NORM_IDENTITY) ? __ldg(ln_s + c) : 1.0f;
        const float bv = (norm_has_offset && ln_b && norm_kind == AFM_PF_NORM_LN) ? __ldg(ln_b + c) : 0.0f;
        y = (__bfloat162float(__ldg(z_in + static_cast<uint64_t>(tok) * C_Z + c)) - mu) * rs * gv + bv;
      }
      const uint32_t q0 = mx_pack_e4m3x2(y * inv_s, 0.0f) & 0xffu;
      const uint32_t b1 = __shfl_down_sync(0xffffffffu, q0, 1);
      const uint32_t b2 = __shfl_down_sync(0xffffffffu, q0, 2);
      const uint32_t b3 = __shfl_down_sync(0xffffffffu, q0, 3);
      if ((lane & 3) == 0) {
        const uint32_t q4 = q0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        reinterpret_cast<uint32_t*>(&sX[mx_swz<kCk>(r, u * 2 + (lane >> 4))])[(lane & 15) >> 2] = q4;
      }
    }
  }
  __syncthreads();

  const int r_lo = wm * 16 + g;
  const int r_hi = r_lo + 8;

  // PURE FP32 cross-slab accumulator (zero compounding BF16 roundings!).
  float acc_y[kNStrips][kN8PerStrip][4];
  #pragma unroll
  for (int ns = 0; ns < kNStrips; ++ns) {
    #pragma unroll
    for (int u = 0; u < kN8PerStrip; ++u) {
      acc_y[ns][u][0] = acc_y[ns][u][1] = acc_y[ns][u][2] = acc_y[ns][u][3] = 0.0f;
    }
  }

  for (uint32_t h0 = 0u; h0 < H; h0 += BH) {
    float acc_a[kN8PerStrip][4] = {};
    float acc_b[kN8PerStrip][4] = {};
    constexpr int kNK64 = C_Z / kFp8F16BK;
    for (int kb = 0; kb < kNK64; ++kb) {
      for (int idx = tid; idx < 64 * kHCk; idx += 256) {
        const int nr = idx / kHCk;
        const int cc = idx & (kHCk - 1);
        mx_cp_async16_nb(mx_smem_u32(&sWa[mx_swz<kHCk>(nr, cc)]),
                         reinterpret_cast<const uint4*>(w_a_q + static_cast<uint64_t>(h0 + nr) * C_Z + kb * 64) + cc);
        mx_cp_async16_nb(mx_smem_u32(&sWb[mx_swz<kHCk>(nr, cc)]),
                         reinterpret_cast<const uint4*>(w_b_q + static_cast<uint64_t>(h0 + nr) * C_Z + kb * 64) + cc);
      }
      mx_cp_async_commit();
      mx_cp_async_wait<0>();
      __syncthreads();

      // Process W_a then W_b sequentially to reuse d16/b_f regs (eliminates 256/384/512 spills!).
      const float sx_lo = sSx[r_lo];
      const float sx_hi = sSx[r_hi];
      {
        uint32_t d16[kN8PerStrip][2] = {};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t af[4];
          mx_ldsm_x4(af, mx_smem_u32(&sX[mx_swz<kCk>(wm * 16 + lm_r, (kb * 2 + ks) * 2 + lm_c)]));
          #pragma unroll
          for (int np = 0; np < kNp; ++np) {
            uint32_t b_f[4];
            const int row_b = wn * (kN8PerStrip * 8) + np * 16;
            mx_ldsm_x4(b_f, mx_smem_u32(&sWa[mx_swz<kHCk>(row_b + lm_bn, ks * 2 + lm_bk)]));
            mx_mma16832_e4m3_f16(d16[np * 2 + 0], af, b_f[0], b_f[1]);
            mx_mma16832_e4m3_f16(d16[np * 2 + 1], af, b_f[2], b_f[3]);
          }
        }
        #pragma unroll
        for (int j = 0; j < kN8PerStrip; ++j) {
          const uint32_t hcol = h0 + static_cast<uint32_t>(wn * (kN8PerStrip * 8) + j * 8 + 2 * t);
          const float2 sva = __ldg(reinterpret_cast<const float2*>(sw_a + hcol));
          const float2 fa0 = mx_half2_to_f2(d16[j][0]);
          const float2 fa1 = mx_half2_to_f2(d16[j][1]);
          acc_a[j][0] = fmaf(fa0.x, sx_lo * sva.x, acc_a[j][0]);
          acc_a[j][1] = fmaf(fa0.y, sx_lo * sva.y, acc_a[j][1]);
          acc_a[j][2] = fmaf(fa1.x, sx_hi * sva.x, acc_a[j][2]);
          acc_a[j][3] = fmaf(fa1.y, sx_hi * sva.y, acc_a[j][3]);
        }
      }
      {
        uint32_t d16[kN8PerStrip][2] = {};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t af[4];
          mx_ldsm_x4(af, mx_smem_u32(&sX[mx_swz<kCk>(wm * 16 + lm_r, (kb * 2 + ks) * 2 + lm_c)]));
          #pragma unroll
          for (int np = 0; np < kNp; ++np) {
            uint32_t b_f[4];
            const int row_b = wn * (kN8PerStrip * 8) + np * 16;
            mx_ldsm_x4(b_f, mx_smem_u32(&sWb[mx_swz<kHCk>(row_b + lm_bn, ks * 2 + lm_bk)]));
            mx_mma16832_e4m3_f16(d16[np * 2 + 0], af, b_f[0], b_f[1]);
            mx_mma16832_e4m3_f16(d16[np * 2 + 1], af, b_f[2], b_f[3]);
          }
        }
        #pragma unroll
        for (int j = 0; j < kN8PerStrip; ++j) {
          const uint32_t hcol = h0 + static_cast<uint32_t>(wn * (kN8PerStrip * 8) + j * 8 + 2 * t);
          const float2 svb = __ldg(reinterpret_cast<const float2*>(sw_b + hcol));
          const float2 fb0 = mx_half2_to_f2(d16[j][0]);
          const float2 fb1 = mx_half2_to_f2(d16[j][1]);
          acc_b[j][0] = fmaf(fb0.x, sx_lo * svb.x, acc_b[j][0]);
          acc_b[j][1] = fmaf(fb0.y, sx_lo * svb.y, acc_b[j][1]);
          acc_b[j][2] = fmaf(fb1.x, sx_hi * svb.x, acc_b[j][2]);
          acc_b[j][3] = fmaf(fb1.y, sx_hi * svb.y, acc_b[j][3]);
        }
      }
      __syncthreads();
    }

    // FP32 SiLU(a) * b + qmax=22.0f row-scale across BH=64 slice!
    float y_lo[kN8PerStrip * 2], y_hi[kN8PerStrip * 2];
    float am_lo = 0.0f, am_hi = 0.0f;
    #pragma unroll
    for (int j = 0; j < kN8PerStrip; ++j) {
      y_lo[j * 2 + 0] = mx_silu_f32(acc_a[j][0]) * acc_b[j][0];
      y_lo[j * 2 + 1] = mx_silu_f32(acc_a[j][1]) * acc_b[j][1];
      y_hi[j * 2 + 0] = mx_silu_f32(acc_a[j][2]) * acc_b[j][2];
      y_hi[j * 2 + 1] = mx_silu_f32(acc_a[j][3]) * acc_b[j][3];
      am_lo = fmaxf(am_lo, fmaxf(fabsf(y_lo[j * 2 + 0]), fabsf(y_lo[j * 2 + 1])));
      am_hi = fmaxf(am_hi, fmaxf(fabsf(y_hi[j * 2 + 0]), fabsf(y_hi[j * 2 + 1])));
    }
    am_lo = mx_quad_max(am_lo);
    am_hi = mx_quad_max(am_hi);
    float* sAmTmp = reinterpret_cast<float*>(sWa);
    if (t == 0) {
      sAmTmp[r_lo * WARP_N + wn] = am_lo;
      sAmTmp[r_hi * WARP_N + wn] = am_hi;
    }
    __syncthreads();
    float ml = 0.0f, mh = 0.0f;
    #pragma unroll
    for (int w_i = 0; w_i < WARP_N; ++w_i) {
      ml = fmaxf(ml, sAmTmp[r_lo * WARP_N + w_i]);
      mh = fmaxf(mh, sAmTmp[r_hi * WARP_N + w_i]);
    }
    const float inv_hl = mx_safe_inv_s(ml, kFp8F16Qmax);
    const float inv_hh = mx_safe_inv_s(mh, kFp8F16Qmax);
    if (wn == 0 && t == 0) {
      sSh[r_lo] = mx_safe_s(ml, kFp8F16Qmax);
      sSh[r_hi] = mx_safe_s(mh, kFp8F16Qmax);
    }
    #pragma unroll
    for (int j = 0; j < kN8PerStrip; ++j) {
      const int c_off = wn * (kN8PerStrip * 8) + j * 8 + 2 * t;
      const uint16_t ql = static_cast<uint16_t>(mx_pack_e4m3x2(y_lo[j * 2 + 0] * inv_hl, y_lo[j * 2 + 1] * inv_hl));
      const uint16_t qh = static_cast<uint16_t>(mx_pack_e4m3x2(y_hi[j * 2 + 0] * inv_hh, y_hi[j * 2 + 1] * inv_hh));
      reinterpret_cast<uint16_t*>(&sH[mx_swz<kHCk>(r_lo, c_off >> 4)])[(c_off & 15) >> 1] = ql;
      reinterpret_cast<uint16_t*>(&sH[mx_swz<kHCk>(r_hi, c_off >> 4)])[(c_off & 15) >> 1] = qh;
    }
    __syncthreads();

    const float sh_lo = sSh[r_lo];
    const float sh_hi = sSh[r_hi];
    for (int n0 = 0; n0 < C_Z; n0 += 64) {
      const int n_grp = n0 >> 6;
      const int slot = n_grp & 1;
      uint4* swo = sWo + slot * 64 * kHCk;
      for (int idx = tid; idx < 64 * kHCk; idx += 256) {
        const int nr = idx / kHCk;
        const int cc = idx & (kHCk - 1);
        mx_cp_async16_nb(mx_smem_u32(&swo[mx_swz<kHCk>(nr, cc)]),
                         reinterpret_cast<const uint4*>(w_out_q + static_cast<uint64_t>(n0 + nr) * H + h0) + cc);
      }
      mx_cp_async_commit();
      mx_cp_async_wait<0>();
      __syncthreads();

      uint32_t do16[kN8PerStrip][2] = {};
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af[4];
        mx_ldsm_x4(af, mx_smem_u32(&sH[mx_swz<kHCk>(wm * 16 + lm_r, ks * 2 + lm_c)]));
        #pragma unroll
        for (int np = 0; np < kNp; ++np) {
          uint32_t bo[4];
          const int row_b = wn * (kN8PerStrip * 8) + np * 16;
          mx_ldsm_x4(bo, mx_smem_u32(&swo[mx_swz<kHCk>(row_b + lm_bn, ks * 2 + lm_bk)]));
          mx_mma16832_e4m3_f16(do16[np * 2 + 0], af, bo[0], bo[1]);
          mx_mma16832_e4m3_f16(do16[np * 2 + 1], af, bo[2], bo[3]);
        }
      }
      #pragma unroll
      for (int u = 0; u < kN8PerStrip; ++u) {
        const int col = n0 + wn * (kN8PerStrip * 8) + u * 8 + 2 * t;
        const float2 swo_v = __ldg(reinterpret_cast<const float2*>(sw_out + col));
        const float2 f0 = mx_half2_to_f2(do16[u][0]);
        const float2 f1 = mx_half2_to_f2(do16[u][1]);
        acc_y[n_grp][u][0] = fmaf(f0.x, sh_lo * swo_v.x, acc_y[n_grp][u][0]);
        acc_y[n_grp][u][1] = fmaf(f0.y, sh_lo * swo_v.y, acc_y[n_grp][u][1]);
        acc_y[n_grp][u][2] = fmaf(f1.x, sh_hi * swo_v.x, acc_y[n_grp][u][2]);
        acc_y[n_grp][u][3] = fmaf(f1.y, sh_hi * swo_v.y, acc_y[n_grp][u][3]);
      }
      __syncthreads();
    }
  }

  const uint32_t tok_lo = tok0 + static_cast<uint32_t>(r_lo);
  const uint32_t tok_hi = tok0 + static_cast<uint32_t>(r_hi);
  for (int n_grp = 0; n_grp < kNStrips; ++n_grp) {
    #pragma unroll
    for (int u = 0; u < kN8PerStrip; ++u) {
      const int col = n_grp * 64 + wn * (kN8PerStrip * 8) + u * 8 + 2 * t;
      if (tok_lo < num_tokens) {
        float v0 = acc_y[n_grp][u][0], v1 = acc_y[n_grp][u][1];
        if (add_res) {
          const uint32_t zr = *reinterpret_cast<const uint32_t*>(z_in + static_cast<uint64_t>(tok_lo) * C_Z + col);
          v0 += mx_bf16_lo(zr);
          v1 += mx_bf16_hi(zr);
        }
        *reinterpret_cast<uint32_t*>(z_out + static_cast<uint64_t>(tok_lo) * C_Z + col) = mx_pack_bf16x2(v0, v1);
      }
      if (tok_hi < num_tokens) {
        float v2 = acc_y[n_grp][u][2], v3 = acc_y[n_grp][u][3];
        if (add_res) {
          const uint32_t zr = *reinterpret_cast<const uint32_t*>(z_in + static_cast<uint64_t>(tok_hi) * C_Z + col);
          v2 += mx_bf16_lo(zr);
          v3 += mx_bf16_hi(zr);
        }
        *reinterpret_cast<uint32_t*>(z_out + static_cast<uint64_t>(tok_hi) * C_Z + col) = mx_pack_bf16x2(v2, v3);
      }
    }
  }
#else
  (void)z_in; (void)ln_s; (void)ln_b; (void)w_a_q; (void)w_b_q; (void)w_out_q;
  (void)sw_a; (void)sw_b; (void)sw_out; (void)z_out;
  (void)num_tokens; (void)H; (void)norm_kind; (void)norm_has_scale; (void)norm_has_offset;
  (void)add_res; (void)eps;
#endif
}

#endif  // __CUDACC__

}  // namespace ariax_formers::pf::mxfp8
