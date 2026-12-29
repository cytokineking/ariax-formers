// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Hopper (sm_90a) WGMMA + TMA Wide Pairformer (C_z in {256, 384, 512}) and
// Diffusion FFN (C_s=768, H=1536) Kernels:
//   1. pf_wide_swiglu_up_sm90a:
//      BM=64, BN=128, BK=64 wgmma.mma_async.m64n128k16 with double-buffered
//      SMEM staging (49 KiB <= 108 KiB, dual-CTA resident) + fused silu(a)*b
//      epilogue eliminating the 4C materialized up-projection buffer!
//   2. pf_wide_trimul_proj_sm90a:
//      BM=64, BN=128, BK=64 wgmma.mma_async + in-register FP32 LayerNorm +
//      fused p * sigmoid(g) gating (49 KiB <= 108 KiB, dual-CTA resident).
//   3. pf_diff_ffn_sm90a:
//      Diffusion Up+SwiGLU (BM=64 or BM=128, 49 / 65.5 KiB <= 108 KiB) &
//      Down+GateRes with fused gated residual write in registers.
//
// Resource & Safety Invariants:
//   - ALL Hopper wgmma / TMA / mbarrier device code strictly guarded by:
//       #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)
//   - 0 B local spills (fixed unrolled float acc[64]), REG <= 168, SMEM <= 108 KiB.
//   - Gated by AFM_HOPPER_WIDE=off|auto|on|profile (default off).
//   - Zero raw cudaMalloc/cudaFree/sync/getenv inside CUDA Graph capture.
#pragma once

#include <cstddef>
#include <cstdint>

#include "../../abi/afm_pairformer_v2_api.h"

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace ariax_formers::pf {

enum AfmHopperWideMode : int32_t {
  AFM_HOPPER_WIDE_OFF = 0,
  AFM_HOPPER_WIDE_AUTO = 1,
  AFM_HOPPER_WIDE_PROFILE = 2,
};

enum AfmSm90aDiffFfnKind : uint32_t {
  AFM_SM90A_DIFF_FFN_UP_SWIGLU = 0u,
  AFM_SM90A_DIFF_FFN_DOWN_GATE_RES = 1u,
};

// Tile & dual-CTA Hopper SMEM budgets (all strictly <= 108 KiB = 110,592 B).
inline constexpr uint32_t kHopperWideMaxSmemBytes = 108u * 1024u;
inline constexpr uint32_t kHopperWideBm64 = 64u;
inline constexpr uint32_t kHopperWideBm128 = 128u;
inline constexpr uint32_t kHopperWideBn = 128u;
inline constexpr uint32_t kHopperWideBk = 64u;

// sA[2][64][64] (16 KiB) + sB[2][128][64] (32 KiB) + stats/mbar (1 KiB) = 49 KiB.
inline constexpr uint32_t kHopperWideSmemBm64Bytes =
    2u * kHopperWideBm64 * kHopperWideBk * 2u +
    2u * kHopperWideBn * kHopperWideBk * 2u +
    1024u;
// sA[2][128][64] (32 KiB) + sB[2][128][64] (32 KiB) + stats/mbar (1.5 KiB) = 65.5 KiB.
inline constexpr uint32_t kHopperWideSmemBm128Bytes =
    2u * kHopperWideBm128 * kHopperWideBk * 2u +
    2u * kHopperWideBn * kHopperWideBk * 2u +
    1536u;

static_assert(kHopperWideSmemBm64Bytes <= kHopperWideMaxSmemBytes,
              "Hopper wide BM=64 SMEM must be <= 108 KiB for dual-CTA residency");
static_assert(kHopperWideSmemBm128Bytes <= kHopperWideMaxSmemBytes,
              "Hopper wide BM=128 SMEM must be <= 108 KiB");

// Maximum register budget target per thread (paired with -maxrregcount=168 in build.py).
inline constexpr uint32_t kHopperWideMaxRegsPerThread = 168u;

inline constexpr bool afm_sm90a_is_wide_cz(uint32_t C_z) noexcept {
  return (C_z == 256u) || (C_z == 384u) || (C_z == 512u);
}

inline constexpr bool afm_sm90a_wide_swiglu_eligible(
    int32_t arch_id, uint32_t M, uint32_t C_z, uint32_t H) noexcept {
  return (arch_id == 90) && (M > 0u) && afm_sm90a_is_wide_cz(C_z) &&
         (H >= 64u) && ((H & 63u) == 0u);
}

inline constexpr bool afm_sm90a_wide_trimul_eligible(
    int32_t arch_id, uint32_t M, uint32_t C_z, uint32_t C_mid) noexcept {
  return (arch_id == 90) && (M > 0u) && afm_sm90a_is_wide_cz(C_z) &&
         (C_mid >= 64u) && ((C_mid & 63u) == 0u);
}

inline constexpr bool afm_sm90a_diff_ffn_eligible(
    int32_t arch_id, uint32_t M, uint32_t C_s, uint32_t H) noexcept {
  return (arch_id == 90) && (M > 0u) &&
         (C_s >= 64u) && ((C_s & 63u) == 0u) &&
         (H >= 64u) && ((H & 63u) == 0u);
}

inline constexpr uint32_t afm_sm90a_wide_smem_bytes(bool use_bm128) noexcept {
  return use_bm128 ? kHopperWideSmemBm128Bytes : kHopperWideSmemBm64Bytes;
}

// Parse AFM_HOPPER_WIDE=off|auto|on|profile (defaults to AFM_HOPPER_WIDE_OFF).
inline int32_t afm_sm90a_parse_hopper_wide_mode(const char* raw) noexcept {
  if (!raw || raw[0] == '\0') return AFM_HOPPER_WIDE_OFF;
  if ((raw[0] == 'a' || raw[0] == 'A') &&
      (raw[1] == 'u' || raw[1] == 'U') &&
      (raw[2] == 't' || raw[2] == 'T') &&
      (raw[3] == 'o' || raw[3] == 'O') &&
      raw[4] == '\0') {
    return AFM_HOPPER_WIDE_AUTO;
  }
  if (((raw[0] == 'o' || raw[0] == 'O') &&
       (raw[1] == 'n' || raw[1] == 'N') &&
       raw[2] == '\0') ||
      (raw[0] == '1' && raw[1] == '\0')) {
    return AFM_HOPPER_WIDE_AUTO;
  }
  if (((raw[0] == 'o' || raw[0] == 'O') &&
       (raw[1] == 'f' || raw[1] == 'F') &&
       (raw[2] == 'f' || raw[2] == 'F') &&
       raw[3] == '\0') ||
      (raw[0] == '0' && raw[1] == '\0')) {
    return AFM_HOPPER_WIDE_OFF;
  }
  if ((raw[0] == 'p' || raw[0] == 'P') &&
      (raw[1] == 'r' || raw[1] == 'R') &&
      (raw[2] == 'o' || raw[2] == 'O') &&
      (raw[3] == 'f' || raw[3] == 'F') &&
      (raw[4] == 'i' || raw[4] == 'I') &&
      (raw[5] == 'l' || raw[5] == 'L') &&
      (raw[6] == 'e' || raw[6] == 'E') &&
      raw[7] == '\0') {
    return AFM_HOPPER_WIDE_PROFILE;
  }
  return AFM_HOPPER_WIDE_OFF;
}

struct AfmSm90aWideSwigluParams {
  uint32_t M = 0u;
  uint32_t C_z = 256u;              // 256, 384, or 512.
  uint32_t H = 1024u;               // Multiple of 64.
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t has_scale = 1u;
  uint8_t has_offset = 0u;
  uint8_t _pad[5] = {};
  float eps = 1e-5f;
  const float* ln_s = nullptr;      // [C_z] FP32 (nullable).
  const float* ln_b = nullptr;      // [C_z] FP32 (nullable).
  const void* x_in = nullptr;       // [M, C_z] BF16.
  const void* w_a = nullptr;        // [H, C_z] BF16 (silu branch).
  const void* w_b = nullptr;        // [H, C_z] BF16 (linear gate branch).
  const float* b_a = nullptr;       // [H] FP32 (nullable).
  const float* b_b = nullptr;       // [H] FP32 (nullable).
  void* h_out = nullptr;            // [M, H] BF16 fused silu(a)*b output.
};

struct AfmSm90aWideTrimulParams {
  uint32_t M = 0u;
  uint32_t C_z = 256u;              // 256, 384, or 512.
  uint32_t C_mid = 128u;            // Multiple of 64.
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t has_scale = 1u;
  uint8_t has_offset = 0u;
  uint8_t _pad[5] = {};
  float eps = 1e-5f;
  const float* ln_s = nullptr;      // [C_z] FP32 (nullable).
  const float* ln_b = nullptr;      // [C_z] FP32 (nullable).
  const void* z_in = nullptr;       // [M, C_z] BF16.
  const void* w_p = nullptr;        // [C_mid, C_z] BF16 (value proj).
  const void* w_g = nullptr;        // [C_mid, C_z] BF16 (sigmoid gate proj).
  const float* b_p = nullptr;       // [C_mid] FP32 (nullable).
  const float* b_g = nullptr;       // [C_mid] FP32 (nullable).
  void* out = nullptr;              // [M, C_mid] BF16 fused p * sigmoid(g).
};

struct AfmSm90aDiffFfnParams {
  uint32_t M = 0u;
  uint32_t C_s = 768u;              // Multiple of 64 (default 768).
  uint32_t H = 1536u;               // Multiple of 64 (default 1536).
  uint32_t kind = AFM_SM90A_DIFF_FFN_UP_SWIGLU;
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t has_scale = 1u;
  uint8_t has_offset = 0u;
  uint8_t gate_apply_sigmoid = 0u;  // Mode 1: 1 applies sigmoid(gate), 0 uses pre-activated gate.
  uint8_t use_bm128 = 0u;           // 0: auto (BM=128 when M >= 512 on UP_SWIGLU); 1: force BM=128.
  uint8_t _pad[3] = {};
  float eps = 1e-5f;
  const float* ln_s = nullptr;      // [C_s] FP32 (nullable, mode 0).
  const float* ln_b = nullptr;      // [C_s] FP32 (nullable, mode 0).
  const void* x_in = nullptr;       // Mode 0: [M, C_s] BF16; Mode 1: [M, H] BF16.
  const void* w_a = nullptr;        // Mode 0: [H, C_s] BF16; Mode 1: [C_s, H] BF16 (w_out).
  const void* w_b = nullptr;        // Mode 0: [H, C_s] BF16; Mode 1: nullptr.
  const float* b_a = nullptr;       // Mode 0: [H] FP32; Mode 1: [C_s] FP32 (b_out, nullable).
  const float* b_b = nullptr;       // Mode 0: [H] FP32 (nullable); Mode 1: nullptr.
  const void* residual = nullptr;   // Mode 1: [M, C_s] BF16 (nullable).
  const void* gate = nullptr;       // Mode 1: [M, C_s] BF16 (nullable).
  void* out = nullptr;              // Mode 0: [M, H] BF16; Mode 1: [M, C_s] BF16.
};

// Runtime mode override hooks (for W16-I / core/env.py init-time wiring).
void afm_sm90a_set_hopper_wide_mode(int32_t mode) noexcept;
int32_t afm_sm90a_get_hopper_wide_mode() noexcept;

// Clean C++ dispatch entrypoints ready for W16-I registration in sm90a_table.cpp.
int32_t afm_sm90a_wide_swiglu_up(
    const AfmSm90aWideSwigluParams& p,
    void* stream) noexcept;

int32_t afm_sm90a_wide_trimul_proj(
    const AfmSm90aWideTrimulParams& p,
    void* stream) noexcept;

int32_t afm_sm90a_diff_ffn(
    const AfmSm90aDiffFfnParams& p,
    void* stream) noexcept;

}  // namespace ariax_formers::pf
