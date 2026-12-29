// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Shared header for Blackwell sm_120a fused MXFP8 OuterProductMean (OPM).
// Pure C++20 host-includable (zero CUDA/cuBLAS/Torch/XLA headers required).
#pragma once

#include <cstdint>

namespace tc2::trunk {

inline constexpr int kOpmMxC = 32;
inline constexpr int kOpmMxMaxSmem48K = 48 * 1024;  // 49,152 B
inline constexpr float kOpmMxInv448 = 1.0f / 448.0f;
inline constexpr float kOpmMxUe8m0Floor = 1e-12f;
// Performance guard: keep 16-bit opmFusedH16K OFF on sm_120a (+1.1% slower).
inline constexpr bool kOpmMxEnableH16KOnSm120 = false;

inline constexpr uint32_t opm_mx_pad_s32(uint32_t S) noexcept {
  return (S + 31u) & ~31u;
}
inline constexpr bool opm_mx_is_valid_cm(int32_t c_m) noexcept {
  return c_m == 64 || c_m == 128 || c_m == 192 || c_m == 256;
}
inline constexpr bool opm_mx_is_valid_cz(int32_t c_z) noexcept {
  return c_z == 64 || c_z == 128 || c_z == 256 || c_z == 384 || c_z == 448 || c_z == 512;
}
inline constexpr int opm_mx_smem_bytes_proj(int32_t c_m) noexcept {
  // sM [32, c_m + 1] FP32 (bank-conflict-free stride!) + meta (256 B) <= 33,152 B.
  return 32 * (c_m + 1) * 4 + 256;
}
inline constexpr int opm_mx_smem_bytes_fwd(int32_t c_z) noexcept {
  // sO [16, 1024] (16K) + sSo [16, 32] (512 B) + aliased sW_union (8K) + sMeta (512 B) = 25 KiB.
  return (c_z > 0) ? (16384 + 512 + 8192 + 512) : 0;
}

static_assert(opm_mx_smem_bytes_proj(256) <= kOpmMxMaxSmem48K,
              "OPM MXFP8 proj SMEM exceeds 48 KiB");
static_assert(opm_mx_smem_bytes_fwd(64) <= kOpmMxMaxSmem48K,
              "OPM MXFP8 fwd(64) SMEM exceeds 48 KiB");
static_assert(opm_mx_smem_bytes_fwd(128) <= kOpmMxMaxSmem48K,
              "OPM MXFP8 fwd(128) SMEM exceeds 48 KiB");
static_assert(opm_mx_smem_bytes_fwd(256) <= kOpmMxMaxSmem48K,
              "OPM MXFP8 fwd(256) SMEM exceeds 48 KiB");
static_assert(opm_mx_smem_bytes_fwd(384) <= kOpmMxMaxSmem48K,
              "OPM MXFP8 fwd(384) SMEM exceeds 48 KiB");
static_assert(opm_mx_smem_bytes_fwd(448) <= kOpmMxMaxSmem48K,
              "OPM MXFP8 fwd(448) SMEM exceeds 48 KiB");
static_assert(opm_mx_smem_bytes_fwd(512) <= kOpmMxMaxSmem48K,
              "OPM MXFP8 fwd(512) SMEM exceeds 48 KiB");
static_assert(!kOpmMxEnableH16KOnSm120,
              "Performance guard: opmFusedH16K must stay OFF on sm_120a");

inline bool opm_mx_add_bytes(uint64_t* cur, uint64_t count, uint64_t elem_size) noexcept {
  if (count > UINT64_MAX / elem_size) return false;
  const uint64_t bytes = count * elem_size;
  const uint64_t aligned = (*cur + 255ULL) & ~255ULL;
  if (aligned < *cur || bytes > UINT64_MAX - aligned) return false;
  *cur = aligned + bytes;
  return true;
}

inline constexpr uint64_t opm_mx_wout_q_bytes(int32_t c_z) noexcept {
  return (c_z > 0) ? (static_cast<uint64_t>(c_z) * 1024ULL) : 0ULL;
}
inline constexpr uint64_t opm_mx_sw_out_bytes(int32_t c_z) noexcept {
  return (c_z > 0) ? (static_cast<uint64_t>(c_z) * 32ULL) : 0ULL;
}

inline bool opm_mx_scratch_bytes(
    uint32_t S, uint32_t L, int32_t c_z, bool need_wout_q, uint64_t* out_bytes) noexcept {
  if (!out_bytes || S == 0u || L == 0u || !opm_mx_is_valid_cz(c_z)) return false;
  const uint64_t s32 = static_cast<uint64_t>(opm_mx_pad_s32(S));
  const uint64_t n_s32 = s32 >> 5;
  const uint64_t l_u = static_cast<uint64_t>(L);
  if (l_u > UINT64_MAX / kOpmMxC) return false;
  const uint64_t lc = l_u * kOpmMxC;
  uint64_t cur = 0ULL;
  if (!opm_mx_add_bytes(&cur, lc, s32) ||
      !opm_mx_add_bytes(&cur, lc, s32) ||
      !opm_mx_add_bytes(&cur, lc, n_s32) ||
      !opm_mx_add_bytes(&cur, lc, n_s32)) {
    return false;
  }
  if (need_wout_q) {
    const uint64_t cz_u = static_cast<uint64_t>(c_z);
    if (!opm_mx_add_bytes(&cur, cz_u, 1024ULL) ||
        !opm_mx_add_bytes(&cur, cz_u, 32ULL)) {
      return false;
    }
  }
  *out_bytes = (cur + 255ULL) & ~255ULL;
  return true;
}

struct MxFp8FusedOpmParams {
  uint32_t S = 0u;                      // MSA depth [1..5120]
  uint32_t L = 0u;                      // Sequence length [1..2048]
  uint32_t c_m = 0u;                    // {64, 128, 192, 256}
  uint32_t c_opm = 32u;                 // Must be 32
  uint32_t c_z = 0u;                    // {64, 128, 256, 384, 448, 512}
  uint8_t norm_kind = 0u;               // 0=LN, 1=RMS, 2=Identity
  uint8_t norm_has_scale = 1u;
  uint8_t norm_has_offset = 0u;
  uint8_t bias_after_mean = 0u;         // 0: (O@W + b) / (eps + n), 1: O@W/(eps+n) + b
  uint8_t add_res = 1u;
  uint8_t w_out_is_clcrf = 0u;          // 0: [C_z, 1024] row-major, 1: [32, 32, C_z]
  uint8_t _pad[2] = {};
  float eps = 1e-5f;
  const void* m_in = nullptr;           // [S, L, C_m] BF16
  const float* ln_s = nullptr;          // [C_m] FP32 (nullable)
  const float* ln_b = nullptr;          // [C_m] FP32 (nullable)
  const void* w_l = nullptr;            // [32, C_m] BF16
  const void* w_r = nullptr;            // [32, C_m] BF16
  const float* b_l = nullptr;           // [32] FP32 (nullable)
  const float* b_r = nullptr;           // [32] FP32 (nullable)
  const void* w_out_bf16 = nullptr;     // optional BF16 output weight (used if w_out_q == nullptr)
  const uint8_t* w_out_q = nullptr;     // optional pre-quantized [C_z, 1024] E4M3
  const uint8_t* sw_out = nullptr;      // optional pre-quantized [C_z, 32] UE8M0
  const float* b_out = nullptr;         // [C_z] FP32 (nullable)
  const float* opm_inv_norm = nullptr;  // [L, L] FP32 (nullable)
  const uint8_t* seq_mask_u8 = nullptr; // [L] (nullable)
  const uint8_t* msa_mask_u8 = nullptr; // [S, L] (nullable)
  const void* z_in = nullptr;           // [L, L, C_z] BF16 (required if add_res != 0)
  void* z_out = nullptr;                // [L, L, C_z] BF16 (may alias z_in)
  void* scratch = nullptr;              // 256B-aligned workspace >= opm_mx_scratch_bytes(...)
  uint64_t scratch_bytes = 0ULL;
  // Optional trailing fields (default-initialized for 100% backward compatibility):
  const uint8_t* pair_mask_2d = nullptr;  // [L, L] U8 (nullable; matches BF16 OPM masking)
  uint8_t* w_out_q_cache = nullptr;       // optional persistent [C_z, 1024] E4M3 cache
  uint8_t* sw_out_cache = nullptr;        // optional persistent [C_z, 32] UE8M0 cache
  uint8_t w_out_cache_valid = 0u;         // 0: quantize w_out_bf16 into cache; 1: reuse cache
  uint8_t _pad2[7] = {};
};

// Optional one-time prepack helper for W_out -> MXFP8 (E4M3 + UE8M0), capture-safe.
int32_t launch_mxfp8_prepack_wout(
    uint32_t c_z,
    uint8_t w_out_is_clcrf,
    const void* w_out_bf16,
    uint8_t* w_out_q_dst,
    uint8_t* sw_out_dst,
    int32_t device_ordinal,
    void* stream_v) noexcept;

int32_t launch_mxfp8_fused_opm(
    int32_t precision_mode,
    const MxFp8FusedOpmParams& p,
    int32_t device_ordinal,
    void* stream_v) noexcept;

}  // namespace tc2::trunk
