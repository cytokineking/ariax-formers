// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave-2 (W2-MEGA-MXFP8) Blackwell sm_120a Pairformer Cross-Sublayer Megafusion:
//   - Seam 1: pf_seam1_tm_out_k3_to_tm_in_k1_kernel<C_Z> (C_Z in {128, 256}, BM=32)
//       Keeps Z_mid = Z_in + out_proj(Norm(ctr_out)) * sig(out_gate) in SMEM
//       (16 KiB for C=256, 8 KiB for C=128), immediately runs TM_in Norm_in +
//       left/right gated projections directly into TM_in contraction planes.
//       Eliminates the full 2 * L^2 * C_z * 2 B HBM round-trip (151.0 MB at C=256,
//       L=384 [75.5 MB one-way]; 75.5 MB at C=128, L=384 [37.75 MB one-way])
//       between TriMulOut and TriMulIn.
//   - Seam 2 + 2.5: pf_seam25_swiglu_dual_emit_kernel<C_Z, HS_MAX> (C_Z in {128, 256}, BM=32)
//       Executes SMEM-resident Tensor-Core (mma.sync.m16n8k16) PairTrans SwiGLU
//       (LN/RMSNorm -> W_a/W_b -> SiLU(a)*b -> W_out + Res) AND while Z_out is hot
//       in SMEM, simultaneously computes and emits head-major Single APB
//       pair_bias[H_s, L, L] = LN_z(Z_out) @ z_proj_w^T in the same kernel launch.
//
// Invariants:
//   - 100% capture-safe (CMDBUF=1): zero cudaMalloc/cudaFree/cudaDeviceSynchronize/getenv.
//   - Every kernel <= 48 KiB (49,152 B) SMEM (zero cudaFuncSetAttribute required).
//   - Device PTX bodies guarded with __CUDA_ARCH__ >= 1200; clean stub fallback
//     compilation across sm_80/sm_86/sm_89/sm_90/sm_120.
//   - Private namespace: ariax_formers::pf::megafuse (zero symbol collisions).
#pragma once

#include <cstddef>
#include <cstdint>

#include "../../abi/afm_pairformer_v2_api.h"

#if (defined(TC2_HAS_CUDA) && TC2_HAS_CUDA) || defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace ariax_formers::pf::megafuse {

constexpr int kSeamBm = 32;
constexpr int kMaxSmem48K = 48 * 1024;  // 49,152 B

// SMEM budgets (strictly <= 48 KiB -> zero cudaFuncSetAttribute, capture-safe).
template <int C_Z>
struct Seam1SmemBytes {
  static_assert(C_Z == 128 || C_Z == 256, "C_Z must be 128 or 256");
  // sZ_mid [32, C_Z] bf16 + sX [32, C_Z] bf16 + sW + sMeta 1 KiB + sOutPack [32, 34] bf16
  // (dedicated coalesced 64B output staging; NEVER overlaid with sZ or sW!).
  // C_Z=128: 8K + 8K + 16K + 1K + 2,176 B = 35,968 B (<= 49,152 B)
  // C_Z=256: 16K + 16K + 8K + 1K + 2,176 B = 44,160 B (<= 49,152 B)
  static constexpr int kWBytes = (C_Z == 128) ? (2 * 64 * 64 * 2) : (2 * 64 * 32 * 2);
  static constexpr int kMetaBytes = 1024;
  static constexpr int kOutPackBytes = 32 * 34 * 2;
  static constexpr int kTotal =
      (kSeamBm * C_Z * 2) + (kSeamBm * C_Z * 2) + kWBytes + kMetaBytes + kOutPackBytes;
  static_assert(kTotal <= kMaxSmem48K, "Seam 1 SMEM exceeds 48 KiB limit");
};

// Wide Seam 1 (BM=16, 4 warps = 128 thr, C_Z in {320, 384, 448, 512}, <= 48 KiB SMEM).
// Eliminates the full 2 * L^2 * C_z * 2 B HBM round-trip (111.2 MiB at OpenDDE-v2 L=233, C=512!).
constexpr int kSeamWideBm = 16;

template <int C_Z>
struct Seam1WideSmemBytes {
  static_assert(C_Z == 320 || C_Z == 384 || C_Z == 448 || C_Z == 512,
                "Seam1WideSmemBytes supports C_Z in {320, 384, 448, 512}");
  static constexpr int kWBytes = 2 * 64 * 32 * 2;
  static constexpr int kMetaBytes = 1024;
  static constexpr int kOutPackBytes = 32 * 18 * 2;  // 1,152 B (stride 18 BF16)
  static constexpr int kTotal =
      (kSeamWideBm * C_Z * 2) + (kSeamWideBm * C_Z * 2) + kWBytes + kMetaBytes + kOutPackBytes;
  static_assert(kTotal <= kMaxSmem48K, "Wide Seam 1 SMEM exceeds 48 KiB limit");
};

// Fused TM_in K3 -> PairTrans SwiGLU (BM=16, 4 warps = 128 thr, C_Z=256, 27,648 B <= 48 KiB).
// Keeps z_mid2 in SMEM (NEVER touches HBM: eliminates 151 MiB/blk at ESMFold2 L=384, C_z=256!).
template <int C_Z>
struct SeamTmInPtSmemBytes {
  static_assert(C_Z == 256, "SeamTmInPtSmemBytes supports C_Z == 256");
  static constexpr int kHBytes = kSeamWideBm * 64 * 2;  // 2,048 B
  static constexpr int kWBytes = 2 * 64 * 32 * 2;       // 8,192 B
  static constexpr int kMetaBytes = 1024;
  static constexpr int kTotal =
      (kSeamWideBm * C_Z * 2) + (kSeamWideBm * C_Z * 2) + kHBytes + kWBytes + kMetaBytes;
  static_assert(kTotal <= kMaxSmem48K, "Seam TmIn->PT SMEM exceeds 48 KiB limit");
};

// Wide PairTrans (C_Z % 64 == 0 in [256, 512], BM=16, 8 warps x 2 blocks/SM, <= 48 KiB SMEM).
constexpr int kWidePtBm = 16;

template <int C_Z>
struct WidePairTransSmemBytes {
  static_assert(C_Z >= 256 && C_Z <= 512 && (C_Z % 64) == 0,
                "C_Z must be a multiple of 64 in [256, 512]");
  // sZ [16, C_Z] bf16 + sX [16, C_Z] bf16 + sH [16, 64] bf16 + sW [2, 64, 32] bf16
  // + sG [C_Z] f32 + sB [C_Z] f32 + sMeta 256 B.
  // C_Z=256: 8K + 8K + 2K + 8K + 2K + 256 B = 28,928 B
  // C_Z=320: 10K + 10K + 2K + 8K + 2.5K + 256 B = 33,536 B
  // C_Z=384: 12K + 12K + 2K + 8K + 3K + 256 B = 38,144 B
  // C_Z=448: 14K + 14K + 2K + 8K + 3.5K + 256 B = 42,752 B
  // C_Z=512: 16K + 16K + 2K + 8K + 4K + 256 B = 47,360 B (2 CTAs/SM in 99 KiB on sm_120a!)
  static constexpr int kWBytes = 2 * 64 * 32 * 2;
  static constexpr int kHBytes = kWidePtBm * 64 * 2;
  static constexpr int kNormBytes = 2 * C_Z * 4;
  static constexpr int kMetaBytes = 256;
  static constexpr int kTotal =
      (kWidePtBm * C_Z * 2) + (kWidePtBm * C_Z * 2) + kHBytes + kWBytes + kNormBytes + kMetaBytes;
  static_assert(kTotal <= kMaxSmem48K, "Wide PairTrans SMEM exceeds 48 KiB limit");
};

// Wide PairTrans BM=32 2-stage K-tiled SMEM budget (C_Z in {320, 384, 448, 512}):
//   sX[2][32][32] bf16 (4 KiB) + sW[2][64][32] bf16 (8 KiB) + sH[32][64] bf16 (4 KiB)
//   + sTmpA[32][64] f32 (8 KiB; exact FP32 SiLU(a)*b while saving 8 regs/thread!)
//   + sG/sB[C_Z] f32 + sMean/sRstd[32] f32 + sLive[32] u8 (288 B).
//   C_Z=320: 27,424 B; C_Z=384: 27,936 B; C_Z=448: 28,448 B; C_Z=512: 28,960 B (3 CTAs/SM in 99 KiB!).
constexpr int kWidePtBm32 = 32;

template <int C_Z>
struct WidePairTransBm32SmemBytes {
  static_assert(C_Z >= 320 && C_Z <= 512 && (C_Z % 64) == 0,
                "C_Z must be a multiple of 64 in [320, 512]");
  static constexpr int kXBytes = 2 * kWidePtBm32 * 32 * 2;
  static constexpr int kWBytes = 2 * 64 * 32 * 2;
  static constexpr int kHBytes = kWidePtBm32 * 64 * 2;
  static constexpr int kTmpABytes = kWidePtBm32 * 64 * 4;
  static constexpr int kNormBytes = 2 * C_Z * 4;
  static constexpr int kMetaBytes = 288;
  static constexpr int kTotal =
      kXBytes + kWBytes + kHBytes + kTmpABytes + kNormBytes + kMetaBytes;
  static_assert(kTotal <= WidePairTransSmemBytes<C_Z>::kTotal,
                "BM=32 K-tiled Wide PairTrans SMEM must fit existing WidePairTransSmemBytes");
  static_assert(kTotal <= kMaxSmem48K, "BM=32 K-tiled Wide PairTrans SMEM exceeds 48 KiB limit");
};

template <int C_Z, int HS_MAX>
struct Seam25SmemBytes {
  static_assert(C_Z == 128 || C_Z == 256, "C_Z must be 128 or 256");
  static_assert(HS_MAX > 0 && HS_MAX <= 64 && (HS_MAX % 8) == 0,
                "HS_MAX must be multiple of 8 in [8, 64]");
  // sZ [32, C_Z] bf16 + sX [32, C_Z] bf16 + sH [32, 64] bf16 + sW + sMeta 1 KiB
  // C_Z=128: 8K + 8K + 4K + 16K + 1K = 37 KiB
  // C_Z=256: 16K + 16K + 4K + 8K + 1K = 45 KiB
  static constexpr int kWBytes = (C_Z == 128) ? (2 * 64 * 64 * 2) : (2 * 64 * 32 * 2);
  static constexpr int kHBytes = kSeamBm * 64 * 2;
  static constexpr int kMetaBytes = 1024;
  static constexpr int kTotal =
      (kSeamBm * C_Z * 2) + (kSeamBm * C_Z * 2) + kHBytes + kWBytes + kMetaBytes;
  static_assert(kTotal <= kMaxSmem48K, "Seam 2.5 SMEM exceeds 48 KiB limit");
};

// W8-B: C_Z=128 Seam 2.5 BM=64, BH=32, kKW=64 double-buffered SMEM layout:
//   sZ[64, 128] bf16 (16 KiB; reused for [32, 72] bf16 coalesced uint4 bias transpose = 4,608 B!)
// + sX[64, 128] bf16 (16 KiB)
// + sH[64, 32]  bf16 ( 4 KiB)
// + sW[2, 32, 64] bf16 (8 KiB; aliased as [2, 64, 32] bf16 for W_out -> 2 x 4 KiB)
// + sMeta (1 KiB: sMean[64] f32 + sRstd[64] f32 + sLive[64] u8)
// Total = 46,080 B (45.0 KiB <= 48 KiB, 2 CTAs/SM in 99 KiB on sm_120a!).
constexpr int kSeamBm64 = 64;

template <int C_Z, int HS_MAX>
struct Seam25Bm64SmemBytes {
  static_assert(C_Z == 128, "Seam25Bm64SmemBytes supports C_Z == 128");
  static_assert(HS_MAX > 0 && HS_MAX <= 64 && (HS_MAX % 8) == 0,
                "HS_MAX must be multiple of 8 in [8, 64]");
  static constexpr int kZBytes = kSeamBm64 * C_Z * 2;
  static constexpr int kXBytes = kSeamBm64 * C_Z * 2;
  static constexpr int kHBytes = kSeamBm64 * 32 * 2;
  static constexpr int kWBytes = 2 * 32 * 64 * 2;
  static constexpr int kBiasTransposeStride = 72;  // 144 B (16B-aligned, 4-bank stride for zero-bank write!)
  static constexpr int kBiasTransposeBytes = 32 * kBiasTransposeStride * 2;
  static constexpr int kMetaBytes = 1024;
  static constexpr int kOffZ = 0;
  static constexpr int kOffX = kOffZ + kZBytes;
  static constexpr int kOffH = kOffX + kXBytes;
  static constexpr int kOffW = kOffH + kHBytes;
  static constexpr int kOffMeta = kOffW + kWBytes;
  static constexpr int kOffMean = kOffMeta;
  static constexpr int kOffRstd = kOffMean + kSeamBm64 * 4;
  static constexpr int kOffLive = kOffRstd + kSeamBm64 * 4;
  static constexpr int kTotal = kOffMeta + kMetaBytes;
  static_assert(kBiasTransposeBytes <= kZBytes, "bias transpose fits in dead sZ");
  static_assert(kTotal == 46080, "Seam25Bm64SmemBytes<128> must be 45.0 KiB");
  static_assert(kTotal <= kMaxSmem48K, "Seam 2.5 BM=64 SMEM exceeds 48 KiB limit");
};

// Exact unsigned integer division (host precomputed magic multiplier, zero device idiv).
struct FastDiv {
  uint32_t d = 1u;
  uint32_t mult = 0u;
  uint32_t shift = 0u;

  static inline FastDiv make(uint32_t u) noexcept {
    if (u <= 1u) return {1u, 0u, 0u};
    if ((u & (u - 1u)) == 0u) {
      uint32_t sh = 0u;
      while ((1u << sh) < u) ++sh;
      return {u, 0u, sh};
    }
    const uint64_t nc = (1ULL << 30) - 1ULL;
    for (uint64_t p = 32ULL; p < 64ULL; ++p) {
      const uint64_t rem = ((1ULL << p) - 1ULL) % u;
      const uint64_t err = u - 1ULL - rem;
      if ((1ULL << p) > nc * err) {
        const uint64_t m = ((1ULL << p) + err) / u;
        if (m < (1ULL << 32)) {
          return {u, static_cast<uint32_t>(m), static_cast<uint32_t>(p - 32ULL)};
        }
      }
    }
    return {u, 1u, 0u};
  }

#if defined(__CUDACC__)
  __device__ __forceinline__ uint32_t div_u(uint32_t ux, uint32_t& rem) const noexcept {
    uint32_t q;
    if (mult == 0u) {
      q = ux >> shift;
      rem = ux & (d - 1u);
    } else if (mult == 1u) {
      q = ux / d;
      rem = ux - q * d;
    } else {
      q = __umulhi(ux, mult) >> shift;
      rem = ux - q * d;
    }
    return q;
  }
#endif
};

// Host-visible descriptor for Seam 1: TM_out K3 -> TM_in K1 (zero Z_mid HBM round-trip).
struct Seam1LaunchParams {
  uint32_t L = 0u;
  uint32_t Ls = 0u;                 // Padded plane stride >= L (typically == L or align8(L)).
  uint32_t C_mid_out = 0u;          // Multiple of 32, <= C_Z.
  uint32_t C_mid_in = 0u;           // Multiple of 64, >= 64.
  uint8_t norm_kind_out = AFM_PF_NORM_LN;
  uint8_t norm_has_scale_out = 1u;
  uint8_t norm_has_offset_out = 1u;
  uint8_t norm_kind_in = AFM_PF_NORM_LN;
  uint8_t norm_has_scale_in = 1u;
  uint8_t norm_has_offset_in = 1u;
  uint8_t add_res = 1u;
  uint8_t transpose_in_planes = 1u; // 1 = write [c, j, i] for unified A@B^T incoming contraction.
  uint8_t preserve_invalid = 0u;    // 1 = preserve z_in residual on masked in-bounds pairs (when add_res=1).
  float eps_out = 1e-5f;
  float eps_in_prev = 1e-5f;
  float eps_in_next = 1e-5f;
  // TM_out K3 inputs
  const void* ctr_out = nullptr;        // [C_mid_out, Ls, Ls] BF16 (channel-major)
  const void* z_in = nullptr;           // [L*L, C_Z] BF16
  const float* ln_out_s = nullptr;      // [C_mid_out] FP32 (nullable)
  const float* ln_out_b = nullptr;      // [C_mid_out] FP32 (nullable)
  const float* ln_in_prev_s = nullptr;  // [C_Z] FP32 (nullable)
  const float* ln_in_prev_b = nullptr;  // [C_Z] FP32 (nullable)
  const void* w_op = nullptr;           // [C_Z, C_mid_out] BF16
  const void* w_og = nullptr;           // [C_Z, C_Z] BF16
  const float* b_op = nullptr;          // [C_Z] FP32 (nullable)
  const float* b_og = nullptr;          // [C_Z] FP32 (nullable)
  const uint8_t* seq_mask_u8 = nullptr; // [L] U8 (nullable)
  const uint8_t* pair_mask_2d = nullptr;// [L, L] U8 (nullable)
  const uint8_t* keep_u8 = nullptr;     // [L, C_Z] U8 dropout (nullable)
  const float* kr_ptr = nullptr;        // device scalar keep_rate (nullable)
  // Optional Z_mid tape write (nullptr -> ZERO HBM write for Z_mid!)
  void* z_mid_out = nullptr;            // [L*L, C_Z] BF16 (nullable)
  // TM_in K1 inputs
  const float* ln_in_next_s = nullptr;  // [C_Z] FP32 (nullable)
  const float* ln_in_next_b = nullptr;  // [C_Z] FP32 (nullable)
  const void* w_lp = nullptr;           // [C_mid_in, C_Z] BF16
  const void* w_lg = nullptr;           // [C_mid_in, C_Z] BF16
  const void* w_rp = nullptr;           // [C_mid_in, C_Z] BF16
  const void* w_rg = nullptr;           // [C_mid_in, C_Z] BF16
  const float* b_lp = nullptr;          // [C_mid_in] FP32 (nullable)
  const float* b_lg = nullptr;          // [C_mid_in] FP32 (nullable)
  const float* b_rp = nullptr;          // [C_mid_in] FP32 (nullable)
  const float* b_rg = nullptr;          // [C_mid_in] FP32 (nullable)
  // TM_in K1 outputs
  void* out_a_planes = nullptr;         // [C_mid_in, Ls, Ls] BF16
  void* out_b_planes = nullptr;         // [C_mid_in, Ls, Ls] BF16
  float* tm_in_ln_stats_out = nullptr;  // optional [L*L, 2] FP32 (mean, rstd)
};

// Host-visible descriptor for Seam 2 + 2.5: PairTrans SwiGLU + Dual Single APB pair_bias emit.
struct Seam25LaunchParams {
  uint32_t L = 0u;
  uint32_t H = 0u;                  // Hidden dim (multiple of 64, e.g., 512 or 1024)
  uint32_t H_s = 0u;                // Single APB heads (0 disables bias emit; <= HS_MAX)
  uint8_t norm_pt_kind = AFM_PF_NORM_LN;
  uint8_t norm_pt_scale = 1u;
  uint8_t norm_pt_offset = 0u;
  uint8_t norm_z_kind = AFM_PF_NORM_LN;
  uint8_t norm_z_scale = 1u;
  uint8_t norm_z_offset = 0u;
  uint8_t add_res = 1u;
  uint8_t _pad0 = 0u;
  float eps_pt = 1e-5f;
  float eps_z = 1e-5f;
  // PairTrans SwiGLU inputs
  const void* z_in = nullptr;           // [L*L, C_Z] BF16
  const float* pt_ln_s = nullptr;       // [C_Z] FP32 (nullable)
  const float* pt_ln_b = nullptr;       // [C_Z] FP32 (nullable)
  const void* w_a = nullptr;            // [H, C_Z] BF16 (SiLU gate branch)
  const void* w_b = nullptr;            // [H, C_Z] BF16 (linear value branch)
  const void* w_out = nullptr;          // [C_Z, H] BF16
  // Single APB Z->bias inputs (required when pair_bias_out != nullptr && H_s > 0)
  const float* apb_ln_z_s = nullptr;    // [C_Z] FP32 (nullable)
  const float* apb_ln_z_b = nullptr;    // [C_Z] FP32 (nullable)
  const void* z_proj_w = nullptr;       // [H_s, C_Z] BF16
  const uint8_t* seq_mask_u8 = nullptr; // [L] U8 (nullable)
  const uint8_t* pair_mask_2d = nullptr;// [L, L] U8 (nullable)
  // Outputs (Z_out written once; pair_bias emitted head-major directly from SMEM!)
  void* z_out = nullptr;                // [L*L, C_Z] BF16
  void* pair_bias_out = nullptr;        // [H_s, L, L] BF16 (nullable to disable dual emit)
  float* pt_ln_stats_out = nullptr;     // optional [L*L, 2] FP32
};

// Host-visible descriptor for Wide PairTrans SwiGLU / ReLU (C_Z % 64 == 0 in [256, 512]).
struct PairTransWideParams {
  uint64_t num_tokens = 0ULL;
  uint32_t L = 0u;                      // Used only when seq_mask_u8 != nullptr || pair_mask_2d != nullptr.
  uint32_t H = 0u;                      // Hidden dim (multiple of 64).
  uint8_t is_swiglu = 1u;               // 1 = SwiGLU (w_a, w_b, w_out), 0 = ReLU (w_a, b_1, w_out, b_2).
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t norm_has_scale = 1u;
  uint8_t norm_has_offset = 0u;
  uint8_t add_res = 1u;
  uint8_t preserve_invalid = 0u;    // 1 = preserve z_in residual on masked in-bounds tokens (when add_res=1).
  uint8_t _pad[2] = {};
  float eps = 1e-5f;
  const void* z_in = nullptr;           // [num_tokens, C_Z] BF16
  const float* ln_s = nullptr;          // [C_Z] FP32 (nullable)
  const float* ln_b = nullptr;          // [C_Z] FP32 (nullable)
  const void* w_a = nullptr;            // [H, C_Z] BF16 (SwiGLU gate or ReLU w_1)
  const void* w_b = nullptr;            // [H, C_Z] BF16 (SwiGLU value; nullable for ReLU)
  const float* b_1 = nullptr;           // [H] FP32 (ReLU bias; nullable)
  const void* w_out = nullptr;          // [C_Z, H] BF16
  const float* b_2 = nullptr;           // [C_Z] FP32 (ReLU output bias; nullable)
  const uint8_t* seq_mask_u8 = nullptr; // [L] U8 (nullable)
  const uint8_t* pair_mask_2d = nullptr;// [L, L] U8 (nullable)
  void* z_out = nullptr;                // [num_tokens, C_Z] BF16 (alias-safe w/ z_in)
  float* ln_stats_out = nullptr;        // optional [num_tokens, 2] FP32 (mean, rstd)
};

// Host C++ launcher declarations (implemented in pairformer_megafuse_sm120a_tu.cu).
int32_t launch_seam1_tm_out_k3_to_tm_in_k1(
    int32_t c_z,
    const Seam1LaunchParams& params,
    int32_t device_ordinal,
    void* stream_v) noexcept;

int32_t launch_seam25_swiglu_dual_emit(
    int32_t c_z,
    const Seam25LaunchParams& params,
    int32_t device_ordinal,
    void* stream_v) noexcept;

struct SeamTmInPtLaunchParams {
  uint32_t L = 0u;
  uint32_t Ls = 0u;
  uint32_t C_mid_in = 0u;
  uint32_t H = 0u;
  uint8_t norm_kind_pair = AFM_PF_NORM_LN;
  uint8_t norm_has_scale_pair = 1u;
  uint8_t norm_has_offset_pair = 0u;
  uint8_t add_res = 1u;
  float eps_pair = 1e-5f;
  const void* ctr_out = nullptr;
  const void* z_mid1_in = nullptr;
  const float* tm_ln_out_s = nullptr;
  const float* tm_ln_out_b = nullptr;
  const float* tm_ln_in_s = nullptr;
  const float* tm_ln_in_b = nullptr;
  const void* w_op = nullptr;
  const void* w_og = nullptr;
  const float* b_op = nullptr;
  const float* b_og = nullptr;
  const float* pt_ln_s = nullptr;
  const float* pt_ln_b = nullptr;
  const void* w_a = nullptr;
  const void* w_b = nullptr;
  const void* w_out = nullptr;
  const uint8_t* seq_mask_u8 = nullptr;
  const uint8_t* pair_mask_2d = nullptr;
  void* z_out = nullptr;
};

int32_t launch_seam_tmin_k3_to_pt_sm120a(
    int32_t c_z,
    const SeamTmInPtLaunchParams& params,
    int32_t device_ordinal,
    void* stream_v) noexcept;

int32_t launch_pair_trans_wide_sm120a(
    int32_t c_z,
    const PairTransWideParams& params,
    int32_t device_ordinal,
    void* stream_v) noexcept;

#if defined(__CUDACC__)

using bf = __nv_bfloat16;

// ============================================================================
// Device PTX & Math Helpers (guarded for sm_120a; stub-safe on < sm_120a)
// ============================================================================
__device__ __forceinline__ uint32_t mf_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ float mf_bf16_lo(uint32_t v) {
  return __uint_as_float(v << 16);
}
__device__ __forceinline__ float mf_bf16_hi(uint32_t v) {
  return __uint_as_float(v & 0xffff0000u);
}
__device__ __forceinline__ uint32_t mf_pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t mf_add_bf16x2_rn(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
#else
  return mf_pack_bf16x2(mf_bf16_lo(a) + mf_bf16_lo(b), mf_bf16_hi(a) + mf_bf16_hi(b));
#endif
}
__device__ __forceinline__ float mf_tanh_approx(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float mf_sigmoid_f32(float x) {
  return 0.5f + 0.5f * mf_tanh_approx(0.5f * x);
}
__device__ __forceinline__ float mf_silu_f32(float x) {
  return x * mf_sigmoid_f32(x);
}
__device__ __forceinline__ float mf_quad_sum(float v) {
  const unsigned mask = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(mask, v, 1);
  v += __shfl_xor_sync(mask, v, 2);
  return v;
}
__device__ __forceinline__ void mf_cp_async16(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mf_cp_async16_nb(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void mf_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void mf_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void mf_ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mf_ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
  r[0] = r[1] = 0u;
  (void)addr;
#endif
}
__device__ __forceinline__ void mf_mma16816_bf16_f32(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}
template <int ROW_CHUNKS>
__device__ __forceinline__ int mf_swz(int row, int col_chunk) {
  constexpr int kMask = (ROW_CHUNKS >= 8) ? 7 : (ROW_CHUNKS - 1);
  return row * ROW_CHUNKS + (col_chunk ^ (row & kMask));
}
// Zero-bank-conflict swizzle for 32-BF16-wide (4 x uint4 = 64B) tiles (m8n8.x4 ldmatrix).
__device__ __forceinline__ int mf_swz4_0bc(int row, int col_chunk) {
  return row * 4 + (col_chunk ^ ((row >> 1) & 3));
}

// Per-row FP32 LayerNorm / RMSNorm / Identity over sSrc[BM=32, C] -> sDst[BM=32, C].
// Safe when sSrc == sDst (in-place). Each warp processes 4 rows (2 pairs of 2 rows).
template <int C>
__device__ __forceinline__ void mf_norm_bm32_bf16(
    const uint4* sSrc, uint4* sDst, const uint8_t* sLive,
    float* sMean, float* sRstd,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    const float* __restrict__ gamma, const float* __restrict__ beta, float eps,
    int warp, int lane) {
  constexpr int kCk = C / 8;         // 16 (C=128) or 32 (C=256)
  constexpr int kU = kCk / 4;        // 4 (C=128) or 8 (C=256)
  const int g = lane >> 2;           // 0..7
  const int t = lane & 3;            // 0..3
  const float inv_c = 1.0f / static_cast<float>(C);
  const float4* g4 = reinterpret_cast<const float4*>(gamma);
  const float4* b4 = reinterpret_cast<const float4*>(beta);

  // 8 warps x 4 rows/warp = 32 rows (lane group g covers rows warp*4 .. warp*4+3 via g&3, or
  // simpler: 4 rows per warp -> if g < 4, row = warp * 4 + g).
  if (g >= 4) return;
  const int r = warp * 4 + g;
  const bool live = (sLive[r] != 0u);
  if (norm_kind == AFM_PF_NORM_IDENTITY) {
    if (sSrc != sDst) {
      #pragma unroll
      for (int u = 0; u < kU; ++u) {
        const int c8 = u * 4 + t;
        sDst[mf_swz<kCk>(r, c8)] = live ? sSrc[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (t == 0) {
      sMean[r] = 0.0f;
      sRstd[r] = live ? 1.0f : 0.0f;
    }
    return;
  }

  float sum = 0.0f;
  float sum_sq = 0.0f;
  #pragma unroll
  for (int u = 0; u < kU; ++u) {
    const int c8 = u * 4 + t;
    const uint4 v = live ? sSrc[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float a = mf_bf16_lo(w[p]);
      const float b = mf_bf16_hi(w[p]);
      sum += a + b;
      sum_sq = fmaf(a, a, fmaf(b, b, sum_sq));
    }
  }
  const float mu = (norm_kind == AFM_PF_NORM_LN && live) ? (mf_quad_sum(sum) * inv_c) : 0.0f;
  float var = 0.0f;
  if (norm_kind == AFM_PF_NORM_LN) {
    #pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int c8 = u * 4 + t;
      const uint4 v = live ? sSrc[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float d0 = mf_bf16_lo(w[p]) - mu;
        const float d1 = mf_bf16_hi(w[p]) - mu;
        var = fmaf(d0, d0, fmaf(d1, d1, var));
      }
    }
    var = mf_quad_sum(var) * inv_c;
  } else {
    var = mf_quad_sum(sum_sq) * inv_c;
  }
  const float rs = live ? rsqrtf(var + eps) : 0.0f;
  if (t == 0) {
    sMean[r] = mu;
    sRstd[r] = rs;
  }
  #pragma unroll
  for (int u = 0; u < kU; ++u) {
    const int c8 = u * 4 + t;
    const uint4 v = live ? sSrc[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    float gv[8] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    float bv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (has_scale && gamma) {
      const float4 s0 = __ldg(g4 + c8 * 2 + 0);
      const float4 s1 = __ldg(g4 + c8 * 2 + 1);
      gv[0] = s0.x; gv[1] = s0.y; gv[2] = s0.z; gv[3] = s0.w;
      gv[4] = s1.x; gv[5] = s1.y; gv[6] = s1.z; gv[7] = s1.w;
    }
    if (has_offset && beta && norm_kind == AFM_PF_NORM_LN) {
      const float4 o0 = __ldg(b4 + c8 * 2 + 0);
      const float4 o1 = __ldg(b4 + c8 * 2 + 1);
      bv[0] = o0.x; bv[1] = o0.y; bv[2] = o0.z; bv[3] = o0.w;
      bv[4] = o1.x; bv[5] = o1.y; bv[6] = o1.z; bv[7] = o1.w;
    }
    uint32_t out_w[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float y0 = live ? ((mf_bf16_lo(w[p]) - mu) * rs * gv[p * 2 + 0] + bv[p * 2 + 0]) : 0.0f;
      const float y1 = live ? ((mf_bf16_hi(w[p]) - mu) * rs * gv[p * 2 + 1] + bv[p * 2 + 1]) : 0.0f;
      out_w[p] = mf_pack_bf16x2(y0, y1);
    }
    sDst[mf_swz<kCk>(r, c8)] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
  }
}

// ============================================================================
// SEAM 1: TM_out K3 -> TM_in K1 (BM=32, C_Z in {128, 256}, SMEM <= 41 KiB)
//   Keeps Z_mid in sZ_mid (16 KiB for C=256, 8 KiB for C=128) and feeds TM_in
//   Norm_in + left/right gated projections directly into TM_in planes.
// ============================================================================
template <int C_Z>
__global__ void __launch_bounds__(256, 2)
pf_seam1_tm_out_k3_to_tm_in_k1_kernel(
    const bf* __restrict__ ctr_out,
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_out_s,
    const float* __restrict__ ln_out_b,
    const float* __restrict__ ln_in_prev_s,
    const float* __restrict__ ln_in_prev_b,
    const bf* __restrict__ w_op,
    const bf* __restrict__ w_og,
    const float* __restrict__ b_op,
    const float* __restrict__ b_og,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr,
    bf* __restrict__ z_mid_out,
    const float* __restrict__ ln_in_next_s,
    const float* __restrict__ ln_in_next_b,
    const bf* __restrict__ w_lp,
    const bf* __restrict__ w_lg,
    const bf* __restrict__ w_rp,
    const bf* __restrict__ w_rg,
    const float* __restrict__ b_lp,
    const float* __restrict__ b_lg,
    const float* __restrict__ b_rp,
    const float* __restrict__ b_rg,
    bf* __restrict__ out_a_planes,
    bf* __restrict__ out_b_planes,
    float* __restrict__ tm_in_ln_stats_out,
    uint32_t L, uint32_t Ls, uint32_t C_mid_out, uint32_t C_mid_in,
    uint8_t norm_kind_out, uint8_t norm_has_scale_out, uint8_t norm_has_offset_out,
    uint8_t norm_kind_in, uint8_t norm_has_scale_in, uint8_t norm_has_offset_in,
    uint8_t add_res, uint8_t transpose_in_planes, uint8_t preserve_invalid,
    float eps_out, float eps_in_prev, float eps_in_next,
    FastDiv fdL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(C_Z == 128 || C_Z == 256, "C_Z must be 128 or 256");
  constexpr int BM = kSeamBm;
  constexpr int kCk = C_Z / 8;         // 16 (C=128) or 32 (C=256)
  constexpr int kNBlk = C_Z / 64;      // 2 (C=128) or 4 (C=256)
  constexpr int kKW = 32;              // K tile width in sW
  constexpr int kWkCk = kKW / 8;       // 4 uint4 chunks per weight row

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sZ = reinterpret_cast<uint4*>(smem_raw);                    // [32, C_Z] bf16
  uint4* sX = sZ + BM * kCk;                                         // [32, C_Z] bf16
  uint4* sW = sX + BM * kCk;                                         // 2 x [64, 32] bf16 (or 2x[64,64])
  constexpr int kWSlotU4 = (C_Z == 128) ? (64 * 8) : (64 * 4);
  uint8_t* sMeta = reinterpret_cast<uint8_t*>(sW + 2 * kWSlotU4);
  float* sMean = reinterpret_cast<float*>(sMeta);                    // 128 B
  float* sRstd = sMean + BM;                                         // 128 B
  uint8_t* sLive = reinterpret_cast<uint8_t*>(sRstd + BM);           // 32 B
  uint32_t* sRowI = reinterpret_cast<uint32_t*>(sMeta + 384);        // 128 B
  uint32_t* sRowJ = sRowI + BM;                                      // 128 B
  bf* sOutPack = reinterpret_cast<bf*>(sMeta + Seam1SmemBytes<C_Z>::kMetaBytes);  // [32][34] bf16

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;            // 0..1 (16 rows each)
  const int wn = warp & 3;             // 0..3 (16 cols of 64-col n_blk)
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
  const int lm_bk = (lane >> 3) & 1;

  const uint32_t T = L * L;
  const uint64_t Ts = static_cast<uint64_t>(Ls) * static_cast<uint64_t>(Ls);
  // 2D row-coalesced tile: 1 row i x 32 consecutive columns j0..j0+31!
  // Gives 100% coalesced 64B reads from ctr_out and 64B stores to out_a/b_planes
  // (transpose_in_planes == 0), while keeping z_in and z_mid_out 100% contiguous.
  const uint32_t row_i = blockIdx.y;
  const uint32_t col_j0 = blockIdx.x * BM;
  const uint64_t row_tok0 = static_cast<uint64_t>(row_i) * L + col_j0;
  (void)fdL;

  // Populate live flags and (i, j) coordinates for this BM=32 tile.
  if (tid < BM) {
    const uint32_t jj = col_j0 + static_cast<uint32_t>(tid);
    uint8_t lv = 0u;
    if (row_i < L && jj < L) {
      lv = 1u;
      if (seq_mask_u8 && (__ldg(seq_mask_u8 + row_i) == 0u || __ldg(seq_mask_u8 + jj) == 0u)) {
        lv = 0u;
      }
      if (lv && pair_mask_2d && __ldg(pair_mask_2d + row_tok0 + tid) == 0u) {
        lv = 0u;
      }
    }
    sLive[tid] = lv;
    sRowI[tid] = row_i;
    sRowJ[tid] = jj;
  }
  __syncthreads();

  // 1) Async-load z_in[32, C_Z] -> sZ (kept resident for gate norm + residual add!).
  for (int idx = tid; idx < BM * kCk; idx += 256) {
    const int r = idx / kCk;
    const int c8 = idx & (kCk - 1);
    const uint32_t jj = col_j0 + static_cast<uint32_t>(r);
    const bool in_bounds = (row_i < L && jj < L);
    const bool load_z = (sLive[r] != 0u) || (preserve_invalid != 0u && add_res != 0u && in_bounds);
    const uint64_t g_tok = load_z ? (row_tok0 + static_cast<uint64_t>(r)) : 0ULL;
    mf_cp_async16(mf_smem_u32(&sZ[mf_swz<kCk>(r, c8)]),
                  reinterpret_cast<const uint4*>(z_in + g_tok * C_Z) + c8,
                  load_z ? 16u : 0u);
  }
  mf_cp_async_commit();

  // 2) Coalesced 64B gather ctr_out[C_mid_out, Ls, Ls] -> sX[32, C_Z] (zero-padded for c >= C_mid_out).
  bf* sXb = reinterpret_cast<bf*>(sX);
  {
    const uint32_t j_lane = col_j0 + static_cast<uint32_t>(lane);
    const bool lv_lane = (sLive[lane] != 0u);
    const uint64_t tp_lane = static_cast<uint64_t>(row_i) * Ls + j_lane;
    for (uint32_t c = warp; c < C_Z; c += 8u) {
      const uint16_t val = (lv_lane && c < C_mid_out)
          ? *reinterpret_cast<const uint16_t*>(ctr_out + static_cast<uint64_t>(c) * Ts + tp_lane)
          : static_cast<uint16_t>(0u);
      const int c8 = static_cast<int>(c >> 3);
      const int sub = static_cast<int>(c & 7u);
      reinterpret_cast<uint16_t*>(sXb + mf_swz<kCk>(lane, c8) * 8)[sub] = val;
    }
  }
  mf_cp_async_wait<0>();
  __syncthreads();

  // Helper to normalize sX over runtime width C_mid_out (stored at cols 0..C_mid_out-1).
  if (warp < 8) {
    for (int r = warp; r < BM; r += 8) {
      const bool lv = (sLive[r] != 0u);
      if (norm_kind_out != AFM_PF_NORM_IDENTITY && lv) {
        const float inv_cm = 1.0f / static_cast<float>(C_mid_out);
        float sum = 0.0f, sum_sq = 0.0f;
        for (uint32_t c = lane; c < C_mid_out; c += 32u) {
          const int c8 = static_cast<int>(c >> 3);
          const int sub = static_cast<int>(c & 7u);
          const float v = __bfloat162float(reinterpret_cast<const bf*>(sXb + mf_swz<kCk>(r, c8) * 8)[sub]);
          sum += v;
          sum_sq = fmaf(v, v, sum_sq);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          sum += __shfl_xor_sync(0xffffffffu, sum, o);
          sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
        }
        const float mu = (norm_kind_out == AFM_PF_NORM_LN) ? (sum * inv_cm) : 0.0f;
        float var = 0.0f;
        if (norm_kind_out == AFM_PF_NORM_LN) {
          for (uint32_t c = lane; c < C_mid_out; c += 32u) {
            const int c8 = static_cast<int>(c >> 3);
            const int sub = static_cast<int>(c & 7u);
            const float v = __bfloat162float(reinterpret_cast<const bf*>(sXb + mf_swz<kCk>(r, c8) * 8)[sub]);
            const float d = v - mu;
            var = fmaf(d, d, var);
          }
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
          var *= inv_cm;
        } else {
          var = sum_sq * inv_cm;
        }
        const float rs = rsqrtf(var + eps_out);
        for (uint32_t c = lane; c < C_mid_out; c += 32u) {
          const int c8 = static_cast<int>(c >> 3);
          const int sub = static_cast<int>(c & 7u);
          float v = __bfloat162float(reinterpret_cast<const bf*>(sXb + mf_swz<kCk>(r, c8) * 8)[sub]);
          v = (v - mu) * rs;
          if (norm_has_scale_out && ln_out_s) v *= __ldg(ln_out_s + c);
          if (norm_has_offset_out && ln_out_b && norm_kind_out == AFM_PF_NORM_LN) v += __ldg(ln_out_b + c);
          reinterpret_cast<bf*>(sXb + mf_swz<kCk>(r, c8) * 8)[sub] = __float2bfloat16_rn(v);
        }
      }
    }
  }
  __syncthreads();

  auto issue_w64x32 = [&](const bf* W, int n0, int k0, int k_stride, int slot) {
    uint4* dst = sW + slot * kWSlotU4;
    for (int idx = tid; idx < 64 * kWkCk; idx += 256) {
      const int nr = idx / kWkCk;
      const int cc = idx & (kWkCk - 1);
      mf_cp_async16_nb(mf_smem_u32(&dst[mf_swz<kWkCk>(nr, cc)]),
                       reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0 + nr) * k_stride + k0) + cc);
    }
    mf_cp_async_commit();
  };

  // 3) K3 Phase 1: accP[n_blk][2][4] = ctr_out_norm[32, C_mid_out] @ W_op[C_Z, C_mid_out]^T.
  float accP[kNBlk][2][4];
  #pragma unroll
  for (int nb = 0; nb < kNBlk; ++nb) {
    accP[nb][0][0] = accP[nb][0][1] = accP[nb][0][2] = accP[nb][0][3] = 0.0f;
    accP[nb][1][0] = accP[nb][1][1] = accP[nb][1][2] = accP[nb][1][3] = 0.0f;
  }
  const int n_k32_out = static_cast<int>(C_mid_out / kKW);
  for (int nb = 0; nb < kNBlk; ++nb) {
    const int n0 = nb * 64;
    issue_w64x32(w_op, n0, 0, static_cast<int>(C_mid_out), 0);
    for (int kb = 0; kb < n_k32_out; ++kb) {
      mf_cp_async_wait<0>();
      __syncthreads();
      const int st = kb & 1;
      if (kb + 1 < n_k32_out) {
        issue_w64x32(w_op, n0, (kb + 1) * kKW, static_cast<int>(C_mid_out), st ^ 1);
      }
      const uint4* sw = sW + st * kWSlotU4;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4], bf_f[4];
        mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(wm * 16 + lm_r, kb * 4 + kk * 2 + lm_c)]));
        mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
        mf_mma16816_bf16_f32(accP[nb][0], af, bf_f[0], bf_f[1]);
        mf_mma16816_bf16_f32(accP[nb][1], af, bf_f[2], bf_f[3]);
      }
    }
    __syncthreads();
  }

  // 4) Compute z_in_norm into freed sX while raw z_in remains intact in sZ.
  mf_norm_bm32_bf16<C_Z>(
      sZ, sX, sLive, sMean, sRstd,
      norm_kind_in, norm_has_scale_in, norm_has_offset_in,
      ln_in_prev_s, ln_in_prev_b, eps_in_prev, warp, lane);
  __syncthreads();

  // 5) K3 Phase 2: accG = z_in_norm @ W_og^T; fuse Z_mid = z_in + drop(p * sig(g)) IN PLACE into sZ!
  const int r_lo = wm * 16 + g;
  const int r_hi = r_lo + 8;
  const bool lv_lo = (sLive[r_lo] != 0u);
  const bool lv_hi = (sLive[r_hi] != 0u);
  constexpr int kNK32Z = C_Z / kKW;

  for (int nb = 0; nb < kNBlk; ++nb) {
    const int n0 = nb * 64;
    float accG[2][4] = {};
    issue_w64x32(w_og, n0, 0, C_Z, 0);
    for (int kb = 0; kb < kNK32Z; ++kb) {
      mf_cp_async_wait<0>();
      __syncthreads();
      const int st = kb & 1;
      if (kb + 1 < kNK32Z) {
        issue_w64x32(w_og, n0, (kb + 1) * kKW, C_Z, st ^ 1);
      }
      const uint4* sw = sW + st * kWSlotU4;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4], bf_f[4];
        mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(wm * 16 + lm_r, kb * 4 + kk * 2 + lm_c)]));
        mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
        mf_mma16816_bf16_f32(accG[0], af, bf_f[0], bf_f[1]);
        mf_mma16816_bf16_f32(accG[1], af, bf_f[2], bf_f[3]);
      }
    }
    // Overwrite sZ[r, col] with Z_mid[r, col] (zero HBM traffic!).
    // Load keep_u8 / j_lo / j_hi only during writeback to stay <= 128 regs with 0 B spills on C_Z=256.
    const float inv_kr = (keep_u8 && kr_ptr) ? (1.0f / fmaxf(__ldg(kr_ptr), 1e-12f)) : 1.0f;
    const uint32_t j_lo_wb = sRowJ[r_lo];
    const uint32_t j_hi_wb = sRowJ[r_hi];
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int col = n0 + wn * 16 + sub * 8 + 2 * t;
      const int c8 = col >> 3;
      const int woff = (col >> 1) & 3;
      const float2 vbp = b_op ? __ldg(reinterpret_cast<const float2*>(b_op + col)) : make_float2(0.f, 0.f);
      const float2 vbg = b_og ? __ldg(reinterpret_cast<const float2*>(b_og + col)) : make_float2(0.f, 0.f);
      uint32_t* p_lo = reinterpret_cast<uint32_t*>(&sZ[mf_swz<kCk>(r_lo, c8)]) + woff;
      uint32_t* p_hi = reinterpret_cast<uint32_t*>(&sZ[mf_swz<kCk>(r_hi, c8)]) + woff;
      const uint32_t z0 = add_res ? *p_lo : 0u;
      const uint32_t z1 = add_res ? *p_hi : 0u;
      float o0 = lv_lo ? ((accP[nb][sub][0] + vbp.x) * mf_sigmoid_f32(accG[sub][0] + vbg.x)) : 0.0f;
      float o1 = lv_lo ? ((accP[nb][sub][1] + vbp.y) * mf_sigmoid_f32(accG[sub][1] + vbg.y)) : 0.0f;
      float o2 = lv_hi ? ((accP[nb][sub][2] + vbp.x) * mf_sigmoid_f32(accG[sub][2] + vbg.x)) : 0.0f;
      float o3 = lv_hi ? ((accP[nb][sub][3] + vbp.y) * mf_sigmoid_f32(accG[sub][3] + vbg.y)) : 0.0f;
      if (keep_u8 && kr_ptr) {
        if (lv_lo) {
          o0 *= __ldg(keep_u8 + static_cast<uint64_t>(j_lo_wb) * C_Z + col + 0) ? inv_kr : 0.0f;
          o1 *= __ldg(keep_u8 + static_cast<uint64_t>(j_lo_wb) * C_Z + col + 1) ? inv_kr : 0.0f;
        }
        if (lv_hi) {
          o2 *= __ldg(keep_u8 + static_cast<uint64_t>(j_hi_wb) * C_Z + col + 0) ? inv_kr : 0.0f;
          o3 *= __ldg(keep_u8 + static_cast<uint64_t>(j_hi_wb) * C_Z + col + 1) ? inv_kr : 0.0f;
        }
      }
      const uint32_t y_lo = lv_lo
          ? (add_res ? mf_add_bf16x2_rn(z0, mf_pack_bf16x2(o0, o1)) : mf_pack_bf16x2(o0, o1))
          : ((preserve_invalid != 0u && add_res != 0u) ? z0 : 0u);
      const uint32_t y_hi = lv_hi
          ? (add_res ? mf_add_bf16x2_rn(z1, mf_pack_bf16x2(o2, o3)) : mf_pack_bf16x2(o2, o3))
          : ((preserve_invalid != 0u && add_res != 0u) ? z1 : 0u);
      *p_lo = y_lo;
      *p_hi = y_hi;
    }
    __syncthreads();
  }

  // Optional single flush of Z_mid (skipped when z_mid_out == nullptr -> zero HBM round-trip!).
  if (z_mid_out != nullptr) {
    for (int idx = tid; idx < BM * kCk; idx += 256) {
      const int r = idx / kCk;
      const int c8 = idx & (kCk - 1);
      const uint32_t jj = col_j0 + static_cast<uint32_t>(r);
      if (row_i < L && jj < L) {
        reinterpret_cast<uint4*>(z_mid_out + (row_tok0 + static_cast<uint64_t>(r)) * C_Z)[c8] =
            sZ[mf_swz<kCk>(r, c8)];
      }
    }
  }

  // 6) TM_in K1 directly from SMEM-resident Z_mid (sZ -> sX normalized -> left/right gated planes!).
  mf_norm_bm32_bf16<C_Z>(
      sZ, sX, sLive, sMean, sRstd,
      norm_kind_in, norm_has_scale_in, norm_has_offset_in,
      ln_in_next_s, ln_in_next_b, eps_in_next, warp, lane);
  __syncthreads();
  if (tm_in_ln_stats_out != nullptr && tid < BM) {
    const uint32_t jj = col_j0 + static_cast<uint32_t>(tid);
    if (row_i < L && jj < L) {
      *reinterpret_cast<float2*>(tm_in_ln_stats_out + (row_tok0 + static_cast<uint64_t>(tid)) * 2ULL) =
          (sLive[tid] != 0u) ? make_float2(sMean[tid], sRstd[tid])
                             : make_float2(0.0f, rsqrtf(eps_in_next));
    }
  }

  const int n_in_blk = static_cast<int>(C_mid_in / 64u);

  auto run_branch = [&](const bf* wp, const bf* wg, const float* bp, const float* bg, bf* dst_planes) {
    for (int nb = 0; nb < n_in_blk; ++nb) {
      const int n0 = nb * 64;
      float acc_p[2][4] = {};
      float acc_g[2][4] = {};
      issue_w64x32(wp, n0, 0, C_Z, 0);
      for (int kb = 0; kb < kNK32Z; ++kb) {
        mf_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb + 1 < kNK32Z) {
          issue_w64x32(wp, n0, (kb + 1) * kKW, C_Z, st ^ 1);
        }
        const uint4* sw = sW + st * kWSlotU4;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf_f[4];
          mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(wm * 16 + lm_r, kb * 4 + kk * 2 + lm_c)]));
          mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
          mf_mma16816_bf16_f32(acc_p[0], af, bf_f[0], bf_f[1]);
          mf_mma16816_bf16_f32(acc_p[1], af, bf_f[2], bf_f[3]);
        }
      }
      __syncthreads();
      issue_w64x32(wg, n0, 0, C_Z, 0);
      for (int kb = 0; kb < kNK32Z; ++kb) {
        mf_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb + 1 < kNK32Z) {
          issue_w64x32(wg, n0, (kb + 1) * kKW, C_Z, st ^ 1);
        }
        const uint4* sw = sW + st * kWSlotU4;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf_f[4];
          mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(wm * 16 + lm_r, kb * 4 + kk * 2 + lm_c)]));
          mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
          mf_mma16816_bf16_f32(acc_g[0], af, bf_f[0], bf_f[1]);
          mf_mma16816_bf16_f32(acc_g[1], af, bf_f[2], bf_f[3]);
        }
      }
      if (!transpose_in_planes) {
        // Dedicated bank-conflict-free sOutPack[32][34] staging -> 100% coalesced 64B stores!
        // (NEVER overlays sZ or sW, and NEVER used for transposed stores.)
        const uint32_t jj_w = col_j0 + static_cast<uint32_t>(lane);
        const bool j_ok = (row_i < L && jj_w < L);
        const uint64_t row_off = static_cast<uint64_t>(row_i) * Ls + jj_w;
        for (int c_half = 0; c_half < 2; ++c_half) {
          const int c_off = c_half * 32;
          if ((wn >> 1) == c_half) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
              const int ch_in_32 = (wn & 1) * 16 + sub * 8 + 2 * t;
              const int ch = n0 + c_off + ch_in_32;
              const float2 vbp = bp ? __ldg(reinterpret_cast<const float2*>(bp + ch)) : make_float2(0.f, 0.f);
              const float2 vbg = bg ? __ldg(reinterpret_cast<const float2*>(bg + ch)) : make_float2(0.f, 0.f);
              const float v0 = lv_lo ? ((acc_p[sub][0] + vbp.x) * mf_sigmoid_f32(acc_g[sub][0] + vbg.x)) : 0.0f;
              const float v1 = lv_lo ? ((acc_p[sub][1] + vbp.y) * mf_sigmoid_f32(acc_g[sub][1] + vbg.y)) : 0.0f;
              const float v2 = lv_hi ? ((acc_p[sub][2] + vbp.x) * mf_sigmoid_f32(acc_g[sub][2] + vbg.x)) : 0.0f;
              const float v3 = lv_hi ? ((acc_p[sub][3] + vbp.y) * mf_sigmoid_f32(acc_g[sub][3] + vbg.y)) : 0.0f;
              sOutPack[(ch_in_32 + 0) * 34 + r_lo] = __float2bfloat16_rn(v0);
              sOutPack[(ch_in_32 + 1) * 34 + r_lo] = __float2bfloat16_rn(v1);
              sOutPack[(ch_in_32 + 0) * 34 + r_hi] = __float2bfloat16_rn(v2);
              sOutPack[(ch_in_32 + 1) * 34 + r_hi] = __float2bfloat16_rn(v3);
            }
          }
          __syncthreads();
          if (j_ok) {
            for (int ch_loc = warp; ch_loc < 32; ch_loc += 8) {
              dst_planes[static_cast<uint64_t>(n0 + c_off + ch_loc) * Ts + row_off] =
                  sOutPack[ch_loc * 34 + lane];
            }
          }
          __syncthreads();
        }
      } else {
        const uint32_t i_lo = sRowI[r_lo], i_hi = sRowI[r_hi];
        const uint32_t j_lo_t = sRowJ[r_lo], j_hi_t = sRowJ[r_hi];
        const uint64_t dst_lo = static_cast<uint64_t>(j_lo_t) * Ls + i_lo;
        const uint64_t dst_hi = static_cast<uint64_t>(j_hi_t) * Ls + i_hi;
        const bool in_lo = (row_i < L && j_lo_t < L && (row_tok0 + static_cast<uint64_t>(r_lo)) < T);
        const bool in_hi = (row_i < L && j_hi_t < L && (row_tok0 + static_cast<uint64_t>(r_hi)) < T);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int ch = n0 + wn * 16 + sub * 8 + 2 * t;
          const float2 vbp = bp ? __ldg(reinterpret_cast<const float2*>(bp + ch)) : make_float2(0.f, 0.f);
          const float2 vbg = bg ? __ldg(reinterpret_cast<const float2*>(bg + ch)) : make_float2(0.f, 0.f);
          if (in_lo) {
            const float v0 = lv_lo ? ((acc_p[sub][0] + vbp.x) * mf_sigmoid_f32(acc_g[sub][0] + vbg.x)) : 0.0f;
            const float v1 = lv_lo ? ((acc_p[sub][1] + vbp.y) * mf_sigmoid_f32(acc_g[sub][1] + vbg.y)) : 0.0f;
            dst_planes[static_cast<uint64_t>(ch + 0) * Ts + dst_lo] = __float2bfloat16_rn(v0);
            dst_planes[static_cast<uint64_t>(ch + 1) * Ts + dst_lo] = __float2bfloat16_rn(v1);
          }
          if (in_hi) {
            const float v2 = lv_hi ? ((acc_p[sub][2] + vbp.x) * mf_sigmoid_f32(acc_g[sub][2] + vbg.x)) : 0.0f;
            const float v3 = lv_hi ? ((acc_p[sub][3] + vbp.y) * mf_sigmoid_f32(acc_g[sub][3] + vbg.y)) : 0.0f;
            dst_planes[static_cast<uint64_t>(ch + 0) * Ts + dst_hi] = __float2bfloat16_rn(v2);
            dst_planes[static_cast<uint64_t>(ch + 1) * Ts + dst_hi] = __float2bfloat16_rn(v3);
          }
        }
        __syncthreads();
      }
    }
  };

  run_branch(w_lp, w_lg, b_lp, b_lg, out_a_planes);
  run_branch(w_rp, w_rg, b_rp, b_rg, out_b_planes);
#else
  (void)ctr_out; (void)z_in; (void)ln_out_s; (void)ln_out_b;
  (void)ln_in_prev_s; (void)ln_in_prev_b; (void)w_op; (void)w_og;
  (void)b_op; (void)b_og; (void)seq_mask_u8; (void)pair_mask_2d;
  (void)keep_u8; (void)kr_ptr; (void)z_mid_out;
  (void)ln_in_next_s; (void)ln_in_next_b;
  (void)w_lp; (void)w_lg; (void)w_rp; (void)w_rg;
  (void)b_lp; (void)b_lg; (void)b_rp; (void)b_rg;
  (void)out_a_planes; (void)out_b_planes; (void)tm_in_ln_stats_out;
  (void)L; (void)Ls; (void)C_mid_out; (void)C_mid_in;
  (void)norm_kind_out; (void)norm_has_scale_out; (void)norm_has_offset_out;
  (void)norm_kind_in; (void)norm_has_scale_in; (void)norm_has_offset_in;
  (void)add_res; (void)transpose_in_planes; (void)preserve_invalid;
  (void)eps_out; (void)eps_in_prev; (void)eps_in_next; (void)fdL;
#endif
}

// Per-row FP32 LayerNorm / RMSNorm / Identity over sSrc[BM=16, C] -> sDst[BM=16, C] (4 warps).
template <int C>
__device__ __forceinline__ void mf_norm_bm16_bf16(
    const uint4* sSrc, uint4* sDst, const uint8_t* sLive,
    float* sMean, float* sRstd,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    const float* __restrict__ gamma, const float* __restrict__ beta, float eps,
    int warp, int lane) {
  constexpr int kCk = C / 8;
  constexpr int kU = kCk / 4;
  const int g = lane >> 2;
  const int t = lane & 3;
  const float inv_c = 1.0f / static_cast<float>(C);
  const float4* g4 = reinterpret_cast<const float4*>(gamma);
  const float4* b4 = reinterpret_cast<const float4*>(beta);
  if (g >= 4 || warp >= 4) return;
  const int r = warp * 4 + g;
  const bool live = (sLive[r] != 0u);
  if (norm_kind == AFM_PF_NORM_IDENTITY) {
    if (sSrc != sDst) {
      #pragma unroll
      for (int u = 0; u < kU; ++u) {
        const int c8 = u * 4 + t;
        sDst[mf_swz<kCk>(r, c8)] = live ? sSrc[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (t == 0) {
      sMean[r] = 0.0f;
      sRstd[r] = live ? 1.0f : 0.0f;
    }
    return;
  }
  float sum = 0.0f, sum_sq = 0.0f;
  #pragma unroll
  for (int u = 0; u < kU; ++u) {
    const int c8 = u * 4 + t;
    const uint4 v = live ? sSrc[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float a = mf_bf16_lo(w[p]);
      const float b = mf_bf16_hi(w[p]);
      sum += a + b;
      sum_sq = fmaf(a, a, fmaf(b, b, sum_sq));
    }
  }
  const float mu = (norm_kind == AFM_PF_NORM_LN && live) ? (mf_quad_sum(sum) * inv_c) : 0.0f;
  float var = 0.0f;
  if (norm_kind == AFM_PF_NORM_LN) {
    #pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int c8 = u * 4 + t;
      const uint4 v = live ? sSrc[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float d0 = mf_bf16_lo(w[p]) - mu;
        const float d1 = mf_bf16_hi(w[p]) - mu;
        var = fmaf(d0, d0, fmaf(d1, d1, var));
      }
    }
    var = mf_quad_sum(var) * inv_c;
  } else {
    var = mf_quad_sum(sum_sq) * inv_c;
  }
  const float rs = live ? rsqrtf(var + eps) : 0.0f;
  if (t == 0) {
    sMean[r] = mu;
    sRstd[r] = rs;
  }
  #pragma unroll
  for (int u = 0; u < kU; ++u) {
    const int c8 = u * 4 + t;
    const uint4 v = live ? sSrc[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    float gv[8] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    float bv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (has_scale && gamma) {
      const float4 s0 = __ldg(g4 + c8 * 2 + 0);
      const float4 s1 = __ldg(g4 + c8 * 2 + 1);
      gv[0] = s0.x; gv[1] = s0.y; gv[2] = s0.z; gv[3] = s0.w;
      gv[4] = s1.x; gv[5] = s1.y; gv[6] = s1.z; gv[7] = s1.w;
    }
    if (has_offset && beta && norm_kind == AFM_PF_NORM_LN) {
      const float4 o0 = __ldg(b4 + c8 * 2 + 0);
      const float4 o1 = __ldg(b4 + c8 * 2 + 1);
      bv[0] = o0.x; bv[1] = o0.y; bv[2] = o0.z; bv[3] = o0.w;
      bv[4] = o1.x; bv[5] = o1.y; bv[6] = o1.z; bv[7] = o1.w;
    }
    uint32_t out_w[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float y0 = live ? ((mf_bf16_lo(w[p]) - mu) * rs * gv[p * 2 + 0] + bv[p * 2 + 0]) : 0.0f;
      const float y1 = live ? ((mf_bf16_hi(w[p]) - mu) * rs * gv[p * 2 + 1] + bv[p * 2 + 1]) : 0.0f;
      out_w[p] = mf_pack_bf16x2(y0, y1);
    }
    sDst[mf_swz<kCk>(r, c8)] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
  }
}

// Wide Seam 1: TM_out K3 -> TM_in K1 (BM=16, 4 warps = 128 thr, C_Z in {320,384,448,512}, <= 48 KiB).
// Uses non-power-of-2-safe index math (idx % kCk) and strict tail masking for L % 8 != 0!
template <int C_Z>
__global__ void __launch_bounds__(128, 2)
pf_seam1_tm_out_k3_to_tm_in_k1_wide_kernel(
    const bf* __restrict__ ctr_out,
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_out_s,
    const float* __restrict__ ln_out_b,
    const float* __restrict__ ln_in_prev_s,
    const float* __restrict__ ln_in_prev_b,
    const bf* __restrict__ w_op,
    const bf* __restrict__ w_og,
    const float* __restrict__ b_op,
    const float* __restrict__ b_og,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ z_mid_out,
    const float* __restrict__ ln_in_next_s,
    const float* __restrict__ ln_in_next_b,
    const bf* __restrict__ w_lp,
    const bf* __restrict__ w_lg,
    const bf* __restrict__ w_rp,
    const bf* __restrict__ w_rg,
    const float* __restrict__ b_lp,
    const float* __restrict__ b_lg,
    const float* __restrict__ b_rp,
    const float* __restrict__ b_rg,
    bf* __restrict__ out_a_planes,
    bf* __restrict__ out_b_planes,
    uint32_t L, uint32_t Ls, uint32_t C_mid_out, uint32_t C_mid_in,
    uint8_t norm_kind_out, uint8_t norm_has_scale_out, uint8_t norm_has_offset_out,
    uint8_t norm_kind_in, uint8_t norm_has_scale_in, uint8_t norm_has_offset_in,
    uint8_t add_res, uint8_t transpose_in_planes,
    float eps_out, float eps_in_prev, float eps_in_next) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(C_Z == 320 || C_Z == 384 || C_Z == 448 || C_Z == 512,
                "C_Z must be in {320, 384, 448, 512}");
  constexpr int BM = kSeamWideBm;
  constexpr int kCk = C_Z / 8;
  constexpr int kNBlk = C_Z / 64;
  constexpr int kKW = 32;
  constexpr int kWkCk = kKW / 8;
  constexpr int kWSlotU4 = 64 * kWkCk;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sZ = reinterpret_cast<uint4*>(smem_raw);
  uint4* sX = sZ + BM * kCk;
  uint4* sW = sX + BM * kCk;
  uint8_t* sMeta = reinterpret_cast<uint8_t*>(sW + 2 * kWSlotU4);
  float* sMean = reinterpret_cast<float*>(sMeta);
  float* sRstd = sMean + BM;
  uint8_t* sLive = reinterpret_cast<uint8_t*>(sRstd + BM);
  bf* sOutPack = reinterpret_cast<bf*>(sMeta + Seam1WideSmemBytes<C_Z>::kMetaBytes);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn = warp;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
  const int lm_bk = (lane >> 3) & 1;

  const uint64_t Ts = static_cast<uint64_t>(Ls) * static_cast<uint64_t>(Ls);
  const uint32_t row_i = blockIdx.y;
  const uint32_t col_j0 = blockIdx.x * BM;
  const uint64_t row_tok0 = static_cast<uint64_t>(row_i) * L + col_j0;

  if (tid < BM) {
    const uint32_t jj = col_j0 + static_cast<uint32_t>(tid);
    uint8_t lv = 0u;
    if (row_i < L && jj < L) {
      lv = 1u;
      if (seq_mask_u8 && (__ldg(seq_mask_u8 + row_i) == 0u || __ldg(seq_mask_u8 + jj) == 0u)) {
        lv = 0u;
      }
      if (lv && pair_mask_2d && __ldg(pair_mask_2d + row_tok0 + tid) == 0u) lv = 0u;
    }
    sLive[tid] = lv;
  }
  __syncthreads();

  for (int idx = tid; idx < BM * kCk; idx += 128) {
    const int r = idx / kCk;
    const int c8 = idx - r * kCk;
    const bool lv = (sLive[r] != 0u);
    const uint64_t g_tok = lv ? (row_tok0 + static_cast<uint64_t>(r)) : 0ULL;
    mf_cp_async16(mf_smem_u32(&sZ[mf_swz<kCk>(r, c8)]),
                  reinterpret_cast<const uint4*>(z_in + g_tok * C_Z) + c8,
                  lv ? 16u : 0u);
  }
  mf_cp_async_commit();

  bf* sXb = reinterpret_cast<bf*>(sX);
  if (lane < BM) {
    const uint32_t j_lane = col_j0 + static_cast<uint32_t>(lane);
    const bool lv_lane = (sLive[lane] != 0u);
    const uint64_t tp_lane = static_cast<uint64_t>(row_i) * Ls + j_lane;
    for (uint32_t c = warp; c < C_Z; c += 4u) {
      const uint16_t val = (lv_lane && c < C_mid_out)
          ? *reinterpret_cast<const uint16_t*>(ctr_out + static_cast<uint64_t>(c) * Ts + tp_lane)
          : static_cast<uint16_t>(0u);
      const int c8 = static_cast<int>(c >> 3);
      const int sub = static_cast<int>(c & 7u);
      reinterpret_cast<uint16_t*>(sXb + mf_swz<kCk>(lane, c8) * 8)[sub] = val;
    }
  }
  mf_cp_async_wait<0>();
  __syncthreads();

  for (int r = warp; r < BM; r += 4) {
    const bool lv = (sLive[r] != 0u);
    if (norm_kind_out != AFM_PF_NORM_IDENTITY && lv) {
      const float inv_cm = 1.0f / static_cast<float>(C_mid_out);
      float sum = 0.0f, sum_sq = 0.0f;
      for (uint32_t c = lane; c < C_mid_out; c += 32u) {
        const float v = __bfloat162float(reinterpret_cast<const bf*>(sXb + mf_swz<kCk>(r, c >> 3) * 8)[c & 7u]);
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
      }
      const float mu = (norm_kind_out == AFM_PF_NORM_LN) ? (sum * inv_cm) : 0.0f;
      float var = 0.0f;
      if (norm_kind_out == AFM_PF_NORM_LN) {
        for (uint32_t c = lane; c < C_mid_out; c += 32u) {
          const float v = __bfloat162float(reinterpret_cast<const bf*>(sXb + mf_swz<kCk>(r, c >> 3) * 8)[c & 7u]);
          const float d = v - mu;
          var = fmaf(d, d, var);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
        var *= inv_cm;
      } else {
        var = sum_sq * inv_cm;
      }
      const float rs = rsqrtf(var + eps_out);
      for (uint32_t c = lane; c < C_mid_out; c += 32u) {
        float v = __bfloat162float(reinterpret_cast<const bf*>(sXb + mf_swz<kCk>(r, c >> 3) * 8)[c & 7u]);
        v = (v - mu) * rs;
        if (norm_has_scale_out && ln_out_s) v *= __ldg(ln_out_s + c);
        if (norm_has_offset_out && ln_out_b && norm_kind_out == AFM_PF_NORM_LN) v += __ldg(ln_out_b + c);
        reinterpret_cast<bf*>(sXb + mf_swz<kCk>(r, c >> 3) * 8)[c & 7u] = __float2bfloat16_rn(v);
      }
    }
  }
  __syncthreads();

  auto issue_w64x32 = [&](const bf* W, int n0, int k0, int k_stride, int slot) {
    uint4* dst = sW + slot * kWSlotU4;
    for (int idx = tid; idx < 64 * kWkCk; idx += 128) {
      const int nr = idx / kWkCk;
      const int cc = idx & (kWkCk - 1);
      mf_cp_async16_nb(mf_smem_u32(&dst[mf_swz<kWkCk>(nr, cc)]),
                       reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0 + nr) * k_stride + k0) + cc);
    }
    mf_cp_async_commit();
  };

  float accP[kNBlk][2][4];
  #pragma unroll
  for (int nb = 0; nb < kNBlk; ++nb) {
    accP[nb][0][0] = accP[nb][0][1] = accP[nb][0][2] = accP[nb][0][3] = 0.0f;
    accP[nb][1][0] = accP[nb][1][1] = accP[nb][1][2] = accP[nb][1][3] = 0.0f;
  }
  const int n_k32_out = static_cast<int>(C_mid_out / kKW);
  for (int nb = 0; nb < kNBlk; ++nb) {
    const int n0 = nb * 64;
    issue_w64x32(w_op, n0, 0, static_cast<int>(C_mid_out), 0);
    for (int kb = 0; kb < n_k32_out; ++kb) {
      mf_cp_async_wait<0>();
      __syncthreads();
      const int st = kb & 1;
      if (kb + 1 < n_k32_out) {
        issue_w64x32(w_op, n0, (kb + 1) * kKW, static_cast<int>(C_mid_out), st ^ 1);
      }
      const uint4* sw = sW + st * kWSlotU4;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4], bf_f[4];
        mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(lm_r, kb * 4 + kk * 2 + lm_c)]));
        mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
        mf_mma16816_bf16_f32(accP[nb][0], af, bf_f[0], bf_f[1]);
        mf_mma16816_bf16_f32(accP[nb][1], af, bf_f[2], bf_f[3]);
      }
    }
    __syncthreads();
  }

  mf_norm_bm16_bf16<C_Z>(
      sZ, sX, sLive, sMean, sRstd,
      norm_kind_in, norm_has_scale_in, norm_has_offset_in,
      ln_in_prev_s, ln_in_prev_b, eps_in_prev, warp, lane);
  __syncthreads();

  const int r_lo = g;
  const int r_hi = g + 8;
  const bool lv_lo = (sLive[r_lo] != 0u);
  const bool lv_hi = (sLive[r_hi] != 0u);
  constexpr int kNK32Z = C_Z / kKW;

  for (int nb = 0; nb < kNBlk; ++nb) {
    const int n0 = nb * 64;
    float accG[2][4] = {};
    issue_w64x32(w_og, n0, 0, C_Z, 0);
    for (int kb = 0; kb < kNK32Z; ++kb) {
      mf_cp_async_wait<0>();
      __syncthreads();
      const int st = kb & 1;
      if (kb + 1 < kNK32Z) {
        issue_w64x32(w_og, n0, (kb + 1) * kKW, C_Z, st ^ 1);
      }
      const uint4* sw = sW + st * kWSlotU4;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4], bf_f[4];
        mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(lm_r, kb * 4 + kk * 2 + lm_c)]));
        mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
        mf_mma16816_bf16_f32(accG[0], af, bf_f[0], bf_f[1]);
        mf_mma16816_bf16_f32(accG[1], af, bf_f[2], bf_f[3]);
      }
    }
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int col = n0 + wn * 16 + sub * 8 + 2 * t;
      const int c8 = col >> 3;
      const int woff = (col >> 1) & 3;
      const float2 vbp = b_op ? __ldg(reinterpret_cast<const float2*>(b_op + col)) : make_float2(0.f, 0.f);
      const float2 vbg = b_og ? __ldg(reinterpret_cast<const float2*>(b_og + col)) : make_float2(0.f, 0.f);
      uint32_t* p_lo = reinterpret_cast<uint32_t*>(&sZ[mf_swz<kCk>(r_lo, c8)]) + woff;
      uint32_t* p_hi = reinterpret_cast<uint32_t*>(&sZ[mf_swz<kCk>(r_hi, c8)]) + woff;
      const uint32_t z0 = add_res ? *p_lo : 0u;
      const uint32_t z1 = add_res ? *p_hi : 0u;
      const float o0 = lv_lo ? ((accP[nb][sub][0] + vbp.x) * mf_sigmoid_f32(accG[sub][0] + vbg.x)) : 0.0f;
      const float o1 = lv_lo ? ((accP[nb][sub][1] + vbp.y) * mf_sigmoid_f32(accG[sub][1] + vbg.y)) : 0.0f;
      const float o2 = lv_hi ? ((accP[nb][sub][2] + vbp.x) * mf_sigmoid_f32(accG[sub][2] + vbg.x)) : 0.0f;
      const float o3 = lv_hi ? ((accP[nb][sub][3] + vbp.y) * mf_sigmoid_f32(accG[sub][3] + vbg.y)) : 0.0f;
      *p_lo = lv_lo ? (add_res ? mf_add_bf16x2_rn(z0, mf_pack_bf16x2(o0, o1)) : mf_pack_bf16x2(o0, o1)) : 0u;
      *p_hi = lv_hi ? (add_res ? mf_add_bf16x2_rn(z1, mf_pack_bf16x2(o2, o3)) : mf_pack_bf16x2(o2, o3)) : 0u;
    }
    __syncthreads();
  }

  if (z_mid_out != nullptr) {
    for (int idx = tid; idx < BM * kCk; idx += 128) {
      const int r = idx / kCk;
      const int c8 = idx - r * kCk;
      const uint32_t jj = col_j0 + static_cast<uint32_t>(r);
      if (row_i < L && jj < L) {
        reinterpret_cast<uint4*>(z_mid_out + (row_tok0 + static_cast<uint64_t>(r)) * C_Z)[c8] =
            sZ[mf_swz<kCk>(r, c8)];
      }
    }
  }

  mf_norm_bm16_bf16<C_Z>(
      sZ, sX, sLive, sMean, sRstd,
      norm_kind_in, norm_has_scale_in, norm_has_offset_in,
      ln_in_next_s, ln_in_next_b, eps_in_next, warp, lane);
  __syncthreads();

  const int n_in_blk = static_cast<int>(C_mid_in / 64u);
  auto run_branch = [&](const bf* wp, const bf* wg, const float* bp, const float* bg, bf* dst_planes) {
    for (int nb = 0; nb < n_in_blk; ++nb) {
      const int n0 = nb * 64;
      float acc_p[2][4] = {};
      float acc_g[2][4] = {};
      issue_w64x32(wp, n0, 0, C_Z, 0);
      for (int kb = 0; kb < kNK32Z; ++kb) {
        mf_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb + 1 < kNK32Z) issue_w64x32(wp, n0, (kb + 1) * kKW, C_Z, st ^ 1);
        const uint4* sw = sW + st * kWSlotU4;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf_f[4];
          mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(lm_r, kb * 4 + kk * 2 + lm_c)]));
          mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
          mf_mma16816_bf16_f32(acc_p[0], af, bf_f[0], bf_f[1]);
          mf_mma16816_bf16_f32(acc_p[1], af, bf_f[2], bf_f[3]);
        }
      }
      __syncthreads();
      issue_w64x32(wg, n0, 0, C_Z, 0);
      for (int kb = 0; kb < kNK32Z; ++kb) {
        mf_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb + 1 < kNK32Z) issue_w64x32(wg, n0, (kb + 1) * kKW, C_Z, st ^ 1);
        const uint4* sw = sW + st * kWSlotU4;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf_f[4];
          mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(lm_r, kb * 4 + kk * 2 + lm_c)]));
          mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
          mf_mma16816_bf16_f32(acc_g[0], af, bf_f[0], bf_f[1]);
          mf_mma16816_bf16_f32(acc_g[1], af, bf_f[2], bf_f[3]);
        }
      }
      if (!transpose_in_planes) {
        const uint32_t jj_w = col_j0 + static_cast<uint32_t>(lane);
        const bool j_ok = (lane < BM) && (row_i < L) && (jj_w < L);
        const uint64_t row_off = static_cast<uint64_t>(row_i) * Ls + jj_w;
        for (int c_half = 0; c_half < 2; ++c_half) {
          const int c_off = c_half * 32;
          if ((wn >> 1) == c_half) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
              const int ch_in_32 = (wn & 1) * 16 + sub * 8 + 2 * t;
              const int ch = n0 + c_off + ch_in_32;
              const float2 vbp = bp ? __ldg(reinterpret_cast<const float2*>(bp + ch)) : make_float2(0.f, 0.f);
              const float2 vbg = bg ? __ldg(reinterpret_cast<const float2*>(bg + ch)) : make_float2(0.f, 0.f);
              sOutPack[(ch_in_32 + 0) * 18 + r_lo] = __float2bfloat16_rn(lv_lo ? ((acc_p[sub][0] + vbp.x) * mf_sigmoid_f32(acc_g[sub][0] + vbg.x)) : 0.0f);
              sOutPack[(ch_in_32 + 1) * 18 + r_lo] = __float2bfloat16_rn(lv_lo ? ((acc_p[sub][1] + vbp.y) * mf_sigmoid_f32(acc_g[sub][1] + vbg.y)) : 0.0f);
              sOutPack[(ch_in_32 + 0) * 18 + r_hi] = __float2bfloat16_rn(lv_hi ? ((acc_p[sub][2] + vbp.x) * mf_sigmoid_f32(acc_g[sub][2] + vbg.x)) : 0.0f);
              sOutPack[(ch_in_32 + 1) * 18 + r_hi] = __float2bfloat16_rn(lv_hi ? ((acc_p[sub][3] + vbp.y) * mf_sigmoid_f32(acc_g[sub][3] + vbg.y)) : 0.0f);
            }
          }
          __syncthreads();
          if (j_ok) {
            for (int ch_loc = warp; ch_loc < 32; ch_loc += 4) {
              dst_planes[static_cast<uint64_t>(n0 + c_off + ch_loc) * Ts + row_off] =
                  sOutPack[ch_loc * 18 + lane];
            }
          }
          __syncthreads();
        }
      } else {
        const uint32_t j_lo_t = col_j0 + static_cast<uint32_t>(r_lo);
        const uint32_t j_hi_t = col_j0 + static_cast<uint32_t>(r_hi);
        const bool in_lo = (row_i < L && j_lo_t < L);
        const bool in_hi = (row_i < L && j_hi_t < L);
        const uint64_t dst_lo = static_cast<uint64_t>(j_lo_t) * Ls + row_i;
        const uint64_t dst_hi = static_cast<uint64_t>(j_hi_t) * Ls + row_i;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int ch = n0 + wn * 16 + sub * 8 + 2 * t;
          const float2 vbp = bp ? __ldg(reinterpret_cast<const float2*>(bp + ch)) : make_float2(0.f, 0.f);
          const float2 vbg = bg ? __ldg(reinterpret_cast<const float2*>(bg + ch)) : make_float2(0.f, 0.f);
          if (in_lo) {
            dst_planes[static_cast<uint64_t>(ch + 0) * Ts + dst_lo] = __float2bfloat16_rn(lv_lo ? ((acc_p[sub][0] + vbp.x) * mf_sigmoid_f32(acc_g[sub][0] + vbg.x)) : 0.0f);
            dst_planes[static_cast<uint64_t>(ch + 1) * Ts + dst_lo] = __float2bfloat16_rn(lv_lo ? ((acc_p[sub][1] + vbp.y) * mf_sigmoid_f32(acc_g[sub][1] + vbg.y)) : 0.0f);
          }
          if (in_hi) {
            dst_planes[static_cast<uint64_t>(ch + 0) * Ts + dst_hi] = __float2bfloat16_rn(lv_hi ? ((acc_p[sub][2] + vbp.x) * mf_sigmoid_f32(acc_g[sub][2] + vbg.x)) : 0.0f);
            dst_planes[static_cast<uint64_t>(ch + 1) * Ts + dst_hi] = __float2bfloat16_rn(lv_hi ? ((acc_p[sub][3] + vbp.y) * mf_sigmoid_f32(acc_g[sub][3] + vbg.y)) : 0.0f);
          }
        }
        __syncthreads();
      }
    }
  };
  run_branch(w_lp, w_lg, b_lp, b_lg, out_a_planes);
  run_branch(w_rp, w_rg, b_rp, b_rg, out_b_planes);
#else
  (void)ctr_out; (void)z_in; (void)ln_out_s; (void)ln_out_b;
  (void)ln_in_prev_s; (void)ln_in_prev_b; (void)w_op; (void)w_og;
  (void)b_op; (void)b_og; (void)seq_mask_u8; (void)pair_mask_2d;
  (void)z_mid_out; (void)ln_in_next_s; (void)ln_in_next_b;
  (void)w_lp; (void)w_lg; (void)w_rp; (void)w_rg;
  (void)b_lp; (void)b_lg; (void)b_rp; (void)b_rg;
  (void)out_a_planes; (void)out_b_planes;
  (void)L; (void)Ls; (void)C_mid_out; (void)C_mid_in;
  (void)norm_kind_out; (void)norm_has_scale_out; (void)norm_has_offset_out;
  (void)norm_kind_in; (void)norm_has_scale_in; (void)norm_has_offset_in;
  (void)add_res; (void)transpose_in_planes;
  (void)eps_out; (void)eps_in_prev; (void)eps_in_next;
#endif
}

// Fused TM_in K3 -> PairTrans SwiGLU (BM=16, 4 warps = 128 thr, C_Z=256, 27,648 B <= 48 KiB).
// Keeps z_mid2 resident in sZ (ZERO z_mid2 HBM write/read: -151 MiB/blk at L=384, C_z=256!).
template <int C_Z>
__global__ void __launch_bounds__(128, 3)
pf_seam_tmin_k3_to_pt_kernel(
    const bf* __restrict__ ctr_out,
    const bf* __restrict__ z_mid1_in,
    const float* __restrict__ tm_ln_out_s,
    const float* __restrict__ tm_ln_out_b,
    const float* __restrict__ tm_ln_in_s,
    const float* __restrict__ tm_ln_in_b,
    const bf* __restrict__ w_op,
    const bf* __restrict__ w_og,
    const float* __restrict__ b_op,
    const float* __restrict__ b_og,
    const float* __restrict__ pt_ln_s,
    const float* __restrict__ pt_ln_b,
    const bf* __restrict__ w_a,
    const bf* __restrict__ w_b,
    const bf* __restrict__ w_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ z_out,
    uint32_t L, uint32_t Ls, uint32_t C_mid_in, uint32_t H,
    uint8_t norm_kind_pair, uint8_t norm_has_scale_pair, uint8_t norm_has_offset_pair,
    uint8_t add_res, float eps_pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(C_Z == 256, "pf_seam_tmin_k3_to_pt_kernel currently supports C_Z == 256");
  constexpr int BM = kSeamWideBm;
  constexpr int BH = 64;
  constexpr int kCk = C_Z / 8;
  constexpr int kHCk = BH / 8;
  constexpr int kNBlk = C_Z / 64;
  constexpr int kKW = 32;
  constexpr int kWkCk = kKW / 8;
  constexpr int kWSlotU4 = 64 * kWkCk;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sZ = reinterpret_cast<uint4*>(smem_raw);
  uint4* sX = sZ + BM * kCk;
  uint4* sH = sX + BM * kCk;
  uint4* sW = sH + BM * kHCk;
  uint8_t* sMeta = reinterpret_cast<uint8_t*>(sW + 2 * kWSlotU4);
  float* sMean = reinterpret_cast<float*>(sMeta);
  float* sRstd = sMean + BM;
  uint8_t* sLive = reinterpret_cast<uint8_t*>(sRstd + BM);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn = warp;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
  const int lm_bk = (lane >> 3) & 1;

  const uint64_t Ts = static_cast<uint64_t>(Ls) * static_cast<uint64_t>(Ls);
  const uint32_t row_i = blockIdx.y;
  const uint32_t col_j0 = blockIdx.x * BM;
  const uint64_t row_tok0 = static_cast<uint64_t>(row_i) * L + col_j0;

  if (tid < BM) {
    const uint32_t jj = col_j0 + static_cast<uint32_t>(tid);
    uint8_t lv = 0u;
    if (row_i < L && jj < L) {
      lv = 1u;
      if (seq_mask_u8 && (__ldg(seq_mask_u8 + row_i) == 0u || __ldg(seq_mask_u8 + jj) == 0u)) {
        lv = 0u;
      }
      if (lv && pair_mask_2d && __ldg(pair_mask_2d + row_tok0 + tid) == 0u) lv = 0u;
    }
    sLive[tid] = lv;
  }
  __syncthreads();

  for (int idx = tid; idx < BM * kCk; idx += 128) {
    const int r = idx / kCk;
    const int c8 = idx & (kCk - 1);
    const bool lv = (sLive[r] != 0u);
    const uint64_t g_tok = lv ? (row_tok0 + static_cast<uint64_t>(r)) : 0ULL;
    mf_cp_async16(mf_smem_u32(&sZ[mf_swz<kCk>(r, c8)]),
                  reinterpret_cast<const uint4*>(z_mid1_in + g_tok * C_Z) + c8,
                  lv ? 16u : 0u);
  }
  mf_cp_async_commit();

  bf* sXb = reinterpret_cast<bf*>(sX);
  if (lane < BM) {
    const uint32_t j_lane = col_j0 + static_cast<uint32_t>(lane);
    const bool lv_lane = (sLive[lane] != 0u);
    const uint64_t tp_lane = static_cast<uint64_t>(row_i) * Ls + j_lane;
    for (uint32_t c = warp; c < C_Z; c += 4u) {
      const uint16_t val = (lv_lane && c < C_mid_in)
          ? *reinterpret_cast<const uint16_t*>(ctr_out + static_cast<uint64_t>(c) * Ts + tp_lane)
          : static_cast<uint16_t>(0u);
      reinterpret_cast<uint16_t*>(sXb + mf_swz<kCk>(lane, c >> 3) * 8)[c & 7u] = val;
    }
  }
  mf_cp_async_wait<0>();
  __syncthreads();

  for (int r = warp; r < BM; r += 4) {
    const bool lv = (sLive[r] != 0u);
    if (norm_kind_pair != AFM_PF_NORM_IDENTITY && lv) {
      const float inv_cm = 1.0f / static_cast<float>(C_mid_in);
      float sum = 0.0f, sum_sq = 0.0f;
      for (uint32_t c = lane; c < C_mid_in; c += 32u) {
        const float v = __bfloat162float(reinterpret_cast<const bf*>(sXb + mf_swz<kCk>(r, c >> 3) * 8)[c & 7u]);
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
      }
      const float mu = (norm_kind_pair == AFM_PF_NORM_LN) ? (sum * inv_cm) : 0.0f;
      float var = 0.0f;
      if (norm_kind_pair == AFM_PF_NORM_LN) {
        for (uint32_t c = lane; c < C_mid_in; c += 32u) {
          const float v = __bfloat162float(reinterpret_cast<const bf*>(sXb + mf_swz<kCk>(r, c >> 3) * 8)[c & 7u]);
          const float d = v - mu;
          var = fmaf(d, d, var);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
        var *= inv_cm;
      } else {
        var = sum_sq * inv_cm;
      }
      const float rs = rsqrtf(var + eps_pair);
      for (uint32_t c = lane; c < C_mid_in; c += 32u) {
        float v = __bfloat162float(reinterpret_cast<const bf*>(sXb + mf_swz<kCk>(r, c >> 3) * 8)[c & 7u]);
        v = (v - mu) * rs;
        if (norm_has_scale_pair && tm_ln_out_s) v *= __ldg(tm_ln_out_s + c);
        if (norm_has_offset_pair && tm_ln_out_b && norm_kind_pair == AFM_PF_NORM_LN) v += __ldg(tm_ln_out_b + c);
        reinterpret_cast<bf*>(sXb + mf_swz<kCk>(r, c >> 3) * 8)[c & 7u] = __float2bfloat16_rn(v);
      }
    }
  }
  __syncthreads();

  auto issue_w64x32 = [&](const bf* W, int n0, int k0, int k_stride, int slot) {
    uint4* dst = sW + slot * kWSlotU4;
    for (int idx = tid; idx < 64 * kWkCk; idx += 128) {
      const int nr = idx / kWkCk;
      const int cc = idx & (kWkCk - 1);
      mf_cp_async16_nb(mf_smem_u32(&dst[mf_swz<kWkCk>(nr, cc)]),
                       reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0 + nr) * k_stride + k0) + cc);
    }
    mf_cp_async_commit();
  };

  float acc[kNBlk][2][4];
  #pragma unroll
  for (int nb = 0; nb < kNBlk; ++nb) {
    acc[nb][0][0] = acc[nb][0][1] = acc[nb][0][2] = acc[nb][0][3] = 0.0f;
    acc[nb][1][0] = acc[nb][1][1] = acc[nb][1][2] = acc[nb][1][3] = 0.0f;
  }
  const int n_k32_in = static_cast<int>(C_mid_in / kKW);
  for (int nb = 0; nb < kNBlk; ++nb) {
    const int n0 = nb * 64;
    issue_w64x32(w_op, n0, 0, static_cast<int>(C_mid_in), 0);
    for (int kb = 0; kb < n_k32_in; ++kb) {
      mf_cp_async_wait<0>();
      __syncthreads();
      const int st = kb & 1;
      if (kb + 1 < n_k32_in) issue_w64x32(w_op, n0, (kb + 1) * kKW, static_cast<int>(C_mid_in), st ^ 1);
      const uint4* sw = sW + st * kWSlotU4;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4], bf_f[4];
        mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(lm_r, kb * 4 + kk * 2 + lm_c)]));
        mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
        mf_mma16816_bf16_f32(acc[nb][0], af, bf_f[0], bf_f[1]);
        mf_mma16816_bf16_f32(acc[nb][1], af, bf_f[2], bf_f[3]);
      }
    }
    __syncthreads();
  }

  mf_norm_bm16_bf16<C_Z>(
      sZ, sX, sLive, sMean, sRstd,
      norm_kind_pair, norm_has_scale_pair, norm_has_offset_pair,
      tm_ln_in_s, tm_ln_in_b, eps_pair, warp, lane);
  __syncthreads();

  const int r_lo = g;
  const int r_hi = g + 8;
  const bool lv_lo = (sLive[r_lo] != 0u);
  const bool lv_hi = (sLive[r_hi] != 0u);
  constexpr int kNK32Z = C_Z / kKW;

  for (int nb = 0; nb < kNBlk; ++nb) {
    const int n0 = nb * 64;
    float accG[2][4] = {};
    issue_w64x32(w_og, n0, 0, C_Z, 0);
    for (int kb = 0; kb < kNK32Z; ++kb) {
      mf_cp_async_wait<0>();
      __syncthreads();
      const int st = kb & 1;
      if (kb + 1 < kNK32Z) issue_w64x32(w_og, n0, (kb + 1) * kKW, C_Z, st ^ 1);
      const uint4* sw = sW + st * kWSlotU4;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4], bf_f[4];
        mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(lm_r, kb * 4 + kk * 2 + lm_c)]));
        mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
        mf_mma16816_bf16_f32(accG[0], af, bf_f[0], bf_f[1]);
        mf_mma16816_bf16_f32(accG[1], af, bf_f[2], bf_f[3]);
      }
    }
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int col = n0 + wn * 16 + sub * 8 + 2 * t;
      const int c8 = col >> 3;
      const int woff = (col >> 1) & 3;
      const float2 vbp = b_op ? __ldg(reinterpret_cast<const float2*>(b_op + col)) : make_float2(0.f, 0.f);
      const float2 vbg = b_og ? __ldg(reinterpret_cast<const float2*>(b_og + col)) : make_float2(0.f, 0.f);
      uint32_t* p_lo = reinterpret_cast<uint32_t*>(&sZ[mf_swz<kCk>(r_lo, c8)]) + woff;
      uint32_t* p_hi = reinterpret_cast<uint32_t*>(&sZ[mf_swz<kCk>(r_hi, c8)]) + woff;
      const uint32_t z0 = *p_lo;
      const uint32_t z1 = *p_hi;
      const float o0 = lv_lo ? ((acc[nb][sub][0] + vbp.x) * mf_sigmoid_f32(accG[sub][0] + vbg.x)) : 0.0f;
      const float o1 = lv_lo ? ((acc[nb][sub][1] + vbp.y) * mf_sigmoid_f32(accG[sub][1] + vbg.y)) : 0.0f;
      const float o2 = lv_hi ? ((acc[nb][sub][2] + vbp.x) * mf_sigmoid_f32(accG[sub][2] + vbg.x)) : 0.0f;
      const float o3 = lv_hi ? ((acc[nb][sub][3] + vbp.y) * mf_sigmoid_f32(accG[sub][3] + vbg.y)) : 0.0f;
      *p_lo = lv_lo ? mf_add_bf16x2_rn(z0, mf_pack_bf16x2(o0, o1)) : 0u;
      *p_hi = lv_hi ? mf_add_bf16x2_rn(z1, mf_pack_bf16x2(o2, o3)) : 0u;
    }
    __syncthreads();
  }

  // PairTrans SwiGLU directly from SMEM-resident z_mid2 in sZ (0 HBM round-trip!).
  mf_norm_bm16_bf16<C_Z>(
      sZ, sX, sLive, sMean, sRstd,
      norm_kind_pair, norm_has_scale_pair, norm_has_offset_pair,
      pt_ln_s, pt_ln_b, eps_pair, warp, lane);
  __syncthreads();

  #pragma unroll
  for (int nb = 0; nb < kNBlk; ++nb) {
    acc[nb][0][0] = acc[nb][0][1] = acc[nb][0][2] = acc[nb][0][3] = 0.0f;
    acc[nb][1][0] = acc[nb][1][1] = acc[nb][1][2] = acc[nb][1][3] = 0.0f;
  }
  for (uint32_t h0 = 0u; h0 < H; h0 += BH) {
    float accA[2][4] = {};
    float accB[2][4] = {};
    issue_w64x32(w_a, static_cast<int>(h0), 0, C_Z, 0);
    for (int kb = 0; kb < kNK32Z; ++kb) {
      mf_cp_async_wait<0>();
      __syncthreads();
      const int st = kb & 1;
      if (kb + 1 < kNK32Z) issue_w64x32(w_a, static_cast<int>(h0), (kb + 1) * kKW, C_Z, st ^ 1);
      const uint4* sw = sW + st * kWSlotU4;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4], bf_f[4];
        mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(lm_r, kb * 4 + kk * 2 + lm_c)]));
        mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
        mf_mma16816_bf16_f32(accA[0], af, bf_f[0], bf_f[1]);
        mf_mma16816_bf16_f32(accA[1], af, bf_f[2], bf_f[3]);
      }
    }
    __syncthreads();
    issue_w64x32(w_b, static_cast<int>(h0), 0, C_Z, 0);
    for (int kb = 0; kb < kNK32Z; ++kb) {
      mf_cp_async_wait<0>();
      __syncthreads();
      const int st = kb & 1;
      if (kb + 1 < kNK32Z) issue_w64x32(w_b, static_cast<int>(h0), (kb + 1) * kKW, C_Z, st ^ 1);
      const uint4* sw = sW + st * kWSlotU4;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4], bf_f[4];
        mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(lm_r, kb * 4 + kk * 2 + lm_c)]));
        mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
        mf_mma16816_bf16_f32(accB[0], af, bf_f[0], bf_f[1]);
        mf_mma16816_bf16_f32(accB[1], af, bf_f[2], bf_f[3]);
      }
    }
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int hc = wn * 16 + sub * 8 + 2 * t;
      const int hc8 = hc >> 3;
      const int woff = (hc >> 1) & 3;
      uint32_t* p_lo = reinterpret_cast<uint32_t*>(&sH[mf_swz<kHCk>(r_lo, hc8)]) + woff;
      uint32_t* p_hi = reinterpret_cast<uint32_t*>(&sH[mf_swz<kHCk>(r_hi, hc8)]) + woff;
      *p_lo = lv_lo ? mf_pack_bf16x2(mf_silu_f32(accA[sub][0]) * accB[sub][0],
                                     mf_silu_f32(accA[sub][1]) * accB[sub][1]) : 0u;
      *p_hi = lv_hi ? mf_pack_bf16x2(mf_silu_f32(accA[sub][2]) * accB[sub][2],
                                     mf_silu_f32(accA[sub][3]) * accB[sub][3]) : 0u;
    }
    __syncthreads();
    for (int nb = 0; nb < kNBlk; ++nb) {
      const int n0 = nb * 64;
      issue_w64x32(w_out, n0, static_cast<int>(h0), static_cast<int>(H), 0);
      for (int kb = 0; kb < 2; ++kb) {
        mf_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb == 0) issue_w64x32(w_out, n0, static_cast<int>(h0) + kKW, static_cast<int>(H), st ^ 1);
        const uint4* sw = sW + st * kWSlotU4;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf_f[4];
          mf_ldsm_x4(af, mf_smem_u32(&sH[mf_swz<kHCk>(lm_r, kb * 4 + kk * 2 + lm_c)]));
          mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
          mf_mma16816_bf16_f32(acc[nb][0], af, bf_f[0], bf_f[1]);
          mf_mma16816_bf16_f32(acc[nb][1], af, bf_f[2], bf_f[3]);
        }
      }
      __syncthreads();
    }
  }

  const uint32_t j_lo = col_j0 + static_cast<uint32_t>(r_lo);
  const uint32_t j_hi = col_j0 + static_cast<uint32_t>(r_hi);
  const bool in_lo = (row_i < L && j_lo < L);
  const bool in_hi = (row_i < L && j_hi < L);
  const uint64_t tok_lo = row_tok0 + static_cast<uint64_t>(r_lo);
  const uint64_t tok_hi = row_tok0 + static_cast<uint64_t>(r_hi);
  #pragma unroll
  for (int nb = 0; nb < kNBlk; ++nb) {
    const int n0 = nb * 64;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int col = n0 + wn * 16 + sub * 8 + 2 * t;
      const int c8 = col >> 3;
      const int woff = (col >> 1) & 3;
      if (in_lo) {
        const uint32_t z0 = add_res ? *(reinterpret_cast<const uint32_t*>(&sZ[mf_swz<kCk>(r_lo, c8)]) + woff) : 0u;
        const uint32_t p0 = lv_lo ? mf_pack_bf16x2(acc[nb][sub][0], acc[nb][sub][1]) : 0u;
        *reinterpret_cast<uint32_t*>(z_out + tok_lo * C_Z + col) =
            lv_lo ? (add_res ? mf_add_bf16x2_rn(z0, p0) : p0) : 0u;
      }
      if (in_hi) {
        const uint32_t z1 = add_res ? *(reinterpret_cast<const uint32_t*>(&sZ[mf_swz<kCk>(r_hi, c8)]) + woff) : 0u;
        const uint32_t p1 = lv_hi ? mf_pack_bf16x2(acc[nb][sub][2], acc[nb][sub][3]) : 0u;
        *reinterpret_cast<uint32_t*>(z_out + tok_hi * C_Z + col) =
            lv_hi ? (add_res ? mf_add_bf16x2_rn(z1, p1) : p1) : 0u;
      }
    }
  }
#else
  (void)ctr_out; (void)z_mid1_in; (void)tm_ln_out_s; (void)tm_ln_out_b;
  (void)tm_ln_in_s; (void)tm_ln_in_b; (void)w_op; (void)w_og;
  (void)b_op; (void)b_og; (void)pt_ln_s; (void)pt_ln_b;
  (void)w_a; (void)w_b; (void)w_out; (void)seq_mask_u8; (void)pair_mask_2d;
  (void)z_out; (void)L; (void)Ls; (void)C_mid_in; (void)H;
  (void)norm_kind_pair; (void)norm_has_scale_pair; (void)norm_has_offset_pair;
  (void)add_res; (void)eps_pair;
#endif
}

// ============================================================================
// SEAM 2 + SEAM 2.5: SMEM-Resident PairTrans SwiGLU + Dual Single APB Emit
//   C_Z in {128, 256}, BM=32, HS_MAX <= 64, SMEM <= 45 KiB.
//   Eliminates PairTrans H-hidden HBM round-trip AND Single APB Z_out re-read!
// ============================================================================
template <int C_Z, int HS_MAX>
__global__ void __launch_bounds__(256, 2)
pf_seam25_swiglu_dual_emit_kernel(
    const bf* __restrict__ z_in,
    const float* __restrict__ pt_ln_s,
    const float* __restrict__ pt_ln_b,
    const bf* __restrict__ w_a,
    const bf* __restrict__ w_b,
    const bf* __restrict__ w_out,
    const float* __restrict__ apb_ln_z_s,
    const float* __restrict__ apb_ln_z_b,
    const bf* __restrict__ z_proj_w,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ z_out,
    bf* __restrict__ pair_bias_out,
    float* __restrict__ pt_ln_stats_out,
    uint32_t L, uint32_t H, uint32_t H_s,
    uint8_t norm_pt_kind, uint8_t norm_pt_scale, uint8_t norm_pt_offset,
    uint8_t norm_z_kind, uint8_t norm_z_scale, uint8_t norm_z_offset,
    uint8_t add_res, float eps_pt, float eps_z, FastDiv fdL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(C_Z == 128 || C_Z == 256, "C_Z must be 128 or 256");
  static_assert(HS_MAX > 0 && HS_MAX <= 64 && (HS_MAX % 8) == 0, "HS_MAX invalid");
  constexpr int BM = kSeamBm;
  constexpr int BH = 64;
  constexpr int kCk = C_Z / 8;         // 16 or 32
  constexpr int kHCk = BH / 8;         // 8
  constexpr int kNBlk = C_Z / 64;      // 2 or 4
  constexpr int kKW = 32;
  constexpr int kWkCk = kKW / 8;       // 4
  constexpr int kWSlotU4 = (C_Z == 128) ? (64 * 8) : (64 * 4);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sZ = reinterpret_cast<uint4*>(smem_raw);                    // [32, C_Z] bf16
  uint4* sX = sZ + BM * kCk;                                         // [32, C_Z] bf16
  uint4* sH = sX + BM * kCk;                                         // [32, 64] bf16 (4 KiB)
  uint4* sW = sH + BM * kHCk;                                        // 2 slots
  uint8_t* sMeta = reinterpret_cast<uint8_t*>(sW + 2 * kWSlotU4);
  float* sMean = reinterpret_cast<float*>(sMeta);                    // 128 B
  float* sRstd = sMean + BM;                                         // 128 B
  uint8_t* sLive = reinterpret_cast<uint8_t*>(sRstd + BM);           // 32 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;            // 0..1 (16 rows)
  const int wn = warp & 3;             // 0..3 (16 cols)
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
  const int lm_bk = (lane >> 3) & 1;

  const uint32_t T = L * L;
  const uint64_t L2 = static_cast<uint64_t>(T);
  const uint32_t t0 = blockIdx.x * BM;

  if (tid < BM) {
    const uint32_t tok = t0 + static_cast<uint32_t>(tid);
    uint8_t lv = 0u;
    if (tok < T) {
      uint32_t jj = 0u;
      const uint32_t ii = fdL.div_u(tok, jj);
      lv = 1u;
      if (seq_mask_u8 && (__ldg(seq_mask_u8 + ii) == 0u || __ldg(seq_mask_u8 + jj) == 0u)) {
        lv = 0u;
      }
      if (lv && pair_mask_2d && __ldg(pair_mask_2d + tok) == 0u) {
        lv = 0u;
      }
    }
    sLive[tid] = lv;
  }
  __syncthreads();

  // 1) Async-load z_in[32, C_Z] -> sZ (kept for residual add!).
  for (int idx = tid; idx < BM * kCk; idx += 256) {
    const int r = idx / kCk;
    const int c8 = idx & (kCk - 1);
    const bool lv = (sLive[r] != 0u);
    const uint64_t g_tok = lv ? static_cast<uint64_t>(t0 + static_cast<uint32_t>(r)) : 0ULL;
    mf_cp_async16(mf_smem_u32(&sZ[mf_swz<kCk>(r, c8)]),
                  reinterpret_cast<const uint4*>(z_in + g_tok * C_Z) + c8,
                  lv ? 16u : 0u);
  }
  mf_cp_async_commit();
  mf_cp_async_wait<0>();
  __syncthreads();

  // 2) PairTrans Norm -> sX (leaves raw z_in untouched in sZ!).
  mf_norm_bm32_bf16<C_Z>(
      sZ, sX, sLive, sMean, sRstd,
      norm_pt_kind, norm_pt_scale, norm_pt_offset,
      pt_ln_s, pt_ln_b, eps_pt, warp, lane);
  __syncthreads();
  if (pt_ln_stats_out != nullptr && tid < BM) {
    const uint32_t tok = t0 + static_cast<uint32_t>(tid);
    if (tok < T) {
      *reinterpret_cast<float2*>(pt_ln_stats_out + static_cast<uint64_t>(tok) * 2ULL) =
          (sLive[tid] != 0u) ? make_float2(sMean[tid], sRstd[tid])
                             : make_float2(0.0f, rsqrtf(eps_pt));
    }
  }

  auto issue_w64x32 = [&](const bf* W, int n0, int k0, int k_stride, int slot) {
    uint4* dst = sW + slot * kWSlotU4;
    for (int idx = tid; idx < 64 * kWkCk; idx += 256) {
      const int nr = idx / kWkCk;
      const int cc = idx & (kWkCk - 1);
      mf_cp_async16_nb(mf_smem_u32(&dst[mf_swz<kWkCk>(nr, cc)]),
                       reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0 + nr) * k_stride + k0) + cc);
    }
    mf_cp_async_commit();
  };

  float acc_y[kNBlk][2][4];
  #pragma unroll
  for (int nb = 0; nb < kNBlk; ++nb) {
    acc_y[nb][0][0] = acc_y[nb][0][1] = acc_y[nb][0][2] = acc_y[nb][0][3] = 0.0f;
    acc_y[nb][1][0] = acc_y[nb][1][1] = acc_y[nb][1][2] = acc_y[nb][1][3] = 0.0f;
  }

  const int r_lo = wm * 16 + g;
  const int r_hi = r_lo + 8;
  constexpr int kNK32Z = C_Z / kKW;

  // 3) Hidden-slice streaming SwiGLU loop (BH=64 -> ZERO H-hidden HBM traffic!).
  for (uint32_t h0 = 0u; h0 < H; h0 += BH) {
    float acc_a[2][4] = {};
    float acc_b[2][4] = {};

    // W_a slice
    issue_w64x32(w_a, static_cast<int>(h0), 0, C_Z, 0);
    for (int kb = 0; kb < kNK32Z; ++kb) {
      mf_cp_async_wait<0>();
      __syncthreads();
      const int st = kb & 1;
      if (kb + 1 < kNK32Z) {
        issue_w64x32(w_a, static_cast<int>(h0), (kb + 1) * kKW, C_Z, st ^ 1);
      }
      const uint4* sw = sW + st * kWSlotU4;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4], bf_f[4];
        mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(wm * 16 + lm_r, kb * 4 + kk * 2 + lm_c)]));
        mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
        mf_mma16816_bf16_f32(acc_a[0], af, bf_f[0], bf_f[1]);
        mf_mma16816_bf16_f32(acc_a[1], af, bf_f[2], bf_f[3]);
      }
    }
    __syncthreads();

    // W_b slice
    issue_w64x32(w_b, static_cast<int>(h0), 0, C_Z, 0);
    for (int kb = 0; kb < kNK32Z; ++kb) {
      mf_cp_async_wait<0>();
      __syncthreads();
      const int st = kb & 1;
      if (kb + 1 < kNK32Z) {
        issue_w64x32(w_b, static_cast<int>(h0), (kb + 1) * kKW, C_Z, st ^ 1);
      }
      const uint4* sw = sW + st * kWSlotU4;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4], bf_f[4];
        mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(wm * 16 + lm_r, kb * 4 + kk * 2 + lm_c)]));
        mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
        mf_mma16816_bf16_f32(acc_b[0], af, bf_f[0], bf_f[1]);
        mf_mma16816_bf16_f32(acc_b[1], af, bf_f[2], bf_f[3]);
      }
    }

    // FP32 SiLU(a) * b -> BF16 into sH[32, 64]
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int hcol = wn * 16 + sub * 8 + 2 * t;
      const int h8 = hcol >> 3;
      const int woff = (hcol >> 1) & 3;
      const uint32_t p_lo = mf_pack_bf16x2(
          mf_silu_f32(acc_a[sub][0]) * acc_b[sub][0],
          mf_silu_f32(acc_a[sub][1]) * acc_b[sub][1]);
      const uint32_t p_hi = mf_pack_bf16x2(
          mf_silu_f32(acc_a[sub][2]) * acc_b[sub][2],
          mf_silu_f32(acc_a[sub][3]) * acc_b[sub][3]);
      reinterpret_cast<uint32_t*>(&sH[mf_swz<kHCk>(r_lo, h8)])[woff] = p_lo;
      reinterpret_cast<uint32_t*>(&sH[mf_swz<kHCk>(r_hi, h8)])[woff] = p_hi;
    }
    __syncthreads();

    // GEMM2: acc_y[nb] += sH[32, 64] @ W_out[nb*64:+64, h0:+64]^T
    for (int nb = 0; nb < kNBlk; ++nb) {
      const int n0 = nb * 64;
      issue_w64x32(w_out, n0, static_cast<int>(h0), static_cast<int>(H), 0);
      for (int kb = 0; kb < 2; ++kb) {
        mf_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb == 0) {
          issue_w64x32(w_out, n0, static_cast<int>(h0) + kKW, static_cast<int>(H), 1);
        }
        const uint4* sw = sW + st * kWSlotU4;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf_f[4];
          mf_ldsm_x4(af, mf_smem_u32(&sH[mf_swz<kHCk>(wm * 16 + lm_r, kb * 4 + kk * 2 + lm_c)]));
          mf_ldsm_x4(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
          mf_mma16816_bf16_f32(acc_y[nb][0], af, bf_f[0], bf_f[1]);
          mf_mma16816_bf16_f32(acc_y[nb][1], af, bf_f[2], bf_f[3]);
        }
      }
      __syncthreads();
    }
  }

  // 4) Form Z_out = (add_res ? z_in : 0) + acc_y -> keep hot in sZ AND flush once to z_out!
  const bool lv_lo = (sLive[r_lo] != 0u);
  const bool lv_hi = (sLive[r_hi] != 0u);
  #pragma unroll
  for (int nb = 0; nb < kNBlk; ++nb) {
    const int n0 = nb * 64;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int col = n0 + wn * 16 + sub * 8 + 2 * t;
      const int c8 = col >> 3;
      const int woff = (col >> 1) & 3;
      uint32_t* p_lo = reinterpret_cast<uint32_t*>(&sZ[mf_swz<kCk>(r_lo, c8)]) + woff;
      uint32_t* p_hi = reinterpret_cast<uint32_t*>(&sZ[mf_swz<kCk>(r_hi, c8)]) + woff;
      const uint32_t z0 = add_res ? *p_lo : 0u;
      const uint32_t z1 = add_res ? *p_hi : 0u;
      const uint32_t y_lo = lv_lo
          ? (add_res ? mf_add_bf16x2_rn(z0, mf_pack_bf16x2(acc_y[nb][sub][0], acc_y[nb][sub][1]))
                     : mf_pack_bf16x2(acc_y[nb][sub][0], acc_y[nb][sub][1]))
          : 0u;
      const uint32_t y_hi = lv_hi
          ? (add_res ? mf_add_bf16x2_rn(z1, mf_pack_bf16x2(acc_y[nb][sub][2], acc_y[nb][sub][3]))
                     : mf_pack_bf16x2(acc_y[nb][sub][2], acc_y[nb][sub][3]))
          : 0u;
      *p_lo = y_lo;
      *p_hi = y_hi;
    }
  }
  __syncthreads();

  if (z_out != nullptr) {
    for (int idx = tid; idx < BM * kCk; idx += 256) {
      const int r = idx / kCk;
      const int c8 = idx & (kCk - 1);
      const uint32_t tok = t0 + static_cast<uint32_t>(r);
      if (tok < T) {
        reinterpret_cast<uint4*>(z_out + static_cast<uint64_t>(tok) * C_Z)[c8] =
            sZ[mf_swz<kCk>(r, c8)];
      }
    }
  }

  // 5) SEAM 2.5 Dual Emit: while Z_out is hot in sZ, emit head-major Single APB
  //    pair_bias[H_s, L, L] = Norm_z(Z_out) @ z_proj_w^T in the EXACT same kernel!
  if (pair_bias_out != nullptr && H_s > 0u && z_proj_w != nullptr) {
    mf_norm_bm32_bf16<C_Z>(
        sZ, sX, sLive, sMean, sRstd,
        norm_z_kind, norm_z_scale, norm_z_offset,
        apb_ln_z_s, apb_ln_z_b, eps_z, warp, lane);
    __syncthreads();

    // Load z_proj_w[0..H_s, kb*32:+32] into sW (zero-padded to 64 rows so ldmatrix is always safe).
    const uint32_t hs_pad = (H_s + 15u) & ~15u;
    const uint32_t tok_lo = t0 + static_cast<uint32_t>(r_lo);
    const uint32_t tok_hi = t0 + static_cast<uint32_t>(r_hi);
    for (uint32_t hb = 0u; hb < hs_pad; hb += 64u) {
      float acc_pb[2][4] = {};
      for (int kb = 0; kb < kNK32Z; ++kb) {
        uint4* dst = sW + (kb & 1) * kWSlotU4;
        for (int idx = tid; idx < 64 * kWkCk; idx += 256) {
          const int nr = idx / kWkCk;
          const int cc = idx & (kWkCk - 1);
          const uint32_t gh = hb + static_cast<uint32_t>(nr);
          const bool ok = (gh < H_s);
          mf_cp_async16(mf_smem_u32(&dst[mf_swz<kWkCk>(nr, cc)]),
                        reinterpret_cast<const uint4*>(z_proj_w + static_cast<uint64_t>(ok ? gh : 0u) * C_Z + kb * kKW) + cc,
                        ok ? 16u : 0u);
        }
        mf_cp_async_commit();
        mf_cp_async_wait<0>();
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf_f[4];
          mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(wm * 16 + lm_r, kb * 4 + kk * 2 + lm_c)]));
          mf_ldsm_x4(bf_f, mf_smem_u32(&dst[mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk)]));
          mf_mma16816_bf16_f32(acc_pb[0], af, bf_f[0], bf_f[1]);
          mf_mma16816_bf16_f32(acc_pb[1], af, bf_f[2], bf_f[3]);
        }
        __syncthreads();
      }
      // Write head-major pair_bias[h, i, j] = pair_bias_out[h * L2 + tok].
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const uint32_t h0_col = hb + static_cast<uint32_t>(wn * 16 + sub * 8 + 2 * t);
        if (h0_col < H_s && tok_lo < T) {
          pair_bias_out[static_cast<uint64_t>(h0_col) * L2 + tok_lo] =
              __float2bfloat16_rn(lv_lo ? acc_pb[sub][0] : 0.0f);
          if (h0_col + 1u < H_s) {
            pair_bias_out[static_cast<uint64_t>(h0_col + 1u) * L2 + tok_lo] =
                __float2bfloat16_rn(lv_lo ? acc_pb[sub][1] : 0.0f);
          }
        }
        if (h0_col < H_s && tok_hi < T) {
          pair_bias_out[static_cast<uint64_t>(h0_col) * L2 + tok_hi] =
              __float2bfloat16_rn(lv_hi ? acc_pb[sub][2] : 0.0f);
          if (h0_col + 1u < H_s) {
            pair_bias_out[static_cast<uint64_t>(h0_col + 1u) * L2 + tok_hi] =
                __float2bfloat16_rn(lv_hi ? acc_pb[sub][3] : 0.0f);
          }
        }
      }
    }
  }
#else
  (void)z_in; (void)pt_ln_s; (void)pt_ln_b; (void)w_a; (void)w_b; (void)w_out;
  (void)apb_ln_z_s; (void)apb_ln_z_b; (void)z_proj_w;
  (void)seq_mask_u8; (void)pair_mask_2d; (void)z_out; (void)pair_bias_out;
  (void)pt_ln_stats_out; (void)L; (void)H; (void)H_s;
  (void)norm_pt_kind; (void)norm_pt_scale; (void)norm_pt_offset;
  (void)norm_z_kind; (void)norm_z_scale; (void)norm_z_offset;
  (void)add_res; (void)eps_pt; (void)eps_z; (void)fdL;
#endif
}

// ============================================================================
// W8-B: SEAM 2.5 C_Z=128 BM=64, BH=32, kKW=64 + Coalesced uint4 Bias Emit
//   - 100% of 256 threads active in LayerNorm (8 warps x 8 rows x 4 thr/row; 0 idle!)
//   - True 2-slot double-buffered kKW=64 ring across w_a -> w_b -> w_out
//     (2 K-steps instead of 4, 100% overlapped cp.async, 2x fewer barriers/token!)
//   - 2x fewer CTAs = 2x fewer HBM/L2 weight reads (L=384 & L=1400!)
//   - SMEM-transposed [32, 72] bf16 coalesced uint4 (16B) writes to pair_bias_out
//   - Single u32 sbase addressing, 46,080 B SMEM (<= 48 KiB, 2 CTAs/SM), 0 B spills!
// ============================================================================
template <int C>
__device__ __forceinline__ void mf_norm_bm64_bf16(
    const uint4* sSrc, uint4* sDst, const uint8_t* sLive,
    float* sMean, float* sRstd,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    const float* __restrict__ gamma, const float* __restrict__ beta, float eps,
    int warp, int lane) {
  constexpr int kCk = C / 8;         // 16 (C=128)
  constexpr int kU = kCk / 4;        // 4
  const int g = lane >> 2;           // 0..7 (ALL 8 groups active -> 0% idle!)
  const int t = lane & 3;            // 0..3
  const int r = warp * 8 + g;        // 0..63
  const float inv_c = 1.0f / static_cast<float>(C);
  const float4* g4 = reinterpret_cast<const float4*>(gamma);
  const float4* b4 = reinterpret_cast<const float4*>(beta);

  const bool live = (sLive[r] != 0u);
  if (norm_kind == AFM_PF_NORM_IDENTITY) {
    if (sSrc != sDst) {
      #pragma unroll
      for (int u = 0; u < kU; ++u) {
        const int c8 = u * 4 + t;
        sDst[mf_swz<kCk>(r, c8)] = live ? sSrc[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (t == 0) {
      sMean[r] = 0.0f;
      sRstd[r] = live ? 1.0f : 0.0f;
    }
    return;
  }

  float sum = 0.0f;
  float sum_sq = 0.0f;
  #pragma unroll
  for (int u = 0; u < kU; ++u) {
    const int c8 = u * 4 + t;
    const uint4 v = live ? sSrc[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float a = mf_bf16_lo(w[p]);
      const float b = mf_bf16_hi(w[p]);
      sum += a + b;
      sum_sq = fmaf(a, a, fmaf(b, b, sum_sq));
    }
  }
  const float mu = (norm_kind == AFM_PF_NORM_LN && live) ? (mf_quad_sum(sum) * inv_c) : 0.0f;
  float var = 0.0f;
  if (norm_kind == AFM_PF_NORM_LN) {
    #pragma unroll
    for (int u = 0; u < kU; ++u) {
      const int c8 = u * 4 + t;
      const uint4 v = live ? sSrc[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float d0 = mf_bf16_lo(w[p]) - mu;
        const float d1 = mf_bf16_hi(w[p]) - mu;
        var = fmaf(d0, d0, fmaf(d1, d1, var));
      }
    }
    var = mf_quad_sum(var) * inv_c;
  } else {
    var = mf_quad_sum(sum_sq) * inv_c;
  }
  const float rs = live ? rsqrtf(var + eps) : 0.0f;
  if (t == 0) {
    sMean[r] = mu;
    sRstd[r] = rs;
  }
  #pragma unroll
  for (int u = 0; u < kU; ++u) {
    const int c8 = u * 4 + t;
    const uint4 v = live ? sSrc[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    float gv[8] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    float bv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (has_scale && gamma) {
      const float4 s0 = __ldg(g4 + c8 * 2 + 0);
      const float4 s1 = __ldg(g4 + c8 * 2 + 1);
      gv[0] = s0.x; gv[1] = s0.y; gv[2] = s0.z; gv[3] = s0.w;
      gv[4] = s1.x; gv[5] = s1.y; gv[6] = s1.z; gv[7] = s1.w;
    }
    if (has_offset && beta && norm_kind == AFM_PF_NORM_LN) {
      const float4 o0 = __ldg(b4 + c8 * 2 + 0);
      const float4 o1 = __ldg(b4 + c8 * 2 + 1);
      bv[0] = o0.x; bv[1] = o0.y; bv[2] = o0.z; bv[3] = o0.w;
      bv[4] = o1.x; bv[5] = o1.y; bv[6] = o1.z; bv[7] = o1.w;
    }
    uint32_t out_w[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float y0 = live ? ((mf_bf16_lo(w[p]) - mu) * rs * gv[p * 2 + 0] + bv[p * 2 + 0]) : 0.0f;
      const float y1 = live ? ((mf_bf16_hi(w[p]) - mu) * rs * gv[p * 2 + 1] + bv[p * 2 + 1]) : 0.0f;
      out_w[p] = mf_pack_bf16x2(y0, y1);
    }
    sDst[mf_swz<kCk>(r, c8)] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
  }
}

template <int HS_MAX>
__global__ void __launch_bounds__(256, 2)
pf_seam25_swiglu_dual_emit_c128_bm64_kernel(
    const bf* __restrict__ z_in,
    const float* __restrict__ pt_ln_s,
    const float* __restrict__ pt_ln_b,
    const bf* __restrict__ w_a,
    const bf* __restrict__ w_b,
    const bf* __restrict__ w_out,
    const float* __restrict__ apb_ln_z_s,
    const float* __restrict__ apb_ln_z_b,
    const bf* __restrict__ z_proj_w,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ z_out,
    bf* __restrict__ pair_bias_out,
    float* __restrict__ pt_ln_stats_out,
    uint32_t L, uint32_t H, uint32_t H_s,
    uint8_t norm_pt_kind, uint8_t norm_pt_scale, uint8_t norm_pt_offset,
    uint8_t norm_z_kind, uint8_t norm_z_scale, uint8_t norm_z_offset,
    uint8_t add_res, float eps_pt, float eps_z, FastDiv fdL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(HS_MAX > 0 && HS_MAX <= 64 && (HS_MAX % 8) == 0, "HS_MAX invalid");
  using Layout = Seam25Bm64SmemBytes<128, HS_MAX>;
  constexpr int C_Z = 128;
  constexpr int BM = kSeamBm64;       // 64
  constexpr int BH = 32;              // 32 hidden channels per slice -> 4 KiB sH, kKW=64!
  constexpr int kCk = C_Z / 8;        // 16 uint4/row
  constexpr int kW1Ck = 64 / 8;       // 8 uint4/row for [32, 64] w_a/w_b/z_proj_w tile
  [[maybe_unused]] constexpr int kW2Ck = 32 / 8;       // 4 uint4/row for [64, 32] w_out tile
  constexpr int kWSlotBytes = 4096;   // 256 uint4 = 4 KiB/slot (EXACTLY 1 cp.async 16B per thread!)
  constexpr int kBiasStride = Layout::kBiasTransposeStride;  // 72 bf16 = 144 B (16B-aligned!)

  extern __shared__ __align__(128) uint8_t smem_raw[];
  const uint32_t sbase = mf_smem_u32(smem_raw);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;          // 0..7 -> 4x2 warps
  const int lane = tid & 31;
  const int wm = warp >> 1;           // 0..3 (16 rows each -> 64 rows!)
  const int wn = warp & 1;            // 0..1 (16 cols of 32-col tile; 32 cols of 64-col tile!)
  const int gid = lane >> 2;          // 0..7
  const int t = lane & 3;             // 0..3

  const uint32_t T = L * L;
  const uint64_t L2 = static_cast<uint64_t>(T);
  const uint32_t t0 = blockIdx.x * static_cast<uint32_t>(BM);

  {
    uint8_t* sLive = smem_raw + Layout::kOffLive;
    if (tid < BM) {
      const uint32_t tok = t0 + static_cast<uint32_t>(tid);
      uint8_t lv = 0u;
      if (tok < T) {
        uint32_t jj = 0u;
        const uint32_t ii = fdL.div_u(tok, jj);
        lv = 1u;
        if (seq_mask_u8 && (__ldg(seq_mask_u8 + ii) == 0u || __ldg(seq_mask_u8 + jj) == 0u)) {
          lv = 0u;
        }
        if (lv && pair_mask_2d && __ldg(pair_mask_2d + tok) == 0u) {
          lv = 0u;
        }
      }
      sLive[tid] = lv;
    }
    __syncthreads();

    // 1) Async-load z_in[64, 128] -> sZ (kept resident for residual add).
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 4;         // / 16
      const int c8 = idx & 15;
      const bool lv = (sLive[r] != 0u);
      const uint64_t g_tok = lv ? static_cast<uint64_t>(t0 + static_cast<uint32_t>(r)) : 0ULL;
      mf_cp_async16(sbase + Layout::kOffZ + static_cast<uint32_t>(mf_swz<kCk>(r, c8) * 16),
                    reinterpret_cast<const uint4*>(z_in + g_tok * C_Z) + c8,
                    lv ? 16u : 0u);
    }
    mf_cp_async_commit();
    mf_cp_async_wait<0>();
    __syncthreads();

    // 2) Full-occupancy PairTrans Norm (256/256 threads active!) sZ -> sX.
    mf_norm_bm64_bf16<C_Z>(
        reinterpret_cast<const uint4*>(smem_raw + Layout::kOffZ),
        reinterpret_cast<uint4*>(smem_raw + Layout::kOffX),
        sLive,
        reinterpret_cast<float*>(smem_raw + Layout::kOffMean),
        reinterpret_cast<float*>(smem_raw + Layout::kOffRstd),
        norm_pt_kind, norm_pt_scale, norm_pt_offset,
        pt_ln_s, pt_ln_b, eps_pt, warp, lane);
    __syncthreads();
    if (pt_ln_stats_out != nullptr && tid < BM) {
      const uint32_t tok = t0 + static_cast<uint32_t>(tid);
      if (tok < T) {
        const float* sMean = reinterpret_cast<const float*>(smem_raw + Layout::kOffMean);
        const float* sRstd = reinterpret_cast<const float*>(smem_raw + Layout::kOffRstd);
        *reinterpret_cast<float2*>(pt_ln_stats_out + static_cast<uint64_t>(tok) * 2ULL) =
            (sLive[tid] != 0u) ? make_float2(sMean[tid], sRstd[tid])
                               : make_float2(0.0f, rsqrtf(eps_pt));
      }
    }
  }

  auto issue_w32x64 = [&](const bf* W, uint32_t n0, uint32_t k0, int slot) {
    const int nr = tid >> 3;          // 0..31
    const int cc = tid & 7;           // 0..7
    const uint32_t dst = sbase + Layout::kOffW + static_cast<uint32_t>(slot * kWSlotBytes) +
                         static_cast<uint32_t>(mf_swz<kW1Ck>(nr, cc) * 16);
    mf_cp_async16_nb(dst, reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0 + nr) * C_Z + k0) + cc);
    mf_cp_async_commit();
  };

  auto issue_w64x32 = [&](const bf* W, uint32_t n0, uint32_t k0, int slot) {
    const int nr = tid >> 2;          // 0..63
    const int cc = tid & 3;           // 0..3
    const uint32_t dst = sbase + Layout::kOffW + static_cast<uint32_t>(slot * kWSlotBytes) +
                         static_cast<uint32_t>(mf_swz4_0bc(nr, cc) * 16);
    mf_cp_async16_nb(dst, reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0 + nr) * H + k0) + cc);
    mf_cp_async_commit();
  };

  auto mma_k64_slice = [&](float (&acc)[2][4], int k_half, int slot) {
    const int lm_r = lane & 15;
    const int lm_c = lane >> 4;
    const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
    const int lm_bk = (lane >> 3) & 1;
    const uint32_t sw_base = sbase + Layout::kOffW + static_cast<uint32_t>(slot * kWSlotBytes);
    const uint32_t sx_base = sbase + Layout::kOffX;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t af[4], bf_f[4];
      mf_ldsm_x4(af, sx_base + static_cast<uint32_t>(mf_swz<kCk>(wm * 16 + lm_r, k_half * 8 + kk * 2 + lm_c) * 16));
      mf_ldsm_x4(bf_f, sw_base + static_cast<uint32_t>(mf_swz<kW1Ck>(wn * 16 + lm_bn, kk * 2 + lm_bk) * 16));
      mf_mma16816_bf16_f32(acc[0], af, bf_f[0], bf_f[1]);
      mf_mma16816_bf16_f32(acc[1], af, bf_f[2], bf_f[3]);
    }
  };

  float acc_y[2][4][4];
  #pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      acc_y[nb][sub][0] = acc_y[nb][sub][1] = acc_y[nb][sub][2] = acc_y[nb][sub][3] = 0.0f;
    }
  }

  const int r_lo = wm * 16 + gid;
  const int r_hi = r_lo + 8;

  // 3) True double-buffered ring across w_a(0)->w_a(64)->w_b(0)->w_b(64)->w_out(0)->w_out(1).
  //    Every cp.async 16B load is overlapped behind Tensor-Core MMA; only 6 barriers per 32H / 64 tokens!
  issue_w32x64(w_a, 0u, 0u, 0);
  #pragma unroll 1
  for (uint32_t h0 = 0u; h0 < H; h0 += static_cast<uint32_t>(BH)) {
    float acc_a[2][4] = {};
    float acc_b[2][4] = {};

    mf_cp_async_wait<0>();
    __syncthreads();
    issue_w32x64(w_a, h0, 64u, 1);
    mma_k64_slice(acc_a, 0, 0);

    mf_cp_async_wait<0>();
    __syncthreads();
    issue_w32x64(w_b, h0, 0u, 0);
    mma_k64_slice(acc_a, 1, 1);

    mf_cp_async_wait<0>();
    __syncthreads();
    issue_w32x64(w_b, h0, 64u, 1);
    mma_k64_slice(acc_b, 0, 0);

    mf_cp_async_wait<0>();
    __syncthreads();
    issue_w64x32(w_out, 0u, h0, 0);
    mma_k64_slice(acc_b, 1, 1);

    // Exact FP32 SiLU(a) * b -> BF16 into zero-bank-conflict sH[64, 32].
    {
      uint4* sH = reinterpret_cast<uint4*>(smem_raw + Layout::kOffH);
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int hcol = wn * 16 + sub * 8 + 2 * t;
        const int h8 = hcol >> 3;
        const int woff = (hcol >> 1) & 3;
        const uint32_t p_lo = mf_pack_bf16x2(
            mf_silu_f32(acc_a[sub][0]) * acc_b[sub][0],
            mf_silu_f32(acc_a[sub][1]) * acc_b[sub][1]);
        const uint32_t p_hi = mf_pack_bf16x2(
            mf_silu_f32(acc_a[sub][2]) * acc_b[sub][2],
            mf_silu_f32(acc_a[sub][3]) * acc_b[sub][3]);
        reinterpret_cast<uint32_t*>(&sH[mf_swz4_0bc(r_lo, h8)])[woff] = p_lo;
        reinterpret_cast<uint32_t*>(&sH[mf_swz4_0bc(r_hi, h8)])[woff] = p_hi;
      }
    }

    mf_cp_async_wait<0>();
    __syncthreads();
    issue_w64x32(w_out, 64u, h0, 1);
    {
      const int lm_r = lane & 15;
      const int lm_c = lane >> 4;
      const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
      const int lm_bk = (lane >> 3) & 1;
      const uint32_t sh_base = sbase + Layout::kOffH;
      const uint32_t sw0 = sbase + Layout::kOffW;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4];
        mf_ldsm_x4(af, sh_base + static_cast<uint32_t>(mf_swz4_0bc(wm * 16 + lm_r, kk * 2 + lm_c) * 16));
        #pragma unroll
        for (int sub16 = 0; sub16 < 2; ++sub16) {
          uint32_t bf_f[4];
          mf_ldsm_x4(bf_f, sw0 + static_cast<uint32_t>(mf_swz4_0bc(wn * 32 + sub16 * 16 + lm_bn, kk * 2 + lm_bk) * 16));
          mf_mma16816_bf16_f32(acc_y[0][sub16 * 2 + 0], af, bf_f[0], bf_f[1]);
          mf_mma16816_bf16_f32(acc_y[0][sub16 * 2 + 1], af, bf_f[2], bf_f[3]);
        }
      }
    }

    mf_cp_async_wait<0>();
    __syncthreads();
    if (h0 + static_cast<uint32_t>(BH) < H) {
      issue_w32x64(w_a, h0 + static_cast<uint32_t>(BH), 0u, 0);
    }
    {
      const int lm_r = lane & 15;
      const int lm_c = lane >> 4;
      const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
      const int lm_bk = (lane >> 3) & 1;
      const uint32_t sh_base = sbase + Layout::kOffH;
      const uint32_t sw1 = sbase + Layout::kOffW + static_cast<uint32_t>(kWSlotBytes);
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4];
        mf_ldsm_x4(af, sh_base + static_cast<uint32_t>(mf_swz4_0bc(wm * 16 + lm_r, kk * 2 + lm_c) * 16));
        #pragma unroll
        for (int sub16 = 0; sub16 < 2; ++sub16) {
          uint32_t bf_f[4];
          mf_ldsm_x4(bf_f, sw1 + static_cast<uint32_t>(mf_swz4_0bc(wn * 32 + sub16 * 16 + lm_bn, kk * 2 + lm_bk) * 16));
          mf_mma16816_bf16_f32(acc_y[1][sub16 * 2 + 0], af, bf_f[0], bf_f[1]);
          mf_mma16816_bf16_f32(acc_y[1][sub16 * 2 + 1], af, bf_f[2], bf_f[3]);
        }
      }
    }
  }

  // 4) Residual epilogue: Z_out = (add_res ? z_in : 0) + acc_y -> sZ AND flush once to z_out.
  const uint8_t* sLive = smem_raw + Layout::kOffLive;
  const bool lv_lo = (sLive[r_lo] != 0u);
  const bool lv_hi = (sLive[r_hi] != 0u);
  {
    uint4* sZ = reinterpret_cast<uint4*>(smem_raw + Layout::kOffZ);
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      #pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int col = nb * 64 + wn * 32 + sub * 8 + 2 * t;
        const int c8 = col >> 3;
        const int woff = (col >> 1) & 3;
        uint32_t* p_lo = reinterpret_cast<uint32_t*>(&sZ[mf_swz<kCk>(r_lo, c8)]) + woff;
        uint32_t* p_hi = reinterpret_cast<uint32_t*>(&sZ[mf_swz<kCk>(r_hi, c8)]) + woff;
        const uint32_t z0 = add_res ? *p_lo : 0u;
        const uint32_t z1 = add_res ? *p_hi : 0u;
        const uint32_t d_lo = mf_pack_bf16x2(acc_y[nb][sub][0], acc_y[nb][sub][1]);
        const uint32_t d_hi = mf_pack_bf16x2(acc_y[nb][sub][2], acc_y[nb][sub][3]);
        *p_lo = lv_lo ? (add_res ? mf_add_bf16x2_rn(z0, d_lo) : d_lo) : 0u;
        *p_hi = lv_hi ? (add_res ? mf_add_bf16x2_rn(z1, d_hi) : d_hi) : 0u;
      }
    }
    __syncthreads();

    if (z_out != nullptr) {
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + tid;
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const uint32_t tok = t0 + static_cast<uint32_t>(r);
        if (tok < T) {
          reinterpret_cast<uint4*>(z_out + static_cast<uint64_t>(tok) * C_Z)[c8] =
              sZ[mf_swz<kCk>(r, c8)];
        }
      }
    }
  }

  // 5) SEAM 2.5 Dual Emit with SMEM-transposed coalesced uint4 (16B) writes!
  if (pair_bias_out != nullptr && H_s > 0u && z_proj_w != nullptr) {
    mf_norm_bm64_bf16<C_Z>(
        reinterpret_cast<const uint4*>(smem_raw + Layout::kOffZ),
        reinterpret_cast<uint4*>(smem_raw + Layout::kOffX),
        sLive,
        reinterpret_cast<float*>(smem_raw + Layout::kOffMean),
        reinterpret_cast<float*>(smem_raw + Layout::kOffRstd),
        norm_z_kind, norm_z_scale, norm_z_offset,
        apb_ln_z_s, apb_ln_z_b, eps_z, warp, lane);
    __syncthreads();

    // Dead sZ (16 KiB) holds transposed sBiasT[32][72] bf16 (4,608 B, 16B-aligned row stride).
    bf* sBiasT = reinterpret_cast<bf*>(smem_raw + Layout::kOffZ);
    const bool vec_pb = (t0 + static_cast<uint32_t>(BM) <= T) &&
                        ((L2 & 7ULL) == 0ULL) &&
                        ((reinterpret_cast<uintptr_t>(pair_bias_out) & 15ULL) == 0ULL);
    const uint32_t hs_pad = (H_s + 15u) & ~15u;

    auto issue_zpw = [&](uint32_t hb, uint32_t k0, int slot) {
      const int nr = tid >> 3;
      const int cc = tid & 7;
      const uint32_t gh = hb + static_cast<uint32_t>(nr);
      const bool ok = (gh < H_s);
      const uint32_t dst = sbase + Layout::kOffW + static_cast<uint32_t>(slot * kWSlotBytes) +
                           static_cast<uint32_t>(mf_swz<kW1Ck>(nr, cc) * 16);
      mf_cp_async16(dst,
                    reinterpret_cast<const uint4*>(z_proj_w + static_cast<uint64_t>(ok ? gh : 0u) * C_Z + k0) + cc,
                    ok ? 16u : 0u);
      mf_cp_async_commit();
    };

    for (uint32_t hb = 0u; hb < hs_pad; hb += 32u) {
      float acc_pb[2][4] = {};
      issue_zpw(hb, 0u, 0);
      mf_cp_async_wait<0>();
      __syncthreads();
      issue_zpw(hb, 64u, 1);
      mma_k64_slice(acc_pb, 0, 0);
      mf_cp_async_wait<0>();
      __syncthreads();
      mma_k64_slice(acc_pb, 1, 1);

      // Transpose [64 tokens, 32 heads] -> sBiasT[32 heads, 64 tokens] (padded stride 72).
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int h_loc = wn * 16 + sub * 8 + 2 * t;
        sBiasT[(h_loc + 0) * kBiasStride + r_lo] = __float2bfloat16_rn(lv_lo ? acc_pb[sub][0] : 0.0f);
        sBiasT[(h_loc + 1) * kBiasStride + r_lo] = __float2bfloat16_rn(lv_lo ? acc_pb[sub][1] : 0.0f);
        sBiasT[(h_loc + 0) * kBiasStride + r_hi] = __float2bfloat16_rn(lv_hi ? acc_pb[sub][2] : 0.0f);
        sBiasT[(h_loc + 1) * kBiasStride + r_hi] = __float2bfloat16_rn(lv_hi ? acc_pb[sub][3] : 0.0f);
      }
      __syncthreads();

      if (vec_pb) {
        // 8 threads/head x 32 heads = 256 threads: ONE coalesced 16B store per thread!
        const int h_loc = tid >> 3;
        const int c8 = tid & 7;
        const uint32_t gh = hb + static_cast<uint32_t>(h_loc);
        if (gh < H_s) {
          reinterpret_cast<uint4*>(pair_bias_out + static_cast<uint64_t>(gh) * L2 + t0)[c8] =
              *reinterpret_cast<const uint4*>(&sBiasT[h_loc * kBiasStride + c8 * 8]);
        }
      } else {
        // Coalesced BF16 fallback for odd L or partial tail CTA.
        for (int h_loc = warp; h_loc < 32; h_loc += 8) {
          const uint32_t gh = hb + static_cast<uint32_t>(h_loc);
          if (gh < H_s) {
            bf* dst = pair_bias_out + static_cast<uint64_t>(gh) * L2 + t0;
            if (t0 + static_cast<uint32_t>(lane) < T) {
              dst[lane] = sBiasT[h_loc * kBiasStride + lane];
            }
            if (t0 + 32u + static_cast<uint32_t>(lane) < T) {
              dst[32 + lane] = sBiasT[h_loc * kBiasStride + 32 + lane];
            }
          }
        }
      }
      if (hb + 32u < hs_pad) __syncthreads();
    }
  }
#else
  (void)z_in; (void)pt_ln_s; (void)pt_ln_b; (void)w_a; (void)w_b; (void)w_out;
  (void)apb_ln_z_s; (void)apb_ln_z_b; (void)z_proj_w;
  (void)seq_mask_u8; (void)pair_mask_2d; (void)z_out; (void)pair_bias_out;
  (void)pt_ln_stats_out; (void)L; (void)H; (void)H_s;
  (void)norm_pt_kind; (void)norm_pt_scale; (void)norm_pt_offset;
  (void)norm_z_kind; (void)norm_z_scale; (void)norm_z_offset;
  (void)add_res; (void)eps_pt; (void)eps_z; (void)fdL;
#endif
}

// ============================================================================
// WIDE PAIRTRANS BM=32 2-STAGE K-TILED (C_Z in {320, 384, 448, 512}, BH=64, BK=32)
//   W8-B 0 B spill fix:
//     - Single u32 sbase + compile-time SMEM byte offsets (eliminates 9 live 64-bit pointers!)
//     - Explicit #pragma unroll on GEMM2 nb loop (eliminates dynamic acc_y indexing!)
//     - Explicit #pragma unroll 1 on h0 & kb loops (prevents register-blowing hoisting!)
//     - Exact WidePairTransBm32SmemBytes<C_Z>::kTotal (<= 28,960 B, 0 B spills at 2 CTAs/SM!)
//   Preserves BOTH SwiGLU (Boltz/Protenix/OpenDDE/ESMFold2) and ReLU (RFD4) exactness.
// ============================================================================
template <int C_Z, bool IS_SWIGLU>
__device__ __forceinline__ void pf_pair_trans_wide_bm32_k32_body(
    uint64_t t0,
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const bf* __restrict__ w_a,
    const bf* __restrict__ w_b,
    const float* __restrict__ b_1,
    const bf* __restrict__ w_out,
    const float* __restrict__ b_2,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ z_out,
    float* __restrict__ ln_stats_out,
    uint64_t num_tokens, uint32_t L, uint32_t H,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    uint8_t add_res, uint8_t preserve_invalid, float eps, FastDiv fdL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(C_Z >= 320 && C_Z <= 512 && (C_Z % 64) == 0, "C_Z must be 320..512 step 64");
  constexpr int BM = kWidePtBm32;        // 32
  constexpr int BH = 64;
  constexpr int kKW = 32;
  constexpr int kCk = C_Z / 8;           // 40, 48, 56, 64
  constexpr int kHCk = BH / 8;           // 8
  constexpr int kWkCk = kKW / 8;         // 4
  constexpr int kXSlotBytes = BM * kWkCk * 16;   // 2,048 B
  constexpr int kWSlotBytes = 64 * kWkCk * 16;   // 4,096 B
  constexpr int kNBlk = C_Z / 64;        // 5, 6, 7, 8
  constexpr int kNK32Z = C_Z / kKW;      // 10, 12, 14, 16

  // Compile-time SMEM byte offsets anchored at ONE u32 sbase (zero extra pointer regs!).
  constexpr uint32_t kOffX = 0u;
  constexpr uint32_t kOffW = kOffX + static_cast<uint32_t>(2 * kXSlotBytes);    // 4,096
  constexpr uint32_t kOffH = kOffW + static_cast<uint32_t>(2 * kWSlotBytes);    // 12,288
  constexpr uint32_t kOffTmpA = kOffH + static_cast<uint32_t>(BM * BH * 2);     // 16,384
  constexpr uint32_t kOffG = kOffTmpA + static_cast<uint32_t>(BM * BH * 4);     // 24,576
  constexpr uint32_t kOffB = kOffG + static_cast<uint32_t>(C_Z * 4);
  constexpr uint32_t kOffMean = kOffB + static_cast<uint32_t>(C_Z * 4);
  constexpr uint32_t kOffRstd = kOffMean + static_cast<uint32_t>(BM * 4);
  constexpr uint32_t kOffLive = kOffRstd + static_cast<uint32_t>(BM * 4);
  static_assert(static_cast<int>(kOffLive + BM) == WidePairTransBm32SmemBytes<C_Z>::kTotal,
                "BM=32 SMEM offset mismatch");

  extern __shared__ __align__(128) uint8_t smem_raw[];
  const uint32_t sbase = mf_smem_u32(smem_raw);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..7 -> 2x4 warps
  const int lane = tid & 31;
  const int wm = warp >> 2;    // 0..1 (16 rows each)
  const int wn = warp & 3;     // 0..3 (16 cols each)

  if (t0 >= num_tokens) return;

  // Prologue scope: keeps ln_s, ln_b, seq_mask_u8, pair_mask_2d, ln_stats_out, fdL, eps
  // strictly DEAD before the h0 MMA loop so ptxas stays comfortably <= 128 regs (0 B spills!).
  {
    float* sG = reinterpret_cast<float*>(smem_raw + kOffG);
    float* sB = reinterpret_cast<float*>(smem_raw + kOffB);
    float* sMean = reinterpret_cast<float*>(smem_raw + kOffMean);
    float* sRstd = reinterpret_cast<float*>(smem_raw + kOffRstd);
    uint8_t* sLive = smem_raw + kOffLive;

    for (int c = tid; c < C_Z; c += 256) {
      sG[c] = (has_scale && ln_s) ? __ldg(ln_s + c) : 1.0f;
      sB[c] = (has_offset && ln_b && norm_kind == AFM_PF_NORM_LN) ? __ldg(ln_b + c) : 0.0f;
    }
    if (tid < BM) {
      const uint64_t tok = t0 + static_cast<uint64_t>(tid);
      uint8_t lv = (tok < num_tokens) ? 1u : 0u;
      if (lv && (seq_mask_u8 || pair_mask_2d) && L > 0u) {
        uint32_t jj = 0u;
        const uint32_t ii = fdL.div_u(static_cast<uint32_t>(tok), jj);
        if (seq_mask_u8 && (__ldg(seq_mask_u8 + ii) == 0u || __ldg(seq_mask_u8 + jj) == 0u)) {
          lv = 0u;
        }
        if (lv && pair_mask_2d && __ldg(pair_mask_2d + tok) == 0u) {
          lv = 0u;
        }
      }
      sLive[tid] = lv;
    }
    __syncthreads();

    // 1) Precompute per-row FP32 LN/RMSNorm stats directly from z_in (warms L1 cache; kCk <= 64).
    constexpr float kInvC = 1.0f / static_cast<float>(C_Z);
    for (int r = warp; r < BM; r += 8) {
      const bool lv = (sLive[r] != 0u);
      if (!lv || norm_kind == AFM_PF_NORM_IDENTITY) {
        if (lane == 0) {
          sMean[r] = 0.0f;
          sRstd[r] = lv ? 1.0f : 0.0f;
        }
        continue;
      }
      const uint64_t tok = t0 + static_cast<uint64_t>(r);
      const uint4* zr4 = reinterpret_cast<const uint4*>(z_in + tok * C_Z);
      const uint4 v0 = zr4[lane];
      const bool has_v1 = (lane + 32 < kCk);
      const uint4 v1 = has_v1 ? zr4[lane + 32] : make_uint4(0u, 0u, 0u, 0u);
      float sum = 0.0f, sum_sq = 0.0f;
      {
        const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float a = mf_bf16_lo(w0[p]);
          const float b = mf_bf16_hi(w0[p]);
          sum += a + b;
          sum_sq = fmaf(a, a, fmaf(b, b, sum_sq));
        }
        if (has_v1) {
          const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float a = mf_bf16_lo(w1[p]);
            const float b = mf_bf16_hi(w1[p]);
            sum += a + b;
            sum_sq = fmaf(a, a, fmaf(b, b, sum_sq));
          }
        }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
      }
      const float mu = (norm_kind == AFM_PF_NORM_LN) ? (sum * kInvC) : 0.0f;
      float var = 0.0f;
      if (norm_kind == AFM_PF_NORM_LN) {
        const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float d0 = mf_bf16_lo(w0[p]) - mu;
          const float d1 = mf_bf16_hi(w0[p]) - mu;
          var = fmaf(d0, d0, fmaf(d1, d1, var));
        }
        if (has_v1) {
          const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float d0 = mf_bf16_lo(w1[p]) - mu;
            const float d1 = mf_bf16_hi(w1[p]) - mu;
            var = fmaf(d0, d0, fmaf(d1, d1, var));
          }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
        var *= kInvC;
      } else {
        var = sum_sq * kInvC;
      }
      if (lane == 0) {
        sMean[r] = mu;
        sRstd[r] = rsqrtf(var + eps);
      }
    }
    __syncthreads();
    if (ln_stats_out != nullptr && tid < BM) {
      const uint64_t tok = t0 + static_cast<uint64_t>(tid);
      if (tok < num_tokens) {
        *reinterpret_cast<float2*>(ln_stats_out + tok * 2ULL) =
            (sLive[tid] != 0u) ? make_float2(sMean[tid], sRstd[tid])
                               : make_float2(0.0f, rsqrtf(eps));
      }
    }
  }

  auto issue_xw_k32 = [&](const bf* W, int n0, int k0, int slot) {
    if (tid < 128) {
      const int r = tid >> 2;
      const int cc = tid & 3;
      const bool lv = (smem_raw[kOffLive + r] != 0u);
      const uint64_t tok = lv ? (t0 + static_cast<uint64_t>(r)) : 0ULL;
      const uint32_t dst_x = sbase + kOffX + static_cast<uint32_t>(slot * kXSlotBytes) +
                             static_cast<uint32_t>(mf_swz<kWkCk>(r, cc) * 16);
      mf_cp_async16(dst_x,
                    reinterpret_cast<const uint4*>(z_in + tok * C_Z + k0) + cc,
                    lv ? 16u : 0u);
    }
    const int nr = tid >> 2;
    const int cc = tid & 3;
    const uint32_t dst_w = sbase + kOffW + static_cast<uint32_t>(slot * kWSlotBytes) +
                           static_cast<uint32_t>(mf_swz<kWkCk>(nr, cc) * 16);
    mf_cp_async16_nb(dst_w,
                     reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0 + nr) * C_Z + k0) + cc);
    mf_cp_async_commit();
  };

  auto issue_w64x32 = [&](const bf* W, int n0, int k0, int k_stride, int slot) {
    const int nr = tid >> 2;
    const int cc = tid & 3;
    const uint32_t dst_w = sbase + kOffW + static_cast<uint32_t>(slot * kWSlotBytes) +
                           static_cast<uint32_t>(mf_swz<kWkCk>(nr, cc) * 16);
    mf_cp_async16_nb(dst_w,
                     reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0 + nr) * k_stride + k0) + cc);
    mf_cp_async_commit();
  };

  auto norm_sx_slot = [&](int slot, int k0) {
    if (norm_kind == AFM_PF_NORM_IDENTITY) return;
    if (tid < 128) {
      const int r = tid >> 2;
      const int cc = tid & 3;
      if (smem_raw[kOffLive + r] != 0u) {
        auto lds_f32 = [](uint32_t addr) -> float {
          float val;
          asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(val) : "r"(addr));
          return val;
        };
        const uint32_t r_off = static_cast<uint32_t>(r * 4);
        const float mu = lds_f32(sbase + kOffMean + r_off);
        const float rs = lds_f32(sbase + kOffRstd + r_off);
        const uint32_t sx_addr = sbase + kOffX + static_cast<uint32_t>(slot * kXSlotBytes) +
                                 static_cast<uint32_t>(mf_swz<kWkCk>(r, cc) * 16);
        const uint32_t c_byte = static_cast<uint32_t>((k0 + cc * 8) * 4);
        const uint32_t g_base = sbase + kOffG + c_byte;
        const uint32_t b_base = sbase + kOffB + c_byte;
        uint4 v;
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(sx_addr));
        auto norm_pair = [&](uint32_t raw, uint32_t off_b) -> uint32_t {
          const float y0 = fmaf((mf_bf16_lo(raw) - mu) * rs, lds_f32(g_base + off_b),
                                lds_f32(b_base + off_b));
          const float y1 = fmaf((mf_bf16_hi(raw) - mu) * rs, lds_f32(g_base + off_b + 4u),
                                lds_f32(b_base + off_b + 4u));
          return mf_pack_bf16x2(y0, y1);
        };
        v.x = norm_pair(v.x, 0u);
        v.y = norm_pair(v.y, 8u);
        v.z = norm_pair(v.z, 16u);
        v.w = norm_pair(v.w, 24u);
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
                     :
                     : "r"(sx_addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                     : "memory");
      }
    }
    __syncthreads();
  };

  float acc_y[kNBlk][2][4];
  #pragma unroll
  for (int nb = 0; nb < kNBlk; ++nb) {
    acc_y[nb][0][0] = acc_y[nb][0][1] = acc_y[nb][0][2] = acc_y[nb][0][3] = 0.0f;
    acc_y[nb][1][0] = acc_y[nb][1][1] = acc_y[nb][1][2] = acc_y[nb][1][3] = 0.0f;
  }

  // 2) Hidden-slice streaming SwiGLU/ReLU loop (BH=64, 2-stage BK=32 K-tiled X/W).
  #pragma unroll 1
  for (uint32_t h0 = 0u; h0 < H; h0 += BH) {
    // Scope w_a and w_b accumulator/fragment live ranges independently so ptxas stays <= 128 regs
    // with 0 B spills across all C_Z in {320, 384, 448, 512} (including <384, true>).
    {
      float acc_a[2][4] = {};
      issue_xw_k32(w_a, static_cast<int>(h0), 0, 0);
      #pragma unroll 1
      for (int kb = 0; kb < kNK32Z; ++kb) {
        mf_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb + 1 < kNK32Z) {
          issue_xw_k32(w_a, static_cast<int>(h0), (kb + 1) * kKW, st ^ 1);
        }
        norm_sx_slot(st, kb * kKW);
        const uint32_t sx_b = sbase + kOffX + static_cast<uint32_t>(st * kXSlotBytes);
        const uint32_t sw_b = sbase + kOffW + static_cast<uint32_t>(st * kWSlotBytes);
        const int lm_r = lane & 15;
        const int lm_c = lane >> 4;
        const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
        const int lm_bk = (lane >> 3) & 1;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf_f[4];
          mf_ldsm_x4(af, sx_b + static_cast<uint32_t>(mf_swz<kWkCk>(wm * 16 + lm_r, kk * 2 + lm_c) * 16));
          mf_ldsm_x4(bf_f, sw_b + static_cast<uint32_t>(mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk) * 16));
          mf_mma16816_bf16_f32(acc_a[0], af, bf_f[0], bf_f[1]);
          mf_mma16816_bf16_f32(acc_a[1], af, bf_f[2], bf_f[3]);
        }
      }

      const int r_lo = wm * 16 + (lane >> 2);
      const int r_hi = r_lo + 8;
      const int t = lane & 3;
      if constexpr (IS_SWIGLU) {
        float* sTmpA = reinterpret_cast<float*>(smem_raw + kOffTmpA);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int hcol = wn * 16 + sub * 8 + 2 * t;
          sTmpA[r_lo * BH + hcol + 0] = acc_a[sub][0];
          sTmpA[r_lo * BH + hcol + 1] = acc_a[sub][1];
          sTmpA[r_hi * BH + hcol + 0] = acc_a[sub][2];
          sTmpA[r_hi * BH + hcol + 1] = acc_a[sub][3];
        }
      } else {
        uint4* sH = reinterpret_cast<uint4*>(smem_raw + kOffH);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int hcol = wn * 16 + sub * 8 + 2 * t;
          const int h8 = hcol >> 3;
          const int woff = (hcol >> 1) & 3;
          const float2 bv1 = b_1 ? __ldg(reinterpret_cast<const float2*>(b_1 + h0 + hcol)) : make_float2(0.f, 0.f);
          reinterpret_cast<uint32_t*>(&sH[mf_swz<kHCk>(r_lo, h8)])[woff] =
              mf_pack_bf16x2(fmaxf(acc_a[sub][0] + bv1.x, 0.0f), fmaxf(acc_a[sub][1] + bv1.y, 0.0f));
          reinterpret_cast<uint32_t*>(&sH[mf_swz<kHCk>(r_hi, h8)])[woff] =
              mf_pack_bf16x2(fmaxf(acc_a[sub][2] + bv1.x, 0.0f), fmaxf(acc_a[sub][3] + bv1.y, 0.0f));
        }
      }
    }

    if constexpr (IS_SWIGLU) {
      __syncthreads();
      float acc_b[2][4] = {};
      issue_xw_k32(w_b, static_cast<int>(h0), 0, 0);
      #pragma unroll 1
      for (int kb = 0; kb < kNK32Z; ++kb) {
        mf_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb + 1 < kNK32Z) {
          issue_xw_k32(w_b, static_cast<int>(h0), (kb + 1) * kKW, st ^ 1);
        }
        norm_sx_slot(st, kb * kKW);
        const uint32_t sx_b = sbase + kOffX + static_cast<uint32_t>(st * kXSlotBytes);
        const uint32_t sw_b = sbase + kOffW + static_cast<uint32_t>(st * kWSlotBytes);
        const int lm_r = lane & 15;
        const int lm_c = lane >> 4;
        const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
        const int lm_bk = (lane >> 3) & 1;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf_f[4];
          mf_ldsm_x4(af, sx_b + static_cast<uint32_t>(mf_swz<kWkCk>(wm * 16 + lm_r, kk * 2 + lm_c) * 16));
          mf_ldsm_x4(bf_f, sw_b + static_cast<uint32_t>(mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk) * 16));
          mf_mma16816_bf16_f32(acc_b[0], af, bf_f[0], bf_f[1]);
          mf_mma16816_bf16_f32(acc_b[1], af, bf_f[2], bf_f[3]);
        }
      }

      const int r_lo = wm * 16 + (lane >> 2);
      const int r_hi = r_lo + 8;
      const int t = lane & 3;
      const float* sTmpA = reinterpret_cast<const float*>(smem_raw + kOffTmpA);
      uint4* sH = reinterpret_cast<uint4*>(smem_raw + kOffH);
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int hcol = wn * 16 + sub * 8 + 2 * t;
        const int h8 = hcol >> 3;
        const int woff = (hcol >> 1) & 3;
        const float a0 = sTmpA[r_lo * BH + hcol + 0];
        const float a1 = sTmpA[r_lo * BH + hcol + 1];
        const float a2 = sTmpA[r_hi * BH + hcol + 0];
        const float a3 = sTmpA[r_hi * BH + hcol + 1];
        reinterpret_cast<uint32_t*>(&sH[mf_swz<kHCk>(r_lo, h8)])[woff] =
            mf_pack_bf16x2(mf_silu_f32(a0) * acc_b[sub][0], mf_silu_f32(a1) * acc_b[sub][1]);
        reinterpret_cast<uint32_t*>(&sH[mf_swz<kHCk>(r_hi, h8)])[woff] =
            mf_pack_bf16x2(mf_silu_f32(a2) * acc_b[sub][2], mf_silu_f32(a3) * acc_b[sub][3]);
      }
    }
    __syncthreads();

    // GEMM2: explicit #pragma unroll so acc_y[nb] stays strictly in GPRs (0 B local frame!).
    #pragma unroll
    for (int nb = 0; nb < kNBlk; ++nb) {
      const int n0 = nb * 64;
      issue_w64x32(w_out, n0, static_cast<int>(h0), static_cast<int>(H), 0);
      #pragma unroll 1
      for (int kb = 0; kb < 2; ++kb) {
        mf_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb == 0) {
          issue_w64x32(w_out, n0, static_cast<int>(h0) + kKW, static_cast<int>(H), 1);
        }
        const uint32_t sh_b = sbase + kOffH;
        const uint32_t sw_b = sbase + kOffW + static_cast<uint32_t>(st * kWSlotBytes);
        const int lm_r = lane & 15;
        const int lm_c = lane >> 4;
        const int lm_bn = ((lane >> 4) * 8) + (lane & 7);
        const int lm_bk = (lane >> 3) & 1;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf_f[4];
          mf_ldsm_x4(af, sh_b + static_cast<uint32_t>(mf_swz<kHCk>(wm * 16 + lm_r, kb * 4 + kk * 2 + lm_c) * 16));
          mf_ldsm_x4(bf_f, sw_b + static_cast<uint32_t>(mf_swz<kWkCk>(wn * 16 + lm_bn, kk * 2 + lm_bk) * 16));
          mf_mma16816_bf16_f32(acc_y[nb][0], af, bf_f[0], bf_f[1]);
          mf_mma16816_bf16_f32(acc_y[nb][1], af, bf_f[2], bf_f[3]);
        }
      }
      __syncthreads();
    }
  }

  // 3) Residual epilogue (+ optional b_2 for ReLU), alias-safe when z_out == z_in.
  const int r_lo = wm * 16 + (lane >> 2);
  const int r_hi = r_lo + 8;
  const int t = lane & 3;
  const bool lv_lo = (smem_raw[kOffLive + r_lo] != 0u);
  const bool lv_hi = (smem_raw[kOffLive + r_hi] != 0u);
  const uint64_t tok_lo = t0 + static_cast<uint64_t>(r_lo);
  const uint64_t tok_hi = t0 + static_cast<uint64_t>(r_hi);
  #pragma unroll
  for (int nb = 0; nb < kNBlk; ++nb) {
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int col = nb * 64 + wn * 16 + sub * 8 + 2 * t;
      float2 bv2 = make_float2(0.f, 0.f);
      if constexpr (!IS_SWIGLU) {
        if (b_2) bv2 = __ldg(reinterpret_cast<const float2*>(b_2 + col));
      }
      if (tok_lo < num_tokens) {
        uint32_t out_u = 0u;
        if (lv_lo) {
          const uint32_t dy = mf_pack_bf16x2(acc_y[nb][sub][0] + bv2.x, acc_y[nb][sub][1] + bv2.y);
          if (add_res) {
            const uint32_t res_u = *reinterpret_cast<const uint32_t*>(z_in + tok_lo * C_Z + col);
            out_u = mf_add_bf16x2_rn(res_u, dy);
          } else {
            out_u = dy;
          }
        } else if (preserve_invalid != 0u && add_res != 0u) {
          out_u = *reinterpret_cast<const uint32_t*>(z_in + tok_lo * C_Z + col);
        }
        *reinterpret_cast<uint32_t*>(z_out + tok_lo * C_Z + col) = out_u;
      }
      if (tok_hi < num_tokens) {
        uint32_t out_u = 0u;
        if (lv_hi) {
          const uint32_t dy = mf_pack_bf16x2(acc_y[nb][sub][2] + bv2.x, acc_y[nb][sub][3] + bv2.y);
          if (add_res) {
            const uint32_t res_u = *reinterpret_cast<const uint32_t*>(z_in + tok_hi * C_Z + col);
            out_u = mf_add_bf16x2_rn(res_u, dy);
          } else {
            out_u = dy;
          }
        } else if (preserve_invalid != 0u && add_res != 0u) {
          out_u = *reinterpret_cast<const uint32_t*>(z_in + tok_hi * C_Z + col);
        }
        *reinterpret_cast<uint32_t*>(z_out + tok_hi * C_Z + col) = out_u;
      }
    }
  }
#else
  (void)t0; (void)z_in; (void)ln_s; (void)ln_b; (void)w_a; (void)w_b; (void)b_1;
  (void)w_out; (void)b_2; (void)seq_mask_u8; (void)pair_mask_2d;
  (void)z_out; (void)ln_stats_out; (void)num_tokens; (void)L; (void)H;
  (void)norm_kind; (void)has_scale; (void)has_offset; (void)add_res; (void)preserve_invalid;
  (void)eps; (void)fdL;
#endif
}

template <int C_Z, bool IS_SWIGLU>
__global__ void __launch_bounds__(256, 2)
pf_pair_trans_wide_bm32_k32_sm120a_kernel(
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const bf* __restrict__ w_a,
    const bf* __restrict__ w_b,
    const float* __restrict__ b_1,
    const bf* __restrict__ w_out,
    const float* __restrict__ b_2,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ z_out,
    float* __restrict__ ln_stats_out,
    uint64_t num_tokens, uint32_t L, uint32_t H,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    uint8_t add_res, uint8_t preserve_invalid, float eps, FastDiv fdL) {
  pf_pair_trans_wide_bm32_k32_body<C_Z, IS_SWIGLU>(
      static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kWidePtBm32),
      z_in, ln_s, ln_b, w_a, w_b, b_1, w_out, b_2,
      seq_mask_u8, pair_mask_2d, z_out, ln_stats_out,
      num_tokens, L, H, norm_kind, has_scale, has_offset, add_res, preserve_invalid, eps, fdL);
}

// Direct zero-empty-CTA BM=32 K-tiled wide PairTrans launcher (optional v2 header helper).
inline int32_t launch_pair_trans_wide_bm32_sm120a(
    int32_t c_z,
    const PairTransWideParams& p,
    void* stream_v) noexcept {
  if (c_z < 320 || c_z > 512 || (c_z & 63) != 0) return AFM_PF_ERR_INVALID_ARG;
  if (p.num_tokens == 0ULL) return AFM_PF_OK;
  if (p.H == 0u || (p.H & 63u) != 0u || p.is_swiglu > 1u || p.add_res > 1u ||
      p.preserve_invalid > 1u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.norm_kind > AFM_PF_NORM_IDENTITY || p.norm_has_scale > 1u || p.norm_has_offset > 1u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.norm_kind == AFM_PF_NORM_RMS && p.norm_has_offset != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (p.norm_kind == AFM_PF_NORM_IDENTITY && (p.norm_has_scale != 0u || p.norm_has_offset != 0u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(p.eps > 0.0f)) return AFM_PF_ERR_INVALID_ARG;
  if ((p.seq_mask_u8 || p.pair_mask_2d) &&
      (p.L == 0u || p.L > AFM_PF_MAX_L || p.num_tokens > static_cast<uint64_t>(p.L) * p.L)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.z_in || !p.z_out || !p.w_a || !p.w_out) return AFM_PF_ERR_INVALID_ARG;
  if (p.is_swiglu && !p.w_b) return AFM_PF_ERR_INVALID_ARG;
  auto aligned_ok = [](const void* ptr, uintptr_t a) noexcept {
    return ptr == nullptr || ((reinterpret_cast<uintptr_t>(ptr) & (a - 1u)) == 0u);
  };
  if (!aligned_ok(p.z_in, 16u) || !aligned_ok(p.z_out, 16u) ||
      !aligned_ok(p.w_a, 16u) || !aligned_ok(p.w_b, 16u) ||
      !aligned_ok(p.w_out, 16u) || !aligned_ok(p.b_1, 8u) || !aligned_ok(p.b_2, 8u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t blocks_u64 = (p.num_tokens + static_cast<uint64_t>(kWidePtBm32) - 1ULL) /
                              static_cast<uint64_t>(kWidePtBm32);
  if (blocks_u64 > 0x7fffffffULL) return AFM_PF_ERR_INVALID_ARG;
  const unsigned grid = static_cast<unsigned>(blocks_u64);
  const FastDiv fdL = FastDiv::make(p.L > 0u ? p.L : 1u);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
#define AFM_DISPATCH_WIDE_PT_BM32(CZ_VAL)                                                       \
  do {                                                                                          \
    constexpr size_t kSmem = static_cast<size_t>(WidePairTransBm32SmemBytes<CZ_VAL>::kTotal);   \
    if (p.is_swiglu) {                                                                          \
      pf_pair_trans_wide_bm32_k32_sm120a_kernel<CZ_VAL, true><<<grid, 256, kSmem, stream>>>(    \
          static_cast<const bf*>(p.z_in), p.ln_s, p.ln_b,                                       \
          static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b), p.b_1,                  \
          static_cast<const bf*>(p.w_out), p.b_2,                                               \
          p.seq_mask_u8, p.pair_mask_2d, static_cast<bf*>(p.z_out), p.ln_stats_out,             \
          p.num_tokens, p.L, p.H, p.norm_kind, p.norm_has_scale, p.norm_has_offset,             \
          p.add_res, p.preserve_invalid, p.eps, fdL);                                         \
    } else {                                                                                    \
      pf_pair_trans_wide_bm32_k32_sm120a_kernel<CZ_VAL, false><<<grid, 256, kSmem, stream>>>(   \
          static_cast<const bf*>(p.z_in), p.ln_s, p.ln_b,                                       \
          static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b), p.b_1,                  \
          static_cast<const bf*>(p.w_out), p.b_2,                                               \
          p.seq_mask_u8, p.pair_mask_2d, static_cast<bf*>(p.z_out), p.ln_stats_out,             \
          p.num_tokens, p.L, p.H, p.norm_kind, p.norm_has_scale, p.norm_has_offset,             \
          p.add_res, p.preserve_invalid, p.eps, fdL);                                         \
    }                                                                                           \
  } while (0)
  switch (c_z) {
    case 320: AFM_DISPATCH_WIDE_PT_BM32(320); break;
    case 384: AFM_DISPATCH_WIDE_PT_BM32(384); break;
    case 448: AFM_DISPATCH_WIDE_PT_BM32(448); break;
    case 512: AFM_DISPATCH_WIDE_PT_BM32(512); break;
    default: return AFM_PF_ERR_INVALID_ARG;
  }
#undef AFM_DISPATCH_WIDE_PT_BM32
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

// ============================================================================
// WIDE PAIRTRANS SwiGLU / ReLU (C_Z == 256 keeps BM=16/BH=64; C_Z >= 320 routes
// to the 2-stage BM=32 K-tiled body above with zero edits to callers!).
//   Pinned strictly to __launch_bounds__(256, 2): 8 warps x 2 blocks/SM,
//   <= 128 regs/thread, <= 47,360 B SMEM (<= 49,152 B cliff on sm_120a!), 0 B spills.
//   Fixes the 160-reg occupancy drop (-11..13% on ESMFold2 & Protenix-2).
// ============================================================================
template <int C_Z, bool IS_SWIGLU>
__global__ void __launch_bounds__(256, 2)
pf_pair_trans_wide_sm120a_kernel(
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const bf* __restrict__ w_a,
    const bf* __restrict__ w_b,
    const float* __restrict__ b_1,
    const bf* __restrict__ w_out,
    const float* __restrict__ b_2,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ z_out,
    float* __restrict__ ln_stats_out,
    uint64_t num_tokens, uint32_t L, uint32_t H,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    uint8_t add_res, uint8_t preserve_invalid, float eps, FastDiv fdL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  static_assert(C_Z >= 256 && C_Z <= 512 && (C_Z % 64) == 0, "C_Z must be 256..512 step 64");
  if constexpr (C_Z >= 320) {
    // Existing caller launches grid = ceil(num_tokens / 16): pair adjacent CTAs into BM=32 tiles
    // covering [0, num_tokens) exactly once while escaping slow BM=16!
    if ((blockIdx.x & 1u) != 0u) return;
    pf_pair_trans_wide_bm32_k32_body<C_Z, IS_SWIGLU>(
        static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kWidePtBm),
        z_in, ln_s, ln_b, w_a, w_b, b_1, w_out, b_2,
        seq_mask_u8, pair_mask_2d, z_out, ln_stats_out,
        num_tokens, L, H, norm_kind, has_scale, has_offset, add_res, preserve_invalid, eps, fdL);
    return;
  } else {
  constexpr int BM = kWidePtBm;          // 16
  constexpr int BH = 64;
  constexpr int kCk = C_Z / 8;           // 32, 40, 48, 56, 64 (always multiple of 8!)
  constexpr int kHCk = BH / 8;           // 8
  constexpr int kNBlk = C_Z / 64;        // 4, 5, 6, 7, 8
  constexpr int kKW = 32;
  constexpr int kWkCk = kKW / 8;         // 4
  constexpr int kWSlotU4 = 64 * kWkCk;   // 256 uint4 = 4 KiB
  constexpr int kNK32Z = C_Z / kKW;      // 8, 10, 12, 14, 16

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sZ = reinterpret_cast<uint4*>(smem_raw);            // [16, C_Z] bf16
  uint4* sX = sZ + BM * kCk;                                 // [16, C_Z] bf16
  uint4* sH = sX + BM * kCk;                                 // [16, 64] bf16 (2 KiB)
  uint4* sW = sH + BM * kHCk;                                // 2 x [64, 32] bf16 (8 KiB)
  float* sG = reinterpret_cast<float*>(sW + 2 * kWSlotU4);   // [C_Z] f32
  float* sB = sG + C_Z;                                      // [C_Z] f32
  float* sMean = sB + C_Z;                                   // [16] f32 (64 B)
  float* sRstd = sMean + BM;                                 // [16] f32 (64 B)
  uint8_t* sLive = reinterpret_cast<uint8_t*>(sRstd + BM);   // [16] u8

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..7 (each warp owns 16 x 8 cols of 64-col block!)
  const int lane = tid & 31;
  const int gid = lane >> 2;   // 0..7
  const int t = lane & 3;      // 0..3
  const int lm_r = lane & 15;
  const int lm_c = lane >> 4;
  const int lm_bn = warp * 8 + (lane & 7);
  const int lm_bk = (lane >> 3) & 1;

  const uint64_t t0 = static_cast<uint64_t>(blockIdx.x) * BM;
  if (t0 >= num_tokens) return;

  // Stage gamma/beta once into SMEM (NEVER float2 regs!).
  for (int c = tid; c < C_Z; c += 256) {
    sG[c] = (has_scale && ln_s) ? __ldg(ln_s + c) : 1.0f;
    sB[c] = (has_offset && ln_b && norm_kind == AFM_PF_NORM_LN) ? __ldg(ln_b + c) : 0.0f;
  }

  if (tid < BM) {
    const uint64_t tok = t0 + static_cast<uint64_t>(tid);
    uint8_t lv = (tok < num_tokens) ? 1u : 0u;
    if (lv && (seq_mask_u8 || pair_mask_2d) && L > 0u) {
      uint32_t jj = 0u;
      const uint32_t ii = fdL.div_u(static_cast<uint32_t>(tok), jj);
      if (seq_mask_u8 && (__ldg(seq_mask_u8 + ii) == 0u || __ldg(seq_mask_u8 + jj) == 0u)) {
        lv = 0u;
      }
      if (lv && pair_mask_2d && __ldg(pair_mask_2d + tok) == 0u) {
        lv = 0u;
      }
    }
    sLive[tid] = lv;
  }
  __syncthreads();

  // 1) Async-load z_in[16, C_Z] -> sZ (kept resident for residual add; alias-safe!).
  for (int idx = tid; idx < BM * kCk; idx += 256) {
    const int r = idx / kCk;
    const int c8 = idx % kCk;
    const uint64_t tok = t0 + static_cast<uint64_t>(r);
    const bool in_bounds = (tok < num_tokens);
    const bool load_z = (sLive[r] != 0u) || (preserve_invalid != 0u && add_res != 0u && in_bounds);
    const uint64_t g_tok = load_z ? tok : 0ULL;
    mf_cp_async16(mf_smem_u32(&sZ[mf_swz<kCk>(r, c8)]),
                  reinterpret_cast<const uint4*>(z_in + g_tok * C_Z) + c8,
                  load_z ? 16u : 0u);
  }
  mf_cp_async_commit();
  mf_cp_async_wait<0>();
  __syncthreads();

  // 2) Full-warp 2-pass FP32 LN/RMSNorm/Identity over sZ -> sX (8 warps x 2 rows = 16 rows).
  for (int r = warp; r < BM; r += 8) {
    const bool lv = (sLive[r] != 0u);
    if (!lv || norm_kind == AFM_PF_NORM_IDENTITY) {
      for (int c8 = lane; c8 < kCk; c8 += 32) {
        sX[mf_swz<kCk>(r, c8)] = lv ? sZ[mf_swz<kCk>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
      }
      if (lane == 0) {
        sMean[r] = 0.0f;
        sRstd[r] = lv ? 1.0f : 0.0f;
      }
      continue;
    }
    constexpr float kInvC = 1.0f / static_cast<float>(C_Z);
    float sum = 0.0f, sum_sq = 0.0f;
    for (int c8 = lane; c8 < kCk; c8 += 32) {
      const uint4 v = sZ[mf_swz<kCk>(r, c8)];
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float a = mf_bf16_lo(w[p]);
        const float b = mf_bf16_hi(w[p]);
        sum += a + b;
        sum_sq = fmaf(a, a, fmaf(b, b, sum_sq));
      }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      sum += __shfl_xor_sync(0xffffffffu, sum, o);
      sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
    }
    const float mu = (norm_kind == AFM_PF_NORM_LN) ? (sum * kInvC) : 0.0f;
    float var = 0.0f;
    if (norm_kind == AFM_PF_NORM_LN) {
      for (int c8 = lane; c8 < kCk; c8 += 32) {
        const uint4 v = sZ[mf_swz<kCk>(r, c8)];
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float d0 = mf_bf16_lo(w[p]) - mu;
          const float d1 = mf_bf16_hi(w[p]) - mu;
          var = fmaf(d0, d0, fmaf(d1, d1, var));
        }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
      var *= kInvC;
    } else {
      var = sum_sq * kInvC;
    }
    const float rs = rsqrtf(var + eps);
    if (lane == 0) {
      sMean[r] = mu;
      sRstd[r] = rs;
    }
    for (int c8 = lane; c8 < kCk; c8 += 32) {
      const uint4 v = sZ[mf_swz<kCk>(r, c8)];
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      const int c0 = c8 * 8;
      uint32_t out_w[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float y0 = fmaf((mf_bf16_lo(w[p]) - mu) * rs, sG[c0 + p * 2 + 0], sB[c0 + p * 2 + 0]);
        const float y1 = fmaf((mf_bf16_hi(w[p]) - mu) * rs, sG[c0 + p * 2 + 1], sB[c0 + p * 2 + 1]);
        out_w[p] = mf_pack_bf16x2(y0, y1);
      }
      sX[mf_swz<kCk>(r, c8)] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
  }
  __syncthreads();
  if (ln_stats_out != nullptr && tid < BM) {
    const uint64_t tok = t0 + static_cast<uint64_t>(tid);
    if (tok < num_tokens) {
      *reinterpret_cast<float2*>(ln_stats_out + tok * 2ULL) =
          (sLive[tid] != 0u) ? make_float2(sMean[tid], sRstd[tid])
                             : make_float2(0.0f, rsqrtf(eps));
    }
  }

  auto issue_w64x32 = [&](const bf* W, int n0, int k0, int k_stride, int slot) {
    uint4* dst = sW + slot * kWSlotU4;
    // 64 * 4 = 256 chunks / 256 threads = EXACTLY 1 cp.async 16B per thread!
    const int nr = tid / kWkCk;
    const int cc = tid & (kWkCk - 1);
    mf_cp_async16_nb(mf_smem_u32(&dst[mf_swz<kWkCk>(nr, cc)]),
                     reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n0 + nr) * k_stride + k0) + cc);
    mf_cp_async_commit();
  };

  float acc_y[kNBlk][4];
  #pragma unroll
  for (int nb = 0; nb < kNBlk; ++nb) {
    acc_y[nb][0] = acc_y[nb][1] = acc_y[nb][2] = acc_y[nb][3] = 0.0f;
  }

  const int r_lo = gid;
  const int r_hi = gid + 8;

  // 3) Hidden-slice streaming SwiGLU/ReLU loop (BH=64 -> ZERO H-hidden HBM traffic!).
  for (uint32_t h0 = 0u; h0 < H; h0 += BH) {
    float acc_a[4] = {0.f, 0.f, 0.f, 0.f};
    issue_w64x32(w_a, static_cast<int>(h0), 0, C_Z, 0);
    for (int kb = 0; kb < kNK32Z; ++kb) {
      mf_cp_async_wait<0>();
      __syncthreads();
      const int st = kb & 1;
      if (kb + 1 < kNK32Z) {
        issue_w64x32(w_a, static_cast<int>(h0), (kb + 1) * kKW, C_Z, st ^ 1);
      }
      const uint4* sw = sW + st * kWSlotU4;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4], bf_f[2];
        mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(lm_r, kb * 4 + kk * 2 + lm_c)]));
        mf_ldsm_x2(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(lm_bn, kk * 2 + lm_bk)]));
        mf_mma16816_bf16_f32(acc_a, af, bf_f[0], bf_f[1]);
      }
    }
    __syncthreads();

    const int hcol = warp * 8 + 2 * t;
    const int h8 = warp;
    const int woff = t;
    if constexpr (IS_SWIGLU) {
      float acc_b[4] = {0.f, 0.f, 0.f, 0.f};
      issue_w64x32(w_b, static_cast<int>(h0), 0, C_Z, 0);
      for (int kb = 0; kb < kNK32Z; ++kb) {
        mf_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb + 1 < kNK32Z) {
          issue_w64x32(w_b, static_cast<int>(h0), (kb + 1) * kKW, C_Z, st ^ 1);
        }
        const uint4* sw = sW + st * kWSlotU4;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf_f[2];
          mf_ldsm_x4(af, mf_smem_u32(&sX[mf_swz<kCk>(lm_r, kb * 4 + kk * 2 + lm_c)]));
          mf_ldsm_x2(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(lm_bn, kk * 2 + lm_bk)]));
          mf_mma16816_bf16_f32(acc_b, af, bf_f[0], bf_f[1]);
        }
      }
      reinterpret_cast<uint32_t*>(&sH[mf_swz<kHCk>(r_lo, h8)])[woff] = mf_pack_bf16x2(
          mf_silu_f32(acc_a[0]) * acc_b[0], mf_silu_f32(acc_a[1]) * acc_b[1]);
      reinterpret_cast<uint32_t*>(&sH[mf_swz<kHCk>(r_hi, h8)])[woff] = mf_pack_bf16x2(
          mf_silu_f32(acc_a[2]) * acc_b[2], mf_silu_f32(acc_a[3]) * acc_b[3]);
    } else {
      const float2 bv1 = b_1 ? __ldg(reinterpret_cast<const float2*>(b_1 + h0 + hcol)) : make_float2(0.f, 0.f);
      reinterpret_cast<uint32_t*>(&sH[mf_swz<kHCk>(r_lo, h8)])[woff] = mf_pack_bf16x2(
          fmaxf(acc_a[0] + bv1.x, 0.0f), fmaxf(acc_a[1] + bv1.y, 0.0f));
      reinterpret_cast<uint32_t*>(&sH[mf_swz<kHCk>(r_hi, h8)])[woff] = mf_pack_bf16x2(
          fmaxf(acc_a[2] + bv1.x, 0.0f), fmaxf(acc_a[3] + bv1.y, 0.0f));
    }
    __syncthreads();

    // GEMM2: acc_y[nb] += sH[16, 64] @ W_out[nb*64:+64, h0:+64]^T.
    for (int nb = 0; nb < kNBlk; ++nb) {
      const int n0 = nb * 64;
      issue_w64x32(w_out, n0, static_cast<int>(h0), static_cast<int>(H), 0);
      for (int kb = 0; kb < 2; ++kb) {
        mf_cp_async_wait<0>();
        __syncthreads();
        const int st = kb & 1;
        if (kb == 0) {
          issue_w64x32(w_out, n0, static_cast<int>(h0) + kKW, static_cast<int>(H), 1);
        }
        const uint4* sw = sW + st * kWSlotU4;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf_f[2];
          mf_ldsm_x4(af, mf_smem_u32(&sH[mf_swz<kHCk>(lm_r, kb * 4 + kk * 2 + lm_c)]));
          mf_ldsm_x2(bf_f, mf_smem_u32(&sw[mf_swz<kWkCk>(lm_bn, kk * 2 + lm_bk)]));
          mf_mma16816_bf16_f32(acc_y[nb], af, bf_f[0], bf_f[1]);
        }
      }
      __syncthreads();
    }
  }

  // 4) Residual epilogue (+ optional b_2 for ReLU), alias-safe z_out == z_in.
  const bool lv_lo = (sLive[r_lo] != 0u);
  const bool lv_hi = (sLive[r_hi] != 0u);
  const uint64_t tok_lo = t0 + static_cast<uint64_t>(r_lo);
  const uint64_t tok_hi = t0 + static_cast<uint64_t>(r_hi);
  #pragma unroll
  for (int nb = 0; nb < kNBlk; ++nb) {
    const int col = nb * 64 + warp * 8 + 2 * t;
    const int c8 = col >> 3;
    const int woff = t;
    float2 bv2 = make_float2(0.f, 0.f);
    if constexpr (!IS_SWIGLU) {
      if (b_2) bv2 = __ldg(reinterpret_cast<const float2*>(b_2 + col));
    }
    if (tok_lo < num_tokens) {
      uint32_t out_u = 0u;
      if (lv_lo) {
        const uint32_t res_u = add_res ? (reinterpret_cast<const uint32_t*>(&sZ[mf_swz<kCk>(r_lo, c8)])[woff]) : 0u;
        const uint32_t dy = mf_pack_bf16x2(acc_y[nb][0] + bv2.x, acc_y[nb][1] + bv2.y);
        out_u = add_res ? mf_add_bf16x2_rn(res_u, dy) : dy;
      } else if (preserve_invalid != 0u && add_res != 0u) {
        out_u = reinterpret_cast<const uint32_t*>(&sZ[mf_swz<kCk>(r_lo, c8)])[woff];
      }
      *reinterpret_cast<uint32_t*>(z_out + tok_lo * C_Z + col) = out_u;
    }
    if (tok_hi < num_tokens) {
      uint32_t out_u = 0u;
      if (lv_hi) {
        const uint32_t res_u = add_res ? (reinterpret_cast<const uint32_t*>(&sZ[mf_swz<kCk>(r_hi, c8)])[woff]) : 0u;
        const uint32_t dy = mf_pack_bf16x2(acc_y[nb][2] + bv2.x, acc_y[nb][3] + bv2.y);
        out_u = add_res ? mf_add_bf16x2_rn(res_u, dy) : dy;
      } else if (preserve_invalid != 0u && add_res != 0u) {
        out_u = reinterpret_cast<const uint32_t*>(&sZ[mf_swz<kCk>(r_hi, c8)])[woff];
      }
      *reinterpret_cast<uint32_t*>(z_out + tok_hi * C_Z + col) = out_u;
    }
  }
  }  // else (C_Z == 256)
#else
  (void)z_in; (void)ln_s; (void)ln_b; (void)w_a; (void)w_b; (void)b_1;
  (void)w_out; (void)b_2; (void)seq_mask_u8; (void)pair_mask_2d;
  (void)z_out; (void)ln_stats_out; (void)num_tokens; (void)L; (void)H;
  (void)norm_kind; (void)has_scale; (void)has_offset; (void)add_res; (void)preserve_invalid;
  (void)eps; (void)fdL;
#endif
}

#endif  // __CUDACC__

}  // namespace ariax_formers::pf::megafuse
