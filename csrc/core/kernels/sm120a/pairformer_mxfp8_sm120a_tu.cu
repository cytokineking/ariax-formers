// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave-2 (W2-MEGA-MXFP8) Translation Unit for Native sm_120a MXFP8 (UE8M0),
// Overflow-Proof FP8-f16 (qmax=22, BK=64), and Bet-3 Compressed HBM Storage.
//
// Strict Opt-In Policy:
//   - precision_mode == 0 -> AFM_PF_ERR_UNSUPPORTED_ARCH
//   - kPrecisionMxFp8F32 (1) -> requires cc >= 120 (else AFM_PF_ERR_UNSUPPORTED_ARCH)
//   - kPrecisionFp8F16 (2) -> requires cc >= 89 (else AFM_PF_ERR_UNSUPPORTED_ARCH)
//   - kPrecisionCompStorageBf16Math (3) -> requires cc >= 89 (else AFM_PF_ERR_UNSUPPORTED_ARCH)
//   - ZERO getenv / cudaMalloc / cudaFree / cudaDeviceSynchronize (100% CMDBUF=1 capture-safe).
//   - Every kernel <= 48 KiB SMEM -> zero cudaFuncSetAttribute required.

#include "pairformer_mxfp8_sm120a.cuh"
#include "core/afm_env.hpp"

#if ((defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)) || defined(__CUDACC__)) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
#include "kernels/common/pair_swiglu.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace ariax_formers::pf::mxfp8 {
namespace {

inline bool ptr_aligned(const void* p, uintptr_t align) noexcept {
  return p == nullptr || ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

inline bool byte_ranges_overlap(
    const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0ULL || b_bytes == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return (pa < pb + b_bytes) && (pb < pa + a_bytes);
}

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89)
inline int32_t cached_device_cc(int dev) noexcept {
  static std::atomic<int> s_cc[32]{};
  if (dev < 0 || dev >= 32) return -1;
  const int cached = s_cc[dev].load(std::memory_order_acquire);
  if (cached > 0) return cached;
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return -1;
  }
  const int cc = maj * 10 + minr;
  if (cc > 0) s_cc[dev].store(cc, std::memory_order_release);
  return cc;
}
#endif

inline int32_t check_opt_in_arch(
    int32_t precision_mode, int32_t required_mode, int32_t min_cc, int32_t dev) noexcept {
  if (precision_mode == kPrecisionBf16Exact) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if (precision_mode != required_mode) return AFM_PF_ERR_INVALID_ARG;
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 89)
  (void)min_cc; (void)dev;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
#if defined(TC2_ARCH_ID)
  if (TC2_ARCH_ID < min_cc) {
    (void)dev;
    return AFM_PF_ERR_UNSUPPORTED_ARCH;
  }
#endif
  int d = dev;
  if (d < 0) {
    if (cudaGetDevice(&d) != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  const int32_t cc = cached_device_cc(d);
  if (cc < 0) return AFM_PF_ERR_CUDA;
  return (cc >= min_cc) ? AFM_PF_OK : AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
}

inline bool validate_norm(uint8_t kind, uint8_t has_scale, uint8_t has_offset, float eps) noexcept {
  if (kind > AFM_PF_NORM_IDENTITY) return false;
  if (has_scale > 1u || has_offset > 1u) return false;
  if (kind == AFM_PF_NORM_RMS && has_offset != 0u) return false;
  if (kind == AFM_PF_NORM_IDENTITY && (has_scale != 0u || has_offset != 0u)) return false;
  return std::isfinite(eps) && eps > 0.0f;
}

#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
// Capture-safe cached env selector for Diffusion MXFP8 FFW down-projection:
//   0 = W8 custom (bn32 / <32> / <64>)
//   1 = W9 optimized BM=128xBN=128xBK=64 8-warp fused MXFP8 (default/auto)
//   2 = W9 hybrid asymmetric BF16 down-proj (cuBLAS BF16 + uint4 OG+res epilogue)
// AFM_DIFF_MXFP8_DOWN_MODE overrides AFM_DIFF_FFW_HYBRID_BF16_DOWN=1.
inline int mx_diff_down_mode(cudaStream_t stream) noexcept {
  static std::atomic<int> s_mode{-2};
  const int cached = s_mode.load(std::memory_order_acquire);
  if (cached != -2) return cached;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    return 1;  // capture-safe default: auto (W9 128x128 fused MXFP8)
  }
  int parsed = 1;
  if (const char* s = ariax_formers::afm_getenv("AFM_DIFF_MXFP8_DOWN_MODE")) {
    if (s[0] == '0' && s[1] == '\0') parsed = 0;
    else if (s[0] == '1' && s[1] == '\0') parsed = 1;
    else if (s[0] == '2' && s[1] == '\0') parsed = 2;
  } else if (ariax_formers::afm_env_eq_1("AFM_DIFF_FFW_HYBRID_BF16_DOWN")) {
    parsed = 2;
  }
  s_mode.store(parsed, std::memory_order_release);
  return parsed;
}

// Capture-safe cached env selector for Diffusion MXFP8 up-projection:
//   -1 = unset/auto (W10.5 proven default: W8/W9 <64>/<32>, 3.332 s / 200-step CG on sm_120a)
//    0 = W8/W9 baseline (<64> / <32>)
//    1 = Opt-in 128x128 3-stage 16-warp fused Up+SwiGLU+Quant (when (H & 127) == 0)
inline int mx_diff_up_mode(cudaStream_t stream) noexcept {
  static std::atomic<int> s_mode{-2};
  const int cached = s_mode.load(std::memory_order_acquire);
  if (cached != -2) return cached;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    return -1;  // capture-safe default: auto
  }
  int parsed = -1;
  if (const char* s = ariax_formers::afm_getenv("AFM_DIFF_MXFP8_UP_MODE")) {
    if (s[0] == '0' && s[1] == '\0') parsed = 0;
    else if (s[0] == '1' && s[1] == '\0') parsed = 1;
  }
  s_mode.store(parsed, std::memory_order_release);
  return parsed;
}
#endif  // __CUDACC__

#endif  // TC2_HAS_CUDA || __CUDACC__

}  // namespace

int32_t launch_mxfp8_trimul_k1_producer(
    int32_t precision_mode, int32_t c_mid, int32_t c_z,
    const MxFp8TriMulK1Params& p, int32_t device_ordinal, void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)precision_mode; (void)c_mid; (void)c_z; (void)p; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t st = check_opt_in_arch(precision_mode, kPrecisionMxFp8F32, 120, device_ordinal);
  if (st != AFM_PF_OK) return st;
  if (!is_valid_cz_64(c_mid) || !is_valid_cz_64(c_z)) return AFM_PF_ERR_INVALID_ARG;
  if (p.L == 0u || p.L > AFM_PF_MAX_L || p.L > 65535u ||
      p.Lp64 < pad_np32(p.L) || (p.Lp64 & 31u) != 0u || (p.Lp64 >> 5) > 65535u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.outgoing > 1u) return AFM_PF_ERR_INVALID_ARG;
  if (!validate_norm(p.norm_kind, p.norm_has_scale, p.norm_has_offset, p.eps)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.z_in || !p.w_lp_q || !p.w_lg_q || !p.w_rp_q || !p.w_rg_q ||
      !p.sw_lp || !p.sw_lg || !p.sw_rp || !p.sw_rg ||
      !p.out_a_q || !p.out_b_q || !p.out_sa_u8 || !p.out_sb_u8) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  // b_lp/b_lg/b_rp/b_rg are read via float2 __ldg -> must be 8-byte aligned.
  if (!ptr_aligned(p.z_in, 16u) || !ptr_aligned(p.w_lp_q, 16u) || !ptr_aligned(p.w_lg_q, 16u) ||
      !ptr_aligned(p.w_rp_q, 16u) || !ptr_aligned(p.w_rg_q, 16u) ||
      !ptr_aligned(p.ln_s, 4u) || !ptr_aligned(p.ln_b, 4u) ||
      !ptr_aligned(p.b_lp, 8u) || !ptr_aligned(p.b_lg, 8u) ||
      !ptr_aligned(p.b_rp, 8u) || !ptr_aligned(p.b_rg, 8u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t z_bytes = static_cast<uint64_t>(p.L) * p.L * static_cast<uint64_t>(c_z) * 2ULL;
  const uint64_t q_bytes = static_cast<uint64_t>(c_mid) * p.L * p.Lp64;
  const uint64_t s_bytes = static_cast<uint64_t>(c_mid) * p.L * (p.Lp64 >> 5);
  if (byte_ranges_overlap(p.out_a_q, q_bytes, p.out_b_q, q_bytes) ||
      byte_ranges_overlap(p.out_sa_u8, s_bytes, p.out_sb_u8, s_bytes) ||
      byte_ranges_overlap(p.out_a_q, q_bytes, p.out_sa_u8, s_bytes) ||
      byte_ranges_overlap(p.out_a_q, q_bytes, p.out_sb_u8, s_bytes) ||
      byte_ranges_overlap(p.out_b_q, q_bytes, p.out_sa_u8, s_bytes) ||
      byte_ranges_overlap(p.out_b_q, q_bytes, p.out_sb_u8, s_bytes) ||
      byte_ranges_overlap(p.z_in, z_bytes, p.out_a_q, q_bytes) ||
      byte_ranges_overlap(p.z_in, z_bytes, p.out_b_q, q_bytes) ||
      byte_ranges_overlap(p.z_in, z_bytes, p.out_sa_u8, s_bytes) ||
      byte_ranges_overlap(p.z_in, z_bytes, p.out_sb_u8, s_bytes)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
  // Launch Lp32/32 blocks along Y so tail [L .. np32) is zero-padded in-kernel.
  const dim3 grid(p.L, p.Lp64 >> 5, 1u);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  #define LAUNCH_K1(CZ, OUTG) do { \
    constexpr size_t kSmem = static_cast<size_t>(MxFp8TriMulK1SmemBytesZ<128, CZ>::kTotal); \
    pf_mxfp8_trimul_k1_producer_dyn_kernel<CZ, OUTG><<<grid, 256, kSmem, stream>>>( \
        static_cast<uint32_t>(c_mid), \
        static_cast<const bf*>(p.z_in), p.ln_s, p.ln_b, \
        p.w_lp_q, p.w_lg_q, p.w_rp_q, p.w_rg_q, \
        p.sw_lp, p.sw_lg, p.sw_rp, p.sw_rg, \
        p.b_lp, p.b_lg, p.b_rp, p.b_rg, \
        p.seq_mask_u8, p.pair_mask_2d, \
        p.out_a_q, p.out_b_q, p.out_sa_u8, p.out_sb_u8, \
        p.L, p.Lp64, p.norm_kind, p.norm_has_scale, p.norm_has_offset, p.eps); \
  } while (0)
  #define DISPATCH_K1_OUTG(OUTG) do { \
    switch (c_z) { \
      case 64:  LAUNCH_K1(64, OUTG); break; \
      case 128: LAUNCH_K1(128, OUTG); break; \
      case 192: LAUNCH_K1(192, OUTG); break; \
      case 256: LAUNCH_K1(256, OUTG); break; \
      case 320: LAUNCH_K1(320, OUTG); break; \
      case 384: LAUNCH_K1(384, OUTG); break; \
      case 448: LAUNCH_K1(448, OUTG); break; \
      case 512: LAUNCH_K1(512, OUTG); break; \
      default: return AFM_PF_ERR_INVALID_ARG; \
    } \
  } while (0)
  if (p.outgoing) {
    DISPATCH_K1_OUTG(true);
  } else {
    DISPATCH_K1_OUTG(false);
  }
  #undef DISPATCH_K1_OUTG
  #undef LAUNCH_K1
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_mxfp8_trimul_contraction(
    int32_t precision_mode, int32_t c_mid,
    const MxFp8TriMulCtrParams& p, int32_t device_ordinal, void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)precision_mode; (void)c_mid; (void)p; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t st = check_opt_in_arch(precision_mode, kPrecisionMxFp8F32, 120, device_ordinal);
  if (st != AFM_PF_OK) return st;
  if (!is_valid_cz_64(c_mid)) return AFM_PF_ERR_INVALID_ARG;
  if (p.L == 0u || p.L > AFM_PF_MAX_L || p.L > 65535u ||
      p.Lp64 < pad_np32(p.L) || (p.Lp64 & 31u) != 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.a_q || !p.b_q || !p.s_a_u8 || !p.s_b_u8 || !p.out_bf16) return AFM_PF_ERR_INVALID_ARG;
  if (!ptr_aligned(p.a_q, 16u) || !ptr_aligned(p.b_q, 16u) ||
      !ptr_aligned(p.residual_bf16, 2u) || !ptr_aligned(p.out_bf16, 2u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  // residual_bf16 == out_bf16 is safe in-place; forbid output overlapping quantized inputs/scales.
  const uint64_t q_bytes = static_cast<uint64_t>(c_mid) * p.L * p.Lp64;
  const uint64_t s_bytes = static_cast<uint64_t>(c_mid) * p.L * (p.Lp64 >> 5);
  const uint64_t out_bytes = static_cast<uint64_t>(c_mid) * p.L * p.L * 2ULL;
  if (byte_ranges_overlap(p.out_bf16, out_bytes, p.a_q, q_bytes) ||
      byte_ranges_overlap(p.out_bf16, out_bytes, p.b_q, q_bytes) ||
      byte_ranges_overlap(p.out_bf16, out_bytes, p.s_a_u8, s_bytes) ||
      byte_ranges_overlap(p.out_bf16, out_bytes, p.s_b_u8, s_bytes)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
  const dim3 grid((p.L + 127u) >> 7, (p.L + 127u) >> 7, static_cast<unsigned>(c_mid));
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  // Note: pf_mxfp8_trimul_contraction_kernel<C_MID> uses C_MID solely for static_assert
  // validation; runtime channel batching iterates dynamically over grid.z == c_mid (64..512).
  constexpr size_t kSmem = static_cast<size_t>(MxFp8TriMulCtrSmemBytes<128>::kTotal);
  pf_mxfp8_trimul_contraction_kernel<128><<<grid, 256, kSmem, stream>>>(
      p.a_q, p.b_q, p.s_a_u8, p.s_b_u8,
      static_cast<const bf*>(p.residual_bf16), static_cast<bf*>(p.out_bf16),
      p.L, p.Lp64);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_mxfp8_pair_swiglu(
    int32_t precision_mode, int32_t c_z,
    const MxFp8PairSwiGluParams& p, int32_t device_ordinal, void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)precision_mode; (void)c_z; (void)p; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t st = check_opt_in_arch(precision_mode, kPrecisionMxFp8F32, 120, device_ordinal);
  if (st != AFM_PF_OK) return st;
  if (!is_valid_cz_64(c_z)) return AFM_PF_ERR_INVALID_ARG;
  if (p.num_tokens == 0u || p.H == 0u || (p.H & 63u) != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (!validate_norm(p.norm_kind, p.norm_has_scale, p.norm_has_offset, p.eps)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.z_in || !p.w_a_q || !p.w_b_q || !p.w_out_q ||
      !p.sw_a || !p.sw_b || !p.sw_out || !p.z_out) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(p.z_in, 16u) || !ptr_aligned(p.w_a_q, 16u) ||
      !ptr_aligned(p.w_b_q, 16u) || !ptr_aligned(p.w_out_q, 16u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  #define LAUNCH_MX_SW(CZ) do { \
    constexpr uint32_t kBM = static_cast<uint32_t>(MxFp8SwiGluSmemBytes<CZ>::kBM); \
    constexpr uint32_t kThr = static_cast<uint32_t>(MxFp8SwiGluSmemBytes<CZ>::kThreads); \
    constexpr size_t kSmem = static_cast<size_t>(MxFp8SwiGluSmemBytes<CZ>::kTotal); \
    const unsigned grid = (p.num_tokens + kBM - 1u) / kBM; \
    pf_mxfp8_pair_swiglu_kernel<CZ><<<grid, kThr, kSmem, stream>>>( \
        static_cast<const bf*>(p.z_in), p.ln_s, p.ln_b, \
        p.w_a_q, p.w_b_q, p.w_out_q, p.sw_a, p.sw_b, p.sw_out, \
        static_cast<bf*>(p.z_out), p.num_tokens, p.H, \
        p.norm_kind, p.norm_has_scale, p.norm_has_offset, p.add_res, p.eps); \
  } while (0)
  switch (c_z) {
    case 64:  LAUNCH_MX_SW(64); break;
    case 128: LAUNCH_MX_SW(128); break;
    case 192: LAUNCH_MX_SW(192); break;
    case 256: LAUNCH_MX_SW(256); break;
    case 320: LAUNCH_MX_SW(320); break;
    case 384: LAUNCH_MX_SW(384); break;
    case 448: LAUNCH_MX_SW(448); break;
    case 512: LAUNCH_MX_SW(512); break;
    default: return AFM_PF_ERR_INVALID_ARG;
  }
  #undef LAUNCH_MX_SW
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_mxfp8_diff_ffw_swiglu(
    int32_t precision_mode, int32_t c_s,
    const MxFp8DiffFfwSwiGluParams& p, int32_t device_ordinal, void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)precision_mode; (void)c_s; (void)p; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t st = check_opt_in_arch(precision_mode, kPrecisionMxFp8F32, 120, device_ordinal);
  if (st != AFM_PF_OK) return st;
  if (!is_valid_cs_64(c_s)) return AFM_PF_ERR_INVALID_ARG;
  if (p.num_tokens == 0u || p.H == 0u || (p.H & 63u) != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (!validate_norm(p.norm_kind, p.norm_has_scale, p.norm_has_offset, p.eps)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.a_in || !p.w_a_q || !p.w_b_q || !p.w_out_q ||
      !p.sw_a || !p.sw_b || !p.sw_out || !p.a_out) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.has_adaln && (!p.g_c || !p.b_c)) return AFM_PF_ERR_INVALID_ARG;
  if (p.cond_L > 0ULL && p.cond_L < p.num_tokens) return AFM_PF_ERR_UNSUPPORTED;
  if (!ptr_aligned(p.a_in, 16u) || !ptr_aligned(p.a_out, 16u) ||
      !ptr_aligned(p.w_a_q, 16u) || !ptr_aligned(p.w_b_q, 16u) ||
      !ptr_aligned(p.w_out_q, 16u) || !ptr_aligned(p.g_c, 4u) ||
      !ptr_aligned(p.b_c, 4u) || !ptr_aligned(p.og, 4u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  #define LAUNCH_DIFF_FFW(CS) do { \
    constexpr uint32_t kBM = static_cast<uint32_t>(MxFp8DiffFfwSmemBytes<CS>::kBM); \
    constexpr size_t kSmem = static_cast<size_t>(MxFp8DiffFfwSmemBytes<CS>::kTotal); \
    const unsigned grid = (p.num_tokens + kBM - 1u) / kBM; \
    pf_mxfp8_diff_ffw_swiglu_kernel<CS><<<grid, 256, kSmem, stream>>>( \
        static_cast<const bf*>(p.a_in), p.ln_s, p.ln_b, \
        static_cast<const bf*>(p.g_c), p.g_c_bias, static_cast<const bf*>(p.b_c), \
        p.w_a_q, p.w_b_q, p.w_out_q, p.sw_a, p.sw_b, p.sw_out, \
        static_cast<const bf*>(p.og), p.og_b, static_cast<bf*>(p.a_out), \
        p.num_tokens, p.H, p.norm_kind, p.norm_has_scale, p.norm_has_offset, \
        p.add_res, p.has_adaln, p.adaln_is_per_token, p.adaln_pre_sigmoid, \
        p.og_is_per_token, p.eps); \
  } while (0)
  switch (c_s) {
    case 64:   LAUNCH_DIFF_FFW(64); break;
    case 128:  LAUNCH_DIFF_FFW(128); break;
    case 192:  LAUNCH_DIFF_FFW(192); break;
    case 256:  LAUNCH_DIFF_FFW(256); break;
    case 320:  LAUNCH_DIFF_FFW(320); break;
    case 384:  LAUNCH_DIFF_FFW(384); break;
    case 448:  LAUNCH_DIFF_FFW(448); break;
    case 512:  LAUNCH_DIFF_FFW(512); break;
    case 576:  LAUNCH_DIFF_FFW(576); break;
    case 640:  LAUNCH_DIFF_FFW(640); break;
    case 704:  LAUNCH_DIFF_FFW(704); break;
    case 768:  LAUNCH_DIFF_FFW(768); break;
    case 832:  LAUNCH_DIFF_FFW(832); break;
    case 896:  LAUNCH_DIFF_FFW(896); break;
    case 960:  LAUNCH_DIFF_FFW(960); break;
    case 1024: LAUNCH_DIFF_FFW(1024); break;
    default: return AFM_PF_ERR_INVALID_ARG;
  }
  #undef LAUNCH_DIFF_FFW
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_mxfp8_diff_ffw_swiglu_ws(
    int32_t precision_mode, int32_t c_s,
    const MxFp8DiffFfwSwiGluParams& p, uint64_t gb_stride,
    void* ws, uint64_t ws_bytes,
    int32_t device_ordinal, void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)precision_mode; (void)c_s; (void)p; (void)gb_stride; (void)ws; (void)ws_bytes;
  (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t st = check_opt_in_arch(precision_mode, kPrecisionMxFp8F32, 120, device_ordinal);
  if (st != AFM_PF_OK) return st;
  if (!is_valid_cs_64(c_s)) return AFM_PF_ERR_INVALID_ARG;
  if (p.num_tokens == 0u || p.H == 0u || (p.H & 63u) != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (!validate_norm(p.norm_kind, p.norm_has_scale, p.norm_has_offset, p.eps)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.a_in || !p.w_a_q || !p.w_b_q || !p.w_out_q ||
      !p.sw_a || !p.sw_b || !p.sw_out || !p.a_out) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.is_double_gate && (!p.w_v_q || !p.sw_v)) return AFM_PF_ERR_INVALID_ARG;
  if (p.has_adaln && (!p.g_c || !p.b_c)) return AFM_PF_ERR_INVALID_ARG;
  const uint64_t eff_gb_stride = (gb_stride > 0ULL) ? gb_stride : static_cast<uint64_t>(c_s);
  if (eff_gb_stride < static_cast<uint64_t>(c_s) || (eff_gb_stride & 7ULL) != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(p.a_in, 16u) || !ptr_aligned(p.a_out, 16u) ||
      !ptr_aligned(p.w_a_q, 16u) || !ptr_aligned(p.w_b_q, 16u) ||
      (p.is_double_gate && !ptr_aligned(p.w_v_q, 16u)) ||
      !ptr_aligned(p.w_out_q, 16u) || !ptr_aligned(p.g_c, 4u) ||
      !ptr_aligned(p.b_c, 4u) || !ptr_aligned(p.og, 4u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  auto align256 = [](uint64_t v) -> uint64_t { return (v + 255ULL) & ~255ULL; };
  const uint64_t cs_u = static_cast<uint64_t>(c_s);
  const uint64_t h_u = static_cast<uint64_t>(p.H);
  const uint64_t min_ws = align256(cs_u) + align256(cs_u >> 5) + align256(h_u) + align256(h_u >> 5);
  const bool bcast = (p.cond_L > 0ULL) && (p.cond_L < p.num_tokens);
  const uint64_t eff_cond_L = bcast ? p.cond_L : 0ULL;
  if (!ws || !ptr_aligned(ws, 16u) || ws_bytes < min_ws ||
      (p.num_tokens < 32u && eff_gb_stride == cs_u && !bcast)) {
    // Only fall back to monolithic BM=16 kernel when interleaved stride and broadcast aren't used.
    if (eff_gb_stride == cs_u && !bcast) {
      return launch_mxfp8_diff_ffw_swiglu(precision_mode, c_s, p, device_ordinal, stream_v);
    }
    return AFM_PF_ERR_OOM;
  }
#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
  const uint64_t per_tok_approx = cs_u + (cs_u >> 5) + h_u + (h_u >> 5);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  uint32_t T_max = static_cast<uint32_t>(std::min<uint64_t>(p.num_tokens, 32768ULL));
  while (T_max > 1u &&
         align256(T_max * cs_u) + align256(T_max * (cs_u >> 5)) +
             align256(T_max * h_u) + align256(T_max * (h_u >> 5)) > ws_bytes) {
    const uint64_t est = ws_bytes / per_tok_approx;
    T_max = static_cast<uint32_t>(std::max<uint64_t>(1ULL, std::min<uint64_t>(T_max >> 1, est)));
  }
  const uint64_t xq_b = align256(static_cast<uint64_t>(T_max) * cs_u);
  const uint64_t sx_b = align256(static_cast<uint64_t>(T_max) * (cs_u >> 5));
  const uint64_t hq_b = align256(static_cast<uint64_t>(T_max) * h_u);
  const uint64_t sh_b = align256(static_cast<uint64_t>(T_max) * (h_u >> 5));
  const int down_mode = mx_diff_down_mode(stream);
  const int up_mode = mx_diff_up_mode(stream);
  // Align workspace pointer up to 256 B so borrowed cuBLAS workspace in mode 2 is strictly aligned.
  const uintptr_t ws_raw = reinterpret_cast<uintptr_t>(ws);
  const uintptr_t ws_pad = ((ws_raw + 255u) & ~static_cast<uintptr_t>(255u)) - ws_raw;
  auto* base = static_cast<uint8_t*>(ws);
  uint8_t* x_q = nullptr;
  uint8_t* sx = nullptr;
  uint8_t* h_q = nullptr;
  uint8_t* sh = nullptr;
  uint8_t* ws_a = base;
  uint64_t ws_a_bytes = ws_bytes;
  if (down_mode == 2 && ws_bytes > ws_pad && (ws_bytes - ws_pad) >= (xq_b + sx_b + hq_b + sh_b)) {
    ws_a = base + ws_pad;
    ws_a_bytes = ws_bytes - static_cast<uint64_t>(ws_pad);
    // Mode 2 layout: keep h_q + sh first so x_q + sx space merges into free tail for BF16 down-proj!
    h_q = ws_a;
    sh = h_q + hq_b;
    x_q = sh + sh_b;
    sx = x_q + xq_b;
  } else {
    x_q = base;
    sx = base + xq_b;
    h_q = sx + sx_b;
    sh = h_q + hq_b;
  }

  const uint32_t grid_h = p.H >> 6;
  const uint32_t grid_c = static_cast<uint32_t>(cs_u >> 6);
  const bool gb_16b_ok = (!p.g_c || ptr_aligned(p.g_c, 16u)) && (!p.b_c || ptr_aligned(p.b_c, 16u)) &&
                         ((eff_gb_stride & 7ULL) == 0ULL);
  int resolved_dev = device_ordinal;
  if (down_mode == 2 && resolved_dev < 0) {
    if (cudaGetDevice(&resolved_dev) != cudaSuccess) resolved_dev = 0;
  }
  for (uint32_t t0 = 0u; t0 < p.num_tokens; t0 += T_max) {
    const uint32_t T = (p.num_tokens - t0 < T_max) ? (p.num_tokens - t0) : T_max;
    const uint64_t cond_tok_off = bcast ? (static_cast<uint64_t>(t0) % p.cond_L) : 0ULL;
    const bf* ac = static_cast<const bf*>(p.a_in) + static_cast<uint64_t>(t0) * cs_u;
    const bf* gc = p.g_c
        ? (bcast ? static_cast<const bf*>(p.g_c)
                 : (static_cast<const bf*>(p.g_c) + (p.adaln_is_per_token ? static_cast<uint64_t>(t0) * eff_gb_stride : 0ULL)))
        : nullptr;
    const bf* bc = p.b_c
        ? (bcast ? static_cast<const bf*>(p.b_c)
                 : (static_cast<const bf*>(p.b_c) + (p.adaln_is_per_token ? static_cast<uint64_t>(t0) * eff_gb_stride : 0ULL)))
        : nullptr;
    const bf* oc = p.og
        ? (bcast ? static_cast<const bf*>(p.og)
                 : (static_cast<const bf*>(p.og) + (p.og_is_per_token ? static_cast<uint64_t>(t0) * cs_u : 0ULL)))
        : nullptr;
    bf* aoc = static_cast<bf*>(p.a_out) + static_cast<uint64_t>(t0) * cs_u;

    // Single-read uint4 1-warp/token norm+adaln+quant fast path (0 barriers, uint2 E4M3 stores!).
    bool launched_norm_vec = false;
    if (gb_16b_ok) {
      #define LAUNCH_MX_NQV(CV, RPC) do { \
        const unsigned gn = (T + (RPC) - 1u) / (RPC); \
        pf_mxfp8_diff_norm_adaln_quant_vec_kernel<CV><<<gn, 128u, 0, stream>>>( \
            ac, p.ln_s, p.ln_b, gc, p.g_c_bias, bc, eff_gb_stride, x_q, sx, T, \
            p.norm_kind, p.norm_has_scale, p.norm_has_offset, \
            p.has_adaln, p.adaln_is_per_token, p.adaln_pre_sigmoid, p.eps, \
            eff_cond_L, cond_tok_off); \
        launched_norm_vec = true; \
      } while (0)
      switch (c_s) {
        case 64:   LAUNCH_MX_NQV(64u, 16u); break;
        case 128:  LAUNCH_MX_NQV(128u, 8u); break;
        case 256:  LAUNCH_MX_NQV(256u, 4u); break;
        case 384:  LAUNCH_MX_NQV(384u, 4u); break;
        case 512:  LAUNCH_MX_NQV(512u, 4u); break;
        case 768:  LAUNCH_MX_NQV(768u, 4u); break;
        case 1024: LAUNCH_MX_NQV(1024u, 4u); break;
        default: break;
      }
      #undef LAUNCH_MX_NQV
    }
    if (!launched_norm_vec) {
      pf_mxfp8_diff_norm_adaln_quant_kernel<<<T, 128u, 0, stream>>>(
          ac, p.ln_s, p.ln_b, gc, p.g_c_bias, bc, eff_gb_stride,
          x_q, sx, T, static_cast<uint32_t>(cs_u),
          p.norm_kind, p.norm_has_scale, p.norm_has_offset,
          p.has_adaln, p.adaln_is_per_token, p.adaln_pre_sigmoid, p.eps,
          eff_cond_L, cond_tok_off);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    // W10.5 silicon-proven default: <64>/<32> (256 thr, 2 CTAs/SM) beats 128x128 (512 thr, 1 CTA/SM)
    // by 278 ms / 200 steps on sm_120a; keep 128x128 strictly opt-in via AFM_DIFF_MXFP8_UP_MODE=1.
    // For BOLTZGEN_DOUBLE_GATE, always use the 3-accumulator kernel (never 2-accumulator!).
    const bool use_up_128x128 = (!p.is_double_gate) && ((p.H & 127u) == 0u) && (up_mode == 1);
    if (p.is_double_gate) {
      const dim3 gu((T + 31u) >> 5, grid_h);
      pf_mxfp8_diff_up_double_gate_quant_kernel<<<gu, 128u, 0, stream>>>(
          x_q, sx, p.w_a_q, p.w_b_q, p.w_v_q, p.sw_a, p.sw_b, p.sw_v,
          h_q, sh, T, static_cast<uint32_t>(cs_u), p.H);
    } else if (use_up_128x128) {
      const dim3 gu(p.H >> 7, (T + 127u) >> 7);
      pf_mxfp8_diff_up_swiglu_quant_128x128_kernel<<<gu, 512u, 0, stream>>>(
          x_q, sx, p.w_a_q, p.w_b_q, p.sw_a, p.sw_b, h_q, sh, T, static_cast<uint32_t>(cs_u), p.H);
    } else if (T <= 512u) {
      const dim3 gu((T + 31u) >> 5, grid_h);
      pf_mxfp8_diff_up_swiglu_quant_kernel<32><<<gu, 128u, 0, stream>>>(
          x_q, sx, p.w_a_q, p.w_b_q, p.sw_a, p.sw_b, h_q, sh, T, static_cast<uint32_t>(cs_u), p.H);
    } else {
      const dim3 gu((T + 63u) >> 6, grid_h);
      pf_mxfp8_diff_up_swiglu_quant_kernel<64><<<gu, 128u, 0, stream>>>(
          x_q, sx, p.w_a_q, p.w_b_q, p.sw_a, p.sw_b, h_q, sh, T, static_cast<uint32_t>(cs_u), p.H);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    bool did_hybrid_bf16_down = false;
    if (down_mode == 2 && h_q == ws_a) {
      const uint64_t live_hq = hq_b + sh_b;
      const uint64_t free_bytes_a256 = (ws_a_bytes > live_hq) ? ((ws_a_bytes - live_hq) & ~255ULL) : 0ULL;
      const uint64_t w_b = align256(cs_u * h_u * 2ULL);
      const uint64_t min_tail = static_cast<uint64_t>(AFM_PF_CUBLAS_WS_BYTES) + w_b;
      if (free_bytes_a256 > min_tail + 512ULL) {
        const uint64_t hd_bytes = free_bytes_a256 - min_tail;
        const uint64_t per_tok_hd = (h_u + cs_u) * 2ULL;
        const uint64_t raw_t_sub = (hd_bytes - 512ULL) / per_tok_hd;
        const uint32_t min_t_sub = (T < 128u) ? T : 128u;
        if (raw_t_sub >= min_t_sub) {
          uint32_t T_sub = static_cast<uint32_t>(std::min<uint64_t>(T, raw_t_sub));
          if (T_sub < T && T_sub >= 64u) T_sub &= ~63u;
          uint8_t* free_base = ws_a + live_hq;
          bf* w_out_bf16 = reinterpret_cast<bf*>(free_base);
          uint8_t* hd_base = free_base + w_b;
          uint8_t* cublas_ws_ptr = free_base + free_bytes_a256 - AFM_PF_CUBLAS_WS_BYTES;
          PfScopedCublas cublas(resolved_dev, stream, cublas_ws_ptr, AFM_PF_CUBLAS_WS_BYTES);
          if (cublas) {
            did_hybrid_bf16_down = true;
            const uint64_t w_blk32 = (cs_u * h_u) >> 5;
            const unsigned w_grid = static_cast<unsigned>(
                std::min<uint64_t>((w_blk32 + 63ULL) >> 6, 65535ULL));
            pf_mxfp8_dequant_rows_to_bf16_vec_kernel<<<w_grid, 256u, 0, stream>>>(
                p.w_out_q, p.sw_out, w_out_bf16, w_blk32);
            if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

            const uint8_t og_u4_ok = (!oc || ptr_aligned(oc, 16u)) ? 1u : 0u;
            const uint8_t og_b_u4_ok = (!p.og_b || ptr_aligned(p.og_b, 16u)) ? 1u : 0u;
            const uint32_t n_h32 = p.H >> 5;
            for (uint32_t ts0 = 0u; ts0 < T; ts0 += T_sub) {
              const uint32_t ts = (T - ts0 < T_sub) ? (T - ts0) : T_sub;
              const uint64_t hb = align256(static_cast<uint64_t>(ts) * h_u * 2ULL);
              bf* h_bf16 = reinterpret_cast<bf*>(hd_base);
              bf* delta = reinterpret_cast<bf*>(hd_base + hb);
              const uint64_t h_blk32 = static_cast<uint64_t>(ts) * n_h32;
              const unsigned h_grid = static_cast<unsigned>(
                  std::min<uint64_t>((h_blk32 + 63ULL) >> 6, 65535ULL));
              pf_mxfp8_dequant_rows_to_bf16_vec_kernel<<<h_grid, 256u, 0, stream>>>(
                  h_q + static_cast<uint64_t>(ts0) * h_u,
                  sh + static_cast<uint64_t>(ts0) * n_h32,
                  h_bf16, h_blk32);
              if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

              const int32_t grc = pf_rm_gemm_nt_bf16(
                  cublas.get(),
                  static_cast<int>(ts), static_cast<int>(cs_u), static_cast<int>(h_u),
                  h_bf16, static_cast<int>(h_u),
                  w_out_bf16, static_cast<int>(h_u),
                  delta, static_cast<int>(cs_u));
              if (grc != AFM_PF_OK) return grc;

              const bf* ac_s = ac + static_cast<uint64_t>(ts0) * cs_u;
              bf* aoc_s = aoc + static_cast<uint64_t>(ts0) * cs_u;
              const bf* oc_s = oc
                  ? (bcast ? oc : (oc + (p.og_is_per_token ? static_cast<uint64_t>(ts0) * cs_u : 0ULL)))
                  : nullptr;
              const uint64_t sub_cond_off = bcast
                  ? ((cond_tok_off + static_cast<uint64_t>(ts0)) % eff_cond_L)
                  : 0ULL;
              const uint64_t total_vec = static_cast<uint64_t>(ts) * (cs_u >> 3);
              const unsigned e_grid = static_cast<unsigned>(
                  std::min<uint64_t>((total_vec + 255ULL) >> 8, 65535ULL));
              pf_diff_og_res_vec_u4_kernel<<<e_grid, 256u, 0, stream>>>(
                  delta, ac_s, oc_s, p.og_b, aoc_s,
                  ts, static_cast<uint32_t>(cs_u), p.add_res, p.og_is_per_token,
                  og_u4_ok, og_b_u4_ok, eff_cond_L, sub_cond_off);
              if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
            }
          }
        }
      }
    }

    if (!did_hybrid_bf16_down) {
      const uint32_t gm128 = (T + 127u) >> 7;
      const uint32_t gn128 = static_cast<uint32_t>(cs_u >> 7);
      const bool use_128x128 = (down_mode != 0) && ((cs_u & 127ULL) == 0ULL) &&
                               (static_cast<uint64_t>(gm128) * gn128 >= 160ULL);
      if (use_128x128) {
        const dim3 gd(gn128, gm128);
        pf_mxfp8_diff_down_og_res_128x128_kernel<<<gd, 256u, 0, stream>>>(
            h_q, sh, p.w_out_q, p.sw_out, ac, oc, p.og_b, aoc,
            T, p.H, static_cast<uint32_t>(cs_u), p.add_res, p.og_is_per_token,
            eff_cond_L, cond_tok_off);
      } else if (T <= 512u && grid_c < 16u && (cs_u & 31ULL) == 0ULL) {
        const dim3 gd((T + 31u) >> 5, static_cast<unsigned>(cs_u >> 5));
        pf_mxfp8_diff_down_og_res_bn32_kernel<<<gd, 128u, 0, stream>>>(
            h_q, sh, p.w_out_q, p.sw_out, ac, oc, p.og_b, aoc,
            T, p.H, static_cast<uint32_t>(cs_u), p.add_res, p.og_is_per_token,
            eff_cond_L, cond_tok_off);
      } else if (T <= 1280u) {
        const dim3 gd((T + 31u) >> 5, grid_c);
        pf_mxfp8_diff_down_og_res_kernel<32><<<gd, 128u, 0, stream>>>(
            h_q, sh, p.w_out_q, p.sw_out, ac, oc, p.og_b, aoc,
            T, p.H, static_cast<uint32_t>(cs_u), p.add_res, p.og_is_per_token,
            eff_cond_L, cond_tok_off);
      } else {
        const dim3 gd((T + 63u) >> 6, grid_c);
        pf_mxfp8_diff_down_og_res_kernel<64><<<gd, 128u, 0, stream>>>(
            h_q, sh, p.w_out_q, p.sw_out, ac, oc, p.og_b, aoc,
            T, p.H, static_cast<uint32_t>(cs_u), p.add_res, p.og_is_per_token,
            eff_cond_L, cond_tok_off);
      }
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  }
  return AFM_PF_OK;
#else
  (void)eff_cond_L;
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_t2_gate_write_inplace_e4m3(
    int32_t precision_mode, const void* src_bf16, uint8_t* t2_buf,
    uint64_t num_elems, uint8_t apply_sigmoid,
    int32_t device_ordinal, void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)precision_mode; (void)src_bf16; (void)t2_buf; (void)num_elems;
  (void)apply_sigmoid; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  if (precision_mode == kPrecisionBf16Exact) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if (precision_mode != kPrecisionMxFp8F32 && precision_mode != kPrecisionCompStorageBf16Math) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const int32_t min_cc = (precision_mode == kPrecisionMxFp8F32) ? 120 : 89;
  const int32_t st = check_opt_in_arch(precision_mode, precision_mode, min_cc, device_ordinal);
  if (st != AFM_PF_OK) return st;
  if (!src_bf16 || !t2_buf || num_elems == 0ULL || (num_elems & 31ULL) != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(src_bf16, 16u) || !ptr_aligned(t2_buf, 16u)) return AFM_PF_ERR_INVALID_ARG;
  // Require non-overlapping source in multi-CTA mode (in-place producers call mx_write_t2_gate_e4m3_inplace_block32 directly!).
  if (num_elems > (UINT64_MAX >> 1)) return AFM_PF_ERR_OVERFLOW;
  const uint64_t t2_bytes = t2_gate_inplace_total_bytes(num_elems);
  if (t2_bytes > num_elems * 2ULL) return AFM_PF_ERR_INVALID_ARG;
  if (byte_ranges_overlap(src_bf16, num_elems * 2ULL, t2_buf, t2_bytes)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
  const uint64_t num_blk32 = num_elems >> 5;
  const unsigned grid = static_cast<unsigned>((num_blk32 + 63ULL) >> 6);
  pf_t2_gate_write_inplace_e4m3_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(src_bf16), t2_buf, num_elems, num_blk32, apply_sigmoid);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)apply_sigmoid; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_t2_gate_read_inplace_e4m3_to_bf16(
    int32_t precision_mode, const uint8_t* t2_buf, void* dst_bf16,
    uint64_t num_elems, int32_t device_ordinal, void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)precision_mode; (void)t2_buf; (void)dst_bf16; (void)num_elems;
  (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  if (precision_mode == kPrecisionBf16Exact) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if (precision_mode != kPrecisionMxFp8F32 && precision_mode != kPrecisionCompStorageBf16Math) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const int32_t min_cc = (precision_mode == kPrecisionMxFp8F32) ? 120 : 89;
  const int32_t st = check_opt_in_arch(precision_mode, precision_mode, min_cc, device_ordinal);
  if (st != AFM_PF_OK) return st;
  if (!t2_buf || !dst_bf16 || num_elems == 0ULL || (num_elems & 31ULL) != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(t2_buf, 16u) || !ptr_aligned(dst_bf16, 16u)) return AFM_PF_ERR_INVALID_ARG;
  if (num_elems > (UINT64_MAX >> 1)) return AFM_PF_ERR_OVERFLOW;
  const uint64_t t2_bytes = t2_gate_inplace_total_bytes(num_elems);
  if (byte_ranges_overlap(t2_buf, t2_bytes, dst_bf16, num_elems * 2ULL)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
  const uint64_t num_blk32 = num_elems >> 5;
  const unsigned grid = static_cast<unsigned>((num_blk32 + 255ULL) >> 8);
  pf_t2_gate_read_inplace_e4m3_to_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      t2_buf, static_cast<bf*>(dst_bf16), num_elems, num_blk32);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_fp8_f16_trimul_contraction(
    int32_t precision_mode, int32_t c_mid,
    const Fp8F16TriMulCtrParams& p, int32_t device_ordinal, void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)precision_mode; (void)c_mid; (void)p; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t st = check_opt_in_arch(precision_mode, kPrecisionFp8F16, 89, device_ordinal);
  if (st != AFM_PF_OK) return st;
  if (!is_valid_cz_64(c_mid)) return AFM_PF_ERR_INVALID_ARG;
  if (p.L == 0u || p.L > AFM_PF_MAX_L || p.Lp64 < pad_np32(p.L) || (p.Lp64 & 31u) != 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.a_q || !p.b_q || !p.s_a_row || !p.s_b_row || !p.out_bf16) return AFM_PF_ERR_INVALID_ARG;
  if (!ptr_aligned(p.a_q, 16u) || !ptr_aligned(p.b_q, 16u) ||
      !ptr_aligned(p.s_a_row, 4u) || !ptr_aligned(p.s_b_row, 4u)) return AFM_PF_ERR_INVALID_ARG;
#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
  const dim3 grid((p.L + 63u) >> 6, (p.L + 63u) >> 6, static_cast<unsigned>(c_mid));
  constexpr size_t kSmem = static_cast<size_t>(Fp8F16TriMulCtrSmemBytes::kTotal);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  pf_fp8_f16_trimul_contraction_kernel<128><<<grid, 256, kSmem, stream>>>(
      p.a_q, p.b_q, p.s_a_row, p.s_b_row,
      static_cast<const bf*>(p.residual_bf16), static_cast<bf*>(p.out_bf16),
      p.L, p.Lp64);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_fp8_f16_pair_swiglu(
    int32_t precision_mode, int32_t c_z,
    const Fp8F16PairSwiGluParams& p, int32_t device_ordinal, void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)precision_mode; (void)c_z; (void)p; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t st = check_opt_in_arch(precision_mode, kPrecisionFp8F16, 89, device_ordinal);
  if (st != AFM_PF_OK) return st;
  if (!is_valid_cz_64(c_z)) return AFM_PF_ERR_INVALID_ARG;
  if (p.num_tokens == 0u || p.H == 0u || (p.H & 63u) != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (!validate_norm(p.norm_kind, p.norm_has_scale, p.norm_has_offset, p.eps)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.z_in || !p.w_a_q || !p.w_b_q || !p.w_out_q ||
      !p.sw_a || !p.sw_b || !p.sw_out || !p.z_out) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(p.z_in, 16u) || !ptr_aligned(p.w_a_q, 16u) ||
      !ptr_aligned(p.w_b_q, 16u) || !ptr_aligned(p.w_out_q, 16u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  #define LAUNCH_F16_SW(CZ) do { \
    constexpr uint32_t kBM = static_cast<uint32_t>(Fp8F16SwiGluSmemBytes<CZ>::kBM); \
    constexpr size_t kSmem = static_cast<size_t>(Fp8F16SwiGluSmemBytes<CZ>::kTotal); \
    const unsigned grid = (p.num_tokens + kBM - 1u) / kBM; \
    pf_fp8_f16_pair_swiglu_kernel<CZ><<<grid, 256, kSmem, stream>>>( \
        static_cast<const bf*>(p.z_in), p.ln_s, p.ln_b, \
        p.w_a_q, p.w_b_q, p.w_out_q, p.sw_a, p.sw_b, p.sw_out, \
        static_cast<bf*>(p.z_out), p.num_tokens, p.H, \
        p.norm_kind, p.norm_has_scale, p.norm_has_offset, p.add_res, p.eps); \
  } while (0)
  switch (c_z) {
    case 64:  LAUNCH_F16_SW(64); break;
    case 128: LAUNCH_F16_SW(128); break;
    case 192: LAUNCH_F16_SW(192); break;
    case 256: LAUNCH_F16_SW(256); break;
    case 320: LAUNCH_F16_SW(320); break;
    case 384: LAUNCH_F16_SW(384); break;
    case 448: LAUNCH_F16_SW(448); break;
    case 512: LAUNCH_F16_SW(512); break;
    default: return AFM_PF_ERR_INVALID_ARG;
  }
  #undef LAUNCH_F16_SW
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_pack_bf16_to_mxfp8_hbm(
    int32_t precision_mode, const void* src_bf16,
    uint8_t* dst_e4m3, uint8_t* dst_ue8m0, uint64_t num_elems,
    int32_t device_ordinal, void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)precision_mode; (void)src_bf16; (void)dst_e4m3; (void)dst_ue8m0;
  (void)num_elems; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t st = check_opt_in_arch(
      precision_mode, kPrecisionCompStorageBf16Math, 89, device_ordinal);
  if (st != AFM_PF_OK) return st;
  if (!src_bf16 || !dst_e4m3 || !dst_ue8m0 || num_elems == 0ULL || (num_elems & 31ULL) != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(src_bf16, 16u) || !ptr_aligned(dst_e4m3, 8u)) return AFM_PF_ERR_INVALID_ARG;
#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
  const uint64_t num_blk32 = num_elems >> 5;
  const unsigned grid = static_cast<unsigned>((num_blk32 + 63ULL) >> 6);
  pf_pack_bf16_to_mxfp8_hbm_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(src_bf16), dst_e4m3, dst_ue8m0, num_blk32);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_unpack_mxfp8_hbm_to_bf16(
    int32_t precision_mode, const uint8_t* src_e4m3, const uint8_t* src_ue8m0,
    void* dst_bf16, uint64_t num_elems,
    int32_t device_ordinal, void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)precision_mode; (void)src_e4m3; (void)src_ue8m0; (void)dst_bf16;
  (void)num_elems; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t st = check_opt_in_arch(
      precision_mode, kPrecisionCompStorageBf16Math, 89, device_ordinal);
  if (st != AFM_PF_OK) return st;
  if (!src_e4m3 || !src_ue8m0 || !dst_bf16 || num_elems == 0ULL || (num_elems & 31ULL) != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(src_e4m3, 16u) || !ptr_aligned(dst_bf16, 16u)) return AFM_PF_ERR_INVALID_ARG;
#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89))
  const uint64_t num_blk32 = num_elems >> 5;
  const unsigned grid = static_cast<unsigned>((num_blk32 + 255ULL) >> 8);
  pf_unpack_mxfp8_hbm_to_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      src_e4m3, src_ue8m0, static_cast<bf*>(dst_bf16), num_blk32);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

}  // namespace ariax_formers::pf::mxfp8
