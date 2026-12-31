// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave-2 (W2-MEGA-MXFP8) Translation Unit for Blackwell sm_120a Pairformer
// Cross-Sublayer Megafusion launchers:
//   - ariax_formers::pf::megafuse::launch_seam1_tm_out_k3_to_tm_in_k1
//   - ariax_formers::pf::megafuse::launch_seam25_swiglu_dual_emit
//   - ariax_formers::pf::megafuse::launch_pair_trans_wide_sm120a
//
// Invariants:
//   - 100% capture-safe (CMDBUF=1): zero cudaMalloc/cudaFree/cudaDeviceSynchronize/getenv.
//   - All kernels fit <= 48 KiB SMEM -> zero cudaFuncSetAttribute required.
//   - Returns AFM_PF_ERR_UNSUPPORTED_ARCH on non-Blackwell (< sm_120a) GPUs or
//     when compiled without CUDA / TC2_ARCH_ID < 120.

#include "pairformer_megafuse_sm120a.cuh"
#include "../../engine/pairformer_engine.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>

namespace ariax_formers::pf::megafuse {
namespace {

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

inline bool ptr_aligned(const void* p, uintptr_t align) noexcept {
  return p == nullptr || ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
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

inline int32_t check_blackwell_sm120(int32_t dev) noexcept {
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 120)
  (void)dev;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  int d = dev;
  if (d < 0) {
    if (cudaGetDevice(&d) != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  const int32_t cc = cached_device_cc(d);
  if (cc < 0) return AFM_PF_ERR_CUDA;
  return (cc >= 120) ? AFM_PF_OK : AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
}

inline bool validate_norm(uint8_t kind, uint8_t has_scale, uint8_t has_offset, float eps) noexcept {
  if (kind > AFM_PF_NORM_IDENTITY) return false;
  if (has_scale > 1u || has_offset > 1u) return false;
  if (kind == AFM_PF_NORM_RMS && has_offset != 0u) return false;
  if (kind == AFM_PF_NORM_IDENTITY && (has_scale != 0u || has_offset != 0u)) return false;
  return std::isfinite(eps) && eps > 0.0f;
}

#endif  // TC2_HAS_CUDA || __CUDACC__

}  // namespace

int32_t launch_seam1_tm_out_k3_to_tm_in_k1(
    int32_t c_z,
    const Seam1LaunchParams& p,
    int32_t device_ordinal,
    void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)c_z; (void)p; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t arch_st = check_blackwell_sm120(device_ordinal);
  if (arch_st != AFM_PF_OK) return arch_st;
  const bool cz_ok = (c_z == 128 || c_z == 256 || c_z == 320 || c_z == 384 || c_z == 448 || c_z == 512);
  if (!cz_ok) return AFM_PF_ERR_INVALID_ARG;
  if (p.L == 0u || p.L > AFM_PF_MAX_L || p.Ls < p.L || (p.Ls & 7u) != 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.C_mid_out == 0u || p.C_mid_out > static_cast<uint32_t>(c_z) || (p.C_mid_out & 31u) != 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.C_mid_in == 0u || (p.C_mid_in & 63u) != 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.preserve_invalid > 1u) return AFM_PF_ERR_INVALID_ARG;
  if (!validate_norm(p.norm_kind_out, p.norm_has_scale_out, p.norm_has_offset_out, p.eps_out) ||
      !validate_norm(p.norm_kind_in, p.norm_has_scale_in, p.norm_has_offset_in, p.eps_in_prev) ||
      !validate_norm(p.norm_kind_in, p.norm_has_scale_in, p.norm_has_offset_in, p.eps_in_next)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.ctr_out || !p.z_in || !p.w_op || !p.w_og ||
      !p.w_lp || !p.w_lg || !p.w_rp || !p.w_rg ||
      !p.out_a_planes || !p.out_b_planes) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if ((p.keep_u8 == nullptr) != (p.kr_ptr == nullptr)) return AFM_PF_ERR_INVALID_ARG;
  if (!ptr_aligned(p.z_in, 16u) || !ptr_aligned(p.z_mid_out, 16u) ||
      !ptr_aligned(p.w_op, 16u) || !ptr_aligned(p.w_og, 16u) ||
      !ptr_aligned(p.w_lp, 16u) || !ptr_aligned(p.w_lg, 16u) ||
      !ptr_aligned(p.w_rp, 16u) || !ptr_aligned(p.w_rg, 16u) ||
      !ptr_aligned(p.b_op, 8u) || !ptr_aligned(p.b_og, 8u) ||
      !ptr_aligned(p.b_lp, 8u) || !ptr_aligned(p.b_lg, 8u) ||
      !ptr_aligned(p.b_rp, 8u) || !ptr_aligned(p.b_rg, 8u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
  const dim3 grid((p.L + static_cast<uint32_t>(kSeamBm) - 1u) / static_cast<uint32_t>(kSeamBm),
                  p.L, 1u);
  const FastDiv fdL = FastDiv::make(p.L);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  if (c_z == 128) {
    constexpr size_t kSmem = static_cast<size_t>(Seam1SmemBytes<128>::kTotal);
    pf_seam1_tm_out_k3_to_tm_in_k1_kernel<128><<<grid, 256, kSmem, stream>>>(
        static_cast<const bf*>(p.ctr_out), static_cast<const bf*>(p.z_in),
        p.ln_out_s, p.ln_out_b, p.ln_in_prev_s, p.ln_in_prev_b,
        static_cast<const bf*>(p.w_op), static_cast<const bf*>(p.w_og), p.b_op, p.b_og,
        p.seq_mask_u8, p.pair_mask_2d, p.keep_u8, p.kr_ptr,
        static_cast<bf*>(p.z_mid_out),
        p.ln_in_next_s, p.ln_in_next_b,
        static_cast<const bf*>(p.w_lp), static_cast<const bf*>(p.w_lg),
        static_cast<const bf*>(p.w_rp), static_cast<const bf*>(p.w_rg),
        p.b_lp, p.b_lg, p.b_rp, p.b_rg,
        static_cast<bf*>(p.out_a_planes), static_cast<bf*>(p.out_b_planes),
        p.tm_in_ln_stats_out,
        p.L, p.Ls, p.C_mid_out, p.C_mid_in,
        p.norm_kind_out, p.norm_has_scale_out, p.norm_has_offset_out,
        p.norm_kind_in, p.norm_has_scale_in, p.norm_has_offset_in,
        p.add_res, p.transpose_in_planes, p.preserve_invalid,
        p.eps_out, p.eps_in_prev, p.eps_in_next, fdL);
  } else if (c_z == 256) {
    constexpr size_t kSmem = static_cast<size_t>(Seam1SmemBytes<256>::kTotal);
    pf_seam1_tm_out_k3_to_tm_in_k1_kernel<256><<<grid, 256, kSmem, stream>>>(
        static_cast<const bf*>(p.ctr_out), static_cast<const bf*>(p.z_in),
        p.ln_out_s, p.ln_out_b, p.ln_in_prev_s, p.ln_in_prev_b,
        static_cast<const bf*>(p.w_op), static_cast<const bf*>(p.w_og), p.b_op, p.b_og,
        p.seq_mask_u8, p.pair_mask_2d, p.keep_u8, p.kr_ptr,
        static_cast<bf*>(p.z_mid_out),
        p.ln_in_next_s, p.ln_in_next_b,
        static_cast<const bf*>(p.w_lp), static_cast<const bf*>(p.w_lg),
        static_cast<const bf*>(p.w_rp), static_cast<const bf*>(p.w_rg),
        p.b_lp, p.b_lg, p.b_rp, p.b_rg,
        static_cast<bf*>(p.out_a_planes), static_cast<bf*>(p.out_b_planes),
        p.tm_in_ln_stats_out,
        p.L, p.Ls, p.C_mid_out, p.C_mid_in,
        p.norm_kind_out, p.norm_has_scale_out, p.norm_has_offset_out,
        p.norm_kind_in, p.norm_has_scale_in, p.norm_has_offset_in,
        p.add_res, p.transpose_in_planes, p.preserve_invalid,
        p.eps_out, p.eps_in_prev, p.eps_in_next, fdL);
  } else {
    if (p.keep_u8 != nullptr || p.tm_in_ln_stats_out != nullptr || p.preserve_invalid != 0u) {
      return AFM_PF_ERR_UNSUPPORTED;
    }
    const dim3 grid_w((p.L + static_cast<uint32_t>(kSeamWideBm) - 1u) / static_cast<uint32_t>(kSeamWideBm),
                      p.L, 1u);
#define AFM_DISPATCH_SEAM1_WIDE(CZ_VAL)                                                         \
  do {                                                                                          \
    constexpr size_t kSmemW = static_cast<size_t>(Seam1WideSmemBytes<CZ_VAL>::kTotal);          \
    pf_seam1_tm_out_k3_to_tm_in_k1_wide_kernel<CZ_VAL><<<grid_w, 128, kSmemW, stream>>>(        \
        static_cast<const bf*>(p.ctr_out), static_cast<const bf*>(p.z_in),                      \
        p.ln_out_s, p.ln_out_b, p.ln_in_prev_s, p.ln_in_prev_b,                                 \
        static_cast<const bf*>(p.w_op), static_cast<const bf*>(p.w_og), p.b_op, p.b_og,         \
        p.seq_mask_u8, p.pair_mask_2d, static_cast<bf*>(p.z_mid_out),                           \
        p.ln_in_next_s, p.ln_in_next_b,                                                         \
        static_cast<const bf*>(p.w_lp), static_cast<const bf*>(p.w_lg),                         \
        static_cast<const bf*>(p.w_rp), static_cast<const bf*>(p.w_rg),                         \
        p.b_lp, p.b_lg, p.b_rp, p.b_rg,                                                         \
        static_cast<bf*>(p.out_a_planes), static_cast<bf*>(p.out_b_planes),                     \
        p.L, p.Ls, p.C_mid_out, p.C_mid_in,                                                     \
        p.norm_kind_out, p.norm_has_scale_out, p.norm_has_offset_out,                           \
        p.norm_kind_in, p.norm_has_scale_in, p.norm_has_offset_in,                              \
        p.add_res, p.transpose_in_planes, p.eps_out, p.eps_in_prev, p.eps_in_next);             \
  } while (0)
    switch (c_z) {
      case 320: AFM_DISPATCH_SEAM1_WIDE(320); break;
      case 384: AFM_DISPATCH_SEAM1_WIDE(384); break;
      case 448: AFM_DISPATCH_SEAM1_WIDE(448); break;
      case 512: AFM_DISPATCH_SEAM1_WIDE(512); break;
      default: return AFM_PF_ERR_INVALID_ARG;
    }
#undef AFM_DISPATCH_SEAM1_WIDE
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_seam25_swiglu_dual_emit(
    int32_t c_z,
    const Seam25LaunchParams& p,
    int32_t device_ordinal,
    void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)c_z; (void)p; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t arch_st = check_blackwell_sm120(device_ordinal);
  if (arch_st != AFM_PF_OK) return arch_st;
  if (c_z != 128 && c_z != 256) return AFM_PF_ERR_INVALID_ARG;
  if (p.L == 0u || p.L > AFM_PF_MAX_L) return AFM_PF_ERR_INVALID_ARG;
  if (p.H == 0u || (p.H & 63u) != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (p.H_s > 64u) return AFM_PF_ERR_INVALID_ARG;
  if (!validate_norm(p.norm_pt_kind, p.norm_pt_scale, p.norm_pt_offset, p.eps_pt) ||
      !validate_norm(p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.z_in || !p.w_a || !p.w_b || !p.w_out) return AFM_PF_ERR_INVALID_ARG;
  if (p.pair_bias_out && p.H_s > 0u && !p.z_proj_w) return AFM_PF_ERR_INVALID_ARG;
  if (!ptr_aligned(p.z_in, 16u) || !ptr_aligned(p.z_out, 16u) ||
      !ptr_aligned(p.w_a, 16u) || !ptr_aligned(p.w_b, 16u) ||
      !ptr_aligned(p.w_out, 16u) || !ptr_aligned(p.z_proj_w, 16u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
  const uint64_t total_pairs = static_cast<uint64_t>(p.L) * static_cast<uint64_t>(p.L);
  const FastDiv fdL = FastDiv::make(p.L);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  if (c_z == 128) {
    // W8-B: Route C_z=128 Seam 2.5 to BM=64, BH=32, kKW=64 + coalesced uint4 bias emit
    // (2x fewer CTAs, 2x fewer weight reads, 100% threads active in LN, 46,080 B SMEM).
    const dim3 grid64(
        static_cast<unsigned>((total_pairs + static_cast<uint64_t>(kSeamBm64) - 1ULL) /
                              static_cast<uint64_t>(kSeamBm64)),
        1u, 1u);
    if (p.H_s <= 32u) {
      constexpr size_t kSmem = static_cast<size_t>(Seam25Bm64SmemBytes<128, 32>::kTotal);
      pf_seam25_swiglu_dual_emit_c128_bm64_kernel<32><<<grid64, 256, kSmem, stream>>>(
          static_cast<const bf*>(p.z_in), p.pt_ln_s, p.pt_ln_b,
          static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b),
          static_cast<const bf*>(p.w_out),
          p.apb_ln_z_s, p.apb_ln_z_b, static_cast<const bf*>(p.z_proj_w),
          p.seq_mask_u8, p.pair_mask_2d,
          static_cast<bf*>(p.z_out), static_cast<bf*>(p.pair_bias_out),
          p.pt_ln_stats_out,
          p.L, p.H, p.H_s,
          p.norm_pt_kind, p.norm_pt_scale, p.norm_pt_offset,
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset,
          p.add_res, p.eps_pt, p.eps_z, fdL);
    } else {
      constexpr size_t kSmem = static_cast<size_t>(Seam25Bm64SmemBytes<128, 64>::kTotal);
      pf_seam25_swiglu_dual_emit_c128_bm64_kernel<64><<<grid64, 256, kSmem, stream>>>(
          static_cast<const bf*>(p.z_in), p.pt_ln_s, p.pt_ln_b,
          static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b),
          static_cast<const bf*>(p.w_out),
          p.apb_ln_z_s, p.apb_ln_z_b, static_cast<const bf*>(p.z_proj_w),
          p.seq_mask_u8, p.pair_mask_2d,
          static_cast<bf*>(p.z_out), static_cast<bf*>(p.pair_bias_out),
          p.pt_ln_stats_out,
          p.L, p.H, p.H_s,
          p.norm_pt_kind, p.norm_pt_scale, p.norm_pt_offset,
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset,
          p.add_res, p.eps_pt, p.eps_z, fdL);
    }
  } else {
    const dim3 grid(
        static_cast<unsigned>((total_pairs + static_cast<uint64_t>(kSeamBm) - 1ULL) /
                              static_cast<uint64_t>(kSeamBm)),
        1u, 1u);
    if (p.H_s <= 32u) {
      constexpr size_t kSmem = static_cast<size_t>(Seam25SmemBytes<256, 32>::kTotal);
      pf_seam25_swiglu_dual_emit_kernel<256, 32><<<grid, 256, kSmem, stream>>>(
          static_cast<const bf*>(p.z_in), p.pt_ln_s, p.pt_ln_b,
          static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b),
          static_cast<const bf*>(p.w_out),
          p.apb_ln_z_s, p.apb_ln_z_b, static_cast<const bf*>(p.z_proj_w),
          p.seq_mask_u8, p.pair_mask_2d,
          static_cast<bf*>(p.z_out), static_cast<bf*>(p.pair_bias_out),
          p.pt_ln_stats_out,
          p.L, p.H, p.H_s,
          p.norm_pt_kind, p.norm_pt_scale, p.norm_pt_offset,
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset,
          p.add_res, p.eps_pt, p.eps_z, fdL);
    } else {
      constexpr size_t kSmem = static_cast<size_t>(Seam25SmemBytes<256, 64>::kTotal);
      pf_seam25_swiglu_dual_emit_kernel<256, 64><<<grid, 256, kSmem, stream>>>(
          static_cast<const bf*>(p.z_in), p.pt_ln_s, p.pt_ln_b,
          static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b),
          static_cast<const bf*>(p.w_out),
          p.apb_ln_z_s, p.apb_ln_z_b, static_cast<const bf*>(p.z_proj_w),
          p.seq_mask_u8, p.pair_mask_2d,
          static_cast<bf*>(p.z_out), static_cast<bf*>(p.pair_bias_out),
          p.pt_ln_stats_out,
          p.L, p.H, p.H_s,
          p.norm_pt_kind, p.norm_pt_scale, p.norm_pt_offset,
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset,
          p.add_res, p.eps_pt, p.eps_z, fdL);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_pair_trans_wide_sm120a(
    int32_t c_z,
    const PairTransWideParams& p,
    int32_t device_ordinal,
    void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)c_z; (void)p; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t arch_st = check_blackwell_sm120(device_ordinal);
  if (arch_st != AFM_PF_OK) return arch_st;
  if (c_z < 256 || c_z > 512 || (c_z & 63) != 0) return AFM_PF_ERR_INVALID_ARG;
  if (p.num_tokens == 0ULL) return AFM_PF_OK;
  if (p.H == 0u || (p.H & 63u) != 0u || p.is_swiglu > 1u || p.add_res > 1u ||
      p.preserve_invalid > 1u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!validate_norm(p.norm_kind, p.norm_has_scale, p.norm_has_offset, p.eps)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if ((p.seq_mask_u8 || p.pair_mask_2d) &&
      (p.L == 0u || p.L > AFM_PF_MAX_L || p.num_tokens > static_cast<uint64_t>(p.L) * p.L)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.z_in || !p.z_out || !p.w_a || !p.w_out) return AFM_PF_ERR_INVALID_ARG;
  if (p.is_swiglu && !p.w_b) return AFM_PF_ERR_INVALID_ARG;
  if (!ptr_aligned(p.z_in, 16u) || !ptr_aligned(p.z_out, 16u) ||
      !ptr_aligned(p.w_a, 16u) || !ptr_aligned(p.w_b, 16u) ||
      !ptr_aligned(p.w_out, 16u) || !ptr_aligned(p.b_1, 8u) || !ptr_aligned(p.b_2, 8u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
  const FastDiv fdL = FastDiv::make(p.L > 0u ? p.L : 1u);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);

  // W8-B: Launch exact BM=32 grid ceil(T/32) with exact WidePairTransBm32SmemBytes<C_Z>
  // (<= 28,960 B, ZERO dead odd CTAs, ZERO wasted SMEM) for C_Z in {320, 384, 448, 512}!
  if (c_z >= 320) {
    const uint64_t blocks32_u64 = (p.num_tokens + static_cast<uint64_t>(kWidePtBm32) - 1ULL) /
                                  static_cast<uint64_t>(kWidePtBm32);
    if (blocks32_u64 > 0x7fffffffULL) return AFM_PF_ERR_INVALID_ARG;
    const unsigned grid32 = static_cast<unsigned>(blocks32_u64);
#define AFM_DISPATCH_WIDE_PT_BM32_TU(CZ_VAL)                                                    \
  do {                                                                                          \
    constexpr size_t kSmem = static_cast<size_t>(WidePairTransBm32SmemBytes<CZ_VAL>::kTotal);   \
    if (p.is_swiglu) {                                                                          \
      pf_pair_trans_wide_bm32_k32_sm120a_kernel<CZ_VAL, true><<<grid32, 256, kSmem, stream>>>(  \
          static_cast<const bf*>(p.z_in), p.ln_s, p.ln_b,                                       \
          static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b), p.b_1,                  \
          static_cast<const bf*>(p.w_out), p.b_2,                                               \
          p.seq_mask_u8, p.pair_mask_2d, static_cast<bf*>(p.z_out), p.ln_stats_out,             \
          p.num_tokens, p.L, p.H, p.norm_kind, p.norm_has_scale, p.norm_has_offset,             \
          p.add_res, p.preserve_invalid, p.eps, fdL);                                         \
    } else {                                                                                    \
      pf_pair_trans_wide_bm32_k32_sm120a_kernel<CZ_VAL, false><<<grid32, 256, kSmem, stream>>>( \
          static_cast<const bf*>(p.z_in), p.ln_s, p.ln_b,                                       \
          static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b), p.b_1,                  \
          static_cast<const bf*>(p.w_out), p.b_2,                                               \
          p.seq_mask_u8, p.pair_mask_2d, static_cast<bf*>(p.z_out), p.ln_stats_out,             \
          p.num_tokens, p.L, p.H, p.norm_kind, p.norm_has_scale, p.norm_has_offset,             \
          p.add_res, p.preserve_invalid, p.eps, fdL);                                         \
    }                                                                                           \
  } while (0)
    switch (c_z) {
      case 320: AFM_DISPATCH_WIDE_PT_BM32_TU(320); break;
      case 384: AFM_DISPATCH_WIDE_PT_BM32_TU(384); break;
      case 448: AFM_DISPATCH_WIDE_PT_BM32_TU(448); break;
      case 512: AFM_DISPATCH_WIDE_PT_BM32_TU(512); break;
      default: return AFM_PF_ERR_INVALID_ARG;
    }
#undef AFM_DISPATCH_WIDE_PT_BM32_TU
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  // c_z == 256 keeps BM=16 path with exact WidePairTransSmemBytes<256>.
  const uint64_t blocks16_u64 = (p.num_tokens + static_cast<uint64_t>(kWidePtBm) - 1ULL) /
                                static_cast<uint64_t>(kWidePtBm);
  if (blocks16_u64 > 0x7fffffffULL) return AFM_PF_ERR_INVALID_ARG;
  const unsigned grid16 = static_cast<unsigned>(blocks16_u64);
  constexpr size_t kSmem256 = static_cast<size_t>(WidePairTransSmemBytes<256>::kTotal);
  if (p.is_swiglu) {
    pf_pair_trans_wide_sm120a_kernel<256, true><<<grid16, 256, kSmem256, stream>>>(
        static_cast<const bf*>(p.z_in), p.ln_s, p.ln_b,
        static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b), p.b_1,
        static_cast<const bf*>(p.w_out), p.b_2,
        p.seq_mask_u8, p.pair_mask_2d, static_cast<bf*>(p.z_out), p.ln_stats_out,
        p.num_tokens, p.L, p.H, p.norm_kind, p.norm_has_scale, p.norm_has_offset,
        p.add_res, p.preserve_invalid, p.eps, fdL);
  } else {
    pf_pair_trans_wide_sm120a_kernel<256, false><<<grid16, 256, kSmem256, stream>>>(
        static_cast<const bf*>(p.z_in), p.ln_s, p.ln_b,
        static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b), p.b_1,
        static_cast<const bf*>(p.w_out), p.b_2,
        p.seq_mask_u8, p.pair_mask_2d, static_cast<bf*>(p.z_out), p.ln_stats_out,
        p.num_tokens, p.L, p.H, p.norm_kind, p.norm_has_scale, p.norm_has_offset,
        p.add_res, p.preserve_invalid, p.eps, fdL);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

int32_t launch_seam_tmin_k3_to_pt_sm120a(
    int32_t c_z,
    const SeamTmInPtLaunchParams& p,
    int32_t device_ordinal,
    void* stream_v) noexcept {
#if !(defined(TC2_HAS_CUDA) || defined(__CUDACC__))
  (void)c_z; (void)p; (void)device_ordinal; (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const int32_t arch_st = check_blackwell_sm120(device_ordinal);
  if (arch_st != AFM_PF_OK) return arch_st;
  if (c_z != 256) return AFM_PF_ERR_UNSUPPORTED;
  if (p.L == 0u || p.L > AFM_PF_MAX_L || p.Ls < p.L || (p.Ls & 7u) != 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.C_mid_in == 0u || p.C_mid_in > 256u || (p.C_mid_in & 31u) != 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.H == 0u || (p.H & 63u) != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (!validate_norm(p.norm_kind_pair, p.norm_has_scale_pair, p.norm_has_offset_pair, p.eps_pair)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!p.ctr_out || !p.z_mid1_in || !p.w_op || !p.w_og || !p.w_a || !p.w_b || !p.w_out || !p.z_out) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(p.z_mid1_in, 16u) || !ptr_aligned(p.z_out, 16u) ||
      !ptr_aligned(p.w_op, 16u) || !ptr_aligned(p.w_og, 16u) ||
      !ptr_aligned(p.w_a, 16u) || !ptr_aligned(p.w_b, 16u) || !ptr_aligned(p.w_out, 16u) ||
      !ptr_aligned(p.b_op, 8u) || !ptr_aligned(p.b_og, 8u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
#if defined(__CUDACC__) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
  const dim3 grid((p.L + static_cast<uint32_t>(kSeamWideBm) - 1u) / static_cast<uint32_t>(kSeamWideBm),
                  p.L, 1u);
  constexpr size_t kSmem = static_cast<size_t>(SeamTmInPtSmemBytes<256>::kTotal);
  pf_seam_tmin_k3_to_pt_kernel<256><<<grid, 128, kSmem, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(p.ctr_out), static_cast<const bf*>(p.z_mid1_in),
      p.tm_ln_out_s, p.tm_ln_out_b, p.tm_ln_in_s, p.tm_ln_in_b,
      static_cast<const bf*>(p.w_op), static_cast<const bf*>(p.w_og), p.b_op, p.b_og,
      p.pt_ln_s, p.pt_ln_b,
      static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b), static_cast<const bf*>(p.w_out),
      p.seq_mask_u8, p.pair_mask_2d, static_cast<bf*>(p.z_out),
      p.L, p.Ls, p.C_mid_in, p.H,
      p.norm_kind_pair, p.norm_has_scale_pair, p.norm_has_offset_pair,
      p.add_res, p.eps_pair);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)stream_v;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
#endif
}

}  // namespace ariax_formers::pf::megafuse

namespace ariax_formers::pf {

int32_t pf_seam_tmin_k3_to_pt_backend(
    const PfSeamTmInPtArgs& a, int dev, void* stream) noexcept {
  megafuse::SeamTmInPtLaunchParams lp{};
  lp.L = a.L;
  lp.Ls = a.Ls;
  lp.C_mid_in = a.C_mid_in;
  lp.H = a.H;
  lp.norm_kind_pair = a.norm_kind_pair;
  lp.norm_has_scale_pair = a.norm_has_scale_pair;
  lp.norm_has_offset_pair = a.norm_has_offset_pair;
  lp.add_res = a.add_res;
  lp.eps_pair = a.eps_pair;
  lp.ctr_out = a.ctr_out;
  lp.z_mid1_in = a.z_mid1_in;
  lp.tm_ln_out_s = a.tm_ln_out_s;
  lp.tm_ln_out_b = a.tm_ln_out_b;
  lp.tm_ln_in_s = a.tm_ln_in_s;
  lp.tm_ln_in_b = a.tm_ln_in_b;
  lp.w_op = a.w_op;
  lp.w_og = a.w_og;
  lp.b_op = a.b_op;
  lp.b_og = a.b_og;
  lp.pt_ln_s = a.pt_ln_s;
  lp.pt_ln_b = a.pt_ln_b;
  lp.w_a = a.w_a;
  lp.w_b = a.w_b;
  lp.w_out = a.w_out;
  lp.seq_mask_u8 = a.seq_mask_u8;
  lp.pair_mask_2d = a.pair_mask_2d;
  lp.z_out = a.z_out;
  return megafuse::launch_seam_tmin_k3_to_pt_sm120a(
      static_cast<int32_t>(a.C_z), lp, dev, stream);
}

}  // namespace ariax_formers::pf
