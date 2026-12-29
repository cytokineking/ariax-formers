// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0
//
// Standalone isolated device TU for W10C Hopper sm_90a TMA-3D WGMMA
// TriMul K2 forward & Joint dA+dB 16-ch L2-reuse grouped B2 backward contractions.
// Exports hidden internal extern "C" hooks (local inside sealed libtc2_trunk_*.so
// via tc2_trunk.ver). Opt-out via TC2_TRUNK_SM90_TM_K2_TMA=0 (DEFAULT-ON).
// Integration note: production dispatch wiring in trimul_sm90a_cluster4_tu.cu,
// pair_cross_fuse_sm90a_tu.cu, and evoformer_48.cpp is owned by W10C-PLANNER-WIRE.
#include "afm_env.hpp"
#include "trimul_sm90a_k2_tma.cuh"
#include "trimul_sm90a_k2_tma_v3.cuh"
#include "trimul_sm90a_tiled64.cuh"
#include "../../core/tc2_l2_pdl.cuh"

#include <cmath>
#include <cstdlib>

namespace tc2_tm_k2_tma_sm90 {
namespace {

// V4 production tile configs (tuned on 700 W H100 SXM5).
using Cfg128 = WsCfg<128, 4, 2>;     // 193 KiB
using Cfg128S5 = WsCfg<128, 5, 2>;   // 225 KiB (W14-2 V3 wins L=257..383 K2/B2)
using Cfg256 = WsCfg<256, 4, 1>;     // 225 KiB (wins K2 L>=384 & B2 most shapes)
using Cfg256S3 = WsCfg<256, 3, 2>;   // 209 KiB (wins B2 L=700..959 non-64-aligned & K2@800 outg)

inline bool env_tm_b2_v2_enabled() noexcept {
  static const bool enabled = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_SM90_TM_B2_V2");
    if (!v || !v[0]) return true;
    return !(v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
}

inline bool env_tm_k2b2_v3_enabled() noexcept {
  static const bool enabled = []() noexcept {
    if (!env_tm_b2_v2_enabled()) return false;
    const char* v = ariax_formers::afm_getenv("AFM_SM90_TM_K2B2_V3", "TC2_TRUNK_SM90_TM_K2B2_V3");
    if (!v || !v[0]) return true;
    return !(v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
}

// Restores exact caller CUcontext (not just device ordinal, since cudaSetDevice binds
// the primary context) and fails closed if context/device queries or restore fail.
struct ContextRestoreGuard {
  CUcontext prev_ctx = nullptr;
  bool active = false;
  ContextRestoreGuard() noexcept = default;
  cudaError_t restore_now() noexcept {
    if (!active) return cudaSuccess;
    active = false;
    return (cu_ctx_set_current(prev_ctx) == CUDA_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
  }
  ~ContextRestoreGuard() noexcept {
    if (active) (void)cu_ctx_set_current(prev_ctx);
  }
  ContextRestoreGuard(const ContextRestoreGuard&) = delete;
  ContextRestoreGuard& operator=(const ContextRestoreGuard&) = delete;
};

inline cudaError_t warmup_impl(int dev) noexcept {
  ContextRestoreGuard guard;
  if (dev >= 0) {
    CUcontext cur_ctx = nullptr;
    if (cu_ctx_get_current(&cur_ctx) != CUDA_SUCCESS) return cudaErrorInvalidDevice;
    guard.prev_ctx = cur_ctx;
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess) return e;
    // Arm immediately after cudaSetDevice succeeds (no fallible post-switch query).
    guard.active = true;
  } else if (cudaGetDevice(&dev) != cudaSuccess) {
    return cudaErrorInvalidDevice;
  }
  cudaError_t e = cudaSuccess;
  if (!is_sm90_device(dev)) return guard.restore_now();

#define W_K2(TA, TB, BN, ST, DB, HM, HS, SE, PA, SC) \
  if ((e = ensure_smem(tm_k2_tma_ws_fwd<TA, TB, BN, ST, DB, HM, HS, SE, PA, SC>, WsCfg<BN, ST, DB>::SMEM)) != cudaSuccess) { \
    const cudaError_t re = guard.restore_now(); \
    return (re != cudaSuccess) ? re : e; \
  }
  W_K2(0, 0, 128, 4, 2, false, false, true, 0, 0);
  W_K2(0, 0, 128, 4, 2, false, true,  true, 0, 0);
  W_K2(0, 0, 128, 4, 2, true,  false, true, 0, 0);
  W_K2(0, 0, 128, 4, 2, true,  true,  true, 0, 0);
  W_K2(1, 1, 128, 4, 2, false, false, true, 0, 0);
  W_K2(1, 1, 128, 4, 2, false, true,  true, 0, 0);
  W_K2(1, 1, 128, 4, 2, true,  false, true, 0, 0);
  W_K2(1, 1, 128, 4, 2, true,  true,  true, 0, 0);

  W_K2(0, 0, 256, 4, 1, false, false, false, 0, 0);
  W_K2(0, 0, 256, 4, 1, false, true,  false, 0, 0);
  W_K2(0, 0, 256, 4, 1, true,  false, false, 0, 0);
  W_K2(0, 0, 256, 4, 1, true,  true,  false, 0, 0);
  W_K2(1, 1, 256, 4, 1, false, false, false, 0, 0);
  W_K2(1, 1, 256, 4, 1, false, true,  false, 0, 0);
  W_K2(1, 1, 256, 4, 1, true,  false, false, 0, 0);
  W_K2(1, 1, 256, 4, 1, true,  true,  false, 0, 0);
#undef W_K2

#define W_B2(OUTG, BN, ST, DB, HM, HS, SE, PD, SC, HN) \
  if ((e = ensure_smem(tm_b2_tma_ws_joint_dadb<OUTG, BN, ST, DB, HM, HS, SE, PD, SC, 16, HN>, WsCfg<BN, ST, DB>::SMEM)) != cudaSuccess) { \
    const cudaError_t re = guard.restore_now(); \
    return (re != cudaSuccess) ? re : e; \
  }
  W_B2(true,  256, 4, 1, false, false, false, 0, 1, false);
  W_B2(true,  256, 4, 1, false, true,  false, 0, 1, false);
  W_B2(true,  256, 4, 1, true,  false, false, 0, 1, false);
  W_B2(true,  256, 4, 1, true,  true,  false, 0, 1, false);
  W_B2(false, 256, 4, 1, false, false, false, 0, 1, false);
  W_B2(false, 256, 4, 1, false, true,  false, 0, 1, false);
  W_B2(false, 256, 4, 1, true,  false, false, 0, 1, false);
  W_B2(false, 256, 4, 1, true,  true,  false, 0, 1, false);

  W_B2(true,  128, 4, 2, false, false, true, 1, 1, false);
  W_B2(true,  128, 4, 2, false, true,  true, 1, 1, false);
  W_B2(true,  128, 4, 2, true,  false, true, 1, 1, false);
  W_B2(true,  128, 4, 2, true,  true,  true, 1, 1, false);
  W_B2(false, 128, 4, 2, false, false, true, 1, 1, false);
  W_B2(false, 128, 4, 2, false, true,  true, 1, 1, false);
  W_B2(false, 128, 4, 2, true,  false, true, 1, 1, false);
  W_B2(false, 128, 4, 2, true,  true,  true, 1, 1, false);

  // W13B-2 B2 V2 specializations (P128/P256, col/col_zig/lpt, HALF_N=true, BN=256 ST=3 DB=2)
  if (env_tm_b2_v2_enabled()) {
    W_B2(true,  256, 4, 1, false, false, false, 0, 4, true);
    W_B2(true,  256, 4, 1, false, true,  false, 0, 4, true);
    W_B2(true,  256, 4, 1, true,  false, false, 0, 4, true);
    W_B2(true,  256, 4, 1, true,  true,  false, 0, 4, true);
    W_B2(false, 256, 4, 1, false, false, false, 0, 4, true);
    W_B2(false, 256, 4, 1, false, true,  false, 0, 4, true);
    W_B2(false, 256, 4, 1, true,  false, false, 0, 4, true);
    W_B2(false, 256, 4, 1, true,  true,  false, 0, 4, true);

    W_B2(true,  256, 4, 1, false, false, false, 0, 5, true);
    W_B2(true,  256, 4, 1, false, true,  false, 0, 5, true);
    W_B2(true,  256, 4, 1, true,  false, false, 0, 5, true);
    W_B2(true,  256, 4, 1, true,  true,  false, 0, 5, true);
    W_B2(false, 256, 4, 1, false, false, false, 0, 5, true);
    W_B2(false, 256, 4, 1, false, true,  false, 0, 5, true);
    W_B2(false, 256, 4, 1, true,  false, false, 0, 5, true);
    W_B2(false, 256, 4, 1, true,  true,  false, 0, 5, true);

    W_B2(true,  256, 3, 2, false, false, false, 0, 4, true);
    W_B2(true,  256, 3, 2, false, true,  false, 0, 4, true);
    W_B2(true,  256, 3, 2, true,  false, false, 0, 4, true);
    W_B2(true,  256, 3, 2, true,  true,  false, 0, 4, true);
    W_B2(false, 256, 3, 2, false, false, false, 0, 4, true);
    W_B2(false, 256, 3, 2, false, true,  false, 0, 4, true);
    W_B2(false, 256, 3, 2, true,  false, false, 0, 4, true);
    W_B2(false, 256, 3, 2, true,  true,  false, 0, 4, true);

    W_B2(true,  256, 4, 1, false, false, false, 0, 1, true);
    W_B2(true,  256, 4, 1, false, true,  false, 0, 1, true);
    W_B2(true,  256, 4, 1, true,  false, false, 0, 1, true);
    W_B2(true,  256, 4, 1, true,  true,  false, 0, 1, true);

    W_B2(true,  128, 4, 2, false, false, true, 1, 4, false);
    W_B2(true,  128, 4, 2, false, true,  true, 1, 4, false);
    W_B2(true,  128, 4, 2, true,  false, true, 1, 4, false);
    W_B2(true,  128, 4, 2, true,  true,  true, 1, 4, false);
    W_B2(false, 128, 4, 2, false, false, true, 1, 4, false);
    W_B2(false, 128, 4, 2, false, true,  true, 1, 4, false);
    W_B2(false, 128, 4, 2, true,  false, true, 1, 4, false);
    W_B2(false, 128, 4, 2, true,  true,  true, 1, 4, false);
  }
#undef W_B2

  // W14-2 V3 specializations (0 B spills, 0 C7512; total warmed = 68 + 36 = 104 <= 128/ctx).
  if (env_tm_k2b2_v3_enabled()) {
#define W_K2V3(TA, TB, BN, ST, DB, HM, HS, SE, SC, HFM, HFN, QN) \
  if ((e = ensure_smem(tm_k2_tma_ws_fwd_v3<TA, TB, BN, ST, DB, HM, HS, SE, SC, HFM, HFN, QN>, WsCfg<BN, ST, DB>::SMEM)) != cudaSuccess) { \
    const cudaError_t re = guard.restore_now(); \
    return (re != cudaSuccess) ? re : e; \
  }
    W_K2V3(0, 0, 128, 5, 2, false, false, true,  5, true, false, true);
    W_K2V3(0, 0, 128, 5, 2, false, true,  true,  5, true, false, true);
    W_K2V3(0, 0, 128, 5, 2, true,  false, true,  5, true, false, true);
    W_K2V3(0, 0, 128, 5, 2, true,  true,  true,  5, true, false, true);
    W_K2V3(1, 1, 128, 5, 2, false, false, true,  4, true, false, true);
    W_K2V3(1, 1, 128, 5, 2, false, true,  true,  4, true, false, true);
    W_K2V3(1, 1, 128, 5, 2, true,  false, true,  4, true, false, true);
    W_K2V3(1, 1, 128, 5, 2, true,  true,  true,  4, true, false, true);

    W_K2V3(0, 0, 256, 4, 1, false, false, false, 5, true, true,  false);
    W_K2V3(0, 0, 256, 4, 1, false, true,  false, 5, true, true,  false);
    W_K2V3(0, 0, 256, 4, 1, true,  false, false, 5, true, true,  false);
    W_K2V3(0, 0, 256, 4, 1, true,  true,  false, 5, true, true,  false);
    W_K2V3(0, 0, 256, 3, 2, false, false, false, 4, true, true,  false);
    W_K2V3(0, 0, 256, 3, 2, false, true,  false, 4, true, true,  false);
    W_K2V3(0, 0, 256, 3, 2, true,  false, false, 4, true, true,  false);
    W_K2V3(0, 0, 256, 3, 2, true,  true,  false, 4, true, true,  false);
    W_K2V3(1, 1, 256, 4, 1, false, false, false, 4, true, true,  false);
    W_K2V3(1, 1, 256, 4, 1, false, true,  false, 4, true, true,  false);
    W_K2V3(1, 1, 256, 4, 1, true,  false, false, 4, true, true,  false);
    W_K2V3(1, 1, 256, 4, 1, true,  true,  false, 4, true, true,  false);
#undef W_K2V3

#define W_B2V3(OUTG, BN, ST, DB, HM, HS, SE, SC, HFM, HFN, QN) \
  if ((e = ensure_smem(tm_b2_tma_ws_joint_dadb_v3<OUTG, BN, ST, DB, HM, HS, SE, SC, HFM, HFN, QN>, WsCfg<BN, ST, DB>::SMEM)) != cudaSuccess) { \
    const cudaError_t re = guard.restore_now(); \
    return (re != cudaSuccess) ? re : e; \
  }
    W_B2V3(true,  128, 5, 2, false, false, true,  4, true, false, true);
    W_B2V3(true,  128, 5, 2, false, true,  true,  4, true, false, true);
    W_B2V3(true,  128, 5, 2, true,  false, true,  4, true, false, true);
    W_B2V3(true,  128, 5, 2, true,  true,  true,  4, true, false, true);
    W_B2V3(false, 128, 5, 2, false, false, true,  4, true, false, true);
    W_B2V3(false, 128, 5, 2, false, true,  true,  4, true, false, true);
    W_B2V3(false, 128, 5, 2, true,  false, true,  4, true, false, true);
    W_B2V3(false, 128, 5, 2, true,  true,  true,  4, true, false, true);

    W_B2V3(true,  256, 3, 2, false, false, false, 4, true, true,  false);
    W_B2V3(true,  256, 3, 2, false, true,  false, 4, true, true,  false);
    W_B2V3(true,  256, 3, 2, true,  false, false, 4, true, true,  false);
    W_B2V3(true,  256, 3, 2, true,  true,  false, 4, true, true,  false);
    W_B2V3(false, 256, 3, 2, false, false, false, 6, true, true,  false);
    W_B2V3(false, 256, 3, 2, false, true,  false, 6, true, true,  false);
    W_B2V3(false, 256, 3, 2, true,  false, false, 6, true, true,  false);
    W_B2V3(false, 256, 3, 2, true,  true,  false, 6, true, true,  false);
#undef W_B2V3
  }
  return guard.restore_now();
}

inline int launch_k2_fwd_impl(
    int L, int Ls, int outgoing,
    const void* A_base, const void* B_base, const void* mask_u8,
    void* out_base, float out_scale, cudaStream_t stream) noexcept {
  uint64_t ts = 0ULL;
  if (!check_shape_and_stride(L, Ls, &ts)) return 1;
  if (!A_base || !B_base || !out_base) return 1;
  if (!ptr_aligned_16(A_base) || !ptr_aligned_16(B_base) || !ptr_aligned_16(out_base)) return 1;
  if (!std::isfinite(out_scale)) return 1;
  const uint64_t plane_bytes = static_cast<uint64_t>(kC) * ts * sizeof(bf);
  if (!range_ok(A_base, plane_bytes) || !range_ok(B_base, plane_bytes) || !range_ok(out_base, plane_bytes)) return 1;
  if (ranges_overlap(out_base, plane_bytes, A_base, plane_bytes) ||
      ranges_overlap(out_base, plane_bytes, B_base, plane_bytes)) return 1;
  if (mask_u8) {
    const uint64_t mask_bytes = static_cast<uint64_t>(L);
    if (!range_ok(mask_u8, mask_bytes) ||
        ranges_overlap(mask_u8, mask_bytes, out_base, plane_bytes)) {
      return 1;
    }
  }

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || !is_sm90_device(dev)) return 1;

  const bool k2b2_v3 = env_tm_k2b2_v3_enabled();
  const CUtensorMapL2promotion l2_k2 =
      (k2b2_v3 && (Ls & 63) != 0)
          ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
          : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  CUtensorMap ma{}, mb{}, mo{};
  if (!get_plane_map_64x64(&ma, dev, A_base,   L, Ls, ts, false, "k2_a", l2_k2) ||
      !get_plane_map_64x64(&mb, dev, B_base,   L, Ls, ts, false, "k2_b", l2_k2) ||
      !get_plane_map_64x64(&mo, dev, out_base, L, Ls, ts, true,  "k2_o")) {
    return 1;
  }

  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const bool hm = (mask_u8 != nullptr);
  const bool hs = (out_scale != 1.0f);
  const auto* mptr = static_cast<const uint8_t*>(mask_u8);
  const bool use_bn256 = (L >= 384);

  auto go128 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = mt, ntiles = kC * mt * nt;
    const int grid = std::min(ntiles, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg128::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg128::NTHR), Cfg128::SMEM, stream, pdl, fn,
        L, mt, nt, ntiles, out_scale, ma, mb, mo, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };
  auto go128s5 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = mt, ntiles = kC * mt * nt;
    const int grid = std::min(ntiles, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg128S5::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg128S5::NTHR), Cfg128S5::SMEM, stream, pdl, fn,
        L, mt, nt, ntiles, out_scale, ma, mb, mo, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };
  auto go256 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = (L + 255) >> 8, ntiles = kC * mt * nt;
    const int grid = std::min(ntiles, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg256::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg256::NTHR), Cfg256::SMEM, stream, pdl, fn,
        L, mt, nt, ntiles, out_scale, ma, mb, mo, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };
  auto go256s3 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = (L + 255) >> 8, ntiles = kC * mt * nt;
    const int grid = std::min(ntiles, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg256S3::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg256S3::NTHR), Cfg256S3::SMEM, stream, pdl, fn,
        L, mt, nt, ntiles, out_scale, ma, mb, mo, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };

  if (k2b2_v3 && (Ls & 63) != 0) {
    // 257 <= L < 384 (e.g. L=300): V3 p128 ST=5 DB=2 HMQ beats V4 by ~14% (38.4 vs 44.6 us).
    if (L >= 257 && L < 384) {
      if (outgoing) {
        if (hm) return hs ? go128s5(tm_k2_tma_ws_fwd_v3<0, 0, 128, 5, 2, true,  true,  true, 5, true, false, true>)
                          : go128s5(tm_k2_tma_ws_fwd_v3<0, 0, 128, 5, 2, true,  false, true, 5, true, false, true>);
        return hs ? go128s5(tm_k2_tma_ws_fwd_v3<0, 0, 128, 5, 2, false, true,  true, 5, true, false, true>)
                  : go128s5(tm_k2_tma_ws_fwd_v3<0, 0, 128, 5, 2, false, false, true, 5, true, false, true>);
      }
      if (hm) return hs ? go128s5(tm_k2_tma_ws_fwd_v3<1, 1, 128, 5, 2, true,  true,  true, 4, true, false, true>)
                        : go128s5(tm_k2_tma_ws_fwd_v3<1, 1, 128, 5, 2, true,  false, true, 4, true, false, true>);
      return hs ? go128s5(tm_k2_tma_ws_fwd_v3<1, 1, 128, 5, 2, false, true,  true, 4, true, false, true>)
                : go128s5(tm_k2_tma_ws_fwd_v3<1, 1, 128, 5, 2, false, false, true, 4, true, false, true>);
    }
    // 576 <= L < 700 (e.g. L=600, 617, 624): V3 p256 ST=4 DB=1 HMN beats V4 by -13.4%/-14.1% @624.
    if (L >= 576 && L < 700) {
      if (outgoing) {
        if (hm) return hs ? go256(tm_k2_tma_ws_fwd_v3<0, 0, 256, 4, 1, true,  true,  false, 5, true, true, false>)
                          : go256(tm_k2_tma_ws_fwd_v3<0, 0, 256, 4, 1, true,  false, false, 5, true, true, false>);
        return hs ? go256(tm_k2_tma_ws_fwd_v3<0, 0, 256, 4, 1, false, true,  false, 5, true, true, false>)
                  : go256(tm_k2_tma_ws_fwd_v3<0, 0, 256, 4, 1, false, false, false, 5, true, true, false>);
      }
      if (hm) return hs ? go256(tm_k2_tma_ws_fwd_v3<1, 1, 256, 4, 1, true,  true,  false, 4, true, true, false>)
                        : go256(tm_k2_tma_ws_fwd_v3<1, 1, 256, 4, 1, true,  false, false, 4, true, true, false>);
      return hs ? go256(tm_k2_tma_ws_fwd_v3<1, 1, 256, 4, 1, false, true,  false, 4, true, true, false>)
                : go256(tm_k2_tma_ws_fwd_v3<1, 1, 256, 4, 1, false, false, false, 4, true, true, false>);
    }
    // 700 <= L < 960 unaligned (e.g. L=800; L=700 has Ls=704 so stays on V4): -23.3% out / -20.5% in!
    if (L >= 700 && L < 960) {
      if (outgoing) {
        if (hm) return hs ? go256s3(tm_k2_tma_ws_fwd_v3<0, 0, 256, 3, 2, true,  true,  false, 4, true, true, false>)
                          : go256s3(tm_k2_tma_ws_fwd_v3<0, 0, 256, 3, 2, true,  false, false, 4, true, true, false>);
        return hs ? go256s3(tm_k2_tma_ws_fwd_v3<0, 0, 256, 3, 2, false, true,  false, 4, true, true, false>)
                  : go256s3(tm_k2_tma_ws_fwd_v3<0, 0, 256, 3, 2, false, false, false, 4, true, true, false>);
      }
      if (hm) return hs ? go256(tm_k2_tma_ws_fwd_v3<1, 1, 256, 4, 1, true,  true,  false, 4, true, true, false>)
                        : go256(tm_k2_tma_ws_fwd_v3<1, 1, 256, 4, 1, true,  false, false, 4, true, true, false>);
      return hs ? go256(tm_k2_tma_ws_fwd_v3<1, 1, 256, 4, 1, false, true,  false, 4, true, true, false>)
                : go256(tm_k2_tma_ws_fwd_v3<1, 1, 256, 4, 1, false, false, false, 4, true, true, false>);
    }
  }

  if (use_bn256) {
    if (outgoing) {
      if (hm) return hs ? go256(tm_k2_tma_ws_fwd<0, 0, 256, 4, 1, true,  true,  false, 0, 0>)
                        : go256(tm_k2_tma_ws_fwd<0, 0, 256, 4, 1, true,  false, false, 0, 0>);
      return hs ? go256(tm_k2_tma_ws_fwd<0, 0, 256, 4, 1, false, true,  false, 0, 0>)
                : go256(tm_k2_tma_ws_fwd<0, 0, 256, 4, 1, false, false, false, 0, 0>);
    }
    if (hm) return hs ? go256(tm_k2_tma_ws_fwd<1, 1, 256, 4, 1, true,  true,  false, 0, 0>)
                      : go256(tm_k2_tma_ws_fwd<1, 1, 256, 4, 1, true,  false, false, 0, 0>);
    return hs ? go256(tm_k2_tma_ws_fwd<1, 1, 256, 4, 1, false, true,  false, 0, 0>)
              : go256(tm_k2_tma_ws_fwd<1, 1, 256, 4, 1, false, false, false, 0, 0>);
  }
  if (outgoing) {
    if (hm) return hs ? go128(tm_k2_tma_ws_fwd<0, 0, 128, 4, 2, true,  true,  true, 0, 0>)
                      : go128(tm_k2_tma_ws_fwd<0, 0, 128, 4, 2, true,  false, true, 0, 0>);
    return hs ? go128(tm_k2_tma_ws_fwd<0, 0, 128, 4, 2, false, true,  true, 0, 0>)
              : go128(tm_k2_tma_ws_fwd<0, 0, 128, 4, 2, false, false, true, 0, 0>);
  }
  if (hm) return hs ? go128(tm_k2_tma_ws_fwd<1, 1, 128, 4, 2, true,  true,  true, 0, 0>)
                    : go128(tm_k2_tma_ws_fwd<1, 1, 128, 4, 2, true,  false, true, 0, 0>);
  return hs ? go128(tm_k2_tma_ws_fwd<1, 1, 128, 4, 2, false, true,  true, 0, 0>)
            : go128(tm_k2_tma_ws_fwd<1, 1, 128, 4, 2, false, false, true, 0, 0>);
}

inline int launch_b2_joint_impl(
    int L, int Ls, int outgoing,
    const void* dT_base, const void* A_base, const void* B_base, const void* mask_u8,
    void* dA_out, void* dB_out, float out_scale, cudaStream_t stream) noexcept {
  uint64_t ts = 0ULL;
  if (!check_shape_and_stride(L, Ls, &ts)) return 1;
  if (!dT_base || !A_base || !B_base || !dA_out || !dB_out) return 1;
  if (!ptr_aligned_16(dT_base) || !ptr_aligned_16(A_base) || !ptr_aligned_16(B_base) ||
      !ptr_aligned_16(dA_out) || !ptr_aligned_16(dB_out)) return 1;
  if (!std::isfinite(out_scale)) return 1;
  const uint64_t plane_bytes = static_cast<uint64_t>(kC) * ts * sizeof(bf);
  if (!range_ok(dT_base, plane_bytes) || !range_ok(A_base, plane_bytes) ||
      !range_ok(B_base, plane_bytes) || !range_ok(dA_out, plane_bytes) ||
      !range_ok(dB_out, plane_bytes)) return 1;
  if (ranges_overlap(dA_out, plane_bytes, dB_out, plane_bytes) ||
      ranges_overlap(dA_out, plane_bytes, dT_base, plane_bytes) ||
      ranges_overlap(dA_out, plane_bytes, A_base, plane_bytes) ||
      ranges_overlap(dA_out, plane_bytes, B_base, plane_bytes) ||
      ranges_overlap(dB_out, plane_bytes, dT_base, plane_bytes) ||
      ranges_overlap(dB_out, plane_bytes, A_base, plane_bytes) ||
      ranges_overlap(dB_out, plane_bytes, B_base, plane_bytes)) return 1;
  if (mask_u8) {
    const uint64_t mask_bytes = static_cast<uint64_t>(L);
    if (!range_ok(mask_u8, mask_bytes) ||
        ranges_overlap(mask_u8, mask_bytes, dA_out, plane_bytes) ||
        ranges_overlap(mask_u8, mask_bytes, dB_out, plane_bytes)) {
      return 1;
    }
  }

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || !is_sm90_device(dev)) return 1;

  const bool b2_v2 = env_tm_b2_v2_enabled();
  const bool k2b2_v3 = env_tm_k2b2_v3_enabled();
  // W13B-2: Use L2_128B promotion when row_bytes % 128 != 0 (Ls % 64 != 0) and L < 700
  // (extended to L < 960 under W14-2 V3 where L=800 benefits from L2_128B + HMN).
  const CUtensorMapL2promotion l2_in =
      ((b2_v2 && (Ls & 63) != 0 && L < 700) || (k2b2_v3 && (Ls & 63) != 0 && L < 960))
          ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
          : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  CUtensorMap mdt{}, ma{}, mb{}, mda{}, mdb{};
  if (!get_plane_map_64x64(&mdt, dev, dT_base, L, Ls, ts, false, "b2_dt", l2_in) ||
      !get_plane_map_64x64(&ma,  dev, A_base,  L, Ls, ts, false, "b2_a",  l2_in) ||
      !get_plane_map_64x64(&mb,  dev, B_base,  L, Ls, ts, false, "b2_b",  l2_in) ||
      !get_plane_map_64x64(&mda, dev, dA_out,  L, Ls, ts, true,  "b2_da") ||
      !get_plane_map_64x64(&mdb, dev, dB_out,  L, Ls, ts, true,  "b2_db")) {
    return 1;
  }

  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const bool hm = (mask_u8 != nullptr);
  const bool hs = (out_scale != 1.0f);
  const auto* mptr = static_cast<const uint8_t*>(mask_u8);
  const bool use_bn256 = (L >= 384);

  auto go128 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = mt, ntotal = kC * mt * nt * 2;
    const int grid = std::min(ntotal, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg128::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg128::NTHR), Cfg128::SMEM, stream, pdl, fn,
        L, mt, nt, ntotal, out_scale, mdt, ma, mb, mda, mdb, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };
  auto go128s5 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = mt, ntotal = kC * mt * nt * 2;
    const int grid = std::min(ntotal, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg128S5::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg128S5::NTHR), Cfg128S5::SMEM, stream, pdl, fn,
        L, mt, nt, ntotal, out_scale, mdt, ma, mb, mda, mdb, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };
  auto go256 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = (L + 255) >> 8, ntotal = kC * mt * nt * 2;
    const int grid = std::min(ntotal, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg256::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg256::NTHR), Cfg256::SMEM, stream, pdl, fn,
        L, mt, nt, ntotal, out_scale, mdt, ma, mb, mda, mdb, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };
  auto go256s3 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = (L + 255) >> 8, ntotal = kC * mt * nt * 2;
    const int grid = std::min(ntotal, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg256S3::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg256S3::NTHR), Cfg256S3::SMEM, stream, pdl, fn,
        L, mt, nt, ntotal, out_scale, mdt, ma, mb, mda, mdb, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };

  // Keep 64-aligned L=256 and 384 <= L < 700 on V4 P256 SC=1 (L=256: -2.2%, L=384: -10% vs P128 SC=5).
  const bool use_v2_dispatch =
      b2_v2 && !(((Ls & 63) == 0) && (L == 256 || (L >= 384 && L < 700)));
  if (use_v2_dispatch) {
    // 257 <= L < 384 (e.g. L=300): W14-2 V3 BN=128 ST=5 DB=2 HMQ beats V2 by ~11-12% (61.2 vs 69.7 us).
    if (L >= 257 && L < 384) {
      if (k2b2_v3 && (Ls & 63) != 0) {
        if (outgoing) {
          if (hm) return hs ? go128s5(tm_b2_tma_ws_joint_dadb_v3<true,  128, 5, 2, true,  true,  true, 4, true, false, true>)
                            : go128s5(tm_b2_tma_ws_joint_dadb_v3<true,  128, 5, 2, true,  false, true, 4, true, false, true>);
          return hs ? go128s5(tm_b2_tma_ws_joint_dadb_v3<true,  128, 5, 2, false, true,  true, 4, true, false, true>)
                    : go128s5(tm_b2_tma_ws_joint_dadb_v3<true,  128, 5, 2, false, false, true, 4, true, false, true>);
        }
        if (hm) return hs ? go128s5(tm_b2_tma_ws_joint_dadb_v3<false, 128, 5, 2, true,  true,  true, 4, true, false, true>)
                          : go128s5(tm_b2_tma_ws_joint_dadb_v3<false, 128, 5, 2, true,  false, true, 4, true, false, true>);
        return hs ? go128s5(tm_b2_tma_ws_joint_dadb_v3<false, 128, 5, 2, false, true,  true, 4, true, false, true>)
                  : go128s5(tm_b2_tma_ws_joint_dadb_v3<false, 128, 5, 2, false, false, true, 4, true, false, true>);
      }
      if (outgoing) {
        if (hm) return hs ? go128(tm_b2_tma_ws_joint_dadb<true,  128, 4, 2, true,  true,  true, 1, 4, 16, false>)
                          : go128(tm_b2_tma_ws_joint_dadb<true,  128, 4, 2, true,  false, true, 1, 4, 16, false>);
        return hs ? go128(tm_b2_tma_ws_joint_dadb<true,  128, 4, 2, false, true,  true, 1, 4, 16, false>)
                  : go128(tm_b2_tma_ws_joint_dadb<true,  128, 4, 2, false, false, true, 1, 4, 16, false>);
      }
      if (hm) return hs ? go128(tm_b2_tma_ws_joint_dadb<false, 128, 4, 2, true,  true,  true, 1, 4, 16, false>)
                        : go128(tm_b2_tma_ws_joint_dadb<false, 128, 4, 2, true,  false, true, 1, 4, 16, false>);
      return hs ? go128(tm_b2_tma_ws_joint_dadb<false, 128, 4, 2, false, true,  true, 1, 4, 16, false>)
                : go128(tm_b2_tma_ws_joint_dadb<false, 128, 4, 2, false, false, true, 1, 4, 16, false>);
    }
    // 700 <= L < 960 with non-64-aligned stride (e.g. L=800): W14-2 V3 BN=256 ST=3 DB=2 HMN
    // (sc4 outg -2.9% vs V2; sc6 dB-inner in -4.5% vs V2).
    if (L >= 700 && L < 960 && (Ls & 63) != 0) {
      if (k2b2_v3) {
        if (outgoing) {
          if (hm) return hs ? go256s3(tm_b2_tma_ws_joint_dadb_v3<true,  256, 3, 2, true,  true,  false, 4, true, true, false>)
                            : go256s3(tm_b2_tma_ws_joint_dadb_v3<true,  256, 3, 2, true,  false, false, 4, true, true, false>);
          return hs ? go256s3(tm_b2_tma_ws_joint_dadb_v3<true,  256, 3, 2, false, true,  false, 4, true, true, false>)
                    : go256s3(tm_b2_tma_ws_joint_dadb_v3<true,  256, 3, 2, false, false, false, 4, true, true, false>);
        }
        if (hm) return hs ? go256s3(tm_b2_tma_ws_joint_dadb_v3<false, 256, 3, 2, true,  true,  false, 6, true, true, false>)
                          : go256s3(tm_b2_tma_ws_joint_dadb_v3<false, 256, 3, 2, true,  false, false, 6, true, true, false>);
        return hs ? go256s3(tm_b2_tma_ws_joint_dadb_v3<false, 256, 3, 2, false, true,  false, 6, true, true, false>)
                  : go256s3(tm_b2_tma_ws_joint_dadb_v3<false, 256, 3, 2, false, false, false, 6, true, true, false>);
      }
      if (outgoing) {
        if (hm) return hs ? go256s3(tm_b2_tma_ws_joint_dadb<true,  256, 3, 2, true,  true,  false, 0, 4, 16, true>)
                          : go256s3(tm_b2_tma_ws_joint_dadb<true,  256, 3, 2, true,  false, false, 0, 4, 16, true>);
        return hs ? go256s3(tm_b2_tma_ws_joint_dadb<true,  256, 3, 2, false, true,  false, 0, 4, 16, true>)
                  : go256s3(tm_b2_tma_ws_joint_dadb<true,  256, 3, 2, false, false, false, 0, 4, 16, true>);
      }
      if (hm) return hs ? go256s3(tm_b2_tma_ws_joint_dadb<false, 256, 3, 2, true,  true,  false, 0, 4, 16, true>)
                        : go256s3(tm_b2_tma_ws_joint_dadb<false, 256, 3, 2, true,  false, false, 0, 4, 16, true>);
      return hs ? go256s3(tm_b2_tma_ws_joint_dadb<false, 256, 3, 2, false, true,  false, 0, 4, 16, true>)
                : go256s3(tm_b2_tma_ws_joint_dadb<false, 256, 3, 2, false, false, false, 0, 4, 16, true>);
    }
    // 384 <= L < 700 (e.g. L=457, 464, 617, 624): BN=256 ST=4 DB=1 P128 snaked col-major HALF_N (-8.6% @464, -26.6% @624!).
    if (L >= 384 && L < 700) {
      if (outgoing) {
        if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  true,  false, 0, 5, 16, true>)
                          : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  false, false, 0, 5, 16, true>);
        return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, true,  false, 0, 5, 16, true>)
                  : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, false, false, 0, 5, 16, true>);
      }
      if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, true,  true,  false, 0, 5, 16, true>)
                        : go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, true,  false, false, 0, 5, 16, true>);
      return hs ? go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, false, true,  false, 0, 5, 16, true>)
                : go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, false, false, false, 0, 5, 16, true>);
    }
    // L >= 960 OUTG=1 (e.g. L=1024, 1408): BN=256 ST=4 DB=1 P256 lpt HALF_N (+3.2% @1408).
    if (L >= 960 && outgoing) {
      if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  true,  false, 0, 1, 16, true>)
                        : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  false, false, 0, 1, 16, true>);
      return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, true,  false, 0, 1, 16, true>)
                : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, false, false, 0, 1, 16, true>);
    }
    // Remaining (L < 257 e.g. 195/200/208/244, 700..959 Ls%64==0, L>=960 OUTG=0): BN=256 ST=4 DB=1 col HALF_N.
    if (outgoing) {
      if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  true,  false, 0, 4, 16, true>)
                        : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  false, false, 0, 4, 16, true>);
      return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, true,  false, 0, 4, 16, true>)
                : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, false, false, 0, 4, 16, true>);
    }
    if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, true,  true,  false, 0, 4, 16, true>)
                      : go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, true,  false, false, 0, 4, 16, true>);
    return hs ? go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, false, true,  false, 0, 4, 16, true>)
              : go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, false, false, false, 0, 4, 16, true>);
  }

  if (use_bn256) {
    if (outgoing) {
      if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  true,  false, 0, 1, 16>)
                        : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  false, false, 0, 1, 16>);
      return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, true,  false, 0, 1, 16>)
                : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, false, false, 0, 1, 16>);
    }
    if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, true,  true,  false, 0, 1, 16>)
                      : go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, true,  false, false, 0, 1, 16>);
    return hs ? go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, false, true,  false, 0, 1, 16>)
              : go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, false, false, false, 0, 1, 16>);
  }
  if (outgoing) {
    if (hm) return hs ? go128(tm_b2_tma_ws_joint_dadb<true,  128, 4, 2, true,  true,  true, 1, 1, 16>)
                      : go128(tm_b2_tma_ws_joint_dadb<true,  128, 4, 2, true,  false, true, 1, 1, 16>);
    return hs ? go128(tm_b2_tma_ws_joint_dadb<true,  128, 4, 2, false, true,  true, 1, 1, 16>)
              : go128(tm_b2_tma_ws_joint_dadb<true,  128, 4, 2, false, false, true, 1, 1, 16>);
  }
  if (hm) return hs ? go128(tm_b2_tma_ws_joint_dadb<false, 128, 4, 2, true,  true,  true, 1, 1, 16>)
                    : go128(tm_b2_tma_ws_joint_dadb<false, 128, 4, 2, true,  false, true, 1, 1, 16>);
  return hs ? go128(tm_b2_tma_ws_joint_dadb<false, 128, 4, 2, false, true,  true, 1, 1, 16>)
            : go128(tm_b2_tma_ws_joint_dadb<false, 128, 4, 2, false, false, true, 1, 1, 16>);
}

// W16-4: Independent A/B physical pitch (Ls_ab = round_up_64(L), Ls_tri = round_up_8(L)).
// Zero-overhead passthrough when Ls_ab == Ls_tri. Reuses existing warmed V4/V3 kernels!
inline int launch_k2_fwd_ab_impl(
    int L, int Ls_tri, int Ls_ab, int outgoing,
    const void* A_base, const void* B_base, const void* mask_u8,
    void* out_base, float out_scale, cudaStream_t stream, int cfg_override = -1) noexcept {
  if (Ls_ab == Ls_tri && cfg_override < 0) {
    return launch_k2_fwd_impl(L, Ls_tri, outgoing, A_base, B_base, mask_u8, out_base, out_scale, stream);
  }
  uint64_t ts_tri = 0ULL, ts_ab = 0ULL;
  if (!check_shape_and_stride(L, Ls_tri, &ts_tri) || !check_shape_and_stride(L, Ls_ab, &ts_ab)) return 1;
  if (!A_base || !B_base || !out_base) return 1;
  if (!ptr_aligned_16(A_base) || !ptr_aligned_16(B_base) || !ptr_aligned_16(out_base)) return 1;
  if (!std::isfinite(out_scale)) return 1;
  const uint64_t ab_bytes = static_cast<uint64_t>(kC) * ts_ab * sizeof(bf);
  const uint64_t tri_bytes = static_cast<uint64_t>(kC) * ts_tri * sizeof(bf);
  if (!range_ok(A_base, ab_bytes) || !range_ok(B_base, ab_bytes) || !range_ok(out_base, tri_bytes)) return 1;
  if (ranges_overlap(out_base, tri_bytes, A_base, ab_bytes) ||
      ranges_overlap(out_base, tri_bytes, B_base, ab_bytes)) return 1;
  if (mask_u8) {
    const uint64_t mask_bytes = static_cast<uint64_t>(L);
    if (!range_ok(mask_u8, mask_bytes) || ranges_overlap(mask_u8, mask_bytes, out_base, tri_bytes)) return 1;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || !is_sm90_device(dev)) return 1;
  const CUtensorMapL2promotion l2_ab = tm_l2_promo_for_pitch(Ls_ab);
  CUtensorMap ma{}, mb{}, mo{};
  if (!get_plane_map_64x64(&ma, dev, A_base,   L, Ls_ab,  ts_ab,  false, "k2ab_a", l2_ab) ||
      !get_plane_map_64x64(&mb, dev, B_base,   L, Ls_ab,  ts_ab,  false, "k2ab_b", l2_ab) ||
      !get_plane_map_64x64(&mo, dev, out_base, L, Ls_tri, ts_tri, true,  "k2ab_o")) {
    return 1;
  }
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const bool hm = (mask_u8 != nullptr), hs = (out_scale != 1.0f);
  const auto* mptr = static_cast<const uint8_t*>(mask_u8);
  auto go256 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = (L + 255) >> 8, ntiles = kC * mt * nt;
    const int grid = std::min(ntiles, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg256::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg256::NTHR), Cfg256::SMEM, stream, pdl, fn,
        L, mt, nt, ntiles, out_scale, ma, mb, mo, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };
  auto go256s3 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = (L + 255) >> 8, ntiles = kC * mt * nt;
    const int grid = std::min(ntiles, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg256S3::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg256S3::NTHR), Cfg256S3::SMEM, stream, pdl, fn,
        L, mt, nt, ntiles, out_scale, ma, mb, mo, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };
  auto go128s5 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = mt, ntiles = kC * mt * nt;
    const int grid = std::min(ntiles, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg128S5::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg128S5::NTHR), Cfg128S5::SMEM, stream, pdl, fn,
        L, mt, nt, ntiles, out_scale, ma, mb, mo, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };
  // cfg_override: 0=V4 p256, 1=V3 p256s4 sc5/4 HMN, 2=V3 p256s3 sc4 HMN (outg) / p256s4 sc4 (in), 3=V3 p128s5 HMQ
  // Stage-1 H100 tuned winners for Ls_ab=round_up_64(L), Ls_tri=round_up_8(L):
  //   L=500: ab_c0 (-18.4% o1, -17.2% o0); L=600: ab_c1 (-18.2% o1, -17.3% o0); L=624: ab_c0 (-3.4%/-7.1%)
  int sel = cfg_override;
  if (sel < 0) {
    sel = (L < 384) ? 3 : ((L >= 576 && L <= 608) ? 1 : ((L >= 700 && L < 960 && outgoing) ? 2 : 0));
  }
  if (sel == 3) {
    if (outgoing) {
      if (hm) return hs ? go128s5(tm_k2_tma_ws_fwd_v3<0, 0, 128, 5, 2, true,  true,  true, 5, true, false, true>)
                        : go128s5(tm_k2_tma_ws_fwd_v3<0, 0, 128, 5, 2, true,  false, true, 5, true, false, true>);
      return hs ? go128s5(tm_k2_tma_ws_fwd_v3<0, 0, 128, 5, 2, false, true,  true, 5, true, false, true>)
                : go128s5(tm_k2_tma_ws_fwd_v3<0, 0, 128, 5, 2, false, false, true, 5, true, false, true>);
    }
    if (hm) return hs ? go128s5(tm_k2_tma_ws_fwd_v3<1, 1, 128, 5, 2, true,  true,  true, 4, true, false, true>)
                      : go128s5(tm_k2_tma_ws_fwd_v3<1, 1, 128, 5, 2, true,  false, true, 4, true, false, true>);
    return hs ? go128s5(tm_k2_tma_ws_fwd_v3<1, 1, 128, 5, 2, false, true,  true, 4, true, false, true>)
              : go128s5(tm_k2_tma_ws_fwd_v3<1, 1, 128, 5, 2, false, false, true, 4, true, false, true>);
  }
  if (sel == 2 && outgoing) {
    if (hm) return hs ? go256s3(tm_k2_tma_ws_fwd_v3<0, 0, 256, 3, 2, true,  true,  false, 4, true, true, false>)
                      : go256s3(tm_k2_tma_ws_fwd_v3<0, 0, 256, 3, 2, true,  false, false, 4, true, true, false>);
    return hs ? go256s3(tm_k2_tma_ws_fwd_v3<0, 0, 256, 3, 2, false, true,  false, 4, true, true, false>)
              : go256s3(tm_k2_tma_ws_fwd_v3<0, 0, 256, 3, 2, false, false, false, 4, true, true, false>);
  }
  if (sel == 1 || sel == 2) {
    if (outgoing) {
      if (hm) return hs ? go256(tm_k2_tma_ws_fwd_v3<0, 0, 256, 4, 1, true,  true,  false, 5, true, true, false>)
                        : go256(tm_k2_tma_ws_fwd_v3<0, 0, 256, 4, 1, true,  false, false, 5, true, true, false>);
      return hs ? go256(tm_k2_tma_ws_fwd_v3<0, 0, 256, 4, 1, false, true,  false, 5, true, true, false>)
                : go256(tm_k2_tma_ws_fwd_v3<0, 0, 256, 4, 1, false, false, false, 5, true, true, false>);
    }
    if (hm) return hs ? go256(tm_k2_tma_ws_fwd_v3<1, 1, 256, 4, 1, true,  true,  false, 4, true, true, false>)
                      : go256(tm_k2_tma_ws_fwd_v3<1, 1, 256, 4, 1, true,  false, false, 4, true, true, false>);
    return hs ? go256(tm_k2_tma_ws_fwd_v3<1, 1, 256, 4, 1, false, true,  false, 4, true, true, false>)
              : go256(tm_k2_tma_ws_fwd_v3<1, 1, 256, 4, 1, false, false, false, 4, true, true, false>);
  }
  if (outgoing) {
    if (hm) return hs ? go256(tm_k2_tma_ws_fwd<0, 0, 256, 4, 1, true,  true,  false, 0, 0>)
                      : go256(tm_k2_tma_ws_fwd<0, 0, 256, 4, 1, true,  false, false, 0, 0>);
    return hs ? go256(tm_k2_tma_ws_fwd<0, 0, 256, 4, 1, false, true,  false, 0, 0>)
              : go256(tm_k2_tma_ws_fwd<0, 0, 256, 4, 1, false, false, false, 0, 0>);
  }
  if (hm) return hs ? go256(tm_k2_tma_ws_fwd<1, 1, 256, 4, 1, true,  true,  false, 0, 0>)
                    : go256(tm_k2_tma_ws_fwd<1, 1, 256, 4, 1, true,  false, false, 0, 0>);
  return hs ? go256(tm_k2_tma_ws_fwd<1, 1, 256, 4, 1, false, true,  false, 0, 0>)
            : go256(tm_k2_tma_ws_fwd<1, 1, 256, 4, 1, false, false, false, 0, 0>);
}

inline int launch_b2_joint_ab_impl(
    int L, int Ls_tri, int Ls_ab, int outgoing,
    const void* dT_base, const void* A_base, const void* B_base, const void* mask_u8,
    void* dA_out, void* dB_out, float out_scale, cudaStream_t stream, int cfg_override = -1) noexcept {
  if (Ls_ab == Ls_tri && cfg_override < 0) {
    return launch_b2_joint_impl(L, Ls_tri, outgoing, dT_base, A_base, B_base, mask_u8, dA_out, dB_out, out_scale, stream);
  }
  TmIndepPitchSpec sp{L, Ls_tri, Ls_ab, Ls_tri};
  uint64_t ts_tri = 0ULL, ts_ab = 0ULL, ts_out = 0ULL;
  if (!sp.valid(&ts_tri, &ts_ab, &ts_out)) return 1;
  if (!dT_base || !A_base || !B_base || !dA_out || !dB_out) return 1;
  if (!ptr_aligned_16(dT_base) || !ptr_aligned_16(A_base) || !ptr_aligned_16(B_base) ||
      !ptr_aligned_16(dA_out) || !ptr_aligned_16(dB_out)) return 1;
  if (!std::isfinite(out_scale)) return 1;
  const uint64_t ab_bytes = static_cast<uint64_t>(kC) * ts_ab * sizeof(bf);
  const uint64_t tri_bytes = static_cast<uint64_t>(kC) * ts_tri * sizeof(bf);
  if (!range_ok(dT_base, tri_bytes) || !range_ok(A_base, ab_bytes) ||
      !range_ok(B_base, ab_bytes) || !range_ok(dA_out, tri_bytes) ||
      !range_ok(dB_out, tri_bytes)) return 1;
  if (ranges_overlap(dA_out, tri_bytes, dB_out, tri_bytes) ||
      ranges_overlap(dA_out, tri_bytes, dT_base, tri_bytes) ||
      ranges_overlap(dA_out, tri_bytes, A_base, ab_bytes) ||
      ranges_overlap(dA_out, tri_bytes, B_base, ab_bytes) ||
      ranges_overlap(dB_out, tri_bytes, dT_base, tri_bytes) ||
      ranges_overlap(dB_out, tri_bytes, A_base, ab_bytes) ||
      ranges_overlap(dB_out, tri_bytes, B_base, ab_bytes)) return 1;
  if (mask_u8) {
    const uint64_t mask_bytes = static_cast<uint64_t>(L);
    if (!range_ok(mask_u8, mask_bytes) ||
        ranges_overlap(mask_u8, mask_bytes, dA_out, tri_bytes) ||
        ranges_overlap(mask_u8, mask_bytes, dB_out, tri_bytes)) return 1;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || !is_sm90_device(dev)) return 1;
  CUtensorMap mdt{}, ma{}, mb{}, mda{}, mdb{};
  if (!encode_b2_indep_pitch_maps(dev, sp, dT_base, A_base, B_base, dA_out, dB_out,
                                  &mdt, &ma, &mb, &mda, &mdb)) return 1;
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const bool hm = (mask_u8 != nullptr), hs = (out_scale != 1.0f);
  const auto* mptr = static_cast<const uint8_t*>(mask_u8);
  auto go256 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = (L + 255) >> 8, ntotal = kC * mt * nt * 2;
    const int grid = std::min(ntotal, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg256::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg256::NTHR), Cfg256::SMEM, stream, pdl, fn,
        L, mt, nt, ntotal, out_scale, mdt, ma, mb, mda, mdb, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };
  auto go256s3 = [&](auto fn) -> int {
    const int mt = (L + 127) >> 7, nt = (L + 255) >> 8, ntotal = kC * mt * nt * 2;
    const int grid = std::min(ntotal, sm_count(dev));
    cudaError_t e = ensure_smem(fn, Cfg256S3::SMEM);
    if (e != cudaSuccess) return 6;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(Cfg256S3::NTHR), Cfg256S3::SMEM, stream, pdl, fn,
        L, mt, nt, ntotal, out_scale, mdt, ma, mb, mda, mdb, mptr);
    return (e == cudaSuccess) ? 0 : 6;
  };
  // cfg_override: 0=V4 p256 sc1, 1=V2 p256 sc5 HALF_N, 2=V2 p256s3 sc4 HALF_N, 3=V3 p256s3 sc4/sc6 HMN, 4=V2 p256 sc4 HALF_N
  // Stage-1 H100 tuned winners for Ls_ab=round_up_64(L), Ls_tri=round_up_8(L):
  //   L=500: o1=c0 (-18.1%), o0=c2 (-9.9%); L=600: o1=c2 (-28.5%), o0=c2 (-10.0%, c3 -10.7%);
  //   L=624: o1=c4 (-4.2%); L=800: o1=c2 (-11.2%), o0=c2 (-7.6%).
  int sel = cfg_override;
  if (sel < 0) {
    if (L >= 700 && L < 960) sel = 2;
    else if (L >= 576 && L <= 612) sel = 2;
    else if (L > 612 && L < 700) sel = 4;
    else if (L >= 384 && L < 576) sel = outgoing ? 0 : 2;
    else sel = 0;
  }
  if (sel == 3) {
    if (outgoing) {
      if (hm) return hs ? go256s3(tm_b2_tma_ws_joint_dadb_v3<true,  256, 3, 2, true,  true,  false, 4, true, true, false>)
                        : go256s3(tm_b2_tma_ws_joint_dadb_v3<true,  256, 3, 2, true,  false, false, 4, true, true, false>);
      return hs ? go256s3(tm_b2_tma_ws_joint_dadb_v3<true,  256, 3, 2, false, true,  false, 4, true, true, false>)
                : go256s3(tm_b2_tma_ws_joint_dadb_v3<true,  256, 3, 2, false, false, false, 4, true, true, false>);
    }
    if (hm) return hs ? go256s3(tm_b2_tma_ws_joint_dadb_v3<false, 256, 3, 2, true,  true,  false, 6, true, true, false>)
                      : go256s3(tm_b2_tma_ws_joint_dadb_v3<false, 256, 3, 2, true,  false, false, 6, true, true, false>);
    return hs ? go256s3(tm_b2_tma_ws_joint_dadb_v3<false, 256, 3, 2, false, true,  false, 6, true, true, false>)
              : go256s3(tm_b2_tma_ws_joint_dadb_v3<false, 256, 3, 2, false, false, false, 6, true, true, false>);
  }
  if (sel == 2) {
    if (outgoing) {
      if (hm) return hs ? go256s3(tm_b2_tma_ws_joint_dadb<true,  256, 3, 2, true,  true,  false, 0, 4, 16, true>)
                        : go256s3(tm_b2_tma_ws_joint_dadb<true,  256, 3, 2, true,  false, false, 0, 4, 16, true>);
      return hs ? go256s3(tm_b2_tma_ws_joint_dadb<true,  256, 3, 2, false, true,  false, 0, 4, 16, true>)
                : go256s3(tm_b2_tma_ws_joint_dadb<true,  256, 3, 2, false, false, false, 0, 4, 16, true>);
    }
    if (hm) return hs ? go256s3(tm_b2_tma_ws_joint_dadb<false, 256, 3, 2, true,  true,  false, 0, 4, 16, true>)
                      : go256s3(tm_b2_tma_ws_joint_dadb<false, 256, 3, 2, true,  false, false, 0, 4, 16, true>);
    return hs ? go256s3(tm_b2_tma_ws_joint_dadb<false, 256, 3, 2, false, true,  false, 0, 4, 16, true>)
              : go256s3(tm_b2_tma_ws_joint_dadb<false, 256, 3, 2, false, false, false, 0, 4, 16, true>);
  }
  if (sel == 1) {
    if (outgoing) {
      if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  true,  false, 0, 5, 16, true>)
                        : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  false, false, 0, 5, 16, true>);
      return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, true,  false, 0, 5, 16, true>)
                : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, false, false, 0, 5, 16, true>);
    }
    if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, true,  true,  false, 0, 5, 16, true>)
                      : go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, true,  false, false, 0, 5, 16, true>);
    return hs ? go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, false, true,  false, 0, 5, 16, true>)
              : go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, false, false, false, 0, 5, 16, true>);
  }
  if (sel == 4) {
    if (outgoing) {
      if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  true,  false, 0, 4, 16, true>)
                        : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  false, false, 0, 4, 16, true>);
      return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, true,  false, 0, 4, 16, true>)
                : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, false, false, 0, 4, 16, true>);
    }
    if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, true,  true,  false, 0, 4, 16, true>)
                      : go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, true,  false, false, 0, 4, 16, true>);
    return hs ? go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, false, true,  false, 0, 4, 16, true>)
              : go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, false, false, false, 0, 4, 16, true>);
  }
  if (outgoing) {
    if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  true,  false, 0, 1, 16>)
                      : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, true,  false, false, 0, 1, 16>);
    return hs ? go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, true,  false, 0, 1, 16>)
              : go256(tm_b2_tma_ws_joint_dadb<true,  256, 4, 1, false, false, false, 0, 1, 16>);
  }
  if (hm) return hs ? go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, true,  true,  false, 0, 1, 16>)
                    : go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, true,  false, false, 0, 1, 16>);
  return hs ? go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, false, true,  false, 0, 1, 16>)
            : go256(tm_b2_tma_ws_joint_dadb<false, 256, 4, 1, false, false, false, 0, 1, 16>);
}

}  // namespace
}  // namespace tc2_tm_k2_tma_sm90

extern "C" {

int tc2_sm90_tm_k2_tma_enabled(void) {
  static const bool enabled = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_SM90_TM_K2_TMA");
    if (!v || !v[0]) return true;
    return !(v[0] == '0' && v[1] == '\0');
  }();
  return enabled ? 1 : 0;
}

int tc2_sm90_tm_k2_tma_warmup(int dev) {
  if (!tc2_sm90_tm_k2_tma_enabled()) return 0;
  return (tc2_tm_k2_tma_sm90::warmup_impl(dev) == cudaSuccess) ? 0 : 6;
}

void tc2_sm90_tm_k2_tma_reset_cache(void) {
  tc2_tm_k2_tma_sm90::global_tma_pool_3d().reset();
  tc2_tm_k2_tma_sm90::global_smem_cache().reset();
}

int tc2_sm90_tm_k2_tma_fwd(
    int L, int Ls, int outgoing,
    const void* A_base, const void* B_base, const void* mask_u8,
    void* out_base, float out_scale, void* stream) {
  if (!tc2_sm90_tm_k2_tma_enabled()) return 1;
  return tc2_tm_k2_tma_sm90::launch_k2_fwd_impl(
      L, Ls, outgoing, A_base, B_base, mask_u8, out_base, out_scale,
      static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_b2_tma_joint_dadb(
    int L, int Ls, int outgoing,
    const void* dT_base, const void* A_base, const void* B_base, const void* mask_u8,
    void* dA_out, void* dB_out, float out_scale, void* stream) {
  if (!tc2_sm90_tm_k2_tma_enabled()) return 1;
  return tc2_tm_k2_tma_sm90::launch_b2_joint_impl(
      L, Ls, outgoing, dT_base, A_base, B_base, mask_u8, dA_out, dB_out, out_scale,
      static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_k2_tma_fwd_ab(
    int L, int Ls_tri, int Ls_ab, int outgoing,
    const void* A_base, const void* B_base, const void* mask_u8,
    void* out_base, float out_scale, void* stream) {
  if (!tc2_sm90_tm_k2_tma_enabled()) return 1;
  return tc2_tm_k2_tma_sm90::launch_k2_fwd_ab_impl(
      L, Ls_tri, Ls_ab, outgoing, A_base, B_base, mask_u8, out_base, out_scale,
      static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_b2_tma_joint_dadb_ab(
    int L, int Ls_tri, int Ls_ab, int outgoing,
    const void* dT_base, const void* A_base, const void* B_base, const void* mask_u8,
    void* dA_out, void* dB_out, float out_scale, void* stream) {
  if (!tc2_sm90_tm_k2_tma_enabled()) return 1;
  return tc2_tm_k2_tma_sm90::launch_b2_joint_ab_impl(
      L, Ls_tri, Ls_ab, outgoing, dT_base, A_base, B_base, mask_u8, dA_out, dB_out, out_scale,
      static_cast<cudaStream_t>(stream));
}

}  // extern "C"

#ifdef TC2_SM90A_TM_K2_TMA_SWEEP
namespace tc2_k2t_sweep {
template <int BN, int ST, int DB_EPI, bool STORE_EF, int POL_AB, int SCHED>
static int sweep_k2_one(
    int L, int Ls, int outgoing, const void* A, const void* B, void* out, cudaStream_t s) {
  using namespace tc2_tm_k2_tma_sm90;
  uint64_t ts = 0; if (!check_shape_and_stride(L, Ls, &ts)) return 1;
  int dev = 0; cudaGetDevice(&dev);
  CUtensorMap ma{}, mb{}, mo{};
  if (!get_plane_map_64x64(&ma, dev, A, L, Ls, ts, false, "sw_a") ||
      !get_plane_map_64x64(&mb, dev, B, L, Ls, ts, false, "sw_b") ||
      !get_plane_map_64x64(&mo, dev, out, L, Ls, ts, true, "sw_o")) return 1;
  const int mt = (L + 127) >> 7, nt = (L + BN - 1) / BN, ntiles = kC * mt * nt;
  const int grid = std::min(ntiles, sm_count(dev));
  using Cfg = WsCfg<BN, ST, DB_EPI>;
  if (outgoing) {
    auto fn = tm_k2_tma_ws_fwd<0, 0, BN, ST, DB_EPI, false, false, STORE_EF, POL_AB, SCHED>;
    if (ensure_smem(fn, Cfg::SMEM) != cudaSuccess) return 6;
    fn<<<grid, Cfg::NTHR, Cfg::SMEM, s>>>(L, mt, nt, ntiles, 1.f, ma, mb, mo, nullptr);
  } else {
    auto fn = tm_k2_tma_ws_fwd<1, 1, BN, ST, DB_EPI, false, false, STORE_EF, POL_AB, SCHED>;
    if (ensure_smem(fn, Cfg::SMEM) != cudaSuccess) return 6;
    fn<<<grid, Cfg::NTHR, Cfg::SMEM, s>>>(L, mt, nt, ntiles, 1.f, ma, mb, mo, nullptr);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : 6;
}

template <int BN, int ST, int DB_EPI, bool STORE_EF, int POL_DT, int SCHED>
static int sweep_b2_one(
    int L, int Ls, int outgoing, const void* dT, const void* A, const void* B,
    const void* mask_u8, void* dA, void* dB, cudaStream_t s) {
  using namespace tc2_tm_k2_tma_sm90;
  uint64_t ts = 0; if (!check_shape_and_stride(L, Ls, &ts)) return 1;
  int dev = 0; cudaGetDevice(&dev);
  CUtensorMap mdt{}, ma{}, mb{}, mda{}, mdb{};
  if (!get_plane_map_64x64(&mdt, dev, dT, L, Ls, ts, false, "swb_dt") ||
      !get_plane_map_64x64(&ma,  dev, A,  L, Ls, ts, false, "swb_a")  ||
      !get_plane_map_64x64(&mb,  dev, B,  L, Ls, ts, false, "swb_b")  ||
      !get_plane_map_64x64(&mda, dev, dA, L, Ls, ts, true,  "swb_da") ||
      !get_plane_map_64x64(&mdb, dev, dB, L, Ls, ts, true,  "swb_db")) return 1;
  const int mt = (L + 127) >> 7, nt = (L + BN - 1) / BN, ntotal = kC * mt * nt * 2;
  const int grid = std::min(ntotal, sm_count(dev));
  using Cfg = WsCfg<BN, ST, DB_EPI>;
  const auto* mptr = static_cast<const uint8_t*>(mask_u8);
  if (outgoing) {
    if (mptr) {
      auto fn = tm_b2_tma_ws_joint_dadb<true, BN, ST, DB_EPI, true, false, STORE_EF, POL_DT, SCHED, 16>;
      if (ensure_smem(fn, Cfg::SMEM) != cudaSuccess) return 6;
      fn<<<grid, Cfg::NTHR, Cfg::SMEM, s>>>(L, mt, nt, ntotal, 1.f, mdt, ma, mb, mda, mdb, mptr);
    } else {
      auto fn = tm_b2_tma_ws_joint_dadb<true, BN, ST, DB_EPI, false, false, STORE_EF, POL_DT, SCHED, 16>;
      if (ensure_smem(fn, Cfg::SMEM) != cudaSuccess) return 6;
      fn<<<grid, Cfg::NTHR, Cfg::SMEM, s>>>(L, mt, nt, ntotal, 1.f, mdt, ma, mb, mda, mdb, nullptr);
    }
  } else {
    if (mptr) {
      auto fn = tm_b2_tma_ws_joint_dadb<false, BN, ST, DB_EPI, true, false, STORE_EF, POL_DT, SCHED, 16>;
      if (ensure_smem(fn, Cfg::SMEM) != cudaSuccess) return 6;
      fn<<<grid, Cfg::NTHR, Cfg::SMEM, s>>>(L, mt, nt, ntotal, 1.f, mdt, ma, mb, mda, mdb, mptr);
    } else {
      auto fn = tm_b2_tma_ws_joint_dadb<false, BN, ST, DB_EPI, false, false, STORE_EF, POL_DT, SCHED, 16>;
      if (ensure_smem(fn, Cfg::SMEM) != cudaSuccess) return 6;
      fn<<<grid, Cfg::NTHR, Cfg::SMEM, s>>>(L, mt, nt, ntotal, 1.f, mdt, ma, mb, mda, mdb, nullptr);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : 6;
}
}  // namespace tc2_k2t_sweep
#endif  // TC2_SM90A_TM_K2_TMA_SWEEP

#ifdef TC2_SM90A_TM_K2_TMA_TEST_API
#define TCK2_EXPORT __attribute__((visibility("default")))
extern "C" {

TCK2_EXPORT int tc2_k2t_test_enabled() { return tc2_sm90_tm_k2_tma_enabled(); }
TCK2_EXPORT int tc2_k2t_test_warmup() {
  return tc2_sm90_tm_k2_tma_warmup(-1);
}
TCK2_EXPORT int tc2_k2t_test_warmup_dev(int dev) {
  return tc2_sm90_tm_k2_tma_warmup(dev);
}
TCK2_EXPORT void tc2_k2t_test_reset_cache() {
  tc2_sm90_tm_k2_tma_reset_cache();
}
TCK2_EXPORT void tc2_k2t_test_cache_stats(
    uint64_t* hits, uint64_t* misses, uint64_t* encodes, uint64_t* evictions) {
  tc2_tm_k2_tma_sm90::global_tma_pool_3d().stats(hits, misses, encodes, evictions);
}
TCK2_EXPORT int tc2_k2t_test_fwd(
    int L, int Ls, int outgoing,
    const void* A_base, const void* B_base, const void* mask_u8,
    void* out_base, float out_scale, void* stream) {
  return tc2_sm90_tm_k2_tma_fwd(
      L, Ls, outgoing, A_base, B_base, mask_u8, out_base, out_scale, stream);
}
TCK2_EXPORT int tc2_k2t_test_b2_joint(
    int L, int Ls, int outgoing,
    const void* dT_base, const void* A_base, const void* B_base, const void* mask_u8,
    void* dA_out, void* dB_out, float out_scale, void* stream) {
  return tc2_sm90_tm_b2_tma_joint_dadb(
      L, Ls, outgoing, dT_base, A_base, B_base, mask_u8, dA_out, dB_out, out_scale, stream);
}
TCK2_EXPORT int tc2_k2t_test_fwd_ab(
    int L, int Ls_tri, int Ls_ab, int outgoing,
    const void* A_base, const void* B_base, const void* mask_u8,
    void* out_base, float out_scale, void* stream) {
  return tc2_sm90_tm_k2_tma_fwd_ab(
      L, Ls_tri, Ls_ab, outgoing, A_base, B_base, mask_u8, out_base, out_scale, stream);
}
TCK2_EXPORT int tc2_k2t_test_b2_joint_ab(
    int L, int Ls_tri, int Ls_ab, int outgoing,
    const void* dT_base, const void* A_base, const void* B_base, const void* mask_u8,
    void* dA_out, void* dB_out, float out_scale, void* stream) {
  return tc2_sm90_tm_b2_tma_joint_dadb_ab(
      L, Ls_tri, Ls_ab, outgoing, dT_base, A_base, B_base, mask_u8, dA_out, dB_out, out_scale, stream);
}
TCK2_EXPORT int tc2_k2t_test_fwd_ab_cfg(
    int cfg, int L, int Ls_tri, int Ls_ab, int outgoing,
    const void* A_base, const void* B_base, const void* mask_u8,
    void* out_base, float out_scale, void* stream) {
  return tc2_tm_k2_tma_sm90::launch_k2_fwd_ab_impl(
      L, Ls_tri, Ls_ab, outgoing, A_base, B_base, mask_u8, out_base, out_scale,
      static_cast<cudaStream_t>(stream), cfg);
}
TCK2_EXPORT int tc2_k2t_test_b2_joint_ab_cfg(
    int cfg, int L, int Ls_tri, int Ls_ab, int outgoing,
    const void* dT_base, const void* A_base, const void* B_base, const void* mask_u8,
    void* dA_out, void* dB_out, float out_scale, void* stream) {
  return tc2_tm_k2_tma_sm90::launch_b2_joint_ab_impl(
      L, Ls_tri, Ls_ab, outgoing, dT_base, A_base, B_base, mask_u8, dA_out, dB_out, out_scale,
      static_cast<cudaStream_t>(stream), cfg);
}

#ifdef TC2_SM90A_TM_K2_TMA_SWEEP
TCK2_EXPORT int tc2_k2t_sweep_k2(
    int cfg, int L, int Ls, int outgoing, const void* A, const void* B, void* out, void* stream) {
  using namespace tc2_k2t_sweep;
  auto s = static_cast<cudaStream_t>(stream);
  switch (cfg) {
    case 0: return sweep_k2_one<128, 4, 2, true,  0, 0>(L, Ls, outgoing, A, B, out, s);
    case 1: return sweep_k2_one<128, 4, 2, true,  0, 2>(L, Ls, outgoing, A, B, out, s);
    case 2: return sweep_k2_one<128, 4, 2, false, 0, 2>(L, Ls, outgoing, A, B, out, s);
    case 3: return sweep_k2_one<256, 3, 2, true,  0, 0>(L, Ls, outgoing, A, B, out, s);
    case 4: return sweep_k2_one<256, 3, 2, true,  0, 2>(L, Ls, outgoing, A, B, out, s);
    case 5: return sweep_k2_one<256, 3, 2, false, 0, 2>(L, Ls, outgoing, A, B, out, s);
    case 6: return sweep_k2_one<256, 4, 1, true,  0, 2>(L, Ls, outgoing, A, B, out, s);
    case 7: return sweep_k2_one<256, 4, 1, false, 0, 0>(L, Ls, outgoing, A, B, out, s);
    default: return -1;
  }
}

TCK2_EXPORT int tc2_k2t_sweep_b2(
    int cfg, int L, int Ls, int outgoing, const void* dT, const void* A, const void* B,
    const void* mask_u8, void* dA, void* dB, void* stream) {
  using namespace tc2_k2t_sweep;
  auto s = static_cast<cudaStream_t>(stream);
  switch (cfg) {
    case 0: return sweep_b2_one<128, 4, 2, true,  0, 1>(L, Ls, outgoing, dT, A, B, mask_u8, dA, dB, s);
    case 1: return sweep_b2_one<128, 4, 2, true,  1, 1>(L, Ls, outgoing, dT, A, B, mask_u8, dA, dB, s);
    case 2: return sweep_b2_one<128, 4, 2, true,  0, 0>(L, Ls, outgoing, dT, A, B, mask_u8, dA, dB, s);
    case 3: return sweep_b2_one<256, 3, 2, true,  0, 1>(L, Ls, outgoing, dT, A, B, mask_u8, dA, dB, s);
    case 4: return sweep_b2_one<256, 3, 2, true,  1, 1>(L, Ls, outgoing, dT, A, B, mask_u8, dA, dB, s);
    case 5: return sweep_b2_one<256, 3, 2, false, 0, 1>(L, Ls, outgoing, dT, A, B, mask_u8, dA, dB, s);
    case 6: return sweep_b2_one<256, 3, 2, true,  0, 0>(L, Ls, outgoing, dT, A, B, mask_u8, dA, dB, s);
    case 7: return sweep_b2_one<256, 4, 1, true,  0, 1>(L, Ls, outgoing, dT, A, B, mask_u8, dA, dB, s);
    case 8: return sweep_b2_one<256, 4, 1, true,  1, 1>(L, Ls, outgoing, dT, A, B, mask_u8, dA, dB, s);
    case 9: return sweep_b2_one<256, 4, 1, false, 0, 1>(L, Ls, outgoing, dT, A, B, mask_u8, dA, dB, s);
    default: return -1;
  }
}
#endif  // TC2_SM90A_TM_K2_TMA_SWEEP

}  // extern "C"
#endif  // TC2_SM90A_TM_K2_TMA_TEST_API
