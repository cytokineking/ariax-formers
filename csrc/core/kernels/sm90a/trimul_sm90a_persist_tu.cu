// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0
// Standalone isolated device TU for W10B-TM-PERSIST + W14-8 V2 + W16-4 V3
// (Hopper sm_90a Persistent Weight-Pinned TMA+WGMMA TriMul K1/K3/B1/B7_alg +
//  Independent A/B Pitch-64 + Device-Cached CUtensorMap Pool).
#include "afm_env.hpp"
#include "trimul_sm90a_persist.cuh"
#include "../../core/tc2_l2_pdl.cuh"

#include <climits>
#include <cstdlib>

namespace tc2_tm_persist_sm90 {
namespace {

inline int round_up_8(int x) noexcept { return (x + 7) & ~7; }

inline bool valid_shape(int L, int Ls) noexcept {
  if (L < 64 || L > 2048 || Ls < round_up_8(L) || Ls < 64 || Ls > 2048 || (Ls % 8) != 0) return false;
  const uint64_t ts = static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls);
  return ts <= static_cast<uint64_t>(INT_MAX - 127);
}

inline bool valid_ab_shape(int L, int Ls_tri, int Ls_ab) noexcept {
  return valid_shape(L, Ls_tri) && valid_shape(L, Ls_ab) && ((Ls_ab & 63) == 0 || Ls_ab == Ls_tri);
}

inline bool encode_w1_n128_map(CUtensorMap* out, const bf* w1) {
  return global_tma_pool().get_or_encode(
      out, w1, 128ULL, 512ULL, 128ULL * 2ULL, 64u, 64u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, "w1_64x64");
}

inline bool encode_w1_b7_map(CUtensorMap* out, const bf* w1) {
  return global_tma_pool().get_or_encode(
      out, w1, 128ULL, 512ULL, 128ULL * 2ULL, 64u, 32u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, "w1_64x32");
}

inline bool encode_w128_map(CUtensorMap* out, const bf* w, const char* tag) {
  return global_tma_pool().get_or_encode(
      out, w, 128ULL, 128ULL, 128ULL * 2ULL, 64u, 64u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, tag);
}

inline bool encode_planes_32x64_map(CUtensorMap* out, const void* planes, uint64_t ts64, const char* tag) {
  return global_tma_pool().get_or_encode(
      out, planes, ts64, 256ULL, ts64 * 2ULL, 64u, 32u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, tag);
}

inline bool encode_planes_64x64_map(CUtensorMap* out, const void* planes, uint64_t ts64, const char* tag) {
  return global_tma_pool().get_or_encode(
      out, planes, ts64, 256ULL, ts64 * 2ULL, 64u, 64u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, tag);
}

inline bool ptr_aligned_16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline bool v2_enabled() noexcept {
  static const bool en = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_TM_PERSIST_V2", "TC2_TRUNK_SM90_TM_PERSIST_V2");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return en;
}

inline bool v3_persist_enabled() noexcept {
  static const bool en = []() noexcept {
    if (!v2_enabled()) return false;
    const char* v = ariax_formers::afm_getenv("AFM_SM90_TM_V3_PERSIST", "TC2_TRUNK_SM90_TM_V3_PERSIST");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return en;
}

inline bool encode_tri_64x64_map(CUtensorMap* out, const void* tri, uint64_t ts64, const char* tag) {
  return global_tma_pool().get_or_encode(
      out, tri, ts64, 128ULL, ts64 * 2ULL, 64u, 64u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, tag);
}

inline bool encode_c128_32x64_map(CUtensorMap* out, const void* p, uint64_t ts64, const char* tag) {
  return global_tma_pool().get_or_encode(
      out, p, ts64, 128ULL, ts64 * 2ULL, 64u, 32u,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, tag);
}

// Stage-1 verified H100 winners (opt-out via TC2_TRUNK_SM90_TM_V3_PERSIST=0):
//   - kEnableB1rPinDb = true  (-0.5%..-2.5% across L=195..800, 0 B stack, 0 B spills, relL2=0.0)
//   - kEnableB7Dbw    = true  (-0.7%..-5.6% vs b7_3cta_noef across 9/10 lengths, 396 CTAs, relL2=0.0)
// (Killed in Stage-1: b7_w1pin 1-CTA, k1_2cta_boust, k3_2cta_pin_db.)
static constexpr bool kEnableB1rPinDb = true;
static constexpr bool kEnableB7Dbw = true;

cudaError_t warmup_persist_impl(int dev) {
  if (dev >= 0) {
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess) return e;
  }
  cudaError_t e = cudaSuccess;
  if ((e = ensure_smem(tm_persist_k1, k1_p::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_persist_k3<true,  false, false>, k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<true,  true,  false>, k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<true,  false, true>,  k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<true,  true,  true>,  k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<false, false, false>, k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<false, true,  false>, k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<false, false, true>,  k3_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_k3<false, true,  true>,  k3_p::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_persist_b1<false>, b1_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b1<true>,  b1_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b1_recomp<false>, b1r_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b1_recomp<true>,  b1r_p::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_persist_b7<true,  false, false>, b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<true,  true,  false>, b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<true,  false, true>,  b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<true,  true,  true>,  b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<false, false, false>, b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<false, true,  false>, b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<false, false, true>,  b7_p::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_persist_b7<false, true,  true>,  b7_p::SMEM)) != cudaSuccess) return e;

  if (v2_enabled()) {
    if ((e = ensure_smem(tm_persist_k1_v2<false, false, false>, k1_v2::SMEM)) != cudaSuccess) return e;
    if ((e = ensure_smem(tm_persist_k1_v2<false, false, true>,  k1_v2::SMEM)) != cudaSuccess) return e;

    if ((e = ensure_smem(tm_persist_k3_2cta_pin<true,  false, false>, k3_2cta_pin::SMEM)) != cudaSuccess) return e;
    if ((e = ensure_smem(tm_persist_k3_2cta_pin<true,  true,  false>, k3_2cta_pin::SMEM)) != cudaSuccess) return e;
    if ((e = ensure_smem(tm_persist_k3_2cta_pin<false, false, false>, k3_2cta_pin::SMEM)) != cudaSuccess) return e;
    if ((e = ensure_smem(tm_persist_k3_2cta_pin<false, true,  false>, k3_2cta_pin::SMEM)) != cudaSuccess) return e;

    if ((e = ensure_smem(tm_persist_b1_recomp_2cta_pin<false>, b1r_2cta_pin::SMEM)) != cudaSuccess) return e;
    if ((e = ensure_smem(tm_persist_b1_recomp_2cta_pin<true>,  b1r_2cta_pin::SMEM)) != cudaSuccess) return e;

#define W_B7_NOEF(AR, AD, PF, SA) \
    if ((e = ensure_smem(tm_persist_b7_3cta_noef<AR, AD, PF, SA>, b7_p::SMEM)) != cudaSuccess) return e
    W_B7_NOEF(true,  false, false, false); W_B7_NOEF(true,  true,  false, false);
    W_B7_NOEF(true,  false, true,  false); W_B7_NOEF(true,  true,  true,  false);
    W_B7_NOEF(false, false, false, false); W_B7_NOEF(false, true,  false, false);
    W_B7_NOEF(false, false, true,  false); W_B7_NOEF(false, true,  true,  false);
    W_B7_NOEF(true,  false, false, true);  W_B7_NOEF(true,  true,  false, true);
    W_B7_NOEF(true,  false, true,  true);  W_B7_NOEF(true,  true,  true,  true);
    W_B7_NOEF(false, false, false, true);  W_B7_NOEF(false, true,  false, true);
    W_B7_NOEF(false, false, true,  true);  W_B7_NOEF(false, true,  true,  true);
#undef W_B7_NOEF
  }
  if (v3_persist_enabled()) {
    if (kEnableB1rPinDb) {
      if ((e = ensure_smem(tm_persist_b1_recomp_2cta_pin_db<false>, b1r_2cta_pin::SMEM)) != cudaSuccess) return e;
      if ((e = ensure_smem(tm_persist_b1_recomp_2cta_pin_db<true>,  b1r_2cta_pin::SMEM)) != cudaSuccess) return e;
    }
    if (kEnableB7Dbw) {
#define W_B7_DBW(AR, AD, PF, SA) \
      if ((e = ensure_smem(tm_persist_b7_3cta_dbw<AR, AD, PF, SA>, b7_3cta_dbw::SMEM)) != cudaSuccess) return e
      W_B7_DBW(true,  false, false, false); W_B7_DBW(true,  true,  false, false);
      W_B7_DBW(true,  false, true,  false); W_B7_DBW(true,  true,  true,  false);
      W_B7_DBW(false, false, false, false); W_B7_DBW(false, true,  false, false);
      W_B7_DBW(false, false, true,  false); W_B7_DBW(false, true,  true,  false);
      W_B7_DBW(true,  false, false, true);  W_B7_DBW(true,  true,  false, true);
      W_B7_DBW(true,  false, true,  true);  W_B7_DBW(true,  true,  true,  true);
      W_B7_DBW(false, false, false, true);  W_B7_DBW(false, true,  false, true);
      W_B7_DBW(false, false, true,  true);  W_B7_DBW(false, true,  true,  true);
#undef W_B7_DBW
    }
  }
  return cudaSuccess;
}

int launch_k1_v2_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in,
    const bf* z_in, const uint8_t* mask_u8,
    const bf* w1, const float* gi, const float* bi,
    const float* bg_bias, const float* bp_bias,
    bf* planes_buf, cudaStream_t stream) {
  if (!valid_ab_shape(L, Ls_tri, Ls_ab) || !z_in || !w1 || !gi || !bi || !planes_buf) return 1;
  if (!ptr_aligned_16(planes_buf)) return 1;
  const bool split_ab = (Ls_ab != Ls_tri);
  const int Ts_tri = L * Ls_tri;
  const int Ts_ab = L * Ls_ab;
  const int nt_ab = Ls_ab >> 6;
  const int nchunks = split_ab ? (L * nt_ab) : ((Ts_tri + 63) / 64);
  CUtensorMap map_w1{}, map_planes64{};
  if (!encode_w1_n128_map(&map_w1, w1) ||
      !encode_planes_64x64_map(&map_planes64, planes_buf, static_cast<uint64_t>(split_ab ? Ts_ab : Ts_tri),
                               split_ab ? "planes64_ab" : "planes64_out")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls_tri);
  const FastDiv fdNtAb = FastDiv::make(split_ab ? nt_ab : 1);
  const int grid = std::max(1, std::min(sm_count(dev), nchunks));
  auto fn = split_ab ? tm_persist_k1_v2<false, false, true> : tm_persist_k1_v2<false, false, false>;
  if (ensure_smem(fn, k1_v2::SMEM) != cudaSuccess) return 6;
  return (tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(grid), dim3(k1_v2::NTHR), k1_v2::SMEM, stream, pdl, fn,
              L, Ls_tri, Ts_tri, nchunks, eps_in, fdLs,
              map_w1, map_planes64, z_in, mask_u8, gi, bi, bg_bias, bp_bias,
              Ls_ab, fdNtAb) == cudaSuccess) ? 0 : 6;
}

int launch_b7_variant(
    int variant, int L, int Ls_tri, int Ls_ab, float eps_in,
    bool add_res, bool add_dz, bool preserve_fp32_res,
    const bf* z_in, const bf* dxg, const bf* planes_buf, const bf* dl, const bf* dr, const bf* dy,
    const uint8_t* mask_u8, const bf* w1,
    const float* gi, const float* bi, const float* bg_bias,
    bf* dx_out, cudaStream_t stream) {
  // variant: 0=3cta_noef, 3=3cta_dbw (W1 double-buffered, 396 CTAs)
  if (!valid_ab_shape(L, Ls_tri, Ls_ab) || !z_in || !planes_buf || !dl || !dr || !w1 || !gi || !bi || !dx_out) return 1;
  if (add_res && !dy) return 1;
  if (!ptr_aligned_16(dx_out) || !ptr_aligned_16(planes_buf)) return 1;
  const bool split_ab = (Ls_ab != Ls_tri);
  const int Ts_tri = L * Ls_tri;
  const int Ts_ab = L * Ls_ab;
  const int nchunks_64 = (Ts_tri + 63) / 64;
  CUtensorMap map_w1{}, map_planes{}, map_dl{}, map_dr{};
  if (!encode_w1_b7_map(&map_w1, w1) ||
      !encode_planes_32x64_map(&map_planes, planes_buf, static_cast<uint64_t>(split_ab ? Ts_ab : Ts_tri),
                               split_ab ? "b7p_pl_ab" : "b7p_planes") ||
      !encode_c128_32x64_map(&map_dl, dl, static_cast<uint64_t>(Ts_tri), "b7p_dl") ||
      !encode_c128_32x64_map(&map_dr, dr, static_cast<uint64_t>(Ts_tri), "b7p_dr")) {
    return 2;
  }
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls_tri);
  auto go_k = [&](auto fn, int grid, int nthr, int smem_b) -> cudaError_t {
    cudaError_t es = ensure_smem(fn, smem_b);
    if (es != cudaSuccess) return es;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(nthr), smem_b, stream, pdl, fn,
        L, Ls_tri, Ts_tri, nchunks_64, eps_in, fdLs,
        map_w1, map_planes, map_dl, map_dr,
        z_in, dxg, dy, mask_u8, gi, bi, bg_bias, dx_out,
        planes_buf, Ls_ab, Ts_ab);
  };
  cudaError_t e = cudaSuccess;
#define DISPATCH_B7(KFN, GRID, NTHR, SMEM) \
  do { \
    if (!split_ab) { \
      e = add_res \
          ? (preserve_fp32_res \
              ? (add_dz ? go_k(KFN<true,  true,  true,  false>, GRID, NTHR, SMEM) : go_k(KFN<true,  false, true,  false>, GRID, NTHR, SMEM)) \
              : (add_dz ? go_k(KFN<true,  true,  false, false>, GRID, NTHR, SMEM) : go_k(KFN<true,  false, false, false>, GRID, NTHR, SMEM))) \
          : (preserve_fp32_res \
              ? (add_dz ? go_k(KFN<false, true,  true,  false>, GRID, NTHR, SMEM) : go_k(KFN<false, false, true,  false>, GRID, NTHR, SMEM)) \
              : (add_dz ? go_k(KFN<false, true,  false, false>, GRID, NTHR, SMEM) : go_k(KFN<false, false, false, false>, GRID, NTHR, SMEM))); \
    } else { \
      e = add_res \
          ? (preserve_fp32_res \
              ? (add_dz ? go_k(KFN<true,  true,  true,  true>, GRID, NTHR, SMEM) : go_k(KFN<true,  false, true,  true>, GRID, NTHR, SMEM)) \
              : (add_dz ? go_k(KFN<true,  true,  false, true>, GRID, NTHR, SMEM) : go_k(KFN<true,  false, false, true>, GRID, NTHR, SMEM))) \
          : (preserve_fp32_res \
              ? (add_dz ? go_k(KFN<false, true,  true,  true>, GRID, NTHR, SMEM) : go_k(KFN<false, false, true,  true>, GRID, NTHR, SMEM)) \
              : (add_dz ? go_k(KFN<false, true,  false, true>, GRID, NTHR, SMEM) : go_k(KFN<false, false, false, true>, GRID, NTHR, SMEM))); \
    } \
  } while (0)
  if (variant == 3) DISPATCH_B7(tm_persist_b7_3cta_dbw,  nchunks_64, b7_3cta_dbw::NTHR, b7_3cta_dbw::SMEM);
  else              DISPATCH_B7(tm_persist_b7_3cta_noef, nchunks_64, b7_p::NTHR,        b7_p::SMEM);
#undef DISPATCH_B7
  return (e == cudaSuccess) ? 0 : 6;
}

int launch_k3_2cta_pin_impl(
    int L, int Ls, float eps_in, float eps_out, bool add_res, bool save_gp,
    const bf* tri, const bf* z_in, const uint8_t* mask_u8,
    const bf* wo, const bf* wgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* g_out_cache, bf* y_proj_cache, bf* z_out, cudaStream_t stream) {
  if (!valid_shape(L, Ls) || !tri || !z_in || !wo || !wgo || !gi || !bi || !go || !bo_ln || !z_out) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  if (save_gp && (!g_out_cache || !y_proj_cache)) return 1;
  const bool has_drop = (keep_u8 != nullptr);
  const int Ts_i = L * Ls, nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_wo{}, map_wgo{}, map_tri{};
  if (!encode_w128_map(&map_wo, wo, "k3p_wo") ||
      !encode_w128_map(&map_wgo, wgo, "k3p_wgo") ||
      !encode_tri_64x64_map(&map_tri, tri, static_cast<uint64_t>(Ts_i), "k3p_tri")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = std::max(1, std::min(sm_count(dev) * 2, nchunks_64));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls);
  auto go_p = [&](auto fn) -> cudaError_t {
    cudaError_t es = ensure_smem(fn, k3_2cta_pin::SMEM);
    if (es != cudaSuccess) return es;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(k3_2cta_pin::NTHR), k3_2cta_pin::SMEM, stream, pdl, fn,
        L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs, map_wo, map_wgo, map_tri,
        z_in, mask_u8, gi, bi, go, bo_ln, bo_bias, bgo_bias,
        keep_u8, keep_rate_ptr, g_out_cache, y_proj_cache, z_out);
  };
  cudaError_t e = add_res
      ? (save_gp ? (has_drop ? go_p(tm_persist_k3_2cta_pin<true,  true,  true>)  : go_p(tm_persist_k3_2cta_pin<true,  false, true>))
                 : (has_drop ? go_p(tm_persist_k3_2cta_pin<true,  true,  false>) : go_p(tm_persist_k3_2cta_pin<true,  false, false>)))
      : (save_gp ? (has_drop ? go_p(tm_persist_k3_2cta_pin<false, true,  true>)  : go_p(tm_persist_k3_2cta_pin<false, false, true>))
                 : (has_drop ? go_p(tm_persist_k3_2cta_pin<false, true,  false>) : go_p(tm_persist_k3_2cta_pin<false, false, false>)));
  return (e == cudaSuccess) ? 0 : 6;
}

int launch_b1r_2cta_pin_impl(
    bool use_db, int L, int Ls, float eps_in, float eps_out,
    const bf* tri, const bf* z_in, const bf* dy,
    const uint8_t* mask_u8, const bf* wo, const bf* wgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* dt_out, bf* dxg_out, cudaStream_t stream) {
  if (!valid_shape(L, Ls) || !tri || !z_in || !dy ||
      !wo || !wgo || !gi || !bi || !go || !bo_ln || !dt_out || !dxg_out) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  const bool has_drop = (keep_u8 != nullptr);
  const int Ts_i = L * Ls, nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_wo{}, map_wgo{}, map_tri{};
  if (!encode_w128_map(&map_wo, wo, "b1rp_wo") ||
      !encode_w128_map(&map_wgo, wgo, "b1rp_wgo") ||
      !encode_tri_64x64_map(&map_tri, tri, static_cast<uint64_t>(Ts_i), "b1rp_tri")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = std::max(1, std::min(sm_count(dev) * 2, nchunks_64));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  if (use_db) {
    auto fn = has_drop ? tm_persist_b1_recomp_2cta_pin_db<true> : tm_persist_b1_recomp_2cta_pin_db<false>;
    if (ensure_smem(fn, b1r_2cta_pin::SMEM) != cudaSuccess) return 6;
    return (tc2::trunk::l2_pdl::launch_kernel_pdl(
                dim3(grid), dim3(b1r_2cta_pin::NTHR), b1r_2cta_pin::SMEM, stream, pdl, fn,
                L, Ls, Ts_i, nchunks_64, eps_in, eps_out, FastDiv::make(Ls),
                map_wo, map_wgo, map_tri,
                z_in, dy, mask_u8, gi, bi, go, bo_ln, bo_bias, bgo_bias,
                keep_u8, keep_rate_ptr, dt_out, dxg_out) == cudaSuccess) ? 0 : 6;
  }
  auto fn = has_drop ? tm_persist_b1_recomp_2cta_pin<true> : tm_persist_b1_recomp_2cta_pin<false>;
  if (ensure_smem(fn, b1r_2cta_pin::SMEM) != cudaSuccess) return 6;
  return (tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(grid), dim3(b1r_2cta_pin::NTHR), b1r_2cta_pin::SMEM, stream, pdl, fn,
              L, Ls, Ts_i, nchunks_64, eps_in, eps_out, FastDiv::make(Ls),
              map_wo, map_wgo, map_tri,
              z_in, dy, mask_u8, gi, bi, go, bo_ln, bo_bias, bgo_bias,
              keep_u8, keep_rate_ptr, dt_out, dxg_out) == cudaSuccess) ? 0 : 6;
}

}  // namespace

int launch_k1_persist(
    int L, int Ls, float eps_in,
    const bf* z_in, const uint8_t* mask_u8,
    const bf* w1, const float* gi, const float* bi,
    const float* bg_bias, const float* bp_bias,
    bf* planes_buf, cudaStream_t stream, bool allow_v2 = true) {
  if (!valid_shape(L, Ls) || !z_in || !w1 || !gi || !bi || !planes_buf) return 1;
  if (allow_v2 && v2_enabled() && ptr_aligned_16(planes_buf)) {
    return launch_k1_v2_ab(L, Ls, Ls, eps_in, z_in, mask_u8, w1, gi, bi, bg_bias, bp_bias, planes_buf, stream);
  }
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_w1{}, map_planes{};
  if (!encode_w1_n128_map(&map_w1, w1) ||
      !encode_planes_32x64_map(&map_planes, planes_buf, static_cast<uint64_t>(Ts_i), "planes_out")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = std::max(1, std::min(sm_count(dev), nchunks_64));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  if (ensure_smem(tm_persist_k1, k1_p::SMEM) != cudaSuccess) return 6;
  if (tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(grid), dim3(k1_p::NTHR), k1_p::SMEM, stream, pdl,
          tm_persist_k1,
          L, Ls, Ts_i, nchunks_64, eps_in, FastDiv::make(Ls),
          map_w1, map_planes, z_in, mask_u8, gi, bi, bg_bias, bp_bias) != cudaSuccess) {
    return 6;
  }
  return 0;
}

int launch_k3_persist(
    int L, int Ls, float eps_in, float eps_out, bool add_res, bool save_gp,
    const bf* tri, const bf* z_in, const uint8_t* mask_u8,
    const bf* wo, const bf* wgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* g_out_cache, bf* y_proj_cache, bf* z_out, cudaStream_t stream, bool allow_v2 = true) {
  if (!valid_shape(L, Ls) || !tri || !z_in || !wo || !wgo || !gi || !bi || !go || !bo_ln || !z_out) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  if (save_gp && (!g_out_cache || !y_proj_cache)) return 1;
  if (allow_v2 && v2_enabled() && !save_gp && ptr_aligned_16(z_out)) {
    return launch_k3_2cta_pin_impl(
        L, Ls, eps_in, eps_out, add_res, false,
        tri, z_in, mask_u8, wo, wgo, gi, bi, go, bo_ln, bo_bias, bgo_bias,
        keep_u8, keep_rate_ptr, g_out_cache, y_proj_cache, z_out, stream);
  }
  const bool has_drop = (keep_u8 != nullptr);
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_wo{}, map_wgo{}, map_tri{};
  if (!encode_w128_map(&map_wo, wo, "wo_64x64") ||
      !encode_w128_map(&map_wgo, wgo, "wgo_64x64") ||
      !encode_tri_64x64_map(&map_tri, tri, static_cast<uint64_t>(Ts_i), "tri_in")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = std::max(1, std::min(sm_count(dev) * 2, nchunks_64));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls);
  auto go_fn = [&](auto fn) -> cudaError_t {
    cudaError_t es = ensure_smem(fn, k3_p::SMEM);
    if (es != cudaSuccess) return es;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(k3_p::NTHR), k3_p::SMEM, stream, pdl, fn,
        L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs,
        map_wo, map_wgo, map_tri, z_in, mask_u8, gi, bi, go, bo_ln,
        bo_bias, bgo_bias, keep_u8, keep_rate_ptr, g_out_cache, y_proj_cache, z_out);
  };
  cudaError_t e = add_res
      ? (save_gp ? (has_drop ? go_fn(tm_persist_k3<true,  true,  true>)  : go_fn(tm_persist_k3<true,  false, true>))
                 : (has_drop ? go_fn(tm_persist_k3<true,  true,  false>) : go_fn(tm_persist_k3<true,  false, false>)))
      : (save_gp ? (has_drop ? go_fn(tm_persist_k3<false, true,  true>)  : go_fn(tm_persist_k3<false, false, true>))
                 : (has_drop ? go_fn(tm_persist_k3<false, true,  false>) : go_fn(tm_persist_k3<false, false, false>)));
  return (e == cudaSuccess) ? 0 : 6;
}

int launch_b1_persist(
    int L, int Ls, float eps_out,
    const bf* tri, const bf* g_out_cache, const bf* y_proj_cache, const bf* dy,
    const uint8_t* mask_u8, const bf* wo, const bf* wgo, const float* go,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* dt_out, bf* dxg_out, cudaStream_t stream) {
  if (!valid_shape(L, Ls) || !tri || !g_out_cache || !y_proj_cache || !dy ||
      !wo || !wgo || !go || !dt_out || !dxg_out) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  const bool has_drop = (keep_u8 != nullptr);
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_wo{}, map_wgo{}, map_tri{}, map_dt{};
  if (!encode_w128_map(&map_wo, wo, "b1_wo") ||
      !encode_w128_map(&map_wgo, wgo, "b1_wgo") ||
      !encode_tri_64x64_map(&map_tri, tri, static_cast<uint64_t>(Ts_i), "b1_tri") ||
      !encode_c128_32x64_map(&map_dt, dt_out, static_cast<uint64_t>(Ts_i), "b1_dt")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = std::max(1, std::min(sm_count(dev), nchunks_64));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls);
  auto fn = has_drop ? tm_persist_b1<true> : tm_persist_b1<false>;
  if (ensure_smem(fn, b1_p::SMEM) != cudaSuccess) return 6;
  if (tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(grid), dim3(b1_p::NTHR), b1_p::SMEM, stream, pdl, fn,
          L, Ls, Ts_i, nchunks_64, eps_out, fdLs,
          map_wo, map_wgo, map_tri, map_dt,
          g_out_cache, y_proj_cache, dy, mask_u8, go, keep_u8, keep_rate_ptr, dxg_out) != cudaSuccess) {
    return 6;
  }
  return 0;
}

int launch_b1_recomp_persist(
    int L, int Ls, float eps_in, float eps_out,
    const bf* tri, const bf* z_in, const bf* dy,
    const uint8_t* mask_u8, const bf* wo, const bf* wgo,
    const float* gi, const float* bi, const float* go, const float* bo_ln,
    const float* bo_bias, const float* bgo_bias,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* dt_out, bf* dxg_out, cudaStream_t stream, bool allow_v2 = true) {
  if (!valid_shape(L, Ls) || !tri || !z_in || !dy ||
      !wo || !wgo || !gi || !bi || !go || !bo_ln || !dt_out || !dxg_out) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  if (allow_v2 && v2_enabled() && ptr_aligned_16(dxg_out) && ptr_aligned_16(dt_out)) {
    return launch_b1r_2cta_pin_impl(
        kEnableB1rPinDb && v3_persist_enabled(),
        L, Ls, eps_in, eps_out, tri, z_in, dy, mask_u8, wo, wgo,
        gi, bi, go, bo_ln, bo_bias, bgo_bias, keep_u8, keep_rate_ptr, dt_out, dxg_out, stream);
  }
  const bool has_drop = (keep_u8 != nullptr);
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_wo{}, map_wgo{}, map_tri{}, map_dt{};
  if (!encode_w128_map(&map_wo, wo, "b1r_wo") ||
      !encode_w128_map(&map_wgo, wgo, "b1r_wgo") ||
      !encode_tri_64x64_map(&map_tri, tri, static_cast<uint64_t>(Ts_i), "b1r_tri") ||
      !encode_c128_32x64_map(&map_dt, dt_out, static_cast<uint64_t>(Ts_i), "b1r_dt")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = std::max(1, std::min(sm_count(dev), nchunks_64));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls);
  auto fn = has_drop ? tm_persist_b1_recomp<true> : tm_persist_b1_recomp<false>;
  if (ensure_smem(fn, b1r_p::SMEM) != cudaSuccess) return 6;
  if (tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(grid), dim3(b1r_p::NTHR), b1r_p::SMEM, stream, pdl, fn,
          L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs,
          map_wo, map_wgo, map_tri, map_dt,
          z_in, dy, mask_u8, gi, bi, go, bo_ln, bo_bias, bgo_bias,
          keep_u8, keep_rate_ptr, dxg_out) != cudaSuccess) {
    return 6;
  }
  return 0;
}

int launch_b7_persist(
    int L, int Ls, float eps_in, bool add_res, bool add_dz, bool preserve_fp32_res,
    const bf* z_in, const bf* dxg, const bf* planes_buf, const bf* dl, const bf* dr, const bf* dy,
    const uint8_t* mask_u8, const bf* w1,
    const float* gi, const float* bi, const float* bg_bias,
    bf* dx_out, cudaStream_t stream, bool allow_v2 = true) {
  if (!valid_shape(L, Ls) || !z_in || !planes_buf || !dl || !dr || !w1 || !gi || !bi || !dx_out) return 1;
  if (add_res && !dy) return 1;
  if (allow_v2 && v2_enabled() && ptr_aligned_16(dx_out)) {
    const int var = (kEnableB7Dbw && v3_persist_enabled()) ? 3 : 0;
    return launch_b7_variant(
        var, L, Ls, Ls, eps_in, add_res, add_dz, preserve_fp32_res,
        z_in, dxg, planes_buf, dl, dr, dy, mask_u8, w1, gi, bi, bg_bias, dx_out, stream);
  }
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + 63) / 64;
  CUtensorMap map_w1{}, map_planes{}, map_dl{}, map_dr{};
  if (!encode_w1_b7_map(&map_w1, w1) ||
      !encode_planes_32x64_map(&map_planes, planes_buf, static_cast<uint64_t>(Ts_i), "b7_planes") ||
      !encode_c128_32x64_map(&map_dl, dl, static_cast<uint64_t>(Ts_i), "b7_dl") ||
      !encode_c128_32x64_map(&map_dr, dr, static_cast<uint64_t>(Ts_i), "b7_dr")) {
    return 2;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int grid = nchunks_64;
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const FastDiv fdLs = FastDiv::make(Ls);
  auto go_fn = [&](auto fn) -> cudaError_t {
    cudaError_t es = ensure_smem(fn, b7_p::SMEM);
    if (es != cudaSuccess) return es;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(b7_p::NTHR), b7_p::SMEM, stream, pdl, fn,
        L, Ls, Ts_i, nchunks_64, eps_in, fdLs,
        map_w1, map_planes, map_dl, map_dr,
        z_in, dxg, dy, mask_u8, gi, bi, bg_bias, dx_out);
  };
  cudaError_t e = add_res
      ? (preserve_fp32_res
          ? (add_dz ? go_fn(tm_persist_b7<true,  true,  true>)  : go_fn(tm_persist_b7<true,  false, true>))
          : (add_dz ? go_fn(tm_persist_b7<true,  true,  false>) : go_fn(tm_persist_b7<true,  false, false>)))
      : (preserve_fp32_res
          ? (add_dz ? go_fn(tm_persist_b7<false, true,  true>)  : go_fn(tm_persist_b7<false, false, true>))
          : (add_dz ? go_fn(tm_persist_b7<false, true,  false>) : go_fn(tm_persist_b7<false, false, false>)));
  return (e == cudaSuccess) ? 0 : 6;
}

}  // namespace tc2_tm_persist_sm90

// Internal hidden cross-TU hooks (clipped to local:* by tc2_trunk.ver).
extern "C" {

int tc2_sm90_tm_persist_enabled(void) {
  static const bool enabled = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_TM_PERSIST", "TC2_TRUNK_SM90_TM_PERSIST");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return enabled ? 1 : 0;
}

int tc2_sm90_tm_persist_warmup(int dev) {
  if (!tc2_sm90_tm_persist_enabled()) return 0;
  return (tc2_tm_persist_sm90::warmup_persist_impl(dev) == cudaSuccess) ? 0 : 6;
}

int tc2_sm90_tm_persist_k1(
    int L, int Ls, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k1_persist(
      L, Ls, eps_in,
      static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
      static_cast<bf*>(planes_buf), static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_persist_k1_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream) {
  using namespace tc2_tm_persist_sm90;
  if (Ls_ab == Ls_tri) {
    return launch_k1_persist(
        L, Ls_tri, eps_in,
        static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
        static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
        static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
        static_cast<bf*>(planes_buf), static_cast<cudaStream_t>(stream));
  }
  return launch_k1_v2_ab(
      L, Ls_tri, Ls_ab, eps_in,
      static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
      static_cast<bf*>(planes_buf), static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_persist_k3(
    int L, int Ls, float eps_in, float eps_out, int add_res, int save_gp,
    const void* tri, const void* z_in, const void* mask_u8,
    const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* g_out_cache, void* y_proj_cache, void* z_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k3_persist(
      L, Ls, eps_in, eps_out, add_res != 0, save_gp != 0,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(g_out_cache), static_cast<bf*>(y_proj_cache),
      static_cast<bf*>(z_out), static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_persist_b1(
    int L, int Ls, float eps_out,
    const void* tri, const void* g_out_cache, const void* y_proj_cache, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo, const void* go,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b1_persist(
      L, Ls, eps_out,
      static_cast<const bf*>(tri), static_cast<const bf*>(g_out_cache),
      static_cast<const bf*>(y_proj_cache), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask_u8), static_cast<const bf*>(wo),
      static_cast<const bf*>(wgo), static_cast<const float*>(go),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out), static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_persist_b1_recomp(
    int L, int Ls, float eps_in, float eps_out,
    const void* tri, const void* z_in, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b1_recomp_persist(
      L, Ls, eps_in, eps_out,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask_u8), static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out), static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_persist_b7(
    int L, int Ls, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b7_persist(
      L, Ls, eps_in, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
      static_cast<const bf*>(z_in), static_cast<const bf*>(dxg),
      static_cast<const bf*>(planes_buf), static_cast<const bf*>(dl), static_cast<const bf*>(dr),
      static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<bf*>(dx_out), static_cast<cudaStream_t>(stream));
}

int tc2_sm90_tm_persist_b7_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  if (Ls_ab == Ls_tri) {
    return launch_b7_persist(
        L, Ls_tri, eps_in, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
        static_cast<const bf*>(z_in), static_cast<const bf*>(dxg),
        static_cast<const bf*>(planes_buf), static_cast<const bf*>(dl), static_cast<const bf*>(dr),
        static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8),
        static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
        static_cast<const float*>(bg_bias), static_cast<bf*>(dx_out), static_cast<cudaStream_t>(stream));
  }
  const int var = (kEnableB7Dbw && v3_persist_enabled()) ? 3 : 0;
  return launch_b7_variant(
      var, L, Ls_tri, Ls_ab, eps_in, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
      static_cast<const bf*>(z_in), static_cast<const bf*>(dxg),
      static_cast<const bf*>(planes_buf), static_cast<const bf*>(dl), static_cast<const bf*>(dr),
      static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<bf*>(dx_out), static_cast<cudaStream_t>(stream));
}

}  // extern "C"

#ifdef TC2_SM90A_TM_PERSIST_TEST_API
#define TMP_EXPORT __attribute__((visibility("default")))
extern "C" {

TMP_EXPORT int tc2_tmp_test_warmup() {
  return (tc2_tm_persist_sm90::warmup_persist_impl(-1) == cudaSuccess) ? 0 : 1;
}

TMP_EXPORT int tc2_tmp_test_max_blocks(int which) {
  using namespace tc2_tm_persist_sm90;
  switch (which) {
    case 0: return max_active_blocks(tm_persist_k1, k1_p::NTHR, k1_p::SMEM);
    case 1: return max_active_blocks(tm_persist_k3<true, true, false>, k3_p::NTHR, k3_p::SMEM);
    case 2: return max_active_blocks(tm_persist_k3<true, true, true>,  k3_p::NTHR, k3_p::SMEM);
    case 3: return max_active_blocks(tm_persist_b1<true>, b1_p::NTHR, b1_p::SMEM);
    case 4: return max_active_blocks(tm_persist_b7<true, false, false>, b7_p::NTHR, b7_p::SMEM);
    case 5: return max_active_blocks(tm_persist_b1_recomp<true>, b1r_p::NTHR, b1r_p::SMEM);
    case 10: return max_active_blocks(tm_persist_k1_v2<false, false, false>, k1_v2::NTHR, k1_v2::SMEM);
    case 20: return max_active_blocks(tm_persist_k3_2cta_pin<true, true, false>, k3_2cta_pin::NTHR, k3_2cta_pin::SMEM);
    case 22: return max_active_blocks(tm_persist_b1_recomp_2cta_pin<true>, b1r_2cta_pin::NTHR, b1r_2cta_pin::SMEM);
    case 24: return max_active_blocks(tm_persist_b7_3cta_noef<true, false, false, false>, b7_p::NTHR, b7_p::SMEM);
    // W16-4 occupancy probes (shipped winners only)
    case 32: return max_active_blocks(tm_persist_b7_3cta_dbw<true, false, false, false>, b7_3cta_dbw::NTHR, b7_3cta_dbw::SMEM);
    case 36: return max_active_blocks(tm_persist_b1_recomp_2cta_pin_db<true>, b1r_2cta_pin::NTHR, b1r_2cta_pin::SMEM);
    default: return -1;
  }
}

TMP_EXPORT void tc2_tmp_test_reset_tma_cache() {
  tc2_tm_persist_sm90::global_tma_pool().reset();
}

TMP_EXPORT void tc2_tmp_test_tma_cache_stats(uint64_t* hits, uint64_t* misses, uint64_t* encodes) {
  tc2_tm_persist_sm90::global_tma_pool().stats(hits, misses, encodes);
}

TMP_EXPORT int tc2_tmp_test_k1(
    int L, int Ls, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k1_persist(
      L, Ls, eps_in,
      static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
      static_cast<bf*>(planes_buf), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_k1_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream) {
  return tc2_sm90_tm_persist_k1_ab(
      L, Ls_tri, Ls_ab, eps_in, z_in, mask_u8, w1, gi, bi, bg_bias, bp_bias, planes_buf, stream);
}

TMP_EXPORT int tc2_tmp_test_k3(
    int L, int Ls, float eps_in, float eps_out, int add_res, int save_gp,
    const void* tri, const void* z_in, const void* mask_u8,
    const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* g_out_cache, void* y_proj_cache, void* z_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k3_persist(
      L, Ls, eps_in, eps_out, add_res != 0, save_gp != 0,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(g_out_cache), static_cast<bf*>(y_proj_cache),
      static_cast<bf*>(z_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_k3_variant(
    int /*unused_db*/, int L, int Ls, float eps_in, float eps_out, int add_res, int save_gp,
    const void* tri, const void* z_in, const void* mask_u8,
    const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* g_out_cache, void* y_proj_cache, void* z_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k3_2cta_pin_impl(
      L, Ls, eps_in, eps_out, add_res != 0, save_gp != 0,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(g_out_cache), static_cast<bf*>(y_proj_cache),
      static_cast<bf*>(z_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_b1(
    int L, int Ls, float eps_out,
    const void* tri, const void* g_out_cache, const void* y_proj_cache, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo, const void* go,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b1_persist(
      L, Ls, eps_out,
      static_cast<const bf*>(tri), static_cast<const bf*>(g_out_cache),
      static_cast<const bf*>(y_proj_cache), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask_u8), static_cast<const bf*>(wo),
      static_cast<const bf*>(wgo), static_cast<const float*>(go),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_b1_recomp(
    int L, int Ls, float eps_in, float eps_out,
    const void* tri, const void* z_in, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b1_recomp_persist(
      L, Ls, eps_in, eps_out,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask_u8), static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_b1_recomp_variant(
    int use_db, int L, int Ls, float eps_in, float eps_out,
    const void* tri, const void* z_in, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b1r_2cta_pin_impl(
      use_db != 0, L, Ls, eps_in, eps_out,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask_u8), static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_b7(
    int L, int Ls, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b7_persist(
      L, Ls, eps_in, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
      static_cast<const bf*>(z_in), static_cast<const bf*>(dxg),
      static_cast<const bf*>(planes_buf), static_cast<const bf*>(dl), static_cast<const bf*>(dr),
      static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<bf*>(dx_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_b7_variant(
    int variant, int L, int Ls_tri, int Ls_ab, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b7_variant(
      variant, L, Ls_tri, Ls_ab, eps_in, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
      static_cast<const bf*>(z_in), static_cast<const bf*>(dxg),
      static_cast<const bf*>(planes_buf), static_cast<const bf*>(dl), static_cast<const bf*>(dr),
      static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<bf*>(dx_out), static_cast<cudaStream_t>(stream));
}

TMP_EXPORT int tc2_tmp_test_b7_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream) {
  return tc2_sm90_tm_persist_b7_ab(
      L, Ls_tri, Ls_ab, eps_in, add_res, add_dz, preserve_fp32_res,
      z_in, dxg, planes_buf, dl, dr, dy, mask_u8, w1, gi, bi, bg_bias, dx_out, stream);
}

TMP_EXPORT int tc2_tmp_test_k1_v1(
    int L, int Ls, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k1_persist(
      L, Ls, eps_in,
      static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
      static_cast<bf*>(planes_buf), static_cast<cudaStream_t>(stream), false);
}

TMP_EXPORT int tc2_tmp_test_k3_v1(
    int L, int Ls, float eps_in, float eps_out, int add_res, int save_gp,
    const void* tri, const void* z_in, const void* mask_u8,
    const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* g_out_cache, void* y_proj_cache, void* z_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_k3_persist(
      L, Ls, eps_in, eps_out, add_res != 0, save_gp != 0,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(g_out_cache), static_cast<bf*>(y_proj_cache),
      static_cast<bf*>(z_out), static_cast<cudaStream_t>(stream), false);
}

TMP_EXPORT int tc2_tmp_test_b1_recomp_v1(
    int L, int Ls, float eps_in, float eps_out,
    const void* tri, const void* z_in, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b1_recomp_persist(
      L, Ls, eps_in, eps_out,
      static_cast<const bf*>(tri), static_cast<const bf*>(z_in), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask_u8), static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out), static_cast<cudaStream_t>(stream), false);
}

TMP_EXPORT int tc2_tmp_test_b7_v1(
    int L, int Ls, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream) {
  using namespace tc2_tm_persist_sm90;
  return launch_b7_persist(
      L, Ls, eps_in, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
      static_cast<const bf*>(z_in), static_cast<const bf*>(dxg),
      static_cast<const bf*>(planes_buf), static_cast<const bf*>(dl), static_cast<const bf*>(dr),
      static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8),
      static_cast<const bf*>(w1), static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(bg_bias), static_cast<bf*>(dx_out), static_cast<cudaStream_t>(stream), false);
}

}  // extern "C"
#endif  // TC2_SM90A_TM_PERSIST_TEST_API
