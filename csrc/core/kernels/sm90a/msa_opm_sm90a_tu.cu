// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Translation unit for Hopper (sm_90a) TMA + WGMMA OuterProductMean.
// Zero TC2_EXPORTs. Zero raw allocations. Zero cuBLAS calls.

#include "afm_env.hpp"
#include "msa_opm_sm90a.cuh"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>

namespace tc2::trunk::opm_sm90a {
namespace {

inline bool aligned16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline bool w14_7_enabled() noexcept {
  const char* v = ariax_formers::afm_getenv("AFM_SM90_OPM_SB_WGMMA", "TC2_TRUNK_SM90_OPM_SB_WGMMA");
  return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

inline bool env_bool(const char* afm_name, const char* legacy_name, bool def) noexcept {
  const char* v = ariax_formers::afm_getenv(afm_name, legacy_name);
  if (v == nullptr || v[0] == '\0') return def;
  if (v[0] == '1' && v[1] == '\0') return true;
  if (v[0] == '0' && v[1] == '\0') return false;
  return def;
}

inline int pick_bj_fwd(int L, bool v2_on) noexcept {
  const char* s = getenv("TC2_TRUNK_SM90_OPM_BJ");
  if (s != nullptr) {
    const int k = atoi(s);
    if (k >= 1 && k <= kBjMax) return k;
  }
  if (!v2_on) return (L <= 256) ? 4 : 8;
  if (L <= 256) return 4;
  int best = 8;
  float best_eff = -1.0f;
  const int im = (L + kBm - 1) / kBm;
  // Maximize CTA wave efficiency across H100 (132 SMs x 2 CTAs/SM = 264 slots/wave);
  // break near-ties toward larger bj for better sL reuse.
  for (int bj = 4; bj <= kBjMax; ++bj) {
    const int ctas = im * ((L + bj - 1) / bj);
    const int waves = (ctas + 263) / 264;
    const float eff = static_cast<float>(ctas) / static_cast<float>(waves * 264);
    if (eff > best_eff + 0.005f || (fabsf(eff - best_eff) <= 0.005f && bj > best)) {
      best_eff = eff;
      best = bj;
    }
  }
  return best;
}

template <bool PDL, typename Fn, typename... Args>
inline cudaError_t launch_pdl(
    dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Fn fn, Args... args) noexcept {
  return tc2::trunk::l2_pdl::launch_kernel_pdl(grid, block, smem, stream, PDL, fn, args...);
}

inline Tc2Status map_err(cudaError_t e) noexcept {
  if (e == cudaSuccess) return TC2_OK;
  if (e == cudaErrorInvalidValue) return TC2_ERR_INVALID_ARG;
  if (e == cudaErrorMemoryAllocation) return TC2_ERR_OOM;
  if (e == cudaErrorStreamCaptureUnsupported) return TC2_ERR_CAPTURE_UNSAFE;
  return TC2_ERR_CUDA;
}

}  // namespace

bool enabled() noexcept {
  const char* v = getenv("TC2_TRUNK_SM90_OPM");
  return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

cudaError_t warmup(int dev) noexcept {
  int orig = 0;
  cudaError_t e = cudaGetDevice(&orig);
  if (e != cudaSuccess) return e;
  if (dev != orig) {
    e = cudaSetDevice(dev);
    if (e != cudaSuccess) return e;
  }
  auto touch = [&](auto fn, int sm) {
    if (e == cudaSuccess) e = ensure_smem(fn, sm);
  };
  touch(opm_sm90a_fwd_kernel<false, false, false>, kFwdSmemNoPb);
  touch(opm_sm90a_fwd_kernel<false, false, true>,  kFwdSmemNoPb);
  touch(opm_sm90a_fwd_kernel<true,  false, false>, kFwdSmemNoPb);
  touch(opm_sm90a_fwd_kernel<true,  false, true>,  kFwdSmemNoPb);
  touch(opm_sm90a_fwd_kernel<false, true,  false>, kFwdSmemPb);
  touch(opm_sm90a_fwd_kernel<false, true,  true>,  kFwdSmemPb);
  touch(opm_sm90a_fwd_kernel<true,  true,  false>, kFwdSmemPb);
  touch(opm_sm90a_fwd_kernel<true,  true,  true>,  kFwdSmemPb);
  touch(opm_sm90a_bwd_dual_kernel<false, false, false>, kBwdSmemSingle);
  touch(opm_sm90a_bwd_dual_kernel<false, false, true>,  kBwdSmemSingle);
  touch(opm_sm90a_bwd_dual_kernel<true,  false, false>, kBwdSmemSingle);
  touch(opm_sm90a_bwd_dual_kernel<true,  false, true>,  kBwdSmemSingle);
  touch(opm_sm90a_bwd_dual_kernel<false, true,  false>, kBwdSmemDual);
  touch(opm_sm90a_bwd_dual_kernel<false, true,  true>,  kBwdSmemDual);
  touch(opm_sm90a_bwd_dual_kernel<true,  true,  false>, kBwdSmemDual);
  touch(opm_sm90a_bwd_dual_kernel<true,  true,  true>,  kBwdSmemDual);
  const cudaError_t r = (dev != orig) ? cudaSetDevice(orig) : cudaSuccess;
  return (e != cudaSuccess) ? e : r;
}

Tc2Status launch_fwd_s2(
    cudaStream_t stream,
    const __nv_bfloat16* L_proj,
    const __nv_bfloat16* T_flat,
    const __nv_bfloat16* z_in,
    __nv_bfloat16* z_out,
    const float* b_out,
    const float* opm_inv_norm,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    int L, bool add_res, bool use_inv_norm,
    const float* mr_ln_z_scale,
    const float* mr_ln_z_offset,
    const __nv_bfloat16* mr_w_feat2d,
    __nv_bfloat16* mr_pb_out,
    float mr_eps) noexcept {
  const bool emit_pb = (mr_pb_out != nullptr);
  if (!L_proj || !T_flat || !z_out || !b_out || L <= 0 || L > 2048 ||
      (add_res && !z_in) ||
      (emit_pb && (!mr_ln_z_scale || !mr_ln_z_offset || !mr_w_feat2d))) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!aligned16(L_proj) || !aligned16(T_flat) || !aligned16(z_out) ||
      (add_res && !aligned16(z_in)) ||
      (emit_pb && (!aligned16(mr_w_feat2d) || !aligned16(mr_pb_out) ||
                   ((reinterpret_cast<uintptr_t>(mr_ln_z_scale) & 7ULL) != 0ULL) ||
                   ((reinterpret_cast<uintptr_t>(mr_ln_z_offset) & 7ULL) != 0ULL)))) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool v2_on = w14_7_enabled();
  const bool ev1_store = v2_on ? env_bool("AFM_SM90_OPM_EV1_STORE", "TC2_TRUNK_SM90_OPM_EV1_STORE", true) : false;
  const bool t_ev1 = v2_on ? env_bool("AFM_SM90_OPM_T_EV1", "TC2_TRUNK_SM90_OPM_T_EV1", false) : false;
  CUtensorMap tm_tflat{}, tm_zin{}, tm_zout{};
  if (!make_tmap_tflat_2d(&tm_tflat, T_flat, L) ||
      !make_tmap_pair_3d(&tm_zout, z_out, L, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) {
    return TC2_ERR_CUDA;
  }
  if (add_res) {
    if (!make_tmap_pair_3d(&tm_zin, z_in, L, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) {
      return TC2_ERR_CUDA;
    }
  }
  const int bj = pick_bj_fwd(L, v2_on);
  const dim3 grid(static_cast<unsigned>((L + kBm - 1) / kBm), static_cast<unsigned>((L + bj - 1) / bj));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  cudaError_t e = cudaSuccess;
#define OPM_F_L(AR, PB, P, SM) do { \
  auto fn = opm_sm90a_fwd_kernel<AR, PB, P>; \
  e = ensure_smem(fn, SM); \
  if (e == cudaSuccess) { \
    e = launch_pdl<P>(grid, dim3(128), SM, stream, fn, \
        tm_tflat, tm_zin, tm_zout, L_proj, b_out, opm_inv_norm, seq_mask, msa_mask, \
        L, bj, use_inv_norm, mr_ln_z_scale, mr_ln_z_offset, mr_w_feat2d, mr_pb_out, mr_eps, \
        ev1_store, t_ev1); \
  } \
} while (0)
  if (emit_pb) {
    if (add_res) { if (pdl) OPM_F_L(true, true, true, kFwdSmemPb); else OPM_F_L(true, true, false, kFwdSmemPb); }
    else         { if (pdl) OPM_F_L(false, true, true, kFwdSmemPb); else OPM_F_L(false, true, false, kFwdSmemPb); }
  } else {
    if (add_res) { if (pdl) OPM_F_L(true, false, true, kFwdSmemNoPb); else OPM_F_L(true, false, false, kFwdSmemNoPb); }
    else         { if (pdl) OPM_F_L(false, false, true, kFwdSmemNoPb); else OPM_F_L(false, false, false, kFwdSmemNoPb); }
  }
#undef OPM_F_L
  return map_err(e);
}

Tc2Status launch_bwd_dual_s2(
    cudaStream_t stream,
    const __nv_bfloat16* L_proj,
    const __nv_bfloat16* T_flat,
    const __nv_bfloat16* dz_out_a,
    const __nv_bfloat16* dz_out_b,
    __nv_bfloat16* dz_in,
    const float* opm_inv_norm,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    float* dL_f32,
    __nv_bfloat16* dT_out,
    int L, bool write_dz, bool has_dz2,
    bool use_inv_norm, bool add_res, bool add_dz) noexcept {
  if (!L_proj || !T_flat || !dz_out_a || !dL_f32 || !dT_out || L <= 0 || L > 2048 ||
      (write_dz && !dz_in) || (has_dz2 && !dz_out_b)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!aligned16(L_proj) || !aligned16(T_flat) || !aligned16(dz_out_a) || !aligned16(dT_out) ||
      ((reinterpret_cast<uintptr_t>(dL_f32) & 7ULL) != 0ULL) ||
      (write_dz && !aligned16(dz_in)) || (has_dz2 && !aligned16(dz_out_b))) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool v2_on = w14_7_enabled();
  const int j_grp_shift = [&]() {
    if (!v2_on) return -1;
    const char* gs = ariax_formers::afm_getenv("AFM_SM90_OPM_BWD_G3", "TC2_TRUNK_SM90_OPM_BWD_G3");
    if (gs != nullptr && gs[0] != '\0') {
      errno = 0;
      char* end = nullptr;
      const long v = strtol(gs, &end, 10);
      if (errno == 0 && end != gs && *end == '\0' && (v == -1L || (v >= 0L && v <= 30L))) {
        return static_cast<int>(v);
      }
    }
    // Grouping consecutive j's cuts DRAM conflicts at L=617..700 (-2%..-5%) but causes
    // dL_f32 red.v2.f32 contention at L>=768 where dza exceeds 3x L2; keep -1 there.
    return (L >= 512 && L < 768) ? 3 : -1;
  }();
  // Default st_cs_dzin=false: async TMA store of dz_in beat st.cs by ~2 us @ L=800 & ~0.5 us @ L=617.
  const bool st_cs_dzin = v2_on ? env_bool("AFM_SM90_OPM_BWD_ST_CS", "TC2_TRUNK_SM90_OPM_BWD_ST_CS", false) : false;
  const bool ev1_dt = v2_on ? env_bool("AFM_SM90_OPM_BWD_EV1_DT", "TC2_TRUNK_SM90_OPM_BWD_EV1_DT", true) : false;
  const bool t_ev1 = v2_on ? env_bool("AFM_SM90_OPM_T_EV1", "TC2_TRUNK_SM90_OPM_T_EV1", false) : false;
  const CUtensorMapL2promotion bwd_l2p =
      v2_on ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_L2_64B;
  CUtensorMap tm_tflat{}, tm_dza{}, tm_dzb{}, tm_dzin{};
  if (!make_tmap_tflat_2d(&tm_tflat, T_flat, L) ||
      !make_tmap_pair_3d(&tm_dza, dz_out_a, L, CU_TENSOR_MAP_SWIZZLE_128B, bwd_l2p)) {
    return TC2_ERR_CUDA;
  }
  if (has_dz2) {
    if (!make_tmap_pair_3d(&tm_dzb, dz_out_b, L, CU_TENSOR_MAP_SWIZZLE_128B, bwd_l2p)) {
      return TC2_ERR_CUDA;
    }
  }
  if (write_dz && has_dz2 && !add_dz && !st_cs_dzin) {
    if (!make_tmap_pair_3d(&tm_dzin, dz_in, L, CU_TENSOR_MAP_SWIZZLE_128B, bwd_l2p)) {
      return TC2_ERR_CUDA;
    }
  }
  const dim3 grid(static_cast<unsigned>(L));
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  cudaError_t e = cudaSuccess;
#define OPM_B_L(WD, H2, P, SM) do { \
  auto fn = opm_sm90a_bwd_dual_kernel<WD, H2, P>; \
  e = ensure_smem(fn, SM); \
  if (e == cudaSuccess) { \
    e = launch_pdl<P>(grid, dim3(128), SM, stream, fn, \
        tm_tflat, tm_dza, tm_dzb, tm_dzin, L_proj, dz_in, opm_inv_norm, seq_mask, msa_mask, \
        dL_f32, dT_out, L, use_inv_norm, add_res, add_dz, j_grp_shift, st_cs_dzin, ev1_dt, t_ev1); \
  } \
} while (0)
  if (write_dz) {
    if (has_dz2) { if (pdl) OPM_B_L(true, true, true, kBwdSmemDual); else OPM_B_L(true, true, false, kBwdSmemDual); }
    else         { if (pdl) OPM_B_L(true, false, true, kBwdSmemSingle); else OPM_B_L(true, false, false, kBwdSmemSingle); }
  } else {
    if (has_dz2) { if (pdl) OPM_B_L(false, true, true, kBwdSmemDual); else OPM_B_L(false, true, false, kBwdSmemDual); }
    else         { if (pdl) OPM_B_L(false, false, true, kBwdSmemSingle); else OPM_B_L(false, false, false, kBwdSmemSingle); }
  }
#undef OPM_B_L
  return map_err(e);
}

}  // namespace tc2::trunk::opm_sm90a
