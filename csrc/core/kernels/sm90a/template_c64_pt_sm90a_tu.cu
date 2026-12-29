// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Translation unit for Hopper (sm_90a) C=64 TemplatePairStack PairTransition
// (cherry-picked from verified W10B-COMMON-WGMMA winner). Zero TC2_EXPORTs.

#include "template_c64_pt_sm90a.cuh"

#include <stdlib.h>

namespace tc2_tmpl64_sm90_pt {
namespace {

inline int persistent_grid(int dev, uint32_t total_tiles, int ctas_per_sm) noexcept {
  const int cap = cached_sm_count(dev) * ctas_per_sm;
  return (total_tiles < static_cast<uint32_t>(cap)) ? static_cast<int>(total_tiles) : cap;
}

inline bool aligned16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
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
  // Opt-in only (TC2_TRUNK_SM90_T64_PT=1): standalone parity is cos=1.00000000
  // (max_err_vs_fp32 == pt64_fwd_v3), 0 spills, 0 sanitizer errors, -39%..-45% faster;
  // however AF2 TemplatePairStack amplifies 1e-4 / 0.002% 1-ULP Hopper WGMMA FP22
  // accumulator rounding into 48-block EVO_PAR loss/grad drift (gcos=0.43..0.51).
  const char* v = getenv("TC2_TRUNK_SM90_T64_PT");
  return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

cudaError_t warmup(int dev) noexcept {
  int orig = 0;
  cudaError_t e = cudaGetDevice(&orig);
  if (e != cudaSuccess) return e;
  if (dev != orig) {
    e = cudaSetDevice(dev);
    if (e != cudaSuccess) return e;
  }
  auto touch = [&](auto fn) {
    if (e == cudaSuccess) e = ensure_smem(fn, kPt64Smem);
  };
  touch(t64_pt_sm90_fwd_kernel<false, false, false>);
  touch(t64_pt_sm90_fwd_kernel<false, false, true>);
  touch(t64_pt_sm90_fwd_kernel<false, true,  false>);
  touch(t64_pt_sm90_fwd_kernel<false, true,  true>);
  touch(t64_pt_sm90_fwd_kernel<true,  false, false>);
  touch(t64_pt_sm90_fwd_kernel<true,  false, true>);
  touch(t64_pt_sm90_fwd_kernel<true,  true,  false>);
  touch(t64_pt_sm90_fwd_kernel<true,  true,  true>);
  touch(t64_pt_sm90_bwd_kernel<false, false, false>);
  touch(t64_pt_sm90_bwd_kernel<false, false, true>);
  touch(t64_pt_sm90_bwd_kernel<false, true,  false>);
  touch(t64_pt_sm90_bwd_kernel<false, true,  true>);
  touch(t64_pt_sm90_bwd_kernel<true,  false, false>);
  touch(t64_pt_sm90_bwd_kernel<true,  false, true>);
  touch(t64_pt_sm90_bwd_kernel<true,  true,  false>);
  touch(t64_pt_sm90_bwd_kernel<true,  true,  true>);
  const cudaError_t r = (dev != orig) ? cudaSetDevice(orig) : cudaSuccess;
  return (e != cudaSuccess) ? e : r;
}

Tc2Status launch_fwd_batch(
    void* stream_v, int dev, const void* w_block_ptr, uint8_t add_res, uint8_t save,
    const void* z_in, int64_t z_in_t_stride_bf,
    void* z_out, int64_t z_out_t_stride_bf,
    const uint8_t* seq_mask,
    void* relu_1bit, int64_t relu_t_stride_u32,
    void* st_in, int64_t st_t_stride_f32,
    int L, int N_tmpl, float eps) noexcept {
  if (!w_block_ptr || !z_in || !z_out || L <= 0 || L > 2048 || N_tmpl <= 0) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!aligned16(w_block_ptr) || !aligned16(z_in) || !aligned16(z_out) ||
      ((z_in_t_stride_bf & 7) != 0) || ((z_out_t_stride_bf & 7) != 0) ||
      (save && relu_1bit && !aligned16(relu_1bit)) ||
      (save && relu_1bit && ((relu_t_stride_u32 & 3) != 0)) ||
      (save && st_in && ((reinterpret_cast<uintptr_t>(st_in) & 7ULL) != 0ULL)) ||
      (save && st_in && ((st_t_stride_f32 & 1) != 0))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t T = static_cast<uint32_t>(L) * static_cast<uint32_t>(L);
  const int g = persistent_grid(dev, ((T + 127u) / 128u) * static_cast<uint32_t>(N_tmpl), 2);
  const FastDiv fdL = FastDiv::make(L);
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  auto stream = static_cast<cudaStream_t>(stream_v);
  const Pt64W w = unpack_pt64(static_cast<const uint8_t*>(w_block_ptr) + kBlkPtOffset);
  cudaError_t e = cudaSuccess;
#define PF_L(SV, AR, P) do { \
  auto fn = t64_pt_sm90_fwd_kernel<SV, AR, P>; \
  e = ensure_smem(fn, kPt64Smem); \
  if (e == cudaSuccess) { \
    e = launch_pdl<P>(dim3(g), dim3(256), kPt64Smem, stream, fn, \
        static_cast<const bf*>(z_in), z_in_t_stride_bf, static_cast<bf*>(z_out), z_out_t_stride_bf, \
        static_cast<uint32_t*>(relu_1bit), relu_t_stride_u32, static_cast<float*>(st_in), st_t_stride_f32, \
        seq_mask, w.ln_s, w.ln_o, w.w1, w.b1, w.w2, w.b2, T, fdL, N_tmpl, eps); \
  } \
} while (0)
  if (save) {
    if (add_res) { if (pdl) PF_L(true, true, true); else PF_L(true, true, false); }
    else         { if (pdl) PF_L(true, false, true); else PF_L(true, false, false); }
  } else {
    if (add_res) { if (pdl) PF_L(false, true, true); else PF_L(false, true, false); }
    else         { if (pdl) PF_L(false, false, true); else PF_L(false, false, false); }
  }
#undef PF_L
  return map_err(e);
}

Tc2Status launch_bwd_batch(
    void* stream_v, int dev, const void* w_block_ptr, uint8_t add_res, uint8_t add_dz,
    const void* z_in, int64_t z_in_t_stride_bf,
    const void* dy_in, int64_t dy_t_stride_bf,
    void* dz_in, int64_t dz_t_stride_bf,
    const uint8_t* seq_mask,
    const void* relu_1bit, int64_t relu_t_stride_u32,
    const void* st_in, int64_t st_t_stride_f32,
    int L, int N_tmpl, float eps) noexcept {
  if (!w_block_ptr || !z_in || !dy_in || !dz_in || !relu_1bit || L <= 0 || L > 2048 || N_tmpl <= 0) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!aligned16(w_block_ptr) || !aligned16(z_in) || !aligned16(dy_in) || !aligned16(dz_in) ||
      !aligned16(relu_1bit) || ((z_in_t_stride_bf & 7) != 0) || ((dy_t_stride_bf & 7) != 0) ||
      ((dz_t_stride_bf & 7) != 0) || ((relu_t_stride_u32 & 3) != 0) ||
      (st_in && ((reinterpret_cast<uintptr_t>(st_in) & 7ULL) != 0ULL)) ||
      (st_in && ((st_t_stride_f32 & 1) != 0))) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t T = static_cast<uint32_t>(L) * static_cast<uint32_t>(L);
  const int g = persistent_grid(dev, ((T + 127u) / 128u) * static_cast<uint32_t>(N_tmpl), 2);
  const FastDiv fdL = FastDiv::make(L);
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  auto stream = static_cast<cudaStream_t>(stream_v);
  const Pt64W w = unpack_pt64(static_cast<const uint8_t*>(w_block_ptr) + kBlkPtOffset);
  cudaError_t e = cudaSuccess;
#define PB_L(AR, AD, P) do { \
  auto fn = t64_pt_sm90_bwd_kernel<AR, AD, P>; \
  e = ensure_smem(fn, kPt64Smem); \
  if (e == cudaSuccess) { \
    e = launch_pdl<P>(dim3(g), dim3(256), kPt64Smem, stream, fn, \
        static_cast<const bf*>(z_in), z_in_t_stride_bf, static_cast<const bf*>(dy_in), dy_t_stride_bf, \
        static_cast<const uint32_t*>(relu_1bit), relu_t_stride_u32, static_cast<const float*>(st_in), st_t_stride_f32, \
        seq_mask, w.ln_s, w.w1, w.w2, static_cast<bf*>(dz_in), dz_t_stride_bf, T, fdL, N_tmpl, eps); \
  } \
} while (0)
  if (add_res && add_dz) { if (pdl) PB_L(true, true, true); else PB_L(true, true, false); }
  else if (add_res)      { if (pdl) PB_L(true, false, true); else PB_L(true, false, false); }
  else if (add_dz)       { if (pdl) PB_L(false, true, true); else PB_L(false, true, false); }
  else                   { if (pdl) PB_L(false, false, true); else PB_L(false, false, false); }
#undef PB_L
  return map_err(e);
}

}  // namespace tc2_tmpl64_sm90_pt
