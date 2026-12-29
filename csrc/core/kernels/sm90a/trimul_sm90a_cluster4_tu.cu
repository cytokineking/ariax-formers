// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0
// Standalone isolated device TU for Wave 7 Hopper sm_90a Exact-16-Bit TriMul (V5 Final Champ).
#include "trimul_sm90a_cluster4.cuh"
#include "../../abi/tc2_arch_ops.h"
#include "../../core/tc2_l2_pdl.cuh"
#include "../../core/tc2_weight_layout.hpp"

#include <climits>
#include <cstdlib>

// Weak cross-TU hooks to W10B-TM-PERSIST (strong in libtc2_trunk_sm90a*.so; null in standalone C4 microbench).
extern "C" {
__attribute__((weak)) int tc2_sm90_tm_persist_enabled(void);
__attribute__((weak)) int tc2_sm90_tm_persist_k1(
    int L, int Ls, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream);
__attribute__((weak)) int tc2_sm90_tm_persist_k3(
    int L, int Ls, float eps_in, float eps_out, int add_res, int save_gp,
    const void* tri, const void* z_in, const void* mask_u8,
    const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* g_out_cache, void* y_proj_cache, void* z_out, void* stream);
__attribute__((weak)) int tc2_sm90_tm_persist_b1(
    int L, int Ls, float eps_out,
    const void* tri, const void* g_out_cache, const void* y_proj_cache, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo, const void* go,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream);
__attribute__((weak)) int tc2_sm90_tm_persist_b7(
    int L, int Ls, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream);
// Weak cross-TU hooks to W10C-H100-TM-K2B2 (L >= 208 exact-BF16 TMA K2/B2).
__attribute__((weak)) int tc2_sm90_tm_k2_tma_enabled(void);
__attribute__((weak)) int tc2_sm90_tm_k2_tma_fwd(
    int L, int Ls, int outgoing,
    const void* A, const void* B, const void* mask_u8,
    void* out, float out_scale, void* stream);
__attribute__((weak)) int tc2_sm90_tm_b2_tma_joint_dadb(
    int L, int Ls, int outgoing,
    const void* dT, const void* A, const void* B, const void* mask_u8,
    void* dA, void* dB, float out_scale, void* stream);
}  // extern "C"

namespace tc2_tm_c4_sm90 {

// ===========================================================================
// W17-1: Explicit zero-spill specializations for the 5 kernels that spilled
// under cu13.5 ptxas -v (V16-QUAL h100_p2/SUMMARY.md):
//   - tm_v5_k3_2wg_3cta<false, true,  true, false> (was 56/28 B @ 80 regs)
//   - tm_v5_k3_2wg_3cta<false, false, true, false> (was 36/24 B @ 80 regs)
//   - tm_v5_k3_2wg_3cta<true,  false, true, false> (was 24/12 B @ 80 regs)
//   - tm_c4_b7alg_bm64_1wg<false, true, false>     (was  8/8  B @ 128 regs)
//   - tm_c4_b7alg_bm64_1wg_hp<false, true, false>  (was 20/16 B @ 128 regs)
// Preserves exact math, exact occupancy (3 CTAs/SM k3 @ stock 65,536 B SMEM, 4 CTAs/SM b7alg),
// and zero ODR conflict with pair_cross_fuse_sm90a_tu.cu (separate namespace).
// ===========================================================================
template <bool ADD_RES, bool HAS_DROP, bool EVICT_TRI>
__device__ __forceinline__ void tm_v5_k3_2wg_3cta_nospill_body(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, float eps_out, FastDiv fdLs,
    const bf* __restrict__ tri, const bf* __restrict__ z_in,
    const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ wo, const bf* __restrict__ wgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ z_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k3_v5;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_64) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sW = base, sZ = base + SMEM_W, sTri = base + SMEM_W + SMEM_Z;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const uint32_t w_nh = static_cast<uint32_t>(wg * 8192);
  bool okA, okB;
  tc2::trunk::l2_pdl::pdl_wait();
  {
    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    okA = sp.live(rl, L, mask_u8);
    okB = sp.live(rh, L, mask_u8);
    load_64x128_pad_cp<NTHR, false>(sZ, z_in, sp, L, mask_u8, tid);
  }
  load_tri_128x64_pad_cp<NTHR, EVICT_TRI>(sTri, tri, tile * BT, Ts_i, tid);
  load_w128_cp<NTHR>(sW, wgo, tid);
  cp_commit(); cp_wait<0>(); fence_proxy_async(); __syncthreads();

  if (wg == 0) {
    uint8_t* sz_p = raw + SMEM_W;
    ln_row_64_swz(sz_p, sz_p + BT * 128, sz_p, sz_p + BT * 128, rl, rh, t4, okA, okB, gi, bi, eps_in);
  } else {
    float mu_d[2], rs_d[2];
    ln_tri_64_to_row<true>(sTri, sTri, go, bo_ln, wiw, lane, eps_out, okA, okB, mu_d, rs_d, 2);
  }
  fence_proxy_async(); __syncthreads();

  const uint32_t ok_pk = (okA ? 1u : 0u) | (okB ? 2u : 0u);
  // sZ (16 KiB) is dead once both gate wgmma halves complete -> stash g_pk[0..15]
  // bank-conflict-free in sZ (0 live g_pk regs across wo load, proj wgmma & epilogue!).
  // For ADD_RES=true, load z_in into dead sW (32 KiB) after proj wgmma completes,
  // preserving stock 65,536 B SMEM and exact bf16x2 residual add semantics.
  uint32_t g_tmp[8];
  uint32_t* sGpk = reinterpret_cast<uint32_t*>(raw + SMEM_W);
  {
    float ag[16];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      if (kb == 0) mma_ss_n32_c<0, 0, 0>(ag, desc_k128(sZ), desc_k128(sW + w_nh));
      else mma_ss_n32_c<0, 0, 1>(ag, desc_k128(sZ + (kb >> 2) * 8192 + (kb & 3) * 32),
                                 desc_k128(sW + w_nh + (kb >> 2) * 16384 + (kb & 3) * 32));
    }
    wg_commit(); wg_wait<0>(); fence_regs(ag);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = wg * 64 + 8 * i + 2 * t4;
      const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
      g_tmp[2 * i + 0] = (ok_pk & 1u) ? pack2(sigmoid_f32(ag[4 * i + 0] + bgv.x), sigmoid_f32(ag[4 * i + 1] + bgv.y)) : 0u;
      g_tmp[2 * i + 1] = (ok_pk & 2u) ? pack2(sigmoid_f32(ag[4 * i + 2] + bgv.x), sigmoid_f32(ag[4 * i + 3] + bgv.y)) : 0u;
    }
  }
  {
    float ag[16];
    const uint32_t w_sub = w_nh + 4096u;
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      if (kb == 0) mma_ss_n32_c<0, 0, 0>(ag, desc_k128(sZ), desc_k128(sW + w_sub));
      else mma_ss_n32_c<0, 0, 1>(ag, desc_k128(sZ + (kb >> 2) * 8192 + (kb & 3) * 32),
                                 desc_k128(sW + w_sub + (kb >> 2) * 16384 + (kb & 3) * 32));
    }
    wg_commit(); wg_wait<0>(); fence_regs(ag);
    __syncthreads();  // all gate wgmma reads of sZ/sW completed
#pragma unroll
    for (int k = 0; k < 8; ++k) sGpk[k * NTHR + tid] = g_tmp[k];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = wg * 64 + 32 + 8 * i + 2 * t4;
      const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
      sGpk[(8 + 2 * i + 0) * NTHR + tid] = (ok_pk & 1u) ? pack2(sigmoid_f32(ag[4 * i + 0] + bgv.x), sigmoid_f32(ag[4 * i + 1] + bgv.y)) : 0u;
      sGpk[(8 + 2 * i + 1) * NTHR + tid] = (ok_pk & 2u) ? pack2(sigmoid_f32(ag[4 * i + 2] + bgv.x), sigmoid_f32(ag[4 * i + 3] + bgv.y)) : 0u;
    }
  }
  load_w128_cp<NTHR>(sW, wo, tid);
  cp_commit();
  cp_wait<0>(); fence_proxy_async(); __syncthreads();

  uint32_t j_pk = 0u;
  if constexpr (HAS_DROP) {
    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    j_pk = static_cast<uint32_t>(sp.j_of(rl)) | (static_cast<uint32_t>(sp.j_of(rh)) << 16);
  }
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
#pragma unroll
  for (int sh = 0; sh < 2; ++sh) {
    float ap[16];
    const uint32_t w_sub = static_cast<uint32_t>(((threadIdx.x >> 7) * 8192) + sh * 4096);
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      if (kb == 0) mma_ss_n32_c<0, 0, 0>(ap, desc_k128(sTri), desc_k128(sW + w_sub));
      else mma_ss_n32_c<0, 0, 1>(ap, desc_k128(sTri + (kb >> 2) * 8192 + (kb & 3) * 32),
                                 desc_k128(sW + w_sub + (kb >> 2) * 16384 + (kb & 3) * 32));
    }
    wg_commit(); wg_wait<0>(); fence_regs(ap);
    const int e_tid = threadIdx.x, e_wg = e_tid >> 7, e_t4 = e_tid & 3;
    const bool e_okA = (ok_pk & 1u) != 0u, e_okB = (ok_pk & 2u) != 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int gi_i = sh * 4 + i, col = e_wg * 64 + 8 * gi_i + 2 * e_t4;
      const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int slot = (2 * gi_i + hf) * NTHR + e_tid;
        if (!(hf ? e_okB : e_okA)) { sGpk[slot] = 0u; continue; }
        const uint32_t pv = pack2(ap[4 * i + 2 * hf] + bov.x, ap[4 * i + 2 * hf + 1] + bov.y);
        uint32_t opk = mul_bf16x2(pv, sGpk[slot]);
        if constexpr (HAS_DROP) {
          const float2 ov = bf2f(opk);
          const uint32_t jj = hf ? (j_pk >> 16) : (j_pk & 0xffffu);
          const uint16_t k2 = load_keep_u8x2(keep_u8 + jj * C + col);
          opk = pack2(apply_drop_f32(ov.x, static_cast<uint8_t>(k2 & 0xffu), kr),
                      apply_drop_f32(ov.y, static_cast<uint8_t>(k2 >> 8), kr));
        }
        sGpk[slot] = opk;
      }
    }
  }
  __syncthreads();  // sW (32 KiB) and sTri (16 KiB) are completely dead now
  if constexpr (ADD_RES) {
    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    load_64x128_pad_cp<NTHR, true>(sW, z_in, sp, L, mask_u8, tid);
    cp_commit(); cp_wait<0>(); fence_proxy_async(); __syncthreads();
  }
  {
    const int e_tid = threadIdx.x, e_wg = e_tid >> 7, e_wiw = (e_tid >> 5) & 3, e_ln = e_tid & 31;
    const int e_lrow = 16 * e_wiw + (e_ln & 7) + 8 * ((e_ln >> 3) & 1), e_lcol8 = e_ln >> 4;
    const uint32_t e_wnh = static_cast<uint32_t>(e_wg * 8192);
#pragma unroll
    for (int sh = 0; sh < 2; ++sh) {
#pragma unroll
      for (int kq = 0; kq < 2; ++kq) {
        const int b0 = (sh * 4 + 2 * kq) * 2;
        const uint32_t loc = e_wnh + swz128(e_lrow, (2 * (sh * 2 + kq) + e_lcol8) * 16);
        uint32_t o0 = sGpk[(b0 + 0) * NTHR + e_tid];
        uint32_t o1 = sGpk[(b0 + 1) * NTHR + e_tid];
        uint32_t o2 = sGpk[(b0 + 2) * NTHR + e_tid];
        uint32_t o3 = sGpk[(b0 + 3) * NTHR + e_tid];
        if constexpr (ADD_RES) {
          uint32_t z4[4];
          ldsm_x4(sW + loc, z4);
          o0 = add_bf16x2(o0, z4[0]);
          o1 = add_bf16x2(o1, z4[1]);
          o2 = add_bf16x2(o2, z4[2]);
          o3 = add_bf16x2(o3, z4[3]);
        }
        stsm_x4(sTri + loc, o0, o1, o2, o3);
      }
    }
  }
  __syncthreads();
  {
    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    uint8_t* stri_p = raw + SMEM_W + SMEM_Z;
    store_64x128_pad_swz<NTHR, false, true>(z_out, stri_p, stri_p + BT * 128, sp, L, tid);
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#else
  (void)L; (void)Ls; (void)Ts_i; (void)nchunks_64; (void)eps_in; (void)eps_out; (void)fdLs;
  (void)tri; (void)z_in; (void)mask_u8; (void)wo; (void)wgo; (void)gi; (void)bi; (void)go;
  (void)bo_ln; (void)bo_bias; (void)bgo_bias; (void)keep_u8; (void)kr_ptr; (void)z_out;
#endif
}

template <>
__global__ void __launch_bounds__(k3_v5::NTHR, 3)
tm_v5_k3_2wg_3cta<false, true, true, false>(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, float eps_out, FastDiv fdLs,
    const bf* __restrict__ tri, const bf* __restrict__ z_in,
    const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ wo, const bf* __restrict__ wgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ g_out_cache, bf* __restrict__ y_proj_cache,
    bf* __restrict__ z_out) {
  (void)g_out_cache; (void)y_proj_cache;
  tm_v5_k3_2wg_3cta_nospill_body<false, true, true>(
      L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs, tri, z_in, mask_u8,
      wo, wgo, gi, bi, go, bo_ln, bo_bias, bgo_bias, keep_u8, kr_ptr, z_out);
}

template <>
__global__ void __launch_bounds__(k3_v5::NTHR, 3)
tm_v5_k3_2wg_3cta<false, false, true, false>(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, float eps_out, FastDiv fdLs,
    const bf* __restrict__ tri, const bf* __restrict__ z_in,
    const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ wo, const bf* __restrict__ wgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ g_out_cache, bf* __restrict__ y_proj_cache,
    bf* __restrict__ z_out) {
  (void)g_out_cache; (void)y_proj_cache;
  tm_v5_k3_2wg_3cta_nospill_body<false, false, true>(
      L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs, tri, z_in, mask_u8,
      wo, wgo, gi, bi, go, bo_ln, bo_bias, bgo_bias, keep_u8, kr_ptr, z_out);
}

template <>
__global__ void __launch_bounds__(k3_v5::NTHR, 3)
tm_v5_k3_2wg_3cta<true, false, true, false>(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, float eps_out, FastDiv fdLs,
    const bf* __restrict__ tri, const bf* __restrict__ z_in,
    const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ wo, const bf* __restrict__ wgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ g_out_cache, bf* __restrict__ y_proj_cache,
    bf* __restrict__ z_out) {
  (void)g_out_cache; (void)y_proj_cache;
  tm_v5_k3_2wg_3cta_nospill_body<true, false, true>(
      L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs, tri, z_in, mask_u8,
      wo, wgo, gi, bi, go, bo_ln, bo_bias, bgo_bias, keep_u8, kr_ptr, z_out);
}

template <bool HALF_PANEL>
__device__ __forceinline__ void tm_c4_b7alg_adddz_nospill_body(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, FastDiv fdLs,
    const bf* __restrict__ z_in, const bf* __restrict__ dxg,
    const bf* __restrict__ planes_ab,
    const bf* __restrict__ dl, const bf* __restrict__ dr,
    const bf* __restrict__ dy, const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ w1,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias,
    bf* __restrict__ dx_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b7_bm64;
  (void)dy;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sX = base, sXLN = sX + SMEM_X, sW = sXLN + SMEM_XLN, sD = sW + SMEM_W;
  const uint32_t sA = sD + 4096u;
  const int tid = threadIdx.x;
  tc2::trunk::l2_pdl::pdl_wait();

  auto load_da_b64 = [&](int b, int tp_base, const RowSpan64Pad& sp) {
    const bf* d_src = (b < 4) ? dl : dr;
    const bf* a_src = planes_ab + static_cast<long>((b < 4) ? 0 : 128) * Ts_i;
    const int ch_base = (b & 3) * 32;
#pragma unroll 1
    for (int idx = tid; idx < 32 * 8; idx += NTHR) {
      const int ch = idx >> 3, g = idx & 7, tp = tp_base + g * 8;
      const int r0 = g * 8;
      const int col = sp.j_of(r0);
      int valid = (tp < Ts_i && sp.in_L(r0, L)) ? (L - col) : 0;
      if (valid > 8) valid = 8;
      else if (valid < 0) valid = 0;
      const uint32_t sb = static_cast<uint32_t>(valid * 2);
      const long off = static_cast<long>(ch_base + ch) * Ts_i + (sb ? tp : 0);
      const uint32_t soff = swz128(static_cast<uint32_t>(ch), static_cast<uint32_t>(g) * 16u);
      cp_async_16b_bytes_ef(sD + soff, d_src + off, sb);
      cp_async_16b_bytes_ef(sA + soff, a_src + off, sb);
    }
  };
  auto gemm1_n32 = [&](float (&ac)[16], uint32_t wb) {
    mma_ss_n32_c<0, 0, 0>(ac, desc_k128(sXLN), desc_k128(wb));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 32u), desc_k128(wb + 32u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 64u), desc_k128(wb + 64u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 96u), desc_k128(wb + 96u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8192u), desc_k128(wb + 4096u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8224u), desc_k128(wb + 4128u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8256u), desc_k128(wb + 4160u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8288u), desc_k128(wb + 4192u));
  };

#pragma unroll 1
  for (int tile = static_cast<int>(blockIdx.x); tile < nchunks_64; tile += static_cast<int>(gridDim.x)) {
    const int tp_base = tile * BT;
    uint32_t ok_pk = 0u;
    {
      const int e_wiw = tid >> 5, e_ln = tid & 31, rl = 16 * e_wiw + (e_ln >> 2), rh = rl + 8, e_t4 = e_ln & 3;
      const RowSpan64Pad sp = RowSpan64Pad::make(tp_base, Ts_i, L, Ls, mask_u8, fdLs);
      const bool okA = sp.live(rl, L, mask_u8);
      const bool okB = sp.live(rh, L, mask_u8);
      ok_pk = (okA ? 1u : 0u) | (okB ? 2u : 0u);
      load_64x128_pad_cp<NTHR, false>(sX, z_in, sp, L, mask_u8, tid);
      load_da_b64(0, tp_base, sp);
      if constexpr (HALF_PANEL) {
        load_w1_b64_half_cp<NTHR, 0>(sW, w1, 0, tid);
        cp_commit();
        load_w1_b64_half_cp<NTHR, 1>(sW + 8192u, w1, 0, tid);
        cp_commit();
        cp_wait<1>();
      } else {
        load_w1_b64_gp_split_cp<NTHR>(sW, w1, 0, tid);
        cp_commit();
        cp_wait<0>();
      }
      fence_proxy_async(); named_sync(1, 128);
      uint8_t* x_p = raw + (sX - base);
      uint8_t* xln_p = raw + (sXLN - base);
      ln_row_64_swz(x_p, x_p + BT * 128, xln_p, xln_p + BT * 128, rl, rh, e_t4, okA, okB, gi, bi, eps_in);
      fence_proxy_async(); named_sync(1, 128);
    }

    float dxn0[32], dxn1[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) { dxn0[i] = 0.f; dxn1[i] = 0.f; }

#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
      float gf[16];
      wg_fence(); gemm1_n32(gf, sW); wg_commit(); wg_wait<0>(); fence_regs(gf);

      const int b_wiw = tid >> 5, b_ln = tid & 31, b_t4 = b_ln & 3;
      const int b_mat = b_ln >> 3, b_r8 = b_ln & 7, b_tokc = 16 * b_wiw + ((b_mat & 1) ? 8 : 0);
      const bool b_okA = (ok_pk & 1u) != 0u, b_okB = (ok_pk & 2u) != 0u;
      uint32_t dg_a[2][4], dp_a[2][4];
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t off_k = swz128(static_cast<uint32_t>(16 * kt + b_r8 + ((b_mat & 2) ? 8 : 0)), static_cast<uint32_t>(b_tokc * 2));
        uint32_t d_in[4], a_in[4];
        ldsm_x4_t(sD + off_k, d_in);
        ldsm_x4_t(sA + off_k, a_in);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int j = kt * 2 + sub;
          const int ch = b * 32 + 8 * j + 2 * b_t4;
          const float2 gv_b = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + ch)) : make_float2(0.f, 0.f);
          float th0, th1;
          asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(0.5f * (gf[4 * j + 0] + gv_b.x)));
          asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(0.5f * (gf[4 * j + 1] + gv_b.y)));
          const float ga0 = fmaf(0.5f, th0, 0.5f), ga1 = fmaf(0.5f, th1, 0.5f);
          const float oa0 = fmaf(-0.5f, th0, 0.5f), oa1 = fmaf(-0.5f, th1, 0.5f);
          if (b_okA) {
            const float2 da = bf2f(d_in[2 * sub + 0]);
            const float2 av = bf2f(a_in[2 * sub + 0]);
            dp_a[kt][2 * sub + 0] = pack2(da.x * ga0, da.y * ga1);
            dg_a[kt][2 * sub + 0] = pack2(da.x * av.x * oa0, da.y * av.y * oa1);
          } else {
            dp_a[kt][2 * sub + 0] = 0u; dg_a[kt][2 * sub + 0] = 0u;
          }
          asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(0.5f * (gf[4 * j + 2] + gv_b.x)));
          asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(0.5f * (gf[4 * j + 3] + gv_b.y)));
          const float gb0 = fmaf(0.5f, th0, 0.5f), gb1 = fmaf(0.5f, th1, 0.5f);
          const float ob0 = fmaf(-0.5f, th0, 0.5f), ob1 = fmaf(-0.5f, th1, 0.5f);
          if (b_okB) {
            const float2 db = bf2f(d_in[2 * sub + 1]);
            const float2 bv = bf2f(a_in[2 * sub + 1]);
            dp_a[kt][2 * sub + 1] = pack2(db.x * gb0, db.y * gb1);
            dg_a[kt][2 * sub + 1] = pack2(db.x * bv.x * ob0, db.y * bv.y * ob1);
          } else {
            dp_a[kt][2 * sub + 1] = 0u; dg_a[kt][2 * sub + 1] = 0u;
          }
        }
      }
      if constexpr (HALF_PANEL) {
        cp_wait<0>(); fence_proxy_async(); named_sync(1, 128);
      } else {
        named_sync(1, 128);
      }
      if (b + 1 < 8) {
        const RowSpan64Pad sp_b = RowSpan64Pad::make(tp_base, Ts_i, L, Ls, mask_u8, fdLs);
        load_da_b64(b + 1, tp_base, sp_b);
        cp_commit();
      }
      wg_fence();
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t koff = static_cast<uint32_t>(kt * 2048);
        mma_rs_n64_c<1, 1>(dxn0, dg_a[kt], desc_mn128(sW + koff));
        mma_rs_n64_c<1, 1>(dxn1, dg_a[kt], desc_mn128(sW + 4096u + koff));
      }
      wg_commit();
      wg_fence();
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t koff = static_cast<uint32_t>(kt * 2048);
        mma_rs_n64_c<1, 1>(dxn0, dp_a[kt], desc_mn128(sW + 8192u + koff));
        mma_rs_n64_c<1, 1>(dxn1, dp_a[kt], desc_mn128(sW + 12288u + koff));
      }
      wg_commit();
      if constexpr (HALF_PANEL) {
        wg_wait<1>();
        named_sync(1, 128);
        if (b + 1 < 8) {
          load_w1_b64_half_cp<NTHR, 0>(sW, w1, b + 1, tid);
          cp_commit();
        }
        wg_wait<0>();
        named_sync(1, 128);
        if (b + 1 < 8) {
          load_w1_b64_half_cp<NTHR, 1>(sW + 8192u, w1, b + 1, tid);
          cp_commit();
          cp_wait<1>();
          fence_proxy_async();
          named_sync(1, 128);
        }
      } else {
        wg_wait<0>();
        if (b + 1 < 8) {
          load_w1_b64_gp_split_cp<NTHR>(sW, w1, b + 1, tid);
          cp_commit();
          cp_wait<0>();
          fence_proxy_async();
          named_sync(1, 128);
        }
      }
    }

    if (dxg != nullptr) {
      const RowSpan64Pad sp = RowSpan64Pad::make(tp_base, Ts_i, L, Ls, mask_u8, fdLs);
      load_64x128_pad_cp<NTHR, true>(sXLN, dxg, sp, L, mask_u8, tid);
      cp_commit(); cp_wait<0>(); fence_proxy_async(); named_sync(1, 128);
    }
    fence_regs(dxn0); fence_regs(dxn1);
    const int e_wiw = tid >> 5, e_ln = tid & 31, e_t4 = e_ln & 3;
    const int e_lrow = 16 * e_wiw + (e_ln & 7) + 8 * ((e_ln >> 3) & 1), e_lcol8 = e_ln >> 4;
    const bool okA = (ok_pk & 1u) != 0u, okB = (ok_pk & 2u) != 0u;
    if (dxg != nullptr) {
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        float (&dn)[32] = pp ? dxn1 : dxn0;
        const uint32_t xp = sXLN + static_cast<uint32_t>(pp * 8192);
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t gk[4]; ldsm_x4(xp + swz128(e_lrow, (2 * kq + e_lcol8) * 16), gk);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = 2 * kq + (e >> 1), hf = e & 1;
            if (hf ? okB : okA) {
              const float2 gv = bf2f(gk[e]);
              dn[4 * i + 2 * hf] += gv.x; dn[4 * i + 2 * hf + 1] += gv.y;
            }
          }
        }
      }
    }
    constexpr float invC = 1.f / 128.f;
    float sx[2] = {0.f, 0.f}, qx[2] = {0.f, 0.f};
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      const uint32_t xp = sX + static_cast<uint32_t>(pp * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4]; ldsm_x4(xp + swz128(e_lrow, (2 * kq + e_lcol8) * 16), xk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int hf = e & 1;
          if (hf ? okB : okA) {
            const float2 v = bf2f(xk[e]);
            sx[hf] += v.x + v.y; qx[hf] = fmaf(v.x, v.x, fmaf(v.y, v.y, qx[hf]));
          }
        }
      }
    }
    const float qsx0 = quad_sum(sx[0]), qsx1 = quad_sum(sx[1]);
    const float qqx0 = quad_sum(qx[0]), qqx1 = quad_sum(qx[1]);
    const float mu[2] = {okA ? (qsx0 * invC) : 0.f, okB ? (qsx1 * invC) : 0.f};
    float var[2] = {okA ? fmaf(qqx0, invC, -(mu[0] * mu[0])) : 0.f,
                    okB ? fmaf(qqx1, invC, -(mu[1] * mu[1])) : 0.f};
    if (__syncthreads_or((okA && var[0] < 0.01f * mu[0] * mu[0]) || (okB && var[1] < 0.01f * mu[1] * mu[1]))) {
      float vx[2] = {0.f, 0.f};
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        const uint32_t xp = sX + static_cast<uint32_t>(pp * 8192);
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t xk[4]; ldsm_x4(xp + swz128(e_lrow, (2 * kq + e_lcol8) * 16), xk);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int hf = e & 1;
            if (hf ? okB : okA) {
              const float2 v = bf2f(xk[e]);
              const float d0 = v.x - mu[hf], d1 = v.y - mu[hf];
              vx[hf] = fmaf(d0, d0, fmaf(d1, d1, vx[hf]));
            }
          }
        }
      }
      const float qv0 = quad_sum(vx[0]), qv1 = quad_sum(vx[1]);
      var[0] = okA ? (qv0 * invC) : 0.f;
      var[1] = okB ? (qv1 * invC) : 0.f;
    }
    const float rs[2] = {okA ? rsqrt_approx_f32(fmaxf(var[0], 0.f) + eps_in) : 0.f,
                         okB ? rsqrt_approx_f32(fmaxf(var[1], 0.f) + eps_in) : 0.f};
    float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      float (&dn)[32] = pp ? dxn1 : dxn0;
      const uint32_t xp = sX + static_cast<uint32_t>(pp * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4]; ldsm_x4(xp + swz128(e_lrow, (2 * kq + e_lcol8) * 16), xk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 2 * kq + (e >> 1), hf = e & 1, col = pp * 64 + 8 * i + 2 * e_t4;
          const float2 gm = __ldg(reinterpret_cast<const float2*>(gi + col));
          const float2 v = (hf ? okB : okA) ? bf2f(xk[e]) : make_float2(0.f, 0.f);
          const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
          const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
          dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
          m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
        }
      }
    }
    const float c1[2] = {quad_sum(m1[0]) * invC, quad_sum(m1[1]) * invC};
    const float c2[2] = {quad_sum(m2[0]) * invC, quad_sum(m2[1]) * invC};
    named_sync(1, 128);
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      float (&dn)[32] = pp ? dxn1 : dxn0;
      const uint32_t xp = sX + static_cast<uint32_t>(pp * 8192);
      const uint32_t xln_pp = sXLN + static_cast<uint32_t>(pp * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4], out4[4];
        const uint32_t off = swz128(e_lrow, (2 * kq + e_lcol8) * 16);
        ldsm_x4(xp + off, xk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 2 * kq + (e >> 1), hf = e & 1;
          if (!(hf ? okB : okA)) { out4[e] = 0u; continue; }
          const float2 v = bf2f(xk[e]);
          const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
          out4[e] = pack2(rs[hf] * (dn[4 * i + 2 * hf] - c1[hf] - x0 * c2[hf]),
                          rs[hf] * (dn[4 * i + 2 * hf + 1] - c1[hf] - x1 * c2[hf]));
        }
        stsm_x4(xln_pp + off, out4[0], out4[1], out4[2], out4[3]);
      }
    }
    named_sync(1, 128);
    {
      const RowSpan64Pad sp = RowSpan64Pad::make(tp_base, Ts_i, L, Ls, mask_u8, fdLs);
      uint8_t* xln_p = raw + (sXLN - base);
#pragma unroll 1
      for (int ix = tid; ix < 64 * 16; ix += 128) {
        const int r = ix >> 4, cg = ix & 15;
        if (sp.in_L(r, L)) {
          uint4* dst = reinterpret_cast<uint4*>(dx_out + static_cast<long>(sp.z_idx(r, L)) * C + cg * 8);
          if (!sp.live(r, L, mask_u8)) st_g_u4_ef(dst, make_uint4(0u, 0u, 0u, 0u));
          else {
            const uint4 pv = *dst;
            const uint8_t* sp_p = (cg < 8) ? xln_p : (xln_p + BT * 128);
            const uint4 nv = *reinterpret_cast<const uint4*>(sp_p + swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(cg & 7) * 16u));
            st_g_u4_ef(dst, make_uint4(add_bf16x2(pv.x, nv.x), add_bf16x2(pv.y, nv.y),
                                       add_bf16x2(pv.z, nv.z), add_bf16x2(pv.w, nv.w)));
          }
        }
      }
    }
    named_sync(1, 128);
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#else
  (void)L; (void)Ls; (void)Ts_i; (void)nchunks_64; (void)eps_in; (void)fdLs;
  (void)z_in; (void)dxg; (void)planes_ab; (void)dl; (void)dr; (void)dy; (void)mask_u8;
  (void)w1; (void)gi; (void)bi; (void)bg_bias; (void)dx_out;
#endif
}

template <>
__global__ void __launch_bounds__(b7_bm64::NTHR, 4)
tm_c4_b7alg_bm64_1wg<false, true, false>(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, FastDiv fdLs,
    const bf* __restrict__ z_in, const bf* __restrict__ dxg,
    const bf* __restrict__ planes_ab,
    const bf* __restrict__ dl, const bf* __restrict__ dr,
    const bf* __restrict__ dy, const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ w1,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias,
    bf* __restrict__ dx_out) {
  tm_c4_b7alg_adddz_nospill_body<false>(
      L, Ls, Ts_i, nchunks_64, eps_in, fdLs, z_in, dxg, planes_ab, dl, dr, dy, mask_u8, w1, gi, bi, bg_bias, dx_out);
}

template <>
__global__ void __launch_bounds__(b7_bm64::NTHR, 4)
tm_c4_b7alg_bm64_1wg_hp<false, true, false>(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, FastDiv fdLs,
    const bf* __restrict__ z_in, const bf* __restrict__ dxg,
    const bf* __restrict__ planes_ab,
    const bf* __restrict__ dl, const bf* __restrict__ dr,
    const bf* __restrict__ dy, const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ w1,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias,
    bf* __restrict__ dx_out) {
  tm_c4_b7alg_adddz_nospill_body<true>(
      L, Ls, Ts_i, nchunks_64, eps_in, fdLs, z_in, dxg, planes_ab, dl, dr, dy, mask_u8, w1, gi, bi, bg_bias, dx_out);
}

namespace {

inline bool env_tm_persist_enabled() noexcept {
  return tc2_sm90_tm_persist_enabled != nullptr && tc2_sm90_tm_persist_enabled() != 0;
}

inline bool env_tm_k2_tma_enabled() noexcept {
  return tc2_sm90_tm_k2_tma_enabled != nullptr && tc2_sm90_tm_k2_tma_enabled() != 0;
}

inline bool env_tm_b2_v2_enabled() noexcept {
  static const bool enabled = [] {
    const char* v = std::getenv("TC2_TRUNK_SM90_TM_B2_V2");
    if (!v || !v[0]) return true;
    return !(v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
}

inline bool env_tm_b7_alg_enabled() noexcept {
  static const bool enabled = [] {
    const char* v = std::getenv("BC2_CUDA_TM_B7_ALG");
    if (!v || !v[0]) return true;
    return !(v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
}

// W11-7 / W13B-2 B7 selector (A1a/A1b pruned after H100 Stage 1):
//   0 = default (c4_b7alg_hp 4/SM 0B-spill for L < TC2_TRUNK_SM90_B7_PERSIST_MIN_L [default 209];
//       persist_b7 3/SM for L >= 209)
//   1 = legacy Turn 66 (c4_b7alg_orig for L<448; persist_b7 for L>=448)
//   2 = force c4_b7alg_hp, 5 = force persist_b7
inline int env_tm_b7_mode() noexcept {
  static const int mode = [] {
    const char* v = std::getenv("TC2_TRUNK_SM90_B7_MODE");
    if (!v || !v[0]) return 0;
    const int m = std::atoi(v);
    return (m == 1 || m == 2 || m == 5) ? m : 0;
  }();
  return mode;
}

inline int env_b7_persist_min_l() noexcept {
  static const int min_l = [] {
    const char* v = std::getenv("TC2_TRUNK_SM90_B7_PERSIST_MIN_L");
    if (!v || !v[0]) return 209;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || parsed < 1 || parsed > 16384) return 209;
    return static_cast<int>(parsed);
  }();
  return min_l;
}

inline int round_up_8(int x) noexcept { return (x + 7) & ~7; }

inline bool make_plane_maps_208(
    PlaneMaps208* out, const void* base, uint64_t l64, uint64_t ls64, uint64_t ts64, const char* tag) {
  return make_map<3>(&out->m64, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, tag, CU_TENSOR_MAP_SWIZZLE_128B) &&
         make_map<3>(&out->mr16, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 16, 1}, tag, CU_TENSOR_MAP_SWIZZLE_128B) &&
         make_map<3>(&out->mc16, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {16, 64, 1}, tag, CU_TENSOR_MAP_SWIZZLE_32B) &&
         make_map<3>(&out->mcor, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {16, 16, 1}, tag, CU_TENSOR_MAP_SWIZZLE_32B);
}

struct TmC4Weights {
  const bf* w1; const bf* wo; const bf* wgo;
  const float* bg_bias; const float* bp_bias; const float* bo_bias; const float* bgo_bias;
  const float* gi; const float* bi; const float* go; const float* bo_ln;
};

cudaError_t warmup_v5_impl(int dev) {
  if (dev >= 0) { cudaError_t e = cudaSetDevice(dev); if (e != cudaSuccess) return e; }
  cudaError_t e = cudaSuccess;
  if ((e = ensure_smem(tm_v5_k1_3cta_np, k1_v5::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v5_k3_2wg_2cta<true,  false, true,  false>, k3_v5_2cta::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v5_k3_2wg_2cta<true,  true,  true,  false>, k3_v5_2cta::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v5_k3_2wg_2cta<true,  false, false, true>,  k3_v5_2cta::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v5_k3_2wg_2cta<true,  true,  false, true>,  k3_v5_2cta::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v5_k3_2wg_2cta<false, false, true,  false>, k3_v5_2cta::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v5_k3_2wg_2cta<false, true,  true,  false>, k3_v5_2cta::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v5_k3_2wg_2cta<false, false, false, true>,  k3_v5_2cta::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v5_k3_2wg_2cta<false, true,  false, true>,  k3_v5_2cta::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v5_k3_2wg_3cta<true,  false, true,  false>, k3_v5::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v5_k3_2wg_3cta<true,  true,  true,  false>, k3_v5::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v5_k3_2wg_3cta<false, false, true,  false>, k3_v5::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v5_k3_2wg_3cta<false, true,  true,  false>, k3_v5::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v5_b1_cached_2wg_2cta<false>, k3_v5::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v5_b1_cached_2wg_2cta<true>,  k3_v5::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_v3_b7_bm64_1wg<true,  false, false>, b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v3_b7_bm64_1wg<true,  false, true>,  b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v3_b7_bm64_1wg<true,  true,  false>, b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v3_b7_bm64_1wg<true,  true,  true>,  b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v3_b7_bm64_1wg<false, false, false>, b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_v3_b7_bm64_1wg<false, true,  false>, b7_bm64::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_c4_b7alg_bm64_1wg<true,  false, false>, b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_b7alg_bm64_1wg<true,  false, true>,  b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_b7alg_bm64_1wg<true,  true,  false>, b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_b7alg_bm64_1wg<true,  true,  true>,  b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_b7alg_bm64_1wg<false, false, false>, b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_b7alg_bm64_1wg<false, true,  false>, b7_bm64::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_c4_b7alg_bm64_1wg_hp<true,  false, false>, b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_b7alg_bm64_1wg_hp<true,  true,  false>, b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_b7alg_bm64_1wg_hp<true,  false, true>,  b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_b7alg_bm64_1wg_hp<true,  true,  true>,  b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_b7alg_bm64_1wg_hp<false, false, false>, b7_bm64::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_b7alg_bm64_1wg_hp<false, true,  false>, b7_bm64::SMEM)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_c4_ctr192<0,0,false,true,0,0,true, false>, cr192c4::SMEM_FWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr192<0,0,false,true,0,0,false,false>, cr192c4::SMEM_FWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr192<1,1,false,true,1,1,true, false>, cr192c4::SMEM_FWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr192<1,1,false,true,1,1,false,false>, cr192c4::SMEM_FWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr192<0,1,true,true,1,1,true, false>,  cr192c4::SMEM_BWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr192<0,1,true,true,1,1,false,false>,  cr192c4::SMEM_BWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr192<0,0,true,false,0,1,true, false>, cr192c4::SMEM_BWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr192<0,0,true,false,0,1,false,false>, cr192c4::SMEM_BWD)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_c4_ctr208<0,0,false,true,0,0,true>,  cr208c4::SMEM_FWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr208<0,0,false,true,0,0,false>, cr208c4::SMEM_FWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr208<1,1,false,true,1,1,true>,  cr208c4::SMEM_FWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr208<1,1,false,true,1,1,false>, cr208c4::SMEM_FWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr208<0,1,true,true,1,1,true>,   cr208c4::SMEM_BWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr208<0,1,true,true,1,1,false>,  cr208c4::SMEM_BWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr208<0,0,true,false,0,1,true>,  cr208c4::SMEM_BWD)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_ctr208<0,0,true,false,0,1,false>, cr208c4::SMEM_BWD)) != cudaSuccess) return e;

  if ((e = ensure_smem(tm_c4_contract128<0,0,false,true>,  ct128c4::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_contract128<0,0,false,false>, ct128c4::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_contract128<1,1,false,true>,  ct128c4::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_contract128<1,1,false,false>, ct128c4::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_contract128<0,1,true,true>,   ct128c4::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_contract128<0,1,true,false>,  ct128c4::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_contract128<1,1,true,true>,   ct128c4::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_contract128<1,1,true,false>,  ct128c4::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_contract128<0,0,true,true>,   ct128c4::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(tm_c4_contract128<0,0,true,false>,  ct128c4::SMEM)) != cudaSuccess) return e;
  return cudaSuccess;
}

int launch_fwd_v5(
    int L, int Ls, float eps_in, float eps_out, int outgoing, bool add_res, bool save_for_bwd,
    const bf* z, const uint8_t* mask_u8, const TmC4Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    bf* planes_buf, bf* tri_buf, bf* g_out_cache, bf* y_proj_cache, bf* out,
    int stage_mask, int variant, cudaStream_t stream) {
  (void)save_for_bwd;
  if (L < 128 || L > 2048 || Ls < round_up_8(L) || Ls > 2048 || (Ls % 8) != 0) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  if (!z || !planes_buf || !tri_buf || !out || !w.w1 || !w.wo || !w.wgo || !w.gi || !w.bi || !w.go || !w.bo_ln) return 1;
  const bool save_gp = (g_out_cache != nullptr) && (y_proj_cache != nullptr);
  const bool has_drop = (keep_u8 != nullptr);
  const uint64_t ts_chk = static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls);
  if (ts_chk > static_cast<uint64_t>(INT_MAX - 127)) return 1;
  const long Ts = static_cast<long>(ts_chk);
  const int Ts_i = static_cast<int>(Ts);
  const uint64_t l64 = static_cast<uint64_t>(L), ls64 = static_cast<uint64_t>(Ls), ts64 = static_cast<uint64_t>(Ts);
  const int nchunks_64 = (Ts_i + 63) / 64;
  const int nchunks_128 = (Ts_i + 127) / 128;
  const FastDiv fdLs = FastDiv::make(Ls);
  const bool use_k3_3cta = ((variant & 1) != 0) && !save_gp;

  if (stage_mask & 1) {
    if (env_tm_persist_enabled() && tc2_sm90_tm_persist_k1 != nullptr && L >= 192) {
      const int rc = tc2_sm90_tm_persist_k1(
          L, Ls, eps_in, z, mask_u8, w.w1, w.gi, w.bi, w.bg_bias, w.bp_bias, planes_buf, stream);
      if (rc != 0) return rc;
    } else {
      const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
      if (ensure_smem(tm_v5_k1_3cta_np, k1_v5::SMEM) != cudaSuccess) return 6;
      if (tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(nchunks_128), dim3(k1_v5::NTHR), k1_v5::SMEM, stream, pdl,
              tm_v5_k1_3cta_np,
              L, Ls, Ts_i, nchunks_128, eps_in, fdLs, z, mask_u8, w.gi, w.bi, w.w1, w.bg_bias, w.bp_bias, planes_buf) != cudaSuccess) return 6;
    }
  }

  if (stage_mask & 2) {
    const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
    const bf* A = planes_buf;
    const bf* B = planes_buf + 128ULL * ts64;
    const bool aligned_128 = (L == Ls) && ((L & 127) == 0);
    const bool aligned_192 = (L == 192);
    const bool try_k2_tma =
        (L >= 208) && (Ls == round_up_8(L)) &&
        env_tm_k2_tma_enabled() && (tc2_sm90_tm_k2_tma_fwd != nullptr);
    int k2_tma_rc = 1;
    if (try_k2_tma) {
      k2_tma_rc = tc2_sm90_tm_k2_tma_fwd(L, Ls, outgoing, A, B, mask_u8, tri_buf, 1.0f, stream);
      if (k2_tma_rc == 6) return 6;
    }
    const bool k2_tma_ok = (k2_tma_rc == 0);
    cudaError_t ec = cudaSuccess;
    if (k2_tma_ok) {
      // Handled by exact-BF16 TMA K2.
    } else if (L <= 192) {
      CUtensorMap ma{}, mb{}, mo{};
      if (!make_map<3>(&ma, A, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v5_192_a") ||
          !make_map<3>(&mb, B, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v5_192_b") ||
          !make_map<3>(&mo, tri_buf, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v5_192_o")) return 1;
      if (outgoing) {
        if (aligned_192) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr192c4::NTHR), cr192c4::SMEM_FWD, stream, pdl, tm_c4_ctr192<0,0,false,true,0,0,true, false>, L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, A, B, nullptr, tri_buf, nullptr);
        else             ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr192c4::NTHR), cr192c4::SMEM_FWD, stream, pdl, tm_c4_ctr192<0,0,false,true,0,0,false,false>, L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, A, B, nullptr, tri_buf, nullptr);
      } else {
        if (aligned_192) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr192c4::NTHR), cr192c4::SMEM_FWD, stream, pdl, tm_c4_ctr192<1,1,false,true,1,1,true, false>, L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, A, B, nullptr, tri_buf, nullptr);
        else             ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr192c4::NTHR), cr192c4::SMEM_FWD, stream, pdl, tm_c4_ctr192<1,1,false,true,1,1,false,false>, L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, A, B, nullptr, tri_buf, nullptr);
      }
    } else if (L <= 208) {
      // Unpadded L=193..200 uses ctr208 (N8_ONLY=true, corner deadlock fixed) -> 11.2 us vs 22 us!
      PlaneMaps208 mp0{}, mp1{}, mpd{}; CUtensorMap mo{};
      if (!make_plane_maps_208(&mp0, A, l64, ls64, ts64, "v5_208_a") ||
          !make_plane_maps_208(&mp1, B, l64, ls64, ts64, "v5_208_b") ||
          !make_map<3>(&mo, tri_buf, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v5_208_o")) return 1;
      const bool n8 = (L <= 200);
      if (outgoing) {
        if (n8) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr208c4::NTHR), cr208c4::SMEM_FWD, stream, pdl, tm_c4_ctr208<0,0,false,true,0,0,true>,  L, Ls, Ts, mp0, mp1, mpd, mo, mo, nullptr, tri_buf, nullptr);
        else    ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr208c4::NTHR), cr208c4::SMEM_FWD, stream, pdl, tm_c4_ctr208<0,0,false,true,0,0,false>, L, Ls, Ts, mp0, mp1, mpd, mo, mo, nullptr, tri_buf, nullptr);
      } else {
        if (n8) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr208c4::NTHR), cr208c4::SMEM_FWD, stream, pdl, tm_c4_ctr208<1,1,false,true,1,1,true>,  L, Ls, Ts, mp0, mp1, mpd, mo, mo, nullptr, tri_buf, nullptr);
        else    ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr208c4::NTHR), cr208c4::SMEM_FWD, stream, pdl, tm_c4_ctr208<1,1,false,true,1,1,false>, L, Ls, Ts, mp0, mp1, mpd, mo, mo, nullptr, tri_buf, nullptr);
      }
    } else {
      int dev = 0; cudaGetDevice(&dev);
      const int mt = (L + ct128c4::BM - 1) / ct128c4::BM, nt = (L + ct128c4::BN - 1) / ct128c4::BN;
      const int ntiles = 128 * mt * nt, grid_ct = std::min(ntiles, sm_count(dev) * 2);
      if (outgoing) {
        if (aligned_128) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_ct), dim3(ct128c4::NTHR), ct128c4::SMEM, stream, pdl, tm_c4_contract128<0,0,false,true>,  L, Ls, Ts, mt, nt, ntiles, A, B, nullptr, tri_buf);
        else             ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_ct), dim3(ct128c4::NTHR), ct128c4::SMEM, stream, pdl, tm_c4_contract128<0,0,false,false>, L, Ls, Ts, mt, nt, ntiles, A, B, nullptr, tri_buf);
      } else {
        if (aligned_128) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_ct), dim3(ct128c4::NTHR), ct128c4::SMEM, stream, pdl, tm_c4_contract128<1,1,false,true>,  L, Ls, Ts, mt, nt, ntiles, A, B, nullptr, tri_buf);
        else             ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_ct), dim3(ct128c4::NTHR), ct128c4::SMEM, stream, pdl, tm_c4_contract128<1,1,false,false>, L, Ls, Ts, mt, nt, ntiles, A, B, nullptr, tri_buf);
      }
    }
    if (ec != cudaSuccess) return 6;
  }

  if (stage_mask & 4) {
    if (env_tm_persist_enabled() && tc2_sm90_tm_persist_k3 != nullptr) {
      const int rc = tc2_sm90_tm_persist_k3(
          L, Ls, eps_in, eps_out, add_res ? 1 : 0, save_gp ? 1 : 0,
          tri_buf, z, mask_u8, w.wo, w.wgo, w.gi, w.bi, w.go, w.bo_ln,
          w.bo_bias, w.bgo_bias, keep_u8, keep_rate_ptr, g_out_cache, y_proj_cache, out, stream);
      if (rc != 0) return rc;
    } else {
      const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
      cudaError_t e = cudaSuccess;
      if (use_k3_3cta) {
        const int smem_k3 = k3_v5::SMEM;
        auto fn = add_res
            ? (has_drop ? tm_v5_k3_2wg_3cta<true,  true,  true, false> : tm_v5_k3_2wg_3cta<true,  false, true, false>)
            : (has_drop ? tm_v5_k3_2wg_3cta<false, true,  true, false> : tm_v5_k3_2wg_3cta<false, false, true, false>);
        e = ensure_smem(fn, smem_k3);
        if (e == cudaSuccess) {
          e = tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(nchunks_64), dim3(k3_v5::NTHR), smem_k3, stream, pdl, fn,
              L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs, tri_buf, z, mask_u8,
              w.wo, w.wgo, w.gi, w.bi, w.go, w.bo_ln, w.bo_bias, w.bgo_bias,
              keep_u8, keep_rate_ptr, g_out_cache, y_proj_cache, out);
        }
      } else {
        auto go2 = [&](auto fn) -> cudaError_t {
          cudaError_t es = ensure_smem(fn, k3_v5_2cta::SMEM);
          if (es != cudaSuccess) return es;
          return tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(nchunks_64), dim3(k3_v5::NTHR), k3_v5_2cta::SMEM, stream, pdl, fn,
              L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs, tri_buf, z, mask_u8,
              w.wo, w.wgo, w.gi, w.bi, w.go, w.bo_ln, w.bo_bias, w.bgo_bias,
              keep_u8, keep_rate_ptr, g_out_cache, y_proj_cache, out);
        };
        e = add_res
            ? (save_gp ? (has_drop ? go2(tm_v5_k3_2wg_2cta<true,  true,  false, true>)  : go2(tm_v5_k3_2wg_2cta<true,  false, false, true>))
                       : (has_drop ? go2(tm_v5_k3_2wg_2cta<true,  true,  true,  false>) : go2(tm_v5_k3_2wg_2cta<true,  false, true,  false>)))
            : (save_gp ? (has_drop ? go2(tm_v5_k3_2wg_2cta<false, true,  false, true>)  : go2(tm_v5_k3_2wg_2cta<false, false, false, true>))
                       : (has_drop ? go2(tm_v5_k3_2wg_2cta<false, true,  true,  false>) : go2(tm_v5_k3_2wg_2cta<false, false, true,  false>)));
      }
      if (e != cudaSuccess) return 6;
    }
  }
  return 0;
}

int launch_bwd_v5(
    int L, int Ls, float eps_in, float eps_out, int outgoing, bool add_res, bool add_dz, bool preserve_fp32_res,
    const bf* z_in, const bf* dy, const uint8_t* mask_u8, const TmC4Weights& w,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const bf* planes_buf, const bf* tri_buf,
    const bf* g_out_cache, const bf* y_proj_cache,
    bf* dxg_ws, bf* dt_ws, bf* dl_ws, bf* dr_ws,
    bf* dx_out, int stage_mask, int variant, cudaStream_t stream) {
  (void)variant;
  if (L < 128 || L > 2048 || Ls < round_up_8(L) || Ls > 2048 || (Ls % 8) != 0) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  if (!z_in || !dy || !dx_out || !planes_buf || !tri_buf || !dxg_ws || !dt_ws || !dl_ws || !dr_ws ||
      !w.w1 || !w.wo || !w.wgo || !w.gi || !w.bi || !w.go || !w.bo_ln) return 1;
  const bool use_gp = (g_out_cache != nullptr) && (y_proj_cache != nullptr);
  const bool has_drop = (keep_u8 != nullptr);
  const uint64_t ts_chk = static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls);
  if (ts_chk > static_cast<uint64_t>(INT_MAX - 127)) return 1;
  const long Ts = static_cast<long>(ts_chk);
  const int Ts_i = static_cast<int>(Ts);
  const uint64_t l64 = static_cast<uint64_t>(L), ls64 = static_cast<uint64_t>(Ls), ts64 = static_cast<uint64_t>(Ts);
  const int nchunks_64 = (Ts_i + 63) / 64;
  const FastDiv fdLs = FastDiv::make(Ls);

  if (stage_mask & 1) {
    if (!use_gp) return 1;
    if (env_tm_persist_enabled() && tc2_sm90_tm_persist_b1 != nullptr) {
      const int rc = tc2_sm90_tm_persist_b1(
          L, Ls, eps_out, tri_buf, g_out_cache, y_proj_cache, dy,
          mask_u8, w.wo, w.wgo, w.go, keep_u8, keep_rate_ptr, dt_ws, dxg_ws, stream);
      if (rc != 0) return rc;
    } else {
      const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
      auto fn = has_drop ? tm_v5_b1_cached_2wg_2cta<true> : tm_v5_b1_cached_2wg_2cta<false>;
      if (ensure_smem(fn, k3_v5::SMEM) != cudaSuccess) return 6;
      if (tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(nchunks_64), dim3(k3_v5::NTHR), k3_v5::SMEM, stream, pdl, fn,
              L, Ls, Ts_i, nchunks_64, eps_out, fdLs, tri_buf, g_out_cache, y_proj_cache, dy,
              mask_u8, w.wo, w.wgo, w.go, keep_u8, keep_rate_ptr, dt_ws, dxg_ws) != cudaSuccess) return 6;
    }
  }

  if (stage_mask & 2) {
    const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
    const bf* A = planes_buf;
    const bf* B = planes_buf + 128ULL * ts64;
    const bool aligned_128 = (L == Ls) && ((L & 127) == 0);
    const bool aligned_192 = (L == 192);
    const int b2_min_l = env_tm_b2_v2_enabled() ? 192 : 208;
    const bool try_b2_tma =
        (L >= b2_min_l) && (Ls == round_up_8(L)) &&
        env_tm_k2_tma_enabled() && (tc2_sm90_tm_b2_tma_joint_dadb != nullptr);
    int b2_tma_rc = 1;
    if (try_b2_tma) {
      b2_tma_rc = tc2_sm90_tm_b2_tma_joint_dadb(L, Ls, outgoing, dt_ws, A, B, mask_u8, dl_ws, dr_ws, 1.0f, stream);
      if (b2_tma_rc == 6) return 6;
    }
    const bool b2_tma_ok = (b2_tma_rc == 0);
    cudaError_t ec = cudaSuccess;
    if (b2_tma_ok) {
      // Handled by single joint exact-BF16 TMA B2 (dA=dl_ws, dB=dr_ws).
    } else if (L <= 192) {
      CUtensorMap mdt{}, ma{}, mb{}, mdl{}, mdr{};
      if (!make_map<3>(&mdt, dt_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v5b_192_dt") ||
          !make_map<3>(&ma, A, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v5b_192_a") ||
          !make_map<3>(&mb, B, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v5b_192_b") ||
          !make_map<3>(&mdl, dl_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v5b_192_dl") ||
          !make_map<3>(&mdr, dr_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v5b_192_dr")) return 1;
      if (outgoing) {
        if (aligned_192) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr192c4::NTHR), cr192c4::SMEM_BWD, stream, pdl, tm_c4_ctr192<0,1,true,true,1,1,true, false>, L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dt_ws, B, A, dl_ws, dr_ws);
        else             ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr192c4::NTHR), cr192c4::SMEM_BWD, stream, pdl, tm_c4_ctr192<0,1,true,true,1,1,false,false>, L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dt_ws, B, A, dl_ws, dr_ws);
      } else {
        if (aligned_192) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr192c4::NTHR), cr192c4::SMEM_BWD, stream, pdl, tm_c4_ctr192<0,0,true,false,0,1,true, false>, L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dt_ws, B, A, dl_ws, dr_ws);
        else             ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr192c4::NTHR), cr192c4::SMEM_BWD, stream, pdl, tm_c4_ctr192<0,0,true,false,0,1,false,false>, L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dt_ws, B, A, dl_ws, dr_ws);
      }
    } else if (L <= 208) {
      PlaneMaps208 mp0{}, mp1{}, mp2{}; CUtensorMap mdl{}, mdr{};
      if (!make_plane_maps_208(&mp0, dt_ws, l64, ls64, ts64, "v5b_208_dt") ||
          !make_plane_maps_208(&mp1, B, l64, ls64, ts64, "v5b_208_b") ||
          !make_plane_maps_208(&mp2, A, l64, ls64, ts64, "v5b_208_a") ||
          !make_map<3>(&mdl, dl_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v5b_208_dl") ||
          !make_map<3>(&mdr, dr_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "v5b_208_dr")) return 1;
      const bool n8 = (L <= 200);
      if (outgoing) {
        if (n8) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr208c4::NTHR), cr208c4::SMEM_BWD, stream, pdl, tm_c4_ctr208<0,1,true,true,1,1,true>,  L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws);
        else    ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr208c4::NTHR), cr208c4::SMEM_BWD, stream, pdl, tm_c4_ctr208<0,1,true,true,1,1,false>, L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws);
      } else {
        if (n8) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr208c4::NTHR), cr208c4::SMEM_BWD, stream, pdl, tm_c4_ctr208<0,0,true,false,0,1,true>,  L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws);
        else    ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(128), dim3(cr208c4::NTHR), cr208c4::SMEM_BWD, stream, pdl, tm_c4_ctr208<0,0,true,false,0,1,false>, L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws);
      }
    } else {
      int dev = 0; cudaGetDevice(&dev);
      const int mt = (L + ct128c4::BM - 1) / ct128c4::BM, nt = (L + ct128c4::BN - 1) / ct128c4::BN;
      const int ntiles = 128 * mt * nt, grid_ct = std::min(ntiles, sm_count(dev) * 2);
      if (outgoing) {
        if (aligned_128) {
          ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_ct), dim3(ct128c4::NTHR), ct128c4::SMEM, stream, pdl, tm_c4_contract128<0,1,true,true>, L, Ls, Ts, mt, nt, ntiles, dt_ws, B, mask_u8, dl_ws);
          if (ec == cudaSuccess) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_ct), dim3(ct128c4::NTHR), ct128c4::SMEM, stream, pdl, tm_c4_contract128<1,1,true,true>, L, Ls, Ts, mt, nt, ntiles, dt_ws, A, mask_u8, dr_ws);
        } else {
          ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_ct), dim3(ct128c4::NTHR), ct128c4::SMEM, stream, pdl, tm_c4_contract128<0,1,true,false>, L, Ls, Ts, mt, nt, ntiles, dt_ws, B, mask_u8, dl_ws);
          if (ec == cudaSuccess) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_ct), dim3(ct128c4::NTHR), ct128c4::SMEM, stream, pdl, tm_c4_contract128<1,1,true,false>, L, Ls, Ts, mt, nt, ntiles, dt_ws, A, mask_u8, dr_ws);
        }
      } else {
        if (aligned_128) {
          ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_ct), dim3(ct128c4::NTHR), ct128c4::SMEM, stream, pdl, tm_c4_contract128<0,0,true,true>, L, Ls, Ts, mt, nt, ntiles, B, dt_ws, mask_u8, dl_ws);
          if (ec == cudaSuccess) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_ct), dim3(ct128c4::NTHR), ct128c4::SMEM, stream, pdl, tm_c4_contract128<0,1,true,true>, L, Ls, Ts, mt, nt, ntiles, A, dt_ws, mask_u8, dr_ws);
        } else {
          ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_ct), dim3(ct128c4::NTHR), ct128c4::SMEM, stream, pdl, tm_c4_contract128<0,0,true,false>, L, Ls, Ts, mt, nt, ntiles, B, dt_ws, mask_u8, dl_ws);
          if (ec == cudaSuccess) ec = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_ct), dim3(ct128c4::NTHR), ct128c4::SMEM, stream, pdl, tm_c4_contract128<0,1,true,false>, L, Ls, Ts, mt, nt, ntiles, A, dt_ws, mask_u8, dr_ws);
        }
      }
    }
    if (ec != cudaSuccess) return 6;
  }

  if (stage_mask & 4) {
    const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
    cudaError_t e = cudaSuccess;
    if (env_tm_b7_alg_enabled()) {
      const int b7m = env_tm_b7_mode();
      const bool p_on = env_tm_persist_enabled();
      const bool use_persist =
          ((b7m == 5) || (b7m == 0 && p_on && L >= env_b7_persist_min_l()) || (b7m == 1 && p_on && L >= 448)) &&
          (tc2_sm90_tm_persist_b7 != nullptr);
      if (use_persist) {
        const int rc = tc2_sm90_tm_persist_b7(
            L, Ls, eps_in, add_res ? 1 : 0, add_dz ? 1 : 0, preserve_fp32_res ? 1 : 0,
            z_in, dxg_ws, planes_buf, dl_ws, dr_ws, dy,
            mask_u8, w.w1, w.gi, w.bi, w.bg_bias, dx_out, stream);
        if (rc != 0) return rc;
      } else if (b7m != 1) {
        auto go_hp = [&](auto kfn) -> cudaError_t {
          const int ncta = std::max(1, std::min(max_active_blocks(kfn, b7_bm64::NTHR, b7_bm64::SMEM), nchunks_64));
          cudaError_t es = ensure_smem(kfn, b7_bm64::SMEM);
          if (es != cudaSuccess) return es;
          return tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(ncta), dim3(b7_bm64::NTHR), b7_bm64::SMEM, stream, pdl, kfn,
              L, Ls, Ts_i, nchunks_64, eps_in, fdLs, z_in, dxg_ws, planes_buf, dl_ws, dr_ws, dy,
              mask_u8, w.w1, w.gi, w.bi, w.bg_bias, dx_out);
        };
        e = add_res
            ? (preserve_fp32_res
                ? (add_dz ? go_hp(tm_c4_b7alg_bm64_1wg_hp<true,  true,  true>)  : go_hp(tm_c4_b7alg_bm64_1wg_hp<true,  false, true>))
                : (add_dz ? go_hp(tm_c4_b7alg_bm64_1wg_hp<true,  true,  false>) : go_hp(tm_c4_b7alg_bm64_1wg_hp<true,  false, false>)))
            : (add_dz ? go_hp(tm_c4_b7alg_bm64_1wg_hp<false, true,  false>) : go_hp(tm_c4_b7alg_bm64_1wg_hp<false, false, false>));
      } else {
        auto go_a = [&](auto kfn) -> cudaError_t {
          const int ncta = std::max(1, std::min(max_active_blocks(kfn, b7_bm64::NTHR, b7_bm64::SMEM), nchunks_64));
          cudaError_t es = ensure_smem(kfn, b7_bm64::SMEM);
          if (es != cudaSuccess) return es;
          return tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(ncta), dim3(b7_bm64::NTHR), b7_bm64::SMEM, stream, pdl, kfn,
              L, Ls, Ts_i, nchunks_64, eps_in, fdLs, z_in, dxg_ws, planes_buf, dl_ws, dr_ws, dy,
              mask_u8, w.w1, w.gi, w.bi, w.bg_bias, dx_out);
        };
        e = add_res
            ? (preserve_fp32_res
                ? (add_dz ? go_a(tm_c4_b7alg_bm64_1wg<true,  true,  true>)  : go_a(tm_c4_b7alg_bm64_1wg<true,  false, true>))
                : (add_dz ? go_a(tm_c4_b7alg_bm64_1wg<true,  true,  false>) : go_a(tm_c4_b7alg_bm64_1wg<true,  false, false>)))
            : (add_dz ? go_a(tm_c4_b7alg_bm64_1wg<false, true,  false>) : go_a(tm_c4_b7alg_bm64_1wg<false, false, false>));
      }
    } else {
      auto go = [&](auto kfn) -> cudaError_t {
        const int ncta = std::max(1, std::min(max_active_blocks(kfn, b7_bm64::NTHR, b7_bm64::SMEM), nchunks_64));
        cudaError_t es = ensure_smem(kfn, b7_bm64::SMEM);
        if (es != cudaSuccess) return es;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(
            dim3(ncta), dim3(b7_bm64::NTHR), b7_bm64::SMEM, stream, pdl, kfn,
            L, Ls, Ts_i, nchunks_64, eps_in, fdLs, z_in, dxg_ws, dl_ws, dr_ws, dy,
            mask_u8, w.w1, w.gi, w.bi, w.bg_bias, w.bp_bias, dx_out);
      };
      e = add_res
          ? (preserve_fp32_res
              ? (add_dz ? go(tm_v3_b7_bm64_1wg<true,  true,  true>)  : go(tm_v3_b7_bm64_1wg<true,  false, true>))
              : (add_dz ? go(tm_v3_b7_bm64_1wg<true,  true,  false>) : go(tm_v3_b7_bm64_1wg<true,  false, false>)))
          : (add_dz ? go(tm_v3_b7_bm64_1wg<false, true,  false>) : go(tm_v3_b7_bm64_1wg<false, false, false>));
    }
    if (e != cudaSuccess) return 6;
  }
  return 0;
}

}  // namespace

// Internal C++ entrypoints for V8-EXACT evoformer_48.cpp (zero extra TC2_EXPORTs, zero wt5 read).
namespace {
inline bool c4_aligned(const void* p, uint64_t a) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (a - 1ULL)) == 0ULL;
}
inline bool c4_range_ok(const void* p, uint64_t b) noexcept {
  if (!p) return b == 0ULL;
  return b <= UINT64_MAX - static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}
inline bool c4_overlap(const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0ULL || bb == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  return (pa <= pb) ? (static_cast<uint64_t>(pb - pa) < ab) : (static_cast<uint64_t>(pa - pb) < bb);
}
inline uint64_t c4_align256(uint64_t x) noexcept {
  return (x + (TC2_CACHE_ALIGN - 1ULL)) & ~(uint64_t(TC2_CACHE_ALIGN) - 1ULL);
}
inline bool c4_unpack_w(
    const Tc2ExecContext* ctx, const Tc2Dims* dims, const Tc2SublayerWeightDesc* wdesc,
    int outgoing, TmC4Weights* out) noexcept {
  if (!ctx || !ctx->weight_slab_base || !dims || !wdesc || !out) return false;
  if (ctx->arch_id != TC2_ARCH_SM90A || dims->N_blocks == 0u || dims->N_blocks > TC2_MAX_EVOFORMER_BLOCKS) return false;
  if (!c4_aligned(ctx->weight_slab_base, TC2_WEIGHT_SLAB_ALIGN)) return false;
  const bool raw_blk = (wdesc->flags & TC2_WFLAG_RAW_BLOCK_PAYLOAD) != 0u;
  if (raw_blk && dims->N_blocks != 1u) return false;
  const uint64_t data_off = raw_blk ? 0ULL : tc2::trunk::wl_data_offset(dims->N_blocks);
  const uint64_t blk_b = tc2::trunk::wl_block_bytes(TC2_ARCH_SM90A);
  const uint64_t total_slab = raw_blk ? blk_b : tc2::trunk::wl_total_slab_bytes(TC2_ARCH_SM90A, dims->N_blocks);
  if (!c4_range_ok(ctx->weight_slab_base, total_slab) || (wdesc->offset % TC2_WEIGHT_SLAB_ALIGN) != 0ULL) return false;
  if (wdesc->offset < data_off || wdesc->offset > total_slab || wdesc->bytes > total_slab - wdesc->offset) return false;
  const uint64_t blk_idx = raw_blk ? 0ULL : ((wdesc->offset - data_off) / blk_b);
  if (blk_idx >= dims->N_blocks) return false;
  const Tc2BlockWeightOffsets eb = raw_blk
      ? tc2::trunk::wl_compute_raw_block_offsets(TC2_ARCH_SM90A)
      : tc2::trunk::wl_compute_block_offsets(
            TC2_ARCH_SM90A, dims->N_blocks, static_cast<uint32_t>(blk_idx));
  const Tc2SublayerWeightDesc& exp = outgoing ? eb.trimul_out : eb.trimul_in;
  if (wdesc->offset != exp.offset || wdesc->bytes != exp.bytes ||
      wdesc->layout_kind != exp.layout_kind || exp.layout_kind != TC2_WLAYOUT_SM90_TRIMUL_BF16 ||
      (raw_blk && wdesc->flags != exp.flags)) {
    return false;
  }
  const uint8_t* base = static_cast<const uint8_t*>(ctx->weight_slab_base) + wdesc->offset;
  using L = tc2::trunk::TriMulSm90Layout;
  out->w1 = reinterpret_cast<const bf*>(base + L::kW1);
  out->wo = reinterpret_cast<const bf*>(base + L::kWo);
  out->wgo = reinterpret_cast<const bf*>(base + L::kWgo);
  out->bg_bias = reinterpret_cast<const float*>(base + L::kBgBias);
  out->bp_bias = reinterpret_cast<const float*>(base + L::kBpBias);
  out->bo_bias = reinterpret_cast<const float*>(base + L::kBoBias);
  out->bgo_bias = reinterpret_cast<const float*>(base + L::kBgoBias);
  out->gi = reinterpret_cast<const float*>(base + L::kGi);
  out->bi = reinterpret_cast<const float*>(base + L::kBi);
  out->go = reinterpret_cast<const float*>(base + L::kGo);
  out->bo_ln = reinterpret_cast<const float*>(base + L::kBoLn);
  return true;
}
inline bool c4_slice_ok(const Tc2ExecContext* ctx, const Tc2TapeSlice& s, uint64_t need) noexcept {
  return ctx && ctx->tape_base && c4_aligned(ctx->tape_base, TC2_CACHE_ALIGN) &&
         (s.offset % TC2_CACHE_ALIGN) == 0ULL && s.offset <= ctx->tape_bytes &&
         need <= s.bytes && s.bytes <= ctx->tape_bytes - s.offset;
}
inline Tc2Status c4_map_rc(int rc) noexcept {
  if (rc == 0) return TC2_OK;
  if (rc == 1) return TC2_ERR_INVALID_ARG;
  return TC2_ERR_CUDA;
}
}  // namespace

Tc2Status warmup_v5(int dev) {
  return (warmup_v5_impl(dev) == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status trimul_c4_fwd(const Tc2TriMulFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != 128u || args->prev_ln_stats != nullptr || args->ln_stats_out.valid != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  const int L = static_cast<int>(args->dims->L);
  if (L < 128 || L > 2048) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->z_out.dtype != TC2_DTYPE_BF16 ||
      args->z_in.ld != 128ULL || args->z_out.ld != 128ULL ||
      !args->z_in.ptr || !args->z_out.ptr ||
      !c4_aligned(args->z_in.ptr, 16ULL) || !c4_aligned(args->z_out.ptr, 16ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (args->z_in.rows < T || args->z_out.rows < T) return TC2_ERR_INVALID_ARG;
  TmC4Weights w{};
  if (!c4_unpack_w(args->ctx, args->dims, args->weights, args->outgoing ? 1 : 0, &w)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int Ls = round_up_8(L);
  const uint64_t Ts = static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls);
  const uint64_t pl_b = Ts * 256ULL * sizeof(bf);
  const uint64_t tri_b = Ts * 128ULL * sizeof(bf);
  const uint64_t z_b = T * 128ULL * sizeof(bf);
  const bool save = (args->save_for_bwd != 0u);
  const int dir = args->outgoing ? 0 : 1;
  bf* planes_buf = nullptr;
  bf* tri_buf = nullptr;
  bf* g_out_c = nullptr;
  bf* y_proj_c = nullptr;
  if (save) {
    if (!args->tape || !c4_slice_ok(args->ctx, args->tape->tm_planes[dir], pl_b) ||
        !c4_slice_ok(args->ctx, args->tape->tm_tri[dir], tri_b) ||
        !c4_slice_ok(args->ctx, args->tape->tm_ps[dir], tri_b) ||
        !c4_slice_ok(args->ctx, args->tape->tm_gs[dir], tri_b)) {
      return TC2_ERR_INVALID_ARG;
    }
    uint8_t* tb = static_cast<uint8_t*>(args->ctx->tape_base);
    planes_buf = reinterpret_cast<bf*>(tb + args->tape->tm_planes[dir].offset);
    tri_buf = reinterpret_cast<bf*>(tb + args->tape->tm_tri[dir].offset);
    g_out_c = reinterpret_cast<bf*>(tb + args->tape->tm_ps[dir].offset);
    y_proj_c = reinterpret_cast<bf*>(tb + args->tape->tm_gs[dir].offset);
  } else {
    const uint64_t pl_a = c4_align256(pl_b);
    const uint64_t tri_a = c4_align256(tri_b);
    if (!args->ctx->scratch_ptr || !c4_aligned(args->ctx->scratch_ptr, 16ULL) ||
        args->ctx->scratch_bytes < pl_a + tri_a) {
      return TC2_ERR_OOM;
    }
    uint8_t* sc = static_cast<uint8_t*>(args->ctx->scratch_ptr);
    planes_buf = reinterpret_cast<bf*>(sc);
    tri_buf = reinterpret_cast<bf*>(sc + pl_a);
    if (c4_overlap(args->z_out.ptr, z_b, planes_buf, pl_a + tri_a) ||
        c4_overlap(args->z_in.ptr, z_b, planes_buf, pl_a + tri_a)) {
      return TC2_ERR_INVALID_ARG;
    }
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  // variant=1 enables K3_2wg3 on rec0 (automatically falls back to K3_2wg2 when save_gp=true).
  const int rc = launch_fwd_v5(
      L, Ls, args->eps_in, args->eps_out, args->outgoing ? 1 : 0,
      args->add_residual != 0u, save,
      static_cast<const bf*>(args->z_in.ptr), seq_m, w,
      args->keep_u8, args->keep_rate_ptr,
      planes_buf, tri_buf, g_out_c, y_proj_c, static_cast<bf*>(args->z_out.ptr),
      /*stage_mask=*/7, /*variant=*/1, static_cast<cudaStream_t>(args->ctx->stream));
  return c4_map_rc(rc);
}

Tc2Status trimul_c4_bwd(const Tc2TriMulBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != 128u) return TC2_ERR_INVALID_ARG;
  const int L = static_cast<int>(args->dims->L);
  if (L < 128 || L > 2048) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->dz_out.dtype != TC2_DTYPE_BF16 ||
      args->dz_in.dtype != TC2_DTYPE_BF16 ||
      args->z_in.ld != 128ULL || args->dz_out.ld != 128ULL || args->dz_in.ld != 128ULL ||
      !args->z_in.ptr || !args->dz_out.ptr || !args->dz_in.ptr ||
      !c4_aligned(args->z_in.ptr, 16ULL) || !c4_aligned(args->dz_out.ptr, 16ULL) ||
      !c4_aligned(args->dz_in.ptr, 16ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (args->z_in.rows < T || args->dz_out.rows < T || args->dz_in.rows < T) return TC2_ERR_INVALID_ARG;
  const uint64_t z_b = T * 128ULL * sizeof(bf);
  if (c4_overlap(args->dz_in.ptr, z_b, args->z_in.ptr, z_b) ||
      c4_overlap(args->dz_in.ptr, z_b, args->dz_out.ptr, z_b)) {
    return TC2_ERR_INVALID_ARG;
  }
  TmC4Weights w{};
  if (!c4_unpack_w(args->ctx, args->dims, args->weights, args->outgoing ? 1 : 0, &w)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int Ls = round_up_8(L);
  const uint64_t Ts = static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls);
  const uint64_t pl_b = Ts * 256ULL * sizeof(bf);
  const uint64_t tri_b = Ts * 128ULL * sizeof(bf);
  const int dir = args->outgoing ? 0 : 1;
  if (!c4_slice_ok(args->ctx, args->tape->tm_planes[dir], pl_b) ||
      !c4_slice_ok(args->ctx, args->tape->tm_tri[dir], tri_b) ||
      !c4_slice_ok(args->ctx, args->tape->tm_ps[dir], tri_b) ||
      !c4_slice_ok(args->ctx, args->tape->tm_gs[dir], tri_b)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t dxg_a = c4_align256(z_b);
  const uint64_t ws_a = c4_align256(tri_b);
  if (!args->ctx->scratch_ptr || !c4_aligned(args->ctx->scratch_ptr, 16ULL) ||
      args->ctx->scratch_bytes < dxg_a + 3ULL * ws_a) {
    return TC2_ERR_OOM;
  }
  uint8_t* sc = static_cast<uint8_t*>(args->ctx->scratch_ptr);
  bf* dxg_ws = reinterpret_cast<bf*>(sc);
  bf* dt_ws = reinterpret_cast<bf*>(sc + dxg_a);
  bf* dl_ws = reinterpret_cast<bf*>(sc + dxg_a + ws_a);
  bf* dr_ws = reinterpret_cast<bf*>(sc + dxg_a + 2ULL * ws_a);
  const uint8_t* tb = static_cast<const uint8_t*>(args->ctx->tape_base);
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const int rc = launch_bwd_v5(
      L, Ls, args->eps_in, args->eps_out, args->outgoing ? 1 : 0,
      args->add_residual != 0u, args->cotangent.add_dz != 0u,
      args->cotangent.preserve_fp32_res_round != 0u,
      static_cast<const bf*>(args->z_in.ptr), static_cast<const bf*>(args->dz_out.ptr),
      seq_m, w, args->keep_u8, args->keep_rate_ptr,
      reinterpret_cast<const bf*>(tb + args->tape->tm_planes[dir].offset),
      reinterpret_cast<const bf*>(tb + args->tape->tm_tri[dir].offset),
      reinterpret_cast<const bf*>(tb + args->tape->tm_ps[dir].offset),
      reinterpret_cast<const bf*>(tb + args->tape->tm_gs[dir].offset),
      dxg_ws, dt_ws, dl_ws, dr_ws, static_cast<bf*>(args->dz_in.ptr),
      /*stage_mask=*/7, /*variant=*/1, static_cast<cudaStream_t>(args->ctx->stream));
  return c4_map_rc(rc);
}

}  // namespace tc2_tm_c4_sm90

#ifdef TC2_SM90A_TM_C4_TEST_API
#define C4_EXPORT __attribute__((visibility("default")))
extern "C" {

C4_EXPORT int tc2_c4_test_warmup() {
  return (tc2_tm_c4_sm90::warmup_v5_impl(-1) == cudaSuccess) ? 0 : 1;
}

C4_EXPORT int tc2_c4_test_max_clusters(int which) {
  using namespace tc2_tm_c4_sm90;
  switch (which) {
    case 0: return max_active_blocks(tm_v5_k1_3cta_np, k1_v5::NTHR, k1_v5::SMEM);
    case 1: return max_active_blocks(tm_v5_k3_2wg_2cta<true, true, true, false>, k3_v5::NTHR, k3_v5_2cta::SMEM);
    case 2: return max_active_blocks(tm_v5_k3_2wg_3cta<true, true, true, false>, k3_v5::NTHR, k3_v5::SMEM);
    case 3: return max_active_blocks(tm_v5_b1_cached_2wg_2cta<true>, k3_v5::NTHR, k3_v5::SMEM);
    case 4: return max_active_blocks(tm_v3_b7_bm64_1wg<true, false, false>, b7_bm64::NTHR, b7_bm64::SMEM);
    case 5: return max_active_blocks(tm_c4_b7alg_bm64_1wg<true, false, false>, b7_bm64::NTHR, b7_bm64::SMEM);
    default: return -1;
  }
}

C4_EXPORT int tc2_c4_test_tm_fwd(
    int L, int Ls, float eps_in, float eps_out, int outgoing, int add_res, int save_for_bwd,
    const void* z, const void* mask_u8,
    const void* w1, const void* wo, const void* wgo,
    const void* bg_bias, const void* bp_bias, const void* bo_bias, const void* bgo_bias,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* keep_u8, const void* keep_rate_ptr,
    void* planes_buf, void* tri_buf, void* out,
    int stage_mask, int variant, void* stream) {
  using namespace tc2_tm_c4_sm90;
  TmC4Weights w{static_cast<const bf*>(w1), static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
                static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
                static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
                static_cast<const float*>(gi), static_cast<const float*>(bi),
                static_cast<const float*>(go), static_cast<const float*>(bo_ln)};
  return launch_fwd_v5(L, Ls, eps_in, eps_out, outgoing, add_res != 0, save_for_bwd != 0,
                       static_cast<const bf*>(z), static_cast<const uint8_t*>(mask_u8), w,
                       static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
                       static_cast<bf*>(planes_buf), static_cast<bf*>(tri_buf), nullptr, nullptr, static_cast<bf*>(out),
                       stage_mask, variant, static_cast<cudaStream_t>(stream));
}

C4_EXPORT int tc2_c4_test_tm_fwd_gp(
    int L, int Ls, float eps_in, float eps_out, int outgoing, int add_res, int save_for_bwd,
    const void* z, const void* mask_u8,
    const void* w1, const void* wo, const void* wgo,
    const void* bg_bias, const void* bp_bias, const void* bo_bias, const void* bgo_bias,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* keep_u8, const void* keep_rate_ptr,
    void* planes_buf, void* tri_buf, void* g_out_cache, void* y_proj_cache, void* out,
    int stage_mask, int variant, void* stream) {
  using namespace tc2_tm_c4_sm90;
  TmC4Weights w{static_cast<const bf*>(w1), static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
                static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
                static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
                static_cast<const float*>(gi), static_cast<const float*>(bi),
                static_cast<const float*>(go), static_cast<const float*>(bo_ln)};
  return launch_fwd_v5(L, Ls, eps_in, eps_out, outgoing, add_res != 0, save_for_bwd != 0,
                       static_cast<const bf*>(z), static_cast<const uint8_t*>(mask_u8), w,
                       static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
                       static_cast<bf*>(planes_buf), static_cast<bf*>(tri_buf),
                       static_cast<bf*>(g_out_cache), static_cast<bf*>(y_proj_cache), static_cast<bf*>(out),
                       stage_mask, variant, static_cast<cudaStream_t>(stream));
}

C4_EXPORT int tc2_c4_test_tm_bwd_gp(
    int L, int Ls, float eps_in, float eps_out, int outgoing, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dy, const void* mask_u8,
    const void* w1, const void* wo, const void* wgo,
    const void* bg_bias, const void* bp_bias, const void* bo_bias, const void* bgo_bias,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* keep_u8, const void* keep_rate_ptr,
    const void* planes_buf, const void* tri_buf,
    const void* g_out_cache, const void* y_proj_cache,
    void* dxg_ws, void* dt_ws, void* dl_ws, void* dr_ws,
    void* dx_out, int stage_mask, int variant, void* stream) {
  using namespace tc2_tm_c4_sm90;
  TmC4Weights w{static_cast<const bf*>(w1), static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
                static_cast<const float*>(bg_bias), static_cast<const float*>(bp_bias),
                static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
                static_cast<const float*>(gi), static_cast<const float*>(bi),
                static_cast<const float*>(go), static_cast<const float*>(bo_ln)};
  return launch_bwd_v5(L, Ls, eps_in, eps_out, outgoing, add_res != 0, add_dz != 0, preserve_fp32_res != 0,
                       static_cast<const bf*>(z_in), static_cast<const bf*>(dy), static_cast<const uint8_t*>(mask_u8), w,
                       static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(keep_rate_ptr),
                       static_cast<const bf*>(planes_buf), static_cast<const bf*>(tri_buf),
                       static_cast<const bf*>(g_out_cache), static_cast<const bf*>(y_proj_cache),
                       static_cast<bf*>(dxg_ws), static_cast<bf*>(dt_ws), static_cast<bf*>(dl_ws), static_cast<bf*>(dr_ws),
                       static_cast<bf*>(dx_out), stage_mask, variant, static_cast<cudaStream_t>(stream));
}

}  // extern "C"
#endif  // TC2_SM90A_TM_C4_TEST_API