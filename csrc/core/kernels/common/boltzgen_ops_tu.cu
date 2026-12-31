// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Standalone CUDA kernels for BoltzGen-specific ops (sm_80/86/89/90a/120a):
//   - Fused SMEM-resident Tensor-Core MiniTriangularUpdate (C_z in {64, 128, 256})
//     + row-chunked general fallback for arbitrary (C_z, C_mid)
//   - Fused vectorized s_to_z broadcast outer sum
//   - Full fused MiniformerLayer / MiniformerNoSeqLayer + stack launcher
//   - Single-kernel SMEM-resident Tensor-Core BoltzGen double-gated
//     ConditionedTransitionBlock (C_a = C_cond = 128, SMEM = 28.5 KiB, 0 B scratch)
//     + fused cuBLAS/uint4 path for C_a in {384, 768} and arbitrary (C_a, C_cond, H)
//   - In-place per-head QK LayerNorm on packed [B*L, 4*H*D] QKVG buffer

#include "boltzgen_ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace ariax_formers::pf {
namespace {

using bf = __nv_bfloat16;

// ============================================================================
// Low-level multi-arch (sm_80/86/89/90a/120a) PTX & math helpers
// ============================================================================

__device__ __forceinline__ float bg_silu_exact_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float bg_sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float bg_bf16_lo(uint32_t u) {
  return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bg_bf16_hi(uint32_t u) {
  return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ uint32_t bg_pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
#else
  const bf b0 = __float2bfloat16_rn(lo);
  const bf b1 = __float2bfloat16_rn(hi);
  uint16_t u0 = 0, u1 = 0;
  std::memcpy(&u0, &b0, sizeof(u0));
  std::memcpy(&u1, &b1, sizeof(u1));
  return static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
#endif
}

__device__ __forceinline__ uint32_t bg_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void bg_cp16_nb(uint32_t dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
#else
  (void)dst;
  (void)src;
#endif
}

__device__ __forceinline__ void bg_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void bg_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

__device__ __forceinline__ void bg_ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
#else
  r[0] = r[1] = r[2] = r[3] = 0u;
  (void)addr;
#endif
}

__device__ __forceinline__ void bg_ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr)
               : "memory");
#else
  r[0] = r[1] = 0u;
  (void)addr;
#endif
}

__device__ __forceinline__ void bg_mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
#endif
}

// Bank-conflict-free SMEM swizzles (16B chunk index c16 -> BF16 column offset).
template <int WIDTH>
__device__ __forceinline__ int bg_swz(int r, int c16) {
  if constexpr (WIDTH == 32) {
    return (c16 ^ ((r >> 1) & 3)) << 3;
  } else {
    return (c16 ^ (r & 7)) << 3;
  }
}

__device__ __forceinline__ float bg_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

inline unsigned bg_grid_256(uint64_t elems) noexcept {
  const uint64_t b = (elems + 255ULL) / 256ULL;
  return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
}

inline bool bg_aligned16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

// ============================================================================
// 1. Fused SMEM-resident Tensor-Core MiniTriangularUpdate kernels
// ============================================================================

template <int C_Z, int BM>
struct alignas(16) BgMiniTmInSmem {
  bf sX[BM][C_Z];
  bf sWp[16][C_Z];
  bf sWg[16][C_Z];
  bf sT[16][BM + 2];  // Stride 66 (132B=33 banks) or 34 (68B=17 banks): 0 bank conflicts!
  float sG[C_Z];
  float sB[C_Z];
  uint8_t sMask[BM];
};

static_assert(sizeof(BgMiniTmInSmem<64, 64>) <= kBgMaxSmemBytes, "MiniTmIn C=64 SMEM > 48 KiB");
static_assert(sizeof(BgMiniTmInSmem<128, 64>) <= kBgMaxSmemBytes, "MiniTmIn C=128 SMEM > 48 KiB");
static_assert(sizeof(BgMiniTmInSmem<256, 32>) <= kBgMaxSmemBytes, "MiniTmIn C=256 SMEM > 48 KiB");

// Fused MiniTriangularUpdate Input Stage:
//   z_in[L, L, C_Z] -> exact FP32 LN_in -> (p_in * sigmoid(g_in)) * pair_mask
//   -> coalesced transpose into ab_cll[C_Z, L, L] (= [a1; b1; a2; b2], each [C_Z/4, L, L]).
// NaN-safe: masked (i, j) never loads z_in and writes exact 0.0f into ab_cll!
template <int C_Z, int BM, int WARP_M, int WARP_N>
__global__ void __launch_bounds__(128, 2) bg_mini_trimul_fused_in_tc_kernel(
    const bf* __restrict__ z_in,
    const bf* __restrict__ w_p_in,
    const bf* __restrict__ w_g_in,
    const float* __restrict__ b_p_in,
    const float* __restrict__ b_g_in,
    const float* __restrict__ ln_in_s,
    const float* __restrict__ ln_in_b,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ ab_cll,
    uint32_t L,
    uint8_t norm_kind,
    uint8_t has_scale,
    uint8_t has_offset,
    float eps) {
  static_assert(C_Z == 64 || C_Z == 128 || C_Z == 256, "C_Z must be 64, 128, or 256");
  static_assert(WARP_M * WARP_N == 4, "4 warps / 128 threads");
  static_assert(BM == WARP_M * 16, "Each warp owns 16 pair rows");

  constexpr int kVecs = C_Z / 8;         // 8, 16, 32
  constexpr int kLanes = kVecs;          // subwarp width per row
  constexpr int kRowsPerPass = 128 / kLanes;
  constexpr int kKTiles = C_Z / 16;      // 4, 8, 16
  constexpr int kTilesN8 = (WARP_N == 2) ? 1 : 2;
  constexpr float kInvC = 1.0f / static_cast<float>(C_Z);

  __shared__ BgMiniTmInSmem<C_Z, BM> sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid / WARP_N;
  const int wn = wid % WARP_N;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t p0 = static_cast<uint64_t>(blockIdx.x) * BM;
  if (p0 >= L2) return;

  for (int c = tid; c < C_Z; c += 128) {
    sm.sG[c] = (has_scale && ln_in_s) ? ln_in_s[c] : 1.0f;
    sm.sB[c] = (has_offset && ln_in_b && norm_kind == AFM_PF_NORM_LN) ? ln_in_b[c] : 0.0f;
  }
  if (tid < BM) {
    const uint64_t ij = p0 + static_cast<uint64_t>(tid);
    bool ok = (ij < L2);
    if (ok) {
      const uint32_t i = static_cast<uint32_t>(ij / L);
      const uint32_t j = static_cast<uint32_t>(ij - static_cast<uint64_t>(i) * L);
      ok = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
           (!pair_mask_2d || pair_mask_2d[ij] != 0u);
    }
    sm.sMask[tid] = ok ? 1u : 0u;
  }
  __syncthreads();

  // Stage 0: Load valid z_in rows once, exact FP32 LN_in, pack BF16 into swizzled sX.
  const int row_in_pass = tid / kLanes;
  const int lane_c = tid & (kLanes - 1);
  const int c_off = lane_c * 8;
  for (int pass = 0; pass < BM; pass += kRowsPerPass) {
    const int r = pass + row_in_pass;
    const uint64_t ij = p0 + static_cast<uint64_t>(r);
    const bool valid = (sm.sMask[r] != 0u);

    float xv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float sum = 0.0f, sum_sq = 0.0f;
    if (valid) {
      const uint4 zv = reinterpret_cast<const uint4*>(z_in + ij * C_Z)[lane_c];
      xv[0] = bg_bf16_lo(zv.x);
      xv[1] = bg_bf16_hi(zv.x);
      xv[2] = bg_bf16_lo(zv.y);
      xv[3] = bg_bf16_hi(zv.y);
      xv[4] = bg_bf16_lo(zv.z);
      xv[5] = bg_bf16_hi(zv.z);
      xv[6] = bg_bf16_lo(zv.w);
      xv[7] = bg_bf16_hi(zv.w);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sum += xv[k];
        sum_sq = fmaf(xv[k], xv[k], sum_sq);
      }
    }
    if (norm_kind != AFM_PF_NORM_IDENTITY) {
#pragma unroll
      for (int o = kLanes >> 1; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
      }
      const float mean = (norm_kind == AFM_PF_NORM_LN) ? (sum * kInvC) : 0.0f;
      const float var = (norm_kind == AFM_PF_NORM_LN)
                            ? fmaxf(sum_sq * kInvC - mean * mean, 0.0f)
                            : (sum_sq * kInvC);
      const float rstd = rsqrtf(var + eps);
      if (valid) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          xv[k] = fmaf((xv[k] - mean) * rstd, sm.sG[c_off + k], sm.sB[c_off + k]);
        }
      }
    }

    uint4 out_u;
    if (valid) {
      out_u.x = bg_pack_bf16x2(xv[0], xv[1]);
      out_u.y = bg_pack_bf16x2(xv[2], xv[3]);
      out_u.z = bg_pack_bf16x2(xv[4], xv[5]);
      out_u.w = bg_pack_bf16x2(xv[6], xv[7]);
    } else {
      out_u = make_uint4(0u, 0u, 0u, 0u);
    }
    *reinterpret_cast<uint4*>(&sm.sX[r][bg_swz<C_Z>(r, lane_c)]) = out_u;
  }
  __syncthreads();

  const int r0 = wm * 16 + gid;
  const int r1 = r0 + 8;
  const bool m0 = (sm.sMask[r0] != 0u);
  const bool m1 = (sm.sMask[r1] != 0u);

  // Stage 1: Stream 16 output channels at a time -> gated projection -> coalesced transpose.
  for (int c0 = 0; c0 < C_Z; c0 += 16) {
    for (int idx = tid; idx < 16 * kVecs; idx += 128) {
      const int wr = idx / kVecs;
      const int c16 = idx % kVecs;
      const int swz = bg_swz<C_Z>(wr, c16);
      const uint64_t g_off = static_cast<uint64_t>(c0 + wr) * C_Z + c16 * 8;
      bg_cp16_nb(bg_smem_u32(&sm.sWp[wr][swz]), w_p_in + g_off);
      bg_cp16_nb(bg_smem_u32(&sm.sWg[wr][swz]), w_g_in + g_off);
    }
    bg_cp_commit();
    bg_cp_wait<0>();
    __syncthreads();

    float acc_p[kTilesN8][4];
    float acc_g[kTilesN8][4];
#pragma unroll
    for (int nt = 0; nt < kTilesN8; ++nt) {
      acc_p[nt][0] = acc_p[nt][1] = acc_p[nt][2] = acc_p[nt][3] = 0.0f;
      acc_g[nt][0] = acc_g[nt][1] = acc_g[nt][2] = acc_g[nt][3] = 0.0f;
    }

#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
      const int xr = wm * 16 + (lane & 15);
      const int xc16 = kt * 2 + (lane >> 4);
      uint32_t x_f[4];
      bg_ldsm_x4(x_f, bg_smem_u32(&sm.sX[xr][bg_swz<C_Z>(xr, xc16)]));

      if constexpr (WARP_N == 1) {
        const int wr = ((lane >> 4) * 8) + (lane & 7);
        const int wc16 = kt * 2 + ((lane >> 3) & 1);
        uint32_t wp_f[4], wg_f[4];
        bg_ldsm_x4(wp_f, bg_smem_u32(&sm.sWp[wr][bg_swz<C_Z>(wr, wc16)]));
        bg_ldsm_x4(wg_f, bg_smem_u32(&sm.sWg[wr][bg_swz<C_Z>(wr, wc16)]));
        bg_mma_m16n8k16(acc_p[0], x_f, wp_f[0], wp_f[1]);
        bg_mma_m16n8k16(acc_p[1], x_f, wp_f[2], wp_f[3]);
        bg_mma_m16n8k16(acc_g[0], x_f, wg_f[0], wg_f[1]);
        bg_mma_m16n8k16(acc_g[1], x_f, wg_f[2], wg_f[3]);
      } else {
        const int wr = wn * 8 + (lane & 7);
        const int wc16 = kt * 2 + ((lane >> 3) & 1);
        uint32_t wp_f[2], wg_f[2];
        bg_ldsm_x2(wp_f, bg_smem_u32(&sm.sWp[wr][bg_swz<C_Z>(wr, wc16)]));
        bg_ldsm_x2(wg_f, bg_smem_u32(&sm.sWg[wr][bg_swz<C_Z>(wr, wc16)]));
        bg_mma_m16n8k16(acc_p[0], x_f, wp_f[0], wp_f[1]);
        bg_mma_m16n8k16(acc_g[0], x_f, wg_f[0], wg_f[1]);
      }
    }

#pragma unroll
    for (int nt = 0; nt < kTilesN8; ++nt) {
      const int cl0 = wn * (8 * kTilesN8) + nt * 8 + 2 * tid4;
      const int cl1 = cl0 + 1;
      const int cg0 = c0 + cl0;
      const int cg1 = c0 + cl1;
      const float bp0 = b_p_in ? b_p_in[cg0] : 0.0f;
      const float bp1 = b_p_in ? b_p_in[cg1] : 0.0f;
      const float bg0 = b_g_in ? b_g_in[cg0] : 0.0f;
      const float bg1 = b_g_in ? b_g_in[cg1] : 0.0f;

      const float v00 = m0 ? ((acc_p[nt][0] + bp0) * bg_sigmoid_f32(acc_g[nt][0] + bg0)) : 0.0f;
      const float v01 = m0 ? ((acc_p[nt][1] + bp1) * bg_sigmoid_f32(acc_g[nt][1] + bg1)) : 0.0f;
      const float v10 = m1 ? ((acc_p[nt][2] + bp0) * bg_sigmoid_f32(acc_g[nt][2] + bg0)) : 0.0f;
      const float v11 = m1 ? ((acc_p[nt][3] + bp1) * bg_sigmoid_f32(acc_g[nt][3] + bg1)) : 0.0f;

      sm.sT[cl0][r0] = __float2bfloat16_rn(v00);
      sm.sT[cl1][r0] = __float2bfloat16_rn(v01);
      sm.sT[cl0][r1] = __float2bfloat16_rn(v10);
      sm.sT[cl1][r1] = __float2bfloat16_rn(v11);
    }
    __syncthreads();

    // Coalesced 128B (BM=64) or 64B (BM=32) write into ab_cll[C_Z, L, L].
    if constexpr (BM == 64) {
      const int r = tid & 63;
      const int c_step = tid >> 6;  // 0..1
      if (p0 + static_cast<uint64_t>(r) < L2) {
#pragma unroll
        for (int cl = c_step; cl < 16; cl += 2) {
          ab_cll[static_cast<uint64_t>(c0 + cl) * L2 + p0 + r] = sm.sT[cl][r];
        }
      }
    } else {
      const int r = tid & 31;
      const int c_step = tid >> 5;  // 0..3
      if (p0 + static_cast<uint64_t>(r) < L2) {
#pragma unroll
        for (int cl = c_step; cl < 16; cl += 4) {
          ab_cll[static_cast<uint64_t>(c0 + cl) * L2 + p0 + r] = sm.sT[cl][r];
        }
      }
    }
    __syncthreads();
  }
}

template <int C_MID, int BM>
struct alignas(16) BgMiniTmOutSmem {
  bf sT[C_MID][BM + 2];  // Coalesced [C_MID, BM] load + bank-conflict-free transpose!
  bf sY[BM][C_MID];      // Swizzled normalized y_n [BM, C_MID]
  bf sWp[16][C_MID];
  bf sWg[16][C_MID];
  float sG[C_MID];
  float sB[C_MID];
};

static_assert(sizeof(BgMiniTmOutSmem<32, 64>) <= kBgMaxSmemBytes, "MiniTmOut C=64 SMEM > 48 KiB");
static_assert(sizeof(BgMiniTmOutSmem<64, 64>) <= kBgMaxSmemBytes, "MiniTmOut C=128 SMEM > 48 KiB");
static_assert(sizeof(BgMiniTmOutSmem<128, 32>) <= kBgMaxSmemBytes, "MiniTmOut C=256 SMEM > 48 KiB");

// Fused MiniTriangularUpdate Output Stage:
//   t_cll[C_MID, L, L] -> coalesced transpose + exact FP32 LN_out ->
//   delta = p_out(y_n) * sigmoid(g_out(y_n)) -> z_out = (add_residual ? z_in : 0) + delta.
// Alias-safe: z_out may equal z_in!
template <int C_Z, int C_MID, int BM, int WARP_M, int WARP_N>
__global__ void __launch_bounds__(128, 2) bg_mini_trimul_fused_out_tc_kernel(
    const bf* __restrict__ t_cll,
    const bf* z_in,
    bf* z_out,
    const bf* __restrict__ w_p_out,
    const bf* __restrict__ w_g_out,
    const float* __restrict__ b_p_out,
    const float* __restrict__ b_g_out,
    const float* __restrict__ ln_out_s,
    const float* __restrict__ ln_out_b,
    uint64_t L2,
    uint8_t norm_kind,
    uint8_t has_scale,
    uint8_t has_offset,
    uint8_t add_residual,
    float eps) {
  static_assert(C_MID == 32 || C_MID == 64 || C_MID == 128, "C_MID must be 32, 64, or 128");
  static_assert(C_Z == 2 * C_MID, "Fast TC MiniTriMul expects C_Z == 2 * C_MID");
  static_assert(WARP_M * WARP_N == 4, "4 warps / 128 threads");
  static_assert(BM == WARP_M * 16, "Each warp owns 16 pair rows");

  constexpr int kVecs = C_MID / 8;         // 4, 8, 16
  constexpr int kLanes = kVecs;            // 4, 8, 16 (divides 32!)
  constexpr int kRowsPerPass = 128 / kLanes;
  constexpr int kKTiles = C_MID / 16;      // 2, 4, 8
  constexpr int kTilesN8 = (WARP_N == 2) ? 1 : 2;
  constexpr float kInvC = 1.0f / static_cast<float>(C_MID);

  __shared__ BgMiniTmOutSmem<C_MID, BM> sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid / WARP_N;
  const int wn = wid % WARP_N;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const uint64_t p0 = static_cast<uint64_t>(blockIdx.x) * BM;
  if (p0 >= L2) return;

  for (int c = tid; c < C_MID; c += 128) {
    sm.sG[c] = (has_scale && ln_out_s) ? ln_out_s[c] : 1.0f;
    sm.sB[c] = (has_offset && ln_out_b && norm_kind == AFM_PF_NORM_LN) ? ln_out_b[c] : 0.0f;
  }

  // Coalesced load of t_cll[0..C_MID-1, p0..p0+BM-1] into sT[C_MID][BM+2].
  if constexpr (BM == 64) {
    const int r_loc = tid & 63;
    const int c_step = tid >> 6;  // 0..1
    const uint64_t ij_r = p0 + static_cast<uint64_t>(r_loc);
    const bool ij_ok = (ij_r < L2);
    for (int c = c_step; c < C_MID; c += 2) {
      sm.sT[c][r_loc] = ij_ok ? t_cll[static_cast<uint64_t>(c) * L2 + ij_r]
                              : __float2bfloat16_rn(0.0f);
    }
  } else {
    const int r_loc = tid & 31;
    const int c_step = tid >> 5;  // 0..3
    const uint64_t ij_r = p0 + static_cast<uint64_t>(r_loc);
    const bool ij_ok = (ij_r < L2);
    for (int c = c_step; c < C_MID; c += 4) {
      sm.sT[c][r_loc] = ij_ok ? t_cll[static_cast<uint64_t>(c) * L2 + ij_r]
                              : __float2bfloat16_rn(0.0f);
    }
  }
  __syncthreads();

  // Stage 0: Subwarp-per-row exact FP32 LN_out -> swizzled sY[BM][C_MID].
  const int row_in_pass = tid / kLanes;
  const int lane_c = tid & (kLanes - 1);
  const int c_off = lane_c * 8;
  for (int pass = 0; pass < BM; pass += kRowsPerPass) {
    const int r = pass + row_in_pass;
    const bool valid = (p0 + static_cast<uint64_t>(r) < L2);

    float xv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float sum = 0.0f, sum_sq = 0.0f;
    if (valid) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float v = __bfloat162float(sm.sT[c_off + k][r]);
        xv[k] = v;
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
      }
    }
    if (norm_kind != AFM_PF_NORM_IDENTITY) {
#pragma unroll
      for (int o = kLanes >> 1; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
      }
      const float mean = (norm_kind == AFM_PF_NORM_LN) ? (sum * kInvC) : 0.0f;
      const float var = (norm_kind == AFM_PF_NORM_LN)
                            ? fmaxf(sum_sq * kInvC - mean * mean, 0.0f)
                            : (sum_sq * kInvC);
      const float rstd = rsqrtf(var + eps);
      if (valid) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          xv[k] = fmaf((xv[k] - mean) * rstd, sm.sG[c_off + k], sm.sB[c_off + k]);
        }
      }
    }
    uint4 out_u;
    if (valid) {
      out_u.x = bg_pack_bf16x2(xv[0], xv[1]);
      out_u.y = bg_pack_bf16x2(xv[2], xv[3]);
      out_u.z = bg_pack_bf16x2(xv[4], xv[5]);
      out_u.w = bg_pack_bf16x2(xv[6], xv[7]);
    } else {
      out_u = make_uint4(0u, 0u, 0u, 0u);
    }
    *reinterpret_cast<uint4*>(&sm.sY[r][bg_swz<C_MID>(r, lane_c)]) = out_u;
  }
  __syncthreads();

  const int r0 = wm * 16 + gid;
  const int r1 = r0 + 8;
  const uint64_t tok0 = p0 + static_cast<uint64_t>(r0);
  const uint64_t tok1 = p0 + static_cast<uint64_t>(r1);

  // Stage 1: Stream 16 output channels at a time -> p_out(y_n) * sigmoid(g_out(y_n)) + residual.
  for (int c0 = 0; c0 < C_Z; c0 += 16) {
    for (int idx = tid; idx < 16 * kVecs; idx += 128) {
      const int wr = idx / kVecs;
      const int c16 = idx % kVecs;
      const int swz = bg_swz<C_MID>(wr, c16);
      const uint64_t g_off = static_cast<uint64_t>(c0 + wr) * C_MID + c16 * 8;
      bg_cp16_nb(bg_smem_u32(&sm.sWp[wr][swz]), w_p_out + g_off);
      bg_cp16_nb(bg_smem_u32(&sm.sWg[wr][swz]), w_g_out + g_off);
    }
    bg_cp_commit();
    bg_cp_wait<0>();
    __syncthreads();

    float acc_p[kTilesN8][4];
    float acc_g[kTilesN8][4];
#pragma unroll
    for (int nt = 0; nt < kTilesN8; ++nt) {
      acc_p[nt][0] = acc_p[nt][1] = acc_p[nt][2] = acc_p[nt][3] = 0.0f;
      acc_g[nt][0] = acc_g[nt][1] = acc_g[nt][2] = acc_g[nt][3] = 0.0f;
    }

#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
      const int yr = wm * 16 + (lane & 15);
      const int yc16 = kt * 2 + (lane >> 4);
      uint32_t y_f[4];
      bg_ldsm_x4(y_f, bg_smem_u32(&sm.sY[yr][bg_swz<C_MID>(yr, yc16)]));

      if constexpr (WARP_N == 1) {
        const int wr = ((lane >> 4) * 8) + (lane & 7);
        const int wc16 = kt * 2 + ((lane >> 3) & 1);
        uint32_t wp_f[4], wg_f[4];
        bg_ldsm_x4(wp_f, bg_smem_u32(&sm.sWp[wr][bg_swz<C_MID>(wr, wc16)]));
        bg_ldsm_x4(wg_f, bg_smem_u32(&sm.sWg[wr][bg_swz<C_MID>(wr, wc16)]));
        bg_mma_m16n8k16(acc_p[0], y_f, wp_f[0], wp_f[1]);
        bg_mma_m16n8k16(acc_p[1], y_f, wp_f[2], wp_f[3]);
        bg_mma_m16n8k16(acc_g[0], y_f, wg_f[0], wg_f[1]);
        bg_mma_m16n8k16(acc_g[1], y_f, wg_f[2], wg_f[3]);
      } else {
        const int wr = wn * 8 + (lane & 7);
        const int wc16 = kt * 2 + ((lane >> 3) & 1);
        uint32_t wp_f[2], wg_f[2];
        bg_ldsm_x2(wp_f, bg_smem_u32(&sm.sWp[wr][bg_swz<C_MID>(wr, wc16)]));
        bg_ldsm_x2(wg_f, bg_smem_u32(&sm.sWg[wr][bg_swz<C_MID>(wr, wc16)]));
        bg_mma_m16n8k16(acc_p[0], y_f, wp_f[0], wp_f[1]);
        bg_mma_m16n8k16(acc_g[0], y_f, wg_f[0], wg_f[1]);
      }
    }

#pragma unroll
    for (int nt = 0; nt < kTilesN8; ++nt) {
      const uint32_t col = static_cast<uint32_t>(c0 + wn * (8 * kTilesN8) + nt * 8 + 2 * tid4);
      const float bp0 = b_p_out ? b_p_out[col] : 0.0f;
      const float bp1 = b_p_out ? b_p_out[col + 1u] : 0.0f;
      const float bg0 = b_g_out ? b_g_out[col] : 0.0f;
      const float bg1 = b_g_out ? b_g_out[col + 1u] : 0.0f;

      if (tok0 < L2) {
        float d0 = (acc_p[nt][0] + bp0) * bg_sigmoid_f32(acc_g[nt][0] + bg0);
        float d1 = (acc_p[nt][1] + bp1) * bg_sigmoid_f32(acc_g[nt][1] + bg1);
        if (add_residual) {
          const uint32_t zv = *reinterpret_cast<const uint32_t*>(z_in + tok0 * C_Z + col);
          d0 += bg_bf16_lo(zv);
          d1 += bg_bf16_hi(zv);
        }
        *reinterpret_cast<uint32_t*>(z_out + tok0 * C_Z + col) = bg_pack_bf16x2(d0, d1);
      }
      if (tok1 < L2) {
        float d2 = (acc_p[nt][2] + bp0) * bg_sigmoid_f32(acc_g[nt][2] + bg0);
        float d3 = (acc_p[nt][3] + bp1) * bg_sigmoid_f32(acc_g[nt][3] + bg1);
        if (add_residual) {
          const uint32_t zv = *reinterpret_cast<const uint32_t*>(z_in + tok1 * C_Z + col);
          d2 += bg_bf16_lo(zv);
          d3 += bg_bf16_hi(zv);
        }
        *reinterpret_cast<uint32_t*>(z_out + tok1 * C_Z + col) = bg_pack_bf16x2(d2, d3);
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// General fallback kernels for MiniTriangularUpdate (arbitrary C_z, C_mid)
// ============================================================================

struct alignas(16) BgTile32x64Smem {
  bf tile[32][66];  // 4,224 B <= 48 KiB; 132B = 33 banks, 0 bank conflicts
};
static_assert(sizeof(BgTile32x64Smem) <= kBgMaxSmemBytes, "BgTile32x64Smem > 48 KiB");

__global__ void __launch_bounds__(256) bg_mini_trimul_gate_transpose_tiled_kernel(
    const bf* __restrict__ p_llc,
    const bf* __restrict__ g_llc,
    const float* __restrict__ bp,
    const float* __restrict__ bg,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_cll,
    uint32_t i0,
    uint32_t nr,
    uint32_t L,
    uint32_t C_tot) {
  constexpr uint32_t TC = 32u;
  constexpr uint32_t TP = 64u;
  __shared__ BgTile32x64Smem sm;

  const uint32_t c0 = blockIdx.y * TC;
  const uint64_t p0 = static_cast<uint64_t>(blockIdx.x) * TP;
  const uint64_t np = static_cast<uint64_t>(nr) * L;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t g_ij0 = static_cast<uint64_t>(i0) * L + p0;

  const uint32_t tx = threadIdx.x;  // 0..31
  const uint32_t ty = threadIdx.y;  // 0..7
  const uint32_t c = c0 + tx;
  const bool c_ok = (c < C_tot);
  const float bpv = (c_ok && bp) ? bp[c] : 0.0f;
  const float bgv = (c_ok && bg) ? bg[c] : 0.0f;

#pragma unroll
  for (uint32_t py = ty; py < TP; py += 8u) {
    const uint64_t local_ij = p0 + py;
    bf out_v = __float2bfloat16_rn(0.0f);
    if (c_ok && local_ij < np) {
      const uint32_t li = static_cast<uint32_t>(local_ij / L);
      const uint32_t j = static_cast<uint32_t>(local_ij - static_cast<uint64_t>(li) * L);
      const uint32_t i = i0 + li;
      const uint64_t ij = static_cast<uint64_t>(i) * L + j;
      const bool valid = (!seq_mask || (seq_mask[i] != 0u && seq_mask[j] != 0u)) &&
                         (!pair_mask_2d || pair_mask_2d[ij] != 0u);
      if (valid) {
        const uint64_t idx = local_ij * C_tot + c;
        const float pv = __bfloat162float(p_llc[idx]) + bpv;
        const float gv = bg_sigmoid_f32(__bfloat162float(g_llc[idx]) + bgv);
        out_v = __float2bfloat16_rn(pv * gv);
      }
    }
    sm.tile[tx][py] = out_v;
  }
  __syncthreads();

#pragma unroll
  for (uint32_t c_loc = ty; c_loc < TC; c_loc += 8u) {
    const uint32_t cw = c0 + c_loc;
    if (cw < C_tot) {
      bf* dst_row = out_cll + static_cast<uint64_t>(cw) * L2 + g_ij0;
      if (p0 + tx < np) dst_row[tx] = sm.tile[c_loc][tx];
      if (p0 + 32u + tx < np) dst_row[32u + tx] = sm.tile[c_loc][32u + tx];
    }
  }
}

struct alignas(16) BgTile64x32Smem {
  bf tile[64][34];  // 4,352 B <= 48 KiB; 68B = 17 banks, 0 bank conflicts
};
static_assert(sizeof(BgTile64x32Smem) <= kBgMaxSmemBytes, "BgTile64x32Smem > 48 KiB");

__global__ void __launch_bounds__(256) bg_transpose_cll_to_llc_chunk_kernel(
    const bf* __restrict__ src_cll,
    bf* __restrict__ dst_llc,
    uint64_t p_off,
    uint64_t np,
    uint64_t L2,
    uint32_t C_mid) {
  constexpr uint32_t TC = 32u;
  constexpr uint32_t TP = 64u;
  __shared__ BgTile64x32Smem sm;

  const uint64_t p0 = static_cast<uint64_t>(blockIdx.x) * TP;
  const uint32_t c0 = blockIdx.y * TC;
  const uint32_t tx = threadIdx.x;  // 0..31
  const uint32_t ty = threadIdx.y;  // 0..7

#pragma unroll
  for (uint32_t c_loc = ty; c_loc < TC; c_loc += 8u) {
    const uint32_t c = c0 + c_loc;
    if (c < C_mid) {
      const bf* src_row = src_cll + static_cast<uint64_t>(c) * L2 + p_off + p0;
      sm.tile[tx][c_loc] = (p0 + tx < np) ? src_row[tx] : __float2bfloat16_rn(0.0f);
      sm.tile[32u + tx][c_loc] =
          (p0 + 32u + tx < np) ? src_row[32u + tx] : __float2bfloat16_rn(0.0f);
    }
  }
  __syncthreads();

  const uint32_t c_w = c0 + tx;
  if (c_w < C_mid) {
#pragma unroll
    for (uint32_t py = ty; py < TP; py += 8u) {
      const uint64_t local_ij = p0 + py;
      if (local_ij < np) {
        dst_llc[local_ij * C_mid + c_w] = sm.tile[py][tx];
      }
    }
  }
}

__global__ void __launch_bounds__(256) bg_out_gate_res_kernel(
    const bf* z_in,
    const bf* __restrict__ p_out,
    const bf* __restrict__ g_out,
    const float* __restrict__ b_op,
    const float* __restrict__ b_og,
    bf* z_out,
    uint64_t np,
    uint32_t C_z,
    uint8_t add_residual) {
  const uint64_t total = np * C_z;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c = static_cast<uint32_t>(idx % C_z);
    const float pv = __bfloat162float(p_out[idx]) + (b_op ? b_op[c] : 0.0f);
    const float gv = bg_sigmoid_f32(__bfloat162float(g_out[idx]) + (b_og ? b_og[c] : 0.0f));
    const float r = add_residual ? __bfloat162float(z_in[idx]) : 0.0f;
    z_out[idx] = __float2bfloat16_rn(fmaf(pv, gv, r));
  }
}

// ============================================================================
// 2. Fused s_to_z broadcast outer sum kernels
// ============================================================================

__global__ void __launch_bounds__(256) bg_s_to_z_outer_add_vec_kernel(
    const bf* z_in,
    const bf* __restrict__ a_blc,
    const bf* __restrict__ b_blc,
    const float* __restrict__ b1,
    const float* __restrict__ b2,
    bf* z_out,
    uint32_t B,
    uint32_t L,
    uint32_t C_z,
    uint8_t add_residual,
    uint8_t fused_ab) {
  const uint64_t vecs_per_row = C_z >> 3;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total_vecs = static_cast<uint64_t>(B) * L2 * vecs_per_row;
  const uint64_t ab_stride_vecs = fused_ab ? (2ULL * vecs_per_row) : vecs_per_row;
  const uint4* z4 = z_in ? reinterpret_cast<const uint4*>(z_in) : nullptr;
  const uint4* a4 = reinterpret_cast<const uint4*>(a_blc);
  const uint4* b4 = reinterpret_cast<const uint4*>(b_blc);
  uint4* o4 = reinterpret_cast<uint4*>(z_out);

  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total_vecs; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t cv = idx % vecs_per_row;
    const uint64_t pair_lin = idx / vecs_per_row;
    const uint64_t b = pair_lin / L2;
    const uint64_t ij = pair_lin - b * L2;
    const uint64_t i = ij / L;
    const uint64_t j = ij - i * L;
    const uint64_t a_idx = (b * L + i) * ab_stride_vecs + cv;
    const uint64_t b_idx = (b * L + j) * ab_stride_vecs + (fused_ab ? vecs_per_row : 0ULL) + cv;

    const uint4 av = a4[a_idx];
    const uint4 bv = b4[b_idx];
    const uint32_t c0 = static_cast<uint32_t>(cv << 3);

    float af[8] = {bg_bf16_lo(av.x), bg_bf16_hi(av.x), bg_bf16_lo(av.y), bg_bf16_hi(av.y),
                   bg_bf16_lo(av.z), bg_bf16_hi(av.z), bg_bf16_lo(av.w), bg_bf16_hi(av.w)};
    float bf_v[8] = {bg_bf16_lo(bv.x), bg_bf16_hi(bv.x), bg_bf16_lo(bv.y), bg_bf16_hi(bv.y),
                     bg_bf16_lo(bv.z), bg_bf16_hi(bv.z), bg_bf16_lo(bv.w), bg_bf16_hi(bv.w)};
    float zf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (add_residual && z4) {
      const uint4 zv = z4[idx];
      zf[0] = bg_bf16_lo(zv.x);
      zf[1] = bg_bf16_hi(zv.x);
      zf[2] = bg_bf16_lo(zv.y);
      zf[3] = bg_bf16_hi(zv.y);
      zf[4] = bg_bf16_lo(zv.z);
      zf[5] = bg_bf16_hi(zv.z);
      zf[6] = bg_bf16_lo(zv.w);
      zf[7] = bg_bf16_hi(zv.w);
    }
    float out[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float bias = (b1 ? b1[c0 + k] : 0.0f) + (b2 ? b2[c0 + k] : 0.0f);
      out[k] = zf[k] + af[k] + bf_v[k] + bias;
    }
    uint4 res;
    res.x = bg_pack_bf16x2(out[0], out[1]);
    res.y = bg_pack_bf16x2(out[2], out[3]);
    res.z = bg_pack_bf16x2(out[4], out[5]);
    res.w = bg_pack_bf16x2(out[6], out[7]);
    o4[idx] = res;
  }
}

__global__ void __launch_bounds__(256) bg_s_to_z_outer_add_scalar_kernel(
    const bf* z_in,
    const bf* __restrict__ a_blc,
    const bf* __restrict__ b_blc,
    const float* __restrict__ b1,
    const float* __restrict__ b2,
    bf* z_out,
    uint32_t B,
    uint32_t L,
    uint32_t C_z,
    uint8_t add_residual,
    uint8_t fused_ab) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = static_cast<uint64_t>(B) * L2 * C_z;
  const uint64_t ab_stride = fused_ab ? (2ULL * C_z) : static_cast<uint64_t>(C_z);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c = static_cast<uint32_t>(idx % C_z);
    const uint64_t pair_lin = idx / C_z;
    const uint64_t b = pair_lin / L2;
    const uint64_t ij = pair_lin - b * L2;
    const uint64_t i = ij / L;
    const uint64_t j = ij - i * L;
    const float av = __bfloat162float(a_blc[(b * L + i) * ab_stride + c]);
    const float bv = __bfloat162float(b_blc[(b * L + j) * ab_stride + (fused_ab ? C_z : 0ULL) + c]);
    const float rv = (add_residual && z_in) ? __bfloat162float(z_in[idx]) : 0.0f;
    const float bias = (b1 ? b1[c] : 0.0f) + (b2 ? b2[c] : 0.0f);
    z_out[idx] = __float2bfloat16_rn(rv + av + bv + bias);
  }
}

// ============================================================================
// 3. Optional per-head QK LayerNorm on packed [num_tokens, 4*H*D] QKVG buffer
// ============================================================================

__global__ void __launch_bounds__(128) bg_qk_norm_packed_qkvg_kernel(
    bf* qkvg,
    const float* __restrict__ q_s,
    const float* __restrict__ q_b,
    const float* __restrict__ k_s,
    const float* __restrict__ k_b,
    uint64_t num_tokens,
    uint32_t H,
    uint32_t D,
    float eps) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  // 2 * num_tokens * H warp items: [0..num_tokens*H) = Q, [num_tokens*H..2*num_tokens*H) = K.
  const uint64_t item = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  const uint64_t total_qh = num_tokens * H;
  if (item >= 2ULL * total_qh) return;

  const bool is_k = (item >= total_qh);
  const uint64_t qh = is_k ? (item - total_qh) : item;
  const uint64_t tok = qh / H;
  const uint32_t h = static_cast<uint32_t>(qh - tok * H);
  const uint32_t HD = H * D;
  bf* row = qkvg + tok * (4ULL * HD) + (is_k ? static_cast<uint64_t>(HD) : 0ULL) +
            static_cast<uint64_t>(h) * D;
  const float* gamma = is_k ? k_s : q_s;
  const float* beta = is_k ? k_b : q_b;

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (uint32_t d = lane; d < D; d += 32u) {
    const float v = __bfloat162float(row[d]);
    sum += v;
    sum_sq = fmaf(v, v, sum_sq);
  }
  sum = bg_warp_sum(sum);
  sum_sq = bg_warp_sum(sum_sq);
  const float inv_d = 1.0f / static_cast<float>(D);
  const float mean = sum * inv_d;
  const float var = fmaxf(sum_sq * inv_d - mean * mean, 0.0f);
  const float rstd = rsqrtf(var + eps);

  for (uint32_t d = lane; d < D; d += 32u) {
    float y = (__bfloat162float(row[d]) - mean) * rstd;
    if (gamma) y *= gamma[d];
    if (beta) y += beta[d];
    row[d] = __float2bfloat16_rn(y);
  }
}

// ============================================================================
// 4. BoltzGen Double-Gated ConditionedTransitionBlock kernels
// ============================================================================

struct alignas(16) BgCondTransC128Smem {
  bf sS[32][128];         // 8,192 B: s_hat in Stage 0-1, raw s_cond in Stage 3
  bf sA[32][128];         // 8,192 B: a_hat -> a_tilde in Stage 0-2, pre-post_ln y in Stage 3-4
  bf sH[32][32];          // 2,048 B: double-gated hidden b = silu(g) * u * v
  uint8_t sW_raw[8192];   // 8,192 B: 2x [16][128] BF16 OR [128][32] BF16
  float sNormS[128];      //   512 B
  float sBScale[128];     //   512 B
  float sBOg[128];        //   512 B
  float sPostG[128];      //   512 B
  float sPostB[128];      //   512 B
};
static_assert(sizeof(BgCondTransC128Smem) == 29184u, "BgCondTransC128Smem expected 29,184 B");
static_assert(sizeof(BgCondTransC128Smem) <= kBgMaxSmemBytes, "BgCondTransC128Smem > 48 KiB");

// Single-kernel SMEM-resident Tensor-Core BoltzGen double-gated ConditionedTransitionBlock
// for C_a == C_cond == 128, H % 32 == 0 (AtomAttentionEncoder & AtomAttentionDecoder):
//   - 0 B scratch, 0 cuBLAS calls, ~12x HBM traffic cut, 28.5 KiB SMEM (>= 3 CTAs/SM!)
//   - Exact lucidrains math:
//       a_tilde = sigmoid(s_hat @ w_scale^T + b_scale) * a_hat + (s_hat @ w_bias^T)
//       b       = (silu(a_tilde @ w_g^T) * (a_tilde @ w_u^T)) * (a_tilde @ w_v^T)
//       y       = (res_in ? res_in : 0) + sigmoid(s_raw @ w_og^T + b_og) * (b @ w_ba^T)
//       a_out   = has_post_ln ? LN_post(y) : y
//   - Alias-safe for a_out == a_in, a_out == res_in, and a_out == s_cond!
__global__ void __launch_bounds__(128, 2) bg_cond_trans_tc_c128_kernel(
    const bf* a_in,
    const bf* s_cond,
    const bf* res_in,
    bf* a_out,
    const float* __restrict__ adaln_s_ln_s,
    const bf* __restrict__ w_scale,
    const float* __restrict__ b_scale,
    const bf* __restrict__ w_bias,
    const bf* __restrict__ w_u,   // swish_gate first half  [H, 128] (LINEAR)
    const bf* __restrict__ w_g,   // swish_gate second half [H, 128] (SiLU)
    const bf* __restrict__ w_v,   // a_to_b                 [H, 128] (LINEAR)
    const bf* __restrict__ w_ba,  // b_to_a                 [128, H]
    const bf* __restrict__ w_og,  // output_projection      [128, 128]
    const float* __restrict__ b_og,
    const float* __restrict__ post_ln_s,
    const float* __restrict__ post_ln_b,
    uint64_t num_tokens,
    uint32_t H,
    uint8_t has_post_ln,
    float eps_a,
    float eps_s,
    float eps_post) {
  constexpr int C = 128;
  constexpr int BM = 32;
  constexpr int BH = 32;
  constexpr int BH_SUB = 16;
  constexpr int kVecs = 16;  // 128 / 8
  constexpr int kKTiles = 8; // 128 / 16
  constexpr float kInvC = 1.0f / 128.0f;

  __shared__ BgCondTransC128Smem sm;
  bf (*sW0)[C] = reinterpret_cast<bf (*)[C]>(sm.sW_raw);
  bf (*sW1)[C] = reinterpret_cast<bf (*)[C]>(sm.sW_raw + sizeof(bf) * BH_SUB * C);
  bf (*sWo)[BH] = reinterpret_cast<bf (*)[BH]>(sm.sW_raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;   // 0..1 (rows 0..15 or 16..31)
  const int wn = wid & 1;    // 0..1 (cols half 0 or 1)
  const int gid = lane >> 2; // 0..7
  const int tid4 = lane & 3; // 0..3
  const uint64_t tok_base = static_cast<uint64_t>(blockIdx.x) * BM;
  if (tok_base >= num_tokens) return;

  // Load 1D parameters into SMEM once.
  sm.sNormS[tid] = adaln_s_ln_s ? adaln_s_ln_s[tid] : 1.0f;
  sm.sBScale[tid] = b_scale ? b_scale[tid] : 0.0f;
  sm.sBOg[tid] = b_og ? b_og[tid] : 0.0f;
  sm.sPostG[tid] = (has_post_ln && post_ln_s) ? post_ln_s[tid] : 1.0f;
  sm.sPostB[tid] = (has_post_ln && post_ln_b) ? post_ln_b[tid] : 0.0f;
  __syncthreads();

  // Stage 0: Load & normalize a_in -> sA (LN_no_affine) and s_cond -> sS (LN_no_offset).
  const int row_in_pass = tid >> 4;  // 0..7
  const int lane_c = tid & 15;       // 0..15
  const int c_off = lane_c * 8;
  for (int pass = 0; pass < BM; pass += 8) {
    const int r = pass + row_in_pass;
    const uint64_t tok = tok_base + static_cast<uint64_t>(r);
    const bool valid = (tok < num_tokens);

    float av[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float sv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float a_sum = 0.0f, a_sq = 0.0f;
    float s_sum = 0.0f, s_sq = 0.0f;
    if (valid) {
      const uint4 au = reinterpret_cast<const uint4*>(a_in + tok * C)[lane_c];
      const uint4 su = reinterpret_cast<const uint4*>(s_cond + tok * C)[lane_c];
      av[0] = bg_bf16_lo(au.x); av[1] = bg_bf16_hi(au.x);
      av[2] = bg_bf16_lo(au.y); av[3] = bg_bf16_hi(au.y);
      av[4] = bg_bf16_lo(au.z); av[5] = bg_bf16_hi(au.z);
      av[6] = bg_bf16_lo(au.w); av[7] = bg_bf16_hi(au.w);
      sv[0] = bg_bf16_lo(su.x); sv[1] = bg_bf16_hi(su.x);
      sv[2] = bg_bf16_lo(su.y); sv[3] = bg_bf16_hi(su.y);
      sv[4] = bg_bf16_lo(su.z); sv[5] = bg_bf16_hi(su.z);
      sv[6] = bg_bf16_lo(su.w); sv[7] = bg_bf16_hi(su.w);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        a_sum += av[k];
        a_sq = fmaf(av[k], av[k], a_sq);
        s_sum += sv[k];
        s_sq = fmaf(sv[k], sv[k], s_sq);
      }
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      a_sum += __shfl_xor_sync(0xffffffffu, a_sum, o);
      a_sq += __shfl_xor_sync(0xffffffffu, a_sq, o);
      s_sum += __shfl_xor_sync(0xffffffffu, s_sum, o);
      s_sq += __shfl_xor_sync(0xffffffffu, s_sq, o);
    }
    const float a_mean = a_sum * kInvC;
    const float a_rstd = rsqrtf(fmaxf(a_sq * kInvC - a_mean * a_mean, 0.0f) + eps_a);
    const float s_mean = s_sum * kInvC;
    const float s_rstd = rsqrtf(fmaxf(s_sq * kInvC - s_mean * s_mean, 0.0f) + eps_s);

    uint4 a_out_u = make_uint4(0u, 0u, 0u, 0u);
    uint4 s_out_u = make_uint4(0u, 0u, 0u, 0u);
    if (valid) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        av[k] = (av[k] - a_mean) * a_rstd;
        sv[k] = ((sv[k] - s_mean) * s_rstd) * sm.sNormS[c_off + k];
      }
      a_out_u.x = bg_pack_bf16x2(av[0], av[1]);
      a_out_u.y = bg_pack_bf16x2(av[2], av[3]);
      a_out_u.z = bg_pack_bf16x2(av[4], av[5]);
      a_out_u.w = bg_pack_bf16x2(av[6], av[7]);
      s_out_u.x = bg_pack_bf16x2(sv[0], sv[1]);
      s_out_u.y = bg_pack_bf16x2(sv[2], sv[3]);
      s_out_u.z = bg_pack_bf16x2(sv[4], sv[5]);
      s_out_u.w = bg_pack_bf16x2(sv[6], sv[7]);
    }
    const int swz = bg_swz<C>(r, lane_c);
    *reinterpret_cast<uint4*>(&sm.sA[r][swz]) = a_out_u;
    *reinterpret_cast<uint4*>(&sm.sS[r][swz]) = s_out_u;
  }
  __syncthreads();

  const int r0 = wm * 16 + gid;
  const int r1 = r0 + 8;

  // Stage 1: In-SMEM AdaLN modulation: sA = sigmoid(sS @ w_scale^T + b_scale) * sA + (sS @ w_bias^T).
  for (int c0 = 0; c0 < C; c0 += 16) {
    for (int idx = tid; idx < 16 * kVecs; idx += 128) {
      const int wr = idx >> 4;
      const int c16 = idx & 15;
      const int swz = bg_swz<C>(wr, c16);
      const uint64_t g_off = static_cast<uint64_t>(c0 + wr) * C + c16 * 8;
      bg_cp16_nb(bg_smem_u32(&sW0[wr][swz]), w_scale + g_off);
      bg_cp16_nb(bg_smem_u32(&sW1[wr][swz]), w_bias + g_off);
    }
    bg_cp_commit();
    bg_cp_wait<0>();
    __syncthreads();

    float acc_sc[4] = {0.f, 0.f, 0.f, 0.f};
    float acc_bi[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
      const int sr = wm * 16 + (lane & 15);
      const int sc16 = kt * 2 + (lane >> 4);
      uint32_t s_f[4];
      bg_ldsm_x4(s_f, bg_smem_u32(&sm.sS[sr][bg_swz<C>(sr, sc16)]));

      const int wr = wn * 8 + (lane & 7);
      const int wc16 = kt * 2 + ((lane >> 3) & 1);
      uint32_t wsc_f[2], wbi_f[2];
      bg_ldsm_x2(wsc_f, bg_smem_u32(&sW0[wr][bg_swz<C>(wr, wc16)]));
      bg_ldsm_x2(wbi_f, bg_smem_u32(&sW1[wr][bg_swz<C>(wr, wc16)]));
      bg_mma_m16n8k16(acc_sc, s_f, wsc_f[0], wsc_f[1]);
      bg_mma_m16n8k16(acc_bi, s_f, wbi_f[0], wbi_f[1]);
    }

    const int col = c0 + wn * 8 + 2 * tid4;
    const int c16 = col >> 3;
    const int off0 = bg_swz<C>(r0, c16) + 2 * tid4;
    const int off1 = bg_swz<C>(r1, c16) + 2 * tid4;
    const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sm.sA[r0][off0]);
    const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sm.sA[r1][off1]);
    const float bs0 = sm.sBScale[col];
    const float bs1 = sm.sBScale[col + 1];

    const float y00 = fmaf(bg_sigmoid_f32(acc_sc[0] + bs0), bg_bf16_lo(ah0), acc_bi[0]);
    const float y01 = fmaf(bg_sigmoid_f32(acc_sc[1] + bs1), bg_bf16_hi(ah0), acc_bi[1]);
    const float y10 = fmaf(bg_sigmoid_f32(acc_sc[2] + bs0), bg_bf16_lo(ah1), acc_bi[2]);
    const float y11 = fmaf(bg_sigmoid_f32(acc_sc[3] + bs1), bg_bf16_hi(ah1), acc_bi[3]);

    *reinterpret_cast<uint32_t*>(&sm.sA[r0][off0]) = bg_pack_bf16x2(y00, y01);
    *reinterpret_cast<uint32_t*>(&sm.sA[r1][off1]) = bg_pack_bf16x2(y10, y11);
    __syncthreads();
  }

  // Stage 2: Double-gated MLP streaming H in BH=32 slices: b = (silu(g) * u) * v; acc_out += b @ w_ba^T.
  float acc_out[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc_out[nt][0] = acc_out[nt][1] = acc_out[nt][2] = acc_out[nt][3] = 0.0f;
  }

  for (uint32_t h0 = 0u; h0 < H; h0 += BH) {
#pragma unroll
    for (int h_sub = 0; h_sub < 2; ++h_sub) {
      const uint32_t h_off = h0 + static_cast<uint32_t>(h_sub * BH_SUB);

      // 2a: Load w_u (linear) and w_g (SiLU) simultaneously into sW0, sW1.
      for (int idx = tid; idx < BH_SUB * kVecs; idx += 128) {
        const int wr = idx >> 4;
        const int c16 = idx & 15;
        const int swz = bg_swz<C>(wr, c16);
        const uint64_t g_off = static_cast<uint64_t>(h_off + wr) * C + c16 * 8;
        bg_cp16_nb(bg_smem_u32(&sW0[wr][swz]), w_u + g_off);
        bg_cp16_nb(bg_smem_u32(&sW1[wr][swz]), w_g + g_off);
      }
      bg_cp_commit();
      bg_cp_wait<0>();
      __syncthreads();

      float acc_u[4] = {0.f, 0.f, 0.f, 0.f};
      float acc_g[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kt = 0; kt < kKTiles; ++kt) {
        const int ar = wm * 16 + (lane & 15);
        const int ac16 = kt * 2 + (lane >> 4);
        uint32_t a_f[4];
        bg_ldsm_x4(a_f, bg_smem_u32(&sm.sA[ar][bg_swz<C>(ar, ac16)]));

        const int wr = wn * 8 + (lane & 7);
        const int wc16 = kt * 2 + ((lane >> 3) & 1);
        uint32_t wu_f[2], wg_f[2];
        bg_ldsm_x2(wu_f, bg_smem_u32(&sW0[wr][bg_swz<C>(wr, wc16)]));
        bg_ldsm_x2(wg_f, bg_smem_u32(&sW1[wr][bg_swz<C>(wr, wc16)]));
        bg_mma_m16n8k16(acc_u, a_f, wu_f[0], wu_f[1]);
        bg_mma_m16n8k16(acc_g, a_f, wg_f[0], wg_f[1]);
      }
      __syncthreads();

      // 2b: Load w_v (= a_to_b) into sW0 and accumulate acc_v.
      for (int idx = tid; idx < BH_SUB * kVecs; idx += 128) {
        const int wr = idx >> 4;
        const int c16 = idx & 15;
        const int swz = bg_swz<C>(wr, c16);
        const uint64_t g_off = static_cast<uint64_t>(h_off + wr) * C + c16 * 8;
        bg_cp16_nb(bg_smem_u32(&sW0[wr][swz]), w_v + g_off);
      }
      bg_cp_commit();
      bg_cp_wait<0>();
      __syncthreads();

      float acc_v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kt = 0; kt < kKTiles; ++kt) {
        const int ar = wm * 16 + (lane & 15);
        const int ac16 = kt * 2 + (lane >> 4);
        uint32_t a_f[4];
        bg_ldsm_x4(a_f, bg_smem_u32(&sm.sA[ar][bg_swz<C>(ar, ac16)]));

        const int wr = wn * 8 + (lane & 7);
        const int wc16 = kt * 2 + ((lane >> 3) & 1);
        uint32_t wv_f[2];
        bg_ldsm_x2(wv_f, bg_smem_u32(&sW0[wr][bg_swz<C>(wr, wc16)]));
        bg_mma_m16n8k16(acc_v, a_f, wv_f[0], wv_f[1]);
      }

      // Exact lucidrains double-gated hidden: b = (silu(g) * u) * v.
      const int h_c16 = h_sub * 2 + wn;
      const float b0 = (bg_silu_exact_f32(acc_g[0]) * acc_u[0]) * acc_v[0];
      const float b1 = (bg_silu_exact_f32(acc_g[1]) * acc_u[1]) * acc_v[1];
      const float b2 = (bg_silu_exact_f32(acc_g[2]) * acc_u[2]) * acc_v[2];
      const float b3 = (bg_silu_exact_f32(acc_g[3]) * acc_u[3]) * acc_v[3];
      *reinterpret_cast<uint32_t*>(&sm.sH[r0][bg_swz<BH>(r0, h_c16) + 2 * tid4]) =
          bg_pack_bf16x2(b0, b1);
      *reinterpret_cast<uint32_t*>(&sm.sH[r1][bg_swz<BH>(r1, h_c16) + 2 * tid4]) =
          bg_pack_bf16x2(b2, b3);
      __syncthreads();
    }

    // 2c: Load w_ba[0:128, h0:h0+32] into sWo and accumulate acc_out[8][4].
    for (int idx = tid; idx < C * 4; idx += 128) {
      const int r = idx >> 2;
      const int c16 = idx & 3;
      bg_cp16_nb(bg_smem_u32(&sWo[r][bg_swz<BH>(r, c16)]),
                 w_ba + static_cast<uint64_t>(r) * H + h0 + c16 * 8);
    }
    bg_cp_commit();
    bg_cp_wait<0>();
    __syncthreads();

#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int hr = wm * 16 + (lane & 15);
      const int hc16 = kt * 2 + (lane >> 4);
      uint32_t h_f[4];
      bg_ldsm_x4(h_f, bg_smem_u32(&sm.sH[hr][bg_swz<BH>(hr, hc16)]));
#pragma unroll
      for (int nt16 = 0; nt16 < 4; ++nt16) {
        const int n_tile = wn * 64 + nt16 * 16;
        const int wr = n_tile + ((lane >> 4) * 8) + (lane & 7);
        const int wc16 = kt * 2 + ((lane >> 3) & 1);
        uint32_t wo_f[4];
        bg_ldsm_x4(wo_f, bg_smem_u32(&sWo[wr][bg_swz<BH>(wr, wc16)]));
        bg_mma_m16n8k16(acc_out[nt16 * 2 + 0], h_f, wo_f[0], wo_f[1]);
        bg_mma_m16n8k16(acc_out[nt16 * 2 + 1], h_f, wo_f[2], wo_f[3]);
      }
    }
    __syncthreads();
  }

  // Stage 3: Load RAW s_cond into sS (BEFORE any write to a_out so even a_out==s_cond is safe!).
  for (int pass = 0; pass < BM; pass += 8) {
    const int r = pass + row_in_pass;
    const uint64_t tok = tok_base + static_cast<uint64_t>(r);
    const uint4 su = (tok < num_tokens)
                         ? reinterpret_cast<const uint4*>(s_cond + tok * C)[lane_c]
                         : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sm.sS[r][bg_swz<C>(r, lane_c)]) = su;
  }
  __syncthreads();

  const uint64_t tok0 = tok_base + static_cast<uint64_t>(r0);
  const uint64_t tok1 = tok_base + static_cast<uint64_t>(r1);

  // Compute output_projection(s_raw) * acc_out + res_in in 4 x 16-col blocks per warp half.
#pragma unroll
  for (int og_blk = 0; og_blk < 4; ++og_blk) {
    for (int idx = tid; idx < 16 * kVecs; idx += 128) {
      const int wr = idx >> 4;
      const int c16 = idx & 15;
      const int swz = bg_swz<C>(wr, c16);
      bg_cp16_nb(bg_smem_u32(&sW0[wr][swz]),
                 w_og + static_cast<uint64_t>(og_blk * 16 + wr) * C + c16 * 8);
      bg_cp16_nb(bg_smem_u32(&sW1[wr][swz]),
                 w_og + static_cast<uint64_t>(64 + og_blk * 16 + wr) * C + c16 * 8);
    }
    bg_cp_commit();
    bg_cp_wait<0>();
    __syncthreads();

    const bf (*sW_mine)[C] = (wn == 0) ? sW0 : sW1;
    float acc_og[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
      const int sr = wm * 16 + (lane & 15);
      const int sc16 = kt * 2 + (lane >> 4);
      uint32_t s_f[4];
      bg_ldsm_x4(s_f, bg_smem_u32(&sm.sS[sr][bg_swz<C>(sr, sc16)]));

      const int wr = ((lane >> 4) * 8) + (lane & 7);
      const int wc16 = kt * 2 + ((lane >> 3) & 1);
      uint32_t wog_f[4];
      bg_ldsm_x4(wog_f, bg_smem_u32(&sW_mine[wr][bg_swz<C>(wr, wc16)]));
      bg_mma_m16n8k16(acc_og[0], s_f, wog_f[0], wog_f[1]);
      bg_mma_m16n8k16(acc_og[1], s_f, wog_f[2], wog_f[3]);
    }

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int nt = og_blk * 2 + sub;
      const int col = wn * 64 + nt * 8 + 2 * tid4;
      const float g00 = bg_sigmoid_f32(acc_og[sub][0] + sm.sBOg[col]);
      const float g01 = bg_sigmoid_f32(acc_og[sub][1] + sm.sBOg[col + 1]);
      const float g10 = bg_sigmoid_f32(acc_og[sub][2] + sm.sBOg[col]);
      const float g11 = bg_sigmoid_f32(acc_og[sub][3] + sm.sBOg[col + 1]);

      float y00 = g00 * acc_out[nt][0];
      float y01 = g01 * acc_out[nt][1];
      float y10 = g10 * acc_out[nt][2];
      float y11 = g11 * acc_out[nt][3];

      if (res_in) {
        if (tok0 < num_tokens) {
          const uint32_t rv = *reinterpret_cast<const uint32_t*>(res_in + tok0 * C + col);
          y00 += bg_bf16_lo(rv);
          y01 += bg_bf16_hi(rv);
        }
        if (tok1 < num_tokens) {
          const uint32_t rv = *reinterpret_cast<const uint32_t*>(res_in + tok1 * C + col);
          y10 += bg_bf16_lo(rv);
          y11 += bg_bf16_hi(rv);
        }
      }

      if (!has_post_ln) {
        if (tok0 < num_tokens) {
          *reinterpret_cast<uint32_t*>(a_out + tok0 * C + col) = bg_pack_bf16x2(y00, y01);
        }
        if (tok1 < num_tokens) {
          *reinterpret_cast<uint32_t*>(a_out + tok1 * C + col) = bg_pack_bf16x2(y10, y11);
        }
      } else {
        const int c16 = col >> 3;
        *reinterpret_cast<uint32_t*>(&sm.sA[r0][bg_swz<C>(r0, c16) + 2 * tid4]) =
            bg_pack_bf16x2(y00, y01);
        *reinterpret_cast<uint32_t*>(&sm.sA[r1][bg_swz<C>(r1, c16) + 2 * tid4]) =
            bg_pack_bf16x2(y10, y11);
      }
    }
    __syncthreads();
  }

  // Optional Stage 4: Fused DiffusionTransformerLayer.post_lnorm in SMEM -> coalesced uint4 store.
  if (has_post_ln) {
    for (int pass = 0; pass < BM; pass += 8) {
      const int r = pass + row_in_pass;
      const uint64_t tok = tok_base + static_cast<uint64_t>(r);
      const bool valid = (tok < num_tokens);
      const int swz = bg_swz<C>(r, lane_c);

      float yv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float sum = 0.0f, sum_sq = 0.0f;
      if (valid) {
        const uint4 yu = *reinterpret_cast<const uint4*>(&sm.sA[r][swz]);
        yv[0] = bg_bf16_lo(yu.x); yv[1] = bg_bf16_hi(yu.x);
        yv[2] = bg_bf16_lo(yu.y); yv[3] = bg_bf16_hi(yu.y);
        yv[4] = bg_bf16_lo(yu.z); yv[5] = bg_bf16_hi(yu.z);
        yv[6] = bg_bf16_lo(yu.w); yv[7] = bg_bf16_hi(yu.w);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sum += yv[k];
          sum_sq = fmaf(yv[k], yv[k], sum_sq);
        }
      }
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
      }
      if (valid) {
        const float mean = sum * kInvC;
        const float rstd = rsqrtf(fmaxf(sum_sq * kInvC - mean * mean, 0.0f) + eps_post);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          yv[k] = fmaf((yv[k] - mean) * rstd, sm.sPostG[c_off + k], sm.sPostB[c_off + k]);
        }
        uint4 out_u;
        out_u.x = bg_pack_bf16x2(yv[0], yv[1]);
        out_u.y = bg_pack_bf16x2(yv[2], yv[3]);
        out_u.z = bg_pack_bf16x2(yv[4], yv[5]);
        out_u.w = bg_pack_bf16x2(yv[6], yv[7]);
        reinterpret_cast<uint4*>(a_out + tok * C)[lane_c] = out_u;
      }
    }
  }
}

// ============================================================================

__device__ __forceinline__ uint4 bg_load_bf16x8_u(const bf* g_src) {
  uint4 v;
  __builtin_memcpy(&v, g_src, sizeof(v));
  return v;
}
__device__ __forceinline__ uint32_t bg_load_bf16x2_u(const bf* g_src) {
  uint32_t v;
  __builtin_memcpy(&v, g_src, sizeof(v));
  return v;
}
__device__ __forceinline__ void bg_store_bf16x8_u(bf* g_dst, uint4 v) {
  __builtin_memcpy(g_dst, &v, sizeof(v));
}
__device__ __forceinline__ void bg_store_bf16x2_u(bf* g_dst, uint32_t v) {
  __builtin_memcpy(g_dst, &v, sizeof(v));
}
__device__ __forceinline__ void bg_load_w16_u(bf* s_dst, const bf* g_src) {
  uint4 v;
  __builtin_memcpy(&v, g_src, sizeof(v));
  *reinterpret_cast<uint4*>(s_dst) = v;
}

__global__ void __launch_bounds__(128, 2) bg_cond_trans_tc_c128_unaligned_kernel(
    const bf* a_in,
    const bf* s_cond,
    const bf* res_in,
    bf* a_out,
    const float* __restrict__ adaln_s_ln_s,
    const bf* __restrict__ w_scale,
    const float* __restrict__ b_scale,
    const bf* __restrict__ w_bias,
    const bf* __restrict__ w_u,   // swish_gate first half  [H, 128] (LINEAR)
    const bf* __restrict__ w_g,   // swish_gate second half [H, 128] (SiLU)
    const bf* __restrict__ w_v,   // a_to_b                 [H, 128] (LINEAR)
    const bf* __restrict__ w_ba,  // b_to_a                 [128, H]
    const bf* __restrict__ w_og,  // output_projection      [128, 128]
    const float* __restrict__ b_og,
    const float* __restrict__ post_ln_s,
    const float* __restrict__ post_ln_b,
    uint64_t num_tokens,
    uint32_t H,
    uint8_t has_post_ln,
    float eps_a,
    float eps_s,
    float eps_post) {
  constexpr int C = 128;
  constexpr int BM = 32;
  constexpr int BH = 32;
  constexpr int BH_SUB = 16;
  constexpr int kVecs = 16;  // 128 / 8
  constexpr int kKTiles = 8; // 128 / 16
  constexpr float kInvC = 1.0f / 128.0f;

  __shared__ BgCondTransC128Smem sm;
  bf (*sW0)[C] = reinterpret_cast<bf (*)[C]>(sm.sW_raw);
  bf (*sW1)[C] = reinterpret_cast<bf (*)[C]>(sm.sW_raw + sizeof(bf) * BH_SUB * C);
  bf (*sWo)[BH] = reinterpret_cast<bf (*)[BH]>(sm.sW_raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;   // 0..1 (rows 0..15 or 16..31)
  const int wn = wid & 1;    // 0..1 (cols half 0 or 1)
  const int gid = lane >> 2; // 0..7
  const int tid4 = lane & 3; // 0..3
  const uint64_t tok_base = static_cast<uint64_t>(blockIdx.x) * BM;
  if (tok_base >= num_tokens) return;

  // Load 1D parameters into SMEM once.
  sm.sNormS[tid] = adaln_s_ln_s ? adaln_s_ln_s[tid] : 1.0f;
  sm.sBScale[tid] = b_scale ? b_scale[tid] : 0.0f;
  sm.sBOg[tid] = b_og ? b_og[tid] : 0.0f;
  sm.sPostG[tid] = (has_post_ln && post_ln_s) ? post_ln_s[tid] : 1.0f;
  sm.sPostB[tid] = (has_post_ln && post_ln_b) ? post_ln_b[tid] : 0.0f;
  __syncthreads();

  // Stage 0: Load & normalize a_in -> sA (LN_no_affine) and s_cond -> sS (LN_no_offset).
  const int row_in_pass = tid >> 4;  // 0..7
  const int lane_c = tid & 15;       // 0..15
  const int c_off = lane_c * 8;
  for (int pass = 0; pass < BM; pass += 8) {
    const int r = pass + row_in_pass;
    const uint64_t tok = tok_base + static_cast<uint64_t>(r);
    const bool valid = (tok < num_tokens);

    float av[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float sv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float a_sum = 0.0f, a_sq = 0.0f;
    float s_sum = 0.0f, s_sq = 0.0f;
    if (valid) {
      const uint4 au = bg_load_bf16x8_u(a_in + tok * C + c_off);
      const uint4 su = bg_load_bf16x8_u(s_cond + tok * C + c_off);
      av[0] = bg_bf16_lo(au.x); av[1] = bg_bf16_hi(au.x);
      av[2] = bg_bf16_lo(au.y); av[3] = bg_bf16_hi(au.y);
      av[4] = bg_bf16_lo(au.z); av[5] = bg_bf16_hi(au.z);
      av[6] = bg_bf16_lo(au.w); av[7] = bg_bf16_hi(au.w);
      sv[0] = bg_bf16_lo(su.x); sv[1] = bg_bf16_hi(su.x);
      sv[2] = bg_bf16_lo(su.y); sv[3] = bg_bf16_hi(su.y);
      sv[4] = bg_bf16_lo(su.z); sv[5] = bg_bf16_hi(su.z);
      sv[6] = bg_bf16_lo(su.w); sv[7] = bg_bf16_hi(su.w);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        a_sum += av[k];
        a_sq = fmaf(av[k], av[k], a_sq);
        s_sum += sv[k];
        s_sq = fmaf(sv[k], sv[k], s_sq);
      }
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      a_sum += __shfl_xor_sync(0xffffffffu, a_sum, o);
      a_sq += __shfl_xor_sync(0xffffffffu, a_sq, o);
      s_sum += __shfl_xor_sync(0xffffffffu, s_sum, o);
      s_sq += __shfl_xor_sync(0xffffffffu, s_sq, o);
    }
    const float a_mean = a_sum * kInvC;
    const float a_rstd = rsqrtf(fmaxf(a_sq * kInvC - a_mean * a_mean, 0.0f) + eps_a);
    const float s_mean = s_sum * kInvC;
    const float s_rstd = rsqrtf(fmaxf(s_sq * kInvC - s_mean * s_mean, 0.0f) + eps_s);

    uint4 a_out_u = make_uint4(0u, 0u, 0u, 0u);
    uint4 s_out_u = make_uint4(0u, 0u, 0u, 0u);
    if (valid) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        av[k] = (av[k] - a_mean) * a_rstd;
        sv[k] = ((sv[k] - s_mean) * s_rstd) * sm.sNormS[c_off + k];
      }
      a_out_u.x = bg_pack_bf16x2(av[0], av[1]);
      a_out_u.y = bg_pack_bf16x2(av[2], av[3]);
      a_out_u.z = bg_pack_bf16x2(av[4], av[5]);
      a_out_u.w = bg_pack_bf16x2(av[6], av[7]);
      s_out_u.x = bg_pack_bf16x2(sv[0], sv[1]);
      s_out_u.y = bg_pack_bf16x2(sv[2], sv[3]);
      s_out_u.z = bg_pack_bf16x2(sv[4], sv[5]);
      s_out_u.w = bg_pack_bf16x2(sv[6], sv[7]);
    }
    const int swz = bg_swz<C>(r, lane_c);
    *reinterpret_cast<uint4*>(&sm.sA[r][swz]) = a_out_u;
    *reinterpret_cast<uint4*>(&sm.sS[r][swz]) = s_out_u;
  }
  __syncthreads();

  const int r0 = wm * 16 + gid;
  const int r1 = r0 + 8;

  // Stage 1: In-SMEM AdaLN modulation: sA = sigmoid(sS @ w_scale^T + b_scale) * sA + (sS @ w_bias^T).
  for (int c0 = 0; c0 < C; c0 += 16) {
    for (int idx = tid; idx < 16 * kVecs; idx += 128) {
      const int wr = idx >> 4;
      const int c16 = idx & 15;
      const int swz = bg_swz<C>(wr, c16);
      const uint64_t g_off = static_cast<uint64_t>(c0 + wr) * C + c16 * 8;
      bg_load_w16_u(&sW0[wr][swz], w_scale + g_off);
      bg_load_w16_u(&sW1[wr][swz], w_bias + g_off);
    }
            __syncthreads();

    float acc_sc[4] = {0.f, 0.f, 0.f, 0.f};
    float acc_bi[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
      const int sr = wm * 16 + (lane & 15);
      const int sc16 = kt * 2 + (lane >> 4);
      uint32_t s_f[4];
      bg_ldsm_x4(s_f, bg_smem_u32(&sm.sS[sr][bg_swz<C>(sr, sc16)]));

      const int wr = wn * 8 + (lane & 7);
      const int wc16 = kt * 2 + ((lane >> 3) & 1);
      uint32_t wsc_f[2], wbi_f[2];
      bg_ldsm_x2(wsc_f, bg_smem_u32(&sW0[wr][bg_swz<C>(wr, wc16)]));
      bg_ldsm_x2(wbi_f, bg_smem_u32(&sW1[wr][bg_swz<C>(wr, wc16)]));
      bg_mma_m16n8k16(acc_sc, s_f, wsc_f[0], wsc_f[1]);
      bg_mma_m16n8k16(acc_bi, s_f, wbi_f[0], wbi_f[1]);
    }

    const int col = c0 + wn * 8 + 2 * tid4;
    const int c16 = col >> 3;
    const int off0 = bg_swz<C>(r0, c16) + 2 * tid4;
    const int off1 = bg_swz<C>(r1, c16) + 2 * tid4;
    const uint32_t ah0 = *reinterpret_cast<const uint32_t*>(&sm.sA[r0][off0]);
    const uint32_t ah1 = *reinterpret_cast<const uint32_t*>(&sm.sA[r1][off1]);
    const float bs0 = sm.sBScale[col];
    const float bs1 = sm.sBScale[col + 1];

    const float y00 = fmaf(bg_sigmoid_f32(acc_sc[0] + bs0), bg_bf16_lo(ah0), acc_bi[0]);
    const float y01 = fmaf(bg_sigmoid_f32(acc_sc[1] + bs1), bg_bf16_hi(ah0), acc_bi[1]);
    const float y10 = fmaf(bg_sigmoid_f32(acc_sc[2] + bs0), bg_bf16_lo(ah1), acc_bi[2]);
    const float y11 = fmaf(bg_sigmoid_f32(acc_sc[3] + bs1), bg_bf16_hi(ah1), acc_bi[3]);

    *reinterpret_cast<uint32_t*>(&sm.sA[r0][off0]) = bg_pack_bf16x2(y00, y01);
    *reinterpret_cast<uint32_t*>(&sm.sA[r1][off1]) = bg_pack_bf16x2(y10, y11);
    __syncthreads();
  }

  // Stage 2: Double-gated MLP streaming H in BH=32 slices: b = (silu(g) * u) * v; acc_out += b @ w_ba^T.
  float acc_out[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc_out[nt][0] = acc_out[nt][1] = acc_out[nt][2] = acc_out[nt][3] = 0.0f;
  }

  for (uint32_t h0 = 0u; h0 < H; h0 += BH) {
#pragma unroll
    for (int h_sub = 0; h_sub < 2; ++h_sub) {
      const uint32_t h_off = h0 + static_cast<uint32_t>(h_sub * BH_SUB);

      // 2a: Load w_u (linear) and w_g (SiLU) simultaneously into sW0, sW1.
      for (int idx = tid; idx < BH_SUB * kVecs; idx += 128) {
        const int wr = idx >> 4;
        const int c16 = idx & 15;
        const int swz = bg_swz<C>(wr, c16);
        const uint64_t g_off = static_cast<uint64_t>(h_off + wr) * C + c16 * 8;
        bg_load_w16_u(&sW0[wr][swz], w_u + g_off);
        bg_load_w16_u(&sW1[wr][swz], w_g + g_off);
      }
                  __syncthreads();

      float acc_u[4] = {0.f, 0.f, 0.f, 0.f};
      float acc_g[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kt = 0; kt < kKTiles; ++kt) {
        const int ar = wm * 16 + (lane & 15);
        const int ac16 = kt * 2 + (lane >> 4);
        uint32_t a_f[4];
        bg_ldsm_x4(a_f, bg_smem_u32(&sm.sA[ar][bg_swz<C>(ar, ac16)]));

        const int wr = wn * 8 + (lane & 7);
        const int wc16 = kt * 2 + ((lane >> 3) & 1);
        uint32_t wu_f[2], wg_f[2];
        bg_ldsm_x2(wu_f, bg_smem_u32(&sW0[wr][bg_swz<C>(wr, wc16)]));
        bg_ldsm_x2(wg_f, bg_smem_u32(&sW1[wr][bg_swz<C>(wr, wc16)]));
        bg_mma_m16n8k16(acc_u, a_f, wu_f[0], wu_f[1]);
        bg_mma_m16n8k16(acc_g, a_f, wg_f[0], wg_f[1]);
      }
      __syncthreads();

      // 2b: Load w_v (= a_to_b) into sW0 and accumulate acc_v.
      for (int idx = tid; idx < BH_SUB * kVecs; idx += 128) {
        const int wr = idx >> 4;
        const int c16 = idx & 15;
        const int swz = bg_swz<C>(wr, c16);
        const uint64_t g_off = static_cast<uint64_t>(h_off + wr) * C + c16 * 8;
        bg_load_w16_u(&sW0[wr][swz], w_v + g_off);
      }
                  __syncthreads();

      float acc_v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kt = 0; kt < kKTiles; ++kt) {
        const int ar = wm * 16 + (lane & 15);
        const int ac16 = kt * 2 + (lane >> 4);
        uint32_t a_f[4];
        bg_ldsm_x4(a_f, bg_smem_u32(&sm.sA[ar][bg_swz<C>(ar, ac16)]));

        const int wr = wn * 8 + (lane & 7);
        const int wc16 = kt * 2 + ((lane >> 3) & 1);
        uint32_t wv_f[2];
        bg_ldsm_x2(wv_f, bg_smem_u32(&sW0[wr][bg_swz<C>(wr, wc16)]));
        bg_mma_m16n8k16(acc_v, a_f, wv_f[0], wv_f[1]);
      }

      // Exact lucidrains double-gated hidden: b = (silu(g) * u) * v.
      const int h_c16 = h_sub * 2 + wn;
      const float b0 = (bg_silu_exact_f32(acc_g[0]) * acc_u[0]) * acc_v[0];
      const float b1 = (bg_silu_exact_f32(acc_g[1]) * acc_u[1]) * acc_v[1];
      const float b2 = (bg_silu_exact_f32(acc_g[2]) * acc_u[2]) * acc_v[2];
      const float b3 = (bg_silu_exact_f32(acc_g[3]) * acc_u[3]) * acc_v[3];
      *reinterpret_cast<uint32_t*>(&sm.sH[r0][bg_swz<BH>(r0, h_c16) + 2 * tid4]) =
          bg_pack_bf16x2(b0, b1);
      *reinterpret_cast<uint32_t*>(&sm.sH[r1][bg_swz<BH>(r1, h_c16) + 2 * tid4]) =
          bg_pack_bf16x2(b2, b3);
      __syncthreads();
    }

    // 2c: Load w_ba[0:128, h0:h0+32] into sWo and accumulate acc_out[8][4].
    for (int idx = tid; idx < C * 4; idx += 128) {
      const int r = idx >> 2;
      const int c16 = idx & 3;
      bg_load_w16_u(&sWo[r][bg_swz<BH>(r, c16)], w_ba + static_cast<uint64_t>(r) * H + h0 + c16 * 8);
    }
            __syncthreads();

#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int hr = wm * 16 + (lane & 15);
      const int hc16 = kt * 2 + (lane >> 4);
      uint32_t h_f[4];
      bg_ldsm_x4(h_f, bg_smem_u32(&sm.sH[hr][bg_swz<BH>(hr, hc16)]));
#pragma unroll
      for (int nt16 = 0; nt16 < 4; ++nt16) {
        const int n_tile = wn * 64 + nt16 * 16;
        const int wr = n_tile + ((lane >> 4) * 8) + (lane & 7);
        const int wc16 = kt * 2 + ((lane >> 3) & 1);
        uint32_t wo_f[4];
        bg_ldsm_x4(wo_f, bg_smem_u32(&sWo[wr][bg_swz<BH>(wr, wc16)]));
        bg_mma_m16n8k16(acc_out[nt16 * 2 + 0], h_f, wo_f[0], wo_f[1]);
        bg_mma_m16n8k16(acc_out[nt16 * 2 + 1], h_f, wo_f[2], wo_f[3]);
      }
    }
    __syncthreads();
  }

  // Stage 3: Load RAW s_cond into sS (BEFORE any write to a_out so even a_out==s_cond is safe!).
  for (int pass = 0; pass < BM; pass += 8) {
    const int r = pass + row_in_pass;
    const uint64_t tok = tok_base + static_cast<uint64_t>(r);
    const uint4 su = (tok < num_tokens)
                         ? bg_load_bf16x8_u(s_cond + tok * C + c_off)
                         : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sm.sS[r][bg_swz<C>(r, lane_c)]) = su;
  }
  __syncthreads();

  const uint64_t tok0 = tok_base + static_cast<uint64_t>(r0);
  const uint64_t tok1 = tok_base + static_cast<uint64_t>(r1);

  // Compute output_projection(s_raw) * acc_out + res_in in 4 x 16-col blocks per warp half.
#pragma unroll
  for (int og_blk = 0; og_blk < 4; ++og_blk) {
    for (int idx = tid; idx < 16 * kVecs; idx += 128) {
      const int wr = idx >> 4;
      const int c16 = idx & 15;
      const int swz = bg_swz<C>(wr, c16);
      bg_load_w16_u(&sW0[wr][swz], w_og + static_cast<uint64_t>(og_blk * 16 + wr) * C + c16 * 8);
      bg_load_w16_u(&sW1[wr][swz], w_og + static_cast<uint64_t>(64 + og_blk * 16 + wr) * C + c16 * 8);
    }
            __syncthreads();

    const bf (*sW_mine)[C] = (wn == 0) ? sW0 : sW1;
    float acc_og[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
      const int sr = wm * 16 + (lane & 15);
      const int sc16 = kt * 2 + (lane >> 4);
      uint32_t s_f[4];
      bg_ldsm_x4(s_f, bg_smem_u32(&sm.sS[sr][bg_swz<C>(sr, sc16)]));

      const int wr = ((lane >> 4) * 8) + (lane & 7);
      const int wc16 = kt * 2 + ((lane >> 3) & 1);
      uint32_t wog_f[4];
      bg_ldsm_x4(wog_f, bg_smem_u32(&sW_mine[wr][bg_swz<C>(wr, wc16)]));
      bg_mma_m16n8k16(acc_og[0], s_f, wog_f[0], wog_f[1]);
      bg_mma_m16n8k16(acc_og[1], s_f, wog_f[2], wog_f[3]);
    }

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int nt = og_blk * 2 + sub;
      const int col = wn * 64 + nt * 8 + 2 * tid4;
      const float g00 = bg_sigmoid_f32(acc_og[sub][0] + sm.sBOg[col]);
      const float g01 = bg_sigmoid_f32(acc_og[sub][1] + sm.sBOg[col + 1]);
      const float g10 = bg_sigmoid_f32(acc_og[sub][2] + sm.sBOg[col]);
      const float g11 = bg_sigmoid_f32(acc_og[sub][3] + sm.sBOg[col + 1]);

      float y00 = g00 * acc_out[nt][0];
      float y01 = g01 * acc_out[nt][1];
      float y10 = g10 * acc_out[nt][2];
      float y11 = g11 * acc_out[nt][3];

      if (res_in) {
        if (tok0 < num_tokens) {
          const uint32_t rv = bg_load_bf16x2_u(res_in + tok0 * C + col);
          y00 += bg_bf16_lo(rv);
          y01 += bg_bf16_hi(rv);
        }
        if (tok1 < num_tokens) {
          const uint32_t rv = bg_load_bf16x2_u(res_in + tok1 * C + col);
          y10 += bg_bf16_lo(rv);
          y11 += bg_bf16_hi(rv);
        }
      }

      if (!has_post_ln) {
        if (tok0 < num_tokens) {
          bg_store_bf16x2_u(a_out + tok0 * C + col, bg_pack_bf16x2(y00, y01));
        }
        if (tok1 < num_tokens) {
          bg_store_bf16x2_u(a_out + tok1 * C + col, bg_pack_bf16x2(y10, y11));
        }
      } else {
        const int c16 = col >> 3;
        *reinterpret_cast<uint32_t*>(&sm.sA[r0][bg_swz<C>(r0, c16) + 2 * tid4]) =
            bg_pack_bf16x2(y00, y01);
        *reinterpret_cast<uint32_t*>(&sm.sA[r1][bg_swz<C>(r1, c16) + 2 * tid4]) =
            bg_pack_bf16x2(y10, y11);
      }
    }
    __syncthreads();
  }

  // Optional Stage 4: Fused DiffusionTransformerLayer.post_lnorm in SMEM -> coalesced uint4 store.
  if (has_post_ln) {
    for (int pass = 0; pass < BM; pass += 8) {
      const int r = pass + row_in_pass;
      const uint64_t tok = tok_base + static_cast<uint64_t>(r);
      const bool valid = (tok < num_tokens);
      const int swz = bg_swz<C>(r, lane_c);

      float yv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float sum = 0.0f, sum_sq = 0.0f;
      if (valid) {
        const uint4 yu = *reinterpret_cast<const uint4*>(&sm.sA[r][swz]);
        yv[0] = bg_bf16_lo(yu.x); yv[1] = bg_bf16_hi(yu.x);
        yv[2] = bg_bf16_lo(yu.y); yv[3] = bg_bf16_hi(yu.y);
        yv[4] = bg_bf16_lo(yu.z); yv[5] = bg_bf16_hi(yu.z);
        yv[6] = bg_bf16_lo(yu.w); yv[7] = bg_bf16_hi(yu.w);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sum += yv[k];
          sum_sq = fmaf(yv[k], yv[k], sum_sq);
        }
      }
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
      }
      if (valid) {
        const float mean = sum * kInvC;
        const float rstd = rsqrtf(fmaxf(sum_sq * kInvC - mean * mean, 0.0f) + eps_post);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          yv[k] = fmaf((yv[k] - mean) * rstd, sm.sPostG[c_off + k], sm.sPostB[c_off + k]);
        }
        uint4 out_u;
        out_u.x = bg_pack_bf16x2(yv[0], yv[1]);
        out_u.y = bg_pack_bf16x2(yv[2], yv[3]);
        out_u.z = bg_pack_bf16x2(yv[4], yv[5]);
        out_u.w = bg_pack_bf16x2(yv[6], yv[7]);
        bg_store_bf16x8_u(a_out + tok * C + c_off, out_u);
      }
    }
  }
}

// ============================================================================
// General ConditionedTransitionBlock kernels (C_a in {384, 768}, C_cond arbitrary)
// ============================================================================

template <typename T>
__device__ __forceinline__ T bg_ldg(const T* p) {
#if defined(__CUDA_ARCH__) && defined(CUDART_VERSION)
  return __ldg(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ void bg_cp16_z(uint32_t dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t sz = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(sz) : "memory");
#else
  (void)dst;
  (void)src;
  (void)pred;
#endif
}

// Single-read vectorized uint4 dual-norm for C_a, C_cond <= 1024 and % 8 == 0.
// Rows [0, T) -> a_hat = LN_no_affine(a_in, eps_a); rows [T, 2*T) -> s_hat = LN_no_offset(s_cond, s_ln_s, eps_s).
__global__ void __launch_bounds__(128) bg_adaln_dual_norm_vec_kernel(
    const bf* __restrict__ a_in,
    const bf* __restrict__ s_cond,
    bf* __restrict__ a_hat,
    bf* __restrict__ s_hat,
    const float* __restrict__ s_ln_s,
    uint64_t num_tokens,
    uint32_t C_a,
    uint32_t C_cond,
    float eps_a,
    float eps_s) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (row >= 2ULL * num_tokens) return;

  const bool is_s = (row >= num_tokens);
  const uint64_t tok = is_s ? (row - num_tokens) : row;
  const uint32_t C = is_s ? C_cond : C_a;
  const uint32_t c_vecs = C >> 3;  // <= 128 -> <= 4 iters per warp.
  const uint4* src4 = reinterpret_cast<const uint4*>((is_s ? s_cond : a_in) + tok * C);
  uint4* dst4 = reinterpret_cast<uint4*>((is_s ? s_hat : a_hat) + tok * C);
  const float eps = is_s ? eps_s : eps_a;
  const float* gamma = is_s ? s_ln_s : nullptr;

  uint4 cache[4];
  float sum = 0.0f;
  float sum_sq = 0.0f;
#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t vi = lane + it * 32u;
    if (vi < c_vecs) {
      const uint4 v = src4[vi];
      cache[it] = v;
      const float f0 = bg_bf16_lo(v.x), f1 = bg_bf16_hi(v.x);
      const float f2 = bg_bf16_lo(v.y), f3 = bg_bf16_hi(v.y);
      const float f4 = bg_bf16_lo(v.z), f5 = bg_bf16_hi(v.z);
      const float f6 = bg_bf16_lo(v.w), f7 = bg_bf16_hi(v.w);
      sum += (f0 + f1) + (f2 + f3) + (f4 + f5) + (f6 + f7);
      sum_sq = fmaf(f0, f0, sum_sq); sum_sq = fmaf(f1, f1, sum_sq);
      sum_sq = fmaf(f2, f2, sum_sq); sum_sq = fmaf(f3, f3, sum_sq);
      sum_sq = fmaf(f4, f4, sum_sq); sum_sq = fmaf(f5, f5, sum_sq);
      sum_sq = fmaf(f6, f6, sum_sq); sum_sq = fmaf(f7, f7, sum_sq);
    } else {
      cache[it] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  sum = bg_warp_sum(sum);
  sum_sq = bg_warp_sum(sum_sq);
  const float inv_c = 1.0f / static_cast<float>(C);
  const float mean = sum * inv_c;
  const float rstd = rsqrtf(fmaxf(sum_sq * inv_c - mean * mean, 0.0f) + eps);

#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t vi = lane + it * 32u;
    if (vi < c_vecs) {
      const uint4 v = cache[it];
      const uint32_t c0 = vi << 3;
      const float f[8] = {bg_bf16_lo(v.x), bg_bf16_hi(v.x), bg_bf16_lo(v.y), bg_bf16_hi(v.y),
                          bg_bf16_lo(v.z), bg_bf16_hi(v.z), bg_bf16_lo(v.w), bg_bf16_hi(v.w)};
      float o[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float y = (f[k] - mean) * rstd;
        if (gamma) y *= bg_ldg(gamma + c0 + k);
        o[k] = y;
      }
      uint4 out_u;
      out_u.x = bg_pack_bf16x2(o[0], o[1]);
      out_u.y = bg_pack_bf16x2(o[2], o[3]);
      out_u.z = bg_pack_bf16x2(o[4], o[5]);
      out_u.w = bg_pack_bf16x2(o[6], o[7]);
      dst4[vi] = out_u;
    }
  }
}

// Vectorized uint4 AdaLN modulation (8 BF16/thread; supports interleaved [T, 2*C_a] & split).
__global__ void __launch_bounds__(256) bg_adaln_modulate_vec_kernel(
    bf* a_hat_inplace,
    const bf* __restrict__ scale_ptr,
    const bf* __restrict__ bias_ptr,
    const float* __restrict__ b_scale,
    uint64_t num_tokens,
    uint32_t C_a,
    uint64_t sb_stride) {
  const uint64_t c_vecs = C_a >> 3;
  const uint64_t sb_vecs = sb_stride >> 3;
  const uint64_t total_vecs = num_tokens * c_vecs;
  uint4* a4 = reinterpret_cast<uint4*>(a_hat_inplace);
  const uint4* s4 = reinterpret_cast<const uint4*>(scale_ptr);
  const uint4* b4 = reinterpret_cast<const uint4*>(bias_ptr);

  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total_vecs; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / c_vecs;
    const uint64_t cv = idx - t * c_vecs;
    const uint32_t c0 = static_cast<uint32_t>(cv << 3);
    const uint64_t sb_off = t * sb_vecs + cv;
    const uint4 av = a4[idx];
    const uint4 sv = bg_ldg(s4 + sb_off);
    const uint4 bv = bg_ldg(b4 + sb_off);
    const float a[8] = {bg_bf16_lo(av.x), bg_bf16_hi(av.x), bg_bf16_lo(av.y), bg_bf16_hi(av.y),
                        bg_bf16_lo(av.z), bg_bf16_hi(av.z), bg_bf16_lo(av.w), bg_bf16_hi(av.w)};
    const float s[8] = {bg_bf16_lo(sv.x), bg_bf16_hi(sv.x), bg_bf16_lo(sv.y), bg_bf16_hi(sv.y),
                        bg_bf16_lo(sv.z), bg_bf16_hi(sv.z), bg_bf16_lo(sv.w), bg_bf16_hi(sv.w)};
    const float b[8] = {bg_bf16_lo(bv.x), bg_bf16_hi(bv.x), bg_bf16_lo(bv.y), bg_bf16_hi(bv.y),
                        bg_bf16_lo(bv.z), bg_bf16_hi(bv.z), bg_bf16_lo(bv.w), bg_bf16_hi(bv.w)};
    float m[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float g = bg_sigmoid_f32(s[k] + (b_scale ? bg_ldg(b_scale + c0 + k) : 0.0f));
      m[k] = fmaf(g, a[k], b[k]);
    }
    uint4 out_u;
    out_u.x = bg_pack_bf16x2(m[0], m[1]);
    out_u.y = bg_pack_bf16x2(m[2], m[3]);
    out_u.z = bg_pack_bf16x2(m[4], m[5]);
    out_u.w = bg_pack_bf16x2(m[6], m[7]);
    a4[idx] = out_u;
  }
}

// Vectorized uint4 alias-safe gated residual (no post_ln, nullable res_in).
__global__ void __launch_bounds__(256) bg_gated_res_no_post_ln_vec_kernel(
    const bf* res_in,
    const bf* __restrict__ y_lin,
    const bf* __restrict__ og_logits,
    const float* __restrict__ og_b,
    bf* a_out,
    uint64_t num_tokens,
    uint32_t C_a) {
  const uint64_t c_vecs = C_a >> 3;
  const uint64_t total_vecs = num_tokens * c_vecs;
  const uint4* r4 = res_in ? reinterpret_cast<const uint4*>(res_in) : nullptr;
  const uint4* y4 = reinterpret_cast<const uint4*>(y_lin);
  const uint4* o4 = reinterpret_cast<const uint4*>(og_logits);
  uint4* out4 = reinterpret_cast<uint4*>(a_out);

  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total_vecs; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c0 = static_cast<uint32_t>((idx % c_vecs) << 3);
    const uint4 yv = y4[idx];
    const uint4 ov = bg_ldg(o4 + idx);
    const uint4 rv = r4 ? r4[idx] : make_uint4(0u, 0u, 0u, 0u);
    const float yf[8] = {bg_bf16_lo(yv.x), bg_bf16_hi(yv.x), bg_bf16_lo(yv.y), bg_bf16_hi(yv.y),
                         bg_bf16_lo(yv.z), bg_bf16_hi(yv.z), bg_bf16_lo(yv.w), bg_bf16_hi(yv.w)};
    const float of[8] = {bg_bf16_lo(ov.x), bg_bf16_hi(ov.x), bg_bf16_lo(ov.y), bg_bf16_hi(ov.y),
                         bg_bf16_lo(ov.z), bg_bf16_hi(ov.z), bg_bf16_lo(ov.w), bg_bf16_hi(ov.w)};
    const float rf[8] = {bg_bf16_lo(rv.x), bg_bf16_hi(rv.x), bg_bf16_lo(rv.y), bg_bf16_hi(rv.y),
                         bg_bf16_lo(rv.z), bg_bf16_hi(rv.z), bg_bf16_lo(rv.w), bg_bf16_hi(rv.w)};
    float m[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float g = bg_sigmoid_f32(of[k] + (og_b ? bg_ldg(og_b + c0 + k) : 0.0f));
      m[k] = fmaf(g, yf[k], rf[k]);
    }
    uint4 out_u;
    out_u.x = bg_pack_bf16x2(m[0], m[1]);
    out_u.y = bg_pack_bf16x2(m[2], m[3]);
    out_u.z = bg_pack_bf16x2(m[4], m[5]);
    out_u.w = bg_pack_bf16x2(m[6], m[7]);
    out4[idx] = out_u;
  }
}

// W7-E: Fused 2-stage cp.async Tensor-Core down-projection + gated residual for CondTrans C>=512:
//   a_out = (res_in ? res_in : 0) + sigmoid(og_logits + og_b) * (b_act @ w_ba^T)
// Static SMEM: 12 KiB (<32, 64>, 4 warps) or 24 KiB (<64, 128>, 8 warps), 0 B spills.
// Alias-safe for a_out == res_in (res_in and a_out are NOT __restrict__).
template <int BM, int BN, int MIN_BLOCKS>
__global__ void __launch_bounds__((BM * 4), MIN_BLOCKS)
bg_downproj_gated_res_tc_kernel(
    const bf* __restrict__ b_act,      // [T, K] BF16
    const bf* __restrict__ w_ba,       // [N, K] BF16 (row-major)
    const bf* res_in,                  // Optional [T, N] BF16 (nullable; may alias a_out)
    const bf* __restrict__ og_logits,  // [T, N] BF16 (from RAW s_cond @ og_w^T!)
    const float* __restrict__ og_b,    // [N] FP32 (nullable)
    bf* a_out,                         // [T, N] BF16 (may alias res_in)
    uint64_t T,
    uint32_t K,
    uint32_t N) {
  static_assert((BM == 32 && BN == 64) || (BM == 64 && BN == 128), "Tile must be 32x64 or 64x128");
  constexpr int kBK = 32;
  constexpr int kThreads = BM * 4;
  constexpr int kWN = 2;
  constexpr int kColsPerWarp = BN / kWN;
  constexpr int kNT16 = kColsPerWarp / 16;
  constexpr int kOutTilesN8 = kNT16 * 2;
  constexpr int kWIters = BN / BM;  // 2

  struct alignas(16) SmemBgDown {
    bf sH[2][BM][kBK];
    bf sW[2][BN][kBK];
  };
  static_assert(sizeof(SmemBgDown) <= kBgMaxSmemBytes, "SmemBgDown exceeds 48 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemBgDown smem;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid / kWN;
  const int wn = wid % kWN;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const uint64_t m0 = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(BM);
  const uint32_t n0 = static_cast<uint32_t>(blockIdx.y) * static_cast<uint32_t>(BN);
  const uint32_t num_kt = K >> 5;  // K % 32 == 0 verified by launcher.

  const int lr = tid >> 2;
  const int lc16 = tid & 3;
  const uint64_t x_tok = m0 + static_cast<uint64_t>(lr);
  const bool valid_x = (x_tok < T);
  const int x_swz = bg_swz<32>(lr, lc16);

  auto load_w = [&](int buf, uint32_t k_off) {
#pragma unroll
    for (int it = 0; it < kWIters; ++it) {
      const int idx = it * kThreads + tid;
      const int wr = idx >> 2;
      const int wc16 = idx & 3;
      const uint32_t gn = n0 + static_cast<uint32_t>(wr);
      const bf* src = w_ba + static_cast<uint64_t>(gn) * K + k_off + wc16 * 8;
      bg_cp16_nb(bg_smem_u32(&smem.sW[buf][wr][bg_swz<32>(wr, wc16)]), src);
    }
  };
  auto load_h = [&](int buf, uint32_t k_off) {
    const bf* src = valid_x ? (b_act + x_tok * K + k_off + lc16 * 8) : b_act;
    bg_cp16_z(bg_smem_u32(&smem.sH[buf][lr][x_swz]), src, valid_x);
  };

  if (num_kt > 0u) {
    load_w(0, 0u);
    load_h(0, 0u);
    bg_cp_commit();
    bg_cp_wait<0>();
    __syncthreads();
  }

  float acc[kOutTilesN8][4];
#pragma unroll
  for (int nt = 0; nt < kOutTilesN8; ++nt) {
    acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
  }

  for (uint32_t kt = 0u; kt < num_kt; ++kt) {
    const int cur = static_cast<int>(kt & 1u);
    const int nxt = cur ^ 1;
    const bool has_next = (kt + 1u < num_kt);
    if (has_next) {
      const uint32_t k_next = (kt + 1u) << 5;
      load_w(nxt, k_next);
      load_h(nxt, k_next);
      bg_cp_commit();
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int hr = wm * 16 + (lane & 15);
      const int hc16 = ks * 2 + (lane >> 4);
      uint32_t h_f[4];
      bg_ldsm_x4(h_f, bg_smem_u32(&smem.sH[cur][hr][bg_swz<32>(hr, hc16)]));
#pragma unroll
      for (int nt16 = 0; nt16 < kNT16; ++nt16) {
        const int wr = wn * kColsPerWarp + nt16 * 16 + ((lane >> 4) * 8) + (lane & 7);
        const int wc16 = ks * 2 + ((lane >> 3) & 1);
        uint32_t wo_f[4];
        bg_ldsm_x4(wo_f, bg_smem_u32(&smem.sW[cur][wr][bg_swz<32>(wr, wc16)]));
        bg_mma_m16n8k16(acc[nt16 * 2 + 0], h_f, wo_f[0], wo_f[1]);
        bg_mma_m16n8k16(acc[nt16 * 2 + 1], h_f, wo_f[2], wo_f[3]);
      }
    }
    if (has_next) {
      bg_cp_wait<0>();
      __syncthreads();
    }
  }

  const uint64_t tok0 = m0 + static_cast<uint64_t>(wm * 16 + gid);
  const uint64_t tok1 = tok0 + 8ULL;
#pragma unroll
  for (int nt = 0; nt < kOutTilesN8; ++nt) {
    const uint32_t col = n0 + static_cast<uint32_t>(wn * kColsPerWarp + nt * 8 + 2 * tid4);
    const float b0 = og_b ? bg_ldg(og_b + col) : 0.0f;
    const float b1 = og_b ? bg_ldg(og_b + col + 1u) : 0.0f;
    if (tok0 < T) {
      const uint64_t off0 = tok0 * N + col;
      const uint32_t ov = *reinterpret_cast<const uint32_t*>(og_logits + off0);
      float y0 = acc[nt][0] * bg_sigmoid_f32(bg_bf16_lo(ov) + b0);
      float y1 = acc[nt][1] * bg_sigmoid_f32(bg_bf16_hi(ov) + b1);
      if (res_in) {
        const uint32_t rv = *reinterpret_cast<const uint32_t*>(res_in + off0);
        y0 += bg_bf16_lo(rv);
        y1 += bg_bf16_hi(rv);
      }
      *reinterpret_cast<uint32_t*>(a_out + off0) = bg_pack_bf16x2(y0, y1);
    }
    if (tok1 < T) {
      const uint64_t off1 = tok1 * N + col;
      const uint32_t ov = *reinterpret_cast<const uint32_t*>(og_logits + off1);
      float y2 = acc[nt][2] * bg_sigmoid_f32(bg_bf16_lo(ov) + b0);
      float y3 = acc[nt][3] * bg_sigmoid_f32(bg_bf16_hi(ov) + b1);
      if (res_in) {
        const uint32_t rv = *reinterpret_cast<const uint32_t*>(res_in + off1);
        y2 += bg_bf16_lo(rv);
        y3 += bg_bf16_hi(rv);
      }
      *reinterpret_cast<uint32_t*>(a_out + off1) = bg_pack_bf16x2(y2, y3);
    }
  }
#else
  (void)b_act; (void)w_ba; (void)res_in; (void)og_logits; (void)og_b;
  (void)a_out; (void)T; (void)K; (void)N;
  (void)kBK; (void)kThreads; (void)kColsPerWarp; (void)kNT16; (void)kOutTilesN8; (void)kWIters;
#endif
}

inline bool try_launch_bg_downproj_gated_res_tc(
    const bf* b_act, const bf* w_ba, const bf* res_in,
    const bf* og_logits, const float* og_b, bf* a_out,
    uint64_t T, uint32_t K, uint32_t N, uint32_t sm_count, cudaStream_t stream) noexcept {
  if (T < 768ULL || (K & 31u) != 0u || (N & 63u) != 0u) return false;
  if (!bg_aligned16(b_act) || !bg_aligned16(w_ba) || !bg_aligned16(og_logits) ||
      !bg_aligned16(a_out) || (res_in && !bg_aligned16(res_in))) {
    return false;
  }
  const uint64_t sm = static_cast<uint64_t>((sm_count > 0u) ? sm_count : 188u);
  if (T >= 1024ULL) {
    if ((N & 127u) == 0u) {
      const uint64_t g128 = ((T + 63ULL) >> 6) * static_cast<uint64_t>(N >> 7);
      const bool good_one_wave = (g128 * 5ULL >= sm * 4ULL) && (g128 <= sm);
      const bool good_multi_wave = (g128 >= sm * 3ULL);
      if (good_one_wave || good_multi_wave) {
        dim3 g(static_cast<unsigned>((T + 63ULL) >> 6), N >> 7, 1u);
        bg_downproj_gated_res_tc_kernel<64, 128, 2><<<g, 256u, 0, stream>>>(
            b_act, w_ba, res_in, og_logits, og_b, a_out, T, K, N);
        return true;
      }
    }
    // Never fall back from large T >= 1024 (e.g. B=5 L=250 T=1250 or B=5 L=400 T=2000 g128=192 > sm=188)
    // to tiny <32, 64, 4> (2x weight reads); use fast cuBLAS 128x256 + uint4 epilogue!
    return false;
  }
  const uint64_t g32x64 = ((T + 31ULL) >> 5) * static_cast<uint64_t>(N >> 6);
  if (g32x64 >= sm * 2ULL) {
    dim3 g(static_cast<unsigned>((T + 31ULL) >> 5), N >> 6, 1u);
    bg_downproj_gated_res_tc_kernel<32, 64, 4><<<g, 128u, 0, stream>>>(
        b_act, w_ba, res_in, og_logits, og_b, a_out, T, K, N);
    return true;
  }
  return false;
}

// Single-launch dual-norm kernel: rows [0, T) -> a_hat = LN_no_affine(a_in, eps_a),
// rows [T, 2*T) -> s_hat = LN_no_offset(s_cond, s_ln_s, eps_s). Supports C_a != C_cond!
__global__ void __launch_bounds__(128) bg_adaln_dual_norm_kernel(
    const bf* __restrict__ a_in,
    const bf* __restrict__ s_cond,
    bf* __restrict__ a_hat,
    bf* __restrict__ s_hat,
    const float* __restrict__ s_ln_s,
    uint64_t num_tokens,
    uint32_t C_a,
    uint32_t C_cond,
    float eps_a,
    float eps_s) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (row >= 2ULL * num_tokens) return;

  const bool is_s = (row >= num_tokens);
  const uint64_t tok = is_s ? (row - num_tokens) : row;
  const uint32_t C = is_s ? C_cond : C_a;
  const bf* src = (is_s ? s_cond : a_in) + tok * C;
  bf* dst = (is_s ? s_hat : a_hat) + tok * C;
  const float eps = is_s ? eps_s : eps_a;
  const float* gamma = is_s ? s_ln_s : nullptr;

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (uint32_t c = lane; c < C; c += 32u) {
    const float v = __bfloat162float(src[c]);
    sum += v;
    sum_sq = fmaf(v, v, sum_sq);
  }
  sum = bg_warp_sum(sum);
  sum_sq = bg_warp_sum(sum_sq);
  const float inv_c = 1.0f / static_cast<float>(C);
  const float mean = sum * inv_c;
  const float rstd = rsqrtf(fmaxf(sum_sq * inv_c - mean * mean, 0.0f) + eps);

  for (uint32_t c = lane; c < C; c += 32u) {
    float y = (__bfloat162float(src[c]) - mean) * rstd;
    if (gamma) y *= gamma[c];
    dst[c] = __float2bfloat16_rn(y);
  }
}

// Unified AdaLN modulation (works for BOTH interleaved [T, 2*C_a] and separate [T, C_a] buffers).
__global__ void __launch_bounds__(256) bg_adaln_modulate_kernel(
    bf* a_hat_inplace,
    const bf* __restrict__ scale_ptr,
    const bf* __restrict__ bias_ptr,
    const float* __restrict__ b_scale,
    uint64_t num_tokens,
    uint32_t C_a,
    uint64_t sb_stride) {
  const uint64_t total = num_tokens * C_a;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / C_a;
    const uint32_t c = static_cast<uint32_t>(idx - t * C_a);
    const uint64_t off = t * sb_stride + c;
    const float g = bg_sigmoid_f32(__bfloat162float(scale_ptr[off]) + (b_scale ? b_scale[c] : 0.0f));
    const float a = __bfloat162float(a_hat_inplace[idx]);
    const float b = __bfloat162float(bias_ptr[off]);
    a_hat_inplace[idx] = __float2bfloat16_rn(fmaf(g, a, b));
  }
}

// Vectorized uint4 fused double-gate activation (exact lucidrains SwiGLU([u, g]) * v):
//   b[t, h] = bf16( (silu(g[t, h]) * u[t, h]) * v[t, h] )
// Supports both fused [T, 3*H] (ug_stride=3*H, v_ptr=ug+2*H, v_stride=3*H) and split [T, 2*H]+[T, H].
__global__ void __launch_bounds__(256) bg_double_gate_act_vec_kernel(
    const bf* __restrict__ ug_ptr,
    const bf* __restrict__ v_ptr,
    bf* __restrict__ b_out,
    uint64_t num_tokens,
    uint32_t H,
    uint64_t ug_stride,
    uint64_t v_stride) {
  const uint64_t h_vecs = H >> 3;
  const uint64_t total_vecs = num_tokens * h_vecs;
  const uint64_t ug_s_vecs = ug_stride >> 3;
  const uint64_t v_s_vecs = v_stride >> 3;
  const uint4* ug4 = reinterpret_cast<const uint4*>(ug_ptr);
  const uint4* v4 = reinterpret_cast<const uint4*>(v_ptr);
  uint4* o4 = reinterpret_cast<uint4*>(b_out);

  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total_vecs; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / h_vecs;
    const uint64_t hv = idx - t * h_vecs;
    const uint4 uu = ug4[t * ug_s_vecs + hv];
    const uint4 gu = ug4[t * ug_s_vecs + h_vecs + hv];
    const uint4 vu = v4[t * v_s_vecs + hv];

    const float u[8] = {bg_bf16_lo(uu.x), bg_bf16_hi(uu.x), bg_bf16_lo(uu.y), bg_bf16_hi(uu.y),
                        bg_bf16_lo(uu.z), bg_bf16_hi(uu.z), bg_bf16_lo(uu.w), bg_bf16_hi(uu.w)};
    const float g[8] = {bg_bf16_lo(gu.x), bg_bf16_hi(gu.x), bg_bf16_lo(gu.y), bg_bf16_hi(gu.y),
                        bg_bf16_lo(gu.z), bg_bf16_hi(gu.z), bg_bf16_lo(gu.w), bg_bf16_hi(gu.w)};
    const float v[8] = {bg_bf16_lo(vu.x), bg_bf16_hi(vu.x), bg_bf16_lo(vu.y), bg_bf16_hi(vu.y),
                        bg_bf16_lo(vu.z), bg_bf16_hi(vu.z), bg_bf16_lo(vu.w), bg_bf16_hi(vu.w)};
    float out[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      out[k] = (bg_silu_exact_f32(g[k]) * u[k]) * v[k];
    }
    uint4 res;
    res.x = bg_pack_bf16x2(out[0], out[1]);
    res.y = bg_pack_bf16x2(out[2], out[3]);
    res.z = bg_pack_bf16x2(out[4], out[5]);
    res.w = bg_pack_bf16x2(out[6], out[7]);
    o4[idx] = res;
  }
}

__global__ void __launch_bounds__(256) bg_double_gate_act_scalar_kernel(
    const bf* __restrict__ ug_ptr,
    const bf* __restrict__ v_ptr,
    bf* __restrict__ b_out,
    uint64_t num_tokens,
    uint32_t H,
    uint64_t ug_stride,
    uint64_t v_stride) {
  const uint64_t total = num_tokens * H;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / H;
    const uint32_t h = static_cast<uint32_t>(idx - t * H);
    const float u = __bfloat162float(ug_ptr[t * ug_stride + h]);
    const float g = __bfloat162float(ug_ptr[t * ug_stride + H + h]);
    const float v = __bfloat162float(v_ptr[t * v_stride + h]);
    b_out[idx] = __float2bfloat16_rn((bg_silu_exact_f32(g) * u) * v);
  }
}

// Alias-safe gated residual (with optional nullable res_in) + optional fused post_lnorm!
__global__ void __launch_bounds__(256) bg_gated_res_no_post_ln_kernel(
    const bf* res_in,
    const bf* __restrict__ y_lin,
    const bf* __restrict__ og_logits,
    const float* __restrict__ og_b,
    bf* a_out,
    uint64_t num_tokens,
    uint32_t C_a) {
  const uint64_t total = num_tokens * C_a;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c = static_cast<uint32_t>(idx % C_a);
    const float og = bg_sigmoid_f32(__bfloat162float(og_logits[idx]) + (og_b ? og_b[c] : 0.0f));
    const float r = res_in ? __bfloat162float(res_in[idx]) : 0.0f;
    a_out[idx] = __float2bfloat16_rn(fmaf(og, __bfloat162float(y_lin[idx]), r));
  }
}

__global__ void __launch_bounds__(128) bg_gated_res_post_ln_kernel(
    const bf* res_in,
    const bf* __restrict__ y_lin,
    const bf* __restrict__ og_logits,
    const float* __restrict__ og_b,
    const float* __restrict__ post_ln_s,
    const float* __restrict__ post_ln_b,
    bf* a_out,
    uint64_t num_tokens,
    uint32_t C_a,
    float eps_post) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t tok = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (tok >= num_tokens) return;

  const uint64_t base = tok * C_a;
  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (uint32_t c = lane; c < C_a; c += 32u) {
    const float og = bg_sigmoid_f32(__bfloat162float(og_logits[base + c]) + (og_b ? og_b[c] : 0.0f));
    const float r = res_in ? __bfloat162float(res_in[base + c]) : 0.0f;
    const float y = fmaf(og, __bfloat162float(y_lin[base + c]), r);
    sum += y;
    sum_sq = fmaf(y, y, sum_sq);
  }
  sum = bg_warp_sum(sum);
  sum_sq = bg_warp_sum(sum_sq);
  const float inv_c = 1.0f / static_cast<float>(C_a);
  const float mean = sum * inv_c;
  const float rstd = rsqrtf(fmaxf(sum_sq * inv_c - mean * mean, 0.0f) + eps_post);

  // Recompute y in pass 2 (all 3 inputs hot in L1/L2) -> alias-safe a_out == res_in!
  for (uint32_t c = lane; c < C_a; c += 32u) {
    const float og = bg_sigmoid_f32(__bfloat162float(og_logits[base + c]) + (og_b ? og_b[c] : 0.0f));
    const float r = res_in ? __bfloat162float(res_in[base + c]) : 0.0f;
    const float y = fmaf(og, __bfloat162float(y_lin[base + c]), r);
    float yn = (y - mean) * rstd;
    if (post_ln_s) yn *= post_ln_s[c];
    if (post_ln_b) yn += post_ln_b[c];
    a_out[base + c] = __float2bfloat16_rn(yn);
  }
}

// ============================================================================
// 5. Small-M (M <= 512) fused 32x64x32 TC gated SwiGLU / double-gate kernel
// ============================================================================

struct alignas(16) BgSmallMSingleGateSmem {
  bf sX[2][32][32];   //  4,096 B
  bf sW0[2][64][32];  //  8,192 B
  bf sW1[2][64][32];  //  8,192 B
};
static_assert(sizeof(BgSmallMSingleGateSmem) == 20480u, "BgSmallMSingleGateSmem must be 20,480 B");
static_assert(sizeof(BgSmallMSingleGateSmem) <= kBgMaxSmemBytes, "BgSmallMSingleGateSmem > 48 KiB");

struct alignas(16) BgSmallMDoubleGateSmem {
  bf sX[2][32][32];   //  4,096 B
  bf sW0[2][64][32];  //  8,192 B
  bf sW1[2][64][32];  //  8,192 B
  bf sW2[2][64][32];  //  8,192 B
};
static_assert(sizeof(BgSmallMDoubleGateSmem) == 28672u, "BgSmallMDoubleGateSmem must be 28,672 B");
static_assert(sizeof(BgSmallMDoubleGateSmem) <= kBgMaxSmemBytes, "BgSmallMDoubleGateSmem > 48 KiB");

template <bool DOUBLE_GATE, bool GATE_FIRST>
__global__ void __launch_bounds__(128, 2) bg_small_m_gated_swiglu_tc_kernel(
    const bf* __restrict__ x_in,
    const bf* __restrict__ w_0,
    const bf* __restrict__ w_1,
    const bf* __restrict__ w_2,
    bf* __restrict__ y_out,
    uint64_t M,
    uint32_t K,
    uint32_t H) {
  constexpr int kBM = 32;
  constexpr int kBN = 64;
  constexpr int kBK = 32;
  constexpr int kThreads = 128;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using SmemT = std::conditional_t<DOUBLE_GATE, BgSmallMDoubleGateSmem, BgSmallMSingleGateSmem>;
  __shared__ SmemT smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;   // 0..1 (16 rows each)
  const int wn = wid & 1;    // 0..1 (32 cols each = 4 m16n8 tiles)
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const uint64_t m0 = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(kBM);
  const uint32_t n0 = static_cast<uint32_t>(blockIdx.y) * static_cast<uint32_t>(kBN);
  const uint32_t num_kt = K >> 5;
  if (m0 >= M || n0 >= H || num_kt == 0u) return;

  const int lr = tid >> 2;
  const int lc16 = tid & 3;
  const uint64_t x_tok = m0 + static_cast<uint64_t>(lr);
  const bool valid_x = (x_tok < M);
  const int x_swz = bg_swz<kBK>(lr, lc16);

  auto load_stage = [&](int buf, uint32_t k_off) {
    const bf* x_src = valid_x ? (x_in + x_tok * K + k_off + lc16 * 8) : x_in;
    bg_cp16_z(bg_smem_u32(&smem.sX[buf][lr][x_swz]), x_src, valid_x);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * kThreads + tid;
      const int wr = idx >> 2;
      const int wc16 = idx & 3;
      const int w_swz = bg_swz<kBK>(wr, wc16);
      const uint64_t w_off = static_cast<uint64_t>(n0 + static_cast<uint32_t>(wr)) * K + k_off + wc16 * 8;
      bg_cp16_nb(bg_smem_u32(&smem.sW0[buf][wr][w_swz]), w_0 + w_off);
      bg_cp16_nb(bg_smem_u32(&smem.sW1[buf][wr][w_swz]), w_1 + w_off);
      if constexpr (DOUBLE_GATE) {
        bg_cp16_nb(bg_smem_u32(&smem.sW2[buf][wr][w_swz]), w_2 + w_off);
      }
    }
  };

  load_stage(0, 0u);
  bg_cp_commit();
  bg_cp_wait<0>();
  __syncthreads();

  float acc0[4][4] = {};
  float acc1[4][4] = {};
  float acc2[DOUBLE_GATE ? 4 : 1][4] = {};

  for (uint32_t kt = 0u; kt < num_kt; ++kt) {
    const int cur = static_cast<int>(kt & 1u);
    const int nxt = cur ^ 1;
    const bool has_next = (kt + 1u < num_kt);
    if (has_next) {
      load_stage(nxt, (kt + 1u) << 5);
      bg_cp_commit();
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int xr = wm * 16 + (lane & 15);
      const int xc16 = ks * 2 + (lane >> 4);
      uint32_t x_f[4];
      bg_ldsm_x4(x_f, bg_smem_u32(&smem.sX[cur][xr][bg_swz<kBK>(xr, xc16)]));
#pragma unroll
      for (int nt16 = 0; nt16 < 2; ++nt16) {
        const int wr = wn * 32 + nt16 * 16 + ((lane >> 4) * 8) + (lane & 7);
        const int wc16 = ks * 2 + ((lane >> 3) & 1);
        const int w_swz = bg_swz<kBK>(wr, wc16);
        uint32_t wf0[4], wf1[4];
        bg_ldsm_x4(wf0, bg_smem_u32(&smem.sW0[cur][wr][w_swz]));
        bg_ldsm_x4(wf1, bg_smem_u32(&smem.sW1[cur][wr][w_swz]));
        bg_mma_m16n8k16(acc0[nt16 * 2 + 0], x_f, wf0[0], wf0[1]);
        bg_mma_m16n8k16(acc0[nt16 * 2 + 1], x_f, wf0[2], wf0[3]);
        bg_mma_m16n8k16(acc1[nt16 * 2 + 0], x_f, wf1[0], wf1[1]);
        bg_mma_m16n8k16(acc1[nt16 * 2 + 1], x_f, wf1[2], wf1[3]);
        if constexpr (DOUBLE_GATE) {
          uint32_t wf2[4];
          bg_ldsm_x4(wf2, bg_smem_u32(&smem.sW2[cur][wr][w_swz]));
          bg_mma_m16n8k16(acc2[nt16 * 2 + 0], x_f, wf2[0], wf2[1]);
          bg_mma_m16n8k16(acc2[nt16 * 2 + 1], x_f, wf2[2], wf2[3]);
        }
      }
    }

    if (has_next) {
      bg_cp_wait<0>();
      __syncthreads();
    }
  }

  const uint64_t tok0 = m0 + static_cast<uint64_t>(wm * 16 + gid);
  const uint64_t tok1 = tok0 + 8ULL;
  auto act_fn = [](float a, float b, float c) -> float {
    if constexpr (DOUBLE_GATE) {
      // Exact lucidrains Boltz-2 / BoltzGen double-gate: (silu(g) * u) * v.
      return (bg_silu_exact_f32(b) * a) * c;
    } else if constexpr (GATE_FIRST) {
      // Standard AF3 / ESMFold2 SwiGLU: silu(gate) * up.
      (void)c;
      return bg_silu_exact_f32(a) * b;
    } else {
      // Swapped (u, g) SwiGLU: u * silu(g).
      (void)c;
      return a * bg_silu_exact_f32(b);
    }
  };

#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t col = n0 + static_cast<uint32_t>(wn * 32 + nt * 8 + 2 * tid4);
    const float c0 = DOUBLE_GATE ? acc2[DOUBLE_GATE ? nt : 0][0] : 0.0f;
    const float c1 = DOUBLE_GATE ? acc2[DOUBLE_GATE ? nt : 0][1] : 0.0f;
    const float c2 = DOUBLE_GATE ? acc2[DOUBLE_GATE ? nt : 0][2] : 0.0f;
    const float c3 = DOUBLE_GATE ? acc2[DOUBLE_GATE ? nt : 0][3] : 0.0f;
    if (tok0 < M) {
      const float y0 = act_fn(acc0[nt][0], acc1[nt][0], c0);
      const float y1 = act_fn(acc0[nt][1], acc1[nt][1], c1);
      *reinterpret_cast<uint32_t*>(y_out + tok0 * H + col) = bg_pack_bf16x2(y0, y1);
    }
    if (tok1 < M) {
      const float y2 = act_fn(acc0[nt][2], acc1[nt][2], c2);
      const float y3 = act_fn(acc0[nt][3], acc1[nt][3], c3);
      *reinterpret_cast<uint32_t*>(y_out + tok1 * H + col) = bg_pack_bf16x2(y2, y3);
    }
  }
#else
  (void)x_in; (void)w_0; (void)w_1; (void)w_2; (void)y_out;
  (void)M; (void)K; (void)H;
  (void)kBM; (void)kBN; (void)kBK; (void)kThreads;
#endif
}

}  // namespace

// ============================================================================
// Public Launchers
// ============================================================================

int32_t pf_boltzgen_small_m_gated_swiglu_tc_launch(
    const void* x_in,
    const void* w_0,
    const void* w_1,
    const void* w_2,
    void* y_out,
    uint64_t M,
    uint32_t K,
    uint32_t H,
    uint32_t mode,
    cudaStream_t stream) noexcept {
  if (M == 0ULL || K == 0u || H == 0u) return AFM_PF_OK;
  if (!x_in || !w_0 || !w_1 || !y_out) return AFM_PF_ERR_INVALID_ARG;
  if (mode == AFM_PF_SWIGLU_DOUBLE_GATE && !w_2) return AFM_PF_ERR_INVALID_ARG;
  if (mode > AFM_PF_SWIGLU_DOUBLE_GATE) return AFM_PF_ERR_INVALID_ARG;
  if (!pf_boltzgen_small_m_gated_swiglu_eligible(M, K, H, kBgSmallMMaxTokens)) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  if (!bg_aligned16(x_in) || !bg_aligned16(w_0) || !bg_aligned16(w_1) || !bg_aligned16(y_out) ||
      (mode == AFM_PF_SWIGLU_DOUBLE_GATE && !bg_aligned16(w_2))) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  if (x_in == y_out) return AFM_PF_ERR_INVALID_ARG;

  dim3 grid(static_cast<unsigned>((M + 31ULL) / 32ULL), H >> 6, 1u);
  if (mode == AFM_PF_SWIGLU_DOUBLE_GATE) {
    bg_small_m_gated_swiglu_tc_kernel<true, false><<<grid, 128u, 0, stream>>>(
        static_cast<const bf*>(x_in),
        static_cast<const bf*>(w_0),
        static_cast<const bf*>(w_1),
        static_cast<const bf*>(w_2),
        static_cast<bf*>(y_out), M, K, H);
  } else if (mode == AFM_PF_SWIGLU_GATE_UP) {
    bg_small_m_gated_swiglu_tc_kernel<false, true><<<grid, 128u, 0, stream>>>(
        static_cast<const bf*>(x_in),
        static_cast<const bf*>(w_0),
        static_cast<const bf*>(w_1),
        nullptr,
        static_cast<bf*>(y_out), M, K, H);
  } else {
    bg_small_m_gated_swiglu_tc_kernel<false, false><<<grid, 128u, 0, stream>>>(
        static_cast<const bf*>(x_in),
        static_cast<const bf*>(w_0),
        static_cast<const bf*>(w_1),
        nullptr,
        static_cast<bf*>(y_out), M, K, H);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_boltzgen_mini_trimul_fwd_launch(
    const PfBoltzGenMiniTriMulParams& p,
    const void* z_in,
    void* z_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.L == 0u || p.C_z == 0u) return AFM_PF_OK;
  const uint32_t cm = (p.C_mid > 0u) ? p.C_mid : (p.C_z >> 1);
  if (cm < 2u || (cm & 1u) != 0u || !z_in || !z_out) return AFM_PF_ERR_INVALID_ARG;

  const bf* wp_in = static_cast<const bf*>(p.w_pg_in ? p.w_pg_in : p.w_p_in);
  const bf* wg_in = p.w_pg_in
                        ? (static_cast<const bf*>(p.w_pg_in) + static_cast<uint64_t>(2u * cm) * p.C_z)
                        : static_cast<const bf*>(p.w_g_in);
  const bf* wp_out = static_cast<const bf*>(p.w_pg_out ? p.w_pg_out : p.w_p_out);
  const bf* wg_out = p.w_pg_out
                         ? (static_cast<const bf*>(p.w_pg_out) + static_cast<uint64_t>(p.C_z) * cm)
                         : static_cast<const bf*>(p.w_g_out);
  if (!wp_in || !wg_in || !wp_out || !wg_out) return AFM_PF_ERR_INVALID_ARG;

  const uint64_t need = pf_boltzgen_mini_trimul_scratch_bytes(p.L, p.C_z, cm);
  if (!scratch || scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint32_t cb = cm >> 1;
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint64_t ab_b = bg_align256(2ULL * cm * L2 * 2ULL);
  const uint64_t t_b = bg_align256(static_cast<uint64_t>(cm) * L2 * 2ULL);
  const uint64_t extra_b = scratch_bytes - ab_b - t_b;

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* ab_cll = reinterpret_cast<bf*>(ws);
  bf* t_cll = reinterpret_cast<bf*>(ws + ab_b);
  uint8_t* extra_ws = ws + ab_b + t_b;

  const bool tc_shape =
      (p.C_z == 64u || p.C_z == 128u || p.C_z == 256u) && (cm == (p.C_z >> 1)) &&
      bg_aligned16(wp_in) && bg_aligned16(wg_in) && bg_aligned16(wp_out) && bg_aligned16(wg_out);

  for (uint32_t b = 0u; b < p.B; ++b) {
    const bf* zi = static_cast<const bf*>(z_in) + static_cast<uint64_t>(b) * L2 * p.C_z;
    bf* zo = static_cast<bf*>(z_out) + static_cast<uint64_t>(b) * L2 * p.C_z;
    const uint8_t* sm_b =
        (seq_mask_u8 && p.batched_masks) ? (seq_mask_u8 + static_cast<uint64_t>(b) * p.L) : seq_mask_u8;
    const uint8_t* pm_b =
        (pair_mask_2d && p.batched_masks) ? (pair_mask_2d + static_cast<uint64_t>(b) * L2) : pair_mask_2d;

    const bool use_tc = tc_shape && bg_aligned16(zi) && bg_aligned16(zo);

    // Stage 1: Input LN + gated projection + mask + transpose -> ab_cll[2*cm, L, L].
    if (use_tc) {
      if (p.C_z == 64u) {
        const unsigned grid = static_cast<unsigned>((L2 + 63ULL) / 64ULL);
        bg_mini_trimul_fused_in_tc_kernel<64, 64, 4, 1><<<grid, 128, 0, stream>>>(
            zi, wp_in, wg_in, p.b_p_in, p.b_g_in, p.ln_in_s, p.ln_in_b,
            sm_b, pm_b, ab_cll, p.L, p.norm_kind, p.has_scale, p.has_offset, p.eps_in);
      } else if (p.C_z == 128u) {
        const unsigned grid = static_cast<unsigned>((L2 + 63ULL) / 64ULL);
        bg_mini_trimul_fused_in_tc_kernel<128, 64, 4, 1><<<grid, 128, 0, stream>>>(
            zi, wp_in, wg_in, p.b_p_in, p.b_g_in, p.ln_in_s, p.ln_in_b,
            sm_b, pm_b, ab_cll, p.L, p.norm_kind, p.has_scale, p.has_offset, p.eps_in);
      } else {
        const unsigned grid = static_cast<unsigned>((L2 + 31ULL) / 32ULL);
        bg_mini_trimul_fused_in_tc_kernel<256, 32, 2, 2><<<grid, 128, 0, stream>>>(
            zi, wp_in, wg_in, p.b_p_in, p.b_g_in, p.ln_in_s, p.ln_in_b,
            sm_b, pm_b, ab_cll, p.L, p.norm_kind, p.has_scale, p.has_offset, p.eps_in);
      }
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      // Row-chunked general fallback inside contiguous free [t_cll .. end] region.
      const uint64_t avail = t_b + extra_b;
      const uint64_t row_xn = bg_align256(static_cast<uint64_t>(p.L) * p.C_z * 2ULL);
      const uint64_t row_pg = bg_align256(static_cast<uint64_t>(p.L) * (2ULL * cm) * 2ULL);
      const uint64_t per_row = row_xn + 2ULL * row_pg;
      const uint32_t r_chunk = static_cast<uint32_t>(
          std::min<uint64_t>(p.L, std::max<uint64_t>(1ULL, avail / per_row)));
      const uint64_t xn_b = bg_align256(static_cast<uint64_t>(r_chunk) * p.L * p.C_z * 2ULL);
      const uint64_t pg_b = bg_align256(static_cast<uint64_t>(r_chunk) * p.L * (2ULL * cm) * 2ULL);
      uint8_t* tmp_base = reinterpret_cast<uint8_t*>(t_cll);
      bf* x_n = reinterpret_cast<bf*>(tmp_base);
      bf* p_buf = reinterpret_cast<bf*>(tmp_base + xn_b);
      bf* g_buf = reinterpret_cast<bf*>(tmp_base + xn_b + pg_b);

      for (uint32_t i0 = 0u; i0 < p.L; i0 += r_chunk) {
        const uint32_t nr = std::min<uint32_t>(r_chunk, p.L - i0);
        const uint64_t np = static_cast<uint64_t>(nr) * p.L;
        int32_t rc = pf_norm_rows_launch(
            zi + static_cast<uint64_t>(i0) * p.L * p.C_z, x_n, nullptr, np, p.C_z,
            p.norm_kind, p.has_scale, p.has_offset, p.ln_in_s, p.ln_in_b, p.eps_in, stream);
        if (rc != AFM_PF_OK) return rc;
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(np), static_cast<int>(2u * cm), static_cast<int>(p.C_z),
            x_n, static_cast<int>(p.C_z), wp_in, static_cast<int>(p.C_z),
            p_buf, static_cast<int>(2u * cm));
        if (rc != AFM_PF_OK) return rc;
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(np), static_cast<int>(2u * cm), static_cast<int>(p.C_z),
            x_n, static_cast<int>(p.C_z), wg_in, static_cast<int>(p.C_z),
            g_buf, static_cast<int>(2u * cm));
        if (rc != AFM_PF_OK) return rc;
        const dim3 blk(32u, 8u, 1u);
        const dim3 grd(static_cast<unsigned>((np + 63ULL) / 64ULL),
                       static_cast<unsigned>((2u * cm + 31u) / 32u), 1u);
        bg_mini_trimul_gate_transpose_tiled_kernel<<<grd, blk, 0, stream>>>(
            p_buf, g_buf, p.b_p_in, p.b_g_in, sm_b, pm_b, ab_cll, i0, nr, p.L, 2u * cm);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
    }

    // Stage 2: Exact bidirectional FP32-accumulated triangular contractions into t_cll[cm, L, L].
    //   ab_cll quarters (each [cb, L, L]): a1=0, b1=1, a2=2, b2=3.
    //   x1 = t_cll[0..cb-1]:     sum_k a1[i,k,d] * b1[j,k,d] (outgoing: row-major A1 @ B1^T)
    //   x2 = t_cll[cb..2*cb-1]:  sum_k a2[k,i,d] * b2[k,j,d] (incoming: row-major A2^T @ B2)
    const uint64_t q_elems = static_cast<uint64_t>(cb) * L2;
    const bf* a1_cll = ab_cll;
    const bf* b1_cll = ab_cll + q_elems;
    const bf* a2_cll = ab_cll + 2ULL * q_elems;
    const bf* b2_cll = ab_cll + 3ULL * q_elems;
    bf* x1_cll = t_cll;
    bf* x2_cll = t_cll + q_elems;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const long long stride = static_cast<long long>(L2);

    // Outgoing: col-major X1^T = B1 @ A1^T = opT(B1^T) @ opN(A1^T).
    cublasStatus_t cst = cublasGemmStridedBatchedEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(p.L), static_cast<int>(p.L), static_cast<int>(p.L),
        &alpha,
        b1_cll, CUDA_R_16BF, static_cast<int>(p.L), stride,
        a1_cll, CUDA_R_16BF, static_cast<int>(p.L), stride,
        &beta,
        x1_cll, CUDA_R_16BF, static_cast<int>(p.L), stride,
        static_cast<int>(cb),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;

    // Incoming: col-major X2^T = B2^T @ A2 = opN(B2^T) @ opT(A2^T).
    cst = cublasGemmStridedBatchedEx(
        h, CUBLAS_OP_N, CUBLAS_OP_T,
        static_cast<int>(p.L), static_cast<int>(p.L), static_cast<int>(p.L),
        &alpha,
        b2_cll, CUDA_R_16BF, static_cast<int>(p.L), stride,
        a2_cll, CUDA_R_16BF, static_cast<int>(p.L), stride,
        &beta,
        x2_cll, CUDA_R_16BF, static_cast<int>(p.L), stride,
        static_cast<int>(cb),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cst != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;

    // Stage 3: Output transpose + LN_out + p_out(y_n) * sigmoid(g_out(y_n)) + optional residual.
    if (use_tc) {
      if (p.C_z == 64u) {
        const unsigned grid = static_cast<unsigned>((L2 + 63ULL) / 64ULL);
        bg_mini_trimul_fused_out_tc_kernel<64, 32, 64, 4, 1><<<grid, 128, 0, stream>>>(
            t_cll, zi, zo, wp_out, wg_out, p.b_p_out, p.b_g_out,
            p.ln_out_s, p.ln_out_b, L2, p.norm_kind, p.has_scale, p.has_offset,
            p.add_residual, p.eps_out);
      } else if (p.C_z == 128u) {
        const unsigned grid = static_cast<unsigned>((L2 + 63ULL) / 64ULL);
        bg_mini_trimul_fused_out_tc_kernel<128, 64, 64, 4, 1><<<grid, 128, 0, stream>>>(
            t_cll, zi, zo, wp_out, wg_out, p.b_p_out, p.b_g_out,
            p.ln_out_s, p.ln_out_b, L2, p.norm_kind, p.has_scale, p.has_offset,
            p.add_residual, p.eps_out);
      } else {
        const unsigned grid = static_cast<unsigned>((L2 + 31ULL) / 32ULL);
        bg_mini_trimul_fused_out_tc_kernel<256, 128, 32, 2, 2><<<grid, 128, 0, stream>>>(
            t_cll, zi, zo, wp_out, wg_out, p.b_p_out, p.b_g_out,
            p.ln_out_s, p.ln_out_b, L2, p.norm_kind, p.has_scale, p.has_offset,
            p.add_residual, p.eps_out);
      }
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      // Pick larger contiguous free region: ab_cll [0, ab_b) vs extra_ws [ab_b + t_b, end).
      uint8_t* tmp_base = (ab_b >= extra_b) ? ws : extra_ws;
      const uint64_t avail = (ab_b >= extra_b) ? ab_b : extra_b;
      const uint64_t row_yn = bg_align256(static_cast<uint64_t>(p.L) * cm * 2ULL);
      const uint64_t row_out = bg_align256(static_cast<uint64_t>(p.L) * p.C_z * 2ULL);
      const uint64_t per_row = row_yn + 2ULL * row_out;
      const uint32_t r_chunk = static_cast<uint32_t>(
          std::min<uint64_t>(p.L, std::max<uint64_t>(1ULL, avail / per_row)));
      const uint64_t yn_b = bg_align256(static_cast<uint64_t>(r_chunk) * p.L * cm * 2ULL);
      const uint64_t out_b = bg_align256(static_cast<uint64_t>(r_chunk) * p.L * p.C_z * 2ULL);
      bf* y_n = reinterpret_cast<bf*>(tmp_base);
      bf* p_buf = reinterpret_cast<bf*>(tmp_base + yn_b);
      bf* g_buf = reinterpret_cast<bf*>(tmp_base + yn_b + out_b);

      for (uint32_t i0 = 0u; i0 < p.L; i0 += r_chunk) {
        const uint32_t nr = std::min<uint32_t>(r_chunk, p.L - i0);
        const uint64_t np = static_cast<uint64_t>(nr) * p.L;
        const uint64_t p_off = static_cast<uint64_t>(i0) * p.L;
        const dim3 blk(32u, 8u, 1u);
        const dim3 grd(static_cast<unsigned>((np + 63ULL) / 64ULL),
                       static_cast<unsigned>((cm + 31u) / 32u), 1u);
        bg_transpose_cll_to_llc_chunk_kernel<<<grd, blk, 0, stream>>>(
            t_cll, y_n, p_off, np, L2, cm);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

        int32_t rc = pf_norm_rows_launch(
            y_n, y_n, nullptr, np, cm,
            p.norm_kind, p.has_scale, p.has_offset, p.ln_out_s, p.ln_out_b, p.eps_out, stream);
        if (rc != AFM_PF_OK) return rc;

        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(np), static_cast<int>(p.C_z), static_cast<int>(cm),
            y_n, static_cast<int>(cm), wp_out, static_cast<int>(cm),
            p_buf, static_cast<int>(p.C_z));
        if (rc != AFM_PF_OK) return rc;

        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(np), static_cast<int>(p.C_z), static_cast<int>(cm),
            y_n, static_cast<int>(cm), wg_out, static_cast<int>(cm),
            g_buf, static_cast<int>(p.C_z));
        if (rc != AFM_PF_OK) return rc;

        bg_out_gate_res_kernel<<<bg_grid_256(np * p.C_z), 256, 0, stream>>>(
            zi + p_off * p.C_z, p_buf, g_buf, p.b_p_out, p.b_g_out,
            zo + p_off * p.C_z, np, p.C_z, p.add_residual);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
    }

    if (p.has_post_ln) {
      const int32_t rc = pf_norm_rows_launch(
          zo, zo, nullptr, L2, p.C_z,
          p.norm_kind, p.has_scale, p.has_offset, p.ln_post_s, p.ln_post_b, p.eps_post, stream);
      if (rc != AFM_PF_OK) return rc;
    }
  }
  return AFM_PF_OK;
}

int32_t pf_boltzgen_s_to_z_add_launch(
    const PfBoltzGenSToZParams& p,
    const void* s_in,
    const void* z_in,
    void* z_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.L == 0u || p.C_s == 0u || p.C_z == 0u) return AFM_PF_OK;
  if (!s_in || !z_out || (p.add_residual && !z_in)) return AFM_PF_ERR_INVALID_ARG;
  const bf* w1 = static_cast<const bf*>(p.w_12 ? p.w_12 : p.w_1);
  const bf* w2 = p.w_12
                     ? (static_cast<const bf*>(p.w_12) + static_cast<uint64_t>(p.C_z) * p.C_s)
                     : static_cast<const bf*>(p.w_2);
  if (!w1 || !w2) return AFM_PF_ERR_INVALID_ARG;

  const uint64_t need = pf_boltzgen_s_to_z_scratch_bytes(p.B, p.L, p.C_z);
  if (!scratch || scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t BL = static_cast<uint64_t>(p.B) * p.L;
  const uint64_t half_b = bg_align256(BL * p.C_z * 2ULL);
  auto* ws = static_cast<uint8_t*>(scratch);
  bf* a_buf = reinterpret_cast<bf*>(ws);
  bf* b_buf = reinterpret_cast<bf*>(ws + half_b);

  const bool fused_w = (p.w_12 != nullptr) ||
                       (w2 == w1 + static_cast<uint64_t>(p.C_z) * p.C_s);
  if (fused_w) {
    const int32_t rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(BL), static_cast<int>(2u * p.C_z), static_cast<int>(p.C_s),
        s_in, static_cast<int>(p.C_s), w1, static_cast<int>(p.C_s),
        a_buf, static_cast<int>(2u * p.C_z));
    if (rc != AFM_PF_OK) return rc;
    b_buf = a_buf;
  } else {
    int32_t rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(BL), static_cast<int>(p.C_z), static_cast<int>(p.C_s),
        s_in, static_cast<int>(p.C_s), w1, static_cast<int>(p.C_s),
        a_buf, static_cast<int>(p.C_z));
    if (rc != AFM_PF_OK) return rc;
    rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(BL), static_cast<int>(p.C_z), static_cast<int>(p.C_s),
        s_in, static_cast<int>(p.C_s), w2, static_cast<int>(p.C_s),
        b_buf, static_cast<int>(p.C_z));
    if (rc != AFM_PF_OK) return rc;
  }

  const uint64_t total = static_cast<uint64_t>(p.B) * p.L * p.L * p.C_z;
  const bool use_vec = ((p.C_z & 7u) == 0u) && bg_aligned16(a_buf) && bg_aligned16(b_buf) &&
                       bg_aligned16(z_out) && (!p.add_residual || bg_aligned16(z_in));
  if (use_vec) {
    bg_s_to_z_outer_add_vec_kernel<<<bg_grid_256(total >> 3), 256, 0, stream>>>(
        static_cast<const bf*>(z_in), a_buf, b_buf, p.b_1, p.b_2,
        static_cast<bf*>(z_out), p.B, p.L, p.C_z, p.add_residual, fused_w ? 1u : 0u);
  } else {
    bg_s_to_z_outer_add_scalar_kernel<<<bg_grid_256(total), 256, 0, stream>>>(
        static_cast<const bf*>(z_in), a_buf, b_buf, p.b_1, p.b_2,
        static_cast<bf*>(z_out), p.B, p.L, p.C_z, p.add_residual, fused_w ? 1u : 0u);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_boltzgen_qk_norm_packed_qkvg_launch(
    const PfBoltzGenQkNormParams& p,
    void* qkvg_inplace,
    cudaStream_t stream) noexcept {
  if (p.num_tokens == 0ULL || p.H == 0u || p.D == 0u) return AFM_PF_OK;
  if (!qkvg_inplace) return AFM_PF_ERR_INVALID_ARG;
  const uint64_t total_items = 2ULL * p.num_tokens * p.H;
  const unsigned grid = static_cast<unsigned>((total_items + 3ULL) / 4ULL);
  bg_qk_norm_packed_qkvg_kernel<<<grid, 128, 0, stream>>>(
      static_cast<bf*>(qkvg_inplace), p.q_norm_s, p.q_norm_b, p.k_norm_s, p.k_norm_b,
      p.num_tokens, p.H, p.D, p.eps);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_boltzgen_miniformer_layer_fwd_launch(
    const PfBoltzGenMiniformerLayerParams& p,
    const void* s_in,
    const void* z_in,
    void* s_out,
    void* z_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.L == 0u || p.C_z == 0u) return AFM_PF_OK;
  if (!z_in || !z_out) return AFM_PF_ERR_INVALID_ARG;
  if (p.has_single && (!s_in || !s_out || p.C_s == 0u)) return AFM_PF_ERR_INVALID_ARG;

  const void* z_cur = z_in;

  // 1) Optional s_to_z outer sum: z = z + s_to_z_1(s)[:, :, None] + s_to_z_2(s)[:, None, :].
  if (p.has_single && p.has_s_to_z) {
    PfBoltzGenSToZParams s2z = p.s_to_z;
    s2z.B = p.B;
    s2z.L = p.L;
    s2z.C_s = p.C_s;
    s2z.C_z = p.C_z;
    s2z.add_residual = 1u;
    const int32_t rc = pf_boltzgen_s_to_z_add_launch(
        s2z, s_in, z_cur, z_out, scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    z_cur = z_out;
  }

  // 2) Bidirectional MiniTriangularUpdate + residual: z = z + triangular(z, mask=pair_mask).
  {
    PfBoltzGenMiniTriMulParams mtm = p.mini_trimul;
    mtm.B = p.B;
    mtm.L = p.L;
    mtm.C_z = p.C_z;
    mtm.add_residual = 1u;
    mtm.has_post_ln = 0u;
    mtm.batched_masks = p.batched_masks;
    // Upstream miniformer.py:119-126 masks triangle multiplication with pair_mask only.
    const int32_t rc = pf_boltzgen_mini_trimul_fwd_launch(
        mtm, z_cur, z_out, nullptr, pair_mask_2d,
        scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    z_cur = z_out;
  }

  // 3) Pair Transition (SwiGLU, H = 4*C_z) + residual: z = z + transition_z(z).
  {
    PfTransParams tz = p.trans_z;
    tz.num_tokens = static_cast<uint64_t>(p.B) * p.L * p.L;
    tz.C = p.C_z;
    const int32_t rc = pf_trans_fwd_launch(
        tz, z_cur, nullptr, z_out, nullptr,
        scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
  }

  if (p.has_single) {
    // 4) Sequence stack: pre_norm_s + AttentionPairBias -> Transition_s -> optional s_post_norm.
    const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
    PfSingleApbParams ap = p.apb;
    ap.B = 1u;  // Run per-batch so each batch item uses its own updated z[b].
    ap.L = p.L;
    ap.C_s = p.C_s;
    ap.C_z = p.C_z;
    for (uint32_t b = 0u; b < p.B; ++b) {
      const bf* si_b = static_cast<const bf*>(s_in) + static_cast<uint64_t>(b) * p.L * p.C_s;
      bf* so_b = static_cast<bf*>(s_out) + static_cast<uint64_t>(b) * p.L * p.C_s;
      const bf* z_b = static_cast<const bf*>(z_out) + static_cast<uint64_t>(b) * L2 * p.C_z;
      const uint8_t* sm_b =
          (seq_mask_u8 && p.batched_masks) ? (seq_mask_u8 + static_cast<uint64_t>(b) * p.L) : seq_mask_u8;
      const uint8_t* pm_b =
          (pair_mask_2d && p.batched_masks) ? (pair_mask_2d + static_cast<uint64_t>(b) * L2) : pair_mask_2d;
      const int32_t rc = pf_single_apb_fwd_launch(
          ap, si_b, nullptr, z_b, nullptr, so_b, sm_b, pm_b,
          nullptr, nullptr, nullptr, nullptr, nullptr,
          scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
      if (rc != AFM_PF_OK) return rc;
    }

    PfTransParams ts = p.trans_s;
    ts.num_tokens = static_cast<uint64_t>(p.B) * p.L;
    ts.C = p.C_s;
    int32_t rc = pf_trans_fwd_launch(
        ts, s_out, nullptr, s_out, nullptr,
        scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;

    if (p.has_s_post_norm) {
      rc = pf_norm_rows_launch(
          s_out, s_out, nullptr, static_cast<uint64_t>(p.B) * p.L, p.C_s,
          AFM_PF_NORM_LN, 1u, 1u, p.s_post_ln_s, p.s_post_ln_b, p.eps_post_s, stream);
      if (rc != AFM_PF_OK) return rc;
    }
  } else if (p.has_z_post_norm) {
    // MiniformerNoSeqLayer: optional z_post_norm(z).
    const int32_t rc = pf_norm_rows_launch(
        z_out, z_out, nullptr, static_cast<uint64_t>(p.B) * p.L * p.L, p.C_z,
        AFM_PF_NORM_LN, 1u, 1u, p.z_post_ln_s, p.z_post_ln_b, p.eps_post_z, stream);
    if (rc != AFM_PF_OK) return rc;
  }

  return AFM_PF_OK;
}

int32_t pf_boltzgen_miniformer_stack_fwd_launch(
    const PfBoltzGenMiniformerLayerParams* layers,
    uint32_t num_blocks,
    const void* s_in,
    const void* z_in,
    void* s_out,
    void* z_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (num_blocks == 0u) return AFM_PF_OK;
  if (!layers) return AFM_PF_ERR_INVALID_ARG;
  for (uint32_t i = 0u; i < num_blocks; ++i) {
    const void* si = (i == 0u) ? s_in : s_out;
    const void* zi = (i == 0u) ? z_in : z_out;
    const int32_t rc = pf_boltzgen_miniformer_layer_fwd_launch(
        layers[i], si, zi, s_out, z_out, seq_mask_u8, pair_mask_2d,
        scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
  }
  return AFM_PF_OK;
}

namespace {

// Broadcast-aware AdaLN helpers (used when cond_L > 0 && cond_L < num_tokens).
__global__ void __launch_bounds__(128) bg_norm_rows_bc_bf16_kernel(
    const bf* __restrict__ x_in,
    bf* __restrict__ x_out,
    const float* __restrict__ ln_s,
    uint64_t num_rows,
    uint32_t C,
    float eps) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (row >= num_rows) return;
  const bf* src = x_in + row * C;
  bf* dst = x_out + row * C;
  float sum = 0.0f, sum_sq = 0.0f;
  for (uint32_t c = lane; c < C; c += 32u) {
    const float v = __bfloat162float(src[c]);
    sum += v;
    sum_sq = fmaf(v, v, sum_sq);
  }
  sum = bg_warp_sum(sum);
  sum_sq = bg_warp_sum(sum_sq);
  const float inv_c = 1.0f / static_cast<float>(C);
  const float mean = sum * inv_c;
  const float rstd = rsqrtf(fmaxf(sum_sq * inv_c - mean * mean, 0.0f) + eps);
  for (uint32_t c = lane; c < C; c += 32u) {
    float y = (__bfloat162float(src[c]) - mean) * rstd;
    if (ln_s) y *= ln_s[c];
    dst[c] = __float2bfloat16_rn(y);
  }
}

__global__ void __launch_bounds__(256) bg_adaln_modulate_bc_bf16_kernel(
    bf* a_hat_inplace,
    const bf* __restrict__ scale_ptr,
    const bf* __restrict__ bias_ptr,
    const float* __restrict__ b_scale,
    uint64_t num_tokens,
    uint32_t C_a,
    uint64_t sb_stride,
    uint64_t cond_L,
    uint64_t cond_off) {
  const uint64_t total = num_tokens * C_a;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / C_a;
    const uint32_t c = static_cast<uint32_t>(idx - t * C_a);
    const uint64_t ct = (cond_L > 0ULL) ? ((t + cond_off) % cond_L) : t;
    const uint64_t off = ct * sb_stride + c;
    const float g = bg_sigmoid_f32(__bfloat162float(scale_ptr[off]) + (b_scale ? b_scale[c] : 0.0f));
    const float a = __bfloat162float(a_hat_inplace[idx]);
    const float b = __bfloat162float(bias_ptr[off]);
    a_hat_inplace[idx] = __float2bfloat16_rn(fmaf(g, a, b));
  }
}

__global__ void __launch_bounds__(256) bg_gated_res_no_post_ln_bc_bf16_kernel(
    const bf* res_in,
    const bf* __restrict__ y_lin,
    const bf* __restrict__ og_logits,
    const float* __restrict__ og_b,
    bf* a_out,
    uint64_t num_tokens,
    uint32_t C_a,
    uint64_t cond_L,
    uint64_t cond_off) {
  const uint64_t total = num_tokens * C_a;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / C_a;
    const uint32_t c = static_cast<uint32_t>(idx - t * C_a);
    const uint64_t ct = (cond_L > 0ULL) ? ((t + cond_off) % cond_L) : t;
    const float og = bg_sigmoid_f32(
        __bfloat162float(og_logits[ct * C_a + c]) + (og_b ? og_b[c] : 0.0f));
    const float r = res_in ? __bfloat162float(res_in[idx]) : 0.0f;
    a_out[idx] = __float2bfloat16_rn(fmaf(og, __bfloat162float(y_lin[idx]), r));
  }
}

__global__ void __launch_bounds__(128) bg_gated_res_post_ln_bc_bf16_kernel(
    const bf* res_in,
    const bf* __restrict__ y_lin,
    const bf* __restrict__ og_logits,
    const float* __restrict__ og_b,
    const float* __restrict__ post_ln_s,
    const float* __restrict__ post_ln_b,
    bf* a_out,
    uint64_t num_tokens,
    uint32_t C_a,
    uint64_t cond_L,
    uint64_t cond_off,
    float eps_post) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t t = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (t >= num_tokens) return;
  const uint64_t ct = (cond_L > 0ULL) ? ((t + cond_off) % cond_L) : t;
  const uint64_t base = t * C_a;
  const uint64_t obase = ct * C_a;
  float sum = 0.0f, sum_sq = 0.0f;
  for (uint32_t c = lane; c < C_a; c += 32u) {
    const float og = bg_sigmoid_f32(
        __bfloat162float(og_logits[obase + c]) + (og_b ? og_b[c] : 0.0f));
    const float r = res_in ? __bfloat162float(res_in[base + c]) : 0.0f;
    const float y = fmaf(og, __bfloat162float(y_lin[base + c]), r);
    sum += y;
    sum_sq = fmaf(y, y, sum_sq);
  }
  sum = bg_warp_sum(sum);
  sum_sq = bg_warp_sum(sum_sq);
  const float inv_c = 1.0f / static_cast<float>(C_a);
  const float mean = sum * inv_c;
  const float rstd = rsqrtf(fmaxf(sum_sq * inv_c - mean * mean, 0.0f) + eps_post);
  for (uint32_t c = lane; c < C_a; c += 32u) {
    const float og = bg_sigmoid_f32(
        __bfloat162float(og_logits[obase + c]) + (og_b ? og_b[c] : 0.0f));
    const float r = res_in ? __bfloat162float(res_in[base + c]) : 0.0f;
    const float y = fmaf(og, __bfloat162float(y_lin[base + c]), r);
    float yn = (y - mean) * rstd;
    if (post_ln_s) yn *= post_ln_s[c];
    if (post_ln_b) yn += post_ln_b[c];
    a_out[base + c] = __float2bfloat16_rn(yn);
  }
}

// Strict FP32 ConditionedTransitionBlock kernels (zero intermediate BF16 rounding!).
__global__ void __launch_bounds__(128) bg_norm_rows_f32_kernel(
    const float* __restrict__ x_in,
    float* __restrict__ x_out,
    const float* __restrict__ ln_s,
    uint64_t num_rows,
    uint32_t C,
    float eps) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (row >= num_rows) return;
  const float* src = x_in + row * C;
  float* dst = x_out + row * C;
  float sum = 0.0f, sum_sq = 0.0f;
  for (uint32_t c = lane; c < C; c += 32u) {
    const float v = src[c];
    sum += v;
    sum_sq = fmaf(v, v, sum_sq);
  }
  sum = bg_warp_sum(sum);
  sum_sq = bg_warp_sum(sum_sq);
  const float inv_c = 1.0f / static_cast<float>(C);
  const float mean = sum * inv_c;
  const float rstd = rsqrtf(fmaxf(sum_sq * inv_c - mean * mean, 0.0f) + eps);
  for (uint32_t c = lane; c < C; c += 32u) {
    float y = (src[c] - mean) * rstd;
    if (ln_s) y *= ln_s[c];
    dst[c] = y;
  }
}

__global__ void __launch_bounds__(256) bg_adaln_modulate_f32_kernel(
    float* a_hat_inplace,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ bias_ptr,
    const float* __restrict__ b_scale,
    uint64_t num_tokens,
    uint32_t C_a,
    uint64_t sb_stride,
    uint64_t cond_L,
    uint64_t cond_off) {
  const uint64_t total = num_tokens * C_a;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / C_a;
    const uint32_t c = static_cast<uint32_t>(idx - t * C_a);
    const uint64_t ct = (cond_L > 0ULL) ? ((t + cond_off) % cond_L) : t;
    const uint64_t off = ct * sb_stride + c;
    const float x = scale_ptr[off] + (b_scale ? b_scale[c] : 0.0f);
    const float g = 1.0f / (1.0f + expf(-x));
    a_hat_inplace[idx] = fmaf(g, a_hat_inplace[idx], bias_ptr[off]);
  }
}

__global__ void __launch_bounds__(256) bg_double_gate_act_f32_kernel(
    const float* __restrict__ ug_ptr,
    const float* __restrict__ v_ptr,
    float* __restrict__ b_out,
    uint64_t num_tokens,
    uint32_t H,
    uint64_t ug_stride,
    uint64_t v_stride) {
  const uint64_t total = num_tokens * H;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / H;
    const uint32_t col = static_cast<uint32_t>(idx - t * H);
    const float u = ug_ptr[t * ug_stride + col];
    const float g = ug_ptr[t * ug_stride + H + col];
    const float v = v_ptr[t * v_stride + col];
    b_out[idx] = (bg_silu_exact_f32(g) * u) * v;
  }
}

__global__ void __launch_bounds__(256) bg_gated_res_no_post_ln_f32_kernel(
    const float* res_in,
    const float* __restrict__ y_lin,
    const float* __restrict__ og_logits,
    const float* __restrict__ og_b,
    float* a_out,
    uint64_t num_tokens,
    uint32_t C_a,
    uint64_t cond_L,
    uint64_t cond_off) {
  const uint64_t total = num_tokens * C_a;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / C_a;
    const uint32_t c = static_cast<uint32_t>(idx - t * C_a);
    const uint64_t ct = (cond_L > 0ULL) ? ((t + cond_off) % cond_L) : t;
    const float gx = og_logits[ct * C_a + c] + (og_b ? og_b[c] : 0.0f);
    const float og = 1.0f / (1.0f + expf(-gx));
    const float r = res_in ? res_in[idx] : 0.0f;
    a_out[idx] = fmaf(og, y_lin[idx], r);
  }
}

__global__ void __launch_bounds__(128) bg_gated_res_post_ln_f32_kernel(
    const float* res_in,
    const float* __restrict__ y_lin,
    const float* __restrict__ og_logits,
    const float* __restrict__ og_b,
    const float* __restrict__ post_ln_s,
    const float* __restrict__ post_ln_b,
    float* a_out,
    uint64_t num_tokens,
    uint32_t C_a,
    uint64_t cond_L,
    uint64_t cond_off,
    float eps_post) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t t = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (t >= num_tokens) return;
  const uint64_t ct = (cond_L > 0ULL) ? ((t + cond_off) % cond_L) : t;
  const uint64_t base = t * C_a;
  const uint64_t obase = ct * C_a;
  float sum = 0.0f, sum_sq = 0.0f;
  for (uint32_t c = lane; c < C_a; c += 32u) {
    const float gx = og_logits[obase + c] + (og_b ? og_b[c] : 0.0f);
    const float og = 1.0f / (1.0f + expf(-gx));
    const float r = res_in ? res_in[base + c] : 0.0f;
    const float y = fmaf(og, y_lin[base + c], r);
    sum += y;
    sum_sq = fmaf(y, y, sum_sq);
  }
  sum = bg_warp_sum(sum);
  sum_sq = bg_warp_sum(sum_sq);
  const float inv_c = 1.0f / static_cast<float>(C_a);
  const float mean = sum * inv_c;
  const float rstd = rsqrtf(fmaxf(sum_sq * inv_c - mean * mean, 0.0f) + eps_post);
  for (uint32_t c = lane; c < C_a; c += 32u) {
    const float gx = og_logits[obase + c] + (og_b ? og_b[c] : 0.0f);
    const float og = 1.0f / (1.0f + expf(-gx));
    const float r = res_in ? res_in[base + c] : 0.0f;
    const float y = fmaf(og, y_lin[base + c], r);
    float yn = (y - mean) * rstd;
    if (post_ln_s) yn *= post_ln_s[c];
    if (post_ln_b) yn += post_ln_b[c];
    a_out[base + c] = yn;
  }
}

inline int32_t bg_rm_gemm_nt_f32_pedantic(
    cublasHandle_t h, int M, int N, int K,
    const float* A, int lda, const float* B, int ldb, float* C, int ldc) noexcept {
  if (M <= 0 || N <= 0 || K <= 0) return AFM_PF_OK;
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasGemmEx(
      h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
      &alpha, B, CUDA_R_32F, ldb, A, CUDA_R_32F, lda,
      &beta, C, CUDA_R_32F, ldc,
      CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
  if (st != CUBLAS_STATUS_SUCCESS) {
    st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
        &alpha, B, CUDA_R_32F, ldb, A, CUDA_R_32F, lda,
        &beta, C, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  }
  return (st == CUBLAS_STATUS_SUCCESS) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

}  // namespace

int32_t pf_boltzgen_try_downproj_gated_res_tc_launch(
    const void* act,
    const void* w_down,
    const void* residual,
    const void* og_logits,
    const float* og_bias,
    void* out,
    uint64_t rows,
    uint32_t F,
    uint32_t C,
    uint32_t sm_count,
    cudaStream_t stream) noexcept {
  if (!act || !w_down || !og_logits || !out) return AFM_PF_ERR_INVALID_ARG;
  if (rows == 0ULL || F == 0u || C == 0u) return AFM_PF_OK;
  const bool launched = try_launch_bg_downproj_gated_res_tc(
      static_cast<const bf*>(act),
      static_cast<const bf*>(w_down),
      static_cast<const bf*>(residual),
      static_cast<const bf*>(og_logits),
      og_bias,
      static_cast<bf*>(out),
      rows, F, C, sm_count, stream);
  if (!launched) return AFM_PF_ERR_UNSUPPORTED;
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_boltzgen_cond_trans_f32_fwd_launch(
    const PfBoltzGenCondTransParams& p,
    const void* a_in,
    const void* s_cond,
    const void* res_in,
    void* a_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.num_tokens == 0ULL || p.C_a == 0u || p.H == 0u) return AFM_PF_OK;
  const uint32_t C_a = p.C_a;
  const uint32_t C_cond = (p.C_cond > 0u) ? p.C_cond : C_a;
  const uint32_t H = p.H;
  if (!a_in || !s_cond || !a_out || !p.w_ba || !p.og_w) return AFM_PF_ERR_INVALID_ARG;

  const auto* w_scale = static_cast<const float*>(p.w_adaln_sb ? p.w_adaln_sb : p.adaln_scale_w);
  const auto* w_bias = p.w_adaln_sb
                           ? (w_scale + static_cast<uint64_t>(C_a) * C_cond)
                           : static_cast<const float*>(p.adaln_bias_w);
  const auto* w_u = static_cast<const float*>(p.w_ugv ? p.w_ugv : p.w_swish);
  const auto* w_g = w_u ? (w_u + static_cast<uint64_t>(H) * C_a) : nullptr;
  const auto* w_v = p.w_ugv
                        ? (w_u + 2ULL * static_cast<uint64_t>(H) * C_a)
                        : static_cast<const float*>(p.w_ab);
  if (!w_scale || !w_bias || !w_u || !w_g || !w_v) return AFM_PF_ERR_INVALID_ARG;

  const uint64_t need = pf_boltzgen_cond_trans_f32_scratch_bytes(p.num_tokens, C_a, C_cond, H);
  if (!scratch || scratch_bytes < need) return AFM_PF_ERR_OOM;

  const uint64_t T_max = std::min<uint64_t>(p.num_tokens, kBgCondTransF32ChunkTokens);
  const uint64_t ca_b = bg_align256(T_max * C_a * 4ULL);
  const uint64_t cc_b = bg_align256(T_max * C_cond * 4ULL);
  const uint64_t h_b = bg_align256(T_max * H * 4ULL);

  auto* ws = static_cast<uint8_t*>(scratch);
  auto* a_hat = reinterpret_cast<float*>(ws); ws += ca_b;
  auto* s_hat = reinterpret_cast<float*>(ws); ws += cc_b;
  auto* s_scale = reinterpret_cast<float*>(ws); ws += ca_b;
  auto* s_bias = reinterpret_cast<float*>(ws); ws += ca_b;
  auto* og_buf = reinterpret_cast<float*>(ws); ws += ca_b;
  auto* down_buf = reinterpret_cast<float*>(ws); ws += ca_b;
  auto* res_stage = reinterpret_cast<float*>(ws); ws += ca_b;
  auto* ugv_buf = reinterpret_cast<float*>(ws);
  auto* v_sep = reinterpret_cast<float*>(ws + 2ULL * h_b);
  ws += 3ULL * h_b;
  auto* b_act = reinterpret_cast<float*>(ws);

  const bool sb_contig = (p.w_adaln_sb != nullptr) ||
                         (w_bias == w_scale + static_cast<uint64_t>(C_a) * C_cond);
  const bool ugv_contig = (p.w_ugv != nullptr) ||
                          (w_v == w_u + 2ULL * static_cast<uint64_t>(H) * C_a);
  const bool bcast = (p.cond_L > 0ULL) && (p.cond_L < p.num_tokens);

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const auto* a_in_f = static_cast<const float*>(a_in);
  const auto* s_cond_f = static_cast<const float*>(s_cond);
  const auto* res_in_f = static_cast<const float*>(res_in);
  auto* a_out_f = static_cast<float*>(a_out);

  for (uint64_t t0 = 0ULL; t0 < p.num_tokens; t0 += T_max) {
    const uint64_t T = std::min<uint64_t>(T_max, p.num_tokens - t0);
    const uint64_t eff_cond_L = (bcast && p.cond_L <= T_max) ? p.cond_L : 0ULL;
    const uint64_t cond_off = eff_cond_L ? (t0 % eff_cond_L) : 0ULL;
    const uint64_t sc_rows_use = eff_cond_L ? p.cond_L : T;
    const float* ac = a_in_f + t0 * C_a;
    const float* sc_chunk = eff_cond_L ? s_cond_f : (s_cond_f + (bcast ? (t0 % p.cond_L) : t0) * C_cond);
    const float* rc_in = res_in_f ? (res_in_f + t0 * C_a) : nullptr;
    float* ao = a_out_f + t0 * C_a;

    const float* rc_safe = rc_in;
    if (rc_in && (ao >= rc_in && ao < rc_in + T * C_a)) {
      if (cudaMemcpyAsync(res_stage, rc_in, static_cast<size_t>(T * C_a * 4ULL),
                          cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
      rc_safe = res_stage;
    }

    bg_norm_rows_f32_kernel<<<static_cast<unsigned>((T + 3ULL) / 4ULL), 128u, 0, stream>>>(
        ac, a_hat, nullptr, T, C_a, p.eps_a);
    if (bcast && !eff_cond_L) {
      for (uint64_t ti = 0ULL; ti < T; ++ti) {
        const float* sr = s_cond_f + ((t0 + ti) % p.cond_L) * C_cond;
        bg_norm_rows_f32_kernel<<<1u, 128u, 0, stream>>>(sr, s_hat + ti * C_cond, p.adaln_s_ln_s, 1ULL, C_cond, p.eps_s);
      }
    } else {
      bg_norm_rows_f32_kernel<<<static_cast<unsigned>((sc_rows_use + 3ULL) / 4ULL), 128u, 0, stream>>>(
          sc_chunk, s_hat, p.adaln_s_ln_s, sc_rows_use, C_cond, p.eps_s);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    int32_t rc = AFM_PF_OK;
    if (sb_contig && C_a <= H) {
      rc = bg_rm_gemm_nt_f32_pedantic(
          h, static_cast<int>(sc_rows_use), static_cast<int>(2u * C_a), static_cast<int>(C_cond),
          s_hat, static_cast<int>(C_cond), w_scale, static_cast<int>(C_cond),
          ugv_buf, static_cast<int>(2u * C_a));
      if (rc != AFM_PF_OK) return rc;
      bg_adaln_modulate_f32_kernel<<<bg_grid_256(T * C_a), 256u, 0, stream>>>(
          a_hat, ugv_buf, ugv_buf + C_a, p.adaln_scale_b, T, C_a, 2ULL * C_a, eff_cond_L, cond_off);
    } else {
      rc = bg_rm_gemm_nt_f32_pedantic(
          h, static_cast<int>(sc_rows_use), static_cast<int>(C_a), static_cast<int>(C_cond),
          s_hat, static_cast<int>(C_cond), w_scale, static_cast<int>(C_cond),
          s_scale, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
      rc = bg_rm_gemm_nt_f32_pedantic(
          h, static_cast<int>(sc_rows_use), static_cast<int>(C_a), static_cast<int>(C_cond),
          s_hat, static_cast<int>(C_cond), w_bias, static_cast<int>(C_cond),
          s_bias, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
      bg_adaln_modulate_f32_kernel<<<bg_grid_256(T * C_a), 256u, 0, stream>>>(
          a_hat, s_scale, s_bias, p.adaln_scale_b, T, C_a, static_cast<uint64_t>(C_a), eff_cond_L, cond_off);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    const float* v_act_ptr = nullptr;
    uint64_t ug_stride = 0ULL;
    uint64_t v_stride = 0ULL;
    if (ugv_contig) {
      rc = bg_rm_gemm_nt_f32_pedantic(
          h, static_cast<int>(T), static_cast<int>(3u * H), static_cast<int>(C_a),
          a_hat, static_cast<int>(C_a), w_u, static_cast<int>(C_a),
          ugv_buf, static_cast<int>(3u * H));
      if (rc != AFM_PF_OK) return rc;
      v_act_ptr = ugv_buf + 2ULL * H;
      ug_stride = 3ULL * H;
      v_stride = 3ULL * H;
    } else {
      rc = bg_rm_gemm_nt_f32_pedantic(
          h, static_cast<int>(T), static_cast<int>(2u * H), static_cast<int>(C_a),
          a_hat, static_cast<int>(C_a), w_u, static_cast<int>(C_a),
          ugv_buf, static_cast<int>(2u * H));
      if (rc != AFM_PF_OK) return rc;
      rc = bg_rm_gemm_nt_f32_pedantic(
          h, static_cast<int>(T), static_cast<int>(H), static_cast<int>(C_a),
          a_hat, static_cast<int>(C_a), w_v, static_cast<int>(C_a),
          v_sep, static_cast<int>(H));
      if (rc != AFM_PF_OK) return rc;
      v_act_ptr = v_sep;
      ug_stride = 2ULL * H;
      v_stride = static_cast<uint64_t>(H);
    }

    bg_double_gate_act_f32_kernel<<<bg_grid_256(T * H), 256u, 0, stream>>>(
        ugv_buf, v_act_ptr, b_act, T, H, ug_stride, v_stride);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    rc = bg_rm_gemm_nt_f32_pedantic(
        h, static_cast<int>(T), static_cast<int>(C_a), static_cast<int>(H),
        b_act, static_cast<int>(H), static_cast<const float*>(p.w_ba), static_cast<int>(H),
        down_buf, static_cast<int>(C_a));
    if (rc != AFM_PF_OK) return rc;
    if (bcast && !eff_cond_L) {
      for (uint64_t ti = 0ULL; ti < T; ++ti) {
        const float* sr = s_cond_f + ((t0 + ti) % p.cond_L) * C_cond;
        rc = bg_rm_gemm_nt_f32_pedantic(
            h, 1, static_cast<int>(C_a), static_cast<int>(C_cond),
            sr, static_cast<int>(C_cond), static_cast<const float*>(p.og_w), static_cast<int>(C_cond),
            og_buf + ti * C_a, static_cast<int>(C_a));
        if (rc != AFM_PF_OK) return rc;
      }
    } else {
      rc = bg_rm_gemm_nt_f32_pedantic(
          h, static_cast<int>(sc_rows_use), static_cast<int>(C_a), static_cast<int>(C_cond),
          sc_chunk, static_cast<int>(C_cond), static_cast<const float*>(p.og_w), static_cast<int>(C_cond),
          og_buf, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
    }

    if (p.has_post_ln) {
      bg_gated_res_post_ln_f32_kernel<<<static_cast<unsigned>((T + 3ULL) / 4ULL), 128u, 0, stream>>>(
          rc_safe, down_buf, og_buf, p.og_b, p.post_ln_s, p.post_ln_b, ao, T, C_a, eff_cond_L, cond_off, p.eps_post);
    } else {
      bg_gated_res_no_post_ln_f32_kernel<<<bg_grid_256(T * C_a), 256u, 0, stream>>>(
          rc_safe, down_buf, og_buf, p.og_b, ao, T, C_a, eff_cond_L, cond_off);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
}

int32_t pf_boltzgen_cond_trans_fwd_launch(
    const PfBoltzGenCondTransParams& p,
    const void* a_in,
    const void* s_cond,
    const void* res_in,
    void* a_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.num_tokens == 0ULL || p.C_a == 0u || p.H == 0u) return AFM_PF_OK;
  const uint32_t C_a = p.C_a;
  const uint32_t C_cond = (p.C_cond > 0u) ? p.C_cond : C_a;
  const uint32_t H = p.H;
  if (!a_in || !s_cond || !a_out || !p.w_ba || !p.og_w) return AFM_PF_ERR_INVALID_ARG;

  const bf* w_scale = static_cast<const bf*>(p.w_adaln_sb ? p.w_adaln_sb : p.adaln_scale_w);
  const bf* w_bias = p.w_adaln_sb
                         ? (w_scale + static_cast<uint64_t>(C_a) * C_cond)
                         : static_cast<const bf*>(p.adaln_bias_w);
  const bf* w_u = static_cast<const bf*>(p.w_ugv ? p.w_ugv : p.w_swish);
  const bf* w_g = w_u ? (w_u + static_cast<uint64_t>(H) * C_a) : nullptr;
  const bf* w_v = p.w_ugv
                      ? (w_u + 2ULL * static_cast<uint64_t>(H) * C_a)
                      : static_cast<const bf*>(p.w_ab);
  if (!w_scale || !w_bias || !w_u || !w_g || !w_v) return AFM_PF_ERR_INVALID_ARG;

  // Fast Path 1: Single-kernel SMEM-resident Tensor-Core C_a == C_cond == 128, H % 32 == 0.
  // Zero scratch bytes, zero cuBLAS calls, ~12x HBM reduction!
  // Handles misaligned (e.g., offset-1 BF16) tensors via unaligned variant with zero scratch.
  const bool is_bcast_cond = (p.cond_L > 0ULL) && (p.cond_L < p.num_tokens);
  if (!is_bcast_cond && C_a == 128u && C_cond == 128u && ((H & 31u) == 0u)) {
    const bool all_aligned16 =
        bg_aligned16(a_in) && bg_aligned16(s_cond) && bg_aligned16(a_out) &&
        (!res_in || bg_aligned16(res_in)) &&
        bg_aligned16(w_scale) && bg_aligned16(w_bias) &&
        bg_aligned16(w_u) && bg_aligned16(w_g) && bg_aligned16(w_v) &&
        bg_aligned16(p.w_ba) && bg_aligned16(p.og_w);
    const unsigned grid = static_cast<unsigned>((p.num_tokens + 31ULL) / 32ULL);
    if (all_aligned16) {
      bg_cond_trans_tc_c128_kernel<<<grid, 128, 0, stream>>>(
          static_cast<const bf*>(a_in),
          static_cast<const bf*>(s_cond),
          static_cast<const bf*>(res_in),
          static_cast<bf*>(a_out),
          p.adaln_s_ln_s,
          w_scale, p.adaln_scale_b, w_bias,
          w_u, w_g, w_v,
          static_cast<const bf*>(p.w_ba),
          static_cast<const bf*>(p.og_w),
          p.og_b,
          p.post_ln_s, p.post_ln_b,
          p.num_tokens, H, p.has_post_ln, p.eps_a, p.eps_s, p.eps_post);
    } else {
      bg_cond_trans_tc_c128_unaligned_kernel<<<grid, 128, 0, stream>>>(
          static_cast<const bf*>(a_in),
          static_cast<const bf*>(s_cond),
          static_cast<const bf*>(res_in),
          static_cast<bf*>(a_out),
          p.adaln_s_ln_s,
          w_scale, p.adaln_scale_b, w_bias,
          w_u, w_g, w_v,
          static_cast<const bf*>(p.w_ba),
          static_cast<const bf*>(p.og_w),
          p.og_b,
          p.post_ln_s, p.post_ln_b,
          p.num_tokens, H, p.has_post_ln, p.eps_a, p.eps_s, p.eps_post);
    }
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  // Fast Path 2: General fused cuBLAS Tensor-Core + vectorized uint4 path (C_a in {384, 768}, etc.).
  const uint64_t T_max = std::min<uint64_t>(p.num_tokens, kBgCondTransChunkTokens);
  const uint64_t ca_b = bg_align256(T_max * C_a * 2ULL);
  const uint64_t cc_b = bg_align256(T_max * C_cond * 2ULL);
  const uint64_t h_b = bg_align256(T_max * H * 2ULL);
  const uint64_t need = 3ULL * ca_b + cc_b + 4ULL * h_b;
  if (!scratch || scratch_bytes < need) return AFM_PF_ERR_OOM;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* a_hat = reinterpret_cast<bf*>(ws);
  ws += ca_b;
  bf* s_hat = reinterpret_cast<bf*>(ws);
  ws += cc_b;
  bf* sb_buf = reinterpret_cast<bf*>(ws);       // [2*ca_b]: AdaLN scale+bias, then reused for og_logits!
  bf* bias_sep = reinterpret_cast<bf*>(ws + ca_b);
  ws += 2ULL * ca_b;
  bf* ugv_buf = reinterpret_cast<bf*>(ws);      // [3*h_b]: fused [T, 3*H] OR split ug [2*h_b] + v [h_b]
  bf* v_sep = reinterpret_cast<bf*>(ws + 2ULL * h_b);
  ws += 3ULL * h_b;
  bf* b_act = reinterpret_cast<bf*>(ws);        // [h_b]: double-gated hidden [T, H]

  const bool sb_contig = (p.w_adaln_sb != nullptr) ||
                         (w_bias == w_scale + static_cast<uint64_t>(C_a) * C_cond);
  const bool ugv_contig = (p.w_ugv != nullptr) ||
                          (w_v == w_u + 2ULL * static_cast<uint64_t>(H) * C_a);

  for (uint64_t t0 = 0ULL; t0 < p.num_tokens; t0 += T_max) {
    const uint64_t T = std::min<uint64_t>(T_max, p.num_tokens - t0);
    const uint64_t eff_cond_L = (is_bcast_cond && p.cond_L <= T_max) ? p.cond_L : 0ULL;
    const uint64_t cond_off = eff_cond_L ? (t0 % eff_cond_L) : 0ULL;
    const uint64_t s_rows = eff_cond_L ? p.cond_L : T;
    const bf* ac = static_cast<const bf*>(a_in) + t0 * C_a;
    const bf* sc = eff_cond_L ? static_cast<const bf*>(s_cond)
                              : (static_cast<const bf*>(s_cond) + t0 * C_cond);
    const bf* rc_in = res_in ? (static_cast<const bf*>(res_in) + t0 * C_a) : nullptr;
    bf* ao = static_cast<bf*>(a_out) + t0 * C_a;

    // 1) Fused dual LayerNorm: a_hat = LN_no_affine(ac), s_hat = LN_no_offset(sc).
    if (eff_cond_L > 0ULL) {
      bg_norm_rows_bc_bf16_kernel<<<static_cast<unsigned>((T + 3ULL) / 4ULL), 128u, 0, stream>>>(
          ac, a_hat, nullptr, T, C_a, p.eps_a);
      bg_norm_rows_bc_bf16_kernel<<<static_cast<unsigned>((s_rows + 3ULL) / 4ULL), 128u, 0, stream>>>(
          sc, s_hat, p.adaln_s_ln_s, s_rows, C_cond, p.eps_s);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else if (is_bcast_cond) {
      bg_norm_rows_bc_bf16_kernel<<<static_cast<unsigned>((T + 3ULL) / 4ULL), 128u, 0, stream>>>(
          ac, a_hat, nullptr, T, C_a, p.eps_a);
      for (uint64_t ti = 0ULL; ti < T; ++ti) {
        const bf* sr = static_cast<const bf*>(s_cond) + ((t0 + ti) % p.cond_L) * C_cond;
        bg_norm_rows_bc_bf16_kernel<<<1u, 128u, 0, stream>>>(
            sr, s_hat + ti * C_cond, p.adaln_s_ln_s, 1ULL, C_cond, p.eps_s);
      }
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      const unsigned grid = static_cast<unsigned>((2ULL * T + 3ULL) / 4ULL);
      if (C_a <= 1024u && C_cond <= 1024u && ((C_a & 7u) == 0u) && ((C_cond & 7u) == 0u) &&
          bg_aligned16(ac) && bg_aligned16(sc) && bg_aligned16(a_hat) && bg_aligned16(s_hat)) {
        bg_adaln_dual_norm_vec_kernel<<<grid, 128, 0, stream>>>(
            ac, sc, a_hat, s_hat, p.adaln_s_ln_s, T, C_a, C_cond, p.eps_a, p.eps_s);
      } else {
        bg_adaln_dual_norm_kernel<<<grid, 128, 0, stream>>>(
            ac, sc, a_hat, s_hat, p.adaln_s_ln_s, T, C_a, C_cond, p.eps_a, p.eps_s);
      }
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }

    // 2) AdaLN scale & bias projections (1 fused GEMM when contiguous, else 2 GEMMs).
    int32_t rc = AFM_PF_OK;
    if (sb_contig) {
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(s_rows), static_cast<int>(2u * C_a), static_cast<int>(C_cond),
          s_hat, static_cast<int>(C_cond), w_scale, static_cast<int>(C_cond),
          sb_buf, static_cast<int>(2u * C_a));
      if (rc != AFM_PF_OK) return rc;
      if (eff_cond_L > 0ULL) {
        bg_adaln_modulate_bc_bf16_kernel<<<bg_grid_256(T * C_a), 256u, 0, stream>>>(
            a_hat, sb_buf, sb_buf + C_a, p.adaln_scale_b, T, C_a, 2ULL * C_a, eff_cond_L, cond_off);
      } else if (((C_a & 7u) == 0u) && bg_aligned16(a_hat) && bg_aligned16(sb_buf)) {
        bg_adaln_modulate_vec_kernel<<<bg_grid_256((T * C_a) >> 3), 256, 0, stream>>>(
            a_hat, sb_buf, sb_buf + C_a, p.adaln_scale_b, T, C_a, 2ULL * C_a);
      } else {
        bg_adaln_modulate_kernel<<<bg_grid_256(T * C_a), 256, 0, stream>>>(
            a_hat, sb_buf, sb_buf + C_a, p.adaln_scale_b, T, C_a, 2ULL * C_a);
      }
    } else {
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(s_rows), static_cast<int>(C_a), static_cast<int>(C_cond),
          s_hat, static_cast<int>(C_cond), w_scale, static_cast<int>(C_cond),
          sb_buf, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(s_rows), static_cast<int>(C_a), static_cast<int>(C_cond),
          s_hat, static_cast<int>(C_cond), w_bias, static_cast<int>(C_cond),
          bias_sep, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
      if (eff_cond_L > 0ULL) {
        bg_adaln_modulate_bc_bf16_kernel<<<bg_grid_256(T * C_a), 256u, 0, stream>>>(
            a_hat, sb_buf, bias_sep, p.adaln_scale_b, T, C_a, static_cast<uint64_t>(C_a), eff_cond_L, cond_off);
      } else if (((C_a & 7u) == 0u) && bg_aligned16(a_hat) && bg_aligned16(sb_buf) && bg_aligned16(bias_sep)) {
        bg_adaln_modulate_vec_kernel<<<bg_grid_256((T * C_a) >> 3), 256, 0, stream>>>(
            a_hat, sb_buf, bias_sep, p.adaln_scale_b, T, C_a, static_cast<uint64_t>(C_a));
      } else {
        bg_adaln_modulate_kernel<<<bg_grid_256(T * C_a), 256, 0, stream>>>(
            a_hat, sb_buf, bias_sep, p.adaln_scale_b, T, C_a, static_cast<uint64_t>(C_a));
      }
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    // 3) Small-M (T <= 512) fused 32x64x32 TC double-gated projection directly into b_act
    //    (zero [T, 3*H] HBM round-trip!); otherwise fused cuBLAS [3*H, C_a] or split [2*H]+[H].
    int32_t small_m_rc = AFM_PF_ERR_UNSUPPORTED;
    if (T <= static_cast<uint64_t>(kBgSmallMMaxTokens)) {
      small_m_rc = pf_boltzgen_small_m_gated_swiglu_tc_launch(
          a_hat, w_u, w_g, w_v, b_act, T, C_a, H, AFM_PF_SWIGLU_DOUBLE_GATE, stream);
      if (small_m_rc != AFM_PF_OK && small_m_rc != AFM_PF_ERR_UNSUPPORTED) return small_m_rc;
    }
    if (small_m_rc != AFM_PF_OK) {
      const bf* v_act_ptr = nullptr;
      uint64_t ug_stride = 0ULL;
      uint64_t v_stride = 0ULL;
      if (ugv_contig) {
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(T), static_cast<int>(3u * H), static_cast<int>(C_a),
            a_hat, static_cast<int>(C_a), w_u, static_cast<int>(C_a),
            ugv_buf, static_cast<int>(3u * H));
        if (rc != AFM_PF_OK) return rc;
        v_act_ptr = ugv_buf + 2ULL * H;
        ug_stride = 3ULL * H;
        v_stride = 3ULL * H;
      } else {
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(T), static_cast<int>(2u * H), static_cast<int>(C_a),
            a_hat, static_cast<int>(C_a), w_u, static_cast<int>(C_a),
            ugv_buf, static_cast<int>(2u * H));
        if (rc != AFM_PF_OK) return rc;
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(T), static_cast<int>(H), static_cast<int>(C_a),
            a_hat, static_cast<int>(C_a), w_v, static_cast<int>(C_a),
            v_sep, static_cast<int>(H));
        if (rc != AFM_PF_OK) return rc;
        v_act_ptr = v_sep;
        ug_stride = 2ULL * H;
        v_stride = static_cast<uint64_t>(H);
      }

      // 4) Fused double-gate activation: b = (silu(g) * u) * v.
      if (((H & 7u) == 0u) && bg_aligned16(ugv_buf) && bg_aligned16(v_act_ptr) && bg_aligned16(b_act)) {
        bg_double_gate_act_vec_kernel<<<bg_grid_256((T * H) >> 3), 256, 0, stream>>>(
            ugv_buf, v_act_ptr, b_act, T, H, ug_stride, v_stride);
      } else {
        bg_double_gate_act_scalar_kernel<<<bg_grid_256(T * H), 256, 0, stream>>>(
            ugv_buf, v_act_ptr, b_act, T, H, ug_stride, v_stride);
      }
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }

    // 5) Output gate on RAW s_cond: og_logits = sc @ og_w^T (reuse dead sb_buf BEFORE writing a_out!).
    if (is_bcast_cond && !eff_cond_L) {
      for (uint64_t ti = 0ULL; ti < T; ++ti) {
        const bf* sr = static_cast<const bf*>(s_cond) + ((t0 + ti) % p.cond_L) * C_cond;
        rc = pf_rm_gemm_nt_bf16(
            h, 1, static_cast<int>(C_a), static_cast<int>(C_cond),
            sr, static_cast<int>(C_cond), p.og_w, static_cast<int>(C_cond),
            sb_buf + ti * C_a, static_cast<int>(C_a));
        if (rc != AFM_PF_OK) return rc;
      }
    } else {
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(s_rows), static_cast<int>(C_a), static_cast<int>(C_cond),
          sc, static_cast<int>(C_cond), p.og_w, static_cast<int>(C_cond),
          sb_buf, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
    }

    // 6) Fused down-projection + alias-safe gated residual when !has_post_ln && !eff_cond_L;
    //    else cuBLAS + vectorized/broadcast epilogue.
    const uint32_t sm_count = (!p.has_post_ln && eff_cond_L == 0ULL) ? pf_cached_sm_count(dev, stream) : 0u;
    if (!p.has_post_ln && eff_cond_L == 0ULL &&
        try_launch_bg_downproj_gated_res_tc(
            b_act, static_cast<const bf*>(p.w_ba), rc_in, sb_buf, p.og_b, ao,
            T, H, C_a, sm_count, stream)) {
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      continue;
    }

    // Fallback: Down-projection y_lin = b @ w_ba^T (reuse dead a_hat!) + gated residual (+ post_ln).
    rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(T), static_cast<int>(C_a), static_cast<int>(H),
        b_act, static_cast<int>(H), p.w_ba, static_cast<int>(H),
        a_hat, static_cast<int>(C_a));
    if (rc != AFM_PF_OK) return rc;

    if (eff_cond_L > 0ULL) {
      if (p.has_post_ln) {
        const unsigned grid = static_cast<unsigned>((T + 3ULL) / 4ULL);
        bg_gated_res_post_ln_bc_bf16_kernel<<<grid, 128, 0, stream>>>(
            rc_in, a_hat, sb_buf, p.og_b, p.post_ln_s, p.post_ln_b, ao, T, C_a, eff_cond_L, cond_off, p.eps_post);
      } else {
        bg_gated_res_no_post_ln_bc_bf16_kernel<<<bg_grid_256(T * C_a), 256, 0, stream>>>(
            rc_in, a_hat, sb_buf, p.og_b, ao, T, C_a, eff_cond_L, cond_off);
      }
    } else if (p.has_post_ln) {
      const unsigned grid = static_cast<unsigned>((T + 3ULL) / 4ULL);
      bg_gated_res_post_ln_kernel<<<grid, 128, 0, stream>>>(
          rc_in, a_hat, sb_buf, p.og_b, p.post_ln_s, p.post_ln_b, ao, T, C_a, p.eps_post);
    } else if (((C_a & 7u) == 0u) && bg_aligned16(a_hat) && bg_aligned16(sb_buf) &&
               bg_aligned16(ao) && (!rc_in || bg_aligned16(rc_in))) {
      bg_gated_res_no_post_ln_vec_kernel<<<bg_grid_256((T * C_a) >> 3), 256, 0, stream>>>(
          rc_in, a_hat, sb_buf, p.og_b, ao, T, C_a);
    } else {
      bg_gated_res_no_post_ln_kernel<<<bg_grid_256(T * C_a), 256, 0, stream>>>(
          rc_in, a_hat, sb_buf, p.og_b, ao, T, C_a);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  return AFM_PF_OK;
}

}  // namespace ariax_formers::pf
