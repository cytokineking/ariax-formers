// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Standalone CUDA kernels for 1D AttentionPairBias (C_s=384/768/1024, D_s=24/32/48/64,
// exact 1/sqrt(D_s) scaling, Q-only / G+O biases, AF3 Alg. 26 AdaLN, B_samples >= 1
// sharing one [H_s, L, L] pair bias matrix, seq_mask_u8 + NaN-safe all-masked rows):
//   - Single-launch fused pair LN/RMSNorm/Identity -> H_s-head pair_bias kernel
//     (eliminates 96-192 chunked scratch/cuBLAS launches per block!).
//   - Tensor-Core (mma.sync.m16n8k16) double-buffered cp.async FlashAttention kernel
//     with exact 1/sqrt(D_s) scaling, ex2.approx.ftz.f32, zero-padded D=24->32/48->64,
//     and fused sigmoid(G) output gating.

#include "single_apb.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ariax_formers::pf {
namespace {

using bf = __nv_bfloat16;

constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float bf16_lo(uint32_t u) {
  return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi(uint32_t u) {
  return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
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

__device__ __forceinline__ float ex2_ftz(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
#else
  return exp2f(x);
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16_nb(uint32_t dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
#else
  (void)dst;
  (void)src;
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
#else
  r[0] = r[1] = r[2] = r[3] = 0u;
  (void)addr;
#endif
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
#else
  r[0] = r[1] = r[2] = r[3] = 0u;
  (void)addr;
#endif
}

__device__ __forceinline__ void mma_m16n8k16(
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

__device__ __forceinline__ uint32_t lds32(uint32_t a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
#else
  (void)a;
  return 0u;
#endif
}

// Single-launch fused pair LN/RMSNorm/Identity -> H_s-head pair_bias [H_s, L, L].
// Reads z_in[L, L, C_z] ONCE via 16B uint4 loads, caches z_proj_w[H_s, C_z] in SMEM,
// stages 32 consecutive ij outputs per head in SMEM, and writes coalesced 64B rows.
// Zero scratch chunking; zero cuBLAS round-trips.
template <uint32_t CZ, uint32_t HS_MAX>
__global__ void __launch_bounds__(128) single_apb_fused_pair_bias_kernel(
    const bf* __restrict__ z_in,
    const bf* __restrict__ z_proj_w,
    const float* __restrict__ ln_z_s,
    const float* __restrict__ ln_z_b,
    bf* __restrict__ bias_out,  // [H_s, L, L]
    uint64_t L2,
    uint32_t H_s,
    uint8_t norm_kind,
    uint8_t has_scale,
    uint8_t has_offset,
    float eps) {
  static_assert(CZ == 64u || CZ == 128u || CZ == 256u, "CZ must be 64, 128, or 256");
  constexpr uint32_t kVecs = CZ / 8u;       // 8, 16, or 32 uint4 chunks per row
  constexpr uint32_t kLanes = kVecs;        // subwarp width per row
  constexpr uint32_t kRowsPerPass = 128u / kLanes;  // 16, 8, or 4 rows per pass
  constexpr uint32_t kTileIJ = 32u;

  __shared__ __align__(16) uint4 sW[HS_MAX][kVecs];
  __shared__ float sG[CZ];
  __shared__ float sB[CZ];
  __shared__ bf sOut[HS_MAX][kTileIJ + 2u];  // +2 BF16 avoids bank conflicts across heads

  const uint32_t tid = threadIdx.x;

  // Cooperatively cache z_proj_w[H_s, CZ] and LN/RMSNorm affine vectors once per CTA.
  const uint4* w_gmem = reinterpret_cast<const uint4*>(z_proj_w);
  const uint32_t w_total = H_s * kVecs;
  for (uint32_t idx = tid; idx < w_total; idx += 128u) {
    sW[idx / kVecs][idx % kVecs] = w_gmem[idx];
  }
  for (uint32_t c = tid; c < CZ; c += 128u) {
    sG[c] = (has_scale && ln_z_s) ? ln_z_s[c] : 1.0f;
    sB[c] = (has_offset && ln_z_b && norm_kind == AFM_PF_NORM_LN) ? ln_z_b[c] : 0.0f;
  }
  __syncthreads();

  const uint32_t row_in_pass = tid / kLanes;
  const uint32_t lane_c = tid & (kLanes - 1u);
  const uint32_t c0 = lane_c * 8u;
  constexpr float kInvC = 1.0f / static_cast<float>(CZ);

  const uint64_t n_tiles = (L2 + kTileIJ - 1ULL) / kTileIJ;
  for (uint64_t t_idx = blockIdx.x; t_idx < n_tiles; t_idx += gridDim.x) {
    const uint64_t ij0 = t_idx * kTileIJ;

    for (uint32_t pass = 0; pass < kTileIJ; pass += kRowsPerPass) {
      const uint32_t r_loc = pass + row_in_pass;
      const uint64_t ij = ij0 + r_loc;
      const bool valid = (ij < L2);

      float xv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float sum = 0.0f;
      float sum_sq = 0.0f;
      if (valid) {
        const uint4 zv = reinterpret_cast<const uint4*>(z_in + ij * CZ)[lane_c];
        xv[0] = bf16_lo(zv.x);
        xv[1] = bf16_hi(zv.x);
        xv[2] = bf16_lo(zv.y);
        xv[3] = bf16_hi(zv.y);
        xv[4] = bf16_lo(zv.z);
        xv[5] = bf16_hi(zv.z);
        xv[6] = bf16_lo(zv.w);
        xv[7] = bf16_hi(zv.w);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sum += xv[k];
          sum_sq = fmaf(xv[k], xv[k], sum_sq);
        }
      }

      if (norm_kind != AFM_PF_NORM_IDENTITY) {
#pragma unroll
        for (int o = static_cast<int>(kLanes >> 1); o > 0; o >>= 1) {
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
            xv[k] = fmaf((xv[k] - mean) * rstd, sG[c0 + k], sB[c0 + k]);
          }
        }
      }

      for (uint32_t h0 = 0; h0 < H_s; h0 += 4u) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (uint32_t t = 0; t < 4u; ++t) {
          if (h0 + t < H_s) {
            const uint4 wv = sW[h0 + t][lane_c];
            float a = fmaf(xv[0], bf16_lo(wv.x), 0.0f);
            a = fmaf(xv[1], bf16_hi(wv.x), a);
            a = fmaf(xv[2], bf16_lo(wv.y), a);
            a = fmaf(xv[3], bf16_hi(wv.y), a);
            a = fmaf(xv[4], bf16_lo(wv.z), a);
            a = fmaf(xv[5], bf16_hi(wv.z), a);
            a = fmaf(xv[6], bf16_lo(wv.w), a);
            a = fmaf(xv[7], bf16_hi(wv.w), a);
            acc[t] = a;
          }
        }
#pragma unroll
        for (int o = static_cast<int>(kLanes >> 1); o > 0; o >>= 1) {
#pragma unroll
          for (uint32_t t = 0; t < 4u; ++t) {
            acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
          }
        }
        if (valid && lane_c == 0u) {
#pragma unroll
          for (uint32_t t = 0; t < 4u; ++t) {
            if (h0 + t < H_s) {
              sOut[h0 + t][r_loc] = __float2bfloat16_rn(acc[t]);
            }
          }
        }
      }
    }
    __syncthreads();

    // Coalesced 64B writes per head into head-major bias_out[H_s, L, L].
    const uint32_t valid_r = (ij0 + kTileIJ <= L2) ? kTileIJ : static_cast<uint32_t>(L2 - ij0);
    const uint32_t out_elems = H_s * kTileIJ;
    for (uint32_t idx = tid; idx < out_elems; idx += 128u) {
      const uint32_t h = idx >> 5;
      const uint32_t r = idx & 31u;
      if (r < valid_r) {
        bias_out[static_cast<uint64_t>(h) * L2 + ij0 + r] = sOut[h][r];
      }
    }
    __syncthreads();
  }
}

// Wide single-launch fused pair LN/RMSNorm/Identity -> H_s-head pair_bias [H_s, L, L]
// for C_z in {320, 384, 448, 512} (non-power-of-two wide pair widths like Mol-1 C320,
// OpenDDE-v2 C512, IntelliFold-2 C512).
// One full warp (32 lanes) owns each normalized pair row (kMaxIters = 2 uint4 chunks/lane
// = 16 FP32 regs), reads z_in ONCE via 16B uint4 loads, computes exact 2-pass FP32 LN
// variance in registers (1-pass RMSNorm), caches z_proj_w[H_s, CZ] in SMEM, reuses the
// normalized row across all H_s heads, and writes coalesced 64B head-major output rows.
// Static SMEM: <= 39,040 B (CZ=512, HS_MAX=32) or <= 22,656 B (CZ=512, HS_MAX=16) <= 48 KiB.
template <uint32_t CZ, uint32_t HS_MAX>
__global__ void __launch_bounds__(128) single_apb_fused_pair_bias_wide_kernel(
    const bf* __restrict__ z_in,
    const bf* __restrict__ z_proj_w,
    const float* __restrict__ ln_z_s,
    const float* __restrict__ ln_z_b,
    bf* __restrict__ bias_out,  // [H_s, L, L]
    uint64_t L2,
    uint32_t H_s,
    uint8_t norm_kind,
    uint8_t has_scale,
    uint8_t has_offset,
    float eps) {
  static_assert(CZ == 320u || CZ == 384u || CZ == 448u || CZ == 512u,
                "wide CZ must be 320, 384, 448, or 512");
  static_assert(HS_MAX == 16u || HS_MAX == 32u, "HS_MAX must be 16 or 32");
  constexpr uint32_t kVecs = CZ / 8u;       // 40, 48, 56, or 64 uint4 chunks per row
  constexpr uint32_t kRowsPerPass = 4u;     // 128 threads / 32 lanes per warp
  constexpr uint32_t kTileIJ = 32u;
  constexpr uint32_t kSmemBytes =
      HS_MAX * kVecs * 16u + 2u * CZ * 4u + HS_MAX * (kTileIJ + 2u) * 2u;
  static_assert(kSmemBytes <= 49152u, "single_apb_fused_pair_bias_wide_kernel exceeds 48 KiB");

  __shared__ __align__(16) uint4 sW[HS_MAX][kVecs];
  __shared__ float sG[CZ];
  __shared__ float sB[CZ];
  __shared__ bf sOut[HS_MAX][kTileIJ + 2u];  // +2 BF16 avoids bank conflicts across heads

  const uint32_t tid = threadIdx.x;

  // Cooperatively cache z_proj_w[H_s, CZ] and LN/RMSNorm affine vectors once per CTA.
  const uint4* w_gmem = reinterpret_cast<const uint4*>(z_proj_w);
  const uint32_t w_total = H_s * kVecs;
  for (uint32_t idx = tid; idx < w_total; idx += 128u) {
    sW[idx / kVecs][idx % kVecs] = w_gmem[idx];
  }
  for (uint32_t c = tid; c < CZ; c += 128u) {
    sG[c] = (has_scale && ln_z_s) ? ln_z_s[c] : 1.0f;
    sB[c] = (has_offset && ln_z_b && norm_kind == AFM_PF_NORM_LN) ? ln_z_b[c] : 0.0f;
  }
  __syncthreads();

  const uint32_t wid = tid >> 5;   // 0..3
  const uint32_t lane = tid & 31u; // 0..31
  constexpr float kInvC = 1.0f / static_cast<float>(CZ);

  const uint64_t n_tiles = (L2 + kTileIJ - 1ULL) / kTileIJ;
  for (uint64_t t_idx = blockIdx.x; t_idx < n_tiles; t_idx += gridDim.x) {
    const uint64_t ij0 = t_idx * kTileIJ;

    for (uint32_t pass = 0; pass < kTileIJ; pass += kRowsPerPass) {
      const uint32_t r_loc = pass + wid;
      const uint64_t ij = ij0 + r_loc;
      const bool valid = (ij < L2);

      // 1-pass coalesced 16B load into registers (kVecs in {40,48,56,64} -> <= 2 uint4/lane).
      float xv[2][8] = {
          {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
          {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      };
      float sum = 0.0f;
      float sum_sq = 0.0f;
      if (valid) {
        const uint4* z_row4 = reinterpret_cast<const uint4*>(z_in + ij * CZ);
        const uint4 zv0 = z_row4[lane];
        xv[0][0] = bf16_lo(zv0.x);
        xv[0][1] = bf16_hi(zv0.x);
        xv[0][2] = bf16_lo(zv0.y);
        xv[0][3] = bf16_hi(zv0.y);
        xv[0][4] = bf16_lo(zv0.z);
        xv[0][5] = bf16_hi(zv0.z);
        xv[0][6] = bf16_lo(zv0.w);
        xv[0][7] = bf16_hi(zv0.w);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sum += xv[0][k];
          sum_sq = fmaf(xv[0][k], xv[0][k], sum_sq);
        }
        const uint32_t v1 = lane + 32u;
        if (v1 < kVecs) {
          const uint4 zv1 = z_row4[v1];
          xv[1][0] = bf16_lo(zv1.x);
          xv[1][1] = bf16_hi(zv1.x);
          xv[1][2] = bf16_lo(zv1.y);
          xv[1][3] = bf16_hi(zv1.y);
          xv[1][4] = bf16_lo(zv1.z);
          xv[1][5] = bf16_hi(zv1.z);
          xv[1][6] = bf16_lo(zv1.w);
          xv[1][7] = bf16_hi(zv1.w);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            sum += xv[1][k];
            sum_sq = fmaf(xv[1][k], xv[1][k], sum_sq);
          }
        }
      }

      if (norm_kind != AFM_PF_NORM_IDENTITY) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          sum += __shfl_xor_sync(0xffffffffu, sum, o);
          sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, o);
        }
        const float mean = (norm_kind == AFM_PF_NORM_LN) ? (sum * kInvC) : 0.0f;
        float var = 0.0f;
        if (norm_kind == AFM_PF_NORM_LN) {
          // Register-resident 2-pass variance: zero extra global reads, no cancellation.
          float v_acc = 0.0f;
          if (valid) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const float d = xv[0][k] - mean;
              v_acc = fmaf(d, d, v_acc);
            }
            if (lane + 32u < kVecs) {
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const float d = xv[1][k] - mean;
                v_acc = fmaf(d, d, v_acc);
              }
            }
          }
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) {
            v_acc += __shfl_xor_sync(0xffffffffu, v_acc, o);
          }
          var = v_acc * kInvC;
        } else {
          var = sum_sq * kInvC;
        }
        const float rstd = rsqrtf(var + eps);
        if (valid) {
          const uint32_t c0 = lane * 8u;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            xv[0][k] = fmaf((xv[0][k] - mean) * rstd, sG[c0 + k], sB[c0 + k]);
          }
          const uint32_t v1 = lane + 32u;
          if (v1 < kVecs) {
            const uint32_t c1 = v1 * 8u;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              xv[1][k] = fmaf((xv[1][k] - mean) * rstd, sG[c1 + k], sB[c1 + k]);
            }
          }
        }
      }

      const uint32_t v1 = lane + 32u;
      const bool has_v1 = (v1 < kVecs);
      for (uint32_t h0 = 0; h0 < H_s; h0 += 4u) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (uint32_t t = 0; t < 4u; ++t) {
          if (h0 + t < H_s) {
            const uint4 wv0 = sW[h0 + t][lane];
            float a = fmaf(xv[0][0], bf16_lo(wv0.x), 0.0f);
            a = fmaf(xv[0][1], bf16_hi(wv0.x), a);
            a = fmaf(xv[0][2], bf16_lo(wv0.y), a);
            a = fmaf(xv[0][3], bf16_hi(wv0.y), a);
            a = fmaf(xv[0][4], bf16_lo(wv0.z), a);
            a = fmaf(xv[0][5], bf16_hi(wv0.z), a);
            a = fmaf(xv[0][6], bf16_lo(wv0.w), a);
            a = fmaf(xv[0][7], bf16_hi(wv0.w), a);
            if (has_v1) {
              const uint4 wv1 = sW[h0 + t][v1];
              a = fmaf(xv[1][0], bf16_lo(wv1.x), a);
              a = fmaf(xv[1][1], bf16_hi(wv1.x), a);
              a = fmaf(xv[1][2], bf16_lo(wv1.y), a);
              a = fmaf(xv[1][3], bf16_hi(wv1.y), a);
              a = fmaf(xv[1][4], bf16_lo(wv1.z), a);
              a = fmaf(xv[1][5], bf16_hi(wv1.z), a);
              a = fmaf(xv[1][6], bf16_lo(wv1.w), a);
              a = fmaf(xv[1][7], bf16_hi(wv1.w), a);
            }
            acc[t] = a;
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
          for (uint32_t t = 0; t < 4u; ++t) {
            acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
          }
        }
        if (valid && lane == 0u) {
#pragma unroll
          for (uint32_t t = 0; t < 4u; ++t) {
            if (h0 + t < H_s) {
              sOut[h0 + t][r_loc] = __float2bfloat16_rn(acc[t]);
            }
          }
        }
      }
    }
    __syncthreads();

    // Coalesced 64B writes per head into head-major bias_out[H_s, L, L].
    const uint32_t valid_r = (ij0 + kTileIJ <= L2) ? kTileIJ : static_cast<uint32_t>(L2 - ij0);
    const uint32_t out_elems = H_s * kTileIJ;
    for (uint32_t idx = tid; idx < out_elems; idx += 128u) {
      const uint32_t h = idx >> 5;
      const uint32_t r = idx & 31u;
      if (r < valid_r) {
        bias_out[static_cast<uint64_t>(h) * L2 + ij0 + r] = sOut[h][r];
      }
    }
    __syncthreads();
  }
}

// Fallback scatter [nr, L, H_s] -> [H_s, L, L] slice starting at row i0.
__global__ void __launch_bounds__(256) transpose_llh_to_hll_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst,
    uint32_t i0, uint32_t nr, uint32_t L, uint32_t H) {
  const uint64_t n_pairs = static_cast<uint64_t>(nr) * L;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t total = n_pairs * H;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t p = idx / H;
    const uint32_t h = static_cast<uint32_t>(idx - p * H);
    dst[static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i0) * L + p] = src[idx];
  }
}

// Add optional Q and G biases directly onto stacked qkvg[B*L, 4*HD].
__global__ void __launch_bounds__(256) add_qg_bias_kernel(
    bf* qkvg, const float* __restrict__ q_b, const float* __restrict__ g_b,
    uint64_t BL, uint32_t HD) {
  const uint64_t total = BL * HD;
  const uint64_t row_stride = 4ULL * HD;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / HD;
    const uint32_t d = static_cast<uint32_t>(idx - t * HD);
    if (q_b) {
      bf* qp = qkvg + t * row_stride + d;
      *qp = __float2bfloat16_rn(__bfloat162float(*qp) + q_b[d]);
    }
    if (g_b) {
      bf* gp = qkvg + t * row_stride + 3ULL * HD + d;
      *gp = __float2bfloat16_rn(__bfloat162float(*gp) + g_b[d]);
    }
  }
}

// Swizzle helpers for bank-conflict-free 16B cp.async + ldmatrix.x4.
template <int D_PAD>
__device__ __forceinline__ int apb_swz_d(int r, int c16) {
  if constexpr (D_PAD == 32) {
    return (c16 ^ ((r >> 1) & 3)) << 3;
  } else {
    return (c16 ^ (r & 7)) << 3;
  }
}

__device__ __forceinline__ int apb_swz_b(int r, int c16) {
  return (c16 ^ ((r >> 1) & 3)) << 3;
}

// Tensor-Core (mma.sync.m16n8k16) double-buffered cp.async FlashAttention for
// D_s in {24, 32, 48, 64} (zero-padded to D_PAD in {32, 64} with exact 1/sqrt(D_s)).
// Shares pair_bias[H_s, L, L] across ALL B_samples with L2-friendly grid (q_tile, b, h).
// Guarantees NaN-safe masking (masked K/V zeroed on load, bias skipped when masked)
// and exact 0.0f output for all-masked rows.
template <int D_PAD>
__global__ void __launch_bounds__(128) single_apb_tc_attn_kernel(
    const bf* __restrict__ qkvg,       // [B, L, 4*H*D]
    const bf* __restrict__ pair_bias,  // [H, L, L]
    const uint8_t* __restrict__ seq_mask,
    bf* __restrict__ out,              // [B, L, H*D] (gated O * sigmoid(G))
    bf* __restrict__ ungated_o_out,    // optional [B, L, H*D] (pre-gate O)
    float* __restrict__ lse_out,       // optional [B, H, L]
    uint32_t B, uint32_t L, uint32_t H, uint32_t D,
    float scale_log2, int bias_aligned) {
  static_assert(D_PAD == 32 || D_PAD == 64, "D_PAD must be 32 or 64");
  constexpr int BQ = 64;
  constexpr int BK = 32;
  constexpr int D_CHUNKS16 = D_PAD / 8;    // 4 or 8
  constexpr int D_TILES_K16 = D_PAD / 16;  // 2 or 4
  constexpr int D_TILES_N8 = D_PAD / 8;    // 4 or 8

  __shared__ __align__(16) bf sK[2][BK][D_PAD];
  __shared__ __align__(16) bf sV[2][BK][D_PAD];
  __shared__ __align__(16) bf sBias[2][BQ][BK];
  __shared__ uint8_t sValid[2][BK];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const int gid = static_cast<int>(lane >> 2);
  const int tid4 = static_cast<int>(lane & 3u);

  const uint32_t q0 = blockIdx.x * BQ;
  const uint32_t b = blockIdx.y;
  const uint32_t h = blockIdx.z;
  if (b >= B || h >= H || q0 >= L) return;

  const uint32_t HD = H * D;
  const uint64_t qkvg_stride = 4ULL * HD;
  const uint64_t b_base = static_cast<uint64_t>(b) * L;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint32_t d_valid_chunks = D >> 3;  // D in {24, 32, 48, 64} -> exact multiple of 8

  const bf* q_base = qkvg + b_base * qkvg_stride + h * D;
  const bf* k_base = q_base + HD;
  const bf* v_base = q_base + 2ULL * HD;
  const bf* g_base = q_base + 3ULL * HD;
  const bf* bias_h = pair_bias + static_cast<uint64_t>(h) * L2;

  // 1) Stage Q[q0:q0+64, 0:D_PAD] across sK[0..1] and load persistent q_reg.
  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * D_CHUNKS16); idx += 128u) {
    const int r = static_cast<int>(idx / D_CHUNKS16);
    const int c16 = static_cast<int>(idx % D_CHUNKS16);
    const int st = r >> 5;
    const int rr = r & 31;
    const uint32_t qi = q0 + static_cast<uint32_t>(r);
    const uint32_t sm_addr = smem_u32(&sK[st][rr][apb_swz_d<D_PAD>(rr, c16)]);
    if (qi < L && static_cast<uint32_t>(c16) < d_valid_chunks) {
      cp16_nb(sm_addr, q_base + static_cast<uint64_t>(qi) * qkvg_stride + c16 * 8);
    } else {
      *reinterpret_cast<uint4*>(&sK[st][rr][apb_swz_d<D_PAD>(rr, c16)]) = make_uint4(0, 0, 0, 0);
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  uint32_t q_reg[D_TILES_K16][4];
  {
    const int r_ld = static_cast<int>(lane & 15u);
    const int c_ld = static_cast<int>((lane >> 4) * 8u);
    const int st_q = static_cast<int>(wid >> 1);
    const int rr_q = static_cast<int>((wid & 1u) * 16u) + r_ld;
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
      const int c16 = kt * 2 + (c_ld >> 3);
      ldsm_x4(q_reg[kt], smem_u32(&sK[st_q][rr_q][apb_swz_d<D_PAD>(rr_q, c16)]));
    }
  }
  __syncthreads();

  auto stage_kv_bias = [&](int st, uint32_t k0) {
    if (tid < BK) {
      const uint32_t kj = k0 + tid;
      sValid[st][tid] = (kj < L && (!seq_mask || seq_mask[kj] != 0u)) ? 1u : 0u;
    }
    for (uint32_t idx = tid; idx < static_cast<uint32_t>(BK * D_CHUNKS16); idx += 128u) {
      const int r = static_cast<int>(idx / D_CHUNKS16);
      const int c16 = static_cast<int>(idx % D_CHUNKS16);
      const uint32_t kj = k0 + static_cast<uint32_t>(r);
      const bool kv_ok =
          (kj < L) && (!seq_mask || seq_mask[kj] != 0u) && (static_cast<uint32_t>(c16) < d_valid_chunks);
      const int swz = apb_swz_d<D_PAD>(r, c16);
      if (kv_ok) {
        cp16_nb(smem_u32(&sK[st][r][swz]), k_base + static_cast<uint64_t>(kj) * qkvg_stride + c16 * 8);
        cp16_nb(smem_u32(&sV[st][r][swz]), v_base + static_cast<uint64_t>(kj) * qkvg_stride + c16 * 8);
      } else {
        *reinterpret_cast<uint4*>(&sK[st][r][swz]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sV[st][r][swz]) = make_uint4(0, 0, 0, 0);
      }
    }
    if (bias_aligned) {
      for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * (BK / 8)); idx += 128u) {
        const int r = static_cast<int>(idx >> 2);
        const int c16 = static_cast<int>(idx & 3u);
        const uint32_t qi = q0 + static_cast<uint32_t>(r);
        const uint32_t kj = k0 + static_cast<uint32_t>(c16 * 8);
        const int swz = apb_swz_b(r, c16);
        if (qi < L && kj < L) {
          cp16_nb(smem_u32(&sBias[st][r][swz]), bias_h + static_cast<uint64_t>(qi) * L + kj);
        } else {
          *reinterpret_cast<uint4*>(&sBias[st][r][swz]) = make_uint4(0, 0, 0, 0);
        }
      }
    } else {
      const int k_loc = static_cast<int>(tid & 31u);
      const uint32_t kj = k0 + static_cast<uint32_t>(k_loc);
      const bool k_in = (kj < L);
      const int c16 = k_loc >> 3;
      const int in_c = k_loc & 7;
      const int r_off = static_cast<int>(tid >> 5);
#pragma unroll
      for (int qr = 0; qr < BQ; qr += 4) {
        const int r = qr + r_off;
        const uint32_t qi = q0 + static_cast<uint32_t>(r);
        sBias[st][r][apb_swz_b(r, c16) + in_c] =
            (qi < L && k_in) ? bias_h[static_cast<uint64_t>(qi) * L + kj] : __float2bfloat16_rn(0.0f);
      }
    }
  };

  float o_reg[D_TILES_N8][4];
#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    o_reg[dn][0] = 0.0f;
    o_reg[dn][1] = 0.0f;
    o_reg[dn][2] = 0.0f;
    o_reg[dn][3] = 0.0f;
  }
  float m_row[2] = {-INFINITY, -INFINITY};
  float l_row[2] = {0.0f, 0.0f};

  const int n_tiles = static_cast<int>((L + BK - 1u) / BK);
  const int r0 = static_cast<int>(wid * 16u) + gid;
  const int r1 = r0 + 8;

  stage_kv_bias(0, 0u);
  cp_commit();

  for (int step = 0; step < n_tiles; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < n_tiles) {
      stage_kv_bias(nxt, static_cast<uint32_t>((step + 1) * BK));
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    // S[16, 32] = Q[16, D_PAD] @ K[32, D_PAD]^T
    float s_reg[4][4] = {
        {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f},
    };
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
#pragma unroll
      for (int nt16 = 0; nt16 < 2; ++nt16) {
        const int kr = nt16 * 16 + static_cast<int>((lane >> 4) * 8u) + static_cast<int>(lane & 7u);
        const int kc16 = kt * 2 + static_cast<int>((lane >> 3) & 1u);
        uint32_t k_f[4];
        ldsm_x4(k_f, smem_u32(&sK[cur][kr][apb_swz_d<D_PAD>(kr, kc16)]));
        mma_m16n8k16(s_reg[nt16 * 2 + 0], q_reg[kt], k_f[0], k_f[1]);
        mma_m16n8k16(s_reg[nt16 * 2 + 1], q_reg[kt], k_f[2], k_f[3]);
      }
    }

    // Apply exact scale_log2, pair_bias * log2(e), and NaN-safe key masking.
    float m_tile[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int c0 = ns * 8 + 2 * tid4;
      const int c1 = c0 + 1;
      const uint32_t bp0 = lds32(smem_u32(&sBias[cur][r0][apb_swz_b(r0, ns) + 2 * tid4]));
      const uint32_t bp1 = lds32(smem_u32(&sBias[cur][r1][apb_swz_b(r1, ns) + 2 * tid4]));
      const bool v0 = (sValid[cur][c0] != 0u);
      const bool v1 = (sValid[cur][c1] != 0u);
      s_reg[ns][0] = v0 ? fmaf(s_reg[ns][0], scale_log2, bf16_lo(bp0) * kLog2E) : -INFINITY;
      s_reg[ns][1] = v1 ? fmaf(s_reg[ns][1], scale_log2, bf16_hi(bp0) * kLog2E) : -INFINITY;
      s_reg[ns][2] = v0 ? fmaf(s_reg[ns][2], scale_log2, bf16_lo(bp1) * kLog2E) : -INFINITY;
      s_reg[ns][3] = v1 ? fmaf(s_reg[ns][3], scale_log2, bf16_hi(bp1) * kLog2E) : -INFINITY;
      m_tile[0] = fmaxf(m_tile[0], fmaxf(s_reg[ns][0], s_reg[ns][1]));
      m_tile[1] = fmaxf(m_tile[1], fmaxf(s_reg[ns][2], s_reg[ns][3]));
    }
    m_tile[0] = fmaxf(m_tile[0], __shfl_xor_sync(0xffffffffu, m_tile[0], 1));
    m_tile[0] = fmaxf(m_tile[0], __shfl_xor_sync(0xffffffffu, m_tile[0], 2));
    m_tile[1] = fmaxf(m_tile[1], __shfl_xor_sync(0xffffffffu, m_tile[1], 1));
    m_tile[1] = fmaxf(m_tile[1], __shfl_xor_sync(0xffffffffu, m_tile[1], 2));

    const float m_new0 = fmaxf(m_row[0], m_tile[0]);
    const float m_new1 = fmaxf(m_row[1], m_tile[1]);
    const bool fin0 = std::isfinite(m_new0);
    const bool fin1 = std::isfinite(m_new1);
    const float alpha0 = (std::isfinite(m_row[0]) && fin0) ? ex2_ftz(m_row[0] - m_new0) : 0.0f;
    const float alpha1 = (std::isfinite(m_row[1]) && fin1) ? ex2_ftz(m_row[1] - m_new1) : 0.0f;

    float p_sum0 = 0.0f, p_sum1 = 0.0f;
    uint32_t p_reg[2][4];
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const float p0 = (s_reg[ns][0] > -INFINITY && fin0) ? ex2_ftz(s_reg[ns][0] - m_new0) : 0.0f;
      const float p1 = (s_reg[ns][1] > -INFINITY && fin0) ? ex2_ftz(s_reg[ns][1] - m_new0) : 0.0f;
      const float p2 = (s_reg[ns][2] > -INFINITY && fin1) ? ex2_ftz(s_reg[ns][2] - m_new1) : 0.0f;
      const float p3 = (s_reg[ns][3] > -INFINITY && fin1) ? ex2_ftz(s_reg[ns][3] - m_new1) : 0.0f;
      p_sum0 += p0 + p1;
      p_sum1 += p2 + p3;
      p_reg[ns >> 1][(ns & 1) * 2 + 0] = pack_bf16x2(p0, p1);
      p_reg[ns >> 1][(ns & 1) * 2 + 1] = pack_bf16x2(p2, p3);
    }
    p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);

    l_row[0] = l_row[0] * alpha0 + p_sum0;
    l_row[1] = l_row[1] * alpha1 + p_sum1;
    m_row[0] = m_new0;
    m_row[1] = m_new1;

#pragma unroll
    for (int dn = 0; dn < D_TILES_N8; ++dn) {
      o_reg[dn][0] *= alpha0;
      o_reg[dn][1] *= alpha0;
      o_reg[dn][2] *= alpha1;
      o_reg[dn][3] *= alpha1;
    }

    // O[16, D_PAD] += P[16, 32] @ V[32, D_PAD]
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
      for (int nt16 = 0; nt16 < D_TILES_N8 / 2; ++nt16) {
        const int vr = kt * 16 + static_cast<int>(lane & 15u);
        const int vc16 = nt16 * 2 + static_cast<int>((lane >> 4) & 1u);
        uint32_t v_f[4];
        ldsm_x4_t(v_f, smem_u32(&sV[cur][vr][apb_swz_d<D_PAD>(vr, vc16)]));
        mma_m16n8k16(o_reg[nt16 * 2 + 0], p_reg[kt], v_f[0], v_f[1]);
        mma_m16n8k16(o_reg[nt16 * 2 + 1], p_reg[kt], v_f[2], v_f[3]);
      }
    }
    __syncthreads();
  }

  // Epilogue: normalize (all-masked row -> 0), record LSE in natural log, fuse sigmoid(G).
  const uint32_t qi0 = q0 + wid * 16u + static_cast<uint32_t>(gid);
  const uint32_t qi1 = qi0 + 8u;
  const float inv0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
  const float inv1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;

  if (lse_out && tid4 == 0) {
    const uint64_t lse_base = (static_cast<uint64_t>(b) * H + h) * L;
    if (qi0 < L) lse_out[lse_base + qi0] = (l_row[0] > 0.0f) ? (m_row[0] * kLn2 + __logf(l_row[0])) : -FLT_MAX;
    if (qi1 < L) lse_out[lse_base + qi1] = (l_row[1] > 0.0f) ? (m_row[1] * kLn2 + __logf(l_row[1])) : -FLT_MAX;
  }

#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    const uint32_t d = static_cast<uint32_t>(dn * 8 + 2 * tid4);
    if (d < D) {
      if (qi0 < L) {
        const float u0 = o_reg[dn][0] * inv0;
        const float u1 = o_reg[dn][1] * inv0;
        if (ungated_o_out) {
          *reinterpret_cast<uint32_t*>(ungated_o_out + (b_base + qi0) * HD + h * D + d) =
              pack_bf16x2(u0, u1);
        }
        const uint32_t gu = *reinterpret_cast<const uint32_t*>(g_base + static_cast<uint64_t>(qi0) * qkvg_stride + d);
        const float out0 = u0 * sigmoid_f32(bf16_lo(gu));
        const float out1 = u1 * sigmoid_f32(bf16_hi(gu));
        *reinterpret_cast<uint32_t*>(out + (b_base + qi0) * HD + h * D + d) = pack_bf16x2(out0, out1);
      }
      if (qi1 < L) {
        const float u2 = o_reg[dn][2] * inv1;
        const float u3 = o_reg[dn][3] * inv1;
        if (ungated_o_out) {
          *reinterpret_cast<uint32_t*>(ungated_o_out + (b_base + qi1) * HD + h * D + d) =
              pack_bf16x2(u2, u3);
        }
        const uint32_t gu = *reinterpret_cast<const uint32_t*>(g_base + static_cast<uint64_t>(qi1) * qkvg_stride + d);
        const float out2 = u2 * sigmoid_f32(bf16_lo(gu));
        const float out3 = u3 * sigmoid_f32(bf16_hi(gu));
        *reinterpret_cast<uint32_t*>(out + (b_base + qi1) * HD + h * D + d) = pack_bf16x2(out2, out3);
      }
    }
  }
}

// Small-Q-tile (BQ=16 or BQ=32) Tensor-Core FlashAttention for small B*H_s*ceil(L/64) < sm_count
// (e.g. Boltz-2 TokenDiT B=1, H_s=16, L=128..384). Uses 1 warp (BQ=16) or 2 warps (BQ=32)
// to saturate all SMs instead of starving at 32-96 CTAs, with 2x-4x smaller sBias SMEM.
template <int D_PAD, int BQ>
__global__ void __launch_bounds__((BQ / 16) * 32) single_apb_tc_attn_small_q_kernel(
    const bf* __restrict__ qkvg,       // [B, L, 4*H*D]
    const bf* __restrict__ pair_bias,  // [H, L, L]
    const uint8_t* __restrict__ seq_mask,
    bf* __restrict__ out,              // [B, L, H*D] (gated O * sigmoid(G))
    bf* __restrict__ ungated_o_out,    // optional [B, L, H*D] (pre-gate O)
    float* __restrict__ lse_out,       // optional [B, H, L]
    uint32_t B, uint32_t L, uint32_t H, uint32_t D,
    float scale_log2, int bias_aligned) {
  static_assert(D_PAD == 32 || D_PAD == 64, "D_PAD must be 32 or 64");
  static_assert(BQ == 16 || BQ == 32, "small BQ must be 16 or 32");
  constexpr int BK = 32;
  constexpr uint32_t kWarps = static_cast<uint32_t>(BQ / 16);
  constexpr uint32_t kThreads = kWarps * 32u;
  constexpr int D_CHUNKS16 = D_PAD / 8;    // 4 or 8
  constexpr int D_TILES_K16 = D_PAD / 16;  // 2 or 4
  constexpr int D_TILES_N8 = D_PAD / 8;    // 4 or 8

  __shared__ __align__(16) bf sK[2][BK][D_PAD];
  __shared__ __align__(16) bf sV[2][BK][D_PAD];
  __shared__ __align__(16) bf sBias[2][BQ][BK];
  __shared__ uint8_t sValid[2][BK];

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const int gid = static_cast<int>(lane >> 2);
  const int tid4 = static_cast<int>(lane & 3u);

  const uint32_t q0 = blockIdx.x * static_cast<uint32_t>(BQ);
  const uint32_t b = blockIdx.y;
  const uint32_t h = blockIdx.z;
  if (b >= B || h >= H || q0 >= L) return;

  const uint32_t HD = H * D;
  const uint64_t qkvg_stride = 4ULL * HD;
  const uint64_t b_base = static_cast<uint64_t>(b) * L;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint32_t d_valid_chunks = D >> 3;

  const bf* q_base = qkvg + b_base * qkvg_stride + h * D;
  const bf* k_base = q_base + HD;
  const bf* v_base = q_base + 2ULL * HD;
  const bf* g_base = q_base + 3ULL * HD;
  const bf* bias_h = pair_bias + static_cast<uint64_t>(h) * L2;

  // 1) Stage Q[q0:q0+BQ, 0:D_PAD] into sK[0] (BQ <= 32) and load persistent q_reg.
  for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * D_CHUNKS16); idx += kThreads) {
    const int r = static_cast<int>(idx / D_CHUNKS16);
    const int c16 = static_cast<int>(idx % D_CHUNKS16);
    const uint32_t qi = q0 + static_cast<uint32_t>(r);
    const uint32_t sm_addr = smem_u32(&sK[0][r][apb_swz_d<D_PAD>(r, c16)]);
    if (qi < L && static_cast<uint32_t>(c16) < d_valid_chunks) {
      cp16_nb(sm_addr, q_base + static_cast<uint64_t>(qi) * qkvg_stride + c16 * 8);
    } else {
      *reinterpret_cast<uint4*>(&sK[0][r][apb_swz_d<D_PAD>(r, c16)]) = make_uint4(0, 0, 0, 0);
    }
  }
  cp_commit();
  cp_wait<0>();
  if constexpr (kWarps > 1u) {
    __syncthreads();
  } else {
    __syncwarp();
  }

  uint32_t q_reg[D_TILES_K16][4];
  {
    const int r_ld = static_cast<int>(lane & 15u);
    const int c_ld = static_cast<int>((lane >> 4) * 8u);
    const int rr_q = static_cast<int>(wid * 16u) + r_ld;
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
      const int c16 = kt * 2 + (c_ld >> 3);
      ldsm_x4(q_reg[kt], smem_u32(&sK[0][rr_q][apb_swz_d<D_PAD>(rr_q, c16)]));
    }
  }
  if constexpr (kWarps > 1u) {
    __syncthreads();
  } else {
    __syncwarp();
  }

  auto stage_kv_bias = [&](int st, uint32_t k0) {
    if (tid < BK) {
      const uint32_t kj = k0 + tid;
      sValid[st][tid] = (kj < L && (!seq_mask || seq_mask[kj] != 0u)) ? 1u : 0u;
    }
    for (uint32_t idx = tid; idx < static_cast<uint32_t>(BK * D_CHUNKS16); idx += kThreads) {
      const int r = static_cast<int>(idx / D_CHUNKS16);
      const int c16 = static_cast<int>(idx % D_CHUNKS16);
      const uint32_t kj = k0 + static_cast<uint32_t>(r);
      const bool kv_ok =
          (kj < L) && (!seq_mask || seq_mask[kj] != 0u) && (static_cast<uint32_t>(c16) < d_valid_chunks);
      const int swz = apb_swz_d<D_PAD>(r, c16);
      if (kv_ok) {
        cp16_nb(smem_u32(&sK[st][r][swz]), k_base + static_cast<uint64_t>(kj) * qkvg_stride + c16 * 8);
        cp16_nb(smem_u32(&sV[st][r][swz]), v_base + static_cast<uint64_t>(kj) * qkvg_stride + c16 * 8);
      } else {
        *reinterpret_cast<uint4*>(&sK[st][r][swz]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sV[st][r][swz]) = make_uint4(0, 0, 0, 0);
      }
    }
    if (bias_aligned) {
      for (uint32_t idx = tid; idx < static_cast<uint32_t>(BQ * (BK / 8)); idx += kThreads) {
        const int r = static_cast<int>(idx >> 2);
        const int c16 = static_cast<int>(idx & 3u);
        const uint32_t qi = q0 + static_cast<uint32_t>(r);
        const uint32_t kj = k0 + static_cast<uint32_t>(c16 * 8);
        const int swz = apb_swz_b(r, c16);
        if (qi < L && kj < L) {
          cp16_nb(smem_u32(&sBias[st][r][swz]), bias_h + static_cast<uint64_t>(qi) * L + kj);
        } else {
          *reinterpret_cast<uint4*>(&sBias[st][r][swz]) = make_uint4(0, 0, 0, 0);
        }
      }
    } else {
      const int k_loc = static_cast<int>(tid & 31u);
      const uint32_t kj = k0 + static_cast<uint32_t>(k_loc);
      const bool k_in = (kj < L);
      const int c16 = k_loc >> 3;
      const int in_c = k_loc & 7;
      const int r_off = static_cast<int>(tid >> 5);
#pragma unroll
      for (int qr = 0; qr < BQ; qr += static_cast<int>(kWarps)) {
        const int r = qr + r_off;
        const uint32_t qi = q0 + static_cast<uint32_t>(r);
        sBias[st][r][apb_swz_b(r, c16) + in_c] =
            (qi < L && k_in) ? bias_h[static_cast<uint64_t>(qi) * L + kj] : __float2bfloat16_rn(0.0f);
      }
    }
  };

  float o_reg[D_TILES_N8][4];
#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    o_reg[dn][0] = 0.0f;
    o_reg[dn][1] = 0.0f;
    o_reg[dn][2] = 0.0f;
    o_reg[dn][3] = 0.0f;
  }
  float m_row[2] = {-INFINITY, -INFINITY};
  float l_row[2] = {0.0f, 0.0f};

  const int n_tiles = static_cast<int>((L + BK - 1u) / BK);
  const int r0 = static_cast<int>(wid * 16u) + gid;
  const int r1 = r0 + 8;

  stage_kv_bias(0, 0u);
  cp_commit();

  for (int step = 0; step < n_tiles; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < n_tiles) {
      stage_kv_bias(nxt, static_cast<uint32_t>((step + 1) * BK));
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    if constexpr (kWarps > 1u) {
      __syncthreads();
    } else {
      __syncwarp();
    }

    float s_reg[4][4] = {
        {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f},
    };
#pragma unroll
    for (int kt = 0; kt < D_TILES_K16; ++kt) {
#pragma unroll
      for (int nt16 = 0; nt16 < 2; ++nt16) {
        const int kr = nt16 * 16 + static_cast<int>((lane >> 4) * 8u) + static_cast<int>(lane & 7u);
        const int kc16 = kt * 2 + static_cast<int>((lane >> 3) & 1u);
        uint32_t k_f[4];
        ldsm_x4(k_f, smem_u32(&sK[cur][kr][apb_swz_d<D_PAD>(kr, kc16)]));
        mma_m16n8k16(s_reg[nt16 * 2 + 0], q_reg[kt], k_f[0], k_f[1]);
        mma_m16n8k16(s_reg[nt16 * 2 + 1], q_reg[kt], k_f[2], k_f[3]);
      }
    }

    float m_tile[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int c0 = ns * 8 + 2 * tid4;
      const int c1 = c0 + 1;
      const uint32_t bp0 = lds32(smem_u32(&sBias[cur][r0][apb_swz_b(r0, ns) + 2 * tid4]));
      const uint32_t bp1 = lds32(smem_u32(&sBias[cur][r1][apb_swz_b(r1, ns) + 2 * tid4]));
      const bool v0 = (sValid[cur][c0] != 0u);
      const bool v1 = (sValid[cur][c1] != 0u);
      s_reg[ns][0] = v0 ? fmaf(s_reg[ns][0], scale_log2, bf16_lo(bp0) * kLog2E) : -INFINITY;
      s_reg[ns][1] = v1 ? fmaf(s_reg[ns][1], scale_log2, bf16_hi(bp0) * kLog2E) : -INFINITY;
      s_reg[ns][2] = v0 ? fmaf(s_reg[ns][2], scale_log2, bf16_lo(bp1) * kLog2E) : -INFINITY;
      s_reg[ns][3] = v1 ? fmaf(s_reg[ns][3], scale_log2, bf16_hi(bp1) * kLog2E) : -INFINITY;
      m_tile[0] = fmaxf(m_tile[0], fmaxf(s_reg[ns][0], s_reg[ns][1]));
      m_tile[1] = fmaxf(m_tile[1], fmaxf(s_reg[ns][2], s_reg[ns][3]));
    }
    m_tile[0] = fmaxf(m_tile[0], __shfl_xor_sync(0xffffffffu, m_tile[0], 1));
    m_tile[0] = fmaxf(m_tile[0], __shfl_xor_sync(0xffffffffu, m_tile[0], 2));
    m_tile[1] = fmaxf(m_tile[1], __shfl_xor_sync(0xffffffffu, m_tile[1], 1));
    m_tile[1] = fmaxf(m_tile[1], __shfl_xor_sync(0xffffffffu, m_tile[1], 2));

    const float m_new0 = fmaxf(m_row[0], m_tile[0]);
    const float m_new1 = fmaxf(m_row[1], m_tile[1]);
    const bool fin0 = std::isfinite(m_new0);
    const bool fin1 = std::isfinite(m_new1);
    const float alpha0 = (std::isfinite(m_row[0]) && fin0) ? ex2_ftz(m_row[0] - m_new0) : 0.0f;
    const float alpha1 = (std::isfinite(m_row[1]) && fin1) ? ex2_ftz(m_row[1] - m_new1) : 0.0f;

    float p_sum0 = 0.0f, p_sum1 = 0.0f;
    uint32_t p_reg[2][4];
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const float p0 = (s_reg[ns][0] > -INFINITY && fin0) ? ex2_ftz(s_reg[ns][0] - m_new0) : 0.0f;
      const float p1 = (s_reg[ns][1] > -INFINITY && fin0) ? ex2_ftz(s_reg[ns][1] - m_new0) : 0.0f;
      const float p2 = (s_reg[ns][2] > -INFINITY && fin1) ? ex2_ftz(s_reg[ns][2] - m_new1) : 0.0f;
      const float p3 = (s_reg[ns][3] > -INFINITY && fin1) ? ex2_ftz(s_reg[ns][3] - m_new1) : 0.0f;
      p_sum0 += p0 + p1;
      p_sum1 += p2 + p3;
      p_reg[ns >> 1][(ns & 1) * 2 + 0] = pack_bf16x2(p0, p1);
      p_reg[ns >> 1][(ns & 1) * 2 + 1] = pack_bf16x2(p2, p3);
    }
    p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);

    l_row[0] = l_row[0] * alpha0 + p_sum0;
    l_row[1] = l_row[1] * alpha1 + p_sum1;
    m_row[0] = m_new0;
    m_row[1] = m_new1;

#pragma unroll
    for (int dn = 0; dn < D_TILES_N8; ++dn) {
      o_reg[dn][0] *= alpha0;
      o_reg[dn][1] *= alpha0;
      o_reg[dn][2] *= alpha1;
      o_reg[dn][3] *= alpha1;
    }

#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
      for (int nt16 = 0; nt16 < D_TILES_N8 / 2; ++nt16) {
        const int vr = kt * 16 + static_cast<int>(lane & 15u);
        const int vc16 = nt16 * 2 + static_cast<int>((lane >> 4) & 1u);
        uint32_t v_f[4];
        ldsm_x4_t(v_f, smem_u32(&sV[cur][vr][apb_swz_d<D_PAD>(vr, vc16)]));
        mma_m16n8k16(o_reg[nt16 * 2 + 0], p_reg[kt], v_f[0], v_f[1]);
        mma_m16n8k16(o_reg[nt16 * 2 + 1], p_reg[kt], v_f[2], v_f[3]);
      }
    }
    if constexpr (kWarps > 1u) {
      __syncthreads();
    } else {
      __syncwarp();
    }
  }

  const uint32_t qi0 = q0 + wid * 16u + static_cast<uint32_t>(gid);
  const uint32_t qi1 = qi0 + 8u;
  const float inv0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
  const float inv1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;

  if (lse_out && tid4 == 0) {
    const uint64_t lse_base = (static_cast<uint64_t>(b) * H + h) * L;
    if (qi0 < L) lse_out[lse_base + qi0] = (l_row[0] > 0.0f) ? (m_row[0] * kLn2 + __logf(l_row[0])) : -FLT_MAX;
    if (qi1 < L) lse_out[lse_base + qi1] = (l_row[1] > 0.0f) ? (m_row[1] * kLn2 + __logf(l_row[1])) : -FLT_MAX;
  }

#pragma unroll
  for (int dn = 0; dn < D_TILES_N8; ++dn) {
    const uint32_t d = static_cast<uint32_t>(dn * 8 + 2 * tid4);
    if (d < D) {
      if (qi0 < L) {
        const float u0 = o_reg[dn][0] * inv0;
        const float u1 = o_reg[dn][1] * inv0;
        if (ungated_o_out) {
          *reinterpret_cast<uint32_t*>(ungated_o_out + (b_base + qi0) * HD + h * D + d) =
              pack_bf16x2(u0, u1);
        }
        const uint32_t gu = *reinterpret_cast<const uint32_t*>(g_base + static_cast<uint64_t>(qi0) * qkvg_stride + d);
        const float out0 = u0 * sigmoid_f32(bf16_lo(gu));
        const float out1 = u1 * sigmoid_f32(bf16_hi(gu));
        *reinterpret_cast<uint32_t*>(out + (b_base + qi0) * HD + h * D + d) = pack_bf16x2(out0, out1);
      }
      if (qi1 < L) {
        const float u2 = o_reg[dn][2] * inv1;
        const float u3 = o_reg[dn][3] * inv1;
        if (ungated_o_out) {
          *reinterpret_cast<uint32_t*>(ungated_o_out + (b_base + qi1) * HD + h * D + d) =
              pack_bf16x2(u2, u3);
        }
        const uint32_t gu = *reinterpret_cast<const uint32_t*>(g_base + static_cast<uint64_t>(qi1) * qkvg_stride + d);
        const float out2 = u2 * sigmoid_f32(bf16_lo(gu));
        const float out3 = u3 * sigmoid_f32(bf16_hi(gu));
        *reinterpret_cast<uint32_t*>(out + (b_base + qi1) * HD + h * D + d) = pack_bf16x2(out2, out3);
      }
    }
  }
}

// Fallback tiled FP32 online-softmax 1D AttentionPairBias + fused sigmoid output gate
// for non-standard D_s not in {24, 32, 48, 64}. One warp per (b, h, i) query row.
// Shares pair_bias[H_s, L, L] across ALL B_samples with zero replication.
__global__ void __launch_bounds__(128) single_apb_attn_kernel(
    const bf* __restrict__ qkvg,       // [B, L, 4*H*D]
    const bf* __restrict__ pair_bias,  // [H, L, L]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out,              // [B, L, H*D] (gated O * sigmoid(G))
    bf* __restrict__ ungated_o_out,    // optional [B, L, H*D] (pre-gate O)
    float* __restrict__ lse_out,       // optional [B, H, L]
    uint32_t B, uint32_t L, uint32_t H, uint32_t D, float scale, float mask_bias) {
  const uint32_t warps_per_blk = 4u;
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * warps_per_blk + wid;
  const uint64_t total_rows = static_cast<uint64_t>(B) * H * L;
  if (qrow >= total_rows) return;

  const uint32_t i = static_cast<uint32_t>(qrow % L);
  const uint64_t bh = qrow / L;
  const uint32_t h = static_cast<uint32_t>(bh % H);
  const uint32_t b = static_cast<uint32_t>(bh / H);
  const uint32_t HD = H * D;
  const uint64_t qkvg_stride = 4ULL * HD;
  const uint64_t b_base = static_cast<uint64_t>(b) * L;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;

  const bf* q_ptr = qkvg + (b_base + i) * qkvg_stride + h * D;
  const bf* g_ptr = qkvg + (b_base + i) * qkvg_stride + 3ULL * HD + h * D;
  const bf* bias_row = pair_bias + static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * L;

  const float q0 = (lane < D) ? (__bfloat162float(q_ptr[lane]) * scale) : 0.0f;
  const float q1 = (lane + 32u < D) ? (__bfloat162float(q_ptr[lane + 32u]) * scale) : 0.0f;

  (void)pair_mask_2d;
  (void)mask_bias;
  float m = -INFINITY;
  float l = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f;

  for (uint32_t j = 0; j < L; ++j) {
    const bool valid_k = (!seq_mask || seq_mask[j] != 0u);
    if (!valid_k) continue;
    const uint64_t k_row = (b_base + j) * qkvg_stride + h * D;
    const bf* k_ptr = qkvg + k_row + HD;
    const bf* v_ptr = qkvg + k_row + 2ULL * HD;

    float dot = 0.0f;
    if (lane < D) dot = fmaf(q0, __bfloat162float(k_ptr[lane]), dot);
    if (lane + 32u < D) dot = fmaf(q1, __bfloat162float(k_ptr[lane + 32u]), dot);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, o);
    }
    const float score = dot + __bfloat162float(bias_row[j]);
    const float m_new = fmaxf(m, score);
    const float alpha = (std::isfinite(m) && std::isfinite(m_new)) ? __expf(m - m_new) : 0.0f;
    const float p = std::isfinite(m_new) ? __expf(score - m_new) : 0.0f;
    l = l * alpha + p;
    acc0 *= alpha;
    acc1 *= alpha;
    if (lane < D) acc0 = fmaf(p, __bfloat162float(v_ptr[lane]), acc0);
    if (lane + 32u < D) acc1 = fmaf(p, __bfloat162float(v_ptr[lane + 32u]), acc1);
    m = m_new;
  }

  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  if (lse_out && lane == 0) {
    lse_out[qrow] = (l > 0.0f) ? (m + __logf(l)) : -FLT_MAX;
  }
  bf* o_ptr = out + (b_base + i) * HD + h * D;
  bf* uo_ptr = ungated_o_out ? (ungated_o_out + (b_base + i) * HD + h * D) : nullptr;
  if (lane < D) {
    const float u0 = acc0 * inv_l;
    if (uo_ptr) uo_ptr[lane] = __float2bfloat16_rn(u0);
    const float g = sigmoid_f32(__bfloat162float(g_ptr[lane]));
    o_ptr[lane] = __float2bfloat16_rn(u0 * g);
  }
  if (lane + 32u < D) {
    const float u1 = acc1 * inv_l;
    if (uo_ptr) uo_ptr[lane + 32u] = __float2bfloat16_rn(u1);
    const float g = sigmoid_f32(__bfloat162float(g_ptr[lane + 32u]));
    o_ptr[lane + 32u] = __float2bfloat16_rn(u1 * g);
  }
}

inline unsigned grid_256(uint64_t elems) noexcept {
  const uint64_t b = (elems + 255ULL) / 256ULL;
  return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
}

inline bool launch_fused_pair_bias(
    const PfSingleApbParams& p,
    const bf* z_in,
    bf* bias_buf,
    uint64_t L2,
    cudaStream_t stream) noexcept {
  if (!z_in || !p.z_proj_w || p.H_s == 0u || p.H_s > 32u) return false;
  if (((reinterpret_cast<uintptr_t>(z_in) & 15ULL) != 0ULL) ||
      ((reinterpret_cast<uintptr_t>(p.z_proj_w) & 15ULL) != 0ULL)) {
    return false;
  }
  const uint64_t n_tiles = (L2 + 31ULL) / 32ULL;
  const unsigned grid = static_cast<unsigned>(n_tiles < 2048ULL ? n_tiles : 2048ULL);
  const auto* wp = static_cast<const bf*>(p.z_proj_w);
  if (p.C_z == 64u) {
    if (p.H_s <= 16u) {
      single_apb_fused_pair_bias_kernel<64u, 16u><<<grid, 128, 0, stream>>>(
          z_in, wp, p.ln_z_s, p.ln_z_b, bias_buf, L2, p.H_s,
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
    } else {
      single_apb_fused_pair_bias_kernel<64u, 32u><<<grid, 128, 0, stream>>>(
          z_in, wp, p.ln_z_s, p.ln_z_b, bias_buf, L2, p.H_s,
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
    }
    return true;
  }
  if (p.C_z == 128u) {
    if (p.H_s <= 16u) {
      single_apb_fused_pair_bias_kernel<128u, 16u><<<grid, 128, 0, stream>>>(
          z_in, wp, p.ln_z_s, p.ln_z_b, bias_buf, L2, p.H_s,
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
    } else {
      single_apb_fused_pair_bias_kernel<128u, 32u><<<grid, 128, 0, stream>>>(
          z_in, wp, p.ln_z_s, p.ln_z_b, bias_buf, L2, p.H_s,
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
    }
    return true;
  }
  if (p.C_z == 256u) {
    if (p.H_s <= 16u) {
      single_apb_fused_pair_bias_kernel<256u, 16u><<<grid, 128, 0, stream>>>(
          z_in, wp, p.ln_z_s, p.ln_z_b, bias_buf, L2, p.H_s,
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
    } else {
      single_apb_fused_pair_bias_kernel<256u, 32u><<<grid, 128, 0, stream>>>(
          z_in, wp, p.ln_z_s, p.ln_z_b, bias_buf, L2, p.H_s,
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
    }
    return true;
  }
#define AFM_DISPATCH_APB_WIDE_CZ(CZ_VAL)                                                  \
  if (p.C_z == (CZ_VAL)) {                                                                \
    if (p.H_s <= 16u) {                                                                   \
      single_apb_fused_pair_bias_wide_kernel<(CZ_VAL), 16u><<<grid, 128, 0, stream>>>(    \
          z_in, wp, p.ln_z_s, p.ln_z_b, bias_buf, L2, p.H_s,                              \
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);                       \
    } else {                                                                              \
      single_apb_fused_pair_bias_wide_kernel<(CZ_VAL), 32u><<<grid, 128, 0, stream>>>(    \
          z_in, wp, p.ln_z_s, p.ln_z_b, bias_buf, L2, p.H_s,                              \
          p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);                       \
    }                                                                                     \
    return true;                                                                          \
  }
  AFM_DISPATCH_APB_WIDE_CZ(320u)
  AFM_DISPATCH_APB_WIDE_CZ(384u)
  AFM_DISPATCH_APB_WIDE_CZ(448u)
  AFM_DISPATCH_APB_WIDE_CZ(512u)
#undef AFM_DISPATCH_APB_WIDE_CZ
  return false;
}

}  // namespace

int32_t pf_single_apb_fwd_launch(
    const PfSingleApbParams& p,
    const void* s_in,
    const void* s_cond,
    const void* z_in,
    const void* pair_bias_in,
    void* s_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    float* ln_stats_out,
    void* save_bias_out,
    void* save_qkvg_out,
    void* save_o_out,
    float* save_lse_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.L == 0u || p.C_s == 0u || p.H_s == 0u || p.D_s == 0u) return AFM_PF_OK;
  if (p.D_s > 64u) return AFM_PF_ERR_INVALID_ARG;
  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint64_t BL = static_cast<uint64_t>(p.B) * p.L;
  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint32_t HD = p.H_s * p.D_s;
  const uint64_t bias_b = pf_align256(static_cast<uint64_t>(p.H_s) * L2 * 2ULL);
  const uint64_t sn_b = pf_align256(BL * p.C_s * 2ULL);
  const uint64_t qkvg_b = pf_align256(BL * 4ULL * HD * 2ULL);
  const uint64_t o_b = pf_align256(BL * HD * 2ULL);
  const uint64_t need = bias_b + sn_b * (p.has_adaln ? 3ULL : 1ULL) + qkvg_b + o_b;
  if (scratch_bytes < need) return AFM_PF_ERR_OOM;

  auto* ws = static_cast<uint8_t*>(scratch);
  bf* bias_buf = reinterpret_cast<bf*>(ws);
  ws += bias_b;
  bf* s_n = reinterpret_cast<bf*>(ws);
  ws += sn_b;
  bf* s_hat = nullptr;
  bf* og_tmp = nullptr;
  if (p.has_adaln) {
    s_hat = reinterpret_cast<bf*>(ws);
    ws += sn_b;
    og_tmp = reinterpret_cast<bf*>(ws);
    ws += sn_b;
  }
  bf* qkvg = reinterpret_cast<bf*>(ws);
  ws += qkvg_b;
  bf* o_attn = reinterpret_cast<bf*>(ws);

  const bf* bias_src = nullptr;
  int32_t rc = AFM_PF_OK;
  if (p.use_precomputed_bias && pair_bias_in) {
    bias_src = static_cast<const bf*>(pair_bias_in);
  } else {
    // Fast single-launch fused LN/RMSNorm -> H_s-head pair_bias
    // (C_z in {64,128,256,320,384,448,512}, H_s <= 32).
    if (launch_fused_pair_bias(p, static_cast<const bf*>(z_in), bias_buf, L2, stream)) {
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      // Fallback chunked projection for unusual (C_z, H_s) or unaligned pointers.
      const uint64_t z_row_bytes = static_cast<uint64_t>(p.L) * p.C_z * 2ULL;
      const uint64_t z_rows_fit =
          std::max<uint64_t>(1ULL, std::min<uint64_t>(p.L, qkvg_b / pf_align256(z_row_bytes)));
      bf* z_n = qkvg;
      bf* proj_llh = o_attn;
      const uint64_t proj_chunk_rows = std::max<uint64_t>(
          1ULL, std::min<uint64_t>(z_rows_fit, o_b / pf_align256(static_cast<uint64_t>(p.L) * p.H_s * 2ULL)));
      for (uint64_t i0 = 0; i0 < p.L; i0 += proj_chunk_rows) {
        const uint64_t nr = std::min<uint64_t>(proj_chunk_rows, p.L - i0);
        const uint64_t n_pairs = nr * p.L;
        const bf* zi = static_cast<const bf*>(z_in) + i0 * p.L * p.C_z;
        rc = pf_norm_rows_launch(
            zi, z_n, nullptr, n_pairs, p.C_z,
            p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.ln_z_s, p.ln_z_b, p.eps_z, stream);
        if (rc != AFM_PF_OK) return rc;
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(n_pairs), static_cast<int>(p.H_s), static_cast<int>(p.C_z),
            z_n, static_cast<int>(p.C_z), p.z_proj_w, static_cast<int>(p.C_z),
            proj_llh, static_cast<int>(p.H_s));
        if (rc != AFM_PF_OK) return rc;
        const uint64_t tot = n_pairs * p.H_s;
        transpose_llh_to_hll_kernel<<<grid_256(tot), 256, 0, stream>>>(
            proj_llh, bias_buf, static_cast<uint32_t>(i0), static_cast<uint32_t>(nr), p.L, p.H_s);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
    }
    bias_src = bias_buf;
  }
  if (save_bias_out) {
    if (cudaMemcpyAsync(
            save_bias_out, bias_src, static_cast<size_t>(static_cast<uint64_t>(p.H_s) * L2 * 2ULL),
            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
  }

  // Normalize / AdaLN s_in -> s_n
  if (p.has_adaln) {
    rc = pf_adaln_launch(
        s_in, s_cond, s_n, s_hat, p.adaln_s_ln_s, p.adaln_g_w, p.adaln_g_b, p.adaln_b_w,
        BL, p.C_s, p.eps_s, o_attn, og_tmp, h, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_diff_gemm_nt_bf16_lt(
        h, dev, stream, cublas_ws, cublas_ws_bytes,
        static_cast<int>(BL), static_cast<int>(p.C_s), static_cast<int>(p.C_s),
        s_cond, static_cast<int>(p.C_s), p.og_w, static_cast<int>(p.C_s),
        og_tmp, static_cast<int>(p.C_s));
  } else {
    rc = pf_norm_rows_launch(
        s_in, s_n, ln_stats_out, BL, p.C_s,
        p.norm_s_kind, p.norm_s_scale, p.norm_s_offset, p.ln_s_s, p.ln_s_b, p.eps_s, stream);
  }
  if (rc != AFM_PF_OK) return rc;

  // Fused QKVG projection: qkvg[B*L, 4*HD] = s_n @ w_qkvg^T (cached cuBLASLt small-M/tile plan).
  rc = pf_diff_gemm_nt_bf16_lt(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      static_cast<int>(BL), static_cast<int>(4u * HD), static_cast<int>(p.C_s),
      s_n, static_cast<int>(p.C_s), p.w_qkvg, static_cast<int>(p.C_s),
      qkvg, static_cast<int>(4u * HD));
  if (rc != AFM_PF_OK) return rc;

  if ((p.has_q_bias && p.q_b) || (p.has_go_bias && p.g_b)) {
    add_qg_bias_kernel<<<grid_256(BL * HD), 256, 0, stream>>>(
        qkvg, p.has_q_bias ? p.q_b : nullptr, p.has_go_bias ? p.g_b : nullptr, BL, HD);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  if (save_qkvg_out) {
    if (cudaMemcpyAsync(
            save_qkvg_out, qkvg, static_cast<size_t>(BL * 4ULL * HD * 2ULL),
            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
  }

  // Attention with EXACT 1/sqrt(D_s) scaling (even when D_s=24->32 or D_s=48->64 padded).
  // Emits pre-gate (ungated) O directly to save_o_out when non-null (zero extra copy!).
  const float scale = 1.0f / sqrtf(static_cast<float>(p.D_s));
  const bool save_o_aligned =
      (save_o_out == nullptr) || ((reinterpret_cast<uintptr_t>(save_o_out) & 3ULL) == 0ULL);
  const bool tc_shape =
      (p.D_s == 24u || p.D_s == 32u || p.D_s == 48u || p.D_s == 64u) &&
      (p.B <= 65535u) && (p.H_s <= 65535u) &&
      ((reinterpret_cast<uintptr_t>(qkvg) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(o_attn) & 15ULL) == 0ULL) &&
      save_o_aligned;

  bf* ungated_o_ptr = static_cast<bf*>(save_o_out);
  if (tc_shape) {
    const float scale_log2 = scale * kLog2E;
    const int bias_aligned =
        ((p.L & 7u) == 0u && ((reinterpret_cast<uintptr_t>(bias_src) & 15ULL) == 0ULL)) ? 1 : 0;
    const uint32_t sm_count = pf_cached_sm_count(dev, stream);
    const uint32_t bq = pf_diff_small_q_bq(p.B, p.L, p.H_s, sm_count);
    const dim3 grid((p.L + bq - 1u) / bq, p.B, p.H_s);
    if (p.D_s <= 32u) {
      if (bq == 16u) {
        single_apb_tc_attn_small_q_kernel<32, 16><<<grid, 32, 0, stream>>>(
            qkvg, bias_src, seq_mask_u8, o_attn, ungated_o_ptr, save_lse_out,
            p.B, p.L, p.H_s, p.D_s, scale_log2, bias_aligned);
      } else if (bq == 32u) {
        single_apb_tc_attn_small_q_kernel<32, 32><<<grid, 64, 0, stream>>>(
            qkvg, bias_src, seq_mask_u8, o_attn, ungated_o_ptr, save_lse_out,
            p.B, p.L, p.H_s, p.D_s, scale_log2, bias_aligned);
      } else {
        single_apb_tc_attn_kernel<32><<<grid, 128, 0, stream>>>(
            qkvg, bias_src, seq_mask_u8, o_attn, ungated_o_ptr, save_lse_out,
            p.B, p.L, p.H_s, p.D_s, scale_log2, bias_aligned);
      }
    } else {
      if (bq == 16u) {
        single_apb_tc_attn_small_q_kernel<64, 16><<<grid, 32, 0, stream>>>(
            qkvg, bias_src, seq_mask_u8, o_attn, ungated_o_ptr, save_lse_out,
            p.B, p.L, p.H_s, p.D_s, scale_log2, bias_aligned);
      } else if (bq == 32u) {
        single_apb_tc_attn_small_q_kernel<64, 32><<<grid, 64, 0, stream>>>(
            qkvg, bias_src, seq_mask_u8, o_attn, ungated_o_ptr, save_lse_out,
            p.B, p.L, p.H_s, p.D_s, scale_log2, bias_aligned);
      } else {
        single_apb_tc_attn_kernel<64><<<grid, 128, 0, stream>>>(
            qkvg, bias_src, seq_mask_u8, o_attn, ungated_o_ptr, save_lse_out,
            p.B, p.L, p.H_s, p.D_s, scale_log2, bias_aligned);
      }
    }
  } else {
    const uint64_t total_qrows = static_cast<uint64_t>(p.B) * p.H_s * p.L;
    const unsigned grid = static_cast<unsigned>((total_qrows + 3ULL) / 4ULL);
    single_apb_attn_kernel<<<grid, 128, 0, stream>>>(
        qkvg, bias_src, seq_mask_u8, pair_mask_2d, o_attn, ungated_o_ptr, save_lse_out,
        p.B, p.L, p.H_s, p.D_s, scale, p.mask_bias);
  }
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  // Output projection into s_n (reusing already-consumed normalized input buffer).
  rc = pf_diff_gemm_nt_bf16_lt(
      h, dev, stream, cublas_ws, cublas_ws_bytes,
      static_cast<int>(BL), static_cast<int>(p.C_s), static_cast<int>(HD),
      o_attn, static_cast<int>(HD), p.o_w, static_cast<int>(HD),
      s_n, static_cast<int>(p.C_s));
  if (rc != AFM_PF_OK) return rc;

  return pf_gated_residual_launch(
      s_in, s_n, p.has_go_bias ? p.o_b : nullptr,
      p.has_adaln ? og_tmp : nullptr, p.has_adaln ? p.og_b : nullptr,
      s_out, BL, p.C_s, stream);
}

}  // namespace ariax_formers::pf
