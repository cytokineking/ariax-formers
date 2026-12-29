// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Phase 2A standalone Deep-MSA T0 CUDA kernels (9 <= S <= 512, C_m=256, C_z=128, L <= 2048).
// Portable across sm_80/86/89/90a/120a (mma.sync.m16n8k16 + ldmatrix + cp.async only;
// zero WGMMA/TMA/tcgen05, zero cuDNN/cuBLASLt, zero raw cudaMalloc, 0 B spills target).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tc2::trunk::deep_msa {

constexpr int kCm = 256;
constexpr int kCz = 128;
constexpr int kCo = 32;
constexpr int kHeads = 8;
constexpr int kDh = 32;
constexpr int kHidden = 1024;
constexpr float kLogitClip = 1e8f;
constexpr float kMaskBias = -1e9f;
constexpr float kOpmEps = 1e-3f;
constexpr float kAttnScale = 0.17677669529663689f;  // 1 / sqrt(32)
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kAttnScaleLog2E = 0.25503497413357206f;  // (1 / sqrt(32)) * log2(e)
constexpr float kMaskBiasLog2E = kMaskBias * kLog2E;
constexpr float kLogitClipLog2E = kLogitClip * kLog2E;

// ============================================================================
// Portable Device Math & MMA Helpers
// ============================================================================

__device__ __forceinline__ float fast_exp2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void cp_async_16b_z(uint32_t dst_smem, const void* src_gmem, bool pred) {
  uint32_t sz = pred ? 16u : 0u;
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(dst_smem), "l"(src_gmem), "r"(sz) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ float round_bf16(float x) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;\n" : "=r"(r) : "f"(x));
  return __uint_as_float(r << 16);
}

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

__device__ __forceinline__ float sigmoidf_fast(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ bool seq_ok(int i, const uint8_t* __restrict__ seq_mask) {
  return (seq_mask == nullptr) || (seq_mask[i] != 0);
}

__device__ __forceinline__ bool msa_ok(
    int s, int i, int L, const uint8_t* __restrict__ msa_mask) {
  return (msa_mask == nullptr) || (msa_mask[static_cast<int64_t>(s) * L + i] != 0);
}

__device__ __forceinline__ uint4 sanitize_u4_bf16(uint4 v) {
  auto san2 = [](uint32_t x) -> uint32_t {
    const float lo = bf16_lo(x);
    const float hi = bf16_hi(x);
    return pack_bf16x2(isfinite(lo) ? lo : 0.0f, isfinite(hi) ? hi : 0.0f);
  };
  return make_uint4(san2(v.x), san2(v.y), san2(v.z), san2(v.w));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

template <int ROW_CHUNKS>
__device__ __forceinline__ int swz(int row, int c8) {
  constexpr int kMask = (ROW_CHUNKS >= 8) ? 7 : (ROW_CHUNKS - 1);
  return row * ROW_CHUNKS + (c8 ^ (row & kMask));
}

// ============================================================================
// 1. Generic Chunked LayerNorm (C=256, 1 warp per row, row_offset-aware)
// ============================================================================

template <bool GUARD_MSA_MASK, bool GUARD_NONFINITE_MASKED>
__global__ void __launch_bounds__(128, 4) deep_ln_256_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ scale,
    const float* __restrict__ offset,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L,
    int64_t row_offset,
    int num_rows,
    float eps) {
  const int local_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (local_row >= num_rows) return;
  const int lane = threadIdx.x & 31;
  const int64_t g_row = row_offset + static_cast<int64_t>(local_row);
  const int s = static_cast<int>(g_row / L);
  const int i = static_cast<int>(g_row - static_cast<int64_t>(s) * L);

  const bool p_valid = seq_ok(i, seq_mask);
  const bool m_valid = (!GUARD_MSA_MASK) || msa_ok(s, i, L, msa_mask);
  const int64_t off = static_cast<int64_t>(local_row) * kCm + lane * 8;

  if (!p_valid) {
    *reinterpret_cast<uint4*>(y + off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }

  float vals[8];
  if constexpr (GUARD_MSA_MASK && !GUARD_NONFINITE_MASKED) {
    if (!m_valid) {
      *reinterpret_cast<uint4*>(y + off) = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
  }

  const uint4 xv = *reinterpret_cast<const uint4*>(x + off);
  const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
  float sum = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    float v = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
    if constexpr (GUARD_NONFINITE_MASKED) {
      if (!m_valid && !isfinite(v)) v = 0.0f;
    }
    vals[e] = v;
    sum += v;
  }
  const float mean = warp_sum(sum) * (1.0f / 256.0f);
  float var = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float d = vals[e] - mean;
    vals[e] = d;
    var += d * d;
  }
  const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
  uint32_t out[4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = lane * 8 + q * 2;
    out[q] = pack_bf16x2(
        vals[q * 2 + 0] * rstd * __ldg(scale + c) + __ldg(offset + c),
        vals[q * 2 + 1] * rstd * __ldg(scale + c + 1) + __ldg(offset + c + 1));
  }
  *reinterpret_cast<uint4*>(y + off) = make_uint4(out[0], out[1], out[2], out[3]);
}

// ============================================================================
// 2. Standard 2D-Tiled OPM Kernels (S >= 9, zero O(S*L) T_buf!)
// ============================================================================

// Precompute inv_norm[L, L] FP32 = valid_ij ? 1.0f / (1e-3f + sum_s mask[s,i]*mask[s,j]) : 0.
__global__ void __launch_bounds__(256, 4) deep_opm_inv_norm_kernel(
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    float* __restrict__ inv_norm,
    int S, int L) {
  __shared__ uint8_t s_mi[16][16];
  __shared__ uint8_t s_mj[16][16];

  const int tx = threadIdx.x;  // 0..15 (j_loc)
  const int ty = threadIdx.y;  // 0..15 (i_loc)
  const int i0 = blockIdx.y * 16;
  const int j0 = blockIdx.x * 16;
  const int ig = i0 + ty;
  const int jg = j0 + tx;

  int acc = 0;
  if (msa_mask == nullptr) {
    acc = S;
  } else {
    for (int s0 = 0; s0 < S; s0 += 16) {
      const int sg = s0 + ty;
      const int i_load = i0 + tx;
      const int j_load = j0 + tx;
      s_mi[ty][tx] = (sg < S && i_load < L && msa_mask[static_cast<int64_t>(sg) * L + i_load] != 0) ? 1u : 0u;
      s_mj[ty][tx] = (sg < S && j_load < L && msa_mask[static_cast<int64_t>(sg) * L + j_load] != 0) ? 1u : 0u;
      __syncthreads();
      const int sn = min(16, S - s0);
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        if (k < sn) acc += static_cast<int>(s_mi[k][ty] & s_mj[k][tx]);
      }
      __syncthreads();
    }
  }
  if (ig < L && jg < L) {
    const bool valid = seq_ok(ig, seq_mask) && seq_ok(jg, seq_mask);
    inv_norm[static_cast<int64_t>(ig) * L + jg] =
        valid ? (1.0f / (kOpmEps + static_cast<float>(acc))) : 0.0f;
  }
}

// Pack chunk l_raw[R_cur*L, 32] & r_raw[R_cur*L, 32] with bias + mask into:
//   L_buf[L, 32, N16]  and  R_buf[N16, L, 32], zero-filling pad rows/cols s in [S, N16).
__global__ void __launch_bounds__(256, 4) deep_opm_pack_lr_kernel(
    const __nv_bfloat16* __restrict__ l_raw,
    const __nv_bfloat16* __restrict__ r_raw,
    const float* __restrict__ b_l,
    const float* __restrict__ b_r,
    __nv_bfloat16* __restrict__ L_buf,
    __nv_bfloat16* __restrict__ R_buf,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int s0, int R_cur, int S, int N16, int L) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(R_cur) * L * kCo;
  if (idx < total) {
    const int c = static_cast<int>(idx & 31);
    const int64_t row = idx >> 5;
    const int sl = static_cast<int>(row / L);
    const int i = static_cast<int>(row - static_cast<int64_t>(sl) * L);
    const int s = s0 + sl;
    const bool ok = seq_ok(i, seq_mask) && msa_ok(s, i, L, msa_mask);
    const __nv_bfloat16 lv = ok ? f32_to_bf16(bf16_to_f32(l_raw[idx]) + round_bf16(__ldg(b_l + c))) : f32_to_bf16(0.0f);
    const __nv_bfloat16 rv = ok ? f32_to_bf16(bf16_to_f32(r_raw[idx]) + round_bf16(__ldg(b_r + c))) : f32_to_bf16(0.0f);
    L_buf[(static_cast<int64_t>(i) * kCo + c) * N16 + s] = lv;
    R_buf[(static_cast<int64_t>(s) * L + i) * kCo + c] = rv;
  }
}

// Zero pad slots s in [S, N16) across L_buf[L, 32, N16] and R_buf[N16, L, 32] (no cudaMemsetAsync).
__global__ void __launch_bounds__(256, 4) deep_opm_zero_pad_kernel(
    __nv_bfloat16* __restrict__ L_buf,
    __nv_bfloat16* __restrict__ R_buf,
    int S, int N16, int L) {
  const int pad = N16 - S;
  if (pad <= 0) return;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(pad) * L * kCo;
  if (idx >= total) return;
  const int c = static_cast<int>(idx & 31);
  const int64_t row = idx >> 5;
  const int sp = static_cast<int>(row / L);
  const int i = static_cast<int>(row - static_cast<int64_t>(sp) * L);
  const int s = S + sp;
  const __nv_bfloat16 z = f32_to_bf16(0.0f);
  L_buf[(static_cast<int64_t>(i) * kCo + c) * N16 + s] = z;
  R_buf[(static_cast<int64_t>(s) * L + i) * kCo + c] = z;
}

// Coalesced reorder+round: O_raw[I*32, J*32] FP32 -> O_flat[I*J, 1024] BF16.
// cr in [0..31] is contiguous in both source and destination -> 1 warp per (i, j, cl)!
__global__ void __launch_bounds__(128, 4) deep_opm_reorder_f32_to_bf16_kernel(
    const float* __restrict__ O_raw,
    __nv_bfloat16* __restrict__ O_flat,
    const uint8_t* __restrict__ seq_mask,
    int i0, int j0, int I_cur, int J_cur) {
  const int64_t row_id = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int64_t total_rows = static_cast<int64_t>(I_cur) * J_cur * kCo;
  if (row_id >= total_rows) return;
  const int cr = threadIdx.x & 31;
  const int cl = static_cast<int>(row_id & 31);
  const int64_t ij = row_id >> 5;
  const int i_loc = static_cast<int>(ij / J_cur);
  const int j_loc = static_cast<int>(ij - static_cast<int64_t>(i_loc) * J_cur);
  const bool valid = seq_ok(i0 + i_loc, seq_mask) && seq_ok(j0 + j_loc, seq_mask);
  const int64_t src_off = static_cast<int64_t>(i_loc * kCo + cl) * (static_cast<int64_t>(J_cur) * kCo) +
                          static_cast<int64_t>(j_loc) * kCo + cr;
  const int64_t dst_off = ij * kHidden + static_cast<int64_t>(cl) * kCo + cr;
  const float v = valid ? O_raw[src_off] : 0.0f;
  O_flat[dst_off] = f32_to_bf16(v);
}

// OPM epilogue matching msa_opm_tu.cu:992-1005 exactly (bias add BEFORE inv_norm multiply).
__global__ void __launch_bounds__(256, 4) deep_opm_epilogue_kernel(
    const float* __restrict__ dz_tile,
    const float* __restrict__ b_out,
    const float* __restrict__ inv_norm,
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    const uint8_t* __restrict__ seq_mask,
    int i0, int j0, int I_cur, int J_cur, int L, bool add_res) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(I_cur) * J_cur * kCz;
  if (idx >= total) return;
  const int c = static_cast<int>(idx & 127);
  const int64_t ij = idx >> 7;
  const int i_loc = static_cast<int>(ij / J_cur);
  const int j_loc = static_cast<int>(ij - static_cast<int64_t>(i_loc) * J_cur);
  const int ig = i0 + i_loc;
  const int jg = j0 + j_loc;
  const int64_t z_off = (static_cast<int64_t>(ig) * L + jg) * kCz + c;
  if (!seq_ok(ig, seq_mask) || !seq_ok(jg, seq_mask)) {
    z_out[z_off] = f32_to_bf16(0.0f);
    return;
  }
  const float bv = round_bf16(__ldg(b_out + c));
  const float inv = __ldg(inv_norm + static_cast<int64_t>(ig) * L + jg);
  float y = round_bf16((dz_tile[idx] + bv) * inv);
  if (add_res) {
    y = bf16_to_f32(z_in[z_off]) + y;
  }
  z_out[z_off] = f32_to_bf16(y);
}

// ============================================================================
// 3. Shared-Bias MSARowAttentionWithPairBias Kernels (S >= 9)
// ============================================================================

// Compute shared pair_bias[8, L, L8] BF16 ONCE per block (FP32 LN + FP32 8-head dot).
__global__ void __launch_bounds__(128, 4) deep_pair_ln_proj_pb_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w_feat2d,  // [128, 8]
    __nv_bfloat16* __restrict__ pair_bias,       // [8, L, L8]
    const uint8_t* __restrict__ seq_mask,
    int L, int L8, float eps) {
  __shared__ float sW[kHeads][kCz];  // 4 KiB
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  // Cooperatively transpose w_feat2d[128, 8] -> sW[8][128] FP32.
  {
    const int c = tid;
    #pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      sW[h][c] = bf16_to_f32(__ldg(w_feat2d + static_cast<int64_t>(c) * kHeads + h));
    }
  }
  __syncthreads();

  const int i = blockIdx.y;
  const int j = blockIdx.x * 4 + warp_id;
  if (i >= L || j >= L8) return;
  const int64_t plane_stride = static_cast<int64_t>(L) * L8;
  const int64_t row_off = static_cast<int64_t>(i) * L8 + j;

  if (j >= L || !seq_ok(i, seq_mask) || !seq_ok(j, seq_mask)) {
    if (lane < kHeads) {
      pair_bias[static_cast<int64_t>(lane) * plane_stride + row_off] = f32_to_bf16(0.0f);
    }
    return;
  }

  const int c0 = lane * 4;
  const uint2 zu = *reinterpret_cast<const uint2*>(z_in + (static_cast<int64_t>(i) * L + j) * kCz + c0);
  float v[4] = {bf16_lo(zu.x), bf16_hi(zu.x), bf16_lo(zu.y), bf16_hi(zu.y)};
  const float sum = warp_sum((v[0] + v[1]) + (v[2] + v[3]));
  const float mean = sum * (1.0f / 128.0f);
  float var = 0.0f;
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float d = v[e] - mean;
    v[e] = d;
    var += d * d;
  }
  const float rstd = rsqrtf(warp_sum(var) * (1.0f / 128.0f) + eps);
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    v[e] = v[e] * rstd * __ldg(ln_scale + c0 + e) + __ldg(ln_offset + c0 + e);
  }
  #pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    float dot = v[0] * sW[h][c0 + 0] + v[1] * sW[h][c0 + 1] +
                v[2] * sW[h][c0 + 2] + v[3] * sW[h][c0 + 3];
    dot = warp_sum(dot);
    if (lane == 0) {
      pair_bias[static_cast<int64_t>(h) * plane_stride + row_off] = f32_to_bf16(dot);
    }
  }
}

// L2-friendly tiled MSARow attention (BQ=32, BK=32, D=32, H=8, 2 warps/CTA, ~4.5 KiB SMEM).
// Grid: (R_cur, ceil(L/32), 8) -> consecutive CTAs share pair_bias[h, q_tile, :] in L2!
__global__ void __launch_bounds__(64, 4) deep_msa_row_attn_gate_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    const __nv_bfloat16* __restrict__ pair_bias,  // [8, L, L8]
    __nv_bfloat16* __restrict__ O_gated,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int s0, int L, int L8) {
  __shared__ uint4 sK[32 * 4];
  __shared__ uint4 sV[32 * 4];
  __shared__ uint32_t s_phys[64];
  __shared__ uint32_t s_live[64];
  __shared__ int s_n_phys;
  __shared__ int s_n_live;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int s_loc = blockIdx.x;
  const int s_glob = s0 + s_loc;
  const int q_blk = blockIdx.y * 32;
  const int q_row = q_blk + warp_id * 16;
  const int h = blockIdx.z;

  const int64_t s_row_base = static_cast<int64_t>(s_loc) * L;
  const int64_t pb_plane = static_cast<int64_t>(h) * L * L8;
  const int hd_off = h * kDh;

  // Pack seq_mask & msa_mask[s_glob] ONCE per CTA into 256B SMEM bitsets (L <= 2048).
  if (warp_id == 0) {
    const int n_words = (L + 31) >> 5;
    int np = 0, nl = 0;
    for (int w = lane; w < n_words; w += 32) {
      const int k0 = w << 5;
      const int rem = min(32, L - k0);
      uint32_t pm = 0u, lm = 0u;
      for (int b = 0; b < rem; ++b) {
        const bool pk = seq_ok(k0 + b, seq_mask);
        if (pk) {
          pm |= (1u << b);
          if (msa_ok(s_glob, k0 + b, L, msa_mask)) lm |= (1u << b);
        }
      }
      s_phys[w] = pm;
      s_live[w] = lm;
      np += __popc(pm);
      nl += __popc(lm);
    }
    np = warp_sum_i32(np);
    nl = warp_sum_i32(nl);
    if (lane == 0) {
      s_n_phys = np;
      s_n_live = nl;
    }
  }
  __syncthreads();

  const int n_phys = s_n_phys;
  const int n_live = s_n_live;
  const int r_lo = q_row + g;
  const int r_hi = r_lo + 8;
  const bool lo_ok = (r_lo < L) && (((s_phys[r_lo >> 5] >> (r_lo & 31)) & 1u) != 0u);
  const bool hi_ok = (r_hi < L) && (((s_phys[r_hi >> 5] >> (r_hi & 31)) & 1u) != 0u);

  if (n_phys == 0) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      if (r_lo < L) *reinterpret_cast<uint32_t*>(O_gated + (s_row_base + r_lo) * kCm + hd_off + d0) = 0u;
      if (r_hi < L) *reinterpret_cast<uint32_t*>(O_gated + (s_row_base + r_hi) * kCm + hd_off + d0) = 0u;
    }
    return;
  }

  // Exact uniform 1/n_phys attention over finite physically valid V for all-logically-masked rows.
  if (n_live == 0) {
    const float inv_p = 1.0f / static_cast<float>(n_phys);
    float acc_u[4][2];
    #pragma unroll
    for (int q = 0; q < 4; ++q) { acc_u[q][0] = 0.0f; acc_u[q][1] = 0.0f; }
    for (int kj = 0; kj < L; ++kj) {
      if (((s_phys[kj >> 5] >> (kj & 31)) & 1u) == 0u) continue;
      const int64_t v_row = (s_row_base + kj) * kCm + hd_off;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        const uint32_t vv = *reinterpret_cast<const uint32_t*>(V + v_row + d0);
        const float v0 = bf16_lo(vv), v1 = bf16_hi(vv);
        acc_u[q][0] += isfinite(v0) ? v0 : 0.0f;
        acc_u[q][1] += isfinite(v1) ? v1 : 0.0f;
      }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
      const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
      const float o0 = acc_u[q][0] * inv_p;
      const float o1 = acc_u[q][1] * inv_p;
      if (r_lo < L) {
        const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
        uint32_t out = 0u;
        if (lo_ok) {
          const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
          const float g0 = isfinite(bf16_lo(gv)) ? bf16_lo(gv) : 0.0f;
          const float g1 = isfinite(bf16_hi(gv)) ? bf16_hi(gv) : 0.0f;
          out = pack_bf16x2(o0 * sigmoidf_fast(g0 + gb0), o1 * sigmoidf_fast(g1 + gb1));
        }
        *reinterpret_cast<uint32_t*>(O_gated + off) = out;
      }
      if (r_hi < L) {
        const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
        uint32_t out = 0u;
        if (hi_ok) {
          const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
          const float g0 = isfinite(bf16_lo(gv)) ? bf16_lo(gv) : 0.0f;
          const float g1 = isfinite(bf16_hi(gv)) ? bf16_hi(gv) : 0.0f;
          out = pack_bf16x2(o0 * sigmoidf_fast(g0 + gb0), o1 * sigmoidf_fast(g1 + gb1));
        }
        *reinterpret_cast<uint32_t*>(O_gated + off) = out;
      }
    }
    return;
  }

  #pragma unroll
  for (int idx = tid; idx < 32 * 4; idx += 64) {
    const int r = idx >> 2;
    const int c8 = idx & 3;
    const int qi = q_blk + r;
    const bool p_ok = (qi < L) && (((s_phys[qi >> 5] >> (qi & 31)) & 1u) != 0u);
    const bool l_ok = p_ok && (((s_live[qi >> 5] >> (qi & 31)) & 1u) != 0u);
    uint4 qv = p_ok ? *reinterpret_cast<const uint4*>(
                          Q + (s_row_base + qi) * kCm + hd_off + c8 * 8)
                    : make_uint4(0u, 0u, 0u, 0u);
    if (p_ok && !l_ok) qv = sanitize_u4_bf16(qv);
    sK[swz<4>(r, c8)] = qv;
  }
  __syncthreads();

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  uint32_t q_frag[2][4];
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    ldmatrix_x4(q_frag[kk], smem_u32(&sK[swz<4>(warp_id * 16 + lm_r, kk * 2 + lm_c8)]));
  }
  __syncthreads();

  float acc_o[4][4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) acc_o[q][0] = acc_o[q][1] = acc_o[q][2] = acc_o[q][3] = 0.0f;
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;

  const __nv_bfloat16* pb_lo = pair_bias + pb_plane + static_cast<int64_t>(lo_ok ? r_lo : 0) * L8;
  const __nv_bfloat16* pb_hi = pair_bias + pb_plane + static_cast<int64_t>(hi_ok ? r_hi : 0) * L8;

  for (int k0 = 0; k0 < L; k0 += 32) {
    const uint32_t pw = s_phys[k0 >> 5];
    const uint32_t lw = s_live[k0 >> 5];
    #pragma unroll
    for (int idx = tid; idx < 32 * 4; idx += 64) {
      const int r = idx >> 2;
      const int c8 = idx & 3;
      const int kj = k0 + r;
      const bool l_ok = (kj < L) && (((lw >> r) & 1u) != 0u);
      const int64_t off = (s_row_base + (l_ok ? kj : 0)) * kCm + hd_off + c8 * 8;
      sK[swz<4>(r, c8)] = l_ok ? *reinterpret_cast<const uint4*>(K + off) : make_uint4(0u, 0u, 0u, 0u);
      sV[swz<4>(r, c8)] = l_ok ? *reinterpret_cast<const uint4*>(V + off) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float acc_s[4][4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) acc_s[q][0] = acc_s[q][1] = acc_s[q][2] = acc_s[q][3] = 0.0f;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(&sK[swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_s[np * 2 + 0], q_frag[kk], b0, acc_s[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_s[np * 2 + 1], q_frag[kk], b1, acc_s[np * 2 + 1]);
      }
    }

    float rmax_lo = -INFINITY, rmax_hi = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kr0 = j * 8 + 2 * t;
      const int kg0 = k0 + kr0;
      const bool p0 = (kg0 < L) && (((pw >> kr0) & 1u) != 0u);
      const bool p1 = (kg0 + 1 < L) && (((pw >> (kr0 + 1)) & 1u) != 0u);
      const float mb0 = (p0 && (((lw >> kr0) & 1u) != 0u)) ? 0.0f : kMaskBias;
      const float mb1 = (p1 && (((lw >> (kr0 + 1)) & 1u) != 0u)) ? 0.0f : kMaskBias;
      float pb_l0 = 0.0f, pb_l1 = 0.0f, pb_h0 = 0.0f, pb_h1 = 0.0f;
      if (lo_ok && (p0 || p1)) {
        const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(pb_lo + kg0));
        pb_l0 = p0 ? bf16_lo(u) : 0.0f;
        pb_l1 = p1 ? bf16_hi(u) : 0.0f;
      }
      if (hi_ok && (p0 || p1)) {
        const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(pb_hi + kg0));
        pb_h0 = p0 ? bf16_lo(u) : 0.0f;
        pb_h1 = p1 ? bf16_hi(u) : 0.0f;
      }
      const float s0 = p0 ? fminf(fmaxf(acc_s[j][0] * kAttnScale + pb_l0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
      const float s1 = p1 ? fminf(fmaxf(acc_s[j][1] * kAttnScale + pb_l1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
      const float s2 = p0 ? fminf(fmaxf(acc_s[j][2] * kAttnScale + pb_h0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
      const float s3 = p1 ? fminf(fmaxf(acc_s[j][3] * kAttnScale + pb_h1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
      acc_s[j][0] = s0; acc_s[j][1] = s1; acc_s[j][2] = s2; acc_s[j][3] = s3;
      rmax_lo = fmaxf(rmax_lo, fmaxf(s0, s1));
      rmax_hi = fmaxf(rmax_hi, fmaxf(s2, s3));
    }
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));
    const float m_new_lo = fmaxf(m_lo, rmax_lo);
    const float m_new_hi = fmaxf(m_hi, rmax_hi);
    const float alpha_lo = (m_lo == -INFINITY || m_new_lo == -INFINITY) ? 0.0f : expf(m_lo - m_new_lo);
    const float alpha_hi = (m_hi == -INFINITY || m_new_hi == -INFINITY) ? 0.0f : expf(m_hi - m_new_hi);
    l_lo *= alpha_lo;
    l_hi *= alpha_hi;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      acc_o[q][0] *= alpha_lo; acc_o[q][1] *= alpha_lo;
      acc_o[q][2] *= alpha_hi; acc_o[q][3] *= alpha_hi;
    }

    uint32_t p_frag[2][4];
    float lsum_lo = 0.0f, lsum_hi = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kr0 = j * 8 + 2 * t;
      const bool p0 = (k0 + kr0 < L) && (((pw >> kr0) & 1u) != 0u);
      const bool p1 = (k0 + kr0 + 1 < L) && (((pw >> (kr0 + 1)) & 1u) != 0u);
      const float p_l0 = (p0 && m_new_lo > -INFINITY) ? round_bf16(expf(acc_s[j][0] - m_new_lo)) : 0.0f;
      const float p_l1 = (p1 && m_new_lo > -INFINITY) ? round_bf16(expf(acc_s[j][1] - m_new_lo)) : 0.0f;
      const float p_h0 = (p0 && m_new_hi > -INFINITY) ? round_bf16(expf(acc_s[j][2] - m_new_hi)) : 0.0f;
      const float p_h1 = (p1 && m_new_hi > -INFINITY) ? round_bf16(expf(acc_s[j][3] - m_new_hi)) : 0.0f;
      lsum_lo += p_l0 + p_l1;
      lsum_hi += p_h0 + p_h1;
      const int kt = j >> 1;
      if ((j & 1) == 0) {
        p_frag[kt][0] = pack_bf16x2(p_l0, p_l1);
        p_frag[kt][1] = pack_bf16x2(p_h0, p_h1);
      } else {
        p_frag[kt][2] = pack_bf16x2(p_l0, p_l1);
        p_frag[kt][3] = pack_bf16x2(p_h0, p_h1);
      }
    }
    lsum_lo += __shfl_xor_sync(0xffffffffu, lsum_lo, 1);
    lsum_lo += __shfl_xor_sync(0xffffffffu, lsum_lo, 2);
    lsum_hi += __shfl_xor_sync(0xffffffffu, lsum_hi, 1);
    lsum_hi += __shfl_xor_sync(0xffffffffu, lsum_hi, 2);
    l_lo += lsum_lo;
    l_hi += lsum_hi;
    m_lo = m_new_lo;
    m_hi = m_new_hi;

    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sV[swz<4>(kt * 16 + lm_r, np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_o[np * 2 + 0], p_frag[kt], b0, acc_o[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_o[np * 2 + 1], p_frag[kt], b1, acc_o[np * 2 + 1]);
      }
    }
    __syncthreads();
  }

  const float inv_l_lo = (lo_ok && l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv_l_hi = (hi_ok && l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  const bool lo_live = lo_ok && (((s_live[r_lo >> 5] >> (r_lo & 31)) & 1u) != 0u);
  const bool hi_live = hi_ok && (((s_live[r_hi >> 5] >> (r_hi & 31)) & 1u) != 0u);
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int d0 = q * 8 + 2 * t;
    const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
    const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
    if (r_lo < L) {
      const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
      uint32_t out = 0u;
      if (lo_ok) {
        uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
        float g0 = bf16_lo(gv), g1 = bf16_hi(gv);
        if (!lo_live) { if (!isfinite(g0)) g0 = 0.0f; if (!isfinite(g1)) g1 = 0.0f; }
        out = pack_bf16x2(acc_o[q][0] * inv_l_lo * sigmoidf_fast(g0 + gb0),
                          acc_o[q][1] * inv_l_lo * sigmoidf_fast(g1 + gb1));
      }
      *reinterpret_cast<uint32_t*>(O_gated + off) = out;
    }
    if (r_hi < L) {
      const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
      uint32_t out = 0u;
      if (hi_ok) {
        uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
        float g0 = bf16_lo(gv), g1 = bf16_hi(gv);
        if (!hi_live) { if (!isfinite(g0)) g0 = 0.0f; if (!isfinite(g1)) g1 = 0.0f; }
        out = pack_bf16x2(acc_o[q][2] * inv_l_hi * sigmoidf_fast(g0 + gb0),
                          acc_o[q][3] * inv_l_hi * sigmoidf_fast(g1 + gb1));
      }
      *reinterpret_cast<uint32_t*>(O_gated + off) = out;
    }
  }
}

// ============================================================================
// 4. Transpose-Free B_L-Chunked MSAColumnAttention Kernels (S >= 9)
// ============================================================================

// Fused LN(m_work[:, l0:l0+U_cur, :]) + transpose -> xn_T[U_cur, S, 256] BF16.
// Exact GUARD_NONFINITE_MASKED semantics matching msa_col_fwd_native:6953.
__global__ void __launch_bounds__(128, 4) deep_msacol_ln_transpose_in_kernel(
    const __nv_bfloat16* __restrict__ m_work,  // [S, L, 256]
    __nv_bfloat16* __restrict__ xn_T,          // [U_cur, S, 256]
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int l0, int U_cur, int S, int L, float eps) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int M_u = U_cur * S;
  if (row >= M_u) return;
  const int lane = threadIdx.x & 31;
  const int u = row / S;
  const int s = row - u * S;
  const int i = l0 + u;
  const int64_t dst_off = static_cast<int64_t>(row) * kCm + lane * 8;
  if (!seq_ok(i, seq_mask)) {
    *reinterpret_cast<uint4*>(xn_T + dst_off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const bool m_ok = msa_ok(s, i, L, msa_mask);
  const int64_t src_off = (static_cast<int64_t>(s) * L + i) * kCm + lane * 8;
  const uint4 xv = *reinterpret_cast<const uint4*>(m_work + src_off);
  const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
  float vals[8];
  float sum = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    float v = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
    if (!m_ok && !isfinite(v)) v = 0.0f;
    vals[e] = v;
    sum += v;
  }
  const float mean = warp_sum(sum) * (1.0f / 256.0f);
  float var = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float d = vals[e] - mean;
    vals[e] = d;
    var += d * d;
  }
  const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
  uint32_t out[4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = lane * 8 + q * 2;
    out[q] = pack_bf16x2(
        vals[q * 2 + 0] * rstd * __ldg(ln_scale + c) + __ldg(ln_offset + c),
        vals[q * 2 + 1] * rstd * __ldg(ln_scale + c + 1) + __ldg(ln_offset + c + 1));
  }
  *reinterpret_cast<uint4*>(xn_T + dst_off) = make_uint4(out[0], out[1], out[2], out[3]);
}

// Tiled MSACol FlashAttention over the COMPLETE S axis (S <= 512, NO chunking along softmax!).
// Uses exact 1.0f / S all-masked column semantics (NOT hardcoded 0.5!).
// Grid: (ceil(S/32), U_cur * 8), blockDim = 64 (2 warps, BQ=32, BK=32, D=32).
__global__ void __launch_bounds__(64, 4) deep_msa_col_attn_gate_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q,  // [U_cur, S, 256]
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    __nv_bfloat16* __restrict__ O_T,      // [U_cur, S, 256]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int l0, int S, int L) {
  __shared__ uint4 sK[32 * 4];
  __shared__ uint4 sV[32 * 4];
  __shared__ uint32_t s_live[16];  // up to 512 MSA rows
  __shared__ int s_n_live;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int q_blk = blockIdx.x * 32;
  const int q_row = q_blk + warp_id * 16;
  const int uh = blockIdx.y;
  const int u = uh >> 3;
  const int h = uh & 7;
  const int i_col = l0 + u;
  const int64_t u_row_base = static_cast<int64_t>(u) * S;
  const int hd_off = h * kDh;

  const int r_lo = q_row + g;
  const int r_hi = r_lo + 8;

  if (!seq_ok(i_col, seq_mask)) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      if (r_lo < S) *reinterpret_cast<uint32_t*>(O_T + (u_row_base + r_lo) * kCm + hd_off + d0) = 0u;
      if (r_hi < S) *reinterpret_cast<uint32_t*>(O_T + (u_row_base + r_hi) * kCm + hd_off + d0) = 0u;
    }
    return;
  }

  // Pack column mask msa_mask[0..S-1, i_col] ONCE per CTA (S <= 512 -> 16 uint32 words).
  if (warp_id == 0) {
    const int n_words = (S + 31) >> 5;
    int nl = 0;
    if (lane < n_words) {
      const int k0 = lane << 5;
      const int rem = min(32, S - k0);
      uint32_t lm = 0u;
      for (int b = 0; b < rem; ++b) {
        if (msa_ok(k0 + b, i_col, L, msa_mask)) lm |= (1u << b);
      }
      s_live[lane] = lm;
      nl = __popc(lm);
    }
    nl = warp_sum_i32(nl);
    if (lane == 0) s_n_live = nl;
  }
  __syncthreads();

  // Exact all-masked column rule: uniform 1/S average over all S finite V slots!
  if (s_n_live == 0) {
    const float inv_s = 1.0f / static_cast<float>(S);
    float acc_u[4][2];
    #pragma unroll
    for (int q = 0; q < 4; ++q) { acc_u[q][0] = 0.0f; acc_u[q][1] = 0.0f; }
    for (int sj = 0; sj < S; ++sj) {
      const int64_t v_row = (u_row_base + sj) * kCm + hd_off;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        const uint32_t vv = *reinterpret_cast<const uint32_t*>(V + v_row + d0);
        const float v0 = bf16_lo(vv), v1 = bf16_hi(vv);
        acc_u[q][0] += isfinite(v0) ? v0 : 0.0f;
        acc_u[q][1] += isfinite(v1) ? v1 : 0.0f;
      }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
      const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
      const float o0 = acc_u[q][0] * inv_s;
      const float o1 = acc_u[q][1] * inv_s;
      if (r_lo < S) {
        const int64_t off = (u_row_base + r_lo) * kCm + hd_off + d0;
        const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
        const float g0 = isfinite(bf16_lo(gv)) ? bf16_lo(gv) : 0.0f;
        const float g1 = isfinite(bf16_hi(gv)) ? bf16_hi(gv) : 0.0f;
        *reinterpret_cast<uint32_t*>(O_T + off) =
            pack_bf16x2(o0 * sigmoidf_fast(g0 + gb0), o1 * sigmoidf_fast(g1 + gb1));
      }
      if (r_hi < S) {
        const int64_t off = (u_row_base + r_hi) * kCm + hd_off + d0;
        const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
        const float g0 = isfinite(bf16_lo(gv)) ? bf16_lo(gv) : 0.0f;
        const float g1 = isfinite(bf16_hi(gv)) ? bf16_hi(gv) : 0.0f;
        *reinterpret_cast<uint32_t*>(O_T + off) =
            pack_bf16x2(o0 * sigmoidf_fast(g0 + gb0), o1 * sigmoidf_fast(g1 + gb1));
      }
    }
    return;
  }

  #pragma unroll
  for (int idx = tid; idx < 32 * 4; idx += 64) {
    const int r = idx >> 2;
    const int c8 = idx & 3;
    const int qs = q_blk + r;
    const bool in_b = (qs < S);
    const bool l_ok = in_b && (((s_live[qs >> 5] >> (qs & 31)) & 1u) != 0u);
    uint4 qv = in_b ? *reinterpret_cast<const uint4*>(
                          Q + (u_row_base + qs) * kCm + hd_off + c8 * 8)
                    : make_uint4(0u, 0u, 0u, 0u);
    if (in_b && !l_ok) qv = sanitize_u4_bf16(qv);
    sK[swz<4>(r, c8)] = qv;
  }
  __syncthreads();

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  uint32_t q_frag[2][4];
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    ldmatrix_x4(q_frag[kk], smem_u32(&sK[swz<4>(warp_id * 16 + lm_r, kk * 2 + lm_c8)]));
  }
  __syncthreads();

  float acc_o[4][4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) acc_o[q][0] = acc_o[q][1] = acc_o[q][2] = acc_o[q][3] = 0.0f;
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;

  for (int k0 = 0; k0 < S; k0 += 32) {
    const uint32_t lw = s_live[k0 >> 5];
    #pragma unroll
    for (int idx = tid; idx < 32 * 4; idx += 64) {
      const int r = idx >> 2;
      const int c8 = idx & 3;
      const int ks = k0 + r;
      const bool l_ok = (ks < S) && (((lw >> r) & 1u) != 0u);
      const int64_t off = (u_row_base + (l_ok ? ks : 0)) * kCm + hd_off + c8 * 8;
      sK[swz<4>(r, c8)] = l_ok ? *reinterpret_cast<const uint4*>(K + off) : make_uint4(0u, 0u, 0u, 0u);
      sV[swz<4>(r, c8)] = l_ok ? *reinterpret_cast<const uint4*>(V + off) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float acc_s[4][4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) acc_s[q][0] = acc_s[q][1] = acc_s[q][2] = acc_s[q][3] = 0.0f;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4(bf, smem_u32(&sK[swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_s[np * 2 + 0], q_frag[kk], b0, acc_s[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_s[np * 2 + 1], q_frag[kk], b1, acc_s[np * 2 + 1]);
      }
    }

    float rmax_lo = -INFINITY, rmax_hi = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kr0 = j * 8 + 2 * t;
      const int ks0 = k0 + kr0;
      const bool p0 = (ks0 < S);
      const bool p1 = (ks0 + 1 < S);
      const float mb0 = (p0 && (((lw >> kr0) & 1u) != 0u)) ? 0.0f : kMaskBias;
      const float mb1 = (p1 && (((lw >> (kr0 + 1)) & 1u) != 0u)) ? 0.0f : kMaskBias;
      const float s0 = p0 ? fminf(fmaxf(acc_s[j][0] * kAttnScale + mb0, -kLogitClip), kLogitClip) : -INFINITY;
      const float s1 = p1 ? fminf(fmaxf(acc_s[j][1] * kAttnScale + mb1, -kLogitClip), kLogitClip) : -INFINITY;
      const float s2 = p0 ? fminf(fmaxf(acc_s[j][2] * kAttnScale + mb0, -kLogitClip), kLogitClip) : -INFINITY;
      const float s3 = p1 ? fminf(fmaxf(acc_s[j][3] * kAttnScale + mb1, -kLogitClip), kLogitClip) : -INFINITY;
      acc_s[j][0] = s0; acc_s[j][1] = s1; acc_s[j][2] = s2; acc_s[j][3] = s3;
      rmax_lo = fmaxf(rmax_lo, fmaxf(s0, s1));
      rmax_hi = fmaxf(rmax_hi, fmaxf(s2, s3));
    }
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));
    const float m_new_lo = fmaxf(m_lo, rmax_lo);
    const float m_new_hi = fmaxf(m_hi, rmax_hi);
    const float alpha_lo = (m_lo == -INFINITY || m_new_lo == -INFINITY) ? 0.0f : expf(m_lo - m_new_lo);
    const float alpha_hi = (m_hi == -INFINITY || m_new_hi == -INFINITY) ? 0.0f : expf(m_hi - m_new_hi);
    l_lo *= alpha_lo;
    l_hi *= alpha_hi;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      acc_o[q][0] *= alpha_lo; acc_o[q][1] *= alpha_lo;
      acc_o[q][2] *= alpha_hi; acc_o[q][3] *= alpha_hi;
    }

    uint32_t p_frag[2][4];
    float lsum_lo = 0.0f, lsum_hi = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kr0 = j * 8 + 2 * t;
      const bool p0 = (k0 + kr0 < S);
      const bool p1 = (k0 + kr0 + 1 < S);
      const float p_l0 = (p0 && m_new_lo > -INFINITY) ? round_bf16(expf(acc_s[j][0] - m_new_lo)) : 0.0f;
      const float p_l1 = (p1 && m_new_lo > -INFINITY) ? round_bf16(expf(acc_s[j][1] - m_new_lo)) : 0.0f;
      const float p_h0 = (p0 && m_new_hi > -INFINITY) ? round_bf16(expf(acc_s[j][2] - m_new_hi)) : 0.0f;
      const float p_h1 = (p1 && m_new_hi > -INFINITY) ? round_bf16(expf(acc_s[j][3] - m_new_hi)) : 0.0f;
      lsum_lo += p_l0 + p_l1;
      lsum_hi += p_h0 + p_h1;
      const int kt = j >> 1;
      if ((j & 1) == 0) {
        p_frag[kt][0] = pack_bf16x2(p_l0, p_l1);
        p_frag[kt][1] = pack_bf16x2(p_h0, p_h1);
      } else {
        p_frag[kt][2] = pack_bf16x2(p_l0, p_l1);
        p_frag[kt][3] = pack_bf16x2(p_h0, p_h1);
      }
    }
    lsum_lo += __shfl_xor_sync(0xffffffffu, lsum_lo, 1);
    lsum_lo += __shfl_xor_sync(0xffffffffu, lsum_lo, 2);
    lsum_hi += __shfl_xor_sync(0xffffffffu, lsum_hi, 1);
    lsum_hi += __shfl_xor_sync(0xffffffffu, lsum_hi, 2);
    l_lo += lsum_lo;
    l_hi += lsum_hi;
    m_lo = m_new_lo;
    m_hi = m_new_hi;

    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sV[swz<4>(kt * 16 + lm_r, np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_o[np * 2 + 0], p_frag[kt], b0, acc_o[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_o[np * 2 + 1], p_frag[kt], b1, acc_o[np * 2 + 1]);
      }
    }
    __syncthreads();
  }

  const float inv_l_lo = (r_lo < S && l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv_l_hi = (r_hi < S && l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  const bool lo_live = (r_lo < S) && (((s_live[r_lo >> 5] >> (r_lo & 31)) & 1u) != 0u);
  const bool hi_live = (r_hi < S) && (((s_live[r_hi >> 5] >> (r_hi & 31)) & 1u) != 0u);
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int d0 = q * 8 + 2 * t;
    const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
    const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
    if (r_lo < S) {
      const int64_t off = (u_row_base + r_lo) * kCm + hd_off + d0;
      const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
      float g0 = bf16_lo(gv), g1 = bf16_hi(gv);
      if (!lo_live) { if (!isfinite(g0)) g0 = 0.0f; if (!isfinite(g1)) g1 = 0.0f; }
      *reinterpret_cast<uint32_t*>(O_T + off) =
          pack_bf16x2(acc_o[q][0] * inv_l_lo * sigmoidf_fast(g0 + gb0),
                      acc_o[q][1] * inv_l_lo * sigmoidf_fast(g1 + gb1));
    }
    if (r_hi < S) {
      const int64_t off = (u_row_base + r_hi) * kCm + hd_off + d0;
      const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
      float g0 = bf16_lo(gv), g1 = bf16_hi(gv);
      if (!hi_live) { if (!isfinite(g0)) g0 = 0.0f; if (!isfinite(g1)) g1 = 0.0f; }
      *reinterpret_cast<uint32_t*>(O_T + off) =
          pack_bf16x2(acc_o[q][2] * inv_l_hi * sigmoidf_fast(g0 + gb0),
                      acc_o[q][3] * inv_l_hi * sigmoidf_fast(g1 + gb1));
    }
  }
}

// Transpose-back + bias + in-place residual add into m_work[:, l0:l0+U_cur, :].
__global__ void __launch_bounds__(256, 4) deep_msacol_bias_res_transpose_out_kernel(
    const __nv_bfloat16* __restrict__ op_T,   // [U_cur, S, 256]
    const float* __restrict__ b_o,
    __nv_bfloat16* m_work,                    // [S, L, 256] in-place (unique thread per element!)
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int l0, int U_cur, int S, int L) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(U_cur) * S * kCm;
  if (idx >= total) return;
  const int c = static_cast<int>(idx & 255);
  const int64_t row = idx >> 8;
  const int u = static_cast<int>(row / S);
  const int s = static_cast<int>(row - static_cast<int64_t>(u) * S);
  const int i = l0 + u;
  const int64_t m_off = (static_cast<int64_t>(s) * L + i) * kCm + c;
  if (!seq_ok(i, seq_mask)) {
    m_work[m_off] = f32_to_bf16(0.0f);
    return;
  }
  const float y = round_bf16(bf16_to_f32(op_T[idx]) + round_bf16(__ldg(b_o + c)));
  float r = bf16_to_f32(m_work[m_off]);
  if (!msa_ok(s, i, L, msa_mask) && !isfinite(r)) r = 0.0f;
  m_work[m_off] = f32_to_bf16(r + y);
}

// ============================================================================
// 5. Shared In-Place Bias+Residual & MSATransition Bias+ReLU Kernels
// ============================================================================

template <bool GUARD_NONFINITE_MASKED>
__global__ void __launch_bounds__(256, 4) deep_msa_add_bias_res_inplace_kernel(
    __nv_bfloat16* m_slice,                   // [num_rows, 256] in-place (unique thread/element!)
    const __nv_bfloat16* __restrict__ op,     // [num_rows, 256]
    const float* __restrict__ bias,           // [256]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L, int64_t row_offset, int num_rows) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(num_rows) * kCm;
  if (idx >= total) return;
  const int c = static_cast<int>(idx & 255);
  const int64_t g_row = row_offset + (idx >> 8);
  const int s = static_cast<int>(g_row / L);
  const int i = static_cast<int>(g_row - static_cast<int64_t>(s) * L);
  if (!seq_ok(i, seq_mask)) {
    m_slice[idx] = f32_to_bf16(0.0f);
    return;
  }
  const float y = round_bf16(bf16_to_f32(op[idx]) + round_bf16(__ldg(bias + c)));
  float r = bf16_to_f32(m_slice[idx]);
  if constexpr (GUARD_NONFINITE_MASKED) {
    if (!msa_ok(s, i, L, msa_mask) && !isfinite(r)) r = 0.0f;
  }
  m_slice[idx] = f32_to_bf16(r + y);
}

// In-place bias + ReLU for chunked MSATransition (zero 1-bit mask in T0!).
__global__ void __launch_bounds__(256, 4) deep_msa_trans_bias_relu_kernel(
    __nv_bfloat16* h_buf,                     // [T_cur, 1024] in-place
    const float* __restrict__ b1,             // [1024]
    const uint8_t* __restrict__ seq_mask,
    int L, int64_t row_offset, int T_cur) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(T_cur) * kHidden;
  if (idx >= total) return;
  const int c = static_cast<int>(idx & 1023);
  const int64_t g_row = row_offset + (idx >> 10);
  const int i = static_cast<int>(g_row % L);
  if (!seq_ok(i, seq_mask)) {
    h_buf[idx] = f32_to_bf16(0.0f);
    return;
  }
  const float v = round_bf16(bf16_to_f32(h_buf[idx]) + round_bf16(__ldg(b1 + c)));
  h_buf[idx] = f32_to_bf16((v > 0.0f) ? v : 0.0f);
}

// ============================================================================
// 6. V2 Fused Kernels (OPM Dual-Contraction, Fused MSATrans, B_s=4 MSARow,
//    4-Warp MSACol + Vectorized Epilogues)
// ============================================================================

// Step 0 OPM: Fused LN + L/R projection + bias + mask + pad-zero + transpose into
// L_buf[L, 32, N16] and R_buf[L, 32, N16] in 1 launch (zero mn_tmp / l_tmp / r_tmp / zero_pad).
// Grid: (ceil(N16 / 32), L), Block: 128 (4 warps). Static SMEM: ~24 KiB.
__global__ void __launch_bounds__(128, 4) deep_opm_fused_ln_proj_pack_kernel(
    const __nv_bfloat16* __restrict__ m_in,   // [S, L, 256]
    const float* __restrict__ ln_s,           // [256]
    const float* __restrict__ ln_o,           // [256]
    const __nv_bfloat16* __restrict__ w_l,    // [256, 32]
    const __nv_bfloat16* __restrict__ w_r,    // [256, 32]
    const float* __restrict__ b_l,            // [32]
    const float* __restrict__ b_r,            // [32]
    __nv_bfloat16* __restrict__ L_buf,        // [L, 32, N16]
    __nv_bfloat16* __restrict__ R_buf,        // [L, 32, N16]
    const uint8_t* __restrict__ seq_mask,     // [L]
    const uint8_t* __restrict__ msa_mask,     // [S, L]
    int S, int N16, int L, float eps) {
  __shared__ uint4 sX[32 * 32];       // 16 KiB ([32, 256] BF16, reused as sOut[2][32][40])
  __shared__ uint4 sWl[2][32 * 4];    // 4 KiB
  __shared__ uint4 sWr[2][32 * 4];    // 4 KiB
  __shared__ uint32_t s_valid_mask;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int s_base = blockIdx.x * 32;
  const int i = blockIdx.y;

  auto zero_tile = [&]() {
    #pragma unroll
    for (int idx = tid; idx < 32 * 4; idx += 128) {
      const int c = idx >> 2;
      const int s8 = idx & 3;
      const int s_g = s_base + s8 * 8;
      if (s_g < N16) {
        const int64_t off = (static_cast<int64_t>(i) * kCo + c) * N16 + s_g;
        *reinterpret_cast<uint4*>(L_buf + off) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(R_buf + off) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  if (!seq_ok(i, seq_mask)) {
    zero_tile();
    return;
  }

  if (warp_id == 0) {
    const int sg = s_base + lane;
    const bool ok = (sg < S) && msa_ok(sg, i, L, msa_mask);
    const uint32_t m = __ballot_sync(0xffffffffu, ok);
    if (lane == 0) s_valid_mask = m;
  }
  __syncthreads();

  const uint32_t valid_mask = s_valid_mask;
  if (valid_mask == 0u) {
    zero_tile();
    return;
  }

  // Fused FP32 LayerNorm into swizzled sX[32, 256] BF16 (masked/pad rows skipped -> NaN-safe!).
  #pragma unroll
  for (int r = warp_id; r < 32; r += 4) {
    const int sw_c = lane ^ (r & 7);
    if (((valid_mask >> r) & 1u) == 0u) {
      sX[r * 32 + sw_c] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const int sg = s_base + r;
    const int64_t m_off = (static_cast<int64_t>(sg) * L + i) * kCm + lane * 8;
    const uint4 xv = *reinterpret_cast<const uint4*>(m_in + m_off);
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    float vals[8];
    float sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float v = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      vals[e] = v;
      sum += v;
    }
    const float mean = warp_sum(sum) * (1.0f / 256.0f);
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float d = vals[e] - mean;
      vals[e] = d;
      var += d * d;
    }
    const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
    uint32_t out[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c = lane * 8 + q * 2;
      out[q] = pack_bf16x2(
          vals[q * 2 + 0] * rstd * __ldg(ln_s + c) + __ldg(ln_o + c),
          vals[q * 2 + 1] * rstd * __ldg(ln_s + c + 1) + __ldg(ln_o + c + 1));
    }
    sX[r * 32 + sw_c] = make_uint4(out[0], out[1], out[2], out[3]);
  }

  const int wt_r = tid >> 2;  // 0..31
  const int wt_c8 = tid & 3;  // 0..3
  auto load_w = [&](int buf, int k_start) {
    const int64_t w_off = static_cast<int64_t>(k_start + wt_r) * kCo + wt_c8 * 8;
    cp_async_16b_z(smem_u32(&sWl[buf][swz<4>(wt_r, wt_c8)]), w_l + w_off, true);
    cp_async_16b_z(smem_u32(&sWr[buf][swz<4>(wt_r, wt_c8)]), w_r + w_off, true);
  };

  load_w(0, 0);
  cp_async_commit();

  const int is_r = warp_id >> 1;  // 0 = L, 1 = R
  const int wy = warp_id & 1;     // 0..1 (16 rows each)
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;

  float acc[4][4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.0f;

  for (int kt = 0; kt < 8; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < 8) {
      load_w(nxt, (kt + 1) * 32);
      cp_async_commit();
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const uint4* sW_cur = (is_r != 0) ? sWr[cur] : sWl[cur];
    const int row_a = wy * 16 + lm_r;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[4];
      const int c8_a = (kt << 2) + (kk << 1) + lm_c8;
      ldmatrix_x4(af, smem_u32(&sX[row_a * 32 + (c8_a ^ (row_a & 7))]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bf[4];
        ldmatrix_x4_trans(bf, smem_u32(&sW_cur[swz<4>(kk * 16 + lm_r, np * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc[np * 2 + 0], af, b0, acc[np * 2 + 0]);
        mma_m16n8k16_bf16(acc[np * 2 + 1], af, b1, acc[np * 2 + 1]);
      }
    }
    __syncthreads();
  }

  // Transpose [32 s, 32 c] -> sOut[2][32 c][40 s] inside dead sX (5,120 B <= 16,384 B).
  __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(sX);
  const float* b_ptr = (is_r != 0) ? b_r : b_l;
  const int r_lo = wy * 16 + g;
  const int r_hi = r_lo + 8;
  const bool ok_lo = ((valid_mask >> r_lo) & 1u) != 0u;
  const bool ok_hi = ((valid_mask >> r_hi) & 1u) != 0u;
  const __nv_bfloat16 zero_bf16 = f32_to_bf16(0.0f);
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c0 = q * 8 + 2 * t;
    const float bv0 = round_bf16(__ldg(b_ptr + c0));
    const float bv1 = round_bf16(__ldg(b_ptr + c0 + 1));
    sOut[(is_r * 32 + c0) * 40 + r_lo] = ok_lo ? f32_to_bf16(round_bf16(acc[q][0]) + bv0) : zero_bf16;
    sOut[(is_r * 32 + c0 + 1) * 40 + r_lo] = ok_lo ? f32_to_bf16(round_bf16(acc[q][1]) + bv1) : zero_bf16;
    sOut[(is_r * 32 + c0) * 40 + r_hi] = ok_hi ? f32_to_bf16(round_bf16(acc[q][2]) + bv0) : zero_bf16;
    sOut[(is_r * 32 + c0 + 1) * 40 + r_hi] = ok_hi ? f32_to_bf16(round_bf16(acc[q][3]) + bv1) : zero_bf16;
  }
  __syncthreads();

  #pragma unroll
  for (int idx = tid; idx < 2 * 32 * 4; idx += 128) {
    const int ir = idx >> 7;
    const int c = (idx >> 2) & 31;
    const int s8 = idx & 3;
    const int s_g = s_base + s8 * 8;
    if (s_g < N16) {
      const int64_t off = (static_cast<int64_t>(i) * kCo + c) * N16 + s_g;
      __nv_bfloat16* dst = (ir != 0) ? R_buf : L_buf;
      *reinterpret_cast<uint4*>(dst + off) =
          *reinterpret_cast<const uint4*>(sOut + (ir * 32 + c) * 40 + s8 * 8);
    }
  }
}

// Step 1 OPM: Register/SMEM-fused dual-contraction Tensor-Core OPM kernel.
// Eliminates O_raw (FP32) and O_flat (BF16) from HBM/L2 completely!
// Each CTA owns an (8x8) pair tile (64 pairs), looping 8x over cl_slice (CL_BLK=4 -> 128 outer
// channels per slice):
//   C1: C[32, 256] = A[32, S] @ B[256, S]^T (mma.sync.m16n8k16, double-buffered cp.async)
//   Permute+round BF16 in SMEM -> sP[64, 128] (16 KiB)
//   C2: dz[64, 128] += sP[64, 128] @ W_out_slice[128, 128] (persistent FP32 acc_dz regs)
// Exact AF2 rounding: inv_norm applied AFTER out_proj + round_bf16(b_out).
// Grid: (ceil(L/8) * ceil(L/8)) with 2D group-8 L2 swizzle. Block: 256 (8 warps). SMEM: 36 KiB.
__global__ void __launch_bounds__(256, 2) deep_opm_fused_dual_mma_kernel(
    const __nv_bfloat16* __restrict__ L_buf,  // [L, 32, N16] (pre-masked, pad-zeroed)
    const __nv_bfloat16* __restrict__ R_buf,  // [L, 32, N16] (pre-masked, pad-zeroed)
    const __nv_bfloat16* __restrict__ w_out,  // [1024, 128]
    const float* __restrict__ b_out,          // [128]
    const float* __restrict__ inv_norm,       // [L, L]
    const __nv_bfloat16* __restrict__ z_in,   // [L, L, 128]
    __nv_bfloat16* __restrict__ z_out,        // [L, L, 128]
    const uint8_t* __restrict__ seq_mask,     // [L]
    int L, int N16, bool add_res) {
  // Unioned SMEM: 2304 * 16 B = 36 KiB (2 CTAs/SM without opt-in dynamic SMEM).
  //   Phase 1 (C1): sA[0]: [0..128), sA[1]: [128..256), sB[0]: [256..1280), sB[1]: [1280..2304)
  //   Phase 2 (C2): sP: [0..1024), sW[0]: [1024..1536), sW[1]: [1536..2048)
  __shared__ uint4 s_union[2304];

  const int n_it = (L + 7) >> 3;
  const int n_jt = (L + 7) >> 3;
  constexpr int kGroupJ = 8;
  const int gid = blockIdx.x;
  const int n_per_grp = n_it * kGroupJ;
  const int grp = gid / n_per_grp;
  const int rem = gid - grp * n_per_grp;
  const int j_first = grp * kGroupJ;
  const int j_cnt = min(kGroupJ, n_jt - j_first);
  const int bj = j_first + (rem % j_cnt);
  const int bi = rem / j_cnt;
  const int i_base = bi * 8;
  const int j_base = bj * 8;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  uint32_t i_mask = 0u, j_mask = 0u;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    if (i_base + e < L && seq_ok(i_base + e, seq_mask)) i_mask |= (1u << e);
    if (j_base + e < L && seq_ok(j_base + e, seq_mask)) j_mask |= (1u << e);
  }
  if (i_mask == 0u || j_mask == 0u) {
    #pragma unroll
    for (int idx = tid; idx < 64 * 16; idx += 256) {
      const int p = idx >> 4;
      const int c8 = idx & 15;
      const int ig = i_base + (p >> 3);
      const int jg = j_base + (p & 7);
      if (ig < L && jg < L) {
        *reinterpret_cast<uint4*>(z_out + (static_cast<int64_t>(ig) * L + jg) * kCz + c8 * 8) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  uint4* sA0 = s_union;
  uint4* sA1 = s_union + 128;
  uint4* sB0 = s_union + 256;
  uint4* sB1 = s_union + 1280;
  uint4* sP = s_union;
  uint4* sW0 = s_union + 1024;
  uint4* sW1 = s_union + 1536;
  uint32_t* sP_u32 = reinterpret_cast<uint32_t*>(sP);

  const int wy1 = warp_id >> 2;  // 0..1 (16 rows of M1=32)
  const int wx1 = warp_id & 3;   // 0..3 (64 cols of N1=256)
  const int wy2 = warp_id >> 1;  // 0..3 (16 rows of M2=64)
  const int wx2 = warp_id & 1;   // 0..1 (64 cols of N2=128)

  float acc_dz[8][4];
  #pragma unroll
  for (int q = 0; q < 8; ++q) acc_dz[q][0] = acc_dz[q][1] = acc_dz[q][2] = acc_dz[q][3] = 0.0f;

  const int n_k = (N16 + 31) >> 5;

  for (int cl_slice = 0; cl_slice < 8; ++cl_slice) {
    const int cl_base = cl_slice * 4;

    auto load_ab = [&](int buf, int s0) {
      uint4* sA = (buf != 0) ? sA1 : sA0;
      uint4* sB = (buf != 0) ? sB1 : sB0;
      if (tid < 128) {
        const int r = tid >> 2;   // 0..31
        const int c8 = tid & 3;   // 0..3
        const int i_loc = r >> 2;
        const int cl_loc = r & 3;
        const int s_g = s0 + c8 * 8;
        const bool pred_a = (((i_mask >> i_loc) & 1u) != 0u) && (s_g < N16);
        const int64_t a_off = pred_a
            ? ((static_cast<int64_t>(i_base + i_loc) * kCo + (cl_base + cl_loc)) * N16 + s_g)
            : 0;
        cp_async_16b_z(smem_u32(&sA[swz<4>(r, c8)]), L_buf + a_off, pred_a);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int idx = tid + u * 256;  // 0..1023
        const int r = idx >> 2;         // 0..255
        const int c8 = idx & 3;         // 0..3
        const int j_loc = r >> 5;
        const int cr = r & 31;
        const int s_g = s0 + c8 * 8;
        const bool pred_b = (((j_mask >> j_loc) & 1u) != 0u) && (s_g < N16);
        const int64_t b_off = pred_b
            ? ((static_cast<int64_t>(j_base + j_loc) * kCo + cr) * N16 + s_g)
            : 0;
        cp_async_16b_z(smem_u32(&sB[swz<4>(r, c8)]), R_buf + b_off, pred_b);
      }
    };

    float acc_c[8][4];
    #pragma unroll
    for (int q = 0; q < 8; ++q) acc_c[q][0] = acc_c[q][1] = acc_c[q][2] = acc_c[q][3] = 0.0f;

    load_ab(0, 0);
    cp_async_commit();
    for (int kt = 0; kt < n_k; ++kt) {
      const int cur = kt & 1;
      const int nxt = cur ^ 1;
      if (kt + 1 < n_k) {
        load_ab(nxt, (kt + 1) * 32);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const uint4* sA_cur = (cur != 0) ? sA1 : sA0;
      const uint4* sB_cur = (cur != 0) ? sB1 : sB0;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4];
        ldmatrix_x4(af, smem_u32(&sA_cur[swz<4>(wy1 * 16 + lm_r, kk * 2 + lm_c8)]));
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf[4];
          ldmatrix_x4(bf, smem_u32(&sB_cur[swz<4>(wx1 * 64 + np * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_c[np * 2 + 0], af, b0, acc_c[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_c[np * 2 + 1], af, b1, acc_c[np * 2 + 1]);
        }
      }
      __syncthreads();
    }

    auto load_w = [&](int buf, int k_start) {
      uint4* sW = (buf != 0) ? sW1 : sW0;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;  // 0..511
        const int r = idx >> 4;         // 0..31
        const int c8 = idx & 15;        // 0..15
        cp_async_16b_z(
            smem_u32(&sW[swz<16>(r, c8)]),
            w_out + static_cast<int64_t>(k_start + r) * kCz + c8 * 8,
            true);
      }
    };

    // sA/sB are dead; prefetch sW0 while permuting acc_c -> sP (disjoint SMEM regions!).
    load_w(0, cl_base * kCo);
    cp_async_commit();

    const int r_lo = wy1 * 16 + g;
    const int r_hi = r_lo + 8;
    const int i_loc_lo = r_lo >> 2;
    const int cl_loc_lo = r_lo & 3;
    const int i_loc_hi = r_hi >> 2;
    const int cl_loc_hi = r_hi & 3;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int c0 = wx1 * 64 + q * 8 + 2 * t;
      const int j_loc = c0 >> 5;
      const int cr0 = c0 & 31;
      const int p_lo = i_loc_lo * 8 + j_loc;
      const int p_hi = i_loc_hi * 8 + j_loc;
      const int k_lo = cl_loc_lo * kCo + cr0;
      const int k_hi = cl_loc_hi * kCo + cr0;
      sP_u32[swz<16>(p_lo, k_lo >> 3) * 4 + ((k_lo >> 1) & 3)] =
          pack_bf16x2(acc_c[q][0], acc_c[q][1]);
      sP_u32[swz<16>(p_hi, k_hi >> 3) * 4 + ((k_hi >> 1) & 3)] =
          pack_bf16x2(acc_c[q][2], acc_c[q][3]);
    }

    // Contraction 2: dz[64, 128] += sP[64, 128] @ W_out[cl_base*32 : +128, 0:128]
    #pragma unroll
    for (int kt2 = 0; kt2 < 4; ++kt2) {
      const int cur = kt2 & 1;
      const int nxt = cur ^ 1;
      if (kt2 + 1 < 4) {
        load_w(nxt, cl_base * kCo + (kt2 + 1) * 32);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const uint4* sW_cur = (cur != 0) ? sW1 : sW0;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4];
        ldmatrix_x4(af, smem_u32(&sP[swz<16>(wy2 * 16 + lm_r, kt2 * 4 + kk * 2 + lm_c8)]));
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf[4];
          ldmatrix_x4_trans(bf, smem_u32(&sW_cur[swz<16>(kk * 16 + lm_r, wx2 * 8 + np * 2 + lm_c8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_dz[np * 2 + 0], af, b0, acc_dz[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_dz[np * 2 + 1], af, b1, acc_dz[np * 2 + 1]);
        }
      }
      if (kt2 + 1 < 4 || cl_slice + 1 < 8) {
        __syncthreads();
      }
    }
  }

  // Exact AF2 epilogue: round_bf16((dz + round_bf16(b_out)) * inv_norm) + z_in.
  const int p_lo = wy2 * 16 + g;
  const int p_hi = p_lo + 8;
  const int i_lo = i_base + (p_lo >> 3);
  const int j_lo = j_base + (p_lo & 7);
  const int i_hi = i_base + (p_hi >> 3);
  const int j_hi = j_base + (p_hi & 7);
  const bool ok_lo = (((i_mask >> (p_lo >> 3)) & 1u) != 0u) && (((j_mask >> (p_lo & 7)) & 1u) != 0u);
  const bool ok_hi = (((i_mask >> (p_hi >> 3)) & 1u) != 0u) && (((j_mask >> (p_hi & 7)) & 1u) != 0u);
  const float inv_lo = ok_lo ? __ldg(inv_norm + static_cast<int64_t>(i_lo) * L + j_lo) : 0.0f;
  const float inv_hi = ok_hi ? __ldg(inv_norm + static_cast<int64_t>(i_hi) * L + j_hi) : 0.0f;
  const bool in_lo = (i_lo < L) && (j_lo < L);
  const bool in_hi = (i_hi < L) && (j_hi < L);

  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    const int c = wx2 * 64 + q * 8 + 2 * t;
    const float bv0 = round_bf16(__ldg(b_out + c));
    const float bv1 = round_bf16(__ldg(b_out + c + 1));
    if (in_lo) {
      const int64_t off = (static_cast<int64_t>(i_lo) * L + j_lo) * kCz + c;
      uint32_t out = 0u;
      if (ok_lo) {
        float y0 = round_bf16((acc_dz[q][0] + bv0) * inv_lo);
        float y1 = round_bf16((acc_dz[q][1] + bv1) * inv_lo);
        if (add_res) {
          const uint32_t zv = *reinterpret_cast<const uint32_t*>(z_in + off);
          y0 = bf16_lo(zv) + y0;
          y1 = bf16_hi(zv) + y1;
        }
        out = pack_bf16x2(y0, y1);
      }
      *reinterpret_cast<uint32_t*>(z_out + off) = out;
    }
    if (in_hi) {
      const int64_t off = (static_cast<int64_t>(i_hi) * L + j_hi) * kCz + c;
      uint32_t out = 0u;
      if (ok_hi) {
        float y0 = round_bf16((acc_dz[q][2] + bv0) * inv_hi);
        float y1 = round_bf16((acc_dz[q][3] + bv1) * inv_hi);
        if (add_res) {
          const uint32_t zv = *reinterpret_cast<const uint32_t*>(z_in + off);
          y0 = bf16_lo(zv) + y0;
          y1 = bf16_hi(zv) + y1;
        }
        out = pack_bf16x2(y0, y1);
      }
      *reinterpret_cast<uint32_t*>(z_out + off) = out;
    }
  }
}

// Fused SMEM-resident Tensor-Core MSATransition (C_m=256, H=1024) in 1 launch!
// LN + W1 + b1 + ReLU + W2 + b2 + in-place residual; zero H=1024 HBM buffer.
// Grid: (ceil(S*L / 32)), Block: 256 (8 warps). Static SMEM: ~28 KiB.
__global__ void __launch_bounds__(256, 2) deep_msa_trans_fused_mma_kernel(
    __nv_bfloat16* m_work,                    // [S*L, 256] in-place (disjoint 32 rows/CTA)
    const float* __restrict__ ln_s,           // [256]
    const float* __restrict__ ln_o,           // [256]
    const __nv_bfloat16* __restrict__ w1,     // [256, 1024]
    const float* __restrict__ b1,             // [1024]
    const __nv_bfloat16* __restrict__ w2,     // [1024, 256]
    const float* __restrict__ b2,             // [256]
    const uint8_t* __restrict__ seq_mask,     // [L]
    int64_t total_rows, int L, float eps) {
  __shared__ uint4 sX[32 * 32];      // 16 KiB ([32, 256] BF16)
  __shared__ uint4 sH[32 * 8];       // 4 KiB  ([32, 64] BF16)
  __shared__ uint4 sW[2][32 * 8];    // 8 KiB  ([2][32, 64] BF16, reused for W1 & W2)
  __shared__ uint32_t s_in_bounds;
  __shared__ uint32_t s_valid;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 32;

  if (warp_id == 0) {
    const int64_t gr = row_base + lane;
    const bool in_b = (gr < total_rows);
    const int i = in_b ? static_cast<int>(gr % L) : 0;
    const bool ok = in_b && seq_ok(i, seq_mask);
    const uint32_t mb = __ballot_sync(0xffffffffu, in_b);
    const uint32_t mv = __ballot_sync(0xffffffffu, ok);
    if (lane == 0) {
      s_in_bounds = mb;
      s_valid = mv;
    }
  }
  __syncthreads();

  const uint32_t in_b_mask = s_in_bounds;
  const uint32_t valid_mask = s_valid;
  if (valid_mask == 0u) {
    #pragma unroll
    for (int r = warp_id; r < 32; r += 8) {
      if (((in_b_mask >> r) & 1u) != 0u) {
        *reinterpret_cast<uint4*>(m_work + (row_base + r) * kCm + lane * 8) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  // Stage 1: FP32 LayerNorm into swizzled sX[32, 256] BF16.
  #pragma unroll
  for (int r = warp_id; r < 32; r += 8) {
    const int sw_c = lane ^ (r & 7);
    if (((valid_mask >> r) & 1u) == 0u) {
      sX[r * 32 + sw_c] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const int64_t m_off = (row_base + r) * kCm + lane * 8;
    const uint4 xv = *reinterpret_cast<const uint4*>(m_work + m_off);
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    float vals[8];
    float sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float v = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      vals[e] = v;
      sum += v;
    }
    const float mean = warp_sum(sum) * (1.0f / 256.0f);
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float d = vals[e] - mean;
      vals[e] = d;
      var += d * d;
    }
    const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
    uint32_t out[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c = lane * 8 + q * 2;
      out[q] = pack_bf16x2(
          vals[q * 2 + 0] * rstd * __ldg(ln_s + c) + __ldg(ln_o + c),
          vals[q * 2 + 1] * rstd * __ldg(ln_s + c + 1) + __ldg(ln_o + c + 1));
    }
    sX[r * 32 + sw_c] = make_uint4(out[0], out[1], out[2], out[3]);
  }

  const int wy = warp_id >> 2;  // 0..1 (16 rows each)
  const int wx = warp_id & 3;   // 0..3 (16 cols each within a 64-col tile)
  const int w_r = tid >> 3;     // 0..31
  const int w_c8 = tid & 7;     // 0..7
  uint32_t* sH_u32 = reinterpret_cast<uint32_t*>(sH);

  float acc_out[4][2][4];
  #pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      acc_out[nb][q][0] = acc_out[nb][q][1] = acc_out[nb][q][2] = acc_out[nb][q][3] = 0.0f;
    }
  }

  const int r_lo = wy * 16 + g;
  const int r_hi = r_lo + 8;
  const bool val_lo = ((valid_mask >> r_lo) & 1u) != 0u;
  const bool val_hi = ((valid_mask >> r_hi) & 1u) != 0u;

  for (int h0 = 0; h0 < kHidden; h0 += 64) {
    // Sub-step A: acc_h[32, 64] = sX[32, 256] @ W1[0:256, h0:h0+64]
    cp_async_16b_z(
        smem_u32(&sW[0][swz<8>(w_r, w_c8)]),
        w1 + static_cast<int64_t>(w_r) * kHidden + h0 + w_c8 * 8,
        true);
    cp_async_commit();

    float acc_h[2][4];
    acc_h[0][0] = acc_h[0][1] = acc_h[0][2] = acc_h[0][3] = 0.0f;
    acc_h[1][0] = acc_h[1][1] = acc_h[1][2] = acc_h[1][3] = 0.0f;

    for (int kt = 0; kt < 8; ++kt) {
      const int cur = kt & 1;
      const int nxt = cur ^ 1;
      if (kt + 1 < 8) {
        cp_async_16b_z(
            smem_u32(&sW[nxt][swz<8>(w_r, w_c8)]),
            w1 + static_cast<int64_t>((kt + 1) * 32 + w_r) * kHidden + h0 + w_c8 * 8,
            true);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const int row_a = wy * 16 + lm_r;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t af[4], bf[4];
        const int c8_a = (kt << 2) + (kk << 1) + lm_c8;
        ldmatrix_x4(af, smem_u32(&sX[row_a * 32 + (c8_a ^ (row_a & 7))]));
        ldmatrix_x4_trans(bf, smem_u32(&sW[cur][swz<8>(kk * 16 + lm_r, wx * 2 + lm_c8)]));
        uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
        mma_m16n8k16_bf16(acc_h[0], af, b0, acc_h[0]);
        mma_m16n8k16_bf16(acc_h[1], af, b1, acc_h[1]);
      }
      __syncthreads();
    }

    // Overlap first W2 tile load with b1 + ReLU + BF16 pack into sH (disjoint SMEM).
    cp_async_16b_z(
        smem_u32(&sW[0][swz<8>(w_r, w_c8)]),
        w2 + static_cast<int64_t>(h0 + w_r) * kCm + w_c8 * 8,
        true);
    cp_async_commit();

    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int c0 = wx * 16 + q * 8 + 2 * t;
      const float bv0 = round_bf16(__ldg(b1 + h0 + c0));
      const float bv1 = round_bf16(__ldg(b1 + h0 + c0 + 1));
      const float vl0 = val_lo ? round_bf16(round_bf16(acc_h[q][0]) + bv0) : 0.0f;
      const float vl1 = val_lo ? round_bf16(round_bf16(acc_h[q][1]) + bv1) : 0.0f;
      const float vh0 = val_hi ? round_bf16(round_bf16(acc_h[q][2]) + bv0) : 0.0f;
      const float vh1 = val_hi ? round_bf16(round_bf16(acc_h[q][3]) + bv1) : 0.0f;
      const int c8 = c0 >> 3;
      const int c2 = (c0 >> 1) & 3;
      sH_u32[swz<8>(r_lo, c8) * 4 + c2] =
          pack_bf16x2((vl0 > 0.0f) ? vl0 : 0.0f, (vl1 > 0.0f) ? vl1 : 0.0f);
      sH_u32[swz<8>(r_hi, c8) * 4 + c2] =
          pack_bf16x2((vh0 > 0.0f) ? vh0 : 0.0f, (vh1 > 0.0f) ? vh1 : 0.0f);
    }

    // Sub-step B: acc_out[32, 256] += sH[32, 64] @ W2[h0:h0+64, 0:256]
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      #pragma unroll
      for (int kt2 = 0; kt2 < 2; ++kt2) {
        const int step = nb * 2 + kt2;
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < 8) {
          const int n_nb = (step + 1) >> 1;
          const int n_kt2 = (step + 1) & 1;
          cp_async_16b_z(
              smem_u32(&sW[nxt][swz<8>(w_r, w_c8)]),
              w2 + static_cast<int64_t>(h0 + n_kt2 * 32 + w_r) * kCm + n_nb * 64 + w_c8 * 8,
              true);
          cp_async_commit();
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t af[4], bf[4];
          ldmatrix_x4(af, smem_u32(&sH[swz<8>(wy * 16 + lm_r, kt2 * 4 + kk * 2 + lm_c8)]));
          ldmatrix_x4_trans(bf, smem_u32(&sW[cur][swz<8>(kk * 16 + lm_r, wx * 2 + lm_c8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_out[nb][0], af, b0, acc_out[nb][0]);
          mma_m16n8k16_bf16(acc_out[nb][1], af, b1, acc_out[nb][1]);
        }
        __syncthreads();
      }
    }
  }

  const bool in_lo = ((in_b_mask >> r_lo) & 1u) != 0u;
  const bool in_hi = ((in_b_mask >> r_hi) & 1u) != 0u;
  #pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int c = nb * 64 + wx * 16 + q * 8 + 2 * t;
      const float bv0 = round_bf16(__ldg(b2 + c));
      const float bv1 = round_bf16(__ldg(b2 + c + 1));
      if (in_lo) {
        const int64_t off = (row_base + r_lo) * kCm + c;
        uint32_t out = 0u;
        if (val_lo) {
          const uint32_t rv = *reinterpret_cast<const uint32_t*>(m_work + off);
          const float y0 = round_bf16(round_bf16(acc_out[nb][q][0]) + bv0);
          const float y1 = round_bf16(round_bf16(acc_out[nb][q][1]) + bv1);
          out = pack_bf16x2(bf16_lo(rv) + y0, bf16_hi(rv) + y1);
        }
        *reinterpret_cast<uint32_t*>(m_work + off) = out;
      }
      if (in_hi) {
        const int64_t off = (row_base + r_hi) * kCm + c;
        uint32_t out = 0u;
        if (val_hi) {
          const uint32_t rv = *reinterpret_cast<const uint32_t*>(m_work + off);
          const float y0 = round_bf16(round_bf16(acc_out[nb][q][2]) + bv0);
          const float y1 = round_bf16(round_bf16(acc_out[nb][q][3]) + bv1);
          out = pack_bf16x2(bf16_lo(rv) + y0, bf16_hi(rv) + y1);
        }
        *reinterpret_cast<uint32_t*>(m_work + off) = out;
      }
    }
  }
}

// V2 MSARow: B_s=4 MSA rows per CTA share 1 double-buffered pair_bias[16, 32] SMEM tile (4x cut
// in pair_bias reads!), 4 warps (128 threads), double-buffered cp.async K/V, ex2.approx.ftz.f32.
// Grid: (ceil(R_cur/4), ceil(L/16), 8), Block: 128. Static SMEM: ~35.3 KiB.
__global__ void __launch_bounds__(128, 2) deep_msa_row_attn_gate_fwd_v2_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    const __nv_bfloat16* __restrict__ pair_bias,  // [8, L, L8]
    __nv_bfloat16* __restrict__ O_gated,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int s0, int R_cur, int L, int L8) {
  __shared__ uint4 sK[2][4][32 * 4];    // 16 KiB
  __shared__ uint4 sV[2][4][32 * 4];    // 16 KiB
  __shared__ uint4 sPB[2][16 * 4];      // 2 KiB
  __shared__ uint32_t s_phys[64];
  __shared__ uint32_t s_live[4][64];
  __shared__ int s_n_phys;
  __shared__ int s_n_live[4];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int s_loc = blockIdx.x * 4 + warp_id;
  const bool s_active = (s_loc < R_cur);
  const int s_glob = s0 + (s_active ? s_loc : 0);
  const int q_blk = blockIdx.y * 16;
  const int h = blockIdx.z;

  const int64_t s_row_base = static_cast<int64_t>(s_active ? s_loc : 0) * L;
  const int64_t pb_plane = static_cast<int64_t>(h) * L * L8;
  const int hd_off = h * kDh;

  const int n_words = (L + 31) >> 5;
  int np = 0, nl = 0;
  for (int w = lane; w < n_words; w += 32) {
    const int k0 = w << 5;
    const int rem = min(32, L - k0);
    uint32_t pm = 0u, lm = 0u;
    for (int b = 0; b < rem; ++b) {
      if (seq_ok(k0 + b, seq_mask)) {
        pm |= (1u << b);
        if (s_active && msa_ok(s_glob, k0 + b, L, msa_mask)) lm |= (1u << b);
      }
    }
    if (warp_id == 0) {
      s_phys[w] = pm;
      np += __popc(pm);
    }
    if (s_active) {
      s_live[warp_id][w] = lm;
      nl += __popc(lm);
    }
  }
  if (warp_id == 0) {
    np = warp_sum_i32(np);
    if (lane == 0) s_n_phys = np;
  }
  nl = warp_sum_i32(nl);
  if (lane == 0) s_n_live[warp_id] = s_active ? nl : 0;
  __syncthreads();

  const int n_phys = s_n_phys;
  const int n_live = s_n_live[warp_id];
  const int r_lo = q_blk + g;
  const int r_hi = r_lo + 8;
  const bool lo_ok = (r_lo < L) && (((s_phys[r_lo >> 5] >> (r_lo & 31)) & 1u) != 0u);
  const bool hi_ok = (r_hi < L) && (((s_phys[r_hi >> 5] >> (r_hi & 31)) & 1u) != 0u);

  if (n_phys == 0) {
    if (s_active) {
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        if (r_lo < L) *reinterpret_cast<uint32_t*>(O_gated + (s_row_base + r_lo) * kCm + hd_off + d0) = 0u;
        if (r_hi < L) *reinterpret_cast<uint32_t*>(O_gated + (s_row_base + r_hi) * kCm + hd_off + d0) = 0u;
      }
    }
    return;
  }

  const bool run_main = s_active && (n_live > 0);
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  uint32_t q_frag[2][4];
  if (run_main) {
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = lane + u * 32;  // 0..63 (16 rows x 4 uint4s)
      const int r = idx >> 2;
      const int c8 = idx & 3;
      const int qi = q_blk + r;
      const bool p_ok = (qi < L) && (((s_phys[qi >> 5] >> (qi & 31)) & 1u) != 0u);
      const bool l_ok = p_ok && (((s_live[warp_id][qi >> 5] >> (qi & 31)) & 1u) != 0u);
      uint4 qv = p_ok ? *reinterpret_cast<const uint4*>(
                            Q + (s_row_base + qi) * kCm + hd_off + c8 * 8)
                      : make_uint4(0u, 0u, 0u, 0u);
      if (p_ok && !l_ok) qv = sanitize_u4_bf16(qv);
      sK[0][warp_id][swz<4>(r, c8)] = qv;
    }
    __syncwarp();
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      ldmatrix_x4(q_frag[kk], smem_u32(&sK[0][warp_id][swz<4>(lm_r, kk * 2 + lm_c8)]));
    }
    __syncwarp();
  }

  float acc_o[4][4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) acc_o[q][0] = acc_o[q][1] = acc_o[q][2] = acc_o[q][3] = 0.0f;
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;

  auto load_step = [&](int buf, int k0) {
    if (run_main) {
      const uint32_t lw = s_live[warp_id][k0 >> 5];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int idx = lane + u * 32;  // 0..127
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int kj = k0 + r;
        const bool l_ok = (kj < L) && (((lw >> r) & 1u) != 0u);
        const int64_t off = l_ok ? ((s_row_base + kj) * kCm + hd_off + c8 * 8) : 0;
        cp_async_16b_z(smem_u32(&sK[buf][warp_id][swz<4>(r, c8)]), K + off, l_ok);
        cp_async_16b_z(smem_u32(&sV[buf][warp_id][swz<4>(r, c8)]), V + off, l_ok);
      }
    }
    if (tid < 64) {
      const int r = tid >> 2;  // 0..15
      const int c8 = tid & 3;  // 0..3
      const int qi = q_blk + r;
      const int k_g = k0 + c8 * 8;
      const bool pb_ok = (qi < L) && (k_g < L8) && (((s_phys[qi >> 5] >> (qi & 31)) & 1u) != 0u);
      const int64_t pb_off = pb_ok ? (pb_plane + static_cast<int64_t>(qi) * L8 + k_g) : 0;
      cp_async_16b_z(smem_u32(&sPB[buf][swz<4>(r, c8)]), pair_bias + pb_off, pb_ok);
    }
  };

  const int n_k = (L + 31) >> 5;
  load_step(0, 0);
  cp_async_commit();

  for (int kt = 0; kt < n_k; ++kt) {
    const int k0 = kt << 5;
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < n_k) {
      load_step(nxt, (kt + 1) << 5);
      cp_async_commit();
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    if (run_main) {
      const uint32_t pw = s_phys[kt];
      const uint32_t lw = s_live[warp_id][kt];

      float acc_s[4][4];
      #pragma unroll
      for (int q = 0; q < 4; ++q) acc_s[q][0] = acc_s[q][1] = acc_s[q][2] = acc_s[q][3] = 0.0f;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4(bf, smem_u32(&sK[cur][warp_id][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_s[np * 2 + 0], q_frag[kk], b0, acc_s[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_s[np * 2 + 1], q_frag[kk], b1, acc_s[np * 2 + 1]);
        }
      }

      float rmax_lo = -INFINITY, rmax_hi = -INFINITY;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kr0 = j * 8 + 2 * t;
        const int kg0 = k0 + kr0;
        const bool p0 = (kg0 < L) && (((pw >> kr0) & 1u) != 0u);
        const bool p1 = (kg0 + 1 < L) && (((pw >> (kr0 + 1)) & 1u) != 0u);
        const float mb0 = (p0 && (((lw >> kr0) & 1u) != 0u)) ? 0.0f : kMaskBiasLog2E;
        const float mb1 = (p1 && (((lw >> (kr0 + 1)) & 1u) != 0u)) ? 0.0f : kMaskBiasLog2E;
        const uint32_t pb_l_u = lo_ok
            ? reinterpret_cast<const uint32_t*>(&sPB[cur][swz<4>(g, j)])[t]
            : 0u;
        const uint32_t pb_h_u = hi_ok
            ? reinterpret_cast<const uint32_t*>(&sPB[cur][swz<4>(g + 8, j)])[t]
            : 0u;
        const float pb_l0 = p0 ? (bf16_lo(pb_l_u) * kLog2E) : 0.0f;
        const float pb_l1 = p1 ? (bf16_hi(pb_l_u) * kLog2E) : 0.0f;
        const float pb_h0 = p0 ? (bf16_lo(pb_h_u) * kLog2E) : 0.0f;
        const float pb_h1 = p1 ? (bf16_hi(pb_h_u) * kLog2E) : 0.0f;
        const float sc0 = p0 ? fminf(fmaxf(acc_s[j][0] * kAttnScaleLog2E + pb_l0 + mb0, -kLogitClipLog2E), kLogitClipLog2E) : -INFINITY;
        const float sc1 = p1 ? fminf(fmaxf(acc_s[j][1] * kAttnScaleLog2E + pb_l1 + mb1, -kLogitClipLog2E), kLogitClipLog2E) : -INFINITY;
        const float sc2 = p0 ? fminf(fmaxf(acc_s[j][2] * kAttnScaleLog2E + pb_h0 + mb0, -kLogitClipLog2E), kLogitClipLog2E) : -INFINITY;
        const float sc3 = p1 ? fminf(fmaxf(acc_s[j][3] * kAttnScaleLog2E + pb_h1 + mb1, -kLogitClipLog2E), kLogitClipLog2E) : -INFINITY;
        acc_s[j][0] = sc0; acc_s[j][1] = sc1; acc_s[j][2] = sc2; acc_s[j][3] = sc3;
        rmax_lo = fmaxf(rmax_lo, fmaxf(sc0, sc1));
        rmax_hi = fmaxf(rmax_hi, fmaxf(sc2, sc3));
      }
      rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
      rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
      rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
      rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));
      const float m_new_lo = fmaxf(m_lo, rmax_lo);
      const float m_new_hi = fmaxf(m_hi, rmax_hi);
      const float alpha_lo = (m_lo == -INFINITY || m_new_lo == -INFINITY) ? 0.0f : fast_exp2f(m_lo - m_new_lo);
      const float alpha_hi = (m_hi == -INFINITY || m_new_hi == -INFINITY) ? 0.0f : fast_exp2f(m_hi - m_new_hi);
      l_lo *= alpha_lo;
      l_hi *= alpha_hi;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        acc_o[q][0] *= alpha_lo; acc_o[q][1] *= alpha_lo;
        acc_o[q][2] *= alpha_hi; acc_o[q][3] *= alpha_hi;
      }

      uint32_t p_frag[2][4];
      float lsum_lo = 0.0f, lsum_hi = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kr0 = j * 8 + 2 * t;
        const bool p0 = (k0 + kr0 < L) && (((pw >> kr0) & 1u) != 0u);
        const bool p1 = (k0 + kr0 + 1 < L) && (((pw >> (kr0 + 1)) & 1u) != 0u);
        const float p_l0 = (p0 && m_new_lo > -INFINITY) ? round_bf16(fast_exp2f(acc_s[j][0] - m_new_lo)) : 0.0f;
        const float p_l1 = (p1 && m_new_lo > -INFINITY) ? round_bf16(fast_exp2f(acc_s[j][1] - m_new_lo)) : 0.0f;
        const float p_h0 = (p0 && m_new_hi > -INFINITY) ? round_bf16(fast_exp2f(acc_s[j][2] - m_new_hi)) : 0.0f;
        const float p_h1 = (p1 && m_new_hi > -INFINITY) ? round_bf16(fast_exp2f(acc_s[j][3] - m_new_hi)) : 0.0f;
        lsum_lo += p_l0 + p_l1;
        lsum_hi += p_h0 + p_h1;
        const int kt_i = j >> 1;
        if ((j & 1) == 0) {
          p_frag[kt_i][0] = pack_bf16x2(p_l0, p_l1);
          p_frag[kt_i][1] = pack_bf16x2(p_h0, p_h1);
        } else {
          p_frag[kt_i][2] = pack_bf16x2(p_l0, p_l1);
          p_frag[kt_i][3] = pack_bf16x2(p_h0, p_h1);
        }
      }
      lsum_lo += __shfl_xor_sync(0xffffffffu, lsum_lo, 1);
      lsum_lo += __shfl_xor_sync(0xffffffffu, lsum_lo, 2);
      lsum_hi += __shfl_xor_sync(0xffffffffu, lsum_hi, 1);
      lsum_hi += __shfl_xor_sync(0xffffffffu, lsum_hi, 2);
      l_lo += lsum_lo;
      l_hi += lsum_hi;
      m_lo = m_new_lo;
      m_hi = m_new_hi;

      #pragma unroll
      for (int kt_v = 0; kt_v < 2; ++kt_v) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4_trans(bf, smem_u32(&sV[cur][warp_id][swz<4>(kt_v * 16 + lm_r, np * 2 + lm_c8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_o[np * 2 + 0], p_frag[kt_v], b0, acc_o[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_o[np * 2 + 1], p_frag[kt_v], b1, acc_o[np * 2 + 1]);
        }
      }
    }
    if (kt + 1 < n_k) {
      __syncthreads();
    }
  }

  if (!s_active) return;

  // Exact uniform 1/n_phys fallback for all-logically-masked rows (no deadlock!).
  if (n_live == 0) {
    const float inv_p = 1.0f / static_cast<float>(n_phys);
    float acc_u[4][2];
    #pragma unroll
    for (int q = 0; q < 4; ++q) { acc_u[q][0] = 0.0f; acc_u[q][1] = 0.0f; }
    for (int kj = 0; kj < L; ++kj) {
      if (((s_phys[kj >> 5] >> (kj & 31)) & 1u) == 0u) continue;
      const int64_t v_row = (s_row_base + kj) * kCm + hd_off;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        const uint32_t vv = *reinterpret_cast<const uint32_t*>(V + v_row + d0);
        const float v0 = bf16_lo(vv), v1 = bf16_hi(vv);
        acc_u[q][0] += isfinite(v0) ? v0 : 0.0f;
        acc_u[q][1] += isfinite(v1) ? v1 : 0.0f;
      }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
      const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
      const float o0 = acc_u[q][0] * inv_p;
      const float o1 = acc_u[q][1] * inv_p;
      if (r_lo < L) {
        const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
        uint32_t out = 0u;
        if (lo_ok) {
          const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
          const float g0 = isfinite(bf16_lo(gv)) ? bf16_lo(gv) : 0.0f;
          const float g1 = isfinite(bf16_hi(gv)) ? bf16_hi(gv) : 0.0f;
          out = pack_bf16x2(o0 * sigmoidf_fast(g0 + gb0), o1 * sigmoidf_fast(g1 + gb1));
        }
        *reinterpret_cast<uint32_t*>(O_gated + off) = out;
      }
      if (r_hi < L) {
        const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
        uint32_t out = 0u;
        if (hi_ok) {
          const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
          const float g0 = isfinite(bf16_lo(gv)) ? bf16_lo(gv) : 0.0f;
          const float g1 = isfinite(bf16_hi(gv)) ? bf16_hi(gv) : 0.0f;
          out = pack_bf16x2(o0 * sigmoidf_fast(g0 + gb0), o1 * sigmoidf_fast(g1 + gb1));
        }
        *reinterpret_cast<uint32_t*>(O_gated + off) = out;
      }
    }
    return;
  }

  const float inv_l_lo = (lo_ok && l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv_l_hi = (hi_ok && l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  const bool lo_live = lo_ok && (((s_live[warp_id][r_lo >> 5] >> (r_lo & 31)) & 1u) != 0u);
  const bool hi_live = hi_ok && (((s_live[warp_id][r_hi >> 5] >> (r_hi & 31)) & 1u) != 0u);
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int d0 = q * 8 + 2 * t;
    const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
    const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
    if (r_lo < L) {
      const int64_t off = (s_row_base + r_lo) * kCm + hd_off + d0;
      uint32_t out = 0u;
      if (lo_ok) {
        const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
        float g0 = bf16_lo(gv), g1 = bf16_hi(gv);
        if (!lo_live) { if (!isfinite(g0)) g0 = 0.0f; if (!isfinite(g1)) g1 = 0.0f; }
        out = pack_bf16x2(acc_o[q][0] * inv_l_lo * sigmoidf_fast(g0 + gb0),
                          acc_o[q][1] * inv_l_lo * sigmoidf_fast(g1 + gb1));
      }
      *reinterpret_cast<uint32_t*>(O_gated + off) = out;
    }
    if (r_hi < L) {
      const int64_t off = (s_row_base + r_hi) * kCm + hd_off + d0;
      uint32_t out = 0u;
      if (hi_ok) {
        const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
        float g0 = bf16_lo(gv), g1 = bf16_hi(gv);
        if (!hi_live) { if (!isfinite(g0)) g0 = 0.0f; if (!isfinite(g1)) g1 = 0.0f; }
        out = pack_bf16x2(acc_o[q][2] * inv_l_hi * sigmoidf_fast(g0 + gb0),
                          acc_o[q][3] * inv_l_hi * sigmoidf_fast(g1 + gb1));
      }
      *reinterpret_cast<uint32_t*>(O_gated + off) = out;
    }
  }
}

// V2 MSACol LN + transpose: 2D grid (ceil(U_cur/4), S) eliminates integer division.
__global__ void __launch_bounds__(128, 4) deep_msacol_ln_transpose_in_v2_kernel(
    const __nv_bfloat16* __restrict__ m_work,  // [S, L, 256]
    __nv_bfloat16* __restrict__ xn_T,          // [U_cur, S, 256]
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int l0, int U_cur, int S, int L, float eps) {
  const int u = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (u >= U_cur) return;
  const int s = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int i = l0 + u;
  const int64_t dst_off = (static_cast<int64_t>(u) * S + s) * kCm + lane * 8;
  if (!seq_ok(i, seq_mask)) {
    *reinterpret_cast<uint4*>(xn_T + dst_off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const bool m_ok = msa_ok(s, i, L, msa_mask);
  const int64_t src_off = (static_cast<int64_t>(s) * L + i) * kCm + lane * 8;
  const uint4 xv = *reinterpret_cast<const uint4*>(m_work + src_off);
  const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
  float vals[8];
  float sum = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    float v = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
    if (!m_ok && !isfinite(v)) v = 0.0f;
    vals[e] = v;
    sum += v;
  }
  const float mean = warp_sum(sum) * (1.0f / 256.0f);
  float var = 0.0f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float d = vals[e] - mean;
    vals[e] = d;
    var += d * d;
  }
  const float rstd = rsqrtf(warp_sum(var) * (1.0f / 256.0f) + eps);
  uint32_t out[4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = lane * 8 + q * 2;
    out[q] = pack_bf16x2(
        vals[q * 2 + 0] * rstd * __ldg(ln_scale + c) + __ldg(ln_offset + c),
        vals[q * 2 + 1] * rstd * __ldg(ln_scale + c + 1) + __ldg(ln_offset + c + 1));
  }
  *reinterpret_cast<uint4*>(xn_T + dst_off) = make_uint4(out[0], out[1], out[2], out[3]);
}

// V2 MSACol FlashAttention: 4 warps (BQ=64, BK=32, D=32), shared double-buffered cp.async K/V,
// ex2.approx.ftz.f32, exact 1/S all-masked column semantics.
// Grid: (ceil(S/64), U_cur * 8), Block: 128. Static SMEM: ~8.1 KiB.
__global__ void __launch_bounds__(128, 4) deep_msa_col_attn_gate_fwd_v2_kernel(
    const __nv_bfloat16* __restrict__ Q,  // [U_cur, S, 256]
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ G,
    const float* __restrict__ gating_b,
    __nv_bfloat16* __restrict__ O_T,      // [U_cur, S, 256]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int l0, int S, int L) {
  __shared__ uint4 sK[2][32 * 4];  // 4 KiB (also reused for sQ[64, 32])
  __shared__ uint4 sV[2][32 * 4];  // 4 KiB
  __shared__ uint32_t s_live[16];  // up to 512 MSA rows
  __shared__ int s_n_live;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int q_blk = blockIdx.x * 64;
  const int q_row = q_blk + warp_id * 16;
  const int uh = blockIdx.y;
  const int u = uh >> 3;
  const int h = uh & 7;
  const int i_col = l0 + u;
  const int64_t u_row_base = static_cast<int64_t>(u) * S;
  const int hd_off = h * kDh;

  const int r_lo = q_row + g;
  const int r_hi = r_lo + 8;

  if (!seq_ok(i_col, seq_mask)) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      if (r_lo < S) *reinterpret_cast<uint32_t*>(O_T + (u_row_base + r_lo) * kCm + hd_off + d0) = 0u;
      if (r_hi < S) *reinterpret_cast<uint32_t*>(O_T + (u_row_base + r_hi) * kCm + hd_off + d0) = 0u;
    }
    return;
  }

  if (warp_id == 0) {
    const int n_words = (S + 31) >> 5;
    int nl = 0;
    if (lane < n_words) {
      const int k0 = lane << 5;
      const int rem = min(32, S - k0);
      uint32_t lm = 0u;
      for (int b = 0; b < rem; ++b) {
        if (msa_ok(k0 + b, i_col, L, msa_mask)) lm |= (1u << b);
      }
      s_live[lane] = lm;
      nl = __popc(lm);
    }
    nl = warp_sum_i32(nl);
    if (lane == 0) s_n_live = nl;
  }
  __syncthreads();

  if (s_n_live == 0) {
    const float inv_s = 1.0f / static_cast<float>(S);
    float acc_u[4][2];
    #pragma unroll
    for (int q = 0; q < 4; ++q) { acc_u[q][0] = 0.0f; acc_u[q][1] = 0.0f; }
    for (int sj = 0; sj < S; ++sj) {
      const int64_t v_row = (u_row_base + sj) * kCm + hd_off;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int d0 = q * 8 + 2 * t;
        const uint32_t vv = *reinterpret_cast<const uint32_t*>(V + v_row + d0);
        const float v0 = bf16_lo(vv), v1 = bf16_hi(vv);
        acc_u[q][0] += isfinite(v0) ? v0 : 0.0f;
        acc_u[q][1] += isfinite(v1) ? v1 : 0.0f;
      }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int d0 = q * 8 + 2 * t;
      const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
      const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
      const float o0 = acc_u[q][0] * inv_s;
      const float o1 = acc_u[q][1] * inv_s;
      if (r_lo < S) {
        const int64_t off = (u_row_base + r_lo) * kCm + hd_off + d0;
        const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
        const float g0 = isfinite(bf16_lo(gv)) ? bf16_lo(gv) : 0.0f;
        const float g1 = isfinite(bf16_hi(gv)) ? bf16_hi(gv) : 0.0f;
        *reinterpret_cast<uint32_t*>(O_T + off) =
            pack_bf16x2(o0 * sigmoidf_fast(g0 + gb0), o1 * sigmoidf_fast(g1 + gb1));
      }
      if (r_hi < S) {
        const int64_t off = (u_row_base + r_hi) * kCm + hd_off + d0;
        const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
        const float g0 = isfinite(bf16_lo(gv)) ? bf16_lo(gv) : 0.0f;
        const float g1 = isfinite(bf16_hi(gv)) ? bf16_hi(gv) : 0.0f;
        *reinterpret_cast<uint32_t*>(O_T + off) =
            pack_bf16x2(o0 * sigmoidf_fast(g0 + gb0), o1 * sigmoidf_fast(g1 + gb1));
      }
    }
    return;
  }

  // Load Q[64, 32] into sK[0..1] (256 uint4s across 128 threads).
  #pragma unroll
  for (int u_i = 0; u_i < 2; ++u_i) {
    const int idx = tid + u_i * 128;
    const int r64 = idx >> 2;
    const int c8 = idx & 3;
    const int qs = q_blk + r64;
    const bool in_b = (qs < S);
    const bool l_ok = in_b && (((s_live[qs >> 5] >> (qs & 31)) & 1u) != 0u);
    uint4 qv = in_b ? *reinterpret_cast<const uint4*>(
                          Q + (u_row_base + qs) * kCm + hd_off + c8 * 8)
                    : make_uint4(0u, 0u, 0u, 0u);
    if (in_b && !l_ok) qv = sanitize_u4_bf16(qv);
    sK[r64 >> 5][swz<4>(r64 & 31, c8)] = qv;
  }
  __syncthreads();

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  uint32_t q_frag[2][4];
  const int q_half = warp_id >> 1;
  const int q_row16 = (warp_id & 1) * 16;
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    ldmatrix_x4(q_frag[kk], smem_u32(&sK[q_half][swz<4>(q_row16 + lm_r, kk * 2 + lm_c8)]));
  }
  __syncthreads();

  float acc_o[4][4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) acc_o[q][0] = acc_o[q][1] = acc_o[q][2] = acc_o[q][3] = 0.0f;
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;

  auto load_kv = [&](int buf, int k0) {
    const uint32_t lw = s_live[k0 >> 5];
    const int r = tid >> 2;
    const int c8 = tid & 3;
    const int ks = k0 + r;
    const bool l_ok = (ks < S) && (((lw >> r) & 1u) != 0u);
    const int64_t off = l_ok ? ((u_row_base + ks) * kCm + hd_off + c8 * 8) : 0;
    cp_async_16b_z(smem_u32(&sK[buf][swz<4>(r, c8)]), K + off, l_ok);
    cp_async_16b_z(smem_u32(&sV[buf][swz<4>(r, c8)]), V + off, l_ok);
  };

  const int n_k = (S + 31) >> 5;
  load_kv(0, 0);
  cp_async_commit();

  for (int kt = 0; kt < n_k; ++kt) {
    const int k0 = kt << 5;
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < n_k) {
      load_kv(nxt, (kt + 1) << 5);
      cp_async_commit();
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    if (q_row < S) {
      const uint32_t lw = s_live[kt];
      float acc_s[4][4];
      #pragma unroll
      for (int q = 0; q < 4; ++q) acc_s[q][0] = acc_s[q][1] = acc_s[q][2] = acc_s[q][3] = 0.0f;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4(bf, smem_u32(&sK[cur][swz<4>(np * 16 + bt_n, kk * 2 + bt_k8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_s[np * 2 + 0], q_frag[kk], b0, acc_s[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_s[np * 2 + 1], q_frag[kk], b1, acc_s[np * 2 + 1]);
        }
      }

      float rmax_lo = -INFINITY, rmax_hi = -INFINITY;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kr0 = j * 8 + 2 * t;
        const int ks0 = k0 + kr0;
        const bool p0 = (ks0 < S);
        const bool p1 = (ks0 + 1 < S);
        const float mb0 = (p0 && (((lw >> kr0) & 1u) != 0u)) ? 0.0f : kMaskBiasLog2E;
        const float mb1 = (p1 && (((lw >> (kr0 + 1)) & 1u) != 0u)) ? 0.0f : kMaskBiasLog2E;
        const float s0 = p0 ? fminf(fmaxf(acc_s[j][0] * kAttnScaleLog2E + mb0, -kLogitClipLog2E), kLogitClipLog2E) : -INFINITY;
        const float s1 = p1 ? fminf(fmaxf(acc_s[j][1] * kAttnScaleLog2E + mb1, -kLogitClipLog2E), kLogitClipLog2E) : -INFINITY;
        const float s2 = p0 ? fminf(fmaxf(acc_s[j][2] * kAttnScaleLog2E + mb0, -kLogitClipLog2E), kLogitClipLog2E) : -INFINITY;
        const float s3 = p1 ? fminf(fmaxf(acc_s[j][3] * kAttnScaleLog2E + mb1, -kLogitClipLog2E), kLogitClipLog2E) : -INFINITY;
        acc_s[j][0] = s0; acc_s[j][1] = s1; acc_s[j][2] = s2; acc_s[j][3] = s3;
        rmax_lo = fmaxf(rmax_lo, fmaxf(s0, s1));
        rmax_hi = fmaxf(rmax_hi, fmaxf(s2, s3));
      }
      rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
      rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
      rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
      rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));
      const float m_new_lo = fmaxf(m_lo, rmax_lo);
      const float m_new_hi = fmaxf(m_hi, rmax_hi);
      const float alpha_lo = (m_lo == -INFINITY || m_new_lo == -INFINITY) ? 0.0f : fast_exp2f(m_lo - m_new_lo);
      const float alpha_hi = (m_hi == -INFINITY || m_new_hi == -INFINITY) ? 0.0f : fast_exp2f(m_hi - m_new_hi);
      l_lo *= alpha_lo;
      l_hi *= alpha_hi;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        acc_o[q][0] *= alpha_lo; acc_o[q][1] *= alpha_lo;
        acc_o[q][2] *= alpha_hi; acc_o[q][3] *= alpha_hi;
      }

      uint32_t p_frag[2][4];
      float lsum_lo = 0.0f, lsum_hi = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kr0 = j * 8 + 2 * t;
        const bool p0 = (k0 + kr0 < S);
        const bool p1 = (k0 + kr0 + 1 < S);
        const float p_l0 = (p0 && m_new_lo > -INFINITY) ? round_bf16(fast_exp2f(acc_s[j][0] - m_new_lo)) : 0.0f;
        const float p_l1 = (p1 && m_new_lo > -INFINITY) ? round_bf16(fast_exp2f(acc_s[j][1] - m_new_lo)) : 0.0f;
        const float p_h0 = (p0 && m_new_hi > -INFINITY) ? round_bf16(fast_exp2f(acc_s[j][2] - m_new_hi)) : 0.0f;
        const float p_h1 = (p1 && m_new_hi > -INFINITY) ? round_bf16(fast_exp2f(acc_s[j][3] - m_new_hi)) : 0.0f;
        lsum_lo += p_l0 + p_l1;
        lsum_hi += p_h0 + p_h1;
        const int kt_i = j >> 1;
        if ((j & 1) == 0) {
          p_frag[kt_i][0] = pack_bf16x2(p_l0, p_l1);
          p_frag[kt_i][1] = pack_bf16x2(p_h0, p_h1);
        } else {
          p_frag[kt_i][2] = pack_bf16x2(p_l0, p_l1);
          p_frag[kt_i][3] = pack_bf16x2(p_h0, p_h1);
        }
      }
      lsum_lo += __shfl_xor_sync(0xffffffffu, lsum_lo, 1);
      lsum_lo += __shfl_xor_sync(0xffffffffu, lsum_lo, 2);
      lsum_hi += __shfl_xor_sync(0xffffffffu, lsum_hi, 1);
      lsum_hi += __shfl_xor_sync(0xffffffffu, lsum_hi, 2);
      l_lo += lsum_lo;
      l_hi += lsum_hi;
      m_lo = m_new_lo;
      m_hi = m_new_hi;

      #pragma unroll
      for (int kt_v = 0; kt_v < 2; ++kt_v) {
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldmatrix_x4_trans(bf, smem_u32(&sV[cur][swz<4>(kt_v * 16 + lm_r, np * 2 + lm_c8)]));
          uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
          mma_m16n8k16_bf16(acc_o[np * 2 + 0], p_frag[kt_v], b0, acc_o[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_o[np * 2 + 1], p_frag[kt_v], b1, acc_o[np * 2 + 1]);
        }
      }
    }
    if (kt + 1 < n_k) {
      __syncthreads();
    }
  }

  if (q_row >= S) return;

  const float inv_l_lo = (r_lo < S && l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv_l_hi = (r_hi < S && l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  const bool lo_live = (r_lo < S) && (((s_live[r_lo >> 5] >> (r_lo & 31)) & 1u) != 0u);
  const bool hi_live = (r_hi < S) && (((s_live[r_hi >> 5] >> (r_hi & 31)) & 1u) != 0u);
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int d0 = q * 8 + 2 * t;
    const float gb0 = round_bf16(__ldg(gating_b + hd_off + d0));
    const float gb1 = round_bf16(__ldg(gating_b + hd_off + d0 + 1));
    if (r_lo < S) {
      const int64_t off = (u_row_base + r_lo) * kCm + hd_off + d0;
      const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
      float g0 = bf16_lo(gv), g1 = bf16_hi(gv);
      if (!lo_live) { if (!isfinite(g0)) g0 = 0.0f; if (!isfinite(g1)) g1 = 0.0f; }
      *reinterpret_cast<uint32_t*>(O_T + off) =
          pack_bf16x2(acc_o[q][0] * inv_l_lo * sigmoidf_fast(g0 + gb0),
                      acc_o[q][1] * inv_l_lo * sigmoidf_fast(g1 + gb1));
    }
    if (r_hi < S) {
      const int64_t off = (u_row_base + r_hi) * kCm + hd_off + d0;
      const uint32_t gv = *reinterpret_cast<const uint32_t*>(G + off);
      float g0 = bf16_lo(gv), g1 = bf16_hi(gv);
      if (!hi_live) { if (!isfinite(g0)) g0 = 0.0f; if (!isfinite(g1)) g1 = 0.0f; }
      *reinterpret_cast<uint32_t*>(O_T + off) =
          pack_bf16x2(acc_o[q][2] * inv_l_hi * sigmoidf_fast(g0 + gb0),
                      acc_o[q][3] * inv_l_hi * sigmoidf_fast(g1 + gb1));
    }
  }
}

// V2 vectorized uint4 MSACol transpose-back + bias + in-place residual (1 warp/row, zero div!).
// Grid: (ceil(U_cur/4), S) -> consecutive CTAs write contiguous 512B tokens in m_work[s, l0..].
__global__ void __launch_bounds__(128, 4) deep_msacol_bias_res_transpose_out_v2_kernel(
    const __nv_bfloat16* __restrict__ op_T,  // [U_cur, S, 256]
    const float* __restrict__ b_o,
    __nv_bfloat16* m_work,                   // [S, L, 256] in-place (unique warp per (s, i)!)
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int l0, int U_cur, int S, int L) {
  const int u = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (u >= U_cur) return;
  const int s = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int i = l0 + u;
  const int c0 = lane * 8;
  const int64_t m_off = (static_cast<int64_t>(s) * L + i) * kCm + c0;
  if (!seq_ok(i, seq_mask)) {
    *reinterpret_cast<uint4*>(m_work + m_off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const int64_t op_off = (static_cast<int64_t>(u) * S + s) * kCm + c0;
  const uint4 ov = *reinterpret_cast<const uint4*>(op_T + op_off);
  const uint4 mv = *reinterpret_cast<const uint4*>(m_work + m_off);
  const bool m_ok = msa_ok(s, i, L, msa_mask);
  const uint32_t op[4] = {ov.x, ov.y, ov.z, ov.w};
  const uint32_t mp[4] = {mv.x, mv.y, mv.z, mv.w};
  uint32_t out[4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = c0 + q * 2;
    const float y0 = round_bf16(bf16_lo(op[q]) + round_bf16(__ldg(b_o + c)));
    const float y1 = round_bf16(bf16_hi(op[q]) + round_bf16(__ldg(b_o + c + 1)));
    float r0 = bf16_lo(mp[q]);
    float r1 = bf16_hi(mp[q]);
    if (!m_ok) {
      if (!isfinite(r0)) r0 = 0.0f;
      if (!isfinite(r1)) r1 = 0.0f;
    }
    out[q] = pack_bf16x2(r0 + y0, r1 + y1);
  }
  *reinterpret_cast<uint4*>(m_work + m_off) = make_uint4(out[0], out[1], out[2], out[3]);
}

// V2 vectorized uint4 in-place bias + residual (1 warp/row, 8x fewer memory txns).
template <bool GUARD_NONFINITE_MASKED>
__global__ void __launch_bounds__(128, 4) deep_msa_add_bias_res_inplace_v2_kernel(
    __nv_bfloat16* m_slice,                   // [num_rows, 256] in-place (unique warp/row!)
    const __nv_bfloat16* __restrict__ op,     // [num_rows, 256]
    const float* __restrict__ bias,           // [256]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L, int64_t row_offset, int num_rows) {
  const int local_row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (local_row >= num_rows) return;
  const int lane = threadIdx.x & 31;
  const int c0 = lane * 8;
  const int64_t g_row = row_offset + local_row;
  const int s = static_cast<int>(g_row / L);
  const int i = static_cast<int>(g_row - static_cast<int64_t>(s) * L);
  const int64_t off = static_cast<int64_t>(local_row) * kCm + c0;
  if (!seq_ok(i, seq_mask)) {
    *reinterpret_cast<uint4*>(m_slice + off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const uint4 ov = *reinterpret_cast<const uint4*>(op + off);
  const uint4 mv = *reinterpret_cast<const uint4*>(m_slice + off);
  const bool m_ok = (!GUARD_NONFINITE_MASKED) || msa_ok(s, i, L, msa_mask);
  const uint32_t op_p[4] = {ov.x, ov.y, ov.z, ov.w};
  const uint32_t mp[4] = {mv.x, mv.y, mv.z, mv.w};
  uint32_t out[4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = c0 + q * 2;
    const float y0 = round_bf16(bf16_lo(op_p[q]) + round_bf16(__ldg(bias + c)));
    const float y1 = round_bf16(bf16_hi(op_p[q]) + round_bf16(__ldg(bias + c + 1)));
    float r0 = bf16_lo(mp[q]);
    float r1 = bf16_hi(mp[q]);
    if constexpr (GUARD_NONFINITE_MASKED) {
      if (!m_ok) {
        if (!isfinite(r0)) r0 = 0.0f;
        if (!isfinite(r1)) r1 = 0.0f;
      }
    }
    out[q] = pack_bf16x2(r0 + y0, r1 + y1);
  }
  *reinterpret_cast<uint4*>(m_slice + off) = make_uint4(out[0], out[1], out[2], out[3]);
}

}  // namespace tc2::trunk::deep_msa
