// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Generalized, strict-IEEE-FP32 geometry, fused Flash-IPA (O(N) HBM, zero
// N*N*H attention matrix allocation) forward + deterministic backward CUDA TU.
//
// Architectural invariants:
//   - Capture-safe: ZERO cudaMalloc/cudaFree/sync/cublasCreate calls.
//   - Deterministic backward: ZERO atomicAdd calls anywhere in this TU.
//     Block-per-query-tile pass writes dQ/dBias/d_hw_partial; block-per-key-tile
//     pass writes dK/dV; dedicated block-per-(b,i,j_tile) pass writes dZ;
//     fixed-order reduction writes d_head_weights; single-CTA-per-residue
//     pullback writes d_q_pts/d_k_pts/d_v_pts/d_rot/d_trans.
//   - Strict IEEE-FP32 for all 3D geometry, reductions, online softmax, and
//     internal workspace buffers; BF16 applies strictly to scalar/pair I/O.
//   - sm_80/86/89/90a/120a clean: pure portable CUDA C++, zero forbidden PTX,
//     dynamic SMEM always <= 37 KiB (within 48 KiB static limit).

#include "../../engine/ipa_engine.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace ariax_formers::ipa {
namespace {

struct Vec3 {
  float x;
  float y;
  float z;
};

struct Mat3 {
  float m[9];
};

__device__ __forceinline__ float ipa_bf16_to_f32(uint16_t bits) noexcept {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t ipa_f32_to_bf16_rn(float x) noexcept {
  uint32_t u = __float_as_uint(x);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float ipa_load_io(
    const void* base, int64_t idx, bool bf16) noexcept {
  if (bf16) {
    return ipa_bf16_to_f32(static_cast<const uint16_t*>(base)[idx]);
  }
  return static_cast<const float*>(base)[idx];
}

__device__ __forceinline__ void ipa_store_io(
    void* base, int64_t idx, float val, bool bf16) noexcept {
  if (bf16) {
    static_cast<uint16_t*>(base)[idx] = ipa_f32_to_bf16_rn(val);
  } else {
    static_cast<float*>(base)[idx] = val;
  }
}

__device__ __forceinline__ float ipa_softplus_f32(float x) noexcept {
  return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

__device__ __forceinline__ float ipa_sigmoid_f32(float x) noexcept {
  if (x >= 0.0f) {
    return 1.0f / (1.0f + expf(-x));
  }
  const float e = expf(x);
  return e / (1.0f + e);
}

__device__ __forceinline__ Mat3 ipa_load_mat3(const float* p) noexcept {
  Mat3 r;
#pragma unroll
  for (int k = 0; k < 9; ++k) r.m[k] = p[k];
  return r;
}

__device__ __forceinline__ Vec3 ipa_load_vec3(const float* p) noexcept {
  return Vec3{p[0], p[1], p[2]};
}

__device__ __forceinline__ Vec3 ipa_rot_apply(const Mat3& r, const Vec3& v) noexcept {
  return Vec3{
      fmaf(r.m[0], v.x, fmaf(r.m[1], v.y, r.m[2] * v.z)),
      fmaf(r.m[3], v.x, fmaf(r.m[4], v.y, r.m[5] * v.z)),
      fmaf(r.m[6], v.x, fmaf(r.m[7], v.y, r.m[8] * v.z))};
}

__device__ __forceinline__ Vec3 ipa_rot_apply_t(const Mat3& r, const Vec3& v) noexcept {
  return Vec3{
      fmaf(r.m[0], v.x, fmaf(r.m[3], v.y, r.m[6] * v.z)),
      fmaf(r.m[1], v.x, fmaf(r.m[4], v.y, r.m[7] * v.z)),
      fmaf(r.m[2], v.x, fmaf(r.m[5], v.y, r.m[8] * v.z))};
}

__device__ __forceinline__ float ipa_warp_max(float v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ float ipa_warp_sum(float v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ bool ipa_mask_ok(
    const float* mask, int b, int idx, int N, bool has_mask) noexcept {
  if (!has_mask) return true;
  const float m = mask[static_cast<int64_t>(b) * N + idx];
  return isfinite(m) && (m > 0.0f);
}

__device__ __forceinline__ float4 ipa_bf16_u2_to_f4(uint2 u2) noexcept {
  return make_float4(
      __uint_as_float((u2.x & 0xFFFFu) << 16),
      __uint_as_float(u2.x & 0xFFFF0000u),
      __uint_as_float((u2.y & 0xFFFFu) << 16),
      __uint_as_float(u2.y & 0xFFFF0000u));
}

__device__ __forceinline__ uint2 ipa_f4_to_bf16_u2(float4 v) noexcept {
  const uint32_t b0 = static_cast<uint32_t>(ipa_f32_to_bf16_rn(v.x));
  const uint32_t b1 = static_cast<uint32_t>(ipa_f32_to_bf16_rn(v.y));
  const uint32_t b2 = static_cast<uint32_t>(ipa_f32_to_bf16_rn(v.z));
  const uint32_t b3 = static_cast<uint32_t>(ipa_f32_to_bf16_rn(v.w));
  return make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
}

__device__ __forceinline__ float4 ipa_load_vec4(
    const void* base, int64_t elem_off, bool bf16) noexcept {
  if (bf16) {
    const uint2 u2 = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(base) + elem_off);
    return ipa_bf16_u2_to_f4(u2);
  }
  return *reinterpret_cast<const float4*>(static_cast<const float*>(base) + elem_off);
}

__device__ __forceinline__ void ipa_store_vec4(
    void* base, int64_t elem_off, float4 v, bool bf16) noexcept {
  if (bf16) {
    *reinterpret_cast<uint2*>(static_cast<uint16_t*>(base) + elem_off) = ipa_f4_to_bf16_u2(v);
  } else {
    *reinterpret_cast<float4*>(static_cast<float*>(base) + elem_off) = v;
  }
}

__host__ __device__ inline bool ipa_ptr_vec4_aligned(const void* p, bool bf16) noexcept {
  const uintptr_t mask = bf16 ? 7ULL : 15ULL;
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & mask) == 0ULL;
}

inline float* ws_f32(void* ws, uint64_t off) noexcept {
  return reinterpret_cast<float*>(static_cast<uint8_t*>(ws) + off);
}

// ============================================================================
// 1. O(N) Global Point Pre-Transform (+ optional g_g = R_i @ g_l for backward)
// ============================================================================

template <bool COMPUTE_GG>
__global__ void __launch_bounds__(128) ipa_prep_points_kernel(
    const float* __restrict__ q_pts,          // [B, N, H, N_qp, 3]
    const float* __restrict__ k_pts,          // [B, N, H, N_qp, 3]
    const float* __restrict__ v_pts,          // [B, N, H, N_vp, 3]
    const float* __restrict__ rot,            // [B, N, 3, 3]
    const float* __restrict__ trans,          // [B, N, 3]
    const float* __restrict__ mask,           // [B, N] or nullptr
    const float* __restrict__ lse,            // [B, H, N] (COMPUTE_GG only)
    const float* __restrict__ out_pts_local,  // [B, N, H, N_vp, 3] (COMPUTE_GG only)
    const float* __restrict__ out_pts_norm,   // [B, N, H, N_vp] (nullable)
    const float* __restrict__ d_out_pts_loc,  // [B, N, H, N_vp, 3] (nullable)
    const float* __restrict__ d_out_pts_norm, // [B, N, H, N_vp] (nullable)
    float* __restrict__ q_pts_g,              // [B, H, N, N_qp * 3]
    float* __restrict__ k_pts_g,              // [B, H, N, N_qp * 3]
    float* __restrict__ v_pts_g,              // [B, H, N, N_vp * 3]
    float* __restrict__ g_g_out,              // [B, H, N, N_vp * 3] (COMPUTE_GG only)
    int N,
    int H,
    int N_qp,
    int N_vp,
    float eps,
    bool has_mask,
    bool need_gg) {
  const int b = static_cast<int>(blockIdx.x);
  const int i = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const bool ok = ipa_mask_ok(mask, b, i, N, has_mask);
  const int qp3 = N_qp * 3;
  const int vp3 = N_vp * 3;

  Mat3 R{};
  Vec3 T{};
  if (ok && (N_qp > 0 || N_vp > 0)) {
    const int64_t r_off = (static_cast<int64_t>(b) * N + i) * 9;
    const int64_t t_off = (static_cast<int64_t>(b) * N + i) * 3;
    R = ipa_load_mat3(rot + r_off);
    T = ipa_load_vec3(trans + t_off);
  }

  const int total_q = H * N_qp;
  for (int idx = tid; idx < total_q; idx += 128) {
    const int h = idx / N_qp;
    const int p = idx - h * N_qp;
    const int64_t l_off = ((static_cast<int64_t>(b) * N + i) * H + h) * qp3 + p * 3;
    const int64_t g_off = ((static_cast<int64_t>(b) * H + h) * N + i) * qp3 + p * 3;
    if (!ok) {
      q_pts_g[g_off + 0] = 0.0f;
      q_pts_g[g_off + 1] = 0.0f;
      q_pts_g[g_off + 2] = 0.0f;
      k_pts_g[g_off + 0] = 0.0f;
      k_pts_g[g_off + 1] = 0.0f;
      k_pts_g[g_off + 2] = 0.0f;
    } else {
      const Vec3 qg = ipa_rot_apply(R, ipa_load_vec3(q_pts + l_off));
      const Vec3 kg = ipa_rot_apply(R, ipa_load_vec3(k_pts + l_off));
      q_pts_g[g_off + 0] = qg.x + T.x;
      q_pts_g[g_off + 1] = qg.y + T.y;
      q_pts_g[g_off + 2] = qg.z + T.z;
      k_pts_g[g_off + 0] = kg.x + T.x;
      k_pts_g[g_off + 1] = kg.y + T.y;
      k_pts_g[g_off + 2] = kg.z + T.z;
    }
  }

  const int total_v = H * N_vp;
  for (int idx = tid; idx < total_v; idx += 128) {
    const int h = idx / N_vp;
    const int p = idx - h * N_vp;
    const int64_t l_off = ((static_cast<int64_t>(b) * N + i) * H + h) * vp3 + p * 3;
    const int64_t g_off = ((static_cast<int64_t>(b) * H + h) * N + i) * vp3 + p * 3;
    if (!ok) {
      v_pts_g[g_off + 0] = 0.0f;
      v_pts_g[g_off + 1] = 0.0f;
      v_pts_g[g_off + 2] = 0.0f;
      if constexpr (COMPUTE_GG) {
        g_g_out[g_off + 0] = 0.0f;
        g_g_out[g_off + 1] = 0.0f;
        g_g_out[g_off + 2] = 0.0f;
      }
    } else {
      const Vec3 vg = ipa_rot_apply(R, ipa_load_vec3(v_pts + l_off));
      v_pts_g[g_off + 0] = vg.x + T.x;
      v_pts_g[g_off + 1] = vg.y + T.y;
      v_pts_g[g_off + 2] = vg.z + T.z;
      if constexpr (COMPUTE_GG) {
        const bool lse_ok = isfinite(lse[(static_cast<int64_t>(b) * H + h) * N + i]);
        if (!need_gg || !lse_ok) {
          g_g_out[g_off + 0] = 0.0f;
          g_g_out[g_off + 1] = 0.0f;
          g_g_out[g_off + 2] = 0.0f;
        } else {
          const Vec3 ol = ipa_load_vec3(out_pts_local + l_off);
          const Vec3 dol = d_out_pts_loc ? ipa_load_vec3(d_out_pts_loc + l_off) : Vec3{0.0f, 0.0f, 0.0f};
          float norm_scale = 0.0f;
          if (d_out_pts_norm) {
            const int64_t n_off = ((static_cast<int64_t>(b) * N + i) * H + h) * N_vp + p;
            const float on = out_pts_norm
                                 ? out_pts_norm[n_off]
                                 : sqrtf(fmaf(ol.x, ol.x, fmaf(ol.y, ol.y, fmaf(ol.z, ol.z, eps))));
            if (on > 0.0f) norm_scale = d_out_pts_norm[n_off] / on;
          }
          const Vec3 gl{
              fmaf(norm_scale, ol.x, dol.x),
              fmaf(norm_scale, ol.y, dol.y),
              fmaf(norm_scale, ol.z, dol.z)};
          const Vec3 gg = ipa_rot_apply(R, gl);
          g_g_out[g_off + 0] = gg.x;
          g_g_out[g_off + 1] = gg.y;
          g_g_out[g_off + 2] = gg.z;
        }
      }
    }
  }
}

// ============================================================================
// 2. Fused Online-Softmax Flash-IPA Forward (O(N) HBM, zero N*N*H matrix)
//    Grid: (H, ceil(N / 4), B) so all heads share z[b, i, :, :] in L2 cache.
//    Block: 128 (4 warps, 1 warp/query row). Templated Z_CHUNKS -> 0 B spills.
//    Max dynamic SMEM at (C_h=64, N_qp=16, N_vp=16): 31,264 B (< 48 KiB).
// ============================================================================

inline size_t ipa_fwd_smem_bytes(int C_h, int N_qp, int N_vp) noexcept {
  const int qp3 = N_qp * 3;
  const int vp3 = N_vp * 3;
  const int stride_ks = C_h | 1;
  const int stride_kp = (qp3 > 0) ? (qp3 | 1) : 1;
  size_t floats = 0;
  floats += 32ULL * static_cast<size_t>(stride_ks);           // s_ks
  floats += (qp3 > 0) ? (32ULL * static_cast<size_t>(stride_kp)) : 0ULL;  // s_kp
  floats += 32ULL * static_cast<size_t>(C_h);                 // s_vs
  floats += (vp3 > 0) ? (32ULL * static_cast<size_t>(vp3)) : 0ULL;        // s_vp
  floats += 4ULL * static_cast<size_t>(C_h);                  // s_qs
  floats += (qp3 > 0) ? (4ULL * static_cast<size_t>(qp3)) : 0ULL;         // s_qp
  floats += 4ULL * 32ULL;                                     // s_p
  const size_t bytes = floats * sizeof(float) + 32ULL;        // s_jok[32]
  return (bytes + 15ULL) & ~15ULL;
}

template <int Z_CHUNKS>
__global__ void __launch_bounds__(128) ipa_fwd_kernel(
    const void* __restrict__ q_scalar,        // [B, N, H, C_h]
    const void* __restrict__ k_scalar,        // [B, N, H, C_h]
    const void* __restrict__ v_scalar,        // [B, N, H, C_h]
    const float* __restrict__ q_pts_g,        // [B, H, N, N_qp * 3] or nullptr
    const float* __restrict__ k_pts_g,        // [B, H, N, N_qp * 3] or nullptr
    const float* __restrict__ v_pts_g,        // [B, H, N, N_vp * 3] or nullptr
    const float* __restrict__ rot,            // [B, N, 3, 3] or nullptr
    const float* __restrict__ trans,          // [B, N, 3] or nullptr
    const float* __restrict__ head_weights,   // [H] or nullptr
    const void* __restrict__ pair_bias,       // [B, N, N, H] or nullptr
    const void* __restrict__ z,               // [B, N, N, C_z] or nullptr
    const float* __restrict__ mask,           // [B, N] or nullptr
    void* __restrict__ out_scalar,            // [B, N, H, C_h]
    float* __restrict__ out_pts_local,        // [B, N, H, N_vp, 3] or nullptr
    float* __restrict__ out_pts_norm,         // [B, N, H, N_vp] or nullptr
    void* __restrict__ out_pair,              // [B, N, H, C_z] or nullptr
    float* __restrict__ lse,                  // [B, H, N] or nullptr
    int N,
    int H,
    int C_h,
    int N_qp,
    int N_vp,
    int C_z,
    float s_sc,
    float s_pt,
    float s_pr,
    float eps,
    bool has_bias,
    bool has_mask,
    bool raw_hw,
    bool bf16) {
  extern __shared__ float smem[];

  const int qp3 = N_qp * 3;
  const int vp3 = N_vp * 3;
  const int stride_ks = C_h | 1;
  const int stride_kp = (qp3 > 0) ? (qp3 | 1) : 1;

  float* s_ks = smem;
  float* cur = s_ks + 32 * stride_ks;
  float* s_kp = (qp3 > 0) ? cur : nullptr;
  if (qp3 > 0) cur += 32 * stride_kp;
  float* s_vs = cur;
  cur += 32 * C_h;
  float* s_vp = (vp3 > 0) ? cur : nullptr;
  if (vp3 > 0) cur += 32 * vp3;
  float* s_qs = cur;
  cur += 4 * C_h;
  float* s_qp = (qp3 > 0) ? cur : nullptr;
  if (qp3 > 0) cur += 4 * qp3;
  float* s_p = cur;
  cur += 4 * 32;
  uint8_t* s_jok = reinterpret_cast<uint8_t*>(cur);

  // (blockIdx.x=h, blockIdx.y=q_tile, blockIdx.z=b) clusters all heads of a query tile in L2.
  const int h = static_cast<int>(blockIdx.x);
  const int i0 = static_cast<int>(blockIdx.y) * 4;
  const int b = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int d0 = lane;
  const int d1 = lane + 32;
  const int i = i0 + w;
  const bool i_valid = (i < N);
  const bool i_ok = i_valid && ipa_mask_ok(mask, b, i, N, has_mask);

  if (i_ok) {
    const int64_t qs_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
    for (int c = lane; c < C_h; c += 32) {
      s_qs[w * C_h + c] = ipa_load_io(q_scalar, qs_base + c, bf16);
    }
    if (qp3 > 0) {
      const int64_t qp_base = ((static_cast<int64_t>(b) * H + h) * N + i) * qp3;
      for (int d = lane; d < qp3; d += 32) {
        s_qp[w * qp3 + d] = q_pts_g[qp_base + d];
      }
    }
  }
  __syncwarp();

  const float gamma_h = (N_qp > 0)
                            ? (raw_hw ? ipa_softplus_f32(head_weights[h]) : head_weights[h])
                            : 0.0f;
  const float pt_factor = 0.5f * s_pt * gamma_h;

  float m_run = -INFINITY;
  float l_run = 0.0f;
  float acc_s0 = 0.0f, acc_s1 = 0.0f;
  float acc_p0 = 0.0f, acc_p1 = 0.0f;
  float acc_z[Z_CHUNKS > 0 ? Z_CHUNKS : 1];
#pragma unroll
  for (int t = 0; t < (Z_CHUNKS > 0 ? Z_CHUNKS : 1); ++t) acc_z[t] = 0.0f;

  const int n_tiles = (N + 31) >> 5;
  for (int tile = 0; tile < n_tiles; ++tile) {
    const int j0 = tile << 5;
    const int k_cnt = min(32, N - j0);
    if (tid < 32) {
      s_jok[tid] = (tid < k_cnt && ipa_mask_ok(mask, b, j0 + tid, N, has_mask)) ? 1u : 0u;
    }
    __syncthreads();

    // Cooperative coalesced staging of K/V scalars and global K/V points.
    for (int idx = tid; idx < 32 * C_h; idx += 128) {
      const int k = idx / C_h;
      const int c = idx - k * C_h;
      if (k < k_cnt && s_jok[k]) {
        const int64_t kv_base = ((static_cast<int64_t>(b) * N + j0 + k) * H + h) * C_h;
        s_ks[k * stride_ks + c] = ipa_load_io(k_scalar, kv_base + c, bf16);
        s_vs[k * C_h + c] = ipa_load_io(v_scalar, kv_base + c, bf16);
      } else {
        s_ks[k * stride_ks + c] = 0.0f;
        s_vs[k * C_h + c] = 0.0f;
      }
    }
    if (qp3 > 0) {
      for (int idx = tid; idx < 32 * qp3; idx += 128) {
        const int k = idx / qp3;
        const int d = idx - k * qp3;
        if (k < k_cnt && s_jok[k]) {
          const int64_t kp_base = ((static_cast<int64_t>(b) * H + h) * N + j0 + k) * qp3;
          s_kp[k * stride_kp + d] = k_pts_g[kp_base + d];
        } else {
          s_kp[k * stride_kp + d] = 0.0f;
        }
      }
    }
    if (vp3 > 0) {
      for (int idx = tid; idx < 32 * vp3; idx += 128) {
        const int k = idx / vp3;
        const int d = idx - k * vp3;
        if (k < k_cnt && s_jok[k]) {
          const int64_t vp_base = ((static_cast<int64_t>(b) * H + h) * N + j0 + k) * vp3;
          s_vp[k * vp3 + d] = v_pts_g[vp_base + d];
        } else {
          s_vp[k * vp3 + d] = 0.0f;
        }
      }
    }
    __syncthreads();

    if (i_ok) {
      const bool ok = (lane < k_cnt) && (s_jok[lane] != 0u);
      float logit = -INFINITY;
      if (ok) {
        float dot_s = 0.0f;
        for (int c = 0; c < C_h; ++c) {
          dot_s = fmaf(s_qs[w * C_h + c], s_ks[lane * stride_ks + c], dot_s);
        }
        float lg = s_sc * dot_s;
        if (qp3 > 0) {
          float dist2 = 0.0f;
          for (int d = 0; d < qp3; ++d) {
            const float diff = s_qp[w * qp3 + d] - s_kp[lane * stride_kp + d];
            dist2 = fmaf(diff, diff, dist2);
          }
          lg = fmaf(-pt_factor, dist2, lg);
        }
        if (has_bias) {
          const int64_t b_off =
              ((static_cast<int64_t>(b) * N + i) * N + (j0 + lane)) * H + h;
          lg = fmaf(s_pr, ipa_load_io(pair_bias, b_off, bf16), lg);
        }
        if (isfinite(lg)) logit = lg;
      }

      const float m_tile = ipa_warp_max(logit);
      const float m_new = fmaxf(m_run, m_tile);
      const float alpha = isfinite(m_run) ? expf(m_run - m_new) : 0.0f;
      const float p_val = (isfinite(logit) && isfinite(m_new)) ? expf(logit - m_new) : 0.0f;
      s_p[w * 32 + lane] = p_val;
      l_run = fmaf(l_run, alpha, ipa_warp_sum(p_val));
      m_run = m_new;

      acc_s0 *= alpha;
      acc_s1 *= alpha;
      acc_p0 *= alpha;
      acc_p1 *= alpha;
      if constexpr (Z_CHUNKS > 0) {
#pragma unroll
        for (int t = 0; t < Z_CHUNKS; ++t) acc_z[t] *= alpha;
      }
      __syncwarp();

      for (int k = 0; k < k_cnt; ++k) {
        const float pk = s_p[w * 32 + k];
        if (pk == 0.0f) continue;
        if (d0 < C_h) acc_s0 = fmaf(pk, s_vs[k * C_h + d0], acc_s0);
        if (d1 < C_h) acc_s1 = fmaf(pk, s_vs[k * C_h + d1], acc_s1);
        if (d0 < vp3) acc_p0 = fmaf(pk, s_vp[k * vp3 + d0], acc_p0);
        if (d1 < vp3) acc_p1 = fmaf(pk, s_vp[k * vp3 + d1], acc_p1);
        if constexpr (Z_CHUNKS > 0) {
          const int64_t z_row =
              ((static_cast<int64_t>(b) * N + i) * N + (j0 + k)) * C_z;
#pragma unroll
          for (int t = 0; t < Z_CHUNKS; ++t) {
            const int c = t * 32 + lane;
            if (c < C_z) acc_z[t] = fmaf(pk, ipa_load_io(z, z_row + c, bf16), acc_z[t]);
          }
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: finalize outputs, reuse dead s_vp (32 * vp3 >= 4 * vp3) for O_g -> O_l.
  if (i_valid) {
    const bool active = i_ok && isfinite(m_run) && (l_run > 0.0f) && isfinite(l_run);
    if (lse && lane == 0) {
      lse[(static_cast<int64_t>(b) * H + h) * N + i] =
          active ? (m_run + logf(l_run)) : -INFINITY;
    }
    const float inv_l = active ? (1.0f / l_run) : 0.0f;
    const int64_t s_out_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
    if (d0 < C_h) ipa_store_io(out_scalar, s_out_base + d0, active ? (acc_s0 * inv_l) : 0.0f, bf16);
    if (d1 < C_h) ipa_store_io(out_scalar, s_out_base + d1, active ? (acc_s1 * inv_l) : 0.0f, bf16);
    if constexpr (Z_CHUNKS > 0) {
      if (out_pair) {
        const int64_t z_out_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_z;
#pragma unroll
        for (int t = 0; t < Z_CHUNKS; ++t) {
          const int c = t * 32 + lane;
          if (c < C_z) {
            ipa_store_io(out_pair, z_out_base + c, active ? (acc_z[t] * inv_l) : 0.0f, bf16);
          }
        }
      }
    }
    if (vp3 > 0) {
      if (active) {
        if (d0 < vp3) s_vp[w * vp3 + d0] = acc_p0 * inv_l;
        if (d1 < vp3) s_vp[w * vp3 + d1] = acc_p1 * inv_l;
      }
      __syncwarp();
      Mat3 R{};
      Vec3 T{};
      if (active) {
        R = ipa_load_mat3(rot + (static_cast<int64_t>(b) * N + i) * 9);
        T = ipa_load_vec3(trans + (static_cast<int64_t>(b) * N + i) * 3);
      }
      const int64_t vp_out_base = ((static_cast<int64_t>(b) * N + i) * H + h) * vp3;
      const int64_t vn_out_base = ((static_cast<int64_t>(b) * N + i) * H + h) * N_vp;
      for (int p = lane; p < N_vp; p += 32) {
        if (active) {
          const Vec3 diff{
              s_vp[w * vp3 + p * 3 + 0] - T.x,
              s_vp[w * vp3 + p * 3 + 1] - T.y,
              s_vp[w * vp3 + p * 3 + 2] - T.z};
          const Vec3 ol = ipa_rot_apply_t(R, diff);
          if (out_pts_local) {
            out_pts_local[vp_out_base + p * 3 + 0] = ol.x;
            out_pts_local[vp_out_base + p * 3 + 1] = ol.y;
            out_pts_local[vp_out_base + p * 3 + 2] = ol.z;
          }
          if (out_pts_norm) {
            out_pts_norm[vn_out_base + p] =
                sqrtf(fmaf(ol.x, ol.x, fmaf(ol.y, ol.y, fmaf(ol.z, ol.z, eps))));
          }
        } else {
          if (out_pts_local) {
            out_pts_local[vp_out_base + p * 3 + 0] = 0.0f;
            out_pts_local[vp_out_base + p * 3 + 1] = 0.0f;
            out_pts_local[vp_out_base + p * 3 + 2] = 0.0f;
          }
          if (out_pts_norm) {
            out_pts_norm[vn_out_base + p] = 0.0f;
          }
        }
      }
    }
  }
}

// ============================================================================
// 2b. Wave 15.3 Multi-Head Shared-z Vectorized Flash-IPA Forward
//     Grid: (ceil(H / 4), N, B), Block: 128 (4 warps = 4 heads sharing query i).
//     - Stages z[b, i, j, :] ONCE per 4 heads using 128-bit float4 (FP32) /
//       64-bit uint2 (BF16) coalesced loads into s_z (<= 4 KiB SMEM!).
//     - All ceil(H/4) CTAs for row i hit L2 cache simultaneously (z read 1x
//       from DRAM instead of H=12x!).
//     - Lane-striped C_z (4 channels/lane): ZERO runtime-indexed arrays, 0 B spills.
//     - Strictly deterministic (zero atomics), strict IEEE-FP32 math.
// ============================================================================

template <int Z_VEC_ITERS>
inline size_t ipa_fwd_shared_z_smem_bytes(int N_vp, int C_z) noexcept {
  constexpr int K_Z = (Z_VEC_ITERS == 1) ? 8 : 4;
  const int vp3 = N_vp * 3;
  const size_t z_floats = static_cast<size_t>(K_Z) * static_cast<size_t>(C_z);
  const size_t vp_floats = 4ULL * static_cast<size_t>(vp3);
  const size_t s_z_floats = (z_floats > vp_floats) ? z_floats : vp_floats;
  const size_t bytes = (s_z_floats + 4ULL * 32ULL) * sizeof(float) + 32ULL;
  return (bytes + 15ULL) & ~15ULL;
}

template <int Z_VEC_ITERS>
__global__ void __launch_bounds__(128) ipa_fwd_shared_z_kernel(
    const void* __restrict__ q_scalar,        // [B, N, H, C_h]
    const void* __restrict__ k_scalar,        // [B, N, H, C_h]
    const void* __restrict__ v_scalar,        // [B, N, H, C_h]
    const float* __restrict__ q_pts_g,        // [B, H, N, N_qp * 3] or nullptr
    const float* __restrict__ k_pts_g,        // [B, H, N, N_qp * 3] or nullptr
    const float* __restrict__ v_pts_g,        // [B, H, N, N_vp * 3] or nullptr
    const float* __restrict__ rot,            // [B, N, 3, 3] or nullptr
    const float* __restrict__ trans,          // [B, N, 3] or nullptr
    const float* __restrict__ head_weights,   // [H] or nullptr
    const void* __restrict__ pair_bias,       // [B, N, N, H] or nullptr
    const void* __restrict__ z,               // [B, N, N, C_z] (vec4-aligned, C_z % 4 == 0)
    const float* __restrict__ mask,           // [B, N] or nullptr
    void* __restrict__ out_scalar,            // [B, N, H, C_h]
    float* __restrict__ out_pts_local,        // [B, N, H, N_vp, 3] or nullptr
    float* __restrict__ out_pts_norm,         // [B, N, H, N_vp] or nullptr
    void* __restrict__ out_pair,              // [B, N, H, C_z]
    float* __restrict__ lse,                  // [B, H, N] or nullptr
    int N,
    int H,
    int C_h,
    int N_qp,
    int N_vp,
    int C_z,
    float s_sc,
    float s_pt,
    float s_pr,
    float eps,
    bool has_bias,
    bool has_mask,
    bool raw_hw,
    bool bf16,
    bool out_pair_vec4) {
  static_assert(Z_VEC_ITERS == 1 || Z_VEC_ITERS == 2, "Z_VEC_ITERS must be 1 or 2");
  constexpr int K_Z = (Z_VEC_ITERS == 1) ? 8 : 4;
  extern __shared__ float smem[];

  const int qp3 = N_qp * 3;
  const int vp3 = N_vp * 3;
  const int c4_cnt = C_z >> 2;
  const size_t z_floats = static_cast<size_t>(K_Z) * static_cast<size_t>(C_z);
  const size_t vp_floats = 4ULL * static_cast<size_t>(vp3);
  const size_t s_z_floats = (z_floats > vp_floats) ? z_floats : vp_floats;

  float* s_z = smem;  // At smem[0] -> guaranteed 16B-aligned for float4.
  float* s_p = s_z + s_z_floats;
  uint8_t* s_jok = reinterpret_cast<uint8_t*>(s_p + 4 * 32);

  const int h0 = static_cast<int>(blockIdx.x) * 4;
  const int i = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int d0 = lane;
  const int d1 = lane + 32;
  const int h = h0 + w;
  const bool h_valid = (h < H);
  const bool i_ok = ipa_mask_ok(mask, b, i, N, has_mask);

  if (!i_ok) {
    if (h_valid) {
      if (lse && lane == 0) {
        lse[(static_cast<int64_t>(b) * H + h) * N + i] = -INFINITY;
      }
      const int64_t s_out_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
      if (d0 < C_h) ipa_store_io(out_scalar, s_out_base + d0, 0.0f, bf16);
      if (d1 < C_h) ipa_store_io(out_scalar, s_out_base + d1, 0.0f, bf16);
      if (out_pair) {
        const int64_t z_out_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_z;
        for (int c = lane; c < C_z; c += 32) ipa_store_io(out_pair, z_out_base + c, 0.0f, bf16);
      }
      const int64_t vp_out_base = ((static_cast<int64_t>(b) * N + i) * H + h) * vp3;
      const int64_t vn_out_base = ((static_cast<int64_t>(b) * N + i) * H + h) * N_vp;
      for (int p = lane; p < N_vp; p += 32) {
        if (out_pts_local) {
          out_pts_local[vp_out_base + p * 3 + 0] = 0.0f;
          out_pts_local[vp_out_base + p * 3 + 1] = 0.0f;
          out_pts_local[vp_out_base + p * 3 + 2] = 0.0f;
        }
        if (out_pts_norm) out_pts_norm[vn_out_base + p] = 0.0f;
      }
    }
    return;
  }

  float qs0 = 0.0f, qs1 = 0.0f;
  float qp0 = 0.0f, qp1 = 0.0f;
  float pt_factor = 0.0f;
  if (h_valid) {
    const int64_t qs_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
    if (d0 < C_h) qs0 = ipa_load_io(q_scalar, qs_base + d0, bf16);
    if (d1 < C_h) qs1 = ipa_load_io(q_scalar, qs_base + d1, bf16);
    if (qp3 > 0) {
      const int64_t qp_base = ((static_cast<int64_t>(b) * H + h) * N + i) * qp3;
      if (d0 < qp3) qp0 = q_pts_g[qp_base + d0];
      if (d1 < qp3) qp1 = q_pts_g[qp_base + d1];
      const float gamma_h = raw_hw ? ipa_softplus_f32(head_weights[h]) : head_weights[h];
      pt_factor = 0.5f * s_pt * gamma_h;
    }
  } else {
    s_p[w * 32 + lane] = 0.0f;
  }

  float m_run = -INFINITY;
  float l_run = 0.0f;
  float acc_s0 = 0.0f, acc_s1 = 0.0f;
  float acc_p0 = 0.0f, acc_p1 = 0.0f;
  float4 acc_z0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 acc_z1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  const int n_tiles = (N + 31) >> 5;
  for (int tile = 0; tile < n_tiles; ++tile) {
    const int j0 = tile << 5;
    const int k_cnt = min(32, N - j0);
    if (tid < 32) {
      s_jok[tid] = (tid < k_cnt && ipa_mask_ok(mask, b, j0 + tid, N, has_mask)) ? 1u : 0u;
    }
    __syncthreads();

    if (h_valid) {
      float my_bias = 0.0f;
      if (has_bias && lane < k_cnt && s_jok[lane]) {
        const int64_t b_off = ((static_cast<int64_t>(b) * N + i) * N + (j0 + lane)) * H + h;
        my_bias = ipa_load_io(pair_bias, b_off, bf16);
      }
      float my_logit = -INFINITY;
      for (int k = 0; k < k_cnt; ++k) {
        if (!s_jok[k]) continue;
        const int j = j0 + k;
        const int64_t ks_base = ((static_cast<int64_t>(b) * N + j) * H + h) * C_h;
        const float ks0 = (d0 < C_h) ? ipa_load_io(k_scalar, ks_base + d0, bf16) : 0.0f;
        const float ks1 = (d1 < C_h) ? ipa_load_io(k_scalar, ks_base + d1, bf16) : 0.0f;
        float dot_s = 0.0f;
        const int c0_lim = min(32, C_h);
        for (int c = 0; c < c0_lim; ++c) {
          const float qv = __shfl_sync(0xffffffffu, qs0, c);
          const float kv = __shfl_sync(0xffffffffu, ks0, c);
          if (lane == k) dot_s = fmaf(qv, kv, dot_s);
        }
        for (int c = 32; c < C_h; ++c) {
          const float qv = __shfl_sync(0xffffffffu, qs1, c - 32);
          const float kv = __shfl_sync(0xffffffffu, ks1, c - 32);
          if (lane == k) dot_s = fmaf(qv, kv, dot_s);
        }
        float lg = s_sc * dot_s;
        if (qp3 > 0) {
          const int64_t kp_base = ((static_cast<int64_t>(b) * H + h) * N + j) * qp3;
          const float kp0 = (d0 < qp3) ? k_pts_g[kp_base + d0] : 0.0f;
          const float kp1 = (d1 < qp3) ? k_pts_g[kp_base + d1] : 0.0f;
          float dist2 = 0.0f;
          const int p0_lim = min(32, qp3);
          for (int d = 0; d < p0_lim; ++d) {
            const float qv = __shfl_sync(0xffffffffu, qp0, d);
            const float kv = __shfl_sync(0xffffffffu, kp0, d);
            const float diff = qv - kv;
            if (lane == k) dist2 = fmaf(diff, diff, dist2);
          }
          for (int d = 32; d < qp3; ++d) {
            const float qv = __shfl_sync(0xffffffffu, qp1, d - 32);
            const float kv = __shfl_sync(0xffffffffu, kp1, d - 32);
            const float diff = qv - kv;
            if (lane == k) dist2 = fmaf(diff, diff, dist2);
          }
          lg = fmaf(-pt_factor, dist2, lg);
        }
        if (lane == k) {
          if (has_bias) lg = fmaf(s_pr, my_bias, lg);
          if (isfinite(lg)) my_logit = lg;
        }
      }

      const float m_tile = ipa_warp_max(my_logit);
      const float m_new = fmaxf(m_run, m_tile);
      const float alpha = isfinite(m_run) ? expf(m_run - m_new) : 0.0f;
      const float p_val = (isfinite(my_logit) && isfinite(m_new)) ? expf(my_logit - m_new) : 0.0f;
      s_p[w * 32 + lane] = p_val;
      l_run = fmaf(l_run, alpha, ipa_warp_sum(p_val));
      m_run = m_new;

      acc_s0 *= alpha;
      acc_s1 *= alpha;
      acc_p0 *= alpha;
      acc_p1 *= alpha;
      acc_z0.x *= alpha; acc_z0.y *= alpha; acc_z0.z *= alpha; acc_z0.w *= alpha;
      if constexpr (Z_VEC_ITERS == 2) {
        acc_z1.x *= alpha; acc_z1.y *= alpha; acc_z1.z *= alpha; acc_z1.w *= alpha;
      }
    }
    __syncthreads();

    for (int k0 = 0; k0 < k_cnt; k0 += K_Z) {
      const int r_cnt = min(K_Z, k_cnt - k0);
      if (tid < r_cnt) {
        const int k = k0 + tid;
        const bool any_p = (s_p[0 * 32 + k] != 0.0f) || (s_p[1 * 32 + k] != 0.0f) ||
                           (s_p[2 * 32 + k] != 0.0f) || (s_p[3 * 32 + k] != 0.0f);
        s_jok[tid] = static_cast<uint8_t>((s_jok[tid] & 1u) | (any_p ? 0x80u : 0u));
      }
      __syncthreads();

      const int64_t z_row_base = (static_cast<int64_t>(b) * N + i) * N + (j0 + k0);
      if (c4_cnt == 32) {
        // Fast shift/mask path for C_z == 128 (32 float4s/row, zero integer division).
        const int total_f4 = r_cnt << 5;
        for (int idx = tid; idx < total_f4; idx += 128) {
          const int r = idx >> 5;
          const int c4 = idx & 31;
          if ((s_jok[r] & 0x80u) != 0u) {
            const int64_t z_row = (z_row_base + r) * C_z;
            reinterpret_cast<float4*>(s_z)[idx] =
                ipa_load_vec4(z, z_row + (c4 << 2), bf16);
          }
        }
      } else {
        const int total_f4 = r_cnt * c4_cnt;
        for (int idx = tid; idx < total_f4; idx += 128) {
          const int r = idx / c4_cnt;
          const int c4 = idx - r * c4_cnt;
          if ((s_jok[r] & 0x80u) != 0u) {
            const int64_t z_row = (z_row_base + r) * C_z;
            reinterpret_cast<float4*>(s_z)[r * c4_cnt + c4] =
                ipa_load_vec4(z, z_row + c4 * 4, bf16);
          }
        }
      }
      __syncthreads();

      if (h_valid) {
        for (int r = 0; r < r_cnt; ++r) {
          const float pk = s_p[w * 32 + k0 + r];
          if (pk == 0.0f) continue;
          const int j = j0 + k0 + r;
          const int64_t vs_base = ((static_cast<int64_t>(b) * N + j) * H + h) * C_h;
          if (d0 < C_h) acc_s0 = fmaf(pk, ipa_load_io(v_scalar, vs_base + d0, bf16), acc_s0);
          if (d1 < C_h) acc_s1 = fmaf(pk, ipa_load_io(v_scalar, vs_base + d1, bf16), acc_s1);
          if (vp3 > 0) {
            const int64_t vp_base = ((static_cast<int64_t>(b) * H + h) * N + j) * vp3;
            if (d0 < vp3) acc_p0 = fmaf(pk, v_pts_g[vp_base + d0], acc_p0);
            if (d1 < vp3) acc_p1 = fmaf(pk, v_pts_g[vp_base + d1], acc_p1);
          }
          if (lane < c4_cnt) {
            const float4 zv = reinterpret_cast<const float4*>(s_z)[r * c4_cnt + lane];
            acc_z0.x = fmaf(pk, zv.x, acc_z0.x);
            acc_z0.y = fmaf(pk, zv.y, acc_z0.y);
            acc_z0.z = fmaf(pk, zv.z, acc_z0.z);
            acc_z0.w = fmaf(pk, zv.w, acc_z0.w);
          }
          if constexpr (Z_VEC_ITERS == 2) {
            const int c4_1 = lane + 32;
            if (c4_1 < c4_cnt) {
              const float4 zv = reinterpret_cast<const float4*>(s_z)[r * c4_cnt + c4_1];
              acc_z1.x = fmaf(pk, zv.x, acc_z1.x);
              acc_z1.y = fmaf(pk, zv.y, acc_z1.y);
              acc_z1.z = fmaf(pk, zv.z, acc_z1.z);
              acc_z1.w = fmaf(pk, zv.w, acc_z1.w);
            }
          }
        }
      }
      __syncthreads();
    }
  }

  // Epilogue: reuse s_z (sized >= 4 * vp3 floats) for O_g -> O_l.
  if (h_valid) {
    const bool active = isfinite(m_run) && (l_run > 0.0f) && isfinite(l_run);
    if (lse && lane == 0) {
      lse[(static_cast<int64_t>(b) * H + h) * N + i] =
          active ? (m_run + logf(l_run)) : -INFINITY;
    }
    const float inv_l = active ? (1.0f / l_run) : 0.0f;
    const int64_t s_out_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
    if (d0 < C_h) ipa_store_io(out_scalar, s_out_base + d0, active ? (acc_s0 * inv_l) : 0.0f, bf16);
    if (d1 < C_h) ipa_store_io(out_scalar, s_out_base + d1, active ? (acc_s1 * inv_l) : 0.0f, bf16);
    if (out_pair) {
      const int64_t z_out_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_z;
      if (lane < c4_cnt) {
        const float4 ov = active
                              ? make_float4(acc_z0.x * inv_l, acc_z0.y * inv_l,
                                            acc_z0.z * inv_l, acc_z0.w * inv_l)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (out_pair_vec4) {
          ipa_store_vec4(out_pair, z_out_base + lane * 4, ov, bf16);
        } else {
          ipa_store_io(out_pair, z_out_base + lane * 4 + 0, ov.x, bf16);
          ipa_store_io(out_pair, z_out_base + lane * 4 + 1, ov.y, bf16);
          ipa_store_io(out_pair, z_out_base + lane * 4 + 2, ov.z, bf16);
          ipa_store_io(out_pair, z_out_base + lane * 4 + 3, ov.w, bf16);
        }
      }
      if constexpr (Z_VEC_ITERS == 2) {
        const int c4_1 = lane + 32;
        if (c4_1 < c4_cnt) {
          const float4 ov = active
                                ? make_float4(acc_z1.x * inv_l, acc_z1.y * inv_l,
                                              acc_z1.z * inv_l, acc_z1.w * inv_l)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (out_pair_vec4) {
            ipa_store_vec4(out_pair, z_out_base + c4_1 * 4, ov, bf16);
          } else {
            ipa_store_io(out_pair, z_out_base + c4_1 * 4 + 0, ov.x, bf16);
            ipa_store_io(out_pair, z_out_base + c4_1 * 4 + 1, ov.y, bf16);
            ipa_store_io(out_pair, z_out_base + c4_1 * 4 + 2, ov.z, bf16);
            ipa_store_io(out_pair, z_out_base + c4_1 * 4 + 3, ov.w, bf16);
          }
        }
      }
    }
    if (vp3 > 0) {
      if (active) {
        if (d0 < vp3) s_z[w * vp3 + d0] = acc_p0 * inv_l;
        if (d1 < vp3) s_z[w * vp3 + d1] = acc_p1 * inv_l;
      }
      __syncwarp();
      Mat3 R{};
      Vec3 T{};
      if (active) {
        R = ipa_load_mat3(rot + (static_cast<int64_t>(b) * N + i) * 9);
        T = ipa_load_vec3(trans + (static_cast<int64_t>(b) * N + i) * 3);
      }
      const int64_t vp_out_base = ((static_cast<int64_t>(b) * N + i) * H + h) * vp3;
      const int64_t vn_out_base = ((static_cast<int64_t>(b) * N + i) * H + h) * N_vp;
      for (int p = lane; p < N_vp; p += 32) {
        if (active) {
          const Vec3 diff{
              s_z[w * vp3 + p * 3 + 0] - T.x,
              s_z[w * vp3 + p * 3 + 1] - T.y,
              s_z[w * vp3 + p * 3 + 2] - T.z};
          const Vec3 ol = ipa_rot_apply_t(R, diff);
          if (out_pts_local) {
            out_pts_local[vp_out_base + p * 3 + 0] = ol.x;
            out_pts_local[vp_out_base + p * 3 + 1] = ol.y;
            out_pts_local[vp_out_base + p * 3 + 2] = ol.z;
          }
          if (out_pts_norm) {
            out_pts_norm[vn_out_base + p] =
                sqrtf(fmaf(ol.x, ol.x, fmaf(ol.y, ol.y, fmaf(ol.z, ol.z, eps))));
          }
        } else {
          if (out_pts_local) {
            out_pts_local[vp_out_base + p * 3 + 0] = 0.0f;
            out_pts_local[vp_out_base + p * 3 + 1] = 0.0f;
            out_pts_local[vp_out_base + p * 3 + 2] = 0.0f;
          }
          if (out_pts_norm) out_pts_norm[vn_out_base + p] = 0.0f;
        }
      }
    }
  }
}

// ============================================================================
// 3. Deterministic Backward: Compute O_g (when needed) and D_{b,h,i}
//    Grid: (H, ceil(N / 4), B), Block: 128. Single-pass online softmax (never
//    exp(a - lse)), 0 B register spills.
// ============================================================================

inline size_t ipa_bwd_og_d_smem_bytes(int C_h, int N_qp, int N_vp) noexcept {
  const int qp3 = N_qp * 3;
  const int vp3 = N_vp * 3;
  const int stride_ks = C_h | 1;
  const int stride_kp = (qp3 > 0) ? (qp3 | 1) : 1;
  size_t floats = 0;
  floats += 32ULL * static_cast<size_t>(stride_ks);
  floats += (qp3 > 0) ? (32ULL * static_cast<size_t>(stride_kp)) : 0ULL;
  floats += (vp3 > 0) ? (32ULL * static_cast<size_t>(vp3)) : 0ULL;
  floats += 4ULL * static_cast<size_t>(C_h);
  floats += (qp3 > 0) ? (4ULL * static_cast<size_t>(qp3)) : 0ULL;
  floats += 4ULL * 32ULL;
  const size_t bytes = floats * sizeof(float) + 32ULL;
  return (bytes + 15ULL) & ~15ULL;
}

__global__ void __launch_bounds__(128) ipa_bwd_og_d_kernel(
    const void* __restrict__ q_scalar,
    const void* __restrict__ k_scalar,
    const float* __restrict__ q_pts_g,
    const float* __restrict__ k_pts_g,
    const float* __restrict__ v_pts_g,
    const float* __restrict__ head_weights,
    const void* __restrict__ pair_bias,
    const float* __restrict__ mask,
    const void* __restrict__ out_scalar,
    const void* __restrict__ out_pair,
    const void* __restrict__ d_out_scalar,
    const void* __restrict__ d_out_pair,
    const float* __restrict__ g_g,            // [B, H, N, N_vp * 3]
    const float* __restrict__ lse,            // [B, H, N]
    float* __restrict__ o_g_out,              // [B, H, N, N_vp * 3]
    float* __restrict__ d_i_out,              // [B, H, N]
    int N,
    int H,
    int C_h,
    int N_qp,
    int N_vp,
    int C_z,
    float s_sc,
    float s_pt,
    float s_pr,
    bool has_bias,
    bool has_z,
    bool has_mask,
    bool raw_hw,
    bool bf16,
    bool need_gg) {
  extern __shared__ float smem[];
  const int qp3 = N_qp * 3;
  const int vp3 = N_vp * 3;
  const int stride_ks = C_h | 1;
  const int stride_kp = (qp3 > 0) ? (qp3 | 1) : 1;

  float* s_ks = smem;
  float* cur = s_ks + 32 * stride_ks;
  float* s_kp = (qp3 > 0) ? cur : nullptr;
  if (qp3 > 0) cur += 32 * stride_kp;
  float* s_vp = (vp3 > 0) ? cur : nullptr;
  if (vp3 > 0) cur += 32 * vp3;
  float* s_qs = cur;
  cur += 4 * C_h;
  float* s_qp = (qp3 > 0) ? cur : nullptr;
  if (qp3 > 0) cur += 4 * qp3;
  float* s_p = cur;
  cur += 4 * 32;
  uint8_t* s_jok = reinterpret_cast<uint8_t*>(cur);

  const int h = static_cast<int>(blockIdx.x);
  const int i0 = static_cast<int>(blockIdx.y) * 4;
  const int b = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int d0 = lane;
  const int d1 = lane + 32;
  const int i = i0 + w;
  const bool i_valid = (i < N);
  const bool i_ok = i_valid && ipa_mask_ok(mask, b, i, N, has_mask);
  const float lse_i = i_valid ? lse[(static_cast<int64_t>(b) * H + h) * N + i] : -INFINITY;
  const bool row_active = i_ok && isfinite(lse_i);

  float m_run = -INFINITY;
  float l_run = 0.0f;
  float acc_og0 = 0.0f, acc_og1 = 0.0f;

  if (row_active && need_gg && vp3 > 0) {
    const int64_t qs_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
    for (int c = lane; c < C_h; c += 32) {
      s_qs[w * C_h + c] = ipa_load_io(q_scalar, qs_base + c, bf16);
    }
    if (qp3 > 0) {
      const int64_t qp_base = ((static_cast<int64_t>(b) * H + h) * N + i) * qp3;
      for (int d = lane; d < qp3; d += 32) {
        s_qp[w * qp3 + d] = q_pts_g[qp_base + d];
      }
    }
  }
  __syncwarp();

  if (need_gg && vp3 > 0) {
    const float gamma_h = (N_qp > 0)
                              ? (raw_hw ? ipa_softplus_f32(head_weights[h]) : head_weights[h])
                              : 0.0f;
    const float pt_factor = 0.5f * s_pt * gamma_h;
    const int n_tiles = (N + 31) >> 5;
    for (int tile = 0; tile < n_tiles; ++tile) {
      const int j0 = tile << 5;
      const int k_cnt = min(32, N - j0);
      if (tid < 32) {
        s_jok[tid] = (tid < k_cnt && ipa_mask_ok(mask, b, j0 + tid, N, has_mask)) ? 1u : 0u;
      }
      __syncthreads();

      for (int idx = tid; idx < 32 * C_h; idx += 128) {
        const int k = idx / C_h;
        const int c = idx - k * C_h;
        if (k < k_cnt && s_jok[k]) {
          const int64_t ks_base = ((static_cast<int64_t>(b) * N + j0 + k) * H + h) * C_h;
          s_ks[k * stride_ks + c] = ipa_load_io(k_scalar, ks_base + c, bf16);
        } else {
          s_ks[k * stride_ks + c] = 0.0f;
        }
      }
      if (qp3 > 0) {
        for (int idx = tid; idx < 32 * qp3; idx += 128) {
          const int k = idx / qp3;
          const int d = idx - k * qp3;
          if (k < k_cnt && s_jok[k]) {
            const int64_t kp_base = ((static_cast<int64_t>(b) * H + h) * N + j0 + k) * qp3;
            s_kp[k * stride_kp + d] = k_pts_g[kp_base + d];
          } else {
            s_kp[k * stride_kp + d] = 0.0f;
          }
        }
      }
      for (int idx = tid; idx < 32 * vp3; idx += 128) {
        const int k = idx / vp3;
        const int d = idx - k * vp3;
        if (k < k_cnt && s_jok[k]) {
          const int64_t vp_base = ((static_cast<int64_t>(b) * H + h) * N + j0 + k) * vp3;
          s_vp[k * vp3 + d] = v_pts_g[vp_base + d];
        } else {
          s_vp[k * vp3 + d] = 0.0f;
        }
      }
      __syncthreads();

      if (row_active) {
        const bool ok = (lane < k_cnt) && (s_jok[lane] != 0u);
        float logit = -INFINITY;
        if (ok) {
          float dot_s = 0.0f;
          for (int c = 0; c < C_h; ++c) {
            dot_s = fmaf(s_qs[w * C_h + c], s_ks[lane * stride_ks + c], dot_s);
          }
          float lg = s_sc * dot_s;
          if (qp3 > 0) {
            float dist2 = 0.0f;
            for (int d = 0; d < qp3; ++d) {
              const float diff = s_qp[w * qp3 + d] - s_kp[lane * stride_kp + d];
              dist2 = fmaf(diff, diff, dist2);
            }
            lg = fmaf(-pt_factor, dist2, lg);
          }
          if (has_bias) {
            const int64_t b_off =
                ((static_cast<int64_t>(b) * N + i) * N + (j0 + lane)) * H + h;
            lg = fmaf(s_pr, ipa_load_io(pair_bias, b_off, bf16), lg);
          }
          if (isfinite(lg)) logit = lg;
        }
        const float m_tile = ipa_warp_max(logit);
        const float m_new = fmaxf(m_run, m_tile);
        const float alpha = isfinite(m_run) ? expf(m_run - m_new) : 0.0f;
        const float p_val = (isfinite(logit) && isfinite(m_new)) ? expf(logit - m_new) : 0.0f;
        s_p[w * 32 + lane] = p_val;
        l_run = fmaf(l_run, alpha, ipa_warp_sum(p_val));
        m_run = m_new;
        acc_og0 *= alpha;
        acc_og1 *= alpha;
        __syncwarp();
        for (int k = 0; k < k_cnt; ++k) {
          const float pk = s_p[w * 32 + k];
          if (pk == 0.0f) continue;
          if (d0 < vp3) acc_og0 = fmaf(pk, s_vp[k * vp3 + d0], acc_og0);
          if (d1 < vp3) acc_og1 = fmaf(pk, s_vp[k * vp3 + d1], acc_og1);
        }
      }
      __syncthreads();
    }
  }

  if (i_valid) {
    const int64_t gv_base = ((static_cast<int64_t>(b) * H + h) * N + i) * vp3;
    float d_partial = 0.0f;
    if (row_active) {
      if (d_out_scalar) {
        const int64_t s_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
        for (int c = lane; c < C_h; c += 32) {
          d_partial = fmaf(ipa_load_io(d_out_scalar, s_base + c, bf16),
                           ipa_load_io(out_scalar, s_base + c, bf16),
                           d_partial);
        }
      }
      if (need_gg && vp3 > 0) {
        const bool og_ok = isfinite(m_run) && (l_run > 0.0f) && isfinite(l_run);
        const float inv_l = og_ok ? (1.0f / l_run) : 0.0f;
        if (d0 < vp3) {
          const float ogv = og_ok ? (acc_og0 * inv_l) : 0.0f;
          o_g_out[gv_base + d0] = ogv;
          d_partial = fmaf(g_g[gv_base + d0], ogv, d_partial);
        }
        if (d1 < vp3) {
          const float ogv = og_ok ? (acc_og1 * inv_l) : 0.0f;
          o_g_out[gv_base + d1] = ogv;
          d_partial = fmaf(g_g[gv_base + d1], ogv, d_partial);
        }
      }
      if (has_z && C_z > 0 && d_out_pair) {
        const int64_t z_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_z;
        for (int c = lane; c < C_z; c += 32) {
          d_partial = fmaf(ipa_load_io(d_out_pair, z_base + c, bf16),
                           ipa_load_io(out_pair, z_base + c, bf16),
                           d_partial);
        }
      }
    } else if (vp3 > 0 && o_g_out) {
      for (int d = lane; d < vp3; d += 32) o_g_out[gv_base + d] = 0.0f;
    }
    const float d_sum = ipa_warp_sum(d_partial);
    if (lane == 0) {
      d_i_out[(static_cast<int64_t>(b) * H + h) * N + i] = row_active ? d_sum : 0.0f;
    }
  }
}

__device__ __forceinline__ float ipa_recompute_logit_gmem(
    const float* s_q_row,
    const float* s_qp_row,
    const void* k_scalar,
    const float* k_pts_g,
    const void* pair_bias,
    int b, int h, int i, int k, int N, int H, int C_h, int qp3,
    float s_sc, float pt_factor, float s_pr,
    bool has_bias, bool bf16) noexcept {
  const int64_t ks_b = ((static_cast<int64_t>(b) * N + k) * H + h) * C_h;
  float ds = 0.0f;
  for (int c = 0; c < C_h; ++c) {
    ds = fmaf(s_q_row[c], ipa_load_io(k_scalar, ks_b + c, bf16), ds);
  }
  float lg = s_sc * ds;
  if (qp3 > 0) {
    const int64_t kp_b = ((static_cast<int64_t>(b) * H + h) * N + k) * qp3;
    float d2 = 0.0f;
    for (int d = 0; d < qp3; ++d) {
      const float diff = s_qp_row[d] - k_pts_g[kp_b + d];
      d2 = fmaf(diff, diff, d2);
    }
    lg = fmaf(-pt_factor, d2, lg);
  }
  if (has_bias) {
    const int64_t bo = ((static_cast<int64_t>(b) * N + i) * N + k) * H + h;
    lg = fmaf(s_pr, ipa_load_io(pair_bias, bo, bf16), lg);
  }
  return lg;
}

struct IpaSoftmaxStats {
  float rmax;
  float invl;
};

__device__ __forceinline__ IpaSoftmaxStats ipa_compute_exact_softmax_stats(
    const float* s_q_row,
    const float* s_qp_row,
    const void* k_scalar,
    const float* k_pts_g,
    const void* pair_bias,
    const float* mask,
    int b, int h, int i, int N, int H, int C_h, int qp3, int lane,
    float s_sc, float pt_factor, float s_pr,
    bool has_bias, bool has_mask, bool bf16) noexcept {
  float rmax = -INFINITY;
  for (int kk = lane; kk < N; kk += 32) {
    if (!ipa_mask_ok(mask, b, kk, N, has_mask)) continue;
    const float lg = ipa_recompute_logit_gmem(
        s_q_row, s_qp_row, k_scalar, k_pts_g, pair_bias,
        b, h, i, kk, N, H, C_h, qp3, s_sc, pt_factor, s_pr, has_bias, bf16);
    if (isfinite(lg)) rmax = fmaxf(rmax, lg);
  }
  rmax = ipa_warp_max(rmax);
  float lsum = 0.0f;
  if (isfinite(rmax)) {
    for (int kk = lane; kk < N; kk += 32) {
      if (!ipa_mask_ok(mask, b, kk, N, has_mask)) continue;
      const float lg = ipa_recompute_logit_gmem(
          s_q_row, s_qp_row, k_scalar, k_pts_g, pair_bias,
          b, h, i, kk, N, H, C_h, qp3, s_sc, pt_factor, s_pr, has_bias, bf16);
      if (isfinite(lg)) lsum += expf(lg - rmax);
    }
    lsum = ipa_warp_sum(lsum);
  }
  const float invl = (isfinite(rmax) && lsum > 0.0f && isfinite(lsum)) ? (1.0f / lsum) : 0.0f;
  return IpaSoftmaxStats{rmax, invl};
}

// ============================================================================
// 4. Deterministic Backward Query Pass: d_q_scalar, d_q_pts_g, d_pair_bias,
//    and block-partial d_head_weights. ZERO atomics.
//    Grid: (B, H, ceil(N / 4)), Block: 128.
//    Max dynamic SMEM at (C_h=64, N_qp=16, N_vp=16, C_z=256): 37,664 B (< 48 KiB).
// ============================================================================

inline size_t ipa_bwd_q_smem_bytes(int C_h, int N_qp, int N_vp, int C_z, bool use_doz) noexcept {
  const int qp3 = N_qp * 3;
  const int vp3 = N_vp * 3;
  const int stride_ks = C_h | 1;
  const int stride_kp = (qp3 > 0) ? (qp3 | 1) : 1;
  size_t floats = 0;
  floats += 32ULL * static_cast<size_t>(stride_ks);                       // s_ks
  floats += (qp3 > 0) ? (32ULL * static_cast<size_t>(stride_kp)) : 0ULL;  // s_kp
  floats += 32ULL * static_cast<size_t>(C_h);                             // s_vs
  floats += (vp3 > 0) ? (32ULL * static_cast<size_t>(vp3)) : 0ULL;        // s_vp
  floats += 4ULL * static_cast<size_t>(C_h);                              // s_qs
  floats += (qp3 > 0) ? (4ULL * static_cast<size_t>(qp3)) : 0ULL;         // s_qp
  floats += 4ULL * static_cast<size_t>(C_h);                              // s_dos
  floats += (vp3 > 0) ? (4ULL * static_cast<size_t>(vp3)) : 0ULL;         // s_gg
  floats += (use_doz && C_z > 0) ? (4ULL * static_cast<size_t>(C_z)) : 0ULL;  // s_doz
  floats += 4ULL * 32ULL;                                                 // s_p
  floats += 4ULL * 32ULL;                                                 // s_da
  const size_t bytes = floats * sizeof(float) + 32ULL;                    // s_jok[32]
  return (bytes + 15ULL) & ~15ULL;
}

template <bool HAS_Z, bool HAS_PTS>
__global__ void __launch_bounds__(128, 2) ipa_bwd_q_kernel(
    const void* __restrict__ q_scalar,
    const void* __restrict__ k_scalar,
    const void* __restrict__ v_scalar,
    const float* __restrict__ q_pts_g,
    const float* __restrict__ k_pts_g,
    const float* __restrict__ v_pts_g,
    const float* __restrict__ head_weights,
    const void* __restrict__ pair_bias,
    const void* __restrict__ z,
    const float* __restrict__ mask,
    const void* __restrict__ d_out_scalar,
    const void* __restrict__ d_out_pair,
    const float* __restrict__ g_g,
    const float* __restrict__ lse,
    const float* __restrict__ d_i_buf,
    void* __restrict__ d_q_scalar,            // nullable
    float* __restrict__ d_q_pts_g,            // nullable
    void* __restrict__ d_pair_bias,           // nullable
    float* __restrict__ d_hw_part,            // [B, H, grid_i] or nullptr
    int N,
    int H,
    int C_h,
    int N_qp,
    int N_vp,
    int C_z,
    int grid_i,
    float s_sc,
    float s_pt,
    float s_pr,
    bool has_bias,
    bool has_z,
    bool has_mask,
    bool raw_hw,
    bool bf16,
    bool need_gg,
    bool need_dqg) {
  extern __shared__ float smem[];
  const int qp3 = HAS_PTS ? (N_qp * 3) : 0;
  const int vp3 = HAS_PTS ? (N_vp * 3) : 0;
  const int stride_ks = C_h | 1;
  const int stride_kp = (qp3 > 0) ? (qp3 | 1) : 1;
  const bool use_doz = HAS_Z && has_z && (C_z > 0) && (d_out_pair != nullptr);

  // Compact integer offsets derived directly from smem base (eliminates 20+ pinned pointer regs).
  const int off_kp = 32 * stride_ks;
  const int off_vs = off_kp + ((HAS_PTS && qp3 > 0) ? (32 * stride_kp) : 0);
  const int off_vp = off_vs + 32 * C_h;
  const int off_qs = off_vp + ((HAS_PTS && vp3 > 0) ? (32 * vp3) : 0);
  const int off_qp = off_qs + 4 * C_h;
  const int off_dos = off_qp + ((HAS_PTS && qp3 > 0) ? (4 * qp3) : 0);
  const int off_gg = off_dos + 4 * C_h;
  const int off_doz = off_gg + ((HAS_PTS && vp3 > 0) ? (4 * vp3) : 0);
  const int off_p = off_doz + ((HAS_Z && use_doz) ? (4 * C_z) : 0);
  // off_da = off_p + 128; s_jok = reinterpret_cast<uint8_t*>(smem + off_p + 256).

  const int h = static_cast<int>(blockIdx.x);
  const int bi = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int i0 = bi * 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int i = i0 + w;
  const bool i_valid = (i < N);
  const bool i_ok = i_valid && ipa_mask_ok(mask, b, i, N, has_mask);
  const float lse_i = i_valid ? lse[(static_cast<int64_t>(b) * H + h) * N + i] : -INFINITY;
  const float d_i = i_valid ? d_i_buf[(static_cast<int64_t>(b) * H + h) * N + i] : 0.0f;
  const bool row_active = i_ok && isfinite(lse_i);
  const bool z_vec4 = HAS_Z && use_doz && ((C_z & 3) == 0) && ipa_ptr_vec4_aligned(z, bf16);
  const int c4_cnt = HAS_Z ? (C_z >> 2) : 0;

  if (row_active) {
    const int64_t s_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
    for (int c = lane; c < C_h; c += 32) {
      smem[off_qs + w * C_h + c] = ipa_load_io(q_scalar, s_base + c, bf16);
      smem[off_dos + w * C_h + c] = d_out_scalar ? ipa_load_io(d_out_scalar, s_base + c, bf16) : 0.0f;
    }
    if constexpr (HAS_PTS) {
      if (qp3 > 0) {
        const int64_t qp_base = ((static_cast<int64_t>(b) * H + h) * N + i) * qp3;
        for (int d = lane; d < qp3; d += 32) smem[off_qp + w * qp3 + d] = q_pts_g[qp_base + d];
      }
      if (vp3 > 0) {
        const int64_t gv_base = ((static_cast<int64_t>(b) * H + h) * N + i) * vp3;
        for (int d = lane; d < vp3; d += 32) smem[off_gg + w * vp3 + d] = need_gg ? g_g[gv_base + d] : 0.0f;
      }
    }
    if constexpr (HAS_Z) {
      if (use_doz) {
        const int64_t z_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_z;
        for (int c = lane; c < C_z; c += 32) {
          smem[off_doz + w * C_z + c] = ipa_load_io(d_out_pair, z_base + c, bf16);
        }
      }
    }
  }
  __syncwarp();

  const float gamma_h = (HAS_PTS && N_qp > 0)
                            ? (raw_hw ? ipa_softplus_f32(head_weights[h]) : head_weights[h])
                            : 0.0f;
  const float pt_factor = HAS_PTS ? (0.5f * s_pt * gamma_h) : 0.0f;

  // Exact row_max + inv_sum pre-pass (never reads z, immune to -1e9 LSE precision loss).
  float row_max = -INFINITY;
  float inv_sum = 0.0f;
  if (row_active) {
    const IpaSoftmaxStats st = ipa_compute_exact_softmax_stats(
        smem + off_qs + w * C_h,
        (HAS_PTS && qp3 > 0) ? (smem + off_qp + w * qp3) : nullptr,
        k_scalar, k_pts_g, pair_bias, mask,
        b, h, i, N, H, C_h, qp3, lane,
        s_sc, pt_factor, s_pr, has_bias, has_mask, bf16);
    row_max = st.rmax;
    inv_sum = st.invl;
  }

  float acc_dqs0 = 0.0f, acc_dqs1 = 0.0f;
  float acc_dqg0 = 0.0f, acc_dqg1 = 0.0f;
  float acc_dgamma = 0.0f;

  const int n_tiles = (N + 31) >> 5;
  for (int tile = 0; tile < n_tiles; ++tile) {
    uint8_t* s_jok = reinterpret_cast<uint8_t*>(smem + off_p + 256);
    const int j0 = tile << 5;
    const int k_cnt = min(32, N - j0);
    if (tid < 32) {
      s_jok[tid] = (tid < k_cnt && ipa_mask_ok(mask, b, j0 + tid, N, has_mask)) ? 1u : 0u;
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * C_h; idx += 128) {
      const int k = idx / C_h;
      const int c = idx - k * C_h;
      if (k < k_cnt && s_jok[k]) {
        const int64_t kv_base = ((static_cast<int64_t>(b) * N + j0 + k) * H + h) * C_h;
        smem[k * stride_ks + c] = ipa_load_io(k_scalar, kv_base + c, bf16);
        smem[off_vs + k * C_h + c] = ipa_load_io(v_scalar, kv_base + c, bf16);
      } else {
        smem[k * stride_ks + c] = 0.0f;
        smem[off_vs + k * C_h + c] = 0.0f;
      }
    }
    if constexpr (HAS_PTS) {
      if (qp3 > 0) {
        for (int idx = tid; idx < 32 * qp3; idx += 128) {
          const int k = idx / qp3;
          const int d = idx - k * qp3;
          if (k < k_cnt && s_jok[k]) {
            const int64_t kp_base = ((static_cast<int64_t>(b) * H + h) * N + j0 + k) * qp3;
            smem[off_kp + k * stride_kp + d] = k_pts_g[kp_base + d];
          } else {
            smem[off_kp + k * stride_kp + d] = 0.0f;
          }
        }
      }
      if (vp3 > 0) {
        for (int idx = tid; idx < 32 * vp3; idx += 128) {
          const int k = idx / vp3;
          const int d = idx - k * vp3;
          if (k < k_cnt && s_jok[k]) {
            const int64_t vp_base = ((static_cast<int64_t>(b) * H + h) * N + j0 + k) * vp3;
            smem[off_vp + k * vp3 + d] = v_pts_g[vp_base + d];
          } else {
            smem[off_vp + k * vp3 + d] = 0.0f;
          }
        }
      }
    }
    __syncthreads();

    if (row_active) {
      const bool ok = (lane < k_cnt) && (s_jok[lane] != 0u);
      float p_val = 0.0f;
      float dp = 0.0f;
      float dist2 = 0.0f;
      if (ok && inv_sum > 0.0f) {
        float dot_s = 0.0f;
        for (int c = 0; c < C_h; ++c) {
          dot_s = fmaf(smem[off_qs + w * C_h + c], smem[lane * stride_ks + c], dot_s);
        }
        float logit = s_sc * dot_s;
        if constexpr (HAS_PTS) {
          if (qp3 > 0) {
            for (int d = 0; d < qp3; ++d) {
              const float diff = smem[off_qp + w * qp3 + d] - smem[off_kp + lane * stride_kp + d];
              dist2 = fmaf(diff, diff, dist2);
            }
            logit = fmaf(-pt_factor, dist2, logit);
          }
        }
        if (has_bias) {
          const int64_t b_off =
              ((static_cast<int64_t>(b) * N + i) * N + (j0 + lane)) * H + h;
          logit = fmaf(s_pr, ipa_load_io(pair_bias, b_off, bf16), logit);
        }
        if (isfinite(logit)) {
          p_val = expf(logit - row_max) * inv_sum;
          if (d_out_scalar) {
            for (int c = 0; c < C_h; ++c) {
              dp = fmaf(smem[off_dos + w * C_h + c], smem[off_vs + lane * C_h + c], dp);
            }
          }
          if constexpr (HAS_PTS) {
            if (need_gg && vp3 > 0) {
              for (int d = 0; d < vp3; ++d) {
                dp = fmaf(smem[off_gg + w * vp3 + d], smem[off_vp + lane * vp3 + d], dp);
              }
            }
          }
        }
      }
      smem[off_p + w * 32 + lane] = p_val;
      __syncwarp();

      // Cooperative coalesced vectorized dO_z · z dot product (32x fewer sectors than serial lane loop).
      if constexpr (HAS_Z) {
        if (use_doz) {
          const int doz_off = off_doz + w * C_z;
          float my_dp_z = 0.0f;
          for (int k = 0; k < k_cnt; ++k) {
            if (!s_jok[k] || smem[off_p + w * 32 + k] == 0.0f) continue;
            const int64_t z_row =
                ((static_cast<int64_t>(b) * N + i) * N + (j0 + k)) * C_z;
            float part = 0.0f;
            if (z_vec4) {
              for (int c4 = lane; c4 < c4_cnt; c4 += 32) {
                const float4 zv = ipa_load_vec4(z, z_row + c4 * 4, bf16);
                const int co = doz_off + c4 * 4;
                part = fmaf(smem[co + 0], zv.x, part);
                part = fmaf(smem[co + 1], zv.y, part);
                part = fmaf(smem[co + 2], zv.z, part);
                part = fmaf(smem[co + 3], zv.w, part);
              }
            } else {
              for (int c = lane; c < C_z; c += 32) {
                part = fmaf(smem[doz_off + c], ipa_load_io(z, z_row + c, bf16), part);
              }
            }
            const float dp_z = ipa_warp_sum(part);
            if (lane == k) my_dp_z = dp_z;
          }
          dp += my_dp_z;
        }
      }

      const float da_val = (ok && p_val != 0.0f) ? (p_val * (dp - d_i)) : 0.0f;
      if constexpr (HAS_PTS) {
        if (ok && qp3 > 0 && da_val != 0.0f) {
          acc_dgamma = fmaf((-0.5f * s_pt) * dist2, da_val, acc_dgamma);
        }
      }
      if (has_bias && d_pair_bias && lane < k_cnt) {
        const int64_t b_off =
            ((static_cast<int64_t>(b) * N + i) * N + (j0 + lane)) * H + h;
        ipa_store_io(d_pair_bias, b_off, ok ? (s_pr * da_val) : 0.0f, bf16);
      }
      smem[off_p + 128 + w * 32 + lane] = da_val;
      __syncwarp();

      const int d0 = lane;
      const int d1 = lane + 32;
      if (d_q_scalar || (HAS_PTS && need_dqg && qp3 > 0)) {
        for (int k = 0; k < k_cnt; ++k) {
          const float dak = smem[off_p + 128 + w * 32 + k];
          if (dak == 0.0f) continue;
          if (d_q_scalar) {
            const float sc_dak = s_sc * dak;
            if (d0 < C_h) acc_dqs0 = fmaf(sc_dak, smem[k * stride_ks + d0], acc_dqs0);
            if (d1 < C_h) acc_dqs1 = fmaf(sc_dak, smem[k * stride_ks + d1], acc_dqs1);
          }
          if constexpr (HAS_PTS) {
            if (need_dqg && qp3 > 0) {
              const float coeff = (-2.0f * pt_factor) * dak;
              if (d0 < qp3) acc_dqg0 = fmaf(coeff, smem[off_qp + w * qp3 + d0] - smem[off_kp + k * stride_kp + d0], acc_dqg0);
              if (d1 < qp3) acc_dqg1 = fmaf(coeff, smem[off_qp + w * qp3 + d1] - smem[off_kp + k * stride_kp + d1], acc_dqg1);
            }
          }
        }
      }
    } else if (i_valid && has_bias && d_pair_bias && lane < k_cnt) {
      const int64_t b_off =
          ((static_cast<int64_t>(b) * N + i) * N + (j0 + lane)) * H + h;
      ipa_store_io(d_pair_bias, b_off, 0.0f, bf16);
    }
    __syncthreads();
  }

  if (i_valid) {
    const int d0 = lane;
    const int d1 = lane + 32;
    if (d_q_scalar) {
      const int64_t s_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
      if (d0 < C_h) ipa_store_io(d_q_scalar, s_base + d0, row_active ? acc_dqs0 : 0.0f, bf16);
      if (d1 < C_h) ipa_store_io(d_q_scalar, s_base + d1, row_active ? acc_dqs1 : 0.0f, bf16);
    }
    if constexpr (HAS_PTS) {
      if (need_dqg && d_q_pts_g && qp3 > 0) {
        const int64_t qp_base = ((static_cast<int64_t>(b) * H + h) * N + i) * qp3;
        if (d0 < qp3) d_q_pts_g[qp_base + d0] = row_active ? acc_dqg0 : 0.0f;
        if (d1 < qp3) d_q_pts_g[qp_base + d1] = row_active ? acc_dqg1 : 0.0f;
      }
    }
  }

  if constexpr (HAS_PTS) {
    if (d_hw_part && N_qp > 0) {
      const float wsum = ipa_warp_sum(row_active ? acc_dgamma : 0.0f);
      if (lane == 0) smem[off_p + w] = wsum;
      __syncthreads();
      if (tid == 0) {
        d_hw_part[(static_cast<int64_t>(b) * H + h) * grid_i + bi] =
            (smem[off_p + 0] + smem[off_p + 1]) + (smem[off_p + 2] + smem[off_p + 3]);
      }
    }
  }
}

// ============================================================================
// 4b. Multi-Head Shared-z Backward Query Pass (deterministic, ZERO atomics,
//     ZERO register spills): H_BLK heads share ONE coalesced float4 load of
//     z[b, i, j, :] in SMEM (cuts z HBM traffic up to 12x on pair_N512!).
//     Processes 4 rows i0..i0+3 per CTA so d_hw_part [B, H, grid_i] needs
//     ZERO atomics and ZERO ABI changes.
// ============================================================================

template <int H_BLK, int Z_VEC_ITERS>
inline size_t ipa_bwd_q_shared_z_smem_bytes(int C_z) noexcept {
  constexpr int K_Z = (Z_VEC_ITERS == 1) ? 8 : 4;
  size_t floats = 0;
  floats += static_cast<size_t>(K_Z) * static_cast<size_t>(C_z);  // s_z (16B aligned at offset 0)
  floats += static_cast<size_t>(H_BLK) * 32ULL;                   // s_p
  floats += static_cast<size_t>(H_BLK) * 32ULL;                   // s_da (stores dist2)
  floats += static_cast<size_t>(H_BLK) * 32ULL;                   // s_q (cold exact branch)
  floats += static_cast<size_t>(H_BLK) * 32ULL;                   // s_qp (cold exact branch)
  const size_t bytes = floats * sizeof(float) + 32ULL;            // s_jok[32]
  return (bytes + 15ULL) & ~15ULL;
}

template <int Z_VEC_ITERS>
struct IpaDozLane {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
};

template <>
struct IpaDozLane<2> {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
};

template <int Z_VEC_ITERS>
__device__ __forceinline__ IpaDozLane<Z_VEC_ITERS> ipa_load_doz_lane(
    const void* d_out_pair, int64_t doz_base, int lane, int C_z, bool bf16) noexcept {
  IpaDozLane<Z_VEC_ITERS> r{};
  if (lane < C_z) r.d0 = ipa_load_io(d_out_pair, doz_base + lane, bf16);
  if (lane + 32 < C_z) r.d1 = ipa_load_io(d_out_pair, doz_base + lane + 32, bf16);
  if (lane + 64 < C_z) r.d2 = ipa_load_io(d_out_pair, doz_base + lane + 64, bf16);
  if (lane + 96 < C_z) r.d3 = ipa_load_io(d_out_pair, doz_base + lane + 96, bf16);
  if constexpr (Z_VEC_ITERS == 2) {
    if (lane + 128 < C_z) r.d4 = ipa_load_io(d_out_pair, doz_base + lane + 128, bf16);
    if (lane + 160 < C_z) r.d5 = ipa_load_io(d_out_pair, doz_base + lane + 160, bf16);
    if (lane + 192 < C_z) r.d6 = ipa_load_io(d_out_pair, doz_base + lane + 192, bf16);
    if (lane + 224 < C_z) r.d7 = ipa_load_io(d_out_pair, doz_base + lane + 224, bf16);
  }
  return r;
}

template <int Z_VEC_ITERS>
__device__ __forceinline__ float ipa_accum_doz_lane(
    float dp_part, const IpaDozLane<Z_VEC_ITERS>& doz,
    const float* s_z_row, int lane, int C_z) noexcept {
  if (lane < C_z) dp_part = fmaf(doz.d0, s_z_row[lane], dp_part);
  if (lane + 32 < C_z) dp_part = fmaf(doz.d1, s_z_row[lane + 32], dp_part);
  if (lane + 64 < C_z) dp_part = fmaf(doz.d2, s_z_row[lane + 64], dp_part);
  if (lane + 96 < C_z) dp_part = fmaf(doz.d3, s_z_row[lane + 96], dp_part);
  if constexpr (Z_VEC_ITERS == 2) {
    if (lane + 128 < C_z) dp_part = fmaf(doz.d4, s_z_row[lane + 128], dp_part);
    if (lane + 160 < C_z) dp_part = fmaf(doz.d5, s_z_row[lane + 160], dp_part);
    if (lane + 192 < C_z) dp_part = fmaf(doz.d6, s_z_row[lane + 192], dp_part);
    if (lane + 224 < C_z) dp_part = fmaf(doz.d7, s_z_row[lane + 224], dp_part);
  }
  return dp_part;
}

template <int H_BLK, int Z_VEC_ITERS>
__global__ void __launch_bounds__(H_BLK * 32, 1) ipa_bwd_q_shared_z_kernel(
    const void* __restrict__ q_scalar,
    const void* __restrict__ k_scalar,
    const void* __restrict__ v_scalar,
    const float* __restrict__ q_pts_g,
    const float* __restrict__ k_pts_g,
    const float* __restrict__ v_pts_g,
    const float* __restrict__ head_weights,
    const void* __restrict__ pair_bias,
    const void* __restrict__ z,
    const float* __restrict__ mask,
    const void* __restrict__ d_out_scalar,
    const void* __restrict__ d_out_pair,
    const float* __restrict__ g_g,
    const float* __restrict__ lse,
    const float* __restrict__ d_i_buf,
    void* __restrict__ d_q_scalar,
    float* __restrict__ d_q_pts_g,
    void* __restrict__ d_pair_bias,
    float* __restrict__ d_hw_part,
    int N,
    int H,
    int C_h,
    int N_qp,
    int N_vp,
    int C_z,
    int grid_i,
    float s_sc,
    float s_pt,
    float s_pr,
    bool has_bias,
    bool has_mask,
    bool raw_hw,
    bool bf16,
    bool need_gg,
    bool need_dqg) {
  static_assert(H_BLK == 4 || H_BLK == 8 || H_BLK == 12, "H_BLK must be 4, 8, or 12");
  static_assert(Z_VEC_ITERS == 1 || Z_VEC_ITERS == 2, "Z_VEC_ITERS must be 1 or 2");
  constexpr int K_Z = (Z_VEC_ITERS == 1) ? 8 : 4;
  constexpr int kThreads = H_BLK * 32;
  extern __shared__ float smem[];

  const int qp3 = N_qp * 3;
  const int vp3 = N_vp * 3;
  const int c4_cnt = C_z >> 2;
  // Derive s_p/s_da/s_q/s_qp/s_jok from smem offsets (eliminates 10 pinned pointer regs).
  const int off_p = K_Z * C_z;

  const int h0 = static_cast<int>(blockIdx.x) * H_BLK;
  const int bi = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int i0 = bi * 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int h = h0 + w;
  const bool h_valid = (h < H);

  const float pt_factor = (h_valid && N_qp > 0)
                              ? (0.5f * s_pt *
                                 (raw_hw ? ipa_softplus_f32(head_weights[h]) : head_weights[h]))
                              : 0.0f;
  const int n_tiles = (N + 31) >> 5;

  float dgamma_blk = 0.0f;

  for (int r_i = 0; r_i < 4; ++r_i) {
    const int i = i0 + r_i;
    if (i >= N) break;
    const bool i_ok = ipa_mask_ok(mask, b, i, N, has_mask);
    const float lse_h = h_valid ? lse[(static_cast<int64_t>(b) * H + h) * N + i] : -INFINITY;
    const float d_i = h_valid ? d_i_buf[(static_cast<int64_t>(b) * H + h) * N + i] : 0.0f;
    const bool row_active = h_valid && i_ok && isfinite(lse_h);

    float qs = 0.0f, dos = 0.0f, qp = 0.0f, gg = 0.0f;
    if (row_active) {
      const int64_t s_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
      if (lane < C_h) {
        qs = ipa_load_io(q_scalar, s_base + lane, bf16);
        dos = d_out_scalar ? ipa_load_io(d_out_scalar, s_base + lane, bf16) : 0.0f;
      }
      if (qp3 > 0 && lane < qp3) {
        const int64_t qp_base = ((static_cast<int64_t>(b) * H + h) * N + i) * qp3;
        qp = q_pts_g[qp_base + lane];
      }
      if (need_gg && vp3 > 0 && lane < vp3) {
        const int64_t gv_base = ((static_cast<int64_t>(b) * H + h) * N + i) * vp3;
        gg = g_g[gv_base + lane];
      }
    }

    bool use_exact = row_active && (fabsf(lse_h) > 16.0f);
    float row_max = -INFINITY;
    float inv_sum = 0.0f;
    if (use_exact) {
      float* s_q = smem + off_p + 2 * kThreads;
      float* s_qp = smem + off_p + 3 * kThreads;
      s_q[w * 32 + lane] = qs;
      s_qp[w * 32 + lane] = qp;
      __syncwarp();
      const IpaSoftmaxStats st = ipa_compute_exact_softmax_stats(
          s_q + w * 32, (qp3 > 0) ? (s_qp + w * 32) : nullptr,
          k_scalar, k_pts_g, pair_bias, mask,
          b, h, i, N, H, C_h, qp3, lane,
          s_sc, pt_factor, s_pr, has_bias, has_mask, bf16);
      row_max = st.rmax;
      inv_sum = st.invl;
    }

    float acc_dqs = 0.0f;
    float acc_dqg = 0.0f;
    float acc_dgamma = 0.0f;
    bool retry_exact = false;

    for (int pass = 0; pass < 2; ++pass) {
      const bool w_run = (pass == 0) ? row_active : retry_exact;
      if (pass == 1) {
        if (retry_exact) {
          float* s_q = smem + off_p + 2 * kThreads;
          float* s_qp = smem + off_p + 3 * kThreads;
          s_q[w * 32 + lane] = qs;
          s_qp[w * 32 + lane] = qp;
          __syncwarp();
          const IpaSoftmaxStats st = ipa_compute_exact_softmax_stats(
              s_q + w * 32, (qp3 > 0) ? (s_qp + w * 32) : nullptr,
              k_scalar, k_pts_g, pair_bias, mask,
              b, h, i, N, H, C_h, qp3, lane,
              s_sc, pt_factor, s_pr, has_bias, has_mask, bf16);
          row_max = st.rmax;
          inv_sum = st.invl;
          use_exact = true;
          acc_dqs = 0.0f;
          acc_dqg = 0.0f;
          acc_dgamma = 0.0f;
        }
      }

      for (int tile = 0; tile < n_tiles; ++tile) {
        uint8_t* s_jok = reinterpret_cast<uint8_t*>(smem + off_p + 4 * kThreads);
        const int j0 = tile << 5;
        const int k_cnt = min(32, N - j0);
        if (tid < 32) {
          s_jok[tid] = (tid < k_cnt && ipa_mask_ok(mask, b, j0 + tid, N, has_mask)) ? 1u : 0u;
        }
        __syncthreads();

        if (w_run) {
          float my_bias = 0.0f;
          if (has_bias && lane < k_cnt && s_jok[lane]) {
            const int64_t b_off = ((static_cast<int64_t>(b) * N + i) * N + (j0 + lane)) * H + h;
            my_bias = ipa_load_io(pair_bias, b_off, bf16);
          }
          float my_logit = -INFINITY;
          float my_dist2 = 0.0f;
          for (int k = 0; k < k_cnt; ++k) {
            if (!s_jok[k]) continue;
            const int j = j0 + k;
            const int64_t ks_base = ((static_cast<int64_t>(b) * N + j) * H + h) * C_h;
            const float ks = (lane < C_h) ? ipa_load_io(k_scalar, ks_base + lane, bf16) : 0.0f;
            float dot_s = 0.0f;
            for (int c = 0; c < C_h; ++c) {
              const float qv = __shfl_sync(0xffffffffu, qs, c);
              const float kv = __shfl_sync(0xffffffffu, ks, c);
              if (lane == k) dot_s = fmaf(qv, kv, dot_s);
            }
            float lg = s_sc * dot_s;
            float d2 = 0.0f;
            if (qp3 > 0) {
              const int64_t kp_base = ((static_cast<int64_t>(b) * H + h) * N + j) * qp3;
              const float kp = (lane < qp3) ? k_pts_g[kp_base + lane] : 0.0f;
              for (int d = 0; d < qp3; ++d) {
                const float qv = __shfl_sync(0xffffffffu, qp, d);
                const float kv = __shfl_sync(0xffffffffu, kp, d);
                const float diff = qv - kv;
                if (lane == k) d2 = fmaf(diff, diff, d2);
              }
              lg = fmaf(-pt_factor, d2, lg);
            }
            if (lane == k) {
              if (has_bias) lg = fmaf(s_pr, my_bias, lg);
              if (isfinite(lg)) my_logit = lg;
              my_dist2 = d2;
            }
          }
          const bool ok = (lane < k_cnt) && (s_jok[lane] != 0u);
          bool bad_tile = false;
          if (pass == 0 && !use_exact) {
            const bool bad = ok && isfinite(my_logit) && (my_logit - lse_h > 0.25f);
            bad_tile = (__any_sync(0xffffffffu, bad) != 0);
            if (bad_tile) retry_exact = true;
          }
          float p_val = 0.0f;
          if (!bad_tile && ok && isfinite(my_logit)) {
            if (use_exact) {
              p_val = (inv_sum > 0.0f) ? (expf(my_logit - row_max) * inv_sum) : 0.0f;
            } else {
              p_val = expf(my_logit - lse_h);
            }
          }
          smem[off_p + w * 32 + lane] = p_val;
          smem[off_p + kThreads + w * 32 + lane] = my_dist2;
        } else {
          smem[off_p + w * 32 + lane] = 0.0f;
          if (pass == 0 && h_valid && !row_active && has_bias && d_pair_bias && lane < k_cnt) {
            const int64_t b_off = ((static_cast<int64_t>(b) * N + i) * N + (j0 + lane)) * H + h;
            ipa_store_io(d_pair_bias, b_off, 0.0f, bf16);
          }
        }
        __syncthreads();

        for (int k0 = 0; k0 < k_cnt; k0 += K_Z) {
          const int r_cnt = min(K_Z, k_cnt - k0);
          if (tid < r_cnt) {
            const int k = k0 + tid;
            bool any_p = false;
#pragma unroll
            for (int hw = 0; hw < H_BLK; ++hw) {
              if (smem[off_p + hw * 32 + k] != 0.0f) any_p = true;
            }
            s_jok[tid] = static_cast<uint8_t>((s_jok[tid] & 1u) | (any_p ? 0x80u : 0u));
          }
          __syncthreads();

          const int64_t z_row_base = (static_cast<int64_t>(b) * N + i) * N + (j0 + k0);
          if (c4_cnt == 32) {
            const int total_f4 = r_cnt << 5;
            for (int idx = tid; idx < total_f4; idx += kThreads) {
              const int r = idx >> 5;
              const int c4 = idx & 31;
              if ((s_jok[r] & 0x80u) != 0u) {
                const int64_t z_row = (z_row_base + r) * C_z;
                reinterpret_cast<float4*>(smem)[idx] =
                    ipa_load_vec4(z, z_row + (c4 << 2), bf16);
              }
            }
          } else {
            const int total_f4 = r_cnt * c4_cnt;
            for (int idx = tid; idx < total_f4; idx += kThreads) {
              const int r = idx / c4_cnt;
              const int c4 = idx - r * c4_cnt;
              if ((s_jok[r] & 0x80u) != 0u) {
                const int64_t z_row = (z_row_base + r) * C_z;
                reinterpret_cast<float4*>(smem)[r * c4_cnt + c4] =
                    ipa_load_vec4(z, z_row + (c4 << 2), bf16);
              }
            }
          }
          __syncthreads();

          if (w_run) {
            // Defer doz load out of logit/exact/SMEM-load loops (frees 4-8 regs on sm_80!).
            bool any_w_p = false;
            for (int r = 0; r < r_cnt; ++r) {
              if (smem[off_p + w * 32 + k0 + r] != 0.0f) {
                any_w_p = true;
                break;
              }
            }
            IpaDozLane<Z_VEC_ITERS> doz{};
            if (any_w_p) {
              const int64_t doz_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_z;
              doz = ipa_load_doz_lane<Z_VEC_ITERS>(d_out_pair, doz_base, lane, C_z, bf16);
            }
            for (int r = 0; r < r_cnt; ++r) {
              const int kl = k0 + r;
              const float pk = smem[off_p + w * 32 + kl];
              const int j = j0 + kl;
              float da_val = 0.0f;
              if (pk != 0.0f) {
                float dp_sv = 0.0f;
                if (d_out_scalar && lane < C_h) {
                  const int64_t vs_base = ((static_cast<int64_t>(b) * N + j) * H + h) * C_h;
                  dp_sv = dos * ipa_load_io(v_scalar, vs_base + lane, bf16);
                }
                if (need_gg && vp3 > 0 && lane < vp3) {
                  const int64_t vp_base = ((static_cast<int64_t>(b) * H + h) * N + j) * vp3;
                  dp_sv = fmaf(gg, v_pts_g[vp_base + lane], dp_sv);
                }
                const float* s_z_row = smem + static_cast<size_t>(r) * static_cast<size_t>(C_z);
                const float dp = ipa_warp_sum(
                    ipa_accum_doz_lane<Z_VEC_ITERS>(dp_sv, doz, s_z_row, lane, C_z));
                da_val = pk * (dp - d_i);
                if (qp3 > 0 && da_val != 0.0f) {
                  acc_dgamma = fmaf((-0.5f * s_pt) * smem[off_p + kThreads + w * 32 + kl], da_val, acc_dgamma);
                }
                if (d_q_scalar && lane < C_h) {
                  const int64_t ks_base = ((static_cast<int64_t>(b) * N + j) * H + h) * C_h;
                  acc_dqs = fmaf(s_sc * da_val, ipa_load_io(k_scalar, ks_base + lane, bf16), acc_dqs);
                }
                if (need_dqg && qp3 > 0 && lane < qp3) {
                  const int64_t kp_base = ((static_cast<int64_t>(b) * H + h) * N + j) * qp3;
                  acc_dqg = fmaf((-2.0f * pt_factor) * da_val, qp - k_pts_g[kp_base + lane], acc_dqg);
                }
              }
              if (has_bias && d_pair_bias && lane == 0) {
                const int64_t b_off = ((static_cast<int64_t>(b) * N + i) * N + j) * H + h;
                ipa_store_io(d_pair_bias, b_off, s_pr * da_val, bf16);
              }
            }
          }
          __syncthreads();
        }
      }

      if (pass == 0) {
        const bool any_retry = (__syncthreads_or(retry_exact ? 1 : 0) != 0);
        if (!any_retry) break;
      }
    }

    if (h_valid) {
      if (d_q_scalar && lane < C_h) {
        const int64_t s_base = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
        ipa_store_io(d_q_scalar, s_base + lane, row_active ? acc_dqs : 0.0f, bf16);
      }
      if (need_dqg && d_q_pts_g && qp3 > 0 && lane < qp3) {
        const int64_t qp_base = ((static_cast<int64_t>(b) * H + h) * N + i) * qp3;
        d_q_pts_g[qp_base + lane] = row_active ? acc_dqg : 0.0f;
      }
      if (d_hw_part && N_qp > 0 && row_active) {
        dgamma_blk += acc_dgamma;
      }
    }
  }

  if (h_valid && d_hw_part && N_qp > 0 && lane == 0) {
    d_hw_part[(static_cast<int64_t>(b) * H + h) * grid_i + bi] = dgamma_blk;
  }
}

// ============================================================================
// 5. Deterministic Backward Key/Value Pass: d_k_scalar, d_v_scalar,
//    d_k_pts_g, d_v_pts_g. ZERO atomics, ZERO local register spills (0 B).
//    - Templated <HAS_Z, HAS_PTS> eliminates dead point/pair registers in
//      pair-only workloads (e.g. pair_N512).
//    - Stages d_k_s / d_v_s / d_k_p / d_v_p accumulators in SMEM (s_acc),
//      derives secondary SMEM pointers from offsets, and returns exact softmax
//      stats by value (zero stack-frame pointer escapes).
//    - Preserves adversarial logit - s_lse[lane] > 0.25f recompute guard.
//    Grid: (H, ceil(N / 4), B), Block: 128 (4 warps, 1 warp/key row).
//    Max dynamic SMEM at (C_h=64, N_qp=16, N_vp=16): 37,920 B (< 48 KiB).
// ============================================================================

inline size_t ipa_bwd_kv_smem_bytes(int C_h, int N_qp, int N_vp, bool has_pts = true) noexcept {
  const int qp3 = has_pts ? (N_qp * 3) : 0;
  const int vp3 = has_pts ? (N_vp * 3) : 0;
  const int stride_ks = C_h | 1;
  const int stride_kp = (qp3 > 0) ? (qp3 | 1) : 1;
  size_t floats = 0;
  floats += 32ULL * static_cast<size_t>(stride_ks);                       // s_qs
  floats += (qp3 > 0) ? (32ULL * static_cast<size_t>(stride_kp)) : 0ULL;  // s_qp
  floats += 32ULL * static_cast<size_t>(C_h);                             // s_dos
  floats += (vp3 > 0) ? (32ULL * static_cast<size_t>(vp3)) : 0ULL;        // s_gg
  floats += 4ULL * static_cast<size_t>(C_h);                              // s_ks
  floats += (qp3 > 0) ? (4ULL * static_cast<size_t>(qp3)) : 0ULL;         // s_kg
  floats += 4ULL * static_cast<size_t>(C_h);                              // s_vs
  floats += (vp3 > 0) ? (4ULL * static_cast<size_t>(vp3)) : 0ULL;         // s_vg
  floats += 32ULL;                                                        // s_lse
  floats += 32ULL;                                                        // s_d
  floats += 4ULL * 32ULL;                                                 // s_p
  floats += 4ULL * 32ULL;                                                 // s_da
  floats += 4ULL * 32ULL;                                                 // s_rmax
  floats += 4ULL * 32ULL;                                                 // s_invl
  floats += (has_pts ? 8ULL : 4ULL) * 4ULL * 32ULL;                       // s_acc (SMEM-staged!)
  const size_t bytes = floats * sizeof(float) + 32ULL;                    // s_iok[32]
  return (bytes + 15ULL) & ~15ULL;
}

template <bool HAS_Z, bool HAS_PTS>
__global__ void __launch_bounds__(128, 2) ipa_bwd_kv_kernel(
    const void* __restrict__ q_scalar,
    const void* __restrict__ k_scalar,
    const void* __restrict__ v_scalar,
    const float* __restrict__ q_pts_g,
    const float* __restrict__ k_pts_g,
    const float* __restrict__ v_pts_g,
    const float* __restrict__ head_weights,
    const void* __restrict__ pair_bias,
    const void* __restrict__ z,
    const float* __restrict__ mask,
    const void* __restrict__ d_out_scalar,
    const void* __restrict__ d_out_pair,
    const float* __restrict__ g_g,
    const float* __restrict__ lse,
    const float* __restrict__ d_i_buf,
    void* __restrict__ d_k_scalar,            // nullable
    void* __restrict__ d_v_scalar,            // nullable
    float* __restrict__ d_k_pts_g,            // nullable
    float* __restrict__ d_v_pts_g,            // nullable
    int N,
    int H,
    int C_h,
    int N_qp,
    int N_vp,
    int C_z,
    float s_sc,
    float s_pt,
    float s_pr,
    bool has_bias,
    bool has_z,
    bool has_mask,
    bool raw_hw,
    bool bf16,
    bool need_gg,
    bool need_dkg,
    bool need_dvg) {
  extern __shared__ float smem[];
  const int qp3 = HAS_PTS ? (N_qp * 3) : 0;
  const int vp3 = HAS_PTS ? (N_vp * 3) : 0;
  const int stride_ks = C_h | 1;
  const int stride_kp = (qp3 > 0) ? (qp3 | 1) : 1;

  // Compact integer offsets derived directly from smem base (eliminates 12+ pinned pointer regs).
  const int off_qp = 32 * stride_ks;
  const int off_dos = off_qp + ((HAS_PTS && qp3 > 0) ? (32 * stride_kp) : 0);
  const int off_gg = off_dos + 32 * C_h;
  const int off_ks = off_gg + ((HAS_PTS && vp3 > 0) ? (32 * vp3) : 0);
  const int off_kg = off_ks + 4 * C_h;
  const int off_vs = off_kg + ((HAS_PTS && qp3 > 0) ? (4 * qp3) : 0);
  const int off_vg = off_vs + 4 * C_h;
  const int off_lse = off_vg + ((HAS_PTS && vp3 > 0) ? (4 * vp3) : 0);
  const int off_d = off_lse + 32;
  const int off_p = off_d + 32;
  const int off_da = off_p + 128;
  const int off_rmax = off_da + 128;
  const int off_invl = off_rmax + 128;
  const int off_acc = off_invl + 128;
  constexpr int kAccPlanes = HAS_PTS ? 8 : 4;
  uint8_t* s_iok = reinterpret_cast<uint8_t*>(smem + off_acc + kAccPlanes * 128);

  const int h = static_cast<int>(blockIdx.x);
  const int j0 = static_cast<int>(blockIdx.y) * 4;
  const int b = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int j = j0 + w;
  const bool j_valid = (j < N);
  const bool j_ok = j_valid && ipa_mask_ok(mask, b, j, N, has_mask);
  const bool use_doz = HAS_Z && has_z && (C_z > 0) && (d_out_pair != nullptr);
  const bool z_vec4 = use_doz && ((C_z & 3) == 0) &&
                      ipa_ptr_vec4_aligned(z, bf16) && ipa_ptr_vec4_aligned(d_out_pair, bf16);
  const int c4_cnt = HAS_Z ? (C_z >> 2) : 0;

  // Zero SMEM-staged accumulators (planes: 0=dks0, 1=dks1, 2=dvs0, 3=dvs1, [4..7=dkg0/1,dvg0/1]).
#pragma unroll
  for (int pl = 0; pl < kAccPlanes; ++pl) {
    smem[off_acc + pl * 128 + tid] = 0.0f;
  }

  if (j_ok) {
    const int64_t kv_base = ((static_cast<int64_t>(b) * N + j) * H + h) * C_h;
    for (int c = lane; c < C_h; c += 32) {
      smem[off_ks + w * C_h + c] = ipa_load_io(k_scalar, kv_base + c, bf16);
      smem[off_vs + w * C_h + c] = ipa_load_io(v_scalar, kv_base + c, bf16);
    }
    if constexpr (HAS_PTS) {
      if (qp3 > 0) {
        const int64_t kp_base = ((static_cast<int64_t>(b) * H + h) * N + j) * qp3;
        for (int d = lane; d < qp3; d += 32) smem[off_kg + w * qp3 + d] = k_pts_g[kp_base + d];
      }
      if (vp3 > 0) {
        const int64_t vp_base = ((static_cast<int64_t>(b) * H + h) * N + j) * vp3;
        for (int d = lane; d < vp3; d += 32) smem[off_vg + w * vp3 + d] = v_pts_g[vp_base + d];
      }
    }
  }
  __syncwarp();

  const float gamma_h = (HAS_PTS && N_qp > 0)
                            ? (raw_hw ? ipa_softplus_f32(head_weights[h]) : head_weights[h])
                            : 0.0f;
  const float pt_factor = HAS_PTS ? (0.5f * s_pt * gamma_h) : 0.0f;
  const float pt_grad_coeff = HAS_PTS ? (-s_pt * gamma_h) : 0.0f;

  const int n_tiles = (N + 31) >> 5;
  for (int tile = 0; tile < n_tiles; ++tile) {
    const int i0 = tile << 5;
    const int i_cnt = min(32, N - i0);
    if (tid < 32) {
      const int ii = i0 + tid;
      const bool ok_i = (tid < i_cnt) && ipa_mask_ok(mask, b, ii, N, has_mask);
      const float lv = ok_i ? lse[(static_cast<int64_t>(b) * H + h) * N + ii] : -INFINITY;
      const bool active_i = ok_i && isfinite(lv);
      s_iok[tid] = active_i ? 1u : 0u;
      smem[off_lse + tid] = lv;
      smem[off_d + tid] = active_i ? d_i_buf[(static_cast<int64_t>(b) * H + h) * N + ii] : 0.0f;
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * C_h; idx += 128) {
      const int k = idx / C_h;
      const int c = idx - k * C_h;
      if (k < i_cnt && s_iok[k]) {
        const int64_t q_base = ((static_cast<int64_t>(b) * N + i0 + k) * H + h) * C_h;
        smem[k * stride_ks + c] = ipa_load_io(q_scalar, q_base + c, bf16);
        smem[off_dos + k * C_h + c] = d_out_scalar ? ipa_load_io(d_out_scalar, q_base + c, bf16) : 0.0f;
      } else {
        smem[k * stride_ks + c] = 0.0f;
        smem[off_dos + k * C_h + c] = 0.0f;
      }
    }
    if constexpr (HAS_PTS) {
      if (qp3 > 0) {
        for (int idx = tid; idx < 32 * qp3; idx += 128) {
          const int k = idx / qp3;
          const int d = idx - k * qp3;
          if (k < i_cnt && s_iok[k]) {
            const int64_t qp_base = ((static_cast<int64_t>(b) * H + h) * N + i0 + k) * qp3;
            smem[off_qp + k * stride_kp + d] = q_pts_g[qp_base + d];
          } else {
            smem[off_qp + k * stride_kp + d] = 0.0f;
          }
        }
      }
      if (vp3 > 0) {
        for (int idx = tid; idx < 32 * vp3; idx += 128) {
          const int k = idx / vp3;
          const int d = idx - k * vp3;
          if (k < i_cnt && s_iok[k] && need_gg) {
            const int64_t gv_base = ((static_cast<int64_t>(b) * H + h) * N + i0 + k) * vp3;
            smem[off_gg + k * vp3 + d] = g_g[gv_base + d];
          } else {
            smem[off_gg + k * vp3 + d] = 0.0f;
          }
        }
      }
    }
    __syncthreads();

    if (j_ok) {
      const float* s_lse = smem + off_lse;
      const bool ok = (lane < i_cnt) && (s_iok[lane] != 0u);
      float logit = -INFINITY;
      if (ok) {
        const int ii = i0 + lane;
        float dot_s = 0.0f;
        for (int c = 0; c < C_h; ++c) {
          dot_s = fmaf(smem[lane * stride_ks + c], smem[off_ks + w * C_h + c], dot_s);
        }
        logit = s_sc * dot_s;
        if constexpr (HAS_PTS) {
          if (qp3 > 0) {
            float dist2 = 0.0f;
            for (int d = 0; d < qp3; ++d) {
              const float diff = smem[off_qp + lane * stride_kp + d] - smem[off_kg + w * qp3 + d];
              dist2 = fmaf(diff, diff, dist2);
            }
            logit = fmaf(-pt_factor, dist2, logit);
          }
        }
        if (has_bias) {
          const int64_t b_off =
              ((static_cast<int64_t>(b) * N + ii) * N + j) * H + h;
          logit = fmaf(s_pr, ipa_load_io(pair_bias, b_off, bf16), logit);
        }
      }
      // Exact row_max + inv_sum recomputation for extreme-magnitude rows (|lse| > 16)
      // or any logit exceeding stored LSE by > 0.25, eliminating overflow on adversarial inputs
      // with zero overhead on normal logits.
      const bool need_exact =
          ok && (fabsf(s_lse[lane]) > 16.0f || (isfinite(logit) && (logit - s_lse[lane] > 0.25f)));
      uint32_t bad_mask = __ballot_sync(0xffffffffu, need_exact);
      while (bad_mask != 0u) {
        const int src = __ffs(static_cast<int>(bad_mask)) - 1;
        bad_mask &= (bad_mask - 1u);
        const IpaSoftmaxStats st = ipa_compute_exact_softmax_stats(
            smem + src * stride_ks,
            (HAS_PTS && qp3 > 0) ? (smem + off_qp + src * stride_kp) : nullptr,
            k_scalar, k_pts_g, pair_bias, mask,
            b, h, i0 + src, N, H, C_h, qp3, lane,
            s_sc, pt_factor, s_pr, has_bias, has_mask, bf16);
        if (lane == 0) {
          smem[off_rmax + w * 32 + src] = st.rmax;
          smem[off_invl + w * 32 + src] = st.invl;
        }
      }
      __syncwarp();

      float p_val = 0.0f;
      float dp = 0.0f;
      if (ok && isfinite(logit)) {
        if (need_exact) {
          const float invl = smem[off_invl + w * 32 + lane];
          p_val = (invl > 0.0f) ? (expf(logit - smem[off_rmax + w * 32 + lane]) * invl) : 0.0f;
        } else {
          p_val = expf(logit - s_lse[lane]);
        }
        if (d_out_scalar) {
          for (int c = 0; c < C_h; ++c) {
            dp = fmaf(smem[off_dos + lane * C_h + c], smem[off_vs + w * C_h + c], dp);
          }
        }
        if constexpr (HAS_PTS) {
          if (need_gg && vp3 > 0) {
            for (int d = 0; d < vp3; ++d) {
              dp = fmaf(smem[off_gg + lane * vp3 + d], smem[off_vg + w * vp3 + d], dp);
            }
          }
        }
      }
      smem[off_p + w * 32 + lane] = p_val;
      __syncwarp();

      // Cooperative coalesced vectorized dO_z · z dot product (eliminates 256 KB inter-lane stride).
      if constexpr (HAS_Z) {
        if (use_doz) {
          float my_dp_z = 0.0f;
          for (int k = 0; k < i_cnt; ++k) {
            if (!s_iok[k] || smem[off_p + w * 32 + k] == 0.0f) continue;
            const int ii_k = i0 + k;
            const int64_t z_row = ((static_cast<int64_t>(b) * N + ii_k) * N + j) * C_z;
            const int64_t doz_base = ((static_cast<int64_t>(b) * N + ii_k) * H + h) * C_z;
            float part = 0.0f;
            if (z_vec4 && c4_cnt == 32) {
              // Exact single float4 load per lane at C_z == 128 (zero loop overhead).
              const int off4 = lane << 2;
              const float4 dov = ipa_load_vec4(d_out_pair, doz_base + off4, bf16);
              const float4 zv = ipa_load_vec4(z, z_row + off4, bf16);
              part = fmaf(dov.x, zv.x, fmaf(dov.y, zv.y, fmaf(dov.z, zv.z, dov.w * zv.w)));
            } else if (z_vec4) {
              for (int c4 = lane; c4 < c4_cnt; c4 += 32) {
                const float4 dov = ipa_load_vec4(d_out_pair, doz_base + c4 * 4, bf16);
                const float4 zv = ipa_load_vec4(z, z_row + c4 * 4, bf16);
                part = fmaf(dov.x, zv.x, part);
                part = fmaf(dov.y, zv.y, part);
                part = fmaf(dov.z, zv.z, part);
                part = fmaf(dov.w, zv.w, part);
              }
            } else {
              for (int c = lane; c < C_z; c += 32) {
                part = fmaf(ipa_load_io(d_out_pair, doz_base + c, bf16),
                            ipa_load_io(z, z_row + c, bf16),
                            part);
              }
            }
            const float dp_z = ipa_warp_sum(part);
            if (lane == k) my_dp_z = dp_z;
          }
          dp += my_dp_z;
        }
      }

      const float da_val = (ok && p_val != 0.0f) ? (p_val * (dp - smem[off_d + lane])) : 0.0f;
      smem[off_da + w * 32 + lane] = da_val;
      __syncwarp();

      const int d0 = lane;
      const int d1 = lane + 32;
      {
        float dks0 = smem[off_acc + 0 * 128 + tid];
        float dks1 = smem[off_acc + 1 * 128 + tid];
        float dvs0 = smem[off_acc + 2 * 128 + tid];
        float dvs1 = smem[off_acc + 3 * 128 + tid];
        if (d_k_scalar || d_v_scalar) {
          for (int k = 0; k < i_cnt; ++k) {
            const float pk = smem[off_p + w * 32 + k];
            const float dak = smem[off_da + w * 32 + k];
            if (pk == 0.0f && dak == 0.0f) continue;
            if (d_k_scalar) {
              const float sc_dak = s_sc * dak;
              if (d0 < C_h) dks0 = fmaf(sc_dak, smem[k * stride_ks + d0], dks0);
              if (d1 < C_h) dks1 = fmaf(sc_dak, smem[k * stride_ks + d1], dks1);
            }
            if (d_v_scalar) {
              if (d0 < C_h) dvs0 = fmaf(pk, smem[off_dos + k * C_h + d0], dvs0);
              if (d1 < C_h) dvs1 = fmaf(pk, smem[off_dos + k * C_h + d1], dvs1);
            }
          }
          smem[off_acc + 0 * 128 + tid] = dks0;
          smem[off_acc + 1 * 128 + tid] = dks1;
          smem[off_acc + 2 * 128 + tid] = dvs0;
          smem[off_acc + 3 * 128 + tid] = dvs1;
        }
      }
      if constexpr (HAS_PTS) {
        if ((need_dkg && qp3 > 0) || (need_dvg && vp3 > 0)) {
          float dkg0 = smem[off_acc + 4 * 128 + tid];
          float dkg1 = smem[off_acc + 5 * 128 + tid];
          float dvg0 = smem[off_acc + 6 * 128 + tid];
          float dvg1 = smem[off_acc + 7 * 128 + tid];
          for (int k = 0; k < i_cnt; ++k) {
            const float pk = smem[off_p + w * 32 + k];
            const float dak = smem[off_da + w * 32 + k];
            if (pk == 0.0f && dak == 0.0f) continue;
            if (need_dkg && qp3 > 0) {
              const float coeff = pt_grad_coeff * dak;
              if (d0 < qp3) {
                dkg0 = fmaf(coeff, smem[off_kg + w * qp3 + d0] - smem[off_qp + k * stride_kp + d0], dkg0);
              }
              if (d1 < qp3) {
                dkg1 = fmaf(coeff, smem[off_kg + w * qp3 + d1] - smem[off_qp + k * stride_kp + d1], dkg1);
              }
            }
            if (need_dvg && vp3 > 0) {
              if (d0 < vp3) dvg0 = fmaf(pk, smem[off_gg + k * vp3 + d0], dvg0);
              if (d1 < vp3) dvg1 = fmaf(pk, smem[off_gg + k * vp3 + d1], dvg1);
            }
          }
          smem[off_acc + 4 * 128 + tid] = dkg0;
          smem[off_acc + 5 * 128 + tid] = dkg1;
          smem[off_acc + 6 * 128 + tid] = dvg0;
          smem[off_acc + 7 * 128 + tid] = dvg1;
        }
      }
    }
    __syncthreads();
  }

  if (j_valid) {
    const int d0 = lane;
    const int d1 = lane + 32;
    const int64_t kv_base = ((static_cast<int64_t>(b) * N + j) * H + h) * C_h;
    if (d0 < C_h) {
      if (d_k_scalar) ipa_store_io(d_k_scalar, kv_base + d0, j_ok ? smem[off_acc + 0 * 128 + tid] : 0.0f, bf16);
      if (d_v_scalar) ipa_store_io(d_v_scalar, kv_base + d0, j_ok ? smem[off_acc + 2 * 128 + tid] : 0.0f, bf16);
    }
    if (d1 < C_h) {
      if (d_k_scalar) ipa_store_io(d_k_scalar, kv_base + d1, j_ok ? smem[off_acc + 1 * 128 + tid] : 0.0f, bf16);
      if (d_v_scalar) ipa_store_io(d_v_scalar, kv_base + d1, j_ok ? smem[off_acc + 3 * 128 + tid] : 0.0f, bf16);
    }
    if constexpr (HAS_PTS) {
      if (need_dkg && d_k_pts_g && qp3 > 0) {
        const int64_t kp_base = ((static_cast<int64_t>(b) * H + h) * N + j) * qp3;
        if (d0 < qp3) d_k_pts_g[kp_base + d0] = j_ok ? smem[off_acc + 4 * 128 + tid] : 0.0f;
        if (d1 < qp3) d_k_pts_g[kp_base + d1] = j_ok ? smem[off_acc + 5 * 128 + tid] : 0.0f;
      }
      if (need_dvg && d_v_pts_g && vp3 > 0) {
        const int64_t vp_base = ((static_cast<int64_t>(b) * H + h) * N + j) * vp3;
        if (d0 < vp3) d_v_pts_g[vp_base + d0] = j_ok ? smem[off_acc + 6 * 128 + tid] : 0.0f;
        if (d1 < vp3) d_v_pts_g[vp_base + d1] = j_ok ? smem[off_acc + 7 * 128 + tid] : 0.0f;
      }
    }
  }
}

// ============================================================================
// 5b. Multi-Head Shared-z Coalesced Backward Key/Value Pass (deterministic,
//     ZERO atomics, ZERO register spills, ZERO 256 KB strided z gathers!):
//     H_BLK heads share ONE contiguous coalesced float4 load of
//     z[b, i0..i0+TI-1, j0..j0+1, :] in SMEM (4 KiB), cutting z HBM traffic
//     up to 12x AND turning 256 KB-strided column gathers into 1 KB contiguous
//     bursts on pair_N512 (restoring Wave 14.5+ speed with det=0.0 & LOCAL:0!).
// ============================================================================

template <int H_BLK, int Z_VEC_ITERS>
inline size_t ipa_bwd_kv_shared_z_smem_bytes(int C_z) noexcept {
  constexpr int TI = (Z_VEC_ITERS == 1) ? 4 : 2;
  constexpr int JB = 2;
  size_t floats = 0;
  floats += static_cast<size_t>(TI * JB) * static_cast<size_t>(C_z);  // s_z (16B aligned at 0)
  floats += static_cast<size_t>(H_BLK) * 32ULL;                       // s_q (cold exact branch)
  floats += static_cast<size_t>(H_BLK) * 32ULL;                       // s_qp (cold exact branch)
  const size_t bytes = floats * sizeof(float) + static_cast<size_t>(TI);
  return (bytes + 15ULL) & ~15ULL;
}

template <int H_BLK, int Z_VEC_ITERS>
__global__ void __launch_bounds__(H_BLK * 32, 1) ipa_bwd_kv_shared_z_kernel(
    const void* __restrict__ q_scalar,
    const void* __restrict__ k_scalar,
    const void* __restrict__ v_scalar,
    const float* __restrict__ q_pts_g,
    const float* __restrict__ k_pts_g,
    const float* __restrict__ v_pts_g,
    const float* __restrict__ head_weights,
    const void* __restrict__ pair_bias,
    const void* __restrict__ z,
    const float* __restrict__ mask,
    const void* __restrict__ d_out_scalar,
    const void* __restrict__ d_out_pair,
    const float* __restrict__ g_g,
    const float* __restrict__ lse,
    const float* __restrict__ d_i_buf,
    void* __restrict__ d_k_scalar,
    void* __restrict__ d_v_scalar,
    float* __restrict__ d_k_pts_g,
    float* __restrict__ d_v_pts_g,
    int N,
    int H,
    int C_h,
    int N_qp,
    int N_vp,
    int C_z,
    float s_sc,
    float s_pt,
    float s_pr,
    bool has_bias,
    bool has_mask,
    bool raw_hw,
    bool bf16,
    bool need_gg,
    bool need_dkg,
    bool need_dvg) {
  static_assert(H_BLK == 4 || H_BLK == 8 || H_BLK == 12, "H_BLK must be 4, 8, or 12");
  static_assert(Z_VEC_ITERS == 1 || Z_VEC_ITERS == 2, "Z_VEC_ITERS must be 1 or 2");
  constexpr int TI = (Z_VEC_ITERS == 1) ? 4 : 2;
  constexpr int JB = 2;
  constexpr int kThreads = H_BLK * 32;
  extern __shared__ float smem[];

  const int qp3 = N_qp * 3;
  const int vp3 = N_vp * 3;
  const int c4_cnt = C_z >> 2;
  // Derive s_q/s_qp/s_iok from smem offsets (eliminates 6 pinned pointer regs).
  const int off_q = TI * JB * C_z;

  const int h0 = static_cast<int>(blockIdx.x) * H_BLK;
  const int j0 = static_cast<int>(blockIdx.y) * JB;
  const int j1 = j0 + 1;
  const int b = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int h = h0 + w;
  const bool h_valid = (h < H);
  const bool j_v0 = (j0 < N);
  const bool j_v1 = (j1 < N);
  const bool j_ok0 = j_v0 && ipa_mask_ok(mask, b, j0, N, has_mask);
  const bool j_ok1 = j_v1 && ipa_mask_ok(mask, b, j1, N, has_mask);

  if (!j_ok0 && !j_ok1) {
    if (h_valid) {
      if (j_v0) {
        const int64_t kv0 = ((static_cast<int64_t>(b) * N + j0) * H + h) * C_h;
        if (lane < C_h) {
          if (d_k_scalar) ipa_store_io(d_k_scalar, kv0 + lane, 0.0f, bf16);
          if (d_v_scalar) ipa_store_io(d_v_scalar, kv0 + lane, 0.0f, bf16);
        }
        if (need_dkg && d_k_pts_g && lane < qp3) {
          d_k_pts_g[((static_cast<int64_t>(b) * H + h) * N + j0) * qp3 + lane] = 0.0f;
        }
        if (need_dvg && d_v_pts_g && lane < vp3) {
          d_v_pts_g[((static_cast<int64_t>(b) * H + h) * N + j0) * vp3 + lane] = 0.0f;
        }
      }
      if (j_v1) {
        const int64_t kv1 = ((static_cast<int64_t>(b) * N + j1) * H + h) * C_h;
        if (lane < C_h) {
          if (d_k_scalar) ipa_store_io(d_k_scalar, kv1 + lane, 0.0f, bf16);
          if (d_v_scalar) ipa_store_io(d_v_scalar, kv1 + lane, 0.0f, bf16);
        }
        if (need_dkg && d_k_pts_g && lane < qp3) {
          d_k_pts_g[((static_cast<int64_t>(b) * H + h) * N + j1) * qp3 + lane] = 0.0f;
        }
        if (need_dvg && d_v_pts_g && lane < vp3) {
          d_v_pts_g[((static_cast<int64_t>(b) * H + h) * N + j1) * vp3 + lane] = 0.0f;
        }
      }
    }
    return;
  }

  // Keep key/value vectors and deterministic accumulators strictly in scalar registers (0 B spills).
  float ks0 = 0.0f, ks1 = 0.0f, vs0 = 0.0f, vs1 = 0.0f;
  float kp0 = 0.0f, kp1 = 0.0f, vp0 = 0.0f, vp1 = 0.0f;
  float dks0 = 0.0f, dks1 = 0.0f, dvs0 = 0.0f, dvs1 = 0.0f;
  float dkg0 = 0.0f, dkg1 = 0.0f, dvg0 = 0.0f, dvg1 = 0.0f;

  if (h_valid) {
    if (j_ok0) {
      const int64_t kv0 = ((static_cast<int64_t>(b) * N + j0) * H + h) * C_h;
      if (lane < C_h) {
        ks0 = ipa_load_io(k_scalar, kv0 + lane, bf16);
        if (d_out_scalar) vs0 = ipa_load_io(v_scalar, kv0 + lane, bf16);
      }
      if (qp3 > 0 && lane < qp3) kp0 = k_pts_g[((static_cast<int64_t>(b) * H + h) * N + j0) * qp3 + lane];
      if (vp3 > 0 && lane < vp3) vp0 = v_pts_g[((static_cast<int64_t>(b) * H + h) * N + j0) * vp3 + lane];
    }
    if (j_ok1) {
      const int64_t kv1 = ((static_cast<int64_t>(b) * N + j1) * H + h) * C_h;
      if (lane < C_h) {
        ks1 = ipa_load_io(k_scalar, kv1 + lane, bf16);
        if (d_out_scalar) vs1 = ipa_load_io(v_scalar, kv1 + lane, bf16);
      }
      if (qp3 > 0 && lane < qp3) kp1 = k_pts_g[((static_cast<int64_t>(b) * H + h) * N + j1) * qp3 + lane];
      if (vp3 > 0 && lane < vp3) vp1 = v_pts_g[((static_cast<int64_t>(b) * H + h) * N + j1) * vp3 + lane];
    }
  }

  const float pt_factor = (h_valid && N_qp > 0)
                              ? (0.5f * s_pt *
                                 (raw_hw ? ipa_softplus_f32(head_weights[h]) : head_weights[h]))
                              : 0.0f;

  for (int i0 = 0; i0 < N; i0 += TI) {
    uint8_t* s_iok = reinterpret_cast<uint8_t*>(smem + off_q + 2 * kThreads);
    const int i_cnt = min(TI, N - i0);
    if (tid < TI) {
      s_iok[tid] = (tid < i_cnt && ipa_mask_ok(mask, b, i0 + tid, N, has_mask)) ? 1u : 0u;
    }
    __syncthreads();

    // Cooperative contiguous float4 load of z[b, i0..i0+i_cnt-1, j0..j1, 0..C_z-1].
    if (c4_cnt == 32) {
      const int total_f4 = i_cnt << 6;  // i_cnt * 2 * 32
      for (int idx = tid; idx < total_f4; idx += kThreads) {
        const int ri = idx >> 6;
        const int jb = (idx >> 5) & 1;
        const int c4 = idx & 31;
        const bool j_ok = (jb == 0) ? j_ok0 : j_ok1;
        if (s_iok[ri] != 0u && j_ok) {
          const int64_t z_off =
              ((static_cast<int64_t>(b) * N + (i0 + ri)) * (static_cast<int64_t>(N) * C_z)) +
              static_cast<int64_t>(j0 + jb) * C_z + (c4 << 2);
          reinterpret_cast<float4*>(smem)[idx] = ipa_load_vec4(z, z_off, bf16);
        }
      }
    } else {
      const int row_f4 = JB * c4_cnt;
      const int total_f4 = i_cnt * row_f4;
      for (int idx = tid; idx < total_f4; idx += kThreads) {
        const int ri = idx / row_f4;
        const int rem = idx - ri * row_f4;
        const int jb = (rem >= c4_cnt) ? 1 : 0;
        const int c4 = jb ? (rem - c4_cnt) : rem;
        const bool j_ok = (jb == 0) ? j_ok0 : j_ok1;
        if (s_iok[ri] != 0u && j_ok) {
          const int64_t z_off =
              ((static_cast<int64_t>(b) * N + (i0 + ri)) * (static_cast<int64_t>(N) * C_z)) +
              static_cast<int64_t>(j0 + jb) * C_z + (c4 << 2);
          reinterpret_cast<float4*>(smem)[(ri * JB + jb) * c4_cnt + c4] =
              ipa_load_vec4(z, z_off, bf16);
        }
      }
    }
    __syncthreads();

    if (h_valid) {
      for (int ri = 0; ri < i_cnt; ++ri) {
        if (s_iok[ri] == 0u) continue;
        const int ii = i0 + ri;
        const float lse_h = lse[(static_cast<int64_t>(b) * H + h) * N + ii];
        if (!isfinite(lse_h)) continue;
        const float d_i = d_i_buf[(static_cast<int64_t>(b) * H + h) * N + ii];

        const int64_t q_base = ((static_cast<int64_t>(b) * N + ii) * H + h) * C_h;
        const float qv = (lane < C_h) ? ipa_load_io(q_scalar, q_base + lane, bf16) : 0.0f;
        const float dos = (d_out_scalar && lane < C_h) ? ipa_load_io(d_out_scalar, q_base + lane, bf16) : 0.0f;
        float qp = 0.0f;
        if (qp3 > 0 && lane < qp3) qp = q_pts_g[((static_cast<int64_t>(b) * H + h) * N + ii) * qp3 + lane];
        float gg = 0.0f;
        if (need_gg && vp3 > 0 && lane < vp3) gg = g_g[((static_cast<int64_t>(b) * H + h) * N + ii) * vp3 + lane];

        float lg0 = -INFINITY;
        if (j_ok0) {
          float ds = ipa_warp_sum(qv * ks0);
          lg0 = s_sc * ds;
          if (qp3 > 0) {
            const float df = qp - kp0;
            lg0 = fmaf(-pt_factor, ipa_warp_sum(df * df), lg0);
          }
          if (has_bias) {
            const int64_t bo = ((static_cast<int64_t>(b) * N + ii) * N + j0) * H + h;
            lg0 = fmaf(s_pr, ipa_load_io(pair_bias, bo, bf16), lg0);
          }
        }
        float lg1 = -INFINITY;
        if (j_ok1) {
          float ds = ipa_warp_sum(qv * ks1);
          lg1 = s_sc * ds;
          if (qp3 > 0) {
            const float df = qp - kp1;
            lg1 = fmaf(-pt_factor, ipa_warp_sum(df * df), lg1);
          }
          if (has_bias) {
            const int64_t bo = ((static_cast<int64_t>(b) * N + ii) * N + j1) * H + h;
            lg1 = fmaf(s_pr, ipa_load_io(pair_bias, bo, bf16), lg1);
          }
        }

        const bool need_exact =
            (fabsf(lse_h) > 16.0f) ||
            (j_ok0 && isfinite(lg0) && (lg0 - lse_h > 0.25f)) ||
            (j_ok1 && isfinite(lg1) && (lg1 - lse_h > 0.25f));
        float rmax = -INFINITY;
        float invl = 0.0f;
        if (need_exact) {
          float* s_q = smem + off_q;
          float* s_qp = smem + off_q + kThreads;
          s_q[w * 32 + lane] = qv;
          s_qp[w * 32 + lane] = qp;
          __syncwarp();
          const IpaSoftmaxStats st = ipa_compute_exact_softmax_stats(
              s_q + w * 32, (qp3 > 0) ? (s_qp + w * 32) : nullptr,
              k_scalar, k_pts_g, pair_bias, mask,
              b, h, ii, N, H, C_h, qp3, lane,
              s_sc, pt_factor, s_pr, has_bias, has_mask, bf16);
          rmax = st.rmax;
          invl = st.invl;
          if (j_ok0) {
            lg0 = ipa_recompute_logit_gmem(
                s_q + w * 32, (qp3 > 0) ? (s_qp + w * 32) : nullptr,
                k_scalar, k_pts_g, pair_bias,
                b, h, ii, j0, N, H, C_h, qp3,
                s_sc, pt_factor, s_pr, has_bias, bf16);
          }
          if (j_ok1) {
            lg1 = ipa_recompute_logit_gmem(
                s_q + w * 32, (qp3 > 0) ? (s_qp + w * 32) : nullptr,
                k_scalar, k_pts_g, pair_bias,
                b, h, ii, j1, N, H, C_h, qp3,
                s_sc, pt_factor, s_pr, has_bias, bf16);
          }
        }

        const float p0 = (j_ok0 && isfinite(lg0))
                             ? (need_exact ? ((invl > 0.0f) ? (expf(lg0 - rmax) * invl) : 0.0f)
                                           : expf(lg0 - lse_h))
                             : 0.0f;
        const float p1 = (j_ok1 && isfinite(lg1))
                             ? (need_exact ? ((invl > 0.0f) ? (expf(lg1 - rmax) * invl) : 0.0f)
                                           : expf(lg1 - lse_h))
                             : 0.0f;
        // Defer doz load past logits + exact-recompute (frees 4-8 regs on sm_80!).
        if (p0 != 0.0f || p1 != 0.0f) {
          const int64_t doz_base = ((static_cast<int64_t>(b) * N + ii) * H + h) * C_z;
          const IpaDozLane<Z_VEC_ITERS> doz =
              ipa_load_doz_lane<Z_VEC_ITERS>(d_out_pair, doz_base, lane, C_z, bf16);
          if (p0 != 0.0f) {
            float dp_part = dos * vs0;
            if (need_gg && vp3 > 0) dp_part = fmaf(gg, vp0, dp_part);
            const float* s_z_row0 = smem + static_cast<size_t>(ri * JB + 0) * static_cast<size_t>(C_z);
            dp_part = ipa_accum_doz_lane<Z_VEC_ITERS>(dp_part, doz, s_z_row0, lane, C_z);
            const float da0 = p0 * (ipa_warp_sum(dp_part) - d_i);
            if (d_k_scalar && lane < C_h) dks0 = fmaf(s_sc * da0, qv, dks0);
            if (d_v_scalar && lane < C_h) dvs0 = fmaf(p0, dos, dvs0);
            if (need_dkg && qp3 > 0 && lane < qp3) dkg0 = fmaf((-2.0f * pt_factor) * da0, kp0 - qp, dkg0);
            if (need_dvg && vp3 > 0 && lane < vp3) dvg0 = fmaf(p0, gg, dvg0);
          }
          if (p1 != 0.0f) {
            float dp_part = dos * vs1;
            if (need_gg && vp3 > 0) dp_part = fmaf(gg, vp1, dp_part);
            const float* s_z_row1 = smem + static_cast<size_t>(ri * JB + 1) * static_cast<size_t>(C_z);
            dp_part = ipa_accum_doz_lane<Z_VEC_ITERS>(dp_part, doz, s_z_row1, lane, C_z);
            const float da1 = p1 * (ipa_warp_sum(dp_part) - d_i);
            if (d_k_scalar && lane < C_h) dks1 = fmaf(s_sc * da1, qv, dks1);
            if (d_v_scalar && lane < C_h) dvs1 = fmaf(p1, dos, dvs1);
            if (need_dkg && qp3 > 0 && lane < qp3) dkg1 = fmaf((-2.0f * pt_factor) * da1, kp1 - qp, dkg1);
            if (need_dvg && vp3 > 0 && lane < vp3) dvg1 = fmaf(p1, gg, dvg1);
          }
        }
      }
    }
    __syncthreads();
  }

  if (h_valid) {
    if (j_v0) {
      const int64_t kv0 = ((static_cast<int64_t>(b) * N + j0) * H + h) * C_h;
      if (lane < C_h) {
        if (d_k_scalar) ipa_store_io(d_k_scalar, kv0 + lane, j_ok0 ? dks0 : 0.0f, bf16);
        if (d_v_scalar) ipa_store_io(d_v_scalar, kv0 + lane, j_ok0 ? dvs0 : 0.0f, bf16);
      }
      if (need_dkg && d_k_pts_g && lane < qp3) {
        d_k_pts_g[((static_cast<int64_t>(b) * H + h) * N + j0) * qp3 + lane] = j_ok0 ? dkg0 : 0.0f;
      }
      if (need_dvg && d_v_pts_g && lane < vp3) {
        d_v_pts_g[((static_cast<int64_t>(b) * H + h) * N + j0) * vp3 + lane] = j_ok0 ? dvg0 : 0.0f;
      }
    }
    if (j_v1) {
      const int64_t kv1 = ((static_cast<int64_t>(b) * N + j1) * H + h) * C_h;
      if (lane < C_h) {
        if (d_k_scalar) ipa_store_io(d_k_scalar, kv1 + lane, j_ok1 ? dks1 : 0.0f, bf16);
        if (d_v_scalar) ipa_store_io(d_v_scalar, kv1 + lane, j_ok1 ? dvs1 : 0.0f, bf16);
      }
      if (need_dkg && d_k_pts_g && lane < qp3) {
        d_k_pts_g[((static_cast<int64_t>(b) * H + h) * N + j1) * qp3 + lane] = j_ok1 ? dkg1 : 0.0f;
      }
      if (need_dvg && d_v_pts_g && lane < vp3) {
        d_v_pts_g[((static_cast<int64_t>(b) * H + h) * N + j1) * vp3 + lane] = j_ok1 ? dvg1 : 0.0f;
      }
    }
  }
}

// ============================================================================
// 6. Deterministic Pair-Value Backward: d_z[b, i, j, c] = sum_h P_ijh * dO_z
//    Grid: (B, N, ceil(N / 16)), Block: 128. ZERO atomics, ~2 KiB SMEM.
// ============================================================================

__global__ void __launch_bounds__(128) ipa_bwd_dz_kernel(
    const void* __restrict__ q_scalar,
    const void* __restrict__ k_scalar,
    const float* __restrict__ q_pts_g,
    const float* __restrict__ k_pts_g,
    const float* __restrict__ head_weights,
    const void* __restrict__ pair_bias,
    const float* __restrict__ mask,
    const float* __restrict__ lse,
    const void* __restrict__ d_out_pair,      // nullable -> zero fill
    void* __restrict__ d_z,                   // [B, N, N, C_z]
    int N,
    int H,
    int C_h,
    int N_qp,
    int C_z,
    float s_sc,
    float s_pt,
    float s_pr,
    bool has_bias,
    bool has_mask,
    bool raw_hw,
    bool bf16) {
  extern __shared__ float smem[];
  float* s_p = smem;  // [H * 16]
  float* s_rmax = s_p + H * static_cast<int>(kIpaDzKeyTile);  // [H]
  float* s_invl = s_rmax + H;                                 // [H]
  float* s_lse = s_invl + H;                                           // [H]
  uint32_t* s_exact_trigger = reinterpret_cast<uint32_t*>(s_lse + H);  // [H]
  uint8_t* s_jok = reinterpret_cast<uint8_t*>(s_exact_trigger + H);    // [16]
  uint8_t* s_exact = s_jok + static_cast<int>(kIpaDzKeyTile);          // [H]

  const int b = static_cast<int>(blockIdx.x);
  const int i = static_cast<int>(blockIdx.y);
  const int j0 = static_cast<int>(blockIdx.z) * static_cast<int>(kIpaDzKeyTile);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j_cnt = min(static_cast<int>(kIpaDzKeyTile), N - j0);
  const bool i_ok = ipa_mask_ok(mask, b, i, N, has_mask);

  if (tid < static_cast<int>(kIpaDzKeyTile)) {
    s_jok[tid] = (tid < j_cnt && ipa_mask_ok(mask, b, j0 + tid, N, has_mask)) ? 1u : 0u;
  }
  for (int h = tid; h < H; h += 128) {
    const float lv = lse[(static_cast<int64_t>(b) * H + h) * N + i];
    s_lse[h] = lv;
    s_exact[h] = (isfinite(lv) && fabsf(lv) > 16.0f) ? 1u : 0u;
    s_exact_trigger[h] = 0u;
  }
  __syncthreads();

  if (!i_ok || !d_out_pair) {
    const int total = j_cnt * C_z;
    for (int idx = tid; idx < total; idx += 128) {
      const int jl = idx / C_z;
      const int c = idx - jl * C_z;
      const int64_t z_off = ((static_cast<int64_t>(b) * N + i) * N + (j0 + jl)) * C_z + c;
      ipa_store_io(d_z, z_off, 0.0f, bf16);
    }
    return;
  }

  const int qp3 = N_qp * 3;
  // Pass 1: Compute tile logits ONCE (skips 32x redundant O(N) GMEM scans on normal rows!).
  // Keeps s_exact[h] read-only in Pass 1 and records new triggers via 1-bit atomicOr to avoid races.
  bool trig_exact = false;
  const int hp_total = H * j_cnt;
  for (int idx = tid; idx < hp_total; idx += 128) {
    const int h = idx / j_cnt;
    const int jl = idx - h * j_cnt;
    const int j = j0 + jl;
    const float lse_h = s_lse[h];
    if (!s_jok[jl] || !isfinite(lse_h)) {
      s_p[h * static_cast<int>(kIpaDzKeyTile) + jl] = 0.0f;
      continue;
    }
    const int64_t qi_s = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
    const int64_t kj_s = ((static_cast<int64_t>(b) * N + j) * H + h) * C_h;
    float dot_s = 0.0f;
    for (int c = 0; c < C_h; ++c) {
      dot_s = fmaf(ipa_load_io(q_scalar, qi_s + c, bf16),
                   ipa_load_io(k_scalar, kj_s + c, bf16),
                   dot_s);
    }
    float logit = s_sc * dot_s;
    if (qp3 > 0) {
      const float gamma_h = raw_hw ? ipa_softplus_f32(head_weights[h]) : head_weights[h];
      const float pt_factor = 0.5f * s_pt * gamma_h;
      const int64_t qi_p = ((static_cast<int64_t>(b) * H + h) * N + i) * qp3;
      const int64_t kj_p = ((static_cast<int64_t>(b) * H + h) * N + j) * qp3;
      float dist2 = 0.0f;
      for (int d = 0; d < qp3; ++d) {
        const float diff = q_pts_g[qi_p + d] - k_pts_g[kj_p + d];
        dist2 = fmaf(diff, diff, dist2);
      }
      logit = fmaf(-pt_factor, dist2, logit);
    }
    if (has_bias) {
      const int64_t b_off = ((static_cast<int64_t>(b) * N + i) * N + j) * H + h;
      logit = fmaf(s_pr, ipa_load_io(pair_bias, b_off, bf16), logit);
    }
    if (!isfinite(logit)) {
      s_p[h * static_cast<int>(kIpaDzKeyTile) + jl] = 0.0f;
    } else if (s_exact[h] != 0u) {
      s_p[h * static_cast<int>(kIpaDzKeyTile) + jl] = logit;
    } else if (logit - lse_h > 0.25f) {
      atomicOr(&s_exact_trigger[h], 1u);
      trig_exact = true;
      s_p[h * static_cast<int>(kIpaDzKeyTile) + jl] = logit;
    } else {
      s_p[h * static_cast<int>(kIpaDzKeyTile) + jl] = expf(logit - lse_h);
    }
  }
  const bool any_exact = (__syncthreads_or(trig_exact ? 1 : 0) != 0);
  bool head_need_exact = false;
  if (any_exact) {
    for (int h = tid; h < H; h += 128) {
      if (s_exact_trigger[h] != 0u) s_exact[h] = 1u;
    }
    __syncthreads();
  } else {
    for (int h = tid; h < H; h += 128) {
      if (s_exact[h] != 0u) head_need_exact = true;
    }
  }
  const bool run_exact = any_exact || (__syncthreads_or(head_need_exact ? 1 : 0) != 0);

  // Cold path ONLY: exact 2-pass (row_max, inv_sum) for extreme-magnitude (-1e9) or overflow rows.
  if (run_exact) {
    for (int h = warp; h < H; h += 4) {
      if (s_exact[h] == 0u) continue;
      const float lse_h = s_lse[h];
      if (!isfinite(lse_h)) {
        if (lane == 0) {
          s_rmax[h] = -INFINITY;
          s_invl[h] = 0.0f;
        }
        continue;
      }
      const float gamma_h = (qp3 > 0) ? (raw_hw ? ipa_softplus_f32(head_weights[h]) : head_weights[h]) : 0.0f;
      const float pt_factor = 0.5f * s_pt * gamma_h;
      const int64_t qi_s = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
      const int64_t qi_p = ((static_cast<int64_t>(b) * H + h) * N + i) * qp3;
      float rmax = -INFINITY;
      for (int kk = lane; kk < N; kk += 32) {
        if (!ipa_mask_ok(mask, b, kk, N, has_mask)) continue;
        const int64_t kj_s = ((static_cast<int64_t>(b) * N + kk) * H + h) * C_h;
        float ds = 0.0f;
        for (int c = 0; c < C_h; ++c) {
          ds = fmaf(ipa_load_io(q_scalar, qi_s + c, bf16), ipa_load_io(k_scalar, kj_s + c, bf16), ds);
        }
        float lg = s_sc * ds;
        if (qp3 > 0) {
          const int64_t kj_p = ((static_cast<int64_t>(b) * H + h) * N + kk) * qp3;
          float d2 = 0.0f;
          for (int d = 0; d < qp3; ++d) {
            const float diff = q_pts_g[qi_p + d] - k_pts_g[kj_p + d];
            d2 = fmaf(diff, diff, d2);
          }
          lg = fmaf(-pt_factor, d2, lg);
        }
        if (has_bias) {
          const int64_t b_off = ((static_cast<int64_t>(b) * N + i) * N + kk) * H + h;
          lg = fmaf(s_pr, ipa_load_io(pair_bias, b_off, bf16), lg);
        }
        if (isfinite(lg)) rmax = fmaxf(rmax, lg);
      }
      rmax = ipa_warp_max(rmax);
      float lsum = 0.0f;
      if (isfinite(rmax)) {
        for (int kk = lane; kk < N; kk += 32) {
          if (!ipa_mask_ok(mask, b, kk, N, has_mask)) continue;
          const int64_t kj_s = ((static_cast<int64_t>(b) * N + kk) * H + h) * C_h;
          float ds = 0.0f;
          for (int c = 0; c < C_h; ++c) {
            ds = fmaf(ipa_load_io(q_scalar, qi_s + c, bf16), ipa_load_io(k_scalar, kj_s + c, bf16), ds);
          }
          float lg = s_sc * ds;
          if (qp3 > 0) {
            const int64_t kj_p = ((static_cast<int64_t>(b) * H + h) * N + kk) * qp3;
            float d2 = 0.0f;
            for (int d = 0; d < qp3; ++d) {
              const float diff = q_pts_g[qi_p + d] - k_pts_g[kj_p + d];
              d2 = fmaf(diff, diff, d2);
            }
            lg = fmaf(-pt_factor, d2, lg);
          }
          if (has_bias) {
            const int64_t b_off = ((static_cast<int64_t>(b) * N + i) * N + kk) * H + h;
            lg = fmaf(s_pr, ipa_load_io(pair_bias, b_off, bf16), lg);
          }
          if (isfinite(lg)) lsum += expf(lg - rmax);
        }
        lsum = ipa_warp_sum(lsum);
      }
      if (lane == 0) {
        s_rmax[h] = rmax;
        s_invl[h] = (isfinite(rmax) && lsum > 0.0f && isfinite(lsum)) ? (1.0f / lsum) : 0.0f;
      }
    }
    __syncthreads();

    for (int idx = tid; idx < hp_total; idx += 128) {
      const int h = idx / j_cnt;
      if (s_exact[h] == 0u) continue;
      const int jl = idx - h * j_cnt;
      const float lse_h = s_lse[h];
      const float invl = s_invl[h];
      if (!s_jok[jl] || !isfinite(lse_h) || invl <= 0.0f) {
        s_p[h * static_cast<int>(kIpaDzKeyTile) + jl] = 0.0f;
        continue;
      }
      const int j = j0 + jl;
      const int64_t qi_s = ((static_cast<int64_t>(b) * N + i) * H + h) * C_h;
      const int64_t kj_s = ((static_cast<int64_t>(b) * N + j) * H + h) * C_h;
      float dot_s = 0.0f;
      for (int c = 0; c < C_h; ++c) {
        dot_s = fmaf(ipa_load_io(q_scalar, qi_s + c, bf16),
                     ipa_load_io(k_scalar, kj_s + c, bf16),
                     dot_s);
      }
      float logit = s_sc * dot_s;
      if (qp3 > 0) {
        const float gamma_h = raw_hw ? ipa_softplus_f32(head_weights[h]) : head_weights[h];
        const float pt_factor = 0.5f * s_pt * gamma_h;
        const int64_t qi_p = ((static_cast<int64_t>(b) * H + h) * N + i) * qp3;
        const int64_t kj_p = ((static_cast<int64_t>(b) * H + h) * N + j) * qp3;
        float dist2 = 0.0f;
        for (int d = 0; d < qp3; ++d) {
          const float diff = q_pts_g[qi_p + d] - k_pts_g[kj_p + d];
          dist2 = fmaf(diff, diff, dist2);
        }
        logit = fmaf(-pt_factor, dist2, logit);
      }
      if (has_bias) {
        const int64_t b_off = ((static_cast<int64_t>(b) * N + i) * N + j) * H + h;
        logit = fmaf(s_pr, ipa_load_io(pair_bias, b_off, bf16), logit);
      }
      s_p[h * static_cast<int>(kIpaDzKeyTile) + jl] =
          isfinite(logit) ? (expf(logit - s_rmax[h]) * invl) : 0.0f;
    }
    __syncthreads();
  }

  const bool dz_vec4 = ((C_z & 3) == 0) &&
                       ipa_ptr_vec4_aligned(d_z, bf16) && ipa_ptr_vec4_aligned(d_out_pair, bf16);
  if (dz_vec4) {
    const int c4_cnt = C_z >> 2;
    const int total4 = j_cnt * c4_cnt;
    for (int idx = tid; idx < total4; idx += 128) {
      const int jl = idx / c4_cnt;
      const int c4 = idx - jl * c4_cnt;
      const int64_t z_off = ((static_cast<int64_t>(b) * N + i) * N + (j0 + jl)) * C_z + c4 * 4;
      if (!s_jok[jl]) {
        ipa_store_vec4(d_z, z_off, make_float4(0.0f, 0.0f, 0.0f, 0.0f), bf16);
        continue;
      }
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int h = 0; h < H; ++h) {
        const float p = s_p[h * static_cast<int>(kIpaDzKeyTile) + jl];
        if (p == 0.0f) continue;
        const int64_t doz_off = ((static_cast<int64_t>(b) * N + i) * H + h) * C_z + c4 * 4;
        const float4 dov = ipa_load_vec4(d_out_pair, doz_off, bf16);
        acc.x = fmaf(p, dov.x, acc.x);
        acc.y = fmaf(p, dov.y, acc.y);
        acc.z = fmaf(p, dov.z, acc.z);
        acc.w = fmaf(p, dov.w, acc.w);
      }
      ipa_store_vec4(d_z, z_off, acc, bf16);
    }
  } else {
    const int total = j_cnt * C_z;
    for (int idx = tid; idx < total; idx += 128) {
      const int jl = idx / C_z;
      const int c = idx - jl * C_z;
      const int64_t z_off = ((static_cast<int64_t>(b) * N + i) * N + (j0 + jl)) * C_z + c;
      if (!s_jok[jl]) {
        ipa_store_io(d_z, z_off, 0.0f, bf16);
        continue;
      }
      float acc = 0.0f;
      for (int h = 0; h < H; ++h) {
        const float p = s_p[h * static_cast<int>(kIpaDzKeyTile) + jl];
        if (p == 0.0f) continue;
        const int64_t doz_off = ((static_cast<int64_t>(b) * N + i) * H + h) * C_z + c;
        acc = fmaf(p, ipa_load_io(d_out_pair, doz_off, bf16), acc);
      }
      ipa_store_io(d_z, z_off, acc, bf16);
    }
  }
}

// ============================================================================
// 7. Deterministic Reduction for d_head_weights[H]
//    Grid: (H), Block: 128.
// ============================================================================

__global__ void __launch_bounds__(128) ipa_bwd_reduce_hw_kernel(
    const float* __restrict__ d_hw_part,      // [B, H, grid_i]
    const float* __restrict__ head_weights,   // [H]
    float* __restrict__ d_head_weights,       // [H]
    int B,
    int H,
    int N_qp,
    int grid_i,
    bool raw_hw) {
  __shared__ float s_red[4];
  const int h = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (N_qp == 0) {
    if (tid == 0) d_head_weights[h] = 0.0f;
    return;
  }
  const int total = B * grid_i;
  float sum = 0.0f;
  for (int idx = tid; idx < total; idx += 128) {
    const int b = idx / grid_i;
    const int bi = idx - b * grid_i;
    sum += d_hw_part[(static_cast<int64_t>(b) * H + h) * grid_i + bi];
  }
  const float wsum = ipa_warp_sum(sum);
  if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
  __syncthreads();
  if (tid == 0) {
    const float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    d_head_weights[h] = raw_hw ? (tot * ipa_sigmoid_f32(head_weights[h])) : tot;
  }
}

// ============================================================================
// 8. Pullback Global Point Grads + Output Transform -> d_q/k/v_pts, d_rot, d_trans
//    Grid: (B, N), Block: 128. Single write per (b, i), ZERO atomics.
// ============================================================================

__global__ void __launch_bounds__(128) ipa_bwd_points_to_local_kernel(
    const float* __restrict__ q_pts,
    const float* __restrict__ k_pts,
    const float* __restrict__ v_pts,
    const float* __restrict__ rot,
    const float* __restrict__ trans,
    const float* __restrict__ mask,
    const float* __restrict__ lse,
    const float* __restrict__ out_pts_local,
    const float* __restrict__ out_pts_norm,
    const float* __restrict__ d_out_pts_loc,
    const float* __restrict__ d_out_pts_norm,
    const float* __restrict__ o_g,
    const float* __restrict__ g_g,
    const float* __restrict__ d_q_g,
    const float* __restrict__ d_k_g,
    const float* __restrict__ d_v_g,
    float* __restrict__ d_q_pts,
    float* __restrict__ d_k_pts,
    float* __restrict__ d_v_pts,
    float* __restrict__ d_rot,
    float* __restrict__ d_trans,
    int N,
    int H,
    int N_qp,
    int N_vp,
    float eps,
    bool has_mask,
    bool need_gg,
    bool need_dqg,
    bool need_dkg,
    bool need_dvg) {
  __shared__ float s_red[4][12];
  const int b = static_cast<int>(blockIdx.x);
  const int i = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool ok = ipa_mask_ok(mask, b, i, N, has_mask);
  const int qp3 = N_qp * 3;
  const int vp3 = N_vp * 3;

  if (!ok) {
    const int total_q = H * N_qp;
    for (int idx = tid; idx < total_q; idx += 128) {
      const int h = idx / N_qp;
      const int p = idx - h * N_qp;
      const int64_t l_off = ((static_cast<int64_t>(b) * N + i) * H + h) * qp3 + p * 3;
      if (d_q_pts) {
        d_q_pts[l_off + 0] = 0.0f;
        d_q_pts[l_off + 1] = 0.0f;
        d_q_pts[l_off + 2] = 0.0f;
      }
      if (d_k_pts) {
        d_k_pts[l_off + 0] = 0.0f;
        d_k_pts[l_off + 1] = 0.0f;
        d_k_pts[l_off + 2] = 0.0f;
      }
    }
    const int total_v = H * N_vp;
    for (int idx = tid; idx < total_v; idx += 128) {
      const int h = idx / N_vp;
      const int p = idx - h * N_vp;
      const int64_t l_off = ((static_cast<int64_t>(b) * N + i) * H + h) * vp3 + p * 3;
      if (d_v_pts) {
        d_v_pts[l_off + 0] = 0.0f;
        d_v_pts[l_off + 1] = 0.0f;
        d_v_pts[l_off + 2] = 0.0f;
      }
    }
    if (d_rot && tid < 9) d_rot[(static_cast<int64_t>(b) * N + i) * 9 + tid] = 0.0f;
    if (d_trans && tid < 3) d_trans[(static_cast<int64_t>(b) * N + i) * 3 + tid] = 0.0f;
    return;
  }

  Mat3 R{};
  Vec3 T{};
  if (N_qp > 0 || N_vp > 0) {
    R = ipa_load_mat3(rot + (static_cast<int64_t>(b) * N + i) * 9);
    T = ipa_load_vec3(trans + (static_cast<int64_t>(b) * N + i) * 3);
  }

  float acc[12] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  // 1. Output inverse-transform pullback (uses exact O_g - T for arbitrary 3x3 rot).
  if (need_gg && N_vp > 0 && (d_rot || d_trans)) {
    const int total_v = H * N_vp;
    for (int idx = tid; idx < total_v; idx += 128) {
      const int h = idx / N_vp;
      const int p = idx - h * N_vp;
      if (!isfinite(lse[(static_cast<int64_t>(b) * H + h) * N + i])) continue;
      const int64_t l_off = ((static_cast<int64_t>(b) * N + i) * H + h) * vp3 + p * 3;
      const int64_t g_off = ((static_cast<int64_t>(b) * H + h) * N + i) * vp3 + p * 3;
      const Vec3 ol = ipa_load_vec3(out_pts_local + l_off);
      const Vec3 dol = d_out_pts_loc ? ipa_load_vec3(d_out_pts_loc + l_off) : Vec3{0.0f, 0.0f, 0.0f};
      float norm_scale = 0.0f;
      if (d_out_pts_norm) {
        const int64_t n_off = ((static_cast<int64_t>(b) * N + i) * H + h) * N_vp + p;
        const float on = out_pts_norm
                             ? out_pts_norm[n_off]
                             : sqrtf(fmaf(ol.x, ol.x, fmaf(ol.y, ol.y, fmaf(ol.z, ol.z, eps))));
        if (on > 0.0f) norm_scale = d_out_pts_norm[n_off] / on;
      }
      const Vec3 gl{
          fmaf(norm_scale, ol.x, dol.x),
          fmaf(norm_scale, ol.y, dol.y),
          fmaf(norm_scale, ol.z, dol.z)};
      const Vec3 ogp = ipa_load_vec3(o_g + g_off);
      const Vec3 ggp = ipa_load_vec3(g_g + g_off);
      const float u[3] = {ogp.x - T.x, ogp.y - T.y, ogp.z - T.z};
      acc[0] = fmaf(u[0], gl.x, acc[0]); acc[1] = fmaf(u[0], gl.y, acc[1]); acc[2] = fmaf(u[0], gl.z, acc[2]);
      acc[3] = fmaf(u[1], gl.x, acc[3]); acc[4] = fmaf(u[1], gl.y, acc[4]); acc[5] = fmaf(u[1], gl.z, acc[5]);
      acc[6] = fmaf(u[2], gl.x, acc[6]); acc[7] = fmaf(u[2], gl.y, acc[7]); acc[8] = fmaf(u[2], gl.z, acc[8]);
      acc[9] -= ggp.x;
      acc[10] -= ggp.y;
      acc[11] -= ggp.z;
    }
  }

  // 2. q_pts and k_pts pullback.
  if (N_qp > 0 && (need_dqg || need_dkg)) {
    const int total_q = H * N_qp;
    for (int idx = tid; idx < total_q; idx += 128) {
      const int h = idx / N_qp;
      const int p = idx - h * N_qp;
      const int64_t l_off = ((static_cast<int64_t>(b) * N + i) * H + h) * qp3 + p * 3;
      const int64_t g_off = ((static_cast<int64_t>(b) * H + h) * N + i) * qp3 + p * 3;
      if (need_dqg) {
        const Vec3 dg = ipa_load_vec3(d_q_g + g_off);
        const Vec3 lp = ipa_load_vec3(q_pts + l_off);
        if (d_q_pts) {
          const Vec3 dl = ipa_rot_apply_t(R, dg);
          d_q_pts[l_off + 0] = dl.x;
          d_q_pts[l_off + 1] = dl.y;
          d_q_pts[l_off + 2] = dl.z;
        }
        acc[0] = fmaf(dg.x, lp.x, acc[0]); acc[1] = fmaf(dg.x, lp.y, acc[1]); acc[2] = fmaf(dg.x, lp.z, acc[2]);
        acc[3] = fmaf(dg.y, lp.x, acc[3]); acc[4] = fmaf(dg.y, lp.y, acc[4]); acc[5] = fmaf(dg.y, lp.z, acc[5]);
        acc[6] = fmaf(dg.z, lp.x, acc[6]); acc[7] = fmaf(dg.z, lp.y, acc[7]); acc[8] = fmaf(dg.z, lp.z, acc[8]);
        acc[9] += dg.x;
        acc[10] += dg.y;
        acc[11] += dg.z;
      }
      if (need_dkg) {
        const Vec3 dg = ipa_load_vec3(d_k_g + g_off);
        const Vec3 lp = ipa_load_vec3(k_pts + l_off);
        if (d_k_pts) {
          const Vec3 dl = ipa_rot_apply_t(R, dg);
          d_k_pts[l_off + 0] = dl.x;
          d_k_pts[l_off + 1] = dl.y;
          d_k_pts[l_off + 2] = dl.z;
        }
        acc[0] = fmaf(dg.x, lp.x, acc[0]); acc[1] = fmaf(dg.x, lp.y, acc[1]); acc[2] = fmaf(dg.x, lp.z, acc[2]);
        acc[3] = fmaf(dg.y, lp.x, acc[3]); acc[4] = fmaf(dg.y, lp.y, acc[4]); acc[5] = fmaf(dg.y, lp.z, acc[5]);
        acc[6] = fmaf(dg.z, lp.x, acc[6]); acc[7] = fmaf(dg.z, lp.y, acc[7]); acc[8] = fmaf(dg.z, lp.z, acc[8]);
        acc[9] += dg.x;
        acc[10] += dg.y;
        acc[11] += dg.z;
      }
    }
  }

  // 3. v_pts pullback (explicit zero write when !need_dvg && d_v_pts != nullptr).
  if (N_vp > 0 && (need_dvg || d_v_pts)) {
    const int total_v = H * N_vp;
    for (int idx = tid; idx < total_v; idx += 128) {
      const int h = idx / N_vp;
      const int p = idx - h * N_vp;
      const int64_t l_off = ((static_cast<int64_t>(b) * N + i) * H + h) * vp3 + p * 3;
      if (!need_dvg) {
        if (d_v_pts) {
          d_v_pts[l_off + 0] = 0.0f;
          d_v_pts[l_off + 1] = 0.0f;
          d_v_pts[l_off + 2] = 0.0f;
        }
        continue;
      }
      const int64_t g_off = ((static_cast<int64_t>(b) * H + h) * N + i) * vp3 + p * 3;
      const Vec3 dg = ipa_load_vec3(d_v_g + g_off);
      const Vec3 lp = ipa_load_vec3(v_pts + l_off);
      if (d_v_pts) {
        const Vec3 dl = ipa_rot_apply_t(R, dg);
        d_v_pts[l_off + 0] = dl.x;
        d_v_pts[l_off + 1] = dl.y;
        d_v_pts[l_off + 2] = dl.z;
      }
      acc[0] = fmaf(dg.x, lp.x, acc[0]); acc[1] = fmaf(dg.x, lp.y, acc[1]); acc[2] = fmaf(dg.x, lp.z, acc[2]);
      acc[3] = fmaf(dg.y, lp.x, acc[3]); acc[4] = fmaf(dg.y, lp.y, acc[4]); acc[5] = fmaf(dg.y, lp.z, acc[5]);
      acc[6] = fmaf(dg.z, lp.x, acc[6]); acc[7] = fmaf(dg.z, lp.y, acc[7]); acc[8] = fmaf(dg.z, lp.z, acc[8]);
      acc[9] += dg.x;
      acc[10] += dg.y;
      acc[11] += dg.z;
    }
  }

  if (d_rot || d_trans) {
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      const float s = ipa_warp_sum(acc[k]);
      if (lane == 0) s_red[warp][k] = s;
    }
    __syncthreads();
    if (d_rot && tid < 9) {
      d_rot[(static_cast<int64_t>(b) * N + i) * 9 + tid] =
          (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
    }
    if (d_trans && tid >= 9 && tid < 12) {
      d_trans[(static_cast<int64_t>(b) * N + i) * 3 + (tid - 9)] =
          (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
    }
  }
}

}  // namespace

int32_t ipa_fwd_cuda(
    const AfmIpaFwdArgsV1* args,
    const IpaWorkspaceLayout& layout,
    const IpaResolvedScales& scales,
    void* stream) noexcept {
  const AfmIpaConfigV1& cfg = args->cfg;
  const int B = static_cast<int>(cfg.B);
  const int N = static_cast<int>(cfg.N);
  const int H = static_cast<int>(cfg.H);
  const int C_h = static_cast<int>(cfg.C_h);
  const int N_qp = static_cast<int>(cfg.N_qp);
  const int N_vp = static_cast<int>(cfg.N_vp);
  const int C_z = static_cast<int>(cfg.C_z);
  const bool has_bias = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_VAL) != 0u && C_z > 0;
  const bool has_mask = (cfg.flags & AFM_IPA_FLAG_HAS_MASK) != 0u;
  const bool raw_hw = (cfg.flags & AFM_IPA_FLAG_RAW_HEAD_W) != 0u;
  const bool bf16 = (cfg.flags & AFM_IPA_FLAG_BF16_IO) != 0u;

  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  float* q_g = (N_qp > 0) ? ws_f32(args->ws, layout.q_pts_g_off) : nullptr;
  float* k_g = (N_qp > 0) ? ws_f32(args->ws, layout.k_pts_g_off) : nullptr;
  float* v_g = (N_vp > 0) ? ws_f32(args->ws, layout.v_pts_g_off) : nullptr;

  if (N_qp > 0 || N_vp > 0) {
    dim3 g_prep(static_cast<unsigned int>(B), static_cast<unsigned int>(N));
    ipa_prep_points_kernel<false><<<g_prep, 128, 0, cu_stream>>>(
        args->q_pts, args->k_pts, args->v_pts, args->rot, args->trans, args->mask,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        q_g, k_g, v_g, nullptr,
        N, H, N_qp, N_vp, cfg.eps, has_mask, false);
    if (cudaGetLastError() != cudaSuccess) return AFM_IPA_ERR_CUDA;
  }

  // Wave 15.3 fast multi-head shared-z vectorized path for C_z % 4 == 0, H >= 2.
  if (has_z && (C_z & 3) == 0 && C_z <= 256 && H >= 2 && ipa_ptr_vec4_aligned(args->z, bf16)) {
    dim3 g_sz(
        static_cast<unsigned int>((H + 3) >> 2),
        static_cast<unsigned int>(N),
        static_cast<unsigned int>(B));
    const bool out_pair_vec4 = ipa_ptr_vec4_aligned(args->out_pair, bf16);
    if (C_z <= 128) {
      const size_t smem = ipa_fwd_shared_z_smem_bytes<1>(N_vp, C_z);
      ipa_fwd_shared_z_kernel<1><<<g_sz, 128, smem, cu_stream>>>(
          args->q_scalar, args->k_scalar, args->v_scalar,
          q_g, k_g, v_g, args->rot, args->trans, args->head_weights,
          args->pair_bias, args->z, args->mask,
          args->out_scalar, args->out_pts_local, args->out_pts_norm, args->out_pair, args->lse,
          N, H, C_h, N_qp, N_vp, C_z,
          scales.scalar, scales.point, scales.pair, cfg.eps,
          has_bias, has_mask, raw_hw, bf16, out_pair_vec4);
    } else {
      const size_t smem = ipa_fwd_shared_z_smem_bytes<2>(N_vp, C_z);
      ipa_fwd_shared_z_kernel<2><<<g_sz, 128, smem, cu_stream>>>(
          args->q_scalar, args->k_scalar, args->v_scalar,
          q_g, k_g, v_g, args->rot, args->trans, args->head_weights,
          args->pair_bias, args->z, args->mask,
          args->out_scalar, args->out_pts_local, args->out_pts_norm, args->out_pair, args->lse,
          N, H, C_h, N_qp, N_vp, C_z,
          scales.scalar, scales.point, scales.pair, cfg.eps,
          has_bias, has_mask, raw_hw, bf16, out_pair_vec4);
    }
    return (cudaGetLastError() == cudaSuccess) ? AFM_IPA_OK : AFM_IPA_ERR_CUDA;
  }

  dim3 g_fwd(static_cast<unsigned int>(H), layout.grid_i, static_cast<unsigned int>(B));
  const size_t smem = ipa_fwd_smem_bytes(C_h, N_qp, N_vp);
  const int z_chunks = has_z ? ((C_z + 31) >> 5) : 0;
  if (z_chunks == 0) {
    ipa_fwd_kernel<0><<<g_fwd, 128, smem, cu_stream>>>(
        args->q_scalar, args->k_scalar, args->v_scalar,
        q_g, k_g, v_g, args->rot, args->trans, args->head_weights,
        args->pair_bias, args->z, args->mask,
        args->out_scalar, args->out_pts_local, args->out_pts_norm, args->out_pair, args->lse,
        N, H, C_h, N_qp, N_vp, C_z,
        scales.scalar, scales.point, scales.pair, cfg.eps,
        has_bias, has_mask, raw_hw, bf16);
  } else if (z_chunks == 1) {
    ipa_fwd_kernel<1><<<g_fwd, 128, smem, cu_stream>>>(
        args->q_scalar, args->k_scalar, args->v_scalar,
        q_g, k_g, v_g, args->rot, args->trans, args->head_weights,
        args->pair_bias, args->z, args->mask,
        args->out_scalar, args->out_pts_local, args->out_pts_norm, args->out_pair, args->lse,
        N, H, C_h, N_qp, N_vp, C_z,
        scales.scalar, scales.point, scales.pair, cfg.eps,
        has_bias, has_mask, raw_hw, bf16);
  } else if (z_chunks == 2) {
    ipa_fwd_kernel<2><<<g_fwd, 128, smem, cu_stream>>>(
        args->q_scalar, args->k_scalar, args->v_scalar,
        q_g, k_g, v_g, args->rot, args->trans, args->head_weights,
        args->pair_bias, args->z, args->mask,
        args->out_scalar, args->out_pts_local, args->out_pts_norm, args->out_pair, args->lse,
        N, H, C_h, N_qp, N_vp, C_z,
        scales.scalar, scales.point, scales.pair, cfg.eps,
        has_bias, has_mask, raw_hw, bf16);
  } else if (z_chunks <= 4) {
    ipa_fwd_kernel<4><<<g_fwd, 128, smem, cu_stream>>>(
        args->q_scalar, args->k_scalar, args->v_scalar,
        q_g, k_g, v_g, args->rot, args->trans, args->head_weights,
        args->pair_bias, args->z, args->mask,
        args->out_scalar, args->out_pts_local, args->out_pts_norm, args->out_pair, args->lse,
        N, H, C_h, N_qp, N_vp, C_z,
        scales.scalar, scales.point, scales.pair, cfg.eps,
        has_bias, has_mask, raw_hw, bf16);
  } else {
    ipa_fwd_kernel<8><<<g_fwd, 128, smem, cu_stream>>>(
        args->q_scalar, args->k_scalar, args->v_scalar,
        q_g, k_g, v_g, args->rot, args->trans, args->head_weights,
        args->pair_bias, args->z, args->mask,
        args->out_scalar, args->out_pts_local, args->out_pts_norm, args->out_pair, args->lse,
        N, H, C_h, N_qp, N_vp, C_z,
        scales.scalar, scales.point, scales.pair, cfg.eps,
        has_bias, has_mask, raw_hw, bf16);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_IPA_OK : AFM_IPA_ERR_CUDA;
}

int32_t ipa_bwd_cuda(
    const AfmIpaBwdArgsV1* args,
    const IpaWorkspaceLayout& layout,
    const IpaResolvedScales& scales,
    void* stream) noexcept {
  const AfmIpaConfigV1& cfg = args->cfg;
  const int B = static_cast<int>(cfg.B);
  const int N = static_cast<int>(cfg.N);
  const int H = static_cast<int>(cfg.H);
  const int C_h = static_cast<int>(cfg.C_h);
  const int N_qp = static_cast<int>(cfg.N_qp);
  const int N_vp = static_cast<int>(cfg.N_vp);
  const int C_z = static_cast<int>(cfg.C_z);
  const bool has_bias = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_VAL) != 0u && C_z > 0;
  const bool has_mask = (cfg.flags & AFM_IPA_FLAG_HAS_MASK) != 0u;
  const bool raw_hw = (cfg.flags & AFM_IPA_FLAG_RAW_HEAD_W) != 0u;
  const bool bf16 = (cfg.flags & AFM_IPA_FLAG_BF16_IO) != 0u;

  const bool need_gg = (N_vp > 0) && (args->d_out_pts_local != nullptr ||
                                      args->d_out_pts_norm != nullptr);
  const bool need_dqg = (N_qp > 0) && (args->d_q_pts != nullptr || args->d_rot != nullptr ||
                                       args->d_trans != nullptr);
  const bool need_dkg = (N_qp > 0) && (args->d_k_pts != nullptr || args->d_rot != nullptr ||
                                       args->d_trans != nullptr);
  const bool need_dvg = need_gg && (args->d_v_pts != nullptr || args->d_rot != nullptr ||
                                    args->d_trans != nullptr);

  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  float* q_g = (N_qp > 0) ? ws_f32(args->ws, layout.bwd_q_pts_g_off) : nullptr;
  float* k_g = (N_qp > 0) ? ws_f32(args->ws, layout.bwd_k_pts_g_off) : nullptr;
  float* v_g = (N_vp > 0) ? ws_f32(args->ws, layout.bwd_v_pts_g_off) : nullptr;
  float* g_g = (N_vp > 0) ? ws_f32(args->ws, layout.bwd_g_g_off) : nullptr;
  float* o_g = (N_vp > 0) ? ws_f32(args->ws, layout.bwd_o_g_off) : nullptr;
  float* d_i_buf = ws_f32(args->ws, layout.bwd_d_i_off);
  float* d_q_g = (N_qp > 0) ? ws_f32(args->ws, layout.bwd_d_q_g_off) : nullptr;
  float* d_k_g = (N_qp > 0) ? ws_f32(args->ws, layout.bwd_d_k_g_off) : nullptr;
  float* d_v_g = (N_vp > 0) ? ws_f32(args->ws, layout.bwd_d_v_g_off) : nullptr;
  float* d_hw_part = (N_qp > 0 && args->d_head_weights)
                         ? ws_f32(args->ws, layout.bwd_d_hw_part_off)
                         : nullptr;

  // Stage 1: Global point transform + g_g = R_i @ g_l.
  if (N_qp > 0 || N_vp > 0) {
    dim3 g_prep(static_cast<unsigned int>(B), static_cast<unsigned int>(N));
    ipa_prep_points_kernel<true><<<g_prep, 128, 0, cu_stream>>>(
        args->q_pts, args->k_pts, args->v_pts, args->rot, args->trans, args->mask,
        args->lse, args->out_pts_local, args->out_pts_norm,
        args->d_out_pts_local, args->d_out_pts_norm,
        q_g, k_g, v_g, g_g,
        N, H, N_qp, N_vp, cfg.eps, has_mask, need_gg);
    if (cudaGetLastError() != cudaSuccess) return AFM_IPA_ERR_CUDA;
  }

  dim3 g_row(static_cast<unsigned int>(H), layout.grid_i, static_cast<unsigned int>(B));

  // Stage 2: Exact O_g (for arbitrary 3x3 rot) and D_{b,h,i}.
  {
    const size_t smem = ipa_bwd_og_d_smem_bytes(C_h, N_qp, N_vp);
    ipa_bwd_og_d_kernel<<<g_row, 128, smem, cu_stream>>>(
        args->q_scalar, args->k_scalar, q_g, k_g, v_g, args->head_weights,
        args->pair_bias, args->mask, args->out_scalar, args->out_pair,
        args->d_out_scalar, args->d_out_pair, g_g, args->lse, o_g, d_i_buf,
        N, H, C_h, N_qp, N_vp, C_z,
        scales.scalar, scales.point, scales.pair,
        has_bias, has_z, has_mask, raw_hw, bf16, need_gg);
    if (cudaGetLastError() != cudaSuccess) return AFM_IPA_ERR_CUDA;
  }

  // Stage 3: Deterministic query pass (d_q_scalar, d_q_pts_g, d_pair_bias, d_hw_part).
  if (args->d_q_scalar || need_dqg || (has_bias && args->d_pair_bias) || d_hw_part) {
    const bool use_doz = has_z && (C_z > 0) && (args->d_out_pair != nullptr);
    const bool q_shared_z =
        use_doz && (C_z & 3) == 0 && C_z <= 256 && C_h <= 32 &&
        (N_qp * 3) <= 32 && (N_vp * 3) <= 32 && H >= 2 &&
        ipa_ptr_vec4_aligned(args->z, bf16) &&
        ipa_ptr_vec4_aligned(args->d_out_pair, bf16);
    if (q_shared_z) {
#define LAUNCH_IPA_BWD_Q_SZ(HBLK, ZVI)                                                          \
  do {                                                                                          \
    dim3 g_qsz(static_cast<unsigned int>((H + (HBLK) - 1) / (HBLK)), layout.grid_i,             \
               static_cast<unsigned int>(B));                                                   \
    const size_t smem = ipa_bwd_q_shared_z_smem_bytes<(HBLK), (ZVI)>(C_z);                      \
    ipa_bwd_q_shared_z_kernel<(HBLK), (ZVI)><<<g_qsz, (HBLK) * 32, smem, cu_stream>>>(          \
        args->q_scalar, args->k_scalar, args->v_scalar, q_g, k_g, v_g,                          \
        args->head_weights, args->pair_bias, args->z, args->mask,                               \
        args->d_out_scalar, args->d_out_pair, g_g, args->lse, d_i_buf,                          \
        args->d_q_scalar, need_dqg ? d_q_g : nullptr,                                           \
        has_bias ? args->d_pair_bias : nullptr, d_hw_part,                                      \
        N, H, C_h, N_qp, N_vp, C_z, static_cast<int>(layout.grid_i),                            \
        scales.scalar, scales.point, scales.pair,                                               \
        has_bias, has_mask, raw_hw, bf16, need_gg, need_dqg);                                   \
  } while (0)
      if (C_z <= 128) {
        if (H >= 9 && H <= 12) { LAUNCH_IPA_BWD_Q_SZ(12, 1); }
        else if (H >= 5) { LAUNCH_IPA_BWD_Q_SZ(8, 1); }
        else { LAUNCH_IPA_BWD_Q_SZ(4, 1); }
      } else {
        if (H >= 9 && H <= 12) { LAUNCH_IPA_BWD_Q_SZ(12, 2); }
        else if (H >= 5) { LAUNCH_IPA_BWD_Q_SZ(8, 2); }
        else { LAUNCH_IPA_BWD_Q_SZ(4, 2); }
      }
#undef LAUNCH_IPA_BWD_Q_SZ
    } else {
      const bool q_has_pts = (N_qp > 0) || (N_vp > 0);
      const size_t smem = ipa_bwd_q_smem_bytes(C_h, N_qp, N_vp, C_z, use_doz);
      if (use_doz && q_has_pts) {
        ipa_bwd_q_kernel<true, true><<<g_row, 128, smem, cu_stream>>>(
            args->q_scalar, args->k_scalar, args->v_scalar, q_g, k_g, v_g,
            args->head_weights, args->pair_bias, args->z, args->mask,
            args->d_out_scalar, args->d_out_pair, g_g, args->lse, d_i_buf,
            args->d_q_scalar, need_dqg ? d_q_g : nullptr,
            has_bias ? args->d_pair_bias : nullptr, d_hw_part,
            N, H, C_h, N_qp, N_vp, C_z, static_cast<int>(layout.grid_i),
            scales.scalar, scales.point, scales.pair,
            has_bias, has_z, has_mask, raw_hw, bf16, need_gg, need_dqg);
      } else if (use_doz && !q_has_pts) {
        ipa_bwd_q_kernel<true, false><<<g_row, 128, smem, cu_stream>>>(
            args->q_scalar, args->k_scalar, args->v_scalar, q_g, k_g, v_g,
            args->head_weights, args->pair_bias, args->z, args->mask,
            args->d_out_scalar, args->d_out_pair, g_g, args->lse, d_i_buf,
            args->d_q_scalar, nullptr,
            has_bias ? args->d_pair_bias : nullptr, nullptr,
            N, H, C_h, N_qp, N_vp, C_z, static_cast<int>(layout.grid_i),
            scales.scalar, scales.point, scales.pair,
            has_bias, has_z, has_mask, raw_hw, bf16, false, false);
      } else if (!use_doz && q_has_pts) {
        ipa_bwd_q_kernel<false, true><<<g_row, 128, smem, cu_stream>>>(
            args->q_scalar, args->k_scalar, args->v_scalar, q_g, k_g, v_g,
            args->head_weights, args->pair_bias, args->z, args->mask,
            args->d_out_scalar, args->d_out_pair, g_g, args->lse, d_i_buf,
            args->d_q_scalar, need_dqg ? d_q_g : nullptr,
            has_bias ? args->d_pair_bias : nullptr, d_hw_part,
            N, H, C_h, N_qp, N_vp, C_z, static_cast<int>(layout.grid_i),
            scales.scalar, scales.point, scales.pair,
            has_bias, has_z, has_mask, raw_hw, bf16, need_gg, need_dqg);
      } else {
        ipa_bwd_q_kernel<false, false><<<g_row, 128, smem, cu_stream>>>(
            args->q_scalar, args->k_scalar, args->v_scalar, q_g, k_g, v_g,
            args->head_weights, args->pair_bias, args->z, args->mask,
            args->d_out_scalar, args->d_out_pair, g_g, args->lse, d_i_buf,
            args->d_q_scalar, nullptr,
            has_bias ? args->d_pair_bias : nullptr, nullptr,
            N, H, C_h, N_qp, N_vp, C_z, static_cast<int>(layout.grid_i),
            scales.scalar, scales.point, scales.pair,
            has_bias, has_z, has_mask, raw_hw, bf16, false, false);
      }
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_IPA_ERR_CUDA;
  }

  // Stage 4: Deterministic key/value pass (d_k_scalar, d_v_scalar, d_k_pts_g, d_v_pts_g).
  if (args->d_k_scalar || args->d_v_scalar || need_dkg || need_dvg) {
    const bool kv_has_z = has_z && (C_z > 0) && (args->d_out_pair != nullptr);
    const bool kv_has_pts = (N_qp > 0) || (N_vp > 0);
    const bool kv_shared_z =
        kv_has_z && (C_z & 3) == 0 && C_z <= 256 && C_h <= 32 &&
        (N_qp * 3) <= 32 && (N_vp * 3) <= 32 && H >= 2 &&
        ipa_ptr_vec4_aligned(args->z, bf16) &&
        ipa_ptr_vec4_aligned(args->d_out_pair, bf16);
    if (kv_shared_z) {
#define LAUNCH_IPA_BWD_KV_SZ(HBLK, ZVI)                                                         \
  do {                                                                                          \
    dim3 g_kvsz(static_cast<unsigned int>((H + (HBLK) - 1) / (HBLK)),                           \
                static_cast<unsigned int>((N + 1) >> 1),                                        \
                static_cast<unsigned int>(B));                                                  \
    const size_t smem = ipa_bwd_kv_shared_z_smem_bytes<(HBLK), (ZVI)>(C_z);                     \
    ipa_bwd_kv_shared_z_kernel<(HBLK), (ZVI)><<<g_kvsz, (HBLK) * 32, smem, cu_stream>>>(        \
        args->q_scalar, args->k_scalar, args->v_scalar, q_g, k_g, v_g,                          \
        args->head_weights, args->pair_bias, args->z, args->mask,                               \
        args->d_out_scalar, args->d_out_pair, g_g, args->lse, d_i_buf,                          \
        args->d_k_scalar, args->d_v_scalar,                                                     \
        need_dkg ? d_k_g : nullptr, need_dvg ? d_v_g : nullptr,                                 \
        N, H, C_h, N_qp, N_vp, C_z,                                                             \
        scales.scalar, scales.point, scales.pair,                                               \
        has_bias, has_mask, raw_hw, bf16, need_gg, need_dkg, need_dvg);                         \
  } while (0)
      if (C_z <= 128) {
        if (H >= 9 && H <= 12) { LAUNCH_IPA_BWD_KV_SZ(12, 1); }
        else if (H >= 5) { LAUNCH_IPA_BWD_KV_SZ(8, 1); }
        else { LAUNCH_IPA_BWD_KV_SZ(4, 1); }
      } else {
        if (H >= 9 && H <= 12) { LAUNCH_IPA_BWD_KV_SZ(12, 2); }
        else if (H >= 5) { LAUNCH_IPA_BWD_KV_SZ(8, 2); }
        else { LAUNCH_IPA_BWD_KV_SZ(4, 2); }
      }
#undef LAUNCH_IPA_BWD_KV_SZ
    } else {
      const size_t smem = ipa_bwd_kv_smem_bytes(C_h, N_qp, N_vp, kv_has_pts);
      if (kv_has_z && kv_has_pts) {
        ipa_bwd_kv_kernel<true, true><<<g_row, 128, smem, cu_stream>>>(
            args->q_scalar, args->k_scalar, args->v_scalar, q_g, k_g, v_g,
            args->head_weights, args->pair_bias, args->z, args->mask,
            args->d_out_scalar, args->d_out_pair, g_g, args->lse, d_i_buf,
            args->d_k_scalar, args->d_v_scalar,
            need_dkg ? d_k_g : nullptr, need_dvg ? d_v_g : nullptr,
            N, H, C_h, N_qp, N_vp, C_z,
            scales.scalar, scales.point, scales.pair,
            has_bias, has_z, has_mask, raw_hw, bf16, need_gg, need_dkg, need_dvg);
      } else if (kv_has_z && !kv_has_pts) {
        ipa_bwd_kv_kernel<true, false><<<g_row, 128, smem, cu_stream>>>(
            args->q_scalar, args->k_scalar, args->v_scalar, q_g, k_g, v_g,
            args->head_weights, args->pair_bias, args->z, args->mask,
            args->d_out_scalar, args->d_out_pair, g_g, args->lse, d_i_buf,
            args->d_k_scalar, args->d_v_scalar,
            nullptr, nullptr,
            N, H, C_h, N_qp, N_vp, C_z,
            scales.scalar, scales.point, scales.pair,
            has_bias, has_z, has_mask, raw_hw, bf16, false, false, false);
      } else if (!kv_has_z && kv_has_pts) {
        ipa_bwd_kv_kernel<false, true><<<g_row, 128, smem, cu_stream>>>(
            args->q_scalar, args->k_scalar, args->v_scalar, q_g, k_g, v_g,
            args->head_weights, args->pair_bias, args->z, args->mask,
            args->d_out_scalar, args->d_out_pair, g_g, args->lse, d_i_buf,
            args->d_k_scalar, args->d_v_scalar,
            need_dkg ? d_k_g : nullptr, need_dvg ? d_v_g : nullptr,
            N, H, C_h, N_qp, N_vp, C_z,
            scales.scalar, scales.point, scales.pair,
            has_bias, has_z, has_mask, raw_hw, bf16, need_gg, need_dkg, need_dvg);
      } else {
        ipa_bwd_kv_kernel<false, false><<<g_row, 128, smem, cu_stream>>>(
            args->q_scalar, args->k_scalar, args->v_scalar, q_g, k_g, v_g,
            args->head_weights, args->pair_bias, args->z, args->mask,
            args->d_out_scalar, args->d_out_pair, g_g, args->lse, d_i_buf,
            args->d_k_scalar, args->d_v_scalar,
            nullptr, nullptr,
            N, H, C_h, N_qp, N_vp, C_z,
            scales.scalar, scales.point, scales.pair,
            has_bias, has_z, has_mask, raw_hw, bf16, false, false, false);
      }
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_IPA_ERR_CUDA;
  }

  // Stage 5: Deterministic pair-value backward (d_z).
  if (has_z && args->d_z) {
    const uint32_t dz_tiles = (static_cast<uint32_t>(N) + kIpaDzKeyTile - 1u) / kIpaDzKeyTile;
    dim3 g_dz(static_cast<unsigned int>(B), static_cast<unsigned int>(N), dz_tiles);
    const size_t smem =
        (static_cast<size_t>(H) * (static_cast<size_t>(kIpaDzKeyTile) + 3ULL) * sizeof(float) +
         static_cast<size_t>(H) * sizeof(uint32_t) +
         static_cast<size_t>(kIpaDzKeyTile) + static_cast<size_t>(H) + 15ULL) &
        ~15ULL;
    ipa_bwd_dz_kernel<<<g_dz, 128, smem, cu_stream>>>(
        args->q_scalar, args->k_scalar, q_g, k_g, args->head_weights,
        args->pair_bias, args->mask, args->lse, args->d_out_pair, args->d_z,
        N, H, C_h, N_qp, C_z,
        scales.scalar, scales.point, scales.pair,
        has_bias, has_mask, raw_hw, bf16);
    if (cudaGetLastError() != cudaSuccess) return AFM_IPA_ERR_CUDA;
  }

  // Stage 6: Deterministic head-weight gradient reduction.
  if (args->d_head_weights) {
    ipa_bwd_reduce_hw_kernel<<<static_cast<unsigned int>(H), 128, 0, cu_stream>>>(
        d_hw_part, args->head_weights, args->d_head_weights,
        B, H, N_qp, static_cast<int>(layout.grid_i), raw_hw);
    if (cudaGetLastError() != cudaSuccess) return AFM_IPA_ERR_CUDA;
  }

  // Stage 7: Pullback global point gradients to local points, d_rot, and d_trans.
  if (args->d_q_pts || args->d_k_pts || args->d_v_pts || args->d_rot || args->d_trans) {
    dim3 g_pt(static_cast<unsigned int>(B), static_cast<unsigned int>(N));
    ipa_bwd_points_to_local_kernel<<<g_pt, 128, 0, cu_stream>>>(
        args->q_pts, args->k_pts, args->v_pts, args->rot, args->trans, args->mask,
        args->lse, args->out_pts_local, args->out_pts_norm,
        args->d_out_pts_local, args->d_out_pts_norm,
        o_g, g_g, d_q_g, d_k_g, d_v_g,
        args->d_q_pts, args->d_k_pts, args->d_v_pts, args->d_rot, args->d_trans,
        N, H, N_qp, N_vp, cfg.eps, has_mask, need_gg, need_dqg, need_dkg, need_dvg);
    if (cudaGetLastError() != cudaSuccess) return AFM_IPA_ERR_CUDA;
  }

  return AFM_IPA_OK;
}

}  // namespace ariax_formers::ipa
