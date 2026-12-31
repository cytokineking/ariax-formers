// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Multi-arch (sm_80/86/89/90a/120a) CUDA kernels + pure-C++20 host reference
// (when AFM_ECO_HAS_CUDA == 0) for Wave 16-E ecosystem unlock primitives:
//   1. 3D Axial RoPE fwd/bwd (D=36, D=36->48 pad, D=48; split-half & interleaved)
//   2. RFD4-Proteina asymmetric RMS-AdaLN + full-width C=768 QK-RMSNorm +
//      swapped SwiGLU silu(b)*a + dual-layer shared pair-bias read
//   3. Chai-1 parallel pair residual merge (z_in + TriMul + TriAttn)
//   4. ESM3 Block-0 GeometricAttention (online FP32 softmax, zero O(L^2) expansion)
//
// Architectural invariants:
//   - Zero cudaMalloc / cudaFree / cudaDeviceSynchronize / cudaMemcpy.
//   - Zero PyTorch / JAX headers.
//   - Zero wgmma / tcgen05 instructions (pure portable CUDA C++ in kernels/common/).
//   - <= 4 KiB static SMEM per block; targeting 0 B register spills.

#if !defined(AFM_ECO_HAS_CUDA)
#if defined(__CUDACC__)
#define AFM_ECO_HAS_CUDA 1
#else
#define AFM_ECO_HAS_CUDA 0
#endif
#endif

#include "ecosystem_ext.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if AFM_ECO_HAS_CUDA
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

static_assert(std::is_standard_layout_v<AfmEcoRope3dArgsV1>);
static_assert(std::is_standard_layout_v<AfmEcoRfd4RmsAdaLnArgsV1>);
static_assert(std::is_standard_layout_v<AfmEcoChai1PairMergeArgsV1>);
static_assert(std::is_standard_layout_v<AfmEcoEsm3GeomAttnArgsV1>);

namespace ariax_formers::eco {
namespace {

inline bool eco_valid_rope_dims(uint32_t D_in, uint32_t D_out) noexcept {
  if (D_in == 36u) return (D_out == 36u || D_out == 48u);
  if (D_in == 48u) return (D_out == 48u);
  return false;
}

inline bool eco_has_finite_pos_eps(float eps) noexcept {
  return std::isfinite(eps) && eps >= 0.0f;
}

inline float eco_resolve_eps(float eps) noexcept {
  return (eps > 0.0f) ? eps : 1e-5f;
}

inline float eco_resolve_rope_base(float base) noexcept {
  return (base > 0.0f) ? base : 10000.0f;
}

inline bool eco_valid_rope_common(const AfmEcoRope3dArgsV1& a) noexcept {
  return a.struct_bytes == sizeof(AfmEcoRope3dArgsV1) &&
         (a.flags & ~AFM_ECO_ROPE_VALID_MASK) == 0u &&
         a.B >= 1u && a.N >= 1u && a.H >= 1u &&
         eco_valid_rope_dims(a.D_in, a.D_out) &&
         std::isfinite(a.rope_base) &&
         a.coords != nullptr;
}

inline bool eco_valid_rfd4_common(const AfmEcoRfd4RmsAdaLnArgsV1& a) noexcept {
  if (a.struct_bytes != sizeof(AfmEcoRfd4RmsAdaLnArgsV1) || a._pad0 != 0u) return false;
  if ((a.flags & ~AFM_ECO_RFD4_VALID_MASK) != 0u) return false;
  if (a.B < 1u || a.L < 1u || !eco_has_finite_pos_eps(a.eps)) return false;
  const bool do_adaln = (a.a != nullptr || a.scale_raw != nullptr || a.out_a != nullptr);
  if (do_adaln && (a.C < 1u || !a.a || !a.scale_raw || !a.out_a)) return false;
  const bool do_q = (a.q_in != nullptr || a.q_out != nullptr);
  const bool do_k = (a.k_in != nullptr || a.k_out != nullptr);
  if ((do_q && (!a.q_in || !a.q_out || a.C < 1u)) ||
      (do_k && (!a.k_in || !a.k_out || a.C < 1u))) {
    return false;
  }
  if ((do_q || do_k) && (a.flags & AFM_ECO_RFD4_QK_PER_HEAD) != 0u) {
    if (a.H < 1u || (a.C % a.H) != 0u) return false;
  }
  const bool do_ff = (a.swiglu_ab != nullptr || a.swiglu_out != nullptr);
  if (do_ff && (a.C_ff < 1u || !a.swiglu_ab || !a.swiglu_out)) return false;
  const bool do_z = (a.z != nullptr || a.w_pair_2h != nullptr || a.bias_0 != nullptr || a.bias_1 != nullptr);
  if (do_z && (a.C_z < 1u || a.H < 1u || !a.z || !a.w_pair_2h || !a.bias_0 || !a.bias_1)) {
    return false;
  }
  if (!do_adaln && !do_q && !do_k && !do_ff && !do_z) return false;
  return true;
}

inline bool eco_valid_chai1(const AfmEcoChai1PairMergeArgsV1& a) noexcept {
  if (a.struct_bytes != sizeof(AfmEcoChai1PairMergeArgsV1) || a._pad0 != 0u) return false;
  if ((a.flags & ~AFM_ECO_CHAI1_VALID_MASK) != 0u) return false;
  if (a.B < 1u || a.L < 1u || a.C_z < 1u) return false;
  if (!a.z_in || !a.tri_mul_out || !a.tri_attn_out || !a.z_out) return false;
  const bool has_mask = (a.flags & AFM_ECO_CHAI1_HAS_MASK) != 0u;
  if (has_mask ? !a.pair_mask : (a.pair_mask != nullptr)) return false;
  return true;
}

inline bool eco_valid_esm3(const AfmEcoEsm3GeomAttnArgsV1& a) noexcept {
  if (a.struct_bytes != sizeof(AfmEcoEsm3GeomAttnArgsV1)) return false;
  if ((a.flags & ~AFM_ECO_ESM3_VALID_MASK) != 0u) return false;
  const bool m1 = (a.flags & AFM_ECO_ESM3_HAS_MASK_1D) != 0u;
  const bool m2 = (a.flags & AFM_ECO_ESM3_HAS_MASK_2D) != 0u;
  if (m1 && m2) return false;
  if (a.B < 1u || a.L < 1u || a.H < 1u || a.H > AFM_ECO_MAX_ESM3_H ||
      a.D < 1u || a.D > AFM_ECO_MAX_ESM3_D) {
    return false;
  }
  if (a.num_dist_pts > AFM_ECO_MAX_ESM3_PTS ||
      a.num_dir_vecs > AFM_ECO_MAX_ESM3_DIRS ||
      a.num_v_pts > AFM_ECO_MAX_ESM3_PTS) {
    return false;
  }
  if (!std::isfinite(a.scale_scalar) || !std::isfinite(a.scale_dist) || !std::isfinite(a.scale_dir)) {
    return false;
  }
  if (!a.q || !a.k || !a.v || !a.rot || !a.trans || !a.out_s) return false;
  if (a.num_dist_pts > 0u && (!a.q_dist_pts || !a.k_dist_pts)) return false;
  if (a.num_dir_vecs > 0u && (!a.q_dir_vecs || !a.k_dir_vecs)) return false;
  if (a.num_v_pts > 0u && (!a.v_pts || !a.out_v_pts)) return false;
  if ((m1 || m2) ? !a.mask : (a.mask != nullptr)) return false;
  return true;
}

#if !AFM_ECO_HAS_CUDA
// ============================================================================
// Pure-C++20 host reference implementations (strict FP32 math + exact RNE BF16)
// ============================================================================

inline float host_bf16_to_f32(uint16_t bits) noexcept {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t host_f32_to_bf16(float f) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x00007FFFu + lsb) >> 16);
}

inline float host_load(const void* base, uint64_t idx, bool bf16) noexcept {
  return bf16 ? host_bf16_to_f32(static_cast<const uint16_t*>(base)[idx])
              : static_cast<const float*>(base)[idx];
}

inline void host_store(void* base, uint64_t idx, float v, bool bf16) noexcept {
  if (bf16) {
    static_cast<uint16_t*>(base)[idx] = host_f32_to_bf16(v);
  } else {
    static_cast<float*>(base)[idx] = v;
  }
}

inline float host_sigmoid(float x) noexcept {
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

inline float host_silu(float x) noexcept {
  return x * host_sigmoid(x);
}

inline float host_softplus(float x) noexcept {
  return std::fmax(x, 0.0f) + std::log1p(std::exp(-std::fabs(x)));
}

inline float host_rope_inv_freq(
    const float* inv_freq, uint32_t p, uint32_t axis_dim, float rope_base) noexcept {
  if (inv_freq) return inv_freq[p];
  const float exponent = static_cast<float>(2u * p) / static_cast<float>(axis_dim);
  return 1.0f / std::pow(rope_base, exponent);
}

int32_t eco_rope3d_fwd_cpu(const AfmEcoRope3dArgsV1& a) noexcept {
  const bool bf16 = (a.flags & AFM_ECO_FLAG_BF16_IO) != 0u;
  const bool interleaved = (a.flags & AFM_ECO_ROPE_INTERLEAVED) != 0u;
  const uint32_t pairs = a.D_in / 6u;
  const uint32_t axis_dim = 2u * pairs;
  const float rope_base = eco_resolve_rope_base(a.rope_base);
  const uint64_t BN = static_cast<uint64_t>(a.B) * a.N;

  for (uint64_t tok = 0; tok < BN; ++tok) {
    const float c0 = a.coords[tok * 3ULL + 0ULL];
    const float c1 = a.coords[tok * 3ULL + 1ULL];
    const float c2 = a.coords[tok * 3ULL + 2ULL];
    const float cs[3] = {c0, c1, c2};
    for (uint32_t h = 0; h < a.H; ++h) {
      const uint64_t in_base = (tok * a.H + h) * a.D_in;
      const uint64_t out_base = (tok * a.H + h) * a.D_out;
      for (uint32_t ax = 0; ax < 3u; ++ax) {
        const uint32_t abase = ax * axis_dim;
        for (uint32_t p = 0; p < pairs; ++p) {
          const uint32_t i0 = interleaved ? (abase + 2u * p) : (abase + p);
          const uint32_t i1 = interleaved ? (abase + 2u * p + 1u) : (abase + pairs + p);
          const float freq = host_rope_inv_freq(a.inv_freq, p, axis_dim, rope_base);
          const float theta = cs[ax] * freq;
          const float co = std::cos(theta);
          const float si = std::sin(theta);
          const float x0 = host_load(a.x, in_base + i0, bf16);
          const float x1 = host_load(a.x, in_base + i1, bf16);
          host_store(a.out, out_base + i0, x0 * co - x1 * si, bf16);
          host_store(a.out, out_base + i1, x0 * si + x1 * co, bf16);
        }
      }
      for (uint32_t d = a.D_in; d < a.D_out; ++d) {
        host_store(a.out, out_base + d, 0.0f, bf16);
      }
    }
  }
  return AFM_ECO_OK;
}

int32_t eco_rope3d_bwd_cpu(const AfmEcoRope3dArgsV1& a) noexcept {
  if (!a.d_x && !a.d_coords) return AFM_ECO_OK;
  if (a.d_coords && !a.x) return AFM_ECO_ERR_INVALID_ARG;
  const bool bf16 = (a.flags & AFM_ECO_FLAG_BF16_IO) != 0u;
  const bool interleaved = (a.flags & AFM_ECO_ROPE_INTERLEAVED) != 0u;
  const uint32_t pairs = a.D_in / 6u;
  const uint32_t axis_dim = 2u * pairs;
  const float rope_base = eco_resolve_rope_base(a.rope_base);
  const uint64_t BN = static_cast<uint64_t>(a.B) * a.N;

  for (uint64_t tok = 0; tok < BN; ++tok) {
    const float cs[3] = {
        a.coords[tok * 3ULL + 0ULL],
        a.coords[tok * 3ULL + 1ULL],
        a.coords[tok * 3ULL + 2ULL],
    };
    float dc[3] = {0.0f, 0.0f, 0.0f};
    for (uint32_t h = 0; h < a.H; ++h) {
      const uint64_t in_base = (tok * a.H + h) * a.D_in;
      const uint64_t out_base = (tok * a.H + h) * a.D_out;
      for (uint32_t ax = 0; ax < 3u; ++ax) {
        const uint32_t abase = ax * axis_dim;
        for (uint32_t p = 0; p < pairs; ++p) {
          const uint32_t i0 = interleaved ? (abase + 2u * p) : (abase + p);
          const uint32_t i1 = interleaved ? (abase + 2u * p + 1u) : (abase + pairs + p);
          const float freq = host_rope_inv_freq(a.inv_freq, p, axis_dim, rope_base);
          const float theta = cs[ax] * freq;
          const float co = std::cos(theta);
          const float si = std::sin(theta);
          const float dy0 = host_load(a.out, out_base + i0, bf16);
          const float dy1 = host_load(a.out, out_base + i1, bf16);
          if (a.d_x) {
            host_store(a.d_x, in_base + i0, dy0 * co + dy1 * si, bf16);
            host_store(a.d_x, in_base + i1, -dy0 * si + dy1 * co, bf16);
          }
          if (a.d_coords) {
            const float x0 = host_load(a.x, in_base + i0, bf16);
            const float x1 = host_load(a.x, in_base + i1, bf16);
            const float y0 = x0 * co - x1 * si;
            const float y1 = x0 * si + x1 * co;
            dc[ax] += (-dy0 * y1 + dy1 * y0) * freq;
          }
        }
      }
    }
    if (a.d_coords) {
      a.d_coords[tok * 3ULL + 0ULL] = dc[0];
      a.d_coords[tok * 3ULL + 1ULL] = dc[1];
      a.d_coords[tok * 3ULL + 2ULL] = dc[2];
    }
  }
  return AFM_ECO_OK;
}

inline void host_rmsnorm_row(
    const void* src,
    uint64_t off,
    const float* gamma,
    uint32_t width,
    float eps,
    bool bf16,
    void* dst,
    const void* scale_raw,
    const void* shift) noexcept {
  float sum_sq = 0.0f;
  for (uint32_t c = 0; c < width; ++c) {
    const float v = host_load(src, off + c, bf16);
    sum_sq += v * v;
  }
  const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(width) + eps);
  for (uint32_t c = 0; c < width; ++c) {
    float y = host_load(src, off + c, bf16) * inv_rms;
    if (gamma) y *= gamma[c];
    if (scale_raw) y *= host_sigmoid(host_load(scale_raw, off + c, bf16));
    if (shift) y += host_load(shift, off + c, bf16);
    host_store(dst, off + c, y, bf16);
  }
}

int32_t eco_rfd4_rms_adaln_fwd_cpu(const AfmEcoRfd4RmsAdaLnArgsV1& a) noexcept {
  const bool bf16 = (a.flags & AFM_ECO_FLAG_BF16_IO) != 0u;
  const bool per_head = (a.flags & AFM_ECO_RFD4_QK_PER_HEAD) != 0u;
  const float eps = eco_resolve_eps(a.eps);
  const uint64_t M = static_cast<uint64_t>(a.B) * a.L;

  if (a.a) {
    for (uint64_t m = 0; m < M; ++m) {
      host_rmsnorm_row(
          a.a, m * a.C, a.gamma_a, a.C, eps, bf16, a.out_a, a.scale_raw, a.shift);
    }
  }
  if (a.q_in || a.k_in) {
    const uint32_t norm_w = per_head ? (a.C / a.H) : a.C;
    const uint32_t groups = per_head ? a.H : 1u;
    for (uint64_t m = 0; m < M; ++m) {
      for (uint32_t g = 0; g < groups; ++g) {
        const uint64_t off = m * a.C + static_cast<uint64_t>(g) * norm_w;
        if (a.q_in) host_rmsnorm_row(a.q_in, off, a.gamma_q, norm_w, eps, bf16, a.q_out, nullptr, nullptr);
        if (a.k_in) host_rmsnorm_row(a.k_in, off, a.gamma_k, norm_w, eps, bf16, a.k_out, nullptr, nullptr);
      }
    }
  }
  if (a.swiglu_ab) {
    for (uint64_t m = 0; m < M; ++m) {
      const uint64_t ab_off = m * 2ULL * a.C_ff;
      const uint64_t o_off = m * a.C_ff;
      for (uint32_t c = 0; c < a.C_ff; ++c) {
        const float va = host_load(a.swiglu_ab, ab_off + c, bf16);
        const float vb = host_load(a.swiglu_ab, ab_off + a.C_ff + c, bf16);
        host_store(a.swiglu_out, o_off + c, host_silu(vb) * va, bf16);
      }
    }
  }
  if (a.z) {
    const uint64_t P = static_cast<uint64_t>(a.B) * a.L * a.L;
    for (uint64_t p = 0; p < P; ++p) {
      const uint64_t z_off = p * a.C_z;
      float inv_rms = 1.0f;
      if (a.gamma_z) {
        float sum_sq = 0.0f;
        for (uint32_t c = 0; c < a.C_z; ++c) {
          const float zv = host_load(a.z, z_off + c, bf16);
          sum_sq += zv * zv;
        }
        inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(a.C_z) + eps);
      }
      const uint64_t b_off = p * a.H;
      for (uint32_t h = 0; h < a.H; ++h) {
        const uint64_t w0_off = static_cast<uint64_t>(h) * a.C_z;
        const uint64_t w1_off = static_cast<uint64_t>(a.H + h) * a.C_z;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t c = 0; c < a.C_z; ++c) {
          float zv = host_load(a.z, z_off + c, bf16) * inv_rms;
          if (a.gamma_z) zv *= a.gamma_z[c];
          acc0 += zv * host_load(a.w_pair_2h, w0_off + c, bf16);
          acc1 += zv * host_load(a.w_pair_2h, w1_off + c, bf16);
        }
        host_store(a.bias_0, b_off + h, acc0, bf16);
        host_store(a.bias_1, b_off + h, acc1, bf16);
      }
    }
  }
  return AFM_ECO_OK;
}

int32_t eco_chai1_pair_merge_cpu(const AfmEcoChai1PairMergeArgsV1& a) noexcept {
  const bool bf16 = (a.flags & AFM_ECO_FLAG_BF16_IO) != 0u;
  const bool has_mask = (a.flags & AFM_ECO_CHAI1_HAS_MASK) != 0u;
  const bool scalar_gate = (a.flags & AFM_ECO_CHAI1_GATE_SCALAR) != 0u;
  const uint64_t P = static_cast<uint64_t>(a.B) * a.L * a.L;
  for (uint64_t p = 0; p < P; ++p) {
    const float m = has_mask ? a.pair_mask[p] : 1.0f;
    const uint64_t row = p * a.C_z;
    for (uint32_t c = 0; c < a.C_z; ++c) {
      const float zi = host_load(a.z_in, row + c, bf16);
      const float tm = host_load(a.tri_mul_out, row + c, bf16);
      const float ta = host_load(a.tri_attn_out, row + c, bf16);
      const float gm = a.gate_mul ? a.gate_mul[scalar_gate ? 0u : c] : 1.0f;
      const float ga = a.gate_attn ? a.gate_attn[scalar_gate ? 0u : c] : 1.0f;
      host_store(a.z_out, row + c, zi + m * (gm * tm + ga * ta), bf16);
    }
  }
  return AFM_ECO_OK;
}

inline void host_rot_apply(const float* r, const float* v, float out[3]) noexcept {
  out[0] = r[0] * v[0] + r[1] * v[1] + r[2] * v[2];
  out[1] = r[3] * v[0] + r[4] * v[1] + r[5] * v[2];
  out[2] = r[6] * v[0] + r[7] * v[1] + r[8] * v[2];
}

inline void host_rot_apply_t(const float* r, const float* v, float out[3]) noexcept {
  out[0] = r[0] * v[0] + r[3] * v[1] + r[6] * v[2];
  out[1] = r[1] * v[0] + r[4] * v[1] + r[7] * v[2];
  out[2] = r[2] * v[0] + r[5] * v[1] + r[8] * v[2];
}

int32_t eco_esm3_geom_attn_fwd_cpu(const AfmEcoEsm3GeomAttnArgsV1& a) noexcept {
  const bool bf16 = (a.flags & AFM_ECO_FLAG_BF16_IO) != 0u;
  const bool m1 = (a.flags & AFM_ECO_ESM3_HAS_MASK_1D) != 0u;
  const bool m2 = (a.flags & AFM_ECO_ESM3_HAS_MASK_2D) != 0u;
  const bool raw_w = (a.flags & AFM_ECO_ESM3_RAW_WEIGHTS) != 0u;
  const bool orig_dist = (a.flags & AFM_ECO_ESM3_ORIGIN_DIST) != 0u;
  const float scale_s = (a.scale_scalar > 0.0f) ? a.scale_scalar
                                                : (1.0f / std::sqrt(static_cast<float>(a.D)));
  const float scale_dist = (a.scale_dist > 0.0f) ? a.scale_dist : 1.0f;
  const float scale_dir = (a.scale_dir > 0.0f) ? a.scale_dir : 1.0f;
  const uint64_t HD = static_cast<uint64_t>(a.H) * a.D;
  const float neg_inf = -std::numeric_limits<float>::infinity();

  float acc_s[AFM_ECO_MAX_ESM3_D];
  float acc_vp[AFM_ECO_MAX_ESM3_PTS][3];
  float q_g[AFM_ECO_MAX_ESM3_PTS][3];
  float q_dg[AFM_ECO_MAX_ESM3_DIRS][3];

  for (uint32_t b = 0; b < a.B; ++b) {
    const uint64_t bl_off = static_cast<uint64_t>(b) * a.L;
    for (uint32_t i = 0; i < a.L; ++i) {
      const uint64_t ri = bl_off + i;
      const float* rot_i = a.rot + ri * 9ULL;
      const float* tr_i = a.trans + ri * 3ULL;
      const bool row_ok = !m1 || (std::isfinite(a.mask[ri]) && a.mask[ri] > 0.0f);

      for (uint32_t h = 0; h < a.H; ++h) {
        const float wd_raw = a.dist_w ? a.dist_w[h] : 1.0f;
        const float wdir_raw = a.dir_w ? a.dir_w[h] : 1.0f;
        const float wd = raw_w ? host_softplus(wd_raw) : wd_raw;
        const float wdir = raw_w ? host_softplus(wdir_raw) : wdir_raw;

        const uint64_t q_off = ri * HD + static_cast<uint64_t>(h) * a.D;
        const uint64_t qh_pt = (ri * a.H + h) * a.num_dist_pts * 3ULL;
        const uint64_t qh_dir = (ri * a.H + h) * a.num_dir_vecs * 3ULL;
        const uint64_t oh_vp = (ri * a.H + h) * a.num_v_pts * 3ULL;

        for (uint32_t d = 0; d < a.D; ++d) acc_s[d] = 0.0f;
        for (uint32_t p = 0; p < a.num_v_pts; ++p) {
          acc_vp[p][0] = acc_vp[p][1] = acc_vp[p][2] = 0.0f;
        }
        for (uint32_t p = 0; p < a.num_dist_pts; ++p) {
          float tmp[3];
          host_rot_apply(rot_i, a.q_dist_pts + qh_pt + p * 3ULL, tmp);
          q_g[p][0] = tmp[0] + tr_i[0];
          q_g[p][1] = tmp[1] + tr_i[1];
          q_g[p][2] = tmp[2] + tr_i[2];
        }
        for (uint32_t dv = 0; dv < a.num_dir_vecs; ++dv) {
          host_rot_apply(rot_i, a.q_dir_vecs + qh_dir + dv * 3ULL, q_dg[dv]);
        }

        float m_max = neg_inf;
        float l_sum = 0.0f;
        if (row_ok) {
          for (uint32_t j = 0; j < a.L; ++j) {
            const uint64_t rj = bl_off + j;
            if (m1 && (!std::isfinite(a.mask[rj]) || a.mask[rj] <= 0.0f)) continue;
            if (m2) {
              const float mv = a.mask[(bl_off + i) * a.L + j];
              if (!std::isfinite(mv) || mv <= 0.0f) continue;
            }
            const float* rot_j = a.rot + rj * 9ULL;
            const float* tr_j = a.trans + rj * 3ULL;
            const uint64_t kv_off = rj * HD + static_cast<uint64_t>(h) * a.D;

            float dot_qk = 0.0f;
            for (uint32_t d = 0; d < a.D; ++d) {
              dot_qk += host_load(a.q, q_off + d, bf16) * host_load(a.k, kv_off + d, bf16);
            }
            float logit = scale_s * dot_qk;

            if (a.num_dist_pts > 0u) {
              const uint64_t kh_pt = (rj * a.H + h) * a.num_dist_pts * 3ULL;
              float dist_sq = 0.0f;
              for (uint32_t p = 0; p < a.num_dist_pts; ++p) {
                float kg[3];
                host_rot_apply(rot_j, a.k_dist_pts + kh_pt + p * 3ULL, kg);
                const float dx = q_g[p][0] - (kg[0] + tr_j[0]);
                const float dy = q_g[p][1] - (kg[1] + tr_j[1]);
                const float dz = q_g[p][2] - (kg[2] + tr_j[2]);
                dist_sq += dx * dx + dy * dy + dz * dz;
              }
              logit -= 0.5f * scale_dist * wd * dist_sq;
            } else if (orig_dist) {
              const float dx = tr_i[0] - tr_j[0];
              const float dy = tr_i[1] - tr_j[1];
              const float dz = tr_i[2] - tr_j[2];
              logit -= 0.5f * scale_dist * wd * (dx * dx + dy * dy + dz * dz);
            }

            if (a.num_dir_vecs > 0u) {
              const uint64_t kh_dir = (rj * a.H + h) * a.num_dir_vecs * 3ULL;
              float dir_sum = 0.0f;
              for (uint32_t dv = 0; dv < a.num_dir_vecs; ++dv) {
                float kd[3];
                host_rot_apply(rot_j, a.k_dir_vecs + kh_dir + dv * 3ULL, kd);
                dir_sum += q_dg[dv][0] * kd[0] + q_dg[dv][1] * kd[1] + q_dg[dv][2] * kd[2];
              }
              logit += scale_dir * wdir * dir_sum;
            }

            if (!std::isfinite(logit)) continue;
            const float new_max = std::fmax(m_max, logit);
            const float corr = std::isfinite(m_max) ? std::exp(m_max - new_max) : 0.0f;
            const float w = std::exp(logit - new_max);
            l_sum = l_sum * corr + w;
            for (uint32_t d = 0; d < a.D; ++d) {
              acc_s[d] = acc_s[d] * corr + w * host_load(a.v, kv_off + d, bf16);
            }
            if (a.num_v_pts > 0u) {
              const uint64_t kh_vp = (rj * a.H + h) * a.num_v_pts * 3ULL;
              for (uint32_t p = 0; p < a.num_v_pts; ++p) {
                float vg[3];
                host_rot_apply(rot_j, a.v_pts + kh_vp + p * 3ULL, vg);
                acc_vp[p][0] = acc_vp[p][0] * corr + w * (vg[0] + tr_j[0]);
                acc_vp[p][1] = acc_vp[p][1] * corr + w * (vg[1] + tr_j[1]);
                acc_vp[p][2] = acc_vp[p][2] * corr + w * (vg[2] + tr_j[2]);
              }
            }
            m_max = new_max;
          }
        }

        const uint64_t lse_idx = ri * a.H + h;
        if (l_sum > 0.0f && std::isfinite(l_sum)) {
          const float inv_l = 1.0f / l_sum;
          for (uint32_t d = 0; d < a.D; ++d) {
            host_store(a.out_s, q_off + d, acc_s[d] * inv_l, bf16);
          }
          for (uint32_t p = 0; p < a.num_v_pts; ++p) {
            const float shifted[3] = {
                acc_vp[p][0] * inv_l - tr_i[0],
                acc_vp[p][1] * inv_l - tr_i[1],
                acc_vp[p][2] * inv_l - tr_i[2],
            };
            host_rot_apply_t(rot_i, shifted, a.out_v_pts + oh_vp + p * 3ULL);
          }
          if (a.lse) a.lse[lse_idx] = m_max + std::log(l_sum);
        } else {
          for (uint32_t d = 0; d < a.D; ++d) {
            host_store(a.out_s, q_off + d, 0.0f, bf16);
          }
          for (uint32_t p = 0; p < a.num_v_pts; ++p) {
            a.out_v_pts[oh_vp + p * 3ULL + 0ULL] = 0.0f;
            a.out_v_pts[oh_vp + p * 3ULL + 1ULL] = 0.0f;
            a.out_v_pts[oh_vp + p * 3ULL + 2ULL] = 0.0f;
          }
          if (a.lse) a.lse[lse_idx] = 0.0f;
        }
      }
    }
  }
  return AFM_ECO_OK;
}

#else
// ============================================================================
// Multi-arch portable CUDA kernels (sm_80..120a, zero wgmma/tcgen05, 0 spills)
// ============================================================================

#if defined(__CUDACC__)
#define ECO_LAUNCH(kernel, grid, block, smem, stream, ...) \
  kernel<<<grid, block, smem, stream>>>(__VA_ARGS__)
#else
#define ECO_LAUNCH(kernel, grid, block, smem, stream, ...) \
  do {                                                     \
    (void)(grid);                                          \
    (void)(block);                                         \
    (void)(smem);                                          \
    (void)(stream);                                        \
    if (false) {                                           \
      kernel(__VA_ARGS__);                                 \
    }                                                      \
  } while (0)
#endif

constexpr int kEcoBlockThreads = 128;
constexpr int kEcoWarps = kEcoBlockThreads / 32;

__device__ __forceinline__ float eco_warp_sum(float v) {
#if defined(__CUDA_ARCH__)
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
#endif
  return v;
}

__device__ __forceinline__ float eco_sigmoid(float x) {
  if (x >= 0.0f) {
    const float z = expf(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = expf(x);
  return z / (1.0f + z);
}

__device__ __forceinline__ float eco_silu(float x) {
  return x * eco_sigmoid(x);
}

__device__ __forceinline__ float eco_softplus(float x) {
  return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

template <bool IsBf16>
__device__ __forceinline__ float eco_load(const void* base, uint64_t idx) {
  if constexpr (IsBf16) {
    return __bfloat162float(static_cast<const __nv_bfloat16*>(base)[idx]);
  } else {
    return static_cast<const float*>(base)[idx];
  }
}

template <bool IsBf16>
__device__ __forceinline__ void eco_store(void* base, uint64_t idx, float v) {
  if constexpr (IsBf16) {
    static_cast<__nv_bfloat16*>(base)[idx] = __float2bfloat16_rn(v);
  } else {
    static_cast<float*>(base)[idx] = v;
  }
}

__device__ __forceinline__ float eco_dev_inv_freq(
    const float* inv_freq, uint32_t p, uint32_t axis_dim, float rope_base) {
  if (inv_freq) return inv_freq[p];
  return 1.0f / powf(rope_base, static_cast<float>(2u * p) / static_cast<float>(axis_dim));
}

__device__ __forceinline__ void eco_atomic_add_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__)
  atomicAdd(addr, val);
#else
  *addr += val;
#endif
}

struct alignas(16) EcoF32x4 {
  float v[4];
};

struct alignas(8) EcoBf16x4 {
  uint16_t v[4];
};

__device__ __forceinline__ float eco_u16_bf16_to_f32(uint16_t bits) {
  __nv_bfloat16 b;
  std::memcpy(&b, &bits, sizeof(b));
  return __bfloat162float(b);
}

__device__ __forceinline__ uint16_t eco_f32_to_u16_bf16(float x) {
  __nv_bfloat16 b = __float2bfloat16_rn(x);
  uint16_t bits = 0u;
  std::memcpy(&bits, &b, sizeof(bits));
  return bits;
}

__global__ __launch_bounds__(kEcoBlockThreads) void eco_zero_f32_kernel(
    float* __restrict__ dst, uint64_t n) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n;
       i += stride) {
    dst[i] = 0.0f;
  }
}

// ---- Kernel 1: 3D Axial RoPE fwd / bwd ----
template <bool IsBf16, bool Interleaved>
__global__ __launch_bounds__(kEcoBlockThreads) void eco_rope3d_fwd_kernel(
    uint64_t total_rows,
    uint32_t H,
    uint32_t D_in,
    uint32_t D_out,
    float rope_base,
    const void* __restrict__ x,
    const float* __restrict__ coords,
    const float* __restrict__ inv_freq,
    void* __restrict__ out) {
  const uint32_t pairs = D_in / 6u;
  const uint32_t axis_dim = 2u * pairs;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < total_rows;
       row += stride) {
    const uint64_t tok = row / H;
    const float cs[3] = {
        coords[tok * 3ULL + 0ULL],
        coords[tok * 3ULL + 1ULL],
        coords[tok * 3ULL + 2ULL],
    };
    const uint64_t in_base = row * D_in;
    const uint64_t out_base = row * D_out;
    for (uint32_t ax = 0; ax < 3u; ++ax) {
      const uint32_t abase = ax * axis_dim;
      for (uint32_t p = 0; p < pairs; ++p) {
        const uint32_t i0 = Interleaved ? (abase + 2u * p) : (abase + p);
        const uint32_t i1 = Interleaved ? (abase + 2u * p + 1u) : (abase + pairs + p);
        const float theta = cs[ax] * eco_dev_inv_freq(inv_freq, p, axis_dim, rope_base);
        const float co = cosf(theta);
        const float si = sinf(theta);
        const float x0 = eco_load<IsBf16>(x, in_base + i0);
        const float x1 = eco_load<IsBf16>(x, in_base + i1);
        eco_store<IsBf16>(out, out_base + i0, x0 * co - x1 * si);
        eco_store<IsBf16>(out, out_base + i1, x0 * si + x1 * co);
      }
    }
    for (uint32_t d = D_in; d < D_out; ++d) {
      eco_store<IsBf16>(out, out_base + d, 0.0f);
    }
  }
}

template <bool IsBf16, bool Interleaved>
__global__ __launch_bounds__(kEcoBlockThreads) void eco_rope3d_bwd_kernel(
    uint64_t total_rows,
    uint32_t H,
    uint32_t D_in,
    uint32_t D_out,
    float rope_base,
    const void* __restrict__ x,
    const float* __restrict__ coords,
    const float* __restrict__ inv_freq,
    const void* __restrict__ d_out,
    void* __restrict__ d_x,
    float* __restrict__ d_coords) {
  const uint32_t pairs = D_in / 6u;
  const uint32_t axis_dim = 2u * pairs;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < total_rows;
       row += stride) {
    const uint64_t tok = row / H;
    const float cs[3] = {
        coords[tok * 3ULL + 0ULL],
        coords[tok * 3ULL + 1ULL],
        coords[tok * 3ULL + 2ULL],
    };
    const uint64_t in_base = row * D_in;
    const uint64_t out_base = row * D_out;
    for (uint32_t ax = 0; ax < 3u; ++ax) {
      const uint32_t abase = ax * axis_dim;
      float dc_ax = 0.0f;
      for (uint32_t p = 0; p < pairs; ++p) {
        const uint32_t i0 = Interleaved ? (abase + 2u * p) : (abase + p);
        const uint32_t i1 = Interleaved ? (abase + 2u * p + 1u) : (abase + pairs + p);
        const float freq = eco_dev_inv_freq(inv_freq, p, axis_dim, rope_base);
        const float theta = cs[ax] * freq;
        const float co = cosf(theta);
        const float si = sinf(theta);
        const float dy0 = eco_load<IsBf16>(d_out, out_base + i0);
        const float dy1 = eco_load<IsBf16>(d_out, out_base + i1);
        if (d_x) {
          eco_store<IsBf16>(d_x, in_base + i0, dy0 * co + dy1 * si);
          eco_store<IsBf16>(d_x, in_base + i1, -dy0 * si + dy1 * co);
        }
        if (d_coords) {
          const float x0 = eco_load<IsBf16>(x, in_base + i0);
          const float x1 = eco_load<IsBf16>(x, in_base + i1);
          const float y0 = x0 * co - x1 * si;
          const float y1 = x0 * si + x1 * co;
          dc_ax += (-dy0 * y1 + dy1 * y0) * freq;
        }
      }
      if (d_coords) {
        eco_atomic_add_f32(&d_coords[tok * 3ULL + ax], dc_ax);
      }
    }
  }
}

// ---- Kernel 2: RFD4 RMS-AdaLN + full-width QK-RMSNorm + swapped SwiGLU + dual pair bias ----
template <bool IsBf16>
__global__ __launch_bounds__(kEcoBlockThreads) void eco_rfd4_rmsnorm_adaln_kernel(
    uint64_t total_groups,
    uint32_t width,
    float eps,
    const void* __restrict__ src,
    const float* __restrict__ gamma,
    const void* __restrict__ scale_raw,
    const void* __restrict__ shift,
    void* __restrict__ dst) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kEcoWarps;
  for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * kEcoWarps + warp;
       g < total_groups;
       g += stride) {
    const uint64_t off = g * width;
    float sum_sq = 0.0f;
    for (uint32_t c = static_cast<uint32_t>(lane); c < width; c += 32u) {
      const float v = eco_load<IsBf16>(src, off + c);
      sum_sq += v * v;
    }
    const float inv_rms = rsqrtf(eco_warp_sum(sum_sq) / static_cast<float>(width) + eps);
    for (uint32_t c = static_cast<uint32_t>(lane); c < width; c += 32u) {
      float y = eco_load<IsBf16>(src, off + c) * inv_rms;
      if (gamma) y *= gamma[c];
      if (scale_raw) y *= eco_sigmoid(eco_load<IsBf16>(scale_raw, off + c));
      if (shift) y += eco_load<IsBf16>(shift, off + c);
      eco_store<IsBf16>(dst, off + c, y);
    }
  }
}

template <bool IsBf16>
__global__ __launch_bounds__(kEcoBlockThreads) void eco_rfd4_swapped_swiglu_kernel(
    uint64_t total_elems,
    uint32_t C_ff,
    const void* __restrict__ ab,
    void* __restrict__ out) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_elems;
       idx += stride) {
    const uint64_t row = idx / C_ff;
    const uint32_t col = static_cast<uint32_t>(idx - row * C_ff);
    const uint64_t ab_off = row * 2ULL * C_ff + col;
    const float va = eco_load<IsBf16>(ab, ab_off);
    const float vb = eco_load<IsBf16>(ab, ab_off + C_ff);
    eco_store<IsBf16>(out, idx, eco_silu(vb) * va);
  }
}

template <bool IsBf16>
__global__ __launch_bounds__(kEcoBlockThreads) void eco_rfd4_dual_pair_bias_kernel(
    uint64_t P,
    uint32_t H,
    uint32_t C_z,
    float eps,
    const void* __restrict__ z,
    const float* __restrict__ gamma_z,
    const void* __restrict__ w_pair_2h,
    void* __restrict__ bias_0,
    void* __restrict__ bias_1) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kEcoWarps;
  for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * kEcoWarps + warp;
       p < P;
       p += stride) {
    const uint64_t z_off = p * C_z;
    float inv_rms = 1.0f;
    if (gamma_z) {
      float sum_sq = 0.0f;
      for (uint32_t c = static_cast<uint32_t>(lane); c < C_z; c += 32u) {
        const float zv = eco_load<IsBf16>(z, z_off + c);
        sum_sq += zv * zv;
      }
      inv_rms = rsqrtf(eco_warp_sum(sum_sq) / static_cast<float>(C_z) + eps);
    }
    const uint64_t b_off = p * H;
    for (uint32_t h = 0; h < H; ++h) {
      const uint64_t w0_off = static_cast<uint64_t>(h) * C_z;
      const uint64_t w1_off = static_cast<uint64_t>(H + h) * C_z;
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      for (uint32_t c = static_cast<uint32_t>(lane); c < C_z; c += 32u) {
        float zv = eco_load<IsBf16>(z, z_off + c) * inv_rms;
        if (gamma_z) zv *= gamma_z[c];
        acc0 += zv * eco_load<IsBf16>(w_pair_2h, w0_off + c);
        acc1 += zv * eco_load<IsBf16>(w_pair_2h, w1_off + c);
      }
      const float s0 = eco_warp_sum(acc0);
      const float s1 = eco_warp_sum(acc1);
      if (lane == 0) {
        eco_store<IsBf16>(bias_0, b_off + h, s0);
        eco_store<IsBf16>(bias_1, b_off + h, s1);
      }
    }
  }
}

// ---- Kernel 3: Chai-1 parallel pair residual merge ----
template <bool IsBf16, bool HasMask, bool ScalarGate>
__global__ __launch_bounds__(kEcoBlockThreads) void eco_chai1_pair_merge_kernel(
    uint64_t total_elems,
    uint32_t C_z,
    const void* __restrict__ z_in,
    const void* __restrict__ tri_mul_out,
    const void* __restrict__ tri_attn_out,
    const float* __restrict__ gate_mul,
    const float* __restrict__ gate_attn,
    const float* __restrict__ pair_mask,
    void* __restrict__ z_out) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_elems;
       idx += stride) {
    const uint64_t p = idx / C_z;
    const uint32_t c = static_cast<uint32_t>(idx - p * C_z);
    const float m = HasMask ? pair_mask[p] : 1.0f;
    const float gm = gate_mul ? gate_mul[ScalarGate ? 0u : c] : 1.0f;
    const float ga = gate_attn ? gate_attn[ScalarGate ? 0u : c] : 1.0f;
    const float zi = eco_load<IsBf16>(z_in, idx);
    const float tm = eco_load<IsBf16>(tri_mul_out, idx);
    const float ta = eco_load<IsBf16>(tri_attn_out, idx);
    eco_store<IsBf16>(z_out, idx, zi + m * (gm * tm + ga * ta));
  }
}

template <bool IsBf16, bool HasMask, bool ScalarGate>
__global__ __launch_bounds__(kEcoBlockThreads) void eco_chai1_pair_merge_vec4_kernel(
    uint64_t total_vecs,
    uint32_t C_vec4,
    const void* __restrict__ z_in,
    const void* __restrict__ tri_mul_out,
    const void* __restrict__ tri_attn_out,
    const float* __restrict__ gate_mul,
    const float* __restrict__ gate_attn,
    const float* __restrict__ pair_mask,
    void* __restrict__ z_out) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       v < total_vecs;
       v += stride) {
    const uint64_t p = v / C_vec4;
    const uint32_t c0 = static_cast<uint32_t>(v - p * C_vec4) * 4u;
    const float m = HasMask ? pair_mask[p] : 1.0f;
    if constexpr (IsBf16) {
      const EcoBf16x4 zi = static_cast<const EcoBf16x4*>(z_in)[v];
      const EcoBf16x4 tm = static_cast<const EcoBf16x4*>(tri_mul_out)[v];
      const EcoBf16x4 ta = static_cast<const EcoBf16x4*>(tri_attn_out)[v];
      EcoBf16x4 zo;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float gm = gate_mul ? gate_mul[ScalarGate ? 0u : (c0 + k)] : 1.0f;
        const float ga = gate_attn ? gate_attn[ScalarGate ? 0u : (c0 + k)] : 1.0f;
        const float res = eco_u16_bf16_to_f32(zi.v[k]) +
                          m * (gm * eco_u16_bf16_to_f32(tm.v[k]) + ga * eco_u16_bf16_to_f32(ta.v[k]));
        zo.v[k] = eco_f32_to_u16_bf16(res);
      }
      static_cast<EcoBf16x4*>(z_out)[v] = zo;
    } else {
      const EcoF32x4 zi = static_cast<const EcoF32x4*>(z_in)[v];
      const EcoF32x4 tm = static_cast<const EcoF32x4*>(tri_mul_out)[v];
      const EcoF32x4 ta = static_cast<const EcoF32x4*>(tri_attn_out)[v];
      EcoF32x4 zo;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float gm = gate_mul ? gate_mul[ScalarGate ? 0u : (c0 + k)] : 1.0f;
        const float ga = gate_attn ? gate_attn[ScalarGate ? 0u : (c0 + k)] : 1.0f;
        zo.v[k] = zi.v[k] + m * (gm * tm.v[k] + ga * ta.v[k]);
      }
      static_cast<EcoF32x4*>(z_out)[v] = zo;
    }
  }
}

// ---- Kernel 4: ESM3 Block-0 GeometricAttention (online softmax, O(L) HBM) ----
__device__ __forceinline__ void eco_rot_apply(const float* r, const float* v, float out[3]) {
  out[0] = fmaf(r[0], v[0], fmaf(r[1], v[1], r[2] * v[2]));
  out[1] = fmaf(r[3], v[0], fmaf(r[4], v[1], r[5] * v[2]));
  out[2] = fmaf(r[6], v[0], fmaf(r[7], v[1], r[8] * v[2]));
}

__device__ __forceinline__ void eco_rot_apply_t(const float* r, const float* v, float out[3]) {
  out[0] = fmaf(r[0], v[0], fmaf(r[3], v[1], r[6] * v[2]));
  out[1] = fmaf(r[1], v[0], fmaf(r[4], v[1], r[7] * v[2]));
  out[2] = fmaf(r[2], v[0], fmaf(r[5], v[1], r[8] * v[2]));
}

template <bool IsBf16, bool HasMask1D, bool HasMask2D, bool RawWeights, bool OriginDist>
__global__ __launch_bounds__(kEcoBlockThreads) void eco_esm3_geom_attn_fwd_kernel(
    uint32_t L,
    uint32_t H,
    uint32_t D,
    uint32_t num_dist_pts,
    uint32_t num_dir_vecs,
    uint32_t num_v_pts,
    uint64_t total_rows,
    float scale_s,
    float scale_dist,
    float scale_dir,
    const void* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const float* __restrict__ rot,
    const float* __restrict__ trans,
    const float* __restrict__ q_dist_pts,
    const float* __restrict__ k_dist_pts,
    const float* __restrict__ q_dir_vecs,
    const float* __restrict__ k_dir_vecs,
    const float* __restrict__ v_pts,
    const float* __restrict__ dist_w,
    const float* __restrict__ dir_w,
    const float* __restrict__ mask,
    void* __restrict__ out_s,
    float* __restrict__ out_v_pts,
    float* __restrict__ lse) {
  __shared__ float s_qg[kEcoWarps][AFM_ECO_MAX_ESM3_PTS][3];
  __shared__ float s_qdg[kEcoWarps][AFM_ECO_MAX_ESM3_DIRS][3];
  __shared__ float s_avp[kEcoWarps][AFM_ECO_MAX_ESM3_PTS][3];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint32_t d0 = static_cast<uint32_t>(lane);
  const uint32_t d1 = d0 + 32u;
  const bool has_d0 = (d0 < D);
  const bool has_d1 = (d1 < D);
  const uint64_t HD = static_cast<uint64_t>(H) * D;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kEcoWarps;

  for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * kEcoWarps + warp;
       row < total_rows;
       row += stride) {
    const uint32_t h = static_cast<uint32_t>(row % H);
    const uint64_t ri = row / H;
    const uint64_t b = ri / L;
    const uint32_t i = static_cast<uint32_t>(ri - b * L);
    const uint64_t bl_off = b * L;
    const float* rot_i = rot + ri * 9ULL;
    const float* tr_i = trans + ri * 3ULL;
    const bool row_ok = !HasMask1D || (isfinite(mask[ri]) && mask[ri] > 0.0f);

    const float wd_raw = dist_w ? dist_w[h] : 1.0f;
    const float wdir_raw = dir_w ? dir_w[h] : 1.0f;
    const float wd = RawWeights ? eco_softplus(wd_raw) : wd_raw;
    const float wdir = RawWeights ? eco_softplus(wdir_raw) : wdir_raw;

    const uint64_t q_off = ri * HD + static_cast<uint64_t>(h) * D;
    const float q0 = has_d0 ? eco_load<IsBf16>(q, q_off + d0) : 0.0f;
    const float q1 = has_d1 ? eco_load<IsBf16>(q, q_off + d1) : 0.0f;

    if (lane == 0) {
      const uint64_t qh_pt = row * num_dist_pts * 3ULL;
      for (uint32_t p = 0; p < num_dist_pts; ++p) {
        float tmp[3];
        eco_rot_apply(rot_i, q_dist_pts + qh_pt + p * 3ULL, tmp);
        s_qg[warp][p][0] = tmp[0] + tr_i[0];
        s_qg[warp][p][1] = tmp[1] + tr_i[1];
        s_qg[warp][p][2] = tmp[2] + tr_i[2];
      }
      const uint64_t qh_dir = row * num_dir_vecs * 3ULL;
      for (uint32_t dv = 0; dv < num_dir_vecs; ++dv) {
        eco_rot_apply(rot_i, q_dir_vecs + qh_dir + dv * 3ULL, s_qdg[warp][dv]);
      }
      for (uint32_t p = 0; p < num_v_pts; ++p) {
        s_avp[warp][p][0] = s_avp[warp][p][1] = s_avp[warp][p][2] = 0.0f;
      }
    }
    __syncwarp();

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (row_ok) {
      for (uint32_t j = 0; j < L; ++j) {
        const uint64_t rj = bl_off + j;
        if constexpr (HasMask1D) {
          if (!isfinite(mask[rj]) || mask[rj] <= 0.0f) continue;
        }
        if constexpr (HasMask2D) {
          const float mv = mask[(bl_off + i) * L + j];
          if (!isfinite(mv) || mv <= 0.0f) continue;
        }
        const uint64_t kv_off = rj * HD + static_cast<uint64_t>(h) * D;
        float prod = 0.0f;
        if (has_d0) prod += q0 * eco_load<IsBf16>(k, kv_off + d0);
        if (has_d1) prod += q1 * eco_load<IsBf16>(k, kv_off + d1);
        float logit = scale_s * eco_warp_sum(prod);

        if (lane == 0) {
          const float* rot_j = rot + rj * 9ULL;
          const float* tr_j = trans + rj * 3ULL;
          if (num_dist_pts > 0u) {
            const uint64_t kh_pt = (rj * H + h) * num_dist_pts * 3ULL;
            float dist_sq = 0.0f;
            for (uint32_t p = 0; p < num_dist_pts; ++p) {
              float kg[3];
              eco_rot_apply(rot_j, k_dist_pts + kh_pt + p * 3ULL, kg);
              const float dx = s_qg[warp][p][0] - (kg[0] + tr_j[0]);
              const float dy = s_qg[warp][p][1] - (kg[1] + tr_j[1]);
              const float dz = s_qg[warp][p][2] - (kg[2] + tr_j[2]);
              dist_sq += dx * dx + dy * dy + dz * dz;
            }
            logit -= 0.5f * scale_dist * wd * dist_sq;
          } else if constexpr (OriginDist) {
            const float dx = tr_i[0] - tr_j[0];
            const float dy = tr_i[1] - tr_j[1];
            const float dz = tr_i[2] - tr_j[2];
            logit -= 0.5f * scale_dist * wd * (dx * dx + dy * dy + dz * dz);
          }
          if (num_dir_vecs > 0u) {
            const uint64_t kh_dir = (rj * H + h) * num_dir_vecs * 3ULL;
            float dir_sum = 0.0f;
            for (uint32_t dv = 0; dv < num_dir_vecs; ++dv) {
              float kd[3];
              eco_rot_apply(rot_j, k_dir_vecs + kh_dir + dv * 3ULL, kd);
              dir_sum += s_qdg[warp][dv][0] * kd[0] +
                         s_qdg[warp][dv][1] * kd[1] +
                         s_qdg[warp][dv][2] * kd[2];
            }
            logit += scale_dir * wdir * dir_sum;
          }
        }
#if defined(__CUDA_ARCH__)
        logit = __shfl_sync(0xffffffffu, logit, 0);
#endif
        if (!isfinite(logit)) continue;
        const float new_max = fmaxf(m_max, logit);
        const float corr = isfinite(m_max) ? expf(m_max - new_max) : 0.0f;
        const float w = expf(logit - new_max);
        l_sum = l_sum * corr + w;
        if (has_d0) acc0 = acc0 * corr + w * eco_load<IsBf16>(v, kv_off + d0);
        if (has_d1) acc1 = acc1 * corr + w * eco_load<IsBf16>(v, kv_off + d1);
        if (num_v_pts > 0u && lane == 0) {
          const float* rot_j = rot + rj * 9ULL;
          const float* tr_j = trans + rj * 3ULL;
          const uint64_t kh_vp = (rj * H + h) * num_v_pts * 3ULL;
          for (uint32_t p = 0; p < num_v_pts; ++p) {
            float vg[3];
            eco_rot_apply(rot_j, v_pts + kh_vp + p * 3ULL, vg);
            s_avp[warp][p][0] = s_avp[warp][p][0] * corr + w * (vg[0] + tr_j[0]);
            s_avp[warp][p][1] = s_avp[warp][p][1] * corr + w * (vg[1] + tr_j[1]);
            s_avp[warp][p][2] = s_avp[warp][p][2] * corr + w * (vg[2] + tr_j[2]);
          }
        }
        m_max = new_max;
      }
    }

    const uint64_t oh_vp = row * num_v_pts * 3ULL;
    if (l_sum > 0.0f && isfinite(l_sum)) {
      const float inv_l = 1.0f / l_sum;
      if (has_d0) eco_store<IsBf16>(out_s, q_off + d0, acc0 * inv_l);
      if (has_d1) eco_store<IsBf16>(out_s, q_off + d1, acc1 * inv_l);
      if (lane == 0) {
        for (uint32_t p = 0; p < num_v_pts; ++p) {
          const float shifted[3] = {
              s_avp[warp][p][0] * inv_l - tr_i[0],
              s_avp[warp][p][1] * inv_l - tr_i[1],
              s_avp[warp][p][2] * inv_l - tr_i[2],
          };
          eco_rot_apply_t(rot_i, shifted, out_v_pts + oh_vp + p * 3ULL);
        }
        if (lse) lse[row] = m_max + logf(l_sum);
      }
    } else {
      if (has_d0) eco_store<IsBf16>(out_s, q_off + d0, 0.0f);
      if (has_d1) eco_store<IsBf16>(out_s, q_off + d1, 0.0f);
      if (lane == 0) {
        for (uint32_t p = 0; p < num_v_pts; ++p) {
          out_v_pts[oh_vp + p * 3ULL + 0ULL] = 0.0f;
          out_v_pts[oh_vp + p * 3ULL + 1ULL] = 0.0f;
          out_v_pts[oh_vp + p * 3ULL + 2ULL] = 0.0f;
        }
        if (lse) lse[row] = 0.0f;
      }
    }
    __syncwarp();
  }
}

inline uint32_t eco_capped_blocks(uint64_t work, uint32_t per_block) noexcept {
  const uint64_t b = (work + per_block - 1ULL) / per_block;
  constexpr uint64_t kMaxGrid = 65535ULL;
  return static_cast<uint32_t>(b < kMaxGrid ? (b > 0ULL ? b : 1ULL) : kMaxGrid);
}

inline int32_t eco_check_launch() noexcept {
  return (cudaGetLastError() == cudaSuccess) ? AFM_ECO_OK : AFM_ECO_ERR_CUDA;
}

inline bool eco_aligned(const void* p, uint64_t a) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (a - 1ULL)) == 0ULL;
}

template <bool IsBf16, bool HasMask, bool ScalarGate>
int32_t eco_launch_chai1_mode(const AfmEcoChai1PairMergeArgsV1& a, cudaStream_t s) noexcept {
  const uint64_t total = static_cast<uint64_t>(a.B) * a.L * a.L * a.C_z;
  const uint64_t align_req = IsBf16 ? 8ULL : 16ULL;
  const bool use_vec4 = ((a.C_z & 3u) == 0u) &&
                        eco_aligned(a.z_in, align_req) &&
                        eco_aligned(a.tri_mul_out, align_req) &&
                        eco_aligned(a.tri_attn_out, align_req) &&
                        eco_aligned(a.z_out, align_req);
  if (use_vec4) {
    const uint64_t vecs = total >> 2;
    const uint32_t grid = eco_capped_blocks(vecs, kEcoBlockThreads);
    ECO_LAUNCH(
        (eco_chai1_pair_merge_vec4_kernel<IsBf16, HasMask, ScalarGate>),
        grid, kEcoBlockThreads, 0, s,
        vecs, a.C_z >> 2, a.z_in, a.tri_mul_out, a.tri_attn_out,
        a.gate_mul, a.gate_attn, a.pair_mask, a.z_out);
  } else {
    const uint32_t grid = eco_capped_blocks(total, kEcoBlockThreads);
    ECO_LAUNCH(
        (eco_chai1_pair_merge_kernel<IsBf16, HasMask, ScalarGate>),
        grid, kEcoBlockThreads, 0, s,
        total, a.C_z, a.z_in, a.tri_mul_out, a.tri_attn_out,
        a.gate_mul, a.gate_attn, a.pair_mask, a.z_out);
  }
  return eco_check_launch();
}

template <bool IsBf16>
int32_t eco_dispatch_esm3(const AfmEcoEsm3GeomAttnArgsV1& a, cudaStream_t s) noexcept {
  const bool m1 = (a.flags & AFM_ECO_ESM3_HAS_MASK_1D) != 0u;
  const bool m2 = (a.flags & AFM_ECO_ESM3_HAS_MASK_2D) != 0u;
  const bool rw = (a.flags & AFM_ECO_ESM3_RAW_WEIGHTS) != 0u;
  const bool od = (a.flags & AFM_ECO_ESM3_ORIGIN_DIST) != 0u;
  const uint64_t total_rows = static_cast<uint64_t>(a.B) * a.L * a.H;
  const uint32_t grid = eco_capped_blocks(total_rows, kEcoWarps);
  const float scale_s = (a.scale_scalar > 0.0f) ? a.scale_scalar
                                                : (1.0f / std::sqrt(static_cast<float>(a.D)));
  const float scale_dist = (a.scale_dist > 0.0f) ? a.scale_dist : 1.0f;
  const float scale_dir = (a.scale_dir > 0.0f) ? a.scale_dir : 1.0f;
  const int mode = (m1 ? 1 : (m2 ? 2 : 0)) | (rw ? 4 : 0) | (od ? 8 : 0);

#define AFM_ECO_LAUNCH_E3(M1, M2, RW, OD)                                          \
  ECO_LAUNCH(                                                                      \
      (eco_esm3_geom_attn_fwd_kernel<IsBf16, M1, M2, RW, OD>),                     \
      grid, kEcoBlockThreads, 0, s,                                                \
      a.L, a.H, a.D, a.num_dist_pts, a.num_dir_vecs, a.num_v_pts, total_rows,      \
      scale_s, scale_dist, scale_dir, a.q, a.k, a.v, a.rot, a.trans,               \
      a.q_dist_pts, a.k_dist_pts, a.q_dir_vecs, a.k_dir_vecs, a.v_pts,             \
      a.dist_w, a.dir_w, a.mask, a.out_s, a.out_v_pts, a.lse)

  switch (mode) {
    case 0:  AFM_ECO_LAUNCH_E3(false, false, false, false); break;
    case 1:  AFM_ECO_LAUNCH_E3(true,  false, false, false); break;
    case 2:  AFM_ECO_LAUNCH_E3(false, true,  false, false); break;
    case 4:  AFM_ECO_LAUNCH_E3(false, false, true,  false); break;
    case 5:  AFM_ECO_LAUNCH_E3(true,  false, true,  false); break;
    case 6:  AFM_ECO_LAUNCH_E3(false, true,  true,  false); break;
    case 8:  AFM_ECO_LAUNCH_E3(false, false, false, true);  break;
    case 9:  AFM_ECO_LAUNCH_E3(true,  false, false, true);  break;
    case 10: AFM_ECO_LAUNCH_E3(false, true,  false, true);  break;
    case 12: AFM_ECO_LAUNCH_E3(false, false, true,  true);  break;
    case 13: AFM_ECO_LAUNCH_E3(true,  false, true,  true);  break;
    case 14: AFM_ECO_LAUNCH_E3(false, true,  true,  true);  break;
    default: return AFM_ECO_ERR_INVALID_ARG;
  }
#undef AFM_ECO_LAUNCH_E3
  return eco_check_launch();
}

#endif  // !AFM_ECO_HAS_CUDA

}  // namespace
}  // namespace ariax_formers::eco

extern "C" {

AFM_ECO_EXPORT uint32_t afm_eco_api_version(void) {
  return AFM_ECO_API_VERSION;
}

AFM_ECO_EXPORT int32_t afm_eco_axial_rope3d_fwd(
    const AfmEcoRope3dArgsV1* args,
    void* stream) {
  using namespace ariax_formers::eco;
  if (!args || !eco_valid_rope_common(*args) || !args->x || !args->out) {
    return AFM_ECO_ERR_INVALID_ARG;
  }
#if AFM_ECO_HAS_CUDA
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool bf16 = (args->flags & AFM_ECO_FLAG_BF16_IO) != 0u;
  const bool inter = (args->flags & AFM_ECO_ROPE_INTERLEAVED) != 0u;
  const uint64_t total_rows = static_cast<uint64_t>(args->B) * args->N * args->H;
  const uint32_t grid = eco_capped_blocks(total_rows, kEcoBlockThreads);
  const float base = eco_resolve_rope_base(args->rope_base);
  if (bf16) {
    if (inter) {
      ECO_LAUNCH((eco_rope3d_fwd_kernel<true, true>), grid, kEcoBlockThreads, 0, s,
                 total_rows, args->H, args->D_in, args->D_out, base, args->x, args->coords, args->inv_freq, args->out);
    } else {
      ECO_LAUNCH((eco_rope3d_fwd_kernel<true, false>), grid, kEcoBlockThreads, 0, s,
                 total_rows, args->H, args->D_in, args->D_out, base, args->x, args->coords, args->inv_freq, args->out);
    }
  } else {
    if (inter) {
      ECO_LAUNCH((eco_rope3d_fwd_kernel<false, true>), grid, kEcoBlockThreads, 0, s,
                 total_rows, args->H, args->D_in, args->D_out, base, args->x, args->coords, args->inv_freq, args->out);
    } else {
      ECO_LAUNCH((eco_rope3d_fwd_kernel<false, false>), grid, kEcoBlockThreads, 0, s,
                 total_rows, args->H, args->D_in, args->D_out, base, args->x, args->coords, args->inv_freq, args->out);
    }
  }
  return eco_check_launch();
#else
  (void)stream;
  return eco_rope3d_fwd_cpu(*args);
#endif
}

AFM_ECO_EXPORT int32_t afm_eco_axial_rope3d_bwd(
    const AfmEcoRope3dArgsV1* args,
    void* stream) {
  using namespace ariax_formers::eco;
  if (!args || !eco_valid_rope_common(*args) || !args->out) {
    return AFM_ECO_ERR_INVALID_ARG;
  }
  if (args->d_coords && !args->x) return AFM_ECO_ERR_INVALID_ARG;
  if (!args->d_x && !args->d_coords) return AFM_ECO_OK;
#if AFM_ECO_HAS_CUDA
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (args->d_coords) {
    const uint64_t n_c = static_cast<uint64_t>(args->B) * args->N * 3ULL;
    ECO_LAUNCH(eco_zero_f32_kernel, eco_capped_blocks(n_c, kEcoBlockThreads), kEcoBlockThreads, 0, s,
               args->d_coords, n_c);
    const int32_t zrc = eco_check_launch();
    if (zrc != AFM_ECO_OK) return zrc;
  }
  const bool bf16 = (args->flags & AFM_ECO_FLAG_BF16_IO) != 0u;
  const bool inter = (args->flags & AFM_ECO_ROPE_INTERLEAVED) != 0u;
  const uint64_t total_rows = static_cast<uint64_t>(args->B) * args->N * args->H;
  const uint32_t grid = eco_capped_blocks(total_rows, kEcoBlockThreads);
  const float base = eco_resolve_rope_base(args->rope_base);
  if (bf16) {
    if (inter) {
      ECO_LAUNCH((eco_rope3d_bwd_kernel<true, true>), grid, kEcoBlockThreads, 0, s,
                 total_rows, args->H, args->D_in, args->D_out, base, args->x, args->coords, args->inv_freq,
                 args->out, args->d_x, args->d_coords);
    } else {
      ECO_LAUNCH((eco_rope3d_bwd_kernel<true, false>), grid, kEcoBlockThreads, 0, s,
                 total_rows, args->H, args->D_in, args->D_out, base, args->x, args->coords, args->inv_freq,
                 args->out, args->d_x, args->d_coords);
    }
  } else {
    if (inter) {
      ECO_LAUNCH((eco_rope3d_bwd_kernel<false, true>), grid, kEcoBlockThreads, 0, s,
                 total_rows, args->H, args->D_in, args->D_out, base, args->x, args->coords, args->inv_freq,
                 args->out, args->d_x, args->d_coords);
    } else {
      ECO_LAUNCH((eco_rope3d_bwd_kernel<false, false>), grid, kEcoBlockThreads, 0, s,
                 total_rows, args->H, args->D_in, args->D_out, base, args->x, args->coords, args->inv_freq,
                 args->out, args->d_x, args->d_coords);
    }
  }
  return eco_check_launch();
#else
  (void)stream;
  return eco_rope3d_bwd_cpu(*args);
#endif
}

AFM_ECO_EXPORT int32_t afm_eco_rfd4_rms_adaln_fwd(
    const AfmEcoRfd4RmsAdaLnArgsV1* args,
    void* stream) {
  using namespace ariax_formers::eco;
  if (!args || !eco_valid_rfd4_common(*args)) {
    return AFM_ECO_ERR_INVALID_ARG;
  }
#if AFM_ECO_HAS_CUDA
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool bf16 = (args->flags & AFM_ECO_FLAG_BF16_IO) != 0u;
  const bool per_head = (args->flags & AFM_ECO_RFD4_QK_PER_HEAD) != 0u;
  const float eps = eco_resolve_eps(args->eps);
  const uint64_t M = static_cast<uint64_t>(args->B) * args->L;
  int32_t rc = AFM_ECO_OK;

  if (args->a) {
    const uint32_t grid = eco_capped_blocks(M, kEcoWarps);
    if (bf16) {
      ECO_LAUNCH((eco_rfd4_rmsnorm_adaln_kernel<true>), grid, kEcoBlockThreads, 0, s,
                 M, args->C, eps, args->a, args->gamma_a, args->scale_raw, args->shift, args->out_a);
    } else {
      ECO_LAUNCH((eco_rfd4_rmsnorm_adaln_kernel<false>), grid, kEcoBlockThreads, 0, s,
                 M, args->C, eps, args->a, args->gamma_a, args->scale_raw, args->shift, args->out_a);
    }
    rc = eco_check_launch();
    if (rc != AFM_ECO_OK) return rc;
  }
  if (args->q_in || args->k_in) {
    const uint32_t norm_w = per_head ? (args->C / args->H) : args->C;
    const uint64_t groups = per_head ? (M * args->H) : M;
    const uint32_t grid = eco_capped_blocks(groups, kEcoWarps);
    if (args->q_in) {
      if (bf16) {
        ECO_LAUNCH((eco_rfd4_rmsnorm_adaln_kernel<true>), grid, kEcoBlockThreads, 0, s,
                   groups, norm_w, eps, args->q_in, args->gamma_q, nullptr, nullptr, args->q_out);
      } else {
        ECO_LAUNCH((eco_rfd4_rmsnorm_adaln_kernel<false>), grid, kEcoBlockThreads, 0, s,
                   groups, norm_w, eps, args->q_in, args->gamma_q, nullptr, nullptr, args->q_out);
      }
      rc = eco_check_launch();
      if (rc != AFM_ECO_OK) return rc;
    }
    if (args->k_in) {
      if (bf16) {
        ECO_LAUNCH((eco_rfd4_rmsnorm_adaln_kernel<true>), grid, kEcoBlockThreads, 0, s,
                   groups, norm_w, eps, args->k_in, args->gamma_k, nullptr, nullptr, args->k_out);
      } else {
        ECO_LAUNCH((eco_rfd4_rmsnorm_adaln_kernel<false>), grid, kEcoBlockThreads, 0, s,
                   groups, norm_w, eps, args->k_in, args->gamma_k, nullptr, nullptr, args->k_out);
      }
      rc = eco_check_launch();
      if (rc != AFM_ECO_OK) return rc;
    }
  }
  if (args->swiglu_ab) {
    const uint64_t total_ff = M * args->C_ff;
    const uint32_t grid = eco_capped_blocks(total_ff, kEcoBlockThreads);
    if (bf16) {
      ECO_LAUNCH((eco_rfd4_swapped_swiglu_kernel<true>), grid, kEcoBlockThreads, 0, s,
                 total_ff, args->C_ff, args->swiglu_ab, args->swiglu_out);
    } else {
      ECO_LAUNCH((eco_rfd4_swapped_swiglu_kernel<false>), grid, kEcoBlockThreads, 0, s,
                 total_ff, args->C_ff, args->swiglu_ab, args->swiglu_out);
    }
    rc = eco_check_launch();
    if (rc != AFM_ECO_OK) return rc;
  }
  if (args->z) {
    const uint64_t P = M * args->L;
    const uint32_t grid = eco_capped_blocks(P, kEcoWarps);
    if (bf16) {
      ECO_LAUNCH((eco_rfd4_dual_pair_bias_kernel<true>), grid, kEcoBlockThreads, 0, s,
                 P, args->H, args->C_z, eps, args->z, args->gamma_z, args->w_pair_2h, args->bias_0, args->bias_1);
    } else {
      ECO_LAUNCH((eco_rfd4_dual_pair_bias_kernel<false>), grid, kEcoBlockThreads, 0, s,
                 P, args->H, args->C_z, eps, args->z, args->gamma_z, args->w_pair_2h, args->bias_0, args->bias_1);
    }
    rc = eco_check_launch();
    if (rc != AFM_ECO_OK) return rc;
  }
  return AFM_ECO_OK;
#else
  (void)stream;
  return eco_rfd4_rms_adaln_fwd_cpu(*args);
#endif
}

AFM_ECO_EXPORT int32_t afm_eco_chai1_parallel_pair_merge(
    const AfmEcoChai1PairMergeArgsV1* args,
    void* stream) {
  using namespace ariax_formers::eco;
  if (!args || !eco_valid_chai1(*args)) {
    return AFM_ECO_ERR_INVALID_ARG;
  }
#if AFM_ECO_HAS_CUDA
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool bf16 = (args->flags & AFM_ECO_FLAG_BF16_IO) != 0u;
  const bool hm = (args->flags & AFM_ECO_CHAI1_HAS_MASK) != 0u;
  const bool sg = (args->flags & AFM_ECO_CHAI1_GATE_SCALAR) != 0u;
  const int mode = (bf16 ? 1 : 0) | (hm ? 2 : 0) | (sg ? 4 : 0);
  switch (mode) {
    case 0: return eco_launch_chai1_mode<false, false, false>(*args, s);
    case 1: return eco_launch_chai1_mode<true,  false, false>(*args, s);
    case 2: return eco_launch_chai1_mode<false, true,  false>(*args, s);
    case 3: return eco_launch_chai1_mode<true,  true,  false>(*args, s);
    case 4: return eco_launch_chai1_mode<false, false, true>(*args, s);
    case 5: return eco_launch_chai1_mode<true,  false, true>(*args, s);
    case 6: return eco_launch_chai1_mode<false, true,  true>(*args, s);
    case 7: return eco_launch_chai1_mode<true,  true,  true>(*args, s);
    default: return AFM_ECO_ERR_INVALID_ARG;
  }
#else
  (void)stream;
  return eco_chai1_pair_merge_cpu(*args);
#endif
}

AFM_ECO_EXPORT int32_t afm_eco_esm3_geom_attn_fwd(
    const AfmEcoEsm3GeomAttnArgsV1* args,
    void* stream) {
  using namespace ariax_formers::eco;
  if (!args || !eco_valid_esm3(*args)) {
    return AFM_ECO_ERR_INVALID_ARG;
  }
#if AFM_ECO_HAS_CUDA
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const bool bf16 = (args->flags & AFM_ECO_FLAG_BF16_IO) != 0u;
  return bf16 ? eco_dispatch_esm3<true>(*args, s) : eco_dispatch_esm3<false>(*args, s);
#else
  (void)stream;
  return eco_esm3_geom_attn_fwd_cpu(*args);
#endif
}

}  // extern "C"
