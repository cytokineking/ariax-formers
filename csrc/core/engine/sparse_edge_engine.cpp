// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Host C++20 Sparse Neighborhood / Edge-Attention / Segmented-Reduction engine
// and C-ABI exports (`afm_edge_*`).
//
// - Validates all struct sizes, flags, dimensions, finiteness, overflow-checked
//   buffer extents, alignment, and writable/read-only buffer disjointness.
// - When AFM_EDGE_HAS_CUDA == 0, executes exact FP32-math host CPU reference
//   implementations (including exact IEEE-754 RNE BF16 <-> FP32 conversion).
// - When AFM_EDGE_HAS_CUDA == 1, dispatches capture-safe multi-arch CUDA
//   launchers declared in sparse_edge_engine.hpp (zero cudaMalloc/sync).
//
// ZERO Torch, JAX, pybind11, or CUDA headers.

#include "sparse_edge_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <type_traits>
#include <vector>

static_assert(std::is_standard_layout_v<AfmEdgeQueryArgsV1>);
static_assert(std::is_standard_layout_v<AfmEdgeSizesV1>);
static_assert(std::is_standard_layout_v<AfmEdgeKnnArgsV1>);
static_assert(std::is_standard_layout_v<AfmEdgeAttnFwdArgsV1>);
static_assert(std::is_standard_layout_v<AfmEdgeAttnBwdArgsV1>);
static_assert(std::is_standard_layout_v<AfmEdgeReduceFwdArgsV1>);
static_assert(std::is_standard_layout_v<AfmEdgeReduceBwdArgsV1>);

namespace ariax_formers::sparse_edge {
namespace {

constexpr uint32_t kMaxIndexInt32 =
    static_cast<uint32_t>(std::numeric_limits<int32_t>::max() - 1);

inline bool checked_mul(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out) return false;
  if (a == 0ULL || b == 0ULL) {
    *out = 0ULL;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) return false;
  *out = a * b;
  return true;
}

inline bool checked_add(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out || b > std::numeric_limits<uint64_t>::max() - a) return false;
  *out = a + b;
  return true;
}

inline bool checked_align_256(uint64_t value, uint64_t* out) noexcept {
  if (!out) return false;
  const uint64_t mask = static_cast<uint64_t>(AFM_EDGE_ALIGN) - 1ULL;
  if (value > std::numeric_limits<uint64_t>::max() - mask) return false;
  *out = (value + mask) & ~mask;
  return true;
}

inline bool mul3(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) noexcept {
  uint64_t t = 0ULL;
  return checked_mul(a, b, &t) && checked_mul(t, c, out);
}

inline bool mul4(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t* out) noexcept {
  uint64_t t = 0ULL;
  return mul3(a, b, c, &t) && checked_mul(t, d, out);
}

inline bool mul5(
    uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t* out) noexcept {
  uint64_t t = 0ULL;
  return mul4(a, b, c, d, &t) && checked_mul(t, e, out);
}

inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

struct MemRange {
  const void* ptr;
  uint64_t bytes;
};

inline bool ranges_overlap(
    const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0ULL || bb == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > std::numeric_limits<uintptr_t>::max() - ab ||
      pb > std::numeric_limits<uintptr_t>::max() - bb) {
    return true;
  }
  return (pa < pb + bb) && (pb < pa + ab);
}

inline bool check_disjoint_ranges(
    std::initializer_list<MemRange> writables,
    std::initializer_list<MemRange> read_onlys) noexcept {
  size_t wi = 0;
  for (const MemRange& a : writables) {
    if (!a.ptr || a.bytes == 0ULL) {
      ++wi;
      continue;
    }
    size_t wj = 0;
    for (const MemRange& b : writables) {
      if (wj > wi && ranges_overlap(a.ptr, a.bytes, b.ptr, b.bytes)) return false;
      ++wj;
    }
    for (const MemRange& r : read_onlys) {
      if (ranges_overlap(a.ptr, a.bytes, r.ptr, r.bytes)) return false;
    }
    ++wi;
  }
  return true;
}

inline bool valid_attn_flags(uint32_t flags) noexcept {
  return (flags & ~AFM_EDGE_ATTN_VALID_MASK) == 0u;
}

inline bool valid_reduce_flags(uint32_t flags) noexcept {
  if ((flags & ~kEdgeReduceValidMaskExt) != 0u) return false;
  if ((flags & AFM_EDGE_FLAG_GATE_SIGMOID) != 0u &&
      (flags & AFM_EDGE_FLAG_HAS_GATE) == 0u) {
    return false;
  }
  if ((flags & kEdgeFlagGateScalar) != 0u &&
      (flags & AFM_EDGE_FLAG_HAS_GATE) == 0u) {
    return false;
  }
  return true;
}

inline bool valid_dims_common(uint32_t B, uint32_t N_q, uint32_t N_k, uint32_t K) noexcept {
  return B >= 1u && N_q >= 1u && N_q <= kMaxIndexInt32 &&
         N_k >= 1u && N_k <= kMaxIndexInt32 &&
         K >= 1u && K <= AFM_EDGE_MAX_K;
}

inline bool valid_attn_dims(
    uint32_t B, uint32_t N_q, uint32_t N_k, uint32_t K, uint32_t H, uint32_t D) noexcept {
  return valid_dims_common(B, N_q, N_k, K) &&
         H >= 1u && H <= AFM_EDGE_MAX_H &&
         D >= 1u && D <= AFM_EDGE_MAX_D;
}

inline bool valid_reduce_dims(
    uint32_t B, uint32_t N_q, uint32_t N_k, uint32_t K, uint32_t C) noexcept {
  return valid_dims_common(B, N_q, N_k, K) &&
         C >= 1u && C <= AFM_EDGE_MAX_C;
}

inline bool valid_scale(float scale) noexcept {
  return std::isfinite(scale);
}

inline int32_t compute_attn_bwd_scratch_layout(
    uint32_t B,
    uint32_t N_k,
    uint32_t H,
    uint32_t D,
    bool is_bf16,
    bool need_dk,
    bool need_dv,
    uint64_t* dk_off,
    uint64_t* dv_off,
    uint64_t* total_bytes) noexcept {
  if (dk_off) *dk_off = 0ULL;
  if (dv_off) *dv_off = 0ULL;
  if (total_bytes) *total_bytes = 0ULL;
  if (!is_bf16 || (!need_dk && !need_dv)) return AFM_EDGE_OK;

  uint64_t raw = 0ULL;
  uint64_t aligned = 0ULL;
  if (!mul5(B, N_k, H, D, 4ULL, &raw) || !checked_align_256(raw, &aligned)) {
    return AFM_EDGE_ERR_OOM;
  }
  uint64_t cur = 0ULL;
  if (need_dk) {
    if (dk_off) *dk_off = cur;
    if (!checked_add(cur, aligned, &cur)) return AFM_EDGE_ERR_OOM;
  }
  if (need_dv) {
    if (dv_off) *dv_off = cur;
    if (!checked_add(cur, aligned, &cur)) return AFM_EDGE_ERR_OOM;
  }
  if (total_bytes) *total_bytes = cur;
  return AFM_EDGE_OK;
}

inline int32_t compute_reduce_bwd_scratch_layout(
    uint32_t B,
    uint32_t N_k,
    uint32_t C,
    bool is_bf16,
    bool need_dsrc,
    uint64_t* dsrc_off,
    uint64_t* total_bytes) noexcept {
  if (dsrc_off) *dsrc_off = 0ULL;
  if (total_bytes) *total_bytes = 0ULL;
  if (!is_bf16 || !need_dsrc) return AFM_EDGE_OK;

  uint64_t raw = 0ULL;
  uint64_t aligned = 0ULL;
  if (!mul4(B, N_k, C, 4ULL, &raw) || !checked_align_256(raw, &aligned)) {
    return AFM_EDGE_ERR_OOM;
  }
  if (dsrc_off) *dsrc_off = 0ULL;
  if (total_bytes) *total_bytes = aligned;
  return AFM_EDGE_OK;
}

// ============================================================================
// Host-only exact FP32 / BF16 CPU reference implementations
// ============================================================================

#if !AFM_EDGE_HAS_CUDA

inline float bf16_to_f32(uint16_t bits) noexcept {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t exp = u & 0x7F800000u;
  const uint32_t mant = u & 0x007FFFFFu;
  if (exp == 0x7F800000u && mant != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  const uint32_t round_bias = 0x00007FFFu + lsb;
  return static_cast<uint16_t>((u + round_bias) >> 16);
}

inline float load_elem(const void* base, uint64_t idx, bool is_bf16) noexcept {
  if (is_bf16) {
    return bf16_to_f32(static_cast<const uint16_t*>(base)[idx]);
  }
  return static_cast<const float*>(base)[idx];
}

inline void store_elem(void* base, uint64_t idx, float val, bool is_bf16) noexcept {
  if (is_bf16) {
    static_cast<uint16_t*>(base)[idx] = f32_to_bf16(val);
  } else {
    static_cast<float*>(base)[idx] = val;
  }
}

inline float sigmoid_f32(float x) noexcept {
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

int32_t edge_knn_build_cpu(const AfmEdgeKnnArgsV1& args) noexcept {
  const bool exclude_self =
      ((args.flags & AFM_EDGE_KNN_EXCLUDE_SELF) != 0u) && (args.N_q == args.N_k);
  const bool compute_rbf =
      ((args.flags & AFM_EDGE_KNN_COMPUTE_RBF) != 0u) && (args.num_rbf > 0u);
  const bool compute_unit = (args.flags & AFM_EDGE_KNN_COMPUTE_UNIT) != 0u;
  const float sigma =
      (args.rbf_sigma > 0.0f)
          ? args.rbf_sigma
          : (compute_rbf ? ((args.rbf_max - args.rbf_min) / static_cast<float>(args.num_rbf))
                         : 1.0f);
  const float inv_sigma = 1.0f / sigma;
  const float rbf_step =
      (args.num_rbf > 1u)
          ? ((args.rbf_max - args.rbf_min) / static_cast<float>(args.num_rbf - 1u))
          : 0.0f;
  const float inf = std::numeric_limits<float>::infinity();

  float best_d2[AFM_EDGE_MAX_K];
  int32_t best_j[AFM_EDGE_MAX_K];

  for (uint32_t b = 0; b < args.B; ++b) {
    const uint64_t q_base = static_cast<uint64_t>(b) * args.N_q;
    const uint64_t k_base = static_cast<uint64_t>(b) * args.N_k;
    for (uint32_t i = 0; i < args.N_q; ++i) {
      const uint64_t qi = q_base + i;
      const uint64_t out_row = qi * args.K;
      const float qx = args.coords_q[qi * 3ULL + 0ULL];
      const float qy = args.coords_q[qi * 3ULL + 1ULL];
      const float qz = args.coords_q[qi * 3ULL + 2ULL];
      const bool mq_ok =
          !args.mask_q || (std::isfinite(args.mask_q[qi]) && args.mask_q[qi] > 0.0f);
      const bool q_valid =
          mq_ok && std::isfinite(qx) && std::isfinite(qy) && std::isfinite(qz);

      for (uint32_t m = 0; m < args.K; ++m) {
        best_d2[m] = inf;
        best_j[m] = -1;
      }

      if (q_valid) {
        for (uint32_t j = 0; j < args.N_k; ++j) {
          if (exclude_self && j == i) continue;
          const uint64_t kj = k_base + j;
          if (args.mask_k && (!std::isfinite(args.mask_k[kj]) || args.mask_k[kj] <= 0.0f)) {
            continue;
          }
          const float kx = args.coords_k[kj * 3ULL + 0ULL];
          const float ky = args.coords_k[kj * 3ULL + 1ULL];
          const float kz = args.coords_k[kj * 3ULL + 2ULL];
          if (!std::isfinite(kx) || !std::isfinite(ky) || !std::isfinite(kz)) continue;
          const float dx = kx - qx;
          const float dy = ky - qy;
          const float dz = kz - qz;
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (!std::isfinite(d2) || !std::isfinite(d2 + args.eps)) continue;

          const int32_t ji = static_cast<int32_t>(j);
          const uint32_t last = args.K - 1u;
          const bool better_than_last =
              (best_j[last] < 0) || (d2 < best_d2[last]) ||
              (d2 == best_d2[last] && ji < best_j[last]);
          if (!better_than_last) continue;

          uint32_t pos = last;
          while (pos > 0u) {
            const uint32_t prev = pos - 1u;
            const bool better_than_prev =
                (best_j[prev] < 0) || (d2 < best_d2[prev]) ||
                (d2 == best_d2[prev] && ji < best_j[prev]);
            if (!better_than_prev) break;
            best_d2[pos] = best_d2[prev];
            best_j[pos] = best_j[prev];
            pos = prev;
          }
          best_d2[pos] = d2;
          best_j[pos] = ji;
        }
      }

      for (uint32_t m = 0; m < args.K; ++m) {
        const uint64_t slot = out_row + m;
        if (q_valid && best_j[m] >= 0) {
          const int32_t j = best_j[m];
          const float dist = std::sqrt(best_d2[m] + args.eps);
          args.nbr_idx[slot] = j;
          args.nbr_dist[slot] = dist;
          args.nbr_mask[slot] = 1.0f;
          if (compute_rbf) {
            const uint64_t rbase = slot * args.num_rbf;
            for (uint32_t r = 0; r < args.num_rbf; ++r) {
              const float mu = args.rbf_min + rbf_step * static_cast<float>(r);
              const float t = (dist - mu) * inv_sigma;
              args.rbf_out[rbase + r] = std::exp(-t * t);
            }
          }
          if (compute_unit) {
            const uint64_t kj = k_base + static_cast<uint64_t>(j);
            const float inv_d = (dist > 0.0f) ? (1.0f / dist) : 0.0f;
            args.unit_vec_out[slot * 3ULL + 0ULL] = (args.coords_k[kj * 3ULL + 0ULL] - qx) * inv_d;
            args.unit_vec_out[slot * 3ULL + 1ULL] = (args.coords_k[kj * 3ULL + 1ULL] - qy) * inv_d;
            args.unit_vec_out[slot * 3ULL + 2ULL] = (args.coords_k[kj * 3ULL + 2ULL] - qz) * inv_d;
          }
        } else {
          args.nbr_idx[slot] = 0;
          args.nbr_dist[slot] = 0.0f;
          args.nbr_mask[slot] = 0.0f;
          if (compute_rbf) {
            const uint64_t rbase = slot * args.num_rbf;
            for (uint32_t r = 0; r < args.num_rbf; ++r) {
              args.rbf_out[rbase + r] = 0.0f;
            }
          }
          if (compute_unit) {
            args.unit_vec_out[slot * 3ULL + 0ULL] = 0.0f;
            args.unit_vec_out[slot * 3ULL + 1ULL] = 0.0f;
            args.unit_vec_out[slot * 3ULL + 2ULL] = 0.0f;
          }
        }
      }
    }
  }
  return AFM_EDGE_OK;
}

int32_t edge_attn_fwd_cpu(const AfmEdgeAttnFwdArgsV1& args) noexcept {
  const bool is_bf16 = (args.flags & AFM_EDGE_FLAG_BF16_IO) != 0u;
  const bool has_bias = (args.flags & AFM_EDGE_FLAG_HAS_EDGE_BIAS) != 0u;
  const bool has_mask = (args.flags & AFM_EDGE_FLAG_HAS_MASK) != 0u;
  const float scale = (args.scale > 0.0f) ? args.scale : (1.0f / std::sqrt(static_cast<float>(args.D)));
  const uint64_t HD = static_cast<uint64_t>(args.H) * args.D;
  const uint64_t KH = static_cast<uint64_t>(args.K) * args.H;
  const float neg_inf = -std::numeric_limits<float>::infinity();

  float acc[AFM_EDGE_MAX_D];
  float q_row[AFM_EDGE_MAX_D];

  for (uint32_t b = 0; b < args.B; ++b) {
    const uint64_t q_b_off = static_cast<uint64_t>(b) * args.N_q;
    const uint64_t k_b_off = static_cast<uint64_t>(b) * args.N_k;
    for (uint32_t i = 0; i < args.N_q; ++i) {
      const uint64_t qi = q_b_off + i;
      const uint64_t nbr_row = qi * args.K;
      const uint64_t bias_row = qi * KH;
      for (uint32_t h = 0; h < args.H; ++h) {
        const uint64_t q_off = qi * HD + static_cast<uint64_t>(h) * args.D;
        for (uint32_t d = 0; d < args.D; ++d) {
          q_row[d] = load_elem(args.q, q_off + d, is_bf16);
          acc[d] = 0.0f;
        }
        float m_max = neg_inf;
        float l_sum = 0.0f;
        for (uint32_t m = 0; m < args.K; ++m) {
          const int32_t j = args.nbr_idx[nbr_row + m];
          if (j < 0 || static_cast<uint32_t>(j) >= args.N_k) continue;
          if (has_mask) {
            const float mv = args.nbr_mask[nbr_row + m];
            if (!std::isfinite(mv) || mv <= 0.0f) continue;
          }
          const uint64_t kv_off =
              (k_b_off + static_cast<uint64_t>(j)) * HD + static_cast<uint64_t>(h) * args.D;
          float dot = 0.0f;
          for (uint32_t d = 0; d < args.D; ++d) {
            dot += q_row[d] * load_elem(args.k, kv_off + d, is_bf16);
          }
          float logit = scale * dot;
          if (has_bias) {
            logit += load_elem(args.edge_bias, bias_row + static_cast<uint64_t>(m) * args.H + h, is_bf16);
          }
          if (!std::isfinite(logit)) continue;
          const float new_max = std::fmax(m_max, logit);
          const float corr = std::isfinite(m_max) ? std::exp(m_max - new_max) : 0.0f;
          const float w = std::exp(logit - new_max);
          l_sum = l_sum * corr + w;
          for (uint32_t d = 0; d < args.D; ++d) {
            acc[d] = acc[d] * corr + w * load_elem(args.v, kv_off + d, is_bf16);
          }
          m_max = new_max;
        }

        const uint64_t lse_idx = qi * args.H + h;
        if (l_sum > 0.0f && std::isfinite(l_sum)) {
          const float inv_l = 1.0f / l_sum;
          for (uint32_t d = 0; d < args.D; ++d) {
            store_elem(args.out, q_off + d, acc[d] * inv_l, is_bf16);
          }
          if (args.lse) args.lse[lse_idx] = m_max + std::log(l_sum);
        } else {
          for (uint32_t d = 0; d < args.D; ++d) {
            store_elem(args.out, q_off + d, 0.0f, is_bf16);
          }
          if (args.lse) args.lse[lse_idx] = 0.0f;
        }
      }
    }
  }
  return AFM_EDGE_OK;
}

int32_t edge_attn_bwd_cpu(
    const AfmEdgeAttnBwdArgsV1& args,
    uint64_t dk_f32_off,
    uint64_t dv_f32_off) noexcept {
  const bool is_bf16 = (args.flags & AFM_EDGE_FLAG_BF16_IO) != 0u;
  const bool has_bias = (args.flags & AFM_EDGE_FLAG_HAS_EDGE_BIAS) != 0u;
  const bool has_mask = (args.flags & AFM_EDGE_FLAG_HAS_MASK) != 0u;
  const float scale = (args.scale > 0.0f) ? args.scale : (1.0f / std::sqrt(static_cast<float>(args.D)));
  const uint64_t HD = static_cast<uint64_t>(args.H) * args.D;
  const uint64_t KH = static_cast<uint64_t>(args.K) * args.H;
  const uint64_t bnkhd = static_cast<uint64_t>(args.B) * args.N_k * HD;
  const float neg_inf = -std::numeric_limits<float>::infinity();

  float* dk_f32 = nullptr;
  float* dv_f32 = nullptr;
  if (args.d_k) {
    dk_f32 = is_bf16 ? reinterpret_cast<float*>(static_cast<uint8_t*>(args.scratch) + dk_f32_off)
                     : static_cast<float*>(args.d_k);
    std::fill_n(dk_f32, bnkhd, 0.0f);
  }
  if (args.d_v) {
    dv_f32 = is_bf16 ? reinterpret_cast<float*>(static_cast<uint8_t*>(args.scratch) + dv_f32_off)
                     : static_cast<float*>(args.d_v);
    std::fill_n(dv_f32, bnkhd, 0.0f);
  }

  float q_row[AFM_EDGE_MAX_D];
  float do_row[AFM_EDGE_MAX_D];
  float dq_row[AFM_EDGE_MAX_D];
  float logits[AFM_EDGE_MAX_K];
  float alphas[AFM_EDGE_MAX_K];
  float dalphas[AFM_EDGE_MAX_K];
  int32_t j_cache[AFM_EDGE_MAX_K];

  for (uint32_t b = 0; b < args.B; ++b) {
    const uint64_t q_b_off = static_cast<uint64_t>(b) * args.N_q;
    const uint64_t k_b_off = static_cast<uint64_t>(b) * args.N_k;
    for (uint32_t i = 0; i < args.N_q; ++i) {
      const uint64_t qi = q_b_off + i;
      const uint64_t nbr_row = qi * args.K;
      const uint64_t bias_row = qi * KH;
      for (uint32_t h = 0; h < args.H; ++h) {
        const uint64_t q_off = qi * HD + static_cast<uint64_t>(h) * args.D;
        for (uint32_t d = 0; d < args.D; ++d) {
          q_row[d] = load_elem(args.q, q_off + d, is_bf16);
          do_row[d] = load_elem(args.d_out, q_off + d, is_bf16);
          dq_row[d] = 0.0f;
        }

        float row_max = neg_inf;
        for (uint32_t m = 0; m < args.K; ++m) {
          const int32_t j = args.nbr_idx[nbr_row + m];
          j_cache[m] = -1;
          logits[m] = neg_inf;
          dalphas[m] = 0.0f;
          if (j < 0 || static_cast<uint32_t>(j) >= args.N_k) continue;
          if (has_mask) {
            const float mv = args.nbr_mask[nbr_row + m];
            if (!std::isfinite(mv) || mv <= 0.0f) continue;
          }
          const uint64_t kv_off =
              (k_b_off + static_cast<uint64_t>(j)) * HD + static_cast<uint64_t>(h) * args.D;
          float dot_qk = 0.0f;
          float dot_dov = 0.0f;
          for (uint32_t d = 0; d < args.D; ++d) {
            dot_qk += q_row[d] * load_elem(args.k, kv_off + d, is_bf16);
            dot_dov += do_row[d] * load_elem(args.v, kv_off + d, is_bf16);
          }
          float logit = scale * dot_qk;
          if (has_bias) {
            logit += load_elem(args.edge_bias, bias_row + static_cast<uint64_t>(m) * args.H + h, is_bf16);
          }
          if (!std::isfinite(logit)) continue;
          j_cache[m] = j;
          logits[m] = logit;
          dalphas[m] = dot_dov;
          row_max = std::fmax(row_max, logit);
        }

        if (!std::isfinite(row_max)) {
          if (args.d_q) {
            for (uint32_t d = 0; d < args.D; ++d) store_elem(args.d_q, q_off + d, 0.0f, is_bf16);
          }
          if (has_bias && args.d_edge_bias) {
            for (uint32_t m = 0; m < args.K; ++m) {
              store_elem(args.d_edge_bias, bias_row + static_cast<uint64_t>(m) * args.H + h, 0.0f, is_bf16);
            }
          }
          continue;
        }

        float l_sum = 0.0f;
        for (uint32_t m = 0; m < args.K; ++m) {
          if (j_cache[m] >= 0) {
            const float e = std::exp(logits[m] - row_max);
            alphas[m] = e;
            l_sum += e;
          } else {
            alphas[m] = 0.0f;
          }
        }
        if (!(l_sum > 0.0f && std::isfinite(l_sum))) {
          if (args.d_q) {
            for (uint32_t d = 0; d < args.D; ++d) store_elem(args.d_q, q_off + d, 0.0f, is_bf16);
          }
          if (has_bias && args.d_edge_bias) {
            for (uint32_t m = 0; m < args.K; ++m) {
              store_elem(args.d_edge_bias, bias_row + static_cast<uint64_t>(m) * args.H + h, 0.0f, is_bf16);
            }
          }
          continue;
        }

        const float inv_sum = 1.0f / l_sum;
        float delta = 0.0f;
        for (uint32_t m = 0; m < args.K; ++m) {
          if (j_cache[m] >= 0) {
            const float a = alphas[m] * inv_sum;
            alphas[m] = a;
            delta += a * dalphas[m];
          }
        }

        for (uint32_t m = 0; m < args.K; ++m) {
          const int32_t j = j_cache[m];
          if (j < 0) {
            if (has_bias && args.d_edge_bias) {
              store_elem(args.d_edge_bias, bias_row + static_cast<uint64_t>(m) * args.H + h, 0.0f, is_bf16);
            }
            continue;
          }
          const float a = alphas[m];
          const float d_logit = a * (dalphas[m] - delta);
          if (has_bias && args.d_edge_bias) {
            store_elem(args.d_edge_bias, bias_row + static_cast<uint64_t>(m) * args.H + h, d_logit, is_bf16);
          }
          const float scale_dl = scale * d_logit;
          const uint64_t kv_off =
              (k_b_off + static_cast<uint64_t>(j)) * HD + static_cast<uint64_t>(h) * args.D;
          if (args.d_q) {
            for (uint32_t d = 0; d < args.D; ++d) {
              dq_row[d] += scale_dl * load_elem(args.k, kv_off + d, is_bf16);
            }
          }
          if (dk_f32) {
            for (uint32_t d = 0; d < args.D; ++d) dk_f32[kv_off + d] += scale_dl * q_row[d];
          }
          if (dv_f32) {
            for (uint32_t d = 0; d < args.D; ++d) dv_f32[kv_off + d] += a * do_row[d];
          }
        }

        if (args.d_q) {
          for (uint32_t d = 0; d < args.D; ++d) store_elem(args.d_q, q_off + d, dq_row[d], is_bf16);
        }
      }
    }
  }

  if (is_bf16) {
    if (args.d_k) {
      uint16_t* dst = static_cast<uint16_t*>(args.d_k);
      for (uint64_t idx = 0; idx < bnkhd; ++idx) dst[idx] = f32_to_bf16(dk_f32[idx]);
    }
    if (args.d_v) {
      uint16_t* dst = static_cast<uint16_t*>(args.d_v);
      for (uint64_t idx = 0; idx < bnkhd; ++idx) dst[idx] = f32_to_bf16(dv_f32[idx]);
    }
  }
  return AFM_EDGE_OK;
}

int32_t edge_reduce_fwd_cpu(const AfmEdgeReduceFwdArgsV1& args) noexcept {
  const bool is_bf16 = (args.flags & AFM_EDGE_FLAG_BF16_IO) != 0u;
  const bool has_mask = (args.flags & AFM_EDGE_FLAG_HAS_MASK) != 0u;
  const bool has_ef = (args.flags & AFM_EDGE_FLAG_HAS_EDGE_FEAT) != 0u;
  const bool has_gate = (args.flags & AFM_EDGE_FLAG_HAS_GATE) != 0u;
  const bool gate_sig = (args.flags & AFM_EDGE_FLAG_GATE_SIGMOID) != 0u;
  const bool gate_scalar = (args.flags & kEdgeFlagGateScalar) != 0u;
  const uint64_t KC = static_cast<uint64_t>(args.K) * args.C;
  const float neg_inf = -std::numeric_limits<float>::infinity();

  for (uint32_t b = 0; b < args.B; ++b) {
    const uint64_t q_b_off = static_cast<uint64_t>(b) * args.N_q;
    const uint64_t k_b_off = static_cast<uint64_t>(b) * args.N_k;
    for (uint32_t i = 0; i < args.N_q; ++i) {
      const uint64_t qi = q_b_off + i;
      const uint64_t nbr_row = qi * args.K;
      const uint64_t out_row = qi * args.C;
      const uint64_t edge_row = qi * KC;
      for (uint32_t c = 0; c < args.C; ++c) {
        float acc = (args.reduce_op == AFM_EDGE_REDUCE_MAX) ? neg_inf : 0.0f;
        float weight_sum = 0.0f;
        uint32_t valid_count = 0u;
        int32_t win_m = -1;

        for (uint32_t m = 0; m < args.K; ++m) {
          const int32_t j = args.nbr_idx[nbr_row + m];
          if (j < 0 || static_cast<uint32_t>(j) >= args.N_k) continue;
          float w = 1.0f;
          if (has_mask) {
            w = args.nbr_mask[nbr_row + m];
            if (!std::isfinite(w) || w <= 0.0f) continue;
          }
          const uint64_t src_idx = (k_b_off + static_cast<uint64_t>(j)) * args.C + c;
          const uint64_t edge_idx = edge_row + static_cast<uint64_t>(m) * args.C + c;
          float base = load_elem(args.src_nodes, src_idx, is_bf16);
          if (has_ef) base += load_elem(args.edge_feat, edge_idx, is_bf16);
          float g = 1.0f;
          if (has_gate) {
            const uint64_t g_idx = gate_scalar ? (nbr_row + m) : edge_idx;
            g = load_elem(args.gate, g_idx, is_bf16);
            if (gate_sig) g = sigmoid_f32(g);
          }
          const float msg = base * g;
          if (args.reduce_op == AFM_EDGE_REDUCE_MAX) {
            if (valid_count == 0u || msg > acc) {
              acc = msg;
              win_m = static_cast<int32_t>(m);
            }
          } else {
            acc += msg;
            weight_sum += w;
          }
          ++valid_count;
        }

        float res = 0.0f;
        if (valid_count > 0u) {
          if (args.reduce_op == AFM_EDGE_REDUCE_SUM) {
            res = acc;
          } else if (args.reduce_op == AFM_EDGE_REDUCE_MEAN) {
            const float denom = (weight_sum > 0.0f) ? std::fmax(weight_sum, 1.0f) : 0.0f;
            res = (denom > 0.0f) ? (acc / denom) : 0.0f;
          } else {
            res = acc;
          }
        }
        store_elem(args.out, out_row + c, res, is_bf16);
        if (args.reduce_op == AFM_EDGE_REDUCE_MAX && args.argmax_idx) {
          args.argmax_idx[out_row + c] = (valid_count > 0u) ? win_m : -1;
        }
      }
    }
  }
  return AFM_EDGE_OK;
}

int32_t edge_reduce_bwd_cpu(
    const AfmEdgeReduceBwdArgsV1& args,
    uint64_t dsrc_f32_off) noexcept {
  const bool is_bf16 = (args.flags & AFM_EDGE_FLAG_BF16_IO) != 0u;
  const bool has_mask = (args.flags & AFM_EDGE_FLAG_HAS_MASK) != 0u;
  const bool has_ef = (args.flags & AFM_EDGE_FLAG_HAS_EDGE_FEAT) != 0u;
  const bool has_gate = (args.flags & AFM_EDGE_FLAG_HAS_GATE) != 0u;
  const bool gate_sig = (args.flags & AFM_EDGE_FLAG_GATE_SIGMOID) != 0u;
  const bool gate_scalar = (args.flags & kEdgeFlagGateScalar) != 0u;
  const uint64_t KC = static_cast<uint64_t>(args.K) * args.C;
  const uint64_t bnkc = static_cast<uint64_t>(args.B) * args.N_k * args.C;
  const float neg_inf = -std::numeric_limits<float>::infinity();

  float* dsrc_f32 = nullptr;
  if (args.d_src_nodes) {
    dsrc_f32 = is_bf16
                   ? reinterpret_cast<float*>(static_cast<uint8_t*>(args.scratch) + dsrc_f32_off)
                   : static_cast<float*>(args.d_src_nodes);
    std::fill_n(dsrc_f32, bnkc, 0.0f);
  }

  float dgate_row[AFM_EDGE_MAX_K];
  for (uint32_t b = 0; b < args.B; ++b) {
    const uint64_t q_b_off = static_cast<uint64_t>(b) * args.N_q;
    const uint64_t k_b_off = static_cast<uint64_t>(b) * args.N_k;
    for (uint32_t i = 0; i < args.N_q; ++i) {
      const uint64_t qi = q_b_off + i;
      const uint64_t nbr_row = qi * args.K;
      const uint64_t out_row = qi * args.C;
      const uint64_t edge_row = qi * KC;
      if (has_gate && gate_scalar && args.d_gate) {
        std::fill_n(dgate_row, args.K, 0.0f);
      }
      for (uint32_t c = 0; c < args.C; ++c) {
        const float dout = load_elem(args.d_out, out_row + c, is_bf16);
        float d_msg_scale = 0.0f;
        int32_t win_m = -1;

        if (args.reduce_op == AFM_EDGE_REDUCE_SUM) {
          d_msg_scale = dout;
        } else if (args.reduce_op == AFM_EDGE_REDUCE_MEAN) {
          float weight_sum = 0.0f;
          uint32_t valid_count = 0u;
          for (uint32_t m = 0; m < args.K; ++m) {
            const int32_t j = args.nbr_idx[nbr_row + m];
            if (j < 0 || static_cast<uint32_t>(j) >= args.N_k) continue;
            float w = 1.0f;
            if (has_mask) {
              w = args.nbr_mask[nbr_row + m];
              if (!std::isfinite(w) || w <= 0.0f) continue;
            }
            weight_sum += w;
            ++valid_count;
          }
          if (valid_count > 0u && weight_sum > 0.0f) {
            d_msg_scale = dout / std::fmax(weight_sum, 1.0f);
          }
        } else {
          if (args.argmax_idx) {
            const int32_t am = args.argmax_idx[out_row + c];
            if (am >= 0 && static_cast<uint32_t>(am) < args.K) win_m = am;
          } else {
            float best = neg_inf;
            uint32_t valid_count = 0u;
            for (uint32_t m = 0; m < args.K; ++m) {
              const int32_t j = args.nbr_idx[nbr_row + m];
              if (j < 0 || static_cast<uint32_t>(j) >= args.N_k) continue;
              if (has_mask) {
                const float w = args.nbr_mask[nbr_row + m];
                if (!std::isfinite(w) || w <= 0.0f) continue;
              }
              const uint64_t src_idx = (k_b_off + static_cast<uint64_t>(j)) * args.C + c;
              const uint64_t edge_idx = edge_row + static_cast<uint64_t>(m) * args.C + c;
              float base = load_elem(args.src_nodes, src_idx, is_bf16);
              if (has_ef) base += load_elem(args.edge_feat, edge_idx, is_bf16);
              float g = 1.0f;
              if (has_gate) {
                const uint64_t g_idx = gate_scalar ? (nbr_row + m) : edge_idx;
                g = load_elem(args.gate, g_idx, is_bf16);
                if (gate_sig) g = sigmoid_f32(g);
              }
              const float msg = base * g;
              if (valid_count == 0u || msg > best) {
                best = msg;
                win_m = static_cast<int32_t>(m);
              }
              ++valid_count;
            }
          }
          d_msg_scale = dout;
        }

        for (uint32_t m = 0; m < args.K; ++m) {
          const uint64_t edge_idx = edge_row + static_cast<uint64_t>(m) * args.C + c;
          const int32_t j = args.nbr_idx[nbr_row + m];
          bool active = (j >= 0 && static_cast<uint32_t>(j) < args.N_k);
          if (active && has_mask) {
            const float w = args.nbr_mask[nbr_row + m];
            if (!std::isfinite(w) || w <= 0.0f) active = false;
          }
          if (active && args.reduce_op == AFM_EDGE_REDUCE_MAX &&
              static_cast<int32_t>(m) != win_m) {
            active = false;
          }
          if (!active) {
            if (has_ef && args.d_edge_feat) store_elem(args.d_edge_feat, edge_idx, 0.0f, is_bf16);
            if (has_gate && !gate_scalar && args.d_gate) store_elem(args.d_gate, edge_idx, 0.0f, is_bf16);
            continue;
          }

          const uint64_t src_idx = (k_b_off + static_cast<uint64_t>(j)) * args.C + c;
          float g = 1.0f;
          float d_gate_mult = 0.0f;
          if (has_gate) {
            const uint64_t g_idx = gate_scalar ? (nbr_row + m) : edge_idx;
            const float raw_g = load_elem(args.gate, g_idx, is_bf16);
            if (gate_sig) {
              g = sigmoid_f32(raw_g);
              d_gate_mult = g * (1.0f - g);
            } else {
              g = raw_g;
              d_gate_mult = 1.0f;
            }
          }
          const float d_base = d_msg_scale * g;
          if (dsrc_f32) dsrc_f32[src_idx] += d_base;
          if (has_ef && args.d_edge_feat) store_elem(args.d_edge_feat, edge_idx, d_base, is_bf16);
          if (has_gate && args.d_gate) {
            float base = load_elem(args.src_nodes, src_idx, is_bf16);
            if (has_ef) base += load_elem(args.edge_feat, edge_idx, is_bf16);
            const float dg = d_msg_scale * base * d_gate_mult;
            if (gate_scalar) {
              dgate_row[m] += dg;
            } else {
              store_elem(args.d_gate, edge_idx, dg, is_bf16);
            }
          }
        }
      }
      if (has_gate && gate_scalar && args.d_gate) {
        for (uint32_t m = 0; m < args.K; ++m) {
          store_elem(args.d_gate, nbr_row + m, dgate_row[m], is_bf16);
        }
      }
    }
  }

  if (is_bf16 && args.d_src_nodes) {
    uint16_t* dst = static_cast<uint16_t*>(args.d_src_nodes);
    for (uint64_t idx = 0; idx < bnkc; ++idx) dst[idx] = f32_to_bf16(dsrc_f32[idx]);
  }
  return AFM_EDGE_OK;
}

#endif  // !AFM_EDGE_HAS_CUDA

}  // namespace

int32_t edge_compute_scratch_bytes(
    const AfmEdgeQueryArgsV1& args,
    uint64_t* out_bytes) noexcept {
  if (!out_bytes || args.struct_bytes != sizeof(AfmEdgeQueryArgsV1) || args._pad0 != 0u) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  *out_bytes = 0ULL;

  switch (args.op_kind) {
    case AFM_EDGE_OP_KNN:
      if ((args.flags & ~AFM_EDGE_KNN_VALID_MASK) != 0u ||
          !valid_dims_common(args.B, args.N_q, args.N_k, args.K)) {
        return AFM_EDGE_ERR_INVALID_ARG;
      }
      *out_bytes = 0ULL;
      return AFM_EDGE_OK;

    case AFM_EDGE_OP_ATTN_FWD:
      if (!valid_attn_flags(args.flags) ||
          !valid_attn_dims(args.B, args.N_q, args.N_k, args.K, args.H, args.D_or_C)) {
        return AFM_EDGE_ERR_INVALID_ARG;
      }
      *out_bytes = 0ULL;
      return AFM_EDGE_OK;

    case AFM_EDGE_OP_ATTN_BWD:
      if (!valid_attn_flags(args.flags) ||
          !valid_attn_dims(args.B, args.N_q, args.N_k, args.K, args.H, args.D_or_C)) {
        return AFM_EDGE_ERR_INVALID_ARG;
      }
      return compute_attn_bwd_scratch_layout(
          args.B, args.N_k, args.H, args.D_or_C,
          (args.flags & AFM_EDGE_FLAG_BF16_IO) != 0u,
          true, true, nullptr, nullptr, out_bytes);

    case AFM_EDGE_OP_REDUCE_FWD:
      if (!valid_reduce_flags(args.flags) ||
          !valid_reduce_dims(args.B, args.N_q, args.N_k, args.K, args.D_or_C)) {
        return AFM_EDGE_ERR_INVALID_ARG;
      }
      *out_bytes = 0ULL;
      return AFM_EDGE_OK;

    case AFM_EDGE_OP_REDUCE_BWD:
      if (!valid_reduce_flags(args.flags) ||
          !valid_reduce_dims(args.B, args.N_q, args.N_k, args.K, args.D_or_C)) {
        return AFM_EDGE_ERR_INVALID_ARG;
      }
      return compute_reduce_bwd_scratch_layout(
          args.B, args.N_k, args.D_or_C,
          (args.flags & AFM_EDGE_FLAG_BF16_IO) != 0u,
          true, nullptr, out_bytes);

    default:
      return AFM_EDGE_ERR_UNSUPPORTED;
  }
}

}  // namespace ariax_formers::sparse_edge

extern "C" {

AFM_EDGE_EXPORT uint32_t afm_edge_api_version(void) {
  return AFM_EDGE_API_VERSION;
}

AFM_EDGE_EXPORT int32_t afm_edge_query_sizes(
    const AfmEdgeQueryArgsV1* args,
    AfmEdgeSizesV1* sizes_out) {
  if (!args || !sizes_out || sizes_out->struct_bytes != sizeof(AfmEdgeSizesV1)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  uint64_t bytes = 0ULL;
  const int32_t rc = ariax_formers::sparse_edge::edge_compute_scratch_bytes(*args, &bytes);
  if (rc != AFM_EDGE_OK) return rc;
  sizes_out->_pad0 = 0u;
  sizes_out->scratch_bytes = bytes;
  return AFM_EDGE_OK;
}

AFM_EDGE_EXPORT int32_t afm_edge_knn_build(
    const AfmEdgeKnnArgsV1* args,
    void* stream) {
  using namespace ariax_formers::sparse_edge;
  if (!args || args->struct_bytes != sizeof(AfmEdgeKnnArgsV1) || args->_pad0 != 0u) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if ((args->flags & ~AFM_EDGE_KNN_VALID_MASK) != 0u) return AFM_EDGE_ERR_INVALID_ARG;
  if (!valid_dims_common(args->B, args->N_q, args->N_k, args->K)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (args->num_rbf > AFM_EDGE_MAX_RBF) return AFM_EDGE_ERR_INVALID_ARG;
  if (!std::isfinite(args->rbf_min) || !std::isfinite(args->rbf_max) ||
      !std::isfinite(args->rbf_sigma) || !std::isfinite(args->eps) || args->eps < 0.0f) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  const bool compute_rbf =
      ((args->flags & AFM_EDGE_KNN_COMPUTE_RBF) != 0u) && (args->num_rbf > 0u);
  const bool compute_unit = (args->flags & AFM_EDGE_KNN_COMPUTE_UNIT) != 0u;
  if (compute_rbf) {
    if (args->rbf_max < args->rbf_min) return AFM_EDGE_ERR_INVALID_ARG;
    if (args->rbf_sigma <= 0.0f && args->rbf_max <= args->rbf_min) {
      return AFM_EDGE_ERR_INVALID_ARG;
    }
    if (!args->rbf_out) return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (!args->coords_q || !args->coords_k || !args->nbr_idx || !args->nbr_dist || !args->nbr_mask) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (compute_unit && !args->unit_vec_out) return AFM_EDGE_ERR_INVALID_ARG;

  uint64_t bq = 0ULL, bk = 0ULL, bqk = 0ULL, cq_b = 0ULL, ck_b = 0ULL;
  uint64_t rbf_b = 0ULL, unit_b = 0ULL;
  if (!checked_mul(args->B, args->N_q, &bq) ||
      !checked_mul(args->B, args->N_k, &bk) ||
      !checked_mul(bq, args->K, &bqk) ||
      !mul3(bq, 3ULL, 4ULL, &cq_b) ||
      !mul3(bk, 3ULL, 4ULL, &ck_b) ||
      !mul3(bqk, args->num_rbf, 4ULL, &rbf_b) ||
      !mul3(bqk, 3ULL, 4ULL, &unit_b)) {
    return AFM_EDGE_ERR_OOM;
  }
  uint64_t mq_b = 0ULL, mk_b = 0ULL, bqk4 = 0ULL;
  if (!checked_mul(bq, 4ULL, &mq_b) ||
      !checked_mul(bk, 4ULL, &mk_b) ||
      !checked_mul(bqk, 4ULL, &bqk4)) {
    return AFM_EDGE_ERR_OOM;
  }
  if (!check_disjoint_ranges(
          {
              {args->nbr_idx, bqk4},
              {args->nbr_dist, bqk4},
              {args->nbr_mask, bqk4},
              {compute_rbf ? args->rbf_out : nullptr, compute_rbf ? rbf_b : 0ULL},
              {compute_unit ? args->unit_vec_out : nullptr, compute_unit ? unit_b : 0ULL},
          },
          {
              {args->coords_q, cq_b},
              {args->coords_k, ck_b},
              {args->mask_q, args->mask_q ? mq_b : 0ULL},
              {args->mask_k, args->mask_k ? mk_b : 0ULL},
          })) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }

#if AFM_EDGE_HAS_CUDA
  return edge_knn_build_cuda(args, stream);
#else
  (void)stream;
  return edge_knn_build_cpu(*args);
#endif
}

AFM_EDGE_EXPORT int32_t afm_edge_attn_fwd(
    const AfmEdgeAttnFwdArgsV1* args,
    void* stream) {
  using namespace ariax_formers::sparse_edge;
  if (!args || args->struct_bytes != sizeof(AfmEdgeAttnFwdArgsV1) || args->_pad0 != 0u) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (!valid_attn_flags(args->flags) ||
      !valid_attn_dims(args->B, args->N_q, args->N_k, args->K, args->H, args->D) ||
      !valid_scale(args->scale)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  const bool is_bf16 = (args->flags & AFM_EDGE_FLAG_BF16_IO) != 0u;
  const bool has_bias = (args->flags & AFM_EDGE_FLAG_HAS_EDGE_BIAS) != 0u;
  const bool has_mask = (args->flags & AFM_EDGE_FLAG_HAS_MASK) != 0u;
  if (!args->q || !args->k || !args->v || !args->nbr_idx || !args->out) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (has_bias ? !args->edge_bias : (args->edge_bias != nullptr)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (has_mask ? !args->nbr_mask : (args->nbr_mask != nullptr)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }

  const uint64_t elem_b = is_bf16 ? 2ULL : 4ULL;
  uint64_t q_b = 0ULL, kv_b = 0ULL, idx_b = 0ULL, bias_b = 0ULL, lse_b = 0ULL;
  if (!mul5(args->B, args->N_q, args->H, args->D, elem_b, &q_b) ||
      !mul5(args->B, args->N_k, args->H, args->D, elem_b, &kv_b) ||
      !mul4(args->B, args->N_q, args->K, 4ULL, &idx_b) ||
      !mul5(args->B, args->N_q, args->K, args->H, elem_b, &bias_b) ||
      !mul4(args->B, args->N_q, args->H, 4ULL, &lse_b)) {
    return AFM_EDGE_ERR_OOM;
  }
  if (!check_disjoint_ranges(
          {
              {args->out, q_b},
              {args->lse, args->lse ? lse_b : 0ULL},
          },
          {
              {args->q, q_b},
              {args->k, kv_b},
              {args->v, kv_b},
              {args->nbr_idx, idx_b},
              {has_bias ? args->edge_bias : nullptr, has_bias ? bias_b : 0ULL},
              {has_mask ? args->nbr_mask : nullptr, has_mask ? idx_b : 0ULL},
          })) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }

#if AFM_EDGE_HAS_CUDA
  return edge_attn_fwd_cuda(args, stream);
#else
  (void)stream;
  return edge_attn_fwd_cpu(*args);
#endif
}

AFM_EDGE_EXPORT int32_t afm_edge_attn_bwd(
    const AfmEdgeAttnBwdArgsV1* args,
    void* stream) {
  using namespace ariax_formers::sparse_edge;
  if (!args || args->struct_bytes != sizeof(AfmEdgeAttnBwdArgsV1) || args->_pad0 != 0u) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (!valid_attn_flags(args->flags) ||
      !valid_attn_dims(args->B, args->N_q, args->N_k, args->K, args->H, args->D) ||
      !valid_scale(args->scale)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  const bool is_bf16 = (args->flags & AFM_EDGE_FLAG_BF16_IO) != 0u;
  const bool has_bias = (args->flags & AFM_EDGE_FLAG_HAS_EDGE_BIAS) != 0u;
  const bool has_mask = (args->flags & AFM_EDGE_FLAG_HAS_MASK) != 0u;
  if (!args->d_out || !args->q || !args->k || !args->v || !args->nbr_idx) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (has_bias ? !args->edge_bias : (args->edge_bias != nullptr || args->d_edge_bias != nullptr)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (has_mask ? !args->nbr_mask : (args->nbr_mask != nullptr)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (!args->d_q && !args->d_k && !args->d_v && !args->d_edge_bias) {
    return AFM_EDGE_OK;
  }

  uint64_t dk_off = 0ULL, dv_off = 0ULL, req_scratch = 0ULL;
  const int32_t src_rc = compute_attn_bwd_scratch_layout(
      args->B, args->N_k, args->H, args->D,
      is_bf16, args->d_k != nullptr, args->d_v != nullptr,
      &dk_off, &dv_off, &req_scratch);
  if (src_rc != AFM_EDGE_OK) return src_rc;
  if (req_scratch > 0ULL) {
    if (!ptr_aligned(args->scratch, alignof(float)) || args->scratch_bytes < req_scratch) {
      return AFM_EDGE_ERR_OOM;
    }
  }

  const uint64_t elem_b = is_bf16 ? 2ULL : 4ULL;
  uint64_t q_b = 0ULL, kv_b = 0ULL, idx_b = 0ULL, bias_b = 0ULL, lse_b = 0ULL;
  if (!mul5(args->B, args->N_q, args->H, args->D, elem_b, &q_b) ||
      !mul5(args->B, args->N_k, args->H, args->D, elem_b, &kv_b) ||
      !mul4(args->B, args->N_q, args->K, 4ULL, &idx_b) ||
      !mul5(args->B, args->N_q, args->K, args->H, elem_b, &bias_b) ||
      !mul4(args->B, args->N_q, args->H, 4ULL, &lse_b)) {
    return AFM_EDGE_ERR_OOM;
  }
  if (!check_disjoint_ranges(
          {
              {args->d_q, args->d_q ? q_b : 0ULL},
              {args->d_k, args->d_k ? kv_b : 0ULL},
              {args->d_v, args->d_v ? kv_b : 0ULL},
              {args->d_edge_bias, args->d_edge_bias ? bias_b : 0ULL},
              {req_scratch > 0ULL ? args->scratch : nullptr, req_scratch},
          },
          {
              {args->d_out, q_b},
              {args->q, q_b},
              {args->k, kv_b},
              {args->v, kv_b},
              {args->nbr_idx, idx_b},
              {has_bias ? args->edge_bias : nullptr, has_bias ? bias_b : 0ULL},
              {has_mask ? args->nbr_mask : nullptr, has_mask ? idx_b : 0ULL},
              {args->lse, args->lse ? lse_b : 0ULL},
          })) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }

#if AFM_EDGE_HAS_CUDA
  return edge_attn_bwd_cuda(args, dk_off, dv_off, stream);
#else
  (void)stream;
  return edge_attn_bwd_cpu(*args, dk_off, dv_off);
#endif
}

AFM_EDGE_EXPORT int32_t afm_edge_message_reduce_fwd(
    const AfmEdgeReduceFwdArgsV1* args,
    void* stream) {
  using namespace ariax_formers::sparse_edge;
  if (!args || args->struct_bytes != sizeof(AfmEdgeReduceFwdArgsV1)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (!valid_reduce_flags(args->flags) ||
      args->reduce_op > AFM_EDGE_REDUCE_MAX ||
      !valid_reduce_dims(args->B, args->N_q, args->N_k, args->K, args->C)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  const bool is_bf16 = (args->flags & AFM_EDGE_FLAG_BF16_IO) != 0u;
  const bool has_mask = (args->flags & AFM_EDGE_FLAG_HAS_MASK) != 0u;
  const bool has_ef = (args->flags & AFM_EDGE_FLAG_HAS_EDGE_FEAT) != 0u;
  const bool has_gate = (args->flags & AFM_EDGE_FLAG_HAS_GATE) != 0u;
  const bool gate_scalar = (args->flags & kEdgeFlagGateScalar) != 0u;
  if (!args->src_nodes || !args->nbr_idx || !args->out) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (has_ef ? !args->edge_feat : (args->edge_feat != nullptr)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (has_gate ? !args->gate : (args->gate != nullptr)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (has_mask ? !args->nbr_mask : (args->nbr_mask != nullptr)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (args->reduce_op != AFM_EDGE_REDUCE_MAX && args->argmax_idx != nullptr) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }

  const uint64_t elem_b = is_bf16 ? 2ULL : 4ULL;
  uint64_t src_b = 0ULL, out_b = 0ULL, idx_b = 0ULL, edge_b = 0ULL, gate_b = 0ULL, argmax_b = 0ULL;
  if (!mul4(args->B, args->N_k, args->C, elem_b, &src_b) ||
      !mul4(args->B, args->N_q, args->C, elem_b, &out_b) ||
      !mul4(args->B, args->N_q, args->K, 4ULL, &idx_b) ||
      !mul5(args->B, args->N_q, args->K, args->C, elem_b, &edge_b) ||
      !mul4(args->B, args->N_q, args->K, elem_b, &gate_b) ||
      !mul4(args->B, args->N_q, args->C, 4ULL, &argmax_b)) {
    return AFM_EDGE_ERR_OOM;
  }
  const uint64_t eff_gate_b = gate_scalar ? gate_b : edge_b;
  if (!check_disjoint_ranges(
          {
              {args->out, out_b},
              {args->argmax_idx, args->argmax_idx ? argmax_b : 0ULL},
          },
          {
              {args->src_nodes, src_b},
              {args->nbr_idx, idx_b},
              {has_ef ? args->edge_feat : nullptr, has_ef ? edge_b : 0ULL},
              {has_gate ? args->gate : nullptr, has_gate ? eff_gate_b : 0ULL},
              {has_mask ? args->nbr_mask : nullptr, has_mask ? idx_b : 0ULL},
          })) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }

#if AFM_EDGE_HAS_CUDA
  return edge_reduce_fwd_cuda(args, stream);
#else
  (void)stream;
  return edge_reduce_fwd_cpu(*args);
#endif
}

AFM_EDGE_EXPORT int32_t afm_edge_message_reduce_bwd(
    const AfmEdgeReduceBwdArgsV1* args,
    void* stream) {
  using namespace ariax_formers::sparse_edge;
  if (!args || args->struct_bytes != sizeof(AfmEdgeReduceBwdArgsV1)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (!valid_reduce_flags(args->flags) ||
      args->reduce_op > AFM_EDGE_REDUCE_MAX ||
      !valid_reduce_dims(args->B, args->N_q, args->N_k, args->K, args->C)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  const bool is_bf16 = (args->flags & AFM_EDGE_FLAG_BF16_IO) != 0u;
  const bool has_mask = (args->flags & AFM_EDGE_FLAG_HAS_MASK) != 0u;
  const bool has_ef = (args->flags & AFM_EDGE_FLAG_HAS_EDGE_FEAT) != 0u;
  const bool has_gate = (args->flags & AFM_EDGE_FLAG_HAS_GATE) != 0u;
  const bool gate_scalar = (args->flags & kEdgeFlagGateScalar) != 0u;
  const bool need_recompute_max =
      (args->reduce_op == AFM_EDGE_REDUCE_MAX) && (args->argmax_idx == nullptr);
  const bool need_base = (args->d_gate != nullptr) || need_recompute_max;

  if (!args->d_out || !args->nbr_idx) return AFM_EDGE_ERR_INVALID_ARG;
  if (args->reduce_op != AFM_EDGE_REDUCE_MAX && args->argmax_idx != nullptr) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (need_base && !args->src_nodes) return AFM_EDGE_ERR_INVALID_ARG;
  if (!has_ef && (args->edge_feat != nullptr || args->d_edge_feat != nullptr)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (has_ef && need_base && !args->edge_feat) return AFM_EDGE_ERR_INVALID_ARG;
  if (!has_gate && (args->gate != nullptr || args->d_gate != nullptr)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (has_gate && !args->gate) return AFM_EDGE_ERR_INVALID_ARG;
  if (has_mask ? !args->nbr_mask : (args->nbr_mask != nullptr)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  if (!args->d_src_nodes && !args->d_edge_feat && !args->d_gate) {
    return AFM_EDGE_OK;
  }

  uint64_t dsrc_off = 0ULL, req_scratch = 0ULL;
  const int32_t src_rc = compute_reduce_bwd_scratch_layout(
      args->B, args->N_k, args->C, is_bf16, args->d_src_nodes != nullptr,
      &dsrc_off, &req_scratch);
  if (src_rc != AFM_EDGE_OK) return src_rc;
  if (req_scratch > 0ULL) {
    if (!ptr_aligned(args->scratch, alignof(float)) || args->scratch_bytes < req_scratch) {
      return AFM_EDGE_ERR_OOM;
    }
  }

  const uint64_t elem_b = is_bf16 ? 2ULL : 4ULL;
  uint64_t src_b = 0ULL, out_b = 0ULL, idx_b = 0ULL, edge_b = 0ULL, gate_b = 0ULL, argmax_b = 0ULL;
  if (!mul4(args->B, args->N_k, args->C, elem_b, &src_b) ||
      !mul4(args->B, args->N_q, args->C, elem_b, &out_b) ||
      !mul4(args->B, args->N_q, args->K, 4ULL, &idx_b) ||
      !mul5(args->B, args->N_q, args->K, args->C, elem_b, &edge_b) ||
      !mul4(args->B, args->N_q, args->K, elem_b, &gate_b) ||
      !mul4(args->B, args->N_q, args->C, 4ULL, &argmax_b)) {
    return AFM_EDGE_ERR_OOM;
  }
  const uint64_t eff_gate_b = gate_scalar ? gate_b : edge_b;
  if (!check_disjoint_ranges(
          {
              {args->d_src_nodes, args->d_src_nodes ? src_b : 0ULL},
              {args->d_edge_feat, args->d_edge_feat ? edge_b : 0ULL},
              {args->d_gate, args->d_gate ? eff_gate_b : 0ULL},
              {req_scratch > 0ULL ? args->scratch : nullptr, req_scratch},
          },
          {
              {args->d_out, out_b},
              {args->src_nodes, args->src_nodes ? src_b : 0ULL},
              {args->nbr_idx, idx_b},
              {has_ef && args->edge_feat ? args->edge_feat : nullptr, (has_ef && args->edge_feat) ? edge_b : 0ULL},
              {has_gate ? args->gate : nullptr, has_gate ? eff_gate_b : 0ULL},
              {has_mask ? args->nbr_mask : nullptr, has_mask ? idx_b : 0ULL},
              {args->argmax_idx, args->argmax_idx ? argmax_b : 0ULL},
          })) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }

#if AFM_EDGE_HAS_CUDA
  return edge_reduce_bwd_cuda(args, dsrc_off, stream);
#else
  (void)stream;
  return edge_reduce_bwd_cpu(*args, dsrc_off);
#endif
}

AFM_EDGE_EXPORT int32_t afm_edge_message_reduce_fwd_ex(
    const AfmEdgeReduceFwdArgsV1* args,
    uint32_t gate_channels,
    void* stream) {
  using namespace ariax_formers::sparse_edge;
  if (!args || args->struct_bytes != sizeof(AfmEdgeReduceFwdArgsV1)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  AfmEdgeReduceFwdArgsV1 adj = *args;
  const bool has_gate = (adj.flags & AFM_EDGE_FLAG_HAS_GATE) != 0u;
  if (!has_gate) {
    if (gate_channels != 0u) return AFM_EDGE_ERR_INVALID_ARG;
    adj.flags &= ~kEdgeFlagGateScalar;
  } else if (gate_channels == 1u) {
    adj.flags |= kEdgeFlagGateScalar;
  } else if (gate_channels == adj.C) {
    adj.flags &= ~kEdgeFlagGateScalar;
  } else {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  return afm_edge_message_reduce_fwd(&adj, stream);
}

AFM_EDGE_EXPORT int32_t afm_edge_message_reduce_bwd_ex(
    const AfmEdgeReduceBwdArgsV1* args,
    uint32_t gate_channels,
    void* stream) {
  using namespace ariax_formers::sparse_edge;
  if (!args || args->struct_bytes != sizeof(AfmEdgeReduceBwdArgsV1)) {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  AfmEdgeReduceBwdArgsV1 adj = *args;
  const bool has_gate = (adj.flags & AFM_EDGE_FLAG_HAS_GATE) != 0u;
  if (!has_gate) {
    if (gate_channels != 0u) return AFM_EDGE_ERR_INVALID_ARG;
    adj.flags &= ~kEdgeFlagGateScalar;
  } else if (gate_channels == 1u) {
    adj.flags |= kEdgeFlagGateScalar;
  } else if (gate_channels == adj.C) {
    adj.flags &= ~kEdgeFlagGateScalar;
  } else {
    return AFM_EDGE_ERR_INVALID_ARG;
  }
  return afm_edge_message_reduce_bwd(&adj, stream);
}

}  // extern "C"
