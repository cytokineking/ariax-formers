// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Host C++20 parameterized Flash-IPA (F+B) engine & C-ABI exports.
// Validates configs, computes overflow-checked 256B-aligned O(N) workspace
// layouts, verifies non-aliasing writable ranges, and dispatches either to
// fused deterministic CUDA kernels (AFM_IPA_HAS_CUDA=1) or to the exact
// strict-IEEE-FP32 host reference implementation (AFM_IPA_HAS_CUDA=0).
//
// ZERO XLA, JAX, PyTorch, pybind11, or CUDA headers permitted.

#include "ipa_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <type_traits>
#include <vector>

#if !defined(AFM_IPA_HAS_CUDA)
#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
#define AFM_IPA_HAS_CUDA 1
#else
#define AFM_IPA_HAS_CUDA 0
#endif
#endif

static_assert(std::is_standard_layout_v<AfmIpaConfigV1>);
static_assert(std::is_standard_layout_v<AfmIpaSizesV1>);
static_assert(std::is_standard_layout_v<AfmIpaFwdArgsV1>);
static_assert(std::is_standard_layout_v<AfmIpaBwdArgsV1>);

namespace ariax_formers::ipa {
namespace {

inline bool is_valid_arch(uint32_t arch_id) noexcept {
  return arch_id == 0u || arch_id == 80u || arch_id == 86u || arch_id == 89u ||
         arch_id == 90u || arch_id == 100u || arch_id == 120u;
}

inline bool is_zero_u32_array(const uint32_t* p, size_t n) noexcept {
  for (size_t i = 0; i < n; ++i) {
    if (p[i] != 0u) return false;
  }
  return true;
}

inline bool is_zero_u64_array(const uint64_t* p, size_t n) noexcept {
  for (size_t i = 0; i < n; ++i) {
    if (p[i] != 0ULL) return false;
  }
  return true;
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

inline bool alloc_ws_slice(uint64_t* cur, uint64_t bytes, uint64_t* out_off) noexcept {
  if (bytes == 0ULL) {
    *out_off = 0ULL;
    return true;
  }
  uint64_t aligned = 0ULL;
  if (!ipa_checked_align_up(*cur, AFM_IPA_ALIGN, &aligned)) return false;
  uint64_t next = 0ULL;
  if (!ipa_checked_add(aligned, bytes, &next)) return false;
  uint64_t next_aligned = 0ULL;
  if (!ipa_checked_align_up(next, AFM_IPA_ALIGN, &next_aligned)) return false;
  *out_off = aligned;
  *cur = next_aligned;
  return true;
}

inline bool mul_elems_bytes(
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, uint64_t elem_bytes,
    uint64_t* out_bytes) noexcept {
  uint64_t t = 0ULL;
  return ipa_checked_mul(d0, d1, &t) && ipa_checked_mul(t, d2, &t) &&
         ipa_checked_mul(t, d3, &t) && ipa_checked_mul(t, elem_bytes, out_bytes);
}

#if !AFM_IPA_HAS_CUDA

inline float bf16_to_f32(uint16_t bits) noexcept {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

inline uint16_t f32_to_bf16_rne(float x) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float load_io(const void* base, size_t idx, bool bf16) noexcept {
  if (bf16) {
    return bf16_to_f32(static_cast<const uint16_t*>(base)[idx]);
  }
  return static_cast<const float*>(base)[idx];
}

inline void store_io(void* base, size_t idx, float val, bool bf16) noexcept {
  if (bf16) {
    static_cast<uint16_t*>(base)[idx] = f32_to_bf16_rne(val);
  } else {
    static_cast<float*>(base)[idx] = val;
  }
}

inline float softplus_f32(float x) noexcept {
  return std::fmax(x, 0.0f) + std::log1pf(std::exp(-std::fabs(x)));
}

inline float sigmoid_f32(float x) noexcept {
  if (x >= 0.0f) {
    return 1.0f / (1.0f + std::exp(-x));
  }
  const float e = std::exp(x);
  return e / (1.0f + e);
}

inline void rot_apply(const float* r, const float* v, float out[3]) noexcept {
  out[0] = r[0] * v[0] + r[1] * v[1] + r[2] * v[2];
  out[1] = r[3] * v[0] + r[4] * v[1] + r[5] * v[2];
  out[2] = r[6] * v[0] + r[7] * v[1] + r[8] * v[2];
}

inline void rot_apply_t(const float* r, const float* v, float out[3]) noexcept {
  out[0] = r[0] * v[0] + r[3] * v[1] + r[6] * v[2];
  out[1] = r[1] * v[0] + r[4] * v[1] + r[7] * v[2];
  out[2] = r[2] * v[0] + r[5] * v[1] + r[8] * v[2];
}

inline bool mask_active(const float* mask, size_t b, size_t i, size_t N, bool has_mask) noexcept {
  if (!has_mask) return true;
  const float m = mask[b * N + i];
  return std::isfinite(m) && (m > 0.0f);
}

inline float* ws_f32(void* ws, uint64_t off) noexcept {
  return reinterpret_cast<float*>(static_cast<uint8_t*>(ws) + off);
}

int32_t ipa_fwd_cpu_ref(
    const AfmIpaFwdArgsV1* args,
    const IpaWorkspaceLayout& layout,
    const IpaResolvedScales& scales) noexcept {
  const AfmIpaConfigV1& cfg = args->cfg;
  const size_t B = cfg.B;
  const size_t N = cfg.N;
  const size_t H = cfg.H;
  const size_t Ch = cfg.C_h;
  const size_t Nqp = cfg.N_qp;
  const size_t Nvp = cfg.N_vp;
  const size_t Cz = cfg.C_z;
  const size_t qp3 = Nqp * 3u;
  const size_t vp3 = Nvp * 3u;
  const bool has_bias = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_VAL) != 0u && Cz > 0u;
  const bool has_mask = (cfg.flags & AFM_IPA_FLAG_HAS_MASK) != 0u;
  const bool raw_hw = (cfg.flags & AFM_IPA_FLAG_RAW_HEAD_W) != 0u;
  const bool bf16 = (cfg.flags & AFM_IPA_FLAG_BF16_IO) != 0u;

  float* q_g = (Nqp > 0u) ? ws_f32(args->ws, layout.q_pts_g_off) : nullptr;
  float* k_g = (Nqp > 0u) ? ws_f32(args->ws, layout.k_pts_g_off) : nullptr;
  float* v_g = (Nvp > 0u) ? ws_f32(args->ws, layout.v_pts_g_off) : nullptr;

  // Stage 1: O(N) global frame transformation of 3D points.
  for (size_t b = 0; b < B; ++b) {
    for (size_t i = 0; i < N; ++i) {
      const bool ok = mask_active(args->mask, b, i, N, has_mask);
      const float* R = (Nqp > 0u || Nvp > 0u) ? (args->rot + (b * N + i) * 9u) : nullptr;
      const float* T = (Nqp > 0u || Nvp > 0u) ? (args->trans + (b * N + i) * 3u) : nullptr;
      for (size_t h = 0; h < H; ++h) {
        const size_t g_base_q = ((b * H + h) * N + i) * qp3;
        const size_t l_base_q = ((b * N + i) * H + h) * qp3;
        for (size_t p = 0; p < Nqp; ++p) {
          float* qd = q_g + g_base_q + p * 3u;
          float* kd = k_g + g_base_q + p * 3u;
          if (!ok) {
            qd[0] = qd[1] = qd[2] = 0.0f;
            kd[0] = kd[1] = kd[2] = 0.0f;
          } else {
            float qo[3], ko[3];
            rot_apply(R, args->q_pts + l_base_q + p * 3u, qo);
            rot_apply(R, args->k_pts + l_base_q + p * 3u, ko);
            qd[0] = qo[0] + T[0]; qd[1] = qo[1] + T[1]; qd[2] = qo[2] + T[2];
            kd[0] = ko[0] + T[0]; kd[1] = ko[1] + T[1]; kd[2] = ko[2] + T[2];
          }
        }
        const size_t g_base_v = ((b * H + h) * N + i) * vp3;
        const size_t l_base_v = ((b * N + i) * H + h) * vp3;
        for (size_t p = 0; p < Nvp; ++p) {
          float* vd = v_g + g_base_v + p * 3u;
          if (!ok) {
            vd[0] = vd[1] = vd[2] = 0.0f;
          } else {
            float vo[3];
            rot_apply(R, args->v_pts + l_base_v + p * 3u, vo);
            vd[0] = vo[0] + T[0]; vd[1] = vo[1] + T[1]; vd[2] = vo[2] + T[2];
          }
        }
      }
    }
  }

  // Stage 2: Online-softmax Flash-IPA forward (strict FP32 accumulation).
  std::vector<float> acc_s(Ch, 0.0f);
  std::vector<float> acc_p(vp3, 0.0f);
  std::vector<float> acc_z(has_z ? Cz : 0u, 0.0f);
  std::vector<float> logits(N, -std::numeric_limits<float>::infinity());

  for (size_t b = 0; b < B; ++b) {
    for (size_t h = 0; h < H; ++h) {
      const float gamma_h = (Nqp > 0u)
                                ? (raw_hw ? softplus_f32(args->head_weights[h])
                                          : args->head_weights[h])
                                : 0.0f;
      const float pt_factor = 0.5f * scales.point * gamma_h;
      for (size_t i = 0; i < N; ++i) {
        const bool i_ok = mask_active(args->mask, b, i, N, has_mask);
        const size_t s_row_i = ((b * N + i) * H + h) * Ch;
        const size_t qg_row_i = ((b * H + h) * N + i) * qp3;
        const size_t vp_row_i = ((b * N + i) * H + h) * vp3;
        const size_t vn_row_i = ((b * N + i) * H + h) * Nvp;
        const size_t z_out_i = ((b * N + i) * H + h) * Cz;

        float m_run = -std::numeric_limits<float>::infinity();
        float l_run = 0.0f;
        std::fill(acc_s.begin(), acc_s.end(), 0.0f);
        std::fill(acc_p.begin(), acc_p.end(), 0.0f);
        std::fill(acc_z.begin(), acc_z.end(), 0.0f);

        if (i_ok) {
          for (size_t j = 0; j < N; ++j) {
            if (!mask_active(args->mask, b, j, N, has_mask)) {
              logits[j] = -std::numeric_limits<float>::infinity();
              continue;
            }
            const size_t s_row_j = ((b * N + j) * H + h) * Ch;
            float dot_s = 0.0f;
            for (size_t c = 0; c < Ch; ++c) {
              dot_s = std::fma(load_io(args->q_scalar, s_row_i + c, bf16),
                               load_io(args->k_scalar, s_row_j + c, bf16),
                               dot_s);
            }
            float logit = scales.scalar * dot_s;
            if (Nqp > 0u) {
              const size_t kg_row_j = ((b * H + h) * N + j) * qp3;
              float dist2 = 0.0f;
              for (size_t d = 0; d < qp3; ++d) {
                const float diff = q_g[qg_row_i + d] - k_g[kg_row_j + d];
                dist2 = std::fma(diff, diff, dist2);
              }
              logit = std::fma(-pt_factor, dist2, logit);
            }
            if (has_bias) {
              const float b_ij = load_io(args->pair_bias, ((b * N + i) * N + j) * H + h, bf16);
              logit = std::fma(scales.pair, b_ij, logit);
            }
            if (!std::isfinite(logit)) {
              logits[j] = -std::numeric_limits<float>::infinity();
              continue;
            }
            logits[j] = logit;
            if (logit > m_run) m_run = logit;
          }

          if (std::isfinite(m_run)) {
            for (size_t j = 0; j < N; ++j) {
              if (!mask_active(args->mask, b, j, N, has_mask) || !std::isfinite(logits[j])) continue;
              const float p = std::exp(logits[j] - m_run);
              l_run += p;
              if (p == 0.0f) continue;
              const size_t s_row_j = ((b * N + j) * H + h) * Ch;
              for (size_t c = 0; c < Ch; ++c) {
                acc_s[c] = std::fma(p, load_io(args->v_scalar, s_row_j + c, bf16), acc_s[c]);
              }
              if (Nvp > 0u) {
                const size_t vg_row_j = ((b * H + h) * N + j) * vp3;
                for (size_t d = 0; d < vp3; ++d) {
                  acc_p[d] = std::fma(p, v_g[vg_row_j + d], acc_p[d]);
                }
              }
              if (has_z) {
                const size_t z_row = ((b * N + i) * N + j) * Cz;
                for (size_t c = 0; c < Cz; ++c) {
                  acc_z[c] = std::fma(p, load_io(args->z, z_row + c, bf16), acc_z[c]);
                }
              }
            }
          }
        }

        const bool active = i_ok && std::isfinite(m_run) && (l_run > 0.0f);
        if (args->lse) {
          args->lse[(b * H + h) * N + i] =
              active ? (m_run + std::log(l_run)) : -std::numeric_limits<float>::infinity();
        }
        const float inv_l = active ? (1.0f / l_run) : 0.0f;
        for (size_t c = 0; c < Ch; ++c) {
          store_io(args->out_scalar, s_row_i + c, active ? (acc_s[c] * inv_l) : 0.0f, bf16);
        }
        if (has_z && args->out_pair) {
          for (size_t c = 0; c < Cz; ++c) {
            store_io(args->out_pair, z_out_i + c, active ? (acc_z[c] * inv_l) : 0.0f, bf16);
          }
        }
        if (Nvp > 0u) {
          const float* R = args->rot + (b * N + i) * 9u;
          const float* T = args->trans + (b * N + i) * 3u;
          for (size_t p = 0; p < Nvp; ++p) {
            if (active) {
              const float diff[3] = {
                  acc_p[p * 3u + 0u] * inv_l - T[0],
                  acc_p[p * 3u + 1u] * inv_l - T[1],
                  acc_p[p * 3u + 2u] * inv_l - T[2]};
              float ol[3];
              rot_apply_t(R, diff, ol);
              if (args->out_pts_local) {
                float* dst = args->out_pts_local + vp_row_i + p * 3u;
                dst[0] = ol[0]; dst[1] = ol[1]; dst[2] = ol[2];
              }
              if (args->out_pts_norm) {
                const float n2 = ol[0] * ol[0] + ol[1] * ol[1] + ol[2] * ol[2] + cfg.eps;
                args->out_pts_norm[vn_row_i + p] = std::sqrt(n2);
              }
            } else {
              if (args->out_pts_local) {
                float* dst = args->out_pts_local + vp_row_i + p * 3u;
                dst[0] = dst[1] = dst[2] = 0.0f;
              }
              if (args->out_pts_norm) {
                args->out_pts_norm[vn_row_i + p] = 0.0f;
              }
            }
          }
        }
      }
    }
  }
  return AFM_IPA_OK;
}

int32_t ipa_bwd_cpu_ref(
    const AfmIpaBwdArgsV1* args,
    const IpaWorkspaceLayout& layout,
    const IpaResolvedScales& scales) noexcept {
  const AfmIpaConfigV1& cfg = args->cfg;
  const size_t B = cfg.B;
  const size_t N = cfg.N;
  const size_t H = cfg.H;
  const size_t Ch = cfg.C_h;
  const size_t Nqp = cfg.N_qp;
  const size_t Nvp = cfg.N_vp;
  const size_t Cz = cfg.C_z;
  const size_t qp3 = Nqp * 3u;
  const size_t vp3 = Nvp * 3u;
  const bool has_bias = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_VAL) != 0u && Cz > 0u;
  const bool has_mask = (cfg.flags & AFM_IPA_FLAG_HAS_MASK) != 0u;
  const bool raw_hw = (cfg.flags & AFM_IPA_FLAG_RAW_HEAD_W) != 0u;
  const bool bf16 = (cfg.flags & AFM_IPA_FLAG_BF16_IO) != 0u;
  const bool need_gg = (Nvp > 0u) && (args->d_out_pts_local != nullptr ||
                                      args->d_out_pts_norm != nullptr);
  const bool need_dqg = (Nqp > 0u) && (args->d_q_pts != nullptr || args->d_rot != nullptr ||
                                       args->d_trans != nullptr);
  const bool need_dkg = (Nqp > 0u) && (args->d_k_pts != nullptr || args->d_rot != nullptr ||
                                       args->d_trans != nullptr);
  const bool need_dvg = need_gg && (args->d_v_pts != nullptr || args->d_rot != nullptr ||
                                    args->d_trans != nullptr);

  float* q_g = (Nqp > 0u) ? ws_f32(args->ws, layout.bwd_q_pts_g_off) : nullptr;
  float* k_g = (Nqp > 0u) ? ws_f32(args->ws, layout.bwd_k_pts_g_off) : nullptr;
  float* v_g = (Nvp > 0u) ? ws_f32(args->ws, layout.bwd_v_pts_g_off) : nullptr;
  float* g_g = (Nvp > 0u) ? ws_f32(args->ws, layout.bwd_g_g_off) : nullptr;
  float* o_g = (Nvp > 0u) ? ws_f32(args->ws, layout.bwd_o_g_off) : nullptr;
  float* d_i_buf = ws_f32(args->ws, layout.bwd_d_i_off);
  float* d_q_g = (Nqp > 0u) ? ws_f32(args->ws, layout.bwd_d_q_g_off) : nullptr;
  float* d_k_g = (Nqp > 0u) ? ws_f32(args->ws, layout.bwd_d_k_g_off) : nullptr;
  float* d_v_g = (Nvp > 0u) ? ws_f32(args->ws, layout.bwd_d_v_g_off) : nullptr;

  // Stage 1: Global point pre-transform + g_g = R_i @ g_l.
  for (size_t b = 0; b < B; ++b) {
    for (size_t i = 0; i < N; ++i) {
      const bool ok = mask_active(args->mask, b, i, N, has_mask);
      const float* R = (Nqp > 0u || Nvp > 0u) ? (args->rot + (b * N + i) * 9u) : nullptr;
      const float* T = (Nqp > 0u || Nvp > 0u) ? (args->trans + (b * N + i) * 3u) : nullptr;
      for (size_t h = 0; h < H; ++h) {
        const size_t gq = ((b * H + h) * N + i) * qp3;
        const size_t lq = ((b * N + i) * H + h) * qp3;
        for (size_t p = 0; p < Nqp; ++p) {
          float* qd = q_g + gq + p * 3u;
          float* kd = k_g + gq + p * 3u;
          if (!ok) {
            qd[0] = qd[1] = qd[2] = 0.0f;
            kd[0] = kd[1] = kd[2] = 0.0f;
          } else {
            float qo[3], ko[3];
            rot_apply(R, args->q_pts + lq + p * 3u, qo);
            rot_apply(R, args->k_pts + lq + p * 3u, ko);
            qd[0] = qo[0] + T[0]; qd[1] = qo[1] + T[1]; qd[2] = qo[2] + T[2];
            kd[0] = ko[0] + T[0]; kd[1] = ko[1] + T[1]; kd[2] = ko[2] + T[2];
          }
        }
        const size_t gv = ((b * H + h) * N + i) * vp3;
        const size_t lv = ((b * N + i) * H + h) * vp3;
        const size_t ln = ((b * N + i) * H + h) * Nvp;
        const bool lse_ok = ok && std::isfinite(args->lse[(b * H + h) * N + i]);
        for (size_t p = 0; p < Nvp; ++p) {
          float* vd = v_g + gv + p * 3u;
          float* ggd = g_g + gv + p * 3u;
          if (!ok) {
            vd[0] = vd[1] = vd[2] = 0.0f;
          } else {
            float vo[3];
            rot_apply(R, args->v_pts + lv + p * 3u, vo);
            vd[0] = vo[0] + T[0]; vd[1] = vo[1] + T[1]; vd[2] = vo[2] + T[2];
          }
          if (!need_gg || !lse_ok) {
            ggd[0] = ggd[1] = ggd[2] = 0.0f;
          } else {
            const float* ol = args->out_pts_local + lv + p * 3u;
            const float* dol = args->d_out_pts_local ? (args->d_out_pts_local + lv + p * 3u) : nullptr;
            float norm_scale = 0.0f;
            if (args->d_out_pts_norm) {
              const float on = args->out_pts_norm
                                   ? args->out_pts_norm[ln + p]
                                   : std::sqrt(ol[0] * ol[0] + ol[1] * ol[1] + ol[2] * ol[2] + cfg.eps);
              if (on > 0.0f) norm_scale = args->d_out_pts_norm[ln + p] / on;
            }
            const float gl[3] = {
                (dol ? dol[0] : 0.0f) + norm_scale * ol[0],
                (dol ? dol[1] : 0.0f) + norm_scale * ol[1],
                (dol ? dol[2] : 0.0f) + norm_scale * ol[2]};
            rot_apply(R, gl, ggd);
          }
        }
      }
    }
  }

  // Zero accumulator outputs before deterministic traversal.
  if (d_q_g) std::fill(d_q_g, d_q_g + B * H * N * qp3, 0.0f);
  if (d_k_g) std::fill(d_k_g, d_k_g + B * H * N * qp3, 0.0f);
  if (d_v_g) std::fill(d_v_g, d_v_g + B * H * N * vp3, 0.0f);

  std::vector<float> dqs_acc(Ch, 0.0f);
  std::vector<float> dks_acc(B * H * N * Ch, 0.0f);
  std::vector<float> dvs_acc(B * H * N * Ch, 0.0f);
  std::vector<float> d_gamma(H, 0.0f);
  std::vector<float> p_row(N, 0.0f);
  std::vector<float> logits_row(N, -std::numeric_limits<float>::infinity());
  std::vector<float> dist2_row(N, 0.0f);

  auto compute_logit = [&](size_t b, size_t h, size_t i, size_t j, float pt_factor,
                           float* out_dist2) noexcept -> float {
    const size_t s_i = ((b * N + i) * H + h) * Ch;
    const size_t s_j = ((b * N + j) * H + h) * Ch;
    float dot_s = 0.0f;
    for (size_t c = 0; c < Ch; ++c) {
      dot_s = std::fma(load_io(args->q_scalar, s_i + c, bf16),
                       load_io(args->k_scalar, s_j + c, bf16),
                       dot_s);
    }
    float logit = scales.scalar * dot_s;
    float d2 = 0.0f;
    if (Nqp > 0u) {
      const size_t qg_i = ((b * H + h) * N + i) * qp3;
      const size_t kg_j = ((b * H + h) * N + j) * qp3;
      for (size_t d = 0; d < qp3; ++d) {
        const float diff = q_g[qg_i + d] - k_g[kg_j + d];
        d2 = std::fma(diff, diff, d2);
      }
      logit = std::fma(-pt_factor, d2, logit);
    }
    if (has_bias) {
      const float b_ij = load_io(args->pair_bias, ((b * N + i) * N + j) * H + h, bf16);
      logit = std::fma(scales.pair, b_ij, logit);
    }
    if (out_dist2) *out_dist2 = d2;
    return logit;
  };

  // Stage 2: Exact O_g (for arbitrary 3x3 rot) and D_i, then row-wise & col-wise grads.
  // Outer loop order (b, i, h) accumulates d_z[b, i, :, :] in strict IEEE-FP32
  // across heads before rounding once on store (matching ipa_bwd_dz_kernel).
  std::vector<float> dz_row((has_z && args->d_z) ? (N * Cz) : 0u, 0.0f);

  for (size_t b = 0; b < B; ++b) {
    for (size_t i = 0; i < N; ++i) {
      const bool i_ok = mask_active(args->mask, b, i, N, has_mask);
      if (has_z && args->d_z) {
        std::fill(dz_row.begin(), dz_row.end(), 0.0f);
      }
      for (size_t h = 0; h < H; ++h) {
        const float gamma_h = (Nqp > 0u)
                                  ? (raw_hw ? softplus_f32(args->head_weights[h])
                                            : args->head_weights[h])
                                  : 0.0f;
        const float pt_factor = 0.5f * scales.point * gamma_h;
        const float lse_i = args->lse[(b * H + h) * N + i];
        const bool row_active = i_ok && std::isfinite(lse_i);
        const size_t s_i = ((b * N + i) * H + h) * Ch;
        const size_t qg_i = ((b * H + h) * N + i) * qp3;
        const size_t gv_i = ((b * H + h) * N + i) * vp3;
        const size_t z_out_i = ((b * N + i) * H + h) * Cz;

        if (!row_active) {
          d_i_buf[(b * H + h) * N + i] = 0.0f;
          if (o_g) {
            for (size_t d = 0; d < vp3; ++d) o_g[gv_i + d] = 0.0f;
          }
          if (args->d_q_scalar) {
            for (size_t c = 0; c < Ch; ++c) store_io(args->d_q_scalar, s_i + c, 0.0f, bf16);
          }
          if (has_bias && args->d_pair_bias) {
            for (size_t j = 0; j < N; ++j) {
              store_io(args->d_pair_bias, ((b * N + i) * N + j) * H + h, 0.0f, bf16);
            }
          }
          continue;
        }

        // Recompute exact P[i, :] via row_max + l_sum (never exp(a - lse), which drops log(2)
        // when logits are extreme such as -1e9f and doubles dV/dZ/O_g/D_i).
        if (o_g) {
          for (size_t d = 0; d < vp3; ++d) o_g[gv_i + d] = 0.0f;
        }
        float row_max = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < N; ++j) {
          if (!mask_active(args->mask, b, j, N, has_mask)) {
            logits_row[j] = -std::numeric_limits<float>::infinity();
            p_row[j] = 0.0f;
            dist2_row[j] = 0.0f;
            continue;
          }
          float d2 = 0.0f;
          const float a = compute_logit(b, h, i, j, pt_factor, &d2);
          if (!std::isfinite(a)) {
            logits_row[j] = -std::numeric_limits<float>::infinity();
            p_row[j] = 0.0f;
            dist2_row[j] = 0.0f;
            continue;
          }
          logits_row[j] = a;
          dist2_row[j] = d2;
          if (a > row_max) row_max = a;
        }
        float l_sum = 0.0f;
        if (std::isfinite(row_max)) {
          for (size_t j = 0; j < N; ++j) {
            if (!std::isfinite(logits_row[j])) {
              p_row[j] = 0.0f;
              continue;
            }
            const float e = std::exp(logits_row[j] - row_max);
            p_row[j] = e;
            l_sum += e;
          }
        }
        if (!(std::isfinite(row_max) && l_sum > 0.0f && std::isfinite(l_sum))) {
          d_i_buf[(b * H + h) * N + i] = 0.0f;
          if (args->d_q_scalar) {
            for (size_t c = 0; c < Ch; ++c) store_io(args->d_q_scalar, s_i + c, 0.0f, bf16);
          }
          if (has_bias && args->d_pair_bias) {
            for (size_t j = 0; j < N; ++j) {
              store_io(args->d_pair_bias, ((b * N + i) * N + j) * H + h, 0.0f, bf16);
            }
          }
          continue;
        }
        const float inv_l = 1.0f / l_sum;
        for (size_t j = 0; j < N; ++j) {
          const float p = p_row[j] * inv_l;
          p_row[j] = p;
          if (p == 0.0f) continue;
          if (need_gg && o_g) {
            const size_t gv_j = ((b * H + h) * N + j) * vp3;
            for (size_t d = 0; d < vp3; ++d) {
              o_g[gv_i + d] = std::fma(p, v_g[gv_j + d], o_g[gv_i + d]);
            }
          }
        }

        float D_i = 0.0f;
        if (args->d_out_scalar) {
          for (size_t c = 0; c < Ch; ++c) {
            D_i = std::fma(load_io(args->d_out_scalar, s_i + c, bf16),
                           load_io(args->out_scalar, s_i + c, bf16),
                           D_i);
          }
        }
        if (need_gg && o_g) {
          for (size_t d = 0; d < vp3; ++d) {
            D_i = std::fma(g_g[gv_i + d], o_g[gv_i + d], D_i);
          }
        }
        if (has_z && args->d_out_pair) {
          for (size_t c = 0; c < Cz; ++c) {
            D_i = std::fma(load_io(args->d_out_pair, z_out_i + c, bf16),
                           load_io(args->out_pair, z_out_i + c, bf16),
                           D_i);
          }
        }
        d_i_buf[(b * H + h) * N + i] = D_i;

        std::fill(dqs_acc.begin(), dqs_acc.end(), 0.0f);
        for (size_t j = 0; j < N; ++j) {
          const float p = p_row[j];
          if (!mask_active(args->mask, b, j, N, has_mask) || p == 0.0f || !std::isfinite(p)) {
            if (has_bias && args->d_pair_bias) {
              store_io(args->d_pair_bias, ((b * N + i) * N + j) * H + h, 0.0f, bf16);
            }
            continue;
          }
          const size_t s_j = ((b * N + j) * H + h) * Ch;
          const size_t gv_j = ((b * H + h) * N + j) * vp3;
          float dP = 0.0f;
          if (args->d_out_scalar) {
            for (size_t c = 0; c < Ch; ++c) {
              dP = std::fma(load_io(args->d_out_scalar, s_i + c, bf16),
                            load_io(args->v_scalar, s_j + c, bf16),
                            dP);
            }
          }
          if (need_gg) {
            for (size_t d = 0; d < vp3; ++d) {
              dP = std::fma(g_g[gv_i + d], v_g[gv_j + d], dP);
            }
          }
          if (has_z && args->d_out_pair) {
            const size_t z_row = ((b * N + i) * N + j) * Cz;
            for (size_t c = 0; c < Cz; ++c) {
              dP = std::fma(load_io(args->d_out_pair, z_out_i + c, bf16),
                            load_io(args->z, z_row + c, bf16),
                            dP);
            }
          }
          const float dA = p * (dP - D_i);
          if (args->d_q_scalar) {
            const float sc_da = scales.scalar * dA;
            for (size_t c = 0; c < Ch; ++c) {
              dqs_acc[c] = std::fma(sc_da, load_io(args->k_scalar, s_j + c, bf16), dqs_acc[c]);
            }
          }
          if (args->d_k_scalar) {
            const float sc_da = scales.scalar * dA;
            float* dst = dks_acc.data() + ((b * H + h) * N + j) * Ch;
            for (size_t c = 0; c < Ch; ++c) {
              dst[c] = std::fma(sc_da, load_io(args->q_scalar, s_i + c, bf16), dst[c]);
            }
          }
          if (args->d_v_scalar && args->d_out_scalar) {
            float* dst = dvs_acc.data() + ((b * H + h) * N + j) * Ch;
            for (size_t c = 0; c < Ch; ++c) {
              dst[c] = std::fma(p, load_io(args->d_out_scalar, s_i + c, bf16), dst[c]);
            }
          }
          if (has_bias && args->d_pair_bias) {
            store_io(args->d_pair_bias, ((b * N + i) * N + j) * H + h, scales.pair * dA, bf16);
          }
          if (has_z && args->d_z && args->d_out_pair) {
            float* dz_j = dz_row.data() + j * Cz;
            for (size_t c = 0; c < Cz; ++c) {
              dz_j[c] = std::fma(p, load_io(args->d_out_pair, z_out_i + c, bf16), dz_j[c]);
            }
          }
          if (Nqp > 0u) {
            const float coeff = -scales.point * gamma_h * dA;
            const size_t kg_j = ((b * H + h) * N + j) * qp3;
            for (size_t d = 0; d < qp3; ++d) {
              const float diff = q_g[qg_i + d] - k_g[kg_j + d];
              if (need_dqg) d_q_g[qg_i + d] = std::fma(coeff, diff, d_q_g[qg_i + d]);
              if (need_dkg) d_k_g[kg_j + d] = std::fma(-coeff, diff, d_k_g[kg_j + d]);
            }
            d_gamma[h] = std::fma(-0.5f * scales.point * dist2_row[j], dA, d_gamma[h]);
          }
          if (need_dvg) {
            for (size_t d = 0; d < vp3; ++d) {
              d_v_g[gv_j + d] = std::fma(p, g_g[gv_i + d], d_v_g[gv_j + d]);
            }
          }
        }
        if (args->d_q_scalar) {
          for (size_t c = 0; c < Ch; ++c) {
            store_io(args->d_q_scalar, s_i + c, dqs_acc[c], bf16);
          }
        }
      }
      if (has_z && args->d_z) {
        const size_t dz_base = (b * N + i) * N * Cz;
        for (size_t idx = 0; idx < N * Cz; ++idx) {
          store_io(args->d_z, dz_base + idx, dz_row[idx], bf16);
        }
      }
    }
  }

  // Write BF16/FP32 d_k_scalar and d_v_scalar from FP32 accumulators.
  if (args->d_k_scalar || args->d_v_scalar) {
    for (size_t b = 0; b < B; ++b) {
      for (size_t j = 0; j < N; ++j) {
        for (size_t h = 0; h < H; ++h) {
          const size_t dst = ((b * N + j) * H + h) * Ch;
          const size_t src = ((b * H + h) * N + j) * Ch;
          for (size_t c = 0; c < Ch; ++c) {
            if (args->d_k_scalar) store_io(args->d_k_scalar, dst + c, dks_acc[src + c], bf16);
            if (args->d_v_scalar) store_io(args->d_v_scalar, dst + c, dvs_acc[src + c], bf16);
          }
        }
      }
    }
  }

  if (args->d_head_weights) {
    for (size_t h = 0; h < H; ++h) {
      if (Nqp == 0u) {
        args->d_head_weights[h] = 0.0f;
      } else {
        args->d_head_weights[h] =
            raw_hw ? (d_gamma[h] * sigmoid_f32(args->head_weights[h])) : d_gamma[h];
      }
    }
  }

  // Stage 3: Pull back global point grads to local point grads, d_rot, and d_trans.
  if (args->d_q_pts || args->d_k_pts || args->d_v_pts || args->d_rot || args->d_trans) {
    for (size_t b = 0; b < B; ++b) {
      for (size_t i = 0; i < N; ++i) {
        const bool ok = mask_active(args->mask, b, i, N, has_mask);
        float dR[9] = {0.0f};
        float dT[3] = {0.0f};
        const float* R = (Nqp > 0u || Nvp > 0u) ? (args->rot + (b * N + i) * 9u) : nullptr;
        const float* T = (Nqp > 0u || Nvp > 0u) ? (args->trans + (b * N + i) * 3u) : nullptr;

        for (size_t h = 0; h < H; ++h) {
          const size_t lq = ((b * N + i) * H + h) * qp3;
          const size_t gq = ((b * H + h) * N + i) * qp3;
          const size_t lv = ((b * N + i) * H + h) * vp3;
          const size_t gv = ((b * H + h) * N + i) * vp3;
          const size_t ln = ((b * N + i) * H + h) * Nvp;
          const bool lse_ok = ok && std::isfinite(args->lse[(b * H + h) * N + i]);

          if (ok && need_gg && (args->d_rot || args->d_trans) && lse_ok) {
            for (size_t p = 0; p < Nvp; ++p) {
              const float* ol = args->out_pts_local + lv + p * 3u;
              const float* dol = args->d_out_pts_local ? (args->d_out_pts_local + lv + p * 3u) : nullptr;
              float norm_scale = 0.0f;
              if (args->d_out_pts_norm) {
                const float on = args->out_pts_norm
                                     ? args->out_pts_norm[ln + p]
                                     : std::sqrt(ol[0] * ol[0] + ol[1] * ol[1] + ol[2] * ol[2] + cfg.eps);
                if (on > 0.0f) norm_scale = args->d_out_pts_norm[ln + p] / on;
              }
              const float gl[3] = {
                  (dol ? dol[0] : 0.0f) + norm_scale * ol[0],
                  (dol ? dol[1] : 0.0f) + norm_scale * ol[1],
                  (dol ? dol[2] : 0.0f) + norm_scale * ol[2]};
              const float* ogp = o_g + gv + p * 3u;
              const float* ggp = g_g + gv + p * 3u;
              const float u[3] = {ogp[0] - T[0], ogp[1] - T[1], ogp[2] - T[2]};
              for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                  dR[r * 3 + c] = std::fma(u[r], gl[c], dR[r * 3 + c]);
                }
                dT[r] -= ggp[r];
              }
            }
          }

          for (size_t p = 0; p < Nqp; ++p) {
            if (!ok) {
              if (args->d_q_pts) {
                float* dq = args->d_q_pts + lq + p * 3u;
                dq[0] = dq[1] = dq[2] = 0.0f;
              }
              if (args->d_k_pts) {
                float* dk = args->d_k_pts + lq + p * 3u;
                dk[0] = dk[1] = dk[2] = 0.0f;
              }
              continue;
            }
            if (need_dqg) {
              const float* dg = d_q_g + gq + p * 3u;
              const float* lp = args->q_pts + lq + p * 3u;
              if (args->d_q_pts) rot_apply_t(R, dg, args->d_q_pts + lq + p * 3u);
              for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                  dR[r * 3 + c] = std::fma(dg[r], lp[c], dR[r * 3 + c]);
                }
                dT[r] += dg[r];
              }
            }
            if (need_dkg) {
              const float* dg = d_k_g + gq + p * 3u;
              const float* lp = args->k_pts + lq + p * 3u;
              if (args->d_k_pts) rot_apply_t(R, dg, args->d_k_pts + lq + p * 3u);
              for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                  dR[r * 3 + c] = std::fma(dg[r], lp[c], dR[r * 3 + c]);
                }
                dT[r] += dg[r];
              }
            }
          }

          for (size_t p = 0; p < Nvp; ++p) {
            if (!ok || !need_dvg) {
              if (args->d_v_pts) {
                float* dv = args->d_v_pts + lv + p * 3u;
                dv[0] = dv[1] = dv[2] = 0.0f;
              }
              continue;
            }
            const float* dg = d_v_g + gv + p * 3u;
            const float* lp = args->v_pts + lv + p * 3u;
            if (args->d_v_pts) rot_apply_t(R, dg, args->d_v_pts + lv + p * 3u);
            for (int r = 0; r < 3; ++r) {
              for (int c = 0; c < 3; ++c) {
                dR[r * 3 + c] = std::fma(dg[r], lp[c], dR[r * 3 + c]);
              }
              dT[r] += dg[r];
            }
          }
        }

        if (args->d_rot) {
          float* dst = args->d_rot + (b * N + i) * 9u;
          for (int k = 0; k < 9; ++k) dst[k] = dR[k];
        }
        if (args->d_trans) {
          float* dst = args->d_trans + (b * N + i) * 3u;
          for (int k = 0; k < 3; ++k) dst[k] = dT[k];
        }
      }
    }
  }

  return AFM_IPA_OK;
}

#endif  // !AFM_IPA_HAS_CUDA

}  // namespace

int32_t ipa_validate_config(const AfmIpaConfigV1& cfg) noexcept {
  if (cfg.struct_bytes != sizeof(AfmIpaConfigV1)) return AFM_IPA_ERR_INVALID_ARG;
  if (!is_zero_u32_array(cfg.reserved, 4)) return AFM_IPA_ERR_INVALID_ARG;
  if ((cfg.flags & ~AFM_IPA_FLAG_VALID_MASK) != 0u) return AFM_IPA_ERR_INVALID_ARG;
  if (!is_valid_arch(cfg.arch_id)) return AFM_IPA_ERR_UNSUPPORTED;
  if (cfg.B == 0u || cfg.N == 0u || cfg.H == 0u || cfg.C_h == 0u) return AFM_IPA_ERR_INVALID_ARG;
  if (cfg.N > AFM_IPA_MAX_N || cfg.H > AFM_IPA_MAX_H || cfg.C_h > AFM_IPA_MAX_CH ||
      cfg.N_qp > AFM_IPA_MAX_NQP || cfg.N_vp > AFM_IPA_MAX_NVP || cfg.C_z > AFM_IPA_MAX_CZ) {
    return AFM_IPA_ERR_UNSUPPORTED;
  }
  const bool has_z_flag = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_VAL) != 0u;
  if (has_z_flag && cfg.C_z == 0u) return AFM_IPA_ERR_INVALID_ARG;
  if (!has_z_flag && cfg.C_z != 0u) return AFM_IPA_ERR_INVALID_ARG;
  if (!std::isfinite(cfg.logit_scale_scalar) || cfg.logit_scale_scalar < 0.0f ||
      !std::isfinite(cfg.logit_scale_point) || cfg.logit_scale_point < 0.0f ||
      !std::isfinite(cfg.logit_scale_pair) || cfg.logit_scale_pair < 0.0f ||
      !std::isfinite(cfg.eps) || cfg.eps < 0.0f) {
    return AFM_IPA_ERR_INVALID_ARG;
  }
  return AFM_IPA_OK;
}

int32_t ipa_compute_workspace_layout(
    const AfmIpaConfigV1& cfg,
    IpaWorkspaceLayout* out_layout) noexcept {
  if (!out_layout) return AFM_IPA_ERR_INVALID_ARG;
  const int32_t vst = ipa_validate_config(cfg);
  if (vst != AFM_IPA_OK) return vst;

  IpaWorkspaceLayout lay{};
  uint64_t qp3 = 0ULL;
  uint64_t vp3 = 0ULL;
  if (!ipa_checked_mul(cfg.N_qp, 3ULL, &qp3) || !ipa_checked_mul(cfg.N_vp, 3ULL, &vp3)) {
    return AFM_IPA_ERR_OOM;
  }

  // Verify public tensor sizes do not overflow uint64_t.
  uint64_t tmp = 0ULL;
  if (!mul_elems_bytes(cfg.B, cfg.N, cfg.H, cfg.C_h, 4ULL, &tmp) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.N, cfg.H, 4ULL, &tmp) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.N, cfg.C_z, 4ULL, &tmp)) {
    return AFM_IPA_ERR_OOM;
  }

  uint64_t q_bytes = 0ULL;
  uint64_t v_bytes = 0ULL;
  uint64_t d_i_bytes = 0ULL;
  uint64_t hw_part_bytes = 0ULL;
  if (!mul_elems_bytes(cfg.B, cfg.H, cfg.N, qp3, 4ULL, &q_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.H, cfg.N, vp3, 4ULL, &v_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.H, cfg.N, 1ULL, 4ULL, &d_i_bytes)) {
    return AFM_IPA_ERR_OOM;
  }
  lay.grid_i = (cfg.N + kIpaRowTile - 1u) / kIpaRowTile;
  if (cfg.N_qp > 0u &&
      !mul_elems_bytes(cfg.B, cfg.H, lay.grid_i, 1ULL, 4ULL, &hw_part_bytes)) {
    return AFM_IPA_ERR_OOM;
  }

  uint64_t fcur = 0ULL;
  if (!alloc_ws_slice(&fcur, q_bytes, &lay.q_pts_g_off) ||
      !alloc_ws_slice(&fcur, q_bytes, &lay.k_pts_g_off) ||
      !alloc_ws_slice(&fcur, v_bytes, &lay.v_pts_g_off)) {
    return AFM_IPA_ERR_OOM;
  }
  lay.fwd_ws_bytes = fcur;

  uint64_t bcur = 0ULL;
  if (!alloc_ws_slice(&bcur, q_bytes, &lay.bwd_q_pts_g_off) ||
      !alloc_ws_slice(&bcur, q_bytes, &lay.bwd_k_pts_g_off) ||
      !alloc_ws_slice(&bcur, v_bytes, &lay.bwd_v_pts_g_off) ||
      !alloc_ws_slice(&bcur, v_bytes, &lay.bwd_g_g_off) ||
      !alloc_ws_slice(&bcur, v_bytes, &lay.bwd_o_g_off) ||
      !alloc_ws_slice(&bcur, d_i_bytes, &lay.bwd_d_i_off) ||
      !alloc_ws_slice(&bcur, q_bytes, &lay.bwd_d_q_g_off) ||
      !alloc_ws_slice(&bcur, q_bytes, &lay.bwd_d_k_g_off) ||
      !alloc_ws_slice(&bcur, v_bytes, &lay.bwd_d_v_g_off) ||
      !alloc_ws_slice(&bcur, hw_part_bytes, &lay.bwd_d_hw_part_off)) {
    return AFM_IPA_ERR_OOM;
  }
  lay.bwd_ws_bytes = bcur;

  *out_layout = lay;
  return AFM_IPA_OK;
}

int32_t ipa_fwd_dispatch(const AfmIpaFwdArgsV1* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmIpaFwdArgsV1)) return AFM_IPA_ERR_INVALID_ARG;
  if (!is_zero_u64_array(args->reserved, 2)) return AFM_IPA_ERR_INVALID_ARG;
  IpaWorkspaceLayout layout{};
  const int32_t lst = ipa_compute_workspace_layout(args->cfg, &layout);
  if (lst != AFM_IPA_OK) return lst;

  const AfmIpaConfigV1& cfg = args->cfg;
  const bool has_bias = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_VAL) != 0u;
  const bool has_mask = (cfg.flags & AFM_IPA_FLAG_HAS_MASK) != 0u;
  const bool bf16 = (cfg.flags & AFM_IPA_FLAG_BF16_IO) != 0u;
  const uint64_t io_elem = bf16 ? 2ULL : 4ULL;

  if (!args->q_scalar || !args->k_scalar || !args->v_scalar || !args->out_scalar) {
    return AFM_IPA_ERR_INVALID_ARG;
  }
  if (cfg.N_qp > 0u && (!args->q_pts || !args->k_pts || !args->head_weights)) {
    return AFM_IPA_ERR_INVALID_ARG;
  }
  if (cfg.N_vp > 0u && !args->v_pts) return AFM_IPA_ERR_INVALID_ARG;
  if ((cfg.N_qp > 0u || cfg.N_vp > 0u) && (!args->rot || !args->trans)) {
    return AFM_IPA_ERR_INVALID_ARG;
  }
  if (has_bias && !args->pair_bias) return AFM_IPA_ERR_INVALID_ARG;
  if (has_z && (!args->z || !args->out_pair)) return AFM_IPA_ERR_INVALID_ARG;
  if (has_mask && !args->mask) return AFM_IPA_ERR_INVALID_ARG;
  if (layout.fwd_ws_bytes > 0ULL) {
    if (!args->ws) return AFM_IPA_ERR_INVALID_ARG;
    if (args->ws_bytes < layout.fwd_ws_bytes) return AFM_IPA_ERR_OOM;
#if AFM_IPA_HAS_CUDA
    if (!ptr_aligned(args->ws, AFM_IPA_ALIGN)) return AFM_IPA_ERR_INVALID_ARG;
#else
    if (!ptr_aligned(args->ws, alignof(float))) return AFM_IPA_ERR_INVALID_ARG;
#endif
  }

  uint64_t s_bytes = 0ULL, qp_bytes = 0ULL, vp_bytes = 0ULL, vn_bytes = 0ULL;
  uint64_t rot_bytes = 0ULL, tr_bytes = 0ULL, hw_bytes = 0ULL, bias_bytes = 0ULL;
  uint64_t z_bytes = 0ULL, oz_bytes = 0ULL, mask_bytes = 0ULL, lse_bytes = 0ULL;
  if (!mul_elems_bytes(cfg.B, cfg.N, cfg.H, cfg.C_h, io_elem, &s_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.H, static_cast<uint64_t>(cfg.N_qp) * 3ULL, 4ULL, &qp_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.H, static_cast<uint64_t>(cfg.N_vp) * 3ULL, 4ULL, &vp_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.H, cfg.N_vp, 4ULL, &vn_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, 9ULL, 1ULL, 4ULL, &rot_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, 3ULL, 1ULL, 4ULL, &tr_bytes) ||
      !mul_elems_bytes(cfg.H, 1ULL, 1ULL, 1ULL, 4ULL, &hw_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.N, has_bias ? cfg.H : 0u, io_elem, &bias_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.N, has_z ? cfg.C_z : 0u, io_elem, &z_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.H, has_z ? cfg.C_z : 0u, io_elem, &oz_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, 1ULL, 1ULL, has_mask ? 4ULL : 0ULL, &mask_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.H, cfg.N, 1ULL, 4ULL, &lse_bytes)) {
    return AFM_IPA_ERR_OOM;
  }

  if (!check_disjoint_ranges(
          {
              {args->out_scalar, s_bytes},
              {args->out_pts_local, args->out_pts_local ? vp_bytes : 0ULL},
              {args->out_pts_norm, args->out_pts_norm ? vn_bytes : 0ULL},
              {args->out_pair, has_z ? oz_bytes : 0ULL},
              {args->lse, args->lse ? lse_bytes : 0ULL},
              {args->ws, layout.fwd_ws_bytes},
          },
          {
              {args->q_scalar, s_bytes},
              {args->k_scalar, s_bytes},
              {args->v_scalar, s_bytes},
              {args->q_pts, qp_bytes},
              {args->k_pts, qp_bytes},
              {args->v_pts, vp_bytes},
              {args->rot, (cfg.N_qp > 0u || cfg.N_vp > 0u) ? rot_bytes : 0ULL},
              {args->trans, (cfg.N_qp > 0u || cfg.N_vp > 0u) ? tr_bytes : 0ULL},
              {args->head_weights, cfg.N_qp > 0u ? hw_bytes : 0ULL},
              {args->pair_bias, bias_bytes},
              {args->z, z_bytes},
              {args->mask, mask_bytes},
          })) {
    return AFM_IPA_ERR_INVALID_ARG;
  }

  const IpaResolvedScales scales = ipa_resolve_scales(cfg);
#if AFM_IPA_HAS_CUDA
  return ipa_fwd_cuda(args, layout, scales, stream);
#else
  (void)stream;
  return ipa_fwd_cpu_ref(args, layout, scales);
#endif
}

int32_t ipa_bwd_dispatch(const AfmIpaBwdArgsV1* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmIpaBwdArgsV1)) return AFM_IPA_ERR_INVALID_ARG;
  if (!is_zero_u64_array(args->reserved, 2)) return AFM_IPA_ERR_INVALID_ARG;
  IpaWorkspaceLayout layout{};
  const int32_t lst = ipa_compute_workspace_layout(args->cfg, &layout);
  if (lst != AFM_IPA_OK) return lst;

  const AfmIpaConfigV1& cfg = args->cfg;
  const bool has_bias = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool has_z = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_VAL) != 0u;
  const bool has_mask = (cfg.flags & AFM_IPA_FLAG_HAS_MASK) != 0u;
  const bool bf16 = (cfg.flags & AFM_IPA_FLAG_BF16_IO) != 0u;
  const uint64_t io_elem = bf16 ? 2ULL : 4ULL;

  if (!args->q_scalar || !args->k_scalar || !args->v_scalar || !args->lse) {
    return AFM_IPA_ERR_INVALID_ARG;
  }
  if (cfg.N_qp > 0u && (!args->q_pts || !args->k_pts || !args->head_weights)) {
    return AFM_IPA_ERR_INVALID_ARG;
  }
  if (cfg.N_vp > 0u && !args->v_pts) return AFM_IPA_ERR_INVALID_ARG;
  if ((cfg.N_qp > 0u || cfg.N_vp > 0u) && (!args->rot || !args->trans)) {
    return AFM_IPA_ERR_INVALID_ARG;
  }
  if (has_bias && !args->pair_bias) return AFM_IPA_ERR_INVALID_ARG;
  if (!has_bias && args->d_pair_bias) return AFM_IPA_ERR_INVALID_ARG;
  if (has_z && !args->z) return AFM_IPA_ERR_INVALID_ARG;
  if (!has_z && (args->d_out_pair || args->d_z)) return AFM_IPA_ERR_INVALID_ARG;
  if (has_mask && !args->mask) return AFM_IPA_ERR_INVALID_ARG;
  if (args->d_out_scalar && !args->out_scalar) return AFM_IPA_ERR_INVALID_ARG;
  if (has_z && args->d_out_pair && !args->out_pair) return AFM_IPA_ERR_INVALID_ARG;
  if (cfg.N_vp > 0u && (args->d_out_pts_local || args->d_out_pts_norm) && !args->out_pts_local) {
    return AFM_IPA_ERR_INVALID_ARG;
  }
  if (!args->ws) return AFM_IPA_ERR_INVALID_ARG;
  if (args->ws_bytes < layout.bwd_ws_bytes) return AFM_IPA_ERR_OOM;
#if AFM_IPA_HAS_CUDA
  if (!ptr_aligned(args->ws, AFM_IPA_ALIGN)) return AFM_IPA_ERR_INVALID_ARG;
#else
  if (!ptr_aligned(args->ws, alignof(float))) return AFM_IPA_ERR_INVALID_ARG;
#endif

  uint64_t s_bytes = 0ULL, qp_bytes = 0ULL, vp_bytes = 0ULL, vn_bytes = 0ULL;
  uint64_t rot_bytes = 0ULL, tr_bytes = 0ULL, hw_bytes = 0ULL, bias_bytes = 0ULL;
  uint64_t z_bytes = 0ULL, oz_bytes = 0ULL, mask_bytes = 0ULL, lse_bytes = 0ULL;
  if (!mul_elems_bytes(cfg.B, cfg.N, cfg.H, cfg.C_h, io_elem, &s_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.H, static_cast<uint64_t>(cfg.N_qp) * 3ULL, 4ULL, &qp_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.H, static_cast<uint64_t>(cfg.N_vp) * 3ULL, 4ULL, &vp_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.H, cfg.N_vp, 4ULL, &vn_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, 9ULL, 1ULL, 4ULL, &rot_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, 3ULL, 1ULL, 4ULL, &tr_bytes) ||
      !mul_elems_bytes(cfg.H, 1ULL, 1ULL, 1ULL, 4ULL, &hw_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.N, has_bias ? cfg.H : 0u, io_elem, &bias_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.N, has_z ? cfg.C_z : 0u, io_elem, &z_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, cfg.H, has_z ? cfg.C_z : 0u, io_elem, &oz_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.N, 1ULL, 1ULL, has_mask ? 4ULL : 0ULL, &mask_bytes) ||
      !mul_elems_bytes(cfg.B, cfg.H, cfg.N, 1ULL, 4ULL, &lse_bytes)) {
    return AFM_IPA_ERR_OOM;
  }

  if (!check_disjoint_ranges(
          {
              {args->d_q_scalar, args->d_q_scalar ? s_bytes : 0ULL},
              {args->d_k_scalar, args->d_k_scalar ? s_bytes : 0ULL},
              {args->d_v_scalar, args->d_v_scalar ? s_bytes : 0ULL},
              {args->d_q_pts, args->d_q_pts ? qp_bytes : 0ULL},
              {args->d_k_pts, args->d_k_pts ? qp_bytes : 0ULL},
              {args->d_v_pts, args->d_v_pts ? vp_bytes : 0ULL},
              {args->d_rot, args->d_rot ? rot_bytes : 0ULL},
              {args->d_trans, args->d_trans ? tr_bytes : 0ULL},
              {args->d_head_weights, args->d_head_weights ? hw_bytes : 0ULL},
              {args->d_pair_bias, (has_bias && args->d_pair_bias) ? bias_bytes : 0ULL},
              {args->d_z, (has_z && args->d_z) ? z_bytes : 0ULL},
              {args->ws, layout.bwd_ws_bytes},
          },
          {
              {args->q_scalar, s_bytes},
              {args->k_scalar, s_bytes},
              {args->v_scalar, s_bytes},
              {args->q_pts, qp_bytes},
              {args->k_pts, qp_bytes},
              {args->v_pts, vp_bytes},
              {args->rot, (cfg.N_qp > 0u || cfg.N_vp > 0u) ? rot_bytes : 0ULL},
              {args->trans, (cfg.N_qp > 0u || cfg.N_vp > 0u) ? tr_bytes : 0ULL},
              {args->head_weights, cfg.N_qp > 0u ? hw_bytes : 0ULL},
              {args->pair_bias, bias_bytes},
              {args->z, z_bytes},
              {args->mask, mask_bytes},
              {args->out_scalar, args->out_scalar ? s_bytes : 0ULL},
              {args->out_pts_local, args->out_pts_local ? vp_bytes : 0ULL},
              {args->out_pts_norm, args->out_pts_norm ? vn_bytes : 0ULL},
              {args->out_pair, (has_z && args->out_pair) ? oz_bytes : 0ULL},
              {args->lse, lse_bytes},
              {args->d_out_scalar, args->d_out_scalar ? s_bytes : 0ULL},
              {args->d_out_pts_local, args->d_out_pts_local ? vp_bytes : 0ULL},
              {args->d_out_pts_norm, args->d_out_pts_norm ? vn_bytes : 0ULL},
              {args->d_out_pair, (has_z && args->d_out_pair) ? oz_bytes : 0ULL},
          })) {
    return AFM_IPA_ERR_INVALID_ARG;
  }

  const IpaResolvedScales scales = ipa_resolve_scales(cfg);
#if AFM_IPA_HAS_CUDA
  return ipa_bwd_cuda(args, layout, scales, stream);
#else
  (void)stream;
  return ipa_bwd_cpu_ref(args, layout, scales);
#endif
}

}  // namespace ariax_formers::ipa

extern "C" {

AFM_IPA_EXPORT uint32_t afm_ipa_api_version(void) {
  return AFM_IPA_API_VERSION;
}

AFM_IPA_EXPORT int32_t afm_ipa_query_sizes(
    const AfmIpaConfigV1* cfg,
    AfmIpaSizesV1* out_sizes) {
  if (!cfg || !out_sizes || out_sizes->struct_bytes != sizeof(AfmIpaSizesV1)) {
    return AFM_IPA_ERR_INVALID_ARG;
  }
  ariax_formers::ipa::IpaWorkspaceLayout lay{};
  const int32_t st = ariax_formers::ipa::ipa_compute_workspace_layout(*cfg, &lay);
  if (st != AFM_IPA_OK) return st;
  out_sizes->fwd_ws_bytes = lay.fwd_ws_bytes;
  out_sizes->bwd_ws_bytes = lay.bwd_ws_bytes;
  out_sizes->reserved[0] = 0ULL;
  out_sizes->reserved[1] = 0ULL;
  return AFM_IPA_OK;
}

AFM_IPA_EXPORT int32_t afm_ipa_fwd(const AfmIpaFwdArgsV1* args, void* stream) {
  return ariax_formers::ipa::ipa_fwd_dispatch(args, stream);
}

AFM_IPA_EXPORT int32_t afm_ipa_bwd(const AfmIpaBwdArgsV1* args, void* stream) {
  return ariax_formers::ipa::ipa_bwd_dispatch(args, stream);
}

}  // extern "C"
