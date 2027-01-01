// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Host C++20 Pairformer / MSAModule / ESMFold2 / DiffusionTransformer engine.
// Validates configs, computes overflow-checked 256B-aligned slab/scratch/tape
// layouts, packs blocks (explicit SWAP_AB, fused/separate TriMul, nullable biases),
// and dispatches Wave 14-15 C_z=128 kernels or standalone C_z={64,128,256} kernels.
//
// ZERO XLA, JAX, PyTorch, or pybind11 headers. ZERO raw cudaMalloc/cudaFree.

#include "pairformer_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
#define AFM_PF_HAS_CUDA 1
#else
#define AFM_PF_HAS_CUDA 0
/* Core headers use #ifdef TC2_HAS_CUDA; normalize explicit -DTC2_HAS_CUDA=0 to undefined. */
#undef TC2_HAS_CUDA
#endif

#include "../abi/afm_pf_grad_v1.h"
#include "../abi/afm_w8_v1.h"
#include "../core/afm_env.hpp"
#include "../core/tc2_raii.hpp"
#include "../core/tc2_weight_layout.hpp"
#include "../kernels/common/boltzgen_ops.cuh"
#include "../kernels/common/msa_opm_mxfp8.hpp"
#include "../kernels/common/pairformer_bwd.cuh"
#include "../kernels/common/pf_single_fp32.cuh"

#if AFM_PF_HAS_CUDA
#include <cuda_runtime.h>

#include "../abi/tc2_arch_ops.h"
#include "../kernels/common/atom_window_attn.cuh"
#include "../kernels/common/diffusion_200step.cuh"
#include "../kernels/common/extra_msa_populated.cuh"
#include "../kernels/common/msa_pwa.cuh"
#include "../kernels/common/pair_swiglu.cuh"
#include "../kernels/common/single_apb.cuh"
#include "../kernels/common/trimul_c256.cuh"
#include "../kernels/sm120a/pairformer_megafuse_sm120a.cuh"
#include "../kernels/sm120a/pairformer_mxfp8_sm120a.cuh"
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 90)
#include "../kernels/sm90a/pf_wide_diff_sm90a.cuh"
#endif
#endif

#if AFM_PF_HAS_CUDA && defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 90)
namespace tc2::trunk {
struct Sm90aWideDiffOps {
  int32_t (*wide_swiglu_up)(
      const ariax_formers::pf::AfmSm90aWideSwigluParams&, void*) noexcept;
  int32_t (*wide_trimul_proj)(
      const ariax_formers::pf::AfmSm90aWideTrimulParams&, void*) noexcept;
  int32_t (*diff_ffn)(
      const ariax_formers::pf::AfmSm90aDiffFfnParams&, void*) noexcept;
};
const Sm90aWideDiffOps* tc2_get_sm90a_wide_diff_ops() noexcept;
}  // namespace tc2::trunk
#endif

namespace ariax_formers::pf {
namespace {

using tc2::trunk::CheckedOffset;

inline bool is_valid_arch(uint32_t arch_id) noexcept {
  return arch_id == 80u || arch_id == 86u || arch_id == 89u ||
         arch_id == 90u || arch_id == 100u || arch_id == 120u;
}

inline bool is_valid_cz(uint32_t c) noexcept {
  return c >= 64u && c <= 512u && (c & 63u) == 0u;
}

inline bool is_valid_cs(uint32_t c) noexcept {
  return c == 0u || c == 128u || c == 256u || c == 384u ||
         c == 512u || c == 768u || c == 1024u;
}

inline bool is_valid_cm(uint32_t c) noexcept {
  return c == 0u || c == 64u || c == 128u || c == 192u || c == 256u || c == 464u;
}

inline bool is_valid_tri_h(uint32_t h) noexcept {
  return h >= 1u && h <= 16u;
}

inline bool is_valid_tri_d(uint32_t d) noexcept {
  return d == 16u || d == 32u || d == 64u;
}

inline bool is_valid_hs(uint32_t h) noexcept {
  return h == 4u || h == 8u || h == 16u || h == 32u;
}

inline bool is_valid_ds(uint32_t d) noexcept {
  return d == 16u || d == 24u || d == 32u || d == 48u || d == 64u;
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

#if AFM_PF_HAS_CUDA
inline float resolve_eps(const AfmPfNormDesc& nd, float fallback) noexcept {
  return (nd.eps_f32 > 0.0f) ? nd.eps_f32 : fallback;
}

inline bool pf_bwd_replay_olse_enabled() noexcept {
  static const bool kEnabled = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_PF_BWD_REPLAY_OLSE");
    if (!v || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
  }();
  return kEnabled;
}

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 90)
inline bool pf_hopper_wide_eq_ci(const char* s, const char* lit) noexcept {
  if (!s || !lit) return false;
  while (*s != '\0' && *lit != '\0') {
    char c = *s++;
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    if (c != *lit++) return false;
  }
  return *s == '\0' && *lit == '\0';
}

inline bool pf_parse_hopper_wide_enabled(const char* raw) noexcept {
  if (!raw || raw[0] == '\0') return false;
  return pf_hopper_wide_eq_ci(raw, "on") ||
         pf_hopper_wide_eq_ci(raw, "1") ||
         pf_hopper_wide_eq_ci(raw, "true") ||
         pf_hopper_wide_eq_ci(raw, "profile");
}

// Default OFF on Hopper sm_90a: cuBLASLt/generic beats WGMMA wide/diff (ptxas C7520).
// Explicit opt-in via AFM_HOPPER_WIDE=on|1|true|profile. Never calls getenv during capture.
inline bool pf_hopper_wide_enabled(cudaStream_t stream) noexcept {
  static std::atomic<int32_t> cached{-1};
  const int32_t prev = cached.load(std::memory_order_acquire);
  if (prev >= 0) return prev != 0;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
      cap != cudaStreamCaptureStatusNone) {
    return false;
  }
  const bool on = pf_parse_hopper_wide_enabled(
      ariax_formers::afm_getenv("AFM_HOPPER_WIDE", nullptr));
  cached.store(on ? 1 : 0, std::memory_order_release);
  return on;
}
#endif

#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID != 90 && TC2_ARCH_ID != 100)
#if defined(__APPLE__) && !defined(AFM_PF_LINK_TA_V6_OLSE)
constexpr Tc2Status (*ta_v6_fwd_olse_ptr())(const Tc2TriAttnFwdArgs*) {
  return nullptr;
}
#else
extern "C" __attribute__((weak)) Tc2Status tc2_w10c_sm120a_ta_v6_fwd_olse(
    const Tc2TriAttnFwdArgs* args);
inline Tc2Status (*ta_v6_fwd_olse_ptr())(const Tc2TriAttnFwdArgs*) {
  return tc2_w10c_sm120a_ta_v6_fwd_olse;
}
#endif
#endif
#endif

struct MemRange {
  const void* ptr;
  uint64_t bytes;
};

inline bool ranges_overlap(
    const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0ULL || bb == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - ab || pb > UINTPTR_MAX - bb) return true;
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

inline bool checked_alloc_field(CheckedOffset& cur, uint64_t bytes, uint64_t* out_off) noexcept {
  if (bytes == 0ULL) {
    *out_off = kPfNoOffset;
    return true;
  }
  cur = cur.align_up(AFM_PF_ALIGN);
  if (!cur.ok()) return false;
  *out_off = cur.value();
  cur = cur.add(bytes);
  cur = cur.align_up(AFM_PF_ALIGN);
  return cur.ok();
}

inline bool mul3(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) noexcept {
  uint64_t tmp = 0;
  return CheckedOffset::checked_mul(a, b, &tmp) && CheckedOffset::checked_mul(tmp, c, out);
}

inline bool mul4(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t* out) noexcept {
  uint64_t tmp = 0;
  return mul3(a, b, c, &tmp) && CheckedOffset::checked_mul(tmp, d, out);
}

[[maybe_unused]] inline bool diff_auto_window_cond(const AfmPfConfig& cfg) noexcept {
  if ((cfg.op_flags & AFM_PF_OP_DIFF_WINDOWED_COND) != 0ULL) return true;
  if (cfg.model_kind != AFM_PF_MODEL_DIFFUSION ||
      (cfg.op_flags & AFM_PF_OP_SINGLE_ADALN) == 0ULL) {
    return false;
  }
  constexpr uint64_t kDiffAutoWinThresholdBytes = 512ULL << 20;
  // Estimate 200-step 6-projection conditioning table; overflow triggers windowing.
  uint64_t est = 0ULL;
  if (!mul4(200ULL, cfg.num_blocks, cfg.B_samples, cfg.L, &est) ||
      !mul3(est, 6ULL * cfg.C_s, 2ULL, &est)) {
    return true;
  }
  return est > kDiffAutoWinThresholdBytes;
}

inline bool diff_supports_windowed_cond(const AfmPfConfig& cfg) noexcept {
  if (cfg.model_kind != AFM_PF_MODEL_DIFFUSION) return false;
  if ((cfg.op_flags & AFM_PF_OP_SINGLE_ADALN) == 0ULL) return false;
  if ((cfg.op_flags & AFM_PF_OP_TRANS_SWIGLU) == 0ULL) return false;
  if ((cfg.op_flags & AFM_PF_OP_SINGLE_TRANS_FP32) != 0ULL) return false;
  if ((cfg.op_flags & AFM_PF_OP_BOLTZGEN_DOUBLE_GATE) != 0ULL) return false;
  const uint32_t single_h = cfg.C_s * afm_pf_get_single_trans_factor(&cfg);
  const bool mxfp8_ffw_ok =
      (cfg.arch_id == 120u) &&
      ((cfg.op_flags & AFM_PF_OP_FAST_MXFP8) != 0ULL) &&
      (cfg.C_s >= 64u && cfg.C_s <= 1024u && (cfg.C_s & 63u) == 0u) &&
      (single_h >= 64u && (single_h & 63u) == 0u);
  const bool fused_c768_ok = (cfg.C_s == 768u) && ((single_h & 31u) == 0u);
  return mxfp8_ffw_ok || fused_c768_ok;
}

inline bool diff_can_use_e4m3_precomp_bias(
    const AfmPfConfig& cfg, uint64_t blk_flags = 0ULL) noexcept {
  const uint64_t eff_flags = cfg.op_flags | blk_flags;
  return cfg.model_kind == AFM_PF_MODEL_DIFFUSION &&
         ((eff_flags & AFM_PF_OP_COMP_HBM_STORAGE) != 0ULL) &&
         ((eff_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) == 0ULL) &&
         ((eff_flags & AFM_PF_OP_SINGLE_GO_BIAS) == 0ULL) &&
         cfg.C_z > 0u;
}

inline bool align256_checked(uint64_t v, uint64_t* out) noexcept {
  return CheckedOffset::checked_align_up(v, AFM_PF_ALIGN, out);
}

inline bool validate_norm_desc(const AfmPfNormDesc& nd) noexcept {
  if (nd.kind > AFM_PF_NORM_IDENTITY) return false;
  if (nd.has_scale > 1u || nd.has_offset > 1u || nd.is_adaln > 1u) return false;
  if (nd.kind == AFM_PF_NORM_RMS && nd.has_offset != 0u) return false;
  if (nd.kind == AFM_PF_NORM_IDENTITY && (nd.has_scale != 0u || nd.has_offset != 0u)) return false;
  if (nd.eps_f32 != 0.0f && !(std::isfinite(nd.eps_f32) && nd.eps_f32 > 0.0f)) return false;
  return true;
}

inline bool layout_trimul(
    CheckedOffset& cur, uint32_t C_z, uint32_t C_mid, bool has_bias,
    PfTriMulOffsets* o, bool with_mxfp8 = false) noexcept {
  *o = PfTriMulOffsets{};
  cur = cur.align_up(AFM_PF_ALIGN);
  if (!cur.ok()) return false;
  o->base_off = cur.value();
  const uint64_t cz = C_z;
  const uint64_t cm = C_mid;
  if (!checked_alloc_field(cur, cz * 4ULL, &o->ln_in_s) ||
      !checked_alloc_field(cur, cz * 4ULL, &o->ln_in_b) ||
      !checked_alloc_field(cur, cm * 4ULL, &o->ln_out_s) ||
      !checked_alloc_field(cur, cm * 4ULL, &o->ln_out_b) ||
      !checked_alloc_field(cur, cm * cz * 2ULL, &o->w_lp) ||
      !checked_alloc_field(cur, cm * cz * 2ULL, &o->w_lg) ||
      !checked_alloc_field(cur, cm * cz * 2ULL, &o->w_rp) ||
      !checked_alloc_field(cur, cm * cz * 2ULL, &o->w_rg) ||
      !checked_alloc_field(cur, has_bias ? cm * 4ULL : 0ULL, &o->b_lp) ||
      !checked_alloc_field(cur, has_bias ? cm * 4ULL : 0ULL, &o->b_lg) ||
      !checked_alloc_field(cur, has_bias ? cm * 4ULL : 0ULL, &o->b_rp) ||
      !checked_alloc_field(cur, has_bias ? cm * 4ULL : 0ULL, &o->b_rg) ||
      !checked_alloc_field(cur, cz * cm * 2ULL, &o->w_op) ||
      !checked_alloc_field(cur, cz * cz * 2ULL, &o->w_og) ||
      !checked_alloc_field(cur, has_bias ? cz * 4ULL : 0ULL, &o->b_op) ||
      !checked_alloc_field(cur, has_bias ? cz * 4ULL : 0ULL, &o->b_og)) {
    return false;
  }
  if (with_mxfp8) {
    const uint64_t mc = cm * cz;
    if (!checked_alloc_field(cur, mc, &o->w_lp_q) ||
        !checked_alloc_field(cur, mc, &o->w_lg_q) ||
        !checked_alloc_field(cur, mc, &o->w_rp_q) ||
        !checked_alloc_field(cur, mc, &o->w_rg_q) ||
        !checked_alloc_field(cur, mc >> 5, &o->sw_lp) ||
        !checked_alloc_field(cur, mc >> 5, &o->sw_lg) ||
        !checked_alloc_field(cur, mc >> 5, &o->sw_rp) ||
        !checked_alloc_field(cur, mc >> 5, &o->sw_rg)) {
      return false;
    }
    o->has_mxfp8 = 1u;
  }
  o->total_bytes = cur.value() - o->base_off;
  return true;
}

inline bool layout_triattn(
    CheckedOffset& cur, uint32_t C_z, uint32_t H_tri, uint32_t D_tri,
    bool has_bias, PfTriAttnOffsets* o) noexcept {
  *o = PfTriAttnOffsets{};
  cur = cur.align_up(AFM_PF_ALIGN);
  if (!cur.ok()) return false;
  o->base_off = cur.value();
  const uint64_t cz = C_z;
  const uint64_t hd = static_cast<uint64_t>(H_tri) * D_tri;
  if (!checked_alloc_field(cur, cz * 4ULL, &o->ln_s) ||
      !checked_alloc_field(cur, cz * 4ULL, &o->ln_b) ||
      !checked_alloc_field(cur, hd * cz * 2ULL, &o->w_q) ||
      !checked_alloc_field(cur, hd * cz * 2ULL, &o->w_k) ||
      !checked_alloc_field(cur, hd * cz * 2ULL, &o->w_v) ||
      !checked_alloc_field(cur, hd * cz * 2ULL, &o->w_g) ||
      !checked_alloc_field(cur, static_cast<uint64_t>(H_tri) * cz * 2ULL, &o->w_b) ||
      !checked_alloc_field(cur, cz * hd * 2ULL, &o->w_o) ||
      !checked_alloc_field(cur, has_bias ? hd * 4ULL : 0ULL, &o->b_g) ||
      !checked_alloc_field(cur, has_bias ? cz * 4ULL : 0ULL, &o->b_o)) {
    return false;
  }
  o->total_bytes = cur.value() - o->base_off;
  return true;
}

inline bool layout_trans(
    CheckedOffset& cur, uint32_t C, uint32_t factor, bool is_swiglu,
    bool has_adaln, PfTransOffsets* o,
    uint32_t C_cond = 0u, bool is_double_gate = false, bool has_post_ln = false,
    bool weights_fp32 = false) noexcept {
  *o = PfTransOffsets{};
  cur = cur.align_up(AFM_PF_ALIGN);
  if (!cur.ok()) return false;
  o->base_off = cur.value();
  o->C = C;
  o->H = C * factor;
  o->is_swiglu = is_swiglu ? 1u : 0u;
  o->has_adaln = has_adaln ? 1u : 0u;
  o->is_double_gate = (is_swiglu && is_double_gate) ? 1u : 0u;
  o->has_post_ln = (has_adaln && has_post_ln) ? 1u : 0u;
  const uint64_t c = C;
  const uint64_t cc = (C_cond > 0u) ? static_cast<uint64_t>(C_cond) : c;
  o->C_cond = static_cast<uint32_t>(cc);
  const uint64_t h = o->H;
  const uint64_t wb = weights_fp32 ? 4ULL : 2ULL;
  const uint64_t w_ab_bytes =
      is_swiglu ? ((o->is_double_gate ? 3ULL : 2ULL) * h * c * wb) : (h * c * wb);
  if (!checked_alloc_field(cur, has_adaln ? 0ULL : c * 4ULL, &o->ln_s) ||
      !checked_alloc_field(cur, has_adaln ? 0ULL : c * 4ULL, &o->ln_b) ||
      !checked_alloc_field(cur, w_ab_bytes, &o->w_ab) ||
      !checked_alloc_field(cur, c * h * wb, &o->w_out) ||
      !checked_alloc_field(cur, is_swiglu ? 0ULL : h * 4ULL, &o->b_1) ||
      !checked_alloc_field(cur, is_swiglu ? 0ULL : c * 4ULL, &o->b_2) ||
      !checked_alloc_field(cur, has_adaln ? cc * 4ULL : 0ULL, &o->adaln_s_ln_s) ||
      !checked_alloc_field(cur, has_adaln ? c * cc * 2ULL : 0ULL, &o->adaln_g_w) ||
      !checked_alloc_field(cur, has_adaln ? c * 4ULL : 0ULL, &o->adaln_g_b) ||
      !checked_alloc_field(cur, has_adaln ? c * cc * 2ULL : 0ULL, &o->adaln_b_w) ||
      !checked_alloc_field(cur, has_adaln ? c * cc * 2ULL : 0ULL, &o->og_w) ||
      !checked_alloc_field(cur, has_adaln ? c * 4ULL : 0ULL, &o->og_b) ||
      !checked_alloc_field(cur, o->has_post_ln ? c * 4ULL : 0ULL, &o->post_ln_s) ||
      !checked_alloc_field(cur, o->has_post_ln ? c * 4ULL : 0ULL, &o->post_ln_b)) {
    return false;
  }
  o->total_bytes = cur.value() - o->base_off;
  return true;
}

inline bool layout_single_apb(
    CheckedOffset& cur, uint32_t C_s, uint32_t C_z, uint32_t H_s, uint32_t D_s,
    bool has_z_proj, bool has_adaln, bool has_q_bias, bool has_go_bias,
    PfSingleApbOffsets* o,
    uint32_t C_cond = 0u, bool has_qk_norm = false,
    bool has_kv_adaln = false, bool has_swa_mod = false,
    bool has_swa_mod_bias = false,
    bool weights_fp32 = false) noexcept {
  *o = PfSingleApbOffsets{};
  cur = cur.align_up(AFM_PF_ALIGN);
  if (!cur.ok()) return false;
  o->base_off = cur.value();
  o->has_z_proj = has_z_proj ? 1u : 0u;
  o->has_adaln = has_adaln ? 1u : 0u;
  o->has_q_bias = has_q_bias ? 1u : 0u;
  o->has_go_bias = has_go_bias ? 1u : 0u;
  o->has_qk_norm = has_qk_norm ? 1u : 0u;
  o->has_kv_adaln = has_kv_adaln ? 1u : 0u;
  o->has_swa_mod = has_swa_mod ? 1u : 0u;
  const uint64_t cs = C_s;
  const uint64_t cc = (C_cond > 0u) ? static_cast<uint64_t>(C_cond) : cs;
  o->C_cond = static_cast<uint32_t>(cc);
  const uint64_t cz = C_z;
  const uint64_t hs = H_s;
  const uint64_t ds = D_s;
  const uint64_t hd = hs * ds;
  const uint64_t wb = weights_fp32 ? 4ULL : 2ULL;
  if (!checked_alloc_field(cur, has_adaln ? 0ULL : cs * 4ULL, &o->ln_s_s) ||
      !checked_alloc_field(cur, has_adaln ? 0ULL : cs * 4ULL, &o->ln_s_b) ||
      !checked_alloc_field(cur, has_z_proj ? cz * 4ULL : 0ULL, &o->ln_z_s) ||
      !checked_alloc_field(cur, has_z_proj ? cz * 4ULL : 0ULL, &o->ln_z_b) ||
      !checked_alloc_field(cur, has_z_proj ? hs * cz * wb : 0ULL, &o->z_proj_w) ||
      !checked_alloc_field(cur, 4ULL * hd * cs * wb, &o->w_qkvg) ||
      !checked_alloc_field(cur, has_q_bias ? hd * 4ULL : 0ULL, &o->q_b) ||
      !checked_alloc_field(cur, has_go_bias ? hd * 4ULL : 0ULL, &o->g_b) ||
      !checked_alloc_field(cur, cs * hd * wb, &o->o_w) ||
      !checked_alloc_field(cur, has_go_bias ? cs * 4ULL : 0ULL, &o->o_b) ||
      !checked_alloc_field(cur, has_adaln ? cc * 4ULL : 0ULL, &o->adaln_s_ln_s) ||
      !checked_alloc_field(cur, has_adaln ? cs * cc * 2ULL : 0ULL, &o->adaln_g_w) ||
      !checked_alloc_field(cur, has_adaln ? cs * 4ULL : 0ULL, &o->adaln_g_b) ||
      !checked_alloc_field(cur, has_adaln ? cs * cc * 2ULL : 0ULL, &o->adaln_b_w) ||
      !checked_alloc_field(cur, has_adaln ? cs * cc * 2ULL : 0ULL, &o->og_w) ||
      !checked_alloc_field(cur, has_adaln ? cs * 4ULL : 0ULL, &o->og_b) ||
      !checked_alloc_field(cur, has_qk_norm ? ds * 4ULL : 0ULL, &o->q_norm_s) ||
      !checked_alloc_field(cur, has_qk_norm ? ds * 4ULL : 0ULL, &o->q_norm_b) ||
      !checked_alloc_field(cur, has_qk_norm ? ds * 4ULL : 0ULL, &o->k_norm_s) ||
      !checked_alloc_field(cur, has_qk_norm ? ds * 4ULL : 0ULL, &o->k_norm_b) ||
      !checked_alloc_field(cur, has_kv_adaln ? cc * 4ULL : 0ULL, &o->kv_adaln_s_ln_s) ||
      !checked_alloc_field(cur, has_kv_adaln ? cs * cc * 2ULL : 0ULL, &o->kv_adaln_g_w) ||
      !checked_alloc_field(cur, has_kv_adaln ? cs * 4ULL : 0ULL, &o->kv_adaln_g_b) ||
      !checked_alloc_field(cur, has_kv_adaln ? cs * cc * 2ULL : 0ULL, &o->kv_adaln_b_w) ||
      !checked_alloc_field(cur, has_swa_mod ? 6ULL * cs * cc * 2ULL : 0ULL, &o->swa_mod_w) ||
      !checked_alloc_field(cur, (has_swa_mod && has_swa_mod_bias) ? 6ULL * cs * 4ULL : 0ULL, &o->swa_mod_b)) {
    return false;
  }
  o->total_bytes = cur.value() - o->base_off;
  return true;
}

inline bool layout_msa_opm(
    CheckedOffset& cur, uint32_t C_m, uint32_t C_z, bool has_lr_bias, bool has_out_bias,
    PfMsaOpmOffsets* o) noexcept {
  *o = PfMsaOpmOffsets{};
  cur = cur.align_up(AFM_PF_ALIGN);
  if (!cur.ok()) return false;
  o->base_off = cur.value();
  const uint64_t cm = C_m;
  const uint64_t cz = C_z;
  const uint64_t opm = kPfOpmC;
  if (!checked_alloc_field(cur, cm * 4ULL, &o->ln_s) ||
      !checked_alloc_field(cur, cm * 4ULL, &o->ln_b) ||
      !checked_alloc_field(cur, 2ULL * opm * cm * 2ULL, &o->w_lr) ||
      !checked_alloc_field(cur, has_lr_bias ? opm * 4ULL : 0ULL, &o->b_l) ||
      !checked_alloc_field(cur, has_lr_bias ? opm * 4ULL : 0ULL, &o->b_r) ||
      !checked_alloc_field(cur, cz * opm * opm * 2ULL, &o->w_out) ||
      !checked_alloc_field(cur, has_out_bias ? cz * 4ULL : 0ULL, &o->b_out)) {
    return false;
  }
  o->total_bytes = cur.value() - o->base_off;
  return true;
}

inline bool layout_msa_pwa(
    CheckedOffset& cur, uint32_t C_m, uint32_t C_z, uint32_t H_m, uint32_t D_m,
    PfMsaPwaOffsets* o) noexcept {
  *o = PfMsaPwaOffsets{};
  cur = cur.align_up(AFM_PF_ALIGN);
  if (!cur.ok()) return false;
  o->base_off = cur.value();
  const uint64_t cm = C_m;
  const uint64_t cz = C_z;
  const uint64_t hm = H_m;
  const uint64_t hd = hm * D_m;
  if (!checked_alloc_field(cur, cm * 4ULL, &o->ln_m_s) ||
      !checked_alloc_field(cur, cm * 4ULL, &o->ln_m_b) ||
      !checked_alloc_field(cur, cz * 4ULL, &o->ln_z_s) ||
      !checked_alloc_field(cur, cz * 4ULL, &o->ln_z_b) ||
      !checked_alloc_field(cur, hm * cz * 2ULL, &o->z_proj_w) ||
      !checked_alloc_field(cur, 2ULL * hd * cm * 2ULL, &o->w_vg) ||
      !checked_alloc_field(cur, cm * hd * 2ULL, &o->w_o) ||
      !checked_alloc_field(cur, cm * 4ULL, &o->b_o)) {
    return false;
  }
  o->total_bytes = cur.value() - o->base_off;
  return true;
}

inline bool v1_pair_c128_geom_ok(uint32_t arch_id, uint32_t L) noexcept {
  if (arch_id == 90u) {
    // Hopper w5 dispatchers handle tape==nullptr for 128<=L<=512 (L%8==0);
    // L<128 (e.g., L=64) or L>512 (e.g., L=1024) hit legacy adapters requiring tape!=nullptr.
    return L >= 128u && L <= 512u && (L & 7u) == 0u;
  }
  if (arch_id == 80u || arch_id == 86u || arch_id == 89u || arch_id == 120u) {
    // k1k3b handles L in [1,16384] (raw_blk, tape==nullptr) and ta_v6/onchip handle [64,1920]
    // for any L; above 1920, triattn_opt requires L%8==0.
    return L >= 64u && (L <= 1920u || (L & 7u) == 0u);
  }
  // SM100 has no registered tc2_trunk_get_arch_ops table; fall back to standalone kernels.
  return false;
}

// Single source of truth for reserving/packing MXFP8 TriMul weights in the slab:
// depends strictly on pack-time architectural geometry (zero dependence on runtime L,
// mask provenance, or V1 eligibility) so slab offsets are invariant across all runtime L.
// Runtime dispatch tm_mxfp8_ok separately enforces (cfg.L & 7u) == 0u, !use_v1, and masks.
inline bool pf_can_reserve_tm_mxfp8(const AfmPfConfig& cfg, bool has_tm) noexcept {
  if (!has_tm) return false;
  if (cfg.arch_id != 120u) return false;
  if ((cfg.op_flags & AFM_PF_OP_FAST_MXFP8) == 0ULL) return false;
  if ((cfg.op_flags & AFM_PF_OP_TRIMUL_MXFP8) == 0ULL) return false;
  if (!(cfg.C_z == 128u || cfg.C_z == 256u)) return false;
  if (!(cfg.C_z_mid >= 64u && cfg.C_z_mid <= cfg.C_z && (cfg.C_z_mid & 63u) == 0u)) {
    return false;
  }
  return true;
}

thread_local PfRouteStatsV2 g_last_route_stats_v2 = []() noexcept {
  PfRouteStatsV2 s{};
  s.base.struct_bytes = sizeof(AfmPfRouteStats);
  return s;
}();

inline uint32_t v1_route_kind_for_arch(uint32_t arch_id) noexcept {
  if (arch_id == 120u) return AFM_PF_ROUTE_V1_SM120A;
  if (arch_id == 90u) return AFM_PF_ROUTE_V1_SM90A;
  return AFM_PF_ROUTE_V1_SM80;
}

#if AFM_PF_HAS_CUDA
struct PfBlockDispatchCounts {
  uint32_t v1_trimul_blocks = 0;
  uint32_t v1_triattn_blocks = 0;
  uint32_t seam1_blocks = 0;
  uint32_t seam25_blocks = 0;
  uint32_t pairtrans_bf16_blocks = 0;
  uint32_t pairtrans_mxfp8_blocks = 0;
  uint32_t trimul_mxfp8_blocks = 0;
};

inline void pf_record_route_stats(
    const AfmPfRouteStats& stats,
    const PfBlockDispatchCounts* counts = nullptr,
    uint32_t tape_tier = 0u,
    uint64_t tape_bytes = 0ULL) noexcept {
  PfRouteStatsV2 v2{};
  v2.base = stats;
  v2.base.struct_bytes = sizeof(AfmPfRouteStats);
  if (counts) {
    v2.v1_trimul_blocks = counts->v1_trimul_blocks;
    v2.v1_triattn_blocks = counts->v1_triattn_blocks;
    v2.seam1_blocks = counts->seam1_blocks;
    v2.seam25_blocks = counts->seam25_blocks;
    v2.pairtrans_bf16_blocks = counts->pairtrans_bf16_blocks;
    v2.pairtrans_mxfp8_blocks = counts->pairtrans_mxfp8_blocks;
    v2.trimul_mxfp8_blocks = counts->trimul_mxfp8_blocks;
  }
  v2.tape_tier = tape_tier;
  v2.tape_bytes = tape_bytes;
  v2.base.reserved = afm_pf_pack_route_telemetry(
      v2.v1_trimul_blocks,
      v2.v1_triattn_blocks,
      v2.seam1_blocks,
      v2.seam25_blocks,
      v2.pairtrans_bf16_blocks,
      v2.pairtrans_mxfp8_blocks,
      v2.tape_tier,
      v2.trimul_mxfp8_blocks);
  g_last_route_stats_v2 = v2;
}

inline uint32_t stream_is_capturing(cudaStream_t stream) noexcept {
  if (stream == nullptr) return 0u;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  // cudaStreamCaptureStatusActive is 1 across CUDA 10+; avoid referencing it for minimal stubs.
  if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
      static_cast<int>(cap) == 1) {
    return 1u;
  }
  return 0u;
}

inline int current_dev() noexcept {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0;
  return dev;
}

inline uint32_t cached_sm_count(int dev, cudaStream_t stream) noexcept {
  constexpr int kMaxCachedDevs = 64;
  static std::atomic<int> g_sm_count_cache[kMaxCachedDevs]{};
  if (dev < 0 || dev >= kMaxCachedDevs) return 0u;
  const int cached = g_sm_count_cache[dev].load(std::memory_order_acquire);
  if (cached > 0) return static_cast<uint32_t>(cached);
  // Capture-safe: never query driver attributes while CUDA stream capture is active.
  if (stream_is_capturing(stream) != 0u) return 0u;
  int sm = 0;
  if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
    g_sm_count_cache[dev].store(sm, std::memory_order_release);
    return static_cast<uint32_t>(sm);
  }
  return 0u;
}

inline uint8_t norm_kind_pair(const AfmPfConfig& cfg) noexcept {
  return cfg.norm_pair.kind;
}

inline int32_t run_pair_stack_block(
    const AfmPfConfig& cfg,
    const PfBlockLayout& blk,
    uint32_t b,
    const uint8_t* slab,
    const uint8_t* z_in,
    uint8_t* z_out,
    const uint8_t* eff_seq_mask_u8,
    const uint8_t* eff_pair_mask_2d_u8,
    bool use_v1,
    const Tc2ArchOps* v1_ops,
    const uint8_t* v1_seq_mask,
    uint8_t* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    uint8_t* bwd_tape_blk,
    const PfBwdBlockTapeOffsets* bwd_blk,
    bool save_for_bwd,
    cudaStream_t stream,
    bool skip_pair_trans = false,
    const uint8_t** out_pt_in = nullptr,
    PfBlockDispatchCounts* out_counts = nullptr) noexcept {
  if (cfg.C_z == 0u) return AFM_PF_OK;
  const uint64_t blk_base = blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
  const uint64_t z_bytes = static_cast<uint64_t>(cfg.L) * cfg.L * cfg.C_z * 2ULL;
  uint64_t z_bytes_a = 0;
  if (!align256_checked(z_bytes, &z_bytes_a)) return AFM_PF_ERR_OVERFLOW;

  const uint8_t* cur_z = z_in;
  uint8_t* next_z = z_out;
  if (cur_z == next_z) {
    // Use first aligned slot inside scratch if caller aliased z_in/z_out.
    if (scratch_bytes < z_bytes_a) return AFM_PF_ERR_OOM;
    next_z = scratch;
    scratch += z_bytes_a;
    scratch_bytes -= z_bytes_a;
  }

  const int dev = current_dev();
  const float pair_eps = resolve_eps(cfg.norm_pair, cfg.ln_eps_f32);
  const uint8_t* active_z = cur_z;
  uint8_t* ping = next_z;

  const bool save_any = save_for_bwd && bwd_tape_blk && bwd_blk;
  const bool save_internal_bounds =
      save_any && (bwd_blk->z_post_tm_out != 0ULL || bwd_blk->z_post_tm_in != 0ULL ||
                   bwd_blk->z_post_ta_start != 0ULL || bwd_blk->z_post_ta_end != 0ULL);
  const bool has_eff_mask = (eff_seq_mask_u8 != nullptr || eff_pair_mask_2d_u8 != nullptr);
  const bool preserve_invalid =
      (cfg.op_flags & AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL) != 0ULL;
  const bool all_valid = (cfg.op_flags & AFM_PF_OP_MASK_ALL_VALID) != 0ULL;
  // Match Seam 2.5 mask & backward-saving exclusions (Seam 1 and wide PairTrans zero invalid residuals).
  const bool mask_excludes_megafuse =
      (save_for_bwd && has_eff_mask) || (preserve_invalid && !all_valid && has_eff_mask);
  const uint8_t comp_hbm = ((cfg.op_flags & AFM_PF_OP_COMP_HBM_STORAGE) != 0ULL) ? 1u : 0u;

  // Save pre_tm_out boundary (z_in[b]) if requested (T0, T1, T2).
  if (save_any) {
    if (cudaMemcpyAsync(
            bwd_tape_blk + bwd_blk->z_in, active_z, static_cast<size_t>(z_bytes),
            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
  }

  auto fill_tm_params = [&](bool outgoing, const PfTriMulOffsets& tm) -> PfTriMulParams {
    PfTriMulParams p{};
    p.L = cfg.L;
    p.C_z = cfg.C_z;
    p.C_mid = cfg.C_z_mid;
    p.outgoing = outgoing ? 1u : 0u;
    p.norm_kind = norm_kind_pair(cfg);
    p.has_scale = cfg.norm_pair.has_scale;
    p.has_offset = cfg.norm_pair.has_offset;
    p.has_bias = (cfg.op_flags & AFM_PF_OP_TRIMUL_HAS_BIAS) ? 1u : 0u;
    p.comp_hbm_storage = comp_hbm;
    p.eps = pair_eps;
    const uint8_t* blk_ptr = slab + blk_base;
    p.ln_in_s = pf_off_ptr<float>(blk_ptr, tm.ln_in_s);
    p.ln_in_b = pf_off_ptr<float>(blk_ptr, tm.ln_in_b);
    p.ln_out_s = pf_off_ptr<float>(blk_ptr, tm.ln_out_s);
    p.ln_out_b = pf_off_ptr<float>(blk_ptr, tm.ln_out_b);
    p.w_lp = pf_off_ptr(blk_ptr, tm.w_lp);
    p.w_lg = pf_off_ptr(blk_ptr, tm.w_lg);
    p.w_rp = pf_off_ptr(blk_ptr, tm.w_rp);
    p.w_rg = pf_off_ptr(blk_ptr, tm.w_rg);
    p.b_lp = p.has_bias ? pf_off_ptr<float>(blk_ptr, tm.b_lp) : nullptr;
    p.b_lg = p.has_bias ? pf_off_ptr<float>(blk_ptr, tm.b_lg) : nullptr;
    p.b_rp = p.has_bias ? pf_off_ptr<float>(blk_ptr, tm.b_rp) : nullptr;
    p.b_rg = p.has_bias ? pf_off_ptr<float>(blk_ptr, tm.b_rg) : nullptr;
    p.w_op = pf_off_ptr(blk_ptr, tm.w_op);
    p.w_og = pf_off_ptr(blk_ptr, tm.w_og);
    p.b_op = p.has_bias ? pf_off_ptr<float>(blk_ptr, tm.b_op) : nullptr;
    p.b_og = p.has_bias ? pf_off_ptr<float>(blk_ptr, tm.b_og) : nullptr;
    return p;
  };

  auto save_z_off = [&](uint64_t off, const void* src) -> int32_t {
    if (!save_any || off == 0ULL) return AFM_PF_OK;
    return (cudaMemcpyAsync(
                bwd_tape_blk + off, src, static_cast<size_t>(z_bytes),
                cudaMemcpyDeviceToDevice, stream) == cudaSuccess)
               ? AFM_PF_OK
               : AFM_PF_ERR_CUDA;
  };

  auto launch_tm = [&](bool outgoing, const PfTriMulOffsets& tm, uint64_t z_off, uint64_t tcll_off) -> int32_t {
    if (use_v1 && v1_ops) {
      const Tc2BlockWeightOffsets raw_off = tc2::trunk::wl_compute_raw_block_offsets(cfg.arch_id);
      Tc2ExecContext ctx{};
      ctx.stream = stream;
      ctx.scratch_ptr = scratch;
      ctx.scratch_bytes = scratch_bytes;
      ctx.cublas_ws_ptr = cublas_ws;
      ctx.cublas_ws_bytes = cublas_ws_bytes;
      ctx.weight_slab_base = slab + blk_base + blk.v1_pair_off;
      ctx.device_ordinal = static_cast<uint32_t>(dev);
      ctx.arch_id = cfg.arch_id;

      Tc2Dims dims{};
      dims.L = cfg.L;
      dims.N_msa = 1u;
      dims.C_z = 128u;
      dims.N_blocks = 1u;

      Tc2MaskViews masks{};
      masks.seq_mask_u8 = v1_seq_mask;
      masks.L = cfg.L;
      masks.N_msa = 1u;

      const Tc2SublayerWeightDesc& wd = outgoing ? raw_off.trimul_out : raw_off.trimul_in;
      Tc2TriMulFwdArgs tma{};
      tma.ctx = &ctx;
      tma.dims = &dims;
      tma.masks = &masks;
      tma.weights = &wd;
      tma.z_in = {active_z, static_cast<uint64_t>(cfg.L) * cfg.L, 128u, 128u, TC2_DTYPE_BF16, 0u};
      tma.z_out = {ping, static_cast<uint64_t>(cfg.L) * cfg.L, 128u, 128u, TC2_DTYPE_BF16, 0u};
      tma.eps_in = pair_eps;
      tma.eps_out = pair_eps;
      tma.outgoing = outgoing ? 1u : 0u;
      tma.add_residual = 1u;
      tma.save_for_bwd = 0u;
      if (v1_ops->trimul_fwd(&tma) != TC2_OK) return AFM_PF_ERR_CUDA;
      if (out_counts) ++out_counts->v1_trimul_blocks;
    } else {
      const PfTriMulParams p = fill_tm_params(outgoing, tm);
      bool sm90a_tm_done = false;
#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 90)
      if (!save_any && !comp_hbm && cfg.arch_id == 90u && pf_hopper_wide_enabled(stream) &&
          pf_is_valid_wide_c(p.C_mid) && pf_is_valid_wide_c(p.C_z) && p.C_mid <= p.C_z &&
          afm_sm90a_wide_trimul_eligible(90, cfg.L * cfg.L, cfg.C_z, cfg.C_z_mid) &&
          ptr_aligned(active_z, 16u) && ptr_aligned(ping, 16u) && ptr_aligned(p.w_op, 16u)) {
        const auto* hw_ops = tc2::trunk::tc2_get_sm90a_wide_diff_ops();
        uint64_t m_l_b = 0ULL, two_m_l = 0ULL, fab_need = 0ULL, z3_need = 0ULL;
        const uint64_t L2_hw = static_cast<uint64_t>(cfg.L) * cfg.L;
        if (hw_ops && hw_ops->wide_trimul_proj &&
            mul3(L2_hw, cfg.C_z_mid, 2ULL, &m_l_b) && align256_checked(m_l_b, &m_l_b) &&
            CheckedOffset::checked_mul(m_l_b, 2ULL, &two_m_l) &&
            CheckedOffset::checked_mul(z_bytes_a, 3ULL, &z3_need) &&
            CheckedOffset::checked_add(2ULL * z_bytes_a, m_l_b, &fab_need) &&
            scratch_bytes >= two_m_l &&
            (scratch_bytes - two_m_l) >= std::max(m_l_b, std::max(fab_need, z3_need))) {
          uint8_t* a_cll = scratch;
          uint8_t* b_cll = scratch + m_l_b;
          uint8_t* tmp_lm = scratch + two_m_l;
          const uint64_t rem_ws = scratch_bytes - two_m_l;
          AfmSm90aWideTrimulParams tp_l{};
          tp_l.M = static_cast<uint32_t>(L2_hw);
          tp_l.C_z = cfg.C_z;
          tp_l.C_mid = cfg.C_z_mid;
          tp_l.norm_kind = p.norm_kind;
          tp_l.has_scale = p.has_scale;
          tp_l.has_offset = p.has_offset;
          tp_l.eps = p.eps;
          tp_l.ln_s = p.ln_in_s;
          tp_l.ln_b = p.ln_in_b;
          tp_l.z_in = active_z;
          tp_l.w_p = p.w_lp;
          tp_l.w_g = p.w_lg;
          tp_l.b_p = p.b_lp;
          tp_l.b_g = p.b_lg;
          tp_l.out = tmp_lm;
          int32_t hrc = hw_ops->wide_trimul_proj(tp_l, stream);
          if (hrc == AFM_PF_OK) {
            hrc = pf_transpose_mask_lm_to_cll_launch(
                tmp_lm, a_cll, cfg.L, cfg.C_z_mid, eff_seq_mask_u8, eff_pair_mask_2d_u8, stream);
            if (hrc != AFM_PF_OK) return hrc;
            AfmSm90aWideTrimulParams tp_r = tp_l;
            tp_r.w_p = p.w_rp;
            tp_r.w_g = p.w_rg;
            tp_r.b_p = p.b_rp;
            tp_r.b_g = p.b_rg;
            hrc = hw_ops->wide_trimul_proj(tp_r, stream);
            if (hrc != AFM_PF_OK) return hrc;
            hrc = pf_transpose_mask_lm_to_cll_launch(
                tmp_lm, b_cll, cfg.L, cfg.C_z_mid, eff_seq_mask_u8, eff_pair_mask_2d_u8, stream);
            if (hrc != AFM_PF_OK) return hrc;
            hrc = pf_trimul_fwd_from_ab_launch(
                p, active_z, a_cll, b_cll, cfg.L, ping,
                tmp_lm, rem_ws, cublas_ws, cublas_ws_bytes, dev, stream);
            if (hrc != AFM_PF_OK) return hrc;
            sm90a_tm_done = true;
          }
        }
      }
#endif
      if (!sm90a_tm_done) {
        void* tcll_dst = (save_any && tcll_off != 0ULL) ? (bwd_tape_blk + tcll_off) : nullptr;
        const int32_t rc =
            tcll_dst
                ? pf_trimul_fwd_save_tcll_launch(
                      p, active_z, ping, tcll_dst, eff_seq_mask_u8, eff_pair_mask_2d_u8,
                      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream)
                : pf_trimul_fwd_launch(
                      p, active_z, ping, eff_seq_mask_u8, eff_pair_mask_2d_u8,
                      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
        if (rc != AFM_PF_OK) return rc;
      }
    }
    return save_z_off(z_off, ping);
  };

  auto launch_ta = [&](bool ending, const PfTriAttnOffsets& ta, uint64_t z_off) -> int32_t {
    if (use_v1 && v1_ops) {
      const Tc2BlockWeightOffsets raw_off = tc2::trunk::wl_compute_raw_block_offsets(cfg.arch_id);
      Tc2ExecContext ctx{};
      ctx.stream = stream;
      ctx.scratch_ptr = scratch;
      ctx.scratch_bytes = scratch_bytes;
      ctx.cublas_ws_ptr = cublas_ws;
      ctx.cublas_ws_bytes = cublas_ws_bytes;
      ctx.weight_slab_base = slab + blk_base + blk.v1_pair_off;
      ctx.device_ordinal = static_cast<uint32_t>(dev);
      ctx.arch_id = cfg.arch_id;

      Tc2Dims dims{};
      dims.L = cfg.L;
      dims.N_msa = 1u;
      dims.C_z = 128u;
      dims.N_blocks = 1u;

      Tc2MaskViews masks{};
      masks.seq_mask_u8 = v1_seq_mask;
      masks.L = cfg.L;
      masks.N_msa = 1u;

      const Tc2SublayerWeightDesc& wd = ending ? raw_off.triattn_end : raw_off.triattn_start;
      Tc2TriAttnFwdArgs taa{};
      taa.ctx = &ctx;
      taa.dims = &dims;
      taa.masks = &masks;
      taa.weights = &wd;
      taa.z_in = {active_z, static_cast<uint64_t>(cfg.L) * cfg.L, 128u, 128u, TC2_DTYPE_BF16, 0u};
      taa.z_out = {ping, static_cast<uint64_t>(cfg.L) * cfg.L, 128u, 128u, TC2_DTYPE_BF16, 0u};
      taa.eps = pair_eps;
      taa.ending = ending ? 1u : 0u;
      taa.add_residual = 1u;
      taa.save_for_bwd = 0u;
      if (ending && (cfg.op_flags & AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE) != 0ULL) {
        taa.reserved |= static_cast<uint8_t>(0x01u | 0x10u);
      }
      if (v1_ops->triattn_fwd(&taa) != TC2_OK) return AFM_PF_ERR_CUDA;
      if (out_counts) ++out_counts->v1_triattn_blocks;
    } else {
      PfTriAttnParams p{};
      p.L = cfg.L;
      p.C_z = cfg.C_z;
      p.H_tri = cfg.H_tri;
      p.D_tri = cfg.D_tri;
      p.ending = ending ? 1u : 0u;
      p.end_bias_no_transpose =
          (ending && (cfg.op_flags & AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE) != 0ULL) ? 1u : 0u;
      p.norm_kind = norm_kind_pair(cfg);
      p.has_scale = cfg.norm_pair.has_scale;
      p.has_offset = cfg.norm_pair.has_offset;
      p.has_bias = (cfg.op_flags & AFM_PF_OP_TRIATTN_HAS_BIAS) ? 1u : 0u;
      p.eps = pair_eps;
      p.mask_bias = (cfg.model_kind == AFM_PF_MODEL_BOLTZ2) ? -1e6f : -1e9f;
      const uint8_t* blk_ptr = slab + blk_base;
      p.ln_s = pf_off_ptr<float>(blk_ptr, ta.ln_s);
      p.ln_b = pf_off_ptr<float>(blk_ptr, ta.ln_b);
      p.w_q = pf_off_ptr(blk_ptr, ta.w_q);
      p.w_k = pf_off_ptr(blk_ptr, ta.w_k);
      p.w_v = pf_off_ptr(blk_ptr, ta.w_v);
      p.w_g = pf_off_ptr(blk_ptr, ta.w_g);
      p.w_b = pf_off_ptr(blk_ptr, ta.w_b);
      p.w_o = pf_off_ptr(blk_ptr, ta.w_o);
      p.b_g = p.has_bias ? pf_off_ptr<float>(blk_ptr, ta.b_g) : nullptr;
      p.b_o = p.has_bias ? pf_off_ptr<float>(blk_ptr, ta.b_o) : nullptr;
      const int32_t rc = pf_triattn_fwd_launch(
          p, active_z, ping, eff_seq_mask_u8, eff_pair_mask_2d_u8,
          scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
      if (rc != AFM_PF_OK) return rc;
    }
    return save_z_off(z_off, ping);
  };

  auto swap_bufs = [&](uint8_t* other_buf) {
    active_z = ping;
    ping = other_buf;
  };

  // Use a local scratch buffer for internal sublayer ping-pong so z_in is never mutated.
  uint8_t* z_alt = scratch;
  if (scratch_bytes < z_bytes_a) return AFM_PF_ERR_OOM;
  scratch += z_bytes_a;
  scratch_bytes -= z_bytes_a;
  ping = z_alt;

  if (blk.has_tm) {
    const uint64_t np_seam1 = (static_cast<uint64_t>(cfg.L) + 7ULL) & ~7ULL;
    const uint64_t L2_tm = static_cast<uint64_t>(cfg.L) * cfg.L;
    uint64_t m_b = 0, m_s1_b = 0, m2_b = 0, m3_b = 0, z2_b = 0, z3_b = 0;
    const uint64_t lp32_tm = (static_cast<uint64_t>(cfg.L) + 31ULL) & ~31ULL;
    uint64_t mx_q_b = 0, mx_s_b = 0, mx_q2_b = 0, mx_s2_b = 0;
    uint64_t mx_k1_need = 0, mx_ab_tail = 0, mx_ab_need = 0, tm_mxfp8_need = 0;
    const bool tm_sizes_ok =
        mul3(L2_tm, cfg.C_z_mid, 2ULL, &m_b) && align256_checked(m_b, &m_b) &&
        mul3(np_seam1 * np_seam1, cfg.C_z_mid, 2ULL, &m_s1_b) && align256_checked(m_s1_b, &m_s1_b) &&
        CheckedOffset::checked_mul(m_s1_b, 2ULL, &m2_b) &&
        CheckedOffset::checked_mul(m_s1_b, 3ULL, &m3_b) &&
        CheckedOffset::checked_mul(z_bytes_a, 2ULL, &z2_b) &&
        CheckedOffset::checked_mul(z_bytes_a, 3ULL, &z3_b) &&
        mul3(cfg.C_z_mid, cfg.L, lp32_tm, &mx_q_b) && align256_checked(mx_q_b, &mx_q_b) &&
        mul3(cfg.C_z_mid, cfg.L, lp32_tm >> 5, &mx_s_b) && align256_checked(mx_s_b, &mx_s_b) &&
        CheckedOffset::checked_mul(mx_q_b, 2ULL, &mx_q2_b) &&
        CheckedOffset::checked_mul(mx_s_b, 2ULL, &mx_s2_b) &&
        CheckedOffset::checked_add(m3_b, mx_q2_b, &mx_k1_need) &&
        CheckedOffset::checked_add(mx_k1_need, mx_s2_b, &mx_k1_need) &&
        CheckedOffset::checked_add(z2_b, m_b, &mx_ab_tail) &&
        CheckedOffset::checked_add(m2_b, std::max(mx_ab_tail, z3_b), &mx_ab_need);
    if (!tm_sizes_ok) return AFM_PF_ERR_OVERFLOW;
    tm_mxfp8_need = std::max(mx_k1_need, mx_ab_need);
    const bool has_t1b_tcll = save_any && (bwd_blk->tm_t_cll[0] != 0ULL || bwd_blk->tm_t_cll[1] != 0ULL);
    uint64_t seam1_sub_a = 0, seam1_need = 0;
    const bool seam1_sizes_ok =
        CheckedOffset::checked_add(z2_b, m2_b, &seam1_sub_a) &&
        CheckedOffset::checked_add(m3_b, std::max(z3_b, seam1_sub_a), &seam1_need);
    if (!seam1_sizes_ok) return AFM_PF_ERR_OVERFLOW;
    const bool seam1_cz_wide =
        (cfg.C_z == 128u || cfg.C_z == 256u || cfg.C_z == 320u ||
         cfg.C_z == 384u || cfg.C_z == 448u || cfg.C_z == 512u);
    const bool seam1_geom_ok =
        !use_v1 &&
        !has_t1b_tcll &&
        !save_internal_bounds &&
        !mask_excludes_megafuse &&
        (cfg.arch_id == 120u) &&
        seam1_cz_wide &&
        (cfg.C_z_mid >= 64u && cfg.C_z_mid <= cfg.C_z && (cfg.C_z_mid & 63u) == 0u) &&
        ptr_aligned(active_z, 16u) && ptr_aligned(z_alt, 16u) && ptr_aligned(next_z, 16u);
    const bool tm_mxfp8_ok =
        seam1_geom_ok &&
        (cfg.C_z == 128u || cfg.C_z == 256u) &&
        ((cfg.L & 7u) == 0u) &&
        !save_for_bwd &&
        (eff_pair_mask_2d_u8 == nullptr) &&
        (blk.tm_out.has_mxfp8 != 0u) &&
        ((cfg.op_flags & AFM_PF_OP_FAST_MXFP8) != 0ULL) &&
        ((cfg.op_flags & AFM_PF_OP_TRIMUL_MXFP8) != 0ULL) &&
        (scratch_bytes >= tm_mxfp8_need);
    const bool seam1_bf16_cz_ok =
        (cfg.C_z == 128u || cfg.C_z == 256u) ||
        ((cfg.C_z == 320u || cfg.C_z == 384u || cfg.C_z == 448u) &&
         ((cfg.L & 7u) == 0u));
    const bool seam1_ok =
        seam1_geom_ok &&
        seam1_bf16_cz_ok &&
        ((cfg.op_flags & (AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_FAST_FP8_F16)) == 0ULL) &&
        (scratch_bytes >= seam1_need);
    const bool seam_tmin_pt_ok =
        seam1_ok &&
        !blk.has_ta &&
        !skip_pair_trans &&
        (cfg.C_z == 256u) &&
        (blk.pair_trans.has_mxfp8 == 0u) &&
        (blk.pair_trans.is_swiglu != 0u) &&
        (blk.pair_trans.H > 0u && (blk.pair_trans.H & 63u) == 0u) &&
        ptr_aligned(z_out, 16u);
    if (tm_mxfp8_ok) {
      // Opt-in sm_120a MXFP8 TriMulOut K1+Contraction -> Seam 1 K3+K1 -> TM_in from_ab.
      const PfTriMulParams po = fill_tm_params(true, blk.tm_out);
      const PfTriMulParams pi = fill_tm_params(false, blk.tm_in);
      const uint8_t* blk_ptr = slab + blk_base;
      uint8_t* a_in_pl = scratch;
      uint8_t* b_in_pl = scratch + m_b;
      uint8_t* ctr_out_pl = scratch + 2ULL * m_b;
      uint8_t* a_q = scratch + 3ULL * m_b;
      uint8_t* b_q = a_q + mx_q_b;
      uint8_t* sa_u8 = b_q + mx_q_b;
      uint8_t* sb_u8 = sa_u8 + mx_s_b;
      mxfp8::MxFp8TriMulK1Params k1p{};
      k1p.z_in = active_z;
      k1p.ln_s = po.ln_in_s;
      k1p.ln_b = po.ln_in_b;
      k1p.w_lp_q = pf_off_ptr<uint8_t>(blk_ptr, blk.tm_out.w_lp_q);
      k1p.w_lg_q = pf_off_ptr<uint8_t>(blk_ptr, blk.tm_out.w_lg_q);
      k1p.w_rp_q = pf_off_ptr<uint8_t>(blk_ptr, blk.tm_out.w_rp_q);
      k1p.w_rg_q = pf_off_ptr<uint8_t>(blk_ptr, blk.tm_out.w_rg_q);
      k1p.sw_lp = pf_off_ptr<uint8_t>(blk_ptr, blk.tm_out.sw_lp);
      k1p.sw_lg = pf_off_ptr<uint8_t>(blk_ptr, blk.tm_out.sw_lg);
      k1p.sw_rp = pf_off_ptr<uint8_t>(blk_ptr, blk.tm_out.sw_rp);
      k1p.sw_rg = pf_off_ptr<uint8_t>(blk_ptr, blk.tm_out.sw_rg);
      k1p.b_lp = po.b_lp;
      k1p.b_lg = po.b_lg;
      k1p.b_rp = po.b_rp;
      k1p.b_rg = po.b_rg;
      k1p.seq_mask_u8 = eff_seq_mask_u8;
      k1p.pair_mask_2d = nullptr;
      k1p.out_a_q = a_q;
      k1p.out_b_q = b_q;
      k1p.out_sa_u8 = sa_u8;
      k1p.out_sb_u8 = sb_u8;
      k1p.L = cfg.L;
      k1p.Lp64 = static_cast<uint32_t>(lp32_tm);
      k1p.outgoing = 1u;
      k1p.norm_kind = po.norm_kind;
      k1p.norm_has_scale = po.has_scale;
      k1p.norm_has_offset = po.has_offset;
      k1p.eps = pair_eps;
      int32_t rc = mxfp8::launch_mxfp8_trimul_k1_producer(
          mxfp8::kPrecisionMxFp8F32, static_cast<int32_t>(cfg.C_z_mid),
          static_cast<int32_t>(cfg.C_z), k1p, dev, stream);
      if (rc != AFM_PF_OK) return rc;
      mxfp8::MxFp8TriMulCtrParams ctrp{};
      ctrp.a_q = a_q;
      ctrp.b_q = b_q;
      ctrp.s_a_u8 = sa_u8;
      ctrp.s_b_u8 = sb_u8;
      ctrp.residual_bf16 = nullptr;
      ctrp.out_bf16 = ctr_out_pl;
      ctrp.L = cfg.L;
      ctrp.Lp64 = static_cast<uint32_t>(lp32_tm);
      rc = mxfp8::launch_mxfp8_trimul_contraction(
          mxfp8::kPrecisionMxFp8F32, static_cast<int32_t>(cfg.C_z_mid), ctrp, dev, stream);
      if (rc != AFM_PF_OK) return rc;
      megafuse::Seam1LaunchParams s1p{};
      s1p.L = cfg.L;
      s1p.Ls = cfg.L;
      s1p.C_mid_out = cfg.C_z_mid;
      s1p.C_mid_in = cfg.C_z_mid;
      s1p.norm_kind_out = po.norm_kind;
      s1p.norm_has_scale_out = po.has_scale;
      s1p.norm_has_offset_out = po.has_offset;
      s1p.norm_kind_in = pi.norm_kind;
      s1p.norm_has_scale_in = pi.has_scale;
      s1p.norm_has_offset_in = pi.has_offset;
      s1p.add_res = 1u;
      s1p.transpose_in_planes = 0u;
      s1p.eps_out = pair_eps;
      s1p.eps_in_prev = pair_eps;
      s1p.eps_in_next = pair_eps;
      s1p.ctr_out = ctr_out_pl;
      s1p.z_in = active_z;
      s1p.ln_out_s = po.ln_out_s;
      s1p.ln_out_b = po.ln_out_b;
      s1p.ln_in_prev_s = po.ln_in_s;
      s1p.ln_in_prev_b = po.ln_in_b;
      s1p.w_op = po.w_op;
      s1p.w_og = po.w_og;
      s1p.b_op = po.b_op;
      s1p.b_og = po.b_og;
      s1p.seq_mask_u8 = eff_seq_mask_u8;
      s1p.pair_mask_2d = nullptr;
      s1p.z_mid_out = z_alt;
      s1p.ln_in_next_s = pi.ln_in_s;
      s1p.ln_in_next_b = pi.ln_in_b;
      s1p.w_lp = pi.w_lp;
      s1p.w_lg = pi.w_lg;
      s1p.w_rp = pi.w_rp;
      s1p.w_rg = pi.w_rg;
      s1p.b_lp = pi.b_lp;
      s1p.b_lg = pi.b_lg;
      s1p.b_rp = pi.b_rp;
      s1p.b_rg = pi.b_rg;
      s1p.out_a_planes = a_in_pl;
      s1p.out_b_planes = b_in_pl;
      rc = megafuse::launch_seam1_tm_out_k3_to_tm_in_k1(
          static_cast<int32_t>(cfg.C_z), s1p, dev, stream);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_trimul_fwd_from_ab_launch(
          pi, z_alt, a_in_pl, b_in_pl, cfg.L, next_z,
          ctr_out_pl, scratch_bytes - 2ULL * m_b, cublas_ws, cublas_ws_bytes, dev, stream);
      if (rc != AFM_PF_OK) return rc;
      if (out_counts) {
        ++out_counts->trimul_mxfp8_blocks;
        ++out_counts->seam1_blocks;
      }
      active_z = next_z;
      ping = z_alt;
    } else if (seam1_ok) {
      // Zero-roundtrip Seam 1 (sm_120a BF16, C_z in {128,256,320,384,448,512}, any L with Ls=align8(L)):
      // TM_out ctr -> SMEM K3+TM_in K1 -> TM_in from_ab (or fused TM_in K3 -> PairTrans for C_z=256).
      const PfTriMulParams po = fill_tm_params(true, blk.tm_out);
      const PfTriMulParams pi = fill_tm_params(false, blk.tm_in);
      uint8_t* a_in_pl = scratch;
      uint8_t* b_in_pl = scratch + m_s1_b;
      uint8_t* sub_ws = scratch + 2ULL * m_s1_b;
      const uint64_t sub_rem =
          (scratch_bytes - 3ULL * m_s1_b) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
      uint8_t* ctr_out_pl = sub_ws + sub_rem;
      uint32_t np_out = cfg.L;
      int32_t rc = pf_trimul_fwd_ctr_only_launch(
          po, active_z, ctr_out_pl, &np_out, eff_seq_mask_u8, eff_pair_mask_2d_u8,
          sub_ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
      if (rc != AFM_PF_OK) return rc;
      if (np_out > cfg.L) {
        if (cudaMemsetAsync(a_in_pl, 0, static_cast<size_t>(2ULL * m_s1_b), stream) != cudaSuccess) {
          return AFM_PF_ERR_CUDA;
        }
      }
      megafuse::Seam1LaunchParams s1p{};
      s1p.L = cfg.L;
      s1p.Ls = np_out;
      s1p.C_mid_out = cfg.C_z_mid;
      s1p.C_mid_in = cfg.C_z_mid;
      s1p.norm_kind_out = po.norm_kind;
      s1p.norm_has_scale_out = po.has_scale;
      s1p.norm_has_offset_out = po.has_offset;
      s1p.norm_kind_in = pi.norm_kind;
      s1p.norm_has_scale_in = pi.has_scale;
      s1p.norm_has_offset_in = pi.has_offset;
      s1p.add_res = 1u;
      s1p.transpose_in_planes = 0u;
      s1p.eps_out = pair_eps;
      s1p.eps_in_prev = pair_eps;
      s1p.eps_in_next = pair_eps;
      s1p.ctr_out = ctr_out_pl;
      s1p.z_in = active_z;
      s1p.ln_out_s = po.ln_out_s;
      s1p.ln_out_b = po.ln_out_b;
      s1p.ln_in_prev_s = po.ln_in_s;
      s1p.ln_in_prev_b = po.ln_in_b;
      s1p.w_op = po.w_op;
      s1p.w_og = po.w_og;
      s1p.b_op = po.b_op;
      s1p.b_og = po.b_og;
      s1p.seq_mask_u8 = eff_seq_mask_u8;
      s1p.pair_mask_2d = eff_pair_mask_2d_u8;
      s1p.z_mid_out = z_alt;
      s1p.ln_in_next_s = pi.ln_in_s;
      s1p.ln_in_next_b = pi.ln_in_b;
      s1p.w_lp = pi.w_lp;
      s1p.w_lg = pi.w_lg;
      s1p.w_rp = pi.w_rp;
      s1p.w_rg = pi.w_rg;
      s1p.b_lp = pi.b_lp;
      s1p.b_lg = pi.b_lg;
      s1p.b_rp = pi.b_rp;
      s1p.b_rg = pi.b_rg;
      s1p.out_a_planes = a_in_pl;
      s1p.out_b_planes = b_in_pl;
      rc = megafuse::launch_seam1_tm_out_k3_to_tm_in_k1(
          static_cast<int32_t>(cfg.C_z), s1p, dev, stream);
      if (rc != AFM_PF_OK) return rc;
      if (seam_tmin_pt_ok) {
        const PfTransOffsets& pt_f = blk.pair_trans;
        const uint8_t* blk_ptr_f = slab + blk_base;
        const auto* w_ab_f = static_cast<const uint8_t*>(pf_off_ptr(blk_ptr_f, pt_f.w_ab));
        rc = pf_trimul_fwd_ctr_only_from_ab_backend(
            cfg.L, cfg.C_z_mid, 0u, np_out, a_in_pl, b_in_pl, ctr_out_pl,
            cublas_ws, cublas_ws_bytes, dev, stream);
        if (rc == AFM_PF_OK) {
          PfSeamTmInPtArgs tp_args{};
          tp_args.L = cfg.L;
          tp_args.Ls = np_out;
          tp_args.C_z = cfg.C_z;
          tp_args.C_mid_in = cfg.C_z_mid;
          tp_args.H = pt_f.H;
          tp_args.norm_kind_pair = norm_kind_pair(cfg);
          tp_args.norm_has_scale_pair = cfg.norm_pair.has_scale;
          tp_args.norm_has_offset_pair = cfg.norm_pair.has_offset;
          tp_args.add_res = 1u;
          tp_args.eps_pair = pair_eps;
          tp_args.ctr_out = ctr_out_pl;
          tp_args.z_mid1_in = z_alt;
          tp_args.tm_ln_out_s = pi.ln_out_s;
          tp_args.tm_ln_out_b = pi.ln_out_b;
          tp_args.tm_ln_in_s = pi.ln_in_s;
          tp_args.tm_ln_in_b = pi.ln_in_b;
          tp_args.w_op = pi.w_op;
          tp_args.w_og = pi.w_og;
          tp_args.b_op = pi.b_op;
          tp_args.b_og = pi.b_og;
          tp_args.pt_ln_s = pf_off_ptr<float>(blk_ptr_f, pt_f.ln_s);
          tp_args.pt_ln_b = pf_off_ptr<float>(blk_ptr_f, pt_f.ln_b);
          tp_args.w_a = w_ab_f;
          tp_args.w_b = w_ab_f ? (w_ab_f + static_cast<uint64_t>(pt_f.H) * pt_f.C * 2ULL) : nullptr;
          tp_args.w_out = pf_off_ptr(blk_ptr_f, pt_f.w_out);
          tp_args.seq_mask_u8 = eff_seq_mask_u8;
          tp_args.pair_mask_2d = eff_pair_mask_2d_u8;
          tp_args.z_out = z_out;
          rc = pf_seam_tmin_k3_to_pt_backend(tp_args, dev, stream);
        }
        if (rc == AFM_PF_OK) {
          if (out_counts) {
            ++out_counts->seam1_blocks;
            ++out_counts->pairtrans_bf16_blocks;
          }
          return AFM_PF_OK;
        }
        if (rc != AFM_PF_ERR_UNSUPPORTED) return rc;
      }
      rc = pf_trimul_fwd_from_ab_launch(
          pi, z_alt, a_in_pl, b_in_pl, np_out, next_z,
          sub_ws, scratch_bytes - 2ULL * m_s1_b, cublas_ws, cublas_ws_bytes, dev, stream);
      if (rc != AFM_PF_OK) return rc;
      if (out_counts) ++out_counts->seam1_blocks;
      active_z = next_z;
      ping = z_alt;
    } else {
      const uint64_t z1_off = save_any ? bwd_blk->z_post_tm_out : 0ULL;
      const uint64_t z2_off = save_any ? bwd_blk->z_post_tm_in : 0ULL;
      const uint64_t t0_off = save_any ? bwd_blk->tm_t_cll[0] : 0ULL;
      const uint64_t t1_off = save_any ? bwd_blk->tm_t_cll[1] : 0ULL;
      int32_t rc = launch_tm(true, blk.tm_out, z1_off, t0_off);
      if (rc != AFM_PF_OK) return rc;
      active_z = z_alt;
      ping = next_z;

      rc = launch_tm(false, blk.tm_in, z2_off, t1_off);
      if (rc != AFM_PF_OK) return rc;
      swap_bufs(z_alt);
    }
  }
  if (blk.has_ta) {
    const uint64_t z3_off = save_any ? bwd_blk->z_post_ta_start : 0ULL;
    const uint64_t z4_off = save_any ? bwd_blk->z_post_ta_end : 0ULL;
    int32_t rc = launch_ta(false, blk.ta_start, z3_off);
    if (rc != AFM_PF_OK) return rc;
    uint8_t* other = (ping == next_z) ? z_alt : next_z;
    swap_bufs(other);

    rc = launch_ta(true, blk.ta_end, z4_off);
    if (rc != AFM_PF_OK) return rc;
    other = (ping == next_z) ? z_alt : next_z;
    swap_bufs(other);
  }

  if (out_pt_in) *out_pt_in = active_z;
  if (skip_pair_trans) return AFM_PF_OK;

  // PairTransition (always writes final result to z_out!).
  const PfTransOffsets& pt = blk.pair_trans;
  const uint8_t* blk_ptr = slab + blk_base;
  if (pt.has_mxfp8) {
    mxfp8::MxFp8PairSwiGluParams mp{};
    mp.num_tokens = cfg.L * cfg.L;
    mp.H = pt.H;
    mp.norm_kind = norm_kind_pair(cfg);
    mp.norm_has_scale = cfg.norm_pair.has_scale;
    mp.norm_has_offset = cfg.norm_pair.has_offset;
    mp.add_res = 1u;
    mp.eps = pair_eps;
    mp.z_in = active_z;
    mp.ln_s = pf_off_ptr<float>(blk_ptr, pt.ln_s);
    mp.ln_b = pf_off_ptr<float>(blk_ptr, pt.ln_b);
    mp.w_a_q = pf_off_ptr<uint8_t>(blk_ptr, pt.w_a_q);
    mp.w_b_q = pf_off_ptr<uint8_t>(blk_ptr, pt.w_b_q);
    mp.w_out_q = pf_off_ptr<uint8_t>(blk_ptr, pt.w_out_q);
    mp.sw_a = pf_off_ptr<uint8_t>(blk_ptr, pt.sw_a);
    mp.sw_b = pf_off_ptr<uint8_t>(blk_ptr, pt.sw_b);
    mp.sw_out = pf_off_ptr<uint8_t>(blk_ptr, pt.sw_out);
    mp.z_out = z_out;
    const int32_t mx_rc = mxfp8::launch_mxfp8_pair_swiglu(
        mxfp8::kPrecisionMxFp8F32, static_cast<int32_t>(cfg.C_z), mp, dev, stream);
    if (mx_rc == AFM_PF_OK && out_counts) ++out_counts->pairtrans_mxfp8_blocks;
    return mx_rc;
  }
  const uint64_t L2_pt = static_cast<uint64_t>(cfg.L) * cfg.L;
  const bool use_wide_pt =
      (cfg.arch_id == 120u) &&
      !save_internal_bounds &&
      !mask_excludes_megafuse &&
      // C_z==256 without Seam 2.5 (e.g. ESMFold2) is faster on BM=32 pt_swiglu_tc_fused_kernel<256>
      // than BM=16 pair_trans_wide_sm120a (204 ms vs 262.8 ms on PRO 6000). For C_z >= 256 at
      // L^2 >= 16384 (OpenDDE-v2 C=512, ESMFold2 C=256), bypass wide_pt into chunked cuBLAS
      // pf_trans_fwd_launch (keeps wide_pt for smaller L < 128, C_z 320..512).
      !(cfg.C_z >= 256u && L2_pt >= 16384ULL) &&
      (pt.C >= 320u && pt.C <= 512u && (pt.C & 63u) == 0u) &&
      (pt.H >= 64u && (pt.H & 63u) == 0u) &&
      ptr_aligned(active_z, 16u) && ptr_aligned(z_out, 16u);
  if (use_wide_pt) {
    megafuse::PairTransWideParams wp{};
    wp.num_tokens = static_cast<uint64_t>(cfg.L) * cfg.L;
    wp.L = cfg.L;
    wp.H = pt.H;
    wp.is_swiglu = pt.is_swiglu;
    wp.norm_kind = norm_kind_pair(cfg);
    wp.norm_has_scale = cfg.norm_pair.has_scale;
    wp.norm_has_offset = cfg.norm_pair.has_offset;
    wp.add_res = 1u;
    wp.eps = pair_eps;
    wp.z_in = active_z;
    wp.ln_s = pf_off_ptr<float>(blk_ptr, pt.ln_s);
    wp.ln_b = pf_off_ptr<float>(blk_ptr, pt.ln_b);
    const auto* w_ab_ptr = static_cast<const uint8_t*>(pf_off_ptr(blk_ptr, pt.w_ab));
    wp.w_a = w_ab_ptr;
    wp.w_b = (pt.is_swiglu && w_ab_ptr)
                 ? (w_ab_ptr + static_cast<uint64_t>(pt.H) * pt.C * 2ULL)
                 : nullptr;
    wp.b_1 = pf_off_ptr<float>(blk_ptr, pt.b_1);
    wp.w_out = pf_off_ptr(blk_ptr, pt.w_out);
    wp.b_2 = pf_off_ptr<float>(blk_ptr, pt.b_2);
    wp.seq_mask_u8 = eff_seq_mask_u8;
    wp.pair_mask_2d = eff_pair_mask_2d_u8;
    wp.z_out = z_out;
    wp.ln_stats_out = nullptr;
    const int32_t wp_rc = megafuse::launch_pair_trans_wide_sm120a(
        static_cast<int32_t>(pt.C), wp, dev, stream);
    if (wp_rc == AFM_PF_OK && out_counts) ++out_counts->pairtrans_bf16_blocks;
    return wp_rc;
  }
#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 90)
  if (cfg.arch_id == 90u && pf_hopper_wide_enabled(stream) && pt.is_swiglu != 0u && !save_internal_bounds &&
      afm_sm90a_wide_swiglu_eligible(90, static_cast<uint32_t>(L2_pt), pt.C, pt.H)) {
    const auto* hw_ops = tc2::trunk::tc2_get_sm90a_wide_diff_ops();
    const uint64_t tok_h_b = static_cast<uint64_t>(pt.H) * 2ULL;
    const uint64_t tok_c_b = static_cast<uint64_t>(pt.C) * 2ULL;
    if (hw_ops && hw_ops->wide_swiglu_up && scratch_bytes >= (tok_h_b + tok_c_b + 512ULL)) {
      uint64_t chunk_t = std::min<uint64_t>(
          L2_pt, std::min<uint64_t>(kPfTransChunkTokens, scratch_bytes / (tok_h_b + tok_c_b + 512ULL)));
      while (chunk_t > 1ULL) {
        uint64_t hb = 0ULL, db = 0ULL;
        if (align256_checked(chunk_t * tok_h_b, &hb) &&
            align256_checked(chunk_t * tok_c_b, &db) &&
            hb + db <= scratch_bytes) {
          break;
        }
        chunk_t >>= 1;
      }
      uint64_t h_b = 0ULL, d_b = 0ULL;
      if (chunk_t > 0ULL &&
          align256_checked(chunk_t * tok_h_b, &h_b) &&
          align256_checked(chunk_t * tok_c_b, &d_b) &&
          h_b + d_b <= scratch_bytes) {
        const auto* w_ab_ptr = static_cast<const uint8_t*>(pf_off_ptr(blk_ptr, pt.w_ab));
        const void* w_a = w_ab_ptr;
        const void* w_b = w_ab_ptr ? (w_ab_ptr + static_cast<uint64_t>(pt.H) * pt.C * 2ULL) : nullptr;
        const void* w_out = pf_off_ptr(blk_ptr, pt.w_out);
        const float* ln_s = pf_off_ptr<float>(blk_ptr, pt.ln_s);
        const float* ln_b = pf_off_ptr<float>(blk_ptr, pt.ln_b);
        uint8_t* h_ws = scratch;
        uint8_t* delta_ws = scratch + h_b;
        bool fell_back = false;
        PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
        if (blas && w_a && w_b && w_out) {
          for (uint64_t t0 = 0ULL; t0 < L2_pt; t0 += chunk_t) {
            const uint64_t nt = std::min<uint64_t>(chunk_t, L2_pt - t0);
            AfmSm90aWideSwigluParams wp{};
            wp.M = static_cast<uint32_t>(nt);
            wp.C_z = pt.C;
            wp.H = pt.H;
            wp.norm_kind = norm_kind_pair(cfg);
            wp.has_scale = cfg.norm_pair.has_scale;
            wp.has_offset = cfg.norm_pair.has_offset;
            wp.eps = pair_eps;
            wp.ln_s = ln_s;
            wp.ln_b = ln_b;
            wp.x_in = active_z + t0 * tok_c_b;
            wp.w_a = w_a;
            wp.w_b = w_b;
            wp.h_out = h_ws;
            const int32_t hrc = hw_ops->wide_swiglu_up(wp, stream);
            if (hrc != AFM_PF_OK) {
              if (t0 == 0ULL) {
                fell_back = true;
                break;
              }
              return hrc;
            }
            const int32_t grc = pf_rm_gemm_nt_bf16(
                blas.get(), static_cast<int>(nt), static_cast<int>(pt.C), static_cast<int>(pt.H),
                h_ws, static_cast<int>(pt.H), w_out, static_cast<int>(pt.H),
                delta_ws, static_cast<int>(pt.C));
            if (grc != AFM_PF_OK) return grc;
            const int32_t rrc = pf_gated_residual_launch(
                active_z + t0 * tok_c_b, delta_ws, nullptr, nullptr, nullptr,
                z_out + t0 * tok_c_b, nt, pt.C, stream);
            if (rrc != AFM_PF_OK) return rrc;
          }
          if (!fell_back) {
            if (out_counts) ++out_counts->pairtrans_bf16_blocks;
            return AFM_PF_OK;
          }
        }
      }
    }
  }
#endif
  PfTransParams tp{};
  tp.num_tokens = static_cast<uint64_t>(cfg.L) * cfg.L;
  tp.C = pt.C;
  tp.H = pt.H;
  tp.is_swiglu = pt.is_swiglu;
  tp.has_adaln = 0u;
  tp.norm_kind = norm_kind_pair(cfg);
  tp.has_scale = cfg.norm_pair.has_scale;
  tp.has_offset = cfg.norm_pair.has_offset;
  tp.eps = pair_eps;
  tp.ln_s = pf_off_ptr<float>(blk_ptr, pt.ln_s);
  tp.ln_b = pf_off_ptr<float>(blk_ptr, pt.ln_b);
  tp.w_ab = pf_off_ptr(blk_ptr, pt.w_ab);
  tp.w_out = pf_off_ptr(blk_ptr, pt.w_out);
  tp.b_1 = pf_off_ptr<float>(blk_ptr, pt.b_1);
  tp.b_2 = pf_off_ptr<float>(blk_ptr, pt.b_2);
  const int32_t rc = pf_trans_fwd_launch(
      tp, active_z, nullptr, z_out, nullptr,
      scratch, scratch_bytes, cublas_ws, cublas_ws_bytes, dev, stream);
  if (rc == AFM_PF_OK && out_counts) ++out_counts->pairtrans_bf16_blocks;
  return rc;
}
#endif  // AFM_PF_HAS_CUDA

}  // namespace

PairMaskResolution pf_resolve_pair_masks(
    uint64_t op_flags,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d_u8) noexcept {
  PairMaskResolution r{};
  r.all_valid = (op_flags & AFM_PF_OP_MASK_ALL_VALID) != 0ULL;
  r.sep_padded = (op_flags & AFM_PF_OP_MASK_SEPARABLE_PADDED) != 0ULL;
  r.preserve_invalid = (op_flags & AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL) != 0ULL;
  if (r.all_valid) {
    r.eff_seq_mask = nullptr;
    r.eff_pair_mask = nullptr;
  } else if (r.sep_padded && seq_mask_u8 != nullptr) {
    r.eff_seq_mask = seq_mask_u8;
    r.eff_pair_mask = nullptr;
  } else {
    r.eff_seq_mask = seq_mask_u8;
    r.eff_pair_mask = pair_mask_2d_u8;
  }
  return r;
}

PfPairRouteDecision pf_decide_pair_route(
    const AfmPfConfig& cfg,
    const PfBlockLayout& blk,
    const PairMaskResolution& pm) noexcept {
  PfPairRouteDecision d{};
  uint32_t reason = AFM_PF_FALLBACK_NONE;
  if (cfg.C_z != 128u) reason |= AFM_PF_FALLBACK_C_Z_NOT_128;
  if (blk.has_v1_pair_c128 == 0u) reason |= AFM_PF_FALLBACK_NO_V1_SLAB;
  if (pm.eff_pair_mask != nullptr) reason |= AFM_PF_FALLBACK_HAS_PAIR_MASK_2D;
  if (cfg.norm_pair.kind != AFM_PF_NORM_LN) reason |= AFM_PF_FALLBACK_UNSUPPORTED_NORM;
  if ((cfg.op_flags & AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE) != 0ULL &&
      (cfg.arch_id != 120u || cfg.L > 1920u)) {
    reason |= AFM_PF_FALLBACK_END_BIAS_NO_T;
  }
  if (!v1_pair_c128_geom_ok(cfg.arch_id, cfg.L)) reason |= AFM_PF_FALLBACK_GEOM_OR_ARCH;
  // triattn_sm120a_v6 zeros invalid outputs including residuals; when invalid positions
  // may exist and the caller requires preserving input residuals, stay on the generic path.
  if (!pm.all_valid && pm.preserve_invalid &&
      (pm.sep_padded || pm.eff_seq_mask != nullptr || pm.eff_pair_mask != nullptr)) {
    reason |= AFM_PF_FALLBACK_PRESERVE_INVALID_RESIDUAL;
  }
  d.fallback_reason = reason;
  d.use_v1 = (reason == AFM_PF_FALLBACK_NONE);
  if (d.use_v1) {
    d.route_kind = v1_route_kind_for_arch(cfg.arch_id);
  } else {
    d.route_kind = (cfg.C_z >= 256u) ? AFM_PF_ROUTE_GENERIC_C256 : AFM_PF_ROUTE_GENERIC_C128;
  }
  return d;
}

int32_t pf_get_last_route_stats(AfmPfRouteStats* out_stats) noexcept {
  if (!out_stats) return AFM_PF_ERR_INVALID_ARG;
  *out_stats = g_last_route_stats_v2.base;
  out_stats->struct_bytes = sizeof(AfmPfRouteStats);
  return AFM_PF_OK;
}

int32_t pf_get_last_route_stats_v2(PfRouteStatsV2* out_stats) noexcept {
  if (!out_stats) return AFM_PF_ERR_INVALID_ARG;
  *out_stats = g_last_route_stats_v2;
  out_stats->base.struct_bytes = sizeof(AfmPfRouteStats);
  return AFM_PF_OK;
}

int32_t pf_validate_config(const AfmPfConfig& cfg) noexcept {
  if (cfg.struct_bytes != sizeof(AfmPfConfig)) return AFM_PF_ERR_INVALID_ARG;
  if (!is_valid_arch(cfg.arch_id)) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if (cfg.model_kind < AFM_PF_MODEL_AF3 || cfg.model_kind > AFM_PF_MODEL_DIFFUSION) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (cfg.num_blocks == 0u || cfg.num_blocks > AFM_PF_MAX_BLOCKS) return AFM_PF_ERR_INVALID_ARG;
  if (cfg.L == 0u || cfg.L > AFM_PF_MAX_L) return AFM_PF_ERR_INVALID_ARG;
  if (cfg.B_samples == 0u || cfg.B_samples > AFM_PF_MAX_BATCH) return AFM_PF_ERR_INVALID_ARG;
  if (cfg.N_msa > AFM_PF_MAX_MSA) return AFM_PF_ERR_INVALID_ARG;
  if ((cfg.op_flags & ~AFM_PF_OP_VALID_MASK) != 0ULL) return AFM_PF_ERR_INVALID_ARG;
  // Reject flags without a generic trunk implementation so they never silently fall back.
  if ((cfg.op_flags & AFM_PF_OP_BOLTZGEN_MINIFORMER) != 0ULL) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  const bool is_diff = (cfg.model_kind == AFM_PF_MODEL_DIFFUSION);
  const bool is_msa = (cfg.model_kind == AFM_PF_MODEL_MSA_PAIRFORMER);
  const bool single_apb_flag = (cfg.op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL;
  const bool single_seq_fp32 = (cfg.op_flags & AFM_PF_OP_SINGLE_SEQ_FP32) != 0ULL;
  const bool single_trans_fp32 = (cfg.op_flags & AFM_PF_OP_SINGLE_TRANS_FP32) != 0ULL;
  if (single_seq_fp32) {
    if (is_diff || is_msa) return AFM_PF_ERR_UNSUPPORTED;
    if (!single_apb_flag || cfg.C_s == 0u) return AFM_PF_ERR_INVALID_ARG;
  }
  if (single_trans_fp32 && (is_diff || is_msa || !single_apb_flag || cfg.C_s == 0u)) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  if ((cfg.op_flags & AFM_PF_OP_BOLTZGEN_DOUBLE_GATE) != 0ULL &&
      cfg.model_kind != AFM_PF_MODEL_DIFFUSION) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  if ((cfg.op_flags & (AFM_PF_OP_ATOM_KV_CHAINED |
                       AFM_PF_OP_ATOM_KV_PARALLEL |
                       AFM_PF_OP_ATOM_SWA_ROPE)) != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if ((cfg.op_flags & AFM_PF_OP_FAST_MXFP8) != 0ULL &&
      (cfg.op_flags & AFM_PF_OP_FAST_FP8_F16) != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if ((cfg.op_flags & AFM_PF_OP_FAST_MXFP8) != 0ULL && cfg.arch_id < 120u) {
    return AFM_PF_ERR_UNSUPPORTED_ARCH;
  }
  if ((cfg.op_flags & AFM_PF_OP_TRIMUL_MXFP8) != 0ULL) {
    if ((cfg.op_flags & AFM_PF_OP_FAST_MXFP8) == 0ULL ||
        (cfg.op_flags & AFM_PF_OP_FAST_FP8_F16) != 0ULL) {
      return AFM_PF_ERR_INVALID_ARG;
    }
    if (cfg.arch_id < 120u) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  }
  if ((cfg.op_flags & (AFM_PF_OP_FAST_FP8_F16 | AFM_PF_OP_COMP_HBM_STORAGE)) != 0ULL &&
      cfg.arch_id < 89u) {
    return AFM_PF_ERR_UNSUPPORTED_ARCH;
  }
  if ((cfg.op_flags & AFM_PF_OP_MASK_ALL_VALID) != 0ULL &&
      (cfg.op_flags & AFM_PF_OP_MASK_SEPARABLE_PADDED) != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (cfg._pad0 != 0u || !is_zero_u32_array(cfg.reserved + 4, 4)) return AFM_PF_ERR_INVALID_ARG;
  if (cfg.reserved[3] != 0u && cfg.reserved[3] != 2u && cfg.reserved[3] != 4u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(std::isfinite(cfg.ln_eps_f32) && cfg.ln_eps_f32 > 0.0f)) return AFM_PF_ERR_INVALID_ARG;
  if (!validate_norm_desc(cfg.norm_pair) ||
      !validate_norm_desc(cfg.norm_single) ||
      !validate_norm_desc(cfg.norm_msa)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (cfg.trans_factor != 2u && cfg.trans_factor != 4u) return AFM_PF_ERR_INVALID_ARG;

  const bool has_adaln = (cfg.op_flags & AFM_PF_OP_SINGLE_ADALN) != 0ULL;
  const bool precomp_bias = (cfg.op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL;
  const bool per_blk_bias = (cfg.op_flags & AFM_PF_OP_SINGLE_PER_BLOCK_BIAS) != 0ULL;
  const bool win_cond = (cfg.op_flags & AFM_PF_OP_DIFF_WINDOWED_COND) != 0ULL;
  const bool diff_scond_bcast = (cfg.op_flags & AFM_PF_OP_DIFF_SCOND_BROADCAST_B) != 0ULL;
  const bool diff_precomp_e4m3 = (cfg.op_flags & AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS) != 0ULL;
  const bool diff_qk_norm = (cfg.op_flags & AFM_PF_OP_DIFF_QK_NORM) != 0ULL;
  const bool diff_post_ln = (cfg.op_flags & AFM_PF_OP_DIFF_POST_LNORM) != 0ULL;
  const bool diff_swap_ab = (cfg.op_flags & AFM_PF_OP_DIFF_SWIGLU_SWAP_AB) != 0ULL;
  const bool is_double_gate = (cfg.op_flags & AFM_PF_OP_BOLTZGEN_DOUBLE_GATE) != 0ULL;
  const bool is_swiglu = (cfg.op_flags & AFM_PF_OP_TRANS_SWIGLU) != 0ULL;
  if (!is_diff && (has_adaln || precomp_bias || per_blk_bias || win_cond ||
                   diff_scond_bcast || diff_precomp_e4m3 ||
                   diff_qk_norm || diff_post_ln || diff_swap_ab)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!is_diff && cfg.reserved[2] != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (cfg.reserved[2] != 0u && (!is_valid_cs(cfg.reserved[2]) || !has_adaln)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const bool single_apb = (cfg.op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL;
  if (cfg.reserved[3] != 0u && !single_apb && !is_diff) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (is_diff && (cfg.op_flags & AFM_PF_OP_TRIMUL_MXFP8) != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if ((is_double_gate || diff_swap_ab) && !is_swiglu) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if ((is_double_gate || diff_qk_norm || diff_post_ln) && !has_adaln) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  if (diff_precomp_e4m3 && !precomp_bias) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const bool skip_tm = (cfg.op_flags & AFM_PF_OP_SKIP_TRIMUL) != 0ULL;
  const bool skip_ta = (cfg.op_flags & AFM_PF_OP_SKIP_TRIATTN) != 0ULL;

  // Pair dimensions.
  if (cfg.C_z == 0u) {
    if (!(is_diff && precomp_bias)) return AFM_PF_ERR_INVALID_ARG;
    if (cfg.C_z_mid != 0u || cfg.H_tri != 0u || cfg.D_tri != 0u) return AFM_PF_ERR_INVALID_ARG;
  } else {
    if (!is_valid_cz(cfg.C_z)) return AFM_PF_ERR_INVALID_ARG;
    if (!is_diff) {
      if (skip_tm) {
        if (cfg.C_z_mid != 0u) return AFM_PF_ERR_INVALID_ARG;
      } else if (!is_valid_cz(cfg.C_z_mid)) {
        return AFM_PF_ERR_INVALID_ARG;
      }
      if (skip_ta) {
        if (cfg.H_tri != 0u || cfg.D_tri != 0u) return AFM_PF_ERR_INVALID_ARG;
      } else {
        const uint64_t hd_tri = static_cast<uint64_t>(cfg.H_tri) * cfg.D_tri;
        if (!is_valid_tri_h(cfg.H_tri) ||
            !is_valid_tri_d(cfg.D_tri) ||
            hd_tri == 0ULL || (hd_tri & 31ULL) != 0ULL) {
          return AFM_PF_ERR_INVALID_ARG;
        }
      }
    }
  }

  // Single / Diffusion token dimensions.
  if (!is_valid_cs(cfg.C_s)) return AFM_PF_ERR_INVALID_ARG;
  if (win_cond && !diff_supports_windowed_cond(cfg)) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  if (single_apb || is_diff) {
    if (cfg.C_s == 0u) return AFM_PF_ERR_INVALID_ARG;
    if (!is_valid_hs(cfg.H_s) ||
        !is_valid_ds(cfg.D_s) ||
        static_cast<uint64_t>(cfg.H_s) * cfg.D_s != cfg.C_s) {
      return AFM_PF_ERR_INVALID_ARG;
    }
  } else if (cfg.C_s == 0u) {
    if (cfg.H_s != 0u || cfg.D_s != 0u) return AFM_PF_ERR_INVALID_ARG;
  }

  // MSA dimensions.
  if (!is_valid_cm(cfg.C_m)) return AFM_PF_ERR_INVALID_ARG;
  if (is_msa) {
    if (cfg.C_m == 0u || cfg.C_z == 0u) return AFM_PF_ERR_INVALID_ARG;
    if (cfg.H_m != 8u || (cfg.D_m != 8u && cfg.D_m != 32u)) return AFM_PF_ERR_INVALID_ARG;
  } else if (cfg.C_m == 0u) {
    if (cfg.H_m != 0u || cfg.D_m != 0u) return AFM_PF_ERR_INVALID_ARG;
  }

  return AFM_PF_OK;
}

int32_t pf_compute_layout(
    const AfmPfConfig& cfg,
    PfBlockLayout* out_blk,
    AfmPfSizes* out_sizes,
    PfBlockTapeLayout* out_tape) noexcept {
  const int32_t vst = pf_validate_config(cfg);
  if (vst != AFM_PF_OK) {
    if (out_sizes) {
      *out_sizes = AfmPfSizes{};
      out_sizes->struct_bytes = sizeof(AfmPfSizes);
      out_sizes->status = vst;
    }
    return vst;
  }

  const bool is_diff = (cfg.model_kind == AFM_PF_MODEL_DIFFUSION);
  const bool is_msa = (cfg.model_kind == AFM_PF_MODEL_MSA_PAIRFORMER);
  const bool skip_tm = (cfg.op_flags & AFM_PF_OP_SKIP_TRIMUL) != 0ULL;
  const bool skip_ta = (cfg.op_flags & AFM_PF_OP_SKIP_TRIATTN) != 0ULL;
  const bool is_swiglu = (cfg.op_flags & AFM_PF_OP_TRANS_SWIGLU) != 0ULL;
  const bool single_apb = (cfg.op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL || is_diff;
  const bool has_adaln = (cfg.op_flags & AFM_PF_OP_SINGLE_ADALN) != 0ULL;
  const bool precomp_bias = (cfg.op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL;
  const bool tm_bias = (cfg.op_flags & AFM_PF_OP_TRIMUL_HAS_BIAS) != 0ULL;
  const bool ta_bias = (cfg.op_flags & AFM_PF_OP_TRIATTN_HAS_BIAS) != 0ULL;
  const bool opm_lr_bias = (cfg.op_flags & AFM_PF_OP_OPM_HAS_LR_BIAS) != 0ULL;
  const bool opm_out_bias = (cfg.op_flags & AFM_PF_OP_OPM_HAS_OUT_BIAS) != 0ULL;

  PfBlockLayout blk{};
  blk.data_offset = AFM_PF_ALIGN;  // sizeof(PfSlabHeader) == 256.
  blk.has_tm = (!is_diff && cfg.C_z > 0u && !skip_tm) ? 1u : 0u;
  blk.has_ta = (!is_diff && cfg.C_z > 0u && !skip_ta) ? 1u : 0u;
  blk.has_pair_trans = (!is_diff && cfg.C_z > 0u) ? 1u : 0u;
  blk.has_single = single_apb ? 1u : 0u;
  blk.has_msa = is_msa ? 1u : 0u;
  blk.has_v1_pair_c128 =
      (blk.has_tm && blk.has_ta && cfg.C_z == 128u && cfg.C_z_mid == 128u &&
       cfg.H_tri == 4u && cfg.D_tri == 32u && cfg.norm_pair.kind == AFM_PF_NORM_LN)
          ? 1u
          : 0u;
  const bool has_quant_fwd =
      (cfg.op_flags & (AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_FAST_FP8_F16)) != 0ULL;
  const bool has_comp_tm_fwd =
      blk.has_tm && ((cfg.op_flags & AFM_PF_OP_COMP_HBM_STORAGE) != 0ULL);
  const bool single_seq_fp32 = (cfg.op_flags & AFM_PF_OP_SINGLE_SEQ_FP32) != 0ULL;
  const bool single_trans_fp32 =
      single_seq_fp32 || ((cfg.op_flags & AFM_PF_OP_SINGLE_TRANS_FP32) != 0ULL);
  const bool bwd_ta_ok = !blk.has_ta || (cfg.D_tri <= 64u && cfg.H_tri <= 16u);
  blk.bwd_supported =
      (!is_diff && !is_msa && cfg.C_z > 0u && !has_quant_fwd && !has_comp_tm_fwd &&
       !single_seq_fp32 && !single_trans_fp32 && bwd_ta_ok)
          ? 1u
          : 0u;

  CheckedOffset cur(0);
  const bool want_tm_mxfp8 = pf_can_reserve_tm_mxfp8(cfg, blk.has_tm != 0u);
  if (blk.has_tm) {
    if (!layout_trimul(cur, cfg.C_z, cfg.C_z_mid, tm_bias, &blk.tm_out, want_tm_mxfp8) ||
        !layout_trimul(cur, cfg.C_z, cfg.C_z_mid, tm_bias, &blk.tm_in, want_tm_mxfp8)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  }
  if (blk.has_ta) {
    if (!layout_triattn(cur, cfg.C_z, cfg.H_tri, cfg.D_tri, ta_bias, &blk.ta_start) ||
        !layout_triattn(cur, cfg.C_z, cfg.H_tri, cfg.D_tri, ta_bias, &blk.ta_end)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  }
  if (blk.has_v1_pair_c128) {
    const uint64_t v1_bytes = tc2::trunk::wl_block_bytes(cfg.arch_id);
    uint64_t v1_a = 0;
    if (!align256_checked(v1_bytes, &v1_a) ||
        !checked_alloc_field(cur, v1_a, &blk.v1_pair_off)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    blk.v1_pair_bytes = v1_bytes;
  }
  if (blk.has_pair_trans) {
    if (!layout_trans(cur, cfg.C_z, cfg.trans_factor, is_swiglu, false, &blk.pair_trans)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    const bool want_mxfp8 =
        (cfg.arch_id == 120u) &&
        ((cfg.op_flags & AFM_PF_OP_FAST_MXFP8) != 0ULL) &&
        is_swiglu &&
        (cfg.C_z >= 64u && cfg.C_z <= 512u && (cfg.C_z & 63u) == 0u) &&
        (blk.pair_trans.H >= 64u && (blk.pair_trans.H & 63u) == 0u);
    if (want_mxfp8) {
      const uint64_t c = cfg.C_z;
      const uint64_t h = blk.pair_trans.H;
      const uint64_t hc = h * c;
      if (!checked_alloc_field(cur, hc, &blk.pair_trans.w_a_q) ||
          !checked_alloc_field(cur, hc, &blk.pair_trans.w_b_q) ||
          !checked_alloc_field(cur, hc, &blk.pair_trans.w_out_q) ||
          !checked_alloc_field(cur, hc >> 5, &blk.pair_trans.sw_a) ||
          !checked_alloc_field(cur, hc >> 5, &blk.pair_trans.sw_b) ||
          !checked_alloc_field(cur, hc >> 5, &blk.pair_trans.sw_out)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      blk.pair_trans.has_mxfp8 = 1u;
      blk.pair_trans.total_bytes = cur.value() - blk.pair_trans.base_off;
    }
  }
  if (blk.has_single) {
    const bool has_z_proj = (cfg.C_z > 0u && !precomp_bias);
    const bool has_q_bias = (cfg.op_flags & AFM_PF_OP_SINGLE_Q_BIAS) != 0ULL;
    const bool has_go_bias = (cfg.op_flags & AFM_PF_OP_SINGLE_GO_BIAS) != 0ULL;
    const bool has_qk_norm = is_diff && ((cfg.op_flags & AFM_PF_OP_DIFF_QK_NORM) != 0ULL);
    const bool is_double_gate = is_diff && ((cfg.op_flags & AFM_PF_OP_BOLTZGEN_DOUBLE_GATE) != 0ULL);
    const bool has_post_ln = is_diff && ((cfg.op_flags & AFM_PF_OP_DIFF_POST_LNORM) != 0ULL);
    const uint32_t c_s_cond = is_diff ? afm_pf_get_c_s_cond(&cfg) : cfg.C_s;
    const uint32_t st_tf = afm_pf_get_single_trans_factor(&cfg);
    if (!layout_single_apb(
            cur, cfg.C_s, cfg.C_z, cfg.H_s, cfg.D_s,
            has_z_proj, has_adaln, has_q_bias, has_go_bias, &blk.single_apb,
            c_s_cond, has_qk_norm, false, false, false, single_seq_fp32) ||
        !layout_trans(cur, cfg.C_s, st_tf, is_swiglu, has_adaln, &blk.single_trans,
                      c_s_cond, is_double_gate, has_post_ln, single_trans_fp32)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    // W12: Blackwell sm_120a double-gate MXFP8 FFW slab reservation enabled.
    // Kernel, packer, and dispatcher paths are wired for w_v_q/sw_v.
    const bool allow_dg_mxfp8 = true;
    const bool want_diff_ffw_mxfp8 =
        is_diff &&
        (!is_double_gate || allow_dg_mxfp8) &&
        (cfg.arch_id == 120u) &&
        ((cfg.op_flags & AFM_PF_OP_FAST_MXFP8) != 0ULL) &&
        ((cfg.op_flags & AFM_PF_OP_SINGLE_TRANS_FP32) == 0ULL) &&
        is_swiglu &&
        (cfg.C_s >= 64u && cfg.C_s <= 1024u && (cfg.C_s & 63u) == 0u) &&
        (blk.single_trans.H >= 64u && (blk.single_trans.H & 63u) == 0u);
    if (want_diff_ffw_mxfp8) {
      const uint64_t c = cfg.C_s;
      const uint64_t h = blk.single_trans.H;
      const uint64_t hc = h * c;
      if (!checked_alloc_field(cur, hc, &blk.single_trans.w_a_q) ||
          !checked_alloc_field(cur, hc, &blk.single_trans.w_b_q) ||
          (is_double_gate && !checked_alloc_field(cur, hc, &blk.single_trans.w_v_q)) ||
          !checked_alloc_field(cur, hc, &blk.single_trans.w_out_q) ||
          !checked_alloc_field(cur, hc >> 5, &blk.single_trans.sw_a) ||
          !checked_alloc_field(cur, hc >> 5, &blk.single_trans.sw_b) ||
          (is_double_gate && !checked_alloc_field(cur, hc >> 5, &blk.single_trans.sw_v)) ||
          !checked_alloc_field(cur, hc >> 5, &blk.single_trans.sw_out)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      blk.single_trans.has_mxfp8 = 1u;
      blk.single_trans.total_bytes = cur.value() - blk.single_trans.base_off;
    }
  }
  if (blk.has_msa) {
    if (!layout_msa_opm(cur, cfg.C_m, cfg.C_z, opm_lr_bias, opm_out_bias, &blk.msa_opm) ||
        !layout_msa_pwa(cur, cfg.C_m, cfg.C_z, cfg.H_m, cfg.D_m, &blk.msa_pwa) ||
        !layout_trans(cur, cfg.C_m, cfg.trans_factor, is_swiglu, false, &blk.msa_trans)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  }

  cur = cur.align_up(AFM_PF_ALIGN);
  if (!cur.ok() || cur.value() == 0ULL) return AFM_PF_ERR_OVERFLOW;
  blk.block_stride_bytes = cur.value();

  uint64_t all_blks = 0;
  uint64_t total_slab = 0;
  if (!CheckedOffset::checked_mul(blk.block_stride_bytes, cfg.num_blocks, &all_blks) ||
      !CheckedOffset::checked_add(blk.data_offset, all_blks, &total_slab) ||
      !align256_checked(total_slab, &total_slab)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  blk.total_slab_bytes = total_slab;

  // Forward scratch sizing (overflow-checked, strictly 256B aligned, no N*L^2!).
  const uint64_t L = cfg.L;
  const uint64_t L2 = L * L;
  const uint64_t B = cfg.B_samples;
  const uint64_t N = (cfg.N_msa > 0u) ? cfg.N_msa : 1u;

  uint64_t fwd_ws = 0;
  uint64_t ping_pair = 0, ping_single = 0, ping_msa = 0;
  if (cfg.C_z > 0u) {
    uint64_t zb = 0;
    if (!mul3(L2, cfg.C_z, 2ULL, &zb) || !align256_checked(zb, &zb)) return AFM_PF_ERR_OVERFLOW;
    if (!CheckedOffset::checked_mul(zb, 2ULL, &ping_pair)) return AFM_PF_ERR_OVERFLOW;
  }
  if (blk.has_single) {
    uint64_t sb = 0;
    const uint64_t s_elem_b = single_seq_fp32 ? 4ULL : 2ULL;
    if (!mul4(B, L, cfg.C_s, s_elem_b, &sb) || !align256_checked(sb, &sb)) return AFM_PF_ERR_OVERFLOW;
    if (!CheckedOffset::checked_mul(sb, 2ULL, &ping_single)) return AFM_PF_ERR_OVERFLOW;
  }
  if (blk.has_msa && cfg.N_msa > 0u) {
    uint64_t mb = 0;
    if (!mul4(N, L, cfg.C_m, 2ULL, &mb) || !align256_checked(mb, &mb)) return AFM_PF_ERR_OVERFLOW;
    if (!CheckedOffset::checked_mul(mb, 2ULL, &ping_msa)) return AFM_PF_ERR_OVERFLOW;
  }
  if (!CheckedOffset::checked_add(fwd_ws, ping_pair, &fwd_ws) ||
      !CheckedOffset::checked_add(fwd_ws, ping_single, &fwd_ws) ||
      !CheckedOffset::checked_add(fwd_ws, ping_msa, &fwd_ws)) {
    return AFM_PF_ERR_OVERFLOW;
  }

  uint64_t z_live_extra = 0;
  if (blk.has_tm || blk.has_ta || blk.has_pair_trans) {
    uint64_t z_b = 0;
    if (!mul3(L2, cfg.C_z, 2ULL, &z_b) || !align256_checked(z_b, &z_b) ||
        // Reserve room for both z_alt and an alias buffer (in-place z_in==z_out or non-final MSA blocks).
        !CheckedOffset::checked_mul(z_b, 2ULL, &z_live_extra)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  }
  const bool v1_pair_ok = (blk.has_v1_pair_c128 != 0u) && v1_pair_c128_geom_ok(cfg.arch_id, cfg.L);
  uint64_t v1_ones_ws = 0;
  if (v1_pair_ok) {
    if (!align256_checked(L, &v1_ones_ws) ||
        !CheckedOffset::checked_add(fwd_ws, v1_ones_ws, &fwd_ws)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  }

  const bool align_np32 =
      (cfg.arch_id == 120u) &&
      ((cfg.op_flags & (AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_COMP_HBM_STORAGE)) != 0ULL);
  const bool align_np8 =
      !align_np32 &&
      (cfg.arch_id == 120u) &&
      (cfg.C_z >= 128u && cfg.C_z <= 512u && (cfg.C_z & 63u) == 0u);
  const uint64_t np_tm =
      align_np32 ? ((L + 31ULL) & ~31ULL)
                 : (align_np8 ? ((L + 7ULL) & ~7ULL)
                              : (((L & 1ULL) != 0ULL && L >= 127ULL) ? (L + 1ULL) : L));
  uint64_t max_sub_ws = 0;
  if (blk.has_tm) {
    uint64_t z_b = 0, m_b = 0, row_b = 0, g_b = 0, m3_b = 0, tm_ws = 0;
    if (!mul3(L2, cfg.C_z, 2ULL, &z_b) || !align256_checked(z_b, &z_b) ||
        !mul3(np_tm * np_tm, cfg.C_z_mid, 2ULL, &m_b) || !align256_checked(m_b, &m_b) ||
        !mul3(L, cfg.C_z_mid, 2ULL, &row_b) || !align256_checked(row_b, &row_b) ||
        !CheckedOffset::checked_mul(m_b, 3ULL, &m3_b)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    g_b = std::max(z_b, row_b);
    // (alias_z + z_alt) + x_n + z_tmp(g_b) + a_plane + b_plane + t_plane
    if (!CheckedOffset::checked_add(z_b, g_b, &tm_ws) ||
        !CheckedOffset::checked_add(tm_ws, z_live_extra, &tm_ws) ||
        !CheckedOffset::checked_add(tm_ws, m3_b, &tm_ws)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    if (want_tm_mxfp8) {
      const uint64_t lp32 = (L + 31ULL) & ~31ULL;
      uint64_t q_b = 0, s_b = 0, q2_b = 0, s2_b = 0, z2_b = 0, z3_b = 0;
      uint64_t mb_l = 0, mb2_l = 0, ab_tail = 0, mx_tm_ws = 0, mx_ab_ws = 0;
      if (!mul3(cfg.C_z_mid, L, lp32, &q_b) || !align256_checked(q_b, &q_b) ||
          !mul3(cfg.C_z_mid, L, lp32 >> 5, &s_b) || !align256_checked(s_b, &s_b) ||
          !mul3(L2, cfg.C_z_mid, 2ULL, &mb_l) || !align256_checked(mb_l, &mb_l) ||
          !CheckedOffset::checked_mul(q_b, 2ULL, &q2_b) ||
          !CheckedOffset::checked_mul(s_b, 2ULL, &s2_b) ||
          !CheckedOffset::checked_mul(z_b, 2ULL, &z2_b) ||
          !CheckedOffset::checked_mul(z_b, 3ULL, &z3_b) ||
          !CheckedOffset::checked_mul(mb_l, 2ULL, &mb2_l) ||
          !CheckedOffset::checked_mul(mb_l, 3ULL, &mx_tm_ws) ||
          !CheckedOffset::checked_add(mx_tm_ws, q2_b, &mx_tm_ws) ||
          !CheckedOffset::checked_add(mx_tm_ws, s2_b, &mx_tm_ws) ||
          !CheckedOffset::checked_add(z2_b, mb_l, &ab_tail) ||
          !CheckedOffset::checked_add(mb2_l, std::max(ab_tail, z3_b), &mx_ab_ws)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      uint64_t mx_tot = std::max(mx_tm_ws, mx_ab_ws);
      if (!CheckedOffset::checked_add(mx_tot, z_live_extra, &mx_tot)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      tm_ws = std::max(tm_ws, mx_tot);
    }
    if (v1_pair_ok) {
      const uint64_t Lp = align_np32 ? ((L + 31ULL) & ~31ULL) : ((L + 15ULL) & ~15ULL);
      uint64_t z_p = 0, st_p = 0, lp_a = 0, v1_tm_ws = 0;
      // Worst-case V1 TriMul scratch (SM120 k1k3b do_pad): 2*z_p + align(Lp) + 2*z_p + z_p + st_p
      // (all-ones [L] seq_mask is reserved once outside the block loop in v1_ones_ws).
      if (!mul3(Lp, Lp, 128ULL * 2ULL, &z_p) || !align256_checked(z_p, &z_p) ||
          !mul3(Lp, Lp, 8ULL, &st_p) || !align256_checked(st_p, &st_p) ||
          !align256_checked(Lp, &lp_a) ||
          !CheckedOffset::checked_mul(z_p, 5ULL, &v1_tm_ws) ||
          !CheckedOffset::checked_add(v1_tm_ws, st_p, &v1_tm_ws) ||
          !CheckedOffset::checked_add(v1_tm_ws, lp_a, &v1_tm_ws) ||
          !CheckedOffset::checked_add(v1_tm_ws, z_live_extra, &v1_tm_ws)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      tm_ws = std::max(tm_ws, v1_tm_ws);
    }
    max_sub_ws = std::max(max_sub_ws, tm_ws);
  }
  if (blk.has_ta) {
    const uint64_t bias_ld_ta = (L + 7ULL) & ~7ULL;
    const uint64_t qkvg_c =
        std::max<uint64_t>(cfg.C_z, static_cast<uint64_t>(cfg.H_tri) * cfg.D_tri);
    uint64_t z_b = 0, o_b = 0, qkvg_b = 0, bias_b = 0, ta_ws = 0;
    if (!mul3(L2, cfg.C_z, 2ULL, &z_b) || !align256_checked(z_b, &z_b) ||
        !mul3(L2, qkvg_c, 2ULL, &o_b) || !align256_checked(o_b, &o_b) ||
        !mul3(L2, 4ULL * qkvg_c, 2ULL, &qkvg_b) || !align256_checked(qkvg_b, &qkvg_b) ||
        !mul3(cfg.H_tri, L * bias_ld_ta, 2ULL, &bias_b) || !align256_checked(bias_b, &bias_b)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    if (!CheckedOffset::checked_add(z_b, o_b, &ta_ws) ||
        !CheckedOffset::checked_add(ta_ws, z_live_extra, &ta_ws) ||
        !CheckedOffset::checked_add(ta_ws, qkvg_b, &ta_ws) ||
        !CheckedOffset::checked_add(ta_ws, bias_b, &ta_ws)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    if (v1_pair_ok) {
      const uint64_t bias_ld = (L + 7ULL) & ~7ULL;
      uint64_t b_pad = 0, st_b = 0, v1_ta_ws = 0;
      if (!mul3(4ULL, L * bias_ld, 2ULL, &b_pad) || !align256_checked(b_pad, &b_pad) ||
          !CheckedOffset::checked_mul(L2, 8ULL, &st_b) || !align256_checked(st_b, &st_b) ||
          !CheckedOffset::checked_mul(z_b, 5ULL, &v1_ta_ws) ||
          !CheckedOffset::checked_add(v1_ta_ws, 2ULL * b_pad, &v1_ta_ws) ||
          !CheckedOffset::checked_add(v1_ta_ws, st_b, &v1_ta_ws) ||
          !CheckedOffset::checked_add(v1_ta_ws, z_live_extra, &v1_ta_ws)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      ta_ws = std::max(ta_ws, v1_ta_ws);
    }
    max_sub_ws = std::max(max_sub_ws, ta_ws);
  }
  auto add_trans_ws = [&](uint32_t C, uint32_t factor, uint64_t max_tokens, bool adaln, uint64_t extra_live) -> bool {
    const uint64_t T = std::min<uint64_t>(max_tokens, kPfTransChunkTokens);
    const uint64_t H = static_cast<uint64_t>(C) * factor;
    uint64_t xn_b = 0, ab_b = 0, h_b = 0, ws = 0;
    if (!mul3(T, C, 2ULL, &xn_b) || !align256_checked(xn_b, &xn_b) ||
        !mul3(T, 2ULL * H, 2ULL, &ab_b) || !align256_checked(ab_b, &ab_b) ||
        !mul3(T, H, 2ULL, &h_b) || !align256_checked(h_b, &h_b)) {
      return false;
    }
    if (!CheckedOffset::checked_add(xn_b * (adaln ? 4ULL : 2ULL), ab_b, &ws) ||
        !CheckedOffset::checked_add(ws, h_b, &ws) ||
        !CheckedOffset::checked_add(ws, extra_live, &ws)) {
      return false;
    }
    max_sub_ws = std::max(max_sub_ws, ws);
    return true;
  };
  if (blk.has_pair_trans && !add_trans_ws(cfg.C_z, cfg.trans_factor, L2, false, z_live_extra)) return AFM_PF_ERR_OVERFLOW;
  const bool diff_e4m3_bias = diff_can_use_e4m3_precomp_bias(cfg);
  if (blk.has_single) {
    const uint32_t c_s_cond = is_diff ? afm_pf_get_c_s_cond(&cfg) : cfg.C_s;
    const uint32_t st_tf = afm_pf_get_single_trans_factor(&cfg);
    const bool is_double_gate = blk.single_trans.is_double_gate != 0u;
    const bool diff_ffw_fast =
        is_diff && has_adaln && ((cfg.op_flags & AFM_PF_OP_SINGLE_TRANS_FP32) == 0ULL) &&
        ((blk.single_trans.has_mxfp8 != 0u) ||
         (blk.single_trans.is_swiglu != 0u &&
          ((is_double_gate || c_s_cond != cfg.C_s || blk.single_trans.has_post_ln != 0u)
               ? ((cfg.C_s & 7u) == 0u &&
                  ((static_cast<uint64_t>(cfg.C_s) * st_tf) & 7ULL) == 0ULL)
               : (cfg.C_s == 768u &&
                  ((static_cast<uint64_t>(cfg.C_s) * st_tf) & 31ULL) == 0ULL))));
    if (single_seq_fp32) {
      uint64_t apb_f32_ws = 0ULL, trans_f32_ws = 0ULL;
      if (!pf_single_apb_fp32_scratch_bytes(
              static_cast<uint32_t>(B), static_cast<uint32_t>(L), cfg.C_s, cfg.C_z,
              cfg.H_s, cfg.D_s, &apb_f32_ws) ||
          !pf_single_trans_fp32_scratch_bytes(
              B * L, cfg.C_s, blk.single_trans.H, is_swiglu ? 1u : 0u, &trans_f32_ws)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      max_sub_ws = std::max(max_sub_ws, std::max(apb_f32_ws, trans_f32_ws));
    } else if (single_trans_fp32) {
      uint64_t trans_f32_ws = 0ULL;
      if (!pf_single_trans_fp32_scratch_bytes(
              B * L, cfg.C_s, blk.single_trans.H, is_swiglu ? 1u : 0u, &trans_f32_ws)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      max_sub_ws = std::max(max_sub_ws, trans_f32_ws);
    }
    if (!diff_ffw_fast && !single_trans_fp32 && !add_trans_ws(cfg.C_s, st_tf, B * L, has_adaln, 0ULL)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    uint64_t bias_b = 0, sn_b = 0, shat_b = 0, qkvg_b = 0, o_b = 0, ws = 0;
    if (!mul3(cfg.H_s, L2, 2ULL, &bias_b) || !align256_checked(bias_b, &bias_b) ||
        !mul4(B, L, cfg.C_s, 2ULL, &sn_b) || !align256_checked(sn_b, &sn_b) ||
        !mul4(B, L, c_s_cond, 2ULL, &shat_b) || !align256_checked(shat_b, &shat_b) ||
        !mul4(B, L, 4ULL * cfg.C_s, 2ULL, &qkvg_b) || !align256_checked(qkvg_b, &qkvg_b) ||
        !mul4(B, L, cfg.C_s, 2ULL, &o_b) || !align256_checked(o_b, &o_b)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    uint64_t eff_bias_b = bias_b;
    if (is_diff && diff_e4m3_bias) {
      // Stateless single-step diff fwd reuses 1 block of E4M3 bias (50% of 1 BF16 bias buffer!)
      // strictly inside the attention workspace (dead during FFW!), and reuses qkvg_buf/o_buf
      // for Tensor-Core projection instead of allocating 24x bias + bf_tmp on top of fwd_ws.
      uint64_t e4m3_blk = 0, sc_blk = 0;
      if (!mul3(cfg.H_s, L2, 1ULL, &e4m3_blk) || !align256_checked(e4m3_blk, &e4m3_blk) ||
          !CheckedOffset::checked_mul(cfg.H_s, 4ULL, &sc_blk) || !align256_checked(sc_blk, &sc_blk) ||
          !CheckedOffset::checked_add(e4m3_blk, sc_blk, &eff_bias_b)) {
        return AFM_PF_ERR_OVERFLOW;
      }
    }
    const uint64_t attn_cond_b = has_adaln ? (sn_b * 2ULL + shat_b) : sn_b;
    if (!CheckedOffset::checked_add(eff_bias_b, attn_cond_b, &ws) ||
        !CheckedOffset::checked_add(ws, qkvg_b, &ws) ||
        !CheckedOffset::checked_add(ws, o_b, &ws)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    max_sub_ws = std::max(max_sub_ws, ws);
    if (is_diff && has_adaln) {
      // W6-DIFF-FUSION: Direct conditioning (ZERO 2*cs2_b D2D copy!) + single-chunk FFW
      // (reuses s_hat as a_n/delta_ws when c_s_cond <= C_s, sizes s_hat for c_s_cond > C_s).
      uint64_t cond_ws = 0, ffw_ws = 0;
      const uint32_t st_tf_ws = afm_pf_get_single_trans_factor(&cfg);
      const uint64_t H_s_ff = static_cast<uint64_t>(cfg.C_s) * st_tf_ws;
      if (blk.single_trans.has_mxfp8 != 0u &&
          ((cfg.op_flags & AFM_PF_OP_SINGLE_TRANS_FP32) == 0ULL)) {
        const uint64_t T_ffw = std::min<uint64_t>(B * L, (st_tf_ws <= 4u) ? 32768ULL : 1024ULL);
        uint64_t xq_b = 0, sx_b = 0, hq_b = 0, sh_b = 0;
        if (!CheckedOffset::checked_mul(T_ffw, cfg.C_s, &xq_b) || !align256_checked(xq_b, &xq_b) ||
            !CheckedOffset::checked_mul(T_ffw, cfg.C_s >> 5, &sx_b) || !align256_checked(sx_b, &sx_b) ||
            !CheckedOffset::checked_mul(T_ffw, H_s_ff, &hq_b) || !align256_checked(hq_b, &hq_b) ||
            !CheckedOffset::checked_mul(T_ffw, H_s_ff >> 5, &sh_b) || !align256_checked(sh_b, &sh_b) ||
            !CheckedOffset::checked_add(xq_b, sx_b, &ffw_ws) ||
            !CheckedOffset::checked_add(ffw_ws, hq_b, &ffw_ws) ||
            !CheckedOffset::checked_add(ffw_ws, sh_b, &ffw_ws)) {
          return AFM_PF_ERR_OVERFLOW;
        }
      } else {
        const uint64_t T_ffw = std::min<uint64_t>(B * L, (st_tf_ws <= 2u) ? 32768ULL : 1024ULL);
        const uint64_t up_mult = is_double_gate ? 3ULL : 2ULL;
        if (!mul3(T_ffw, up_mult * H_s_ff, 2ULL, &ffw_ws) || !align256_checked(ffw_ws, &ffw_ws)) {
          return AFM_PF_ERR_OVERFLOW;
        }
      }
      const uint64_t ffw_cond_b = std::max(sn_b, shat_b) + sn_b * 3ULL;
      if (!CheckedOffset::checked_add(ffw_cond_b, ffw_ws, &cond_ws)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      max_sub_ws = std::max(max_sub_ws, cond_ws);
      // Account for 2-site broadcast/B=1 conditioning: 4*csn + max(6*sn, max(sn, shat) + ffw_ws).
      const uint64_t cond_m_ws =
          ((cfg.op_flags & AFM_PF_OP_DIFF_SCOND_BROADCAST_B) != 0ULL) ? L : (B * L);
      uint64_t csn_b = 0ULL, cshat_b = 0ULL, two_site_ws = 0ULL;
      if (!mul3(cond_m_ws, cfg.C_s, 2ULL, &csn_b) || !align256_checked(csn_b, &csn_b) ||
          !mul3(cond_m_ws, c_s_cond, 2ULL, &cshat_b) || !align256_checked(cshat_b, &cshat_b) ||
          !CheckedOffset::checked_add(
              4ULL * csn_b,
              std::max(uint64_t{6} * sn_b, std::max(sn_b, cshat_b) + ffw_ws),
              &two_site_ws)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      max_sub_ws = std::max(max_sub_ws, two_site_ws);
    }
  }
  if (blk.has_msa) {
    if (!add_trans_ws(cfg.C_m, cfg.trans_factor, N * L, false, 0ULL)) return AFM_PF_ERR_OVERFLOW;
    const uint64_t N16 = (N + 15ULL) & ~15ULL;
    const uint64_t I = std::min<uint64_t>(L, kPfOpmTileI);
    const uint64_t J = std::min<uint64_t>(L, kPfOpmTileJ);
    uint64_t mn_b = 0, lr_b = 0, pf_b = 0, pb_b = 0, nij_b = 0, dz_b = 0, opm_ws = 0;
    if (!mul4(N, L, cfg.C_m, 2ULL, &mn_b) || !align256_checked(mn_b, &mn_b) ||
        !mul4(L, kPfOpmC, N16, 2ULL, &lr_b) || !align256_checked(lr_b, &lr_b) ||
        !mul4(I, J, 1024ULL, 4ULL, &pf_b) || !align256_checked(pf_b, &pf_b) ||
        !mul4(I, J, 1024ULL, 2ULL, &pb_b) || !align256_checked(pb_b, &pb_b) ||
        !CheckedOffset::checked_mul(L2, 4ULL, &nij_b) || !align256_checked(nij_b, &nij_b) ||
        !mul4(I, J, cfg.C_z, 2ULL, &dz_b) || !align256_checked(dz_b, &dz_b)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    if (!CheckedOffset::checked_add(mn_b, 2ULL * lr_b, &opm_ws) ||
        !CheckedOffset::checked_add(opm_ws, pf_b, &opm_ws) ||
        !CheckedOffset::checked_add(opm_ws, pb_b, &opm_ws) ||
        !CheckedOffset::checked_add(opm_ws, nij_b, &opm_ws) ||
        !CheckedOffset::checked_add(opm_ws, dz_b, &opm_ws)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    max_sub_ws = std::max(max_sub_ws, opm_ws);
    if (cfg.arch_id == 120u &&
        ((cfg.op_flags & AFM_PF_OP_FAST_MXFP8) != 0ULL) &&
        tc2::trunk::opm_mx_is_valid_cm(static_cast<int32_t>(cfg.C_m)) &&
        tc2::trunk::opm_mx_is_valid_cz(static_cast<int32_t>(cfg.C_z))) {
      uint64_t opm_mx_ws = 0ULL;
      if (!tc2::trunk::opm_mx_scratch_bytes(
              cfg.N_msa, cfg.L, static_cast<int32_t>(cfg.C_z), true, &opm_mx_ws)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      max_sub_ws = std::max(max_sub_ws, opm_mx_ws);
    }

    const uint64_t R = std::max<uint64_t>(1ULL, std::min<uint64_t>(N, std::min<uint64_t>(64ULL, kPfPwaChunkTokens / L)));
    const uint64_t hd = static_cast<uint64_t>(cfg.H_m) * cfg.D_m;
    uint64_t w_b = 0, zn_b = 0, mch_b = 0, vg_b = 0, vt_b = 0, vt2_b = 0, pwa_ws = 0;
    if (!mul3(cfg.H_m, L2, 2ULL, &w_b) || !align256_checked(w_b, &w_b) ||
        !mul3(L2, cfg.C_z, 2ULL, &zn_b) || !align256_checked(zn_b, &zn_b) ||
        !mul4(R, L, cfg.C_m, 2ULL, &mch_b) || !align256_checked(mch_b, &mch_b) ||
        !mul4(R, L, hd, 2ULL, &vg_b) || !align256_checked(vg_b, &vg_b) ||
        !mul4(cfg.H_m, L, R * cfg.D_m, 2ULL, &vt_b) || !align256_checked(vt_b, &vt_b) ||
        !CheckedOffset::checked_mul(vt_b, 2ULL, &vt2_b)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    // b_llh ([L, L, H_m] = w_b) transiently aliases v_t; ensure tail covers max(w_b, 2*vt_b).
    const uint64_t tail_b = std::max(w_b, vt2_b);
    if (!CheckedOffset::checked_add(w_b, zn_b, &pwa_ws) ||
        !CheckedOffset::checked_add(pwa_ws, mch_b, &pwa_ws) ||
        !CheckedOffset::checked_add(pwa_ws, 3ULL * vg_b, &pwa_ws) ||
        !CheckedOffset::checked_add(pwa_ws, tail_b, &pwa_ws)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    max_sub_ws = std::max(max_sub_ws, pwa_ws);
  }

  if (!CheckedOffset::checked_add(fwd_ws, max_sub_ws, &fwd_ws) ||
      !align256_checked(fwd_ws, &fwd_ws)) {
    return AFM_PF_ERR_OVERFLOW;
  }

  // Backward tape & scratch (real vram_budget_bytes via AfmPfConfig.reserved[0..1]!).
  PfBlockTapeLayout tlay{};
  uint64_t bwd_tape_bytes = 0;
  uint64_t bwd_scratch_bytes = 0;
  if (blk.bwd_supported) {
    const uint64_t vram_budget = afm_pf_get_vram_budget_bytes(&cfg);
    PfBwdTapePlan bwd_plan{};
    const int32_t bp_rc = pf_bwd_plan_tape_from_cfg(
        cfg, vram_budget, blk.has_single != 0u, false, &bwd_plan);
    if (bp_rc != AFM_PF_OK) return bp_rc;
    tlay.is_t0_boundary = (bwd_plan.grade == PF_BWD_TAPE_T0_BOUNDARY) ? 1u : 0u;
    tlay.bwd_tier_mask = bwd_plan.tier_mask;
    tlay.bwd_k_full_blocks = bwd_plan.k_full_blocks;
    tlay.bwd_num_t1_blocks = bwd_plan.num_t1_blocks;
    tlay.z_bytes = bwd_plan.z_bytes;
    tlay.s_bytes = bwd_plan.s_bytes;
    tlay.block_stride_bytes = bwd_plan.t0_block_stride_bytes;
    tlay.z_bounds[0] = bwd_plan.blocks[0].z_in;
    tlay.s_in = bwd_plan.blocks[0].s_in;
    bwd_tape_bytes = bwd_plan.total_bytes;

    uint64_t z_a = 0, s_a = 0;
    if (!align256_checked(tlay.z_bytes, &z_a) || !align256_checked(tlay.s_bytes, &s_a)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    uint64_t n_z_slots = 4ULL;  // dz_buf[2] + dz_tmp[2]
    if (blk.has_tm) n_z_slots += 2ULL;      // z1, z2
    if (blk.has_ta) n_z_slots += 2ULL;      // z3, z4
    if (blk.has_single) n_z_slots += 1ULL;  // z5
    const uint64_t n_s_slots = blk.has_single ? 4ULL : 0ULL;  // ds_buf[2] + s1 + ds_tmp
    uint64_t bwd_fixed = 0;
    if (!CheckedOffset::checked_mul(z_a, n_z_slots, &bwd_fixed)) return AFM_PF_ERR_OVERFLOW;
    if (n_s_slots > 0ULL) {
      uint64_t s_slots = 0;
      if (!CheckedOffset::checked_mul(s_a, n_s_slots, &s_slots) ||
          !CheckedOffset::checked_add(bwd_fixed, s_slots, &bwd_fixed)) {
        return AFM_PF_ERR_OVERFLOW;
      }
    }
    uint64_t bwd_sub = fwd_ws;
    if (blk.has_tm) {
      bwd_sub = std::max(
          bwd_sub,
          std::max(pf_trimul_bwd_scratch_bytes(cfg.L, cfg.C_z, cfg.C_z_mid),
                   pf_trimul_bwd_from_saved_scratch_bytes(cfg.L, cfg.C_z, cfg.C_z_mid)));
    }
    if (blk.has_ta) {
      bwd_sub = std::max(bwd_sub, pf_triattn_bwd_scratch_bytes(cfg.L, cfg.C_z, cfg.H_tri, cfg.D_tri));
    }
    if (blk.has_pair_trans) {
      bwd_sub = std::max(
          bwd_sub,
          pf_trans_swiglu_bwd_scratch_bytes(L2, cfg.C_z, blk.pair_trans.H, is_swiglu ? 1u : 0u, 0u));
    }
    if (blk.has_single) {
      bwd_sub = std::max(
          bwd_sub,
          pf_trans_swiglu_bwd_scratch_bytes(
              L, cfg.C_s, blk.single_trans.H, is_swiglu ? 1u : 0u, has_adaln ? 1u : 0u));
      bwd_sub = std::max(
          bwd_sub,
          pf_single_apb_bwd_scratch_bytes(
              1u, cfg.L, cfg.C_s, cfg.C_z, cfg.H_s, cfg.D_s,
              has_adaln ? 1u : 0u, precomp_bias ? 1u : 0u));
    }
    const uint64_t ta_olse_b = pf_ta_replay_olse_scratch_bytes(cfg);
    if (!CheckedOffset::checked_add(bwd_fixed, bwd_sub, &bwd_scratch_bytes) ||
        !CheckedOffset::checked_add(bwd_scratch_bytes, ta_olse_b, &bwd_scratch_bytes) ||
        !align256_checked(bwd_scratch_bytes, &bwd_scratch_bytes)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  }

  if (out_blk) *out_blk = blk;
  if (out_tape) *out_tape = tlay;
  if (out_sizes) {
    *out_sizes = AfmPfSizes{};
    out_sizes->struct_bytes = sizeof(AfmPfSizes);
    out_sizes->status = AFM_PF_OK;
    out_sizes->slab_bytes = blk.total_slab_bytes;
    out_sizes->block_stride_bytes = blk.block_stride_bytes;
    out_sizes->fwd_scratch_bytes = fwd_ws;
    out_sizes->bwd_tape_bytes = bwd_tape_bytes;
    out_sizes->bwd_scratch_bytes = bwd_scratch_bytes;
    out_sizes->cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    out_sizes->reserved[0] = static_cast<uint64_t>(tlay.bwd_tier_mask);
    out_sizes->reserved[1] = static_cast<uint64_t>(tlay.bwd_k_full_blocks);
    out_sizes->reserved[2] = static_cast<uint64_t>(tlay.bwd_num_t1_blocks);
    out_sizes->reserved[3] = 0ULL;
  }
  return AFM_PF_OK;
}

int32_t pf_compute_atom_layout(
    const AfmPfConfig& cfg,
    bool has_kv_adaln,
    bool has_swa_mod,
    bool has_swa_mod_bias,
    PfBlockLayout* out_blk,
    AfmPfSizes* out_sizes) noexcept {
  auto fail = [&](int32_t rc) -> int32_t {
    if (out_sizes) {
      *out_sizes = AfmPfSizes{};
      out_sizes->struct_bytes = sizeof(AfmPfSizes);
      out_sizes->status = rc;
    }
    return rc;
  };
  if (cfg.struct_bytes != sizeof(AfmPfConfig)) return fail(AFM_PF_ERR_INVALID_ARG);
  if (!is_valid_arch(cfg.arch_id)) return fail(AFM_PF_ERR_UNSUPPORTED_ARCH);
  if (cfg.num_blocks == 0u || cfg.num_blocks > AFM_PF_MAX_BLOCKS ||
      cfg.L == 0u || cfg.L > AFM_PF_MAX_L ||
      cfg.B_samples == 0u || cfg.B_samples > AFM_PF_MAX_BATCH) {
    return fail(AFM_PF_ERR_INVALID_ARG);
  }
  if ((cfg.op_flags & ~AFM_PF_OP_VALID_MASK) != 0ULL) return fail(AFM_PF_ERR_INVALID_ARG);
  if ((cfg.op_flags & (AFM_PF_OP_SINGLE_SEQ_FP32 | AFM_PF_OP_SINGLE_TRANS_FP32)) != 0ULL) {
    return fail(AFM_PF_ERR_INVALID_ARG);
  }
  if ((cfg.op_flags & AFM_PF_OP_ATOM_KV_CHAINED) != 0ULL &&
      (cfg.op_flags & AFM_PF_OP_ATOM_KV_PARALLEL) != 0ULL) {
    return fail(AFM_PF_ERR_INVALID_ARG);
  }
  if (cfg._pad0 != 0u || !is_zero_u32_array(cfg.reserved + 4, 4)) return fail(AFM_PF_ERR_INVALID_ARG);
  if (cfg.reserved[3] != 0u && cfg.reserved[3] > 8u) return fail(AFM_PF_ERR_INVALID_ARG);
  if (!(std::isfinite(cfg.ln_eps_f32) && cfg.ln_eps_f32 > 0.0f)) return fail(AFM_PF_ERR_INVALID_ARG);
  if (!validate_norm_desc(cfg.norm_single)) return fail(AFM_PF_ERR_INVALID_ARG);
  if (cfg.C_s == 0u || (cfg.C_s & 7u) != 0u ||
      cfg.H_s == 0u || cfg.D_s == 0u || cfg.D_s > 64u ||
      static_cast<uint64_t>(cfg.H_s) * cfg.D_s != cfg.C_s) {
    return fail(AFM_PF_ERR_INVALID_ARG);
  }
  if (cfg.trans_factor == 0u || cfg.trans_factor > 8u) return fail(AFM_PF_ERR_INVALID_ARG);
  const uint32_t c_s_cond = (cfg.reserved[2] > 0u) ? cfg.reserved[2] : cfg.C_s;
  if (c_s_cond == 0u || (c_s_cond & 7u) != 0u) return fail(AFM_PF_ERR_INVALID_ARG);
  const bool has_adaln = (cfg.op_flags & AFM_PF_OP_SINGLE_ADALN) != 0ULL;
  const bool precomp_bias = (cfg.op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL;
  const bool has_z_proj = (cfg.C_z > 0u && !precomp_bias);
  const bool has_q_bias = (cfg.op_flags & AFM_PF_OP_SINGLE_Q_BIAS) != 0ULL;
  const bool has_go_bias = (cfg.op_flags & AFM_PF_OP_SINGLE_GO_BIAS) != 0ULL;
  const bool has_qk_norm = (cfg.op_flags & AFM_PF_OP_DIFF_QK_NORM) != 0ULL;
  const bool is_swiglu = (cfg.op_flags & AFM_PF_OP_TRANS_SWIGLU) != 0ULL;
  const bool is_double_gate = (cfg.op_flags & AFM_PF_OP_BOLTZGEN_DOUBLE_GATE) != 0ULL;
  const bool has_post_ln = (cfg.op_flags & AFM_PF_OP_DIFF_POST_LNORM) != 0ULL;
  if (has_kv_adaln && !has_adaln) return fail(AFM_PF_ERR_INVALID_ARG);
  if (has_swa_mod_bias && !has_swa_mod) return fail(AFM_PF_ERR_INVALID_ARG);
  if (is_double_gate && (!is_swiglu || !has_adaln)) return fail(AFM_PF_ERR_UNSUPPORTED);
  if (has_post_ln && !has_adaln) return fail(AFM_PF_ERR_UNSUPPORTED);

  PfBlockLayout blk{};
  blk.data_offset = AFM_PF_ALIGN;
  blk.has_single = 1u;
  CheckedOffset cur(0);
  if (!layout_single_apb(
          cur, cfg.C_s, cfg.C_z, cfg.H_s, cfg.D_s,
          has_z_proj, has_adaln, has_q_bias, has_go_bias, &blk.single_apb,
          c_s_cond, has_qk_norm, has_kv_adaln, has_swa_mod, has_swa_mod_bias) ||
      !layout_trans(cur, cfg.C_s, afm_pf_get_single_trans_factor(&cfg), is_swiglu, has_adaln, &blk.single_trans,
                    c_s_cond, is_double_gate, has_post_ln)) {
    return fail(AFM_PF_ERR_OVERFLOW);
  }
  cur = cur.align_up(AFM_PF_ALIGN);
  if (!cur.ok() || cur.value() == 0ULL) return fail(AFM_PF_ERR_OVERFLOW);
  blk.block_stride_bytes = cur.value();
  uint64_t all_blks = 0ULL, total_slab = 0ULL;
  if (!CheckedOffset::checked_mul(blk.block_stride_bytes, cfg.num_blocks, &all_blks) ||
      !CheckedOffset::checked_add(blk.data_offset, all_blks, &total_slab) ||
      !align256_checked(total_slab, &total_slab)) {
    return fail(AFM_PF_ERR_OVERFLOW);
  }
  blk.total_slab_bytes = total_slab;
  if (out_blk) *out_blk = blk;
  if (out_sizes) {
    *out_sizes = AfmPfSizes{};
    out_sizes->struct_bytes = sizeof(AfmPfSizes);
    out_sizes->status = AFM_PF_OK;
    out_sizes->slab_bytes = blk.total_slab_bytes;
    out_sizes->block_stride_bytes = blk.block_stride_bytes;
    out_sizes->cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
  }
  return AFM_PF_OK;
}

int32_t pf_pack_block_weights(const AfmPfPackBlockArgs* args, void* stream) noexcept {
  if (!args || (args->struct_bytes != sizeof(AfmPfPackBlockArgs) &&
                args->struct_bytes != sizeof(AfmPfPackBlockArgsV2))) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->_pad0 != 0u || args->_pad1 != 0u || !is_zero_u64_array(args->reserved, 4)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const AfmPfPackBlockArgsV2* v2 =
      (args->struct_bytes == sizeof(AfmPfPackBlockArgsV2))
          ? reinterpret_cast<const AfmPfPackBlockArgsV2*>(args)
          : nullptr;
  bool has_kv_adaln = false;
  bool has_swa_mod = false;
  bool has_swa_mod_bias = false;
  if (v2) {
    if ((v2->v2_flags & ~AFM_PF_PACK_V2_VALID_MASK) != 0ULL || v2->reserved_v2 != 0ULL) {
      return AFM_PF_ERR_INVALID_ARG;
    }
    has_kv_adaln = (v2->v2_flags & AFM_PF_PACK_V2_HAS_KV_ADALN) != 0ULL;
    has_swa_mod = (v2->v2_flags & AFM_PF_PACK_V2_HAS_SWA_MOD_W) != 0ULL;
    has_swa_mod_bias = (v2->v2_flags & AFM_PF_PACK_V2_HAS_SWA_MOD_B) != 0ULL;
    if (has_swa_mod_bias && !has_swa_mod) return AFM_PF_ERR_INVALID_ARG;
    if (has_kv_adaln && (!v2->kv_adaln_s_ln_s || !v2->kv_adaln_g_w || !v2->kv_adaln_b_w)) {
      return AFM_PF_ERR_INVALID_ARG;
    }
    if (has_swa_mod && !v2->swa_mod_w) return AFM_PF_ERR_INVALID_ARG;
    if (has_swa_mod_bias && !v2->swa_mod_b) return AFM_PF_ERR_INVALID_ARG;
  }
  const bool use_atom_layout =
      has_kv_adaln || has_swa_mod ||
      ((args->cfg.op_flags & (AFM_PF_OP_ATOM_KV_CHAINED | AFM_PF_OP_ATOM_KV_PARALLEL)) != 0ULL) ||
      args->cfg.D_s == 36u || args->cfg.C_s == 144u;
  PfBlockLayout blk{};
  AfmPfSizes sz{};
  const int32_t st = use_atom_layout
                         ? pf_compute_atom_layout(args->cfg, has_kv_adaln, has_swa_mod, has_swa_mod_bias, &blk, &sz)
                         : pf_compute_layout(args->cfg, &blk, &sz);
  if (st != AFM_PF_OK) return st;
  if (args->blk_idx >= args->cfg.num_blocks) return AFM_PF_ERR_INVALID_ARG;
  if (!ptr_aligned(args->out_slab, AFM_PF_ALIGN)) return AFM_PF_ERR_INVALID_ARG;
  if (args->out_slab_bytes < sz.slab_bytes) return AFM_PF_ERR_OOM;

#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const AfmPfConfig& cfg = args->cfg;
  auto* slab = static_cast<uint8_t*>(args->out_slab);
  const uint64_t blk_base = blk.data_offset + static_cast<uint64_t>(args->blk_idx) * blk.block_stride_bytes;
  auto s = static_cast<cudaStream_t>(stream);

  const int pack_dev = current_dev();
  if (cfg.model_kind == AFM_PF_MODEL_DIFFUSION) {
    (void)cached_sm_count(pack_dev, s);
  }
  const bool has_tm_bias = (cfg.op_flags & AFM_PF_OP_TRIMUL_HAS_BIAS) != 0ULL;
  const bool swap_in_ab = (cfg.op_flags & AFM_PF_OP_TRIMUL_IN_SWAP_AB) != 0ULL;
  const bool has_ta_bias = (cfg.op_flags & AFM_PF_OP_TRIATTN_HAS_BIAS) != 0ULL;
  const bool is_swiglu = (cfg.op_flags & AFM_PF_OP_TRANS_SWIGLU) != 0ULL;
  const bool has_adaln = (cfg.op_flags & AFM_PF_OP_SINGLE_ADALN) != 0ULL;
  const bool precomp_bias = (cfg.op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL;
  const bool single_seq_fp32 = (cfg.op_flags & AFM_PF_OP_SINGLE_SEQ_FP32) != 0ULL;
  const bool single_trans_fp32 =
      single_seq_fp32 || ((cfg.op_flags & AFM_PF_OP_SINGLE_TRANS_FP32) != 0ULL);
  const bool swap_swiglu_ab =
      (cfg.model_kind == AFM_PF_MODEL_DIFFUSION) &&
      ((cfg.op_flags & AFM_PF_OP_DIFF_SWIGLU_SWAP_AB) != 0ULL);

  // Validate required raw pointers before launching any async copy/pack kernel.
  auto check_tm_raw = [&](const AfmPfTriMulRaw& r) -> bool {
    const bool has_sep = r.left_p_w && r.left_g_w && r.right_p_w && r.right_g_w;
    const bool has_fused = r.fused_p_w && r.fused_g_w;
    if (!has_sep && !has_fused) return false;
    if (!r.out_p_w || !r.out_g_w) return false;
    if (cfg.norm_pair.has_scale && (!r.ln_in_scale || !r.ln_out_scale)) return false;
    if (has_tm_bias && (!r.left_p_b || !r.left_g_b || !r.right_p_b || !r.right_g_b ||
                        !r.out_p_b || !r.out_g_b)) {
      return false;
    }
    return true;
  };
  auto check_ta_raw = [&](const AfmPfTriAttnRaw& r) -> bool {
    if (!r.q_w || !r.k_w || !r.v_w || !r.g_w || !r.b_w || !r.o_w) return false;
    if (cfg.norm_pair.has_scale && !r.ln_scale) return false;
    if (has_ta_bias && (!r.g_b || !r.o_b)) return false;
    return true;
  };
  auto check_trans_raw = [&](const AfmPfTransRaw& r, const AfmPfNormDesc& nd, bool adaln,
                             bool is_double_gate = false, bool has_post_ln = false) -> bool {
    if (is_swiglu) {
      if (!r.w_a || !r.w_b || !r.w_out) return false;
      if (is_double_gate && !r.w_1) return false;
    } else {
      if (!r.w_1 || !r.w_2) return false;
    }
    if (adaln) {
      if (!r.adaln_s_ln_scale || !r.adaln_gamma_w || !r.adaln_gamma_b ||
          !r.adaln_beta_w || !r.og_w || !r.og_b) {
        return false;
      }
      if (has_post_ln && !r.ln_scale) return false;
    } else if (nd.has_scale && !r.ln_scale) {
      return false;
    }
    return true;
  };

  if (blk.has_tm && (!check_tm_raw(args->tm_out) || !check_tm_raw(args->tm_in))) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (blk.has_ta && (!check_ta_raw(args->ta_start) || !check_ta_raw(args->ta_end))) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (blk.has_pair_trans && !check_trans_raw(args->pair_trans, cfg.norm_pair, false)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (blk.has_single) {
    const AfmPfSingleApbRaw& sa = args->single_apb;
    if (!sa.q_w || !sa.k_w || !sa.v_w || !sa.g_w || !sa.o_w) return AFM_PF_ERR_INVALID_ARG;
    if (cfg.C_z > 0u && !precomp_bias) {
      if (!sa.z_proj_w || (cfg.norm_pair.has_scale && !sa.ln_z_scale)) return AFM_PF_ERR_INVALID_ARG;
    }
    if (has_adaln) {
      if (!sa.adaln_s_ln_scale || !sa.adaln_gamma_w || !sa.adaln_gamma_b ||
          !sa.adaln_beta_w || !sa.og_w || !sa.og_b) {
        return AFM_PF_ERR_INVALID_ARG;
      }
    } else if (cfg.norm_single.has_scale && !sa.ln_s_scale) {
      return AFM_PF_ERR_INVALID_ARG;
    }
    if ((cfg.op_flags & AFM_PF_OP_SINGLE_Q_BIAS) && !sa.q_b) return AFM_PF_ERR_INVALID_ARG;
    if ((cfg.op_flags & AFM_PF_OP_SINGLE_GO_BIAS) && (!sa.g_b || !sa.o_b)) return AFM_PF_ERR_INVALID_ARG;
    if (blk.single_apb.has_qk_norm && !sa.ln_s_scale) return AFM_PF_ERR_INVALID_ARG;
    if (!check_trans_raw(args->single_trans, cfg.norm_single, has_adaln,
                         blk.single_trans.is_double_gate != 0u,
                         blk.single_trans.has_post_ln != 0u)) {
      return AFM_PF_ERR_INVALID_ARG;
    }
  }
  if (blk.has_msa) {
    const AfmPfMsaOpmRaw& op = args->msa_opm;
    const bool skip_last_m = (cfg.op_flags & AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE) != 0ULL;
    const bool pack_m_update = !(skip_last_m && (args->blk_idx + 1u == cfg.num_blocks));
    if (!op.left_w || !op.right_w || !op.out_w) return AFM_PF_ERR_INVALID_ARG;
    if (cfg.norm_msa.has_scale && !op.ln_scale) return AFM_PF_ERR_INVALID_ARG;
    if ((cfg.op_flags & AFM_PF_OP_OPM_HAS_LR_BIAS) && (!op.left_b || !op.right_b)) return AFM_PF_ERR_INVALID_ARG;
    if ((cfg.op_flags & AFM_PF_OP_OPM_HAS_OUT_BIAS) && !op.out_b) return AFM_PF_ERR_INVALID_ARG;
    if (pack_m_update) {
      const AfmPfMsaPwaRaw& pw = args->msa_pwa;
      if (!pw.z_proj_w || !pw.v_w || !pw.g_w || !pw.o_w) return AFM_PF_ERR_INVALID_ARG;
      if (cfg.norm_msa.has_scale && !pw.ln_m_scale) return AFM_PF_ERR_INVALID_ARG;
      if (cfg.norm_pair.has_scale && !pw.ln_z_scale) return AFM_PF_ERR_INVALID_ARG;
      if (!check_trans_raw(args->msa_trans, cfg.norm_msa, false)) return AFM_PF_ERR_INVALID_ARG;
    }
  }

  // Write slab header when packing block 0.
  if (args->blk_idx == 0u) {
    PfSlabHeader hdr{};
    hdr.magic = kPfSlabMagic;
    hdr.api_version = AFM_PF_API_VERSION;
    hdr.arch_id = cfg.arch_id;
    hdr.model_kind = cfg.model_kind;
    hdr.num_blocks = cfg.num_blocks;
    hdr.C_z = cfg.C_z;
    hdr.C_z_mid = cfg.C_z_mid;
    hdr.C_s = cfg.C_s;
    hdr.C_m = cfg.C_m;
    hdr.H_tri = cfg.H_tri;
    hdr.D_tri = cfg.D_tri;
    hdr.H_s = cfg.H_s;
    hdr.D_s = cfg.D_s;
    hdr.H_m = cfg.H_m;
    hdr.D_m = cfg.D_m;
    hdr.trans_factor = cfg.trans_factor;
    hdr.op_flags = cfg.op_flags;
    hdr.data_offset = blk.data_offset;
    hdr.block_stride_bytes = blk.block_stride_bytes;
    hdr.total_slab_bytes = blk.total_slab_bytes;
    hdr.C_s_cond = (cfg.model_kind == AFM_PF_MODEL_DIFFUSION) ? afm_pf_get_c_s_cond(&cfg) : 0u;
    hdr.reserved[0] = static_cast<uint64_t>(cfg.reserved[3]);
    if (pf_write_slab_header_async(slab, &hdr, sizeof(hdr), s) != AFM_PF_OK) {
      return AFM_PF_ERR_CUDA;
    }
  }

  // Zero-init block slot so absent optional biases/offsets are deterministically 0.
  if (cudaMemsetAsync(slab + blk_base, 0, static_cast<size_t>(blk.block_stride_bytes), s) != cudaSuccess) {
    return AFM_PF_ERR_CUDA;
  }

  auto cpy = [&](uint64_t rel_off, const void* src, uint64_t bytes) -> bool {
    if (rel_off == kPfNoOffset || !src || bytes == 0ULL) return true;
    return cudaMemcpyAsync(
               slab + blk_base + rel_off, src, static_cast<size_t>(bytes),
               cudaMemcpyDeviceToDevice, s) == cudaSuccess;
  };

  if (blk.has_tm) {
    auto pack_tm = [&](const AfmPfTriMulRaw& r, const PfTriMulOffsets& o, bool swap_ab) -> int32_t {
      int32_t prc = pf_trimul_pack_launch(
          cfg.C_z, cfg.C_z_mid, has_tm_bias ? 1u : 0u, swap_ab ? 1u : 0u, r,
          slab + blk_base, o, s);
      if (prc != AFM_PF_OK) return prc;
      if (o.has_mxfp8) {
        const uint64_t mc = static_cast<uint64_t>(cfg.C_z_mid) * cfg.C_z;
        const int dev = current_dev();
        prc = mxfp8::launch_pack_bf16_to_mxfp8_hbm(
            mxfp8::kPrecisionCompStorageBf16Math,
            slab + blk_base + o.w_lp, slab + blk_base + o.w_lp_q, slab + blk_base + o.sw_lp,
            mc, dev, s);
        if (prc != AFM_PF_OK) return prc;
        prc = mxfp8::launch_pack_bf16_to_mxfp8_hbm(
            mxfp8::kPrecisionCompStorageBf16Math,
            slab + blk_base + o.w_lg, slab + blk_base + o.w_lg_q, slab + blk_base + o.sw_lg,
            mc, dev, s);
        if (prc != AFM_PF_OK) return prc;
        prc = mxfp8::launch_pack_bf16_to_mxfp8_hbm(
            mxfp8::kPrecisionCompStorageBf16Math,
            slab + blk_base + o.w_rp, slab + blk_base + o.w_rp_q, slab + blk_base + o.sw_rp,
            mc, dev, s);
        if (prc != AFM_PF_OK) return prc;
        prc = mxfp8::launch_pack_bf16_to_mxfp8_hbm(
            mxfp8::kPrecisionCompStorageBf16Math,
            slab + blk_base + o.w_rg, slab + blk_base + o.w_rg_q, slab + blk_base + o.sw_rg,
            mc, dev, s);
        if (prc != AFM_PF_OK) return prc;
      }
      return AFM_PF_OK;
    };
    int32_t rc = pack_tm(args->tm_out, blk.tm_out, false);
    if (rc != AFM_PF_OK) return rc;
    rc = pack_tm(args->tm_in, blk.tm_in, swap_in_ab);
    if (rc != AFM_PF_OK) return rc;
  }
  if (blk.has_ta) {
    auto pack_ta = [&](const AfmPfTriAttnRaw& r, const PfTriAttnOffsets& o) -> int32_t {
      return pf_triattn_pack_launch(
          cfg.C_z, cfg.H_tri, cfg.D_tri, has_ta_bias ? 1u : 0u, r,
          slab + blk_base, o, s);
    };
    int32_t rc = pack_ta(args->ta_start, blk.ta_start);
    if (rc != AFM_PF_OK) return rc;
    rc = pack_ta(args->ta_end, blk.ta_end);
    if (rc != AFM_PF_OK) return rc;
  }
  if (blk.has_v1_pair_c128) {
    AfmPfTriMulRaw v1_tmo = args->tm_out;
    AfmPfTriMulRaw v1_tmi = args->tm_in;
    AfmPfTriAttnRaw v1_tas = args->ta_start;
    AfmPfTriAttnRaw v1_tae = args->ta_end;
    auto clear_tm_opt = [&](AfmPfTriMulRaw& r) {
      if (!has_tm_bias) {
        r.left_p_b = r.left_g_b = r.right_p_b = r.right_g_b = r.out_p_b = r.out_g_b = nullptr;
      }
      if (!cfg.norm_pair.has_scale) {
        r.ln_in_scale = r.ln_out_scale = nullptr;
      }
      if (!cfg.norm_pair.has_offset) {
        r.ln_in_offset = r.ln_out_offset = nullptr;
      }
    };
    auto clear_ta_opt = [&](AfmPfTriAttnRaw& r) {
      if (!has_ta_bias) {
        r.g_b = r.o_b = nullptr;
      }
      if (!cfg.norm_pair.has_scale) {
        r.ln_scale = nullptr;
      }
      if (!cfg.norm_pair.has_offset) {
        r.ln_offset = nullptr;
      }
    };
    clear_tm_opt(v1_tmo);
    clear_tm_opt(v1_tmi);
    clear_ta_opt(v1_tas);
    clear_ta_opt(v1_tae);
    const int32_t rc = pf_pack_v1_pair_c128_launch(
        cfg.arch_id, swap_in_ab ? 1u : 0u,
        v1_tmo, v1_tmi, v1_tas, v1_tae,
        slab + blk_base + blk.v1_pair_off, blk.v1_pair_bytes, s);
    if (rc != AFM_PF_OK) return rc;
  }

  auto pack_trans = [&](const AfmPfTransRaw& r, const PfTransOffsets& o, bool swap_ab,
                        uint64_t w_elem_bytes = 2ULL) -> bool {
    const uint64_t c = o.C;
    const uint64_t cc = (o.C_cond > 0u) ? static_cast<uint64_t>(o.C_cond) : c;
    const uint64_t h = o.H;
    if (!o.has_adaln) {
      if (!cpy(o.ln_s, r.ln_scale, c * 4ULL)) return false;
      if (!cpy(o.ln_b, r.ln_offset, c * 4ULL)) return false;
    } else {
      if (!cpy(o.adaln_s_ln_s, r.adaln_s_ln_scale, cc * 4ULL) ||
          !cpy(o.adaln_g_w, r.adaln_gamma_w, c * cc * 2ULL) ||
          !cpy(o.adaln_g_b, r.adaln_gamma_b, c * 4ULL) ||
          !cpy(o.adaln_b_w, r.adaln_beta_w, c * cc * 2ULL) ||
          !cpy(o.og_w, r.og_w, c * cc * 2ULL) ||
          !cpy(o.og_b, r.og_b, c * 4ULL)) {
        return false;
      }
      if (o.has_post_ln) {
        if (!cpy(o.post_ln_s, r.ln_scale, c * 4ULL) ||
            !cpy(o.post_ln_b, r.ln_offset, c * 4ULL)) {
          return false;
        }
      }
    }
    if (o.is_swiglu) {
      const void* w_gate = swap_ab ? r.w_b : r.w_a;
      const void* w_val = swap_ab ? r.w_a : r.w_b;
      if (o.is_double_gate) {
        // Pack as [w_u (linear); w_g (SiLU-gated); w_v (a_to_b)] matching BoltzGen w_ugv!
        return cpy(o.w_ab, w_val, h * c * w_elem_bytes) &&
               cpy(o.w_ab + h * c * w_elem_bytes, w_gate, h * c * w_elem_bytes) &&
               cpy(o.w_ab + 2ULL * h * c * w_elem_bytes, r.w_1, h * c * w_elem_bytes) &&
               cpy(o.w_out, r.w_out, c * h * w_elem_bytes);
      }
      return cpy(o.w_ab, w_gate, h * c * w_elem_bytes) &&
             cpy(o.w_ab + h * c * w_elem_bytes, w_val, h * c * w_elem_bytes) &&
             cpy(o.w_out, r.w_out, c * h * w_elem_bytes);
    }
    return cpy(o.w_ab, r.w_1, h * c * w_elem_bytes) &&
           cpy(o.b_1, r.b_1, h * 4ULL) &&
           cpy(o.w_out, r.w_2, c * h * w_elem_bytes) &&
           cpy(o.b_2, r.b_2, c * 4ULL);
  };

  if (blk.has_pair_trans && !pack_trans(args->pair_trans, blk.pair_trans, false)) {
    return AFM_PF_ERR_CUDA;
  }
  if (blk.has_pair_trans && blk.pair_trans.has_mxfp8) {
    const PfTransOffsets& pt = blk.pair_trans;
    const uint64_t hc = static_cast<uint64_t>(pt.H) * pt.C;
    const int dev = current_dev();
    int32_t rc = mxfp8::launch_pack_bf16_to_mxfp8_hbm(
        mxfp8::kPrecisionCompStorageBf16Math,
        slab + blk_base + pt.w_ab,
        slab + blk_base + pt.w_a_q,
        slab + blk_base + pt.sw_a,
        hc, dev, s);
    if (rc != AFM_PF_OK) return rc;
    rc = mxfp8::launch_pack_bf16_to_mxfp8_hbm(
        mxfp8::kPrecisionCompStorageBf16Math,
        slab + blk_base + pt.w_ab + hc * 2ULL,
        slab + blk_base + pt.w_b_q,
        slab + blk_base + pt.sw_b,
        hc, dev, s);
    if (rc != AFM_PF_OK) return rc;
    rc = mxfp8::launch_pack_bf16_to_mxfp8_hbm(
        mxfp8::kPrecisionCompStorageBf16Math,
        slab + blk_base + pt.w_out,
        slab + blk_base + pt.w_out_q,
        slab + blk_base + pt.sw_out,
        hc, dev, s);
    if (rc != AFM_PF_OK) return rc;
  }
  if (blk.has_single) {
    const AfmPfSingleApbRaw& sa = args->single_apb;
    const PfSingleApbOffsets& o = blk.single_apb;
    const uint64_t cs = cfg.C_s;
    const uint64_t cc = (o.C_cond > 0u) ? static_cast<uint64_t>(o.C_cond) : cs;
    const uint64_t cz = cfg.C_z;
    const uint64_t hs = cfg.H_s;
    const uint64_t ds = cfg.D_s;
    const uint64_t hd = hs * ds;
    if (o.has_adaln) {
      if (!cpy(o.adaln_s_ln_s, sa.adaln_s_ln_scale, cc * 4ULL) ||
          !cpy(o.adaln_g_w, sa.adaln_gamma_w, cs * cc * 2ULL) ||
          !cpy(o.adaln_g_b, sa.adaln_gamma_b, cs * 4ULL) ||
          !cpy(o.adaln_b_w, sa.adaln_beta_w, cs * cc * 2ULL) ||
          !cpy(o.og_w, sa.og_w, cs * cc * 2ULL) ||
          !cpy(o.og_b, sa.og_b, cs * 4ULL)) {
        return AFM_PF_ERR_CUDA;
      }
      if (o.has_qk_norm) {
        if (!cpy(o.q_norm_s, sa.ln_s_scale, ds * 4ULL) ||
            !cpy(o.k_norm_s, sa.ln_s_scale + ds, ds * 4ULL)) {
          return AFM_PF_ERR_CUDA;
        }
        if (sa.ln_s_offset) {
          if (!cpy(o.q_norm_b, sa.ln_s_offset, ds * 4ULL) ||
              !cpy(o.k_norm_b, sa.ln_s_offset + ds, ds * 4ULL)) {
            return AFM_PF_ERR_CUDA;
          }
        }
      }
      if (o.has_kv_adaln && v2) {
        if (!cpy(o.kv_adaln_s_ln_s, v2->kv_adaln_s_ln_s, cc * 4ULL) ||
            !cpy(o.kv_adaln_g_w, v2->kv_adaln_g_w, cs * cc * 2ULL) ||
            (v2->kv_adaln_g_b && !cpy(o.kv_adaln_g_b, v2->kv_adaln_g_b, cs * 4ULL)) ||
            !cpy(o.kv_adaln_b_w, v2->kv_adaln_b_w, cs * cc * 2ULL)) {
          return AFM_PF_ERR_CUDA;
        }
      }
    } else {
      if (!cpy(o.ln_s_s, sa.ln_s_scale, cs * 4ULL) ||
          !cpy(o.ln_s_b, sa.ln_s_offset, cs * 4ULL)) {
        return AFM_PF_ERR_CUDA;
      }
    }
    if (o.has_swa_mod && v2) {
      if (!cpy(o.swa_mod_w, v2->swa_mod_w, 6ULL * cs * cc * 2ULL) ||
          (has_swa_mod_bias && !cpy(o.swa_mod_b, v2->swa_mod_b, 6ULL * cs * 4ULL))) {
        return AFM_PF_ERR_CUDA;
      }
    }
    const uint64_t sa_wb = single_seq_fp32 ? 4ULL : 2ULL;
    if (o.has_z_proj) {
      if (!cpy(o.ln_z_s, sa.ln_z_scale, cz * 4ULL) ||
          !cpy(o.ln_z_b, sa.ln_z_offset, cz * 4ULL) ||
          !cpy(o.z_proj_w, sa.z_proj_w, hs * cz * sa_wb)) {
        return AFM_PF_ERR_CUDA;
      }
    }
    const uint64_t qkv_step = hd * cs * sa_wb;
    if (!cpy(o.w_qkvg, sa.q_w, qkv_step) ||
        !cpy(o.w_qkvg + qkv_step, sa.k_w, qkv_step) ||
        !cpy(o.w_qkvg + 2ULL * qkv_step, sa.v_w, qkv_step) ||
        !cpy(o.w_qkvg + 3ULL * qkv_step, sa.g_w, qkv_step) ||
        !cpy(o.o_w, sa.o_w, cs * hd * sa_wb) ||
        (o.has_q_bias && !cpy(o.q_b, sa.q_b, hd * 4ULL)) ||
        (o.has_go_bias && (!cpy(o.g_b, sa.g_b, hd * 4ULL) || !cpy(o.o_b, sa.o_b, cs * 4ULL)))) {
      return AFM_PF_ERR_CUDA;
    }
    if (!pack_trans(args->single_trans, blk.single_trans, swap_swiglu_ab,
                    single_trans_fp32 ? 4ULL : 2ULL)) {
      return AFM_PF_ERR_CUDA;
    }
    if (blk.single_trans.has_mxfp8) {
      const PfTransOffsets& st_o = blk.single_trans;
      const uint64_t hc = static_cast<uint64_t>(st_o.H) * st_o.C;
      const int dev = current_dev();
      // For double-gate, pack_trans stored [U (0); G (hc*2); V (2*hc*2)].
      // MXFP8 double-gate kernel computes h = silu(X*W_a^T) * (X*W_b^T) * (X*W_v^T),
      // so map W_a <- G, W_b <- U, W_v <- V.
      const uint64_t a_off = st_o.is_double_gate ? (st_o.w_ab + hc * 2ULL) : st_o.w_ab;
      const uint64_t b_off = st_o.is_double_gate ? st_o.w_ab : (st_o.w_ab + hc * 2ULL);
      int32_t rc = mxfp8::launch_pack_bf16_to_mxfp8_hbm(
          mxfp8::kPrecisionCompStorageBf16Math,
          slab + blk_base + a_off,
          slab + blk_base + st_o.w_a_q,
          slab + blk_base + st_o.sw_a,
          hc, dev, s);
      if (rc != AFM_PF_OK) return rc;
      rc = mxfp8::launch_pack_bf16_to_mxfp8_hbm(
          mxfp8::kPrecisionCompStorageBf16Math,
          slab + blk_base + b_off,
          slab + blk_base + st_o.w_b_q,
          slab + blk_base + st_o.sw_b,
          hc, dev, s);
      if (rc != AFM_PF_OK) return rc;
      if (st_o.is_double_gate) {
        rc = mxfp8::launch_pack_bf16_to_mxfp8_hbm(
            mxfp8::kPrecisionCompStorageBf16Math,
            slab + blk_base + st_o.w_ab + 2ULL * hc * 2ULL,
            slab + blk_base + st_o.w_v_q,
            slab + blk_base + st_o.sw_v,
            hc, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
      rc = mxfp8::launch_pack_bf16_to_mxfp8_hbm(
          mxfp8::kPrecisionCompStorageBf16Math,
          slab + blk_base + st_o.w_out,
          slab + blk_base + st_o.w_out_q,
          slab + blk_base + st_o.sw_out,
          hc, dev, s);
      if (rc != AFM_PF_OK) return rc;
    }
  }
  if (blk.has_msa) {
    const AfmPfMsaOpmRaw& op = args->msa_opm;
    const PfMsaOpmOffsets& oo = blk.msa_opm;
    const uint64_t cm = cfg.C_m;
    const uint64_t cz = cfg.C_z;
    const uint64_t opm = kPfOpmC;
    const bool opm_lr_bias = (cfg.op_flags & AFM_PF_OP_OPM_HAS_LR_BIAS) != 0ULL;
    const bool opm_out_bias = (cfg.op_flags & AFM_PF_OP_OPM_HAS_OUT_BIAS) != 0ULL;
    if (!cpy(oo.ln_s, op.ln_scale, cm * 4ULL) ||
        !cpy(oo.ln_b, op.ln_offset, cm * 4ULL) ||
        !cpy(oo.w_lr, op.left_w, opm * cm * 2ULL) ||
        !cpy(oo.w_lr + opm * cm * 2ULL, op.right_w, opm * cm * 2ULL) ||
        (opm_lr_bias && !cpy(oo.b_l, op.left_b, opm * 4ULL)) ||
        (opm_lr_bias && !cpy(oo.b_r, op.right_b, opm * 4ULL)) ||
        !cpy(oo.w_out, op.out_w, cz * opm * opm * 2ULL) ||
        (opm_out_bias && !cpy(oo.b_out, op.out_b, cz * 4ULL))) {
      return AFM_PF_ERR_CUDA;
    }
    const bool skip_last_m = (cfg.op_flags & AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE) != 0ULL;
    const bool pack_m_update = !(skip_last_m && (args->blk_idx + 1u == cfg.num_blocks));
    if (pack_m_update) {
      const AfmPfMsaPwaRaw& pw = args->msa_pwa;
      const PfMsaPwaOffsets& po = blk.msa_pwa;
      const uint64_t hm = cfg.H_m;
      const uint64_t hd = hm * cfg.D_m;
      if (!cpy(po.ln_m_s, pw.ln_m_scale, cm * 4ULL) ||
          !cpy(po.ln_m_b, pw.ln_m_offset, cm * 4ULL) ||
          !cpy(po.ln_z_s, pw.ln_z_scale, cz * 4ULL) ||
          !cpy(po.ln_z_b, pw.ln_z_offset, cz * 4ULL) ||
          !cpy(po.z_proj_w, pw.z_proj_w, hm * cz * 2ULL) ||
          !cpy(po.w_vg, pw.v_w, hd * cm * 2ULL) ||
          !cpy(po.w_vg + hd * cm * 2ULL, pw.g_w, hd * cm * 2ULL) ||
          !cpy(po.w_o, pw.o_w, cm * hd * 2ULL) ||
          !cpy(po.b_o, pw.o_b, cm * 4ULL)) {
        return AFM_PF_ERR_CUDA;
      }
      if (!pack_trans(args->msa_trans, blk.msa_trans, false)) return AFM_PF_ERR_CUDA;
    }
  }
  return AFM_PF_OK;
#endif  // AFM_PF_HAS_CUDA
}

int32_t pf_pairformer_fwd(const AfmPfPairformerFwdArgs* args, void* stream) noexcept {
  if (!args || (args->struct_bytes != sizeof(AfmPfPairformerFwdArgs) &&
                args->struct_bytes != sizeof(AfmPfPairformerFwdArgsV2))) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->_pad0 != 0u || args->flags != 0u || args->save_for_bwd > 1u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const AfmPfPairformerFwdArgsV2* pf_v2 =
      (args->struct_bytes == sizeof(AfmPfPairformerFwdArgsV2))
          ? reinterpret_cast<const AfmPfPairformerFwdArgsV2*>(args)
          : nullptr;
  const void* extra_single_bias = nullptr;
  uint8_t extra_single_bias_bf16 = 0u;
  if (pf_v2) {
    if (pf_v2->extra_single_bias_is_bf16 > 1u) return AFM_PF_ERR_INVALID_ARG;
    for (int i = 0; i < 7; ++i) {
      if (pf_v2->_pad_v2[i] != 0u) return AFM_PF_ERR_INVALID_ARG;
    }
    extra_single_bias = pf_v2->extra_single_attn_bias;
    extra_single_bias_bf16 = pf_v2->extra_single_bias_is_bf16;
  }
  if (args->cfg.B_samples != 1u || args->cfg.model_kind == AFM_PF_MODEL_DIFFUSION ||
      args->cfg.model_kind == AFM_PF_MODEL_MSA_PAIRFORMER) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  PfBlockLayout blk{};
  AfmPfSizes sz{};
  PfBlockTapeLayout tlay{};
  const int32_t st = pf_compute_layout(args->cfg, &blk, &sz, &tlay);
  if (st != AFM_PF_OK) return st;
  if (!args->z_in || !args->z_out) return AFM_PF_ERR_INVALID_ARG;
  if (blk.has_single && (!args->s_in || !args->s_out)) return AFM_PF_ERR_INVALID_ARG;
  if ((args->cfg.op_flags & AFM_PF_OP_MASK_SEPARABLE_PADDED) != 0ULL &&
      args->seq_mask_u8 == nullptr && args->pair_mask_2d_u8 == nullptr) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(args->slab, AFM_PF_ALIGN) ||
      !ptr_aligned(args->scratch, AFM_PF_ALIGN) ||
      !ptr_aligned(args->cublas_ws, AFM_PF_ALIGN)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->slab_bytes < sz.slab_bytes || args->scratch_bytes < sz.fwd_scratch_bytes ||
      args->cublas_ws_bytes < AFM_PF_CUBLAS_WS_BYTES) {
    return AFM_PF_ERR_OOM;
  }
  if (args->save_for_bwd) {
    if (!blk.bwd_supported || !ptr_aligned(args->tape_out, AFM_PF_ALIGN)) {
      return AFM_PF_ERR_INVALID_ARG;
    }
    if (args->tape_bytes < sz.bwd_tape_bytes) return AFM_PF_ERR_OOM;
  }

  const bool single_seq_fp32 = (args->cfg.op_flags & AFM_PF_OP_SINGLE_SEQ_FP32) != 0ULL;
  const uint64_t z_bytes = static_cast<uint64_t>(args->cfg.L) * args->cfg.L * args->cfg.C_z * 2ULL;
  const uint64_t s_elem_b = single_seq_fp32 ? 4ULL : 2ULL;
  const uint64_t s_bytes =
      blk.has_single ? static_cast<uint64_t>(args->cfg.L) * args->cfg.C_s * s_elem_b : 0ULL;
  const uint64_t extra_single_bytes =
      (extra_single_bias && blk.has_single)
          ? (static_cast<uint64_t>(args->cfg.L) * args->cfg.L * (extra_single_bias_bf16 ? 2ULL : 4ULL))
          : 0ULL;
  if (!check_disjoint_ranges(
          {{args->z_out, z_bytes}, {args->s_out, s_bytes},
           {args->scratch, args->scratch_bytes}, {args->cublas_ws, args->cublas_ws_bytes},
           {args->tape_out, args->save_for_bwd ? args->tape_bytes : 0ULL}},
          {{args->slab, args->slab_bytes}, {args->seq_mask_u8, args->cfg.L},
           {args->pair_mask_2d_u8, static_cast<uint64_t>(args->cfg.L) * args->cfg.L},
           {extra_single_bias, extra_single_bytes}})) {
    return AFM_PF_ERR_INVALID_ARG;
  }

#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const bool single_trans_fp32 =
      single_seq_fp32 || ((args->cfg.op_flags & AFM_PF_OP_SINGLE_TRANS_FP32) != 0ULL);
  const AfmPfConfig& cfg = args->cfg;
  auto s = static_cast<cudaStream_t>(stream);
  auto* slab = static_cast<const uint8_t*>(args->slab);
  auto* ws = static_cast<uint8_t*>(args->scratch);
  // Floor oversized scratch capacity to AFM_PF_ALIGN so all tail-carved buffers stay 256B-aligned.
  uint64_t ws_rem = args->scratch_bytes & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
  auto* tape = args->save_for_bwd ? static_cast<uint8_t*>(args->tape_out) : nullptr;
  const int dev = current_dev();

  uint64_t z_a = 0, s_a = 0;
  if (!align256_checked(z_bytes, &z_a) || !align256_checked(s_bytes, &s_a)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  uint8_t* z_buf[2] = {ws, ws + z_a};
  ws += 2ULL * z_a;
  ws_rem -= 2ULL * z_a;
  uint8_t* s_buf[2] = {nullptr, nullptr};
  if (blk.has_single) {
    s_buf[0] = ws;
    s_buf[1] = ws + s_a;
    ws += 2ULL * s_a;
    ws_rem -= 2ULL * s_a;
  }

  const PairMaskResolution pm =
      pf_resolve_pair_masks(cfg.op_flags, args->seq_mask_u8, args->pair_mask_2d_u8);
  const PfPairRouteDecision route = pf_decide_pair_route(cfg, blk, pm);
  const bool use_v1 = route.use_v1;
  const Tc2ArchOps* v1_ops = nullptr;
  if (use_v1) {
    if (tc2_trunk_get_arch_ops(cfg.arch_id, &v1_ops) != TC2_OK || !v1_ops ||
        !v1_ops->trimul_fwd || !v1_ops->triattn_fwd) {
      return AFM_PF_ERR_UNSUPPORTED_ARCH;
    }
  }
  const uint8_t* v1_seq_mask = pm.eff_seq_mask;
  if (use_v1 && !v1_seq_mask) {
    // Blackwell k1k3b rejects a null seq_mask_u8; synthesize an all-ones [L] mask ONCE outside the loop.
    uint64_t ones_b = 0;
    if (!align256_checked(cfg.L, &ones_b) || ws_rem < ones_b) return AFM_PF_ERR_OOM;
    if (cudaMemsetAsync(ws, 1, static_cast<size_t>(cfg.L), s) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
    v1_seq_mask = ws;
    ws += ones_b;
    ws_rem -= ones_b;
  }

  const uint64_t seam25_bias_b =
      blk.has_single ? ((static_cast<uint64_t>(cfg.H_s) * cfg.L * cfg.L * 2ULL + (AFM_PF_ALIGN - 1ULL)) &
                        ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL))
                     : 0ULL;
  const uint64_t seam25_sn_b =
      blk.has_single ? ((static_cast<uint64_t>(cfg.L) * cfg.C_s * 2ULL + (AFM_PF_ALIGN - 1ULL)) &
                        ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL))
                     : 0ULL;
  const uint64_t seam25_single_need =
      seam25_bias_b + seam25_sn_b * (blk.single_apb.has_adaln ? 3ULL : 1ULL) +
      4ULL * seam25_sn_b + seam25_sn_b;
  const bool seam25_ok =
      !extra_single_bias &&
      !single_seq_fp32 &&
      (cfg.arch_id == 120u) &&
      ((cfg.op_flags & (AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_FAST_FP8_F16)) == 0ULL) &&
      blk.has_single && blk.single_apb.has_z_proj &&
      (cfg.C_z == 128u || cfg.C_z == 256u) &&
      (blk.pair_trans.is_swiglu != 0u) &&
      ((blk.pair_trans.H & 63u) == 0u) &&
      (cfg.H_s > 0u && cfg.H_s <= 64u) &&
      ptr_aligned(args->z_in, 16u) && ptr_aligned(args->z_out, 16u) &&
      (ws_rem >= z_a + seam25_single_need) &&
      !(args->save_for_bwd != 0u &&
        (pm.eff_seq_mask != nullptr || pm.eff_pair_mask != nullptr)) &&
      !(pm.preserve_invalid && !pm.all_valid &&
        (pm.eff_seq_mask != nullptr || pm.eff_pair_mask != nullptr));

  PfBwdTapePlan bwd_plan{};
  if (args->save_for_bwd) {
    const int32_t bp_rc = pf_bwd_plan_tape_from_cfg(
        cfg, afm_pf_get_vram_budget_bytes(&cfg), blk.has_single != 0u, false, &bwd_plan);
    if (bp_rc != AFM_PF_OK) return bp_rc;
  }

  PfBlockDispatchCounts dispatch_counts{};
  for (uint32_t b = 0; b < cfg.num_blocks; ++b) {
    const uint8_t* zi = (b == 0u) ? static_cast<const uint8_t*>(args->z_in) : z_buf[(b - 1u) & 1u];
    uint8_t* zo = (b + 1u == cfg.num_blocks) ? static_cast<uint8_t*>(args->z_out) : z_buf[b & 1u];
    const PfBwdBlockTapeOffsets* bwd_blk = args->save_for_bwd ? &bwd_plan.blocks[b] : nullptr;
    uint8_t* tb = (tape && bwd_blk) ? (tape + bwd_blk->base_off) : nullptr;
    const uint8_t* pt_in_ptr = nullptr;

    int32_t rc = run_pair_stack_block(
        cfg, blk, b, slab, zi, zo, pm.eff_seq_mask, pm.eff_pair_mask,
        use_v1, v1_ops, v1_seq_mask,
        ws, ws_rem, args->cublas_ws, args->cublas_ws_bytes,
        tb, bwd_blk, args->save_for_bwd != 0u, s,
        seam25_ok, &pt_in_ptr, &dispatch_counts);
    if (rc != AFM_PF_OK) return rc;

    if (blk.has_single) {
      const uint64_t blk_base = blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
      const uint8_t* blk_ptr = slab + blk_base;
      const uint8_t* si = (b == 0u) ? static_cast<const uint8_t*>(args->s_in) : s_buf[(b - 1u) & 1u];
      uint8_t* so = (b + 1u == cfg.num_blocks) ? static_cast<uint8_t*>(args->s_out) : s_buf[b & 1u];
      // Single APB updates s_l using updated z_{l+1} (zo) -> intermediate s_buf/ws, then SingleTrans -> so.
      uint8_t* s_mid = (b + 1u == cfg.num_blocks) ? s_buf[b & 1u] : so;
      const PfSingleApbOffsets& ao = blk.single_apb;
      uint8_t* seam25_bias_ptr = nullptr;
      uint8_t* apb_ws = ws;
      uint64_t apb_ws_rem = ws_rem;
      if (seam25_ok) {
        seam25_bias_ptr = ws + z_a;
        apb_ws = ws + z_a + seam25_bias_b;
        apb_ws_rem = ws_rem - (z_a + seam25_bias_b);
        const PfTransOffsets& pt = blk.pair_trans;
        megafuse::Seam25LaunchParams sp{};
        sp.L = cfg.L;
        sp.H = pt.H;
        sp.H_s = cfg.H_s;
        sp.norm_pt_kind = cfg.norm_pair.kind;
        sp.norm_pt_scale = cfg.norm_pair.has_scale;
        sp.norm_pt_offset = cfg.norm_pair.has_offset;
        sp.norm_z_kind = cfg.norm_pair.kind;
        sp.norm_z_scale = cfg.norm_pair.has_scale;
        sp.norm_z_offset = cfg.norm_pair.has_offset;
        sp.add_res = 1u;
        sp.eps_pt = resolve_eps(cfg.norm_pair, cfg.ln_eps_f32);
        sp.eps_z = resolve_eps(cfg.norm_pair, cfg.ln_eps_f32);
        sp.z_in = pt_in_ptr;
        sp.pt_ln_s = pf_off_ptr<float>(blk_ptr, pt.ln_s);
        sp.pt_ln_b = pf_off_ptr<float>(blk_ptr, pt.ln_b);
        const auto* w_ab_ptr = static_cast<const uint8_t*>(pf_off_ptr(blk_ptr, pt.w_ab));
        sp.w_a = w_ab_ptr;
        sp.w_b = w_ab_ptr ? (w_ab_ptr + static_cast<uint64_t>(pt.H) * pt.C * 2ULL) : nullptr;
        sp.w_out = pf_off_ptr(blk_ptr, pt.w_out);
        sp.apb_ln_z_s = pf_off_ptr<float>(blk_ptr, ao.ln_z_s);
        sp.apb_ln_z_b = pf_off_ptr<float>(blk_ptr, ao.ln_z_b);
        sp.z_proj_w = pf_off_ptr(blk_ptr, ao.z_proj_w);
        sp.seq_mask_u8 = pm.eff_seq_mask;
        sp.pair_mask_2d = pm.eff_pair_mask;
        sp.z_out = zo;
        sp.pair_bias_out = seam25_bias_ptr;
        sp.pt_ln_stats_out = nullptr;
        rc = megafuse::launch_seam25_swiglu_dual_emit(
            static_cast<int32_t>(cfg.C_z), sp, dev, s);
        if (rc != AFM_PF_OK) return rc;
        ++dispatch_counts.seam25_blocks;
        ++dispatch_counts.pairtrans_bf16_blocks;
      }
      PfSingleApbParams ap{};
      ap.B = 1u;
      ap.L = cfg.L;
      ap.C_s = cfg.C_s;
      ap.C_z = cfg.C_z;
      ap.H_s = cfg.H_s;
      ap.D_s = cfg.D_s;
      ap.norm_s_kind = cfg.norm_single.kind;
      ap.norm_s_scale = cfg.norm_single.has_scale;
      ap.norm_s_offset = cfg.norm_single.has_offset;
      ap.norm_z_kind = cfg.norm_pair.kind;
      ap.norm_z_scale = cfg.norm_pair.has_scale;
      ap.norm_z_offset = cfg.norm_pair.has_offset;
      ap.has_adaln = ao.has_adaln;
      ap.has_q_bias = ao.has_q_bias;
      ap.has_go_bias = ao.has_go_bias;
      ap.use_precomputed_bias = (seam25_ok || !ao.has_z_proj || extra_single_bias != nullptr) ? 1u : 0u;
      ap.eps_s = resolve_eps(cfg.norm_single, cfg.ln_eps_f32);
      ap.eps_z = resolve_eps(cfg.norm_pair, cfg.ln_eps_f32);
      ap.mask_bias = (cfg.model_kind == AFM_PF_MODEL_BOLTZ2) ? -1e6f : -1e9f;
      ap.ln_s_s = pf_off_ptr<float>(blk_ptr, ao.ln_s_s);
      ap.ln_s_b = pf_off_ptr<float>(blk_ptr, ao.ln_s_b);
      ap.ln_z_s = pf_off_ptr<float>(blk_ptr, ao.ln_z_s);
      ap.ln_z_b = pf_off_ptr<float>(blk_ptr, ao.ln_z_b);
      ap.z_proj_w = pf_off_ptr(blk_ptr, ao.z_proj_w);
      ap.w_qkvg = pf_off_ptr(blk_ptr, ao.w_qkvg);
      ap.q_b = pf_off_ptr<float>(blk_ptr, ao.q_b);
      ap.g_b = pf_off_ptr<float>(blk_ptr, ao.g_b);
      ap.o_w = pf_off_ptr(blk_ptr, ao.o_w);
      ap.o_b = pf_off_ptr<float>(blk_ptr, ao.o_b);

      const void* apb_bias_in = seam25_bias_ptr;
      const void* apb_z_in = seam25_ok ? nullptr : zo;
      if (single_seq_fp32) {
        rc = pf_single_apb_fp32_fwd_launch(
            ap, reinterpret_cast<const float*>(si), zo, nullptr,
            extra_single_bias, extra_single_bias_bf16,
            reinterpret_cast<float*>(s_mid), pm.eff_seq_mask,
            ws, ws_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      } else {
        if (extra_single_bias != nullptr) {
          if (apb_ws_rem < seam25_bias_b) return AFM_PF_ERR_OOM;
          uint8_t* extra_bias_buf = apb_ws;
          apb_ws += seam25_bias_b;
          apb_ws_rem -= seam25_bias_b;
          if (ao.has_z_proj) {
            PfDiffBiasBlockWeights bw1{};
            bw1.ln_z_s = ap.ln_z_s;
            bw1.ln_z_b = ap.ln_z_b;
            bw1.z_proj_w = ap.z_proj_w;
            bw1.z_proj_b = nullptr;
            PfDiffPrecomputeBiasParams bp1{};
            bp1.num_blocks = 1u;
            bp1.L = cfg.L;
            bp1.C_z = cfg.C_z;
            bp1.H_s = cfg.H_s;
            bp1.norm_z_kind = ap.norm_z_kind;
            bp1.norm_z_scale = ap.norm_z_scale;
            bp1.norm_z_offset = ap.norm_z_offset;
            bp1.eps_z = ap.eps_z;
            rc = pf_diff_precompute_all_biases_launch(bp1, zo, &bw1, extra_bias_buf, s);
            if (rc != AFM_PF_OK) return rc;
          } else {
            if (cudaMemsetAsync(extra_bias_buf, 0, static_cast<size_t>(seam25_bias_b), s) != cudaSuccess) {
              return AFM_PF_ERR_CUDA;
            }
          }
          rc = pf_diff_fold_extra_and_mask_bf16_launch(
              extra_bias_buf, 1u, cfg.H_s, cfg.L,
              extra_single_bias, extra_single_bias_bf16,
              nullptr, nullptr, ap.mask_bias, s);
          if (rc != AFM_PF_OK) return rc;
          apb_bias_in = extra_bias_buf;
          apb_z_in = nullptr;
        }

        void* save_bias = (tb && bwd_blk && bwd_blk->apb_bias != 0ULL) ? (tb + bwd_blk->apb_bias) : nullptr;
        // single_apb_tu.cu emits ungated pre-gate O [B, L, H_s*D_s] BF16 and natural-log LSE [B, H_s, L] FP32.
        void* save_o = (tb && bwd_blk && bwd_blk->apb_o != 0ULL) ? (tb + bwd_blk->apb_o) : nullptr;
        float* save_lse = (tb && bwd_blk && bwd_blk->apb_lse != 0ULL)
                              ? reinterpret_cast<float*>(tb + bwd_blk->apb_lse)
                              : nullptr;
        if (tb && bwd_blk) {
          if (cudaMemcpyAsync(
                  tb + bwd_blk->s_in, si, static_cast<size_t>(s_bytes),
                  cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
            return AFM_PF_ERR_CUDA;
          }
        }
        rc = pf_single_apb_fwd_launch(
            ap, si, nullptr, apb_z_in, apb_bias_in, s_mid,
            pm.eff_seq_mask, nullptr,
            nullptr, save_bias, nullptr, save_o, save_lse,
            apb_ws, apb_ws_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
        if (tb && bwd_blk && bwd_blk->s_post_apb != 0ULL) {
          if (cudaMemcpyAsync(
                  tb + bwd_blk->s_post_apb, s_mid, static_cast<size_t>(s_bytes),
                  cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
            return AFM_PF_ERR_CUDA;
          }
        }
      }

      const PfTransOffsets& sto = blk.single_trans;
      PfTransParams tp{};
      tp.num_tokens = cfg.L;
      tp.C = sto.C;
      tp.H = sto.H;
      tp.is_swiglu = sto.is_swiglu;
      tp.has_adaln = sto.has_adaln;
      tp.norm_kind = cfg.norm_single.kind;
      tp.has_scale = cfg.norm_single.has_scale;
      tp.has_offset = cfg.norm_single.has_offset;
      tp.eps = resolve_eps(cfg.norm_single, cfg.ln_eps_f32);
      tp.ln_s = pf_off_ptr<float>(blk_ptr, sto.ln_s);
      tp.ln_b = pf_off_ptr<float>(blk_ptr, sto.ln_b);
      tp.w_ab = pf_off_ptr(blk_ptr, sto.w_ab);
      tp.w_out = pf_off_ptr(blk_ptr, sto.w_out);
      tp.b_1 = pf_off_ptr<float>(blk_ptr, sto.b_1);
      tp.b_2 = pf_off_ptr<float>(blk_ptr, sto.b_2);
      if (single_trans_fp32) {
        rc = pf_single_trans_fp32_fwd_launch(
            tp, s_mid, so, single_seq_fp32 ? 1u : 0u,
            ws, ws_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
      } else {
        rc = pf_trans_fwd_launch(
            tp, s_mid, nullptr, so, nullptr,
            ws, ws_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
      }
      if (rc != AFM_PF_OK) return rc;
    }
  }
  {
    AfmPfRouteStats stats{};
    stats.route_kind = route.route_kind;
    stats.v1_pair_blocks = use_v1 ? cfg.num_blocks : 0u;
    stats.generic_pair_blocks = use_v1 ? 0u : cfg.num_blocks;
    stats.fallback_reason = route.fallback_reason;
    stats.model_kind = cfg.model_kind;
    stats.L = cfg.L;
    stats.C_z = cfg.C_z;
    stats.num_blocks = cfg.num_blocks;
    stats.is_capturing = stream_is_capturing(s);
    stats.op_flags = cfg.op_flags;
    const uint32_t eff_tier = args->save_for_bwd ? bwd_plan.tier_mask : 0u;
    const uint64_t eff_tape_bytes = args->save_for_bwd ? bwd_plan.total_bytes : 0ULL;
    pf_record_route_stats(stats, &dispatch_counts, eff_tier, eff_tape_bytes);
  }
  return AFM_PF_OK;
#endif  // AFM_PF_HAS_CUDA
}

int32_t pf_msa_module_fwd(const AfmPfMsaModuleFwdArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfMsaModuleFwdArgs)) return AFM_PF_ERR_INVALID_ARG;
  if (args->_pad0 != 0u || args->_pad1 != 0u || args->flags != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (args->cfg.model_kind != AFM_PF_MODEL_MSA_PAIRFORMER || args->cfg.N_msa == 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  PfBlockLayout blk{};
  AfmPfSizes sz{};
  const int32_t st = pf_compute_layout(args->cfg, &blk, &sz);
  if (st != AFM_PF_OK) return st;
  if (!args->m_in || !args->z_in || !args->z_out) return AFM_PF_ERR_INVALID_ARG;
  if ((args->cfg.op_flags & AFM_PF_OP_MASK_SEPARABLE_PADDED) != 0ULL &&
      args->seq_mask_u8 == nullptr && args->pair_mask_2d_u8 == nullptr) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(args->slab, AFM_PF_ALIGN) ||
      !ptr_aligned(args->scratch, AFM_PF_ALIGN) ||
      !ptr_aligned(args->cublas_ws, AFM_PF_ALIGN)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->slab_bytes < sz.slab_bytes || args->scratch_bytes < sz.fwd_scratch_bytes ||
      args->cublas_ws_bytes < AFM_PF_CUBLAS_WS_BYTES) {
    return AFM_PF_ERR_OOM;
  }
  const uint64_t z_bytes = static_cast<uint64_t>(args->cfg.L) * args->cfg.L * args->cfg.C_z * 2ULL;
  const uint64_t m_bytes = static_cast<uint64_t>(args->cfg.N_msa) * args->cfg.L * args->cfg.C_m * 2ULL;
  if (!check_disjoint_ranges(
          {{args->z_out, z_bytes}, {args->m_out, args->m_out ? m_bytes : 0ULL},
           {args->scratch, args->scratch_bytes}, {args->cublas_ws, args->cublas_ws_bytes}},
          {{args->slab, args->slab_bytes}, {args->seq_mask_u8, args->cfg.L},
           {args->msa_mask_u8, static_cast<uint64_t>(args->cfg.N_msa) * args->cfg.L},
           {args->pair_mask_2d_u8, static_cast<uint64_t>(args->cfg.L) * args->cfg.L},
           {args->seq_weights_f32, static_cast<uint64_t>(args->cfg.N_msa) * 4ULL}})) {
    return AFM_PF_ERR_INVALID_ARG;
  }

#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const AfmPfConfig& cfg = args->cfg;
  auto s = static_cast<cudaStream_t>(stream);
  auto* slab = static_cast<const uint8_t*>(args->slab);
  auto* ws = static_cast<uint8_t*>(args->scratch);
  // Floor oversized scratch capacity to AFM_PF_ALIGN so all tail-carved buffers stay 256B-aligned.
  uint64_t ws_rem = args->scratch_bytes & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
  const int dev = current_dev();

  uint64_t z_a = 0, m_a = 0;
  if (!align256_checked(z_bytes, &z_a) || !align256_checked(m_bytes, &m_a)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  uint8_t* z_buf[2] = {ws, ws + z_a};
  ws += 2ULL * z_a;
  ws_rem -= 2ULL * z_a;
  uint8_t* m_buf[2] = {ws, ws + m_a};
  ws += 2ULL * m_a;
  ws_rem -= 2ULL * m_a;

  const PairMaskResolution pm =
      pf_resolve_pair_masks(cfg.op_flags, args->seq_mask_u8, args->pair_mask_2d_u8);
  const PfPairRouteDecision route = pf_decide_pair_route(cfg, blk, pm);
  const bool use_v1 = route.use_v1;
  const Tc2ArchOps* v1_ops = nullptr;
  if (use_v1) {
    if (tc2_trunk_get_arch_ops(cfg.arch_id, &v1_ops) != TC2_OK || !v1_ops ||
        !v1_ops->trimul_fwd || !v1_ops->triattn_fwd) {
      return AFM_PF_ERR_UNSUPPORTED_ARCH;
    }
  }
  const uint8_t* v1_seq_mask = pm.eff_seq_mask;
  PfBlockDispatchCounts dispatch_counts{};
  if (use_v1 && !v1_seq_mask) {
    uint64_t ones_b = 0;
    if (!align256_checked(cfg.L, &ones_b) || ws_rem < ones_b) return AFM_PF_ERR_OOM;
    if (cudaMemsetAsync(ws, 1, static_cast<size_t>(cfg.L), s) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
    v1_seq_mask = ws;
    ws += ones_b;
    ws_rem -= ones_b;
  }

  const bool skip_last_m = (cfg.op_flags & AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE) != 0ULL;
  const bool opm_after_pwa = (cfg.op_flags & AFM_PF_OP_MSA_OPM_AFTER_PWA) != 0ULL;
  const bool bias_after_mean = (cfg.op_flags & AFM_PF_OP_OPM_BIAS_AFTER_MEAN) != 0ULL;
  const float msa_eps = resolve_eps(cfg.norm_msa, cfg.ln_eps_f32);
  const float pair_eps = resolve_eps(cfg.norm_pair, cfg.ln_eps_f32);

  for (uint32_t b = 0; b < cfg.num_blocks; ++b) {
    const uint64_t blk_base = blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
    const uint8_t* mi = (b == 0u) ? static_cast<const uint8_t*>(args->m_in) : m_buf[(b - 1u) & 1u];
    const uint8_t* zi = (b == 0u) ? static_cast<const uint8_t*>(args->z_in) : z_buf[(b - 1u) & 1u];
    uint8_t* z_after_opm = z_buf[b & 1u];
    uint8_t* z_out_blk = (b + 1u == cfg.num_blocks) ? static_cast<uint8_t*>(args->z_out) : z_buf[b & 1u];
    const uint8_t* blk_ptr = slab + blk_base;
    const bool update_m = !(skip_last_m && (b + 1u == cfg.num_blocks));

    auto run_opm = [&](const uint8_t* m_src) -> int32_t {
      const PfMsaOpmOffsets& oo = blk.msa_opm;
      const bool use_mxfp8_opm =
          (cfg.arch_id == 120u) &&
          ((cfg.op_flags & AFM_PF_OP_FAST_MXFP8) != 0ULL) &&
          (!pm.preserve_invalid || pm.all_valid) &&
          (args->seq_weights_f32 == nullptr) &&
          tc2::trunk::opm_mx_is_valid_cm(static_cast<int32_t>(cfg.C_m)) &&
          tc2::trunk::opm_mx_is_valid_cz(static_cast<int32_t>(cfg.C_z));
      if (use_mxfp8_opm) {
        // W5-MXFP8 Target B (performance guard: opmFusedH16K stays OFF on sm_120a).
        tc2::trunk::MxFp8FusedOpmParams mp{};
        mp.S = cfg.N_msa;
        mp.L = cfg.L;
        mp.c_m = cfg.C_m;
        mp.c_opm = kPfOpmC;
        mp.c_z = cfg.C_z;
        mp.norm_kind = cfg.norm_msa.kind;
        mp.norm_has_scale = cfg.norm_msa.has_scale;
        mp.norm_has_offset = cfg.norm_msa.has_offset;
        mp.bias_after_mean = bias_after_mean ? 1u : 0u;
        mp.add_res = 1u;
        mp.w_out_is_clcrf = 0u;
        mp.eps = msa_eps;
        mp.m_in = m_src;
        mp.ln_s = pf_off_ptr<float>(blk_ptr, oo.ln_s);
        mp.ln_b = pf_off_ptr<float>(blk_ptr, oo.ln_b);
        const auto* w_lr_ptr = static_cast<const uint8_t*>(pf_off_ptr(blk_ptr, oo.w_lr));
        mp.w_l = w_lr_ptr;
        mp.w_r = w_lr_ptr ? (w_lr_ptr + static_cast<uint64_t>(kPfOpmC) * cfg.C_m * 2ULL) : nullptr;
        mp.b_l = pf_off_ptr<float>(blk_ptr, oo.b_l);
        mp.b_r = pf_off_ptr<float>(blk_ptr, oo.b_r);
        mp.w_out_bf16 = pf_off_ptr(blk_ptr, oo.w_out);
        mp.b_out = pf_off_ptr<float>(blk_ptr, oo.b_out);
        mp.seq_mask_u8 = pm.eff_seq_mask;
        mp.msa_mask_u8 = args->msa_mask_u8;
        mp.pair_mask_2d = pm.eff_pair_mask;
        mp.z_in = zi;
        mp.z_out = z_after_opm;
        mp.scratch = ws;
        mp.scratch_bytes = ws_rem;
        return tc2::trunk::launch_mxfp8_fused_opm(1, mp, dev, s);
      }
      PfOpmParams op{};
      op.L = cfg.L;
      op.N_msa = cfg.N_msa;
      op.C_m = cfg.C_m;
      op.C_z = cfg.C_z;
      op.C_opm = kPfOpmC;
      op.bias_after_mean = bias_after_mean ? 1u : 0u;
      op.norm_kind = cfg.norm_msa.kind;
      op.has_scale = cfg.norm_msa.has_scale;
      op.has_offset = cfg.norm_msa.has_offset;
      op.preserve_invalid = pm.preserve_invalid ? 1u : 0u;
      op.eps_norm = msa_eps;
      op.eps_denom = 1e-3f;
      op.ln_s = pf_off_ptr<float>(blk_ptr, oo.ln_s);
      op.ln_b = pf_off_ptr<float>(blk_ptr, oo.ln_b);
      op.w_lr = pf_off_ptr(blk_ptr, oo.w_lr);
      op.b_l = pf_off_ptr<float>(blk_ptr, oo.b_l);
      op.b_r = pf_off_ptr<float>(blk_ptr, oo.b_r);
      op.w_out = pf_off_ptr(blk_ptr, oo.w_out);
      op.b_out = pf_off_ptr<float>(blk_ptr, oo.b_out);
      return pf_opm_fwd_launch(
          op, m_src, zi, z_after_opm, pm.eff_seq_mask, args->msa_mask_u8,
          pm.eff_pair_mask, args->seq_weights_f32,
          ws, ws_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
    };

    auto run_m_update = [&](const uint8_t* z_src, const uint8_t** out_m_ptr) -> int32_t {
      if (update_m) {
        uint8_t* m_mid = m_buf[b & 1u];
        uint8_t* m_dst = (b + 1u == cfg.num_blocks && args->m_out)
                             ? static_cast<uint8_t*>(args->m_out)
                             : m_buf[b & 1u];
        const PfMsaPwaOffsets& po = blk.msa_pwa;
        PfMsaPwaParams pp{};
        pp.L = cfg.L;
        pp.N_msa = cfg.N_msa;
        pp.C_m = cfg.C_m;
        pp.C_z = cfg.C_z;
        pp.H_m = cfg.H_m;
        pp.D_m = cfg.D_m;
        pp.norm_m_kind = cfg.norm_msa.kind;
        pp.norm_m_scale = cfg.norm_msa.has_scale;
        pp.norm_m_offset = cfg.norm_msa.has_offset;
        pp.norm_z_kind = cfg.norm_pair.kind;
        pp.norm_z_scale = cfg.norm_pair.has_scale;
        pp.norm_z_offset = cfg.norm_pair.has_offset;
        pp.eps_m = msa_eps;
        pp.eps_z = pair_eps;
        pp.mask_bias = (cfg.model_kind == AFM_PF_MODEL_BOLTZ2) ? -1e6f : -1e9f;
        pp.ln_m_s = pf_off_ptr<float>(blk_ptr, po.ln_m_s);
        pp.ln_m_b = pf_off_ptr<float>(blk_ptr, po.ln_m_b);
        pp.ln_z_s = pf_off_ptr<float>(blk_ptr, po.ln_z_s);
        pp.ln_z_b = pf_off_ptr<float>(blk_ptr, po.ln_z_b);
        pp.z_proj_w = pf_off_ptr(blk_ptr, po.z_proj_w);
        pp.w_vg = pf_off_ptr(blk_ptr, po.w_vg);
        pp.w_o = pf_off_ptr(blk_ptr, po.w_o);
        pp.b_o = pf_off_ptr<float>(blk_ptr, po.b_o);
        int32_t mrc = pf_msa_pwa_fused_v2_launch(
            pp, mi, z_src, m_mid, pm.eff_seq_mask, pm.eff_pair_mask,
            ws, ws_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
        if (mrc != AFM_PF_OK) return mrc;

        const PfTransOffsets& mt = blk.msa_trans;
        PfTransParams tp{};
        tp.num_tokens = static_cast<uint64_t>(cfg.N_msa) * cfg.L;
        tp.C = mt.C;
        tp.H = mt.H;
        tp.is_swiglu = mt.is_swiglu;
        tp.has_adaln = 0u;
        tp.norm_kind = cfg.norm_msa.kind;
        tp.has_scale = cfg.norm_msa.has_scale;
        tp.has_offset = cfg.norm_msa.has_offset;
        tp.eps = msa_eps;
        tp.ln_s = pf_off_ptr<float>(blk_ptr, mt.ln_s);
        tp.ln_b = pf_off_ptr<float>(blk_ptr, mt.ln_b);
        tp.w_ab = pf_off_ptr(blk_ptr, mt.w_ab);
        tp.w_out = pf_off_ptr(blk_ptr, mt.w_out);
        tp.b_1 = pf_off_ptr<float>(blk_ptr, mt.b_1);
        tp.b_2 = pf_off_ptr<float>(blk_ptr, mt.b_2);
        mrc = pf_trans_fwd_launch(
            tp, m_mid, nullptr, m_dst, nullptr,
            ws, ws_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
        if (mrc != AFM_PF_OK) return mrc;
        if (out_m_ptr) *out_m_ptr = m_dst;
      } else {
        if (args->m_out) {
          if (cudaMemcpyAsync(
                  args->m_out, mi, static_cast<size_t>(m_bytes),
                  cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
            return AFM_PF_ERR_CUDA;
          }
        }
        if (out_m_ptr) *out_m_ptr = mi;
      }
      return AFM_PF_OK;
    };

    int32_t rc = AFM_PF_OK;
    if (opm_after_pwa) {
      // Boltz-2 / BoltzGen ordering: PWA -> MSATrans -> OPM -> PairStack.
      const uint8_t* m_for_opm = mi;
      rc = run_m_update(zi, &m_for_opm);
      if (rc != AFM_PF_OK) return rc;
      rc = run_opm(m_for_opm);
      if (rc != AFM_PF_OK) return rc;
    } else {
      // AF3 / Protenix / OF3 ordering: OPM -> PWA -> MSATrans -> PairStack.
      rc = run_opm(mi);
      if (rc != AFM_PF_OK) return rc;
      rc = run_m_update(z_after_opm, nullptr);
      if (rc != AFM_PF_OK) return rc;
    }

    // 3) Pair stack (TriMulOut -> TriMulIn -> [TriAttnStart -> TriAttnEnd] -> PairTransition).
    rc = run_pair_stack_block(
        cfg, blk, b, slab, z_after_opm, z_out_blk,
        pm.eff_seq_mask, pm.eff_pair_mask,
        use_v1, v1_ops, v1_seq_mask,
        ws, ws_rem, args->cublas_ws, args->cublas_ws_bytes,
        nullptr, nullptr, false, s, false, nullptr, &dispatch_counts);
    if (rc != AFM_PF_OK) return rc;
  }
  {
    AfmPfRouteStats stats{};
    stats.route_kind = AFM_PF_ROUTE_MSA_MODULE;
    stats.v1_pair_blocks = use_v1 ? cfg.num_blocks : 0u;
    stats.generic_pair_blocks = use_v1 ? 0u : cfg.num_blocks;
    stats.fallback_reason = route.fallback_reason;
    stats.model_kind = cfg.model_kind;
    stats.L = cfg.L;
    stats.C_z = cfg.C_z;
    stats.num_blocks = cfg.num_blocks;
    stats.is_capturing = stream_is_capturing(s);
    stats.op_flags = cfg.op_flags;
    pf_record_route_stats(stats, &dispatch_counts, 0u, 0ULL);
  }
  return AFM_PF_OK;
#endif  // AFM_PF_HAS_CUDA
}

int32_t pf_diff_transformer_fwd(const AfmPfDiffFwdArgs* args, void* stream) noexcept {
  if (!args || (args->struct_bytes != sizeof(AfmPfDiffFwdArgs) &&
                args->struct_bytes != sizeof(AfmPfDiffFwdArgsV2))) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->_pad0 != 0u || args->_pad1 != 0u || args->flags != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (args->cfg.model_kind != AFM_PF_MODEL_DIFFUSION) return AFM_PF_ERR_INVALID_ARG;
  const bool scond_broadcast_b =
      (args->cfg.op_flags & AFM_PF_OP_DIFF_SCOND_BROADCAST_B) != 0ULL;
  const bool precomp_e4m3_bias =
      (args->cfg.op_flags & AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS) != 0ULL;
  const float* pair_bias_scales_in =
      (args->struct_bytes == sizeof(AfmPfDiffFwdArgsV2))
          ? reinterpret_cast<const AfmPfDiffFwdArgsV2*>(args)->pair_bias_scales_in
          : nullptr;
  if (!precomp_e4m3_bias && pair_bias_scales_in != nullptr) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  PfBlockLayout blk{};
  AfmPfSizes sz{};
  const int32_t st = pf_compute_layout(args->cfg, &blk, &sz);
  if (st != AFM_PF_OK) return st;
  const bool precomp_bias = (args->cfg.op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL;
  if (!args->a_in || !args->a_out || !args->s_cond) return AFM_PF_ERR_INVALID_ARG;
  if (precomp_bias && !args->pair_bias_in) return AFM_PF_ERR_INVALID_ARG;
  if (!precomp_bias && !args->z_in) return AFM_PF_ERR_INVALID_ARG;
  if (precomp_e4m3_bias) {
    if (args->z_in != nullptr ||
        args->struct_bytes != sizeof(AfmPfDiffFwdArgsV2) ||
        pair_bias_scales_in == nullptr) {
      return AFM_PF_ERR_INVALID_ARG;
    }
    if (blk.single_apb.has_go_bias != 0u) {
      return AFM_PF_ERR_UNSUPPORTED;
    }
  }
  const bool is_double_gate =
      (args->cfg.op_flags & AFM_PF_OP_BOLTZGEN_DOUBLE_GATE) != 0ULL;
  const uint32_t c_s_cond = afm_pf_get_c_s_cond(&args->cfg);
  if (scond_broadcast_b && args->cfg.B_samples > 1u) {
    const bool bcast_ok =
        (blk.single_apb.has_adaln != 0u) &&
        (blk.single_apb.has_go_bias == 0u) &&
        (blk.single_trans.has_adaln != 0u) &&
        (blk.single_trans.is_swiglu != 0u) &&
        ((args->cfg.op_flags & AFM_PF_OP_SINGLE_TRANS_FP32) == 0ULL) &&
        ((blk.single_trans.C & 7u) == 0u) &&
        ((blk.single_trans.H & 7u) == 0u) &&
        (precomp_bias || args->cfg.C_z > 0u);
    if (!bcast_ok) return AFM_PF_ERR_UNSUPPORTED;
  }
  (void)is_double_gate;
  if ((args->cfg.op_flags & AFM_PF_OP_MASK_SEPARABLE_PADDED) != 0ULL &&
      args->seq_mask_u8 == nullptr && args->pair_mask_2d_u8 == nullptr) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(args->slab, AFM_PF_ALIGN) ||
      !ptr_aligned(args->scratch, AFM_PF_ALIGN) ||
      !ptr_aligned(args->cublas_ws, AFM_PF_ALIGN)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->slab_bytes < sz.slab_bytes || args->scratch_bytes < sz.fwd_scratch_bytes ||
      args->cublas_ws_bytes < AFM_PF_CUBLAS_WS_BYTES) {
    return AFM_PF_ERR_OOM;
  }
  const uint64_t a_bytes =
      static_cast<uint64_t>(args->cfg.B_samples) * args->cfg.L * args->cfg.C_s * 2ULL;
  const uint64_t s_cond_bytes =
      scond_broadcast_b
          ? (static_cast<uint64_t>(args->cfg.L) * c_s_cond * 2ULL)
          : (static_cast<uint64_t>(args->cfg.B_samples) * args->cfg.L * c_s_cond * 2ULL);
  const bool per_blk_chk = (args->cfg.op_flags & AFM_PF_OP_SINGLE_PER_BLOCK_BIAS) != 0ULL;
  const uint64_t bias_blk_bytes_chk =
      static_cast<uint64_t>(args->cfg.H_s) * args->cfg.L * args->cfg.L *
      (precomp_e4m3_bias ? 1ULL : 2ULL);
  const uint64_t bias_bytes_chk =
      (precomp_bias && args->pair_bias_in)
          ? (bias_blk_bytes_chk * (per_blk_chk ? args->cfg.num_blocks : 1ULL))
          : 0ULL;
  const uint64_t scales_bytes_chk =
      (precomp_e4m3_bias && pair_bias_scales_in)
          ? (static_cast<uint64_t>(args->cfg.H_s) * 4ULL *
             (per_blk_chk ? args->cfg.num_blocks : 1ULL))
          : 0ULL;
  if (!check_disjoint_ranges(
          {{args->a_out, a_bytes}, {args->scratch, args->scratch_bytes},
           {args->cublas_ws, args->cublas_ws_bytes}},
          {{args->slab, args->slab_bytes}, {args->s_cond, s_cond_bytes},
           {args->pair_bias_in, bias_bytes_chk},
           {pair_bias_scales_in, scales_bytes_chk},
           {args->seq_mask_u8, args->cfg.L},
           {args->pair_mask_2d_u8, static_cast<uint64_t>(args->cfg.L) * args->cfg.L}})) {
    return AFM_PF_ERR_INVALID_ARG;
  }

#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const AfmPfConfig& cfg = args->cfg;
  auto s = static_cast<cudaStream_t>(stream);
  auto* slab = static_cast<const uint8_t*>(args->slab);
  auto* ws = static_cast<uint8_t*>(args->scratch);
  // Floor oversized scratch capacity to AFM_PF_ALIGN so all tail-carved buffers stay 256B-aligned.
  uint64_t ws_rem = args->scratch_bytes & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
  const int dev = current_dev();

  uint64_t a_a = 0;
  if (!align256_checked(a_bytes, &a_a)) return AFM_PF_ERR_OVERFLOW;
  uint8_t* a_buf[2] = {ws, ws + a_a};
  ws += 2ULL * a_a;
  ws_rem -= 2ULL * a_a;

  const PairMaskResolution pm =
      pf_resolve_pair_masks(cfg.op_flags, args->seq_mask_u8, args->pair_mask_2d_u8);
  const bool per_block_bias = (cfg.op_flags & AFM_PF_OP_SINGLE_PER_BLOCK_BIAS) != 0ULL;
  const uint64_t single_bias_bytes = static_cast<uint64_t>(cfg.H_s) * cfg.L * cfg.L * 2ULL;
  const uint64_t single_bias_e4m3_bytes = static_cast<uint64_t>(cfg.H_s) * cfg.L * cfg.L;
  const bool compute_e4m3_bias =
      !precomp_e4m3_bias &&
      diff_can_use_e4m3_precomp_bias(
          cfg, blk.single_apb.has_go_bias ? AFM_PF_OP_SINGLE_GO_BIAS : 0ULL) &&
      args->z_in != nullptr;
  const bool pass_e4m3_bias = precomp_e4m3_bias || compute_e4m3_bias;
  const uint64_t BL = static_cast<uint64_t>(cfg.B_samples) * cfg.L;
  const uint64_t cond_M = scond_broadcast_b ? static_cast<uint64_t>(cfg.L) : BL;
  const uint64_t cond_L =
      (scond_broadcast_b && cfg.B_samples > 1u) ? static_cast<uint64_t>(cfg.L) : 0ULL;
  uint64_t cond_sn_b = 0ULL;
  uint64_t cond_shat_b = 0ULL;
  uint64_t full_shat_b = 0ULL;
  if (!align256_checked(cond_M * static_cast<uint64_t>(cfg.C_s) * 2ULL, &cond_sn_b) ||
      !align256_checked(cond_M * static_cast<uint64_t>(c_s_cond) * 2ULL, &cond_shat_b) ||
      !align256_checked(BL * static_cast<uint64_t>(c_s_cond) * 2ULL, &full_shat_b)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  const PfTransOffsets& sto = blk.single_trans;
  const bool use_mxfp8_diff_ffw =
      (sto.has_mxfp8 != 0u) && ((sto.is_double_gate == 0u) || (BL >= 1024ULL)) &&
      ((cfg.op_flags & AFM_PF_OP_SINGLE_TRANS_FP32) == 0ULL);
  const bool use_fused_diff_v2 =
      !use_mxfp8_diff_ffw &&
      ((cfg.op_flags & AFM_PF_OP_SINGLE_TRANS_FP32) == 0ULL) &&
      sto.has_adaln != 0u && sto.is_swiglu != 0u &&
      ((sto.is_double_gate != 0u || sto.has_post_ln != 0u || c_s_cond != cfg.C_s || cond_L > 0ULL)
           ? ((sto.C & 7u) == 0u && (sto.H & 7u) == 0u)
           : (sto.C == 768u && (sto.H & 31u) == 0u));
  if (!use_mxfp8_diff_ffw && !use_fused_diff_v2 &&
      (c_s_cond != cfg.C_s || sto.is_double_gate != 0u || sto.has_post_ln != 0u)) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  const uint8_t norm_s_kind = cfg.norm_single.kind;
  (void)diff_auto_window_cond(cfg);  // Kept for config/ABI parity; W=1 runs direct zero-copy.
  {
    static std::atomic<int> s_diff_lt_tile_inited{0};
    if (s_diff_lt_tile_inited.load(std::memory_order_acquire) == 0) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
        int tile_val = 0;
        if (const char* env = ariax_formers::afm_getenv("AFM_DIFF_CUBLASLT_TILE")) {
          if (env[0] != '\0') tile_val = std::atoi(env);
        }
        pf_diff_set_cublaslt_tile(tile_val);
        s_diff_lt_tile_inited.store(1, std::memory_order_release);
      }
    }
  }

  for (uint32_t b = 0; b < cfg.num_blocks; ++b) {
    const uint64_t blk_base = blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
    const uint8_t* ai = (b == 0u) ? static_cast<const uint8_t*>(args->a_in) : a_buf[(b - 1u) & 1u];
    uint8_t* a_mid = a_buf[b & 1u];
    uint8_t* ao = (b + 1u == cfg.num_blocks) ? static_cast<uint8_t*>(args->a_out) : a_buf[b & 1u];

    const PfSingleApbOffsets& bo = blk.single_apb;
    PfSingleApbParams ap{};
    ap.B = cfg.B_samples;
    ap.L = cfg.L;
    ap.C_s = cfg.C_s;
    ap.C_z = cfg.C_z;
    ap.H_s = cfg.H_s;
    ap.D_s = cfg.D_s;
    ap.norm_s_kind = cfg.norm_single.kind;
    ap.norm_s_scale = cfg.norm_single.has_scale;
    ap.norm_s_offset = cfg.norm_single.has_offset;
    ap.norm_z_kind = cfg.norm_pair.kind;
    ap.norm_z_scale = cfg.norm_pair.has_scale;
    ap.norm_z_offset = cfg.norm_pair.has_offset;
    ap.has_adaln = bo.has_adaln;
    ap.has_q_bias = bo.has_q_bias;
    ap.has_go_bias = bo.has_go_bias;
    ap.use_precomputed_bias = precomp_bias ? 1u : 0u;
    ap.eps_s = resolve_eps(cfg.norm_single, cfg.ln_eps_f32);
    ap.eps_z = resolve_eps(cfg.norm_pair, cfg.ln_eps_f32);
    ap.mask_bias = -1e9f;
    const uint8_t* blk_ptr = slab + blk_base;
    ap.ln_s_s = pf_off_ptr<float>(blk_ptr, bo.ln_s_s);
    ap.ln_s_b = pf_off_ptr<float>(blk_ptr, bo.ln_s_b);
    ap.ln_z_s = pf_off_ptr<float>(blk_ptr, bo.ln_z_s);
    ap.ln_z_b = pf_off_ptr<float>(blk_ptr, bo.ln_z_b);
    ap.z_proj_w = pf_off_ptr(blk_ptr, bo.z_proj_w);
    ap.w_qkvg = pf_off_ptr(blk_ptr, bo.w_qkvg);
    ap.q_b = pf_off_ptr<float>(blk_ptr, bo.q_b);
    ap.g_b = pf_off_ptr<float>(blk_ptr, bo.g_b);
    ap.o_w = pf_off_ptr(blk_ptr, bo.o_w);
    ap.o_b = pf_off_ptr<float>(blk_ptr, bo.o_b);
    ap.adaln_s_ln_s = pf_off_ptr<float>(blk_ptr, bo.adaln_s_ln_s);
    ap.adaln_g_w = pf_off_ptr(blk_ptr, bo.adaln_g_w);
    ap.adaln_g_b = pf_off_ptr<float>(blk_ptr, bo.adaln_g_b);
    ap.adaln_b_w = pf_off_ptr(blk_ptr, bo.adaln_b_w);
    ap.og_w = pf_off_ptr(blk_ptr, bo.og_w);
    ap.og_b = pf_off_ptr<float>(blk_ptr, bo.og_b);

    // Shared [H_s, L, L] pair bias across all B_samples (BF16 precomputed, caller E4M3,
    // or 1-block on-the-fly E4M3 compressed).
    uint8_t* e4m3_bias_blk = nullptr;
    float* e4m3_scales_blk = nullptr;
    const void* bias_ptr =
        compute_e4m3_bias
            ? nullptr
            : ((precomp_bias && args->pair_bias_in)
                   ? (static_cast<const uint8_t*>(args->pair_bias_in) +
                      (per_block_bias
                           ? (static_cast<uint64_t>(b) *
                              (precomp_e4m3_bias ? single_bias_e4m3_bytes : single_bias_bytes))
                           : 0ULL))
                   : nullptr);
    const float* bias_scales_ptr =
        (precomp_e4m3_bias && pair_bias_scales_in)
            ? (pair_bias_scales_in +
               (per_block_bias ? (static_cast<uint64_t>(b) * cfg.H_s) : 0ULL))
            : nullptr;
    int32_t rc = AFM_PF_OK;
    // W5-DIFF fix: q_b is now supported natively by pf_diff_multisample_apb_attn_v2_launch!
    // Also route asymmetric C_s_cond, QK-Norm, and nonseparable pair_mask_2d through use_ms_apb.
    const bool compute_bf16_bias =
        !precomp_bias && !compute_e4m3_bias && args->z_in != nullptr && !bo.has_go_bias &&
        (c_s_cond != cfg.C_s || bo.has_qk_norm != 0u || pm.eff_pair_mask != nullptr ||
         cond_L > 0ULL);
    const bool b1_precomputed =
        (cfg.B_samples == 1u) && (cfg.D_s >= 24u) && precomp_bias &&
        (bo.has_adaln != 0u) && (sto.has_adaln != 0u) &&
        (bo.has_go_bias == 0u) && !compute_bf16_bias;
    const bool use_ms_apb =
        (cfg.B_samples > 1u || cfg.D_s == 48u || pass_e4m3_bias || compute_bf16_bias ||
         b1_precomputed || c_s_cond != cfg.C_s || bo.has_qk_norm != 0u || pm.eff_pair_mask != nullptr) &&
        (precomp_bias || compute_e4m3_bias || compute_bf16_bias) &&
        (bias_ptr != nullptr || compute_e4m3_bias || compute_bf16_bias) &&
        !bo.has_go_bias;
    if (!use_ms_apb && (c_s_cond != cfg.C_s || bo.has_qk_norm != 0u)) {
      return AFM_PF_ERR_UNSUPPORTED;
    }
    const bool use_2site_cond =
        use_ms_apb && !compute_bf16_bias && (cond_L > 0ULL || b1_precomputed) &&
        (bo.has_adaln != 0u) &&
        ((use_mxfp8_diff_ffw && sto.has_adaln != 0u) || use_fused_diff_v2) &&
        (sto.C == cfg.C_s) && (a_a >= cond_shat_b) &&
        (ws_rem >= 4ULL * cond_sn_b + 6ULL * a_a);
    uint8_t* g_1_ws = nullptr;
    uint8_t* b_1_ws = nullptr;
    uint8_t* og_0_ws = nullptr;
    uint8_t* og_1_ws = nullptr;
    if (use_ms_apb) {
      // Allocate optional 2-site broadcast conditioning [g_1; b_1; og_0; og_1] (4*cond_sn_b <= 2*sn_b
      // for B>=2) and 1-block E4M3/BF16 bias INSIDE attention workspace (reclaimed for FFW right after!).
      uint8_t* ws_a = ws;
      uint64_t ws_a_rem = ws_rem;
      uint8_t* bf16_bias_blk = nullptr;
      if (use_2site_cond) {
        g_1_ws = ws_a;
        b_1_ws = ws_a + cond_sn_b;
        og_0_ws = ws_a + 2ULL * cond_sn_b;
        og_1_ws = ws_a + 3ULL * cond_sn_b;
        ws_a += 4ULL * cond_sn_b;
        ws_a_rem -= 4ULL * cond_sn_b;
      }
      if (compute_e4m3_bias) {
        uint64_t e4m3_blk_b = 0, sc_blk_b = 0;
        if (!mul3(cfg.H_s, static_cast<uint64_t>(cfg.L) * cfg.L, 1ULL, &e4m3_blk_b) ||
            !align256_checked(e4m3_blk_b, &e4m3_blk_b) ||
            !CheckedOffset::checked_mul(cfg.H_s, 4ULL, &sc_blk_b) ||
            !align256_checked(sc_blk_b, &sc_blk_b) ||
            ws_a_rem < e4m3_blk_b + sc_blk_b) {
          return AFM_PF_ERR_OOM;
        }
        e4m3_bias_blk = ws_a;
        ws_a += e4m3_blk_b;
        ws_a_rem -= e4m3_blk_b;
        e4m3_scales_blk = reinterpret_cast<float*>(ws_a);
        ws_a += sc_blk_b;
        ws_a_rem -= sc_blk_b;
        bias_ptr = e4m3_bias_blk;
        bias_scales_ptr = e4m3_scales_blk;
      } else if (compute_bf16_bias) {
        uint64_t bf16_blk_b = 0;
        if (!align256_checked(single_bias_bytes, &bf16_blk_b) || ws_a_rem < bf16_blk_b) {
          return AFM_PF_ERR_OOM;
        }
        bf16_bias_blk = ws_a;
        ws_a += bf16_blk_b;
        ws_a_rem -= bf16_blk_b;
        bias_ptr = bf16_bias_blk;
        bias_scales_ptr = nullptr;
      }
      const uint64_t sn_b = a_a;
      const uint64_t qkvg_b = (BL * 4ULL * cfg.C_s * 2ULL + (AFM_PF_ALIGN - 1ULL)) &
                              ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
      const uint64_t o_b = sn_b;
      const uint64_t attn_shat_b = (bo.has_adaln && !use_2site_cond) ? full_shat_b : 0ULL;
      const uint64_t attn_og_b = (bo.has_adaln && !use_2site_cond) ? sn_b : 0ULL;
      const uint64_t need = sn_b + attn_shat_b + attn_og_b + qkvg_b + o_b;
      if (ws_a_rem < need) return AFM_PF_ERR_OOM;
      uint8_t* a_n = ws_a;
      uint8_t* s_hat = (bo.has_adaln && !use_2site_cond) ? (ws_a + sn_b) : nullptr;
      uint8_t* og_logits =
          use_2site_cond ? og_0_ws : (bo.has_adaln ? (ws_a + sn_b + attn_shat_b) : nullptr);
      uint8_t* qkvg_buf = ws_a + sn_b + attn_shat_b + attn_og_b;
      uint8_t* o_buf = qkvg_buf + qkvg_b;

      if (compute_bf16_bias) {
        const uint64_t L2 = static_cast<uint64_t>(cfg.L) * cfg.L;
        const uint64_t row_zn = static_cast<uint64_t>(cfg.C_z) * 2ULL;
        const uint64_t row_pr = static_cast<uint64_t>(cfg.H_s) * 2ULL;
        const uint64_t min_zn = (row_zn + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
        const uint64_t min_pr = (row_pr + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
        if (o_b >= min_zn + min_pr) {
          PfScopedCublas cublas_bias(dev, s, args->cublas_ws, args->cublas_ws_bytes);
          if (!cublas_bias) return AFM_PF_ERR_CAPTURE_UNSAFE;
          uint64_t T_c = std::min<uint64_t>(L2, o_b / (row_zn + row_pr));
          while (T_c > 1ULL &&
                 (((T_c * row_zn + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL)) +
                  ((T_c * row_pr + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL))) > o_b) {
            T_c = std::max<uint64_t>(1ULL, T_c >> 1);
          }
          const uint64_t zn_c_b =
              (T_c * row_zn + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
          uint8_t* z_n_c = o_buf;
          uint8_t* proj_c = o_buf + zn_c_b;
          for (uint64_t p0 = 0ULL; p0 < L2; p0 += T_c) {
            const uint64_t nr = std::min<uint64_t>(T_c, L2 - p0);
            const auto* zp = static_cast<const uint8_t*>(args->z_in) + p0 * static_cast<uint64_t>(cfg.C_z) * 2ULL;
            rc = pf_norm_rows_launch(
                zp, z_n_c, nullptr, nr, cfg.C_z,
                ap.norm_z_kind, ap.norm_z_scale, ap.norm_z_offset,
                ap.ln_z_s, ap.ln_z_b, ap.eps_z, s);
            if (rc != AFM_PF_OK) return rc;
            rc = pf_diff_gemm_nt_bf16_lt(
                cublas_bias.get(), dev, s, args->cublas_ws, args->cublas_ws_bytes,
                static_cast<int>(nr), static_cast<int>(cfg.H_s), static_cast<int>(cfg.C_z),
                z_n_c, static_cast<int>(cfg.C_z), ap.z_proj_w, static_cast<int>(cfg.C_z),
                proj_c, static_cast<int>(cfg.H_s));
            if (rc != AFM_PF_OK) return rc;
            rc = pf_diff_transpose_llh_to_hll_launch(proj_c, bf16_bias_blk, p0, nr, L2, cfg.H_s, s);
            if (rc != AFM_PF_OK) return rc;
          }
        } else {
          PfDiffBiasBlockWeights bw1{};
          bw1.ln_z_s = ap.ln_z_s;
          bw1.ln_z_b = ap.ln_z_b;
          bw1.z_proj_w = ap.z_proj_w;
          bw1.z_proj_b = nullptr;
          PfDiffPrecomputeBiasParams bp1{};
          bp1.num_blocks = 1u;
          bp1.L = cfg.L;
          bp1.C_z = cfg.C_z;
          bp1.H_s = cfg.H_s;
          bp1.norm_z_kind = ap.norm_z_kind;
          bp1.norm_z_scale = ap.norm_z_scale;
          bp1.norm_z_offset = ap.norm_z_offset;
          bp1.eps_z = ap.eps_z;
          rc = pf_diff_precompute_all_biases_launch(bp1, args->z_in, &bw1, bf16_bias_blk, s);
          if (rc != AFM_PF_OK) return rc;
        }
      }

      if (compute_e4m3_bias) {
        // Compute 1 block's E4M3 bias via Tensor-Core cuBLAS reusing dead qkvg_buf + o_buf
        // (zero extra bf_tmp bytes, zero slow scalar dot-product loop!).
        const uint64_t L2 = static_cast<uint64_t>(cfg.L) * cfg.L;
        const uint64_t row_zn = static_cast<uint64_t>(cfg.C_z) * 2ULL;
        const uint64_t row_pr = static_cast<uint64_t>(cfg.H_s) * 2ULL;
        const uint64_t min_zn = (row_zn + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
        const uint64_t min_pr = (row_pr + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
        if (qkvg_b >= single_bias_bytes && o_b >= min_zn + min_pr) {
          PfScopedCublas cublas_bias(dev, s, args->cublas_ws, args->cublas_ws_bytes);
          if (!cublas_bias) return AFM_PF_ERR_CAPTURE_UNSAFE;
          uint64_t T_c = std::min<uint64_t>(L2, o_b / (row_zn + row_pr));
          while (T_c > 1ULL &&
                 (((T_c * row_zn + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL)) +
                  ((T_c * row_pr + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL))) > o_b) {
            T_c = std::max<uint64_t>(1ULL, T_c >> 1);
          }
          const uint64_t zn_c_b =
              (T_c * row_zn + (AFM_PF_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
          uint8_t* z_n_c = o_buf;
          uint8_t* proj_c = o_buf + zn_c_b;
          const uint64_t z_row_elem = static_cast<uint64_t>(cfg.C_z);
          for (uint64_t p0 = 0ULL; p0 < L2; p0 += T_c) {
            const uint64_t nr = std::min<uint64_t>(T_c, L2 - p0);
            const auto* zp = static_cast<const uint8_t*>(args->z_in) + p0 * z_row_elem * 2ULL;
            rc = pf_norm_rows_launch(
                zp, z_n_c, nullptr, nr, cfg.C_z,
                ap.norm_z_kind, ap.norm_z_scale, ap.norm_z_offset,
                ap.ln_z_s, ap.ln_z_b, ap.eps_z, s);
            if (rc != AFM_PF_OK) return rc;
            rc = pf_rm_gemm_nt_bf16(
                cublas_bias.get(), static_cast<int>(nr), static_cast<int>(cfg.H_s), static_cast<int>(cfg.C_z),
                z_n_c, static_cast<int>(cfg.C_z), ap.z_proj_w, static_cast<int>(cfg.C_z),
                proj_c, static_cast<int>(cfg.H_s));
            if (rc != AFM_PF_OK) return rc;
            rc = pf_diff_transpose_llh_to_hll_launch(proj_c, qkvg_buf, p0, nr, L2, cfg.H_s, s);
            if (rc != AFM_PF_OK) return rc;
          }
          rc = pf_diff_bf16_bias_to_e4m3_launch(qkvg_buf, e4m3_bias_blk, e4m3_scales_blk, cfg.H_s, L2, s);
          if (rc != AFM_PF_OK) return rc;
        } else {
          // Zero-scratch 2-pass fallback when qkvg_buf < H_s*L*L*2 (e.g. B=1, huge L).
          PfDiffBiasBlockWeights bw1{};
          bw1.ln_z_s = ap.ln_z_s;
          bw1.ln_z_b = ap.ln_z_b;
          bw1.z_proj_w = ap.z_proj_w;
          bw1.z_proj_b = nullptr;
          PfDiffPrecomputeBiasParams bp1{};
          bp1.num_blocks = 1u;
          bp1.L = cfg.L;
          bp1.C_z = cfg.C_z;
          bp1.H_s = cfg.H_s;
          bp1.norm_z_kind = ap.norm_z_kind;
          bp1.norm_z_scale = ap.norm_z_scale;
          bp1.norm_z_offset = ap.norm_z_offset;
          bp1.eps_z = ap.eps_z;
          rc = pf_diff_precompute_all_biases_e4m3_launch(
              bp1, args->z_in, &bw1, e4m3_bias_blk, e4m3_scales_blk, nullptr, s);
          if (rc != AFM_PF_OK) return rc;
        }
      }

      if (bo.has_adaln) {
        // W6-DIFF-FUSION: Direct conditioning (batch=2 strided-batched g_w/b_w, zero D2D copy!)
        // + single-read uint4 AdaLN modulation (cuts 2 launches + 1 a_n HBM round-trip!).
        // NOTE: Do NOT hold PfScopedCublas across pf_diff_adaln_cond_direct* (non-recursive mutex).
        const uint64_t b0_off = (cond_L > 0ULL) ? cond_sn_b : sn_b;
        if (use_2site_cond) {
          const float eps_s_ffw = resolve_eps(cfg.norm_single, cfg.ln_eps_f32);
          rc = pf_diff_adaln_cond_direct_2site_asym_launch(
              cond_M, cfg.C_s, c_s_cond, ap.eps_s, eps_s_ffw, norm_s_kind, args->s_cond,
              ap.adaln_s_ln_s, ap.adaln_g_w, ap.adaln_b_w, ap.og_w,
              pf_off_ptr<float>(blk_ptr, sto.adaln_s_ln_s),
              pf_off_ptr(blk_ptr, sto.adaln_g_w),
              pf_off_ptr(blk_ptr, sto.adaln_b_w),
              pf_off_ptr(blk_ptr, sto.og_w),
              a_n, qkvg_buf, qkvg_buf + b0_off, og_0_ws,
              g_1_ws, b_1_ws, og_1_ws,
              args->cublas_ws, args->cublas_ws_bytes, dev, s);
        } else {
          rc = pf_diff_adaln_cond_direct_asym_launch(
              cond_M, cfg.C_s, c_s_cond, ap.eps_s, norm_s_kind, args->s_cond, ap.adaln_s_ln_s,
              ap.adaln_g_w, ap.adaln_b_w, ap.og_w,
              s_hat, qkvg_buf, qkvg_buf + b0_off, og_logits,
              args->cublas_ws, args->cublas_ws_bytes, dev, s);
        }
        if (rc != AFM_PF_OK) return rc;
        rc = pf_diff_adaln_norm_modulate_v3_launch(
            ai, qkvg_buf, ap.adaln_g_b, qkvg_buf + b0_off, cfg.C_s,
            a_n, BL, cfg.C_s, norm_s_kind, ap.eps_s, cond_L, s);
      } else {
        rc = pf_norm_rows_launch(
            ai, a_n, nullptr, BL, cfg.C_s,
            ap.norm_s_kind, ap.norm_s_scale, ap.norm_s_offset,
            ap.ln_s_s, ap.ln_s_b, ap.eps_s, s);
      }
      if (rc != AFM_PF_OK) return rc;

      // Architecture constraint: Diffusion QKVg MUST stay strictly BF16 (never MXFP8).
      // Uses cuBLASLt tile 20/24 heuristic selector on sm_120a!
      {
        PfScopedCublas cublas_qkvg(dev, s, args->cublas_ws, args->cublas_ws_bytes);
        if (!cublas_qkvg) return AFM_PF_ERR_CAPTURE_UNSAFE;
        rc = pf_diff_gemm_nt_bf16_lt(
            cublas_qkvg.get(), dev, s, args->cublas_ws, args->cublas_ws_bytes,
            static_cast<int>(BL), static_cast<int>(4u * cfg.C_s), static_cast<int>(cfg.C_s),
            a_n, static_cast<int>(cfg.C_s), ap.w_qkvg, static_cast<int>(cfg.C_s),
            qkvg_buf, static_cast<int>(4u * cfg.C_s));
      }
      if (rc != AFM_PF_OK) return rc;

      // Optional BoltzGen per-head Q/K LayerNorm(D_s) on packed QKVG (apply q_b strictly before norm).
      const float* attn_q_b = bo.has_q_bias ? ap.q_b : nullptr;
      if (bo.has_qk_norm != 0u) {
        if (attn_q_b != nullptr) {
          rc = pf_diff_add_q_bias_inplace_launch(qkvg_buf, attn_q_b, BL, cfg.H_s * cfg.D_s, s);
          if (rc != AFM_PF_OK) return rc;
          attn_q_b = nullptr;
        }
        PfBoltzGenQkNormParams qkp{};
        qkp.num_tokens = BL;
        qkp.H = cfg.H_s;
        qkp.D = cfg.D_s;
        qkp.eps = ap.eps_s;
        qkp.q_norm_s = pf_off_ptr<float>(blk_ptr, bo.q_norm_s);
        qkp.q_norm_b = pf_off_ptr<float>(blk_ptr, bo.q_norm_b);
        qkp.k_norm_s = pf_off_ptr<float>(blk_ptr, bo.k_norm_s);
        qkp.k_norm_b = pf_off_ptr<float>(blk_ptr, bo.k_norm_b);
        rc = pf_boltzgen_qk_norm_packed_qkvg_launch(qkp, qkvg_buf, s);
        if (rc != AFM_PF_OK) return rc;
      }

      PfDiffAttnV2Params dap2{};
      dap2.base.B = cfg.B_samples;
      dap2.base.L = cfg.L;
      dap2.base.H_s = cfg.H_s;
      dap2.base.D_s = cfg.D_s;
      dap2.base.has_gate = 1u;
      dap2.base.packed_qkvg = 1u;
      dap2.base.scale_override = 0.0f;
      dap2.base.mask_bias = ap.mask_bias;
      dap2.bias_is_e4m3 = pass_e4m3_bias ? 1u : 0u;
      dap2.force_8warp = 0u;
      dap2.sm_count = cached_sm_count(dev, s);
      rc = pf_diff_multisample_apb_attn_v2_launch(
          dap2, qkvg_buf, nullptr, nullptr, nullptr,
          attn_q_b,
          bias_ptr, bias_scales_ptr, pm.eff_seq_mask, pm.eff_pair_mask,
          o_buf, nullptr, s);
      if (rc != AFM_PF_OK) return rc;

      // Architecture constraint: Diffusion OutProj MUST stay strictly BF16 (never MXFP8).
      // Length-gated epilogue fusion: fuses OutProj + OG + residual on sm_120 L>=200.
      const uint8_t fuse_attn_res = pf_should_fuse_diff_epilogue_res(cfg.arch_id, cfg.L) ? 1u : 0u;
      if (cond_L > 0ULL) {
        rc = pf_diff_outproj_gated_res_v2_launch(
            BL, cfg.C_s, cfg.C_s, fuse_attn_res,
            o_buf, ap.o_w, ai, og_logits, ap.og_b, a_mid, a_n,
            args->cublas_ws, args->cublas_ws_bytes, dev, cond_L, s);
      } else {
        rc = pf_diff_outproj_gated_res_launch(
            BL, cfg.C_s, cfg.C_s, fuse_attn_res,
            o_buf, ap.o_w, ai, og_logits, ap.og_b, a_mid, a_n,
            args->cublas_ws, args->cublas_ws_bytes, dev, s);
      }
      if (rc != AFM_PF_OK) return rc;
    } else {
      rc = pf_single_apb_fwd_launch(
          ap, ai, args->s_cond, args->z_in, bias_ptr, a_mid,
          pm.eff_seq_mask, pm.eff_pair_mask,
          nullptr, nullptr, nullptr, nullptr, nullptr,
          ws, ws_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;
    }

    if ((use_mxfp8_diff_ffw && sto.has_adaln != 0u) || use_fused_diff_v2) {
      const uint64_t sn_b = a_a;
      const uint64_t gb_stride = static_cast<uint64_t>(sto.C);
      const void* g_w = pf_off_ptr(blk_ptr, sto.adaln_g_w);
      const float* g_b = pf_off_ptr<float>(blk_ptr, sto.adaln_g_b);
      const void* b_w = pf_off_ptr(blk_ptr, sto.adaln_b_w);
      const void* og_w = pf_off_ptr(blk_ptr, sto.og_w);
      const float* og_b = pf_off_ptr<float>(blk_ptr, sto.og_b);
      const float* s_ln_s = pf_off_ptr<float>(blk_ptr, sto.adaln_s_ln_s);
      const float eps_s = resolve_eps(cfg.norm_single, cfg.ln_eps_f32);

      uint8_t* s_hat = nullptr;
      uint8_t* g_logits = nullptr;
      uint8_t* b_proj = nullptr;
      uint8_t* og_logits = nullptr;
      uint8_t* ffw_ws = nullptr;
      uint64_t ffw_ws_bytes = 0ULL;
      if (use_2site_cond) {
        const uint64_t cond_base = 4ULL * cond_sn_b + sn_b;
        if (ws_rem < cond_base) return AFM_PF_ERR_OOM;
        g_logits = g_1_ws;
        b_proj = b_1_ws;
        og_logits = og_1_ws;
        s_hat = ws + 4ULL * cond_sn_b;
        ffw_ws = ws + cond_base;
        ffw_ws_bytes = ws_rem - cond_base;
      } else {
        const uint64_t ffw_shat_b = std::max(sn_b, cond_shat_b);
        const uint64_t cond_base = ffw_shat_b + sn_b * 3ULL;
        if (ws_rem < cond_base) return AFM_PF_ERR_OOM;
        s_hat = ws;
        g_logits = ws + ffw_shat_b;
        b_proj = (cond_L > 0ULL) ? (g_logits + cond_sn_b) : (g_logits + sn_b);
        og_logits = g_logits + 2ULL * sn_b;
        ffw_ws = ws + cond_base;
        ffw_ws_bytes = ws_rem - cond_base;
        // W6-DIFF-FUSION: Direct single-step (W=1) asymmetric conditioning straight from slab pointers
        // (batch=2 strided-batched g_w/b_w + RAW s_cond @ og_w^T; ZERO D2D cudaMemcpyAsync!).
        rc = pf_diff_adaln_cond_direct_asym_launch(
            cond_M, sto.C, c_s_cond, eps_s, norm_s_kind, args->s_cond, s_ln_s, g_w, b_w, og_w,
            s_hat, g_logits, b_proj, og_logits,
            args->cublas_ws, args->cublas_ws_bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }

      if (use_mxfp8_diff_ffw) {
        mxfp8::MxFp8DiffFfwSwiGluParams fp{};
        fp.num_tokens = static_cast<uint32_t>(BL);
        fp.H = sto.H;
        fp.norm_kind = norm_s_kind;
        fp.norm_has_scale = 0u;
        fp.norm_has_offset = 0u;
        fp.add_res = 1u;
        fp.has_adaln = 1u;
        fp.adaln_is_per_token = 1u;
        fp.adaln_pre_sigmoid = 0u;
        fp.og_is_per_token = 1u;
        fp.eps = eps_s;
        fp.a_in = a_mid;
        fp.g_c = g_logits;
        fp.g_c_bias = g_b;
        fp.b_c = b_proj;
        fp.w_a_q = pf_off_ptr<uint8_t>(blk_ptr, sto.w_a_q);
        fp.w_b_q = pf_off_ptr<uint8_t>(blk_ptr, sto.w_b_q);
        fp.w_v_q = sto.is_double_gate ? pf_off_ptr<uint8_t>(blk_ptr, sto.w_v_q) : nullptr;
        fp.w_out_q = pf_off_ptr<uint8_t>(blk_ptr, sto.w_out_q);
        fp.sw_a = pf_off_ptr<uint8_t>(blk_ptr, sto.sw_a);
        fp.sw_b = pf_off_ptr<uint8_t>(blk_ptr, sto.sw_b);
        fp.sw_v = sto.is_double_gate ? pf_off_ptr<uint8_t>(blk_ptr, sto.sw_v) : nullptr;
        fp.sw_out = pf_off_ptr<uint8_t>(blk_ptr, sto.sw_out);
        fp.is_double_gate = sto.is_double_gate;
        fp.og = og_logits;
        fp.og_b = og_b;
        fp.a_out = ao;
        fp.cond_L = cond_L;
        rc = mxfp8::launch_mxfp8_diff_ffw_swiglu_ws(
            mxfp8::kPrecisionMxFp8F32, static_cast<int32_t>(sto.C), fp, gb_stride,
            ffw_ws, ffw_ws_bytes, dev, s);
        if (rc == AFM_PF_OK && sto.has_post_ln != 0u) {
          rc = pf_norm_rows_launch(
              ao, ao, nullptr, BL, sto.C, AFM_PF_NORM_LN, 1u, 1u,
              pf_off_ptr<float>(blk_ptr, sto.post_ln_s),
              pf_off_ptr<float>(blk_ptr, sto.post_ln_b), eps_s, s);
        }
      } else if (sto.is_double_gate != 0u) {
        PfDiffAdalnSwigluParams sp{};
        sp.num_tokens = BL;
        sp.C = sto.C;
        sp.H = sto.H;
        sp.arch_id = cfg.arch_id;
        sp.seq_len = cfg.L;
        sp.fuse_res_mode = 2u;
        sp.has_og_gate = 1u;
        sp.norm_s_kind = norm_s_kind;
        sp.eps = eps_s;
        rc = pf_diff_adaln_double_gate_cublas_v2_launch(
            sp, a_mid, g_logits, g_b, b_proj, gb_stride,
            pf_off_ptr(blk_ptr, sto.w_ab), pf_off_ptr(blk_ptr, sto.w_out),
            og_logits, og_b,
            pf_off_ptr<float>(blk_ptr, sto.post_ln_s),
            pf_off_ptr<float>(blk_ptr, sto.post_ln_b),
            sto.has_post_ln,
            ao, s_hat, s_hat, ffw_ws, ffw_ws_bytes,
            args->cublas_ws, args->cublas_ws_bytes, dev, cond_L, s);
      } else {
        bool sm90a_diff_done = false;
#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 90)
        if (cfg.arch_id == 90u && pf_hopper_wide_enabled(s) && sto.is_double_gate == 0u && cond_L == 0ULL &&
            norm_s_kind == AFM_PF_NORM_LN &&
            afm_sm90a_diff_ffn_eligible(90, static_cast<uint32_t>(BL), sto.C, sto.H) &&
            ((sto.C & 127u) == 0u)) {
          const auto* hw_ops = tc2::trunk::tc2_get_sm90a_wide_diff_ops();
          const uint64_t tok_h_b = static_cast<uint64_t>(sto.H) * 2ULL;
          const uint64_t tok_c_b = static_cast<uint64_t>(sto.C) * 2ULL;
          if (hw_ops && hw_ops->diff_ffn && ffw_ws_bytes >= (tok_h_b + 256ULL)) {
            uint64_t chunk_t = std::min<uint64_t>(
                BL, std::min<uint64_t>(kPfTransChunkTokens, ffw_ws_bytes / (tok_h_b + 256ULL)));
            while (chunk_t > 1ULL) {
              uint64_t hb = 0ULL;
              if (align256_checked(chunk_t * tok_h_b, &hb) && hb <= ffw_ws_bytes) break;
              chunk_t >>= 1;
            }
            if (chunk_t > 0ULL) {
              const int32_t mod_rc = pf_diff_adaln_norm_modulate_launch(
                  a_mid, g_logits, g_b, b_proj, gb_stride, s_hat, BL, sto.C, eps_s, s);
              if (mod_rc == AFM_PF_OK) {
                const auto* w_ab_ptr = static_cast<const uint8_t*>(pf_off_ptr(blk_ptr, sto.w_ab));
                const void* w_a = w_ab_ptr;
                const void* w_b =
                    w_ab_ptr ? (w_ab_ptr + static_cast<uint64_t>(sto.H) * sto.C * 2ULL) : nullptr;
                const void* w_out = pf_off_ptr(blk_ptr, sto.w_out);
                bool fell_back = false;
                for (uint64_t t0 = 0ULL; t0 < BL; t0 += chunk_t) {
                  const uint64_t nt = std::min<uint64_t>(chunk_t, BL - t0);
                  AfmSm90aDiffFfnParams up_p{};
                  up_p.M = static_cast<uint32_t>(nt);
                  up_p.C_s = sto.C;
                  up_p.H = sto.H;
                  up_p.kind = AFM_SM90A_DIFF_FFN_UP_SWIGLU;
                  up_p.norm_kind = AFM_PF_NORM_IDENTITY;
                  up_p.has_scale = 0u;
                  up_p.has_offset = 0u;
                  up_p.eps = eps_s;
                  up_p.x_in = s_hat + t0 * tok_c_b;
                  up_p.w_a = w_a;
                  up_p.w_b = w_b;
                  up_p.out = ffw_ws;
                  int32_t hrc = hw_ops->diff_ffn(up_p, s);
                  if (hrc != AFM_PF_OK) {
                    if (t0 == 0ULL) {
                      fell_back = true;
                      break;
                    }
                    return hrc;
                  }
                  AfmSm90aDiffFfnParams dn_p{};
                  dn_p.M = static_cast<uint32_t>(nt);
                  dn_p.C_s = sto.C;
                  dn_p.H = sto.H;
                  dn_p.kind = AFM_SM90A_DIFF_FFN_DOWN_GATE_RES;
                  dn_p.eps = eps_s;
                  dn_p.x_in = ffw_ws;
                  dn_p.w_a = w_out;
                  if (og_b == nullptr) {
                    dn_p.residual = a_mid + t0 * tok_c_b;
                    dn_p.gate = og_logits ? (og_logits + t0 * tok_c_b) : nullptr;
                    dn_p.gate_apply_sigmoid = og_logits ? 1u : 0u;
                    dn_p.out = ao + t0 * tok_c_b;
                    hrc = hw_ops->diff_ffn(dn_p, s);
                    if (hrc != AFM_PF_OK) return hrc;
                  } else {
                    dn_p.out = s_hat + t0 * tok_c_b;
                    hrc = hw_ops->diff_ffn(dn_p, s);
                    if (hrc != AFM_PF_OK) return hrc;
                    hrc = pf_gated_residual_launch(
                        a_mid + t0 * tok_c_b, s_hat + t0 * tok_c_b, nullptr,
                        og_logits ? (og_logits + t0 * tok_c_b) : nullptr, og_b,
                        ao + t0 * tok_c_b, nt, sto.C, s);
                    if (hrc != AFM_PF_OK) return hrc;
                  }
                }
                if (!fell_back) {
                  rc = AFM_PF_OK;
                  sm90a_diff_done = true;
                  if (sto.has_post_ln != 0u) {
                    rc = pf_norm_rows_launch(
                        ao, ao, nullptr, BL, sto.C, AFM_PF_NORM_LN, 1u, 1u,
                        pf_off_ptr<float>(blk_ptr, sto.post_ln_s),
                        pf_off_ptr<float>(blk_ptr, sto.post_ln_b), eps_s, s);
                  }
                }
              }
            }
          }
        }
#endif
        if (!sm90a_diff_done) {
          PfDiffAdalnSwigluParams sp{};
          sp.num_tokens = BL;
          sp.C = sto.C;
          sp.H = sto.H;
          sp.arch_id = cfg.arch_id;
          sp.seq_len = cfg.L;
          // For BL >= 4096 exact BF16 FFW, skip diff_gemm_epilogue_tc_kernel<64,128> (~140 TF)
          // in favor of cuBLASLt w_out + vectorized in-place SwiGLU + pf_gated_residual_v2_launch!
          const bool use_fused_ffw_tc =
              pf_should_fuse_diff_epilogue_res(cfg.arch_id, cfg.L) && (BL < 4096ULL) &&
              (norm_s_kind == AFM_PF_NORM_LN);
          sp.fuse_res_mode = use_fused_ffw_tc ? 1u : 2u;
          sp.has_og_gate = 1u;
          sp.norm_s_kind = norm_s_kind;
          sp.eps = eps_s;
          // Single-chunk high-occupancy cuBLASLt w_ab + fused SwiGLU/W_out/OG/Res epilogue
          // (s_hat reused safely as both a_n_ws and fallback delta_ws!).
          if (cond_L > 0ULL) {
            rc = pf_diff_adaln_swiglu_cublas_v2_launch(
                sp, a_mid, g_logits, g_b, b_proj, gb_stride,
                pf_off_ptr(blk_ptr, sto.w_ab), pf_off_ptr(blk_ptr, sto.w_out),
                og_logits, og_b, ao, s_hat, s_hat, ffw_ws, ffw_ws_bytes,
                args->cublas_ws, args->cublas_ws_bytes, dev, cond_L, s);
          } else {
            rc = pf_diff_adaln_swiglu_cublas_launch(
                sp, a_mid, g_logits, g_b, b_proj, gb_stride,
                pf_off_ptr(blk_ptr, sto.w_ab), pf_off_ptr(blk_ptr, sto.w_out),
                og_logits, og_b, ao, s_hat, s_hat, ffw_ws, ffw_ws_bytes,
                args->cublas_ws, args->cublas_ws_bytes, dev, s);
          }
          if (rc == AFM_PF_OK && sto.has_post_ln != 0u) {
            rc = pf_norm_rows_launch(
                ao, ao, nullptr, BL, sto.C, AFM_PF_NORM_LN, 1u, 1u,
                pf_off_ptr<float>(blk_ptr, sto.post_ln_s),
                pf_off_ptr<float>(blk_ptr, sto.post_ln_b), eps_s, s);
          }
        }
      }
      if (rc != AFM_PF_OK) return rc;
    } else if (use_mxfp8_diff_ffw) {
      mxfp8::MxFp8DiffFfwSwiGluParams fp{};
      fp.num_tokens = static_cast<uint32_t>(BL);
      fp.H = sto.H;
      fp.norm_kind = cfg.norm_single.kind;
      fp.norm_has_scale = cfg.norm_single.has_scale;
      fp.norm_has_offset = cfg.norm_single.has_offset;
      fp.add_res = 1u;
      fp.has_adaln = 0u;
      fp.eps = resolve_eps(cfg.norm_single, cfg.ln_eps_f32);
      fp.a_in = a_mid;
      fp.ln_s = pf_off_ptr<float>(blk_ptr, sto.ln_s);
      fp.ln_b = pf_off_ptr<float>(blk_ptr, sto.ln_b);
      fp.w_a_q = pf_off_ptr<uint8_t>(blk_ptr, sto.w_a_q);
      fp.w_b_q = pf_off_ptr<uint8_t>(blk_ptr, sto.w_b_q);
      fp.w_out_q = pf_off_ptr<uint8_t>(blk_ptr, sto.w_out_q);
      fp.sw_a = pf_off_ptr<uint8_t>(blk_ptr, sto.sw_a);
      fp.sw_b = pf_off_ptr<uint8_t>(blk_ptr, sto.sw_b);
      fp.sw_out = pf_off_ptr<uint8_t>(blk_ptr, sto.sw_out);
      fp.a_out = ao;
      rc = mxfp8::launch_mxfp8_diff_ffw_swiglu_ws(
          mxfp8::kPrecisionMxFp8F32, static_cast<int32_t>(sto.C), fp, 0ULL,
          ws, ws_rem, dev, s);
      if (rc != AFM_PF_OK) return rc;
    } else {
      bool sm90a_plain_done = false;
#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0) && defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 90)
      if (cfg.arch_id == 90u && pf_hopper_wide_enabled(s) && sto.is_swiglu != 0u && sto.has_adaln == 0u &&
          ptr_aligned(ao, 16u) && ptr_aligned(a_mid, 16u) &&
          afm_sm90a_diff_ffn_eligible(90, static_cast<uint32_t>(BL), sto.C, sto.H) &&
          ((sto.C & 127u) == 0u)) {
        const auto* hw_ops = tc2::trunk::tc2_get_sm90a_wide_diff_ops();
        const uint64_t tok_h_b = static_cast<uint64_t>(sto.H) * 2ULL;
        const uint64_t tok_c_b = static_cast<uint64_t>(sto.C) * 2ULL;
        if (hw_ops && hw_ops->diff_ffn && ws_rem >= (tok_h_b + 256ULL)) {
          uint64_t chunk_t = std::min<uint64_t>(
              BL, std::min<uint64_t>(kPfTransChunkTokens, ws_rem / (tok_h_b + 256ULL)));
          while (chunk_t > 1ULL) {
            uint64_t hb = 0ULL;
            if (align256_checked(chunk_t * tok_h_b, &hb) && hb <= ws_rem) break;
            chunk_t >>= 1;
          }
          if (chunk_t > 0ULL) {
            const float eps_s = resolve_eps(cfg.norm_single, cfg.ln_eps_f32);
            const auto* w_ab_ptr = static_cast<const uint8_t*>(pf_off_ptr(blk_ptr, sto.w_ab));
            const void* w_a = w_ab_ptr;
            const void* w_b =
                w_ab_ptr ? (w_ab_ptr + static_cast<uint64_t>(sto.H) * sto.C * 2ULL) : nullptr;
            const void* w_out = pf_off_ptr(blk_ptr, sto.w_out);
            bool fell_back = false;
            for (uint64_t t0 = 0ULL; t0 < BL; t0 += chunk_t) {
              const uint64_t nt = std::min<uint64_t>(chunk_t, BL - t0);
              AfmSm90aDiffFfnParams up_p{};
              up_p.M = static_cast<uint32_t>(nt);
              up_p.C_s = sto.C;
              up_p.H = sto.H;
              up_p.kind = AFM_SM90A_DIFF_FFN_UP_SWIGLU;
              up_p.norm_kind = cfg.norm_single.kind;
              up_p.has_scale = cfg.norm_single.has_scale;
              up_p.has_offset = cfg.norm_single.has_offset;
              up_p.eps = eps_s;
              up_p.ln_s = pf_off_ptr<float>(blk_ptr, sto.ln_s);
              up_p.ln_b = pf_off_ptr<float>(blk_ptr, sto.ln_b);
              up_p.x_in = a_mid + t0 * tok_c_b;
              up_p.w_a = w_a;
              up_p.w_b = w_b;
              up_p.out = ws;
              int32_t hrc = hw_ops->diff_ffn(up_p, s);
              if (hrc != AFM_PF_OK) {
                if (t0 == 0ULL) {
                  fell_back = true;
                  break;
                }
                return hrc;
              }
              AfmSm90aDiffFfnParams dn_p{};
              dn_p.M = static_cast<uint32_t>(nt);
              dn_p.C_s = sto.C;
              dn_p.H = sto.H;
              dn_p.kind = AFM_SM90A_DIFF_FFN_DOWN_GATE_RES;
              dn_p.eps = eps_s;
              dn_p.x_in = ws;
              dn_p.w_a = w_out;
              dn_p.residual = a_mid + t0 * tok_c_b;
              dn_p.out = ao + t0 * tok_c_b;
              hrc = hw_ops->diff_ffn(dn_p, s);
              if (hrc != AFM_PF_OK) return hrc;
            }
            if (!fell_back) {
              sm90a_plain_done = true;
            }
          }
        }
      }
#endif
      if (!sm90a_plain_done) {
        PfTransParams tp{};
        tp.num_tokens = BL;
        tp.C = sto.C;
        tp.H = sto.H;
        tp.is_swiglu = sto.is_swiglu;
        tp.has_adaln = sto.has_adaln;
        tp.norm_kind = cfg.norm_single.kind;
        tp.has_scale = cfg.norm_single.has_scale;
        tp.has_offset = cfg.norm_single.has_offset;
        tp.eps = resolve_eps(cfg.norm_single, cfg.ln_eps_f32);
        tp.ln_s = pf_off_ptr<float>(blk_ptr, sto.ln_s);
        tp.ln_b = pf_off_ptr<float>(blk_ptr, sto.ln_b);
        tp.w_ab = pf_off_ptr(blk_ptr, sto.w_ab);
        tp.w_out = pf_off_ptr(blk_ptr, sto.w_out);
        tp.b_1 = pf_off_ptr<float>(blk_ptr, sto.b_1);
        tp.b_2 = pf_off_ptr<float>(blk_ptr, sto.b_2);
        tp.adaln_s_ln_s = pf_off_ptr<float>(blk_ptr, sto.adaln_s_ln_s);
        tp.adaln_g_w = pf_off_ptr(blk_ptr, sto.adaln_g_w);
        tp.adaln_g_b = pf_off_ptr<float>(blk_ptr, sto.adaln_g_b);
        tp.adaln_b_w = pf_off_ptr(blk_ptr, sto.adaln_b_w);
        tp.og_w = pf_off_ptr(blk_ptr, sto.og_w);
        tp.og_b = pf_off_ptr<float>(blk_ptr, sto.og_b);
        rc = pf_trans_fwd_launch(
            tp, a_mid, args->s_cond, ao, nullptr,
            ws, ws_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
    }
  }
  {
    AfmPfRouteStats stats{};
    stats.route_kind = AFM_PF_ROUTE_DIFFUSION;
    stats.v1_pair_blocks = 0u;
    stats.generic_pair_blocks = 0u;
    stats.fallback_reason = AFM_PF_FALLBACK_NONE;
    stats.model_kind = cfg.model_kind;
    stats.L = cfg.L;
    stats.C_z = cfg.C_z;
    stats.num_blocks = cfg.num_blocks;
    stats.is_capturing = stream_is_capturing(s);
    stats.op_flags = cfg.op_flags;
    pf_record_route_stats(stats);
  }
  return AFM_PF_OK;
#endif  // AFM_PF_HAS_CUDA
}

int32_t pf_pairformer_bwd(const AfmPfPairformerBwdArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfPairformerBwdArgs)) return AFM_PF_ERR_INVALID_ARG;
  if (args->_pad0 != 0u || args->_pad1 != 0u || args->flags != 0u) return AFM_PF_ERR_INVALID_ARG;
  if (args->cfg.B_samples != 1u || args->cfg.model_kind == AFM_PF_MODEL_DIFFUSION ||
      args->cfg.model_kind == AFM_PF_MODEL_MSA_PAIRFORMER) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  PfBlockLayout blk{};
  AfmPfSizes sz{};
  PfBlockTapeLayout tlay{};
  const int32_t st = pf_compute_layout(args->cfg, &blk, &sz, &tlay);
  if (st != AFM_PF_OK) return st;
  if ((args->cfg.op_flags & AFM_PF_OP_MASK_SEPARABLE_PADDED) != 0ULL &&
      args->seq_mask_u8 == nullptr && args->pair_mask_2d_u8 == nullptr) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!blk.bwd_supported) {
    const bool bad_flag =
        ((args->cfg.op_flags & (AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_FAST_FP8_F16 |
                                AFM_PF_OP_SINGLE_SEQ_FP32 | AFM_PF_OP_SINGLE_TRANS_FP32)) != 0ULL) ||
        (blk.has_tm && ((args->cfg.op_flags & AFM_PF_OP_COMP_HBM_STORAGE) != 0ULL));
    return bad_flag ? AFM_PF_ERR_INVALID_ARG : AFM_PF_ERR_UNSUPPORTED_ARCH;
  }
  if (!args->dz_out || !args->dz_in) return AFM_PF_ERR_INVALID_ARG;
  if (blk.has_single && (!args->ds_out || !args->ds_in)) return AFM_PF_ERR_INVALID_ARG;
  if (!ptr_aligned(args->slab, AFM_PF_ALIGN) ||
      !ptr_aligned(args->tape_in, AFM_PF_ALIGN) ||
      !ptr_aligned(args->scratch, AFM_PF_ALIGN) ||
      !ptr_aligned(args->cublas_ws, AFM_PF_ALIGN)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->slab_bytes < sz.slab_bytes || args->tape_bytes < sz.bwd_tape_bytes ||
      args->scratch_bytes < sz.bwd_scratch_bytes ||
      args->cublas_ws_bytes < AFM_PF_CUBLAS_WS_BYTES) {
    return AFM_PF_ERR_OOM;
  }
  const uint64_t z_bytes_chk = static_cast<uint64_t>(args->cfg.L) * args->cfg.L * args->cfg.C_z * 2ULL;
  const uint64_t s_bytes_chk =
      blk.has_single ? static_cast<uint64_t>(args->cfg.L) * args->cfg.C_s * 2ULL : 0ULL;
  if (!check_disjoint_ranges(
          {{args->dz_in, z_bytes_chk}, {args->ds_in, s_bytes_chk},
           {args->scratch, args->scratch_bytes}, {args->cublas_ws, args->cublas_ws_bytes}},
          {{args->dz_out, z_bytes_chk}, {args->ds_out, s_bytes_chk},
           {args->slab, args->slab_bytes}, {args->tape_in, args->tape_bytes},
           {args->seq_mask_u8, args->cfg.L},
           {args->pair_mask_2d_u8, static_cast<uint64_t>(args->cfg.L) * args->cfg.L}})) {
    return AFM_PF_ERR_INVALID_ARG;
  }

#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const AfmPfConfig& cfg = args->cfg;
  auto s = static_cast<cudaStream_t>(stream);
  auto* slab = static_cast<const uint8_t*>(args->slab);
  auto* tape = static_cast<const uint8_t*>(args->tape_in);
  auto* ws = static_cast<uint8_t*>(args->scratch);
  // Floor oversized scratch capacity to AFM_PF_ALIGN so all tail-carved buffers stay 256B-aligned.
  uint64_t ws_rem = args->scratch_bytes & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
  const int dev = current_dev();

  uint64_t z_a = 0, s_a = 0;
  if (!align256_checked(tlay.z_bytes, &z_a) || !align256_checked(tlay.s_bytes, &s_a)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  uint8_t* dz_buf[2] = {ws, ws + z_a};
  ws += 2ULL * z_a;
  ws_rem -= 2ULL * z_a;
  uint8_t* ds_buf[2] = {nullptr, nullptr};
  if (blk.has_single) {
    ds_buf[0] = ws;
    ds_buf[1] = ws + s_a;
    ws += 2ULL * s_a;
    ws_rem -= 2ULL * s_a;
  }

  uint8_t* dz_tmp[2] = {ws, ws + z_a};
  ws += 2ULL * z_a;
  ws_rem -= 2ULL * z_a;
  uint8_t* z1 = nullptr;
  uint8_t* z2 = nullptr;
  if (blk.has_tm) {
    z1 = ws;
    z2 = ws + z_a;
    ws += 2ULL * z_a;
    ws_rem -= 2ULL * z_a;
  }
  uint8_t* z3 = nullptr;
  uint8_t* z4 = nullptr;
  if (blk.has_ta) {
    z3 = ws;
    z4 = ws + z_a;
    ws += 2ULL * z_a;
    ws_rem -= 2ULL * z_a;
  }
  uint8_t* z5 = nullptr;
  uint8_t* s1 = nullptr;
  uint8_t* ds_tmp = nullptr;
  if (blk.has_single) {
    z5 = ws;
    ws += z_a;
    ws_rem -= z_a;
    s1 = ws;
    ds_tmp = ws + s_a;
    ws += 2ULL * s_a;
    ws_rem -= 2ULL * s_a;
  }

  const PairMaskResolution pm =
      pf_resolve_pair_masks(cfg.op_flags, args->seq_mask_u8, args->pair_mask_2d_u8);
  const PfPairRouteDecision route = pf_decide_pair_route(cfg, blk, pm);
  const bool use_v1 = route.use_v1;
  const Tc2ArchOps* v1_ops = nullptr;
  if (use_v1) {
    if (tc2_trunk_get_arch_ops(cfg.arch_id, &v1_ops) != TC2_OK || !v1_ops ||
        !v1_ops->trimul_fwd || !v1_ops->triattn_fwd) {
      return AFM_PF_ERR_UNSUPPORTED_ARCH;
    }
  }
  uint64_t v1_ones_b = 0ULL;
  if (use_v1 && !pm.eff_seq_mask) {
    if (!align256_checked(cfg.L, &v1_ones_b)) return AFM_PF_ERR_OVERFLOW;
  }
  // Reserve an all-ones [L] mask inside ws ONLY for the duration of V1 recompute
  // (or permanently at the tail if ws_rem has headroom above bwd_sub) so exact
  // sz.bwd_scratch_bytes never OOMs during backward sublayers.
  const uint8_t* v1_seq_mask_static = pm.eff_seq_mask;
  uint64_t v1_ws_tail = ws_rem;
  if (use_v1 && !v1_seq_mask_static) {
    uint64_t min_bwd_sub = 0ULL;
    if (blk.has_tm) min_bwd_sub = std::max(min_bwd_sub, pf_trimul_bwd_scratch_bytes(cfg.L, cfg.C_z, cfg.C_z_mid));
    if (blk.has_ta) min_bwd_sub = std::max(min_bwd_sub, pf_triattn_bwd_scratch_bytes(cfg.L, cfg.C_z, cfg.H_tri, cfg.D_tri));
    if (blk.has_pair_trans) {
      min_bwd_sub = std::max(
          min_bwd_sub,
          pf_trans_swiglu_bwd_scratch_bytes(
              static_cast<uint64_t>(cfg.L) * cfg.L, cfg.C_z, blk.pair_trans.H,
              blk.pair_trans.is_swiglu ? 1u : 0u, 0u));
    }
    if (blk.has_single) {
      min_bwd_sub = std::max(
          min_bwd_sub,
          pf_trans_swiglu_bwd_scratch_bytes(
              cfg.L, cfg.C_s, blk.single_trans.H,
              blk.single_trans.is_swiglu ? 1u : 0u, blk.single_apb.has_adaln ? 1u : 0u));
      min_bwd_sub = std::max(
          min_bwd_sub,
          pf_single_apb_bwd_scratch_bytes(
              1u, cfg.L, cfg.C_s, cfg.C_z, cfg.H_s, cfg.D_s,
              blk.single_apb.has_adaln ? 1u : 0u, blk.single_apb.has_z_proj ? 0u : 1u));
    }
    const uint64_t ta_olse_reserve = pf_ta_replay_olse_scratch_bytes(cfg);
    if (ws_rem >= min_bwd_sub + ta_olse_reserve + v1_ones_b) {
      uint8_t* ones_ptr = ws + (ws_rem - v1_ones_b);
      if (cudaMemsetAsync(ones_ptr, 1, static_cast<size_t>(cfg.L), s) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
      v1_seq_mask_static = ones_ptr;
      v1_ws_tail = ws_rem - v1_ones_b;
    }
  }
  const float pair_eps = resolve_eps(cfg.norm_pair, cfg.ln_eps_f32);
  const float single_eps = resolve_eps(cfg.norm_single, cfg.ln_eps_f32);
  const float mask_bias = (cfg.model_kind == AFM_PF_MODEL_BOLTZ2) ? -1e6f : -1e9f;

  auto recompute_v1_tm = [&](uint64_t blk_base, bool outgoing, const uint8_t* zi, uint8_t* zo,
                             const uint8_t* seq_m, uint8_t* rc_ws, uint64_t rc_rem) -> int32_t {
    const Tc2BlockWeightOffsets raw_off = tc2::trunk::wl_compute_raw_block_offsets(cfg.arch_id);
    Tc2ExecContext ctx{};
    ctx.stream = s;
    ctx.scratch_ptr = rc_ws;
    ctx.scratch_bytes = rc_rem;
    ctx.cublas_ws_ptr = args->cublas_ws;
    ctx.cublas_ws_bytes = args->cublas_ws_bytes;
    ctx.weight_slab_base = slab + blk_base + blk.v1_pair_off;
    ctx.device_ordinal = static_cast<uint32_t>(dev);
    ctx.arch_id = cfg.arch_id;

    Tc2Dims dims{};
    dims.L = cfg.L;
    dims.N_msa = 1u;
    dims.C_z = 128u;
    dims.N_blocks = 1u;

    Tc2MaskViews masks{};
    masks.seq_mask_u8 = seq_m;
    masks.L = cfg.L;
    masks.N_msa = 1u;

    const Tc2SublayerWeightDesc& wd = outgoing ? raw_off.trimul_out : raw_off.trimul_in;
    Tc2TriMulFwdArgs tma{};
    tma.ctx = &ctx;
    tma.dims = &dims;
    tma.masks = &masks;
    tma.weights = &wd;
    tma.z_in = {zi, static_cast<uint64_t>(cfg.L) * cfg.L, 128u, 128u, TC2_DTYPE_BF16, 0u};
    tma.z_out = {zo, static_cast<uint64_t>(cfg.L) * cfg.L, 128u, 128u, TC2_DTYPE_BF16, 0u};
    tma.eps_in = pair_eps;
    tma.eps_out = pair_eps;
    tma.outgoing = outgoing ? 1u : 0u;
    tma.add_residual = 1u;
    tma.save_for_bwd = 0u;
    return (v1_ops->trimul_fwd(&tma) == TC2_OK) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  };
  auto recompute_v1_ta = [&](uint64_t blk_base, bool ending, const uint8_t* zi, uint8_t* zo,
                             const uint8_t* seq_m, uint8_t* rc_ws, uint64_t rc_rem) -> int32_t {
    const Tc2BlockWeightOffsets raw_off = tc2::trunk::wl_compute_raw_block_offsets(cfg.arch_id);
    Tc2ExecContext ctx{};
    ctx.stream = s;
    ctx.scratch_ptr = rc_ws;
    ctx.scratch_bytes = rc_rem;
    ctx.cublas_ws_ptr = args->cublas_ws;
    ctx.cublas_ws_bytes = args->cublas_ws_bytes;
    ctx.weight_slab_base = slab + blk_base + blk.v1_pair_off;
    ctx.device_ordinal = static_cast<uint32_t>(dev);
    ctx.arch_id = cfg.arch_id;

    Tc2Dims dims{};
    dims.L = cfg.L;
    dims.N_msa = 1u;
    dims.C_z = 128u;
    dims.N_blocks = 1u;

    Tc2MaskViews masks{};
    masks.seq_mask_u8 = seq_m;
    masks.L = cfg.L;
    masks.N_msa = 1u;

    const Tc2SublayerWeightDesc& wd = ending ? raw_off.triattn_end : raw_off.triattn_start;
    Tc2TriAttnFwdArgs taa{};
    taa.ctx = &ctx;
    taa.dims = &dims;
    taa.masks = &masks;
    taa.weights = &wd;
    taa.z_in = {zi, static_cast<uint64_t>(cfg.L) * cfg.L, 128u, 128u, TC2_DTYPE_BF16, 0u};
    taa.z_out = {zo, static_cast<uint64_t>(cfg.L) * cfg.L, 128u, 128u, TC2_DTYPE_BF16, 0u};
    taa.eps = pair_eps;
    taa.ending = ending ? 1u : 0u;
    taa.add_residual = 1u;
    taa.save_for_bwd = 0u;
    if (ending && (cfg.op_flags & AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE) != 0ULL) {
      taa.reserved |= static_cast<uint8_t>(0x01u | 0x10u);
    }
    return (v1_ops->triattn_fwd(&taa) == TC2_OK) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  };
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID != 90 && TC2_ARCH_ID != 100)
  [[maybe_unused]] auto recompute_v1_ta_olse =
      [&](uint64_t blk_base, bool ending, const uint8_t* zi, uint8_t* zo,
          uint8_t* o_tmp, uint8_t* lse_tmp, uint64_t o_bytes, uint64_t lse_bytes,
          const uint8_t* seq_m, uint8_t* rc_ws, uint64_t rc_rem) -> int32_t {
    const auto fn = ta_v6_fwd_olse_ptr();
    if (fn == nullptr) return AFM_PF_ERR_UNSUPPORTED_ARCH;
    uint64_t st_bytes = 0ULL;
    const uint64_t L2 = static_cast<uint64_t>(cfg.L) * cfg.L;
    if (!align256_checked(L2 * 8ULL, &st_bytes) || rc_rem <= st_bytes) {
      return AFM_PF_ERR_OOM;
    }
    // Carve ephemeral ta_st_in from the top of rc_ws (strictly below o_tmp/lse_tmp),
    // so scratch_ptr..+scratch_bytes and tape_base..+tape_bytes are 100% disjoint and 256B-aligned!
    const uint64_t inner_rem =
        (rc_rem - st_bytes) & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
    uint8_t* st_tmp = rc_ws + inner_rem;
    const uint64_t o_off = static_cast<uint64_t>(o_tmp - st_tmp);
    const uint64_t lse_off = static_cast<uint64_t>(lse_tmp - st_tmp);
    const uint64_t tape_span =
        std::max(o_off + o_bytes, lse_off + lse_bytes);
    const Tc2BlockWeightOffsets raw_off = tc2::trunk::wl_compute_raw_block_offsets(cfg.arch_id);
    Tc2ExecContext ctx{};
    ctx.stream = s;
    ctx.scratch_ptr = rc_ws;
    ctx.scratch_bytes = inner_rem;
    ctx.cublas_ws_ptr = args->cublas_ws;
    ctx.cublas_ws_bytes = args->cublas_ws_bytes;
    ctx.weight_slab_base = slab + blk_base + blk.v1_pair_off;
    ctx.tape_base = st_tmp;
    ctx.tape_bytes = tape_span;
    ctx.device_ordinal = static_cast<uint32_t>(dev);
    ctx.arch_id = cfg.arch_id;

    Tc2Dims dims{};
    dims.L = cfg.L;
    dims.N_msa = 1u;
    dims.C_z = 128u;
    dims.N_blocks = 1u;

    Tc2MaskViews masks{};
    masks.seq_mask_u8 = seq_m;
    masks.L = cfg.L;
    masks.N_msa = 1u;

    const int ti = ending ? 1 : 0;
    Tc2BlockTapeDesc bt{};
    bt.ta_st_in[ti] = {0ULL, st_bytes};
    bt.ta_o[ti] = {o_off, o_bytes};
    bt.ta_lse[ti] = {lse_off, lse_bytes};

    const Tc2SublayerWeightDesc& wd = ending ? raw_off.triattn_end : raw_off.triattn_start;
    Tc2TriAttnFwdArgs taa{};
    taa.ctx = &ctx;
    taa.dims = &dims;
    taa.masks = &masks;
    taa.weights = &wd;
    taa.tape = &bt;
    taa.z_in = {zi, L2, 128u, 128u, TC2_DTYPE_BF16, 0u};
    taa.z_out = {zo, L2, 128u, 128u, TC2_DTYPE_BF16, 0u};
    taa.eps = pair_eps;
    taa.ending = ending ? 1u : 0u;
    taa.add_residual = 1u;
    taa.save_for_bwd = 1u;
    if (ending && (cfg.op_flags & AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE) != 0ULL) {
      taa.reserved |= static_cast<uint8_t>(0x01u | 0x10u);
    }
    return (fn(&taa) == TC2_OK) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  };
#endif

  auto fill_tm = [&](uint64_t blk_base, bool outgoing, const PfTriMulOffsets& tm) {
    PfTriMulParams p{};
    p.L = cfg.L;
    p.C_z = cfg.C_z;
    p.C_mid = cfg.C_z_mid;
    p.outgoing = outgoing ? 1u : 0u;
    p.norm_kind = norm_kind_pair(cfg);
    p.has_scale = cfg.norm_pair.has_scale;
    p.has_offset = cfg.norm_pair.has_offset;
    p.has_bias = (cfg.op_flags & AFM_PF_OP_TRIMUL_HAS_BIAS) ? 1u : 0u;
    p.comp_hbm_storage = 0u;
    p.eps = pair_eps;
    const uint8_t* blk_ptr = slab + blk_base;
    p.ln_in_s = pf_off_ptr<float>(blk_ptr, tm.ln_in_s);
    p.ln_in_b = pf_off_ptr<float>(blk_ptr, tm.ln_in_b);
    p.ln_out_s = pf_off_ptr<float>(blk_ptr, tm.ln_out_s);
    p.ln_out_b = pf_off_ptr<float>(blk_ptr, tm.ln_out_b);
    p.w_lp = pf_off_ptr(blk_ptr, tm.w_lp);
    p.w_lg = pf_off_ptr(blk_ptr, tm.w_lg);
    p.w_rp = pf_off_ptr(blk_ptr, tm.w_rp);
    p.w_rg = pf_off_ptr(blk_ptr, tm.w_rg);
    p.b_lp = p.has_bias ? pf_off_ptr<float>(blk_ptr, tm.b_lp) : nullptr;
    p.b_lg = p.has_bias ? pf_off_ptr<float>(blk_ptr, tm.b_lg) : nullptr;
    p.b_rp = p.has_bias ? pf_off_ptr<float>(blk_ptr, tm.b_rp) : nullptr;
    p.b_rg = p.has_bias ? pf_off_ptr<float>(blk_ptr, tm.b_rg) : nullptr;
    p.w_op = pf_off_ptr(blk_ptr, tm.w_op);
    p.w_og = pf_off_ptr(blk_ptr, tm.w_og);
    p.b_op = p.has_bias ? pf_off_ptr<float>(blk_ptr, tm.b_op) : nullptr;
    p.b_og = p.has_bias ? pf_off_ptr<float>(blk_ptr, tm.b_og) : nullptr;
    return p;
  };
  auto fill_ta = [&](uint64_t blk_base, bool ending, const PfTriAttnOffsets& ta) {
    PfTriAttnParams p{};
    p.L = cfg.L;
    p.C_z = cfg.C_z;
    p.H_tri = cfg.H_tri;
    p.D_tri = cfg.D_tri;
    p.ending = ending ? 1u : 0u;
    p.end_bias_no_transpose =
        (ending && (cfg.op_flags & AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE) != 0ULL) ? 1u : 0u;
    p.norm_kind = norm_kind_pair(cfg);
    p.has_scale = cfg.norm_pair.has_scale;
    p.has_offset = cfg.norm_pair.has_offset;
    p.has_bias = (cfg.op_flags & AFM_PF_OP_TRIATTN_HAS_BIAS) ? 1u : 0u;
    p.eps = pair_eps;
    p.mask_bias = mask_bias;
    const uint8_t* blk_ptr = slab + blk_base;
    p.ln_s = pf_off_ptr<float>(blk_ptr, ta.ln_s);
    p.ln_b = pf_off_ptr<float>(blk_ptr, ta.ln_b);
    p.w_q = pf_off_ptr(blk_ptr, ta.w_q);
    p.w_k = pf_off_ptr(blk_ptr, ta.w_k);
    p.w_v = pf_off_ptr(blk_ptr, ta.w_v);
    p.w_g = pf_off_ptr(blk_ptr, ta.w_g);
    p.w_b = pf_off_ptr(blk_ptr, ta.w_b);
    p.w_o = pf_off_ptr(blk_ptr, ta.w_o);
    p.b_g = p.has_bias ? pf_off_ptr<float>(blk_ptr, ta.b_g) : nullptr;
    p.b_o = p.has_bias ? pf_off_ptr<float>(blk_ptr, ta.b_o) : nullptr;
    return p;
  };
  auto fill_trans = [&](uint64_t blk_base, uint64_t ntok, const PfTransOffsets& tr,
                        const AfmPfNormDesc& nd, float eps) {
    PfTransParams tp{};
    tp.num_tokens = ntok;
    tp.C = tr.C;
    tp.H = tr.H;
    tp.is_swiglu = tr.is_swiglu;
    tp.has_adaln = tr.has_adaln;
    tp.norm_kind = nd.kind;
    tp.has_scale = nd.has_scale;
    tp.has_offset = nd.has_offset;
    tp.eps = eps;
    const uint8_t* blk_ptr = slab + blk_base;
    tp.ln_s = pf_off_ptr<float>(blk_ptr, tr.ln_s);
    tp.ln_b = pf_off_ptr<float>(blk_ptr, tr.ln_b);
    tp.w_ab = pf_off_ptr(blk_ptr, tr.w_ab);
    tp.w_out = pf_off_ptr(blk_ptr, tr.w_out);
    tp.b_1 = pf_off_ptr<float>(blk_ptr, tr.b_1);
    tp.b_2 = pf_off_ptr<float>(blk_ptr, tr.b_2);
    return tp;
  };

  PfBwdTapePlan bwd_plan{};
  {
    const int32_t bp_rc = pf_bwd_plan_tape_from_cfg(
        cfg, afm_pf_get_vram_budget_bytes(&cfg), blk.has_single != 0u, false, &bwd_plan);
    if (bp_rc != AFM_PF_OK) return bp_rc;
  }

  const bool replay_olse_on = pf_bwd_replay_olse_enabled();
  const uint64_t ta_olse_plan_b = pf_ta_replay_olse_scratch_bytes(cfg);
  for (int32_t bi = static_cast<int32_t>(cfg.num_blocks) - 1; bi >= 0; --bi) {
    const uint32_t b = static_cast<uint32_t>(bi);
    const uint64_t blk_base = blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
    const PfBwdBlockTapeOffsets& bwd_blk = bwd_plan.blocks[b];
    const uint8_t* tb = tape + bwd_blk.base_off;
    const uint8_t* z0 = tb + bwd_blk.z_in;
    const uint8_t* dz_cur = (bi == static_cast<int32_t>(cfg.num_blocks) - 1)
                                ? static_cast<const uint8_t*>(args->dz_out)
                                : dz_buf[(b + 1u) & 1u];
    uint8_t* dz_next = (bi == 0) ? static_cast<uint8_t*>(args->dz_in) : dz_buf[b & 1u];

    // 1) Reuse Tier-2/1A cached boundaries when present, else recompute from T0 boundary z_in[b].
    const uint8_t* v1_seq_m = v1_seq_mask_static;
    uint8_t* v1_rc_ws = ws;
    uint64_t v1_rc_rem = v1_ws_tail;
    if (use_v1 && !v1_seq_m && (blk.has_tm || blk.has_ta)) {
      if (v1_ws_tail < v1_ones_b) return AFM_PF_ERR_OOM;
      if (cudaMemsetAsync(ws, 1, static_cast<size_t>(cfg.L), s) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
      v1_seq_m = ws;
      v1_rc_ws = ws + v1_ones_b;
      v1_rc_rem = v1_ws_tail - v1_ones_b;
    }

    const uint8_t* z1_use = z1;
    const uint8_t* z2_use = z2;
    const uint8_t* z_after_tm = z0;
    // Transient single-block TriMul T_cll replay reuse (zero extra persistent tape!):
    // carve [C_mid, L, L] BF16 slots from the idle tail of ws strictly below v1_ws_tail
    // (never aliasing persistent v1_seq_mask_static) ONLY when v1_ws_tail exceeds the
    // maximum scratch needed by every sublayer executed while T_cll stays live.
    uint8_t* t0_cll_tmp = nullptr;
    uint8_t* t1_cll_tmp = nullptr;
    uint64_t ws_live_rem = v1_ws_tail;
    // Transient single-block V1 TriAttn O+LSE replay reuse (76.5 MiB at L=384,
    // carved strictly below v1_ws_tail so it never aliases v1_seq_mask_static or live sublayer ws).
    [[maybe_unused]] uint8_t* ta_o_tmp[2] = {nullptr, nullptr};
    [[maybe_unused]] uint8_t* ta_lse_tmp[2] = {nullptr, nullptr};
    [[maybe_unused]] uint64_t ta_o_b = 0ULL;
    [[maybe_unused]] uint64_t ta_lse_b = 0ULL;
    if (replay_olse_on && use_v1 && blk.has_ta && ta_olse_plan_b > 0ULL) {
      uint64_t live_ws_need = sz.fwd_scratch_bytes;
      if (blk.has_tm) {
        live_ws_need = std::max(live_ws_need, pf_trimul_bwd_scratch_bytes(cfg.L, cfg.C_z, cfg.C_z_mid));
      }
      live_ws_need = std::max(
          live_ws_need, pf_triattn_bwd_scratch_bytes(cfg.L, cfg.C_z, cfg.H_tri, cfg.D_tri));
      if (blk.has_pair_trans) {
        live_ws_need = std::max(
            live_ws_need,
            pf_trans_swiglu_bwd_scratch_bytes(
                static_cast<uint64_t>(cfg.L) * cfg.L, cfg.C_z, blk.pair_trans.H,
                blk.pair_trans.is_swiglu ? 1u : 0u, 0u));
      }
      if (blk.has_single) {
        live_ws_need = std::max(
            live_ws_need,
            pf_trans_swiglu_bwd_scratch_bytes(
                cfg.L, cfg.C_s, blk.single_trans.H,
                blk.single_trans.is_swiglu ? 1u : 0u, blk.single_apb.has_adaln ? 1u : 0u));
        live_ws_need = std::max(
            live_ws_need,
            pf_single_apb_bwd_scratch_bytes(
                1u, cfg.L, cfg.C_s, cfg.C_z, cfg.H_s, cfg.D_s,
                blk.single_apb.has_adaln ? 1u : 0u, blk.single_apb.has_z_proj ? 0u : 1u));
      }
      const uint64_t need_ones = (!v1_seq_mask_static) ? v1_ones_b : 0ULL;
      const uint64_t L2 = static_cast<uint64_t>(cfg.L) * cfg.L;
      uint64_t rc_st_b = 0ULL, rc_need = 0ULL, rc_tot = 0ULL, live_tot = 0ULL;
      if (align256_checked(L2 * 8ULL, &rc_st_b) &&
          CheckedOffset::checked_add(sz.fwd_scratch_bytes, rc_st_b, &rc_need) &&
          CheckedOffset::checked_add(rc_need, need_ones, &rc_tot) &&
          CheckedOffset::checked_add(rc_tot, ta_olse_plan_b, &rc_tot) &&
          CheckedOffset::checked_add(live_ws_need, ta_olse_plan_b, &live_tot) &&
          v1_ws_tail >= live_tot && v1_ws_tail >= rc_tot) {
        if (align256_checked(L2 * 128ULL * 2ULL, &ta_o_b) &&
            align256_checked(L2 * 4ULL * 4ULL, &ta_lse_b)) {
          uint8_t* tail = ws + (v1_ws_tail - ta_olse_plan_b);
          ta_o_tmp[0] = tail;
          ta_lse_tmp[0] = tail + ta_o_b;
          ta_o_tmp[1] = tail + ta_o_b + ta_lse_b;
          ta_lse_tmp[1] = tail + 2ULL * ta_o_b + ta_lse_b;
          ws_live_rem = v1_ws_tail - ta_olse_plan_b;
          if (!v1_seq_mask_static) {
            v1_rc_rem = ws_live_rem - v1_ones_b;
          } else {
            v1_rc_rem = ws_live_rem;
          }
        }
      }
    }
    if (blk.has_tm && !use_v1) {
      const bool need_tm_out_tmp = (bwd_blk.z_post_tm_out == 0ULL) && (bwd_blk.tm_t_cll[0] == 0ULL);
      const bool need_tm_in_tmp = (bwd_blk.z_post_tm_in == 0ULL) && (bwd_blk.tm_t_cll[1] == 0ULL);
      uint64_t m_l_b = 0ULL;
      if ((need_tm_out_tmp || need_tm_in_tmp) &&
          mul3(cfg.C_z_mid, static_cast<uint64_t>(cfg.L) * cfg.L, 2ULL, &m_l_b) &&
          align256_checked(m_l_b, &m_l_b) && m_l_b > 0ULL) {
        uint64_t live_ws_need = sz.fwd_scratch_bytes;
        live_ws_need = std::max(live_ws_need, pf_trimul_bwd_scratch_bytes(cfg.L, cfg.C_z, cfg.C_z_mid));
        if (blk.has_ta) {
          live_ws_need = std::max(
              live_ws_need, pf_triattn_bwd_scratch_bytes(cfg.L, cfg.C_z, cfg.H_tri, cfg.D_tri));
        }
        if (blk.has_pair_trans) {
          live_ws_need = std::max(
              live_ws_need,
              pf_trans_swiglu_bwd_scratch_bytes(
                  static_cast<uint64_t>(cfg.L) * cfg.L, cfg.C_z, blk.pair_trans.H,
                  blk.pair_trans.is_swiglu ? 1u : 0u, 0u));
        }
        if (blk.has_single) {
          live_ws_need = std::max(
              live_ws_need,
              pf_trans_swiglu_bwd_scratch_bytes(
                  cfg.L, cfg.C_s, blk.single_trans.H,
                  blk.single_trans.is_swiglu ? 1u : 0u, blk.single_apb.has_adaln ? 1u : 0u));
          live_ws_need = std::max(
              live_ws_need,
              pf_single_apb_bwd_scratch_bytes(
                  1u, cfg.L, cfg.C_s, cfg.C_z, cfg.H_s, cfg.D_s,
                  blk.single_apb.has_adaln ? 1u : 0u, blk.single_apb.has_z_proj ? 0u : 1u));
        }
        if (ws_rem > live_ws_need) {
          uint64_t avail = ws_rem - live_ws_need;
          if (need_tm_in_tmp && avail >= m_l_b) {
            ws_live_rem -= m_l_b;
            t1_cll_tmp = ws + ws_live_rem;
            avail -= m_l_b;
          }
          if (need_tm_out_tmp && avail >= m_l_b) {
            ws_live_rem -= m_l_b;
            t0_cll_tmp = ws + ws_live_rem;
          }
        }
      }
    }
    if (blk.has_tm) {
      int32_t rc = AFM_PF_OK;
      if (bwd_blk.z_post_tm_out != 0ULL) {
        z1_use = tb + bwd_blk.z_post_tm_out;
      } else if (use_v1 && v1_ops) {
        rc = recompute_v1_tm(blk_base, true, z0, z1, v1_seq_m, v1_rc_ws, v1_rc_rem);
        if (rc != AFM_PF_OK) return rc;
      } else {
        const PfTriMulParams tmo_p = fill_tm(blk_base, true, blk.tm_out);
        rc = t0_cll_tmp
                 ? pf_trimul_fwd_save_tcll_launch(
                       tmo_p, z0, z1, t0_cll_tmp, pm.eff_seq_mask, pm.eff_pair_mask,
                       ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s)
                 : pf_trimul_fwd_launch(
                       tmo_p, z0, z1, pm.eff_seq_mask, pm.eff_pair_mask,
                       ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
      if (bwd_blk.z_post_tm_in != 0ULL) {
        z2_use = tb + bwd_blk.z_post_tm_in;
      } else if (use_v1 && v1_ops) {
        rc = recompute_v1_tm(blk_base, false, z1_use, z2, v1_seq_m, v1_rc_ws, v1_rc_rem);
        if (rc != AFM_PF_OK) return rc;
      } else {
        const PfTriMulParams tmi_p = fill_tm(blk_base, false, blk.tm_in);
        rc = t1_cll_tmp
                 ? pf_trimul_fwd_save_tcll_launch(
                       tmi_p, z1_use, z2, t1_cll_tmp, pm.eff_seq_mask, pm.eff_pair_mask,
                       ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s)
                 : pf_trimul_fwd_launch(
                       tmi_p, z1_use, z2, pm.eff_seq_mask, pm.eff_pair_mask,
                       ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
      z_after_tm = z2_use;
    }
    const uint8_t* z3_use = z3;
    const uint8_t* z4_use = z4;
    const uint8_t* z_pt_in = z_after_tm;
    const void* ta_saved_o[2] = {nullptr, nullptr};
    const float* ta_saved_lse[2] = {nullptr, nullptr};
    uint8_t ta_lse_flag[2] = {0u, 0u};
    if (blk.has_ta) {
      int32_t rc = AFM_PF_OK;
      if (bwd_blk.z_post_ta_start != 0ULL) {
        z3_use = tb + bwd_blk.z_post_ta_start;
      } else if (use_v1 && v1_ops) {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID != 90 && TC2_ARCH_ID != 100)
        if (ta_o_tmp[0] && ta_lse_tmp[0] && ta_v6_fwd_olse_ptr() != nullptr) {
          rc = recompute_v1_ta_olse(
              blk_base, false, z_after_tm, z3,
              ta_o_tmp[0], ta_lse_tmp[0], ta_o_b, ta_lse_b,
              v1_seq_m, v1_rc_ws, v1_rc_rem);
          if (rc != AFM_PF_OK) return rc;
          ta_saved_o[0] = ta_o_tmp[0];
          ta_saved_lse[0] = reinterpret_cast<const float*>(ta_lse_tmp[0]);
          ta_lse_flag[0] = 0x41u;  // planar [H,L,L,D]/[H,L,L] + base-2 log2 LSE from ta_v6.
        } else
#endif
        {
          rc = recompute_v1_ta(blk_base, false, z_after_tm, z3, v1_seq_m, v1_rc_ws, v1_rc_rem);
          if (rc != AFM_PF_OK) return rc;
        }
      } else {
        const PfTriAttnParams tas_p = fill_ta(blk_base, false, blk.ta_start);
        rc = pf_triattn_fwd_launch(
            tas_p, z_after_tm, z3, pm.eff_seq_mask, pm.eff_pair_mask,
            ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
      if (bwd_blk.z_post_ta_end != 0ULL) {
        z4_use = tb + bwd_blk.z_post_ta_end;
      } else if (use_v1 && v1_ops) {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID != 90 && TC2_ARCH_ID != 100)
        if (ta_o_tmp[1] && ta_lse_tmp[1] && ta_v6_fwd_olse_ptr() != nullptr) {
          rc = recompute_v1_ta_olse(
              blk_base, true, z3_use, z4,
              ta_o_tmp[1], ta_lse_tmp[1], ta_o_b, ta_lse_b,
              v1_seq_m, v1_rc_ws, v1_rc_rem);
          if (rc != AFM_PF_OK) return rc;
          ta_saved_o[1] = ta_o_tmp[1];
          ta_saved_lse[1] = reinterpret_cast<const float*>(ta_lse_tmp[1]);
          ta_lse_flag[1] = 0x41u;  // planar [H,outer,qi,D]/[H,outer,qi] + base-2 log2 LSE from ta_v6.
        } else
#endif
        {
          rc = recompute_v1_ta(blk_base, true, z3_use, z4, v1_seq_m, v1_rc_ws, v1_rc_rem);
          if (rc != AFM_PF_OK) return rc;
        }
      } else {
        const PfTriAttnParams tae_p = fill_ta(blk_base, true, blk.ta_end);
        rc = pf_triattn_fwd_launch(
            tae_p, z3_use, z4, pm.eff_seq_mask, pm.eff_pair_mask,
            ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
      z_pt_in = z4_use;
    }

    const PfTransParams pt_p = fill_trans(
        blk_base, static_cast<uint64_t>(cfg.L) * cfg.L, blk.pair_trans, cfg.norm_pair, pair_eps);
    const uint8_t* dz_pair_in = dz_cur;
    if (blk.has_single) {
      // Zero-extra-tape backward replay reuse: for b + 1 < num_blocks, next block's saved
      // z_in is the exact output of block b's PairTrans (no dropout; SingleAPB/Trans do not
      // mutate z). Only replay PairTrans forward on the final block.
      const uint8_t* z5_use = z5;
      if (b + 1u < cfg.num_blocks) {
        const PfBwdBlockTapeOffsets& next_blk = bwd_plan.blocks[b + 1u];
        z5_use = tape + next_blk.base_off + next_blk.z_in;
      } else {
        int32_t rc = pf_trans_fwd_launch(
            pt_p, z_pt_in, nullptr, z5, nullptr,
            ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }

      const PfSingleApbOffsets& ao = blk.single_apb;
      PfSingleApbParams ap{};
      ap.B = 1u;
      ap.L = cfg.L;
      ap.C_s = cfg.C_s;
      ap.C_z = cfg.C_z;
      ap.H_s = cfg.H_s;
      ap.D_s = cfg.D_s;
      ap.norm_s_kind = cfg.norm_single.kind;
      ap.norm_s_scale = cfg.norm_single.has_scale;
      ap.norm_s_offset = cfg.norm_single.has_offset;
      ap.norm_z_kind = cfg.norm_pair.kind;
      ap.norm_z_scale = cfg.norm_pair.has_scale;
      ap.norm_z_offset = cfg.norm_pair.has_offset;
      ap.has_adaln = ao.has_adaln;
      ap.has_q_bias = ao.has_q_bias;
      ap.has_go_bias = ao.has_go_bias;
      ap.use_precomputed_bias = ao.has_z_proj ? 0u : 1u;
      ap.eps_s = single_eps;
      ap.eps_z = pair_eps;
      ap.mask_bias = mask_bias;
      const uint8_t* blk_ptr = slab + blk_base;
      ap.ln_s_s = pf_off_ptr<float>(blk_ptr, ao.ln_s_s);
      ap.ln_s_b = pf_off_ptr<float>(blk_ptr, ao.ln_s_b);
      ap.ln_z_s = pf_off_ptr<float>(blk_ptr, ao.ln_z_s);
      ap.ln_z_b = pf_off_ptr<float>(blk_ptr, ao.ln_z_b);
      ap.z_proj_w = pf_off_ptr(blk_ptr, ao.z_proj_w);
      ap.w_qkvg = pf_off_ptr(blk_ptr, ao.w_qkvg);
      ap.q_b = pf_off_ptr<float>(blk_ptr, ao.q_b);
      ap.g_b = pf_off_ptr<float>(blk_ptr, ao.g_b);
      ap.o_w = pf_off_ptr(blk_ptr, ao.o_w);
      ap.o_b = pf_off_ptr<float>(blk_ptr, ao.o_b);
      const uint8_t* s_in_blk = tb + bwd_blk.s_in;
      const uint8_t* s1_use = s1;
      // Transient single-block SingleAPB ungated O + natural-log LSE replay reuse (319 KiB @ L=384).
      void* apb_o_tmp = nullptr;
      float* apb_lse_tmp = nullptr;
      uint64_t apb_ws_rem = ws_live_rem;
      if (bwd_blk.s_post_apb != 0ULL) {
        s1_use = tb + bwd_blk.s_post_apb;
      } else {
        if (replay_olse_on && cfg.L >= 128u) {
          uint64_t ao_b = 0ULL, al_b = 0ULL, apb_olse_b = 0ULL;
          const uint64_t hd_s = static_cast<uint64_t>(cfg.H_s) * cfg.D_s;
          if (mul3(cfg.L, hd_s, 2ULL, &ao_b) && align256_checked(ao_b, &ao_b) &&
              mul3(cfg.L, cfg.H_s, 4ULL, &al_b) && align256_checked(al_b, &al_b) &&
              CheckedOffset::checked_add(ao_b, al_b, &apb_olse_b)) {
            uint64_t apb_need = sz.fwd_scratch_bytes;
            apb_need = std::max(
                apb_need,
                pf_trans_swiglu_bwd_scratch_bytes(
                    cfg.L, cfg.C_s, blk.single_trans.H,
                    blk.single_trans.is_swiglu ? 1u : 0u, blk.single_apb.has_adaln ? 1u : 0u));
            apb_need = std::max(
                apb_need,
                pf_single_apb_bwd_scratch_bytes(
                    1u, cfg.L, cfg.C_s, cfg.C_z, cfg.H_s, cfg.D_s,
                    blk.single_apb.has_adaln ? 1u : 0u, blk.single_apb.has_z_proj ? 0u : 1u));
            if (ws_live_rem >= apb_need + apb_olse_b) {
              uint8_t* tail = ws + (ws_live_rem - apb_olse_b);
              apb_o_tmp = tail;
              apb_lse_tmp = reinterpret_cast<float*>(tail + ao_b);
              apb_ws_rem = ws_live_rem - apb_olse_b;
            }
          }
        }
        int32_t rc = pf_single_apb_fwd_launch(
            ap, s_in_blk, nullptr, z5_use, nullptr, s1,
            pm.eff_seq_mask, nullptr,
            nullptr, nullptr, nullptr, apb_o_tmp, apb_lse_tmp,
            ws, apb_ws_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }

      // 2a) SingleTrans backward -> ds_tmp.
      const uint8_t* ds_cur = (bi == static_cast<int32_t>(cfg.num_blocks) - 1)
                                  ? static_cast<const uint8_t*>(args->ds_out)
                                  : ds_buf[(b + 1u) & 1u];
      uint8_t* ds_next = (bi == 0) ? static_cast<uint8_t*>(args->ds_in) : ds_buf[b & 1u];
      const PfTransParams st_p = fill_trans(
          blk_base, cfg.L, blk.single_trans, cfg.norm_single, single_eps);
      int32_t rc = pf_trans_swiglu_bwd_launch(
          st_p, s1_use, nullptr, nullptr, ds_cur, ds_tmp, nullptr,
          ws, apb_ws_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;

      // 2b) Accumulate Single APB pair-bias gradient directly into internal ping-pong dz_buf
      //     (zero D2D copy for bi + 1 < num_blocks); copy only on the final block so caller's
      //     args->dz_out is never mutated. Prefer persistent Tier-1A pre-gate O + natural-log LSE.
      uint8_t* dz_apb_dst = dz_tmp[0];
      if (bi == static_cast<int32_t>(cfg.num_blocks) - 1) {
        if (cudaMemcpyAsync(
                dz_tmp[0], dz_cur, static_cast<size_t>(tlay.z_bytes),
                cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
          return AFM_PF_ERR_CUDA;
        }
      } else {
        dz_apb_dst = dz_buf[(b + 1u) & 1u];
      }
      const void* saved_apb_bias = (bwd_blk.apb_bias != 0ULL) ? (tb + bwd_blk.apb_bias) : nullptr;
      const void* saved_apb_o =
          (bwd_blk.apb_o != 0ULL) ? static_cast<const void*>(tb + bwd_blk.apb_o) : apb_o_tmp;
      const float* saved_apb_lse =
          (bwd_blk.apb_lse != 0ULL) ? reinterpret_cast<const float*>(tb + bwd_blk.apb_lse) : apb_lse_tmp;
      rc = pf_single_apb_bwd_launch(
          ap, s_in_blk, nullptr, z5_use, saved_apb_bias, ds_tmp, ds_next, nullptr, dz_apb_dst, nullptr,
          pm.eff_seq_mask, nullptr,
          saved_apb_o, nullptr, saved_apb_lse, 0u, 1u,
          ws, apb_ws_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;
      dz_pair_in = dz_apb_dst;
    }

    // 2c) PairTransition backward.
    const bool has_ta_or_tm = (blk.has_ta != 0u) || (blk.has_tm != 0u);
    uint8_t* dz_pt_out = has_ta_or_tm ? dz_tmp[1] : dz_next;
    int32_t rc = pf_trans_swiglu_bwd_launch(
        pt_p, z_pt_in, nullptr, nullptr, dz_pair_in, dz_pt_out, nullptr,
        ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
    if (rc != AFM_PF_OK) return rc;

    // Carry V1 padding-zero semantics (invalid pair outputs & residuals zeroed when
    // use_v1 && seq_mask != nullptr && !preserve_invalid) via high bit 0x80u.
    const bool v1_mask_active = use_v1 && (pm.eff_seq_mask != nullptr);
    const uint8_t v1_bwd_flag = v1_mask_active ? 0x80u : 0u;
    const uint8_t* dz_p = dz_pt_out;
    // 2d) Zero-atomic deterministic TriAttn backward (ending=1 then ending=0).
    if (blk.has_ta) {
      const PfTriAttnParams tae_p = fill_ta(blk_base, true, blk.ta_end);
      rc = pf_triattn_bwd_zero_atomic_launch(
          tae_p, z3_use, dz_p, dz_tmp[0], pm.eff_seq_mask, pm.eff_pair_mask,
          ta_saved_o[1], nullptr, ta_saved_lse[1], static_cast<uint8_t>(v1_bwd_flag | ta_lse_flag[1]),
          ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;
      const PfTriAttnParams tas_p = fill_ta(blk_base, false, blk.ta_start);
      uint8_t* dz_tas_out = blk.has_tm ? dz_tmp[1] : dz_next;
      rc = pf_triattn_bwd_zero_atomic_launch(
          tas_p, z_after_tm, dz_tmp[0], dz_tas_out, pm.eff_seq_mask, pm.eff_pair_mask,
          ta_saved_o[0], nullptr, ta_saved_lse[0], static_cast<uint8_t>(v1_bwd_flag | ta_lse_flag[0]),
          ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;
      dz_p = dz_tas_out;
    }

    // 2e) TriMul backward (outgoing=0 then outgoing=1). swap_ab bit 0 is 0 because
    // pf_trimul_pack_launch already swapped raw incoming (left, right) inside the packed slab;
    // bit 0x80u carries V1 padding-zero semantics when V1 ran with seq_mask.
    // Exploits Tier-1B cached T_cll OR transient single-block replay T_cll!
    if (blk.has_tm) {
      const PfTriMulParams tmi_p = fill_tm(blk_base, false, blk.tm_in);
      const void* t1_cll = (!use_v1 && bwd_blk.tm_t_cll[1] != 0ULL)
                               ? (tb + bwd_blk.tm_t_cll[1])
                               : static_cast<const void*>(t1_cll_tmp);
      rc = t1_cll
               ? pf_trimul_bwd_with_saved_tcll_launch(
                     tmi_p, z1_use, t1_cll, dz_p, dz_tmp[0], pm.eff_seq_mask, pm.eff_pair_mask,
                     v1_bwd_flag, ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s)
               : pf_trimul_bwd_launch(
                     tmi_p, z1_use, dz_p, dz_tmp[0], pm.eff_seq_mask, pm.eff_pair_mask,
                     v1_bwd_flag, ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;
      const PfTriMulParams tmo_p = fill_tm(blk_base, true, blk.tm_out);
      const void* t0_cll = (!use_v1 && bwd_blk.tm_t_cll[0] != 0ULL)
                               ? (tb + bwd_blk.tm_t_cll[0])
                               : static_cast<const void*>(t0_cll_tmp);
      rc = t0_cll
               ? pf_trimul_bwd_with_saved_tcll_launch(
                     tmo_p, z0, t0_cll, dz_tmp[0], dz_next, pm.eff_seq_mask, pm.eff_pair_mask,
                     v1_bwd_flag, ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s)
               : pf_trimul_bwd_launch(
                     tmo_p, z0, dz_tmp[0], dz_next, pm.eff_seq_mask, pm.eff_pair_mask,
                     v1_bwd_flag, ws, ws_live_rem, args->cublas_ws, args->cublas_ws_bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;
    }
  }
  {
    g_last_route_stats_v2.tape_tier = bwd_plan.tier_mask;
    g_last_route_stats_v2.tape_bytes = bwd_plan.total_bytes;
    g_last_route_stats_v2.base.reserved = afm_pf_pack_route_telemetry(
        g_last_route_stats_v2.v1_trimul_blocks,
        g_last_route_stats_v2.v1_triattn_blocks,
        g_last_route_stats_v2.seam1_blocks,
        g_last_route_stats_v2.seam25_blocks,
        g_last_route_stats_v2.pairtrans_bf16_blocks,
        g_last_route_stats_v2.pairtrans_mxfp8_blocks,
        g_last_route_stats_v2.tape_tier,
        g_last_route_stats_v2.trimul_mxfp8_blocks);
  }
  return AFM_PF_OK;
#endif  // AFM_PF_HAS_CUDA
}

// ============================================================================
// C-ABI v2.2: BoltzGen ops (MiniTriangularUpdate, Miniformer, double-gated
// ConditionedTransitionBlock) & AtomWindowAttention V2.
// ============================================================================

int32_t pf_boltzgen_mini_trimul_query_sizes(
    const AfmPfBoltzGenMiniTriMulConfig& cfg, AfmPfBoltzGenSizes* out_sizes) noexcept {
  if (!out_sizes) return AFM_PF_ERR_INVALID_ARG;
  *out_sizes = AfmPfBoltzGenSizes{};
  out_sizes->struct_bytes = sizeof(AfmPfBoltzGenSizes);
  if (cfg.struct_bytes != sizeof(AfmPfBoltzGenMiniTriMulConfig)) {
    return (out_sizes->status = AFM_PF_ERR_INVALID_ARG);
  }
  if (!is_valid_arch(cfg.arch_id)) return (out_sizes->status = AFM_PF_ERR_UNSUPPORTED_ARCH);
  if (cfg.B == 0u || cfg.B > AFM_PF_MAX_BATCH || cfg.L == 0u || cfg.L > AFM_PF_MAX_L ||
      cfg.C_z < 4u || (cfg.C_z & 1u) != 0u || !is_zero_u64_array(cfg.reserved, 2) ||
      cfg._pad[0] != 0u || cfg._pad[1] != 0u || cfg._pad1 != 0u ||
      cfg.norm_kind > AFM_PF_NORM_IDENTITY ||
      !(std::isfinite(cfg.eps_in) && cfg.eps_in > 0.0f) ||
      !(std::isfinite(cfg.eps_out) && cfg.eps_out > 0.0f) ||
      !(std::isfinite(cfg.eps_post) && cfg.eps_post > 0.0f)) {
    return (out_sizes->status = AFM_PF_ERR_INVALID_ARG);
  }
  const uint32_t cm = (cfg.C_mid > 0u) ? cfg.C_mid : (cfg.C_z >> 1);
  if (cm < 2u || (cm & 1u) != 0u) return (out_sizes->status = AFM_PF_ERR_INVALID_ARG);
  out_sizes->scratch_bytes = pf_boltzgen_mini_trimul_scratch_bytes(cfg.L, cfg.C_z, cm);
  out_sizes->cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
  out_sizes->status = AFM_PF_OK;
  return AFM_PF_OK;
}

int32_t pf_boltzgen_mini_trimul_fwd(
    const AfmPfBoltzGenMiniTriMulArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfBoltzGenMiniTriMulArgs) ||
      args->_pad0 != 0u || !is_zero_u64_array(args->reserved, 2)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  AfmPfBoltzGenSizes sz{};
  const int32_t st = pf_boltzgen_mini_trimul_query_sizes(args->cfg, &sz);
  if (st != AFM_PF_OK) return st;
  if (!args->z_in || !args->z_out) return AFM_PF_ERR_INVALID_ARG;
  if (args->scratch_bytes < sz.scratch_bytes || args->cublas_ws_bytes < sz.cublas_ws_bytes) {
    return AFM_PF_ERR_OOM;
  }
#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  PfBoltzGenMiniTriMulParams p{};
  p.B = args->cfg.B;
  p.L = args->cfg.L;
  p.C_z = args->cfg.C_z;
  p.C_mid = args->cfg.C_mid;
  p.norm_kind = args->cfg.norm_kind;
  p.has_scale = args->cfg.has_scale;
  p.has_offset = args->cfg.has_offset;
  p.add_residual = args->cfg.add_residual;
  p.has_post_ln = args->cfg.has_post_ln;
  p.batched_masks = args->cfg.batched_masks;
  p.eps_in = args->cfg.eps_in;
  p.eps_out = args->cfg.eps_out;
  p.eps_post = args->cfg.eps_post;
  p.ln_in_s = args->ln_in_s;
  p.ln_in_b = args->ln_in_b;
  p.w_pg_in = args->w_pg_in;
  p.w_p_in = args->w_p_in;
  p.w_g_in = args->w_g_in;
  p.b_p_in = args->b_p_in;
  p.b_g_in = args->b_g_in;
  p.ln_out_s = args->ln_out_s;
  p.ln_out_b = args->ln_out_b;
  p.w_pg_out = args->w_pg_out;
  p.w_p_out = args->w_p_out;
  p.w_g_out = args->w_g_out;
  p.b_p_out = args->b_p_out;
  p.b_g_out = args->b_g_out;
  p.ln_post_s = args->ln_post_s;
  p.ln_post_b = args->ln_post_b;
  return pf_boltzgen_mini_trimul_fwd_launch(
      p, args->z_in, args->z_out, args->seq_mask_u8, args->pair_mask_2d,
      args->scratch, args->scratch_bytes, args->cublas_ws, args->cublas_ws_bytes,
      current_dev(), static_cast<cudaStream_t>(stream));
#endif
}

int32_t pf_boltzgen_miniformer_query_sizes(
    const AfmPfBoltzGenMiniformerConfig& cfg, AfmPfBoltzGenSizes* out_sizes) noexcept {
  if (!out_sizes) return AFM_PF_ERR_INVALID_ARG;
  *out_sizes = AfmPfBoltzGenSizes{};
  out_sizes->struct_bytes = sizeof(AfmPfBoltzGenSizes);
  if (cfg.struct_bytes != sizeof(AfmPfBoltzGenMiniformerConfig)) {
    return (out_sizes->status = AFM_PF_ERR_INVALID_ARG);
  }
  if (!is_valid_arch(cfg.arch_id)) return (out_sizes->status = AFM_PF_ERR_UNSUPPORTED_ARCH);
  if (cfg.num_blocks == 0u || cfg.num_blocks > AFM_PF_MAX_BLOCKS ||
      cfg.B == 0u || cfg.B > AFM_PF_MAX_BATCH ||
      cfg.L == 0u || cfg.L > AFM_PF_MAX_L ||
      cfg.C_z < 4u || (cfg.C_z & 1u) != 0u ||
      cfg._pad[0] != 0u || !is_zero_u64_array(cfg.reserved, 2) ||
      cfg.norm_kind > AFM_PF_NORM_IDENTITY ||
      !(std::isfinite(cfg.eps) && cfg.eps > 0.0f)) {
    return (out_sizes->status = AFM_PF_ERR_INVALID_ARG);
  }
  if (cfg.has_single && (cfg.C_s == 0u || cfg.H_s == 0u || cfg.D_s == 0u ||
                         static_cast<uint64_t>(cfg.H_s) * cfg.D_s != cfg.C_s)) {
    return (out_sizes->status = AFM_PF_ERR_INVALID_ARG);
  }
  out_sizes->scratch_bytes = pf_boltzgen_miniformer_layer_scratch_bytes(
      cfg.B, cfg.L, cfg.C_z, cfg.C_mid, cfg.C_s, cfg.H_s, cfg.D_s,
      cfg.H_z_trans, cfg.H_s_trans, cfg.has_single, cfg.has_s_to_z);
  out_sizes->cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
  out_sizes->status = AFM_PF_OK;
  return AFM_PF_OK;
}

int32_t pf_boltzgen_miniformer_fwd(
    const AfmPfBoltzGenMiniformerArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfBoltzGenMiniformerArgs) ||
      args->_pad0 != 0u || !is_zero_u64_array(args->reserved, 2)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  AfmPfBoltzGenSizes sz{};
  const int32_t st = pf_boltzgen_miniformer_query_sizes(args->cfg, &sz);
  if (st != AFM_PF_OK) return st;
  if (!args->layers || !args->z_in || !args->z_out) return AFM_PF_ERR_INVALID_ARG;
  if (args->cfg.has_single && (!args->s_in || !args->s_out)) return AFM_PF_ERR_INVALID_ARG;
  if (args->scratch_bytes < sz.scratch_bytes || args->cublas_ws_bytes < sz.cublas_ws_bytes) {
    return AFM_PF_ERR_OOM;
  }
#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  const AfmPfBoltzGenMiniformerConfig& c = args->cfg;
  PfBoltzGenMiniformerLayerParams layers[AFM_PF_MAX_BLOCKS]{};
  for (uint32_t b = 0; b < c.num_blocks; ++b) {
    const AfmPfBoltzGenMiniformerLayerRaw& r = args->layers[b];
    if (r.struct_bytes != sizeof(AfmPfBoltzGenMiniformerLayerRaw)) return AFM_PF_ERR_INVALID_ARG;
    PfBoltzGenMiniformerLayerParams& lp = layers[b];
    lp.B = c.B;
    lp.L = c.L;
    lp.C_z = c.C_z;
    lp.C_s = c.C_s;
    lp.has_single = c.has_single;
    lp.has_s_to_z = c.has_s_to_z;
    lp.has_s_post_norm = c.has_s_post_norm;
    lp.has_z_post_norm = c.has_z_post_norm;
    lp.batched_masks = c.batched_masks;
    lp.eps_post_s = c.eps;
    lp.eps_post_z = c.eps;

    lp.s_to_z.B = c.B;
    lp.s_to_z.L = c.L;
    lp.s_to_z.C_s = c.C_s;
    lp.s_to_z.C_z = c.C_z;
    lp.s_to_z.add_residual = 1u;
    lp.s_to_z.w_12 = r.s2z_w12;
    lp.s_to_z.w_1 = r.s2z_w1;
    lp.s_to_z.w_2 = r.s2z_w2;
    lp.s_to_z.b_1 = r.s2z_b1;
    lp.s_to_z.b_2 = r.s2z_b2;

    lp.mini_trimul.B = c.B;
    lp.mini_trimul.L = c.L;
    lp.mini_trimul.C_z = c.C_z;
    lp.mini_trimul.C_mid = c.C_mid;
    lp.mini_trimul.norm_kind = c.norm_kind;
    lp.mini_trimul.has_scale = c.has_scale;
    lp.mini_trimul.has_offset = c.has_offset;
    lp.mini_trimul.add_residual = 1u;
    lp.mini_trimul.has_post_ln = 0u;
    lp.mini_trimul.batched_masks = c.batched_masks;
    lp.mini_trimul.eps_in = c.eps;
    lp.mini_trimul.eps_out = c.eps;
    lp.mini_trimul.eps_post = c.eps;
    lp.mini_trimul.ln_in_s = r.tm_ln_in_s;
    lp.mini_trimul.ln_in_b = r.tm_ln_in_b;
    lp.mini_trimul.w_pg_in = r.tm_w_pg_in;
    lp.mini_trimul.w_p_in = r.tm_w_p_in;
    lp.mini_trimul.w_g_in = r.tm_w_g_in;
    lp.mini_trimul.b_p_in = r.tm_b_p_in;
    lp.mini_trimul.b_g_in = r.tm_b_g_in;
    lp.mini_trimul.ln_out_s = r.tm_ln_out_s;
    lp.mini_trimul.ln_out_b = r.tm_ln_out_b;
    lp.mini_trimul.w_pg_out = r.tm_w_pg_out;
    lp.mini_trimul.w_p_out = r.tm_w_p_out;
    lp.mini_trimul.w_g_out = r.tm_w_g_out;
    lp.mini_trimul.b_p_out = r.tm_b_p_out;
    lp.mini_trimul.b_g_out = r.tm_b_g_out;

    lp.trans_z.num_tokens = static_cast<uint64_t>(c.B) * c.L * c.L;
    lp.trans_z.C = c.C_z;
    lp.trans_z.H = c.H_z_trans;
    lp.trans_z.is_swiglu = c.is_swiglu;
    lp.trans_z.norm_kind = c.norm_kind;
    lp.trans_z.has_scale = c.has_scale;
    lp.trans_z.has_offset = c.has_offset;
    lp.trans_z.eps = c.eps;
    lp.trans_z.ln_s = r.tz_ln_s;
    lp.trans_z.ln_b = r.tz_ln_b;
    lp.trans_z.w_ab = r.tz_w_ab;
    lp.trans_z.w_out = r.tz_w_out;
    lp.trans_z.b_1 = r.tz_b1;
    lp.trans_z.b_2 = r.tz_b2;

    lp.apb.B = 1u;
    lp.apb.L = c.L;
    lp.apb.C_s = c.C_s;
    lp.apb.C_z = c.C_z;
    lp.apb.H_s = c.H_s;
    lp.apb.D_s = c.D_s;
    lp.apb.norm_s_kind = c.norm_kind;
    lp.apb.norm_s_scale = c.has_scale;
    lp.apb.norm_s_offset = c.has_offset;
    lp.apb.norm_z_kind = c.norm_kind;
    lp.apb.norm_z_scale = c.has_scale;
    lp.apb.norm_z_offset = c.has_offset;
    lp.apb.has_q_bias = c.has_q_bias;
    lp.apb.has_go_bias = c.has_go_bias;
    lp.apb.eps_s = c.eps;
    lp.apb.eps_z = c.eps;
    lp.apb.mask_bias = -1e6f;
    lp.apb.ln_s_s = r.apb_ln_s_s;
    lp.apb.ln_s_b = r.apb_ln_s_b;
    lp.apb.ln_z_s = r.apb_ln_z_s;
    lp.apb.ln_z_b = r.apb_ln_z_b;
    lp.apb.z_proj_w = r.apb_z_proj_w;
    lp.apb.w_qkvg = r.apb_w_qkvg;
    lp.apb.q_b = r.apb_q_b;
    lp.apb.g_b = r.apb_g_b;
    lp.apb.o_w = r.apb_o_w;
    lp.apb.o_b = r.apb_o_b;

    lp.trans_s.num_tokens = static_cast<uint64_t>(c.B) * c.L;
    lp.trans_s.C = c.C_s;
    lp.trans_s.H = c.H_s_trans;
    lp.trans_s.is_swiglu = c.is_swiglu;
    lp.trans_s.norm_kind = c.norm_kind;
    lp.trans_s.has_scale = c.has_scale;
    lp.trans_s.has_offset = c.has_offset;
    lp.trans_s.eps = c.eps;
    lp.trans_s.ln_s = r.ts_ln_s;
    lp.trans_s.ln_b = r.ts_ln_b;
    lp.trans_s.w_ab = r.ts_w_ab;
    lp.trans_s.w_out = r.ts_w_out;
    lp.trans_s.b_1 = r.ts_b1;
    lp.trans_s.b_2 = r.ts_b2;

    lp.s_post_ln_s = r.s_post_ln_s;
    lp.s_post_ln_b = r.s_post_ln_b;
    lp.z_post_ln_s = r.z_post_ln_s;
    lp.z_post_ln_b = r.z_post_ln_b;
  }
  return pf_boltzgen_miniformer_stack_fwd_launch(
      layers, c.num_blocks, args->s_in, args->z_in, args->s_out, args->z_out,
      args->seq_mask_u8, args->pair_mask_2d,
      args->scratch, args->scratch_bytes, args->cublas_ws, args->cublas_ws_bytes,
      current_dev(), static_cast<cudaStream_t>(stream));
#endif
}

int32_t pf_boltzgen_cond_trans_query_sizes(
    const AfmPfBoltzGenCondTransConfig& cfg, AfmPfBoltzGenSizes* out_sizes) noexcept {
  if (!out_sizes) return AFM_PF_ERR_INVALID_ARG;
  *out_sizes = AfmPfBoltzGenSizes{};
  out_sizes->struct_bytes = sizeof(AfmPfBoltzGenSizes);
  if (cfg.struct_bytes != sizeof(AfmPfBoltzGenCondTransConfig)) {
    return (out_sizes->status = AFM_PF_ERR_INVALID_ARG);
  }
  if (!is_valid_arch(cfg.arch_id)) return (out_sizes->status = AFM_PF_ERR_UNSUPPORTED_ARCH);
  if (cfg.num_tokens == 0ULL || cfg.C_a == 0u || cfg.H == 0u ||
      cfg._pad[0] != 0u || cfg._pad[1] != 0u || cfg._pad[2] != 0u ||
      cfg._pad1 != 0u || !is_zero_u64_array(cfg.reserved, 2) ||
      !(std::isfinite(cfg.eps_a) && cfg.eps_a > 0.0f) ||
      !(std::isfinite(cfg.eps_s) && cfg.eps_s > 0.0f) ||
      !(std::isfinite(cfg.eps_post) && cfg.eps_post > 0.0f)) {
    return (out_sizes->status = AFM_PF_ERR_INVALID_ARG);
  }
  out_sizes->scratch_bytes =
      pf_boltzgen_cond_trans_scratch_bytes(cfg.num_tokens, cfg.C_a, cfg.C_cond, cfg.H);
  out_sizes->cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
  out_sizes->status = AFM_PF_OK;
  return AFM_PF_OK;
}

int32_t pf_boltzgen_cond_trans_fwd(
    const AfmPfBoltzGenCondTransArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfBoltzGenCondTransArgs) ||
      args->_pad0 != 0u || !is_zero_u64_array(args->reserved, 2)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  AfmPfBoltzGenSizes sz{};
  const int32_t st = pf_boltzgen_cond_trans_query_sizes(args->cfg, &sz);
  if (st != AFM_PF_OK) return st;
  if (!args->a_in || !args->s_cond || !args->a_out) return AFM_PF_ERR_INVALID_ARG;
  if (args->scratch_bytes < sz.scratch_bytes || args->cublas_ws_bytes < sz.cublas_ws_bytes) {
    return AFM_PF_ERR_OOM;
  }
#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  PfBoltzGenCondTransParams p{};
  p.num_tokens = args->cfg.num_tokens;
  p.C_a = args->cfg.C_a;
  p.C_cond = args->cfg.C_cond;
  p.H = args->cfg.H;
  p.has_post_ln = args->cfg.has_post_ln;
  p.eps_a = args->cfg.eps_a;
  p.eps_s = args->cfg.eps_s;
  p.eps_post = args->cfg.eps_post;
  p.adaln_s_ln_s = args->adaln_s_ln_s;
  p.w_adaln_sb = args->w_adaln_sb;
  p.adaln_scale_w = args->adaln_scale_w;
  p.adaln_scale_b = args->adaln_scale_b;
  p.adaln_bias_w = args->adaln_bias_w;
  p.w_ugv = args->w_ugv;
  p.w_swish = args->w_swish;
  p.w_ab = args->w_ab;
  p.w_ba = args->w_ba;
  p.og_w = args->og_w;
  p.og_b = args->og_b;
  p.post_ln_s = args->post_ln_s;
  p.post_ln_b = args->post_ln_b;
  return pf_boltzgen_cond_trans_fwd_launch(
      p, args->a_in, args->s_cond, args->res_in, args->a_out,
      args->scratch, args->scratch_bytes, args->cublas_ws, args->cublas_ws_bytes,
      current_dev(), static_cast<cudaStream_t>(stream));
#endif
}

int32_t pf_atom_window_attn_fwd(
    const AfmPfAtomWindowAttnArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfAtomWindowAttnArgs) ||
      args->_pad[0] != 0u || !is_zero_u64_array(args->reserved, 2)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!is_valid_arch(args->arch_id)) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if ((args->op_flags & ~AFM_PF_OP_VALID_MASK) != 0ULL) return AFM_PF_ERR_INVALID_ARG;
  if (args->B == 0u || args->B > AFM_PF_MAX_BATCH || args->N_atoms == 0u ||
      args->H == 0u || args->D == 0u || args->D > 64u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!args->a_in || !args->a_out) return AFM_PF_ERR_INVALID_ARG;
#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  PfAtomWindowAttnParams p{};
  p.B = args->B;
  p.N_atoms = args->N_atoms;
  p.W = args->W;
  p.H = args->H;
  p.D = args->D;
  p.C_atompair = args->C_atompair;
  p.C_atom = args->C_atom;
  p.norm_z_kind = args->norm_z_kind;
  p.norm_z_scale = args->norm_z_scale;
  p.norm_z_offset = args->norm_z_offset;
  p.clamp_k_window = args->clamp_k_window;
  p.has_gate = args->has_gate;
  p.packed_qkvg = args->packed_qkvg;
  p.eps_z = args->eps_z;
  p.scale_override = args->scale_override;
  p.mask_bias = args->mask_bias;
  p.ln_z_s = args->ln_z_s;
  p.ln_z_b = args->ln_z_b;
  p.z_proj_w = args->z_proj_w;
  p.z_proj_b = args->z_proj_b;
  p.w_qkvg = args->w_qkvg;
  p.q_b = args->q_b;
  p.g_b = args->g_b;
  p.o_w = args->o_w;
  p.o_b = args->o_b;
  const uint8_t use_e4m3_qkvg =
      ((args->op_flags & AFM_PF_OP_COMP_HBM_STORAGE) != 0ULL) ? 1u : 0u;
  return pf_atom_window_attn_fwd_v2_launch(
      p, use_e4m3_qkvg, args->share_4win,
      args->a_in, args->z_atom_in, args->atom_pair_bias_in,
      args->q_window_start, args->k_window_start, args->atom_mask_u8,
      args->a_out, args->save_bias_out, args->save_lse_out,
      args->scratch, args->scratch_bytes, args->cublas_ws, args->cublas_ws_bytes,
      current_dev(), static_cast<cudaStream_t>(stream));
#endif
}

// ---------------------------------------------------------------------------
// Wave 11 C-ABI v2.2 Diffusion & Atom-Stack Entrypoints
// ---------------------------------------------------------------------------

int32_t pf_diff_precompute_biases(
    const AfmPfDiffPrecomputeBiasArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfDiffPrecomputeBiasArgs) ||
      args->_pad[0] != 0u || args->_pad[1] != 0u ||
      !is_zero_u64_array(args->reserved, 2)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!is_valid_arch(args->arch_id)) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if (args->num_blocks == 0u || args->num_blocks > AFM_PF_MAX_BLOCKS ||
      args->L == 0u || args->L > AFM_PF_MAX_L ||
      args->H_s == 0u || args->H_s > 64u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->out_is_e4m3 > 1u || args->src_layout_mode > 2u || args->extra_bias_is_bf16 > 1u ||
      args->norm_z_kind > AFM_PF_NORM_IDENTITY || args->norm_z_scale > 1u ||
      args->norm_z_offset > 1u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!args->all_pair_bias_out) return AFM_PF_ERR_INVALID_ARG;
  if (args->out_is_e4m3 != 0u && !args->scales_out) return AFM_PF_ERR_INVALID_ARG;
  if (args->src_layout_mode == 0u) {
    if (args->C_z == 0u || !args->z_in || !args->z_proj_w_ptrs) return AFM_PF_ERR_INVALID_ARG;
    if (!(std::isfinite(args->eps_z) && args->eps_z > 0.0f)) return AFM_PF_ERR_INVALID_ARG;
  } else {
    if (!args->packed_bias_in) return AFM_PF_ERR_INVALID_ARG;
  }
#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  auto s = static_cast<cudaStream_t>(stream);
  const uint64_t L2 = static_cast<uint64_t>(args->L) * args->L;
  const uint64_t blk_elems = static_cast<uint64_t>(args->H_s) * L2;
  const uint64_t total_elems = static_cast<uint64_t>(args->num_blocks) * blk_elems;
  const bool has_mask =
      (args->seq_mask_u8 != nullptr) || (args->pair_mask_2d_u8 != nullptr);
  if (args->out_is_e4m3 != 0u && has_mask) {
    // E4M3 amax excludes large negative mask sentinels (-1e9 / -1e6), so quantizing
    // masked biases would saturate masked entries to -amax instead of preserving masks.
    return AFM_PF_ERR_UNSUPPORTED;
  }
  const bool has_extras = (args->extra_attn_bias != nullptr) || has_mask;
  const float eff_mask_bias = (args->mask_bias != 0.0f) ? args->mask_bias : -1e9f;

  PfDiffBiasBlockWeights bw_stack[AFM_PF_MAX_BLOCKS];
  if (args->src_layout_mode == 0u) {
    for (uint32_t b = 0u; b < args->num_blocks; ++b) {
      if (!args->z_proj_w_ptrs[b]) return AFM_PF_ERR_INVALID_ARG;
      bw_stack[b].ln_z_s = args->ln_z_s_ptrs ? args->ln_z_s_ptrs[b] : nullptr;
      bw_stack[b].ln_z_b = args->ln_z_b_ptrs ? args->ln_z_b_ptrs[b] : nullptr;
      bw_stack[b].z_proj_w = args->z_proj_w_ptrs[b];
      bw_stack[b].z_proj_b = args->z_proj_b_ptrs ? args->z_proj_b_ptrs[b] : nullptr;
    }
    PfDiffPrecomputeBiasParams bp{};
    bp.num_blocks = args->num_blocks;
    bp.L = args->L;
    bp.C_z = args->C_z;
    bp.H_s = args->H_s;
    bp.norm_z_kind = args->norm_z_kind;
    bp.norm_z_scale = args->norm_z_scale;
    bp.norm_z_offset = args->norm_z_offset;
    bp.eps_z = args->eps_z;

    if (args->out_is_e4m3 == 0u) {
      int32_t rc = pf_diff_precompute_all_biases_launch(
          bp, args->z_in, bw_stack, args->all_pair_bias_out, s);
      if (rc != AFM_PF_OK) return rc;
      return pf_diff_fold_extra_and_mask_bf16_launch(
          args->all_pair_bias_out, args->num_blocks, args->H_s, args->L,
          args->extra_attn_bias, args->extra_bias_is_bf16,
          args->seq_mask_u8, args->pair_mask_2d_u8, eff_mask_bias, s);
    }
    if (!has_extras) {
      void* tmp = (args->bf16_scratch_bytes >= blk_elems * 2ULL) ? args->bf16_scratch : nullptr;
      return pf_diff_precompute_all_biases_e4m3_launch(
          bp, args->z_in, bw_stack,
          static_cast<uint8_t*>(args->all_pair_bias_out), args->scales_out, tmp, s);
    }
    if (!args->bf16_scratch || args->bf16_scratch_bytes < blk_elems * 2ULL) {
      return AFM_PF_ERR_OOM;
    }
    PfDiffPrecomputeBiasParams bp1 = bp;
    bp1.num_blocks = 1u;
    for (uint32_t b = 0u; b < args->num_blocks; ++b) {
      int32_t rc = pf_diff_precompute_all_biases_launch(
          bp1, args->z_in, &bw_stack[b], args->bf16_scratch, s);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_diff_fold_extra_and_mask_bf16_launch(
          args->bf16_scratch, 1u, args->H_s, args->L,
          args->extra_attn_bias, args->extra_bias_is_bf16,
          args->seq_mask_u8, args->pair_mask_2d_u8, eff_mask_bias, s);
      if (rc != AFM_PF_OK) return rc;
      rc = pf_diff_bf16_bias_to_e4m3_launch(
          args->bf16_scratch,
          static_cast<uint8_t*>(args->all_pair_bias_out) + static_cast<uint64_t>(b) * blk_elems,
          args->scales_out + static_cast<uint64_t>(b) * args->H_s,
          args->H_s, L2, s);
      if (rc != AFM_PF_OK) return rc;
    }
    return AFM_PF_OK;
  }

  if (args->src_layout_mode == 1u) {
    if (args->out_is_e4m3 == 0u) {
      int32_t rc = pf_diff_unpack_llbh_to_bhll_launch(
          args->packed_bias_in, args->all_pair_bias_out,
          args->num_blocks, args->H_s, args->L, s);
      if (rc != AFM_PF_OK) return rc;
      return pf_diff_fold_extra_and_mask_bf16_launch(
          args->all_pair_bias_out, args->num_blocks, args->H_s, args->L,
          args->extra_attn_bias, args->extra_bias_is_bf16,
          args->seq_mask_u8, args->pair_mask_2d_u8, eff_mask_bias, s);
    }
    if (!args->bf16_scratch || args->bf16_scratch_bytes < total_elems * 2ULL) {
      return AFM_PF_ERR_OOM;
    }
    int32_t rc = pf_diff_unpack_llbh_to_bhll_launch(
        args->packed_bias_in, args->bf16_scratch,
        args->num_blocks, args->H_s, args->L, s);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_diff_fold_extra_and_mask_bf16_launch(
        args->bf16_scratch, args->num_blocks, args->H_s, args->L,
        args->extra_attn_bias, args->extra_bias_is_bf16,
        args->seq_mask_u8, args->pair_mask_2d_u8, eff_mask_bias, s);
    if (rc != AFM_PF_OK) return rc;
    for (uint32_t b = 0u; b < args->num_blocks; ++b) {
      rc = pf_diff_bf16_bias_to_e4m3_launch(
          static_cast<const uint8_t*>(args->bf16_scratch) + static_cast<uint64_t>(b) * blk_elems * 2ULL,
          static_cast<uint8_t*>(args->all_pair_bias_out) + static_cast<uint64_t>(b) * blk_elems,
          args->scales_out + static_cast<uint64_t>(b) * args->H_s,
          args->H_s, L2, s);
      if (rc != AFM_PF_OK) return rc;
    }
    return AFM_PF_OK;
  }

  // src_layout_mode == 2: already [num_blocks, H_s, L, L] BF16.
  if (args->out_is_e4m3 == 0u) {
    if (args->all_pair_bias_out != args->packed_bias_in) {
      if (cudaMemcpyAsync(args->all_pair_bias_out, args->packed_bias_in,
                          static_cast<size_t>(total_elems * 2ULL),
                          cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
    }
    return pf_diff_fold_extra_and_mask_bf16_launch(
        args->all_pair_bias_out, args->num_blocks, args->H_s, args->L,
        args->extra_attn_bias, args->extra_bias_is_bf16,
        args->seq_mask_u8, args->pair_mask_2d_u8, eff_mask_bias, s);
  }
  if (!has_extras) {
    for (uint32_t b = 0u; b < args->num_blocks; ++b) {
      const int32_t rc = pf_diff_bf16_bias_to_e4m3_launch(
          static_cast<const uint8_t*>(args->packed_bias_in) + static_cast<uint64_t>(b) * blk_elems * 2ULL,
          static_cast<uint8_t*>(args->all_pair_bias_out) + static_cast<uint64_t>(b) * blk_elems,
          args->scales_out + static_cast<uint64_t>(b) * args->H_s,
          args->H_s, L2, s);
      if (rc != AFM_PF_OK) return rc;
    }
    return AFM_PF_OK;
  }
  if (!args->bf16_scratch || args->bf16_scratch_bytes < blk_elems * 2ULL) {
    return AFM_PF_ERR_OOM;
  }
  for (uint32_t b = 0u; b < args->num_blocks; ++b) {
    if (cudaMemcpyAsync(
            args->bf16_scratch,
            static_cast<const uint8_t*>(args->packed_bias_in) + static_cast<uint64_t>(b) * blk_elems * 2ULL,
            static_cast<size_t>(blk_elems * 2ULL),
            cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
    int32_t rc = pf_diff_fold_extra_and_mask_bf16_launch(
        args->bf16_scratch, 1u, args->H_s, args->L,
        args->extra_attn_bias, args->extra_bias_is_bf16,
        args->seq_mask_u8, args->pair_mask_2d_u8, eff_mask_bias, s);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_diff_bf16_bias_to_e4m3_launch(
        args->bf16_scratch,
        static_cast<uint8_t*>(args->all_pair_bias_out) + static_cast<uint64_t>(b) * blk_elems,
        args->scales_out + static_cast<uint64_t>(b) * args->H_s,
        args->H_s, L2, s);
    if (rc != AFM_PF_OK) return rc;
  }
  return AFM_PF_OK;
#endif
}

int32_t pf_kabsch_align_fwd(
    const AfmPfKabschAlignArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfKabschAlignArgs) ||
      args->flags != 0u || args->_pad0 != 0u ||
      !is_zero_u64_array(args->reserved, 2)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!is_valid_arch(args->arch_id)) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if (args->B == 0u || args->B > AFM_PF_MAX_BATCH || args->N == 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!args->x_src || !args->x_tgt || !args->x_aligned) return AFM_PF_ERR_INVALID_ARG;
#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  return pf_kabsch_align_fwd_launch(
      args->x_src, args->x_tgt, args->weights, args->x_aligned,
      args->B, args->N, static_cast<cudaStream_t>(stream));
#endif
}

int32_t pf_diff_edm_step_update(
    const AfmPfDiffEdmStepArgs* args, void* stream) noexcept {
  if (!args || (args->struct_bytes != sizeof(AfmPfDiffEdmStepArgs) &&
                args->struct_bytes != sizeof(AfmPfDiffEdmStepArgsV2)) ||
      !is_zero_u64_array(args->reserved, 2)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const AfmPfDiffEdmStepArgsV2* v2 =
      (args->struct_bytes == sizeof(AfmPfDiffEdmStepArgsV2))
          ? reinterpret_cast<const AfmPfDiffEdmStepArgsV2*>(args)
          : nullptr;
  if (v2) {
    if (v2->_pad_v2 != 0u || v2->reserved_v2 != 0ULL ||
        v2->gamma_policy > AFM_EDM_GAMMA_NEXT ||
        !(std::isfinite(v2->gamma0) && v2->gamma0 >= 0.0f) ||
        !(std::isfinite(v2->gamma_min) && v2->gamma_min >= 0.0f)) {
      return AFM_PF_ERR_INVALID_ARG;
    }
  }
  if (!is_valid_arch(args->arch_id)) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if (args->phase > 2u || args->advance_step_idx > 1u) return AFM_PF_ERR_INVALID_ARG;
  if (!args->sigmas || !args->x_out) return AFM_PF_ERR_INVALID_ARG;
  if (args->phase == 0u && !args->x_a) return AFM_PF_ERR_INVALID_ARG;
  if (args->phase == 1u && (!args->x_a || !args->x_b)) return AFM_PF_ERR_INVALID_ARG;
  if (args->phase != 2u && args->num_steps == 0u) return AFM_PF_ERR_INVALID_ARG;
  if (args->advance_step_idx != 0u && (!args->step_idx_ptr || args->num_steps == 0u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  auto s = static_cast<cudaStream_t>(stream);
  PfDiffEdmStepParams p{};
  p.num_elems = args->num_elems;
  p.num_steps = args->num_steps;
  p.phase = args->phase;
  p.step_idx_imm = args->step_idx_imm;
  p.seed_k0 = args->seed_k0;
  p.seed_k1 = args->seed_k1;
  p.step_scale = args->step_scale;
  p.noise_scale = args->noise_scale;
  p.step_scale_ptr = args->step_scale_ptr;
  p.noise_scale_ptr = args->noise_scale_ptr;
  p.step_idx_ptr = args->step_idx_ptr;
  p.sigmas = args->sigmas;
  p.gammas = args->gammas;
  if (v2) {
    p.noise = v2->noise;
    p.gamma0 = v2->gamma0;
    p.gamma_min = v2->gamma_min;
    p.gamma_policy = v2->gamma_policy;
  }
  const int32_t rc = pf_diff_edm_step_update_launch(
      p, args->x_a, args->x_b, args->x_out, args->t_hat_out, s);
  if (rc != AFM_PF_OK) return rc;
  if (args->advance_step_idx != 0u) {
    return pf_diff_step_idx_advance_launch(args->step_idx_ptr, args->num_steps, s);
  }
  return AFM_PF_OK;
#endif
}

__attribute__((weak)) int32_t pf_diff_edm_pre_v2_backend(
    const AfmPfDiffEdmPreV2Args* args, void* stream) noexcept {
  (void)args;
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED;
}

__attribute__((weak)) int32_t pf_trimul_fwd_ctr_only_from_ab_backend(
    uint32_t L, uint32_t C_mid, uint8_t outgoing, uint32_t np,
    const void* a_cll_in, const void* b_cll_in, void* ctr_out_cll,
    void* cublas_ws, uint64_t cublas_ws_bytes, int dev, void* stream) noexcept {
  (void)L; (void)C_mid; (void)outgoing; (void)np;
  (void)a_cll_in; (void)b_cll_in; (void)ctr_out_cll;
  (void)cublas_ws; (void)cublas_ws_bytes; (void)dev; (void)stream;
  return AFM_PF_ERR_UNSUPPORTED;
}

__attribute__((weak)) int32_t pf_seam_tmin_k3_to_pt_backend(
    const PfSeamTmInPtArgs& args, int dev, void* stream) noexcept {
  (void)args; (void)dev; (void)stream;
  return AFM_PF_ERR_UNSUPPORTED;
}

int32_t pf_diff_edm_pre_v2(
    const AfmPfDiffEdmPreV2Args* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfDiffEdmPreV2Args) ||
      !is_zero_u64_array(args->reserved, 2) ||
      (args->flags & ~AFM_EDM_PRE_VALID_MASK) != 0u ||
      args->gamma_policy > AFM_EDM_GAMMA_NEXT ||
      !(std::isfinite(args->noise_scale) && args->noise_scale >= 0.0f) ||
      !(std::isfinite(args->gamma0) && args->gamma0 >= 0.0f) ||
      !(std::isfinite(args->gamma_min) && args->gamma_min >= 0.0f) ||
      !(std::isfinite(args->sigma_data) && args->sigma_data >= 0.0f)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!is_valid_arch(args->arch_id)) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if (!args->sigmas || !args->x_in || !args->x_aug_out || args->num_steps == 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const bool do_center = (args->flags & AFM_EDM_PRE_CENTER) != 0u;
  const bool scale_cin = (args->flags & AFM_EDM_PRE_SCALE_C_IN) != 0u;
  const bool has_se3 = do_center || (args->aug_rot != nullptr) || (args->aug_trans != nullptr);
  if (has_se3) {
    if (args->B == 0u || args->B > AFM_PF_MAX_BATCH || args->N_atoms == 0u) {
      return AFM_PF_ERR_INVALID_ARG;
    }
    uint64_t expected_elems = 0ULL;
    if (!mul3(args->B, args->N_atoms, 3ULL, &expected_elems) || args->num_elems != expected_elems) {
      return AFM_PF_ERR_INVALID_ARG;
    }
  }
  if (scale_cin && !args->x_noisy_in_out) return AFM_PF_ERR_INVALID_ARG;
#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  if (has_se3 || scale_cin) {
    return pf_diff_edm_pre_v2_backend(args, stream);
  }
  auto s = static_cast<cudaStream_t>(stream);
  PfDiffEdmStepParams p{};
  p.num_elems = args->num_elems;
  p.num_steps = args->num_steps;
  p.phase = 0u;  // AFM_DIFF_EDM_PRE_NOISE
  p.step_idx_imm = args->step_idx_imm;
  p.seed_k0 = args->seed_k0;
  p.seed_k1 = args->seed_k1;
  p.noise_scale = args->noise_scale;
  p.step_idx_ptr = args->step_idx_ptr;
  p.sigmas = args->sigmas;
  p.gammas = args->gammas;
  p.noise = args->noise;
  p.gamma0 = args->gamma0;
  p.gamma_min = args->gamma_min;
  p.gamma_policy = args->gamma_policy;
  const int32_t rc = pf_diff_edm_step_update_launch(
      p, args->x_in, nullptr, args->x_aug_out, args->t_hat_out, s);
  if (rc != AFM_PF_OK) return rc;
  if (args->x_noisy_in_out && args->x_noisy_in_out != args->x_aug_out && args->num_elems > 0ULL) {
    if (cudaMemcpyAsync(
            args->x_noisy_in_out, args->x_aug_out,
            static_cast<size_t>(args->num_elems * sizeof(float)),
            cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
  }
  return AFM_PF_OK;
#endif
}

int32_t pf_diff_edm_post_v2(
    const AfmPfDiffEdmPostV2Args* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfDiffEdmPostV2Args) ||
      !is_zero_u64_array(args->reserved, 2) ||
      (args->flags & ~AFM_EDM_POST_VALID_MASK) != 0u ||
      args->advance_step_idx > 1u ||
      args->gamma_policy > AFM_EDM_GAMMA_NEXT ||
      !std::isfinite(args->step_scale) ||
      !(std::isfinite(args->gamma0) && args->gamma0 >= 0.0f) ||
      !(std::isfinite(args->gamma_min) && args->gamma_min >= 0.0f)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!is_valid_arch(args->arch_id)) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if (!args->sigmas || !args->x_aug || !args->x_denoised || !args->x_out || args->num_steps == 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->advance_step_idx != 0u && !args->step_idx_ptr) return AFM_PF_ERR_INVALID_ARG;
  const bool do_kabsch = (args->flags & AFM_EDM_POST_KABSCH) != 0u;
  if (do_kabsch) {
    if (args->B == 0u || args->B > AFM_PF_MAX_BATCH || args->N_atoms == 0u || !args->x_aligned_ws) {
      return AFM_PF_ERR_INVALID_ARG;
    }
    uint64_t expected_elems = 0ULL;
    if (!mul3(args->B, args->N_atoms, 3ULL, &expected_elems) || args->num_elems != expected_elems) {
      return AFM_PF_ERR_INVALID_ARG;
    }
  }
#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  auto s = static_cast<cudaStream_t>(stream);
  const float* x_d_eff = args->x_denoised;
  if (do_kabsch && args->num_elems > 0ULL) {
    const int32_t krc = pf_kabsch_align_fwd_launch(
        args->x_denoised, args->x_aug, args->align_weights, args->x_aligned_ws,
        args->B, args->N_atoms, s);
    if (krc != AFM_PF_OK) return krc;
    x_d_eff = args->x_aligned_ws;
  }
  PfDiffEdmStepParams p{};
  p.num_elems = args->num_elems;
  p.num_steps = args->num_steps;
  p.phase = 1u;  // AFM_DIFF_EDM_POST_EULER
  p.step_idx_imm = args->step_idx_imm;
  p.step_scale = args->step_scale;
  p.step_idx_ptr = args->step_idx_ptr;
  p.sigmas = args->sigmas;
  p.gammas = args->gammas;
  p.gamma0 = args->gamma0;
  p.gamma_min = args->gamma_min;
  p.gamma_policy = args->gamma_policy;
  const int32_t rc = pf_diff_edm_step_update_launch(
      p, args->x_aug, x_d_eff, args->x_out, args->t_hat_out, s);
  if (rc != AFM_PF_OK) return rc;
  if (args->advance_step_idx != 0u) {
    return pf_diff_step_idx_advance_launch(args->step_idx_ptr, args->num_steps, s);
  }
  return AFM_PF_OK;
#endif
}

__attribute__((weak)) int32_t pf_atom_transformer_fwd_backend(
    const AfmPfAtomTransformerFwdArgs* args, void* stream) noexcept {
  (void)args;
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED;
}

__attribute__((weak)) int32_t pf_atom_swa_transformer_fwd_backend(
    const AfmPfAtomSwaFwdArgs* args, void* stream) noexcept {
  (void)args;
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED;
}

__attribute__((weak)) int32_t pf_atom_fwd_v2_backend(
    const AfmPfAtomCallV2* call, void* stream) noexcept {
  (void)call;
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED;
}

int32_t pf_atom_transformer_fwd(
    const AfmPfAtomTransformerFwdArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfAtomTransformerFwdArgs) ||
      (args->reserved[0] & ~AFM_PF_ATOM_EXT_VALID_MASK) != 0ULL ||
      args->reserved[1] != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!is_valid_arch(args->arch_id)) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if ((args->op_flags & ~AFM_PF_OP_VALID_MASK) != 0ULL) return AFM_PF_ERR_INVALID_ARG;
  if ((args->op_flags & AFM_PF_OP_ATOM_KV_CHAINED) != 0ULL &&
      (args->op_flags & AFM_PF_OP_ATOM_KV_PARALLEL) != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->num_blocks == 0u || args->num_blocks > AFM_PF_MAX_BLOCKS ||
      args->B == 0u || args->B > AFM_PF_MAX_BATCH ||
      args->N_atoms == 0u || args->H == 0u || args->D == 0u || args->D > 64u ||
      args->C_atom != args->H * args->D || args->F_atom == 0u ||
      args->norm_kind > AFM_PF_NORM_IDENTITY || args->clamp_k_window > 1u ||
      args->share_4win > 2u || args->cond_broadcast_b > 1u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(std::isfinite(args->eps_a) && args->eps_a > 0.0f) ||
      !(std::isfinite(args->eps_s) && args->eps_s > 0.0f)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!args->a_in || !args->s_cond || !args->slab || !args->a_out ||
      !args->scratch || !args->cublas_ws) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(args->slab, AFM_PF_ALIGN) ||
      !ptr_aligned(args->scratch, AFM_PF_ALIGN) ||
      !ptr_aligned(args->cublas_ws, AFM_PF_ALIGN)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->cublas_ws_bytes < AFM_PF_CUBLAS_WS_BYTES) return AFM_PF_ERR_OOM;
  return pf_atom_transformer_fwd_backend(args, stream);
}

int32_t pf_atom_swa_transformer_fwd(
    const AfmPfAtomSwaFwdArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfAtomSwaFwdArgs) ||
      args->_pad0 != 0u ||
      args->_pad1[0] > AFM_PF_ROPE_DTYPE_BF16 ||
      args->_pad1[1] > AFM_PF_ROPE_LAYOUT_INTERLEAVED ||
      (args->reserved[0] & ~AFM_PF_SWA_EXT_VALID_MASK) != 0ULL ||
      args->reserved[1] != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (afm_pf_swa_get_zero_invalid_q(args) && afm_pf_swa_get_zero_invalid_attn_only(args)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!is_valid_arch(args->arch_id)) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if ((args->op_flags & ~AFM_PF_OP_VALID_MASK) != 0ULL) return AFM_PF_ERR_INVALID_ARG;
  if (args->num_blocks == 0u || args->num_blocks > AFM_PF_MAX_BLOCKS ||
      args->B == 0u || args->B > AFM_PF_MAX_BATCH ||
      args->N_atoms == 0u || args->H == 0u || args->D == 0u || args->D > 64u ||
      args->C_atom != args->H * args->D || args->F_atom == 0u ||
      args->mod_is_precomputed > 1u || args->cond_broadcast_b > 1u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(std::isfinite(args->eps_a) && args->eps_a > 0.0f) ||
      !(std::isfinite(args->eps_qk) && args->eps_qk > 0.0f)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!args->a_in || !args->c_cond_or_mod || !args->slab || !args->a_out ||
      !args->scratch || !args->cublas_ws) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(args->slab, AFM_PF_ALIGN) ||
      !ptr_aligned(args->scratch, AFM_PF_ALIGN) ||
      !ptr_aligned(args->cublas_ws, AFM_PF_ALIGN)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->cublas_ws_bytes < AFM_PF_CUBLAS_WS_BYTES) return AFM_PF_ERR_OOM;
  return pf_atom_swa_transformer_fwd_backend(args, stream);
}

// ---------------------------------------------------------------------------
// Wave 12 C-ABI v2.3 Additive Entrypoints
// ---------------------------------------------------------------------------

namespace {

struct PfBiasProjHeaderV2 {
  uint32_t magic;
  uint32_t version;
  uint32_t arch_id;
  uint32_t num_blocks;
  uint32_t C_z;
  uint32_t H_s;
  uint32_t flags;
  uint32_t norm_kind;
  float eps_z;
  uint32_t _pad0;
  uint64_t block_stride;
  uint64_t projection_bytes;
  uint64_t generation;
  uint64_t reserved[24];
};
static_assert(sizeof(PfBiasProjHeaderV2) == AFM_PF_ALIGN, "PfBiasProjHeaderV2 must be 256 bytes");

struct PfBiasProjOffsetsV2 {
  uint64_t ln_z_s = kPfNoOffset;
  uint64_t ln_z_b = kPfNoOffset;
  uint64_t z_proj_w = kPfNoOffset;
  uint64_t z_proj_b = kPfNoOffset;
  uint64_t block_stride = 0ULL;
  uint64_t projection_bytes = 0ULL;
};

int32_t pf_compute_bias_proj_layout_v2(
    const AfmPfBiasProjectionV2* desc, PfBiasProjOffsetsV2* out) noexcept {
  if (!desc || !out) return AFM_PF_ERR_INVALID_ARG;
  *out = PfBiasProjOffsetsV2{};
  if (desc->struct_bytes != sizeof(AfmPfBiasProjectionV2) ||
      desc->version != AFM_PF_EXT_V2 ||
      desc->reserved0 != 0u || !is_zero_u64_array(desc->reserved, 3)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!is_valid_arch(desc->arch_id)) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if (desc->num_blocks == 0u || desc->num_blocks > AFM_PF_MAX_BLOCKS ||
      desc->C_z == 0u || desc->H_s == 0u || desc->H_s > 64u ||
      (desc->flags & ~AFM_PF_ZP_VALID_MASK) != 0u ||
      desc->norm_kind > AFM_PF_NORM_IDENTITY ||
      !(std::isfinite(desc->eps_z) && desc->eps_z > 0.0f)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  CheckedOffset cur(0);
  const uint64_t cz = desc->C_z;
  const uint64_t hs = desc->H_s;
  const bool has_s = (desc->flags & AFM_PF_ZP_SCALE) != 0u;
  const bool has_b = (desc->flags & AFM_PF_ZP_OFFSET) != 0u;
  const bool has_pb = (desc->flags & AFM_PF_ZP_PROJ_BIAS) != 0u;
  uint64_t w_bytes = 0ULL;
  if (!mul3(hs, cz, 2ULL, &w_bytes)) return AFM_PF_ERR_OVERFLOW;
  if (!checked_alloc_field(cur, has_s ? cz * 4ULL : 0ULL, &out->ln_z_s) ||
      !checked_alloc_field(cur, has_b ? cz * 4ULL : 0ULL, &out->ln_z_b) ||
      !checked_alloc_field(cur, w_bytes, &out->z_proj_w) ||
      !checked_alloc_field(cur, has_pb ? hs * 4ULL : 0ULL, &out->z_proj_b)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  cur = cur.align_up(AFM_PF_ALIGN);
  if (!cur.ok() || cur.value() == 0ULL) return AFM_PF_ERR_OVERFLOW;
  out->block_stride = cur.value();
  uint64_t body = 0ULL, total = 0ULL;
  if (!CheckedOffset::checked_mul(out->block_stride, desc->num_blocks, &body) ||
      !CheckedOffset::checked_add(AFM_PF_ALIGN, body, &total) ||
      !align256_checked(total, &total)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  out->projection_bytes = total;
  return AFM_PF_OK;
}

}  // namespace

uint64_t pf_capabilities_v2() noexcept {
  uint64_t caps = AFM_PF_CAP_BIAS_PROJ_V2 | AFM_PF_CAP_ATOM_V2 |
                  AFM_PF_CAP_ATOM_SWA_V2 | AFM_PF_CAP_COND_TRANS_F32 |
                  AFM_PF_CAP_DOUBLE_GATE_MX | AFM_PF_CAP_EXTRA_SINGLE_BIAS;
#if AFM_PF_HAS_CUDA
  caps |= AFM_PF_CAP_GRAD_PAIRFORMER_SEG_V1 | AFM_PF_CAP_GRAD_MSA_V1 |
          AFM_PF_CAP_GRAD_DIFF_V1 | AFM_PF_CAP_GRAD_ATOM_WINDOW_V1 |
          AFM_PF_CAP_GRAD_ATOM_SWA_V1 | AFM_W8_CAP_BIT_INT8_G128 |
          AFM_W8_CAP_BIT_E4M3_G32;
#endif
  return caps;
}

int32_t pf_bias_projection_bytes_v2(
    const AfmPfBiasProjectionV2* desc,
    uint64_t* block_stride,
    uint64_t* projection_bytes) noexcept {
  if (!block_stride || !projection_bytes) return AFM_PF_ERR_INVALID_ARG;
  PfBiasProjOffsetsV2 lay{};
  const int32_t rc = pf_compute_bias_proj_layout_v2(desc, &lay);
  if (rc != AFM_PF_OK) return rc;
  *block_stride = lay.block_stride;
  *projection_bytes = lay.projection_bytes;
  return AFM_PF_OK;
}

int32_t pf_bias_projection_pack_v2(
    const AfmPfBiasProjPackArgsV2* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfBiasProjPackArgsV2) ||
      args->reserved != 0ULL || !args->desc) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  PfBiasProjOffsetsV2 lay{};
  const int32_t rc = pf_compute_bias_proj_layout_v2(args->desc, &lay);
  if (rc != AFM_PF_OK) return rc;
  const AfmPfBiasProjectionV2& d = *args->desc;
  if (args->blk_idx >= d.num_blocks) return AFM_PF_ERR_INVALID_ARG;
  if (!ptr_aligned(args->out_slab, AFM_PF_ALIGN)) return AFM_PF_ERR_INVALID_ARG;
  if (args->out_slab_bytes < lay.projection_bytes) return AFM_PF_ERR_OOM;
  if (!args->z_proj_w) return AFM_PF_ERR_INVALID_ARG;
  if ((d.flags & AFM_PF_ZP_SCALE) && !args->ln_z_s) return AFM_PF_ERR_INVALID_ARG;
  if ((d.flags & AFM_PF_ZP_OFFSET) && !args->ln_z_b) return AFM_PF_ERR_INVALID_ARG;
  if ((d.flags & AFM_PF_ZP_PROJ_BIAS) && !args->z_proj_b) return AFM_PF_ERR_INVALID_ARG;
#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  auto s = static_cast<cudaStream_t>(stream);
  auto* slab = static_cast<uint8_t*>(args->out_slab);
  if (args->blk_idx == 0u) {
    PfBiasProjHeaderV2 hdr{};
    hdr.magic = AFM_PF_ZP_MAGIC;
    hdr.version = AFM_PF_EXT_V2;
    hdr.arch_id = d.arch_id;
    hdr.num_blocks = d.num_blocks;
    hdr.C_z = d.C_z;
    hdr.H_s = d.H_s;
    hdr.flags = d.flags;
    hdr.norm_kind = d.norm_kind;
    hdr.eps_z = d.eps_z;
    hdr.block_stride = lay.block_stride;
    hdr.projection_bytes = lay.projection_bytes;
    hdr.generation = d.generation;
    if (pf_write_slab_header_async(slab, &hdr, sizeof(hdr), s) != AFM_PF_OK) {
      return AFM_PF_ERR_CUDA;
    }
  }
  const uint64_t base = AFM_PF_ALIGN + static_cast<uint64_t>(args->blk_idx) * lay.block_stride;
  if (cudaMemsetAsync(slab + base, 0, static_cast<size_t>(lay.block_stride), s) != cudaSuccess) {
    return AFM_PF_ERR_CUDA;
  }
  auto cpy = [&](uint64_t rel, const void* src, uint64_t bytes) -> bool {
    if (rel == kPfNoOffset || !src || bytes == 0ULL) return true;
    return cudaMemcpyAsync(slab + base + rel, src, static_cast<size_t>(bytes),
                           cudaMemcpyDeviceToDevice, s) == cudaSuccess;
  };
  if (!cpy(lay.ln_z_s, args->ln_z_s, static_cast<uint64_t>(d.C_z) * 4ULL) ||
      !cpy(lay.ln_z_b, args->ln_z_b, static_cast<uint64_t>(d.C_z) * 4ULL) ||
      !cpy(lay.z_proj_w, args->z_proj_w, static_cast<uint64_t>(d.H_s) * d.C_z * 2ULL) ||
      !cpy(lay.z_proj_b, args->z_proj_b, static_cast<uint64_t>(d.H_s) * 4ULL)) {
    return AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
#endif
}

int32_t pf_diff_precompute_biases_v2(
    const AfmPfBiasProjectionV2* desc,
    const AfmPfDiffPrecomputeBiasArgs* args,
    void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfDiffPrecomputeBiasArgs)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->src_layout_mode != 0u) {
    return pf_diff_precompute_biases(args, stream);
  }
  PfBiasProjOffsetsV2 lay{};
  const int32_t rc = pf_compute_bias_proj_layout_v2(desc, &lay);
  if (rc != AFM_PF_OK) return rc;
  if (!ptr_aligned(desc->projection, AFM_PF_ALIGN)) return AFM_PF_ERR_INVALID_ARG;
  if (desc->projection_bytes < lay.projection_bytes) return AFM_PF_ERR_OOM;
  if (desc->block_stride != lay.block_stride) return AFM_PF_ERR_INVALID_ARG;
  if (args->num_blocks != desc->num_blocks || args->C_z != desc->C_z ||
      args->H_s != desc->H_s || args->arch_id != desc->arch_id) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const auto* base = static_cast<const uint8_t*>(desc->projection);
  const float* ln_s_ptrs[AFM_PF_MAX_BLOCKS]{};
  const float* ln_b_ptrs[AFM_PF_MAX_BLOCKS]{};
  const void* w_ptrs[AFM_PF_MAX_BLOCKS]{};
  const float* b_ptrs[AFM_PF_MAX_BLOCKS]{};
  for (uint32_t b = 0u; b < desc->num_blocks; ++b) {
    const uint8_t* bp = base + AFM_PF_ALIGN + static_cast<uint64_t>(b) * lay.block_stride;
    ln_s_ptrs[b] = pf_off_ptr<float>(bp, lay.ln_z_s);
    ln_b_ptrs[b] = pf_off_ptr<float>(bp, lay.ln_z_b);
    w_ptrs[b] = pf_off_ptr(bp, lay.z_proj_w);
    b_ptrs[b] = pf_off_ptr<float>(bp, lay.z_proj_b);
  }
  AfmPfDiffPrecomputeBiasArgs patched = *args;
  patched.norm_z_kind = static_cast<uint8_t>(desc->norm_kind);
  patched.norm_z_scale = (desc->flags & AFM_PF_ZP_SCALE) ? 1u : 0u;
  patched.norm_z_offset = (desc->flags & AFM_PF_ZP_OFFSET) ? 1u : 0u;
  patched.eps_z = desc->eps_z;
  patched.ln_z_s_ptrs = (desc->flags & AFM_PF_ZP_SCALE) ? ln_s_ptrs : nullptr;
  patched.ln_z_b_ptrs = (desc->flags & AFM_PF_ZP_OFFSET) ? ln_b_ptrs : nullptr;
  patched.z_proj_w_ptrs = w_ptrs;
  patched.z_proj_b_ptrs = (desc->flags & AFM_PF_ZP_PROJ_BIAS) ? b_ptrs : nullptr;
  return pf_diff_precompute_biases(&patched, stream);
}

int32_t pf_boltzgen_cond_trans_f32_query_sizes(
    const AfmPfBoltzGenCondTransConfig& cfg, AfmPfBoltzGenSizes* out_sizes) noexcept {
  if (!out_sizes) return AFM_PF_ERR_INVALID_ARG;
  *out_sizes = AfmPfBoltzGenSizes{};
  out_sizes->struct_bytes = sizeof(AfmPfBoltzGenSizes);
  if (cfg.struct_bytes != sizeof(AfmPfBoltzGenCondTransConfig)) {
    return (out_sizes->status = AFM_PF_ERR_INVALID_ARG);
  }
  if (!is_valid_arch(cfg.arch_id)) return (out_sizes->status = AFM_PF_ERR_UNSUPPORTED_ARCH);
  if (cfg.num_tokens == 0ULL || cfg.C_a == 0u || cfg.H == 0u ||
      cfg._pad[0] != 0u || cfg._pad[1] != 0u || cfg._pad[2] != 0u ||
      cfg._pad1 != 0u || !is_zero_u64_array(cfg.reserved, 2) ||
      !(std::isfinite(cfg.eps_a) && cfg.eps_a > 0.0f) ||
      !(std::isfinite(cfg.eps_s) && cfg.eps_s > 0.0f) ||
      !(std::isfinite(cfg.eps_post) && cfg.eps_post > 0.0f)) {
    return (out_sizes->status = AFM_PF_ERR_INVALID_ARG);
  }
  out_sizes->scratch_bytes =
      pf_boltzgen_cond_trans_f32_scratch_bytes(cfg.num_tokens, cfg.C_a, cfg.C_cond, cfg.H);
  out_sizes->cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
  out_sizes->status = AFM_PF_OK;
  return AFM_PF_OK;
}

int32_t pf_boltzgen_cond_trans_f32_fwd(
    const AfmPfBoltzGenCondTransArgs* args, void* stream) noexcept {
  if (!args || args->struct_bytes != sizeof(AfmPfBoltzGenCondTransArgs) ||
      args->_pad0 != 0u || !is_zero_u64_array(args->reserved, 2)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  AfmPfBoltzGenSizes sz{};
  const int32_t st = pf_boltzgen_cond_trans_f32_query_sizes(args->cfg, &sz);
  if (st != AFM_PF_OK) return st;
  if (!args->a_in || !args->s_cond || !args->a_out) return AFM_PF_ERR_INVALID_ARG;
  if (args->scratch_bytes < sz.scratch_bytes || args->cublas_ws_bytes < sz.cublas_ws_bytes) {
    return AFM_PF_ERR_OOM;
  }
#if !AFM_PF_HAS_CUDA
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  PfBoltzGenCondTransParams p{};
  p.num_tokens = args->cfg.num_tokens;
  p.C_a = args->cfg.C_a;
  p.C_cond = args->cfg.C_cond;
  p.H = args->cfg.H;
  p.has_post_ln = args->cfg.has_post_ln;
  p.eps_a = args->cfg.eps_a;
  p.eps_s = args->cfg.eps_s;
  p.eps_post = args->cfg.eps_post;
  p.adaln_s_ln_s = args->adaln_s_ln_s;
  p.w_adaln_sb = args->w_adaln_sb;
  p.adaln_scale_w = args->adaln_scale_w;
  p.adaln_scale_b = args->adaln_scale_b;
  p.adaln_bias_w = args->adaln_bias_w;
  p.w_ugv = args->w_ugv;
  p.w_swish = args->w_swish;
  p.w_ab = args->w_ab;
  p.w_ba = args->w_ba;
  p.og_w = args->og_w;
  p.og_b = args->og_b;
  p.post_ln_s = args->post_ln_s;
  p.post_ln_b = args->post_ln_b;
  return pf_boltzgen_cond_trans_f32_fwd_launch(
      p, args->a_in, args->s_cond, args->res_in, args->a_out,
      args->scratch, args->scratch_bytes, args->cublas_ws, args->cublas_ws_bytes,
      current_dev(), static_cast<cudaStream_t>(stream));
#endif
}

int32_t pf_atom_query_v2(
    const AfmPfAtomSpecV2* spec, AfmPfAtomLayoutV2* out_layout) noexcept {
  if (!spec || !out_layout) return AFM_PF_ERR_INVALID_ARG;
  *out_layout = AfmPfAtomLayoutV2{};
  out_layout->struct_bytes = sizeof(AfmPfAtomLayoutV2);
  out_layout->version = AFM_PF_EXT_V2;
  for (uint32_t i = 0u; i < 40u; ++i) out_layout->off[i] = kPfNoOffset;
  if (spec->struct_bytes != sizeof(AfmPfAtomSpecV2) || spec->version != AFM_PF_EXT_V2) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!is_valid_arch(spec->arch_id)) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if (spec->kind != AFM_PF_ATOM_WINDOW && spec->kind != AFM_PF_ATOM_SWA) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (spec->B == 0u || spec->B > AFM_PF_MAX_BATCH || spec->N == 0u ||
      spec->T == 0u || spec->T > AFM_PF_MAX_BLOCKS ||
      spec->H == 0u || spec->D == 0u || spec->D > 64u ||
      static_cast<uint64_t>(spec->H) * spec->D != spec->C ||
      spec->S == 0u || spec->F == 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t f = spec->op_flags;
  const uint32_t io = spec->io_flags;
  if ((f & ~AFM_PF_OP_VALID_MASK) != 0ULL || (io & ~AFM_ATOM_IO_VALID_MASK) != 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if ((io & AFM_ATOM_IO_ZERO_ATTN_ONLY) != 0u &&
      (spec->kind != AFM_PF_ATOM_SWA || (io & AFM_ATOM_IO_ZERO_QUERY) != 0u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if ((f & (AFM_PF_OP_SINGLE_SEQ_FP32 | AFM_PF_OP_SINGLE_TRANS_FP32)) != 0ULL) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (spec->rope_width != 0u && spec->rope_width != spec->D &&
      !((spec->D & 1u) == 0u && spec->rope_width == (spec->D >> 1))) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const bool is_swa = (spec->kind == AFM_PF_ATOM_SWA);
  const bool kv_chained = (f & AFM_PF_OP_ATOM_KV_CHAINED) != 0ULL;
  const bool kv_parallel = (f & AFM_PF_OP_ATOM_KV_PARALLEL) != 0ULL;
  if (kv_chained && kv_parallel) return AFM_PF_ERR_INVALID_ARG;
  const bool is_dg = (f & AFM_PF_OP_BOLTZGEN_DOUBLE_GATE) != 0ULL;
  const bool has_post_ln = (f & AFM_PF_OP_DIFF_POST_LNORM) != 0ULL;
  const bool has_qk_norm = (f & AFM_PF_OP_DIFF_QK_NORM) != 0ULL;
  const bool has_q_b = (f & AFM_PF_OP_SINGLE_Q_BIAS) != 0ULL;
  const bool has_go_b = (f & AFM_PF_OP_SINGLE_GO_BIAS) != 0ULL;
  const bool has_k_b = (io & AFM_ATOM_IO_HAS_K_BIAS) != 0u;
  const bool has_v_b = (io & AFM_ATOM_IO_HAS_V_BIAS) != 0u;
  const bool has_gate = is_swa ? ((io & AFM_ATOM_IO_HAS_GATE) != 0u) : true;
  const bool raw_mod = is_swa && ((io & AFM_ATOM_IO_MOD_PRECOMP) == 0u);
  const bool has_mod_b = raw_mod && ((io & AFM_ATOM_IO_HAS_MOD_BIAS) != 0u);
  const bool has_ffn_down_b = (io & AFM_ATOM_IO_FFN_DOWN_BIAS) != 0u;
  const bool comp_hbm = (f & AFM_PF_OP_COMP_HBM_STORAGE) != 0ULL;
  if (is_swa && (kv_chained || kv_parallel || is_dg || has_post_ln)) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  if (!is_swa && comp_hbm && spec->D == 36u) {
    return AFM_PF_ERR_UNSUPPORTED;
  }

  const uint64_t C = spec->C;
  const uint64_t S = spec->S;
  const uint64_t F = spec->F;
  const uint64_t D = spec->D;
  const uint64_t HD = static_cast<uint64_t>(spec->H) * D;
  const uint64_t qkv_mult = has_gate ? 4ULL : 3ULL;
  const uint64_t ffn_mult = is_dg ? 3ULL : 2ULL;
  const bool kv_on = !is_swa && (kv_chained || kv_parallel);

  uint64_t w_qkv_b = 0ULL, w_o_b = 0ULL, cs_b = 0ULL, w_ugv_b = 0ULL, w_down_b = 0ULL, mod_w_b = 0ULL;
  if (!mul4(qkv_mult, HD, C, 2ULL, &w_qkv_b) ||
      !mul3(C, HD, 2ULL, &w_o_b) ||
      !mul3(C, S, 2ULL, &cs_b) ||
      !mul4(ffn_mult, F, C, 2ULL, &w_ugv_b) ||
      !mul3(C, F, 2ULL, &w_down_b) ||
      !mul4(6ULL, C, S, 2ULL, &mod_w_b)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  CheckedOffset cur(0);
  auto alloc_slot = [&](uint32_t idx, uint64_t nbytes) -> bool {
    return checked_alloc_field(cur, nbytes, &out_layout->off[idx]);
  };
  if (!alloc_slot(0u, w_qkv_b) ||
      !alloc_slot(1u, has_q_b ? HD * 4ULL : 0ULL) ||
      !alloc_slot(2u, (is_swa && has_k_b) ? HD * 4ULL : 0ULL) ||
      !alloc_slot(3u, (is_swa && has_v_b) ? HD * 4ULL : 0ULL) ||
      !alloc_slot(4u, (has_gate && has_go_b) ? HD * 4ULL : 0ULL) ||
      !alloc_slot(5u, w_o_b) ||
      !alloc_slot(6u, has_go_b ? C * 4ULL : 0ULL) ||
      !alloc_slot(7u, has_qk_norm ? D * 4ULL : 0ULL) ||
      !alloc_slot(8u, (!is_swa && has_qk_norm) ? D * 4ULL : 0ULL) ||
      !alloc_slot(9u, has_qk_norm ? D * 4ULL : 0ULL) ||
      !alloc_slot(10u, (!is_swa && has_qk_norm) ? D * 4ULL : 0ULL) ||
      !alloc_slot(11u, !is_swa ? S * 4ULL : 0ULL) ||
      !alloc_slot(12u, !is_swa ? cs_b : 0ULL) ||
      !alloc_slot(13u, !is_swa ? C * 4ULL : 0ULL) ||
      !alloc_slot(14u, !is_swa ? cs_b : 0ULL) ||
      !alloc_slot(15u, !is_swa ? cs_b : 0ULL) ||
      !alloc_slot(16u, !is_swa ? C * 4ULL : 0ULL) ||
      !alloc_slot(17u, kv_on ? S * 4ULL : 0ULL) ||
      !alloc_slot(18u, kv_on ? cs_b : 0ULL) ||
      !alloc_slot(19u, kv_on ? C * 4ULL : 0ULL) ||
      !alloc_slot(20u, kv_on ? cs_b : 0ULL) ||
      !alloc_slot(21u, !is_swa ? S * 4ULL : 0ULL) ||
      !alloc_slot(22u, !is_swa ? cs_b : 0ULL) ||
      !alloc_slot(23u, !is_swa ? C * 4ULL : 0ULL) ||
      !alloc_slot(24u, !is_swa ? cs_b : 0ULL) ||
      !alloc_slot(25u, !is_swa ? cs_b : 0ULL) ||
      !alloc_slot(26u, !is_swa ? C * 4ULL : 0ULL) ||
      !alloc_slot(27u, w_ugv_b) ||
      !alloc_slot(28u, w_down_b) ||
      !alloc_slot(29u, (!is_swa && has_post_ln) ? C * 4ULL : 0ULL) ||
      !alloc_slot(30u, (!is_swa && has_post_ln) ? C * 4ULL : 0ULL) ||
      !alloc_slot(31u, raw_mod ? mod_w_b : 0ULL) ||
      !alloc_slot(32u, has_mod_b ? 6ULL * C * 4ULL : 0ULL) ||
      !alloc_slot(33u, has_ffn_down_b ? C * 4ULL : 0ULL)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  cur = cur.align_up(AFM_PF_ALIGN);
  if (!cur.ok() || cur.value() == 0ULL) return AFM_PF_ERR_OVERFLOW;
  out_layout->block_stride = cur.value();
  uint64_t body = 0ULL, slab_b = 0ULL;
  if (!CheckedOffset::checked_mul(out_layout->block_stride, spec->T, &body) ||
      !CheckedOffset::checked_add(AFM_PF_ALIGN, body, &slab_b) ||
      !align256_checked(slab_b, &slab_b)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  out_layout->slab_bytes = slab_b;

  uint64_t R = 0ULL;
  if (!CheckedOffset::checked_mul(spec->B, spec->N, &R)) return AFM_PF_ERR_OVERFLOW;
  const uint64_t U = (io & AFM_ATOM_IO_COND_BCAST) ? static_cast<uint64_t>(spec->N) : R;
  uint64_t X = 0ULL, US = 0ULL, UC = 0ULL, RF = 0ULL;
  if (!mul3(2ULL, R, C, &X) || !align256_checked(X, &X) ||
      !mul3(2ULL, U, S, &US) || !align256_checked(US, &US) ||
      !mul3(4ULL, U, C, &UC) || !align256_checked(UC, &UC) ||
      !mul3(2ULL, R, F, &RF) || !align256_checked(RF, &RF)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  const uint64_t P = (spec->T > 1u) ? X : 0ULL;
  uint64_t static_b = 0ULL, attn_b = 0ULL, ffn_b = 0ULL, total_ws = 0ULL;
  if (is_swa) {
    uint64_t mod_ws = 0ULL, qkv_ws = 0ULL, ff2 = 0ULL;
    if (raw_mod && (!mul3(12ULL, U, C, &mod_ws) || !align256_checked(mod_ws, &mod_ws))) {
      return AFM_PF_ERR_OVERFLOW;
    }
    const uint64_t silu_ws = (raw_mod && (io & AFM_ATOM_IO_MOD_SILU)) ? US : 0ULL;
    if (!CheckedOffset::checked_add(P, X, &static_b) ||
        !CheckedOffset::checked_add(static_b, mod_ws, &static_b) ||
        !CheckedOffset::checked_add(static_b, silu_ws, &static_b) ||
        !mul4(2ULL, R, qkv_mult, HD, &qkv_ws) || !align256_checked(qkv_ws, &qkv_ws) ||
        !CheckedOffset::checked_add(qkv_ws, X, &attn_b) ||
        !mul3(4ULL, R, F, &ff2) || !align256_checked(ff2, &ff2) ||
        !CheckedOffset::checked_add(ff2, RF, &ffn_b)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  } else {
    uint64_t qkv8 = 0ULL, comp_ws = 0ULL, pad36_ws = 0ULL;
    if (!CheckedOffset::checked_add(P, X, &static_b) ||
        !CheckedOffset::checked_add(static_b, US, &static_b) ||
        !CheckedOffset::checked_add(static_b, UC, &static_b) ||
        !mul3(8ULL, R, HD, &qkv8) || !align256_checked(qkv8, &qkv8)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    if (comp_hbm) {
      uint64_t q4 = 0ULL, sc = 0ULL;
      if (!mul3(4ULL, R, HD, &q4) || !align256_checked(q4, &q4) ||
          !CheckedOffset::checked_mul(16ULL, spec->H, &sc) || !align256_checked(sc, &sc) ||
          !CheckedOffset::checked_add(q4, sc, &comp_ws)) {
        return AFM_PF_ERR_OVERFLOW;
      }
    }
    if (spec->D == 36u) {
      uint64_t p8 = 0ULL, p2 = 0ULL;
      if (!mul4(8ULL, R, spec->H, 48ULL, &p8) || !align256_checked(p8, &p8) ||
          !mul4(2ULL, R, spec->H, 48ULL, &p2) || !align256_checked(p2, &p2) ||
          !CheckedOffset::checked_add(p8, p2, &pad36_ws)) {
        return AFM_PF_ERR_OVERFLOW;
      }
    }
    if (!CheckedOffset::checked_add(kv_on ? X : 0ULL, qkv8, &attn_b) ||
        !CheckedOffset::checked_add(attn_b, X, &attn_b) ||
        !CheckedOffset::checked_add(attn_b, comp_ws, &attn_b) ||
        !CheckedOffset::checked_add(attn_b, pad36_ws, &attn_b)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    if (is_dg) {
      const uint64_t r = std::min<uint64_t>(R, 16384ULL);
      uint64_t rc = 0ULL, rs = 0ULL, rf = 0ULL;
      if (!mul3(2ULL, r, C, &rc) || !align256_checked(rc, &rc) ||
          !mul3(2ULL, r, S, &rs) || !align256_checked(rs, &rs) ||
          !mul3(2ULL, r, F, &rf) || !align256_checked(rf, &rf) ||
          !CheckedOffset::checked_add(3ULL * rc, rs, &ffn_b) ||
          !CheckedOffset::checked_add(ffn_b, 4ULL * rf, &ffn_b)) {
        return AFM_PF_ERR_OVERFLOW;
      }
    } else {
      uint64_t ff2 = 0ULL;
      if (!mul3(4ULL, R, F, &ff2) || !align256_checked(ff2, &ff2) ||
          !CheckedOffset::checked_add(ff2, RF, &ffn_b)) {
        return AFM_PF_ERR_OVERFLOW;
      }
    }
  }
  if (!CheckedOffset::checked_add(static_b, std::max(attn_b, ffn_b), &total_ws) ||
      !align256_checked(total_ws, &total_ws)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  out_layout->scratch_bytes = total_ws;
  return AFM_PF_OK;
}

int32_t pf_atom_fwd_v2(const AfmPfAtomCallV2* call, void* stream) noexcept {
  if (!call || call->struct_bytes != sizeof(AfmPfAtomCallV2) || call->version != AFM_PF_EXT_V2) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(std::isfinite(call->eps_a) && call->eps_a > 0.0f) ||
      !(std::isfinite(call->eps_s) && call->eps_s > 0.0f) ||
      !(std::isfinite(call->eps_qk) && call->eps_qk > 0.0f) ||
      !(std::isfinite(call->eps_post) && call->eps_post > 0.0f)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!call->x || !call->cond || !call->slab || !call->out || !call->scratch || !call->cublas_ws) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!ptr_aligned(call->slab, AFM_PF_ALIGN) ||
      !ptr_aligned(call->scratch, AFM_PF_ALIGN) ||
      !ptr_aligned(call->cublas_ws, AFM_PF_ALIGN)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if ((call->rope_cos == nullptr) != (call->rope_sin == nullptr)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  AfmPfAtomLayoutV2 lay{};
  const int32_t qrc = pf_atom_query_v2(&call->spec, &lay);
  if (qrc != AFM_PF_OK) return qrc;
  if (call->nbytes[5] < lay.slab_bytes || call->nbytes[10] < lay.scratch_bytes ||
      call->nbytes[11] < AFM_PF_CUBLAS_WS_BYTES) {
    return AFM_PF_ERR_OOM;
  }
  return pf_atom_fwd_v2_backend(call, stream);
}

}  // namespace ariax_formers::pf
