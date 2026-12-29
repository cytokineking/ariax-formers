// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Engine implementation for the additive frozen-weight all-atom backward C-ABI v1
// (`afm_pf_grad_*`): segmented k-block checkpoint replay for Pairformer, MSAModule,
// DiffusionTransformer, AtomWindowAttn (32x128), and AtomSWA (+/-half_window),
// plus optional zero-overhead LoRA backward hook and diagnostic route counters.
//
// Invariants:
//   - Zero XLA, JAX, PyTorch, or pybind11 headers.
//   - Zero cudaMalloc/cudaFree/sync/getenv in exec paths (100% capture-safe).
//   - Zero floating-point atomics; bitwise-deterministic reduction order.

#include "pf_grad_v1.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "pairformer_engine.hpp"
#include "../kernels/common/msa_diff_atom_bwd.cuh"
#include "../kernels/common/pairformer_bwd.cuh"

#if AFM_PF_BWD_HAS_CUDA
#include <cuda_runtime.h>
#endif

static_assert(std::is_standard_layout_v<AfmBufV1>);
static_assert(std::is_standard_layout_v<AfmPfGradSpecV1>);
static_assert(std::is_standard_layout_v<AfmPfGradSizesV1>);
static_assert(std::is_standard_layout_v<AfmPfLoraAdapterDescV1>);
static_assert(std::is_standard_layout_v<AfmPfGradCallV1>);
static_assert(std::is_standard_layout_v<AfmPfGradRouteStatsV1>);
static_assert(sizeof(AfmBufV1) == 16u && alignof(AfmBufV1) == 8u);
static_assert(sizeof(AfmPfGradSpecV1) == 56u && alignof(AfmPfGradSpecV1) == 8u);
static_assert(sizeof(AfmPfGradSizesV1) == 96u && alignof(AfmPfGradSizesV1) == 8u);
static_assert(sizeof(AfmPfLoraAdapterDescV1) == 80u && alignof(AfmPfLoraAdapterDescV1) == 8u);
static_assert(sizeof(AfmPfGradCallV1) == 208u && alignof(AfmPfGradCallV1) == 8u);
static_assert(sizeof(AfmPfGradRouteStatsV1) == 64u && alignof(AfmPfGradRouteStatsV1) == 8u);

namespace ariax_formers::pf {
namespace {

std::atomic<uint32_t> g_last_grad_kind{0u};

#if AFM_PF_BWD_HAS_CUDA
inline bool grad_ptr_aligned(const void* p, uint64_t align) noexcept {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

inline bool grad_ranges_overlap(
    const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0ULL || bb == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - ab || pb > UINTPTR_MAX - bb) return true;
  return (pa < pb + bb) && (pb < pa + ab);
}

inline float grad_resolve_eps(const AfmPfNormDesc& nd, float fallback) noexcept {
  return (nd.eps_f32 > 0.0f && std::isfinite(nd.eps_f32)) ? nd.eps_f32 : fallback;
}
#endif  // AFM_PF_BWD_HAS_CUDA

inline uint32_t grad_pick_seg_k(uint32_t num_blocks, uint32_t req_k) noexcept {
  uint32_t k = req_k;
  if (k == 0u) {
    k = 1u;
    while (k * k < num_blocks) ++k;
  }
  return (k > num_blocks) ? num_blocks : k;
}

inline bool grad_compute_linear_seg_tape(
    uint32_t num_blocks,
    uint32_t req_k,
    uint64_t slot_bytes,
    uint32_t kind,
    uint32_t tag_a,
    uint32_t tag_b,
    uint32_t* out_n_seg,
    uint32_t* out_k,
    uint64_t* out_tape_bytes,
    uint64_t* out_full_t0_bytes,
    uint64_t* out_hash) noexcept {
  if (num_blocks == 0u || num_blocks > AFM_PF_MAX_BLOCKS || slot_bytes == 0ULL) return false;
  const uint32_t k = grad_pick_seg_k(num_blocks, req_k);
  const uint32_t n_seg = (num_blocks + k - 1u) / k;
  uint64_t b_tot = 0ULL, i_tot = 0ULL, tot = 0ULL, full = 0ULL;
  if (!bwd_detail::chk_mul(slot_bytes, n_seg, &b_tot) ||
      !bwd_detail::chk_mul(slot_bytes, k, &i_tot) ||
      !bwd_detail::chk_add(b_tot, i_tot, &tot) ||
      !bwd_detail::chk_align256(tot, &tot) ||
      !bwd_detail::chk_mul(slot_bytes, num_blocks, &full)) {
    return false;
  }
  uint64_t h = 14695981039346656037ULL;
  h = bwd_detail::fnv1a_step(h, kind);
  h = bwd_detail::fnv1a_step(h, num_blocks);
  h = bwd_detail::fnv1a_step(h, k);
  h = bwd_detail::fnv1a_step(h, slot_bytes);
  h = bwd_detail::fnv1a_step(h, tag_a);
  h = bwd_detail::fnv1a_step(h, tag_b);
  h = bwd_detail::fnv1a_step(h, tot);
  *out_n_seg = n_seg;
  *out_k = k;
  *out_tape_bytes = tot;
  *out_full_t0_bytes = full;
  *out_hash = h;
  return true;
}

inline uint8_t grad_resolve_diff_ffn_mode(
    const AfmPfGradSpecV1& spec, const AfmPfConfig& cfg) noexcept {
  if (spec.ffn_mode != 0u) return static_cast<uint8_t>(spec.ffn_mode);
  if ((cfg.op_flags & AFM_PF_OP_BOLTZGEN_DOUBLE_GATE) != 0ULL) return 1u;
  if ((cfg.op_flags & AFM_PF_OP_DIFF_SWIGLU_SWAP_AB) != 0ULL) return 2u;
  return 0u;
}

inline uint32_t grad_resolve_c_s_cond(
    const AfmPfGradSpecV1& spec, const AfmPfConfig& cfg, uint32_t fallback_c) noexcept {
  if (spec.c_s_cond > 0u) return spec.c_s_cond;
  const uint32_t cfg_cc = afm_pf_get_c_s_cond(&cfg);
  return (cfg_cc > 0u) ? cfg_cc : fallback_c;
}

inline bool grad_validate_spec_and_layout(
    const AfmPfGradSpecV1* spec,
    const AfmPfConfig* cfg,
    PfBlockLayout* out_blk,
    AfmPfSizes* out_sz,
    int32_t* out_rc) noexcept {
  if (!spec || !cfg || !out_blk || !out_sz || !out_rc) {
    if (out_rc) *out_rc = AFM_PF_ERR_INVALID_ARG;
    return false;
  }
  if (spec->struct_bytes != sizeof(AfmPfGradSpecV1) ||
      cfg->struct_bytes != sizeof(AfmPfConfig)) {
    *out_rc = AFM_PF_ERR_INVALID_ARG;
    return false;
  }
  if (spec->kind < AFM_PF_GRAD_KIND_PAIRFORMER || spec->kind > AFM_PF_GRAD_KIND_ATOM_SWA) {
    *out_rc = AFM_PF_ERR_INVALID_ARG;
    return false;
  }
  if ((spec->flags & ~AFM_PF_GRAD_FLAG_VALID_MASK) != 0u ||
      spec->reserved_u8 != 0u || spec->reserved != 0ULL) {
    *out_rc = AFM_PF_ERR_INVALID_ARG;
    return false;
  }
  if (spec->kv_mode > 2u || spec->ffn_mode > 2u || spec->rope_layout > 2u ||
      spec->rope_is_bf16 > 1u || spec->clamp_k_window > 1u || spec->save_o_res > 1u ||
      spec->has_qk_norm > 1u || spec->has_post_ln > 1u || spec->has_gate > 1u) {
    *out_rc = AFM_PF_ERR_INVALID_ARG;
    return false;
  }
  if (spec->save_o_res != 0u || (spec->flags & AFM_PF_GRAD_FLAG_SAVE_O_RES) != 0u) {
    *out_rc = AFM_PF_ERR_UNSUPPORTED;
    return false;
  }
  if (cfg->model_kind < AFM_PF_MODEL_AF3 || cfg->model_kind > AFM_PF_MODEL_DIFFUSION) {
    *out_rc = AFM_PF_ERR_INVALID_ARG;
    return false;
  }
  if (spec->kind == AFM_PF_GRAD_KIND_PAIRFORMER) {
    if (cfg->model_kind == AFM_PF_MODEL_MSA_PAIRFORMER ||
        cfg->model_kind == AFM_PF_MODEL_DIFFUSION ||
        cfg->B_samples != 1u) {
      *out_rc = AFM_PF_ERR_INVALID_ARG;
      return false;
    }
  } else if (spec->kind == AFM_PF_GRAD_KIND_MSA) {
    if (cfg->model_kind != AFM_PF_MODEL_MSA_PAIRFORMER ||
        cfg->B_samples != 1u ||
        cfg->N_msa == 0u || cfg->C_m == 0u || cfg->C_z == 0u ||
        cfg->H_m == 0u || cfg->D_m == 0u) {
      *out_rc = AFM_PF_ERR_INVALID_ARG;
      return false;
    }
    if ((cfg->op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL) {
      *out_rc = AFM_PF_ERR_UNSUPPORTED;
      return false;
    }
  } else if (spec->kind == AFM_PF_GRAD_KIND_DIFF) {
    if (cfg->model_kind != AFM_PF_MODEL_DIFFUSION) {
      *out_rc = AFM_PF_ERR_INVALID_ARG;
      return false;
    }
  }
  if ((cfg->op_flags & (AFM_PF_OP_SINGLE_SEQ_FP32 |
                        AFM_PF_OP_SINGLE_TRANS_FP32 |
                        AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS)) != 0ULL) {
    *out_rc = AFM_PF_ERR_UNSUPPORTED;
    return false;
  }
  if (spec->kind == AFM_PF_GRAD_KIND_ATOM_WINDOW || spec->kind == AFM_PF_GRAD_KIND_ATOM_SWA) {
    const bool has_kv = (spec->kind == AFM_PF_GRAD_KIND_ATOM_WINDOW) && (spec->kv_mode != 0u);
    const bool has_swa_mod =
        (spec->kind == AFM_PF_GRAD_KIND_ATOM_SWA) &&
        ((spec->flags & AFM_PF_GRAD_FLAG_USE_MOD_PRECOMP) == 0u);
    const int32_t st = pf_compute_atom_layout(
        *cfg, has_kv, has_swa_mod, has_swa_mod, out_blk, out_sz);
    if (st != AFM_PF_OK) {
      *out_rc = st;
      return false;
    }
  } else {
    const int32_t st = pf_compute_layout(*cfg, out_blk, out_sz);
    if (st != AFM_PF_OK) {
      *out_rc = st;
      return false;
    }
  }
  if (spec->kind == AFM_PF_GRAD_KIND_PAIRFORMER) {
    if (cfg->C_z == 0u) {
      *out_rc = AFM_PF_ERR_INVALID_ARG;
      return false;
    }
  }
  if (spec->kind == AFM_PF_GRAD_KIND_MSA) {
    if (out_blk->has_msa == 0u || out_blk->msa_trans.C == 0u || out_blk->msa_trans.H == 0u) {
      *out_rc = AFM_PF_ERR_INVALID_ARG;
      return false;
    }
  }
  if ((spec->kind == AFM_PF_GRAD_KIND_DIFF ||
       spec->kind == AFM_PF_GRAD_KIND_ATOM_WINDOW ||
       spec->kind == AFM_PF_GRAD_KIND_ATOM_SWA) &&
      (cfg->C_s == 0u || cfg->H_s == 0u || cfg->D_s == 0u)) {
    *out_rc = AFM_PF_ERR_INVALID_ARG;
    return false;
  }
  if (spec->kind == AFM_PF_GRAD_KIND_DIFF ||
      spec->kind == AFM_PF_GRAD_KIND_ATOM_WINDOW ||
      spec->kind == AFM_PF_GRAD_KIND_ATOM_SWA) {
    if (spec->c_s_cond > 0u && spec->c_s_cond != out_blk->single_apb.C_cond) {
      *out_rc = AFM_PF_ERR_INVALID_ARG;
      return false;
    }
    if (out_blk->single_trans.is_swiglu == 0u) {
      *out_rc = AFM_PF_ERR_INVALID_ARG;
      return false;
    }
    const uint8_t eff_ffn = grad_resolve_diff_ffn_mode(*spec, *cfg);
    if (spec->kind == AFM_PF_GRAD_KIND_ATOM_SWA) {
      if (eff_ffn == 1u || out_blk->single_trans.is_double_gate != 0u) {
        *out_rc = AFM_PF_ERR_UNSUPPORTED;
        return false;
      }
      if ((cfg->D_s & 1u) != 0u) {
        *out_rc = AFM_PF_ERR_INVALID_ARG;
        return false;
      }
      if (spec->rope_width > 0u) {
        const uint32_t half_d = cfg->D_s >> 1;
        const bool ok_w =
            (spec->rope_layout == 1u) ? (spec->rope_width == cfg->D_s) :
            (spec->rope_layout == 2u) ? (spec->rope_width == half_d) :
            (spec->rope_width == half_d || spec->rope_width == cfg->D_s);
        if (!ok_w) {
          *out_rc = AFM_PF_ERR_INVALID_ARG;
          return false;
        }
      }
      const bool use_mod_pre = (spec->flags & AFM_PF_GRAD_FLAG_USE_MOD_PRECOMP) != 0u;
      if (!use_mod_pre && out_blk->single_apb.has_swa_mod == 0u) {
        *out_rc = AFM_PF_ERR_INVALID_ARG;
        return false;
      }
    } else {
      // DIFF and ATOM_WINDOW replay unconditionally consume AdaLN weights.
      if (out_blk->single_apb.has_adaln == 0u || out_blk->single_trans.has_adaln == 0u) {
        *out_rc = AFM_PF_ERR_INVALID_ARG;
        return false;
      }
      const bool precomp = ((spec->flags & AFM_PF_GRAD_FLAG_PRECOMP_BIAS) != 0u) ||
                           ((cfg->op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL);
      if (!precomp && (cfg->C_z == 0u || out_blk->single_apb.has_z_proj == 0u)) {
        *out_rc = AFM_PF_ERR_INVALID_ARG;
        return false;
      }
      if (spec->has_qk_norm != 0u && out_blk->single_apb.has_qk_norm == 0u) {
        *out_rc = AFM_PF_ERR_INVALID_ARG;
        return false;
      }
      if (spec->has_post_ln != 0u && out_blk->single_trans.has_post_ln == 0u) {
        *out_rc = AFM_PF_ERR_INVALID_ARG;
        return false;
      }
      if ((eff_ffn == 1u) != (out_blk->single_trans.is_double_gate != 0u)) {
        *out_rc = AFM_PF_ERR_INVALID_ARG;
        return false;
      }
      if (out_blk->single_apb.C_cond != out_blk->single_trans.C_cond) {
        *out_rc = AFM_PF_ERR_INVALID_ARG;
        return false;
      }
      if (spec->kind == AFM_PF_GRAD_KIND_ATOM_WINDOW) {
        const bool want_kv = (spec->kv_mode != 0u);
        if (want_kv && out_blk->single_apb.has_kv_adaln == 0u) {
          *out_rc = AFM_PF_ERR_INVALID_ARG;
          return false;
        }
      }
    }
  }
  *out_rc = AFM_PF_OK;
  return true;
}

inline uint32_t grad_atom_num_windows(uint32_t n_atoms) noexcept {
  return (n_atoms == 0u) ? 0u : (((n_atoms - 1u) / mda_detail::kAtomWinQ) + 1u);
}

inline bool grad_trans_fwd_sub_bytes(
    uint64_t num_tokens, uint32_t C, uint32_t H, bool is_swiglu, bool has_adaln,
    uint64_t* out_bytes) noexcept {
  if (!out_bytes) return false;
  if (num_tokens == 0ULL || C == 0u || H == 0u) {
    *out_bytes = 0ULL;
    return true;
  }
  const uint64_t T = (num_tokens < bwd_detail::kTransChunkTokens)
                         ? num_tokens
                         : bwd_detail::kTransChunkTokens;
  const uint64_t n_xn = has_adaln ? 4ULL : 2ULL;
  uint64_t xn_b = 0ULL, ab_b = 0ULL, h_b = 0ULL, nxn = 0ULL, tot = 0ULL;
  if (!bwd_detail::chk_mul3(T, C, 2ULL, &xn_b) || !bwd_detail::chk_align256(xn_b, &xn_b) ||
      !bwd_detail::chk_mul4(T, is_swiglu ? 2ULL : 1ULL, H, 2ULL, &ab_b) ||
      !bwd_detail::chk_align256(ab_b, &ab_b) ||
      !bwd_detail::chk_mul(n_xn, xn_b, &nxn) ||
      !bwd_detail::chk_add(nxn, ab_b, &tot)) {
    return false;
  }
  if (is_swiglu) {
    if (!bwd_detail::chk_mul3(T, H, 2ULL, &h_b) || !bwd_detail::chk_align256(h_b, &h_b) ||
        !bwd_detail::chk_add(tot, h_b, &tot)) {
      return false;
    }
  }
  *out_bytes = tot;
  return true;
}

inline bool grad_pair_fwd_sub_bytes(
    const AfmPfConfig& cfg, const PfBlockLayout& blk, bool include_single,
    uint64_t* out_bytes) noexcept {
  if (!out_bytes) return false;
  uint64_t L2 = 0ULL;
  if (!bwd_detail::chk_mul(cfg.L, cfg.L, &L2)) return false;
  uint64_t m = 0ULL;
  auto upd = [&](uint64_t v) noexcept { if (v > m) m = v; };
  if (blk.has_tm) {
    const uint32_t cm = cfg.C_z_mid ? cfg.C_z_mid : cfg.C_z;
    const bool align_np32 =
        (cfg.arch_id == 120u) &&
        ((cfg.op_flags & (AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_COMP_HBM_STORAGE)) != 0ULL);
    const bool align_np8 =
        !align_np32 &&
        (cfg.arch_id == 120u) &&
        (cfg.C_z >= 128u && cfg.C_z <= 512u && (cfg.C_z & 63u) == 0u);
    const uint64_t L64 = static_cast<uint64_t>(cfg.L);
    const uint64_t np =
        align_np32 ? ((L64 + 31ULL) & ~31ULL)
                   : (align_np8 ? ((L64 + 7ULL) & ~7ULL)
                                : (((L64 & 1ULL) != 0ULL && L64 >= 127ULL) ? (L64 + 1ULL) : L64));
    uint64_t np2 = 0ULL, zb = 0ULL, mb = 0ULL, m3 = 0ULL, rb = 0ULL, tot = 0ULL;
    if (!bwd_detail::chk_mul(np, np, &np2) ||
        !bwd_detail::chk_mul3(L2, cfg.C_z, 2ULL, &zb) || !bwd_detail::chk_align256(zb, &zb) ||
        !bwd_detail::chk_mul3(np2, cm, 2ULL, &mb) || !bwd_detail::chk_align256(mb, &mb) ||
        !bwd_detail::chk_mul(3ULL, mb, &m3) ||
        !bwd_detail::chk_mul3(L64, cm, 2ULL, &rb) || !bwd_detail::chk_align256(rb, &rb) ||
        !bwd_detail::chk_add(zb, rb > zb ? rb : zb, &tot) ||
        !bwd_detail::chk_add(tot, m3, &tot)) {
      return false;
    }
    upd(tot);
  }
  if (blk.has_ta && cfg.H_tri > 0u && cfg.D_tri > 0u) {
    uint64_t hd = 0ULL;
    if (!bwd_detail::chk_mul(cfg.H_tri, cfg.D_tri, &hd)) return false;
    const uint64_t o_c = std::max<uint64_t>(cfg.C_z, hd);
    const uint64_t b_ld = (static_cast<uint64_t>(cfg.L) + 7ULL) & ~7ULL;
    uint64_t lb_ld = 0ULL, zb = 0ULL, ob = 0ULL, qkvg_b = 0ULL, bb = 0ULL, bpad = 0ULL, tot = 0ULL;
    if (!bwd_detail::chk_mul(cfg.L, b_ld, &lb_ld) ||
        !bwd_detail::chk_mul3(L2, cfg.C_z, 2ULL, &zb) || !bwd_detail::chk_align256(zb, &zb) ||
        !bwd_detail::chk_mul3(L2, o_c, 2ULL, &ob) || !bwd_detail::chk_align256(ob, &ob) ||
        !bwd_detail::chk_mul4(L2, 4ULL, hd, 2ULL, &qkvg_b) || !bwd_detail::chk_align256(qkvg_b, &qkvg_b) ||
        !bwd_detail::chk_mul3(cfg.H_tri, L2, 2ULL, &bb) || !bwd_detail::chk_align256(bb, &bb) ||
        !bwd_detail::chk_mul3(cfg.H_tri, lb_ld, 2ULL, &bpad) || !bwd_detail::chk_align256(bpad, &bpad) ||
        !bwd_detail::chk_add(zb, ob, &tot) ||
        !bwd_detail::chk_add(tot, qkvg_b, &tot) ||
        !bwd_detail::chk_add(tot, bpad > bb ? bpad : bb, &tot)) {
      return false;
    }
    upd(tot);
  }
  if (blk.has_pair_trans && blk.pair_trans.H > 0u) {
    uint64_t pt_ws = 0ULL;
    if (!grad_trans_fwd_sub_bytes(
            L2, blk.pair_trans.C, blk.pair_trans.H, blk.pair_trans.is_swiglu != 0u, false, &pt_ws)) {
      return false;
    }
    upd(pt_ws);
  }
  if (include_single && blk.has_single && cfg.H_s > 0u && cfg.D_s > 0u) {
    const uint64_t B = cfg.B_samples ? static_cast<uint64_t>(cfg.B_samples) : 1ULL;
    uint64_t BL = 0ULL, hd = 0ULL;
    if (!bwd_detail::chk_mul(B, cfg.L, &BL) || !bwd_detail::chk_mul(cfg.H_s, cfg.D_s, &hd)) {
      return false;
    }
    const uint64_t n_sn = blk.single_apb.has_adaln ? 3ULL : 1ULL;
    uint64_t bb = 0ULL, sb = 0ULL, sn_tot = 0ULL, qkvg_b = 0ULL, ob = 0ULL, tot = 0ULL;
    if (!bwd_detail::chk_mul3(cfg.H_s, L2, 2ULL, &bb) || !bwd_detail::chk_align256(bb, &bb) ||
        !bwd_detail::chk_mul3(BL, cfg.C_s, 2ULL, &sb) || !bwd_detail::chk_align256(sb, &sb) ||
        !bwd_detail::chk_mul(n_sn, sb, &sn_tot) ||
        !bwd_detail::chk_mul4(BL, 4ULL, hd, 2ULL, &qkvg_b) || !bwd_detail::chk_align256(qkvg_b, &qkvg_b) ||
        !bwd_detail::chk_mul3(BL, hd, 2ULL, &ob) || !bwd_detail::chk_align256(ob, &ob) ||
        !bwd_detail::chk_add(bb, sn_tot, &tot) ||
        !bwd_detail::chk_add(tot, qkvg_b, &tot) ||
        !bwd_detail::chk_add(tot, ob, &tot)) {
      return false;
    }
    upd(tot);
    if (blk.single_trans.H > 0u) {
      uint64_t st_ws = 0ULL;
      if (!grad_trans_fwd_sub_bytes(
              BL, blk.single_trans.C, blk.single_trans.H,
              blk.single_trans.is_swiglu != 0u, blk.single_apb.has_adaln != 0u, &st_ws)) {
        return false;
      }
      upd(st_ws);
    }
  }
  *out_bytes = m;
  return true;
}

inline bool grad_msa_fwd_sub_bytes(
    const AfmPfConfig& cfg, const PfBlockLayout& blk, uint64_t* out_bytes) noexcept {
  if (!out_bytes) return false;
  uint64_t sub = 0ULL;
  if (!grad_pair_fwd_sub_bytes(cfg, blk, /*include_single=*/false, &sub)) return false;
  auto upd = [&](uint64_t v) noexcept { if (v > sub) sub = v; };
  uint64_t L2 = 0ULL, SL = 0ULL;
  if (!bwd_detail::chk_mul(cfg.L, cfg.L, &L2) || !bwd_detail::chk_mul(cfg.N_msa, cfg.L, &SL)) {
    return false;
  }
  // OPM forward (msa_pwa_tu.cu:1396-1406) with N16 padding + FP32/BF16 tiles.
  {
    const uint64_t N64 = static_cast<uint64_t>(cfg.N_msa);
    if (N64 > UINT64_MAX - 15ULL) return false;
    const uint64_t N16 = (N64 + 15ULL) & ~15ULL;
    const uint64_t I = std::min<uint64_t>(cfg.L, kPfOpmTileI);
    const uint64_t J = std::min<uint64_t>(cfg.L, kPfOpmTileJ);
    const uint64_t CC = static_cast<uint64_t>(kPfOpmC) * kPfOpmC;
    uint64_t mn_b = 0ULL, lr_b = 0ULL, lr2_b = 0ULL, pf_b = 0ULL, pb_b = 0ULL;
    uint64_t nij_b = 0ULL, dz_b = 0ULL, opm_ws = 0ULL;
    if (!bwd_detail::chk_mul3(SL, cfg.C_m, 2ULL, &mn_b) || !bwd_detail::chk_align256(mn_b, &mn_b) ||
        !bwd_detail::chk_mul4(cfg.L, kPfOpmC, N16, 2ULL, &lr_b) || !bwd_detail::chk_align256(lr_b, &lr_b) ||
        !bwd_detail::chk_mul(2ULL, lr_b, &lr2_b) ||
        !bwd_detail::chk_mul4(I, J, CC, 4ULL, &pf_b) || !bwd_detail::chk_align256(pf_b, &pf_b) ||
        !bwd_detail::chk_mul4(I, J, CC, 2ULL, &pb_b) || !bwd_detail::chk_align256(pb_b, &pb_b) ||
        !bwd_detail::chk_mul(L2, 4ULL, &nij_b) || !bwd_detail::chk_align256(nij_b, &nij_b) ||
        !bwd_detail::chk_mul4(I, J, cfg.C_z, 2ULL, &dz_b) || !bwd_detail::chk_align256(dz_b, &dz_b) ||
        !bwd_detail::chk_add(mn_b, lr2_b, &opm_ws) ||
        !bwd_detail::chk_add(opm_ws, pf_b, &opm_ws) ||
        !bwd_detail::chk_add(opm_ws, pb_b, &opm_ws) ||
        !bwd_detail::chk_add(opm_ws, nij_b, &opm_ws) ||
        !bwd_detail::chk_add(opm_ws, dz_b, &opm_ws)) {
      return false;
    }
    upd(opm_ws);
  }
  // PWA forward (msa_pwa_tu.cu:1719-1727).
  {
    const uint64_t R = std::max<uint64_t>(
        1ULL, std::min<uint64_t>(cfg.N_msa, std::min<uint64_t>(64ULL, kPfPwaChunkTokens / cfg.L)));
    uint64_t hd = 0ULL, w_b = 0ULL, zn_b = 0ULL, mch_b = 0ULL, vg_b = 0ULL, vg3_b = 0ULL;
    uint64_t vt_b = 0ULL, vt2_b = 0ULL, pwa_ws = 0ULL;
    if (!bwd_detail::chk_mul(cfg.H_m, cfg.D_m, &hd) ||
        !bwd_detail::chk_mul3(cfg.H_m, L2, 2ULL, &w_b) || !bwd_detail::chk_align256(w_b, &w_b) ||
        !bwd_detail::chk_mul3(L2, cfg.C_z, 2ULL, &zn_b) || !bwd_detail::chk_align256(zn_b, &zn_b) ||
        !bwd_detail::chk_mul4(R, cfg.L, cfg.C_m, 2ULL, &mch_b) || !bwd_detail::chk_align256(mch_b, &mch_b) ||
        !bwd_detail::chk_mul4(R, cfg.L, hd, 2ULL, &vg_b) || !bwd_detail::chk_align256(vg_b, &vg_b) ||
        !bwd_detail::chk_mul(3ULL, vg_b, &vg3_b) ||
        !bwd_detail::chk_mul4(cfg.H_m, static_cast<uint64_t>(cfg.L) * R, cfg.D_m, 2ULL, &vt_b) ||
        !bwd_detail::chk_align256(vt_b, &vt_b) ||
        !bwd_detail::chk_mul(2ULL, vt_b, &vt2_b) ||
        !bwd_detail::chk_add(w_b, zn_b, &pwa_ws) ||
        !bwd_detail::chk_add(pwa_ws, mch_b, &pwa_ws) ||
        !bwd_detail::chk_add(pwa_ws, vg3_b, &pwa_ws) ||
        !bwd_detail::chk_add(pwa_ws, w_b > vt2_b ? w_b : vt2_b, &pwa_ws)) {
      return false;
    }
    upd(pwa_ws);
  }
  // MSA transition forward.
  {
    uint64_t mt_ws = 0ULL;
    if (!grad_trans_fwd_sub_bytes(
            SL, blk.msa_trans.C, blk.msa_trans.H, blk.msa_trans.is_swiglu != 0u, false, &mt_ws)) {
      return false;
    }
    upd(mt_ws);
  }
  *out_bytes = sub;
  return true;
}

inline bool grad_pair_bwd_sub_bytes(
    const AfmPfConfig& cfg, const PfBlockLayout& blk, bool include_single,
    uint64_t* out_bytes) noexcept {
  if (!out_bytes) return false;
  uint64_t L2 = 0ULL;
  if (!bwd_detail::chk_mul(cfg.L, cfg.L, &L2)) return false;
  uint64_t sub = 0ULL;
  if (!grad_pair_fwd_sub_bytes(cfg, blk, include_single, &sub)) return false;
  auto upd = [&](uint64_t v) noexcept { if (v > sub) sub = v; };
  if (blk.has_tm) {
    const uint32_t cm = cfg.C_z_mid ? cfg.C_z_mid : cfg.C_z;
    const uint64_t v = pf_trimul_bwd_scratch_bytes(cfg.L, cfg.C_z, cm);
    if (v == 0ULL) return false;
    upd(v);
  }
  if (blk.has_ta && cfg.H_tri > 0u && cfg.D_tri > 0u) {
    const uint64_t v = pf_triattn_bwd_scratch_bytes(cfg.L, cfg.C_z, cfg.H_tri, cfg.D_tri);
    if (v == 0ULL) return false;
    upd(v);
  }
  if (blk.has_pair_trans && blk.pair_trans.H > 0u) {
    const uint64_t v = pf_trans_swiglu_bwd_scratch_bytes(
        L2, blk.pair_trans.C, blk.pair_trans.H, blk.pair_trans.is_swiglu ? 1u : 0u, 0u);
    if (v == 0ULL) return false;
    upd(v);
  }
  if (include_single && blk.has_single && cfg.H_s > 0u && cfg.D_s > 0u) {
    if (blk.single_trans.H > 0u) {
      const uint64_t v = pf_trans_swiglu_bwd_scratch_bytes(
          cfg.L, blk.single_trans.C, blk.single_trans.H,
          blk.single_trans.is_swiglu ? 1u : 0u, blk.single_apb.has_adaln ? 1u : 0u);
      if (v == 0ULL) return false;
      upd(v);
    }
    const uint64_t apb_v = pf_single_apb_bwd_scratch_bytes(
        1u, cfg.L, cfg.C_s, cfg.C_z, cfg.H_s, cfg.D_s,
        blk.single_apb.has_adaln ? 1u : 0u, blk.single_apb.has_z_proj ? 0u : 1u);
    if (apb_v == 0ULL) return false;
    upd(apb_v);
  }
  *out_bytes = sub;
  return true;
}

#if AFM_PF_BWD_HAS_CUDA

inline int32_t grad_current_dev() noexcept {
  int d = 0;
  return (cudaGetDevice(&d) == cudaSuccess) ? d : -1;
}

inline PfTriMulParams grad_fill_tm(
    const AfmPfConfig& cfg, const uint8_t* blk_ptr, bool outgoing,
    const PfTriMulOffsets& tm, float pair_eps) noexcept {
  PfTriMulParams p{};
  p.L = cfg.L;
  p.C_z = cfg.C_z;
  p.C_mid = cfg.C_z_mid ? cfg.C_z_mid : cfg.C_z;
  p.outgoing = outgoing ? 1u : 0u;
  p.norm_kind = cfg.norm_pair.kind;
  p.has_scale = cfg.norm_pair.has_scale;
  p.has_offset = cfg.norm_pair.has_offset;
  p.has_bias = (cfg.op_flags & AFM_PF_OP_TRIMUL_HAS_BIAS) ? 1u : 0u;
  p.comp_hbm_storage = 0u;
  p.eps = pair_eps;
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
}

inline PfTriAttnParams grad_fill_ta(
    const AfmPfConfig& cfg, const uint8_t* blk_ptr, bool ending,
    const PfTriAttnOffsets& ta, float pair_eps, float mask_bias) noexcept {
  PfTriAttnParams p{};
  p.L = cfg.L;
  p.C_z = cfg.C_z;
  p.H_tri = cfg.H_tri;
  p.D_tri = cfg.D_tri;
  p.ending = ending ? 1u : 0u;
  p.end_bias_no_transpose =
      (ending && (cfg.op_flags & AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE) != 0ULL) ? 1u : 0u;
  p.norm_kind = cfg.norm_pair.kind;
  p.has_scale = cfg.norm_pair.has_scale;
  p.has_offset = cfg.norm_pair.has_offset;
  p.has_bias = (cfg.op_flags & AFM_PF_OP_TRIATTN_HAS_BIAS) ? 1u : 0u;
  p.eps = pair_eps;
  p.mask_bias = mask_bias;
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
}

inline PfTransParams grad_fill_trans(
    uint64_t ntok, const uint8_t* blk_ptr, const PfTransOffsets& tr,
    const AfmPfNormDesc& nd, float eps) noexcept {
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
  tp.ln_s = pf_off_ptr<float>(blk_ptr, tr.ln_s);
  tp.ln_b = pf_off_ptr<float>(blk_ptr, tr.ln_b);
  tp.w_ab = pf_off_ptr(blk_ptr, tr.w_ab);
  tp.w_out = pf_off_ptr(blk_ptr, tr.w_out);
  tp.b_1 = pf_off_ptr<float>(blk_ptr, tr.b_1);
  tp.b_2 = pf_off_ptr<float>(blk_ptr, tr.b_2);
  tp.adaln_s_ln_s = pf_off_ptr<float>(blk_ptr, tr.adaln_s_ln_s);
  tp.adaln_g_w = pf_off_ptr(blk_ptr, tr.adaln_g_w);
  tp.adaln_g_b = pf_off_ptr<float>(blk_ptr, tr.adaln_g_b);
  tp.adaln_b_w = pf_off_ptr(blk_ptr, tr.adaln_b_w);
  tp.og_w = pf_off_ptr(blk_ptr, tr.og_w);
  tp.og_b = pf_off_ptr<float>(blk_ptr, tr.og_b);
  return tp;
}

inline PfPairBlockBwdParams grad_fill_pair_block(
    const AfmPfConfig& cfg, const PfBlockLayout& blk, const uint8_t* blk_ptr,
    float pair_eps, float single_eps, float mask_bias) noexcept {
  PfPairBlockBwdParams bp{};
  bp.has_tm = blk.has_tm;
  bp.has_ta = blk.has_ta;
  bp.has_pair_trans = blk.has_pair_trans;
  bp.has_single = blk.has_single;
  bp.swap_tm_in_ab = (cfg.op_flags & AFM_PF_OP_TRIMUL_IN_SWAP_AB) ? 1u : 0u;
  // Save_o_res is reserved in tape; when recomputing inline with saved_o_in==nullptr
  // pf_triattn_bwd_zero_atomic_launch produces exact FP32 O+LSE directly.
  bp.save_o_res = 0u;
  bp.skip_fwd_replay = 0u;
  if (blk.has_tm) {
    bp.tm_out = grad_fill_tm(cfg, blk_ptr, true, blk.tm_out, pair_eps);
    bp.tm_in = grad_fill_tm(cfg, blk_ptr, false, blk.tm_in, pair_eps);
  }
  if (blk.has_ta) {
    bp.ta_start = grad_fill_ta(cfg, blk_ptr, false, blk.ta_start, pair_eps, mask_bias);
    bp.ta_end = grad_fill_ta(cfg, blk_ptr, true, blk.ta_end, pair_eps, mask_bias);
  }
  if (blk.has_pair_trans) {
    bp.pair_trans = grad_fill_trans(
        static_cast<uint64_t>(cfg.L) * cfg.L, blk_ptr, blk.pair_trans, cfg.norm_pair, pair_eps);
  }
  if (blk.has_single) {
    const PfSingleApbOffsets& so = blk.single_apb;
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
    ap.has_adaln = so.has_adaln;
    ap.has_q_bias = so.has_q_bias;
    ap.has_go_bias = so.has_go_bias;
    ap.use_precomputed_bias = so.has_z_proj ? 0u : 1u;
    ap.eps_s = single_eps;
    ap.eps_z = pair_eps;
    ap.mask_bias = mask_bias;
    ap.ln_s_s = pf_off_ptr<float>(blk_ptr, so.ln_s_s);
    ap.ln_s_b = pf_off_ptr<float>(blk_ptr, so.ln_s_b);
    ap.ln_z_s = pf_off_ptr<float>(blk_ptr, so.ln_z_s);
    ap.ln_z_b = pf_off_ptr<float>(blk_ptr, so.ln_z_b);
    ap.z_proj_w = pf_off_ptr(blk_ptr, so.z_proj_w);
    ap.w_qkvg = pf_off_ptr(blk_ptr, so.w_qkvg);
    ap.q_b = pf_off_ptr<float>(blk_ptr, so.q_b);
    ap.g_b = pf_off_ptr<float>(blk_ptr, so.g_b);
    ap.o_w = pf_off_ptr(blk_ptr, so.o_w);
    ap.o_b = pf_off_ptr<float>(blk_ptr, so.o_b);
    ap.adaln_s_ln_s = pf_off_ptr<float>(blk_ptr, so.adaln_s_ln_s);
    ap.adaln_g_w = pf_off_ptr(blk_ptr, so.adaln_g_w);
    ap.adaln_g_b = pf_off_ptr<float>(blk_ptr, so.adaln_g_b);
    ap.adaln_b_w = pf_off_ptr(blk_ptr, so.adaln_b_w);
    ap.og_w = pf_off_ptr(blk_ptr, so.og_w);
    ap.og_b = pf_off_ptr<float>(blk_ptr, so.og_b);
    bp.single_apb = ap;
    bp.single_trans = grad_fill_trans(
        cfg.L, blk_ptr, blk.single_trans, cfg.norm_single, single_eps);
  }
  return bp;
}

inline int32_t grad_pair_block_fwd_replay(
    const PfPairBlockBwdParams& bp,
    const void* z_in, const void* s_in,
    void* z_out, void* s_out,
    const uint8_t* seq_mask, const uint8_t* pair_mask,
    uint64_t z_raw_b, uint64_t s_raw_b,
    void* z_tmp, void* sub_ws, uint64_t sub_rem,
    void* cublas_ws, uint64_t cublas_ws_bytes,
    int dev, cudaStream_t stream) noexcept {
  const void* z_cur = z_in;
  int32_t rc = AFM_PF_OK;
  if (bp.has_tm) {
    rc = pf_trimul_fwd_launch(
        bp.tm_out, z_cur, z_out, seq_mask, pair_mask, sub_ws, sub_rem,
        cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_trimul_fwd_launch(
        bp.tm_in, z_out, z_tmp, seq_mask, pair_mask, sub_ws, sub_rem,
        cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    if (cudaMemcpyAsync(z_out, z_tmp, static_cast<size_t>(z_raw_b), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
    z_cur = z_out;
  }
  if (bp.has_ta) {
    rc = pf_triattn_fwd_launch(
        bp.ta_start, z_cur, z_tmp, seq_mask, pair_mask, sub_ws, sub_rem,
        cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_triattn_fwd_launch(
        bp.ta_end, z_tmp, z_out, seq_mask, pair_mask, sub_ws, sub_rem,
        cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    z_cur = z_out;
  }
  if (bp.has_pair_trans) {
    rc = pf_trans_fwd_launch(
        bp.pair_trans, z_cur, nullptr, z_out, nullptr, sub_ws, sub_rem,
        cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    z_cur = z_out;
  } else if (z_cur != z_out) {
    if (cudaMemcpyAsync(z_out, z_cur, static_cast<size_t>(z_raw_b), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
  }
  if (bp.has_single) {
    rc = pf_single_apb_fwd_launch(
        bp.single_apb, s_in, nullptr, z_out, nullptr, s_out,
        seq_mask, pair_mask, nullptr, nullptr, nullptr, nullptr, nullptr,
        sub_ws, sub_rem, cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_trans_fwd_launch(
        bp.single_trans, s_out, nullptr, s_out, nullptr, sub_ws, sub_rem,
        cublas_ws, cublas_ws_bytes, dev, stream);
    if (rc != AFM_PF_OK) return rc;
    (void)s_raw_b;
  }
  return AFM_PF_OK;
}

inline PfMsaBlockBwdParams grad_fill_msa_block(
    const AfmPfGradSpecV1& spec, const AfmPfConfig& cfg, const PfBlockLayout& blk,
    const uint8_t* blk_ptr, uint32_t b, float msa_eps, float pair_eps, float mask_bias) noexcept {
  PfMsaBlockBwdParams mp{};
  mp.opm_after_pwa = ((spec.flags & AFM_PF_GRAD_FLAG_OPM_AFTER_PWA) != 0u ||
                      (cfg.op_flags & AFM_PF_OP_MSA_OPM_AFTER_PWA) != 0ULL)
                         ? 1u
                         : 0u;
  const bool skip_last_m = ((spec.flags & AFM_PF_GRAD_FLAG_MSA_SKIP_LAST_M) != 0u ||
                            (cfg.op_flags & AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE) != 0ULL);
  mp.skip_m_update = (skip_last_m && (b + 1u == cfg.num_blocks)) ? 1u : 0u;

  const PfMsaOpmOffsets& oo = blk.msa_opm;
  mp.opm.L = cfg.L;
  mp.opm.N_msa = cfg.N_msa;
  mp.opm.C_m = cfg.C_m;
  mp.opm.C_z = cfg.C_z;
  mp.opm.C_opm = kPfOpmC;
  mp.opm.bias_after_mean = ((spec.flags & AFM_PF_GRAD_FLAG_OPM_BIAS_AFTER_MEAN) != 0u ||
                            (cfg.op_flags & AFM_PF_OP_OPM_BIAS_AFTER_MEAN) != 0ULL)
                               ? 1u
                               : 0u;
  mp.opm.norm_kind = cfg.norm_msa.kind;
  mp.opm.has_scale = cfg.norm_msa.has_scale;
  mp.opm.has_offset = cfg.norm_msa.has_offset;
  mp.opm.preserve_invalid =
      ((cfg.op_flags & AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL) != 0ULL) ? 1u : 0u;
  mp.opm.eps_norm = msa_eps;
  mp.opm.eps_denom = 1e-3f;
  mp.opm.ln_s = pf_off_ptr<float>(blk_ptr, oo.ln_s);
  mp.opm.ln_b = pf_off_ptr<float>(blk_ptr, oo.ln_b);
  mp.opm.w_lr = pf_off_ptr(blk_ptr, oo.w_lr);
  mp.opm.b_l = pf_off_ptr<float>(blk_ptr, oo.b_l);
  mp.opm.b_r = pf_off_ptr<float>(blk_ptr, oo.b_r);
  mp.opm.w_out = pf_off_ptr(blk_ptr, oo.w_out);
  mp.opm.b_out = pf_off_ptr<float>(blk_ptr, oo.b_out);

  const PfMsaPwaOffsets& po = blk.msa_pwa;
  mp.pwa.L = cfg.L;
  mp.pwa.N_msa = cfg.N_msa;
  mp.pwa.C_m = cfg.C_m;
  mp.pwa.C_z = cfg.C_z;
  mp.pwa.H_m = cfg.H_m;
  mp.pwa.D_m = cfg.D_m;
  mp.pwa.norm_m_kind = cfg.norm_msa.kind;
  mp.pwa.norm_m_scale = cfg.norm_msa.has_scale;
  mp.pwa.norm_m_offset = cfg.norm_msa.has_offset;
  mp.pwa.norm_z_kind = cfg.norm_pair.kind;
  mp.pwa.norm_z_scale = cfg.norm_pair.has_scale;
  mp.pwa.norm_z_offset = cfg.norm_pair.has_offset;
  mp.pwa.eps_m = msa_eps;
  mp.pwa.eps_z = pair_eps;
  mp.pwa.mask_bias = mask_bias;
  mp.pwa.ln_m_s = pf_off_ptr<float>(blk_ptr, po.ln_m_s);
  mp.pwa.ln_m_b = pf_off_ptr<float>(blk_ptr, po.ln_m_b);
  mp.pwa.ln_z_s = pf_off_ptr<float>(blk_ptr, po.ln_z_s);
  mp.pwa.ln_z_b = pf_off_ptr<float>(blk_ptr, po.ln_z_b);
  mp.pwa.z_proj_w = pf_off_ptr(blk_ptr, po.z_proj_w);
  mp.pwa.w_vg = pf_off_ptr(blk_ptr, po.w_vg);
  mp.pwa.w_o = pf_off_ptr(blk_ptr, po.w_o);
  mp.pwa.b_o = pf_off_ptr<float>(blk_ptr, po.b_o);

  mp.msa_trans = grad_fill_trans(
      static_cast<uint64_t>(cfg.N_msa) * cfg.L, blk_ptr, blk.msa_trans, cfg.norm_msa, msa_eps);
  mp.pair = grad_fill_pair_block(cfg, blk, blk_ptr, pair_eps, msa_eps, mask_bias);
  mp.pair.has_single = 0u;
  return mp;
}

inline PfDiffBlockBwdParams grad_fill_diff_block(
    const AfmPfGradSpecV1& spec, const AfmPfConfig& cfg, const PfBlockLayout& blk,
    const uint8_t* blk_ptr, float single_eps, float pair_eps, float mask_bias) noexcept {
  PfDiffBlockBwdParams dp{};
  const PfSingleApbOffsets& so = blk.single_apb;
  const PfTransOffsets& st = blk.single_trans;
  dp.B = cfg.B_samples ? cfg.B_samples : 1u;
  dp.L = cfg.L;
  dp.C_s = cfg.C_s;
  dp.C_s_cond = grad_resolve_c_s_cond(spec, cfg, cfg.C_s);
  dp.C_z = cfg.C_z;
  dp.H_s = cfg.H_s;
  dp.D_s = cfg.D_s;
  dp.H_ffn = st.H ? st.H : (cfg.C_s * afm_pf_get_single_trans_factor(&cfg));
  dp.norm_z_kind = cfg.norm_pair.kind;
  dp.norm_z_scale = cfg.norm_pair.has_scale;
  dp.norm_z_offset = cfg.norm_pair.has_offset;
  dp.has_q_bias = so.has_q_bias;
  dp.has_go_bias = so.has_go_bias;
  dp.has_qk_norm =
      (spec.has_qk_norm != 0u || (cfg.op_flags & AFM_PF_OP_DIFF_QK_NORM) != 0ULL) ? 1u : 0u;
  dp.has_post_ln =
      (spec.has_post_ln != 0u || (cfg.op_flags & AFM_PF_OP_DIFF_POST_LNORM) != 0ULL) ? 1u : 0u;
  dp.has_gate = spec.has_gate;
  dp.s_cond_broadcast_b =
      ((spec.flags & AFM_PF_GRAD_FLAG_BROADCAST_SCOND) != 0u ||
       (cfg.op_flags & AFM_PF_OP_DIFF_SCOND_BROADCAST_B) != 0ULL)
          ? 1u
          : 0u;
  dp.precomp_bias =
      ((spec.flags & AFM_PF_GRAD_FLAG_PRECOMP_BIAS) != 0u ||
       (cfg.op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL)
          ? 1u
          : 0u;
  dp.ffn_mode = grad_resolve_diff_ffn_mode(spec, cfg);
  dp.eps_s = single_eps;
  dp.eps_z = pair_eps;
  dp.eps_qk = single_eps;
  dp.eps_post = single_eps;
  dp.mask_bias = mask_bias;

  dp.attn_s_ln_s = pf_off_ptr<float>(blk_ptr, so.adaln_s_ln_s);
  dp.attn_g_w = pf_off_ptr(blk_ptr, so.adaln_g_w);
  dp.attn_g_b = pf_off_ptr<float>(blk_ptr, so.adaln_g_b);
  dp.attn_b_w = pf_off_ptr(blk_ptr, so.adaln_b_w);
  dp.attn_og_w = pf_off_ptr(blk_ptr, so.og_w);
  dp.attn_og_b = pf_off_ptr<float>(blk_ptr, so.og_b);
  dp.ln_z_s = pf_off_ptr<float>(blk_ptr, so.ln_z_s);
  dp.ln_z_b = pf_off_ptr<float>(blk_ptr, so.ln_z_b);
  dp.z_proj_w = pf_off_ptr(blk_ptr, so.z_proj_w);
  dp.w_qkvg = pf_off_ptr(blk_ptr, so.w_qkvg);
  dp.q_b = pf_off_ptr<float>(blk_ptr, so.q_b);
  dp.g_b = pf_off_ptr<float>(blk_ptr, so.g_b);
  dp.o_w = pf_off_ptr(blk_ptr, so.o_w);
  dp.o_b = pf_off_ptr<float>(blk_ptr, so.o_b);
  dp.q_norm_s = pf_off_ptr<float>(blk_ptr, so.q_norm_s);
  dp.q_norm_b = pf_off_ptr<float>(blk_ptr, so.q_norm_b);
  dp.k_norm_s = pf_off_ptr<float>(blk_ptr, so.k_norm_s);
  dp.k_norm_b = pf_off_ptr<float>(blk_ptr, so.k_norm_b);

  dp.ffn_s_ln_s = pf_off_ptr<float>(blk_ptr, st.adaln_s_ln_s);
  dp.ffn_g_w = pf_off_ptr(blk_ptr, st.adaln_g_w);
  dp.ffn_g_b = pf_off_ptr<float>(blk_ptr, st.adaln_g_b);
  dp.ffn_b_w = pf_off_ptr(blk_ptr, st.adaln_b_w);
  dp.ffn_og_w = pf_off_ptr(blk_ptr, st.og_w);
  dp.ffn_og_b = pf_off_ptr<float>(blk_ptr, st.og_b);
  dp.ffn_w_ab = pf_off_ptr(blk_ptr, st.w_ab);
  dp.ffn_w_out = pf_off_ptr(blk_ptr, st.w_out);
  dp.post_ln_s = pf_off_ptr<float>(blk_ptr, st.post_ln_s);
  dp.post_ln_b = pf_off_ptr<float>(blk_ptr, st.post_ln_b);
  return dp;
}

inline PfAtomWindowBlockBwdParams grad_fill_aw_block(
    const AfmPfGradSpecV1& spec, const AfmPfConfig& cfg, const PfBlockLayout& blk,
    const uint8_t* blk_ptr, uint32_t n_atoms, float single_eps, float pair_eps,
    float mask_bias) noexcept {
  PfAtomWindowBlockBwdParams ap{};
  const PfSingleApbOffsets& so = blk.single_apb;
  const PfTransOffsets& st = blk.single_trans;
  ap.B = cfg.B_samples ? cfg.B_samples : 1u;
  ap.N_atoms = n_atoms;
  ap.W = grad_atom_num_windows(n_atoms);
  ap.C_atom = cfg.C_s;
  ap.C_s_cond = grad_resolve_c_s_cond(spec, cfg, cfg.C_s);
  ap.C_atompair = cfg.C_z;
  ap.H_a = cfg.H_s;
  ap.D_a = cfg.D_s;
  ap.H_ffn = st.H ? st.H : (cfg.C_s * afm_pf_get_single_trans_factor(&cfg));
  ap.kv_mode = spec.kv_mode;
  ap.ffn_mode = grad_resolve_diff_ffn_mode(spec, cfg);
  ap.norm_z_kind = cfg.norm_pair.kind;
  ap.norm_z_scale = cfg.norm_pair.has_scale;
  ap.norm_z_offset = cfg.norm_pair.has_offset;
  ap.clamp_k_window = spec.clamp_k_window;
  ap.has_gate = spec.has_gate;
  ap.has_qk_norm = spec.has_qk_norm;
  ap.has_post_ln = spec.has_post_ln;
  ap.s_cond_broadcast_b = ((spec.flags & AFM_PF_GRAD_FLAG_BROADCAST_SCOND) != 0u) ? 1u : 0u;
  ap.precomp_bias =
      ((spec.flags & AFM_PF_GRAD_FLAG_PRECOMP_BIAS) != 0u ||
       (cfg.op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL)
          ? 1u
          : 0u;
  ap.zero_invalid_queries = ((spec.flags & AFM_PF_GRAD_FLAG_ZERO_INVALID_Q) != 0u) ? 1u : 0u;
  ap.mask_batch_stride = ((spec.flags & AFM_PF_GRAD_FLAG_MASK_BATCH) != 0u) ? n_atoms : 0ULL;
  ap.eps_a = single_eps;
  ap.eps_s = single_eps;
  ap.eps_z = pair_eps;
  ap.eps_qk = single_eps;
  ap.eps_post = single_eps;
  ap.mask_bias = mask_bias;

  ap.attn_s_ln_s = pf_off_ptr<float>(blk_ptr, so.adaln_s_ln_s);
  ap.attn_g_w = pf_off_ptr(blk_ptr, so.adaln_g_w);
  ap.attn_g_b = pf_off_ptr<float>(blk_ptr, so.adaln_g_b);
  ap.attn_b_w = pf_off_ptr(blk_ptr, so.adaln_b_w);
  ap.kv_s_ln_s = pf_off_ptr<float>(blk_ptr, so.kv_adaln_s_ln_s);
  ap.kv_g_w = pf_off_ptr(blk_ptr, so.kv_adaln_g_w);
  ap.kv_g_b = pf_off_ptr<float>(blk_ptr, so.kv_adaln_g_b);
  ap.kv_b_w = pf_off_ptr(blk_ptr, so.kv_adaln_b_w);
  ap.attn_og_w = pf_off_ptr(blk_ptr, so.og_w);
  ap.attn_og_b = pf_off_ptr<float>(blk_ptr, so.og_b);
  ap.ln_z_s = pf_off_ptr<float>(blk_ptr, so.ln_z_s);
  ap.ln_z_b = pf_off_ptr<float>(blk_ptr, so.ln_z_b);
  ap.z_proj_w = pf_off_ptr(blk_ptr, so.z_proj_w);
  ap.w_qkvg = pf_off_ptr(blk_ptr, so.w_qkvg);
  ap.q_b = pf_off_ptr<float>(blk_ptr, so.q_b);
  ap.g_b = pf_off_ptr<float>(blk_ptr, so.g_b);
  ap.o_w = pf_off_ptr(blk_ptr, so.o_w);
  ap.o_b = pf_off_ptr<float>(blk_ptr, so.o_b);
  ap.q_norm_s = pf_off_ptr<float>(blk_ptr, so.q_norm_s);
  ap.q_norm_b = pf_off_ptr<float>(blk_ptr, so.q_norm_b);
  ap.k_norm_s = pf_off_ptr<float>(blk_ptr, so.k_norm_s);
  ap.k_norm_b = pf_off_ptr<float>(blk_ptr, so.k_norm_b);
  ap.ffn_s_ln_s = pf_off_ptr<float>(blk_ptr, st.adaln_s_ln_s);
  ap.ffn_g_w = pf_off_ptr(blk_ptr, st.adaln_g_w);
  ap.ffn_g_b = pf_off_ptr<float>(blk_ptr, st.adaln_g_b);
  ap.ffn_b_w = pf_off_ptr(blk_ptr, st.adaln_b_w);
  ap.ffn_og_w = pf_off_ptr(blk_ptr, st.og_w);
  ap.ffn_og_b = pf_off_ptr<float>(blk_ptr, st.og_b);
  ap.ffn_w_ab = pf_off_ptr(blk_ptr, st.w_ab);
  ap.ffn_w_out = pf_off_ptr(blk_ptr, st.w_out);
  ap.post_ln_s = pf_off_ptr<float>(blk_ptr, st.post_ln_s);
  ap.post_ln_b = pf_off_ptr<float>(blk_ptr, st.post_ln_b);
  return ap;
}

inline PfAtomSwaBlockBwdParams grad_fill_swa_block(
    const AfmPfGradSpecV1& spec, const AfmPfConfig& cfg, const PfBlockLayout& blk,
    const uint8_t* blk_ptr, uint32_t n_atoms, float single_eps) noexcept {
  PfAtomSwaBlockBwdParams sp{};
  const PfSingleApbOffsets& so = blk.single_apb;
  const PfTransOffsets& st = blk.single_trans;
  sp.B = cfg.B_samples ? cfg.B_samples : 1u;
  sp.N_atoms = n_atoms;
  sp.C_atom = cfg.C_s;
  sp.C_cond = grad_resolve_c_s_cond(spec, cfg, cfg.C_s);
  sp.H_a = cfg.H_s;
  sp.D_a = cfg.D_s;
  sp.H_ffn = st.H ? st.H : (cfg.C_s * afm_pf_get_single_trans_factor(&cfg));
  sp.half_window = (spec.half_window > 0u) ? spec.half_window : 64u;
  sp.ffn_mode = spec.ffn_mode;
  sp.rope_width = spec.rope_width;
  sp.rope_layout = spec.rope_layout;
  sp.rope_is_bf16 = spec.rope_is_bf16;
  sp.rope_broadcast_b = ((spec.flags & AFM_PF_GRAD_FLAG_ROPE_BCAST_B) != 0u) ? 1u : 0u;
  sp.has_gate = spec.has_gate;
  sp.qk_norm = spec.has_qk_norm;
  sp.mod_is_precomputed = ((spec.flags & AFM_PF_GRAD_FLAG_USE_MOD_PRECOMP) != 0u) ? 1u : 0u;
  sp.mod_silu = ((spec.flags & AFM_PF_GRAD_FLAG_MOD_SILU) != 0u) ? 1u : 0u;
  sp.mod_broadcast_b = ((spec.flags & AFM_PF_GRAD_FLAG_MOD_BCAST_B) != 0u) ? 1u : 0u;
  sp.zero_invalid_queries = ((spec.flags & AFM_PF_GRAD_FLAG_ZERO_INVALID_Q) != 0u) ? 1u : 0u;
  sp.mask_batch_stride = ((spec.flags & AFM_PF_GRAD_FLAG_MASK_BATCH) != 0u) ? n_atoms : 0ULL;
  sp.eps = single_eps;
  sp.eps_qk = single_eps;
  sp.w_qkv = pf_off_ptr(blk_ptr, so.w_qkvg);
  sp.q_b = pf_off_ptr<float>(blk_ptr, so.q_b);
  sp.g_b = pf_off_ptr<float>(blk_ptr, so.g_b);
  sp.o_w = pf_off_ptr(blk_ptr, so.o_w);
  sp.o_b = pf_off_ptr<float>(blk_ptr, so.o_b);
  sp.q_norm_s = pf_off_ptr<float>(blk_ptr, so.q_norm_s);
  sp.k_norm_s = pf_off_ptr<float>(blk_ptr, so.k_norm_s);
  sp.ffn_w_gate_up = pf_off_ptr(blk_ptr, st.w_ab);
  sp.ffn_w_down = pf_off_ptr(blk_ptr, st.w_out);
  sp.mod_w = pf_off_ptr(blk_ptr, so.swa_mod_w);
  sp.mod_b = pf_off_ptr<float>(blk_ptr, so.swa_mod_b);
  return sp;
}

inline int32_t grad_validate_call_common(
    const AfmPfGradCallV1* call,
    bool is_bwd,
    PfBlockLayout* out_blk,
    AfmPfSizes* out_sz,
    AfmPfGradSizesV1* out_gs) noexcept {
  if (!call || call->struct_bytes != sizeof(AfmPfGradCallV1)) return AFM_PF_ERR_INVALID_ARG;
  if (call->num_lora > 0u && !call->lora) return AFM_PF_ERR_INVALID_ARG;
  int32_t rc = AFM_PF_OK;
  if (!grad_validate_spec_and_layout(call->spec, call->cfg, out_blk, out_sz, &rc)) {
    return rc;
  }
  if (!call->x_primary || !call->y_or_dy_primary) return AFM_PF_ERR_INVALID_ARG;
  if (is_bwd && !call->dx_primary) return AFM_PF_ERR_INVALID_ARG;
  if (!grad_ptr_aligned(call->slab, AFM_PF_ALIGN) ||
      !grad_ptr_aligned(call->tape.ptr, AFM_PF_ALIGN) ||
      !grad_ptr_aligned(call->scratch.ptr, AFM_PF_ALIGN) ||
      !grad_ptr_aligned(call->cublas_ws.ptr, AFM_PF_ALIGN)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  rc = pf_grad_query_v1(call->spec, call->cfg, out_gs);
  if (rc != AFM_PF_OK) return rc;
  const uint64_t need_ws = is_bwd ? out_gs->bwd_scratch_bytes : out_gs->fwd_scratch_bytes;
  if (call->slab_bytes < out_sz->slab_bytes ||
      call->tape.bytes < out_gs->tape_bytes ||
      call->scratch.bytes < need_ws ||
      call->cublas_ws.bytes < AFM_PF_CUBLAS_WS_BYTES) {
    return AFM_PF_ERR_OOM;
  }
  if (grad_ranges_overlap(call->scratch.ptr, call->scratch.bytes, call->tape.ptr, call->tape.bytes) ||
      grad_ranges_overlap(call->scratch.ptr, call->scratch.bytes, call->slab, call->slab_bytes) ||
      grad_ranges_overlap(call->tape.ptr, call->tape.bytes, call->slab, call->slab_bytes) ||
      grad_ranges_overlap(call->cublas_ws.ptr, call->cublas_ws.bytes, call->scratch.ptr, call->scratch.bytes) ||
      grad_ranges_overlap(call->cublas_ws.ptr, call->cublas_ws.bytes, call->tape.ptr, call->tape.bytes) ||
      grad_ranges_overlap(call->cublas_ws.ptr, call->cublas_ws.bytes, call->slab, call->slab_bytes)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  return AFM_PF_OK;
}

inline int32_t grad_d2d(void* dst, const void* src, uint64_t bytes, cudaStream_t s) noexcept {
  if (bytes == 0ULL || dst == src) return AFM_PF_OK;
  return (cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice, s) ==
          cudaSuccess)
             ? AFM_PF_OK
             : AFM_PF_ERR_CUDA;
}

#endif  // AFM_PF_BWD_HAS_CUDA

}  // namespace

uint32_t pf_grad_version_v1() noexcept {
  return AFM_PF_GRAD_VERSION;
}

int32_t pf_grad_route_stats_v1(AfmPfGradRouteStatsV1* out_stats, uint32_t reset) noexcept {
  if (!out_stats) return AFM_PF_ERR_INVALID_ARG;
  if (out_stats->struct_bytes != 0u && out_stats->struct_bytes != sizeof(AfmPfGradRouteStatsV1)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  PfTriAttnBwdRouteStats s{};
  pf_triattn_bwd_get_route_stats(&s, reset != 0u);
  out_stats->struct_bytes = sizeof(AfmPfGradRouteStatsV1);
  out_stats->last_kind = reset ? g_last_grad_kind.exchange(0u, std::memory_order_relaxed)
                               : g_last_grad_kind.load(std::memory_order_relaxed);
  out_stats->last_route_reason = s.last_route_reason;
  out_stats->reserved_u32 = 0u;
  out_stats->tc_path_hits = s.tc_path_hits;
  out_stats->scalar_fallback_hits = s.scalar_fallback_hits;
  out_stats->fast_f1_hits = s.fast_f1_hits;
  out_stats->wide_f1_hits = s.wide_f1_hits;
  out_stats->scalar_f1_hits = s.scalar_f1_hits;
  out_stats->fused_dbwb_hits = s.fused_dbwb_hits;
  return AFM_PF_OK;
}

int32_t pf_grad_query_v1(
    const AfmPfGradSpecV1* spec,
    const AfmPfConfig* cfg,
    AfmPfGradSizesV1* out_sizes) noexcept {
  if (!out_sizes) return AFM_PF_ERR_INVALID_ARG;
  *out_sizes = AfmPfGradSizesV1{};
  out_sizes->struct_bytes = sizeof(AfmPfGradSizesV1);
  out_sizes->cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;

  PfBlockLayout blk{};
  AfmPfSizes sz{};
  int32_t rc = AFM_PF_OK;
  if (!grad_validate_spec_and_layout(spec, cfg, &blk, &sz, &rc)) {
    out_sizes->status = rc;
    return rc;
  }

  uint32_t rcaps = AFM_PF_GRAD_RCAP_SEGMENTED_REPLAY | AFM_PF_GRAD_RCAP_ZERO_ATOMIC |
                   AFM_PF_GRAD_RCAP_LORA_HOOK;
  if (blk.has_ta && cfg->H_tri > 0u && cfg->D_tri > 0u &&
      pf_triattn_bwd_classify_route(cfg->L, cfg->C_z, cfg->H_tri, cfg->D_tri) ==
          AFM_PF_GRAD_TA_FB_NONE) {
    rcaps |= AFM_PF_GRAD_RCAP_WIDE_TC_TRIATTN;
  }

  const uint32_t B = cfg->B_samples ? cfg->B_samples : 1u;
  const uint32_t n_atoms = spec->n_atoms ? spec->n_atoms : cfg->L;

  if (spec->kind == AFM_PF_GRAD_KIND_PAIRFORMER) {
    if (B != 1u) {
      out_sizes->status = AFM_PF_ERR_INVALID_ARG;
      return AFM_PF_ERR_INVALID_ARG;
    }
    PfBwdSegmentedPlanV1 seg{};
    rc = pf_bwd_segmented_plan_v1(
        cfg->num_blocks, spec->segment_blocks, cfg->L, cfg->C_z, cfg->C_s,
        blk.has_single, &seg, cfg->H_tri * cfg->D_tri, /*save_o_res=*/0u);
    if (rc != AFM_PF_OK) {
      out_sizes->status = rc;
      return rc;
    }
    const uint64_t n_z_slots =
        4ULL + (blk.has_tm ? 2ULL : 0ULL) + (blk.has_ta ? 2ULL : 0ULL) + (blk.has_single ? 1ULL : 0ULL);
    const uint64_t n_s_slots = blk.has_single ? 4ULL : 0ULL;
    uint64_t fwd_sub = 0ULL, bwd_sub = 0ULL;
    if (!grad_pair_fwd_sub_bytes(*cfg, blk, /*include_single=*/true, &fwd_sub) ||
        !grad_pair_bwd_sub_bytes(*cfg, blk, /*include_single=*/true, &bwd_sub)) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    const uint64_t max_sub = (bwd_sub > fwd_sub) ? bwd_sub : fwd_sub;
    uint64_t s_bwd_fixed = 0ULL, s_fwd_fixed = 0ULL, bwd_ws = 0ULL, fwd_ws = 0ULL;
    if (!bwd_detail::chk_mul(seg.z_bytes, n_z_slots, &bwd_ws) ||
        !bwd_detail::chk_mul(seg.s_bytes, n_s_slots, &s_bwd_fixed) ||
        !bwd_detail::chk_add(bwd_ws, s_bwd_fixed, &bwd_ws) ||
        !bwd_detail::chk_add(bwd_ws, max_sub, &bwd_ws) ||
        !bwd_detail::chk_align256(bwd_ws, &bwd_ws) ||
        !bwd_detail::chk_mul(seg.z_bytes, 3ULL, &fwd_ws) ||
        !bwd_detail::chk_mul(seg.s_bytes, 2ULL, &s_fwd_fixed) ||
        !bwd_detail::chk_add(fwd_ws, s_fwd_fixed, &fwd_ws) ||
        !bwd_detail::chk_add(fwd_ws, fwd_sub, &fwd_ws) ||
        !bwd_detail::chk_align256(fwd_ws, &fwd_ws)) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    out_sizes->tape_bytes = seg.total_tape_bytes;
    out_sizes->fwd_scratch_bytes = fwd_ws;
    out_sizes->bwd_scratch_bytes = bwd_ws;
    out_sizes->num_segments = seg.num_segments;
    out_sizes->boundary_slots = seg.num_boundary_slots;
    out_sizes->intra_slots = seg.num_intra_slots;
    out_sizes->route_caps = rcaps;
    out_sizes->full_t0_tape_bytes = seg.full_t0_tape_bytes;
    out_sizes->plan_hash_u64 = seg.plan_hash_u64;
    out_sizes->o_res_bytes = 0ULL;
    out_sizes->status = AFM_PF_OK;
    return AFM_PF_OK;
  }

  if (spec->kind == AFM_PF_GRAD_KIND_MSA) {
    uint64_t z_b = 0ULL, m_b = 0ULL, slot_b = 0ULL;
    uint64_t L2 = 0ULL, SL = 0ULL;
    if (!bwd_detail::chk_mul(cfg->L, cfg->L, &L2) ||
        !bwd_detail::chk_mul(cfg->N_msa, cfg->L, &SL) ||
        !bwd_detail::chk_mul3(L2, cfg->C_z, 2ULL, &z_b) || !bwd_detail::chk_align256(z_b, &z_b) ||
        !bwd_detail::chk_mul3(SL, cfg->C_m, 2ULL, &m_b) || !bwd_detail::chk_align256(m_b, &m_b) ||
        !bwd_detail::chk_add(z_b, m_b, &slot_b) || !bwd_detail::chk_align256(slot_b, &slot_b)) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    uint32_t n_seg = 0u, k = 0u;
    uint64_t tape_b = 0ULL, full_t0 = 0ULL, ph = 0ULL;
    if (!grad_compute_linear_seg_tape(
            cfg->num_blocks, spec->segment_blocks, slot_b, spec->kind, cfg->L, cfg->N_msa,
            &n_seg, &k, &tape_b, &full_t0, &ph)) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    uint64_t fwd_sub = 0ULL, bwd_sub = 0ULL;
    if (!grad_msa_fwd_sub_bytes(*cfg, blk, &fwd_sub) ||
        !grad_pair_bwd_sub_bytes(*cfg, blk, /*include_single=*/false, &bwd_sub)) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    const uint64_t opm_bwd = pf_opm_bwd_scratch_bytes(cfg->L, cfg->N_msa, cfg->C_m, cfg->C_z, kPfOpmC);
    const uint64_t pwa_bwd = pf_msa_pwa_bwd_scratch_bytes(cfg->L, cfg->N_msa, cfg->C_m, cfg->C_z, cfg->H_m, cfg->D_m);
    const uint64_t tr_bwd = pf_trans_swiglu_bwd_scratch_bytes(
        SL, blk.msa_trans.C, blk.msa_trans.H, blk.msa_trans.is_swiglu ? 1u : 0u, 0u);
    if (opm_bwd == 0ULL || pwa_bwd == 0ULL || tr_bwd == 0ULL) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    uint64_t max_sub = std::max(fwd_sub, bwd_sub);
    max_sub = std::max(max_sub, opm_bwd);
    max_sub = std::max(max_sub, pwa_bwd);
    max_sub = std::max(max_sub, tr_bwd);
    uint64_t z8 = 0ULL, m5 = 0ULL, z4 = 0ULL, m3 = 0ULL, bwd_fixed = 0ULL, fwd_fixed = 0ULL;
    uint64_t bwd_ws = 0ULL, fwd_ws = 0ULL;
    // Outer 2Z+2M ping-pong + inner 2Z+M fwd / 6Z+3M bwd replay buffers, THEN max subkernel ws.
    if (!bwd_detail::chk_mul(8ULL, z_b, &z8) ||
        !bwd_detail::chk_mul(5ULL, m_b, &m5) ||
        !bwd_detail::chk_add(z8, m5, &bwd_fixed) ||
        !bwd_detail::chk_add(bwd_fixed, max_sub, &bwd_ws) ||
        !bwd_detail::chk_align256(bwd_ws, &bwd_ws) ||
        !bwd_detail::chk_mul(4ULL, z_b, &z4) ||
        !bwd_detail::chk_mul(3ULL, m_b, &m3) ||
        !bwd_detail::chk_add(z4, m3, &fwd_fixed) ||
        !bwd_detail::chk_add(fwd_fixed, fwd_sub, &fwd_ws) ||
        !bwd_detail::chk_align256(fwd_ws, &fwd_ws)) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    out_sizes->tape_bytes = tape_b;
    out_sizes->fwd_scratch_bytes = fwd_ws;
    out_sizes->bwd_scratch_bytes = bwd_ws;
    out_sizes->num_segments = n_seg;
    out_sizes->boundary_slots = n_seg;
    out_sizes->intra_slots = k;
    out_sizes->route_caps = rcaps;
    out_sizes->full_t0_tape_bytes = full_t0;
    out_sizes->plan_hash_u64 = ph;
    out_sizes->status = AFM_PF_OK;
    return AFM_PF_OK;
  }

  if (spec->kind == AFM_PF_GRAD_KIND_DIFF) {
    const uint32_t Cc = grad_resolve_c_s_cond(*spec, *cfg, cfg->C_s);
    const uint32_t Hf = blk.single_trans.H
                            ? blk.single_trans.H
                            : (cfg->C_s * afm_pf_get_single_trans_factor(cfg));
    const uint8_t ffn_mode = grad_resolve_diff_ffn_mode(*spec, *cfg);
    const uint8_t precomp_bias =
        ((spec->flags & AFM_PF_GRAD_FLAG_PRECOMP_BIAS) != 0u ||
         (cfg->op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL)
            ? 1u
            : 0u;
    uint64_t a_b = 0ULL, a2 = 0ULL;
    if (!bwd_detail::chk_mul4(B, cfg->L, cfg->C_s, 2ULL, &a_b) || !bwd_detail::chk_align256(a_b, &a_b) ||
        !bwd_detail::chk_mul(2ULL, a_b, &a2)) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    const uint64_t blk_ws = pf_diff_block_bwd_scratch_bytes(
        B, cfg->L, cfg->C_s, Cc, cfg->C_z, cfg->H_s, cfg->D_s, Hf,
        (ffn_mode == 1u) ? 1u : 0u, precomp_bias);
    uint32_t n_seg = 0u, k = 0u;
    uint64_t tape_b = 0ULL, full_t0 = 0ULL, ph = 0ULL, tot_ws = 0ULL;
    if (blk_ws == 0ULL ||
        !grad_compute_linear_seg_tape(
            cfg->num_blocks, spec->segment_blocks, a_b, spec->kind, cfg->L, B,
            &n_seg, &k, &tape_b, &full_t0, &ph) ||
        !bwd_detail::chk_add(a2, blk_ws, &tot_ws) ||
        !bwd_detail::chk_align256(tot_ws, &tot_ws)) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    out_sizes->tape_bytes = tape_b;
    out_sizes->fwd_scratch_bytes = tot_ws;
    out_sizes->bwd_scratch_bytes = tot_ws;
    out_sizes->num_segments = n_seg;
    out_sizes->boundary_slots = n_seg;
    out_sizes->intra_slots = k;
    out_sizes->route_caps = rcaps;
    out_sizes->full_t0_tape_bytes = full_t0;
    out_sizes->plan_hash_u64 = ph;
    out_sizes->status = AFM_PF_OK;
    return AFM_PF_OK;
  }

  if (spec->kind == AFM_PF_GRAD_KIND_ATOM_WINDOW) {
    const uint32_t Cc = grad_resolve_c_s_cond(*spec, *cfg, cfg->C_s);
    const uint32_t Hf = blk.single_trans.H
                            ? blk.single_trans.H
                            : (cfg->C_s * afm_pf_get_single_trans_factor(cfg));
    const uint32_t W = grad_atom_num_windows(n_atoms);
    const uint8_t precomp_bias =
        ((spec->flags & AFM_PF_GRAD_FLAG_PRECOMP_BIAS) != 0u ||
         (cfg->op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL)
            ? 1u
            : 0u;
    const uint8_t ffn_mode = grad_resolve_diff_ffn_mode(*spec, *cfg);
    uint64_t a_b = 0ULL, a2 = 0ULL;
    if (!bwd_detail::chk_mul4(B, n_atoms, cfg->C_s, 2ULL, &a_b) || !bwd_detail::chk_align256(a_b, &a_b) ||
        !bwd_detail::chk_mul(2ULL, a_b, &a2)) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    const uint64_t blk_ws = pf_atom_window_block_bwd_scratch_bytes(
        B, n_atoms, W, cfg->C_s, Cc, cfg->C_z, cfg->H_s, cfg->D_s, Hf,
        spec->kv_mode, ffn_mode, precomp_bias);
    uint32_t n_seg = 0u, k = 0u;
    uint64_t tape_b = 0ULL, full_t0 = 0ULL, ph = 0ULL, tot_ws = 0ULL;
    if (blk_ws == 0ULL ||
        !grad_compute_linear_seg_tape(
            cfg->num_blocks, spec->segment_blocks, a_b, spec->kind, n_atoms, B,
            &n_seg, &k, &tape_b, &full_t0, &ph) ||
        !bwd_detail::chk_add(a2, blk_ws, &tot_ws) ||
        !bwd_detail::chk_align256(tot_ws, &tot_ws)) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    out_sizes->tape_bytes = tape_b;
    out_sizes->fwd_scratch_bytes = tot_ws;
    out_sizes->bwd_scratch_bytes = tot_ws;
    out_sizes->num_segments = n_seg;
    out_sizes->boundary_slots = n_seg;
    out_sizes->intra_slots = k;
    out_sizes->route_caps = rcaps;
    out_sizes->full_t0_tape_bytes = full_t0;
    out_sizes->plan_hash_u64 = ph;
    out_sizes->status = AFM_PF_OK;
    return AFM_PF_OK;
  }

  // AFM_PF_GRAD_KIND_ATOM_SWA
  {
    const uint32_t Cc = grad_resolve_c_s_cond(*spec, *cfg, cfg->C_s);
    const uint32_t Hf = blk.single_trans.H
                            ? blk.single_trans.H
                            : (cfg->C_s * afm_pf_get_single_trans_factor(cfg));
    const uint8_t mod_pre = ((spec->flags & AFM_PF_GRAD_FLAG_USE_MOD_PRECOMP) != 0u) ? 1u : 0u;
    const uint8_t mod_bcast = ((spec->flags & AFM_PF_GRAD_FLAG_MOD_BCAST_B) != 0u) ? 1u : 0u;
    uint64_t a_b = 0ULL, a2 = 0ULL;
    if (!bwd_detail::chk_mul4(B, n_atoms, cfg->C_s, 2ULL, &a_b) || !bwd_detail::chk_align256(a_b, &a_b) ||
        !bwd_detail::chk_mul(2ULL, a_b, &a2)) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    const uint64_t blk_ws = pf_atom_swa_block_bwd_scratch_bytes(
        B, n_atoms, cfg->C_s, Cc, cfg->H_s, cfg->D_s, Hf,
        spec->has_gate, mod_pre, mod_bcast);
    uint32_t n_seg = 0u, k = 0u;
    uint64_t tape_b = 0ULL, full_t0 = 0ULL, ph = 0ULL, tot_ws = 0ULL;
    if (blk_ws == 0ULL ||
        !grad_compute_linear_seg_tape(
            cfg->num_blocks, spec->segment_blocks, a_b, spec->kind, n_atoms, B,
            &n_seg, &k, &tape_b, &full_t0, &ph) ||
        !bwd_detail::chk_add(a2, blk_ws, &tot_ws) ||
        !bwd_detail::chk_align256(tot_ws, &tot_ws)) {
      out_sizes->status = AFM_PF_ERR_OVERFLOW;
      return AFM_PF_ERR_OVERFLOW;
    }
    out_sizes->tape_bytes = tape_b;
    out_sizes->fwd_scratch_bytes = tot_ws;
    out_sizes->bwd_scratch_bytes = tot_ws;
    out_sizes->num_segments = n_seg;
    out_sizes->boundary_slots = n_seg;
    out_sizes->intra_slots = k;
    out_sizes->route_caps = rcaps;
    out_sizes->full_t0_tape_bytes = full_t0;
    out_sizes->plan_hash_u64 = ph;
    out_sizes->status = AFM_PF_OK;
    return AFM_PF_OK;
  }
}

int32_t pf_grad_save_v1(const AfmPfGradCallV1* call, void* stream) noexcept {
#if !AFM_PF_BWD_HAS_CUDA
  PfBlockLayout blk{};
  AfmPfSizes sz{};
  AfmPfGradSizesV1 gs{};
  if (!call || call->struct_bytes != sizeof(AfmPfGradCallV1)) return AFM_PF_ERR_INVALID_ARG;
  int32_t rc = AFM_PF_OK;
  if (!grad_validate_spec_and_layout(call->spec, call->cfg, &blk, &sz, &rc)) return rc;
  (void)gs;
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  PfBlockLayout blk{};
  AfmPfSizes sz{};
  AfmPfGradSizesV1 gs{};
  int32_t rc = grad_validate_call_common(call, false, &blk, &sz, &gs);
  if (rc != AFM_PF_OK) return rc;

  const AfmPfGradSpecV1& spec = *call->spec;
  const AfmPfConfig& cfg = *call->cfg;
  g_last_grad_kind.store(spec.kind, std::memory_order_relaxed);
  const auto s = static_cast<cudaStream_t>(stream);
  const int dev = grad_current_dev();
  if (dev < 0) return AFM_PF_ERR_CUDA;

  const auto* slab = static_cast<const uint8_t*>(call->slab);
  auto* tape = static_cast<uint8_t*>(call->tape.ptr);
  auto* ws = static_cast<uint8_t*>(call->scratch.ptr);
  const uint64_t ws_cap = call->scratch.bytes & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
  const auto* seq_m = static_cast<const uint8_t*>(call->seq_mask_u8);
  const auto* pair_m = static_cast<const uint8_t*>(call->pair_mask_2d_u8);
  const auto* msa_m = static_cast<const uint8_t*>(call->msa_mask_u8);
  const auto* seq_w = static_cast<const float*>(call->seq_weights_f32);
  const float pair_eps = grad_resolve_eps(cfg.norm_pair, cfg.ln_eps_f32);
  const float single_eps = grad_resolve_eps(cfg.norm_single, cfg.ln_eps_f32);
  const float msa_eps = grad_resolve_eps(cfg.norm_msa, cfg.ln_eps_f32);
  const float mask_bias = (cfg.model_kind == AFM_PF_MODEL_BOLTZ2) ? -1e6f : -1e9f;
  const uint32_t k = gs.intra_slots;
  const uint32_t B = cfg.B_samples ? cfg.B_samples : 1u;
  const uint32_t n_atoms = spec.n_atoms ? spec.n_atoms : cfg.L;

  if (spec.kind == AFM_PF_GRAD_KIND_PAIRFORMER) {
    if (blk.has_single && (!call->x_aux || !call->y_or_dy_aux)) return AFM_PF_ERR_INVALID_ARG;
    const uint64_t z_raw_b = static_cast<uint64_t>(cfg.L) * cfg.L * cfg.C_z * 2ULL;
    const uint64_t s_raw_b = blk.has_single ? static_cast<uint64_t>(cfg.L) * cfg.C_s * 2ULL : 0ULL;
    const uint64_t z_b = pf_align256(z_raw_b);
    const uint64_t s_b = blk.has_single ? pf_align256(s_raw_b) : 0ULL;
    const uint64_t slot_b = pf_align256(z_b + s_b);
    uint8_t* z_buf[2] = {ws, ws + z_b};
    uint8_t* z_tmp = ws + 2ULL * z_b;
    uint8_t* s_buf[2] = {blk.has_single ? (ws + 3ULL * z_b) : nullptr,
                         blk.has_single ? (ws + 3ULL * z_b + s_b) : nullptr};
    uint8_t* sub_ws = ws + 3ULL * z_b + 2ULL * s_b;
    const uint64_t sub_rem = ws_cap - (3ULL * z_b + 2ULL * s_b);

    for (uint32_t b = 0u; b < cfg.num_blocks; ++b) {
      const void* zi = (b == 0u) ? call->x_primary : z_buf[(b - 1u) & 1u];
      const void* si = blk.has_single ? ((b == 0u) ? call->x_aux : s_buf[(b - 1u) & 1u]) : nullptr;
      void* zo = (b + 1u == cfg.num_blocks) ? call->y_or_dy_primary : z_buf[b & 1u];
      void* so = blk.has_single ? ((b + 1u == cfg.num_blocks) ? call->y_or_dy_aux : s_buf[b & 1u]) : nullptr;
      if ((b % k) == 0u) {
        uint8_t* slot = tape + static_cast<uint64_t>(b / k) * slot_b;
        rc = grad_d2d(slot, zi, z_raw_b, s);
        if (rc != AFM_PF_OK) return rc;
        if (blk.has_single) {
          rc = grad_d2d(slot + z_b, si, s_raw_b, s);
          if (rc != AFM_PF_OK) return rc;
        }
      }
      const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
      const PfPairBlockBwdParams bp = grad_fill_pair_block(cfg, blk, blk_ptr, pair_eps, single_eps, mask_bias);
      rc = grad_pair_block_fwd_replay(
          bp, zi, si, zo, so, seq_m, pair_m, z_raw_b, s_raw_b, z_tmp, sub_ws, sub_rem,
          call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;
    }
    return AFM_PF_OK;
  }

  if (spec.kind == AFM_PF_GRAD_KIND_MSA) {
    if (!call->x_aux || !call->y_or_dy_aux) return AFM_PF_ERR_INVALID_ARG;
    const uint64_t z_raw_b = static_cast<uint64_t>(cfg.L) * cfg.L * cfg.C_z * 2ULL;
    const uint64_t m_raw_b = static_cast<uint64_t>(cfg.N_msa) * cfg.L * cfg.C_m * 2ULL;
    const uint64_t z_b = pf_align256(z_raw_b);
    const uint64_t m_b = pf_align256(m_raw_b);
    const uint64_t slot_b = pf_align256(z_b + m_b);
    uint8_t* z_buf[2] = {ws, ws + z_b};
    uint8_t* m_buf[2] = {ws + 2ULL * z_b, ws + 2ULL * z_b + m_b};
    uint8_t* sub_ws = ws + 2ULL * z_b + 2ULL * m_b;
    const uint64_t sub_rem = ws_cap - (2ULL * z_b + 2ULL * m_b);
    for (uint32_t b = 0u; b < cfg.num_blocks; ++b) {
      const void* mi = (b == 0u) ? call->x_primary : m_buf[(b - 1u) & 1u];
      const void* zi = (b == 0u) ? call->x_aux : z_buf[(b - 1u) & 1u];
      void* mo = (b + 1u == cfg.num_blocks) ? call->y_or_dy_primary : m_buf[b & 1u];
      void* zo = (b + 1u == cfg.num_blocks) ? call->y_or_dy_aux : z_buf[b & 1u];
      if ((b % k) == 0u) {
        uint8_t* slot = tape + static_cast<uint64_t>(b / k) * slot_b;
        rc = grad_d2d(slot, mi, m_raw_b, s);
        if (rc != AFM_PF_OK) return rc;
        rc = grad_d2d(slot + m_b, zi, z_raw_b, s);
        if (rc != AFM_PF_OK) return rc;
      }
      const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
      const PfMsaBlockBwdParams mp = grad_fill_msa_block(spec, cfg, blk, blk_ptr, b, msa_eps, pair_eps, mask_bias);
      rc = pf_msa_block_fwd_replay_launch(
          mp, mi, zi, seq_m, msa_m, pair_m, seq_w, mo, zo, sub_ws, sub_rem,
          call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;
    }
    return AFM_PF_OK;
  }

  if (spec.kind == AFM_PF_GRAD_KIND_DIFF) {
    if (!call->x_cond) return AFM_PF_ERR_INVALID_ARG;
    const uint64_t a_raw_b = static_cast<uint64_t>(B) * cfg.L * cfg.C_s * 2ULL;
    const uint64_t a_b = pf_align256(a_raw_b);
    uint8_t* a_buf[2] = {ws, ws + a_b};
    uint8_t* sub_ws = ws + 2ULL * a_b;
    const uint64_t sub_rem = ws_cap - 2ULL * a_b;
    const bool per_blk_bias = ((spec.flags & AFM_PF_GRAD_FLAG_PER_BLOCK_BIAS) != 0u ||
                               (cfg.op_flags & AFM_PF_OP_SINGLE_PER_BLOCK_BIAS) != 0ULL);
    const uint64_t bias_blk_b = static_cast<uint64_t>(cfg.H_s) * cfg.L * cfg.L * 2ULL;
    for (uint32_t b = 0u; b < cfg.num_blocks; ++b) {
      const void* ai = (b == 0u) ? call->x_primary : a_buf[(b - 1u) & 1u];
      void* ao = (b + 1u == cfg.num_blocks) ? call->y_or_dy_primary : a_buf[b & 1u];
      if ((b % k) == 0u) {
        rc = grad_d2d(tape + static_cast<uint64_t>(b / k) * a_b, ai, a_raw_b, s);
        if (rc != AFM_PF_OK) return rc;
      }
      const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
      const PfDiffBlockBwdParams dp = grad_fill_diff_block(spec, cfg, blk, blk_ptr, single_eps, pair_eps, mask_bias);
      const void* bias_b = (call->x_bias && per_blk_bias)
                               ? (static_cast<const uint8_t*>(call->x_bias) + static_cast<uint64_t>(b) * bias_blk_b)
                               : call->x_bias;
      rc = pf_diff_block_fwd_replay_launch(
          dp, ai, call->x_cond, call->x_aux, bias_b, seq_m, pair_m, ao,
          sub_ws, sub_rem, call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;
    }
    return AFM_PF_OK;
  }

  if (spec.kind == AFM_PF_GRAD_KIND_ATOM_WINDOW) {
    if (!call->x_cond) return AFM_PF_ERR_INVALID_ARG;
    const uint64_t a_raw_b = static_cast<uint64_t>(B) * n_atoms * cfg.C_s * 2ULL;
    const uint64_t a_b = pf_align256(a_raw_b);
    uint8_t* a_buf[2] = {ws, ws + a_b};
    uint8_t* sub_ws = ws + 2ULL * a_b;
    const uint64_t sub_rem = ws_cap - 2ULL * a_b;
    const auto* q_ws = static_cast<const int32_t*>(call->msa_mask_u8);
    const auto* k_ws = static_cast<const int32_t*>(call->seq_weights_f32);
    const uint32_t W = grad_atom_num_windows(n_atoms);
    const bool per_blk_bias = ((spec.flags & AFM_PF_GRAD_FLAG_PER_BLOCK_BIAS) != 0u);
    const uint64_t bias_blk_b = static_cast<uint64_t>(W) * cfg.H_s * 32ULL * 128ULL * 2ULL;
    for (uint32_t b = 0u; b < cfg.num_blocks; ++b) {
      const void* ai = (b == 0u) ? call->x_primary : a_buf[(b - 1u) & 1u];
      void* ao = (b + 1u == cfg.num_blocks) ? call->y_or_dy_primary : a_buf[b & 1u];
      if ((b % k) == 0u) {
        rc = grad_d2d(tape + static_cast<uint64_t>(b / k) * a_b, ai, a_raw_b, s);
        if (rc != AFM_PF_OK) return rc;
      }
      const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
      const PfAtomWindowBlockBwdParams ap =
          grad_fill_aw_block(spec, cfg, blk, blk_ptr, n_atoms, single_eps, pair_eps, mask_bias);
      const void* bias_b = (call->x_bias && per_blk_bias)
                               ? (static_cast<const uint8_t*>(call->x_bias) + static_cast<uint64_t>(b) * bias_blk_b)
                               : call->x_bias;
      rc = pf_atom_window_block_fwd_replay_launch(
          ap, ai, call->x_cond, call->x_aux, bias_b, q_ws, k_ws, seq_m, ao,
          sub_ws, sub_rem, call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;
    }
    return AFM_PF_OK;
  }

  // AFM_PF_GRAD_KIND_ATOM_SWA
  {
    if (!call->x_aux) return AFM_PF_ERR_INVALID_ARG;
    const uint64_t a_raw_b = static_cast<uint64_t>(B) * n_atoms * cfg.C_s * 2ULL;
    const uint64_t a_b = pf_align256(a_raw_b);
    uint8_t* a_buf[2] = {ws, ws + a_b};
    uint8_t* sub_ws = ws + 2ULL * a_b;
    const uint64_t sub_rem = ws_cap - 2ULL * a_b;
    const bool mod_pre = ((spec.flags & AFM_PF_GRAD_FLAG_USE_MOD_PRECOMP) != 0u);
    const bool mod_bcast = ((spec.flags & AFM_PF_GRAD_FLAG_MOD_BCAST_B) != 0u);
    const uint64_t U = mod_bcast ? static_cast<uint64_t>(n_atoms) : (static_cast<uint64_t>(B) * n_atoms);
    const uint64_t mod_blk_b = U * 6ULL * cfg.C_s * 2ULL;
    for (uint32_t b = 0u; b < cfg.num_blocks; ++b) {
      const void* ai = (b == 0u) ? call->x_primary : a_buf[(b - 1u) & 1u];
      void* ao = (b + 1u == cfg.num_blocks) ? call->y_or_dy_primary : a_buf[b & 1u];
      if ((b % k) == 0u) {
        rc = grad_d2d(tape + static_cast<uint64_t>(b / k) * a_b, ai, a_raw_b, s);
        if (rc != AFM_PF_OK) return rc;
      }
      const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
      const PfAtomSwaBlockBwdParams sp = grad_fill_swa_block(spec, cfg, blk, blk_ptr, n_atoms, single_eps);
      const void* mod_b = mod_pre
                              ? (static_cast<const uint8_t*>(call->x_aux) + static_cast<uint64_t>(b) * mod_blk_b)
                              : call->x_aux;
      rc = pf_atom_swa_block_fwd_replay_launch(
          sp, ai, mod_b, call->x_cond, call->x_bias, seq_m, ao,
          sub_ws, sub_rem, call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;
    }
    return AFM_PF_OK;
  }
#endif  // AFM_PF_BWD_HAS_CUDA
}

int32_t pf_grad_bwd_v1(const AfmPfGradCallV1* call, void* stream) noexcept {
#if !AFM_PF_BWD_HAS_CUDA
  PfBlockLayout blk{};
  AfmPfSizes sz{};
  if (!call || call->struct_bytes != sizeof(AfmPfGradCallV1)) return AFM_PF_ERR_INVALID_ARG;
  int32_t rc = AFM_PF_OK;
  if (!grad_validate_spec_and_layout(call->spec, call->cfg, &blk, &sz, &rc)) return rc;
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  PfBlockLayout blk{};
  AfmPfSizes sz{};
  AfmPfGradSizesV1 gs{};
  int32_t rc = grad_validate_call_common(call, true, &blk, &sz, &gs);
  if (rc != AFM_PF_OK) return rc;

  const AfmPfGradSpecV1& spec = *call->spec;
  const AfmPfConfig& cfg = *call->cfg;
  g_last_grad_kind.store(spec.kind, std::memory_order_relaxed);
  const auto s = static_cast<cudaStream_t>(stream);
  const int dev = grad_current_dev();
  if (dev < 0) return AFM_PF_ERR_CUDA;

  const auto* slab = static_cast<const uint8_t*>(call->slab);
  auto* tape = static_cast<uint8_t*>(call->tape.ptr);
  auto* ws = static_cast<uint8_t*>(call->scratch.ptr);
  const uint64_t ws_cap = call->scratch.bytes & ~(static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL);
  const auto* seq_m = static_cast<const uint8_t*>(call->seq_mask_u8);
  const auto* pair_m = static_cast<const uint8_t*>(call->pair_mask_2d_u8);
  const auto* msa_m = static_cast<const uint8_t*>(call->msa_mask_u8);
  const auto* seq_w = static_cast<const float*>(call->seq_weights_f32);
  const float pair_eps = grad_resolve_eps(cfg.norm_pair, cfg.ln_eps_f32);
  const float single_eps = grad_resolve_eps(cfg.norm_single, cfg.ln_eps_f32);
  const float msa_eps = grad_resolve_eps(cfg.norm_msa, cfg.ln_eps_f32);
  const float mask_bias = (cfg.model_kind == AFM_PF_MODEL_BOLTZ2) ? -1e6f : -1e9f;
  const uint32_t n_seg = gs.num_segments;
  const uint32_t k = gs.intra_slots;
  const uint32_t B = cfg.B_samples ? cfg.B_samples : 1u;
  const uint32_t n_atoms = spec.n_atoms ? spec.n_atoms : cfg.L;
  const bool accum_dx_init = ((spec.flags & AFM_PF_GRAD_FLAG_ACCUM_DX) != 0u);

  if (spec.kind == AFM_PF_GRAD_KIND_PAIRFORMER) {
    if (blk.has_single && (!call->y_or_dy_aux || !call->dx_aux)) return AFM_PF_ERR_INVALID_ARG;
    const uint8_t save_o_res =
        ((spec.save_o_res != 0u) || ((spec.flags & AFM_PF_GRAD_FLAG_SAVE_O_RES) != 0u)) ? 1u : 0u;
    PfBwdSegmentedPlanV1 seg{};
    rc = pf_bwd_segmented_plan_v1(
        cfg.num_blocks, spec.segment_blocks, cfg.L, cfg.C_z, cfg.C_s,
        blk.has_single, &seg, cfg.H_tri * cfg.D_tri, save_o_res);
    if (rc != AFM_PF_OK) return rc;

    const uint64_t z_b = seg.z_bytes;
    const uint64_t s_b = seg.s_bytes;
    uint8_t* p = ws;
    uint8_t* dz_buf[2] = {p, p + z_b}; p += 2ULL * z_b;
    uint8_t* dz_tmp[2] = {p, p + z_b}; p += 2ULL * z_b;
    uint8_t* sub_z1 = nullptr; uint8_t* sub_z2 = nullptr;
    if (blk.has_tm) { sub_z1 = p; sub_z2 = p + z_b; p += 2ULL * z_b; }
    uint8_t* sub_z3 = nullptr; uint8_t* sub_z4 = nullptr;
    if (blk.has_ta) { sub_z3 = p; sub_z4 = p + z_b; p += 2ULL * z_b; }
    uint8_t* sub_z5 = nullptr;
    if (blk.has_single) { sub_z5 = p; p += z_b; }
    uint8_t* ds_buf[2] = {nullptr, nullptr};
    uint8_t* sub_s1 = nullptr; uint8_t* ds_tmp = nullptr;
    if (blk.has_single) {
      ds_buf[0] = p; ds_buf[1] = p + s_b;
      sub_s1 = p + 2ULL * s_b; ds_tmp = p + 3ULL * s_b;
      p += 4ULL * s_b;
    }
    const uint64_t sub_rem = ws_cap - static_cast<uint64_t>(p - ws);

    for (int32_t si = static_cast<int32_t>(n_seg) - 1; si >= 0; --si) {
      const uint32_t seg_idx = static_cast<uint32_t>(si);
      uint32_t b_start = 0u, b_end = 0u;
      pf_bwd_segment_range(seg, seg_idx, &b_start, &b_end);
      // Forward replay segment boundary[seg_idx] into intra_offs[0..b_end-b_start-1].
      rc = grad_d2d(tape + seg.intra_offs[0], tape + seg.boundary_offs[seg_idx], seg.slot_bytes, s);
      if (rc != AFM_PF_OK) return rc;
      for (uint32_t b = b_start; b + 1u < b_end; ++b) {
        uint8_t* in_slot = tape + seg.intra_offs[b - b_start];
        uint8_t* out_slot = tape + seg.intra_offs[b + 1u - b_start];
        const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
        const PfPairBlockBwdParams bp = grad_fill_pair_block(cfg, blk, blk_ptr, pair_eps, single_eps, mask_bias);
        rc = grad_pair_block_fwd_replay(
            bp, in_slot, blk.has_single ? (in_slot + z_b) : nullptr,
            out_slot, blk.has_single ? (out_slot + z_b) : nullptr,
            seq_m, pair_m, z_b, s_b, dz_tmp[1], p, sub_rem,
            call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
      // Backward across segment in reverse block order.
      for (int32_t bi = static_cast<int32_t>(b_end) - 1; bi >= static_cast<int32_t>(b_start); --bi) {
        const uint32_t b = static_cast<uint32_t>(bi);
        uint8_t* in_slot = tape + seg.intra_offs[b - b_start];
        const void* dz_in_cur = (b + 1u == cfg.num_blocks) ? call->y_or_dy_primary : dz_buf[(b + 1u) & 1u];
        void* dz_out_cur = (b == 0u) ? call->dx_primary : dz_buf[b & 1u];
        const void* ds_in_cur = blk.has_single
                                    ? ((b + 1u == cfg.num_blocks) ? call->y_or_dy_aux : ds_buf[(b + 1u) & 1u])
                                    : nullptr;
        void* ds_out_cur = blk.has_single ? ((b == 0u) ? call->dx_aux : ds_buf[b & 1u]) : nullptr;
        const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
        const PfPairBlockBwdParams bp = grad_fill_pair_block(cfg, blk, blk_ptr, pair_eps, single_eps, mask_bias);
        rc = pf_pair_block_bwd_internal(
            bp, in_slot, blk.has_single ? (in_slot + z_b) : nullptr,
            dz_in_cur, ds_in_cur, dz_out_cur, ds_out_cur, seq_m, pair_m,
            sub_z1, sub_z2, sub_z3, sub_z4, sub_z5, sub_s1,
            dz_tmp[0], ds_tmp, nullptr, p, sub_rem,
            call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
    }
  } else if (spec.kind == AFM_PF_GRAD_KIND_MSA) {
    if (!call->y_or_dy_aux || !call->dx_aux) return AFM_PF_ERR_INVALID_ARG;
    const uint64_t z_b = pf_align256(static_cast<uint64_t>(cfg.L) * cfg.L * cfg.C_z * 2ULL);
    const uint64_t m_b = pf_align256(static_cast<uint64_t>(cfg.N_msa) * cfg.L * cfg.C_m * 2ULL);
    const uint64_t slot_b = pf_align256(z_b + m_b);
    const uint64_t b_tot = static_cast<uint64_t>(n_seg) * slot_b;
    uint8_t* dz_buf[2] = {ws, ws + z_b};
    uint8_t* dm_buf[2] = {ws + 2ULL * z_b, ws + 2ULL * z_b + m_b};
    uint8_t* sub_ws = ws + 2ULL * z_b + 2ULL * m_b;
    const uint64_t sub_rem = ws_cap - (2ULL * z_b + 2ULL * m_b);
    for (int32_t si = static_cast<int32_t>(n_seg) - 1; si >= 0; --si) {
      const uint32_t b_start = static_cast<uint32_t>(si) * k;
      const uint32_t b_end = std::min(b_start + k, cfg.num_blocks);
      rc = grad_d2d(tape + b_tot, tape + static_cast<uint64_t>(si) * slot_b, slot_b, s);
      if (rc != AFM_PF_OK) return rc;
      for (uint32_t b = b_start; b + 1u < b_end; ++b) {
        uint8_t* in_slot = tape + b_tot + static_cast<uint64_t>(b - b_start) * slot_b;
        uint8_t* out_slot = tape + b_tot + static_cast<uint64_t>(b + 1u - b_start) * slot_b;
        const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
        const PfMsaBlockBwdParams mp = grad_fill_msa_block(spec, cfg, blk, blk_ptr, b, msa_eps, pair_eps, mask_bias);
        rc = pf_msa_block_fwd_replay_launch(
            mp, in_slot, in_slot + m_b, seq_m, msa_m, pair_m, seq_w,
            out_slot, out_slot + m_b, sub_ws, sub_rem,
            call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
      for (int32_t bi = static_cast<int32_t>(b_end) - 1; bi >= static_cast<int32_t>(b_start); --bi) {
        const uint32_t b = static_cast<uint32_t>(bi);
        uint8_t* in_slot = tape + b_tot + static_cast<uint64_t>(b - b_start) * slot_b;
        const void* dm_cur = (b + 1u == cfg.num_blocks) ? call->y_or_dy_primary : dm_buf[(b + 1u) & 1u];
        const void* dz_cur = (b + 1u == cfg.num_blocks) ? call->y_or_dy_aux : dz_buf[(b + 1u) & 1u];
        void* dm_next = (b == 0u) ? call->dx_primary : dm_buf[b & 1u];
        void* dz_next = (b == 0u) ? call->dx_aux : dz_buf[b & 1u];
        const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
        const PfMsaBlockBwdParams mp = grad_fill_msa_block(spec, cfg, blk, blk_ptr, b, msa_eps, pair_eps, mask_bias);
        rc = pf_msa_block_bwd_launch(
            mp, in_slot, in_slot + m_b, dm_cur, dz_cur, dm_next, dz_next,
            seq_m, msa_m, pair_m, seq_w, sub_ws, sub_rem,
            call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
    }
  } else if (spec.kind == AFM_PF_GRAD_KIND_DIFF) {
    if (!call->x_cond) return AFM_PF_ERR_INVALID_ARG;
    const uint64_t a_b = pf_align256(static_cast<uint64_t>(B) * cfg.L * cfg.C_s * 2ULL);
    const uint64_t b_tot = static_cast<uint64_t>(n_seg) * a_b;
    uint8_t* da_buf[2] = {ws, ws + a_b};
    uint8_t* sub_ws = ws + 2ULL * a_b;
    const uint64_t sub_rem = ws_cap - 2ULL * a_b;
    const bool per_blk_bias = ((spec.flags & AFM_PF_GRAD_FLAG_PER_BLOCK_BIAS) != 0u ||
                               (cfg.op_flags & AFM_PF_OP_SINGLE_PER_BLOCK_BIAS) != 0ULL);
    const uint64_t bias_blk_b = static_cast<uint64_t>(cfg.H_s) * cfg.L * cfg.L * 2ULL;
    for (int32_t si = static_cast<int32_t>(n_seg) - 1; si >= 0; --si) {
      const uint32_t b_start = static_cast<uint32_t>(si) * k;
      const uint32_t b_end = std::min(b_start + k, cfg.num_blocks);
      rc = grad_d2d(tape + b_tot, tape + static_cast<uint64_t>(si) * a_b, a_b, s);
      if (rc != AFM_PF_OK) return rc;
      for (uint32_t b = b_start; b + 1u < b_end; ++b) {
        uint8_t* in_slot = tape + b_tot + static_cast<uint64_t>(b - b_start) * a_b;
        uint8_t* out_slot = tape + b_tot + static_cast<uint64_t>(b + 1u - b_start) * a_b;
        const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
        const PfDiffBlockBwdParams dp = grad_fill_diff_block(spec, cfg, blk, blk_ptr, single_eps, pair_eps, mask_bias);
        const void* bias_b = (call->x_bias && per_blk_bias)
                                 ? (static_cast<const uint8_t*>(call->x_bias) + static_cast<uint64_t>(b) * bias_blk_b)
                                 : call->x_bias;
        rc = pf_diff_block_fwd_replay_launch(
            dp, in_slot, call->x_cond, call->x_aux, bias_b, seq_m, pair_m, out_slot,
            sub_ws, sub_rem, call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
      for (int32_t bi = static_cast<int32_t>(b_end) - 1; bi >= static_cast<int32_t>(b_start); --bi) {
        const uint32_t b = static_cast<uint32_t>(bi);
        const bool first_bwd = (b + 1u == cfg.num_blocks);
        uint8_t* in_slot = tape + b_tot + static_cast<uint64_t>(b - b_start) * a_b;
        const void* da_cur = first_bwd ? call->y_or_dy_primary : da_buf[(b + 1u) & 1u];
        void* da_next = (b == 0u) ? call->dx_primary : da_buf[b & 1u];
        const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
        PfDiffBlockBwdParams dp = grad_fill_diff_block(spec, cfg, blk, blk_ptr, single_eps, pair_eps, mask_bias);
        dp.accum_ds_cond = (!first_bwd || accum_dx_init) ? 1u : 0u;
        dp.accum_dz = (!first_bwd || accum_dx_init) ? 1u : 0u;
        dp.accum_dbias = per_blk_bias ? 0u : ((!first_bwd || accum_dx_init) ? 1u : 0u);
        const void* bias_b = (call->x_bias && per_blk_bias)
                                 ? (static_cast<const uint8_t*>(call->x_bias) + static_cast<uint64_t>(b) * bias_blk_b)
                                 : call->x_bias;
        void* dbias_b = (call->dx_bias && per_blk_bias)
                            ? (static_cast<uint8_t*>(call->dx_bias) + static_cast<uint64_t>(b) * bias_blk_b)
                            : call->dx_bias;
        rc = pf_diff_block_bwd_launch(
            dp, in_slot, call->x_cond, call->x_aux, bias_b,
            da_cur, da_next, call->dx_cond, call->dx_aux, dbias_b, seq_m, pair_m,
            sub_ws, sub_rem, call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
    }
  } else if (spec.kind == AFM_PF_GRAD_KIND_ATOM_WINDOW) {
    if (!call->x_cond) return AFM_PF_ERR_INVALID_ARG;
    const uint64_t a_b = pf_align256(static_cast<uint64_t>(B) * n_atoms * cfg.C_s * 2ULL);
    const uint64_t b_tot = static_cast<uint64_t>(n_seg) * a_b;
    uint8_t* da_buf[2] = {ws, ws + a_b};
    uint8_t* sub_ws = ws + 2ULL * a_b;
    const uint64_t sub_rem = ws_cap - 2ULL * a_b;
    const auto* q_ws = static_cast<const int32_t*>(call->msa_mask_u8);
    const auto* k_ws = static_cast<const int32_t*>(call->seq_weights_f32);
    const uint32_t W = grad_atom_num_windows(n_atoms);
    const bool per_blk_bias = ((spec.flags & AFM_PF_GRAD_FLAG_PER_BLOCK_BIAS) != 0u);
    const uint64_t bias_blk_b = static_cast<uint64_t>(W) * cfg.H_s * 32ULL * 128ULL * 2ULL;
    for (int32_t si = static_cast<int32_t>(n_seg) - 1; si >= 0; --si) {
      const uint32_t b_start = static_cast<uint32_t>(si) * k;
      const uint32_t b_end = std::min(b_start + k, cfg.num_blocks);
      rc = grad_d2d(tape + b_tot, tape + static_cast<uint64_t>(si) * a_b, a_b, s);
      if (rc != AFM_PF_OK) return rc;
      for (uint32_t b = b_start; b + 1u < b_end; ++b) {
        uint8_t* in_slot = tape + b_tot + static_cast<uint64_t>(b - b_start) * a_b;
        uint8_t* out_slot = tape + b_tot + static_cast<uint64_t>(b + 1u - b_start) * a_b;
        const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
        const PfAtomWindowBlockBwdParams ap =
            grad_fill_aw_block(spec, cfg, blk, blk_ptr, n_atoms, single_eps, pair_eps, mask_bias);
        const void* bias_b = (call->x_bias && per_blk_bias)
                                 ? (static_cast<const uint8_t*>(call->x_bias) + static_cast<uint64_t>(b) * bias_blk_b)
                                 : call->x_bias;
        rc = pf_atom_window_block_fwd_replay_launch(
            ap, in_slot, call->x_cond, call->x_aux, bias_b, q_ws, k_ws, seq_m, out_slot,
            sub_ws, sub_rem, call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
      for (int32_t bi = static_cast<int32_t>(b_end) - 1; bi >= static_cast<int32_t>(b_start); --bi) {
        const uint32_t b = static_cast<uint32_t>(bi);
        const bool first_bwd = (b + 1u == cfg.num_blocks);
        uint8_t* in_slot = tape + b_tot + static_cast<uint64_t>(b - b_start) * a_b;
        const void* da_cur = first_bwd ? call->y_or_dy_primary : da_buf[(b + 1u) & 1u];
        void* da_next = (b == 0u) ? call->dx_primary : da_buf[b & 1u];
        const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
        PfAtomWindowBlockBwdParams ap =
            grad_fill_aw_block(spec, cfg, blk, blk_ptr, n_atoms, single_eps, pair_eps, mask_bias);
        ap.accum_ds_cond = (!first_bwd || accum_dx_init) ? 1u : 0u;
        ap.accum_dz_atom = (!first_bwd || accum_dx_init) ? 1u : 0u;
        ap.accum_dbias = per_blk_bias ? 0u : ((!first_bwd || accum_dx_init) ? 1u : 0u);
        const void* bias_b = (call->x_bias && per_blk_bias)
                                 ? (static_cast<const uint8_t*>(call->x_bias) + static_cast<uint64_t>(b) * bias_blk_b)
                                 : call->x_bias;
        void* dbias_b = (call->dx_bias && per_blk_bias)
                            ? (static_cast<uint8_t*>(call->dx_bias) + static_cast<uint64_t>(b) * bias_blk_b)
                            : call->dx_bias;
        rc = pf_atom_window_block_bwd_launch(
            ap, in_slot, call->x_cond, call->x_aux, bias_b, q_ws, k_ws, seq_m,
            da_cur, da_next, call->dx_cond, call->dx_aux, dbias_b,
            sub_ws, sub_rem, call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
    }
  } else {
    // AFM_PF_GRAD_KIND_ATOM_SWA
    if (!call->x_aux) return AFM_PF_ERR_INVALID_ARG;
    if (call->dx_cond != nullptr || call->dx_bias != nullptr) return AFM_PF_ERR_UNSUPPORTED;
    const uint64_t a_b = pf_align256(static_cast<uint64_t>(B) * n_atoms * cfg.C_s * 2ULL);
    const uint64_t b_tot = static_cast<uint64_t>(n_seg) * a_b;
    uint8_t* da_buf[2] = {ws, ws + a_b};
    uint8_t* sub_ws = ws + 2ULL * a_b;
    const uint64_t sub_rem = ws_cap - 2ULL * a_b;
    const bool mod_pre = ((spec.flags & AFM_PF_GRAD_FLAG_USE_MOD_PRECOMP) != 0u);
    const bool mod_bcast = ((spec.flags & AFM_PF_GRAD_FLAG_MOD_BCAST_B) != 0u);
    const uint64_t U = mod_bcast ? static_cast<uint64_t>(n_atoms) : (static_cast<uint64_t>(B) * n_atoms);
    const uint64_t mod_blk_b = U * 6ULL * cfg.C_s * 2ULL;
    for (int32_t si = static_cast<int32_t>(n_seg) - 1; si >= 0; --si) {
      const uint32_t b_start = static_cast<uint32_t>(si) * k;
      const uint32_t b_end = std::min(b_start + k, cfg.num_blocks);
      rc = grad_d2d(tape + b_tot, tape + static_cast<uint64_t>(si) * a_b, a_b, s);
      if (rc != AFM_PF_OK) return rc;
      for (uint32_t b = b_start; b + 1u < b_end; ++b) {
        uint8_t* in_slot = tape + b_tot + static_cast<uint64_t>(b - b_start) * a_b;
        uint8_t* out_slot = tape + b_tot + static_cast<uint64_t>(b + 1u - b_start) * a_b;
        const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
        const PfAtomSwaBlockBwdParams sp = grad_fill_swa_block(spec, cfg, blk, blk_ptr, n_atoms, single_eps);
        const void* mod_b = mod_pre
                                ? (static_cast<const uint8_t*>(call->x_aux) + static_cast<uint64_t>(b) * mod_blk_b)
                                : call->x_aux;
        rc = pf_atom_swa_block_fwd_replay_launch(
            sp, in_slot, mod_b, call->x_cond, call->x_bias, seq_m, out_slot,
            sub_ws, sub_rem, call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
      for (int32_t bi = static_cast<int32_t>(b_end) - 1; bi >= static_cast<int32_t>(b_start); --bi) {
        const uint32_t b = static_cast<uint32_t>(bi);
        const bool first_bwd = (b + 1u == cfg.num_blocks);
        uint8_t* in_slot = tape + b_tot + static_cast<uint64_t>(b - b_start) * a_b;
        const void* da_cur = first_bwd ? call->y_or_dy_primary : da_buf[(b + 1u) & 1u];
        void* da_next = (b == 0u) ? call->dx_primary : da_buf[b & 1u];
        const uint8_t* blk_ptr = slab + blk.data_offset + static_cast<uint64_t>(b) * blk.block_stride_bytes;
        PfAtomSwaBlockBwdParams sp = grad_fill_swa_block(spec, cfg, blk, blk_ptr, n_atoms, single_eps);
        sp.accum_dc_cond = mod_pre ? 0u : ((!first_bwd || accum_dx_init) ? 1u : 0u);
        const void* mod_b = mod_pre
                                ? (static_cast<const uint8_t*>(call->x_aux) + static_cast<uint64_t>(b) * mod_blk_b)
                                : call->x_aux;
        void* dmod_b = (call->dx_aux && mod_pre)
                           ? (static_cast<uint8_t*>(call->dx_aux) + static_cast<uint64_t>(b) * mod_blk_b)
                           : call->dx_aux;
        rc = pf_atom_swa_block_bwd_launch(
            sp, in_slot, mod_b, call->x_cond, call->x_bias, seq_m,
            da_cur, da_next, dmod_b, sub_ws, sub_rem,
            call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
        if (rc != AFM_PF_OK) return rc;
      }
    }
  }

  // Optional low-rank LoRA backward hook (zero overhead when call->lora == nullptr).
  if (call->lora != nullptr && call->num_lora > 0u) {
    for (uint32_t i = 0u; i < call->num_lora; ++i) {
      rc = pf_lora_bwd_launch(
          call->lora[i], call->scratch.ptr, ws_cap,
          call->cublas_ws.ptr, call->cublas_ws.bytes, dev, s);
      if (rc != AFM_PF_OK) return rc;
    }
  }
  return AFM_PF_OK;
#endif  // AFM_PF_BWD_HAS_CUDA
}

}  // namespace ariax_formers::pf
