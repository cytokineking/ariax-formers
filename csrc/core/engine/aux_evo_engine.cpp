// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Strict C++20 RAII orchestration engine for ariax-formers Wave 3C-1:
//   - C=64 TemplatePairStack (N_tmpl >= 1, 2 blocks/template, Tier 0/1/4)
//   - 4-block C_z=128 Extra-MSA Stack (empty_extra_msa=1 exact OPM bias + strict guard)
//
// Zero raw CUDA allocations; all buffers come from caller/XLA-owned operands.
// Exhaustive overflow checks, alignment checks, and pairwise writable-range overlap
// rejection happen strictly BEFORE launching the first mutating kernel.

// Core headers use #ifdef TC2_HAS_CUDA, so normalize an explicit host-only build first.
#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA == 0)
#undef TC2_HAS_CUDA
#endif

#include "aux_evo_engine.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "afm_env.hpp"
#include "../core/tc2_raii.hpp"
#include "../core/tc2_tape_planner.hpp"
#include "../core/tc2_weight_layout.hpp"
#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
#include "../kernels/common/extra_msa_populated.cuh"
#endif

#if defined(TC2_HAS_CUDA)
extern "C" {
Tc2Status tc2_w16_extra_ta_fwd_olse(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_w16_extra_ta_f1_replay(
    const Tc2TriAttnFwdArgs* args, const Tc2ExecContext* olse_ctx, const Tc2BlockTapeDesc* olse_bt);
Tc2Status tc2_w16_extra_ta_bwd_olse(
    const Tc2TriAttnBwdArgs* args, const Tc2ExecContext* olse_ctx, const Tc2BlockTapeDesc* olse_bt);
#if !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
Tc2Status tc2_w16_sm120_extra_tm_s1_bwd_try(
    const Tc2ArchOps* ops, const Tc2ExecContext* sa_ctx, const Tc2Dims* dims,
    const Tc2MaskViews* masks, const Tc2BlockWeightOffsets* bw, const Tc2BlockTapeDesc* bt,
    float eps_tm_in, float eps_tm_out,
    const void* z0, const void* z1, const void* dz2, void* dz1, void* dz0,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr);
#endif
}  // extern "C"
#endif

#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
namespace tc2::trunk {
Tc2Status tc2_w5_sm120a_trimul_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_w5_sm120a_trimul_bwd(const Tc2TriMulBwdArgs* args);
Tc2Status tc2_w5_sm120a_triattn_fwd(const Tc2TriAttnFwdArgs* args);
Tc2Status tc2_w5_sm120a_triattn_bwd(const Tc2TriAttnBwdArgs* args);
Tc2Status pair_trans_sm120a_fwd(const Tc2PairTransFwdArgs* args);
Tc2Status pair_trans_sm120a_bwd(const Tc2PairTransBwdArgs* args);
Tc2Status tc2_w5_warmup_arch_device(int dev, Tc2StreamHandle stream) noexcept;
Tc2Status tc2_w5_warmup_blas_device(
    void* cublas_ws, uint64_t bytes, Tc2StreamHandle stream) noexcept;
Tc2Status tc2_w8_sm120_extra_tm_pair_try(
    const Tc2ArchOps* ops, const Tc2ExecContext& sa_ctx, const Tc2Dims& dims,
    const Tc2MaskViews& masks, const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt,
    float eps_tm_in, float eps_tm_out, bool save_tm,
    const void* z0, void* z1, void* z2,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr);
Tc2Status tc2_w8_sm120_extra_ta_pt_try(
    const Tc2ArchOps* ops, const Tc2ExecContext& sa_ctx, const Tc2Dims& dims,
    const Tc2MaskViews& masks, const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt,
    float eps_ta, float eps_pt, bool save_ta, bool has_pt,
    const void* z3, void* z4, void* z5,
    const uint8_t* keep3, const float* pair_kr);
Tc2Status tc2_w8_sm120_extra_pt_ta_try(
    const Tc2ArchOps* ops, const Tc2ExecContext& bwd_ctx, const Tc2Dims& dims,
    const Tc2MaskViews& masks, const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt,
    float eps_ta, float eps_pt,
    const void* z3, const void* z4, const void* cur_dz, void* dz4, void* dz3,
    const uint8_t* keep3, const float* pair_kr);
}  // namespace tc2::trunk
extern "C" {
int tc2_w4_2b_bw_fwd_bias_cabi(
    const Tc2TriMulFwdArgs* args,
    const void* wb_ta, const float* gamma_ta, const float* beta_ta,
    float eps_ta, float bias_scale, float bias_masked_val, void* bias_out,
    int force_cfg, int stage_mask);
int tc2_w5_fuse_sm120_seam1_k3_k1(
    const void* mask, const void* x_tri, const void* z_0,
    const void* wo_out, const void* wg_out,
    const void* so_out, const void* eo_out, const void* sg_out, const void* eg_out,
    const void* sti_out, float eps_out_prev,
    const void* keep_u8, const void* kr_ptr,
    void* z_mid_out, void* stw_out_prev,
    const void* w1_in, const void* vs_in, const void* vb_in, float eps_in_next,
    void* stw_in_next, void* planes_in,
    int L, int Ls, int add_res, int cfg, void* stream_v);
int tc2_w5_fuse_sm120_seam1_k3_k1_r1(
    const void* mask, const void* x_tri, const void* z_0,
    const void* wo_out, const void* wg_out,
    const void* so_out, const void* eo_out, const void* sg_out, const void* eg_out,
    const void* sti_out, float eps_out_prev,
    const void* keep_u8, const void* kr_ptr,
    void* z_mid_out, void* stw_out_prev, void* ps_out_prev, void* gs_out_prev,
    const void* w1_in, const void* vs_in, const void* vb_in, float eps_in_next,
    void* stw_in_next, void* planes_in,
    int L, int Ls, int add_res, int cfg, void* stream_v);
int tc2_w5_fuse_sm120_ta_pt_onchip_fwd(
    const void* z_in, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1, const void* wo, const void* bo_bf16,
    float* stats, void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* bias_buf, void* bias_t_buf, void* o_buf, float* lse_buf,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* z_ta_out,
    const void* ln_scale, const void* ln_offset,
    const void* pt_w1, const void* pt_b1, const void* pt_w2, const void* pt_b2,
    void* z_out, void* relu_mask_u32, void* tape_ln_stats_out,
    void* scratch_ptr, size_t scratch_bytes,
    int L, int ending, float eps_ta, float eps_pt, int save_ta, int cfg_s2, void* stream_v);
int tc2_w5_fuse_sm120_pt_ta_onchip_bwd(
    const void* z_ta, const void* dz_out, const void* relu_mask_u32,
    const void* pt_ln_scale, const void* pt_w1, const void* pt_w2, float pt_eps,
    void* dz_ta_buf,
    const void* x_ta, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1,
    const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* q_tape, const void* k_tape, const void* v_tape, const void* g_tape,
    const void* bias, const void* bias_t_in, const void* o_tape,
    const float* lse, const float* stats,
    void* dpair, void* scratch_ptr, size_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int ending, int add_dz, int db_atomic, int tape_mode, void* stream_v);
int tc2_w5_fuse_sm120_ta_pt_v6_fwd(
    const void* z_in, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1, const void* wo, const void* bo_bf16,
    float* stats, void* k_buf, void* v_buf, void* bias_buf, void* o_buf, float* lse_buf,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* z_ta_out,
    const void* ln_scale, const void* ln_offset,
    const void* pt_w1, const void* pt_b1, const void* pt_w2, const void* pt_b2,
    void* z_out, void* relu_mask_u32, void* tape_ln_stats_out,
    void* scratch_ptr, size_t scratch_bytes,
    int L, int ending, float eps_ta, float eps_pt, int save_ta, int cfg_s2, void* stream_v);
int tc2_w5_fuse_sm120_pt_ta_v6_bwd(
    const void* z_ta, const void* dz_out, const void* relu_mask_u32,
    const void* pt_ln_scale, const void* pt_w1, const void* pt_w2, float pt_eps,
    void* dz_ta_buf,
    const void* x_ta, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1,
    const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* q_tape, const void* k_tape, const void* v_tape, const void* g_tape,
    const void* bias, const void* o_tape, const float* lse, const float* stats,
    void* dpair, void* scratch_ptr, size_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int ending, int add_dz, int tape_mode, void* stream_v);
}  // extern "C"
#endif

#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
namespace tc2::trunk {
Tc2Status tc2_w5_sm90a_trimul_fwd(const Tc2TriMulFwdArgs* args);
Tc2Status tc2_w5_sm90a_trimul_bwd(const Tc2TriMulBwdArgs* args);
Tc2Status pair_trans_sm90a_fwd(const Tc2PairTransFwdArgs* args);
Tc2Status tc2_w5_warmup_arch_device(int dev, Tc2StreamHandle stream) noexcept;
}  // namespace tc2::trunk
extern "C" {
int tc2_w5_fuse_sm90_tm_pair_s1_fwd(
    const void* mask, const void* z1, void* z2_write, const void* z2_read, void* z3,
    const void* w1_o, const void* wo_o, const void* wgo_o,
    const void* bg_o, const void* bp_o, const void* bo_o, const void* bgo_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* w1_i, const void* wo_i, const void* wgo_i,
    const void* bg_i, const void* bp_i, const void* bo_i, const void* bgo_i,
    const void* gi_i, const void* bi_i, const void* go_i, const void* bo_ln_i,
    const void* keep0, const void* keep1, const void* kr_ptr,
    void* planes_o, void* tri_o, void* g_out_c0, void* y_proj_c0,
    void* planes_i, void* tri_i, void* g_out_c1, void* y_proj_c1,
    int L, int Ls, float eps_in, float eps_out, void* stream_v);
int tc2_w5_fuse_sm90_tm_pair_s1_fwd_ab(
    const void* mask, const void* z1, void* z2_write, const void* z2_read, void* z3,
    const void* w1_o, const void* wo_o, const void* wgo_o,
    const void* bg_o, const void* bp_o, const void* bo_o, const void* bgo_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* w1_i, const void* wo_i, const void* wgo_i,
    const void* bg_i, const void* bp_i, const void* bo_i, const void* bgo_i,
    const void* gi_i, const void* bi_i, const void* go_i, const void* bo_ln_i,
    const void* keep0, const void* keep1, const void* kr_ptr,
    void* planes_o, void* tri_o, void* g_out_c0, void* y_proj_c0,
    void* planes_i, void* tri_i, void* g_out_c1, void* y_proj_c1,
    int L, int Ls, int Ls_ab, float eps_in, float eps_out, void* stream_v);
int tc2_w5_fuse_sm90_tm_pair_s1_bwd(
    const void* mask, const void* z1, const void* z2, const void* dy_in, void* dz_mid_ws, void* dz1_out,
    const void* w1_o, const void* wo_o, const void* wgo_o,
    const void* bg_o, const void* bo_o, const void* bgo_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* w1_i, const void* wo_i, const void* wgo_i,
    const void* bg_i, const void* bo_i, const void* bgo_i,
    const void* gi_i, const void* bi_i, const void* go_i, const void* bo_ln_i,
    const void* keep0, const void* keep1, const void* kr_ptr,
    const void* planes_o, const void* tri_o, const void* g_out_c0, const void* y_proj_c0,
    const void* planes_i, const void* tri_i, const void* g_out_c1, const void* y_proj_c1,
    void* dxg_ws, void* dt_ws, void* dl_ws, void* dr_ws,
    int L, int Ls, float eps_in, float eps_out, int preserve_fp32_res, void* stream_v);
int tc2_w5_fuse_sm90_tm_pair_s1_bwd_ab(
    const void* mask, const void* z1, const void* z2, const void* dy_in, void* dz_mid_ws, void* dz1_out,
    const void* w1_o, const void* wo_o, const void* wgo_o,
    const void* bg_o, const void* bo_o, const void* bgo_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* w1_i, const void* wo_i, const void* wgo_i,
    const void* bg_i, const void* bo_i, const void* bgo_i,
    const void* gi_i, const void* bi_i, const void* go_i, const void* bo_ln_i,
    const void* keep0, const void* keep1, const void* kr_ptr,
    const void* planes_o, const void* tri_o, const void* g_out_c0, const void* y_proj_c0,
    const void* planes_i, const void* tri_i, const void* g_out_c1, const void* y_proj_c1,
    void* dxg_ws, void* dt_ws, void* dl_ws, void* dr_ws,
    int L, int Ls, int Ls_ab, float eps_in, float eps_out, int preserve_fp32_res, void* stream_v);
}  // extern "C"
#endif

namespace {

constexpr uint64_t kAlign = TC2_CACHE_ALIGN;
constexpr uint64_t kCt = 64ULL;
constexpr uint64_t kCz = 128ULL;
constexpr uint64_t kTmplBlockWeightBytes = 222464ULL;
constexpr uint64_t kTmplTailWeightBytes = 17408ULL;
constexpr uint64_t kMaxL = 16384ULL;

inline bool align256(uint64_t n, uint64_t* out) noexcept {
  return tc2::trunk::CheckedOffset::checked_align_up(n, kAlign, out);
}

inline bool cmul(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  return tc2::trunk::CheckedOffset::checked_mul(a, b, out);
}

inline bool cadd(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  return tc2::trunk::CheckedOffset::checked_add(a, b, out);
}

inline bool cmul3(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) noexcept {
  uint64_t t = 0;
  return cmul(a, b, &t) && cmul(t, c, out);
}

inline bool add_aligned(uint64_t* cur, uint64_t bytes) noexcept {
  if (bytes == 0) return true;
  uint64_t a = 0;
  return align256(*cur, cur) && align256(bytes, &a) && cadd(*cur, a, cur);
}

inline bool valid_eps(float x) noexcept {
  return std::isfinite(x) && x > 0.f;
}

inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

inline bool ptr_add_ok(const void* base, uint64_t offset, uint64_t bytes) noexcept {
  if (!base) return false;
  const uintptr_t ba = reinterpret_cast<uintptr_t>(base);
  if (offset > std::numeric_limits<uintptr_t>::max() - ba) return false;
  return bytes <= std::numeric_limits<uintptr_t>::max() - (ba + offset);
}

inline bool ranges_overlap(
    const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0 || bb == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > std::numeric_limits<uintptr_t>::max() - ab ||
      pb > std::numeric_limits<uintptr_t>::max() - bb) {
    return true;
  }
  return pa < pb + bb && pb < pa + ab;
}

struct LiveRange {
  const void* ptr;
  uint64_t bytes;
  bool writable;
};

inline bool any_rw_overlap(const LiveRange* rs, int n) noexcept {
  for (int i = 0; i < n; ++i) {
    if (!rs[i].ptr || rs[i].bytes == 0) continue;
    for (int j = i + 1; j < n; ++j) {
      if (!rs[j].ptr || rs[j].bytes == 0) continue;
      if (!rs[i].writable && !rs[j].writable) continue;
      if (ranges_overlap(rs[i].ptr, rs[i].bytes, rs[j].ptr, rs[j].bytes)) return true;
    }
  }
  return false;
}

struct Bump {
  uint8_t* base = nullptr;
  uint64_t cap = 0;
  uint64_t off = 0;
  bool ok = true;

  void* take_bytes(uint64_t bytes) noexcept {
    if (bytes == 0) return nullptr;
    if (!base || !ok) {
      ok = false;
      return nullptr;
    }
    uint64_t s = 0, a = 0;
    if (!align256(off, &s) || !align256(bytes, &a) ||
        s > cap || bytes > cap - s || a > cap - s ||
        !ptr_add_ok(base, s, bytes)) {
      ok = false;
      return nullptr;
    }
    off = s + a;
    return base + s;
  }
};

// Per-block C=64 TemplatePairStack tape slice offsets (mirrors template_stack_c64.cuh).
struct T64BlockSlices {
  uint64_t z_bounds[5]{};   // [T, 64] BF16 (z_bounds[0] = entry z0)
  uint64_t tm_planes[2]{};  // [2, 64, T] BF16
  uint64_t tm_tri[2]{};     // [64, T] BF16
  uint64_t tm_st_in[2]{};   // [T, 2] F32
  uint64_t tm_st_out[2]{};  // [T, 2] F32
  uint64_t tm_ps[2]{};      // [T, 64] BF16
  uint64_t tm_gs[2]{};      // [T, 64] BF16
  uint64_t ta_qkvg[2]{};    // [T, 256] BF16
  uint64_t ta_bias[2]{};    // [4, T] BF16
  uint64_t ta_o[2]{};       // [T, 64] BF16
  uint64_t ta_lse[2]{};     // [4, T] F32
  uint64_t ta_st_in[2]{};   // [T, 2] F32
  uint64_t pt_relu_1bit = 0;// [T, 4] U32
  uint64_t pt_st_in = 0;    // [T, 2] F32
  uint64_t total_bytes = 0;
};

bool compute_t64_block_slices(uint64_t T, T64BlockSlices* out) noexcept {
  uint64_t pair64 = 0, tm_pl = 0, tm_tr = 0, st2 = 0, ta_y = 0, ta_b = 0, ta_lse = 0, pt_m = 0;
  if (!cmul3(T, kCt, 2ULL, &pair64) ||
      !cmul3(T, 2ULL * kCt, 2ULL, &tm_pl) ||
      !cmul3(T, kCt, 2ULL, &tm_tr) ||
      !cmul3(T, 2ULL, 4ULL, &st2) ||
      !cmul3(T, 4ULL * kCt, 2ULL, &ta_y) ||
      !cmul3(T, 4ULL, 2ULL, &ta_b) ||
      !cmul3(T, 4ULL, 4ULL, &ta_lse) ||
      !cmul3(T, 4ULL, 4ULL, &pt_m)) {
    return false;
  }
  T64BlockSlices s{};
  uint64_t cur = 0;
  auto alloc = [&](uint64_t bytes, uint64_t* dst) -> bool {
    if (!align256(cur, &cur)) return false;
    *dst = cur;
    return add_aligned(&cur, bytes);
  };
  for (int i = 0; i < 5; ++i) if (!alloc(pair64, &s.z_bounds[i])) return false;
  for (int d = 0; d < 2; ++d) {
    if (!alloc(tm_pl, &s.tm_planes[d]) ||
        !alloc(tm_tr, &s.tm_tri[d]) ||
        !alloc(st2, &s.tm_st_in[d]) ||
        !alloc(st2, &s.tm_st_out[d]) ||
        !alloc(pair64, &s.tm_ps[d]) ||
        !alloc(pair64, &s.tm_gs[d])) return false;
  }
  for (int d = 0; d < 2; ++d) {
    if (!alloc(ta_y, &s.ta_qkvg[d]) ||
        !alloc(ta_b, &s.ta_bias[d]) ||
        !alloc(pair64, &s.ta_o[d]) ||
        !alloc(ta_lse, &s.ta_lse[d]) ||
        !alloc(st2, &s.ta_st_in[d])) return false;
  }
  if (!alloc(pt_m, &s.pt_relu_1bit) || !alloc(st2, &s.pt_st_in)) return false;
  s.total_bytes = cur;
  *out = s;
  return true;
}

inline uint32_t tmpl_batch_nt(uint32_t L, uint32_t N_tmpl) noexcept {
  if (N_tmpl <= 1u) return 1u;
  if (L <= 512u) return (N_tmpl < 4u) ? N_tmpl : 4u;
  if (L <= 640u) return (N_tmpl < 2u) ? N_tmpl : 2u;
  return 1u;
}

// Default auto threshold for tmpl64 internal PAD8 (tuned via fixed-L H100 + L40S A/B:
// L=17/65 lose on both; L=97 loses on L40S; L=127..700 strictly win on both arches).
// TC2_TRUNK_TMPL64_PAD8=0 forces OFF; =1 forces ON for any L % 8 != 0 (L <= kMaxL - 7).
constexpr uint32_t kTmpl64Pad8MinL = 121u;

inline bool tmpl64_pad8_active(uint32_t L) noexcept {
  if (L == 0u || L > (kMaxL - 7ULL) || (L & 7u) == 0u) return false;
  const char* v = ariax_formers::afm_getenv("AFM_TMPL64_PAD8", "TC2_TRUNK_TMPL64_PAD8");
  if (v != nullptr && v[0] == '0' && v[1] == '\0') return false;
  if (v != nullptr && v[0] == '1' && v[1] == '\0') return true;
  return L >= kTmpl64Pad8MinL;
}

inline uint32_t tmpl64_l_eff(uint32_t L) noexcept {
  return tmpl64_pad8_active(L) ? ((L + 7u) & ~7u) : L;
}

bool add_t64_pad_scratch_bytes(
    uint32_t Lp, uint32_t batch_nt, uint32_t n_tmpl_blocks, uint8_t has_tail,
    uint64_t* cur) noexcept {
  uint64_t Tp = 0, pair64_p = 0, pair128_p = 0, bn_pair64_p = 0, k_pad_b = 0;
  const uint64_t bn = batch_nt ? static_cast<uint64_t>(batch_nt) : 1ULL;
  if (!cmul(Lp, Lp, &Tp) ||
      !cmul3(Tp, kCt, 2ULL, &pair64_p) ||
      !cmul3(Tp, kCz, 2ULL, &pair128_p) ||
      !cmul(bn, pair64_p, &bn_pair64_p) ||
      !cmul3(bn * static_cast<uint64_t>(n_tmpl_blocks), 4ULL * Lp, kCt, &k_pad_b)) {
    return false;
  }
  const uint64_t pad_out_b = has_tail ? pair128_p : bn_pair64_p;
  return add_aligned(cur, bn_pair64_p) &&
         add_aligned(cur, pad_out_b) &&
         add_aligned(cur, Lp) &&
         add_aligned(cur, Tp) &&
         add_aligned(cur, k_pad_b);
}

#if defined(TC2_HAS_CUDA)
inline Tc2Status t64_pad_c64_batch(
    void* stream_v, const void* src, void* dst,
    uint32_t L, uint32_t Lp, uint32_t nt) noexcept {
  return tc2_t64_launch_pad_c64_batch(stream_v, src, dst, L, Lp, nt);
}

inline Tc2Status t64_unpad_c64_batch(
    void* stream_v, const void* src, void* dst,
    uint32_t L, uint32_t Lp, uint32_t nt) noexcept {
  return tc2_t64_launch_unpad_c64_batch(stream_v, src, dst, L, Lp, nt);
}

inline Tc2Status t64_pad_pm2d(
    void* stream_v, const uint8_t* src, uint8_t* dst,
    uint32_t L, uint32_t Lp) noexcept {
  return tc2_t64_launch_pad_pm2d(stream_v, src, dst, L, Lp);
}

inline Tc2Status t64_pad_keep(
    void* stream_v, const uint8_t* src, uint8_t* dst,
    uint32_t L, uint32_t Lp, uint32_t n_slices) noexcept {
  return tc2_t64_launch_pad_keep(stream_v, src, dst, L, Lp, n_slices);
}

inline Tc2Status t64_pad_mask(
    void* stream_v, const uint8_t* seq_mask_u8, uint8_t* m_pad,
    uint32_t L, uint32_t Lp) noexcept {
  return tc2_t64_launch_pad_mask(stream_v, seq_mask_u8, m_pad, L, Lp);
}
#endif

bool compute_t64_scratch_bytes(uint64_t T, uint32_t batch_nt, uint8_t has_tail, uint64_t* out) noexcept {
  uint64_t pair64 = 0, pair128 = 0, tm_pl = 0, ta_y = 0, ta_b = 0, ta_lse = 0, pt_m = 0, st2 = 0;
  uint64_t bn_pair64 = 0, bn_tm_pl = 0, bn_ta_y = 0, bn_ta_lse = 0, bn_bs = 0, gemm_ptrs_b = 0;
  if (!cmul3(T, kCt, 2ULL, &pair64) ||
      !cmul3(T, kCz, 2ULL, &pair128) ||
      !cmul3(T, 2ULL * kCt, 2ULL, &tm_pl) ||
      !cmul3(T, 4ULL * kCt, 2ULL, &ta_y) ||
      !cmul3(T, 4ULL, 2ULL, &ta_b) ||
      !cmul3(T, 4ULL, 4ULL, &ta_lse) ||
      !cmul3(T, 4ULL, 4ULL, &pt_m) ||
      !cmul3(T, 2ULL, 4ULL, &st2)) return false;
  T64BlockSlices bs{};
  if (!compute_t64_block_slices(T, &bs)) return false;
  const uint64_t bn = batch_nt ? static_cast<uint64_t>(batch_nt) : 1ULL;
  if (!cmul(bn, pair64, &bn_pair64) ||
      !cmul(bn, tm_pl, &bn_tm_pl) ||
      !cmul(bn, ta_y, &bn_ta_y) ||
      !cmul(bn, ta_lse, &bn_ta_lse) ||
      !cmul(bn, bs.total_bytes, &bn_bs) ||
      !cmul3(bn, 3ULL * kCt, sizeof(void*), &gemm_ptrs_b)) return false;
  uint64_t cur = 0;
  // Worst case (batched Tier 1 replay bwd + ping/pong + sublayer transient scratch + ptr array + tail buffers):
  if (!add_aligned(&cur, bn_bs)) return false;
  for (int i = 0; i < 4; ++i) if (!add_aligned(&cur, bn_pair64)) return false;
  uint64_t tm_tr_bwd = 0, ta_tr_bwd = 0;
  if (!add_aligned(&tm_tr_bwd, bn_pair64) || !add_aligned(&tm_tr_bwd, bn_pair64) ||
      !add_aligned(&tm_tr_bwd, bn_tm_pl) || !add_aligned(&tm_tr_bwd, bn_tm_pl)) return false;
  if (!add_aligned(&ta_tr_bwd, bn_ta_y) || !add_aligned(&ta_tr_bwd, bn_pair64) ||
      !add_aligned(&ta_tr_bwd, bn_ta_lse) || !add_aligned(&ta_tr_bwd, bn_ta_lse)) return false;
  const uint64_t sub_max = (tm_tr_bwd > ta_tr_bwd) ? tm_tr_bwd : ta_tr_bwd;
  if (!add_aligned(&cur, sub_max)) return false;
  if (!add_aligned(&cur, gemm_ptrs_b)) return false;
  if (has_tail) {
    // summed[pair64] + avg_relu[pair64] + gemm_tmp[pair128] + d_relu[pair64] + d_tmpl[pair64] + ln_st[st2]
    if (!add_aligned(&cur, pair64) || !add_aligned(&cur, pair64) ||
        !add_aligned(&cur, pair128) || !add_aligned(&cur, pair64) ||
        !add_aligned(&cur, pair64) || !add_aligned(&cur, st2)) return false;
  }
  *out = cur;
  return true;
}

inline const uint8_t* tmpl_keep_ptr(
    const uint8_t* base, uint32_t t, uint32_t b, uint32_t n_blk, int sub, uint64_t L) noexcept {
  if (!base) return nullptr;
  const uint64_t stride = L * kCt;
  const uint64_t idx = ((static_cast<uint64_t>(t) * n_blk + b) * 4ULL + static_cast<uint64_t>(sub));
  return base + idx * stride;
}

inline const uint8_t* extra_keep_ptr(
    const uint8_t* base, uint32_t b, int sub, uint64_t L) noexcept {
  if (!base) return nullptr;
  const uint64_t stride = L * kCz;
  return base + (static_cast<uint64_t>(b) * 4ULL + static_cast<uint64_t>(sub)) * stride;
}

inline bool is_sm90_family(uint32_t arch_id) noexcept {
  return arch_id == TC2_ARCH_SM90A || arch_id == TC2_ARCH_SM100A;
}

inline bool is_supported_arch(uint32_t arch_id) noexcept {
  return arch_id == TC2_ARCH_SM80 || arch_id == TC2_ARCH_SM86 ||
         arch_id == TC2_ARCH_SM89 || arch_id == TC2_ARCH_SM90A ||
         arch_id == TC2_ARCH_SM100A || arch_id == TC2_ARCH_SM120A;
}

enum class ExtraBlkMode : uint8_t {
  kInvalid = 0,
  kEntry = 1,
  kT2LiteOlse = 2,
  kT3TmOlse = 3,
  kFull = 4,
};

inline ExtraBlkMode classify_extra_blk_mode(uint32_t save_mask) noexcept {
  if (save_mask == TC2_SAVE_MASK_TIER_1_ENTRY) return ExtraBlkMode::kEntry;
  if (save_mask == tc2::trunk::kSaveMaskT2LiteOlse) return ExtraBlkMode::kT2LiteOlse;
  if (save_mask == tc2::trunk::kSaveMaskT3TmOlse) return ExtraBlkMode::kT3TmOlse;
  if (save_mask == TC2_SAVE_MASK_TIER_4_FULL_SAVE) return ExtraBlkMode::kFull;
  return ExtraBlkMode::kInvalid;
}

inline bool is_extra_graded_mode(ExtraBlkMode m) noexcept {
  return m == ExtraBlkMode::kT2LiteOlse || m == ExtraBlkMode::kT3TmOlse;
}

inline bool is_supported_extra_preset(uint32_t preset, bool is_bwd) noexcept {
  if (preset == TC2_TAPE_TIER_1_CKPT_ONLY || preset == TC2_TAPE_TIER_4_FULL_SAVE) return true;
  if ((preset == TC2_TAPE_TIER_2_COMPACT || preset == TC2_TAPE_TIER_3_BALANCED) &&
      tc2::trunk::extra_graded_enabled_for_plan()) {
    return true;
  }
  if (!is_bwd && preset == TC2_TAPE_TIER_0_NONE) return true;
  return false;
}

inline Tc2Status validate_cublas_ws(const Tc2ExecContext& ctx) noexcept {
  if (!ctx.cublas_ws_ptr || !ptr_aligned(ctx.cublas_ws_ptr, kAlign)) return TC2_ERR_INVALID_ARG;
  if (ctx.cublas_ws_bytes < TC2_CUBLAS_WS_BYTES) return TC2_ERR_OOM;
  if (!ptr_add_ok(ctx.cublas_ws_ptr, 0, ctx.cublas_ws_bytes)) return TC2_ERR_OVERFLOW;
  return TC2_OK;
}

inline uint64_t arch_max_sm_count_local(uint32_t arch_id) noexcept {
  switch (arch_id) {
    case TC2_ARCH_SM120A: return 188ULL;
    case TC2_ARCH_SM89: return 142ULL;
    case TC2_ARCH_SM80: return 108ULL;
    case TC2_ARCH_SM86: return 84ULL;
    case TC2_ARCH_SM90A: return 132ULL;
    case TC2_ARCH_SM100A: return 160ULL;
    default: return 132ULL;
  }
}

// Mirror tc2_tape_planner.cpp arch-specific sublayer transient workspace bytes.
bool compute_extra_sublayer_transient_bytes(
    uint32_t arch_id, const Tc2BlockTapeDesc& bt, uint32_t Lp, bool is_bwd, uint64_t* out_bytes,
    uint32_t plan_num_blocks = TC2_MAX_EXTRA_MSA_BLOCKS) noexcept {
  const bool sm90 = is_sm90_family(arch_id);
  const uint64_t T = static_cast<uint64_t>(Lp) * Lp;
  const uint64_t tm_T = static_cast<uint64_t>(bt.tm_l_pad) * bt.tm_l_pad;
  const uint32_t tm_ab_pad = tc2::trunk::sm90_tm_ab_pitch64_pad(
      arch_id, plan_num_blocks, Lp, 1u, bt.opm_first, bt.tm_l_pad);
  const uint64_t ta_T = (sm90 && Lp > 256u) ? (static_cast<uint64_t>(Lp) * bt.ta_s_pad)
                                            : (static_cast<uint64_t>(bt.ta_s_pad) * bt.ta_s_pad);
  uint64_t pair_b = 0, tm_tri_b = 0, tm_st_b = 0, tm_pl_b = 0;
  uint64_t ta_o_b = 0, ta_lse_b = 0, ta_st_b = 0, ta_y_b = 0, ta_b_b = 0;
  const uint64_t tm_pl_T = (tm_ab_pad != bt.tm_l_pad)
                               ? (static_cast<uint64_t>(Lp) * tm_ab_pad)
                               : tm_T;
  if (!cmul3(T, kCz, 2ULL, &pair_b) || !cmul3(tm_T, kCz, 2ULL, &tm_tri_b) ||
      !cmul3(tm_T, 2ULL, 4ULL, &tm_st_b) || !cmul3(tm_pl_T, 2ULL * kCz, 2ULL, &tm_pl_b) ||
      !cmul3(ta_T, kCz, 2ULL, &ta_o_b) || !cmul3(ta_T, 4ULL, 4ULL, &ta_lse_b) ||
      !cmul3(ta_T, 2ULL, 4ULL, &ta_st_b) || !cmul3(ta_T, bt.ta_y_cols, 2ULL, &ta_y_b) ||
      !cmul3(ta_T, 4ULL, 2ULL, &ta_b_b)) return false;

  if (!is_bwd) {
    uint64_t tm_ws = 0, ta_ws = 0;
    if (sm90 && Lp != bt.tm_l_pad) {
      // Standalone tc2_sm90a_trimul_persist_fwd pads L < 64 to 64x64 (z_pad, o_pad, m_pad,
      // optional k_pad[64*128]) alongside planes and tri.
      if (!add_aligned(&tm_ws, pair_b) || !add_aligned(&tm_ws, tm_tri_b) ||
          !add_aligned(&tm_ws, tm_tri_b) || !add_aligned(&tm_ws, bt.tm_l_pad) ||
          (Lp < 64ULL && !add_aligned(&tm_ws, 64ULL * kCz)) ||
          !add_aligned(&tm_ws, tm_pl_b) || !add_aligned(&tm_ws, tm_tri_b)) return false;
    } else {
      if ((sm90 && !add_aligned(&tm_ws, pair_b)) || !add_aligned(&tm_ws, tm_tri_b) ||
          !add_aligned(&tm_ws, tm_pl_b) || !add_aligned(&tm_ws, tm_tri_b)) return false;
    }
    if (!sm90 && (!add_aligned(&tm_ws, tm_st_b) || !add_aligned(&tm_ws, tm_st_b))) return false;
    if (sm90) {
      const uint64_t half_l = (static_cast<uint64_t>(Lp) + 1ULL) / 2ULL;
      uint64_t ntasks = 0, fix_b = 0;
      if (!cmul3(4ULL, half_l, bt.ta_s_pad / 64ULL, &ntasks) || !cadd(ntasks, 1ULL, &ntasks) ||
          !cmul(ntasks, sizeof(int32_t), &fix_b)) return false;
      if (!add_aligned(&ta_ws, pair_b) || !add_aligned(&ta_ws, ta_y_b) || !add_aligned(&ta_ws, ta_b_b) ||
          !add_aligned(&ta_ws, ta_o_b) || !add_aligned(&ta_ws, ta_lse_b) ||
          !add_aligned(&ta_ws, 2ULL * sizeof(int32_t)) || !add_aligned(&ta_ws, sizeof(int32_t)) ||
          !add_aligned(&ta_ws, fix_b) || !add_aligned(&ta_ws, sizeof(int32_t))) return false;
    } else {
      uint64_t xh_b = 0, split_b = 0;
      if (!cmul3(ta_T, 136ULL, 2ULL, &xh_b) || !cmul3(ta_T, 8ULL, 2ULL, &split_b)) return false;
      if (!add_aligned(&ta_ws, ta_o_b) || !add_aligned(&ta_ws, ta_st_b) || !add_aligned(&ta_ws, ta_y_b) ||
          !add_aligned(&ta_ws, ta_b_b) || !add_aligned(&ta_ws, ta_o_b) || !add_aligned(&ta_ws, ta_lse_b) ||
          !add_aligned(&ta_ws, xh_b) || !add_aligned(&ta_ws, ta_o_b) || !add_aligned(&ta_ws, split_b) ||
          !add_aligned(&ta_ws, sizeof(int32_t))) return false;
    }
    *out_bytes = (tm_ws > ta_ws) ? tm_ws : ta_ws;
    return true;
  }

  uint64_t tm_ws = 0, ta_ws = 0, pt_ws = 0;
  if (sm90) {
    // Standalone tc2_sm90a_trimul_persist_bwd allocates dt+dxg+dl+dr and, when L < 64,
    // pads z_pad+dy_pad+dx_pad+m_pad(+optional k_pad[64*128]).
    const bool tm_pad = (Lp != bt.tm_l_pad);
    const uint64_t pair_cnt = tm_pad ? 7ULL : 4ULL;
    const uint64_t raw_clusters = arch_max_sm_count_local(arch_id) / 8ULL;
    const uint64_t max_clusters = raw_clusters > 0ULL ? raw_clusters : 1ULL;
    const uint64_t raw_ring_b = max_clusters * 8ULL * 65536ULL;
    const uint64_t ring_b = raw_ring_b > (10ULL << 20) ? raw_ring_b : (10ULL << 20);
    const uint64_t flags_b = max_clusters * 8ULL * 10ULL * sizeof(uint32_t);
    uint64_t pair_ws = 0;
    if (!cmul(tm_tri_b, pair_cnt, &pair_ws) || !add_aligned(&tm_ws, pair_b) ||
        !add_aligned(&tm_ws, pair_ws) ||
        (tm_pad && !add_aligned(&tm_ws, bt.tm_l_pad)) ||
        (tm_pad && Lp < 64ULL && !add_aligned(&tm_ws, 64ULL * kCz)) ||
        !add_aligned(&tm_ws, ring_b) || !add_aligned(&tm_ws, flags_b)) return false;
    // Reserve pair_b for optional staging plus W8 TriAttn bwd workspace (dropout is fused inside W8).
    uint64_t five_o = 0, s_sq = 0, db_b = 0;
    if (!cmul(ta_o_b, 5ULL, &five_o) || !cmul(bt.ta_s_pad, bt.ta_s_pad, &s_sq) ||
        !cmul3(s_sq, 4ULL, 4ULL, &db_b)) return false;
    if (!add_aligned(&ta_ws, pair_b) || !add_aligned(&ta_ws, five_o) || !add_aligned(&ta_ws, ta_lse_b) ||
        !add_aligned(&ta_ws, db_b) || !add_aligned(&ta_ws, db_b)) return false;
  } else {
    uint64_t bwd_ch = 0, s12 = 0, part_o = 0, part_gbli = 0;
    const uint64_t sm_cap4 = 4ULL * arch_max_sm_count_local(arch_id);
    uint64_t nb_gb = (tm_T + 15ULL) / 16ULL; if (nb_gb == 0) nb_gb = 1; if (nb_gb > sm_cap4) nb_gb = sm_cap4;
    uint64_t nb_li = (tm_T + 31ULL) / 32ULL; if (nb_li == 0) nb_li = 1; if (nb_li > sm_cap4) nb_li = sm_cap4;
    if (!cmul3(tm_T, 1536ULL, 2ULL, &bwd_ch) || !cmul(tm_T, 8ULL, &s12) ||
        !cmul(tm_T, 4ULL, &part_o) || !cmul(nb_gb + nb_li, 1024ULL, &part_gbli)) return false;
    if (!add_aligned(&tm_ws, bwd_ch) || !add_aligned(&tm_ws, s12) ||
        !add_aligned(&tm_ws, part_o) || !add_aligned(&tm_ws, part_gbli)) return false;

    uint64_t dqkvg_b = 0, delta_b = 0;
    if (!cmul3(ta_T, 512ULL, 2ULL, &dqkvg_b) || !cmul3(ta_T, 4ULL, 4ULL, &delta_b)) return false;
    if (!add_aligned(&ta_ws, dqkvg_b) || !add_aligned(&ta_ws, ta_o_b) || !add_aligned(&ta_ws, delta_b) ||
        !add_aligned(&ta_ws, ta_b_b) || !add_aligned(&ta_ws, ta_o_b) || !add_aligned(&ta_ws, ta_o_b)) return false;
    if (bt.db_atomic) {
      uint64_t db_f32_b = 0;
      if (!cmul3(ta_T, 4ULL, 4ULL, &db_f32_b) || !add_aligned(&ta_ws, db_f32_b)) return false;
    } else {
      uint64_t groups = (static_cast<uint64_t>(bt.ta_s_pad) + 3ULL) / 4ULL, dbp_b = 0;
      if (!cmul3(groups * 4ULL, ta_T, 2ULL, &dbp_b) || !add_aligned(&ta_ws, dbp_b) ||
          !add_aligned(&ta_ws, ta_b_b)) return false;
    }
  }
  uint64_t hid_b = 0;
  if (!cmul3(T, 4ULL * kCz, 2ULL, &hid_b) || !add_aligned(&pt_ws, hid_b) || !add_aligned(&pt_ws, pair_b)) {
    return false;
  }
  const uint64_t m1 = (tm_ws > ta_ws) ? tm_ws : ta_ws;
  *out_bytes = (m1 > pt_ws) ? m1 : pt_ws;
  return true;
}

inline bool validate_sublayer_desc(
    const Tc2SublayerWeightDesc& d, const Tc2SublayerWeightDesc& exp) noexcept {
  // Require exact canonical offset, byte span, layout kind, and flags so incoming TriMul
  // cannot alias outgoing weights or another block's OPM bias.
  return d.offset == exp.offset && d.bytes == exp.bytes &&
         d.layout_kind == exp.layout_kind && d.flags == exp.flags;
}

inline Tc2Status validate_extra_weights(
    uint32_t arch_id, uint32_t n_extra, uint64_t weight_slab_bytes,
    const void* weight_slab_base,
    const Tc2WeightSlabHeader* hdr,
    const Tc2BlockWeightOffsets* blocks,
    uint64_t* out_checked_slab_bytes) noexcept {
  if (!weight_slab_base || !ptr_aligned(weight_slab_base, kAlign) || !hdr || !blocks) {
    return TC2_ERR_INVALID_ARG;
  }
  constexpr uint32_t kReqHdrFlags =
      TC2_WFLAG_BF16_GEMMS | TC2_WFLAG_FP32_LN_BIAS | TC2_WFLAG_ZERO_FP32_GEMM_DUP;
  constexpr uint32_t kAllowedHdrFlags =
      kReqHdrFlags | TC2_WFLAG_HALF_SWAPPED_INCOMING | TC2_WFLAG_PRETRANSPOSED_BWD;
  if (hdr->magic != TC2_WEIGHT_SLAB_MAGIC ||
      hdr->abi_version != TC2_TRUNK_ABI_VERSION ||
      hdr->arch_id != arch_id ||
      hdr->num_blocks < n_extra ||
      hdr->num_blocks > TC2_MAX_EVOFORMER_BLOCKS ||
      hdr->alignment != TC2_WEIGHT_SLAB_ALIGN ||
      (hdr->total_bytes & (kAlign - 1ULL)) != 0ULL ||
      hdr->blocks_table_offset != tc2::trunk::wl_table_offset() ||
      (hdr->data_offset & (kAlign - 1ULL)) != 0ULL ||
      (hdr->flags & kReqHdrFlags) != kReqHdrFlags ||
      (hdr->flags & ~kAllowedHdrFlags) != 0u ||
      hdr->reserved != 0u) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t min_data_off = tc2::trunk::wl_data_offset(hdr->num_blocks);
  const uint64_t min_total = tc2::trunk::wl_total_slab_bytes(arch_id, hdr->num_blocks);
  if (min_total == 0 || hdr->data_offset < min_data_off ||
      hdr->data_offset > hdr->total_bytes || hdr->total_bytes < min_total) {
    return TC2_ERR_INVALID_ARG;
  }
  if (weight_slab_bytes < hdr->total_bytes) return TC2_ERR_OOM;
  if (!ptr_add_ok(weight_slab_base, 0, weight_slab_bytes)) return TC2_ERR_OVERFLOW;
  for (uint32_t b = 0; b < n_extra; ++b) {
    const Tc2BlockWeightOffsets exp =
        tc2::trunk::wl_compute_block_offsets(arch_id, hdr->num_blocks, b);
    const Tc2BlockWeightOffsets& got = blocks[b];
    if (got.block_index != b || got.arch_layout_id != arch_id ||
        got.block_base_offset != exp.block_base_offset ||
        got.block_total_bytes != exp.block_total_bytes) {
      return TC2_ERR_INVALID_ARG;
    }
    uint64_t blk_end = 0;
    if (!cadd(got.block_base_offset, got.block_total_bytes, &blk_end) ||
        blk_end > hdr->total_bytes) {
      return TC2_ERR_INVALID_ARG;
    }
    if (!validate_sublayer_desc(got.opm, exp.opm) ||
        !validate_sublayer_desc(got.msa_row, exp.msa_row) ||
        !validate_sublayer_desc(got.msa_col, exp.msa_col) ||
        !validate_sublayer_desc(got.msa_trans, exp.msa_trans) ||
        !validate_sublayer_desc(got.trimul_out, exp.trimul_out) ||
        !validate_sublayer_desc(got.trimul_in, exp.trimul_in) ||
        !validate_sublayer_desc(got.triattn_start, exp.triattn_start) ||
        !validate_sublayer_desc(got.triattn_end, exp.triattn_end) ||
        !validate_sublayer_desc(got.pair_trans, exp.pair_trans)) {
      return TC2_ERR_INVALID_ARG;
    }
  }
  *out_checked_slab_bytes = hdr->total_bytes;
  return TC2_OK;
}

inline bool validate_tape_slice(
    const Tc2TapeSlice& s, const void* tape_base, uint64_t tape_bytes,
    uint64_t req_bytes, bool required) noexcept {
  if (!required && s.bytes == 0) return true;
  if (req_bytes == 0 || s.bytes < req_bytes) return false;
  if ((s.offset & (kAlign - 1ULL)) != 0ULL) return false;
  uint64_t end = 0;
  if (!cadd(s.offset, s.bytes, &end) || end > tape_bytes) return false;
  return ptr_add_ok(tape_base, s.offset, s.bytes);
}

inline bool sm90_extra_tm_gs_active_aux(uint32_t arch_id, uint32_t L_eff) noexcept {
  if (!is_sm90_family(arch_id)) return false;
  static const bool gs_on = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_EXTRAMSA_TM_GS");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  static const bool legacy = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_SM90_TM_LEGACY");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  static const bool c4_on = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_SM90_TM_C4");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  static const bool longl = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_SM90_TM_C4_LONGL");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  if (!gs_on || legacy || !c4_on) return false;
  const uint32_t max_l = longl ? 512u : 256u;
  return L_eff >= 128u && L_eff <= max_l;
}

inline uint32_t sm90_extra_tm_pad(
    uint32_t arch_id, uint32_t plan_num_blocks, uint32_t Lp, uint8_t opm_first) noexcept {
  // Match tc2_tape_planner.cpp compact Hopper geometry (W4-2/W4-2B + W16-3 Extra-MSA S1_NOPS).
  const bool compact16 =
      (Lp >= 128u && Lp <= 208u && (Lp & 7u) == 0u) ||
      (tc2::trunk::sm90_s1_nops_active_for_plan_ex(arch_id, plan_num_blocks, Lp, 1u, opm_first) &&
       (Lp % 8u) == 0u);
  return compact16 ? ((Lp + 15u) & ~15u) : ((Lp + 63u) & ~63u);
}

#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
inline bool sm90_extra_fast_enabled() noexcept {
  static const bool extra_fast = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_EXTRA_FAST", "TC2_TRUNK_SM90_EXTRA_FAST");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  static const bool legacy = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_TM_LEGACY", "TC2_TRUNK_SM90_TM_LEGACY");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  static const bool s1_on = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_S1", "TC2_TRUNK_SM90_S1");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  static const bool s1_bwd_on = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_S1_BWD", "TC2_TRUNK_SM90_S1_BWD");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return extra_fast && !legacy && s1_on && s1_bwd_on;
}

inline bool sm90_extra_can_use_s1_fwd(
    const Tc2ArchOps* ops, const Tc2ExecContext& ctx, const Tc2BlockTapeDesc& bt,
    bool save_tm, uint32_t L, uint32_t plan_num_blocks) noexcept {
  if (!sm90_extra_fast_enabled() || !is_sm90_family(ctx.arch_id)) return false;
  if (L < 128u || L > 2048u || (L & 7u) != 0u) return false;
  // Defer to Cluster4 when its tm_gs path is active (default: 128 <= L <= 256; <= 512 w/ LONGL=1).
  if (sm90_extra_tm_gs_active_aux(ctx.arch_id, L)) return false;
  // Allow fwd-only ops tables (trimul_bwd == nullptr) to use S1 so T4 tape layout always
  // matches a complete canonical ops table in tc2_trunk_extra_msa_bwd.
  if (ops->trimul_fwd != &tc2::trunk::tc2_w5_sm90a_trimul_fwd ||
      (ops->trimul_bwd != nullptr && ops->trimul_bwd != &tc2::trunk::tc2_w5_sm90a_trimul_bwd)) {
    return false;
  }
  if (!ctx.weight_slab_base) return false;
  const uint64_t Ls = static_cast<uint64_t>((L + 7u) & ~7u);
  const uint64_t Ls_ab = static_cast<uint64_t>(
      tc2::trunk::sm90_tm_ab_pitch64_pad(
          ctx.arch_id, plan_num_blocks, L, 1u, bt.opm_first, static_cast<uint32_t>(Ls)));
  uint64_t Ts = 0, Ts_ab = 0, pl_b = 0, tri_b = 0, pl_a = 0, tri_a = 0, need = 0;
  if (!cmul(L, Ls, &Ts) || !cmul(L, Ls_ab, &Ts_ab) ||
      !cmul3(Ts_ab, 2ULL * kCz, 2ULL, &pl_b) || !cmul3(Ts, kCz, 2ULL, &tri_b)) {
    return false;
  }
  if (save_tm) {
    if (!ctx.tape_base) return false;
    return bt.tm_planes[0].bytes >= pl_b && bt.tm_planes[1].bytes >= pl_b &&
           bt.tm_tri[0].bytes >= tri_b && bt.tm_tri[1].bytes >= tri_b;
  }
  if (!ctx.scratch_ptr || !ptr_aligned(ctx.scratch_ptr, 16)) return false;
  if (!align256(pl_b, &pl_a) || !align256(tri_b, &tri_a) || !cadd(pl_a, tri_a, &need)) return false;
  return ctx.scratch_bytes >= need;
}

inline Tc2Status sm90_extra_run_tm_pair_s1_fwd(
    const Tc2ExecContext& ctx, const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt,
    float eps_in, float eps_out,
    const void* z0, void* z1_write, const void* z1_read, void* z2,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr, bool save_tm,
    uint32_t L, uint32_t plan_num_blocks) {
  const Tc2Status ws = tc2::trunk::tc2_w5_warmup_arch_device(
      static_cast<int>(ctx.device_ordinal), ctx.stream);
  if (ws != TC2_OK) return ws;
  const uint32_t Ls = (L + 7u) & ~7u;
  const uint32_t Ls_ab =
      tc2::trunk::sm90_tm_ab_pitch64_pad(ctx.arch_id, plan_num_blocks, L, 1u, bt.opm_first, Ls);
  uint64_t Ts = 0, Ts_ab = 0, pl_b = 0, tri_b = 0, pl_a = 0;
  if (!cmul(L, Ls, &Ts) || !cmul(L, Ls_ab, &Ts_ab) ||
      !cmul3(Ts_ab, 2ULL * kCz, 2ULL, &pl_b) ||
      !cmul3(Ts, kCz, 2ULL, &tri_b) || !align256(pl_b, &pl_a)) {
    return TC2_ERR_OVERFLOW;
  }
  void *planes_o = nullptr, *tri_o = nullptr, *planes_i = nullptr, *tri_i = nullptr;
  void *g_c0 = nullptr, *y_c0 = nullptr, *g_c1 = nullptr, *y_c1 = nullptr;
  if (save_tm) {
    auto* tb = static_cast<uint8_t*>(ctx.tape_base);
    planes_o = tb + bt.tm_planes[0].offset;
    tri_o    = tb + bt.tm_tri[0].offset;
    planes_i = tb + bt.tm_planes[1].offset;
    tri_i    = tb + bt.tm_tri[1].offset;
    if (bt.tm_ps[0].bytes >= tri_b && bt.tm_ps[1].bytes >= tri_b &&
        bt.tm_gs[0].bytes >= tri_b && bt.tm_gs[1].bytes >= tri_b) {
      g_c0 = tb + bt.tm_ps[0].offset;
      y_c0 = tb + bt.tm_gs[0].offset;
      g_c1 = tb + bt.tm_ps[1].offset;
      y_c1 = tb + bt.tm_gs[1].offset;
    }
  } else {
    auto* sc = static_cast<uint8_t*>(ctx.scratch_ptr);
    planes_o = sc;
    tri_o    = sc + pl_a;
    planes_i = planes_o;
    tri_i    = tri_o;
  }
  const auto* slab = static_cast<const uint8_t*>(ctx.weight_slab_base);
  const auto* wo_p = slab + bw.trimul_out.offset;
  const auto* wi_p = slab + bw.trimul_in.offset;
  const float* kr_eff = (keep0 || keep1) ? pair_kr : nullptr;
  using Lay = tc2::trunk::TriMulSm90Layout;
  const int rc =
      (Ls_ab != Ls)
          ? tc2_w5_fuse_sm90_tm_pair_s1_fwd_ab(
                masks.seq_mask_u8, z0, z1_write, z1_read, z2,
                wo_p + Lay::kW1, wo_p + Lay::kWo, wo_p + Lay::kWgo,
                wo_p + Lay::kBgBias, wo_p + Lay::kBpBias, wo_p + Lay::kBoBias, wo_p + Lay::kBgoBias,
                wo_p + Lay::kGi, wo_p + Lay::kBi, wo_p + Lay::kGo, wo_p + Lay::kBoLn,
                wi_p + Lay::kW1, wi_p + Lay::kWo, wi_p + Lay::kWgo,
                wi_p + Lay::kBgBias, wi_p + Lay::kBpBias, wi_p + Lay::kBoBias, wi_p + Lay::kBgoBias,
                wi_p + Lay::kGi, wi_p + Lay::kBi, wi_p + Lay::kGo, wi_p + Lay::kBoLn,
                keep0, keep1, kr_eff,
                planes_o, tri_o, g_c0, y_c0, planes_i, tri_i, g_c1, y_c1,
                static_cast<int>(L), static_cast<int>(Ls), static_cast<int>(Ls_ab),
                eps_in, eps_out, ctx.stream)
          : tc2_w5_fuse_sm90_tm_pair_s1_fwd(
                masks.seq_mask_u8, z0, z1_write, z1_read, z2,
                wo_p + Lay::kW1, wo_p + Lay::kWo, wo_p + Lay::kWgo,
                wo_p + Lay::kBgBias, wo_p + Lay::kBpBias, wo_p + Lay::kBoBias, wo_p + Lay::kBgoBias,
                wo_p + Lay::kGi, wo_p + Lay::kBi, wo_p + Lay::kGo, wo_p + Lay::kBoLn,
                wi_p + Lay::kW1, wi_p + Lay::kWo, wi_p + Lay::kWgo,
                wi_p + Lay::kBgBias, wi_p + Lay::kBpBias, wi_p + Lay::kBoBias, wi_p + Lay::kBgoBias,
                wi_p + Lay::kGi, wi_p + Lay::kBi, wi_p + Lay::kGo, wi_p + Lay::kBoLn,
                keep0, keep1, kr_eff,
                planes_o, tri_o, g_c0, y_c0, planes_i, tri_i, g_c1, y_c1,
                static_cast<int>(L), static_cast<int>(Ls), eps_in, eps_out, ctx.stream);
  return (rc == 0) ? TC2_OK : TC2_ERR_CUDA;
}

inline bool sm90_extra_can_use_s1_bwd(
    const Tc2ArchOps* ops, const Tc2ExecContext& ctx, const Tc2BlockTapeDesc& bt,
    uint32_t L, uint32_t plan_num_blocks) noexcept {
  if (ops->trimul_bwd != &tc2::trunk::tc2_w5_sm90a_trimul_bwd) return false;
  if (!sm90_extra_can_use_s1_fwd(ops, ctx, bt, /*save_tm=*/true, L, plan_num_blocks)) return false;
  if (!ctx.scratch_ptr || !ptr_aligned(ctx.scratch_ptr, 16)) return false;
  const uint64_t Ls = static_cast<uint64_t>((L + 7u) & ~7u);
  uint64_t T = 0, Ts = 0, z_b = 0, tri_b = 0, dxg_a = 0, ws_a = 0, ws3 = 0, need = 0;
  if (!cmul(L, L, &T) || !cmul(L, Ls, &Ts) ||
      !cmul3(T, kCz, 2ULL, &z_b) || !cmul3(Ts, kCz, 2ULL, &tri_b) ||
      !align256(z_b, &dxg_a) || !align256(tri_b, &ws_a) ||
      !cmul(3ULL, ws_a, &ws3) || !cadd(dxg_a, ws3, &need)) {
    return false;
  }
  return ctx.scratch_bytes >= need;
}

inline Tc2Status sm90_extra_run_tm_pair_s1_bwd(
    const Tc2ExecContext& ctx, const Tc2MaskViews& masks,
    const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt,
    float eps_in, float eps_out,
    const void* z0, const void* z1, const void* dy_in, void* dz_mid_ws, void* dz0_out,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr,
    uint32_t L, uint32_t plan_num_blocks) {
  const Tc2Status ws = tc2::trunk::tc2_w5_warmup_arch_device(
      static_cast<int>(ctx.device_ordinal), ctx.stream);
  if (ws != TC2_OK) return ws;
  const uint32_t Ls = (L + 7u) & ~7u;
  const uint32_t Ls_ab =
      tc2::trunk::sm90_tm_ab_pitch64_pad(ctx.arch_id, plan_num_blocks, L, 1u, bt.opm_first, Ls);
  uint64_t T = 0, Ts = 0, z_b = 0, tri_b = 0, dxg_a = 0, ws_a = 0;
  if (!cmul(L, L, &T) || !cmul(L, Ls, &Ts) ||
      !cmul3(T, kCz, 2ULL, &z_b) || !cmul3(Ts, kCz, 2ULL, &tri_b) ||
      !align256(z_b, &dxg_a) || !align256(tri_b, &ws_a)) {
    return TC2_ERR_OVERFLOW;
  }
  const auto* tb = static_cast<const uint8_t*>(ctx.tape_base);
  auto* sc = static_cast<uint8_t*>(ctx.scratch_ptr);
  const void *g_c0 = nullptr, *y_c0 = nullptr, *g_c1 = nullptr, *y_c1 = nullptr;
  if (bt.tm_ps[0].bytes >= tri_b && bt.tm_ps[1].bytes >= tri_b &&
      bt.tm_gs[0].bytes >= tri_b && bt.tm_gs[1].bytes >= tri_b) {
    g_c0 = tb + bt.tm_ps[0].offset;
    y_c0 = tb + bt.tm_gs[0].offset;
    g_c1 = tb + bt.tm_ps[1].offset;
    y_c1 = tb + bt.tm_gs[1].offset;
  }
  const auto* slab = static_cast<const uint8_t*>(ctx.weight_slab_base);
  const auto* wo_p = slab + bw.trimul_out.offset;
  const auto* wi_p = slab + bw.trimul_in.offset;
  const float* kr_eff = (keep0 || keep1) ? pair_kr : nullptr;
  using Lay = tc2::trunk::TriMulSm90Layout;
  const int rc =
      (Ls_ab != Ls)
          ? tc2_w5_fuse_sm90_tm_pair_s1_bwd_ab(
                masks.seq_mask_u8, z0, z1, dy_in, dz_mid_ws, dz0_out,
                wo_p + Lay::kW1, wo_p + Lay::kWo, wo_p + Lay::kWgo,
                wo_p + Lay::kBgBias, wo_p + Lay::kBoBias, wo_p + Lay::kBgoBias,
                wo_p + Lay::kGi, wo_p + Lay::kBi, wo_p + Lay::kGo, wo_p + Lay::kBoLn,
                wi_p + Lay::kW1, wi_p + Lay::kWo, wi_p + Lay::kWgo,
                wi_p + Lay::kBgBias, wi_p + Lay::kBoBias, wi_p + Lay::kBgoBias,
                wi_p + Lay::kGi, wi_p + Lay::kBi, wi_p + Lay::kGo, wi_p + Lay::kBoLn,
                keep0, keep1, kr_eff,
                tb + bt.tm_planes[0].offset, tb + bt.tm_tri[0].offset, g_c0, y_c0,
                tb + bt.tm_planes[1].offset, tb + bt.tm_tri[1].offset, g_c1, y_c1,
                sc, sc + dxg_a, sc + dxg_a + ws_a, sc + dxg_a + 2ULL * ws_a,
                static_cast<int>(L), static_cast<int>(Ls), static_cast<int>(Ls_ab),
                eps_in, eps_out, /*preserve_fp32_res=*/1, ctx.stream)
          : tc2_w5_fuse_sm90_tm_pair_s1_bwd(
                masks.seq_mask_u8, z0, z1, dy_in, dz_mid_ws, dz0_out,
                wo_p + Lay::kW1, wo_p + Lay::kWo, wo_p + Lay::kWgo,
                wo_p + Lay::kBgBias, wo_p + Lay::kBoBias, wo_p + Lay::kBgoBias,
                wo_p + Lay::kGi, wo_p + Lay::kBi, wo_p + Lay::kGo, wo_p + Lay::kBoLn,
                wi_p + Lay::kW1, wi_p + Lay::kWo, wi_p + Lay::kWgo,
                wi_p + Lay::kBgBias, wi_p + Lay::kBoBias, wi_p + Lay::kBgoBias,
                wi_p + Lay::kGi, wi_p + Lay::kBi, wi_p + Lay::kGo, wi_p + Lay::kBoLn,
                keep0, keep1, kr_eff,
                tb + bt.tm_planes[0].offset, tb + bt.tm_tri[0].offset, g_c0, y_c0,
                tb + bt.tm_planes[1].offset, tb + bt.tm_tri[1].offset, g_c1, y_c1,
                sc, sc + dxg_a, sc + dxg_a + ws_a, sc + dxg_a + 2ULL * ws_a,
                static_cast<int>(L), static_cast<int>(Ls), eps_in, eps_out,
                /*preserve_fp32_res=*/1, ctx.stream);
  return (rc == 0) ? TC2_OK : TC2_ERR_CUDA;
}
#endif

inline Tc2ConstTensorView pair128_cview(const void* p, uint32_t L) noexcept {
  return Tc2ConstTensorView{p, static_cast<uint64_t>(L) * L, kCz, kCz, TC2_DTYPE_BF16, 0};
}

inline Tc2TensorView pair128_view(void* p, uint32_t L) noexcept {
  return Tc2TensorView{p, static_cast<uint64_t>(L) * L, kCz, kCz, TC2_DTYPE_BF16, 0};
}

#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
inline bool is_sm89_extra_fast_arch(uint32_t arch_id) noexcept {
  return arch_id == TC2_ARCH_SM89 || arch_id == TC2_ARCH_SM80 || arch_id == TC2_ARCH_SM86;
}

inline bool sm89_extra_fast_enabled() noexcept {
  const char* v = ariax_formers::afm_getenv("AFM_SM89_EXTRA_FAST", "TC2_TRUNK_SM89_EXTRA_FAST");
  return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

inline int sm89_env_tri_cfg(const char* afm_name, const char* legacy_name, int max_cfg, int auto_val) noexcept {
  const char* v = ariax_formers::afm_getenv(afm_name, legacy_name);
  if (!v || !v[0] || v[1] != '\0') return auto_val;
  const int c = v[0] - '0';
  return (c >= 0 && c <= max_cfg) ? c : 0;
}

inline int sm89_s1_cfg() noexcept {
  return sm89_env_tri_cfg("AFM_W5_FUSE", "TC2_TRUNK_W5_FUSE", 2, 1);
}

inline int sm89_s1r1_cfg() noexcept {
  return sm89_env_tri_cfg("AFM_W8_S1R1", "TC2_TRUNK_W8_S1R1", 2, 1);
}

inline int sm89_s2_cfg() noexcept {
  // Default OFF (-1) until L40S benchmark proves win + parity; opt in via TC2_TRUNK_W8_S2=1..4.
  return sm89_env_tri_cfg("AFM_W8_S2", "TC2_TRUNK_W8_S2", 4, 0);
}

inline int sm89_s3_cfg() noexcept {
  // Default OFF (0) until L40S benchmark proves win + parity; opt in via TC2_TRUNK_W8_S3=1.
  return sm89_env_tri_cfg("AFM_W8_S3", "TC2_TRUNK_W8_S3", 1, 0);
}

inline bool sm89_ta_legacy_enabled() noexcept {
  return ariax_formers::afm_env_eq_1("AFM_BW_TA_LEGACY", "TC2_TRUNK_BW_TA_LEGACY");
}

inline bool sm89_ta_v6_small_enabled() noexcept {
  return ariax_formers::afm_env_eq_1("AFM_BW_TA_V6_SMALL", "TC2_TRUNK_BW_TA_V6_SMALL");
}

inline int sm89_ta_tape_mode_env() noexcept {
  const char* v = ariax_formers::afm_getenv("AFM_SM120_TA_TAPE_MODE", "TC2_TRUNK_SM120_TA_TAPE_MODE");
  if (!v || v[1] != '\0') return 1;
  if (v[0] == '0') return 0;
  if (v[0] == '1') return 1;
  if (v[0] == '2') return 2;
  return 1;
}

inline bool sm89_ta_inline_bt_env() noexcept {
  const char* v = ariax_formers::afm_getenv("AFM_SM120_TA_INLINE_BT", "TC2_TRUNK_SM120_TA_INLINE_BT");
  return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

inline Tc2Status sm89_extra_tm_pair_try(
    const Tc2ArchOps* ops, const Tc2ExecContext& sa_ctx, const Tc2Dims& dims,
    const Tc2MaskViews& masks, const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt,
    float eps_tm_in, float eps_tm_out, bool save_tm,
    const void* z0, void* z1, void* z2,
    const uint8_t* keep0, const uint8_t* keep1, const float* pair_kr) {
  if (!is_sm89_extra_fast_arch(sa_ctx.arch_id)) {
    return tc2::trunk::tc2_w8_sm120_extra_tm_pair_try(
        ops, sa_ctx, dims, masks, bw, bt, eps_tm_in, eps_tm_out, save_tm,
        z0, z1, z2, keep0, keep1, pair_kr);
  }
  if (!sm89_extra_fast_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const uint32_t L = dims.L;
  if (L < 64u || L > 8192u || (L & 15u) != 0u) return TC2_ERR_UNSUPPORTED_ARCH;
  if (bt.tm_l_pad != 0u && bt.tm_l_pad != L) return TC2_ERR_UNSUPPORTED_ARCH;
  // Allow fwd-only ops tables (trimul_bwd == nullptr) so T4 tape matches canonical bwd.
  if (ops->trimul_fwd != &tc2::trunk::tc2_w5_sm120a_trimul_fwd ||
      (ops->trimul_bwd != nullptr && ops->trimul_bwd != &tc2::trunk::tc2_w5_sm120a_trimul_bwd)) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  if (!sa_ctx.weight_slab_base || !sa_ctx.scratch_ptr || !ptr_aligned(sa_ctx.scratch_ptr, kAlign)) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  const int cfg = save_tm ? sm89_s1r1_cfg() : sm89_s1_cfg();
  if (cfg <= 0) return TC2_ERR_UNSUPPORTED_ARCH;

  uint64_t T = 0, pl_raw = 0, tri_raw = 0, st_raw = 0, pl_a = 0, tri_a = 0, st_a = 0;
  if (!cmul(L, L, &T) || !cmul3(T, 2ULL * kCz, 2ULL, &pl_raw) ||
      !cmul3(T, kCz, 2ULL, &tri_raw) || !cmul3(T, 2ULL, 4ULL, &st_raw) ||
      !align256(pl_raw, &pl_a) || !align256(tri_raw, &tri_a) || !align256(st_raw, &st_a)) {
    return TC2_ERR_OVERFLOW;
  }

  const int dev = static_cast<int>(sa_ctx.device_ordinal);
  const auto* slab = static_cast<const uint8_t*>(sa_ctx.weight_slab_base);
  const auto* wo_p = slab + bw.trimul_out.offset;
  const auto* wi_p = slab + bw.trimul_in.offset;
  using Lay = tc2::trunk::TriMulSm80Layout;

  if (save_tm) {
    if (!sa_ctx.tape_base ||
        bt.tm_planes[0].bytes < pl_raw || bt.tm_planes[1].bytes < pl_raw ||
        bt.tm_tri[0].bytes < tri_raw || bt.tm_tri[1].bytes < tri_raw ||
        bt.tm_st_in[0].bytes < st_raw || bt.tm_st_in[1].bytes < st_raw ||
        bt.tm_st_out[0].bytes < st_raw || bt.tm_st_out[1].bytes < st_raw ||
        bt.tm_ps[0].bytes < tri_raw || bt.tm_ps[1].bytes < tri_raw) {
      return TC2_ERR_UNSUPPORTED_ARCH;
    }
    const Tc2Status ws = tc2::trunk::tc2_w5_warmup_arch_device(dev, sa_ctx.stream);
    if (ws != TC2_OK) return ws;
    const Tc2Status bs = tc2::trunk::tc2_w5_warmup_blas_device(
        sa_ctx.cublas_ws_ptr, sa_ctx.cublas_ws_bytes, sa_ctx.stream);
    if (bs != TC2_OK) return bs;
    auto* tb = static_cast<uint8_t*>(sa_ctx.tape_base);
    void* gs0 = (bt.tm_gs[0].bytes >= tri_raw) ? static_cast<void*>(tb + bt.tm_gs[0].offset) : nullptr;
    {
      Tc2TriMulFwdArgs a{};
      a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks; a.weights = &bw.trimul_out; a.tape = &bt;
      a.z_in = pair128_cview(z0, L); a.z_out = pair128_view(z1, L);
      a.keep_u8 = keep0; a.keep_rate_ptr = pair_kr;
      a.eps_in = eps_tm_in; a.eps_out = eps_tm_out;
      a.outgoing = 1; a.add_residual = 1; a.save_for_bwd = 1;
      const int rc = tc2_w4_2b_bw_fwd_bias_cabi(
          &a, nullptr, nullptr, nullptr, 0.f, 0.f, 0.f, nullptr, -1, /*stage_mask=*/3);
      if (rc != 0) return static_cast<Tc2Status>(rc);
    }
    {
      const int rc = tc2_w5_fuse_sm120_seam1_k3_k1_r1(
          masks.seq_mask_u8, tb + bt.tm_tri[0].offset, z0,
          wo_p + Lay::kWo3, wo_p + Lay::kWg3,
          wo_p + Lay::kSo, wo_p + Lay::kEo, wo_p + Lay::kSg, wo_p + Lay::kEg,
          tb + bt.tm_st_in[0].offset, eps_tm_out, keep0, pair_kr,
          z1, tb + bt.tm_st_out[0].offset, tb + bt.tm_ps[0].offset, gs0,
          wi_p + Lay::kW1, wi_p + Lay::kVs, wi_p + Lay::kVb, eps_tm_in,
          tb + bt.tm_st_in[1].offset, tb + bt.tm_planes[1].offset,
          static_cast<int>(L), static_cast<int>(L), /*add_res=*/1, cfg, sa_ctx.stream);
      if (rc != 0) return TC2_ERR_CUDA;
    }
    {
      Tc2TriMulFwdArgs a{};
      a.ctx = &sa_ctx; a.dims = &dims; a.masks = &masks; a.weights = &bw.trimul_in; a.tape = &bt;
      a.z_in = pair128_cview(z1, L); a.z_out = pair128_view(z2, L);
      a.keep_u8 = keep1; a.keep_rate_ptr = pair_kr;
      a.eps_in = eps_tm_in; a.eps_out = eps_tm_out;
      a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = 1;
      const int rc = tc2_w4_2b_bw_fwd_bias_cabi(
          &a, nullptr, nullptr, nullptr, 0.f, 0.f, 0.f, nullptr, -1, /*stage_mask=*/6);
      return static_cast<Tc2Status>(rc);
    }
  }

  uint64_t need = 0, base_ws = 0;
  if (!cadd(pl_a, tri_a, &base_ws) || !cadd(base_ws, st_a, &base_ws) || !cadd(base_ws, st_a, &need)) {
    return TC2_ERR_OVERFLOW;
  }
  if (sa_ctx.scratch_bytes < need) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status ws = tc2::trunk::tc2_w5_warmup_arch_device(dev, sa_ctx.stream);
  if (ws != TC2_OK) return ws;
  const Tc2Status bs = tc2::trunk::tc2_w5_warmup_blas_device(
      sa_ctx.cublas_ws_ptr, sa_ctx.cublas_ws_bytes, sa_ctx.stream);
  if (bs != TC2_OK) return bs;
  auto* sc_u8 = static_cast<uint8_t*>(sa_ctx.scratch_ptr);
  void* planes_ptr = sc_u8;
  void* x_tri_ptr = sc_u8 + pl_a;
  void* st_in_ptr = sc_u8 + pl_a + tri_a;
  auto* tm_seam = reinterpret_cast<float*>(sc_u8 + pl_a + tri_a + st_a);
  Tc2ExecContext tm_ctx = sa_ctx;
  tm_ctx.scratch_bytes = pl_a + tri_a + st_a;
  {
    Tc2TriMulFwdArgs a{};
    a.ctx = &tm_ctx; a.dims = &dims; a.masks = &masks; a.weights = &bw.trimul_out; a.tape = &bt;
    a.z_in = pair128_cview(z0, L); a.z_out = pair128_view(z1, L);
    a.keep_u8 = keep0; a.keep_rate_ptr = pair_kr;
    a.eps_in = eps_tm_in; a.eps_out = eps_tm_out;
    a.outgoing = 1; a.add_residual = 1; a.save_for_bwd = 0;
    const int rc = tc2_w4_2b_bw_fwd_bias_cabi(
        &a, nullptr, nullptr, nullptr, 0.f, 0.f, 0.f, nullptr, -1, /*stage_mask=*/3);
    if (rc != 0) return static_cast<Tc2Status>(rc);
  }
  {
    const int rc = tc2_w5_fuse_sm120_seam1_k3_k1(
        masks.seq_mask_u8, x_tri_ptr, z0,
        wo_p + Lay::kWo3, wo_p + Lay::kWg3,
        wo_p + Lay::kSo, wo_p + Lay::kEo, wo_p + Lay::kSg, wo_p + Lay::kEg,
        st_in_ptr, eps_tm_out, keep0, pair_kr,
        z1, nullptr,
        wi_p + Lay::kW1, wi_p + Lay::kVs, wi_p + Lay::kVb, eps_tm_in,
        tm_seam, planes_ptr,
        static_cast<int>(L), static_cast<int>(L), /*add_res=*/1, cfg, sa_ctx.stream);
    if (rc != 0) return TC2_ERR_CUDA;
  }
  {
    Tc2TriMulFwdArgs a{};
    a.ctx = &tm_ctx; a.dims = &dims; a.masks = &masks; a.weights = &bw.trimul_in; a.tape = &bt;
    a.z_in = pair128_cview(z1, L); a.z_out = pair128_view(z2, L);
    a.prev_ln_stats = tm_seam;
    a.keep_u8 = keep1; a.keep_rate_ptr = pair_kr;
    a.eps_in = eps_tm_in; a.eps_out = eps_tm_out;
    a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = 0;
    const int rc = tc2_w4_2b_bw_fwd_bias_cabi(
        &a, nullptr, nullptr, nullptr, 0.f, 0.f, 0.f, nullptr, -1, /*stage_mask=*/6);
    return static_cast<Tc2Status>(rc);
  }
}

inline Tc2Status sm89_extra_ta_pt_try(
    const Tc2ArchOps* ops, const Tc2ExecContext& sa_ctx, const Tc2Dims& dims,
    const Tc2MaskViews& masks, const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt,
    float eps_ta, float eps_pt, bool save_ta, bool has_pt,
    const void* z3, void* z4, void* z5,
    const uint8_t* keep3, const float* pair_kr) {
  if (!is_sm89_extra_fast_arch(sa_ctx.arch_id)) {
    return tc2::trunk::tc2_w8_sm120_extra_ta_pt_try(
        ops, sa_ctx, dims, masks, bw, bt, eps_ta, eps_pt, save_ta, has_pt,
        z3, z4, z5, keep3, pair_kr);
  }
  const int req_cfg = sm89_s2_cfg();
  if (!sm89_extra_fast_enabled() || req_cfg <= 0 || sm89_ta_legacy_enabled()) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  const uint32_t L = dims.L;
  if (bt.ta_y_cols != 512u || L < 64u || L > 1920u || (L & 7u) != 0u) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  if (ops->triattn_fwd != &tc2::trunk::tc2_w5_sm120a_triattn_fwd ||
      ops->pair_trans_fwd != &tc2::trunk::pair_trans_sm120a_fwd ||
      !sa_ctx.scratch_ptr || !sa_ctx.weight_slab_base) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  const bool v6 = (L > 256u);
  if (!v6 && save_ta && sm89_ta_v6_small_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  uint64_t T = 0, pair_raw = 0, pair_a = 0, b_raw = 0, b_a = 0, lse_raw = 0, lse_a = 0, st_raw = 0, rm_raw = 0;
  if (!cmul(L, L, &T) || !cmul3(T, kCz, 2ULL, &pair_raw) || !align256(pair_raw, &pair_a) ||
      !cmul3(T, 4ULL, 2ULL, &b_raw) || !align256(b_raw, &b_a) ||
      !cmul3(T, 4ULL, 4ULL, &lse_raw) || !align256(lse_raw, &lse_a) ||
      !cmul3(T, 2ULL, 4ULL, &st_raw) || !cmul3(T, 16ULL, 4ULL, &rm_raw)) {
    return TC2_ERR_OVERFLOW;
  }
  if (v6 && save_ta) {
    // ta_pt_v6_fwd writes K/V only (leaving Q/G unwritten), so pairing it with canonical
    // triattn_bwd yields NaN gradients. Guarantee full S3 backward eligibility up front
    // (config, L<=640, canonical bwd ops, save_mask, pt_relu_1bit, and S3 scratch bytes).
    uint64_t s3_need = 0;
    if (!cmul(6ULL, pair_a, &s3_need) || !cadd(s3_need, lse_a, &s3_need) ||
        !cadd(s3_need, b_a, &s3_need) || !cadd(s3_need, lse_a, &s3_need)) {
      return TC2_ERR_OVERFLOW;
    }
    if (bt.db_atomic == 0u || sm89_s3_cfg() <= 0 || L > 640u ||
        (bt.save_mask & TC2_SAVE_TA_QKVG) == 0u ||
        ops->pair_trans_bwd != &tc2::trunk::pair_trans_sm120a_bwd ||
        ops->triattn_bwd != &tc2::trunk::tc2_w5_sm120a_triattn_bwd ||
        !has_pt || bt.pt_relu_1bit.bytes < rm_raw ||
        sa_ctx.scratch_bytes < s3_need) {
      return TC2_ERR_UNSUPPORTED_ARCH;
    }
  }
  const bool emit_qg = (!v6 && save_ta && sm89_ta_tape_mode_env() > 0);
  const bool emit_bt = (!v6 && save_ta && sm89_ta_inline_bt_env() &&
                        (bt.save_mask & TC2_SAVE_LN_STATS) != 0u &&
                        bt.ln_stats[3].bytes >= st_raw);
  if (save_ta) {
    const uint64_t min_qkvg = (emit_qg ? 4ULL : 2ULL) * pair_a;
    if (!sa_ctx.tape_base || bt.ta_qkvg[1].bytes < min_qkvg ||
        bt.ta_o[1].bytes < pair_raw || bt.ta_bias[1].bytes < b_raw ||
        bt.ta_lse[1].bytes < lse_raw || bt.ta_st_in[1].bytes < st_raw) {
      return TC2_ERR_UNSUPPORTED_ARCH;
    }
  } else if (!v6) {
    if (sa_ctx.scratch_bytes < 5ULL * pair_a + b_a) return TC2_ERR_UNSUPPORTED_ARCH;
  }
  if (has_pt && (!sa_ctx.tape_base || bt.pt_relu_1bit.bytes < rm_raw)) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  const Tc2Status ws = tc2::trunk::tc2_w5_warmup_arch_device(
      static_cast<int>(sa_ctx.device_ordinal), sa_ctx.stream);
  if (ws != TC2_OK) return ws;

  const auto* slab = static_cast<const uint8_t*>(sa_ctx.weight_slab_base);
  const auto* ta_wp = slab + bw.triattn_end.offset;
  const auto* pt_wp = slab + bw.pair_trans.offset;
  auto* tb = static_cast<uint8_t*>(sa_ctx.tape_base);
  void *q_buf = nullptr, *k_buf = nullptr, *v_buf = nullptr, *g_buf = nullptr;
  void *bias_buf = nullptr, *bias_t_buf = nullptr, *o_buf = nullptr;
  float *lse_buf = nullptr, *stats = nullptr;
  if (save_ta) {
    k_buf = tb + bt.ta_qkvg[1].offset;
    v_buf = tb + bt.ta_qkvg[1].offset + pair_a;
    if (emit_qg) {
      q_buf = tb + bt.ta_qkvg[1].offset + 2ULL * pair_a;
      g_buf = tb + bt.ta_qkvg[1].offset + 3ULL * pair_a;
    }
    if (emit_bt) bias_t_buf = tb + bt.ln_stats[3].offset;
    bias_buf = tb + bt.ta_bias[1].offset;
    o_buf = tb + bt.ta_o[1].offset;
    lse_buf = reinterpret_cast<float*>(tb + bt.ta_lse[1].offset);
    stats = reinterpret_cast<float*>(tb + bt.ta_st_in[1].offset);
  }
  void* z_ta_out = (save_ta || has_pt) ? z4 : nullptr;
  void* relu_mask = has_pt ? (tb + bt.pt_relu_1bit.offset) : nullptr;
  void* pt_stats = (has_pt && ((bt.save_mask & TC2_SAVE_LN_STATS) != 0u) &&
                    bt.ln_stats[4].bytes >= st_raw)
                       ? (tb + bt.ln_stats[4].offset)
                       : nullptr;
  int eff_cfg = req_cfg;
  using TaL = tc2::trunk::TriAttnSm80Layout;
  using PtL = tc2::trunk::PairTransSublayerLayout;
  if (v6) {
    if (z_ta_out != nullptr) eff_cfg = 3;
    else if (eff_cfg != 1 && eff_cfg != 2) eff_cfg = 1;
    const int rc = tc2_w5_fuse_sm120_ta_pt_v6_fwd(
        z3, masks.seq_mask_u8,
        ta_wp + TaL::kWpF1, reinterpret_cast<const float*>(ta_wp + TaL::kBvecF1),
        ta_wp + TaL::kWo, ta_wp + TaL::kBoBf16,
        stats, k_buf, v_buf, bias_buf, o_buf, lse_buf,
        keep3, pair_kr, z_ta_out,
        pt_wp + PtL::kLnZ, pt_wp + PtL::kLnZ + 128ULL * 4ULL,
        pt_wp + PtL::kW1, pt_wp + PtL::kB1, pt_wp + PtL::kW2, pt_wp + PtL::kB2,
        z5, relu_mask, pt_stats,
        sa_ctx.scratch_ptr, static_cast<size_t>(sa_ctx.scratch_bytes),
        static_cast<int>(L), /*ending=*/1, eps_ta, eps_pt,
        save_ta ? 1 : 0, eff_cfg, sa_ctx.stream);
    return (rc == 0) ? TC2_OK : TC2_ERR_CUDA;
  }
  if (z_ta_out != nullptr && eff_cfg == 4) eff_cfg = 3;
  const int rc = tc2_w5_fuse_sm120_ta_pt_onchip_fwd(
      z3, masks.seq_mask_u8,
      ta_wp + TaL::kWpF1, reinterpret_cast<const float*>(ta_wp + TaL::kBvecF1),
      ta_wp + TaL::kWo, ta_wp + TaL::kBoBf16,
      stats, q_buf, k_buf, v_buf, g_buf, bias_buf, bias_t_buf, o_buf, lse_buf,
      keep3, pair_kr, z_ta_out,
      pt_wp + PtL::kLnZ, pt_wp + PtL::kLnZ + 128ULL * 4ULL,
      pt_wp + PtL::kW1, pt_wp + PtL::kB1, pt_wp + PtL::kW2, pt_wp + PtL::kB2,
      z5, relu_mask, pt_stats,
      sa_ctx.scratch_ptr, static_cast<size_t>(sa_ctx.scratch_bytes),
      static_cast<int>(L), /*ending=*/1, eps_ta, eps_pt,
      save_ta ? 1 : 0, eff_cfg, sa_ctx.stream);
  return (rc == 0) ? TC2_OK : TC2_ERR_CUDA;
}

inline Tc2Status sm89_extra_pt_ta_try(
    const Tc2ArchOps* ops, const Tc2ExecContext& bwd_ctx, const Tc2Dims& dims,
    const Tc2MaskViews& masks, const Tc2BlockWeightOffsets& bw, const Tc2BlockTapeDesc& bt,
    float eps_ta, float eps_pt,
    const void* z3, const void* z4, const void* cur_dz, void* dz4, void* dz3,
    const uint8_t* keep3, const float* pair_kr) {
  if (!is_sm89_extra_fast_arch(bwd_ctx.arch_id)) {
    return tc2::trunk::tc2_w8_sm120_extra_pt_ta_try(
        ops, bwd_ctx, dims, masks, bw, bt, eps_ta, eps_pt,
        z3, z4, cur_dz, dz4, dz3, keep3, pair_kr);
  }
  if (!sm89_extra_fast_enabled() || sm89_s3_cfg() <= 0 || sm89_ta_legacy_enabled()) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  const uint32_t L = dims.L;
  if (bt.ta_y_cols != 512u || (bt.save_mask & TC2_SAVE_TA_QKVG) == 0u ||
      L < 64u || L > 640u || (L & 7u) != 0u) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  const bool v6 = (L > 256u);
  if (!v6 && sm89_ta_v6_small_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  if (v6 && bt.db_atomic == 0u) return TC2_ERR_UNSUPPORTED_ARCH;
  if (ops->pair_trans_bwd != &tc2::trunk::pair_trans_sm120a_bwd ||
      ops->triattn_fwd != &tc2::trunk::tc2_w5_sm120a_triattn_fwd ||
      ops->triattn_bwd != &tc2::trunk::tc2_w5_sm120a_triattn_bwd ||
      !bwd_ctx.tape_base || !bwd_ctx.scratch_ptr || !bwd_ctx.weight_slab_base) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  uint64_t T = 0, pair_raw = 0, pair_a = 0, b_raw = 0, lse_raw = 0, st_raw = 0, rm_raw = 0;
  if (!cmul(L, L, &T) || !cmul3(T, kCz, 2ULL, &pair_raw) || !align256(pair_raw, &pair_a) ||
      !cmul3(T, 4ULL, 2ULL, &b_raw) || !cmul3(T, 4ULL, 4ULL, &lse_raw) ||
      !cmul3(T, 2ULL, 4ULL, &st_raw) || !cmul3(T, 16ULL, 4ULL, &rm_raw)) {
    return TC2_ERR_OVERFLOW;
  }
  if (bt.pt_relu_1bit.bytes < rm_raw || bt.ta_qkvg[1].bytes < 2ULL * pair_a ||
      bt.ta_o[1].bytes < pair_raw || bt.ta_bias[1].bytes < b_raw ||
      bt.ta_lse[1].bytes < lse_raw || bt.ta_st_in[1].bytes < st_raw) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  const bool can_tm1 = (!v6 && sm89_ta_tape_mode_env() > 0 && bt.ta_qkvg[1].bytes >= 4ULL * pair_a);
  const int eff_tm = can_tm1 ? 1 : 0;
  const bool has_inline_bt = (!v6 && sm89_ta_inline_bt_env() &&
                              (bt.save_mask & TC2_SAVE_LN_STATS) != 0u &&
                              bt.ln_stats[3].bytes >= st_raw);
  if (v6) {
    // v6 single-chunk bwd uses recomp_qg (tape_mode=0) => 6*p_step + db_f32 + bias_t + delta.
    uint64_t lse_a = 0, b_a = 0, need = 0;
    if (!align256(lse_raw, &lse_a) || !align256(b_raw, &b_a) ||
        !cmul(6ULL, pair_a, &need) || !cadd(need, lse_a, &need) ||
        !cadd(need, b_a, &need) || !cadd(need, lse_a, &need)) {
      return TC2_ERR_OVERFLOW;
    }
    if (bwd_ctx.scratch_bytes < need) return TC2_ERR_UNSUPPORTED_ARCH;
  } else {
    uint64_t lse_a = 0, b_a = 0, need = 0;
    if (!align256(lse_raw, &lse_a) || !align256(b_raw, &b_a) ||
        !cmul(can_tm1 ? 5ULL : 6ULL, pair_a, &need) || !cadd(need, lse_a, &need) ||
        (!has_inline_bt && !cadd(need, b_a, &need))) {
      return TC2_ERR_OVERFLOW;
    }
    if (bt.db_atomic != 0u) {
      if (!cadd(need, lse_a, &need)) return TC2_ERR_OVERFLOW;
    } else {
      const uint64_t groups = (static_cast<uint64_t>(L) + 3ULL) / 4ULL;
      uint64_t dbp_b = 0, dbp_a = 0;
      if (!cmul3(groups * 4ULL, T, 2ULL, &dbp_b) || !align256(dbp_b, &dbp_a) ||
          !cadd(need, dbp_a, &need) || !cadd(need, b_a, &need)) {
        return TC2_ERR_OVERFLOW;
      }
    }
    if (bwd_ctx.scratch_bytes < need) return TC2_ERR_UNSUPPORTED_ARCH;
  }
  const Tc2Status ws = tc2::trunk::tc2_w5_warmup_arch_device(
      static_cast<int>(bwd_ctx.device_ordinal), bwd_ctx.stream);
  if (ws != TC2_OK) return ws;

  const auto* slab = static_cast<const uint8_t*>(bwd_ctx.weight_slab_base);
  const auto* pt_wp = slab + bw.pair_trans.offset;
  const auto* ta_wp = slab + bw.triattn_end.offset;
  const auto* tb = static_cast<const uint8_t*>(bwd_ctx.tape_base);
  const void* q_tape = can_tm1 ? (tb + bt.ta_qkvg[1].offset + 2ULL * pair_a) : nullptr;
  const void* g_tape = can_tm1 ? (tb + bt.ta_qkvg[1].offset + 3ULL * pair_a) : nullptr;
  const void* bias_t_in = has_inline_bt ? (tb + bt.ln_stats[3].offset) : nullptr;
  using TaL = tc2::trunk::TriAttnSm80Layout;
  using PtL = tc2::trunk::PairTransSublayerLayout;
  if (v6) {
    const int rc = tc2_w5_fuse_sm120_pt_ta_v6_bwd(
        z4, cur_dz, tb + bt.pt_relu_1bit.offset,
        pt_wp + PtL::kLnZ, pt_wp + PtL::kW1, pt_wp + PtL::kW2, eps_pt,
        dz4, z3, masks.seq_mask_u8,
        ta_wp + TaL::kWpF1, reinterpret_cast<const float*>(ta_wp + TaL::kBvecF1),
        ta_wp + TaL::kWpB1, ta_wp + TaL::kWb, ta_wp + TaL::kWo,
        reinterpret_cast<const float*>(ta_wp + TaL::kGamma),
        q_tape, tb + bt.ta_qkvg[1].offset, tb + bt.ta_qkvg[1].offset + pair_a, g_tape,
        tb + bt.ta_bias[1].offset, tb + bt.ta_o[1].offset,
        reinterpret_cast<const float*>(tb + bt.ta_lse[1].offset),
        reinterpret_cast<const float*>(tb + bt.ta_st_in[1].offset),
        dz3, bwd_ctx.scratch_ptr, static_cast<size_t>(bwd_ctx.scratch_bytes),
        keep3, pair_kr, static_cast<int>(L), /*ending=*/1, /*add_dz=*/0, eff_tm, bwd_ctx.stream);
    return (rc == 0) ? TC2_OK : TC2_ERR_CUDA;
  }
  const int rc = tc2_w5_fuse_sm120_pt_ta_onchip_bwd(
      z4, cur_dz, tb + bt.pt_relu_1bit.offset,
      pt_wp + PtL::kLnZ, pt_wp + PtL::kW1, pt_wp + PtL::kW2, eps_pt,
      dz4, z3, masks.seq_mask_u8,
      ta_wp + TaL::kWpF1, reinterpret_cast<const float*>(ta_wp + TaL::kBvecF1),
      ta_wp + TaL::kWpB1, ta_wp + TaL::kWb, ta_wp + TaL::kWo,
      reinterpret_cast<const float*>(ta_wp + TaL::kGamma),
      q_tape, tb + bt.ta_qkvg[1].offset, tb + bt.ta_qkvg[1].offset + pair_a, g_tape,
      tb + bt.ta_bias[1].offset, bias_t_in, tb + bt.ta_o[1].offset,
      reinterpret_cast<const float*>(tb + bt.ta_lse[1].offset),
      reinterpret_cast<const float*>(tb + bt.ta_st_in[1].offset),
      dz3, bwd_ctx.scratch_ptr, static_cast<size_t>(bwd_ctx.scratch_bytes),
      keep3, pair_kr, static_cast<int>(L), /*ending=*/1, /*add_dz=*/0,
      bt.db_atomic != 0u ? 1 : 0, eff_tm, bwd_ctx.stream);
  return (rc == 0) ? TC2_OK : TC2_ERR_CUDA;
}
#endif

inline bool extra_sm90_extra_fast_host_on() noexcept {
  const char* v = ariax_formers::afm_getenv("AFM_SM90_EXTRA_FAST", "TC2_TRUNK_SM90_EXTRA_FAST");
  const char* leg = ariax_formers::afm_getenv("AFM_SM90_TM_LEGACY", "TC2_TRUNK_SM90_TM_LEGACY");
  const char* s1 = ariax_formers::afm_getenv("AFM_SM90_S1", "TC2_TRUNK_SM90_S1");
  const char* s1b = ariax_formers::afm_getenv("AFM_SM90_S1_BWD", "TC2_TRUNK_SM90_S1_BWD");
  const char* w8 = ariax_formers::afm_getenv("AFM_SM90_TA_W8", "TC2_TRUNK_SM90_TA_W8");
  return !(v && v[0] == '0' && v[1] == '\0') &&
         !(leg && leg[0] == '1' && leg[1] == '\0') &&
         !(s1 && s1[0] == '0' && s1[1] == '\0') &&
         !(s1b && s1b[0] == '0' && s1b[1] == '\0') &&
         !(w8 && w8[0] == '0' && w8[1] == '\0');
}

inline bool extra_t2z_unpad_ta_for(
    uint32_t arch_id, uint32_t Lp, const Tc2BlockTapeDesc& bt, ExtraBlkMode mode) noexcept {
  return arch_id == TC2_ARCH_SM90A && bt.opm_first != 0u && is_extra_graded_mode(mode) &&
         Lp > 256u && Lp <= 2048u && (Lp & 7u) == 0u &&
         !sm90_extra_tm_gs_active_aux(arch_id, Lp) &&
         extra_sm90_extra_fast_host_on() && tc2::trunk::tc2_t2z_mode_env_raw() != 0u;
}

inline bool extra_t2z_strip_ln03_for(uint32_t arch_id, uint32_t Lp, const Tc2BlockTapeDesc& bt, ExtraBlkMode mode) noexcept {
  if (!is_extra_graded_mode(mode) || bt.opm_first == 0u || arch_id == TC2_ARCH_SM100A) return false;
  if (tc2::trunk::tc2_t2z_mode_env_raw() == 0u) return false;
  if (is_sm90_family(arch_id)) return extra_t2z_unpad_ta_for(arch_id, Lp, bt, mode);
  const char* leg = ariax_formers::afm_getenv("AFM_BW_TA_LEGACY", "TC2_TRUNK_BW_TA_LEGACY");
  return bt.ta_y_cols == 512u && bt.db_atomic != 0u && Lp >= 320u && Lp <= 1920u &&
         !(leg && leg[0] == '1' && leg[1] == '\0');
}

Tc2Status validate_extra_blocks_tape(
    uint32_t arch_id, const Tc2TapePlan& plan, uint32_t n_extra, uint32_t Lp,
    const void* tape_base, uint64_t tape_bytes, bool need_slices, bool is_bwd,
    ExtraBlkMode* out_modes) noexcept {
  const bool sm90 = is_sm90_family(arch_id);
  const uint32_t exp_ta_pad = (sm90 && Lp > 256u) ? ((Lp + 63u) & ~63u) : Lp;
  const bool graded_on = tc2::trunk::extra_graded_enabled_for_plan();
  const uint32_t raw_t2z = tc2::trunk::tc2_t2z_mode_env_raw();
  bool saw_t2z_m1 = false, saw_t2z_m2 = false;

  LiveRange tape_rs[TC2_MAX_EXTRA_MSA_BLOCKS * 32];
  int nr = 0;
  auto push_slice = [&](const Tc2TapeSlice& s, uint64_t req_bytes, bool req) -> bool {
    if (!validate_tape_slice(s, tape_base, tape_bytes, req_bytes, req)) return false;
    if (s.bytes > 0) {
      if (nr >= static_cast<int>(TC2_MAX_EXTRA_MSA_BLOCKS * 32)) return false;
      tape_rs[nr++] = {static_cast<const uint8_t*>(tape_base) + s.offset, s.bytes, true};
    }
    return true;
  };

  for (uint32_t b = 0; b < n_extra; ++b) {
    const Tc2BlockTapeDesc& bt = plan.blocks[b];
    if (bt.opm_first > 1u) return TC2_ERR_INVALID_ARG;
    const uint32_t exp_tm_pad =
        sm90 ? sm90_extra_tm_pad(arch_id, plan.num_blocks, Lp, bt.opm_first) : ((Lp + 15u) & ~15u);
    const bool sm90_nops =
        tc2::trunk::sm90_s1_nops_active_for_plan_ex(arch_id, plan.num_blocks, Lp, 1u, bt.opm_first);
    const bool sm120_nops =
        tc2::trunk::sm120_tm_nops_active_for_plan(arch_id, plan.num_blocks, Lp, 1u, bt.opm_first);
    const bool tm_nops = sm90_nops || sm120_nops;
    const uint32_t tm_ab_pad =
        tc2::trunk::sm90_tm_ab_pitch64_pad(arch_id, plan.num_blocks, Lp, 1u, bt.opm_first, exp_tm_pad);
    if (bt.tm_l_pad != exp_tm_pad || bt.ta_s_pad != exp_ta_pad || bt.ta_y_cols != 512u) {
      return TC2_ERR_INVALID_ARG;
    }
    if ((bt.save_mask & ~TC2_SAVE_MASK_ALL) != 0u) return TC2_ERR_UNSUPPORTED_ARCH;
    const ExtraBlkMode mode = classify_extra_blk_mode(bt.save_mask);
    if (mode == ExtraBlkMode::kInvalid) return TC2_ERR_UNSUPPORTED_ARCH;
    if (is_extra_graded_mode(mode)) {
      if (!graded_on) return TC2_ERR_UNSUPPORTED_ARCH;
      const uint32_t t_preset =
          (mode == ExtraBlkMode::kT2LiteOlse) ? TC2_TAPE_TIER_2_COMPACT : TC2_TAPE_TIER_3_BALANCED;
      const uint32_t exp_m = tc2::trunk::extra_msa_preset_save_mask(
          arch_id, plan.num_blocks, Lp, 1u, bt.opm_first, bt.ta_y_cols, bt.db_atomic != 0u, t_preset);
      if (exp_m != bt.save_mask) return TC2_ERR_UNSUPPORTED_ARCH;
    }
    if (out_modes) out_modes[b] = mode;
    if (!need_slices) continue;
    (void)is_bwd;

    uint64_t T = 0, tm_T = 0, tm_pl_T = 0, ta_T = 0;
    uint64_t pair_b = 0, tm_tri_b = 0, tm_st_b = 0, tm_pl_b = 0;
    uint64_t ta_o_b = 0, ta_lse_b = 0, ta_lse_unpad_b = 0, ta_st_b = 0;
    uint64_t ta_y_tape_b = 0, ta_b_b = 0, pt_m_b = 0, st2_b = 0;
    const bool kv_only = tc2::trunk::extra_ta_kv_only_active_for_plan(
        arch_id, plan.num_blocks, Lp, 1u, bt.opm_first, bt.ta_y_cols, bt.db_atomic != 0u);
    const uint64_t ta_qkvg_tape_cols = kv_only ? 256ULL : static_cast<uint64_t>(bt.ta_y_cols);
    const uint64_t lse_ld_unpad = static_cast<uint64_t>((Lp + 3u) & ~3u);
    tm_pl_T = (tm_ab_pad != bt.tm_l_pad)
                  ? (static_cast<uint64_t>(Lp) * tm_ab_pad)
                  : (static_cast<uint64_t>(bt.tm_l_pad) * bt.tm_l_pad);
    if (!cmul(Lp, Lp, &T) || !cmul(bt.tm_l_pad, bt.tm_l_pad, &tm_T) ||
        !cmul((sm90 && Lp > 256u) ? Lp : bt.ta_s_pad, bt.ta_s_pad, &ta_T) ||
        !cmul3(T, kCz, 2ULL, &pair_b) ||
        !cmul3(tm_T, kCz, 2ULL, &tm_tri_b) ||
        !cmul3(tm_T, 2ULL, 4ULL, &tm_st_b) ||
        !cmul3(tm_pl_T, 2ULL * kCz, 2ULL, &tm_pl_b) ||
        !cmul3(ta_T, kCz, 2ULL, &ta_o_b) ||
        !cmul3(ta_T, 4ULL, 4ULL, &ta_lse_b) ||
        !cmul3(static_cast<uint64_t>(Lp) * lse_ld_unpad, 4ULL, 4ULL, &ta_lse_unpad_b) ||
        !cmul3(ta_T, 2ULL, 4ULL, &ta_st_b) ||
        !cmul3(ta_T, ta_qkvg_tape_cols, 2ULL, &ta_y_tape_b) ||
        !cmul3(ta_T, 4ULL, 2ULL, &ta_b_b) ||
        !cmul3(T, 16ULL, 4ULL, &pt_m_b) ||
        !cmul3(T, 2ULL, 4ULL, &st2_b)) {
      return TC2_ERR_OVERFLOW;
    }

    if (!push_slice(bt.pair_in, pair_b, true)) return TC2_ERR_INVALID_ARG;
    if (mode == ExtraBlkMode::kEntry) continue;

    if (bt.opm_first == 1u) {
      // Multimer opm_first==1 aliases pair_in == z_bounds[0].
      if (!validate_tape_slice(bt.z_bounds[0], tape_base, tape_bytes, pair_b, true) ||
          bt.z_bounds[0].offset != bt.pair_in.offset || bt.z_bounds[0].bytes != bt.pair_in.bytes) {
        return TC2_ERR_INVALID_ARG;
      }
    } else {
      // Monomer opm_first==0 stores z_bounds[0] separately from pair_in (identical math when mask==0).
      if (!push_slice(bt.z_bounds[0], pair_b, true)) return TC2_ERR_INVALID_ARG;
    }
    const bool has_tm = (mode == ExtraBlkMode::kFull || mode == ExtraBlkMode::kT3TmOlse);
    const bool has_ta_full = (mode == ExtraBlkMode::kFull);
    const bool has_ta_olse = is_extra_graded_mode(mode);
    const bool strip_ln03 = extra_t2z_strip_ln03_for(arch_id, Lp, bt, mode);
    const bool unpad_ta = extra_t2z_unpad_ta_for(arch_id, Lp, bt, mode);
    const bool drop_z2 = (mode == ExtraBlkMode::kT2LiteOlse) && strip_ln03;

    if (mode == ExtraBlkMode::kT2LiteOlse && drop_z2) {
      if (bt.z_bounds[1].bytes != 0ULL) return TC2_ERR_INVALID_ARG;
      if (raw_t2z == 1u && bt.z_bounds[2].bytes == 0ULL) return TC2_ERR_INVALID_ARG;
      if (raw_t2z == 2u && bt.z_bounds[2].bytes != 0ULL) return TC2_ERR_INVALID_ARG;
      if (bt.z_bounds[2].bytes == 0ULL) {
        saw_t2z_m2 = true;
      } else {
        saw_t2z_m1 = true;
        if (!push_slice(bt.z_bounds[2], pair_b, true)) return TC2_ERR_INVALID_ARG;
      }
      if (saw_t2z_m1 && saw_t2z_m2) return TC2_ERR_INVALID_ARG;
    } else {
      if (!push_slice(bt.z_bounds[1], pair_b, true) ||
          !push_slice(bt.z_bounds[2], pair_b, true)) {
        return TC2_ERR_INVALID_ARG;
      }
    }
    if (!push_slice(bt.z_bounds[3], pair_b, true) ||
        !push_slice(bt.z_bounds[4], pair_b, true)) {
      return TC2_ERR_INVALID_ARG;
    }

    if (has_tm) {
      if ((bt.tm_ps[0].bytes == 0ULL) != (bt.tm_ps[1].bytes == 0ULL) ||
          (bt.tm_gs[0].bytes == 0ULL) != (bt.tm_gs[1].bytes == 0ULL)) {
        return TC2_ERR_INVALID_ARG;
      }
      const bool ps_absent = (bt.tm_ps[0].bytes == 0ULL);
      const bool gs_absent = (bt.tm_gs[0].bytes == 0ULL);
      if (ps_absent && (!tm_nops || !gs_absent)) return TC2_ERR_INVALID_ARG;
      if (!sm90 && (ps_absent != gs_absent)) return TC2_ERR_INVALID_ARG;
      if (!sm90 && !tm_nops && gs_absent) return TC2_ERR_INVALID_ARG;
      for (int d = 0; d < 2; ++d) {
        if (!push_slice(bt.tm_tri[d], tm_tri_b, true) ||
            !push_slice(bt.tm_planes[d], tm_pl_b, true) ||
            (!ps_absent && !push_slice(bt.tm_ps[d], tm_tri_b, true)) ||
            ((!gs_absent || (!sm90 && !tm_nops)) && !push_slice(bt.tm_gs[d], tm_tri_b, true)) ||
            (!sm90 && (!push_slice(bt.tm_st_in[d], tm_st_b, true) ||
                       !push_slice(bt.tm_st_out[d], tm_st_b, true)))) {
          return TC2_ERR_INVALID_ARG;
        }
      }
    } else {
      for (int d = 0; d < 2; ++d) {
        if (bt.tm_tri[d].bytes != 0ULL || bt.tm_planes[d].bytes != 0ULL ||
            bt.tm_ps[d].bytes != 0ULL || bt.tm_gs[d].bytes != 0ULL ||
            bt.tm_st_in[d].bytes != 0ULL || bt.tm_st_out[d].bytes != 0ULL) {
          return TC2_ERR_INVALID_ARG;
        }
      }
    }

    const uint64_t req_ta_o = unpad_ta ? pair_b : ta_o_b;
    const uint64_t req_ta_lse = unpad_ta ? ta_lse_unpad_b : ta_lse_b;
    for (int d = 0; d < 2; ++d) {
      if (!push_slice(bt.ta_o[d], req_ta_o, true) ||
          !push_slice(bt.ta_lse[d], req_ta_lse, true) ||
          (!sm90 && !push_slice(bt.ta_st_in[d], ta_st_b, true))) {
        return TC2_ERR_INVALID_ARG;
      }
      if (has_ta_full) {
        if (!push_slice(bt.ta_qkvg[d], ta_y_tape_b, true) ||
            !push_slice(bt.ta_bias[d], ta_b_b, true)) {
          return TC2_ERR_INVALID_ARG;
        }
      } else if (has_ta_olse) {
        if (bt.ta_qkvg[d].bytes != 0ULL || bt.ta_bias[d].bytes != 0ULL) {
          return TC2_ERR_INVALID_ARG;
        }
      }
    }
    if (!push_slice(bt.pt_relu_1bit, pt_m_b, true) ||
        !push_slice(bt.ln_stats[4], st2_b, true)) {
      return TC2_ERR_INVALID_ARG;
    }
    if (strip_ln03) {
      for (int i = 0; i < 4; ++i) {
        if (bt.ln_stats[i].bytes != 0ULL) return TC2_ERR_INVALID_ARG;
      }
    } else {
      if (!push_slice(bt.ln_stats[2], st2_b, false) ||
          !push_slice(bt.ln_stats[3], st2_b, false)) {
        return TC2_ERR_INVALID_ARG;
      }
    }
  }
  if (need_slices && any_rw_overlap(tape_rs, nr)) return TC2_ERR_INVALID_ARG;
  return TC2_OK;
}

// Persistent replay buffer layout matching evoformer_48.cpp / tc2_tape_planner.cpp.
struct ExtraPersistent {
  Tc2TapeSlice z_bounds[5]{};
  Tc2TapeSlice tm_tri[2]{};
  Tc2TapeSlice tm_st_in[2]{};
  Tc2TapeSlice tm_st_out[2]{};
  Tc2TapeSlice tm_planes[2]{};
  Tc2TapeSlice tm_ps[2]{};
  Tc2TapeSlice tm_gs[2]{};
  Tc2TapeSlice ta_o[2]{};
  Tc2TapeSlice ta_lse[2]{};
  Tc2TapeSlice ta_st_in[2]{};
  Tc2TapeSlice ta_qkvg[2]{};
  Tc2TapeSlice ta_bias[2]{};
  Tc2TapeSlice pt_relu_1bit{};
  Tc2TapeSlice pt_ln_stats{};
  uint64_t total_bytes = 0;
};

bool compute_extra_persistent(
    uint32_t arch_id, uint32_t plan_num_blocks, const Tc2BlockTapeDesc& bt, uint32_t L_eff,
    ExtraBlkMode mode, ExtraPersistent* out) noexcept {
  *out = ExtraPersistent{};
  if (mode == ExtraBlkMode::kFull) return true;
  const bool sm90 = is_sm90_family(arch_id);
  const bool has_zb = (mode != ExtraBlkMode::kEntry);
  const bool has_tm = (mode == ExtraBlkMode::kFull || mode == ExtraBlkMode::kT3TmOlse);
  const bool has_ta_olse = is_extra_graded_mode(mode);
  const bool has_pt = (mode != ExtraBlkMode::kEntry);
  const bool drop_z2 = has_zb && (bt.z_bounds[1].bytes == 0ULL);
  const bool drop_z3 = has_zb && (bt.z_bounds[2].bytes == 0ULL);
  const bool sm90_nops =
      tc2::trunk::sm90_s1_nops_active_for_plan_ex(arch_id, plan_num_blocks, L_eff, 1u, bt.opm_first);
  const bool sm120_nops =
      tc2::trunk::sm120_tm_nops_active_for_plan(arch_id, plan_num_blocks, L_eff, 1u, bt.opm_first);
  const bool tm_nops = sm90_nops || sm120_nops;
  const uint32_t tm_ab_pad =
      tc2::trunk::sm90_tm_ab_pitch64_pad(arch_id, plan_num_blocks, L_eff, 1u, bt.opm_first, bt.tm_l_pad);

  const uint64_t T = static_cast<uint64_t>(L_eff) * L_eff;
  const uint64_t tm_T = static_cast<uint64_t>(bt.tm_l_pad) * bt.tm_l_pad;
  const uint64_t tm_pl_T = (tm_ab_pad != bt.tm_l_pad)
                               ? (static_cast<uint64_t>(L_eff) * tm_ab_pad)
                               : tm_T;
  const uint64_t ta_T = (sm90 && L_eff > 256u) ? (static_cast<uint64_t>(L_eff) * bt.ta_s_pad)
                                               : (static_cast<uint64_t>(bt.ta_s_pad) * bt.ta_s_pad);
  uint64_t pair_b = 0, tm_tri_b = 0, tm_st_b = 0, tm_pl_b = 0, ta_o_b = 0, ta_lse_b = 0, ta_st_b = 0, ta_y_b = 0, ta_b_b = 0, pt_m_b = 0, st2_b = 0;
  if (!cmul3(T, kCz, 2ULL, &pair_b) ||
      !cmul3(tm_T, kCz, 2ULL, &tm_tri_b) ||
      !cmul3(tm_T, 2ULL, 4ULL, &tm_st_b) ||
      !cmul3(tm_pl_T, 2ULL * kCz, 2ULL, &tm_pl_b) ||
      !cmul3(ta_T, kCz, 2ULL, &ta_o_b) ||
      !cmul3(ta_T, 4ULL, 4ULL, &ta_lse_b) ||
      !cmul3(ta_T, 2ULL, 4ULL, &ta_st_b) ||
      !cmul3(ta_T, bt.ta_y_cols, 2ULL, &ta_y_b) ||
      !cmul3(ta_T, 4ULL, 2ULL, &ta_b_b) ||
      !cmul3(T, 16ULL, 4ULL, &pt_m_b) ||
      !cmul3(T, 2ULL, 4ULL, &st2_b)) return false;
  if (sm90) { tm_st_b = 0; ta_st_b = 0; }

  ExtraPersistent ep{};
  uint64_t cur = 0;
  auto alloc = [&](uint64_t bytes, Tc2TapeSlice* s) -> bool {
    if (bytes == 0) { *s = {0, 0}; return true; }
    if (!align256(cur, &cur)) return false;
    *s = {cur, bytes};
    return add_aligned(&cur, bytes);
  };
  if (!has_zb) {
    for (int i = 0; i < 5; ++i) if (!alloc(pair_b, &ep.z_bounds[i])) return false;
  } else {
    if (drop_z2 && !alloc(pair_b, &ep.z_bounds[1])) return false;
    if (drop_z3 && !alloc(pair_b, &ep.z_bounds[2])) return false;
  }
  if (!has_tm) {
    const uint64_t tm_ps_b = tm_nops ? 0ULL : tm_tri_b;
    const uint64_t tm_gs_b = (tm_nops || (sm90 && !sm90_extra_tm_gs_active_aux(arch_id, L_eff)))
                                 ? 0ULL
                                 : tm_tri_b;
    for (int d = 0; d < 2; ++d) {
      if (!alloc(tm_tri_b, &ep.tm_tri[d]) ||
          !alloc(tm_st_b, &ep.tm_st_in[d]) ||
          !alloc(tm_st_b, &ep.tm_st_out[d]) ||
          !alloc(tm_pl_b, &ep.tm_planes[d]) ||
          !alloc(tm_ps_b, &ep.tm_ps[d]) ||
          !alloc(tm_gs_b, &ep.tm_gs[d])) return false;
    }
  }
  if (has_ta_olse) {
    // F1-only replay needs full ta_y_cols (512 BF16) qkvg + bias; O/LSE/st_in live on tape!
    for (int d = 0; d < 2; ++d) {
      if (!alloc(ta_y_b, &ep.ta_qkvg[d]) ||
          !alloc(ta_b_b, &ep.ta_bias[d])) return false;
    }
  } else {
    for (int d = 0; d < 2; ++d) {
      if (!alloc(ta_o_b, &ep.ta_o[d]) ||
          !alloc(ta_lse_b, &ep.ta_lse[d]) ||
          !alloc(ta_st_b, &ep.ta_st_in[d]) ||
          !alloc(ta_y_b, &ep.ta_qkvg[d]) ||
          !alloc(ta_b_b, &ep.ta_bias[d])) return false;
    }
  }
  if (!has_pt) {
    if (!alloc(pt_m_b, &ep.pt_relu_1bit) || !alloc(st2_b, &ep.pt_ln_stats)) return false;
  }
  ep.total_bytes = cur;
  *out = ep;
  return true;
}

inline uint32_t extra_l_eff(uint32_t L) noexcept {
  const uint32_t r = (L + 7u) & ~7u;
  return r < 64u ? 64u : r;
}

}  // namespace

extern "C" {

TC2_EXPORT Tc2Status tc2_trunk_check_empty_extra_mask_host(
    const uint8_t* mask_u8, uint64_t n_elems) {
  if (n_elems == 0) return TC2_OK;
  if (!mask_u8) return TC2_ERR_INVALID_ARG;
  for (uint64_t i = 0; i < n_elems; ++i) {
    if (mask_u8[i] != 0u) return TC2_ERR_INVALID_ARG;
  }
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_tmpl64_layout(
    uint32_t L, uint32_t N_tmpl, uint32_t N_tmpl_blocks,
    uint8_t full_save, uint8_t has_tail, Tc2Tmpl64TapeLayout* out) {
  if (!out || L == 0 || L > kMaxL || N_tmpl == 0 ||
      N_tmpl > static_cast<uint32_t>(std::numeric_limits<int>::max()) || N_tmpl_blocks == 0 ||
      N_tmpl_blocks > TC2_MAX_TEMPLATE_BLOCKS || full_save > 1u || has_tail > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t Lp = tmpl64_l_eff(L);
  const bool need_pad = (Lp != L);
  uint64_t T = 0, pair64 = 0, st2 = 0;
  if (!cmul(Lp, Lp, &T) || !cmul3(T, kCt, 2ULL, &pair64) || !cmul3(T, 2ULL, 4ULL, &st2)) {
    return TC2_ERR_OVERFLOW;
  }
  T64BlockSlices bs{};
  if (!compute_t64_block_slices(T, &bs)) return TC2_ERR_OVERFLOW;

  uint64_t block_b = full_save ? bs.total_bytes : 0ULL;
  uint64_t tmpl_b = 0;
  if (full_save) {
    if (!cmul(N_tmpl_blocks, block_b, &tmpl_b)) return TC2_ERR_OVERFLOW;
  } else {
    uint64_t entry_aligned = 0;
    if (!align256(pair64, &entry_aligned) || !cmul(N_tmpl_blocks, entry_aligned, &tmpl_b)) {
      return TC2_ERR_OVERFLOW;
    }
  }
  uint64_t total_tape = 0;
  if (!cmul(N_tmpl, tmpl_b, &total_tape)) return TC2_ERR_OVERFLOW;
  if (has_tail) {
    // Save per-template pre-LN[T,64], output_ln stats[T,2], and summed[T,64] for exact tail bwd.
    uint64_t per_t = 0, tail_t = 0;
    if (!add_aligned(&per_t, pair64) || !add_aligned(&per_t, st2) ||
        !cmul(N_tmpl, per_t, &tail_t) || !add_aligned(&total_tape, tail_t) ||
        !add_aligned(&total_tape, pair64)) {
      return TC2_ERR_OVERFLOW;
    }
  }
  uint64_t scratch = 0;
  const uint32_t batch_nt = tmpl_batch_nt(Lp, N_tmpl);
  if (!compute_t64_scratch_bytes(T, batch_nt, has_tail, &scratch)) return TC2_ERR_OVERFLOW;
  if (need_pad && !add_t64_pad_scratch_bytes(Lp, batch_nt, N_tmpl_blocks, has_tail, &scratch)) {
    return TC2_ERR_OVERFLOW;
  }
  uint64_t w_total = 0;
  if (!cmul(N_tmpl_blocks, kTmplBlockWeightBytes, &w_total)) return TC2_ERR_OVERFLOW;
  if (has_tail && !cadd(w_total, kTmplTailWeightBytes, &w_total)) return TC2_ERR_OVERFLOW;

  Tc2Tmpl64TapeLayout r{};
  r.block_bytes = block_b;
  r.tmpl_bytes = tmpl_b;
  r.total_tape_bytes = total_tape;
  r.peak_scratch_bytes = scratch;
  r.weight_block_bytes = kTmplBlockWeightBytes;
  r.weight_tail_bytes = kTmplTailWeightBytes;
  r.total_weight_bytes = w_total;
  r.L = L;
  r.N_tmpl = N_tmpl;
  r.N_tmpl_blocks = N_tmpl_blocks;
  r.full_save = full_save;
  r.has_tail = has_tail;
  *out = r;
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_tmpl64_fwd(const Tc2Tmpl64RunArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->tmpl_in_bf16 || !args->tmpl_out_bf16) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2Dims& d = *args->dims;
  const Tc2ExecContext& ctx = *args->ctx;
  if (d.L == 0 || d.L > kMaxL || d.C_t != kCt || d.N_tmpl == 0 ||
      d.N_tmpl > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
      d.N_tmpl_blocks == 0 || d.N_tmpl_blocks > TC2_MAX_TEMPLATE_BLOCKS) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->use_dropout > 1u || args->save_for_bwd > 1u ||
      args->full_save > 1u || args->no_tail > 1u || args->ta_first > 1u) return TC2_ERR_INVALID_ARG;
  const uint8_t has_tail = (args->no_tail == 0u) ? 1u : 0u;
  if (!valid_eps(args->eps_tm_in) || !valid_eps(args->eps_tm_out) ||
      !valid_eps(args->eps_ta) || !valid_eps(args->eps_pt) ||
      (has_tail && !valid_eps(args->eps_out_ln))) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!ctx.weight_slab_base || !ptr_aligned(ctx.weight_slab_base, kAlign)) return TC2_ERR_INVALID_ARG;
  if ((args->tmpl_weight_flags & TC2_WFLAG_HALF_SWAPPED_INCOMING) != 0u) return TC2_ERR_INVALID_ARG;
  {
    Tc2Status ws_st = validate_cublas_ws(ctx);
    if (ws_st != TC2_OK) return ws_st;
  }
  if (!ptr_aligned(args->tmpl_in_bf16, 16) || !ptr_aligned(args->tmpl_out_bf16, 16)) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool use_drop = (args->use_dropout != 0u);
  if (use_drop) {
    if (!args->keep_tmpl_u8 || !args->pair_kr_f32) return TC2_ERR_INVALID_ARG;
    if (!ptr_aligned(args->keep_tmpl_u8, 8) || !ptr_aligned(args->pair_kr_f32, 4)) {
      return TC2_ERR_INVALID_ARG;
    }
  }
  Tc2Tmpl64TapeLayout lay{};
  Tc2Status ls = tc2_trunk_tmpl64_layout(d.L, d.N_tmpl, d.N_tmpl_blocks, args->full_save, has_tail, &lay);
  if (ls != TC2_OK) return ls;
  if (args->weight_slab_bytes < lay.total_weight_bytes) return TC2_ERR_OOM;
  if (!ptr_add_ok(ctx.weight_slab_base, 0, args->weight_slab_bytes)) return TC2_ERR_OVERFLOW;
  if (!ctx.scratch_ptr || ctx.scratch_bytes < lay.peak_scratch_bytes || !ptr_aligned(ctx.scratch_ptr, kAlign)) {
    return TC2_ERR_OOM;
  }
  if (!ptr_add_ok(ctx.scratch_ptr, 0, ctx.scratch_bytes)) return TC2_ERR_OVERFLOW;
  const bool save = (args->save_for_bwd != 0u);
  if (save && (!ctx.tape_base || ctx.tape_bytes < lay.total_tape_bytes || !ptr_aligned(ctx.tape_base, kAlign))) {
    return TC2_ERR_OOM;
  }
  if (save && !ptr_add_ok(ctx.tape_base, 0, ctx.tape_bytes)) return TC2_ERR_OVERFLOW;

  const uint32_t Lp = tmpl64_l_eff(d.L);
  const bool need_pad = (Lp != d.L);
  uint64_t T_orig = 0, pair64_orig = 0, pair128_orig = 0;
  uint64_t T = 0, pair64 = 0, pair128 = 0, in_bytes = 0, out_bytes = 0, keep_bytes = 0, mask2d_bytes = 0, st2 = 0;
  if (!cmul(d.L, d.L, &T_orig) || !cmul3(T_orig, kCt, 2ULL, &pair64_orig) || !cmul3(T_orig, kCz, 2ULL, &pair128_orig) ||
      !cmul(Lp, Lp, &T) || !cmul3(T, kCt, 2ULL, &pair64) || !cmul3(T, kCz, 2ULL, &pair128) ||
      !cmul(d.N_tmpl, pair64_orig, &in_bytes) ||
      !cmul3(T, 2ULL, 4ULL, &st2) ||
      !cmul(d.L, d.L, &mask2d_bytes) ||
      (use_drop && !cmul3(static_cast<uint64_t>(d.N_tmpl) * d.N_tmpl_blocks, 4ULL * d.L, kCt, &keep_bytes))) {
    return TC2_ERR_OVERFLOW;
  }
  out_bytes = has_tail ? pair128_orig : in_bytes;
  if (!ptr_add_ok(args->tmpl_in_bf16, 0, in_bytes) ||
      !ptr_add_ok(args->tmpl_out_bf16, 0, out_bytes) ||
      (args->seq_mask_u8 && !ptr_add_ok(args->seq_mask_u8, 0, d.L)) ||
      (args->pair_mask_2d_u8 && !ptr_add_ok(args->pair_mask_2d_u8, 0, mask2d_bytes)) ||
      (use_drop && (!ptr_add_ok(args->keep_tmpl_u8, 0, keep_bytes) ||
                    !ptr_add_ok(args->pair_kr_f32, 0, sizeof(float))))) {
    return TC2_ERR_OVERFLOW;
  }

  // Pairwise writable-range overlap rejection across ALL operands BEFORE first launch!
  LiveRange rs[10];
  int nr = 0;
  rs[nr++] = {args->tmpl_in_bf16, in_bytes, false};
  rs[nr++] = {args->tmpl_out_bf16, out_bytes, true};
  rs[nr++] = {ctx.weight_slab_base, args->weight_slab_bytes, false};
  rs[nr++] = {ctx.scratch_ptr, lay.peak_scratch_bytes, true};
  rs[nr++] = {ctx.cublas_ws_ptr, ctx.cublas_ws_bytes, true};
  if (save) rs[nr++] = {ctx.tape_base, lay.total_tape_bytes, true};
  if (args->seq_mask_u8) rs[nr++] = {args->seq_mask_u8, d.L, false};
  if (args->pair_mask_2d_u8) rs[nr++] = {args->pair_mask_2d_u8, mask2d_bytes, false};
  if (use_drop) {
    rs[nr++] = {args->keep_tmpl_u8, keep_bytes, false};
    rs[nr++] = {args->pair_kr_f32, sizeof(float), false};
  }
  if (any_rw_overlap(rs, nr)) return TC2_ERR_INVALID_ARG;

#if !defined(TC2_HAS_CUDA)
  if (need_pad) return TC2_ERR_UNSUPPORTED_ARCH;
#endif

  T64BlockSlices bs{};
  if (!compute_t64_block_slices(T, &bs)) return TC2_ERR_OVERFLOW;
  uint64_t tm_pl = 0, ta_y = 0, ta_b = 0, ta_lse = 0, pt_m = 0, pair64_a = 0, st2_a = 0;
  if (!cmul3(T, 2ULL * kCt, 2ULL, &tm_pl) || !cmul3(T, 4ULL * kCt, 2ULL, &ta_y) ||
      !cmul3(T, 4ULL, 2ULL, &ta_b) || !cmul3(T, 4ULL, 4ULL, &ta_lse) ||
      !cmul3(T, 4ULL, 4ULL, &pt_m) || !align256(pair64, &pair64_a) || !align256(st2, &st2_a)) {
    return TC2_ERR_OVERFLOW;
  }

  const uint32_t batch_nt = tmpl_batch_nt(Lp, d.N_tmpl);
  const uint64_t bn = static_cast<uint64_t>(batch_nt);
  const uint64_t gemm_ptrs_b = bn * 3ULL * kCt * sizeof(void*);
  const uint64_t k_pad_b = bn * static_cast<uint64_t>(d.N_tmpl_blocks) * 4ULL * Lp * kCt;
  Bump sc{static_cast<uint8_t*>(ctx.scratch_ptr), lay.peak_scratch_bytes, 0, true};
  void* z_ping = sc.take_bytes(bn * pair64);
  void* z_pong = sc.take_bytes(bn * pair64);
  void* tmp_planes = sc.take_bytes(bn * tm_pl);
  void* tmp_tri = sc.take_bytes(bn * pair64);
  void* tmp_qkvg = sc.take_bytes(bn * ta_y);
  void* tmp_bias = sc.take_bytes(bn * ta_b);
  void* tmp_o = sc.take_bytes(bn * pair64);
  void* gemm_ptrs = sc.take_bytes(gemm_ptrs_b);
  void* summed = has_tail ? sc.take_bytes(pair64) : nullptr;
  void* avg_relu = has_tail ? sc.take_bytes(pair64) : nullptr;
  void* gemm_tmp = has_tail ? sc.take_bytes(pair128) : nullptr;
  void* z_pad_in = need_pad ? sc.take_bytes(bn * pair64) : nullptr;
  void* z_pad_out = need_pad ? sc.take_bytes(has_tail ? pair128 : (bn * pair64)) : nullptr;
  uint8_t* m_pad = need_pad ? static_cast<uint8_t*>(sc.take_bytes(Lp)) : nullptr;
  uint8_t* pm_pad = (need_pad && args->pair_mask_2d_u8) ? static_cast<uint8_t*>(sc.take_bytes(T)) : nullptr;
  uint8_t* k_pad = (need_pad && use_drop) ? static_cast<uint8_t*>(sc.take_bytes(k_pad_b)) : nullptr;
  if (!sc.ok) return TC2_ERR_OOM;

  const uint8_t* seq_m_eff = args->seq_mask_u8;
  const uint8_t* pm_eff = args->pair_mask_2d_u8;
#if defined(TC2_HAS_CUDA)
  if (need_pad) {
    Tc2Status ps = t64_pad_mask(ctx.stream, args->seq_mask_u8, m_pad, d.L, Lp);
    if (ps != TC2_OK) return ps;
    seq_m_eff = m_pad;
    if (args->pair_mask_2d_u8) {
      ps = t64_pad_pm2d(ctx.stream, args->pair_mask_2d_u8, pm_pad, d.L, Lp);
      if (ps != TC2_OK) return ps;
      pm_eff = pm_pad;
    }
  }
#else
  (void)z_pad_in; (void)m_pad; (void)pm_pad; (void)k_pad;
#endif

  const bool use_fused_tail = (has_tail != 0u) && (batch_nt == d.N_tmpl);
  if (has_tail && !use_fused_tail) {
    Tc2Status ze = tc2_t64_launch_zero_async(ctx.stream, summed, pair64);
    if (ze != TC2_OK) return ze;
  }

  auto* tape_u8 = static_cast<uint8_t*>(ctx.tape_base);
  const auto* w_base = static_cast<const uint8_t*>(ctx.weight_slab_base);
  const int dev = static_cast<int>(ctx.device_ordinal);
  const int L = static_cast<int>(Lp);
  const int64_t pair64_bf = static_cast<int64_t>(T * kCt);
  const int64_t tm_tri_bf = pair64_bf;
  const int64_t ta_y_bf = static_cast<int64_t>(T * 4ULL * kCt);
  const int64_t ta_b_bf = static_cast<int64_t>(T * 4ULL);
  const int64_t tape_t_bf = static_cast<int64_t>(lay.tmpl_bytes / 2ULL);
  const int64_t tape_t_f32 = static_cast<int64_t>(lay.tmpl_bytes / 4ULL);
  const int64_t tape_t_u32 = tape_t_f32;
  const uint64_t keep_t_orig_u8 = static_cast<uint64_t>(d.N_tmpl_blocks) * 4ULL * d.L * kCt;
  const int64_t keep_t_u8 = static_cast<int64_t>(static_cast<uint64_t>(d.N_tmpl_blocks) * 4ULL * Lp * kCt);
  const int64_t tail_t_bf = static_cast<int64_t>((pair64_a + st2_a) / 2ULL);
  const int64_t tail_t_f32 = static_cast<int64_t>((pair64_a + st2_a) / 4ULL);

  uint32_t nt_step = 0;
  for (uint32_t t0 = 0; t0 < d.N_tmpl; t0 += nt_step) {
    const uint32_t rem = d.N_tmpl - t0;
    const uint32_t nt_u = (rem < batch_nt) ? rem : batch_nt;
    nt_step = nt_u;
    const int nt = static_cast<int>(nt_u);
    const int64_t bn_c64T = static_cast<int64_t>(nt) * pair64_bf;
    const void* cur_z = static_cast<const uint8_t*>(args->tmpl_in_bf16) + t0 * pair64_orig;
    const uint8_t* keep_base_eff = use_drop ? args->keep_tmpl_u8 : nullptr;
    uint32_t keep_t0_eff = t0;
#if defined(TC2_HAS_CUDA)
    if (need_pad) {
      Tc2Status ps = t64_pad_c64_batch(ctx.stream, cur_z, z_pad_in, d.L, Lp, nt_u);
      if (ps != TC2_OK) return ps;
      cur_z = z_pad_in;
      if (use_drop) {
        ps = t64_pad_keep(
            ctx.stream, args->keep_tmpl_u8 + static_cast<uint64_t>(t0) * keep_t_orig_u8,
            k_pad, d.L, Lp, nt_u * d.N_tmpl_blocks * 4u);
        if (ps != TC2_OK) return ps;
        keep_base_eff = k_pad;
        keep_t0_eff = 0u;
      }
    }
#endif
    (void)keep_t_orig_u8;
    int64_t cur_z_stride = pair64_bf;
    uint8_t* t_tape = save ? (tape_u8 + t0 * lay.tmpl_bytes) : nullptr;
    const bool fsave = save && (args->full_save != 0u);

    for (uint32_t b = 0; b < d.N_tmpl_blocks; ++b) {
      const void* w_blk = w_base + b * kTmplBlockWeightBytes;
      const bool last_b = (b + 1u == d.N_tmpl_blocks);
      uint8_t* b_tape = fsave ? (t_tape + b * bs.total_bytes) : nullptr;
      uint8_t* next_b_tape = (fsave && !last_b) ? (t_tape + (b + 1u) * bs.total_bytes) : nullptr;

      // Only masked_copy block 0 entry from caller input; b >= 1 writes z5 directly to next entry!
      if (b == 0u && save && !fsave) {
        Tc2Status cp = tc2_t64_launch_masked_copy_batch(
            ctx.stream, t_tape, tape_t_bf, cur_z, cur_z_stride, seq_m_eff, L, nt);
        if (cp != TC2_OK) return cp;
      } else if (b == 0u && fsave) {
        Tc2Status cp = tc2_t64_launch_masked_copy_batch(
            ctx.stream, b_tape + bs.z_bounds[0], tape_t_bf, cur_z, cur_z_stride, seq_m_eff, L, nt);
        if (cp != TC2_OK) return cp;
      }

      void* z1 = fsave ? (b_tape + bs.z_bounds[1]) : ((cur_z == z_ping) ? z_pong : z_ping);
      void* z2 = fsave ? (b_tape + bs.z_bounds[2]) : ((z1 == z_ping) ? z_pong : z_ping);
      void* z3 = fsave ? (b_tape + bs.z_bounds[3]) : ((z2 == z_ping) ? z_pong : z_ping);
      void* z4 = fsave ? (b_tape + bs.z_bounds[4]) : ((z3 == z_ping) ? z_pong : z_ping);
      void* z5 = nullptr;
      int64_t z5_stride = pair64_bf;
      if (last_b) {
        if (has_tail) {
          z5 = (z4 == z_ping) ? z_pong : z_ping;
          z5_stride = pair64_bf;
        } else {
          z5 = need_pad ? z_pad_out : (static_cast<uint8_t*>(args->tmpl_out_bf16) + t0 * pair64_orig);
          z5_stride = pair64_bf;
        }
      } else if (fsave) {
        z5 = next_b_tape + bs.z_bounds[0];
        z5_stride = tape_t_bf;
      } else if (save) {
        z5 = t_tape + (b + 1u) * pair64_a;
        z5_stride = tape_t_bf;
      } else {
        z5 = (z4 == z_ping) ? z_pong : z_ping;
        z5_stride = pair64_bf;
      }

      const int64_t z1_s = fsave ? tape_t_bf : pair64_bf;
      const int64_t z2_s = fsave ? tape_t_bf : pair64_bf;
      const int64_t z3_s = fsave ? tape_t_bf : pair64_bf;
      const int64_t z4_s = fsave ? tape_t_bf : pair64_bf;
      const int64_t pl_b_s = fsave ? pair64_bf : bn_c64T;
      const int64_t pl_t_s = fsave ? tape_t_bf : pair64_bf;
      const int64_t tr_t_s = fsave ? tape_t_bf : tm_tri_bf;
      const int64_t st_t_s = fsave ? tape_t_f32 : 0;
      const int64_t qk_t_s = fsave ? tape_t_bf : ta_y_bf;
      const int64_t tb_t_s = fsave ? tape_t_bf : ta_b_bf;
      const int64_t to_t_s = fsave ? tape_t_bf : pair64_bf;
      const int64_t tl_t_s = fsave ? tape_t_f32 : 0;
      const int64_t pm_t_s = fsave ? tape_t_u32 : 0;

      const uint8_t* k0 = use_drop ? tmpl_keep_ptr(keep_base_eff, keep_t0_eff, b, d.N_tmpl_blocks, 0, Lp) : nullptr;
      const uint8_t* k1 = use_drop ? tmpl_keep_ptr(keep_base_eff, keep_t0_eff, b, d.N_tmpl_blocks, 1, Lp) : nullptr;
      const uint8_t* k2 = use_drop ? tmpl_keep_ptr(keep_base_eff, keep_t0_eff, b, d.N_tmpl_blocks, 2, Lp) : nullptr;
      const uint8_t* k3 = use_drop ? tmpl_keep_ptr(keep_base_eff, keep_t0_eff, b, d.N_tmpl_blocks, 3, Lp) : nullptr;

      Tc2Status st = TC2_OK;
      if (args->ta_first != 0u) {
        // Monomer order: TA_start -> TA_end -> TM_out -> TM_in -> PT (k0..k3 match prng_pack.py).
        st = tc2_t64_launch_ta_fwd_batch(
            ctx.stream, w_blk, 0, 1, fsave ? 1 : 0,
            cur_z, cur_z_stride, z1, z1_s,
            seq_m_eff, pm_eff, k0, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.ta_qkvg[0]) : tmp_qkvg, qk_t_s,
            fsave ? (b_tape + bs.ta_bias[0]) : tmp_bias, tb_t_s,
            fsave ? (b_tape + bs.ta_o[0]) : tmp_o, to_t_s,
            fsave ? (b_tape + bs.ta_lse[0]) : nullptr, tl_t_s,
            fsave ? (b_tape + bs.ta_st_in[0]) : nullptr, st_t_s,
            L, nt, args->eps_ta);
        if (st != TC2_OK) return st;

        st = tc2_t64_launch_ta_fwd_batch(
            ctx.stream, w_blk, 1, 1, fsave ? 1 : 0,
            z1, z1_s, z2, z2_s,
            seq_m_eff, pm_eff, k1, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.ta_qkvg[1]) : tmp_qkvg, qk_t_s,
            fsave ? (b_tape + bs.ta_bias[1]) : tmp_bias, tb_t_s,
            fsave ? (b_tape + bs.ta_o[1]) : tmp_o, to_t_s,
            fsave ? (b_tape + bs.ta_lse[1]) : nullptr, tl_t_s,
            fsave ? (b_tape + bs.ta_st_in[1]) : nullptr, st_t_s,
            L, nt, args->eps_ta);
        if (st != TC2_OK) return st;

        st = tc2_t64_launch_tm_fwd_batch(
            ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes, gemm_ptrs, gemm_ptrs_b,
            w_blk, 1, 1, fsave ? 1 : 0,
            z2, z2_s, z3, z3_s,
            seq_m_eff, pm_eff, k2, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.tm_planes[0]) : tmp_planes, pl_b_s, pl_t_s,
            fsave ? (b_tape + bs.tm_tri[0]) : tmp_tri, tr_t_s,
            fsave ? (b_tape + bs.tm_st_in[0]) : nullptr, st_t_s,
            fsave ? (b_tape + bs.tm_st_out[0]) : nullptr, st_t_s,
            fsave ? (b_tape + bs.tm_ps[0]) : nullptr, z3_s,
            fsave ? (b_tape + bs.tm_gs[0]) : nullptr, z3_s,
            L, nt, args->eps_tm_in, args->eps_tm_out);
        if (st != TC2_OK) return st;

        st = tc2_t64_launch_tm_fwd_batch(
            ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes, gemm_ptrs, gemm_ptrs_b,
            w_blk, 0, 1, fsave ? 1 : 0,
            z3, z3_s, z4, z4_s,
            seq_m_eff, pm_eff, k3, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.tm_planes[1]) : tmp_planes, pl_b_s, pl_t_s,
            fsave ? (b_tape + bs.tm_tri[1]) : tmp_tri, tr_t_s,
            fsave ? (b_tape + bs.tm_st_in[1]) : nullptr, st_t_s,
            fsave ? (b_tape + bs.tm_st_out[1]) : nullptr, st_t_s,
            fsave ? (b_tape + bs.tm_ps[1]) : nullptr, z4_s,
            fsave ? (b_tape + bs.tm_gs[1]) : nullptr, z4_s,
            L, nt, args->eps_tm_in, args->eps_tm_out);
        if (st != TC2_OK) return st;
      } else {
        // 1. TriMul outgoing
        st = tc2_t64_launch_tm_fwd_batch(
            ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes, gemm_ptrs, gemm_ptrs_b,
            w_blk, 1, 1, fsave ? 1 : 0,
            cur_z, cur_z_stride, z1, z1_s,
            seq_m_eff, pm_eff, k0, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.tm_planes[0]) : tmp_planes, pl_b_s, pl_t_s,
            fsave ? (b_tape + bs.tm_tri[0]) : tmp_tri, tr_t_s,
            fsave ? (b_tape + bs.tm_st_in[0]) : nullptr, st_t_s,
            fsave ? (b_tape + bs.tm_st_out[0]) : nullptr, st_t_s,
            fsave ? (b_tape + bs.tm_ps[0]) : nullptr, z1_s,
            fsave ? (b_tape + bs.tm_gs[0]) : nullptr, z1_s,
            L, nt, args->eps_tm_in, args->eps_tm_out);
        if (st != TC2_OK) return st;

        // 2. TriMul incoming
        st = tc2_t64_launch_tm_fwd_batch(
            ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes, gemm_ptrs, gemm_ptrs_b,
            w_blk, 0, 1, fsave ? 1 : 0,
            z1, z1_s, z2, z2_s,
            seq_m_eff, pm_eff, k1, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.tm_planes[1]) : tmp_planes, pl_b_s, pl_t_s,
            fsave ? (b_tape + bs.tm_tri[1]) : tmp_tri, tr_t_s,
            fsave ? (b_tape + bs.tm_st_in[1]) : nullptr, st_t_s,
            fsave ? (b_tape + bs.tm_st_out[1]) : nullptr, st_t_s,
            fsave ? (b_tape + bs.tm_ps[1]) : nullptr, z2_s,
            fsave ? (b_tape + bs.tm_gs[1]) : nullptr, z2_s,
            L, nt, args->eps_tm_in, args->eps_tm_out);
        if (st != TC2_OK) return st;

        // 3. TriAttn starting
        st = tc2_t64_launch_ta_fwd_batch(
            ctx.stream, w_blk, 0, 1, fsave ? 1 : 0,
            z2, z2_s, z3, z3_s,
            seq_m_eff, pm_eff, k2, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.ta_qkvg[0]) : tmp_qkvg, qk_t_s,
            fsave ? (b_tape + bs.ta_bias[0]) : tmp_bias, tb_t_s,
            fsave ? (b_tape + bs.ta_o[0]) : tmp_o, to_t_s,
            fsave ? (b_tape + bs.ta_lse[0]) : nullptr, tl_t_s,
            fsave ? (b_tape + bs.ta_st_in[0]) : nullptr, st_t_s,
            L, nt, args->eps_ta);
        if (st != TC2_OK) return st;

        // 4. TriAttn ending
        st = tc2_t64_launch_ta_fwd_batch(
            ctx.stream, w_blk, 1, 1, fsave ? 1 : 0,
            z3, z3_s, z4, z4_s,
            seq_m_eff, pm_eff, k3, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.ta_qkvg[1]) : tmp_qkvg, qk_t_s,
            fsave ? (b_tape + bs.ta_bias[1]) : tmp_bias, tb_t_s,
            fsave ? (b_tape + bs.ta_o[1]) : tmp_o, to_t_s,
            fsave ? (b_tape + bs.ta_lse[1]) : nullptr, tl_t_s,
            fsave ? (b_tape + bs.ta_st_in[1]) : nullptr, st_t_s,
            L, nt, args->eps_ta);
        if (st != TC2_OK) return st;
      }

      // 5. PairTransition (64->128->64, no dropout)
      st = tc2_t64_launch_pt_fwd_batch(
          ctx.stream, w_blk, 1, fsave ? 1 : 0,
          z4, z4_s, z5, z5_stride, seq_m_eff,
          fsave ? (b_tape + bs.pt_relu_1bit) : nullptr, pm_t_s,
          fsave ? (b_tape + bs.pt_st_in) : nullptr, st_t_s,
          L, nt, args->eps_pt);
      if (st != TC2_OK) return st;

      cur_z = z5;
      cur_z_stride = z5_stride;
    }

#if defined(TC2_HAS_CUDA)
    if (need_pad && !has_tail) {
      Tc2Status us = t64_unpad_c64_batch(
          ctx.stream, z_pad_out, static_cast<uint8_t*>(args->tmpl_out_bf16) + t0 * pair64_orig,
          d.L, Lp, nt_u);
      if (us != TC2_OK) return us;
    }
#endif

    if (has_tail) {
      const auto* w_tail = w_base + d.N_tmpl_blocks * kTmplBlockWeightBytes;
      uint8_t* tail_tape = save ? (tape_u8 + d.N_tmpl * lay.tmpl_bytes) : nullptr;
      if (use_fused_tail) {
        uint8_t* t_pre = tail_tape ? tail_tape : nullptr;
        uint8_t* t_st = t_pre ? (t_pre + pair64_a) : nullptr;
        uint8_t* sum_tape = tail_tape ? (tail_tape + d.N_tmpl * (pair64_a + st2_a)) : nullptr;
        Tc2Status ts = tc2_t64_launch_tail_fwd_batch(
            ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes,
            w_tail, cur_z, cur_z_stride,
            t_pre, tail_t_bf, t_st, tail_t_f32,
            sum_tape, avg_relu, gemm_tmp, need_pad ? z_pad_out : args->tmpl_out_bf16,
            seq_m_eff, L, static_cast<int>(d.N_tmpl), args->eps_out_ln);
        if (ts != TC2_OK) return ts;
        if (need_pad) {
          return tc2_t64_launch_c128_unpad_pair(
              ctx.stream, z_pad_out, args->tmpl_out_bf16, args->seq_mask_u8,
              static_cast<int>(d.L), static_cast<int>(Lp));
        }
        return TC2_OK;
      }
      const auto* ln_g = reinterpret_cast<const float*>(w_tail);
      const auto* ln_b = ln_g + kCt;
      for (int ti_loc = 0; ti_loc < nt; ++ti_loc) {
        const void* z_loc = static_cast<const uint8_t*>(cur_z) + static_cast<int64_t>(ti_loc) * cur_z_stride * 2;
        uint8_t* t_pre = tail_tape ? (tail_tape + (t0 + static_cast<uint32_t>(ti_loc)) * (pair64_a + st2_a)) : nullptr;
        uint8_t* t_st = t_pre ? (t_pre + pair64_a) : nullptr;
        if (t_pre) {
          Tc2Status cp = tc2_t64_launch_masked_copy_bf16(ctx.stream, t_pre, z_loc, seq_m_eff, L);
          if (cp != TC2_OK) return cp;
        }
        Tc2Status st = tc2_t64_launch_ln_fwd(
            ctx.stream, ln_g, ln_b, z_loc, avg_relu, t_st, seq_m_eff, L, args->eps_out_ln);
        if (st != TC2_OK) return st;
        st = tc2_t64_launch_add_bf16(ctx.stream, summed, avg_relu, summed, seq_m_eff, L);
        if (st != TC2_OK) return st;
      }
    }
  }

  if (has_tail) {
    if (save) {
      uint8_t* sum_tape = tape_u8 + d.N_tmpl * lay.tmpl_bytes + d.N_tmpl * (pair64_a + st2_a);
      Tc2Status cp = tc2_t64_launch_masked_copy_bf16(ctx.stream, sum_tape, summed, seq_m_eff, L);
      if (cp != TC2_OK) return cp;
    }
    const auto* w_tail = w_base + d.N_tmpl_blocks * kTmplBlockWeightBytes;
    Tc2Status ts = tc2_t64_launch_tail_fwd(
        ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes,
        w_tail, summed, avg_relu, gemm_tmp, need_pad ? z_pad_out : args->tmpl_out_bf16,
        seq_m_eff, L, static_cast<int>(d.N_tmpl));
    if (ts != TC2_OK) return ts;
    if (need_pad) {
      return tc2_t64_launch_c128_unpad_pair(
          ctx.stream, z_pad_out, args->tmpl_out_bf16, args->seq_mask_u8,
          static_cast<int>(d.L), static_cast<int>(Lp));
    }
    return TC2_OK;
  }
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_tmpl64_bwd(const Tc2Tmpl64RunArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->dout_bf16 || !args->din_bf16) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2Dims& d = *args->dims;
  const Tc2ExecContext& ctx = *args->ctx;
  if (d.L == 0 || d.L > kMaxL || d.C_t != kCt || d.N_tmpl == 0 ||
      d.N_tmpl > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
      d.N_tmpl_blocks == 0 || d.N_tmpl_blocks > TC2_MAX_TEMPLATE_BLOCKS) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->use_dropout > 1u || args->full_save > 1u || args->no_tail > 1u ||
      args->ta_first > 1u) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t has_tail = (args->no_tail == 0u) ? 1u : 0u;
  if (!valid_eps(args->eps_tm_in) || !valid_eps(args->eps_tm_out) ||
      !valid_eps(args->eps_ta) || !valid_eps(args->eps_pt) ||
      (has_tail && !valid_eps(args->eps_out_ln))) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!ctx.weight_slab_base || !ptr_aligned(ctx.weight_slab_base, kAlign)) return TC2_ERR_INVALID_ARG;
  if ((args->tmpl_weight_flags & TC2_WFLAG_HALF_SWAPPED_INCOMING) != 0u) return TC2_ERR_INVALID_ARG;
  {
    Tc2Status ws_st = validate_cublas_ws(ctx);
    if (ws_st != TC2_OK) return ws_st;
  }
  if (!ptr_aligned(args->dout_bf16, 16) || !ptr_aligned(args->din_bf16, 16)) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool use_drop = (args->use_dropout != 0u);
  if (use_drop) {
    if (!args->keep_tmpl_u8 || !args->pair_kr_f32) return TC2_ERR_INVALID_ARG;
    if (!ptr_aligned(args->keep_tmpl_u8, 8) || !ptr_aligned(args->pair_kr_f32, 4)) {
      return TC2_ERR_INVALID_ARG;
    }
  }
  Tc2Tmpl64TapeLayout lay{};
  Tc2Status ls = tc2_trunk_tmpl64_layout(d.L, d.N_tmpl, d.N_tmpl_blocks, args->full_save, has_tail, &lay);
  if (ls != TC2_OK) return ls;
  if (args->weight_slab_bytes < lay.total_weight_bytes) return TC2_ERR_OOM;
  if (!ptr_add_ok(ctx.weight_slab_base, 0, args->weight_slab_bytes)) return TC2_ERR_OVERFLOW;
  if (!ctx.tape_base || ctx.tape_bytes < lay.total_tape_bytes || !ptr_aligned(ctx.tape_base, kAlign)) {
    return TC2_ERR_OOM;
  }
  if (!ptr_add_ok(ctx.tape_base, 0, ctx.tape_bytes)) return TC2_ERR_OVERFLOW;
  if (!ctx.scratch_ptr || ctx.scratch_bytes < lay.peak_scratch_bytes || !ptr_aligned(ctx.scratch_ptr, kAlign)) {
    return TC2_ERR_OOM;
  }
  if (!ptr_add_ok(ctx.scratch_ptr, 0, ctx.scratch_bytes)) return TC2_ERR_OVERFLOW;

  const uint32_t Lp = tmpl64_l_eff(d.L);
  const bool need_pad = (Lp != d.L);
  uint64_t T_orig = 0, pair64_orig = 0, pair128_orig = 0;
  uint64_t T = 0, pair64 = 0, pair128 = 0, in_bytes = 0, out_bytes = 0, keep_bytes = 0, mask2d_bytes = 0, st2 = 0;
  if (!cmul(d.L, d.L, &T_orig) || !cmul3(T_orig, kCt, 2ULL, &pair64_orig) || !cmul3(T_orig, kCz, 2ULL, &pair128_orig) ||
      !cmul(Lp, Lp, &T) || !cmul3(T, kCt, 2ULL, &pair64) || !cmul3(T, kCz, 2ULL, &pair128) ||
      !cmul(d.N_tmpl, pair64_orig, &in_bytes) ||
      !cmul3(T, 2ULL, 4ULL, &st2) ||
      !cmul(d.L, d.L, &mask2d_bytes) ||
      (use_drop && !cmul3(static_cast<uint64_t>(d.N_tmpl) * d.N_tmpl_blocks, 4ULL * d.L, kCt, &keep_bytes))) {
    return TC2_ERR_OVERFLOW;
  }
  out_bytes = has_tail ? pair128_orig : in_bytes;
  if (!ptr_add_ok(args->dout_bf16, 0, out_bytes) ||
      !ptr_add_ok(args->din_bf16, 0, in_bytes) ||
      (args->seq_mask_u8 && !ptr_add_ok(args->seq_mask_u8, 0, d.L)) ||
      (args->pair_mask_2d_u8 && !ptr_add_ok(args->pair_mask_2d_u8, 0, mask2d_bytes)) ||
      (use_drop && (!ptr_add_ok(args->keep_tmpl_u8, 0, keep_bytes) ||
                    !ptr_add_ok(args->pair_kr_f32, 0, sizeof(float))))) {
    return TC2_ERR_OVERFLOW;
  }

  LiveRange rs[10];
  int nr = 0;
  rs[nr++] = {args->dout_bf16, out_bytes, false};
  rs[nr++] = {args->din_bf16, in_bytes, true};
  rs[nr++] = {ctx.weight_slab_base, args->weight_slab_bytes, false};
  rs[nr++] = {ctx.tape_base, lay.total_tape_bytes, false};
  rs[nr++] = {ctx.scratch_ptr, lay.peak_scratch_bytes, true};
  rs[nr++] = {ctx.cublas_ws_ptr, ctx.cublas_ws_bytes, true};
  if (args->seq_mask_u8) rs[nr++] = {args->seq_mask_u8, d.L, false};
  if (args->pair_mask_2d_u8) rs[nr++] = {args->pair_mask_2d_u8, mask2d_bytes, false};
  if (use_drop) {
    rs[nr++] = {args->keep_tmpl_u8, keep_bytes, false};
    rs[nr++] = {args->pair_kr_f32, sizeof(float), false};
  }
  if (any_rw_overlap(rs, nr)) return TC2_ERR_INVALID_ARG;

#if !defined(TC2_HAS_CUDA)
  if (need_pad) return TC2_ERR_UNSUPPORTED_ARCH;
#endif

  T64BlockSlices bs{};
  if (!compute_t64_block_slices(T, &bs)) return TC2_ERR_OVERFLOW;
  uint64_t tm_pl = 0, ta_y = 0, ta_b = 0, ta_lse = 0, pt_m = 0, pair64_a = 0, st2_a = 0;
  if (!cmul3(T, 2ULL * kCt, 2ULL, &tm_pl) || !cmul3(T, 4ULL * kCt, 2ULL, &ta_y) ||
      !cmul3(T, 4ULL, 2ULL, &ta_b) || !cmul3(T, 4ULL, 4ULL, &ta_lse) ||
      !cmul3(T, 4ULL, 4ULL, &pt_m) || !align256(pair64, &pair64_a) || !align256(st2, &st2_a)) {
    return TC2_ERR_OVERFLOW;
  }

  const uint32_t batch_nt = tmpl_batch_nt(Lp, d.N_tmpl);
  const uint64_t bn = static_cast<uint64_t>(batch_nt);
  const uint64_t gemm_ptrs_b = bn * 3ULL * kCt * sizeof(void*);
  const uint64_t k_pad_b = bn * static_cast<uint64_t>(d.N_tmpl_blocks) * 4ULL * Lp * kCt;
  uint64_t tm_tr_bwd = 0, ta_tr_bwd = 0;
  if (!add_aligned(&tm_tr_bwd, bn * pair64) || !add_aligned(&tm_tr_bwd, bn * pair64) ||
      !add_aligned(&tm_tr_bwd, bn * tm_pl) || !add_aligned(&tm_tr_bwd, bn * tm_pl) ||
      !add_aligned(&ta_tr_bwd, bn * ta_y) || !add_aligned(&ta_tr_bwd, bn * pair64) ||
      !add_aligned(&ta_tr_bwd, bn * ta_lse) || !add_aligned(&ta_tr_bwd, bn * ta_lse)) {
    return TC2_ERR_OVERFLOW;
  }
  const uint64_t sub_max = (tm_tr_bwd > ta_tr_bwd) ? tm_tr_bwd : ta_tr_bwd;

  Bump sc{static_cast<uint8_t*>(ctx.scratch_ptr), lay.peak_scratch_bytes, 0, true};
  uint8_t* replay_buf = static_cast<uint8_t*>(sc.take_bytes(bn * bs.total_bytes));
  void* dz_ping = sc.take_bytes(bn * pair64);
  void* dz_pong = sc.take_bytes(bn * pair64);
  // Reserve full max(tm_tr_bwd, ta_tr_bwd) BEFORE tail buffers so TA/TM overlay cannot clobber d_tmpl_tail!
  uint8_t* sub_base = static_cast<uint8_t*>(sc.take_bytes(sub_max));
  void* gemm_ptrs = sc.take_bytes(gemm_ptrs_b);
  void* d_relu_tail = has_tail ? sc.take_bytes(pair64) : nullptr;
  void* d_tmpl_tail = has_tail ? sc.take_bytes(pair64) : nullptr;
  void* din_pad = need_pad ? sc.take_bytes(bn * pair64) : nullptr;
  void* dout_pad = need_pad ? sc.take_bytes(has_tail ? pair128 : (bn * pair64)) : nullptr;
  uint8_t* m_pad = need_pad ? static_cast<uint8_t*>(sc.take_bytes(Lp)) : nullptr;
  uint8_t* pm_pad = (need_pad && args->pair_mask_2d_u8) ? static_cast<uint8_t*>(sc.take_bytes(T)) : nullptr;
  uint8_t* k_pad = (need_pad && use_drop) ? static_cast<uint8_t*>(sc.take_bytes(k_pad_b)) : nullptr;
  void* d_tri = nullptr;
  void* d_lnx_g = nullptr;
  void* d_planes = nullptr;
  void* planes_san = nullptr;
  void* dqkvg = nullptr;
  void* do_buf = nullptr;
  void* delta = nullptr;
  void* dbias_f32 = nullptr;
  {
    Bump sub_tm{sub_base, sub_max, 0, true};
    d_tri = sub_tm.take_bytes(bn * pair64);
    d_lnx_g = sub_tm.take_bytes(bn * pair64);
    d_planes = sub_tm.take_bytes(bn * tm_pl);
    planes_san = sub_tm.take_bytes(bn * tm_pl);
    if (!sub_tm.ok) return TC2_ERR_OOM;
    Bump sub_ta{sub_base, sub_max, 0, true};
    dqkvg = sub_ta.take_bytes(bn * ta_y);
    do_buf = sub_ta.take_bytes(bn * pair64);
    delta = sub_ta.take_bytes(bn * ta_lse);
    dbias_f32 = sub_ta.take_bytes(bn * ta_lse);
    if (!sub_ta.ok) return TC2_ERR_OOM;
  }
  if (!sc.ok) return TC2_ERR_OOM;

  const uint8_t* seq_m_eff = args->seq_mask_u8;
  const uint8_t* pm_eff = args->pair_mask_2d_u8;
#if defined(TC2_HAS_CUDA)
  if (need_pad) {
    Tc2Status ps = t64_pad_mask(ctx.stream, args->seq_mask_u8, m_pad, d.L, Lp);
    if (ps != TC2_OK) return ps;
    seq_m_eff = m_pad;
    if (args->pair_mask_2d_u8) {
      ps = t64_pad_pm2d(ctx.stream, args->pair_mask_2d_u8, pm_pad, d.L, Lp);
      if (ps != TC2_OK) return ps;
      pm_eff = pm_pad;
    }
    if (has_tail) {
      ps = tc2_t64_launch_c128_pad_pair(
          ctx.stream, args->dout_bf16, dout_pad, args->seq_mask_u8,
          static_cast<int>(d.L), static_cast<int>(Lp));
      if (ps != TC2_OK) return ps;
    }
  }
#else
  (void)m_pad; (void)pm_pad; (void)k_pad;
#endif

  const auto* tape_u8 = static_cast<const uint8_t*>(ctx.tape_base);
  const auto* w_base = static_cast<const uint8_t*>(ctx.weight_slab_base);
  const int dev = static_cast<int>(ctx.device_ordinal);
  const int L = static_cast<int>(Lp);
  const int64_t pair64_bf = static_cast<int64_t>(T * kCt);
  const int64_t st2_f32 = static_cast<int64_t>(T * 2ULL);
  const int64_t tm_tri_bf = pair64_bf;
  const int64_t ta_y_bf = static_cast<int64_t>(T * 4ULL * kCt);
  const int64_t ta_b_bf = static_cast<int64_t>(T * 4ULL);
  const int64_t ta_lse_f32 = static_cast<int64_t>(T * 4ULL);
  const int64_t pt_m_u32 = static_cast<int64_t>(T * 4ULL);
  const int64_t tape_t_bf = static_cast<int64_t>(lay.tmpl_bytes / 2ULL);
  const int64_t tape_t_f32 = static_cast<int64_t>(lay.tmpl_bytes / 4ULL);
  const int64_t tape_t_u32 = tape_t_f32;
  const uint64_t keep_t_orig_u8 = static_cast<uint64_t>(d.N_tmpl_blocks) * 4ULL * d.L * kCt;
  const int64_t keep_t_u8 = static_cast<int64_t>(static_cast<uint64_t>(d.N_tmpl_blocks) * 4ULL * Lp * kCt);
  const int64_t tail_t_bf = static_cast<int64_t>((pair64_a + st2_a) / 2ULL);
  const int64_t tail_t_f32 = static_cast<int64_t>((pair64_a + st2_a) / 4ULL);

  if (has_tail) {
    const auto* w_tail = w_base + d.N_tmpl_blocks * kTmplBlockWeightBytes;
    const auto* sum_tape = tape_u8 + d.N_tmpl * lay.tmpl_bytes + d.N_tmpl * (pair64_a + st2_a);
    Tc2Status st = tc2_t64_launch_tail_bwd(
        ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes,
        w_tail, sum_tape, need_pad ? dout_pad : args->dout_bf16, d_relu_tail, d_tmpl_tail,
        seq_m_eff, L, static_cast<int>(d.N_tmpl));
    if (st != TC2_OK) return st;
  }

  // Batched replay_buf slices: [nt, slice_elems] (and planes as [2, nt, 64, T]!).
  uint64_t rep_off = 0;
  auto rtake = [&](uint64_t bytes) -> uint8_t* {
    uint64_t s = 0, a = 0;
    align256(rep_off, &s);
    align256(bytes, &a);
    rep_off = s + a;
    return replay_buf + s;
  };
  uint8_t* r_z[5]{};
  uint8_t* r_tm_pl[2]{};
  uint8_t* r_tm_tr[2]{};
  uint8_t* r_tm_si[2]{};
  uint8_t* r_tm_so[2]{};
  uint8_t* r_tm_ps[2]{};
  uint8_t* r_tm_gs[2]{};
  uint8_t* r_ta_qk[2]{};
  uint8_t* r_ta_bi[2]{};
  uint8_t* r_ta_o[2]{};
  uint8_t* r_ta_ls[2]{};
  uint8_t* r_ta_si[2]{};
  uint8_t* r_pt_m = nullptr;
  uint8_t* r_pt_si = nullptr;
  for (int i = 0; i < 5; ++i) r_z[i] = rtake(bn * pair64);
  for (int d_i = 0; d_i < 2; ++d_i) {
    r_tm_pl[d_i] = rtake(bn * tm_pl);
    r_tm_tr[d_i] = rtake(bn * pair64);
    r_tm_si[d_i] = rtake(bn * st2);
    r_tm_so[d_i] = rtake(bn * st2);
    r_tm_ps[d_i] = rtake(bn * pair64);
    r_tm_gs[d_i] = rtake(bn * pair64);
  }
  for (int d_i = 0; d_i < 2; ++d_i) {
    r_ta_qk[d_i] = rtake(bn * ta_y);
    r_ta_bi[d_i] = rtake(bn * ta_b);
    r_ta_o[d_i] = rtake(bn * pair64);
    r_ta_ls[d_i] = rtake(bn * ta_lse);
    r_ta_si[d_i] = rtake(bn * st2);
  }
  r_pt_m = rtake(bn * pt_m);
  r_pt_si = rtake(bn * st2);
  if (rep_off > bn * bs.total_bytes) return TC2_ERR_OOM;

  uint32_t nt_step = 0;
  for (uint32_t t0 = 0; t0 < d.N_tmpl; t0 += nt_step) {
    const uint32_t rem = d.N_tmpl - t0;
    const uint32_t nt_u = (rem < batch_nt) ? rem : batch_nt;
    nt_step = nt_u;
    const int nt = static_cast<int>(nt_u);
    const int64_t bn_c64T = static_cast<int64_t>(nt) * pair64_bf;
    const uint8_t* t_tape = tape_u8 + t0 * lay.tmpl_bytes;
    const uint8_t* keep_base_eff = use_drop ? args->keep_tmpl_u8 : nullptr;
    uint32_t keep_t0_eff = t0;
#if defined(TC2_HAS_CUDA)
    if (need_pad && use_drop) {
      Tc2Status ps = t64_pad_keep(
          ctx.stream, args->keep_tmpl_u8 + static_cast<uint64_t>(t0) * keep_t_orig_u8,
          k_pad, d.L, Lp, nt_u * d.N_tmpl_blocks * 4u);
      if (ps != TC2_OK) return ps;
      keep_base_eff = k_pad;
      keep_t0_eff = 0u;
    }
#endif
    (void)keep_t_orig_u8;
    const void* cur_dz = nullptr;
    int64_t cur_dz_stride = pair64_bf;
    if (has_tail) {
      const auto* w_tail = w_base + d.N_tmpl_blocks * kTmplBlockWeightBytes;
      const auto* ln_g = reinterpret_cast<const float*>(w_tail);
      const uint8_t* tail_t = tape_u8 + d.N_tmpl * lay.tmpl_bytes + t0 * (pair64_a + st2_a);
      Tc2Status st = tc2_t64_launch_ln_bwd_batch(
          ctx.stream, ln_g,
          tail_t, tail_t_bf, d_tmpl_tail, tail_t + pair64_a, tail_t_f32,
          dz_pong, pair64_bf, seq_m_eff, L, nt);
      if (st != TC2_OK) return st;
      cur_dz = dz_pong;
      cur_dz_stride = pair64_bf;
    } else {
      cur_dz = static_cast<const uint8_t*>(args->dout_bf16) + t0 * pair64_orig;
#if defined(TC2_HAS_CUDA)
      if (need_pad) {
        Tc2Status ps = t64_pad_c64_batch(ctx.stream, cur_dz, dout_pad, d.L, Lp, nt_u);
        if (ps != TC2_OK) return ps;
        cur_dz = dout_pad;
      }
#endif
      cur_dz_stride = pair64_bf;
    }

    for (int64_t bi = static_cast<int64_t>(d.N_tmpl_blocks) - 1; bi >= 0; --bi) {
      const uint32_t b = static_cast<uint32_t>(bi);
      const void* w_blk = w_base + b * kTmplBlockWeightBytes;
      const bool first_b = (b == 0u);
      const bool fsave = (args->full_save != 0u);
      const uint8_t* b_tape = fsave ? (t_tape + b * bs.total_bytes) : nullptr;
      const void* z0 = fsave ? (b_tape + bs.z_bounds[0]) : (t_tape + b * pair64_a);
      const int64_t z0_s = tape_t_bf;

      const uint8_t* k0 = use_drop ? tmpl_keep_ptr(keep_base_eff, keep_t0_eff, b, d.N_tmpl_blocks, 0, Lp) : nullptr;
      const uint8_t* k1 = use_drop ? tmpl_keep_ptr(keep_base_eff, keep_t0_eff, b, d.N_tmpl_blocks, 1, Lp) : nullptr;
      const uint8_t* k2 = use_drop ? tmpl_keep_ptr(keep_base_eff, keep_t0_eff, b, d.N_tmpl_blocks, 2, Lp) : nullptr;
      const uint8_t* k3 = use_drop ? tmpl_keep_ptr(keep_base_eff, keep_t0_eff, b, d.N_tmpl_blocks, 3, Lp) : nullptr;

      // Tier 1: replay forward EXACTLY 1x into batched replay_buf (planes contiguous [2, nt, 64, T]!).
      if (!fsave) {
        Tc2Status st = TC2_OK;
        if (args->ta_first != 0u) {
          st = tc2_t64_launch_ta_fwd_batch(
              ctx.stream, w_blk, 0, 1, 1, z0, z0_s, r_z[1], pair64_bf,
              seq_m_eff, pm_eff, k0, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
              r_ta_qk[0], ta_y_bf, r_ta_bi[0], ta_b_bf, r_ta_o[0], pair64_bf,
              r_ta_ls[0], ta_lse_f32, r_ta_si[0], st2_f32, L, nt, args->eps_ta);
          if (st != TC2_OK) return st;
          st = tc2_t64_launch_ta_fwd_batch(
              ctx.stream, w_blk, 1, 1, 1, r_z[1], pair64_bf, r_z[2], pair64_bf,
              seq_m_eff, pm_eff, k1, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
              r_ta_qk[1], ta_y_bf, r_ta_bi[1], ta_b_bf, r_ta_o[1], pair64_bf,
              r_ta_ls[1], ta_lse_f32, r_ta_si[1], st2_f32, L, nt, args->eps_ta);
          if (st != TC2_OK) return st;
          st = tc2_t64_launch_tm_fwd_batch(
              ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes, gemm_ptrs, gemm_ptrs_b,
              w_blk, 1, 1, 1, r_z[2], pair64_bf, r_z[3], pair64_bf,
              seq_m_eff, pm_eff, k2, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
              r_tm_pl[0], bn_c64T, pair64_bf,
              r_tm_tr[0], tm_tri_bf, r_tm_si[0], st2_f32, r_tm_so[0], st2_f32,
              r_tm_ps[0], pair64_bf, r_tm_gs[0], pair64_bf,
              L, nt, args->eps_tm_in, args->eps_tm_out);
          if (st != TC2_OK) return st;
          st = tc2_t64_launch_tm_fwd_batch(
              ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes, gemm_ptrs, gemm_ptrs_b,
              w_blk, 0, 1, 1, r_z[3], pair64_bf, r_z[4], pair64_bf,
              seq_m_eff, pm_eff, k3, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
              r_tm_pl[1], bn_c64T, pair64_bf,
              r_tm_tr[1], tm_tri_bf, r_tm_si[1], st2_f32, r_tm_so[1], st2_f32,
              r_tm_ps[1], pair64_bf, r_tm_gs[1], pair64_bf,
              L, nt, args->eps_tm_in, args->eps_tm_out);
          if (st != TC2_OK) return st;
        } else {
          st = tc2_t64_launch_tm_fwd_batch(
              ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes, gemm_ptrs, gemm_ptrs_b,
              w_blk, 1, 1, 1, z0, z0_s, r_z[1], pair64_bf,
              seq_m_eff, pm_eff, k0, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
              r_tm_pl[0], bn_c64T, pair64_bf,
              r_tm_tr[0], tm_tri_bf, r_tm_si[0], st2_f32, r_tm_so[0], st2_f32,
              r_tm_ps[0], pair64_bf, r_tm_gs[0], pair64_bf,
              L, nt, args->eps_tm_in, args->eps_tm_out);
          if (st != TC2_OK) return st;
          st = tc2_t64_launch_tm_fwd_batch(
              ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes, gemm_ptrs, gemm_ptrs_b,
              w_blk, 0, 1, 1, r_z[1], pair64_bf, r_z[2], pair64_bf,
              seq_m_eff, pm_eff, k1, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
              r_tm_pl[1], bn_c64T, pair64_bf,
              r_tm_tr[1], tm_tri_bf, r_tm_si[1], st2_f32, r_tm_so[1], st2_f32,
              r_tm_ps[1], pair64_bf, r_tm_gs[1], pair64_bf,
              L, nt, args->eps_tm_in, args->eps_tm_out);
          if (st != TC2_OK) return st;
          st = tc2_t64_launch_ta_fwd_batch(
              ctx.stream, w_blk, 0, 1, 1, r_z[2], pair64_bf, r_z[3], pair64_bf,
              seq_m_eff, pm_eff, k2, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
              r_ta_qk[0], ta_y_bf, r_ta_bi[0], ta_b_bf, r_ta_o[0], pair64_bf,
              r_ta_ls[0], ta_lse_f32, r_ta_si[0], st2_f32, L, nt, args->eps_ta);
          if (st != TC2_OK) return st;
          st = tc2_t64_launch_ta_fwd_batch(
              ctx.stream, w_blk, 1, 1, 1, r_z[3], pair64_bf, r_z[4], pair64_bf,
              seq_m_eff, pm_eff, k3, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
              r_ta_qk[1], ta_y_bf, r_ta_bi[1], ta_b_bf, r_ta_o[1], pair64_bf,
              r_ta_ls[1], ta_lse_f32, r_ta_si[1], st2_f32, L, nt, args->eps_ta);
          if (st != TC2_OK) return st;
        }
        st = tc2_t64_launch_pt_fwd_batch(
            ctx.stream, w_blk, 1, 1, r_z[4], pair64_bf, r_z[0], pair64_bf,
            seq_m_eff, r_pt_m, pt_m_u32, r_pt_si, st2_f32, L, nt, args->eps_pt);
        if (st != TC2_OK) return st;
      }

      const void* z1 = fsave ? (b_tape + bs.z_bounds[1]) : r_z[1];
      const void* z2 = fsave ? (b_tape + bs.z_bounds[2]) : r_z[2];
      const void* z3 = fsave ? (b_tape + bs.z_bounds[3]) : r_z[3];
      const void* z4 = fsave ? (b_tape + bs.z_bounds[4]) : r_z[4];
      const int64_t zb_s = fsave ? tape_t_bf : pair64_bf;
      const int64_t pl_b_s = fsave ? pair64_bf : bn_c64T;
      const int64_t pl_t_s = fsave ? tape_t_bf : pair64_bf;
      const int64_t tr_t_s = fsave ? tape_t_bf : tm_tri_bf;
      const int64_t st_t_s = fsave ? tape_t_f32 : st2_f32;
      const int64_t qk_t_s = fsave ? tape_t_bf : ta_y_bf;
      const int64_t tb_t_s = fsave ? tape_t_bf : ta_b_bf;
      const int64_t to_t_s = fsave ? tape_t_bf : pair64_bf;
      const int64_t tl_t_s = fsave ? tape_t_f32 : ta_lse_f32;
      const int64_t pm_t_s = fsave ? tape_t_u32 : pt_m_u32;

      void* dz4 = (cur_dz == dz_ping) ? dz_pong : dz_ping;
      void* dz3 = (dz4 == dz_ping) ? dz_pong : dz_ping;
      void* dz2 = (dz3 == dz_ping) ? dz_pong : dz_ping;
      void* dz1 = (dz2 == dz_ping) ? dz_pong : dz_ping;
      void* dz0 = first_b ? (need_pad ? din_pad : (static_cast<uint8_t*>(args->din_bf16) + t0 * pair64_orig))
                          : ((dz1 == dz_ping) ? dz_pong : dz_ping);

      // 5. PairTransition bwd
      Tc2Status st = tc2_t64_launch_pt_bwd_batch(
          ctx.stream, w_blk, 1, 0, z4, zb_s, cur_dz, cur_dz_stride, dz4, pair64_bf,
          seq_m_eff,
          fsave ? (b_tape + bs.pt_relu_1bit) : r_pt_m, pm_t_s,
          fsave ? (b_tape + bs.pt_st_in) : r_pt_si, st_t_s,
          L, nt, args->eps_pt);
      if (st != TC2_OK) return st;

      if (args->ta_first != 0u) {
        // Monomer reverse: TM_in -> TM_out -> TA_end -> TA_start
        st = tc2_t64_launch_tm_bwd_batch(
            ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes,
            w_blk, 0, 1, 0, z3, zb_s, dz4, pair64_bf, dz3, pair64_bf,
            seq_m_eff, pm_eff, k3, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.tm_planes[1]) : r_tm_pl[1], pl_b_s, pl_t_s,
            fsave ? (b_tape + bs.tm_tri[1]) : r_tm_tr[1], tr_t_s,
            fsave ? (b_tape + bs.tm_st_in[1]) : r_tm_si[1], st_t_s,
            fsave ? (b_tape + bs.tm_st_out[1]) : r_tm_so[1], st_t_s,
            fsave ? (b_tape + bs.tm_ps[1]) : r_tm_ps[1], zb_s,
            fsave ? (b_tape + bs.tm_gs[1]) : r_tm_gs[1], zb_s,
            d_tri, d_lnx_g, d_planes, planes_san, L, nt, args->eps_tm_in, args->eps_tm_out,
            fsave ? 0u : 1u);
        if (st != TC2_OK) return st;

        st = tc2_t64_launch_tm_bwd_batch(
            ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes,
            w_blk, 1, 1, 0, z2, zb_s, dz3, pair64_bf, dz2, pair64_bf,
            seq_m_eff, pm_eff, k2, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.tm_planes[0]) : r_tm_pl[0], pl_b_s, pl_t_s,
            fsave ? (b_tape + bs.tm_tri[0]) : r_tm_tr[0], tr_t_s,
            fsave ? (b_tape + bs.tm_st_in[0]) : r_tm_si[0], st_t_s,
            fsave ? (b_tape + bs.tm_st_out[0]) : r_tm_so[0], st_t_s,
            fsave ? (b_tape + bs.tm_ps[0]) : r_tm_ps[0], zb_s,
            fsave ? (b_tape + bs.tm_gs[0]) : r_tm_gs[0], zb_s,
            d_tri, d_lnx_g, d_planes, planes_san, L, nt, args->eps_tm_in, args->eps_tm_out,
            fsave ? 0u : 1u);
        if (st != TC2_OK) return st;

        st = tc2_t64_launch_ta_bwd_batch(
            ctx.stream, w_blk, 1, 1, 0, z1, zb_s, dz2, pair64_bf, dz1, pair64_bf,
            seq_m_eff, pm_eff, k1, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.ta_qkvg[1]) : r_ta_qk[1], qk_t_s,
            fsave ? (b_tape + bs.ta_bias[1]) : r_ta_bi[1], tb_t_s,
            fsave ? (b_tape + bs.ta_o[1]) : r_ta_o[1], to_t_s,
            fsave ? (b_tape + bs.ta_lse[1]) : r_ta_ls[1], tl_t_s,
            fsave ? (b_tape + bs.ta_st_in[1]) : r_ta_si[1], st_t_s,
            dqkvg, do_buf, delta, dbias_f32, L, nt, args->eps_ta, nullptr);
        if (st != TC2_OK) return st;

        st = tc2_t64_launch_ta_bwd_batch(
            ctx.stream, w_blk, 0, 1, 0, z0, z0_s, dz1, pair64_bf, dz0, pair64_bf,
            seq_m_eff, pm_eff, k0, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.ta_qkvg[0]) : r_ta_qk[0], qk_t_s,
            fsave ? (b_tape + bs.ta_bias[0]) : r_ta_bi[0], tb_t_s,
            fsave ? (b_tape + bs.ta_o[0]) : r_ta_o[0], to_t_s,
            fsave ? (b_tape + bs.ta_lse[0]) : r_ta_ls[0], tl_t_s,
            fsave ? (b_tape + bs.ta_st_in[0]) : r_ta_si[0], st_t_s,
            dqkvg, do_buf, delta, dbias_f32, L, nt, args->eps_ta, nullptr);
        if (st != TC2_OK) return st;
      } else {
        // 4. TriAttn ending bwd
        st = tc2_t64_launch_ta_bwd_batch(
            ctx.stream, w_blk, 1, 1, 0, z3, zb_s, dz4, pair64_bf, dz3, pair64_bf,
            seq_m_eff, pm_eff, k3, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.ta_qkvg[1]) : r_ta_qk[1], qk_t_s,
            fsave ? (b_tape + bs.ta_bias[1]) : r_ta_bi[1], tb_t_s,
            fsave ? (b_tape + bs.ta_o[1]) : r_ta_o[1], to_t_s,
            fsave ? (b_tape + bs.ta_lse[1]) : r_ta_ls[1], tl_t_s,
            fsave ? (b_tape + bs.ta_st_in[1]) : r_ta_si[1], st_t_s,
            dqkvg, do_buf, delta, dbias_f32, L, nt, args->eps_ta, nullptr);
        if (st != TC2_OK) return st;

        // 3. TriAttn starting bwd
        st = tc2_t64_launch_ta_bwd_batch(
            ctx.stream, w_blk, 0, 1, 0, z2, zb_s, dz3, pair64_bf, dz2, pair64_bf,
            seq_m_eff, pm_eff, k2, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.ta_qkvg[0]) : r_ta_qk[0], qk_t_s,
            fsave ? (b_tape + bs.ta_bias[0]) : r_ta_bi[0], tb_t_s,
            fsave ? (b_tape + bs.ta_o[0]) : r_ta_o[0], to_t_s,
            fsave ? (b_tape + bs.ta_lse[0]) : r_ta_ls[0], tl_t_s,
            fsave ? (b_tape + bs.ta_st_in[0]) : r_ta_si[0], st_t_s,
            dqkvg, do_buf, delta, dbias_f32, L, nt, args->eps_ta, nullptr);
        if (st != TC2_OK) return st;

        // 2. TriMul incoming bwd
        st = tc2_t64_launch_tm_bwd_batch(
            ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes,
            w_blk, 0, 1, 0, z1, zb_s, dz2, pair64_bf, dz1, pair64_bf,
            seq_m_eff, pm_eff, k1, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.tm_planes[1]) : r_tm_pl[1], pl_b_s, pl_t_s,
            fsave ? (b_tape + bs.tm_tri[1]) : r_tm_tr[1], tr_t_s,
            fsave ? (b_tape + bs.tm_st_in[1]) : r_tm_si[1], st_t_s,
            fsave ? (b_tape + bs.tm_st_out[1]) : r_tm_so[1], st_t_s,
            fsave ? (b_tape + bs.tm_ps[1]) : r_tm_ps[1], zb_s,
            fsave ? (b_tape + bs.tm_gs[1]) : r_tm_gs[1], zb_s,
            d_tri, d_lnx_g, d_planes, planes_san, L, nt, args->eps_tm_in, args->eps_tm_out,
            fsave ? 0u : 1u);
        if (st != TC2_OK) return st;

        // 1. TriMul outgoing bwd
        st = tc2_t64_launch_tm_bwd_batch(
            ctx.stream, dev, ctx.cublas_ws_ptr, ctx.cublas_ws_bytes,
            w_blk, 1, 1, 0, z0, z0_s, dz1, pair64_bf, dz0, pair64_bf,
            seq_m_eff, pm_eff, k0, keep_t_u8, use_drop ? args->pair_kr_f32 : nullptr,
            fsave ? (b_tape + bs.tm_planes[0]) : r_tm_pl[0], pl_b_s, pl_t_s,
            fsave ? (b_tape + bs.tm_tri[0]) : r_tm_tr[0], tr_t_s,
            fsave ? (b_tape + bs.tm_st_in[0]) : r_tm_si[0], st_t_s,
            fsave ? (b_tape + bs.tm_st_out[0]) : r_tm_so[0], st_t_s,
            fsave ? (b_tape + bs.tm_ps[0]) : r_tm_ps[0], zb_s,
            fsave ? (b_tape + bs.tm_gs[0]) : r_tm_gs[0], zb_s,
            d_tri, d_lnx_g, d_planes, planes_san, L, nt, args->eps_tm_in, args->eps_tm_out,
            fsave ? 0u : 1u);
        if (st != TC2_OK) return st;
      }

      cur_dz = dz0;
      cur_dz_stride = pair64_bf;
    }
#if defined(TC2_HAS_CUDA)
    if (need_pad) {
      Tc2Status us = t64_unpad_c64_batch(
          ctx.stream, din_pad, static_cast<uint8_t*>(args->din_bf16) + t0 * pair64_orig,
          d.L, Lp, nt_u);
      if (us != TC2_OK) return us;
    }
#endif
  }
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_extra_msa_scratch_bytes(
    uint32_t L, uint32_t N_extra, const Tc2TapePlan* plan, uint64_t* out_bytes) {
  if (!out_bytes || !plan || L == 0 || L > kMaxL || N_extra == 0 || N_extra > TC2_MAX_EXTRA_MSA_BLOCKS) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t Lp = extra_l_eff(L);
  uint64_t pair_b = 0, keep_pad_b = 0;
  if (!cmul3(static_cast<uint64_t>(Lp) * Lp, kCz, 2ULL, &pair_b) ||
      !cmul3(N_extra, 4ULL * Lp, kCz, &keep_pad_b)) {
    return TC2_ERR_OVERFLOW;
  }
  uint64_t extra = 0;
  // 2 ping-pong pair buffers + optional pad pair/mask/keep buffers + sublayer peak scratch
  if (!add_aligned(&extra, pair_b) || !add_aligned(&extra, pair_b)) return TC2_ERR_OVERFLOW;
  if (Lp != L) {
    if (!add_aligned(&extra, pair_b) || !add_aligned(&extra, pair_b) ||
        !add_aligned(&extra, Lp) || !add_aligned(&extra, keep_pad_b)) {
      return TC2_ERR_OVERFLOW;
    }
  }
  uint64_t sub_peak = plan->peak_scratch_bytes;
  for (uint32_t b = 0; b < N_extra && b < plan->num_blocks; ++b) {
    const Tc2BlockTapeDesc& bt = plan->blocks[b];
    if (bt.tm_l_pad == 0 || bt.ta_s_pad == 0 || bt.ta_y_cols == 0) continue;
    uint64_t fwd_ws = 0, bwd_ws = 0;
    if (compute_extra_sublayer_transient_bytes(
            plan->arch_id, bt, Lp, false, &fwd_ws, plan->num_blocks) && fwd_ws > sub_peak) {
      sub_peak = fwd_ws;
    }
    if (plan->preset_effective != TC2_TAPE_TIER_0_NONE) {
      const ExtraBlkMode mode = classify_extra_blk_mode(bt.save_mask);
      if (mode == ExtraBlkMode::kInvalid) return TC2_ERR_UNSUPPORTED_ARCH;
      ExtraPersistent ep{};
      uint64_t rep_b = 0;
      if (mode != ExtraBlkMode::kFull) {
        if (!compute_extra_persistent(plan->arch_id, plan->num_blocks, bt, Lp, mode, &ep)) {
          return TC2_ERR_OVERFLOW;
        }
        rep_b = ep.total_bytes;
      }
      uint64_t need = 0;
      if (!compute_extra_sublayer_transient_bytes(
              plan->arch_id, bt, Lp, true, &bwd_ws, plan->num_blocks) ||
          !cadd(rep_b, bwd_ws, &need)) return TC2_ERR_OVERFLOW;
      if (need > sub_peak) sub_peak = need;
    }
  }
  if (!add_aligned(&extra, sub_peak)) return TC2_ERR_OVERFLOW;
  *out_bytes = extra;
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_extra_msa_fwd(const Tc2ArchOps* ops, const Tc2ExtraMsaRunArgs* args) {
  if (!ops || !ops->trimul_fwd || !ops->triattn_fwd || !ops->pair_trans_fwd ||
      !args || !args->ctx || !args->dims || !args->masks || !args->plan ||
      !args->z_in_bf16 || !args->z_out_bf16) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2Dims& d = *args->dims;
  const Tc2ExecContext& ctx = *args->ctx;
  const Tc2TapePlan& plan = *args->plan;
  // ABI & architecture compatibility across ops / ctx / plan.
  if (ops->abi_version != TC2_TRUNK_ABI_VERSION || plan.abi_version != TC2_TRUNK_ABI_VERSION) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_supported_arch(ctx.arch_id) || ops->arch_id != ctx.arch_id || plan.arch_id != ctx.arch_id) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  // Explicit safe rejection whenever extra MSA is NOT verified empty!
  if (d.empty_extra_msa != 1u || d.opm_first > 1u) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  if (!is_supported_extra_preset(plan.preset_effective, /*is_bwd=*/false)) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  if (args->save_for_bwd > 1u ||
      (args->save_for_bwd == 1u && plan.preset_effective == TC2_TAPE_TIER_0_NONE)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->masks->msa_mask_u8 != nullptr && args->dev_err_flag_u32 == nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dev_err_flag_u32 && !ptr_aligned(args->dev_err_flag_u32, 4)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!args->masks->seq_mask_u8 || args->masks->L != d.L) return TC2_ERR_INVALID_ARG;
  if (d.L == 0 || d.L > kMaxL || d.C_z != kCz || d.N_extra == 0 || d.N_extra > TC2_MAX_EXTRA_MSA_BLOCKS ||
      d.N_extra > plan.num_blocks) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t Lp = extra_l_eff(d.L);
  if (plan.L != Lp) return TC2_ERR_INVALID_ARG;
  if (args->use_dropout > 1u || args->use_bf16_opm_denom > 1u ||
      !valid_eps(args->eps_tm_in) || !valid_eps(args->eps_tm_out) ||
      !valid_eps(args->eps_ta) || !valid_eps(args->eps_pt)) {
    return TC2_ERR_INVALID_ARG;
  }
  {
    Tc2Status ws_st = validate_cublas_ws(ctx);
    if (ws_st != TC2_OK) return ws_st;
  }
  uint64_t checked_slab_bytes = 0;
  {
    Tc2Status w_st = validate_extra_weights(
        ctx.arch_id, d.N_extra, args->weight_slab_bytes, ctx.weight_slab_base,
        args->host_weight_header, args->host_block_weights, &checked_slab_bytes);
    if (w_st != TC2_OK) return w_st;
  }
  if (!ptr_aligned(args->z_in_bf16, 16) || !ptr_aligned(args->z_out_bf16, 16)) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool use_drop = (args->use_dropout != 0u);
  if (use_drop && (!args->keep_extra_pair_u8 || !args->pair_kr_f32 ||
                   !ptr_aligned(args->keep_extra_pair_u8, 8) || !ptr_aligned(args->pair_kr_f32, 4))) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool save = (args->save_for_bwd != 0u);
  if (save && (!ctx.tape_base || ctx.tape_bytes < plan.total_tape_bytes || !ptr_aligned(ctx.tape_base, kAlign))) {
    return TC2_ERR_OOM;
  }
  if (save && !ptr_add_ok(ctx.tape_base, 0, ctx.tape_bytes)) return TC2_ERR_OVERFLOW;
  ExtraBlkMode blk_modes[TC2_MAX_EXTRA_MSA_BLOCKS]{};
  {
    Tc2Status t_st = validate_extra_blocks_tape(
        ctx.arch_id, plan, d.N_extra, Lp, ctx.tape_base, plan.total_tape_bytes,
        save, /*is_bwd=*/false, blk_modes);
    if (t_st != TC2_OK) return t_st;
  }
  uint64_t req_scratch = 0;
  Tc2Status ss = tc2_trunk_extra_msa_scratch_bytes(d.L, d.N_extra, &plan, &req_scratch);
  if (ss != TC2_OK) return ss;
  if (!ctx.scratch_ptr || ctx.scratch_bytes < req_scratch || !ptr_aligned(ctx.scratch_ptr, kAlign)) {
    return TC2_ERR_OOM;
  }
  if (!ptr_add_ok(ctx.scratch_ptr, 0, ctx.scratch_bytes)) return TC2_ERR_OVERFLOW;

  uint64_t z_bytes = 0, keep_bytes = 0, mn_bytes = 0;
  if (!cmul3(static_cast<uint64_t>(d.L) * d.L, kCz, 2ULL, &z_bytes) ||
      (use_drop && !cmul3(d.N_extra, 4ULL * d.L, kCz, &keep_bytes))) {
    return TC2_ERR_OVERFLOW;
  }
  if (args->masks->msa_mask_u8 != nullptr) {
    if (args->masks->N_msa == 0u || d.N_msa == 0u || args->masks->N_msa != d.N_msa) {
      return TC2_ERR_INVALID_ARG;
    }
    if (!cmul(args->masks->N_msa, args->masks->L, &mn_bytes) ||
        mn_bytes == 0ULL || mn_bytes > static_cast<uint64_t>(INT64_MAX)) {
      return TC2_ERR_INVALID_ARG;
    }
  }
  if (!ptr_add_ok(args->z_in_bf16, 0, z_bytes) ||
      !ptr_add_ok(args->z_out_bf16, 0, z_bytes) ||
      !ptr_add_ok(args->masks->seq_mask_u8, 0, d.L) ||
      (use_drop && (!ptr_add_ok(args->keep_extra_pair_u8, 0, keep_bytes) ||
                    !ptr_add_ok(args->pair_kr_f32, 0, sizeof(float)))) ||
      (args->masks->msa_mask_u8 != nullptr && !ptr_add_ok(args->masks->msa_mask_u8, 0, mn_bytes)) ||
      (args->dev_err_flag_u32 && !ptr_add_ok(args->dev_err_flag_u32, 0, sizeof(uint32_t)))) {
    return TC2_ERR_OVERFLOW;
  }
  LiveRange rs[11];
  int nr = 0;
  rs[nr++] = {args->z_in_bf16, z_bytes, false};
  rs[nr++] = {args->z_out_bf16, z_bytes, true};
  rs[nr++] = {args->masks->seq_mask_u8, d.L, false};
  rs[nr++] = {ctx.weight_slab_base, args->weight_slab_bytes, false};
  rs[nr++] = {ctx.scratch_ptr, req_scratch, true};
  rs[nr++] = {ctx.cublas_ws_ptr, ctx.cublas_ws_bytes, true};
  if (save) rs[nr++] = {ctx.tape_base, plan.total_tape_bytes, true};
  if (use_drop) {
    rs[nr++] = {args->keep_extra_pair_u8, keep_bytes, false};
    rs[nr++] = {args->pair_kr_f32, sizeof(float), false};
  }
  if (args->masks->msa_mask_u8 != nullptr) rs[nr++] = {args->masks->msa_mask_u8, mn_bytes, false};
  if (args->dev_err_flag_u32) rs[nr++] = {args->dev_err_flag_u32, sizeof(uint32_t), true};
  if (any_rw_overlap(rs, nr)) return TC2_ERR_INVALID_ARG;
  (void)checked_slab_bytes;

  const bool need_pad = (Lp != d.L);
  uint64_t pair_p_bytes = 0, keep_pad_bytes = 0;
  if (!cmul3(static_cast<uint64_t>(Lp) * Lp, kCz, 2ULL, &pair_p_bytes) ||
      !cmul3(d.N_extra, 4ULL * Lp, kCz, &keep_pad_bytes)) return TC2_ERR_OVERFLOW;

  Bump sc{static_cast<uint8_t*>(ctx.scratch_ptr), req_scratch, 0, true};
  void* ping = sc.take_bytes(pair_p_bytes);
  void* pong = sc.take_bytes(pair_p_bytes);
  void* z_pad_in = need_pad ? sc.take_bytes(pair_p_bytes) : nullptr;
  void* z_pad_out = need_pad ? sc.take_bytes(pair_p_bytes) : nullptr;
  uint8_t* m_pad = need_pad ? static_cast<uint8_t*>(sc.take_bytes(Lp)) : nullptr;
  uint8_t* k_pad = (need_pad && use_drop) ? static_cast<uint8_t*>(sc.take_bytes(keep_pad_bytes)) : nullptr;
  if (!sc.ok) return TC2_ERR_OOM;

  // Preflight architecture-specific transient workspace for ALL blocks BEFORE first mutating kernel!
  const uint64_t sub_cap = ctx.scratch_bytes - sc.off;
  for (uint32_t b = 0; b < d.N_extra; ++b) {
    uint64_t fwd_ws = 0;
    if (!compute_extra_sublayer_transient_bytes(
            ctx.arch_id, plan.blocks[b], Lp, false, &fwd_ws, plan.num_blocks)) {
      return TC2_ERR_OVERFLOW;
    }
    if (fwd_ws > sub_cap) return TC2_ERR_OOM;
  }

  // Reset flag ONCE at forward entry & check empty extra_msa_mask BEFORE any mutating kernel!
  if (args->masks->msa_mask_u8 != nullptr && args->dev_err_flag_u32 != nullptr) {
    Tc2Status st = tc2_t64_launch_check_empty_mask(
        ctx.stream, args->masks->msa_mask_u8, args->dev_err_flag_u32, mn_bytes, /*reset_flag=*/1u);
    if (st != TC2_OK) return st;
  } else if (args->dev_err_flag_u32 != nullptr) {
    Tc2Status st = tc2_t64_launch_zero_async(ctx.stream, args->dev_err_flag_u32, sizeof(uint32_t));
    if (st != TC2_OK) return st;
  }

  Tc2ExecContext sub_ctx = ctx;
  sub_ctx.scratch_ptr = static_cast<uint8_t*>(ctx.scratch_ptr) + sc.off;
  sub_ctx.scratch_bytes = sub_cap;

  const void* cur_z = args->z_in_bf16;
  const uint8_t* seq_m = args->masks->seq_mask_u8;
  const uint8_t* keep_base = use_drop ? args->keep_extra_pair_u8 : nullptr;
  if (need_pad) {
    Tc2Status st = tc2_t64_launch_c128_pad_pair(ctx.stream, args->z_in_bf16, z_pad_in, seq_m, static_cast<int>(d.L), static_cast<int>(Lp));
    if (st != TC2_OK) return st;
    st = tc2_t64_launch_c128_pad_mask_keep(ctx.stream, seq_m, m_pad, nullptr, nullptr, static_cast<int>(d.L), static_cast<int>(Lp));
    if (st != TC2_OK) return st;
    if (use_drop) {
      st = tc2_t64_launch_c128_pad_keep_batch(
          ctx.stream, args->keep_extra_pair_u8, k_pad,
          static_cast<int>(d.L), static_cast<int>(Lp), static_cast<int>(d.N_extra * 4u));
      if (st != TC2_OK) return st;
      keep_base = k_pad;
    }
    cur_z = z_pad_in;
    seq_m = m_pad;
  }

  Tc2Dims d_eff = d;
  d_eff.L = Lp;
  d_eff.N_blocks = d.N_extra;
  Tc2MaskViews m_eff = *args->masks;
  m_eff.seq_mask_u8 = seq_m;
  m_eff.msa_mask_u8 = nullptr;
  m_eff.L = Lp;

  auto* tape_u8 = static_cast<uint8_t*>(ctx.tape_base);
  const auto* slab_u8 = static_cast<const uint8_t*>(ctx.weight_slab_base);

  for (uint32_t b = 0; b < d.N_extra; ++b) {
    const Tc2BlockTapeDesc& bt = plan.blocks[b];
    const Tc2BlockWeightOffsets& bw = args->host_block_weights[b];
    const bool last_b = (b + 1u == d.N_extra);
    const ExtraBlkMode b_mode = save ? blk_modes[b] : ExtraBlkMode::kEntry;
    const bool has_zb = save && (b_mode != ExtraBlkMode::kEntry);
    const bool has_tm = save && (b_mode == ExtraBlkMode::kFull || b_mode == ExtraBlkMode::kT3TmOlse);
    const bool has_ta_full = save && (b_mode == ExtraBlkMode::kFull);
    const bool has_ta_olse = save && is_extra_graded_mode(b_mode);
    const bool has_ta = has_ta_full || has_ta_olse;
    const bool has_pt = save && (b_mode != ExtraBlkMode::kEntry);

    // 0. Exact empty-Extra-MSA OPM output_b / denom residual (NaN-safe!)
    void* z0 = (save && bt.pair_in.bytes > 0) ? (tape_u8 + bt.pair_in.offset)
                                              : ((cur_z == ping) ? pong : ping);
    const auto* opm_out_b = reinterpret_cast<const float*>(
        slab_u8 + bw.opm.offset + tc2::trunk::OpmSublayerLayout::kOutB);
    Tc2Status st = tc2_t64_launch_opm_bias_add(
        ctx.stream, cur_z, opm_out_b, seq_m, nullptr, nullptr,
        z0, static_cast<int>(Lp), static_cast<int>(d.N_extra), args->use_bf16_opm_denom);
    if (st != TC2_OK) return st;

    void* z1 = (has_zb && bt.z_bounds[1].bytes > 0) ? (tape_u8 + bt.z_bounds[1].offset)
                                                    : ((z0 == ping) ? pong : ping);
    void* z2 = (has_zb && bt.z_bounds[2].bytes > 0) ? (tape_u8 + bt.z_bounds[2].offset)
                                                    : ((z1 == ping) ? pong : ping);
    void* z3 = (has_zb && bt.z_bounds[3].bytes > 0) ? (tape_u8 + bt.z_bounds[3].offset)
                                                    : ((z2 == ping) ? pong : ping);
    void* z4 = (has_zb && bt.z_bounds[4].bytes > 0) ? (tape_u8 + bt.z_bounds[4].offset)
                                                    : ((z3 == ping) ? pong : ping);
    void* z5 = last_b ? (need_pad ? z_pad_out : args->z_out_bf16) : ((z4 == ping) ? pong : ping);

    // 1+2. TriMul outgoing + incoming (Hopper S1/persist/K2B2 or sm_120a S1 fusion)
    bool fused_tm = false;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
    if (sm90_extra_can_use_s1_fwd(ops, sub_ctx, bt, has_tm, Lp, plan.num_blocks)) {
      if ((st = sm90_extra_run_tm_pair_s1_fwd(
               sub_ctx, m_eff, bw, bt, args->eps_tm_in, args->eps_tm_out,
               z0, z1, z1, z2,
               use_drop ? extra_keep_ptr(keep_base, b, 0, Lp) : nullptr,
               use_drop ? extra_keep_ptr(keep_base, b, 1, Lp) : nullptr,
               use_drop ? args->pair_kr_f32 : nullptr,
               has_tm, Lp, plan.num_blocks)) != TC2_OK) {
        return st;
      }
      fused_tm = true;
    }
#elif defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
    {
      const Tc2Status fs = sm89_extra_tm_pair_try(
          ops, sub_ctx, d_eff, m_eff, bw, bt, args->eps_tm_in, args->eps_tm_out, has_tm,
          z0, z1, z2,
          use_drop ? extra_keep_ptr(keep_base, b, 0, Lp) : nullptr,
          use_drop ? extra_keep_ptr(keep_base, b, 1, Lp) : nullptr,
          use_drop ? args->pair_kr_f32 : nullptr);
      if (fs == TC2_OK) {
        fused_tm = true;
      } else if (fs != TC2_ERR_UNSUPPORTED_ARCH) {
        return fs;
      }
    }
#endif
    if (!fused_tm) {
      // 1. TriMul outgoing
      {
        Tc2TriMulFwdArgs a{};
        a.ctx = &sub_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.trimul_out; a.tape = &bt;
        a.z_in = pair128_cview(z0, Lp); a.z_out = pair128_view(z1, Lp);
        a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 0, Lp) : nullptr;
        a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
        a.eps_in = args->eps_tm_in; a.eps_out = args->eps_tm_out;
        a.outgoing = 1; a.add_residual = 1; a.save_for_bwd = has_tm ? 1 : 0;
        if ((st = ops->trimul_fwd(&a)) != TC2_OK) return st;
      }
      // 2. TriMul incoming
      {
        Tc2TriMulFwdArgs a{};
        a.ctx = &sub_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.trimul_in; a.tape = &bt;
        a.z_in = pair128_cview(z1, Lp); a.z_out = pair128_view(z2, Lp);
        a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 1, Lp) : nullptr;
        a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
        a.eps_in = args->eps_tm_in; a.eps_out = args->eps_tm_out;
        a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = has_tm ? 1 : 0;
        if ((st = ops->trimul_fwd(&a)) != TC2_OK) return st;
      }
    }
    // 3. TriAttn starting
    {
      Tc2TriAttnFwdArgs a{};
      a.ctx = &sub_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.triattn_start; a.tape = &bt;
      a.z_in = pair128_cview(z2, Lp); a.z_out = pair128_view(z3, Lp);
      a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 2, Lp) : nullptr;
      a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
      a.eps = args->eps_ta; a.ending = 0; a.add_residual = 1; a.save_for_bwd = has_ta ? 1 : 0;
#if defined(TC2_HAS_CUDA)
      st = has_ta_olse ? tc2_w16_extra_ta_fwd_olse(&a) : ops->triattn_fwd(&a);
#else
      st = ops->triattn_fwd(&a);
#endif
      if (st != TC2_OK) return st;
    }
    // 4+5. TriAttn ending + PairTransition (optional W8-BW-3 sm_120a S2 fusion)
    bool fused_ta_pt = false;
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
    if (!has_ta_olse) {
      // Avoid z3==z5 ping/pong aliasing when rec0 (!save_ta && !has_pt && !last_b).
      void* z5_safe = (!has_ta && !has_pt && z5 == z3) ? z4 : z5;
      const Tc2Status fs = sm89_extra_ta_pt_try(
          ops, sub_ctx, d_eff, m_eff, bw, bt, args->eps_ta, args->eps_pt,
          has_ta, has_pt, z3, z4, z5_safe,
          use_drop ? extra_keep_ptr(keep_base, b, 3, Lp) : nullptr,
          use_drop ? args->pair_kr_f32 : nullptr);
      if (fs == TC2_OK) {
        fused_ta_pt = true;
        z5 = z5_safe;
      } else if (fs != TC2_ERR_UNSUPPORTED_ARCH) {
        return fs;
      }
    }
#endif
    if (!fused_ta_pt) {
      // 4. TriAttn ending
      {
        Tc2TriAttnFwdArgs a{};
        a.ctx = &sub_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.triattn_end; a.tape = &bt;
        a.z_in = pair128_cview(z3, Lp); a.z_out = pair128_view(z4, Lp);
        a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 3, Lp) : nullptr;
        a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
        a.eps = args->eps_ta; a.ending = 1; a.add_residual = 1; a.save_for_bwd = has_ta ? 1 : 0;
#if defined(TC2_HAS_CUDA)
        st = has_ta_olse ? tc2_w16_extra_ta_fwd_olse(&a) : ops->triattn_fwd(&a);
#else
        st = ops->triattn_fwd(&a);
#endif
        if (st != TC2_OK) return st;
      }
      // 5. PairTransition (128->512->128, 1-bit ReLU mask)
      {
        Tc2PairTransFwdArgs a{};
        a.ctx = &sub_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.pair_trans; a.tape = &bt;
        a.z_in = pair128_cview(z4, Lp); a.z_out = pair128_view(z5, Lp);
        a.eps = args->eps_pt; a.add_residual = 1; a.save_for_bwd = has_pt ? 1 : 0;
        if ((st = ops->pair_trans_fwd(&a)) != TC2_OK) return st;
      }
    }
    cur_z = z5;
  }

  if (need_pad) {
    Tc2Status st = tc2_t64_launch_c128_unpad_pair(
        ctx.stream, z_pad_out, args->z_out_bf16, args->masks->seq_mask_u8,
        static_cast<int>(d.L), static_cast<int>(Lp));
    if (st != TC2_OK) return st;
  }
  if (args->dev_err_flag_u32 != nullptr) {
    Tc2Status st = tc2_t64_launch_gate_on_flag(ctx.stream, args->z_out_bf16, z_bytes, args->dev_err_flag_u32);
    if (st != TC2_OK) return st;
    if (save) {
      st = tc2_t64_launch_gate_on_flag(ctx.stream, ctx.tape_base, plan.total_tape_bytes, args->dev_err_flag_u32);
      if (st != TC2_OK) return st;
    }
  }
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_extra_msa_bwd(const Tc2ArchOps* ops, const Tc2ExtraMsaRunArgs* args) {
  if (!ops || !ops->trimul_fwd || !ops->triattn_fwd || !ops->pair_trans_fwd ||
      !ops->trimul_bwd || !ops->triattn_bwd || !ops->pair_trans_bwd ||
      !args || !args->ctx || !args->dims || !args->masks || !args->plan ||
      !args->dz_out_bf16 || !args->dz_in_bf16) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2Dims& d = *args->dims;
  const Tc2ExecContext& ctx = *args->ctx;
  const Tc2TapePlan& plan = *args->plan;
  if (ops->abi_version != TC2_TRUNK_ABI_VERSION || plan.abi_version != TC2_TRUNK_ABI_VERSION) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_supported_arch(ctx.arch_id) || ops->arch_id != ctx.arch_id || plan.arch_id != ctx.arch_id) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  if (d.empty_extra_msa != 1u || d.opm_first > 1u) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!is_supported_extra_preset(plan.preset_effective, /*is_bwd=*/true)) {
    return TC2_ERR_UNSUPPORTED_ARCH;
  }
  if (args->masks->msa_mask_u8 != nullptr && args->dev_err_flag_u32 == nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dev_err_flag_u32 && !ptr_aligned(args->dev_err_flag_u32, 4)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!args->masks->seq_mask_u8 || args->masks->L != d.L) return TC2_ERR_INVALID_ARG;
  if (d.L == 0 || d.L > kMaxL || d.C_z != kCz || d.N_extra == 0 || d.N_extra > TC2_MAX_EXTRA_MSA_BLOCKS ||
      d.N_extra > plan.num_blocks) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint32_t Lp = extra_l_eff(d.L);
  if (plan.L != Lp) return TC2_ERR_INVALID_ARG;
  if (args->use_dropout > 1u || args->add_dz > 1u ||
      !valid_eps(args->eps_tm_in) || !valid_eps(args->eps_tm_out) ||
      !valid_eps(args->eps_ta) || !valid_eps(args->eps_pt)) {
    return TC2_ERR_INVALID_ARG;
  }
  {
    Tc2Status ws_st = validate_cublas_ws(ctx);
    if (ws_st != TC2_OK) return ws_st;
  }
  uint64_t checked_slab_bytes = 0;
  {
    Tc2Status w_st = validate_extra_weights(
        ctx.arch_id, d.N_extra, args->weight_slab_bytes, ctx.weight_slab_base,
        args->host_weight_header, args->host_block_weights, &checked_slab_bytes);
    if (w_st != TC2_OK) return w_st;
  }
  if (!ctx.tape_base || ctx.tape_bytes < plan.total_tape_bytes || !ptr_aligned(ctx.tape_base, kAlign)) {
    return TC2_ERR_OOM;
  }
  if (!ptr_add_ok(ctx.tape_base, 0, ctx.tape_bytes)) return TC2_ERR_OVERFLOW;
  if (!ptr_aligned(args->dz_out_bf16, 16) || !ptr_aligned(args->dz_in_bf16, 16)) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool use_drop = (args->use_dropout != 0u);
  if (use_drop && (!args->keep_extra_pair_u8 || !args->pair_kr_f32 ||
                   !ptr_aligned(args->keep_extra_pair_u8, 8) || !ptr_aligned(args->pair_kr_f32, 4))) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->add_dz != 0u && Lp != d.L) {
    return TC2_ERR_UNSUPPORTED_ARCH;  // Padded add_dz handled by caller.
  }

  ExtraBlkMode blk_modes[TC2_MAX_EXTRA_MSA_BLOCKS]{};
  {
    Tc2Status t_st = validate_extra_blocks_tape(
        ctx.arch_id, plan, d.N_extra, Lp, ctx.tape_base, plan.total_tape_bytes,
        /*need_slices=*/true, /*is_bwd=*/true, blk_modes);
    if (t_st != TC2_OK) return t_st;
  }
  uint64_t req_scratch = 0;
  Tc2Status ss = tc2_trunk_extra_msa_scratch_bytes(d.L, d.N_extra, &plan, &req_scratch);
  if (ss != TC2_OK) return ss;
  if (!ctx.scratch_ptr || ctx.scratch_bytes < req_scratch || !ptr_aligned(ctx.scratch_ptr, kAlign)) {
    return TC2_ERR_OOM;
  }
  if (!ptr_add_ok(ctx.scratch_ptr, 0, ctx.scratch_bytes)) return TC2_ERR_OVERFLOW;

  uint64_t z_bytes = 0, keep_bytes = 0, mn_bytes = 0;
  if (!cmul3(static_cast<uint64_t>(d.L) * d.L, kCz, 2ULL, &z_bytes) ||
      (use_drop && !cmul3(d.N_extra, 4ULL * d.L, kCz, &keep_bytes))) {
    return TC2_ERR_OVERFLOW;
  }
  if (args->masks->msa_mask_u8 != nullptr) {
    if (args->masks->N_msa == 0u || d.N_msa == 0u || args->masks->N_msa != d.N_msa) {
      return TC2_ERR_INVALID_ARG;
    }
    if (!cmul(args->masks->N_msa, args->masks->L, &mn_bytes) ||
        mn_bytes == 0ULL || mn_bytes > static_cast<uint64_t>(INT64_MAX)) {
      return TC2_ERR_INVALID_ARG;
    }
  }
  if (!ptr_add_ok(args->dz_out_bf16, 0, z_bytes) ||
      !ptr_add_ok(args->dz_in_bf16, 0, z_bytes) ||
      !ptr_add_ok(args->masks->seq_mask_u8, 0, d.L) ||
      (use_drop && (!ptr_add_ok(args->keep_extra_pair_u8, 0, keep_bytes) ||
                    !ptr_add_ok(args->pair_kr_f32, 0, sizeof(float)))) ||
      (args->masks->msa_mask_u8 != nullptr && !ptr_add_ok(args->masks->msa_mask_u8, 0, mn_bytes)) ||
      (args->dev_err_flag_u32 && !ptr_add_ok(args->dev_err_flag_u32, 0, sizeof(uint32_t)))) {
    return TC2_ERR_OVERFLOW;
  }
  LiveRange rs[11];
  int nr = 0;
  rs[nr++] = {args->dz_out_bf16, z_bytes, false};
  rs[nr++] = {args->dz_in_bf16, z_bytes, true};
  rs[nr++] = {args->masks->seq_mask_u8, d.L, false};
  rs[nr++] = {ctx.weight_slab_base, args->weight_slab_bytes, false};
  rs[nr++] = {ctx.tape_base, plan.total_tape_bytes, false};
  rs[nr++] = {ctx.scratch_ptr, req_scratch, true};
  rs[nr++] = {ctx.cublas_ws_ptr, ctx.cublas_ws_bytes, true};
  if (use_drop) {
    rs[nr++] = {args->keep_extra_pair_u8, keep_bytes, false};
    rs[nr++] = {args->pair_kr_f32, sizeof(float), false};
  }
  if (args->masks->msa_mask_u8 != nullptr) rs[nr++] = {args->masks->msa_mask_u8, mn_bytes, false};
  if (args->dev_err_flag_u32) rs[nr++] = {args->dev_err_flag_u32, sizeof(uint32_t), true};
  if (any_rw_overlap(rs, nr)) return TC2_ERR_INVALID_ARG;
  (void)checked_slab_bytes;

  const bool need_pad = (Lp != d.L);
  uint64_t pair_p_bytes = 0, keep_pad_bytes = 0;
  if (!cmul3(static_cast<uint64_t>(Lp) * Lp, kCz, 2ULL, &pair_p_bytes) ||
      !cmul3(d.N_extra, 4ULL * Lp, kCz, &keep_pad_bytes)) return TC2_ERR_OVERFLOW;

  Bump sc{static_cast<uint8_t*>(ctx.scratch_ptr), req_scratch, 0, true};
  void* dz_ping = sc.take_bytes(pair_p_bytes);
  void* dz_pong = sc.take_bytes(pair_p_bytes);
  void* dz_pad_in = need_pad ? sc.take_bytes(pair_p_bytes) : nullptr;
  void* dz_pad_out = need_pad ? sc.take_bytes(pair_p_bytes) : nullptr;
  uint8_t* m_pad = need_pad ? static_cast<uint8_t*>(sc.take_bytes(Lp)) : nullptr;
  uint8_t* k_pad = (need_pad && use_drop) ? static_cast<uint8_t*>(sc.take_bytes(keep_pad_bytes)) : nullptr;
  if (!sc.ok) return TC2_ERR_OOM;

  // Preflight ALL blocks' replay storage + arch-specific transient workspace BEFORE first mutating kernel!
  uint8_t* persist_base = static_cast<uint8_t*>(ctx.scratch_ptr) + sc.off;
  uint64_t persist_cap = ctx.scratch_bytes - sc.off;
  ExtraPersistent eps[TC2_MAX_EXTRA_MSA_BLOCKS]{};
  for (uint32_t b = 0; b < d.N_extra; ++b) {
    uint64_t bwd_ws = 0, total_need = 0;
    if (!compute_extra_sublayer_transient_bytes(
            ctx.arch_id, plan.blocks[b], Lp, true, &bwd_ws, plan.num_blocks)) {
      return TC2_ERR_OVERFLOW;
    }
    if (blk_modes[b] != ExtraBlkMode::kFull) {
      if (!compute_extra_persistent(plan.arch_id, plan.num_blocks, plan.blocks[b], Lp, blk_modes[b], &eps[b])) {
        return TC2_ERR_OVERFLOW;
      }
      if (!cadd(eps[b].total_bytes, bwd_ws, &total_need) || total_need > persist_cap) {
        return TC2_ERR_OOM;
      }
    } else if (bwd_ws > persist_cap) {
      return TC2_ERR_OOM;
    }
  }

  // Do NOT clear dev_err_flag in backward: only OR in non-empty detections so forward failures survive!
  if (args->masks->msa_mask_u8 != nullptr && args->dev_err_flag_u32 != nullptr) {
    Tc2Status st = tc2_t64_launch_check_empty_mask(
        ctx.stream, args->masks->msa_mask_u8, args->dev_err_flag_u32, mn_bytes, /*reset_flag=*/0u);
    if (st != TC2_OK) return st;
  }

  const void* cur_dz = args->dz_out_bf16;
  const uint8_t* seq_m = args->masks->seq_mask_u8;
  const uint8_t* keep_base = use_drop ? args->keep_extra_pair_u8 : nullptr;
  if (need_pad) {
    Tc2Status st = tc2_t64_launch_c128_pad_pair(ctx.stream, args->dz_out_bf16, dz_pad_in, seq_m, static_cast<int>(d.L), static_cast<int>(Lp));
    if (st != TC2_OK) return st;
    if (use_drop) {
      st = tc2_t64_launch_c128_pad_keep_batch(
          ctx.stream, args->keep_extra_pair_u8, k_pad,
          static_cast<int>(d.L), static_cast<int>(Lp), static_cast<int>(d.N_extra * 4u));
      if (st != TC2_OK) return st;
      keep_base = k_pad;
    }
    st = tc2_t64_launch_c128_pad_mask_keep(ctx.stream, seq_m, m_pad, nullptr, nullptr, static_cast<int>(d.L), static_cast<int>(Lp));
    if (st != TC2_OK) return st;
    cur_dz = dz_pad_in;
    seq_m = m_pad;
  }

  Tc2Dims d_eff = d;
  d_eff.L = Lp;
  d_eff.N_blocks = d.N_extra;
  Tc2MaskViews m_eff = *args->masks;
  m_eff.seq_mask_u8 = seq_m;
  m_eff.msa_mask_u8 = nullptr;
  m_eff.L = Lp;

  auto* tape_u8 = static_cast<uint8_t*>(ctx.tape_base);
  for (int64_t bi = static_cast<int64_t>(d.N_extra) - 1; bi >= 0; --bi) {
    const uint32_t b = static_cast<uint32_t>(bi);
    const Tc2BlockTapeDesc& bt = plan.blocks[b];
    const Tc2BlockWeightOffsets& bw = args->host_block_weights[b];
    const bool first_b = (b == 0u);
    const ExtraBlkMode b_mode = blk_modes[b];
    const bool has_full = (b_mode == ExtraBlkMode::kFull);
    const bool has_zb = (b_mode != ExtraBlkMode::kEntry);
    const bool has_tm = (b_mode == ExtraBlkMode::kFull || b_mode == ExtraBlkMode::kT3TmOlse);
    const bool has_ta_full = (b_mode == ExtraBlkMode::kFull);
    const bool has_ta_olse = is_extra_graded_mode(b_mode);
    const bool has_pt = (b_mode != ExtraBlkMode::kEntry);
    const bool has_z1_saved = has_zb && (bt.z_bounds[1].bytes > 0ULL);
    const bool has_z2_saved = has_zb && (bt.z_bounds[2].bytes > 0ULL);
    const ExtraPersistent& ep = eps[b];
    Tc2ExecContext sub_ctx = ctx;
    sub_ctx.scratch_ptr = persist_base + (has_full ? 0ULL : ep.total_bytes);
    sub_ctx.scratch_bytes = persist_cap - (has_full ? 0ULL : ep.total_bytes);
    Tc2ExecContext replay_ctx = sub_ctx;
    replay_ctx.tape_base = persist_base;
    replay_ctx.tape_bytes = ep.total_bytes;

    Tc2BlockTapeDesc rbt = bt;
    if (!has_full) {
      rbt = Tc2BlockTapeDesc{};
      rbt.block_index = bt.block_index;
      rbt.block_offset = 0ULL;
      rbt.block_bytes = ep.total_bytes;
      rbt.tm_l_pad = bt.tm_l_pad;
      rbt.ta_s_pad = bt.ta_s_pad;
      rbt.tier_effective = TC2_TAPE_TIER_4_FULL_SAVE;
      rbt.ta_y_cols = bt.ta_y_cols;
      rbt.opm_first = bt.opm_first;
      rbt.db_atomic = bt.db_atomic;
      rbt.pair_in = bt.opm_first ? ep.z_bounds[0] : Tc2TapeSlice{};
      for (int i = 0; i < 5; ++i) rbt.z_bounds[i] = ep.z_bounds[i];
      for (int di = 0; di < 2; ++di) {
        rbt.tm_tri[di] = ep.tm_tri[di]; rbt.tm_st_in[di] = ep.tm_st_in[di];
        rbt.tm_st_out[di] = ep.tm_st_out[di]; rbt.tm_planes[di] = ep.tm_planes[di];
        rbt.tm_ps[di] = ep.tm_ps[di]; rbt.tm_gs[di] = ep.tm_gs[di];
        rbt.ta_o[di] = ep.ta_o[di]; rbt.ta_lse[di] = ep.ta_lse[di];
        rbt.ta_st_in[di] = ep.ta_st_in[di]; rbt.ta_qkvg[di] = ep.ta_qkvg[di];
        rbt.ta_bias[di] = ep.ta_bias[di];
      }
      rbt.pt_relu_1bit = ep.pt_relu_1bit;
      rbt.ln_stats[4] = ep.pt_ln_stats;
      rbt.save_mask = TC2_SAVE_MASK_TIER_4_FULL_SAVE;
    }

    const void* z0 = tape_u8 + bt.pair_in.offset;
    void* z1 = has_z1_saved ? (tape_u8 + bt.z_bounds[1].offset)
                            : (persist_base + ep.z_bounds[1].offset);
    void* z2 = has_z2_saved ? (tape_u8 + bt.z_bounds[2].offset)
                            : (persist_base + ep.z_bounds[2].offset);
    void* z3 = has_zb ? (tape_u8 + bt.z_bounds[3].offset)
                      : (persist_base + ep.z_bounds[3].offset);
    void* z4 = has_zb ? (tape_u8 + bt.z_bounds[4].offset)
                      : (persist_base + ep.z_bounds[4].offset);
    void* z_sink = (cur_dz == dz_ping) ? dz_pong : dz_ping;

    if (!has_full) {
      void* z5_tmp = has_pt ? z_sink : (persist_base + ep.z_bounds[0].offset);
      void* z1_rep = has_z1_saved ? z_sink : z1;
      void* z2_rep = has_z2_saved ? z_sink : z2;
      Tc2Status st;
      if (!has_tm) {
        bool fused_r_tm = false;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
        if (sm90_extra_can_use_s1_fwd(ops, replay_ctx, rbt, true, Lp, plan.num_blocks)) {
          if ((st = sm90_extra_run_tm_pair_s1_fwd(
                   replay_ctx, m_eff, bw, rbt, args->eps_tm_in, args->eps_tm_out,
                   z0, z1_rep, z1, z2_rep,
                   use_drop ? extra_keep_ptr(keep_base, b, 0, Lp) : nullptr,
                   use_drop ? extra_keep_ptr(keep_base, b, 1, Lp) : nullptr,
                   use_drop ? args->pair_kr_f32 : nullptr,
                   true, Lp, plan.num_blocks)) != TC2_OK) {
            return st;
          }
          fused_r_tm = true;
        }
#elif defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
        if (!has_z1_saved || !has_z2_saved) {
          const Tc2Status fs = sm89_extra_tm_pair_try(
              ops, replay_ctx, d_eff, m_eff, bw, rbt, args->eps_tm_in, args->eps_tm_out, true,
              z0, z1_rep, z2_rep,
              use_drop ? extra_keep_ptr(keep_base, b, 0, Lp) : nullptr,
              use_drop ? extra_keep_ptr(keep_base, b, 1, Lp) : nullptr,
              use_drop ? args->pair_kr_f32 : nullptr);
          if (fs == TC2_OK) fused_r_tm = true;
          else if (fs != TC2_ERR_UNSUPPORTED_ARCH) return fs;
        }
#endif
        if (!fused_r_tm) {
          {
            Tc2TriMulFwdArgs a{};
            a.ctx = &replay_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.trimul_out; a.tape = &rbt;
            a.z_in = pair128_cview(z0, Lp); a.z_out = pair128_view(z1_rep, Lp);
            a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 0, Lp) : nullptr;
            a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
            a.eps_in = args->eps_tm_in; a.eps_out = args->eps_tm_out;
            a.outgoing = 1; a.add_residual = 1; a.save_for_bwd = 1;
            if ((st = ops->trimul_fwd(&a)) != TC2_OK) return st;
          }
          {
            Tc2TriMulFwdArgs a{};
            a.ctx = &replay_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.trimul_in; a.tape = &rbt;
            a.z_in = pair128_cview(z1, Lp); a.z_out = pair128_view(z2_rep, Lp);
            a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 1, Lp) : nullptr;
            a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
            a.eps_in = args->eps_tm_in; a.eps_out = args->eps_tm_out;
            a.outgoing = 0; a.add_residual = 1; a.save_for_bwd = 1;
            if ((st = ops->trimul_fwd(&a)) != TC2_OK) return st;
          }
        }
      }
      if (has_ta_olse) {
#if defined(TC2_HAS_CUDA)
        {
          Tc2TriAttnFwdArgs a{};
          a.ctx = &replay_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.triattn_start; a.tape = &rbt;
          a.z_in = pair128_cview(z2, Lp); a.z_out = pair128_view(z_sink, Lp);
          a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 2, Lp) : nullptr;
          a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
          a.eps = args->eps_ta; a.ending = 0; a.add_residual = 1; a.save_for_bwd = 1;
          if ((st = tc2_w16_extra_ta_f1_replay(&a, &sub_ctx, &bt)) != TC2_OK) return st;
        }
        {
          Tc2TriAttnFwdArgs a{};
          a.ctx = &replay_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.triattn_end; a.tape = &rbt;
          a.z_in = pair128_cview(z3, Lp); a.z_out = pair128_view(z_sink, Lp);
          a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 3, Lp) : nullptr;
          a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
          a.eps = args->eps_ta; a.ending = 1; a.add_residual = 1; a.save_for_bwd = 1;
          if ((st = tc2_w16_extra_ta_f1_replay(&a, &sub_ctx, &bt)) != TC2_OK) return st;
        }
#else
        return TC2_ERR_UNSUPPORTED_ARCH;
#endif
      } else if (!has_ta_full) {
        {
          Tc2TriAttnFwdArgs a{};
          a.ctx = &replay_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.triattn_start; a.tape = &rbt;
          a.z_in = pair128_cview(z2, Lp); a.z_out = pair128_view(z3, Lp);
          a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 2, Lp) : nullptr;
          a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
          a.eps = args->eps_ta; a.ending = 0; a.add_residual = 1; a.save_for_bwd = 1;
          if ((st = ops->triattn_fwd(&a)) != TC2_OK) return st;
        }
        bool fused_r_ta_pt = false;
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
        if (!has_pt) {
          const Tc2Status fs = sm89_extra_ta_pt_try(
              ops, replay_ctx, d_eff, m_eff, bw, rbt, args->eps_ta, args->eps_pt,
              true, true, z3, z4, z5_tmp,
              use_drop ? extra_keep_ptr(keep_base, b, 3, Lp) : nullptr,
              use_drop ? args->pair_kr_f32 : nullptr);
          if (fs == TC2_OK) fused_r_ta_pt = true;
          else if (fs != TC2_ERR_UNSUPPORTED_ARCH) return fs;
        }
#endif
        if (!fused_r_ta_pt) {
          {
            Tc2TriAttnFwdArgs a{};
            a.ctx = &replay_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.triattn_end; a.tape = &rbt;
            a.z_in = pair128_cview(z3, Lp); a.z_out = pair128_view(z4, Lp);
            a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 3, Lp) : nullptr;
            a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
            a.eps = args->eps_ta; a.ending = 1; a.add_residual = 1; a.save_for_bwd = 1;
            if ((st = ops->triattn_fwd(&a)) != TC2_OK) return st;
          }
          if (!has_pt) {
            Tc2PairTransFwdArgs a{};
            a.ctx = &replay_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.pair_trans; a.tape = &rbt;
            a.z_in = pair128_cview(z4, Lp); a.z_out = pair128_view(z5_tmp, Lp);
            a.eps = args->eps_pt; a.add_residual = 1; a.save_for_bwd = 1;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
            if (sm90_extra_fast_enabled() && is_sm90_family(ctx.arch_id) &&
                ops->pair_trans_fwd == &tc2::trunk::pair_trans_sm90a_fwd) {
              a.z_out = pair128_view(nullptr, Lp);
              a.add_residual = 0;
              a.reserved[0] = 1u;  // skip_out: z5_tmp is never read after T1 replay.
            }
#endif
            if ((st = ops->pair_trans_fwd(&a)) != TC2_OK) return st;
          }
        }
      }
    }

    const Tc2ExecContext* pt_bwd_ctx = has_pt ? &sub_ctx : &replay_ctx;
    const Tc2BlockTapeDesc* pt_bwd_bt = has_pt ? &bt : &rbt;
    const Tc2ExecContext* ta_bwd_ctx = has_ta_full ? &sub_ctx : &replay_ctx;
    const Tc2BlockTapeDesc* ta_bwd_bt = has_ta_full ? &bt : &rbt;
    const Tc2ExecContext* tm_bwd_ctx = has_tm ? &sub_ctx : &replay_ctx;
    const Tc2BlockTapeDesc* tm_bwd_bt = has_tm ? &bt : &rbt;
    void* dz4 = (cur_dz == dz_ping) ? dz_pong : dz_ping;
    void* dz3 = (dz4 == dz_ping) ? dz_pong : dz_ping;
    void* dz2 = (dz3 == dz_ping) ? dz_pong : dz_ping;
    void* dz1 = (dz2 == dz_ping) ? dz_pong : dz_ping;
    const bool stage_add_dz = (first_b && args->add_dz != 0u);
    void* dz0 = (first_b && !stage_add_dz) ? (need_pad ? dz_pad_out : args->dz_in_bf16)
                                           : ((dz1 == dz_ping) ? dz_pong : dz_ping);

    Tc2CotangentSpec cspec{};
    // Always stage add_dz into dz0 and conditionally accumulate into caller's dz_in only when flag==0!
    cspec.add_dz = 0;
    cspec.alias_proven_safe = 0;
    cspec.preserve_fp32_res_round = 1;
    cspec.has_dz = 1;

    Tc2Status st;
    // 5+4. PairTransition bwd + TriAttn ending bwd (optional W8-BW-3 sm_120a S3 fusion)
    bool fused_pt_ta = false;
#if defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
    if (!has_ta_olse) {
      const Tc2Status fs = sm89_extra_pt_ta_try(
          ops, *ta_bwd_ctx, d_eff, m_eff, bw, *ta_bwd_bt, args->eps_ta, args->eps_pt,
          z3, z4, cur_dz, dz4, dz3,
          use_drop ? extra_keep_ptr(keep_base, b, 3, Lp) : nullptr,
          use_drop ? args->pair_kr_f32 : nullptr);
      if (fs == TC2_OK) fused_pt_ta = true;
      else if (fs != TC2_ERR_UNSUPPORTED_ARCH) return fs;
    }
#endif
    if (!fused_pt_ta) {
      // 5. PairTransition bwd
      {
        Tc2PairTransBwdArgs a{};
        a.ctx = pt_bwd_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.pair_trans; a.tape = pt_bwd_bt;
        a.z_in = pair128_cview(z4, Lp); a.dz_out = pair128_cview(cur_dz, Lp); a.dz_in = pair128_view(dz4, Lp);
        a.cotangent = {}; a.cotangent.has_dz = 1;
        a.eps = args->eps_pt; a.add_residual = 1;
        if ((st = ops->pair_trans_bwd(&a)) != TC2_OK) return st;
      }
      // 4. TriAttn ending bwd
      {
        Tc2TriAttnBwdArgs a{};
        a.ctx = ta_bwd_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.triattn_end; a.tape = ta_bwd_bt;
        a.z_in = pair128_cview(z3, Lp); a.dz_out = pair128_cview(dz4, Lp); a.dz_in = pair128_view(dz3, Lp);
        a.cotangent = {}; a.cotangent.has_dz = 1;
        a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 3, Lp) : nullptr;
        a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
        a.eps = args->eps_ta; a.ending = 1; a.add_residual = 1;
#if defined(TC2_HAS_CUDA)
        st = has_ta_olse ? tc2_w16_extra_ta_bwd_olse(&a, &sub_ctx, &bt) : ops->triattn_bwd(&a);
#else
        st = ops->triattn_bwd(&a);
#endif
        if (st != TC2_OK) return st;
      }
    }
    // 3. TriAttn starting bwd
    {
      Tc2TriAttnBwdArgs a{};
      a.ctx = ta_bwd_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.triattn_start; a.tape = ta_bwd_bt;
      a.z_in = pair128_cview(z2, Lp); a.dz_out = pair128_cview(dz3, Lp); a.dz_in = pair128_view(dz2, Lp);
      a.cotangent = {}; a.cotangent.has_dz = 1;
      a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 2, Lp) : nullptr;
      a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
      a.eps = args->eps_ta; a.ending = 0; a.add_residual = 1;
#if defined(TC2_HAS_CUDA)
      st = has_ta_olse ? tc2_w16_extra_ta_bwd_olse(&a, &sub_ctx, &bt) : ops->triattn_bwd(&a);
#else
      st = ops->triattn_bwd(&a);
#endif
      if (st != TC2_OK) return st;
    }
    // 2+1. TriMul incoming + outgoing bwd (Hopper S1/persist/B2V2/B7 or sm_120a Seam1-bwd NOPS)
    bool fused_tm_bwd = false;
#if defined(TC2_HAS_CUDA) && (TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
    if (sm90_extra_can_use_s1_bwd(ops, *tm_bwd_ctx, *tm_bwd_bt, Lp, plan.num_blocks)) {
      if ((st = sm90_extra_run_tm_pair_s1_bwd(
               *tm_bwd_ctx, m_eff, bw, *tm_bwd_bt, args->eps_tm_in, args->eps_tm_out,
               z0, z1, dz2, dz1, dz0,
               use_drop ? extra_keep_ptr(keep_base, b, 0, Lp) : nullptr,
               use_drop ? extra_keep_ptr(keep_base, b, 1, Lp) : nullptr,
               use_drop ? args->pair_kr_f32 : nullptr,
               Lp, plan.num_blocks)) != TC2_OK) {
        return st;
      }
      fused_tm_bwd = true;
    }
#elif defined(TC2_HAS_CUDA) && !(TC2_ARCH_ID == 90 || TC2_ARCH_ID == 100)
    if (tm_bwd_bt->tm_ps[0].bytes == 0ULL && tm_bwd_bt->tm_gs[0].bytes == 0ULL) {
      const Tc2Status fs = tc2_w16_sm120_extra_tm_s1_bwd_try(
          ops, tm_bwd_ctx, &d_eff, &m_eff, &bw, tm_bwd_bt,
          args->eps_tm_in, args->eps_tm_out, z0, z1, dz2, dz1, dz0,
          use_drop ? extra_keep_ptr(keep_base, b, 0, Lp) : nullptr,
          use_drop ? extra_keep_ptr(keep_base, b, 1, Lp) : nullptr,
          use_drop ? args->pair_kr_f32 : nullptr);
      if (fs == TC2_OK) fused_tm_bwd = true;
      else if (fs != TC2_ERR_UNSUPPORTED_ARCH) return fs;
    }
#endif
    if (!fused_tm_bwd) {
      // 2. TriMul incoming bwd
      {
        Tc2TriMulBwdArgs a{};
        a.ctx = tm_bwd_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.trimul_in; a.tape = tm_bwd_bt;
        a.z_in = pair128_cview(z1, Lp); a.dz_out = pair128_cview(dz2, Lp); a.dz_in = pair128_view(dz1, Lp);
        a.cotangent = {}; a.cotangent.preserve_fp32_res_round = 1; a.cotangent.has_dz = 1;
        a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 1, Lp) : nullptr;
        a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
        a.eps_in = args->eps_tm_in; a.eps_out = args->eps_tm_out;
        a.outgoing = 0; a.add_residual = 1;
        if ((st = ops->trimul_bwd(&a)) != TC2_OK) return st;
      }
      // 1. TriMul outgoing bwd (opm_bias bwd is exact identity on valid positions!)
      {
        Tc2TriMulBwdArgs a{};
        a.ctx = tm_bwd_ctx; a.dims = &d_eff; a.masks = &m_eff; a.weights = &bw.trimul_out; a.tape = tm_bwd_bt;
        a.z_in = pair128_cview(z0, Lp); a.dz_out = pair128_cview(dz1, Lp); a.dz_in = pair128_view(dz0, Lp);
        a.cotangent = cspec;
        a.keep_u8 = use_drop ? extra_keep_ptr(keep_base, b, 0, Lp) : nullptr;
        a.keep_rate_ptr = use_drop ? args->pair_kr_f32 : nullptr;
        a.eps_in = args->eps_tm_in; a.eps_out = args->eps_tm_out;
        a.outgoing = 1; a.add_residual = 1;
        if ((st = ops->trimul_bwd(&a)) != TC2_OK) return st;
      }
    }
    cur_dz = dz0;
  }

  if (args->add_dz != 0u) {
    // Conditionally accumulate staged gradient into caller's existing dz_in ONLY when *dev_err_flag == 0.
    // On error, caller's existing dz_in stays 100% untouched!
    Tc2Status st = tc2_t64_launch_cond_accum_bf16(
        ctx.stream, args->dz_in_bf16, cur_dz, args->dev_err_flag_u32, z_bytes / 2ULL);
    if (st != TC2_OK) return st;
  } else {
    if (need_pad) {
      Tc2Status st = tc2_t64_launch_c128_unpad_pair(
          ctx.stream, dz_pad_out, args->dz_in_bf16, args->masks->seq_mask_u8,
          static_cast<int>(d.L), static_cast<int>(Lp));
      if (st != TC2_OK) return st;
    }
    if (args->dev_err_flag_u32 != nullptr) {
      Tc2Status st = tc2_t64_launch_gate_on_flag(ctx.stream, args->dz_in_bf16, z_bytes, args->dev_err_flag_u32);
      if (st != TC2_OK) return st;
    }
  }
  return TC2_OK;
}

}  // extern "C"

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
namespace ariax_formers::pf {

// Populated ExtraMsaStack (E = 1..5120, C_m = 64, C_z = 128) bounded-scratch (< 64 MiB)
// dispatcher wired directly into aux_evo_engine.cpp without altering the legacy
// empty_extra_msa == 1 Tc2ExtraMsaRunArgs ABI.
int32_t aux_extra_msa_populated_fwd(
    const ExtraMsaBlockParams* blocks,
    uint32_t num_blocks,
    uint32_t N_extra,
    uint32_t C_m,
    uint32_t C_z,
    const void* m_in,
    const void* z_in,
    void* m_tmp,
    void* m_out,
    void* z_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* msa_mask_u8,
    const float* seq_weights_f32,
    void* scratch,
    uint64_t scratch_bytes,
    cudaStream_t stream) noexcept {
  if (!blocks || num_blocks == 0u || !m_in || !z_in || !m_tmp || !m_out || !z_out || !scratch) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (C_m != kExtraCm || C_z != kExtraCz || N_extra == 0u || N_extra > kExtraMaxE) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint32_t L = blocks[0].row_attn.L;
  ExtraMsaScratchLayout lay{};
  const int32_t plan_rc = extra_msa_populated_scratch_bytes(L, N_extra, &lay);
  if (plan_rc != AFM_PF_OK) return plan_rc;
  if (lay.peak_bytes >= kExtraScratchBudgetBytes || scratch_bytes < lay.peak_bytes) {
    return AFM_PF_ERR_OOM;
  }
  const uint64_t m_bytes = static_cast<uint64_t>(N_extra) * L * kExtraCm * 2ULL;
  if (extra_ranges_overlap(m_tmp, m_bytes, m_in, m_bytes) ||
      extra_ranges_overlap(m_tmp, m_bytes, m_out, m_bytes)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  for (uint32_t b = 0u; b < num_blocks; ++b) {
    const ExtraMsaBlockParams& bp = blocks[b];
    if (bp.row_attn.E != N_extra || bp.row_attn.L != L) return AFM_PF_ERR_INVALID_ARG;
    // Keep m_tmp strictly as the dedicated row/column temporary scratch; read m_in
    // on block 0 and m_out thereafter, writing every block's transition output to m_out.
    const void* cur_m = (b == 0u) ? m_in : m_out;
    const void* cur_z = (b == 0u) ? z_in : z_out;
    const int32_t rc = extra_msa_populated_block_fwd_launch(
        bp, cur_m, cur_z, m_tmp, m_out, z_out,
        seq_mask_u8, msa_mask_u8, seq_weights_f32,
        scratch, scratch_bytes, stream);
    if (rc != AFM_PF_OK) return rc;
  }
  return AFM_PF_OK;
}

}  // namespace ariax_formers::pf
#endif
