// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
// Isolated device TU exporting Wave 5 (W5-FUSE) Hopper sm_90a cross-sublayer
// fused pair-stack kernels. Zero cudaMalloc, CMDBUF=1 capture-safe, zero
// duplicate symbols when linked alongside W4-1A/W4-2B/W4-6.
#include "afm_env.hpp"
#include "pair_cross_fuse_sm90a.cuh"
// Private-namespace reuse of Hopper sm_90a cluster4 K1/K2/K3/B1_cached/B2 kernels
// (zero edits to trimul_sm90a_cluster4.{cuh,_tu.cu} and zero duplicate symbols!).
#define tc2_tm_c4_sm90 tc2_wf90_tm_c4
#include "trimul_sm90a_cluster4.cuh"
#undef tc2_tm_c4_sm90
#include <utility>

#ifndef TC2_EXPORT
#define TC2_EXPORT __attribute__((visibility("default")))
#endif

// Weak cross-TU hooks to W10B-TM-PERSIST (strong in libtc2_trunk_sm90a*.so; null in standalone builds).
extern "C" {
__attribute__((weak)) int tc2_sm90_tm_persist_enabled(void);
__attribute__((weak)) int tc2_sm90_tm_persist_k1(
    int L, int Ls, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream);
__attribute__((weak)) int tc2_sm90_tm_persist_k1_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in,
    const void* z_in, const void* mask_u8,
    const void* w1, const void* gi, const void* bi,
    const void* bg_bias, const void* bp_bias,
    void* planes_buf, void* stream);
__attribute__((weak)) int tc2_sm90_tm_persist_k3(
    int L, int Ls, float eps_in, float eps_out, int add_res, int save_gp,
    const void* tri, const void* z_in, const void* mask_u8,
    const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* g_out_cache, void* y_proj_cache, void* z_out, void* stream);
__attribute__((weak)) int tc2_sm90_tm_persist_b1(
    int L, int Ls, float eps_out,
    const void* tri, const void* g_out_cache, const void* y_proj_cache, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo, const void* go,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream);
__attribute__((weak)) int tc2_sm90_tm_persist_b1_recomp(
    int L, int Ls, float eps_in, float eps_out,
    const void* tri, const void* z_in, const void* dy,
    const void* mask_u8, const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* keep_rate_ptr,
    void* dt_out, void* dxg_out, void* stream);
__attribute__((weak)) int tc2_sm90_tm_persist_b7(
    int L, int Ls, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream);
__attribute__((weak)) int tc2_sm90_tm_persist_b7_ab(
    int L, int Ls_tri, int Ls_ab, float eps_in, int add_res, int add_dz, int preserve_fp32_res,
    const void* z_in, const void* dxg, const void* planes_buf, const void* dl, const void* dr, const void* dy,
    const void* mask_u8, const void* w1,
    const void* gi, const void* bi, const void* bg_bias,
    void* dx_out, void* stream);
// Weak cross-TU hooks to W10C-H100-TM-K2B2 (L >= 208 exact-BF16 TMA K2/B2).
__attribute__((weak)) int tc2_sm90_tm_k2_tma_enabled(void);
__attribute__((weak)) int tc2_sm90_tm_k2_tma_fwd(
    int L, int Ls, int outgoing,
    const void* A, const void* B, const void* mask_u8,
    void* out, float out_scale, void* stream);
__attribute__((weak)) int tc2_sm90_tm_k2_tma_fwd_ab(
    int L, int Ls_tri, int Ls_ab, int outgoing,
    const void* A, const void* B, const void* mask_u8,
    void* out, float out_scale, void* stream);
__attribute__((weak)) int tc2_sm90_tm_b2_tma_joint_dadb(
    int L, int Ls, int outgoing,
    const void* dT, const void* A, const void* B, const void* mask_u8,
    void* dA, void* dB, float out_scale, void* stream);
__attribute__((weak)) int tc2_sm90_tm_b2_tma_joint_dadb_ab(
    int L, int Ls_tri, int Ls_ab, int outgoing,
    const void* dT, const void* A, const void* B, const void* mask_u8,
    void* dA, void* dB, float out_scale, void* stream);
}  // extern "C"

namespace tc2_w5_fuse_sm90 {
namespace {

inline bool env_tm_persist_on() noexcept {
  return tc2_sm90_tm_persist_enabled != nullptr && tc2_sm90_tm_persist_enabled() != 0;
}

inline bool env_tm_k2_tma_on() noexcept {
  return tc2_sm90_tm_k2_tma_enabled != nullptr && tc2_sm90_tm_k2_tma_enabled() != 0;
}

inline bool env_tm_b2_v2_on() noexcept {
  static const bool on = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_SM90_TM_B2_V2");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}

inline bool env_s1_bypass_v3_on() noexcept {
  static const bool on = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_SM90_S1_BYPASS_V3");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}

inline int parse_env_min_l(const char* name, int def_val) noexcept {
  const char* v = std::getenv(name);
  if (!v || !v[0]) return def_val;
  char* end = nullptr;
  const long parsed = std::strtol(v, &end, 10);
  if (end == v || *end != '\0' || parsed < 1 || parsed > 16384) return def_val;
  return static_cast<int>(parsed);
}

inline int env_s1_fwd_min_l() noexcept {
  static const int min_l = parse_env_min_l("TC2_TRUNK_SM90_S1_FWD_MIN_L", 257);
  return min_l;
}

inline int env_s1_bwd_min_l() noexcept {
  static const int min_l = parse_env_min_l("TC2_TRUNK_SM90_S1_BWD_MIN_L", 192);
  return min_l;
}

inline int env_b7_persist_min_l() noexcept {
  static const int min_l = parse_env_min_l("TC2_TRUNK_SM90_B7_PERSIST_MIN_L", 576);
  return min_l;
}

inline bool env_tm_ab_pitch64_on() noexcept {
  static const bool on = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_TM_AB_PITCH64", "TC2_TRUNK_SM90_TM_AB_PITCH64");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}

inline int round_up_64_i(int x) noexcept { return (x + 63) & ~63; }

inline bool ab_pitch64_l_window(int L) noexcept {
  return (L >= 480 && L <= 504) || (L >= 577 && L <= 608) || (L >= 769 && L <= 800);
}

inline bool validate_ab_pitch_req_i(int L, int Ls_tri, int Ls_ab_req, bool tm_persist_on) noexcept {
  if (Ls_ab_req == Ls_tri) return true;
  if (!env_tm_ab_pitch64_on() || !tm_persist_on || !env_s1_bypass_v3_on() ||
      !env_tm_k2_tma_on()) {
    return false;
  }
  const int min_l = std::max({257, env_s1_fwd_min_l(), env_s1_bwd_min_l()});
  if (L < min_l || L > 2048 || Ls_tri != ((L + 7) & ~7) || !ab_pitch64_l_window(L)) {
    return false;
  }
  const int ls_ab = round_up_64_i(L);
  if (Ls_ab_req != ls_ab || ls_ab == Ls_tri) return false;
  return tc2_sm90_tm_persist_k1_ab != nullptr && tc2_sm90_tm_persist_b7_ab != nullptr &&
         tc2_sm90_tm_k2_tma_fwd_ab != nullptr && tc2_sm90_tm_b2_tma_joint_dadb_ab != nullptr;
}

struct SmemCacheEntry {
  const void* fn;
  int dev;
  int bytes;
};
static constexpr int kMaxSmemCache = 2048;
static SmemCacheEntry g_smem_cache[kMaxSmemCache];
static std::atomic<int> g_smem_count{0};
static std::mutex g_smem_mu;

static inline cudaError_t ensure_smem(const void* fn, int bytes, cudaStream_t stream, bool in_warmup = false) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return cudaErrorInvalidDevice;
  const int n = g_smem_count.load(std::memory_order_acquire);
  for (int i = 0; i < n; ++i) {
    if (g_smem_cache[i].fn == fn && g_smem_cache[i].dev == dev && g_smem_cache[i].bytes >= bytes) {
      return cudaSuccess;
    }
  }
  if (!in_warmup) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
      return cudaErrorStreamCaptureUnsupported;
    }
  }
  std::lock_guard<std::mutex> lock(g_smem_mu);
  const int n2 = g_smem_count.load(std::memory_order_relaxed);
  for (int i = 0; i < n2; ++i) {
    if (g_smem_cache[i].fn == fn && g_smem_cache[i].dev == dev && g_smem_cache[i].bytes >= bytes) {
      return cudaSuccess;
    }
  }
  if (n2 >= kMaxSmemCache) return cudaErrorMemoryAllocation;
  cudaFuncAttributes attr{};
  cudaError_t ae = cudaFuncGetAttributes(&attr, fn);
  if (ae != cudaSuccess) return ae;
  cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (e != cudaSuccess) return e;
  g_smem_cache[n2] = {fn, dev, bytes};
  g_smem_count.store(n2 + 1, std::memory_order_release);
  return cudaSuccess;
}

static inline int round_up_8_i(int x) noexcept { return (x + 7) & ~7; }

static inline bool make_plane_maps_208_wf(
    tc2_wf90_tm_c4::PlaneMaps208* out, const void* base,
    uint64_t l64, uint64_t ls64, uint64_t ts64, const char* tag) {
  return tc2_wf90_tm_c4::make_map<3>(&out->m64, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, tag, CU_TENSOR_MAP_SWIZZLE_128B) &&
         tc2_wf90_tm_c4::make_map<3>(&out->mr16, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 16, 1}, tag, CU_TENSOR_MAP_SWIZZLE_128B) &&
         tc2_wf90_tm_c4::make_map<3>(&out->mc16, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {16, 64, 1}, tag, CU_TENSOR_MAP_SWIZZLE_32B) &&
         tc2_wf90_tm_c4::make_map<3>(&out->mcor, base, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {16, 16, 1}, tag, CU_TENSOR_MAP_SWIZZLE_32B);
}

static inline bool is_aligned(const void* p, uintptr_t a) {
  return p == nullptr || ((reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u);
}

static inline bool ranges_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0u || b_bytes == 0u) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return (pa < pb + b_bytes) && (pb < pa + a_bytes);
}

static inline int validate_seam1_sm90(
    const void* mask, const void* tri, const void* z_0,
    const void* wo_o, const void* wg_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* bo_bias_o, const void* bgo_bias_o,
    const void* keep_u8, const void* kr_ptr, const void* z_mid_out,
    const void* w1_n, const void* gi_n, const void* bi_n,
    const void* bg_bias_n, const void* bp_bias_n, const void* planes_out,
    int L, int Ls, int add_res, bool is_pin) {
  if (L < 64 || L > 8192 || (L % 8) != 0 || Ls < L || Ls > 8192 || (Ls % 8) != 0) return -1;
  if (!tri || !z_0 || !wo_o || !wg_o || !gi_o || !bi_o || !go_o || !bo_ln_o ||
      !w1_n || !gi_n || !bi_n || !planes_out) return -2;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return -3;
  if (is_pin && !add_res) return -6;
  if (!is_pin && !add_res && z_mid_out != nullptr) return -6;
  if (!is_aligned(tri, 16) || !is_aligned(z_0, 16) || !is_aligned(z_mid_out, 16) ||
      !is_aligned(wo_o, 16) || !is_aligned(wg_o, 16) || !is_aligned(w1_n, 16) ||
      !is_aligned(planes_out, 16) || !is_aligned(gi_o, 16) || !is_aligned(bi_o, 16) ||
      !is_aligned(go_o, 16) || !is_aligned(bo_ln_o, 16) || !is_aligned(bo_bias_o, 16) ||
      !is_aligned(bgo_bias_o, 16) || !is_aligned(gi_n, 16) || !is_aligned(bi_n, 16) ||
      !is_aligned(bg_bias_n, 16) || !is_aligned(bp_bias_n, 16) ||
      !is_aligned(kr_ptr, 4) || !is_aligned(keep_u8, 2)) {
    return -4;
  }
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Lsu = static_cast<uint64_t>(Ls);
  const uint64_t Tu = Lu * Lu;
  const uint64_t Tsu = Lu * Lsu;
  const uint64_t z_b = Tu * static_cast<uint64_t>(kC) * 2ULL;
  const uint64_t tri_b = static_cast<uint64_t>(kC) * Tsu * 2ULL;
  const uint64_t pl_b = 256ULL * Tsu * 2ULL;
  const std::pair<const void*, uint64_t> ins[] = {
      {mask, Lu}, {tri, tri_b}, {z_0, z_b},
      {wo_o, 128ULL * 128ULL * 2ULL}, {wg_o, 128ULL * 128ULL * 2ULL},
      {gi_o, 128ULL * 4ULL}, {bi_o, 128ULL * 4ULL},
      {go_o, 128ULL * 4ULL}, {bo_ln_o, 128ULL * 4ULL},
      {bo_bias_o, 128ULL * 4ULL}, {bgo_bias_o, 128ULL * 4ULL},
      {keep_u8, Lu * 128ULL}, {kr_ptr, 4ULL},
      {w1_n, 512ULL * 128ULL * 2ULL}, {gi_n, 128ULL * 4ULL}, {bi_n, 128ULL * 4ULL},
      {bg_bias_n, 256ULL * 4ULL}, {bp_bias_n, 256ULL * 4ULL},
  };
  const std::pair<const void*, uint64_t> outs[] = {{planes_out, pl_b}, {z_mid_out, z_b}};
  for (int i = 0; i < 2; ++i) {
    if (!outs[i].first) continue;
    for (const auto& kv : ins) {
      if (ranges_overlap(outs[i].first, outs[i].second, kv.first, kv.second)) return -7;
    }
    for (int j = i + 1; j < 2; ++j) {
      if (ranges_overlap(outs[i].first, outs[i].second, outs[j].first, outs[j].second)) return -7;
    }
  }
  return 0;
}

static inline int validate_seam2_sm90(
    const void* o, const void* g, const void* wo, const void* bo_f32, const void* gb_f32,
    const void* res, const void* seq_mask, const void* keep_u8, const void* kr_ptr,
    const void* z_ta_out,
    const void* ln_scale, const void* ln_offset,
    const void* w1, const void* b1, const void* w2, const void* b2,
    const void* z_out, const void* relu_mask_u32, const void* tape_ln_stats_out,
    int L) {
  if (L < 64 || L > 8192 || (L % 8) != 0) return -1;
  if (!o || !g || !wo || !ln_scale || !ln_offset || !w1 || !b1 || !w2 || !b2 || !z_out) return -2;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return -3;
  if (!is_aligned(o, 16) || !is_aligned(g, 16) || !is_aligned(wo, 16) || !is_aligned(res, 16) ||
      !is_aligned(z_ta_out, 16) || !is_aligned(w1, 16) || !is_aligned(w2, 16) || !is_aligned(z_out, 16) ||
      !is_aligned(bo_f32, 8) || !is_aligned(gb_f32, 8) || !is_aligned(ln_scale, 8) ||
      !is_aligned(ln_offset, 8) || !is_aligned(b1, 8) || !is_aligned(b2, 8) ||
      !is_aligned(relu_mask_u32, 8) || !is_aligned(tape_ln_stats_out, 8) ||
      !is_aligned(kr_ptr, 4) || !is_aligned(keep_u8, 2)) {
    return -4;
  }
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Tu = Lu * Lu;
  const uint64_t z_b = Tu * static_cast<uint64_t>(kC) * 2ULL;
  const uint64_t rm_b = Tu * 64ULL;
  const uint64_t st_b = Tu * 8ULL;
  const std::pair<const void*, uint64_t> ins[] = {
      {o, z_b}, {g, z_b}, {wo, 128ULL * 128ULL * 2ULL},
      {bo_f32, 128ULL * 4ULL}, {gb_f32, 128ULL * 4ULL},
      {res, z_b}, {seq_mask, Lu}, {keep_u8, Lu * 128ULL}, {kr_ptr, 4ULL},
      {ln_scale, 128ULL * 4ULL}, {ln_offset, 128ULL * 4ULL},
      {w1, 128ULL * 512ULL * 2ULL}, {b1, 512ULL * 4ULL},
      {w2, 512ULL * 128ULL * 2ULL}, {b2, 128ULL * 4ULL},
  };
  const std::pair<const void*, uint64_t> outs[] = {
      {z_out, z_b}, {z_ta_out, z_b}, {relu_mask_u32, rm_b}, {tape_ln_stats_out, st_b},
  };
  for (int i = 0; i < 4; ++i) {
    if (!outs[i].first) continue;
    for (const auto& kv : ins) {
      if (ranges_overlap(outs[i].first, outs[i].second, kv.first, kv.second)) return -7;
    }
    for (int j = i + 1; j < 4; ++j) {
      if (ranges_overlap(outs[i].first, outs[i].second, outs[j].first, outs[j].second)) return -7;
    }
  }
  return 0;
}

static inline int validate_seam3_sm90_ld(
    const void* z_ta, const void* dz_out, const void* dz_in_prev,
    const void* relu_mask_u32, const void* pt_ln_scale,
    const void* pt_w1, const void* pt_w2, int pt_add_res, int pt_add_dz,
    const void* seed_out,
    const void* o, const void* g, const void* wo, const void* gb_f32,
    const void* seq_mask, const void* keep_u8, const void* kr_ptr,
    const void* dov, const void* dgv, const void* delta,
    int L, int delta_ld, bool allow_odd_L) {
  if (L < 64 || L > 8192 || (!allow_odd_L && (L % 8) != 0)) return -1;
  const int dld = (delta_ld > 0) ? delta_ld : L;
  if (dld < L || dld > 8192) return -1;
  if (!z_ta || !dz_out || !relu_mask_u32 || !pt_ln_scale || !pt_w1 || !pt_w2 ||
      !o || !g || !wo || !dov || !dgv) return -2;
  if (pt_add_dz && !dz_in_prev) return -3;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return -4;
  if (!pt_add_res) return -5;
  if (pt_add_dz && !seed_out) return -6;
  if (!is_aligned(z_ta, 16) || !is_aligned(dz_out, 16) || !is_aligned(dz_in_prev, 16) ||
      !is_aligned(seed_out, 16) || !is_aligned(o, 16) || !is_aligned(g, 16) ||
      !is_aligned(wo, 16) || !is_aligned(pt_w1, 16) || !is_aligned(pt_w2, 16) ||
      !is_aligned(dov, 16) || !is_aligned(dgv, 16) || !is_aligned(pt_ln_scale, 16) ||
      !is_aligned(relu_mask_u32, 8) || !is_aligned(gb_f32, 8) ||
      !is_aligned(delta, 4) || !is_aligned(kr_ptr, 4) || !is_aligned(keep_u8, 2)) {
    return -7;
  }
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Tu = Lu * Lu;
  const uint64_t z_b = Tu * static_cast<uint64_t>(kC) * 2ULL;
  const uint64_t rm_b = Tu * 64ULL;
  const uint64_t del_b = Lu * 4ULL * static_cast<uint64_t>(dld) * 4ULL;
  const std::pair<const void*, uint64_t> ins[] = {
      {z_ta, z_b}, {dz_out, z_b}, {dz_in_prev, pt_add_dz ? z_b : 0ULL},
      {relu_mask_u32, rm_b}, {pt_ln_scale, 128ULL * 4ULL},
      {pt_w1, 128ULL * 512ULL * 2ULL}, {pt_w2, 512ULL * 128ULL * 2ULL},
      {o, z_b}, {g, z_b}, {wo, 128ULL * 128ULL * 2ULL}, {gb_f32, 128ULL * 4ULL},
      {seq_mask, Lu}, {keep_u8, Lu * 128ULL}, {kr_ptr, 4ULL},
  };
  const std::pair<const void*, uint64_t> outs[] = {
      {seed_out, z_b}, {dov, z_b}, {dgv, z_b}, {delta, del_b},
  };
  for (int i = 0; i < 4; ++i) {
    if (!outs[i].first) continue;
    for (const auto& kv : ins) {
      if (ranges_overlap(outs[i].first, outs[i].second, kv.first, kv.second)) return -8;
    }
    for (int j = i + 1; j < 4; ++j) {
      if (ranges_overlap(outs[i].first, outs[i].second, outs[j].first, outs[j].second)) return -8;
    }
  }
  return 0;
}

static inline int validate_seam3_sm90(
    const void* z_ta, const void* dz_out, const void* dz_in_prev,
    const void* relu_mask_u32, const void* pt_ln_scale,
    const void* pt_w1, const void* pt_w2, int pt_add_res, int pt_add_dz,
    const void* seed_out,
    const void* o, const void* g, const void* wo, const void* gb_f32,
    const void* seq_mask, const void* keep_u8, const void* kr_ptr,
    const void* dov, const void* dgv, const void* delta,
    int L) {
  return validate_seam3_sm90_ld(
      z_ta, dz_out, dz_in_prev, relu_mask_u32, pt_ln_scale, pt_w1, pt_w2, pt_add_res, pt_add_dz,
      seed_out, o, g, wo, gb_f32, seq_mask, keep_u8, kr_ptr, dov, dgv, delta, L, L, false);
}

static inline int validate_seam1_pad_sm90(
    const void* tri, const void* z_0,
    const void* wo_o, const void* wg_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* bo_bias_o, const void* bgo_bias_o,
    const void* keep_u8, const void* kr_ptr,
    const void* z_mid_out, const void* g_out_cache, const void* y_proj_cache,
    const void* w1_n, const void* gi_n, const void* bi_n,
    const void* bg_bias_n, const void* bp_bias_n, const void* planes_out,
    int L, int Ls, int add_res, int Ls_ab = -1) {
  const int Ls_pl = (Ls_ab > 0) ? Ls_ab : Ls;
  if (L < 64 || L > 2048 || Ls < round_up_8_i(L) || Ls > 2048 || (Ls % 8) != 0 ||
      Ls_pl < Ls || Ls_pl > 2048 || (Ls_pl % 8) != 0) return -1;
  if (!tri || !z_0 || !wo_o || !wg_o || !gi_o || !bi_o || !go_o || !bo_ln_o ||
      !w1_n || !gi_n || !bi_n || !planes_out) return -2;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return -3;
  if ((g_out_cache == nullptr) != (y_proj_cache == nullptr)) return -3;
  if (!add_res && g_out_cache != nullptr) return -6;
  if (!is_aligned(tri, 16) || !is_aligned(z_0, 16) || !is_aligned(z_mid_out, 16) ||
      !is_aligned(g_out_cache, 16) || !is_aligned(y_proj_cache, 16) ||
      !is_aligned(wo_o, 16) || !is_aligned(wg_o, 16) || !is_aligned(w1_n, 16) ||
      !is_aligned(planes_out, 16) || !is_aligned(gi_o, 16) || !is_aligned(bi_o, 16) ||
      !is_aligned(go_o, 16) || !is_aligned(bo_ln_o, 16) || !is_aligned(bo_bias_o, 16) ||
      !is_aligned(bgo_bias_o, 16) || !is_aligned(gi_n, 16) || !is_aligned(bi_n, 16) ||
      !is_aligned(bg_bias_n, 16) || !is_aligned(bp_bias_n, 16) ||
      !is_aligned(kr_ptr, 4) || !is_aligned(keep_u8, 2)) {
    return -4;
  }
  const uint64_t Lu = static_cast<uint64_t>(L), Lsu = static_cast<uint64_t>(Ls);
  const uint64_t Lspl = static_cast<uint64_t>(Ls_pl);
  const uint64_t z_b = Lu * Lu * static_cast<uint64_t>(kC) * 2ULL;
  const uint64_t tri_b = static_cast<uint64_t>(kC) * Lu * Lsu * 2ULL;
  const uint64_t pl_b = 256ULL * Lu * Lspl * 2ULL;
  const std::pair<const void*, uint64_t> ins[] = {
      {tri, tri_b}, {z_0, z_b}, {wo_o, 128ULL * 128ULL * 2ULL}, {wg_o, 128ULL * 128ULL * 2ULL},
      {w1_n, 512ULL * 128ULL * 2ULL},
  };
  const std::pair<const void*, uint64_t> outs[] = {
      {planes_out, pl_b}, {z_mid_out, z_b}, {g_out_cache, z_b}, {y_proj_cache, z_b},
  };
  for (int i = 0; i < 4; ++i) {
    if (!outs[i].first) continue;
    for (const auto& kv : ins) {
      if (ranges_overlap(outs[i].first, outs[i].second, kv.first, kv.second)) return -7;
    }
    for (int j = i + 1; j < 4; ++j) {
      if (ranges_overlap(outs[i].first, outs[i].second, outs[j].first, outs[j].second)) return -7;
    }
  }
  return 0;
}

static inline int validate_seam1_bwd_pad_sm90(
    const void* z2_in, const void* dxg_in, const void* dl_in, const void* dr_in,
    const void* planes_in, const void* dy_in, const void* w1_in,
    const void* gi_i, const void* bi_i,
    const void* z1_in, const void* tri_out,
    const void* g_out_cache, const void* y_proj_cache,
    const void* wo_o, const void* wgo_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* keep0_u8, const void* kr_ptr,
    const void* dz_mid_out, const void* dt_out, const void* dxg_out,
    int L, int Ls, int add_res, int Ls_ab = -1) {
  const int Ls_pl = (Ls_ab > 0) ? Ls_ab : Ls;
  if (L < 64 || L > 2048 || Ls < round_up_8_i(L) || Ls > 2048 || (Ls % 8) != 0 ||
      Ls_pl < Ls || Ls_pl > 2048 || (Ls_pl % 8) != 0) return -1;
  if (!z2_in || !dxg_in || !dl_in || !dr_in || !planes_in || !w1_in || !gi_i || !bi_i ||
      !z1_in || !tri_out || !wo_o || !wgo_o || !gi_o || !bi_o || !go_o || !bo_ln_o ||
      !dt_out || !dxg_out) return -2;
  if (add_res && !dy_in) return -2;
  if ((keep0_u8 == nullptr) != (kr_ptr == nullptr)) return -3;
  if ((g_out_cache == nullptr) != (y_proj_cache == nullptr)) return -3;
  if (!is_aligned(z2_in, 16) || !is_aligned(dxg_in, 16) || !is_aligned(dl_in, 16) ||
      !is_aligned(dr_in, 16) || !is_aligned(planes_in, 16) || !is_aligned(dy_in, 16) ||
      !is_aligned(w1_in, 16) || !is_aligned(z1_in, 16) || !is_aligned(tri_out, 16) ||
      !is_aligned(g_out_cache, 16) || !is_aligned(y_proj_cache, 16) ||
      !is_aligned(wo_o, 16) || !is_aligned(wgo_o, 16) || !is_aligned(dz_mid_out, 16) ||
      !is_aligned(dt_out, 16) || !is_aligned(dxg_out, 16) || !is_aligned(gi_i, 16) ||
      !is_aligned(bi_i, 16) || !is_aligned(gi_o, 16) || !is_aligned(bi_o, 16) ||
      !is_aligned(go_o, 16) || !is_aligned(bo_ln_o, 16) || !is_aligned(kr_ptr, 4) ||
      !is_aligned(keep0_u8, 2)) {
    return -4;
  }
  const uint64_t Lu = static_cast<uint64_t>(L), Lsu = static_cast<uint64_t>(Ls);
  const uint64_t Lspl = static_cast<uint64_t>(Ls_pl);
  const uint64_t z_b = Lu * Lu * static_cast<uint64_t>(kC) * 2ULL;
  const uint64_t tri_b = static_cast<uint64_t>(kC) * Lu * Lsu * 2ULL;
  const uint64_t pl_b = 256ULL * Lu * Lspl * 2ULL;
  // dxg_in == dxg_out is explicitly allowed (disjoint per-tile read-before-write).
  if (dxg_in != dxg_out && ranges_overlap(dxg_in, z_b, dxg_out, z_b)) return -7;
  if (ranges_overlap(dl_in, tri_b, dr_in, tri_b)) return -7;
  const std::pair<const void*, uint64_t> ins[] = {
      {z2_in, z_b}, {dl_in, tri_b}, {dr_in, tri_b}, {planes_in, pl_b},
      {dy_in, add_res ? z_b : 0ULL}, {z1_in, z_b}, {tri_out, tri_b},
      {g_out_cache, z_b}, {y_proj_cache, z_b},
  };
  for (const auto& kv : ins) {
    if (ranges_overlap(dt_out, tri_b, kv.first, kv.second)) return -7;
    if (ranges_overlap(dxg_out, z_b, kv.first, kv.second)) return -7;
    if (dz_mid_out && ranges_overlap(dz_mid_out, z_b, kv.first, kv.second)) return -7;
  }
  if (ranges_overlap(dt_out, tri_b, dxg_in, z_b)) return -7;
  if (ranges_overlap(dt_out, tri_b, dxg_out, z_b)) return -7;
  if (dz_mid_out && (ranges_overlap(dz_mid_out, z_b, dxg_in, z_b) ||
                     ranges_overlap(dz_mid_out, z_b, dxg_out, z_b) ||
                     ranges_overlap(dz_mid_out, z_b, dt_out, tri_b))) return -7;
  return 0;
}

static inline int wf90_launch_ctr_fwd(
    int L, int Ls, int outgoing, const bf* planes_buf, bf* tri_buf, cudaStream_t s,
    const uint8_t* mask_u8 = nullptr, int Ls_ab = -1) {
  using namespace tc2_wf90_tm_c4;
  const int ls_ab_eff = (Ls_ab > 0) ? Ls_ab : Ls;
  const long Ts = static_cast<long>(L) * static_cast<long>(Ls);
  const uint64_t l64 = static_cast<uint64_t>(L), ls64 = static_cast<uint64_t>(Ls), ts64 = static_cast<uint64_t>(Ts);
  const uint64_t ts_ab64 = l64 * static_cast<uint64_t>(ls_ab_eff);
  const bf* A = planes_buf;
  const bf* B = planes_buf + 128ULL * ts_ab64;
  const bool aligned_128 = (L == Ls) && ((L & 127) == 0);
  const bool aligned_192 = (L == 192);
  if (ls_ab_eff != Ls) {
    if (!env_tm_k2_tma_on() || tc2_sm90_tm_k2_tma_fwd_ab == nullptr) return -6;
    const int k2_rc = tc2_sm90_tm_k2_tma_fwd_ab(L, Ls, ls_ab_eff, outgoing, A, B, mask_u8, tri_buf, 1.0f, s);
    return (k2_rc == 0) ? 0 : -6;
  }
  if (L >= 208 && Ls == round_up_8_i(L) && env_tm_k2_tma_on() && tc2_sm90_tm_k2_tma_fwd != nullptr) {
    const int k2_rc = tc2_sm90_tm_k2_tma_fwd(L, Ls, outgoing, A, B, mask_u8, tri_buf, 1.0f, s);
    if (k2_rc == 0) return 0;
    if (k2_rc == 6) return 6;
  }
  if (L <= 192) {
    CUtensorMap ma{}, mb{}, mo{};
    if (!make_map<3>(&ma, A, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "wf_192_a") ||
        !make_map<3>(&mb, B, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "wf_192_b") ||
        !make_map<3>(&mo, tri_buf, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "wf_192_o")) return -5;
    if (outgoing) {
      if (aligned_192) tm_c4_ctr192<0,0,false,true,0,0,true, false><<<128, cr192c4::NTHR, cr192c4::SMEM_FWD, s>>>(L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, A, B, nullptr, tri_buf, nullptr);
      else             tm_c4_ctr192<0,0,false,true,0,0,false,false><<<128, cr192c4::NTHR, cr192c4::SMEM_FWD, s>>>(L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, A, B, nullptr, tri_buf, nullptr);
    } else {
      if (aligned_192) tm_c4_ctr192<1,1,false,true,1,1,true, false><<<128, cr192c4::NTHR, cr192c4::SMEM_FWD, s>>>(L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, A, B, nullptr, tri_buf, nullptr);
      else             tm_c4_ctr192<1,1,false,true,1,1,false,false><<<128, cr192c4::NTHR, cr192c4::SMEM_FWD, s>>>(L, Ls, Ts, ma, mb, ma, mo, mo, nullptr, A, B, nullptr, tri_buf, nullptr);
    }
  } else if (L <= 208) {
    PlaneMaps208 mp0{}, mp1{}, mpd{}; CUtensorMap mo{};
    if (!make_plane_maps_208_wf(&mp0, A, l64, ls64, ts64, "wf_208_a") ||
        !make_plane_maps_208_wf(&mp1, B, l64, ls64, ts64, "wf_208_b") ||
        !make_map<3>(&mo, tri_buf, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "wf_208_o")) return -5;
    const bool n8 = (L <= 200);
    if (outgoing) {
      if (n8) tm_c4_ctr208<0,0,false,true,0,0,true><<<128, cr208c4::NTHR, cr208c4::SMEM_FWD, s>>>(L, Ls, Ts, mp0, mp1, mpd, mo, mo, nullptr, tri_buf, nullptr);
      else    tm_c4_ctr208<0,0,false,true,0,0,false><<<128, cr208c4::NTHR, cr208c4::SMEM_FWD, s>>>(L, Ls, Ts, mp0, mp1, mpd, mo, mo, nullptr, tri_buf, nullptr);
    } else {
      if (n8) tm_c4_ctr208<1,1,false,true,1,1,true><<<128, cr208c4::NTHR, cr208c4::SMEM_FWD, s>>>(L, Ls, Ts, mp0, mp1, mpd, mo, mo, nullptr, tri_buf, nullptr);
      else    tm_c4_ctr208<1,1,false,true,1,1,false><<<128, cr208c4::NTHR, cr208c4::SMEM_FWD, s>>>(L, Ls, Ts, mp0, mp1, mpd, mo, mo, nullptr, tri_buf, nullptr);
    }
  } else {
    int dev = 0; cudaGetDevice(&dev);
    const int mt = (L + ct128c4::BM - 1) / ct128c4::BM, nt = (L + ct128c4::BN - 1) / ct128c4::BN;
    const int ntiles = 128 * mt * nt, grid_ct = std::min(ntiles, tc2_w5_fuse_sm90::sm_count(dev) * 2);
    if (outgoing) {
      if (aligned_128) tm_c4_contract128<0,0,false,true><<<grid_ct, ct128c4::NTHR, ct128c4::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles, A, B, nullptr, tri_buf);
      else             tm_c4_contract128<0,0,false,false><<<grid_ct, ct128c4::NTHR, ct128c4::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles, A, B, nullptr, tri_buf);
    } else {
      if (aligned_128) tm_c4_contract128<1,1,false,true><<<grid_ct, ct128c4::NTHR, ct128c4::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles, A, B, nullptr, tri_buf);
      else             tm_c4_contract128<1,1,false,false><<<grid_ct, ct128c4::NTHR, ct128c4::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles, A, B, nullptr, tri_buf);
    }
  }
  return static_cast<int>(cudaGetLastError());
}

static inline int wf90_launch_ctr_bwd(
    int L, int Ls, int outgoing, const bf* dt_ws, const bf* planes_buf,
    const uint8_t* mask_u8, bf* dl_ws, bf* dr_ws, cudaStream_t s, int Ls_ab = -1) {
  using namespace tc2_wf90_tm_c4;
  const int ls_ab_eff = (Ls_ab > 0) ? Ls_ab : Ls;
  const long Ts = static_cast<long>(L) * static_cast<long>(Ls);
  const uint64_t l64 = static_cast<uint64_t>(L), ls64 = static_cast<uint64_t>(Ls), ts64 = static_cast<uint64_t>(Ts);
  const uint64_t ts_ab64 = l64 * static_cast<uint64_t>(ls_ab_eff);
  const bf* A = planes_buf;
  const bf* B = planes_buf + 128ULL * ts_ab64;
  const bool aligned_128 = (L == Ls) && ((L & 127) == 0);
  const bool aligned_192 = (L == 192);
  if (ls_ab_eff != Ls) {
    if (!env_tm_k2_tma_on() || tc2_sm90_tm_b2_tma_joint_dadb_ab == nullptr) return -6;
    const int b2_rc = tc2_sm90_tm_b2_tma_joint_dadb_ab(
        L, Ls, ls_ab_eff, outgoing, dt_ws, A, B, mask_u8, dl_ws, dr_ws, 1.0f, s);
    return (b2_rc == 0) ? 0 : -6;
  }
  const int b2_min_l = env_tm_b2_v2_on() ? 192 : 208;
  if (L >= b2_min_l && Ls == round_up_8_i(L) && env_tm_k2_tma_on() && tc2_sm90_tm_b2_tma_joint_dadb != nullptr) {
    const int b2_rc = tc2_sm90_tm_b2_tma_joint_dadb(L, Ls, outgoing, dt_ws, A, B, mask_u8, dl_ws, dr_ws, 1.0f, s);
    if (b2_rc == 0) return 0;
    if (b2_rc == 6) return 6;
  }
  if (L <= 192) {
    CUtensorMap mdt{}, ma{}, mb{}, mdl{}, mdr{};
    if (!make_map<3>(&mdt, dt_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "wfb_192_dt") ||
        !make_map<3>(&ma, A, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "wfb_192_a") ||
        !make_map<3>(&mb, B, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "wfb_192_b") ||
        !make_map<3>(&mdl, dl_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "wfb_192_dl") ||
        !make_map<3>(&mdr, dr_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "wfb_192_dr")) return -5;
    if (outgoing) {
      if (aligned_192) tm_c4_ctr192<0,1,true,true,1,1,true, false><<<128, cr192c4::NTHR, cr192c4::SMEM_BWD, s>>>(L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dt_ws, B, A, dl_ws, dr_ws);
      else             tm_c4_ctr192<0,1,true,true,1,1,false,false><<<128, cr192c4::NTHR, cr192c4::SMEM_BWD, s>>>(L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dt_ws, B, A, dl_ws, dr_ws);
    } else {
      if (aligned_192) tm_c4_ctr192<0,0,true,false,0,1,true, false><<<128, cr192c4::NTHR, cr192c4::SMEM_BWD, s>>>(L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dt_ws, B, A, dl_ws, dr_ws);
      else             tm_c4_ctr192<0,0,true,false,0,1,false,false><<<128, cr192c4::NTHR, cr192c4::SMEM_BWD, s>>>(L, Ls, Ts, mdt, mb, ma, mdl, mdr, mask_u8, dt_ws, B, A, dl_ws, dr_ws);
    }
  } else if (L <= 208) {
    PlaneMaps208 mp0{}, mp1{}, mp2{}; CUtensorMap mdl{}, mdr{};
    if (!make_plane_maps_208_wf(&mp0, dt_ws, l64, ls64, ts64, "wfb_208_dt") ||
        !make_plane_maps_208_wf(&mp1, B, l64, ls64, ts64, "wfb_208_b") ||
        !make_plane_maps_208_wf(&mp2, A, l64, ls64, ts64, "wfb_208_a") ||
        !make_map<3>(&mdl, dl_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "wfb_208_dl") ||
        !make_map<3>(&mdr, dr_ws, {l64, l64, 128ULL}, {ls64 * 2ULL, ts64 * 2ULL}, {64, 64, 1}, "wfb_208_dr")) return -5;
    const bool n8 = (L <= 200);
    if (outgoing) {
      if (n8) tm_c4_ctr208<0,1,true,true,1,1,true><<<128, cr208c4::NTHR, cr208c4::SMEM_BWD, s>>>(L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws);
      else    tm_c4_ctr208<0,1,true,true,1,1,false><<<128, cr208c4::NTHR, cr208c4::SMEM_BWD, s>>>(L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws);
    } else {
      if (n8) tm_c4_ctr208<0,0,true,false,0,1,true><<<128, cr208c4::NTHR, cr208c4::SMEM_BWD, s>>>(L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws);
      else    tm_c4_ctr208<0,0,true,false,0,1,false><<<128, cr208c4::NTHR, cr208c4::SMEM_BWD, s>>>(L, Ls, Ts, mp0, mp1, mp2, mdl, mdr, mask_u8, dl_ws, dr_ws);
    }
  } else {
    int dev = 0; cudaGetDevice(&dev);
    const int mt = (L + ct128c4::BM - 1) / ct128c4::BM, nt = (L + ct128c4::BN - 1) / ct128c4::BN;
    const int ntiles = 128 * mt * nt, grid_ct = std::min(ntiles, tc2_w5_fuse_sm90::sm_count(dev) * 2);
    if (outgoing) {
      if (aligned_128) { tm_c4_contract128<0,1,true,true><<<grid_ct, ct128c4::NTHR, ct128c4::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles, dt_ws, B, mask_u8, dl_ws); tm_c4_contract128<1,1,true,true><<<grid_ct, ct128c4::NTHR, ct128c4::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles, dt_ws, A, mask_u8, dr_ws); }
      else             { tm_c4_contract128<0,1,true,false><<<grid_ct, ct128c4::NTHR, ct128c4::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles, dt_ws, B, mask_u8, dl_ws); tm_c4_contract128<1,1,true,false><<<grid_ct, ct128c4::NTHR, ct128c4::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles, dt_ws, A, mask_u8, dr_ws); }
    } else {
      if (aligned_128) { tm_c4_contract128<0,0,true,true><<<grid_ct, ct128c4::NTHR, ct128c4::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles, B, dt_ws, mask_u8, dl_ws); tm_c4_contract128<0,1,true,true><<<grid_ct, ct128c4::NTHR, ct128c4::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles, A, dt_ws, mask_u8, dr_ws); }
      else             { tm_c4_contract128<0,0,true,false><<<grid_ct, ct128c4::NTHR, ct128c4::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles, B, dt_ws, mask_u8, dl_ws); tm_c4_contract128<0,1,true,false><<<grid_ct, ct128c4::NTHR, ct128c4::SMEM, s>>>(L, Ls, Ts, mt, nt, ntiles, A, dt_ws, mask_u8, dr_ws); }
    }
  }
  return static_cast<int>(cudaGetLastError());
}

}  // namespace
}  // namespace tc2_w5_fuse_sm90

extern "C" {

TC2_EXPORT int tc2_w5_fuse_sm90_warmup(void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  cudaError_t e = cudaSuccess;
#define W1(AR, D, WZ) if ((e = ensure_smem((const void*)tc2_wf90_seam1_k3_k1<AR, D, WZ>, s1_90::SMEM, s, true)) != cudaSuccess) return (int)e
  W1(true,  false, false); W1(true,  true, false);
  W1(true,  false, true);  W1(true,  true, true);
  W1(false, false, false); W1(false, true, false);
#undef W1
#define W2(D, SM, WS, WZ) if ((e = ensure_smem((const void*)tc2_wf90_seam2_f3_pt<D, SM, WS, WZ>, kSeam2Sm90Smem, s, true)) != cudaSuccess) return (int)e
  W2(false, false, false, false); W2(true, false, false, false);
  W2(false, true,  true,  true);  W2(true, true,  true,  true);
  W2(false, true,  true,  false); W2(true, true,  true,  false);
#undef W2
#define W3(AR, AD, D, WS) if ((e = ensure_smem((const void*)tc2_wf90_seam3_ptbwd_b3<AR, AD, D, WS>, kSeam3Sm90Smem, s, true)) != cudaSuccess) return (int)e
  W3(true, false, false, true);  W3(true, false, true,  true);
  W3(true, false, false, false); W3(true, false, true,  false);
  W3(true, true,  false, true);  W3(true, true,  true,  true);
#undef W3
#define W1_PIN(AR, D) if ((e = ensure_smem((const void*)tc2_wf90_seam1_k3_k1_pin<AR, D>, s1_pin90::SMEM, s, true)) != cudaSuccess) return (int)e
  W1_PIN(true, false); W1_PIN(true, true);
#undef W1_PIN
#define W2_128(D, SM, WS, WZ) if ((e = ensure_smem((const void*)tc2_wf90_seam2_f3_pt_bm128<D, SM, WS, WZ>, kSeam2Bm128Sm90Smem, s, true)) != cudaSuccess) return (int)e
  W2_128(false, false, false, false); W2_128(true, false, false, false);
  W2_128(false, true,  true,  true);  W2_128(true, true,  true,  true);
  W2_128(false, true,  true,  false); W2_128(true, true,  true,  false);
#undef W2_128
#define W3_128(AR, AD, D, WS) if ((e = ensure_smem((const void*)tc2_wf90_seam3_ptbwd_b3_bm128<AR, AD, D, WS>, kSeam3Bm128Sm90Smem, s, true)) != cudaSuccess) return (int)e
  W3_128(true, false, false, true);  W3_128(true, false, true,  true);
  W3_128(true, false, false, false); W3_128(true, false, true,  false);
  W3_128(true, true,  false, true);  W3_128(true, true,  true,  true);
#undef W3_128
  // W9B-H4-SEAMS: Preload every Seam1-Pad, Seam1-Bwd-Pad, B1-Recomp, B7-Alg-2WG, and wf90_tm_c4 specialization!
#define WS1P(AR, D, WZ, WG) if ((e = ensure_smem((const void*)tc2_wf90_seam1_pad_k3_k1<AR, D, WZ, WG>, s1_pad90::SMEM, s, true)) != cudaSuccess) return (int)e
  WS1P(true,  false, false, false); WS1P(true,  true, false, false);
  WS1P(true,  false, true,  false); WS1P(true,  true, true,  false);
  WS1P(true,  false, false, true);  WS1P(true,  true, false, true);
  WS1P(true,  false, true,  true);  WS1P(true,  true, true,  true);
  WS1P(false, false, false, false); WS1P(false, true, false, false);
  WS1P(false, false, true,  false); WS1P(false, true, true,  false);
#undef WS1P
#define WS1B(HG, D, AR, PF) if ((e = ensure_smem((const void*)tc2_wf90_seam1_pad_b7alg_b1<HG, D, AR, PF>, s1b_pad90::SMEM, s, true)) != cudaSuccess) return (int)e
  WS1B(false, false, true, false); WS1B(false, false, true, true);
  WS1B(false, true,  true, false); WS1B(false, true,  true, true);
  WS1B(true,  false, true, false); WS1B(true,  false, true, true);
  WS1B(true,  true,  true, false); WS1B(true,  true,  true, true);
#undef WS1B
  if ((e = ensure_smem((const void*)tc2_wf90_b1_recomp_2wg_2cta<false>, s1b_pad90::SMEM, s, true)) != cudaSuccess) return (int)e;
  if ((e = ensure_smem((const void*)tc2_wf90_b1_recomp_2wg_2cta<true>,  s1b_pad90::SMEM, s, true)) != cudaSuccess) return (int)e;
  if ((e = ensure_smem((const void*)tc2_wf90_b7alg_pad_2wg<true,  true>,  s1b_pad90::SMEM, s, true)) != cudaSuccess) return (int)e;
  if ((e = ensure_smem((const void*)tc2_wf90_b7alg_pad_2wg<true,  false>, s1b_pad90::SMEM, s, true)) != cudaSuccess) return (int)e;
  if ((e = ensure_smem((const void*)tc2_wf90_b7alg_pad_2wg<false, false>, s1b_pad90::SMEM, s, true)) != cudaSuccess) return (int)e;
  {
    using namespace tc2_wf90_tm_c4;
    if ((e = ensure_smem((const void*)tm_v5_k1_3cta_np, k1_v5::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_k3_2wg_2cta<true,  false, true,  false>, k3_v5_2cta::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_k3_2wg_2cta<true,  true,  true,  false>, k3_v5_2cta::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_k3_2wg_2cta<true,  false, false, true>,  k3_v5_2cta::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_k3_2wg_2cta<true,  true,  false, true>,  k3_v5_2cta::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_k3_2wg_2cta<false, false, true,  false>, k3_v5_2cta::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_k3_2wg_2cta<false, true,  true,  false>, k3_v5_2cta::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_k3_2wg_2cta<false, false, false, true>,  k3_v5_2cta::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_k3_2wg_2cta<false, true,  false, true>,  k3_v5_2cta::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_k3_2wg_3cta<true,  false, true,  false>, k3_v5::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_k3_2wg_3cta<true,  true,  true,  false>, k3_v5::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_k3_2wg_3cta<false, false, true,  false>, k3_v5::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_k3_2wg_3cta<false, true,  true,  false>, k3_v5::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_b1_cached_2wg_2cta<false>, k3_v5::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_v5_b1_cached_2wg_2cta<true>,  k3_v5::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr192<0,0,false,true,0,0,true, false>, cr192c4::SMEM_FWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr192<0,0,false,true,0,0,false,false>, cr192c4::SMEM_FWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr192<1,1,false,true,1,1,true, false>, cr192c4::SMEM_FWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr192<1,1,false,true,1,1,false,false>, cr192c4::SMEM_FWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr192<0,1,true,true,1,1,true, false>,  cr192c4::SMEM_BWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr192<0,1,true,true,1,1,false,false>,  cr192c4::SMEM_BWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr192<0,0,true,false,0,1,true, false>, cr192c4::SMEM_BWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr192<0,0,true,false,0,1,false,false>, cr192c4::SMEM_BWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr208<0,0,false,true,0,0,true>,  cr208c4::SMEM_FWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr208<0,0,false,true,0,0,false>, cr208c4::SMEM_FWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr208<1,1,false,true,1,1,true>,  cr208c4::SMEM_FWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr208<1,1,false,true,1,1,false>, cr208c4::SMEM_FWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr208<0,1,true,true,1,1,true>,   cr208c4::SMEM_BWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr208<0,1,true,true,1,1,false>,  cr208c4::SMEM_BWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr208<0,0,true,false,0,1,true>,  cr208c4::SMEM_BWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_ctr208<0,0,true,false,0,1,false>, cr208c4::SMEM_BWD, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_contract128<0,0,false,true>,  ct128c4::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_contract128<0,0,false,false>, ct128c4::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_contract128<1,1,false,true>,  ct128c4::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_contract128<1,1,false,false>, ct128c4::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_contract128<0,1,true,true>,   ct128c4::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_contract128<0,1,true,false>,  ct128c4::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_contract128<1,1,true,true>,   ct128c4::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_contract128<1,1,true,false>,  ct128c4::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_contract128<0,0,true,true>,   ct128c4::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_contract128<0,0,true,false>,  ct128c4::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_b7alg_bm64_1wg_hp<true, false, false>, b7_bm64::SMEM, s, true)) != cudaSuccess) return (int)e;
    if ((e = ensure_smem((const void*)tm_c4_b7alg_bm64_1wg_hp<true, false, true>,  b7_bm64::SMEM, s, true)) != cudaSuccess) return (int)e;
    (void)max_active_blocks(tm_c4_b7alg_bm64_1wg_hp<true, false, false>, b7_bm64::NTHR, b7_bm64::SMEM);
    (void)max_active_blocks(tm_c4_b7alg_bm64_1wg_hp<true, false, true>,  b7_bm64::NTHR, b7_bm64::SMEM);
  }
  return 0;
}

TC2_EXPORT int tc2_w5_fuse_sm90_seam1_k3_k1(
    const void* mask, const void* tri, const void* z_0,
    const void* wo_o, const void* wg_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* bo_bias_o, const void* bgo_bias_o,
    const void* keep_u8, const void* kr_ptr,
    void* z_mid_out,
    const void* w1_n, const void* gi_n, const void* bi_n,
    const void* bg_bias_n, const void* bp_bias_n,
    void* planes_out,
    int L, int Ls, float eps_in_o, float eps_out_o, float eps_in_n, int add_res, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (int vr = validate_seam1_sm90(
          mask, tri, z_0, wo_o, wg_o, gi_o, bi_o, go_o, bo_ln_o, bo_bias_o, bgo_bias_o,
          keep_u8, kr_ptr, z_mid_out, w1_n, gi_n, bi_n, bg_bias_n, bp_bias_n, planes_out,
          L, Ls, add_res, false);
      vr != 0) {
    return vr;
  }

  const int T = L * L;
  const uint64_t t64 = static_cast<uint64_t>(T);
  const long Ts = static_cast<long>(L) * static_cast<long>(Ls);
  CUtensorMap tm_wo{}, tm_wg{}, tm_z{}, tm_zmid{}, tm_w1{};
  const bool wz = (z_mid_out != nullptr);
  if (!make_map<2>(&tm_wo, wo_o, {128ULL, 128ULL}, {256ULL}, {64, 128}, "wf90_wo") ||
      !make_map<2>(&tm_wg, wg_o, {128ULL, 128ULL}, {256ULL}, {64, 128}, "wf90_wg") ||
      !make_map<2>(&tm_z, z_0, {128ULL, t64}, {256ULL}, {64, 64}, "wf90_z") ||
      (wz && !make_map<2>(&tm_zmid, z_mid_out, {128ULL, t64}, {256ULL}, {64, 64}, "wf90_zmid")) ||
      !make_map<2>(&tm_w1, w1_n, {128ULL, 512ULL}, {256ULL}, {64, 64}, "wf90_w1")) {
    return -5;
  }

  int dev = 0;
  cudaGetDevice(&dev);
  const int sms = sm_count(dev);
  const int nchunks = (T + s1_90::BT - 1) / s1_90::BT;
  const int grid = std::min(nchunks, sms * 2);
  const FastDiv fdL = FastDiv::make(L);
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const bool dr = (keep_u8 != nullptr);
  const bool ar = (add_res != 0);

  auto run = [&](auto fn) -> int {
    cudaError_t e = ensure_smem((const void*)fn, s1_90::SMEM, s);
    if (e != cudaSuccess) return (int)e;
    fn<<<grid, s1_90::NTHR, s1_90::SMEM, s>>>(
        L, Ls, T, Ts, nchunks, eps_in_o, eps_out_o, eps_in_n, fdL,
        tm_wo, tm_wg, tm_z, wz ? tm_zmid : tm_z, tm_w1,
        static_cast<const bf*>(tri), static_cast<const bf*>(z_0), static_cast<const uint8_t*>(mask),
        static_cast<const float*>(gi_o), static_cast<const float*>(bi_o),
        static_cast<const float*>(go_o), static_cast<const float*>(bo_ln_o),
        static_cast<const float*>(bo_bias_o), static_cast<const float*>(bgo_bias_o),
        static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(kr_ptr),
        static_cast<const float*>(gi_n), static_cast<const float*>(bi_n),
        static_cast<const float*>(bg_bias_n), static_cast<const float*>(bp_bias_n),
        static_cast<bf*>(planes_out));
    return (int)cudaGetLastError();
  };
  if (ar && !wz) return dr ? run(tc2_wf90_seam1_k3_k1<true, true, false>) : run(tc2_wf90_seam1_k3_k1<true, false, false>);
  if (ar && wz)  return dr ? run(tc2_wf90_seam1_k3_k1<true, true, true>)  : run(tc2_wf90_seam1_k3_k1<true, false, true>);
  if (!ar && !wz) return dr ? run(tc2_wf90_seam1_k3_k1<false, true, false>) : run(tc2_wf90_seam1_k3_k1<false, false, false>);
  return -6;
}

TC2_EXPORT int tc2_w5_fuse_sm90_seam2_f3_pt(
    const void* o, const void* g, const void* wo, const void* bo_f32, const void* gb_f32,
    const void* res, const void* seq_mask, const void* keep_u8, const void* kr_ptr,
    void* z_ta_out,
    const void* ln_scale, const void* ln_offset,
    const void* w1, const void* b1, const void* w2, const void* b2,
    void* z_out, void* relu_mask_u32, void* tape_ln_stats_out,
    int L, int transposed, float eps, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (int vr = validate_seam2_sm90(
          o, g, wo, bo_f32, gb_f32, res, seq_mask, keep_u8, kr_ptr, z_ta_out,
          ln_scale, ln_offset, w1, b1, w2, b2, z_out, relu_mask_u32, tape_ln_stats_out, L);
      vr != 0) {
    return vr;
  }
  Seam2Sm90Params p{};
  p.o = static_cast<const bf*>(o); p.g = static_cast<const bf*>(g);
  p.wo = static_cast<const bf*>(wo);
  p.bo_f32 = static_cast<const float*>(bo_f32);
  p.gb_f32 = static_cast<const float*>(gb_f32);
  p.res = static_cast<const bf*>(res);
  p.seq_mask = static_cast<const uint8_t*>(seq_mask);
  p.keep_u8 = static_cast<const uint8_t*>(keep_u8);
  p.kr_ptr = static_cast<const float*>(kr_ptr);
  p.z_ta_out = static_cast<bf*>(z_ta_out);
  p.ln_scale = static_cast<const float*>(ln_scale);
  p.ln_offset = static_cast<const float*>(ln_offset);
  p.w1 = static_cast<const bf*>(w1); p.b1 = static_cast<const float*>(b1);
  p.w2 = static_cast<const bf*>(w2); p.b2 = static_cast<const float*>(b2);
  p.z_out = static_cast<bf*>(z_out);
  p.relu_mask_u32 = static_cast<uint32_t*>(relu_mask_u32);
  p.tape_ln_stats_out = static_cast<float*>(tape_ln_stats_out);
  p.T = static_cast<int64_t>(L) * static_cast<int64_t>(L);
  p.L = L; p.transposed = transposed ? 1 : 0; p.eps = eps; p.fdL = FastDiv::make(L);

  const unsigned grid = static_cast<unsigned>((p.T + 63) / 64);
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const bool dr = (keep_u8 != nullptr);
  const bool sm = (relu_mask_u32 != nullptr);
  const bool ws = (tape_ln_stats_out != nullptr);
  const bool wz = (z_ta_out != nullptr);
  auto run = [&](auto fn) -> int {
    cudaError_t e = ensure_smem((const void*)fn, kSeam2Sm90Smem, s);
    if (e != cudaSuccess) return (int)e;
    fn<<<grid, 128, kSeam2Sm90Smem, s>>>(p);
    return (int)cudaGetLastError();
  };
  if (!sm && !ws && !wz) return dr ? run(tc2_wf90_seam2_f3_pt<true, false, false, false>) : run(tc2_wf90_seam2_f3_pt<false, false, false, false>);
  if (sm && ws && wz)    return dr ? run(tc2_wf90_seam2_f3_pt<true, true, true, true>)   : run(tc2_wf90_seam2_f3_pt<false, true, true, true>);
  if (sm && ws && !wz)   return dr ? run(tc2_wf90_seam2_f3_pt<true, true, true, false>)  : run(tc2_wf90_seam2_f3_pt<false, true, true, false>);
  return -5;
}

TC2_EXPORT int tc2_w5_fuse_sm90_seam3_ptbwd_b3(
    const void* z_ta, const void* dz_out, const void* dz_in_prev,
    const void* relu_mask_u32, const void* pt_ln_scale,
    const void* pt_w1, const void* pt_w2, float pt_eps, int pt_add_res, int pt_add_dz,
    void* seed_out,
    const void* o, const void* g, const void* wo, const void* gb_f32,
    const void* seq_mask, const void* keep_u8, const void* kr_ptr,
    void* dov, void* dgv, void* delta,
    int L, int transposed, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (int vr = validate_seam3_sm90(
          z_ta, dz_out, dz_in_prev, relu_mask_u32, pt_ln_scale, pt_w1, pt_w2, pt_add_res, pt_add_dz,
          seed_out, o, g, wo, gb_f32, seq_mask, keep_u8, kr_ptr, dov, dgv, delta, L);
      vr != 0) {
    return vr;
  }
  Seam3Sm90Params p{};
  p.z_ta = static_cast<const bf*>(z_ta); p.dz_out = static_cast<const bf*>(dz_out);
  p.dz_in_prev = static_cast<const bf*>(dz_in_prev);
  p.relu_mask_u32 = static_cast<const uint32_t*>(relu_mask_u32);
  p.pt_ln_scale = static_cast<const float*>(pt_ln_scale);
  p.pt_w1 = static_cast<const bf*>(pt_w1); p.pt_w2 = static_cast<const bf*>(pt_w2);
  p.pt_eps = pt_eps; p.seed_out = static_cast<bf*>(seed_out);
  p.o = static_cast<const bf*>(o); p.g = static_cast<const bf*>(g);
  p.wo = static_cast<const bf*>(wo); p.gb_f32 = static_cast<const float*>(gb_f32);
  p.seq_mask = static_cast<const uint8_t*>(seq_mask);
  p.keep_u8 = static_cast<const uint8_t*>(keep_u8);
  p.kr_ptr = static_cast<const float*>(kr_ptr);
  p.dov = static_cast<bf*>(dov); p.dgv = static_cast<bf*>(dgv);
  p.delta = static_cast<float*>(delta);
  p.T = static_cast<int64_t>(L) * static_cast<int64_t>(L);
  p.L = L; p.transposed = transposed ? 1 : 0; p.fdL = FastDiv::make(L);
  p.delta_ld = L;

  const unsigned grid = static_cast<unsigned>((p.T + 63) / 64);
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const bool dr = (keep_u8 != nullptr);
  const bool ws = (seed_out != nullptr);
  const bool ad = (pt_add_dz != 0);
  auto run = [&](auto fn) -> int {
    cudaError_t e = ensure_smem((const void*)fn, kSeam3Sm90Smem, s);
    if (e != cudaSuccess) return (int)e;
    fn<<<grid, 128, kSeam3Sm90Smem, s>>>(p);
    return (int)cudaGetLastError();
  };
  if (ad) {
    if (!ws) return -6;
    return dr ? run(tc2_wf90_seam3_ptbwd_b3<true, true, true, true>) : run(tc2_wf90_seam3_ptbwd_b3<true, true, false, true>);
  }
  if (ws) return dr ? run(tc2_wf90_seam3_ptbwd_b3<true, false, true, true>)  : run(tc2_wf90_seam3_ptbwd_b3<true, false, false, true>);
  return dr ? run(tc2_wf90_seam3_ptbwd_b3<true, false, true, false>) : run(tc2_wf90_seam3_ptbwd_b3<true, false, false, false>);
}

// H100 v2 ALL-WEIGHTS-PINNED SEAM 1 (rec0 only: Wo+Wg+W1=192 KiB pinned in SMEM!)
TC2_EXPORT int tc2_w5_fuse_sm90_seam1_k3_k1_pin(
    const void* mask, const void* tri, const void* z_0,
    const void* wo_o, const void* wg_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* bo_bias_o, const void* bgo_bias_o,
    const void* keep_u8, const void* kr_ptr,
    const void* w1_n, const void* gi_n, const void* bi_n,
    const void* bg_bias_n, const void* bp_bias_n,
    void* planes_out,
    int L, int Ls, float eps_in_o, float eps_out_o, float eps_in_n, int add_res, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (int vr = validate_seam1_sm90(
          mask, tri, z_0, wo_o, wg_o, gi_o, bi_o, go_o, bo_ln_o, bo_bias_o, bgo_bias_o,
          keep_u8, kr_ptr, nullptr, w1_n, gi_n, bi_n, bg_bias_n, bp_bias_n, planes_out,
          L, Ls, add_res, true);
      vr != 0) {
    return vr;
  }
  const int T = L * L;
  const long Ts = static_cast<long>(L) * static_cast<long>(Ls);
  CUtensorMap tm_wo{}, tm_wg{}, tm_w1{};
  if (!make_map<2>(&tm_wo, wo_o, {128ULL, 128ULL}, {256ULL}, {64, 128}, "wf90p_wo") ||
      !make_map<2>(&tm_wg, wg_o, {128ULL, 128ULL}, {256ULL}, {64, 128}, "wf90p_wg") ||
      !make_map<2>(&tm_w1, w1_n, {128ULL, 512ULL}, {256ULL}, {64, 64}, "wf90p_w1")) return -5;
  int dev = 0; cudaGetDevice(&dev);
  const int nchunks = (T + s1_pin90::BT - 1) / s1_pin90::BT;
  const int grid = std::min(nchunks, sm_count(dev));
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const bool dr = (keep_u8 != nullptr);
  auto run = [&](auto fn) -> int {
    cudaError_t e = ensure_smem((const void*)fn, s1_pin90::SMEM, s);
    if (e != cudaSuccess) return (int)e;
    fn<<<grid, s1_pin90::NTHR, s1_pin90::SMEM, s>>>(
        L, Ls, T, Ts, nchunks, eps_in_o, eps_out_o, eps_in_n, FastDiv::make(L),
        tm_wo, tm_wg, tm_w1,
        static_cast<const bf*>(tri), static_cast<const bf*>(z_0), static_cast<const uint8_t*>(mask),
        static_cast<const float*>(gi_o), static_cast<const float*>(bi_o),
        static_cast<const float*>(go_o), static_cast<const float*>(bo_ln_o),
        static_cast<const float*>(bo_bias_o), static_cast<const float*>(bgo_bias_o),
        static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(kr_ptr),
        static_cast<const float*>(gi_n), static_cast<const float*>(bi_n),
        static_cast<const float*>(bg_bias_n), static_cast<const float*>(bp_bias_n),
        static_cast<bf*>(planes_out));
    return (int)cudaGetLastError();
  };
  return dr ? run(tc2_wf90_seam1_k3_k1_pin<true, true>) : run(tc2_wf90_seam1_k3_k1_pin<true, false>);
}

// H100 v2 BM=128 SEAM 2 (2 WGs sharing sW1/sW2/Wo, half L2 weight traffic!)
TC2_EXPORT int tc2_w5_fuse_sm90_seam2_f3_pt_bm128(
    const void* o, const void* g, const void* wo, const void* bo_f32, const void* gb_f32,
    const void* res, const void* seq_mask, const void* keep_u8, const void* kr_ptr,
    void* z_ta_out,
    const void* ln_scale, const void* ln_offset,
    const void* w1, const void* b1, const void* w2, const void* b2,
    void* z_out, void* relu_mask_u32, void* tape_ln_stats_out,
    int L, int transposed, float eps, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (int vr = validate_seam2_sm90(
          o, g, wo, bo_f32, gb_f32, res, seq_mask, keep_u8, kr_ptr, z_ta_out,
          ln_scale, ln_offset, w1, b1, w2, b2, z_out, relu_mask_u32, tape_ln_stats_out, L);
      vr != 0) {
    return vr;
  }
  Seam2Sm90Params p{};
  p.o = static_cast<const bf*>(o); p.g = static_cast<const bf*>(g); p.wo = static_cast<const bf*>(wo);
  p.bo_f32 = static_cast<const float*>(bo_f32); p.gb_f32 = static_cast<const float*>(gb_f32);
  p.res = static_cast<const bf*>(res); p.seq_mask = static_cast<const uint8_t*>(seq_mask);
  p.keep_u8 = static_cast<const uint8_t*>(keep_u8); p.kr_ptr = static_cast<const float*>(kr_ptr);
  p.z_ta_out = static_cast<bf*>(z_ta_out); p.ln_scale = static_cast<const float*>(ln_scale);
  p.ln_offset = static_cast<const float*>(ln_offset); p.w1 = static_cast<const bf*>(w1);
  p.b1 = static_cast<const float*>(b1); p.w2 = static_cast<const bf*>(w2); p.b2 = static_cast<const float*>(b2);
  p.z_out = static_cast<bf*>(z_out); p.relu_mask_u32 = static_cast<uint32_t*>(relu_mask_u32);
  p.tape_ln_stats_out = static_cast<float*>(tape_ln_stats_out);
  p.T = static_cast<int64_t>(L) * static_cast<int64_t>(L); p.L = L; p.transposed = transposed ? 1 : 0; p.eps = eps; p.fdL = FastDiv::make(L);
  const unsigned grid = static_cast<unsigned>((p.T + 127) / 128);
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const bool dr = (keep_u8 != nullptr), sm = (relu_mask_u32 != nullptr), ws = (tape_ln_stats_out != nullptr), wz = (z_ta_out != nullptr);
  auto run = [&](auto fn) -> int {
    cudaError_t e = ensure_smem((const void*)fn, kSeam2Bm128Sm90Smem, s);
    if (e != cudaSuccess) return (int)e;
    fn<<<grid, 256, kSeam2Bm128Sm90Smem, s>>>(p);
    return (int)cudaGetLastError();
  };
  if (!sm && !ws && !wz) return dr ? run(tc2_wf90_seam2_f3_pt_bm128<true, false, false, false>) : run(tc2_wf90_seam2_f3_pt_bm128<false, false, false, false>);
  if (sm && ws && wz)    return dr ? run(tc2_wf90_seam2_f3_pt_bm128<true, true, true, true>)    : run(tc2_wf90_seam2_f3_pt_bm128<false, true, true, true>);
  if (sm && ws && !wz)   return dr ? run(tc2_wf90_seam2_f3_pt_bm128<true, true, true, false>)   : run(tc2_wf90_seam2_f3_pt_bm128<false, true, true, false>);
  return -5;
}

// H100 v2 BM=128 SEAM 3 (2 WGs sharing sW1/sW2/Wo, half L2 weight traffic!)
TC2_EXPORT int tc2_w5_fuse_sm90_seam3_ptbwd_b3_bm128(
    const void* z_ta, const void* dz_out, const void* dz_in_prev,
    const void* relu_mask_u32, const void* pt_ln_scale,
    const void* pt_w1, const void* pt_w2, float pt_eps, int pt_add_res, int pt_add_dz,
    void* seed_out,
    const void* o, const void* g, const void* wo, const void* gb_f32,
    const void* seq_mask, const void* keep_u8, const void* kr_ptr,
    void* dov, void* dgv, void* delta,
    int L, int transposed, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (int vr = validate_seam3_sm90(
          z_ta, dz_out, dz_in_prev, relu_mask_u32, pt_ln_scale, pt_w1, pt_w2, pt_add_res, pt_add_dz,
          seed_out, o, g, wo, gb_f32, seq_mask, keep_u8, kr_ptr, dov, dgv, delta, L);
      vr != 0) {
    return vr;
  }
  Seam3Sm90Params p{};
  p.z_ta = static_cast<const bf*>(z_ta); p.dz_out = static_cast<const bf*>(dz_out); p.dz_in_prev = static_cast<const bf*>(dz_in_prev);
  p.relu_mask_u32 = static_cast<const uint32_t*>(relu_mask_u32); p.pt_ln_scale = static_cast<const float*>(pt_ln_scale);
  p.pt_w1 = static_cast<const bf*>(pt_w1); p.pt_w2 = static_cast<const bf*>(pt_w2); p.pt_eps = pt_eps;
  p.seed_out = static_cast<bf*>(seed_out); p.o = static_cast<const bf*>(o); p.g = static_cast<const bf*>(g);
  p.wo = static_cast<const bf*>(wo); p.gb_f32 = static_cast<const float*>(gb_f32); p.seq_mask = static_cast<const uint8_t*>(seq_mask);
  p.keep_u8 = static_cast<const uint8_t*>(keep_u8); p.kr_ptr = static_cast<const float*>(kr_ptr);
  p.dov = static_cast<bf*>(dov); p.dgv = static_cast<bf*>(dgv); p.delta = static_cast<float*>(delta);
  p.T = static_cast<int64_t>(L) * static_cast<int64_t>(L); p.L = L; p.transposed = transposed ? 1 : 0; p.fdL = FastDiv::make(L);
  p.delta_ld = L;
  const unsigned grid = static_cast<unsigned>((p.T + 127) / 128);
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const bool dr = (keep_u8 != nullptr), ws = (seed_out != nullptr), ad = (pt_add_dz != 0);
  auto run = [&](auto fn) -> int {
    cudaError_t e = ensure_smem((const void*)fn, kSeam3Bm128Sm90Smem, s);
    if (e != cudaSuccess) return (int)e;
    fn<<<grid, 256, kSeam3Bm128Sm90Smem, s>>>(p);
    return (int)cudaGetLastError();
  };
  if (ad) {
    if (!ws) return -6;
    return dr ? run(tc2_wf90_seam3_ptbwd_b3_bm128<true, true, true, true>) : run(tc2_wf90_seam3_ptbwd_b3_bm128<true, true, false, true>);
  }
  if (ws) return dr ? run(tc2_wf90_seam3_ptbwd_b3_bm128<true, false, true, true>)  : run(tc2_wf90_seam3_ptbwd_b3_bm128<true, false, false, true>);
  return dr ? run(tc2_wf90_seam3_ptbwd_b3_bm128<true, false, true, false>) : run(tc2_wf90_seam3_ptbwd_b3_bm128<true, false, false, false>);
}

// =============================================================================
// W9B-H4-SEAMS Exports: Seam3(delta_ld + odd-L), Seam1-Pad, Seam1-Bwd-Pad,
// B1-Recomp, B7-Alg-2WG, and full paired TM_out<->TM_in FWD/BWD drivers!
// =============================================================================
TC2_EXPORT int tc2_w5_fuse_sm90_seam3_ptbwd_b3_ld(
    const void* z_ta, const void* dz_out, const void* dz_in_prev,
    const void* relu_mask_u32, const void* pt_ln_scale,
    const void* pt_w1, const void* pt_w2, float pt_eps, int pt_add_res, int pt_add_dz,
    void* seed_out,
    const void* o, const void* g, const void* wo, const void* gb_f32,
    const void* seq_mask, const void* keep_u8, const void* kr_ptr,
    void* dov, void* dgv, void* delta,
    int L, int delta_ld, int transposed, int bm128, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (int vr = validate_seam3_sm90_ld(
          z_ta, dz_out, dz_in_prev, relu_mask_u32, pt_ln_scale, pt_w1, pt_w2, pt_add_res, pt_add_dz,
          seed_out, o, g, wo, gb_f32, seq_mask, keep_u8, kr_ptr, dov, dgv, delta, L, delta_ld, true);
      vr != 0) {
    return vr;
  }
  Seam3Sm90Params p{};
  p.z_ta = static_cast<const bf*>(z_ta); p.dz_out = static_cast<const bf*>(dz_out);
  p.dz_in_prev = static_cast<const bf*>(dz_in_prev);
  p.relu_mask_u32 = static_cast<const uint32_t*>(relu_mask_u32);
  p.pt_ln_scale = static_cast<const float*>(pt_ln_scale);
  p.pt_w1 = static_cast<const bf*>(pt_w1); p.pt_w2 = static_cast<const bf*>(pt_w2);
  p.pt_eps = pt_eps; p.seed_out = static_cast<bf*>(seed_out);
  p.o = static_cast<const bf*>(o); p.g = static_cast<const bf*>(g);
  p.wo = static_cast<const bf*>(wo); p.gb_f32 = static_cast<const float*>(gb_f32);
  p.seq_mask = static_cast<const uint8_t*>(seq_mask);
  p.keep_u8 = static_cast<const uint8_t*>(keep_u8); p.kr_ptr = static_cast<const float*>(kr_ptr);
  p.dov = static_cast<bf*>(dov); p.dgv = static_cast<bf*>(dgv); p.delta = static_cast<float*>(delta);
  p.T = static_cast<int64_t>(L) * static_cast<int64_t>(L);
  p.L = L; p.transposed = transposed ? 1 : 0; p.fdL = FastDiv::make(L);
  p.delta_ld = (delta_ld > 0) ? delta_ld : L;
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const bool dr = (keep_u8 != nullptr), ws = (seed_out != nullptr), ad = (pt_add_dz != 0);
  if (bm128) {
    const unsigned grid = static_cast<unsigned>((p.T + 127) / 128);
    auto run = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSeam3Bm128Sm90Smem, s);
      if (e != cudaSuccess) return (int)e;
      fn<<<grid, 256, kSeam3Bm128Sm90Smem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (ad) return ws ? (dr ? run(tc2_wf90_seam3_ptbwd_b3_bm128<true, true, true, true>) : run(tc2_wf90_seam3_ptbwd_b3_bm128<true, true, false, true>)) : -6;
    if (ws) return dr ? run(tc2_wf90_seam3_ptbwd_b3_bm128<true, false, true, true>)  : run(tc2_wf90_seam3_ptbwd_b3_bm128<true, false, false, true>);
    return dr ? run(tc2_wf90_seam3_ptbwd_b3_bm128<true, false, true, false>) : run(tc2_wf90_seam3_ptbwd_b3_bm128<true, false, false, false>);
  }
  const unsigned grid = static_cast<unsigned>((p.T + 63) / 64);
  auto run = [&](auto fn) -> int {
    cudaError_t e = ensure_smem((const void*)fn, kSeam3Sm90Smem, s);
    if (e != cudaSuccess) return (int)e;
    fn<<<grid, 128, kSeam3Sm90Smem, s>>>(p);
    return (int)cudaGetLastError();
  };
  if (ad) return ws ? (dr ? run(tc2_wf90_seam3_ptbwd_b3<true, true, true, true>) : run(tc2_wf90_seam3_ptbwd_b3<true, true, false, true>)) : -6;
  if (ws) return dr ? run(tc2_wf90_seam3_ptbwd_b3<true, false, true, true>)  : run(tc2_wf90_seam3_ptbwd_b3<true, false, false, true>);
  return dr ? run(tc2_wf90_seam3_ptbwd_b3<true, false, true, false>) : run(tc2_wf90_seam3_ptbwd_b3<true, false, false, false>);
}

TC2_EXPORT int tc2_w5_fuse_sm90_seam1_pad_k3_k1(
    const void* mask, const void* tri, const void* z_0,
    const void* wo_o, const void* wg_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* bo_bias_o, const void* bgo_bias_o,
    const void* keep_u8, const void* kr_ptr,
    void* z_mid_out, void* g_out_cache, void* y_proj_cache,
    const void* w1_n, const void* gi_n, const void* bi_n,
    const void* bg_bias_n, const void* bp_bias_n,
    void* planes_out,
    int L, int Ls, float eps_in_o, float eps_out_o, float eps_in_n, int add_res, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (int vr = validate_seam1_pad_sm90(
          tri, z_0, wo_o, wg_o, gi_o, bi_o, go_o, bo_ln_o, bo_bias_o, bgo_bias_o,
          keep_u8, kr_ptr, z_mid_out, g_out_cache, y_proj_cache,
          w1_n, gi_n, bi_n, bg_bias_n, bp_bias_n, planes_out, L, Ls, add_res);
      vr != 0) {
    return vr;
  }
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + s1_pad90::BT - 1) / s1_pad90::BT;
  const FastDiv fdLs = FastDiv::make(Ls);
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const bool ar = (add_res != 0), dr = (keep_u8 != nullptr);
  const bool wz = (z_mid_out != nullptr), wgp = (g_out_cache != nullptr);
  auto run = [&](auto fn) -> int {
    cudaError_t e = ensure_smem((const void*)fn, s1_pad90::SMEM, s);
    if (e != cudaSuccess) return (int)e;
    fn<<<nchunks_64, s1_pad90::NTHR, s1_pad90::SMEM, s>>>(
        L, Ls, Ts_i, nchunks_64, eps_in_o, eps_out_o, eps_in_n, fdLs,
        static_cast<const bf*>(tri), static_cast<const bf*>(z_0), static_cast<const uint8_t*>(mask),
        static_cast<const bf*>(wo_o), static_cast<const bf*>(wg_o),
        static_cast<const float*>(gi_o), static_cast<const float*>(bi_o),
        static_cast<const float*>(go_o), static_cast<const float*>(bo_ln_o),
        static_cast<const float*>(bo_bias_o), static_cast<const float*>(bgo_bias_o),
        static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(kr_ptr),
        static_cast<bf*>(z_mid_out), static_cast<bf*>(g_out_cache), static_cast<bf*>(y_proj_cache),
        static_cast<const bf*>(w1_n), static_cast<const float*>(gi_n), static_cast<const float*>(bi_n),
        static_cast<const float*>(bg_bias_n), static_cast<const float*>(bp_bias_n),
        static_cast<bf*>(planes_out));
    return (int)cudaGetLastError();
  };
  if (ar) {
    if (!wz && !wgp) return dr ? run(tc2_wf90_seam1_pad_k3_k1<true, true, false, false>) : run(tc2_wf90_seam1_pad_k3_k1<true, false, false, false>);
    if (wz  && !wgp) return dr ? run(tc2_wf90_seam1_pad_k3_k1<true, true, true,  false>) : run(tc2_wf90_seam1_pad_k3_k1<true, false, true,  false>);
    if (!wz && wgp)  return dr ? run(tc2_wf90_seam1_pad_k3_k1<true, true, false, true>)  : run(tc2_wf90_seam1_pad_k3_k1<true, false, false, true>);
    return dr ? run(tc2_wf90_seam1_pad_k3_k1<true, true, true, true>) : run(tc2_wf90_seam1_pad_k3_k1<true, false, true, true>);
  }
  if (wgp) return -6;
  if (!wz) return dr ? run(tc2_wf90_seam1_pad_k3_k1<false, true, false, false>) : run(tc2_wf90_seam1_pad_k3_k1<false, false, false, false>);
  return dr ? run(tc2_wf90_seam1_pad_k3_k1<false, true, true, false>) : run(tc2_wf90_seam1_pad_k3_k1<false, false, true, false>);
}

TC2_EXPORT int tc2_w5_fuse_sm90_seam1_pad_b7alg_b1(
    const void* mask,
    const void* z2_in, const void* dxg_in, const void* dl_in, const void* dr_in,
    const void* planes_in, const void* dy_in,
    const void* w1_in, const void* gi_i, const void* bi_i, const void* bg_bias_i,
    const void* z1_in, const void* tri_out,
    const void* g_out_cache, const void* y_proj_cache,
    const void* wo_o, const void* wgo_o,
    const void* gi_o, const void* bi_o, const void* go_o, const void* bo_ln_o,
    const void* bo_bias_o, const void* bgo_bias_o,
    const void* keep0_u8, const void* kr_ptr,
    void* dz_mid_out, void* dt_out, void* dxg_out,
    int L, int Ls, float eps_in_i, float eps_in_o, float eps_out_o,
    int add_res, int preserve_fp32_res, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (int vr = validate_seam1_bwd_pad_sm90(
          z2_in, dxg_in, dl_in, dr_in, planes_in, dy_in, w1_in, gi_i, bi_i,
          z1_in, tri_out, g_out_cache, y_proj_cache, wo_o, wgo_o, gi_o, bi_o, go_o, bo_ln_o,
          keep0_u8, kr_ptr, dz_mid_out, dt_out, dxg_out, L, Ls, add_res);
      vr != 0) {
    return vr;
  }
  if (!is_aligned(bg_bias_i, 16) || !is_aligned(bo_bias_o, 16) || !is_aligned(bgo_bias_o, 16)) return -4;
  if (!add_res) return -6;
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + s1b_pad90::BT - 1) / s1b_pad90::BT;
  const FastDiv fdLs = FastDiv::make(Ls);
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const bool hgp = (g_out_cache != nullptr), dr = (keep0_u8 != nullptr), pf = (preserve_fp32_res != 0);
  auto run = [&](auto fn) -> int {
    cudaError_t e = ensure_smem((const void*)fn, s1b_pad90::SMEM, s);
    if (e != cudaSuccess) return (int)e;
    fn<<<nchunks_64, s1b_pad90::NTHR, s1b_pad90::SMEM, s>>>(
        L, Ls, Ts_i, nchunks_64, eps_in_i, eps_in_o, eps_out_o, fdLs,
        static_cast<const bf*>(z2_in), static_cast<const bf*>(dxg_in),
        static_cast<const bf*>(dl_in), static_cast<const bf*>(dr_in),
        static_cast<const bf*>(planes_in), static_cast<const bf*>(dy_in),
        static_cast<const uint8_t*>(mask), static_cast<const bf*>(w1_in),
        static_cast<const float*>(gi_i), static_cast<const float*>(bi_i),
        static_cast<const float*>(bg_bias_i),
        static_cast<const bf*>(z1_in), static_cast<const bf*>(tri_out),
        static_cast<const bf*>(g_out_cache), static_cast<const bf*>(y_proj_cache),
        static_cast<const bf*>(wo_o), static_cast<const bf*>(wgo_o),
        static_cast<const float*>(gi_o), static_cast<const float*>(bi_o),
        static_cast<const float*>(go_o), static_cast<const float*>(bo_ln_o),
        static_cast<const float*>(bo_bias_o), static_cast<const float*>(bgo_bias_o),
        static_cast<const uint8_t*>(keep0_u8), static_cast<const float*>(kr_ptr),
        static_cast<bf*>(dz_mid_out), static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out));
    return (int)cudaGetLastError();
  };
  if (hgp) {
    if (dr) return pf ? run(tc2_wf90_seam1_pad_b7alg_b1<true, true, true, true>)  : run(tc2_wf90_seam1_pad_b7alg_b1<true, true, true, false>);
    return pf ? run(tc2_wf90_seam1_pad_b7alg_b1<true, false, true, true>) : run(tc2_wf90_seam1_pad_b7alg_b1<true, false, true, false>);
  }
  if (dr) return pf ? run(tc2_wf90_seam1_pad_b7alg_b1<false, true, true, true>)  : run(tc2_wf90_seam1_pad_b7alg_b1<false, true, true, false>);
  return pf ? run(tc2_wf90_seam1_pad_b7alg_b1<false, false, true, true>) : run(tc2_wf90_seam1_pad_b7alg_b1<false, false, true, false>);
}

TC2_EXPORT int tc2_w5_fuse_sm90_b1_recomp(
    const void* mask, const void* z_in, const void* tri, const void* dy,
    const void* wo, const void* wgo,
    const void* gi, const void* bi, const void* go, const void* bo_ln,
    const void* bo_bias, const void* bgo_bias,
    const void* keep_u8, const void* kr_ptr,
    void* dt_out, void* dxg_out,
    int L, int Ls, float eps_in, float eps_out, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (L < 64 || L > 2048 || Ls < round_up_8_i(L) || Ls > 2048 || (Ls % 8) != 0) return -1;
  if (!z_in || !tri || !dy || !wo || !wgo || !gi || !bi || !go || !bo_ln || !dt_out || !dxg_out) return -2;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return -3;
  if (!is_aligned(z_in, 16) || !is_aligned(tri, 16) || !is_aligned(dy, 16) ||
      !is_aligned(wo, 16) || !is_aligned(wgo, 16) || !is_aligned(gi, 16) ||
      !is_aligned(bi, 16) || !is_aligned(go, 16) || !is_aligned(bo_ln, 16) ||
      !is_aligned(bo_bias, 16) || !is_aligned(bgo_bias, 16) ||
      !is_aligned(dt_out, 16) || !is_aligned(dxg_out, 16) ||
      !is_aligned(kr_ptr, 4) || !is_aligned(keep_u8, 2)) {
    return -4;
  }
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + s1b_pad90::BT - 1) / s1b_pad90::BT;
  const FastDiv fdLs = FastDiv::make(Ls);
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  auto fn = (keep_u8 != nullptr) ? tc2_wf90_b1_recomp_2wg_2cta<true> : tc2_wf90_b1_recomp_2wg_2cta<false>;
  cudaError_t e = ensure_smem((const void*)fn, s1b_pad90::SMEM, s);
  if (e != cudaSuccess) return (int)e;
  fn<<<nchunks_64, s1b_pad90::NTHR, s1b_pad90::SMEM, s>>>(
      L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs,
      static_cast<const bf*>(z_in), static_cast<const bf*>(tri), static_cast<const bf*>(dy),
      static_cast<const uint8_t*>(mask), static_cast<const bf*>(wo), static_cast<const bf*>(wgo),
      static_cast<const float*>(gi), static_cast<const float*>(bi),
      static_cast<const float*>(go), static_cast<const float*>(bo_ln),
      static_cast<const float*>(bo_bias), static_cast<const float*>(bgo_bias),
      static_cast<const uint8_t*>(keep_u8), static_cast<const float*>(kr_ptr),
      static_cast<bf*>(dt_out), static_cast<bf*>(dxg_out));
  return (int)cudaGetLastError();
}

TC2_EXPORT int tc2_w5_fuse_sm90_b7alg_2wg(
    const void* mask, const void* z_in, const void* dxg_in,
    const void* dl_in, const void* dr_in, const void* planes_in, const void* dy_in,
    const void* w1_in, const void* gi_in, const void* bi_in, const void* bg_bias_in,
    void* dx_out,
    int L, int Ls, float eps_in, int add_res, int preserve_fp32_res, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (L < 64 || L > 2048 || Ls < round_up_8_i(L) || Ls > 2048 || (Ls % 8) != 0) return -1;
  if (!z_in || !dxg_in || !dl_in || !dr_in || !planes_in || !w1_in || !gi_in || !bi_in || !dx_out) return -2;
  if (add_res && !dy_in) return -2;
  if (!is_aligned(z_in, 16) || !is_aligned(dxg_in, 16) || !is_aligned(dl_in, 16) ||
      !is_aligned(dr_in, 16) || !is_aligned(planes_in, 16) || !is_aligned(dy_in, 16) ||
      !is_aligned(w1_in, 16) || !is_aligned(gi_in, 16) || !is_aligned(bi_in, 16) ||
      !is_aligned(bg_bias_in, 16) || !is_aligned(dx_out, 16)) {
    return -4;
  }
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + s1b_pad90::BT - 1) / s1b_pad90::BT;
  const FastDiv fdLs = FastDiv::make(Ls);
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  auto fn = add_res
      ? (preserve_fp32_res ? tc2_wf90_b7alg_pad_2wg<true, true> : tc2_wf90_b7alg_pad_2wg<true, false>)
      : tc2_wf90_b7alg_pad_2wg<false, false>;
  cudaError_t e = ensure_smem((const void*)fn, s1b_pad90::SMEM, s);
  if (e != cudaSuccess) return (int)e;
  fn<<<nchunks_64, s1b_pad90::NTHR, s1b_pad90::SMEM, s>>>(
      L, Ls, Ts_i, nchunks_64, eps_in, fdLs,
      static_cast<const bf*>(z_in), static_cast<const bf*>(dxg_in),
      static_cast<const bf*>(dl_in), static_cast<const bf*>(dr_in),
      static_cast<const bf*>(planes_in), static_cast<const bf*>(dy_in),
      static_cast<const uint8_t*>(mask), static_cast<const bf*>(w1_in),
      static_cast<const float*>(gi_in), static_cast<const float*>(bi_in),
      static_cast<const float*>(bg_bias_in), static_cast<bf*>(dx_out));
  return (int)cudaGetLastError();
}

// Full paired Hopper TriMul FWD: TM_out(K1+K2) -> Seam1_pad(K3_out -> K1_in) -> TM_in(K2+K3).
// When rec0: pass planes_out_buf == planes_in_buf, tri_out_buf == tri_in_buf (0 extra scratch!),
//            g_out_c0..y_proj_c1 = nullptr.
// When need_tm_replay: pass z2_write = nullptr, z2_read = saved z2!
static inline int sm90_tm_pair_s1_fwd_impl(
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
    int L, int Ls, int Ls_ab_req, float eps_in, float eps_out, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (L < 128 || L > 2048 || Ls < round_up_8_i(L) || Ls > 2048 || (Ls % 8) != 0) return -1;
  const bool save_gp = (g_out_c0 && y_proj_c0 && g_out_c1 && y_proj_c1);
  if (!save_gp && (g_out_c0 || y_proj_c0 || g_out_c1 || y_proj_c1)) return -3;
  if (!z1 || (save_gp && !z3) || !planes_o || !tri_o || !planes_i || !tri_i ||
      !w1_o || !wo_o || !wgo_o || !gi_o || !bi_o || !go_o || !bo_ln_o ||
      !w1_i || !wo_i || !wgo_i || !gi_i || !bi_i || !go_i || !bo_ln_i) return -2;
  if (!z2_write && !z2_read) return -2;
  if ((keep0 != nullptr || keep1 != nullptr) && kr_ptr == nullptr) return -3;
  if (!is_aligned(z1, 16) || !is_aligned(z2_write, 16) || !is_aligned(z2_read, 16) ||
      !is_aligned(z3, 16) || !is_aligned(planes_o, 16) || !is_aligned(tri_o, 16) ||
      !is_aligned(planes_i, 16) || !is_aligned(tri_i, 16) ||
      !is_aligned(g_out_c0, 16) || !is_aligned(y_proj_c0, 16) ||
      !is_aligned(g_out_c1, 16) || !is_aligned(y_proj_c1, 16) ||
      !is_aligned(w1_o, 16) || !is_aligned(wo_o, 16) || !is_aligned(wgo_o, 16) ||
      !is_aligned(bg_o, 16) || !is_aligned(bp_o, 16) || !is_aligned(bo_o, 16) || !is_aligned(bgo_o, 16) ||
      !is_aligned(gi_o, 16) || !is_aligned(bi_o, 16) || !is_aligned(go_o, 16) || !is_aligned(bo_ln_o, 16) ||
      !is_aligned(w1_i, 16) || !is_aligned(wo_i, 16) || !is_aligned(wgo_i, 16) ||
      !is_aligned(bg_i, 16) || !is_aligned(bp_i, 16) || !is_aligned(bo_i, 16) || !is_aligned(bgo_i, 16) ||
      !is_aligned(gi_i, 16) || !is_aligned(bi_i, 16) || !is_aligned(go_i, 16) || !is_aligned(bo_ln_i, 16) ||
      !is_aligned(kr_ptr, 4) || !is_aligned(keep0, 2) || !is_aligned(keep1, 2)) {
    return -4;
  }
  const void* z2_eff = z2_read ? z2_read : z2_write;
  const float* kr0 = keep0 ? static_cast<const float*>(kr_ptr) : nullptr;
  const float* kr1 = keep1 ? static_cast<const float*>(kr_ptr) : nullptr;
  const int Ts_i = L * Ls;
  const int nchunks_128 = (Ts_i + 127) / 128;
  const int nchunks_64 = (Ts_i + 63) / 64;
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const auto fdLs_c4 = tc2_wf90_tm_c4::FastDiv::make(Ls);

  const bool tm_persist_on = env_tm_persist_on();
  if (!validate_ab_pitch_req_i(L, Ls, Ls_ab_req, tm_persist_on)) return -1;
  const int Ls_ab = Ls_ab_req;
  const bool use_ab = (Ls_ab != Ls);
  // 1) TM_out K1 + K2
  if (use_ab) {
    if (tc2_sm90_tm_persist_k1_ab(
            L, Ls, Ls_ab, eps_in, z1, mask, w1_o, gi_o, bi_o, bg_o, bp_o, planes_o, stream_v) != 0) {
      return -6;
    }
  } else if (tm_persist_on && tc2_sm90_tm_persist_k1 != nullptr && L >= 192) {
    if (tc2_sm90_tm_persist_k1(
            L, Ls, eps_in, z1, mask, w1_o, gi_o, bi_o, bg_o, bp_o, planes_o, stream_v) != 0) {
      return -6;
    }
  } else {
    tc2_wf90_tm_c4::tm_v5_k1_3cta_np<<<nchunks_128, tc2_wf90_tm_c4::k1_v5::NTHR, tc2_wf90_tm_c4::k1_v5::SMEM, s>>>(
        L, Ls, Ts_i, nchunks_128, eps_in, fdLs_c4,
        static_cast<const bf*>(z1), static_cast<const uint8_t*>(mask),
        static_cast<const float*>(gi_o), static_cast<const float*>(bi_o),
        static_cast<const bf*>(w1_o), static_cast<const float*>(bg_o), static_cast<const float*>(bp_o),
        static_cast<bf*>(planes_o));
    if (cudaGetLastError() != cudaSuccess) return -6;
  }
  if (int rc = wf90_launch_ctr_fwd(L, Ls, 1, static_cast<const bf*>(planes_o), static_cast<bf*>(tri_o), s, static_cast<const uint8_t*>(mask), Ls_ab); rc != 0) return rc;

  // 2) Stage 2: bypass Seam1-Pad into separate V3 K3 -> V3 K1 when L >= TC2_TRUNK_SM90_S1_FWD_MIN_L
  //    (default 257; replay with !save_gp && z2_write == nullptr skips K3 completely since z2_read is on tape!).
  const bool bypass_s1_fwd =
      tm_persist_on && env_s1_bypass_v3_on() && L >= env_s1_fwd_min_l() &&
      tc2_sm90_tm_persist_k1 != nullptr && tc2_sm90_tm_persist_k3 != nullptr &&
      (z2_write != nullptr || (!save_gp && z2_read != nullptr));
  if (use_ab && !bypass_s1_fwd) return -6;
  if (bypass_s1_fwd) {
    const uint64_t z_b = static_cast<uint64_t>(L) * static_cast<uint64_t>(L) * static_cast<uint64_t>(kC) * 2ULL;
    const uint64_t pl_b = 256ULL * static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls_ab) * 2ULL;
    if (z2_write == nullptr && ranges_overlap(planes_i, pl_b, z2_read, z_b)) {
      return -7;
    }
    if (int vr = validate_seam1_pad_sm90(
            tri_o, z1, wo_o, wgo_o, gi_o, bi_o, go_o, bo_ln_o, bo_o, bgo_o,
            keep0, kr0, z2_write, g_out_c0, y_proj_c0,
            w1_i, gi_i, bi_i, bg_i, bp_i, planes_i, L, Ls, /*add_res=*/1, Ls_ab);
        vr != 0) {
      return vr;
    }
    if (z2_write != nullptr) {
      if (tc2_sm90_tm_persist_k3(
              L, Ls, eps_in, eps_out, /*add_res=*/1, save_gp ? 1 : 0,
              tri_o, z1, mask, wo_o, wgo_o, gi_o, bi_o, go_o, bo_ln_o,
              bo_o, bgo_o, keep0, kr0,
              save_gp ? g_out_c0 : nullptr, save_gp ? y_proj_c0 : nullptr,
              z2_write, stream_v) != 0) {
        return -6;
      }
    }
    if (use_ab) {
      if (tc2_sm90_tm_persist_k1_ab(
              L, Ls, Ls_ab, eps_in, z2_write ? z2_write : z2_read, mask,
              w1_i, gi_i, bi_i, bg_i, bp_i, planes_i, stream_v) != 0) {
        return -6;
      }
    } else if (tc2_sm90_tm_persist_k1(
            L, Ls, eps_in, z2_write ? z2_write : z2_read, mask,
            w1_i, gi_i, bi_i, bg_i, bp_i, planes_i, stream_v) != 0) {
      return -6;
    }
  } else if (int rc = tc2_w5_fuse_sm90_seam1_pad_k3_k1(
          mask, tri_o, z1, wo_o, wgo_o, gi_o, bi_o, go_o, bo_ln_o, bo_o, bgo_o,
          keep0, kr0, z2_write, g_out_c0, y_proj_c0,
          w1_i, gi_i, bi_i, bg_i, bp_i, planes_i,
          L, Ls, eps_in, eps_out, eps_in, /*add_res=*/1, stream_v);
      rc != 0) {
    return rc;
  }

  // 3) TM_in K2 + K3 (dead z_sink replay short-circuit: skip K3 completely when !save_gp && z3 == nullptr!)
  if (int rc = wf90_launch_ctr_fwd(L, Ls, 0, static_cast<const bf*>(planes_i), static_cast<bf*>(tri_i), s, static_cast<const uint8_t*>(mask), Ls_ab); rc != 0) return rc;
  if (!save_gp && z3 == nullptr) {
    return 0;
  }
  const bool has_drop1 = (keep1 != nullptr);
  static const bool s1_k3_2cta = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_SM90_S1_K3_2CTA");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  if (tm_persist_on && tc2_sm90_tm_persist_k3 != nullptr && (save_gp || !s1_k3_2cta)) {
    if (tc2_sm90_tm_persist_k3(
            L, Ls, eps_in, eps_out, /*add_res=*/1, save_gp ? 1 : 0,
            tri_i, z2_eff, mask, wo_i, wgo_i, gi_i, bi_i, go_i, bo_ln_i,
            bo_i, bgo_i, keep1, kr1,
            save_gp ? g_out_c1 : nullptr, save_gp ? y_proj_c1 : nullptr, z3, stream_v) != 0) {
      return -6;
    }
    return 0;
  }
  if (save_gp) {
    auto fn = has_drop1
        ? tc2_wf90_tm_c4::tm_v5_k3_2wg_2cta<true, true, false, true>
        : tc2_wf90_tm_c4::tm_v5_k3_2wg_2cta<true, false, false, true>;
    fn<<<nchunks_64, tc2_wf90_tm_c4::k3_v5::NTHR, tc2_wf90_tm_c4::k3_v5_2cta::SMEM, s>>>(
        L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs_c4,
        static_cast<const bf*>(tri_i), static_cast<const bf*>(z2_eff), static_cast<const uint8_t*>(mask),
        static_cast<const bf*>(wo_i), static_cast<const bf*>(wgo_i),
        static_cast<const float*>(gi_i), static_cast<const float*>(bi_i),
        static_cast<const float*>(go_i), static_cast<const float*>(bo_ln_i),
        static_cast<const float*>(bo_i), static_cast<const float*>(bgo_i),
        static_cast<const uint8_t*>(keep1), kr1,
        static_cast<bf*>(g_out_c1), static_cast<bf*>(y_proj_c1), static_cast<bf*>(z3));
  } else if (s1_k3_2cta) {
    auto fn = has_drop1
        ? tc2_wf90_tm_c4::tm_v5_k3_2wg_2cta<true, true, true, false>
        : tc2_wf90_tm_c4::tm_v5_k3_2wg_2cta<true, false, true, false>;
    fn<<<nchunks_64, tc2_wf90_tm_c4::k3_v5::NTHR, tc2_wf90_tm_c4::k3_v5_2cta::SMEM, s>>>(
        L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs_c4,
        static_cast<const bf*>(tri_i), static_cast<const bf*>(z2_eff), static_cast<const uint8_t*>(mask),
        static_cast<const bf*>(wo_i), static_cast<const bf*>(wgo_i),
        static_cast<const float*>(gi_i), static_cast<const float*>(bi_i),
        static_cast<const float*>(go_i), static_cast<const float*>(bo_ln_i),
        static_cast<const float*>(bo_i), static_cast<const float*>(bgo_i),
        static_cast<const uint8_t*>(keep1), kr1,
        nullptr, nullptr, static_cast<bf*>(z3));
  } else {
    auto fn = has_drop1
        ? tc2_wf90_tm_c4::tm_v5_k3_2wg_3cta<true, true, true, false>
        : tc2_wf90_tm_c4::tm_v5_k3_2wg_3cta<true, false, true, false>;
    fn<<<nchunks_64, tc2_wf90_tm_c4::k3_v5::NTHR, tc2_wf90_tm_c4::k3_v5::SMEM, s>>>(
        L, Ls, Ts_i, nchunks_64, eps_in, eps_out, fdLs_c4,
        static_cast<const bf*>(tri_i), static_cast<const bf*>(z2_eff), static_cast<const uint8_t*>(mask),
        static_cast<const bf*>(wo_i), static_cast<const bf*>(wgo_i),
        static_cast<const float*>(gi_i), static_cast<const float*>(bi_i),
        static_cast<const float*>(go_i), static_cast<const float*>(bo_ln_i),
        static_cast<const float*>(bo_i), static_cast<const float*>(bgo_i),
        static_cast<const uint8_t*>(keep1), kr1,
        nullptr, nullptr, static_cast<bf*>(z3));
  }
  return static_cast<int>(cudaGetLastError());
}

TC2_EXPORT int tc2_w5_fuse_sm90_tm_pair_s1_fwd(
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
    int L, int Ls, float eps_in, float eps_out, void* stream_v) {
  return sm90_tm_pair_s1_fwd_impl(
      mask, z1, z2_write, z2_read, z3,
      w1_o, wo_o, wgo_o, bg_o, bp_o, bo_o, bgo_o, gi_o, bi_o, go_o, bo_ln_o,
      w1_i, wo_i, wgo_i, bg_i, bp_i, bo_i, bgo_i, gi_i, bi_i, go_i, bo_ln_i,
      keep0, keep1, kr_ptr, planes_o, tri_o, g_out_c0, y_proj_c0,
      planes_i, tri_i, g_out_c1, y_proj_c1,
      L, Ls, Ls, eps_in, eps_out, stream_v);
}

TC2_EXPORT int tc2_w5_fuse_sm90_tm_pair_s1_fwd_ab(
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
    int L, int Ls, int Ls_ab, float eps_in, float eps_out, void* stream_v) {
  return sm90_tm_pair_s1_fwd_impl(
      mask, z1, z2_write, z2_read, z3,
      w1_o, wo_o, wgo_o, bg_o, bp_o, bo_o, bgo_o, gi_o, bi_o, go_o, bo_ln_o,
      w1_i, wo_i, wgo_i, bg_i, bp_i, bo_i, bgo_i, gi_i, bi_i, go_i, bo_ln_i,
      keep0, keep1, kr_ptr, planes_o, tri_o, g_out_c0, y_proj_c0,
      planes_i, tri_i, g_out_c1, y_proj_c1,
      L, Ls, Ls_ab, eps_in, eps_out, stream_v);
}

// Full paired Hopper TriMul BWD: TM_in(B1+B2) -> Seam1_bwd_pad(B7_alg_in -> B1_out) -> TM_out(B2+B7_alg).
// Works BOTH with HAS_GP=true (g_out_c*/y_proj_c* cached) AND HAS_GP=false (0 extra VRAM!).
static inline int sm90_tm_pair_s1_bwd_impl(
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
    int L, int Ls, int Ls_ab_req, float eps_in, float eps_out, int preserve_fp32_res, void* stream_v) {
  using namespace tc2_w5_fuse_sm90;
  if (L < 128 || L > 2048 || Ls < round_up_8_i(L) || Ls > 2048 || (Ls % 8) != 0) return -1;
  if (!z1 || !z2 || !dy_in || !dz_mid_ws || !dz1_out || !planes_o || !tri_o || !planes_i || !tri_i ||
      !dxg_ws || !dt_ws || !dl_ws || !dr_ws ||
      !w1_o || !wo_o || !wgo_o || !gi_o || !bi_o || !go_o || !bo_ln_o ||
      !w1_i || !wo_i || !wgo_i || !gi_i || !bi_i || !go_i || !bo_ln_i) return -2;
  if ((keep0 != nullptr || keep1 != nullptr) && kr_ptr == nullptr) return -3;
  const bool has_gp = (g_out_c0 && y_proj_c0 && g_out_c1 && y_proj_c1);
  if (!has_gp && (g_out_c0 || y_proj_c0 || g_out_c1 || y_proj_c1)) return -3;
  if (!is_aligned(z1, 16) || !is_aligned(z2, 16) || !is_aligned(dy_in, 16) ||
      !is_aligned(dz_mid_ws, 16) || !is_aligned(dz1_out, 16) ||
      !is_aligned(planes_o, 16) || !is_aligned(tri_o, 16) ||
      !is_aligned(planes_i, 16) || !is_aligned(tri_i, 16) ||
      !is_aligned(g_out_c0, 16) || !is_aligned(y_proj_c0, 16) ||
      !is_aligned(g_out_c1, 16) || !is_aligned(y_proj_c1, 16) ||
      !is_aligned(dxg_ws, 16) || !is_aligned(dt_ws, 16) || !is_aligned(dl_ws, 16) || !is_aligned(dr_ws, 16) ||
      !is_aligned(w1_o, 16) || !is_aligned(wo_o, 16) || !is_aligned(wgo_o, 16) ||
      !is_aligned(bg_o, 16) || !is_aligned(bo_o, 16) || !is_aligned(bgo_o, 16) ||
      !is_aligned(gi_o, 16) || !is_aligned(bi_o, 16) || !is_aligned(go_o, 16) || !is_aligned(bo_ln_o, 16) ||
      !is_aligned(w1_i, 16) || !is_aligned(wo_i, 16) || !is_aligned(wgo_i, 16) ||
      !is_aligned(bg_i, 16) || !is_aligned(bo_i, 16) || !is_aligned(bgo_i, 16) ||
      !is_aligned(gi_i, 16) || !is_aligned(bi_i, 16) || !is_aligned(go_i, 16) || !is_aligned(bo_ln_i, 16) ||
      !is_aligned(kr_ptr, 4) || !is_aligned(keep0, 2) || !is_aligned(keep1, 2)) {
    return -4;
  }
  const float* kr0 = keep0 ? static_cast<const float*>(kr_ptr) : nullptr;
  const float* kr1 = keep1 ? static_cast<const float*>(kr_ptr) : nullptr;
  const bool tm_persist_on = env_tm_persist_on();
  if (!validate_ab_pitch_req_i(L, Ls, Ls_ab_req, tm_persist_on)) return -1;
  const int Ls_ab = Ls_ab_req;
  const bool use_ab = (Ls_ab != Ls);
  // Validate stage-3 aliases/overlaps (including dt_ws vs dxg_ws) before B1/B2 run with __restrict__.
  if (int vr = validate_seam1_bwd_pad_sm90(
          z2, dxg_ws, dl_ws, dr_ws, planes_i, dy_in, w1_i, gi_i, bi_i,
          z1, tri_o, g_out_c0, y_proj_c0, wo_o, wgo_o, gi_o, bi_o, go_o, bo_ln_o,
          keep0, kr0, dz_mid_ws, dt_ws, dxg_ws, L, Ls, /*add_res=*/1, Ls_ab);
      vr != 0) {
    return vr;
  }
  const int Ts_i = L * Ls;
  const int nchunks_64 = (Ts_i + 63) / 64;
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const auto fdLs_c4 = tc2_wf90_tm_c4::FastDiv::make(Ls);

  // W16-3: Raise B7 persist default 209 -> 576 so L=244..500 route to faster 4-CTA c4_hp;
  // when independent A/B pitch-64 is active (e.g. L=500), B7 must use persist_b7_ab.
  const int s1_bwd_bypass_min_l = env_s1_bwd_min_l();
  const int b7_persist_min_l = std::max(s1_bwd_bypass_min_l, env_b7_persist_min_l());
  const bool b7_avail = (tc2_sm90_tm_persist_b7 != nullptr);
  const bool bypass_s1_bwd =
      tm_persist_on && env_s1_bypass_v3_on() && L >= s1_bwd_bypass_min_l && b7_avail &&
      (has_gp ? (tc2_sm90_tm_persist_b1 != nullptr) : (tc2_sm90_tm_persist_b1_recomp != nullptr));
  if (use_ab && !bypass_s1_bwd) return -6;
  auto launch_b7_c4_hp = [&](
      const void* z_in, const void* planes_ab, const void* dy_in_b7,
      const void* w1_b7, const void* gi_b7, const void* bi_b7, const void* bg_b7,
      void* dx_out_b7) -> int {
    using namespace tc2_wf90_tm_c4;
    const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
    auto go_hp = [&](auto kfn) -> int {
      const int ncta = std::max(1, std::min(max_active_blocks(kfn, b7_bm64::NTHR, b7_bm64::SMEM), nchunks_64));
      cudaError_t es = ensure_smem(reinterpret_cast<const void*>(kfn), b7_bm64::SMEM, s);
      if (es != cudaSuccess) return -6;
      es = tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(ncta), dim3(b7_bm64::NTHR), b7_bm64::SMEM, s, pdl, kfn,
          L, Ls, Ts_i, nchunks_64, eps_in, fdLs_c4,
          static_cast<const bf*>(z_in), static_cast<const bf*>(dxg_ws),
          static_cast<const bf*>(planes_ab), static_cast<const bf*>(dl_ws),
          static_cast<const bf*>(dr_ws), static_cast<const bf*>(dy_in_b7),
          static_cast<const uint8_t*>(mask), static_cast<const bf*>(w1_b7),
          static_cast<const float*>(gi_b7), static_cast<const float*>(bi_b7),
          static_cast<const float*>(bg_b7), static_cast<bf*>(dx_out_b7));
      return (es == cudaSuccess) ? 0 : -6;
    };
    return preserve_fp32_res
        ? go_hp(tm_c4_b7alg_bm64_1wg_hp<true, false, true>)
        : go_hp(tm_c4_b7alg_bm64_1wg_hp<true, false, false>);
  };
  // 1) TM_in B1 (cached or zero-extra-VRAM V3/2-WG recomp)
  if (has_gp) {
    if (tm_persist_on && tc2_sm90_tm_persist_b1 != nullptr) {
      if (tc2_sm90_tm_persist_b1(
              L, Ls, eps_out, tri_i, g_out_c1, y_proj_c1, dy_in,
              mask, wo_i, wgo_i, go_i, keep1, kr1, dt_ws, dxg_ws, stream_v) != 0) {
        return -6;
      }
    } else {
      auto fn = (keep1 != nullptr)
          ? tc2_wf90_tm_c4::tm_v5_b1_cached_2wg_2cta<true>
          : tc2_wf90_tm_c4::tm_v5_b1_cached_2wg_2cta<false>;
      fn<<<nchunks_64, tc2_wf90_tm_c4::k3_v5::NTHR, tc2_wf90_tm_c4::k3_v5::SMEM, s>>>(
          L, Ls, Ts_i, nchunks_64, eps_out, fdLs_c4,
          static_cast<const bf*>(tri_i), static_cast<const bf*>(g_out_c1),
          static_cast<const bf*>(y_proj_c1), static_cast<const bf*>(dy_in),
          static_cast<const uint8_t*>(mask), static_cast<const bf*>(wo_i), static_cast<const bf*>(wgo_i),
          static_cast<const float*>(go_i), static_cast<const uint8_t*>(keep1),
          kr1, static_cast<bf*>(dt_ws), static_cast<bf*>(dxg_ws));
      if (cudaGetLastError() != cudaSuccess) return -6;
    }
  } else if (bypass_s1_bwd) {
    if (tc2_sm90_tm_persist_b1_recomp(
            L, Ls, eps_in, eps_out, tri_i, z2, dy_in,
            mask, wo_i, wgo_i, gi_i, bi_i, go_i, bo_ln_i, bo_i, bgo_i,
            keep1, kr1, dt_ws, dxg_ws, stream_v) != 0) {
      return -6;
    }
  } else {
    if (int rc = tc2_w5_fuse_sm90_b1_recomp(
            mask, z2, tri_i, dy_in, wo_i, wgo_i, gi_i, bi_i, go_i, bo_ln_i, bo_i, bgo_i,
            keep1, kr1, dt_ws, dxg_ws, L, Ls, eps_in, eps_out, stream_v);
        rc != 0) {
      return rc;
    }
  }

  // 2) TM_in B2 (ctr192 / ctr208 / tm_c4_contract128!)
  if (int rc = wf90_launch_ctr_bwd(
          L, Ls, 0, static_cast<const bf*>(dt_ws), static_cast<const bf*>(planes_i),
          static_cast<const uint8_t*>(mask), static_cast<bf*>(dl_ws), static_cast<bf*>(dr_ws), s, Ls_ab);
      rc != 0) {
    return rc;
  }

  // 3) Stage 3: bypass Seam1-Bwd-Pad into separate V3 B7 (or c4_hp for 192<=L<b7_persist_min_l when !use_ab) -> V3 B1/B1_recomp
  //    (zero tm_ps/tm_gs tape savings preserved 100% intact via tm_persist_b1_recomp!).
  if (bypass_s1_bwd) {
    if (use_ab) {
      if (tc2_sm90_tm_persist_b7_ab(
              L, Ls, Ls_ab, eps_in, /*add_res=*/1, /*add_dz=*/0, preserve_fp32_res,
              z2, dxg_ws, planes_i, dl_ws, dr_ws, dy_in,
              mask, w1_i, gi_i, bi_i, bg_i, dz_mid_ws, stream_v) != 0) {
        return -6;
      }
    } else if (L >= b7_persist_min_l) {
      if (tc2_sm90_tm_persist_b7(
              L, Ls, eps_in, /*add_res=*/1, /*add_dz=*/0, preserve_fp32_res,
              z2, dxg_ws, planes_i, dl_ws, dr_ws, dy_in,
              mask, w1_i, gi_i, bi_i, bg_i, dz_mid_ws, stream_v) != 0) {
        return -6;
      }
    } else if (launch_b7_c4_hp(z2, planes_i, dy_in, w1_i, gi_i, bi_i, bg_i, dz_mid_ws) != 0) {
      return -6;
    }
    if (has_gp) {
      if (tc2_sm90_tm_persist_b1(
              L, Ls, eps_out, tri_o, g_out_c0, y_proj_c0, dz_mid_ws,
              mask, wo_o, wgo_o, go_o, keep0, kr0, dt_ws, dxg_ws, stream_v) != 0) {
        return -6;
      }
    } else {
      if (tc2_sm90_tm_persist_b1_recomp(
              L, Ls, eps_in, eps_out, tri_o, z1, dz_mid_ws,
              mask, wo_o, wgo_o, gi_o, bi_o, go_o, bo_ln_o, bo_o, bgo_o,
              keep0, kr0, dt_ws, dxg_ws, stream_v) != 0) {
        return -6;
      }
    }
  } else if (int rc = tc2_w5_fuse_sm90_seam1_pad_b7alg_b1(
          mask, z2, dxg_ws, dl_ws, dr_ws, planes_i, dy_in,
          w1_i, gi_i, bi_i, bg_i,
          z1, tri_o, g_out_c0, y_proj_c0,
          wo_o, wgo_o, gi_o, bi_o, go_o, bo_ln_o, bo_o, bgo_o,
          keep0, kr0, dz_mid_ws, dt_ws, dxg_ws,
          L, Ls, eps_in, eps_in, eps_out, /*add_res=*/1, preserve_fp32_res, stream_v);
      rc != 0) {
    return rc;
  }

  // 4) TM_out B2 (ctr192 / ctr208 / tm_c4_contract128!)
  if (int rc = wf90_launch_ctr_bwd(
          L, Ls, 1, static_cast<const bf*>(dt_ws), static_cast<const bf*>(planes_o),
          static_cast<const uint8_t*>(mask), static_cast<bf*>(dl_ws), static_cast<bf*>(dr_ws), s, Ls_ab);
      rc != 0) {
    return rc;
  }

  // 5) TM_out B7_alg (persist_b7_ab when use_ab; persist_b7 for L>=b7_persist_min_l; else c4_hp / 2-WG b7alg)
  if (use_ab) {
    return (tc2_sm90_tm_persist_b7_ab(
                L, Ls, Ls_ab, eps_in, /*add_res=*/1, /*add_dz=*/0, preserve_fp32_res,
                z1, dxg_ws, planes_o, dl_ws, dr_ws, dz_mid_ws,
                mask, w1_o, gi_o, bi_o, bg_o, dz1_out, stream_v) == 0) ? 0 : -6;
  }
  if (tm_persist_on && b7_avail && L >= b7_persist_min_l) {
    return (tc2_sm90_tm_persist_b7(
                L, Ls, eps_in, /*add_res=*/1, /*add_dz=*/0, preserve_fp32_res,
                z1, dxg_ws, planes_o, dl_ws, dr_ws, dz_mid_ws,
                mask, w1_o, gi_o, bi_o, bg_o, dz1_out, stream_v) == 0) ? 0 : -6;
  }
  if (bypass_s1_bwd && L >= s1_bwd_bypass_min_l && L < b7_persist_min_l) {
    return launch_b7_c4_hp(z1, planes_o, dz_mid_ws, w1_o, gi_o, bi_o, bg_o, dz1_out);
  }
  return tc2_w5_fuse_sm90_b7alg_2wg(
      mask, z1, dxg_ws, dl_ws, dr_ws, planes_o, dz_mid_ws,
      w1_o, gi_o, bi_o, bg_o, dz1_out,
      L, Ls, eps_in, /*add_res=*/1, preserve_fp32_res, stream_v);
}

TC2_EXPORT int tc2_w5_fuse_sm90_tm_pair_s1_bwd(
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
    int L, int Ls, float eps_in, float eps_out, int preserve_fp32_res, void* stream_v) {
  return sm90_tm_pair_s1_bwd_impl(
      mask, z1, z2, dy_in, dz_mid_ws, dz1_out,
      w1_o, wo_o, wgo_o, bg_o, bo_o, bgo_o, gi_o, bi_o, go_o, bo_ln_o,
      w1_i, wo_i, wgo_i, bg_i, bo_i, bgo_i, gi_i, bi_i, go_i, bo_ln_i,
      keep0, keep1, kr_ptr, planes_o, tri_o, g_out_c0, y_proj_c0,
      planes_i, tri_i, g_out_c1, y_proj_c1,
      dxg_ws, dt_ws, dl_ws, dr_ws,
      L, Ls, Ls, eps_in, eps_out, preserve_fp32_res, stream_v);
}

TC2_EXPORT int tc2_w5_fuse_sm90_tm_pair_s1_bwd_ab(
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
    int L, int Ls, int Ls_ab, float eps_in, float eps_out, int preserve_fp32_res, void* stream_v) {
  return sm90_tm_pair_s1_bwd_impl(
      mask, z1, z2, dy_in, dz_mid_ws, dz1_out,
      w1_o, wo_o, wgo_o, bg_o, bo_o, bgo_o, gi_o, bi_o, go_o, bo_ln_o,
      w1_i, wo_i, wgo_i, bg_i, bo_i, bgo_i, gi_i, bi_i, go_i, bo_ln_i,
      keep0, keep1, kr_ptr, planes_o, tri_o, g_out_c0, y_proj_c0,
      planes_i, tri_i, g_out_c1, y_proj_c1,
      dxg_ws, dt_ws, dl_ws, dr_ws,
      L, Ls, Ls_ab, eps_in, eps_out, preserve_fp32_res, stream_v);
}

}  // extern "C"

// =============================================================================
// W10A-2: Standalone Hopper sm_90a TriAttn F1-only replay kernel for O+LSE
// partial attention tape (exact mirror of w8_f1_flat_p_kernel<false>).
// Regenerates Q, K, V, G, and SBias in ~112 us @ L=464 (~195 us @ L=624),
// skipping F2F3 (~534 us @ L=464, ~980 us @ L=624) completely!
// Hidden (non-TC2_EXPORT) in sealed libtc2_trunk_*.so via tc2_trunk.ver.
// =============================================================================
namespace tc2_w10_ta_f1 {
using bf = __nv_bfloat16;
constexpr int C = 128;
constexpr int BM = 128, NX = 2, XT = BM * C, WT = 4 * C * C, WBT = 16 * C, THREADS = 384;
constexpr int SMEM = (WT + WBT + NX * XT) * 2 + 2 * C * 4 + 512;
constexpr float kInvScale = 5.656854249492381f;  // sqrt(32)
static_assert(SMEM <= 232448, "w10_ta_f1 SMEM fits sm_90a");

__device__ __forceinline__ uint32_t f1_sa(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void f1_bar_init(uint64_t* b, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(f1_sa(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void f1_bar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void f1_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void f1_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void f1_wait(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "F1WT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra F1WT_%=;\n}\n"
      :: "r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void f1_prefetch_map(const void* m) {
  asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory");
}
__device__ __forceinline__ uint64_t f1_l2_policy_el() {
  uint64_t p = 0;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void f1_load_2d(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void f1_load_4d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void f1_store_2d_el(const void* map, uint32_t src, int c0, int c1) {
  const uint64_t pol = f1_l2_policy_el();
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3}], [%1], %4;\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void f1_store_3d_el(const void* map, uint32_t src, int c0, int c1, int c2) {
  const uint64_t pol = f1_l2_policy_el();
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3, %4}], [%1], %5;\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
__device__ __forceinline__ void f1_bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void f1_bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void f1_reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int N> __device__ __forceinline__ void f1_reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}
#define F1_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define F1_D16(b) F1_D8(b), F1_D8(b+8)
#define F1_D32(b) F1_D16(b), F1_D16(b+16)
#define F1_D64(b) F1_D32(b), F1_D32(b+32)
#define F1_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"
template <int TB>
__device__ __forceinline__ void f1_mma_rs_n16(float (&d)[8], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, "
      "{%8,%9,%10,%11}, %12, p, 1, 1, %14;\n}\n"
      : F1_D8(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void f1_mma_rs_n128(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " F1_L64 ", {%64,%65,%66,%67}, %68, p, 1, 1, %70;\n}\n"
      : F1_D64(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}

template <int R>
static inline bool f1_make_map(
    CUtensorMap* out, const void* base,
    const uint64_t (&dims)[R], const uint64_t (&strides_el)[R - 1],
    const uint32_t (&box)[R], const char* what) {
  alignas(64) CUtensorMap m{};
  uint64_t gstride[R > 1 ? R - 1 : 1];
  for (int i = 0; i < R - 1; ++i) gstride[i] = strides_el[i] * 2ULL;
  uint32_t estride[R], bdim[R];
  uint64_t gdim[R];
  for (int i = 0; i < R; ++i) { estride[i] = 1u; gdim[i] = dims[i]; bdim[i] = box[i]; }
  auto fn = tc2_wf90_tm_c4::tma_encoder();
  if (!fn) {
    fprintf(stderr, "afm_ta_f1_sm90a: cuTensorMapEncodeTiled unavailable (%s)\n", what);
    return false;
  }
  CUresult r = fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, static_cast<cuuint32_t>(R),
                  const_cast<void*>(base), gdim, gstride, bdim, estride,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "afm_ta_f1_sm90a: cuTensorMapEncodeTiled(%s) failed: %d\n", what, static_cast<int>(r));
    return false;
  }
  *out = m;
  return true;
}

__global__ void w10_any_live_kernel(const uint8_t* __restrict__ mask, int L, int* __restrict__ out) {
  int any = 0;
  for (int i = threadIdx.x; i < L; i += blockDim.x) any |= (mask[i] != 0);
  if (__syncthreads_or(any)) {
    if (threadIdx.x == 0) *out = 1;
  } else if (threadIdx.x == 0) {
    *out = 0;
  }
}

__global__ void __launch_bounds__(THREADS, 1) w10_ta_f1_only_kernel(
    int L, int bias_ld, int T, int nchunks, int ntiles, float eps, float inv_scale, int tr,
    const __grid_constant__ CUtensorMap tma_x,
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_wb,
    const float* __restrict__ LNW, const float* __restrict__ LNB,
    const uint8_t* __restrict__ MASK,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_g,
    bf* __restrict__ BIAS,
    const int* __restrict__ ANY_LIVE) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using tc2_wf90_tm_c4::bf2f;
  using tc2_wf90_tm_c4::desc_k128;
  using tc2_wf90_tm_c4::fence_proxy_async;
  using tc2_wf90_tm_c4::fence_regs;
  using tc2_wf90_tm_c4::ldsm_x4;
  using tc2_wf90_tm_c4::named_sync;
  using tc2_wf90_tm_c4::pack2;
  using tc2_wf90_tm_c4::quad_sum;
  using tc2_wf90_tm_c4::stsm_x4;
  using tc2_wf90_tm_c4::wg_commit;
  using tc2_wf90_tm_c4::wg_fence;
  using tc2_wf90_tm_c4::wg_wait;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sW = f1_sa(raw), sWb = sW + WT * 2, sX = sWb + WBT * 2, sGB = sX + NX * XT * 2, bar0 = sGB + 2 * C * 4;
  float* gb = reinterpret_cast<float*>(raw + (sGB - sW));
  const uint32_t wf = bar0;
  auto xf = [&](int s) { return bar0 + 8u + 8u * s; };
  auto xe = [&](int s) { return bar0 + 8u + 8u * (NX + s); };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid < 2 * C) gb[tid] = (tid < C) ? __ldg(LNW + tid) : __ldg(LNB + tid - C);
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sW));
    f1_bar_init(bars, 1);
    for (int k = 0; k < NX; ++k) { f1_bar_init(bars + 1 + k, 1); f1_bar_init(bars + 1 + NX + k, 8); }
    f1_bar_init_fence();
  }
  __syncthreads();
  tc2::trunk::l2_pdl::pdl_wait();

  const int cpr = (L + 63) >> 6;
  auto decode_f1t = [&](int t, int& cid0, int& cid1, bool& has1) {
    const int n_full = nchunks >> 1, sms_ = static_cast<int>(gridDim.x);
    const int wf_ = n_full / sms_, tp = n_full - wf_ * sms_;
    if (tp > 0 && tp <= (sms_ >> 1)) {
      const int pt = wf_ * sms_;
      if (t < pt) { cid0 = 2 * t; cid1 = 2 * t + 1; has1 = true; }
      else { cid0 = 2 * pt + (t - pt); cid1 = cid0; has1 = false; }
    } else {
      cid0 = 2 * t; has1 = (cid0 + 1 < nchunks); cid1 = has1 ? (cid0 + 1) : cid0;
    }
  };
  const int n_full_f1 = nchunks >> 1, wf_f1 = n_full_f1 / static_cast<int>(gridDim.x);
  const int tp_f1 = n_full_f1 - wf_f1 * static_cast<int>(gridDim.x);
  const int ntasks_f1 = (tp_f1 > 0 && tp_f1 <= (static_cast<int>(gridDim.x) >> 1))
                            ? (wf_f1 * static_cast<int>(gridDim.x) + 2 * tp_f1 + (nchunks & 1))
                            : ntiles;
  if (wg == 0) {
    f1_reg_dealloc<40>();
    if (tid == 0) {
      f1_prefetch_map(&tma_w); f1_prefetch_map(&tma_wb); f1_prefetch_map(&tma_x);
      f1_expect_tx(wf, (WT + WBT) * 2);
      for (int kh = 0; kh < 2; ++kh) {
        for (int nb = 0; nb < 2; ++nb) f1_load_2d(&tma_w, sW + (kh * 4 * C + nb * 256) * 128, wf, kh * 64, nb * 256);
        f1_load_2d(&tma_wb, sWb + kh * 16 * 128, wf, kh * 64, 0);
      }
      int st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntasks_f1; t += gridDim.x) {
        int c0, c1; bool h1; decode_f1t(t, c0, c1, h1);
        f1_wait(xe(st), ph ^ 1);
        f1_expect_tx(xf(st), (h1 ? XT : (XT / 2)) * 2);
        const int kk_n = h1 ? 2 : 1;
        for (int k = 0; k < kk_n; ++k) {
          const int cid = k ? c1 : c0;
          if (tr) {
            const int ik = cid / cpr, jk = (cid - ik * cpr) * 64;
            for (int kh = 0; kh < 2; ++kh)
              f1_load_4d(&tma_x, sX + (st * XT + kh * BM * 64 + k * 64 * 64) * 2, xf(st), kh * 64, jk, ik, 0);
          } else {
            const int r0 = cid * 64;
            for (int kh = 0; kh < 2; ++kh)
              f1_load_2d(&tma_x, sX + (st * XT + kh * BM * 64 + k * 64 * 64) * 2, xf(st), kh * 64, r0);
          }
        }
        if (++st == NX) { st = 0; ph ^= 1; }
      }
    }
    return;
  }

  f1_reg_alloc<232>();
  const int w = wg - 1, Tt = tid - 128 * wg, wi = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  f1_wait(wf, 0);
  int st = 0, ph = 0;
  for (int t = blockIdx.x; t < ntasks_f1; t += gridDim.x) {
    const uint32_t xs = sX + st * XT * 2;
    int c0, c1; bool h1; decode_f1t(t, c0, c1, h1);
    const bool valid_w = (w == 0) || h1;
    const int cid_c = (w == 0) ? c0 : c1;
    const int i0_c = tr ? (cid_c / cpr) : ((cid_c * 64) / L);
    const int j0_c = tr ? ((cid_c - i0_c * cpr) * 64) : (cid_c * 64 - i0_c * L);
    const int r0_w = cid_c * 64;
    const int split_c = tr ? 64 : (L - j0_c);
    f1_wait(xf(st), ph);
    if (!valid_w) {
      named_sync(3 + w, 128);
      if (lane == 0) f1_arrive(xe(st));
      if (++st == NX) { st = 0; ph ^= 1; }
      continue;
    }
    auto tile_addr = [&](int tile_col) __attribute__((always_inline)) {
      const uint32_t panel_off = static_cast<uint32_t>(tile_col >> 3) * (BM * 128u);
      const uint32_t swz_col = static_cast<uint32_t>((tile_col & 7) ^ (lrow & 7)) << 4;
      return xs + panel_off + static_cast<uint32_t>(lrow) * 128u + swz_col;
    };
    uint32_t xa[8][4];
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
      ldsm_x4(tile_addr(2 * grp + lcol8), xa[grp]);
    }
    constexpr float kInvChan = 1.0f / static_cast<float>(C);
    float sum_row[2] = {0.f, 0.f};
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
      const float2 lo0 = bf2f(xa[grp][0]), lo1 = bf2f(xa[grp][2]);
      const float2 hi0 = bf2f(xa[grp][1]), hi1 = bf2f(xa[grp][3]);
      sum_row[0] += (lo0.x + lo0.y) + (lo1.x + lo1.y);
      sum_row[1] += (hi0.x + hi0.y) + (hi1.x + hi1.y);
    }
    const float mean0 = quad_sum(sum_row[0]) * kInvChan;
    const float mean1 = quad_sum(sum_row[1]) * kInvChan;
    float var_row[2] = {0.f, 0.f};
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
      const float2 lo0 = bf2f(xa[grp][0]), lo1 = bf2f(xa[grp][2]);
      const float2 hi0 = bf2f(xa[grp][1]), hi1 = bf2f(xa[grp][3]);
      const float d0x = lo0.x - mean0, d0y = lo0.y - mean0;
      const float d1x = lo1.x - mean0, d1y = lo1.y - mean0;
      const float e0x = hi0.x - mean1, e0y = hi0.y - mean1;
      const float e1x = hi1.x - mean1, e1y = hi1.y - mean1;
      var_row[0] += d0x * d0x + d0y * d0y + d1x * d1x + d1y * d1y;
      var_row[1] += e0x * e0x + e0y * e0y + e1x * e1x + e1y * e1y;
    }
    const float rstd0 = rsqrtf(quad_sum(var_row[0]) * kInvChan + eps);
    const float rstd1 = rsqrtf(quad_sum(var_row[1]) * kInvChan + eps);
    const int row_base = 16 * wi + g8;
    const int row_alt = row_base + 8;
    const bool wrap0 = (row_base >= split_c);
    const bool wrap1 = (row_alt >= split_c);
    const int ic0 = wrap0 ? (i0_c + 1) : i0_c;
    const int jc0 = wrap0 ? (row_base - split_c) : (j0_c + row_base);
    const int ic1 = wrap1 ? (i0_c + 1) : i0_c;
    const int jc1 = wrap1 ? (row_alt - split_c) : (j0_c + row_alt);
    const bool inb0 = tr ? (jc0 < L) : ((r0_w + row_base) < T);
    const bool inb1 = tr ? (jc1 < L) : ((r0_w + row_alt) < T);
    const bool live0 = valid_w && inb0 && (!MASK || (__ldg(MASK + ic0) && __ldg(MASK + jc0)));
    const bool live1 = valid_w && inb1 && (!MASK || (__ldg(MASK + ic1) && __ldg(MASK + jc1)));
    uint32_t ya[8][4];
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int ch = 16 * grp + 8 * half + 2 * t4;
        const float2 gamma_v = *reinterpret_cast<const float2*>(gb + ch);
        const float2 beta_v = *reinterpret_cast<const float2*>(gb + C + ch);
        const float2 x_lo = bf2f(xa[grp][2 * half]);
        const float2 x_hi = bf2f(xa[grp][2 * half + 1]);
        ya[grp][2 * half] = live0 ? pack2(fmaf((x_lo.x - mean0) * rstd0, gamma_v.x, beta_v.x),
                                          fmaf((x_lo.y - mean0) * rstd0, gamma_v.y, beta_v.y)) : 0u;
        ya[grp][2 * half + 1] = live1 ? pack2(fmaf((x_hi.x - mean1) * rstd1, gamma_v.x, beta_v.x),
                                              fmaf((x_hi.y - mean1) * rstd1, gamma_v.y, beta_v.y)) : 0u;
      }
    }
    const CUtensorMap* out_maps[4] = {&tma_q, &tma_k, &tma_v, &tma_g};
    float accs[2][64];
    auto launch_proj = [&](float (&dst)[64], int proj_idx) __attribute__((always_inline)) {
      wg_fence();
#pragma unroll
      for (int grp = 0; grp < 8; ++grp) {
        const uint32_t w_addr = sW + ((grp >> 2) * 4 * C + proj_idx * C) * 128 + (grp & 3) * 32;
        f1_mma_rs_n128<0>(dst, ya[grp], desc_k128(w_addr), grp ? 1u : 0u);
      }
      wg_commit();
    };
    launch_proj(accs[0], 0);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float (&acc)[64] = accs[c & 1];
      if (c + 1 < 4) { launch_proj(accs[(c + 1) & 1], c + 1); wg_wait<1>(); } else wg_wait<0>();
      fence_regs(acc);
      if (c > 0) {
        if (Tt == 0) f1_bulk_wait_read<0>();
        named_sync(3 + w, 128);
      }
#pragma unroll
      for (int i2 = 0; i2 < 8; ++i2) {
        const uint32_t p0 = pack2(acc[8 * i2 + 0], acc[8 * i2 + 1]);
        const uint32_t p1 = pack2(acc[8 * i2 + 2], acc[8 * i2 + 3]);
        const uint32_t p2 = pack2(acc[8 * i2 + 4], acc[8 * i2 + 5]);
        const uint32_t p3 = pack2(acc[8 * i2 + 6], acc[8 * i2 + 7]);
        stsm_x4(tile_addr(2 * i2 + lcol8), p0, p1, p2, p3);
      }
      fence_proxy_async();
      named_sync(3 + w, 128);
      if (Tt == 0 && valid_w) {
        for (int kh = 0; kh < 2; ++kh) {
          if (tr) f1_store_3d_el(out_maps[c], xs + kh * BM * 128 + 64 * w * 128, kh * 64, j0_c, i0_c);
          else f1_store_2d_el(out_maps[c], xs + kh * BM * 128 + 64 * w * 128, kh * 64, r0_w);
        }
        f1_bulk_commit();
      }
    }
    {
      float acc[8];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        f1_mma_rs_n16<0>(acc, ya[kb], desc_k128(sWb + (kb >> 2) * 16 * 128 + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      if (t4 < 2 && valid_w) {
        const bool all_dead = (ANY_LIVE != nullptr && *ANY_LIVE == 0);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (hf ? inb1 : inb0) {
            const int ic = hf ? ic1 : ic0;
            const int jc = hf ? jc1 : jc0;
            const bool keep = (MASK == nullptr) || (__ldg(MASK + jc) != 0) || (jc == 0 && all_dead);
#pragma unroll
            for (int head_slot = 0; head_slot < 2; ++head_slot) {
              const int head_idx = 2 * t4 + head_slot;
              const float bval = keep ? (acc[2 * hf + head_slot] * inv_scale) : -INFINITY;
              const long lin_off = (static_cast<long>(head_idx) * L + ic) * bias_ld + jc;
              BIAS[lin_off] = __float2bfloat16_rn(bval);
            }
          }
        }
      }
    }
    if (Tt == 0 && valid_w) f1_bulk_wait_read<0>();
    named_sync(3 + w, 128);
    if (lane == 0) f1_arrive(xe(st));
    if (++st == NX) { st = 0; ph ^= 1; }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

}  // namespace tc2_w10_ta_f1

extern "C" int tc2_w10_sm90_ta_f1_only(
    int L, float eps, int ending,
    const void* x, const uint8_t* mask_u8,
    const void* w4, const void* wb16,
    const float* gamma, const float* beta,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf, void* sbias_buf,
    int* any_live_ws, void* stream_p) {
  using namespace tc2_w10_ta_f1;
  if (L < 64 || L > 2048 || !x || !w4 || !wb16 || !gamma || !beta ||
      !q_buf || !k_buf || !v_buf || !g_buf || !sbias_buf) {
    return 1;
  }
  if (mask_u8 != nullptr && any_live_ws == nullptr) return 1;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_p);
  const int tr = ending ? 1 : 0;
  const int bias_ld = (L + 7) & ~7;
  const int T = L * L;
  const uint64_t l64 = static_cast<uint64_t>(L);
  const int nchunks = tr ? (L * ((L + 63) / 64)) : ((T + 63) / 64);
  const int ntiles = (nchunks + 1) / 2;
  if (mask_u8 != nullptr) {
    w10_any_live_kernel<<<1, 128, 0, stream>>>(mask_u8, L, any_live_ws);
    if (cudaGetLastError() != cudaSuccess) return 6;
  }
  auto mk_io = [&](CUtensorMap* m, const void* p, const char* nm) {
    return tr ? f1_make_map<4>(m, p, {128ULL, l64, l64, 1ULL}, {l64 * 128ULL, 128ULL, l64 * l64 * 128ULL}, {64, 64, 1, 1}, nm)
              : f1_make_map<2>(m, p, {128ULL, static_cast<uint64_t>(T)}, {128ULL}, {64, 64}, nm);
  };
  auto mk_act = [&](CUtensorMap* m, const void* p, const char* nm) {
    return tr ? f1_make_map<3>(m, p, {128ULL, l64, l64}, {128ULL, l64 * 128ULL}, {64, 64, 1}, nm)
              : f1_make_map<2>(m, p, {128ULL, static_cast<uint64_t>(T)}, {128ULL}, {64, 64}, nm);
  };
  int dev = 0;
  cudaGetDevice(&dev);
  const int pgrid = std::min(ntiles, tc2_w5_fuse_sm90::sm_count(dev));
  CUtensorMap xm{}, wm{}, wbm{}, qm{}, km{}, vm{}, gm{};
  if (!mk_io(&xm, x, "w10f1_x") || !mk_act(&qm, q_buf, "w10f1_q") || !mk_act(&km, k_buf, "w10f1_k") ||
      !mk_act(&vm, v_buf, "w10f1_v") || !mk_act(&gm, g_buf, "w10f1_g") ||
      !f1_make_map<2>(&wm, w4, {128ULL, 512ULL}, {128ULL}, {64, 256}, "w10f1_w4") ||
      !f1_make_map<2>(&wbm, wb16, {128ULL, 16ULL}, {128ULL}, {64, 16}, "w10f1_wb")) {
    return 1;
  }
  cudaError_t e = tc2_w5_fuse_sm90::ensure_smem(
      reinterpret_cast<const void*>(w10_ta_f1_only_kernel), SMEM, stream);
  if (e != cudaSuccess) return static_cast<int>(e);
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  e = tc2::trunk::l2_pdl::launch_kernel_pdl(
      dim3(pgrid), dim3(THREADS), SMEM, stream, pdl,
      w10_ta_f1_only_kernel,
      L, bias_ld, T, nchunks, ntiles, eps, kInvScale, tr, xm, wm, wbm,
      gamma, beta, mask_u8, qm, km, vm, gm, static_cast<bf*>(sbias_buf),
      mask_u8 ? any_live_ws : nullptr);
  return (e == cudaSuccess) ? 0 : 6;
}

extern "C" int tc2_w10_sm90_ta_f1_warmup(void* stream_v) {
  cudaError_t e = tc2_w5_fuse_sm90::ensure_smem(
      reinterpret_cast<const void*>(tc2_w10_ta_f1::w10_ta_f1_only_kernel),
      tc2_w10_ta_f1::SMEM, static_cast<cudaStream_t>(stream_v), true);
  return static_cast<int>(e);
}
