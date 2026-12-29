// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Standalone benchmark & verification TU for W8-H100-TA-R4 exact-16-bit Hopper TriAttn.
// Zero cudaMalloc, CMDBUF=1 capture-safe after tc2_w8_ta_warmup().
#include "afm_env.hpp"
#include "triattn_sm90a_w8.cuh"
#include "../../core/tc2_l2_pdl.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <unordered_map>

// W10-TA-FA3 exact-BF16 Hopper B2 kernels (linked from triattn_sm90a_fa3_tu.cu on sm_90a).
extern "C" int tc2_fa3_ta_warmup();
extern "C" int tc2_fa3_sm90a_triattn_b2_prezeroed(
    int dbias_prezeroed, int dq_prezeroed,
    int L, int bias_in_ld, int dbias_out_ld, int lse_in_ld,
    const uint8_t* mask_u8,
    const void* q_buf, const void* k_buf, const void* v_buf, const void* dO_buf,
    const void* bias_in, const float* lse_buf, const float* delta_buf,
    void* dq_out, void* dk_out, void* dv_out, float* dbias_out,
    void* stream_p);

// W14-3 exact-BF16 persistent sWo-pinned F2F3 + zero-G F1 (linked from triattn_sm90a_fwd_ws_tu.cu on sm_90a).
extern "C" int tc2_w14_ta_fwd_ws_warmup();
extern "C" int tc2_w14_ta_f1_qkv(
    int L, int bias_ld, int T, int nchunks, int ntiles, float eps, int tr,
    const void* x, const void* w4, const void* wb16,
    const float* gamma, const float* beta, const uint8_t* mask_u8,
    void* q_buf, void* k_buf, void* v_buf, void* sbias_buf,
    const int* any_live_arg, void* stream_p);
extern "C" int tc2_w14_ta_f2f3_wopin(
    int save_o, int has_drop, int recomp_g,
    int L, int bias_ld, int lse_ld, int tr, float eps,
    const void* q_buf, const void* k_buf, const void* v_buf,
    const void* bias_src, const void* g_buf, const void* w4, const void* wo,
    const void* x, void* o_buf, void* out, float* lse_buf,
    const float* gamma, const float* beta, const float* gb_f32, const float* bo_f32,
    const uint8_t* mask_u8, const uint8_t* keep_u8, const float* keep_rate_ptr,
    void* stream_p);

namespace tc2::sm90a_w8 {
namespace {

inline bool w14_fwd_ws_enabled() noexcept {
  static const bool on = [] {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_TA_FWD_WS", "TC2_TRUNK_SM90_TA_FWD_WS");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
inline bool w14_fwd_ws_nog_enabled() noexcept {
  static const bool on = [] {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_TA_FWD_WS_NOG", "TC2_TRUNK_SM90_TA_FWD_WS_NOG");
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
  }();
  return on;
}
inline bool w15_b1_p264_enabled() noexcept {
  static const bool on = [] {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_W15_B1_P264", "TC2_TRUNK_SM90_W15_B1_P264");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
inline bool w15_pre_pdl_enabled() noexcept {
  static const bool on = [] {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_W15_PRE_PDL", "TC2_TRUNK_SM90_W15_PRE_PDL");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
inline bool w15_b3_noef_r_enabled() noexcept {
  static const bool on = [] {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_W15_B3_NOEF_R", "TC2_TRUNK_SM90_W15_B3_NOEF_R");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}

}  // namespace
}  // namespace tc2::sm90a_w8

namespace tc2::sm90a_w8 {
namespace {

using namespace ta;

inline bool w8_v2_enabled() noexcept;

inline bool w8_tma_pool_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_W8_V2_TMA_POOL");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}

struct TmaKey {
  int dev;
  int kind;
  uintptr_t ptr;
  int dim0;
  int dim1;
  int extra;
  bool operator==(const TmaKey& o) const noexcept {
    return dev == o.dev && kind == o.kind && ptr == o.ptr &&
           dim0 == o.dim0 && dim1 == o.dim1 && extra == o.extra;
  }
};
struct TmaKeyHash {
  size_t operator()(const TmaKey& k) const noexcept {
    size_t h = static_cast<size_t>(k.dev) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<size_t>(k.kind) * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(k.ptr) + 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(k.dim0) * 0x2545f4914f6cdd1dULL + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(k.dim1) * 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(k.extra) + (h << 6) + (h >> 2);
    return h;
  }
};
// Intentionally leaked mutex-guarded bounded TMA descriptor pool (safe during graph capture).
inline std::mutex& tma_pool_mu() {
  static auto* m = new std::mutex();
  return *m;
}
inline std::unordered_map<TmaKey, CUtensorMap, TmaKeyHash>& tma_pool() {
  static auto* map = new std::unordered_map<TmaKey, CUtensorMap, TmaKeyHash>();
  return *map;
}
template <typename BuildFn>
inline bool tma_pool_get(
    int kind, const void* ptr, int dim0, int dim1, int extra, CUtensorMap* out, BuildFn&& build) {
  if (!w8_tma_pool_enabled()) return build(out);
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  const TmaKey key{dev, kind, reinterpret_cast<uintptr_t>(ptr), dim0, dim1, extra};
  {
    std::lock_guard<std::mutex> lk(tma_pool_mu());
    auto& pool = tma_pool();
    auto it = pool.find(key);
    if (it != pool.end()) {
      *out = it->second;
      return true;
    }
  }
  CUtensorMap built{};
  if (!build(&built)) return false;
  {
    std::lock_guard<std::mutex> lk(tma_pool_mu());
    auto& pool = tma_pool();
    if (pool.size() >= 32768u) pool.clear();
    pool.emplace(key, built);
  }
  *out = built;
  return true;
}

inline bool make_w128_map(CUtensorMap* out, const bf* w, const char* nm) {
  return tma_pool_get(1, w, C, C, 64, out, [&](CUtensorMap* o) {
    return make_map<2>(o, w, {static_cast<uint64_t>(C), static_cast<uint64_t>(C)},
                       {static_cast<uint64_t>(C)}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  });
}
inline bool make_w128_full_map(CUtensorMap* out, const bf* w, const char* nm) {
  return tma_pool_get(2, w, C, C, 128, out, [&](CUtensorMap* o) {
    return make_map<2>(o, w, {static_cast<uint64_t>(C), static_cast<uint64_t>(C)},
                       {static_cast<uint64_t>(C)}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  });
}
inline bool make_w4_b1p_map(CUtensorMap* out, const bf* w, const char* nm) {
  return tma_pool_get(3, w, C, 4 * C, 256, out, [&](CUtensorMap* o) {
    return make_map<2>(o, w, {static_cast<uint64_t>(C), static_cast<uint64_t>(4 * C)},
                       {static_cast<uint64_t>(C)}, {64, 256}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  });
}
inline bool make_w4_b1_map(CUtensorMap* out, const bf* w, const char* nm) {
  return tma_pool_get(5, w, C, 4 * C, 64, out, [&](CUtensorMap* o) {
    return make_map<2>(o, w, {static_cast<uint64_t>(C), static_cast<uint64_t>(4 * C)},
                       {static_cast<uint64_t>(C)}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  });
}
inline bool make_wb_map(CUtensorMap* out, const bf* w, const char* nm) {
  return tma_pool_get(6, w, C, 16, 16, out, [&](CUtensorMap* o) {
    return make_map<2>(o, w, {static_cast<uint64_t>(C), 16ULL},
                       {static_cast<uint64_t>(C)}, {64, 16}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  });
}
inline bool make_pair_tma(CUtensorMap* out, const void* ptr, int L, int tr, const char* nm) {
  return tma_pool_get(7, ptr, L, L, tr ? 1 : 0, out, [&](CUtensorMap* o) {
    const uint64_t l64 = static_cast<uint64_t>(L);
    if (!tr) {
      return make_map<3>(o, ptr, {static_cast<uint64_t>(C), l64, l64},
                         {static_cast<uint64_t>(C), l64 * C}, {64, 64, 1},
                         CU_TENSOR_MAP_SWIZZLE_128B, nm);
    }
    return make_map<4>(o, ptr, {static_cast<uint64_t>(C), l64, l64, 1ULL},
                       {l64 * C, static_cast<uint64_t>(C), l64 * l64 * C},
                       {64, 64, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  });
}
inline bool make_flat_pair_tma(CUtensorMap* out, const void* ptr, int T, const char* nm) {
  return tma_pool_get(8, ptr, C, T, 0, out, [&](CUtensorMap* o) {
    return make_map<2>(o, ptr, {static_cast<uint64_t>(C), static_cast<uint64_t>(T)},
                       {static_cast<uint64_t>(C)}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  });
}
inline bool make_head_tma(CUtensorMap* out, const void* ptr, int L, const char* nm) {
  return tma_pool_get(9, ptr, L, L, 0, out, [&](CUtensorMap* o) {
    const uint64_t l64 = static_cast<uint64_t>(L);
    return make_map<3>(o, ptr, {static_cast<uint64_t>(C), l64, l64},
                       {static_cast<uint64_t>(C), l64 * C}, {32, 64, 1},
                       CU_TENSOR_MAP_SWIZZLE_64B, nm);
  });
}
inline bool make_bias_tma_ld(CUtensorMap* out, const void* ptr, int L, int bias_ld, const char* nm) {
  return tma_pool_get(10, ptr, L, bias_ld, NH, out, [&](CUtensorMap* o) {
    const uint64_t l64 = static_cast<uint64_t>(L), ld64 = static_cast<uint64_t>(bias_ld);
    return make_map<3>(o, ptr, {ld64, l64, static_cast<uint64_t>(NH)},
                       {ld64, l64 * ld64}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  });
}
inline bool make_dbias_tma_ld(CUtensorMap* out, const void* ptr, int L, int bias_ld, const char* nm) {
  return tma_pool_get(11, ptr, L, bias_ld, NH, out, [&](CUtensorMap* o) {
    const uint64_t l64 = static_cast<uint64_t>(L), ld64 = static_cast<uint64_t>(bias_ld);
    return make_map<3>(o, ptr, {ld64, l64, static_cast<uint64_t>(NH)},
                       {ld64, l64 * ld64}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm,
                       CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  });
}

inline void resolve_tiles(int L, int* out_nfull, int* out_tail_n, int* out_tail_rem,
                          int* out_used, bool* out_fold) noexcept {
  const int nk_full = L / 64;
  const int rem = L - nk_full * 64;
  *out_nfull = nk_full;
  *out_tail_rem = rem;
  if (rem == 0) {
    *out_tail_n = 0;
    *out_used = nk_full;
    *out_fold = false;
  } else if (rem <= 8) {
    *out_tail_n = 8;
    *out_used = nk_full;
    *out_fold = true;
  } else if (rem <= 16) {
    *out_tail_n = 16;
    *out_used = nk_full;
    *out_fold = true;
  } else {
    *out_tail_n = 64;
    *out_used = nk_full + 1;
    *out_fold = false;
  }
}

// 0 = legacy side-stream qtail for 1..16-row fringe, 1 (default) = native w8_f2f3<..., 64> with zero qtail kernel
// 0 = opt out to legacy w8_b2_kr2_turbo, 1 (default) = dispatch proven FA3 B2 winners (L==195 || L>=400)
inline bool w8_fa3_b2_enabled() noexcept {
  static const bool on = [] {
    const char* v = std::getenv("TC2_TRUNK_SM90_TA_FA3_B2");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
inline bool w8_no_qtail_enabled() noexcept {
  static const bool on = [] {
    const char* v = std::getenv("TC2_TRUNK_SM90_TA_W8_NO_QTAIL");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
// 0 = legacy w8_b2_ktail_tc for 1..16-row fringe, 1 (default) = native w8_b2_kr2_{gh,turbo} with zero ktail kernel
inline bool w8_no_ktail_enabled() noexcept {
  static const bool on = [] {
    const char* v = std::getenv("TC2_TRUNK_SM90_TA_W8_NO_KTAIL");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
// 0 (default) = auto (O(1)-SMEM kr2_turbo up to L<=kMaxL; wave-balanced gh when built with
//   -DTC2_TRUNK_SM90_TA_W8_ENABLE_GH), 1 = force kr2_turbo, 2 = force dq_b3+dkv_r4 for L>256
inline int w8_b2_mode_env() noexcept {
  static const int mode = [] {
    const char* v = std::getenv("TC2_TRUNK_SM90_TA_W8_B2_MODE");
    if (v != nullptr && v[1] == '\0') {
      if (v[0] == '1') return 1;
      if (v[0] == '2') return 2;
    }
    return 0;
  }();
  return mode;
}
// 0 = 1CTA persistent B3/B1, 1 = B3+B1 2CTA, 2 = B3 2CTA only, 3 = B1 2CTA only,
// 4 (default) = B3 2CTA always + B1 2CTA for L>=256
inline int w8_b1b3_2cta_env() noexcept {
  static const int mode = [] {
    const char* v = std::getenv("TC2_TRUNK_SM90_TA_W8_B1B3_2CTA");
    if (v != nullptr && v[1] == '\0') {
      if (v[0] == '0') return 0;
      if (v[0] == '1') return 1;
      if (v[0] == '2') return 2;
      if (v[0] == '3') return 3;
      if (v[0] == '4') return 4;
    }
    return 4;
  }();
  return mode;
}

// W10C-W8V2 master switch (default=1 ON, opt-out via =0 to exact W10A-4 4c9a6a2 baseline).
inline bool w8_v2_enabled() noexcept {
  static const bool on = [] {
    const char* v = std::getenv("TC2_TRUNK_SM90_W8_V2");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
// Part 1: decouple K-tail TAIL_N from NO_QTAIL (default=1 when W8_V2=1).
inline bool w8_v2_tail_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_W8_V2_TAIL");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
// Part 2: F2F3 v2 selector (R=1, 2CTA/SM, per-tile live mask, wg_wait<1>(), TAIL_N={0,8,16,32,48,64}).
// Note: R=2 (2-CTA/SM & 1-CTA/SM) and R=4 (1-CTA/SM) were benchmarked on 700 W H100 and rejected (+22..+72%).
inline bool w8_v2_f2f3_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_W8_V2_F2F3");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
// Part 3: w8_b1_bm128_v2 (default=1 when W8_V2=1; lower 2CTA threshold L>=128!).
inline bool w8_v2_b1b3_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_W8_V2_B1B3");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
// B1 V2 dispatch selector: 0=auto (b1_2cta_v2 for L>=128), 1=force b1_2cta_v2, 2=force flat_p.
inline int w8_v2_b1_mode_env() noexcept {
  static const int mode = [] {
    const char* v = std::getenv("TC2_TRUNK_SM90_W8_V2_B1_MODE");
    if (v != nullptr && v[0] != '\0' && v[1] == '\0') {
      if (v[0] == '1') return 1;
      if (v[0] == '2') return 2;
    }
    return 0;
  }();
  return mode;
}

// W11-2: Exact dead-tail K-tile skip (skips tail TMA + WGMMA when all tail keys are masked dead).
//   Default = 1 when W8_V2=1 (opt-out via =0).
inline bool w8_v2_dead_tail_skip_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_W8_V2_DEAD_TAIL_SKIP");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
inline bool w8_v2_bias_direct_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_W8_V2_BIAS_DIRECT");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
inline bool w8_v2_fuse_live_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_W8_V2_FUSE_LIVE");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
inline bool w8_v2_fuse_dbias_zero_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_W8_V2_FUSE_DBIAS_ZERO");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
// W12-3: Bit-exact F2F3 v2 optimizations (uniform 0xffffffffu per-tile quad reductions,
//   balanced fmax tree, Q(hi=1) prefetch, L2::evict_last on K/V, L2::evict_first on O store, SAN_N tail sanitize).
//   Default = 1 when W8_V2=1 (opt-out via =0).
inline bool w8_v2_f2f3_opt_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_W8_V2_F2F3_OPT");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
// Optional L2::evict_first hint on Y store (default=0 so short-L Y stays warm for next layer; test via =1).
inline bool w8_v2_f2f3_y_ef_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_W8_V2_F2F3_Y_EF");
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
  }();
  return on;
}
// W11-2: FA3 B2 routing expanded to L in [193, 224] || L >= 400 (opt-out =0 or W8_V2=0 restores L==195||L>=400).
inline bool w8_fa3_b2_range_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_TA_FA3_B2_RANGE");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
// W13B-1: Expand FA3 B2 routing into proven H100 E2E winner bands inside [225, 399]:
// [256, 272] (rem_q <= 16) and [320, 399] (5.7%-22.0% faster than kr2_turbo); leaves
// [225, 255] and [273, 319] (QT_TAIL=64 / kg2 wave holes) on kr2_turbo. Opt-out =0 or W8_V2=0.
inline bool w8_fa3_b2_mid_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_TA_FA3_B2_MID");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}
// W13B-1: Optional FA3 kr1_bk256 routing for L in [128, 192] (default=0; w8 kr2_turbo beats kr1 on H100).
inline bool w8_fa3_b2_short_enabled() noexcept {
  static const bool on = [] {
    if (!w8_v2_enabled()) return false;
    const char* v = std::getenv("TC2_TRUNK_SM90_TA_FA3_B2_SHORT");
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
  }();
  return on;
}
inline bool w8_fa3_b2_rs64_enabled() noexcept {
  static const bool on = [] {
    const char* v = std::getenv("TC2_TRUNK_SM90_FA3_B2_RS64");
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
  }();
  return on;
}

inline int resolve_f2f3_tail_n(int rem, bool allow_32_48) noexcept {
  if (rem == 0) return 0;
  if (rem <= 8) return 8;
  if (rem <= 16) return 16;
  if (allow_32_48 && rem <= 32) return 32;
  if (allow_32_48 && rem <= 48) return 48;
  return 64;
}

template <bool SAVE_O, bool SAVE_LSE, bool ADD_RES, bool HAS_DROP, bool EMIT_BIAS>
inline cudaError_t dispatch_f2f3_shape(
    int L, int bias_ld, int bias_out_ld, int lse_ld, int qt_used, int nk_full, int tail_n, int rem, bool fold,
    int tr, float eps_next, int bias_out_tr,
    const CUtensorMap& cqm, const CUtensorMap& ckm, const CUtensorMap& cvm, const CUtensorMap& cbm,
    const CUtensorMap& pgm, const CUtensorMap& com, const CUtensorMap& wom, const CUtensorMap& pxm, const CUtensorMap& pym,
    const bf* q_buf, const bf* k_buf, const bf* v_buf, const bf* bias_src, const bf* g_buf,
    const bf* x, bf* o_buf, bf* out, float* lse_buf,
    const float* gb_f32, const float* bo_f32, const uint8_t* mask_u8,
    const uint8_t* keep_u8, const float* keep_rate_ptr, const int* any_live_ws,
    const float* gamma_next, const float* beta_next, const bf* wb16_next, bf* bias_out,
    cudaStream_t stream) {
  const float scl = kScale * kLog2e;
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  if (w8_v2_f2f3_enabled()) {
    const int grid_v2 = L * qt_used;
    const int v2_tail = w8_v2_tail_enabled() ? resolve_f2f3_tail_n(rem, !EMIT_BIAS) : tail_n;
    const int dead_tail_skip = (w8_v2_dead_tail_skip_enabled() ? 1 : 0) |
                               (w8_v2_f2f3_opt_enabled() ? 2 : 0) |
                               (w8_v2_f2f3_y_ef_enabled() ? 4 : 0);
    auto run_v2 = [&](auto kfn) -> cudaError_t {
      cudaError_t e = ensure_smem(kfn, w8_f23_v2::SMEM, stream);
      if (e != cudaSuccess) return e;
      return tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(grid_v2), dim3(w8_f23_v2::THREADS), w8_f23_v2::SMEM, stream, pdl, kfn,
          L, bias_ld, bias_out_ld, lse_ld, qt_used, nk_full, rem,
          tr, dead_tail_skip, scl, eps_next, kInvScale, bias_out_tr,
          cqm, ckm, cvm, cbm, pgm, com, wom, pxm, pym,
          bias_src, o_buf, out, lse_buf,
          gb_f32, bo_f32, mask_u8, keep_u8, keep_rate_ptr, any_live_ws,
          gamma_next, beta_next, wb16_next, bias_out);
    };
    if (v2_tail == 0)  return run_v2(w8_f2f3_v2_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 0>);
    if (v2_tail == 8)  return run_v2(w8_f2f3_v2_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 8>);
    if (v2_tail == 16) return run_v2(w8_f2f3_v2_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 16>);
    if constexpr (!EMIT_BIAS) {
      if (v2_tail == 32) return run_v2(w8_f2f3_v2_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 32>);
      if (v2_tail == 48) return run_v2(w8_f2f3_v2_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 48>);
    }
    return run_v2(w8_f2f3_v2_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 64>);
  }
  const int grid = L * qt_used;
  auto run = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, w8_f23::SMEM, stream);
    if (e != cudaSuccess) return e;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(w8_f23::THREADS), w8_f23::SMEM, stream, pdl, kfn,
        L, bias_ld, bias_out_ld, lse_ld, qt_used, nk_full, rem, 0,
        tr, scl, eps_next, kInvScale, bias_out_tr,
        cqm, ckm, cvm, cbm, pgm, com, wom, pxm, pym,
        q_buf, k_buf, v_buf, bias_src, g_buf, x, o_buf, out, lse_buf,
        gb_f32, bo_f32, mask_u8, keep_u8, keep_rate_ptr, any_live_ws,
        gamma_next, beta_next, wb16_next, bias_out);
  };
  const bool allow_decoupled_tail = w8_v2_tail_enabled() || fold;
  if (tail_n == 0)
    return run(w8_f2f3_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 0>);
  if (tail_n == 8 && allow_decoupled_tail)
    return run(w8_f2f3_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 8>);
  if (tail_n == 16 && allow_decoupled_tail)
    return run(w8_f2f3_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 16>);
  return run(w8_f2f3_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 64>);
}

template <bool SAVE_O, bool SAVE_LSE, bool ADD_RES, bool HAS_DROP, bool EMIT_BIAS>
inline cudaError_t dispatch_fqt(
    int L, int bias_ld, int bias_out_ld, int lse_ld, int j0, int nr, int tr, float eps_next, int bias_out_tr,
    const CUtensorMap& ckm, const CUtensorMap& cvm, const CUtensorMap& wom,
    const bf* q_buf, const bf* bias_src, const bf* g_buf, const bf* x, bf* o_buf, bf* out, float* lse_buf,
    const float* gb_f32, const float* bo_f32, const uint8_t* mask_u8,
    const uint8_t* keep_u8, const float* keep_rate_ptr, const int* any_live_ws,
    const float* gamma_next, const float* beta_next, const bf* wb16_next, bf* bias_out,
    cudaStream_t stream) {
  auto kfn = w8_f2f3_qtail_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS>;
  cudaError_t e = ensure_smem(kfn, w8_fqt::SMEM, stream);
  if (e != cudaSuccess) return e;
  kfn<<<L, w8_fqt::THREADS, w8_fqt::SMEM, stream>>>(
      L, bias_ld, bias_out_ld, lse_ld, j0, nr, tr, kScale * kLog2e, eps_next, kInvScale, bias_out_tr,
      ckm, cvm, wom, q_buf, bias_src, g_buf, x, o_buf, out, lse_buf,
      gb_f32, bo_f32, mask_u8, keep_u8, keep_rate_ptr, any_live_ws,
      gamma_next, beta_next, wb16_next, bias_out);
  return cudaGetLastError();
}

// Per-(device, main_stream) mutex-protected stream/event slots for CMDBUF=1 capture-safe wave-3 qtail overlap.
// Concurrent callers or graph captures on different streams never share ev0/ev1 or side_stream;
// concurrent callers on the same stream serialize fork/join via slot->mu.
struct QtailSyncSlot {
  std::mutex mu;
  cudaStream_t side_stream = nullptr;
  cudaEvent_t ev0 = nullptr;
  cudaEvent_t ev1 = nullptr;
  bool owns_stream = false;
};
struct QtailKey {
  int dev;
  uintptr_t stream;
  bool operator==(const QtailKey& o) const noexcept { return dev == o.dev && stream == o.stream; }
};
struct QtailKeyHash {
  size_t operator()(const QtailKey& k) const noexcept {
    return std::hash<int>{}(k.dev) ^ (std::hash<uintptr_t>{}(k.stream) * 0x9e3779b97f4a7c15ULL);
  }
};
// Intentionally leaked singletons to avoid cudaStreamDestroy/cudaEventDestroy during static teardown.
inline std::mutex& qt_mu() {
  static auto* m = new std::mutex();
  return *m;
}
inline std::unordered_map<QtailKey, QtailSyncSlot*, QtailKeyHash>& qt_slots() {
  static auto* map = new std::unordered_map<QtailKey, QtailSyncSlot*, QtailKeyHash>();
  return *map;
}

inline cudaError_t ensure_qtail_sync(
    int dev, cudaStream_t main_stream, cudaStream_t opt_side, QtailSyncSlot** out_slot, bool allow_create) {
  if (out_slot) *out_slot = nullptr;
  if (dev < 0 || dev >= 64) return cudaErrorInvalidDevice;
  const QtailKey key{dev, reinterpret_cast<uintptr_t>(main_stream)};
  const auto side_in_use_locked = [&]() {
    if (!opt_side) return false;
    for (const auto& [other, slot] : qt_slots()) {
      if (other.dev == dev && other.stream != key.stream && slot->side_stream == opt_side)
        return true;
    }
    return false;
  };
  {
    std::lock_guard<std::mutex> lk(qt_mu());
    if (side_in_use_locked()) return cudaErrorInvalidValue;
    auto it = qt_slots().find(key);
    if (it != qt_slots().end()) {
      if (out_slot) *out_slot = it->second;
      return cudaSuccess;
    }
  }
  if (!allow_create) return cudaSuccess;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(main_stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    // Inside graph capture with an unregistered stream: gracefully fall back to serial launch.
    return cudaSuccess;
  }
  auto* fresh = new QtailSyncSlot();
  cudaError_t e = cudaSuccess;
  if (opt_side) {
    fresh->side_stream = opt_side;
    fresh->owns_stream = false;
  } else {
    e = cudaStreamCreateWithFlags(&fresh->side_stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) {
      delete fresh;
      return e;
    }
    fresh->owns_stream = true;
  }
  e = cudaEventCreateWithFlags(&fresh->ev0, cudaEventDisableTiming);
  if (e != cudaSuccess) {
    if (fresh->owns_stream) cudaStreamDestroy(fresh->side_stream);
    delete fresh;
    return e;
  }
  e = cudaEventCreateWithFlags(&fresh->ev1, cudaEventDisableTiming);
  if (e != cudaSuccess) {
    cudaEventDestroy(fresh->ev0);
    if (fresh->owns_stream) cudaStreamDestroy(fresh->side_stream);
    delete fresh;
    return e;
  }
  std::lock_guard<std::mutex> lk(qt_mu());
  // Another main stream may have claimed opt_side during event creation.
  const bool conflict = side_in_use_locked();
  if (!conflict) {
    auto [it, inserted] = qt_slots().emplace(key, fresh);
    if (out_slot) *out_slot = it->second;
    if (inserted) return cudaSuccess;
  }
  cudaEventDestroy(fresh->ev0);
  cudaEventDestroy(fresh->ev1);
  if (fresh->owns_stream) cudaStreamDestroy(fresh->side_stream);
  delete fresh;
  return conflict ? cudaErrorInvalidValue : cudaSuccess;
}

inline cudaError_t dispatch_f2f3(
    bool save_o, bool save_lse, bool add_res, bool has_drop, bool emit_bias,
    int L, int bias_ld, int bias_out_ld, int lse_ld, int qt_used, int nk_full, int tail_n, int rem, bool fold,
    int tr, float eps_next, int bias_out_tr,
    const CUtensorMap& cqm, const CUtensorMap& ckm, const CUtensorMap& cvm, const CUtensorMap& cbm,
    const CUtensorMap& pgm, const CUtensorMap& com, const CUtensorMap& wom, const CUtensorMap& pxm, const CUtensorMap& pym,
    const bf* q_buf, const bf* k_buf, const bf* v_buf, const bf* bias_src, const bf* g_buf,
    const bf* x, bf* o_buf, bf* out, float* lse_buf,
    const float* gb_f32, const float* bo_f32, const uint8_t* mask_u8,
    const uint8_t* keep_u8, const float* keep_rate_ptr, const int* any_live_ws,
    const float* gamma_next, const float* beta_next, const bf* wb16_next, bf* bias_out,
    cudaStream_t stream) {
  auto go = [&](auto so, auto sl, auto ar, auto hd, auto eb) -> cudaError_t {
    if (fold && rem > 0 && w8_no_qtail_enabled()) {
      qt_used = nk_full + 1;
      // W10C-W8V2 Part 1: decouple K-tail TAIL_N from NO_QTAIL (keep exact TAIL_N=8/16 instead of 64!).
      if (!w8_v2_tail_enabled()) tail_n = 64;
      fold = false;
    }
    const bool need_fqt = fold && rem > 0;
    if (need_fqt) {
      int dev = 0;
      cudaGetDevice(&dev);
      QtailSyncSlot* slot = nullptr;
      cudaError_t eq = ensure_qtail_sync(dev, stream, nullptr, &slot, /*allow_create=*/true);
      if (eq == cudaSuccess && slot && slot->side_stream && slot->ev0 && slot->ev1) {
        std::lock_guard<std::mutex> slk(slot->mu);
        cudaError_t es = cudaEventRecord(slot->ev0, stream);
        if (es != cudaSuccess) return es;
        es = cudaStreamWaitEvent(slot->side_stream, slot->ev0, 0);
        if (es != cudaSuccess) return es;
        cudaError_t e1 = dispatch_f2f3_shape<so.value, sl.value, ar.value, hd.value, eb.value>(
            L, bias_ld, bias_out_ld, lse_ld, qt_used, nk_full, tail_n, rem, fold, tr, eps_next, bias_out_tr,
            cqm, ckm, cvm, cbm, pgm, com, wom, pxm, pym,
            q_buf, k_buf, v_buf, bias_src, g_buf, x, o_buf, out, lse_buf,
            gb_f32, bo_f32, mask_u8, keep_u8, keep_rate_ptr, any_live_ws,
            gamma_next, beta_next, wb16_next, bias_out, stream);
        cudaError_t e2 = dispatch_fqt<so.value, sl.value, ar.value, hd.value, eb.value>(
            L, bias_ld, bias_out_ld, lse_ld, qt_used * 64, rem, tr, eps_next, bias_out_tr,
            ckm, cvm, wom, q_buf, bias_src, g_buf, x, o_buf, out, lse_buf,
            gb_f32, bo_f32, mask_u8, keep_u8, keep_rate_ptr, any_live_ws,
            gamma_next, beta_next, wb16_next, bias_out, slot->side_stream);
        cudaError_t e3 = cudaEventRecord(slot->ev1, slot->side_stream);
        cudaError_t e4 = cudaStreamWaitEvent(stream, slot->ev1, 0);
        if (e1 != cudaSuccess) return e1;
        if (e2 != cudaSuccess) return e2;
        if (e3 != cudaSuccess) return e3;
        return e4;
      }
    }
    cudaError_t e = dispatch_f2f3_shape<so.value, sl.value, ar.value, hd.value, eb.value>(
        L, bias_ld, bias_out_ld, lse_ld, qt_used, nk_full, tail_n, rem, fold, tr, eps_next, bias_out_tr,
        cqm, ckm, cvm, cbm, pgm, com, wom, pxm, pym,
        q_buf, k_buf, v_buf, bias_src, g_buf, x, o_buf, out, lse_buf,
        gb_f32, bo_f32, mask_u8, keep_u8, keep_rate_ptr, any_live_ws,
        gamma_next, beta_next, wb16_next, bias_out, stream);
    if (e != cudaSuccess) return e;
    if (need_fqt) {
      return dispatch_fqt<so.value, sl.value, ar.value, hd.value, eb.value>(
          L, bias_ld, bias_out_ld, lse_ld, qt_used * 64, rem, tr, eps_next, bias_out_tr,
          ckm, cvm, wom, q_buf, bias_src, g_buf, x, o_buf, out, lse_buf,
          gb_f32, bo_f32, mask_u8, keep_u8, keep_rate_ptr, any_live_ws,
          gamma_next, beta_next, wb16_next, bias_out, stream);
    }
    return cudaSuccess;
  };
  if (save_o) {
    if (!emit_bias) {
      if (add_res) return has_drop ? go(std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{})
                                   : go(std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
      return has_drop ? go(std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{})
                      : go(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    }
    if (add_res) return has_drop ? go(std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{})
                                 : go(std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{});
    return has_drop ? go(std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{})
                    : go(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
  }
  if (!emit_bias) {
    if (add_res) return has_drop ? go(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{}, std::false_type{})
                                 : go(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
    return has_drop ? go(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{})
                    : go(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
  }
  if (add_res) return has_drop ? go(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{}, std::true_type{})
                               : go(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{}, std::true_type{});
  return has_drop ? go(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{})
                  : go(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});
}

inline cudaError_t dispatch_dq_b3(
    bool has_drop, int L, int bias_ld, int lse_ld, int qt_used, int nk_full, int tail_n, int rem, bool fold,
    int tr,
    const CUtensorMap& dym, const CUtensorMap& gm, const CUtensorMap& om, const CUtensorMap& wom,
    const CUtensorMap& dom, const CUtensorMap& dgm,
    const CUtensorMap& qm, const CUtensorMap& qp_m, const CUtensorMap& km, const CUtensorMap& vm, const CUtensorMap& bm,
    const bf* dy, const bf* g_buf, const bf* o_buf, const bf* q_buf, const bf* k_buf, const bf* v_buf,
    const bf* bias_src, bf* dO_ws, bf* dG_ws, bf* dq_ws,
    const float* lse, float* delta_ws, const float* gb_f32, const uint8_t* mask_u8,
    const uint8_t* keep_u8, const float* keep_rate_ptr, cudaStream_t stream) {
  const int grid = L * qt_used;
  const float scl = kScale * kLog2e;
  auto run = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, w8_dq::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<grid, w8_dq::THREADS, w8_dq::SMEM, stream>>>(
        L, bias_ld, lse_ld, qt_used, nk_full, rem, rem, tr, scl, kScale,
        dym, gm, om, wom, dom, dgm, qp_m, km, vm, bm,
        dy, g_buf, o_buf, q_buf, k_buf, v_buf, bias_src, dO_ws, dG_ws, dq_ws,
        lse, delta_ws, gb_f32, mask_u8, keep_u8, keep_rate_ptr);
    return cudaGetLastError();
  };
  if (tail_n == 0)
    return has_drop ? run(w8_b2_dq_b3_kernel<true, 0, false>) : run(w8_b2_dq_b3_kernel<false, 0, false>);
  if (tail_n == 8 && fold)
    return has_drop ? run(w8_b2_dq_b3_kernel<true, 8, true>) : run(w8_b2_dq_b3_kernel<false, 8, true>);
  if (tail_n == 16 && fold)
    return has_drop ? run(w8_b2_dq_b3_kernel<true, 16, true>) : run(w8_b2_dq_b3_kernel<false, 16, true>);
  return has_drop ? run(w8_b2_dq_b3_kernel<true, 64, false>) : run(w8_b2_dq_b3_kernel<false, 64, false>);
}

inline cudaError_t dispatch_dkv_r4(
    int L, int bias_ld, int dbias_ld, int lse_ld, int kt_used, int nk_full, int tail_n, int rem, bool fold,
    const CUtensorMap& qm, const CUtensorMap& dm, const CUtensorMap& km, const CUtensorMap& vm,
    const CUtensorMap& bm, const CUtensorMap& dbm,
    const bf* q_buf, const bf* dO_ws, const bf* k_buf, const bf* v_buf, const bf* bias_src,
    const float* lse, const float* delta_ws, const uint8_t* mask_u8,
    float* dbias_ws, bf* dk_ws, bf* dv_ws, cudaStream_t stream) {
  if (L > 512 && fold) {
    // w8_b2_dkv_r4_kernel's sDB_tail uses a 512-stride FP32 scratch buffer; fall back to full tail tile above 512.
    kt_used = nk_full + 1;
    tail_n = 64;
    fold = false;
  }
  const int ng = (L + w8_dkv::KR - 1) / w8_dkv::KR;
  const int grid = ng * NH * kt_used;
  const float scl = kScale * kLog2e;
  auto run = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, w8_dkv::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<grid, w8_dkv::THREADS, w8_dkv::SMEM, stream>>>(
        L, bias_ld, dbias_ld, lse_ld, kt_used, nk_full, rem, rem, scl, kScale,
        qm, dm, km, vm, bm, dbm,
        q_buf, dO_ws, k_buf, v_buf, bias_src, lse, delta_ws, mask_u8, dbias_ws, dk_ws, dv_ws);
    return cudaGetLastError();
  };
  if (tail_n == 0) return run(w8_b2_dkv_r4_kernel<0, false>);
  if (tail_n == 8 && fold) return run(w8_b2_dkv_r4_kernel<8, true>);
  if (tail_n == 16 && fold) return run(w8_b2_dkv_r4_kernel<16, true>);
  return run(w8_b2_dkv_r4_kernel<64, false>);
}

template <bool SAVE_O, bool SAVE_LSE, bool ADD_RES, bool HAS_DROP, bool EMIT_BIAS, int TAIL_N>
inline cudaError_t warm_f2f3() {
  return ensure_smem(w8_f2f3_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, TAIL_N>,
                     w8_f23::SMEM);
}

template <bool SAVE_O, bool SAVE_LSE, bool ADD_RES, bool HAS_DROP, bool EMIT_BIAS>
inline cudaError_t warm_f2f3_all_shapes() {
  cudaError_t e;
  if ((e = warm_f2f3<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 0>())  != cudaSuccess) return e;
  if ((e = warm_f2f3<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 8>())  != cudaSuccess) return e;
  if ((e = warm_f2f3<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 16>()) != cudaSuccess) return e;
  if ((e = warm_f2f3<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 64>()) != cudaSuccess) return e;
  if ((e = ensure_smem(w8_f2f3_qtail_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS>, w8_fqt::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(w8_f2f3_v2_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 0>,  w8_f23_v2::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(w8_f2f3_v2_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 8>,  w8_f23_v2::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(w8_f2f3_v2_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 16>, w8_f23_v2::SMEM)) != cudaSuccess) return e;
  if constexpr (!EMIT_BIAS) {
    if ((e = ensure_smem(w8_f2f3_v2_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 32>, w8_f23_v2::SMEM)) != cudaSuccess) return e;
    if ((e = ensure_smem(w8_f2f3_v2_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 48>, w8_f23_v2::SMEM)) != cudaSuccess) return e;
  }
  if ((e = ensure_smem(w8_f2f3_v2_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, EMIT_BIAS, 64>, w8_f23_v2::SMEM)) != cudaSuccess) return e;
  return cudaSuccess;
}

}  // namespace
}  // namespace tc2::sm90a_w8

#define TC2_W8_EXPORT __attribute__((visibility("default")))

extern "C" TC2_W8_EXPORT int tc2_w8_ta_warmup() {
  using namespace tc2::sm90a_w8;
  using namespace tc2::sm90a_w8::ta;
  cudaError_t e;
  // Explicitly preload w8_any_live for cold CMDBUF=1 capture coverage.
  cudaFuncAttributes any_live_attr{};
  if ((e = cudaFuncGetAttributes(&any_live_attr, w8_any_live)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_f1_flat_p_kernel<false, true>,  w8_f1p::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_f1_flat_p_kernel<true,  true>,  w8_f1p::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_f1_flat_p_kernel<false, false>, w8_f1p::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_f1_flat_p_kernel<true,  false>, w8_f1p::SMEM)) != cudaSuccess) return static_cast<int>(e);

  if ((e = warm_f2f3_all_shapes<false, false, false, false, false>()) != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<false, false, false, true,  false>()) != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<false, false, true,  false, false>()) != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<false, false, true,  true,  false>()) != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<false, false, false, false, true>())  != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<false, false, false, true,  true>())  != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<false, false, true,  false, true>())  != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<false, false, true,  true,  true>())  != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<true,  true,  false, false, false>()) != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<true,  true,  false, true,  false>()) != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<true,  true,  true,  false, false>()) != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<true,  true,  true,  true,  false>()) != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<true,  true,  false, false, true>())  != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<true,  true,  false, true,  true>())  != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<true,  true,  true,  false, true>())  != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_f2f3_all_shapes<true,  true,  true,  true,  true>())  != cudaSuccess) return static_cast<int>(e);

  if ((e = ensure_smem(w8_b2_dq_b3_kernel<false, 0,  false>, w8_dq::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_dq_b3_kernel<true,  0,  false>, w8_dq::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_dq_b3_kernel<false, 8,  true>,  w8_dq::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_dq_b3_kernel<true,  8,  true>,  w8_dq::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_dq_b3_kernel<false, 16, true>,  w8_dq::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_dq_b3_kernel<true,  16, true>,  w8_dq::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_dq_b3_kernel<false, 64, false>, w8_dq::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_dq_b3_kernel<true,  64, false>, w8_dq::SMEM)) != cudaSuccess) return static_cast<int>(e);

  if ((e = ensure_smem(w8_b2_dkv_r4_kernel<0,  false>, w8_dkv::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_dkv_r4_kernel<8,  true>,  w8_dkv::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_dkv_r4_kernel<16, true>,  w8_dkv::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_dkv_r4_kernel<64, false>, w8_dkv::SMEM)) != cudaSuccess) return static_cast<int>(e);

  if ((e = ensure_smem(w8_b1_bm128_kernel<false, false>, w8_b1::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b1_bm128_kernel<false, true>,  w8_b1::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b1_bm128_kernel<true,  false>, w8_b1::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b1_bm128_kernel<true,  true>,  w8_b1::SMEM)) != cudaSuccess) return static_cast<int>(e);

  // V2 kernels (persistent B3/B1 for all L)

  if ((e = ensure_smem(w8_b3_flat_p_kernel<false, false>, w8_b3p::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b3_flat_p_kernel<false, true>,  w8_b3p::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b3_flat_p_kernel<true,  false>, w8_b3p::SMEM)) != cudaSuccess) return static_cast<int>(e);

  if ((e = ensure_smem(w8_b3_2cta_kernel<false, false, true>,  w8_b3_2cta::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b3_2cta_kernel<false, true,  true>,  w8_b3_2cta::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b3_2cta_kernel<true,  false, true>,  w8_b3_2cta::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b3_2cta_kernel<false, false, false>, w8_b3_2cta::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b3_2cta_kernel<false, true,  false>, w8_b3_2cta::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b3_2cta_kernel<true,  false, false>, w8_b3_2cta::SMEM)) != cudaSuccess) return static_cast<int>(e);

  if ((e = ensure_smem(w8_b2_kr2_turbo_kernel<0>,  w8_kr2::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_kr2_turbo_kernel<8>,  w8_kr2::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_kr2_turbo_kernel<16>, w8_kr2::SMEM)) != cudaSuccess) return static_cast<int>(e);

#ifdef TC2_TRUNK_SM90_TA_W8_ENABLE_GH
  if ((e = ensure_smem(w8_b2_kr2_gh_kernel<0>,  w8_kr2_gh::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_kr2_gh_kernel<8>,  w8_kr2_gh::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_kr2_gh_kernel<16>, w8_kr2_gh::SMEM)) != cudaSuccess) return static_cast<int>(e);
#endif

  if ((e = ensure_smem(w8_b2_ktail_tc_kernel<8>,  0)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b2_ktail_tc_kernel<16>, 0)) != cudaSuccess) return static_cast<int>(e);

  if ((e = ensure_smem(w8_b1_flat_p_kernel<false, false, false>, w8_b1p::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b1_flat_p_kernel<false, true,  false>, w8_b1p::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b1_flat_p_kernel<true,  false, false>, w8_b1p::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b1_flat_p_kernel<true,  false, true>,  w8_b1p::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b1_flat_p_kernel<true,  true,  false>, w8_b1p::SMEM)) != cudaSuccess) return static_cast<int>(e);

  // W10C-W8V2 R2 warmups
  if ((e = ensure_smem(w8_b1_bm128_v2_kernel<false, false>, w8_b1_v2::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b1_bm128_v2_kernel<false, true>,  w8_b1_v2::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b1_bm128_v2_kernel<true,  false>, w8_b1_v2::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(w8_b1_bm128_v2_kernel<true,  true>,  w8_b1_v2::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if (int fa3_rc = tc2_fa3_ta_warmup(); fa3_rc != 0) return fa3_rc;
  if (tc2::sm90a_w8::w14_fwd_ws_enabled()) {
    if (int w14_rc = tc2_w14_ta_fwd_ws_warmup(); w14_rc != 0) return w14_rc;
  }
  int dev = 0;
  if ((e = cudaGetDevice(&dev)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_qtail_sync(dev, nullptr, nullptr, nullptr, /*allow_create=*/true)) != cudaSuccess) {
    return static_cast<int>(e);
  }
  return 0;
}

extern "C" TC2_W8_EXPORT int tc2_w8_ta_register_qtail_stream(void* main_stream_p, void* side_stream_p) {
  using namespace tc2::sm90a_w8;
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return static_cast<int>(e);
  e = ensure_qtail_sync(
      dev, static_cast<cudaStream_t>(main_stream_p), static_cast<cudaStream_t>(side_stream_p),
      nullptr, /*allow_create=*/true);
  return static_cast<int>(e);
}

extern "C" TC2_W8_EXPORT int tc2_w8_bias_ld(int L) {
  return tc2::sm90a_w8::ta::bias_ld_of(L);
}
extern "C" TC2_W8_EXPORT int tc2_w8_lse_ld(int L) {
  return tc2::sm90a_w8::ta::lse_ld_of(L);
}

extern "C" TC2_W8_EXPORT int tc2_w8_ta_fwd(
    int L, float eps, int ending, int add_res, int save_mode,
    const void* x, const uint8_t* mask_u8,
    const void* w4, const void* wb16, const float* gb_f32, const float* bo_f32,
    const void* wo, const float* gamma, const float* beta,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const void* bias_in_opt, int bias_in_ld,
    void* bias_out_opt, const float* gamma_next, const float* beta_next, const void* wb16_next,
    float eps_next, int bias_out_tr,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* sbias_buf, void* o_buf, float* lse_buf,
    int* any_live_ws,
    void* out, void* stream_p) {
  using namespace tc2::sm90a_w8;
  using namespace tc2::sm90a_w8::ta;
  if (L < 64 || L > kMaxL || !x || !out || !q_buf || !k_buf || !v_buf || !g_buf) return 1;
  if (save_mode >= 1 && (!o_buf || !lse_buf)) return 1;
  const bool emit_bias = (bias_out_opt != nullptr);
  if (emit_bias && (!gamma_next || !beta_next || !wb16_next)) return 1;
  if (!bias_in_opt && !sbias_buf) return 1;
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;

  cudaStream_t stream = static_cast<cudaStream_t>(stream_p);
  const int tr = ending ? 1 : 0;
  const bool has_drop = (keep_u8 != nullptr);
  if (bias_in_opt && (bias_in_ld < 0 || (bias_in_ld > 0 && bias_in_ld < L))) return 1;
  const int bias_in_ld_eff = bias_in_opt ? (bias_in_ld > 0 ? bias_in_ld : bias_ld_of(L)) : bias_ld_of(L);
  const int bias_out_ld = bias_ld_of(L);
  const int lse_ld = lse_ld_of(L);
  const size_t pair_bytes = static_cast<size_t>(L) * L * C * sizeof(bf);
  const size_t sbias_bytes = static_cast<size_t>(NH) * L * bias_out_ld * sizeof(bf);
  const size_t bias_in_bytes = static_cast<size_t>(NH) * L * bias_in_ld_eff * sizeof(bf);
  const size_t lse_bytes = (save_mode >= 1) ? (static_cast<size_t>(NH) * L * lse_ld * sizeof(float)) : 0u;
  auto ranges_disjoint = [](const void* a, size_t na, const void* b, size_t nb) noexcept {
    if (!a || !b || na == 0u || nb == 0u) return true;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    if (pa + na < pa || pb + nb < pb) return false;
    return (pa + na <= pb) || (pb + nb <= pa);
  };
  // Contract: when bias_in_opt != nullptr and (bias_in_ld_eff & 7) != 0, a non-null disjoint
  // 16-byte-aligned sbias_buf is treated as a padded NH*L*bias_ld_of(L) bf16 repack scratch workspace
  // (matching the F1 bias-generation scratch sizing). Fall back to scalar load if any live buffer overlaps.
  const bool sbias_disjoint =
      (sbias_buf != nullptr) &&
      ranges_disjoint(sbias_buf, sbias_bytes, bias_in_opt, bias_in_bytes) &&
      ranges_disjoint(sbias_buf, sbias_bytes, bias_out_opt, sbias_bytes) &&
      ranges_disjoint(sbias_buf, sbias_bytes, x, pair_bytes) &&
      ranges_disjoint(sbias_buf, sbias_bytes, q_buf, pair_bytes) &&
      ranges_disjoint(sbias_buf, sbias_bytes, k_buf, pair_bytes) &&
      ranges_disjoint(sbias_buf, sbias_bytes, v_buf, pair_bytes) &&
      ranges_disjoint(sbias_buf, sbias_bytes, g_buf, pair_bytes) &&
      ranges_disjoint(sbias_buf, sbias_bytes, out, pair_bytes) &&
      ranges_disjoint(sbias_buf, sbias_bytes, o_buf, save_mode >= 1 ? pair_bytes : 0u) &&
      ranges_disjoint(sbias_buf, sbias_bytes, lse_buf, lse_bytes) &&
      ranges_disjoint(sbias_buf, sbias_bytes, any_live_ws, sizeof(int)) &&
      ranges_disjoint(sbias_buf, sbias_bytes, mask_u8, static_cast<size_t>(L)) &&
      ranges_disjoint(sbias_buf, sbias_bytes, keep_u8, static_cast<size_t>(L) * C) &&
      ranges_disjoint(sbias_buf, sbias_bytes, keep_rate_ptr, sizeof(float));
  const bool repack_bias =
      w8_v2_bias_direct_enabled() && (bias_in_opt != nullptr) && ((bias_in_ld_eff & 7) != 0) &&
      sbias_disjoint && ((reinterpret_cast<uintptr_t>(sbias_buf) & 15u) == 0u);
  const int bias_ld = repack_bias ? bias_out_ld : bias_in_ld_eff;
  const bf* bias_src = static_cast<const bf*>(
      repack_bias ? sbias_buf : (bias_in_opt ? bias_in_opt : sbias_buf));

  const int T = L * L;
  const int nchunks = tr ? (L * ((L + 63) / 64)) : ((T + 63) / 64);
  const int ntiles = (nchunks + 1) / 2;

  const bool fuse_live = w8_v2_fuse_live_enabled();
  const bool need_any_live = (mask_u8 != nullptr) && (!bias_in_opt || emit_bias);
  const int* any_live_arg = any_live_ws;
  if (need_any_live) {
    if (!any_live_ws) return 1;
    if (fuse_live) {
      any_live_arg = nullptr;
    } else {
      w8_any_live<<<1, 128, 0, stream>>>(mask_u8, L, any_live_ws);
      if (cudaGetLastError() != cudaSuccess) return 6;
    }
  } else if (fuse_live) {
    any_live_arg = nullptr;
  }

  auto aligned16 = [](const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
  };
  auto aligned8_opt = [](const void* p) noexcept {
    return p == nullptr || ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u);
  };
  const bool use_w14_wopin =
      w8_v2_enabled() && w8_v2_f2f3_enabled() && w14_fwd_ws_enabled() &&
      !emit_bias && (add_res != 0) && ((bias_ld & 7) == 0) &&
      L >= 128 && L <= kMaxL &&
      aligned16(q_buf) && aligned16(k_buf) && aligned16(v_buf) && aligned16(g_buf) &&
      aligned16(bias_src) && aligned16(x) && aligned16(out) &&
      aligned16(w4) && aligned16(wo) &&
      aligned8_opt(gb_f32) && aligned8_opt(bo_f32) &&
      (save_mode < 1 || (aligned16(o_buf) && aligned16(lse_buf)));
  const bool use_w14_nog =
      use_w14_wopin && (save_mode == 0) && !bias_in_opt && !repack_bias && w14_fwd_ws_nog_enabled();

  if (use_w14_nog) {
    const int rc1 = tc2_w14_ta_f1_qkv(
        L, bias_ld, T, nchunks, ntiles, eps, tr,
        x, w4, wb16, gamma, beta, mask_u8,
        q_buf, k_buf, v_buf, sbias_buf, any_live_arg, stream_p);
    if (rc1 != 0) return rc1;
    return tc2_w14_ta_f2f3_wopin(
        0, has_drop ? 1 : 0, 1,
        L, bias_ld, lse_ld, tr, eps,
        q_buf, k_buf, v_buf, bias_src, g_buf, w4, wo, x, o_buf, out, lse_buf,
        gamma, beta, gb_f32, bo_f32, mask_u8, keep_u8, keep_rate_ptr, stream_p);
  }

  auto mk_io = [&](CUtensorMap* m, const void* p, const char* nm) {
    return tr ? make_pair_tma(m, p, L, 1, nm) : make_flat_pair_tma(m, p, T, nm);
  };
  auto mk_act = [&](CUtensorMap* m, const void* p, const char* nm) {
    return tr ? make_pair_tma(m, p, L, 0, nm) : make_flat_pair_tma(m, p, T, nm);
  };
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int pgrid_f1 = std::min(ntiles, sm_count(dev));
  CUtensorMap xm{}, wm{}, wbm{}, qm{}, km{}, vm{}, gm{};
  if (!mk_io(&xm, x, "w8_x") || !mk_act(&qm, q_buf, "w8_q") || !mk_act(&km, k_buf, "w8_k") ||
      !mk_act(&vm, v_buf, "w8_v") || !mk_act(&gm, g_buf, "w8_g") ||
      !make_w4_b1p_map(&wm, static_cast<const bf*>(w4), "w8_w4") ||
      !make_wb_map(&wbm, static_cast<const bf*>(wb16), "w8_wb")) {
    return 1;
  }
  const bool pdl_f1 = tc2::trunk::l2_pdl::pdl_enabled_cached();
  const bool f1_pre_pdl = w15_pre_pdl_enabled();
  if (bias_in_opt) {
    auto run_f1_t = [&](auto kfn) -> int {
      cudaError_t e = ensure_smem(kfn, w8_f1p::SMEM, stream);
      if (e != cudaSuccess) return static_cast<int>(e);
      e = tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(pgrid_f1), dim3(w8_f1p::THREADS), w8_f1p::SMEM, stream, pdl_f1, kfn,
          L, bias_ld, T, nchunks, ntiles, eps, kInvScale, tr, xm, wm, wbm,
          gamma, beta, mask_u8, qm, km, vm, gm,
          repack_bias ? static_cast<bf*>(sbias_buf) : nullptr, any_live_arg,
          repack_bias ? static_cast<const bf*>(bias_in_opt) : nullptr,
          repack_bias ? bias_in_ld_eff : 0);
      return (e == cudaSuccess) ? 0 : 6;
    };
    const int rc = f1_pre_pdl ? run_f1_t(w8_f1_flat_p_kernel<true, true>)
                              : run_f1_t(w8_f1_flat_p_kernel<true, false>);
    if (rc != 0) return rc;
  } else {
    auto run_f1_f = [&](auto kfn) -> int {
      cudaError_t e = ensure_smem(kfn, w8_f1p::SMEM, stream);
      if (e != cudaSuccess) return static_cast<int>(e);
      e = tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(pgrid_f1), dim3(w8_f1p::THREADS), w8_f1p::SMEM, stream, pdl_f1, kfn,
          L, bias_ld, T, nchunks, ntiles, eps, kInvScale, tr, xm, wm, wbm,
          gamma, beta, mask_u8, qm, km, vm, gm, static_cast<bf*>(sbias_buf), any_live_arg,
          nullptr, 0);
      return (e == cudaSuccess) ? 0 : 6;
    };
    const int rc = f1_pre_pdl ? run_f1_f(w8_f1_flat_p_kernel<false, true>)
                              : run_f1_f(w8_f1_flat_p_kernel<false, false>);
    if (rc != 0) return rc;
  }

  if (use_w14_wopin) {
    return tc2_w14_ta_f2f3_wopin(
        save_mode >= 1 ? 1 : 0, has_drop ? 1 : 0, 0,
        L, bias_ld, lse_ld, tr, eps,
        q_buf, k_buf, v_buf, bias_src, g_buf, w4, wo, x, o_buf, out, lse_buf,
        gamma, beta, gb_f32, bo_f32, mask_u8, keep_u8, keep_rate_ptr, stream_p);
  }

  CUtensorMap cqm{}, ckm{}, cvm{}, cbm{}, pgm{}, com{}, wom{}, pxm{}, pym{};
  if (!make_head_tma(&cqm, q_buf, L, "w8_cq") || !make_head_tma(&ckm, k_buf, L, "w8_ck") ||
      !make_head_tma(&cvm, v_buf, L, "w8_cv") ||
      !make_pair_tma(&pgm, g_buf, L, 0, "w8_pg") ||
      !make_w128_full_map(&wom, static_cast<const bf*>(wo), "w8_wo") ||
      !make_pair_tma(&pxm, x, L, tr, "w8_px") ||
      !make_pair_tma(&pym, out, L, tr, "w8_py")) {
    return 1;
  }
  if (save_mode >= 1) {
    if (!make_pair_tma(&com, o_buf, L, 0, "w8_co")) return 1;
  }
  if ((bias_ld & 7) == 0) {
    if (!make_bias_tma_ld(&cbm, bias_src, L, bias_ld, "w8_cb")) return 1;
  }
  int nk_full = 0, tail_n = 0, rem = 0, qt_used = 0;
  bool fold = false;
  resolve_tiles(L, &nk_full, &tail_n, &rem, &qt_used, &fold);
  cudaError_t ef = dispatch_f2f3(
      save_mode >= 1, save_mode >= 1, add_res != 0, has_drop, emit_bias,
      L, bias_ld, bias_out_ld, lse_ld, qt_used, nk_full, tail_n, rem, fold,
      tr, eps_next, bias_out_tr,
      cqm, ckm, cvm, cbm, pgm, com, wom, pxm, pym,
      static_cast<const bf*>(q_buf), static_cast<const bf*>(k_buf), static_cast<const bf*>(v_buf),
      bias_src, static_cast<const bf*>(g_buf), static_cast<const bf*>(x),
      static_cast<bf*>(o_buf), static_cast<bf*>(out), lse_buf,
      gb_f32, bo_f32, mask_u8, keep_u8, keep_rate_ptr, any_live_arg,
      gamma_next, beta_next, static_cast<const bf*>(wb16_next), static_cast<bf*>(bias_out_opt),
      stream);
  return (ef == cudaSuccess) ? 0 : 6;
}

extern "C" TC2_W8_EXPORT int tc2_w8_ta_bwd(
    int L, float eps, int ending, int add_res, int add_dz,
    const void* x, const void* dy, const uint8_t* mask_u8,
    const void* w4, const float* wb_f32, const float* gb_f32, const void* wo, const float* gamma,
    const uint8_t* keep_u8, const float* keep_rate_ptr,
    const void* q_buf, const void* k_buf, const void* v_buf, const void* g_buf,
    const void* sbias_buf, int bias_in_ld, const void* o_buf, const float* lse_buf,
    void* dO_ws, void* dG_ws, void* dq_ws, void* dk_ws, void* dv_ws,
    float* delta_ws, float* dbias_ws,
    void* dx_out, void* stream_p) {
  using namespace tc2::sm90a_w8;
  using namespace tc2::sm90a_w8::ta;
  if (L < 64 || L > kMaxL || !x || !dy || !dx_out || !q_buf || !k_buf || !v_buf || !g_buf ||
      !sbias_buf || !o_buf || !lse_buf || !dO_ws || !dG_ws || !dq_ws || !dk_ws || !dv_ws ||
      !delta_ws || !dbias_ws) {
    return 1;
  }
  if ((keep_u8 == nullptr) != (keep_rate_ptr == nullptr)) return 1;
  auto aligned16 = [](const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
  };
  if (!aligned16(q_buf) || !aligned16(k_buf) || !aligned16(v_buf) || !aligned16(dO_ws) ||
      !aligned16(sbias_buf) || !aligned16(lse_buf) || !aligned16(delta_ws) ||
      !aligned16(dq_ws) || !aligned16(dk_ws) || !aligned16(dv_ws) || !aligned16(dbias_ws)) {
    return 1;
  }

  cudaStream_t stream = static_cast<cudaStream_t>(stream_p);
  const int tr = ending ? 1 : 0;
  const bool has_drop = (keep_u8 != nullptr);
  if (bias_in_ld < 0 || (bias_in_ld > 0 && bias_in_ld < L)) return 1;
  const int bias_ld = (bias_in_ld > 0) ? bias_in_ld : bias_ld_of(L);
  const int dbias_ld = bias_ld_of(L);
  const int lse_ld = lse_ld_of(L);
  const int T = L * L;
  const int nchunks = tr ? (L * ((L + 63) / 64)) : ((T + 63) / 64);
  const int ntiles = (nchunks + 1) / 2;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int sms = sm_count(dev);
  const int pgrid = std::min(ntiles, sms);

  // V4/W9B FAST PATH for L in [128, kMaxL]:
  //   - B3: 1CTA persistent (w8_b3_flat_p) or 2CTA/SM split-N (w8_b3_2cta)
  //   - B2: zero-atomic (g,h) w8_b2_kr2_gh (L<=256, zero dq_ws memset)
  //         or O(1)-SMEM w8_b2_kr2_turbo (L<=kMaxL)
  //   - B1: 1CTA persistent (w8_b1_flat_p) or 2CTA/SM (w8_b1_bm128)
  const int b2_mode = w8_b2_mode_env();
  const int b1b3_2cta = w8_b1b3_2cta_env();
  const int b1_v2_mode = w8_v2_b1_mode_env();
  const bool b3_2cta = (b1b3_2cta == 1 || b1b3_2cta == 2 || b1b3_2cta == 4);
  const bool b1_2cta = w8_v2_b1b3_enabled()
      ? (b1_v2_mode == 1 || (b1_v2_mode == 0 && (b1b3_2cta == 1 || b1b3_2cta == 3 || (b1b3_2cta == 4 && L >= 128))))
      : (b1b3_2cta == 1 || b1b3_2cta == 3 || (b1b3_2cta == 4 && L >= 256));
#ifdef TC2_TRUNK_SM90_TA_W8_ENABLE_GH
  const int ng_b2 = (L + w8_kr2::KR - 1) / w8_kr2::KR;
  const int gh_tail = (sms > 0) ? ((ng_b2 * NH) % sms) : 0;
  const bool gh_wave_ok = (gh_tail == 0 || gh_tail * 2 >= sms);
  const bool use_gh = (b2_mode == 0 && L <= 256 && gh_wave_ok);
#else
  const bool use_gh = false;
#endif
  const bool use_fast_b2 = (L >= 128 && L <= kMaxL && (bias_ld & 7) == 0 && (dbias_ld & 3) == 0) &&
                           !(b2_mode == 2 && L > 256);
  const bool fuse_dbias_zero = use_fast_b2 && b3_2cta && w8_v2_fuse_dbias_zero_enabled();
  const size_t dbias_elems = static_cast<size_t>(NH) * L * dbias_ld;
  // ZERO dq_ws memset! Fuse dbias_ws zeroing into w8_b3_2cta_kernel when active (0.3-6.2 MB in L2)!
  if (!fuse_dbias_zero) {
    if (cudaMemsetAsync(dbias_ws, 0, dbias_elems * sizeof(float), stream) != cudaSuccess) {
      return 6;
    }
  }
  if (use_fast_b2) {
    const bool use_fa3_b2 =
        w8_fa3_b2_enabled() && (b2_mode == 0) && !use_gh &&
        (w8_fa3_b2_range_enabled()
             ? ((L >= 193 && L <= 224) ||
                (w8_fa3_b2_mid_enabled() && ((L >= 256 && L <= 272) || (L >= 320 && L <= 399))) ||
                (w8_fa3_b2_short_enabled() && L >= 128 && L <= 192) ||
                (L >= 400 && L <= 2048))
             : (L == 195 || L >= 400));
    const bool fa3_uses_rs64 = use_fa3_b2 && w8_fa3_b2_rs64_enabled() && (L >= 96 && L <= 256);
    const bool fa3_direct_dq =
        use_fa3_b2 && !fa3_uses_rs64 && (L <= 192);
    // Zero dq_ws BEFORE B3 only when an atomic-dQ kernel will run (keeps B3 -> FA3 B2 -> B1
    // PDL chain free of intervening memsets). Skip dq_ws memset when GH or direct-dQ FA3 runs.
    if (!use_gh) {
      if (!fa3_direct_dq) {
        if (cudaMemsetAsync(dq_ws, 0, static_cast<size_t>(L) * L * C * sizeof(bf), stream) != cudaSuccess) {
          return 6;
        }
      }
    }
    auto mk_io = [&](CUtensorMap* m, const void* p, const char* nm) {
      return tr ? make_pair_tma(m, p, L, 1, nm) : make_flat_pair_tma(m, p, T, nm);
    };
    auto mk_act = [&](CUtensorMap* m, const void* p, const char* nm) {
      return tr ? make_pair_tma(m, p, L, 0, nm) : make_flat_pair_tma(m, p, T, nm);
    };
    const bool seed_dy = !b1_2cta && (add_res != 0) && (add_dz == 0) && !has_drop;
    CUtensorMap dym{}, gm{}, om{}, wom{}, dom{}, dgm{}, dxm{};
    if (!mk_io(&dym, dy, "w8bp_dy") || !mk_act(&gm, g_buf, "w8bp_g") || !mk_act(&om, o_buf, "w8bp_o") ||
        !make_w128_full_map(&wom, static_cast<const bf*>(wo), "w8bp_wo") ||
        !mk_act(&dom, dO_ws, "w8bp_do") || !mk_act(&dgm, dG_ws, "w8bp_dg") ||
        (seed_dy && !mk_io(&dxm, dx_out, "w8bp_dx"))) {
      return 1;
    }
    const bool pdl_b = tc2::trunk::l2_pdl::pdl_enabled_cached();
    cudaError_t eb3;
    if (b3_2cta) {
      const int pgrid_b3 = std::min(nchunks, 2 * sms);
      float* dbz_ptr = fuse_dbias_zero ? dbias_ws : nullptr;
      const uint32_t dbz_vec4 = fuse_dbias_zero ? static_cast<uint32_t>(dbias_elems >> 2) : 0u;
      auto run_b3_2 = [&](auto kfn) -> cudaError_t {
        cudaError_t e = ensure_smem(kfn, w8_b3_2cta::SMEM, stream);
        if (e != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(
            dim3(pgrid_b3), dim3(w8_b3_2cta::THREADS), w8_b3_2cta::SMEM, stream, pdl_b, kfn,
            L, lse_ld, T, nchunks, tr, dym, gm, om, wom, dom, dgm, dxm,
            delta_ws, gb_f32, mask_u8, keep_u8, keep_rate_ptr, dbz_ptr, dbz_vec4);
      };
      const bool b3_noef_r = w15_b3_noef_r_enabled();
      eb3 = b3_noef_r
                ? (has_drop ? run_b3_2(w8_b3_2cta_kernel<true, false, true>)
                            : (seed_dy ? run_b3_2(w8_b3_2cta_kernel<false, true, true>)
                                       : run_b3_2(w8_b3_2cta_kernel<false, false, true>)))
                : (has_drop ? run_b3_2(w8_b3_2cta_kernel<true, false, false>)
                            : (seed_dy ? run_b3_2(w8_b3_2cta_kernel<false, true, false>)
                                       : run_b3_2(w8_b3_2cta_kernel<false, false, false>)));
    } else {
      auto run_b3 = [&](auto kfn) -> cudaError_t {
        cudaError_t e = ensure_smem(kfn, w8_b3p::SMEM, stream);
        if (e != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(
            dim3(pgrid), dim3(w8_b3p::THREADS), w8_b3p::SMEM, stream, pdl_b, kfn,
            L, lse_ld, T, nchunks, ntiles, tr, dym, gm, om, wom, dom, dgm, dxm,
            delta_ws, gb_f32, mask_u8, keep_u8, keep_rate_ptr);
      };
      eb3 = has_drop ? run_b3(w8_b3_flat_p_kernel<true, false>)
                     : (seed_dy ? run_b3(w8_b3_flat_p_kernel<false, true>)
                                : run_b3(w8_b3_flat_p_kernel<false, false>));
    }
    if (eb3 != cudaSuccess) return 6;

    cudaError_t eb2 = cudaSuccess;
    bool fa3_ran = false;
    if (use_fa3_b2) {
      const int rc_fa3 = tc2_fa3_sm90a_triattn_b2_prezeroed(
          /*dbias_prezeroed=*/1, /*dq_prezeroed=*/fa3_direct_dq ? 0 : 1,
          L, bias_ld, dbias_ld, lse_ld, mask_u8,
          q_buf, k_buf, v_buf, dO_ws, sbias_buf, lse_buf, delta_ws,
          dq_ws, dk_ws, dv_ws, dbias_ws, stream);
      if (rc_fa3 == 0) {
        fa3_ran = true;
      } else if (rc_fa3 != 2 && !(rc_fa3 == 1 && L > 640)) {
        // When linked against an FA3 TU still capped at kMaxL=640 (pre-W13-1 merge),
        // rc_fa3==1 indicates L>640 after all args were validated above; fall back to kr2_turbo.
        // Once FA3 lifts kMaxL to 2048, rc_fa3==0 upgrades L<=2048 to FA3 B2 automatically.
        return rc_fa3;
      }
    }
    if (fa3_ran) {
      eb2 = cudaSuccess;
    } else {
      // Build the 7 w8k_* TMA maps (and zero dq_ws if direct-dQ FA3 fell back) ONLY on fallback.
      if (fa3_direct_dq) {
        if (cudaMemsetAsync(dq_ws, 0, static_cast<size_t>(L) * L * C * sizeof(bf), stream) != cudaSuccess) {
          return 6;
        }
      }
      CUtensorMap cqm{}, cdom{}, ckm{}, cvm{}, cbm{}, dbm{}, cdqm{};
      if (!make_head_tma(&cqm, q_buf, L, "w8k_cq") ||
          !make_head_tma(&cdom, dO_ws, L, "w8k_cdo") ||
          !make_head_tma(&ckm, k_buf, L, "w8k_ck") ||
          !make_head_tma(&cvm, v_buf, L, "w8k_cv") ||
          !make_head_tma(&cdqm, dq_ws, L, "w8k_dq") ||
          !make_bias_tma_ld(&cbm, sbias_buf, L, bias_ld, "w8k_cb") ||
          !make_dbias_tma_ld(&dbm, dbias_ws, L, dbias_ld, "w8k_db")) {
        return 1;
      }
      const int nk_full = L / 64;
      const int rem_k = L - nk_full * 64;
      const bool use_no_kt = w8_no_ktail_enabled();
      const bool fold_kt = (rem_k >= 1 && rem_k <= 16) && !use_no_kt;
      const int kt_used = fold_kt ? nk_full : ((L + 63) / 64);
      const int qs_total = (L + 63) / 64;
      const int ng = (L + w8_kr2::KR - 1) / w8_kr2::KR;
      const int nt_k = (rem_k >= 1 && rem_k <= 16) ? ((rem_k <= 8) ? 8 : 16) : 0;
      if (use_gh) {
#ifdef TC2_TRUNK_SM90_TA_W8_ENABLE_GH
        const int ntasks = ng * NH;
        const int kgrid = std::min(ntasks, sms);
        auto run_gh = [&](auto qt_c) -> cudaError_t {
          constexpr int QTT = decltype(qt_c)::value;
          auto kfn = w8_b2_kr2_gh_kernel<QTT>;
          cudaError_t e = ensure_smem(kfn, w8_kr2_gh::SMEM, stream);
          if (e != cudaSuccess) return e;
          kfn<<<kgrid, w8_kr2_gh::THREADS, w8_kr2_gh::SMEM, stream>>>(
              L, bias_ld, lse_ld, kt_used, qs_total, ntasks, kScale * kLog2e, kScale,
              cqm, cdom, ckm, cvm, cbm, dbm, cdqm,
              lse_buf, delta_ws, mask_u8,
              static_cast<bf*>(dk_ws), static_cast<bf*>(dv_ws));
          return cudaGetLastError();
        };
        if (nt_k == 0) eb2 = run_gh(std::integral_constant<int, 0>{});
        else if (nt_k == 8) eb2 = run_gh(std::integral_constant<int, 8>{});
        else eb2 = run_gh(std::integral_constant<int, 16>{});
#endif
      } else {
        const int ntasks = ng * NH * kt_used;
        const int kgrid = std::min(ntasks, sms);
        auto run_kr2 = [&](auto qt_c) -> cudaError_t {
          constexpr int QTT = decltype(qt_c)::value;
          auto kfn = w8_b2_kr2_turbo_kernel<QTT>;
          cudaError_t e = ensure_smem(kfn, w8_kr2::SMEM, stream);
          if (e != cudaSuccess) return e;
          return tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(kgrid), dim3(w8_kr2::THREADS), w8_kr2::SMEM, stream, pdl_b, kfn,
              L, bias_ld, lse_ld, kt_used, qs_total, ntasks, kScale * kLog2e, kScale,
              cqm, cdom, ckm, cvm, cbm, dbm, cdqm,
              lse_buf, delta_ws, mask_u8,
              static_cast<bf*>(dk_ws), static_cast<bf*>(dv_ws));
        };
        if (nt_k == 0) eb2 = run_kr2(std::integral_constant<int, 0>{});
        else if (nt_k == 8) eb2 = run_kr2(std::integral_constant<int, 8>{});
        else eb2 = run_kr2(std::integral_constant<int, 16>{});
      }
      if (eb2 == cudaSuccess && fold_kt) {
        if (nt_k == 8) {
          w8_b2_ktail_tc_kernel<8><<<L * NH, 256, 0, stream>>>(
              L, bias_ld, dbias_ld, lse_ld, kScale * kLog2e, kScale,
              static_cast<const bf*>(q_buf), static_cast<const bf*>(dO_ws),
              static_cast<const bf*>(k_buf), static_cast<const bf*>(v_buf),
              static_cast<const bf*>(sbias_buf), lse_buf, delta_ws, mask_u8,
              dbias_ws, static_cast<bf*>(dq_ws), static_cast<bf*>(dk_ws), static_cast<bf*>(dv_ws),
              nk_full * 64);
        } else {
          w8_b2_ktail_tc_kernel<16><<<L * NH, 256, 0, stream>>>(
              L, bias_ld, dbias_ld, lse_ld, kScale * kLog2e, kScale,
              static_cast<const bf*>(q_buf), static_cast<const bf*>(dO_ws),
              static_cast<const bf*>(k_buf), static_cast<const bf*>(v_buf),
              static_cast<const bf*>(sbias_buf), lse_buf, delta_ws, mask_u8,
              dbias_ws, static_cast<bf*>(dq_ws), static_cast<bf*>(dk_ws), static_cast<bf*>(dv_ws),
              nk_full * 64);
        }
        eb2 = cudaGetLastError();
      }
    }
    if (eb2 != cudaSuccess) return 6;

    CUtensorMap hd0{}, hd1{}, hd2{}, hd3{}, xm{}, wm4{}, pmap{};
    if (!mk_act(&hd0, dq_ws, "w8h_dq") || !mk_act(&hd1, dk_ws, "w8h_dk") ||
        !mk_act(&hd2, dv_ws, "w8h_dv") || !mk_act(&hd3, dG_ws, "w8h_dg") ||
        !mk_io(&xm, x, "w8h_x") || !mk_io(&pmap, dx_out, "w8h_p") ||
        !(b1_2cta ? make_w4_b1_map(&wm4, static_cast<const bf*>(w4), "w8h2_w4")
                  : make_w4_b1p_map(&wm4, static_cast<const bf*>(w4), "w8hp_w4"))) {
      return 1;
    }
    cudaError_t eb1;
    if (b1_2cta) {
      if (w8_v2_b1b3_enabled()) {
        const int b1_grid = w15_b1_p264_enabled() ? std::min(ntiles, 2 * sms) : ntiles;
        auto run_b1_v2 = [&](auto kfn) -> cudaError_t {
          cudaError_t e = ensure_smem(kfn, w8_b1_v2::SMEM, stream);
          if (e != cudaSuccess) return e;
          return tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(b1_grid), dim3(w8_b1_v2::THREADS), w8_b1_v2::SMEM, stream, pdl_b, kfn,
              L, dbias_ld, T, nchunks, ntiles, eps, tr,
              hd0, hd1, hd2, hd3, xm, wm4, pmap,
              static_cast<const bf*>(dy), static_cast<const bf*>(dx_out),
              dbias_ws, wb_f32, gamma, mask_u8);
        };
        if (add_res)
          eb1 = add_dz ? run_b1_v2(w8_b1_bm128_v2_kernel<true, true>) : run_b1_v2(w8_b1_bm128_v2_kernel<true, false>);
        else
          eb1 = add_dz ? run_b1_v2(w8_b1_bm128_v2_kernel<false, true>) : run_b1_v2(w8_b1_bm128_v2_kernel<false, false>);
      } else {
        auto run_b1_2 = [&](auto kfn) -> cudaError_t {
          cudaError_t e = ensure_smem(kfn, w8_b1::SMEM, stream);
          if (e != cudaSuccess) return e;
          return tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3(ntiles), dim3(w8_b1::THREADS), w8_b1::SMEM, stream, pdl_b, kfn,
              L, dbias_ld, T, nchunks, ntiles, eps, tr,
              hd0, hd1, hd2, hd3, xm, wm4, pmap,
              static_cast<const bf*>(dy), static_cast<const bf*>(dx_out),
              dbias_ws, wb_f32, gamma, mask_u8);
        };
        if (add_res)
          eb1 = add_dz ? run_b1_2(w8_b1_bm128_kernel<true, true>) : run_b1_2(w8_b1_bm128_kernel<true, false>);
        else
          eb1 = add_dz ? run_b1_2(w8_b1_bm128_kernel<false, true>) : run_b1_2(w8_b1_bm128_kernel<false, false>);
      }
    } else {
      auto run_b1p = [&](auto kfn) -> cudaError_t {
        cudaError_t e = ensure_smem(kfn, w8_b1p::SMEM, stream);
        if (e != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(
            dim3(pgrid), dim3(w8_b1p::THREADS), w8_b1p::SMEM, stream, pdl_b, kfn,
            L, dbias_ld, T, nchunks, ntiles, eps, tr,
            hd0, hd1, hd2, hd3, xm, wm4, pmap,
            static_cast<const bf*>(dy), static_cast<const bf*>(dx_out),
            dbias_ws, wb_f32, gamma, mask_u8);
      };
      if (add_res)
        eb1 = add_dz ? run_b1p(w8_b1_flat_p_kernel<true, true, false>)
                     : (seed_dy ? run_b1p(w8_b1_flat_p_kernel<true, false, true>)
                                : run_b1p(w8_b1_flat_p_kernel<true, false, false>));
      else
        eb1 = add_dz ? run_b1p(w8_b1_flat_p_kernel<false, true, false>)
                     : run_b1p(w8_b1_flat_p_kernel<false, false, false>);
    }
    return (eb1 == cudaSuccess) ? 0 : 6;
  }

  CUtensorMap dym{}, gm{}, om{}, wom{}, dom{}, dgm{}, cqm{}, cqp_m{}, ckm{}, cvm{}, cbm{}, cdom{}, dbm{};
  if (!make_pair_tma(&dym, dy, L, tr, "w8b_dy") ||
      !make_pair_tma(&gm, g_buf, L, 0, "w8b_g") ||
      !make_pair_tma(&om, o_buf, L, 0, "w8b_o") ||
      !make_w128_full_map(&wom, static_cast<const bf*>(wo), "w8b_wo") ||
      !make_pair_tma(&dom, dO_ws, L, 0, "w8b_do") ||
      !make_pair_tma(&dgm, dG_ws, L, 0, "w8b_dg") ||
      !make_head_tma(&cqm, q_buf, L, "w8b_cq") ||
      !make_pair_tma(&cqp_m, q_buf, L, 0, "w8b_qp") ||
      !make_head_tma(&ckm, k_buf, L, "w8b_ck") ||
      !make_head_tma(&cvm, v_buf, L, "w8b_cv") ||
      !make_head_tma(&cdom, dO_ws, L, "w8b_cdo") ||
      !make_dbias_tma_ld(&dbm, dbias_ws, L, dbias_ld, "w8b_db")) {
    return 1;
  }
  if ((bias_ld & 7) == 0) {
    if (!make_bias_tma_ld(&cbm, sbias_buf, L, bias_ld, "w8b_cb")) return 1;
  }

  int nk_full = 0, tail_n = 0, rem = 0, used = 0;
  bool fold = false;
  resolve_tiles(L, &nk_full, &tail_n, &rem, &used, &fold);

  cudaError_t e1 = dispatch_dq_b3(
      has_drop, L, bias_ld, lse_ld, used, nk_full, tail_n, rem, fold, tr,
      dym, gm, om, wom, dom, dgm, cqm, cqp_m, ckm, cvm, cbm,
      static_cast<const bf*>(dy), static_cast<const bf*>(g_buf), static_cast<const bf*>(o_buf),
      static_cast<const bf*>(q_buf), static_cast<const bf*>(k_buf), static_cast<const bf*>(v_buf),
      static_cast<const bf*>(sbias_buf),
      static_cast<bf*>(dO_ws), static_cast<bf*>(dG_ws), static_cast<bf*>(dq_ws),
      lse_buf, delta_ws, gb_f32, mask_u8, keep_u8, keep_rate_ptr, stream);
  if (e1 != cudaSuccess) return 6;

  cudaError_t e2 = dispatch_dkv_r4(
      L, bias_ld, dbias_ld, lse_ld, used, nk_full, tail_n, rem, fold,
      cqm, cdom, ckm, cvm, cbm, dbm,
      static_cast<const bf*>(q_buf), static_cast<const bf*>(dO_ws),
      static_cast<const bf*>(k_buf), static_cast<const bf*>(v_buf),
      static_cast<const bf*>(sbias_buf),
      lse_buf, delta_ws, mask_u8, dbias_ws,
      static_cast<bf*>(dk_ws), static_cast<bf*>(dv_ws), stream);
  if (e2 != cudaSuccess) return 6;

  auto mk_io = [&](CUtensorMap* m, const void* p, const char* nm) {
    return tr ? make_pair_tma(m, p, L, 1, nm) : make_flat_pair_tma(m, p, T, nm);
  };
  auto mk_act = [&](CUtensorMap* m, const void* p, const char* nm) {
    return tr ? make_pair_tma(m, p, L, 0, nm) : make_flat_pair_tma(m, p, T, nm);
  };
  CUtensorMap hd0{}, hd1{}, hd2{}, hd3{}, xm{}, wm4{}, pmap{};
  if (!mk_act(&hd0, dq_ws, "w8h_dq") || !mk_act(&hd1, dk_ws, "w8h_dk") ||
      !mk_act(&hd2, dv_ws, "w8h_dv") || !mk_act(&hd3, dG_ws, "w8h_dg") ||
      !mk_io(&xm, x, "w8h_x") || !mk_io(&pmap, dx_out, "w8h_p") ||
      !make_w4_b1p_map(&wm4, static_cast<const bf*>(w4), "w8h_w4")) {
    return 1;
  }
  auto run_b1 = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, w8_b1p::SMEM, stream);
    if (e != cudaSuccess) return e;
    kfn<<<pgrid, w8_b1p::THREADS, w8_b1p::SMEM, stream>>>(
        L, dbias_ld, T, nchunks, ntiles, eps, tr,
        hd0, hd1, hd2, hd3, xm, wm4, pmap,
        static_cast<const bf*>(dy), static_cast<const bf*>(dx_out),
        dbias_ws, wb_f32, gamma, mask_u8);
    return cudaGetLastError();
  };
  cudaError_t e3;
  if (add_res)
    e3 = add_dz ? run_b1(w8_b1_flat_p_kernel<true, true, false>) : run_b1(w8_b1_flat_p_kernel<true, false, false>);
  else
    e3 = add_dz ? run_b1(w8_b1_flat_p_kernel<false, true, false>) : run_b1(w8_b1_flat_p_kernel<false, false, false>);
  return (e3 == cudaSuccess) ? 0 : 6;
}
