// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
//
// Internal sm_90a TU for W14-3 (`w14_f1_qkv_p` + 264-CTA persistent `sWo`-pinned `F2F3`).
// All cross-TU entry points use hidden visibility so libtc2_trunk_sm90a_ffi keeps exp=96.
#include "afm_env.hpp"
#include "triattn_sm90a_fwd_ws.cuh"
#include "../../core/tc2_l2_pdl.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace tc2::sm90a_fwd_ws {
namespace {

using namespace ta;

inline bool w14_tma_pool_enabled() noexcept {
  static const bool on = [] {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_W8_V2_TMA_POOL", "TC2_TRUNK_SM90_W8_V2_TMA_POOL");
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
// Intentionally leaked mutex-guarded bounded TMA descriptor pool (capture-safe).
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
  if (!w14_tma_pool_enabled()) return build(out);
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
  std::lock_guard<std::mutex> lk(tma_pool_mu());
  auto& pool = tma_pool();
  if (pool.size() >= 65536u) {
    *out = built;
    return true;
  }
  auto [it, ins] = pool.emplace(key, built);
  (void)ins;
  *out = it->second;
  return true;
}

inline bool make_flat_pair_tma(CUtensorMap* out, const void* p, int T, const char* what) {
  return tma_pool_get(10, p, T, 128, 0, out, [&](CUtensorMap* m) {
    return make_map<2>(m, p, {128, static_cast<uint64_t>(T)}, {128}, {64, 64},
                       CU_TENSOR_MAP_SWIZZLE_128B, what);
  });
}
inline bool make_pair_tma(CUtensorMap* out, const void* p, int L, int tr, const char* what) {
  return tma_pool_get(11, p, L, 128, tr ? 1 : 0, out, [&](CUtensorMap* m) {
    const uint64_t l64 = static_cast<uint64_t>(L);
    if (!tr) {
      return make_map<3>(m, p, {128, l64, l64}, {128, l64 * 128}, {64, 64, 1},
                         CU_TENSOR_MAP_SWIZZLE_128B, what);
    }
    return make_map<4>(m, p, {128, l64, l64, 1}, {l64 * 128, 128, l64 * l64 * 128}, {64, 64, 1, 1},
                       CU_TENSOR_MAP_SWIZZLE_128B, what);
  });
}
inline bool make_head_tma(CUtensorMap* out, const void* p, int L, const char* what) {
  return tma_pool_get(12, p, L, 128, 0, out, [&](CUtensorMap* m) {
    const uint64_t l64 = static_cast<uint64_t>(L);
    return make_map<3>(m, p, {128, l64, l64}, {128, l64 * 128}, {32, 64, 1},
                       CU_TENSOR_MAP_SWIZZLE_64B, what);
  });
}
inline bool make_bias_tma_ld(CUtensorMap* out, const void* p, int L, int bias_ld, const char* what) {
  return tma_pool_get(13, p, L, bias_ld, 0, out, [&](CUtensorMap* m) {
    const uint64_t ld64 = static_cast<uint64_t>(bias_ld);
    const uint64_t l64 = static_cast<uint64_t>(L);
    return make_map<3>(m, p, {ld64, l64, 4}, {ld64, l64 * ld64}, {64, 64, 1},
                       CU_TENSOR_MAP_SWIZZLE_128B, what);
  });
}
inline bool make_w4_128_map(CUtensorMap* out, const void* w, const char* what) {
  return tma_pool_get(14, w, 512, 128, 0, out, [&](CUtensorMap* m) {
    return make_map<2>(m, w, {128, 512}, {128}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, what);
  });
}
inline bool make_wb_map(CUtensorMap* out, const void* w, const char* what) {
  return tma_pool_get(15, w, 16, 128, 0, out, [&](CUtensorMap* m) {
    return make_map<2>(m, w, {128, 16}, {128}, {64, 16}, CU_TENSOR_MAP_SWIZZLE_128B, what);
  });
}
inline bool make_w128_full_map(CUtensorMap* out, const void* w, const char* what) {
  return tma_pool_get(16, w, 128, 128, 0, out, [&](CUtensorMap* m) {
    return make_map<2>(m, w, {128, 128}, {128}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, what);
  });
}

inline int tail_bucket(int rem) noexcept {
  if (rem <= 0) return 0;
  if (rem <= 16) return 16;
  if (rem <= 32) return 32;
  return 64;
}

inline bool w16_fwd_enabled() noexcept {
  static const bool on = [] {
    const char* v = ariax_formers::afm_getenv("AFM_SM90_TA_FWD_W16", "TC2_TRUNK_SM90_TA_FWD_W16");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}

template <bool SAVE_O, bool SAVE_LSE, bool HAS_DROP, bool HAS_MASK, bool RECOMP_G>
cudaError_t warm_wopin_tails() {
  cudaError_t e;
  if ((e = ensure_smem(w14_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 0,  HAS_MASK, RECOMP_G>, WopinLayout::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(w14_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 16, HAS_MASK, RECOMP_G>, WopinLayout::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(w14_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 32, HAS_MASK, RECOMP_G>, WopinLayout::SMEM)) != cudaSuccess) return e;
  if ((e = ensure_smem(w14_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 64, HAS_MASK, RECOMP_G>, WopinLayout::SMEM)) != cudaSuccess) return e;
  if constexpr (!RECOMP_G) {
    if (w16_fwd_enabled()) {
      if ((e = ensure_smem(w16_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 0,  HAS_MASK>, WopinLayout::SMEM)) != cudaSuccess) return e;
      if ((e = ensure_smem(w16_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 16, HAS_MASK>, WopinLayout::SMEM)) != cudaSuccess) return e;
      if ((e = ensure_smem(w16_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 32, HAS_MASK>, WopinLayout::SMEM)) != cudaSuccess) return e;
      if ((e = ensure_smem(w16_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 64, HAS_MASK>, WopinLayout::SMEM)) != cudaSuccess) return e;
    }
  }
  return cudaSuccess;
}

template <bool SAVE_O, bool SAVE_LSE, bool HAS_DROP, bool RECOMP_G>
cudaError_t warm_wopin_mask() {
  cudaError_t e;
  if ((e = warm_wopin_tails<SAVE_O, SAVE_LSE, HAS_DROP, false, RECOMP_G>()) != cudaSuccess) return e;
  if ((e = warm_wopin_tails<SAVE_O, SAVE_LSE, HAS_DROP, true,  RECOMP_G>()) != cudaSuccess) return e;
  return cudaSuccess;
}

template <bool SAVE_O, bool SAVE_LSE, bool HAS_DROP, bool HAS_MASK, bool RECOMP_G>
cudaError_t launch_wopin_tail(
    int tb, int grid,
    int L, int bias_ld, int lse_ld, int nk_total, int nk_full, int rem, int tr,
    float scl, float eps,
    const CUtensorMap& qmap, const CUtensorMap& kmap, const CUtensorMap& vmap,
    const CUtensorMap& bmap, const CUtensorMap& gmap, const CUtensorMap& wgmap,
    const CUtensorMap& womap, const CUtensorMap& omap, const CUtensorMap& xmap,
    const CUtensorMap& ymap,
    bf* o_raw, bf* y_raw, float* lse,
    const float* lnw, const float* lnb, const float* gb, const float* bo,
    const uint8_t* mask_u8, const uint8_t* keep_u8, const float* kr_ptr,
    cudaStream_t stream) {
  const bool pdl_on = tc2::trunk::l2_pdl::pdl_enabled_cached();
  if constexpr (!RECOMP_G) {
    const bool use_w16 =
        w16_fwd_enabled() &&
        (!HAS_DROP || ((reinterpret_cast<uintptr_t>(keep_u8) & 1u) == 0u));
    if (use_w16) {
      auto run16 = [&](auto kfn) -> cudaError_t {
        cudaError_t e = ensure_smem(kfn, WopinLayout::SMEM, stream);
        if (e != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(
            dim3(grid), dim3(256), WopinLayout::SMEM, stream, pdl_on, kfn,
            L, bias_ld, lse_ld, nk_total, nk_full, rem, tr, scl, eps,
            qmap, kmap, vmap, bmap, gmap, womap, omap, xmap, ymap,
            o_raw, y_raw, lse, gb, bo, mask_u8, keep_u8, kr_ptr);
      };
      if (tb == 0)  return run16(w16_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 0,  HAS_MASK>);
      if (tb == 16) return run16(w16_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 16, HAS_MASK>);
      if (tb == 32) return run16(w16_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 32, HAS_MASK>);
      return run16(w16_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 64, HAS_MASK>);
    }
  }
  auto run = [&](auto kfn) -> cudaError_t {
    cudaError_t e = ensure_smem(kfn, WopinLayout::SMEM, stream);
    if (e != cudaSuccess) return e;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(
        dim3(grid), dim3(256), WopinLayout::SMEM, stream, pdl_on, kfn,
        L, bias_ld, lse_ld, nk_total, nk_full, rem, tr, scl, eps,
        qmap, kmap, vmap, bmap, gmap, wgmap, womap, omap, xmap, ymap,
        o_raw, y_raw, lse, lnw, lnb, gb, bo, mask_u8, keep_u8, kr_ptr);
  };
  if (tb == 0)  return run(w14_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 0,  HAS_MASK, RECOMP_G>);
  if (tb == 16) return run(w14_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 16, HAS_MASK, RECOMP_G>);
  if (tb == 32) return run(w14_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 32, HAS_MASK, RECOMP_G>);
  return run(w14_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, true, HAS_DROP, 64, HAS_MASK, RECOMP_G>);
}

}  // namespace
}  // namespace tc2::sm90a_fwd_ws

#define TC2_W14_HIDDEN __attribute__((visibility("hidden")))

extern "C" TC2_W14_HIDDEN int tc2_w14_ta_fwd_ws_warmup() {
  using namespace tc2::sm90a_fwd_ws;
  using namespace tc2::sm90a_fwd_ws::ta;
  cudaError_t e;
  if ((e = ensure_smem(w14_f1_qkv_p_kernel<false, false>, w14_f1p::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_wopin_mask<false, false, false, false>()) != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_wopin_mask<false, false, true,  false>()) != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_wopin_mask<false, false, false, true>())  != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_wopin_mask<false, false, true,  true>())  != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_wopin_mask<true,  true,  false, false>()) != cudaSuccess) return static_cast<int>(e);
  if ((e = warm_wopin_mask<true,  true,  true,  false>()) != cudaSuccess) return static_cast<int>(e);
  return 0;
}

extern "C" TC2_W14_HIDDEN int tc2_w14_ta_f1_qkv(
    int L, int bias_ld, int T, int nchunks, int ntiles, float eps, int tr,
    const void* x, const void* w4, const void* wb16,
    const float* gamma, const float* beta, const uint8_t* mask_u8,
    void* q_buf, void* k_buf, void* v_buf, void* sbias_buf,
    const int* any_live_arg, void* stream_p) {
  using namespace tc2::sm90a_fwd_ws;
  using namespace tc2::sm90a_fwd_ws::ta;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int pgrid = std::min(ntiles, sm_count(dev));
  CUtensorMap xm{}, wm{}, wbm{}, qm{}, km{}, vm{};
  auto mk_io = [&](CUtensorMap* m, const void* p, const char* nm) {
    return tr ? make_pair_tma(m, p, L, 1, nm) : make_flat_pair_tma(m, p, T, nm);
  };
  auto mk_act = [&](CUtensorMap* m, const void* p, const char* nm) {
    return tr ? make_pair_tma(m, p, L, 0, nm) : make_flat_pair_tma(m, p, T, nm);
  };
  if (!mk_io(&xm, x, "w14_x") || !mk_act(&qm, q_buf, "w14_q") ||
      !mk_act(&km, k_buf, "w14_k") || !mk_act(&vm, v_buf, "w14_v") ||
      !make_w4_128_map(&wm, w4, "w14_w4") || !make_wb_map(&wbm, wb16, "w14_wb")) {
    return 1;
  }
  cudaStream_t stream = static_cast<cudaStream_t>(stream_p);
  cudaError_t e = ensure_smem(w14_f1_qkv_p_kernel<false, false>, w14_f1p::SMEM, stream);
  if (e != cudaSuccess) return static_cast<int>(e);
  const bool pdl_on = tc2::trunk::l2_pdl::pdl_enabled_cached();
  e = tc2::trunk::l2_pdl::launch_kernel_pdl(
      dim3(pgrid), dim3(w14_f1p::THREADS), w14_f1p::SMEM, stream, pdl_on,
      w14_f1_qkv_p_kernel<false, false>,
      L, bias_ld, T, nchunks, ntiles, eps, kInvScale, tr, xm, wm, wbm,
      gamma, beta, mask_u8, qm, km, vm, static_cast<bf*>(sbias_buf),
      any_live_arg, nullptr, 0);
  return (e == cudaSuccess) ? 0 : 6;
}

extern "C" TC2_W14_HIDDEN int tc2_w14_ta_f2f3_wopin(
    int save_o, int has_drop, int recomp_g,
    int L, int bias_ld, int lse_ld, int tr, float eps,
    const void* q_buf, const void* k_buf, const void* v_buf,
    const void* bias_src, const void* g_buf, const void* w4, const void* wo,
    const void* x, void* o_buf, void* out, float* lse_buf,
    const float* gamma, const float* beta, const float* gb_f32, const float* bo_f32,
    const uint8_t* mask_u8, const uint8_t* keep_u8, const float* keep_rate_ptr,
    void* stream_p) {
  using namespace tc2::sm90a_fwd_ws;
  using namespace tc2::sm90a_fwd_ws::ta;
  if (save_o && recomp_g) return 1;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int nk_full = L / 64;
  const int rem = L - nk_full * 64;
  const int nk_total = nk_full + (rem > 0 ? 1 : 0);
  const int tb = tail_bucket(rem);
  const int max_ctas = sm_count(dev) * 2;
  const int grid = std::min(L * nk_total, max_ctas);
  const bool hd = (mask_u8 != nullptr);

  CUtensorMap qm{}, km{}, vm{}, bm{}, gm{}, wgm{}, wom{}, om{}, xm{}, ym{};
  if (!make_head_tma(&qm, q_buf, L, "w14_cq") ||
      !make_head_tma(&km, k_buf, L, "w14_ck") ||
      !make_head_tma(&vm, v_buf, L, "w14_cv") ||
      !make_bias_tma_ld(&bm, bias_src, L, bias_ld, "w14_cb") ||
      !make_w128_full_map(&wom, wo, "w14_wo") ||
      !make_pair_tma(&xm, x, L, tr, "w14_px") ||
      !make_pair_tma(&ym, out, L, tr, "w14_py")) {
    return 1;
  }
  if (recomp_g) {
    const bf* wg_ptr = static_cast<const bf*>(w4) + 3 * C * C;
    if (!make_w128_full_map(&wgm, wg_ptr, "w14_wg")) return 1;
  } else {
    if (!make_pair_tma(&gm, g_buf, L, 0, "w14_pg")) return 1;
  }
  if (save_o) {
    if (!make_pair_tma(&om, o_buf, L, 0, "w14_co")) return 1;
  }

  const float scl = kScale * kLog2e;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_p);
  cudaError_t e = cudaSuccess;
  auto go = [&](auto save_c, auto drop_c, auto mask_c, auto rec_c) {
    return launch_wopin_tail<decltype(save_c)::value, decltype(save_c)::value,
                             decltype(drop_c)::value, decltype(mask_c)::value,
                             decltype(rec_c)::value>(
        tb, grid, L, bias_ld, lse_ld, nk_total, nk_full, rem, tr, scl, eps,
        qm, km, vm, bm, gm, wgm, wom, om, xm, ym,
        static_cast<bf*>(o_buf), static_cast<bf*>(out), lse_buf,
        gamma, beta, gb_f32, bo_f32, mask_u8, keep_u8, keep_rate_ptr, stream);
  };
  if (save_o) {
    if (has_drop) e = hd ? go(std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{})
                         : go(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
    else          e = hd ? go(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{})
                         : go(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
  } else if (recomp_g) {
    if (has_drop) e = hd ? go(std::false_type{}, std::true_type{}, std::true_type{}, std::true_type{})
                         : go(std::false_type{}, std::true_type{}, std::false_type{}, std::true_type{});
    else          e = hd ? go(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{})
                         : go(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});
  } else {
    if (has_drop) e = hd ? go(std::false_type{}, std::true_type{}, std::true_type{}, std::false_type{})
                         : go(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
    else          e = hd ? go(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{})
                         : go(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
  }
  return (e == cudaSuccess) ? 0 : 6;
}
