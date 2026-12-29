// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Production Hopper sm_90a TriAttn B2 ABI (exact-BF16 winners: fa3_b2_kr2_bk128,
// fa3_b2_kr1_bk256 for L <= 256, and fa3_b2_rs64 opt-in via TC2_TRUNK_SM90_FA3_B2_RS64=1 / mode=3).
#include "triattn_sm90a_fa3.cuh"
#include "../../core/tc2_l2_pdl.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace tc2::sm90a_fa3 {
namespace b2_ws {
__attribute__((weak)) int warmup();
__attribute__((weak)) int try_launch(
    int dev, int sms, int L, int bias_ld, int dbias_ld, int lse_ld,
    const uint8_t* mask_u8,
    const CUtensorMap& qm, const CUtensorMap& dm, const CUtensorMap& km,
    const CUtensorMap& vm, const CUtensorMap& bm, const CUtensorMap& dbm,
    const CUtensorMap& dqm,
    const float* lse_buf, const float* delta_buf,
    void* dq_out, void* dk_out, void* dv_out, float* dbias_out,
    bool dbias_prezeroed, bool dq_prezeroed, cudaStream_t stream);
}  // namespace b2_ws
namespace {

using namespace ta;

inline bool fa3_tma_pool_enabled() noexcept {
  static const bool on = [] {
    const char* s = std::getenv("TC2_TRUNK_SM90_FA3_TMA_POOL");
    return !(s != nullptr && s[0] == '0' && s[1] == '\0');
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
    int dev, int kind, const void* ptr, int dim0, int dim1, int extra,
    CUtensorMap* out, BuildFn&& build) {
  if (!fa3_tma_pool_enabled()) return build(out);
  const TmaKey key{dev, kind, reinterpret_cast<uintptr_t>(ptr), dim0, dim1, extra};
  try {
    std::lock_guard<std::mutex> lk(tma_pool_mu());
    auto& pool = tma_pool();
    auto it = pool.find(key);
    if (it != pool.end()) {
      *out = it->second;
      return true;
    }
  } catch (...) {
    return build(out);
  }
  CUtensorMap built{};
  if (!build(&built)) return false;
  try {
    std::lock_guard<std::mutex> lk(tma_pool_mu());
    auto& pool = tma_pool();
    if (pool.size() >= 32768u) pool.clear();
    pool.emplace(key, built);
  } catch (...) {
    // Best-effort cache: return the already-encoded descriptor without throwing across C ABI.
  }
  *out = built;
  return true;
}

inline bool make_head_tma(int dev, CUtensorMap* out, const void* ptr, int L, const char* nm) {
  return tma_pool_get(dev, 1, ptr, L, L, 0, out, [&](CUtensorMap* o) {
    const uint64_t l64 = static_cast<uint64_t>(L);
    return make_map<3>(o, ptr, {static_cast<uint64_t>(C), l64, l64},
                       {static_cast<uint64_t>(C), l64 * C}, {32, 64, 1},
                       CU_TENSOR_MAP_SWIZZLE_64B, nm);
  });
}
inline bool make_bias_tma_ld(int dev, CUtensorMap* out, const void* ptr, int L, int bias_ld, const char* nm) {
  return tma_pool_get(dev, 2, ptr, L, bias_ld, NH, out, [&](CUtensorMap* o) {
    const uint64_t l64 = static_cast<uint64_t>(L), ld64 = static_cast<uint64_t>(bias_ld);
    return make_map<3>(o, ptr, {ld64, l64, static_cast<uint64_t>(NH)},
                       {ld64, l64 * ld64}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm);
  });
}
inline bool make_dbias_tma_ld(int dev, CUtensorMap* out, const void* ptr, int L, int dbias_ld, const char* nm) {
  return tma_pool_get(dev, 3, ptr, L, dbias_ld, NH, out, [&](CUtensorMap* o) {
    const uint64_t l64 = static_cast<uint64_t>(L), ld64 = static_cast<uint64_t>(dbias_ld);
    return make_map<3>(o, ptr, {l64, l64, static_cast<uint64_t>(NH)},
                       {ld64, l64 * ld64}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, nm,
                       CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4);
  });
}

inline bool rs64_enabled() noexcept {
  static const bool on = [] {
    const char* s = std::getenv("TC2_TRUNK_SM90_FA3_B2_RS64");
    return (s && s[0] == '1' && s[1] == '\0');
  }();
  return on;
}

inline int rs64_splits(int L, int nq_tiles, int sms) noexcept {
  const int64_t ntiles = static_cast<int64_t>(nq_tiles) * nq_tiles * NH;
  const int64_t target = 2LL * std::max(1, sms);
  int64_t sp = 1;
  if (nq_tiles <= 4) {
    sp = std::max<int64_t>(1, target / ntiles);
  } else if (nq_tiles <= 8) {
    sp = std::min<int64_t>(4, std::max<int64_t>(2, (4LL * target) / ntiles));
  } else {
    sp = 3;
  }
  return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(sp, L)));
}

template <bool EDGE_MASK, bool HAS_DEAD>
inline cudaError_t launch_rs64(
    int L, int lse_ld, int nq_tiles, int n_splits,
    const CUtensorMap& qm, const CUtensorMap& dm, const CUtensorMap& km,
    const CUtensorMap& vm, const CUtensorMap& bm, const CUtensorMap& dbm,
    const CUtensorMap& dqm, const CUtensorMap& dkm, const CUtensorMap& dvm,
    const float* lse_buf, const float* delta_buf, const uint8_t* mask_u8,
    void* dq_out, void* dk_out, void* dv_out, float* dbias_out,
    int dbias_ld, bool dbias_prezeroed, bool dq_prezeroed, cudaStream_t stream) {
  auto kfn = fa3_b2_rs64_kernel<EDGE_MASK, HAS_DEAD>;
  cudaError_t e = ensure_smem(kfn, fa3_b2_rs64::SMEM, stream);
  if (e != cudaSuccess) return e;
  const size_t q_bytes = static_cast<size_t>(L) * L * C * sizeof(bf);
  if (!dbias_prezeroed &&
      (e = cudaMemsetAsync(dbias_out, 0, static_cast<size_t>(NH) * L * dbias_ld * sizeof(float), stream)) != cudaSuccess) {
    return e;
  }
  if (!dq_prezeroed && (e = cudaMemsetAsync(dq_out, 0, q_bytes, stream)) != cudaSuccess) return e;
  if ((e = cudaMemsetAsync(dk_out, 0, q_bytes, stream)) != cudaSuccess) return e;
  if ((e = cudaMemsetAsync(dv_out, 0, q_bytes, stream)) != cudaSuccess) return e;
  const int grid = nq_tiles * nq_tiles * NH * n_splits;
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  return tc2::trunk::l2_pdl::launch_kernel_pdl(
      dim3(grid), dim3(128), fa3_b2_rs64::SMEM, stream, pdl, kfn,
      L, lse_ld, nq_tiles, n_splits, kScale * kLog2e, kScale,
      qm, dm, km, vm, bm, dbm, dqm, dkm, dvm,
      lse_buf, delta_buf, mask_u8);
}

inline int resolve_qt_tail(int rem) noexcept {
  if (rem == 0) return 0;
  if (rem <= 8) return 8;
  if (rem <= 16) return 16;
  return 64;
}

template <int QT_TAIL, bool HAS_DEAD>
inline cudaError_t launch_kr2(
    int L, int lse_ld, int kg2, int qt_full, int rem, int nt2, int grid,
    const CUtensorMap& qm, const CUtensorMap& dm, const CUtensorMap& km,
    const CUtensorMap& vm, const CUtensorMap& bm, const CUtensorMap& dbm,
    const CUtensorMap& dqm, const float* lse_buf, const float* delta_buf,
    const uint8_t* mask_u8, void* dq_out, void* dk_out, void* dv_out, float* dbias_out,
    int dbias_ld, bool dbias_prezeroed, bool dq_prezeroed, cudaStream_t stream) {
  auto kfn = fa3_b2_kr2_bk128_kernel<QT_TAIL, HAS_DEAD>;
  cudaError_t e = ensure_smem(kfn, fa3_b2_k2::SMEM, stream);
  if (e != cudaSuccess) return e;
  if (!dbias_prezeroed &&
      (e = cudaMemsetAsync(dbias_out, 0, static_cast<size_t>(NH) * L * dbias_ld * sizeof(float), stream)) != cudaSuccess) {
    return e;
  }
  if (!dq_prezeroed &&
      (e = cudaMemsetAsync(dq_out, 0, static_cast<size_t>(L) * L * C * sizeof(bf), stream)) != cudaSuccess) {
    return e;
  }
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  return tc2::trunk::l2_pdl::launch_kernel_pdl(
      dim3(grid), dim3(256), fa3_b2_k2::SMEM, stream, pdl, kfn,
      L, lse_ld, kg2, qt_full, rem, nt2, kScale * kLog2e, kScale,
      qm, dm, km, vm, bm, dbm, dqm,
      lse_buf, delta_buf, mask_u8, static_cast<bf*>(dk_out), static_cast<bf*>(dv_out));
}

template <int QT_TAIL, bool HAS_DEAD>
inline cudaError_t launch_kr1(
    int L, int lse_ld, int qt_full, int rem, int nt4, int grid,
    const CUtensorMap& qm, const CUtensorMap& dm, const CUtensorMap& km,
    const CUtensorMap& vm, const CUtensorMap& bm, const CUtensorMap& dbm,
    const CUtensorMap& dqm, const float* lse_buf, const float* delta_buf,
    const uint8_t* mask_u8, void* dq_out, void* dk_out, void* dv_out, float* dbias_out,
    int dbias_ld, bool dbias_prezeroed, cudaStream_t stream) {
  auto kfn = fa3_b2_kr1_bk256_kernel<QT_TAIL, HAS_DEAD>;
  cudaError_t e = ensure_smem(kfn, fa3_b2_k1::SMEM, stream);
  if (e != cudaSuccess) return e;
  if (!dbias_prezeroed &&
      (e = cudaMemsetAsync(dbias_out, 0, static_cast<size_t>(NH) * L * dbias_ld * sizeof(float), stream)) != cudaSuccess) {
    return e;
  }
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  return tc2::trunk::l2_pdl::launch_kernel_pdl(
      dim3(grid), dim3(512), fa3_b2_k1::SMEM, stream, pdl, kfn,
      L, lse_ld, qt_full, rem, nt4, kScale * kLog2e, kScale,
      qm, dm, km, vm, bm, dbm, dqm,
      lse_buf, delta_buf, mask_u8,
      static_cast<bf*>(dk_out), static_cast<bf*>(dv_out), static_cast<bf*>(dq_out));
}

// mode: 0 = auto (rs64 default-OFF to avoid BF16 tile-partial cancellation;
//       TC2_TRUNK_SM90_FA3_B2_RS64=1 opts in for L in [96, 256]; otherwise
//       kr1_bk256 for L <= 192, kr2_bk128 for L > 192; L > 256 uses kr2_bk128),
//       1 = kr2_bk128, 2 = kr1_bk256 (L <= 256), 3 = rs64 (L in [64, kMaxL]).
// Returns: 0 = OK, 1 = bad args, 2 = unsupported shape/alignment (caller should fall back to W8), 6 = CUDA/driver error.
// Call tc2_fa3_ta_warmup() before CUDA-graph capture so ensure_smem attributes are already set.
int run_b2_impl(
    int mode, int L, int bias_in_ld, int dbias_out_ld, int lse_in_ld,
    const uint8_t* mask_u8,
    const void* q_buf, const void* k_buf, const void* v_buf, const void* dO_buf,
    const void* bias_in, const float* lse_buf, const float* delta_buf,
    void* dq_out, void* dk_out, void* dv_out, float* dbias_out,
    void* stream_p, bool dbias_prezeroed = false, bool dq_prezeroed = false) {
  if (mode < 0 || mode > 3) return 1;
  if (L < 64 || L > kMaxL || !q_buf || !k_buf || !v_buf || !dO_buf || !bias_in ||
      !lse_buf || !delta_buf || !dq_out || !dk_out || !dv_out || !dbias_out) return 1;
  if (bias_in_ld < 0 || (bias_in_ld > 0 && bias_in_ld < L)) return 1;
  if (dbias_out_ld < 0 || (dbias_out_ld > 0 && dbias_out_ld < L)) return 1;
  if (lse_in_ld < 0 || (lse_in_ld > 0 && lse_in_ld < L)) return 1;
  const int bias_ld = (bias_in_ld > 0) ? bias_in_ld : bias_ld_of(L);
  const int dbias_ld = (dbias_out_ld > 0) ? dbias_out_ld : bias_ld_of(L);
  const int lse_ld = (lse_in_ld > 0) ? lse_in_ld : lse_ld_of(L);
  if ((bias_ld & 7) != 0 || (dbias_ld & 3) != 0 || (lse_ld & 3) != 0) return 2;

  auto aligned16 = [](const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
  };
  if (!aligned16(q_buf) || !aligned16(k_buf) || !aligned16(v_buf) || !aligned16(dO_buf) ||
      !aligned16(bias_in) || !aligned16(lse_buf) || !aligned16(delta_buf) ||
      !aligned16(dq_out) || !aligned16(dk_out) || !aligned16(dv_out) || !aligned16(dbias_out)) {
    return 2;
  }

  const bool use_rs64 = (mode == 3) || (mode == 0 && rs64_enabled() && L >= 96 && L <= 256);
  const bool use_kr1 = !use_rs64 && ((mode == 2) || (mode == 0 && L <= 192));
  if (use_kr1 && L > 256) return 2;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 6;
  const int sms = sm_count(dev);

  CUtensorMap qm{}, dm{}, km{}, vm{}, bm{}, dbm{}, dqm{};
  if (!make_head_tma(dev, &qm, q_buf, L, "fa3b_q") ||
      !make_head_tma(dev, &dm, dO_buf, L, "fa3b_do") ||
      !make_head_tma(dev, &km, k_buf, L, "fa3b_k") ||
      !make_head_tma(dev, &vm, v_buf, L, "fa3b_v") ||
      !make_head_tma(dev, &dqm, dq_out, L, "fa3b_dq") ||
      !make_bias_tma_ld(dev, &bm, bias_in, L, bias_ld, "fa3b_b") ||
      !make_dbias_tma_ld(dev, &dbm, dbias_out, L, dbias_ld, "fa3b_db")) {
    return 6;
  }

  cudaStream_t stream = static_cast<cudaStream_t>(stream_p);
  const int qt_full = L / 64;
  const int rem = L - qt_full * 64;
  const int qt_tail = resolve_qt_tail(rem);
  const bool hd = (mask_u8 != nullptr);
  cudaError_t e = cudaSuccess;

  if (use_rs64) {
    CUtensorMap dkm{}, dvm{};
    if (!make_head_tma(dev, &dkm, dk_out, L, "fa3b_dk") ||
        !make_head_tma(dev, &dvm, dv_out, L, "fa3b_dv")) {
      return 6;
    }
    const int nq_tiles = (L + 63) / 64;
    const int n_splits = rs64_splits(L, nq_tiles, sms);
    const bool em = (rem != 0);
    if (!em && !hd) {
      e = launch_rs64<false, false>(L, lse_ld, nq_tiles, n_splits, qm, dm, km, vm, bm, dbm, dqm, dkm, dvm,
                                    lse_buf, delta_buf, mask_u8, dq_out, dk_out, dv_out, dbias_out, dbias_ld, dbias_prezeroed, dq_prezeroed, stream);
    } else if (!em && hd) {
      e = launch_rs64<false, true>(L, lse_ld, nq_tiles, n_splits, qm, dm, km, vm, bm, dbm, dqm, dkm, dvm,
                                   lse_buf, delta_buf, mask_u8, dq_out, dk_out, dv_out, dbias_out, dbias_ld, dbias_prezeroed, dq_prezeroed, stream);
    } else if (em && !hd) {
      e = launch_rs64<true, false>(L, lse_ld, nq_tiles, n_splits, qm, dm, km, vm, bm, dbm, dqm, dkm, dvm,
                                   lse_buf, delta_buf, mask_u8, dq_out, dk_out, dv_out, dbias_out, dbias_ld, dbias_prezeroed, dq_prezeroed, stream);
    } else {
      e = launch_rs64<true, true>(L, lse_ld, nq_tiles, n_splits, qm, dm, km, vm, bm, dbm, dqm, dkm, dvm,
                                  lse_buf, delta_buf, mask_u8, dq_out, dk_out, dv_out, dbias_out, dbias_ld, dbias_prezeroed, dq_prezeroed, stream);
    }
    return (e == cudaSuccess) ? 0 : 6;
  }

  if (use_kr1) {
    const int nt4 = L * NH;
    const int grid = std::min(nt4, sms);
    auto dis = [&](auto qt_c) {
      return hd ? launch_kr1<decltype(qt_c)::value, true>(
                      L, lse_ld, qt_full, rem, nt4, grid, qm, dm, km, vm, bm, dbm, dqm,
                      lse_buf, delta_buf, mask_u8, dq_out, dk_out, dv_out, dbias_out, dbias_ld, dbias_prezeroed, stream)
                : launch_kr1<decltype(qt_c)::value, false>(
                      L, lse_ld, qt_full, rem, nt4, grid, qm, dm, km, vm, bm, dbm, dqm,
                      lse_buf, delta_buf, mask_u8, dq_out, dk_out, dv_out, dbias_out, dbias_ld, dbias_prezeroed, stream);
    };
    if (qt_tail == 0) e = dis(std::integral_constant<int, 0>{});
    else if (qt_tail == 8) e = dis(std::integral_constant<int, 8>{});
    else if (qt_tail == 16) e = dis(std::integral_constant<int, 16>{});
    else e = dis(std::integral_constant<int, 64>{});
    return (e == cudaSuccess) ? 0 : 6;
  }

  if (mode == 0 && tc2::sm90a_fa3::b2_ws::try_launch != nullptr) {
    const int ws_rc = tc2::sm90a_fa3::b2_ws::try_launch(
        dev, sms, L, bias_ld, dbias_ld, lse_ld, mask_u8,
        qm, dm, km, vm, bm, dbm, dqm, lse_buf, delta_buf,
        dq_out, dk_out, dv_out, dbias_out, dbias_prezeroed, dq_prezeroed, stream);
    if (ws_rc != 2) return ws_rc;
  }

  const int kg2 = (L + 127) / 128;
  const int nt2 = ((L + 1) / 2) * NH * kg2;
  const int grid = std::min(nt2, sms);
  auto dis = [&](auto qt_c) {
    return hd ? launch_kr2<decltype(qt_c)::value, true>(
                    L, lse_ld, kg2, qt_full, rem, nt2, grid, qm, dm, km, vm, bm, dbm, dqm,
                    lse_buf, delta_buf, mask_u8, dq_out, dk_out, dv_out, dbias_out, dbias_ld, dbias_prezeroed, dq_prezeroed, stream)
              : launch_kr2<decltype(qt_c)::value, false>(
                    L, lse_ld, kg2, qt_full, rem, nt2, grid, qm, dm, km, vm, bm, dbm, dqm,
                    lse_buf, delta_buf, mask_u8, dq_out, dk_out, dv_out, dbias_out, dbias_ld, dbias_prezeroed, dq_prezeroed, stream);
  };
  if (qt_tail == 0) e = dis(std::integral_constant<int, 0>{});
  else if (qt_tail == 8) e = dis(std::integral_constant<int, 8>{});
  else if (qt_tail == 16) e = dis(std::integral_constant<int, 16>{});
  else e = dis(std::integral_constant<int, 64>{});
  return (e == cudaSuccess) ? 0 : 6;
}

}  // namespace
}  // namespace tc2::sm90a_fa3

#define TC2_FA3_EXPORT __attribute__((visibility("default")))

extern "C" TC2_FA3_EXPORT int tc2_fa3_bias_ld(int L) {
  return tc2::sm90a_fa3::ta::bias_ld_of(L);
}
extern "C" TC2_FA3_EXPORT int tc2_fa3_lse_ld(int L) {
  return tc2::sm90a_fa3::ta::lse_ld_of(L);
}

extern "C" TC2_FA3_EXPORT int tc2_fa3_ta_warmup() {
  using namespace tc2::sm90a_fa3::ta;
  cudaError_t e = cudaSuccess;
  auto w_k2 = [&](auto qt_c) -> cudaError_t {
    cudaError_t r;
    if ((r = ensure_smem(fa3_b2_kr2_bk128_kernel<decltype(qt_c)::value, false>, fa3_b2_k2::SMEM)) != cudaSuccess) return r;
    return ensure_smem(fa3_b2_kr2_bk128_kernel<decltype(qt_c)::value, true>, fa3_b2_k2::SMEM);
  };
  auto w_k1 = [&](auto qt_c) -> cudaError_t {
    cudaError_t r;
    if ((r = ensure_smem(fa3_b2_kr1_bk256_kernel<decltype(qt_c)::value, false>, fa3_b2_k1::SMEM)) != cudaSuccess) return r;
    return ensure_smem(fa3_b2_kr1_bk256_kernel<decltype(qt_c)::value, true>, fa3_b2_k1::SMEM);
  };
  if ((e = w_k2(std::integral_constant<int, 0>{})) != cudaSuccess) return static_cast<int>(e);
  if ((e = w_k2(std::integral_constant<int, 8>{})) != cudaSuccess) return static_cast<int>(e);
  if ((e = w_k2(std::integral_constant<int, 16>{})) != cudaSuccess) return static_cast<int>(e);
  if ((e = w_k2(std::integral_constant<int, 64>{})) != cudaSuccess) return static_cast<int>(e);
  if ((e = w_k1(std::integral_constant<int, 0>{})) != cudaSuccess) return static_cast<int>(e);
  if ((e = w_k1(std::integral_constant<int, 8>{})) != cudaSuccess) return static_cast<int>(e);
  if ((e = w_k1(std::integral_constant<int, 16>{})) != cudaSuccess) return static_cast<int>(e);
  if ((e = w_k1(std::integral_constant<int, 64>{})) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(fa3_b2_rs64_kernel<false, false>, fa3_b2_rs64::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(fa3_b2_rs64_kernel<false, true>,  fa3_b2_rs64::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(fa3_b2_rs64_kernel<true,  false>, fa3_b2_rs64::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(fa3_b2_rs64_kernel<true,  true>,  fa3_b2_rs64::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if (tc2::sm90a_fa3::b2_ws::warmup != nullptr) {
    return tc2::sm90a_fa3::b2_ws::warmup();
  }
  return 0;
}

extern "C" TC2_FA3_EXPORT int tc2_fa3_sm90a_triattn_b2(
    int L, int bias_in_ld, int dbias_out_ld, int lse_in_ld,
    const uint8_t* mask_u8,
    const void* q_buf, const void* k_buf, const void* v_buf, const void* dO_buf,
    const void* bias_in, const float* lse_buf, const float* delta_buf,
    void* dq_out, void* dk_out, void* dv_out, float* dbias_out,
    void* stream_p) {
  return tc2::sm90a_fa3::run_b2_impl(
      0, L, bias_in_ld, dbias_out_ld, lse_in_ld, mask_u8,
      q_buf, k_buf, v_buf, dO_buf, bias_in, lse_buf, delta_buf,
      dq_out, dk_out, dv_out, dbias_out, stream_p);
}

extern "C" TC2_FA3_EXPORT int tc2_fa3_sm90a_triattn_b2_prezeroed(
    int dbias_prezeroed, int dq_prezeroed,
    int L, int bias_in_ld, int dbias_out_ld, int lse_in_ld,
    const uint8_t* mask_u8,
    const void* q_buf, const void* k_buf, const void* v_buf, const void* dO_buf,
    const void* bias_in, const float* lse_buf, const float* delta_buf,
    void* dq_out, void* dk_out, void* dv_out, float* dbias_out,
    void* stream_p) {
  return tc2::sm90a_fa3::run_b2_impl(
      0, L, bias_in_ld, dbias_out_ld, lse_in_ld, mask_u8,
      q_buf, k_buf, v_buf, dO_buf, bias_in, lse_buf, delta_buf,
      dq_out, dk_out, dv_out, dbias_out, stream_p,
      dbias_prezeroed != 0, dq_prezeroed != 0);
}

extern "C" TC2_FA3_EXPORT int tc2_fa3_sm90a_triattn_b2_mode(
    int mode, int L, int bias_in_ld, int dbias_out_ld, int lse_in_ld,
    const uint8_t* mask_u8,
    const void* q_buf, const void* k_buf, const void* v_buf, const void* dO_buf,
    const void* bias_in, const float* lse_buf, const float* delta_buf,
    void* dq_out, void* dk_out, void* dv_out, float* dbias_out,
    void* stream_p) {
  return tc2::sm90a_fa3::run_b2_impl(
      mode, L, bias_in_ld, dbias_out_ld, lse_in_ld, mask_u8,
      q_buf, k_buf, v_buf, dO_buf, bias_in, lse_buf, delta_buf,
      dq_out, dk_out, dv_out, dbias_out, stream_p);
}
