// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
//
// W14-1: Hidden-visibility TU for the accelerated Hopper sm_90a TriAttn B2 pipeline.
// Auto-discovered on sm_90a only by build.py:647; zero new exported C symbols (exp=96),
// zero cudaMalloc / cudaFree / ScratchPool (uses a bounded static .bss device flag slab).
#include "afm_env.hpp"
#include "triattn_sm90a_fa3_ws.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace tc2::sm90a_fa3::b2_ws {
namespace {

constexpr int kFlagSlots = 4096;
constexpr int kFlagStrideU32 = 32;  // 128 B cache-line isolated per slot

// Module-static .bss device flag slab (zero cudaMalloc/cudaFree, CMDBUF=1 capture-safe).
// Each slot holds g_info[8] = {nf_or_multi_hole, L_eff, qt_full, kt_full, hole_lo, hole_hi, 0, 0}.
static __device__ uint32_t g_fa3_b2_ws_flags[kFlagSlots * kFlagStrideU32];

inline bool b2_ws_enabled() noexcept {
  static const bool on = [] {
    const char* s = ariax_formers::afm_getenv("AFM_SM90_TA_B2_WS", "TC2_TRUNK_SM90_TA_B2_WS");
    return !(s != nullptr && s[0] == '0' && s[1] == '\0');
  }();
  return on;
}

inline bool b2_tail_opt_enabled() noexcept {
  static const bool on = [] {
    const char* s = ariax_formers::afm_getenv("AFM_SM90_TA_B2_TAIL_OPT", "TC2_TRUNK_SM90_TA_B2_TAIL_OPT");
    return !(s != nullptr && s[0] == '0' && s[1] == '\0');
  }();
  return on;
}

inline uint32_t* flag_slab_base(int dev) {
  static std::atomic<uint32_t*> cache[64]{};
  if (dev >= 0 && dev < 64) {
    uint32_t* p = cache[dev].load(std::memory_order_acquire);
    if (p != nullptr) return p;
  }
  void* raw = nullptr;
  if (cudaGetSymbolAddress(&raw, g_fa3_b2_ws_flags) != cudaSuccess || raw == nullptr) {
    return nullptr;
  }
  auto* p = static_cast<uint32_t*>(raw);
  if (dev >= 0 && dev < 64) cache[dev].store(p, std::memory_order_release);
  return p;
}

struct FlagKey {
  int dev;
  uintptr_t stream;
  uintptr_t dbias;
  bool operator==(const FlagKey& o) const noexcept {
    return dev == o.dev && stream == o.stream && dbias == o.dbias;
  }
};
struct FlagKeyHash {
  size_t operator()(const FlagKey& k) const noexcept {
    size_t h = static_cast<size_t>(k.dev) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<size_t>(k.stream) + 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(k.dbias) + 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
    return h;
  }
};

// Intentionally leaked mutex-guarded slot table (matches triattn_sm90a_fa3_tu.cu pattern).
inline uint32_t* acquire_flag_slot(int dev, cudaStream_t stream, const float* dbias_out) {
  uint32_t* base = flag_slab_base(dev);
  if (base == nullptr) return nullptr;
  static auto* mtx = new std::mutex();
  static auto* map = new std::unordered_map<FlagKey, int, FlagKeyHash>();
  static int next_slot = 0;
  const FlagKey key{
      dev, reinterpret_cast<uintptr_t>(stream), reinterpret_cast<uintptr_t>(dbias_out)};
  try {
    std::lock_guard<std::mutex> lk(*mtx);
    auto it = map->find(key);
    if (it != map->end()) {
      return base + static_cast<size_t>(it->second) * kFlagStrideU32;
    }
    if (map->size() >= static_cast<size_t>(kFlagSlots)) {
      // Never recycle a slot that may still be referenced by an in-flight launch or captured graph;
      // fall back cleanly to canonical kr2_bk128 instead.
      return nullptr;
    }
    const int slot = next_slot;
    next_slot = (next_slot + 1) & (kFlagSlots - 1);
    map->emplace(key, slot);
    return base + static_cast<size_t>(slot) * kFlagStrideU32;
  } catch (...) {
    return nullptr;
  }
}

inline int resolve_qt_tail(int rem) noexcept {
  if (rem == 0) return 0;
  if (rem <= 8) return 8;
  if (rem <= 16) return 16;
  return 64;
}

}  // namespace

int warmup() {
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return static_cast<int>(e);
  (void)flag_slab_base(dev);
  if ((e = ensure_smem(kr2_dv4_fast_guarded<false>, k2_dir::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(kr2_dv4_fast_guarded<true>, k2_dir::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(kr2_dv4_edge_guarded, k2_dir::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(kr2_dv4_edge_k64_guarded, k2_e64::SMEM)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ensure_smem(kr2_dv4_edge_v2_guarded, k2_dir::SMEM)) != cudaSuccess) return static_cast<int>(e);
  auto w_fb = [&](auto qt_c) -> cudaError_t {
    cudaError_t r = ensure_smem(kr2_nf_fallback_guarded<decltype(qt_c)::value, false>, fa3_b2_k2::SMEM);
    if (r != cudaSuccess) return r;
    return ensure_smem(kr2_nf_fallback_guarded<decltype(qt_c)::value, true>, fa3_b2_k2::SMEM);
  };
  if ((e = w_fb(std::integral_constant<int, 0>{})) != cudaSuccess) return static_cast<int>(e);
  if ((e = w_fb(std::integral_constant<int, 8>{})) != cudaSuccess) return static_cast<int>(e);
  if ((e = w_fb(std::integral_constant<int, 16>{})) != cudaSuccess) return static_cast<int>(e);
  if ((e = w_fb(std::integral_constant<int, 64>{})) != cudaSuccess) return static_cast<int>(e);
  return 0;
}

int try_launch(
    int dev, int sms, int L, int /*bias_ld*/, int dbias_ld, int lse_ld,
    const uint8_t* mask_u8,
    const CUtensorMap& qm, const CUtensorMap& dm, const CUtensorMap& km,
    const CUtensorMap& vm, const CUtensorMap& bm, const CUtensorMap& dbm,
    const CUtensorMap& dqm,
    const float* lse_buf, const float* delta_buf,
    void* dq_out, void* dk_out, void* dv_out, float* dbias_out,
    bool dbias_prezeroed, bool dq_prezeroed, cudaStream_t stream) {
  if (!b2_ws_enabled()) return 2;
  if (L < 256 || L > kMaxL) return 2;
  if (L < 512 && (L & 127) != 0) return 2;
  const bool tail_opt = b2_tail_opt_enabled();
  uint32_t* g_info = acquire_flag_slot(dev, stream, dbias_out);
  if (g_info == nullptr) return 2;

  const bool fast_no_tail = (mask_u8 == nullptr) && ((L & 127) == 0);
  const bool need_edge = (mask_u8 != nullptr) || ((L & 127) != 0);
  const bool launch_k64 = tail_opt && need_edge &&
                          ((mask_u8 != nullptr) || (((L & 127) > 0) && ((L & 127) <= 64)));
  const bool launch_edge_v2 = tail_opt && need_edge &&
                              ((mask_u8 != nullptr) || ((L & 127) > 64) || ((L & 1) != 0));
  const int qt_full = L / 64;
  const int rem = L - qt_full * 64;
  const int qt_tail = resolve_qt_tail(rem);
  const int kg2 = (L + 127) / 128;
  const int nt2 = ((L + 1) / 2) * NH * kg2;
  const int grid = std::min(nt2, std::max(1, sms));
  const int e64_nt = ((L + 3) / 4) * NH;
  const int e64_grid = std::min(e64_nt, std::max(1, sms));
  const int max_kt = (L / 128) * 2;
  const int max_qt = qt_full;

  cudaError_t e = cudaSuccess;
  if (fast_no_tail) {
    if ((e = ensure_smem(kr2_dv4_fast_guarded<false>, k2_dir::SMEM, stream)) != cudaSuccess) return 6;
  } else {
    if ((e = ensure_smem(kr2_dv4_fast_guarded<true>, k2_dir::SMEM, stream)) != cudaSuccess) return 6;
    if (tail_opt) {
      if (launch_k64 &&
          (e = ensure_smem(kr2_dv4_edge_k64_guarded, k2_e64::SMEM, stream)) != cudaSuccess) {
        return 6;
      }
      if (launch_edge_v2 &&
          (e = ensure_smem(kr2_dv4_edge_v2_guarded, k2_dir::SMEM, stream)) != cudaSuccess) {
        return 6;
      }
    } else {
      if ((e = ensure_smem(kr2_dv4_edge_guarded, k2_dir::SMEM, stream)) != cudaSuccess) return 6;
    }
  }
  auto prep_fb = [&](auto qt_c) -> cudaError_t {
    return (mask_u8 != nullptr)
               ? ensure_smem(kr2_nf_fallback_guarded<decltype(qt_c)::value, true>, fa3_b2_k2::SMEM, stream)
               : ensure_smem(kr2_nf_fallback_guarded<decltype(qt_c)::value, false>, fa3_b2_k2::SMEM, stream);
  };
  if (qt_tail == 0) e = prep_fb(std::integral_constant<int, 0>{});
  else if (qt_tail == 8) e = prep_fb(std::integral_constant<int, 8>{});
  else if (qt_tail == 16) e = prep_fb(std::integral_constant<int, 16>{});
  else e = prep_fb(std::integral_constant<int, 64>{});
  if (e != cudaSuccess) return 6;

  if (!dbias_prezeroed &&
      (e = cudaMemsetAsync(dbias_out, 0, static_cast<size_t>(NH) * L * dbias_ld * sizeof(float), stream)) != cudaSuccess) {
    return 6;
  }
  if (!dq_prezeroed &&
      (e = cudaMemsetAsync(dq_out, 0, static_cast<size_t>(L) * L * C * sizeof(bf), stream)) != cudaSuccess) {
    return 6;
  }
  if ((e = cudaMemsetAsync(g_info, 0, 32u, stream)) != cudaSuccess) return 6;

  const float scl = kScale * kLog2e;
  const float scale = kScale;
  const int scan_grid = std::min(std::max(1, sms) * 2, 264);
  scan_nonfin_mask_u4<<<scan_grid, 256, 0, stream>>>(lse_buf, delta_buf, mask_u8, L, lse_ld, g_info);

  if (fast_no_tail) {
    kr2_dv4_fast_guarded<false><<<grid, 256, k2_dir::SMEM, stream>>>(
        L, lse_ld, scl, scale, qm, dm, km, vm, bm, dbm, dqm,
        lse_buf, delta_buf, g_info, static_cast<bf*>(dk_out), static_cast<bf*>(dv_out));
  } else {
    kr2_dv4_fast_guarded<true><<<grid, 256, k2_dir::SMEM, stream>>>(
        L, lse_ld, scl, scale, qm, dm, km, vm, bm, dbm, dqm,
        lse_buf, delta_buf, g_info, static_cast<bf*>(dk_out), static_cast<bf*>(dv_out));
  }
  if (tail_opt) {
    if (launch_k64) {
      kr2_dv4_edge_k64_guarded<<<e64_grid, 256, k2_e64::SMEM, stream>>>(
          L, lse_ld, scl, scale, qm, dm, km, vm, bm, dbm, dqm,
          lse_buf, delta_buf, g_info, static_cast<bf*>(dk_out), static_cast<bf*>(dv_out));
    }
    if (launch_edge_v2) {
      const int edge_grid = std::min(nt2, std::max(1, sms));
      kr2_dv4_edge_v2_guarded<<<edge_grid, 256, k2_dir::SMEM, stream>>>(
          L, lse_ld, scl, scale, qm, dm, km, vm, bm, dbm, dqm,
          lse_buf, delta_buf, g_info, static_cast<bf*>(dk_out), static_cast<bf*>(dv_out));
    }
  } else if (need_edge) {
    const int edge_grid = std::min(nt2, std::max(1, sms));
    kr2_dv4_edge_guarded<<<edge_grid, 256, k2_dir::SMEM, stream>>>(
        L, lse_ld, scl, scale, qm, dm, km, vm, bm, dbm, dqm,
        lse_buf, delta_buf, g_info, static_cast<bf*>(dk_out), static_cast<bf*>(dv_out));
  }
  if (max_qt > 0 && max_kt > 0) {
    unpack_dbias_v4_guarded<<<dim3(max_qt * max_kt, NH), 128, 0, stream>>>(
        dbias_out, L, dbias_ld, max_kt, g_info);
  }
  auto launch_fb = [&](auto qt_c) {
    constexpr int QT = decltype(qt_c)::value;
    if (mask_u8 != nullptr) {
      kr2_nf_fallback_guarded<QT, true><<<grid, 256, fa3_b2_k2::SMEM, stream>>>(
          L, lse_ld, kg2, qt_full, rem, nt2, scl, scale, qm, dm, km, vm, bm, dbm, dqm,
          lse_buf, delta_buf, mask_u8, g_info, static_cast<bf*>(dk_out), static_cast<bf*>(dv_out));
    } else {
      kr2_nf_fallback_guarded<QT, false><<<grid, 256, fa3_b2_k2::SMEM, stream>>>(
          L, lse_ld, kg2, qt_full, rem, nt2, scl, scale, qm, dm, km, vm, bm, dbm, dqm,
          lse_buf, delta_buf, mask_u8, g_info, static_cast<bf*>(dk_out), static_cast<bf*>(dv_out));
    }
  };
  if (qt_tail == 0) launch_fb(std::integral_constant<int, 0>{});
  else if (qt_tail == 8) launch_fb(std::integral_constant<int, 8>{});
  else if (qt_tail == 16) launch_fb(std::integral_constant<int, 16>{});
  else launch_fb(std::integral_constant<int, 64>{});

  e = cudaGetLastError();
  return (e == cudaSuccess) ? 0 : 6;
}

}  // namespace tc2::sm90a_fa3::b2_ws
