// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
// Wave 4-2B Blackwell sm_120a (and sm_80/86/89) Fast K1/K3/B1/B7 TriMul TU.
// Reuses W4-2 panres contraction (read-only include) with zero duplication.
// Exports:
//   - tc2_sm120a_trimul_k1k3b_fwd(const Tc2TriMulFwdArgs* args)
//   - tc2_sm120a_trimul_k1k3b_bwd(const Tc2TriMulBwdArgs* args)
//   - tc2_sm120a_trimul_k1k3b_warmup(void* stream)
//   - tc2_sm120a_trimul_k1k3b_warmup_blas(...)
//   - Standalone C-ABI bench/parity entrypoints (tc2_w4_2b_bw_*).
#include "afm_env.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "../../abi/tc2_arch_ops.h"
#include "../../core/tc2_l2_pdl.cuh"
// Isolate panres header into a TU-private namespace so linking panres_tu.cu and
// k1k3b_fast_tu.cu together into one DSO never collides on external __global__ symbols.
#define tc2_tm_panres tc2_tm_k1k3b_panres_priv
#define TC2_PANRES_DEFINES_BW_TMA_GETTER 1
#include "trimul_sm120a_panres.cuh"
#undef TC2_PANRES_DEFINES_BW_TMA_GETTER
#undef tc2_tm_panres
#include "trimul_sm120a_k1k3b_fast.cuh"

namespace {

using tc2_tm_k1k3b::bf;
using tc2_tm_k1k3b::kD;
using tc2_tm_k1k3b::kHs;
using tc2_tm_k1k3b::kNcol;
using tc2_tm_k1k3b::FastDiv;
using tc2_tm_k1k3b_panres_priv::RuntimeCache;
using tc2_tm_k1k3b_panres_priv::ScopedCublas;
using tc2_tm_k1k3b_panres_priv::Sm120TriMulWeightPtrs;
using tc2_tm_k1k3b_panres_priv::unpack_sm120_tm_weights;

static inline bool align256_checked_u64(uint64_t x, uint64_t* out) noexcept {
  if (x > UINT64_MAX - 255ULL) return false;
  *out = (x + 255ULL) & ~255ULL;
  return true;
}
static inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a > UINT64_MAX - b) return false;
  *out = a + b;
  return true;
}
static inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a != 0 && b > UINT64_MAX / a) return false;
  *out = a * b;
  return true;
}
static inline bool checked_mul3_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) noexcept {
  uint64_t ab = 0;
  return checked_mul_u64(a, b, &ab) && checked_mul_u64(ab, c, out);
}
static inline bool checked_add_aligned(uint64_t* total, uint64_t bytes) noexcept {
  uint64_t aligned = 0;
  return align256_checked_u64(bytes, &aligned) && checked_add_u64(*total, aligned, total);
}

static inline bool env_flag_default_on(const char* name) noexcept {
  const char* v = std::getenv(name);
  if (!v || !v[0]) return true;
  return !(v[0] == '0' && v[1] == '\0');
}
static inline bool env_tm_b7_alg_enabled() noexcept {
  static const bool enabled = env_flag_default_on("BC2_CUDA_TM_B7_ALG");
  return enabled;
}
static inline bool env_tm_rowspan64_enabled() noexcept {
  static const bool enabled = env_flag_default_on("BC2_CUDA_TM_ROWSPAN64");
  return enabled;
}
static inline bool env_tm_rs_joint_b2_enabled() noexcept {
  static const bool enabled = env_flag_default_on("TC2_TRUNK_SM120_RS_JOINT_B2");
  return enabled;
}
static inline bool env_tm_asym_l2_enabled() noexcept {
  static const bool enabled = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM120_ASYM_L2", "TC2_TRUNK_SM120_ASYM_L2");
    if (v && v[0]) return !(v[0] == '0' && v[1] == '\0');
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
    return true;
#else
    return false;
#endif
  }();
  return enabled;
}
static inline bool env_tm_b1_opt_enabled() noexcept {
  static const bool enabled = env_flag_default_on("TC2_TRUNK_SM120_B1_OPT");
  return enabled;
}
static inline int kf_use_ef_writes(int L, int dev) noexcept {
  if (!env_tm_asym_l2_enabled()) return 0;
  static std::atomic<int> s_l2[16]{};
  int l2_bytes = 0;
  if (dev >= 0 && dev < 16) {
    l2_bytes = s_l2[dev].load(std::memory_order_acquire);
    if (l2_bytes == 0) {
      int q = 0;
      if (cudaDeviceGetAttribute(&q, cudaDevAttrL2CacheSize, dev) == cudaSuccess && q > 0) {
        l2_bytes = q;
        s_l2[dev].store(q, std::memory_order_release);
      } else {
        s_l2[dev].store(-1, std::memory_order_release);
        l2_bytes = -1;
      }
    }
  }
  if (l2_bytes <= 0) return 0;
  const uint64_t pair_bytes = static_cast<uint64_t>(L) * static_cast<uint64_t>(L) * 256ULL;
  // 4 * pair_bytes > 0.75 * l2_bytes  <=>  16 * pair_bytes > 3 * l2_bytes
  return (16ULL * pair_bytes > 3ULL * static_cast<uint64_t>(l2_bytes)) ? 1 : 0;
}
static inline bool env_tm_k3_rs_r4_enabled() noexcept {
  static const bool enabled = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_SM120_K3_RS_R4");
    return (v == nullptr || v[0] != '0' || v[1] != '\0');
  }();
  return enabled;
}
// W11-7 Part B / W12-1 / W13-5: Native RowSpan64 + square-stride [Lp, Lp] planes (Ts = Lp*Lp)
// so K2/B2 hit panres 128x128 + joint_bwd_fringe with zero pad_pair/unpad_pair!
//   2 (default on sm_120a; opt-in on < sm_120a): Ls=Lp (16-aligned; avoids Ls%16==8 cuBLAS
//                fallback while still allowing sm120_tile_for == -1 cuBLAS fallback e.g.
//                L=225 -> Lp=240, matching evoformer_48.cpp), Ts=Lp*Lp, Ts_live=L*Lp.
//                For (L%128)<=80, only allowed when BOTH TC2_TRUNK_W5_FUSE=0 and
//                TC2_TRUNK_W8_S1R1=0 (set all three flags immutably before process init so
//                evoformer_48.cpp and this TU agree on rectangular vs square seam strides;
//                internal query tc2_w4_2b_bw_rs_layout_mode(L) exposes the single source of truth
//                with full RowSpan64 eligibility checks).
//                k3_rs_bn64, k3_bn64_256t, and k3_bn128_256t share kf_ln_out_2x64_from_sxz to match
//                panres_k3w's exact 2x64 LN_out reduction order.
//   0 (opt-out): Turn 66 RowSpan64 (L%128<=80, Ls=round_up_8(L), Ts=L*Ls, rect_128x80;
//                accelerated by RS_JOINT_B2=1 + K3_RS_R4=1) and do_pad for (L%128)>80.
// Note: mode 1 (Ls=round_up_8 square) was removed because Ls%16==8 falls back to cuBLAS,
// breaking evoformer_48.cpp's round_up_16 no-cuBLAS prediction.
static inline bool env_flag_eq_0(const char* name) noexcept {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] == '0' && v[1] == '\0';
}
static inline int env_tm_rs_panres_mode() noexcept {
  static const int mode = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_SM120_RS_PANRES");
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
    if (!v || !v[0]) return 2;
#else
    if (!v || !v[0]) return 0;
#endif
    return (v[0] == '2' && v[1] == '\0') ? 2 : 0;
  }();
  return mode;
}
static inline bool env_sm120_s1_fuses_explicitly_off() noexcept {
  static const bool off = env_flag_eq_0("TC2_TRUNK_W5_FUSE") && env_flag_eq_0("TC2_TRUNK_W8_S1R1");
  return off;
}
static inline int rs_panres_mode_for(int L) noexcept {
  if (env_tm_rs_panres_mode() != 2) return 0;
  if ((L % 128) <= 80 && !env_sm120_s1_fuses_explicitly_off()) return 0;
  return 2;
}

#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
static inline bool env_tm_tma_enabled() noexcept {
  static const bool enabled = env_flag_default_on("TC2_TRUNK_SM120_TM_TMA");
  return enabled;
}
static inline bool env_tm_tma_compact_enabled() noexcept {
  static const bool enabled = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM120_TM_TMA_COMPACT", "TC2_TRUNK_SM120_TM_TMA_COMPACT");
    return (!v || !v[0]) ? true : !(v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
}
static inline int env_tm_tma_stage_mask() noexcept {
  static const int mask = []() -> int {
    const char* v = std::getenv("TC2_TRUNK_SM120_TM_TMA_MASK");
    if (!v || !v[0]) return 3;  // Kill-gate default: bit0=K1 (L>=256), bit1=K3w_ngp (L>=320)
    return static_cast<int>(std::strtol(v, nullptr, 0)) & 3;
  }();
  return mask;
}
static inline PFN_cuTensorMapEncodeTiled_v12000 kf_tma_encoder() noexcept {
  static const auto fn = []() -> PFN_cuTensorMapEncodeTiled_v12000 {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    auto st = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qr);
#else
    auto st = cudaGetDriverEntryPoint(
        "cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
#endif
    return (st == cudaSuccess && qr == cudaDriverEntryPointSuccess)
               ? reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p)
               : nullptr;
  }();
  return fn;
}
static inline bool kf_has_sm120_tma(int dev) noexcept {
  static std::atomic<int> s_ok[64]{};
  if (dev >= 0 && dev < 64) {
    const int v = s_ok[dev].load(std::memory_order_acquire);
    if (v != 0) return v > 0;
  }
  int maj = 0;
  bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
            (maj >= 12) && (kf_tma_encoder() != nullptr);
  if (ok) {
    // Verify the loaded cubin/PTX for this device actually compiled the >= sm_120 TMA bodies
    // (rejects compute_90 forward-compat PTX whose __CUDA_ARCH__ < 1200 stub returns immediately).
    cudaFuncAttributes a0{}, a1{}, a2{};
    ok = (cudaFuncGetAttributes(&a0, tc2_tm_k1k3b::tc2_kf_k1_tma_bm64_3cta_kernel<false, false>) == cudaSuccess) &&
         (cudaFuncGetAttributes(&a1, tc2_tm_k1k3b::tc2_kf_k1_tma_bm64_3cta_kernel<true, false>) == cudaSuccess) &&
         (cudaFuncGetAttributes(&a2, tc2_tm_k1k3b::tc2_kf_k3w_tma_bm64_3cta_kernel<false>) == cudaSuccess) &&
         a0.binaryVersion >= 120 && a0.ptxVersion >= 120 &&
         a1.binaryVersion >= 120 && a1.ptxVersion >= 120 &&
         a2.binaryVersion >= 120 && a2.ptxVersion >= 120;
  }
  if (dev >= 0 && dev < 64) s_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}
static inline bool kf_has_sm120_tma_compact(int dev) noexcept {
  static std::atomic<int> s_ok[64]{};
  if (dev >= 0 && dev < 64) {
    const int v = s_ok[dev].load(std::memory_order_acquire);
    if (v != 0) return v > 0;
  }
  bool ok = kf_has_sm120_tma(dev);
  if (ok) {
    cudaFuncAttributes c0{}, c1{}, c2{};
    ok = (cudaFuncGetAttributes(&c0, tc2_tm_k1k3b::tc2_kf_k1_tma_bm64_3cta_kernel<false, true>) == cudaSuccess) &&
         (cudaFuncGetAttributes(&c1, tc2_tm_k1k3b::tc2_kf_k1_tma_bm64_3cta_kernel<true, true>) == cudaSuccess) &&
         (cudaFuncGetAttributes(&c2, tc2_tm_k1k3b::tc2_kf_k3w_tma_bm64_3cta_kernel<true>) == cudaSuccess) &&
         c0.binaryVersion >= 120 && c0.ptxVersion >= 120 &&
         c1.binaryVersion >= 120 && c1.ptxVersion >= 120 &&
         c2.binaryVersion >= 120 && c2.ptxVersion >= 120;
  }
  if (dev >= 0 && dev < 64) s_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}
static inline bool kf_tma_ptr_ok(const void* p) noexcept {
  return p != nullptr && ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u);
}
static inline bool kf_tma_shape_ok(int L, int Ls, int T, bool /*do_pad*/, bool use_rs) noexcept {
  // Re-enabled for do_pad=true internal z_pad/out_pad [Lp, Lp] buffers now that K3w_ngp is bit-exact (diff=0).
  if (use_rs || L != Ls || L < 256 || (L % 16) != 0 || (T % 64) != 0) return false;
  if (static_cast<int64_t>(T) != static_cast<int64_t>(L) * static_cast<int64_t>(Ls)) return false;
  // Both gstr[0] = 128*2 (256 B) and gstr[0] = T*2 (% 16 == 0 since T % 8 == 0) are 16B aligned.
  return ((static_cast<uint64_t>(T) * 2ULL) & 15ULL) == 0ULL;
}
static inline bool kf_tma_compact_shape_ok(int L, int Ls, int T, bool /*do_pad*/, bool use_rs) noexcept {
  // W10-D: Unlocks 3-CTA/SM hardware TMA K1 & K3w for L % 8 == 0, L != Ls (e.g. L=600, 1000, 1400!).
  if (use_rs || L == Ls || L < 256 || (L & 7) != 0 || (Ls & 15) != 0 || (T & 63) != 0) return false;
  const uint64_t Ts = static_cast<uint64_t>(Ls) * static_cast<uint64_t>(Ls);
  if (static_cast<int64_t>(T) != static_cast<int64_t>(L) * static_cast<int64_t>(L)) return false;
  if (Ts > static_cast<uint64_t>(INT32_MAX)) return false;
  return ((static_cast<uint64_t>(T) * 2ULL) & 15ULL) == 0ULL &&
         ((Ts * 2ULL) & 15ULL) == 0ULL;
}

struct KfTmaCacheKey {
  const void* base;
  uint64_t dim0;
  uint64_t dim1;
  uint32_t box0;
  uint32_t box1;
  int swz;
  int dev;
  bool operator==(const KfTmaCacheKey& o) const noexcept {
    return base == o.base && dim0 == o.dim0 && dim1 == o.dim1 &&
           box0 == o.box0 && box1 == o.box1 && swz == o.swz && dev == o.dev;
  }
};
struct KfTmaCacheEntry {
  KfTmaCacheKey key{};
  alignas(64) CUtensorMap map{};
  bool valid = false;
};
static constexpr int kKfTmaCacheCap = 4096;
static KfTmaCacheEntry g_kf_tma_cache[kKfTmaCacheCap];
static uint32_t g_kf_tma_evict = 0u;
static std::mutex g_kf_tma_mu;
static std::atomic<uint64_t> g_kf_tma_cold_encodes{0};
static std::atomic<uint64_t> g_kf_tma_cap_encodes{0};
static std::atomic<uint64_t> g_kf_tma_hits{0};

static inline uint32_t kf_tma_hash(const KfTmaCacheKey& k) noexcept {
  uint64_t h = reinterpret_cast<uintptr_t>(k.base) ^ (k.dim0 * 0x9e3779b97f4a7c15ULL) ^
               (k.dim1 * 0xbf58476d1ce4e5b9ULL) ^ (static_cast<uint64_t>(k.box0) << 16) ^
               (static_cast<uint64_t>(k.box1) << 8) ^ static_cast<uint64_t>(k.swz * 31 + k.dev);
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  return static_cast<uint32_t>(h) & (kKfTmaCacheCap - 1);
}

static inline bool kf_tma_get_2d(
    int dev, CUtensorMap* out, const void* base, uint64_t dim0, uint64_t dim1,
    uint32_t box0, uint32_t box1, CUtensorMapSwizzle swz, cudaStream_t stream) noexcept {
  if (!out || !kf_tma_ptr_ok(base)) return false;
  const uint64_t gstr0 = dim0 * 2ULL;
  if ((gstr0 & 15ULL) != 0ULL || dim0 == 0ULL || dim1 == 0ULL) return false;
  const KfTmaCacheKey key{base, dim0, dim1, box0, box1, static_cast<int>(swz), dev};
  const uint32_t slot0 = kf_tma_hash(key);
  {
    std::lock_guard<std::mutex> lock(g_kf_tma_mu);
    for (int probe = 0; probe < 16; ++probe) {
      const KfTmaCacheEntry& e = g_kf_tma_cache[(slot0 + probe) & (kKfTmaCacheCap - 1)];
      if (e.valid && e.key == key) {
        *out = e.map;
        g_kf_tma_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
      }
    }
    auto fn = kf_tma_encoder();
    if (!fn) return false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
    alignas(64) CUtensorMap m{};
    const uint64_t gdim[2] = {dim0, dim1};
    const uint64_t gstr[1] = {gstr0};
    const uint32_t bdim[2] = {box0, box1};
    const uint32_t estride[2] = {1u, 1u};
    const CUresult r = fn(
        &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(base),
        gdim, gstr, bdim, estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return false;
    if (capturing) g_kf_tma_cap_encodes.fetch_add(1, std::memory_order_relaxed);
    else           g_kf_tma_cold_encodes.fetch_add(1, std::memory_order_relaxed);
    int dst = -1;
    for (int probe = 0; probe < 16; ++probe) {
      const int idx = static_cast<int>((slot0 + probe) & (kKfTmaCacheCap - 1));
      if (!g_kf_tma_cache[idx].valid) { dst = idx; break; }
    }
    if (dst < 0) {
      dst = static_cast<int>((slot0 + (g_kf_tma_evict++ & 15)) & (kKfTmaCacheCap - 1));
    }
    g_kf_tma_cache[dst].key = key;
    g_kf_tma_cache[dst].map = m;
    g_kf_tma_cache[dst].valid = true;
    *out = m;
    return true;
  }
}
#endif  // !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
// Pure function of (L, Lp, env) so fwd and bwd always agree on tape strides (eff_T = T vs Tp).
// Mode 0: cfg16_rect handles L > 128 with (L % 128) in [1, 80]; (L % 128) > 80 uses do_pad.
// Mode 2 (default on sm_120a; opt-in on < sm_120a): square-stride [Lp, Lp] planes handle all
// L > 128 with (L % 8) != 0 (subject to the P0-2 seam guard above when (L % 128) <= 80).
static inline bool can_use_rowspan64(int L, int Lp) noexcept {
  if (!env_tm_rowspan64_enabled() || !env_tm_b7_alg_enabled()) return false;
  if (L <= 128 || L > 16384 || (L % 8) == 0) return false;
  const int rs_pm = rs_panres_mode_for(L);
  if (rs_pm == 0 && (L % 128) > 80) return false;
  const int Ls = (rs_pm == 2) ? Lp : ((L + 7) & ~7);
  return Ls <= Lp && (Lp % 16) == 0;
}

// Compact path (need_pad == false) is enabled whenever L % 8 == 0!
// Saves ~22 MB fwd / ~33 MB bwd scratch and eliminates pad_pair/unpad_pair at L=200!
static inline bool need_pair_pad(int L, int Lp) noexcept {
  return (Lp != L) && ((L % 8) != 0);
}

static inline bool compute_fwd_scratch_bytes_checked(
    int L, int Lp, bool has_planes, bool has_tri, bool has_st_in,
    bool has_keep, bool has_prev_st, uint64_t* out,
    bool has_bias_out = false, bool has_ln_stats_out = false,
    bool use_rs = false) noexcept {
  if (!out || L <= 0 || L > 16384 || Lp < L || Lp > 16384 || (Lp % 16) != 0) return false;
  uint64_t Tp = 0, T = 0;
  if (!checked_mul_u64(static_cast<uint64_t>(Lp), static_cast<uint64_t>(Lp), &Tp) ||
      !checked_mul_u64(static_cast<uint64_t>(L), static_cast<uint64_t>(L), &T)) return false;
  if ((Tp % 256ULL) != 0ULL) return false;
  uint64_t n = 0;
  const bool do_pad = !use_rs && need_pair_pad(L, Lp);
  if (do_pad) {
    uint64_t pair_b = 0, pair_aligned = 0, k_b = 0, st_b = 0;
    if (!checked_mul3_u64(Tp, static_cast<uint64_t>(kD), sizeof(bf), &pair_b) ||
        !align256_checked_u64(pair_b, &pair_aligned) ||
        !checked_add_u64(n, pair_aligned, &n) ||
        !checked_add_u64(n, pair_aligned, &n) ||
        !checked_add_aligned(&n, static_cast<uint64_t>(Lp))) return false;
    if (has_keep) {
      if (!checked_mul_u64(static_cast<uint64_t>(Lp), static_cast<uint64_t>(kD), &k_b) ||
          !checked_add_aligned(&n, k_b)) return false;
    }
    if (has_prev_st) {
      if (!checked_mul_u64(Tp, sizeof(float2), &st_b) || !checked_add_aligned(&n, st_b)) return false;
    }
    if (has_bias_out) {
      uint64_t b_b = 0;
      if (!checked_mul3_u64(4ULL, Tp, sizeof(bf), &b_b) || !checked_add_aligned(&n, b_b)) return false;
    }
    if (has_ln_stats_out) {
      uint64_t ls_b = 0;
      if (!checked_mul_u64(Tp, sizeof(float2), &ls_b) || !checked_add_aligned(&n, ls_b)) return false;
    }
  }
  if (!has_planes) {
    uint64_t pl_b = 0;
    if (!checked_mul3_u64(Tp, static_cast<uint64_t>(2 * kHs), sizeof(bf), &pl_b) ||
        !checked_add_aligned(&n, pl_b)) return false;
  }
  if (!has_tri) {
    uint64_t tri_b = 0;
    if (!checked_mul3_u64(Tp, static_cast<uint64_t>(kHs), sizeof(bf), &tri_b) ||
        !checked_add_aligned(&n, tri_b)) return false;
  }
  if (!has_st_in && !has_prev_st) {
    uint64_t st_b = 0;
    const uint64_t st_T = do_pad ? Tp : T;
    if (!checked_mul_u64(st_T, sizeof(float2), &st_b) || !checked_add_aligned(&n, st_b)) return false;
  }
  *out = n;
  return true;
}

static inline bool compute_bwd_scratch_bytes_checked(int L, int Lp, bool has_keep, uint64_t* out, bool use_rs = false) noexcept {
  if (!out || L <= 0 || L > 16384 || Lp < L || Lp > 16384 || (Lp % 16) != 0) return false;
  uint64_t Tp = 0, T = 0;
  if (!checked_mul_u64(static_cast<uint64_t>(Lp), static_cast<uint64_t>(Lp), &Tp) ||
      !checked_mul_u64(static_cast<uint64_t>(L), static_cast<uint64_t>(L), &T)) return false;
  if ((Tp % 256ULL) != 0ULL) return false;
  uint64_t n = 0;
  const bool do_pad = !use_rs && need_pair_pad(L, Lp);
  if (do_pad) {
    uint64_t pair_b = 0, pair_aligned = 0, k_b = 0;
    if (!checked_mul3_u64(Tp, static_cast<uint64_t>(kD), sizeof(bf), &pair_b) ||
        !align256_checked_u64(pair_b, &pair_aligned) ||
        !checked_add_u64(n, pair_aligned, &n) ||
        !checked_add_u64(n, pair_aligned, &n) ||
        !checked_add_u64(n, pair_aligned, &n) ||
        !checked_add_aligned(&n, static_cast<uint64_t>(Lp))) return false;
    if (has_keep) {
      if (!checked_mul_u64(static_cast<uint64_t>(Lp), static_cast<uint64_t>(kD), &k_b) ||
          !checked_add_aligned(&n, k_b)) return false;
    }
  }
  uint64_t dt_b = 0, dxng_b = 0, dpl_b = 0;
  const uint64_t dx_T = do_pad ? Tp : T;
  if (!checked_mul3_u64(Tp, static_cast<uint64_t>(kHs), sizeof(bf), &dt_b) ||
      !checked_mul3_u64(dx_T, static_cast<uint64_t>(kD), sizeof(bf), &dxng_b) ||
      !checked_mul3_u64(Tp, static_cast<uint64_t>(2 * kHs), sizeof(bf), &dpl_b) ||
      !checked_add_aligned(&n, dt_b) || !checked_add_aligned(&n, dxng_b) || !checked_add_aligned(&n, dpl_b)) {
    return false;
  }
  *out = n;
  return true;
}

static inline bool ranges_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return pa < pb + b_bytes && pb < pa + a_bytes;
}

#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
// W10C-FINAL-WIRE: Standalone Blackwell sm_120+ B1_nops (ps=nullptr, gs=nullptr) for TM_in B1
// under sm120_tm_nops (recomputes ps = x_tri @ wo3^T * so + eo and gs = z @ wg3^T * sg + eg on-chip,
// exact 4-thread quad_sum matching pair_cross_fuse_sm120a.cuh B1_MODE==0; 49,792 B = 2 CTAs/SM).
__global__ void __launch_bounds__(256, 2)
tc2_kf_b1_nops_bm64_256t_kernel(
    const tc2_tm_k1k3b::B1FastParams p,
    const bf* __restrict__ wo3,
    const float* __restrict__ so_v,
    const float* __restrict__ eo_v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  using namespace tc2_tm_k1k3b;
  constexpr uint32_t sAOff = 0u, sDgoOff = 16384u, sWOff = 32768u, sS12Off = 49152u;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const uint32_t s_a = s0 + sAOff, s_dgo = s0 + sDgoOff, s_w = s0 + sWOff, s_s12 = s0 + sS12Off;
  uint8_t* s_live = smem + 49664u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int mi = lane >> 3, r8 = lane & 7;
  tc2::trunk::l2_pdl::pdl_wait();
  const int t0 = static_cast<int>(blockIdx.x) * 64;
  const float kr_val = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? __ldg(p.kr_ptr) : 1.0f;
  const float inv_kr = (kr_val > 0.0f) ? (1.0f / kr_val) : 0.0f;

  if (tid < 64) {
    const int tok = t0 + tid;
    uint8_t lv = 1u;
    if (p.mask) {
      uint32_t j = 0u;
      const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
      lv = (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
    }
    s_live[tid] = lv;
  }
  __syncthreads();

  // Stage 1: Load tri_out[128, 64] -> s_a (wmmaj<64>) and compute pacc = tri_out @ wo3^T -> wp_reg[8][2].
  uint32_t wp_reg[8][2];
  {
    const int r_in = tid >> 3, cg = tid & 7, tok = t0 + cg * 8;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int ch = it * 32 + r_in;
      cp_async16(s_a + wmmaj<64>(ch, cg),
                 p.x + static_cast<size_t>(ch) * p.Ts + static_cast<size_t>(tok), 16u);
    }
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();

    float pacc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) pacc[nt][0] = pacc[nt][1] = pacc[nt][2] = pacc[nt][3] = 0.f;
    auto issue_wo3 = [&](int kt, int slot) {
      if (kt < 4) {
        const uint32_t dst = s_w + static_cast<uint32_t>(slot) * 8192u;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int g = tid + 256 * e, r = g >> 2, c = g & 3;
          cp_async16_nb(dst + wkmaj(r, c), wo3 + static_cast<size_t>(r) * 128 + kt * 32 + c * 8);
        }
      }
      cp_async_commit();
    };
    uint32_t boff[2];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) boff[kk] = wkmaj(64 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
    issue_wo3(0, 0);
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      cp_async_wait<0>(); __syncthreads();
      issue_wo3(kt + 1, (kt + 1) & 1);
      const uint32_t sw = s_w + static_cast<uint32_t>(kt & 1) * 8192u;
      uint32_t af[2][4];
      ldsm_x4_t(af[0], s_a + wmmaj<64>(kt * 32 + (mi >> 1) * 8 + r8, 2 * wm + (mi & 1)));
      ldsm_x4_t(af[1], s_a + wmmaj<64>(kt * 32 + 16 + (mi >> 1) * 8 + r8, 2 * wm + (mi & 1)));
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bfrag[4];
          ldsm_x4(bfrag, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
          mma16816(pacc[2 * np], af[kk], bfrag[0], bfrag[1]);
          mma16816(pacc[2 * np + 1], af[kk], bfrag[2], bfrag[3]);
        }
      }
    }
    cp_async_wait<0>(); __syncthreads();

    float ro_p[2], mro_p[2];
    uint8_t act_p[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int trow = 16 * wm + g8 + 8 * rh;
      act_p[rh] = s_live[trow];
      const float2 so = act_p[rh] ? __ldg(p.st_out + (t0 + trow)) : make_float2(0.f, 0.f);
      ro_p[rh] = so.y;
      mro_p[rh] = so.x * so.y;
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q;
      const float2 vso = __ldg(reinterpret_cast<const float2*>(so_v + col));
      const float2 veo = __ldg(reinterpret_cast<const float2*>(eo_v + col));
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        if (act_p[rh]) {
          const float p0 = round_bf16f(fmaf(ro_p[rh], pacc[nt][2 * rh], fmaf(-mro_p[rh], vso.x, veo.x)));
          const float p1 = round_bf16f(fmaf(ro_p[rh], pacc[nt][2 * rh + 1], fmaf(-mro_p[rh], vso.y, veo.y)));
          wp_reg[nt][rh] = pack_bf16(p0, p1);
        } else {
          wp_reg[nt][rh] = 0u;
        }
      }
    }
  }

  // Stage 2: Load z[64, 128] -> s_a and recompute gs = z @ wg3^T, fuse dpr/dgo + s1/s2.
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, kt = g >> 2, c = g & 3;
    const bool live = s_live[r] != 0u;
    cp_async16(s_a + static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c),
               p.z + static_cast<size_t>(live ? (t0 + r) : 0) * 128 + g * 8, live ? 16u : 0u);
  }
  cp_async_commit(); cp_async_wait<0>(); __syncthreads();
  float gacc[8][4];
  gemm_64x128x128_in_smem_256t<false>(s_a, s_w, p.wg3, tid, wm, wn, lane, gacc);
  float rs_i[2], mr_i[2], ro[2];
  uint8_t act[2];
  int trow_v[2];
  uint32_t rj_v[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    trow_v[rh] = 16 * wm + g8 + 8 * rh;
    const int row = t0 + trow_v[rh];
    act[rh] = s_live[trow_v[rh]];
    rj_v[rh] = 0u;
    if (p.keep_u8 != nullptr && act[rh]) p.fdL.div_u(static_cast<uint32_t>(row), rj_v[rh]);
    const float2 si = act[rh] ? __ldg(p.st_in + row) : make_float2(0.f, 0.f);
    const float2 so = act[rh] ? __ldg(p.st_out + row) : make_float2(0.f, 0.f);
    rs_i[rh] = si.y; mr_i[rh] = si.x * si.y; ro[rh] = so.y;
  }
  float s1_acc[2] = {0.f, 0.f}, s2_acc[2] = {0.f, 0.f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int col = 64 * wn + 8 * nt + 2 * q;
    const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg + col));
    const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg + col));
    const float2 vspx = __ldg(reinterpret_cast<const float2*>(p.spx + col));
    const float2 veo2 = __ldg(reinterpret_cast<const float2*>(p.eo2 + col));
    const int kt = col >> 5, c = (col >> 3) & 3;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int row = t0 + trow_v[rh];
      uint32_t dpr_p = 0u, dgo_p = 0u;
      if (act[rh]) {
        const uint32_t yw = __ldg(reinterpret_cast<const uint32_t*>(p.dy + static_cast<size_t>(row) * 128 + col));
        const uint32_t pw = wp_reg[nt][rh];
        uint32_t k0 = 1u, k1 = 1u;
        if (p.keep_u8 != nullptr) {
          const uint8_t* kp = p.keep_u8 + static_cast<size_t>(rj_v[rh]) * 128 + col;
          k0 = __ldg(kp); k1 = __ldg(kp + 1);
        }
        const float fd0 = (p.keep_u8 != nullptr) ? (k0 ? inv_kr : 0.f) : 1.f;
        const float fd1 = (p.keep_u8 != nullptr) ? (k1 ? inv_kr : 0.f) : 1.f;
        const float fyd0 = (fd0 != 0.f) ? round_bf16f(bf16lo(yw) * fd0) : 0.f;
        const float fyd1 = (fd1 != 0.f) ? round_bf16f(bf16hi(yw) * fd1) : 0.f;
        const float fg0 = round_bf16f(fmaf(rs_i[rh], gacc[nt][2 * rh], fmaf(-mr_i[rh], vsg.x, veg.x)));
        const float fg1 = round_bf16f(fmaf(rs_i[rh], gacc[nt][2 * rh + 1], fmaf(-mr_i[rh], vsg.y, veg.y)));
        const float sv0 = fmaf(0.5f, tanh_approx(fg0), 0.5f);
        const float sv1 = fmaf(0.5f, tanh_approx(fg1), 0.5f);
        const float pv0 = 2.f * bf16lo(pw), pv1 = 2.f * bf16hi(pw);
        const float dp0 = fyd0 * sv0, dp1 = fyd1 * sv1;
        dpr_p = pack_bf16(dp0 * ro[rh], dp1 * ro[rh]);
        dgo_p = pack_bf16(fyd0 * pv0 * sv0 * (1.f - sv0), fyd1 * pv1 * sv1 * (1.f - sv1));
        s1_acc[rh] = fmaf(dp0, vspx.x, fmaf(dp1, vspx.y, s1_acc[rh]));
        s2_acc[rh] = fmaf(dp0, pv0 - veo2.x, fmaf(dp1, pv1 - veo2.y, s2_acc[rh]));
      }
      const uint32_t off = static_cast<uint32_t>(kt) * 4096u + wkmaj(trow_v[rh], c) + static_cast<uint32_t>(q) * 4u;
      sts32(s_a + off, dpr_p); sts32(s_dgo + off, dgo_p);
    }
  }
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const float q1 = quad_sum(s1_acc[rh]), q2 = quad_sum(s2_acc[rh]);
    if (q == 0 && wn == 0) {
      sts64(s_s12 + static_cast<uint32_t>(trow_v[rh]) * 8u, make_uint2(__float_as_uint(q1), __float_as_uint(q2)));
    }
  }
  __syncthreads();
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const float q1 = quad_sum(s1_acc[rh]), q2 = quad_sum(s2_acc[rh]);
    if (q == 0 && wn == 1) {
      const uint2 u0 = lds64(s_s12 + static_cast<uint32_t>(trow_v[rh]) * 8u);
      sts64(s_s12 + static_cast<uint32_t>(trow_v[rh]) * 8u,
            make_uint2(__float_as_uint(__uint_as_float(u0.x) + q1),
                       __float_as_uint(__uint_as_float(u0.y) + q2)));
    }
  }
  __syncthreads();

  float acc[8][4];
  gemm_64x128x128_in_smem_256t<false>(s_a, s_w, p.wo_t, tid, wm, wn, lane, acc);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = 64 * wn + 8 * nt + 2 * q;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int r = 16 * wm + g8 + 8 * rh, g = r >> 3, in_g = r & 7;
      const uint32_t pk = pack_bf16(acc[nt][2 * rh], acc[nt][2 * rh + 1]);
      sts16(s_a + swz64(c0, g) + in_g * 2u, static_cast<uint16_t>(pk & 0xffffu));
      sts16(s_a + swz64(c0 + 1, g) + in_g * 2u, static_cast<uint16_t>(pk >> 16));
    }
  }
  __syncthreads();
  {
    const int r_in = tid >> 3, g = tid & 7, tok_b = t0 + g * 8;
    float mu[8], a1[8], a2r[8];
    uint8_t live_tok[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = g * 8 + e, tok = t0 + r;
      const bool live = s_live[r] != 0u;
      live_tok[e] = live ? 1u : 0u;
      if (live) {
        const float2 so = __ldg(p.st_out + tok);
        const uint2 u = lds64(s_s12 + static_cast<uint32_t>(r) * 8u);
        const float s1 = __uint_as_float(u.x), s2 = __uint_as_float(u.y);
        mu[e] = so.x; a1[e] = so.y * s1 * (1.f / 128.f); a2r[e] = so.y * so.y * s2 * (1.f / 128.f);
      } else { mu[e] = a1[e] = a2r[e] = 0.f; }
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int ch = it * 32 + r_in;
      const float gc = __ldg(p.go + ch);
      const uint4 dv_u = lds128(s_a + swz64(ch, g));
      const uint4 xv_u = ld_plane_u4_safe<false>(p.x + static_cast<size_t>(ch) * p.Ts, tok_b, p.T, p.L, p.Ls, p.fdL);
      const uint32_t dw[4] = {dv_u.x, dv_u.y, dv_u.z, dv_u.w};
      const uint32_t xw[4] = {xv_u.x, xv_u.y, xv_u.z, xv_u.w};
      uint32_t ow[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float o0 = live_tok[2 * e] ? (gc * bf16lo(dw[e]) - a1[2 * e] - (bf16lo(xw[e]) - mu[2 * e]) * a2r[2 * e]) : 0.f;
        const float o1 = live_tok[2 * e + 1] ? (gc * bf16hi(dw[e]) - a1[2 * e + 1] - (bf16hi(xw[e]) - mu[2 * e + 1]) * a2r[2 * e + 1]) : 0.f;
        ow[e] = pack_bf16(o0, o1);
      }
      st_plane_u4_safe<false>(p.dt + static_cast<size_t>(ch) * p.Ts,
                              make_uint4(ow[0], ow[1], ow[2], ow[3]), tok_b, p.T, p.L, p.Ls, p.fdL, p.ef_writes);
    }
    __syncthreads();
  }

  gemm_64x128x128_in_smem_256t<true>(s_dgo, s_w, p.wgo_raw, tid, wm, wn, lane, acc);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c2 = (64 * wn + 8 * nt + 2 * q) >> 1, g = c2 >> 2, wg_i = c2 & 3;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      sts32(s_a + swz128(16 * wm + g8 + 8 * rh, g) + static_cast<uint32_t>(wg_i) * 4u,
            pack_bf16(acc[nt][2 * rh], acc[nt][2 * rh + 1]));
    }
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, row = t0 + r;
    kf_st_u4_pol(p.dxn_g + static_cast<size_t>(row) * 128 + g * 8,
                 s_live[r] ? lds128(s_a + swz128(r, g)) : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#else
  (void)p; (void)wo3; (void)so_v; (void)eo_v;
#endif
}

// W15-3: Non-persistent B1_nops optimized for L >= 512 on sm_120+ (cp.async16 dy overlapped with z,
// exact match to tc2_kf_b1_nops_bm64_256t_kernel, 49,792 B = 2 CTAs/SM, 128 regs, 0 B spills).
__global__ void __launch_bounds__(256, 2)
tc2_kf_b1_nops_opt_bm64_256t_kernel(
    const tc2_tm_k1k3b::B1FastParams p,
    const bf* __restrict__ wo3,
    const float* __restrict__ so_v,
    const float* __restrict__ eo_v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  using namespace tc2_tm_k1k3b;
  constexpr uint32_t sAOff = 0u, sDgoOff = 16384u, sWOff = 32768u, sS12Off = 49152u;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const uint32_t s_a = s0 + sAOff, s_dgo = s0 + sDgoOff, s_w = s0 + sWOff, s_s12 = s0 + sS12Off;
  uint8_t* s_live = smem + 49664u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g8 = lane >> 2, q = lane & 3;
  const int mi = lane >> 3, r8 = lane & 7;
  tc2::trunk::l2_pdl::pdl_wait();
  const int t0 = static_cast<int>(blockIdx.x) * 64;
  const float kr_val = (p.keep_u8 != nullptr && p.kr_ptr != nullptr) ? __ldg(p.kr_ptr) : 1.0f;
  const float inv_kr = (kr_val > 0.0f) ? (1.0f / kr_val) : 0.0f;

  if (tid < 64) {
    const int tok = t0 + tid;
    uint8_t lv = 1u;
    if (p.mask) {
      uint32_t j = 0u;
      const uint32_t i = p.fdL.div_u(static_cast<uint32_t>(tok), j);
      lv = (__ldg(p.mask + i) != 0 && __ldg(p.mask + j) != 0) ? 1u : 0u;
    }
    s_live[tid] = lv;
  }
  __syncthreads();

  uint32_t wp_reg[8][2];
  {
    const int r_in = tid >> 3, cg = tid & 7, tok = t0 + cg * 8;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int ch = it * 32 + r_in;
      cp_async16(s_a + wmmaj<64>(ch, cg),
                 p.x + static_cast<size_t>(ch) * p.Ts + static_cast<size_t>(tok), 16u);
    }
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();

    float pacc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) pacc[nt][0] = pacc[nt][1] = pacc[nt][2] = pacc[nt][3] = 0.f;
    auto issue_wo3 = [&](int kt, int slot) {
      if (kt < 4) {
        const uint32_t dst = s_w + static_cast<uint32_t>(slot) * 8192u;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int g = tid + 256 * e, r = g >> 2, c = g & 3;
          cp_async16_nb(dst + wkmaj(r, c), wo3 + static_cast<size_t>(r) * 128 + kt * 32 + c * 8);
        }
      }
      cp_async_commit();
    };
    uint32_t boff[2];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) boff[kk] = wkmaj(64 * wn + r8 + (mi >> 1) * 8, 2 * kk + (mi & 1));
    issue_wo3(0, 0);
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      cp_async_wait<0>(); __syncthreads();
      issue_wo3(kt + 1, (kt + 1) & 1);
      const uint32_t sw = s_w + static_cast<uint32_t>(kt & 1) * 8192u;
      uint32_t af[2][4];
      ldsm_x4_t(af[0], s_a + wmmaj<64>(kt * 32 + (mi >> 1) * 8 + r8, 2 * wm + (mi & 1)));
      ldsm_x4_t(af[1], s_a + wmmaj<64>(kt * 32 + 16 + (mi >> 1) * 8 + r8, 2 * wm + (mi & 1)));
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bfrag[4];
          ldsm_x4(bfrag, sw + boff[kk] + static_cast<uint32_t>(np) * 1024u);
          mma16816(pacc[2 * np], af[kk], bfrag[0], bfrag[1]);
          mma16816(pacc[2 * np + 1], af[kk], bfrag[2], bfrag[3]);
        }
      }
    }
    cp_async_wait<0>(); __syncthreads();

    float ro_p[2], mro_p[2];
    uint8_t act_p[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int trow = 16 * wm + g8 + 8 * rh;
      act_p[rh] = s_live[trow];
      const float2 so = act_p[rh] ? __ldg(p.st_out + (t0 + trow)) : make_float2(0.f, 0.f);
      ro_p[rh] = so.y; mro_p[rh] = so.x * so.y;
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = 64 * wn + 8 * nt + 2 * q;
      const float2 vso = __ldg(reinterpret_cast<const float2*>(so_v + col));
      const float2 veo = __ldg(reinterpret_cast<const float2*>(eo_v + col));
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        if (act_p[rh]) {
          const float p0 = round_bf16f(fmaf(ro_p[rh], pacc[nt][2 * rh], fmaf(-mro_p[rh], vso.x, veo.x)));
          const float p1 = round_bf16f(fmaf(ro_p[rh], pacc[nt][2 * rh + 1], fmaf(-mro_p[rh], vso.y, veo.y)));
          wp_reg[nt][rh] = pack_bf16(p0, p1);
        } else {
          wp_reg[nt][rh] = 0u;
        }
      }
    }
  }

  // Stage 2: Overlap cp.async16 of BOTH z[64, 128] -> s_a AND dy[64, 128] -> s_dgo!
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, kt = g >> 2, c = g & 3;
    const bool live = s_live[r] != 0u;
    const size_t off = static_cast<size_t>(live ? (t0 + r) : 0) * 128 + g * 8;
    const uint32_t sm_off = static_cast<uint32_t>(kt) * 4096u + wkmaj(r, c);
    cp_async16(s_a + sm_off, p.z + off, live ? 16u : 0u);
    cp_async16(s_dgo + sm_off, p.dy + off, live ? 16u : 0u);
  }
  cp_async_commit(); cp_async_wait<0>(); __syncthreads();
  float gacc[8][4];
  gemm_64x128x128_in_smem_256t<false>(s_a, s_w, p.wg3, tid, wm, wn, lane, gacc);
  float rs_i[2], mr_i[2], ro[2];
  uint8_t act[2];
  int trow_v[2];
  uint32_t rj_v[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    trow_v[rh] = 16 * wm + g8 + 8 * rh;
    const int row = t0 + trow_v[rh];
    act[rh] = s_live[trow_v[rh]];
    rj_v[rh] = 0u;
    if (p.keep_u8 != nullptr && act[rh]) p.fdL.div_u(static_cast<uint32_t>(row), rj_v[rh]);
    const float2 si = act[rh] ? __ldg(p.st_in + row) : make_float2(0.f, 0.f);
    const float2 so = act[rh] ? __ldg(p.st_out + row) : make_float2(0.f, 0.f);
    rs_i[rh] = si.y; mr_i[rh] = si.x * si.y; ro[rh] = so.y;
  }
  float s1_acc[2] = {0.f, 0.f}, s2_acc[2] = {0.f, 0.f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int col = 64 * wn + 8 * nt + 2 * q;
    const float2 vsg = __ldg(reinterpret_cast<const float2*>(p.sg + col));
    const float2 veg = __ldg(reinterpret_cast<const float2*>(p.eg + col));
    const float2 vspx = __ldg(reinterpret_cast<const float2*>(p.spx + col));
    const float2 veo2 = __ldg(reinterpret_cast<const float2*>(p.eo2 + col));
    const int kt = col >> 5, c = (col >> 3) & 3;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const uint32_t off = static_cast<uint32_t>(kt) * 4096u + wkmaj(trow_v[rh], c) + static_cast<uint32_t>(q) * 4u;
      uint32_t dpr_p = 0u, dgo_p = 0u;
      if (act[rh]) {
        const uint32_t yw = lds32(s_dgo + off);
        const uint32_t pw = wp_reg[nt][rh];
        uint32_t k0 = 1u, k1 = 1u;
        if (p.keep_u8 != nullptr) {
          const uint8_t* kp = p.keep_u8 + static_cast<size_t>(rj_v[rh]) * 128 + col;
          k0 = __ldg(kp); k1 = __ldg(kp + 1);
        }
        const float fd0 = (p.keep_u8 != nullptr) ? (k0 ? inv_kr : 0.f) : 1.f;
        const float fd1 = (p.keep_u8 != nullptr) ? (k1 ? inv_kr : 0.f) : 1.f;
        const float fyd0 = (fd0 != 0.f) ? round_bf16f(bf16lo(yw) * fd0) : 0.f;
        const float fyd1 = (fd1 != 0.f) ? round_bf16f(bf16hi(yw) * fd1) : 0.f;
        const float fg0 = round_bf16f(fmaf(rs_i[rh], gacc[nt][2 * rh], fmaf(-mr_i[rh], vsg.x, veg.x)));
        const float fg1 = round_bf16f(fmaf(rs_i[rh], gacc[nt][2 * rh + 1], fmaf(-mr_i[rh], vsg.y, veg.y)));
        const float sv0 = fmaf(0.5f, tanh_approx(fg0), 0.5f);
        const float sv1 = fmaf(0.5f, tanh_approx(fg1), 0.5f);
        const float pv0 = 2.f * bf16lo(pw), pv1 = 2.f * bf16hi(pw);
        const float dp0 = fyd0 * sv0, dp1 = fyd1 * sv1;
        dpr_p = pack_bf16(dp0 * ro[rh], dp1 * ro[rh]);
        dgo_p = pack_bf16(fyd0 * pv0 * sv0 * (1.f - sv0), fyd1 * pv1 * sv1 * (1.f - sv1));
        s1_acc[rh] = fmaf(dp0, vspx.x, fmaf(dp1, vspx.y, s1_acc[rh]));
        s2_acc[rh] = fmaf(dp0, pv0 - veo2.x, fmaf(dp1, pv1 - veo2.y, s2_acc[rh]));
      }
      sts32(s_a + off, dpr_p); sts32(s_dgo + off, dgo_p);
    }
  }
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const float q1 = quad_sum(s1_acc[rh]), q2 = quad_sum(s2_acc[rh]);
    if (q == 0 && wn == 0) {
      sts64(s_s12 + static_cast<uint32_t>(trow_v[rh]) * 8u, make_uint2(__float_as_uint(q1), __float_as_uint(q2)));
    }
  }
  __syncthreads();
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const float q1 = quad_sum(s1_acc[rh]), q2 = quad_sum(s2_acc[rh]);
    if (q == 0 && wn == 1) {
      const uint2 u0 = lds64(s_s12 + static_cast<uint32_t>(trow_v[rh]) * 8u);
      sts64(s_s12 + static_cast<uint32_t>(trow_v[rh]) * 8u,
            make_uint2(__float_as_uint(__uint_as_float(u0.x) + q1),
                       __float_as_uint(__uint_as_float(u0.y) + q2)));
    }
  }
  __syncthreads();

  float acc[8][4];
  gemm_64x128x128_in_smem_256t<false>(s_a, s_w, p.wo_t, tid, wm, wn, lane, acc);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = 64 * wn + 8 * nt + 2 * q;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int r = 16 * wm + g8 + 8 * rh, g = r >> 3, in_g = r & 7;
      const uint32_t pk = pack_bf16(acc[nt][2 * rh], acc[nt][2 * rh + 1]);
      sts16(s_a + swz64(c0, g) + in_g * 2u, static_cast<uint16_t>(pk & 0xffffu));
      sts16(s_a + swz64(c0 + 1, g) + in_g * 2u, static_cast<uint16_t>(pk >> 16));
    }
  }
  __syncthreads();
  {
    const int r_in = tid >> 3, g = tid & 7, tok_b = t0 + g * 8;
    float mu[8], a1[8], a2r[8];
    uint8_t live_tok[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = g * 8 + e, tok = t0 + r;
      const bool live = s_live[r] != 0u;
      live_tok[e] = live ? 1u : 0u;
      if (live) {
        const float2 so = __ldg(p.st_out + tok);
        const uint2 u = lds64(s_s12 + static_cast<uint32_t>(r) * 8u);
        const float s1 = __uint_as_float(u.x), s2 = __uint_as_float(u.y);
        mu[e] = so.x; a1[e] = so.y * s1 * (1.f / 128.f); a2r[e] = so.y * so.y * s2 * (1.f / 128.f);
      } else { mu[e] = a1[e] = a2r[e] = 0.f; }
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int ch = it * 32 + r_in;
      const float gc = __ldg(p.go + ch);
      const uint4 dv_u = lds128(s_a + swz64(ch, g));
      const uint4 xv_u = ld_plane_u4_safe<false>(p.x + static_cast<size_t>(ch) * p.Ts, tok_b, p.T, p.L, p.Ls, p.fdL);
      const uint32_t dw[4] = {dv_u.x, dv_u.y, dv_u.z, dv_u.w};
      const uint32_t xw[4] = {xv_u.x, xv_u.y, xv_u.z, xv_u.w};
      uint32_t ow[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float o0 = live_tok[2 * e] ? (gc * bf16lo(dw[e]) - a1[2 * e] - (bf16lo(xw[e]) - mu[2 * e]) * a2r[2 * e]) : 0.f;
        const float o1 = live_tok[2 * e + 1] ? (gc * bf16hi(dw[e]) - a1[2 * e + 1] - (bf16hi(xw[e]) - mu[2 * e + 1]) * a2r[2 * e + 1]) : 0.f;
        ow[e] = pack_bf16(o0, o1);
      }
      st_plane_u4_safe<false>(p.dt + static_cast<size_t>(ch) * p.Ts,
                              make_uint4(ow[0], ow[1], ow[2], ow[3]), tok_b, p.T, p.L, p.Ls, p.fdL, p.ef_writes);
    }
    __syncthreads();
  }

  gemm_64x128x128_in_smem_256t<true>(s_dgo, s_w, p.wgo_raw, tid, wm, wn, lane, acc);
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c2 = (64 * wn + 8 * nt + 2 * q) >> 1, g = c2 >> 2, wg_i = c2 & 3;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      sts32(s_a + swz128(16 * wm + g8 + 8 * rh, g) + static_cast<uint32_t>(wg_i) * 4u,
            pack_bf16(acc[nt][2 * rh], acc[nt][2 * rh + 1]));
    }
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int idx = tid + 256 * e, r = idx >> 4, g = idx & 15, row = t0 + r;
    kf_st_u4_pol(p.dxn_g + static_cast<size_t>(row) * 128 + g * 8,
                 s_live[r] ? lds128(s_a + swz128(r, g)) : make_uint4(0u, 0u, 0u, 0u), p.ef_writes);
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#else
  (void)p; (void)wo3; (void)so_v; (void)eo_v;
#endif
}
#endif
struct LiveRange { const void* ptr; uint64_t bytes; bool writable; };
static inline bool any_rw_overlap(const LiveRange* ranges, int count) noexcept {
  for (int i = 0; i < count; ++i) {
    if (!ranges[i].ptr || ranges[i].bytes == 0) continue;
    for (int j = i + 1; j < count; ++j) {
      if (!ranges[j].ptr || ranges[j].bytes == 0) continue;
      if (!ranges[i].writable && !ranges[j].writable) continue;
      if (ranges_overlap(ranges[i].ptr, ranges[i].bytes, ranges[j].ptr, ranges[j].bytes)) return true;
    }
  }
  return false;
}
static inline bool range_valid_ptr(const void* base, uint64_t bytes) noexcept {
  if (!base) return false;
  return reinterpret_cast<uintptr_t>(base) <= UINTPTR_MAX - bytes;
}
static inline bool validate_block_tape(
    const Tc2ExecContext* ctx, const Tc2Dims* dims, const Tc2BlockTapeDesc* tape,
    uint32_t expected_blk_idx) noexcept {
  if (!ctx || !dims || !tape) return false;
  if (!ctx->tape_base || (reinterpret_cast<uintptr_t>(ctx->tape_base) % TC2_CACHE_ALIGN) != 0ULL) return false;
  if (!range_valid_ptr(ctx->tape_base, ctx->tape_bytes)) return false;
  if (tape->block_index >= dims->N_blocks || tape->block_index != expected_blk_idx) return false;
  if ((tape->block_offset % TC2_CACHE_ALIGN) != 0ULL ||
      tape->block_offset > ctx->tape_bytes ||
      tape->block_bytes > ctx->tape_bytes - tape->block_offset) return false;
  struct Span { uint64_t off, len; };
  Span spans[42]; int n = 0;
  auto add = [&](const Tc2TapeSlice& sl) -> bool {
    if (sl.bytes == 0ULL) return true;
    if ((sl.offset % TC2_CACHE_ALIGN) != 0ULL || sl.offset < tape->block_offset) return false;
    const uint64_t rel = sl.offset - tape->block_offset;
    if (rel > tape->block_bytes || sl.bytes > tape->block_bytes - rel || n >= 42) return false;
    spans[n++] = {sl.offset, sl.bytes}; return true;
  };
  const bool alias_pair_in = (tape->opm_first != 0u) && ((tape->save_mask & TC2_SAVE_Z_BOUNDS) != 0u) &&
                             tape->pair_in.offset == tape->z_bounds[0].offset &&
                             tape->pair_in.bytes == tape->z_bounds[0].bytes;
  const bool alias_msa_in = ((tape->save_mask & TC2_SAVE_M_TRACK) != 0u) &&
                            tape->msa_in.offset == tape->msa_row_in.offset &&
                            tape->msa_in.bytes == tape->msa_row_in.bytes;
  if ((!alias_pair_in && !add(tape->pair_in)) || (!alias_msa_in && !add(tape->msa_in))) return false;
  for (int i = 0; i < 5; ++i) if (!add(tape->z_bounds[i])) return false;
  if (!add(tape->msa_row_in) || !add(tape->msa_col_in) || !add(tape->msa_trans_in) ||
      !add(tape->msa_trans_relu_1bit) || !add(tape->opm_in) || !add(tape->opm_left_proj) ||
      !add(tape->opm_right_proj) || !add(tape->pt_relu_1bit)) return false;
  for (int d = 0; d < 2; ++d) {
    if (!add(tape->tm_tri[d]) || !add(tape->tm_st_in[d]) || !add(tape->tm_st_out[d]) ||
        !add(tape->tm_ps[d]) || !add(tape->tm_gs[d]) || !add(tape->tm_planes[d]) ||
        !add(tape->ta_o[d]) || !add(tape->ta_lse[d]) || !add(tape->ta_st_in[d]) ||
        !add(tape->ta_qkvg[d]) || !add(tape->ta_bias[d])) return false;
  }
  for (int i = 0; i < 5; ++i) if (!add(tape->ln_stats[i])) return false;
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j)
      if ((spans[i].off <= spans[j].off) ? (spans[j].off - spans[i].off) < spans[i].len
                                         : (spans[i].off - spans[j].off) < spans[j].len) return false;
  return true;
}
static inline bool slice_valid(
    const void* base, uint64_t total_bytes, const Tc2TapeSlice& s,
    uint64_t min_bytes, uint64_t align, bool required) noexcept {
  if (s.bytes == 0) return !required;
  if (!base) return false;
  const uintptr_t ba = reinterpret_cast<uintptr_t>(base);
  if ((ba % align) != 0u || (s.offset % align) != 0u) return false;
  if (s.offset > total_bytes || min_bytes > s.bytes || s.bytes > total_bytes - s.offset) return false;
  if (ba > UINTPTR_MAX - s.offset || (ba + s.offset) > UINTPTR_MAX - s.bytes) return false;
  return true;
}
template <typename T>
static inline T* slice_ptr(void* base, const Tc2TapeSlice& s) noexcept {
  if (s.bytes == 0 || !base) return nullptr;
  const uintptr_t ba = reinterpret_cast<uintptr_t>(base);
  if (ba > UINTPTR_MAX - s.offset || (ba + s.offset) > UINTPTR_MAX - s.bytes) return nullptr;
  return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + s.offset);
}
static inline bool valid_pair_view(const Tc2ConstTensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && (reinterpret_cast<uintptr_t>(v.ptr) % 16u) == 0u &&
         v.dtype == TC2_DTYPE_BF16 && v.rows >= T && v.cols == kD && v.ld == kD;
}
static inline bool valid_pair_view_mut(const Tc2TensorView& v, uint64_t T) noexcept {
  return v.ptr != nullptr && (reinterpret_cast<uintptr_t>(v.ptr) % 16u) == 0u &&
         v.dtype == TC2_DTYPE_BF16 && v.rows >= T && v.cols == kD && v.ld == kD;
}
struct ScratchBump {
  uint8_t* base = nullptr; uint64_t cap = 0; uint64_t off = 0;
  template <typename T>
  T* take(uint64_t count, bool* ok) noexcept {
    if (count == 0) return nullptr;
    if (!base) { *ok = false; return nullptr; }
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
    if ((base_addr % TC2_CACHE_ALIGN) != 0u) { *ok = false; return nullptr; }
    uint64_t bytes = 0, start = 0;
    if (!checked_mul_u64(count, sizeof(T), &bytes) || !align256_checked_u64(off, &start) ||
        start > cap || bytes > cap - start || base_addr > UINTPTR_MAX - start ||
        (base_addr + start) > UINTPTR_MAX - bytes) { *ok = false; return nullptr; }
    T* ptr = reinterpret_cast<T*>(base + start);
    off = start + bytes;
    return ptr;
  }
};
static inline int get_dev(const Tc2ExecContext* ctx) noexcept {
  if (ctx) return static_cast<int>(ctx->device_ordinal);
  int dev = 0; cudaGetDevice(&dev); return dev;
}
static inline cudaError_t contract_planes(
    int mode, const bf* a, const bf* b, bf* out, int ch, int L,
    cudaStream_t stream, int dev, void* cublas_ws, size_t cublas_ws_bytes, int force_cfg = -1) {
  if (force_cfg >= 0) {
    if ((L % 16) != 0) return cudaErrorInvalidValue;
    return tc2_tm_k1k3b_panres_priv::contract::run_cfg(a, b, out, L, ch, mode, force_cfg, stream);
  }
  if (force_cfg != -2 && (L % 16) == 0) {
    const int tile_cfg = tc2_tm_k1k3b_panres_priv::contract::sm120_tile_for(mode, ch, L);
    if (tile_cfg >= 0) return tc2_tm_k1k3b_panres_priv::contract::run_cfg(a, b, out, L, ch, mode, tile_cfg, stream);
  }
  ScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  cublasHandle_t handle = blas.get();
  if (!handle) return cudaErrorInitializationError;
  const cublasOperation_t opB = (mode == 0 || mode == 3) ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t opA = (mode == 1 || mode == 3) ? CUBLAS_OP_T : CUBLAS_OP_N;
  const float alpha = 1.0f, beta = 0.0f;
  const long long stride = static_cast<long long>(L) * L;
  const cublasStatus_t st = cublasGemmStridedBatchedEx(
      handle, opB, opA, L, L, L, &alpha, b, CUDA_R_16BF, L, stride,
      a, CUDA_R_16BF, L, stride, &beta, out, CUDA_R_16BF, L, stride,
      ch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}
static inline Tc2Status map_cuda_err(cudaError_t e) noexcept {
  if (e == cudaSuccess) return TC2_OK;
  if (e == cudaErrorInvalidValue) return TC2_ERR_INVALID_ARG;
  if (e == cudaErrorMemoryAllocation) return TC2_ERR_OOM;
  if (e == cudaErrorStreamCaptureUnsupported) return TC2_ERR_CAPTURE_UNSAFE;
  return TC2_ERR_CUDA;
}

static __global__ void tc2_kf_unpad_bias_4x_kernel(const bf* __restrict__ src, bf* __restrict__ dst, int L, int Lp) {
  const size_t T = static_cast<size_t>(L) * static_cast<size_t>(L);
  const size_t Tp = static_cast<size_t>(Lp) * static_cast<size_t>(Lp);
  const size_t total = 4ULL * T;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const size_t h = idx / T;
  const size_t rem = idx - h * T;
  const size_t i = rem / static_cast<size_t>(L);
  const size_t j = rem - i * static_cast<size_t>(L);
  dst[idx] = src[h * Tp + i * static_cast<size_t>(Lp) + j];
}

static __global__ void tc2_kf_unpad_ln_stats_kernel(const float2* __restrict__ src, float2* __restrict__ dst, int L, int Lp) {
  const size_t T = static_cast<size_t>(L) * static_cast<size_t>(L);
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= T) return;
  const size_t i = idx / static_cast<size_t>(L);
  const size_t j = idx - i * static_cast<size_t>(L);
  dst[idx] = src[i * static_cast<size_t>(Lp) + j];
}

// Lightweight compact LN stats (+ optional exact TA_start bias_out) emitter for
// RowSpan64 (keeps K3_rs at 0 B spills and guarantees fwd/bwd always agree on use_rs).
template <bool EMIT_BIAS>
static __global__ void tc2_kf_compute_ln_stats_and_bias_kernel(
    const bf* __restrict__ z, const uint8_t* __restrict__ mask,
    float2* __restrict__ out, int T, int L, float eps, FastDiv fdL,
    tc2_tm_k1k3b::BiasOutOpt bopt) {
  const int tid = threadIdx.x;
  const int r_in = tid >> 4, cg = tid & 15;
  const int row = static_cast<int>(blockIdx.x) * 16 + r_in;
  if (row >= T) return;
  uint32_t j_idx = 0u;
  bool lv = true;
  if (mask != nullptr) {
    const uint32_t i = fdL.div_u(static_cast<uint32_t>(row), j_idx);
    lv = (__ldg(mask + i) != 0) && (__ldg(mask + j_idx) != 0);
  } else if constexpr (EMIT_BIAS) {
    fdL.div_u(static_cast<uint32_t>(row), j_idx);
  }
  const float inv_d = 1.f / 128.f;
  const float dead_rstd = rsqrtf(eps);
  if constexpr (!EMIT_BIAS) {
    if (!lv) {
      if (cg == 0 && out != nullptr) out[row] = make_float2(0.f, dead_rstd);
      return;
    }
  }
  float vals[8] = {}, sum = 0.f;
  if (lv) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(z + static_cast<size_t>(row) * kD + cg * 8));
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      vals[2 * i] = tc2_tm_k1k3b::bf16lo(w[i]);
      vals[2 * i + 1] = tc2_tm_k1k3b::bf16hi(w[i]);
      sum += vals[2 * i] + vals[2 * i + 1];
    }
  }
  const float mean = tc2_tm_k1k3b::half_warp_sum(sum) * inv_d;
  float sq = 0.f;
  if (lv) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float d = vals[i] - mean;
      sq = fmaf(d, d, sq);
    }
  }
  const float var = tc2_tm_k1k3b::half_warp_sum(sq) * inv_d;
  if (cg == 0 && out != nullptr) {
    out[row] = lv ? make_float2(mean, rsqrtf(var + eps)) : make_float2(0.f, dead_rstd);
  }
  if constexpr (EMIT_BIAS) {
    const float rstd_ta = lv ? rsqrtf(var + bopt.eps_ta) : 0.f;
    float xn_ta[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) xn_ta[e] = lv ? tc2_tm_k1k3b::round_bf16f((vals[e] - mean) * rstd_ta) : 0.f;
    const int base_c = cg * 8;
    float bh[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(bopt.wb_ta + static_cast<size_t>(h) * kD + base_c));
      const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
      float dot_g = 0.f, dot_b = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float gx = __ldg(bopt.gamma_ta + base_c + 2 * e);
        const float gy = __ldg(bopt.gamma_ta + base_c + 2 * e + 1);
        const float bx = __ldg(bopt.beta_ta + base_c + 2 * e);
        const float by = __ldg(bopt.beta_ta + base_c + 2 * e + 1);
        const float w0 = tc2_tm_k1k3b::bf16lo(ww[e]), w1 = tc2_tm_k1k3b::bf16hi(ww[e]);
        const float wg0 = tc2_tm_k1k3b::round_bf16f(w0 * gx);
        const float wg1 = tc2_tm_k1k3b::round_bf16f(w1 * gy);
        dot_b = fmaf(w1, by, fmaf(w0, bx, dot_b));
        dot_g = fmaf(xn_ta[2 * e], wg0, fmaf(xn_ta[2 * e + 1], wg1, dot_g));
      }
      bh[h] = tc2_tm_k1k3b::half_warp_sum(dot_b) + tc2_tm_k1k3b::half_warp_sum(dot_g);
    }
    if (cg == 0) {
      bool any_live = (mask == nullptr);
      if (!any_live) {
        for (int i = 0; i < L; ++i) {
          if (__ldg(mask + i) != 0) { any_live = true; break; }
        }
      }
      const bool keep_b = !mask || (__ldg(mask + j_idx) != 0) || (j_idx == 0u && !any_live);
      const bf neg_b = __float2bfloat16_rn(bopt.bias_masked_val);
      const size_t LL = static_cast<size_t>(T);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        bopt.bias_out[static_cast<size_t>(h) * LL + static_cast<size_t>(row)] =
            keep_b ? __float2bfloat16_rn(bh[h] * bopt.bias_scale) : neg_b;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// RowSpan64 cfg16_rect: pure cp.async16 rectangular [L, L] contraction inside
// [L, Ls] planes (Ls = (L+7)&~7, Ts = L*Ls, L > 128, (L%128) in [1, 80]).
// ---------------------------------------------------------------------------
struct RectParams { const bf* a; const bf* b; bf* out; int L, Ls, ch; size_t Ts; };

template <int BM, int BN, bool AM, bool BMN>
__device__ __forceinline__ void rect_load_panel(
    const bf* src, uint32_t dst_base, int base_mn, int k0, int L, int Ls, int tid) {
  constexpr int K_B = 32, TOTAL_U4 = (BM * K_B) / 8;
  constexpr int CA = AM ? (BM / 8) : (K_B / 8);
#pragma unroll 1
  for (int idx = tid; idx < TOTAL_U4; idx += 128) {
    const int r = idx / CA, c = idx - r * CA;
    const uint32_t soff = AM ? ((BM == 80) ? tc2_tm_k1k3b_panres_priv::contract::fringe_mn80_off(r, c)
                                           : tc2_tm_k1k3b_panres_priv::contract::offset<CA>(r, c))
                             : tc2_tm_k1k3b_panres_priv::contract::offset<4>(r, c);
    const int gr = AM ? (k0 + r) : (base_mn + r);
    const int gc = AM ? (base_mn + c * 8) : (k0 + c * 8);
    const bool ok = (gr < L) && (gc < L);
    if (ok && (gc + 8 <= L)) {
      tc2_tm_k1k3b::cp_async16(dst_base + soff, src + static_cast<size_t>(gr) * Ls + gc, 16u);
    } else if (ok) {
      // Tail vector containing L-1: direct masked load + sts128 (disjoint slot address,
      // synchronized by __syncthreads() after cp_async_wait) avoids any dead-tail NaN leak!
      const int valid_n = L - gc;
      const bf* gp = src + static_cast<size_t>(gr) * Ls + gc;
      uint16_t raw[8] = {};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        if (e < valid_n) raw[e] = *reinterpret_cast<const uint16_t*>(gp + e);
      }
      uint4 v;
      v.x = static_cast<uint32_t>(raw[0]) | (static_cast<uint32_t>(raw[1]) << 16);
      v.y = static_cast<uint32_t>(raw[2]) | (static_cast<uint32_t>(raw[3]) << 16);
      v.z = static_cast<uint32_t>(raw[4]) | (static_cast<uint32_t>(raw[5]) << 16);
      v.w = static_cast<uint32_t>(raw[6]) | (static_cast<uint32_t>(raw[7]) << 16);
      tc2_tm_k1k3b::sts128(dst_base + soff, v);
    } else {
      tc2_tm_k1k3b::cp_async16(dst_base + soff, src, 0u);
    }
  }
}

template <int BM, int BN, bool AM, bool BMN, bool K_TAIL>
__device__ __forceinline__ void rect_tile_128x80(
    const RectParams& p, int channel, int i0, int j0, uint8_t* storage) {
  using namespace tc2_tm_k1k3b;
  constexpr int BK = 32, ST = 3, AS = BM * BK * 2, BS = BN * BK * 2, STAGE = AS + BS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int L = p.L, Ls = p.Ls;
  const int steps = K_TAIL ? ((L + BK - 1) / BK) : (L / BK);
  const int rem_k = K_TAIL ? (L - (steps - 1) * BK) : BK;
  const size_t plane = static_cast<size_t>(channel) * p.Ts;
  const bf *pa = p.a + plane, *pb = p.b + plane;
  const uint32_t s0 = smem_u32(storage);
  auto load_stage = [&](int kt, int slot) {
    const uint32_t base = s0 + static_cast<uint32_t>(slot) * STAGE;
    rect_load_panel<BM, BN, AM, BMN>(pa, base, i0, kt * BK, L, Ls, tid);
    rect_load_panel<BN, BM, BMN, AM>(pb, base + AS, j0, kt * BK, L, Ls, tid);
  };
  auto ao_for = [&](int m16, int ks) -> uint32_t {
    if constexpr (AM) {
      const int rk = ks * 16 + (lane & 7) + 8 * (lane >> 4), c8 = 2 * m16 + ((lane >> 3) & 1);
      return (BM == 80) ? tc2_tm_k1k3b_panres_priv::contract::fringe_mn80_off(rk, c8)
                        : tc2_tm_k1k3b_panres_priv::contract::offset<BM / 8>(rk, c8);
    }
    return tc2_tm_k1k3b_panres_priv::contract::offset<4>(m16 * 16 + (lane & 15), ks * 2 + (lane >> 4));
  };
  auto bo_for = [&](int np, int ks) -> uint32_t {
    if constexpr (BMN) {
      const int rk = ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c8 = np * 2 + (lane >> 4);
      return AS + ((BN == 80) ? tc2_tm_k1k3b_panres_priv::contract::fringe_mn80_off(rk, c8)
                              : tc2_tm_k1k3b_panres_priv::contract::offset<BN / 8>(rk, c8));
    }
    return AS + tc2_tm_k1k3b_panres_priv::contract::offset<4>(np * 16 + (lane & 7) + 8 * (lane >> 4), ks * 2 + ((lane >> 3) & 1));
  };
  auto load_a = [&](uint32_t (&af)[4], uint32_t base, int m16, int ks) {
    if constexpr (AM) ldsm_x4_t(af, base + ao_for(m16, ks)); else ldsm_x4(af, base + ao_for(m16, ks));
  };
  auto load_b = [&](uint32_t (&bf_)[4], uint32_t base, int np, int ks) {
    if constexpr (BMN) ldsm_x4_t(bf_, base + bo_for(np, ks)); else ldsm_x4(bf_, base + bo_for(np, ks));
  };
  auto epi_off = [&](int r, int c8) -> uint32_t {
    if constexpr (BN == 80) return tc2_tm_k1k3b_panres_priv::contract::fringe_epi80_off<BM>(r, c8);
    return tc2_tm_k1k3b_panres_priv::contract::offset<BN / 8>(r, c8);
  };
#pragma unroll 1
  for (int s = 0; s < ST - 1; ++s) { if (s < steps) load_stage(s, s); cp_async_commit(); }
  cp_async_wait<ST - 2>(); __syncthreads();
  int rd = 0, wr = ST - 1;
  if constexpr (BM == 128 && BN == 80) {
    float acc[2][10][4] = {};
#pragma unroll 1
    for (int kt = 0; kt < steps; ++kt) {
      const uint32_t base = s0 + static_cast<uint32_t>(rd) * STAGE;
      const int ks_lim = (K_TAIL && kt == steps - 1 && rem_k <= 16) ? 1 : 2;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        if (ks >= ks_lim) break;
        uint32_t af[2][4]; load_a(af[0], base, warp * 2, ks); load_a(af[1], base, warp * 2 + 1, ks);
#pragma unroll
        for (int np = 0; np < 5; ++np) {
          uint32_t bf_[4]; load_b(bf_, base, np, ks);
          mma16816(acc[0][np * 2], af[0], bf_[0], bf_[1]); mma16816(acc[0][np * 2 + 1], af[0], bf_[2], bf_[3]);
          mma16816(acc[1][np * 2], af[1], bf_[0], bf_[1]); mma16816(acc[1][np * 2 + 1], af[1], bf_[2], bf_[3]);
        }
      }
      cp_async_wait<ST - 3>(); __syncthreads();
      if (kt + ST - 1 < steps) load_stage(kt + ST - 1, wr);
      cp_async_commit();
      rd = (rd + 1 == ST) ? 0 : (rd + 1); wr = (wr + 1 == ST) ? 0 : (wr + 1);
    }
    cp_async_wait<0>(); __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 10; ++nt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          sts32(s0 + epi_off(warp * 32 + mt * 16 + hh * 8 + (lane >> 2), nt) + 4u * (lane & 3u),
                pack_bf16(acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]));
  } else if constexpr (BM == 80 && BN == 128) {
    float acc[5][4][4] = {};
#pragma unroll 1
    for (int kt = 0; kt < steps; ++kt) {
      const uint32_t base = s0 + static_cast<uint32_t>(rd) * STAGE;
      const int ks_lim = (K_TAIL && kt == steps - 1 && rem_k <= 16) ? 1 : 2;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        if (ks >= ks_lim) break;
        uint32_t bf_[2][4]; load_b(bf_[0], base, warp * 2, ks); load_b(bf_[1], base, warp * 2 + 1, ks);
#pragma unroll
        for (int m16 = 0; m16 < 5; ++m16) {
          uint32_t af[4]; load_a(af, base, m16, ks);
          mma16816(acc[m16][0], af, bf_[0][0], bf_[0][1]); mma16816(acc[m16][1], af, bf_[0][2], bf_[0][3]);
          mma16816(acc[m16][2], af, bf_[1][0], bf_[1][1]); mma16816(acc[m16][3], af, bf_[1][2], bf_[1][3]);
        }
      }
      cp_async_wait<ST - 3>(); __syncthreads();
      if (kt + ST - 1 < steps) load_stage(kt + ST - 1, wr);
      cp_async_commit();
      rd = (rd + 1 == ST) ? 0 : (rd + 1); wr = (wr + 1 == ST) ? 0 : (wr + 1);
    }
    cp_async_wait<0>(); __syncthreads();
#pragma unroll
    for (int m16 = 0; m16 < 5; ++m16)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          sts32(s0 + epi_off(m16 * 16 + hh * 8 + (lane >> 2), warp * 4 + nt) + 4u * (lane & 3u),
                pack_bf16(acc[m16][nt][2 * hh], acc[m16][nt][2 * hh + 1]));
  } else if constexpr (BM == 80 && BN == 80) {
    const int wm = warp >> 1, wn = warp & 1;
    float acc_m[2][4][4] = {}, acc_r[2][4] = {}, acc_b[2][4] = {}, acc_c[2][4] = {};
#pragma unroll 1
    for (int kt = 0; kt < steps; ++kt) {
      const uint32_t base = s0 + static_cast<uint32_t>(rd) * STAGE;
      const int ks_lim = (K_TAIL && kt == steps - 1 && rem_k <= 16) ? 1 : 2;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        if (ks >= ks_lim) break;
        uint32_t af[2][4], bf_[2][4];
        load_a(af[0], base, wm * 2, ks); load_a(af[1], base, wm * 2 + 1, ks);
        load_b(bf_[0], base, wn * 2, ks); load_b(bf_[1], base, wn * 2 + 1, ks);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            mma16816(acc_m[mt][np * 2], af[mt], bf_[np][0], bf_[np][1]);
            mma16816(acc_m[mt][np * 2 + 1], af[mt], bf_[np][2], bf_[np][3]);
          }
        load_a(af[0], base, warp, ks); load_b(bf_[0], base, 4, ks);
        mma16816(acc_r[0], af[0], bf_[0][0], bf_[0][1]); mma16816(acc_r[1], af[0], bf_[0][2], bf_[0][3]);
        load_a(af[1], base, 4, ks); load_b(bf_[1], base, warp, ks);
        mma16816(acc_b[0], af[1], bf_[1][0], bf_[1][1]); mma16816(acc_b[1], af[1], bf_[1][2], bf_[1][3]);
        if (warp == 0) { mma16816(acc_c[0], af[1], bf_[0][0], bf_[0][1]); mma16816(acc_c[1], af[1], bf_[0][2], bf_[0][3]); }
      }
      cp_async_wait<ST - 3>(); __syncthreads();
      if (kt + ST - 1 < steps) load_stage(kt + ST - 1, wr);
      cp_async_commit();
      rd = (rd + 1 == ST) ? 0 : (rd + 1); wr = (wr + 1 == ST) ? 0 : (wr + 1);
    }
    cp_async_wait<0>(); __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          sts32(s0 + epi_off(wm * 32 + mt * 16 + hh * 8 + (lane >> 2), wn * 4 + nt) + 4u * (lane & 3u),
                pack_bf16(acc_m[mt][nt][2 * hh], acc_m[mt][nt][2 * hh + 1]));
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int rr = warp * 16 + hh * 8 + (lane >> 2), rb = 64 + hh * 8 + (lane >> 2);
        sts32(s0 + epi_off(rr, 8 + nt) + 4u * (lane & 3u), pack_bf16(acc_r[nt][2 * hh], acc_r[nt][2 * hh + 1]));
        sts32(s0 + epi_off(rb, warp * 2 + nt) + 4u * (lane & 3u), pack_bf16(acc_b[nt][2 * hh], acc_b[nt][2 * hh + 1]));
        if (warp == 0) sts32(s0 + epi_off(rb, 8 + nt) + 4u * (lane & 3u), pack_bf16(acc_c[nt][2 * hh], acc_c[nt][2 * hh + 1]));
      }
  } else {
    constexpr int WM = 2, WN = 2, MT = BM / 32, NT = BN / 16;
    const int wm = warp / WN, wn = warp - wm * WN;
    float acc[MT][NT][4] = {};
#pragma unroll 1
    for (int kt = 0; kt < steps; ++kt) {
      const uint32_t base = s0 + static_cast<uint32_t>(rd) * STAGE;
      const int ks_lim = (K_TAIL && kt == steps - 1 && rem_k <= 16) ? 1 : 2;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        if (ks >= ks_lim) break;
#pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
          uint32_t bf_[4]; load_b(bf_, base, wn * (NT / 2) + np, ks);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            uint32_t af[4]; load_a(af, base, wm * MT + mt, ks);
            mma16816(acc[mt][np * 2], af, bf_[0], bf_[1]);
            mma16816(acc[mt][np * 2 + 1], af, bf_[2], bf_[3]);
          }
        }
      }
      cp_async_wait<ST - 3>(); __syncthreads();
      if (kt + ST - 1 < steps) load_stage(kt + ST - 1, wr);
      cp_async_commit();
      rd = (rd + 1 == ST) ? 0 : (rd + 1); wr = (wr + 1 == ST) ? 0 : (wr + 1);
    }
    cp_async_wait<0>(); __syncthreads();
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          sts32(s0 + epi_off((wm * MT + mt) * 16 + hh * 8 + (lane >> 2), wn * NT + nt) + 4u * (lane & 3u),
                pack_bf16(acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]));
  }
  __syncthreads();
  constexpr int CO = BN / 8;
#pragma unroll 1
  for (int idx = tid; idx < BM * CO; idx += 128) {
    const int r = idx / CO, c = idx - r * CO;
    if (i0 + r < L && j0 + c * 8 < L) {
      uint4 v = lds128(s0 + epi_off(r, c));
      if (j0 + c * 8 + 8 > L) {
        const int vn = L - (j0 + c * 8);
        if (vn <= 0) v = make_uint4(0u, 0u, 0u, 0u);
        else {
          v.x &= ((vn > 0) ? 0x0000FFFFu : 0u) | ((vn > 1) ? 0xFFFF0000u : 0u);
          v.y &= ((vn > 2) ? 0x0000FFFFu : 0u) | ((vn > 3) ? 0xFFFF0000u : 0u);
          v.z &= ((vn > 4) ? 0x0000FFFFu : 0u) | ((vn > 5) ? 0xFFFF0000u : 0u);
          v.w &= ((vn > 6) ? 0x0000FFFFu : 0u) | ((vn > 7) ? 0xFFFF0000u : 0u);
        }
      }
      stg128(p.out + plane + static_cast<size_t>(i0 + r) * Ls + j0 + c * 8, v);
    }
  }
  __syncthreads();
}

template <int MODE>
__global__ void __launch_bounds__(128, 2)
tc2_kf_cfg16_rect_kernel(RectParams p) {
  constexpr bool AM = (MODE == 1 || MODE == 3);
  constexpr bool BMN = (MODE == 1 || MODE == 2);
  extern __shared__ __align__(128) uint8_t storage[];
  const int mt_full = p.L / 128, nt_side = mt_full + 1, tpc = nt_side * nt_side, total = tpc * p.ch;
  const bool type_first = (mt_full == 1);
  for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
    int c, ti, tj;
    if (type_first) { const int slot = idx / p.ch; c = idx - slot * p.ch; ti = slot >> 1; tj = slot & 1; }
    else { c = idx / tpc; const int rc = idx - c * tpc; ti = rc / nt_side; tj = rc - ti * nt_side; }
    const bool rf = (ti < mt_full), cf = (tj < mt_full);
    if (rf && cf) rect_tile_128x80<128, 128, AM, BMN, true>(p, c, ti * 128, tj * 128, storage);
    else if (rf)  rect_tile_128x80<128, 80,  AM, BMN, true>(p, c, ti * 128, tj * 128, storage);
    else if (cf)  rect_tile_128x80<80,  128, AM, BMN, true>(p, c, ti * 128, tj * 128, storage);
    else          rect_tile_128x80<80,  80,  AM, BMN, true>(p, c, ti * 128, tj * 128, storage);
  }
}

static inline cudaError_t launch_cfg16_rect(
    int mode, const bf* a, const bf* b, bf* out, int ch, int L, int Ls, size_t Ts, cudaStream_t stream) {
  if (mode < 0 || mode > 2) return cudaErrorInvalidValue;
  RectParams p{a, b, out, L, Ls, ch, Ts};
  const int nt_side = (L / 128) + 1;
  const int blocks = nt_side * nt_side * ch;
  constexpr int kSmem = 49152;
  auto go = [&](auto fn) -> cudaError_t {
    cudaError_t e = RuntimeCache::set_smem(fn, kSmem, stream);
    if (e != cudaSuccess) return e;
    fn<<<blocks, 128, kSmem, stream>>>(p);
    return cudaGetLastError();
  };
  if (mode == 0) return go(tc2_kf_cfg16_rect_kernel<0>);
  if (mode == 1) return go(tc2_kf_cfg16_rect_kernel<1>);
  return go(tc2_kf_cfg16_rect_kernel<2>);
}

// W11-7 Part B: Joint rectangular RowSpan64 dA+dB backward contraction (16-ch L2-grouped
// dT, LPT tile ordering, interleaved dA/dB) matching panres joint_bwd_fringe for L=195 (Ls=200)!
struct JointRectParams {
  RectParams pa;
  RectParams pb;
};

template <bool OUTGOING, bool K_TAIL>
__global__ void __launch_bounds__(128, 2)
tc2_kf_joint_fringe_rect_g16_lpt_kernel(JointRectParams jp) {
  constexpr int G = 16;
  constexpr int MA = OUTGOING ? 2 : 0;
  constexpr int MB = OUTGOING ? 1 : 2;
  constexpr bool AM_A = (MA == 1 || MA == 3), BM_A = (MA == 1 || MA == 2);
  constexpr bool AM_B = (MB == 1 || MB == 3), BM_B = (MB == 1 || MB == 2);
  extern __shared__ __align__(128) uint8_t storage[];
  const int L = jp.pa.L;
  const int ch = jp.pa.ch;
  const int mt_full = L / 128;
  const int nt_side = mt_full + 1;
  const int tpc = nt_side * nt_side;
  const int ng = (ch + G - 1) / G;
  const int total = ng * G * tpc * 2;
  const int g_one = G * tpc;
  for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
    const int base = idx >> 1;
    const int is_db = idx & 1;
    const int g = base / g_one;
    const int rem = base - g * g_one;
    const int slot = rem / G;
    const int cin = rem - slot * G;
    const int c = g * G + cin;
    if (c >= ch) continue;
    int ti = 0, tj = 0;
    tc2_tm_k1k3b_panres_priv::contract::lpt_slot_to_titj(slot, mt_full, ti, tj);
    const bool r_full = (ti < mt_full);
    const bool c_full = (tj < mt_full);
    const int i0 = ti * 128;
    const int j0 = tj * 128;
    if (!is_db) {
      if (r_full && c_full) rect_tile_128x80<128, 128, AM_A, BM_A, K_TAIL>(jp.pa, c, i0, j0, storage);
      else if (r_full)      rect_tile_128x80<128, 80,  AM_A, BM_A, K_TAIL>(jp.pa, c, i0, j0, storage);
      else if (c_full)      rect_tile_128x80<80,  128, AM_A, BM_A, K_TAIL>(jp.pa, c, i0, j0, storage);
      else                  rect_tile_128x80<80,  80,  AM_A, BM_A, K_TAIL>(jp.pa, c, i0, j0, storage);
    } else {
      if (r_full && c_full) rect_tile_128x80<128, 128, AM_B, BM_B, K_TAIL>(jp.pb, c, i0, j0, storage);
      else if (r_full)      rect_tile_128x80<128, 80,  AM_B, BM_B, K_TAIL>(jp.pb, c, i0, j0, storage);
      else if (c_full)      rect_tile_128x80<80,  128, AM_B, BM_B, K_TAIL>(jp.pb, c, i0, j0, storage);
      else                  rect_tile_128x80<80,  80,  AM_B, BM_B, K_TAIL>(jp.pb, c, i0, j0, storage);
    }
  }
}

static inline cudaError_t run_joint_bwd_fringe_rect(
    const bf* dt, const bf* a_pl, const bf* b_pl, bf* da_pl, bf* db_pl,
    int ch, int L, int Ls, size_t Ts, bool outgoing, cudaStream_t stream) {
  JointRectParams jp{};
  if (outgoing) {
    jp.pa = {dt, b_pl, da_pl, L, Ls, ch, Ts};
    jp.pb = {dt, a_pl, db_pl, L, Ls, ch, Ts};
  } else {
    jp.pa = {b_pl, dt, da_pl, L, Ls, ch, Ts};
    jp.pb = {a_pl, dt, db_pl, L, Ls, ch, Ts};
  }
  constexpr int G = 16;
  const int nt_side = (L / 128) + 1;
  const int ng = (ch + G - 1) / G;
  const int blocks = ng * G * nt_side * nt_side * 2;
  constexpr int kSmem = 49152;
  auto go = [&](auto fn) -> cudaError_t {
    cudaError_t e = RuntimeCache::set_smem(fn, kSmem, stream);
    if (e != cudaSuccess) return e;
    fn<<<blocks, 128, kSmem, stream>>>(jp);
    return cudaGetLastError();
  };
  return outgoing ? go(tc2_kf_joint_fringe_rect_g16_lpt_kernel<true, true>)
                  : go(tc2_kf_joint_fringe_rect_g16_lpt_kernel<false, true>);
}

static inline cudaError_t zero_plane_tail_launch(bf* planes, int num_ch, int L, int Ls, cudaStream_t stream) {
  if (L >= Ls) return cudaSuccess;
  const size_t col_g = static_cast<size_t>((Ls - L + 7) / 8);
  const size_t work = static_cast<size_t>(num_ch) * (static_cast<size_t>(L) * col_g + static_cast<size_t>(Ls - L) * (Ls / 8));
  const int grid = static_cast<int>(std::min<size_t>((work + 255) / 256, 512));
  tc2_tm_k1k3b::tc2_kf_zero_plane_tail_kernel<<<grid, 256, 0, stream>>>(planes, num_ch, L, Ls);
  return cudaGetLastError();
}

static cudaError_t launch_k1_fast(
    const tc2_tm_k1k3b::K1FastParams& kp, bool has_prev_st, bool pad_tail,
    bool orig_do_pad, bool orig_use_rs, int dev, cudaStream_t stream) {
  using namespace tc2_tm_k1k3b;
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  cudaError_t e = cudaSuccess;
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  if (env_tm_tma_enabled() && (env_tm_tma_stage_mask() & 1) &&
      kf_tma_ptr_ok(kp.z) && kf_tma_ptr_ok(kp.w1)) {
    const bool tma_exact = !pad_tail && kf_has_sm120_tma(dev) &&
                           kf_tma_shape_ok(kp.L, kp.Ls, kp.T, orig_do_pad, orig_use_rs);
    const bool tma_compact = !tma_exact && env_tm_tma_compact_enabled() && kf_has_sm120_tma_compact(dev) &&
                             kf_tma_compact_shape_ok(kp.L, kp.Ls, kp.T, orig_do_pad, orig_use_rs);
    if (tma_exact || tma_compact) {
      CUtensorMap mz{}, mw1{};
      if (kf_tma_get_2d(dev, &mz,  kp.z,  128ULL, static_cast<uint64_t>(kp.T), 64u, 64u,  CU_TENSOR_MAP_SWIZZLE_128B, stream) &&
          kf_tma_get_2d(dev, &mw1, kp.w1, 128ULL, 512ULL,                      32u, 128u, CU_TENSOR_MAP_SWIZZLE_64B,  stream)) {
        const int grid = kp.T / 64;
        if (tma_compact) {
          auto fn = has_prev_st ? tc2_kf_k1_tma_bm64_3cta_kernel<true, true> : tc2_kf_k1_tma_bm64_3cta_kernel<false, true>;
          if ((e = RuntimeCache::set_smem(fn, kK1TmaSmem, stream)) != cudaSuccess) return e;
          return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid), dim3(128), kK1TmaSmem, stream, pdl, fn, mz, mw1, kp);
        } else {
          auto fn = has_prev_st ? tc2_kf_k1_tma_bm64_3cta_kernel<true, false> : tc2_kf_k1_tma_bm64_3cta_kernel<false, false>;
          if ((e = RuntimeCache::set_smem(fn, kK1TmaSmem, stream)) != cudaSuccess) return e;
          return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid), dim3(128), kK1TmaSmem, stream, pdl, fn, mz, mw1, kp);
        }
      }
    }
  }
#else
  (void)dev;
#endif
  const int sm128 = has_prev_st ? kK1AllSmemPrev : kK1AllSmemNoPrev;
  // Empirically routed 2-CTA/SM winners on RTX PRO 6000 Blackwell (<=50,176 B SMEM):
  //   L <= 208: all512_bm128_256t (30.5-30.8 us vs 31.9-36.2 us panres!)
  //   L > 208:  all512_bm64_256t  (46.2/152.5/264.9 us vs 50.1/171.0/298.2 us panres!)
  if (kp.L <= 208) {
    const int grid = (kp.T + 127) / 128;
    if (has_prev_st) {
      if (pad_tail) {
        if ((e = RuntimeCache::set_smem(tc2_kf_k1_all512_bm128_kernel<true, true>, sm128, stream)) != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid), dim3(256), sm128, stream, pdl, tc2_kf_k1_all512_bm128_kernel<true, true>, kp);
      } else {
        if ((e = RuntimeCache::set_smem(tc2_kf_k1_all512_bm128_kernel<true, false>, sm128, stream)) != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid), dim3(256), sm128, stream, pdl, tc2_kf_k1_all512_bm128_kernel<true, false>, kp);
      }
    } else {
      if (pad_tail) {
        if ((e = RuntimeCache::set_smem(tc2_kf_k1_all512_bm128_kernel<false, true>, sm128, stream)) != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid), dim3(256), sm128, stream, pdl, tc2_kf_k1_all512_bm128_kernel<false, true>, kp);
      } else {
        if ((e = RuntimeCache::set_smem(tc2_kf_k1_all512_bm128_kernel<false, false>, sm128, stream)) != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid), dim3(256), sm128, stream, pdl, tc2_kf_k1_all512_bm128_kernel<false, false>, kp);
      }
    }
  } else {
    const int grid = (kp.T + 63) / 64;
    if (has_prev_st) {
      if (pad_tail) {
        if ((e = RuntimeCache::set_smem(tc2_kf_k1_all512_bm64_kernel<true, true>, kK1Bm64Smem, stream)) != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid), dim3(256), kK1Bm64Smem, stream, pdl, tc2_kf_k1_all512_bm64_kernel<true, true>, kp);
      } else {
        if ((e = RuntimeCache::set_smem(tc2_kf_k1_all512_bm64_kernel<true, false>, kK1Bm64Smem, stream)) != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid), dim3(256), kK1Bm64Smem, stream, pdl, tc2_kf_k1_all512_bm64_kernel<true, false>, kp);
      }
    } else {
      if (pad_tail) {
        if ((e = RuntimeCache::set_smem(tc2_kf_k1_all512_bm64_kernel<false, true>, kK1Bm64Smem, stream)) != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid), dim3(256), kK1Bm64Smem, stream, pdl, tc2_kf_k1_all512_bm64_kernel<false, true>, kp);
      } else {
        if ((e = RuntimeCache::set_smem(tc2_kf_k1_all512_bm64_kernel<false, false>, kK1Bm64Smem, stream)) != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid), dim3(256), kK1Bm64Smem, stream, pdl, tc2_kf_k1_all512_bm64_kernel<false, false>, kp);
      }
    }
  }
}

static cudaError_t launch_k3_fast(
    const tc2_tm_k1k3b::K3FastParams& k3p, bool emit_ln_stats, bool emit_bias, bool pad_tail,
    bool orig_do_pad, bool orig_use_rs, int dev, cudaStream_t stream) {
  using namespace tc2_tm_k1k3b;
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
  cudaError_t e = cudaSuccess;
  const int g128 = (k3p.T + 127) / 128;
  if (!emit_ln_stats && !emit_bias) {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
    if (k3p.L >= 320 && k3p.ps == nullptr &&
        env_tm_tma_enabled() && (env_tm_tma_stage_mask() & 2) &&
        kf_tma_ptr_ok(k3p.x) && kf_tma_ptr_ok(k3p.z) && kf_tma_ptr_ok(k3p.wo) && kf_tma_ptr_ok(k3p.wg)) {
      const bool tma_exact = !pad_tail && kf_has_sm120_tma(dev) &&
                             kf_tma_shape_ok(k3p.L, k3p.Ls, k3p.T, orig_do_pad, orig_use_rs);
      const bool tma_compact = !tma_exact && env_tm_tma_compact_enabled() && kf_has_sm120_tma_compact(dev) &&
                               kf_tma_compact_shape_ok(k3p.L, k3p.Ls, k3p.T, orig_do_pad, orig_use_rs);
      if (tma_exact || tma_compact) {
        CUtensorMap mx{}, mz{}, mwo{}, mwg{};
        const uint64_t Tu = static_cast<uint64_t>(k3p.T);
        const uint64_t Tsu = static_cast<uint64_t>(k3p.Ts);
        if (kf_tma_get_2d(dev, &mx,  k3p.x,  Tsu,    128ULL, 64u, 64u, CU_TENSOR_MAP_SWIZZLE_128B, stream) &&
            kf_tma_get_2d(dev, &mz,  k3p.z,  128ULL, Tu,     64u, 64u, CU_TENSOR_MAP_SWIZZLE_128B, stream) &&
            kf_tma_get_2d(dev, &mwo, k3p.wo, 128ULL, 128ULL, 32u, 64u, CU_TENSOR_MAP_SWIZZLE_64B,  stream) &&
            kf_tma_get_2d(dev, &mwg, k3p.wg, 128ULL, 128ULL, 32u, 64u, CU_TENSOR_MAP_SWIZZLE_64B,  stream)) {
          auto fn = tma_compact ? tc2_kf_k3w_tma_bm64_3cta_kernel<true> : tc2_kf_k3w_tma_bm64_3cta_kernel<false>;
          if ((e = RuntimeCache::set_smem(fn, kK3wTmaSmem, stream)) != cudaSuccess) return e;
          return tc2::trunk::l2_pdl::launch_kernel_pdl(
              dim3((k3p.T / 64) * 2), dim3(128), kK3wTmaSmem, stream, pdl,
              fn, mx, mz, mwo, mwg, k3p);
        }
      }
    }
#else
    (void)dev;
#endif
    if (!pad_tail && (k3p.T % 128) == 0 && k3p.L == k3p.Ls) {
      // Reuse panres 4-stage cp.async ring K3w<64,4,true> (50,176 B, EXACT 2 CTAs/SM!)
      // for BOTH rec0 AND rec1 (ps/gs) whenever L == Ls and T % 128 == 0!
      tc2_tm_k1k3b_panres_priv::K3wOptParams pk3{};
      pk3.mask = k3p.mask; pk3.x = k3p.x; pk3.z = k3p.z;
      pk3.wo = k3p.wo; pk3.wg = k3p.wg;
      pk3.so = k3p.so; pk3.eo = k3p.eo; pk3.sg = k3p.sg; pk3.eg = k3p.eg;
      pk3.stw = k3p.stw; pk3.eps_out = k3p.eps_out; pk3.eps_in_next = k3p.eps_in_next;
      pk3.no_res = k3p.no_res; pk3.sti = k3p.sti;
      pk3.keep_u8 = k3p.keep_u8; pk3.kr_ptr = k3p.kr_ptr;
      pk3.out = k3p.out; pk3.ps = k3p.ps; pk3.gs = k3p.gs;
      pk3.ln_stats_out = nullptr;
      pk3.T = k3p.T; pk3.L_orig = k3p.L; pk3.L = k3p.L; pk3.D = kD; pk3.Hc = kHs;
      pk3.ef_writes = k3p.ef_writes;
      constexpr int kP64Smem = tc2_tm_k1k3b_panres_priv::K3wCfg<64, 4, true>::SMEM_X;
      if ((e = RuntimeCache::set_smem(tc2_tm_k1k3b_panres_priv::tc2_tm_panres_k3w_kernel<64, true, false, false>, kP64Smem, stream)) != cudaSuccess) return e;
      return tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3((k3p.T / 128) * 2), dim3(256), kP64Smem, stream, pdl,
          tc2_tm_k1k3b_panres_priv::tc2_tm_panres_k3w_kernel<64, true, false, false>, pk3);
    }
    // BN=64 2 CTAs/SM compact tok_to_pad path (eliminates pad_pair/unpad_pair at L=200!)
    if (pad_tail) {
      if ((e = RuntimeCache::set_smem(tc2_kf_k3_bn64_256t_kernel<true>, kK3Bn64FastSmem, stream)) != cudaSuccess) return e;
      return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(g128 * 2), dim3(256), kK3Bn64FastSmem, stream, pdl, tc2_kf_k3_bn64_256t_kernel<true>, k3p);
    } else {
      if ((e = RuntimeCache::set_smem(tc2_kf_k3_bn64_256t_kernel<false>, kK3Bn64FastSmem, stream)) != cudaSuccess) return e;
      return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(g128 * 2), dim3(256), kK3Bn64FastSmem, stream, pdl, tc2_kf_k3_bn64_256t_kernel<false>, k3p);
    }
  }
  auto go128 = [&](auto fn) -> cudaError_t {
    cudaError_t er = RuntimeCache::set_smem(fn, kK3Bn128Smem, stream);
    if (er != cudaSuccess) return er;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(g128), dim3(256), kK3Bn128Smem, stream, pdl, fn, k3p);
  };
  if (emit_ln_stats && emit_bias) return pad_tail ? go128(tc2_kf_k3_bn128_256t_kernel<true, true, true>) : go128(tc2_kf_k3_bn128_256t_kernel<true, true, false>);
  if (emit_ln_stats)              return pad_tail ? go128(tc2_kf_k3_bn128_256t_kernel<true, false, true>) : go128(tc2_kf_k3_bn128_256t_kernel<true, false, false>);
  return pad_tail ? go128(tc2_kf_k3_bn128_256t_kernel<false, true, true>) : go128(tc2_kf_k3_bn128_256t_kernel<false, true, false>);
}

// Native optional 2D pair_mask_2d [L, L] U8 support (ZERO overhead when pair_mask_2d == nullptr).
// Overwrites masked entries of planes[2*kHs, Ts] with literal +0.0f so masked NaNs in z_in
// never poison contraction, supporting both contiguous Lp and RowSpan64 Ls_rs strides.
__global__ void __launch_bounds__(256) tc2_kf_apply_pair_mask_2d_planes_kernel(
    bf* __restrict__ planes,
    const uint8_t* __restrict__ pair_mask_2d,
    int num_planes, int L, int Ls, size_t Ts) {
  const uint64_t L2 = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t total = static_cast<uint64_t>(num_planes) * L2;
  const bf zero_bf = __float2bfloat16_rn(0.0f);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t ch = idx / L2;
    const uint64_t ij = idx - ch * L2;
    if (__ldg(pair_mask_2d + ij) == 0u) {
      const int i = static_cast<int>(ij / static_cast<uint64_t>(L));
      const int j = static_cast<int>(ij - static_cast<uint64_t>(i) * static_cast<uint64_t>(L));
      planes[ch * Ts + static_cast<size_t>(i) * Ls + j] = zero_bf;
    }
  }
}

// Restores z_in residual (when add_res != 0) or writes literal +0.0f on masked 2D pairs.
__global__ void __launch_bounds__(256) tc2_kf_apply_pair_mask_2d_out_kernel(
    const bf* __restrict__ z_in,
    bf* __restrict__ z_out,
    const uint8_t* __restrict__ pair_mask_2d,
    int L, int add_res) {
  const uint64_t L2 = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  constexpr uint32_t kVecs = kD / 8;
  const uint64_t total_vecs = L2 * kVecs;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total_vecs; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t ij = idx / kVecs;
    if (__ldg(pair_mask_2d + ij) == 0u) {
      reinterpret_cast<uint4*>(z_out)[idx] =
          add_res ? reinterpret_cast<const uint4*>(z_in)[idx] : zero4;
    }
  }
}

static cudaError_t launch_trimul_k1k3b_fwd_impl(
    const bf* z_in, bf* z_out, const uint8_t* seq_mask,
    const Sm120TriMulWeightPtrs& w,
    bf* planes, bf* x_tri, float* st_in, float* st_out, bf* ps, bf* gs,
    const float* prev_ln_stats, float* ln_stats_out,
    const tc2_tm_k1k3b::BiasOutOpt* bias_opt,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int Lp, bool outgoing, bool add_res, float eps_in, float eps_out,
    uint8_t* scratch_ptr, uint64_t scratch_bytes,
    int dev, void* cublas_ws, size_t cublas_ws_bytes,
    cudaStream_t stream, int contract_force_cfg = -1, int stage_mask = 7,
    bool use_rs = false, bf* dxg_override = nullptr,
    const uint8_t* pair_mask_2d = nullptr) {
  const int T_orig = L * L;
  const int Tp = Lp * Lp;
  const int rs_pm = use_rs ? rs_panres_mode_for(L) : 0;
  const int Ls_rs = use_rs ? ((rs_pm == 2) ? Lp : ((L + 7) & ~7)) : Lp;
  const size_t Ts_rs = use_rs
      ? ((rs_pm > 0) ? (static_cast<size_t>(Ls_rs) * static_cast<size_t>(Ls_rs))
                     : (static_cast<size_t>(L) * static_cast<size_t>(Ls_rs)))
      : static_cast<size_t>(Tp);
  const size_t Ts_rs_live = use_rs ? (static_cast<size_t>(L) * static_cast<size_t>(Ls_rs)) : static_cast<size_t>(Tp);
  const bool do_pad = !use_rs && need_pair_pad(L, Lp);
  ScratchBump sc{scratch_ptr, scratch_bytes, 0};
  bool ok = true;
  const bf* z_src = z_in; bf* z_dst = z_out;
  const uint8_t* mask_ptr = seq_mask; const uint8_t* keep_ptr = keep_u8;
  const float2* prev_st_ptr = reinterpret_cast<const float2*>(prev_ln_stats);
  int eff_L = L, eff_T = T_orig;
  if (do_pad) {
    bf* z_pad = sc.take<bf>(static_cast<uint64_t>(Tp) * kD, &ok);
    bf* out_pad = sc.take<bf>(static_cast<uint64_t>(Tp) * kD, &ok);
    uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp), &ok);
    uint8_t* k_pad = keep_ptr ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * kD, &ok) : nullptr;
    float2* ps_pad = prev_st_ptr ? sc.take<float2>(static_cast<uint64_t>(Tp), &ok) : nullptr;
    if (!ok) return cudaErrorMemoryAllocation;
    tc2_tm_k1k3b_panres_priv::tc2_tm_panres_pad_pair_kernel<<<(Tp + 255) / 256, 256, 0, stream>>>(z_src, z_pad, L, Lp);
    tc2_tm_k1k3b_panres_priv::tc2_tm_panres_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(mask_ptr, m_pad, keep_ptr, k_pad, L, Lp);
    if (prev_st_ptr) {
      tc2_tm_k1k3b_panres_priv::tc2_tm_panres_pad_stats_kernel<<<(Tp + 255) / 256, 256, 0, stream>>>(prev_st_ptr, ps_pad, L, Lp, 1.0f / std::sqrt(eps_in));
      prev_st_ptr = ps_pad;
    }
    cudaError_t pe = cudaGetLastError();
    if (pe != cudaSuccess) return pe;
    z_src = z_pad; z_dst = out_pad; mask_ptr = m_pad; keep_ptr = k_pad;
    eff_L = Lp; eff_T = Tp;
  }

  bf* bias_pad = nullptr;
  float2* ln_stats_pad = nullptr;
  const bool emit_ln_stats = (ln_stats_out != nullptr);
  const bool emit_bias = (bias_opt != nullptr && bias_opt->bias_out != nullptr);
  if (do_pad) {
    if (emit_bias) bias_pad = sc.take<bf>(4ULL * static_cast<uint64_t>(Tp), &ok);
    if (emit_ln_stats) ln_stats_pad = sc.take<float2>(static_cast<uint64_t>(Tp), &ok);
  }
  if (!planes) planes = sc.take<bf>(static_cast<uint64_t>(2 * kHs) * Tp, &ok);
  if (!x_tri) x_tri = sc.take<bf>(static_cast<uint64_t>(kHs) * Tp, &ok);
  if (!st_in && !prev_st_ptr) st_in = sc.take<float>(static_cast<uint64_t>(eff_T) * 2ULL, &ok);
  if (!ok) return cudaErrorMemoryAllocation;

  const bool has_prev_st = (prev_st_ptr != nullptr);
  const bool pad_tail = (eff_L != Lp) || ((eff_T % 128) != 0);
  const FastDiv fdL = FastDiv::make(eff_L);
  const FastDiv fdLs = FastDiv::make(Ls_rs);
  const int ef_writes = kf_use_ef_writes(eff_L, dev);
  cudaError_t e = cudaSuccess;

  // 1) K1
  if (stage_mask & 1) {
    if (use_rs) {
      tc2_tm_k1k3b::K1FastParams kp{};
      kp.z = z_src; kp.w1 = w.w1; kp.vs = w.vs; kp.vb = w.vb;
      kp.prev_st = prev_st_ptr; kp.stw = reinterpret_cast<float2*>(st_in);
      kp.eps = eps_in; kp.mask = mask_ptr; kp.planes = planes;
      kp.T = T_orig; kp.L = L; kp.Ls = Ls_rs; kp.Ts = Ts_rs; kp.fdL = fdLs;
      kp.ef_writes = ef_writes;
      const int grid = static_cast<int>((Ts_rs + 127) / 128);
      const int sm128 = has_prev_st ? tc2_tm_k1k3b::kK1AllSmemPrev : tc2_tm_k1k3b::kK1AllSmemNoPrev;
      auto fn = has_prev_st ? tc2_tm_k1k3b::tc2_kf_k1_rs_bm128_kernel<true>
                            : tc2_tm_k1k3b::tc2_kf_k1_rs_bm128_kernel<false>;
      if ((e = RuntimeCache::set_smem(fn, sm128, stream)) != cudaSuccess) return e;
      e = tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(grid), dim3(256), sm128, stream, tc2::trunk::l2_pdl::pdl_enabled_cached(), fn, kp);
      if (e != cudaSuccess) return e;
    } else {
      if (eff_L < Lp) {
        if ((e = zero_plane_tail_launch(planes, 2 * kHs, eff_L, Lp, stream)) != cudaSuccess) return e;
      }
      tc2_tm_k1k3b::K1FastParams kp{};
      kp.z = z_src; kp.w1 = w.w1; kp.vs = w.vs; kp.vb = w.vb;
      kp.prev_st = prev_st_ptr; kp.stw = reinterpret_cast<float2*>(st_in);
      kp.eps = eps_in; kp.mask = mask_ptr; kp.planes = planes;
      kp.T = eff_T; kp.L = eff_L; kp.Ls = Lp; kp.Ts = static_cast<size_t>(Tp); kp.fdL = fdL;
      kp.ef_writes = ef_writes;
      if ((e = launch_k1_fast(kp, has_prev_st, pad_tail, do_pad, use_rs, dev, stream)) != cudaSuccess) return e;
    }
    if (pair_mask_2d != nullptr) {
      const int eff_ls_pm = use_rs ? Ls_rs : Lp;
      const size_t eff_ts_pm = use_rs ? Ts_rs : static_cast<size_t>(Tp);
      const uint64_t work = static_cast<uint64_t>(2 * kHs) * static_cast<uint64_t>(T_orig);
      const unsigned grid_pm = static_cast<unsigned>(std::min<uint64_t>((work + 255ULL) / 256ULL, 65535ULL));
      tc2_kf_apply_pair_mask_2d_planes_kernel<<<grid_pm, 256, 0, stream>>>(
          planes, pair_mask_2d, 2 * kHs, L, eff_ls_pm, eff_ts_pm);
      if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }
  }

  // 2) Contraction (cfg16_rect for RowSpan64; W4-2 panres otherwise)
  if (stage_mask & 2) {
    const int mode = outgoing ? 0 : 1;
    if (use_rs && rs_pm == 0) {
      if (contract_force_cfg >= 0) return cudaErrorInvalidValue;
      e = launch_cfg16_rect(mode, planes, planes + static_cast<size_t>(kHs) * Ts_rs, x_tri,
                            kHs, L, Ls_rs, Ts_rs, stream);
    } else if (use_rs) {
      e = contract_planes(mode, planes, planes + static_cast<size_t>(kHs) * Ts_rs, x_tri,
                          kHs, Ls_rs, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
    } else {
      e = contract_planes(mode, planes, planes + static_cast<size_t>(kHs) * Tp, x_tri,
                          kHs, Lp, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
    }
    if (e != cudaSuccess) return e;
  }

  // 3) K3
  if (stage_mask & 4) {
    if (use_rs) {
      tc2_tm_k1k3b::K3FastParams k3p{};
      k3p.mask = mask_ptr; k3p.x = x_tri; k3p.z = z_src;
      k3p.wo = w.wo3; k3p.wg = w.wg3;
      k3p.so = w.so; k3p.eo = w.eo; k3p.sg = w.sg; k3p.eg = w.eg;
      k3p.stw = reinterpret_cast<float2*>(st_out);
      k3p.eps_out = eps_out; k3p.eps_in_next = eps_in; k3p.no_res = add_res ? 0 : 1;
      k3p.sti = has_prev_st ? prev_st_ptr : reinterpret_cast<const float2*>(st_in);
      k3p.keep_u8 = keep_ptr; k3p.kr_ptr = kr_ptr;
      k3p.out = z_dst; k3p.ps = ps; k3p.gs = (ps != nullptr) ? gs : nullptr;
      k3p.ln_stats_out = nullptr;
      k3p.T = T_orig; k3p.L = L; k3p.Ls = Ls_rs; k3p.Ts = Ts_rs; k3p.fdL = fdLs;
      k3p.ef_writes = ef_writes;
      auto k3_rs_fn = env_tm_k3_rs_r4_enabled() ? tc2_tm_k1k3b::tc2_kf_k3_rs_bn64_r4_kernel
                                                : tc2_tm_k1k3b::tc2_kf_k3_rs_bn64_kernel;
      if ((e = RuntimeCache::set_smem(k3_rs_fn, tc2_tm_k1k3b::kK3Bn64FastSmem, stream)) != cudaSuccess) return e;
      const int grid_k3 = static_cast<int>(((Ts_rs_live + 127) / 128) * 2);
      e = tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(grid_k3), dim3(256), tc2_tm_k1k3b::kK3Bn64FastSmem, stream,
          tc2::trunk::l2_pdl::pdl_enabled_cached(), k3_rs_fn, k3p);
      if (e != cudaSuccess) return e;
      if (emit_ln_stats || emit_bias) {
        tc2_tm_k1k3b::BiasOutOpt bo{};
        if (emit_bias) bo = *bias_opt;
        if (emit_bias) {
          tc2_kf_compute_ln_stats_and_bias_kernel<true><<<(T_orig + 15) / 16, 256, 0, stream>>>(
              z_dst, mask_ptr, reinterpret_cast<float2*>(ln_stats_out), T_orig, L, eps_in, fdL, bo);
        } else {
          tc2_kf_compute_ln_stats_and_bias_kernel<false><<<(T_orig + 15) / 16, 256, 0, stream>>>(
              z_dst, mask_ptr, reinterpret_cast<float2*>(ln_stats_out), T_orig, L, eps_in, fdL, bo);
        }
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
      }
    } else {
      tc2_tm_k1k3b::K3FastParams k3p{};
      k3p.mask = mask_ptr; k3p.x = x_tri; k3p.z = z_src;
      k3p.wo = w.wo3; k3p.wg = w.wg3;
      k3p.so = w.so; k3p.eo = w.eo; k3p.sg = w.sg; k3p.eg = w.eg;
      k3p.stw = reinterpret_cast<float2*>(st_out);
      k3p.eps_out = eps_out; k3p.eps_in_next = eps_in; k3p.no_res = add_res ? 0 : 1;
      k3p.sti = has_prev_st ? prev_st_ptr : reinterpret_cast<const float2*>(st_in);
      k3p.keep_u8 = keep_ptr; k3p.kr_ptr = kr_ptr;
      k3p.out = z_dst; k3p.ps = ps; k3p.gs = (ps != nullptr) ? gs : nullptr;
      k3p.ln_stats_out = do_pad ? ln_stats_pad : reinterpret_cast<float2*>(ln_stats_out);
      if (emit_bias) {
        k3p.bopt = *bias_opt;
        if (do_pad) k3p.bopt.bias_out = bias_pad;
      }
      k3p.T = eff_T; k3p.L = eff_L; k3p.Ls = Lp; k3p.Ts = static_cast<size_t>(Tp); k3p.fdL = fdL;
      k3p.ef_writes = ef_writes;
      if ((e = launch_k3_fast(k3p, emit_ln_stats, emit_bias, pad_tail, do_pad, use_rs, dev, stream)) != cudaSuccess) return e;
    }
  }

  if (do_pad && (stage_mask & 4)) {
    tc2_tm_k1k3b_panres_priv::tc2_tm_panres_unpad_pair_kernel<false><<<(T_orig + 255) / 256, 256, 0, stream>>>(z_dst, z_out, seq_mask, L, Lp);
    if (emit_bias) {
      tc2_kf_unpad_bias_4x_kernel<<<(4 * T_orig + 255) / 256, 256, 0, stream>>>(bias_pad, bias_opt->bias_out, L, Lp);
    }
    if (emit_ln_stats) {
      tc2_kf_unpad_ln_stats_kernel<<<(T_orig + 255) / 256, 256, 0, stream>>>(ln_stats_pad, reinterpret_cast<float2*>(ln_stats_out), L, Lp);
    }
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
  }
  if (pair_mask_2d != nullptr && (stage_mask & 4)) {
    const uint64_t work = static_cast<uint64_t>(T_orig) * static_cast<uint64_t>(kD / 8);
    const unsigned grid_pm = static_cast<unsigned>(std::min<uint64_t>((work + 255ULL) / 256ULL, 65535ULL));
    tc2_kf_apply_pair_mask_2d_out_kernel<<<grid_pm, 256, 0, stream>>>(
        z_in, z_out, pair_mask_2d, L, add_res ? 1 : 0);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
  }
  return cudaSuccess;
}

static cudaError_t launch_trimul_k1k3b_bwd_impl(
    const bf* z_in, const bf* dy_in, bf* dz_in, const uint8_t* seq_mask,
    const Sm120TriMulWeightPtrs& w,
    const bf* planes, const bf* x_tri, const float* st_in, const float* st_out,
    const bf* ps, const bf* gs_in,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int Lp, bool outgoing, bool add_res, bool add_dz, bool preserve_fp32_res,
    uint8_t* scratch_ptr, uint64_t scratch_bytes,
    int dev, void* cublas_ws, size_t cublas_ws_bytes,
    cudaStream_t stream, int contract_force_cfg = -1, int stage_mask = 7,
    bool use_rs = false, bf* dxg_override = nullptr) {
  const int T_orig = L * L;
  const int Tp = Lp * Lp;
  const int rs_pm = use_rs ? rs_panres_mode_for(L) : 0;
  const int Ls_rs = use_rs ? ((rs_pm == 2) ? Lp : ((L + 7) & ~7)) : Lp;
  const size_t Ts_rs = use_rs
      ? ((rs_pm > 0) ? (static_cast<size_t>(Ls_rs) * static_cast<size_t>(Ls_rs))
                     : (static_cast<size_t>(L) * static_cast<size_t>(Ls_rs)))
      : static_cast<size_t>(Tp);
  const size_t Ts_rs_live = use_rs ? (static_cast<size_t>(L) * static_cast<size_t>(Ls_rs)) : static_cast<size_t>(Tp);
  const bool do_pad = !use_rs && need_pair_pad(L, Lp);
  const bool use_b7_alg = env_tm_b7_alg_enabled();
  ScratchBump sc{scratch_ptr, scratch_bytes, 0};
  bool ok = true;
  const bf* z_src = z_in; const bf* dy_src = dy_in; bf* dx_dst = dz_in;
  const uint8_t* mask_ptr = seq_mask; const uint8_t* keep_ptr = keep_u8;
  int eff_L = L, eff_T = T_orig;

  if (do_pad) {
    bf* z_pad = sc.take<bf>(static_cast<uint64_t>(Tp) * kD, &ok);
    bf* dy_pad = sc.take<bf>(static_cast<uint64_t>(Tp) * kD, &ok);
    bf* dx_pad = sc.take<bf>(static_cast<uint64_t>(Tp) * kD, &ok);
    uint8_t* m_pad = sc.take<uint8_t>(static_cast<uint64_t>(Lp), &ok);
    uint8_t* k_pad = keep_ptr ? sc.take<uint8_t>(static_cast<uint64_t>(Lp) * kD, &ok) : nullptr;
    if (!ok) return cudaErrorMemoryAllocation;
    tc2_tm_k1k3b_panres_priv::tc2_tm_panres_pad_pair_kernel<<<(Tp + 255) / 256, 256, 0, stream>>>(z_src, z_pad, L, Lp);
    tc2_tm_k1k3b_panres_priv::tc2_tm_panres_pad_pair_kernel<<<(Tp + 255) / 256, 256, 0, stream>>>(dy_src, dy_pad, L, Lp);
    tc2_tm_k1k3b_panres_priv::tc2_tm_panres_pad_mask_keep_kernel<<<(Lp + 255) / 256, 256, 0, stream>>>(mask_ptr, m_pad, keep_ptr, k_pad, L, Lp);
    cudaError_t pe = cudaGetLastError();
    if (pe != cudaSuccess) return pe;
    z_src = z_pad; dy_src = dy_pad; dx_dst = dx_pad; mask_ptr = m_pad; keep_ptr = k_pad;
    eff_L = Lp; eff_T = Tp;
  }

  bf* dt = sc.take<bf>(static_cast<uint64_t>(kHs) * Tp, &ok);
  bf* dxn_g = sc.take<bf>(static_cast<uint64_t>(eff_T) * kD, &ok);
  bf* dplanes = sc.take<bf>(static_cast<uint64_t>(2 * kHs) * Tp, &ok);
  if (!ok) return cudaErrorMemoryAllocation;
  if (dxg_override != nullptr) dxn_g = dxg_override;

  const bool has_gs = (gs_in != nullptr);
  const bool pad_tail = (eff_L != Lp) || ((eff_T % 64) != 0);
  const FastDiv fdL = FastDiv::make(eff_L);
  const FastDiv fdLs = FastDiv::make(Ls_rs);
  const int grid_ab = use_rs ? static_cast<int>((Ts_rs + 63) / 64) : ((eff_T + 63) / 64);
  const int grid_b7 = use_rs ? static_cast<int>((Ts_rs_live + 63) / 64) : grid_ab;
  const int ef_writes = kf_use_ef_writes(eff_L, dev);
  cudaError_t e = cudaSuccess;

  // 1) B1
  if (stage_mask & 1) {
    if (!use_rs && eff_L < Lp) {
      if ((e = zero_plane_tail_launch(dt, kHs, eff_L, Lp, stream)) != cudaSuccess) return e;
    }
    tc2_tm_k1k3b::B1FastParams ap{};
    ap.dy = dy_src; ap.ps = ps; ap.gs = gs_in;
    ap.z = z_src; ap.wg3 = w.wg3; ap.sg = w.sg; ap.eg = w.eg;
    ap.st_in = reinterpret_cast<const float2*>(st_in);
    ap.spx = w.spx; ap.eo2 = w.eo2; ap.st_out = reinterpret_cast<const float2*>(st_out);
    ap.wo_t = w.wo_t; ap.wgo_raw = w.wgo_raw; ap.go = w.go; ap.x = x_tri;
    ap.mask = mask_ptr; ap.keep_u8 = keep_ptr; ap.kr_ptr = kr_ptr;
    ap.dt = dt; ap.dxn_g = dxn_g;
    ap.T = use_rs ? T_orig : eff_T;
    ap.L = use_rs ? L : eff_L;
    ap.Ls = use_rs ? Ls_rs : Lp;
    ap.Ts = Ts_rs;
    ap.fdL = use_rs ? fdLs : fdL;
    ap.ef_writes = ef_writes;
    const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
    auto go_b1 = [&](auto fn) -> cudaError_t {
      cudaError_t er = RuntimeCache::set_smem(fn, tc2_tm_k1k3b::kB1FastSmem, stream);
      if (er != cudaSuccess) return er;
      return tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(grid_ab), dim3(256), tc2_tm_k1k3b::kB1FastSmem, stream, pdl, fn, ap);
    };
    if (use_rs) {
      if (!ps) return cudaErrorInvalidValue;
      e = has_gs ? go_b1(tc2_tm_k1k3b::tc2_kf_b1_rs_bm64_kernel<true>)
                 : go_b1(tc2_tm_k1k3b::tc2_kf_b1_rs_bm64_kernel<false>);
    } else if (ps == nullptr && gs_in == nullptr) {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
      if (!do_pad && !pad_tail && L >= 320 && (L % 16) == 0 && kf_has_sm120_tma(dev)) {
        auto fn_nops = (L >= 512 && env_tm_b1_opt_enabled())
                           ? tc2_kf_b1_nops_opt_bm64_256t_kernel
                           : tc2_kf_b1_nops_bm64_256t_kernel;
        cudaError_t er = RuntimeCache::set_smem(fn_nops, tc2_tm_k1k3b::kB1FastSmem, stream);
        if (er != cudaSuccess) return er;
        e = tc2::trunk::l2_pdl::launch_kernel_pdl(
            dim3(grid_ab), dim3(256), tc2_tm_k1k3b::kB1FastSmem, stream, pdl,
            fn_nops, ap, w.wo3, w.so, w.eo);
      } else {
        return cudaErrorInvalidValue;
      }
#else
      return cudaErrorInvalidValue;
#endif
    } else {
      if (has_gs) e = pad_tail ? go_b1(tc2_tm_k1k3b::tc2_kf_b1_bm64_256t_kernel<true, true>) : go_b1(tc2_tm_k1k3b::tc2_kf_b1_bm64_256t_kernel<true, false>);
      else        e = pad_tail ? go_b1(tc2_tm_k1k3b::tc2_kf_b1_bm64_256t_kernel<false, true>) : go_b1(tc2_tm_k1k3b::tc2_kf_b1_bm64_256t_kernel<false, false>);
    }
    if (e != cudaSuccess) return e;
  }

  // 2) Contraction bwd (rectangular RowSpan64, then joint fringe or separate square contractions)
  if (stage_mask & 2) {
    const bf* a_pl = planes; const bf* b_pl = planes + static_cast<size_t>(kHs) * Ts_rs;
    bf* da_pl = dplanes; bf* db_pl = dplanes + static_cast<size_t>(kHs) * Ts_rs;
    const int ma = outgoing ? 2 : 0;
    const int mb = outgoing ? 1 : 2;
    if (use_rs && rs_pm == 0) {
      if (contract_force_cfg >= 0) return cudaErrorInvalidValue;
      if (env_tm_rs_joint_b2_enabled()) {
        e = run_joint_bwd_fringe_rect(dt, a_pl, b_pl, da_pl, db_pl, kHs, L, Ls_rs, Ts_rs, outgoing, stream);
      } else if (outgoing) {
        e = launch_cfg16_rect(2, dt, b_pl, da_pl, kHs, L, Ls_rs, Ts_rs, stream);
        if (e == cudaSuccess) e = launch_cfg16_rect(1, dt, a_pl, db_pl, kHs, L, Ls_rs, Ts_rs, stream);
      } else {
        e = launch_cfg16_rect(0, b_pl, dt, da_pl, kHs, L, Ls_rs, Ts_rs, stream);
        if (e == cudaSuccess) e = launch_cfg16_rect(2, a_pl, dt, db_pl, kHs, L, Ls_rs, Ts_rs, stream);
      }
    } else if (use_rs) {
      bool b2_done = false;
      if (contract_force_cfg == -1) {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
        if (tc2_tm_k1k3b_panres_priv::contract::joint_b2_tma_supported(Ls_rs, kHs, dev)) {
          e = tc2_tm_k1k3b_panres_priv::contract::run_joint_b2_tma(
              dt, a_pl, b_pl, da_pl, db_pl, Ls_rs, kHs, outgoing, stream, dev);
          b2_done = true;
        }
#elif defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 120)
        if (tc2_tm_k1k3b_panres_priv::contract::joint_b2_st4_supported(Ls_rs, kHs)) {
          e = tc2_tm_k1k3b_panres_priv::contract::run_joint_b2_st4(
              dt, a_pl, b_pl, da_pl, db_pl, Ls_rs, kHs, outgoing, stream);
          b2_done = true;
        }
#endif
      }
      if (!b2_done && contract_force_cfg == -1 &&
          tc2_tm_k1k3b_panres_priv::contract::joint_bwd_fringe_supported(Ls_rs, kHs) &&
          tc2_tm_k1k3b_panres_priv::contract::sm120_tile_for(ma, kHs, Ls_rs) == 16 &&
          tc2_tm_k1k3b_panres_priv::contract::sm120_tile_for(mb, kHs, Ls_rs) == 16) {
        e = tc2_tm_k1k3b_panres_priv::contract::run_joint_bwd_fringe(
            dt, a_pl, b_pl, da_pl, db_pl, Ls_rs, kHs, outgoing, stream);
      } else if (!b2_done && outgoing) {
        e = contract_planes(2, dt, b_pl, da_pl, kHs, Ls_rs, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
        if (e == cudaSuccess) e = contract_planes(1, dt, a_pl, db_pl, kHs, Ls_rs, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
      } else if (!b2_done) {
        e = contract_planes(0, b_pl, dt, da_pl, kHs, Ls_rs, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
        if (e == cudaSuccess) e = contract_planes(2, a_pl, dt, db_pl, kHs, Ls_rs, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
      }
    } else if (contract_force_cfg == -1 &&
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
        tc2_tm_k1k3b_panres_priv::contract::joint_b2_tma_supported(Lp, kHs, dev)) {
      e = tc2_tm_k1k3b_panres_priv::contract::run_joint_b2_tma(
          dt, a_pl, b_pl, da_pl, db_pl, Lp, kHs, outgoing, stream, dev);
    } else if (contract_force_cfg == -1 &&
#elif defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 120)
        tc2_tm_k1k3b_panres_priv::contract::joint_b2_st4_supported(Lp, kHs)) {
      e = tc2_tm_k1k3b_panres_priv::contract::run_joint_b2_st4(
          dt, a_pl, b_pl, da_pl, db_pl, Lp, kHs, outgoing, stream);
    } else if (contract_force_cfg == -1 &&
#endif
        tc2_tm_k1k3b_panres_priv::contract::joint_bwd_fringe_supported(Lp, kHs) &&
        tc2_tm_k1k3b_panres_priv::contract::sm120_tile_for(ma, kHs, Lp) == 16 &&
        tc2_tm_k1k3b_panres_priv::contract::sm120_tile_for(mb, kHs, Lp) == 16) {
      e = tc2_tm_k1k3b_panres_priv::contract::run_joint_bwd_fringe(
          dt, a_pl, b_pl, da_pl, db_pl, Lp, kHs, outgoing, stream);
    } else if (outgoing) {
      e = contract_planes(2, dt, b_pl, da_pl, kHs, Lp, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
      if (e == cudaSuccess) e = contract_planes(1, dt, a_pl, db_pl, kHs, Lp, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
    } else {
      e = contract_planes(0, b_pl, dt, da_pl, kHs, Lp, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
      if (e == cudaSuccess) e = contract_planes(2, a_pl, dt, db_pl, kHs, Lp, stream, dev, cublas_ws, cublas_ws_bytes, contract_force_cfg);
    }
    if (e != cudaSuccess) return e;
  }

  // 3) B7 (algebraic B7_alg default ON, clean BC2_CUDA_TM_B7_ALG=0 fallback)
  if (stage_mask & 4) {
    const bool kb_add_dz = (!do_pad && add_dz);
    const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_cached();
    if (use_rs || use_b7_alg) {
      tc2_tm_k1k3b::B7AlgParams bp{};
      bp.z = z_src; bp.planes = planes; bp.dplanes = dplanes; bp.dxn_g = dxn_g; bp.w1 = w.w1;
      bp.vs = w.vs; bp.vb = w.vb; bp.wdx = w.wdx;
      bp.st_in = reinterpret_cast<const float2*>(st_in); bp.gi = w.gi; bp.dy = dy_src;
      bp.mask = mask_ptr; bp.dz_in = dx_dst;
      bp.T = use_rs ? T_orig : eff_T;
      bp.L = use_rs ? L : eff_L;
      bp.Ls = use_rs ? Ls_rs : Lp;
      bp.add_res = add_res ? 1 : 0;
      bp.Ts = Ts_rs;
      bp.fdL = use_rs ? fdLs : fdL;
      bp.ef_writes = ef_writes;
      auto go_b7a = [&](auto fn) -> cudaError_t {
        cudaError_t er = RuntimeCache::set_smem(fn, tc2_tm_k1k3b::kB7FastSmem, stream);
        if (er != cudaSuccess) return er;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(
            dim3(grid_b7), dim3(256), tc2_tm_k1k3b::kB7FastSmem, stream, pdl, fn, bp);
      };
      if (use_rs) {
        if (kb_add_dz && preserve_fp32_res)       e = go_b7a(tc2_tm_k1k3b::tc2_kf_b7alg_rs_bm64_kernel<true, true>);
        else if (kb_add_dz && !preserve_fp32_res) e = go_b7a(tc2_tm_k1k3b::tc2_kf_b7alg_rs_bm64_kernel<true, false>);
        else if (!kb_add_dz && preserve_fp32_res) e = go_b7a(tc2_tm_k1k3b::tc2_kf_b7alg_rs_bm64_kernel<false, true>);
        else                                      e = go_b7a(tc2_tm_k1k3b::tc2_kf_b7alg_rs_bm64_kernel<false, false>);
      } else if (pad_tail) {
        if (kb_add_dz && preserve_fp32_res)       e = go_b7a(tc2_tm_k1k3b::tc2_kf_b7alg_bm64_256t_kernel<true, true, true>);
        else if (kb_add_dz && !preserve_fp32_res) e = go_b7a(tc2_tm_k1k3b::tc2_kf_b7alg_bm64_256t_kernel<true, true, false>);
        else if (!kb_add_dz && preserve_fp32_res) e = go_b7a(tc2_tm_k1k3b::tc2_kf_b7alg_bm64_256t_kernel<true, false, true>);
        else                                      e = go_b7a(tc2_tm_k1k3b::tc2_kf_b7alg_bm64_256t_kernel<true, false, false>);
      } else {
        if (kb_add_dz && preserve_fp32_res)       e = go_b7a(tc2_tm_k1k3b::tc2_kf_b7alg_bm64_256t_kernel<false, true, true>);
        else if (kb_add_dz && !preserve_fp32_res) e = go_b7a(tc2_tm_k1k3b::tc2_kf_b7alg_bm64_256t_kernel<false, true, false>);
        else if (!kb_add_dz && preserve_fp32_res) e = go_b7a(tc2_tm_k1k3b::tc2_kf_b7alg_bm64_256t_kernel<false, false, true>);
        else                                      e = go_b7a(tc2_tm_k1k3b::tc2_kf_b7alg_bm64_256t_kernel<false, false, false>);
      }
    } else {
      tc2_tm_k1k3b::B7FastParams bp{};
      bp.z = z_src; bp.dplanes = dplanes; bp.dxn_g = dxn_g; bp.w1 = w.w1;
      bp.vs = w.vs; bp.vb = w.vb; bp.wdx = w.wdx;
      bp.st_in = reinterpret_cast<const float2*>(st_in); bp.gi = w.gi; bp.dy = dy_src;
      bp.mask = mask_ptr; bp.dz_in = dx_dst;
      bp.T = eff_T; bp.L = eff_L; bp.Ls = Lp; bp.add_res = add_res ? 1 : 0;
      bp.Ts = static_cast<size_t>(Tp); bp.fdL = fdL;
      bp.ef_writes = ef_writes;
      auto go_b7 = [&](auto fn) -> cudaError_t {
        cudaError_t er = RuntimeCache::set_smem(fn, tc2_tm_k1k3b::kB7FastSmem, stream);
        if (er != cudaSuccess) return er;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(
            dim3(grid_b7), dim3(256), tc2_tm_k1k3b::kB7FastSmem, stream, pdl, fn, bp);
      };
      if (pad_tail) {
        if (kb_add_dz && preserve_fp32_res)       e = go_b7(tc2_tm_k1k3b::tc2_kf_b7_bm64_256t_kernel<true, true, true>);
        else if (kb_add_dz && !preserve_fp32_res) e = go_b7(tc2_tm_k1k3b::tc2_kf_b7_bm64_256t_kernel<true, true, false>);
        else if (!kb_add_dz && preserve_fp32_res) e = go_b7(tc2_tm_k1k3b::tc2_kf_b7_bm64_256t_kernel<true, false, true>);
        else                                      e = go_b7(tc2_tm_k1k3b::tc2_kf_b7_bm64_256t_kernel<true, false, false>);
      } else {
        if (kb_add_dz && preserve_fp32_res)       e = go_b7(tc2_tm_k1k3b::tc2_kf_b7_bm64_256t_kernel<false, true, true>);
        else if (kb_add_dz && !preserve_fp32_res) e = go_b7(tc2_tm_k1k3b::tc2_kf_b7_bm64_256t_kernel<false, true, false>);
        else if (!kb_add_dz && preserve_fp32_res) e = go_b7(tc2_tm_k1k3b::tc2_kf_b7_bm64_256t_kernel<false, false, true>);
        else                                      e = go_b7(tc2_tm_k1k3b::tc2_kf_b7_bm64_256t_kernel<false, false, false>);
      }
    }
    if (e != cudaSuccess) return e;
  }

  if (do_pad && (stage_mask & 4)) {
    if (add_dz) tc2_tm_k1k3b_panres_priv::tc2_tm_panres_unpad_pair_kernel<true><<<(T_orig + 255) / 256, 256, 0, stream>>>(dx_dst, dz_in, seq_mask, L, Lp);
    else        tc2_tm_k1k3b_panres_priv::tc2_tm_panres_unpad_pair_kernel<false><<<(T_orig + 255) / 256, 256, 0, stream>>>(dx_dst, dz_in, seq_mask, L, Lp);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
  }
  return cudaSuccess;
}

}  // namespace

extern "C" {

extern "C" int tc2_sm120a_tm_b7_alg_enabled(void) {
  return env_tm_b7_alg_enabled() ? 1 : 0;
}
extern "C" int tc2_sm120a_tm_rowspan64_enabled(void) {
  return env_tm_rowspan64_enabled() ? 1 : 0;
}
TC2_EXPORT int tc2_sm120a_tm_tma_enabled(void) {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  return env_tm_tma_enabled() ? 1 : 0;
#else
  return 0;
#endif
}
TC2_EXPORT void tc2_sm120a_tm_tma_stats(uint64_t* cold, uint64_t* capture, uint64_t* hits) {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  if (cold)    *cold    = g_kf_tma_cold_encodes.load(std::memory_order_acquire);
  if (capture) *capture = g_kf_tma_cap_encodes.load(std::memory_order_acquire);
  if (hits)    *hits    = g_kf_tma_hits.load(std::memory_order_acquire);
#else
  if (cold)    *cold    = 0;
  if (capture) *capture = 0;
  if (hits)    *hits    = 0;
#endif
}
TC2_EXPORT void tc2_sm120a_tm_tma_reset_stats(void) {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  g_kf_tma_cold_encodes.store(0, std::memory_order_release);
  g_kf_tma_cap_encodes.store(0, std::memory_order_release);
  g_kf_tma_hits.store(0, std::memory_order_release);
#endif
}

TC2_EXPORT int tc2_sm120a_trimul_k1k3b_warmup(void* stream_v) {
  using namespace tc2_tm_k1k3b;
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  cudaError_t e = RuntimeCache::load_kernels(
      tc2_kf_zero_plane_tail_kernel,
      tc2_kf_compute_ln_stats_and_bias_kernel<false>,
      tc2_kf_compute_ln_stats_and_bias_kernel<true>,
      tc2_kf_cfg16_rect_kernel<0>,
      tc2_kf_cfg16_rect_kernel<1>,
      tc2_kf_cfg16_rect_kernel<2>,
      tc2_tm_k1k3b_panres_priv::tc2_tm_panres_pad_pair_kernel,
      tc2_tm_k1k3b_panres_priv::tc2_tm_panres_unpad_pair_kernel<false>,
      tc2_tm_k1k3b_panres_priv::tc2_tm_panres_unpad_pair_kernel<true>,
      tc2_tm_k1k3b_panres_priv::tc2_tm_panres_pad_mask_keep_kernel,
      tc2_tm_k1k3b_panres_priv::tc2_tm_panres_pad_stats_kernel);
  if (e != cudaSuccess) return static_cast<int>(e);
  auto ss = [&](auto fn, int bytes) -> cudaError_t { return RuntimeCache::set_smem(fn, bytes, s); };
  if ((e = ss(tc2_kf_k1_all512_bm128_kernel<false, false>, kK1AllSmemNoPrev)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_all512_bm128_kernel<false, true>,  kK1AllSmemNoPrev)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_all512_bm128_kernel<true, false>,  kK1AllSmemPrev)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_all512_bm128_kernel<true, true>,   kK1AllSmemPrev)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_all512_bm64_kernel<false, false>,  kK1Bm64Smem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_all512_bm64_kernel<false, true>,   kK1Bm64Smem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_all512_bm64_kernel<true, false>,   kK1Bm64Smem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_all512_bm64_kernel<true, true>,    kK1Bm64Smem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_split2_bm128_kernel<false, false>, kK1AllSmemNoPrev)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_split2_bm128_kernel<false, true>,  kK1AllSmemNoPrev)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_split2_bm128_kernel<true, false>,  kK1AllSmemPrev)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_split2_bm128_kernel<true, true>,   kK1AllSmemPrev)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k3_bn64_256t_kernel<false>, kK3Bn64FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k3_bn64_256t_kernel<true>,  kK3Bn64FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_tm_k1k3b_panres_priv::tc2_tm_panres_k3w_kernel<64, true, false, false>,
              tc2_tm_k1k3b_panres_priv::K3wCfg<64, 4, true>::SMEM_X)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k3_bn128_256t_kernel<true, false, false>,  kK3Bn128Smem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k3_bn128_256t_kernel<true, false, true>,   kK3Bn128Smem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k3_bn128_256t_kernel<false, true, false>,  kK3Bn128Smem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k3_bn128_256t_kernel<false, true, true>,   kK3Bn128Smem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k3_bn128_256t_kernel<true, true, false>,   kK3Bn128Smem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k3_bn128_256t_kernel<true, true, true>,    kK3Bn128Smem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b1_bm64_256t_kernel<true, false>,  kB1FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b1_bm64_256t_kernel<true, true>,   kB1FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b1_bm64_256t_kernel<false, false>, kB1FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b1_bm64_256t_kernel<false, true>,  kB1FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7_bm64_256t_kernel<false, false, false>, kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7_bm64_256t_kernel<false, false, true>,  kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7_bm64_256t_kernel<false, true, false>,  kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7_bm64_256t_kernel<false, true, true>,   kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7_bm64_256t_kernel<true, false, false>,  kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7_bm64_256t_kernel<true, false, true>,   kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7_bm64_256t_kernel<true, true, false>,   kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7_bm64_256t_kernel<true, true, true>,    kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7alg_bm64_256t_kernel<false, false, false>, kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7alg_bm64_256t_kernel<false, false, true>,  kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7alg_bm64_256t_kernel<false, true, false>,  kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7alg_bm64_256t_kernel<false, true, true>,   kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7alg_bm64_256t_kernel<true, false, false>,  kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7alg_bm64_256t_kernel<true, false, true>,   kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7alg_bm64_256t_kernel<true, true, false>,   kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7alg_bm64_256t_kernel<true, true, true>,    kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_rs_bm128_kernel<false>, kK1AllSmemNoPrev)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k1_rs_bm128_kernel<true>,  kK1AllSmemPrev)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k3_rs_bn64_kernel, kK3Bn64FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_k3_rs_bn64_r4_kernel, kK3Bn64FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b1_rs_bm64_kernel<false>, kB1FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b1_rs_bm64_kernel<true>,  kB1FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7alg_rs_bm64_kernel<false, false>, kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7alg_rs_bm64_kernel<false, true>,  kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7alg_rs_bm64_kernel<true, false>,  kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_b7alg_rs_bm64_kernel<true, true>,   kB7FastSmem)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_cfg16_rect_kernel<0>, 49152)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_cfg16_rect_kernel<1>, 49152)) != cudaSuccess) return static_cast<int>(e);
  if ((e = ss(tc2_kf_cfg16_rect_kernel<2>, 49152)) != cudaSuccess) return static_cast<int>(e);
  auto preload_48k = [](auto fn) -> cudaError_t {
    cudaFuncAttributes attr{};
    return cudaFuncGetAttributes(&attr, fn);
  };
  if ((e = preload_48k(tc2_kf_joint_fringe_rect_g16_lpt_kernel<true,  true>)) != cudaSuccess) return static_cast<int>(e);
  if ((e = preload_48k(tc2_kf_joint_fringe_rect_g16_lpt_kernel<false, true>)) != cudaSuccess) return static_cast<int>(e);
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && kf_has_sm120_tma(dev)) {
      if ((e = ss(tc2_kf_k1_tma_bm64_3cta_kernel<false, false>, kK1TmaSmem)) != cudaSuccess) return static_cast<int>(e);
      if ((e = ss(tc2_kf_k1_tma_bm64_3cta_kernel<true, false>,  kK1TmaSmem)) != cudaSuccess) return static_cast<int>(e);
      if ((e = ss(tc2_kf_k3w_tma_bm64_3cta_kernel<false>,       kK3wTmaSmem)) != cudaSuccess) return static_cast<int>(e);
      if ((e = ss(tc2_kf_k1_tma_bm64_3cta_kernel<false, true>,  kK1TmaSmem)) != cudaSuccess) return static_cast<int>(e);
      if ((e = ss(tc2_kf_k1_tma_bm64_3cta_kernel<true, true>,   kK1TmaSmem)) != cudaSuccess) return static_cast<int>(e);
      if ((e = ss(tc2_kf_k3w_tma_bm64_3cta_kernel<true>,        kK3wTmaSmem)) != cudaSuccess) return static_cast<int>(e);
      (void)env_tm_tma_compact_enabled();
      if ((e = ss(tc2_kf_b1_nops_bm64_256t_kernel,       kB1FastSmem)) != cudaSuccess) return static_cast<int>(e);
      if ((e = ss(tc2_kf_b1_nops_opt_bm64_256t_kernel,   kB1FastSmem)) != cudaSuccess) return static_cast<int>(e);
    }
  }
#endif
  return static_cast<int>(tc2_tm_k1k3b_panres_priv::contract::preconfigure_all(s));
}

TC2_EXPORT int tc2_sm120a_trimul_k1k3b_warmup_blas(void* cublas_ws, size_t cublas_ws_bytes, void* stream_v) {
  int dev = 0; cudaGetDevice(&dev);
  return static_cast<int>(ScopedCublas::warmup(dev, static_cast<cudaStream_t>(stream_v), cublas_ws, cublas_ws_bytes));
}

static Tc2Status validate_and_launch_k1k3b_fwd(
    const Tc2TriMulFwdArgs* args, const tc2_tm_k1k3b::BiasOutOpt* bias_opt, int force_cfg,
    int stage_mask = 7, const uint8_t* pair_mask_2d = nullptr) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != static_cast<uint32_t>(kD) || args->dims->L == 0u || args->dims->L > 16384u) return TC2_ERR_INVALID_ARG;
  if (args->dims->N_blocks == 0u || args->dims->N_blocks > TC2_MAX_EVOFORMER_BLOCKS) return TC2_ERR_INVALID_ARG;
  if (tc2::trunk::wl_is_sm90_family(args->ctx->arch_id)) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!args->masks->seq_mask_u8 || args->masks->L != args->dims->L) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_u8 != nullptr && ((reinterpret_cast<uintptr_t>(args->keep_u8) % 8u) != 0u || (reinterpret_cast<uintptr_t>(args->keep_rate_ptr) % 4u) != 0u)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->eps_in <= 0.f || args->eps_out <= 0.f) return TC2_ERR_INVALID_ARG;

  const int L = static_cast<int>(args->dims->L);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (!valid_pair_view(args->z_in, T) || !valid_pair_view_mut(args->z_out, T)) return TC2_ERR_INVALID_ARG;
  uint64_t pair_bytes = 0, keep_bytes = 0, ln_stats_bytes = 0;
  if (!checked_mul3_u64(T, kD, sizeof(bf), &pair_bytes) ||
      !checked_mul_u64(static_cast<uint64_t>(L), kD, &keep_bytes) ||
      !checked_mul3_u64(T, 2ULL, sizeof(float), &ln_stats_bytes)) return TC2_ERR_OVERFLOW;

  uint64_t bias_out_bytes = 0;
  if (bias_opt != nullptr) {
    if (!bias_opt->wb_ta || !bias_opt->gamma_ta || !bias_opt->beta_ta || !bias_opt->bias_out) return TC2_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(bias_opt->wb_ta) % 16u) != 0u ||
        (reinterpret_cast<uintptr_t>(bias_opt->gamma_ta) % 4u) != 0u ||
        (reinterpret_cast<uintptr_t>(bias_opt->beta_ta) % 4u) != 0u ||
        (reinterpret_cast<uintptr_t>(bias_opt->bias_out) % 16u) != 0u) return TC2_ERR_INVALID_ARG;
    if (!(bias_opt->eps_ta > 0.f) || !std::isfinite(bias_opt->eps_ta) ||
        !std::isfinite(bias_opt->bias_scale) || !std::isfinite(bias_opt->bias_masked_val)) return TC2_ERR_INVALID_ARG;
    if (!checked_mul3_u64(4ULL, T, sizeof(bf), &bias_out_bytes)) return TC2_ERR_OVERFLOW;
  }

  float* ln_stats_out_ptr = nullptr;
  if (args->ln_stats_out.valid != 0) {
    if (!args->ln_stats_out.ptr || (reinterpret_cast<uintptr_t>(args->ln_stats_out.ptr) % 8u) != 0u ||
        args->ln_stats_out.num_rows < T || args->ln_stats_out.cols != 2ULL || args->ln_stats_out.byte_stride != 8ULL) {
      return TC2_ERR_INVALID_ARG;
    }
    ln_stats_out_ptr = args->ln_stats_out.ptr;
  }
  if (args->prev_ln_stats && (reinterpret_cast<uintptr_t>(args->prev_ln_stats) % 8u) != 0u) return TC2_ERR_INVALID_ARG;

  Sm120TriMulWeightPtrs w{};
  if (!unpack_sm120_tm_weights(args->ctx->weight_slab_base, args->weights, args->ctx->arch_id, args->dims->N_blocks, args->outgoing != 0, &w)) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool raw_blk = (args->weights->flags & TC2_WFLAG_RAW_BLOCK_PAYLOAD) != 0u;
  const uint64_t w_data_off = raw_blk ? 0ULL : tc2::trunk::wl_data_offset(args->dims->N_blocks);
  const uint64_t w_blk_bytes = tc2::trunk::wl_block_bytes(args->ctx->arch_id);
  const uint32_t expected_blk_idx = raw_blk ? 0u : static_cast<uint32_t>((args->weights->offset - w_data_off) / w_blk_bytes);
  if (args->save_for_bwd != 0 && args->tape != nullptr) {
    if (!validate_block_tape(args->ctx, args->dims, args->tape, expected_blk_idx)) return TC2_ERR_INVALID_ARG;
  }
  int Lp = (L + 15) & ~15;
  if (args->tape != nullptr && args->tape->tm_l_pad != 0u) {
    if (args->tape->tm_l_pad < static_cast<uint32_t>(L) || (args->tape->tm_l_pad % 16u) != 0u || args->tape->tm_l_pad > 16384u) {
      return TC2_ERR_INVALID_ARG;
    }
    Lp = static_cast<int>(args->tape->tm_l_pad);
  }
  const uint64_t Tp = static_cast<uint64_t>(Lp) * static_cast<uint64_t>(Lp);
  if ((Tp % 256ULL) != 0ULL) return TC2_ERR_INVALID_ARG;
  const bool use_rs = can_use_rowspan64(L, Lp);
  const bool do_pad = !use_rs && need_pair_pad(L, Lp);
  const uint64_t eff_T = do_pad ? Tp : T;

  bf *planes = nullptr, *x_tri = nullptr, *ps = nullptr, *gs = nullptr;
  float *st_in = nullptr, *st_out = nullptr;
  uint64_t tri_b = 0, pl_b = 0, st_b = 0, ps_b = 0;
  if (!checked_mul3_u64(Tp, kD, sizeof(bf), &tri_b) || !checked_mul3_u64(Tp, 2 * kHs, sizeof(bf), &pl_b) ||
      !checked_mul3_u64(eff_T, 2ULL, sizeof(float), &st_b) || !checked_mul3_u64(eff_T, kD, sizeof(bf), &ps_b)) {
    return TC2_ERR_OVERFLOW;
  }

  if (args->save_for_bwd != 0 && args->tape != nullptr) {
    const int dir_idx = args->outgoing ? 0 : 1;
    const uint32_t smask = args->tape->save_mask;
    void* tb = args->ctx->tape_base; const uint64_t tbytes = args->ctx->tape_bytes;
    const bool ps_absent = (args->tape->tm_ps[dir_idx].bytes == 0ULL && args->tape->tm_ps[dir_idx].offset == 0ULL);
    const bool gs_absent = (args->tape->tm_gs[dir_idx].bytes == 0ULL && args->tape->tm_gs[dir_idx].offset == 0ULL);
    const bool fwd_nops_ok =
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
        (!use_rs && !do_pad && L >= 320 && (L % 16) == 0 && ps_absent && gs_absent && kf_has_sm120_tma(get_dev(args->ctx)));
#else
        false;
#endif
    if (ps_absent && !gs_absent) return TC2_ERR_INVALID_ARG;
    const bool require_ps = ((smask & TC2_SAVE_TM_PROJ_GATE) != 0u) && !fwd_nops_ok;
    if (!slice_valid(tb, tbytes, args->tape->tm_tri[dir_idx], tri_b, TC2_CACHE_ALIGN, (smask & TC2_SAVE_TRIMUL_TRI) != 0u) ||
        !slice_valid(tb, tbytes, args->tape->tm_st_in[dir_idx], st_b, TC2_CACHE_ALIGN, (smask & TC2_SAVE_TRIMUL_TRI) != 0u) ||
        !slice_valid(tb, tbytes, args->tape->tm_st_out[dir_idx], st_b, TC2_CACHE_ALIGN, (smask & TC2_SAVE_TRIMUL_TRI) != 0u) ||
        !slice_valid(tb, tbytes, args->tape->tm_planes[dir_idx], pl_b, TC2_CACHE_ALIGN, (smask & TC2_SAVE_TM_PLANES) != 0u) ||
        !slice_valid(tb, tbytes, args->tape->tm_ps[dir_idx], ps_b, TC2_CACHE_ALIGN, require_ps) ||
        !slice_valid(tb, tbytes, args->tape->tm_gs[dir_idx], ps_b, TC2_CACHE_ALIGN, false)) return TC2_ERR_INVALID_ARG;
    x_tri = slice_ptr<bf>(tb, args->tape->tm_tri[dir_idx]);
    st_in = slice_ptr<float>(tb, args->tape->tm_st_in[dir_idx]);
    st_out = slice_ptr<float>(tb, args->tape->tm_st_out[dir_idx]);
    planes = slice_ptr<bf>(tb, args->tape->tm_planes[dir_idx]);
    ps = slice_ptr<bf>(tb, args->tape->tm_ps[dir_idx]);
    gs = slice_ptr<bf>(tb, args->tape->tm_gs[dir_idx]);
  }
  uint64_t req_scratch = 0;
  if (!compute_fwd_scratch_bytes_checked(L, Lp, planes != nullptr, x_tri != nullptr, st_in != nullptr, args->keep_u8 != nullptr, args->prev_ln_stats != nullptr, &req_scratch, bias_opt != nullptr, ln_stats_out_ptr != nullptr, use_rs)) {
    return TC2_ERR_OVERFLOW;
  }
  if (req_scratch > 0) {
    if (!args->ctx->scratch_ptr || args->ctx->scratch_bytes < req_scratch) return TC2_ERR_OOM;
    if ((reinterpret_cast<uintptr_t>(args->ctx->scratch_ptr) % TC2_CACHE_ALIGN) != 0u) return TC2_ERR_INVALID_ARG;
  }
  const uint64_t total_slab_bytes = raw_blk
      ? tc2::trunk::wl_block_bytes(args->ctx->arch_id)
      : tc2::trunk::wl_total_slab_bytes(args->ctx->arch_id, args->dims->N_blocks);
  LiveRange ranges[25]; int nr = 0;
  ranges[nr++] = {args->z_in.ptr, pair_bytes, false};
  ranges[nr++] = {args->z_out.ptr, pair_bytes, true};
  ranges[nr++] = {args->masks->seq_mask_u8, static_cast<uint64_t>(L), false};
  ranges[nr++] = {args->ctx->weight_slab_base, total_slab_bytes, false};
  if (ln_stats_out_ptr) ranges[nr++] = {ln_stats_out_ptr, ln_stats_bytes, true};
  if (args->prev_ln_stats) ranges[nr++] = {args->prev_ln_stats, ln_stats_bytes, false};
  if (args->keep_u8) { ranges[nr++] = {args->keep_u8, keep_bytes, false}; ranges[nr++] = {args->keep_rate_ptr, sizeof(float), false}; }
  if (bias_opt) {
    ranges[nr++] = {bias_opt->wb_ta, 4ULL * static_cast<uint64_t>(kD) * sizeof(bf), false};
    ranges[nr++] = {bias_opt->gamma_ta, static_cast<uint64_t>(kD) * sizeof(float), false};
    ranges[nr++] = {bias_opt->beta_ta, static_cast<uint64_t>(kD) * sizeof(float), false};
    ranges[nr++] = {bias_opt->bias_out, bias_out_bytes, true};
  }
  if (x_tri) ranges[nr++] = {x_tri, tri_b, true};
  if (st_in) ranges[nr++] = {st_in, st_b, true};
  if (st_out) ranges[nr++] = {st_out, st_b, true};
  if (planes) ranges[nr++] = {planes, pl_b, true};
  if (ps) ranges[nr++] = {ps, ps_b, true};
  if (gs) ranges[nr++] = {gs, ps_b, true};
  if (req_scratch > 0) ranges[nr++] = {args->ctx->scratch_ptr, req_scratch, true};
  if (args->ctx->cublas_ws_ptr && args->ctx->cublas_ws_bytes > 0) ranges[nr++] = {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes, true};
  if (any_rw_overlap(ranges, nr)) return TC2_ERR_INVALID_ARG;

  return map_cuda_err(launch_trimul_k1k3b_fwd_impl(
      static_cast<const bf*>(args->z_in.ptr), static_cast<bf*>(args->z_out.ptr),
      args->masks->seq_mask_u8, w, planes, x_tri, st_in, st_out, ps, gs,
      args->prev_ln_stats, ln_stats_out_ptr, bias_opt, args->keep_u8, args->keep_rate_ptr,
      L, Lp, args->outgoing != 0, args->add_residual != 0, args->eps_in, args->eps_out,
      static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes,
      get_dev(args->ctx), args->ctx->cublas_ws_ptr, static_cast<size_t>(args->ctx->cublas_ws_bytes),
      static_cast<cudaStream_t>(args->ctx->stream), force_cfg, stage_mask, use_rs, nullptr, pair_mask_2d));
}

TC2_EXPORT Tc2Status tc2_sm120a_trimul_k1k3b_fwd(const Tc2TriMulFwdArgs* args) {
  return validate_and_launch_k1k3b_fwd(args, nullptr, -1, 7);
}

// Backward-compatible wrapper supporting optional non-separable 2D pair_mask_2d [L, L] U8.
// Zero overhead when pair_mask_2d == nullptr (exact standard V1_SM120A fast path).
TC2_EXPORT Tc2Status tc2_sm120a_trimul_k1k3b_fwd_pm2d(
    const Tc2TriMulFwdArgs* args, const uint8_t* pair_mask_2d) {
  return validate_and_launch_k1k3b_fwd(args, nullptr, -1, 7, pair_mask_2d);
}

static Tc2Status validate_and_launch_k1k3b_bwd(
    const Tc2TriMulBwdArgs* args, int force_cfg, int stage_mask = 7, void* dxg_override = nullptr) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != static_cast<uint32_t>(kD) || args->dims->L == 0u || args->dims->L > 16384u) return TC2_ERR_INVALID_ARG;
  if (args->dims->N_blocks == 0u || args->dims->N_blocks > TC2_MAX_EVOFORMER_BLOCKS) return TC2_ERR_INVALID_ARG;
  if (tc2::trunk::wl_is_sm90_family(args->ctx->arch_id)) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!args->masks->seq_mask_u8 || args->masks->L != args->dims->L) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->keep_u8 != nullptr && ((reinterpret_cast<uintptr_t>(args->keep_u8) % 8u) != 0u || (reinterpret_cast<uintptr_t>(args->keep_rate_ptr) % 4u) != 0u)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->cotangent.preserve_fp32_res_round > 1u || args->cotangent.add_dz > 1u) return TC2_ERR_INVALID_ARG;

  const int L = static_cast<int>(args->dims->L);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  if (!valid_pair_view(args->z_in, T) || !valid_pair_view(args->dz_out, T) || !valid_pair_view_mut(args->dz_in, T)) return TC2_ERR_INVALID_ARG;
  uint64_t pair_bytes = 0, keep_bytes = 0;
  if (!checked_mul3_u64(T, kD, sizeof(bf), &pair_bytes) || !checked_mul_u64(static_cast<uint64_t>(L), kD, &keep_bytes)) return TC2_ERR_OVERFLOW;

  Sm120TriMulWeightPtrs w{};
  if (!unpack_sm120_tm_weights(args->ctx->weight_slab_base, args->weights, args->ctx->arch_id, args->dims->N_blocks, args->outgoing != 0, &w)) {
    return TC2_ERR_INVALID_ARG;
  }
  const bool raw_blk = (args->weights->flags & TC2_WFLAG_RAW_BLOCK_PAYLOAD) != 0u;
  const uint64_t w_data_off = raw_blk ? 0ULL : tc2::trunk::wl_data_offset(args->dims->N_blocks);
  const uint64_t w_blk_bytes = tc2::trunk::wl_block_bytes(args->ctx->arch_id);
  const uint32_t expected_blk_idx = raw_blk ? 0u : static_cast<uint32_t>((args->weights->offset - w_data_off) / w_blk_bytes);
  if (!validate_block_tape(args->ctx, args->dims, args->tape, expected_blk_idx)) return TC2_ERR_INVALID_ARG;
  int Lp = (L + 15) & ~15;
  if (args->tape->tm_l_pad != 0u) {
    if (args->tape->tm_l_pad < static_cast<uint32_t>(L) || (args->tape->tm_l_pad % 16u) != 0u || args->tape->tm_l_pad > 16384u) return TC2_ERR_INVALID_ARG;
    Lp = static_cast<int>(args->tape->tm_l_pad);
  }
  const uint64_t Tp = static_cast<uint64_t>(Lp) * static_cast<uint64_t>(Lp);
  if ((Tp % 256ULL) != 0ULL) return TC2_ERR_INVALID_ARG;
  const bool use_rs = can_use_rowspan64(L, Lp);
  const bool do_pad = !use_rs && need_pair_pad(L, Lp);
  const uint64_t eff_T = do_pad ? Tp : T;

  const int dir_idx = args->outgoing ? 0 : 1;
  void* tb = args->ctx->tape_base; const uint64_t tbytes = args->ctx->tape_bytes;
  uint64_t tri_b = 0, pl_b = 0, st_b = 0, ps_b = 0;
  if (!checked_mul3_u64(Tp, kD, sizeof(bf), &tri_b) || !checked_mul3_u64(Tp, 2 * kHs, sizeof(bf), &pl_b) ||
      !checked_mul3_u64(eff_T, 2ULL, sizeof(float), &st_b) || !checked_mul3_u64(eff_T, kD, sizeof(bf), &ps_b)) return TC2_ERR_OVERFLOW;
  const bool ps_absent = (args->tape->tm_ps[dir_idx].bytes == 0ULL && args->tape->tm_ps[dir_idx].offset == 0ULL);
  const bool gs_absent = (args->tape->tm_gs[dir_idx].bytes == 0ULL && args->tape->tm_gs[dir_idx].offset == 0ULL);
  const bool nops_ok =
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
      (!use_rs && !do_pad && L >= 320 && (L % 16) == 0 && ps_absent && gs_absent && kf_has_sm120_tma(get_dev(args->ctx)));
#else
      false;
#endif
  if (ps_absent && !gs_absent) return TC2_ERR_INVALID_ARG;
  const bool require_ps = ((stage_mask & 1) != 0) && !nops_ok;
  if (!tb || !slice_valid(tb, tbytes, args->tape->tm_planes[dir_idx], pl_b, TC2_CACHE_ALIGN, true) ||
      !slice_valid(tb, tbytes, args->tape->tm_tri[dir_idx], tri_b, TC2_CACHE_ALIGN, true) ||
      !slice_valid(tb, tbytes, args->tape->tm_st_in[dir_idx], st_b, TC2_CACHE_ALIGN, true) ||
      !slice_valid(tb, tbytes, args->tape->tm_st_out[dir_idx], st_b, TC2_CACHE_ALIGN, true) ||
      !slice_valid(tb, tbytes, args->tape->tm_ps[dir_idx], ps_b, TC2_CACHE_ALIGN, require_ps) ||
      !slice_valid(tb, tbytes, args->tape->tm_gs[dir_idx], ps_b, TC2_CACHE_ALIGN, false)) return TC2_ERR_INVALID_ARG;

  uint64_t req_scratch = 0;
  if (!compute_bwd_scratch_bytes_checked(L, Lp, args->keep_u8 != nullptr, &req_scratch, use_rs)) return TC2_ERR_OVERFLOW;
  if (!args->ctx->scratch_ptr || args->ctx->scratch_bytes < req_scratch) return TC2_ERR_OOM;
  if ((reinterpret_cast<uintptr_t>(args->ctx->scratch_ptr) % TC2_CACHE_ALIGN) != 0u) return TC2_ERR_INVALID_ARG;
  if (dxg_override != nullptr &&
      (((reinterpret_cast<uintptr_t>(dxg_override) & 15u) != 0u) || (stage_mask != 4))) {
    return TC2_ERR_INVALID_ARG;
  }

  const bf* pl_ptr = slice_ptr<const bf>(tb, args->tape->tm_planes[dir_idx]);
  const bf* tri_ptr = slice_ptr<const bf>(tb, args->tape->tm_tri[dir_idx]);
  const float* sti_ptr = slice_ptr<const float>(tb, args->tape->tm_st_in[dir_idx]);
  const float* sto_ptr = slice_ptr<const float>(tb, args->tape->tm_st_out[dir_idx]);
  const bf* ps_ptr = slice_ptr<const bf>(tb, args->tape->tm_ps[dir_idx]);
  const bf* gs_ptr = slice_ptr<const bf>(tb, args->tape->tm_gs[dir_idx]);
  const uint64_t total_slab_bytes = raw_blk
      ? tc2::trunk::wl_block_bytes(args->ctx->arch_id)
      : tc2::trunk::wl_total_slab_bytes(args->ctx->arch_id, args->dims->N_blocks);

  LiveRange tape_ranges[6]; int nt = 0;
  tape_ranges[nt++] = {pl_ptr, pl_b, true}; tape_ranges[nt++] = {tri_ptr, tri_b, true};
  tape_ranges[nt++] = {sti_ptr, st_b, true}; tape_ranges[nt++] = {sto_ptr, st_b, true};
  if (ps_ptr) tape_ranges[nt++] = {ps_ptr, ps_b, true};
  if (gs_ptr) tape_ranges[nt++] = {gs_ptr, ps_b, true};
  if (any_rw_overlap(tape_ranges, nt)) return TC2_ERR_INVALID_ARG;

  LiveRange ranges[21]; int nr = 0;
  ranges[nr++] = {args->z_in.ptr, pair_bytes, false};
  ranges[nr++] = {args->dz_out.ptr, pair_bytes, false};
  ranges[nr++] = {args->dz_in.ptr, pair_bytes, true};
  ranges[nr++] = {args->masks->seq_mask_u8, static_cast<uint64_t>(L), false};
  ranges[nr++] = {args->ctx->weight_slab_base, total_slab_bytes, false};
  if (args->keep_u8) { ranges[nr++] = {args->keep_u8, keep_bytes, false}; ranges[nr++] = {args->keep_rate_ptr, sizeof(float), false}; }
  ranges[nr++] = {pl_ptr, pl_b, false}; ranges[nr++] = {tri_ptr, tri_b, false};
  ranges[nr++] = {sti_ptr, st_b, false}; ranges[nr++] = {sto_ptr, st_b, false};
  if (ps_ptr) ranges[nr++] = {ps_ptr, ps_b, false};
  if (gs_ptr) ranges[nr++] = {gs_ptr, ps_b, false};
  ranges[nr++] = {args->ctx->scratch_ptr, req_scratch, true};
  if (dxg_override != nullptr) ranges[nr++] = {dxg_override, ps_b, false};
  if (args->ctx->cublas_ws_ptr && args->ctx->cublas_ws_bytes > 0) ranges[nr++] = {args->ctx->cublas_ws_ptr, args->ctx->cublas_ws_bytes, true};
  if (any_rw_overlap(ranges, nr)) return TC2_ERR_INVALID_ARG;

  return map_cuda_err(launch_trimul_k1k3b_bwd_impl(
      static_cast<const bf*>(args->z_in.ptr), static_cast<const bf*>(args->dz_out.ptr),
      static_cast<bf*>(args->dz_in.ptr), args->masks->seq_mask_u8, w,
      pl_ptr, tri_ptr, sti_ptr, sto_ptr, ps_ptr, gs_ptr,
      args->keep_u8, args->keep_rate_ptr, L, Lp, args->outgoing != 0, args->add_residual != 0,
      args->cotangent.add_dz != 0, args->cotangent.preserve_fp32_res_round != 0,
      static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes,
      get_dev(args->ctx), args->ctx->cublas_ws_ptr, static_cast<size_t>(args->ctx->cublas_ws_bytes),
      static_cast<cudaStream_t>(args->ctx->stream), force_cfg, stage_mask, use_rs,
      static_cast<bf*>(dxg_override)));
}

TC2_EXPORT Tc2Status tc2_sm120a_trimul_k1k3b_bwd(const Tc2TriMulBwdArgs* args) {
  return validate_and_launch_k1k3b_bwd(args, -1, 7);
}

// Standalone C-ABI bench & parity helpers (excluded from sealed tc2_trunk_*.so by tc2_trunk.ver).
// Note: assumes use_rs=false, default Lp=(L+15)&~15, and no padded bias/ln_stats aux buffers.
TC2_EXPORT size_t tc2_w4_2b_bw_fwd_scratch_bytes(int L, int save_for_bwd, int has_keep, int has_prev_st) {
  if (L <= 0 || L > 16384) return 0;
  uint64_t n = 0;
  return compute_fwd_scratch_bytes_checked(L, (L + 15) & ~15, save_for_bwd != 0, save_for_bwd != 0, save_for_bwd != 0, has_keep != 0, has_prev_st != 0, &n)
             ? static_cast<size_t>(n) : 0;
}
TC2_EXPORT size_t tc2_w4_2b_bw_bwd_scratch_bytes(int L, int has_keep) {
  if (L <= 0 || L > 16384) return 0;
  uint64_t n = 0;
  return compute_bwd_scratch_bytes_checked(L, (L + 15) & ~15, has_keep != 0, &n) ? static_cast<size_t>(n) : 0;
}
TC2_EXPORT int tc2_w4_2b_bw_fwd_bias_cabi(
    const Tc2TriMulFwdArgs* args,
    const void* wb_ta, const float* gamma_ta, const float* beta_ta,
    float eps_ta, float bias_scale, float bias_masked_val, void* bias_out,
    int force_cfg, int stage_mask) {
  tc2_tm_k1k3b::BiasOutOpt bopt{static_cast<const bf*>(wb_ta), gamma_ta, beta_ta, eps_ta, bias_scale, bias_masked_val, static_cast<bf*>(bias_out)};
  return static_cast<int>(validate_and_launch_k1k3b_fwd(args, bias_out ? &bopt : nullptr, force_cfg, stage_mask));
}
TC2_EXPORT int tc2_w4_2b_bw_bwd_stage_cabi(const Tc2TriMulBwdArgs* args, int force_cfg, int stage_mask) {
  return static_cast<int>(validate_and_launch_k1k3b_bwd(args, force_cfg, stage_mask, nullptr));
}
int tc2_w4_2b_bw_rs_layout_mode(int L) {
  if (!env_tm_rowspan64_enabled() || !env_tm_b7_alg_enabled()) return 0;
  if (L <= 128 || L > 16384 || (L % 8) == 0) return 0;
  return rs_panres_mode_for(L);
}
int tc2_w4_2b_bw_bwd_stage_dxg_cabi(
    const Tc2TriMulBwdArgs* args, int force_cfg, int stage_mask, void* dxg_override) {
  return static_cast<int>(validate_and_launch_k1k3b_bwd(args, force_cfg, stage_mask, dxg_override));
}
TC2_EXPORT int tc2_w4_2b_bw_abi_test_fwd(const Tc2TriMulFwdArgs* args) {
  return static_cast<int>(tc2_sm120a_trimul_k1k3b_fwd(args));
}
TC2_EXPORT int tc2_w4_2b_bw_abi_test_bwd(const Tc2TriMulBwdArgs* args) {
  return static_cast<int>(tc2_sm120a_trimul_k1k3b_bwd(args));
}

// Single shared frozen BC2_CUDA_BW_TMA snapshot across all TUs linked into the DSO.
// Hidden (local) in sealed libtc2_trunk_*.so by abi/tc2_trunk.ver.
int tc2_sm120a_bw_tma_enabled() noexcept {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  static const int en = []() -> int {
    const char* v = std::getenv("BC2_CUDA_BW_TMA");
    return (!v || !v[0]) ? 1 : ((v[0] != '0') ? 1 : 0);
  }();
  return en;
#else
  return 0;
#endif
}

}  // extern "C"
