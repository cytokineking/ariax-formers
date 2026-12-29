// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Isolated device TU exporting Wave 5 (W5-FUSE) Blackwell sm_120a cross-sublayer
// fused pair-stack kernels (SEAM 1: TM_out K3 -> TM_in K1; SEAM 2: TA_end F3 -> PT;
// SEAM 3: PT_bwd -> TA_end B3). Zero cudaMalloc, CMDBUF=1 capture-safe, zero
// duplicate symbols when linked alongside W4-1B/W4-2B/W4-6.
#include "afm_env.hpp"
#include "pair_cross_fuse_sm120a.cuh"

// Self-contained TriAttn stage adapters (zero edits to triattn_sm120a_onchip.*
// or triattn_sm120a_v6.*; private namespaces eliminate any symbol collision and
// automatically inherit W8-BW-1 / W8-BW-2 kernel updates on merge).
#define tc2_ta_oc_core tc2_wf_oc_core
#define tc2_ta_oc tc2_wf_oc
#include "triattn_sm120a_onchip.cuh"
#undef tc2_ta_oc
#undef tc2_ta_oc_core

#define tc2_ta_v6_sm120 tc2_wf_v6_sm120
#include "triattn_sm120a_v6.cuh"
#undef tc2_ta_v6_sm120

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <utility>

#ifndef TC2_EXPORT
#define TC2_EXPORT __attribute__((visibility("default")))
#endif

extern "C" int tc2_sm120a_tm_b7_alg_enabled(void) __attribute__((weak));
extern "C" int tc2_sm120a_tm_rowspan64_enabled(void) __attribute__((weak));

namespace tc2_w5_fuse_sm120 {
namespace {

struct SmemCacheEntry {
  const void* fn;
  int dev;
  size_t bytes;
};

static constexpr int kMaxSmemCache = 2048;
static SmemCacheEntry g_smem_cache[kMaxSmemCache];
static std::atomic<int> g_smem_count{0};
static std::mutex g_smem_mu;

static inline bool env_flag_default_on_wf(const char* name) noexcept {
  const char* v = std::getenv(name);
  if (!v || !v[0]) return true;
  return !(v[0] == '0' && v[1] == '\0');
}
static inline bool env_seam1_bwd_enabled_wf() noexcept {
  static const bool enabled = env_flag_default_on_wf("TC2_TRUNK_SM120_SEAM1_BWD");
  return enabled;
}
static inline bool env_asym_l2_enabled_wf() noexcept {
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
static inline int wf_use_ef_writes(uint64_t tok_count, int dev) noexcept {
  if (!env_asym_l2_enabled_wf()) return 0;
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
  const uint64_t pair_bytes = tok_count * 256ULL;
  // 4 * pair_bytes > 0.75 * l2_bytes  <=>  16 * pair_bytes > 3 * l2_bytes
  return (16ULL * pair_bytes > 3ULL * static_cast<uint64_t>(l2_bytes)) ? 1 : 0;
}
static inline bool env_tm_rowspan64_enabled_wf() noexcept {
  if (tc2_sm120a_tm_rowspan64_enabled) return tc2_sm120a_tm_rowspan64_enabled() != 0;
  static const bool enabled = env_flag_default_on_wf("BC2_CUDA_TM_ROWSPAN64");
  return enabled;
}
static inline bool env_tm_b7_alg_enabled_wf() noexcept {
  if (tc2_sm120a_tm_b7_alg_enabled) return tc2_sm120a_tm_b7_alg_enabled() != 0;
  static const bool enabled = env_flag_default_on_wf("BC2_CUDA_TM_B7_ALG");
  return enabled;
}
static inline bool is_rs64_s1(int L, int Ls) noexcept {
  if ((L % 8) == 0) return false;
  if (!env_tm_rowspan64_enabled_wf() || !env_tm_b7_alg_enabled_wf()) return false;
  return L > 128 && L <= 8192 && ((L % 128) <= 80) && Ls == ((L + 7) & ~7);
}

static inline cudaError_t ensure_smem(const void* fn, int bytes, cudaStream_t stream, bool in_warmup = false) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return cudaErrorInvalidDevice;
  const int n = g_smem_count.load(std::memory_order_acquire);
  for (int i = 0; i < n; ++i) {
    if (g_smem_cache[i].fn == fn && g_smem_cache[i].dev == dev &&
        g_smem_cache[i].bytes >= static_cast<size_t>(bytes)) {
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
    if (g_smem_cache[i].fn == fn && g_smem_cache[i].dev == dev &&
        g_smem_cache[i].bytes >= static_cast<size_t>(bytes)) {
      return cudaSuccess;
    }
  }
  if (n2 >= kMaxSmemCache) return cudaErrorMemoryAllocation;
  cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (e != cudaSuccess) return e;
  g_smem_cache[n2] = {fn, dev, static_cast<size_t>(bytes)};
  g_smem_count.store(n2 + 1, std::memory_order_release);
  return cudaSuccess;
}

static inline cudaError_t zero_plane_tail(bf* planes, int num_ch, int L, int Ls, cudaStream_t s) {
  if (L >= Ls) return cudaSuccess;
  const int col_g = (Ls - L + 7) / 8;
  const int row_g = Ls - L;
  const int ls_g = Ls / 8;
  const size_t total = (((L | Ls) & 7) == 0)
      ? static_cast<size_t>(num_ch) * (static_cast<size_t>(L) * col_g + static_cast<size_t>(row_g) * ls_g)
      : static_cast<size_t>(num_ch) * (static_cast<size_t>(L) * static_cast<size_t>(Ls - L) +
                                       static_cast<size_t>(Ls - L) * static_cast<size_t>(Ls));
  if (total == 0) return cudaSuccess;
  const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
  tc2_wf_zero_plane_tail_kernel<<<grid, 256, 0, s>>>(planes, num_ch, L, Ls);
  return cudaGetLastError();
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

static inline bool ok_smem(int bytes, int bm) {
  const int kD_ = kD;
  (void)bm; (void)kD_;
  return bytes <= kMaxDynSmem99K;
}

static inline int validate_seam3_sm120(
    const void* z_ta, const void* dz_out, const void* dz_in_prev,
    const void* relu_mask_u32, const void* pt_ln_scale,
    const void* pt_w1, const void* pt_w2, int pt_add_res, int pt_add_dz,
    const void* dz_ta_out,
    const void* x_ta, const void* o, const void* g, const void* stats,
    const void* wp_f1, const void* bvec_f1, const void* wo, const void* wp_b1,
    const void* seq_mask, const void* keep_u8, const void* kr_ptr,
    const void* q_out, const void* dov, const void* dxg, const void* delta,
    int L, int recomp_qg, bool is_v2) {
  if (L < 64 || L > 8192 || (L % 8) != 0) return -1;
  if (!z_ta || !dz_out || !relu_mask_u32 || !pt_ln_scale || !pt_w1 || !pt_w2 ||
      !o || !wo || !wp_b1 || !dov || !dxg) return -2;
  if (!is_v2 && recomp_qg && (!x_ta || !stats || !wp_f1 || !bvec_f1 || !q_out)) return -3;
  if ((is_v2 || !recomp_qg) && !g) return -4;
  if (pt_add_dz && !dz_in_prev) return -5;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return -6;
  if (!pt_add_res) return -7;
  if (pt_add_dz && (recomp_qg || !dz_ta_out)) return -8;
  if (!is_aligned(z_ta, 16) || !is_aligned(dz_out, 16) || !is_aligned(dz_in_prev, 16) ||
      !is_aligned(dz_ta_out, 16) || !is_aligned(x_ta, 16) || !is_aligned(o, 16) ||
      !is_aligned(g, 16) || !is_aligned(wp_f1, 16) || !is_aligned(wo, 16) ||
      !is_aligned(wp_b1, 16) || !is_aligned(q_out, 16) || !is_aligned(dov, 16) ||
      !is_aligned(dxg, 16) || !is_aligned(pt_w1, 16) || !is_aligned(pt_w2, 16) ||
      !is_aligned(pt_ln_scale, 16) || !is_aligned(stats, 8) || !is_aligned(keep_u8, 8) ||
      !is_aligned(relu_mask_u32, 4) || !is_aligned(bvec_f1, 4) || !is_aligned(delta, 4) ||
      !is_aligned(kr_ptr, 4)) {
    return -9;
  }
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Tu = Lu * Lu;
  const uint64_t z_b = Tu * static_cast<uint64_t>(kD) * 2ULL;
  const uint64_t rm_b = Tu * 64ULL;
  const uint64_t st_b = Tu * 8ULL;
  const uint64_t del_b = Tu * 16ULL;
  const std::pair<const void*, uint64_t> ins[] = {
      {z_ta, z_b}, {dz_out, z_b}, {dz_in_prev, pt_add_dz ? z_b : 0ULL},
      {relu_mask_u32, rm_b}, {pt_ln_scale, 128ULL * 4ULL},
      {pt_w1, 128ULL * 512ULL * 2ULL}, {pt_w2, 512ULL * 128ULL * 2ULL},
      {x_ta, recomp_qg ? z_b : 0ULL}, {o, z_b}, {g, (is_v2 || !recomp_qg) ? z_b : 0ULL},
      {stats, recomp_qg ? st_b : 0ULL}, {wp_f1, recomp_qg ? 520ULL * 128ULL * 2ULL : 0ULL},
      {bvec_f1, recomp_qg ? 520ULL * 4ULL : 0ULL}, {wo, 128ULL * 128ULL * 2ULL},
      {wp_b1, 8ULL * 128ULL * 64ULL * 2ULL}, {seq_mask, Lu},
      {keep_u8, Lu * 128ULL}, {kr_ptr, 4ULL},
  };
  const std::pair<const void*, uint64_t> outs[] = {
      {dz_ta_out, z_b}, {q_out, recomp_qg ? z_b : 0ULL},
      {dov, z_b}, {dxg, z_b}, {delta, del_b},
  };
  for (int i = 0; i < 5; ++i) {
    if (!outs[i].first || outs[i].second == 0ULL) continue;
    for (const auto& kv : ins) {
      if (ranges_overlap(outs[i].first, outs[i].second, kv.first, kv.second)) return -10;
    }
    for (int j = i + 1; j < 5; ++j) {
      if (ranges_overlap(outs[i].first, outs[i].second, outs[j].first, outs[j].second)) return -10;
    }
  }
  return 0;
}

}  // namespace
}  // namespace tc2_w5_fuse_sm120

extern "C" {

TC2_EXPORT int tc2_w5_fuse_sm120_warmup(void* stream_v) {
  using namespace tc2_w5_fuse_sm120;
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  cudaError_t e = cudaSuccess;
#define W1_64(D, R, WZ, PT) if ((e = ensure_smem((const void*)tc2_wf_seam1_k3_k1_bm64_kernel<D, R, WZ, PT>, kSeam1Bm64Smem, s, true)) != cudaSuccess) return (int)e
  W1_64(false, true, false, false); W1_64(false, true, false, true);
  W1_64(true,  true, false, false); W1_64(true,  true, false, true);
  W1_64(false, true, true,  false); W1_64(false, true, true,  true);
  W1_64(true,  true, true,  false); W1_64(true,  true, true,  true);
  W1_64(false, false, false, false); W1_64(false, false, false, true);
  W1_64(true,  false, false, false); W1_64(true,  false, false, true);
#undef W1_64
#define W1_128(D, R, WZ, PT) if ((e = ensure_smem((const void*)tc2_wf_seam1_k3_k1_bm128_kernel<D, R, WZ, PT>, kSeam1Bm128Smem, s, true)) != cudaSuccess) return (int)e
  W1_128(false, true, false, false); W1_128(false, true, false, true);
  W1_128(true,  true, false, false); W1_128(true,  true, false, true);
  W1_128(false, true, true,  false); W1_128(false, true, true,  true);
  W1_128(true,  true, true,  false); W1_128(true,  true, true,  true);
#undef W1_128
  // S1 rec1 (WRITE_PS_GS=true)
#define W1_64_R1(D, WZ, PT) if ((e = ensure_smem((const void*)tc2_wf_seam1_k3_k1_bm64_kernel<D, true, WZ, PT, true>, kSeam1Bm64Smem, s, true)) != cudaSuccess) return (int)e
  W1_64_R1(false, true,  false); W1_64_R1(false, true,  true);
  W1_64_R1(true,  true,  false); W1_64_R1(true,  true,  true);
  W1_64_R1(false, false, false); W1_64_R1(false, false, true);
  W1_64_R1(true,  false, false); W1_64_R1(true,  false, true);
#undef W1_64_R1
#define W1_128_R1(D, WZ, PT) if ((e = ensure_smem((const void*)tc2_wf_seam1_k3_k1_bm128_kernel<D, true, WZ, PT, true>, kSeam1Bm128Smem, s, true)) != cudaSuccess) return (int)e
  W1_128_R1(false, true,  false); W1_128_R1(false, true,  true);
  W1_128_R1(true,  true,  false); W1_128_R1(true,  true,  true);
  W1_128_R1(false, false, false); W1_128_R1(false, false, true);
  W1_128_R1(true,  false, false); W1_128_R1(true,  false, true);
#undef W1_128_R1
#define W1_RS(D, R, WZ, R1) if ((e = ensure_smem((const void*)tc2_wf_seam1_rs_bm64_kernel<D, R, WZ, R1>, kSeam1Bm64Smem, s, true)) != cudaSuccess) return (int)e
  W1_RS(false, true,  false, false); W1_RS(true, true,  false, false);
  W1_RS(false, true,  true,  false); W1_RS(true, true,  true,  false);
  W1_RS(false, false, false, false); W1_RS(true, false, false, false);
  W1_RS(false, true,  false, true);  W1_RS(true, true,  false, true);
  W1_RS(false, true,  true,  true);  W1_RS(true, true,  true,  true);
#undef W1_RS
  // W10C-BW-SEAM1BWD: TM_in B7_alg -> TM_out B1 (cached / recomp_g / full nops)
#define W1B(M, RS, PT, PF) if ((e = ensure_smem((const void*)tc2_wf_seam1_bwd_b7alg_b1_kernel<M, RS, PT, PF>, kSeam1BwdSmem, s, true)) != cudaSuccess) return (int)e
  W1B(0, false, false, false); W1B(0, false, false, true);
  W1B(0, false, true,  false); W1B(0, false, true,  true);
  W1B(0, true,  false, false); W1B(0, true,  false, true);
  W1B(1, false, false, false); W1B(1, false, false, true);
  W1B(1, false, true,  false); W1B(1, false, true,  true);
  W1B(1, true,  false, false); W1B(1, true,  false, true);
  W1B(2, false, false, false); W1B(2, false, false, true);
  W1B(2, false, true,  false); W1B(2, false, true,  true);
  W1B(2, true,  false, false); W1B(2, true,  false, true);
#undef W1B
  constexpr int kS2_64 = (64 * 16 + 64 * 16 + 128 * 4 + 32 * 16) * 16 + 512;
  constexpr int kS2_128 = (128 * 16 + 128 * 16 + 128 * 4 + 32 * 16) * 16 + 512;
#define W2_64(D, SM, WS, WZ) if ((e = ensure_smem((const void*)tc2_wf_seam2_f3_pt_kernel<64, 32, D, SM, WS, WZ, 2>, kS2_64, s, true)) != cudaSuccess) return (int)e
  W2_64(false, false, false, false); W2_64(true, false, false, false);
  W2_64(false, true,  true,  true);  W2_64(true, true,  true,  true);
  W2_64(false, true,  true,  false); W2_64(true, true,  true,  false);
  W2_64(false, true,  false, false); W2_64(true, true,  false, false);
#undef W2_64
#define W2_R0_256(D, SM, WS) if ((e = ensure_smem((const void*)tc2_wf_seam2_f3_pt_r0_bm64_256t_kernel<D, SM, WS>, kS2_64, s, true)) != cudaSuccess) return (int)e
  W2_R0_256(false, false, false); W2_R0_256(true, false, false);
  W2_R0_256(false, true,  true);  W2_R0_256(true, true,  true);
  W2_R0_256(false, true,  false); W2_R0_256(true, true,  false);
#undef W2_R0_256
#define W2_128(D, SM, WS, WZ) if ((e = ensure_smem((const void*)tc2_wf_seam2_f3_pt_kernel<128, 32, D, SM, WS, WZ, 1>, kS2_128, s, true)) != cudaSuccess) return (int)e
  W2_128(false, false, false, false); W2_128(true, false, false, false);
  W2_128(false, true,  true,  true);  W2_128(true, true,  true,  true);
  W2_128(false, true,  true,  false); W2_128(true, true,  true,  false);
#undef W2_128
  constexpr int kS2_R1_128 = (128 * 16 + 128 * 4 + 32 * 16) * 16 + 512;           // 49,664 B
  constexpr int kS3_128    = (128 * 16 + 128 * 4 + 32 * 16) * 16;                 // 49,152 B
#define W2_R1(D, SM, WS) if ((e = ensure_smem((const void*)tc2_wf_seam2_f3_pt_r1_bm128_kernel<D, SM, WS>, kS2_R1_128, s, true)) != cudaSuccess) return (int)e
  W2_R1(false, false, false); W2_R1(true, false, false);
  W2_R1(false, true,  true);  W2_R1(true, true,  true);
  W2_R1(false, true,  false); W2_R1(true, true,  false);
#undef W2_R1
  // S2 Chunked (v6 L > 256)
#define W2C_64_128(D, WO) if ((e = ensure_smem((const void*)tc2_wf_seam2_f3_pt_chunk_r0_bm64_128t_kernel<D, WO>, kS2_64, s, true)) != cudaSuccess) return (int)e
  W2C_64_128(false, false); W2C_64_128(true, false); W2C_64_128(false, true); W2C_64_128(true, true);
#undef W2C_64_128
#define W2C_64(D, WO) if ((e = ensure_smem((const void*)tc2_wf_seam2_f3_pt_chunk_r0_bm64_256t_kernel<D, WO>, kS2_64, s, true)) != cudaSuccess) return (int)e
  W2C_64(false, false); W2C_64(true, false); W2C_64(false, true); W2C_64(true, true);
#undef W2C_64
#define W2C_128(D, WO) if ((e = ensure_smem((const void*)tc2_wf_seam2_f3_pt_chunk_r0_bm128_kernel<D, WO>, kS2_128, s, true)) != cudaSuccess) return (int)e
  W2C_128(false, false); W2C_128(true, false); W2C_128(false, true); W2C_128(true, true);
#undef W2C_128
#define W2C_R1(D, SM, WS, WO) if ((e = ensure_smem((const void*)tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<D, SM, WS, WO>, kS2_R1_128, s, true)) != cudaSuccess) return (int)e
  W2C_R1(false, false, false, false); W2C_R1(true, false, false, false);
  W2C_R1(false, false, false, true);  W2C_R1(true, false, false, true);
  W2C_R1(false, true,  true,  true);  W2C_R1(true, true,  true,  true);
  W2C_R1(false, true,  true,  false); W2C_R1(true, true,  true,  false);
  W2C_R1(false, true,  false, true);  W2C_R1(true, true,  false, true);
  W2C_R1(false, true,  false, false); W2C_R1(true, true,  false, false);
#undef W2C_R1
  // Adapter-instantiated onchip & v6 kernels (> 48 KiB SMEM)
  if ((e = ensure_smem((const void*)tc2_wf_oc::tc2_ta_oc_kvb_fast_kernel<true, true>, tc2_wf_oc::kKvbFastSmem, s, true)) != cudaSuccess) return (int)e;
  if ((e = ensure_smem((const void*)tc2_wf_oc::tc2_ta_oc_kvb_fast_kernel<true, false>, tc2_wf_oc::kKvbFastSmem, s, true)) != cudaSuccess) return (int)e;
  if ((e = ensure_smem((const void*)tc2_wf_oc::tc2_ta_oc_kvb_fast_kernel<false, true>, tc2_wf_oc::kKvbFastSmem, s, true)) != cudaSuccess) return (int)e;
  if ((e = ensure_smem((const void*)tc2_wf_oc::tc2_ta_oc_kvb_fast_kernel<false, false>, tc2_wf_oc::kKvbFastSmem, s, true)) != cudaSuccess) return (int)e;
  using OcDqBm32 = tc2_wf_oc_core::DqOptCfg<32, 4, 2, 2, 4, true, false, false, false, true, true, false, true, true, 1>;
  using OcDq64A_00 = tc2_wf_oc_core::DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, false, false, 1>;
  using OcDq64A_10 = tc2_wf_oc_core::DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, false, 1>;
  using OcDq64A_11 = tc2_wf_oc_core::DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, true, 1>;
  using OcDq64N_00 = tc2_wf_oc_core::DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, false, false, 0>;
  using OcDq64N_10 = tc2_wf_oc_core::DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, false, 0>;
  using OcDq64N_11 = tc2_wf_oc_core::DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, true, 0>;
  using OcDkv64_00 = tc2_wf_oc_core::DkvOptCfg<64, 2, 4, true, false, false, false, false, 1>;
  using OcDkv64_10 = tc2_wf_oc_core::DkvOptCfg<64, 2, 4, true, false, false, true, false, 1>;
  using OcDkv64_11 = tc2_wf_oc_core::DkvOptCfg<64, 2, 4, true, false, false, true, true, 1>;
  using OcDkv32_00 = tc2_wf_oc_core::DkvOptCfg<32, 2, 7, true, false, true, false, false, 1>;
  using OcDkv32_11 = tc2_wf_oc_core::DkvOptCfg<32, 2, 7, true, false, true, true, true, 1>;
#define WOC_DQ(T) if ((e = ensure_smem((const void*)tc2_wf_oc_core::tc2_ta_oc_core_dq_kernel<T>, T::SMEM, s, true)) != cudaSuccess) return (int)e
  WOC_DQ(OcDqBm32); WOC_DQ(OcDq64A_00); WOC_DQ(OcDq64A_10); WOC_DQ(OcDq64A_11);
  WOC_DQ(OcDq64N_00); WOC_DQ(OcDq64N_10); WOC_DQ(OcDq64N_11);
#undef WOC_DQ
#define WOC_DKV(T) if ((e = ensure_smem((const void*)tc2_wf_oc_core::tc2_ta_oc_core_dkv_kernel<T>, T::SMEM, s, true)) != cudaSuccess) return (int)e
  WOC_DKV(OcDkv64_00); WOC_DKV(OcDkv64_10); WOC_DKV(OcDkv64_11);
  WOC_DKV(OcDkv32_00); WOC_DKV(OcDkv32_11);
#undef WOC_DKV
  if ((e = ensure_smem((const void*)tc2_wf_v6_sm120::v6_dq_chunk_kernel<true, false>, tc2_wf_v6_sm120::kDqSmem, s, true)) != cudaSuccess) return (int)e;
  if ((e = ensure_smem((const void*)tc2_wf_v6_sm120::v6_dq_chunk_kernel<true, true>, tc2_wf_v6_sm120::kDqSmem, s, true)) != cudaSuccess) return (int)e;
#define W3_128(AR, AD, D, WZ) if ((e = ensure_smem((const void*)tc2_wf_seam3_ptbwd_b3_bm128_kernel<AR, AD, D, WZ>, kS3_128, s, true)) != cudaSuccess) return (int)e
  W3_128(true, false, false, true);  W3_128(true, false, true,  true);
  W3_128(true, false, false, false); W3_128(true, false, true,  false);
  W3_128(true, true,  false, true);  W3_128(true, true,  true,  true);
#undef W3_128
#define W3(AR, AD, RQ, D, WZ) if ((e = ensure_smem((const void*)tc2_wf_seam3_ptbwd_b3_kernel<AR, AD, RQ, D, WZ>, kSeam3Smem, s, true)) != cudaSuccess) return (int)e
  W3(true, false, false, false, true);  W3(true, false, false, true,  true);
  W3(true, false, false, false, false); W3(true, false, false, true,  false);
  W3(true, false, true,  false, true);  W3(true, false, true,  true,  true);
  W3(true, false, true,  false, false); W3(true, false, true,  true,  false);
  W3(true, true,  false, false, true);  W3(true, true,  false, true,  true);
#undef W3
  (void)ok_smem;
  return 0;
}

// SEAM 1 C-ABI: TM_out K3 -> TM_in K1 (cfg: 0=auto, 1=BM64(2CTA/SM), 2=BM128(1CTA/SM))
TC2_EXPORT int tc2_w5_fuse_sm120_seam1_k3_k1(
    const void* mask, const void* x_tri, const void* z_0,
    const void* wo_out, const void* wg_out,
    const void* so_out, const void* eo_out, const void* sg_out, const void* eg_out,
    const void* sti_out, float eps_out_prev,
    const void* keep_u8, const void* kr_ptr,
    void* z_mid_out, void* stw_out_prev,
    const void* w1_in, const void* vs_in, const void* vb_in, float eps_in_next,
    void* stw_in_next, void* planes_in,
    int L, int Ls, int add_res, int cfg, void* stream_v) {
  using namespace tc2_w5_fuse_sm120;
  const bool rs64 = is_rs64_s1(L, Ls);
  if (L < 64 || L > 8192 || (!rs64 && ((L % 8) != 0 || Ls < L)) || Ls > 8192 || (Ls % 8) != 0) return -1;
  if (!x_tri || !z_0 || !wo_out || !wg_out || !so_out || !eo_out || !sg_out || !eg_out ||
      !sti_out || !w1_in || !vs_in || !vb_in || !planes_in) return -2;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return -3;
  if (!is_aligned(x_tri, 16) || !is_aligned(z_0, 16) || !is_aligned(z_mid_out, 16) ||
      !is_aligned(planes_in, 16) || !is_aligned(wo_out, 16) || !is_aligned(wg_out, 16) ||
      !is_aligned(w1_in, 16) || !is_aligned(sti_out, 8) || !is_aligned(stw_out_prev, 8) ||
      !is_aligned(stw_in_next, 8) || !is_aligned(so_out, 8) || !is_aligned(eo_out, 8) ||
      !is_aligned(sg_out, 8) || !is_aligned(eg_out, 8) || !is_aligned(vs_in, 8) ||
      !is_aligned(vb_in, 8) || !is_aligned(kr_ptr, 4) || !is_aligned(keep_u8, 2)) {
    return -4;
  }
  const bool has_drop = (keep_u8 != nullptr);
  const bool wz = (z_mid_out != nullptr);
  const bool ar = (add_res != 0);
  const int eff_cfg = (cfg == 0) ? 1 : cfg;
  if (eff_cfg != 1 && eff_cfg != 2) return -6;
  if (rs64 && eff_cfg != 1) return -6;
  if (!ar && wz) return -5;
  if (eff_cfg == 2 && !ar) return -5;
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Lsu = static_cast<uint64_t>(Ls);
  const uint64_t Tu = Lu * Lu;
  const uint64_t Tsu = rs64 ? (Lu * Lsu) : (Lsu * Lsu);
  const uint64_t z_b = Tu * static_cast<uint64_t>(kD) * 2ULL;
  const uint64_t tri_b = static_cast<uint64_t>(kD) * Tsu * 2ULL;
  const uint64_t pl_b = static_cast<uint64_t>(2 * kHs) * Tsu * 2ULL;
  const uint64_t st_b = Tu * 8ULL;
  const std::pair<const void*, uint64_t> ins[] = {
      {mask, Lu}, {x_tri, tri_b}, {z_0, z_b},
      {wo_out, 128ULL * 128ULL * 2ULL}, {wg_out, 128ULL * 128ULL * 2ULL},
      {so_out, 128ULL * 4ULL}, {eo_out, 128ULL * 4ULL},
      {sg_out, 128ULL * 4ULL}, {eg_out, 128ULL * 4ULL},
      {sti_out, st_b}, {keep_u8, Lu * 128ULL}, {kr_ptr, 4ULL},
      {w1_in, 512ULL * 128ULL * 2ULL}, {vs_in, 512ULL * 4ULL}, {vb_in, 512ULL * 4ULL},
  };
  const std::pair<const void*, uint64_t> outs[] = {
      {planes_in, pl_b}, {z_mid_out, z_b}, {stw_out_prev, st_b}, {stw_in_next, st_b},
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
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  Seam1Params p{};
  p.mask = static_cast<const uint8_t*>(mask);
  p.x_tri = static_cast<const bf*>(x_tri);
  p.z_0 = static_cast<const bf*>(z_0);
  p.wo_out = static_cast<const bf*>(wo_out);
  p.wg_out = static_cast<const bf*>(wg_out);
  p.so_out = static_cast<const float*>(so_out);
  p.eo_out = static_cast<const float*>(eo_out);
  p.sg_out = static_cast<const float*>(sg_out);
  p.eg_out = static_cast<const float*>(eg_out);
  p.sti_out = static_cast<const float2*>(sti_out);
  p.eps_out_prev = eps_out_prev;
  p.keep_u8 = static_cast<const uint8_t*>(keep_u8);
  p.kr_ptr = static_cast<const float*>(kr_ptr);
  p.z_mid_out = static_cast<bf*>(z_mid_out);
  p.stw_out_prev = static_cast<float2*>(stw_out_prev);
  p.w1_in = static_cast<const bf*>(w1_in);
  p.vs_in = static_cast<const float*>(vs_in);
  p.vb_in = static_cast<const float*>(vb_in);
  p.eps_in_next = eps_in_next;
  p.stw_in_next = static_cast<float2*>(stw_in_next);
  p.planes_in = static_cast<bf*>(planes_in);
  p.T = L * L;
  p.L = L;
  p.Ls = Ls;
  p.Ts = static_cast<size_t>(Tsu);
  p.fdL = FastDiv::make(rs64 ? Ls : L);
  { int dev_q = 0; cudaGetDevice(&dev_q); p.ef_writes = wf_use_ef_writes(Tsu, dev_q); }

  if (rs64) {
    const unsigned grid = static_cast<unsigned>((Tsu + 63ULL) / 64ULL);
    auto run_rs = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSeam1Bm64Smem, s);
      if (e != cudaSuccess) return (int)e;
      fn<<<grid, 256, kSeam1Bm64Smem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!ar && !wz) return has_drop ? run_rs(tc2_wf_seam1_rs_bm64_kernel<true, false, false, false>) : run_rs(tc2_wf_seam1_rs_bm64_kernel<false, false, false, false>);
    if (!wz)        return has_drop ? run_rs(tc2_wf_seam1_rs_bm64_kernel<true, true,  false, false>) : run_rs(tc2_wf_seam1_rs_bm64_kernel<false, true,  false, false>);
    return has_drop ? run_rs(tc2_wf_seam1_rs_bm64_kernel<true, true, true, false>) : run_rs(tc2_wf_seam1_rs_bm64_kernel<false, true, true, false>);
  }
  if (eff_cfg == 1) {
    const bool pad_tail = (L != Ls) || ((p.T % 64) != 0);
    const unsigned grid = static_cast<unsigned>((p.T + 63) / 64);
    auto run = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSeam1Bm64Smem, s);
      if (e != cudaSuccess) return (int)e;
      if (L < Ls) {
        cudaError_t ze = zero_plane_tail(static_cast<bf*>(planes_in), 2 * kHs, L, Ls, s);
        if (ze != cudaSuccess) return (int)ze;
      }
      fn<<<grid, 256, kSeam1Bm64Smem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!ar && !wz) {
      if (!has_drop) return pad_tail ? run(tc2_wf_seam1_k3_k1_bm64_kernel<false, false, false, true>) : run(tc2_wf_seam1_k3_k1_bm64_kernel<false, false, false, false>);
      return pad_tail ? run(tc2_wf_seam1_k3_k1_bm64_kernel<true, false, false, true>) : run(tc2_wf_seam1_k3_k1_bm64_kernel<true, false, false, false>);
    }
    if (!wz) {
      if (!has_drop) return pad_tail ? run(tc2_wf_seam1_k3_k1_bm64_kernel<false, true, false, true>) : run(tc2_wf_seam1_k3_k1_bm64_kernel<false, true, false, false>);
      return pad_tail ? run(tc2_wf_seam1_k3_k1_bm64_kernel<true, true, false, true>) : run(tc2_wf_seam1_k3_k1_bm64_kernel<true, true, false, false>);
    }
    if (!has_drop) return pad_tail ? run(tc2_wf_seam1_k3_k1_bm64_kernel<false, true, true, true>) : run(tc2_wf_seam1_k3_k1_bm64_kernel<false, true, true, false>);
    return pad_tail ? run(tc2_wf_seam1_k3_k1_bm64_kernel<true, true, true, true>) : run(tc2_wf_seam1_k3_k1_bm64_kernel<true, true, true, false>);
  } else if (eff_cfg == 2) {
    const bool pad_tail = (L != Ls) || ((p.T % 128) != 0);
    const unsigned grid = static_cast<unsigned>((p.T + 127) / 128);
    auto run = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSeam1Bm128Smem, s);
      if (e != cudaSuccess) return (int)e;
      if (L < Ls) {
        cudaError_t ze = zero_plane_tail(static_cast<bf*>(planes_in), 2 * kHs, L, Ls, s);
        if (ze != cudaSuccess) return (int)ze;
      }
      fn<<<grid, 256, kSeam1Bm128Smem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!wz) {
      if (!has_drop) return pad_tail ? run(tc2_wf_seam1_k3_k1_bm128_kernel<false, true, false, true>) : run(tc2_wf_seam1_k3_k1_bm128_kernel<false, true, false, false>);
      return pad_tail ? run(tc2_wf_seam1_k3_k1_bm128_kernel<true, true, false, true>) : run(tc2_wf_seam1_k3_k1_bm128_kernel<true, true, false, false>);
    }
    if (!has_drop) return pad_tail ? run(tc2_wf_seam1_k3_k1_bm128_kernel<false, true, true, true>) : run(tc2_wf_seam1_k3_k1_bm128_kernel<false, true, true, false>);
    return pad_tail ? run(tc2_wf_seam1_k3_k1_bm128_kernel<true, true, true, true>) : run(tc2_wf_seam1_k3_k1_bm128_kernel<true, true, true, false>);
  }
  return -6;
}

// =============================================================================
// W10C-BW-SEAM1BWD C-ABI: TM_in B7_alg -> TM_out B1 (cached / recomp_g / nops)
//   ps_out_cache != nullptr && gs_out_cache != nullptr -> B1_MODE 2 (cached)
//   ps_out_cache != nullptr && gs_out_cache == nullptr -> B1_MODE 1 (recomp gs)
//   ps_out_cache == nullptr && gs_out_cache == nullptr -> B1_MODE 0 (full nops)
//   rs64: -1=auto (matches is_rs64_s1 / BC2_CUDA_TM_ROWSPAN64 / BC2_CUDA_TM_B7_ALG),
//          0=compact-pair (T=L*L) + square/padded-plane (Ts=Ls*Ls) [physically padded
//            eff_T=Lp*Lp tapes from trimul_k1k3b_fwd(do_pad=true) must pass L=Ls=Lp with
//            mask[orig_L..Lp-1]=0],
//          1=RowSpan64 (T=L*L, Ts=L*Ls).
// =============================================================================
TC2_EXPORT int tc2_w5_fuse_sm120_seam1_bwd_enabled(void) {
  return tc2_w5_fuse_sm120::env_seam1_bwd_enabled_wf() ? 1 : 0;
}

TC2_EXPORT int tc2_w5_fuse_sm120_seam1_bwd_warmup(void* stream_v) {
  using namespace tc2_w5_fuse_sm120;
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  cudaError_t e = cudaSuccess;
#define W1B(M, RS, PT, PF) if ((e = ensure_smem((const void*)tc2_wf_seam1_bwd_b7alg_b1_kernel<M, RS, PT, PF>, kSeam1BwdSmem, s, true)) != cudaSuccess) return (int)e
  W1B(0, false, false, false); W1B(0, false, false, true);
  W1B(0, false, true,  false); W1B(0, false, true,  true);
  W1B(0, true,  false, false); W1B(0, true,  false, true);
  W1B(1, false, false, false); W1B(1, false, false, true);
  W1B(1, false, true,  false); W1B(1, false, true,  true);
  W1B(1, true,  false, false); W1B(1, true,  false, true);
  W1B(2, false, false, false); W1B(2, false, false, true);
  W1B(2, false, true,  false); W1B(2, false, true,  true);
  W1B(2, true,  false, false); W1B(2, true,  false, true);
#undef W1B
  return 0;
}

TC2_EXPORT int tc2_w5_fuse_sm120_seam1_bwd_b7alg_b1(
    const void* mask,
    const void* z2_in, const void* dxn_g_in,
    const void* planes_in, const void* dplanes_in, const void* dy_in,
    const void* w1_in, const void* vs_in, const void* vb_in, const void* wdx_in,
    const void* st_in_i, const void* gi_in,
    const void* z1_in, const void* tri_out,
    const void* ps_out_cache, const void* gs_out_cache,
    const void* wo3_o, const void* so_o, const void* eo_o,
    const void* wg3_o, const void* sg_o, const void* eg_o,
    const void* st_in_o, const void* st_out_o,
    const void* spx_o, const void* eo2_o,
    const void* wo_t_o, const void* wgo_raw_o, const void* go_o,
    const void* keep0_u8, const void* kr_ptr,
    void* dz_mid_out, void* dt_out, void* dxg_out,
    int L, int Ls, int add_res, int preserve_fp32_res, int rs64, void* stream_v) {
  using namespace tc2_w5_fuse_sm120;
  if (L < 64 || L > 8192 || Ls < ((L + 7) & ~7) || Ls > 8192 || (Ls % 8) != 0) return -1;
  if (rs64 < -1 || rs64 > 1) return -1;
  const bool use_rs = (rs64 < 0) ? is_rs64_s1(L, Ls) : (rs64 != 0);
  if (use_rs && ((L % 8) == 0 || Ls != ((L + 7) & ~7))) return -1;
  if (!use_rs && ((L % 8) != 0 && Ls == L)) return -1;
  if (!z2_in || !dxn_g_in || !planes_in || !dplanes_in || !w1_in || !vs_in || !vb_in || !wdx_in ||
      !st_in_i || !gi_in || !tri_out || !st_out_o || !spx_o || !eo2_o || !wo_t_o || !wgo_raw_o || !go_o ||
      !dt_out || !dxg_out) return -2;
  if (add_res && !dy_in) return -2;
  if (ps_out_cache == nullptr && gs_out_cache != nullptr) return -3;
  const int b1_mode = (ps_out_cache == nullptr) ? 0 : ((gs_out_cache == nullptr) ? 1 : 2);
  if (b1_mode <= 1 && (!z1_in || !wg3_o || !sg_o || !eg_o || !st_in_o)) return -2;
  if (b1_mode == 0 && (!wo3_o || !so_o || !eo_o)) return -2;
  if ((keep0_u8 == nullptr) != (kr_ptr == nullptr)) return -3;
  if (!is_aligned(z2_in, 16) || !is_aligned(dxn_g_in, 16) || !is_aligned(planes_in, 16) ||
      !is_aligned(dplanes_in, 16) || !is_aligned(dy_in, 16) || !is_aligned(w1_in, 16) ||
      !is_aligned(vs_in, 16) || !is_aligned(vb_in, 16) || !is_aligned(wdx_in, 16) ||
      !is_aligned(st_in_i, 8) || !is_aligned(gi_in, 8) || !is_aligned(z1_in, 16) ||
      !is_aligned(tri_out, 16) || !is_aligned(ps_out_cache, 16) || !is_aligned(gs_out_cache, 16) ||
      !is_aligned(wo3_o, 16) || !is_aligned(so_o, 8) || !is_aligned(eo_o, 8) ||
      !is_aligned(wg3_o, 16) || !is_aligned(sg_o, 8) || !is_aligned(eg_o, 8) ||
      !is_aligned(st_in_o, 8) || !is_aligned(st_out_o, 8) ||
      !is_aligned(spx_o, 16) || !is_aligned(eo2_o, 16) ||
      !is_aligned(wo_t_o, 16) || !is_aligned(wgo_raw_o, 16) || !is_aligned(go_o, 4) ||
      !is_aligned(dz_mid_out, 16) || !is_aligned(dt_out, 16) || !is_aligned(dxg_out, 16) ||
      !is_aligned(kr_ptr, 4) || !is_aligned(keep0_u8, 8)) {
    return -4;
  }
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Lsu = static_cast<uint64_t>(Ls);
  const uint64_t Tu = Lu * Lu;
  const uint64_t Tsu = use_rs ? (Lu * Lsu) : (Lsu * Lsu);
  const uint64_t z_b = Tu * static_cast<uint64_t>(kD) * 2ULL;
  const uint64_t tri_b = static_cast<uint64_t>(kD) * Tsu * 2ULL;
  const uint64_t pl_b = static_cast<uint64_t>(2 * kHs) * Tsu * 2ULL;
  const uint64_t st_b = Tu * 8ULL;
  const std::pair<const void*, uint64_t> ins[] = {
      {mask, Lu}, {z2_in, z_b}, {dxn_g_in, z_b}, {planes_in, pl_b}, {dplanes_in, pl_b},
      {dy_in, add_res ? z_b : 0ULL}, {w1_in, 512ULL * 128ULL * 2ULL}, {vs_in, 512ULL * 4ULL},
      {vb_in, 512ULL * 4ULL}, {wdx_in, 512ULL * 128ULL * 2ULL}, {st_in_i, st_b}, {gi_in, 128ULL * 4ULL},
      {z1_in, (b1_mode <= 1) ? z_b : 0ULL}, {tri_out, tri_b},
      {ps_out_cache, (b1_mode >= 1) ? z_b : 0ULL}, {gs_out_cache, (b1_mode == 2) ? z_b : 0ULL},
      {wo3_o, (b1_mode == 0) ? 128ULL * 128ULL * 2ULL : 0ULL},
      {so_o, (b1_mode == 0) ? 128ULL * 4ULL : 0ULL}, {eo_o, (b1_mode == 0) ? 128ULL * 4ULL : 0ULL},
      {wg3_o, (b1_mode <= 1) ? 128ULL * 128ULL * 2ULL : 0ULL},
      {sg_o, (b1_mode <= 1) ? 128ULL * 4ULL : 0ULL}, {eg_o, (b1_mode <= 1) ? 128ULL * 4ULL : 0ULL},
      {st_in_o, (b1_mode <= 1) ? st_b : 0ULL}, {st_out_o, st_b},
      {spx_o, 128ULL * 4ULL}, {eo2_o, 128ULL * 4ULL},
      {wo_t_o, 128ULL * 128ULL * 2ULL}, {wgo_raw_o, 128ULL * 128ULL * 2ULL}, {go_o, 128ULL * 4ULL},
      {keep0_u8, Lu * 128ULL}, {kr_ptr, 4ULL},
  };
  const std::pair<const void*, uint64_t> outs[] = {
      {dz_mid_out, z_b}, {dt_out, tri_b}, {dxg_out, z_b},
  };
  for (int i = 0; i < 3; ++i) {
    if (!outs[i].first) continue;
    for (const auto& kv : ins) {
      if (ranges_overlap(outs[i].first, outs[i].second, kv.first, kv.second)) return -7;
    }
    for (int j = i + 1; j < 3; ++j) {
      if (ranges_overlap(outs[i].first, outs[i].second, outs[j].first, outs[j].second)) return -7;
    }
  }
  Seam1BwdParams p{};
  p.mask = static_cast<const uint8_t*>(mask);
  p.z2_in = static_cast<const bf*>(z2_in);
  p.dxn_g_in = static_cast<const bf*>(dxn_g_in);
  p.planes_in = static_cast<const bf*>(planes_in);
  p.dplanes_in = static_cast<const bf*>(dplanes_in);
  p.dy_in = static_cast<const bf*>(dy_in);
  p.w1_in = static_cast<const bf*>(w1_in);
  p.vs_in = static_cast<const float*>(vs_in);
  p.vb_in = static_cast<const float*>(vb_in);
  p.wdx_in = static_cast<const bf*>(wdx_in);
  p.st_in_i = static_cast<const float2*>(st_in_i);
  p.gi_in = static_cast<const float*>(gi_in);
  p.z1_in = static_cast<const bf*>(z1_in);
  p.tri_out = static_cast<const bf*>(tri_out);
  p.ps_out_cache = static_cast<const bf*>(ps_out_cache);
  p.gs_out_cache = static_cast<const bf*>(gs_out_cache);
  p.wo3_o = static_cast<const bf*>(wo3_o);
  p.so_o = static_cast<const float*>(so_o);
  p.eo_o = static_cast<const float*>(eo_o);
  p.wg3_o = static_cast<const bf*>(wg3_o);
  p.sg_o = static_cast<const float*>(sg_o);
  p.eg_o = static_cast<const float*>(eg_o);
  p.st_in_o = static_cast<const float2*>(st_in_o);
  p.st_out_o = static_cast<const float2*>(st_out_o);
  p.spx_o = static_cast<const float*>(spx_o);
  p.eo2_o = static_cast<const float*>(eo2_o);
  p.wo_t_o = static_cast<const bf*>(wo_t_o);
  p.wgo_raw_o = static_cast<const bf*>(wgo_raw_o);
  p.go_o = static_cast<const float*>(go_o);
  p.keep0_u8 = static_cast<const uint8_t*>(keep0_u8);
  p.kr_ptr = static_cast<const float*>(kr_ptr);
  p.dz_mid_out = static_cast<bf*>(dz_mid_out);
  p.dt_out = static_cast<bf*>(dt_out);
  p.dxg_out = static_cast<bf*>(dxg_out);
  p.T = static_cast<int>(Tu);
  p.L = L;
  p.Ls = Ls;
  p.add_res = add_res ? 1 : 0;
  p.Ts = static_cast<size_t>(Tsu);
  p.fdL = FastDiv::make(use_rs ? Ls : L);
  { int dev_q = 0; cudaGetDevice(&dev_q); p.ef_writes = wf_use_ef_writes(Tsu, dev_q); }

  const uint64_t grid_t = use_rs ? Tsu : Tu;
  const unsigned grid = static_cast<unsigned>((grid_t + 63ULL) / 64ULL);
  const bool pad_tail = !use_rs && ((L != Ls) || ((Tu % 64ULL) != 0ULL));
  const bool pf = (preserve_fp32_res != 0);
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  auto run = [&](auto fn) -> int {
    cudaError_t e = ensure_smem((const void*)fn, kSeam1BwdSmem, s);
    if (e != cudaSuccess) return (int)e;
    if (!use_rs && L < Ls) {
      cudaError_t ze = zero_plane_tail(static_cast<bf*>(dt_out), kHs, L, Ls, s);
      if (ze != cudaSuccess) return (int)ze;
    }
    fn<<<grid, 256, kSeam1BwdSmem, s>>>(p);
    return (int)cudaGetLastError();
  };
  if (b1_mode == 2) {
    if (use_rs)   return pf ? run(tc2_wf_seam1_bwd_b7alg_b1_kernel<2, true, false, true>)  : run(tc2_wf_seam1_bwd_b7alg_b1_kernel<2, true, false, false>);
    if (pad_tail) return pf ? run(tc2_wf_seam1_bwd_b7alg_b1_kernel<2, false, true, true>)  : run(tc2_wf_seam1_bwd_b7alg_b1_kernel<2, false, true, false>);
    return pf ? run(tc2_wf_seam1_bwd_b7alg_b1_kernel<2, false, false, true>) : run(tc2_wf_seam1_bwd_b7alg_b1_kernel<2, false, false, false>);
  } else if (b1_mode == 1) {
    if (use_rs)   return pf ? run(tc2_wf_seam1_bwd_b7alg_b1_kernel<1, true, false, true>)  : run(tc2_wf_seam1_bwd_b7alg_b1_kernel<1, true, false, false>);
    if (pad_tail) return pf ? run(tc2_wf_seam1_bwd_b7alg_b1_kernel<1, false, true, true>)  : run(tc2_wf_seam1_bwd_b7alg_b1_kernel<1, false, true, false>);
    return pf ? run(tc2_wf_seam1_bwd_b7alg_b1_kernel<1, false, false, true>) : run(tc2_wf_seam1_bwd_b7alg_b1_kernel<1, false, false, false>);
  } else {
    if (use_rs)   return pf ? run(tc2_wf_seam1_bwd_b7alg_b1_kernel<0, true, false, true>)  : run(tc2_wf_seam1_bwd_b7alg_b1_kernel<0, true, false, false>);
    if (pad_tail) return pf ? run(tc2_wf_seam1_bwd_b7alg_b1_kernel<0, false, true, true>)  : run(tc2_wf_seam1_bwd_b7alg_b1_kernel<0, false, true, false>);
    return pf ? run(tc2_wf_seam1_bwd_b7alg_b1_kernel<0, false, false, true>) : run(tc2_wf_seam1_bwd_b7alg_b1_kernel<0, false, false, false>);
  }
}

// SEAM 1 rec1 C-ABI: TM_out K3 -> TM_in K1 with ps/gs tape emit (cfg: 0=auto, 1=BM64, 2=BM128).
// z_mid_out may be nullptr in selective backward replay when z2 already resides on tape.
TC2_EXPORT int tc2_w5_fuse_sm120_seam1_k3_k1_r1(
    const void* mask, const void* x_tri, const void* z_0,
    const void* wo_out, const void* wg_out,
    const void* so_out, const void* eo_out, const void* sg_out, const void* eg_out,
    const void* sti_out, float eps_out_prev,
    const void* keep_u8, const void* kr_ptr,
    void* z_mid_out, void* stw_out_prev, void* ps_out_prev, void* gs_out_prev,
    const void* w1_in, const void* vs_in, const void* vb_in, float eps_in_next,
    void* stw_in_next, void* planes_in,
    int L, int Ls, int add_res, int cfg, void* stream_v) {
  using namespace tc2_w5_fuse_sm120;
  const bool rs64 = is_rs64_s1(L, Ls);
  if (L < 64 || L > 8192 || (!rs64 && ((L % 8) != 0 || Ls < L)) || Ls > 8192 || (Ls % 8) != 0) return -1;
  if (!x_tri || !z_0 || !wo_out || !wg_out || !so_out || !eo_out || !sg_out || !eg_out ||
      !sti_out || !w1_in || !vs_in || !vb_in || !planes_in || !ps_out_prev) return -2;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return -3;
  if (!is_aligned(x_tri, 16) || !is_aligned(z_0, 16) || !is_aligned(z_mid_out, 16) ||
      !is_aligned(ps_out_prev, 16) || !is_aligned(gs_out_prev, 16) ||
      !is_aligned(planes_in, 16) || !is_aligned(wo_out, 16) || !is_aligned(wg_out, 16) ||
      !is_aligned(w1_in, 16) || !is_aligned(sti_out, 8) || !is_aligned(stw_out_prev, 8) ||
      !is_aligned(stw_in_next, 8) || !is_aligned(so_out, 8) || !is_aligned(eo_out, 8) ||
      !is_aligned(sg_out, 8) || !is_aligned(eg_out, 8) || !is_aligned(vs_in, 8) ||
      !is_aligned(vb_in, 8) || !is_aligned(kr_ptr, 4) || !is_aligned(keep_u8, 2)) {
    return -4;
  }
  const bool has_drop = (keep_u8 != nullptr);
  const bool wz = (z_mid_out != nullptr);
  const bool ar = (add_res != 0);
  const int eff_cfg = (cfg == 0) ? 1 : cfg;
  if (eff_cfg != 1 && eff_cfg != 2) return -6;
  if (rs64 && eff_cfg != 1) return -6;
  if (!ar) return -5;
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Lsu = static_cast<uint64_t>(Ls);
  const uint64_t Tu = Lu * Lu;
  const uint64_t Tsu = rs64 ? (Lu * Lsu) : (Lsu * Lsu);
  const uint64_t z_b = Tu * static_cast<uint64_t>(kD) * 2ULL;
  const uint64_t tri_b = static_cast<uint64_t>(kD) * Tsu * 2ULL;
  const uint64_t pl_b = static_cast<uint64_t>(2 * kHs) * Tsu * 2ULL;
  const uint64_t st_b = Tu * 8ULL;
  const std::pair<const void*, uint64_t> ins[] = {
      {mask, Lu}, {x_tri, tri_b}, {z_0, z_b},
      {wo_out, 128ULL * 128ULL * 2ULL}, {wg_out, 128ULL * 128ULL * 2ULL},
      {so_out, 128ULL * 4ULL}, {eo_out, 128ULL * 4ULL},
      {sg_out, 128ULL * 4ULL}, {eg_out, 128ULL * 4ULL},
      {sti_out, st_b}, {keep_u8, Lu * 128ULL}, {kr_ptr, 4ULL},
      {w1_in, 512ULL * 128ULL * 2ULL}, {vs_in, 512ULL * 4ULL}, {vb_in, 512ULL * 4ULL},
  };
  const std::pair<const void*, uint64_t> outs[] = {
      {planes_in, pl_b}, {z_mid_out, z_b}, {stw_out_prev, st_b},
      {ps_out_prev, z_b}, {gs_out_prev, z_b}, {stw_in_next, st_b},
  };
  for (int i = 0; i < 6; ++i) {
    if (!outs[i].first) continue;
    for (const auto& kv : ins) {
      if (ranges_overlap(outs[i].first, outs[i].second, kv.first, kv.second)) return -7;
    }
    for (int j = i + 1; j < 6; ++j) {
      if (ranges_overlap(outs[i].first, outs[i].second, outs[j].first, outs[j].second)) return -7;
    }
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  Seam1Params p{};
  p.mask = static_cast<const uint8_t*>(mask);
  p.x_tri = static_cast<const bf*>(x_tri);
  p.z_0 = static_cast<const bf*>(z_0);
  p.wo_out = static_cast<const bf*>(wo_out);
  p.wg_out = static_cast<const bf*>(wg_out);
  p.so_out = static_cast<const float*>(so_out);
  p.eo_out = static_cast<const float*>(eo_out);
  p.sg_out = static_cast<const float*>(sg_out);
  p.eg_out = static_cast<const float*>(eg_out);
  p.sti_out = static_cast<const float2*>(sti_out);
  p.eps_out_prev = eps_out_prev;
  p.keep_u8 = static_cast<const uint8_t*>(keep_u8);
  p.kr_ptr = static_cast<const float*>(kr_ptr);
  p.z_mid_out = static_cast<bf*>(z_mid_out);
  p.stw_out_prev = static_cast<float2*>(stw_out_prev);
  p.ps_out_prev = static_cast<bf*>(ps_out_prev);
  p.gs_out_prev = static_cast<bf*>(gs_out_prev);
  p.w1_in = static_cast<const bf*>(w1_in);
  p.vs_in = static_cast<const float*>(vs_in);
  p.vb_in = static_cast<const float*>(vb_in);
  p.eps_in_next = eps_in_next;
  p.stw_in_next = static_cast<float2*>(stw_in_next);
  p.planes_in = static_cast<bf*>(planes_in);
  p.T = L * L;
  p.L = L;
  p.Ls = Ls;
  p.Ts = static_cast<size_t>(Tsu);
  p.fdL = FastDiv::make(rs64 ? Ls : L);
  { int dev_q = 0; cudaGetDevice(&dev_q); p.ef_writes = wf_use_ef_writes(Tsu, dev_q); }

  if (rs64) {
    const unsigned grid = static_cast<unsigned>((Tsu + 63ULL) / 64ULL);
    auto run_rs = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSeam1Bm64Smem, s);
      if (e != cudaSuccess) return (int)e;
      fn<<<grid, 256, kSeam1Bm64Smem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!wz) return has_drop ? run_rs(tc2_wf_seam1_rs_bm64_kernel<true, true, false, true>) : run_rs(tc2_wf_seam1_rs_bm64_kernel<false, true, false, true>);
    return has_drop ? run_rs(tc2_wf_seam1_rs_bm64_kernel<true, true, true, true>) : run_rs(tc2_wf_seam1_rs_bm64_kernel<false, true, true, true>);
  }
  if (eff_cfg == 1) {
    const bool pad_tail = (L != Ls) || ((p.T % 64) != 0);
    const unsigned grid = static_cast<unsigned>((p.T + 63) / 64);
    auto run = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSeam1Bm64Smem, s);
      if (e != cudaSuccess) return (int)e;
      if (L < Ls) {
        cudaError_t ze = zero_plane_tail(static_cast<bf*>(planes_in), 2 * kHs, L, Ls, s);
        if (ze != cudaSuccess) return (int)ze;
      }
      fn<<<grid, 256, kSeam1Bm64Smem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!wz) {
      if (!has_drop) return pad_tail ? run(tc2_wf_seam1_k3_k1_bm64_kernel<false, true, false, true, true>) : run(tc2_wf_seam1_k3_k1_bm64_kernel<false, true, false, false, true>);
      return pad_tail ? run(tc2_wf_seam1_k3_k1_bm64_kernel<true, true, false, true, true>) : run(tc2_wf_seam1_k3_k1_bm64_kernel<true, true, false, false, true>);
    }
    if (!has_drop) return pad_tail ? run(tc2_wf_seam1_k3_k1_bm64_kernel<false, true, true, true, true>) : run(tc2_wf_seam1_k3_k1_bm64_kernel<false, true, true, false, true>);
    return pad_tail ? run(tc2_wf_seam1_k3_k1_bm64_kernel<true, true, true, true, true>) : run(tc2_wf_seam1_k3_k1_bm64_kernel<true, true, true, false, true>);
  } else {
    const bool pad_tail = (L != Ls) || ((p.T % 128) != 0);
    const unsigned grid = static_cast<unsigned>((p.T + 127) / 128);
    auto run = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSeam1Bm128Smem, s);
      if (e != cudaSuccess) return (int)e;
      if (L < Ls) {
        cudaError_t ze = zero_plane_tail(static_cast<bf*>(planes_in), 2 * kHs, L, Ls, s);
        if (ze != cudaSuccess) return (int)ze;
      }
      fn<<<grid, 256, kSeam1Bm128Smem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!wz) {
      if (!has_drop) return pad_tail ? run(tc2_wf_seam1_k3_k1_bm128_kernel<false, true, false, true, true>) : run(tc2_wf_seam1_k3_k1_bm128_kernel<false, true, false, false, true>);
      return pad_tail ? run(tc2_wf_seam1_k3_k1_bm128_kernel<true, true, false, true, true>) : run(tc2_wf_seam1_k3_k1_bm128_kernel<true, true, false, false, true>);
    }
    if (!has_drop) return pad_tail ? run(tc2_wf_seam1_k3_k1_bm128_kernel<false, true, true, true, true>) : run(tc2_wf_seam1_k3_k1_bm128_kernel<false, true, true, false, true>);
    return pad_tail ? run(tc2_wf_seam1_k3_k1_bm128_kernel<true, true, true, true, true>) : run(tc2_wf_seam1_k3_k1_bm128_kernel<true, true, true, false, true>);
  }
}

// SEAM 2 C-ABI: TA_end F3 -> PairTransition (cfg: 0=auto, 1=BM64-128t, 2=BM128-1CTA, 3=v2, 4=r0-BM64-256t)
TC2_EXPORT int tc2_w5_fuse_sm120_seam2_f3_pt(
    const void* o, const void* g, const void* wo, const void* bo_bf16,
    const void* res, const void* seq_mask, const void* keep_u8, const void* kr_ptr,
    void* z_ta_out,
    const void* ln_scale, const void* ln_offset,
    const void* w1, const void* b1, const void* w2, const void* b2,
    void* z_out, void* relu_mask_u32, void* tape_ln_stats_out,
    int L, int transposed, float eps, int cfg, void* stream_v) {
  using namespace tc2_w5_fuse_sm120;
  if (L < 64 || L > 8192 || (L % 8) != 0) return -1;
  if (!o || !g || !wo || !ln_scale || !ln_offset || !w1 || !b1 || !w2 || !b2 || !z_out) return -2;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return -3;
  if (!is_aligned(o, 16) || !is_aligned(g, 16) || !is_aligned(wo, 16) || !is_aligned(res, 16) ||
      !is_aligned(z_ta_out, 16) || !is_aligned(z_out, 16) || !is_aligned(w1, 16) || !is_aligned(w2, 16) ||
      !is_aligned(ln_scale, 16) || !is_aligned(ln_offset, 16) ||
      !is_aligned(b1, 8) || !is_aligned(b2, 8) || !is_aligned(tape_ln_stats_out, 8) ||
      !is_aligned(keep_u8, 8) || !is_aligned(relu_mask_u32, 4) || !is_aligned(kr_ptr, 4) ||
      !is_aligned(bo_bf16, 2)) {
    return -4;
  }
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Tu = Lu * Lu;
  const uint64_t z_b = Tu * static_cast<uint64_t>(kD) * 2ULL;
  const uint64_t rm_b = Tu * 64ULL;
  const uint64_t st_b = Tu * 8ULL;
  const std::pair<const void*, uint64_t> ins[] = {
      {o, z_b}, {g, z_b}, {wo, 128ULL * 128ULL * 2ULL}, {bo_bf16, 128ULL * 2ULL},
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
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  Seam2Params p{};
  p.o = static_cast<const bf*>(o);
  p.g = static_cast<const bf*>(g);
  p.wo = static_cast<const bf*>(wo);
  p.bo_bf16 = static_cast<const bf*>(bo_bf16);
  p.res = static_cast<const bf*>(res);
  p.seq_mask = static_cast<const uint8_t*>(seq_mask);
  p.keep_u8 = static_cast<const uint8_t*>(keep_u8);
  p.kr_ptr = static_cast<const float*>(kr_ptr);
  p.z_ta_out = static_cast<bf*>(z_ta_out);
  p.ln_scale = static_cast<const float*>(ln_scale);
  p.ln_offset = static_cast<const float*>(ln_offset);
  p.w1 = static_cast<const bf*>(w1);
  p.b1 = static_cast<const float*>(b1);
  p.w2 = static_cast<const bf*>(w2);
  p.b2 = static_cast<const float*>(b2);
  p.z_out = static_cast<bf*>(z_out);
  p.relu_mask_u32 = static_cast<uint32_t*>(relu_mask_u32);
  p.tape_ln_stats_out = static_cast<float*>(tape_ln_stats_out);
  p.T = static_cast<int64_t>(L) * static_cast<int64_t>(L);
  p.L = L;
  p.transposed = transposed ? 1 : 0;
  p.eps = eps;
  p.fdL = FastDiv::make(L);

  const bool dr = (keep_u8 != nullptr);
  const bool sm = (relu_mask_u32 != nullptr);
  const bool ws = (tape_ln_stats_out != nullptr);
  const bool wz = (z_ta_out != nullptr);
  // Measured RTX 5090 routing: rec1 (wz) picks v2 BM128 for L<=208 or L>=512, v1 BM64 for 208<L<512;
  // rec0 (!wz) always picks v1 BM64 (zero Z_ta HBM read/write).
  const int eff_cfg = (cfg == 0) ? ((wz && (L <= 208 || L >= 512)) ? 3 : 1) : cfg;

  if (eff_cfg == 1) {
    constexpr int kSmem = (64 * 16 + 64 * 16 + 128 * 4 + 32 * 16) * 16 + 512;
    const unsigned grid = static_cast<unsigned>((p.T + 63) / 64);
    auto run = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSmem, s);
      if (e != cudaSuccess) return (int)e;
      fn<<<grid, 128, kSmem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!sm && !ws && !wz) return dr ? run(tc2_wf_seam2_f3_pt_kernel<64, 32, true, false, false, false, 2>)
                                     : run(tc2_wf_seam2_f3_pt_kernel<64, 32, false, false, false, false, 2>);
    if (sm && ws && wz)    return dr ? run(tc2_wf_seam2_f3_pt_kernel<64, 32, true, true, true, true, 2>)
                                     : run(tc2_wf_seam2_f3_pt_kernel<64, 32, false, true, true, true, 2>);
    if (sm && ws && !wz)   return dr ? run(tc2_wf_seam2_f3_pt_kernel<64, 32, true, true, true, false, 2>)
                                     : run(tc2_wf_seam2_f3_pt_kernel<64, 32, false, true, true, false, 2>);
    if (sm && !ws && !wz)  return dr ? run(tc2_wf_seam2_f3_pt_kernel<64, 32, true, true, false, false, 2>)
                                     : run(tc2_wf_seam2_f3_pt_kernel<64, 32, false, true, false, false, 2>);
    return -5;
  } else if (eff_cfg == 2) {
    constexpr int kSmem = (128 * 16 + 128 * 16 + 128 * 4 + 32 * 16) * 16 + 512;
    const unsigned grid = static_cast<unsigned>((p.T + 127) / 128);
    auto run = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSmem, s);
      if (e != cudaSuccess) return (int)e;
      fn<<<grid, 256, kSmem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!sm && !ws && !wz) return dr ? run(tc2_wf_seam2_f3_pt_kernel<128, 32, true, false, false, false, 1>)
                                     : run(tc2_wf_seam2_f3_pt_kernel<128, 32, false, false, false, false, 1>);
    if (sm && ws && wz)    return dr ? run(tc2_wf_seam2_f3_pt_kernel<128, 32, true, true, true, true, 1>)
                                     : run(tc2_wf_seam2_f3_pt_kernel<128, 32, false, true, true, true, 1>);
    if (sm && ws && !wz)   return dr ? run(tc2_wf_seam2_f3_pt_kernel<128, 32, true, true, true, false, 1>)
                                     : run(tc2_wf_seam2_f3_pt_kernel<128, 32, false, true, true, false, 1>);
    return -5;
  } else if (eff_cfg == 3) {
    // v2 fast path: rec1 (wz) -> BM128 256t (2 CTAs/SM, half L2 weight traffic!); rec0 (!wz) -> v1 BM64 128t (zero Z_ta HBM!).
    if (!wz) {
      constexpr int kSmem = (64 * 16 + 64 * 16 + 128 * 4 + 32 * 16) * 16 + 512;
      const unsigned grid = static_cast<unsigned>((p.T + 63) / 64);
      auto run = [&](auto fn) -> int {
        cudaError_t e = ensure_smem((const void*)fn, kSmem, s);
        if (e != cudaSuccess) return (int)e;
        fn<<<grid, 128, kSmem, s>>>(p);
        return (int)cudaGetLastError();
      };
      if (!sm && !ws) return dr ? run(tc2_wf_seam2_f3_pt_kernel<64, 32, true, false, false, false, 2>)
                                : run(tc2_wf_seam2_f3_pt_kernel<64, 32, false, false, false, false, 2>);
      if (sm && ws)   return dr ? run(tc2_wf_seam2_f3_pt_kernel<64, 32, true, true, true, false, 2>)
                                : run(tc2_wf_seam2_f3_pt_kernel<64, 32, false, true, true, false, 2>);
      if (sm && !ws)  return dr ? run(tc2_wf_seam2_f3_pt_kernel<64, 32, true, true, false, false, 2>)
                                : run(tc2_wf_seam2_f3_pt_kernel<64, 32, false, true, false, false, 2>);
      return -5;
    } else {
      constexpr int kSmem = (128 * 16 + 128 * 4 + 32 * 16) * 16 + 512;  // 49,664 B
      const unsigned grid = static_cast<unsigned>((p.T + 127) / 128);
      auto run = [&](auto fn) -> int {
        cudaError_t e = ensure_smem((const void*)fn, kSmem, s);
        if (e != cudaSuccess) return (int)e;
        fn<<<grid, 256, kSmem, s>>>(p);
        return (int)cudaGetLastError();
      };
      if (!sm && !ws) return dr ? run(tc2_wf_seam2_f3_pt_r1_bm128_kernel<true, false, false>)
                                : run(tc2_wf_seam2_f3_pt_r1_bm128_kernel<false, false, false>);
      if (sm && ws)   return dr ? run(tc2_wf_seam2_f3_pt_r1_bm128_kernel<true, true, true>)
                                : run(tc2_wf_seam2_f3_pt_r1_bm128_kernel<false, true, true>);
      if (sm && !ws)  return dr ? run(tc2_wf_seam2_f3_pt_r1_bm128_kernel<true, true, false>)
                                : run(tc2_wf_seam2_f3_pt_r1_bm128_kernel<false, true, false>);
      return -5;
    }
  } else if (eff_cfg == 4) {
    if (wz) return -5;
    constexpr int kSmem = (64 * 16 + 64 * 16 + 128 * 4 + 32 * 16) * 16 + 512;
    const unsigned grid = static_cast<unsigned>((p.T + 63) / 64);
    auto run = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSmem, s);
      if (e != cudaSuccess) return (int)e;
      fn<<<grid, 256, kSmem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!sm && !ws) return dr ? run(tc2_wf_seam2_f3_pt_r0_bm64_256t_kernel<true, false, false>)
                              : run(tc2_wf_seam2_f3_pt_r0_bm64_256t_kernel<false, false, false>);
    if (sm && ws)   return dr ? run(tc2_wf_seam2_f3_pt_r0_bm64_256t_kernel<true, true, true>)
                              : run(tc2_wf_seam2_f3_pt_r0_bm64_256t_kernel<false, true, true>);
    if (sm && !ws)  return dr ? run(tc2_wf_seam2_f3_pt_r0_bm64_256t_kernel<true, true, false>)
                              : run(tc2_wf_seam2_f3_pt_r0_bm64_256t_kernel<false, true, false>);
    return -5;
  }
  return -6;
}

// SEAM 2 Chunked C-ABI (attention-frame [row_off, row_off + row_cnt) for v6 L > 256)
TC2_EXPORT int tc2_w5_fuse_sm120_seam2_f3_pt_chunk(
    const void* o, const void* g, const void* wo, const void* bo_bf16,
    const void* res, const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    void* o_tape, void* z_ta_out,
    const float* ln_scale, const float* ln_offset,
    const void* w1, const float* b1, const void* w2, const float* b2,
    void* z_out, uint32_t* relu_mask_u32, float* tape_ln_stats_out,
    int L, int row_off, int row_cnt, int transposed, float eps, int cfg, void* stream_v) {
  using namespace tc2_w5_fuse_sm120;
  if (L < 64 || L > 8192 || (L % 8) != 0 || row_off < 0 || row_cnt <= 0 || row_off + row_cnt > L) return -1;
  if (!o || !g || !wo || !ln_scale || !ln_offset || !w1 || !b1 || !w2 || !b2 || !z_out) return -2;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return -3;
  if (!is_aligned(o, 16) || !is_aligned(g, 16) || !is_aligned(wo, 16) || !is_aligned(res, 16) ||
      !is_aligned(o_tape, 16) || !is_aligned(z_ta_out, 16) || !is_aligned(z_out, 16) ||
      !is_aligned(w1, 16) || !is_aligned(w2, 16) || !is_aligned(ln_scale, 16) ||
      !is_aligned(ln_offset, 16) || !is_aligned(b1, 8) || !is_aligned(b2, 8) ||
      !is_aligned(tape_ln_stats_out, 8) || !is_aligned(keep_u8, 8) ||
      !is_aligned(relu_mask_u32, 4) || !is_aligned(kr_ptr, 4) || !is_aligned(bo_bf16, 2)) {
    return -4;
  }
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Tu = Lu * Lu;
  const uint64_t Tcu = static_cast<uint64_t>(row_cnt) * Lu;
  const uint64_t z_b = Tu * static_cast<uint64_t>(kD) * 2ULL;
  const uint64_t zc_b = Tcu * static_cast<uint64_t>(kD) * 2ULL;
  const uint64_t rm_b = Tu * 64ULL;
  const uint64_t st_b = Tu * 8ULL;
  const std::pair<const void*, uint64_t> ins[] = {
      {o, zc_b}, {g, zc_b}, {wo, 128ULL * 128ULL * 2ULL}, {bo_bf16, 128ULL * 2ULL},
      {res, z_b}, {seq_mask, Lu}, {keep_u8, Lu * 128ULL}, {kr_ptr, 4ULL},
      {ln_scale, 128ULL * 4ULL}, {ln_offset, 128ULL * 4ULL},
      {w1, 128ULL * 512ULL * 2ULL}, {b1, 512ULL * 4ULL},
      {w2, 512ULL * 128ULL * 2ULL}, {b2, 128ULL * 4ULL},
  };
  const std::pair<const void*, uint64_t> outs[] = {
      {z_out, z_b}, {z_ta_out, z_b}, {o_tape, z_b}, {relu_mask_u32, rm_b}, {tape_ln_stats_out, st_b},
  };
  for (int i = 0; i < 5; ++i) {
    if (!outs[i].first) continue;
    for (const auto& kv : ins) {
      if (ranges_overlap(outs[i].first, outs[i].second, kv.first, kv.second)) return -7;
    }
    for (int j = i + 1; j < 5; ++j) {
      if (ranges_overlap(outs[i].first, outs[i].second, outs[j].first, outs[j].second)) return -7;
    }
  }
  const bool dr = (keep_u8 != nullptr);
  const bool sm = (relu_mask_u32 != nullptr);
  const bool ws = (tape_ln_stats_out != nullptr);
  const bool wz = (z_ta_out != nullptr);
  const bool wo_t = (o_tape != nullptr);
  const int eff_cfg = (cfg == 0) ? (wz ? 3 : 1) : cfg;
  if (eff_cfg == 3 && !wz) return -5;
  if ((eff_cfg == 1 || eff_cfg == 2) && (wz || sm || ws)) return -5;
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  Seam2ChunkParams p{};
  p.o = static_cast<const bf*>(o);
  p.g = static_cast<const bf*>(g);
  p.wo = static_cast<const bf*>(wo);
  p.bo_bf16 = static_cast<const bf*>(bo_bf16);
  p.res = static_cast<const bf*>(res);
  p.seq_mask = seq_mask;
  p.keep_u8 = keep_u8;
  p.kr_ptr = kr_ptr;
  p.o_tape = static_cast<bf*>(o_tape);
  p.z_ta_out = static_cast<bf*>(z_ta_out);
  p.ln_scale = ln_scale;
  p.ln_offset = ln_offset;
  p.w1 = static_cast<const bf*>(w1);
  p.b1 = b1;
  p.w2 = static_cast<const bf*>(w2);
  p.b2 = b2;
  p.z_out = static_cast<bf*>(z_out);
  p.relu_mask_u32 = relu_mask_u32;
  p.tape_ln_stats_out = tape_ln_stats_out;
  p.L = L;
  p.row_off = row_off;
  p.row_cnt = row_cnt;
  p.transposed = transposed ? 1 : 0;
  p.eps = eps;
  p.fdL = FastDiv::make(L);
  const uint64_t Tc = static_cast<uint64_t>(row_cnt) * static_cast<uint64_t>(L);
  if (eff_cfg == 1) {
    constexpr int kSmem = (64 * 16 + 64 * 16 + 128 * 4 + 32 * 16) * 16 + 512;
    const unsigned grid = static_cast<unsigned>((Tc + 63ULL) / 64ULL);
    auto run = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSmem, s);
      if (e != cudaSuccess) return (int)e;
      fn<<<grid, 128, kSmem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!wo_t) return dr ? run(tc2_wf_seam2_f3_pt_chunk_r0_bm64_128t_kernel<true, false>)
                         : run(tc2_wf_seam2_f3_pt_chunk_r0_bm64_128t_kernel<false, false>);
    return dr ? run(tc2_wf_seam2_f3_pt_chunk_r0_bm64_128t_kernel<true, true>)
              : run(tc2_wf_seam2_f3_pt_chunk_r0_bm64_128t_kernel<false, true>);
  } else if (eff_cfg == 4) {
    constexpr int kSmem = (64 * 16 + 64 * 16 + 128 * 4 + 32 * 16) * 16 + 512;
    const unsigned grid = static_cast<unsigned>((Tc + 63ULL) / 64ULL);
    auto run = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSmem, s);
      if (e != cudaSuccess) return (int)e;
      fn<<<grid, 256, kSmem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!wo_t) return dr ? run(tc2_wf_seam2_f3_pt_chunk_r0_bm64_256t_kernel<true, false>)
                         : run(tc2_wf_seam2_f3_pt_chunk_r0_bm64_256t_kernel<false, false>);
    return dr ? run(tc2_wf_seam2_f3_pt_chunk_r0_bm64_256t_kernel<true, true>)
              : run(tc2_wf_seam2_f3_pt_chunk_r0_bm64_256t_kernel<false, true>);
  } else if (eff_cfg == 2) {
    constexpr int kSmem = (128 * 16 + 128 * 16 + 128 * 4 + 32 * 16) * 16 + 512;
    const unsigned grid = static_cast<unsigned>((Tc + 127ULL) / 128ULL);
    auto run = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSmem, s);
      if (e != cudaSuccess) return (int)e;
      fn<<<grid, 256, kSmem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!wo_t) return dr ? run(tc2_wf_seam2_f3_pt_chunk_r0_bm128_kernel<true, false>)
                         : run(tc2_wf_seam2_f3_pt_chunk_r0_bm128_kernel<false, false>);
    return dr ? run(tc2_wf_seam2_f3_pt_chunk_r0_bm128_kernel<true, true>)
              : run(tc2_wf_seam2_f3_pt_chunk_r0_bm128_kernel<false, true>);
  } else if (eff_cfg == 3) {
    constexpr int kSmem = (128 * 16 + 128 * 4 + 32 * 16) * 16 + 512;
    const unsigned grid = static_cast<unsigned>((Tc + 127ULL) / 128ULL);
    auto run = [&](auto fn) -> int {
      cudaError_t e = ensure_smem((const void*)fn, kSmem, s);
      if (e != cudaSuccess) return (int)e;
      fn<<<grid, 256, kSmem, s>>>(p);
      return (int)cudaGetLastError();
    };
    if (!sm && !ws) {
      if (!wo_t) return dr ? run(tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<true, false, false, false>)
                           : run(tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<false, false, false, false>);
      return dr ? run(tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<true, false, false, true>)
                : run(tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<false, false, false, true>);
    }
    if (sm && ws) {
      if (!wo_t) return dr ? run(tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<true, true, true, false>)
                           : run(tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<false, true, true, false>);
      return dr ? run(tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<true, true, true, true>)
                : run(tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<false, true, true, true>);
    }
    if (sm && !ws) {
      if (!wo_t) return dr ? run(tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<true, true, false, false>)
                           : run(tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<false, true, false, false>);
      return dr ? run(tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<true, true, false, true>)
                : run(tc2_wf_seam2_f3_pt_chunk_r1_bm128_kernel<false, true, false, true>);
    }
    return -5;
  }
  return -6;
}

// SEAM 3 v2 fast path (BM128, 256 thr, 49,152 B, 2 CTAs/SM, RECOMP_QG=0 only).
TC2_EXPORT int tc2_w5_fuse_sm120_seam3_ptbwd_b3_v2(
    const void* z_ta, const void* dz_out, const void* dz_in_prev,
    const void* relu_mask_u32, const void* pt_ln_scale,
    const void* pt_w1, const void* pt_w2, float pt_eps, int pt_add_res, int pt_add_dz,
    void* dz_ta_out,
    const void* o, const void* g, const void* wo, const void* wp_b1,
    const void* seq_mask, const void* keep_u8, const void* kr_ptr,
    void* dov, void* dxg, void* delta,
    int L, int transposed, void* stream_v) {
  using namespace tc2_w5_fuse_sm120;
  if (int vr = validate_seam3_sm120(
          z_ta, dz_out, dz_in_prev, relu_mask_u32, pt_ln_scale, pt_w1, pt_w2, pt_add_res, pt_add_dz,
          dz_ta_out, nullptr, o, g, nullptr, nullptr, nullptr, wo, wp_b1, seq_mask, keep_u8, kr_ptr,
          nullptr, dov, dxg, delta, L, 0, true);
      vr != 0) {
    return vr;
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  Seam3Params p{};
  p.z_ta = static_cast<const bf*>(z_ta);
  p.dz_out = static_cast<const bf*>(dz_out);
  p.dz_in_prev = static_cast<const bf*>(dz_in_prev);
  p.relu_mask_u32 = static_cast<const uint32_t*>(relu_mask_u32);
  p.pt_ln_scale = static_cast<const float*>(pt_ln_scale);
  p.pt_w1 = static_cast<const bf*>(pt_w1);
  p.pt_w2 = static_cast<const bf*>(pt_w2);
  p.pt_eps = pt_eps;
  p.dz_ta_out = static_cast<bf*>(dz_ta_out);
  p.o = static_cast<const bf*>(o);
  p.g = static_cast<const bf*>(g);
  p.wo = static_cast<const bf*>(wo);
  p.wp_b1 = static_cast<const bf*>(wp_b1);
  p.seq_mask = static_cast<const uint8_t*>(seq_mask);
  p.keep_u8 = static_cast<const uint8_t*>(keep_u8);
  p.kr_ptr = static_cast<const float*>(kr_ptr);
  p.dov = static_cast<bf*>(dov);
  p.dxg = static_cast<bf*>(dxg);
  p.delta = static_cast<float*>(delta);
  p.T = static_cast<int64_t>(L) * static_cast<int64_t>(L);
  p.L = L;
  p.transposed = transposed ? 1 : 0;
  p.fdL = FastDiv::make(L);

  constexpr int kSmem = (128 * 16 + 128 * 4 + 32 * 16) * 16;  // 49,152 B
  const unsigned grid = static_cast<unsigned>((p.T + 127) / 128);
  const bool dr = (keep_u8 != nullptr);
  const bool wz = (dz_ta_out != nullptr);
  const bool ad = (pt_add_dz != 0);
  auto run = [&](auto fn) -> int {
    cudaError_t e = ensure_smem((const void*)fn, kSmem, s);
    if (e != cudaSuccess) return (int)e;
    fn<<<grid, 256, kSmem, s>>>(p);
    return (int)cudaGetLastError();
  };
  if (ad) {
    if (!wz) return -8;
    return dr ? run(tc2_wf_seam3_ptbwd_b3_bm128_kernel<true, true, true, true>)
              : run(tc2_wf_seam3_ptbwd_b3_bm128_kernel<true, true, false, true>);
  }
  if (wz) return dr ? run(tc2_wf_seam3_ptbwd_b3_bm128_kernel<true, false, true, true>)
                    : run(tc2_wf_seam3_ptbwd_b3_bm128_kernel<true, false, false, true>);
  return dr ? run(tc2_wf_seam3_ptbwd_b3_bm128_kernel<true, false, true, false>)
            : run(tc2_wf_seam3_ptbwd_b3_bm128_kernel<true, false, false, false>);
}

// SEAM 3 C-ABI: PT_bwd -> TA_end B3 (gate_bwd)
TC2_EXPORT int tc2_w5_fuse_sm120_seam3_ptbwd_b3(
    const void* z_ta, const void* dz_out, const void* dz_in_prev,
    const void* relu_mask_u32, const void* pt_ln_scale,
    const void* pt_w1, const void* pt_w2, float pt_eps, int pt_add_res, int pt_add_dz,
    void* dz_ta_out,
    const void* x_ta, const void* o, const void* g, const void* stats,
    const void* wp_f1, const void* bvec_f1, const void* wo, const void* wp_b1,
    const void* seq_mask, const void* keep_u8, const void* kr_ptr,
    void* q_out, void* dov, void* dxg, void* delta,
    int L, int transposed, int recomp_qg, void* stream_v) {
  using namespace tc2_w5_fuse_sm120;
  if (int vr = validate_seam3_sm120(
          z_ta, dz_out, dz_in_prev, relu_mask_u32, pt_ln_scale, pt_w1, pt_w2, pt_add_res, pt_add_dz,
          dz_ta_out, x_ta, o, g, stats, wp_f1, bvec_f1, wo, wp_b1, seq_mask, keep_u8, kr_ptr,
          q_out, dov, dxg, delta, L, recomp_qg, false);
      vr != 0) {
    return vr;
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  Seam3Params p{};
  p.z_ta = static_cast<const bf*>(z_ta);
  p.dz_out = static_cast<const bf*>(dz_out);
  p.dz_in_prev = static_cast<const bf*>(dz_in_prev);
  p.relu_mask_u32 = static_cast<const uint32_t*>(relu_mask_u32);
  p.pt_ln_scale = static_cast<const float*>(pt_ln_scale);
  p.pt_w1 = static_cast<const bf*>(pt_w1);
  p.pt_w2 = static_cast<const bf*>(pt_w2);
  p.pt_eps = pt_eps;
  p.dz_ta_out = static_cast<bf*>(dz_ta_out);
  p.x_ta = static_cast<const bf*>(x_ta);
  p.o = static_cast<const bf*>(o);
  p.g = static_cast<const bf*>(g);
  p.stats = static_cast<const float*>(stats);
  p.wp_f1 = static_cast<const bf*>(wp_f1);
  p.bvec_f1 = static_cast<const float*>(bvec_f1);
  p.wo = static_cast<const bf*>(wo);
  p.wp_b1 = static_cast<const bf*>(wp_b1);
  p.seq_mask = static_cast<const uint8_t*>(seq_mask);
  p.keep_u8 = static_cast<const uint8_t*>(keep_u8);
  p.kr_ptr = static_cast<const float*>(kr_ptr);
  p.q_out = static_cast<bf*>(q_out);
  p.dov = static_cast<bf*>(dov);
  p.dxg = static_cast<bf*>(dxg);
  p.delta = static_cast<float*>(delta);
  p.T = static_cast<int64_t>(L) * static_cast<int64_t>(L);
  p.L = L;
  p.transposed = transposed ? 1 : 0;
  p.fdL = FastDiv::make(L);

  const unsigned grid = static_cast<unsigned>((p.T + 63) / 64);
  const bool dr = (keep_u8 != nullptr);
  const bool wz = (dz_ta_out != nullptr);
  const bool rq = (recomp_qg != 0);
  const bool ad = (pt_add_dz != 0);
  auto run = [&](auto fn) -> int {
    cudaError_t e = ensure_smem((const void*)fn, kSeam3Smem, s);
    if (e != cudaSuccess) return (int)e;
    fn<<<grid, 256, kSeam3Smem, s>>>(p);
    return (int)cudaGetLastError();
  };
  if (ad) {
    if (rq || !wz) return -8;
    return dr ? run(tc2_wf_seam3_ptbwd_b3_kernel<true, true, false, true, true>)
              : run(tc2_wf_seam3_ptbwd_b3_kernel<true, true, false, false, true>);
  }
  if (!rq && wz)  return dr ? run(tc2_wf_seam3_ptbwd_b3_kernel<true, false, false, true, true>)
                            : run(tc2_wf_seam3_ptbwd_b3_kernel<true, false, false, false, true>);
  if (!rq && !wz) return dr ? run(tc2_wf_seam3_ptbwd_b3_kernel<true, false, false, true, false>)
                            : run(tc2_wf_seam3_ptbwd_b3_kernel<true, false, false, false, false>);
  if (rq && wz)   return dr ? run(tc2_wf_seam3_ptbwd_b3_kernel<true, false, true, true, true>)
                            : run(tc2_wf_seam3_ptbwd_b3_kernel<true, false, true, false, true>);
  return dr ? run(tc2_wf_seam3_ptbwd_b3_kernel<true, false, true, true, false>)
            : run(tc2_wf_seam3_ptbwd_b3_kernel<true, false, true, false, false>);
}

}  // extern "C"

// =============================================================================
// Self-contained TA_end+PT (S2) and PT_bwd+TA_end (S3) adapters
// (Zero edits to triattn_sm120a_onchip.* or triattn_sm120a_v6.*)
// =============================================================================
namespace {

struct AdapterBump {
  uint8_t* base = nullptr;
  uint64_t cap = 0;
  uint64_t off = 0;
  template <typename T>
  T* take(uint64_t count, bool* ok) noexcept {
    if (count == 0) return nullptr;
    if (!base) { *ok = false; return nullptr; }
    if (count > UINT64_MAX / sizeof(T)) { *ok = false; return nullptr; }
    const uint64_t b = count * sizeof(T);
    const uint64_t al = (b + 255ULL) & ~255ULL;
    if (al < b || off > cap || al > cap - off) { *ok = false; return nullptr; }
    T* p = reinterpret_cast<T*>(base + off);
    off += al;
    return p;
  }
};

static inline uint64_t ad_align256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }

static inline int ad_balance_chunk(int L, int c_max, int gran) noexcept {
  if (c_max >= L) return L;
  if (c_max < gran) c_max = gran;
  const int nch = (L + c_max - 1) / c_max;
  int c = (L + nch - 1) / nch;
  c = ((c + gran - 1) / gran) * gran;
  if (c > c_max) c = (c_max / gran) * gran;
  if (c < gran) c = gran;
  return (c > L) ? L : c;
}

static inline int ad_v6_fwd_chunk(int L, bool need_kv, bool need_o, bool alloc_b, bool alloc_st, uint64_t sc_b) noexcept {
  constexpr uint64_t kL2 = 108ULL * 1024ULL * 1024ULL;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t fixed = (alloc_b ? ad_align256(4ULL * T * 2ULL) : 0ULL) +
                         (alloc_st ? ad_align256(2ULL * T * 4ULL) : 0ULL);
  if (sc_b < fixed) return 0;
  const uint64_t avail = sc_b - fixed;
  const int n_ring = 2 + (need_kv ? 2 : 0) + (need_o ? 1 : 0);
  const uint64_t full = static_cast<uint64_t>(n_ring) * ad_align256(T * 128ULL * 2ULL);
  if (L <= 256 && avail >= full) return L;
  const uint64_t l2_row = 5ULL * static_cast<uint64_t>(L) * 128ULL * 2ULL;
  const int c_cap = (L <= 512) ? 156 : 128;
  int c_l2 = static_cast<int>(kL2 / l2_row);
  if (c_l2 > c_cap) c_l2 = c_cap;
  c_l2 = (c_l2 / 2) * 2;
  if (c_l2 < 2) c_l2 = 2;
  const uint64_t sc_pad = static_cast<uint64_t>(n_ring) * 256ULL;
  if (avail < sc_pad) return 0;
  int c_sc = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(L), (avail - sc_pad) / (static_cast<uint64_t>(n_ring) * L * 256ULL)));
  c_sc = (c_sc / 2) * 2;
  if (c_sc < 2) return 0;
  return (L <= 256) ? std::min(L, c_sc) : ad_balance_chunk(L, std::min(c_l2, c_sc), 2);
}

static inline cudaError_t ad_oc_launch_dq(const tc2_wf_oc_core::DqCoreParams& dp, bool db_atomic, cudaStream_t s) {
  const int L = dp.L, rem64 = L % 64;
  const bool qt = rem64 != 0, kt = (L % 32) != 0;
  const int nq = (L + 63) / 64, ng = (L + 3) / 4;
  auto go = [&](auto cfg_tag) -> cudaError_t {
    using G = decltype(cfg_tag);
    auto e = tc2_w5_fuse_sm120::ensure_smem((const void*)tc2_wf_oc_core::tc2_ta_oc_core_dq_kernel<G>, G::SMEM, s);
    if (e != cudaSuccess) return e;
    dim3 grid = (G::SWIZZLE == 1) ? dim3((unsigned)dp.H, (unsigned)(G::BM == 32 ? (L + 31) / 32 : nq), (unsigned)ng)
                                  : dim3((unsigned)nq, (unsigned)ng, (unsigned)dp.H);
    tc2_wf_oc_core::tc2_ta_oc_core_dq_kernel<G><<<grid, G::NTHR, G::SMEM, s>>>(dp);
    return cudaGetLastError();
  };
  if (!db_atomic) {
    if (!qt && !kt) return go(tc2_wf_oc_core::DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, false, false, 0>{});
    if (!kt)        return go(tc2_wf_oc_core::DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, false, 0>{});
    return go(tc2_wf_oc_core::DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, true, 0>{});
  }
  if (rem64 > 0 && rem64 <= 8 && L <= 256 && kt) {
    return go(tc2_wf_oc_core::DqOptCfg<32, 4, 2, 2, 4, true, false, false, false, true, true, false, true, true, 1>{});
  }
  if (!qt && !kt) return go(tc2_wf_oc_core::DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, false, false, 1>{});
  if (!kt)        return go(tc2_wf_oc_core::DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, false, 1>{});
  return go(tc2_wf_oc_core::DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, true, 1>{});
}

static inline cudaError_t ad_oc_launch_dkv(const tc2_wf_oc_core::DkvCoreParams& kp, cudaStream_t s) {
  const int L = kp.L, rem64 = L % 64;
  const bool qt = rem64 != 0, kt = (L % 32) != 0;
  auto go = [&](auto cfg_tag, int nk) -> cudaError_t {
    using G = decltype(cfg_tag);
    auto e = tc2_w5_fuse_sm120::ensure_smem((const void*)tc2_wf_oc_core::tc2_ta_oc_core_dkv_kernel<G>, G::SMEM, s);
    if (e != cudaSuccess) return e;
    tc2_wf_oc_core::tc2_ta_oc_core_dkv_kernel<G><<<dim3((unsigned)kp.H, (unsigned)nk, (unsigned)kp.L), G::NTHR, G::SMEM, s>>>(kp);
    return cudaGetLastError();
  };
  if (rem64 > 0 && rem64 <= 16 && L <= 256) {
    const int nk32 = (L + 31) / 32;
    if (!kt) return go(tc2_wf_oc_core::DkvOptCfg<32, 2, 7, true, false, true, false, false, 1>{}, nk32);
    return go(tc2_wf_oc_core::DkvOptCfg<32, 2, 7, true, false, true, true, true, 1>{}, nk32);
  }
  const int nk64 = (L + 63) / 64;
  if (!qt && !kt) return go(tc2_wf_oc_core::DkvOptCfg<64, 2, 4, true, false, false, false, false, 1>{}, nk64);
  if (!kt)        return go(tc2_wf_oc_core::DkvOptCfg<64, 2, 4, true, false, false, true, false, 1>{}, nk64);
  return go(tc2_wf_oc_core::DkvOptCfg<64, 2, 4, true, false, false, true, true, 1>{}, nk64);
}

}  // namespace

extern "C" {

// S2 + On-chip TA_end (L <= 256): kvb_fast + bm64_compact + seam2_f3_pt
TC2_EXPORT int tc2_w5_fuse_sm120_ta_pt_onchip_fwd(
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
    int L, int ending, float eps_ta, float eps_pt, int save_ta, int cfg_s2, void* stream_v) {
  using bf = tc2_wf_oc::bf;
  if (L < 64 || L > 256 || (L % 8) != 0) return -1;
  if (!z_in || !wp_f1 || !bvec_f1 || !wo || !ln_scale || !ln_offset || !pt_w1 || !pt_b1 || !pt_w2 || !pt_b2 || !z_out) return -2;
  if (save_ta && (!z_ta_out || !k_buf || !v_buf || !o_buf || !bias_buf || !lse_buf || !stats)) return -2;
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const size_t T = static_cast<size_t>(L) * static_cast<size_t>(L);
  AdapterBump sc{static_cast<uint8_t*>(scratch_ptr), scratch_bytes, 0};
  bool ok = true;
  bf* kf = k_buf ? static_cast<bf*>(k_buf) : sc.take<bf>(T * 128ULL, &ok);
  bf* vf = v_buf ? static_cast<bf*>(v_buf) : sc.take<bf>(T * 128ULL, &ok);
  bf* qf = q_buf ? static_cast<bf*>(q_buf) : sc.take<bf>(T * 128ULL, &ok);
  bf* gf = g_buf ? static_cast<bf*>(g_buf) : sc.take<bf>(T * 128ULL, &ok);
  bf* of = o_buf ? static_cast<bf*>(o_buf) : sc.take<bf>(T * 128ULL, &ok);
  bf* bf_p = bias_buf ? static_cast<bf*>(bias_buf) : sc.take<bf>(4ULL * T, &ok);
  if (!ok || !kf || !vf || !qf || !gf || !of || !bf_p) return (int)cudaErrorMemoryAllocation;

  tc2_wf_oc::KvbProjParams kp{};
  kp.x = static_cast<const bf*>(z_in);
  kp.wp_f1 = static_cast<const bf*>(wp_f1);
  kp.bvec_f1 = bvec_f1;
  kp.mask = seq_mask;
  kp.q_out = qf; kp.k_out = kf; kp.v_out = vf; kp.g_out = gf;
  kp.bias_out = bf_p;
  kp.bias_t_out = (save_ta && bias_t_buf) ? static_cast<bf*>(bias_t_buf) : nullptr;
  kp.stats = save_ta ? stats : nullptr;
  kp.T = T; kp.L = L; kp.transposed = ending ? 1 : 0; kp.eps = eps_ta;
  const unsigned g_kvb = static_cast<unsigned>((T + 127u) / 128u);
  const bool emit_bt = (kp.bias_t_out != nullptr);
  auto fn_kvb = emit_bt ? tc2_wf_oc::tc2_ta_oc_kvb_fast_kernel<true, true>
                        : tc2_wf_oc::tc2_ta_oc_kvb_fast_kernel<true, false>;
  cudaError_t e = tc2_w5_fuse_sm120::ensure_smem((const void*)fn_kvb, tc2_wf_oc::kKvbFastSmem, s);
  if (e != cudaSuccess) return (int)e;
  fn_kvb<<<g_kvb, 256, tc2_wf_oc::kKvbFastSmem, s>>>(kp);
  if ((e = cudaGetLastError()) != cudaSuccess) return (int)e;

  const bool qt = (L % 64) != 0, kt = (L % 32) != 0;
  const dim3 fg(4u, static_cast<unsigned>((L + 63) / 64), static_cast<unsigned>((L + 1) / 2));
  float* eff_lse = save_ta ? lse_buf : nullptr;
  if (!qt && !kt)      tc2_wf_oc::tc2_ta_oc_fwd_bm64_compact_kernel<false, false, 3><<<fg, 128, 24576, s>>>(qf, kf, vf, bf_p, of, eff_lse, L);
  else if (!kt)        tc2_wf_oc::tc2_ta_oc_fwd_bm64_compact_kernel<true, false, 3><<<fg, 128, 24576, s>>>(qf, kf, vf, bf_p, of, eff_lse, L);
  else                 tc2_wf_oc::tc2_ta_oc_fwd_bm64_compact_kernel<true, true, 3><<<fg, 128, 24576, s>>>(qf, kf, vf, bf_p, of, eff_lse, L);
  if ((e = cudaGetLastError()) != cudaSuccess) return (int)e;

  return tc2_w5_fuse_sm120_seam2_f3_pt(
      of, gf, wo, bo_bf16, z_in, seq_mask, keep_u8, kr_ptr, z_ta_out,
      ln_scale, ln_offset, pt_w1, pt_b1, pt_w2, pt_b2,
      z_out, relu_mask_u32, tape_ln_stats_out,
      L, ending ? 1 : 0, eps_pt, cfg_s2, stream_v);
}

// S3 + On-chip TA_end bwd (L <= 256): [memset db_f32] + seam3 + dq + [db_reduce] + [bias_t] + dkv + b1_compact
TC2_EXPORT int tc2_w5_fuse_sm120_pt_ta_onchip_bwd(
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
    int L, int ending, int add_dz, int db_atomic, int tape_mode, void* stream_v) {
  using bf = tc2_wf_oc::bf;
  if (L < 64 || L > 256 || (L % 8) != 0) return -1;
  if (!z_ta || !dz_out || !relu_mask_u32 || !pt_ln_scale || !pt_w1 || !pt_w2 || !dz_ta_buf ||
      !x_ta || !wp_b1 || !wb || !wo || !gamma || !k_tape || !v_tape || !bias || !o_tape || !lse || !stats || !dpair) return -2;
  const bool recomp_qg = (tape_mode == 0);
  if (recomp_qg && (!wp_f1 || !bvec_f1)) return -2;
  if (!recomp_qg && (!q_tape || !g_tape)) return -2;
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const size_t T = static_cast<size_t>(L) * static_cast<size_t>(L);
  const size_t groups = static_cast<size_t>((L + 3) / 4);
  AdapterBump sc{static_cast<uint8_t*>(scratch_ptr), scratch_bytes, 0};
  bool ok = true;
  bf* q_eff = recomp_qg ? sc.take<bf>(T * 128ULL, &ok) : const_cast<bf*>(static_cast<const bf*>(q_tape));
  bf* dov = sc.take<bf>(T * 128ULL, &ok);
  bf* dxg = sc.take<bf>(T * 128ULL, &ok);
  bf* dq = sc.take<bf>(T * 128ULL, &ok);
  bf* dk = sc.take<bf>(T * 128ULL, &ok);
  bf* dv = sc.take<bf>(T * 128ULL, &ok);
  float* delta = sc.take<float>(4ULL * T, &ok);
  bf* bias_t = bias_t_in ? const_cast<bf*>(static_cast<const bf*>(bias_t_in)) : sc.take<bf>(4ULL * T, &ok);
  float* db_f32 = db_atomic ? sc.take<float>(4ULL * T, &ok) : nullptr;
  bf* dbp = db_atomic ? nullptr : sc.take<bf>(groups * 4ULL * T, &ok);
  bf* db = db_atomic ? nullptr : sc.take<bf>(4ULL * T, &ok);
  if (!ok || !q_eff || !dov || !dxg || !dq || !dk || !dv || !delta || !bias_t) return (int)cudaErrorMemoryAllocation;

  int r3 = 0;
  if (recomp_qg) {
    r3 = tc2_w5_fuse_sm120_seam3_ptbwd_b3(
        z_ta, dz_out, nullptr, relu_mask_u32, pt_ln_scale, pt_w1, pt_w2, pt_eps, 1, 0, dz_ta_buf,
        x_ta, o_tape, nullptr, stats, wp_f1, bvec_f1, wo, wp_b1, seq_mask, keep_u8, kr_ptr,
        q_eff, dov, dxg, delta, L, ending ? 1 : 0, 1, stream_v);
  } else {
    r3 = tc2_w5_fuse_sm120_seam3_ptbwd_b3_v2(
        z_ta, dz_out, nullptr, relu_mask_u32, pt_ln_scale, pt_w1, pt_w2, pt_eps, 1, 0, dz_ta_buf,
        o_tape, g_tape, wo, wp_b1, seq_mask, keep_u8, kr_ptr,
        dov, dxg, delta, L, ending ? 1 : 0, stream_v);
  }
  if (r3 != 0) return r3;

  cudaError_t e = cudaSuccess;
  if (db_atomic) {
    e = cudaMemsetAsync(db_f32, 0, 4u * T * sizeof(float), s);
    if (e != cudaSuccess) return (int)e;
  }
  const tc2_wf_oc_core::Lay l_cmp{32, (long long)L * 32, (long long)(4ULL * T * 32ULL), (long long)(T * 32ULL)};
  tc2_wf_oc_core::DqCoreParams dqp{};
  dqp.q = q_eff; dqp.k = static_cast<const bf*>(k_tape); dqp.v = static_cast<const bf*>(v_tape);
  dqp.dov = dov; dqp.bias = static_cast<const bf*>(bias);
  dqp.lse = lse; dqp.delta = delta;
  dqp.dq = dq; dqp.dbp = dbp; dqp.db_f32 = db_f32;
  dqp.lq = l_cmp; dqp.lk = l_cmp; dqp.lv = l_cmp; dqp.ld = l_cmp; dqp.ldq = l_cmp;
  dqp.L = L; dqp.H = 4; dqp.ZH = 4;
  dqp.scl = tc2_wf_oc::kScl32; dqp.sm_scale = tc2_wf_oc::kSmScale32; dqp.qt_off = 0;
  if ((e = ad_oc_launch_dq(dqp, db_atomic != 0, s)) != cudaSuccess) return (int)e;

  if (!db_atomic) {
    const long long plane8 = static_cast<long long>((4ULL * T) / 8ULL);
    const int Lb = L;  // This adapter uses unpadded bias planes.
    tc2_wf_oc_core::tc2_ta_oc_core_db_reduce_kernel<<<static_cast<unsigned>((plane8 + 255) / 256), 256, 0, s>>>(
        dbp, db, static_cast<int>(groups), L, Lb);
    if ((e = cudaGetLastError()) != cudaSuccess) return (int)e;
  }
  if (bias_t_in == nullptr) {
    const dim3 bt_grid(static_cast<unsigned>((L + 31) / 32), static_cast<unsigned>((L + 31) / 32), 4u);
    if ((L % 32) == 0) tc2_wf_oc_core::tc2_ta_oc_core_bias_transpose_kernel<true><<<bt_grid, 256, 0, s>>>(static_cast<const bf*>(bias), bias_t, L);
    else               tc2_wf_oc_core::tc2_ta_oc_core_bias_transpose_kernel<false><<<bt_grid, 256, 0, s>>>(static_cast<const bf*>(bias), bias_t, L);
    if ((e = cudaGetLastError()) != cudaSuccess) return (int)e;
  }
  tc2_wf_oc_core::DkvCoreParams kp{};
  kp.q = q_eff; kp.k = static_cast<const bf*>(k_tape); kp.v = static_cast<const bf*>(v_tape);
  kp.dov = dov; kp.bias_t = bias_t;
  kp.lse = lse; kp.delta = delta; kp.dk = dk; kp.dv = dv;
  kp.lq = l_cmp; kp.lk = l_cmp; kp.lv = l_cmp; kp.ld = l_cmp; kp.ldk = l_cmp; kp.ldv = l_cmp;
  kp.L = L; kp.H = 4; kp.scl = tc2_wf_oc::kScl32; kp.sm_scale = tc2_wf_oc::kSmScale32; kp.kt_off = 0;
  if ((e = ad_oc_launch_dkv(kp, s)) != cudaSuccess) return (int)e;

  tc2_wf_oc::B1CompactParams b1p{};
  b1p.seq_mask = seq_mask;
  b1p.dq = dq; b1p.dk = dk; b1p.dv = dv; b1p.dxg = dxg;
  b1p.wp_b1 = static_cast<const bf*>(wp_b1);
  b1p.db_bf16 = db; b1p.db_f32 = db_f32;
  b1p.wb = static_cast<const bf*>(wb); b1p.x = static_cast<const bf*>(x_ta);
  b1p.stats = stats; b1p.dout_res = static_cast<const bf*>(dz_ta_buf);
  b1p.gamma = gamma; b1p.dpair = static_cast<bf*>(dpair);
  b1p.T = T; b1p.L = L; b1p.transposed = ending ? 1 : 0;
  const unsigned g_b1 = static_cast<unsigned>((((T + 15u) / 16u) + 7u) / 8u);
  if (db_atomic) {
    if (add_dz) tc2_wf_oc::tc2_ta_oc_b1_compact_kernel<8, true, true><<<g_b1, 256, tc2_wf_oc::kB1CompactSmem, s>>>(b1p);
    else        tc2_wf_oc::tc2_ta_oc_b1_compact_kernel<8, true, false><<<g_b1, 256, tc2_wf_oc::kB1CompactSmem, s>>>(b1p);
  } else {
    if (add_dz) tc2_wf_oc::tc2_ta_oc_b1_compact_kernel<8, false, true><<<g_b1, 256, tc2_wf_oc::kB1CompactSmem, s>>>(b1p);
    else        tc2_wf_oc::tc2_ta_oc_b1_compact_kernel<8, false, false><<<g_b1, 256, tc2_wf_oc::kB1CompactSmem, s>>>(b1p);
  }
  return (int)cudaGetLastError();
}

// S2 + v6 TA_end fwd (L > 256, chunked attention-frame): [bias_stats] + chunk(kvb + f2 + seam2_chunk)
TC2_EXPORT int tc2_w5_fuse_sm120_ta_pt_v6_fwd(
    const void* z_in, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1, const void* wo, const void* bo_bf16,
    float* stats, void* k_buf, void* v_buf, void* bias_buf, void* o_buf, float* lse_buf,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* z_ta_out,
    const void* ln_scale, const void* ln_offset,
    const void* pt_w1, const void* pt_b1, const void* pt_w2, const void* pt_b2,
    void* z_out, void* relu_mask_u32, void* tape_ln_stats_out,
    void* scratch_ptr, size_t scratch_bytes,
    int L, int ending, float eps_ta, float eps_pt, int save_ta, int cfg_s2, void* stream_v) {
  using bf = tc2_wf_v6_sm120::bf;
  if (L < 64 || L > 1920 || (L % 8) != 0) return -1;
  if (!z_in || !wp_f1 || !bvec_f1 || !wo || !ln_scale || !ln_offset || !pt_w1 || !pt_b1 || !pt_w2 || !pt_b2 || !z_out) return -2;
  if (save_ta && (!z_ta_out || !k_buf || !v_buf || !bias_buf || !o_buf || !lse_buf || !stats)) return -2;
  const bool need_kv = (k_buf == nullptr || v_buf == nullptr);
  const bool alloc_b = (bias_buf == nullptr);
  int C = ad_v6_fwd_chunk(L, need_kv, save_ta != 0, alloc_b, false, scratch_bytes);
  const bool chunked = (C < L);
  if (chunked) {
    C = ad_v6_fwd_chunk(L, need_kv, true, alloc_b, stats == nullptr, scratch_bytes);
  }
  if (C <= 0) return (int)cudaErrorMemoryAllocation;

  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  AdapterBump sc{static_cast<uint8_t*>(scratch_ptr), scratch_bytes, 0};
  bool ok = true;
  bf* eff_b = bias_buf ? static_cast<bf*>(bias_buf) : sc.take<bf>(4ULL * T, &ok);
  float* eff_st = (chunked && !stats) ? sc.take<float>(2ULL * T, &ok) : stats;
  const uint64_t Tc_max = static_cast<uint64_t>(C) * static_cast<uint64_t>(L);
  bf* q_ring = sc.take<bf>(Tc_max * 128ULL, &ok);
  bf* g_ring = sc.take<bf>(Tc_max * 128ULL, &ok);
  bf* k_ring = need_kv ? sc.take<bf>(Tc_max * 128ULL, &ok) : nullptr;
  bf* v_ring = need_kv ? sc.take<bf>(Tc_max * 128ULL, &ok) : nullptr;
  bf* o_ring = (chunked || !o_buf) ? sc.take<bf>(Tc_max * 128ULL, &ok) : static_cast<bf*>(o_buf);
  if (!ok || !eff_b || !q_ring || !g_ring || !o_ring) return (int)cudaErrorMemoryAllocation;

  cudaError_t e = cudaSuccess;
  if (chunked) {
    tc2_wf_v6_sm120::BiasStatsParams bp{};
    bp.x = static_cast<const bf*>(z_in); bp.mask = seq_mask;
    bp.wp_f1 = static_cast<const bf*>(wp_f1); bp.bvec_f1 = bvec_f1;
    bp.bias = eff_b; bp.bias_t = nullptr; bp.stats = eff_st;
    bp.eps = eps_ta; bp.L = L; bp.transposed = ending ? 1 : 0;
    tc2_wf_v6_sm120::v6_bias_stats_kernel<true, false><<<static_cast<unsigned>((T + 63ULL) / 64ULL), 256, 0, s>>>(bp);
    if ((e = cudaGetLastError()) != cudaSuccess) return (int)e;
  }

  for (int ro = 0; ro < L; ro += C) {
    const int rc = std::min(C, L - ro);
    const size_t Tc = static_cast<size_t>(rc) * static_cast<size_t>(L);
    // Q and G stay in chunk-local rings even when K and V span the full tape.
    const uint32_t q_head_stride = static_cast<uint32_t>(Tc);
    constexpr uint32_t q_off = 0u;
    const uint32_t kv_stride = need_kv ? q_head_stride : static_cast<uint32_t>(T);
    const uint32_t kv_off = need_kv ? 0u : static_cast<uint32_t>(ro * L);
    bf* eff_k = need_kv ? k_ring : static_cast<bf*>(k_buf);
    bf* eff_v = need_kv ? v_ring : static_cast<bf*>(v_buf);

    tc2_wf_v6_sm120::KvbParams kp{};
    kp.x = static_cast<const bf*>(z_in); kp.mask = seq_mask;
    kp.wp_f1 = static_cast<const bf*>(wp_f1); kp.bvec_f1 = bvec_f1;
    kp.stats_in = chunked ? eff_st : nullptr;
    kp.q_out = q_ring; kp.k_out = eff_k; kp.v_out = eff_v; kp.g_out = g_ring;
    kp.bias_out = chunked ? nullptr : eff_b; kp.bias_t_out = nullptr;
    kp.stats_out = (!chunked && save_ta) ? stats : nullptr;
    kp.q_head_stride = q_head_stride; kp.q_off = q_off; kp.g_off = 0u;
    kp.kv_head_stride = kv_stride; kp.kv_off = kv_off;
    kp.eps = eps_ta; kp.L = L; kp.row_off = ro; kp.row_cnt = rc; kp.transposed = ending ? 1 : 0;
    const unsigned g_kvb = static_cast<unsigned>((Tc + 127u) / 128u);
    if (chunked) tc2_wf_v6_sm120::v6_kvb_chunk_kernel<true, false, false><<<g_kvb, 256, tc2_wf_v6_sm120::kKvbSmem, s>>>(kp);
    else         tc2_wf_v6_sm120::v6_kvb_chunk_kernel<false, true, false><<<g_kvb, 256, tc2_wf_v6_sm120::kKvbSmem, s>>>(kp);
    if ((e = cudaGetLastError()) != cudaSuccess) return (int)e;

    const bool qt = ((L % 64) != 0) || ((rc & 1) != 0), kt = (L % 32) != 0;
    const dim3 fg(4u, static_cast<unsigned>((L + 63) / 64), static_cast<unsigned>((rc + 1) / 2));
    if (save_ta) {
      if (!qt && !kt) tc2_wf_v6_sm120::v6_f2_chunk_kernel<true, false, false><<<fg, 128, tc2_wf_v6_sm120::kF2Smem, s>>>(q_ring, eff_k, eff_v, eff_b, o_ring, lse_buf, q_head_stride, q_off, kv_stride, kv_off, L, ro, rc);
      else if (!kt)   tc2_wf_v6_sm120::v6_f2_chunk_kernel<true, true, false><<<fg, 128, tc2_wf_v6_sm120::kF2Smem, s>>>(q_ring, eff_k, eff_v, eff_b, o_ring, lse_buf, q_head_stride, q_off, kv_stride, kv_off, L, ro, rc);
      else            tc2_wf_v6_sm120::v6_f2_chunk_kernel<true, true, true><<<fg, 128, tc2_wf_v6_sm120::kF2Smem, s>>>(q_ring, eff_k, eff_v, eff_b, o_ring, lse_buf, q_head_stride, q_off, kv_stride, kv_off, L, ro, rc);
    } else {
      if (!qt && !kt) tc2_wf_v6_sm120::v6_f2_chunk_kernel<false, false, false><<<fg, 128, tc2_wf_v6_sm120::kF2Smem, s>>>(q_ring, eff_k, eff_v, eff_b, o_ring, nullptr, q_head_stride, q_off, kv_stride, kv_off, L, ro, rc);
      else            tc2_wf_v6_sm120::v6_f2_chunk_kernel<false, true, true><<<fg, 128, tc2_wf_v6_sm120::kF2Smem, s>>>(q_ring, eff_k, eff_v, eff_b, o_ring, nullptr, q_head_stride, q_off, kv_stride, kv_off, L, ro, rc);
    }
    if ((e = cudaGetLastError()) != cudaSuccess) return (int)e;

    const int rc2 = tc2_w5_fuse_sm120_seam2_f3_pt_chunk(
        o_ring, g_ring, wo, bo_bf16, z_in, seq_mask, keep_u8, kr_ptr,
        (chunked && save_ta) ? o_buf : nullptr, z_ta_out,
        static_cast<const float*>(ln_scale), static_cast<const float*>(ln_offset),
        pt_w1, static_cast<const float*>(pt_b1), pt_w2, static_cast<const float*>(pt_b2),
        z_out, static_cast<uint32_t*>(relu_mask_u32), static_cast<float*>(tape_ln_stats_out),
        L, ro, rc, ending ? 1 : 0, eps_pt, cfg_s2, stream_v);
    if (rc2 != 0) return rc2;
  }
  return 0;
}

// S3 + v6 TA_end bwd (L <= 640 single-chunk): seam3 + memset db_f32 + [bias_t] + dq + dkv + b1_compact
TC2_EXPORT int tc2_w5_fuse_sm120_pt_ta_v6_bwd(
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
    int L, int ending, int add_dz, int tape_mode, void* stream_v) {
  using bf = tc2_wf_v6_sm120::bf;
  if (L < 64 || L > 640 || (L % 8) != 0) return -1;
  if (tape_mode != 0 && tape_mode != 1) return -1;
  if (!z_ta || !dz_out || !relu_mask_u32 || !pt_ln_scale || !pt_w1 || !pt_w2 || !dz_ta_buf ||
      !x_ta || !wp_b1 || !wb || !wo || !gamma || !k_tape || !v_tape || !bias || !o_tape || !lse || !stats || !dpair) return -2;
  const bool recomp_qg = (tape_mode == 0);
  if (recomp_qg && (!wp_f1 || !bvec_f1)) return -2;
  if (!recomp_qg && (!q_tape || !g_tape)) return -2;

  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  AdapterBump sc{static_cast<uint8_t*>(scratch_ptr), scratch_bytes, 0};
  bool ok = true;
  float* db_f32 = sc.take<float>(4ULL * T, &ok);
  bf* bias_t = sc.take<bf>(4ULL * T, &ok);
  bf* q_ring = recomp_qg ? sc.take<bf>(T * 128ULL, &ok) : nullptr;
  bf* dov = sc.take<bf>(T * 128ULL, &ok);
  bf* dxg = sc.take<bf>(T * 128ULL, &ok);
  bf* dq = sc.take<bf>(T * 128ULL, &ok);
  bf* dk = sc.take<bf>(T * 128ULL, &ok);
  bf* dv = sc.take<bf>(T * 128ULL, &ok);
  float* delta = sc.take<float>(4ULL * T, &ok);
  if (!ok || !db_f32 || !bias_t || (recomp_qg && !q_ring) || !dov || !dxg || !dq || !dk || !dv || !delta) {
    return (int)cudaErrorMemoryAllocation;
  }
  bf* q_eff = recomp_qg ? q_ring : const_cast<bf*>(static_cast<const bf*>(q_tape));
  int r3 = 0;
  if (recomp_qg) {
    r3 = tc2_w5_fuse_sm120_seam3_ptbwd_b3(
        z_ta, dz_out, nullptr, relu_mask_u32, pt_ln_scale, pt_w1, pt_w2, pt_eps, 1, 0, dz_ta_buf,
        x_ta, o_tape, nullptr, stats, wp_f1, bvec_f1, wo, wp_b1, seq_mask, keep_u8, kr_ptr,
        q_eff, dov, dxg, delta, L, ending ? 1 : 0, 1, stream_v);
  } else {
    r3 = tc2_w5_fuse_sm120_seam3_ptbwd_b3_v2(
        z_ta, dz_out, nullptr, relu_mask_u32, pt_ln_scale, pt_w1, pt_w2, pt_eps, 1, 0, dz_ta_buf,
        o_tape, g_tape, wo, wp_b1, seq_mask, keep_u8, kr_ptr,
        dov, dxg, delta, L, ending ? 1 : 0, stream_v);
  }
  if (r3 != 0) return r3;

  cudaError_t e = cudaMemsetAsync(db_f32, 0, 4u * static_cast<size_t>(T) * sizeof(float), s);
  if (e != cudaSuccess) return (int)e;
  const dim3 bt_grid(static_cast<unsigned>((L + 31) / 32), static_cast<unsigned>((L + 31) / 32), 4u);
  if ((L % 32) == 0) tc2_wf_v6_sm120::v6_bias_transpose_kernel<true><<<bt_grid, 256, 0, s>>>(static_cast<const bf*>(bias), bias_t, L);
  else               tc2_wf_v6_sm120::v6_bias_transpose_kernel<false><<<bt_grid, 256, 0, s>>>(static_cast<const bf*>(bias), bias_t, L);
  if ((e = cudaGetLastError()) != cudaSuccess) return (int)e;

  const bool kt = (L % 32) != 0;
  const dim3 dq_g(4u, static_cast<unsigned>((L + 63) / 64), static_cast<unsigned>((L + 3) / 4));
  auto fn_dq = kt ? tc2_wf_v6_sm120::v6_dq_chunk_kernel<true, true>
                  : tc2_wf_v6_sm120::v6_dq_chunk_kernel<true, false>;
  if ((e = tc2_w5_fuse_sm120::ensure_smem((const void*)fn_dq, tc2_wf_v6_sm120::kDqSmem, s)) != cudaSuccess) return (int)e;
  fn_dq<<<dq_g, 128, tc2_wf_v6_sm120::kDqSmem, s>>>(
      q_eff, static_cast<const bf*>(k_tape), static_cast<const bf*>(v_tape), dov,
      static_cast<const bf*>(bias), lse, delta, dq, db_f32,
      static_cast<size_t>(T), 0u, L, 0, L);
  if ((e = cudaGetLastError()) != cudaSuccess) return (int)e;

  const bool qt_dkv = (L % 32) != 0, kt_dkv = (L % 64) != 0;
  const dim3 dkv_g(static_cast<unsigned>((L + 63) / 64), static_cast<unsigned>(L), 4u);
  if (!qt_dkv && !kt_dkv)     tc2_wf_v6_sm120::v6_dkv_chunk_sw2_kernel<false, false><<<dkv_g, 128, tc2_wf_v6_sm120::kDkvSmem, s>>>(q_eff, static_cast<const bf*>(k_tape), static_cast<const bf*>(v_tape), dov, bias_t, lse, delta, dk, dv, static_cast<size_t>(T), 0u, L, 0, L);
  else if (!qt_dkv && kt_dkv) tc2_wf_v6_sm120::v6_dkv_chunk_sw2_kernel<false, true><<<dkv_g, 128, tc2_wf_v6_sm120::kDkvSmem, s>>>(q_eff, static_cast<const bf*>(k_tape), static_cast<const bf*>(v_tape), dov, bias_t, lse, delta, dk, dv, static_cast<size_t>(T), 0u, L, 0, L);
  else                        tc2_wf_v6_sm120::v6_dkv_chunk_sw2_kernel<true, true><<<dkv_g, 128, tc2_wf_v6_sm120::kDkvSmem, s>>>(q_eff, static_cast<const bf*>(k_tape), static_cast<const bf*>(v_tape), dov, bias_t, lse, delta, dk, dv, static_cast<size_t>(T), 0u, L, 0, L);
  if ((e = cudaGetLastError()) != cudaSuccess) return (int)e;

  tc2_wf_v6_sm120::B1Params b1p{};
  b1p.seq_mask = seq_mask;
  b1p.dq = dq; b1p.dk = dk; b1p.dv = dv; b1p.dxg = dxg;
  b1p.wp_b1 = static_cast<const bf*>(wp_b1);
  b1p.db_f32 = db_f32;
  b1p.wb = static_cast<const bf*>(wb); b1p.x = static_cast<const bf*>(x_ta);
  b1p.stats = stats; b1p.dout_res = static_cast<const bf*>(dz_ta_buf);
  b1p.gamma = gamma; b1p.dpair = static_cast<bf*>(dpair);
  b1p.L = L; b1p.row_off = 0; b1p.row_cnt = L; b1p.transposed = ending ? 1 : 0;
  const unsigned g_b1 = static_cast<unsigned>((((static_cast<size_t>(T) + 15u) / 16u) + 7u) / 8u);
  if (add_dz) tc2_wf_v6_sm120::v6_b1_compact_kernel<true, true><<<g_b1, 256, tc2_wf_v6_sm120::kB1Smem, s>>>(b1p);
  else        tc2_wf_v6_sm120::v6_b1_compact_kernel<true, false><<<g_b1, 256, tc2_wf_v6_sm120::kB1Smem, s>>>(b1p);
  return (int)cudaGetLastError();
}

}  // extern "C"
