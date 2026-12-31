// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 5 Strictly Opt-In FP8 E4M3 TriMul V2 Translation Unit (sm_120a / sm_89).
// Unique private namespace tc2_fp8_v2_tm_sm120a (zero duplicate symbols in single DSO).
// Strictly gated behind BC2_CUDA_FP8=1 (default 0) and __CUDA_ARCH__ >= 890.
// Zero cudaMalloc / cudaFree / ScratchPool; 100% CMDBUF=1 capture-safe!

#include <stdint.h>

#include "abi/tc2_arch_ops.h"
#include "abi/tc2_weights_abi.h"

#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89)

#include <cuda_bf16.h>
#include "afm_env.hpp"
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <mutex>

#include "core/tc2_trunk_internal.hpp"
#include "core/tc2_weight_layout.hpp"
#include "kernels/sm120a/trimul_fp8_v2_sm120a.cuh"

namespace tc2_fp8_v2_tm_sm120a {
namespace {

inline bool fp8_env_enabled() noexcept {
  const char* v = ariax_formers::afm_getenv("AFM_FP8", "BC2_CUDA_FP8");
  return (v != nullptr && v[0] == '1' && v[1] == '\0') || tc2::trunk::fp8_run_auth_active();
}
inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}
inline bool range_valid(const void* p, uint64_t bytes) noexcept {
  if (!p) return bytes == 0ULL;
  return bytes <= (UINT64_MAX - static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)));
}
inline bool ranges_overlap(const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0ULL || bb == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
  return (pa <= pb) ? (static_cast<uint64_t>(pb - pa) < ab) : (static_cast<uint64_t>(pa - pb) < bb);
}
inline int cached_device_cc(int dev) noexcept {
  static std::atomic<int> s_cc[16]{};
  if (dev < 0) return -1;
  if (dev < 16) {
    int c = s_cc[dev].load(std::memory_order_acquire);
    if (c > 0) return c;
  }
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return -1;
  const int cc = maj * 10 + minr;
  if (dev < 16 && cc > 0) s_cc[dev].store(cc, std::memory_order_release);
  return cc;
}
inline Tc2Status check_arch_sm120_fp8(int dev) noexcept {
  if (dev < 0) { if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA; }
  const int cc = cached_device_cc(dev);
  if (cc < 0) return TC2_ERR_CUDA;
  return (cc >= 89) ? TC2_OK : TC2_ERR_UNSUPPORTED_ARCH;
}

struct Bf16TmPtrs {
  const bf* w1;
  const float* vb;
  const bf* wo3;
  const float* eo;
  const bf* wg3;
  const float* eg;
  const bf* wdx;
  const bf* wo_t;
  const float* spx;
  const float* eo2;
  const float* gi;
  const float* go;
};

__host__ inline Bf16TmPtrs unpack_bf16_tm(const void* slab_base, uint64_t offset) {
  using WL = tc2::trunk::TriMulSm80Layout;
  const uint8_t* p = static_cast<const uint8_t*>(slab_base) + offset;
  Bf16TmPtrs w{};
  w.w1   = reinterpret_cast<const bf*>(p + WL::kW1);
  w.vb   = reinterpret_cast<const float*>(p + WL::kVb);
  w.wo3  = reinterpret_cast<const bf*>(p + WL::kWo3);
  w.eo   = reinterpret_cast<const float*>(p + WL::kEo);
  w.wg3  = reinterpret_cast<const bf*>(p + WL::kWg3);
  w.eg   = reinterpret_cast<const float*>(p + WL::kEg);
  w.wdx  = reinterpret_cast<const bf*>(p + WL::kWdx);
  w.wo_t = reinterpret_cast<const bf*>(p + WL::kWoT);
  w.spx  = reinterpret_cast<const float*>(p + WL::kSpx);
  w.eo2  = reinterpret_cast<const float*>(p + WL::kEo2);
  w.gi   = reinterpret_cast<const float*>(p + WL::kGi);
  w.go   = reinterpret_cast<const float*>(p + WL::kGo);
  return w;
}

template <typename Fn>
inline cudaError_t set_smem(Fn fn, int dev, size_t bytes, cudaStream_t stream, bool allow_cap = false) {
  if (bytes <= 49152u) return cudaSuccess;
  static std::mutex mu;
  struct Entry { const void* fn; int dev; size_t bytes; };
  static Entry cache[128];
  static std::atomic<int> count{0};
  const void* k = reinterpret_cast<const void*>(fn);
  const int nc = count.load(std::memory_order_acquire);
  for (int i = 0; i < nc; ++i)
    if (cache[i].fn == k && cache[i].dev == dev && cache[i].bytes >= bytes) return cudaSuccess;
  if (!allow_cap) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone)
      return cudaErrorStreamCaptureUnsupported;
  }
  std::lock_guard<std::mutex> lk(mu);
  const int nl = count.load(std::memory_order_relaxed);
  for (int i = 0; i < nl; ++i)
    if (cache[i].fn == k && cache[i].dev == dev && cache[i].bytes >= bytes) return cudaSuccess;
  if (nl >= 128) return cudaErrorMemoryAllocation;
  cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
  if (e != cudaSuccess) return e;
  cache[nl] = {k, dev, bytes};
  count.store(nl + 1, std::memory_order_release);
  return cudaSuccess;
}

inline uint64_t align256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }

struct Bump {
  uint8_t* base;
  uint64_t cap;
  uint64_t cur;
  template <typename T>
  T* take(uint64_t count, bool* ok) noexcept {
    const uint64_t bytes = align256(count * sizeof(T));
    if (!base || cur + bytes > cap) { *ok = false; return nullptr; }
    T* p = reinterpret_cast<T*>(base + cur);
    cur += bytes;
    return p;
  }
};

}  // namespace
}  // namespace tc2_fp8_v2_tm_sm120a

extern "C" {

TC2_EXPORT uint64_t tc2_trunk_fp8_v2_sm120a_tm_packed_bytes() {
  return tc2_fp8_v2_tm_sm120a::TmFp8PackedLayout::kTotalBytes;
}

TC2_EXPORT int tc2_trunk_fp8_v2_sm120a_tm_enabled() {
  return tc2_fp8_v2_tm_sm120a::fp8_env_enabled() ? 1 : 0;
}

TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_tm_warmup(int dev) {
  using namespace tc2_fp8_v2_tm_sm120a;
  if (!fp8_env_enabled()) return TC2_OK;
  if (dev < 0) { if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA; }
  const Tc2Status arch_st = check_arch_sm120_fp8(dev);
  if (arch_st != TC2_OK) return arch_st;
  constexpr size_t kMaxCtr1ch = static_cast<size_t>(2) * 208u * 224u;  // 93,184 B <= 99 KiB
  if (set_smem(tm_fp8_v2_ctr1ch_fwd_kernel<false>, dev, kMaxCtr1ch, nullptr, true) != cudaSuccess) return TC2_ERR_CUDA;
  return TC2_OK;
}

TC2_EXPORT uint64_t tc2_trunk_fp8_v2_sm120a_tm_fwd_ws_bytes(int L) {
  if (L <= 0 || L > 2048) return 0ULL;
  const uint64_t Lp32 = (static_cast<uint64_t>(L) + 31ULL) & ~31ULL;
  const uint64_t n_st = static_cast<uint64_t>((L + 127) >> 7);
  const uint64_t n_n32 = static_cast<uint64_t>((L + 31) >> 5);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  using tc2_fp8_v2_tm_sm120a::align256;
  return align256(2ULL * 128ULL * L * Lp32) +
         align256(2ULL * 128ULL * L * 4ULL) +
         align256(2ULL * 128ULL * n_st * L * 4ULL) +
         align256(128ULL * T) +
         align256(static_cast<uint64_t>(L) * n_n32 * 128ULL * 4ULL) +
         align256(T * 8ULL);
}

TC2_EXPORT uint64_t tc2_trunk_fp8_v2_sm120a_tm_bwd_ws_bytes(int L) {
  if (L <= 0 || L > 2048) return 0ULL;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t n_n32 = static_cast<uint64_t>((L + 31) >> 5);
  const uint64_t Lp64 = (static_cast<uint64_t>(L) + 63ULL) & ~63ULL;
  const uint64_t n_k64 = Lp64 >> 6;
  using tc2_fp8_v2_tm_sm120a::align256;
  return align256(128ULL * static_cast<uint64_t>(L) * Lp64) +
         align256(128ULL * n_k64 * Lp64 * 4ULL) +
         align256(T * 128ULL * 2ULL) +
         align256(128ULL * T) +
         align256(128ULL * T) +
         align256(static_cast<uint64_t>(L) * n_n32 * 128ULL * 4ULL) +
         align256(static_cast<uint64_t>(L) * n_n32 * 128ULL * 4ULL) +
         align256(128ULL * Lp64 * Lp64) +
         align256(128ULL * Lp64 * Lp64) +
         align256(128ULL * n_k64 * Lp64 * 4ULL) +
         align256(128ULL * Lp64 * Lp64) +
         align256(128ULL * n_k64 * Lp64 * 4ULL) +
         align256(128ULL * n_k64 * Lp64 * 4ULL);
}

TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_tm_quant_weights(
    const void* bf16_sublayer, void* fp8_packed_out, int use_f16_acc, void* stream_v) {
  using namespace tc2_fp8_v2_tm_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status arch_st = check_arch_sm120_fp8(-1);
  if (arch_st != TC2_OK) return arch_st;
  if (!bf16_sublayer || !fp8_packed_out) return TC2_ERR_INVALID_ARG;
  if (!ptr_aligned(bf16_sublayer, 16ULL) || !ptr_aligned(fp8_packed_out, 16ULL))
    return TC2_ERR_INVALID_ARG;
  constexpr uint64_t kWlBytes = tc2::trunk::TriMulSm80Layout::kTotalBytes;
  if (!range_valid(bf16_sublayer, kWlBytes) || !range_valid(fp8_packed_out, TmFp8PackedLayout::kTotalBytes) ||
      ranges_overlap(bf16_sublayer, kWlBytes, fp8_packed_out, TmFp8PackedLayout::kTotalBytes))
    return TC2_ERR_INVALID_ARG;
  if (use_f16_acc != 0) return TC2_ERR_INVALID_ARG;  // W17-2: strict .f32 accumulation only!
  const Bf16TmPtrs w = unpack_bf16_tm(bf16_sublayer, 0ULL);
  const TmFp8WeightPtrs q = unpack_tm_fp8_w(fp8_packed_out);
  const float qmax = 448.0f;
  tm_quant_weights_kernel<<<9, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      w.w1, w.wdx, w.wo3, w.wg3, w.wo_t,
      const_cast<uint8_t*>(q.w1_q), const_cast<uint8_t*>(q.wdx_t_q),
      const_cast<uint8_t*>(q.wo3_q), const_cast<uint8_t*>(q.wg3_q),
      const_cast<uint8_t*>(q.wo_t_q), const_cast<uint8_t*>(q.wg_raw_t_q),
      const_cast<float*>(q.sw1), const_cast<float*>(q.swdx_t),
      const_cast<float*>(q.swo3), const_cast<float*>(q.swg3),
      const_cast<float*>(q.swo_t), const_cast<float*>(q.swg_raw_t),
      qmax);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_tm_fwd_q(
    const void* z_in_v, void* z_out_v,
    const void* bf16_sublayer, const void* fp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    void* a_q_v, void* b_q_v, float* s_a_st, float* s_b_st, float* s_a, float* s_b,
    void* tri_q_v, float* s_tri_v, float* st_in_v, float* st_out_v, void* ps_v, void* gs_v,
    int L, int outgoing, int add_res, float eps_in, float eps_out,
    int use_f16_acc, int use_1ch_ctr, int stage_mask, void* stream_v) {
  using namespace tc2_fp8_v2_tm_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status arch_st = check_arch_sm120_fp8(dev);
  if (arch_st != TC2_OK) return arch_st;
  if (use_f16_acc != 0) return TC2_ERR_INVALID_ARG;  // W17-2: strict .f32 accumulation only!
  if (!z_in_v || !z_out_v || !bf16_sublayer || !fp8_packed_w ||
      !a_q_v || !b_q_v || !s_a_st || !s_b_st || !s_a || !s_b || !tri_q_v || !s_tri_v || !st_in_v ||
      L <= 0 || L > 2048 || (stage_mask & ~7) != 0) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!(eps_in >= 0.0f && isfinite(eps_in)) || !(eps_out >= 0.0f && isfinite(eps_out))) return TC2_ERR_INVALID_ARG;
  if (!ptr_aligned(z_in_v, 16ULL) || !ptr_aligned(z_out_v, 16ULL) ||
      !ptr_aligned(bf16_sublayer, 16ULL) || !ptr_aligned(fp8_packed_w, 16ULL) ||
      !ptr_aligned(a_q_v, 16ULL) || !ptr_aligned(b_q_v, 16ULL) || !ptr_aligned(tri_q_v, 16ULL) ||
      !ptr_aligned(s_a_st, 4ULL) || !ptr_aligned(s_b_st, 4ULL) || !ptr_aligned(s_a, 4ULL) || !ptr_aligned(s_b, 4ULL) ||
      !ptr_aligned(s_tri_v, 4ULL) || !ptr_aligned(st_in_v, 8ULL) ||
      (st_out_v && !ptr_aligned(st_out_v, 8ULL)) ||
      (keep_u8 && !ptr_aligned(keep_u8, 8ULL)) || (kr_ptr && !ptr_aligned(kr_ptr, 4ULL))) {
    return TC2_ERR_INVALID_ARG;
  }
  const int T = L * L;
  const int Lp32 = (L + 31) & ~31;
  const int n_st = (L + 127) >> 7, n_n32 = (L + 31) >> 5;
  const uint64_t z_bytes = static_cast<uint64_t>(T) * 128ULL * 2ULL;
  const uint64_t ab_bytes = 128ULL * L * Lp32;
  const uint64_t tri_bytes = 128ULL * T;
  const uint64_t st_bytes = static_cast<uint64_t>(T) * 8ULL;
  const uint64_t sst_bytes = 128ULL * n_st * L * 4ULL;
  const uint64_t srow_bytes = 128ULL * L * 4ULL;
  const uint64_t stri_bytes = static_cast<uint64_t>(L) * n_n32 * 128ULL * 4ULL;
  constexpr uint64_t kWlBytes = tc2::trunk::TriMulSm80Layout::kTotalBytes;
  if (ranges_overlap(z_out_v, z_bytes, z_in_v, z_bytes) ||
      ranges_overlap(z_out_v, z_bytes, bf16_sublayer, kWlBytes) ||
      ranges_overlap(z_out_v, z_bytes, fp8_packed_w, TmFp8PackedLayout::kTotalBytes) ||
      ranges_overlap(z_out_v, z_bytes, a_q_v, ab_bytes) ||
      ranges_overlap(z_out_v, z_bytes, b_q_v, ab_bytes) ||
      ranges_overlap(z_out_v, z_bytes, tri_q_v, tri_bytes) ||
      ranges_overlap(z_out_v, z_bytes, st_in_v, st_bytes) ||
      ranges_overlap(z_out_v, z_bytes, st_out_v, st_bytes) ||
      ranges_overlap(a_q_v, ab_bytes, b_q_v, ab_bytes) ||
      ranges_overlap(a_q_v, ab_bytes, z_in_v, z_bytes) ||
      ranges_overlap(b_q_v, ab_bytes, z_in_v, z_bytes) ||
      ranges_overlap(tri_q_v, tri_bytes, a_q_v, ab_bytes) ||
      ranges_overlap(tri_q_v, tri_bytes, b_q_v, ab_bytes) ||
      ranges_overlap(tri_q_v, tri_bytes, z_in_v, z_bytes) ||
      ranges_overlap(s_a_st, sst_bytes, s_b_st, sst_bytes) ||
      ranges_overlap(s_a, srow_bytes, s_b, srow_bytes) ||
      ranges_overlap(s_tri_v, stri_bytes, st_in_v, st_bytes) ||
      ranges_overlap(st_out_v, st_bytes, z_in_v, z_bytes) ||
      ranges_overlap(st_in_v, st_bytes, st_out_v, st_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const Bf16TmPtrs w = unpack_bf16_tm(bf16_sublayer, 0ULL);
  const TmFp8WeightPtrs q = unpack_tm_fp8_w(fp8_packed_w);
  const auto* z_in = static_cast<const bf*>(z_in_v);
  auto* z_out = static_cast<bf*>(z_out_v);
  auto* a_q = static_cast<uint8_t*>(a_q_v);
  auto* b_q = static_cast<uint8_t*>(b_q_v);
  auto* tri_q = static_cast<uint8_t*>(tri_q_v);
  auto* s_tri = s_tri_v;
  auto* st_in = reinterpret_cast<float2*>(st_in_v);
  auto* st_out = reinterpret_cast<float2*>(st_out_v);
  auto* ps = static_cast<bf*>(ps_v);
  auto* gs = static_cast<bf*>(gs_v);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  const float q128 = 448.0f;
  const float qk   = 448.0f;
  const bool out_b = (outgoing != 0);
  const bool has_drop = (keep_u8 != nullptr && kr_ptr != nullptr);
  const FastDiv fdL = FastDiv::make(L);

  if (stage_mask & 1) {
    constexpr size_t smem = (16 + 16 + 16) * 1024;
    const dim3 g(static_cast<unsigned>(L), static_cast<unsigned>(n_st));
    #define LK1S(OUT) \
      tm_fp8_v2_k1_strip_kernel<OUT, true, false><<<g, 256, smem, stream>>>( \
          z_in, q.w1_q, q.sw1, w.vb, seq_mask, a_q, b_q, s_a_st, s_b_st, s_a, s_b, st_in, L, Lp32, eps_in, q128, qk)
    if (out_b) LK1S(true); else LK1S(false);
    #undef LK1S
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  if (stage_mask & 2) {
    if (use_1ch_ctr && L <= 208) {
      const size_t smem = static_cast<size_t>(2) * L * Lp32;
      if (set_smem(tm_fp8_v2_ctr1ch_fwd_kernel<false>, dev, smem, stream) != cudaSuccess) return TC2_ERR_CUDA;
      tm_fp8_v2_ctr1ch_fwd_kernel<false><<<128, 256, smem, stream>>>(a_q, b_q, s_a_st, s_b_st, tri_q, s_tri, L, Lp32);
    } else if (L <= 192) {
      constexpr size_t smem = 16u * 1024u;
      const dim3 g(static_cast<unsigned>((L + 63) / 64), static_cast<unsigned>((L + 63) / 64), 128u);
      tm_fp8_v2_ctr_fwd_kernel<false><<<g, 256, smem, stream>>>(a_q, b_q, s_a_st, s_b_st, tri_q, s_tri, L, Lp32);
    } else {
      constexpr size_t smem = 48u * 1024u;
      const dim3 g(static_cast<unsigned>((L + 127) / 128), static_cast<unsigned>((L + 127) / 128), 128u);
      tm_fp8_v2_ctr_fwd_128_kernel<false><<<g, 256, smem, stream>>>(a_q, b_q, s_a_st, s_b_st, tri_q, s_tri, L, Lp32);
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  if (stage_mask & 4) {
    constexpr size_t smem = 48u * 1024u;
    const dim3 g(static_cast<unsigned>((T + 127) / 128));
    #define LK3(AR, HD) \
      tm_fp8_v2_k3_kernel<AR, HD, false><<<g, 256, smem, stream>>>( \
          tri_q, s_tri, z_in, q.wo3_q, q.wg3_q, q.swo3, q.swg3, w.eo, w.eg, st_in, \
          seq_mask, keep_u8, kr_ptr, z_out, ps, gs, st_out, T, L, eps_out, fdL, q128)
    if (add_res && has_drop) LK3(true, true);
    else if (add_res)        LK3(true, false);
    else if (has_drop)       LK3(false, true);
    else                     LK3(false, false);
    #undef LK3
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_tm_bwd_q(
    const void* z_in_v, const void* dy_v, void* dz_in_v,
    const void* bf16_sublayer, const void* fp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    const void* a_q_v, const void* b_q_v, const float* s_a_st, const float* s_b_st, const float* s_a, const float* s_b,
    const void* tri_q_v, const float* s_tri_v, const float* st_in_v, const float* st_out_v,
    const void* ps_v, const void* gs_v,
    void* ws_v, uint64_t ws_bytes,
    int L, int outgoing, int add_res, int add_dz,
    int use_f16_acc, int stage_mask, void* stream_v) {
  using namespace tc2_fp8_v2_tm_sm120a;
  (void)ps_v; (void)gs_v;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status arch_st = check_arch_sm120_fp8(dev);
  if (arch_st != TC2_OK) return arch_st;
  if (use_f16_acc != 0) return TC2_ERR_INVALID_ARG;  // W17-2: strict .f32 accumulation only!
  if (!z_in_v || !dy_v || !dz_in_v || !bf16_sublayer || !fp8_packed_w ||
      !a_q_v || !b_q_v || !s_a_st || !s_b_st || !s_a || !s_b || !tri_q_v || !s_tri_v || !st_in_v || !st_out_v || !ws_v ||
      L <= 0 || L > 2048 || (stage_mask & ~7) != 0) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!ptr_aligned(z_in_v, 16ULL) || !ptr_aligned(dy_v, 16ULL) || !ptr_aligned(dz_in_v, 16ULL) ||
      !ptr_aligned(bf16_sublayer, 16ULL) || !ptr_aligned(fp8_packed_w, 16ULL) ||
      !ptr_aligned(a_q_v, 16ULL) || !ptr_aligned(b_q_v, 16ULL) || !ptr_aligned(tri_q_v, 16ULL) ||
      !ptr_aligned(s_a_st, 4ULL) || !ptr_aligned(s_b_st, 4ULL) || !ptr_aligned(s_a, 4ULL) || !ptr_aligned(s_b, 4ULL) ||
      !ptr_aligned(s_tri_v, 4ULL) || !ptr_aligned(st_in_v, 8ULL) || !ptr_aligned(st_out_v, 8ULL) ||
      !ptr_aligned(ws_v, 256ULL) ||
      (keep_u8 && !ptr_aligned(keep_u8, 8ULL)) || (kr_ptr && !ptr_aligned(kr_ptr, 4ULL))) {
    return TC2_ERR_INVALID_ARG;
  }
  const int T = L * L;
  const int Lp32 = (L + 31) & ~31;
  const int Lp64 = (L + 63) & ~63;
  const int n_k64 = Lp64 >> 6;
  const int n_n32 = (L + 31) >> 5;
  const uint64_t z_bytes = static_cast<uint64_t>(T) * 128ULL * 2ULL;
  const uint64_t ab_bytes = 128ULL * L * Lp32;
  const uint64_t tri_bytes = 128ULL * T;
  constexpr uint64_t kWlBytes = tc2::trunk::TriMulSm80Layout::kTotalBytes;
  if (ranges_overlap(dz_in_v, z_bytes, z_in_v, z_bytes) ||
      ranges_overlap(dz_in_v, z_bytes, dy_v, z_bytes) ||
      ranges_overlap(dz_in_v, z_bytes, ws_v, ws_bytes) ||
      ranges_overlap(dz_in_v, z_bytes, bf16_sublayer, kWlBytes) ||
      ranges_overlap(dz_in_v, z_bytes, fp8_packed_w, TmFp8PackedLayout::kTotalBytes) ||
      ranges_overlap(ws_v, ws_bytes, z_in_v, z_bytes) ||
      ranges_overlap(ws_v, ws_bytes, dy_v, z_bytes) ||
      ranges_overlap(ws_v, ws_bytes, a_q_v, ab_bytes) ||
      ranges_overlap(ws_v, ws_bytes, b_q_v, ab_bytes) ||
      ranges_overlap(ws_v, ws_bytes, tri_q_v, tri_bytes) ||
      ranges_overlap(ws_v, ws_bytes, bf16_sublayer, kWlBytes) ||
      ranges_overlap(ws_v, ws_bytes, fp8_packed_w, TmFp8PackedLayout::kTotalBytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  bool ok = true;
  Bump b{static_cast<uint8_t*>(ws_v), ws_bytes, 0ULL};
  uint8_t* dt_q    = b.take<uint8_t>(static_cast<uint64_t>(128) * L * Lp64, &ok);
  float* s_dt      = b.take<float>(static_cast<uint64_t>(128) * n_k64 * Lp64, &ok);
  bf* dxn_g        = b.take<bf>(static_cast<uint64_t>(T) * 128, &ok);
  uint8_t* dA_q    = b.take<uint8_t>(static_cast<uint64_t>(128) * T, &ok);
  uint8_t* dB_q    = b.take<uint8_t>(static_cast<uint64_t>(128) * T, &ok);
  float* s_dA      = b.take<float>(static_cast<uint64_t>(L) * n_n32 * 128, &ok);
  float* s_dB      = b.take<float>(static_cast<uint64_t>(L) * n_n32 * 128, &ok);
  uint8_t* a_t_q   = b.take<uint8_t>(static_cast<uint64_t>(128) * Lp64 * Lp64, &ok);
  uint8_t* b_t_q   = b.take<uint8_t>(static_cast<uint64_t>(128) * Lp64 * Lp64, &ok);
  float* s_bt      = b.take<float>(static_cast<uint64_t>(128) * n_k64 * Lp64, &ok);
  uint8_t* dt_t_q  = b.take<uint8_t>(static_cast<uint64_t>(128) * Lp64 * Lp64, &ok);
  float* s_at      = b.take<float>(static_cast<uint64_t>(128) * n_k64 * Lp64, &ok);
  float* s_dt_t    = b.take<float>(static_cast<uint64_t>(128) * n_k64 * Lp64, &ok);
  if (!ok) return TC2_ERR_OOM;

  const Bf16TmPtrs w = unpack_bf16_tm(bf16_sublayer, 0ULL);
  const TmFp8WeightPtrs q = unpack_tm_fp8_w(fp8_packed_w);
  const auto* z_in = static_cast<const bf*>(z_in_v);
  const auto* dy = static_cast<const bf*>(dy_v);
  auto* dz_in = static_cast<bf*>(dz_in_v);
  const auto* tri_q = static_cast<const uint8_t*>(tri_q_v);
  const auto* s_tri = s_tri_v;
  const auto* st_in = reinterpret_cast<const float2*>(st_in_v);
  const auto* st_out = reinterpret_cast<const float2*>(st_out_v);
  const auto* a_q = static_cast<const uint8_t*>(a_q_v);
  const auto* b_q = static_cast<const uint8_t*>(b_q_v);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  const float q128 = 448.0f;
  const float qk   = 448.0f;
  const bool has_drop = (keep_u8 != nullptr && kr_ptr != nullptr);
  const bool out_b = (outgoing != 0);
  const FastDiv fdL = FastDiv::make(L);

  if (stage_mask & 1) {
    constexpr size_t smem = 48u * 1024u;
    const dim3 g(static_cast<unsigned>(n_k64), static_cast<unsigned>(L));
    #define LB1R(HD) \
      tm_fp8_v2_b1_recomp_kernel<HD, false><<<g, 256, smem, stream>>>( \
          dy, z_in, tri_q, s_tri, q.wo3_q, q.wg3_q, q.wo_t_q, q.wg_raw_t_q, \
          q.swo3, q.swg3, q.swo_t, q.swg_raw_t, w.eo, w.eg, w.spx, w.eo2, w.go, \
          st_in, st_out, seq_mask, keep_u8, kr_ptr, dt_q, s_dt, dxn_g, T, L, fdL, q128)
    if (has_drop) LB1R(true); else LB1R(false);
    #undef LB1R
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  if (stage_mask & 2) {
    const dim3 gt(static_cast<unsigned>(n_k64), static_cast<unsigned>(n_k64), 256u);
    tm_trans_ab_s_kernel<<<gt, 256, 0, stream>>>(a_q, b_q, s_a_st, s_b_st, a_t_q, b_t_q, s_at, s_bt, L, Lp32, Lp64, qk);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    const dim3 gq(static_cast<unsigned>(n_k64), static_cast<unsigned>(n_k64), 128u);
    tm_trans_dt_only_kernel<<<gq, 256, 0, stream>>>(dt_q, s_dt, dt_t_q, s_dt_t, L, Lp64, qk);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    constexpr size_t smem = 48u * 1024u;
    const dim3 g(static_cast<unsigned>((Lp64 + 127) / 128), static_cast<unsigned>((Lp64 + 127) / 128), 256u);
    tm_fp8_v2_ctr_bwd_128_v2_kernel<false><<<g, 256, smem, stream>>>(
        dt_q, s_dt, dt_t_q, s_dt_t, a_t_q, b_t_q, s_at, s_bt, dA_q, dB_q, s_dA, s_dB, L, Lp64);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  if (stage_mask & 4) {
    constexpr size_t smem = 48u * 1024u;
    const dim3 g(static_cast<unsigned>((T + 127) / 128));
    #define LB7(OUT, AR, AD) \
      tm_fp8_v2_b7_kernel<OUT, AR, AD, false><<<g, 256, smem, stream>>>( \
          z_in, dA_q, dB_q, s_dA, s_dB, dxn_g, dy, q.w1_q, q.wdx_t_q, q.sw1, q.swdx_t, w.vb, w.gi, \
          st_in, seq_mask, dz_in, T, L, fdL, q128)
    if (out_b) {
      if (add_res && add_dz) LB7(true, true, true);
      else if (add_res)      LB7(true, true, false);
      else if (add_dz)       LB7(true, false, true);
      else                   LB7(true, false, false);
    } else {
      if (add_res && add_dz) LB7(false, true, true);
      else if (add_res)      LB7(false, true, false);
      else if (add_dz)       LB7(false, false, true);
      else                   LB7(false, false, false);
    }
    #undef LB7
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

}  // extern "C"

#else  // defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 89)

extern "C" {

TC2_EXPORT uint64_t tc2_trunk_fp8_v2_sm120a_tm_packed_bytes() { return 0ULL; }
TC2_EXPORT int tc2_trunk_fp8_v2_sm120a_tm_enabled() { return 0; }
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_tm_warmup(int) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT uint64_t tc2_trunk_fp8_v2_sm120a_tm_fwd_ws_bytes(int) { return 0ULL; }
TC2_EXPORT uint64_t tc2_trunk_fp8_v2_sm120a_tm_bwd_ws_bytes(int) { return 0ULL; }
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_tm_quant_weights(const void*, void*, int, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_tm_fwd_q(const void*, void*, const void*, const void*, const uint8_t*, const uint8_t*, const float*, void*, void*, float*, float*, float*, float*, void*, float*, float*, float*, void*, void*, int, int, int, float, float, int, int, int, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_tm_bwd_q(const void*, const void*, void*, const void*, const void*, const uint8_t*, const uint8_t*, const float*, const void*, const void*, const float*, const float*, const float*, const float*, const void*, const float*, const float*, const float*, const void*, const void*, void*, uint64_t, int, int, int, int, int, int, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }

}  // extern "C"

#endif  // !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89)
