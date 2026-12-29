// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Wave 5 Strictly Opt-In FP8 E4M3 TriMul V2 Translation Unit (Hopper sm_90a).
// Unique namespace tc2_fp8_v2_tm_sm90a (zero duplicate symbols in single DSO).
// Strictly gated behind BC2_CUDA_FP8=1 (default 0) and __CUDA_ARCH__ >= 900.
// Zero cudaMalloc / cudaFree / ScratchPool; 100% CMDBUF=1 capture-safe!

#include <cuda_bf16.h>
#include "afm_env.hpp"
#include <cuda_runtime.h>
#include <stdint.h>

#include <atomic>
#include <cstdlib>
#include <mutex>

#include "abi/tc2_arch_ops.h"
#include "abi/tc2_weights_abi.h"
#include "core/tc2_weight_layout.hpp"
#include "kernels/sm90a/trimul_fp8_v2_sm90a.cuh"

namespace tc2_fp8_v2_tm_sm90a {
namespace {

inline bool fp8_env_enabled() noexcept {
  const char* v = ariax_formers::afm_getenv("AFM_FP8", "BC2_CUDA_FP8");
  return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

inline int cached_sm_count(int dev) noexcept {
  static std::atomic<int> s_sm[16]{};
  if (dev >= 0 && dev < 16) {
    int v = s_sm[dev].load(std::memory_order_acquire);
    if (v > 0) return v;
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
      s_sm[dev].store(sm, std::memory_order_release);
      return sm;
    }
  }
  return 132;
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
inline Tc2Status check_arch_sm90_fp8(int dev) noexcept {
  if (dev < 0) { if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA; }
  const int cc = cached_device_cc(dev);
  if (cc < 0) return TC2_ERR_CUDA;
  return (cc == 90) ? TC2_OK : TC2_ERR_UNSUPPORTED_ARCH;
}

struct Bf16TmSm90Ptrs {
  const bf* w1; const bf* wt5; const bf* wo; const bf* wgo;
  const float* bg_bias; const float* bp_bias; const float* bo_bias; const float* bgo_bias;
  const float* gi; const float* bi; const float* go; const float* bo_ln;
};

__host__ inline Bf16TmSm90Ptrs unpack_bf16_tm_sm90(const void* slab_base, uint64_t off) {
  using WL = tc2::trunk::TriMulSm90Layout;
  const uint8_t* p = static_cast<const uint8_t*>(slab_base) + off;
  return {
      reinterpret_cast<const bf*>(p + WL::kW1),
      reinterpret_cast<const bf*>(p + WL::kWt5),
      reinterpret_cast<const bf*>(p + WL::kWo),
      reinterpret_cast<const bf*>(p + WL::kWgo),
      reinterpret_cast<const float*>(p + WL::kBgBias),
      reinterpret_cast<const float*>(p + WL::kBpBias),
      reinterpret_cast<const float*>(p + WL::kBoBias),
      reinterpret_cast<const float*>(p + WL::kBgoBias),
      reinterpret_cast<const float*>(p + WL::kGi),
      reinterpret_cast<const float*>(p + WL::kBi),
      reinterpret_cast<const float*>(p + WL::kGo),
      reinterpret_cast<const float*>(p + WL::kBoLn)};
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
  uint8_t* base; uint64_t cap; uint64_t cur;
  template <typename T>
  T* take(uint64_t count, bool* ok) noexcept {
    const uint64_t bytes = align256(count * sizeof(T));
    if (!base || cur + bytes > cap) { *ok = false; return nullptr; }
    T* p = reinterpret_cast<T*>(base + cur);
    cur += bytes;
    return p;
  }
};

static constexpr size_t kSmemK1 = 65536u + 16384u + 16384u + 4096u;     // 100.0 KiB (2 CTAs/SM, ALL w1_q + sParams!)
static constexpr size_t kSmemK1_1xL = 65536u + 32768u + 8192u + 4096u + 1024u + 2048u; // 111.0 KiB (2 CTAs/SM, L<=256 fused 1xL!)
static constexpr size_t kSmemK3 = 32768u + 16384u + 16384u + 2048u + 16384u; // 82.0 KiB (2 CTAs/SM + sParams + sOut!)
static constexpr size_t kSmemB1 = 65536u + 32768u + 11264u + 4608u;      // 111.5 KiB (2 CTAs/SM, ALL 4 weights + sParams!)
static constexpr size_t kSmemB7 = 32768u + 32768u + 8192u + 32768u + 6656u; // 110.5 KiB (2 CTAs/SM = 4 WGs/SM!)

}  // namespace
}  // namespace tc2_fp8_v2_tm_sm90a

extern "C" {

TC2_EXPORT uint64_t tc2_trunk_fp8_v2_sm90a_tm_packed_bytes() {
  return tc2_fp8_v2_tm_sm90a::TmFp8PackedLayout::kTotalBytes;
}

TC2_EXPORT int tc2_trunk_fp8_v2_sm90a_tm_enabled() {
  return tc2_fp8_v2_tm_sm90a::fp8_env_enabled() ? 1 : 0;
}

TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm90a_tm_warmup(int dev) {
  using namespace tc2_fp8_v2_tm_sm90a;
  if (!fp8_env_enabled()) return TC2_OK;
  if (dev < 0) { if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA; }
  const Tc2Status arch_st = check_arch_sm90_fp8(dev);
  if (arch_st != TC2_OK) return arch_st;
  auto chk = [](cudaError_t e) { return e == cudaSuccess; };
  if (!chk(set_smem(tm90_k1_strip_kernel<true, true>, dev, kSmemK1, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_k1_strip_kernel<false, true>, dev, kSmemK1, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_k1_1xl_pers_kernel<true, true>, dev, kSmemK1_1xL, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_k1_1xl_pers_kernel<false, true>, dev, kSmemK1_1xL, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_ctr_128x128x128_1xl_kernel<false>, dev, 65536u, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_ctr_128x128x128_1xl_kernel<true>, dev, 65536u, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_ctr_fwd_1ch_kernel, dev, 131072u, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_ctr_fwd_1ch_tma_kernel, dev, 151552u, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_ctr_bwd_1ch_fused_tma_kernel, dev, 208896u, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_ctr_bwd_1wave_kernel, dev, 106496u, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_k3_pers_kernel<true, false>, dev, kSmemK3, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_k3_pers_kernel<true, true>, dev, kSmemK3, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_k3_pers_kernel<false, false>, dev, kSmemK3, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_k3_pers_kernel<false, true>, dev, kSmemK3, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_b1_recomp_pers_kernel<false>, dev, kSmemB1, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_b1_recomp_pers_kernel<true>, dev, kSmemB1, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_b7_pers_kernel<true, true, false>, dev, kSmemB7, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_b7_pers_kernel<true, true, true>, dev, kSmemB7, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_b7_pers_kernel<true, false, false>, dev, kSmemB7, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_b7_pers_kernel<true, false, true>, dev, kSmemB7, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_b7_pers_kernel<false, true, false>, dev, kSmemB7, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_b7_pers_kernel<false, true, true>, dev, kSmemB7, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_b7_pers_kernel<false, false, false>, dev, kSmemB7, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm90_b7_pers_kernel<false, false, true>, dev, kSmemB7, nullptr, true))) return TC2_ERR_CUDA;
  return TC2_OK;
}

TC2_EXPORT uint64_t tc2_trunk_fp8_v2_sm90a_tm_fwd_ws_bytes(int L) {
  if (L <= 0 || L > 640) return 0ULL;
  const uint64_t Lp64 = (static_cast<uint64_t>(L) + 63ULL) & ~63ULL;
  const uint64_t n_st = static_cast<uint64_t>((L + 127) >> 7);
  const uint64_t n_n32 = static_cast<uint64_t>((L + 31) >> 5);
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  using tc2_fp8_v2_tm_sm90a::align256;
  return align256(2ULL * 128ULL * L * Lp64) +
         align256(2ULL * 128ULL * n_st * L * 4ULL) +
         align256(128ULL * T) +
         align256(static_cast<uint64_t>(L) * n_n32 * 128ULL * 4ULL) +
         align256(T * 8ULL);
}

TC2_EXPORT uint64_t tc2_trunk_fp8_v2_sm90a_tm_bwd_ws_bytes(int L) {
  if (L <= 0 || L > 640) return 0ULL;
  const uint64_t T = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t Lp64 = (static_cast<uint64_t>(L) + 63ULL) & ~63ULL;
  const uint64_t n_k64 = Lp64 >> 6;
  const uint64_t n_n32 = static_cast<uint64_t>((L + 31) >> 5);
  using tc2_fp8_v2_tm_sm90a::align256;
  return align256(128ULL * static_cast<uint64_t>(L) * Lp64) +
         align256(128ULL * n_k64 * Lp64 * 4ULL) +
         align256(T * 128ULL * 2ULL) +
         align256(128ULL * T) +
         align256(128ULL * T) +
         align256(static_cast<uint64_t>(L) * n_n32 * 128ULL * 4ULL) +
         align256(static_cast<uint64_t>(L) * n_n32 * 128ULL * 4ULL) +
         align256(3ULL * 128ULL * Lp64 * Lp64) +
         align256(3ULL * 128ULL * n_k64 * Lp64 * 4ULL);
}

TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm90a_tm_quant_weights(
    const void* bf16_sublayer, void* fp8_packed_out, void* stream_v) {
  using namespace tc2_fp8_v2_tm_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status arch_st = check_arch_sm90_fp8(-1);
  if (arch_st != TC2_OK) return arch_st;
  if (!bf16_sublayer || !fp8_packed_out) return TC2_ERR_INVALID_ARG;
  if (!ptr_aligned(bf16_sublayer, 16ULL) || !ptr_aligned(fp8_packed_out, 16ULL))
    return TC2_ERR_INVALID_ARG;
  constexpr uint64_t kWlBytes = tc2::trunk::TriMulSm90Layout::kTotalBytes;
  if (!range_valid(bf16_sublayer, kWlBytes) || !range_valid(fp8_packed_out, TmFp8PackedLayout::kTotalBytes) ||
      ranges_overlap(bf16_sublayer, kWlBytes, fp8_packed_out, TmFp8PackedLayout::kTotalBytes))
    return TC2_ERR_INVALID_ARG;
  const Bf16TmSm90Ptrs w = unpack_bf16_tm_sm90(bf16_sublayer, 0ULL);
  const TmFp8WeightPtrs q = unpack_tm_fp8_w(fp8_packed_out);
  tm90_quant_weights_kernel<<<9, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      w.w1, w.wt5, w.wo, w.wgo, w.bg_bias, w.bp_bias, w.bo_bias, w.bgo_bias,
      w.gi, w.bi, w.go, w.bo_ln,
      const_cast<uint8_t*>(q.w1_q), const_cast<uint8_t*>(q.wdx_t_q),
      const_cast<uint8_t*>(q.wo3_q), const_cast<uint8_t*>(q.wg3_q),
      const_cast<uint8_t*>(q.wo_t_q), const_cast<uint8_t*>(q.wg_raw_t_q),
      const_cast<float*>(q.sw1), const_cast<float*>(q.swdx_t),
      const_cast<float*>(q.swo3), const_cast<float*>(q.swg3),
      const_cast<float*>(q.swo_t), const_cast<float*>(q.swg_raw_t),
      const_cast<float*>(q.vb), const_cast<float*>(q.eo), const_cast<float*>(q.eg),
      const_cast<float*>(q.spx), const_cast<float*>(q.eo2),
      const_cast<float*>(q.gi), const_cast<float*>(q.go));
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm90a_tm_fwd_q(
    const void* z_in_v, void* z_out_v,
    const void* bf16_sublayer, const void* fp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    void* a_q_v, void* b_q_v, float* s_a_st, float* s_b_st,
    void* tri_q_v, float* s_tri_v, float* st_in_v, float* st_out_v,
    int L, int outgoing, int add_res, float eps_in, float eps_out,
    int use_1ch_ctr, int stage_mask, void* stream_v) {
  using namespace tc2_fp8_v2_tm_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status arch_st = check_arch_sm90_fp8(dev);
  if (arch_st != TC2_OK) return arch_st;
  (void)bf16_sublayer;  // Folded vb/eo/eg live inside fp8_packed_w (from TriMulSm90Layout).
  if (!z_in_v || !z_out_v || !fp8_packed_w ||
      !a_q_v || !b_q_v || !s_a_st || !s_b_st || !tri_q_v || !s_tri_v || !st_in_v ||
      L <= 0 || L > 640 || (stage_mask & ~7) != 0) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!(eps_in >= 0.0f && isfinite(eps_in)) || !(eps_out >= 0.0f && isfinite(eps_out))) return TC2_ERR_INVALID_ARG;
  if (!ptr_aligned(z_in_v, 16ULL) || !ptr_aligned(z_out_v, 16ULL) ||
      !ptr_aligned(fp8_packed_w, 16ULL) ||
      !ptr_aligned(a_q_v, 16ULL) || !ptr_aligned(b_q_v, 16ULL) || !ptr_aligned(tri_q_v, 16ULL) ||
      !ptr_aligned(s_a_st, 4ULL) || !ptr_aligned(s_b_st, 4ULL) || !ptr_aligned(s_tri_v, 4ULL) ||
      !ptr_aligned(st_in_v, 8ULL) || (st_out_v && !ptr_aligned(st_out_v, 8ULL)) ||
      (keep_u8 && !ptr_aligned(keep_u8, 2ULL)) || (kr_ptr && !ptr_aligned(kr_ptr, 4ULL))) {
    return TC2_ERR_INVALID_ARG;
  }
  const int T = L * L, Lp64 = (L + 63) & ~63, n_st = (L + 127) >> 7, n_n32 = (L + 31) >> 5;
  const uint64_t z_bytes = static_cast<uint64_t>(T) * 128ULL * 2ULL;
  const uint64_t ab_bytes = 128ULL * L * Lp64;
  const uint64_t tri_bytes = 128ULL * T;
  const uint64_t st_bytes = static_cast<uint64_t>(T) * 8ULL;
  const uint64_t sst_bytes = 128ULL * n_st * L * 4ULL;
  const uint64_t stri_bytes = static_cast<uint64_t>(L) * n_n32 * 128ULL * 4ULL;
  if (ranges_overlap(z_out_v, z_bytes, z_in_v, z_bytes) ||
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
      ranges_overlap(s_a_st, sst_bytes, s_b_st, sst_bytes) ||
      ranges_overlap(s_tri_v, stri_bytes, st_in_v, st_bytes) ||
      ranges_overlap(st_in_v, st_bytes, st_out_v, st_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const TmFp8WeightPtrs q = unpack_tm_fp8_w(fp8_packed_w);
  const auto* z_in = static_cast<const bf*>(z_in_v);
  auto* z_out = static_cast<bf*>(z_out_v);
  auto* a_q = static_cast<uint8_t*>(a_q_v);
  auto* b_q = static_cast<uint8_t*>(b_q_v);
  auto* tri_q = static_cast<uint8_t*>(tri_q_v);
  auto* st_in = reinterpret_cast<float2*>(st_in_v);
  auto* st_out = reinterpret_cast<float2*>(st_out_v);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  const bool out_b = (outgoing != 0);
  const bool has_drop = (keep_u8 != nullptr && kr_ptr != nullptr);
  const FastDiv fdL = FastDiv::make(L);
  const int sms = cached_sm_count(dev);

  if (stage_mask & 1) {
    if (L <= 256) {
      const unsigned n_cta = static_cast<unsigned>(L < sms * 2 ? L : sms * 2);
      if (out_b) {
        if (set_smem(tm90_k1_1xl_pers_kernel<true, true>, dev, kSmemK1_1xL, stream) != cudaSuccess) return TC2_ERR_CUDA;
        tm90_k1_1xl_pers_kernel<true, true><<<n_cta, 256, kSmemK1_1xL, stream>>>(
            z_in, q.w1_q, q.sw1, q.vb, seq_mask, a_q, b_q, s_a_st, s_b_st, st_in, L, Lp64, eps_in);
      } else {
        if (set_smem(tm90_k1_1xl_pers_kernel<false, true>, dev, kSmemK1_1xL, stream) != cudaSuccess) return TC2_ERR_CUDA;
        tm90_k1_1xl_pers_kernel<false, true><<<n_cta, 256, kSmemK1_1xL, stream>>>(
            z_in, q.w1_q, q.sw1, q.vb, seq_mask, a_q, b_q, s_a_st, s_b_st, st_in, L, Lp64, eps_in);
      }
      if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    } else {
      const int n_tasks = L * n_st;
      const unsigned n_cta = static_cast<unsigned>(n_tasks < sms * 2 ? n_tasks : sms * 2);
      if (out_b) {
        if (set_smem(tm90_k1_strip_kernel<true, true>, dev, kSmemK1, stream) != cudaSuccess) return TC2_ERR_CUDA;
        tm90_k1_strip_kernel<true, true><<<n_cta, 256, kSmemK1, stream>>>(
            z_in, q.w1_q, q.sw1, q.vb, seq_mask, a_q, b_q, s_a_st, s_b_st, st_in, L, Lp64, eps_in);
      } else {
        if (set_smem(tm90_k1_strip_kernel<false, true>, dev, kSmemK1, stream) != cudaSuccess) return TC2_ERR_CUDA;
        tm90_k1_strip_kernel<false, true><<<n_cta, 256, kSmemK1, stream>>>(
            z_in, q.w1_q, q.sw1, q.vb, seq_mask, a_q, b_q, s_a_st, s_b_st, st_in, L, Lp64, eps_in);
      }
      if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
      if (n_st > 1) {
        const dim3 gr(static_cast<unsigned>((L + 7) >> 3), 256u);
        tm90_rescale_ab_1xl_kernel<<<gr, 256, 0, stream>>>(a_q, b_q, s_a_st, s_b_st, L, Lp64);
        if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
      }
    }
  }

  if (stage_mask & 2) {
    if (use_1ch_ctr == 1 && L <= 256) {
      const int n_k64 = Lp64 >> 6;
      const uint64_t dims[3] = {static_cast<uint64_t>(Lp64), static_cast<uint64_t>(L), 128ULL};
      const uint64_t str[2] = {static_cast<uint64_t>(Lp64), static_cast<uint64_t>(L) * static_cast<uint64_t>(Lp64)};
      const uint32_t box[3] = {64u, 64u, 1u};
      CUtensorMap amap, bmap;
      if (!make_u8_map<3>(&amap, a_q, dims, str, box, CU_TENSOR_MAP_SWIZZLE_64B) ||
          !make_u8_map<3>(&bmap, b_q, dims, str, box, CU_TENSOR_MAP_SWIZZLE_64B))
        return TC2_ERR_CUDA;
      const size_t smem = static_cast<size_t>(2) * n_k64 * Lp64 * 64 + 16384u + 4096u;
      if (set_smem(tm90_ctr_fwd_1ch_tma_kernel, dev, smem, stream) != cudaSuccess) return TC2_ERR_CUDA;
      tm90_ctr_fwd_1ch_tma_kernel<<<128, 512, smem, stream>>>(amap, bmap, s_a_st, s_b_st, tri_q, s_tri_v, L, Lp64);
    } else if (use_1ch_ctr == 2 && L <= 256) {
      const int n_k64 = Lp64 >> 6;
      const size_t smem = static_cast<size_t>(2) * n_k64 * Lp64 * 64;
      if (set_smem(tm90_ctr_fwd_1ch_kernel, dev, smem, stream) != cudaSuccess) return TC2_ERR_CUDA;
      tm90_ctr_fwd_1ch_kernel<<<128, 512, smem, stream>>>(a_q, b_q, s_a_st, s_b_st, tri_q, s_tri_v, L, Lp64);
    } else {
      constexpr size_t smem = 65536u;
      if (set_smem(tm90_ctr_128x128x128_1xl_kernel<false>, dev, smem, stream) != cudaSuccess) return TC2_ERR_CUDA;
      const dim3 g(static_cast<unsigned>((Lp64 + 127) / 128), static_cast<unsigned>((Lp64 + 127) / 128), 128u);
      tm90_ctr_128x128x128_1xl_kernel<false><<<g, 256, smem, stream>>>(
          a_q, b_q, s_a_st, s_b_st, nullptr, nullptr, nullptr, nullptr, tri_q, nullptr, s_tri_v, nullptr, L, Lp64);
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  if (stage_mask & 4) {
    const int n_tiles = (T + 63) >> 6;
    const unsigned n_cta = static_cast<unsigned>((n_tiles + 1) / 2 < sms * 2 ? (n_tiles + 1) / 2 : sms * 2);
    #define LK3_90(AR, HD) do { \
      if (set_smem(tm90_k3_pers_kernel<AR, HD>, dev, kSmemK3, stream) != cudaSuccess) return TC2_ERR_CUDA; \
      tm90_k3_pers_kernel<AR, HD><<<n_cta, 256, kSmemK3, stream>>>( \
          tri_q, s_tri_v, z_in, q.wo3_q, q.wg3_q, q.swo3, q.swg3, q.eo, q.eg, st_in, \
          seq_mask, keep_u8, kr_ptr, z_out, st_out, T, L, eps_out, fdL); \
    } while (0)
    if (add_res && has_drop) LK3_90(true, true);
    else if (add_res)        LK3_90(true, false);
    else if (has_drop)       LK3_90(false, true);
    else                     LK3_90(false, false);
    #undef LK3_90
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm90a_tm_bwd_q(
    const void* z_in_v, const void* dy_v, void* dz_in_v,
    const void* bf16_sublayer, const void* fp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    const void* a_q_v, const void* b_q_v, const float* s_a_st, const float* s_b_st,
    const void* tri_q_v, const float* s_tri_v, const float* st_in_v, const float* st_out_v,
    void* ws_v, uint64_t ws_bytes,
    int L, int outgoing, int add_res, int add_dz,
    int stage_mask, void* stream_v) {
  using namespace tc2_fp8_v2_tm_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status arch_st = check_arch_sm90_fp8(dev);
  if (arch_st != TC2_OK) return arch_st;
  (void)bf16_sublayer;  // Folded vb/eo/eg/spx/eo2/gi/go live inside fp8_packed_w (from TriMulSm90Layout).
  if (!z_in_v || !dy_v || !dz_in_v || !fp8_packed_w ||
      !a_q_v || !b_q_v || !s_a_st || !s_b_st || !tri_q_v || !s_tri_v || !st_in_v || !st_out_v || !ws_v ||
      L <= 0 || L > 640 || (stage_mask & ~7) != 0) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!ptr_aligned(z_in_v, 16ULL) || !ptr_aligned(dy_v, 16ULL) || !ptr_aligned(dz_in_v, 16ULL) ||
      !ptr_aligned(fp8_packed_w, 16ULL) ||
      !ptr_aligned(a_q_v, 16ULL) || !ptr_aligned(b_q_v, 16ULL) || !ptr_aligned(tri_q_v, 16ULL) ||
      !ptr_aligned(s_a_st, 4ULL) || !ptr_aligned(s_b_st, 4ULL) || !ptr_aligned(s_tri_v, 4ULL) ||
      !ptr_aligned(st_in_v, 8ULL) || !ptr_aligned(st_out_v, 8ULL) || !ptr_aligned(ws_v, 256ULL) ||
      (keep_u8 && !ptr_aligned(keep_u8, 2ULL)) || (kr_ptr && !ptr_aligned(kr_ptr, 4ULL))) {
    return TC2_ERR_INVALID_ARG;
  }
  const int T = L * L, Lp64 = (L + 63) & ~63, n_k64 = Lp64 >> 6, n_n32 = (L + 31) >> 5;
  const uint64_t z_bytes = static_cast<uint64_t>(T) * 128ULL * 2ULL;
  const uint64_t ab_bytes = 128ULL * L * Lp64;
  const uint64_t tri_bytes = 128ULL * T;
  if (ranges_overlap(dz_in_v, z_bytes, z_in_v, z_bytes) ||
      ranges_overlap(dz_in_v, z_bytes, dy_v, z_bytes) ||
      ranges_overlap(dz_in_v, z_bytes, ws_v, ws_bytes) ||
      ranges_overlap(dz_in_v, z_bytes, fp8_packed_w, TmFp8PackedLayout::kTotalBytes) ||
      ranges_overlap(ws_v, ws_bytes, z_in_v, z_bytes) ||
      ranges_overlap(ws_v, ws_bytes, dy_v, z_bytes) ||
      ranges_overlap(ws_v, ws_bytes, a_q_v, ab_bytes) ||
      ranges_overlap(ws_v, ws_bytes, b_q_v, ab_bytes) ||
      ranges_overlap(ws_v, ws_bytes, tri_q_v, tri_bytes) ||
      ranges_overlap(ws_v, ws_bytes, fp8_packed_w, TmFp8PackedLayout::kTotalBytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  bool ok = true;
  Bump b{static_cast<uint8_t*>(ws_v), ws_bytes, 0ULL};
  uint8_t* dt_q   = b.take<uint8_t>(static_cast<uint64_t>(128) * L * Lp64, &ok);
  float* s_dt     = b.take<float>(static_cast<uint64_t>(128) * n_k64 * Lp64, &ok);
  bf* dxn_g       = b.take<bf>(static_cast<uint64_t>(T) * 128, &ok);
  uint8_t* dA_q   = b.take<uint8_t>(static_cast<uint64_t>(128) * T, &ok);
  uint8_t* dB_q   = b.take<uint8_t>(static_cast<uint64_t>(128) * T, &ok);
  float* s_dA     = b.take<float>(static_cast<uint64_t>(L) * n_n32 * 128, &ok);
  float* s_dB     = b.take<float>(static_cast<uint64_t>(L) * n_n32 * 128, &ok);
  uint8_t* a_t_q  = b.take<uint8_t>(static_cast<uint64_t>(128) * Lp64 * Lp64, &ok);
  uint8_t* b_t_q  = b.take<uint8_t>(static_cast<uint64_t>(128) * Lp64 * Lp64, &ok);
  uint8_t* dt_t_q = b.take<uint8_t>(static_cast<uint64_t>(128) * Lp64 * Lp64, &ok);
  float* s_at     = b.take<float>(static_cast<uint64_t>(128) * n_k64 * Lp64, &ok);
  float* s_bt     = b.take<float>(static_cast<uint64_t>(128) * n_k64 * Lp64, &ok);
  float* s_dt_t   = b.take<float>(static_cast<uint64_t>(128) * n_k64 * Lp64, &ok);
  if (!ok) return TC2_ERR_OOM;

  const TmFp8WeightPtrs q = unpack_tm_fp8_w(fp8_packed_w);
  const auto* z_in = static_cast<const bf*>(z_in_v);
  const auto* dy = static_cast<const bf*>(dy_v);
  auto* dz_in = static_cast<bf*>(dz_in_v);
  const auto* tri_q = static_cast<const uint8_t*>(tri_q_v);
  const auto* st_in = reinterpret_cast<const float2*>(st_in_v);
  const auto* st_out = reinterpret_cast<const float2*>(st_out_v);
  const auto* a_q = static_cast<const uint8_t*>(a_q_v);
  const auto* b_q = static_cast<const uint8_t*>(b_q_v);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  const bool has_drop = (keep_u8 != nullptr && kr_ptr != nullptr);
  const bool out_b = (outgoing != 0);
  const FastDiv fdL = FastDiv::make(L);
  const int sms = cached_sm_count(dev);

  if (stage_mask & 1) {
    const int n_tiles = L * n_k64;
    const unsigned n_cta = static_cast<unsigned>((n_tiles + 1) / 2 < sms * 2 ? (n_tiles + 1) / 2 : sms * 2);
    if (has_drop) {
      if (set_smem(tm90_b1_recomp_pers_kernel<true>, dev, kSmemB1, stream) != cudaSuccess) return TC2_ERR_CUDA;
      tm90_b1_recomp_pers_kernel<true><<<n_cta, 256, kSmemB1, stream>>>(
          dy, z_in, tri_q, s_tri_v, q.wo3_q, q.wg3_q, q.wo_t_q, q.wg_raw_t_q,
          q.swo3, q.swg3, q.swo_t, q.swg_raw_t, q.eo, q.eg, q.spx, q.eo2, q.go,
          st_in, st_out, seq_mask, keep_u8, kr_ptr, dt_q, s_dt, dxn_g, L, Lp64, n_k64);
    } else {
      if (set_smem(tm90_b1_recomp_pers_kernel<false>, dev, kSmemB1, stream) != cudaSuccess) return TC2_ERR_CUDA;
      tm90_b1_recomp_pers_kernel<false><<<n_cta, 256, kSmemB1, stream>>>(
          dy, z_in, tri_q, s_tri_v, q.wo3_q, q.wg3_q, q.wo_t_q, q.wg_raw_t_q,
          q.swo3, q.swg3, q.swo_t, q.swg_raw_t, q.eo, q.eg, q.spx, q.eo2, q.go,
          st_in, st_out, seq_mask, keep_u8, kr_ptr, dt_q, s_dt, dxn_g, L, Lp64, n_k64);
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }

  if (stage_mask & 2) {
    const char* leg_cb = std::getenv("TC2_W7_TM90_LEGACY_CB");
    const bool use_legacy_cb = (leg_cb != nullptr && leg_cb[0] == '1' && leg_cb[1] == '\0');
    if (Lp64 <= 256 && !use_legacy_cb) {
      const uint64_t dims[3] = {static_cast<uint64_t>(Lp64), static_cast<uint64_t>(L), 128ULL};
      const uint64_t str[2] = {static_cast<uint64_t>(Lp64), static_cast<uint64_t>(L) * static_cast<uint64_t>(Lp64)};
      const uint32_t box[3] = {64u, 64u, 1u};
      CUtensorMap dt_map, a_map, b_map;
      if (!make_u8_map<3>(&dt_map, dt_q, dims, str, box, CU_TENSOR_MAP_SWIZZLE_64B) ||
          !make_u8_map<3>(&a_map,  a_q,  dims, str, box, CU_TENSOR_MAP_SWIZZLE_64B) ||
          !make_u8_map<3>(&b_map,  b_q,  dims, str, box, CU_TENSOR_MAP_SWIZZLE_64B))
        return TC2_ERR_CUDA;
      const size_t smem = static_cast<size_t>(3) * Lp64 * Lp64 + static_cast<size_t>(n_k64 + 3) * Lp64 * 4u + 1024u;
      if (set_smem(tm90_ctr_bwd_1ch_fused_tma_kernel, dev, smem, stream) != cudaSuccess) return TC2_ERR_CUDA;
      tm90_ctr_bwd_1ch_fused_tma_kernel<<<256, 512, smem, stream>>>(
          dt_map, a_map, b_map, s_dt, s_a_st, s_b_st, dA_q, dB_q, s_dA, s_dB, L, Lp64);
      if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    } else {
      const size_t sm_tr = static_cast<size_t>(64) * Lp64;
      const dim3 gt(static_cast<unsigned>(n_k64), 256u);
      const dim3 gq(static_cast<unsigned>(n_k64), 128u);
      if (Lp64 <= 256) {
        tm90_trans_1xl_strip_kernel<false, 2><<<gt, 256, sm_tr, stream>>>(a_q, b_q, s_a_st, s_b_st, a_t_q, b_t_q, s_at, s_bt, L, Lp64);
        if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
        tm90_trans_1xl_strip_kernel<true, 2><<<gq, 256, sm_tr, stream>>>(dt_q, nullptr, s_dt, nullptr, dt_t_q, nullptr, s_dt_t, nullptr, L, Lp64);
      } else {
        tm90_trans_1xl_strip_kernel<false, 5><<<gt, 256, sm_tr, stream>>>(a_q, b_q, s_a_st, s_b_st, a_t_q, b_t_q, s_at, s_bt, L, Lp64);
        if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
        tm90_trans_1xl_strip_kernel<true, 5><<<gq, 256, sm_tr, stream>>>(dt_q, nullptr, s_dt, nullptr, dt_t_q, nullptr, s_dt_t, nullptr, L, Lp64);
      }
      if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
      const dim3 gr(static_cast<unsigned>((L + 7) >> 3), 128u);
      tm90_rescale_dt_1xl_kernel<<<gr, 256, 0, stream>>>(dt_q, s_dt, L, Lp64);
      if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
      constexpr size_t smem = 65536u;
      if (set_smem(tm90_ctr_128x128x128_1xl_kernel<true>, dev, smem, stream) != cudaSuccess) return TC2_ERR_CUDA;
      const dim3 g(static_cast<unsigned>((Lp64 + 127) / 128), static_cast<unsigned>((Lp64 + 127) / 128), 256u);
      tm90_ctr_128x128x128_1xl_kernel<true><<<g, 256, smem, stream>>>(
          dt_q, b_t_q, s_dt, s_bt, dt_t_q, a_t_q, s_dt_t, s_at, dA_q, dB_q, s_dA, s_dB, L, Lp64);
      if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
    }
  }

  if (stage_mask & 4) {
    const int n_tiles = (T + 63) >> 6;
    const unsigned n_cta = static_cast<unsigned>((n_tiles + 1) / 2);
    #define LB7_90(OUT, AR, AD) do { \
      if (set_smem(tm90_b7_pers_kernel<OUT, AR, AD>, dev, kSmemB7, stream) != cudaSuccess) return TC2_ERR_CUDA; \
      tm90_b7_pers_kernel<OUT, AR, AD><<<n_cta, 256, kSmemB7, stream>>>( \
          z_in, dA_q, dB_q, s_dA, s_dB, dxn_g, dy, q.w1_q, q.wdx_t_q, q.sw1, q.swdx_t, q.vb, q.gi, \
          st_in, seq_mask, dz_in, T, L, fdL); \
    } while (0)
    if (out_b) {
      if (add_res && add_dz) LB7_90(true, true, true);
      else if (add_res)      LB7_90(true, true, false);
      else if (add_dz)       LB7_90(true, false, true);
      else                   LB7_90(true, false, false);
    } else {
      if (add_res && add_dz) LB7_90(false, true, true);
      else if (add_res)      LB7_90(false, true, false);
      else if (add_dz)       LB7_90(false, false, true);
      else                   LB7_90(false, false, false);
    }
    #undef LB7_90
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

}  // extern "C"
