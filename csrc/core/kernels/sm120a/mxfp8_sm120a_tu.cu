// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 7/17 Strictly Opt-In Blackwell sm_120a Hardware Block-Scaled MXFP8 TU.
// Unique private namespace: tc2_w7_mxfp8_sm120a.
// Strictly gated behind BC2_CUDA_FP8=1 (default 0) and runtime cc >= 120.
// Strict .f32 accumulation everywhere; L <= 2048; immutable pre-packed weight slabs;
// ZERO global transpose kernels in TM backward (fused in-SMEM transpose + UE8M0 re-quant!).
// Zero cudaMalloc / cudaFree / ScratchPool; 100% CMDBUF=1 capture-safe.

#include <stdint.h>

#include "abi/tc2_arch_ops.h"
#include "abi/tc2_weights_abi.h"

#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)

#include <cuda_bf16.h>
#include "afm_env.hpp"
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <mutex>

#include "core/tc2_trunk_internal.hpp"
#include "core/tc2_weight_layout.hpp"
#include "kernels/sm120a/mxfp8_sm120a.cuh"

namespace tc2_w7_mxfp8_sm120a {
namespace {

inline bool fp8_env_enabled() noexcept {
  const char* v = ariax_formers::afm_getenv("AFM_FP8", "BC2_CUDA_FP8");
  return (v != nullptr && v[0] == '1' && v[1] == '\0') || tc2::trunk::fp8_run_auth_active();
}
inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}
inline int cached_device_cc(int dev) noexcept {
  static std::atomic<int> s_cc[16]{};
  if (dev < 0) return -1;
  if (dev < 16) {
    const int c = s_cc[dev].load(std::memory_order_acquire);
    if (c > 0) return c;
  }
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return -1;
  const int cc = maj * 10 + minr;
  if (dev < 16 && cc > 0) s_cc[dev].store(cc, std::memory_order_release);
  return cc;
}
inline int cached_sm_count(int dev) noexcept {
  static std::atomic<int> s_sm[16]{};
  if (dev < 0) return 1;
  if (dev < 16) {
    const int c = s_sm[dev].load(std::memory_order_acquire);
    if (c > 0) return c;
  }
  int sm = 0;
  if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm <= 0) return 1;
  if (dev < 16) s_sm[dev].store(sm, std::memory_order_release);
  return sm;
}
inline Tc2Status check_arch_sm120_mxfp8(int dev) noexcept {
  if (dev < 0) { if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA; }
  const int cc = cached_device_cc(dev);
  if (cc < 0) return TC2_ERR_CUDA;
  return (cc >= 120) ? TC2_OK : TC2_ERR_UNSUPPORTED_ARCH;
}
inline uint64_t align256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }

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
  int orig_dev = -1;
  cudaError_t ge = cudaGetDevice(&orig_dev);
  if (ge != cudaSuccess) return ge;
  if (dev != orig_dev) {
    cudaError_t se = cudaSetDevice(dev);
    if (se != cudaSuccess) return se;
  }
  cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
  if (dev != orig_dev) (void)cudaSetDevice(orig_dev);
  if (e != cudaSuccess) return e;
  cache[nl] = {k, dev, bytes};
  count.store(nl + 1, std::memory_order_release);
  return cudaSuccess;
}

inline int pt_cfg_default(int L) noexcept {
  // W17-2 RTX 5090 verified: BM128 (cfg=1) beats BM64 by 24-28% across L=208..800!
  (void)L;
  return 1;
}

inline Tc2Status launch_pt_quant_one(
    const void* bf16_sublayer, void* mxfp8_packed_out, cudaStream_t stream) {
  using WL = tc2::trunk::PairTransSublayerLayout;
  const uint8_t* p = static_cast<const uint8_t*>(bf16_sublayer);
  const PtMxFp8Ptrs q = unpack_pt_mxfp8(mxfp8_packed_out);
  const float* ln_s = reinterpret_cast<const float*>(p + WL::kLnZ);
  pt_mxfp8_quant_weights_kernel<<<4, 256, 0, stream>>>(
      reinterpret_cast<const bf*>(p + WL::kW1),
      reinterpret_cast<const bf*>(p + WL::kW2),
      ln_s, ln_s + kCz,
      reinterpret_cast<const float*>(p + WL::kB1),
      reinterpret_cast<const float*>(p + WL::kB2),
      const_cast<uint8_t*>(q.w1_t), const_cast<uint8_t*>(q.w2_t),
      const_cast<uint8_t*>(q.w2), const_cast<uint8_t*>(q.w1),
      const_cast<uint8_t*>(q.sw1_t), const_cast<uint8_t*>(q.sw2_t),
      const_cast<uint8_t*>(q.sw2), const_cast<uint8_t*>(q.sw1),
      const_cast<float*>(q.ln_s), const_cast<float*>(q.ln_b),
      const_cast<float*>(q.b1), const_cast<float*>(q.b2),
      const_cast<MxFp8PackMeta*>(q.meta), WL::kTotalBytes);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

inline Tc2Status launch_tm_quant_one(
    const void* bf16_sublayer, void* mxfp8_packed_out, cudaStream_t stream) {
  using WL = tc2::trunk::TriMulSm80Layout;
  const uint8_t* p = static_cast<const uint8_t*>(bf16_sublayer);
  const TmMxFp8Ptrs q = unpack_tm_mxfp8(mxfp8_packed_out);
  tm_mxfp8_quant_weights_kernel<<<9, 256, 0, stream>>>(
      reinterpret_cast<const bf*>(p + WL::kW1),
      reinterpret_cast<const bf*>(p + WL::kWo3),
      reinterpret_cast<const bf*>(p + WL::kWg3),
      reinterpret_cast<const bf*>(p + WL::kWdx),
      reinterpret_cast<const bf*>(p + WL::kWoT),
      reinterpret_cast<const float*>(p + WL::kVb),
      reinterpret_cast<const float*>(p + WL::kEo),
      reinterpret_cast<const float*>(p + WL::kEg),
      reinterpret_cast<const float*>(p + WL::kSpx),
      reinterpret_cast<const float*>(p + WL::kEo2),
      reinterpret_cast<const float*>(p + WL::kGi),
      reinterpret_cast<const float*>(p + WL::kGo),
      const_cast<uint8_t*>(q.w1_q), const_cast<uint8_t*>(q.wdx_t_q),
      const_cast<uint8_t*>(q.wo3_q), const_cast<uint8_t*>(q.wg3_q),
      const_cast<uint8_t*>(q.wo_t_q), const_cast<uint8_t*>(q.wg_raw_t_q),
      const_cast<uint8_t*>(q.sw1), const_cast<uint8_t*>(q.swdx_t),
      const_cast<uint8_t*>(q.swo3), const_cast<uint8_t*>(q.swg3),
      const_cast<uint8_t*>(q.swo_t), const_cast<uint8_t*>(q.swg_raw_t),
      const_cast<float*>(q.vb), const_cast<float*>(q.eo), const_cast<float*>(q.eg),
      const_cast<float*>(q.spx), const_cast<float*>(q.eo2),
      const_cast<float*>(q.gi), const_cast<float*>(q.go),
      const_cast<MxFp8PackMeta*>(q.meta), WL::kTotalBytes);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

}  // namespace
}  // namespace tc2_w7_mxfp8_sm120a

extern "C" {

TC2_EXPORT int tc2_trunk_w7_mxfp8_sm120a_enabled() {
  return tc2_w7_mxfp8_sm120a::fp8_env_enabled() ? 1 : 0;
}

TC2_EXPORT uint64_t tc2_trunk_w7_mxfp8_sm120a_pt_packed_bytes() {
  return tc2_w7_mxfp8_sm120a::PtMxFp8PackedLayout::kTotalBytes;
}

TC2_EXPORT uint64_t tc2_trunk_w7_mxfp8_sm120a_tm_packed_bytes() {
  return tc2_w7_mxfp8_sm120a::TmMxFp8PackedLayout::kTotalBytes;
}

TC2_EXPORT uint64_t tc2_trunk_w17_mxfp8_sm120a_tm_fwd_ws_bytes(int L) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (L <= 0 || L > kMaxL) return 0ULL;
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Lp64 = (Lu + 63ULL) & ~63ULL;
  const uint64_t n_k32 = Lp64 >> 5;
  const uint64_t n_n32 = (Lu + 31ULL) >> 5;
  const uint64_t T = Lu * Lu;
  return align256(128ULL * Lu * Lp64) * 2ULL +      // a_q, b_q
         align256(128ULL * Lu * n_k32) * 2ULL +     // s_a, s_b
         align256(128ULL * T) +                     // tri_q
         align256(Lu * n_n32 * 128ULL) +            // s_tri
         align256(T * 8ULL) * 2ULL;                 // st_in, st_out
}

TC2_EXPORT uint64_t tc2_trunk_w17_mxfp8_sm120a_tm_bwd_ws_bytes(int L) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (L <= 0 || L > kMaxL) return 0ULL;
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Lp64 = (Lu + 63ULL) & ~63ULL;
  const uint64_t n_k32 = Lp64 >> 5;
  const uint64_t n_n32 = (Lu + 31ULL) >> 5;
  const uint64_t T = Lu * Lu;
  // ZERO a_t_q / b_t_q / dt_t_q buffers needed (fused in-SMEM transpose!).
  return align256(128ULL * Lu * Lp64) +             // dt_q
         align256(128ULL * Lu * n_k32) +            // s_dt
         align256(T * 128ULL * 2ULL) +              // dxn_g (bf16)
         align256(128ULL * T) * 2ULL +              // dA_q, dB_q
         align256(Lu * n_n32 * 128ULL) * 2ULL;      // s_dA, s_dB
}

// Workspace size for Strategy-2 tm_bwd_v2 (adds materialized a_t_q/b_t_q/dt_t_q + UE8M0 scales).
TC2_EXPORT uint64_t tc2_trunk_w17_mxfp8_sm120a_tm_bwd_v2_ws_bytes(int L) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (L <= 0 || L > kMaxL) return 0ULL;
  const uint64_t Lu = static_cast<uint64_t>(L);
  const uint64_t Lp64 = (Lu + 63ULL) & ~63ULL;
  const uint64_t n_k32 = Lp64 >> 5;
  return tc2_trunk_w17_mxfp8_sm120a_tm_bwd_ws_bytes(L) +
         align256(128ULL * Lp64 * Lp64) * 3ULL +    // a_t_q, b_t_q, dt_t_q
         align256(128ULL * Lp64 * n_k32) * 3ULL;    // s_at, s_bt, s_dt_t
}

TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_warmup(int dev) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  if (dev < 0) { if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA; }
  const Tc2Status st = check_arch_sm120_mxfp8(dev);
  if (st != TC2_OK) return st;
  auto chk = [](cudaError_t e) { return e == cudaSuccess; };
  if (!chk(set_smem(pt_mxfp8_fwd_bm128_kernel<false, false, false, false>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_fwd_bm128_kernel<false, false, true,  false>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_fwd_bm128_kernel<false, true,  false, false>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_fwd_bm128_kernel<false, true,  true,  false>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_fwd_bm128_kernel<true,  false, false, false>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_fwd_bm128_kernel<true,  false, true,  false>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_fwd_bm128_kernel<true,  true,  false, false>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_fwd_bm128_kernel<true,  true,  true,  false>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_fwd_bm128_kernel<true,  false, false, false, true>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_fwd_bm128_kernel<true,  false, true,  false, true>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_bwd_bm128_kernel<false, false, false>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_bwd_bm128_kernel<false, true,  false>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_bwd_bm128_kernel<true,  false, false>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_bwd_bm128_kernel<true,  true,  false>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_k1_pers_kernel<true,  false>, dev, kSmemK1Pers, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_k1_pers_kernel<false, false>, dev, kSmemK1Pers, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_k3_pers_kernel<false, false, false>, dev, kSmemK3Pers, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_k3_pers_kernel<false, true,  false>, dev, kSmemK3Pers, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_k3_pers_kernel<true,  false, false>, dev, kSmemK3Pers, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_k3_pers_kernel<true,  true,  false>, dev, kSmemK3Pers, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b1_pers_kernel<false, false>, dev, kSmemB1Pers, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b1_pers_kernel<true,  false>, dev, kSmemB1Pers, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b7_v2_kernel<true,  false, false, false>, dev, kSmemB7V2, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b7_v2_kernel<true,  false, true,  false>, dev, kSmemB7V2, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b7_v2_kernel<true,  true,  false, false>, dev, kSmemB7V2, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b7_v2_kernel<true,  true,  true,  false>, dev, kSmemB7V2, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b7_v2_kernel<false, false, false, false>, dev, kSmemB7V2, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b7_v2_kernel<false, false, true,  false>, dev, kSmemB7V2, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b7_v2_kernel<false, true,  false, false>, dev, kSmemB7V2, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b7_v2_kernel<false, true,  true,  false>, dev, kSmemB7V2, nullptr, true))) return TC2_ERR_CUDA;
  // Audited TRACK_SAT variants (used during numerical verification, zero overhead on hot path)
  if (!chk(set_smem(tm_mxfp8_k1_pers_kernel<true, true>, dev, kSmemK1Pers, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_k1_pers_kernel<false, true>, dev, kSmemK1Pers, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_cb_128_v2_kernel<true, false>, dev, kSmemCtr128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_cb_128_v2_kernel<false, false>, dev, kSmemCtr128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_cb_128_v2_kernel<true, true>, dev, kSmemCtr128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_cb_128_v2_kernel<false, true>, dev, kSmemCtr128, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b1_pers_kernel<false, true>, dev, kSmemB1Pers, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b7_v2_kernel<true, true, false, true>, dev, kSmemB7V2, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(tm_mxfp8_b7_v2_kernel<false, true, false, true>, dev, kSmemB7V2, nullptr, true))) return TC2_ERR_CUDA;
  if (!chk(set_smem(pt_mxfp8_bwd_bm128_kernel<true, false, true>, dev, kSmemPt128, nullptr, true))) return TC2_ERR_CUDA;
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_probe_sf_map(
    uint32_t* map_a_dev, uint32_t* map_b_dev, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status st = check_arch_sm120_mxfp8(-1);
  if (st != TC2_OK) return st;
  if (!map_a_dev || !map_b_dev) return TC2_ERR_INVALID_ARG;
  mxfp8_sf_map_probe_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream_v)>>>(map_a_dev, map_b_dev);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_probe_peak(
    int mode, int grid, int iters, float* sink_dev, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status st = check_arch_sm120_mxfp8(-1);
  if (st != TC2_OK) return st;
  if (!sink_dev || grid <= 0 || iters <= 0) return TC2_ERR_INVALID_ARG;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  // mode 1 (e4m3_f16) intentionally rejected under W17-2 strict .f32 law!
  if (mode == 0) mxfp8_peak_bench_kernel<0><<<grid, 256, 0, stream>>>(sink_dev, iters);
  else if (mode == 2) mxfp8_peak_bench_kernel<2><<<grid, 256, 0, stream>>>(sink_dev, iters);
  else if (mode == 3) mxfp8_peak_bench_kernel<3><<<grid, 256, 0, stream>>>(sink_dev, iters);
  else return TC2_ERR_INVALID_ARG;
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_pt_quant_weights(
    const void* bf16_sublayer, void* mxfp8_packed_out, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status st = check_arch_sm120_mxfp8(-1);
  if (st != TC2_OK) return st;
  if (!bf16_sublayer || !mxfp8_packed_out ||
      !ptr_aligned(bf16_sublayer, 16ULL) || !ptr_aligned(mxfp8_packed_out, 16ULL))
    return TC2_ERR_INVALID_ARG;
  return launch_pt_quant_one(bf16_sublayer, mxfp8_packed_out, static_cast<cudaStream_t>(stream_v));
}

TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_pt_quant_weights_batch(
    const void* const* bf16_sublayers, void* const* mxfp8_packed_outs,
    int n_layers, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status st = check_arch_sm120_mxfp8(-1);
  if (st != TC2_OK) return st;
  if (!bf16_sublayers || !mxfp8_packed_outs || n_layers <= 0) return TC2_ERR_INVALID_ARG;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  for (int i = 0; i < n_layers; ++i) {
    if (!bf16_sublayers[i] || !mxfp8_packed_outs[i] ||
        !ptr_aligned(bf16_sublayers[i], 16ULL) || !ptr_aligned(mxfp8_packed_outs[i], 16ULL))
      return TC2_ERR_INVALID_ARG;
    const Tc2Status r = launch_pt_quant_one(bf16_sublayers[i], mxfp8_packed_outs[i], stream);
    if (r != TC2_OK) return r;
  }
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_pt_fwd_cfg(
    const void* z_in_v, void* z_out_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, uint32_t* relu_mask_u32, float* ln_stats_out,
    int L, int add_res, int save_mask, int write_stats, float eps,
    int cfg, void* sat_stats_v, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status st = check_arch_sm120_mxfp8(dev);
  if (st != TC2_OK) return st;
  if (!z_in_v || !z_out_v || !mxfp8_packed_w || L <= 0 || L > kMaxL)
    return TC2_ERR_INVALID_ARG;
  if (save_mask && !relu_mask_u32) return TC2_ERR_INVALID_ARG;
  if (!(eps >= 0.f && std::isfinite(eps))) return TC2_ERR_INVALID_ARG;
  const PtMxFp8Ptrs q = unpack_pt_mxfp8(mxfp8_packed_w);
  const int64_t T = static_cast<int64_t>(L) * L;
  const int eff_cfg = (cfg == 0) ? pt_cfg_default(L) : cfg;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  auto* sat = static_cast<MxFp8SatStats*>(sat_stats_v);
  if (eff_cfg == 1) {
    const unsigned grid = static_cast<unsigned>((T + 127) / 128);
    #define LPTF128(SM, AR, WS, TS) do { \
      if (set_smem(pt_mxfp8_fwd_bm128_kernel<SM, AR, WS, TS>, dev, kSmemPt128, stream) != cudaSuccess) return TC2_ERR_CUDA; \
      pt_mxfp8_fwd_bm128_kernel<SM, AR, WS, TS><<<grid, 256, kSmemPt128, stream>>>( \
          static_cast<const bf*>(z_in_v), static_cast<bf*>(z_out_v), relu_mask_u32, ln_stats_out, \
          seq_mask, q.ln_s, q.ln_b, q.w1_t, q.sw1_t, q.b1, q.w2_t, q.sw2_t, q.b2, T, L, eps, sat); \
    } while (0)
    if (sat) {
      if (save_mask && add_res && write_stats) LPTF128(true, true, true, true);
      else if (save_mask && add_res) LPTF128(true, true, false, true);
      else if (save_mask) LPTF128(true, false, false, true);
      else LPTF128(false, true, false, true);
    } else if (save_mask) {
      if (add_res && write_stats) LPTF128(true, true, true, false);
      else if (add_res) LPTF128(true, true, false, false);
      else if (write_stats) LPTF128(true, false, true, false);
      else LPTF128(true, false, false, false);
    } else {
      if (add_res && write_stats) LPTF128(false, true, true, false);
      else if (add_res) LPTF128(false, true, false, false);
      else if (write_stats) LPTF128(false, false, true, false);
      else LPTF128(false, false, false, false);
    }
    #undef LPTF128
  } else {
    const unsigned grid = static_cast<unsigned>((T + 63) / 64);
    #define LPTF64(SM, AR, WS, TS) do { \
      pt_mxfp8_fwd_bm64_kernel<SM, AR, WS, TS><<<grid, 256, kSmemPt64, stream>>>( \
          static_cast<const bf*>(z_in_v), static_cast<bf*>(z_out_v), relu_mask_u32, ln_stats_out, \
          seq_mask, q.ln_s, q.ln_b, q.w1_t, q.sw1_t, q.b1, q.w2_t, q.sw2_t, q.b2, T, L, eps, sat); \
    } while (0)
    if (sat) {
      if (save_mask && add_res && write_stats) LPTF64(true, true, true, true);
      else if (save_mask && add_res) LPTF64(true, true, false, true);
      else if (save_mask) LPTF64(true, false, false, true);
      else LPTF64(false, true, false, true);
    } else if (save_mask) {
      if (add_res && write_stats) LPTF64(true, true, true, false);
      else if (add_res) LPTF64(true, true, false, false);
      else if (write_stats) LPTF64(true, false, true, false);
      else LPTF64(true, false, false, false);
    } else {
      if (add_res && write_stats) LPTF64(false, true, true, false);
      else if (add_res) LPTF64(false, true, false, false);
      else if (write_stats) LPTF64(false, false, true, false);
      else LPTF64(false, false, false, false);
    }
    #undef LPTF64
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_pt_fwd_q(
    const void* z_in_v, void* z_out_v, const void* bf16_sublayer, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, uint32_t* relu_mask_u32, float* ln_stats_out,
    int L, int add_res, int save_mask, int write_stats, float eps, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  (void)bf16_sublayer;
  return tc2_trunk_w17_mxfp8_sm120a_pt_fwd_cfg(
      z_in_v, z_out_v, mxfp8_packed_w, seq_mask, relu_mask_u32, ln_stats_out,
      L, add_res, save_mask, write_stats, eps, 0, nullptr, stream_v);
}

TC2_EXPORT Tc2Status tc2_trunk_w18_mxfp8_sm120a_pt_fwd_skip_out(
    const void* z_in_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, uint32_t* relu_mask_u32, float* ln_stats_out,
    int L, int write_stats, float eps, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status st = check_arch_sm120_mxfp8(dev);
  if (st != TC2_OK) return st;
  if (!z_in_v || !mxfp8_packed_w || !relu_mask_u32 || L <= 0 || L > kMaxL)
    return TC2_ERR_INVALID_ARG;
  if (write_stats && !ln_stats_out) return TC2_ERR_INVALID_ARG;
  if (!(eps >= 0.f && std::isfinite(eps))) return TC2_ERR_INVALID_ARG;
  const PtMxFp8Ptrs q = unpack_pt_mxfp8(mxfp8_packed_w);
  const int64_t T = static_cast<int64_t>(L) * L;
  const unsigned grid = static_cast<unsigned>((T + 127) / 128);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  if (write_stats) {
    if (set_smem(pt_mxfp8_fwd_bm128_kernel<true, false, true, false, true>, dev, kSmemPt128, stream) != cudaSuccess)
      return TC2_ERR_CUDA;
    pt_mxfp8_fwd_bm128_kernel<true, false, true, false, true><<<grid, 256, kSmemPt128, stream>>>(
        static_cast<const bf*>(z_in_v), nullptr, relu_mask_u32, ln_stats_out,
        seq_mask, q.ln_s, q.ln_b, q.w1_t, q.sw1_t, q.b1, q.w2_t, q.sw2_t, q.b2, T, L, eps, nullptr);
  } else {
    if (set_smem(pt_mxfp8_fwd_bm128_kernel<true, false, false, false, true>, dev, kSmemPt128, stream) != cudaSuccess)
      return TC2_ERR_CUDA;
    pt_mxfp8_fwd_bm128_kernel<true, false, false, false, true><<<grid, 256, kSmemPt128, stream>>>(
        static_cast<const bf*>(z_in_v), nullptr, relu_mask_u32, ln_stats_out,
        seq_mask, q.ln_s, q.ln_b, q.w1_t, q.sw1_t, q.b1, q.w2_t, q.sw2_t, q.b2, T, L, eps, nullptr);
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_pt_bwd_cfg(
    const void* z_in_v, const void* dy_v, void* dz_in_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, const uint32_t* relu_mask_u32, const float* ln_stats,
    int L, int add_res, int add_dz, void* sat_stats_v, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status st = check_arch_sm120_mxfp8(dev);
  if (st != TC2_OK) return st;
  if (!z_in_v || !dy_v || !dz_in_v || !mxfp8_packed_w ||
      !relu_mask_u32 || !ln_stats || L <= 0 || L > kMaxL)
    return TC2_ERR_INVALID_ARG;
  const PtMxFp8Ptrs q = unpack_pt_mxfp8(mxfp8_packed_w);
  const int64_t T = static_cast<int64_t>(L) * L;
  const unsigned grid = static_cast<unsigned>((T + 127) / 128);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  auto* sat = static_cast<MxFp8SatStats*>(sat_stats_v);
  #define LPTB(AR, AD, TS) do { \
    if (set_smem(pt_mxfp8_bwd_bm128_kernel<AR, AD, TS>, dev, kSmemPt128, stream) != cudaSuccess) return TC2_ERR_CUDA; \
    pt_mxfp8_bwd_bm128_kernel<AR, AD, TS><<<grid, 256, kSmemPt128, stream>>>( \
        static_cast<const bf*>(z_in_v), static_cast<const bf*>(dy_v), static_cast<bf*>(dz_in_v), \
        relu_mask_u32, ln_stats, seq_mask, q.ln_s, q.w2, q.sw2, q.w1, q.sw1, T, L, sat); \
  } while (0)
  if (sat) {
    if (add_res && add_dz) LPTB(true, true, true);
    else if (add_res) LPTB(true, false, true);
    else if (add_dz) LPTB(false, true, true);
    else LPTB(false, false, true);
  } else {
    if (add_res && add_dz) LPTB(true, true, false);
    else if (add_res) LPTB(true, false, false);
    else if (add_dz) LPTB(false, true, false);
    else LPTB(false, false, false);
  }
  #undef LPTB
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_pt_bwd_q(
    const void* z_in_v, const void* dy_v, void* dz_in_v,
    const void* bf16_sublayer, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, const uint32_t* relu_mask_u32, const float* ln_stats,
    int L, int add_res, int add_dz, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  (void)bf16_sublayer;
  return tc2_trunk_w17_mxfp8_sm120a_pt_bwd_cfg(
      z_in_v, dy_v, dz_in_v, mxfp8_packed_w, seq_mask, relu_mask_u32, ln_stats,
      L, add_res, add_dz, nullptr, stream_v);
}

TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_tm_quant_weights(
    const void* bf16_sublayer, void* mxfp8_packed_out, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status st = check_arch_sm120_mxfp8(-1);
  if (st != TC2_OK) return st;
  if (!bf16_sublayer || !mxfp8_packed_out ||
      !ptr_aligned(bf16_sublayer, 16ULL) || !ptr_aligned(mxfp8_packed_out, 16ULL))
    return TC2_ERR_INVALID_ARG;
  return launch_tm_quant_one(bf16_sublayer, mxfp8_packed_out, static_cast<cudaStream_t>(stream_v));
}

TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_tm_quant_weights_batch(
    const void* const* bf16_sublayers, void* const* mxfp8_packed_outs,
    int n_layers, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status st = check_arch_sm120_mxfp8(-1);
  if (st != TC2_OK) return st;
  if (!bf16_sublayers || !mxfp8_packed_outs || n_layers <= 0) return TC2_ERR_INVALID_ARG;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  for (int i = 0; i < n_layers; ++i) {
    if (!bf16_sublayers[i] || !mxfp8_packed_outs[i] ||
        !ptr_aligned(bf16_sublayers[i], 16ULL) || !ptr_aligned(mxfp8_packed_outs[i], 16ULL))
      return TC2_ERR_INVALID_ARG;
    const Tc2Status r = launch_tm_quant_one(bf16_sublayers[i], mxfp8_packed_outs[i], stream);
    if (r != TC2_OK) return r;
  }
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_tm_fwd_sat(
    const void* z_in_v, void* z_out_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    void* a_q_v, void* b_q_v, uint8_t* s_a_u8, uint8_t* s_b_u8,
    void* tri_q_v, uint8_t* s_tri_u8, float* st_in_v, float* st_out_v,
    int L, int outgoing, int add_res, float eps_in, float eps_out,
    int stage_mask, void* sat_stats_v, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status st = check_arch_sm120_mxfp8(dev);
  if (st != TC2_OK) return st;
  if (!z_in_v || !z_out_v || !mxfp8_packed_w || !a_q_v || !b_q_v ||
      !s_a_u8 || !s_b_u8 || !tri_q_v || !s_tri_u8 || !st_in_v ||
      L <= 0 || L > kMaxL || (stage_mask & ~7) != 0)
    return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  const TmMxFp8Ptrs q = unpack_tm_mxfp8(mxfp8_packed_w);
  const int Lp64 = (L + 63) & ~63, n_k64 = Lp64 >> 6;
  const int num_sms = cached_sm_count(dev);
  const int total_tiles = L * n_k64;
  auto* sat = static_cast<MxFp8SatStats*>(sat_stats_v);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);

  if (stage_mask & 1) {
    const unsigned grid = static_cast<unsigned>((total_tiles < num_sms) ? total_tiles : num_sms);
    #define LK1P(OUT, TS) do { \
      if (set_smem(tm_mxfp8_k1_pers_kernel<OUT, TS>, dev, kSmemK1Pers, stream) != cudaSuccess) return TC2_ERR_CUDA; \
      tm_mxfp8_k1_pers_kernel<OUT, TS><<<grid, 512, kSmemK1Pers, stream>>>( \
          static_cast<const bf*>(z_in_v), q.w1_q, q.sw1, q.vb, seq_mask, \
          static_cast<uint8_t*>(a_q_v), static_cast<uint8_t*>(b_q_v), s_a_u8, s_b_u8, \
          reinterpret_cast<float2*>(st_in_v), L, Lp64, eps_in, sat); \
    } while (0)
    if (sat) { if (outgoing) LK1P(true, true); else LK1P(false, true); }
    else     { if (outgoing) LK1P(true, false); else LK1P(false, false); }
    #undef LK1P
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  if (stage_mask & 2) {
    if (L <= 256) {
      const dim3 g(static_cast<unsigned>(Lp64 / 64), static_cast<unsigned>(Lp64 / 64), 128u);
      if (sat)
        tm_mxfp8_ctr_fwd_64_kernel<true><<<g, 128, 0, stream>>>(
            static_cast<const uint8_t*>(a_q_v), static_cast<const uint8_t*>(b_q_v), s_a_u8, s_b_u8,
            static_cast<uint8_t*>(tri_q_v), s_tri_u8, L, Lp64, sat);
      else
        tm_mxfp8_ctr_fwd_64_kernel<false><<<g, 128, 0, stream>>>(
            static_cast<const uint8_t*>(a_q_v), static_cast<const uint8_t*>(b_q_v), s_a_u8, s_b_u8,
            static_cast<uint8_t*>(tri_q_v), s_tri_u8, L, Lp64, nullptr);
    } else {
      const dim3 g(static_cast<unsigned>((Lp64 + 127) / 128), static_cast<unsigned>((Lp64 + 127) / 128), 128u);
      if (sat)
        tm_mxfp8_ctr_fwd_128_kernel<true><<<g, 256, kSmemCtr128, stream>>>(
            static_cast<const uint8_t*>(a_q_v), static_cast<const uint8_t*>(b_q_v), s_a_u8, s_b_u8,
            static_cast<uint8_t*>(tri_q_v), s_tri_u8, L, Lp64, sat);
      else
        tm_mxfp8_ctr_fwd_128_kernel<false><<<g, 256, kSmemCtr128, stream>>>(
            static_cast<const uint8_t*>(a_q_v), static_cast<const uint8_t*>(b_q_v), s_a_u8, s_b_u8,
            static_cast<uint8_t*>(tri_q_v), s_tri_u8, L, Lp64, nullptr);
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  if (stage_mask & 4) {
    const int max_ctas = num_sms * 2;
    const unsigned grid = static_cast<unsigned>((total_tiles < max_ctas) ? total_tiles : max_ctas);
    const bool hd = (keep_u8 != nullptr);
    #define LK3P(AR, HD, TS) do { \
      if (set_smem(tm_mxfp8_k3_pers_kernel<AR, HD, TS>, dev, kSmemK3Pers, stream) != cudaSuccess) return TC2_ERR_CUDA; \
      tm_mxfp8_k3_pers_kernel<AR, HD, TS><<<grid, 256, kSmemK3Pers, stream>>>( \
          static_cast<const uint8_t*>(tri_q_v), s_tri_u8, static_cast<const bf*>(z_in_v), \
          q.wo3_q, q.wg3_q, q.swo3, q.swg3, q.eo, q.eg, reinterpret_cast<const float2*>(st_in_v), \
          seq_mask, keep_u8, kr_ptr, static_cast<bf*>(z_out_v), reinterpret_cast<float2*>(st_out_v), \
          L, Lp64, eps_out, sat); \
    } while (0)
    if (sat) {
      if (add_res && hd) LK3P(true, true, true);
      else if (add_res) LK3P(true, false, true);
      else if (hd) LK3P(false, true, true);
      else LK3P(false, false, true);
    } else {
      if (add_res && hd) LK3P(true, true, false);
      else if (add_res) LK3P(true, false, false);
      else if (hd) LK3P(false, true, false);
      else LK3P(false, false, false);
    }
    #undef LK3P
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_tm_fwd_q(
    const void* z_in_v, void* z_out_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    void* a_q_v, void* b_q_v, uint8_t* s_a_u8, uint8_t* s_b_u8,
    void* tri_q_v, uint8_t* s_tri_u8, float* st_in_v, float* st_out_v,
    int L, int outgoing, int add_res, float eps_in, float eps_out,
    int stage_mask, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  return tc2_trunk_w17_mxfp8_sm120a_tm_fwd_sat(
      z_in_v, z_out_v, mxfp8_packed_w, seq_mask, keep_u8, kr_ptr,
      a_q_v, b_q_v, s_a_u8, s_b_u8, tri_q_v, s_tri_u8, st_in_v, st_out_v,
      L, outgoing, add_res, eps_in, eps_out, stage_mask, nullptr, stream_v);
}

TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_tm_bwd_sat(
    const void* dy_v, const void* z_in_v, void* dz_in_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    const void* a_q_v, const void* b_q_v, const uint8_t* s_a_u8, const uint8_t* s_b_u8,
    const void* tri_q_v, const uint8_t* s_tri_u8,
    const float* st_in_v, const float* st_out_v,
    void* dt_q_v, uint8_t* s_dt_u8, void* dxn_g_v,
    void* dA_q_v, uint8_t* s_dA_u8, void* dB_q_v, uint8_t* s_dB_u8,
    int L, int outgoing, int add_res, int add_dz, int stage_mask,
    void* sat_stats_v, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status st = check_arch_sm120_mxfp8(dev);
  if (st != TC2_OK) return st;
  if (!dy_v || !z_in_v || !dz_in_v || !mxfp8_packed_w || !a_q_v || !b_q_v ||
      !s_a_u8 || !s_b_u8 || !tri_q_v || !s_tri_u8 || !st_in_v || !st_out_v ||
      !dt_q_v || !s_dt_u8 || !dxn_g_v ||
      !dA_q_v || !s_dA_u8 || !dB_q_v || !s_dB_u8 ||
      L <= 0 || L > kMaxL || (stage_mask & ~7) != 0)
    return TC2_ERR_INVALID_ARG;
  if ((stage_mask & 2) != 0 && outgoing == 0) return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  const TmMxFp8Ptrs q = unpack_tm_mxfp8(mxfp8_packed_w);
  const int Lp64 = (L + 63) & ~63, n_k64 = Lp64 >> 6, n_k32 = Lp64 >> 5;
  const int num_sms = cached_sm_count(dev);
  const int total_tiles = L * n_k64;
  auto* sat = static_cast<MxFp8SatStats*>(sat_stats_v);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);

  if (stage_mask & 1) {
    const unsigned grid = static_cast<unsigned>((total_tiles < num_sms) ? total_tiles : num_sms);
    #define LB1P(HD, TS) do { \
      if (set_smem(tm_mxfp8_b1_pers_kernel<HD, TS>, dev, kSmemB1Pers, stream) != cudaSuccess) return TC2_ERR_CUDA; \
      tm_mxfp8_b1_pers_kernel<HD, TS><<<grid, 512, kSmemB1Pers, stream>>>( \
          static_cast<const bf*>(dy_v), static_cast<const bf*>(z_in_v), \
          static_cast<const uint8_t*>(tri_q_v), s_tri_u8, \
          q.wo3_q, q.wg3_q, q.wo_t_q, q.wg_raw_t_q, \
          q.swo3, q.swg3, q.swo_t, q.swg_raw_t, \
          q.eo, q.eg, q.go, \
          reinterpret_cast<const float2*>(st_in_v), reinterpret_cast<const float2*>(st_out_v), \
          seq_mask, keep_u8, kr_ptr, \
          static_cast<uint8_t*>(dt_q_v), s_dt_u8, static_cast<bf*>(dxn_g_v), L, Lp64, n_k32, sat); \
    } while (0)
    if (sat) { if (keep_u8) LB1P(true, true); else LB1P(false, true); }
    else     { if (keep_u8) LB1P(true, false); else LB1P(false, false); }
    #undef LB1P
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  if (stage_mask & 2) {
    // Strategy 2: Fast warp-level tr_batch + 2-stage pure cp.async cb_128_v2 (33,792 B -> occ=2!).
    // Uses caller-supplied workspace tail via tm_bwd_v2; legacy tm_bwd_sat uses cb_fused if no tr ws.
    if (L <= 256) {
      const dim3 g(static_cast<unsigned>(Lp64 / 64), static_cast<unsigned>(Lp64 / 64), 256u);
      if (sat)
        tm_mxfp8_cb_fused_64_kernel<true><<<g, 128, 0, stream>>>(
            static_cast<const uint8_t*>(dt_q_v), s_dt_u8,
            static_cast<const uint8_t*>(a_q_v), s_a_u8,
            static_cast<const uint8_t*>(b_q_v), s_b_u8,
            static_cast<uint8_t*>(dA_q_v), s_dA_u8,
            static_cast<uint8_t*>(dB_q_v), s_dB_u8, L, Lp64, sat);
      else
        tm_mxfp8_cb_fused_64_kernel<false><<<g, 128, 0, stream>>>(
            static_cast<const uint8_t*>(dt_q_v), s_dt_u8,
            static_cast<const uint8_t*>(a_q_v), s_a_u8,
            static_cast<const uint8_t*>(b_q_v), s_b_u8,
            static_cast<uint8_t*>(dA_q_v), s_dA_u8,
            static_cast<uint8_t*>(dB_q_v), s_dB_u8, L, Lp64, nullptr);
    } else {
      const dim3 g(static_cast<unsigned>((Lp64 + 127) / 128), static_cast<unsigned>((Lp64 + 127) / 128), 256u);
      if (sat)
        tm_mxfp8_cb_fused_128_kernel<true><<<g, 256, kSmemCb128, stream>>>(
            static_cast<const uint8_t*>(dt_q_v), s_dt_u8,
            static_cast<const uint8_t*>(a_q_v), s_a_u8,
            static_cast<const uint8_t*>(b_q_v), s_b_u8,
            static_cast<uint8_t*>(dA_q_v), s_dA_u8,
            static_cast<uint8_t*>(dB_q_v), s_dB_u8, L, Lp64, sat);
      else
        tm_mxfp8_cb_fused_128_kernel<false><<<g, 256, kSmemCb128, stream>>>(
            static_cast<const uint8_t*>(dt_q_v), s_dt_u8,
            static_cast<const uint8_t*>(a_q_v), s_a_u8,
            static_cast<const uint8_t*>(b_q_v), s_b_u8,
            static_cast<uint8_t*>(dA_q_v), s_dA_u8,
            static_cast<uint8_t*>(dB_q_v), s_dB_u8, L, Lp64, nullptr);
    }
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  if (stage_mask & 4) {
    const unsigned grid = static_cast<unsigned>(total_tiles);
    #define LB7(OUT, AR, AD, TS) do { \
      if (set_smem(tm_mxfp8_b7_v2_kernel<OUT, AR, AD, TS>, dev, kSmemB7V2, stream) != cudaSuccess) return TC2_ERR_CUDA; \
      tm_mxfp8_b7_v2_kernel<OUT, AR, AD, TS><<<grid, 256, kSmemB7V2, stream>>>( \
          static_cast<const uint8_t*>(dA_q_v), s_dA_u8, static_cast<const uint8_t*>(dB_q_v), s_dB_u8, \
          static_cast<const bf*>(dxn_g_v), static_cast<const bf*>(z_in_v), static_cast<const bf*>(dy_v), \
          q.w1_q, q.sw1, q.vb, q.wdx_t_q, q.swdx_t, q.gi, \
          reinterpret_cast<const float2*>(st_in_v), seq_mask, static_cast<bf*>(dz_in_v), L, Lp64, sat); \
    } while (0)
    if (sat) {
      if (outgoing) {
        if (add_res && add_dz) LB7(true, true, true, true);
        else if (add_res) LB7(true, true, false, true);
        else if (add_dz) LB7(true, false, true, true);
        else LB7(true, false, false, true);
      } else {
        if (add_res && add_dz) LB7(false, true, true, true);
        else if (add_res) LB7(false, true, false, true);
        else if (add_dz) LB7(false, false, true, true);
        else LB7(false, false, false, true);
      }
    } else {
      if (outgoing) {
        if (add_res && add_dz) LB7(true, true, true, false);
        else if (add_res) LB7(true, true, false, false);
        else if (add_dz) LB7(true, false, true, false);
        else LB7(true, false, false, false);
      } else {
        if (add_res && add_dz) LB7(false, true, true, false);
        else if (add_res) LB7(false, true, false, false);
        else if (add_dz) LB7(false, false, true, false);
        else LB7(false, false, false, false);
      }
    }
    #undef LB7
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

// Strategy 2 TriMul Backward (fast warp-level tr_batch + 2-stage occ=2 cb_128_v2 + B7 v3!).
// stage_mask: bit0=B1, bit1=tr_batch, bit2=cb_128_v2, bit3=B7_v3 (15 = full bwd).
TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_tm_bwd_v2(
    const void* dy_v, const void* z_in_v, void* dz_in_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    const void* a_q_v, const void* b_q_v, const uint8_t* s_a_u8, const uint8_t* s_b_u8,
    const void* tri_q_v, const uint8_t* s_tri_u8,
    const float* st_in_v, const float* st_out_v,
    void* dt_q_v, uint8_t* s_dt_u8, void* dxn_g_v,
    void* a_t_q_v, uint8_t* s_at_u8, void* b_t_q_v, uint8_t* s_bt_u8,
    void* dt_t_q_v, uint8_t* s_dt_t_u8,
    void* dA_q_v, uint8_t* s_dA_u8, void* dB_q_v, uint8_t* s_dB_u8,
    int L, int outgoing, int add_res, int add_dz, int stage_mask,
    void* sat_stats_v, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status st = check_arch_sm120_mxfp8(dev);
  if (st != TC2_OK) return st;
  if (!dy_v || !z_in_v || !dz_in_v || !mxfp8_packed_w || !a_q_v || !b_q_v ||
      !s_a_u8 || !s_b_u8 || !tri_q_v || !s_tri_u8 || !st_in_v || !st_out_v ||
      !dt_q_v || !s_dt_u8 || !dxn_g_v || !a_t_q_v || !s_at_u8 ||
      !b_t_q_v || !s_bt_u8 || !dt_t_q_v || !s_dt_t_u8 ||
      !dA_q_v || !s_dA_u8 || !dB_q_v || !s_dB_u8 ||
      L <= 0 || L > kMaxL || (stage_mask & ~15) != 0)
    return TC2_ERR_INVALID_ARG;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  const TmMxFp8Ptrs q = unpack_tm_mxfp8(mxfp8_packed_w);
  const int Lp64 = (L + 63) & ~63, n_k64 = Lp64 >> 6, n_k32 = Lp64 >> 5;
  const int num_sms = cached_sm_count(dev);
  const int total_tiles = L * n_k64;
  auto* sat = static_cast<MxFp8SatStats*>(sat_stats_v);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);

  if (stage_mask & 1) {
    const unsigned grid = static_cast<unsigned>((total_tiles < num_sms) ? total_tiles : num_sms);
    #define LB1V2(HD, TS) do { \
      if (set_smem(tm_mxfp8_b1_pers_kernel<HD, TS>, dev, kSmemB1Pers, stream) != cudaSuccess) return TC2_ERR_CUDA; \
      tm_mxfp8_b1_pers_kernel<HD, TS><<<grid, 512, kSmemB1Pers, stream>>>( \
          static_cast<const bf*>(dy_v), static_cast<const bf*>(z_in_v), \
          static_cast<const uint8_t*>(tri_q_v), s_tri_u8, \
          q.wo3_q, q.wg3_q, q.wo_t_q, q.wg_raw_t_q, \
          q.swo3, q.swg3, q.swo_t, q.swg_raw_t, \
          q.eo, q.eg, q.go, \
          reinterpret_cast<const float2*>(st_in_v), reinterpret_cast<const float2*>(st_out_v), \
          seq_mask, keep_u8, kr_ptr, \
          static_cast<uint8_t*>(dt_q_v), s_dt_u8, static_cast<bf*>(dxn_g_v), L, Lp64, n_k32, sat); \
    } while (0)
    if (sat) { if (keep_u8) LB1V2(true, true); else LB1V2(false, true); }
    else     { if (keep_u8) LB1V2(true, false); else LB1V2(false, false); }
    #undef LB1V2
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  if (stage_mask & 2) {
    const dim3 g(static_cast<unsigned>(Lp64 / 64), static_cast<unsigned>(Lp64 / 64), 384u);
    if (sat)
      tm_mxfp8_tr_batch_kernel<true><<<g, 128, 0, stream>>>(
          static_cast<const uint8_t*>(a_q_v), s_a_u8,
          static_cast<const uint8_t*>(b_q_v), s_b_u8,
          static_cast<const uint8_t*>(dt_q_v), s_dt_u8,
          static_cast<uint8_t*>(a_t_q_v), s_at_u8,
          static_cast<uint8_t*>(b_t_q_v), s_bt_u8,
          static_cast<uint8_t*>(dt_t_q_v), s_dt_t_u8, L, Lp64, sat);
    else
      tm_mxfp8_tr_batch_kernel<false><<<g, 128, 0, stream>>>(
          static_cast<const uint8_t*>(a_q_v), s_a_u8,
          static_cast<const uint8_t*>(b_q_v), s_b_u8,
          static_cast<const uint8_t*>(dt_q_v), s_dt_u8,
          static_cast<uint8_t*>(a_t_q_v), s_at_u8,
          static_cast<uint8_t*>(b_t_q_v), s_bt_u8,
          static_cast<uint8_t*>(dt_t_q_v), s_dt_t_u8, L, Lp64, nullptr);
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  if (stage_mask & 4) {
    const dim3 g(static_cast<unsigned>((Lp64 + 127) / 128), static_cast<unsigned>((Lp64 + 127) / 128), 256u);
    #define LCB2(OUT, TS) do { \
      if (set_smem(tm_mxfp8_cb_128_v2_kernel<OUT, TS>, dev, kSmemCtr128, stream) != cudaSuccess) return TC2_ERR_CUDA; \
      tm_mxfp8_cb_128_v2_kernel<OUT, TS><<<g, 256, kSmemCtr128, stream>>>( \
          static_cast<const uint8_t*>(dt_q_v), s_dt_u8, \
          static_cast<const uint8_t*>(dt_t_q_v), s_dt_t_u8, \
          static_cast<const uint8_t*>(a_t_q_v), s_at_u8, \
          static_cast<const uint8_t*>(b_t_q_v), s_bt_u8, \
          static_cast<uint8_t*>(dA_q_v), s_dA_u8, \
          static_cast<uint8_t*>(dB_q_v), s_dB_u8, L, Lp64, sat); \
    } while (0)
    if (sat) { if (outgoing) LCB2(true, true); else LCB2(false, true); }
    else     { if (outgoing) LCB2(true, false); else LCB2(false, false); }
    #undef LCB2
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  if (stage_mask & 8) {
    const unsigned grid = static_cast<unsigned>(total_tiles);
    #define LB7V3(OUT, AR, AD, TS) do { \
      if (set_smem(tm_mxfp8_b7_v2_kernel<OUT, AR, AD, TS>, dev, kSmemB7V2, stream) != cudaSuccess) return TC2_ERR_CUDA; \
      tm_mxfp8_b7_v2_kernel<OUT, AR, AD, TS><<<grid, 256, kSmemB7V2, stream>>>( \
          static_cast<const uint8_t*>(dA_q_v), s_dA_u8, static_cast<const uint8_t*>(dB_q_v), s_dB_u8, \
          static_cast<const bf*>(dxn_g_v), static_cast<const bf*>(z_in_v), static_cast<const bf*>(dy_v), \
          q.w1_q, q.sw1, q.vb, q.wdx_t_q, q.swdx_t, q.gi, \
          reinterpret_cast<const float2*>(st_in_v), seq_mask, static_cast<bf*>(dz_in_v), L, Lp64, sat); \
    } while (0)
    if (sat) {
      if (outgoing) {
        if (add_res && add_dz) LB7V3(true, true, true, true);
        else if (add_res) LB7V3(true, true, false, true);
        else if (add_dz) LB7V3(true, false, true, true);
        else LB7V3(true, false, false, true);
      } else {
        if (add_res && add_dz) LB7V3(false, true, true, true);
        else if (add_res) LB7V3(false, true, false, true);
        else if (add_dz) LB7V3(false, false, true, true);
        else LB7V3(false, false, false, true);
      }
    } else {
      if (outgoing) {
        if (add_res && add_dz) LB7V3(true, true, true, false);
        else if (add_res) LB7V3(true, true, false, false);
        else if (add_dz) LB7V3(true, false, true, false);
        else LB7V3(true, false, false, false);
      } else {
        if (add_res && add_dz) LB7V3(false, true, true, false);
        else if (add_res) LB7V3(false, true, false, false);
        else if (add_dz) LB7V3(false, false, true, false);
        else LB7V3(false, false, false, false);
      }
    }
    #undef LB7V3
    if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;
  }
  return TC2_OK;
}

// Legacy W7 signature retained for ABI compatibility (bit 1 = fused cb; bit 2/3 folded cleanly).
TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_tm_bwd_q(
    const void* dy_v, const void* z_in_v, void* dz_in_v, const void* mxfp8_packed_w,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    const void* a_q_v, const void* b_q_v, const uint8_t* s_a_u8, const uint8_t* s_b_u8,
    const void* tri_q_v, const uint8_t* s_tri_u8,
    const float* st_in_v, const float* st_out_v,
    void* dt_q_v, uint8_t* s_dt_u8, void* dxn_g_v,
    void* dt_t_q_v, uint8_t* s_dt_t_u8,
    void* a_t_q_v, uint8_t* s_a_t_u8, void* b_t_q_v, uint8_t* s_b_t_u8,
    void* dA_q_v, uint8_t* s_dA_u8, void* dB_q_v, uint8_t* s_dB_u8,
    int L, int outgoing, int add_res, int add_dz, int stage_mask, void* stream_v) {
  using namespace tc2_w7_mxfp8_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  (void)dt_t_q_v; (void)s_dt_t_u8; (void)a_t_q_v; (void)s_a_t_u8; (void)b_t_q_v; (void)s_b_t_u8;
  // Map old stage_mask (bit0=B1, bit1=tr[noop], bit2=cb, bit3=B7) -> new (bit0=B1, bit1=cb, bit2=B7)
  int nm = 0;
  if (stage_mask & 1) nm |= 1;
  if (stage_mask & 4) nm |= 2;
  if (stage_mask & 8) nm |= 4;
  if ((stage_mask & ~15) != 0) return TC2_ERR_INVALID_ARG;
  if (nm == 0) return TC2_OK;
  return tc2_trunk_w17_mxfp8_sm120a_tm_bwd_sat(
      dy_v, z_in_v, dz_in_v, mxfp8_packed_w, seq_mask, keep_u8, kr_ptr,
      a_q_v, b_q_v, s_a_u8, s_b_u8, tri_q_v, s_tri_u8, st_in_v, st_out_v,
      dt_q_v, s_dt_u8, dxn_g_v, dA_q_v, s_dA_u8, dB_q_v, s_dB_u8,
      L, outgoing, add_res, add_dz, nm, nullptr, stream_v);
}

}  // extern "C"

#else  // defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 120)

extern "C" {

TC2_EXPORT int tc2_trunk_w7_mxfp8_sm120a_enabled() { return 0; }
TC2_EXPORT uint64_t tc2_trunk_w7_mxfp8_sm120a_pt_packed_bytes() { return 0ULL; }
TC2_EXPORT uint64_t tc2_trunk_w7_mxfp8_sm120a_tm_packed_bytes() { return 0ULL; }
TC2_EXPORT uint64_t tc2_trunk_w17_mxfp8_sm120a_tm_fwd_ws_bytes(int) { return 0ULL; }
TC2_EXPORT uint64_t tc2_trunk_w17_mxfp8_sm120a_tm_bwd_ws_bytes(int) { return 0ULL; }
TC2_EXPORT uint64_t tc2_trunk_w17_mxfp8_sm120a_tm_bwd_v2_ws_bytes(int) { return 0ULL; }
TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_warmup(int) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_probe_sf_map(uint32_t*, uint32_t*, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_probe_peak(int, int, int, float*, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_pt_quant_weights(const void*, void*, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_pt_quant_weights_batch(const void* const*, void* const*, int, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_pt_fwd_cfg(const void*, void*, const void*, const uint8_t*, uint32_t*, float*, int, int, int, int, float, int, void*, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_pt_fwd_q(const void*, void*, const void*, const void*, const uint8_t*, uint32_t*, float*, int, int, int, int, float, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w18_mxfp8_sm120a_pt_fwd_skip_out(const void*, const void*, const uint8_t*, uint32_t*, float*, int, int, float, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_pt_bwd_cfg(const void*, const void*, void*, const void*, const uint8_t*, const uint32_t*, const float*, int, int, int, void*, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_pt_bwd_q(const void*, const void*, void*, const void*, const void*, const uint8_t*, const uint32_t*, const float*, int, int, int, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_tm_quant_weights(const void*, void*, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_tm_quant_weights_batch(const void* const*, void* const*, int, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_tm_fwd_sat(const void*, void*, const void*, const uint8_t*, const uint8_t*, const float*, void*, void*, uint8_t*, uint8_t*, void*, uint8_t*, float*, float*, int, int, int, float, float, int, void*, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_tm_fwd_q(const void*, void*, const void*, const uint8_t*, const uint8_t*, const float*, void*, void*, uint8_t*, uint8_t*, void*, uint8_t*, float*, float*, int, int, int, float, float, int, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_tm_bwd_sat(const void*, const void*, void*, const void*, const uint8_t*, const uint8_t*, const float*, const void*, const void*, const uint8_t*, const uint8_t*, const void*, const uint8_t*, const float*, const float*, void*, uint8_t*, void*, void*, uint8_t*, void*, uint8_t*, int, int, int, int, int, void*, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w17_mxfp8_sm120a_tm_bwd_v2(const void*, const void*, void*, const void*, const uint8_t*, const uint8_t*, const float*, const void*, const void*, const uint8_t*, const uint8_t*, const void*, const uint8_t*, const float*, const float*, void*, uint8_t*, void*, void*, uint8_t*, void*, uint8_t*, void*, uint8_t*, void*, uint8_t*, void*, uint8_t*, int, int, int, int, int, void*, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_w7_mxfp8_sm120a_tm_bwd_q(const void*, const void*, void*, const void*, const uint8_t*, const uint8_t*, const float*, const void*, const void*, const uint8_t*, const uint8_t*, const void*, const uint8_t*, const float*, const float*, void*, uint8_t*, void*, void*, uint8_t*, void*, uint8_t*, void*, uint8_t*, void*, uint8_t*, void*, uint8_t*, int, int, int, int, int, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }

}  // extern "C"

#endif  // !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
