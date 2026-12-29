// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Wave 7 (W7-B3) Strictly Opt-In Hopper sm_90a Hybrid FP8-Linear TriAttn + 8-Bit E4M3 Tape TU.
// Unique private namespace: tc2_w7_ta_fp8_proj_sm90a.
// Strictly gated behind BC2_CUDA_FP8=1 (default 0) and runtime cc == 90.
// Zero cudaMalloc / cudaFree / ScratchPool; 100% CMDBUF=1 capture-safe.

#include <cuda_bf16.h>
#include "afm_env.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <mutex>

#include "abi/tc2_arch_ops.h"
#include "abi/tc2_weights_abi.h"
#include "core/tc2_weight_layout.hpp"
#include "kernels/sm90a/ta_fp8_proj_sm90a.cuh"

namespace tc2_w7_ta_fp8_proj_sm90a {
namespace {

inline bool fp8_env_enabled() noexcept {
  const char* v = ariax_formers::afm_getenv("AFM_FP8", "BC2_CUDA_FP8");
  return (v != nullptr && v[0] == '1' && v[1] == '\0');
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
  if (dev >= 0 && dev < 16) {
    const int v = s_sm[dev].load(std::memory_order_acquire);
    if (v > 0) return v;
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
      s_sm[dev].store(sm, std::memory_order_release);
      return sm;
    }
  }
  return 132;
}
inline Tc2Status check_arch_sm90_fp8(int dev) noexcept {
  if (dev < 0) { if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA; }
  const int cc = cached_device_cc(dev);
  if (cc < 0) return TC2_ERR_CUDA;
  return (cc == 90) ? TC2_OK : TC2_ERR_UNSUPPORTED_ARCH;
}

template <typename Fn>
inline cudaError_t set_smem(Fn fn, int dev, size_t bytes, cudaStream_t stream, bool allow_cap = false) {
  if (bytes <= 49152u) return cudaSuccess;
  static std::mutex mu;
  struct Entry { const void* fn; int dev; size_t bytes; };
  static Entry cache[64];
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
  if (nl >= 64) return cudaErrorMemoryAllocation;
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

}  // namespace
}  // namespace tc2_w7_ta_fp8_proj_sm90a

extern "C" {

TC2_EXPORT int tc2_trunk_w7_ta_fp8_proj_sm90a_enabled() {
  return tc2_w7_ta_fp8_proj_sm90a::fp8_env_enabled() ? 1 : 0;
}

TC2_EXPORT uint64_t tc2_trunk_w7_ta_fp8_proj_sm90a_packed_bytes() {
  return tc2_w7_ta_fp8_proj_sm90a::TaFp8ProjPackedLayout::kTotalBytes;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_ta_fp8_proj_sm90a_warmup(int dev) {
  using namespace tc2_w7_ta_fp8_proj_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  if (dev < 0) { if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA; }
  const Tc2Status st = check_arch_sm90_fp8(dev);
  if (st != TC2_OK) return st;
  if (set_smem(ta_fp8_f1_wgmma<false>, dev, fp8_f1::SMEM, nullptr, true) != cudaSuccess) return TC2_ERR_CUDA;
  if (set_smem(ta_fp8_f1_wgmma<true>, dev, fp8_f1::SMEM, nullptr, true) != cudaSuccess) return TC2_ERR_CUDA;
  if (set_smem(ta_fp8_f3_wgmma<false, false>, dev, fp8_f3::SMEM, nullptr, true) != cudaSuccess) return TC2_ERR_CUDA;
  if (set_smem(ta_fp8_f3_wgmma<false, true>,  dev, fp8_f3::SMEM, nullptr, true) != cudaSuccess) return TC2_ERR_CUDA;
  if (set_smem(ta_fp8_f3_wgmma<true, false>, dev, fp8_f3::SMEM, nullptr, true) != cudaSuccess) return TC2_ERR_CUDA;
  if (set_smem(ta_fp8_f3_wgmma<true, true>, dev, fp8_f3::SMEM, nullptr, true) != cudaSuccess) return TC2_ERR_CUDA;
  if (set_smem(ta_fp8_b3_wgmma<false, false, false>, dev, 49152u, nullptr, true) != cudaSuccess) return TC2_ERR_CUDA;
  if (set_smem(ta_fp8_b1_wgmma, dev, 86528u, nullptr, true) != cudaSuccess) return TC2_ERR_CUDA;
  return TC2_OK;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_ta_fp8_proj_sm90a_quant_weights(
    const void* bf16_sublayer, void* fp8_packed_out, void* stream_v) {
  using namespace tc2_w7_ta_fp8_proj_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status st = check_arch_sm90_fp8(-1);
  if (st != TC2_OK) return st;
  if (!bf16_sublayer || !fp8_packed_out) return TC2_ERR_INVALID_ARG;
  using WL = tc2::trunk::TriAttnSm90Layout;
  const uint8_t* p = static_cast<const uint8_t*>(bf16_sublayer);
  const TaFp8ProjPtrs q = unpack_ta_fp8_w(fp8_packed_out);
  ta_fp8_quant_weights_kernel<<<8, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      reinterpret_cast<const bf*>(p + WL::kW4),
      reinterpret_cast<const bf*>(p + WL::kWb16),
      reinterpret_cast<const float*>(p + WL::kWbF32),
      reinterpret_cast<const float*>(p + WL::kGbF32),
      reinterpret_cast<const float*>(p + WL::kBoF32),
      reinterpret_cast<const bf*>(p + WL::kWo),
      reinterpret_cast<const float*>(p + WL::kGamma),
      reinterpret_cast<const float*>(p + WL::kBeta),
      const_cast<uint8_t*>(q.w4_q), const_cast<uint8_t*>(q.w4_t_q),
      const_cast<uint8_t*>(q.wo_q), const_cast<uint8_t*>(q.wo_t_q),
      const_cast<float*>(q.sw4), const_cast<float*>(q.sw4_t),
      const_cast<float*>(q.swo), const_cast<float*>(q.swo_t),
      const_cast<bf*>(q.wb16), const_cast<float*>(q.wb_f32),
      const_cast<float*>(q.gb_f32), const_cast<float*>(q.bo_f32),
      const_cast<float*>(q.gamma), const_cast<float*>(q.beta));
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_ta_fp8_proj_sm90a_f1(
    const void* x_in_v, const void* fp8_packed_w, const uint8_t* mask,
    void* q_out_v, void* k_out_v, void* v_out_v, void* g_out_v,
    void* bias_out_v, float* ln_stats_out,
    int L, int skip_bias, float eps, void* stream_v) {
  using namespace tc2_w7_ta_fp8_proj_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status st = check_arch_sm90_fp8(dev);
  if (st != TC2_OK) return st;
  if (!x_in_v || !fp8_packed_w || !q_out_v || !k_out_v || !v_out_v || !g_out_v || L <= 0 || L > 640)
    return TC2_ERR_INVALID_ARG;
  const int T = L * L;
  const int ntiles = (T + fp8_f1::BM - 1) / fp8_f1::BM;
  const TaFp8ProjPtrs q = unpack_ta_fp8_w(fp8_packed_w);
  CUtensorMap xmap, wmap, qmap, kmap, vmap, gmap;
  const uint64_t xd[2] = {128, static_cast<uint64_t>(T)}, xs[1] = {128};
  const uint32_t xb[2] = {64, 128};
  const uint64_t wd[2] = {128, 512}, ws[1] = {128};
  const uint32_t wb[2] = {128, 128};
  const uint32_t ob[2] = {64, 64};
  if (!make_map<2>(&xmap, x_in_v, xd, xs, xb, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !make_map<2>(&wmap, q.w4_q, wd, ws, wb, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1) ||
      !make_map<2>(&qmap, q_out_v, xd, xs, ob, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !make_map<2>(&kmap, k_out_v, xd, xs, ob, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !make_map<2>(&vmap, v_out_v, xd, xs, ob, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !make_map<2>(&gmap, g_out_v, xd, xs, ob, CU_TENSOR_MAP_SWIZZLE_128B))
    return TC2_ERR_CUDA;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  const int sms = cached_sm_count(dev);
  const unsigned grid = static_cast<unsigned>(ntiles < sms ? ntiles : sms);
  if (skip_bias) {
    if (set_smem(ta_fp8_f1_wgmma<true>, dev, fp8_f1::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    ta_fp8_f1_wgmma<true><<<grid, fp8_f1::THREADS, fp8_f1::SMEM, stream>>>(
        L, T, ntiles, eps, kSqrtD, xmap, wmap, qmap, kmap, vmap, gmap,
        q.sw4, q.wb_f32, q.gamma, q.beta, mask, static_cast<bf*>(bias_out_v), reinterpret_cast<float2*>(ln_stats_out));
  } else {
    if (set_smem(ta_fp8_f1_wgmma<false>, dev, fp8_f1::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA;
    ta_fp8_f1_wgmma<false><<<grid, fp8_f1::THREADS, fp8_f1::SMEM, stream>>>(
        L, T, ntiles, eps, kSqrtD, xmap, wmap, qmap, kmap, vmap, gmap,
        q.sw4, q.wb_f32, q.gamma, q.beta, mask, static_cast<bf*>(bias_out_v), reinterpret_cast<float2*>(ln_stats_out));
  }
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_ta_fp8_proj_sm90a_f3(
    const void* g_in_v, const void* o_in_v, const void* x_in_v, void* y_out_v,
    const void* fp8_packed_w, const uint8_t* mask, const uint8_t* keep_u8, const float* kr_ptr,
    int L, int add_res, void* stream_v) {
  using namespace tc2_w7_ta_fp8_proj_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status st = check_arch_sm90_fp8(dev);
  if (st != TC2_OK) return st;
  if (!g_in_v || !o_in_v || !y_out_v || !fp8_packed_w || L <= 0 || L > 640)
    return TC2_ERR_INVALID_ARG;
  if (add_res && !x_in_v) return TC2_ERR_INVALID_ARG;
  const int T = L * L;
  const int nchunks = (T + 63) / 64, ntiles = (nchunks + 1) / 2;
  const TaFp8ProjPtrs q = unpack_ta_fp8_w(fp8_packed_w);
  CUtensorMap gmap, omap, wmap, ymap;
  const uint64_t td[2] = {128, static_cast<uint64_t>(T)}, ts[1] = {128};
  const uint32_t tb[2] = {64, 64};
  const uint64_t wd[2] = {128, 128}, ws[1] = {128};
  const uint32_t wb[2] = {128, 128};
  if (!make_map<2>(&gmap, g_in_v, td, ts, tb, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !make_map<2>(&omap, o_in_v, td, ts, tb, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !make_map<2>(&wmap, q.wo_q, wd, ws, wb, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1) ||
      !make_map<2>(&ymap, y_out_v, td, ts, tb, CU_TENSOR_MAP_SWIZZLE_128B))
    return TC2_ERR_CUDA;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  const int sms = cached_sm_count(dev);
  const unsigned grid = static_cast<unsigned>(ntiles < sms ? ntiles : sms);
  const bool hd = (keep_u8 != nullptr && kr_ptr != nullptr);
  #define LF3(AR, HD) do { \
    if (set_smem(ta_fp8_f3_wgmma<AR, HD>, dev, fp8_f3::SMEM, stream) != cudaSuccess) return TC2_ERR_CUDA; \
    ta_fp8_f3_wgmma<AR, HD><<<grid, fp8_f3::THREADS, fp8_f3::SMEM, stream>>>( \
        L, T, ntiles, gmap, omap, wmap, ymap, static_cast<const bf*>(x_in_v), q.swo, q.bo_f32, q.gb_f32, keep_u8, kr_ptr, mask); \
  } while (0)
  if (add_res && hd) LF3(true, true);
  else if (add_res) LF3(true, false);
  else if (hd) LF3(false, true);
  else LF3(false, false);
  #undef LF3
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_ta_fp8_proj_sm90a_b3(
    const void* dy_v, const void* g_in_v, const void* o_in_v,
    const void* fp8_packed_w, const uint8_t* mask, const uint8_t* keep_u8, const float* kr_ptr,
    void* d_o_out_v, void* d_g_out_v, void* seed_out_v, float* delta_out,
    int L, int add_res, int add_dz, void* stream_v) {
  using namespace tc2_w7_ta_fp8_proj_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status st = check_arch_sm90_fp8(dev);
  if (st != TC2_OK) return st;
  if (!dy_v || !g_in_v || !o_in_v || !fp8_packed_w || !d_o_out_v || !d_g_out_v || L <= 0 || L > 640)
    return TC2_ERR_INVALID_ARG;
  if (add_res && !seed_out_v) return TC2_ERR_INVALID_ARG;
  const TaFp8ProjPtrs q = unpack_ta_fp8_w(fp8_packed_w);
  const int T = L * L;
  const unsigned grid = static_cast<unsigned>((T + 127) / 128);
  const bool hd = (keep_u8 != nullptr && kr_ptr != nullptr);
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  constexpr size_t kSmem = 36864u;
  #define LB3(AR, HD, AD) \
    ta_fp8_b3_wgmma<AR, HD, AD><<<grid, 256, kSmem, stream>>>( \
        L, T, static_cast<const bf*>(dy_v), static_cast<const bf*>(g_in_v), static_cast<const bf*>(o_in_v), \
        q.wo_t_q, q.swo_t, q.gb_f32, mask, keep_u8, kr_ptr, \
        static_cast<bf*>(d_o_out_v), static_cast<bf*>(d_g_out_v), static_cast<bf*>(seed_out_v), delta_out)
  if (add_res) {
    if (hd && add_dz) LB3(true, true, true);
    else if (hd) LB3(true, true, false);
    else if (add_dz) LB3(true, false, true);
    else LB3(true, false, false);
  } else {
    if (hd) LB3(false, true, false);
    else LB3(false, false, false);
  }
  #undef LB3
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_ta_fp8_proj_sm90a_b1(
    const void* dq_v, const void* dk_v, const void* dv_v, const void* dg_v,
    const void* x_in_v, const void* seed_in_v, const float* db_in, const float* ln_stats,
    const void* fp8_packed_w, const uint8_t* mask, void* dz_out_v,
    int L, void* stream_v) {
  using namespace tc2_w7_ta_fp8_proj_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA;
  const Tc2Status st = check_arch_sm90_fp8(dev);
  if (st != TC2_OK) return st;
  if (!dq_v || !dk_v || !dv_v || !dg_v || !x_in_v || !ln_stats || !fp8_packed_w || !dz_out_v || L <= 0 || L > 640)
    return TC2_ERR_INVALID_ARG;
  const TaFp8ProjPtrs q = unpack_ta_fp8_w(fp8_packed_w);
  const int T = L * L;
  const unsigned grid = static_cast<unsigned>((T + 127) / 128);
  constexpr size_t kSmem = 86528u;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_v);
  if (set_smem(ta_fp8_b1_wgmma, dev, kSmem, stream) != cudaSuccess) return TC2_ERR_CUDA;
  ta_fp8_b1_wgmma<<<grid, 256, kSmem, stream>>>(
      L, T, static_cast<const bf*>(dq_v), static_cast<const bf*>(dk_v),
      static_cast<const bf*>(dv_v), static_cast<const bf*>(dg_v),
      static_cast<const bf*>(x_in_v), static_cast<const bf*>(seed_in_v),
      db_in, reinterpret_cast<const float2*>(ln_stats),
      q.w4_t_q, q.sw4_t, q.wb_f32, q.gamma, mask, static_cast<bf*>(dz_out_v));
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_tape_pack_e4m3_f16s(
    const void* src_bf16, void* dst_q_u8, void* dst_s_f16, int64_t n_rows, void* stream_v) {
  using namespace tc2_w7_ta_fp8_proj_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status st = check_arch_sm90_fp8(-1);
  if (st != TC2_OK) return st;
  if (!src_bf16 || !dst_q_u8 || !dst_s_f16 || n_rows <= 0) return TC2_ERR_INVALID_ARG;
  const unsigned grid = static_cast<unsigned>((n_rows + 7) / 8);
  tape_pack_e4m3_f16s_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(src_bf16), static_cast<uint8_t*>(dst_q_u8),
      static_cast<__half*>(dst_s_f16), n_rows);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_tape_unpack_e4m3_f16s(
    const void* src_q_u8, const void* src_s_f16, void* dst_bf16, int64_t n_rows, void* stream_v) {
  using namespace tc2_w7_ta_fp8_proj_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status st = check_arch_sm90_fp8(-1);
  if (st != TC2_OK) return st;
  if (!src_q_u8 || !src_s_f16 || !dst_bf16 || n_rows <= 0) return TC2_ERR_INVALID_ARG;
  const unsigned grid = static_cast<unsigned>((n_rows + 7) / 8);
  tape_unpack_e4m3_f16s_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const uint8_t*>(src_q_u8), static_cast<const __half*>(src_s_f16),
      static_cast<bf*>(dst_bf16), n_rows);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_tape_pack_e4m3_f32s(
    const void* src_bf16, void* dst_q_u8, void* dst_s_f32, int64_t n_rows, void* stream_v) {
  using namespace tc2_w7_ta_fp8_proj_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status st = check_arch_sm90_fp8(-1);
  if (st != TC2_OK) return st;
  if (!src_bf16 || !dst_q_u8 || !dst_s_f32 || n_rows <= 0) return TC2_ERR_INVALID_ARG;
  const unsigned grid = static_cast<unsigned>((n_rows + 7) / 8);
  tape_pack_e4m3_f32s_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const bf*>(src_bf16), static_cast<uint8_t*>(dst_q_u8),
      static_cast<float*>(dst_s_f32), n_rows);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_w7_tape_unpack_e4m3_f32s(
    const void* src_q_u8, const void* src_s_f32, void* dst_bf16, int64_t n_rows, void* stream_v) {
  using namespace tc2_w7_ta_fp8_proj_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status st = check_arch_sm90_fp8(-1);
  if (st != TC2_OK) return st;
  if (!src_q_u8 || !src_s_f32 || !dst_bf16 || n_rows <= 0) return TC2_ERR_INVALID_ARG;
  const unsigned grid = static_cast<unsigned>((n_rows + 7) / 8);
  tape_unpack_e4m3_f32s_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      static_cast<const uint8_t*>(src_q_u8), static_cast<const float*>(src_s_f32),
      static_cast<bf*>(dst_bf16), n_rows);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

}  // extern "C"
