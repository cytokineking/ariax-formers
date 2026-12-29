// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Translation unit for Hopper (sm_90a) WGMMA + TMA Wide Pairformer & Diffusion
// FFN kernels:
//   - pf_wide_swiglu_up_sm90a_kernel  (C_z in {256, 384, 512}, BM=64, BN=128, BK=64)
//   - pf_wide_trimul_proj_sm90a_kernel (C_z in {256, 384, 512}, BM=64, BN=128, BK=64)
//   - pf_diff_ffn_up_sm90a_kernel     (C_s=768, H=1536, BM=64 or BM=128)
//   - pf_diff_ffn_down_sm90a_kernel   (C_s=768, H=1536, fused gated residual write)
//
// ALL Hopper wgmma / TMA / mbarrier instructions are strictly guarded by:
//   #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)

#include "pf_wide_diff_sm90a.cuh"

#if __has_include("core/afm_env.hpp")
#include "core/afm_env.hpp"
#define AFM_SM90A_WIDE_HAS_ENV 1
#elif __has_include("afm_env.hpp")
#include "afm_env.hpp"
#define AFM_SM90A_WIDE_HAS_ENV 1
#else
#define AFM_SM90A_WIDE_HAS_ENV 0
#endif

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#endif

namespace ariax_formers::pf {
namespace {

std::atomic<int32_t> g_hopper_wide_override{-1};

inline int32_t hopper_wide_mode_cached(bool capturing) noexcept {
  const int32_t ov = g_hopper_wide_override.load(std::memory_order_acquire);
  if (ov >= 0) return ov;
  static std::atomic<int32_t> env_cached{-1};
  const int32_t cur = env_cached.load(std::memory_order_acquire);
  if (cur >= 0) return cur;
  // Never call getenv inside CUDA Graph capture.
  if (capturing) return AFM_HOPPER_WIDE_AUTO;
#if AFM_SM90A_WIDE_HAS_ENV
  const char* raw = ariax_formers::afm_getenv("AFM_HOPPER_WIDE", nullptr);
#else
  const char* raw = std::getenv("AFM_HOPPER_WIDE");
#endif
  const int32_t parsed = afm_sm90a_parse_hopper_wide_mode(raw);
  env_cached.store(parsed, std::memory_order_release);
  return parsed;
}

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

using bf = __nv_bfloat16;

inline bool hw_aligned16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline int32_t hw_query_arch_id() noexcept {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 0;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return 0;
  }
  return maj * 10 + min;
}

inline bool hw_stream_capturing(cudaStream_t stream) noexcept {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  return (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) || (cap != cudaStreamCaptureStatusNone);
}

inline const void* hw_current_cu_ctx() noexcept {
  using Fn = CUresult(CUDAAPI*)(CUcontext*);
  static const Fn fn = []() noexcept -> Fn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    const auto st = cudaGetDriverEntryPointByVersion(
        "cuCtxGetCurrent", &p, 12000, cudaEnableDefault, &qr);
#else
    const auto st = cudaGetDriverEntryPoint(
        "cuCtxGetCurrent", &p, cudaEnableDefault, &qr);
#endif
    return (st == cudaSuccess && qr == cudaDriverEntryPointSuccess)
               ? reinterpret_cast<Fn>(p)
               : nullptr;
  }();
  if (!fn) return nullptr;
  CUcontext ctx = nullptr;
  return (fn(&ctx) == CUDA_SUCCESS) ? static_cast<const void*>(ctx) : nullptr;
}

template <typename Fn>
inline cudaError_t hw_ensure_smem(Fn kernel, uint32_t bytes) noexcept {
  static std::mutex mtx;
  struct Entry {
    const void* fn;
    const void* ctx;
    int dev;
    uint32_t bytes;
  };
  static constexpr int kCap = 64;
  static Entry entries[kCap]{};
  static int n = 0;

  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return e;
  const void* k = reinterpret_cast<const void*>(kernel);
  const void* ctx = hw_current_cu_ctx();
  std::lock_guard<std::mutex> lk(mtx);
  if (ctx != nullptr) {
    for (int i = 0; i < n; ++i) {
      if (entries[i].fn == k && entries[i].dev == dev &&
          entries[i].ctx == ctx && entries[i].bytes >= bytes) {
        return cudaSuccess;
      }
    }
  }
  e = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
  if (e != cudaSuccess) return e;
  if (ctx != nullptr) {
    for (int i = 0; i < n; ++i) {
      if (entries[i].fn == k && entries[i].dev == dev && entries[i].ctx == ctx) {
        entries[i].bytes = bytes;
        return cudaSuccess;
      }
    }
    if (n < kCap) entries[n++] = {k, ctx, dev, bytes};
  }
  return cudaSuccess;
}

inline PFN_cuTensorMapEncodeTiled_v12000 hw_tma_encoder() noexcept {
  static const auto fn = []() noexcept -> PFN_cuTensorMapEncodeTiled_v12000 {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    const auto st = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qr);
#else
    const auto st = cudaGetDriverEntryPoint(
        "cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
#endif
    return (st == cudaSuccess && qr == cudaDriverEntryPointSuccess)
               ? reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p)
               : nullptr;
  }();
  return fn;
}

inline bool hw_make_tmap_weight_2d(
    CUtensorMap* out, const void* ptr, uint32_t rows, uint32_t K) noexcept {
  if (!out || !ptr || !hw_aligned16(ptr) || ((K & 63u) != 0u) || rows == 0u) return false;
  const auto enc = hw_tma_encoder();
  if (!enc) return false;
  cuuint64_t gdim[2] = {static_cast<cuuint64_t>(K), static_cast<cuuint64_t>(rows)};
  cuuint64_t gstr[1] = {static_cast<cuuint64_t>(K) * 2ULL};
  cuuint32_t bdim[2] = {64u, 64u};
  cuuint32_t estr[2] = {1u, 1u};
  const CUresult r = enc(
      out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(ptr),
      gdim, gstr, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

struct HwScopedProfile {
  bool active = false;
  const char* name = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t e0 = nullptr;
  cudaEvent_t e1 = nullptr;
  uint32_t m = 0u, n = 0u, k = 0u;

  HwScopedProfile(bool enable, const char* nm, cudaStream_t s, uint32_t M, uint32_t N, uint32_t K) noexcept
      : active(enable), name(nm), stream(s), m(M), n(N), k(K) {
    if (!active) return;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
      if (e0) cudaEventDestroy(e0);
      if (e1) cudaEventDestroy(e1);
      e0 = nullptr; e1 = nullptr; active = false;
      return;
    }
    if (cudaEventRecord(e0, stream) != cudaSuccess) active = false;
  }

  ~HwScopedProfile() noexcept {
    if (active && e0 && e1) {
      if (cudaEventRecord(e1, stream) == cudaSuccess &&
          cudaEventSynchronize(e1) == cudaSuccess) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess) {
          std::fprintf(stderr, "[ariax-formers:sm90a] %s M=%u N=%u K=%u %.4f ms\n",
                       name, m, n, k, ms);
        }
      }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
  }
};

// ============================================================================
// Hopper sm_90a PTX Primitives (STRICTLY guarded: 900 <= __CUDA_ARCH__ < 1000)
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)

__device__ __forceinline__ uint32_t hw_sa(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int hw_swz64(int row, int c8) {
  return row * 8 + (c8 ^ (row & 7));
}

__device__ __forceinline__ uint32_t hw_pack2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ float hw_bf_lo(uint32_t v) {
  return __uint_as_float(v << 16);
}

__device__ __forceinline__ float hw_bf_hi(uint32_t v) {
  return __uint_as_float(v & 0xffff0000u);
}

__device__ __forceinline__ float hw_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float hw_silu(float x) {
  return x * hw_sigmoid(x);
}

__device__ __forceinline__ float hw_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

__device__ __forceinline__ void hw_fence_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void hw_fence_mbar_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void hw_mbar_init(uint32_t maddr, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(maddr), "r"(count) : "memory");
}

__device__ __forceinline__ void hw_mbar_expect_tx(uint32_t maddr, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(maddr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void hw_mbar_wait(uint32_t maddr, uint32_t phase) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "HW90_MBAR_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra HW90_MBAR_WAIT_%=;\n"
      "}\n" :: "r"(maddr), "r"(phase) : "memory");
}

__device__ __forceinline__ void hw_tma_load_2d(
    const void* map, uint32_t dst_smem, uint32_t mbar_smem, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst_smem), "l"(map), "r"(mbar_smem), "r"(c0), "r"(c1) : "memory");
}

__device__ __forceinline__ void hw_cp16_z(uint32_t dst, const void* src, bool pred) {
  const uint32_t sb = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(sb) : "memory");
}

__device__ __forceinline__ void hw_cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void hw_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void hw_wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void hw_wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void hw_wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint64_t hw_gdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t swz) {
  uint64_t d = static_cast<uint64_t>((saddr >> 4) & 0x3fffu);
  d |= static_cast<uint64_t>((lbo >> 4) & 0x3fffu) << 16;
  d |= static_cast<uint64_t>((sbo >> 4) & 0x3fffu) << 32;
  d |= static_cast<uint64_t>(swz & 3u) << 62;
  return d;
}

__device__ __forceinline__ uint64_t hw_dk128(uint32_t s) {
  return hw_gdesc(s, 16u, 1024u, 1u);
}

#define HW90_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define HW90_D16(b) HW90_D8(b), HW90_D8(b+8)
#define HW90_D32(b) HW90_D16(b), HW90_D16(b+16)
#define HW90_D64(b) HW90_D32(b), HW90_D32(b+32)
#define HW90_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int SD>
__device__ __forceinline__ void hw_wgmma_m64n128k16_ss(float (&d)[64], uint64_t a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      HW90_L64 ", %64, %65, %66, 1, 1, 0, 0;\n"
      : HW90_D64(0) : "l"(a), "l"(b), "n"(SD));
}

#undef HW90_L64
#undef HW90_D64
#undef HW90_D32
#undef HW90_D16
#undef HW90_D8

// Cooperative row normalization stats (mean, rstd) for BM rows x K elements (1 warp/row round-robin).
template <uint32_t BM, uint32_t NTHREADS>
__device__ __forceinline__ void hw_compute_row_norm_stats(
    const bf* __restrict__ x_in,
    uint32_t m0, uint32_t M, uint32_t K,
    uint8_t norm_kind, float eps,
    float* s_mean, float* s_rstd, uint32_t tid) {
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  constexpr uint32_t kWarps = NTHREADS / 32u;
  const float inv_k = 1.0f / static_cast<float>(K);
  for (uint32_t r = wid; r < BM; r += kWarps) {
    const uint32_t gr = m0 + r;
    if (norm_kind == AFM_PF_NORM_IDENTITY || gr >= M) {
      if (lane == 0u) {
        s_mean[r] = 0.0f;
        s_rstd[r] = 1.0f;
      }
      continue;
    }
    const uint4* row_u4 = reinterpret_cast<const uint4*>(x_in + static_cast<uint64_t>(gr) * K);
    const uint32_t n_u4 = K >> 3;
    float mean = 0.0f;
    float sum_sq = 0.0f;
    if (norm_kind == AFM_PF_NORM_LN) {
      float sum = 0.0f;
      for (uint32_t c8 = lane; c8 < n_u4; c8 += 32u) {
        const uint4 v = row_u4[c8];
        const float f0 = hw_bf_lo(v.x), f1 = hw_bf_hi(v.x);
        const float f2 = hw_bf_lo(v.y), f3 = hw_bf_hi(v.y);
        const float f4 = hw_bf_lo(v.z), f5 = hw_bf_hi(v.z);
        const float f6 = hw_bf_lo(v.w), f7 = hw_bf_hi(v.w);
        sum += (f0 + f1) + (f2 + f3) + (f4 + f5) + (f6 + f7);
      }
      mean = hw_warp_sum(sum) * inv_k;
      for (uint32_t c8 = lane; c8 < n_u4; c8 += 32u) {
        const uint4 v = row_u4[c8];
        const float d0 = hw_bf_lo(v.x) - mean, d1 = hw_bf_hi(v.x) - mean;
        const float d2 = hw_bf_lo(v.y) - mean, d3 = hw_bf_hi(v.y) - mean;
        const float d4 = hw_bf_lo(v.z) - mean, d5 = hw_bf_hi(v.z) - mean;
        const float d6 = hw_bf_lo(v.w) - mean, d7 = hw_bf_hi(v.w) - mean;
        sum_sq += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 +
                  d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
      }
    } else {
      for (uint32_t c8 = lane; c8 < n_u4; c8 += 32u) {
        const uint4 v = row_u4[c8];
        const float f0 = hw_bf_lo(v.x), f1 = hw_bf_hi(v.x);
        const float f2 = hw_bf_lo(v.y), f3 = hw_bf_hi(v.y);
        const float f4 = hw_bf_lo(v.z), f5 = hw_bf_hi(v.z);
        const float f6 = hw_bf_lo(v.w), f7 = hw_bf_hi(v.w);
        sum_sq += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3 +
                  f4 * f4 + f5 * f5 + f6 * f6 + f7 * f7;
      }
    }
    const float tot_sq = hw_warp_sum(sum_sq);
    if (lane == 0u) {
      const float var = tot_sq * inv_k;
      s_mean[r] = mean;
      s_rstd[r] = rsqrtf(var + eps);
    }
  }
}

// Stage [BM, BK=64] BF16 tile of optionally LN/RMS-normalized input into SWIZZLE_128B SMEM.
template <uint32_t BM, uint32_t NTHREADS>
__device__ __forceinline__ void hw_stage_a_tile_norm(
    uint4* sA_u4,
    const bf* __restrict__ x_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const float* s_mean,
    const float* s_rstd,
    uint32_t m0, uint32_t M, uint32_t k0, uint32_t K,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset,
    uint32_t tid) {
  constexpr uint32_t kTotalU4 = BM * 8u;
  for (uint32_t idx = tid; idx < kTotalU4; idx += NTHREADS) {
    const uint32_t r = idx >> 3;
    const uint32_t c8 = idx & 7u;
    const uint32_t gr = m0 + r;
    if (gr >= M) {
      sA_u4[hw_swz64(static_cast<int>(r), static_cast<int>(c8))] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const bf* src = x_in + static_cast<uint64_t>(gr) * K + k0 + c8 * 8u;
    const uint4 raw = *reinterpret_cast<const uint4*>(src);
    if (norm_kind == AFM_PF_NORM_IDENTITY) {
      sA_u4[hw_swz64(static_cast<int>(r), static_cast<int>(c8))] = raw;
      continue;
    }
    const float mean = s_mean[r];
    const float rstd = s_rstd[r];
    const uint32_t ck = k0 + c8 * 8u;
    float vals[8] = {
        hw_bf_lo(raw.x), hw_bf_hi(raw.x), hw_bf_lo(raw.y), hw_bf_hi(raw.y),
        hw_bf_lo(raw.z), hw_bf_hi(raw.z), hw_bf_lo(raw.w), hw_bf_hi(raw.w)};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = (vals[i] - mean) * rstd;
      if (has_scale && ln_s) v *= ln_s[ck + i];
      if (has_offset && ln_b) v += ln_b[ck + i];
      vals[i] = v;
    }
    uint4 packed;
    packed.x = hw_pack2(vals[0], vals[1]);
    packed.y = hw_pack2(vals[2], vals[3]);
    packed.z = hw_pack2(vals[4], vals[5]);
    packed.w = hw_pack2(vals[6], vals[7]);
    sA_u4[hw_swz64(static_cast<int>(r), static_cast<int>(c8))] = packed;
  }
}

// Fallback cp.async loader for sB[128, 64] (two [64, 64] weight blocks) into SWIZZLE_128B SMEM.
template <uint32_t NTHREADS>
__device__ __forceinline__ void hw_stage_b_pair_cpasync(
    uint4* sB_u4,
    const bf* __restrict__ w_a,
    const bf* __restrict__ w_b,
    uint32_t n0, uint32_t N_rows, uint32_t k0, uint32_t K,
    uint32_t tid) {
  constexpr uint32_t kHalfU4 = 64u * 8u;
  for (uint32_t idx = tid; idx < kHalfU4; idx += NTHREADS) {
    const uint32_t r = idx >> 3;
    const uint32_t c8 = idx & 7u;
    const uint32_t gn = n0 + r;
    const bool ok = (gn < N_rows);
    const bf* sa_ptr = ok ? (w_a + static_cast<uint64_t>(gn) * K + k0 + c8 * 8u) : w_a;
    const bf* sb_ptr = ok ? (w_b + static_cast<uint64_t>(gn) * K + k0 + c8 * 8u) : w_b;
    hw_cp16_z(hw_sa(&sB_u4[hw_swz64(static_cast<int>(r), static_cast<int>(c8))]), sa_ptr, ok);
    hw_cp16_z(hw_sa(&sB_u4[kHalfU4 + hw_swz64(static_cast<int>(r), static_cast<int>(c8))]), sb_ptr, ok);
  }
  hw_cp_commit();
}

template <uint32_t NTHREADS>
__device__ __forceinline__ void hw_stage_b_single_cpasync(
    uint4* sB_u4,
    const bf* __restrict__ w,
    uint32_t n0, uint32_t N_rows, uint32_t k0, uint32_t K,
    uint32_t tid) {
  constexpr uint32_t kTotalU4 = 128u * 8u;
  for (uint32_t idx = tid; idx < kTotalU4; idx += NTHREADS) {
    const uint32_t r = idx >> 3;
    const uint32_t c8 = idx & 7u;
    const uint32_t gn = n0 + r;
    const bool ok = (gn < N_rows);
    const bf* ptr = ok ? (w + static_cast<uint64_t>(gn) * K + k0 + c8 * 8u) : w;
    hw_cp16_z(hw_sa(&sB_u4[hw_swz64(static_cast<int>(r), static_cast<int>(c8))]), ptr, ok);
  }
  hw_cp_commit();
}

// Compute one K=64 tile of m64n128k16 WGMMA (4 k16 steps).
__device__ __forceinline__ void hw_k64_wgmma(
    float (&acc)[64], uint32_t sa_base, uint32_t sb_base, bool is_first_k) {
  if (is_first_k) {
    hw_wgmma_m64n128k16_ss<0>(acc, hw_dk128(sa_base + 0u), hw_dk128(sb_base + 0u));
  } else {
    hw_wgmma_m64n128k16_ss<1>(acc, hw_dk128(sa_base + 0u), hw_dk128(sb_base + 0u));
  }
  hw_wgmma_m64n128k16_ss<1>(acc, hw_dk128(sa_base + 32u), hw_dk128(sb_base + 32u));
  hw_wgmma_m64n128k16_ss<1>(acc, hw_dk128(sa_base + 64u), hw_dk128(sb_base + 64u));
  hw_wgmma_m64n128k16_ss<1>(acc, hw_dk128(sa_base + 96u), hw_dk128(sb_base + 96u));
}

#endif  // __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000

// ============================================================================
// 1. Wide SwiGLU Fused Up+Gate Kernel (C_z in {256, 384, 512}, BM=64, BN=128)
//    & Wide TriMul Input Proj + Sigmoid Gate Kernel (fused p * sigmoid(g))
//    IS_TRIMUL=false: silu(a) * b    IS_TRIMUL=true: p * sigmoid(g)
// ============================================================================
template <bool IS_TRIMUL, bool USE_TMA>
__global__ void __launch_bounds__(128, 2)
pf_wide_paired_gate_sm90a_kernel(
    const __grid_constant__ CUtensorMap tm_wa,
    const __grid_constant__ CUtensorMap tm_wb,
    const bf* __restrict__ x_in,
    const bf* __restrict__ w_a,
    const bf* __restrict__ w_b,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const float* __restrict__ b_a,
    const float* __restrict__ b_b,
    bf* __restrict__ out,
    uint32_t M, uint32_t K, uint32_t H,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  uint4* sA = reinterpret_cast<uint4*>(smem_raw);               // 16 KiB: [2][64][64] bf16
  uint4* sB = reinterpret_cast<uint4*>(smem_raw + 16384u);      // 32 KiB: [2][128][64] bf16
  float* s_mean = reinterpret_cast<float*>(smem_raw + 49152u);  // 256 B
  float* s_rstd = reinterpret_cast<float*>(smem_raw + 49408u);  // 256 B
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + 49664u);

  const uint32_t tid = threadIdx.x;
  const uint32_t m0 = blockIdx.x * kHopperWideBm64;
  const uint32_t n0 = blockIdx.y * 64u;
  if (m0 >= M || n0 >= H) return;

  if constexpr (USE_TMA) {
    if (tid == 0u) {
      hw_mbar_init(hw_sa(&mbar[0]), 1u);
      hw_mbar_init(hw_sa(&mbar[1]), 1u);
      hw_fence_mbar_init();
    }
  }
  hw_compute_row_norm_stats<kHopperWideBm64, 128u>(
      x_in, m0, M, K, norm_kind, eps, s_mean, s_rstd, tid);
  __syncthreads();

  const uint32_t n_k = K / kHopperWideBk;
  // Stage 0 prologue.
  hw_stage_a_tile_norm<kHopperWideBm64, 128u>(
      sA, x_in, ln_s, ln_b, s_mean, s_rstd,
      m0, M, 0u, K, norm_kind, has_scale, has_offset, tid);
  if constexpr (USE_TMA) {
    if (tid == 0u) {
      hw_mbar_expect_tx(hw_sa(&mbar[0]), 16384u);
      hw_tma_load_2d(&tm_wa, hw_sa(sB), hw_sa(&mbar[0]), 0, static_cast<int>(n0));
      hw_tma_load_2d(&tm_wb, hw_sa(sB) + 8192u, hw_sa(&mbar[0]), 0, static_cast<int>(n0));
    }
  } else {
    hw_stage_b_pair_cpasync<128u>(sB, w_a, w_b, n0, H, 0u, K, tid);
  }
  __syncthreads();

  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.0f;

  for (uint32_t kt = 0u; kt < n_k; ++kt) {
    const uint32_t cur = kt & 1u;
    const uint32_t nxt = cur ^ 1u;
    const uint32_t phase = (kt >> 1) & 1u;
    if constexpr (USE_TMA) {
      hw_mbar_wait(hw_sa(&mbar[cur]), phase);
    } else {
      hw_cp_wait<0>();
    }
    __syncthreads();
    hw_fence_async();
    hw_wg_fence();
    hw_k64_wgmma(
        acc,
        hw_sa(sA + cur * (64u * 8u)),
        hw_sa(sB + cur * (128u * 8u)),
        kt == 0u);
    hw_wg_commit();

    if (kt + 1u < n_k) {
      hw_wg_wait<1>();
      __syncthreads();
      const uint32_t k_nxt = (kt + 1u) * kHopperWideBk;
      hw_stage_a_tile_norm<kHopperWideBm64, 128u>(
          sA + nxt * (64u * 8u), x_in, ln_s, ln_b, s_mean, s_rstd,
          m0, M, k_nxt, K, norm_kind, has_scale, has_offset, tid);
      if constexpr (USE_TMA) {
        if (tid == 0u) {
          hw_mbar_expect_tx(hw_sa(&mbar[nxt]), 16384u);
          hw_tma_load_2d(
              &tm_wa, hw_sa(sB + nxt * (128u * 8u)), hw_sa(&mbar[nxt]),
              static_cast<int>(k_nxt), static_cast<int>(n0));
          hw_tma_load_2d(
              &tm_wb, hw_sa(sB + nxt * (128u * 8u)) + 8192u, hw_sa(&mbar[nxt]),
              static_cast<int>(k_nxt), static_cast<int>(n0));
        }
      } else {
        hw_stage_b_pair_cpasync<128u>(sB + nxt * (128u * 8u), w_a, w_b, n0, H, k_nxt, K, tid);
      }
    }
  }
  hw_wg_wait<0>();

  // Paired in-register epilogue: groups g=0..7 hold A/P, g=8..15 hold B/G.
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t r0 = m0 + wid * 16u + gid;
  const uint32_t r1 = r0 + 8u;
#pragma unroll
  for (uint32_t g = 0u; g < 8u; ++g) {
    const uint32_t c0 = n0 + g * 8u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u;
    const float ba0 = b_a ? b_a[c0] : 0.0f;
    const float ba1 = b_a ? b_a[c1] : 0.0f;
    const float bb0 = b_b ? b_b[c0] : 0.0f;
    const float bb1 = b_b ? b_b[c1] : 0.0f;
    const float a00 = acc[g * 4u + 0u] + ba0;
    const float a01 = acc[g * 4u + 1u] + ba1;
    const float a10 = acc[g * 4u + 2u] + ba0;
    const float a11 = acc[g * 4u + 3u] + ba1;
    const float b00 = acc[(g + 8u) * 4u + 0u] + bb0;
    const float b01 = acc[(g + 8u) * 4u + 1u] + bb1;
    const float b10 = acc[(g + 8u) * 4u + 2u] + bb0;
    const float b11 = acc[(g + 8u) * 4u + 3u] + bb1;
    const float y00 = IS_TRIMUL ? (a00 * hw_sigmoid(b00)) : (hw_silu(a00) * b00);
    const float y01 = IS_TRIMUL ? (a01 * hw_sigmoid(b01)) : (hw_silu(a01) * b01);
    const float y10 = IS_TRIMUL ? (a10 * hw_sigmoid(b10)) : (hw_silu(a10) * b10);
    const float y11 = IS_TRIMUL ? (a11 * hw_sigmoid(b11)) : (hw_silu(a11) * b11);
    if (r0 < M && c1 < H) {
      *reinterpret_cast<uint32_t*>(out + static_cast<uint64_t>(r0) * H + c0) = hw_pack2(y00, y01);
    }
    if (r1 < M && c1 < H) {
      *reinterpret_cast<uint32_t*>(out + static_cast<uint64_t>(r1) * H + c0) = hw_pack2(y10, y11);
    }
  }
#else
  (void)tm_wa; (void)tm_wb; (void)x_in; (void)w_a; (void)w_b;
  (void)ln_s; (void)ln_b; (void)b_a; (void)b_b; (void)out;
  (void)M; (void)K; (void)H; (void)norm_kind; (void)has_scale; (void)has_offset; (void)eps;
#endif
}

// ============================================================================
// 2. Diffusion Up+SwiGLU BM=128 Kernel (2 Warpgroups, 65.5 KiB <= 108 KiB)
// ============================================================================
template <bool USE_TMA>
__global__ void __launch_bounds__(256, 1)
pf_diff_ffn_up_bm128_sm90a_kernel(
    const __grid_constant__ CUtensorMap tm_wa,
    const __grid_constant__ CUtensorMap tm_wb,
    const bf* __restrict__ x_in,
    const bf* __restrict__ w_a,
    const bf* __restrict__ w_b,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const float* __restrict__ b_a,
    const float* __restrict__ b_b,
    bf* __restrict__ out,
    uint32_t M, uint32_t K, uint32_t H,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  uint4* sA = reinterpret_cast<uint4*>(smem_raw);               // 32 KiB: [2][128][64] bf16
  uint4* sB = reinterpret_cast<uint4*>(smem_raw + 32768u);      // 32 KiB: [2][128][64] bf16
  float* s_mean = reinterpret_cast<float*>(smem_raw + 65536u);  // 512 B
  float* s_rstd = reinterpret_cast<float*>(smem_raw + 66048u);  // 512 B
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + 66560u);

  const uint32_t tid = threadIdx.x;
  const uint32_t wg = tid >> 7;        // 0 or 1 (2 warpgroups over BM=128)
  const uint32_t wg_tid = tid & 127u;
  const uint32_t m0 = blockIdx.x * kHopperWideBm128;
  const uint32_t n0 = blockIdx.y * 64u;
  if (m0 >= M || n0 >= H) return;

  if constexpr (USE_TMA) {
    if (tid == 0u) {
      hw_mbar_init(hw_sa(&mbar[0]), 1u);
      hw_mbar_init(hw_sa(&mbar[1]), 1u);
      hw_fence_mbar_init();
    }
  }
  hw_compute_row_norm_stats<kHopperWideBm128, 256u>(
      x_in, m0, M, K, norm_kind, eps, s_mean, s_rstd, tid);
  __syncthreads();

  const uint32_t n_k = K / kHopperWideBk;
  hw_stage_a_tile_norm<kHopperWideBm128, 256u>(
      sA, x_in, ln_s, ln_b, s_mean, s_rstd,
      m0, M, 0u, K, norm_kind, has_scale, has_offset, tid);
  if constexpr (USE_TMA) {
    if (tid == 0u) {
      hw_mbar_expect_tx(hw_sa(&mbar[0]), 16384u);
      hw_tma_load_2d(&tm_wa, hw_sa(sB), hw_sa(&mbar[0]), 0, static_cast<int>(n0));
      hw_tma_load_2d(&tm_wb, hw_sa(sB) + 8192u, hw_sa(&mbar[0]), 0, static_cast<int>(n0));
    }
  } else {
    hw_stage_b_pair_cpasync<256u>(sB, w_a, w_b, n0, H, 0u, K, tid);
  }
  __syncthreads();

  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.0f;

  for (uint32_t kt = 0u; kt < n_k; ++kt) {
    const uint32_t cur = kt & 1u;
    const uint32_t nxt = cur ^ 1u;
    const uint32_t phase = (kt >> 1) & 1u;
    if constexpr (USE_TMA) {
      hw_mbar_wait(hw_sa(&mbar[cur]), phase);
    } else {
      hw_cp_wait<0>();
    }
    __syncthreads();
    hw_fence_async();
    hw_wg_fence();
    hw_k64_wgmma(
        acc,
        hw_sa(sA + cur * (128u * 8u) + wg * (64u * 8u)),
        hw_sa(sB + cur * (128u * 8u)),
        kt == 0u);
    hw_wg_commit();

    if (kt + 1u < n_k) {
      hw_wg_wait<1>();
      __syncthreads();
      const uint32_t k_nxt = (kt + 1u) * kHopperWideBk;
      hw_stage_a_tile_norm<kHopperWideBm128, 256u>(
          sA + nxt * (128u * 8u), x_in, ln_s, ln_b, s_mean, s_rstd,
          m0, M, k_nxt, K, norm_kind, has_scale, has_offset, tid);
      if constexpr (USE_TMA) {
        if (tid == 0u) {
          hw_mbar_expect_tx(hw_sa(&mbar[nxt]), 16384u);
          hw_tma_load_2d(
              &tm_wa, hw_sa(sB + nxt * (128u * 8u)), hw_sa(&mbar[nxt]),
              static_cast<int>(k_nxt), static_cast<int>(n0));
          hw_tma_load_2d(
              &tm_wb, hw_sa(sB + nxt * (128u * 8u)) + 8192u, hw_sa(&mbar[nxt]),
              static_cast<int>(k_nxt), static_cast<int>(n0));
        }
      } else {
        hw_stage_b_pair_cpasync<256u>(sB + nxt * (128u * 8u), w_a, w_b, n0, H, k_nxt, K, tid);
      }
    }
  }
  hw_wg_wait<0>();

  const uint32_t wid = wg_tid >> 5;
  const uint32_t lane = wg_tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t r0 = m0 + wg * 64u + wid * 16u + gid;
  const uint32_t r1 = r0 + 8u;
#pragma unroll
  for (uint32_t g = 0u; g < 8u; ++g) {
    const uint32_t c0 = n0 + g * 8u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u;
    const float ba0 = b_a ? b_a[c0] : 0.0f;
    const float ba1 = b_a ? b_a[c1] : 0.0f;
    const float bb0 = b_b ? b_b[c0] : 0.0f;
    const float bb1 = b_b ? b_b[c1] : 0.0f;
    const float y00 = hw_silu(acc[g * 4u + 0u] + ba0) * (acc[(g + 8u) * 4u + 0u] + bb0);
    const float y01 = hw_silu(acc[g * 4u + 1u] + ba1) * (acc[(g + 8u) * 4u + 1u] + bb1);
    const float y10 = hw_silu(acc[g * 4u + 2u] + ba0) * (acc[(g + 8u) * 4u + 2u] + bb0);
    const float y11 = hw_silu(acc[g * 4u + 3u] + ba1) * (acc[(g + 8u) * 4u + 3u] + bb1);
    if (r0 < M && c1 < H) {
      *reinterpret_cast<uint32_t*>(out + static_cast<uint64_t>(r0) * H + c0) = hw_pack2(y00, y01);
    }
    if (r1 < M && c1 < H) {
      *reinterpret_cast<uint32_t*>(out + static_cast<uint64_t>(r1) * H + c0) = hw_pack2(y10, y11);
    }
  }
#else
  (void)tm_wa; (void)tm_wb; (void)x_in; (void)w_a; (void)w_b;
  (void)ln_s; (void)ln_b; (void)b_a; (void)b_b; (void)out;
  (void)M; (void)K; (void)H; (void)norm_kind; (void)has_scale; (void)has_offset; (void)eps;
#endif
}

// ============================================================================
// 3. Diffusion Down+GateRes Kernel (BM=64, BN=128, BK=64, 49 KiB <= 108 KiB)
//    y = res + (apply_sigmoid ? sigmoid(gate) : gate) * (h @ W_out^T + b_out)
// ============================================================================
template <bool USE_TMA>
__global__ void __launch_bounds__(128, 2)
pf_diff_ffn_down_gateres_sm90a_kernel(
    const __grid_constant__ CUtensorMap tm_w,
    const bf* __restrict__ h_in,
    const bf* __restrict__ w_out,
    const float* __restrict__ b_out,
    const bf* __restrict__ residual,
    const bf* __restrict__ gate,
    bf* __restrict__ out,
    uint32_t M, uint32_t H, uint32_t C_s,
    uint8_t gate_apply_sigmoid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  uint4* sA = reinterpret_cast<uint4*>(smem_raw);               // 16 KiB: [2][64][64]
  uint4* sB = reinterpret_cast<uint4*>(smem_raw + 16384u);      // 32 KiB: [2][128][64]
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + 49152u);

  const uint32_t tid = threadIdx.x;
  const uint32_t m0 = blockIdx.x * kHopperWideBm64;
  const uint32_t n0 = blockIdx.y * kHopperWideBn;
  if (m0 >= M || n0 >= C_s) return;

  if constexpr (USE_TMA) {
    if (tid == 0u) {
      hw_mbar_init(hw_sa(&mbar[0]), 1u);
      hw_mbar_init(hw_sa(&mbar[1]), 1u);
      hw_fence_mbar_init();
    }
  }
  __syncthreads();

  const uint32_t n_k = H / kHopperWideBk;
  hw_stage_a_tile_norm<kHopperWideBm64, 128u>(
      sA, h_in, nullptr, nullptr, nullptr, nullptr,
      m0, M, 0u, H, AFM_PF_NORM_IDENTITY, 0u, 0u, tid);
  if constexpr (USE_TMA) {
    if (tid == 0u) {
      hw_mbar_expect_tx(hw_sa(&mbar[0]), 16384u);
      hw_tma_load_2d(&tm_w, hw_sa(sB), hw_sa(&mbar[0]), 0, static_cast<int>(n0));
      hw_tma_load_2d(&tm_w, hw_sa(sB) + 8192u, hw_sa(&mbar[0]), 0, static_cast<int>(n0 + 64u));
    }
  } else {
    hw_stage_b_single_cpasync<128u>(sB, w_out, n0, C_s, 0u, H, tid);
  }
  __syncthreads();

  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.0f;

  for (uint32_t kt = 0u; kt < n_k; ++kt) {
    const uint32_t cur = kt & 1u;
    const uint32_t nxt = cur ^ 1u;
    const uint32_t phase = (kt >> 1) & 1u;
    if constexpr (USE_TMA) {
      hw_mbar_wait(hw_sa(&mbar[cur]), phase);
    } else {
      hw_cp_wait<0>();
    }
    __syncthreads();
    hw_fence_async();
    hw_wg_fence();
    hw_k64_wgmma(
        acc,
        hw_sa(sA + cur * (64u * 8u)),
        hw_sa(sB + cur * (128u * 8u)),
        kt == 0u);
    hw_wg_commit();

    if (kt + 1u < n_k) {
      hw_wg_wait<1>();
      __syncthreads();
      const uint32_t k_nxt = (kt + 1u) * kHopperWideBk;
      hw_stage_a_tile_norm<kHopperWideBm64, 128u>(
          sA + nxt * (64u * 8u), h_in, nullptr, nullptr, nullptr, nullptr,
          m0, M, k_nxt, H, AFM_PF_NORM_IDENTITY, 0u, 0u, tid);
      if constexpr (USE_TMA) {
        if (tid == 0u) {
          hw_mbar_expect_tx(hw_sa(&mbar[nxt]), 16384u);
          hw_tma_load_2d(
              &tm_w, hw_sa(sB + nxt * (128u * 8u)), hw_sa(&mbar[nxt]),
              static_cast<int>(k_nxt), static_cast<int>(n0));
          hw_tma_load_2d(
              &tm_w, hw_sa(sB + nxt * (128u * 8u)) + 8192u, hw_sa(&mbar[nxt]),
              static_cast<int>(k_nxt), static_cast<int>(n0 + 64u));
        }
      } else {
        hw_stage_b_single_cpasync<128u>(sB + nxt * (128u * 8u), w_out, n0, C_s, k_nxt, H, tid);
      }
    }
  }
  hw_wg_wait<0>();

  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t r0 = m0 + wid * 16u + gid;
  const uint32_t r1 = r0 + 8u;
#pragma unroll
  for (uint32_t g = 0u; g < 16u; ++g) {
    const uint32_t c0 = n0 + g * 8u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u;
    if (c1 >= C_s) continue;
    const float bo0 = b_out ? b_out[c0] : 0.0f;
    const float bo1 = b_out ? b_out[c1] : 0.0f;
    if (r0 < M) {
      float y0 = acc[g * 4u + 0u] + bo0;
      float y1 = acc[g * 4u + 1u] + bo1;
      const uint64_t off0 = static_cast<uint64_t>(r0) * C_s + c0;
      if (gate) {
        const uint32_t gp = *reinterpret_cast<const uint32_t*>(gate + off0);
        const float g0 = hw_bf_lo(gp), g1 = hw_bf_hi(gp);
        y0 *= gate_apply_sigmoid ? hw_sigmoid(g0) : g0;
        y1 *= gate_apply_sigmoid ? hw_sigmoid(g1) : g1;
      }
      if (residual) {
        const uint32_t rp = *reinterpret_cast<const uint32_t*>(residual + off0);
        y0 += hw_bf_lo(rp);
        y1 += hw_bf_hi(rp);
      }
      *reinterpret_cast<uint32_t*>(out + off0) = hw_pack2(y0, y1);
    }
    if (r1 < M) {
      float y0 = acc[g * 4u + 2u] + bo0;
      float y1 = acc[g * 4u + 3u] + bo1;
      const uint64_t off1 = static_cast<uint64_t>(r1) * C_s + c0;
      if (gate) {
        const uint32_t gp = *reinterpret_cast<const uint32_t*>(gate + off1);
        const float g0 = hw_bf_lo(gp), g1 = hw_bf_hi(gp);
        y0 *= gate_apply_sigmoid ? hw_sigmoid(g0) : g0;
        y1 *= gate_apply_sigmoid ? hw_sigmoid(g1) : g1;
      }
      if (residual) {
        const uint32_t rp = *reinterpret_cast<const uint32_t*>(residual + off1);
        y0 += hw_bf_lo(rp);
        y1 += hw_bf_hi(rp);
      }
      *reinterpret_cast<uint32_t*>(out + off1) = hw_pack2(y0, y1);
    }
  }
#else
  (void)tm_w; (void)h_in; (void)w_out; (void)b_out; (void)residual; (void)gate;
  (void)out; (void)M; (void)H; (void)C_s; (void)gate_apply_sigmoid;
#endif
}

template <bool IS_TRIMUL>
inline int32_t hw_launch_paired_gate(
    const bf* x_in, const bf* w_a, const bf* w_b,
    const float* ln_s, const float* ln_b,
    const float* b_a, const float* b_b,
    bf* out, uint32_t M, uint32_t K, uint32_t H,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset, float eps,
    cudaStream_t stream, const char* prof_name) noexcept {
  const bool capturing = hw_stream_capturing(stream);
  const int32_t mode = hopper_wide_mode_cached(capturing);
  if (mode == AFM_HOPPER_WIDE_OFF) return AFM_PF_ERR_UNSUPPORTED;
  if (hw_query_arch_id() != 90) return AFM_PF_ERR_UNSUPPORTED_ARCH;
  if (!hw_aligned16(x_in) || !hw_aligned16(w_a) || !hw_aligned16(w_b) || !hw_aligned16(out)) {
    return AFM_PF_ERR_UNSUPPORTED;
  }

  CUtensorMap tm_wa{}, tm_wb{};
  const bool use_tma =
      hw_make_tmap_weight_2d(&tm_wa, w_a, H, K) &&
      hw_make_tmap_weight_2d(&tm_wb, w_b, H, K);
  const uint32_t smem = kHopperWideSmemBm64Bytes;
  const dim3 grid((M + kHopperWideBm64 - 1u) / kHopperWideBm64, (H + 63u) / 64u, 1u);
  HwScopedProfile prof(
      (mode == AFM_HOPPER_WIDE_PROFILE) && !capturing, prof_name, stream, M, H, K);

  if (use_tma) {
    if (hw_ensure_smem(pf_wide_paired_gate_sm90a_kernel<IS_TRIMUL, true>, smem) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
    pf_wide_paired_gate_sm90a_kernel<IS_TRIMUL, true><<<grid, 128u, smem, stream>>>(
        tm_wa, tm_wb, x_in, w_a, w_b, ln_s, ln_b, b_a, b_b, out,
        M, K, H, norm_kind, has_scale, has_offset, eps);
  } else {
    if (hw_ensure_smem(pf_wide_paired_gate_sm90a_kernel<IS_TRIMUL, false>, smem) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
    pf_wide_paired_gate_sm90a_kernel<IS_TRIMUL, false><<<grid, 128u, smem, stream>>>(
        tm_wa, tm_wb, x_in, w_a, w_b, ln_s, ln_b, b_a, b_b, out,
        M, K, H, norm_kind, has_scale, has_offset, eps);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

#endif  // TC2_HAS_CUDA || __CUDACC__

}  // namespace

void afm_sm90a_set_hopper_wide_mode(int32_t mode) noexcept {
  const int32_t clamped =
      (mode == AFM_HOPPER_WIDE_OFF || mode == AFM_HOPPER_WIDE_PROFILE) ? mode : AFM_HOPPER_WIDE_AUTO;
  g_hopper_wide_override.store(clamped, std::memory_order_release);
}

int32_t afm_sm90a_get_hopper_wide_mode() noexcept {
  return hopper_wide_mode_cached(false);
}

int32_t afm_sm90a_wide_swiglu_up(
    const AfmSm90aWideSwigluParams& p,
    void* stream) noexcept {
#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)
  if (!p.x_in || !p.w_a || !p.w_b || !p.h_out) return AFM_PF_ERR_INVALID_ARG;
  if (!(p.eps > 0.0f) || !std::isfinite(p.eps)) return AFM_PF_ERR_INVALID_ARG;
  if (!afm_sm90a_wide_swiglu_eligible(90, p.M, p.C_z, p.H)) return AFM_PF_ERR_UNSUPPORTED;
  return hw_launch_paired_gate<false>(
      static_cast<const bf*>(p.x_in),
      static_cast<const bf*>(p.w_a),
      static_cast<const bf*>(p.w_b),
      p.ln_s, p.ln_b, p.b_a, p.b_b,
      static_cast<bf*>(p.h_out),
      p.M, p.C_z, p.H, p.norm_kind, p.has_scale, p.has_offset, p.eps,
      static_cast<cudaStream_t>(stream), "pf_wide_swiglu_up_sm90a");
#else
  (void)p; (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
}

int32_t afm_sm90a_wide_trimul_proj(
    const AfmSm90aWideTrimulParams& p,
    void* stream) noexcept {
#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)
  if (!p.z_in || !p.w_p || !p.w_g || !p.out) return AFM_PF_ERR_INVALID_ARG;
  if (!(p.eps > 0.0f) || !std::isfinite(p.eps)) return AFM_PF_ERR_INVALID_ARG;
  if (!afm_sm90a_wide_trimul_eligible(90, p.M, p.C_z, p.C_mid)) return AFM_PF_ERR_UNSUPPORTED;
  return hw_launch_paired_gate<true>(
      static_cast<const bf*>(p.z_in),
      static_cast<const bf*>(p.w_p),
      static_cast<const bf*>(p.w_g),
      p.ln_s, p.ln_b, p.b_p, p.b_g,
      static_cast<bf*>(p.out),
      p.M, p.C_z, p.C_mid, p.norm_kind, p.has_scale, p.has_offset, p.eps,
      static_cast<cudaStream_t>(stream), "pf_wide_trimul_proj_sm90a");
#else
  (void)p; (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
}

int32_t afm_sm90a_diff_ffn(
    const AfmSm90aDiffFfnParams& p,
    void* stream) noexcept {
#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)
  if (!p.x_in || !p.w_a || !p.out) return AFM_PF_ERR_INVALID_ARG;
  if (!(p.eps > 0.0f) || !std::isfinite(p.eps)) return AFM_PF_ERR_INVALID_ARG;
  if (!afm_sm90a_diff_ffn_eligible(90, p.M, p.C_s, p.H)) return AFM_PF_ERR_UNSUPPORTED;
  auto s = static_cast<cudaStream_t>(stream);
  const bool capturing = hw_stream_capturing(s);
  const int32_t mode = hopper_wide_mode_cached(capturing);
  if (mode == AFM_HOPPER_WIDE_OFF) return AFM_PF_ERR_UNSUPPORTED;
  if (hw_query_arch_id() != 90) return AFM_PF_ERR_UNSUPPORTED_ARCH;

  if (p.kind == AFM_SM90A_DIFF_FFN_UP_SWIGLU) {
    if (!p.w_b) return AFM_PF_ERR_INVALID_ARG;
    const bool use_bm128 = (p.use_bm128 != 0u) || (p.M >= 512u);
    if (!use_bm128) {
      return hw_launch_paired_gate<false>(
          static_cast<const bf*>(p.x_in),
          static_cast<const bf*>(p.w_a),
          static_cast<const bf*>(p.w_b),
          p.ln_s, p.ln_b, p.b_a, p.b_b,
          static_cast<bf*>(p.out),
          p.M, p.C_s, p.H, p.norm_kind, p.has_scale, p.has_offset, p.eps,
          s, "pf_diff_ffn_up_bm64_sm90a");
    }
    if (!hw_aligned16(p.x_in) || !hw_aligned16(p.w_a) || !hw_aligned16(p.w_b) || !hw_aligned16(p.out)) {
      return AFM_PF_ERR_UNSUPPORTED;
    }
    CUtensorMap tm_wa{}, tm_wb{};
    const bool use_tma =
        hw_make_tmap_weight_2d(&tm_wa, p.w_a, p.H, p.C_s) &&
        hw_make_tmap_weight_2d(&tm_wb, p.w_b, p.H, p.C_s);
    const uint32_t smem = kHopperWideSmemBm128Bytes;
    const dim3 grid((p.M + kHopperWideBm128 - 1u) / kHopperWideBm128, (p.H + 63u) / 64u, 1u);
    HwScopedProfile prof(
        (mode == AFM_HOPPER_WIDE_PROFILE) && !capturing, "pf_diff_ffn_up_bm128_sm90a",
        s, p.M, p.H, p.C_s);
    if (use_tma) {
      if (hw_ensure_smem(pf_diff_ffn_up_bm128_sm90a_kernel<true>, smem) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
      pf_diff_ffn_up_bm128_sm90a_kernel<true><<<grid, 256u, smem, s>>>(
          tm_wa, tm_wb, static_cast<const bf*>(p.x_in),
          static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b),
          p.ln_s, p.ln_b, p.b_a, p.b_b, static_cast<bf*>(p.out),
          p.M, p.C_s, p.H, p.norm_kind, p.has_scale, p.has_offset, p.eps);
    } else {
      if (hw_ensure_smem(pf_diff_ffn_up_bm128_sm90a_kernel<false>, smem) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
      pf_diff_ffn_up_bm128_sm90a_kernel<false><<<grid, 256u, smem, s>>>(
          tm_wa, tm_wb, static_cast<const bf*>(p.x_in),
          static_cast<const bf*>(p.w_a), static_cast<const bf*>(p.w_b),
          p.ln_s, p.ln_b, p.b_a, p.b_b, static_cast<bf*>(p.out),
          p.M, p.C_s, p.H, p.norm_kind, p.has_scale, p.has_offset, p.eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  if (p.kind == AFM_SM90A_DIFF_FFN_DOWN_GATE_RES) {
    if (!hw_aligned16(p.x_in) || !hw_aligned16(p.w_a) || !hw_aligned16(p.out)) {
      return AFM_PF_ERR_UNSUPPORTED;
    }
    if ((p.residual && (reinterpret_cast<uintptr_t>(p.residual) & 3ULL) != 0ULL) ||
        (p.gate && (reinterpret_cast<uintptr_t>(p.gate) & 3ULL) != 0ULL)) {
      return AFM_PF_ERR_UNSUPPORTED;
    }
    if ((p.C_s & 127u) != 0u) return AFM_PF_ERR_UNSUPPORTED;
    CUtensorMap tm_w{};
    const bool use_tma = hw_make_tmap_weight_2d(&tm_w, p.w_a, p.C_s, p.H);
    const uint32_t smem = kHopperWideSmemBm64Bytes;
    const dim3 grid((p.M + kHopperWideBm64 - 1u) / kHopperWideBm64, (p.C_s + kHopperWideBn - 1u) / kHopperWideBn, 1u);
    HwScopedProfile prof(
        (mode == AFM_HOPPER_WIDE_PROFILE) && !capturing, "pf_diff_ffn_down_gateres_sm90a",
        s, p.M, p.C_s, p.H);
    if (use_tma) {
      if (hw_ensure_smem(pf_diff_ffn_down_gateres_sm90a_kernel<true>, smem) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
      pf_diff_ffn_down_gateres_sm90a_kernel<true><<<grid, 128u, smem, s>>>(
          tm_w, static_cast<const bf*>(p.x_in), static_cast<const bf*>(p.w_a), p.b_a,
          static_cast<const bf*>(p.residual), static_cast<const bf*>(p.gate),
          static_cast<bf*>(p.out), p.M, p.H, p.C_s, p.gate_apply_sigmoid);
    } else {
      if (hw_ensure_smem(pf_diff_ffn_down_gateres_sm90a_kernel<false>, smem) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
      pf_diff_ffn_down_gateres_sm90a_kernel<false><<<grid, 128u, smem, s>>>(
          tm_w, static_cast<const bf*>(p.x_in), static_cast<const bf*>(p.w_a), p.b_a,
          static_cast<const bf*>(p.residual), static_cast<const bf*>(p.gate),
          static_cast<bf*>(p.out), p.M, p.H, p.C_s, p.gate_apply_sigmoid);
    }
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  return AFM_PF_ERR_INVALID_ARG;
#else
  (void)p; (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#endif
}

}  // namespace ariax_formers::pf
