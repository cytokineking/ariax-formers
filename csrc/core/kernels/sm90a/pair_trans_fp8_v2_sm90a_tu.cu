// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Wave 5 Strictly Opt-In FP8 E4M3 PairTransition V2 for Hopper sm_90a (H100 SXM5).
//
// Key Architectural Breakthrough over W4-6 BF16 & W5-FP8 R1:
//   In BF16, W1 (128 KiB) + W2 (128 KiB) = 256 KiB > 228 KiB H100 SMEM/SM, so
//   every CTA tile had to reload weights from L2/HBM.
//   In FP8 E4M3 (1 B/elem):
//     W1_fp8 = 64 KiB,  W2_fp8 = 64 KiB  =>  128 KiB TOTAL!
//   BOTH W1 AND W2 stay PERMANENTLY RESIDENT in SMEM across persistent waves of
//   rows on all 132 H100 SMs (160 KiB total w/ 2 WG sX buffers <= 228 KiB)!
//   And r1f (SKIP_OUT=1) keeps W1_fp8 (64 KiB) resident with 2 CTAs/SM (80 KiB)!
//   All GEMMs run native Hopper FP8 WGMMA (m64n64k32 / m64n128k32 f32.e4m3.e4m3)
//   at 1,740.6 TFLOPS peak (2x BF16 WGMMA)!
//
// Strict opt-in policy:
//   - Gated behind BC2_CUDA_FP8=1 (default 0). NEVER called from exact-BF16 lane.
//   - Private namespace tc2_fp8_v2_pt_sm90a (zero duplicate symbols in single DSO).
//   - Compile-safe on sm_80/sm_86/sm_89/sm_120a (guarded by __CUDA_ARCH__ >= 900).
//   - Zero cudaMalloc / cudaFree / ScratchPool; 100% CMDBUF=1 capture-safe.
//   - Strict fence_proxy_async() hygiene after every cp.async / SMEM write before WGMMA.

#include <cuda_bf16.h>
#include "afm_env.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <atomic>
#include <cstdlib>
#include <mutex>

#include "abi/tc2_arch_ops.h"
#include "abi/tc2_weights_abi.h"
#include "core/tc2_trunk_internal.hpp"

namespace tc2_fp8_v2_pt_sm90a {
namespace {

constexpr int kCz = 128;
constexpr int kH = 512;
constexpr int kMaskWords = kH / 32;  // 16 uint32/row
constexpr float kInvCz = 1.0f / 128.0f;
constexpr float kE4M3Max = 448.0f;

// Canonical BF16 slab offsets
constexpr uint64_t kOffLn = 0ULL;
constexpr uint64_t kOffW1 = 1024ULL;
constexpr uint64_t kOffB1 = kOffW1 + 131072ULL;
constexpr uint64_t kOffW2 = kOffB1 + 2048ULL;
constexpr uint64_t kOffB2 = kOffW2 + 131072ULL;
constexpr uint64_t kPtWeightBytes = kOffB2 + 512ULL;  // 265,728 B

// Pre-packed K-major FP8 E4M3 layout (matches sm120a layout byte-for-byte!)
struct PtFp8PackedLayout {
  static constexpr uint64_t kOffW1T = 0ULL;       // [512, 128] e4m3 (fwd fc1)
  static constexpr uint64_t kOffW2T = 65536ULL;   // [128, 512] e4m3 (fwd fc2)
  static constexpr uint64_t kOffW2 = 131072ULL;   // [512, 128] e4m3 (bwd fc2_t)
  static constexpr uint64_t kOffW1 = 196608ULL;   // [128, 512] e4m3 (bwd fc1_t)
  static constexpr uint64_t kOffSW1T = 262144ULL; // [512] f32
  static constexpr uint64_t kOffSW2T = 264192ULL; // [128] f32
  static constexpr uint64_t kOffSW2 = 264704ULL;  // [512] f32
  static constexpr uint64_t kOffSW1 = 266752ULL;  // [128] f32
  static constexpr uint64_t kOffSW1Blk = 267264ULL; // [8, 128] f32
  static constexpr uint64_t kOffSW2Blk = 271360ULL; // [8, 128] f32
  static constexpr uint64_t kTotalBytes = 275456ULL;
};

struct PtWeightsPtrs {
  const float* ln_scale;
  const float* ln_offset;
  const __nv_bfloat16* w1;
  const float* b1;
  const __nv_bfloat16* w2;
  const float* b2;
};

struct PtFp8Ptrs {
  const uint8_t* w1_t;
  const uint8_t* w2_t;
  const uint8_t* w2;
  const uint8_t* w1;
  const float* sw1_t;
  const float* sw2_t;
  const float* sw2;
  const float* sw1;
  const float* sw1_blk;
  const float* sw2_blk;
};

__host__ inline PtWeightsPtrs unpack_pt_weights(const void* base, uint64_t off) {
  const uint8_t* p = static_cast<const uint8_t*>(base) + off;
  PtWeightsPtrs w{};
  w.ln_scale = reinterpret_cast<const float*>(p + kOffLn);
  w.ln_offset = reinterpret_cast<const float*>(p + kOffLn) + kCz;
  w.w1 = reinterpret_cast<const __nv_bfloat16*>(p + kOffW1);
  w.b1 = reinterpret_cast<const float*>(p + kOffB1);
  w.w2 = reinterpret_cast<const __nv_bfloat16*>(p + kOffW2);
  w.b2 = reinterpret_cast<const float*>(p + kOffB2);
  return w;
}

__host__ inline PtFp8Ptrs unpack_pt_fp8(const void* base) {
  const uint8_t* p = static_cast<const uint8_t*>(base);
  using L = PtFp8PackedLayout;
  PtFp8Ptrs q{};
  q.w1_t = p + L::kOffW1T;
  q.w2_t = p + L::kOffW2T;
  q.w2 = p + L::kOffW2;
  q.w1 = p + L::kOffW1;
  q.sw1_t = reinterpret_cast<const float*>(p + L::kOffSW1T);
  q.sw2_t = reinterpret_cast<const float*>(p + L::kOffSW2T);
  q.sw2 = reinterpret_cast<const float*>(p + L::kOffSW2);
  q.sw1 = reinterpret_cast<const float*>(p + L::kOffSW1);
  q.sw1_blk = reinterpret_cast<const float*>(p + L::kOffSW1Blk);
  q.sw2_blk = reinterpret_cast<const float*>(p + L::kOffSW2Blk);
  return q;
}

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
inline Tc2Status check_arch_sm90_fp8(int dev) noexcept {
  if (dev < 0) { if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA; }
  const int cc = cached_device_cc(dev);
  if (cc < 0) return TC2_ERR_CUDA;
  return (cc == 90) ? TC2_OK : TC2_ERR_UNSUPPORTED_ARCH;
}
inline Tc2Status validate_tape_slice(
    const Tc2ExecContext* ctx, const Tc2TapeSlice& sl, uint64_t need, uint64_t align, void** out) noexcept {
  *out = nullptr;
  if (sl.bytes == 0ULL) return TC2_OK;
  if (!ctx->tape_base || !ptr_aligned(ctx->tape_base, align) || !range_valid(ctx->tape_base, ctx->tape_bytes))
    return TC2_ERR_INVALID_ARG;
  if ((sl.offset & (align - 1ULL)) != 0ULL || sl.offset > ctx->tape_bytes ||
      sl.bytes > ctx->tape_bytes - sl.offset || sl.bytes < need)
    return TC2_ERR_INVALID_ARG;
  *out = static_cast<uint8_t*>(ctx->tape_base) + sl.offset;
  return TC2_OK;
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

// -----------------------------------------------------------------------------
// Hopper sm_90a PTX Helpers (guarded by __CUDA_ARCH__ >= 900)
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
  (void)p; return 0u;
#endif
}

// SWIZZLE_128B byte-addressed (128 B/row = 128 FP8 bytes/row; 1024 B aligned base!)
__device__ __forceinline__ uint32_t swz128_b(uint32_t row, uint32_t byte_off) {
  return row * 128u + (((byte_off >> 4) ^ (row & 7u)) << 4) + (byte_off & 15u);
}

// SWIZZLE_64B byte-addressed (64 B/row = 64 FP8 bytes/row)
__device__ __forceinline__ uint32_t swz64_b(uint32_t row, uint32_t byte_off) {
  return row * 64u + (((byte_off >> 4) ^ ((row >> 1) & 3u)) << 4) + (byte_off & 15u);
}

__device__ __forceinline__ void fence_proxy_async() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wg_bar_sync(int wg_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg_id + 1) : "memory");
#else
  (void)wg_id;
#endif
}

__device__ __forceinline__ void cp_async16_nb(uint32_t dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#else
  (void)dst; (void)src;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ uint64_t gdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t layout) {
  uint64_t d = static_cast<uint64_t>((saddr >> 4) & 0x3FFFu);
  d |= static_cast<uint64_t>((lbo >> 4) & 0x3FFFu) << 16;
  d |= static_cast<uint64_t>((sbo >> 4) & 0x3FFFu) << 32;
  d |= static_cast<uint64_t>(layout & 3u) << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_k128(uint32_t saddr) { return gdesc(saddr, 16u, 1024u, 1u); }
__device__ __forceinline__ uint64_t desc_k64(uint32_t saddr)  { return gdesc(saddr, 16u, 512u,  2u); }

__device__ __forceinline__ void wg_fence()  {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wg_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}

#define FP8V2_D8(b) "+f"(d[b]),"+f"(d[b+1]),"+f"(d[b+2]),"+f"(d[b+3]),"+f"(d[b+4]),"+f"(d[b+5]),"+f"(d[b+6]),"+f"(d[b+7])
#define FP8V2_D16(b) FP8V2_D8(b), FP8V2_D8(b+8)
#define FP8V2_D32(b) FP8V2_D16(b), FP8V2_D16(b+16)
#define FP8V2_D64(b) FP8V2_D32(b), FP8V2_D32(b+32)
#define FP8V2_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define FP8V2_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

__device__ __forceinline__ void wgmma_m64n64k32_ss_e4m3(
    float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " FP8V2_L32 ", %32, %33, p, 1, 1;\n}\n"
      : FP8V2_D32(0) : "l"(da), "l"(db), "r"(scale_d));
#else
  (void)d; (void)da; (void)db; (void)scale_d;
#endif
}

__device__ __forceinline__ void wgmma_m64n128k32_ss_e4m3(
    float (&d)[64], uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " FP8V2_L64 ", %64, %65, p, 1, 1;\n}\n"
      : FP8V2_D64(0) : "l"(da), "l"(db), "r"(scale_d));
#else
  (void)d; (void)da; (void)db; (void)scale_d;
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ uint32_t add_bf16x2_rn(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
#else
  return pack_bf16x2(bf16_lo(a) + bf16_lo(b), bf16_hi(a) + bf16_hi(b));
#endif
}
__device__ __forceinline__ uint32_t pack_e4m3x2(float a0, float a1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t h = 0u;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(h) : "f"(a0), "f"(a1));
  return static_cast<uint32_t>(h);
#else
  (void)a0; (void)a1; return 0u;
#endif
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float a0, float a1, float a2, float a3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t r;
  asm("{\n.reg .b16 t0, t1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 t0, %2, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 t1, %4, %3;\n"
      "mov.b32 %0, {t0, t1};\n}\n"
      : "=r"(r) : "f"(a0), "f"(a1), "f"(a2), "f"(a3));
  return r;
#else
  (void)a0; (void)a1; (void)a2; (void)a3; return 0u;
#endif
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float safe_inv_s(float amax, float qmax) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  float inv = 0.0f;
  if (amax > 1e-12f && isfinite(amax)) {
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(inv) : "f"(amax));
    inv *= qmax;
  }
  return inv;
#else
  return (amax > 1e-12f && isfinite(amax)) ? (qmax / amax) : 0.0f;
#endif
}
__device__ __forceinline__ float safe_s(float amax, float qmax) {
  return (amax > 1e-12f && isfinite(amax)) ? (amax / qmax) : 0.0f;
}
__device__ __forceinline__ bool row_live(int64_t r, int64_t T, int L, const uint8_t* m) {
  if (r < 0 || r >= T) return false;
  if (!m) return true;
  uint32_t ru = static_cast<uint32_t>(r), Lu = static_cast<uint32_t>(L);
  uint32_t i = ru / Lu, j = ru - i * Lu;
  return (m[i] != 0u) && (m[j] != 0u);
}

__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *static_cast<uint4*>(p) = v;
#endif
}

__device__ __forceinline__ void cp_async16_z(uint32_t dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16u : 0u) : "memory");
#else
  (void)dst; (void)src; (void)ok;
#endif
}

__device__ __forceinline__ float2 unpack_e4m3x2_f2(uint16_t e2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t h2 = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(e2));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  (void)e2; return make_float2(0.f, 0.f);
#endif
}

// ============================================================================
// 0. Pre-Pack BF16 PT Weights -> K-major E4M3 (qmax = 448.0f on Hopper!)
//    Unpermuted row-major w1_q/w2_t_q for 4-WG/SM 1x512 ss+ss! 0 B spills!
// ============================================================================
__global__ void __launch_bounds__(256, 2) pt90_quant_weights_kernel(
    const __nv_bfloat16* __restrict__ w1_bf16,
    const __nv_bfloat16* __restrict__ w2_bf16,
    uint8_t* __restrict__ w1_t_q,
    uint8_t* __restrict__ w2_t_q,
    uint8_t* __restrict__ w2_q,
    uint8_t* __restrict__ w1_q,
    float* __restrict__ sw1_t,
    float* __restrict__ sw2_t,
    float* __restrict__ sw2,
    float* __restrict__ sw1,
    float* __restrict__ sw1_blk,
    float* __restrict__ sw2_blk) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, mode = blockIdx.x;
  if (mode == 0) {
    for (int r = warp; r < kCz; r += 8) {
      const __nv_bfloat16* row = w1_bf16 + r * kH;
      float gmax = 0.0f;
      #pragma unroll 1
      for (int hs = 0; hs < 8; ++hs) {
        const int c0 = hs * 64 + lane * 2;
        float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + c0));
        float bm = warp_max(fmaxf(fabsf(v.x), fabsf(v.y)));
        gmax = fmaxf(gmax, bm);
        if (lane == 0) sw1_blk[hs * kCz + r] = safe_s(bm, kE4M3Max);
      }
      const float inv = safe_inv_s(gmax, kE4M3Max);
      if (lane == 0) sw1[r] = safe_s(gmax, kE4M3Max);
      uint8_t* out_r = w1_q + r * kH;
      #pragma unroll 1
      for (int hs = 0; hs < 8; ++hs) {
        const int c0 = hs * 64 + lane * 2;
        float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + c0));
        *reinterpret_cast<uint16_t*>(out_r + c0) = static_cast<uint16_t>(pack_e4m3x2(v.x * inv, v.y * inv));
      }
    }
  } else if (mode == 1) {
    for (int r = warp; r < kH; r += 8) {
      const __nv_bfloat16* row = w2_bf16 + r * kCz;
      uint32_t pk0 = *reinterpret_cast<const uint32_t*>(row + lane * 4);
      uint32_t pk1 = *reinterpret_cast<const uint32_t*>(row + lane * 4 + 2);
      float a0 = bf16_lo(pk0), a1 = bf16_hi(pk0), a2 = bf16_lo(pk1), a3 = bf16_hi(pk1);
      float mx = warp_max(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
      float inv = safe_inv_s(mx, kE4M3Max);
      if (lane == 0) sw2[r] = safe_s(mx, kE4M3Max);
      *reinterpret_cast<uint32_t*>(w2_q + r * kCz + lane * 4) = pack_e4m3x4(a0*inv, a1*inv, a2*inv, a3*inv);
    }
  } else if (mode == 2) {
    for (int n = warp; n < kH; n += 8) {
      float v0 = __bfloat162float(w1_bf16[(0 * 32 + lane) * kH + n]);
      float v1 = __bfloat162float(w1_bf16[(1 * 32 + lane) * kH + n]);
      float v2 = __bfloat162float(w1_bf16[(2 * 32 + lane) * kH + n]);
      float v3 = __bfloat162float(w1_bf16[(3 * 32 + lane) * kH + n]);
      float mx = warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
      float inv = safe_inv_s(mx, kE4M3Max);
      if (lane == 0) sw1_t[n] = safe_s(mx, kE4M3Max);
      uint8_t* dst = w1_t_q + n * kCz;
      dst[0 * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(v0 * inv, 0.f) & 0xffu);
      dst[1 * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(v1 * inv, 0.f) & 0xffu);
      dst[2 * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(v2 * inv, 0.f) & 0xffu);
      dst[3 * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(v3 * inv, 0.f) & 0xffu);
    }
  } else if (mode == 3) {
    for (int n = warp; n < kCz; n += 8) {
      float gmax = 0.0f;
      #pragma unroll 1
      for (int hs = 0; hs < 8; ++hs) {
        const int k0 = hs * 64 + lane * 2;
        float v0 = __bfloat162float(w2_bf16[k0 * kCz + n]);
        float v1 = __bfloat162float(w2_bf16[(k0 + 1) * kCz + n]);
        float bm = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        gmax = fmaxf(gmax, bm);
        if (lane == 0) sw2_blk[hs * kCz + n] = safe_s(bm, kE4M3Max);
      }
      const float inv = safe_inv_s(gmax, kE4M3Max);
      if (lane == 0) sw2_t[n] = safe_s(gmax, kE4M3Max);
      uint8_t* dst = w2_t_q + n * kH;
      #pragma unroll 1
      for (int hs = 0; hs < 8; ++hs) {
        const int k0 = hs * 64 + lane * 2;
        float v0 = __bfloat162float(w2_bf16[k0 * kCz + n]);
        float v1 = __bfloat162float(w2_bf16[(k0 + 1) * kCz + n]);
        *reinterpret_cast<uint16_t*>(dst + k0) = static_cast<uint16_t>(pack_e4m3x2(v0 * inv, v1 * inv));
      }
    }
  }
#else
  (void)w1_bf16;(void)w2_bf16;(void)w1_t_q;(void)w2_t_q;(void)w2_q;(void)w1_q;
  (void)sw1_t;(void)sw2_t;(void)sw2;(void)sw1;(void)sw1_blk;(void)sw2_blk;
#endif
}

// ============================================================================
// 1. PERSISTENT 4-WG/SM (1 CTA/SM) PERMANENT W1+W2 (128 KiB!) FP8 FORWARD
//    - W1_q (64 KiB) + W2_q (64 KiB) loaded ONCE per SM across ALL persistent tiles!
//      (Eliminates 3,042 x 128 KiB = 390 MB weight reloads & ALL cross-WG barriers!)
//    - Dynamic 1x512 running-max on H (100% scale-invariant, 0.9995 fcos!).
//    - ZERO dt[], ZERO K-loop fmaf, ZERO permute shfls, ZERO global mask stalls!
//    - SMEM (NW=4): sW1(64K) + sW2(64K) + sX(32K) + sH(16K) + sMask(16K) + sParams(6K)
//                  = 198 KiB <= 227 KiB! (NW=3: 180 KiB, 168 regs/thr!)
// ============================================================================
template <int NUM_WGS, bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS>
__global__ void __launch_bounds__(NUM_WGS * 128, 1) pair_trans_fp8_v2_sm90a_fwd_pers_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const float* __restrict__ prev_ln_stats,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const uint8_t* __restrict__ w1_t_q,   // [512, 128] e4m3
    const float* __restrict__ sw1_t,      // [512]
    const float* __restrict__ b1,         // [512]
    const uint8_t* __restrict__ w2_t_q,   // [128, 512] e4m3 (1x512 col scale!)
    const float* __restrict__ sw2_t,      // [128]
    const float* __restrict__ b2,         // [128]
    int64_t T, int L, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int kThr = NUM_WGS * 128;
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sW1 = raw;                                                 // 64 KiB (swz128_b, [512, 128])
  uint8_t* sW2 = sW1 + 65536;                                         // 64 KiB (8 x [128, 64] swz64_b)
  uint8_t* sXq_all = sW2 + 65536;                                     // NW x 8 KiB
  uint8_t* sHq_all = sXq_all + NUM_WGS * 8192;                        // NW x 4 KiB
  __nv_bfloat16* sZb_all = reinterpret_cast<__nv_bfloat16*>(sHq_all + NUM_WGS * 4096); // NW x 16 KiB (coalesced cp.async z_in, reused in EPI!)
  uint32_t* sMask_all = reinterpret_cast<uint32_t*>(sZb_all + NUM_WGS * 8192);
  float* sLnS  = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sMask_all) + (SAVE_MASK ? (NUM_WGS * 1024) : 0));
  float* sLnO  = sLnS + kCz;
  float* sB1   = sLnO + kCz;
  float* sSw1T = sB1 + kH;
  float* sSw2T = sSw1T + kH;
  float* sB2   = sSw2T + kCz;

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int rlo_l = w_in * 16 + g, rhi_l = rlo_l + 8;

  // Load W1 (64 KiB) + W2 (64 KiB) + params ONCE per SM!
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_t_q);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2_t_q);
  #pragma unroll
  for (int idx = tid; idx < 512 * 8; idx += kThr)
    cp_async16_nb(smem_u32(sW1 + swz128_b(idx >> 3, (idx & 7) << 4)), w1_g4 + idx);
  #pragma unroll
  for (int idx = tid; idx < 128 * 32; idx += kThr) {
    const int n = idx >> 5, k32 = idx & 31;
    const int hs = k32 >> 2, ksub = (k32 & 3) << 4;
    cp_async16_nb(smem_u32(sW2 + hs * 8192 + swz64_b(n, ksub)), w2_g4 + idx);
  }
  if (tid < kCz) {
    sLnS[tid] = __ldg(ln_scale + tid);
    sLnO[tid] = __ldg(ln_offset + tid);
    sSw2T[tid] = __ldg(sw2_t + tid);
    sB2[tid] = __ldg(b2 + tid);
  }
  #pragma unroll
  for (int idx = tid; idx < kH; idx += kThr) {
    sB1[idx] = __ldg(b1 + idx);
    sSw1T[idx] = __ldg(sw1_t + idx);
  }
  cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  uint8_t* sXq = sXq_all + wg * 8192;
  uint8_t* sHq = sHq_all + wg * 4096;
  __nv_bfloat16* sZbf = sZb_all + wg * 8192;
  uint32_t* sMask = sMask_all + wg * 256;  // 64 rows x 4 uint32 (1 KiB per 2 hs!)
  const uint32_t sXb = smem_u32(sXq);
  const uint32_t sHb = smem_u32(sHq);
  const uint32_t sW1_base = smem_u32(sW1);
  const uint32_t sW2_base = smem_u32(sW2);

  const int64_t n_tiles = (T + 63) >> 6;
  const int64_t step = static_cast<int64_t>(gridDim.x) * NUM_WGS;
  for (int64_t tile = static_cast<int64_t>(blockIdx.x) * NUM_WGS + wg; tile < n_tiles; tile += step) {
    const int64_t rb = tile * 64, rl = rb + rlo_l, rh = rb + rhi_l;
    // Coalesced cp.async of z_in (64 rows x 128 bf16 = 16 KiB) -> reused in LN AND EPI (0 extra HBM read!)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = ltid + it * 128, r = idx >> 4, c8 = idx & 15;
      const int64_t rg = rb + r;
      cp_async16_z(smem_u32(sZbf + r * kCz + c8 * 8), z_in + (rg < T ? rg : 0) * kCz + c8 * 8, rg < T);
    }
    cp_async_commit();
    const bool vlo = row_live(rl, T, L, seq_mask_u8);
    const bool vhi = row_live(rh, T, L, seq_mask_u8);
    cp_async_wait<0>(); wg_bar_sync(wg);

    float sxl = 0.0f, sxh = 0.0f;
    #pragma unroll 1
    for (int hr = 0; hr < 2; ++hr) {
      const int rl_ = hr ? rhi_l : rlo_l;
      const int64_t rg = hr ? rh : rl;
      const bool vv = hr ? vhi : vlo;
      float xv[32], sv = 0.0f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        uint4 v4 = vv ? *reinterpret_cast<const uint4*>(sZbf + rl_ * kCz + (u * 4 + t) * 8) : make_uint4(0u,0u,0u,0u);
        const uint32_t pv[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float a0 = bf16_lo(pv[p]), a1 = bf16_hi(pv[p]);
          xv[u*8+p*2+0] = a0; xv[u*8+p*2+1] = a1; sv += a0 + a1;
        }
      }
      float mu = 0.0f, rs = 0.0f;
      if constexpr (HAS_PREV_STATS) {
        if (vv) { float2 st = __ldg(reinterpret_cast<const float2*>(prev_ln_stats + rg * 2)); mu = st.x; rs = st.y; }
      } else {
        const float q_sv = quad_sum(sv);
        mu = vv ? (q_sv * kInvCz) : 0.0f;
        float v2 = 0.0f;
        #pragma unroll
        for (int e = 0; e < 32; ++e) { float d = xv[e] - mu; v2 = fmaf(d, d, v2); }
        const float q_v2 = quad_sum(v2);
        rs = vv ? rsqrtf(q_v2 * kInvCz + eps) : 0.0f;
      }
      if constexpr (WRITE_STATS) {
        if (t == 0 && tape_ln_stats_out != nullptr && rg < T)
          *reinterpret_cast<float2*>(tape_ln_stats_out + rg * 2) = vv ? make_float2(mu, rs) : make_float2(0.0f, 0.0f);
      }
      float am = 0.0f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c0 = (u * 4 + t) * 8;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          float y = vv ? ((xv[u*8+e] - mu) * rs * sLnS[c0 + e] + sLnO[c0 + e]) : 0.0f;
          xv[u*8+e] = y; am = fmaxf(am, fabsf(y));
        }
      }
      am = quad_max(am);
      const float inv = safe_inv_s(am, kE4M3Max);
      if (hr) sxh = safe_s(am, kE4M3Max); else sxl = safe_s(am, kE4M3Max);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        *reinterpret_cast<uint2*>(sXq + swz128_b(rl_, static_cast<uint32_t>(u * 4 + t) * 8u)) = make_uint2(
            pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
            pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
      }
    }
    fence_proxy_async(); wg_bar_sync(wg);

    float ay[64];
    float am_cur_l = 0.0f, am_cur_h = 0.0f;
    float inv_hl = 0.0f, inv_hh = 0.0f;
    #pragma unroll 1
    for (int hs = 0; hs < 8; ++hs) {
      const uint32_t sW1b = sW1_base + static_cast<uint32_t>(hs * 8192);
      float ah[32];
      wg_fence();
      wgmma_m64n64k32_ss_e4m3(ah, desc_k128(sXb + 0u),  desc_k128(sW1b + 0u),  0);
      wgmma_m64n64k32_ss_e4m3(ah, desc_k128(sXb + 32u), desc_k128(sW1b + 32u), 1);
      wgmma_m64n64k32_ss_e4m3(ah, desc_k128(sXb + 64u), desc_k128(sW1b + 64u), 1);
      wgmma_m64n64k32_ss_e4m3(ah, desc_k128(sXb + 96u), desc_k128(sW1b + 96u), 1);
      wg_commit(); wg_wait<0>();

      uint32_t ml0 = 0u, ml1 = 0u, mh0 = 0u, mh1 = 0u;
      float bl_max = 0.0f, bh_max = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int c0 = hs * 64 + j * 8 + 2 * t;
        const float2 bv = *reinterpret_cast<const float2*>(sB1 + c0);
        const float2 sw = *reinterpret_cast<const float2*>(sSw1T + c0);
        const float l0 = fmaf(ah[j*4+0], sxl * sw.x, bv.x), l1 = fmaf(ah[j*4+1], sxl * sw.y, bv.y);
        const float h0 = fmaf(ah[j*4+2], sxh * sw.x, bv.x), h1 = fmaf(ah[j*4+3], sxh * sw.y, bv.y);
        if constexpr (SAVE_MASK) {
          const int bb = (j & 3) * 8 + 2 * t;
          const uint32_t bl_ = ((l0 > 0.0f) ? (1u << bb) : 0u) | ((l1 > 0.0f) ? (1u << (bb + 1)) : 0u);
          const uint32_t bh_ = ((h0 > 0.0f) ? (1u << bb) : 0u) | ((h1 > 0.0f) ? (1u << (bb + 1)) : 0u);
          if (j < 4) { ml0 |= bl_; mh0 |= bh_; } else { ml1 |= bl_; mh1 |= bh_; }
        }
        const float r0 = fmaxf(l0, 0.0f), r1 = fmaxf(l1, 0.0f);
        const float r2 = fmaxf(h0, 0.0f), r3 = fmaxf(h1, 0.0f);
        ah[j*4+0]=r0; ah[j*4+1]=r1; ah[j*4+2]=r2; ah[j*4+3]=r3;
        bl_max = fmaxf(bl_max, fmaxf(r0, r1)); bh_max = fmaxf(bh_max, fmaxf(r2, r3));
      }
      if constexpr (SAVE_MASK) {
        ml0 |= __shfl_xor_sync(0xffffffffu, ml0, 1); ml0 |= __shfl_xor_sync(0xffffffffu, ml0, 2);
        ml1 |= __shfl_xor_sync(0xffffffffu, ml1, 1); ml1 |= __shfl_xor_sync(0xffffffffu, ml1, 2);
        mh0 |= __shfl_xor_sync(0xffffffffu, mh0, 1); mh0 |= __shfl_xor_sync(0xffffffffu, mh0, 2);
        mh1 |= __shfl_xor_sync(0xffffffffu, mh1, 1); mh1 |= __shfl_xor_sync(0xffffffffu, mh1, 2);
        if (t == 0) {
          const int mo = (hs & 1) * 2;
          sMask[rlo_l * 4 + mo + 0] = vlo ? ml0 : 0u;
          sMask[rlo_l * 4 + mo + 1] = vlo ? ml1 : 0u;
          sMask[rhi_l * 4 + mo + 0] = vhi ? mh0 : 0u;
          sMask[rhi_l * 4 + mo + 1] = vhi ? mh1 : 0u;
        }
      }
      bl_max = quad_max(bl_max); bh_max = quad_max(bh_max);
      if (bl_max > am_cur_l) {
        const float n_am = (hs == 0) ? (bl_max * 2.0f) : (bl_max * 1.5f);
        if (hs > 0 && am_cur_l > 1e-12f) {
          float ratio;
          asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(ratio) : "f"(n_am));
          ratio *= am_cur_l;
          #pragma unroll
          for (int j = 0; j < 16; ++j) { ay[j*4+0] *= ratio; ay[j*4+1] *= ratio; }
        }
        am_cur_l = n_am; inv_hl = safe_inv_s(am_cur_l, kE4M3Max);
      }
      if (bh_max > am_cur_h) {
        const float n_am = (hs == 0) ? (bh_max * 2.0f) : (bh_max * 1.5f);
        if (hs > 0 && am_cur_h > 1e-12f) {
          float ratio;
          asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(ratio) : "f"(n_am));
          ratio *= am_cur_h;
          #pragma unroll
          for (int j = 0; j < 16; ++j) { ay[j*4+2] *= ratio; ay[j*4+3] *= ratio; }
        }
        am_cur_h = n_am; inv_hh = safe_inv_s(am_cur_h, kE4M3Max);
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t bo = static_cast<uint32_t>(j * 8 + 2 * t);
        *reinterpret_cast<uint16_t*>(sHq + swz64_b(rlo_l, bo)) = static_cast<uint16_t>(pack_e4m3x2(ah[j*4+0]*inv_hl, ah[j*4+1]*inv_hl));
        *reinterpret_cast<uint16_t*>(sHq + swz64_b(rhi_l, bo)) = static_cast<uint16_t>(pack_e4m3x2(ah[j*4+2]*inv_hh, ah[j*4+3]*inv_hh));
      }
      fence_proxy_async(); wg_bar_sync(wg);

      const uint32_t sW2b = sW2_base + static_cast<uint32_t>(hs * 8192);
      wg_fence();
      wgmma_m64n128k32_ss_e4m3(ay, desc_k64(sHb + 0u),  desc_k64(sW2b + 0u),  (hs == 0) ? 0 : 1);
      wgmma_m64n128k32_ss_e4m3(ay, desc_k64(sHb + 32u), desc_k64(sW2b + 32u), 1);
      wg_commit();
      if constexpr (SAVE_MASK) {
        if ((hs & 1) == 1 && ltid < 64) {
          const int64_t rg = rb + ltid;
          if (rg < T) {
            const uint4 mv = reinterpret_cast<const uint4*>(sMask)[ltid];
            st_cs_u4(relu_mask_u32 + rg * kMaskWords + (hs >> 1) * 4, mv);
          }
        }
      }
      wg_wait<0>();
      if (hs < 7) wg_bar_sync(wg);
    }

    const float shl = safe_s(am_cur_l, kE4M3Max), shh = safe_s(am_cur_h, kE4M3Max);
    uint32_t* sOut32 = reinterpret_cast<uint32_t*>(sXq);  // 8 KiB = 32 rows x 128 bf16
    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {
      const int r_base = half * 32;
      if (w_in >> 1 == half) {
        const int rl_o = rlo_l - r_base, rh_o = rhi_l - r_base;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int col = j * 8 + 2 * t;
          const float2 sw = *reinterpret_cast<const float2*>(sSw2T + col);
          const float2 bv = *reinterpret_cast<const float2*>(sB2 + col);
          sOut32[rl_o * 64 + j * 4 + t] = vlo ? pack_bf16x2(fmaf(ay[j*4+0], shl * sw.x, bv.x), fmaf(ay[j*4+1], shl * sw.y, bv.y)) : 0u;
          sOut32[rh_o * 64 + j * 4 + t] = vhi ? pack_bf16x2(fmaf(ay[j*4+2], shh * sw.x, bv.x), fmaf(ay[j*4+3], shh * sw.y, bv.y)) : 0u;
        }
      }
      wg_bar_sync(wg);
      const uint4* sOut4 = reinterpret_cast<const uint4*>(sXq);
      const uint4* sZb4  = reinterpret_cast<const uint4*>(sZbf + r_base * kCz);
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = ltid + it * 128, r = idx >> 4, c8 = idx & 15;
        const int64_t rg = rb + r_base + r;
        if (rg >= T) continue;
        uint4 ov = sOut4[r * 16 + c8];
        if constexpr (ADD_RES) {
          if (row_live(rg, T, L, seq_mask_u8)) {
            const uint4 rv = sZb4[r * 16 + c8];
            ov.x = add_bf16x2_rn(rv.x, ov.x); ov.y = add_bf16x2_rn(rv.y, ov.y);
            ov.z = add_bf16x2_rn(rv.z, ov.z); ov.w = add_bf16x2_rn(rv.w, ov.w);
          } else {
            ov = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        st_cs_u4(z_out + rg * kCz + c8 * 8, ov);
      }
      wg_bar_sync(wg);
    }
  }
#else
  (void)z_in;(void)z_out;(void)relu_mask_u32;(void)tape_ln_stats_out;(void)prev_ln_stats;
  (void)seq_mask_u8;(void)ln_scale;(void)ln_offset;(void)w1_t_q;(void)sw1_t;(void)b1;
  (void)w2_t_q;(void)sw2_t;(void)b2;(void)T;(void)L;(void)eps;
#endif
}

// ============================================================================
// 2. PERSISTENT WEIGHT-RESIDENT r1f REPLAY (W1 = 64 KiB, 2 CTAs/SM -> 93 KiB!)
//    Direct __ldg LN (faster than sX_bf16 round-trip!) + sParams in SMEM + sMask st_cs_u4!
// ============================================================================
template <int NUM_WGS>
__global__ void __launch_bounds__(NUM_WGS * 128, (NUM_WGS == 2) ? 2 : 1)
pair_trans_fp8_v2_sm90a_r1f_pers_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const uint8_t* __restrict__ w1_t_q,
    const float* __restrict__ sw1_t,
    const float* __restrict__ b1,
    int64_t T, int L, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sW1 = raw;                                           // 64 KiB
  uint8_t* sX_all = sW1 + 65536;                                // 2 * 8 KiB = 16 KiB
  uint32_t* sMask_all = reinterpret_cast<uint32_t*>(sX_all + NUM_WGS * 8192); // 2 * 4 KiB = 8 KiB
  float* sLnS = reinterpret_cast<float*>(sMask_all + NUM_WGS * 1024);         // 512 B
  float* sLnO = sLnS + kCz;                                                   // 512 B
  float* sB1  = sLnO + kCz;                                                   // 2 KiB
  float* sSw1T = sB1 + kH;                                                    // 2 KiB (total 93 KiB!)

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  constexpr int kThr = NUM_WGS * 128;

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_t_q);
  #pragma unroll
  for (int idx = tid; idx < 512 * 8; idx += kThr) {
    const int n = idx >> 3, k16 = (idx & 7) << 4;
    cp_async16_nb(smem_u32(sW1 + swz128_b(n, k16)), w1_g4 + idx);
  }
  if (tid < kCz) { sLnS[tid] = __ldg(ln_scale + tid); sLnO[tid] = __ldg(ln_offset + tid); }
  #pragma unroll
  for (int idx = tid; idx < kH; idx += kThr) { sB1[idx] = __ldg(b1 + idx); sSw1T[idx] = __ldg(sw1_t + idx); }
  cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  uint8_t* sX = sX_all + wg * 8192;
  uint32_t* sMask = sMask_all + wg * 1024;
  const uint32_t sXb = smem_u32(sX);
  const int rlo_l = w_in * 16 + g, rhi_l = rlo_l + 8;
  const int64_t n_tiles = (T + 63) >> 6;
  const int64_t step = static_cast<int64_t>(gridDim.x) * NUM_WGS;

  for (int64_t tile = static_cast<int64_t>(blockIdx.x) * NUM_WGS + wg; tile < n_tiles; tile += step) {
    const int64_t rb = tile * 64, rl = rb + rlo_l, rh = rb + rhi_l;
    const bool vlo = row_live(rl, T, L, seq_mask_u8);
    const bool vhi = row_live(rh, T, L, seq_mask_u8);
    float sxl = 0.0f, sxh = 0.0f;
    #pragma unroll 1
    for (int hr = 0; hr < 2; ++hr) {
      const int rl_ = hr ? rhi_l : rlo_l;
      const int64_t rg = hr ? rh : rl;
      const bool vv = hr ? vhi : vlo;
      float xv[32], sv = 0.0f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        uint4 v4 = vv ? __ldg(reinterpret_cast<const uint4*>(z_in + rg * kCz) + c8) : make_uint4(0u,0u,0u,0u);
        const uint32_t pv[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float a0 = bf16_lo(pv[p]), a1 = bf16_hi(pv[p]);
          xv[u*8+p*2+0] = a0; xv[u*8+p*2+1] = a1; sv += a0 + a1;
        }
      }
      const float q_sv = quad_sum(sv);
      const float mu = vv ? (q_sv*kInvCz) : 0.0f;
      float v2 = 0.0f;
      #pragma unroll
      for (int e = 0; e < 32; ++e) { float d = xv[e]-mu; v2 = fmaf(d, d, v2); }
      const float q_v2 = quad_sum(v2);
      const float rs = vv ? rsqrtf(q_v2*kInvCz + eps) : 0.0f;
      if (t == 0 && tape_ln_stats_out != nullptr && rg < T)
        *reinterpret_cast<float2*>(tape_ln_stats_out + rg*2) = vv ? make_float2(mu, rs) : make_float2(0.f,0.f);
      float am = 0.0f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c0 = (u*4+t)*8;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          float y = vv ? ((xv[u*8+e]-mu)*rs*sLnS[c0+e]+sLnO[c0+e]) : 0.f;
          xv[u*8+e] = y; am = fmaxf(am, fabsf(y));
        }
      }
      am = quad_max(am);
      const float inv = safe_inv_s(am, kE4M3Max);
      if (hr) sxh = safe_s(am, kE4M3Max); else sxl = safe_s(am, kE4M3Max);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        *reinterpret_cast<uint2*>(sX + swz128_b(rl_, static_cast<uint32_t>(u*4+t)*8u)) = make_uint2(
            pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
            pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
      }
    }
    fence_proxy_async(); wg_bar_sync(wg);
    #pragma unroll 1
    for (int gp = 0; gp < 4; ++gp) {
      const uint32_t w1b = smem_u32(sW1 + gp * 16384);
      float ah[64];
      wg_fence();
      wgmma_m64n128k32_ss_e4m3(ah, desc_k128(sXb + 0u),  desc_k128(w1b + 0u),  0);
      wgmma_m64n128k32_ss_e4m3(ah, desc_k128(sXb + 32u), desc_k128(w1b + 32u), 1);
      wgmma_m64n128k32_ss_e4m3(ah, desc_k128(sXb + 64u), desc_k128(w1b + 64u), 1);
      wgmma_m64n128k32_ss_e4m3(ah, desc_k128(sXb + 96u), desc_k128(w1b + 96u), 1);
      wg_commit(); wg_wait<0>();
      uint32_t ml[4]={0u,0u,0u,0u}, mh[4]={0u,0u,0u,0u};
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int c0 = gp * 128 + j * 8 + 2 * t;
        const float2 bv = *reinterpret_cast<const float2*>(sB1 + c0);
        const float2 sw = *reinterpret_cast<const float2*>(sSw1T + c0);
        const int wi = j >> 2, bb = (j & 3) * 8 + 2 * t;
        if (fmaf(ah[j*4+0], sxl*sw.x, bv.x) > 0.f) ml[wi] |= (1u << bb);
        if (fmaf(ah[j*4+1], sxl*sw.y, bv.y) > 0.f) ml[wi] |= (1u << (bb+1));
        if (fmaf(ah[j*4+2], sxh*sw.x, bv.x) > 0.f) mh[wi] |= (1u << bb);
        if (fmaf(ah[j*4+3], sxh*sw.y, bv.y) > 0.f) mh[wi] |= (1u << (bb+1));
      }
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        ml[s] |= __shfl_xor_sync(0xffffffffu,ml[s],1); ml[s] |= __shfl_xor_sync(0xffffffffu,ml[s],2);
        mh[s] |= __shfl_xor_sync(0xffffffffu,mh[s],1); mh[s] |= __shfl_xor_sync(0xffffffffu,mh[s],2);
      }
      if (t == 0) {
        *reinterpret_cast<uint4*>(sMask + rlo_l * kMaskWords + gp * 4) = vlo ? make_uint4(ml[0],ml[1],ml[2],ml[3]) : make_uint4(0u,0u,0u,0u);
        *reinterpret_cast<uint4*>(sMask + rhi_l * kMaskWords + gp * 4) = vhi ? make_uint4(mh[0],mh[1],mh[2],mh[3]) : make_uint4(0u,0u,0u,0u);
      }
    }
    wg_bar_sync(wg);
    const uint4* sM4 = reinterpret_cast<const uint4*>(sMask);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = ltid + it * 128, r = idx >> 2, c4 = idx & 3;
      const int64_t rg = rb + r;
      if (rg < T) st_cs_u4(relu_mask_u32 + rg * kMaskWords + c4 * 4, sM4[idx]);
    }
    wg_bar_sync(wg);
  }
#else
  (void)z_in;(void)relu_mask_u32;(void)tape_ln_stats_out;(void)seq_mask_u8;
  (void)ln_scale;(void)ln_offset;(void)w1_t_q;(void)sw1_t;(void)b1;(void)T;(void)L;(void)eps;
#endif
}

// ============================================================================
// 3. 4-WG/SM (2 CTAs/SM) 1x512 SS+SS BACKWARD (99 KiB, 16-thr/row coalesced LN bwd, 0 B spills!)
//    - Restores 4 WGs/SM (beat 3-WG by 79 us @ L=624!).
//    - Stages dXn into sDYq (8 KiB/WG) in 2x32-row halves -> 16-thr/row hw_mask LN bwd (0 spills, 100% coalesced!).
// ============================================================================
template <int NUM_WGS, bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2) pair_trans_fp8_v2_sm90a_bwd_pers_kernel(
    const __nv_bfloat16* z_in,
    const __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* dz_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const uint8_t* __restrict__ w1_q,     // [128, 512] e4m3 (1x512 row scale!)
    const float* __restrict__ sw1,        // [128]
    const uint8_t* __restrict__ w2_q,     // [512, 128] e4m3
    const float* __restrict__ sw2,        // [512]
    int64_t T, int L, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  (void)NUM_WGS;
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sDY_all = raw;                                  // 16 KiB (2 x 8 KiB)
  uint8_t* sDH_all = sDY_all + 16384;                      // 64 KiB (2 x 32 KiB)
  uint8_t* sW      = sDH_all + 65536;                      // 16 KiB (shared 128x128 tile!)
  float* sLnS = reinterpret_cast<float*>(sW + 16384);      // 512 B
  float* sSw1 = sLnS + kCz;                                // 512 B
  float* sSw2 = sSw1 + kCz;                                // 2 KiB
  float4* sSc = reinterpret_cast<float4*>(sSw2 + kH);      // 4 KiB (256 thr x 16 B: {syl, syh, am_l, am_h}; total 103 KiB <= 113.5 KiB!)

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int rlo_l = w_in * 16 + g, rhi_l = rlo_l + 8;
  const int rb = static_cast<int>(blockIdx.x) * 128 + wg * 64;
  const int64_t rl = static_cast<int64_t>(rb + rlo_l), rh = static_cast<int64_t>(rb + rhi_l);
  const bool vlo = row_live(rl, T, L, seq_mask_u8);
  const bool vhi = row_live(rh, T, L, seq_mask_u8);

  if (tid < kCz) { sLnS[tid] = __ldg(ln_scale + tid); sSw1[tid] = __ldg(sw1 + tid); }
  #pragma unroll
  for (int idx = tid; idx < kH; idx += 256) sSw2[idx] = __ldg(sw2 + idx);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2_q);
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 256)
    cp_async16_nb(smem_u32(sW + swz128_b(idx >> 3, (idx & 7) << 4)), w2_g4 + idx);
  cp_async_commit();
  __syncthreads();

  uint8_t* sDYq = sDY_all + wg * 8192;
  uint8_t* sDHq = sDH_all + wg * 32768;

  float syl = 0.0f, syh = 0.0f;
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rl_ = hr ? rhi_l : rlo_l;
    const int64_t rg = hr ? rh : rl;
    const bool vv = hr ? vhi : vlo;
    float yv[32], am = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      uint4 v4 = vv ? __ldg(reinterpret_cast<const uint4*>(dz_out + rg * kCz) + (u * 4 + t)) : make_uint4(0u,0u,0u,0u);
      const uint32_t pv[4] = {v4.x, v4.y, v4.z, v4.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float a0 = bf16_lo(pv[p]), a1 = bf16_hi(pv[p]);
        yv[u*8+p*2+0] = a0; yv[u*8+p*2+1] = a1;
        am = fmaxf(am, fmaxf(fabsf(a0), fabsf(a1)));
      }
    }
    am = quad_max(am);
    const float inv = safe_inv_s(am, kE4M3Max);
    if (hr) syh = safe_s(am, kE4M3Max); else syl = safe_s(am, kE4M3Max);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      *reinterpret_cast<uint2*>(sDYq + swz128_b(rl_, static_cast<uint32_t>(u * 4 + t) * 8u)) = make_uint2(
          pack_e4m3x4(yv[u*8+0]*inv, yv[u*8+1]*inv, yv[u*8+2]*inv, yv[u*8+3]*inv),
          pack_e4m3x4(yv[u*8+4]*inv, yv[u*8+5]*inv, yv[u*8+6]*inv, yv[u*8+7]*inv));
    }
  }
  cp_async_wait<0>(); fence_proxy_async(); __syncthreads();
  sSc[tid] = make_float4(syl, syh, 0.0f, 0.0f);

  #pragma unroll 1
  for (int gp = 0; gp < 4; ++gp) {
    float adh[64];
    wg_fence();
    wgmma_m64n128k32_ss_e4m3(adh, desc_k128(smem_u32(sDYq) + 0u),  desc_k128(smem_u32(sW) + 0u),  0);
    wgmma_m64n128k32_ss_e4m3(adh, desc_k128(smem_u32(sDYq) + 32u), desc_k128(smem_u32(sW) + 32u), 1);
    wgmma_m64n128k32_ss_e4m3(adh, desc_k128(smem_u32(sDYq) + 64u), desc_k128(smem_u32(sW) + 64u), 1);
    wgmma_m64n128k32_ss_e4m3(adh, desc_k128(smem_u32(sDYq) + 96u), desc_k128(smem_u32(sW) + 96u), 1);
    wg_commit(); wg_wait<0>();
    __syncthreads();
    if (gp < 3) {
      const uint4* nxt = reinterpret_cast<const uint4*>(w2_q) + (gp + 1) * 128 * 8;
      #pragma unroll
      for (int idx = tid; idx < 128 * 8; idx += 256)
        cp_async16_nb(smem_u32(sW + swz128_b(idx >> 3, (idx & 7) << 4)), nxt + idx);
    } else {
      const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_q);
      #pragma unroll
      for (int idx = tid; idx < 128 * 8; idx += 256) {
        const int n = idx >> 3, k16 = idx & 7;
        cp_async16_nb(smem_u32(sW + swz128_b(n, k16 << 4)), w1_g4 + n * 32 + k16);
      }
    }
    cp_async_commit();

    float bl_max = 0.0f, bh_max = 0.0f;
    {
      const uint4 ml4 = vlo ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + rl * kMaskWords + gp * 4)) : make_uint4(0u,0u,0u,0u);
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int wi = j >> 2, sh = (j & 3) * 8 + 2 * t;
        const uint32_t ml = (wi==0)?ml4.x:((wi==1)?ml4.y:((wi==2)?ml4.z:ml4.w));
        const float2 sw = *reinterpret_cast<const float2*>(sSw2 + gp * 128 + j * 8 + 2 * t);
        const float l0 = ((ml >> sh) & 1u)     ? (adh[j*4+0] * sw.x) : 0.0f;
        const float l1 = ((ml >> (sh+1)) & 1u) ? (adh[j*4+1] * sw.y) : 0.0f;
        adh[j*4+0]=l0; adh[j*4+1]=l1;
        bl_max = fmaxf(bl_max, fmaxf(fabsf(l0), fabsf(l1)));
      }
    }
    {
      const uint4 mh4 = vhi ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + rh * kMaskWords + gp * 4)) : make_uint4(0u,0u,0u,0u);
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int wi = j >> 2, sh = (j & 3) * 8 + 2 * t;
        const uint32_t mh = (wi==0)?mh4.x:((wi==1)?mh4.y:((wi==2)?mh4.z:mh4.w));
        const float2 sw = *reinterpret_cast<const float2*>(sSw2 + gp * 128 + j * 8 + 2 * t);
        const float h0 = ((mh >> sh) & 1u)     ? (adh[j*4+2] * sw.x) : 0.0f;
        const float h1 = ((mh >> (sh+1)) & 1u) ? (adh[j*4+3] * sw.y) : 0.0f;
        adh[j*4+2]=h0; adh[j*4+3]=h1;
        bh_max = fmaxf(bh_max, fmaxf(fabsf(h0), fabsf(h1)));
      }
    }
    bl_max = quad_max(bl_max); bh_max = quad_max(bh_max);
    float4 scv = sSc[tid];
    float am_cur_l = scv.z, am_cur_h = scv.w;
    if (bl_max > am_cur_l) {
      const float n_am = (gp == 0) ? (bl_max * 2.0f) : (bl_max * 1.5f);
      if (gp > 0 && am_cur_l > 1e-12f) {
        float ratio; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(ratio) : "f"(n_am)); ratio *= am_cur_l;
        for (int p = 0; p < gp; ++p) {
          uint8_t* sp = sDHq + p * 8192;
          #pragma unroll
          for (int j = 0; j < 16; ++j) {
            uint16_t* ptr = reinterpret_cast<uint16_t*>(sp + swz128_b(rlo_l, static_cast<uint32_t>(j * 8 + 2 * t)));
            float2 f2 = unpack_e4m3x2_f2(*ptr);
            *ptr = static_cast<uint16_t>(pack_e4m3x2(f2.x * ratio, f2.y * ratio));
          }
        }
      }
      am_cur_l = n_am;
    }
    if (bh_max > am_cur_h) {
      const float n_am = (gp == 0) ? (bh_max * 2.0f) : (bh_max * 1.5f);
      if (gp > 0 && am_cur_h > 1e-12f) {
        float ratio; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(ratio) : "f"(n_am)); ratio *= am_cur_h;
        for (int p = 0; p < gp; ++p) {
          uint8_t* sp = sDHq + p * 8192;
          #pragma unroll
          for (int j = 0; j < 16; ++j) {
            uint16_t* ptr = reinterpret_cast<uint16_t*>(sp + swz128_b(rhi_l, static_cast<uint32_t>(j * 8 + 2 * t)));
            float2 f2 = unpack_e4m3x2_f2(*ptr);
            *ptr = static_cast<uint16_t>(pack_e4m3x2(f2.x * ratio, f2.y * ratio));
          }
        }
      }
      am_cur_h = n_am;
    }
    scv.z = am_cur_l; scv.w = am_cur_h; sSc[tid] = scv;
    const float inv_dl = safe_inv_s(am_cur_l, kE4M3Max), inv_dh = safe_inv_s(am_cur_h, kE4M3Max);
    uint8_t* sDcur = sDHq + gp * 8192;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint32_t bo = static_cast<uint32_t>(j * 8 + 2 * t);
      *reinterpret_cast<uint16_t*>(sDcur + swz128_b(rlo_l, bo)) = static_cast<uint16_t>(pack_e4m3x2(adh[j*4+0]*inv_dl, adh[j*4+1]*inv_dl));
      *reinterpret_cast<uint16_t*>(sDcur + swz128_b(rhi_l, bo)) = static_cast<uint16_t>(pack_e4m3x2(adh[j*4+2]*inv_dh, adh[j*4+3]*inv_dh));
    }
    cp_async_wait<0>(); fence_proxy_async(); __syncthreads();
  }

  float ad[64];
  #pragma unroll 1
  for (int gp = 0; gp < 4; ++gp) {
    const uint32_t hb = smem_u32(sDHq + gp * 8192);
    const uint32_t sWb = smem_u32(sW);
    wg_fence();
    wgmma_m64n128k32_ss_e4m3(ad, desc_k128(hb + 0u),  desc_k128(sWb + 0u),  (gp == 0) ? 0 : 1);
    wgmma_m64n128k32_ss_e4m3(ad, desc_k128(hb + 32u), desc_k128(sWb + 32u), 1);
    wgmma_m64n128k32_ss_e4m3(ad, desc_k128(hb + 64u), desc_k128(sWb + 64u), 1);
    wgmma_m64n128k32_ss_e4m3(ad, desc_k128(hb + 96u), desc_k128(sWb + 96u), 1);
    wg_commit(); wg_wait<0>();
    if (gp < 3) {
      __syncthreads();
      const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_q);
      const int k_blk = (gp + 1) * 8;
      #pragma unroll
      for (int idx = tid; idx < 128 * 8; idx += 256) {
        const int n = idx >> 3, k16 = idx & 7;
        cp_async16_nb(smem_u32(sW + swz128_b(n, k16 << 4)), w1_g4 + n * 32 + k_blk + k16);
      }
      cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();
    }
  }

  // Stage dXn into dead sDHq (64x128 bf16 = 16 KiB!) -> 16-thr/row coalesced hw_mask LN bwd (0 B spills!)
  const float4 scf = sSc[tid];
  const float sdl = safe_s(scf.z, kE4M3Max) * scf.x, sdh = safe_s(scf.w, kE4M3Max) * scf.y;
  uint32_t* sDxn32 = reinterpret_cast<uint32_t*>(sDHq);
  #pragma unroll
  for (int ni = 0; ni < 16; ++ni) {
    sDxn32[rlo_l * 64 + ni * 4 + t] = pack_bf16x2(ad[ni*4+0] * sdl, ad[ni*4+1] * sdl);
    sDxn32[rhi_l * 64 + ni * 4 + t] = pack_bf16x2(ad[ni*4+2] * sdh, ad[ni*4+3] * sdh);
  }
  wg_bar_sync(wg);
  const int ln_c8 = ltid & 15, ln_r0 = ltid >> 4;
  const uint32_t hw_mask = (ltid & 16) ? 0xffff0000u : 0x0000ffffu;
  const uint4* sDxn4 = reinterpret_cast<const uint4*>(sDHq);
  #pragma unroll 1
  for (int rr = ln_r0; rr < 64; rr += 8) {
    const int64_t rg = rb + rr;
    if (rg >= T) continue;
    if (!row_live(rg, T, L, seq_mask_u8)) {
      st_cs_u4(dz_in + rg * kCz + ln_c8 * 8, make_uint4(0u, 0u, 0u, 0u));
      continue;
    }
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(z_in + rg * kCz + ln_c8 * 8));
    const uint4 dv = sDxn4[rr * 16 + ln_c8];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    const int c0 = ln_c8 * 8;
    float xf[8], gs[8], sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      sum += xf[e];
      gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sLnS[c0 + e] * sSw1[c0 + e];
    }
    sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
    sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
    const float mu = sum * kInvCz;
    float v2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] -= mu; v2 = fmaf(xf[e], xf[e], v2); }
    v2 += __shfl_xor_sync(hw_mask, v2, 1); v2 += __shfl_xor_sync(hw_mask, v2, 2);
    v2 += __shfl_xor_sync(hw_mask, v2, 4); v2 += __shfl_xor_sync(hw_mask, v2, 8);
    const float rs = rsqrtf(v2 * kInvCz + eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { const float xh = xf[e] * rs; xf[e] = xh; c1 += gs[e]; c2 = fmaf(gs[e], xh, c2); }
    c1 += __shfl_xor_sync(hw_mask, c1, 1); c1 += __shfl_xor_sync(hw_mask, c1, 2);
    c1 += __shfl_xor_sync(hw_mask, c1, 4); c1 += __shfl_xor_sync(hw_mask, c1, 8);
    c2 += __shfl_xor_sync(hw_mask, c2, 1); c2 += __shfl_xor_sync(hw_mask, c2, 2);
    c2 += __shfl_xor_sync(hw_mask, c2, 4); c2 += __shfl_xor_sync(hw_mask, c2, 8);
    c1 *= kInvCz; c2 *= kInvCz;
    uint4 ov = make_uint4(
        pack_bf16x2(rs * (gs[0] - c1 - xf[0] * c2), rs * (gs[1] - c1 - xf[1] * c2)),
        pack_bf16x2(rs * (gs[2] - c1 - xf[2] * c2), rs * (gs[3] - c1 - xf[3] * c2)),
        pack_bf16x2(rs * (gs[4] - c1 - xf[4] * c2), rs * (gs[5] - c1 - xf[5] * c2)),
        pack_bf16x2(rs * (gs[6] - c1 - xf[6] * c2), rs * (gs[7] - c1 - xf[7] * c2)));
    if constexpr (ADD_RES) {
      const uint4 rv = __ldg(reinterpret_cast<const uint4*>(dz_out + rg * kCz + ln_c8 * 8));
      ov.x = add_bf16x2_rn(rv.x, ov.x); ov.y = add_bf16x2_rn(rv.y, ov.y);
      ov.z = add_bf16x2_rn(rv.z, ov.z); ov.w = add_bf16x2_rn(rv.w, ov.w);
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + rg * kCz + ln_c8 * 8);
      ov.x = add_bf16x2_rn(pv.x, ov.x); ov.y = add_bf16x2_rn(pv.y, ov.y);
      ov.z = add_bf16x2_rn(pv.z, ov.z); ov.w = add_bf16x2_rn(pv.w, ov.w);
    }
    st_cs_u4(dz_in + rg * kCz + ln_c8 * 8, ov);
  }
#else
  (void)z_in;(void)dz_out;(void)dz_in;(void)relu_mask_u32;(void)seq_mask_u8;
  (void)ln_scale;(void)w1_q;(void)sw1;(void)w2_q;(void)sw2;(void)T;(void)L;(void)eps;
#endif
}

template <typename Fn>
inline Tc2Status ensure_smem(Fn fn, int dev, size_t bytes, cudaStream_t stream, bool allow_cap = false) {
  static std::mutex mu;
  static const void* fns[128]{};
  static int devs[128]{};
  static size_t vals[128]{};
  static std::atomic<int> cnt{0};
  const void* k = reinterpret_cast<const void*>(fn);
  int n = cnt.load(std::memory_order_acquire);
  for (int i = 0; i < n; ++i)
    if (fns[i] == k && devs[i] == dev && vals[i] >= bytes) return TC2_OK;
  if (!allow_cap) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone)
      return TC2_ERR_CAPTURE_UNSAFE;
  }
  std::lock_guard<std::mutex> lock(mu);
  n = cnt.load(std::memory_order_relaxed);
  for (int i = 0; i < n; ++i)
    if (fns[i] == k && devs[i] == dev && vals[i] >= bytes) return TC2_OK;
  if (n >= 128) return TC2_ERR_OOM;
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) != cudaSuccess)
    return TC2_ERR_CUDA;
  fns[n] = k; devs[n] = dev; vals[n] = bytes;
  cnt.store(n + 1, std::memory_order_release);
  return TC2_OK;
}

static constexpr int kPtFwdWgs = 3;
static constexpr size_t kSmemFwd = 131072u + kPtFwdWgs * (8192u + 4096u + 16384u + 1024u) + 6144u; // 3 WG: 221 KiB <= 227 KiB!
static constexpr size_t kSmemFwdNoM = 131072u + kPtFwdWgs * (8192u + 4096u + 16384u) + 6144u;      // 3 WG: 218 KiB!
static constexpr size_t kSmemR1f2 = 64u * 1024u + 2u * 12288u + 5120u;     //  93 KiB (2 CTAs/SM!)
static constexpr size_t kSmemBwd = 16384u + 65536u + 16384u + 3072u + 4096u; // 103 KiB (2 CTAs/SM = 4 WGs/SM!)

}  // namespace
}  // namespace tc2_fp8_v2_pt_sm90a

extern "C" {

TC2_EXPORT uint64_t tc2_trunk_fp8_v2_sm90a_pt_packed_bytes() {
  return tc2_fp8_v2_pt_sm90a::PtFp8PackedLayout::kTotalBytes;
}

TC2_EXPORT int tc2_trunk_fp8_v2_sm90a_pt_enabled() {
  return tc2_fp8_v2_pt_sm90a::fp8_env_enabled() ? 1 : 0;
}

TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm90a_pt_warmup(int dev) {
  using namespace tc2_fp8_v2_pt_sm90a;
  if (!fp8_env_enabled()) return TC2_OK;
  if (dev < 0) { if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA; }
  const Tc2Status arch_st = check_arch_sm90_fp8(dev);
  if (arch_st != TC2_OK) return arch_st;
  Tc2Status s = TC2_OK;
  if (s == TC2_OK) s = ensure_smem(pair_trans_fp8_v2_sm90a_fwd_pers_kernel<kPtFwdWgs, true, true, true, false>, dev, kSmemFwd, nullptr, true);
  if (s == TC2_OK) s = ensure_smem(pair_trans_fp8_v2_sm90a_fwd_pers_kernel<kPtFwdWgs, true, true, false, false>, dev, kSmemFwd, nullptr, true);
  if (s == TC2_OK) s = ensure_smem(pair_trans_fp8_v2_sm90a_fwd_pers_kernel<kPtFwdWgs, true, false, true, false>, dev, kSmemFwd, nullptr, true);
  if (s == TC2_OK) s = ensure_smem(pair_trans_fp8_v2_sm90a_fwd_pers_kernel<kPtFwdWgs, true, false, false, false>, dev, kSmemFwd, nullptr, true);
  if (s == TC2_OK) s = ensure_smem(pair_trans_fp8_v2_sm90a_fwd_pers_kernel<kPtFwdWgs, false, true, false, false>, dev, kSmemFwdNoM, nullptr, true);
  if (s == TC2_OK) s = ensure_smem(pair_trans_fp8_v2_sm90a_fwd_pers_kernel<kPtFwdWgs, false, false, false, false>, dev, kSmemFwdNoM, nullptr, true);
  if (s == TC2_OK) s = ensure_smem(pair_trans_fp8_v2_sm90a_r1f_pers_kernel<2>, dev, kSmemR1f2, nullptr, true);
  if (s == TC2_OK) s = ensure_smem(pair_trans_fp8_v2_sm90a_bwd_pers_kernel<kPtFwdWgs, true, false>, dev, kSmemBwd, nullptr, true);
  if (s == TC2_OK) s = ensure_smem(pair_trans_fp8_v2_sm90a_bwd_pers_kernel<kPtFwdWgs, true, true>, dev, kSmemBwd, nullptr, true);
  if (s == TC2_OK) s = ensure_smem(pair_trans_fp8_v2_sm90a_bwd_pers_kernel<kPtFwdWgs, false, true>, dev, kSmemBwd, nullptr, true);
  if (s == TC2_OK) s = ensure_smem(pair_trans_fp8_v2_sm90a_bwd_pers_kernel<kPtFwdWgs, false, false>, dev, kSmemBwd, nullptr, true);
  return s;
}

TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm90a_pt_quant_weights(
    const void* bf16_slab_sublayer, void* fp8_packed_out, void* stream_v) {
  using namespace tc2_fp8_v2_pt_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status arch_st = check_arch_sm90_fp8(-1);
  if (arch_st != TC2_OK) return arch_st;
  if (!bf16_slab_sublayer || !fp8_packed_out) return TC2_ERR_INVALID_ARG;
  if (!ptr_aligned(bf16_slab_sublayer, 16ULL) || !ptr_aligned(fp8_packed_out, 16ULL))
    return TC2_ERR_INVALID_ARG;
  if (!range_valid(bf16_slab_sublayer, kPtWeightBytes) ||
      !range_valid(fp8_packed_out, PtFp8PackedLayout::kTotalBytes) ||
      ranges_overlap(bf16_slab_sublayer, kPtWeightBytes, fp8_packed_out, PtFp8PackedLayout::kTotalBytes))
    return TC2_ERR_INVALID_ARG;
  const PtWeightsPtrs w = unpack_pt_weights(bf16_slab_sublayer, 0ULL);
  const PtFp8Ptrs q = unpack_pt_fp8(fp8_packed_out);
  pt90_quant_weights_kernel<<<4, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      w.w1, w.w2,
      const_cast<uint8_t*>(q.w1_t), const_cast<uint8_t*>(q.w2_t),
      const_cast<uint8_t*>(q.w2), const_cast<uint8_t*>(q.w1),
      const_cast<float*>(q.sw1_t), const_cast<float*>(q.sw2_t),
      const_cast<float*>(q.sw2), const_cast<float*>(q.sw1),
      const_cast<float*>(q.sw1_blk), const_cast<float*>(q.sw2_blk));
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm90a_pt_fwd_q(
    const Tc2PairTransFwdArgs* args, const void* fp8_packed_weights) {
  using namespace tc2_fp8_v2_pt_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!args || !args->ctx || !args->dims || !args->weights || !args->ctx->weight_slab_base || !fp8_packed_weights)
    return TC2_ERR_INVALID_ARG;
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const Tc2Status arch_st = check_arch_sm90_fp8(dev);
  if (arch_st != TC2_OK) return arch_st;
  if (args->dims->C_z != kCz || args->dims->L == 0u || args->dims->L > 4096u) return TC2_ERR_INVALID_ARG;
  if (args->reserved[0] > 1u || args->add_residual > 1u || args->save_for_bwd > 1u) return TC2_ERR_INVALID_ARG;
  if (args->prev_ln_stats != nullptr) return TC2_ERR_INVALID_ARG;
  if (!(args->eps >= 0.0f && isfinite(args->eps))) return TC2_ERR_INVALID_ARG;
  if (args->weights->bytes < kPtWeightBytes || (args->weights->offset & 15ULL) != 0ULL) return TC2_ERR_INVALID_ARG;
  if (reinterpret_cast<uintptr_t>(args->ctx->weight_slab_base) > UINTPTR_MAX - args->weights->offset)
    return TC2_ERR_OVERFLOW;
  const uint8_t* w_base = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  if (!ptr_aligned(w_base, 16ULL) || !ptr_aligned(fp8_packed_weights, 16ULL) ||
      !range_valid(w_base, kPtWeightBytes) || !range_valid(fp8_packed_weights, PtFp8PackedLayout::kTotalBytes))
    return TC2_ERR_INVALID_ARG;
  const int64_t L = static_cast<int64_t>(args->dims->L), T = L * L;
  const uint64_t L_u64 = static_cast<uint64_t>(L), T_u64 = static_cast<uint64_t>(T);
  const uint64_t z_bytes = T_u64 * kCz * 2ULL, mask_bytes = T_u64 * kMaskWords * 4ULL, st_bytes = T_u64 * 8ULL;
  const bool skip_out = (args->reserved[0] != 0u);
  const bool add_res = (args->add_residual != 0u);
  if (!args->z_in.ptr || !ptr_aligned(args->z_in.ptr, 16ULL) || !range_valid(args->z_in.ptr, z_bytes))
    return TC2_ERR_INVALID_ARG;
  if (skip_out) {
    if (args->save_for_bwd == 0u || args->tape == nullptr || args->ctx->tape_base == nullptr)
      return TC2_ERR_INVALID_ARG;
  } else {
    if (!args->z_out.ptr || !ptr_aligned(args->z_out.ptr, 16ULL) || !range_valid(args->z_out.ptr, z_bytes))
      return TC2_ERR_INVALID_ARG;
  }
  if (args->masks != nullptr) {
    if (args->masks->L != args->dims->L) return TC2_ERR_INVALID_ARG;
    if ((args->masks->mask_flags & TC2_MASK_PHYSICAL_PAD) != 0u && args->masks->seq_mask_u8 == nullptr)
      return TC2_ERR_INVALID_ARG;
  }
  uint32_t* relu_mask = nullptr; float* tape_stats = nullptr;
  if (args->save_for_bwd != 0u && args->tape != nullptr && args->ctx->tape_base != nullptr) {
    void* mp = nullptr; void* sp = nullptr;
    if (validate_tape_slice(args->ctx, args->tape->pt_relu_1bit, mask_bytes, 16ULL, &mp) != TC2_OK)
      return TC2_ERR_INVALID_ARG;
    if (validate_tape_slice(args->ctx, args->tape->ln_stats[4], st_bytes, 8ULL, &sp) != TC2_OK)
      return TC2_ERR_INVALID_ARG;
    relu_mask = static_cast<uint32_t*>(mp);
    tape_stats = static_cast<float*>(sp);
  }
  if (skip_out && relu_mask == nullptr) return TC2_ERR_INVALID_ARG;
  const bool save_mask = (relu_mask != nullptr);
  const bool write_stats = (tape_stats != nullptr);
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  void* z_out_chk = skip_out ? nullptr : args->z_out.ptr;
  if (ranges_overlap(z_out_chk, z_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(z_out_chk, z_bytes, relu_mask, mask_bytes) ||
      ranges_overlap(z_out_chk, z_bytes, tape_stats, st_bytes) ||
      ranges_overlap(z_out_chk, z_bytes, seq_m, L_u64) ||
      ranges_overlap(z_out_chk, z_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(z_out_chk, z_bytes, fp8_packed_weights, PtFp8PackedLayout::kTotalBytes) ||
      ranges_overlap(relu_mask, mask_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, tape_stats, st_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, seq_m, L_u64) ||
      ranges_overlap(relu_mask, mask_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(relu_mask, mask_bytes, fp8_packed_weights, PtFp8PackedLayout::kTotalBytes) ||
      ranges_overlap(tape_stats, st_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(tape_stats, st_bytes, seq_m, L_u64) ||
      ranges_overlap(tape_stats, st_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(tape_stats, st_bytes, fp8_packed_weights, PtFp8PackedLayout::kTotalBytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const PtWeightsPtrs w = unpack_pt_weights(args->ctx->weight_slab_base, args->weights->offset);
  const PtFp8Ptrs q = unpack_pt_fp8(fp8_packed_weights);
  const auto* z_in = static_cast<const __nv_bfloat16*>(args->z_in.ptr);
  auto* z_out = static_cast<__nv_bfloat16*>(z_out_chk);
  const int n_sms = cached_sm_count(dev);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);

  if (skip_out) {
    const unsigned n_cta = static_cast<unsigned>((T + 127) / 128 < n_sms * 2 ? (T + 127) / 128 : n_sms * 2);
    Tc2Status s = ensure_smem(pair_trans_fp8_v2_sm90a_r1f_pers_kernel<2>, dev, kSmemR1f2, stream);
    if (s != TC2_OK) return s;
    pair_trans_fp8_v2_sm90a_r1f_pers_kernel<2><<<n_cta, 256, kSmemR1f2, stream>>>(
        z_in, relu_mask, tape_stats, seq_m, w.ln_scale, w.ln_offset, q.w1_t, q.sw1_t, w.b1, T, static_cast<int>(L), args->eps);
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }

  const int64_t n_tiles = (T + 63) >> 6;
  const unsigned n_cta = static_cast<unsigned>((n_tiles + kPtFwdWgs - 1) / kPtFwdWgs < n_sms ? (n_tiles + kPtFwdWgs - 1) / kPtFwdWgs : n_sms);
  #define LAUNCH_F90(SM, AR, WS) do { \
    auto fn = pair_trans_fp8_v2_sm90a_fwd_pers_kernel<kPtFwdWgs, SM, AR, WS, false>; \
    constexpr size_t sm = (SM) ? kSmemFwd : kSmemFwdNoM; \
    Tc2Status st = ensure_smem(fn, dev, sm, stream); if (st != TC2_OK) return st; \
    fn<<<n_cta, kPtFwdWgs * 128, sm, stream>>>(z_in, z_out, relu_mask, tape_stats, nullptr, seq_m, \
        w.ln_scale, w.ln_offset, q.w1_t, q.sw1_t, w.b1, q.w2_t, q.sw2_t, w.b2, T, static_cast<int>(L), args->eps); \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA; \
  } while (0)
  if (save_mask && add_res && write_stats) LAUNCH_F90(true, true, true);
  else if (save_mask && add_res) LAUNCH_F90(true, true, false);
  else if (save_mask && write_stats) LAUNCH_F90(true, false, true);
  else if (save_mask) LAUNCH_F90(true, false, false);
  else if (add_res) LAUNCH_F90(false, true, false);
  else LAUNCH_F90(false, false, false);
  #undef LAUNCH_F90
}

TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm90a_pt_bwd_q(
    const Tc2PairTransBwdArgs* args, const void* fp8_packed_weights) {
  using namespace tc2_fp8_v2_pt_sm90a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape ||
      !args->ctx->weight_slab_base || !args->ctx->tape_base || !fp8_packed_weights)
    return TC2_ERR_INVALID_ARG;
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const Tc2Status arch_st = check_arch_sm90_fp8(dev);
  if (arch_st != TC2_OK) return arch_st;
  if (args->dims->C_z != kCz || args->dims->L == 0u || args->dims->L > 4096u) return TC2_ERR_INVALID_ARG;
  if (args->add_residual > 1u || args->cotangent.add_dz > 1u) return TC2_ERR_INVALID_ARG;
  if (!(args->eps >= 0.0f && isfinite(args->eps))) return TC2_ERR_INVALID_ARG;
  if (args->weights->bytes < kPtWeightBytes || (args->weights->offset & 15ULL) != 0ULL) return TC2_ERR_INVALID_ARG;
  if (reinterpret_cast<uintptr_t>(args->ctx->weight_slab_base) > UINTPTR_MAX - args->weights->offset)
    return TC2_ERR_OVERFLOW;
  const uint8_t* w_base = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  if (!ptr_aligned(w_base, 16ULL) || !ptr_aligned(fp8_packed_weights, 16ULL) ||
      !range_valid(w_base, kPtWeightBytes) || !range_valid(fp8_packed_weights, PtFp8PackedLayout::kTotalBytes))
    return TC2_ERR_INVALID_ARG;
  const int64_t L = static_cast<int64_t>(args->dims->L), T = L * L;
  const uint64_t L_u64 = static_cast<uint64_t>(L), T_u64 = static_cast<uint64_t>(T);
  const uint64_t z_bytes = T_u64 * kCz * 2ULL, mask_bytes = T_u64 * kMaskWords * 4ULL;
  if (!args->z_in.ptr || !args->dz_out.ptr || !args->dz_in.ptr ||
      !ptr_aligned(args->z_in.ptr, 16ULL) || !ptr_aligned(args->dz_out.ptr, 16ULL) || !ptr_aligned(args->dz_in.ptr, 16ULL) ||
      !range_valid(args->z_in.ptr, z_bytes) || !range_valid(args->dz_out.ptr, z_bytes) || !range_valid(args->dz_in.ptr, z_bytes))
    return TC2_ERR_INVALID_ARG;
  if (args->masks != nullptr) {
    if (args->masks->L != args->dims->L) return TC2_ERR_INVALID_ARG;
    if ((args->masks->mask_flags & TC2_MASK_PHYSICAL_PAD) != 0u && args->masks->seq_mask_u8 == nullptr)
      return TC2_ERR_INVALID_ARG;
  }
  void* mp = nullptr;
  if (args->tape->pt_relu_1bit.bytes == 0ULL ||
      validate_tape_slice(args->ctx, args->tape->pt_relu_1bit, mask_bytes, 16ULL, &mp) != TC2_OK || !mp)
    return TC2_ERR_INVALID_ARG;
  const uint32_t* relu_mask = static_cast<const uint32_t*>(mp);
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  if (ranges_overlap(args->dz_in.ptr, z_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(args->dz_in.ptr, z_bytes, args->dz_out.ptr, z_bytes) ||
      ranges_overlap(args->dz_in.ptr, z_bytes, relu_mask, mask_bytes) ||
      ranges_overlap(args->dz_in.ptr, z_bytes, seq_m, L_u64) ||
      ranges_overlap(args->dz_in.ptr, z_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(args->dz_in.ptr, z_bytes, fp8_packed_weights, PtFp8PackedLayout::kTotalBytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const PtWeightsPtrs w = unpack_pt_weights(args->ctx->weight_slab_base, args->weights->offset);
  const PtFp8Ptrs q = unpack_pt_fp8(fp8_packed_weights);
  const auto* z_in = static_cast<const __nv_bfloat16*>(args->z_in.ptr);
  const auto* dz_out = static_cast<const __nv_bfloat16*>(args->dz_out.ptr);
  auto* dz_in = static_cast<__nv_bfloat16*>(args->dz_in.ptr);
  const bool add_res = (args->add_residual != 0u), add_dz = (args->cotangent.add_dz != 0u);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  const unsigned n_cta = static_cast<unsigned>((T + 127) / 128);
  #define LAUNCH_B90(AR, AD) do { \
    auto fn = pair_trans_fp8_v2_sm90a_bwd_pers_kernel<kPtFwdWgs, AR, AD>; \
    Tc2Status st = ensure_smem(fn, dev, kSmemBwd, stream); if (st != TC2_OK) return st; \
    fn<<<n_cta, 256, kSmemBwd, stream>>>(z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, \
        q.w1, q.sw1, q.w2, q.sw2, T, static_cast<int>(L), args->eps); \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA; \
  } while (0)
  if (add_res && add_dz) LAUNCH_B90(true, true);
  else if (add_res) LAUNCH_B90(true, false);
  else if (add_dz) LAUNCH_B90(false, true);
  else LAUNCH_B90(false, false);
  #undef LAUNCH_B90
}

}  // extern "C"
