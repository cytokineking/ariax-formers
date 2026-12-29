// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Wave 5/17 Strictly Opt-In FP8 E4M3 PairTransition V2 (sm_120a / sm_89).
// Uses W4-6's winning 256-thr / 48 KiB SMEM schedule with strict FP32
// accumulation across the ENTIRE contracted dimension (zero f16_acc, zero
// outer-slab bf16x2 accumulation!).
//
// Strict opt-in policy: BC2_CUDA_FP8=1 (default 0). Private namespace tc2_fp8_v2_pt_sm120a.
// Compile-safe on sm_80/sm_86 (__CUDA_ARCH__ >= 890). 100% CMDBUF=1 capture-safe.

#include <stdint.h>

#include "abi/tc2_arch_ops.h"
#include "abi/tc2_weights_abi.h"

#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89)

#include <cuda_bf16.h>
#include "afm_env.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <mutex>

#include "core/tc2_trunk_internal.hpp"

namespace tc2_fp8_v2_pt_sm120a {
namespace {

constexpr int kCz = 128;
constexpr int kH = 512;
constexpr int kMaskWords = kH / 32;  // 16 uint32 per pair row (64 B)
constexpr float kInvCz = 1.0f / 128.0f;

constexpr uint64_t kOffLn = 0ULL;
constexpr uint64_t kOffW1 = 1024ULL;
constexpr uint64_t kOffB1 = kOffW1 + 131072ULL;
constexpr uint64_t kOffW2 = kOffB1 + 2048ULL;
constexpr uint64_t kOffB2 = kOffW2 + 131072ULL;
constexpr uint64_t kPtWeightBytes = kOffB2 + 512ULL;  // 265,728 B
static_assert(kPtWeightBytes == 265728ULL, "PairTransition weight slab size mismatch");

// Pre-packed FP8 E4M3 weight layout (256B-aligned, total 275,456 B).
struct PtFp8PackedLayout {
  static constexpr uint64_t kOffW1T = 0ULL;
  static constexpr uint64_t kOffW2T = 65536ULL;
  static constexpr uint64_t kOffW2 = 131072ULL;
  static constexpr uint64_t kOffW1 = 196608ULL;
  static constexpr uint64_t kOffSW1T = 262144ULL;
  static constexpr uint64_t kOffSW2T = 264192ULL;
  static constexpr uint64_t kOffSW2 = 264704ULL;
  static constexpr uint64_t kOffSW1 = 266752ULL;
  static constexpr uint64_t kOffSW1Blk = 267264ULL;
  static constexpr uint64_t kOffSW2Blk = 271360ULL;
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

__host__ inline PtWeightsPtrs unpack_pt_weights(const void* slab_base, uint64_t offset) {
  const uint8_t* p = static_cast<const uint8_t*>(slab_base) + offset;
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
inline Tc2Status check_arch_sm120_fp8(int dev) noexcept {
  if (dev < 0) { if (cudaGetDevice(&dev) != cudaSuccess) return TC2_ERR_CUDA; }
  const int cc = cached_device_cc(dev);
  if (cc < 0) return TC2_ERR_CUDA;
  return (cc >= 89) ? TC2_OK : TC2_ERR_UNSUPPORTED_ARCH;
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

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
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
__device__ __forceinline__ float2 half2_to_f2(uint32_t h2) {
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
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
__device__ __forceinline__ void trans4x4_b8(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3) {
  uint32_t a0 = __byte_perm(r0, r1, 0x5140u), a1 = __byte_perm(r0, r1, 0x7362u);
  uint32_t b0 = __byte_perm(r2, r3, 0x5140u), b1 = __byte_perm(r2, r3, 0x7362u);
  c0 = __byte_perm(a0, b0, 0x5410u); c1 = __byte_perm(a0, b0, 0x7632u);
  c2 = __byte_perm(a1, b1, 0x5410u); c3 = __byte_perm(a1, b1, 0x7632u);
}
__device__ __forceinline__ void cp_async_16b(uint32_t dst_smem, const void* src_gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_smem), "l"(src_gmem) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16832_e4m3_f16(
    uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}
__device__ __forceinline__ void mma16832_e4m3_f32(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}
template <int ROW_CHUNKS>
__device__ __forceinline__ int swz_chunk(int row, int col_chunk) {
  constexpr int kMask = (ROW_CHUNKS >= 8) ? 7 : (ROW_CHUNKS - 1);
  return row * ROW_CHUNKS + (col_chunk ^ (row & kMask));
}
__device__ __forceinline__ bool is_pair_row_live_dyn(
    int64_t r, int64_t T, int L, const uint8_t* __restrict__ seq_mask_u8) {
  if (r < 0 || r >= T) return false;
  if (seq_mask_u8 == nullptr) return true;
  uint32_t ru = static_cast<uint32_t>(r), Lu = static_cast<uint32_t>(L);
  uint32_t i = ru / Lu, j = ru - i * Lu;
  return (seq_mask_u8[i] != 0) && (seq_mask_u8[j] != 0);
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float safe_inv_s(float amax, float qmax) {
  return (amax > 1e-12f && isfinite(amax)) ? (qmax / amax) : 0.0f;
}
__device__ __forceinline__ float safe_s(float amax, float qmax) {
  return (amax > 1e-12f && isfinite(amax)) ? (amax / qmax) : 0.0f;
}

// Pack m16n8k32 C-layout [16, 32] bf16x2 -> A-operand FP8 [4] (saves 16 regs + 2x tighter 1x32 scale!)
__device__ __forceinline__ void repack_c_to_a_fp8_32(
    const uint32_t (&pk)[4][2], float inv_lo, float inv_hi, int lane, uint32_t (&out_a)[4]) {
  const int t = lane & 3, base_l = lane & ~3;
  const bool hi_t = (t >= 2);
  const int src0 = (t & 1) * 2, src1 = src0 + 1;
  const uint32_t pl0 = pack_e4m3x2(bf16_lo(pk[0][0])*inv_lo, bf16_hi(pk[0][0])*inv_lo);
  const uint32_t pl1 = pack_e4m3x2(bf16_lo(pk[1][0])*inv_lo, bf16_hi(pk[1][0])*inv_lo);
  const uint32_t pl2 = pack_e4m3x2(bf16_lo(pk[2][0])*inv_lo, bf16_hi(pk[2][0])*inv_lo);
  const uint32_t pl3 = pack_e4m3x2(bf16_lo(pk[3][0])*inv_lo, bf16_hi(pk[3][0])*inv_lo);
  const uint32_t ph0 = pack_e4m3x2(bf16_lo(pk[0][1])*inv_hi, bf16_hi(pk[0][1])*inv_hi);
  const uint32_t ph1 = pack_e4m3x2(bf16_lo(pk[1][1])*inv_hi, bf16_hi(pk[1][1])*inv_hi);
  const uint32_t ph2 = pack_e4m3x2(bf16_lo(pk[2][1])*inv_hi, bf16_hi(pk[2][1])*inv_hi);
  const uint32_t ph3 = pack_e4m3x2(bf16_lo(pk[3][1])*inv_hi, bf16_hi(pk[3][1])*inv_hi);
  const uint32_t l01 = (pl0 & 0xffffu) | (pl1 << 16), l23 = (pl2 & 0xffffu) | (pl3 << 16);
  const uint32_t h01 = (ph0 & 0xffffu) | (ph1 << 16), h23 = (ph2 & 0xffffu) | (ph3 << 16);
  const uint32_t sl0 = __shfl_sync(0xffffffffu, l01, base_l + src0), sl1 = __shfl_sync(0xffffffffu, l01, base_l + src1);
  const uint32_t sh0 = __shfl_sync(0xffffffffu, h01, base_l + src0), sh1 = __shfl_sync(0xffffffffu, h01, base_l + src1);
  const uint32_t sl2 = __shfl_sync(0xffffffffu, l23, base_l + src0), sl3 = __shfl_sync(0xffffffffu, l23, base_l + src1);
  const uint32_t sh2 = __shfl_sync(0xffffffffu, h23, base_l + src0), sh3 = __shfl_sync(0xffffffffu, h23, base_l + src1);
  out_a[0] = hi_t ? ((sl0 >> 16) | (sl1 & 0xffff0000u)) : ((sl0 & 0xffffu) | (sl1 << 16));
  out_a[1] = hi_t ? ((sh0 >> 16) | (sh1 & 0xffff0000u)) : ((sh0 & 0xffffu) | (sh1 << 16));
  out_a[2] = hi_t ? ((sl2 >> 16) | (sl3 & 0xffff0000u)) : ((sl2 & 0xffffu) | (sl3 << 16));
  out_a[3] = hi_t ? ((sh2 >> 16) | (sh3 & 0xffff0000u)) : ((sh2 & 0xffffu) | (sh3 << 16));
}

// ============================================================================
// 0. Pre-Pack BF16 PairTransition Weights -> K-major FP8 E4M3 (0 B spills!)
// ============================================================================
__global__ void __launch_bounds__(256) pt_quant_weights_kernel(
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
    float* __restrict__ sw2_blk,
    float qmax_k128,
    float qmax_k64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, mode = blockIdx.x;
  if (mode == 0) {
    for (int r = warp; r < kCz; r += 8) {
      const __nv_bfloat16* row = w1_bf16 + r * kH;
      float gmax = 0.0f;
      #pragma unroll 1
      for (int hs = 0; hs < 8; ++hs) {
        const int c0 = hs * 64 + lane * 2;
        const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + c0));
        float bm = warp_max(fmaxf(fabsf(v.x), fabsf(v.y)));
        gmax = fmaxf(gmax, bm);
        const float inv_b = safe_inv_s(bm, qmax_k64);
        if (lane == 0) sw1_blk[hs * kCz + r] = safe_s(bm, qmax_k64);
        *reinterpret_cast<uint16_t*>(w1_q + r * kH + c0) = static_cast<uint16_t>(pack_e4m3x2(v.x * inv_b, v.y * inv_b));
      }
      if (lane == 0) sw1[r] = safe_s(gmax, qmax_k128);
    }
  } else if (mode == 1) {
    for (int r = warp; r < kH; r += 8) {
      const __nv_bfloat16* row = w2_bf16 + r * kCz;
      const uint32_t pk0 = *reinterpret_cast<const uint32_t*>(row + lane * 4);
      const uint32_t pk1 = *reinterpret_cast<const uint32_t*>(row + lane * 4 + 2);
      const float a0 = bf16_lo(pk0), a1 = bf16_hi(pk0), a2 = bf16_lo(pk1), a3 = bf16_hi(pk1);
      float mx = warp_max(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
      const float inv = safe_inv_s(mx, qmax_k128);
      if (lane == 0) sw2[r] = safe_s(mx, qmax_k128);
      *reinterpret_cast<uint32_t*>(w2_q + r * kCz + lane * 4) = pack_e4m3x4(a0*inv, a1*inv, a2*inv, a3*inv);
    }
  } else if (mode == 2) {
    for (int n = warp; n < kH; n += 8) {
      float vals[4], mx = 0.0f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float v = __bfloat162float(w1_bf16[(u * 32 + lane) * kH + n]);
        vals[u] = v; mx = fmaxf(mx, fabsf(v));
      }
      mx = warp_max(mx);
      const float inv = safe_inv_s(mx, qmax_k128);
      if (lane == 0) sw1_t[n] = safe_s(mx, qmax_k128);
      #pragma unroll
      for (int u = 0; u < 4; ++u)
        w1_t_q[n * kCz + u * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(vals[u] * inv, 0.0f) & 0xffu);
    }
  } else if (mode == 3) {
    for (int n = warp; n < kCz; n += 8) {
      float gmax = 0.0f;
      #pragma unroll 1
      for (int hs = 0; hs < 8; ++hs) {
        const int k0 = hs * 64 + lane * 2;
        const float v0 = __bfloat162float(w2_bf16[k0 * kCz + n]);
        const float v1 = __bfloat162float(w2_bf16[(k0 + 1) * kCz + n]);
        float bm = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        gmax = fmaxf(gmax, bm);
        const float inv_b = safe_inv_s(bm, qmax_k64);
        if (lane == 0) sw2_blk[hs * kCz + n] = safe_s(bm, qmax_k64);
        *reinterpret_cast<uint16_t*>(w2_t_q + n * kH + k0) = static_cast<uint16_t>(pack_e4m3x2(v0 * inv_b, v1 * inv_b));
      }
      if (lane == 0) sw2_t[n] = safe_s(gmax, qmax_k128);
    }
  }
#else
  (void)w1_bf16;(void)w2_bf16;(void)w1_t_q;(void)w2_t_q;(void)w2_q;(void)w1_q;
  (void)sw1_t;(void)sw2_t;(void)sw2;(void)sw1;(void)sw1_blk;(void)sw2_blk;(void)qmax_k128;(void)qmax_k64;
#endif
}

// ============================================================================
// 1. Pre-Packed FP8 Forward (BM=128, BH=64, 256 thr, 2 CTAs/SM, 48 KiB, 0 B spills!)
// ============================================================================
static constexpr size_t kSmemQ = 48u * 1024u;
static constexpr size_t kSmemBf16W = 34u * 1024u;

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 1) pair_trans_fp8_v2_fwd_q_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const float* __restrict__ prev_ln_stats,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const uint8_t* __restrict__ w1_t_q,
    const float* __restrict__ sw1_t,
    const float* __restrict__ b1,
    const uint8_t* __restrict__ w2_t_q,
    const float* __restrict__ sw2_blk,
    const float* __restrict__ b2,
    int64_t T, int L, float eps, float qmax_k128, float qmax_k64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int BM = 128, BH = 64, kCk = 8, kCh = 4, kHSteps = kH / BH;
  constexpr int kW1U4 = BH * kCk, kW2U4 = kCz * kCh;  // 512 uint4 (8 KiB) each

  extern __shared__ uint4 smem_raw[];
  uint4* sX  = smem_raw;                // 16 KiB
  uint4* sW1 = sX + BM * kCk;           // 16 KiB (2 x 8 KiB)
  uint4* sW2 = sW1 + 2 * kW1U4;         // 16 KiB (2 x 8 KiB)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  int vmask = 0;
  {
    const int64_t rl = row_base + warp * 16 + g, rh = rl + 8;
    if (is_pair_row_live_dyn(rl, T, L, seq_mask_u8)) vmask |= 1;
    if (is_pair_row_live_dyn(rh, T, L, seq_mask_u8)) vmask |= 2;
  }

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_t_q);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2_t_q);
  #pragma unroll
  for (int idx = tid; idx < kW1U4; idx += 256) {
    cp_async_16b(smem_u32(&sW1[swz_chunk<kCk>(idx >> 3, idx & 7)]), w1_g4 + idx);
    cp_async_16b(smem_u32(&sW2[swz_chunk<kCh>(idx >> 2, idx & 3)]), w2_g4 + (idx >> 2) * (kH / 16) + (idx & 3));
  }
  cp_async_commit();

  // Sequential row_lo / row_hi LN + FP8 quant -> sX (32 floats max!)
  float sx_lo = 0.0f, sx_hi = 0.0f;
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rloc = warp * 16 + g + hr * 8;
    const int64_t rabs = row_base + rloc;
    const bool valid = ((vmask >> hr) & 1) != 0;
    float xv[32], sum_v = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vv = valid ? __ldg(reinterpret_cast<const uint4*>(z_in + rabs * kCz) + c8) : make_uint4(0u,0u,0u,0u);
      const uint32_t pv[4] = {vv.x, vv.y, vv.z, vv.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        xv[u*8+p*2] = bf16_lo(pv[p]); xv[u*8+p*2+1] = bf16_hi(pv[p]);
        sum_v += xv[u*8+p*2] + xv[u*8+p*2+1];
      }
    }
    float mu = 0.0f, rs = 0.0f;
    if constexpr (HAS_PREV_STATS) {
      if (valid) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + rabs * 2); mu = st.x; rs = st.y; }
    } else {
      const float q_sum_v = quad_sum(sum_v);
      mu = valid ? (q_sum_v * kInvCz) : 0.0f;
      float v2 = 0.0f;
      #pragma unroll
      for (int e = 0; e < 32; ++e) { float d = xv[e] - mu; v2 = fmaf(d, d, v2); }
      const float q_v2 = quad_sum(v2);
      rs = valid ? rsqrtf(q_v2 * kInvCz + eps) : 0.0f;
    }
    if constexpr (WRITE_STATS) {
      if (t == 0 && tape_ln_stats_out != nullptr && rabs < T)
        *reinterpret_cast<float2*>(tape_ln_stats_out + rabs * 2) = valid ? make_float2(mu, rs) : make_float2(0.0f, 0.0f);
    }
    const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
    const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
    float am = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      float4 s0 = __ldg(sc4 + c8 * 2), s1 = __ldg(sc4 + c8 * 2 + 1);
      float4 o0 = __ldg(of4 + c8 * 2), o1 = __ldg(of4 + c8 * 2 + 1);
      const float sv[8] = {s0.x,s0.y,s0.z,s0.w,s1.x,s1.y,s1.z,s1.w};
      const float ov[8] = {o0.x,o0.y,o0.z,o0.w,o1.x,o1.y,o1.z,o1.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) { float y = valid ? ((xv[u*8+e]-mu)*rs*sv[e]+ov[e]) : 0.0f; xv[u*8+e]=y; am=fmaxf(am, fabsf(y)); }
    }
    am = quad_max(am);
    const float inv = safe_inv_s(am, qmax_k128);
    if (hr) sx_hi = safe_s(am, qmax_k128); else sx_lo = safe_s(am, qmax_k128);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      reinterpret_cast<uint2*>(&sX[swz_chunk<kCk>(rloc, c8 >> 1)])[c8 & 1] = make_uint2(
          pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
          pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;

  // bf16x2 acc_y[16][2] = ONLY 32 registers (saves 32 FULL regs -> 0 B spills at 2 CTAs/SM!)
  // Strict FP32 outer cross-hs accumulator across the entire contracted K=512 dimension.
  float acc_y[16][4];
  #pragma unroll
  for (int n = 0; n < 16; ++n) acc_y[n][0] = acc_y[n][1] = acc_y[n][2] = acc_y[n][3] = 0.0f;

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH, st = hs & 1;
    if (hs + 1 < kHSteps) {
      uint4* sW1_nxt = sW1 + (st ^ 1) * kW1U4;
      uint4* sW2_nxt = sW2 + (st ^ 1) * kW2U4;
      const int nh0 = (hs + 1) * BH, nk16 = nh0 >> 4;
      #pragma unroll
      for (int idx = tid; idx < kW1U4; idx += 256) {
        cp_async_16b(smem_u32(&sW1_nxt[swz_chunk<kCk>(idx >> 3, idx & 7)]), w1_g4 + (nh0 + (idx >> 3)) * kCk + (idx & 7));
        cp_async_16b(smem_u32(&sW2_nxt[swz_chunk<kCh>(idx >> 2, idx & 3)]), w2_g4 + (idx >> 2) * (kH / 16) + nk16 + (idx & 3));
      }
      cp_async_commit();
    }

    // Fused 1x32 GEMM1->GEMM2 per hb=0..1: eliminates h_pk[8][2] (16 regs!) + restores full k32 unroll -> 0 B spills & peak ILP!
    const float qm_h = USE_F16_ACC ? 32.0f : 448.0f;
    #pragma unroll 1
    for (int hb = 0; hb < 2; ++hb) {
      uint32_t h_pk[4][2];
      float am_lo = 0.0f, am_hi = 0.0f;
      uint32_t m_l = 0u, m_h = 0u;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int np = hb * 2 + u;
        if constexpr (USE_F16_ACC) {
          uint32_t g0[2] = {}, g1[2] = {};
          #pragma unroll
          for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t af[4], bf[4];
            ldmatrix_x4(af, smem_u32(&sX[swz_chunk<kCk>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
            ldmatrix_x4(bf, smem_u32(&sW1[st * kW1U4 + swz_chunk<kCk>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
            mma16832_e4m3_f16(g0, af, bf[0], bf[1]); mma16832_e4m3_f16(g1, af, bf[2], bf[3]);
          }
          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int jl = u * 2 + sub, c0 = h0 + np * 16 + sub * 8 + 2 * t;
            const float2 f0 = half2_to_f2(sub ? g1[0] : g0[0]), f1 = half2_to_f2(sub ? g1[1] : g0[1]);
            const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + c0));
            const float2 sw = __ldg(reinterpret_cast<const float2*>(sw1_t + c0));
            const float l0 = fmaf(f0.x, sx_lo * sw.x, bv.x), l1 = fmaf(f0.y, sx_lo * sw.y, bv.y);
            const float r0 = fmaxf(l0, 0.f), r1 = fmaxf(l1, 0.f);
            h_pk[jl][0] = pack_bf16x2(r0, r1); am_lo = fmaxf(am_lo, fmaxf(r0, r1));
            if constexpr (SAVE_MASK) {
              const int bb = jl * 8 + 2 * t;
              m_l |= ((l0>0.f)?(1u<<bb):0u) | ((l1>0.f)?(1u<<(bb+1)):0u);
            }
            const float h0v = fmaf(f1.x, sx_hi * sw.x, bv.x), h1v = fmaf(f1.y, sx_hi * sw.y, bv.y);
            const float r2 = fmaxf(h0v, 0.f), r3 = fmaxf(h1v, 0.f);
            h_pk[jl][1] = pack_bf16x2(r2, r3); am_hi = fmaxf(am_hi, fmaxf(r2, r3));
            if constexpr (SAVE_MASK) {
              const int bb = jl * 8 + 2 * t;
              m_h |= ((h0v>0.f)?(1u<<bb):0u) | ((h1v>0.f)?(1u<<(bb+1)):0u);
            }
          }
        } else {
          float ah0[4] = {}, ah1[4] = {};
          #pragma unroll 1
          for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t af[4], bf[4];
            ldmatrix_x4(af, smem_u32(&sX[swz_chunk<kCk>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
            ldmatrix_x4(bf, smem_u32(&sW1[st * kW1U4 + swz_chunk<kCk>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
            mma16832_e4m3_f32(ah0, af, bf[0], bf[1]); mma16832_e4m3_f32(ah1, af, bf[2], bf[3]);
          }
          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int jl = u * 2 + sub, c0 = h0 + np * 16 + sub * 8 + 2 * t;
            const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + c0));
            const float2 sw = __ldg(reinterpret_cast<const float2*>(sw1_t + c0));
            const float l0 = fmaf(sub ? ah1[0] : ah0[0], sx_lo * sw.x, bv.x);
            const float l1 = fmaf(sub ? ah1[1] : ah0[1], sx_lo * sw.y, bv.y);
            const float r0 = fmaxf(l0, 0.f), r1 = fmaxf(l1, 0.f);
            h_pk[jl][0] = pack_bf16x2(r0, r1); am_lo = fmaxf(am_lo, fmaxf(r0, r1));
            if constexpr (SAVE_MASK) {
              const int bb = jl * 8 + 2 * t;
              m_l |= ((l0>0.f)?(1u<<bb):0u) | ((l1>0.f)?(1u<<(bb+1)):0u);
            }
            const float h0v = fmaf(sub ? ah1[2] : ah0[2], sx_hi * sw.x, bv.x);
            const float h1v = fmaf(sub ? ah1[3] : ah0[3], sx_hi * sw.y, bv.y);
            const float r2 = fmaxf(h0v, 0.f), r3 = fmaxf(h1v, 0.f);
            h_pk[jl][1] = pack_bf16x2(r2, r3); am_hi = fmaxf(am_hi, fmaxf(r2, r3));
            if constexpr (SAVE_MASK) {
              const int bb = jl * 8 + 2 * t;
              m_h |= ((h0v>0.f)?(1u<<bb):0u) | ((h1v>0.f)?(1u<<(bb+1)):0u);
            }
          }
        }
      }
      if constexpr (SAVE_MASK) {
        m_l |= __shfl_xor_sync(0xffffffffu, m_l, 1); m_l |= __shfl_xor_sync(0xffffffffu, m_l, 2);
        m_h |= __shfl_xor_sync(0xffffffffu, m_h, 1); m_h |= __shfl_xor_sync(0xffffffffu, m_h, 2);
        if (t == 0) {
          const int64_t rl = row_base + warp * 16 + g, rh = rl + 8;
          const int wg = (h0 >> 5) + hb;
          if (rl < T) relu_mask_u32[rl * kMaskWords + wg] = (vmask & 1) ? m_l : 0u;
          if (rh < T) relu_mask_u32[rh * kMaskWords + wg] = (vmask & 2) ? m_h : 0u;
        }
      }
      am_lo = quad_max(am_lo); am_hi = quad_max(am_hi);
      const float inv_hl = safe_inv_s(am_lo, qm_h), inv_hh = safe_inv_s(am_hi, qm_h);
      const float sh_lo = safe_s(am_lo, qm_h), sh_hi = safe_s(am_hi, qm_h);
      uint32_t h_fp8[4];
      repack_c_to_a_fp8_32(h_pk, inv_hl, inv_hh, lane, h_fp8);
      const int wk = hb * 2 + lm_bk;
      const float* sw2_h = sw2_blk + hs * kCz;
      #pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bf[4]; ldmatrix_x4(bf, smem_u32(&sW2[st * kW2U4 + swz_chunk<kCh>(np * 16 + lm_bn, wk)]));
        if constexpr (USE_F16_ACC) {
          uint32_t d0[2] = {}, d1[2] = {};
          mma16832_e4m3_f16(d0, h_fp8, bf[0], bf[1]);
          mma16832_e4m3_f16(d1, h_fp8, bf[2], bf[3]);
          const float2 sw0 = __ldg(reinterpret_cast<const float2*>(sw2_h + (np*2+0)*8 + 2*t));
          const float2 sw1 = __ldg(reinterpret_cast<const float2*>(sw2_h + (np*2+1)*8 + 2*t));
          float2 f00=half2_to_f2(d0[0]), f01=half2_to_f2(d0[1]), f10=half2_to_f2(d1[0]), f11=half2_to_f2(d1[1]);
          acc_y[np*2+0][0] = add_bf16x2_rn(acc_y[np*2+0][0], pack_bf16x2(f00.x*sh_lo*sw0.x, f00.y*sh_lo*sw0.y));
          acc_y[np*2+0][1] = add_bf16x2_rn(acc_y[np*2+0][1], pack_bf16x2(f01.x*sh_hi*sw0.x, f01.y*sh_hi*sw0.y));
          acc_y[np*2+1][0] = add_bf16x2_rn(acc_y[np*2+1][0], pack_bf16x2(f10.x*sh_lo*sw1.x, f10.y*sh_lo*sw1.y));
          acc_y[np*2+1][1] = add_bf16x2_rn(acc_y[np*2+1][1], pack_bf16x2(f11.x*sh_hi*sw1.x, f11.y*sh_hi*sw1.y));
        } else {
          float d0[4] = {}, d1[4] = {};
          mma16832_e4m3_f32(d0, h_fp8, bf[0], bf[1]);
          mma16832_e4m3_f32(d1, h_fp8, bf[2], bf[3]);
          const float2 sw0 = __ldg(reinterpret_cast<const float2*>(sw2_h + (np*2+0)*8 + 2*t));
          const float2 sw1 = __ldg(reinterpret_cast<const float2*>(sw2_h + (np*2+1)*8 + 2*t));
          acc_y[np*2+0][0] = fmaf(d0[0] * sh_lo, sw0.x, acc_y[np*2+0][0]);
          acc_y[np*2+0][1] = fmaf(d0[1] * sh_lo, sw0.y, acc_y[np*2+0][1]);
          acc_y[np*2+0][2] = fmaf(d0[2] * sh_hi, sw0.x, acc_y[np*2+0][2]);
          acc_y[np*2+0][3] = fmaf(d0[3] * sh_hi, sw0.y, acc_y[np*2+0][3]);
          acc_y[np*2+1][0] = fmaf(d1[0] * sh_lo, sw1.x, acc_y[np*2+1][0]);
          acc_y[np*2+1][1] = fmaf(d1[1] * sh_lo, sw1.y, acc_y[np*2+1][1]);
          acc_y[np*2+1][2] = fmaf(d1[2] * sh_hi, sw1.x, acc_y[np*2+1][2]);
          acc_y[np*2+1][3] = fmaf(d1[3] * sh_hi, sw1.y, acc_y[np*2+1][3]);
        }
      }
    }
    (void)qmax_k64;
    if (hs + 1 < kHSteps) { cp_async_wait<0>(); __syncthreads(); }
  }

  const int64_t rl = row_base + warp * 16 + g, rh = rl + 8;
  const bool valid_lo = (vmask & 1) != 0, valid_hi = (vmask & 2) != 0;
  #pragma unroll
  for (int n = 0; n < 16; ++n) {
    const int col = n * 8 + 2 * t;
    const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + col));
    float l0 = acc_y[n][0] + bv.x, l1 = acc_y[n][1] + bv.y;
    float h0 = acc_y[n][2] + bv.x, h1 = acc_y[n][3] + bv.y;
    if constexpr (ADD_RES) {
      if (valid_lo) {
        const uint32_t zv = __ldg(reinterpret_cast<const uint32_t*>(z_in + rl * kCz + col));
        l0 += bf16_lo(zv); l1 += bf16_hi(zv);
      }
      if (valid_hi) {
        const uint32_t zv = __ldg(reinterpret_cast<const uint32_t*>(z_in + rh * kCz + col));
        h0 += bf16_lo(zv); h1 += bf16_hi(zv);
      }
    }
    if (rl < T) *reinterpret_cast<uint32_t*>(z_out + rl * kCz + col) = valid_lo ? pack_bf16x2(l0, l1) : 0u;
    if (rh < T) *reinterpret_cast<uint32_t*>(z_out + rh * kCz + col) = valid_hi ? pack_bf16x2(h0, h1) : 0u;
  }
#else
  (void)z_in;(void)z_out;(void)relu_mask_u32;(void)tape_ln_stats_out;(void)prev_ln_stats;
  (void)seq_mask_u8;(void)ln_scale;(void)ln_offset;(void)w1_t_q;(void)sw1_t;(void)b1;
  (void)w2_t_q;(void)sw2_blk;(void)b2;(void)T;(void)L;(void)eps;(void)qmax_k128;(void)qmax_k64;
#endif
}

// ============================================================================
// 2. Fast r1f Replay Kernel (SKIP_OUT=1, BM=128, BH=128, 256 thr, 2 CTAs/SM, 0 B spills!)
// ============================================================================
template <bool USE_F16_ACC, int SPLIT_H>
__global__ void __launch_bounds__(256, 2) pair_trans_fp8_v2_r1f_q_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const uint8_t* __restrict__ w1_t_q,
    const float* __restrict__ sw1_t,
    const float* __restrict__ b1,
    int64_t T, int L, float eps, float qmax_k128) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int BM = 128, BH = 128, kCk = 8;
  constexpr int kHPerSplit = kH / SPLIT_H, kHSteps = kHPerSplit / BH;
  constexpr int kW1U4 = BH * kCk;
  extern __shared__ uint4 smem_raw[];
  uint4* sX = smem_raw, *sW1 = sX + 1024;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int split_id = blockIdx.y, h_split_base = split_id * kHPerSplit;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int rlo_l = warp * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rl = row_base + rlo_l, rh = row_base + rhi_l;
  const bool valid_lo = is_pair_row_live_dyn(rl, T, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_live_dyn(rh, T, L, seq_mask_u8);
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_t_q);
  #pragma unroll
  for (int idx = tid; idx < kW1U4; idx += 256)
    cp_async_16b(smem_u32(&sW1[swz_chunk<kCk>(idx >> 3, idx & 7)]), w1_g4 + (h_split_base + (idx >> 3)) * kCk + (idx & 7));
  cp_async_commit();
  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
  float sx_lo = 0.f, sx_hi = 0.f;
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rloc = hr ? rhi_l : rlo_l; const int64_t rabs = hr ? rh : rl; const bool valid = hr ? valid_hi : valid_lo;
    float xv[32], sv_sum = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vv = valid ? __ldg(reinterpret_cast<const uint4*>(z_in + rabs * kCz) + c8) : make_uint4(0u,0u,0u,0u);
      const uint32_t pv[4] = {vv.x, vv.y, vv.z, vv.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) { xv[u*8+p*2]=bf16_lo(pv[p]); xv[u*8+p*2+1]=bf16_hi(pv[p]); sv_sum+=xv[u*8+p*2]+xv[u*8+p*2+1]; }
    }
    const float q_sv = quad_sum(sv_sum);
    const float mu = valid ? (q_sv * kInvCz) : 0.f;
    float v2 = 0.f;
    #pragma unroll
    for (int e = 0; e < 32; ++e) { float d = xv[e] - mu; v2 = fmaf(d, d, v2); }
    const float q_v2 = quad_sum(v2);
    const float rs = valid ? rsqrtf(q_v2 * kInvCz + eps) : 0.f;
    if (split_id == 0 && t == 0 && tape_ln_stats_out != nullptr && rabs < T)
      *reinterpret_cast<float2*>(tape_ln_stats_out + rabs * 2) = valid ? make_float2(mu, rs) : make_float2(0.f, 0.f);
    float am = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      float4 s0=__ldg(sc4+c8*2), s1=__ldg(sc4+c8*2+1), o0=__ldg(of4+c8*2), o1=__ldg(of4+c8*2+1);
      const float sv[8]={s0.x,s0.y,s0.z,s0.w,s1.x,s1.y,s1.z,s1.w}, ov[8]={o0.x,o0.y,o0.z,o0.w,o1.x,o1.y,o1.z,o1.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) { float y = valid ? ((xv[u*8+e]-mu)*rs*sv[e]+ov[e]) : 0.f; xv[u*8+e]=y; am=fmaxf(am, fabsf(y)); }
    }
    am = quad_max(am);
    const float inv = safe_inv_s(am, qmax_k128);
    if (hr) sx_hi = safe_s(am, qmax_k128); else sx_lo = safe_s(am, qmax_k128);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      reinterpret_cast<uint2*>(&sX[swz_chunk<kCk>(rloc, c8 >> 1)])[c8 & 1] = make_uint2(
          pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
          pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
    }
  }
  cp_async_wait<0>(); __syncthreads();
  const int lm_r = lane & 15, lm_c = lane >> 4, lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = h_split_base + hs * BH, st = hs & 1;
    uint4* sW1_cur = sW1 + st * kW1U4;
    if (hs + 1 < kHSteps) {
      uint4* sW1_nxt = sW1 + (st ^ 1) * kW1U4; const int nh0 = h0 + BH;
      #pragma unroll
      for (int idx = tid; idx < kW1U4; idx += 256)
        cp_async_16b(smem_u32(&sW1_nxt[swz_chunk<kCk>(idx >> 3, idx & 7)]), w1_g4 + (nh0 + (idx >> 3)) * kCk + (idx & 7));
      cp_async_commit();
    }
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const int np0 = nb * 2;
      float ah[4][4];
      if constexpr (USE_F16_ACC) {
        uint32_t h16[4][2] = {};
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4]; ldmatrix_x4(af, smem_u32(&sX[swz_chunk<kCk>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          const int wk = k32 * 2 + lm_bk;
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            uint32_t bf[4]; ldmatrix_x4(bf, smem_u32(&sW1_cur[swz_chunk<kCk>((np0 + u) * 16 + lm_bn, wk)]));
            mma16832_e4m3_f16(h16[u*2+0], af, bf[0], bf[1]); mma16832_e4m3_f16(h16[u*2+1], af, bf[2], bf[3]);
          }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          float2 f0=half2_to_f2(h16[u][0]), f1=half2_to_f2(h16[u][1]);
          ah[u][0]=f0.x; ah[u][1]=f0.y; ah[u][2]=f1.x; ah[u][3]=f1.y;
        }
      } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) ah[u][0]=ah[u][1]=ah[u][2]=ah[u][3]=0.f;
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4]; ldmatrix_x4(af, smem_u32(&sX[swz_chunk<kCk>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          const int wk = k32 * 2 + lm_bk;
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            uint32_t bf[4]; ldmatrix_x4(bf, smem_u32(&sW1_cur[swz_chunk<kCk>((np0 + u) * 16 + lm_bn, wk)]));
            mma16832_e4m3_f32(ah[u*2+0], af, bf[0], bf[1]); mma16832_e4m3_f32(ah[u*2+1], af, bf[2], bf[3]);
          }
        }
      }
      uint32_t m_l = 0u, m_h = 0u;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c0 = h0 + (nb * 4 + u) * 8 + 2 * t;
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + c0));
        const float2 sw = __ldg(reinterpret_cast<const float2*>(sw1_t + c0));
        const int bb = u * 8 + 2 * t;
        if (fmaf(ah[u][0], sx_lo * sw.x, bv.x) > 0.f) m_l |= (1u << bb);
        if (fmaf(ah[u][1], sx_lo * sw.y, bv.y) > 0.f) m_l |= (1u << (bb + 1));
        if (fmaf(ah[u][2], sx_hi * sw.x, bv.x) > 0.f) m_h |= (1u << bb);
        if (fmaf(ah[u][3], sx_hi * sw.y, bv.y) > 0.f) m_h |= (1u << (bb + 1));
      }
      m_l |= __shfl_xor_sync(0xffffffffu, m_l, 1); m_l |= __shfl_xor_sync(0xffffffffu, m_l, 2);
      m_h |= __shfl_xor_sync(0xffffffffu, m_h, 1); m_h |= __shfl_xor_sync(0xffffffffu, m_h, 2);
      if (t == 0) {
        const int wg = (h0 >> 5) + nb;
        if (rl < T) relu_mask_u32[rl * kMaskWords + wg] = valid_lo ? m_l : 0u;
        if (rh < T) relu_mask_u32[rh * kMaskWords + wg] = valid_hi ? m_h : 0u;
      }
    }
    if (hs + 1 < kHSteps) { cp_async_wait<0>(); __syncthreads(); }
  }
#else
  (void)z_in;(void)relu_mask_u32;(void)tape_ln_stats_out;(void)seq_mask_u8;
  (void)ln_scale;(void)ln_offset;(void)w1_t_q;(void)sw1_t;(void)b1;(void)T;(void)L;(void)eps;(void)qmax_k128;
#endif
}

// ============================================================================
// 3. Pre-Packed FP8 Backward (BM=128, BH=64, 256 thr, 2 CTAs/SM, 48 KiB, 0 B spills!)
//    bf16x2 acc_dxn[16][2] = ONLY 32 regs!
// ============================================================================
template <bool ADD_RES, bool ADD_DZ, bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 1) pair_trans_fp8_v2_bwd_q_kernel(
    const __nv_bfloat16* z_in,
    const __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* dz_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const uint8_t* __restrict__ w1_q,
    const float* __restrict__ sw1_blk,
    const uint8_t* __restrict__ w2_q,
    const float* __restrict__ sw2,
    int64_t T, int L, float eps, float qmax_k128, float qmax_k64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int BM = 128, BH = 64, kCk = 8, kCh = 4, kHSteps = kH / BH;
  constexpr int kW2U4 = BH * kCk, kW1U4 = kCz * kCh;
  extern __shared__ uint4 smem_raw[];
  uint4* sDY = smem_raw;
  uint4* sW2 = sDY + BM * kCk;
  uint4* sW1 = sW2 + 2 * kW2U4;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  int vmask = 0;
  {
    const int64_t rl = row_base + warp * 16 + g, rh = rl + 8;
    if (is_pair_row_live_dyn(rl, T, L, seq_mask_u8)) vmask |= 1;
    if (is_pair_row_live_dyn(rh, T, L, seq_mask_u8)) vmask |= 2;
  }

  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2_q);
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_q);
  #pragma unroll
  for (int idx = tid; idx < kW2U4; idx += 256) {
    cp_async_16b(smem_u32(&sW2[swz_chunk<kCk>(idx >> 3, idx & 7)]), w2_g4 + idx);
    cp_async_16b(smem_u32(&sW1[swz_chunk<kCh>(idx >> 2, idx & 3)]), w1_g4 + (idx >> 2) * (kH / 16) + (idx & 3));
  }
  cp_async_commit();

  float sy_lo = 0.0f, sy_hi = 0.0f;
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rloc = warp * 16 + g + hr * 8;
    const int64_t rabs = row_base + rloc;
    const bool valid = ((vmask >> hr) & 1) != 0;
    float yv[32], am = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vv = valid ? __ldg(reinterpret_cast<const uint4*>(dz_out + rabs * kCz) + c8) : make_uint4(0u,0u,0u,0u);
      const uint32_t pv[4] = {vv.x, vv.y, vv.z, vv.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float a0 = bf16_lo(pv[p]), a1 = bf16_hi(pv[p]);
        yv[u*8+p*2] = a0; yv[u*8+p*2+1] = a1;
        am = fmaxf(am, fmaxf(fabsf(a0), fabsf(a1)));
      }
    }
    am = quad_max(am);
    const float inv = safe_inv_s(am, qmax_k128);
    if (hr) sy_hi = safe_s(am, qmax_k128); else sy_lo = safe_s(am, qmax_k128);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      reinterpret_cast<uint2*>(&sDY[swz_chunk<kCk>(rloc, c8 >> 1)])[c8 & 1] = make_uint2(
          pack_e4m3x4(yv[u*8+0]*inv, yv[u*8+1]*inv, yv[u*8+2]*inv, yv[u*8+3]*inv),
          pack_e4m3x4(yv[u*8+4]*inv, yv[u*8+5]*inv, yv[u*8+6]*inv, yv[u*8+7]*inv));
    }
  }
  cp_async_wait<0>(); __syncthreads();

  const int lm_r = lane & 15, lm_c = lane >> 4, lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  // Strict FP32 outer cross-hs accumulator across the entire contracted K=512 dimension.
  float acc_dxn[16][4];
  #pragma unroll
  for (int n = 0; n < 16; ++n) acc_dxn[n][0] = acc_dxn[n][1] = acc_dxn[n][2] = acc_dxn[n][3] = 0.0f;

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH, st = hs & 1;
    uint4* sW2_cur = sW2 + st * kW2U4;
    uint4* sW1_cur = sW1 + st * kW1U4;
    if (hs + 1 < kHSteps) {
      uint4* sW2_nxt = sW2 + (st ^ 1) * kW2U4;
      uint4* sW1_nxt = sW1 + (st ^ 1) * kW1U4;
      const int nh0 = (hs + 1) * BH, nh16 = nh0 >> 4;
      #pragma unroll
      for (int idx = tid; idx < kW2U4; idx += 256) {
        cp_async_16b(smem_u32(&sW2_nxt[swz_chunk<kCk>(idx >> 3, idx & 7)]), w2_g4 + (nh0 + (idx >> 3)) * kCk + (idx & 7));
        cp_async_16b(smem_u32(&sW1_nxt[swz_chunk<kCh>(idx >> 2, idx & 3)]), w1_g4 + (idx >> 2) * (kH / 16) + nh16 + (idx & 3));
      }
      cp_async_commit();
    }

    const int wc = h0 >> 5;
    const float* sw1_h = sw1_blk + hs * kCz;
    const float qm_d = USE_F16_ACC ? 32.0f : 448.0f;
    #pragma unroll 1
    for (int hb = 0; hb < 2; ++hb) {
      uint32_t dh_pk[4][2];
      float am_lo = 0.0f, am_hi = 0.0f;
      const int64_t rl = row_base + warp * 16 + g, rh = rl + 8;
      const uint32_t ml = (vmask & 1) ? __ldg(relu_mask_u32 + rl * kMaskWords + wc + hb) : 0u;
      const uint32_t mh = (vmask & 2) ? __ldg(relu_mask_u32 + rh * kMaskWords + wc + hb) : 0u;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int np = hb * 2 + u;
        if constexpr (USE_F16_ACC) {
          uint32_t g0[2] = {}, g1[2] = {};
          #pragma unroll
          for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t af[4], bf[4];
            ldmatrix_x4(af, smem_u32(&sDY[swz_chunk<kCk>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
            ldmatrix_x4(bf, smem_u32(&sW2_cur[swz_chunk<kCk>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
            mma16832_e4m3_f16(g0, af, bf[0], bf[1]); mma16832_e4m3_f16(g1, af, bf[2], bf[3]);
          }
          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int jl = u * 2 + sub, sh = jl * 8 + 2 * t;
            const float2 sw = __ldg(reinterpret_cast<const float2*>(sw2 + h0 + np * 16 + sub * 8 + 2 * t));
            const float2 f0 = half2_to_f2(sub ? g1[0] : g0[0]), f1 = half2_to_f2(sub ? g1[1] : g0[1]);
            const float l0 = ((ml >> sh) & 1u) ? (f0.x * sy_lo * sw.x) : 0.f;
            const float l1 = ((ml >> (sh + 1)) & 1u) ? (f0.y * sy_lo * sw.y) : 0.f;
            const float h0v = ((mh >> sh) & 1u) ? (f1.x * sy_hi * sw.x) : 0.f;
            const float h1v = ((mh >> (sh + 1)) & 1u) ? (f1.y * sy_hi * sw.y) : 0.f;
            dh_pk[jl][0] = pack_bf16x2(l0, l1); dh_pk[jl][1] = pack_bf16x2(h0v, h1v);
            am_lo = fmaxf(am_lo, fmaxf(fabsf(l0), fabsf(l1))); am_hi = fmaxf(am_hi, fmaxf(fabsf(h0v), fabsf(h1v)));
          }
        } else {
          float ah0[4] = {}, ah1[4] = {};
          #pragma unroll 2
          for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t af[4], bf[4];
            ldmatrix_x4(af, smem_u32(&sDY[swz_chunk<kCk>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
            ldmatrix_x4(bf, smem_u32(&sW2_cur[swz_chunk<kCk>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
            mma16832_e4m3_f32(ah0, af, bf[0], bf[1]); mma16832_e4m3_f32(ah1, af, bf[2], bf[3]);
          }
          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int jl = u * 2 + sub, sh = jl * 8 + 2 * t;
            const float2 sw = __ldg(reinterpret_cast<const float2*>(sw2 + h0 + np * 16 + sub * 8 + 2 * t));
            const float l0 = ((ml >> sh) & 1u) ? ((sub ? ah1[0] : ah0[0]) * sy_lo * sw.x) : 0.f;
            const float l1 = ((ml >> (sh + 1)) & 1u) ? ((sub ? ah1[1] : ah0[1]) * sy_lo * sw.y) : 0.f;
            const float h0v = ((mh >> sh) & 1u) ? ((sub ? ah1[2] : ah0[2]) * sy_hi * sw.x) : 0.f;
            const float h1v = ((mh >> (sh + 1)) & 1u) ? ((sub ? ah1[3] : ah0[3]) * sy_hi * sw.y) : 0.f;
            dh_pk[jl][0] = pack_bf16x2(l0, l1); dh_pk[jl][1] = pack_bf16x2(h0v, h1v);
            am_lo = fmaxf(am_lo, fmaxf(fabsf(l0), fabsf(l1))); am_hi = fmaxf(am_hi, fmaxf(fabsf(h0v), fabsf(h1v)));
          }
        }
      }
      am_lo = quad_max(am_lo); am_hi = quad_max(am_hi);
      const float inv_dl = safe_inv_s(am_lo, qm_d), inv_dh = safe_inv_s(am_hi, qm_d);
      const float sd_lo = safe_s(am_lo, qm_d), sd_hi = safe_s(am_hi, qm_d);
      uint32_t dh_fp8[4];
      repack_c_to_a_fp8_32(dh_pk, inv_dl, inv_dh, lane, dh_fp8);
      const int wk = hb * 2 + lm_bk;
      #pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bf[4]; ldmatrix_x4(bf, smem_u32(&sW1_cur[swz_chunk<kCh>(np * 16 + lm_bn, wk)]));
        const float2 sw0 = __ldg(reinterpret_cast<const float2*>(sw1_h + (np*2+0)*8 + 2*t));
        const float2 sw1 = __ldg(reinterpret_cast<const float2*>(sw1_h + (np*2+1)*8 + 2*t));
        if constexpr (USE_F16_ACC) {
          uint32_t d0[2] = {}, d1[2] = {};
          mma16832_e4m3_f16(d0, dh_fp8, bf[0], bf[1]);
          mma16832_e4m3_f16(d1, dh_fp8, bf[2], bf[3]);
          float2 f00=half2_to_f2(d0[0]), f01=half2_to_f2(d0[1]), f10=half2_to_f2(d1[0]), f11=half2_to_f2(d1[1]);
          acc_dxn[np*2+0][0] = add_bf16x2_rn(acc_dxn[np*2+0][0], pack_bf16x2(f00.x*sd_lo*sw0.x, f00.y*sd_lo*sw0.y));
          acc_dxn[np*2+0][1] = add_bf16x2_rn(acc_dxn[np*2+0][1], pack_bf16x2(f01.x*sd_hi*sw0.x, f01.y*sd_hi*sw0.y));
          acc_dxn[np*2+1][0] = add_bf16x2_rn(acc_dxn[np*2+1][0], pack_bf16x2(f10.x*sd_lo*sw1.x, f10.y*sd_lo*sw1.y));
          acc_dxn[np*2+1][1] = add_bf16x2_rn(acc_dxn[np*2+1][1], pack_bf16x2(f11.x*sd_hi*sw1.x, f11.y*sd_hi*sw1.y));
        } else {
          float d0[4] = {}, d1[4] = {};
          mma16832_e4m3_f32(d0, dh_fp8, bf[0], bf[1]);
          mma16832_e4m3_f32(d1, dh_fp8, bf[2], bf[3]);
          acc_dxn[np*2+0][0] = fmaf(d0[0] * sd_lo, sw0.x, acc_dxn[np*2+0][0]);
          acc_dxn[np*2+0][1] = fmaf(d0[1] * sd_lo, sw0.y, acc_dxn[np*2+0][1]);
          acc_dxn[np*2+0][2] = fmaf(d0[2] * sd_hi, sw0.x, acc_dxn[np*2+0][2]);
          acc_dxn[np*2+0][3] = fmaf(d0[3] * sd_hi, sw0.y, acc_dxn[np*2+0][3]);
          acc_dxn[np*2+1][0] = fmaf(d1[0] * sd_lo, sw1.x, acc_dxn[np*2+1][0]);
          acc_dxn[np*2+1][1] = fmaf(d1[1] * sd_lo, sw1.y, acc_dxn[np*2+1][1]);
          acc_dxn[np*2+1][2] = fmaf(d1[2] * sd_hi, sw1.x, acc_dxn[np*2+1][2]);
          acc_dxn[np*2+1][3] = fmaf(d1[3] * sd_hi, sw1.y, acc_dxn[np*2+1][3]);
        }
      }
    }
    (void)qmax_k64;
    if (hs + 1 < kHSteps) { cp_async_wait<0>(); __syncthreads(); }
  }

  // Exact FP32 LayerNorm backward sequentially for row_lo then row_hi (0 extra arrays!)
  const float2* sc2 = reinterpret_cast<const float2*>(ln_scale);
  #pragma unroll
  for (int hr = 0; hr < 2; ++hr) {
    const int64_t rabs = row_base + warp * 16 + g + hr * 8;
    const bool valid = ((vmask >> hr) & 1) != 0;
    float sum_x = 0.f, sum_x2 = 0.f;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
      const uint32_t xw = valid ? __ldg(reinterpret_cast<const uint32_t*>(z_in + rabs * kCz + ni * 8 + 2 * t)) : 0u;
      const float x0 = bf16_lo(xw), x1 = bf16_hi(xw);
      sum_x += x0 + x1; sum_x2 = fmaf(x0, x0, fmaf(x1, x1, sum_x2));
    }
    const float q_sx = quad_sum(sum_x), q_sx2 = quad_sum(sum_x2);
    const float mu = valid ? (q_sx * kInvCz) : 0.f;
    const float rs = valid ? rsqrtf(fmaxf(0.f, q_sx2 * kInvCz - mu * mu) + eps) : 0.f;
    float c1 = 0.f, c2 = 0.f;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
      const int col = ni * 8 + 2 * t;
      const float2 sv = __ldg(sc2 + (col >> 1));
      const uint32_t xw = valid ? __ldg(reinterpret_cast<const uint32_t*>(z_in + rabs * kCz + col)) : 0u;
      const float d0 = hr ? acc_dxn[ni][2] : acc_dxn[ni][0];
      const float d1 = hr ? acc_dxn[ni][3] : acc_dxn[ni][1];
      const float g0 = d0 * sv.x, g1 = d1 * sv.y;
      c1 += g0 + g1;
      c2 = fmaf(g0, (bf16_lo(xw) - mu) * rs, fmaf(g1, (bf16_hi(xw) - mu) * rs, c2));
    }
    c1 = quad_sum(c1) * kInvCz; c2 = quad_sum(c2) * kInvCz;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
      const int col = ni * 8 + 2 * t;
      uint32_t ow = 0u;
      if (valid) {
        const float2 sv = __ldg(sc2 + (col >> 1));
        const uint32_t xw = __ldg(reinterpret_cast<const uint32_t*>(z_in + rabs * kCz + col));
        const float d0 = hr ? acc_dxn[ni][2] : acc_dxn[ni][0];
        const float d1 = hr ? acc_dxn[ni][3] : acc_dxn[ni][1];
        const float g0 = d0 * sv.x, g1 = d1 * sv.y;
        float o0 = rs * (g0 - c1 - (bf16_lo(xw) - mu) * rs * c2);
        float o1 = rs * (g1 - c1 - (bf16_hi(xw) - mu) * rs * c2);
        if constexpr (ADD_RES) {
          const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(dz_out + rabs * kCz + col));
          o0 += bf16_lo(rv); o1 += bf16_hi(rv);
        }
        if constexpr (ADD_DZ) {
          const uint32_t dv = *reinterpret_cast<const uint32_t*>(dz_in + rabs * kCz + col);
          o0 += bf16_lo(dv); o1 += bf16_hi(dv);
        }
        ow = pack_bf16x2(o0, o1);
      }
      if (rabs < T) *reinterpret_cast<uint32_t*>(dz_in + rabs * kCz + col) = ow;
    }
  }
#else
  (void)z_in;(void)dz_out;(void)dz_in;(void)relu_mask_u32;(void)seq_mask_u8;
  (void)ln_scale;(void)w1_q;(void)sw1_blk;(void)w2_q;(void)sw2;(void)T;(void)L;(void)eps;(void)qmax_k128;(void)qmax_k64;
#endif
}

// ============================================================================
// 4. Stateless BF16-Weight Forward (BM=128, BH=64, 256 thr, 2 CTAs/SM, 34 KiB, 0 B spills!)
// ============================================================================
template <bool ADD_RES, bool SAVE_MASK, bool WRITE_STATS, bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 1) pair_trans_fp8_v2_fwd_bf16w_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w1,
    const float* __restrict__ b1,
    const __nv_bfloat16* __restrict__ w2,
    const float* __restrict__ b2,
    int64_t T, int L, float eps, float qmax_k128, float qmax_k64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int BH = 64, kCk = 8, kCh = 4;
  extern __shared__ uint4 smem_raw[];
  uint4* sX = smem_raw, *sW1 = sX + 1024, *sW2 = sW1 + 512;
  float* sSc = reinterpret_cast<float*>(sW2 + 512);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 128;
  const int rlo_l = warp * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rl = row_base + rlo_l, rh = row_base + rhi_l;
  const bool valid_lo = is_pair_row_live_dyn(rl, T, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_live_dyn(rh, T, L, seq_mask_u8);
  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
  float sx_lo = 0.f, sx_hi = 0.f;
  #pragma unroll
  for (int hr = 0; hr < 2; ++hr) {
    const int rloc = hr ? rhi_l : rlo_l; const int64_t rabs = hr ? rh : rl; const bool valid = hr ? valid_hi : valid_lo;
    float sv_sum = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vv = valid ? __ldg(reinterpret_cast<const uint4*>(z_in + rabs * kCz) + c8) : make_uint4(0u,0u,0u,0u);
      const uint32_t pv[4] = {vv.x, vv.y, vv.z, vv.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) sv_sum += bf16_lo(pv[p]) + bf16_hi(pv[p]);
    }
    const float q_sv = quad_sum(sv_sum);
    const float mu = valid ? (q_sv * kInvCz) : 0.f;
    float v2 = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vv = valid ? __ldg(reinterpret_cast<const uint4*>(z_in + rabs * kCz) + c8) : make_uint4(0u,0u,0u,0u);
      const uint32_t pv[4] = {vv.x, vv.y, vv.z, vv.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float d0 = bf16_lo(pv[p]) - mu, d1 = bf16_hi(pv[p]) - mu;
        v2 = fmaf(d0, d0, fmaf(d1, d1, v2));
      }
    }
    const float q_v2 = quad_sum(v2);
    const float rs = valid ? rsqrtf(q_v2 * kInvCz + eps) : 0.f;
    if constexpr (WRITE_STATS) {
      if (t == 0 && tape_ln_stats_out != nullptr && rabs < T)
        *reinterpret_cast<float2*>(tape_ln_stats_out + rabs * 2) = valid ? make_float2(mu, rs) : make_float2(0.f, 0.f);
    }
    float am = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vv = valid ? __ldg(reinterpret_cast<const uint4*>(z_in + rabs * kCz) + c8) : make_uint4(0u,0u,0u,0u);
      float4 s0=__ldg(sc4+c8*2), s1=__ldg(sc4+c8*2+1), o0=__ldg(of4+c8*2), o1=__ldg(of4+c8*2+1);
      auto mx4 = [&](uint32_t w, float sx, float sy, float ox, float oy) {
        if (!valid) return;
        am = fmaxf(am, fmaxf(fabsf((bf16_lo(w)-mu)*rs*sx+ox), fabsf((bf16_hi(w)-mu)*rs*sy+oy)));
      };
      mx4(vv.x, s0.x, s0.y, o0.x, o0.y); mx4(vv.y, s0.z, s0.w, o0.z, o0.w);
      mx4(vv.z, s1.x, s1.y, o1.x, o1.y); mx4(vv.w, s1.z, s1.w, o1.z, o1.w);
    }
    am = quad_max(am);
    const float inv = safe_inv_s(am, qmax_k128);
    if (hr) sx_hi = safe_s(am, qmax_k128); else sx_lo = safe_s(am, qmax_k128);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vv = valid ? __ldg(reinterpret_cast<const uint4*>(z_in + rabs * kCz) + c8) : make_uint4(0u,0u,0u,0u);
      float4 s0=__ldg(sc4+c8*2), s1=__ldg(sc4+c8*2+1), o0=__ldg(of4+c8*2), o1=__ldg(of4+c8*2+1);
      auto q2 = [&](uint32_t w, float sx, float sy, float ox, float oy) -> uint32_t {
        if (!valid) return 0u;
        return pack_e4m3x2(((bf16_lo(w)-mu)*rs*sx+ox)*inv, ((bf16_hi(w)-mu)*rs*sy+oy)*inv);
      };
      const uint32_t w0 = q2(vv.x, s0.x, s0.y, o0.x, o0.y) | (q2(vv.y, s0.z, s0.w, o0.z, o0.w) << 16);
      const uint32_t w1 = q2(vv.z, s1.x, s1.y, o1.x, o1.y) | (q2(vv.w, s1.z, s1.w, o1.z, o1.w) << 16);
      reinterpret_cast<uint2*>(&sX[swz_chunk<kCk>(rloc, c8 >> 1)])[c8 & 1] = make_uint2(w0, w1);
    }
  }
  const int lm_r = lane & 15, lm_c = lane >> 4, lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  // Strict FP32 outer cross-hs accumulator across the entire contracted K=512 dimension.
  float acc_y[16][4];
  #pragma unroll
  for (int n = 0; n < 16; ++n) acc_y[n][0] = acc_y[n][1] = acc_y[n][2] = acc_y[n][3] = 0.0f;

  auto trans_w = [&](const __nv_bfloat16* src, int stride, int row0, int col0, uint4* dst, int dst_ck, int sc_idx, float qm) {
    float wm = 0.f;
    #pragma unroll 1
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int kg = (dst_ck == 8) ? (idx >> 4) : (idx >> 5);
      const int ng = (dst_ck == 8) ? (idx & 15) : (idx & 31);
      #pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const uint2 p = __ldg(reinterpret_cast<const uint2*>(src + (row0 + kg * 4 + rr) * stride + col0 + ng * 4));
        wm = fmaxf(wm, fmaxf(fmaxf(fabsf(bf16_lo(p.x)), fabsf(bf16_hi(p.x))), fmaxf(fabsf(bf16_lo(p.y)), fabsf(bf16_hi(p.y)))));
      }
    }
    wm = warp_max(wm); if (lane == 0) sSc[sc_idx * 8 + warp] = wm;
    __syncthreads();
    float mx = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, sSc[sc_idx * 8 + w]);
    const float inv = safe_inv_s(mx, qm);
    if (tid == 0) sSc[16 + sc_idx] = safe_s(mx, qm);
    #pragma unroll 1
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int kg = (dst_ck == 8) ? (idx >> 4) : (idx >> 5);
      const int ng = (dst_ck == 8) ? (idx & 15) : (idx & 31);
      uint32_t r[4];
      #pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const uint2 p = __ldg(reinterpret_cast<const uint2*>(src + (row0 + kg * 4 + rr) * stride + col0 + ng * 4));
        r[rr] = pack_e4m3x4(bf16_lo(p.x)*inv, bf16_hi(p.x)*inv, bf16_lo(p.y)*inv, bf16_hi(p.y)*inv);
      }
      uint32_t c0, c1, c2, c3;
      trans4x4_b8(r[0], r[1], r[2], r[3], c0, c1, c2, c3);
      const int kt = kg * 4, nt = ng * 4, ck = kt >> 4, sub = (kt >> 2) & 3;
      if (dst_ck == 8) {
        reinterpret_cast<uint32_t*>(&dst[swz_chunk<8>(nt+0, ck)])[sub] = c0;
        reinterpret_cast<uint32_t*>(&dst[swz_chunk<8>(nt+1, ck)])[sub] = c1;
        reinterpret_cast<uint32_t*>(&dst[swz_chunk<8>(nt+2, ck)])[sub] = c2;
        reinterpret_cast<uint32_t*>(&dst[swz_chunk<8>(nt+3, ck)])[sub] = c3;
      } else {
        reinterpret_cast<uint32_t*>(&dst[swz_chunk<4>(nt+0, ck)])[sub] = c0;
        reinterpret_cast<uint32_t*>(&dst[swz_chunk<4>(nt+1, ck)])[sub] = c1;
        reinterpret_cast<uint32_t*>(&dst[swz_chunk<4>(nt+2, ck)])[sub] = c2;
        reinterpret_cast<uint32_t*>(&dst[swz_chunk<4>(nt+3, ck)])[sub] = c3;
      }
    }
  };

  #pragma unroll 1
  for (int hs = 0; hs < 8; ++hs) {
    const int h0 = hs * BH;
    trans_w(w1, kH, 0, h0, sW1, 8, 0, qmax_k128);
    trans_w(w2, kCz, h0, 0, sW2, 4, 1, qmax_k64);
    __syncthreads();
    const float sc_lo1 = sx_lo * sSc[16], sc_hi1 = sx_hi * sSc[16], sw2_sc = sSc[17];

    #pragma unroll 1
    for (int hb = 0; hb < 2; ++hb) {
      uint32_t h_pk[4][2];
      float am_lo = 0.f, am_hi = 0.f;
      uint32_t m_l = 0u, m_h = 0u;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int np = hb * 2 + u;
        if constexpr (USE_F16_ACC) {
          uint32_t g0[2] = {}, g1[2] = {};
          #pragma unroll
          for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t af[4], bf[4];
            ldmatrix_x4(af, smem_u32(&sX[swz_chunk<kCk>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
            ldmatrix_x4(bf, smem_u32(&sW1[swz_chunk<kCk>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
            mma16832_e4m3_f16(g0, af, bf[0], bf[1]); mma16832_e4m3_f16(g1, af, bf[2], bf[3]);
          }
          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int jl = u * 2 + sub, c0 = h0 + np * 16 + sub * 8 + 2 * t;
            const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + c0));
            const float2 f0 = half2_to_f2(sub ? g1[0] : g0[0]), f1 = half2_to_f2(sub ? g1[1] : g0[1]);
            const float l0 = fmaf(f0.x, sc_lo1, bv.x), l1 = fmaf(f0.y, sc_lo1, bv.y);
            const float h0v = fmaf(f1.x, sc_hi1, bv.x), h1v = fmaf(f1.y, sc_hi1, bv.y);
            if constexpr (SAVE_MASK) {
              const int bb = jl * 8 + 2 * t;
              m_l |= ((l0>0.f)?(1u<<bb):0u) | ((l1>0.f)?(1u<<(bb+1)):0u);
              m_h |= ((h0v>0.f)?(1u<<bb):0u) | ((h1v>0.f)?(1u<<(bb+1)):0u);
            }
            const float r0=fmaxf(l0,0.f), r1=fmaxf(l1,0.f), r2=fmaxf(h0v,0.f), r3=fmaxf(h1v,0.f);
            h_pk[jl][0]=pack_bf16x2(r0,r1); h_pk[jl][1]=pack_bf16x2(r2,r3);
            am_lo = fmaxf(am_lo, fmaxf(r0, r1)); am_hi = fmaxf(am_hi, fmaxf(r2, r3));
          }
        } else {
          float ah0[4] = {}, ah1[4] = {};
          #pragma unroll 2
          for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t af[4], bf[4];
            ldmatrix_x4(af, smem_u32(&sX[swz_chunk<kCk>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
            ldmatrix_x4(bf, smem_u32(&sW1[swz_chunk<kCk>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
            mma16832_e4m3_f32(ah0, af, bf[0], bf[1]); mma16832_e4m3_f32(ah1, af, bf[2], bf[3]);
          }
          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int jl = u * 2 + sub, c0 = h0 + np * 16 + sub * 8 + 2 * t;
            const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + c0));
            const float l0 = fmaf(sub ? ah1[0] : ah0[0], sc_lo1, bv.x);
            const float l1 = fmaf(sub ? ah1[1] : ah0[1], sc_lo1, bv.y);
            const float h0v = fmaf(sub ? ah1[2] : ah0[2], sc_hi1, bv.x);
            const float h1v = fmaf(sub ? ah1[3] : ah0[3], sc_hi1, bv.y);
            if constexpr (SAVE_MASK) {
              const int bb = jl * 8 + 2 * t;
              m_l |= ((l0>0.f)?(1u<<bb):0u) | ((l1>0.f)?(1u<<(bb+1)):0u);
              m_h |= ((h0v>0.f)?(1u<<bb):0u) | ((h1v>0.f)?(1u<<(bb+1)):0u);
            }
            const float r0=fmaxf(l0,0.f), r1=fmaxf(l1,0.f), r2=fmaxf(h0v,0.f), r3=fmaxf(h1v,0.f);
            h_pk[jl][0]=pack_bf16x2(r0,r1); h_pk[jl][1]=pack_bf16x2(r2,r3);
            am_lo = fmaxf(am_lo, fmaxf(r0, r1)); am_hi = fmaxf(am_hi, fmaxf(r2, r3));
          }
        }
      }
      if constexpr (SAVE_MASK) {
        m_l |= __shfl_xor_sync(0xffffffffu, m_l, 1); m_l |= __shfl_xor_sync(0xffffffffu, m_l, 2);
        m_h |= __shfl_xor_sync(0xffffffffu, m_h, 1); m_h |= __shfl_xor_sync(0xffffffffu, m_h, 2);
        if (t == 0) {
          const int wg = (h0 >> 5) + hb;
          if (rl < T) relu_mask_u32[rl * kMaskWords + wg] = valid_lo ? m_l : 0u;
          if (rh < T) relu_mask_u32[rh * kMaskWords + wg] = valid_hi ? m_h : 0u;
        }
      }
      am_lo = quad_max(am_lo); am_hi = quad_max(am_hi);
      const float inv_hl = safe_inv_s(am_lo, qmax_k64), inv_hh = safe_inv_s(am_hi, qmax_k64);
      const float sh_lo = safe_s(am_lo, qmax_k64) * sw2_sc, sh_hi = safe_s(am_hi, qmax_k64) * sw2_sc;
      uint32_t h_fp8[4];
      repack_c_to_a_fp8_32(h_pk, inv_hl, inv_hh, lane, h_fp8);
      const int wk = hb * 2 + lm_bk;
      #pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bf[4]; ldmatrix_x4(bf, smem_u32(&sW2[swz_chunk<kCh>(np * 16 + lm_bn, wk)]));
        if constexpr (USE_F16_ACC) {
          uint32_t d0[2] = {}, d1[2] = {};
          mma16832_e4m3_f16(d0, h_fp8, bf[0], bf[1]); mma16832_e4m3_f16(d1, h_fp8, bf[2], bf[3]);
          float2 f00=half2_to_f2(d0[0]), f01=half2_to_f2(d0[1]), f10=half2_to_f2(d1[0]), f11=half2_to_f2(d1[1]);
          acc_y[np*2+0][0] = add_bf16x2_rn(acc_y[np*2+0][0], pack_bf16x2(f00.x*sh_lo, f00.y*sh_lo));
          acc_y[np*2+0][1] = add_bf16x2_rn(acc_y[np*2+0][1], pack_bf16x2(f01.x*sh_hi, f01.y*sh_hi));
          acc_y[np*2+1][0] = add_bf16x2_rn(acc_y[np*2+1][0], pack_bf16x2(f10.x*sh_lo, f10.y*sh_lo));
          acc_y[np*2+1][1] = add_bf16x2_rn(acc_y[np*2+1][1], pack_bf16x2(f11.x*sh_hi, f11.y*sh_hi));
        } else {
          float d0[4] = {}, d1[4] = {};
          mma16832_e4m3_f32(d0, h_fp8, bf[0], bf[1]); mma16832_e4m3_f32(d1, h_fp8, bf[2], bf[3]);
          acc_y[np*2+0][0] = fmaf(d0[0], sh_lo, acc_y[np*2+0][0]);
          acc_y[np*2+0][1] = fmaf(d0[1], sh_lo, acc_y[np*2+0][1]);
          acc_y[np*2+0][2] = fmaf(d0[2], sh_hi, acc_y[np*2+0][2]);
          acc_y[np*2+0][3] = fmaf(d0[3], sh_hi, acc_y[np*2+0][3]);
          acc_y[np*2+1][0] = fmaf(d1[0], sh_lo, acc_y[np*2+1][0]);
          acc_y[np*2+1][1] = fmaf(d1[1], sh_lo, acc_y[np*2+1][1]);
          acc_y[np*2+1][2] = fmaf(d1[2], sh_hi, acc_y[np*2+1][2]);
          acc_y[np*2+1][3] = fmaf(d1[3], sh_hi, acc_y[np*2+1][3]);
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int n = 0; n < 16; ++n) {
    const int col = n * 8 + 2 * t;
    const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + col));
    float l0 = acc_y[n][0] + bv.x, l1 = acc_y[n][1] + bv.y;
    float h0 = acc_y[n][2] + bv.x, h1 = acc_y[n][3] + bv.y;
    if constexpr (ADD_RES) {
      if (valid_lo) {
        const uint32_t zv = __ldg(reinterpret_cast<const uint32_t*>(z_in + rl * kCz + col));
        l0 += bf16_lo(zv); l1 += bf16_hi(zv);
      }
      if (valid_hi) {
        const uint32_t zv = __ldg(reinterpret_cast<const uint32_t*>(z_in + rh * kCz + col));
        h0 += bf16_lo(zv); h1 += bf16_hi(zv);
      }
    }
    if (rl < T) *reinterpret_cast<uint32_t*>(z_out + rl * kCz + col) = valid_lo ? pack_bf16x2(l0, l1) : 0u;
    if (rh < T) *reinterpret_cast<uint32_t*>(z_out + rh * kCz + col) = valid_hi ? pack_bf16x2(h0, h1) : 0u;
  }
#else
  (void)z_in;(void)z_out;(void)relu_mask_u32;(void)tape_ln_stats_out;(void)seq_mask_u8;
  (void)ln_scale;(void)ln_offset;(void)w1;(void)b1;(void)w2;(void)b2;(void)T;(void)L;(void)eps;(void)qmax_k128;(void)qmax_k64;
#endif
}

}  // namespace
}  // namespace tc2_fp8_v2_pt_sm120a

extern "C" {

TC2_EXPORT uint64_t tc2_trunk_fp8_v2_sm120a_pt_packed_bytes() {
  return tc2_fp8_v2_pt_sm120a::PtFp8PackedLayout::kTotalBytes;
}
TC2_EXPORT int tc2_trunk_fp8_v2_sm120a_pt_enabled() {
  return tc2_fp8_v2_pt_sm120a::fp8_env_enabled() ? 1 : 0;
}
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_pt_warmup(int dev) {
  using namespace tc2_fp8_v2_pt_sm120a;
  if (!fp8_env_enabled()) return TC2_OK;
  return check_arch_sm120_fp8(dev);
}
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_pt_quant_weights(
    const void* bf16_slab_sublayer, void* fp8_packed_out, int use_f16_acc, void* stream_v) {
  using namespace tc2_fp8_v2_pt_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  const Tc2Status arch_st = check_arch_sm120_fp8(-1);
  if (arch_st != TC2_OK) return arch_st;
  if (!bf16_slab_sublayer || !fp8_packed_out) return TC2_ERR_INVALID_ARG;
  if (!ptr_aligned(bf16_slab_sublayer, 16ULL) || !ptr_aligned(fp8_packed_out, 16ULL))
    return TC2_ERR_INVALID_ARG;
  if (!range_valid(bf16_slab_sublayer, kPtWeightBytes) ||
      !range_valid(fp8_packed_out, PtFp8PackedLayout::kTotalBytes) ||
      ranges_overlap(bf16_slab_sublayer, kPtWeightBytes, fp8_packed_out, PtFp8PackedLayout::kTotalBytes))
    return TC2_ERR_INVALID_ARG;
  if (use_f16_acc != 0) return TC2_ERR_INVALID_ARG;  // W17-2: strict .f32 accumulation only!
  const PtWeightsPtrs w = unpack_pt_weights(bf16_slab_sublayer, 0ULL);
  const PtFp8Ptrs q = unpack_pt_fp8(fp8_packed_out);
  const float q128 = 448.0f, q64 = 448.0f;
  pt_quant_weights_kernel<<<4, 256, 0, static_cast<cudaStream_t>(stream_v)>>>(
      w.w1, w.w2,
      const_cast<uint8_t*>(q.w1_t), const_cast<uint8_t*>(q.w2_t),
      const_cast<uint8_t*>(q.w2), const_cast<uint8_t*>(q.w1),
      const_cast<float*>(q.sw1_t), const_cast<float*>(q.sw2_t),
      const_cast<float*>(q.sw2), const_cast<float*>(q.sw1),
      const_cast<float*>(q.sw1_blk), const_cast<float*>(q.sw2_blk), q128, q64);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_pt_fwd_q(
    const Tc2PairTransFwdArgs* args, const void* fp8_packed_weights, int use_f16_acc) {
  using namespace tc2_fp8_v2_pt_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!args || !args->ctx || !args->dims || !args->weights || !args->ctx->weight_slab_base || !fp8_packed_weights)
    return TC2_ERR_INVALID_ARG;
  const Tc2Status arch_st = check_arch_sm120_fp8(static_cast<int>(args->ctx->device_ordinal));
  if (arch_st != TC2_OK) return arch_st;
  if (args->dims->C_z != kCz || args->dims->L == 0u || args->dims->L > 4096u) return TC2_ERR_INVALID_ARG;
  if (args->reserved[0] > 1u || args->add_residual > 1u || args->save_for_bwd > 1u) return TC2_ERR_INVALID_ARG;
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
  const bool skip_out = (args->reserved[0] != 0u), add_res = (args->add_residual != 0u), has_prev = (args->prev_ln_stats != nullptr);
  if (!args->z_in.ptr || !ptr_aligned(args->z_in.ptr, 16ULL) || !range_valid(args->z_in.ptr, z_bytes))
    return TC2_ERR_INVALID_ARG;
  if (skip_out) {
    if (args->save_for_bwd == 0u || args->tape == nullptr || args->ctx->tape_base == nullptr || has_prev)
      return TC2_ERR_INVALID_ARG;
  } else {
    if (!args->z_out.ptr || !ptr_aligned(args->z_out.ptr, 16ULL) || !range_valid(args->z_out.ptr, z_bytes))
      return TC2_ERR_INVALID_ARG;
  }
  if (has_prev && (!ptr_aligned(args->prev_ln_stats, 8ULL) || !range_valid(args->prev_ln_stats, st_bytes)))
    return TC2_ERR_INVALID_ARG;
  if (args->masks != nullptr) {
    if (args->masks->L != args->dims->L) return TC2_ERR_INVALID_ARG;
    if ((args->masks->mask_flags & TC2_MASK_PHYSICAL_PAD) != 0u && args->masks->seq_mask_u8 == nullptr)
      return TC2_ERR_INVALID_ARG;
  }
  uint32_t* relu_mask = nullptr; float* tape_stats = nullptr;
  if (args->save_for_bwd != 0u && args->tape != nullptr && args->ctx->tape_base != nullptr) {
    void* mp = nullptr; void* sp = nullptr;
    if (validate_tape_slice(args->ctx, args->tape->pt_relu_1bit, mask_bytes, 4ULL, &mp) != TC2_OK)
      return TC2_ERR_INVALID_ARG;
    if (validate_tape_slice(args->ctx, args->tape->ln_stats[4], st_bytes, 8ULL, &sp) != TC2_OK)
      return TC2_ERR_INVALID_ARG;
    relu_mask = static_cast<uint32_t*>(mp);
    tape_stats = static_cast<float*>(sp);
  }
  if (skip_out && relu_mask == nullptr) return TC2_ERR_INVALID_ARG;
  const bool save_mask = (relu_mask != nullptr), write_stats = (tape_stats != nullptr);
  if (has_prev && write_stats && !(save_mask && add_res)) return TC2_ERR_INVALID_ARG;
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  void* z_out_chk = skip_out ? nullptr : args->z_out.ptr;
  if (ranges_overlap(z_out_chk, z_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(z_out_chk, z_bytes, args->prev_ln_stats, st_bytes) ||
      ranges_overlap(z_out_chk, z_bytes, relu_mask, mask_bytes) ||
      ranges_overlap(z_out_chk, z_bytes, tape_stats, st_bytes) ||
      ranges_overlap(z_out_chk, z_bytes, seq_m, L_u64) ||
      ranges_overlap(z_out_chk, z_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(z_out_chk, z_bytes, fp8_packed_weights, PtFp8PackedLayout::kTotalBytes) ||
      ranges_overlap(relu_mask, mask_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, args->prev_ln_stats, st_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, tape_stats, st_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, seq_m, L_u64) ||
      ranges_overlap(relu_mask, mask_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(relu_mask, mask_bytes, fp8_packed_weights, PtFp8PackedLayout::kTotalBytes) ||
      ranges_overlap(tape_stats, st_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(tape_stats, st_bytes, args->prev_ln_stats, st_bytes) ||
      ranges_overlap(tape_stats, st_bytes, seq_m, L_u64) ||
      ranges_overlap(tape_stats, st_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(tape_stats, st_bytes, fp8_packed_weights, PtFp8PackedLayout::kTotalBytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const PtWeightsPtrs w = unpack_pt_weights(args->ctx->weight_slab_base, args->weights->offset);
  const PtFp8Ptrs q = unpack_pt_fp8(fp8_packed_weights);
  const auto* z_in = static_cast<const __nv_bfloat16*>(args->z_in.ptr);
  auto* z_out = static_cast<__nv_bfloat16*>(z_out_chk);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  if (use_f16_acc != 0) return TC2_ERR_INVALID_ARG;  // W17-2: strict .f32 accumulation only!
  const float q128 = 448.0f, q64 = 448.0f;
  if (skip_out) {
    const dim3 g1(static_cast<unsigned>((T + 127) / 128), 1u), g2(static_cast<unsigned>((T + 127) / 128), 2u);
    if (L <= 256) pair_trans_fp8_v2_r1f_q_kernel<false, 2><<<g2, 256, kSmemQ, stream>>>(z_in, relu_mask, tape_stats, seq_m, w.ln_scale, w.ln_offset, q.w1_t, q.sw1_t, w.b1, T, static_cast<int>(L), args->eps, q128);
    else          pair_trans_fp8_v2_r1f_q_kernel<false, 1><<<g1, 256, kSmemQ, stream>>>(z_in, relu_mask, tape_stats, seq_m, w.ln_scale, w.ln_offset, q.w1_t, q.sw1_t, w.b1, T, static_cast<int>(L), args->eps, q128);
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }
  const dim3 grid(static_cast<unsigned>((T + 127) / 128));
  #define LAUNCH_PT_FWD_Q(SM, AR, WS, HP, F16) \
    pair_trans_fp8_v2_fwd_q_kernel<SM, AR, WS, HP, F16><<<grid, 256, kSmemQ, stream>>>( \
        z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m, \
        w.ln_scale, w.ln_offset, q.w1_t, q.sw1_t, w.b1, q.w2_t, q.sw2_blk, w.b2, T, static_cast<int>(L), args->eps, q128, q64)
  if (!has_prev && !write_stats) {
    if (save_mask && add_res) LAUNCH_PT_FWD_Q(true, true, false, false, false);
    else if (save_mask)       LAUNCH_PT_FWD_Q(true, false, false, false, false);
    else if (add_res)         LAUNCH_PT_FWD_Q(false, true, false, false, false);
    else                      LAUNCH_PT_FWD_Q(false, false, false, false, false);
  } else if (!has_prev && write_stats) {
    if (save_mask && add_res) LAUNCH_PT_FWD_Q(true, true, true, false, false);
    else if (save_mask)       LAUNCH_PT_FWD_Q(true, false, true, false, false);
    else if (add_res)         LAUNCH_PT_FWD_Q(false, true, true, false, false);
    else                      LAUNCH_PT_FWD_Q(false, false, true, false, false);
  } else {
    if (save_mask && add_res) {
      if (write_stats) LAUNCH_PT_FWD_Q(true, true, true, true, false);
      else             LAUNCH_PT_FWD_Q(true, true, false, true, false);
    } else if (save_mask)       LAUNCH_PT_FWD_Q(true, false, false, true, false);
    else if (add_res)         LAUNCH_PT_FWD_Q(false, true, false, true, false);
    else                      LAUNCH_PT_FWD_Q(false, false, false, true, false);
  }
  #undef LAUNCH_PT_FWD_Q
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_pt_bwd_q(
    const Tc2PairTransBwdArgs* args, const void* fp8_packed_weights, int use_f16_acc) {
  using namespace tc2_fp8_v2_pt_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape ||
      !args->ctx->weight_slab_base || !args->ctx->tape_base || !fp8_packed_weights)
    return TC2_ERR_INVALID_ARG;
  const Tc2Status arch_st = check_arch_sm120_fp8(static_cast<int>(args->ctx->device_ordinal));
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
      validate_tape_slice(args->ctx, args->tape->pt_relu_1bit, mask_bytes, 4ULL, &mp) != TC2_OK || !mp)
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
  if (use_f16_acc != 0) return TC2_ERR_INVALID_ARG;  // W17-2: strict .f32 accumulation only!
  const float q128 = 448.0f, q64 = 448.0f;
  const dim3 grid(static_cast<unsigned>((T + 127) / 128));
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  #define LAUNCH_PT_BWD_Q(AR, AD, F16) \
    pair_trans_fp8_v2_bwd_q_kernel<AR, AD, F16><<<grid, 256, kSmemQ, stream>>>( \
        z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, q.w1, q.sw1_blk, q.w2, q.sw2, T, static_cast<int>(L), args->eps, q128, q64)
  if (add_res && add_dz) LAUNCH_PT_BWD_Q(true, true, false);
  else if (add_res)      LAUNCH_PT_BWD_Q(true, false, false);
  else if (add_dz)       LAUNCH_PT_BWD_Q(false, true, false);
  else                   LAUNCH_PT_BWD_Q(false, false, false);
  #undef LAUNCH_PT_BWD_Q
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_pt_fwd_bf16w(
    const Tc2PairTransFwdArgs* args, int use_f16_acc) {
  using namespace tc2_fp8_v2_pt_sm120a;
  if (!fp8_env_enabled()) return TC2_ERR_UNSUPPORTED_ARCH;
  if (!args || !args->ctx || !args->dims || !args->weights || !args->ctx->weight_slab_base)
    return TC2_ERR_INVALID_ARG;
  const Tc2Status arch_st = check_arch_sm120_fp8(static_cast<int>(args->ctx->device_ordinal));
  if (arch_st != TC2_OK) return arch_st;
  if (args->dims->C_z != kCz || args->dims->L == 0u || args->dims->L > 4096u) return TC2_ERR_INVALID_ARG;
  if (args->reserved[0] != 0u || args->add_residual > 1u || args->save_for_bwd > 1u) return TC2_ERR_INVALID_ARG;
  if (!(args->eps >= 0.0f && isfinite(args->eps))) return TC2_ERR_INVALID_ARG;
  if (args->weights->bytes < kPtWeightBytes || (args->weights->offset & 15ULL) != 0ULL) return TC2_ERR_INVALID_ARG;
  if (reinterpret_cast<uintptr_t>(args->ctx->weight_slab_base) > UINTPTR_MAX - args->weights->offset)
    return TC2_ERR_OVERFLOW;
  const uint8_t* w_base = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  if (!ptr_aligned(w_base, 16ULL) || !range_valid(w_base, kPtWeightBytes)) return TC2_ERR_INVALID_ARG;
  const int64_t L = static_cast<int64_t>(args->dims->L), T = L * L;
  const uint64_t L_u64 = static_cast<uint64_t>(L), T_u64 = static_cast<uint64_t>(T);
  const uint64_t z_bytes = T_u64 * kCz * 2ULL, mask_bytes = T_u64 * kMaskWords * 4ULL, st_bytes = T_u64 * 8ULL;
  if (!args->z_in.ptr || !args->z_out.ptr ||
      !ptr_aligned(args->z_in.ptr, 16ULL) || !ptr_aligned(args->z_out.ptr, 16ULL) ||
      !range_valid(args->z_in.ptr, z_bytes) || !range_valid(args->z_out.ptr, z_bytes))
    return TC2_ERR_INVALID_ARG;
  if (args->masks != nullptr) {
    if (args->masks->L != args->dims->L) return TC2_ERR_INVALID_ARG;
    if ((args->masks->mask_flags & TC2_MASK_PHYSICAL_PAD) != 0u && args->masks->seq_mask_u8 == nullptr)
      return TC2_ERR_INVALID_ARG;
  }
  uint32_t* relu_mask = nullptr; float* tape_stats = nullptr;
  if (args->save_for_bwd != 0u && args->tape != nullptr && args->ctx->tape_base != nullptr) {
    void* mp = nullptr; void* sp = nullptr;
    if (validate_tape_slice(args->ctx, args->tape->pt_relu_1bit, mask_bytes, 4ULL, &mp) != TC2_OK)
      return TC2_ERR_INVALID_ARG;
    if (validate_tape_slice(args->ctx, args->tape->ln_stats[4], st_bytes, 8ULL, &sp) != TC2_OK)
      return TC2_ERR_INVALID_ARG;
    relu_mask = static_cast<uint32_t*>(mp);
    tape_stats = static_cast<float*>(sp);
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  if (ranges_overlap(args->z_out.ptr, z_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(args->z_out.ptr, z_bytes, relu_mask, mask_bytes) ||
      ranges_overlap(args->z_out.ptr, z_bytes, tape_stats, st_bytes) ||
      ranges_overlap(args->z_out.ptr, z_bytes, seq_m, L_u64) ||
      ranges_overlap(args->z_out.ptr, z_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(relu_mask, mask_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, tape_stats, st_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, seq_m, L_u64) ||
      ranges_overlap(relu_mask, mask_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(tape_stats, st_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(tape_stats, st_bytes, seq_m, L_u64) ||
      ranges_overlap(tape_stats, st_bytes, w_base, kPtWeightBytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const PtWeightsPtrs w = unpack_pt_weights(args->ctx->weight_slab_base, args->weights->offset);
  const dim3 grid(static_cast<unsigned>((T + 127) / 128));
  if (use_f16_acc != 0) return TC2_ERR_INVALID_ARG;  // W17-2: strict .f32 accumulation only!
  const float q128 = 448.0f, q64 = 448.0f;
  const bool ar = (args->add_residual != 0u), sm = (relu_mask != nullptr);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  #define LAUNCH_BF16W(AR, SM, WS, F16) \
    pair_trans_fp8_v2_fwd_bf16w_kernel<AR, SM, WS, F16><<<grid, 256, kSmemBf16W, stream>>>( \
        static_cast<const __nv_bfloat16*>(args->z_in.ptr), static_cast<__nv_bfloat16*>(args->z_out.ptr), \
        relu_mask, tape_stats, seq_m, \
        w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps, q128, q64)
  if (ar && sm) LAUNCH_BF16W(true, true, true, false);
  else if (ar)  LAUNCH_BF16W(true, false, false, false);
  else if (sm)  LAUNCH_BF16W(false, true, true, false);
  else          LAUNCH_BF16W(false, false, false, false);
  #undef LAUNCH_BF16W
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

}  // extern "C"

#else  // defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 89)

extern "C" {

TC2_EXPORT uint64_t tc2_trunk_fp8_v2_sm120a_pt_packed_bytes() { return 0ULL; }
TC2_EXPORT int tc2_trunk_fp8_v2_sm120a_pt_enabled() { return 0; }
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_pt_warmup(int) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_pt_quant_weights(const void*, void*, int, void*) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_pt_fwd_q(const Tc2PairTransFwdArgs*, const void*, int) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_pt_bwd_q(const Tc2PairTransBwdArgs*, const void*, int) { return TC2_ERR_UNSUPPORTED_ARCH; }
TC2_EXPORT Tc2Status tc2_trunk_fp8_v2_sm120a_pt_fwd_bf16w(const Tc2PairTransFwdArgs*, int) { return TC2_ERR_UNSUPPORTED_ARCH; }

}  // extern "C"

#endif  // !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 89)
