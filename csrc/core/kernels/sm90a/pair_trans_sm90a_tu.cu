// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Hopper (sm_90a) native SRAM-fused 1-bit-mask PairTransition (C_z=128, H=512).
// Uses Hopper WGMMA (wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16)
// in SS mode for GEMM1 (X_n/dY in SMEM) and RS mode for GEMM2 (H_act/dH_pre
// staying directly in accumulator->A registers with zero SMEM roundtrip!),
// with 128B-swizzled SMEM descriptors and cp.async double-buffering inside
// H100's 228 KiB per-SM SMEM (96 KiB/CTA -> 2 CTAs/SM, 256 threads/CTA, 0 B spills).
//
// Weight slab layout matches tc2_weight_layout.hpp PairTransSublayerLayout and
// weight_pack_tu.cu:pack_aux_sublayers raw copy-through in Haiku [in, out] order.
// TriMul and TriAttn use [out, in]. The PairTransition slab is 265,728 B, 256B-aligned.

#include "afm_env.hpp"
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <atomic>
#include <cstdlib>
#include <mutex>

#include "abi/tc2_arch_ops.h"
#include "abi/tc2_weights_abi.h"
#include "../../core/tc2_l2_pdl.cuh"

namespace tc2::trunk {
namespace {

constexpr int kCz = 128;
constexpr int kH = 512;
constexpr int kMaskWords = kH / 32;  // 16 uint32 per row (64 B)
constexpr float kInvCz = 1.0f / 128.0f;

constexpr uint64_t kOffLn = 0ULL;
constexpr uint64_t kOffW1 = 1024ULL;
constexpr uint64_t kOffB1 = kOffW1 + 131072ULL;
constexpr uint64_t kOffW2 = kOffB1 + 2048ULL;
constexpr uint64_t kOffB2 = kOffW2 + 131072ULL;
constexpr uint64_t kPtWeightBytes = kOffB2 + 512ULL;  // 265,728 B

static_assert(kPtWeightBytes == 265728ULL, "PairTransition weight slab size mismatch");

struct PtWeightsPtrs {
  const float* ln_scale;
  const float* ln_offset;
  const __nv_bfloat16* w1;
  const float* b1;
  const __nv_bfloat16* w2;
  const float* b2;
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

__device__ __forceinline__ float round_bf16_f32(float x) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;\n" : "=r"(r) : "f"(x));
  return __uint_as_float(r << 16);
}

__device__ __forceinline__ void cp_async_16b_z(uint32_t dst_smem, const void* src_gmem, bool pred) {
  uint32_t src_bytes = pred ? 16u : 0u;
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(dst_smem), "l"(src_gmem), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_16b(uint32_t dst_smem, const void* src_gmem) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;\n"
      :: "r"(dst_smem), "l"(src_gmem) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// 128B-swizzled chunk index for a 64-bf16 (128B = 8 x uint4) row stride.
__device__ __forceinline__ int swz64(int row, int c8) {
  return row * 8 + (c8 ^ (row & 7));
}

// 64B-swizzled chunk index for a 32-bf16 (64B = 4 x uint4) row stride (WGMMA SWIZZLE_64B).
__device__ __forceinline__ int swz32(int row, int c4) {
  return row * 4 + (c4 ^ ((row >> 1) & 3));
}

// Exact unsigned division for 1 <= L <= 2048 and 0 <= x < 2^30 (zero idiv in hot loops).
struct PtFastDiv {
  uint32_t d, mult, shift;
  __host__ static PtFastDiv make(int L) noexcept {
    const uint32_t u = static_cast<uint32_t>(L);
    if (u <= 1u) return {1u, 0u, 0u};
    if ((u & (u - 1u)) == 0u) {
      uint32_t sh = 0u;
      while ((1u << sh) < u) ++sh;
      return {u, 0u, sh};
    }
    const uint64_t nc = (1ULL << 30) - 1ULL;
    for (uint64_t p = 32ULL; p < 64ULL; ++p) {
      const uint64_t rem = ((1ULL << p) - 1ULL) % u;
      const uint64_t err = u - 1ULL - rem;
      if ((1ULL << p) > nc * err) {
        const uint64_t m = ((1ULL << p) + err) / u;
        if (m < (1ULL << 32)) {
          return {u, static_cast<uint32_t>(m), static_cast<uint32_t>(p - 32ULL)};
        }
      }
    }
    return {u, 1u, 0u};
  }
  __device__ __forceinline__ uint32_t div_u(uint32_t ux, uint32_t& rem) const noexcept {
    uint32_t q;
    if (mult == 0u) {
      q = ux >> shift;
      rem = ux & (d - 1u);
    } else if (mult == 1u) {
      q = ux / d;
      rem = ux - q * d;
    } else {
      q = __umulhi(ux, mult) >> shift;
      rem = ux - q * d;
    }
    return q;
  }
};

__device__ __forceinline__ bool is_pair_row_live_fd(
    int64_t r, int64_t T, PtFastDiv fdL, const uint8_t* __restrict__ seq_mask_u8) {
  if (r < 0 || r >= T) return false;
  if (seq_mask_u8 == nullptr) return true;
  uint32_t j = 0u;
  const uint32_t i = fdL.div_u(static_cast<uint32_t>(r), j);
  return (seq_mask_u8[i] != 0) && (seq_mask_u8[j] != 0);
}

__device__ __forceinline__ bool is_pair_row_valid(
    int64_t r, int64_t T, int L, const uint8_t* __restrict__ seq_mask_u8) {
  if (r >= T) return false;
  if (seq_mask_u8 == nullptr) return true;
  const int i = static_cast<int>(r / L);
  const int j = static_cast<int>(r - static_cast<int64_t>(i) * L);
  return (seq_mask_u8[i] != 0) && (seq_mask_u8[j] != 0);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)

// WGMMA matrix descriptor (PTX ISA, SWIZZLE_128B = 1).
__device__ __forceinline__ uint64_t make_wgmma_desc(
    uint32_t saddr, uint32_t lbo_bytes, uint32_t sbo_bytes, uint32_t swizzle = 1u) {
  uint64_t d = 0;
  d |= static_cast<uint64_t>((saddr >> 4) & 0x3fffu);
  d |= static_cast<uint64_t>((lbo_bytes >> 4) & 0x3fffu) << 16;
  d |= static_cast<uint64_t>((sbo_bytes >> 4) & 0x3fffu) << 32;
  d |= static_cast<uint64_t>(swizzle & 0x3u) << 62;
  return d;
}

__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_m64n64k16_ss(
    float (&d)[32], uint64_t desc_a, uint64_t desc_b, int scale_d) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      " %16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, p, 1, 1, %35, %36;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(TRANS_A), "n"(TRANS_B));
}

template <int TRANS_B>
__device__ __forceinline__ void wgmma_m64n64k16_rs(
    float (&d)[32], const uint32_t (&a)[4], uint64_t desc_b, int scale_d) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      " %16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1, %38;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "l"(desc_b), "r"(scale_d), "n"(TRANS_B));
}

// Note: for MN-major SWIZZLE_128B (trans_b=1, 64 bf16 = 128B row width in N):
//   Wait: PTX ISA defines for MN-major SWIZZLE_128B:
//     one row in SMEM holds 64 N-elements (128B), SBO = 8 * 128B = 1024B, LBO = 16B (unused/1 unit).
//     WAIT: verify k-step stride! In MN-major, k=0..15 spans 16 rows * 128B = 2048B.
//     AND WAIT: PTX ISA requires MN-major B operand row index to be N (contiguous) and stride to be K!
//     For K-major (trans_b=0, 64 bf16 = 128B row width in K):
//       lbo = 16, sbo = 1024, k_sub*32B inside 128B row, k_panel = 64 cols.
//     For MN-major (trans_b=1, 64 bf16 = 128B row width in N):
//       lbo = 16, sbo = 1024, k_step(16) = 16 * 128B = 2048B.
//   Let's also call fence.proxy.async.shared::cta after generic SMEM writes (LayerNorm)!
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ uint32_t add_bf16x2_rn(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t max_bf16x2_zero(uint32_t a) {
  uint32_t r, z = 0u;
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(z));
  return r;
}

__device__ __forceinline__ uint32_t bf16_gt0_bit(uint32_t h16) {
  return (((h16 & 0xffffu) - 1u) < 0x7f80u) ? 1u : 0u;
}

__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
  asm volatile(
      "st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
      :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template <int N>
__device__ __forceinline__ void pt_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ bool is_pair_row_live_u32(
    int64_t r, int64_t T, int L, const uint8_t* __restrict__ seq_mask_u8) {
  if (r < 0 || r >= T) return false;
  if (seq_mask_u8 == nullptr) return true;
  uint32_t ru = static_cast<uint32_t>(r);
  uint32_t Lu = static_cast<uint32_t>(L);
  uint32_t i = ru / Lu;
  uint32_t j = ru - i * Lu;
  return (seq_mask_u8[i] != 0) && (seq_mask_u8[j] != 0);
}

template <int TRANS_A, int TRANS_B, int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k16_ss_c(
    float (&d)[32], uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      " %16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, %34, 1, 1, %35, %36;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "n"(SCALE_D), "n"(TRANS_A), "n"(TRANS_B));
}

template <int TRANS_B, int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k16_rs_c(
    float (&d)[32], const uint32_t (&a)[4], uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      " %16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, %37, 1, 1, %38;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "l"(desc_b), "n"(SCALE_D), "n"(TRANS_B));
}

template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_m64n32k16_ss(
    float (&d)[16], uint64_t desc_a, uint64_t desc_b, int scale_d) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "%16, %17, p, 1, 1, %19, %20;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(TRANS_A), "n"(TRANS_B));
}

__device__ __forceinline__ void wg_bar_sync(int wg_id) {
  asm volatile("bar.sync %0, 128;\n" :: "r"(wg_id + 1) : "memory");
}

template <int TRANS_A, int TRANS_B, int SCALE_D>
__device__ __forceinline__ void wgmma_m64n32k16_ss_c(
    float (&d)[16], uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "%16, %17, %18, 1, 1, %19, %20;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(desc_a), "l"(desc_b), "n"(SCALE_D), "n"(TRANS_A), "n"(TRANS_B));
}

template <int TRANS_A, int TRANS_B, int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k16_ss_c(
    float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      " %16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      " %32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      " %48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "%64, %65, %66, 1, 1, %67, %68;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
        "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(desc_a), "l"(desc_b), "n"(SCALE_D), "n"(TRANS_A), "n"(TRANS_B));
}

template <int TRANS_B, int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k16_rs_c(
    float (&d)[64], const uint32_t (&a)[4], uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      " %16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      " %32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      " %48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, %68, %69, 1, 1, %70;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
        "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "l"(desc_b), "n"(SCALE_D), "n"(TRANS_B));
}

__device__ __forceinline__ void ln_row_64_sm90(
    uint4* sX0, uint4* sX1, uint32_t rb, uint32_t T, int L,
    const uint8_t* __restrict__ seq_mask_u8,
    int rlo_l, int rhi_l, int t,
    const float4* __restrict__ sc4, const float4* __restrict__ of4,
    float* __restrict__ stats_out, float eps, bool write_stats) {
  const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
  const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
  const bool vlo = is_pair_row_live_u32(static_cast<int64_t>(rlo), static_cast<int64_t>(T), L, seq_mask_u8);
  const bool vhi = is_pair_row_live_u32(static_cast<int64_t>(rhi), static_cast<int64_t>(T), L, seq_mask_u8);
  float sl = 0.0f, sh = 0.0f;
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sx = (p == 0) ? sX0 : sX1;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t;
      uint4 a = sx[swz64(rlo_l, c8)], b = sx[swz64(rhi_l, c8)];
      sl += bf16_lo(a.x) + bf16_hi(a.x) + bf16_lo(a.y) + bf16_hi(a.y) +
            bf16_lo(a.z) + bf16_hi(a.z) + bf16_lo(a.w) + bf16_hi(a.w);
      sh += bf16_lo(b.x) + bf16_hi(b.x) + bf16_lo(b.y) + bf16_hi(b.y) +
            bf16_lo(b.z) + bf16_hi(b.z) + bf16_lo(b.w) + bf16_hi(b.w);
    }
  }
  sl += __shfl_xor_sync(0xffffffffu, sl, 1); sl += __shfl_xor_sync(0xffffffffu, sl, 2);
  sh += __shfl_xor_sync(0xffffffffu, sh, 1); sh += __shfl_xor_sync(0xffffffffu, sh, 2);
  const float mlo = vlo ? (sl * kInvCz) : 0.0f;
  const float mhi = vhi ? (sh * kInvCz) : 0.0f;
  float vl = 0.0f, vh = 0.0f;
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sx = (p == 0) ? sX0 : sX1;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t;
      uint4 a = sx[swz64(rlo_l, c8)], b = sx[swz64(rhi_l, c8)];
      const uint32_t pl[4] = {a.x, a.y, a.z, a.w};
      const uint32_t ph[4] = {b.x, b.y, b.z, b.w};
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float d0 = bf16_lo(pl[q]) - mlo, d1 = bf16_hi(pl[q]) - mlo;
        const float d2 = bf16_lo(ph[q]) - mhi, d3 = bf16_hi(ph[q]) - mhi;
        vl += d0 * d0 + d1 * d1;
        vh += d2 * d2 + d3 * d3;
      }
    }
  }
  vl += __shfl_xor_sync(0xffffffffu, vl, 1); vl += __shfl_xor_sync(0xffffffffu, vl, 2);
  vh += __shfl_xor_sync(0xffffffffu, vh, 1); vh += __shfl_xor_sync(0xffffffffu, vh, 2);
  const float rsl = vlo ? rsqrtf(vl * kInvCz + eps) : 0.0f;
  const float rsh = vhi ? rsqrtf(vh * kInvCz + eps) : 0.0f;
  if (write_stats && t == 0 && stats_out != nullptr) {
    if (rlo < T) *reinterpret_cast<float2*>(stats_out + static_cast<size_t>(rlo) * 2) = vlo ? make_float2(mlo, rsl) : make_float2(0.0f, 0.0f);
    if (rhi < T) *reinterpret_cast<float2*>(stats_out + static_cast<size_t>(rhi) * 2) = vhi ? make_float2(mhi, rsh) : make_float2(0.0f, 0.0f);
  }
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sx = (p == 0) ? sX0 : sX1;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8l = u * 4 + t, c8g = p * 8 + c8l;
      uint4 a = sx[swz64(rlo_l, c8l)], b = sx[swz64(rhi_l, c8l)];
      const uint32_t pl[4] = {a.x, a.y, a.z, a.w};
      const uint32_t ph[4] = {b.x, b.y, b.z, b.w};
      float4 s0 = __ldg(sc4 + c8g * 2 + 0), s1 = __ldg(sc4 + c8g * 2 + 1);
      float4 o0 = __ldg(of4 + c8g * 2 + 0), o1 = __ldg(of4 + c8g * 2 + 1);
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
      uint32_t ol[4], oh[4];
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        ol[q] = pack_bf16x2(
            vlo ? ((bf16_lo(pl[q]) - mlo) * rsl * sv[2 * q] + ov[2 * q]) : 0.0f,
            vlo ? ((bf16_hi(pl[q]) - mlo) * rsl * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
        oh[q] = pack_bf16x2(
            vhi ? ((bf16_lo(ph[q]) - mhi) * rsh * sv[2 * q] + ov[2 * q]) : 0.0f,
            vhi ? ((bf16_hi(ph[q]) - mhi) * rsh * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
      }
      sx[swz64(rlo_l, c8l)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
      sx[swz64(rhi_l, c8l)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
    }
  }
}

// ============================================================================
// Hopper Forward Kernel: BM=128 (2 warpgroups x 64 rows), BH=32, 256 threads.
// Uses m64n32k16 SS for GEMM1 (acc_h[16], h_a[8] -> -24 regs -> 0 B spills!)
// and m64n64k16 RS for GEMM2 inside 80 KiB/CTA (2 CTAs/SM on H100 228 KiB).
// ============================================================================

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool SKIP_OUT = false>
__global__ void __launch_bounds__(256, 2) pair_trans_sm90a_fwd_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const float* __restrict__ prev_ln_stats,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w1,
    const float* __restrict__ b1,
    const __nv_bfloat16* __restrict__ w2,
    const float* __restrict__ b2,
    int64_t T,
    int L,
    float eps) {
  constexpr int BM = 128;
  constexpr int BH = 32;
  constexpr int kHSteps = kH / BH;  // 16

  extern __shared__ uint4 smem_raw[];
  // sX: 2 K-panels, each [128][64] bf16 = 1024 uint4 (16 KiB) -> 32 KiB
  uint4* sX0 = smem_raw;
  uint4* sX1 = sX0 + 1024;
  // sW1: 2 stages, each [128][32] padded to [128][64] swz64 = 1024 uint4 (16 KiB) -> 32 KiB
  uint4* sW1 = sX1 + 1024;
  // sW2: 2 stages, each 2 N-panels of [32][64] bf16 = 512 uint4 (8 KiB) -> 16 KiB (total 80 KiB!)
  uint4* sW2 = sW1 + 2048;

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;         // 0 or 1 (each WG owns 64 rows)
  const int warp_in_wg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_lo_loc = wg_id * 64 + warp_in_wg * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;

  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;
  const bool valid_lo = is_pair_row_valid(row_lo, T, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_valid(row_hi, T, L, seq_mask_u8);

  // 1. Async load X[128, 128] into 2 SWIZZLE_128B K-panels + prefetch W1 stage 0.
  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int64_t r_glob = row_base + r;
    const bool ok = is_pair_row_valid(r_glob, T, L, seq_mask_u8);
    const uint4* src = reinterpret_cast<const uint4*>(z_in + (ok ? r_glob : 0) * kCz) + c8;
    uint4* dst = (c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8));
    cp_async_16b_z(smem_u32(dst), src, ok);
  }
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);
  #pragma unroll 1
  for (int idx = tid; idx < 128 * 4; idx += 256) {
    const int k = idx >> 2;
    const int n8 = idx & 3;
    cp_async_16b(smem_u32(sW1 + swz64(k, n8)), w1_g4 + k * 64 + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  // 2. 2-pass SMEM LayerNorm on row_lo & row_hi (zero 32-reg xlo_p/xhi_p arrays -> 0 B spills!).
  float mean_lo = 0.0f, rstd_lo = 0.0f, mean_hi = 0.0f, rstd_hi = 0.0f;
  if constexpr (HAS_PREV_STATS) {
    if (valid_lo) {
      float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + row_lo * 2);
      mean_lo = st.x; rstd_lo = st.y;
    }
    if (valid_hi) {
      float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + row_hi * 2);
      mean_hi = st.x; rstd_hi = st.y;
    }
  } else {
    float s_lo = 0.0f, s_hi = 0.0f;
    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
      uint4* sx = (p == 0) ? sX0 : sX1;
      #pragma unroll 1
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        uint4 vlo = sx[swz64(row_lo_loc, c8)];
        uint4 vhi = sx[swz64(row_hi_loc, c8)];
        s_lo += bf16_lo(vlo.x) + bf16_hi(vlo.x) + bf16_lo(vlo.y) + bf16_hi(vlo.y) +
                bf16_lo(vlo.z) + bf16_hi(vlo.z) + bf16_lo(vlo.w) + bf16_hi(vlo.w);
        s_hi += bf16_lo(vhi.x) + bf16_hi(vhi.x) + bf16_lo(vhi.y) + bf16_hi(vhi.y) +
                bf16_lo(vhi.z) + bf16_hi(vhi.z) + bf16_lo(vhi.w) + bf16_hi(vhi.w);
      }
    }
    s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1);
    s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 2);
    s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1);
    s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 2);
    mean_lo = valid_lo ? (s_lo * kInvCz) : 0.0f;
    mean_hi = valid_hi ? (s_hi * kInvCz) : 0.0f;
    float v_lo = 0.0f, v_hi = 0.0f;
    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
      uint4* sx = (p == 0) ? sX0 : sX1;
      #pragma unroll 1
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        uint4 vlo = sx[swz64(row_lo_loc, c8)];
        uint4 vhi = sx[swz64(row_hi_loc, c8)];
        uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
        uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          float dl0 = bf16_lo(pl[q]) - mean_lo, dl1 = bf16_hi(pl[q]) - mean_lo;
          float dh0 = bf16_lo(ph[q]) - mean_hi, dh1 = bf16_hi(ph[q]) - mean_hi;
          v_lo += dl0 * dl0 + dl1 * dl1;
          v_hi += dh0 * dh0 + dh1 * dh1;
        }
      }
    }
    v_lo += __shfl_xor_sync(0xffffffffu, v_lo, 1);
    v_lo += __shfl_xor_sync(0xffffffffu, v_lo, 2);
    v_hi += __shfl_xor_sync(0xffffffffu, v_hi, 1);
    v_hi += __shfl_xor_sync(0xffffffffu, v_hi, 2);
    rstd_lo = valid_lo ? rsqrtf(v_lo * kInvCz + eps) : 0.0f;
    rstd_hi = valid_hi ? rsqrtf(v_hi * kInvCz + eps) : 0.0f;
  }

  if constexpr (WRITE_STATS) {
    if (t == 0 && tape_ln_stats_out != nullptr) {
      if (row_lo < T) {
        float2 st = valid_lo ? make_float2(mean_lo, rstd_lo) : make_float2(0.0f, 0.0f);
        *reinterpret_cast<float2*>(tape_ln_stats_out + row_lo * 2) = st;
      }
      if (row_hi < T) {
        float2 st = valid_hi ? make_float2(mean_hi, rstd_hi) : make_float2(0.0f, 0.0f);
        *reinterpret_cast<float2*>(tape_ln_stats_out + row_hi * 2) = st;
      }
    }
  }

  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
  #pragma unroll 1
  for (int p = 0; p < 2; ++p) {
    uint4* sx = (p == 0) ? sX0 : sX1;
    #pragma unroll 1
    for (int u = 0; u < 2; ++u) {
      const int c8_local = u * 4 + t;
      const int c8_glob = p * 8 + c8_local;
      uint4 vlo = sx[swz64(row_lo_loc, c8_local)];
      uint4 vhi = sx[swz64(row_hi_loc, c8_local)];
      uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
      uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
      float4 s0 = __ldg(sc4 + c8_glob * 2 + 0), s1 = __ldg(sc4 + c8_glob * 2 + 1);
      float4 o0 = __ldg(of4 + c8_glob * 2 + 0), o1 = __ldg(of4 + c8_glob * 2 + 1);
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
      uint32_t out_lo[4], out_hi[4];
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        out_lo[q] = pack_bf16x2(
            valid_lo ? ((bf16_lo(pl[q]) - mean_lo) * rstd_lo * sv[q * 2] + ov[q * 2]) : 0.0f,
            valid_lo ? ((bf16_hi(pl[q]) - mean_lo) * rstd_lo * sv[q * 2 + 1] + ov[q * 2 + 1]) : 0.0f);
        out_hi[q] = pack_bf16x2(
            valid_hi ? ((bf16_lo(ph[q]) - mean_hi) * rstd_hi * sv[q * 2] + ov[q * 2]) : 0.0f,
            valid_hi ? ((bf16_hi(ph[q]) - mean_hi) * rstd_hi * sv[q * 2 + 1] + ov[q * 2 + 1]) : 0.0f);
      }
      sx[swz64(row_lo_loc, c8_local)] = make_uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]);
      sx[swz64(row_hi_loc, c8_local)] = make_uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]);
    }
  }
  fence_proxy_async();
  __syncthreads();

  float acc_y0[SKIP_OUT ? 1 : 32], acc_y1[SKIP_OUT ? 1 : 32];
  if constexpr (!SKIP_OUT) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) { acc_y0[i] = 0.0f; acc_y1[i] = 0.0f; }
  }

  const uint32_t x0_base = smem_u32(sX0 + wg_id * 64 * 8);
  const uint32_t x1_base = smem_u32(sX1 + wg_id * 64 * 8);

  // Double-buffered loop over 16 tiles of BH=32.
  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int stage = hs & 1;
    const int h0 = hs * BH;
    uint4* sW1_cur = sW1 + stage * 1024;
    uint4* sW2_cur = sW2 + stage * 512;

    // Issue cp.async of W2[h0:h0+32, 0:128] as 2 N-panels of [32][64] (MN-major).
    if constexpr (!SKIP_OUT) {
      #pragma unroll 1
      for (int idx = tid; idx < 32 * 16; idx += 256) {
        const int k = idx >> 4;
        const int n8 = idx & 15;
        uint4* dst = (n8 < 8) ? (sW2_cur + swz64(k, n8)) : (sW2_cur + 256 + swz64(k, n8 - 8));
        cp_async_16b(smem_u32(dst), w2_g4 + (h0 + k) * 16 + n8);
      }
      cp_async_commit();
    }

    // --- GEMM1 (SS m64n32k16): H[64, 32] = X_n[64, 128] @ W1[128, 32] ---
    float acc_h[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc_h[i] = 0.0f;

    const uint32_t w1_base = smem_u32(sW1_cur);
    wgmma_fence();
    #pragma unroll 1
    for (int k16 = 0; k16 < 8; ++k16) {
      const uint32_t a_addr = ((k16 < 4) ? x0_base : x1_base) + static_cast<uint32_t>((k16 & 3) * 32);
      const uint32_t b_addr = w1_base + static_cast<uint32_t>(k16 * 2048);
      uint64_t da = make_wgmma_desc(a_addr, 16u, 1024u, 1u);
      uint64_t db = make_wgmma_desc(b_addr, 16u, 1024u, 1u);
      wgmma_m64n32k16_ss<0, 1>(acc_h, da, db, (k16 > 0) ? 1 : 0);
    }
    wgmma_commit();
    // Wait for both prior GEMM2(hs-1) (if in flight) and current GEMM1(hs).
    // Overlaps GEMM2(hs-1) with GEMM1(hs) and W2 cp.async with zero extra SMEM/regs!
    wgmma_wait<0>();

    // --- BF16 dot1 + b1 -> BF16 ReLU -> 1-bit mask + RS A-operand registers ---
    uint32_t h_a[2][4];
    uint32_t m_lo = 0u, m_hi = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = h0 + j * 8 + 2 * t;
      const float b0 = round_bf16_f32(__ldg(b1 + c0));
      const float b1v = round_bf16_f32(__ldg(b1 + c0 + 1));
      float p0 = round_bf16_f32(round_bf16_f32(acc_h[j * 4 + 0]) + b0);
      float p1 = round_bf16_f32(round_bf16_f32(acc_h[j * 4 + 1]) + b1v);
      float p2 = round_bf16_f32(round_bf16_f32(acc_h[j * 4 + 2]) + b0);
      float p3 = round_bf16_f32(round_bf16_f32(acc_h[j * 4 + 3]) + b1v);
      uint32_t a0 = (p0 > 0.0f) ? 1u : 0u;
      uint32_t a1 = (p1 > 0.0f) ? 1u : 0u;
      uint32_t a2 = (p2 > 0.0f) ? 1u : 0u;
      uint32_t a3 = (p3 > 0.0f) ? 1u : 0u;
      if constexpr (SAVE_MASK) {
        const int sh = j * 8 + 2 * t;
        m_lo |= (a0 << sh) | (a1 << (sh + 1));
        m_hi |= (a2 << sh) | (a3 << (sh + 1));
      }
      if constexpr (!SKIP_OUT) {
        const int kt = j >> 1;
        uint32_t lo2 = pack_bf16x2(a0 ? p0 : 0.0f, a1 ? p1 : 0.0f);
        uint32_t hi2 = pack_bf16x2(a2 ? p2 : 0.0f, a3 ? p3 : 0.0f);
        if ((j & 1) == 0) { h_a[kt][0] = lo2; h_a[kt][1] = hi2; }
        else              { h_a[kt][2] = lo2; h_a[kt][3] = hi2; }
      }
    }

    if constexpr (SAVE_MASK) {
      m_lo |= __shfl_xor_sync(0xffffffffu, m_lo, 1);
      m_lo |= __shfl_xor_sync(0xffffffffu, m_lo, 2);
      m_hi |= __shfl_xor_sync(0xffffffffu, m_hi, 1);
      m_hi |= __shfl_xor_sync(0xffffffffu, m_hi, 2);
      if (t == 0) {
        const int wg_col = h0 >> 5;
        if (row_lo < T) relu_mask_u32[row_lo * kMaskWords + wg_col] = valid_lo ? m_lo : 0u;
        if (row_hi < T) relu_mask_u32[row_hi * kMaskWords + wg_col] = valid_hi ? m_hi : 0u;
      }
    }

    if constexpr (!SKIP_OUT) {
      cp_async_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }

    if (hs + 1 < kHSteps) {
      uint4* sW1_nxt = sW1 + (stage ^ 1) * 1024;
      const int n8_base = ((hs + 1) * BH) >> 3;
      #pragma unroll 1
      for (int idx = tid; idx < 128 * 4; idx += 256) {
        const int k = idx >> 2;
        const int n8 = idx & 3;
        cp_async_16b(smem_u32(sW1_nxt + swz64(k, n8)), w1_g4 + k * 64 + n8_base + n8);
      }
      cp_async_commit();
    }

    // --- GEMM2 (RS m64n64k16): Y[64, 128] += H_act[64, 32] @ W2[32, 128] ---
    if constexpr (!SKIP_OUT) {
      const uint32_t w2_p0 = smem_u32(sW2_cur);
      const uint32_t w2_p1 = smem_u32(sW2_cur + 256);
      wgmma_fence();
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t off = static_cast<uint32_t>(kt * 2048);
        uint64_t db0 = make_wgmma_desc(w2_p0 + off, 16u, 1024u, 1u);
        uint64_t db1 = make_wgmma_desc(w2_p1 + off, 16u, 1024u, 1u);
        wgmma_m64n64k16_rs<1>(acc_y0, h_a[kt], db0, 1);
        wgmma_m64n64k16_rs<1>(acc_y1, h_a[kt], db1, 1);
      }
      wgmma_commit();
      // Leave GEMM2(hs) in flight to overlap with W2(hs+1) cp.async + GEMM1(hs+1)!
    }

    if (hs + 1 < kHSteps) {
      cp_async_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }
  if constexpr (SKIP_OUT) {
    (void)b2; (void)z_out; (void)w2_g4; (void)sW2;
    return;
  } else {
  wgmma_wait<0>();

  // 3. Epilogue: stage BF16 dot2 + b2 into swz64 sX0/sX1 (ZERO bank conflicts + coalesced uint4!).
  __syncthreads();
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sp = (p == 0) ? sX0 : sX1;
    float (&ay)[32] = (p == 0) ? acc_y0 : acc_y1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = p * 64 + j * 8 + 2 * t;
      const float bv0 = round_bf16_f32(__ldg(b2 + col));
      const float bv1 = round_bf16_f32(__ldg(b2 + col + 1));
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_lo_loc, j)]) + t) = pack_bf16x2(
          round_bf16_f32(round_bf16_f32(ay[j * 4 + 0]) + bv0),
          round_bf16_f32(round_bf16_f32(ay[j * 4 + 1]) + bv1));
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_hi_loc, j)]) + t) = pack_bf16x2(
          round_bf16_f32(round_bf16_f32(ay[j * 4 + 2]) + bv0),
          round_bf16_f32(round_bf16_f32(ay[j * 4 + 3]) + bv1));
    }
  }
  __syncthreads();
  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int64_t rg = row_base + r;
    if (rg >= T) continue;
    const bool ok = is_pair_row_valid(rg, T, L, seq_mask_u8);
    if (!ok) {
      *reinterpret_cast<uint4*>(z_out + rg * kCz + c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
    } else {
      uint4 ov = (c8 < 8) ? sX0[swz64(r, c8)] : sX1[swz64(r, c8 - 8)];
      if constexpr (ADD_RES) {
        const uint4 rv = *reinterpret_cast<const uint4*>(z_in + rg * kCz + c8 * 8);
        ov = make_uint4(
            pack_bf16x2(bf16_lo(rv.x) + bf16_lo(ov.x), bf16_hi(rv.x) + bf16_hi(ov.x)),
            pack_bf16x2(bf16_lo(rv.y) + bf16_lo(ov.y), bf16_hi(rv.y) + bf16_hi(ov.y)),
            pack_bf16x2(bf16_lo(rv.z) + bf16_lo(ov.z), bf16_hi(rv.z) + bf16_hi(ov.z)),
            pack_bf16x2(bf16_lo(rv.w) + bf16_lo(ov.w), bf16_hi(rv.w) + bf16_hi(ov.w)));
      }
      *reinterpret_cast<uint4*>(z_out + rg * kCz + c8 * 8) = ov;
    }
  }
  }
}

// Hopper Backward Kernel using BH=32 (m64n32k16 SS -> 16 regs for acc_dh, 8 regs for dh_a,
// K-major W2^T / W1^T -> trans_b=0, <= 128 regs, 2 CTAs/SM, 0 B spills!).
template <bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2) pair_trans_sm90a_bwd_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* dz_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    int64_t T,
    int L,
    float eps) {
  constexpr int BM = 128;
  constexpr int BH = 32;
  constexpr int kHSteps = kH / BH;  // 16

  extern __shared__ uint4 smem_raw[];
  uint4* sDY0 = smem_raw;       // 1024 uint4 (16 KiB)
  uint4* sDY1 = sDY0 + 1024;    // 1024 uint4 (16 KiB)
  uint4* sW2 = sDY1 + 1024;     // 2 stages x 512 uint4 (16 KiB)
  uint4* sW1 = sW2 + 1024;      // 2 stages x 1024 uint4 (32 KiB)

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int warp_in_wg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_lo_loc = wg_id * 64 + warp_in_wg * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;

  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;
  const bool valid_lo = is_pair_row_valid(row_lo, T, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_valid(row_hi, T, L, seq_mask_u8);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int64_t r_glob = row_base + r;
    const bool ok = is_pair_row_valid(r_glob, T, L, seq_mask_u8);
    const uint4* src = reinterpret_cast<const uint4*>(dz_out + (ok ? r_glob : 0) * kCz) + c8;
    uint4* dst = (c8 < 8) ? (sDY0 + swz64(r, c8)) : (sDY1 + swz64(r, c8 - 8));
    cp_async_16b_z(smem_u32(dst), src, ok);
  }
  #pragma unroll 1
  for (int idx = tid; idx < 32 * 16; idx += 256) {
    const int h = idx >> 4;
    const int c8 = idx & 15;
    uint4* dst = (c8 < 8) ? (sW2 + swz64(h, c8)) : (sW2 + 256 + swz64(h, c8 - 8));
    cp_async_16b(smem_u32(dst), w2_g4 + h * 16 + c8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  float acc_dxn0[32], acc_dxn1[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) { acc_dxn0[i] = 0.0f; acc_dxn1[i] = 0.0f; }

  const uint32_t dy0_base = smem_u32(sDY0 + wg_id * 64 * 8);
  const uint32_t dy1_base = smem_u32(sDY1 + wg_id * 64 * 8);

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int stage = hs & 1;
    const int h0 = hs * BH;
    uint4* sW2_cur = sW2 + stage * 512;
    uint4* sW1_cur = sW1 + stage * 1024;

    const int h8_base = h0 >> 3;
    #pragma unroll 1
    for (int idx = tid; idx < 128 * 4; idx += 256) {
      const int c = idx >> 2;
      const int h8 = idx & 3;
      uint4* dst = (c < 64) ? (sW1_cur + swz64(c, h8)) : (sW1_cur + 512 + swz64(c - 64, h8));
      cp_async_16b(smem_u32(dst), w1_g4 + c * 64 + h8_base + h8);
    }
    cp_async_commit();

    // --- GEMM2_T (SS m64n32k16): dH[64, 32] = dY[64, 128] @ W2[32, 128]^T ---
    float acc_dh[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc_dh[i] = 0.0f;
    const uint32_t w2_p0 = smem_u32(sW2_cur);
    const uint32_t w2_p1 = smem_u32(sW2_cur + 256);
    wgmma_fence();
    #pragma unroll 1
    for (int k16 = 0; k16 < 8; ++k16) {
      const uint32_t off = static_cast<uint32_t>((k16 & 3) * 32);
      const uint32_t a_addr = ((k16 < 4) ? dy0_base : dy1_base) + off;
      const uint32_t b_addr = ((k16 < 4) ? w2_p0 : w2_p1) + off;
      uint64_t da = make_wgmma_desc(a_addr, 16u, 1024u, 1u);
      uint64_t db = make_wgmma_desc(b_addr, 16u, 1024u, 1u);
      wgmma_m64n32k16_ss<0, 0>(acc_dh, da, db, (k16 > 0) ? 1 : 0);
    }
    wgmma_commit();
    wgmma_wait<0>();

    const int wg_col = h0 >> 5;
    const uint32_t ml = valid_lo ? __ldg(relu_mask_u32 + row_lo * kMaskWords + wg_col) : 0u;
    const uint32_t mh = valid_hi ? __ldg(relu_mask_u32 + row_hi * kMaskWords + wg_col) : 0u;
    uint32_t dh_a[2][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int sh = j * 8 + 2 * t;
      uint32_t lo2 = pack_bf16x2(
          ((ml >> sh) & 1u) ? round_bf16_f32(acc_dh[j * 4 + 0]) : 0.0f,
          ((ml >> (sh + 1)) & 1u) ? round_bf16_f32(acc_dh[j * 4 + 1]) : 0.0f);
      uint32_t hi2 = pack_bf16x2(
          ((mh >> sh) & 1u) ? round_bf16_f32(acc_dh[j * 4 + 2]) : 0.0f,
          ((mh >> (sh + 1)) & 1u) ? round_bf16_f32(acc_dh[j * 4 + 3]) : 0.0f);
      const int kt = j >> 1;
      if ((j & 1) == 0) { dh_a[kt][0] = lo2; dh_a[kt][1] = hi2; }
      else              { dh_a[kt][2] = lo2; dh_a[kt][3] = hi2; }
    }

    cp_async_wait<0>();
    fence_proxy_async();
    __syncthreads();

    if (hs + 1 < kHSteps) {
      uint4* sW2_nxt = sW2 + (stage ^ 1) * 512;
      const int h_next = (hs + 1) * BH;
      #pragma unroll 1
      for (int idx = tid; idx < 32 * 16; idx += 256) {
        const int h = idx >> 4;
        const int c8 = idx & 15;
        uint4* dst = (c8 < 8) ? (sW2_nxt + swz64(h, c8)) : (sW2_nxt + 256 + swz64(h, c8 - 8));
        cp_async_16b(smem_u32(dst), w2_g4 + (h_next + h) * 16 + c8);
      }
      cp_async_commit();
    }

    // --- GEMM1_T (RS m64n64k16): dXn[64, 128] += dH_pre[64, 32] @ W1[128, 32]^T ---
    const uint32_t w1_p0 = smem_u32(sW1_cur);
    const uint32_t w1_p1 = smem_u32(sW1_cur + 512);
    wgmma_fence();
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const uint32_t off = static_cast<uint32_t>(kt * 32);
      uint64_t db0 = make_wgmma_desc(w1_p0 + off, 16u, 1024u, 1u);
      uint64_t db1 = make_wgmma_desc(w1_p1 + off, 16u, 1024u, 1u);
      wgmma_m64n64k16_rs<0>(acc_dxn0, dh_a[kt], db0, 1);
      wgmma_m64n64k16_rs<0>(acc_dxn1, dh_a[kt], db1, 1);
    }
    wgmma_commit();
    // Leave GEMM1_T(hs) in flight to overlap with W1(hs+1) cp.async + GEMM2_T(hs+1)!

    if (hs + 1 < kHSteps) {
      cp_async_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }
  wgmma_wait<0>();

  // Exact FP32 LayerNorm backward (stage dXn into swz64 sDY0/sDY1 -> 0 bank conflicts!).
  __syncthreads();
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sp = (p == 0) ? sDY0 : sDY1;
    float (&ad)[32] = (p == 0) ? acc_dxn0 : acc_dxn1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_lo_loc, j)]) + t) =
          pack_bf16x2(ad[j * 4 + 0], ad[j * 4 + 1]);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_hi_loc, j)]) + t) =
          pack_bf16x2(ad[j * 4 + 2], ad[j * 4 + 3]);
    }
  }
  __syncthreads();

  const int ln_c8 = tid & 15;
  const int ln_r0 = tid >> 4;
  const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  #pragma unroll 1
  for (int rr = ln_r0; rr < BM; rr += 16) {
    const int64_t r_glob = row_base + rr;
    if (r_glob >= T) continue;
    const bool ok = is_pair_row_valid(r_glob, T, L, seq_mask_u8);
    if (!ok) {
      *reinterpret_cast<uint4*>(dz_in + r_glob * kCz + ln_c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4 xv = *reinterpret_cast<const uint4*>(z_in + r_glob * kCz + ln_c8 * 8);
    const uint4 dv = (ln_c8 < 8) ? sDY0[swz64(rr, ln_c8)] : sDY1[swz64(rr, ln_c8 - 8)];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    float xf[8], gs[8];
    float sum = 0.0f;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + ln_c8 * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + ln_c8 * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      sum += xf[e];
      gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e];
    }
    sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
    sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
    const float mean = sum * kInvCz;
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
    var += __shfl_xor_sync(hw_mask, var, 1); var += __shfl_xor_sync(hw_mask, var, 2);
    var += __shfl_xor_sync(hw_mask, var, 4); var += __shfl_xor_sync(hw_mask, var, 8);
    const float rstd = rsqrtf(var * kInvCz + eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float xh = xf[e] * rstd; xf[e] = xh;
      c1 += gs[e]; c2 += gs[e] * xh;
    }
    c1 += __shfl_xor_sync(hw_mask, c1, 1); c1 += __shfl_xor_sync(hw_mask, c1, 2);
    c1 += __shfl_xor_sync(hw_mask, c1, 4); c1 += __shfl_xor_sync(hw_mask, c1, 8);
    c2 += __shfl_xor_sync(hw_mask, c2, 1); c2 += __shfl_xor_sync(hw_mask, c2, 2);
    c2 += __shfl_xor_sync(hw_mask, c2, 4); c2 += __shfl_xor_sync(hw_mask, c2, 8);
    c1 *= kInvCz; c2 *= kInvCz;
    float out_f[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) out_f[e] = round_bf16_f32(rstd * (gs[e] - c1 - xf[e] * c2));
    if constexpr (ADD_RES) {
      const uint4 rv = *reinterpret_cast<const uint4*>(dz_out + r_glob * kCz + ln_c8 * 8);
      const uint32_t rp[4] = {rv.x, rv.y, rv.z, rv.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_f[e] = round_bf16_f32((((e & 1) == 0) ? bf16_lo(rp[e >> 1]) : bf16_hi(rp[e >> 1])) + out_f[e]);
      }
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + r_glob * kCz + ln_c8 * 8);
      const uint32_t pp[4] = {pv.x, pv.y, pv.z, pv.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_f[e] = (((e & 1) == 0) ? bf16_lo(pp[e >> 1]) : bf16_hi(pp[e >> 1])) + out_f[e];
      }
    }
    *reinterpret_cast<uint4*>(dz_in + r_glob * kCz + ln_c8 * 8) = make_uint4(
        pack_bf16x2(out_f[0], out_f[1]), pack_bf16x2(out_f[2], out_f[3]),
        pack_bf16x2(out_f[4], out_f[5]), pack_bf16x2(out_f[6], out_f[7]));
  }
}

// ============================================================================
// Hopper Small-L Kernel: BM=64 (1 warpgroup = 128 threads), BH=64, kHSteps=8!
// Uses m64n64k16 SS (2x throughput, zero W1 padding!) & m64n64k16 RS +
// 100% coalesced 256B/row uint4 epilogue inside 64 KiB (3 CTAs/SM -> 396 CTAs!)
// ============================================================================

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool SKIP_OUT = false>
__global__ void __launch_bounds__(128, 3) pair_trans_sm90a_fwd_bm64_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const float* __restrict__ prev_ln_stats,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w1,
    const float* __restrict__ b1,
    const __nv_bfloat16* __restrict__ w2,
    const float* __restrict__ b2,
    int64_t T,
    int L,
    float eps) {
  constexpr int BM = 64;
  constexpr int BH = 64;
  constexpr int kHSteps = kH / BH;

  extern __shared__ uint4 smem_raw[];
  uint4* sX0 = smem_raw;        // 512 uint4 (8 KiB)
  uint4* sX1 = sX0 + 512;       // 512 uint4 (8 KiB)
  uint4* sW1 = sX1 + 512;       // 2 stages x 1024 uint4 (32 KiB)
  uint4* sW2 = sW1 + 2048;      // 1 stage x 1024 uint4 (16 KiB) -> total 64 KiB

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_lo_loc = warp_id * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;

  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;
  const bool valid_lo = is_pair_row_valid(row_lo, T, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_valid(row_hi, T, L, seq_mask_u8);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 128) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int64_t rg = row_base + r;
    const bool ok = is_pair_row_valid(rg, T, L, seq_mask_u8);
    const uint4* src = reinterpret_cast<const uint4*>(z_in + (ok ? rg : 0) * kCz) + c8;
    uint4* dst = (c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8));
    cp_async_16b_z(smem_u32(dst), src, ok);
  }
  #pragma unroll 1
  for (int idx = tid; idx < 128 * 8; idx += 128) {
    const int k = idx >> 3;
    const int n8 = idx & 7;
    cp_async_16b(smem_u32(sW1 + swz64(k, n8)), w1_g4 + k * 64 + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  float mean_lo = 0.0f, rstd_lo = 0.0f, mean_hi = 0.0f, rstd_hi = 0.0f;
  if constexpr (HAS_PREV_STATS) {
    if (valid_lo) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + row_lo * 2); mean_lo = st.x; rstd_lo = st.y; }
    if (valid_hi) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + row_hi * 2); mean_hi = st.x; rstd_hi = st.y; }
  } else {
    float s_lo = 0.0f, s_hi = 0.0f;
    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
      uint4* sx = (p == 0) ? sX0 : sX1;
      #pragma unroll 1
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        uint4 vlo = sx[swz64(row_lo_loc, c8)];
        uint4 vhi = sx[swz64(row_hi_loc, c8)];
        s_lo += bf16_lo(vlo.x) + bf16_hi(vlo.x) + bf16_lo(vlo.y) + bf16_hi(vlo.y) +
                bf16_lo(vlo.z) + bf16_hi(vlo.z) + bf16_lo(vlo.w) + bf16_hi(vlo.w);
        s_hi += bf16_lo(vhi.x) + bf16_hi(vhi.x) + bf16_lo(vhi.y) + bf16_hi(vhi.y) +
                bf16_lo(vhi.z) + bf16_hi(vhi.z) + bf16_lo(vhi.w) + bf16_hi(vhi.w);
      }
    }
    s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1); s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 2);
    s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1); s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 2);
    mean_lo = valid_lo ? (s_lo * kInvCz) : 0.0f;
    mean_hi = valid_hi ? (s_hi * kInvCz) : 0.0f;
    float v_lo = 0.0f, v_hi = 0.0f;
    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
      uint4* sx = (p == 0) ? sX0 : sX1;
      #pragma unroll 1
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        uint4 vlo = sx[swz64(row_lo_loc, c8)];
        uint4 vhi = sx[swz64(row_hi_loc, c8)];
        uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
        uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          float dl0 = bf16_lo(pl[q]) - mean_lo, dl1 = bf16_hi(pl[q]) - mean_lo;
          float dh0 = bf16_lo(ph[q]) - mean_hi, dh1 = bf16_hi(ph[q]) - mean_hi;
          v_lo += dl0 * dl0 + dl1 * dl1;
          v_hi += dh0 * dh0 + dh1 * dh1;
        }
      }
    }
    v_lo += __shfl_xor_sync(0xffffffffu, v_lo, 1); v_lo += __shfl_xor_sync(0xffffffffu, v_lo, 2);
    v_hi += __shfl_xor_sync(0xffffffffu, v_hi, 1); v_hi += __shfl_xor_sync(0xffffffffu, v_hi, 2);
    rstd_lo = valid_lo ? rsqrtf(v_lo * kInvCz + eps) : 0.0f;
    rstd_hi = valid_hi ? rsqrtf(v_hi * kInvCz + eps) : 0.0f;
  }

  if constexpr (WRITE_STATS) {
    if (t == 0 && tape_ln_stats_out != nullptr) {
      if (row_lo < T) *reinterpret_cast<float2*>(tape_ln_stats_out + row_lo * 2) = valid_lo ? make_float2(mean_lo, rstd_lo) : make_float2(0.0f, 0.0f);
      if (row_hi < T) *reinterpret_cast<float2*>(tape_ln_stats_out + row_hi * 2) = valid_hi ? make_float2(mean_hi, rstd_hi) : make_float2(0.0f, 0.0f);
    }
  }

  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
  #pragma unroll 1
  for (int p = 0; p < 2; ++p) {
    uint4* sx = (p == 0) ? sX0 : sX1;
    #pragma unroll 1
    for (int u = 0; u < 2; ++u) {
      const int c8_local = u * 4 + t;
      const int c8_glob = p * 8 + c8_local;
      uint4 vlo = sx[swz64(row_lo_loc, c8_local)];
      uint4 vhi = sx[swz64(row_hi_loc, c8_local)];
      uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
      uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
      float4 s0 = __ldg(sc4 + c8_glob * 2 + 0), s1 = __ldg(sc4 + c8_glob * 2 + 1);
      float4 o0 = __ldg(of4 + c8_glob * 2 + 0), o1 = __ldg(of4 + c8_glob * 2 + 1);
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
      uint32_t out_lo[4], out_hi[4];
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        out_lo[q] = pack_bf16x2(
            valid_lo ? ((bf16_lo(pl[q]) - mean_lo) * rstd_lo * sv[q * 2] + ov[q * 2]) : 0.0f,
            valid_lo ? ((bf16_hi(pl[q]) - mean_lo) * rstd_lo * sv[q * 2 + 1] + ov[q * 2 + 1]) : 0.0f);
        out_hi[q] = pack_bf16x2(
            valid_hi ? ((bf16_lo(ph[q]) - mean_hi) * rstd_hi * sv[q * 2] + ov[q * 2]) : 0.0f,
            valid_hi ? ((bf16_hi(ph[q]) - mean_hi) * rstd_hi * sv[q * 2 + 1] + ov[q * 2 + 1]) : 0.0f);
      }
      sx[swz64(row_lo_loc, c8_local)] = make_uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]);
      sx[swz64(row_hi_loc, c8_local)] = make_uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]);
    }
  }
  fence_proxy_async();
  __syncthreads();

  float acc_y0[SKIP_OUT ? 1 : 32], acc_y1[SKIP_OUT ? 1 : 32];
  if constexpr (!SKIP_OUT) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) { acc_y0[i] = 0.0f; acc_y1[i] = 0.0f; }
  }

  const uint32_t x0_base = smem_u32(sX0);
  const uint32_t x1_base = smem_u32(sX1);

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int stage = hs & 1;
    const int h0 = hs * BH;
    uint4* sW1_cur = sW1 + stage * 1024;

    if constexpr (!SKIP_OUT) {
      #pragma unroll 1
      for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int k = idx >> 4;
        const int n8 = idx & 15;
        uint4* dst = (n8 < 8) ? (sW2 + swz64(k, n8)) : (sW2 + 512 + swz64(k, n8 - 8));
        cp_async_16b(smem_u32(dst), w2_g4 + (h0 + k) * 16 + n8);
      }
      cp_async_commit();
    }

    float acc_h[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc_h[i] = 0.0f;
    const uint32_t w1_base = smem_u32(sW1_cur);
    wgmma_fence();
    #pragma unroll 1
    for (int k16 = 0; k16 < 8; ++k16) {
      const uint32_t a_addr = ((k16 < 4) ? x0_base : x1_base) + static_cast<uint32_t>((k16 & 3) * 32);
      const uint32_t b_addr = w1_base + static_cast<uint32_t>(k16 * 2048);
      uint64_t da = make_wgmma_desc(a_addr, 16u, 1024u, 1u);
      uint64_t db = make_wgmma_desc(b_addr, 16u, 1024u, 1u);
      wgmma_m64n64k16_ss<0, 1>(acc_h, da, db, (k16 > 0) ? 1 : 0);
    }
    wgmma_commit();
    wgmma_wait<0>();

    uint32_t h_a[SKIP_OUT ? 1 : 4][4];
    uint32_t m_lo0 = 0u, m_hi0 = 0u, m_lo1 = 0u, m_hi1 = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = h0 + j * 8 + 2 * t;
      const float b0 = round_bf16_f32(__ldg(b1 + c0));
      const float b1v = round_bf16_f32(__ldg(b1 + c0 + 1));
      float p0 = round_bf16_f32(round_bf16_f32(acc_h[j * 4 + 0]) + b0);
      float p1 = round_bf16_f32(round_bf16_f32(acc_h[j * 4 + 1]) + b1v);
      float p2 = round_bf16_f32(round_bf16_f32(acc_h[j * 4 + 2]) + b0);
      float p3 = round_bf16_f32(round_bf16_f32(acc_h[j * 4 + 3]) + b1v);
      uint32_t a0 = (p0 > 0.0f) ? 1u : 0u;
      uint32_t a1 = (p1 > 0.0f) ? 1u : 0u;
      uint32_t a2 = (p2 > 0.0f) ? 1u : 0u;
      uint32_t a3 = (p3 > 0.0f) ? 1u : 0u;
      if constexpr (SAVE_MASK) {
        const int sh = (j & 3) * 8 + 2 * t;
        if (j < 4) {
          m_lo0 |= (a0 << sh) | (a1 << (sh + 1));
          m_hi0 |= (a2 << sh) | (a3 << (sh + 1));
        } else {
          m_lo1 |= (a0 << sh) | (a1 << (sh + 1));
          m_hi1 |= (a2 << sh) | (a3 << (sh + 1));
        }
      }
      if constexpr (!SKIP_OUT) {
        const int kt = j >> 1;
        uint32_t lo2 = pack_bf16x2(a0 ? p0 : 0.0f, a1 ? p1 : 0.0f);
        uint32_t hi2 = pack_bf16x2(a2 ? p2 : 0.0f, a3 ? p3 : 0.0f);
        if ((j & 1) == 0) { h_a[kt][0] = lo2; h_a[kt][1] = hi2; }
        else              { h_a[kt][2] = lo2; h_a[kt][3] = hi2; }
      }
    }

    if constexpr (SAVE_MASK) {
      m_lo0 |= __shfl_xor_sync(0xffffffffu, m_lo0, 1); m_lo0 |= __shfl_xor_sync(0xffffffffu, m_lo0, 2);
      m_hi0 |= __shfl_xor_sync(0xffffffffu, m_hi0, 1); m_hi0 |= __shfl_xor_sync(0xffffffffu, m_hi0, 2);
      m_lo1 |= __shfl_xor_sync(0xffffffffu, m_lo1, 1); m_lo1 |= __shfl_xor_sync(0xffffffffu, m_lo1, 2);
      m_hi1 |= __shfl_xor_sync(0xffffffffu, m_hi1, 1); m_hi1 |= __shfl_xor_sync(0xffffffffu, m_hi1, 2);
      if (t == 0) {
        const int wc = h0 >> 5;
        if (row_lo < T) {
          *reinterpret_cast<uint2*>(&relu_mask_u32[row_lo * kMaskWords + wc]) =
              valid_lo ? make_uint2(m_lo0, m_lo1) : make_uint2(0u, 0u);
        }
        if (row_hi < T) {
          *reinterpret_cast<uint2*>(&relu_mask_u32[row_hi * kMaskWords + wc]) =
              valid_hi ? make_uint2(m_hi0, m_hi1) : make_uint2(0u, 0u);
        }
      }
    }

    if constexpr (!SKIP_OUT) {
      cp_async_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }

    if (hs + 1 < kHSteps) {
      uint4* sW1_nxt = sW1 + (stage ^ 1) * 1024;
      const int n8_base = ((hs + 1) * BH) >> 3;
      #pragma unroll 1
      for (int idx = tid; idx < 128 * 8; idx += 128) {
        const int k = idx >> 3;
        const int n8 = idx & 7;
        cp_async_16b(smem_u32(sW1_nxt + swz64(k, n8)), w1_g4 + k * 64 + n8_base + n8);
      }
      cp_async_commit();
    }

    if constexpr (!SKIP_OUT) {
      const uint32_t w2_p0 = smem_u32(sW2);
      const uint32_t w2_p1 = smem_u32(sW2 + 512);
      wgmma_fence();
      #pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const uint32_t off = static_cast<uint32_t>(kt * 2048);
        uint64_t db0 = make_wgmma_desc(w2_p0 + off, 16u, 1024u, 1u);
        uint64_t db1 = make_wgmma_desc(w2_p1 + off, 16u, 1024u, 1u);
        wgmma_m64n64k16_rs<1>(acc_y0, h_a[kt], db0, 1);
        wgmma_m64n64k16_rs<1>(acc_y1, h_a[kt], db1, 1);
      }
      wgmma_commit();
      wgmma_wait<0>();
    }
    if (hs + 1 < kHSteps) {
      cp_async_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }
  if constexpr (SKIP_OUT) {
    (void)b2; (void)z_out; (void)w2_g4; (void)sW2;
    return;
  } else {
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sp = (p == 0) ? sX0 : sX1;
      float (&ay)[32] = (p == 0) ? acc_y0 : acc_y1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = p * 64 + j * 8 + 2 * t;
        const float bv0 = round_bf16_f32(__ldg(b2 + col));
        const float bv1 = round_bf16_f32(__ldg(b2 + col + 1));
        *(reinterpret_cast<uint32_t*>(&sp[swz64(row_lo_loc, j)]) + t) = pack_bf16x2(
            round_bf16_f32(round_bf16_f32(ay[j * 4 + 0]) + bv0),
            round_bf16_f32(round_bf16_f32(ay[j * 4 + 1]) + bv1));
        *(reinterpret_cast<uint32_t*>(&sp[swz64(row_hi_loc, j)]) + t) = pack_bf16x2(
            round_bf16_f32(round_bf16_f32(ay[j * 4 + 2]) + bv0),
            round_bf16_f32(round_bf16_f32(ay[j * 4 + 3]) + bv1));
      }
    }
    __syncthreads();
    #pragma unroll 1
    for (int idx = tid; idx < BM * 16; idx += 128) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const int64_t rg = row_base + r;
      if (rg >= T) continue;
      if (!is_pair_row_valid(rg, T, L, seq_mask_u8)) {
        *reinterpret_cast<uint4*>(z_out + rg * kCz + c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
      } else {
        uint4 ov = (c8 < 8) ? sX0[swz64(r, c8)] : sX1[swz64(r, c8 - 8)];
        if constexpr (ADD_RES) {
          const uint4 rv = *reinterpret_cast<const uint4*>(z_in + rg * kCz + c8 * 8);
          ov = make_uint4(
              pack_bf16x2(bf16_lo(rv.x) + bf16_lo(ov.x), bf16_hi(rv.x) + bf16_hi(ov.x)),
              pack_bf16x2(bf16_lo(rv.y) + bf16_lo(ov.y), bf16_hi(rv.y) + bf16_hi(ov.y)),
              pack_bf16x2(bf16_lo(rv.z) + bf16_lo(ov.z), bf16_hi(rv.z) + bf16_hi(ov.z)),
              pack_bf16x2(bf16_lo(rv.w) + bf16_lo(ov.w), bf16_hi(rv.w) + bf16_hi(ov.w)));
        }
        *reinterpret_cast<uint4*>(z_out + rg * kCz + c8 * 8) = ov;
      }
    }
  }
}

template <bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(128, 3) pair_trans_sm90a_bwd_bm64_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* dz_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    int64_t T,
    int L,
    float eps) {
  constexpr int BM = 64;
  constexpr int BH = 64;
  constexpr int kHSteps = kH / BH;

  extern __shared__ uint4 smem_raw[];
  uint4* sDY0 = smem_raw;
  uint4* sDY1 = sDY0 + 512;
  uint4* sW2 = sDY1 + 512;
  uint4* sW1 = sW2 + 2048;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_lo_loc = warp_id * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;

  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;
  const bool valid_lo = is_pair_row_valid(row_lo, T, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_valid(row_hi, T, L, seq_mask_u8);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 128) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int64_t rg = row_base + r;
    const bool ok = is_pair_row_valid(rg, T, L, seq_mask_u8);
    const uint4* src = reinterpret_cast<const uint4*>(dz_out + (ok ? rg : 0) * kCz) + c8;
    uint4* dst = (c8 < 8) ? (sDY0 + swz64(r, c8)) : (sDY1 + swz64(r, c8 - 8));
    cp_async_16b_z(smem_u32(dst), src, ok);
  }
  #pragma unroll 1
  for (int idx = tid; idx < 64 * 16; idx += 128) {
    const int h = idx >> 4;
    const int c8 = idx & 15;
    uint4* dst = (c8 < 8) ? (sW2 + swz64(h, c8)) : (sW2 + 512 + swz64(h, c8 - 8));
    cp_async_16b(smem_u32(dst), w2_g4 + h * 16 + c8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  float acc_dxn0[32], acc_dxn1[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) { acc_dxn0[i] = 0.0f; acc_dxn1[i] = 0.0f; }
  const uint32_t dy0_base = smem_u32(sDY0);
  const uint32_t dy1_base = smem_u32(sDY1);

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int stage = hs & 1;
    const int h0 = hs * BH;
    uint4* sW2_cur = sW2 + stage * 1024;
    const int h8_base = h0 >> 3;
    #pragma unroll 1
    for (int idx = tid; idx < 128 * 8; idx += 128) {
      const int c = idx >> 3;
      const int h8 = idx & 7;
      uint4* dst = (c < 64) ? (sW1 + swz64(c, h8)) : (sW1 + 512 + swz64(c - 64, h8));
      cp_async_16b(smem_u32(dst), w1_g4 + c * 64 + h8_base + h8);
    }
    cp_async_commit();

    float acc_dh[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc_dh[i] = 0.0f;
    const uint32_t w2_p0 = smem_u32(sW2_cur);
    const uint32_t w2_p1 = smem_u32(sW2_cur + 512);
    wgmma_fence();
    #pragma unroll 1
    for (int k16 = 0; k16 < 8; ++k16) {
      const uint32_t off = static_cast<uint32_t>((k16 & 3) * 32);
      const uint32_t a_addr = ((k16 < 4) ? dy0_base : dy1_base) + off;
      const uint32_t b_addr = ((k16 < 4) ? w2_p0 : w2_p1) + off;
      uint64_t da = make_wgmma_desc(a_addr, 16u, 1024u, 1u);
      uint64_t db = make_wgmma_desc(b_addr, 16u, 1024u, 1u);
      wgmma_m64n64k16_ss<0, 0>(acc_dh, da, db, (k16 > 0) ? 1 : 0);
    }
    wgmma_commit();
    wgmma_wait<0>();

    const int wc = h0 >> 5;
    const uint32_t ml0 = valid_lo ? __ldg(relu_mask_u32 + row_lo * kMaskWords + wc) : 0u;
    const uint32_t ml1 = valid_lo ? __ldg(relu_mask_u32 + row_lo * kMaskWords + wc + 1) : 0u;
    const uint32_t mh0 = valid_hi ? __ldg(relu_mask_u32 + row_hi * kMaskWords + wc) : 0u;
    const uint32_t mh1 = valid_hi ? __ldg(relu_mask_u32 + row_hi * kMaskWords + wc + 1) : 0u;
    uint32_t dh_a[4][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int sh = (j & 3) * 8 + 2 * t;
      const uint32_t ml = (j < 4) ? ml0 : ml1;
      const uint32_t mh = (j < 4) ? mh0 : mh1;
      uint32_t lo2 = pack_bf16x2(
          ((ml >> sh) & 1u) ? round_bf16_f32(acc_dh[j * 4 + 0]) : 0.0f,
          ((ml >> (sh + 1)) & 1u) ? round_bf16_f32(acc_dh[j * 4 + 1]) : 0.0f);
      uint32_t hi2 = pack_bf16x2(
          ((mh >> sh) & 1u) ? round_bf16_f32(acc_dh[j * 4 + 2]) : 0.0f,
          ((mh >> (sh + 1)) & 1u) ? round_bf16_f32(acc_dh[j * 4 + 3]) : 0.0f);
      const int kt = j >> 1;
      if ((j & 1) == 0) { dh_a[kt][0] = lo2; dh_a[kt][1] = hi2; }
      else              { dh_a[kt][2] = lo2; dh_a[kt][3] = hi2; }
    }

    cp_async_wait<0>();
    fence_proxy_async();
    __syncthreads();

    if (hs + 1 < kHSteps) {
      uint4* sW2_nxt = sW2 + (stage ^ 1) * 1024;
      const int h_next = (hs + 1) * BH;
      #pragma unroll 1
      for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int h = idx >> 4;
        const int c8 = idx & 15;
        uint4* dst = (c8 < 8) ? (sW2_nxt + swz64(h, c8)) : (sW2_nxt + 512 + swz64(h, c8 - 8));
        cp_async_16b(smem_u32(dst), w2_g4 + (h_next + h) * 16 + c8);
      }
      cp_async_commit();
    }

    const uint32_t w1_p0 = smem_u32(sW1);
    const uint32_t w1_p1 = smem_u32(sW1 + 512);
    wgmma_fence();
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const uint32_t off = static_cast<uint32_t>(kt * 32);
      uint64_t db0 = make_wgmma_desc(w1_p0 + off, 16u, 1024u, 1u);
      uint64_t db1 = make_wgmma_desc(w1_p1 + off, 16u, 1024u, 1u);
      wgmma_m64n64k16_rs<0>(acc_dxn0, dh_a[kt], db0, 1);
      wgmma_m64n64k16_rs<0>(acc_dxn1, dh_a[kt], db1, 1);
    }
    wgmma_commit();
    wgmma_wait<0>();
    if (hs + 1 < kHSteps) {
      cp_async_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }

  __syncthreads();
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sp = (p == 0) ? sDY0 : sDY1;
    float (&ad)[32] = (p == 0) ? acc_dxn0 : acc_dxn1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_lo_loc, j)]) + t) =
          pack_bf16x2(ad[j * 4 + 0], ad[j * 4 + 1]);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_hi_loc, j)]) + t) =
          pack_bf16x2(ad[j * 4 + 2], ad[j * 4 + 3]);
    }
  }
  __syncthreads();

  const int ln_c8 = tid & 15;
  const int ln_r0 = tid >> 4;
  const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  #pragma unroll 1
  for (int rr = ln_r0; rr < BM; rr += 8) {
    const int64_t r_glob = row_base + rr;
    if (r_glob >= T) continue;
    const bool ok = is_pair_row_valid(r_glob, T, L, seq_mask_u8);
    if (!ok) {
      *reinterpret_cast<uint4*>(dz_in + r_glob * kCz + ln_c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4 xv = *reinterpret_cast<const uint4*>(z_in + r_glob * kCz + ln_c8 * 8);
    const uint4 dv = (ln_c8 < 8) ? sDY0[swz64(rr, ln_c8)] : sDY1[swz64(rr, ln_c8 - 8)];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    float xf[8], gs[8];
    float sum = 0.0f;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + ln_c8 * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + ln_c8 * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      sum += xf[e];
      gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e];
    }
    sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
    sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
    const float mean = sum * kInvCz;
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
    var += __shfl_xor_sync(hw_mask, var, 1); var += __shfl_xor_sync(hw_mask, var, 2);
    var += __shfl_xor_sync(hw_mask, var, 4); var += __shfl_xor_sync(hw_mask, var, 8);
    const float rstd = rsqrtf(var * kInvCz + eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float xh = xf[e] * rstd; xf[e] = xh;
      c1 += gs[e]; c2 += gs[e] * xh;
    }
    c1 += __shfl_xor_sync(hw_mask, c1, 1); c1 += __shfl_xor_sync(hw_mask, c1, 2);
    c1 += __shfl_xor_sync(hw_mask, c1, 4); c1 += __shfl_xor_sync(hw_mask, c1, 8);
    c2 += __shfl_xor_sync(hw_mask, c2, 1); c2 += __shfl_xor_sync(hw_mask, c2, 2);
    c2 += __shfl_xor_sync(hw_mask, c2, 4); c2 += __shfl_xor_sync(hw_mask, c2, 8);
    c1 *= kInvCz; c2 *= kInvCz;
    float out_f[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) out_f[e] = round_bf16_f32(rstd * (gs[e] - c1 - xf[e] * c2));
    if constexpr (ADD_RES) {
      const uint4 rv = *reinterpret_cast<const uint4*>(dz_out + r_glob * kCz + ln_c8 * 8);
      const uint32_t rp[4] = {rv.x, rv.y, rv.z, rv.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_f[e] = round_bf16_f32((((e & 1) == 0) ? bf16_lo(rp[e >> 1]) : bf16_hi(rp[e >> 1])) + out_f[e]);
      }
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + r_glob * kCz + ln_c8 * 8);
      const uint32_t pp[4] = {pv.x, pv.y, pv.z, pv.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_f[e] = (((e & 1) == 0) ? bf16_lo(pp[e >> 1]) : bf16_hi(pp[e >> 1])) + out_f[e];
      }
    }
    *reinterpret_cast<uint4*>(dz_in + r_glob * kCz + ln_c8 * 8) = make_uint4(
        pack_bf16x2(out_f[0], out_f[1]), pack_bf16x2(out_f[2], out_f[3]),
        pack_bf16x2(out_f[4], out_f[5]), pack_bf16x2(out_f[6], out_f[7]));
  }
}

// ============================================================================
// Hopper Large/Mid-L Kernel: BM=128 (2 warpgroups = 256 threads), BH=64, kHSteps=8!
// Uses m64n64k16 SS (2x WGMMA width vs BH=32, zero W1 padding!) & m64n64k16 RS,
// 2x less L2 weight traffic vs BM=64, swz64 0-bank-conflict epilogue, 96 KiB (2 CTAs/SM!).
// ============================================================================

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool SKIP_OUT = false>
__global__ void __launch_bounds__(256, 2) pair_trans_sm90a_fwd_bm128_bh64_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const float* __restrict__ prev_ln_stats,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w1,
    const float* __restrict__ b1,
    const __nv_bfloat16* __restrict__ w2,
    const float* __restrict__ b2,
    int64_t T,
    int L,
    float eps) {
  constexpr int BM = 128;
  constexpr int BH = 64;
  constexpr int kHSteps = kH / BH;

  extern __shared__ uint4 smem_raw[];
  uint4* sX0 = smem_raw;        // 1024 uint4 (16 KiB)
  uint4* sX1 = sX0 + 1024;      // 1024 uint4 (16 KiB)
  uint4* sW1 = sX1 + 1024;      // 2 stages x 1024 uint4 (32 KiB)
  uint4* sW2 = sW1 + 2048;      // 2 stages x 1024 uint4 (32 KiB) -> total 96 KiB!

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int warp_in_wg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_lo_loc = wg_id * 64 + warp_in_wg * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;

  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;
  const bool valid_lo = is_pair_row_valid(row_lo, T, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_valid(row_hi, T, L, seq_mask_u8);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int64_t rg = row_base + r;
    const bool ok = is_pair_row_valid(rg, T, L, seq_mask_u8);
    const uint4* src = reinterpret_cast<const uint4*>(z_in + (ok ? rg : 0) * kCz) + c8;
    uint4* dst = (c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8));
    cp_async_16b_z(smem_u32(dst), src, ok);
  }
  #pragma unroll 1
  for (int idx = tid; idx < 128 * 8; idx += 256) {
    const int k = idx >> 3;
    const int n8 = idx & 7;
    cp_async_16b(smem_u32(sW1 + swz64(k, n8)), w1_g4 + k * 64 + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  float mean_lo = 0.0f, rstd_lo = 0.0f, mean_hi = 0.0f, rstd_hi = 0.0f;
  if constexpr (HAS_PREV_STATS) {
    if (valid_lo) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + row_lo * 2); mean_lo = st.x; rstd_lo = st.y; }
    if (valid_hi) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + row_hi * 2); mean_hi = st.x; rstd_hi = st.y; }
  } else {
    float s_lo = 0.0f, s_hi = 0.0f;
    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
      uint4* sx = (p == 0) ? sX0 : sX1;
      #pragma unroll 1
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        uint4 vlo = sx[swz64(row_lo_loc, c8)];
        uint4 vhi = sx[swz64(row_hi_loc, c8)];
        s_lo += bf16_lo(vlo.x) + bf16_hi(vlo.x) + bf16_lo(vlo.y) + bf16_hi(vlo.y) +
                bf16_lo(vlo.z) + bf16_hi(vlo.z) + bf16_lo(vlo.w) + bf16_hi(vlo.w);
        s_hi += bf16_lo(vhi.x) + bf16_hi(vhi.x) + bf16_lo(vhi.y) + bf16_hi(vhi.y) +
                bf16_lo(vhi.z) + bf16_hi(vhi.z) + bf16_lo(vhi.w) + bf16_hi(vhi.w);
      }
    }
    s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1); s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 2);
    s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1); s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 2);
    mean_lo = valid_lo ? (s_lo * kInvCz) : 0.0f;
    mean_hi = valid_hi ? (s_hi * kInvCz) : 0.0f;
    float v_lo = 0.0f, v_hi = 0.0f;
    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
      uint4* sx = (p == 0) ? sX0 : sX1;
      #pragma unroll 1
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        uint4 vlo = sx[swz64(row_lo_loc, c8)];
        uint4 vhi = sx[swz64(row_hi_loc, c8)];
        uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
        uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          float dl0 = bf16_lo(pl[q]) - mean_lo, dl1 = bf16_hi(pl[q]) - mean_lo;
          float dh0 = bf16_lo(ph[q]) - mean_hi, dh1 = bf16_hi(ph[q]) - mean_hi;
          v_lo += dl0 * dl0 + dl1 * dl1;
          v_hi += dh0 * dh0 + dh1 * dh1;
        }
      }
    }
    v_lo += __shfl_xor_sync(0xffffffffu, v_lo, 1); v_lo += __shfl_xor_sync(0xffffffffu, v_lo, 2);
    v_hi += __shfl_xor_sync(0xffffffffu, v_hi, 1); v_hi += __shfl_xor_sync(0xffffffffu, v_hi, 2);
    rstd_lo = valid_lo ? rsqrtf(v_lo * kInvCz + eps) : 0.0f;
    rstd_hi = valid_hi ? rsqrtf(v_hi * kInvCz + eps) : 0.0f;
  }

  if constexpr (WRITE_STATS) {
    if (t == 0 && tape_ln_stats_out != nullptr) {
      if (row_lo < T) *reinterpret_cast<float2*>(tape_ln_stats_out + row_lo * 2) = valid_lo ? make_float2(mean_lo, rstd_lo) : make_float2(0.0f, 0.0f);
      if (row_hi < T) *reinterpret_cast<float2*>(tape_ln_stats_out + row_hi * 2) = valid_hi ? make_float2(mean_hi, rstd_hi) : make_float2(0.0f, 0.0f);
    }
  }

  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
  #pragma unroll 1
  for (int p = 0; p < 2; ++p) {
    uint4* sx = (p == 0) ? sX0 : sX1;
    #pragma unroll 1
    for (int u = 0; u < 2; ++u) {
      const int c8_local = u * 4 + t;
      const int c8_glob = p * 8 + c8_local;
      uint4 vlo = sx[swz64(row_lo_loc, c8_local)];
      uint4 vhi = sx[swz64(row_hi_loc, c8_local)];
      uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
      uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
      float4 s0 = __ldg(sc4 + c8_glob * 2 + 0), s1 = __ldg(sc4 + c8_glob * 2 + 1);
      float4 o0 = __ldg(of4 + c8_glob * 2 + 0), o1 = __ldg(of4 + c8_glob * 2 + 1);
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
      uint32_t out_lo[4], out_hi[4];
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        out_lo[q] = pack_bf16x2(
            valid_lo ? ((bf16_lo(pl[q]) - mean_lo) * rstd_lo * sv[q * 2] + ov[q * 2]) : 0.0f,
            valid_lo ? ((bf16_hi(pl[q]) - mean_lo) * rstd_lo * sv[q * 2 + 1] + ov[q * 2 + 1]) : 0.0f);
        out_hi[q] = pack_bf16x2(
            valid_hi ? ((bf16_lo(ph[q]) - mean_hi) * rstd_hi * sv[q * 2] + ov[q * 2]) : 0.0f,
            valid_hi ? ((bf16_hi(ph[q]) - mean_hi) * rstd_hi * sv[q * 2 + 1] + ov[q * 2 + 1]) : 0.0f);
      }
      sx[swz64(row_lo_loc, c8_local)] = make_uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]);
      sx[swz64(row_hi_loc, c8_local)] = make_uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]);
    }
  }
  fence_proxy_async();
  __syncthreads();

  float acc_y0[SKIP_OUT ? 1 : 32], acc_y1[SKIP_OUT ? 1 : 32];
  if constexpr (!SKIP_OUT) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) { acc_y0[i] = 0.0f; acc_y1[i] = 0.0f; }
  }

  const uint32_t x0_base = smem_u32(sX0 + wg_id * 64 * 8);
  const uint32_t x1_base = smem_u32(sX1 + wg_id * 64 * 8);

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int stage = hs & 1;
    const int h0 = hs * BH;
    uint4* sW1_cur = sW1 + stage * 1024;
    uint4* sW2_cur = sW2 + stage * 1024;

    if constexpr (!SKIP_OUT) {
      #pragma unroll 1
      for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int k = idx >> 4;
        const int n8 = idx & 15;
        uint4* dst = (n8 < 8) ? (sW2_cur + swz64(k, n8)) : (sW2_cur + 512 + swz64(k, n8 - 8));
        cp_async_16b(smem_u32(dst), w2_g4 + (h0 + k) * 16 + n8);
      }
      cp_async_commit();
    }

    float acc_h[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc_h[i] = 0.0f;
    const uint32_t w1_base = smem_u32(sW1_cur);
    wgmma_fence();
    #pragma unroll 1
    for (int k16 = 0; k16 < 8; ++k16) {
      const uint32_t a_addr = ((k16 < 4) ? x0_base : x1_base) + static_cast<uint32_t>((k16 & 3) * 32);
      const uint32_t b_addr = w1_base + static_cast<uint32_t>(k16 * 2048);
      uint64_t da = make_wgmma_desc(a_addr, 16u, 1024u, 1u);
      uint64_t db = make_wgmma_desc(b_addr, 16u, 1024u, 1u);
      wgmma_m64n64k16_ss<0, 1>(acc_h, da, db, (k16 > 0) ? 1 : 0);
    }
    wgmma_commit();
    wgmma_wait<0>();

    uint32_t h_a[SKIP_OUT ? 1 : 4][4];
    uint32_t m_lo0 = 0u, m_hi0 = 0u, m_lo1 = 0u, m_hi1 = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = h0 + j * 8 + 2 * t;
      const float b0 = round_bf16_f32(__ldg(b1 + c0));
      const float b1v = round_bf16_f32(__ldg(b1 + c0 + 1));
      float p0 = round_bf16_f32(round_bf16_f32(acc_h[j * 4 + 0]) + b0);
      float p1 = round_bf16_f32(round_bf16_f32(acc_h[j * 4 + 1]) + b1v);
      float p2 = round_bf16_f32(round_bf16_f32(acc_h[j * 4 + 2]) + b0);
      float p3 = round_bf16_f32(round_bf16_f32(acc_h[j * 4 + 3]) + b1v);
      uint32_t a0 = (p0 > 0.0f) ? 1u : 0u;
      uint32_t a1 = (p1 > 0.0f) ? 1u : 0u;
      uint32_t a2 = (p2 > 0.0f) ? 1u : 0u;
      uint32_t a3 = (p3 > 0.0f) ? 1u : 0u;
      if constexpr (SAVE_MASK) {
        const int sh = (j & 3) * 8 + 2 * t;
        if (j < 4) {
          m_lo0 |= (a0 << sh) | (a1 << (sh + 1));
          m_hi0 |= (a2 << sh) | (a3 << (sh + 1));
        } else {
          m_lo1 |= (a0 << sh) | (a1 << (sh + 1));
          m_hi1 |= (a2 << sh) | (a3 << (sh + 1));
        }
      }
      if constexpr (!SKIP_OUT) {
        const int kt = j >> 1;
        uint32_t lo2 = pack_bf16x2(a0 ? p0 : 0.0f, a1 ? p1 : 0.0f);
        uint32_t hi2 = pack_bf16x2(a2 ? p2 : 0.0f, a3 ? p3 : 0.0f);
        if ((j & 1) == 0) { h_a[kt][0] = lo2; h_a[kt][1] = hi2; }
        else              { h_a[kt][2] = lo2; h_a[kt][3] = hi2; }
      }
    }

    if constexpr (SAVE_MASK) {
      m_lo0 |= __shfl_xor_sync(0xffffffffu, m_lo0, 1); m_lo0 |= __shfl_xor_sync(0xffffffffu, m_lo0, 2);
      m_hi0 |= __shfl_xor_sync(0xffffffffu, m_hi0, 1); m_hi0 |= __shfl_xor_sync(0xffffffffu, m_hi0, 2);
      m_lo1 |= __shfl_xor_sync(0xffffffffu, m_lo1, 1); m_lo1 |= __shfl_xor_sync(0xffffffffu, m_lo1, 2);
      m_hi1 |= __shfl_xor_sync(0xffffffffu, m_hi1, 1); m_hi1 |= __shfl_xor_sync(0xffffffffu, m_hi1, 2);
      if (t == 0) {
        const int wc = h0 >> 5;
        if (row_lo < T) {
          *reinterpret_cast<uint2*>(&relu_mask_u32[row_lo * kMaskWords + wc]) =
              valid_lo ? make_uint2(m_lo0, m_lo1) : make_uint2(0u, 0u);
        }
        if (row_hi < T) {
          *reinterpret_cast<uint2*>(&relu_mask_u32[row_hi * kMaskWords + wc]) =
              valid_hi ? make_uint2(m_hi0, m_hi1) : make_uint2(0u, 0u);
        }
      }
    }

    if constexpr (!SKIP_OUT) {
      cp_async_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }

    if (hs + 1 < kHSteps) {
      uint4* sW1_nxt = sW1 + (stage ^ 1) * 1024;
      const int n8_base = ((hs + 1) * BH) >> 3;
      #pragma unroll 1
      for (int idx = tid; idx < 128 * 8; idx += 256) {
        const int k = idx >> 3;
        const int n8 = idx & 7;
        cp_async_16b(smem_u32(sW1_nxt + swz64(k, n8)), w1_g4 + k * 64 + n8_base + n8);
      }
      cp_async_commit();
    }

    if constexpr (!SKIP_OUT) {
      const uint32_t w2_p0 = smem_u32(sW2_cur);
      const uint32_t w2_p1 = smem_u32(sW2_cur + 512);
      wgmma_fence();
      #pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const uint32_t off = static_cast<uint32_t>(kt * 2048);
        uint64_t db0 = make_wgmma_desc(w2_p0 + off, 16u, 1024u, 1u);
        uint64_t db1 = make_wgmma_desc(w2_p1 + off, 16u, 1024u, 1u);
        wgmma_m64n64k16_rs<1>(acc_y0, h_a[kt], db0, 1);
        wgmma_m64n64k16_rs<1>(acc_y1, h_a[kt], db1, 1);
      }
      wgmma_commit();
      wgmma_wait<0>();
    }
    if (hs + 1 < kHSteps) {
      cp_async_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }
  if constexpr (SKIP_OUT) {
    (void)b2; (void)z_out; (void)w2_g4; (void)sW2;
    return;
  } else {
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sp = (p == 0) ? sX0 : sX1;
      float (&ay)[32] = (p == 0) ? acc_y0 : acc_y1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = p * 64 + j * 8 + 2 * t;
        const float bv0 = round_bf16_f32(__ldg(b2 + col));
        const float bv1 = round_bf16_f32(__ldg(b2 + col + 1));
        *(reinterpret_cast<uint32_t*>(&sp[swz64(row_lo_loc, j)]) + t) = pack_bf16x2(
            round_bf16_f32(round_bf16_f32(ay[j * 4 + 0]) + bv0),
            round_bf16_f32(round_bf16_f32(ay[j * 4 + 1]) + bv1));
        *(reinterpret_cast<uint32_t*>(&sp[swz64(row_hi_loc, j)]) + t) = pack_bf16x2(
            round_bf16_f32(round_bf16_f32(ay[j * 4 + 2]) + bv0),
            round_bf16_f32(round_bf16_f32(ay[j * 4 + 3]) + bv1));
      }
    }
    __syncthreads();
    #pragma unroll 1
    for (int idx = tid; idx < BM * 16; idx += 256) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const int64_t rg = row_base + r;
      if (rg >= T) continue;
      if (!is_pair_row_valid(rg, T, L, seq_mask_u8)) {
        *reinterpret_cast<uint4*>(z_out + rg * kCz + c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
      } else {
        uint4 ov = (c8 < 8) ? sX0[swz64(r, c8)] : sX1[swz64(r, c8 - 8)];
        if constexpr (ADD_RES) {
          const uint4 rv = *reinterpret_cast<const uint4*>(z_in + rg * kCz + c8 * 8);
          ov = make_uint4(
              pack_bf16x2(bf16_lo(rv.x) + bf16_lo(ov.x), bf16_hi(rv.x) + bf16_hi(ov.x)),
              pack_bf16x2(bf16_lo(rv.y) + bf16_lo(ov.y), bf16_hi(rv.y) + bf16_hi(ov.y)),
              pack_bf16x2(bf16_lo(rv.z) + bf16_lo(ov.z), bf16_hi(rv.z) + bf16_hi(ov.z)),
              pack_bf16x2(bf16_lo(rv.w) + bf16_lo(ov.w), bf16_hi(rv.w) + bf16_hi(ov.w)));
        }
        *reinterpret_cast<uint4*>(z_out + rg * kCz + c8 * 8) = ov;
      }
    }
  }
}

template <bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2) pair_trans_sm90a_bwd_bm128_bh64_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* dz_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    int64_t T,
    int L,
    float eps) {
  constexpr int BM = 128;
  constexpr int BH = 64;
  constexpr int kHSteps = kH / BH;

  extern __shared__ uint4 smem_raw[];
  uint4* sDY0 = smem_raw;        // 1024 uint4 (16 KiB)
  uint4* sDY1 = sDY0 + 1024;     // 1024 uint4 (16 KiB)
  uint4* sW2 = sDY1 + 1024;      // 2 stages x 1024 uint4 (32 KiB)
  uint4* sW1 = sW2 + 2048;       // 2 stages x 1024 uint4 (32 KiB) -> total 96 KiB!

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int warp_in_wg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_lo_loc = wg_id * 64 + warp_in_wg * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;

  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;
  const bool valid_lo = is_pair_row_valid(row_lo, T, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_valid(row_hi, T, L, seq_mask_u8);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int64_t rg = row_base + r;
    const bool ok = is_pair_row_valid(rg, T, L, seq_mask_u8);
    const uint4* src = reinterpret_cast<const uint4*>(dz_out + (ok ? rg : 0) * kCz) + c8;
    uint4* dst = (c8 < 8) ? (sDY0 + swz64(r, c8)) : (sDY1 + swz64(r, c8 - 8));
    cp_async_16b_z(smem_u32(dst), src, ok);
  }
  #pragma unroll 1
  for (int idx = tid; idx < 64 * 16; idx += 256) {
    const int h = idx >> 4;
    const int c8 = idx & 15;
    uint4* dst = (c8 < 8) ? (sW2 + swz64(h, c8)) : (sW2 + 512 + swz64(h, c8 - 8));
    cp_async_16b(smem_u32(dst), w2_g4 + h * 16 + c8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  float acc_dxn0[32], acc_dxn1[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) { acc_dxn0[i] = 0.0f; acc_dxn1[i] = 0.0f; }
  const uint32_t dy0_base = smem_u32(sDY0 + wg_id * 64 * 8);
  const uint32_t dy1_base = smem_u32(sDY1 + wg_id * 64 * 8);

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int stage = hs & 1;
    const int h0 = hs * BH;
    uint4* sW2_cur = sW2 + stage * 1024;
    uint4* sW1_cur = sW1 + stage * 1024;
    const int h8_base = h0 >> 3;
    #pragma unroll 1
    for (int idx = tid; idx < 128 * 8; idx += 256) {
      const int c = idx >> 3;
      const int h8 = idx & 7;
      uint4* dst = (c < 64) ? (sW1_cur + swz64(c, h8)) : (sW1_cur + 512 + swz64(c - 64, h8));
      cp_async_16b(smem_u32(dst), w1_g4 + c * 64 + h8_base + h8);
    }
    cp_async_commit();

    float acc_dh[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc_dh[i] = 0.0f;
    const uint32_t w2_p0 = smem_u32(sW2_cur);
    const uint32_t w2_p1 = smem_u32(sW2_cur + 512);
    wgmma_fence();
    #pragma unroll 1
    for (int k16 = 0; k16 < 8; ++k16) {
      const uint32_t off = static_cast<uint32_t>((k16 & 3) * 32);
      const uint32_t a_addr = ((k16 < 4) ? dy0_base : dy1_base) + off;
      const uint32_t b_addr = ((k16 < 4) ? w2_p0 : w2_p1) + off;
      uint64_t da = make_wgmma_desc(a_addr, 16u, 1024u, 1u);
      uint64_t db = make_wgmma_desc(b_addr, 16u, 1024u, 1u);
      wgmma_m64n64k16_ss<0, 0>(acc_dh, da, db, (k16 > 0) ? 1 : 0);
    }
    wgmma_commit();
    wgmma_wait<0>();

    const int wc = h0 >> 5;
    const uint32_t ml0 = valid_lo ? __ldg(relu_mask_u32 + row_lo * kMaskWords + wc) : 0u;
    const uint32_t ml1 = valid_lo ? __ldg(relu_mask_u32 + row_lo * kMaskWords + wc + 1) : 0u;
    const uint32_t mh0 = valid_hi ? __ldg(relu_mask_u32 + row_hi * kMaskWords + wc) : 0u;
    const uint32_t mh1 = valid_hi ? __ldg(relu_mask_u32 + row_hi * kMaskWords + wc + 1) : 0u;
    uint32_t dh_a[4][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int sh = (j & 3) * 8 + 2 * t;
      const uint32_t ml = (j < 4) ? ml0 : ml1;
      const uint32_t mh = (j < 4) ? mh0 : mh1;
      uint32_t lo2 = pack_bf16x2(
          ((ml >> sh) & 1u) ? round_bf16_f32(acc_dh[j * 4 + 0]) : 0.0f,
          ((ml >> (sh + 1)) & 1u) ? round_bf16_f32(acc_dh[j * 4 + 1]) : 0.0f);
      uint32_t hi2 = pack_bf16x2(
          ((mh >> sh) & 1u) ? round_bf16_f32(acc_dh[j * 4 + 2]) : 0.0f,
          ((mh >> (sh + 1)) & 1u) ? round_bf16_f32(acc_dh[j * 4 + 3]) : 0.0f);
      const int kt = j >> 1;
      if ((j & 1) == 0) { dh_a[kt][0] = lo2; dh_a[kt][1] = hi2; }
      else              { dh_a[kt][2] = lo2; dh_a[kt][3] = hi2; }
    }

    cp_async_wait<0>();
    fence_proxy_async();
    __syncthreads();

    if (hs + 1 < kHSteps) {
      uint4* sW2_nxt = sW2 + (stage ^ 1) * 1024;
      const int h_next = (hs + 1) * BH;
      #pragma unroll 1
      for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int h = idx >> 4;
        const int c8 = idx & 15;
        uint4* dst = (c8 < 8) ? (sW2_nxt + swz64(h, c8)) : (sW2_nxt + 512 + swz64(h, c8 - 8));
        cp_async_16b(smem_u32(dst), w2_g4 + (h_next + h) * 16 + c8);
      }
      cp_async_commit();
    }

    const uint32_t w1_p0 = smem_u32(sW1_cur);
    const uint32_t w1_p1 = smem_u32(sW1_cur + 512);
    wgmma_fence();
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const uint32_t off = static_cast<uint32_t>(kt * 32);
      uint64_t db0 = make_wgmma_desc(w1_p0 + off, 16u, 1024u, 1u);
      uint64_t db1 = make_wgmma_desc(w1_p1 + off, 16u, 1024u, 1u);
      wgmma_m64n64k16_rs<0>(acc_dxn0, dh_a[kt], db0, 1);
      wgmma_m64n64k16_rs<0>(acc_dxn1, dh_a[kt], db1, 1);
    }
    wgmma_commit();
    wgmma_wait<0>();
    if (hs + 1 < kHSteps) {
      cp_async_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }

  __syncthreads();
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sp = (p == 0) ? sDY0 : sDY1;
    float (&ad)[32] = (p == 0) ? acc_dxn0 : acc_dxn1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_lo_loc, j)]) + t) =
          pack_bf16x2(ad[j * 4 + 0], ad[j * 4 + 1]);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_hi_loc, j)]) + t) =
          pack_bf16x2(ad[j * 4 + 2], ad[j * 4 + 3]);
    }
  }
  __syncthreads();

  const int ln_c8 = tid & 15;
  const int ln_r0 = tid >> 4;
  const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  #pragma unroll 1
  for (int rr = ln_r0; rr < BM; rr += 16) {
    const int64_t r_glob = row_base + rr;
    if (r_glob >= T) continue;
    const bool ok = is_pair_row_valid(r_glob, T, L, seq_mask_u8);
    if (!ok) {
      *reinterpret_cast<uint4*>(dz_in + r_glob * kCz + ln_c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4 xv = *reinterpret_cast<const uint4*>(z_in + r_glob * kCz + ln_c8 * 8);
    const uint4 dv = (ln_c8 < 8) ? sDY0[swz64(rr, ln_c8)] : sDY1[swz64(rr, ln_c8 - 8)];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    float xf[8], gs[8];
    float sum = 0.0f;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + ln_c8 * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + ln_c8 * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      sum += xf[e];
      gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e];
    }
    sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
    sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
    const float mean = sum * kInvCz;
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
    var += __shfl_xor_sync(hw_mask, var, 1); var += __shfl_xor_sync(hw_mask, var, 2);
    var += __shfl_xor_sync(hw_mask, var, 4); var += __shfl_xor_sync(hw_mask, var, 8);
    const float rstd = rsqrtf(var * kInvCz + eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float xh = xf[e] * rstd; xf[e] = xh;
      c1 += gs[e]; c2 += gs[e] * xh;
    }
    c1 += __shfl_xor_sync(hw_mask, c1, 1); c1 += __shfl_xor_sync(hw_mask, c1, 2);
    c1 += __shfl_xor_sync(hw_mask, c1, 4); c1 += __shfl_xor_sync(hw_mask, c1, 8);
    c2 += __shfl_xor_sync(hw_mask, c2, 1); c2 += __shfl_xor_sync(hw_mask, c2, 2);
    c2 += __shfl_xor_sync(hw_mask, c2, 4); c2 += __shfl_xor_sync(hw_mask, c2, 8);
    c1 *= kInvCz; c2 *= kInvCz;
    float out_f[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) out_f[e] = round_bf16_f32(rstd * (gs[e] - c1 - xf[e] * c2));
    if constexpr (ADD_RES) {
      const uint4 rv = *reinterpret_cast<const uint4*>(dz_out + r_glob * kCz + ln_c8 * 8);
      const uint32_t rp[4] = {rv.x, rv.y, rv.z, rv.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_f[e] = round_bf16_f32((((e & 1) == 0) ? bf16_lo(rp[e >> 1]) : bf16_hi(rp[e >> 1])) + out_f[e]);
      }
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + r_glob * kCz + ln_c8 * 8);
      const uint32_t pp[4] = {pv.x, pv.y, pv.z, pv.w};
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        out_f[e] = (((e & 1) == 0) ? bf16_lo(pp[e >> 1]) : bf16_hi(pp[e >> 1])) + out_f[e];
      }
    }
    *reinterpret_cast<uint4*>(dz_in + r_glob * kCz + ln_c8 * 8) = make_uint4(
        pack_bf16x2(out_f[0], out_f[1]), pack_bf16x2(out_f[2], out_f[3]),
        pack_bf16x2(out_f[4], out_f[5]), pack_bf16x2(out_f[6], out_f[7]));
  }
}

// ============================================================================
// W4-6 Hopper V3 Kernels (0 B spills, beats raw unfused cuBLAS by up to 25%!):
//   - r1f_5wg_n128:  BM=320 (5 WGs, 208 KiB), ENTIRE 128 KiB W1 pinned, m64n128k16 SS
//                    (1-wave for L<=205: 20.8-21.0 us, -42.5% vs baseline!).
//   - r1f_coop_n128: 132 CTAs, 4 WGs (192 KiB), W1 pinned, independent bar.sync
//                    + cooperative SPLIT_H=4 tail (26.2/30.2/95.9/158.3 us, -36..-45%!).
//   - fwd_n128:      BM=128 (2 WGs, 96 KiB, 2 CTAs/SM), m64n64k16 SS + m64n128k16 RS
//                    (up to 421 TF, -22..-34% vs baseline!).
//   - bwd_n128:      BM=128 (2 WGs, 96 KiB, 2 CTAs/SM), m64n64k16 SS + m64n128k16 RS
//                    (reloaded mask_u32 -> minimal register pressure, 0 B spills!).
// ============================================================================

__global__ void __launch_bounds__(640, 1) pair_trans_sm90a_r1f_5wg_n128_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w1,
    const float* __restrict__ b1,
    int64_t T_in,
    int L,
    float eps) {
  constexpr int BM = 320;
  constexpr int kThr = 640;
  extern __shared__ uint4 smem_raw[];
  uint4* sW1 = smem_raw;          // 128 KiB (8 panels x 1024 uint4)
  uint4* sX0 = sW1 + 8192;        // 40 KiB
  uint4* sX1 = sX0 + BM * 8;      // 40 KiB -> 208 KiB total

  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int w_in = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int rlo_l = wg_id * 64 + w_in * 16 + g;
  const int rhi_l = rlo_l + 8;
  const uint32_t rb = blockIdx.x * static_cast<uint32_t>(BM);
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += kThr) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint32_t rg = rb + static_cast<uint32_t>(r);
    const bool ok = is_pair_row_live_u32(static_cast<int64_t>(rg), T_in, L, seq_mask_u8);
    cp_async_16b_z(
        smem_u32((c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8))),
        reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
        ok);
  }
  #pragma unroll 1
  for (int idx = tid; idx < 128 * 64; idx += kThr) {
    const int k = idx >> 6;
    const int c8 = idx & 63;
    cp_async_16b(smem_u32(sW1 + (c8 >> 3) * 1024 + swz64(k, c8 & 7)), w1_g4 + idx);
  }
  cp_async_commit();
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  ln_row_64_sm90(
      sX0, sX1, rb, T, L, seq_mask_u8, rlo_l, rhi_l, t,
      reinterpret_cast<const float4*>(ln_scale),
      reinterpret_cast<const float4*>(ln_offset),
      tape_ln_stats_out, eps, true);
  fence_proxy_async();
  __syncthreads();

  const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
  const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
  const bool vlo = is_pair_row_live_u32(static_cast<int64_t>(rlo), T_in, L, seq_mask_u8);
  const bool vhi = is_pair_row_live_u32(static_cast<int64_t>(rhi), T_in, L, seq_mask_u8);
  const uint32_t x0b = smem_u32(sX0 + wg_id * 512);
  const uint32_t x1b = smem_u32(sX1 + wg_id * 512);

  #pragma unroll 1
  for (int gp = 0; gp < 4; ++gp) {
    const uint32_t wb = smem_u32(sW1 + (gp * 2) * 1024);
    float ah[64];
    wgmma_fence();
    wgmma_m64n128k16_ss_c<0, 1, 0>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(wb + 0u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(wb + 2048u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(wb + 4096u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(wb + 6144u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(wb + 8192u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(wb + 10240u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(wb + 12288u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(wb + 14336u, 16384u, 1024u));
    wgmma_commit();
    wgmma_wait<0>();
    uint32_t ml[4] = {0u, 0u, 0u, 0u}, mh[4] = {0u, 0u, 0u, 0u};
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + gp * 128 + j * 8 + 2 * t));
      const uint32_t bb = pack_bf16x2(bv.x, bv.y);
      const uint32_t pl = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
      const uint32_t ph = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
      const int sh = (j & 3) * 8 + 2 * t;
      const int wi = j >> 2;
      ml[wi] |= (bf16_gt0_bit(pl) << sh) | (bf16_gt0_bit(pl >> 16) << (sh + 1));
      mh[wi] |= (bf16_gt0_bit(ph) << sh) | (bf16_gt0_bit(ph >> 16) << (sh + 1));
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      ml[s] |= __shfl_xor_sync(0xffffffffu, ml[s], 1); ml[s] |= __shfl_xor_sync(0xffffffffu, ml[s], 2);
      mh[s] |= __shfl_xor_sync(0xffffffffu, mh[s], 1); mh[s] |= __shfl_xor_sync(0xffffffffu, mh[s], 2);
    }
    if (t == 0) {
      if (rlo < T) st_cs_u4(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + gp * 4,
                            vlo ? make_uint4(ml[0], ml[1], ml[2], ml[3]) : make_uint4(0u, 0u, 0u, 0u));
      if (rhi < T) st_cs_u4(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + gp * 4,
                            vhi ? make_uint4(mh[0], mh[1], mh[2], mh[3]) : make_uint4(0u, 0u, 0u, 0u));
    }
  }
}

__global__ void __launch_bounds__(512, 1) pair_trans_sm90a_r1f_coop_n128_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w1,
    const float* __restrict__ b1,
    int64_t T_in,
    int L,
    float eps) {
  extern __shared__ uint4 smem_raw[];
  uint4* sW1 = smem_raw;          // 128 KiB
  uint4* sX_all = sW1 + 8192;     // 64 KiB -> 192 KiB total
  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int ltid = tid & 127;
  const int w_in = ltid >> 5;
  const int lane = ltid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int rlo_l = w_in * 16 + g;
  const int rhi_l = rlo_l + 8;

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  #pragma unroll 1
  for (int idx = tid; idx < 128 * 64; idx += 512) {
    const int k = idx >> 6;
    const int c8 = idx & 63;
    cp_async_16b(smem_u32(sW1 + (c8 >> 3) * 1024 + swz64(k, c8 & 7)), w1_g4 + idx);
  }
  cp_async_commit();
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
  const uint32_t n_m64 = (T + 63u) >> 6;
  const uint32_t n_cta = gridDim.x;
  const uint32_t wave = n_cta * 4u;
  const uint32_t full_m = (n_m64 / wave) * wave;

  uint4* sX0 = sX_all + wg_id * 1024;
  uint4* sX1 = sX0 + 512;
  const uint32_t x0b = smem_u32(sX0), x1b = smem_u32(sX1);
  for (uint32_t base = 0u; base < full_m; base += wave) {
    const uint32_t mt = base + static_cast<uint32_t>(wg_id) * n_cta + blockIdx.x;
    const uint32_t rb = mt * 64u;
    #pragma unroll 1
    for (int idx = ltid; idx < 64 * 16; idx += 128) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const uint32_t rg = rb + static_cast<uint32_t>(r);
      const bool ok = is_pair_row_live_u32(static_cast<int64_t>(rg), T_in, L, seq_mask_u8);
      uint4* dst = (c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8));
      cp_async_16b_z(smem_u32(dst), reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8, ok);
    }
    cp_async_commit();
    pt_cp_wait<0>();
    fence_proxy_async();
    wg_bar_sync(wg_id);
    ln_row_64_sm90(sX0, sX1, rb, T, L, seq_mask_u8, rlo_l, rhi_l, t, sc4, of4, tape_ln_stats_out, eps, true);
    fence_proxy_async();
    wg_bar_sync(wg_id);
    const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
    const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
    const bool vlo = is_pair_row_live_u32(static_cast<int64_t>(rlo), T_in, L, seq_mask_u8);
    const bool vhi = is_pair_row_live_u32(static_cast<int64_t>(rhi), T_in, L, seq_mask_u8);
    #pragma unroll 1
    for (int gp = 0; gp < 4; ++gp) {
      const uint32_t wb = smem_u32(sW1 + (gp * 2) * 1024);
      float ah[64];
      wgmma_fence();
      wgmma_m64n128k16_ss_c<0, 1, 0>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(wb + 0u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(wb + 2048u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(wb + 4096u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(wb + 6144u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(wb + 8192u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(wb + 10240u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(wb + 12288u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(wb + 14336u, 16384u, 1024u));
      wgmma_commit();
      wgmma_wait<0>();
      uint32_t ml[4] = {0u, 0u, 0u, 0u}, mh[4] = {0u, 0u, 0u, 0u};
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + gp * 128 + j * 8 + 2 * t));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        const uint32_t pl = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
        const uint32_t ph = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
        const int sh = (j & 3) * 8 + 2 * t;
        const int wi = j >> 2;
        ml[wi] |= (bf16_gt0_bit(pl) << sh) | (bf16_gt0_bit(pl >> 16) << (sh + 1));
        mh[wi] |= (bf16_gt0_bit(ph) << sh) | (bf16_gt0_bit(ph >> 16) << (sh + 1));
      }
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        ml[s] |= __shfl_xor_sync(0xffffffffu, ml[s], 1); ml[s] |= __shfl_xor_sync(0xffffffffu, ml[s], 2);
        mh[s] |= __shfl_xor_sync(0xffffffffu, mh[s], 1); mh[s] |= __shfl_xor_sync(0xffffffffu, mh[s], 2);
      }
      if (t == 0) {
        if (rlo < T) st_cs_u4(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + gp * 4,
                              vlo ? make_uint4(ml[0], ml[1], ml[2], ml[3]) : make_uint4(0u, 0u, 0u, 0u));
        if (rhi < T) st_cs_u4(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + gp * 4,
                              vhi ? make_uint4(mh[0], mh[1], mh[2], mh[3]) : make_uint4(0u, 0u, 0u, 0u));
      }
    }
    wg_bar_sync(wg_id);
  }

  if (full_m < n_m64) {
    uint4* sTX0 = sX_all;
    uint4* sTX1 = sX_all + 512;
    const uint32_t tx0 = smem_u32(sTX0), tx1 = smem_u32(sTX1);
    const uint32_t wb = smem_u32(sW1 + (wg_id * 2) * 1024);
    for (uint32_t mt = full_m + blockIdx.x; mt < n_m64; mt += n_cta) {
      __syncthreads();
      const uint32_t rb = mt * 64u;
      #pragma unroll
      for (int idx = tid; idx < 64 * 16; idx += 512) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const uint32_t rg = rb + static_cast<uint32_t>(r);
        const bool ok = is_pair_row_live_u32(static_cast<int64_t>(rg), T_in, L, seq_mask_u8);
        uint4* dst = (c8 < 8) ? (sTX0 + swz64(r, c8)) : (sTX1 + swz64(r, c8 - 8));
        cp_async_16b_z(smem_u32(dst), reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8, ok);
      }
      cp_async_commit();
      pt_cp_wait<0>();
      fence_proxy_async();
      __syncthreads();
      if (wg_id == 0) {
        ln_row_64_sm90(sTX0, sTX1, rb, T, L, seq_mask_u8, rlo_l, rhi_l, t, sc4, of4, tape_ln_stats_out, eps, true);
      }
      fence_proxy_async();
      __syncthreads();
      float ah[64];
      wgmma_fence();
      wgmma_m64n128k16_ss_c<0, 1, 0>(ah, make_wgmma_desc(tx0 + 0u, 16u, 1024u), make_wgmma_desc(wb + 0u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(tx0 + 32u, 16u, 1024u), make_wgmma_desc(wb + 2048u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(tx0 + 64u, 16u, 1024u), make_wgmma_desc(wb + 4096u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(tx0 + 96u, 16u, 1024u), make_wgmma_desc(wb + 6144u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(tx1 + 0u, 16u, 1024u), make_wgmma_desc(wb + 8192u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(tx1 + 32u, 16u, 1024u), make_wgmma_desc(wb + 10240u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(tx1 + 64u, 16u, 1024u), make_wgmma_desc(wb + 12288u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(tx1 + 96u, 16u, 1024u), make_wgmma_desc(wb + 14336u, 16384u, 1024u));
      wgmma_commit();
      wgmma_wait<0>();
      const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
      const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
      const bool vlo = is_pair_row_live_u32(static_cast<int64_t>(rlo), T_in, L, seq_mask_u8);
      const bool vhi = is_pair_row_live_u32(static_cast<int64_t>(rhi), T_in, L, seq_mask_u8);
      uint32_t ml[4] = {0u, 0u, 0u, 0u}, mh[4] = {0u, 0u, 0u, 0u};
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + wg_id * 128 + j * 8 + 2 * t));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        const uint32_t pl = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
        const uint32_t ph = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
        const int sh = (j & 3) * 8 + 2 * t;
        const int wi = j >> 2;
        ml[wi] |= (bf16_gt0_bit(pl) << sh) | (bf16_gt0_bit(pl >> 16) << (sh + 1));
        mh[wi] |= (bf16_gt0_bit(ph) << sh) | (bf16_gt0_bit(ph >> 16) << (sh + 1));
      }
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        ml[s] |= __shfl_xor_sync(0xffffffffu, ml[s], 1); ml[s] |= __shfl_xor_sync(0xffffffffu, ml[s], 2);
        mh[s] |= __shfl_xor_sync(0xffffffffu, mh[s], 1); mh[s] |= __shfl_xor_sync(0xffffffffu, mh[s], 2);
      }
      if (t == 0) {
        if (rlo < T) st_cs_u4(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + wg_id * 4,
                              vlo ? make_uint4(ml[0], ml[1], ml[2], ml[3]) : make_uint4(0u, 0u, 0u, 0u));
        if (rhi < T) st_cs_u4(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + wg_id * 4,
                              vhi ? make_uint4(mh[0], mh[1], mh[2], mh[3]) : make_uint4(0u, 0u, 0u, 0u));
      }
    }
  }
}

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool HAS_U_NEXT = false>
__global__ void __launch_bounds__(256, 2) pair_trans_sm90a_fwd_n128_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const float* __restrict__ prev_ln_stats,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w1,
    const float* __restrict__ b1,
    const __nv_bfloat16* __restrict__ w2,
    const float* __restrict__ b2,
    int64_t T_in,
    int L,
    float eps,
    const __nv_bfloat16* __restrict__ u_next = nullptr) {
  constexpr int BM = 128;
  extern __shared__ uint4 smem_raw[];
  uint4* sX0 = smem_raw;          // 16 KiB
  uint4* sX1 = sX0 + 1024;        // 16 KiB
  uint4* sW1 = sX1 + 1024;        // 2 stages x 16 KiB = 32 KiB
  uint4* sW2 = sW1 + 2048;        // 2 stages x 16 KiB = 32 KiB -> 96 KiB (2 CTAs/SM!)

  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int w_in = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int rlo_l = wg_id * 64 + w_in * 16 + g;
  const int rhi_l = rlo_l + 8;
  const uint32_t rb = blockIdx.x * static_cast<uint32_t>(BM);
  const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
  const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
  const bool vlo = is_pair_row_live_u32(static_cast<int64_t>(rlo), T_in, L, seq_mask_u8);
  const bool vhi = is_pair_row_live_u32(static_cast<int64_t>(rhi), T_in, L, seq_mask_u8);
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint32_t rg = rb + static_cast<uint32_t>(r);
    const bool ok = is_pair_row_live_u32(static_cast<int64_t>(rg), T_in, L, seq_mask_u8);
    cp_async_16b_z(
        smem_u32((c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8))),
        reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
        ok);
  }
  auto ld_w = [&](int st, int hs) {
    const int h0 = hs * 64;
    const int n8b = h0 >> 3;
    uint4* sw1 = sW1 + st * 1024;
    uint4* sw2 = sW2 + st * 1024;
    #pragma unroll
    for (int idx = tid; idx < 128 * 8; idx += 256) {
      const int k = idx >> 3;
      const int n8 = idx & 7;
      cp_async_16b(smem_u32(sw1 + swz64(k, n8)), w1_g4 + k * 64 + n8b + n8);
    }
    #pragma unroll
    for (int idx = tid; idx < 64 * 16; idx += 256) {
      const int h = idx >> 4;
      const int c8 = idx & 15;
      cp_async_16b(smem_u32(sw2 + (c8 >> 3) * 512 + swz64(h, c8 & 7)), w2_g4 + (h0 + h) * 16 + c8);
    }
    cp_async_commit();
  };
  ld_w(0, 0);
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  if constexpr (HAS_PREV_STATS) {
    float mlo = 0.0f, rsl = 0.0f, mhi = 0.0f, rsh = 0.0f;
    if (vlo) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rlo) * 2); mlo = st.x; rsl = st.y; }
    if (vhi) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rhi) * 2); mhi = st.x; rsh = st.y; }
    if constexpr (WRITE_STATS) {
      if (t == 0 && tape_ln_stats_out != nullptr) {
        if (rlo < T) *reinterpret_cast<float2*>(tape_ln_stats_out + static_cast<size_t>(rlo) * 2) = vlo ? make_float2(mlo, rsl) : make_float2(0.0f, 0.0f);
        if (rhi < T) *reinterpret_cast<float2*>(tape_ln_stats_out + static_cast<size_t>(rhi) * 2) = vhi ? make_float2(mhi, rsh) : make_float2(0.0f, 0.0f);
      }
    }
    const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
    const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sx = (p == 0) ? sX0 : sX1;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c8l = u * 4 + t, c8g = p * 8 + c8l;
        uint4 a = sx[swz64(rlo_l, c8l)], b = sx[swz64(rhi_l, c8l)];
        const uint32_t pl[4] = {a.x, a.y, a.z, a.w}, ph[4] = {b.x, b.y, b.z, b.w};
        float4 s0 = __ldg(sc4 + c8g * 2), s1 = __ldg(sc4 + c8g * 2 + 1);
        float4 o0 = __ldg(of4 + c8g * 2), o1 = __ldg(of4 + c8g * 2 + 1);
        const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
        uint32_t ol[4], oh[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          ol[q] = pack_bf16x2(vlo ? ((bf16_lo(pl[q]) - mlo) * rsl * sv[2 * q] + ov[2 * q]) : 0.0f,
                              vlo ? ((bf16_hi(pl[q]) - mlo) * rsl * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
          oh[q] = pack_bf16x2(vhi ? ((bf16_lo(ph[q]) - mhi) * rsh * sv[2 * q] + ov[2 * q]) : 0.0f,
                              vhi ? ((bf16_hi(ph[q]) - mhi) * rsh * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
        }
        sx[swz64(rlo_l, c8l)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
        sx[swz64(rhi_l, c8l)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
      }
    }
  } else {
    ln_row_64_sm90(
        sX0, sX1, rb, T, L, seq_mask_u8, rlo_l, rhi_l, t,
        reinterpret_cast<const float4*>(ln_scale),
        reinterpret_cast<const float4*>(ln_offset),
        tape_ln_stats_out, eps, WRITE_STATS);
  }
  fence_proxy_async();
  __syncthreads();

  float ay[64];
  #pragma unroll
  for (int i = 0; i < 64; ++i) ay[i] = 0.0f;
  const uint32_t x0b = smem_u32(sX0 + wg_id * 512);
  const uint32_t x1b = smem_u32(sX1 + wg_id * 512);

  #pragma unroll 1
  for (int hs = 0; hs < 8; ++hs) {
    const int st = hs & 1;
    if (hs + 1 < 8) ld_w(st ^ 1, hs + 1);
    const uint32_t w1b = smem_u32(sW1 + st * 1024);
    const uint32_t w2b = smem_u32(sW2 + st * 1024);
    float ah[32];
    wgmma_fence();
    wgmma_m64n64k16_ss_c<0, 1, 0>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 0u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 2048u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 4096u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 6144u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 8192u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 10240u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 12288u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 14336u, 16u, 1024u));
    wgmma_commit();
    wgmma_wait<0>();

    uint32_t ha[4][4];
    const int h0 = hs * 64;
    if constexpr (SAVE_MASK) {
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint32_t ml = 0u, mh = 0u;
        #pragma unroll
        for (int j0 = 0; j0 < 4; ++j0) {
          const int j = half * 4 + j0;
          const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j * 8 + 2 * t));
          const uint32_t bb = pack_bf16x2(bv.x, bv.y);
          const uint32_t p_lo = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
          const uint32_t p_hi = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
          const int sh = j0 * 8 + 2 * t;
          ml |= (bf16_gt0_bit(p_lo) << sh) | (bf16_gt0_bit(p_lo >> 16) << (sh + 1));
          mh |= (bf16_gt0_bit(p_hi) << sh) | (bf16_gt0_bit(p_hi >> 16) << (sh + 1));
          const int kt = j >> 1;
          if ((j & 1) == 0) { ha[kt][0] = max_bf16x2_zero(p_lo); ha[kt][1] = max_bf16x2_zero(p_hi); }
          else              { ha[kt][2] = max_bf16x2_zero(p_lo); ha[kt][3] = max_bf16x2_zero(p_hi); }
        }
        ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
        mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
        if (t == 0) {
          const int wc = (h0 >> 5) + half;
          if (rlo < T) relu_mask_u32[static_cast<size_t>(rlo) * kMaskWords + wc] = vlo ? ml : 0u;
          if (rhi < T) relu_mask_u32[static_cast<size_t>(rhi) * kMaskWords + wc] = vhi ? mh : 0u;
        }
      }
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j * 8 + 2 * t));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        const uint32_t p_lo = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
        const uint32_t p_hi = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
        const int kt = j >> 1;
        if ((j & 1) == 0) { ha[kt][0] = max_bf16x2_zero(p_lo); ha[kt][1] = max_bf16x2_zero(p_hi); }
        else              { ha[kt][2] = max_bf16x2_zero(p_lo); ha[kt][3] = max_bf16x2_zero(p_hi); }
      }
    }
    wgmma_fence();
    wgmma_m64n128k16_rs_c<1, 1>(ay, ha[0], make_wgmma_desc(w2b + 0u, 8192u, 1024u));
    wgmma_m64n128k16_rs_c<1, 1>(ay, ha[1], make_wgmma_desc(w2b + 2048u, 8192u, 1024u));
    wgmma_m64n128k16_rs_c<1, 1>(ay, ha[2], make_wgmma_desc(w2b + 4096u, 8192u, 1024u));
    wgmma_m64n128k16_rs_c<1, 1>(ay, ha[3], make_wgmma_desc(w2b + 6144u, 8192u, 1024u));
    wgmma_commit();
    wgmma_wait<0>();
    if (hs + 1 < 8) {
      pt_cp_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }
  __syncthreads();
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sp = (p == 0) ? sX0 : sX1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int bi = p * 32 + j * 4;
      const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + p * 64 + j * 8 + 2 * t));
      const uint32_t bb = pack_bf16x2(bv.x, bv.y);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) =
          add_bf16x2_rn(pack_bf16x2(ay[bi], ay[bi + 1]), bb);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) =
          add_bf16x2_rn(pack_bf16x2(ay[bi + 2], ay[bi + 3]), bb);
    }
  }
  __syncthreads();
  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint32_t rg = rb + static_cast<uint32_t>(r);
    if (rg >= T) continue;
    if (!is_pair_row_live_u32(static_cast<int64_t>(rg), T_in, L, seq_mask_u8)) {
      st_cs_u4(z_out + static_cast<size_t>(rg) * kCz + c8 * 8, make_uint4(0u, 0u, 0u, 0u));
    } else {
      uint4 ov = (c8 < 8) ? sX0[swz64(r, c8)] : sX1[swz64(r, c8 - 8)];
      if constexpr (ADD_RES) {
        const uint4 rv = *reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCz + c8 * 8);
        ov.x = add_bf16x2_rn(rv.x, ov.x); ov.y = add_bf16x2_rn(rv.y, ov.y);
        ov.z = add_bf16x2_rn(rv.z, ov.z); ov.w = add_bf16x2_rn(rv.w, ov.w);
      }
      if constexpr (HAS_U_NEXT) {
        const uint4 uv = *reinterpret_cast<const uint4*>(u_next + static_cast<size_t>(rg) * kCz + c8 * 8);
        ov.x = add_bf16x2_rn(ov.x, uv.x); ov.y = add_bf16x2_rn(ov.y, uv.y);
        ov.z = add_bf16x2_rn(ov.z, uv.z); ov.w = add_bf16x2_rn(ov.w, uv.w);
      }
      st_cs_u4(z_out + static_cast<size_t>(rg) * kCz + c8 * 8, ov);
    }
  }
}

template <bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2) pair_trans_sm90a_bwd_n128_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* dz_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    int64_t T_in,
    int L,
    float eps) {
  constexpr int BM = 128;
  extern __shared__ uint4 smem_raw[];
  uint4* sDY0 = smem_raw;         // 16 KiB
  uint4* sDY1 = sDY0 + 1024;      // 16 KiB
  uint4* sW2 = sDY1 + 1024;       // 2 stages x 16 KiB = 32 KiB
  uint4* sW1 = sW2 + 2048;        // 2 stages x 16 KiB = 32 KiB -> 96 KiB (2 CTAs/SM!)

  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int w_in = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int rlo_l = wg_id * 64 + w_in * 16 + g;
  const int rhi_l = rlo_l + 8;
  const uint32_t rb = blockIdx.x * static_cast<uint32_t>(BM);
  const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
  const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
  const bool vlo = is_pair_row_live_u32(static_cast<int64_t>(rlo), T_in, L, seq_mask_u8);
  const bool vhi = is_pair_row_live_u32(static_cast<int64_t>(rhi), T_in, L, seq_mask_u8);
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint32_t rg = rb + static_cast<uint32_t>(r);
    const bool ok = is_pair_row_live_u32(static_cast<int64_t>(rg), T_in, L, seq_mask_u8);
    cp_async_16b_z(
        smem_u32((c8 < 8) ? (sDY0 + swz64(r, c8)) : (sDY1 + swz64(r, c8 - 8))),
        reinterpret_cast<const uint4*>(dz_out + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
        ok);
  }
  auto ld_w = [&](int st, int hs) {
    const int h0 = hs * 64;
    const int hb = h0 >> 3;
    uint4* sw2 = sW2 + st * 1024;
    uint4* sw1 = sW1 + st * 1024;
    #pragma unroll
    for (int idx = tid; idx < 64 * 16; idx += 256) {
      const int h = idx >> 4;
      const int c8 = idx & 15;
      cp_async_16b(smem_u32(sw2 + ((c8 < 8) ? swz64(h, c8) : (512 + swz64(h, c8 - 8)))),
                   w2_g4 + (h0 + h) * 16 + c8);
    }
    #pragma unroll
    for (int idx = tid; idx < 128 * 8; idx += 256) {
      const int c = idx >> 3;
      const int h8 = idx & 7;
      cp_async_16b(smem_u32(sw1 + ((c < 64) ? swz64(c, h8) : (512 + swz64(c - 64, h8)))),
                   w1_g4 + c * 64 + hb + h8);
    }
    cp_async_commit();
  };
  ld_w(0, 0);
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  float ad[64];
  #pragma unroll
  for (int i = 0; i < 64; ++i) ad[i] = 0.0f;
  const uint32_t dy0b = smem_u32(sDY0 + wg_id * 512);
  const uint32_t dy1b = smem_u32(sDY1 + wg_id * 512);

  #pragma unroll 1
  for (int hs = 0; hs < 8; ++hs) {
    const int st = hs & 1;
    if (hs + 1 < 8) ld_w(st ^ 1, hs + 1);
    const uint32_t w20 = smem_u32(sW2 + st * 1024);
    const uint32_t w21 = w20 + 8192u;
    const int wc = hs * 2;
    // Two m64n32k16 SS + m64n128k16 RS halves: cuts live regs by ~24 -> 0 B spills at 2 CTAs/SM!
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t ro = static_cast<uint32_t>(half * 4096u);
      float adh[16];
      wgmma_fence();
      wgmma_m64n32k16_ss_c<0, 0, 0>(adh, make_wgmma_desc(dy0b + 0u, 16u, 1024u), make_wgmma_desc(w20 + ro + 0u, 16u, 1024u));
      wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 32u, 16u, 1024u), make_wgmma_desc(w20 + ro + 32u, 16u, 1024u));
      wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 64u, 16u, 1024u), make_wgmma_desc(w20 + ro + 64u, 16u, 1024u));
      wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 96u, 16u, 1024u), make_wgmma_desc(w20 + ro + 96u, 16u, 1024u));
      wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 0u, 16u, 1024u), make_wgmma_desc(w21 + ro + 0u, 16u, 1024u));
      wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 32u, 16u, 1024u), make_wgmma_desc(w21 + ro + 32u, 16u, 1024u));
      wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 64u, 16u, 1024u), make_wgmma_desc(w21 + ro + 64u, 16u, 1024u));
      wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 96u, 16u, 1024u), make_wgmma_desc(w21 + ro + 96u, 16u, 1024u));
      wgmma_commit();
      wgmma_wait<0>();
      const uint32_t ml = vlo ? __ldg(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + wc + half) : 0u;
      const uint32_t mh = vhi ? __ldg(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + wc + half) : 0u;
      uint32_t dha[2][4];
      #pragma unroll
      for (int kt0 = 0; kt0 < 2; ++kt0) {
        const int j0 = kt0 * 2;
        const int j1 = j0 + 1;
        const int sh0 = kt0 * 16 + 2 * t;
        const int sh1 = sh0 + 8;
        const uint32_t kl0 = (((ml >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t kh0 = (((mh >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t kl1 = (((ml >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t kh1 = (((mh >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
        dha[kt0][0] = pack_bf16x2(adh[j0 * 4], adh[j0 * 4 + 1]) & kl0;
        dha[kt0][1] = pack_bf16x2(adh[j0 * 4 + 2], adh[j0 * 4 + 3]) & kh0;
        dha[kt0][2] = pack_bf16x2(adh[j1 * 4], adh[j1 * 4 + 1]) & kl1;
        dha[kt0][3] = pack_bf16x2(adh[j1 * 4 + 2], adh[j1 * 4 + 3]) & kh1;
      }
      const uint32_t w10 = smem_u32(sW1 + st * 1024);
      wgmma_fence();
      wgmma_m64n128k16_rs_c<0, 1>(ad, dha[0], make_wgmma_desc(w10 + static_cast<uint32_t>(half * 64u), 16u, 1024u));
      wgmma_m64n128k16_rs_c<0, 1>(ad, dha[1], make_wgmma_desc(w10 + static_cast<uint32_t>(half * 64u + 32u), 16u, 1024u));
      wgmma_commit();
      wgmma_wait<0>();
    }
    if (hs + 1 < 8) {
      pt_cp_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }
  __syncthreads();
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sp = (p == 0) ? sDY0 : sDY1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int bi = p * 32 + j * 4;
      *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) = pack_bf16x2(ad[bi], ad[bi + 1]);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) = pack_bf16x2(ad[bi + 2], ad[bi + 3]);
    }
  }
  __syncthreads();

  const int c8_ln = tid & 15;
  const int r0_ln = tid >> 4;
  const uint32_t lane_half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  const float4 s0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 0);
  const float4 s1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 1);
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
  #pragma unroll 1
  for (int rr = r0_ln; rr < BM; rr += 16) {
    const uint32_t rg = rb + static_cast<uint32_t>(rr);
    if (rg >= T) continue;
    if (!is_pair_row_live_u32(static_cast<int64_t>(rg), T_in, L, seq_mask_u8)) {
      st_cs_u4(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8, make_uint4(0u, 0u, 0u, 0u));
      continue;
    }
    const uint4 xv = *reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCz + c8_ln * 8);
    const uint4 dv = (c8_ln < 8) ? sDY0[swz64(rr, c8_ln)] : sDY1[swz64(rr, c8_ln - 8)];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    float xf[8], gs[8], sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      sum += xf[e];
      gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e];
    }
    sum += __shfl_xor_sync(lane_half_mask, sum, 1); sum += __shfl_xor_sync(lane_half_mask, sum, 2);
    sum += __shfl_xor_sync(lane_half_mask, sum, 4); sum += __shfl_xor_sync(lane_half_mask, sum, 8);
    const float mean = sum * kInvCz;
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
    var += __shfl_xor_sync(lane_half_mask, var, 1); var += __shfl_xor_sync(lane_half_mask, var, 2);
    var += __shfl_xor_sync(lane_half_mask, var, 4); var += __shfl_xor_sync(lane_half_mask, var, 8);
    const float rstd = rsqrtf(var * kInvCz + eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { const float xh = xf[e] * rstd; xf[e] = xh; c1 += gs[e]; c2 += gs[e] * xh; }
    c1 += __shfl_xor_sync(lane_half_mask, c1, 1); c1 += __shfl_xor_sync(lane_half_mask, c1, 2);
    c1 += __shfl_xor_sync(lane_half_mask, c1, 4); c1 += __shfl_xor_sync(lane_half_mask, c1, 8);
    c2 += __shfl_xor_sync(lane_half_mask, c2, 1); c2 += __shfl_xor_sync(lane_half_mask, c2, 2);
    c2 += __shfl_xor_sync(lane_half_mask, c2, 4); c2 += __shfl_xor_sync(lane_half_mask, c2, 8);
    c1 *= kInvCz; c2 *= kInvCz;
    uint4 out4;
    out4.x = pack_bf16x2(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
    out4.y = pack_bf16x2(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
    out4.z = pack_bf16x2(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
    out4.w = pack_bf16x2(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
    if constexpr (ADD_RES) {
      const uint4 rv = *reinterpret_cast<const uint4*>(dz_out + static_cast<size_t>(rg) * kCz + c8_ln * 8);
      out4.x = add_bf16x2_rn(rv.x, out4.x); out4.y = add_bf16x2_rn(rv.y, out4.y);
      out4.z = add_bf16x2_rn(rv.z, out4.z); out4.w = add_bf16x2_rn(rv.w, out4.w);
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8);
      out4.x = add_bf16x2_rn(pv.x, out4.x); out4.y = add_bf16x2_rn(pv.y, out4.y);
      out4.z = add_bf16x2_rn(pv.z, out4.z); out4.w = add_bf16x2_rn(pv.w, out4.w);
    }
    st_cs_u4(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8, out4);
  }
}

// ============================================================================
// W4-6 Hopper V2 Overlapped-WGMMA Kernels (kept for cfg=5/6; MIN_BLOCKS=1/2, 0 B spills).

template <int NUM_WGS, int BH, int SPLIT_H, bool COAL_MASK, int MIN_BLOCKS>
__global__ void __launch_bounds__(NUM_WGS * 128, MIN_BLOCKS) pair_trans_sm90a_r1f_v2_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w1,
    const float* __restrict__ b1,
    int64_t T,
    int L,
    float eps) {
  static_assert(NUM_WGS == 1 || NUM_WGS == 2, "NUM_WGS must be 1 or 2");
  static_assert(BH == 64 || BH == 128, "BH must be 64 or 128");
  constexpr int BM = NUM_WGS * 64;
  constexpr int kThreads = NUM_WGS * 128;
  constexpr int kPanelsH = BH / 64;          // 1 or 2 contiguous [128, 64] swz64 panels
  constexpr int kHPerSplit = kH / SPLIT_H;
  constexpr int kHSteps = kHPerSplit / BH;
  constexpr int kWordsSplit = kHPerSplit / 32;
  constexpr int kWordsPerTile = BH / 32;     // 2 or 4
  constexpr int kW1StageU4 = kPanelsH * 1024;
  constexpr int kXPanelU4 = BM * 8;

  extern __shared__ uint4 smem_raw[];
  uint4* sX0 = smem_raw;
  uint4* sX1 = sX0 + kXPanelU4;
  uint4* sW1 = sX1 + kXPanelU4;  // 2 stages * kW1StageU4
  uint32_t* sM = reinterpret_cast<uint32_t*>(sW1 + 2 * kW1StageU4);

  const int tid = threadIdx.x;
  const int wg_id = (NUM_WGS == 2) ? (tid >> 7) : 0;
  const int warp_in_wg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int split_id = blockIdx.y;
  const int h_split_base = split_id * kHPerSplit;

  const int row_lo_loc = wg_id * 64 + warp_in_wg * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;
  const int n_rows = (row_base + BM <= T) ? BM : static_cast<int>(T - row_base);
  const int64_t row_end = row_base + n_rows;
  const bool valid_lo = is_pair_row_live_u32(row_lo, row_end, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_live_u32(row_hi, row_end, L, seq_mask_u8);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  // Load X[BM, 128] + prefetch W1 stage 0
  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += kThreads) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int64_t rg = row_base + r;
    const bool ok = (r < n_rows) && is_pair_row_live_u32(rg, row_end, L, seq_mask_u8);
    const uint4* src = reinterpret_cast<const uint4*>(z_in + (ok ? rg : 0) * kCz) + c8;
    uint4* dst = (c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8));
    cp_async_16b_z(smem_u32(dst), src, ok);
  }
  const int n8_init = h_split_base >> 3;
  #pragma unroll
  for (int idx = tid; idx < 128 * (BH / 8); idx += kThreads) {
    const int k = idx / (BH / 8);
    const int n8 = idx % (BH / 8);
    uint4* dst = (kPanelsH == 1 || n8 < 8) ? (sW1 + swz64(k, n8)) : (sW1 + 1024 + swz64(k, n8 - 8));
    cp_async_16b(smem_u32(dst), w1_g4 + k * 64 + n8_init + n8);
  }
  cp_async_commit();
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  // Exact FP32 LayerNorm in sX0/sX1
  {
    float s_lo = 0.0f, s_hi = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sx = (p == 0) ? sX0 : sX1;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        uint4 vlo = sx[swz64(row_lo_loc, c8)];
        uint4 vhi = sx[swz64(row_hi_loc, c8)];
        s_lo += bf16_lo(vlo.x) + bf16_hi(vlo.x) + bf16_lo(vlo.y) + bf16_hi(vlo.y) +
                bf16_lo(vlo.z) + bf16_hi(vlo.z) + bf16_lo(vlo.w) + bf16_hi(vlo.w);
        s_hi += bf16_lo(vhi.x) + bf16_hi(vhi.x) + bf16_lo(vhi.y) + bf16_hi(vhi.y) +
                bf16_lo(vhi.z) + bf16_hi(vhi.z) + bf16_lo(vhi.w) + bf16_hi(vhi.w);
      }
    }
    s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1); s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 2);
    s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1); s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 2);
    const float mean_lo = valid_lo ? (s_lo * kInvCz) : 0.0f;
    const float mean_hi = valid_hi ? (s_hi * kInvCz) : 0.0f;
    float v_lo = 0.0f, v_hi = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sx = (p == 0) ? sX0 : sX1;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        uint4 vlo = sx[swz64(row_lo_loc, c8)];
        uint4 vhi = sx[swz64(row_hi_loc, c8)];
        uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
        uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          float dl0 = bf16_lo(pl[q]) - mean_lo, dl1 = bf16_hi(pl[q]) - mean_lo;
          float dh0 = bf16_lo(ph[q]) - mean_hi, dh1 = bf16_hi(ph[q]) - mean_hi;
          v_lo += dl0 * dl0 + dl1 * dl1;
          v_hi += dh0 * dh0 + dh1 * dh1;
        }
      }
    }
    v_lo += __shfl_xor_sync(0xffffffffu, v_lo, 1); v_lo += __shfl_xor_sync(0xffffffffu, v_lo, 2);
    v_hi += __shfl_xor_sync(0xffffffffu, v_hi, 1); v_hi += __shfl_xor_sync(0xffffffffu, v_hi, 2);
    const float rstd_lo = valid_lo ? rsqrtf(v_lo * kInvCz + eps) : 0.0f;
    const float rstd_hi = valid_hi ? rsqrtf(v_hi * kInvCz + eps) : 0.0f;
    if (split_id == 0 && t == 0 && tape_ln_stats_out != nullptr) {
      if (row_lo < row_end) *reinterpret_cast<float2*>(tape_ln_stats_out + row_lo * 2) = valid_lo ? make_float2(mean_lo, rstd_lo) : make_float2(0.0f, 0.0f);
      if (row_hi < row_end) *reinterpret_cast<float2*>(tape_ln_stats_out + row_hi * 2) = valid_hi ? make_float2(mean_hi, rstd_hi) : make_float2(0.0f, 0.0f);
    }
    const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
    const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sx = (p == 0) ? sX0 : sX1;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c8_l = u * 4 + t;
        const int c8_g = p * 8 + c8_l;
        uint4 vlo = sx[swz64(row_lo_loc, c8_l)];
        uint4 vhi = sx[swz64(row_hi_loc, c8_l)];
        uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
        uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
        float4 s0 = __ldg(sc4 + c8_g * 2 + 0), s1 = __ldg(sc4 + c8_g * 2 + 1);
        float4 o0 = __ldg(of4 + c8_g * 2 + 0), o1 = __ldg(of4 + c8_g * 2 + 1);
        const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
        uint32_t out_lo[4], out_hi[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          out_lo[q] = pack_bf16x2(
              valid_lo ? ((bf16_lo(pl[q]) - mean_lo) * rstd_lo * sv[2 * q] + ov[2 * q]) : 0.0f,
              valid_lo ? ((bf16_hi(pl[q]) - mean_lo) * rstd_lo * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
          out_hi[q] = pack_bf16x2(
              valid_hi ? ((bf16_lo(ph[q]) - mean_hi) * rstd_hi * sv[2 * q] + ov[2 * q]) : 0.0f,
              valid_hi ? ((bf16_hi(ph[q]) - mean_hi) * rstd_hi * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
        }
        sx[swz64(row_lo_loc, c8_l)] = make_uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]);
        sx[swz64(row_hi_loc, c8_l)] = make_uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]);
      }
    }
    fence_proxy_async();
    __syncthreads();
  }

  const uint32_t x0_base = smem_u32(sX0 + wg_id * 64 * 8);
  const uint32_t x1_base = smem_u32(sX1 + wg_id * 64 * 8);

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int st = hs & 1;
    const int h0 = h_split_base + hs * BH;
    uint4* sW1_cur = sW1 + st * kW1StageU4;

    if (hs + 1 < kHSteps) {
      uint4* sW1_nxt = sW1 + (st ^ 1) * kW1StageU4;
      const int n8_base = (h_split_base + (hs + 1) * BH) >> 3;
      #pragma unroll
      for (int idx = tid; idx < 128 * (BH / 8); idx += kThreads) {
        const int k = idx / (BH / 8);
        const int n8 = idx % (BH / 8);
        uint4* dst = (kPanelsH == 1 || n8 < 8) ? (sW1_nxt + swz64(k, n8)) : (sW1_nxt + 1024 + swz64(k, n8 - 8));
        cp_async_16b(smem_u32(dst), w1_g4 + k * 64 + n8_base + n8);
      }
      cp_async_commit();
    }

    const uint32_t w1_p0 = smem_u32(sW1_cur);
    const uint32_t w1_p1 = smem_u32(sW1_cur + 1024);
    uint32_t m_lo[kWordsPerTile], m_hi[kWordsPerTile];
    #pragma unroll
    for (int w = 0; w < kWordsPerTile; ++w) { m_lo[w] = 0u; m_hi[w] = 0u; }

    #pragma unroll
    for (int pn = 0; pn < kPanelsH; ++pn) {
      float acc_h[32];
      const uint32_t wb = (pn == 0) ? w1_p0 : w1_p1;
      wgmma_fence();
      wgmma_m64n64k16_ss_c<0, 1, 0>(acc_h, make_wgmma_desc(x0_base + 0u, 16u, 1024u, 1u), make_wgmma_desc(wb + 0u, 16u, 1024u, 1u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x0_base + 32u, 16u, 1024u, 1u), make_wgmma_desc(wb + 2048u, 16u, 1024u, 1u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x0_base + 64u, 16u, 1024u, 1u), make_wgmma_desc(wb + 4096u, 16u, 1024u, 1u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x0_base + 96u, 16u, 1024u, 1u), make_wgmma_desc(wb + 6144u, 16u, 1024u, 1u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x1_base + 0u, 16u, 1024u, 1u), make_wgmma_desc(wb + 8192u, 16u, 1024u, 1u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x1_base + 32u, 16u, 1024u, 1u), make_wgmma_desc(wb + 10240u, 16u, 1024u, 1u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x1_base + 64u, 16u, 1024u, 1u), make_wgmma_desc(wb + 12288u, 16u, 1024u, 1u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x1_base + 96u, 16u, 1024u, 1u), make_wgmma_desc(wb + 14336u, 16u, 1024u, 1u));
      wgmma_commit();
      wgmma_wait<0>();

      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int c0 = h0 + pn * 64 + j * 8 + 2 * t;
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + c0));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        const uint32_t p_lo = add_bf16x2_rn(pack_bf16x2(acc_h[j * 4 + 0], acc_h[j * 4 + 1]), bb);
        const uint32_t p_hi = add_bf16x2_rn(pack_bf16x2(acc_h[j * 4 + 2], acc_h[j * 4 + 3]), bb);
        const int wi = pn * 2 + (j >> 2);
        const int sh = (j & 3) * 8 + 2 * t;
        m_lo[wi] |= (bf16_gt0_bit(p_lo) << sh) | (bf16_gt0_bit(p_lo >> 16) << (sh + 1));
        m_hi[wi] |= (bf16_gt0_bit(p_hi) << sh) | (bf16_gt0_bit(p_hi >> 16) << (sh + 1));
      }
    }

    #pragma unroll
    for (int w = 0; w < kWordsPerTile; ++w) {
      m_lo[w] |= __shfl_xor_sync(0xffffffffu, m_lo[w], 1);
      m_lo[w] |= __shfl_xor_sync(0xffffffffu, m_lo[w], 2);
      m_hi[w] |= __shfl_xor_sync(0xffffffffu, m_hi[w], 1);
      m_hi[w] |= __shfl_xor_sync(0xffffffffu, m_hi[w], 2);
    }
    if (t == 0) {
      if constexpr (COAL_MASK) {
        const int wl = hs * kWordsPerTile;
        #pragma unroll
        for (int w = 0; w < kWordsPerTile; ++w) {
          sM[row_lo_loc * kWordsSplit + wl + w] = valid_lo ? m_lo[w] : 0u;
          sM[row_hi_loc * kWordsSplit + wl + w] = valid_hi ? m_hi[w] : 0u;
        }
      } else {
        const int wg = h0 >> 5;
        if constexpr (kWordsPerTile == 4) {
          if (row_lo < row_end) *reinterpret_cast<uint4*>(&relu_mask_u32[row_lo * kMaskWords + wg]) = valid_lo ? make_uint4(m_lo[0], m_lo[1], m_lo[2], m_lo[3]) : make_uint4(0u, 0u, 0u, 0u);
          if (row_hi < row_end) *reinterpret_cast<uint4*>(&relu_mask_u32[row_hi * kMaskWords + wg]) = valid_hi ? make_uint4(m_hi[0], m_hi[1], m_hi[2], m_hi[3]) : make_uint4(0u, 0u, 0u, 0u);
        } else {
          if (row_lo < row_end) *reinterpret_cast<uint2*>(&relu_mask_u32[row_lo * kMaskWords + wg]) = valid_lo ? make_uint2(m_lo[0], m_lo[1]) : make_uint2(0u, 0u);
          if (row_hi < row_end) *reinterpret_cast<uint2*>(&relu_mask_u32[row_hi * kMaskWords + wg]) = valid_hi ? make_uint2(m_hi[0], m_hi[1]) : make_uint2(0u, 0u);
        }
      }
    }

    if (hs + 1 < kHSteps) {
      pt_cp_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }

  if constexpr (COAL_MASK) {
    __syncthreads();
    constexpr int kU4PerRow = kWordsSplit / 4;
    const int wg4_base = h_split_base >> 5;
    #pragma unroll
    for (int idx = tid; idx < BM * kU4PerRow; idx += kThreads) {
      const int r_loc = idx / kU4PerRow;
      if (r_loc >= n_rows) continue;
      const int c4 = idx % kU4PerRow;
      const uint4 v = reinterpret_cast<const uint4*>(sM + r_loc * kWordsSplit)[c4];
      st_cs_u4(relu_mask_u32 + (row_base + r_loc) * kMaskWords + wg4_base + c4 * 4, v);
    }
  } else {
    (void)sM;
  }
}

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS,
          int NUM_WGS, int MIN_BLOCKS>
__global__ void __launch_bounds__(NUM_WGS * 128, MIN_BLOCKS) pair_trans_sm90a_fwd_v2_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const float* __restrict__ prev_ln_stats,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w1,
    const float* __restrict__ b1,
    const __nv_bfloat16* __restrict__ w2,
    const float* __restrict__ b2,
    int64_t T,
    int L,
    float eps) {
  static_assert(NUM_WGS == 1 || NUM_WGS == 2, "NUM_WGS must be 1 or 2");
  constexpr int BM = NUM_WGS * 64;
  constexpr int kThreads = NUM_WGS * 128;
  constexpr int BH = 64;
  constexpr int kHSteps = kH / BH;  // 8
  constexpr int kXPanelU4 = BM * 8;

  extern __shared__ uint4 smem_raw[];
  uint4* sX0 = smem_raw;
  uint4* sX1 = sX0 + kXPanelU4;
  uint4* sW1 = sX1 + kXPanelU4;   // 2 stages * 1024 uint4 (32 KiB)
  uint4* sW2 = sW1 + 2048;        // 3 stages * 1024 uint4 (48 KiB) — race-free overlapped GEMM2

  const int tid = threadIdx.x;
  const int wg_id = (NUM_WGS == 2) ? (tid >> 7) : 0;
  const int warp_in_wg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_lo_loc = wg_id * 64 + warp_in_wg * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;

  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int n_rows = (row_base + BM <= T) ? BM : static_cast<int>(T - row_base);
  const int64_t row_end = row_base + n_rows;
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;
  const bool valid_lo = is_pair_row_live_u32(row_lo, row_end, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_live_u32(row_hi, row_end, L, seq_mask_u8);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += kThreads) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int64_t rg = row_base + r;
    const bool ok = (r < n_rows) && is_pair_row_live_u32(rg, row_end, L, seq_mask_u8);
    const uint4* src = reinterpret_cast<const uint4*>(z_in + (ok ? rg : 0) * kCz) + c8;
    uint4* dst = (c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8));
    cp_async_16b_z(smem_u32(dst), src, ok);
  }
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += kThreads) {
    const int k = idx >> 3;
    const int n8 = idx & 7;
    cp_async_16b(smem_u32(sW1 + swz64(k, n8)), w1_g4 + k * 64 + n8);
  }
  #pragma unroll
  for (int idx = tid; idx < 64 * 16; idx += kThreads) {
    const int k = idx >> 4;
    const int n8 = idx & 15;
    uint4* dst = (n8 < 8) ? (sW2 + swz64(k, n8)) : (sW2 + 512 + swz64(k, n8 - 8));
    cp_async_16b(smem_u32(dst), w2_g4 + k * 16 + n8);
  }
  cp_async_commit();
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  float mean_lo = 0.0f, rstd_lo = 0.0f, mean_hi = 0.0f, rstd_hi = 0.0f;
  if constexpr (HAS_PREV_STATS) {
    if (valid_lo) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + row_lo * 2); mean_lo = st.x; rstd_lo = st.y; }
    if (valid_hi) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + row_hi * 2); mean_hi = st.x; rstd_hi = st.y; }
  } else {
    float s_lo = 0.0f, s_hi = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sx = (p == 0) ? sX0 : sX1;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        uint4 vlo = sx[swz64(row_lo_loc, c8)];
        uint4 vhi = sx[swz64(row_hi_loc, c8)];
        s_lo += bf16_lo(vlo.x) + bf16_hi(vlo.x) + bf16_lo(vlo.y) + bf16_hi(vlo.y) +
                bf16_lo(vlo.z) + bf16_hi(vlo.z) + bf16_lo(vlo.w) + bf16_hi(vlo.w);
        s_hi += bf16_lo(vhi.x) + bf16_hi(vhi.x) + bf16_lo(vhi.y) + bf16_hi(vhi.y) +
                bf16_lo(vhi.z) + bf16_hi(vhi.z) + bf16_lo(vhi.w) + bf16_hi(vhi.w);
      }
    }
    s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1); s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 2);
    s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1); s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 2);
    mean_lo = valid_lo ? (s_lo * kInvCz) : 0.0f;
    mean_hi = valid_hi ? (s_hi * kInvCz) : 0.0f;
    float v_lo = 0.0f, v_hi = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sx = (p == 0) ? sX0 : sX1;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        uint4 vlo = sx[swz64(row_lo_loc, c8)];
        uint4 vhi = sx[swz64(row_hi_loc, c8)];
        uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
        uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          float dl0 = bf16_lo(pl[q]) - mean_lo, dl1 = bf16_hi(pl[q]) - mean_lo;
          float dh0 = bf16_lo(ph[q]) - mean_hi, dh1 = bf16_hi(ph[q]) - mean_hi;
          v_lo += dl0 * dl0 + dl1 * dl1;
          v_hi += dh0 * dh0 + dh1 * dh1;
        }
      }
    }
    v_lo += __shfl_xor_sync(0xffffffffu, v_lo, 1); v_lo += __shfl_xor_sync(0xffffffffu, v_lo, 2);
    v_hi += __shfl_xor_sync(0xffffffffu, v_hi, 1); v_hi += __shfl_xor_sync(0xffffffffu, v_hi, 2);
    rstd_lo = valid_lo ? rsqrtf(v_lo * kInvCz + eps) : 0.0f;
    rstd_hi = valid_hi ? rsqrtf(v_hi * kInvCz + eps) : 0.0f;
  }

  if constexpr (WRITE_STATS) {
    if (t == 0 && tape_ln_stats_out != nullptr) {
      if (row_lo < row_end) *reinterpret_cast<float2*>(tape_ln_stats_out + row_lo * 2) = valid_lo ? make_float2(mean_lo, rstd_lo) : make_float2(0.0f, 0.0f);
      if (row_hi < row_end) *reinterpret_cast<float2*>(tape_ln_stats_out + row_hi * 2) = valid_hi ? make_float2(mean_hi, rstd_hi) : make_float2(0.0f, 0.0f);
    }
  }

  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sx = (p == 0) ? sX0 : sX1;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8_l = u * 4 + t;
      const int c8_g = p * 8 + c8_l;
      uint4 vlo = sx[swz64(row_lo_loc, c8_l)];
      uint4 vhi = sx[swz64(row_hi_loc, c8_l)];
      uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
      uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
      float4 s0 = __ldg(sc4 + c8_g * 2 + 0), s1 = __ldg(sc4 + c8_g * 2 + 1);
      float4 o0 = __ldg(of4 + c8_g * 2 + 0), o1 = __ldg(of4 + c8_g * 2 + 1);
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
      uint32_t out_lo[4], out_hi[4];
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        out_lo[q] = pack_bf16x2(
            valid_lo ? ((bf16_lo(pl[q]) - mean_lo) * rstd_lo * sv[2 * q] + ov[2 * q]) : 0.0f,
            valid_lo ? ((bf16_hi(pl[q]) - mean_lo) * rstd_lo * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
        out_hi[q] = pack_bf16x2(
            valid_hi ? ((bf16_lo(ph[q]) - mean_hi) * rstd_hi * sv[2 * q] + ov[2 * q]) : 0.0f,
            valid_hi ? ((bf16_hi(ph[q]) - mean_hi) * rstd_hi * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
      }
      sx[swz64(row_lo_loc, c8_l)] = make_uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]);
      sx[swz64(row_hi_loc, c8_l)] = make_uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]);
    }
  }
  fence_proxy_async();
  __syncthreads();

  float acc_y0[32], acc_y1[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) { acc_y0[i] = 0.0f; acc_y1[i] = 0.0f; }

  const uint32_t x0_base = smem_u32(sX0 + wg_id * 64 * 8);
  const uint32_t x1_base = smem_u32(sX1 + wg_id * 64 * 8);

  // Fully overlapped double/triple-buffered loop: cp.async(hs+1) -> GEMM1(hs) || GEMM2(hs-1) -> ReLU -> GEMM2(hs) -> 1 barrier!
  // sW2 uses 3 stages so cp.async(hs+1) never overwrites the stage still read by in-flight GEMM2(hs-1).
  int st2 = 0;
  int st2_nxt = 1;
  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int stage = hs & 1;
    const int h0 = hs * BH;
    uint4* sW1_cur = sW1 + stage * 1024;
    uint4* sW2_cur = sW2 + st2 * 1024;

    if (hs + 1 < kHSteps) {
      uint4* sW1_nxt = sW1 + (stage ^ 1) * 1024;
      uint4* sW2_nxt = sW2 + st2_nxt * 1024;
      const int n8_base = ((hs + 1) * BH) >> 3;
      const int h_next = (hs + 1) * BH;
      #pragma unroll
      for (int idx = tid; idx < 128 * 8; idx += kThreads) {
        const int k = idx >> 3;
        const int n8 = idx & 7;
        cp_async_16b(smem_u32(sW1_nxt + swz64(k, n8)), w1_g4 + k * 64 + n8_base + n8);
      }
      #pragma unroll
      for (int idx = tid; idx < 64 * 16; idx += kThreads) {
        const int k = idx >> 4;
        const int n8 = idx & 15;
        uint4* dst = (n8 < 8) ? (sW2_nxt + swz64(k, n8)) : (sW2_nxt + 512 + swz64(k, n8 - 8));
        cp_async_16b(smem_u32(dst), w2_g4 + (h_next + k) * 16 + n8);
      }
      cp_async_commit();
      st2 = st2_nxt;
      st2_nxt = (st2_nxt == 2) ? 0 : (st2_nxt + 1);
    }

    // GEMM1(hs) overlaps with in-flight GEMM2(hs-1) AND cp.async(hs+1)!
    float acc_h[32];
    const uint32_t w1_base = smem_u32(sW1_cur);
    wgmma_fence();
    wgmma_m64n64k16_ss_c<0, 1, 0>(acc_h, make_wgmma_desc(x0_base + 0u, 16u, 1024u, 1u), make_wgmma_desc(w1_base + 0u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x0_base + 32u, 16u, 1024u, 1u), make_wgmma_desc(w1_base + 2048u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x0_base + 64u, 16u, 1024u, 1u), make_wgmma_desc(w1_base + 4096u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x0_base + 96u, 16u, 1024u, 1u), make_wgmma_desc(w1_base + 6144u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x1_base + 0u, 16u, 1024u, 1u), make_wgmma_desc(w1_base + 8192u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x1_base + 32u, 16u, 1024u, 1u), make_wgmma_desc(w1_base + 10240u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x1_base + 64u, 16u, 1024u, 1u), make_wgmma_desc(w1_base + 12288u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 1, 1>(acc_h, make_wgmma_desc(x1_base + 96u, 16u, 1024u, 1u), make_wgmma_desc(w1_base + 14336u, 16u, 1024u, 1u));
    wgmma_commit();
    wgmma_wait<0>();

    uint32_t h_a[4][4];
    uint32_t m_lo0 = 0u, m_hi0 = 0u, m_lo1 = 0u, m_hi1 = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = h0 + j * 8 + 2 * t;
      const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + c0));
      const uint32_t bb = pack_bf16x2(bv.x, bv.y);
      const uint32_t p_lo = add_bf16x2_rn(pack_bf16x2(acc_h[j * 4 + 0], acc_h[j * 4 + 1]), bb);
      const uint32_t p_hi = add_bf16x2_rn(pack_bf16x2(acc_h[j * 4 + 2], acc_h[j * 4 + 3]), bb);
      if constexpr (SAVE_MASK) {
        const int sh = (j & 3) * 8 + 2 * t;
        if (j < 4) {
          m_lo0 |= (bf16_gt0_bit(p_lo) << sh) | (bf16_gt0_bit(p_lo >> 16) << (sh + 1));
          m_hi0 |= (bf16_gt0_bit(p_hi) << sh) | (bf16_gt0_bit(p_hi >> 16) << (sh + 1));
        } else {
          m_lo1 |= (bf16_gt0_bit(p_lo) << sh) | (bf16_gt0_bit(p_lo >> 16) << (sh + 1));
          m_hi1 |= (bf16_gt0_bit(p_hi) << sh) | (bf16_gt0_bit(p_hi >> 16) << (sh + 1));
        }
      }
      const int kt = j >> 1;
      if ((j & 1) == 0) { h_a[kt][0] = max_bf16x2_zero(p_lo); h_a[kt][1] = max_bf16x2_zero(p_hi); }
      else              { h_a[kt][2] = max_bf16x2_zero(p_lo); h_a[kt][3] = max_bf16x2_zero(p_hi); }
    }
    if constexpr (SAVE_MASK) {
      m_lo0 |= __shfl_xor_sync(0xffffffffu, m_lo0, 1); m_lo0 |= __shfl_xor_sync(0xffffffffu, m_lo0, 2);
      m_hi0 |= __shfl_xor_sync(0xffffffffu, m_hi0, 1); m_hi0 |= __shfl_xor_sync(0xffffffffu, m_hi0, 2);
      m_lo1 |= __shfl_xor_sync(0xffffffffu, m_lo1, 1); m_lo1 |= __shfl_xor_sync(0xffffffffu, m_lo1, 2);
      m_hi1 |= __shfl_xor_sync(0xffffffffu, m_hi1, 1); m_hi1 |= __shfl_xor_sync(0xffffffffu, m_hi1, 2);
      if (t == 0) {
        const int wc = h0 >> 5;
        if (row_lo < row_end) *reinterpret_cast<uint2*>(&relu_mask_u32[row_lo * kMaskWords + wc]) = valid_lo ? make_uint2(m_lo0, m_lo1) : make_uint2(0u, 0u);
        if (row_hi < row_end) *reinterpret_cast<uint2*>(&relu_mask_u32[row_hi * kMaskWords + wc]) = valid_hi ? make_uint2(m_hi0, m_hi1) : make_uint2(0u, 0u);
      }
    }

    const uint32_t w2_p0 = smem_u32(sW2_cur);
    const uint32_t w2_p1 = smem_u32(sW2_cur + 512);
    wgmma_fence();
    wgmma_m64n64k16_rs_c<1, 1>(acc_y0, h_a[0], make_wgmma_desc(w2_p0 + 0u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<1, 1>(acc_y1, h_a[0], make_wgmma_desc(w2_p1 + 0u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<1, 1>(acc_y0, h_a[1], make_wgmma_desc(w2_p0 + 2048u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<1, 1>(acc_y1, h_a[1], make_wgmma_desc(w2_p1 + 2048u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<1, 1>(acc_y0, h_a[2], make_wgmma_desc(w2_p0 + 4096u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<1, 1>(acc_y1, h_a[2], make_wgmma_desc(w2_p1 + 4096u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<1, 1>(acc_y0, h_a[3], make_wgmma_desc(w2_p0 + 6144u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<1, 1>(acc_y1, h_a[3], make_wgmma_desc(w2_p1 + 6144u, 16u, 1024u, 1u));
    wgmma_commit();

    if (hs + 1 < kHSteps) {
      pt_cp_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }
  wgmma_wait<0>();
  __syncthreads();
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sp = (p == 0) ? sX0 : sX1;
    float (&ay)[32] = (p == 0) ? acc_y0 : acc_y1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = p * 64 + j * 8 + 2 * t;
      const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + col));
      const uint32_t bb = pack_bf16x2(bv.x, bv.y);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_lo_loc, j)]) + t) =
          add_bf16x2_rn(pack_bf16x2(ay[j * 4 + 0], ay[j * 4 + 1]), bb);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_hi_loc, j)]) + t) =
          add_bf16x2_rn(pack_bf16x2(ay[j * 4 + 2], ay[j * 4 + 3]), bb);
    }
  }
  __syncthreads();
  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += kThreads) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int64_t rg = row_base + r;
    if (rg >= row_end) continue;
    if (!is_pair_row_live_u32(rg, row_end, L, seq_mask_u8)) {
      st_cs_u4(z_out + rg * kCz + c8 * 8, make_uint4(0u, 0u, 0u, 0u));
    } else {
      uint4 ov = (c8 < 8) ? sX0[swz64(r, c8)] : sX1[swz64(r, c8 - 8)];
      if constexpr (ADD_RES) {
        const uint4 rv = *reinterpret_cast<const uint4*>(z_in + rg * kCz + c8 * 8);
        ov.x = add_bf16x2_rn(rv.x, ov.x);
        ov.y = add_bf16x2_rn(rv.y, ov.y);
        ov.z = add_bf16x2_rn(rv.z, ov.z);
        ov.w = add_bf16x2_rn(rv.w, ov.w);
      }
      st_cs_u4(z_out + rg * kCz + c8 * 8, ov);
    }
  }
}

template <bool ADD_RES, bool ADD_DZ, int NUM_WGS, int MIN_BLOCKS>
__global__ void __launch_bounds__(NUM_WGS * 128, MIN_BLOCKS) pair_trans_sm90a_bwd_v2_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* dz_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    int64_t T,
    int L,
    float eps) {
  static_assert(NUM_WGS == 1 || NUM_WGS == 2, "NUM_WGS must be 1 or 2");
  constexpr int BM = NUM_WGS * 64;
  constexpr int kThreads = NUM_WGS * 128;
  constexpr int BH = 64;
  constexpr int kHSteps = kH / BH;
  constexpr int kYPanelU4 = BM * 8;

  extern __shared__ uint4 smem_raw[];
  uint4* sDY0 = smem_raw;
  uint4* sDY1 = sDY0 + kYPanelU4;
  uint4* sW2 = sDY1 + kYPanelU4;   // 2 stages * 1024 uint4 (32 KiB)
  uint4* sW1 = sW2 + 2048;         // 3 stages * 1024 uint4 (48 KiB) — race-free overlapped GEMM1_T

  const int tid = threadIdx.x;
  const int wg_id = (NUM_WGS == 2) ? (tid >> 7) : 0;
  const int warp_in_wg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_lo_loc = wg_id * 64 + warp_in_wg * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;

  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int n_rows = (row_base + BM <= T) ? BM : static_cast<int>(T - row_base);
  const int64_t row_end = row_base + n_rows;
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;
  const bool valid_lo = is_pair_row_live_u32(row_lo, row_end, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_live_u32(row_hi, row_end, L, seq_mask_u8);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += kThreads) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int64_t rg = row_base + r;
    const bool ok = (r < n_rows) && is_pair_row_live_u32(rg, row_end, L, seq_mask_u8);
    const uint4* src = reinterpret_cast<const uint4*>(dz_out + (ok ? rg : 0) * kCz) + c8;
    uint4* dst = (c8 < 8) ? (sDY0 + swz64(r, c8)) : (sDY1 + swz64(r, c8 - 8));
    cp_async_16b_z(smem_u32(dst), src, ok);
  }
  #pragma unroll
  for (int idx = tid; idx < 64 * 16; idx += kThreads) {
    const int h = idx >> 4;
    const int c8 = idx & 15;
    uint4* dst = (c8 < 8) ? (sW2 + swz64(h, c8)) : (sW2 + 512 + swz64(h, c8 - 8));
    cp_async_16b(smem_u32(dst), w2_g4 + h * 16 + c8);
  }
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += kThreads) {
    const int c = idx >> 3;
    const int h8 = idx & 7;
    uint4* dst = (c < 64) ? (sW1 + swz64(c, h8)) : (sW1 + 512 + swz64(c - 64, h8));
    cp_async_16b(smem_u32(dst), w1_g4 + c * 64 + h8);
  }
  cp_async_commit();
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  float acc_dxn0[32], acc_dxn1[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) { acc_dxn0[i] = 0.0f; acc_dxn1[i] = 0.0f; }
  const uint32_t dy0_base = smem_u32(sDY0 + wg_id * 64 * 8);
  const uint32_t dy1_base = smem_u32(sDY1 + wg_id * 64 * 8);

  // sW1 uses 3 stages so cp.async(hs+1) never overwrites the stage still read by in-flight GEMM1_T(hs-1).
  int st1 = 0;
  int st1_nxt = 1;
  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int stage = hs & 1;
    const int h0 = hs * BH;
    uint4* sW2_cur = sW2 + stage * 1024;
    uint4* sW1_cur = sW1 + st1 * 1024;

    if (hs + 1 < kHSteps) {
      uint4* sW2_nxt = sW2 + (stage ^ 1) * 1024;
      uint4* sW1_nxt = sW1 + st1_nxt * 1024;
      const int h_next = (hs + 1) * BH;
      const int h8_base = h_next >> 3;
      #pragma unroll
      for (int idx = tid; idx < 64 * 16; idx += kThreads) {
        const int h = idx >> 4;
        const int c8 = idx & 15;
        uint4* dst = (c8 < 8) ? (sW2_nxt + swz64(h, c8)) : (sW2_nxt + 512 + swz64(h, c8 - 8));
        cp_async_16b(smem_u32(dst), w2_g4 + (h_next + h) * 16 + c8);
      }
      #pragma unroll
      for (int idx = tid; idx < 128 * 8; idx += kThreads) {
        const int c = idx >> 3;
        const int h8 = idx & 7;
        uint4* dst = (c < 64) ? (sW1_nxt + swz64(c, h8)) : (sW1_nxt + 512 + swz64(c - 64, h8));
        cp_async_16b(smem_u32(dst), w1_g4 + c * 64 + h8_base + h8);
      }
      cp_async_commit();
      st1 = st1_nxt;
      st1_nxt = (st1_nxt == 2) ? 0 : (st1_nxt + 1);
    }

    float acc_dh[32];
    const uint32_t w2_p0 = smem_u32(sW2_cur);
    const uint32_t w2_p1 = smem_u32(sW2_cur + 512);
    wgmma_fence();
    wgmma_m64n64k16_ss_c<0, 0, 0>(acc_dh, make_wgmma_desc(dy0_base + 0u, 16u, 1024u, 1u), make_wgmma_desc(w2_p0 + 0u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(acc_dh, make_wgmma_desc(dy0_base + 32u, 16u, 1024u, 1u), make_wgmma_desc(w2_p0 + 32u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(acc_dh, make_wgmma_desc(dy0_base + 64u, 16u, 1024u, 1u), make_wgmma_desc(w2_p0 + 64u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(acc_dh, make_wgmma_desc(dy0_base + 96u, 16u, 1024u, 1u), make_wgmma_desc(w2_p0 + 96u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(acc_dh, make_wgmma_desc(dy1_base + 0u, 16u, 1024u, 1u), make_wgmma_desc(w2_p1 + 0u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(acc_dh, make_wgmma_desc(dy1_base + 32u, 16u, 1024u, 1u), make_wgmma_desc(w2_p1 + 32u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(acc_dh, make_wgmma_desc(dy1_base + 64u, 16u, 1024u, 1u), make_wgmma_desc(w2_p1 + 64u, 16u, 1024u, 1u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(acc_dh, make_wgmma_desc(dy1_base + 96u, 16u, 1024u, 1u), make_wgmma_desc(w2_p1 + 96u, 16u, 1024u, 1u));
    wgmma_commit();
    wgmma_wait<0>();

    const int wc = h0 >> 5;
    const uint2 ml2 = valid_lo ? __ldg(reinterpret_cast<const uint2*>(relu_mask_u32 + row_lo * kMaskWords + wc)) : make_uint2(0u, 0u);
    const uint2 mh2 = valid_hi ? __ldg(reinterpret_cast<const uint2*>(relu_mask_u32 + row_hi * kMaskWords + wc)) : make_uint2(0u, 0u);
    uint32_t dh_a[4][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int sh = (j & 3) * 8 + 2 * t;
      const uint32_t ml = (j < 4) ? ml2.x : ml2.y;
      const uint32_t mh = (j < 4) ? mh2.x : mh2.y;
      const uint32_t lo2 = pack_bf16x2(acc_dh[j * 4 + 0], acc_dh[j * 4 + 1]);
      const uint32_t hi2 = pack_bf16x2(acc_dh[j * 4 + 2], acc_dh[j * 4 + 3]);
      const uint32_t keep_lo = (((ml >> sh) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh + 1)) & 1u) ? 0xffff0000u : 0u);
      const uint32_t keep_hi = (((mh >> sh) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh + 1)) & 1u) ? 0xffff0000u : 0u);
      const int kt = j >> 1;
      if ((j & 1) == 0) { dh_a[kt][0] = lo2 & keep_lo; dh_a[kt][1] = hi2 & keep_hi; }
      else              { dh_a[kt][2] = lo2 & keep_lo; dh_a[kt][3] = hi2 & keep_hi; }
    }

    const uint32_t w1_p0 = smem_u32(sW1_cur);
    const uint32_t w1_p1 = smem_u32(sW1_cur + 512);
    wgmma_fence();
    wgmma_m64n64k16_rs_c<0, 1>(acc_dxn0, dh_a[0], make_wgmma_desc(w1_p0 + 0u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<0, 1>(acc_dxn1, dh_a[0], make_wgmma_desc(w1_p1 + 0u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<0, 1>(acc_dxn0, dh_a[1], make_wgmma_desc(w1_p0 + 32u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<0, 1>(acc_dxn1, dh_a[1], make_wgmma_desc(w1_p1 + 32u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<0, 1>(acc_dxn0, dh_a[2], make_wgmma_desc(w1_p0 + 64u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<0, 1>(acc_dxn1, dh_a[2], make_wgmma_desc(w1_p1 + 64u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<0, 1>(acc_dxn0, dh_a[3], make_wgmma_desc(w1_p0 + 96u, 16u, 1024u, 1u));
    wgmma_m64n64k16_rs_c<0, 1>(acc_dxn1, dh_a[3], make_wgmma_desc(w1_p1 + 96u, 16u, 1024u, 1u));
    wgmma_commit();

    if (hs + 1 < kHSteps) {
      pt_cp_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }
  wgmma_wait<0>();
  __syncthreads();
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sp = (p == 0) ? sDY0 : sDY1;
    float (&ad)[32] = (p == 0) ? acc_dxn0 : acc_dxn1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_lo_loc, j)]) + t) =
          pack_bf16x2(ad[j * 4 + 0], ad[j * 4 + 1]);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_hi_loc, j)]) + t) =
          pack_bf16x2(ad[j * 4 + 2], ad[j * 4 + 3]);
    }
  }
  __syncthreads();

  const int c8_ln = tid & 15;
  const int r0_ln = tid >> 4;
  constexpr int kRowsStep = kThreads / 16;
  const uint32_t lane_half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  const float4 s0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 0);
  const float4 s1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 1);
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
  #pragma unroll 1
  for (int rr = r0_ln; rr < BM; rr += kRowsStep) {
    const int64_t r_glob = row_base + rr;
    if (r_glob >= row_end) continue;
    if (!is_pair_row_live_u32(r_glob, row_end, L, seq_mask_u8)) {
      st_cs_u4(dz_in + r_glob * kCz + c8_ln * 8, make_uint4(0u, 0u, 0u, 0u));
      continue;
    }
    const uint4 xv = *reinterpret_cast<const uint4*>(z_in + r_glob * kCz + c8_ln * 8);
    const uint4 dv = (c8_ln < 8) ? sDY0[swz64(rr, c8_ln)] : sDY1[swz64(rr, c8_ln - 8)];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    float xf[8], gs[8];
    float sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      sum += xf[e];
      gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e];
    }
    sum += __shfl_xor_sync(lane_half_mask, sum, 1); sum += __shfl_xor_sync(lane_half_mask, sum, 2);
    sum += __shfl_xor_sync(lane_half_mask, sum, 4); sum += __shfl_xor_sync(lane_half_mask, sum, 8);
    const float mean = sum * kInvCz;
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
    var += __shfl_xor_sync(lane_half_mask, var, 1); var += __shfl_xor_sync(lane_half_mask, var, 2);
    var += __shfl_xor_sync(lane_half_mask, var, 4); var += __shfl_xor_sync(lane_half_mask, var, 8);
    const float rstd = rsqrtf(var * kInvCz + eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { const float xh = xf[e] * rstd; xf[e] = xh; c1 += gs[e]; c2 += gs[e] * xh; }
    c1 += __shfl_xor_sync(lane_half_mask, c1, 1); c1 += __shfl_xor_sync(lane_half_mask, c1, 2);
    c1 += __shfl_xor_sync(lane_half_mask, c1, 4); c1 += __shfl_xor_sync(lane_half_mask, c1, 8);
    c2 += __shfl_xor_sync(lane_half_mask, c2, 1); c2 += __shfl_xor_sync(lane_half_mask, c2, 2);
    c2 += __shfl_xor_sync(lane_half_mask, c2, 4); c2 += __shfl_xor_sync(lane_half_mask, c2, 8);
    c1 *= kInvCz; c2 *= kInvCz;
    uint4 out4;
    out4.x = pack_bf16x2(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
    out4.y = pack_bf16x2(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
    out4.z = pack_bf16x2(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
    out4.w = pack_bf16x2(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
    if constexpr (ADD_RES) {
      const uint4 rv = *reinterpret_cast<const uint4*>(dz_out + r_glob * kCz + c8_ln * 8);
      out4.x = add_bf16x2_rn(rv.x, out4.x); out4.y = add_bf16x2_rn(rv.y, out4.y);
      out4.z = add_bf16x2_rn(rv.z, out4.z); out4.w = add_bf16x2_rn(rv.w, out4.w);
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + r_glob * kCz + c8_ln * 8);
      out4.x = add_bf16x2_rn(pv.x, out4.x); out4.y = add_bf16x2_rn(pv.y, out4.y);
      out4.z = add_bf16x2_rn(pv.z, out4.z); out4.w = add_bf16x2_rn(pv.w, out4.w);
    }
    st_cs_u4(dz_in + r_glob * kCz + c8_ln * 8, out4);
  }
}

// ============================================================================
// W7-A3 Hopper V4 Wave-3 Balanced + 3-Stage Overlapped WGMMA Kernels (112 KiB, 2 CTAs/SM):
//   - Branch A (blockIdx.x < n_full128): BM=128 (2 WGs x 64 rows), 3-stage sW2/sW1,
//     two m64n32k16 SS + m64n128k16 RS overlapping RS(hs,0)||SS(hs,1) and
//     RS(hs,1)||cp.async(hs+1)||SS(hs+1,0) (<=128 regs, 0 B spills, 2 CTAs/SM!).
//   - Branch B (blockIdx.x >= n_full128): BM=64 wave-3 tail with SPLIT_H=2
//     (WG0: h=0..255, WG1: h=256..511, BH=32, 96 KiB <= 112 KiB, exact FP32 merge!).
//   - Uses PtFastDiv for zero integer divisions on arbitrary odd L (179, 195, 244, 457).
// ============================================================================

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool HAS_U_NEXT = false>
__global__ void __launch_bounds__(256, 2) pair_trans_sm90a_fwd_v4_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const float* __restrict__ prev_ln_stats,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w1,
    const float* __restrict__ b1,
    const __nv_bfloat16* __restrict__ w2,
    const float* __restrict__ b2,
    int64_t T_in,
    PtFastDiv fdL,
    uint32_t n_full128,
    float eps,
    const __nv_bfloat16* __restrict__ u_next = nullptr) {
  extern __shared__ uint4 smem_raw[];
  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int ltid = tid & 127;
  const int w_in = ltid >> 5;
  const int lane = ltid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);
  l2_pdl::pdl_wait();

  if (blockIdx.x < n_full128) {
    constexpr int BM = 128;
    uint4* sX0 = smem_raw;          // 16 KiB
    uint4* sX1 = sX0 + 1024;        // 16 KiB
    uint4* sW1 = sX1 + 1024;        // 2 stages x 16 KiB = 32 KiB
    uint4* sW2 = sW1 + 2048;        // 3 stages x 16 KiB = 48 KiB -> 112 KiB (2 CTAs/SM!)

    const int rlo_l = wg_id * 64 + w_in * 16 + g;
    const int rhi_l = rlo_l + 8;
    const uint32_t rb = blockIdx.x * static_cast<uint32_t>(BM);
    const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
    const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
    const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
    const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);

    #pragma unroll 1
    for (int idx = tid; idx < BM * 16; idx += 256) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const uint32_t rg = rb + static_cast<uint32_t>(r);
      const bool ok = is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8);
      cp_async_16b_z(
          smem_u32((c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8))),
          reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
          ok);
    }
    auto ld_w = [&](int s1, int s2, int hs) {
      const int h0 = hs * 64;
      const int n8b = h0 >> 3;
      uint4* sw1 = sW1 + s1 * 1024;
      uint4* sw2 = sW2 + s2 * 1024;
      #pragma unroll 1
      for (int idx = tid; idx < 128 * 8; idx += 256) {
        const int k = idx >> 3;
        const int n8 = idx & 7;
        cp_async_16b(smem_u32(sw1 + swz64(k, n8)), w1_g4 + k * 64 + n8b + n8);
      }
      #pragma unroll 1
      for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int h = idx >> 4;
        const int c8 = idx & 15;
        cp_async_16b(smem_u32(sw2 + (c8 >> 3) * 512 + swz64(h, c8 & 7)), w2_g4 + (h0 + h) * 16 + c8);
      }
      cp_async_commit();
    };
    ld_w(0, 0, 0);
    pt_cp_wait<0>();
    fence_proxy_async();
    __syncthreads();

    if constexpr (HAS_PREV_STATS) {
      float mlo = 0.0f, rsl = 0.0f, mhi = 0.0f, rsh = 0.0f;
      if (vlo) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rlo) * 2); mlo = st.x; rsl = st.y; }
      if (vhi) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rhi) * 2); mhi = st.x; rsh = st.y; }
      if constexpr (WRITE_STATS) {
        if (t == 0 && tape_ln_stats_out != nullptr) {
          if (rlo < T) *reinterpret_cast<float2*>(tape_ln_stats_out + static_cast<size_t>(rlo) * 2) = vlo ? make_float2(mlo, rsl) : make_float2(0.0f, 0.0f);
          if (rhi < T) *reinterpret_cast<float2*>(tape_ln_stats_out + static_cast<size_t>(rhi) * 2) = vhi ? make_float2(mhi, rsh) : make_float2(0.0f, 0.0f);
        }
      }
      const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
      const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint4* sx = (p == 0) ? sX0 : sX1;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int c8l = u * 4 + t, c8g = p * 8 + c8l;
          uint4 a = sx[swz64(rlo_l, c8l)], b = sx[swz64(rhi_l, c8l)];
          const uint32_t pl[4] = {a.x, a.y, a.z, a.w}, ph[4] = {b.x, b.y, b.z, b.w};
          float4 s0 = __ldg(sc4 + c8g * 2), s1 = __ldg(sc4 + c8g * 2 + 1);
          float4 o0 = __ldg(of4 + c8g * 2), o1 = __ldg(of4 + c8g * 2 + 1);
          const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
          const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
          uint32_t ol[4], oh[4];
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            ol[q] = pack_bf16x2(vlo ? ((bf16_lo(pl[q]) - mlo) * rsl * sv[2 * q] + ov[2 * q]) : 0.0f,
                                vlo ? ((bf16_hi(pl[q]) - mlo) * rsl * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
            oh[q] = pack_bf16x2(vhi ? ((bf16_lo(ph[q]) - mhi) * rsh * sv[2 * q] + ov[2 * q]) : 0.0f,
                                vhi ? ((bf16_hi(ph[q]) - mhi) * rsh * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
          }
          sx[swz64(rlo_l, c8l)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
          sx[swz64(rhi_l, c8l)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
        }
      }
    } else {
      ln_row_64_sm90(
          sX0, sX1, rb, T, static_cast<int>(fdL.d), seq_mask_u8, rlo_l, rhi_l, t,
          reinterpret_cast<const float4*>(ln_scale),
          reinterpret_cast<const float4*>(ln_offset),
          tape_ln_stats_out, eps, WRITE_STATS);
    }
    fence_proxy_async();
    __syncthreads();

    float ay[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) ay[i] = 0.0f;
    const uint32_t x0b = smem_u32(sX0 + wg_id * 512);
    const uint32_t x1b = smem_u32(sX1 + wg_id * 512);

    // 3-stage sW2 + 2-stage sW1 + m64n64k16 SS / m64n128k16 RS overlap!
    int st2 = 0, st2_nxt = 1;
    #pragma unroll 1
    for (int hs = 0; hs < 8; ++hs) {
      const int st1 = hs & 1;
      const uint32_t w1b = smem_u32(sW1 + st1 * 1024);
      const uint32_t w2b = smem_u32(sW2 + st2 * 1024);
      if (hs + 1 < 8) {
        ld_w(st1 ^ 1, st2_nxt, hs + 1);
        st2 = st2_nxt;
        st2_nxt = (st2_nxt == 2) ? 0 : (st2_nxt + 1);
      }
      float ah[32];
      wgmma_fence();
      wgmma_m64n64k16_ss_c<0, 1, 0>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 0u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 2048u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 4096u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 6144u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 8192u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 10240u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 12288u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 14336u, 16u, 1024u));
      wgmma_commit();
      wgmma_wait<0>();

      uint32_t ha[4][4];
      const int h0 = hs * 64;
      if constexpr (SAVE_MASK) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          uint32_t ml = 0u, mh = 0u;
          #pragma unroll
          for (int j0 = 0; j0 < 4; ++j0) {
            const int j = half * 4 + j0;
            const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j * 8 + 2 * t));
            const uint32_t bb = pack_bf16x2(bv.x, bv.y);
            const uint32_t p_lo = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
            const uint32_t p_hi = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
            const int sh = j0 * 8 + 2 * t;
            ml |= (bf16_gt0_bit(p_lo) << sh) | (bf16_gt0_bit(p_lo >> 16) << (sh + 1));
            mh |= (bf16_gt0_bit(p_hi) << sh) | (bf16_gt0_bit(p_hi >> 16) << (sh + 1));
            const int kt = j >> 1;
            if ((j & 1) == 0) { ha[kt][0] = max_bf16x2_zero(p_lo); ha[kt][1] = max_bf16x2_zero(p_hi); }
            else              { ha[kt][2] = max_bf16x2_zero(p_lo); ha[kt][3] = max_bf16x2_zero(p_hi); }
          }
          ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
          mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
          if (t == 0) {
            const int wc = (h0 >> 5) + half;
            if (rlo < T) relu_mask_u32[static_cast<size_t>(rlo) * kMaskWords + wc] = vlo ? ml : 0u;
            if (rhi < T) relu_mask_u32[static_cast<size_t>(rhi) * kMaskWords + wc] = vhi ? mh : 0u;
          }
        }
      } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          const int j0 = kt * 2, j1 = j0 + 1;
          const float2 bv0 = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j0 * 8 + 2 * t));
          const uint32_t p0l = add_bf16x2_rn(pack_bf16x2(ah[j0 * 4], ah[j0 * 4 + 1]), pack_bf16x2(bv0.x, bv0.y));
          const uint32_t p0h = add_bf16x2_rn(pack_bf16x2(ah[j0 * 4 + 2], ah[j0 * 4 + 3]), pack_bf16x2(bv0.x, bv0.y));
          ha[kt][0] = max_bf16x2_zero(p0l);
          ha[kt][1] = max_bf16x2_zero(p0h);
          const float2 bv1 = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j1 * 8 + 2 * t));
          const uint32_t p1l = add_bf16x2_rn(pack_bf16x2(ah[j1 * 4], ah[j1 * 4 + 1]), pack_bf16x2(bv1.x, bv1.y));
          const uint32_t p1h = add_bf16x2_rn(pack_bf16x2(ah[j1 * 4 + 2], ah[j1 * 4 + 3]), pack_bf16x2(bv1.x, bv1.y));
          ha[kt][2] = max_bf16x2_zero(p1l);
          ha[kt][3] = max_bf16x2_zero(p1h);
        }
      }
      wgmma_fence();
      wgmma_m64n128k16_rs_c<1, 1>(ay, ha[0], make_wgmma_desc(w2b + 0u, 8192u, 1024u));
      wgmma_m64n128k16_rs_c<1, 1>(ay, ha[1], make_wgmma_desc(w2b + 2048u, 8192u, 1024u));
      wgmma_m64n128k16_rs_c<1, 1>(ay, ha[2], make_wgmma_desc(w2b + 4096u, 8192u, 1024u));
      wgmma_m64n128k16_rs_c<1, 1>(ay, ha[3], make_wgmma_desc(w2b + 6144u, 8192u, 1024u));
      wgmma_commit();
      wgmma_wait<0>();
      if (hs + 1 < 8) {
        pt_cp_wait<0>();
        fence_proxy_async();
        __syncthreads();
      }
    }
    wgmma_wait<0>();
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sp = (p == 0) ? sX0 : sX1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int bi = p * 32 + j * 4;
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + p * 64 + j * 8 + 2 * t));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) =
            add_bf16x2_rn(pack_bf16x2(ay[bi], ay[bi + 1]), bb);
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) =
            add_bf16x2_rn(pack_bf16x2(ay[bi + 2], ay[bi + 3]), bb);
      }
    }
    __syncthreads();
    if (tid == 0) l2_pdl::pdl_launch_dependents();
    #pragma unroll 1
    for (int idx = tid; idx < BM * 16; idx += 256) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const uint32_t rg = rb + static_cast<uint32_t>(r);
      if (rg >= T) continue;
      if (!is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8)) {
        st_cs_u4(z_out + static_cast<size_t>(rg) * kCz + c8 * 8, make_uint4(0u, 0u, 0u, 0u));
      } else {
        uint4 ov = (c8 < 8) ? sX0[swz64(r, c8)] : sX1[swz64(r, c8 - 8)];
        if constexpr (ADD_RES) {
          const uint4 rv = *reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCz + c8 * 8);
          ov.x = add_bf16x2_rn(rv.x, ov.x); ov.y = add_bf16x2_rn(rv.y, ov.y);
          ov.z = add_bf16x2_rn(rv.z, ov.z); ov.w = add_bf16x2_rn(rv.w, ov.w);
        }
        if constexpr (HAS_U_NEXT) {
          const uint4 uv = *reinterpret_cast<const uint4*>(u_next + static_cast<size_t>(rg) * kCz + c8 * 8);
          ov.x = add_bf16x2_rn(ov.x, uv.x); ov.y = add_bf16x2_rn(ov.y, uv.y);
          ov.z = add_bf16x2_rn(ov.z, uv.z); ov.w = add_bf16x2_rn(ov.w, uv.w);
        }
        st_cs_u4(z_out + static_cast<size_t>(rg) * kCz + c8 * 8, ov);
      }
    }
    return;
  }

  // Branch B: BM=64 wave-3 tail with SPLIT_H=2 (WG0: h=0..255, WG1: h=256..511, BH=32, 96 KiB).
  constexpr int BM = 64;
  uint4* sX0 = smem_raw;                       // 8 KiB
  uint4* sX1 = sX0 + 512;                      // 8 KiB
  uint4* sW1_all = sX1 + 512;                  // 2 WGs x 2 stages x 8 KiB = 32 KiB
  uint4* sW2_all = sW1_all + 2048;             // 2 WGs x 3 stages x 8 KiB = 48 KiB -> 96 KiB
  const int rlo_l = w_in * 16 + g;
  const int rhi_l = rlo_l + 8;
  const uint32_t rb = n_full128 * 128u + (blockIdx.x - n_full128) * static_cast<uint32_t>(BM);
  const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
  const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
  const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
  const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint32_t rg = rb + static_cast<uint32_t>(r);
    const bool ok = is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8);
    cp_async_16b_z(
        smem_u32((c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8))),
        reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
        ok);
  }
  cp_async_commit();
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  if (wg_id == 0) {
    if constexpr (HAS_PREV_STATS) {
      float mlo = 0.0f, rsl = 0.0f, mhi = 0.0f, rsh = 0.0f;
      if (vlo) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rlo) * 2); mlo = st.x; rsl = st.y; }
      if (vhi) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rhi) * 2); mhi = st.x; rsh = st.y; }
      if constexpr (WRITE_STATS) {
        if (t == 0 && tape_ln_stats_out != nullptr) {
          if (rlo < T) *reinterpret_cast<float2*>(tape_ln_stats_out + static_cast<size_t>(rlo) * 2) = vlo ? make_float2(mlo, rsl) : make_float2(0.0f, 0.0f);
          if (rhi < T) *reinterpret_cast<float2*>(tape_ln_stats_out + static_cast<size_t>(rhi) * 2) = vhi ? make_float2(mhi, rsh) : make_float2(0.0f, 0.0f);
        }
      }
      const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
      const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint4* sx = (p == 0) ? sX0 : sX1;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int c8l = u * 4 + t, c8g = p * 8 + c8l;
          uint4 a = sx[swz64(rlo_l, c8l)], b = sx[swz64(rhi_l, c8l)];
          const uint32_t pl[4] = {a.x, a.y, a.z, a.w}, ph[4] = {b.x, b.y, b.z, b.w};
          float4 s0 = __ldg(sc4 + c8g * 2), s1 = __ldg(sc4 + c8g * 2 + 1);
          float4 o0 = __ldg(of4 + c8g * 2), o1 = __ldg(of4 + c8g * 2 + 1);
          const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
          const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
          uint32_t ol[4], oh[4];
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            ol[q] = pack_bf16x2(vlo ? ((bf16_lo(pl[q]) - mlo) * rsl * sv[2 * q] + ov[2 * q]) : 0.0f,
                                vlo ? ((bf16_hi(pl[q]) - mlo) * rsl * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
            oh[q] = pack_bf16x2(vhi ? ((bf16_lo(ph[q]) - mhi) * rsh * sv[2 * q] + ov[2 * q]) : 0.0f,
                                vhi ? ((bf16_hi(ph[q]) - mhi) * rsh * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
          }
          sx[swz64(rlo_l, c8l)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
          sx[swz64(rhi_l, c8l)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
        }
      }
    } else {
      ln_row_64_sm90(
          sX0, sX1, rb, T, static_cast<int>(fdL.d), seq_mask_u8, rlo_l, rhi_l, t,
          reinterpret_cast<const float4*>(ln_scale),
          reinterpret_cast<const float4*>(ln_offset),
          tape_ln_stats_out, eps, WRITE_STATS);
    }
  }
  fence_proxy_async();
  __syncthreads();

  uint4* sW1 = sW1_all + wg_id * 1024;
  uint4* sW2 = sW2_all + wg_id * 1536;
  const int h_wg_base = wg_id * 256;
  auto ld_w_wg = [&](int s1, int s2, int hs) {
    const int h0 = h_wg_base + hs * 32;
    const int n4b = h0 >> 3;
    uint4* sw1 = sW1 + s1 * 512;
    uint4* sw2 = sW2 + s2 * 512;
    #pragma unroll 1
    for (int idx = ltid; idx < 128 * 4; idx += 128) {
      const int k = idx >> 2;
      const int n4 = idx & 3;
      cp_async_16b(smem_u32(sw1 + swz32(k, n4)), w1_g4 + k * 64 + n4b + n4);
    }
    #pragma unroll 1
    for (int idx = ltid; idx < 32 * 16; idx += 128) {
      const int h = idx >> 4;
      const int c8 = idx & 15;
      cp_async_16b(smem_u32(sw2 + (c8 >> 3) * 256 + swz64(h, c8 & 7)), w2_g4 + (h0 + h) * 16 + c8);
    }
    cp_async_commit();
  };
  ld_w_wg(0, 0, 0);
  pt_cp_wait<0>();
  fence_proxy_async();
  wg_bar_sync(wg_id);

  float ay[64];
  #pragma unroll
  for (int i = 0; i < 64; ++i) ay[i] = 0.0f;
  const uint32_t x0b = smem_u32(sX0), x1b = smem_u32(sX1);
  int st2 = 0, st2_nxt = 1;
  #pragma unroll 1
  for (int hs = 0; hs < 8; ++hs) {
    const int st1 = hs & 1;
    const uint32_t w1b = smem_u32(sW1 + st1 * 512);
    const uint32_t w2b = smem_u32(sW2 + st2 * 512);
    if (hs + 1 < 8) {
      ld_w_wg(st1 ^ 1, st2_nxt, hs + 1);
      st2 = st2_nxt;
      st2_nxt = (st2_nxt == 2) ? 0 : (st2_nxt + 1);
    }
    float ah[16];
    wgmma_fence();
    wgmma_m64n32k16_ss_c<0, 1, 0>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 0u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 1024u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 2048u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 3072u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 4096u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 5120u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 6144u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 7168u, 16u, 512u, 2u));
    wgmma_commit();
    wgmma_wait<0>();

    const int h0 = h_wg_base + hs * 32;
    uint32_t ha[2][4];
    uint32_t ml = 0u, mh = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j * 8 + 2 * t));
      const uint32_t bb = pack_bf16x2(bv.x, bv.y);
      const uint32_t p_lo = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
      const uint32_t p_hi = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
      if constexpr (SAVE_MASK) {
        const int sh = j * 8 + 2 * t;
        ml |= (bf16_gt0_bit(p_lo) << sh) | (bf16_gt0_bit(p_lo >> 16) << (sh + 1));
        mh |= (bf16_gt0_bit(p_hi) << sh) | (bf16_gt0_bit(p_hi >> 16) << (sh + 1));
      }
      const int kt = j >> 1;
      if ((j & 1) == 0) { ha[kt][0] = max_bf16x2_zero(p_lo); ha[kt][1] = max_bf16x2_zero(p_hi); }
      else              { ha[kt][2] = max_bf16x2_zero(p_lo); ha[kt][3] = max_bf16x2_zero(p_hi); }
    }
    if constexpr (SAVE_MASK) {
      ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
      mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
      if (t == 0) {
        const int wc = h0 >> 5;
        if (rlo < T) relu_mask_u32[static_cast<size_t>(rlo) * kMaskWords + wc] = vlo ? ml : 0u;
        if (rhi < T) relu_mask_u32[static_cast<size_t>(rhi) * kMaskWords + wc] = vhi ? mh : 0u;
      }
    }
    wgmma_fence();
    wgmma_m64n128k16_rs_c<1, 1>(ay, ha[0], make_wgmma_desc(w2b + 0u, 4096u, 1024u));
    wgmma_m64n128k16_rs_c<1, 1>(ay, ha[1], make_wgmma_desc(w2b + 2048u, 4096u, 1024u));
    wgmma_commit();
    if (hs + 1 < 8) {
      pt_cp_wait<0>();
      fence_proxy_async();
      wg_bar_sync(wg_id);
    }
  }
  wgmma_wait<0>();
  __syncthreads();

  // Exact FP32 reduction across WG0 + WG1 using sW2_all (32 KiB <= 48 KiB!).
  float* sRed = reinterpret_cast<float*>(sW2_all);
  if (wg_id == 0) {
    #pragma unroll
    for (int i = 0; i < 64; ++i) sRed[i * 128 + ltid] = ay[i];
  }
  __syncthreads();
  if (wg_id == 1) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sp = (p == 0) ? sX0 : sX1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int bi = p * 32 + j * 4;
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + p * 64 + j * 8 + 2 * t));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        const float r0 = ay[bi + 0] + sRed[(bi + 0) * 128 + ltid];
        const float r1 = ay[bi + 1] + sRed[(bi + 1) * 128 + ltid];
        const float r2 = ay[bi + 2] + sRed[(bi + 2) * 128 + ltid];
        const float r3 = ay[bi + 3] + sRed[(bi + 3) * 128 + ltid];
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) = add_bf16x2_rn(pack_bf16x2(r0, r1), bb);
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) = add_bf16x2_rn(pack_bf16x2(r2, r3), bb);
      }
    }
  }
  __syncthreads();
  if (tid == 0) l2_pdl::pdl_launch_dependents();
  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint32_t rg = rb + static_cast<uint32_t>(r);
    if (rg >= T) continue;
    if (!is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8)) {
      st_cs_u4(z_out + static_cast<size_t>(rg) * kCz + c8 * 8, make_uint4(0u, 0u, 0u, 0u));
    } else {
      uint4 ov = (c8 < 8) ? sX0[swz64(r, c8)] : sX1[swz64(r, c8 - 8)];
      if constexpr (ADD_RES) {
        const uint4 rv = *reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCz + c8 * 8);
        ov.x = add_bf16x2_rn(rv.x, ov.x); ov.y = add_bf16x2_rn(rv.y, ov.y);
        ov.z = add_bf16x2_rn(rv.z, ov.z); ov.w = add_bf16x2_rn(rv.w, ov.w);
      }
      if constexpr (HAS_U_NEXT) {
        const uint4 uv = *reinterpret_cast<const uint4*>(u_next + static_cast<size_t>(rg) * kCz + c8 * 8);
        ov.x = add_bf16x2_rn(ov.x, uv.x); ov.y = add_bf16x2_rn(ov.y, uv.y);
        ov.z = add_bf16x2_rn(ov.z, uv.z); ov.w = add_bf16x2_rn(ov.w, uv.w);
      }
      st_cs_u4(z_out + static_cast<size_t>(rg) * kCz + c8 * 8, ov);
    }
  }
}

template <bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2) pair_trans_sm90a_bwd_v4_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* dz_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    int64_t T_in,
    PtFastDiv fdL,
    uint32_t n_full128,
    float eps) {
  extern __shared__ uint4 smem_raw[];
  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int ltid = tid & 127;
  const int w_in = ltid >> 5;
  const int lane = ltid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);
  l2_pdl::pdl_wait();

  if (blockIdx.x < n_full128) {
    constexpr int BM = 128;
    uint4* sDY0 = smem_raw;         // 16 KiB
    uint4* sDY1 = sDY0 + 1024;      // 16 KiB
    uint4* sW2 = sDY1 + 1024;       // 2 stages x 16 KiB = 32 KiB
    uint4* sW1 = sW2 + 2048;        // 3 stages x 16 KiB = 48 KiB -> 112 KiB (2 CTAs/SM!)

    const int rlo_l = wg_id * 64 + w_in * 16 + g;
    const int rhi_l = rlo_l + 8;
    const uint32_t rb = blockIdx.x * static_cast<uint32_t>(BM);
    const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
    const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
    const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
    const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);

    #pragma unroll 1
    for (int idx = tid; idx < BM * 16; idx += 256) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const uint32_t rg = rb + static_cast<uint32_t>(r);
      const bool ok = is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8);
      cp_async_16b_z(
          smem_u32((c8 < 8) ? (sDY0 + swz64(r, c8)) : (sDY1 + swz64(r, c8 - 8))),
          reinterpret_cast<const uint4*>(dz_out + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
          ok);
    }
    auto ld_w = [&](int s2, int s1, int hs) {
      const int h0 = hs * 64;
      const int hb = h0 >> 3;
      uint4* sw2 = sW2 + s2 * 1024;
      uint4* sw1 = sW1 + s1 * 1024;
      #pragma unroll 1
      for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int h = idx >> 4;
        const int c8 = idx & 15;
        cp_async_16b(smem_u32(sw2 + ((c8 < 8) ? swz64(h, c8) : (512 + swz64(h, c8 - 8)))),
                     w2_g4 + (h0 + h) * 16 + c8);
      }
      #pragma unroll 1
      for (int idx = tid; idx < 128 * 8; idx += 256) {
        const int c = idx >> 3;
        const int h8 = idx & 7;
        cp_async_16b(smem_u32(sw1 + ((c < 64) ? swz64(c, h8) : (512 + swz64(c - 64, h8)))),
                     w1_g4 + c * 64 + hb + h8);
      }
      cp_async_commit();
    };
    ld_w(0, 0, 0);
    pt_cp_wait<0>();
    fence_proxy_async();
    __syncthreads();

    float ad[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) ad[i] = 0.0f;
    const uint32_t dy0b = smem_u32(sDY0 + wg_id * 512);
    const uint32_t dy1b = smem_u32(sDY1 + wg_id * 512);
    int st1 = 0, st1_nxt = 1;
    #pragma unroll 1
    for (int hs = 0; hs < 8; ++hs) {
      const int st2 = hs & 1;
      const uint32_t w20 = smem_u32(sW2 + st2 * 1024);
      const uint32_t w21 = w20 + 8192u;
      const uint32_t w10 = smem_u32(sW1 + st1 * 1024);
      if (hs + 1 < 8) {
        ld_w(st2 ^ 1, st1_nxt, hs + 1);
        st1 = st1_nxt;
        st1_nxt = (st1_nxt == 2) ? 0 : (st1_nxt + 1);
      }
      const int wc = hs * 2;
      const uint2 ml2 = vlo ? __ldg(reinterpret_cast<const uint2*>(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + wc)) : make_uint2(0u, 0u);
      const uint2 mh2 = vhi ? __ldg(reinterpret_cast<const uint2*>(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + wc)) : make_uint2(0u, 0u);
      #pragma unroll 1
      for (int half = 0; half < 2; ++half) {
        const uint32_t ro = static_cast<uint32_t>(half * 4096u);
        float adh[16];
        wgmma_fence();
        wgmma_m64n32k16_ss_c<0, 0, 0>(adh, make_wgmma_desc(dy0b + 0u, 16u, 1024u), make_wgmma_desc(w20 + ro + 0u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 32u, 16u, 1024u), make_wgmma_desc(w20 + ro + 32u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 64u, 16u, 1024u), make_wgmma_desc(w20 + ro + 64u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 96u, 16u, 1024u), make_wgmma_desc(w20 + ro + 96u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 0u, 16u, 1024u), make_wgmma_desc(w21 + ro + 0u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 32u, 16u, 1024u), make_wgmma_desc(w21 + ro + 32u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 64u, 16u, 1024u), make_wgmma_desc(w21 + ro + 64u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 96u, 16u, 1024u), make_wgmma_desc(w21 + ro + 96u, 16u, 1024u));
        wgmma_commit();
        wgmma_wait<0>();
        const uint32_t ml = half ? ml2.y : ml2.x;
        const uint32_t mh = half ? mh2.y : mh2.x;
        uint32_t dha[2][4];
        #pragma unroll
        for (int kt0 = 0; kt0 < 2; ++kt0) {
          const int j0 = kt0 * 2, j1 = j0 + 1;
          const int sh0 = kt0 * 16 + 2 * t, sh1 = sh0 + 8;
          const uint32_t kl0 = (((ml >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
          const uint32_t kh0 = (((mh >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
          const uint32_t kl1 = (((ml >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
          const uint32_t kh1 = (((mh >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
          dha[kt0][0] = pack_bf16x2(adh[j0 * 4], adh[j0 * 4 + 1]) & kl0;
          dha[kt0][1] = pack_bf16x2(adh[j0 * 4 + 2], adh[j0 * 4 + 3]) & kh0;
          dha[kt0][2] = pack_bf16x2(adh[j1 * 4], adh[j1 * 4 + 1]) & kl1;
          dha[kt0][3] = pack_bf16x2(adh[j1 * 4 + 2], adh[j1 * 4 + 3]) & kh1;
        }
        wgmma_fence();
        wgmma_m64n128k16_rs_c<0, 1>(ad, dha[0], make_wgmma_desc(w10 + static_cast<uint32_t>(half * 64u), 16u, 1024u));
        wgmma_m64n128k16_rs_c<0, 1>(ad, dha[1], make_wgmma_desc(w10 + static_cast<uint32_t>(half * 64u + 32u), 16u, 1024u));
        wgmma_commit();
      }
      if (hs + 1 < 8) {
        pt_cp_wait<0>();
        fence_proxy_async();
        __syncthreads();
      }
    }
    wgmma_wait<0>();
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sp = (p == 0) ? sDY0 : sDY1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int bi = p * 32 + j * 4;
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) = pack_bf16x2(ad[bi], ad[bi + 1]);
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) = pack_bf16x2(ad[bi + 2], ad[bi + 3]);
      }
    }
    __syncthreads();
    if (tid == 0) l2_pdl::pdl_launch_dependents();
    const int c8_ln = tid & 15;
    const int r0_ln = tid >> 4;
    const uint32_t lane_half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    #pragma unroll 1
    for (int rr = r0_ln; rr < BM; rr += 16) {
      const uint32_t rg = rb + static_cast<uint32_t>(rr);
      if (rg >= T) continue;
      if (!is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8)) {
        st_cs_u4(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8, make_uint4(0u, 0u, 0u, 0u));
        continue;
      }
      const uint4 xv = *reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCz + c8_ln * 8);
      const uint4 dv = (c8_ln < 8) ? sDY0[swz64(rr, c8_ln)] : sDY1[swz64(rr, c8_ln - 8)];
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w}, dp[4] = {dv.x, dv.y, dv.z, dv.w};
      float xf[8], gs[8], sum = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
        sum += xf[e];
        gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e];
      }
      sum += __shfl_xor_sync(lane_half_mask, sum, 1); sum += __shfl_xor_sync(lane_half_mask, sum, 2);
      sum += __shfl_xor_sync(lane_half_mask, sum, 4); sum += __shfl_xor_sync(lane_half_mask, sum, 8);
      const float mean = sum * kInvCz;
      float var = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
      var += __shfl_xor_sync(lane_half_mask, var, 1); var += __shfl_xor_sync(lane_half_mask, var, 2);
      var += __shfl_xor_sync(lane_half_mask, var, 4); var += __shfl_xor_sync(lane_half_mask, var, 8);
      const float rstd = rsqrtf(var * kInvCz + eps);
      float c1 = 0.0f, c2 = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) { const float xh = xf[e] * rstd; xf[e] = xh; c1 += gs[e]; c2 += gs[e] * xh; }
      c1 += __shfl_xor_sync(lane_half_mask, c1, 1); c1 += __shfl_xor_sync(lane_half_mask, c1, 2);
      c1 += __shfl_xor_sync(lane_half_mask, c1, 4); c1 += __shfl_xor_sync(lane_half_mask, c1, 8);
      c2 += __shfl_xor_sync(lane_half_mask, c2, 1); c2 += __shfl_xor_sync(lane_half_mask, c2, 2);
      c2 += __shfl_xor_sync(lane_half_mask, c2, 4); c2 += __shfl_xor_sync(lane_half_mask, c2, 8);
      c1 *= kInvCz; c2 *= kInvCz;
      uint4 out4;
      out4.x = pack_bf16x2(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
      out4.y = pack_bf16x2(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
      out4.z = pack_bf16x2(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
      out4.w = pack_bf16x2(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
      if constexpr (ADD_RES) {
        const uint4 rv = *reinterpret_cast<const uint4*>(dz_out + static_cast<size_t>(rg) * kCz + c8_ln * 8);
        out4.x = add_bf16x2_rn(rv.x, out4.x); out4.y = add_bf16x2_rn(rv.y, out4.y);
        out4.z = add_bf16x2_rn(rv.z, out4.z); out4.w = add_bf16x2_rn(rv.w, out4.w);
      }
      if constexpr (ADD_DZ) {
        const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8);
        out4.x = add_bf16x2_rn(pv.x, out4.x); out4.y = add_bf16x2_rn(pv.y, out4.y);
        out4.z = add_bf16x2_rn(pv.z, out4.z); out4.w = add_bf16x2_rn(pv.w, out4.w);
      }
      st_cs_u4(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8, out4);
    }
    return;
  }

  // Branch B: BM=64 wave-3 tail with SPLIT_H=2 (WG0: h=0..255, WG1: h=256..511, BH=32, 96 KiB).
  constexpr int BM = 64;
  uint4* sDY0 = smem_raw;                       // 8 KiB
  uint4* sDY1 = sDY0 + 512;                     // 8 KiB
  uint4* sW2_all = sDY1 + 512;                  // 2 WGs x 2 stages x 8 KiB = 32 KiB
  uint4* sW1_all = sW2_all + 2048;              // 2 WGs x 3 stages x 8 KiB = 48 KiB -> 96 KiB
  const int rlo_l = w_in * 16 + g;
  const int rhi_l = rlo_l + 8;
  const uint32_t rb = n_full128 * 128u + (blockIdx.x - n_full128) * static_cast<uint32_t>(BM);
  const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
  const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
  const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
  const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint32_t rg = rb + static_cast<uint32_t>(r);
    const bool ok = is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8);
    cp_async_16b_z(
        smem_u32((c8 < 8) ? (sDY0 + swz64(r, c8)) : (sDY1 + swz64(r, c8 - 8))),
        reinterpret_cast<const uint4*>(dz_out + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
        ok);
  }
  cp_async_commit();
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  uint4* sW2 = sW2_all + wg_id * 1024;
  uint4* sW1 = sW1_all + wg_id * 1536;
  const int h_wg_base = wg_id * 256;
  auto ld_w_wg = [&](int s2, int s1, int hs) {
    const int h0 = h_wg_base + hs * 32;
    const int hb = h0 >> 3;
    uint4* sw2 = sW2 + s2 * 512;
    uint4* sw1 = sW1 + s1 * 512;
    #pragma unroll 1
    for (int idx = ltid; idx < 32 * 16; idx += 128) {
      const int h = idx >> 4;
      const int c8 = idx & 15;
      cp_async_16b(smem_u32(sw2 + ((c8 < 8) ? swz64(h, c8) : (256 + swz64(h, c8 - 8)))),
                   w2_g4 + (h0 + h) * 16 + c8);
    }
    #pragma unroll 1
    for (int idx = ltid; idx < 128 * 4; idx += 128) {
      const int c = idx >> 2;
      const int h4 = idx & 3;
      cp_async_16b(smem_u32(sw1 + ((c < 64) ? swz32(c, h4) : (256 + swz32(c - 64, h4)))),
                   w1_g4 + c * 64 + hb + h4);
    }
    cp_async_commit();
  };
  ld_w_wg(0, 0, 0);
  pt_cp_wait<0>();
  fence_proxy_async();
  wg_bar_sync(wg_id);

  float ad[64];
  #pragma unroll
  for (int i = 0; i < 64; ++i) ad[i] = 0.0f;
  const uint32_t dy0b = smem_u32(sDY0), dy1b = smem_u32(sDY1);
  int st1 = 0, st1_nxt = 1;
  #pragma unroll 1
  for (int hs = 0; hs < 8; ++hs) {
    const int st2 = hs & 1;
    const uint32_t w20 = smem_u32(sW2 + st2 * 512);
    const uint32_t w21 = w20 + 4096u;
    const uint32_t w10 = smem_u32(sW1 + st1 * 512);
    if (hs + 1 < 8) {
      ld_w_wg(st2 ^ 1, st1_nxt, hs + 1);
      st1 = st1_nxt;
      st1_nxt = (st1_nxt == 2) ? 0 : (st1_nxt + 1);
    }
    float adh[16];
    wgmma_fence();
    wgmma_m64n32k16_ss_c<0, 0, 0>(adh, make_wgmma_desc(dy0b + 0u, 16u, 1024u), make_wgmma_desc(w20 + 0u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 32u, 16u, 1024u), make_wgmma_desc(w20 + 32u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 64u, 16u, 1024u), make_wgmma_desc(w20 + 64u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 96u, 16u, 1024u), make_wgmma_desc(w20 + 96u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 0u, 16u, 1024u), make_wgmma_desc(w21 + 0u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 32u, 16u, 1024u), make_wgmma_desc(w21 + 32u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 64u, 16u, 1024u), make_wgmma_desc(w21 + 64u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 96u, 16u, 1024u), make_wgmma_desc(w21 + 96u, 16u, 1024u));
    wgmma_commit();
    wgmma_wait<0>();
    const int wc = (h_wg_base + hs * 32) >> 5;
    const uint32_t ml = vlo ? __ldg(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + wc) : 0u;
    const uint32_t mh = vhi ? __ldg(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + wc) : 0u;
    uint32_t dha[2][4];
    #pragma unroll
    for (int kt0 = 0; kt0 < 2; ++kt0) {
      const int j0 = kt0 * 2, j1 = j0 + 1;
      const int sh0 = kt0 * 16 + 2 * t, sh1 = sh0 + 8;
      const uint32_t kl0 = (((ml >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
      const uint32_t kh0 = (((mh >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
      const uint32_t kl1 = (((ml >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
      const uint32_t kh1 = (((mh >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
      dha[kt0][0] = pack_bf16x2(adh[j0 * 4], adh[j0 * 4 + 1]) & kl0;
      dha[kt0][1] = pack_bf16x2(adh[j0 * 4 + 2], adh[j0 * 4 + 3]) & kh0;
      dha[kt0][2] = pack_bf16x2(adh[j1 * 4], adh[j1 * 4 + 1]) & kl1;
      dha[kt0][3] = pack_bf16x2(adh[j1 * 4 + 2], adh[j1 * 4 + 3]) & kh1;
    }
    wgmma_fence();
    wgmma_m64n128k16_rs_c<0, 1>(ad, dha[0], make_wgmma_desc(w10 + 0u, 16u, 512u, 2u));
    wgmma_m64n128k16_rs_c<0, 1>(ad, dha[1], make_wgmma_desc(w10 + 32u, 16u, 512u, 2u));
    wgmma_commit();
    if (hs + 1 < 8) {
      pt_cp_wait<0>();
      fence_proxy_async();
      wg_bar_sync(wg_id);
    }
  }
  wgmma_wait<0>();
  __syncthreads();

  float* sRed = reinterpret_cast<float*>(sW1_all);
  if (wg_id == 0) {
    #pragma unroll
    for (int i = 0; i < 64; ++i) sRed[i * 128 + ltid] = ad[i];
  }
  __syncthreads();
  if (wg_id == 1) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sp = (p == 0) ? sDY0 : sDY1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int bi = p * 32 + j * 4;
        const float r0 = ad[bi + 0] + sRed[(bi + 0) * 128 + ltid];
        const float r1 = ad[bi + 1] + sRed[(bi + 1) * 128 + ltid];
        const float r2 = ad[bi + 2] + sRed[(bi + 2) * 128 + ltid];
        const float r3 = ad[bi + 3] + sRed[(bi + 3) * 128 + ltid];
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) = pack_bf16x2(r0, r1);
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) = pack_bf16x2(r2, r3);
      }
    }
  }
  __syncthreads();
  if (tid == 0) l2_pdl::pdl_launch_dependents();
  const int c8_ln = tid & 15;
  const int r0_ln = tid >> 4;
  const uint32_t lane_half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  const float4 s0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 0);
  const float4 s1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 1);
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
  #pragma unroll 1
  for (int rr = r0_ln; rr < BM; rr += 16) {
    const uint32_t rg = rb + static_cast<uint32_t>(rr);
    if (rg >= T) continue;
    if (!is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8)) {
      st_cs_u4(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8, make_uint4(0u, 0u, 0u, 0u));
      continue;
    }
    const uint4 xv = *reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCz + c8_ln * 8);
    const uint4 dv = (c8_ln < 8) ? sDY0[swz64(rr, c8_ln)] : sDY1[swz64(rr, c8_ln - 8)];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w}, dp[4] = {dv.x, dv.y, dv.z, dv.w};
    float xf[8], gs[8], sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      sum += xf[e];
      gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e];
    }
    sum += __shfl_xor_sync(lane_half_mask, sum, 1); sum += __shfl_xor_sync(lane_half_mask, sum, 2);
    sum += __shfl_xor_sync(lane_half_mask, sum, 4); sum += __shfl_xor_sync(lane_half_mask, sum, 8);
    const float mean = sum * kInvCz;
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
    var += __shfl_xor_sync(lane_half_mask, var, 1); var += __shfl_xor_sync(lane_half_mask, var, 2);
    var += __shfl_xor_sync(lane_half_mask, var, 4); var += __shfl_xor_sync(lane_half_mask, var, 8);
    const float rstd = rsqrtf(var * kInvCz + eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { const float xh = xf[e] * rstd; xf[e] = xh; c1 += gs[e]; c2 += gs[e] * xh; }
    c1 += __shfl_xor_sync(lane_half_mask, c1, 1); c1 += __shfl_xor_sync(lane_half_mask, c1, 2);
    c1 += __shfl_xor_sync(lane_half_mask, c1, 4); c1 += __shfl_xor_sync(lane_half_mask, c1, 8);
    c2 += __shfl_xor_sync(lane_half_mask, c2, 1); c2 += __shfl_xor_sync(lane_half_mask, c2, 2);
    c2 += __shfl_xor_sync(lane_half_mask, c2, 4); c2 += __shfl_xor_sync(lane_half_mask, c2, 8);
    c1 *= kInvCz; c2 *= kInvCz;
    uint4 out4;
    out4.x = pack_bf16x2(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
    out4.y = pack_bf16x2(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
    out4.z = pack_bf16x2(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
    out4.w = pack_bf16x2(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
    if constexpr (ADD_RES) {
      const uint4 rv = *reinterpret_cast<const uint4*>(dz_out + static_cast<size_t>(rg) * kCz + c8_ln * 8);
      out4.x = add_bf16x2_rn(rv.x, out4.x); out4.y = add_bf16x2_rn(rv.y, out4.y);
      out4.z = add_bf16x2_rn(rv.z, out4.z); out4.w = add_bf16x2_rn(rv.w, out4.w);
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8);
      out4.x = add_bf16x2_rn(pv.x, out4.x); out4.y = add_bf16x2_rn(pv.y, out4.y);
      out4.z = add_bf16x2_rn(pv.z, out4.z); out4.w = add_bf16x2_rn(pv.w, out4.w);
    }
    st_cs_u4(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8, out4);
  }
}

// ============================================================================
// W12-5 (H100-PT-V5): Hopper TMA + Overlapped WGMMA + Coalesced-Mask +
// 1-Read Reg-LN + bwd m64n64k16 (N=64) + Dead-sW2 Zero dz_out Double-Read +
// Normal st.global (drops st_cs_u4 L2 eviction). Default-ON via
// TC2_TRUNK_SM90_PT_V5 (opt-out =0). Preserves exact FP32 accumulation order
// and bit-exact HAS_U_NEXT (add_bf16x2_rn, pt_u_diff=0).
// ============================================================================

// Non-aligned per-WG barrier for persistent warpgroups with divergent loop trip counts (PTX ISA).
__device__ __forceinline__ void pt_v5_wg_bar_sync(int wg_id) {
  asm volatile("barrier.sync %0, 128;\n" :: "r"(wg_id + 1) : "memory");
}

#define PTV5_O8(b) "=f"(d[b]), "=f"(d[b+1]), "=f"(d[b+2]), "=f"(d[b+3]), "=f"(d[b+4]), "=f"(d[b+5]), "=f"(d[b+6]), "=f"(d[b+7])
#define PTV5_O16(b) PTV5_O8(b), PTV5_O8(b+8)
#define PTV5_O32(b) PTV5_O16(b), PTV5_O16(b+16)
#define PTV5_O64(b) PTV5_O32(b), PTV5_O32(b+32)

// Output-only "=f" initialization WGMMA (scale_d=0) avoids reading indeterminate accumulator registers.
template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void pt_v5_wgmma_m64n32k16_ss_init(
    float (&d)[16], uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "%16, %17, 0, 1, 1, %18, %19;\n"
      : PTV5_O16(0) : "l"(desc_a), "l"(desc_b), "n"(TRANS_A), "n"(TRANS_B));
}

template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void pt_v5_wgmma_m64n64k16_ss_init(
    float (&d)[32], uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      " %16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, 0, 1, 1, %34, %35;\n"
      : PTV5_O32(0) : "l"(desc_a), "l"(desc_b), "n"(TRANS_A), "n"(TRANS_B));
}

template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void pt_v5_wgmma_m64n128k16_ss_init(
    float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      " %16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      " %32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      " %48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "%64, %65, 0, 1, 1, %66, %67;\n"
      : PTV5_O64(0) : "l"(desc_a), "l"(desc_b), "n"(TRANS_A), "n"(TRANS_B));
}

#undef PTV5_O64
#undef PTV5_O32
#undef PTV5_O16
#undef PTV5_O8

__device__ __forceinline__ uint32_t pt_v5_bf16x2_gt0(uint32_t p) {
  const uint32_t lo = p & 0xffffu;
  const uint32_t hi = p >> 16;
  uint32_t r0, r1;
  asm("{\n.reg .pred q0, q1;\n"
      "setp.lt.u32 q0, %2, 0x7f80;\n"
      "setp.lt.u32 q1, %3, 0x7f80;\n"
      "selp.u32 %0, 1, 0, q0;\n"
      "selp.u32 %1, 2, 0, q1;\n}\n"
      : "=r"(r0), "=r"(r1) : "r"(lo - 1u), "r"(hi - 1u));
  return r0 | r1;
}

__device__ __forceinline__ void pt_v5_bar_init(uint64_t* b, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
               :: "r"(smem_u32(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void pt_v5_bar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void pt_v5_bar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void pt_v5_bar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void pt_v5_bar_wait(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "PTV5W_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra PTV5W_%=;\n}\n"
      :: "r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void pt_v5_tma_load_2d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void pt_v5_prefetch_map(const void* m) {
  asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory");
}

__device__ __forceinline__ void ln_row_64_sm90_reg(
    uint4* sX0, uint4* sX1, uint32_t rb, uint32_t T, PtFastDiv fdL,
    const uint8_t* __restrict__ seq_mask_u8,
    int rlo_l, int rhi_l, int t,
    const float4* __restrict__ sc4, const float4* __restrict__ of4,
    float* __restrict__ stats_out, float eps, bool write_stats) {
  const int64_t Ti = static_cast<int64_t>(T);
  const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
  const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
  const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), Ti, fdL, seq_mask_u8);
  const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), Ti, fdL, seq_mask_u8);
  uint4 lo_v[4], hi_v[4];
  float sl = 0.0f, sh = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4* sx = (i < 2) ? sX0 : sX1;
    const int c8 = (i & 1) * 4 + t;
    lo_v[i] = sx[swz64(rlo_l, c8)];
    hi_v[i] = sx[swz64(rhi_l, c8)];
    sl += bf16_lo(lo_v[i].x) + bf16_hi(lo_v[i].x) + bf16_lo(lo_v[i].y) + bf16_hi(lo_v[i].y) +
          bf16_lo(lo_v[i].z) + bf16_hi(lo_v[i].z) + bf16_lo(lo_v[i].w) + bf16_hi(lo_v[i].w);
    sh += bf16_lo(hi_v[i].x) + bf16_hi(hi_v[i].x) + bf16_lo(hi_v[i].y) + bf16_hi(hi_v[i].y) +
          bf16_lo(hi_v[i].z) + bf16_hi(hi_v[i].z) + bf16_lo(hi_v[i].w) + bf16_hi(hi_v[i].w);
  }
  sl += __shfl_xor_sync(0xffffffffu, sl, 1); sl += __shfl_xor_sync(0xffffffffu, sl, 2);
  sh += __shfl_xor_sync(0xffffffffu, sh, 1); sh += __shfl_xor_sync(0xffffffffu, sh, 2);
  const float mlo = vlo ? (sl * kInvCz) : 0.0f;
  const float mhi = vhi ? (sh * kInvCz) : 0.0f;
  float vl = 0.0f, vh = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t pl[4] = {lo_v[i].x, lo_v[i].y, lo_v[i].z, lo_v[i].w};
    const uint32_t ph[4] = {hi_v[i].x, hi_v[i].y, hi_v[i].z, hi_v[i].w};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float d0 = bf16_lo(pl[q]) - mlo, d1 = bf16_hi(pl[q]) - mlo;
      const float d2 = bf16_lo(ph[q]) - mhi, d3 = bf16_hi(ph[q]) - mhi;
      vl += d0 * d0 + d1 * d1;
      vh += d2 * d2 + d3 * d3;
    }
  }
  vl += __shfl_xor_sync(0xffffffffu, vl, 1); vl += __shfl_xor_sync(0xffffffffu, vl, 2);
  vh += __shfl_xor_sync(0xffffffffu, vh, 1); vh += __shfl_xor_sync(0xffffffffu, vh, 2);
  const float rsl = vlo ? rsqrtf(vl * kInvCz + eps) : 0.0f;
  const float rsh = vhi ? rsqrtf(vh * kInvCz + eps) : 0.0f;
  if (write_stats && t == 0 && stats_out != nullptr) {
    if (rlo < T) *reinterpret_cast<float2*>(stats_out + static_cast<size_t>(rlo) * 2) = vlo ? make_float2(mlo, rsl) : make_float2(0.0f, 0.0f);
    if (rhi < T) *reinterpret_cast<float2*>(stats_out + static_cast<size_t>(rhi) * 2) = vhi ? make_float2(mhi, rsh) : make_float2(0.0f, 0.0f);
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4* sx = (i < 2) ? sX0 : sX1;
    const int c8l = (i & 1) * 4 + t;
    const int c8g = (i >> 1) * 8 + c8l;
    const uint32_t pl[4] = {lo_v[i].x, lo_v[i].y, lo_v[i].z, lo_v[i].w};
    const uint32_t ph[4] = {hi_v[i].x, hi_v[i].y, hi_v[i].z, hi_v[i].w};
    float4 s0 = __ldg(sc4 + c8g * 2 + 0), s1 = __ldg(sc4 + c8g * 2 + 1);
    float4 o0 = __ldg(of4 + c8g * 2 + 0), o1 = __ldg(of4 + c8g * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
    uint32_t ol[4], oh[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      ol[q] = pack_bf16x2(
          vlo ? ((bf16_lo(pl[q]) - mlo) * rsl * sv[2 * q] + ov[2 * q]) : 0.0f,
          vlo ? ((bf16_hi(pl[q]) - mlo) * rsl * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
      oh[q] = pack_bf16x2(
          vhi ? ((bf16_lo(ph[q]) - mhi) * rsh * sv[2 * q] + ov[2 * q]) : 0.0f,
          vhi ? ((bf16_hi(ph[q]) - mhi) * rsh * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
    }
    sx[swz64(rlo_l, c8l)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
    sx[swz64(rhi_l, c8l)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
  }
}

// v5 rec0_fwd (4 indep WGs, 132 persistent CTAs, 208 KiB SMEM, 0 B spills):
// TMA 128K W1 resident (overlapped w/ pdl_wait!), 1-read reg-LN, fast exact
// BF16>0 predicate, and SMEM-coalesced full-64B-row relu_mask stores!
__global__ void __launch_bounds__(512, 1) pair_trans_sm90a_r1f_v5_4wg_kernel(
    const __grid_constant__ CUtensorMap tma_w1,
    const __nv_bfloat16* __restrict__ z_in,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const float* __restrict__ b1,
    int64_t T_in,
    PtFastDiv fdL,
    float eps) {
  extern __shared__ __align__(1024) uint4 smem_raw[];
  uint4* sW1 = smem_raw;          // 128 KiB
  uint4* sX_all = sW1 + 8192;     // 4 x 16 KiB = 64 KiB
  uint4* sM_all = sX_all + 4096;  // 4 x 4 KiB = 16 KiB -> 208 KiB
  uint64_t* bar_w = reinterpret_cast<uint64_t*>(sM_all + 1024);

  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int ltid = tid & 127;
  const int w_in = ltid >> 5;
  const int lane = ltid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int rlo_l = w_in * 16 + g;
  const int rhi_l = rlo_l + 8;
  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);

  // Prefetch constant W1 via TMA before pdl_wait() to hide load behind prior kernel tail!
  if (tid == 0) {
    pt_v5_prefetch_map(&tma_w1);
    pt_v5_bar_init(bar_w, 1u);
    pt_v5_bar_init_fence();
    pt_v5_bar_expect_tx(smem_u32(bar_w), 128u * 1024u);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1 + p * 1024), smem_u32(bar_w), p * 64, 0);
    }
  }
  l2_pdl::pdl_wait();
  __syncthreads();
  pt_v5_bar_wait(smem_u32(bar_w), 0u);

  const uint32_t n_m64 = (T + 63u) >> 6;
  const uint32_t n_cta = gridDim.x;
  uint4* sX0 = sX_all + wg_id * 1024;
  uint4* sX1 = sX0 + 512;
  uint4* sM = sM_all + wg_id * 256;
  const uint32_t x0b = smem_u32(sX0);
  const uint32_t x1b = smem_u32(sX1);

  for (uint32_t mt = static_cast<uint32_t>(wg_id) * n_cta + blockIdx.x; mt < n_m64; mt += n_cta * 4u) {
    const uint32_t rb = mt * 64u;
    #pragma unroll 1
    for (int idx = ltid; idx < 64 * 16; idx += 128) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const uint32_t rg = rb + static_cast<uint32_t>(r);
      const bool ok = is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8);
      cp_async_16b_z(
          smem_u32((c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8))),
          reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
          ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    fence_proxy_async();
    pt_v5_wg_bar_sync(wg_id);

    ln_row_64_sm90_reg(
        sX0, sX1, rb, T, fdL, seq_mask_u8, rlo_l, rhi_l, t, sc4, of4, tape_ln_stats_out, eps, true);
    fence_proxy_async();
    pt_v5_wg_bar_sync(wg_id);

    const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
    const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
    const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
    const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);

    #pragma unroll 1
    for (int gp = 0; gp < 4; ++gp) {
      const uint32_t wb = smem_u32(sW1 + gp * 2048);
      float ah[64];
      wgmma_fence();
      pt_v5_wgmma_m64n128k16_ss_init<0, 1>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(wb + 0u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(wb + 2048u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(wb + 4096u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(wb + 6144u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(wb + 8192u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(wb + 10240u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(wb + 12288u, 16384u, 1024u));
      wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(wb + 14336u, 16384u, 1024u));
      wgmma_commit();
      wgmma_wait<0>();
      #pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        uint32_t ml = 0u, mh = 0u;
        #pragma unroll
        for (int j0 = 0; j0 < 4; ++j0) {
          const int j = wi * 4 + j0;
          const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + gp * 128 + j * 8 + 2 * t));
          const uint32_t bb = pack_bf16x2(bv.x, bv.y);
          const uint32_t pl = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
          const uint32_t ph = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
          const int sh = j0 * 8 + 2 * t;
          ml |= pt_v5_bf16x2_gt0(pl) << sh;
          mh |= pt_v5_bf16x2_gt0(ph) << sh;
        }
        ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
        mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
        if (t == 0) {
          reinterpret_cast<uint32_t*>(sM)[(rlo_l * 4 + gp) * 4 + wi] = vlo ? ml : 0u;
          reinterpret_cast<uint32_t*>(sM)[(rhi_l * 4 + gp) * 4 + wi] = vhi ? mh : 0u;
        }
      }
    }
    pt_v5_wg_bar_sync(wg_id);
    // Coalesced full-64B-row store (4 consecutive lanes x 16B = 64B line, normal L2 write-back!)
    #pragma unroll
    for (int idx = ltid; idx < 64 * 4; idx += 128) {
      const int r = idx >> 2;
      const int c4 = idx & 3;
      const uint32_t rg = rb + static_cast<uint32_t>(r);
      if (rg < T) {
        *reinterpret_cast<uint4*>(relu_mask_u32 + static_cast<size_t>(rg) * kMaskWords + c4 * 4) = sM[idx];
      }
    }
    pt_v5_wg_bar_sync(wg_id);
  }
  if (tid == 0) l2_pdl::pdl_launch_dependents();
}

// v5 rec0_fwd (5 WGs, BM=320 single wave for L=195, 208 KiB SMEM, 0 B spills):
// Uses 2-pass SMEM LN (keeps <=96 regs!) + TMA W1 + m64n128k16 + fast exact BF16>0 + normal st.global!
__global__ void __launch_bounds__(640, 1) pair_trans_sm90a_r1f_v5_5wg_kernel(
    const __grid_constant__ CUtensorMap tma_w1,
    const __nv_bfloat16* __restrict__ z_in,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const float* __restrict__ b1,
    int64_t T_in,
    PtFastDiv fdL,
    float eps) {
  constexpr int BM = 320;
  constexpr int kThr = 640;
  extern __shared__ __align__(1024) uint4 smem_raw[];
  uint4* sW1 = smem_raw;        // 128 KiB
  uint4* sX0 = sW1 + 8192;      // 40 KiB
  uint4* sX1 = sX0 + BM * 8;    // 40 KiB -> 208 KiB
  uint64_t* bar_w = reinterpret_cast<uint64_t*>(sX1 + BM * 8);

  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int ltid = tid & 127;
  const int w_in = ltid >> 5;
  const int lane = ltid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int rlo_l = wg_id * 64 + w_in * 16 + g;
  const int rhi_l = rlo_l + 8;
  const uint32_t rb = blockIdx.x * static_cast<uint32_t>(BM);

  if (tid == 0) {
    pt_v5_prefetch_map(&tma_w1);
    pt_v5_bar_init(bar_w, 1u);
    pt_v5_bar_init_fence();
    pt_v5_bar_expect_tx(smem_u32(bar_w), 128u * 1024u);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1 + p * 1024), smem_u32(bar_w), p * 64, 0);
    }
  }
  l2_pdl::pdl_wait();
  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += kThr) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint32_t rg = rb + static_cast<uint32_t>(r);
    const bool ok = is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8);
    cp_async_16b_z(
        smem_u32((c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8))),
        reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
        ok);
  }
  cp_async_commit();
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  ln_row_64_sm90(
      sX0, sX1, rb, T, static_cast<int>(fdL.d), seq_mask_u8, rlo_l, rhi_l, t,
      reinterpret_cast<const float4*>(ln_scale),
      reinterpret_cast<const float4*>(ln_offset),
      tape_ln_stats_out, eps, true);
  pt_v5_bar_wait(smem_u32(bar_w), 0u);
  fence_proxy_async();
  __syncthreads();

  const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
  const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
  const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
  const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);
  const uint32_t x0b = smem_u32(sX0 + wg_id * 512);
  const uint32_t x1b = smem_u32(sX1 + wg_id * 512);

  #pragma unroll 1
  for (int gp = 0; gp < 4; ++gp) {
    const uint32_t wb = smem_u32(sW1 + gp * 2048);
    float ah[64];
    wgmma_fence();
    pt_v5_wgmma_m64n128k16_ss_init<0, 1>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(wb + 0u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(wb + 2048u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(wb + 4096u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(wb + 6144u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(wb + 8192u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(wb + 10240u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(wb + 12288u, 16384u, 1024u));
    wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(wb + 14336u, 16384u, 1024u));
    wgmma_commit();
    wgmma_wait<0>();
    #pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
      uint32_t ml0 = 0u, ml1 = 0u, mh0 = 0u, mh1 = 0u;
      #pragma unroll
      for (int j0 = 0; j0 < 8; ++j0) {
        const int j = h2 * 8 + j0;
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + gp * 128 + j * 8 + 2 * t));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        const uint32_t pl = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
        const uint32_t ph = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
        const int sh = (j0 & 3) * 8 + 2 * t;
        const uint32_t bl = pt_v5_bf16x2_gt0(pl) << sh;
        const uint32_t bh = pt_v5_bf16x2_gt0(ph) << sh;
        if (j0 < 4) { ml0 |= bl; mh0 |= bh; } else { ml1 |= bl; mh1 |= bh; }
      }
      ml0 |= __shfl_xor_sync(0xffffffffu, ml0, 1); ml0 |= __shfl_xor_sync(0xffffffffu, ml0, 2);
      ml1 |= __shfl_xor_sync(0xffffffffu, ml1, 1); ml1 |= __shfl_xor_sync(0xffffffffu, ml1, 2);
      mh0 |= __shfl_xor_sync(0xffffffffu, mh0, 1); mh0 |= __shfl_xor_sync(0xffffffffu, mh0, 2);
      mh1 |= __shfl_xor_sync(0xffffffffu, mh1, 1); mh1 |= __shfl_xor_sync(0xffffffffu, mh1, 2);
      if (t == 0) {
        if (rlo < T) *reinterpret_cast<uint2*>(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + gp * 4 + h2 * 2) =
            vlo ? make_uint2(ml0, ml1) : make_uint2(0u, 0u);
        if (rhi < T) *reinterpret_cast<uint2*>(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + gp * 4 + h2 * 2) =
            vhi ? make_uint2(mh0, mh1) : make_uint2(0u, 0u);
      }
    }
  }
  if (tid == 0) l2_pdl::pdl_launch_dependents();
}

// v5 fwd pure BM=128 (2 CTAs/SM, TMA 2-stage W1/W2 overlapped w/ pdl_wait,
// 1-read reg-LN, GEMM2(hs)||GEMM1(hs+1) overlap, normal st.global, exact HAS_U_NEXT).
// Split from Branch B so ALL template instantiations (including SAVE_MASK=true) keep 0 B spills.
template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool HAS_U_NEXT = false>
__global__ void __launch_bounds__(256, 2) pair_trans_sm90a_fwd_v5_n128_kernel(
    const __grid_constant__ CUtensorMap tma_w1,
    const __grid_constant__ CUtensorMap tma_w2,
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const float* __restrict__ prev_ln_stats,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const float* __restrict__ b1,
    const float* __restrict__ b2,
    int64_t T_in,
    PtFastDiv fdL,
    float eps,
    const __nv_bfloat16* __restrict__ u_next = nullptr) {
  extern __shared__ __align__(1024) uint4 smem_raw[];
  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int ltid = tid & 127;
  const int w_in = ltid >> 5;
  const int lane = ltid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);

  {
    constexpr int BM = 128;
    uint4* sX0 = smem_raw;          // 16 KiB
    uint4* sX1 = sX0 + 1024;        // 16 KiB
    uint4* sW1 = sX1 + 1024;        // 2 x 16 KiB = 32 KiB
    uint4* sW2 = sW1 + 2048;        // 2 x 16 KiB = 32 KiB -> 96 KiB
    uint64_t* fb = reinterpret_cast<uint64_t*>(sW2 + 2048);
    uint64_t* eb = fb + 2;

    const int rlo_l = wg_id * 64 + w_in * 16 + g;
    const int rhi_l = rlo_l + 8;
    const uint32_t rb = blockIdx.x * static_cast<uint32_t>(BM);
    const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
    const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);

    // Prefetch constant W1/W2 stages 0 & 1 before pdl_wait()!
    if (tid == 0) {
      pt_v5_prefetch_map(&tma_w1);
      pt_v5_prefetch_map(&tma_w2);
      pt_v5_bar_init(&fb[0], 1u); pt_v5_bar_init(&fb[1], 1u);
      pt_v5_bar_init(&eb[0], 2u); pt_v5_bar_init(&eb[1], 2u);
      pt_v5_bar_init_fence();
      pt_v5_bar_expect_tx(smem_u32(&fb[0]), 32u * 1024u);
      pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1), smem_u32(&fb[0]), 0, 0);
      pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2), smem_u32(&fb[0]), 0, 0);
      pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + 512), smem_u32(&fb[0]), 64, 0);
      pt_v5_bar_expect_tx(smem_u32(&fb[1]), 32u * 1024u);
      pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1 + 1024), smem_u32(&fb[1]), 64, 0);
      pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + 1024), smem_u32(&fb[1]), 0, 64);
      pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + 1536), smem_u32(&fb[1]), 64, 64);
    }
    l2_pdl::pdl_wait();
    const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
    const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);
    #pragma unroll 1
    for (int idx = tid; idx < BM * 16; idx += 256) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const uint32_t rg = rb + static_cast<uint32_t>(r);
      const bool ok = is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8);
      cp_async_16b_z(
          smem_u32((c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8))),
          reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
          ok);
    }
    cp_async_commit();
    pt_cp_wait<0>();
    fence_proxy_async();
    __syncthreads();

    if constexpr (HAS_PREV_STATS) {
      float mlo = 0.0f, rsl = 0.0f, mhi = 0.0f, rsh = 0.0f;
      if (vlo) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rlo) * 2); mlo = st.x; rsl = st.y; }
      if (vhi) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rhi) * 2); mhi = st.x; rsh = st.y; }
      if constexpr (WRITE_STATS) {
        if (t == 0 && tape_ln_stats_out != nullptr) {
          if (rlo < T) *reinterpret_cast<float2*>(tape_ln_stats_out + static_cast<size_t>(rlo) * 2) = vlo ? make_float2(mlo, rsl) : make_float2(0.0f, 0.0f);
          if (rhi < T) *reinterpret_cast<float2*>(tape_ln_stats_out + static_cast<size_t>(rhi) * 2) = vhi ? make_float2(mhi, rsh) : make_float2(0.0f, 0.0f);
        }
      }
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint4* sx = (p == 0) ? sX0 : sX1;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int c8l = u * 4 + t, c8g = p * 8 + c8l;
          uint4 a = sx[swz64(rlo_l, c8l)], b = sx[swz64(rhi_l, c8l)];
          const uint32_t pl[4] = {a.x, a.y, a.z, a.w}, ph[4] = {b.x, b.y, b.z, b.w};
          float4 s0 = __ldg(sc4 + c8g * 2), s1 = __ldg(sc4 + c8g * 2 + 1);
          float4 o0 = __ldg(of4 + c8g * 2), o1 = __ldg(of4 + c8g * 2 + 1);
          const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
          const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
          uint32_t ol[4], oh[4];
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            ol[q] = pack_bf16x2(vlo ? ((bf16_lo(pl[q]) - mlo) * rsl * sv[2 * q] + ov[2 * q]) : 0.0f,
                                vlo ? ((bf16_hi(pl[q]) - mlo) * rsl * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
            oh[q] = pack_bf16x2(vhi ? ((bf16_lo(ph[q]) - mhi) * rsh * sv[2 * q] + ov[2 * q]) : 0.0f,
                                vhi ? ((bf16_hi(ph[q]) - mhi) * rsh * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
          }
          sx[swz64(rlo_l, c8l)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
          sx[swz64(rhi_l, c8l)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
        }
      }
    } else {
      ln_row_64_sm90_reg(
          sX0, sX1, rb, T, fdL, seq_mask_u8, rlo_l, rhi_l, t, sc4, of4, tape_ln_stats_out, eps, WRITE_STATS);
    }
    fence_proxy_async();
    __syncthreads();

    float ay[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) ay[i] = 0.0f;
    const uint32_t x0b = smem_u32(sX0 + wg_id * 512);
    const uint32_t x1b = smem_u32(sX1 + wg_id * 512);
    uint32_t fp0 = 0u, fp1 = 0u, ep0 = 0u, ep1 = 0u;
    float ah[32];

    pt_v5_bar_wait(smem_u32(&fb[0]), fp0); fp0 ^= 1u;
    {
      const uint32_t w1b = smem_u32(sW1);
      wgmma_fence();
      pt_v5_wgmma_m64n64k16_ss_init<0, 1>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 0u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 2048u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 4096u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 6144u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 8192u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 10240u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 12288u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 14336u, 16u, 1024u));
      wgmma_commit();
    }
    #pragma unroll 1
    for (int hs = 0; hs < 8; ++hs) {
      const int st = hs & 1;
      const int h0 = hs * 64;
      const uint32_t w2b = smem_u32(sW2 + st * 1024);
      wgmma_wait<0>();
      if (hs > 0 && ltid == 0) pt_v5_bar_arrive(smem_u32(&eb[st ^ 1]));
      uint32_t ha[4][4];
      if constexpr (SAVE_MASK) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          uint32_t ml = 0u, mh = 0u;
          #pragma unroll
          for (int j0 = 0; j0 < 4; ++j0) {
            const int j = half * 4 + j0;
            const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j * 8 + 2 * t));
            const uint32_t bb = pack_bf16x2(bv.x, bv.y);
            const uint32_t p_lo = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
            const uint32_t p_hi = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
            const int sh = j0 * 8 + 2 * t;
            ml |= pt_v5_bf16x2_gt0(p_lo) << sh;
            mh |= pt_v5_bf16x2_gt0(p_hi) << sh;
            const int kt = j >> 1;
            if ((j & 1) == 0) { ha[kt][0] = max_bf16x2_zero(p_lo); ha[kt][1] = max_bf16x2_zero(p_hi); }
            else              { ha[kt][2] = max_bf16x2_zero(p_lo); ha[kt][3] = max_bf16x2_zero(p_hi); }
          }
          ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
          mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
          if (t == 0) {
            const int wc = (h0 >> 5) + half;
            if (rlo < T) relu_mask_u32[static_cast<size_t>(rlo) * kMaskWords + wc] = vlo ? ml : 0u;
            if (rhi < T) relu_mask_u32[static_cast<size_t>(rhi) * kMaskWords + wc] = vhi ? mh : 0u;
          }
        }
      } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          const int j0 = kt * 2, j1 = j0 + 1;
          const float2 bv0 = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j0 * 8 + 2 * t));
          const uint32_t bb0 = pack_bf16x2(bv0.x, bv0.y);
          ha[kt][0] = max_bf16x2_zero(add_bf16x2_rn(pack_bf16x2(ah[j0 * 4], ah[j0 * 4 + 1]), bb0));
          ha[kt][1] = max_bf16x2_zero(add_bf16x2_rn(pack_bf16x2(ah[j0 * 4 + 2], ah[j0 * 4 + 3]), bb0));
          const float2 bv1 = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j1 * 8 + 2 * t));
          const uint32_t bb1 = pack_bf16x2(bv1.x, bv1.y);
          ha[kt][2] = max_bf16x2_zero(add_bf16x2_rn(pack_bf16x2(ah[j1 * 4], ah[j1 * 4 + 1]), bb1));
          ha[kt][3] = max_bf16x2_zero(add_bf16x2_rn(pack_bf16x2(ah[j1 * 4 + 2], ah[j1 * 4 + 3]), bb1));
        }
      }
      wgmma_fence();
      wgmma_m64n128k16_rs_c<1, 1>(ay, ha[0], make_wgmma_desc(w2b + 0u, 8192u, 1024u));
      wgmma_m64n128k16_rs_c<1, 1>(ay, ha[1], make_wgmma_desc(w2b + 2048u, 8192u, 1024u));
      wgmma_m64n128k16_rs_c<1, 1>(ay, ha[2], make_wgmma_desc(w2b + 4096u, 8192u, 1024u));
      wgmma_m64n128k16_rs_c<1, 1>(ay, ha[3], make_wgmma_desc(w2b + 6144u, 8192u, 1024u));
      wgmma_commit();
      if (hs > 0 && hs + 1 < 8 && tid == 0) {
        const int rst = st ^ 1;
        if (rst == 0) { pt_v5_bar_wait(smem_u32(&eb[0]), ep0); ep0 ^= 1u; }
        else          { pt_v5_bar_wait(smem_u32(&eb[1]), ep1); ep1 ^= 1u; }
        const int nh0 = (hs + 1) * 64;
        pt_v5_bar_expect_tx(smem_u32(&fb[rst]), 32u * 1024u);
        pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1 + rst * 1024), smem_u32(&fb[rst]), nh0, 0);
        pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + rst * 1024), smem_u32(&fb[rst]), 0, nh0);
        pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + rst * 1024 + 512), smem_u32(&fb[rst]), 64, nh0);
      }
      if (hs + 1 < 8) {
        const int nxt = st ^ 1;
        if (nxt == 0) { pt_v5_bar_wait(smem_u32(&fb[0]), fp0); fp0 ^= 1u; }
        else          { pt_v5_bar_wait(smem_u32(&fb[1]), fp1); fp1 ^= 1u; }
        const uint32_t w1b = smem_u32(sW1 + nxt * 1024);
        wgmma_fence();
        pt_v5_wgmma_m64n64k16_ss_init<0, 1>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 0u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 2048u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 4096u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 6144u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 8192u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 10240u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 12288u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 14336u, 16u, 1024u));
        wgmma_commit();
      }
    }
    wgmma_wait<0>();
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sp = (p == 0) ? sX0 : sX1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int bi = p * 32 + j * 4;
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + p * 64 + j * 8 + 2 * t));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) =
            add_bf16x2_rn(pack_bf16x2(ay[bi], ay[bi + 1]), bb);
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) =
            add_bf16x2_rn(pack_bf16x2(ay[bi + 2], ay[bi + 3]), bb);
      }
    }
    __syncthreads();
    if (tid == 0) l2_pdl::pdl_launch_dependents();
    #pragma unroll 1
    for (int idx = tid; idx < BM * 16; idx += 256) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const uint32_t rg = rb + static_cast<uint32_t>(r);
      if (rg >= T) continue;
      if (!is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8)) {
        *reinterpret_cast<uint4*>(z_out + static_cast<size_t>(rg) * kCz + c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
      } else {
        uint4 ov = (c8 < 8) ? sX0[swz64(r, c8)] : sX1[swz64(r, c8 - 8)];
        if constexpr (ADD_RES) {
          const uint4 rv = __ldg(reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCz + c8 * 8));
          ov.x = add_bf16x2_rn(rv.x, ov.x); ov.y = add_bf16x2_rn(rv.y, ov.y);
          ov.z = add_bf16x2_rn(rv.z, ov.z); ov.w = add_bf16x2_rn(rv.w, ov.w);
        }
        if constexpr (HAS_U_NEXT) {
          const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_next + static_cast<size_t>(rg) * kCz + c8 * 8));
          ov.x = add_bf16x2_rn(ov.x, uv.x); ov.y = add_bf16x2_rn(ov.y, uv.y);
          ov.z = add_bf16x2_rn(ov.z, uv.z); ov.w = add_bf16x2_rn(ov.w, uv.w);
        }
        *reinterpret_cast<uint4*>(z_out + static_cast<size_t>(rg) * kCz + c8 * 8) = ov;
      }
    }
  }
}

// v5 fwd wave-3 (SAVE_MASK=false only -> 0 B spills): Branch A = BM=128 TMA 2-stage
// (used for wave3_hybrid > 2*n_sms*128, e.g. L=457 where TMA wins both warm & cold).
// Branch B = BM=64 SPLIT_H=2 wave-3 tail (exact v4 2-stage sW1 + 3-stage sW2 cp.async,
// 96 KiB, 1-read reg-LN, normal st.global).
template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool HAS_U_NEXT = false>
__global__ void __launch_bounds__(256, 2) pair_trans_sm90a_fwd_v5_kernel(
    const __grid_constant__ CUtensorMap tma_w1,
    const __grid_constant__ CUtensorMap tma_w2,
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const float* __restrict__ prev_ln_stats,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const __nv_bfloat16* __restrict__ w1,
    const float* __restrict__ b1,
    const __nv_bfloat16* __restrict__ w2,
    const float* __restrict__ b2,
    int64_t T_in,
    PtFastDiv fdL,
    uint32_t n_full128,
    float eps,
    const __nv_bfloat16* __restrict__ u_next = nullptr) {
  extern __shared__ __align__(1024) uint4 smem_raw[];
  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int ltid = tid & 127;
  const int w_in = ltid >> 5;
  const int lane = ltid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);

  if (blockIdx.x < n_full128) {
    constexpr int BM = 128;
    uint4* sX0 = smem_raw;          // 16 KiB
    uint4* sX1 = sX0 + 1024;        // 16 KiB
    uint4* sW1 = sX1 + 1024;        // 2 x 16 KiB = 32 KiB
    uint4* sW2 = sW1 + 2048;        // 2 x 16 KiB = 32 KiB -> 96 KiB
    uint64_t* fb = reinterpret_cast<uint64_t*>(sW2 + 2048);
    uint64_t* eb = fb + 2;

    const int rlo_l = wg_id * 64 + w_in * 16 + g;
    const int rhi_l = rlo_l + 8;
    const uint32_t rb = blockIdx.x * static_cast<uint32_t>(BM);
    const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
    const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);

    // Prefetch constant W1/W2 stages 0 & 1 before pdl_wait()!
    if (tid == 0) {
      pt_v5_prefetch_map(&tma_w1);
      pt_v5_prefetch_map(&tma_w2);
      pt_v5_bar_init(&fb[0], 1u); pt_v5_bar_init(&fb[1], 1u);
      pt_v5_bar_init(&eb[0], 2u); pt_v5_bar_init(&eb[1], 2u);
      pt_v5_bar_init_fence();
      pt_v5_bar_expect_tx(smem_u32(&fb[0]), 32u * 1024u);
      pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1), smem_u32(&fb[0]), 0, 0);
      pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2), smem_u32(&fb[0]), 0, 0);
      pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + 512), smem_u32(&fb[0]), 64, 0);
      pt_v5_bar_expect_tx(smem_u32(&fb[1]), 32u * 1024u);
      pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1 + 1024), smem_u32(&fb[1]), 64, 0);
      pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + 1024), smem_u32(&fb[1]), 0, 64);
      pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + 1536), smem_u32(&fb[1]), 64, 64);
    }
    l2_pdl::pdl_wait();
    const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
    const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);
    #pragma unroll 1
    for (int idx = tid; idx < BM * 16; idx += 256) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const uint32_t rg = rb + static_cast<uint32_t>(r);
      const bool ok = is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8);
      cp_async_16b_z(
          smem_u32((c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8))),
          reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
          ok);
    }
    cp_async_commit();
    pt_cp_wait<0>();
    fence_proxy_async();
    __syncthreads();

    if constexpr (HAS_PREV_STATS) {
      float mlo = 0.0f, rsl = 0.0f, mhi = 0.0f, rsh = 0.0f;
      if (vlo) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rlo) * 2); mlo = st.x; rsl = st.y; }
      if (vhi) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rhi) * 2); mhi = st.x; rsh = st.y; }
      if constexpr (WRITE_STATS) {
        if (t == 0 && tape_ln_stats_out != nullptr) {
          if (rlo < T) *reinterpret_cast<float2*>(tape_ln_stats_out + static_cast<size_t>(rlo) * 2) = vlo ? make_float2(mlo, rsl) : make_float2(0.0f, 0.0f);
          if (rhi < T) *reinterpret_cast<float2*>(tape_ln_stats_out + static_cast<size_t>(rhi) * 2) = vhi ? make_float2(mhi, rsh) : make_float2(0.0f, 0.0f);
        }
      }
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint4* sx = (p == 0) ? sX0 : sX1;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int c8l = u * 4 + t, c8g = p * 8 + c8l;
          uint4 a = sx[swz64(rlo_l, c8l)], b = sx[swz64(rhi_l, c8l)];
          const uint32_t pl[4] = {a.x, a.y, a.z, a.w}, ph[4] = {b.x, b.y, b.z, b.w};
          float4 s0 = __ldg(sc4 + c8g * 2), s1 = __ldg(sc4 + c8g * 2 + 1);
          float4 o0 = __ldg(of4 + c8g * 2), o1 = __ldg(of4 + c8g * 2 + 1);
          const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
          const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
          uint32_t ol[4], oh[4];
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            ol[q] = pack_bf16x2(vlo ? ((bf16_lo(pl[q]) - mlo) * rsl * sv[2 * q] + ov[2 * q]) : 0.0f,
                                vlo ? ((bf16_hi(pl[q]) - mlo) * rsl * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
            oh[q] = pack_bf16x2(vhi ? ((bf16_lo(ph[q]) - mhi) * rsh * sv[2 * q] + ov[2 * q]) : 0.0f,
                                vhi ? ((bf16_hi(ph[q]) - mhi) * rsh * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
          }
          sx[swz64(rlo_l, c8l)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
          sx[swz64(rhi_l, c8l)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
        }
      }
    } else {
      ln_row_64_sm90_reg(
          sX0, sX1, rb, T, fdL, seq_mask_u8, rlo_l, rhi_l, t, sc4, of4, tape_ln_stats_out, eps, WRITE_STATS);
    }
    fence_proxy_async();
    __syncthreads();

    float ay[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) ay[i] = 0.0f;
    const uint32_t x0b = smem_u32(sX0 + wg_id * 512);
    const uint32_t x1b = smem_u32(sX1 + wg_id * 512);
    uint32_t fp0 = 0u, fp1 = 0u, ep0 = 0u, ep1 = 0u;
    float ah[32];

    pt_v5_bar_wait(smem_u32(&fb[0]), fp0); fp0 ^= 1u;
    {
      const uint32_t w1b = smem_u32(sW1);
      wgmma_fence();
      pt_v5_wgmma_m64n64k16_ss_init<0, 1>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 0u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 2048u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 4096u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 6144u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 8192u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 10240u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 12288u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 14336u, 16u, 1024u));
      wgmma_commit();
    }
    #pragma unroll 1
    for (int hs = 0; hs < 8; ++hs) {
      const int st = hs & 1;
      const int h0 = hs * 64;
      const uint32_t w2b = smem_u32(sW2 + st * 1024);
      wgmma_wait<0>();
      if (hs > 0 && ltid == 0) pt_v5_bar_arrive(smem_u32(&eb[st ^ 1]));
      uint32_t ha[4][4];
      if constexpr (SAVE_MASK) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          uint32_t ml = 0u, mh = 0u;
          #pragma unroll
          for (int j0 = 0; j0 < 4; ++j0) {
            const int j = half * 4 + j0;
            const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j * 8 + 2 * t));
            const uint32_t bb = pack_bf16x2(bv.x, bv.y);
            const uint32_t p_lo = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
            const uint32_t p_hi = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
            const int sh = j0 * 8 + 2 * t;
            ml |= pt_v5_bf16x2_gt0(p_lo) << sh;
            mh |= pt_v5_bf16x2_gt0(p_hi) << sh;
            const int kt = j >> 1;
            if ((j & 1) == 0) { ha[kt][0] = max_bf16x2_zero(p_lo); ha[kt][1] = max_bf16x2_zero(p_hi); }
            else              { ha[kt][2] = max_bf16x2_zero(p_lo); ha[kt][3] = max_bf16x2_zero(p_hi); }
          }
          ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
          mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
          if (t == 0) {
            const int wc = (h0 >> 5) + half;
            if (rlo < T) relu_mask_u32[static_cast<size_t>(rlo) * kMaskWords + wc] = vlo ? ml : 0u;
            if (rhi < T) relu_mask_u32[static_cast<size_t>(rhi) * kMaskWords + wc] = vhi ? mh : 0u;
          }
        }
      } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          const int j0 = kt * 2, j1 = j0 + 1;
          const float2 bv0 = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j0 * 8 + 2 * t));
          const uint32_t bb0 = pack_bf16x2(bv0.x, bv0.y);
          ha[kt][0] = max_bf16x2_zero(add_bf16x2_rn(pack_bf16x2(ah[j0 * 4], ah[j0 * 4 + 1]), bb0));
          ha[kt][1] = max_bf16x2_zero(add_bf16x2_rn(pack_bf16x2(ah[j0 * 4 + 2], ah[j0 * 4 + 3]), bb0));
          const float2 bv1 = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j1 * 8 + 2 * t));
          const uint32_t bb1 = pack_bf16x2(bv1.x, bv1.y);
          ha[kt][2] = max_bf16x2_zero(add_bf16x2_rn(pack_bf16x2(ah[j1 * 4], ah[j1 * 4 + 1]), bb1));
          ha[kt][3] = max_bf16x2_zero(add_bf16x2_rn(pack_bf16x2(ah[j1 * 4 + 2], ah[j1 * 4 + 3]), bb1));
        }
      }
      wgmma_fence();
      wgmma_m64n128k16_rs_c<1, 1>(ay, ha[0], make_wgmma_desc(w2b + 0u, 8192u, 1024u));
      wgmma_m64n128k16_rs_c<1, 1>(ay, ha[1], make_wgmma_desc(w2b + 2048u, 8192u, 1024u));
      wgmma_m64n128k16_rs_c<1, 1>(ay, ha[2], make_wgmma_desc(w2b + 4096u, 8192u, 1024u));
      wgmma_m64n128k16_rs_c<1, 1>(ay, ha[3], make_wgmma_desc(w2b + 6144u, 8192u, 1024u));
      wgmma_commit();
      if (hs > 0 && hs + 1 < 8 && tid == 0) {
        const int rst = st ^ 1;
        if (rst == 0) { pt_v5_bar_wait(smem_u32(&eb[0]), ep0); ep0 ^= 1u; }
        else          { pt_v5_bar_wait(smem_u32(&eb[1]), ep1); ep1 ^= 1u; }
        const int nh0 = (hs + 1) * 64;
        pt_v5_bar_expect_tx(smem_u32(&fb[rst]), 32u * 1024u);
        pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1 + rst * 1024), smem_u32(&fb[rst]), nh0, 0);
        pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + rst * 1024), smem_u32(&fb[rst]), 0, nh0);
        pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + rst * 1024 + 512), smem_u32(&fb[rst]), 64, nh0);
      }
      if (hs + 1 < 8) {
        const int nxt = st ^ 1;
        if (nxt == 0) { pt_v5_bar_wait(smem_u32(&fb[0]), fp0); fp0 ^= 1u; }
        else          { pt_v5_bar_wait(smem_u32(&fb[1]), fp1); fp1 ^= 1u; }
        const uint32_t w1b = smem_u32(sW1 + nxt * 1024);
        wgmma_fence();
        pt_v5_wgmma_m64n64k16_ss_init<0, 1>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 0u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 2048u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 4096u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 6144u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 8192u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 10240u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 12288u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 14336u, 16u, 1024u));
        wgmma_commit();
      }
    }
    wgmma_wait<0>();
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sp = (p == 0) ? sX0 : sX1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int bi = p * 32 + j * 4;
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + p * 64 + j * 8 + 2 * t));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) =
            add_bf16x2_rn(pack_bf16x2(ay[bi], ay[bi + 1]), bb);
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) =
            add_bf16x2_rn(pack_bf16x2(ay[bi + 2], ay[bi + 3]), bb);
      }
    }
    __syncthreads();
    if (tid == 0) l2_pdl::pdl_launch_dependents();
    #pragma unroll 1
    for (int idx = tid; idx < BM * 16; idx += 256) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const uint32_t rg = rb + static_cast<uint32_t>(r);
      if (rg >= T) continue;
      if (!is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8)) {
        *reinterpret_cast<uint4*>(z_out + static_cast<size_t>(rg) * kCz + c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
      } else {
        uint4 ov = (c8 < 8) ? sX0[swz64(r, c8)] : sX1[swz64(r, c8 - 8)];
        if constexpr (ADD_RES) {
          const uint4 rv = __ldg(reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCz + c8 * 8));
          ov.x = add_bf16x2_rn(rv.x, ov.x); ov.y = add_bf16x2_rn(rv.y, ov.y);
          ov.z = add_bf16x2_rn(rv.z, ov.z); ov.w = add_bf16x2_rn(rv.w, ov.w);
        }
        if constexpr (HAS_U_NEXT) {
          const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_next + static_cast<size_t>(rg) * kCz + c8 * 8));
          ov.x = add_bf16x2_rn(ov.x, uv.x); ov.y = add_bf16x2_rn(ov.y, uv.y);
          ov.z = add_bf16x2_rn(ov.z, uv.z); ov.w = add_bf16x2_rn(ov.w, uv.w);
        }
        *reinterpret_cast<uint4*>(z_out + static_cast<size_t>(rg) * kCz + c8 * 8) = ov;
      }
    }
    return;
  }

  // Branch B: Wave-3 BM=64 tail with SPLIT_H=2, 2-stage sW1 + 3-stage sW2 cp.async (exact v4 pipeline,
  // 96 KiB, 1-read reg-LN, normal st.global — keeps L=195/457 tail fully overlapped with 0 B spills!).
  constexpr int BM = 64;
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);
  uint4* sX0 = smem_raw;                       // 8 KiB
  uint4* sX1 = sX0 + 512;                      // 8 KiB
  uint4* sW1_all = sX1 + 512;                  // 2 WGs x 2 stages x 8 KiB = 32 KiB
  uint4* sW2_all = sW1_all + 2048;             // 2 WGs x 3 stages x 8 KiB = 48 KiB -> 96 KiB
  const int rlo_l = w_in * 16 + g;
  const int rhi_l = rlo_l + 8;
  const uint32_t rb = n_full128 * 128u + (blockIdx.x - n_full128) * static_cast<uint32_t>(BM);
  const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
  const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);

  l2_pdl::pdl_wait();
  const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
  const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);
  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint32_t rg = rb + static_cast<uint32_t>(r);
    const bool ok = is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8);
    cp_async_16b_z(
        smem_u32((c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8))),
        reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
        ok);
  }
  cp_async_commit();
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  if (wg_id == 0) {
    if constexpr (HAS_PREV_STATS) {
      float mlo = 0.0f, rsl = 0.0f, mhi = 0.0f, rsh = 0.0f;
      if (vlo) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rlo) * 2); mlo = st.x; rsl = st.y; }
      if (vhi) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rhi) * 2); mhi = st.x; rsh = st.y; }
      if constexpr (WRITE_STATS) {
        if (t == 0 && tape_ln_stats_out != nullptr) {
          if (rlo < T) *reinterpret_cast<float2*>(tape_ln_stats_out + static_cast<size_t>(rlo) * 2) = vlo ? make_float2(mlo, rsl) : make_float2(0.0f, 0.0f);
          if (rhi < T) *reinterpret_cast<float2*>(tape_ln_stats_out + static_cast<size_t>(rhi) * 2) = vhi ? make_float2(mhi, rsh) : make_float2(0.0f, 0.0f);
        }
      }
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint4* sx = (p == 0) ? sX0 : sX1;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int c8l = u * 4 + t, c8g = p * 8 + c8l;
          uint4 a = sx[swz64(rlo_l, c8l)], b = sx[swz64(rhi_l, c8l)];
          const uint32_t pl[4] = {a.x, a.y, a.z, a.w}, ph[4] = {b.x, b.y, b.z, b.w};
          float4 s0 = __ldg(sc4 + c8g * 2), s1 = __ldg(sc4 + c8g * 2 + 1);
          float4 o0 = __ldg(of4 + c8g * 2), o1 = __ldg(of4 + c8g * 2 + 1);
          const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
          const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
          uint32_t ol[4], oh[4];
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            ol[q] = pack_bf16x2(vlo ? ((bf16_lo(pl[q]) - mlo) * rsl * sv[2 * q] + ov[2 * q]) : 0.0f,
                                vlo ? ((bf16_hi(pl[q]) - mlo) * rsl * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
            oh[q] = pack_bf16x2(vhi ? ((bf16_lo(ph[q]) - mhi) * rsh * sv[2 * q] + ov[2 * q]) : 0.0f,
                                vhi ? ((bf16_hi(ph[q]) - mhi) * rsh * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
          }
          sx[swz64(rlo_l, c8l)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
          sx[swz64(rhi_l, c8l)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
        }
      }
    } else {
      ln_row_64_sm90_reg(
          sX0, sX1, rb, T, fdL, seq_mask_u8, rlo_l, rhi_l, t, sc4, of4, tape_ln_stats_out, eps, WRITE_STATS);
    }
  }
  fence_proxy_async();
  __syncthreads();

  uint4* sW1 = sW1_all + wg_id * 1024;
  uint4* sW2 = sW2_all + wg_id * 1536;
  const int h_wg_base = wg_id * 256;
  auto ld_w_wg = [&](int s1, int s2, int hs) {
    const int h0 = h_wg_base + hs * 32;
    const int n4b = h0 >> 3;
    uint4* sw1 = sW1 + s1 * 512;
    uint4* sw2 = sW2 + s2 * 512;
    #pragma unroll 1
    for (int idx = ltid; idx < 128 * 4; idx += 128) {
      const int k = idx >> 2;
      const int n4 = idx & 3;
      cp_async_16b(smem_u32(sw1 + swz32(k, n4)), w1_g4 + k * 64 + n4b + n4);
    }
    #pragma unroll 1
    for (int idx = ltid; idx < 32 * 16; idx += 128) {
      const int h = idx >> 4;
      const int c8 = idx & 15;
      cp_async_16b(smem_u32(sw2 + (c8 >> 3) * 256 + swz64(h, c8 & 7)), w2_g4 + (h0 + h) * 16 + c8);
    }
    cp_async_commit();
  };
  ld_w_wg(0, 0, 0);
  pt_cp_wait<0>();
  fence_proxy_async();
  wg_bar_sync(wg_id);

  float ay[64];
  #pragma unroll
  for (int i = 0; i < 64; ++i) ay[i] = 0.0f;
  const uint32_t x0b = smem_u32(sX0), x1b = smem_u32(sX1);
  int st2 = 0, st2_nxt = 1;
  #pragma unroll 1
  for (int hs = 0; hs < 8; ++hs) {
    const int st1 = hs & 1;
    const uint32_t w1b = smem_u32(sW1 + st1 * 512);
    const uint32_t w2b = smem_u32(sW2 + st2 * 512);
    if (hs + 1 < 8) {
      ld_w_wg(st1 ^ 1, st2_nxt, hs + 1);
      st2 = st2_nxt;
      st2_nxt = (st2_nxt == 2) ? 0 : (st2_nxt + 1);
    }
    float ah[16];
    wgmma_fence();
    pt_v5_wgmma_m64n32k16_ss_init<0, 1>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 0u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 1024u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 2048u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 3072u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(w1b + 4096u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(w1b + 5120u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(w1b + 6144u, 16u, 512u, 2u));
    wgmma_m64n32k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(w1b + 7168u, 16u, 512u, 2u));
    wgmma_commit();
    wgmma_wait<0>();

    const int h0 = h_wg_base + hs * 32;
    uint32_t ha[2][4];
    uint32_t ml = 0u, mh = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j * 8 + 2 * t));
      const uint32_t bb = pack_bf16x2(bv.x, bv.y);
      const uint32_t p_lo = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
      const uint32_t p_hi = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
      if constexpr (SAVE_MASK) {
        const int sh = j * 8 + 2 * t;
        ml |= pt_v5_bf16x2_gt0(p_lo) << sh;
        mh |= pt_v5_bf16x2_gt0(p_hi) << sh;
      }
      const int kt = j >> 1;
      if ((j & 1) == 0) { ha[kt][0] = max_bf16x2_zero(p_lo); ha[kt][1] = max_bf16x2_zero(p_hi); }
      else              { ha[kt][2] = max_bf16x2_zero(p_lo); ha[kt][3] = max_bf16x2_zero(p_hi); }
    }
    if constexpr (SAVE_MASK) {
      ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
      mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
      if (t == 0) {
        const int wc = h0 >> 5;
        if (rlo < T) relu_mask_u32[static_cast<size_t>(rlo) * kMaskWords + wc] = vlo ? ml : 0u;
        if (rhi < T) relu_mask_u32[static_cast<size_t>(rhi) * kMaskWords + wc] = vhi ? mh : 0u;
      }
    }
    wgmma_fence();
    wgmma_m64n128k16_rs_c<1, 1>(ay, ha[0], make_wgmma_desc(w2b + 0u, 4096u, 1024u));
    wgmma_m64n128k16_rs_c<1, 1>(ay, ha[1], make_wgmma_desc(w2b + 2048u, 4096u, 1024u));
    wgmma_commit();
    if (hs + 1 < 8) {
      pt_cp_wait<0>();
      fence_proxy_async();
      wg_bar_sync(wg_id);
    }
  }
  wgmma_wait<0>();
  __syncthreads();

  float* sRed = reinterpret_cast<float*>(sW2_all);
  if (wg_id == 0) {
    #pragma unroll
    for (int i = 0; i < 64; ++i) sRed[i * 128 + ltid] = ay[i];
  }
  __syncthreads();
  if (wg_id == 1) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sp = (p == 0) ? sX0 : sX1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int bi = p * 32 + j * 4;
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + p * 64 + j * 8 + 2 * t));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        const float r0 = ay[bi + 0] + sRed[(bi + 0) * 128 + ltid];
        const float r1 = ay[bi + 1] + sRed[(bi + 1) * 128 + ltid];
        const float r2 = ay[bi + 2] + sRed[(bi + 2) * 128 + ltid];
        const float r3 = ay[bi + 3] + sRed[(bi + 3) * 128 + ltid];
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) = add_bf16x2_rn(pack_bf16x2(r0, r1), bb);
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) = add_bf16x2_rn(pack_bf16x2(r2, r3), bb);
      }
    }
  }
  __syncthreads();
  if (tid == 0) l2_pdl::pdl_launch_dependents();
  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint32_t rg = rb + static_cast<uint32_t>(r);
    if (rg >= T) continue;
    if (!is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8)) {
      *reinterpret_cast<uint4*>(z_out + static_cast<size_t>(rg) * kCz + c8 * 8) = make_uint4(0u, 0u, 0u, 0u);
    } else {
      uint4 ov = (c8 < 8) ? sX0[swz64(r, c8)] : sX1[swz64(r, c8 - 8)];
      if constexpr (ADD_RES) {
        const uint4 rv = __ldg(reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCz + c8 * 8));
        ov.x = add_bf16x2_rn(rv.x, ov.x); ov.y = add_bf16x2_rn(rv.y, ov.y);
        ov.z = add_bf16x2_rn(rv.z, ov.z); ov.w = add_bf16x2_rn(rv.w, ov.w);
      }
      if constexpr (HAS_U_NEXT) {
        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_next + static_cast<size_t>(rg) * kCz + c8 * 8));
        ov.x = add_bf16x2_rn(ov.x, uv.x); ov.y = add_bf16x2_rn(ov.y, uv.y);
        ov.z = add_bf16x2_rn(ov.z, uv.z); ov.w = add_bf16x2_rn(ov.w, uv.w);
      }
      *reinterpret_cast<uint4*>(z_out + static_cast<size_t>(rg) * kCz + c8 * 8) = ov;
    }
  }
}

// v5 bwd (pure BM=128 N=64, 2 CTAs/SM, 96 KiB, 126 regs, 0 B spills!):
// TMA 2-stage W1/W2 (overlapped w/ pdl_wait!), m64n64k16 SS (N=64!),
// GEMM2(hs)||GEMM1(hs+1) overlap, dead-sW2 staging keeps sDY intact
// (ZERO dz_out global double-read!), normal st.global (drops st_cs_u4!).
template <bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2) pair_trans_sm90a_bwd_v5_n128_kernel(
    const __grid_constant__ CUtensorMap tma_w1,
    const __grid_constant__ CUtensorMap tma_w2,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* dz_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    int64_t T_in,
    PtFastDiv fdL,
    float eps) {
  constexpr int BM = 128;
  extern __shared__ __align__(1024) uint4 smem_raw[];
  uint4* sDY0 = smem_raw;         // 16 KiB
  uint4* sDY1 = sDY0 + 1024;      // 16 KiB
  uint4* sW2 = sDY1 + 1024;       // 2 x 16 KiB = 32 KiB
  uint4* sW1 = sW2 + 2048;        // 2 x 16 KiB = 32 KiB -> 96 KiB
  uint64_t* fb = reinterpret_cast<uint64_t*>(sW1 + 2048);
  uint64_t* eb = fb + 2;

  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int ltid = tid & 127;
  const int w_in = ltid >> 5;
  const int lane = ltid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int rlo_l = wg_id * 64 + w_in * 16 + g;
  const int rhi_l = rlo_l + 8;
  const uint32_t rb = blockIdx.x * static_cast<uint32_t>(BM);
  const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
  const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);

  if (tid == 0) {
    pt_v5_prefetch_map(&tma_w1);
    pt_v5_prefetch_map(&tma_w2);
    pt_v5_bar_init(&fb[0], 1u); pt_v5_bar_init(&fb[1], 1u);
    pt_v5_bar_init(&eb[0], 2u); pt_v5_bar_init(&eb[1], 2u);
    pt_v5_bar_init_fence();
    pt_v5_bar_expect_tx(smem_u32(&fb[0]), 32u * 1024u);
    pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2), smem_u32(&fb[0]), 0, 0);
    pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + 512), smem_u32(&fb[0]), 64, 0);
    pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1), smem_u32(&fb[0]), 0, 0);
    pt_v5_bar_expect_tx(smem_u32(&fb[1]), 32u * 1024u);
    pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + 1024), smem_u32(&fb[1]), 0, 64);
    pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + 1536), smem_u32(&fb[1]), 64, 64);
    pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1 + 1024), smem_u32(&fb[1]), 64, 0);
  }
  l2_pdl::pdl_wait();
  const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
  const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);
  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint32_t rg = rb + static_cast<uint32_t>(r);
    const bool ok = is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8);
    cp_async_16b_z(
        smem_u32((c8 < 8) ? (sDY0 + swz64(r, c8)) : (sDY1 + swz64(r, c8 - 8))),
        reinterpret_cast<const uint4*>(dz_out + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
        ok);
  }
  cp_async_commit();
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  float ad[64];
  #pragma unroll
  for (int i = 0; i < 64; ++i) ad[i] = 0.0f;
  const uint32_t dy0b = smem_u32(sDY0 + wg_id * 512);
  const uint32_t dy1b = smem_u32(sDY1 + wg_id * 512);
  uint32_t fp0 = 0u, fp1 = 0u, ep0 = 0u, ep1 = 0u;
  float adh[32];

  pt_v5_bar_wait(smem_u32(&fb[0]), fp0); fp0 ^= 1u;
  {
    const uint32_t w20 = smem_u32(sW2), w21 = w20 + 8192u;
    wgmma_fence();
    pt_v5_wgmma_m64n64k16_ss_init<0, 0>(adh, make_wgmma_desc(dy0b + 0u, 16u, 1024u), make_wgmma_desc(w20 + 0u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 32u, 16u, 1024u), make_wgmma_desc(w20 + 32u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 64u, 16u, 1024u), make_wgmma_desc(w20 + 64u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 96u, 16u, 1024u), make_wgmma_desc(w20 + 96u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 0u, 16u, 1024u), make_wgmma_desc(w21 + 0u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 32u, 16u, 1024u), make_wgmma_desc(w21 + 32u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 64u, 16u, 1024u), make_wgmma_desc(w21 + 64u, 16u, 1024u));
    wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 96u, 16u, 1024u), make_wgmma_desc(w21 + 96u, 16u, 1024u));
    wgmma_commit();
  }
  #pragma unroll 1
  for (int hs = 0; hs < 8; ++hs) {
    const int st = hs & 1;
    const int wc = hs * 2;
    const uint32_t w10 = smem_u32(sW1 + st * 1024);
    const uint2 ml2 = vlo ? __ldg(reinterpret_cast<const uint2*>(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + wc)) : make_uint2(0u, 0u);
    const uint2 mh2 = vhi ? __ldg(reinterpret_cast<const uint2*>(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + wc)) : make_uint2(0u, 0u);
    wgmma_wait<0>();
    if (hs > 0 && ltid == 0) pt_v5_bar_arrive(smem_u32(&eb[st ^ 1]));
    uint32_t dha[4][4];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t ml = half ? ml2.y : ml2.x;
      const uint32_t mh = half ? mh2.y : mh2.x;
      #pragma unroll
      for (int kt0 = 0; kt0 < 2; ++kt0) {
        const int j0 = half * 4 + kt0 * 2, j1 = j0 + 1;
        const int sh0 = kt0 * 16 + 2 * t, sh1 = sh0 + 8;
        const uint32_t kl0 = (((ml >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t kh0 = (((mh >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t kl1 = (((ml >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t kh1 = (((mh >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
        dha[half * 2 + kt0][0] = pack_bf16x2(adh[j0 * 4], adh[j0 * 4 + 1]) & kl0;
        dha[half * 2 + kt0][1] = pack_bf16x2(adh[j0 * 4 + 2], adh[j0 * 4 + 3]) & kh0;
        dha[half * 2 + kt0][2] = pack_bf16x2(adh[j1 * 4], adh[j1 * 4 + 1]) & kl1;
        dha[half * 2 + kt0][3] = pack_bf16x2(adh[j1 * 4 + 2], adh[j1 * 4 + 3]) & kh1;
      }
    }
    wgmma_fence();
    wgmma_m64n128k16_rs_c<0, 1>(ad, dha[0], make_wgmma_desc(w10 + 0u, 16u, 1024u));
    wgmma_m64n128k16_rs_c<0, 1>(ad, dha[1], make_wgmma_desc(w10 + 32u, 16u, 1024u));
    wgmma_m64n128k16_rs_c<0, 1>(ad, dha[2], make_wgmma_desc(w10 + 64u, 16u, 1024u));
    wgmma_m64n128k16_rs_c<0, 1>(ad, dha[3], make_wgmma_desc(w10 + 96u, 16u, 1024u));
    wgmma_commit();
    if (hs > 0 && hs + 1 < 8 && tid == 0) {
      const int rst = st ^ 1;
      if (rst == 0) { pt_v5_bar_wait(smem_u32(&eb[0]), ep0); ep0 ^= 1u; }
      else          { pt_v5_bar_wait(smem_u32(&eb[1]), ep1); ep1 ^= 1u; }
      const int nh0 = (hs + 1) * 64;
      pt_v5_bar_expect_tx(smem_u32(&fb[rst]), 32u * 1024u);
      pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + rst * 1024), smem_u32(&fb[rst]), 0, nh0);
      pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + rst * 1024 + 512), smem_u32(&fb[rst]), 64, nh0);
      pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1 + rst * 1024), smem_u32(&fb[rst]), nh0, 0);
    }
    if (hs + 1 < 8) {
      const int nxt = st ^ 1;
      if (nxt == 0) { pt_v5_bar_wait(smem_u32(&fb[0]), fp0); fp0 ^= 1u; }
      else          { pt_v5_bar_wait(smem_u32(&fb[1]), fp1); fp1 ^= 1u; }
      const uint32_t w20 = smem_u32(sW2 + nxt * 1024), w21 = w20 + 8192u;
      wgmma_fence();
      pt_v5_wgmma_m64n64k16_ss_init<0, 0>(adh, make_wgmma_desc(dy0b + 0u, 16u, 1024u), make_wgmma_desc(w20 + 0u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 32u, 16u, 1024u), make_wgmma_desc(w20 + 32u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 64u, 16u, 1024u), make_wgmma_desc(w20 + 64u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 96u, 16u, 1024u), make_wgmma_desc(w20 + 96u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 0u, 16u, 1024u), make_wgmma_desc(w21 + 0u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 32u, 16u, 1024u), make_wgmma_desc(w21 + 32u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 64u, 16u, 1024u), make_wgmma_desc(w21 + 64u, 16u, 1024u));
      wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 96u, 16u, 1024u), make_wgmma_desc(w21 + 96u, 16u, 1024u));
      wgmma_commit();
    }
  }
  wgmma_wait<0>();
  __syncthreads();
  uint4* sDX0 = sW2;
  uint4* sDX1 = sW2 + 1024;
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4* sp = (p == 0) ? sDX0 : sDX1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int bi = p * 32 + j * 4;
      *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) = pack_bf16x2(ad[bi], ad[bi + 1]);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) = pack_bf16x2(ad[bi + 2], ad[bi + 3]);
    }
  }
  __syncthreads();
  if (tid == 0) l2_pdl::pdl_launch_dependents();
  const int c8_ln = tid & 15;
  const int r0_ln = tid >> 4;
  const uint32_t lane_half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  const float4 s0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 0);
  const float4 s1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 1);
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
  #pragma unroll 1
  for (int rr = r0_ln; rr < BM; rr += 16) {
    const uint32_t rg = rb + static_cast<uint32_t>(rr);
    if (rg >= T) continue;
    if (!is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8)) {
      *reinterpret_cast<uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCz + c8_ln * 8));
    const uint4 dv = (c8_ln < 8) ? sDX0[swz64(rr, c8_ln)] : sDX1[swz64(rr, c8_ln - 8)];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w}, dp[4] = {dv.x, dv.y, dv.z, dv.w};
    float xf[8], gs[8], sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      sum += xf[e];
      gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e];
    }
    sum += __shfl_xor_sync(lane_half_mask, sum, 1); sum += __shfl_xor_sync(lane_half_mask, sum, 2);
    sum += __shfl_xor_sync(lane_half_mask, sum, 4); sum += __shfl_xor_sync(lane_half_mask, sum, 8);
    const float mean = sum * kInvCz;
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
    var += __shfl_xor_sync(lane_half_mask, var, 1); var += __shfl_xor_sync(lane_half_mask, var, 2);
    var += __shfl_xor_sync(lane_half_mask, var, 4); var += __shfl_xor_sync(lane_half_mask, var, 8);
    const float rstd = rsqrtf(var * kInvCz + eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { const float xh = xf[e] * rstd; xf[e] = xh; c1 += gs[e]; c2 += gs[e] * xh; }
    c1 += __shfl_xor_sync(lane_half_mask, c1, 1); c1 += __shfl_xor_sync(lane_half_mask, c1, 2);
    c1 += __shfl_xor_sync(lane_half_mask, c1, 4); c1 += __shfl_xor_sync(lane_half_mask, c1, 8);
    c2 += __shfl_xor_sync(lane_half_mask, c2, 1); c2 += __shfl_xor_sync(lane_half_mask, c2, 2);
    c2 += __shfl_xor_sync(lane_half_mask, c2, 4); c2 += __shfl_xor_sync(lane_half_mask, c2, 8);
    c1 *= kInvCz; c2 *= kInvCz;
    uint4 out4;
    out4.x = pack_bf16x2(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
    out4.y = pack_bf16x2(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
    out4.z = pack_bf16x2(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
    out4.w = pack_bf16x2(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
    if constexpr (ADD_RES) {
      const uint4 rv = (c8_ln < 8) ? sDY0[swz64(rr, c8_ln)] : sDY1[swz64(rr, c8_ln - 8)];
      out4.x = add_bf16x2_rn(rv.x, out4.x); out4.y = add_bf16x2_rn(rv.y, out4.y);
      out4.z = add_bf16x2_rn(rv.z, out4.z); out4.w = add_bf16x2_rn(rv.w, out4.w);
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8);
      out4.x = add_bf16x2_rn(pv.x, out4.x); out4.y = add_bf16x2_rn(pv.y, out4.y);
      out4.z = add_bf16x2_rn(pv.z, out4.z); out4.w = add_bf16x2_rn(pv.w, out4.w);
    }
    *reinterpret_cast<uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8) = out4;
  }
}

// v5 bwd wave-3 (Branch A = BM=128 N=32 cp.async 3-stage overlapped zero-spill +
// dead-sW2 ZERO dz_out double-read + normal st.global; Branch B = BM=64 SPLIT_H=2).
// Used when wave3_hybrid holds (L=195, 457) so both branches keep 0 B spills!
template <bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2) pair_trans_sm90a_bwd_v5_w3_kernel(
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* dz_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    int64_t T_in,
    PtFastDiv fdL,
    uint32_t n_full128,
    float eps) {
  extern __shared__ __align__(1024) uint4 smem_raw[];
  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  const int ltid = tid & 127;
  const int w_in = ltid >> 5;
  const int lane = ltid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);
  l2_pdl::pdl_wait();

  if (blockIdx.x < n_full128) {
    constexpr int BM = 128;
    uint4* sDY0 = smem_raw;         // 16 KiB
    uint4* sDY1 = sDY0 + 1024;      // 16 KiB
    uint4* sW2 = sDY1 + 1024;       // 2 x 16 KiB = 32 KiB
    uint4* sW1 = sW2 + 2048;        // 3 x 16 KiB = 48 KiB -> 112 KiB
    const int rlo_l = wg_id * 64 + w_in * 16 + g;
    const int rhi_l = rlo_l + 8;
    const uint32_t rb = blockIdx.x * static_cast<uint32_t>(BM);
    const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
    const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
    const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
    const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);

    #pragma unroll 1
    for (int idx = tid; idx < BM * 16; idx += 256) {
      const int r = idx >> 4;
      const int c8 = idx & 15;
      const uint32_t rg = rb + static_cast<uint32_t>(r);
      const bool ok = is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8);
      cp_async_16b_z(
          smem_u32((c8 < 8) ? (sDY0 + swz64(r, c8)) : (sDY1 + swz64(r, c8 - 8))),
          reinterpret_cast<const uint4*>(dz_out + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
          ok);
    }
    auto ld_w = [&](int s2, int s1, int hs) {
      const int h0 = hs * 64;
      const int hb = h0 >> 3;
      uint4* sw2 = sW2 + s2 * 1024;
      uint4* sw1 = sW1 + s1 * 1024;
      #pragma unroll 1
      for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int h = idx >> 4;
        const int c8 = idx & 15;
        cp_async_16b(smem_u32(sw2 + ((c8 < 8) ? swz64(h, c8) : (512 + swz64(h, c8 - 8)))),
                     w2_g4 + (h0 + h) * 16 + c8);
      }
      #pragma unroll 1
      for (int idx = tid; idx < 128 * 8; idx += 256) {
        const int c = idx >> 3;
        const int h8 = idx & 7;
        cp_async_16b(smem_u32(sw1 + ((c < 64) ? swz64(c, h8) : (512 + swz64(c - 64, h8)))),
                     w1_g4 + c * 64 + hb + h8);
      }
      cp_async_commit();
    };
    ld_w(0, 0, 0);
    pt_cp_wait<0>();
    fence_proxy_async();
    __syncthreads();

    float ad[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) ad[i] = 0.0f;
    const uint32_t dy0b = smem_u32(sDY0 + wg_id * 512);
    const uint32_t dy1b = smem_u32(sDY1 + wg_id * 512);
    int st1 = 0, st1_nxt = 1;
    #pragma unroll 1
    for (int hs = 0; hs < 8; ++hs) {
      const int st2 = hs & 1;
      const uint32_t w20 = smem_u32(sW2 + st2 * 1024);
      const uint32_t w21 = w20 + 8192u;
      const uint32_t w10 = smem_u32(sW1 + st1 * 1024);
      if (hs + 1 < 8) {
        ld_w(st2 ^ 1, st1_nxt, hs + 1);
        st1 = st1_nxt;
        st1_nxt = (st1_nxt == 2) ? 0 : (st1_nxt + 1);
      }
      const int wc = hs * 2;
      const uint2 ml2 = vlo ? __ldg(reinterpret_cast<const uint2*>(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + wc)) : make_uint2(0u, 0u);
      const uint2 mh2 = vhi ? __ldg(reinterpret_cast<const uint2*>(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + wc)) : make_uint2(0u, 0u);
      #pragma unroll 1
      for (int half = 0; half < 2; ++half) {
        const uint32_t ro = static_cast<uint32_t>(half * 4096u);
        float adh[16];
        wgmma_fence();
        pt_v5_wgmma_m64n32k16_ss_init<0, 0>(adh, make_wgmma_desc(dy0b + 0u, 16u, 1024u), make_wgmma_desc(w20 + ro + 0u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 32u, 16u, 1024u), make_wgmma_desc(w20 + ro + 32u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 64u, 16u, 1024u), make_wgmma_desc(w20 + ro + 64u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 96u, 16u, 1024u), make_wgmma_desc(w20 + ro + 96u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 0u, 16u, 1024u), make_wgmma_desc(w21 + ro + 0u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 32u, 16u, 1024u), make_wgmma_desc(w21 + ro + 32u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 64u, 16u, 1024u), make_wgmma_desc(w21 + ro + 64u, 16u, 1024u));
        wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 96u, 16u, 1024u), make_wgmma_desc(w21 + ro + 96u, 16u, 1024u));
        wgmma_commit();
        wgmma_wait<0>();
        const uint32_t ml = half ? ml2.y : ml2.x;
        const uint32_t mh = half ? mh2.y : mh2.x;
        uint32_t dha[2][4];
        #pragma unroll
        for (int kt0 = 0; kt0 < 2; ++kt0) {
          const int j0 = kt0 * 2, j1 = j0 + 1;
          const int sh0 = kt0 * 16 + 2 * t, sh1 = sh0 + 8;
          const uint32_t kl0 = (((ml >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
          const uint32_t kh0 = (((mh >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
          const uint32_t kl1 = (((ml >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
          const uint32_t kh1 = (((mh >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
          dha[kt0][0] = pack_bf16x2(adh[j0 * 4], adh[j0 * 4 + 1]) & kl0;
          dha[kt0][1] = pack_bf16x2(adh[j0 * 4 + 2], adh[j0 * 4 + 3]) & kh0;
          dha[kt0][2] = pack_bf16x2(adh[j1 * 4], adh[j1 * 4 + 1]) & kl1;
          dha[kt0][3] = pack_bf16x2(adh[j1 * 4 + 2], adh[j1 * 4 + 3]) & kh1;
        }
        wgmma_fence();
        wgmma_m64n128k16_rs_c<0, 1>(ad, dha[0], make_wgmma_desc(w10 + static_cast<uint32_t>(half * 64u), 16u, 1024u));
        wgmma_m64n128k16_rs_c<0, 1>(ad, dha[1], make_wgmma_desc(w10 + static_cast<uint32_t>(half * 64u + 32u), 16u, 1024u));
        wgmma_commit();
      }
      if (hs + 1 < 8) {
        pt_cp_wait<0>();
        fence_proxy_async();
        __syncthreads();
      }
    }
    wgmma_wait<0>();
    __syncthreads();
    // Write ad into dead sW2 (32 KiB) so sDY0/sDY1 stay intact for ADD_RES (0 dz_out double-read!)
    uint4* sDX0 = sW2;
    uint4* sDX1 = sW2 + 1024;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sp = (p == 0) ? sDX0 : sDX1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int bi = p * 32 + j * 4;
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) = pack_bf16x2(ad[bi], ad[bi + 1]);
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) = pack_bf16x2(ad[bi + 2], ad[bi + 3]);
      }
    }
    __syncthreads();
    if (tid == 0) l2_pdl::pdl_launch_dependents();
    const int c8_ln = tid & 15;
    const int r0_ln = tid >> 4;
    const uint32_t lane_half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    #pragma unroll 1
    for (int rr = r0_ln; rr < BM; rr += 16) {
      const uint32_t rg = rb + static_cast<uint32_t>(rr);
      if (rg >= T) continue;
      if (!is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8)) {
        *reinterpret_cast<uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8) = make_uint4(0u, 0u, 0u, 0u);
        continue;
      }
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCz + c8_ln * 8));
      const uint4 dv = (c8_ln < 8) ? sDX0[swz64(rr, c8_ln)] : sDX1[swz64(rr, c8_ln - 8)];
      const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w}, dp[4] = {dv.x, dv.y, dv.z, dv.w};
      float xf[8], gs[8], sum = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
        sum += xf[e];
        gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e];
      }
      sum += __shfl_xor_sync(lane_half_mask, sum, 1); sum += __shfl_xor_sync(lane_half_mask, sum, 2);
      sum += __shfl_xor_sync(lane_half_mask, sum, 4); sum += __shfl_xor_sync(lane_half_mask, sum, 8);
      const float mean = sum * kInvCz;
      float var = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
      var += __shfl_xor_sync(lane_half_mask, var, 1); var += __shfl_xor_sync(lane_half_mask, var, 2);
      var += __shfl_xor_sync(lane_half_mask, var, 4); var += __shfl_xor_sync(lane_half_mask, var, 8);
      const float rstd = rsqrtf(var * kInvCz + eps);
      float c1 = 0.0f, c2 = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) { const float xh = xf[e] * rstd; xf[e] = xh; c1 += gs[e]; c2 += gs[e] * xh; }
      c1 += __shfl_xor_sync(lane_half_mask, c1, 1); c1 += __shfl_xor_sync(lane_half_mask, c1, 2);
      c1 += __shfl_xor_sync(lane_half_mask, c1, 4); c1 += __shfl_xor_sync(lane_half_mask, c1, 8);
      c2 += __shfl_xor_sync(lane_half_mask, c2, 1); c2 += __shfl_xor_sync(lane_half_mask, c2, 2);
      c2 += __shfl_xor_sync(lane_half_mask, c2, 4); c2 += __shfl_xor_sync(lane_half_mask, c2, 8);
      c1 *= kInvCz; c2 *= kInvCz;
      uint4 out4;
      out4.x = pack_bf16x2(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
      out4.y = pack_bf16x2(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
      out4.z = pack_bf16x2(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
      out4.w = pack_bf16x2(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
      if constexpr (ADD_RES) {
        const uint4 rv = (c8_ln < 8) ? sDY0[swz64(rr, c8_ln)] : sDY1[swz64(rr, c8_ln - 8)];
        out4.x = add_bf16x2_rn(rv.x, out4.x); out4.y = add_bf16x2_rn(rv.y, out4.y);
        out4.z = add_bf16x2_rn(rv.z, out4.z); out4.w = add_bf16x2_rn(rv.w, out4.w);
      }
      if constexpr (ADD_DZ) {
        const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8);
        out4.x = add_bf16x2_rn(pv.x, out4.x); out4.y = add_bf16x2_rn(pv.y, out4.y);
        out4.z = add_bf16x2_rn(pv.z, out4.z); out4.w = add_bf16x2_rn(pv.w, out4.w);
      }
      *reinterpret_cast<uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8) = out4;
    }
    return;
  }

  // Branch B: BM=64 wave-3 tail with SPLIT_H=2 (sDY intact via sW2 staging, normal st.global!)
  constexpr int BM = 64;
  uint4* sDY0 = smem_raw;                       // 8 KiB
  uint4* sDY1 = sDY0 + 512;                     // 8 KiB
  uint4* sW2_all = sDY1 + 512;                  // 2 WGs x 2 stages x 8 KiB = 32 KiB
  uint4* sW1_all = sW2_all + 2048;              // 2 WGs x 3 stages x 8 KiB = 48 KiB -> 96 KiB
  const int rlo_l = w_in * 16 + g;
  const int rhi_l = rlo_l + 8;
  const uint32_t rb = n_full128 * 128u + (blockIdx.x - n_full128) * static_cast<uint32_t>(BM);
  const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
  const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
  const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
  const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);

  #pragma unroll 1
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const uint32_t rg = rb + static_cast<uint32_t>(r);
    const bool ok = is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8);
    cp_async_16b_z(
        smem_u32((c8 < 8) ? (sDY0 + swz64(r, c8)) : (sDY1 + swz64(r, c8 - 8))),
        reinterpret_cast<const uint4*>(dz_out + static_cast<size_t>(ok ? rg : 0u) * kCz) + c8,
        ok);
  }
  cp_async_commit();
  pt_cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  uint4* sW2 = sW2_all + wg_id * 1024;
  uint4* sW1 = sW1_all + wg_id * 1536;
  const int h_wg_base = wg_id * 256;
  auto ld_w_wg = [&](int s2, int s1, int hs) {
    const int h0 = h_wg_base + hs * 32;
    const int hb = h0 >> 3;
    uint4* sw2 = sW2 + s2 * 512;
    uint4* sw1 = sW1 + s1 * 512;
    #pragma unroll 1
    for (int idx = ltid; idx < 32 * 16; idx += 128) {
      const int h = idx >> 4;
      const int c8 = idx & 15;
      cp_async_16b(smem_u32(sw2 + ((c8 < 8) ? swz64(h, c8) : (256 + swz64(h, c8 - 8)))),
                   w2_g4 + (h0 + h) * 16 + c8);
    }
    #pragma unroll 1
    for (int idx = ltid; idx < 128 * 4; idx += 128) {
      const int c = idx >> 2;
      const int h4 = idx & 3;
      cp_async_16b(smem_u32(sw1 + ((c < 64) ? swz32(c, h4) : (256 + swz32(c - 64, h4)))),
                   w1_g4 + c * 64 + hb + h4);
    }
    cp_async_commit();
  };
  ld_w_wg(0, 0, 0);
  pt_cp_wait<0>();
  fence_proxy_async();
  wg_bar_sync(wg_id);

  float ad[64];
  #pragma unroll
  for (int i = 0; i < 64; ++i) ad[i] = 0.0f;
  const uint32_t dy0b = smem_u32(sDY0), dy1b = smem_u32(sDY1);
  int st1 = 0, st1_nxt = 1;
  #pragma unroll 1
  for (int hs = 0; hs < 8; ++hs) {
    const int st2 = hs & 1;
    const uint32_t w20 = smem_u32(sW2 + st2 * 512);
    const uint32_t w21 = w20 + 4096u;
    const uint32_t w10 = smem_u32(sW1 + st1 * 512);
    if (hs + 1 < 8) {
      ld_w_wg(st2 ^ 1, st1_nxt, hs + 1);
      st1 = st1_nxt;
      st1_nxt = (st1_nxt == 2) ? 0 : (st1_nxt + 1);
    }
    float adh[16];
    wgmma_fence();
    pt_v5_wgmma_m64n32k16_ss_init<0, 0>(adh, make_wgmma_desc(dy0b + 0u, 16u, 1024u), make_wgmma_desc(w20 + 0u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 32u, 16u, 1024u), make_wgmma_desc(w20 + 32u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 64u, 16u, 1024u), make_wgmma_desc(w20 + 64u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 96u, 16u, 1024u), make_wgmma_desc(w20 + 96u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 0u, 16u, 1024u), make_wgmma_desc(w21 + 0u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 32u, 16u, 1024u), make_wgmma_desc(w21 + 32u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 64u, 16u, 1024u), make_wgmma_desc(w21 + 64u, 16u, 1024u));
    wgmma_m64n32k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 96u, 16u, 1024u), make_wgmma_desc(w21 + 96u, 16u, 1024u));
    wgmma_commit();
    wgmma_wait<0>();
    const int wc = (h_wg_base + hs * 32) >> 5;
    const uint32_t ml = vlo ? __ldg(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + wc) : 0u;
    const uint32_t mh = vhi ? __ldg(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + wc) : 0u;
    uint32_t dha[2][4];
    #pragma unroll
    for (int kt0 = 0; kt0 < 2; ++kt0) {
      const int j0 = kt0 * 2, j1 = j0 + 1;
      const int sh0 = kt0 * 16 + 2 * t, sh1 = sh0 + 8;
      const uint32_t kl0 = (((ml >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
      const uint32_t kh0 = (((mh >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
      const uint32_t kl1 = (((ml >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
      const uint32_t kh1 = (((mh >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
      dha[kt0][0] = pack_bf16x2(adh[j0 * 4], adh[j0 * 4 + 1]) & kl0;
      dha[kt0][1] = pack_bf16x2(adh[j0 * 4 + 2], adh[j0 * 4 + 3]) & kh0;
      dha[kt0][2] = pack_bf16x2(adh[j1 * 4], adh[j1 * 4 + 1]) & kl1;
      dha[kt0][3] = pack_bf16x2(adh[j1 * 4 + 2], adh[j1 * 4 + 3]) & kh1;
    }
    wgmma_fence();
    wgmma_m64n128k16_rs_c<0, 1>(ad, dha[0], make_wgmma_desc(w10 + 0u, 16u, 512u, 2u));
    wgmma_m64n128k16_rs_c<0, 1>(ad, dha[1], make_wgmma_desc(w10 + 32u, 16u, 512u, 2u));
    wgmma_commit();
    if (hs + 1 < 8) {
      pt_cp_wait<0>();
      fence_proxy_async();
      wg_bar_sync(wg_id);
    }
  }
  wgmma_wait<0>();
  __syncthreads();

  float* sRed = reinterpret_cast<float*>(sW1_all);
  if (wg_id == 0) {
    #pragma unroll
    for (int i = 0; i < 64; ++i) sRed[i * 128 + ltid] = ad[i];
  }
  __syncthreads();
  uint4* sDX0 = sW2_all;
  uint4* sDX1 = sW2_all + 512;
  if (wg_id == 1) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      uint4* sp = (p == 0) ? sDX0 : sDX1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int bi = p * 32 + j * 4;
        const float r0 = ad[bi + 0] + sRed[(bi + 0) * 128 + ltid];
        const float r1 = ad[bi + 1] + sRed[(bi + 1) * 128 + ltid];
        const float r2 = ad[bi + 2] + sRed[(bi + 2) * 128 + ltid];
        const float r3 = ad[bi + 3] + sRed[(bi + 3) * 128 + ltid];
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) = pack_bf16x2(r0, r1);
        *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) = pack_bf16x2(r2, r3);
      }
    }
  }
  __syncthreads();
  if (tid == 0) l2_pdl::pdl_launch_dependents();
  const int c8_ln = tid & 15;
  const int r0_ln = tid >> 4;
  const uint32_t lane_half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  const float4 s0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 0);
  const float4 s1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + c8_ln * 2 + 1);
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
  #pragma unroll 1
  for (int rr = r0_ln; rr < BM; rr += 16) {
    const uint32_t rg = rb + static_cast<uint32_t>(rr);
    if (rg >= T) continue;
    if (!is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8)) {
      *reinterpret_cast<uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8) = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(rg) * kCz + c8_ln * 8));
    const uint4 dv = (c8_ln < 8) ? sDX0[swz64(rr, c8_ln)] : sDX1[swz64(rr, c8_ln - 8)];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w}, dp[4] = {dv.x, dv.y, dv.z, dv.w};
    float xf[8], gs[8], sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      sum += xf[e];
      gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e];
    }
    sum += __shfl_xor_sync(lane_half_mask, sum, 1); sum += __shfl_xor_sync(lane_half_mask, sum, 2);
    sum += __shfl_xor_sync(lane_half_mask, sum, 4); sum += __shfl_xor_sync(lane_half_mask, sum, 8);
    const float mean = sum * kInvCz;
    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
    var += __shfl_xor_sync(lane_half_mask, var, 1); var += __shfl_xor_sync(lane_half_mask, var, 2);
    var += __shfl_xor_sync(lane_half_mask, var, 4); var += __shfl_xor_sync(lane_half_mask, var, 8);
    const float rstd = rsqrtf(var * kInvCz + eps);
    float c1 = 0.0f, c2 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { const float xh = xf[e] * rstd; xf[e] = xh; c1 += gs[e]; c2 += gs[e] * xh; }
    c1 += __shfl_xor_sync(lane_half_mask, c1, 1); c1 += __shfl_xor_sync(lane_half_mask, c1, 2);
    c1 += __shfl_xor_sync(lane_half_mask, c1, 4); c1 += __shfl_xor_sync(lane_half_mask, c1, 8);
    c2 += __shfl_xor_sync(lane_half_mask, c2, 1); c2 += __shfl_xor_sync(lane_half_mask, c2, 2);
    c2 += __shfl_xor_sync(lane_half_mask, c2, 4); c2 += __shfl_xor_sync(lane_half_mask, c2, 8);
    c1 *= kInvCz; c2 *= kInvCz;
    uint4 out4;
    out4.x = pack_bf16x2(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
    out4.y = pack_bf16x2(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
    out4.z = pack_bf16x2(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
    out4.w = pack_bf16x2(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
    if constexpr (ADD_RES) {
      const uint4 rv = (c8_ln < 8) ? sDY0[swz64(rr, c8_ln)] : sDY1[swz64(rr, c8_ln - 8)];
      out4.x = add_bf16x2_rn(rv.x, out4.x); out4.y = add_bf16x2_rn(rv.y, out4.y);
      out4.z = add_bf16x2_rn(rv.z, out4.z); out4.w = add_bf16x2_rn(rv.w, out4.w);
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8);
      out4.x = add_bf16x2_rn(pv.x, out4.x); out4.y = add_bf16x2_rn(pv.y, out4.y);
      out4.z = add_bf16x2_rn(pv.z, out4.z); out4.w = add_bf16x2_rn(pv.w, out4.w);
    }
    *reinterpret_cast<uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8_ln * 8) = out4;
  }
}

#else  // !(__CUDA_ARCH__ >= 900) host-side stub template symbols

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool SKIP_OUT = false>
__global__ void pair_trans_sm90a_fwd_kernel(
    const __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__, uint32_t* __restrict__,
    float* __restrict__, const float* __restrict__, const uint8_t* __restrict__,
    const float* __restrict__, const float* __restrict__, const __nv_bfloat16* __restrict__,
    const float* __restrict__, const __nv_bfloat16* __restrict__, const float* __restrict__,
    int64_t, int, float) {
  __trap();
}

template <bool ADD_RES, bool ADD_DZ>
__global__ void pair_trans_sm90a_bwd_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, __nv_bfloat16*,
    const uint32_t* __restrict__, const uint8_t* __restrict__, const float* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, int64_t, int, float) {
  __trap();
}

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool SKIP_OUT = false>
__global__ void pair_trans_sm90a_fwd_bm64_kernel(
    const __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__, uint32_t* __restrict__,
    float* __restrict__, const float* __restrict__, const uint8_t* __restrict__,
    const float* __restrict__, const float* __restrict__, const __nv_bfloat16* __restrict__,
    const float* __restrict__, const __nv_bfloat16* __restrict__, const float* __restrict__,
    int64_t, int, float) {
  __trap();
}

template <bool ADD_RES, bool ADD_DZ>
__global__ void pair_trans_sm90a_bwd_bm64_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, __nv_bfloat16*,
    const uint32_t* __restrict__, const uint8_t* __restrict__, const float* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, int64_t, int, float) {
  __trap();
}

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool SKIP_OUT = false>
__global__ void pair_trans_sm90a_fwd_bm128_bh64_kernel(
    const __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__, uint32_t* __restrict__,
    float* __restrict__, const float* __restrict__, const uint8_t* __restrict__,
    const float* __restrict__, const float* __restrict__, const __nv_bfloat16* __restrict__,
    const float* __restrict__, const __nv_bfloat16* __restrict__, const float* __restrict__,
    int64_t, int, float) {
  __trap();
}

template <bool ADD_RES, bool ADD_DZ>
__global__ void pair_trans_sm90a_bwd_bm128_bh64_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, __nv_bfloat16*,
    const uint32_t* __restrict__, const uint8_t* __restrict__, const float* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, int64_t, int, float) {
  __trap();
}

template <int NUM_WGS, int BH, int SPLIT_H, bool COAL_MASK, int MIN_BLOCKS>
__global__ void pair_trans_sm90a_r1f_v2_kernel(
    const __nv_bfloat16* __restrict__, uint32_t* __restrict__, float* __restrict__,
    const uint8_t* __restrict__, const float* __restrict__, const float* __restrict__,
    const __nv_bfloat16* __restrict__, const float* __restrict__, int64_t, int, float) {
  __trap();
}

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS,
          int NUM_WGS, int MIN_BLOCKS>
__global__ void pair_trans_sm90a_fwd_v2_kernel(
    const __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__, uint32_t* __restrict__,
    float* __restrict__, const float* __restrict__, const uint8_t* __restrict__,
    const float* __restrict__, const float* __restrict__, const __nv_bfloat16* __restrict__,
    const float* __restrict__, const __nv_bfloat16* __restrict__, const float* __restrict__,
    int64_t, int, float) {
  __trap();
}

template <bool ADD_RES, bool ADD_DZ, int NUM_WGS, int MIN_BLOCKS>
__global__ void pair_trans_sm90a_bwd_v2_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, __nv_bfloat16*,
    const uint32_t* __restrict__, const uint8_t* __restrict__, const float* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, int64_t, int, float) {
  __trap();
}

__global__ void pair_trans_sm90a_r1f_5wg_n128_kernel(
    const __nv_bfloat16* __restrict__, uint32_t* __restrict__, float* __restrict__,
    const uint8_t* __restrict__, const float* __restrict__, const float* __restrict__,
    const __nv_bfloat16* __restrict__, const float* __restrict__, int64_t, int, float) {
  __trap();
}

__global__ void pair_trans_sm90a_r1f_coop_n128_kernel(
    const __nv_bfloat16* __restrict__, uint32_t* __restrict__, float* __restrict__,
    const uint8_t* __restrict__, const float* __restrict__, const float* __restrict__,
    const __nv_bfloat16* __restrict__, const float* __restrict__, int64_t, int, float) {
  __trap();
}

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool HAS_U_NEXT = false>
__global__ void pair_trans_sm90a_fwd_n128_kernel(
    const __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__, uint32_t* __restrict__,
    float* __restrict__, const float* __restrict__, const uint8_t* __restrict__,
    const float* __restrict__, const float* __restrict__, const __nv_bfloat16* __restrict__,
    const float* __restrict__, const __nv_bfloat16* __restrict__, const float* __restrict__,
    int64_t, int, float, const __nv_bfloat16* __restrict__ = nullptr) {
  __trap();
}

template <bool ADD_RES, bool ADD_DZ>
__global__ void pair_trans_sm90a_bwd_n128_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, __nv_bfloat16*,
    const uint32_t* __restrict__, const uint8_t* __restrict__, const float* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, int64_t, int, float) {
  __trap();
}

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool HAS_U_NEXT = false>
__global__ void pair_trans_sm90a_fwd_v4_kernel(
    const __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__, uint32_t* __restrict__,
    float* __restrict__, const float* __restrict__, const uint8_t* __restrict__,
    const float* __restrict__, const float* __restrict__, const __nv_bfloat16* __restrict__,
    const float* __restrict__, const __nv_bfloat16* __restrict__, const float* __restrict__,
    int64_t, PtFastDiv, uint32_t, float, const __nv_bfloat16* __restrict__ = nullptr) {
  __trap();
}

template <bool ADD_RES, bool ADD_DZ>
__global__ void pair_trans_sm90a_bwd_v4_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, __nv_bfloat16*,
    const uint32_t* __restrict__, const uint8_t* __restrict__, const float* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, int64_t, PtFastDiv, uint32_t, float) {
  __trap();
}

__global__ void pair_trans_sm90a_r1f_v5_4wg_kernel(
    const __grid_constant__ CUtensorMap, const __nv_bfloat16* __restrict__, uint32_t* __restrict__,
    float* __restrict__, const uint8_t* __restrict__, const float* __restrict__,
    const float* __restrict__, const float* __restrict__, int64_t, PtFastDiv, float) {
  __trap();
}

__global__ void pair_trans_sm90a_r1f_v5_5wg_kernel(
    const __grid_constant__ CUtensorMap, const __nv_bfloat16* __restrict__, uint32_t* __restrict__,
    float* __restrict__, const uint8_t* __restrict__, const float* __restrict__,
    const float* __restrict__, const float* __restrict__, int64_t, PtFastDiv, float) {
  __trap();
}

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool HAS_U_NEXT = false>
__global__ void pair_trans_sm90a_fwd_v5_n128_kernel(
    const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap,
    const __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__, uint32_t* __restrict__,
    float* __restrict__, const float* __restrict__, const uint8_t* __restrict__,
    const float* __restrict__, const float* __restrict__, const float* __restrict__,
    const float* __restrict__, int64_t, PtFastDiv, float, const __nv_bfloat16* __restrict__ = nullptr) {
  __trap();
}

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool HAS_U_NEXT = false>
__global__ void pair_trans_sm90a_fwd_v5_kernel(
    const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap,
    const __nv_bfloat16* __restrict__, __nv_bfloat16* __restrict__, uint32_t* __restrict__,
    float* __restrict__, const float* __restrict__, const uint8_t* __restrict__,
    const float* __restrict__, const float* __restrict__, const __nv_bfloat16* __restrict__,
    const float* __restrict__, const __nv_bfloat16* __restrict__, const float* __restrict__,
    int64_t, PtFastDiv, uint32_t, float, const __nv_bfloat16* __restrict__ = nullptr) {
  __trap();
}

template <bool ADD_RES, bool ADD_DZ>
__global__ void pair_trans_sm90a_bwd_v5_n128_kernel(
    const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, __nv_bfloat16*,
    const uint32_t* __restrict__, const uint8_t* __restrict__, const float* __restrict__,
    int64_t, PtFastDiv, float) {
  __trap();
}

template <bool ADD_RES, bool ADD_DZ>
__global__ void pair_trans_sm90a_bwd_v5_w3_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, __nv_bfloat16*,
    const uint32_t* __restrict__, const uint8_t* __restrict__, const float* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, int64_t, PtFastDiv, uint32_t, float) {
  __trap();
}

#endif  // __CUDA_ARCH__ >= 900

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// ============================================================================
// W14-9 (PAIRTRANS-V6): Persistent 132-CTA 3-WG Hopper WS (m64n128 / split-half
// m64n64 bwd) with pinned W1 (128 KiB), exact __hgt2_mask + PRMT mask packing,
// sZ_raw residual preservation (ZERO __ldg(z_in)), and 1D/2D TMA bulk stores.
// Default-ON; opt-out via TC2_TRUNK_SM90_PT_V6=0.
// ============================================================================
__device__ __forceinline__ uint32_t pt_v6_hgt0_b32(uint32_t p) {
  const uint32_t z = 0u;
  return __hgt2_mask(*reinterpret_cast<const __nv_bfloat162*>(&p),
                     *reinterpret_cast<const __nv_bfloat162*>(&z));
}

__device__ __forceinline__ uint32_t pt_v6_gt0_pair_bits(uint32_t p) {
  const uint32_t g = pt_v6_hgt0_b32(p);
  return (g & 1u) | ((g >> 15) & 2u);
}

__device__ __forceinline__ uint32_t pt_v6_pack_4_hgt0(
    uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3) {
  const uint32_t b01 = __byte_perm(g0, g1, 0x6420u);
  const uint32_t b23 = __byte_perm(g2, g3, 0x6420u);
  return (__byte_perm(b01, b23, 0x6420u) & 0x01010101u) |
         (__byte_perm(b01, b23, 0x7531u) & 0x02020202u);
}

__device__ __forceinline__ void pt_v6_tma_store_1d(void* dst_gmem, uint32_t src_smem, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
               :: "l"(dst_gmem), "r"(src_smem), "r"(bytes) : "memory");
}

__device__ __forceinline__ void pt_v6_tma_store_2d(const void* map, uint32_t src_smem, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(map), "r"(src_smem), "r"(c0), "r"(c1) : "memory");
}

__device__ __forceinline__ void pt_v6_tma_store_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void pt_v6_tma_store_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}

template <int N>
__device__ __forceinline__ void pt_v6_reg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}

template <int N>
__device__ __forceinline__ void pt_v6_reg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}

__device__ __forceinline__ void pt_v6_named_bar_sync(int id, int nthr) {
  // Non-aligned barrier.sync: only 256 of 384 CTA threads (wg=1,2) participate (PTX ISA §9.7.15.1).
  asm volatile("barrier.sync %0, %1;\n" :: "r"(id), "r"(nthr) : "memory");
}

template <bool WRITE_STATS, bool HAS_PREV_STATS>
__device__ __forceinline__ void pt_v6_ln_row_64_io(
    const uint4* sR0, const uint4* sR1, uint4* sW0, uint4* sW1,
    uint32_t rb, uint32_t T, int64_t T_in, PtFastDiv fdL,
    const uint8_t* __restrict__ seq_mask_u8, int rlo_l, int rhi_l, int t,
    const float4* __restrict__ sc4, const float4* __restrict__ of4,
    const float* __restrict__ prev_ln_stats, float* __restrict__ stats_out, float eps) {
  const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
  const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
  const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
  const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);
  uint4 lo_v[4], hi_v[4];
  float mlo = 0.0f, mhi = 0.0f, rsl = 0.0f, rsh = 0.0f;
  if constexpr (HAS_PREV_STATS) {
    if (vlo) {
      const float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rlo) * 2);
      mlo = st.x; rsl = st.y;
    }
    if (vhi) {
      const float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + static_cast<size_t>(rhi) * 2);
      mhi = st.x; rsh = st.y;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4* sr = (i < 2) ? sR0 : sR1;
      const int c8 = (i & 1) * 4 + t;
      lo_v[i] = sr[swz64(rlo_l, c8)];
      hi_v[i] = sr[swz64(rhi_l, c8)];
    }
  } else {
    float sl = 0.0f, sh = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4* sr = (i < 2) ? sR0 : sR1;
      const int c8 = (i & 1) * 4 + t;
      lo_v[i] = sr[swz64(rlo_l, c8)];
      hi_v[i] = sr[swz64(rhi_l, c8)];
      sl += bf16_lo(lo_v[i].x) + bf16_hi(lo_v[i].x) + bf16_lo(lo_v[i].y) + bf16_hi(lo_v[i].y) +
            bf16_lo(lo_v[i].z) + bf16_hi(lo_v[i].z) + bf16_lo(lo_v[i].w) + bf16_hi(lo_v[i].w);
      sh += bf16_lo(hi_v[i].x) + bf16_hi(hi_v[i].x) + bf16_lo(hi_v[i].y) + bf16_hi(hi_v[i].y) +
            bf16_lo(hi_v[i].z) + bf16_hi(hi_v[i].z) + bf16_lo(hi_v[i].w) + bf16_hi(hi_v[i].w);
    }
    sl += __shfl_xor_sync(0xffffffffu, sl, 1); sl += __shfl_xor_sync(0xffffffffu, sl, 2);
    sh += __shfl_xor_sync(0xffffffffu, sh, 1); sh += __shfl_xor_sync(0xffffffffu, sh, 2);
    mlo = vlo ? (sl * kInvCz) : 0.0f;
    mhi = vhi ? (sh * kInvCz) : 0.0f;
    float vl = 0.0f, vh = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t pl[4] = {lo_v[i].x, lo_v[i].y, lo_v[i].z, lo_v[i].w};
      const uint32_t ph[4] = {hi_v[i].x, hi_v[i].y, hi_v[i].z, hi_v[i].w};
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float d0 = bf16_lo(pl[q]) - mlo, d1 = bf16_hi(pl[q]) - mlo;
        const float d2 = bf16_lo(ph[q]) - mhi, d3 = bf16_hi(ph[q]) - mhi;
        vl += d0 * d0 + d1 * d1;
        vh += d2 * d2 + d3 * d3;
      }
    }
    vl += __shfl_xor_sync(0xffffffffu, vl, 1); vl += __shfl_xor_sync(0xffffffffu, vl, 2);
    vh += __shfl_xor_sync(0xffffffffu, vh, 1); vh += __shfl_xor_sync(0xffffffffu, vh, 2);
    rsl = vlo ? rsqrtf(vl * kInvCz + eps) : 0.0f;
    rsh = vhi ? rsqrtf(vh * kInvCz + eps) : 0.0f;
  }
  if constexpr (WRITE_STATS) {
    if (t == 0 && stats_out != nullptr) {
      if (rlo < T) *reinterpret_cast<float2*>(stats_out + static_cast<size_t>(rlo) * 2) = vlo ? make_float2(mlo, rsl) : make_float2(0.0f, 0.0f);
      if (rhi < T) *reinterpret_cast<float2*>(stats_out + static_cast<size_t>(rhi) * 2) = vhi ? make_float2(mhi, rsh) : make_float2(0.0f, 0.0f);
    }
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4* sw = (i < 2) ? sW0 : sW1;
    const int c8l = (i & 1) * 4 + t;
    const int c8g = (i >> 1) * 8 + c8l;
    const uint32_t pl[4] = {lo_v[i].x, lo_v[i].y, lo_v[i].z, lo_v[i].w};
    const uint32_t ph[4] = {hi_v[i].x, hi_v[i].y, hi_v[i].z, hi_v[i].w};
    const float4 s0 = __ldg(sc4 + c8g * 2), s1 = __ldg(sc4 + c8g * 2 + 1);
    const float4 o0 = __ldg(of4 + c8g * 2), o1 = __ldg(of4 + c8g * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
    uint32_t ol[4], oh[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      ol[q] = pack_bf16x2(vlo ? ((bf16_lo(pl[q]) - mlo) * rsl * sv[2 * q] + ov[2 * q]) : 0.0f,
                          vlo ? ((bf16_hi(pl[q]) - mlo) * rsl * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
      oh[q] = pack_bf16x2(vhi ? ((bf16_lo(ph[q]) - mhi) * rsh * sv[2 * q] + ov[2 * q]) : 0.0f,
                          vhi ? ((bf16_hi(ph[q]) - mhi) * rsh * sv[2 * q + 1] + ov[2 * q + 1]) : 0.0f);
    }
    sw[swz64(rlo_l, c8l)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
    sw[swz64(rhi_l, c8l)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
  }
}

__device__ __forceinline__ void pt_v6_gemm1_n128(float (&ah)[64], uint32_t x0b, uint32_t x1b, uint32_t wb) {
  wgmma_fence();
  pt_v5_wgmma_m64n128k16_ss_init<0, 1>(ah, make_wgmma_desc(x0b + 0u, 16u, 1024u), make_wgmma_desc(wb + 0u, 16384u, 1024u));
  wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 32u, 16u, 1024u), make_wgmma_desc(wb + 2048u, 16384u, 1024u));
  wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 64u, 16u, 1024u), make_wgmma_desc(wb + 4096u, 16384u, 1024u));
  wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x0b + 96u, 16u, 1024u), make_wgmma_desc(wb + 6144u, 16384u, 1024u));
  wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 0u, 16u, 1024u), make_wgmma_desc(wb + 8192u, 16384u, 1024u));
  wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 32u, 16u, 1024u), make_wgmma_desc(wb + 10240u, 16384u, 1024u));
  wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 64u, 16u, 1024u), make_wgmma_desc(wb + 12288u, 16384u, 1024u));
  wgmma_m64n128k16_ss_c<0, 1, 1>(ah, make_wgmma_desc(x1b + 96u, 16u, 1024u), make_wgmma_desc(wb + 14336u, 16384u, 1024u));
  wgmma_commit();
}

__device__ __forceinline__ void pt_v6_gemm2_rs(float (&ay)[64], const uint32_t (&ha)[4][4], uint32_t w2b) {
  wgmma_fence();
  wgmma_m64n128k16_rs_c<1, 1>(ay, ha[0], make_wgmma_desc(w2b + 0u, 8192u, 1024u));
  wgmma_m64n128k16_rs_c<1, 1>(ay, ha[1], make_wgmma_desc(w2b + 2048u, 8192u, 1024u));
  wgmma_m64n128k16_rs_c<1, 1>(ay, ha[2], make_wgmma_desc(w2b + 4096u, 8192u, 1024u));
  wgmma_m64n128k16_rs_c<1, 1>(ay, ha[3], make_wgmma_desc(w2b + 6144u, 8192u, 1024u));
  wgmma_commit();
}

// 1. r1f_v6: 132 CTAs, 3-WG WS, pinned W1 (128K), dbl-buf sX (64K), dbl-buf sM (16K 1D TMA store),
//    unrolled b1_0..b1_3 reg preload, exact __hgt2_mask + PRMT mask packing (0 B spills!).
__global__ void __launch_bounds__(384) pair_trans_sm90a_r1f_v6_kernel(
    const __grid_constant__ CUtensorMap tma_w1,
    const __grid_constant__ CUtensorMap tma_x,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ stats_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const float* __restrict__ b1,
    int64_t T_in,
    PtFastDiv fdL,
    float eps) {
  constexpr int BM = 128;
  extern __shared__ __align__(1024) uint4 smem_raw[];
  uint4* sW1 = smem_raw;                                   // 128 KiB
  uint4* sX = sW1 + 8192;                                  // 64 KiB (2 x 32 KiB)
  uint4* sM = sX + 4096;                                   // 16 KiB (2 x 8 KiB)
  uint32_t* sB1 = reinterpret_cast<uint32_t*>(sM + 1024);  // 1 KiB
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB1 + 256);
  uint64_t* fb_w1 = bars;
  uint64_t* fb_x = bars + 1;
  uint64_t* eb_x = bars + 3;
  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const uint32_t n_tiles = (T + BM - 1u) / BM;

  if (tid < 256) sB1[tid] = pack_bf16x2(b1[tid * 2], b1[tid * 2 + 1]);
  if (tid == 0) {
    pt_v5_prefetch_map(&tma_w1);
    pt_v5_prefetch_map(&tma_x);
    pt_v5_bar_init(fb_w1, 1u);
    pt_v5_bar_init(&fb_x[0], 1u); pt_v5_bar_init(&fb_x[1], 1u);
    pt_v5_bar_init(&eb_x[0], 2u); pt_v5_bar_init(&eb_x[1], 2u);
    pt_v5_bar_init_fence();
    pt_v5_bar_expect_tx(smem_u32(fb_w1), 128u * 1024u);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1 + p * 1024), smem_u32(fb_w1), p * 64, 0);
    }
  }
  __syncthreads();
  // Preload immutable W1/sB1 above before pdl_wait(); wait strictly before activation reads.
  l2_pdl::pdl_wait();

  if (wg == 0) {
    pt_v6_reg_dec<24>();
    if (ltid == 0) {
      uint32_t px[2] = {0u, 0u}, t_idx = 0u;
      for (uint32_t mt = blockIdx.x; mt < n_tiles; mt += gridDim.x, ++t_idx) {
        const uint32_t xb = t_idx & 1u;
        if (t_idx >= 2u) { pt_v5_bar_wait(smem_u32(&eb_x[xb]), px[xb]); px[xb] ^= 1u; }
        pt_v5_bar_expect_tx(smem_u32(&fb_x[xb]), 32u * 1024u);
        uint4* sXt = sX + xb * 2048;
        const int r0 = static_cast<int>(mt * BM);
        pt_v5_tma_load_2d(&tma_x, smem_u32(sXt), smem_u32(&fb_x[xb]), 0, r0);
        pt_v5_tma_load_2d(&tma_x, smem_u32(sXt + 1024), smem_u32(&fb_x[xb]), 64, r0);
      }
    }
  } else {
    pt_v6_reg_inc<240>();
    const int cwg = wg - 1, w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
    const int rlo_l = cwg * 64 + w_in * 16 + g, rhi_l = rlo_l + 8;
    const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
    const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
    uint32_t b1_0[16], b1_1[16], b1_2[16], b1_3[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      b1_0[j] = sB1[0 * 64 + j * 4 + t];
      b1_1[j] = sB1[1 * 64 + j * 4 + t];
      b1_2[j] = sB1[2 * 64 + j * 4 + t];
      b1_3[j] = sB1[3 * 64 + j * 4 + t];
    }
    pt_v5_bar_wait(smem_u32(fb_w1), 0u);
    uint32_t fx[2] = {0u, 0u}, t_idx = 0u;
    for (uint32_t mt = blockIdx.x; mt < n_tiles; mt += gridDim.x, ++t_idx) {
      const uint32_t xb = t_idx & 1u;
      const uint32_t rb = mt * BM;
      const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
      const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
      const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
      const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);
      pt_v5_bar_wait(smem_u32(&fb_x[xb]), fx[xb]);
      fx[xb] ^= 1u;
      uint4* sX0 = sX + xb * 2048;
      uint4* sX1 = sX0 + 1024;
      pt_v6_ln_row_64_io<true, false>(
          sX0, sX1, sX0, sX1, rb, T, T_in, fdL, seq_mask_u8, rlo_l, rhi_l, t,
          sc4, of4, nullptr, stats_out, eps);
      fence_proxy_async();
      if (t_idx >= 2u && cwg == 0 && ltid == 0) pt_v6_tma_store_wait_read<1>();
      pt_v6_named_bar_sync(1, 256);
      const uint32_t x0b = smem_u32(sX0 + cwg * 512);
      const uint32_t x1b = smem_u32(sX1 + cwg * 512);
      uint32_t* sMu = reinterpret_cast<uint32_t*>(sM + xb * 512);
      auto emit = [&](const float (&ah)[64], const uint32_t (&br)[16], int gp) {
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
          uint32_t gl[4], gh[4];
          #pragma unroll
          for (int j0 = 0; j0 < 4; ++j0) {
            const int j = wi * 4 + j0;
            const uint32_t bb = br[j];
            gl[j0] = pt_v6_hgt0_b32(add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb));
            gh[j0] = pt_v6_hgt0_b32(add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb));
          }
          uint32_t ml = pt_v6_pack_4_hgt0(gl[0], gl[1], gl[2], gl[3]) << (2 * t);
          uint32_t mh = pt_v6_pack_4_hgt0(gh[0], gh[1], gh[2], gh[3]) << (2 * t);
          ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
          mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
          if (t == 0) {
            sMu[(rlo_l * 4 + gp) * 4 + wi] = vlo ? ml : 0u;
            sMu[(rhi_l * 4 + gp) * 4 + wi] = vhi ? mh : 0u;
          }
        }
      };
      float ah0[64], ah1[64];
      pt_v6_gemm1_n128(ah0, x0b, x1b, smem_u32(sW1 + 0 * 2048));
      pt_v6_gemm1_n128(ah1, x0b, x1b, smem_u32(sW1 + 1 * 2048));
      wgmma_wait<1>(); emit(ah0, b1_0, 0);
      pt_v6_gemm1_n128(ah0, x0b, x1b, smem_u32(sW1 + 2 * 2048));
      wgmma_wait<1>(); emit(ah1, b1_1, 1);
      pt_v6_gemm1_n128(ah1, x0b, x1b, smem_u32(sW1 + 3 * 2048));
      wgmma_wait<1>(); emit(ah0, b1_2, 2);
      wgmma_wait<0>(); emit(ah1, b1_3, 3);
      fence_proxy_async();
      pt_v6_named_bar_sync(1, 256);
      if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_x[xb]));
      if (cwg == 0 && ltid == 0) {
        const uint32_t rows = (rb + BM <= T) ? BM : (T - rb);
        pt_v6_tma_store_1d(relu_mask_u32 + static_cast<size_t>(rb) * kMaskWords, smem_u32(sMu), rows * 64u);
        pt_v6_tma_store_commit();
        if (mt + gridDim.x >= n_tiles) l2_pdl::pdl_launch_dependents();
      }
    }
    if (cwg == 0 && ltid == 0) pt_v6_tma_store_wait_read<0>();
  }
}

// 2. fwd_v6: 132 CTAs, 3-WG WS, pinned W1 (128K), W2 2x16K TMA, sZ_raw (32K) + sX_ln (32K)
//    -> ZERO __ldg(z_in) residual re-read, exact __hgt2_mask + PRMT + uint4 mask store,
//    supports ALL modes (SAVE_MASK, ADD_RES, WRITE_STATS, HAS_PREV_STATS, HAS_U_NEXT)!
template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool HAS_U_NEXT = false>
__global__ void __launch_bounds__(384) pair_trans_sm90a_fwd_v6_kernel(
    const __grid_constant__ CUtensorMap tma_w1,
    const __grid_constant__ CUtensorMap tma_w2,
    const __grid_constant__ CUtensorMap tma_x,
    __nv_bfloat16* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ stats_out,
    const float* __restrict__ prev_ln_stats,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const float* __restrict__ b1,
    const float* __restrict__ b2,
    int64_t T_in,
    PtFastDiv fdL,
    float eps,
    const __nv_bfloat16* __restrict__ u_next = nullptr,
    uint32_t w3_full_128 = 0xffffffffu) {
  constexpr int BM = 128;
  extern __shared__ __align__(1024) uint4 smem_raw[];
  uint4* sW1 = smem_raw;                                   // 128 KiB
  uint4* sW2 = sW1 + 8192;                                 // 32 KiB (2 x 16 KiB)
  uint4* sZ = sW2 + 2048;                                  // 32 KiB (raw z_in preserved!)
  uint4* sX = sZ + 2048;                                   // 32 KiB (ln output -> epilogue out)
  uint32_t* sB1 = reinterpret_cast<uint32_t*>(sX + 2048);  // 1 KiB
  uint32_t* sB2 = sB1 + 256;                               // 256 B
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB2 + 64);
  uint64_t* fb_w1 = bars;
  uint64_t* fb_x = bars + 1;
  uint64_t* eb_x = bars + 2;
  uint64_t* fb_w2 = bars + 3;
  uint64_t* eb_w2 = bars + 5;
  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const uint32_t n_tiles = (T + BM - 1u) / BM;

  if (tid < 256) sB1[tid] = pack_bf16x2(b1[tid * 2], b1[tid * 2 + 1]);
  if (tid < 64)  sB2[tid] = pack_bf16x2(b2[tid * 2], b2[tid * 2 + 1]);
  if (tid == 0) {
    pt_v5_prefetch_map(&tma_w1);
    pt_v5_prefetch_map(&tma_w2);
    pt_v5_prefetch_map(&tma_x);
    pt_v5_bar_init(fb_w1, 1u);
    pt_v5_bar_init(fb_x, 1u);
    pt_v5_bar_init(eb_x, 2u);
    pt_v5_bar_init(&fb_w2[0], 1u); pt_v5_bar_init(&fb_w2[1], 1u);
    pt_v5_bar_init(&eb_w2[0], 2u); pt_v5_bar_init(&eb_w2[1], 2u);
    pt_v5_bar_init_fence();
    pt_v5_bar_expect_tx(smem_u32(fb_w1), 128u * 1024u);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1 + p * 1024), smem_u32(fb_w1), p * 64, 0);
    }
  }
  __syncthreads();
  // Immutable W1/sB1/sB2 preloaded above; wait strictly before activation reads.
  l2_pdl::pdl_wait();

  if (wg == 0) {
    pt_v6_reg_dec<24>();
    if (ltid == 0) {
      uint32_t px = 0u, pw[2] = {0u, 0u}, t_idx = 0u;
      for (uint32_t mt = blockIdx.x; mt < n_tiles; mt += gridDim.x, ++t_idx) {
        const int r0 = static_cast<int>(mt * BM);
        if (t_idx >= 1u) { pt_v5_bar_wait(smem_u32(eb_x), px); px ^= 1u; }
        pt_v5_bar_expect_tx(smem_u32(fb_x), 32u * 1024u);
        pt_v5_tma_load_2d(&tma_x, smem_u32(sZ), smem_u32(fb_x), 0, r0);
        pt_v5_tma_load_2d(&tma_x, smem_u32(sZ + 1024), smem_u32(fb_x), 64, r0);
        #pragma unroll 1
        for (int hs = 0; hs < 8; ++hs) {
          const uint32_t gs = t_idx * 8u + static_cast<uint32_t>(hs);
          const uint32_t ws = gs & 1u;
          if (gs >= 2u) { pt_v5_bar_wait(smem_u32(&eb_w2[ws]), pw[ws]); pw[ws] ^= 1u; }
          pt_v5_bar_expect_tx(smem_u32(&fb_w2[ws]), 16u * 1024u);
          pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + ws * 1024), smem_u32(&fb_w2[ws]), 0, hs * 64);
          pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + ws * 1024 + 512), smem_u32(&fb_w2[ws]), 64, hs * 64);
        }
      }
    }
  } else {
    pt_v6_reg_inc<240>();
    const int cwg = wg - 1, w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
    const int rlo_l = cwg * 64 + w_in * 16 + g, rhi_l = rlo_l + 8;
    const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
    const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
    uint32_t b2_reg[2][8];
    #pragma unroll
    for (int p = 0; p < 2; ++p)
      #pragma unroll
      for (int j = 0; j < 8; ++j) b2_reg[p][j] = sB2[p * 32 + j * 4 + t];
    pt_v5_bar_wait(smem_u32(fb_w1), 0u);
    uint32_t fx = 0u, fw[2] = {0u, 0u}, t_idx = 0u;
    for (uint32_t mt = blockIdx.x; mt < n_tiles; mt += gridDim.x, ++t_idx) {
      const uint32_t rb = mt * BM;
      const uint32_t rlo = rb + static_cast<uint32_t>(rlo_l);
      const uint32_t rhi = rb + static_cast<uint32_t>(rhi_l);
      const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
      const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);
      pt_v5_bar_wait(smem_u32(fb_x), fx);
      fx ^= 1u;
      pt_v6_ln_row_64_io<WRITE_STATS, HAS_PREV_STATS>(
          sZ, sZ + 1024, sX, sX + 1024, rb, T, T_in, fdL, seq_mask_u8, rlo_l, rhi_l, t,
          sc4, of4, prev_ln_stats, stats_out, eps);
      fence_proxy_async();
      pt_v6_named_bar_sync(1, 256);
      const uint32_t x0b = smem_u32(sX + cwg * 512);
      const uint32_t x1b = smem_u32(sX + 1024 + cwg * 512);
      float ay[64];
      #pragma unroll
      for (int i = 0; i < 64; ++i) ay[i] = 0.0f;
      float ah[64];
      auto pack_half = [&](int gp, int half, uint32_t (&ha)[4][4],
                           uint32_t& ml0, uint32_t& ml1, uint32_t& mh0, uint32_t& mh1) {
        if constexpr (SAVE_MASK) {
          uint32_t ml_w[2], mh_w[2];
          #pragma unroll
          for (int wi = 0; wi < 2; ++wi) {
            uint32_t gl[4], gh[4];
            #pragma unroll
            for (int j0 = 0; j0 < 4; ++j0) {
              const int j = half * 8 + wi * 4 + j0;
              const uint32_t bb = sB1[gp * 64 + j * 4 + t];
              const uint32_t pl = add_bf16x2_rn(pack_bf16x2(ah[j * 4], ah[j * 4 + 1]), bb);
              const uint32_t ph = add_bf16x2_rn(pack_bf16x2(ah[j * 4 + 2], ah[j * 4 + 3]), bb);
              gl[j0] = pt_v6_hgt0_b32(pl);
              gh[j0] = pt_v6_hgt0_b32(ph);
              const int kt = (wi * 4 + j0) >> 1;
              if ((j0 & 1) == 0) { ha[kt][0] = max_bf16x2_zero(pl); ha[kt][1] = max_bf16x2_zero(ph); }
              else               { ha[kt][2] = max_bf16x2_zero(pl); ha[kt][3] = max_bf16x2_zero(ph); }
            }
            uint32_t ml = pt_v6_pack_4_hgt0(gl[0], gl[1], gl[2], gl[3]) << (2 * t);
            uint32_t mh = pt_v6_pack_4_hgt0(gh[0], gh[1], gh[2], gh[3]) << (2 * t);
            ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
            mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
            ml_w[wi] = vlo ? ml : 0u;
            mh_w[wi] = vhi ? mh : 0u;
          }
          ml0 = ml_w[0]; ml1 = ml_w[1]; mh0 = mh_w[0]; mh1 = mh_w[1];
        } else {
          (void)ml0; (void)ml1; (void)mh0; (void)mh1;
          #pragma unroll
          for (int kt = 0; kt < 4; ++kt) {
            const int j0 = half * 8 + kt * 2, j1 = j0 + 1;
            const uint32_t bb0 = sB1[gp * 64 + j0 * 4 + t];
            const uint32_t bb1 = sB1[gp * 64 + j1 * 4 + t];
            ha[kt][0] = max_bf16x2_zero(add_bf16x2_rn(pack_bf16x2(ah[j0 * 4], ah[j0 * 4 + 1]), bb0));
            ha[kt][1] = max_bf16x2_zero(add_bf16x2_rn(pack_bf16x2(ah[j0 * 4 + 2], ah[j0 * 4 + 3]), bb0));
            ha[kt][2] = max_bf16x2_zero(add_bf16x2_rn(pack_bf16x2(ah[j1 * 4], ah[j1 * 4 + 1]), bb1));
            ha[kt][3] = max_bf16x2_zero(add_bf16x2_rn(pack_bf16x2(ah[j1 * 4 + 2], ah[j1 * 4 + 3]), bb1));
          }
        }
      };
      const bool is_w3_tail = (mt >= w3_full_128) && (mt + gridDim.x >= n_tiles);
      #pragma unroll 1
      for (int gp = 0; gp < 4; ++gp) {
        pt_v6_gemm1_n128(ah, x0b, x1b, smem_u32(sW1 + gp * 2048));
        wgmma_wait<0>();
        uint32_t ha0[4][4], ha1[4][4];
        uint32_t ml0, ml1, ml2, ml3, mh0, mh1, mh2, mh3;
        pack_half(gp, 0, ha0, ml0, ml1, mh0, mh1);
        const uint32_t ws0 = (t_idx * 8u + static_cast<uint32_t>(gp * 2)) & 1u;
        pt_v5_bar_wait(smem_u32(&fb_w2[ws0]), fw[ws0]); fw[ws0] ^= 1u;
        pt_v6_gemm2_rs(ay, ha0, smem_u32(sW2 + ws0 * 1024));
        pack_half(gp, 1, ha1, ml2, ml3, mh2, mh3);
        const uint32_t ws1 = ws0 ^ 1u;
        pt_v5_bar_wait(smem_u32(&fb_w2[ws1]), fw[ws1]); fw[ws1] ^= 1u;
        pt_v6_gemm2_rs(ay, ha1, smem_u32(sW2 + ws1 * 1024));
        if constexpr (SAVE_MASK) {
          if (t == 0) {
            if (rlo < T) *reinterpret_cast<uint4*>(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + gp * 4) = make_uint4(ml0, ml1, ml2, ml3);
            if (rhi < T) *reinterpret_cast<uint4*>(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + gp * 4) = make_uint4(mh0, mh1, mh2, mh3);
          }
        }
        wgmma_wait<1>();
        if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_w2[ws0]));
        wgmma_wait<0>();
        if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_w2[ws1]));
        if (__builtin_expect(is_w3_tail && gp == 1, 0)) {
          // Last tile of this CTA (wave-3 SPLIT_H=2 parity with v4/v5): sW1[0..4095] (64 KiB) is
          // dead after gp=1 finishes on both consumer WGs; gp=2..3 only read sW1[4096..8191].
          pt_v6_named_bar_sync(1, 256);
          float* sAy0 = reinterpret_cast<float*>(sW1);
          const int tid_c = cwg * 128 + ltid;
          #pragma unroll
          for (int i = 0; i < 64; ++i) {
            sAy0[i * 256 + tid_c] = ay[i];
            ay[i] = 0.0f;
          }
        }
      }
      pt_v6_named_bar_sync(1, 256);
      if (__builtin_expect(is_w3_tail, 0)) {
        // Match v4/v5 FP32 reduction order: H[256..511] + H[0..255].
        float* sAy0 = reinterpret_cast<float*>(sW1);
        const int tid_c = cwg * 128 + ltid;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
          ay[i] = ay[i] + sAy0[i * 256 + tid_c];
        }
      }
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint4* sp = sX + p * 1024;
        uint4* sz = sZ + p * 1024;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int bi = p * 32 + j * 4;
          const uint32_t bb = b2_reg[p][j];
          uint32_t ol = add_bf16x2_rn(pack_bf16x2(ay[bi], ay[bi + 1]), bb);
          uint32_t oh = add_bf16x2_rn(pack_bf16x2(ay[bi + 2], ay[bi + 3]), bb);
          if constexpr (ADD_RES) {
            const uint32_t rl = *(reinterpret_cast<uint32_t*>(&sz[swz64(rlo_l, j)]) + t);
            const uint32_t rh = *(reinterpret_cast<uint32_t*>(&sz[swz64(rhi_l, j)]) + t);
            ol = add_bf16x2_rn(rl, ol);
            oh = add_bf16x2_rn(rh, oh);
          }
          *(reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t) = vlo ? ol : 0u;
          *(reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t) = vhi ? oh : 0u;
        }
      }
      // Fence generic reads of sZ before async TMA producer overwrites sZ after eb_x.
      fence_proxy_async();
      pt_v6_named_bar_sync(1, 256);
      // sZ is dead now; release producer to prefetch TMA_X(t_idx+1) during st.global(sX -> z_out).
      if (ltid == 0) pt_v5_bar_arrive(smem_u32(eb_x));
      if constexpr (!HAS_U_NEXT) {
        if (cwg == 0 && ltid == 0 && mt + gridDim.x >= n_tiles) l2_pdl::pdl_launch_dependents();
      }
      #pragma unroll 1
      for (int idx = cwg * 128 + ltid; idx < BM * 16; idx += 256) {
        const int r = idx >> 4, c8 = idx & 15;
        const uint32_t rg = rb + static_cast<uint32_t>(r);
        if (rg >= T) continue;
        uint4 ov = (c8 < 8) ? sX[swz64(r, c8)] : sX[1024 + swz64(r, c8 - 8)];
        if constexpr (HAS_U_NEXT) {
          if (is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8)) {
            const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_next + static_cast<size_t>(rg) * kCz + c8 * 8));
            ov.x = add_bf16x2_rn(ov.x, uv.x);
            ov.y = add_bf16x2_rn(ov.y, uv.y);
            ov.z = add_bf16x2_rn(ov.z, uv.z);
            ov.w = add_bf16x2_rn(ov.w, uv.w);
          } else {
            ov = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        *reinterpret_cast<uint4*>(z_out + static_cast<size_t>(rg) * kCz + c8 * 8) = ov;
      }
      if constexpr (HAS_U_NEXT) {
        if (cwg == 0 && ltid == 0 && mt + gridDim.x >= n_tiles) l2_pdl::pdl_launch_dependents();
      }
      pt_v6_named_bar_sync(1, 256);
    }
  }
}

// 3. bwd_v6: 132 CTAs, 3-WG WS, pinned W1 (128K), W2 2x16K TMA, dbl-buf sDY (64K TMA),
//    split-half m64n64 adh0/adh1 ping-pong (ZERO-BUBBLE mask unpack + GEMM1 || GEMM2),
//    4-lane reg LN bwd (zero sDX SMEM, zero dz_out double-read), race-free 2D TMA store for !ADD_DZ.
template <bool ADD_RES, bool ADD_DZ, bool USE_TMA_STORE>
__global__ void __launch_bounds__(384) pair_trans_sm90a_bwd_v6_kernel(
    const __grid_constant__ CUtensorMap tma_w1,
    const __grid_constant__ CUtensorMap tma_w2,
    const __grid_constant__ CUtensorMap tma_dy,
    const __grid_constant__ CUtensorMap tma_di,
    const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* dz_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    int64_t T_in,
    PtFastDiv fdL,
    float eps) {
  constexpr int BM = 128;
  extern __shared__ __align__(1024) uint4 smem_raw[];
  uint4* sW1 = smem_raw;        // 128 KiB
  uint4* sW2 = sW1 + 8192;      // 32 KiB (2 x 16 KiB)
  uint4* sDY = sW2 + 2048;      // 64 KiB (2 x 32 KiB)
  uint64_t* bars = reinterpret_cast<uint64_t*>(sDY + 4096);
  uint64_t* fb_w1 = bars;
  uint64_t* fb_x = bars + 1;
  uint64_t* eb_x = bars + 3;
  uint64_t* fb_w2 = bars + 5;
  uint64_t* eb_w2 = bars + 7;
  const uint32_t T = static_cast<uint32_t>(T_in);
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const uint32_t n_tiles = (T + BM - 1u) / BM;

  if (tid == 0) {
    pt_v5_prefetch_map(&tma_w1);
    pt_v5_prefetch_map(&tma_w2);
    pt_v5_prefetch_map(&tma_dy);
    if constexpr (USE_TMA_STORE) pt_v5_prefetch_map(&tma_di);
    pt_v5_bar_init(fb_w1, 1u);
    pt_v5_bar_init(&fb_x[0], 1u); pt_v5_bar_init(&fb_x[1], 1u);
    pt_v5_bar_init(&eb_x[0], 2u); pt_v5_bar_init(&eb_x[1], 2u);
    pt_v5_bar_init(&fb_w2[0], 1u); pt_v5_bar_init(&fb_w2[1], 1u);
    pt_v5_bar_init(&eb_w2[0], 2u); pt_v5_bar_init(&eb_w2[1], 2u);
    pt_v5_bar_init_fence();
    pt_v5_bar_expect_tx(smem_u32(fb_w1), 128u * 1024u);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      pt_v5_tma_load_2d(&tma_w1, smem_u32(sW1 + p * 1024), smem_u32(fb_w1), p * 64, 0);
    }
  }
  __syncthreads();
  // Immutable W1 preloaded above; wait strictly before activation reads.
  l2_pdl::pdl_wait();

  if (wg == 0) {
    pt_v6_reg_dec<24>();
    if (ltid == 0) {
      uint32_t px[2] = {0u, 0u}, pw[2] = {0u, 0u}, t_idx = 0u;
      for (uint32_t mt = blockIdx.x; mt < n_tiles; mt += gridDim.x, ++t_idx) {
        const uint32_t xb = t_idx & 1u;
        const int r0 = static_cast<int>(mt * BM);
        if (t_idx >= 2u) { pt_v5_bar_wait(smem_u32(&eb_x[xb]), px[xb]); px[xb] ^= 1u; }
        pt_v5_bar_expect_tx(smem_u32(&fb_x[xb]), 32u * 1024u);
        uint4* sDYt = sDY + xb * 2048;
        pt_v5_tma_load_2d(&tma_dy, smem_u32(sDYt), smem_u32(&fb_x[xb]), 0, r0);
        pt_v5_tma_load_2d(&tma_dy, smem_u32(sDYt + 1024), smem_u32(&fb_x[xb]), 64, r0);
        #pragma unroll 1
        for (int hs = 0; hs < 8; ++hs) {
          const uint32_t gs = t_idx * 8u + static_cast<uint32_t>(hs);
          const uint32_t ws = gs & 1u;
          if (gs >= 2u) { pt_v5_bar_wait(smem_u32(&eb_w2[ws]), pw[ws]); pw[ws] ^= 1u; }
          pt_v5_bar_expect_tx(smem_u32(&fb_w2[ws]), 16u * 1024u);
          pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + ws * 1024), smem_u32(&fb_w2[ws]), 0, hs * 64);
          pt_v5_tma_load_2d(&tma_w2, smem_u32(sW2 + ws * 1024 + 512), smem_u32(&fb_w2[ws]), 64, hs * 64);
        }
      }
    }
  } else {
    pt_v6_reg_inc<240>();
    const int cwg = wg - 1, w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
    const int rlo_l = cwg * 64 + w_in * 16 + g, rhi_l = rlo_l + 8;
    pt_v5_bar_wait(smem_u32(fb_w1), 0u);
    uint32_t fx[2] = {0u, 0u}, fw[2] = {0u, 0u}, t_idx = 0u;
    for (uint32_t mt = blockIdx.x; mt < n_tiles; mt += gridDim.x, ++t_idx) {
      const uint32_t xb = t_idx & 1u;
      pt_v5_bar_wait(smem_u32(&fb_x[xb]), fx[xb]);
      fx[xb] ^= 1u;
      uint4* sDY0 = sDY + xb * 2048;
      uint4* sDY1 = sDY0 + 1024;
      const uint32_t rlo = mt * BM + static_cast<uint32_t>(rlo_l);
      const uint32_t rhi = mt * BM + static_cast<uint32_t>(rhi_l);
      const bool vlo = is_pair_row_live_fd(static_cast<int64_t>(rlo), T_in, fdL, seq_mask_u8);
      const bool vhi = is_pair_row_live_fd(static_cast<int64_t>(rhi), T_in, fdL, seq_mask_u8);
      if (seq_mask_u8 != nullptr || mt * BM + BM > T) {
        if (!vlo || !vhi) {
          #pragma unroll
          for (int p = 0; p < 2; ++p) {
            uint4* sp = p ? sDY1 : sDY0;
            if (!vlo) { sp[swz64(rlo_l, t)] = make_uint4(0u, 0u, 0u, 0u); sp[swz64(rlo_l, t + 4)] = make_uint4(0u, 0u, 0u, 0u); }
            if (!vhi) { sp[swz64(rhi_l, t)] = make_uint4(0u, 0u, 0u, 0u); sp[swz64(rhi_l, t + 4)] = make_uint4(0u, 0u, 0u, 0u); }
          }
        }
        fence_proxy_async();
      }
      pt_v6_named_bar_sync(1, 256);
      const uint32_t dy0b = smem_u32(sDY0 + cwg * 512);
      const uint32_t dy1b = smem_u32(sDY1 + cwg * 512);
      float ad[64];
      #pragma unroll
      for (int i = 0; i < 64; ++i) ad[i] = 0.0f;
      float adh0[32], adh1[32];
      uint32_t dha[4][4];
      auto issue_g1 = [&](float (&adh)[32], int hs) {
        const uint32_t ws = hs & 1u;
        pt_v5_bar_wait(smem_u32(&fb_w2[ws]), fw[ws]); fw[ws] ^= 1u;
        const uint32_t w20 = smem_u32(sW2 + ws * 1024), w21 = w20 + 8192u;
        wgmma_fence();
        pt_v5_wgmma_m64n64k16_ss_init<0, 0>(adh, make_wgmma_desc(dy0b + 0u, 16u, 1024u), make_wgmma_desc(w20 + 0u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 32u, 16u, 1024u), make_wgmma_desc(w20 + 32u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 64u, 16u, 1024u), make_wgmma_desc(w20 + 64u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy0b + 96u, 16u, 1024u), make_wgmma_desc(w20 + 96u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 0u, 16u, 1024u), make_wgmma_desc(w21 + 0u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 32u, 16u, 1024u), make_wgmma_desc(w21 + 32u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 64u, 16u, 1024u), make_wgmma_desc(w21 + 64u, 16u, 1024u));
        wgmma_m64n64k16_ss_c<0, 0, 1>(adh, make_wgmma_desc(dy1b + 96u, 16u, 1024u), make_wgmma_desc(w21 + 96u, 16u, 1024u));
        wgmma_commit();
      };
      auto unpack_g2 = [&](const float (&adh)[32], int hs, uint2 ml2, uint2 mh2) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          const uint32_t ml = half ? ml2.y : ml2.x;
          const uint32_t mh = half ? mh2.y : mh2.x;
          #pragma unroll
          for (int kt0 = 0; kt0 < 2; ++kt0) {
            const int j0 = half * 4 + kt0 * 2, j1 = j0 + 1;
            const int sh0 = kt0 * 16 + 2 * t, sh1 = sh0 + 8;
            const uint32_t kl0 = (((ml >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
            const uint32_t kh0 = (((mh >> sh0) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh0 + 1)) & 1u) ? 0xffff0000u : 0u);
            const uint32_t kl1 = (((ml >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
            const uint32_t kh1 = (((mh >> sh1) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh1 + 1)) & 1u) ? 0xffff0000u : 0u);
            dha[half * 2 + kt0][0] = pack_bf16x2(adh[j0 * 4], adh[j0 * 4 + 1]) & kl0;
            dha[half * 2 + kt0][1] = pack_bf16x2(adh[j0 * 4 + 2], adh[j0 * 4 + 3]) & kh0;
            dha[half * 2 + kt0][2] = pack_bf16x2(adh[j1 * 4], adh[j1 * 4 + 1]) & kl1;
            dha[half * 2 + kt0][3] = pack_bf16x2(adh[j1 * 4 + 2], adh[j1 * 4 + 3]) & kh1;
          }
        }
        const uint32_t w10 = smem_u32(sW1 + hs * 1024);
        wgmma_fence();
        wgmma_m64n128k16_rs_c<0, 1>(ad, dha[0], make_wgmma_desc(w10 + 0u, 16u, 1024u));
        wgmma_m64n128k16_rs_c<0, 1>(ad, dha[1], make_wgmma_desc(w10 + 32u, 16u, 1024u));
        wgmma_m64n128k16_rs_c<0, 1>(ad, dha[2], make_wgmma_desc(w10 + 64u, 16u, 1024u));
        wgmma_m64n128k16_rs_c<0, 1>(ad, dha[3], make_wgmma_desc(w10 + 96u, 16u, 1024u));
        wgmma_commit();
      };

      uint4 ml04 = vlo ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + 0)) : make_uint4(0u, 0u, 0u, 0u);
      uint4 mh04 = vhi ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + 0)) : make_uint4(0u, 0u, 0u, 0u);
      issue_g1(adh0, 0); issue_g1(adh1, 1);
      wgmma_wait<1>(); if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_w2[0]));
      unpack_g2(adh0, 0, make_uint2(ml04.x, ml04.y), make_uint2(mh04.x, mh04.y));
      issue_g1(adh0, 2);
      wgmma_wait<2>(); if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_w2[1]));
      unpack_g2(adh1, 1, make_uint2(ml04.z, ml04.w), make_uint2(mh04.z, mh04.w));
      ml04 = vlo ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + 4)) : make_uint4(0u, 0u, 0u, 0u);
      mh04 = vhi ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + 4)) : make_uint4(0u, 0u, 0u, 0u);
      issue_g1(adh1, 3);
      wgmma_wait<2>(); if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_w2[0]));
      unpack_g2(adh0, 2, make_uint2(ml04.x, ml04.y), make_uint2(mh04.x, mh04.y));
      issue_g1(adh0, 4);
      wgmma_wait<2>(); if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_w2[1]));
      unpack_g2(adh1, 3, make_uint2(ml04.z, ml04.w), make_uint2(mh04.z, mh04.w));
      ml04 = vlo ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + 8)) : make_uint4(0u, 0u, 0u, 0u);
      mh04 = vhi ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + 8)) : make_uint4(0u, 0u, 0u, 0u);
      issue_g1(adh1, 5);
      wgmma_wait<2>(); if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_w2[0]));
      unpack_g2(adh0, 4, make_uint2(ml04.x, ml04.y), make_uint2(mh04.x, mh04.y));
      issue_g1(adh0, 6);
      wgmma_wait<2>(); if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_w2[1]));
      unpack_g2(adh1, 5, make_uint2(ml04.z, ml04.w), make_uint2(mh04.z, mh04.w));
      ml04 = vlo ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + static_cast<size_t>(rlo) * kMaskWords + 12)) : make_uint4(0u, 0u, 0u, 0u);
      mh04 = vhi ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + static_cast<size_t>(rhi) * kMaskWords + 12)) : make_uint4(0u, 0u, 0u, 0u);
      issue_g1(adh1, 7);
      wgmma_wait<2>(); if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_w2[0]));
      unpack_g2(adh0, 6, make_uint2(ml04.x, ml04.y), make_uint2(mh04.x, mh04.y));
      wgmma_wait<1>(); if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_w2[1]));
      unpack_g2(adh1, 7, make_uint2(ml04.z, ml04.w), make_uint2(mh04.z, mh04.w));
      wgmma_wait<0>();
      pt_v6_named_bar_sync(1, 256);

      float xfl[32], xfh[32], gsl[32], gsh[32];
      float suml = 0.0f, sumh = 0.0f;
      #pragma unroll
      for (int p = 0; p < 2; ++p)
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int c = p * 64 + j * 8 + 2 * t;
          const uint32_t xl = vlo ? *reinterpret_cast<const uint32_t*>(z_in + static_cast<size_t>(rlo) * kCz + c) : 0u;
          const uint32_t xh = vhi ? *reinterpret_cast<const uint32_t*>(z_in + static_cast<size_t>(rhi) * kCz + c) : 0u;
          const float s0 = __ldg(ln_scale + c), s1 = __ldg(ln_scale + c + 1);
          const int bi = p * 32 + j * 4, ei = p * 16 + j * 2;
          xfl[ei] = bf16_lo(xl); xfl[ei + 1] = bf16_hi(xl);
          xfh[ei] = bf16_lo(xh); xfh[ei + 1] = bf16_hi(xh);
          suml += xfl[ei] + xfl[ei + 1];
          sumh += xfh[ei] + xfh[ei + 1];
          const uint32_t dl = pack_bf16x2(ad[bi], ad[bi + 1]);
          const uint32_t dh = pack_bf16x2(ad[bi + 2], ad[bi + 3]);
          gsl[ei] = bf16_lo(dl) * s0; gsl[ei + 1] = bf16_hi(dl) * s1;
          gsh[ei] = bf16_lo(dh) * s0; gsh[ei + 1] = bf16_hi(dh) * s1;
        }
      suml += __shfl_xor_sync(0xffffffffu, suml, 1); suml += __shfl_xor_sync(0xffffffffu, suml, 2);
      sumh += __shfl_xor_sync(0xffffffffu, sumh, 1); sumh += __shfl_xor_sync(0xffffffffu, sumh, 2);
      const float ml = suml * kInvCz, mh = sumh * kInvCz;
      float vl = 0.0f, vh = 0.0f;
      #pragma unroll
      for (int e = 0; e < 32; ++e) { xfl[e] -= ml; vl += xfl[e] * xfl[e]; xfh[e] -= mh; vh += xfh[e] * xfh[e]; }
      vl += __shfl_xor_sync(0xffffffffu, vl, 1); vl += __shfl_xor_sync(0xffffffffu, vl, 2);
      vh += __shfl_xor_sync(0xffffffffu, vh, 1); vh += __shfl_xor_sync(0xffffffffu, vh, 2);
      const float rl = rsqrtf(vl * kInvCz + eps), rh = rsqrtf(vh * kInvCz + eps);
      float c1l = 0.0f, c2l = 0.0f, c1h = 0.0f, c2h = 0.0f;
      #pragma unroll
      for (int e = 0; e < 32; ++e) {
        const float xhl = xfl[e] * rl, xhh = xfh[e] * rh;
        xfl[e] = xhl; xfh[e] = xhh;
        c1l += gsl[e]; c2l += gsl[e] * xhl;
        c1h += gsh[e]; c2h += gsh[e] * xhh;
      }
      c1l += __shfl_xor_sync(0xffffffffu, c1l, 1); c1l += __shfl_xor_sync(0xffffffffu, c1l, 2);
      c2l += __shfl_xor_sync(0xffffffffu, c2l, 1); c2l += __shfl_xor_sync(0xffffffffu, c2l, 2);
      c1h += __shfl_xor_sync(0xffffffffu, c1h, 1); c1h += __shfl_xor_sync(0xffffffffu, c1h, 2);
      c2h += __shfl_xor_sync(0xffffffffu, c2h, 1); c2h += __shfl_xor_sync(0xffffffffu, c2h, 2);
      c1l *= kInvCz; c2l *= kInvCz; c1h *= kInvCz; c2h *= kInvCz;
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint4* sp = p ? sDY1 : sDY0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int ei = p * 16 + j * 2;
          uint32_t ol = pack_bf16x2(rl * (gsl[ei] - c1l - xfl[ei] * c2l), rl * (gsl[ei + 1] - c1l - xfl[ei + 1] * c2l));
          uint32_t oh = pack_bf16x2(rh * (gsh[ei] - c1h - xfh[ei] * c2h), rh * (gsh[ei + 1] - c1h - xfh[ei + 1] * c2h));
          uint32_t* p_lo = reinterpret_cast<uint32_t*>(&sp[swz64(rlo_l, j)]) + t;
          uint32_t* p_hi = reinterpret_cast<uint32_t*>(&sp[swz64(rhi_l, j)]) + t;
          if constexpr (ADD_RES) {
            ol = add_bf16x2_rn(*p_lo, ol);
            oh = add_bf16x2_rn(*p_hi, oh);
          }
          *p_lo = vlo ? ol : 0u;
          *p_hi = vhi ? oh : 0u;
        }
      }
      if constexpr (USE_TMA_STORE) {
        fence_proxy_async();
        pt_v6_named_bar_sync(1, 256);
        if (cwg == 0 && ltid == 0) {
          const int rb_i = static_cast<int>(mt * BM);
          pt_v6_tma_store_2d(&tma_di, smem_u32(sDY0), 0, rb_i);
          pt_v6_tma_store_2d(&tma_di, smem_u32(sDY1), 64, rb_i);
          pt_v6_tma_store_commit();
          // Race-free double-buffer release: wait<1> guarantees previous sDY[xb^1] store has finished reading.
          if (t_idx >= 1u) pt_v6_tma_store_wait_read<1>();
          if (mt + gridDim.x >= n_tiles) l2_pdl::pdl_launch_dependents();
        }
        if (t_idx >= 1u) {
          pt_v6_named_bar_sync(1, 256);
          if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_x[xb ^ 1u]));
        }
      } else {
        pt_v6_named_bar_sync(1, 256);
        const uint32_t rb_u = mt * BM;
        #pragma unroll 1
        for (int idx = cwg * 128 + ltid; idx < BM * 16; idx += 256) {
          const int r = idx >> 4, c8 = idx & 15;
          const uint32_t rg = rb_u + static_cast<uint32_t>(r);
          if (rg >= T) continue;
          uint4 out4 = (c8 < 8) ? sDY0[swz64(r, c8)] : sDY1[swz64(r, c8 - 8)];
          if constexpr (ADD_DZ) {
            if (is_pair_row_live_fd(static_cast<int64_t>(rg), T_in, fdL, seq_mask_u8)) {
              const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8 * 8);
              out4.x = add_bf16x2_rn(pv.x, out4.x);
              out4.y = add_bf16x2_rn(pv.y, out4.y);
              out4.z = add_bf16x2_rn(pv.z, out4.z);
              out4.w = add_bf16x2_rn(pv.w, out4.w);
            } else {
              out4 = make_uint4(0u, 0u, 0u, 0u);
            }
          }
          *reinterpret_cast<uint4*>(dz_in + static_cast<size_t>(rg) * kCz + c8 * 8) = out4;
        }
        if (cwg == 0 && ltid == 0 && mt + gridDim.x >= n_tiles) l2_pdl::pdl_launch_dependents();
        // Fence generic writes/reads on sDY before async TMA producer overwrites sDY[xb] after eb_x[xb].
        fence_proxy_async();
        pt_v6_named_bar_sync(1, 256);
        if (ltid == 0) pt_v5_bar_arrive(smem_u32(&eb_x[xb]));
      }
    }
    if constexpr (USE_TMA_STORE) {
      if (cwg == 0 && ltid == 0) pt_v6_tma_store_wait_read<0>();
    }
  }
}

#else  // !(__CUDA_ARCH__ >= 900) W14-9 stubs

__global__ void pair_trans_sm90a_r1f_v6_kernel(
    const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap,
    uint32_t* __restrict__, float* __restrict__, const uint8_t* __restrict__,
    const float* __restrict__, const float* __restrict__, const float* __restrict__,
    int64_t, PtFastDiv, float) {
  __trap();
}

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool HAS_U_NEXT = false>
__global__ void pair_trans_sm90a_fwd_v6_kernel(
    const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap,
    const __grid_constant__ CUtensorMap, __nv_bfloat16* __restrict__,
    uint32_t* __restrict__, float* __restrict__, const float* __restrict__,
    const uint8_t* __restrict__, const float* __restrict__, const float* __restrict__,
    const float* __restrict__, const float* __restrict__, int64_t, PtFastDiv, float,
    const __nv_bfloat16* __restrict__ = nullptr, uint32_t = 0xffffffffu) {
  __trap();
}

template <bool ADD_RES, bool ADD_DZ, bool USE_TMA_STORE>
__global__ void pair_trans_sm90a_bwd_v6_kernel(
    const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap,
    const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap,
    const __nv_bfloat16* __restrict__, __nv_bfloat16*,
    const uint32_t* __restrict__, const uint8_t* __restrict__,
    const float* __restrict__, int64_t, PtFastDiv, float) {
  __trap();
}

#endif  // W14-9 (__CUDA_ARCH__ >= 900)

inline bool pt_v6_enabled_cached() noexcept {
  static const bool en = []() {
    const char* s = ariax_formers::afm_getenv("AFM_SM90_PT_V6", "TC2_TRUNK_SM90_PT_V6");
    if (s == nullptr || s[0] == '\0') return true;
    if (s[0] == '0' && s[1] == '\0') return false;
    return true;
  }();
  return en;
}

inline bool pt_v5_enabled_cached() noexcept {
  static const bool en = []() {
    const char* s = std::getenv("TC2_TRUNK_SM90_PT_V5");
    if (s == nullptr || s[0] == '\0') return true;
    if (s[0] == '0' && s[1] == '\0') return false;
    return true;
  }();
  return en;
}

inline PFN_cuTensorMapEncodeTiled_v12000 pt_v5_tma_encoder() noexcept {
  static const auto fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    const cudaError_t st = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qr);
#else
    const cudaError_t st = cudaGetDriverEntryPoint(
        "cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
#endif
    return (st == cudaSuccess && p != nullptr)
               ? reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p)
               : nullptr;
  }();
  return fn;
}

inline bool pt_v5_encode_tma_2d(
    CUtensorMap* out, const void* ptr, uint64_t d0, uint64_t d1,
    uint64_t str1_bytes, uint32_t b0, uint32_t b1, int dev = -1) noexcept {
  if (!out || !ptr || (reinterpret_cast<uintptr_t>(ptr) & 15ULL) != 0ULL) return false;
  if (dev < 0) {
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
  }
  struct alignas(64) CacheEntry {
    const void* ptr;
    uint64_t d0, d1, str1_bytes;
    uint32_t b0, b1;
    int dev;
    alignas(64) CUtensorMap map;
  };
  constexpr size_t kCap = 256u;
  constexpr size_t kMask = kCap - 1u;
  static thread_local CacheEntry cache[kCap]{};
  const uintptr_t px = reinterpret_cast<uintptr_t>(ptr);
  const size_t idx =
      ((px >> 8) ^ (px >> 16) ^ (d0 << 2) ^ (static_cast<size_t>(static_cast<uint32_t>(dev)) << 5)) & kMask;
  CacheEntry& e = cache[idx];
  if (__builtin_expect(e.ptr == ptr && e.d0 == d0 && e.d1 == d1 &&
                           e.str1_bytes == str1_bytes && e.b0 == b0 && e.b1 == b1 &&
                           e.dev == dev, 1)) {
    *out = e.map;
    return true;
  }
  auto fn = pt_v5_tma_encoder();
  if (!fn) return false;
  alignas(64) CUtensorMap m{};
  uint64_t gdim[2] = {d0, d1};
  uint64_t gstr[1] = {str1_bytes};
  uint32_t bdim[2] = {b0, b1};
  uint32_t est[2] = {1u, 1u};
  if (fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(ptr),
         gdim, gstr, bdim, est, CU_TENSOR_MAP_INTERLEAVE_NONE,
         CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
    return false;
  }
  e.ptr = ptr;
  e.d0 = d0;
  e.d1 = d1;
  e.str1_bytes = str1_bytes;
  e.b0 = b0;
  e.b1 = b1;
  e.dev = dev;
  e.map = m;
  *out = m;
  return true;
}

inline bool pt_v5_encode_w1(CUtensorMap* out, const __nv_bfloat16* w1, int dev = -1) noexcept {
  return pt_v5_encode_tma_2d(out, w1, 512ULL, 128ULL, 1024ULL, 64u, 128u, dev);
}

inline bool pt_v5_encode_w2(CUtensorMap* out, const __nv_bfloat16* w2, int dev = -1) noexcept {
  return pt_v5_encode_tma_2d(out, w2, 128ULL, 512ULL, 256ULL, 64u, 64u, dev);
}

// Separate 64-entry cache for activation tensors so W1/W2 descriptors stay hot.
inline bool pt_v6_encode_act(CUtensorMap* out, const void* ptr, uint64_t T, int dev = -1) noexcept {
  if (!out || !ptr || T < 128ULL || (reinterpret_cast<uintptr_t>(ptr) & 15ULL) != 0ULL) return false;
  if (dev < 0) {
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
  }
  struct alignas(64) ActCacheEntry {
    const void* ptr;
    uint64_t T;
    int dev;
    alignas(64) CUtensorMap map;
  };
  constexpr size_t kCap = 64u;
  constexpr size_t kMask = kCap - 1u;
  static thread_local ActCacheEntry cache[kCap]{};
  const uintptr_t px = reinterpret_cast<uintptr_t>(ptr);
  const size_t idx = ((px >> 8) ^ (px >> 18) ^ (static_cast<size_t>(T) << 1) ^ (static_cast<size_t>(static_cast<uint32_t>(dev)) << 3)) & kMask;
  ActCacheEntry& e = cache[idx];
  if (__builtin_expect(e.ptr == ptr && e.T == T && e.dev == dev, 1)) {
    *out = e.map;
    return true;
  }
  auto fn = pt_v5_tma_encoder();
  if (!fn) return false;
  alignas(64) CUtensorMap m{};
  uint64_t gdim[2] = {128ULL, T};
  uint64_t gstr[1] = {256ULL};
  uint32_t bdim[2] = {64u, 128u};
  uint32_t est[2] = {1u, 1u};
  if (fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(ptr),
         gdim, gstr, bdim, est, CU_TENSOR_MAP_INTERLEAVE_NONE,
         CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
    return false;
  }
  e.ptr = ptr;
  e.T = T;
  e.dev = dev;
  e.map = m;
  *out = m;
  return true;
}

inline unsigned pt_v6_grid_ctas(int64_t T, int n_sms) noexcept {
  const int64_t n_tiles = (T + 127LL) / 128LL;
  const int64_t sms = (n_sms > 0 && n_sms <= 512) ? static_cast<int64_t>(n_sms) : 132LL;
  const int64_t nc = (n_tiles < sms) ? ((n_tiles > 0) ? n_tiles : 1LL) : sms;
  return static_cast<unsigned>(nc);
}

inline int cached_sm_count_sm90(int dev) {
  static std::atomic<int> sm_cache[16];
  if (dev < 0 || dev >= 16) return 132;
  int v = sm_cache[dev].load(std::memory_order_acquire);
  if (v > 0) return v;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.multiProcessorCount <= 0) return 132;
  sm_cache[dev].store(prop.multiProcessorCount, std::memory_order_release);
  return prop.multiProcessorCount;
}

inline bool ranges_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return (pa < pb + b_bytes) && (pb < pa + a_bytes);
}

inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}

inline bool span_valid(const void* p, uint64_t bytes) noexcept {
  if (!p) return false;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  return bytes <= UINTPTR_MAX - addr;
}

template <typename ViewT>
inline bool validate_pair_view(const ViewT& v, uint64_t T) noexcept {
  const uint64_t z_bytes = T * static_cast<uint64_t>(kCz) * 2ULL;
  return v.ptr != nullptr && v.dtype == TC2_DTYPE_BF16 &&
         v.rows == T && v.cols == static_cast<uint64_t>(kCz) &&
         v.ld == static_cast<uint64_t>(kCz) && ptr_aligned(v.ptr, 16ULL) &&
         span_valid(v.ptr, z_bytes);
}

inline Tc2Status validate_tape_slice(
    const Tc2ExecContext* ctx, const Tc2TapeSlice& s,
    uint64_t req_bytes, uint64_t align, void** out_ptr) noexcept {
  *out_ptr = nullptr;
  if (s.bytes == 0) return TC2_OK;
  if (!ctx->tape_base) return TC2_ERR_INVALID_ARG;
  if ((s.offset & (align - 1ULL)) != 0ULL) return TC2_ERR_INVALID_ARG;
  if (s.offset > ctx->tape_bytes) return TC2_ERR_INVALID_ARG;
  if (s.bytes < req_bytes || s.bytes > ctx->tape_bytes - s.offset) return TC2_ERR_INVALID_ARG;
  const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->tape_base);
  if (s.offset > UINTPTR_MAX - base || s.bytes > UINTPTR_MAX - (base + s.offset)) {
    return TC2_ERR_OVERFLOW;
  }
  void* p = static_cast<uint8_t*>(ctx->tape_base) + s.offset;
  if (!ptr_aligned(p, align)) return TC2_ERR_INVALID_ARG;
  *out_ptr = p;
  return TC2_OK;
}

template <typename KernelFn>
inline Tc2Status ensure_smem_attr(
    KernelFn fn, int dev, size_t smem_bytes, cudaStream_t stream, bool allow_set_in_warmup = false) {
  constexpr int kCacheCap = 1024;
  struct Entry { const void* fn; int dev; size_t bytes; };
  static std::mutex mu;
  static Entry cache[kCacheCap];
  static std::atomic<int> count{0};
  if (smem_bytes > static_cast<size_t>(0x7fffffffu)) return TC2_ERR_INVALID_ARG;
  const void* key = reinterpret_cast<const void*>(fn);
  const int n_cur = count.load(std::memory_order_acquire);
  for (int i = 0; i < n_cur; ++i) {
    if (cache[i].fn == key && cache[i].dev == dev && cache[i].bytes >= smem_bytes) return TC2_OK;
  }
  if (!allow_set_in_warmup) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
      return TC2_ERR_CAPTURE_UNSAFE;
    }
  }
  std::lock_guard<std::mutex> lock(mu);
  const int n_locked = count.load(std::memory_order_relaxed);
  for (int i = 0; i < n_locked; ++i) {
    if (cache[i].fn == key && cache[i].dev == dev && cache[i].bytes >= smem_bytes) return TC2_OK;
  }
  if (n_locked >= kCacheCap) return TC2_ERR_OOM;
  cudaError_t err = cudaFuncSetAttribute(
      fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
  if (err != cudaSuccess) return TC2_ERR_CUDA;
  cache[n_locked] = {key, dev, smem_bytes};
  count.store(n_locked + 1, std::memory_order_release);
  return TC2_OK;
}

inline Tc2Status warmup_sm90a_kernels(int dev) {
  constexpr size_t smem_128 = 80u * 1024u;
  constexpr size_t smem_64 = 64u * 1024u;
  constexpr size_t smem_96 = 96u * 1024u;
  Tc2Status s = TC2_OK;
#define WARM_F(SM, AR, WS, HP) \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_kernel<SM, AR, WS, HP>, dev, smem_128, nullptr, true); \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_bm64_kernel<SM, AR, WS, HP>, dev, smem_64, nullptr, true); \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_bm128_bh64_kernel<SM, AR, WS, HP>, dev, smem_96, nullptr, true)
#define WARM_B(AR, AD) \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_kernel<AR, AD>, dev, smem_128, nullptr, true); \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_bm64_kernel<AR, AD>, dev, smem_64, nullptr, true); \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_bm128_bh64_kernel<AR, AD>, dev, smem_96, nullptr, true)
  WARM_F(false, false, false, false); WARM_F(false, true, false, false);
  WARM_F(true,  false, false, false); WARM_F(true,  true, false, false);
  WARM_F(false, false, true,  false); WARM_F(false, true, true,  false);
  WARM_F(true,  false, true,  false); WARM_F(true,  true, true,  false);
  WARM_F(false, false, false, true);  WARM_F(false, true, false, true);
  WARM_F(true,  false, false, true);  WARM_F(true,  true, false, true);
  WARM_F(false, false, true,  true);  WARM_F(false, true, true,  true);
  WARM_F(true,  false, true,  true);  WARM_F(true,  true, true,  true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_kernel<true, false, true, false, true>, dev, smem_128, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_bm64_kernel<true, false, true, false, true>, dev, smem_64, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_bm128_bh64_kernel<true, false, true, false, true>, dev, smem_96, nullptr, true);
  WARM_B(false, false); WARM_B(false, true);
  WARM_B(true,  false); WARM_B(true,  true);
  // Warm up W4-6 Hopper v3 zero-spill kernels (cfg=0/4/5/6)
  constexpr size_t sm_r1_5wg = 208u * 1024u;
  constexpr size_t sm_r1_coop = 192u * 1024u;
  constexpr size_t sm_r1_128_128_c = 104u * 1024u;
  constexpr size_t sm_v2_64 = 96u * 1024u;
  constexpr size_t sm_v2_128 = 112u * 1024u;
  constexpr size_t sm_n128 = 96u * 1024u;
  (void)cached_sm_count_sm90(dev);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_r1f_5wg_n128_kernel, dev, sm_r1_5wg, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_r1f_coop_n128_kernel, dev, sm_r1_coop, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_r1f_v2_kernel<2, 128, 1, true, 2>, dev, sm_r1_128_128_c, nullptr, true);
  constexpr size_t sm_r1_v5 = 208u * 1024u + 128u;
  constexpr size_t sm_v5_96 = 96u * 1024u + 128u;
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_r1f_v5_4wg_kernel, dev, sm_r1_v5, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_r1f_v5_5wg_kernel, dev, sm_r1_v5, nullptr, true);
#define WARM_V2_F(SM, AR, WS, HP) \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_n128_kernel<SM, AR, WS, HP>, dev, sm_n128, nullptr, true); \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v2_kernel<SM, AR, WS, HP, 1, 2>, dev, sm_v2_64, nullptr, true); \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v2_kernel<SM, AR, WS, HP, 2, 1>, dev, sm_v2_128, nullptr, true); \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v4_kernel<SM, AR, WS, HP>, dev, sm_v2_128, nullptr, true); \
  if constexpr (!SM) { \
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v5_n128_kernel<SM, AR, WS, HP>, dev, sm_v5_96, nullptr, true); \
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v5_kernel<SM, AR, WS, HP>, dev, sm_v5_96, nullptr, true); \
  }
  WARM_V2_F(false, false, false, false); WARM_V2_F(false, true, false, false);
  WARM_V2_F(true,  false, false, false); WARM_V2_F(true,  true, false, false);
  WARM_V2_F(false, false, true,  false); WARM_V2_F(false, true, true,  false);
  WARM_V2_F(true,  false, true,  false); WARM_V2_F(true,  true, true,  false);
  WARM_V2_F(false, false, false, true);  WARM_V2_F(false, true, false, true);
  WARM_V2_F(true,  false, false, true);  WARM_V2_F(true,  true, false, true);
  WARM_V2_F(false, false, true,  true);  WARM_V2_F(false, true, true,  true);
  WARM_V2_F(true,  false, true,  true);  WARM_V2_F(true,  true, true,  true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_n128_kernel<false, true, false, false, true>, dev, sm_n128, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_n128_kernel<true,  true, true,  false, true>, dev, sm_n128, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_n128_kernel<true,  true, false, false, true>, dev, sm_n128, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v4_kernel<false, true, false, false, true>, dev, sm_v2_128, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v4_kernel<true,  true, true,  false, true>, dev, sm_v2_128, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v4_kernel<true,  true, false, false, true>, dev, sm_v2_128, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v5_n128_kernel<false, true, false, false, true>, dev, sm_v5_96, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v5_kernel<false, true, false, false, true>, dev, sm_v5_96, nullptr, true);
#define WARM_V2_B(AR, AD) \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_n128_kernel<AR, AD>, dev, sm_n128, nullptr, true); \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_v2_kernel<AR, AD, 1, 2>, dev, sm_v2_64, nullptr, true); \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_v2_kernel<AR, AD, 2, 1>, dev, sm_v2_128, nullptr, true); \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_v4_kernel<AR, AD>, dev, sm_v2_128, nullptr, true); \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_v5_n128_kernel<AR, AD>, dev, sm_v5_96, nullptr, true); \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_v5_w3_kernel<AR, AD>, dev, sm_v2_128, nullptr, true)
  WARM_V2_B(false, false); WARM_V2_B(false, true);
  WARM_V2_B(true,  false); WARM_V2_B(true,  true);
  // Warm up W14-9 Hopper v6 persistent 3-WG WS kernels only when enabled (TC2_TRUNK_SM90_PT_V6=0 skips).
  if (pt_v6_enabled_cached()) {
    constexpr size_t sm_v6_r1 = 210u * 1024u;
    constexpr size_t sm_v6_fwd = 226u * 1024u;
    constexpr size_t sm_v6_bwd = 225u * 1024u;
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_r1f_v6_kernel, dev, sm_v6_r1, nullptr, true);
#define WARM_V6_F(SM, AR, WS, HP) \
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v6_kernel<SM, AR, WS, HP>, dev, sm_v6_fwd, nullptr, true)
    WARM_V6_F(false, false, false, false); WARM_V6_F(false, true, false, false);
    WARM_V6_F(true,  false, false, false); WARM_V6_F(true,  true, false, false);
    WARM_V6_F(false, false, true,  false); WARM_V6_F(false, true, true,  false);
    WARM_V6_F(true,  false, true,  false); WARM_V6_F(true,  true, true,  false);
    WARM_V6_F(false, false, false, true);  WARM_V6_F(false, true, false, true);
    WARM_V6_F(true,  false, false, true);  WARM_V6_F(true,  true, false, true);
    WARM_V6_F(false, false, true,  true);  WARM_V6_F(false, true, true,  true);
    WARM_V6_F(true,  false, true,  true);  WARM_V6_F(true,  true, true,  true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v6_kernel<false, true, false, false, true>, dev, sm_v6_fwd, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v6_kernel<true,  true, true,  false, true>, dev, sm_v6_fwd, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_fwd_v6_kernel<true,  true, false, false, true>, dev, sm_v6_fwd, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_v6_kernel<false, false, true>,  dev, sm_v6_bwd, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_v6_kernel<false, true,  false>, dev, sm_v6_bwd, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_v6_kernel<true,  false, true>,  dev, sm_v6_bwd, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_sm90a_bwd_v6_kernel<true,  true,  false>, dev, sm_v6_bwd, nullptr, true);
#undef WARM_V6_F
  }
#undef WARM_V2_F
#undef WARM_V2_B
#undef WARM_F
#undef WARM_B
  return s;
}

}  // namespace

Tc2Status pair_trans_sm90a_fwd_cfg(const Tc2PairTransFwdArgs* args, int tile_cfg) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->ctx->weight_slab_base) {
    return TC2_ERR_INVALID_ARG;
  }
  // Pre-PT input LN stats belong strictly on tape (ln_stats[4]); reject post-PT ln_stats_out.
  if (args->ln_stats_out.valid != 0) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != kCz || args->dims->L == 0 || args->dims->L > 2048u) return TC2_ERR_INVALID_ARG;
  if (args->weights->layout_kind != TC2_WLAYOUT_PAIR_TRANS_BF16 ||
      args->weights->bytes < kPtWeightBytes ||
      (args->weights->offset & 255ULL) != 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t L_u64 = static_cast<uint64_t>(args->dims->L);
  if (L_u64 > UINT64_MAX / L_u64) return TC2_ERR_OVERFLOW;
  const uint64_t T_u64 = L_u64 * L_u64;
  if (T_u64 == 0 || T_u64 > static_cast<uint64_t>(INT64_MAX) ||
      T_u64 > UINT64_MAX / (static_cast<uint64_t>(kCz) * 2ULL) ||
      T_u64 > UINT64_MAX / (static_cast<uint64_t>(kMaskWords) * sizeof(uint32_t))) {
    return TC2_ERR_OVERFLOW;
  }
  if (args->reserved[0] > 1u) return TC2_ERR_INVALID_ARG;
  const bool skip_out = (args->reserved[0] != 0u);
  if (!validate_pair_view(args->z_in, T_u64)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (skip_out) {
    if (args->z_out.ptr != nullptr || args->save_for_bwd == 0 || args->tape == nullptr ||
        args->prev_ln_stats != nullptr) {
      return TC2_ERR_INVALID_ARG;
    }
  } else if (!validate_pair_view(args->z_out, T_u64)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t mask_bytes = T_u64 * kMaskWords * sizeof(uint32_t);
  const uint64_t st_bytes = T_u64 * 2ULL * sizeof(float);
  if (args->masks != nullptr && args->masks->seq_mask_u8 != nullptr) {
    if (args->masks->L != args->dims->L) return TC2_ERR_INVALID_ARG;
    if (!span_valid(args->masks->seq_mask_u8, L_u64)) return TC2_ERR_OVERFLOW;
  }
  if (args->prev_ln_stats != nullptr &&
      (!ptr_aligned(args->prev_ln_stats, 8ULL) || !span_valid(args->prev_ln_stats, st_bytes))) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->add_residual > 1u || args->save_for_bwd > 1u) return TC2_ERR_INVALID_ARG;
  const uintptr_t ws_base = reinterpret_cast<uintptr_t>(args->ctx->weight_slab_base);
  if (args->weights->offset > UINTPTR_MAX - ws_base ||
      kPtWeightBytes > UINTPTR_MAX - (ws_base + args->weights->offset)) {
    return TC2_ERR_OVERFLOW;
  }
  const uint8_t* w_base = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  if (!ptr_aligned(w_base, 16ULL)) return TC2_ERR_INVALID_ARG;

  uint32_t* relu_mask = nullptr;
  float* tape_stats = nullptr;
  if (args->save_for_bwd != 0 && args->tape != nullptr) {
    void* mp = nullptr;
    void* sp = nullptr;
    Tc2Status ts = validate_tape_slice(args->ctx, args->tape->pt_relu_1bit, mask_bytes, TC2_CACHE_ALIGN, &mp);
    if (ts != TC2_OK) return ts;
    ts = validate_tape_slice(args->ctx, args->tape->ln_stats[4], st_bytes, TC2_CACHE_ALIGN, &sp);
    if (ts != TC2_OK) return ts;
    relu_mask = static_cast<uint32_t*>(mp);
    tape_stats = static_cast<float*>(sp);
  }

  if (skip_out && (relu_mask == nullptr || tape_stats == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }

  const uint64_t z_bytes = T_u64 * static_cast<uint64_t>(kCz) * 2ULL;
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  if (ranges_overlap(args->z_out.ptr, z_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(args->z_out.ptr, z_bytes, args->prev_ln_stats, st_bytes) ||
      ranges_overlap(args->z_out.ptr, z_bytes, relu_mask, mask_bytes) ||
      ranges_overlap(args->z_out.ptr, z_bytes, tape_stats, st_bytes) ||
      ranges_overlap(args->z_out.ptr, z_bytes, seq_m, L_u64) ||
      ranges_overlap(args->z_out.ptr, z_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(relu_mask, mask_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, args->prev_ln_stats, st_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, tape_stats, st_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, seq_m, L_u64) ||
      ranges_overlap(relu_mask, mask_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(tape_stats, st_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(tape_stats, st_bytes, args->prev_ln_stats, st_bytes) ||
      ranges_overlap(tape_stats, st_bytes, seq_m, L_u64) ||
      ranges_overlap(tape_stats, st_bytes, w_base, kPtWeightBytes)) {
    return TC2_ERR_INVALID_ARG;
  }

  const int64_t L = static_cast<int64_t>(L_u64);
  const int64_t T = static_cast<int64_t>(T_u64);
  const PtWeightsPtrs w = unpack_pt_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const bool auto_fast = (tile_cfg == 0);
  const int n_sms = cached_sm_count_sm90(dev);
  const int64_t cap2_rows = static_cast<int64_t>(n_sms) * 2LL * 128LL;
  const int64_t full_waves_128 = (T / cap2_rows) * static_cast<int64_t>(n_sms) * 2LL;
  const int64_t rem_after_wave = T - full_waves_128 * 128LL;
  const bool wave3_hybrid = (rem_after_wave > 0 && rem_after_wave <= static_cast<int64_t>(n_sms) * 64LL);
  const int mode = auto_fast ? (wave3_hybrid ? 7 : 4) : tile_cfg;
  if (mode < 1 || mode > 8) return TC2_ERR_INVALID_ARG;
  const bool use_bm64 = (mode == 2);
  const bool use_bh64 = (mode == 3);
  const bool use_v2 = (mode >= 4);
  constexpr size_t smem_128 = 80u * 1024u;
  constexpr size_t smem_64 = 64u * 1024u;
  constexpr size_t smem_96 = 96u * 1024u;
  constexpr size_t sm_n128 = 96u * 1024u;
  constexpr size_t sm_v2_64 = 96u * 1024u;
  constexpr size_t sm_v2_128 = 112u * 1024u;
  const PtFastDiv fdL = PtFastDiv::make(static_cast<int>(L));
  // mode=7: wave-3 hybrid (full 2*n_sms waves of BM=128 + BM=64 SPLIT_H=2 tail when rem <= n_sms*64)
  // mode=8: 3-stage overlapped BM=128 (no hybrid tail) to isolate pipeline vs wave-3 gains
  // auto (tile_cfg=0): mode=7 when wave3_hybrid holds (L=184,195,200,457), else fwd_n128 (mode=4)
  uint32_t v4_n_full128 = static_cast<uint32_t>((T + 127) / 128);
  uint32_t v4_grid = v4_n_full128;
  if (mode == 7 && wave3_hybrid) {
    v4_n_full128 = static_cast<uint32_t>(full_waves_128);
    v4_grid = v4_n_full128 + static_cast<uint32_t>((rem_after_wave + 63LL) / 64LL);
  }
  const dim3 grid(static_cast<unsigned>((use_bm64 || mode == 5) ? ((T + 63) / 64) : ((mode >= 7) ? static_cast<int64_t>(v4_grid) : ((T + 127) / 128))));
  const dim3 block((use_bm64 || mode == 5) ? 128u : 256u);

  const auto* z_in = static_cast<const __nv_bfloat16*>(args->z_in.ptr);
  auto* z_out = static_cast<__nv_bfloat16*>(args->z_out.ptr);
  const bool save_mask = (relu_mask != nullptr);
  const bool add_res = (args->add_residual != 0);
  const bool write_stats = (tape_stats != nullptr);
  const bool has_prev = (args->prev_ln_stats != nullptr);

#define DISPATCH_SM90_FWD(SM, AR, WS, HP)                                                     \
  do {                                                                                        \
    if (auto_fast && pt_v6_enabled_cached() && T_u64 >= 128ULL) {                             \
      CUtensorMap tw1{}, tw2{}, tx{};                                                         \
      if (pt_v5_encode_w1(&tw1, w.w1, dev) && pt_v5_encode_w2(&tw2, w.w2, dev) &&             \
          pt_v6_encode_act(&tx, z_in, T_u64, dev)) {                                          \
        constexpr size_t sm_v6_fwd = 226u * 1024u;                                            \
        const bool pdl_en = l2_pdl::pdl_enabled_cached();                                     \
        const uint32_t w3_full_128 = (wave3_hybrid && n_sms >= 2) ? static_cast<uint32_t>(full_waves_128) : 0xffffffffu; \
        auto fn = pair_trans_sm90a_fwd_v6_kernel<SM, AR, WS, HP>;                             \
        Tc2Status s = ensure_smem_attr(fn, dev, sm_v6_fwd, stream);                           \
        if (s != TC2_OK) return s;                                                            \
        if (l2_pdl::launch_kernel_pdl(                                                        \
                dim3(pt_v6_grid_ctas(T, n_sms)), dim3(384u), sm_v6_fwd, stream, pdl_en, fn,   \
                tw1, tw2, tx, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,       \
                w.ln_scale, w.ln_offset, w.b1, w.b2, T, fdL, args->eps,                       \
                static_cast<const __nv_bfloat16*>(nullptr), w3_full_128) != cudaSuccess) {    \
          return TC2_ERR_CUDA;                                                                \
        }                                                                                     \
        return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                   \
      }                                                                                       \
    }                                                                                         \
    if (auto_fast && pt_v5_enabled_cached()) {                                                \
      if constexpr (!SM) {                                                                    \
        const bool is_w3 = (rem_after_wave > 0 && rem_after_wave <= static_cast<int64_t>(n_sms) * 64LL); \
        const bool use_v5_w3 = is_w3 && (full_waves_128 > static_cast<int64_t>(n_sms) * 2LL); \
        if (!is_w3 || use_v5_w3) {                                                            \
          CUtensorMap tw1{}, tw2{};                                                           \
          if (pt_v5_encode_w1(&tw1, w.w1, dev) && pt_v5_encode_w2(&tw2, w.w2, dev)) {                   \
            constexpr size_t sm_v5 = 96u * 1024u + 128u;                                      \
            const bool pdl_en = l2_pdl::pdl_enabled_cached();                                 \
            if (!is_w3) {                                                                     \
              auto fn = pair_trans_sm90a_fwd_v5_n128_kernel<SM, AR, WS, HP>;                  \
              Tc2Status s = ensure_smem_attr(fn, dev, sm_v5, stream);                         \
              if (s != TC2_OK) return s;                                                      \
              if (l2_pdl::launch_kernel_pdl(                                                  \
                      dim3(static_cast<unsigned>((T + 127) / 128)), dim3(256), sm_v5, stream, \
                      pdl_en, fn, tw1, tw2, z_in, z_out, relu_mask, tape_stats,               \
                      args->prev_ln_stats, seq_m, w.ln_scale, w.ln_offset, w.b1, w.b2,        \
                      T, fdL, args->eps, static_cast<const __nv_bfloat16*>(nullptr))          \
                  != cudaSuccess) {                                                           \
                return TC2_ERR_CUDA;                                                          \
              }                                                                               \
              return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;             \
            } else {                                                                          \
              auto fn = pair_trans_sm90a_fwd_v5_kernel<SM, AR, WS, HP>;                       \
              Tc2Status s = ensure_smem_attr(fn, dev, sm_v5, stream);                         \
              if (s != TC2_OK) return s;                                                      \
              if (l2_pdl::launch_kernel_pdl(                                                  \
                      dim3(v4_grid), dim3(256), sm_v5, stream, pdl_en, fn,                    \
                      tw1, tw2, z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats,      \
                      seq_m, w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, fdL,         \
                      v4_n_full128, args->eps, static_cast<const __nv_bfloat16*>(nullptr))    \
                  != cudaSuccess) {                                                           \
                return TC2_ERR_CUDA;                                                          \
              }                                                                               \
              return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;             \
            }                                                                                 \
          }                                                                                   \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
    if (mode == 7 || mode == 8) {                                                             \
      auto fn = pair_trans_sm90a_fwd_v4_kernel<SM, AR, WS, HP>;                               \
      Tc2Status s = ensure_smem_attr(fn, dev, sm_v2_128, stream);                             \
      if (s != TC2_OK) return s;                                                              \
      const bool pdl_en = l2_pdl::pdl_enabled_cached();                                       \
      if (l2_pdl::launch_kernel_pdl(                                                          \
              grid, block, sm_v2_128, stream, pdl_en, fn,                                     \
              z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,                 \
              w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, fdL, v4_n_full128,          \
              args->eps, static_cast<const __nv_bfloat16*>(nullptr)) != cudaSuccess) {        \
        return TC2_ERR_CUDA;                                                                  \
      }                                                                                       \
    } else if (mode == 4) {                                                                          \
      auto fn = pair_trans_sm90a_fwd_n128_kernel<SM, AR, WS, HP>;                             \
      Tc2Status s = ensure_smem_attr(fn, dev, sm_n128, stream);                               \
      if (s != TC2_OK) return s;                                                              \
      fn<<<grid, block, sm_n128, stream>>>(                                                   \
          z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,                     \
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps, \
          static_cast<const __nv_bfloat16*>(nullptr));                                        \
    } else if (mode == 5) {                                                                   \
      auto fn = pair_trans_sm90a_fwd_v2_kernel<SM, AR, WS, HP, 1, 2>;                         \
      Tc2Status s = ensure_smem_attr(fn, dev, sm_v2_64, stream);                              \
      if (s != TC2_OK) return s;                                                              \
      fn<<<grid, block, sm_v2_64, stream>>>(                                                  \
          z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,                     \
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps);\
    } else if (mode == 6) {                                                                   \
      auto fn = pair_trans_sm90a_fwd_v2_kernel<SM, AR, WS, HP, 2, 1>;                         \
      Tc2Status s = ensure_smem_attr(fn, dev, sm_v2_128, stream);                             \
      if (s != TC2_OK) return s;                                                              \
      fn<<<grid, block, sm_v2_128, stream>>>(                                                 \
          z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,                     \
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps);\
    } else if (use_bm64) {                                                                    \
      auto fn = pair_trans_sm90a_fwd_bm64_kernel<SM, AR, WS, HP>;                             \
      Tc2Status s = ensure_smem_attr(fn, dev, smem_64, stream);                               \
      if (s != TC2_OK) return s;                                                              \
      fn<<<grid, block, smem_64, stream>>>(                                                   \
          z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,                     \
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps);\
    } else if (use_bh64) {                                                                    \
      auto fn = pair_trans_sm90a_fwd_bm128_bh64_kernel<SM, AR, WS, HP>;                       \
      Tc2Status s = ensure_smem_attr(fn, dev, smem_96, stream);                               \
      if (s != TC2_OK) return s;                                                              \
      fn<<<grid, block, smem_96, stream>>>(                                                   \
          z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,                     \
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps);\
    } else {                                                                                  \
      auto fn = pair_trans_sm90a_fwd_kernel<SM, AR, WS, HP>;                                  \
      Tc2Status s = ensure_smem_attr(fn, dev, smem_128, stream);                              \
      if (s != TC2_OK) return s;                                                              \
      fn<<<grid, block, smem_128, stream>>>(                                                  \
          z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,                     \
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps);\
    }                                                                                         \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                       \
  } while (0)

  if (skip_out) {
    if (auto_fast && pt_v6_enabled_cached() && T_u64 >= 128ULL) {
      CUtensorMap tw1{}, tx{};
      if (pt_v5_encode_w1(&tw1, w.w1, dev) && pt_v6_encode_act(&tx, z_in, T_u64, dev)) {
        constexpr size_t sm_v6_r1 = 210u * 1024u;
        const bool pdl_en = l2_pdl::pdl_enabled_cached();
        auto fn = pair_trans_sm90a_r1f_v6_kernel;
        Tc2Status s = ensure_smem_attr(fn, dev, sm_v6_r1, stream);
        if (s != TC2_OK) return s;
        if (l2_pdl::launch_kernel_pdl(
                dim3(pt_v6_grid_ctas(T, n_sms)), dim3(384u), sm_v6_r1, stream, pdl_en, fn,
                tw1, tx, relu_mask, tape_stats, seq_m, w.ln_scale, w.ln_offset, w.b1,
                T, fdL, args->eps) != cudaSuccess) {
          return TC2_ERR_CUDA;
        }
        return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
      }
    }
    if (auto_fast && pt_v5_enabled_cached()) {
      CUtensorMap tw1{};
      if (pt_v5_encode_w1(&tw1, w.w1, dev)) {
        constexpr size_t sm_v5_r1 = 208u * 1024u + 128u;
        const bool pdl_en = l2_pdl::pdl_enabled_cached();
        const bool use_5wg = (T > static_cast<int64_t>(n_sms) * 256LL &&
                              T <= static_cast<int64_t>(n_sms) * 320LL);
        if (use_5wg) {
          auto fn = pair_trans_sm90a_r1f_v5_5wg_kernel;
          Tc2Status s = ensure_smem_attr(fn, dev, sm_v5_r1, stream);
          if (s != TC2_OK) return s;
          const dim3 g5(static_cast<unsigned>((T + 319) / 320));
          if (l2_pdl::launch_kernel_pdl(
                  g5, dim3(640u), sm_v5_r1, stream, pdl_en, fn,
                  tw1, z_in, relu_mask, tape_stats, seq_m,
                  w.ln_scale, w.ln_offset, w.b1, T, fdL, args->eps) != cudaSuccess) {
            return TC2_ERR_CUDA;
          }
        } else {
          auto fn = pair_trans_sm90a_r1f_v5_4wg_kernel;
          Tc2Status s = ensure_smem_attr(fn, dev, sm_v5_r1, stream);
          if (s != TC2_OK) return s;
          const int64_t n_tiles256 = (T + 255) / 256;
          const unsigned nc = static_cast<unsigned>(
              (n_tiles256 < static_cast<int64_t>(n_sms)) ? ((n_tiles256 > 0) ? n_tiles256 : 1)
                                                         : ((n_sms > 0 && n_sms <= 512) ? n_sms : 132));
          if (l2_pdl::launch_kernel_pdl(
                  dim3(nc), dim3(512u), sm_v5_r1, stream, pdl_en, fn,
                  tw1, z_in, relu_mask, tape_stats, seq_m,
                  w.ln_scale, w.ln_offset, w.b1, T, fdL, args->eps) != cudaSuccess) {
            return TC2_ERR_CUDA;
          }
        }
        return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
      }
    }
    if (use_v2) {
      const bool pick_5wg = (auto_fast || mode == 7) ? (T <= static_cast<int64_t>(n_sms) * 320LL) : (mode == 5);
      if (pick_5wg && (auto_fast || mode == 5 || mode == 7)) {
        constexpr size_t sm = 208u * 1024u;
        auto fn = pair_trans_sm90a_r1f_5wg_n128_kernel;
        Tc2Status s = ensure_smem_attr(fn, dev, sm, stream);
        if (s != TC2_OK) return s;
        const dim3 g5(static_cast<unsigned>((T + 319) / 320));
        fn<<<g5, dim3(640u), sm, stream>>>(
            z_in, relu_mask, tape_stats, seq_m,
            w.ln_scale, w.ln_offset, w.w1, w.b1, T, static_cast<int>(L), args->eps);
      } else if (auto_fast || mode == 4 || mode == 7 || mode == 8) {
        constexpr size_t sm = 192u * 1024u;
        auto fn = pair_trans_sm90a_r1f_coop_n128_kernel;
        Tc2Status s = ensure_smem_attr(fn, dev, sm, stream);
        if (s != TC2_OK) return s;
        const unsigned nc = static_cast<unsigned>((n_sms > 0 && n_sms <= 512) ? n_sms : 132);
        fn<<<dim3(nc), dim3(512u), sm, stream>>>(
            z_in, relu_mask, tape_stats, seq_m,
            w.ln_scale, w.ln_offset, w.w1, w.b1, T, static_cast<int>(L), args->eps);
      } else {
        constexpr size_t sm = 104u * 1024u;
        auto fn = pair_trans_sm90a_r1f_v2_kernel<2, 128, 1, true, 2>;
        Tc2Status s = ensure_smem_attr(fn, dev, sm, stream);
        if (s != TC2_OK) return s;
        fn<<<dim3(grid.x, 1u), block, sm, stream>>>(
            z_in, relu_mask, tape_stats, seq_m,
            w.ln_scale, w.ln_offset, w.w1, w.b1, T, static_cast<int>(L), args->eps);
      }
      return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
    }
    if (use_bm64) {
      auto fn = pair_trans_sm90a_fwd_bm64_kernel<true, false, true, false, true>;
      Tc2Status s = ensure_smem_attr(fn, dev, smem_64, stream);
      if (s != TC2_OK) return s;
      fn<<<grid, block, smem_64, stream>>>(
          z_in, nullptr, relu_mask, tape_stats, nullptr, seq_m,
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps);
    } else if (use_bh64) {
      auto fn = pair_trans_sm90a_fwd_bm128_bh64_kernel<true, false, true, false, true>;
      Tc2Status s = ensure_smem_attr(fn, dev, smem_96, stream);
      if (s != TC2_OK) return s;
      fn<<<grid, block, smem_96, stream>>>(
          z_in, nullptr, relu_mask, tape_stats, nullptr, seq_m,
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps);
    } else {
      auto fn = pair_trans_sm90a_fwd_kernel<true, false, true, false, true>;
      Tc2Status s = ensure_smem_attr(fn, dev, smem_128, stream);
      if (s != TC2_OK) return s;
      fn<<<grid, block, smem_128, stream>>>(
          z_in, nullptr, relu_mask, tape_stats, nullptr, seq_m,
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }

  if (!write_stats && !has_prev) {
    if (save_mask) {
      if (add_res) DISPATCH_SM90_FWD(true, true, false, false);
      else DISPATCH_SM90_FWD(true, false, false, false);
    } else {
      if (add_res) DISPATCH_SM90_FWD(false, true, false, false);
      else DISPATCH_SM90_FWD(false, false, false, false);
    }
  } else if (write_stats && !has_prev) {
    if (save_mask) {
      if (add_res) DISPATCH_SM90_FWD(true, true, true, false);
      else DISPATCH_SM90_FWD(true, false, true, false);
    } else {
      if (add_res) DISPATCH_SM90_FWD(false, true, true, false);
      else DISPATCH_SM90_FWD(false, false, true, false);
    }
  } else if (!write_stats && has_prev) {
    if (save_mask) {
      if (add_res) DISPATCH_SM90_FWD(true, true, false, true);
      else DISPATCH_SM90_FWD(true, false, false, true);
    } else {
      if (add_res) DISPATCH_SM90_FWD(false, true, false, true);
      else DISPATCH_SM90_FWD(false, false, false, true);
    }
  } else {
    if (save_mask) {
      if (add_res) DISPATCH_SM90_FWD(true, true, true, true);
      else DISPATCH_SM90_FWD(true, false, true, true);
    } else {
      if (add_res) DISPATCH_SM90_FWD(false, true, true, true);
      else DISPATCH_SM90_FWD(false, false, true, true);
    }
  }
#undef DISPATCH_SM90_FWD
}

Tc2Status pair_trans_sm90a_fwd(const Tc2PairTransFwdArgs* args) {
  return pair_trans_sm90a_fwd_cfg(args, 0);
}

// W11-6: Internal C++ helper fusing + BF16(u_next) directly in PT_b epilogue (bit-exact BF16).
Tc2Status pair_trans_sm90a_fwd_add_u(
    const Tc2PairTransFwdArgs* args, const void* u_next, uint64_t u_bytes) {
  if (!u_next) return pair_trans_sm90a_fwd_cfg(args, 0);
  if (!args || !args->ctx || !args->dims || !args->weights || !args->ctx->weight_slab_base) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->ln_stats_out.valid != 0 || args->reserved[0] != 0u ||
      args->add_residual != 1u || args->prev_ln_stats != nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->C_z != kCz || args->dims->L == 0 || args->dims->L > 2048u) return TC2_ERR_INVALID_ARG;
  if (args->weights->layout_kind != TC2_WLAYOUT_PAIR_TRANS_BF16 ||
      args->weights->bytes < kPtWeightBytes ||
      (args->weights->offset & 255ULL) != 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t L_u64 = static_cast<uint64_t>(args->dims->L);
  if (L_u64 > UINT64_MAX / L_u64) return TC2_ERR_OVERFLOW;
  const uint64_t T_u64 = L_u64 * L_u64;
  if (T_u64 == 0 || T_u64 > static_cast<uint64_t>(INT64_MAX) ||
      T_u64 > UINT64_MAX / (static_cast<uint64_t>(kCz) * 2ULL) ||
      T_u64 > UINT64_MAX / (static_cast<uint64_t>(kMaskWords) * sizeof(uint32_t))) {
    return TC2_ERR_OVERFLOW;
  }
  const uint64_t z_bytes = T_u64 * static_cast<uint64_t>(kCz) * 2ULL;
  if (!validate_pair_view(args->z_in, T_u64) || !validate_pair_view(args->z_out, T_u64) ||
      u_bytes < z_bytes || !ptr_aligned(u_next, 16ULL) || !span_valid(u_next, z_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->masks != nullptr && args->masks->seq_mask_u8 != nullptr) {
    if (args->masks->L != args->dims->L || !span_valid(args->masks->seq_mask_u8, L_u64)) {
      return TC2_ERR_INVALID_ARG;
    }
  }
  if (args->save_for_bwd > 1u) return TC2_ERR_INVALID_ARG;
  const uintptr_t ws_base = reinterpret_cast<uintptr_t>(args->ctx->weight_slab_base);
  if (args->weights->offset > UINTPTR_MAX - ws_base ||
      kPtWeightBytes > UINTPTR_MAX - (ws_base + args->weights->offset)) {
    return TC2_ERR_OVERFLOW;
  }
  const uint8_t* w_base = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  if (!ptr_aligned(w_base, 16ULL)) return TC2_ERR_INVALID_ARG;
  uint32_t* relu_mask = nullptr;
  float* tape_stats = nullptr;
  const uint64_t mask_bytes = T_u64 * kMaskWords * sizeof(uint32_t);
  const uint64_t st_bytes = T_u64 * 2ULL * sizeof(float);
  if (args->save_for_bwd != 0 && args->tape != nullptr) {
    void* mp = nullptr;
    void* sp = nullptr;
    Tc2Status ts = validate_tape_slice(args->ctx, args->tape->pt_relu_1bit, mask_bytes, TC2_CACHE_ALIGN, &mp);
    if (ts != TC2_OK) return ts;
    ts = validate_tape_slice(args->ctx, args->tape->ln_stats[4], st_bytes, TC2_CACHE_ALIGN, &sp);
    if (ts != TC2_OK) return ts;
    relu_mask = static_cast<uint32_t*>(mp);
    tape_stats = static_cast<float*>(sp);
  }
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  if (ranges_overlap(args->z_out.ptr, z_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(args->z_out.ptr, z_bytes, u_next, z_bytes) ||
      ranges_overlap(args->z_out.ptr, z_bytes, relu_mask, mask_bytes) ||
      ranges_overlap(args->z_out.ptr, z_bytes, tape_stats, st_bytes) ||
      ranges_overlap(args->z_out.ptr, z_bytes, seq_m, L_u64) ||
      ranges_overlap(args->z_out.ptr, z_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(relu_mask, mask_bytes, u_next, z_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, tape_stats, st_bytes) ||
      ranges_overlap(relu_mask, mask_bytes, seq_m, L_u64) ||
      ranges_overlap(relu_mask, mask_bytes, w_base, kPtWeightBytes) ||
      ranges_overlap(tape_stats, st_bytes, u_next, z_bytes) ||
      ranges_overlap(tape_stats, st_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(tape_stats, st_bytes, seq_m, L_u64) ||
      ranges_overlap(tape_stats, st_bytes, w_base, kPtWeightBytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int64_t L = static_cast<int64_t>(L_u64);
  const int64_t T = static_cast<int64_t>(T_u64);
  const PtWeightsPtrs w = unpack_pt_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const int n_sms = cached_sm_count_sm90(dev);
  const int64_t cap2_rows = static_cast<int64_t>(n_sms) * 2LL * 128LL;
  const int64_t full_waves_128 = (T / cap2_rows) * static_cast<int64_t>(n_sms) * 2LL;
  const int64_t rem_after_wave = T - full_waves_128 * 128LL;
  const bool wave3_hybrid = (rem_after_wave > 0 && rem_after_wave <= static_cast<int64_t>(n_sms) * 64LL);
  const auto* z_in = static_cast<const __nv_bfloat16*>(args->z_in.ptr);
  auto* z_out = static_cast<__nv_bfloat16*>(args->z_out.ptr);
  const auto* u_ptr = static_cast<const __nv_bfloat16*>(u_next);
  const bool save_mask = (relu_mask != nullptr);
  const bool write_stats = (tape_stats != nullptr);
  constexpr size_t sm_n128 = 96u * 1024u;
  constexpr size_t sm_v2_128 = 112u * 1024u;
  const PtFastDiv fdL = PtFastDiv::make(static_cast<int>(L));
  const bool pdl_en = l2_pdl::pdl_enabled_cached();

#define DISPATCH_SM90_FWD_U(SM, WS)                                                           \
  do {                                                                                        \
    if (pt_v6_enabled_cached() && T_u64 >= 128ULL) {                                          \
      CUtensorMap tw1{}, tw2{}, tx{};                                                         \
      if (pt_v5_encode_w1(&tw1, w.w1, dev) && pt_v5_encode_w2(&tw2, w.w2, dev) &&             \
          pt_v6_encode_act(&tx, z_in, T_u64, dev)) {                                          \
        constexpr size_t sm_v6_fwd = 226u * 1024u;                                            \
        const uint32_t w3_full_128 = (wave3_hybrid && n_sms >= 2) ? static_cast<uint32_t>(full_waves_128) : 0xffffffffu; \
        auto fn = pair_trans_sm90a_fwd_v6_kernel<SM, true, WS, false, true>;                  \
        Tc2Status s = ensure_smem_attr(fn, dev, sm_v6_fwd, stream);                           \
        if (s != TC2_OK) return s;                                                            \
        if (l2_pdl::launch_kernel_pdl(                                                        \
                dim3(pt_v6_grid_ctas(T, n_sms)), dim3(384u), sm_v6_fwd, stream, pdl_en, fn,   \
                tw1, tw2, tx, z_out, relu_mask, tape_stats,                                   \
                static_cast<const float*>(nullptr), seq_m, w.ln_scale, w.ln_offset,           \
                w.b1, w.b2, T, fdL, args->eps, u_ptr, w3_full_128) != cudaSuccess) {          \
          return TC2_ERR_CUDA;                                                                \
        }                                                                                     \
        return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                   \
      }                                                                                       \
    }                                                                                         \
    if (pt_v5_enabled_cached()) {                                                             \
      if constexpr (!SM) {                                                                    \
        const bool use_v5_w3 = wave3_hybrid &&                                                \
                               (full_waves_128 > static_cast<int64_t>(n_sms) * 2LL);          \
        if (!wave3_hybrid || use_v5_w3) {                                                     \
          CUtensorMap tw1{}, tw2{};                                                           \
          if (pt_v5_encode_w1(&tw1, w.w1) && pt_v5_encode_w2(&tw2, w.w2)) {                   \
            constexpr size_t sm_v5 = 96u * 1024u + 128u;                                      \
            if (!wave3_hybrid) {                                                              \
              auto fn = pair_trans_sm90a_fwd_v5_n128_kernel<SM, true, WS, false, true>;       \
              Tc2Status s = ensure_smem_attr(fn, dev, sm_v5, stream);                         \
              if (s != TC2_OK) return s;                                                      \
              if (l2_pdl::launch_kernel_pdl(                                                  \
                      dim3(static_cast<unsigned>((T + 127) / 128)), dim3(256), sm_v5, stream, \
                      pdl_en, fn, tw1, tw2, z_in, z_out, relu_mask, tape_stats,               \
                      static_cast<const float*>(nullptr), seq_m, w.ln_scale, w.ln_offset,     \
                      w.b1, w.b2, T, fdL, args->eps, u_ptr) != cudaSuccess) {                 \
                return TC2_ERR_CUDA;                                                          \
              }                                                                               \
              return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;             \
            } else {                                                                          \
              const uint32_t v5_n = static_cast<uint32_t>(full_waves_128);                    \
              const uint32_t v5_g = v5_n + static_cast<uint32_t>((rem_after_wave + 63LL) / 64LL); \
              auto fn = pair_trans_sm90a_fwd_v5_kernel<SM, true, WS, false, true>;            \
              Tc2Status s = ensure_smem_attr(fn, dev, sm_v5, stream);                         \
              if (s != TC2_OK) return s;                                                      \
              if (l2_pdl::launch_kernel_pdl(                                                  \
                      dim3(v5_g), dim3(256), sm_v5, stream, pdl_en, fn,                       \
                      tw1, tw2, z_in, z_out, relu_mask, tape_stats,                           \
                      static_cast<const float*>(nullptr), seq_m, w.ln_scale, w.ln_offset,     \
                      w.w1, w.b1, w.w2, w.b2, T, fdL, v5_n, args->eps, u_ptr)                 \
                  != cudaSuccess) {                                                           \
                return TC2_ERR_CUDA;                                                          \
              }                                                                               \
              return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;             \
            }                                                                                 \
          }                                                                                   \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
    if (wave3_hybrid) {                                                                       \
      const uint32_t v4_n = static_cast<uint32_t>(full_waves_128);                            \
      const uint32_t v4_g = v4_n + static_cast<uint32_t>((rem_after_wave + 63LL) / 64LL);     \
      auto fn = pair_trans_sm90a_fwd_v4_kernel<SM, true, WS, false, true>;                    \
      Tc2Status s = ensure_smem_attr(fn, dev, sm_v2_128, stream);                             \
      if (s != TC2_OK) return s;                                                              \
      if (l2_pdl::launch_kernel_pdl(                                                          \
              dim3(v4_g), dim3(256), sm_v2_128, stream, pdl_en, fn,                           \
              z_in, z_out, relu_mask, tape_stats, nullptr, seq_m,                             \
              w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, fdL, v4_n,                  \
              args->eps, u_ptr) != cudaSuccess) {                                             \
        return TC2_ERR_CUDA;                                                                  \
      }                                                                                       \
    } else {                                                                                  \
      auto fn = pair_trans_sm90a_fwd_n128_kernel<SM, true, WS, false, true>;                  \
      Tc2Status s = ensure_smem_attr(fn, dev, sm_n128, stream);                               \
      if (s != TC2_OK) return s;                                                              \
      fn<<<dim3(static_cast<unsigned>((T + 127) / 128)), dim3(256), sm_n128, stream>>>(       \
          z_in, z_out, relu_mask, tape_stats, nullptr, seq_m,                                 \
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L),            \
          args->eps, u_ptr);                                                                  \
    }                                                                                         \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                       \
  } while (0)

  if (!save_mask && !write_stats) DISPATCH_SM90_FWD_U(false, false);
  if (save_mask && write_stats)   DISPATCH_SM90_FWD_U(true, true);
  if (save_mask && !write_stats)  DISPATCH_SM90_FWD_U(true, false);
  return TC2_ERR_INVALID_ARG;
#undef DISPATCH_SM90_FWD_U
}

Tc2Status pair_trans_sm90a_bwd_cfg(const Tc2PairTransBwdArgs* args, int tile_cfg) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape ||
      !args->ctx->weight_slab_base || !args->ctx->tape_base) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->C_z != kCz || args->dims->L == 0 || args->dims->L > 2048u) return TC2_ERR_INVALID_ARG;
  if (args->weights->layout_kind != TC2_WLAYOUT_PAIR_TRANS_BF16 ||
      args->weights->bytes < kPtWeightBytes ||
      (args->weights->offset & 255ULL) != 0ULL) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t L_u64 = static_cast<uint64_t>(args->dims->L);
  if (L_u64 > UINT64_MAX / L_u64) return TC2_ERR_OVERFLOW;
  const uint64_t T_u64 = L_u64 * L_u64;
  if (T_u64 == 0 || T_u64 > static_cast<uint64_t>(INT64_MAX) ||
      T_u64 > UINT64_MAX / (static_cast<uint64_t>(kCz) * 2ULL) ||
      T_u64 > UINT64_MAX / (static_cast<uint64_t>(kMaskWords) * sizeof(uint32_t))) {
    return TC2_ERR_OVERFLOW;
  }
  if (!validate_pair_view(args->z_in, T_u64) ||
      !validate_pair_view(args->dz_out, T_u64) ||
      !validate_pair_view(args->dz_in, T_u64)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->masks != nullptr && args->masks->seq_mask_u8 != nullptr) {
    if (args->masks->L != args->dims->L) return TC2_ERR_INVALID_ARG;
    if (!span_valid(args->masks->seq_mask_u8, L_u64)) return TC2_ERR_OVERFLOW;
  }
  if (args->add_residual > 1u || args->cotangent.add_dz > 1u) return TC2_ERR_INVALID_ARG;
  const uintptr_t ws_base = reinterpret_cast<uintptr_t>(args->ctx->weight_slab_base);
  if (args->weights->offset > UINTPTR_MAX - ws_base ||
      kPtWeightBytes > UINTPTR_MAX - (ws_base + args->weights->offset)) {
    return TC2_ERR_OVERFLOW;
  }
  const uint8_t* w_base = static_cast<const uint8_t*>(args->ctx->weight_slab_base) + args->weights->offset;
  if (!ptr_aligned(w_base, 16ULL)) return TC2_ERR_INVALID_ARG;

  const uint64_t mask_bytes = T_u64 * kMaskWords * sizeof(uint32_t);
  void* mask_ptr = nullptr;
  Tc2Status ts = validate_tape_slice(
      args->ctx, args->tape->pt_relu_1bit, mask_bytes, TC2_CACHE_ALIGN, &mask_ptr);
  if (ts != TC2_OK || mask_ptr == nullptr) return (ts != TC2_OK) ? ts : TC2_ERR_INVALID_ARG;

  const uint64_t z_bytes = T_u64 * static_cast<uint64_t>(kCz) * 2ULL;
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  if (ranges_overlap(args->dz_in.ptr, z_bytes, args->z_in.ptr, z_bytes) ||
      ranges_overlap(args->dz_in.ptr, z_bytes, args->dz_out.ptr, z_bytes) ||
      ranges_overlap(args->dz_in.ptr, z_bytes, mask_ptr, mask_bytes) ||
      ranges_overlap(args->dz_in.ptr, z_bytes, seq_m, L_u64) ||
      ranges_overlap(args->dz_in.ptr, z_bytes, w_base, kPtWeightBytes)) {
    return TC2_ERR_INVALID_ARG;
  }

  const int64_t L = static_cast<int64_t>(L_u64);
  const int64_t T = static_cast<int64_t>(T_u64);
  const auto* relu_mask = static_cast<const uint32_t*>(mask_ptr);
  const PtWeightsPtrs w = unpack_pt_weights(args->ctx->weight_slab_base, args->weights->offset);
  cudaStream_t stream = static_cast<cudaStream_t>(args->ctx->stream);
  const int dev = static_cast<int>(args->ctx->device_ordinal);
  const int mode = (tile_cfg == 0) ? 7 : tile_cfg;
  if (mode < 1 || mode > 8) return TC2_ERR_INVALID_ARG;
  const bool use_bm64 = (mode == 2);
  const bool use_bh64 = (mode == 3);
  constexpr size_t smem_128 = 80u * 1024u;
  constexpr size_t smem_64 = 64u * 1024u;
  constexpr size_t smem_96 = 96u * 1024u;
  constexpr size_t sm_n128 = 96u * 1024u;
  constexpr size_t sm_v2_64 = 96u * 1024u;
  constexpr size_t sm_v2_128 = 112u * 1024u;
  const int n_sms = cached_sm_count_sm90(dev);
  const PtFastDiv fdL = PtFastDiv::make(static_cast<int>(L));
  const int64_t cap2_rows = static_cast<int64_t>(n_sms) * 2LL * 128LL;
  const int64_t full_waves_128 = (mode == 7) ? ((T / cap2_rows) * static_cast<int64_t>(n_sms) * 2LL) : ((T + 127) / 128);
  const int64_t rem_after_wave = T - full_waves_128 * 128LL;
  uint32_t v4_n_full128 = static_cast<uint32_t>((T + 127) / 128);
  uint32_t v4_grid = v4_n_full128;
  if (mode == 7 && rem_after_wave > 0 && rem_after_wave <= static_cast<int64_t>(n_sms) * 64LL) {
    v4_n_full128 = static_cast<uint32_t>(full_waves_128);
    v4_grid = v4_n_full128 + static_cast<uint32_t>((rem_after_wave + 63LL) / 64LL);
  }
  const dim3 grid(static_cast<unsigned>((use_bm64 || mode == 5) ? ((T + 63) / 64) : ((mode >= 7) ? static_cast<int64_t>(v4_grid) : ((T + 127) / 128))));
  const dim3 block((use_bm64 || mode == 5) ? 128u : 256u);

  const auto* z_in = static_cast<const __nv_bfloat16*>(args->z_in.ptr);
  const auto* dz_out = static_cast<const __nv_bfloat16*>(args->dz_out.ptr);
  auto* dz_in = static_cast<__nv_bfloat16*>(args->dz_in.ptr);

#define DISPATCH_SM90_BWD(AR, AD)                                                             \
  do {                                                                                        \
    if (tile_cfg == 0 && pt_v6_enabled_cached() && T_u64 >= 128ULL) {                         \
      CUtensorMap tw1{}, tw2{}, tdy{}, tdi{};                                                 \
      const bool di_ok = AD ? true : pt_v6_encode_act(&tdi, dz_in, T_u64, dev);               \
      if (di_ok && pt_v5_encode_w1(&tw1, w.w1, dev) && pt_v5_encode_w2(&tw2, w.w2, dev) &&    \
          pt_v6_encode_act(&tdy, dz_out, T_u64, dev)) {                                       \
        constexpr size_t sm_v6_bwd = 225u * 1024u;                                            \
        const bool pdl_en = l2_pdl::pdl_enabled_cached();                                     \
        auto fn = pair_trans_sm90a_bwd_v6_kernel<AR, AD, !AD>;                                \
        Tc2Status s = ensure_smem_attr(fn, dev, sm_v6_bwd, stream);                           \
        if (s != TC2_OK) return s;                                                            \
        if (l2_pdl::launch_kernel_pdl(                                                        \
                dim3(pt_v6_grid_ctas(T, n_sms)), dim3(384u), sm_v6_bwd, stream, pdl_en, fn,   \
                tw1, tw2, tdy, tdi, z_in, dz_in, relu_mask, seq_m, w.ln_scale,                \
                T, fdL, args->eps) != cudaSuccess) {                                          \
          return TC2_ERR_CUDA;                                                                \
        }                                                                                     \
        return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                   \
      }                                                                                       \
    }                                                                                         \
    if (tile_cfg == 0 && pt_v5_enabled_cached()) {                                            \
      const bool pdl_en = l2_pdl::pdl_enabled_cached();                                       \
      const bool is_w3 = (rem_after_wave > 0 && rem_after_wave <= static_cast<int64_t>(n_sms) * 64LL); \
      if (is_w3) {                                                                            \
        auto fn = pair_trans_sm90a_bwd_v5_w3_kernel<AR, AD>;                                  \
        Tc2Status s = ensure_smem_attr(fn, dev, sm_v2_128, stream);                           \
        if (s != TC2_OK) return s;                                                            \
        if (l2_pdl::launch_kernel_pdl(                                                        \
                grid, block, sm_v2_128, stream, pdl_en, fn,                                   \
                z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, w.w1, w.w2,                \
                T, fdL, v4_n_full128, args->eps) != cudaSuccess) {                            \
          return TC2_ERR_CUDA;                                                                \
        }                                                                                     \
        return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                   \
      }                                                                                       \
      CUtensorMap tw1{}, tw2{};                                                               \
      if (pt_v5_encode_w1(&tw1, w.w1, dev) && pt_v5_encode_w2(&tw2, w.w2, dev)) {                       \
        constexpr size_t sm_v5 = 96u * 1024u + 128u;                                          \
        auto fn = pair_trans_sm90a_bwd_v5_n128_kernel<AR, AD>;                                \
        Tc2Status s = ensure_smem_attr(fn, dev, sm_v5, stream);                               \
        if (s != TC2_OK) return s;                                                            \
        if (l2_pdl::launch_kernel_pdl(                                                        \
                grid, block, sm_v5, stream, pdl_en, fn,                                       \
                tw1, tw2, z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale,                  \
                T, fdL, args->eps) != cudaSuccess) {                                          \
          return TC2_ERR_CUDA;                                                                \
        }                                                                                     \
        return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                   \
      }                                                                                       \
    }                                                                                         \
    if (mode == 7 || mode == 8) {                                                             \
      auto fn = pair_trans_sm90a_bwd_v4_kernel<AR, AD>;                                       \
      Tc2Status s = ensure_smem_attr(fn, dev, sm_v2_128, stream);                             \
      if (s != TC2_OK) return s;                                                              \
      const bool pdl_en = l2_pdl::pdl_enabled_cached();                                       \
      if (l2_pdl::launch_kernel_pdl(                                                          \
              grid, block, sm_v2_128, stream, pdl_en, fn,                                     \
              z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, w.w1, w.w2,                  \
              T, fdL, v4_n_full128, args->eps) != cudaSuccess) {                              \
        return TC2_ERR_CUDA;                                                                  \
      }                                                                                       \
    } else if (mode == 4) {                                                                          \
      auto fn = pair_trans_sm90a_bwd_n128_kernel<AR, AD>;                                     \
      Tc2Status s = ensure_smem_attr(fn, dev, sm_n128, stream);                               \
      if (s != TC2_OK) return s;                                                              \
      fn<<<grid, block, sm_n128, stream>>>(                                                   \
          z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, w.w1, w.w2,                      \
          T, static_cast<int>(L), args->eps);                                                 \
    } else if (mode == 5) {                                                                   \
      auto fn = pair_trans_sm90a_bwd_v2_kernel<AR, AD, 1, 2>;                                 \
      Tc2Status s = ensure_smem_attr(fn, dev, sm_v2_64, stream);                              \
      if (s != TC2_OK) return s;                                                              \
      fn<<<grid, block, sm_v2_64, stream>>>(                                                  \
          z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, w.w1, w.w2,                      \
          T, static_cast<int>(L), args->eps);                                                 \
    } else if (mode == 6) {                                                                   \
      auto fn = pair_trans_sm90a_bwd_v2_kernel<AR, AD, 2, 1>;                                 \
      Tc2Status s = ensure_smem_attr(fn, dev, sm_v2_128, stream);                             \
      if (s != TC2_OK) return s;                                                              \
      fn<<<grid, block, sm_v2_128, stream>>>(                                                 \
          z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, w.w1, w.w2,                      \
          T, static_cast<int>(L), args->eps);                                                 \
    } else if (use_bm64) {                                                                    \
      auto fn = pair_trans_sm90a_bwd_bm64_kernel<AR, AD>;                                     \
      Tc2Status s = ensure_smem_attr(fn, dev, smem_64, stream);                               \
      if (s != TC2_OK) return s;                                                              \
      fn<<<grid, block, smem_64, stream>>>(                                                   \
          z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, w.w1, w.w2,                      \
          T, static_cast<int>(L), args->eps);                                                 \
    } else if (use_bh64) {                                                                    \
      auto fn = pair_trans_sm90a_bwd_bm128_bh64_kernel<AR, AD>;                               \
      Tc2Status s = ensure_smem_attr(fn, dev, smem_96, stream);                               \
      if (s != TC2_OK) return s;                                                              \
      fn<<<grid, block, smem_96, stream>>>(                                                   \
          z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, w.w1, w.w2,                      \
          T, static_cast<int>(L), args->eps);                                                 \
    } else {                                                                                  \
      auto fn = pair_trans_sm90a_bwd_kernel<AR, AD>;                                          \
      Tc2Status s = ensure_smem_attr(fn, dev, smem_128, stream);                              \
      if (s != TC2_OK) return s;                                                              \
      fn<<<grid, block, smem_128, stream>>>(                                                  \
          z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, w.w1, w.w2,                      \
          T, static_cast<int>(L), args->eps);                                                 \
    }                                                                                         \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                       \
  } while (0)

  if (args->add_residual != 0) {
    if (args->cotangent.add_dz != 0) DISPATCH_SM90_BWD(true, true);
    else DISPATCH_SM90_BWD(true, false);
  } else {
    if (args->cotangent.add_dz != 0) DISPATCH_SM90_BWD(false, true);
    else DISPATCH_SM90_BWD(false, false);
  }
#undef DISPATCH_SM90_BWD
}

Tc2Status pair_trans_sm90a_bwd(const Tc2PairTransBwdArgs* args) {
  return pair_trans_sm90a_bwd_cfg(args, 0);
}

}  // namespace tc2::trunk

extern "C" TC2_EXPORT Tc2Status tc2_trunk_pt_warmup_sm90a(int dev) {
  int orig_dev = 0;
  if (cudaGetDevice(&orig_dev) != cudaSuccess) return TC2_ERR_CUDA;
  if (dev != orig_dev && cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
  Tc2Status s = tc2::trunk::warmup_sm90a_kernels(dev);
  const cudaError_t r = (dev != orig_dev) ? cudaSetDevice(orig_dev) : cudaSuccess;
  if (s != TC2_OK) return s;
  return (r == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}
