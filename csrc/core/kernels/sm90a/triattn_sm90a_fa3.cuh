// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
//
// W10-TA-FA3 / W12-2 / W13-1 (B2 Winners Only): Exact 16-Bit BF16 Hopper sm_90a TriAttn B2
//   (C=128, NH=4, D=32, FP32 dBias, zero FP8, zero cluster=4, zero cudaMalloc, kMaxL=2048).
//
// Three exact-BF16 kernel families (20 specializations total):
//   1. fa3_b2_kr2_bk128_kernel<QT_TAIL, HAS_DEAD> (8 specs):
//        KR=2, BK=128 (2 WGs, 256 thr, 195 KiB SMEM, zero sDKS, 1-pass r0/r1 wg_wait<1/2>()
//        ping-pong, 2-stage sDB/sB/sQDO/sDQ). Unified HAS_DEAD/!HAS_DEAD path with fused key
//        mask in ko0/ko1 and conflict-free warp-local row_has_nonfin_u64 hidden behind QK/dP
//        WGMMA latency; dead-query sentinel +FLT_MAX on live outer rows / +Inf on dead rows;
//        unconditional isfin_fast(ls/dl) in qt_tail; single dp0 store; W13B-1 hoisted swizzle
//        base + batched 32-bit PTX sDB st/ld with immediate offsets -> 0 B spills, 184-190 TF.
//   2. fa3_b2_kr1_bk256_kernel<QT_TAIL, HAS_DEAD> (8 specs, L <= 256, kg_total == 1 ONLY):
//        KR=1, BK=256 (4 WGs, 512 thr, 219 KiB SMEM incl. sDKS, DIRECT_DQ=true -> ZERO dQ
//        atomics, ZERO dq_out memset, Q/K/V/dO read 1x). Decouples LIVE_NONFIN from HAS_DEAD
//        and orders sB ldsm_x4_t before reuse via named_sync(1 + w, 128).
//   3. fa3_b2_rs64_kernel<EDGE_MASK, HAS_DEAD> (4 specs, 1 WG, 128 thr, 83 KiB -> 2 CTA/SM):
//        Row-streaming (qt, kt, h, sp) with unscaled Bias[64,64] + FP32 dBias[64,64] in regs;
//        all-1 masks bypass LIVE_DEAD checks cleanly; cross-CTA BF16 dQ/dK/dV reduce_add_3d
//        (default-OFF via TC2_TRUNK_SM90_FA3_B2_RS64=1 opt-in or explicit mode=3).
#pragma once

#include "../../core/tc2_l2_pdl.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace tc2::sm90a_fa3::ta {

using bf = __nv_bfloat16;

constexpr int C = 128;
constexpr int NH = 4;
constexpr int D = 32;
constexpr float kScale = 0.17677669529663689f;  // 1 / sqrt(32)
constexpr float kLog2e = 1.4426950408889634f;
constexpr int kMaxSmem = 232448;
constexpr int kMaxL = 2048;
constexpr int kMaskWords = kMaxL / 32;  // 64 uint32 words

inline int bias_ld_of(int L) noexcept { return (L + 7) & ~7; }
inline int lse_ld_of(int L) noexcept { return (L + 3) & ~3; }

// ---------------------------------------------------------------------------
// Driver entry point & cached per-device helpers
// ---------------------------------------------------------------------------
inline PFN_cuTensorMapEncodeTiled_v12000 tma_encoder() {
  static const auto fn = [] {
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

inline int sm_count(int dev) {
  static std::atomic<int> cache[64]{};
  if (dev >= 0 && dev < 64) {
    const int c = cache[dev].load(std::memory_order_relaxed);
    if (c > 0) return c;
  }
  int n = 0;
  if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
    return 132;
  }
  if (dev >= 0 && dev < 64) cache[dev].store(n, std::memory_order_relaxed);
  return n;
}

template <typename Fn>
inline cudaError_t ensure_smem(Fn kernel, int bytes, cudaStream_t stream = nullptr) {
  static std::mutex mtx;
  static const void* done_fn[128] = {};
  static int done_dev[128] = {};
  static int done_bytes[128] = {};
  static int done_n = 0;
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  const void* kptr = reinterpret_cast<const void*>(kernel);
  std::lock_guard<std::mutex> lock(mtx);
  for (int i = 0; i < done_n; ++i) {
    if (done_fn[i] == kptr && done_dev[i] == dev && done_bytes[i] >= bytes) return cudaSuccess;
  }
  if (stream != nullptr) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
      return cudaErrorStreamCaptureUnsupported;
    }
  }
  err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err != cudaSuccess) return err;
  for (int i = 0; i < done_n; ++i) {
    if (done_fn[i] == kptr && done_dev[i] == dev) {
      done_bytes[i] = bytes;
      return cudaSuccess;
    }
  }
  if (done_n < 128) {
    done_fn[done_n] = kptr;
    done_dev[done_n] = dev;
    done_bytes[done_n] = bytes;
    ++done_n;
  }
  return cudaSuccess;
}

template <int Rank>
inline bool make_map(
    CUtensorMap* dst_map,
    const void* tensor_ptr,
    const uint64_t (&shape_el)[Rank],
    const uint64_t (&stride_el)[Rank - 1],
    const uint32_t (&tile_el)[Rank],
    CUtensorMapSwizzle swizzle,
    const char* label,
    CUtensorMapDataType dtype = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    int elem_bytes = 2) {
  auto encode_fn = tma_encoder();
  if (encode_fn == nullptr) {
    fprintf(stderr, "sm90a_fa3 ta: cuTensorMapEncodeTiled unavailable (%s)\n", label);
    return false;
  }
  constexpr int kStrideCount = (Rank > 1) ? (Rank - 1) : 1;
  uint64_t global_dim[Rank];
  uint32_t box_dim[Rank];
  uint32_t elem_stride[Rank];
  uint64_t byte_stride[kStrideCount];
  for (int axis = 0; axis < Rank; ++axis) {
    global_dim[axis] = shape_el[axis];
    box_dim[axis] = tile_el[axis];
    elem_stride[axis] = 1u;
  }
  const uint64_t eb = static_cast<uint64_t>(elem_bytes);
  for (int axis = 0; axis < Rank - 1; ++axis) {
    byte_stride[axis] = stride_el[axis] * eb;
  }
  alignas(64) CUtensorMap desc{};
  const auto interleave = CU_TENSOR_MAP_INTERLEAVE_NONE;
  const auto l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  const auto oob_fill = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;
  const CUresult st = encode_fn(
      &desc, dtype, Rank, const_cast<void*>(tensor_ptr),
      global_dim, byte_stride, box_dim, elem_stride,
      interleave, swizzle, l2_promo, oob_fill);
  if (st != CUDA_SUCCESS) {
    fprintf(stderr, "sm90a_fa3 ta: cuTensorMapEncodeTiled(%s) failed: %d\n", label, static_cast<int>(st));
    return false;
  }
  *dst_map = desc;
  return true;
}

// ---------------------------------------------------------------------------
// Self-contained sm_90a PTX helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t sa(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void bar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(sa(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void wait(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "WT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WT_%=;\n}\n"
      :: "r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) {
  asm volatile("barrier.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void load_3d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void load_1d_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void store_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void reduce_add_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ uint64_t gdesc(
    uint32_t saddr, uint32_t lbo_bytes, uint32_t sbo_bytes, uint32_t layout) {
  uint64_t d = static_cast<uint64_t>((saddr >> 4) & 0x3FFFu);
  d |= static_cast<uint64_t>((lbo_bytes >> 4) & 0x3FFFu) << 16;
  d |= static_cast<uint64_t>((sbo_bytes >> 4) & 0x3FFFu) << 32;
  d |= static_cast<uint64_t>(layout & 3u) << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_k64(uint32_t saddr) { return gdesc(saddr, 16, 512, 2); }
__device__ __forceinline__ uint64_t desc_k128(uint32_t saddr) { return gdesc(saddr, 16, 1024, 1); }
__device__ __forceinline__ uint64_t desc_mn64(uint32_t saddr, uint32_t mn_block_bytes) {
  return gdesc(saddr, mn_block_bytes, 512, 2);
}
__device__ __forceinline__ uint64_t desc_mn128(uint32_t saddr, uint32_t mn_block_bytes) {
  return gdesc(saddr, mn_block_bytes, 1024, 1);
}

#define FA3_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define FA3_D16(b) FA3_D8(b), FA3_D8(b+8)
#define FA3_D32(b) FA3_D16(b), FA3_D16(b+16)
#define FA3_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define FA3_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"

template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n8(float (&d)[4], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, %7, %8;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n16(float (&d)[8], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, %11, %12;\n}\n"
      : FA3_D8(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n32(float (&d)[16], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " FA3_L16 ", %16, %17, p, 1, 1, %19, %20;\n}\n"
      : FA3_D16(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n64(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FA3_L32 ", %32, %33, p, 1, 1, %35, %36;\n}\n"
      : FA3_D32(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n32(float (&d)[16], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " FA3_L16 ", {%16,%17,%18,%19}, %20, p, 1, 1, %22;\n}\n"
      : FA3_D16(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}

__device__ __forceinline__ void ldsm_x4(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
}
__device__ __forceinline__ void stsm_x4(
    uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ float2 lds64f(uint32_t saddr) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(saddr) : "memory");
  return v;
}
__device__ __forceinline__ float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
__device__ __forceinline__ float2 bf2f(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ bool isfin_fast(float x) {
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}
// Conflict-free 2x ld.shared.v2.u32 warp-local nonfinite detector across all 64 query rows.
// Zero generic pointer conversion, zero bank conflicts, zero CTA barrier; overlaps QK/dP WGMMA!
// Dead rows in qt_full are sanitized to sL=+FLT_MAX (0x7F7FFFFF, finite; ex2(x - FLT_MAX) == 0.0f
// for all finite BF16 scores/bias since max_bf16 * kScale * kLog2e << FLT_MAX) on live outer rows
// and +Inf (0x7F800000) on dead outer rows, preventing false positives on pad_tail tiles with
// zero extra mask loads or register pressure.
__device__ __forceinline__ bool row_has_nonfin_u64(uint32_t sL_addr, uint32_t sDl_addr, int lane) {
  uint32_t l0, l1, d0, d1;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
               : "=r"(l0), "=r"(l1) : "r"(sL_addr + static_cast<uint32_t>(lane) * 8u) : "memory");
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n"
               : "=r"(d0), "=r"(d1) : "r"(sDl_addr + static_cast<uint32_t>(lane) * 8u) : "memory");
  const bool bad = ((l0 & 0x7F800000u) == 0x7F800000u) || ((l1 & 0x7F800000u) == 0x7F800000u) ||
                   ((d0 & 0x7F800000u) == 0x7F800000u) || ((d1 & 0x7F800000u) == 0x7F800000u);
  return __any_sync(0xFFFFFFFFu, bad) != 0;
}
__device__ __forceinline__ uint4 quad_transpose_m(const uint32_t (&src)[4], int lane) {
  const int t4 = lane & 3;
  uint32_t outw[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int sidx = (t4 - k) & 3, didx = (t4 + k) & 3;
    uint32_t send = src[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) send = (sidx == i) ? src[i] : send;
    const uint32_t recv = __shfl_sync(0xfu << (lane & ~3), send, (lane & ~3) | didx);
#pragma unroll
    for (int i = 0; i < 4; ++i) if (didx == i) outw[i] = recv;
  }
  return make_uint4(outw[0], outw[1], outw[2], outw[3]);
}
__device__ __forceinline__ void load_bias_tile_transposed_f32(
    uint32_t bt_addr, int tq, int tch, float (&dst)[32]) {
#pragma unroll
  for (int blk = 0; blk < 4; ++blk) {
    const int row = blk * 16 + tq;
    const uint32_t swz_off = static_cast<uint32_t>(tch ^ (row & 7)) << 4;
    uint32_t packed[4];
    ldsm_x4_t(bt_addr + static_cast<uint32_t>(row) * 128u + swz_off, packed);
    const int dst_base = blk * 8;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 vals = bf2f(packed[p]);
      dst[dst_base + 2 * p] = vals.x;
      dst[dst_base + 2 * p + 1] = vals.y;
    }
  }
}
__device__ __forceinline__ uint32_t sw64_off(uint32_t base, int row, int c16) {
  return base + static_cast<uint32_t>(row) * 64u + (static_cast<uint32_t>(c16 ^ ((row >> 1) & 3)) << 4);
}
__device__ __forceinline__ void init_mask_bits(
    uint32_t* s_m, int L, const uint8_t* __restrict__ MASK, int tid) {
  if (tid < 32) {
    uint32_t has_dead = 0u;
#pragma unroll 4
    for (int i = 0; i < kMaskWords; ++i) {
      const int idx = i * 32 + tid;
      const bool in_b = (idx < L);
      const bool ok = in_b && (MASK == nullptr || __ldg(MASK + idx) != 0);
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
      const uint32_t v = __ballot_sync(0xFFFFFFFFu, in_b);
      if (m != v) has_dead = 1u;
      if (tid == 0) s_m[i] = m;
    }
    if (tid == 0) s_m[kMaskWords] = has_dead;
  }
}
__device__ __forceinline__ bool mask_bit(const uint32_t* s_m, int idx) {
  return (idx >= 0 && idx < kMaxL) && (((s_m[idx >> 5] >> (idx & 31)) & 1u) != 0u);
}
__device__ __forceinline__ void sanitize_tile64(
    uint8_t* tile_sm, uint32_t m_lo, uint32_t m_hi, int T_) {
  if (T_ < 64) {
    const uint32_t mw = (T_ < 32) ? m_lo : m_hi;
    if (((mw >> (T_ & 31)) & 1u) == 0u) {
      uint4* p = reinterpret_cast<uint4*>(tile_sm + T_ * 64);
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      p[0] = z; p[1] = z; p[2] = z; p[3] = z;
    }
  }
}
// W13B-1: Loop-invariant swizzle-base + batched immediate-offset 32-bit PTX sDB helpers.
// Eliminates generic-pointer raw+(a-sBase) addressing and hides 30-cycle LDS latency.
__device__ __forceinline__ void sdb_st32_ptx(
    uint32_t dbb, uint32_t o00, uint32_t o01, uint32_t o10, uint32_t o11,
    const float (&dp)[32]) {
  const uint32_t b00 = dbb + o00, b01 = dbb + o01, b10 = dbb + o10, b11 = dbb + o11;
  asm("st.shared.f32 [%0 + 0], %1;\n" :: "r"(b00), "f"(dp[0]) : "memory");
  asm("st.shared.f32 [%0 + 0], %1;\n" :: "r"(b01), "f"(dp[1]) : "memory");
  asm("st.shared.f32 [%0 + 0], %1;\n" :: "r"(b10), "f"(dp[2]) : "memory");
  asm("st.shared.f32 [%0 + 0], %1;\n" :: "r"(b11), "f"(dp[3]) : "memory");
  asm("st.shared.f32 [%0 + 1024], %1;\n" :: "r"(b00), "f"(dp[4]) : "memory");
  asm("st.shared.f32 [%0 + 1024], %1;\n" :: "r"(b01), "f"(dp[5]) : "memory");
  asm("st.shared.f32 [%0 + 1024], %1;\n" :: "r"(b10), "f"(dp[6]) : "memory");
  asm("st.shared.f32 [%0 + 1024], %1;\n" :: "r"(b11), "f"(dp[7]) : "memory");
  asm("st.shared.f32 [%0 + 2048], %1;\n" :: "r"(b00), "f"(dp[8]) : "memory");
  asm("st.shared.f32 [%0 + 2048], %1;\n" :: "r"(b01), "f"(dp[9]) : "memory");
  asm("st.shared.f32 [%0 + 2048], %1;\n" :: "r"(b10), "f"(dp[10]) : "memory");
  asm("st.shared.f32 [%0 + 2048], %1;\n" :: "r"(b11), "f"(dp[11]) : "memory");
  asm("st.shared.f32 [%0 + 3072], %1;\n" :: "r"(b00), "f"(dp[12]) : "memory");
  asm("st.shared.f32 [%0 + 3072], %1;\n" :: "r"(b01), "f"(dp[13]) : "memory");
  asm("st.shared.f32 [%0 + 3072], %1;\n" :: "r"(b10), "f"(dp[14]) : "memory");
  asm("st.shared.f32 [%0 + 3072], %1;\n" :: "r"(b11), "f"(dp[15]) : "memory");
  asm("st.shared.f32 [%0 + 4096], %1;\n" :: "r"(b00), "f"(dp[16]) : "memory");
  asm("st.shared.f32 [%0 + 4096], %1;\n" :: "r"(b01), "f"(dp[17]) : "memory");
  asm("st.shared.f32 [%0 + 4096], %1;\n" :: "r"(b10), "f"(dp[18]) : "memory");
  asm("st.shared.f32 [%0 + 4096], %1;\n" :: "r"(b11), "f"(dp[19]) : "memory");
  asm("st.shared.f32 [%0 + 5120], %1;\n" :: "r"(b00), "f"(dp[20]) : "memory");
  asm("st.shared.f32 [%0 + 5120], %1;\n" :: "r"(b01), "f"(dp[21]) : "memory");
  asm("st.shared.f32 [%0 + 5120], %1;\n" :: "r"(b10), "f"(dp[22]) : "memory");
  asm("st.shared.f32 [%0 + 5120], %1;\n" :: "r"(b11), "f"(dp[23]) : "memory");
  asm("st.shared.f32 [%0 + 6144], %1;\n" :: "r"(b00), "f"(dp[24]) : "memory");
  asm("st.shared.f32 [%0 + 6144], %1;\n" :: "r"(b01), "f"(dp[25]) : "memory");
  asm("st.shared.f32 [%0 + 6144], %1;\n" :: "r"(b10), "f"(dp[26]) : "memory");
  asm("st.shared.f32 [%0 + 6144], %1;\n" :: "r"(b11), "f"(dp[27]) : "memory");
  asm("st.shared.f32 [%0 + 7168], %1;\n" :: "r"(b00), "f"(dp[28]) : "memory");
  asm("st.shared.f32 [%0 + 7168], %1;\n" :: "r"(b01), "f"(dp[29]) : "memory");
  asm("st.shared.f32 [%0 + 7168], %1;\n" :: "r"(b10), "f"(dp[30]) : "memory");
  asm("st.shared.f32 [%0 + 7168], %1;\n" :: "r"(b11), "f"(dp[31]) : "memory");
}
__device__ __forceinline__ void sdb_rmw32_bat4_ptx(
    uint32_t dbb, uint32_t o00, uint32_t o01, uint32_t o10, uint32_t o11,
    const float (&dp)[32]) {
  const uint32_t b00 = dbb + o00, b01 = dbb + o01, b10 = dbb + o10, b11 = dbb + o11;
  {
    float f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15;
    asm("ld.shared.f32 %0, [%1 + 0];\n" : "=f"(f0) : "r"(b00) : "memory");
    asm("ld.shared.f32 %0, [%1 + 0];\n" : "=f"(f1) : "r"(b01) : "memory");
    asm("ld.shared.f32 %0, [%1 + 0];\n" : "=f"(f2) : "r"(b10) : "memory");
    asm("ld.shared.f32 %0, [%1 + 0];\n" : "=f"(f3) : "r"(b11) : "memory");
    asm("ld.shared.f32 %0, [%1 + 1024];\n" : "=f"(f4) : "r"(b00) : "memory");
    asm("ld.shared.f32 %0, [%1 + 1024];\n" : "=f"(f5) : "r"(b01) : "memory");
    asm("ld.shared.f32 %0, [%1 + 1024];\n" : "=f"(f6) : "r"(b10) : "memory");
    asm("ld.shared.f32 %0, [%1 + 1024];\n" : "=f"(f7) : "r"(b11) : "memory");
    asm("ld.shared.f32 %0, [%1 + 2048];\n" : "=f"(f8) : "r"(b00) : "memory");
    asm("ld.shared.f32 %0, [%1 + 2048];\n" : "=f"(f9) : "r"(b01) : "memory");
    asm("ld.shared.f32 %0, [%1 + 2048];\n" : "=f"(f10) : "r"(b10) : "memory");
    asm("ld.shared.f32 %0, [%1 + 2048];\n" : "=f"(f11) : "r"(b11) : "memory");
    asm("ld.shared.f32 %0, [%1 + 3072];\n" : "=f"(f12) : "r"(b00) : "memory");
    asm("ld.shared.f32 %0, [%1 + 3072];\n" : "=f"(f13) : "r"(b01) : "memory");
    asm("ld.shared.f32 %0, [%1 + 3072];\n" : "=f"(f14) : "r"(b10) : "memory");
    asm("ld.shared.f32 %0, [%1 + 3072];\n" : "=f"(f15) : "r"(b11) : "memory");
    asm("st.shared.f32 [%0 + 0], %1;\n" :: "r"(b00), "f"(f0 + dp[0]) : "memory");
    asm("st.shared.f32 [%0 + 0], %1;\n" :: "r"(b01), "f"(f1 + dp[1]) : "memory");
    asm("st.shared.f32 [%0 + 0], %1;\n" :: "r"(b10), "f"(f2 + dp[2]) : "memory");
    asm("st.shared.f32 [%0 + 0], %1;\n" :: "r"(b11), "f"(f3 + dp[3]) : "memory");
    asm("st.shared.f32 [%0 + 1024], %1;\n" :: "r"(b00), "f"(f4 + dp[4]) : "memory");
    asm("st.shared.f32 [%0 + 1024], %1;\n" :: "r"(b01), "f"(f5 + dp[5]) : "memory");
    asm("st.shared.f32 [%0 + 1024], %1;\n" :: "r"(b10), "f"(f6 + dp[6]) : "memory");
    asm("st.shared.f32 [%0 + 1024], %1;\n" :: "r"(b11), "f"(f7 + dp[7]) : "memory");
    asm("st.shared.f32 [%0 + 2048], %1;\n" :: "r"(b00), "f"(f8 + dp[8]) : "memory");
    asm("st.shared.f32 [%0 + 2048], %1;\n" :: "r"(b01), "f"(f9 + dp[9]) : "memory");
    asm("st.shared.f32 [%0 + 2048], %1;\n" :: "r"(b10), "f"(f10 + dp[10]) : "memory");
    asm("st.shared.f32 [%0 + 2048], %1;\n" :: "r"(b11), "f"(f11 + dp[11]) : "memory");
    asm("st.shared.f32 [%0 + 3072], %1;\n" :: "r"(b00), "f"(f12 + dp[12]) : "memory");
    asm("st.shared.f32 [%0 + 3072], %1;\n" :: "r"(b01), "f"(f13 + dp[13]) : "memory");
    asm("st.shared.f32 [%0 + 3072], %1;\n" :: "r"(b10), "f"(f14 + dp[14]) : "memory");
    asm("st.shared.f32 [%0 + 3072], %1;\n" :: "r"(b11), "f"(f15 + dp[15]) : "memory");
  }
  {
    float f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15;
    asm("ld.shared.f32 %0, [%1 + 4096];\n" : "=f"(f0) : "r"(b00) : "memory");
    asm("ld.shared.f32 %0, [%1 + 4096];\n" : "=f"(f1) : "r"(b01) : "memory");
    asm("ld.shared.f32 %0, [%1 + 4096];\n" : "=f"(f2) : "r"(b10) : "memory");
    asm("ld.shared.f32 %0, [%1 + 4096];\n" : "=f"(f3) : "r"(b11) : "memory");
    asm("ld.shared.f32 %0, [%1 + 5120];\n" : "=f"(f4) : "r"(b00) : "memory");
    asm("ld.shared.f32 %0, [%1 + 5120];\n" : "=f"(f5) : "r"(b01) : "memory");
    asm("ld.shared.f32 %0, [%1 + 5120];\n" : "=f"(f6) : "r"(b10) : "memory");
    asm("ld.shared.f32 %0, [%1 + 5120];\n" : "=f"(f7) : "r"(b11) : "memory");
    asm("ld.shared.f32 %0, [%1 + 6144];\n" : "=f"(f8) : "r"(b00) : "memory");
    asm("ld.shared.f32 %0, [%1 + 6144];\n" : "=f"(f9) : "r"(b01) : "memory");
    asm("ld.shared.f32 %0, [%1 + 6144];\n" : "=f"(f10) : "r"(b10) : "memory");
    asm("ld.shared.f32 %0, [%1 + 6144];\n" : "=f"(f11) : "r"(b11) : "memory");
    asm("ld.shared.f32 %0, [%1 + 7168];\n" : "=f"(f12) : "r"(b00) : "memory");
    asm("ld.shared.f32 %0, [%1 + 7168];\n" : "=f"(f13) : "r"(b01) : "memory");
    asm("ld.shared.f32 %0, [%1 + 7168];\n" : "=f"(f14) : "r"(b10) : "memory");
    asm("ld.shared.f32 %0, [%1 + 7168];\n" : "=f"(f15) : "r"(b11) : "memory");
    asm("st.shared.f32 [%0 + 4096], %1;\n" :: "r"(b00), "f"(f0 + dp[16]) : "memory");
    asm("st.shared.f32 [%0 + 4096], %1;\n" :: "r"(b01), "f"(f1 + dp[17]) : "memory");
    asm("st.shared.f32 [%0 + 4096], %1;\n" :: "r"(b10), "f"(f2 + dp[18]) : "memory");
    asm("st.shared.f32 [%0 + 4096], %1;\n" :: "r"(b11), "f"(f3 + dp[19]) : "memory");
    asm("st.shared.f32 [%0 + 5120], %1;\n" :: "r"(b00), "f"(f4 + dp[20]) : "memory");
    asm("st.shared.f32 [%0 + 5120], %1;\n" :: "r"(b01), "f"(f5 + dp[21]) : "memory");
    asm("st.shared.f32 [%0 + 5120], %1;\n" :: "r"(b10), "f"(f6 + dp[22]) : "memory");
    asm("st.shared.f32 [%0 + 5120], %1;\n" :: "r"(b11), "f"(f7 + dp[23]) : "memory");
    asm("st.shared.f32 [%0 + 6144], %1;\n" :: "r"(b00), "f"(f8 + dp[24]) : "memory");
    asm("st.shared.f32 [%0 + 6144], %1;\n" :: "r"(b01), "f"(f9 + dp[25]) : "memory");
    asm("st.shared.f32 [%0 + 6144], %1;\n" :: "r"(b10), "f"(f10 + dp[26]) : "memory");
    asm("st.shared.f32 [%0 + 6144], %1;\n" :: "r"(b11), "f"(f11 + dp[27]) : "memory");
    asm("st.shared.f32 [%0 + 7168], %1;\n" :: "r"(b00), "f"(f12 + dp[28]) : "memory");
    asm("st.shared.f32 [%0 + 7168], %1;\n" :: "r"(b01), "f"(f13 + dp[29]) : "memory");
    asm("st.shared.f32 [%0 + 7168], %1;\n" :: "r"(b10), "f"(f14 + dp[30]) : "memory");
    asm("st.shared.f32 [%0 + 7168], %1;\n" :: "r"(b11), "f"(f15 + dp[31]) : "memory");
  }
}
__device__ __forceinline__ float ld_s_f32_ptx(uint32_t addr) {
  float v;
  asm("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ void st_s_f32_ptx(uint32_t addr, float v) {
  asm("st.shared.f32 [%0], %1;\n" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ void sdb_offsets(
    int k_base_t, int t4, uint32_t& o00, uint32_t& o01, uint32_t& o10, uint32_t& o11) {
  const uint32_t k0 = static_cast<uint32_t>(k_base_t), k1 = k0 + 8u;
  const uint32_t h0 = (k0 >> 5) * 8192u + (k0 & 3u) * 4u;
  const uint32_t h1 = (k1 >> 5) * 8192u + (k1 & 3u) * 4u;
  const uint32_t ck0 = (k0 & 31u) >> 2, ck1 = (k1 & 31u) >> 2;
  const uint32_t r0 = static_cast<uint32_t>(2 * t4), r1 = r0 + 1u;
  o00 = h0 + ((ck0 ^ r0) << 4) + r0 * 128u;
  o01 = h0 + ((ck0 ^ r1) << 4) + r1 * 128u;
  o10 = h1 + ((ck1 ^ r0) << 4) + r0 * 128u;
  o11 = h1 + ((ck1 ^ r1) << 4) + r1 * 128u;
}
__device__ __forceinline__ void zero_dead_b_rows(
    unsigned char* raw, uint32_t sB_off, uint32_t qm0, uint32_t qm1, int T) {
  if (T < 64 && (((T < 32 ? qm0 : qm1) >> (T & 31)) & 1u) == 0u) {
    uint4* bp = reinterpret_cast<uint4*>(raw + sB_off + T * 128);
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int j = 0; j < 8; ++j) bp[j] = z;
  }
}

// ===========================================================================
// 1. B2 KR=2, BK=128 (2 WGs, 256 thr, 195 KiB SMEM, 0 B spills, 0 C752x)
//    - Eliminates sDKS stash/reload, double sB ldsm, and __syncthreads_or.
//    - Fuses key mask bit directly into ko0/ko1 outside qt loop.
//    - Conflict-free row_has_nonfin_u64 guards LIVE_NONFIN on BOTH HAS_DEAD=false & true!
// ===========================================================================
namespace fa3_b2_k2 {
constexpr int KR = 2, BQ = 64, QT = 4096, BT = 8192, DB = 16384;
constexpr int KV_ALL = KR * 2 * 2 * QT;         // 32 KiB
constexpr int DB_ALL = 2 * 2 * DB;              // 64 KiB
constexpr int B_ALL  = 2 * 2 * BT;              // 32 KiB
constexpr int DS_ALL = 2 * BT;                  // 16 KiB
constexpr int DQ_ALL = 2 * KR * QT;             // 16 KiB
constexpr int QDO_STG = KR * (2 * QT + 512);    // 17 KiB
constexpr int OFF_KV = 0;
constexpr int OFF_DB = OFF_KV + KV_ALL;
constexpr int OFF_B  = OFF_DB + DB_ALL;
constexpr int OFF_DS = OFF_B  + B_ALL;
constexpr int OFF_DQ = OFF_DS + DS_ALL;
constexpr int OFF_QDO = OFF_DQ + DQ_ALL;
constexpr int OFF_BAR = OFF_QDO + ((2 * QDO_STG + 1023) & ~1023);
constexpr int SMEM = OFF_BAR + 1024;            // 195 KiB <= 227 KiB (no sDKS needed!)
static_assert(SMEM <= kMaxSmem, "fa3_b2_k2 exceeds SMEM");
static_assert(256 + (kMaskWords + 1) * 4 <= 1024, "fa3_b2_k2 s_m exceeds OFF_BAR reserve");
}  // namespace fa3_b2_k2

template <int QT_TAIL, bool HAS_DEAD = false>
__global__ void __launch_bounds__(256, 1) fa3_b2_kr2_bk128_kernel(
    int L, int lse_ld, int kg_total, int qt_full, int rem_q, int ntasks,
    float scl, float scale,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_d,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_db,
    const __grid_constant__ CUtensorMap tma_dq,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK,
    bf* __restrict__ DK,
    bf* __restrict__ DV) {
  using namespace fa3_b2_k2;
  constexpr bool HAS_TAIL = (QT_TAIL > 0);
  const int qt_total = qt_full + (HAS_TAIL ? 1 : 0);

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  auto sK  = [&](int r, int w) { return sBase + OFF_KV + (r * 2 + w) * 2 * QT; };
  auto sV  = [&](int r, int w) { return sK(r, w) + QT; };
  auto sDB = [&](int w, int d) { return sBase + OFF_DB + (w * 2 + d) * DB; };
  auto sB  = [&](int w, int d) { return sBase + OFF_B  + (w * 2 + d) * BT; };
  auto sDS = [&](int w)        { return sBase + OFF_DS + w * BT; };
  auto sDQ = [&](int d, int r) { return sBase + OFF_DQ + (d * KR + r) * QT; };
  auto sQ  = [&](int s, int r) { return sBase + OFF_QDO + s * QDO_STG + r * (2 * QT + 512); };
  auto sD  = [&](int s, int r) { return sQ(s, r) + QT; };
  auto sL  = [&](int s, int r) { return sQ(s, r) + 2 * QT; };
  auto sDl = [&](int s, int r) { return sL(s, r) + 256; };
  const uint32_t bar0 = sBase + OFF_BAR;
  const uint32_t kvf = bar0;
  auto qdf = [&](int s) { return bar0 + 8u * (1 + s); };
  auto bfb = [&](int w, int d) { return bar0 + 8u * (3 + w * 2 + d); };
  uint32_t* s_m = HAS_DEAD ? reinterpret_cast<uint32_t*>(raw + (OFF_BAR + 256u)) : nullptr;

  const int tid = threadIdx.x, w = tid >> 7, T = tid & 127;
  const int wi = T >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const int st_r = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), st_c8 = lane >> 4;
  const int k_base_t = 16 * wi + g8;
  uint32_t db_o00, db_o01, db_o10, db_o11;
  sdb_offsets(k_base_t, t4, db_o00, db_o01, db_o10, db_o11);

  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    for (int i = 0; i < 7; ++i) bar_init(bars + i, 1);
    bar_init_fence();
  }
  tc2::trunk::l2_pdl::pdl_wait();
  if constexpr (HAS_DEAD) init_mask_bits(s_m, L, MASK, tid);
  __syncthreads();
  const bool has_dead = HAS_DEAD && (s_m[kMaskWords] != 0u);

  int kv_ph = 0, q_ph0 = 0, q_ph1 = 0, b_ph0 = 0, b_ph1 = 0;
  bool db_in0 = false, db_in1 = false, dq_in0 = false, dq_in1 = false;

  auto fire_qd = [&](int g, int h, int qt, int s) __attribute__((always_inline)) {
    if (tid == 0) {
      const int qlen = min(BQ, L - qt * BQ);
      const uint32_t lb = static_cast<uint32_t>(((qlen + 3) & ~3) * 4);
      expect_tx(qdf(s), static_cast<uint32_t>(KR * (2 * QT + 2 * lb)));
      for (int r = 0; r < KR; ++r) {
        const int n = min(g * KR + r, L - 1);
        load_3d(&tma_q, sQ(s, r), qdf(s), h * D, qt * BQ, n);
        load_3d(&tma_d, sD(s, r), qdf(s), h * D, qt * BQ, n);
        const long li = (static_cast<long>(n) * NH + h) * lse_ld + qt * BQ;
        load_1d_bulk(sL(s, r), LSE + li, lb, qdf(s));
        load_1d_bulk(sDl(s, r), DELTA + li, lb, qdf(s));
      }
    }
  };
  auto fire_b = [&](int h, int kt, int qt, int d) __attribute__((always_inline)) {
    if (T == 0 && kt * 64 < L) {
      expect_tx(bfb(w, d), BT);
      load_3d(&tma_b, sB(w, d), bfb(w, d), kt * 64, qt * BQ, h);
    }
  };

  for (int t = static_cast<int>(blockIdx.x); t < ntasks; t += static_cast<int>(gridDim.x)) {
    const int kg = t % kg_total, rr = t / kg_total, h = rr % NH, g = rr / NH;
    const int kt = kg * 2 + w;
    const bool has_k = (kt * 64 < L);
    const int kv_valid = has_k ? min(64, L - kt * 64) : 0;
    const int two_k = (kv_valid > 32) ? 1 : 0;
    const bool rl0 = HAS_DEAD ? (!has_dead || mask_bit(s_m, g * KR)) : true;
    const bool rl1 = (g * KR + 1 < L) && (!HAS_DEAD || !has_dead || mask_bit(s_m, g * KR + 1));
    const bool ko0 = (k_base_t < kv_valid) && (!HAS_DEAD || !has_dead || mask_bit(s_m, kt * 64 + k_base_t));
    const bool ko1 = (k_base_t + 8 < kv_valid) && (!HAS_DEAD || !has_dead || mask_bit(s_m, kt * 64 + k_base_t + 8));

    if constexpr (HAS_DEAD) {
      if (__builtin_expect(!rl0 && !rl1, 0)) {
        if (has_k) {
          for (int r = 0; r < KR; ++r) {
            const int n = g * KR + r;
            if (n >= L) continue;
            const int k0 = kt * 64 + k_base_t;
            const long rbase = static_cast<long>(n) * L + k0;
            for (int hf = 0; hf < 2; ++hf) {
              if (k0 + 8 * hf >= L) continue;
              const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
              *reinterpret_cast<uint4*>(DK + off) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(DV + off) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        continue;
      }
    }

    if (tid == 0) {
      expect_tx(kvf, KV_ALL);
      for (int r = 0; r < KR; ++r) {
        const int n = min(g * KR + r, L - 1);
        for (int ww = 0; ww < 2; ++ww) {
          const int kk = min(kg * 2 + ww, (L - 1) / 64);
          load_3d(&tma_k, sK(r, ww), kvf, h * D, kk * 64, n);
          load_3d(&tma_v, sV(r, ww), kvf, h * D, kk * 64, n);
        }
      }
    }
    fire_qd(g, h, 0, 0);
    fire_b(h, kt, 0, 0);
    wait(kvf, kv_ph); kv_ph ^= 1;
    if constexpr (HAS_DEAD) {
      if (__builtin_expect(has_dead && has_k, 0)) {
        const uint32_t m0 = s_m[2 * kt], m1 = s_m[2 * kt + 1];
        if (!rl0 || !rl1 || (m0 & m1) != 0xFFFFFFFFu) {
          for (int r = 0; r < KR; ++r) {
            const bool rl = r ? rl1 : rl0;
            sanitize_tile64(raw + (sK(r, w) - sBase), rl ? m0 : 0u, rl ? m1 : 0u, T);
            sanitize_tile64(raw + (sV(r, w) - sBase), rl ? m0 : 0u, rl ? m1 : 0u, T);
          }
          fence_proxy_async();
          named_sync(1 + w, 128);
        }
      }
    }

    float dk[2][16] = {}, dv[2][16] = {};

    for (int qt = 0; qt < qt_full; ++qt) {
      const int ds = qt & 1, nds = ds ^ 1;
      wait(qdf(ds), ds ? q_ph1 : q_ph0);
      if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
      if (has_k) {
        wait(bfb(w, ds), ds ? b_ph1 : b_ph0);
        if (ds) b_ph1 ^= 1; else b_ph0 ^= 1;
      }
      if constexpr (HAS_DEAD) {
        const uint32_t qm0 = s_m[2 * qt], qm1 = s_m[2 * qt + 1];
        if (__builtin_expect(has_dead && (!rl0 || !rl1 || (qm0 & qm1) != 0xFFFFFFFFu), 0)) {
          const bool rl = w ? rl1 : rl0;
          sanitize_tile64(raw + (sQ(ds, w) - sBase), rl ? qm0 : 0u, rl ? qm1 : 0u, T);
          sanitize_tile64(raw + (sD(ds, w) - sBase), rl ? qm0 : 0u, rl ? qm1 : 0u, T);
          if (T < 64) {
            float* slp = reinterpret_cast<float*>(raw + (sL(ds, w) - sBase));
            float* sdp = reinterpret_cast<float*>(raw + (sDl(ds, w) - sBase));
            const bool qok = rl && ((((T < 32 ? qm0 : qm1) >> (T & 31)) & 1u) != 0u);
            if (!qok) { slp[T] = __int_as_float(rl ? 0x7f7fffff : 0x7f800000); sdp[T] = 0.f; }
          }
          if (has_k) zero_dead_b_rows(raw, sB(w, ds) - sBase, qm0, qm1, T);
          fence_proxy_async();
          __syncthreads();
        }
      }
      if (qt + 1 < qt_total) { fire_qd(g, h, qt + 1, nds); fire_b(h, kt, qt + 1, nds); }
      if ((ds ? db_in1 : db_in0) && T == 0) bulk_wait_read<0>();
      if ((ds ? dq_in1 : dq_in0) && tid == 0) bulk_wait_read<0>();
      named_sync(1 + w, 128);

      const uint32_t bt = sB(w, ds), dbb = sDB(w, ds), dsw = sDS(w);
      float dq_out[2][16];
      if (has_k) {
        float st0[32], dp0[32], st1[32], dp1[32], b_reg[32];
#pragma unroll
        for (int i2 = 0; i2 < 4; ++i2) {
          const int qr = 16 * i2 + tq; uint32_t r4[4];
          ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
          const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
          b_reg[8 * i2 + 0] = a0.x; b_reg[8 * i2 + 1] = a0.y; b_reg[8 * i2 + 2] = a1.x; b_reg[8 * i2 + 3] = a1.y;
          b_reg[8 * i2 + 4] = a2.x; b_reg[8 * i2 + 5] = a2.y; b_reg[8 * i2 + 6] = a3.x; b_reg[8 * i2 + 7] = a3.y;
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) st0[i] = b_reg[i];
        wg_fence();
        mma_ss_n64<0, 0>(st0, desc_k64(sK(0, w)), desc_k64(sQ(ds, 0)), 1u);
        mma_ss_n64<0, 0>(st0, desc_k64(sK(0, w) + 32), desc_k64(sQ(ds, 0) + 32), 1u);
        mma_ss_n64<0, 0>(dp0, desc_k64(sV(0, w)), desc_k64(sD(ds, 0)), 0u);
        mma_ss_n64<0, 0>(dp0, desc_k64(sV(0, w) + 32), desc_k64(sD(ds, 0) + 32), 1u);
        wg_commit();
#pragma unroll
        for (int i = 0; i < 32; ++i) st1[i] = b_reg[i];
        wg_fence();
        mma_ss_n64<0, 0>(st1, desc_k64(sK(1, w)), desc_k64(sQ(ds, 1)), 1u);
        mma_ss_n64<0, 0>(st1, desc_k64(sK(1, w) + 32), desc_k64(sQ(ds, 1) + 32), 1u);
        mma_ss_n64<0, 0>(dp1, desc_k64(sV(1, w)), desc_k64(sD(ds, 1)), 0u);
        mma_ss_n64<0, 0>(dp1, desc_k64(sV(1, w) + 32), desc_k64(sD(ds, 1) + 32), 1u);
        wg_commit();
        // Zero-barrier conflict-free nonfinite scan overlapped behind QK/dP WGMMA latency.
        const bool bad0 = row_has_nonfin_u64(sL(ds, 0), sDl(ds, 0), lane);
        const bool bad1 = row_has_nonfin_u64(sL(ds, 1), sDl(ds, 1), lane);
        wg_wait<1>();

        uint32_t pa0[16], sa0[16];
        if (__builtin_expect(!bad0, 1)) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 0) + c0 * 4), dl = lds64f(sDl(ds, 0) + c0 * 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = (e & 2) ? ko1 : ko0;
              const float pr = ok ? ex2f(fmaf(st0[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st0[4 * i + e] = pr;
              dp0[4 * i + e] = (pr != 0.f) ? (pr * (dp0[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 0) + c0 * 4), dl = lds64f(sDl(ds, 0) + c0 * 4);
            const bool lf0 = isfin_fast(ls.x), lf1 = isfin_fast(ls.y);
            const bool df0 = isfin_fast(dl.x), df1 = isfin_fast(dl.y);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = ((e & 2) ? ko1 : ko0) && ((e & 1) ? lf1 : lf0);
              const bool ds_ok = ok && ((e & 1) ? df1 : df0);
              const float pr = ok ? ex2f(fmaf(st0[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st0[4 * i + e] = pr;
              dp0[4 * i + e] = (ds_ok && pr != 0.f) ? (pr * (dp0[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
        }
        sdb_st32_ptx(dbb, db_o00, db_o01, db_o10, db_o11, dp0);
#pragma unroll
        for (int i = 0; i < 16; ++i) { pa0[i] = pack2(st0[2 * i], st0[2 * i + 1]); sa0[i] = pack2(dp0[2 * i] * scale, dp0[2 * i + 1] * scale); }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4), sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t ap[4] = {pa0[4 * kk], pa0[4 * kk + 1], pa0[4 * kk + 2], pa0[4 * kk + 3]};
          uint32_t as[4] = {sa0[4 * kk], sa0[4 * kk + 1], sa0[4 * kk + 2], sa0[4 * kk + 3]};
          mma_rs_n32<1>(dv[0], ap, desc_mn64(sD(ds, 0) + kk * 1024, QT), 1u);
          mma_rs_n32<1>(dk[0], as, desc_mn64(sQ(ds, 0) + kk * 1024, QT), 1u);
        }
        wg_commit(); fence_proxy_async(); named_sync(1 + w, 128); wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_ss_n32<1, 1>(dq_out[0], desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(0, w) + kk * 1024, QT), kk ? 1u : 0u);
        wg_commit(); wg_wait<2>();

        uint32_t pa1[16], sa1[16];
        if (__builtin_expect(!bad1, 1)) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 1) + c0 * 4), dl = lds64f(sDl(ds, 1) + c0 * 4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = (e & 2) ? ko1 : ko0;
              const float pr = ok ? ex2f(fmaf(st1[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st1[4 * i + e] = pr;
              dp1[4 * i + e] = (pr != 0.f) ? (pr * (dp1[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = lds64f(sL(ds, 1) + c0 * 4), dl = lds64f(sDl(ds, 1) + c0 * 4);
            const bool lf0 = isfin_fast(ls.x), lf1 = isfin_fast(ls.y);
            const bool df0 = isfin_fast(dl.x), df1 = isfin_fast(dl.y);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool ok = ((e & 2) ? ko1 : ko0) && ((e & 1) ? lf1 : lf0);
              const bool ds_ok = ok && ((e & 1) ? df1 : df0);
              const float pr = ok ? ex2f(fmaf(st1[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st1[4 * i + e] = pr;
              dp1[4 * i + e] = (ds_ok && pr != 0.f) ? (pr * (dp1[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
        }
        if (__builtin_expect(rl1, 1)) {
          sdb_rmw32_bat4_ptx(dbb, db_o00, db_o01, db_o10, db_o11, dp1);
        }
        fence_proxy_async(); named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&tma_db, dbb, kt * 64, qt * BQ, h);
          if (two_k) reduce_add_3d(&tma_db, dbb + 8192, kt * 64 + 32, qt * BQ, h);
          bulk_commit();
        }
        if (ds) db_in1 = true; else db_in0 = true;
#pragma unroll
        for (int i = 0; i < 16; ++i) { pa1[i] = pack2(st1[2 * i], st1[2 * i + 1]); sa1[i] = pack2(dp1[2 * i] * scale, dp1[2 * i + 1] * scale); }
        wg_wait<0>();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          stsm_x4(dsw + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4), sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t ap[4] = {pa1[4 * kk], pa1[4 * kk + 1], pa1[4 * kk + 2], pa1[4 * kk + 3]};
          uint32_t as[4] = {sa1[4 * kk], sa1[4 * kk + 1], sa1[4 * kk + 2], sa1[4 * kk + 3]};
          mma_rs_n32<1>(dv[1], ap, desc_mn64(sD(ds, 1) + kk * 1024, QT), 1u);
          mma_rs_n32<1>(dk[1], as, desc_mn64(sQ(ds, 1) + kk * 1024, QT), 1u);
        }
        wg_commit(); fence_proxy_async(); named_sync(1 + w, 128); wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_ss_n32<1, 1>(dq_out[1], desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(1, w) + kk * 1024, QT), kk ? 1u : 0u);
        wg_commit(); wg_wait<0>();
      } else {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int i = 0; i < 16; ++i) dq_out[r][i] = 0.f;
      }

      if (w == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int i2 = 0; i2 < 2; ++i2)
            stsm_x4(sw64_off(sDQ(ds, r), st_r, 2 * i2 + st_c8),
                    pack2(dq_out[r][8 * i2 + 0], dq_out[r][8 * i2 + 1]),
                    pack2(dq_out[r][8 * i2 + 2], dq_out[r][8 * i2 + 3]),
                    pack2(dq_out[r][8 * i2 + 4], dq_out[r][8 * i2 + 5]),
                    pack2(dq_out[r][8 * i2 + 6], dq_out[r][8 * i2 + 7]));
      }
      __syncthreads();
      if (w == 1 && has_k) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int i2 = 0; i2 < 2; ++i2) {
            uint32_t old[4]; ldsm_x4(sw64_off(sDQ(ds, r), st_r, 2 * i2 + st_c8), old);
            const float2 a0 = bf2f(old[0]), a1 = bf2f(old[1]), a2 = bf2f(old[2]), a3 = bf2f(old[3]);
            stsm_x4(sw64_off(sDQ(ds, r), st_r, 2 * i2 + st_c8),
                    pack2(a0.x + dq_out[r][8 * i2 + 0], a0.y + dq_out[r][8 * i2 + 1]),
                    pack2(a1.x + dq_out[r][8 * i2 + 2], a1.y + dq_out[r][8 * i2 + 3]),
                    pack2(a2.x + dq_out[r][8 * i2 + 4], a2.y + dq_out[r][8 * i2 + 5]),
                    pack2(a3.x + dq_out[r][8 * i2 + 6], a3.y + dq_out[r][8 * i2 + 7]));
          }
      }
      fence_proxy_async(); __syncthreads();
      if (tid == 0) {
        if (rl0) reduce_add_3d(&tma_dq, sDQ(ds, 0), h * D, qt * BQ, g * KR);
        if (rl1) reduce_add_3d(&tma_dq, sDQ(ds, 1), h * D, qt * BQ, g * KR + 1);
        bulk_commit();
      }
      if (ds) dq_in1 = true; else dq_in0 = true;
    }

    // Single trailing Q tile: QT_TAIL in {8, 16, 64}.
    if constexpr (HAS_TAIL) {
      const int qt = qt_full, ds = qt & 1, q_valid = rem_q;
      wait(qdf(ds), ds ? q_ph1 : q_ph0);
      if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
      if (has_k) {
        wait(bfb(w, ds), ds ? b_ph1 : b_ph0);
        if (ds) b_ph1 ^= 1; else b_ph0 ^= 1;
      }
      const uint32_t qm0 = HAS_DEAD ? s_m[2 * qt] : 0xFFFFFFFFu;
      const uint32_t qm1 = HAS_DEAD ? s_m[2 * qt + 1] : 0xFFFFFFFFu;
      if constexpr (HAS_DEAD) {
        if (__builtin_expect(has_dead && (!rl0 || !rl1 || (qm0 & qm1) != 0xFFFFFFFFu), 0)) {
          const bool rl = w ? rl1 : rl0;
          sanitize_tile64(raw + (sQ(ds, w) - sBase), rl ? qm0 : 0u, rl ? qm1 : 0u, T);
          sanitize_tile64(raw + (sD(ds, w) - sBase), rl ? qm0 : 0u, rl ? qm1 : 0u, T);
          if (T < 64) {
            float* slp = reinterpret_cast<float*>(raw + (sL(ds, w) - sBase));
            float* sdp = reinterpret_cast<float*>(raw + (sDl(ds, w) - sBase));
            const bool qok = rl && ((((T < 32 ? qm0 : qm1) >> (T & 31)) & 1u) != 0u);
            if (!qok) { slp[T] = __int_as_float(rl ? 0x7f7fffff : 0x7f800000); sdp[T] = 0.f; }
          }
          if (has_k) zero_dead_b_rows(raw, sB(w, ds) - sBase, qm0, qm1, T);
          fence_proxy_async();
          __syncthreads();
        }
      }
      if ((ds ? db_in1 : db_in0) && T == 0) bulk_wait_read<0>();
      if ((ds ? dq_in1 : dq_in0) && tid == 0) bulk_wait_read<0>();
      named_sync(1 + w, 128);
      float dq_out[2][16] = {};
      if (has_k) {
        constexpr int NT = QT_TAIL, NE = NT / 2, NI2 = (NT + 15) / 16;
        constexpr int NKK = (NT == 64) ? 4 : 1;
        const uint32_t bt = sB(w, ds), bt_pa = sB(w, ds ^ 1), dbb = sDB(w, ds), dsw = sDS(w);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const bool rl = r ? rl1 : rl0;
          float st_[NE], dp[NE];
#pragma unroll
          for (int i2 = 0; i2 < NI2; ++i2) {
            const int qr = 16 * i2 + tq; uint32_t r4[4];
            ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
            const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
            st_[8 * i2] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
            if constexpr (NT > 8) {
              st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
            }
          }
          wg_fence();
          if constexpr (NT == 8) {
            mma_ss_n8<0, 0>(st_, desc_k64(sK(r, w)), desc_k64(sQ(ds, r)), 1u);
            mma_ss_n8<0, 0>(st_, desc_k64(sK(r, w) + 32), desc_k64(sQ(ds, r) + 32), 1u);
            mma_ss_n8<0, 0>(dp, desc_k64(sV(r, w)), desc_k64(sD(ds, r)), 0u);
            mma_ss_n8<0, 0>(dp, desc_k64(sV(r, w) + 32), desc_k64(sD(ds, r) + 32), 1u);
          } else if constexpr (NT == 16) {
            mma_ss_n16<0, 0>(st_, desc_k64(sK(r, w)), desc_k64(sQ(ds, r)), 1u);
            mma_ss_n16<0, 0>(st_, desc_k64(sK(r, w) + 32), desc_k64(sQ(ds, r) + 32), 1u);
            mma_ss_n16<0, 0>(dp, desc_k64(sV(r, w)), desc_k64(sD(ds, r)), 0u);
            mma_ss_n16<0, 0>(dp, desc_k64(sV(r, w) + 32), desc_k64(sD(ds, r) + 32), 1u);
          } else {
            mma_ss_n64<0, 0>(st_, desc_k64(sK(r, w)), desc_k64(sQ(ds, r)), 1u);
            mma_ss_n64<0, 0>(st_, desc_k64(sK(r, w) + 32), desc_k64(sQ(ds, r) + 32), 1u);
            mma_ss_n64<0, 0>(dp, desc_k64(sV(r, w)), desc_k64(sD(ds, r)), 0u);
            mma_ss_n64<0, 0>(dp, desc_k64(sV(r, w) + 32), desc_k64(sD(ds, r) + 32), 1u);
          }
          wg_commit(); wg_wait<0>();
#pragma unroll
          for (int kk = 0; kk < NKK; ++kk) {
            uint32_t pa4[4] = {}, sa4[4] = {};
            const int jlim = (NT == 8) ? 1 : 2;
#pragma unroll
            for (int j = 0; j < jlim; ++j) {
              const int i = 2 * kk + j, c0 = 8 * i + 2 * t4;
              const float2 ls = (c0 < q_valid) ? lds64f(sL(ds, r) + c0 * 4) : make_float2(0.f, 0.f);
              const float2 dl = (c0 < q_valid) ? lds64f(sDl(ds, r) + c0 * 4) : make_float2(0.f, 0.f);
              const uint32_t qmw = (i < 4) ? qm0 : qm1;
              const bool b0 = rl && (c0 < q_valid) && (!HAS_DEAD || (((qmw >> (c0 & 31)) & 1u) != 0u)) && isfin_fast(ls.x);
              const bool b1 = rl && (c0 + 1 < q_valid) && (!HAS_DEAD || (((qmw >> ((c0 + 1) & 31)) & 1u) != 0u)) && isfin_fast(ls.y);
              const bool df0 = isfin_fast(dl.x), df1 = isfin_fast(dl.y);
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const bool ok = ((e & 2) ? ko1 : ko0) && ((e & 1) ? b1 : b0);
                const bool ds_ok = ok && ((e & 1) ? df1 : df0);
                const float pr = ok ? ex2f(fmaf(st_[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
                st_[4 * i + e] = pr;
                dp[4 * i + e] = (ds_ok && pr != 0.f) ? (pr * (dp[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
              }
              {
                const int ib = i * 1024;
                const uint32_t p00 = dbb + db_o00 + ib, p01 = dbb + db_o01 + ib;
                const uint32_t p10 = dbb + db_o10 + ib, p11 = dbb + db_o11 + ib;
                const float x00 = r ? ld_s_f32_ptx(p00) : 0.f;
                const float x01 = r ? ld_s_f32_ptx(p01) : 0.f;
                const float x10 = r ? ld_s_f32_ptx(p10) : 0.f;
                const float x11 = r ? ld_s_f32_ptx(p11) : 0.f;
                st_s_f32_ptx(p00, x00 + dp[4 * i + 0]);
                st_s_f32_ptx(p01, x01 + dp[4 * i + 1]);
                st_s_f32_ptx(p10, x10 + dp[4 * i + 2]);
                st_s_f32_ptx(p11, x11 + dp[4 * i + 3]);
              }
              pa4[2 * j + 0] = pack2(st_[4 * i + 0], st_[4 * i + 1]);
              pa4[2 * j + 1] = pack2(st_[4 * i + 2], st_[4 * i + 3]);
              sa4[2 * j + 0] = pack2(dp[4 * i + 0] * scale, dp[4 * i + 1] * scale);
              sa4[2 * j + 1] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
            }
            const uint32_t sm_off = st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4);
            stsm_x4(bt_pa + sm_off, pa4[0], pa4[1], pa4[2], pa4[3]);
            stsm_x4(dsw + sm_off, sa4[0], sa4[1], sa4[2], sa4[3]);
          }
          fence_proxy_async(); named_sync(1 + w, 128);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < NKK; ++kk) {
            mma_ss_n32<0, 1>(dv[r], desc_k128(bt_pa + kk * 32), desc_mn64(sD(ds, r) + kk * 1024, QT), 1u);
            mma_ss_n32<0, 1>(dk[r], desc_k128(dsw + kk * 32), desc_mn64(sQ(ds, r) + kk * 1024, QT), 1u);
          }
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            mma_ss_n32<1, 1>(dq_out[r], desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(r, w) + kk * 1024, QT), kk ? 1u : 0u);
          wg_commit(); wg_wait<0>();
        }
        fence_proxy_async(); named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&tma_db, dbb, kt * 64, qt * BQ, h);
          if (two_k) reduce_add_3d(&tma_db, dbb + 8192, kt * 64 + 32, qt * BQ, h);
          bulk_commit();
        }
        if (ds) db_in1 = true; else db_in0 = true;
      }
      if (w == 0) {
        const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
        const bool qv0 = (q0 < L), qv1 = (q1 < L);
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int i2 = 0; i2 < 2; ++i2)
            stsm_x4(sw64_off(sDQ(ds, r), st_r, 2 * i2 + st_c8),
                    qv0 ? pack2(dq_out[r][8 * i2], dq_out[r][8 * i2 + 1]) : 0u,
                    qv1 ? pack2(dq_out[r][8 * i2 + 2], dq_out[r][8 * i2 + 3]) : 0u,
                    qv0 ? pack2(dq_out[r][8 * i2 + 4], dq_out[r][8 * i2 + 5]) : 0u,
                    qv1 ? pack2(dq_out[r][8 * i2 + 6], dq_out[r][8 * i2 + 7]) : 0u);
      }
      __syncthreads();
      if (w == 1 && has_k) {
        const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
        const bool qv0 = (q0 < L), qv1 = (q1 < L);
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int i2 = 0; i2 < 2; ++i2) {
            uint32_t old[4]; ldsm_x4(sw64_off(sDQ(ds, r), st_r, 2 * i2 + st_c8), old);
            const float2 a0 = bf2f(old[0]), a1 = bf2f(old[1]), a2 = bf2f(old[2]), a3 = bf2f(old[3]);
            stsm_x4(sw64_off(sDQ(ds, r), st_r, 2 * i2 + st_c8),
                    qv0 ? pack2(a0.x + dq_out[r][8 * i2], a0.y + dq_out[r][8 * i2 + 1]) : 0u,
                    qv1 ? pack2(a1.x + dq_out[r][8 * i2 + 2], a1.y + dq_out[r][8 * i2 + 3]) : 0u,
                    qv0 ? pack2(a2.x + dq_out[r][8 * i2 + 4], a2.y + dq_out[r][8 * i2 + 5]) : 0u,
                    qv1 ? pack2(a3.x + dq_out[r][8 * i2 + 6], a3.y + dq_out[r][8 * i2 + 7]) : 0u);
          }
      }
      fence_proxy_async(); __syncthreads();
      if (tid == 0) {
        if (rl0) reduce_add_3d(&tma_dq, sDQ(ds, 0), h * D, qt * BQ, g * KR);
        if (rl1) reduce_add_3d(&tma_dq, sDQ(ds, 1), h * D, qt * BQ, g * KR + 1);
        bulk_commit();
      }
      if (ds) dq_in1 = true; else dq_in0 = true;
    }

    if (has_k) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int n = g * KR + r;
        if (n >= L) continue;
        const bool rl = r ? rl1 : rl0;
        const int k0 = kt * 64 + k_base_t;
        const long rbase = static_cast<long>(n) * L + k0;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kc = k0 + 8 * hf;
          if (kc >= L) continue;
          const bool kl = rl && (hf ? ko1 : ko0);
          uint32_t ink[4], inv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            ink[i] = kl ? pack2(dk[r][4 * i + 2 * hf], dk[r][4 * i + 2 * hf + 1]) : 0u;
            inv[i] = kl ? pack2(dv[r][4 * i + 2 * hf], dv[r][4 * i + 2 * hf + 1]) : 0u;
          }
          const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
          *reinterpret_cast<uint4*>(DK + off) = quad_transpose_m(ink, lane);
          *reinterpret_cast<uint4*>(DV + off) = quad_transpose_m(inv, lane);
        }
      }
    }
    __syncthreads();
  }
  if ((db_in0 || db_in1 || dq_in0 || dq_in1) && T == 0) bulk_wait_read<0>();
  __syncthreads();
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// ===========================================================================
// 2. B2 KR=1, BK=256 (L <= 256, kg_total == 1 ONLY, DIRECT_DQ = true!)
//    4 WGs (512 thr/SM, 128 regs, 219 KiB SMEM incl. sDKS) -> ZERO dQ atomics, ZERO dq_out memset,
//    Q/K/V/dO read 1x! Uses pure-SS WGMMA for dV (via dead sB(w)), dK & dQ (via sDS(w))
//    so pa[16] and sa_[16] take 0 registers -> 0 B spills across ALL variants!
// ===========================================================================
namespace fa3_b2_k1 {
constexpr int BQ = 64, QT = 4096, BT = 8192, DB = 16384;
constexpr int KV_ALL = 4 * 2 * QT;          // 32 KiB
constexpr int B_ALL  = 4 * BT;              // 32 KiB
constexpr int DS_ALL = 4 * BT;              // 32 KiB
constexpr int DB_ALL = 4 * DB;              // 64 KiB
constexpr int DQ_ALL = 2 * QT;              // 8 KiB
constexpr int QDO_STG = 2 * QT + 512;       // 8.5 KiB
constexpr int OFF_KV = 0;
constexpr int OFF_B  = OFF_KV + KV_ALL;
constexpr int OFF_DS = OFF_B  + B_ALL;
constexpr int OFF_DB = OFF_DS + DS_ALL;
constexpr int OFF_DQ = OFF_DB + DB_ALL;
constexpr int OFF_QDO = OFF_DQ + DQ_ALL;
constexpr int OFF_BAR = OFF_QDO + ((2 * QDO_STG + 1023) & ~1023);
constexpr int OFF_DKS = OFF_BAR + 2048;     // 187 KiB
constexpr int DKS_ALL = 4 * 128 * 16 * 4;   // 32 KiB (dk[16] scratch for 0-spill HAS_DEAD/QT_TAIL)
constexpr int SMEM = OFF_DKS + DKS_ALL;     // 219 KiB <= 227 KiB
static_assert(SMEM <= kMaxSmem, "fa3_b2_k1 exceeds SMEM");
static_assert(256 + (kMaskWords + 1) * 4 <= 2048, "fa3_b2_k1 s_m exceeds OFF_BAR reserve");
}  // namespace fa3_b2_k1

template <int QT_TAIL, bool HAS_DEAD = false>
__global__ void __launch_bounds__(512, 1) fa3_b2_kr1_bk256_kernel(
    int L, int lse_ld, int qt_full, int rem_q, int ntasks,
    float scl, float scale,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_d,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_db,
    const __grid_constant__ CUtensorMap tma_dq,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK,
    bf* __restrict__ DK,
    bf* __restrict__ DV,
    bf* __restrict__ DQ_RAW) {
  using namespace fa3_b2_k1;
  constexpr bool HAS_TAIL = (QT_TAIL > 0);
  const int qt_total = qt_full + (HAS_TAIL ? 1 : 0);

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  auto sK  = [&](int w) { return sBase + OFF_KV + w * 2 * QT; };
  auto sV  = [&](int w) { return sK(w) + QT; };
  auto sB  = [&](int w) { return sBase + OFF_B  + w * BT; };
  auto sDS = [&](int w) { return sBase + OFF_DS + w * BT; };
  auto sDB = [&](int w) { return sBase + OFF_DB + w * DB; };
  auto sDQ = [&](int d) { return sBase + OFF_DQ + d * QT; };
  auto sQ  = [&](int s) { return sBase + OFF_QDO + s * QDO_STG; };
  auto sD  = [&](int s) { return sQ(s) + QT; };
  auto sL  = [&](int s) { return sQ(s) + 2 * QT; };
  auto sDl = [&](int s) { return sL(s) + 256; };
  const uint32_t bar0 = sBase + OFF_BAR;
  const uint32_t kvf = bar0;
  auto qdf = [&](int s) { return bar0 + 8u * (1 + s); };
  auto bfb = [&](int w) { return bar0 + 8u * (3 + w); };
  uint32_t* s_m = HAS_DEAD ? reinterpret_cast<uint32_t*>(raw + (OFF_BAR + 256u)) : nullptr;

  const int tid = threadIdx.x, w = tid >> 7, T = tid & 127;
  const int wi = T >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const int st_r = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), st_c8 = lane >> 4;
  const int k_base_t = 16 * wi + g8;

  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    for (int i = 0; i < 7; ++i) bar_init(bars + i, 1);
    bar_init_fence();
  }
  tc2::trunk::l2_pdl::pdl_wait();
  if constexpr (HAS_DEAD) init_mask_bits(s_m, L, MASK, tid);
  __syncthreads();
  const bool has_dead = HAS_DEAD && (s_m[kMaskWords] != 0u);

  int kv_ph = 0, q_ph0 = 0, q_ph1 = 0, b_ph = 0;
  bool fl_db = false, fl_dq0 = false, fl_dq1 = false;

  auto fire_qd = [&](int n, int h, int qt, int s) __attribute__((always_inline)) {
    if (tid == 0) {
      const int qlen = min(BQ, L - qt * BQ);
      const uint32_t lb = static_cast<uint32_t>(((qlen + 3) & ~3) * 4);
      expect_tx(qdf(s), static_cast<uint32_t>(2 * QT + 2 * lb));
      load_3d(&tma_q, sQ(s), qdf(s), h * D, qt * BQ, n);
      load_3d(&tma_d, sD(s), qdf(s), h * D, qt * BQ, n);
      const long li = (static_cast<long>(n) * NH + h) * lse_ld + qt * BQ;
      load_1d_bulk(sL(s), LSE + li, lb, qdf(s));
      load_1d_bulk(sDl(s), DELTA + li, lb, qdf(s));
    }
  };

  for (int t = static_cast<int>(blockIdx.x); t < ntasks; t += static_cast<int>(gridDim.x)) {
    const int h = t % NH, n = t / NH;
    const int kt = w;
    const bool has_k = (kt * 64 < L);
    const int kv_valid = has_k ? min(64, L - kt * 64) : 0;
    const bool ko0 = (k_base_t < kv_valid), ko1 = (k_base_t + 8 < kv_valid);
    const int two_k = (kv_valid > 32) ? 1 : 0;

    if constexpr (HAS_DEAD) {
      const bool rlive = !has_dead || mask_bit(s_m, n);
      if (__builtin_expect(!rlive, 0)) {
        if (has_k) {
          const int k0 = kt * 64 + k_base_t;
          const long rbase = static_cast<long>(n) * L + k0;
          for (int hf = 0; hf < 2; ++hf) {
            if (k0 + 8 * hf >= L) continue;
            const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
            *reinterpret_cast<uint4*>(DK + off) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(DV + off) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        for (int i = tid; i < L * (D / 4); i += 512) {
          const int qg = i / (D / 4), c4 = (i - qg * (D / 4)) * 4;
          *reinterpret_cast<uint2*>(DQ_RAW + (static_cast<long>(n) * L + qg) * C + h * D + c4) = make_uint2(0u, 0u);
        }
        continue;
      }
    }

    if (tid == 0) {
      expect_tx(kvf, KV_ALL);
      for (int ww = 0; ww < 4; ++ww) {
        const int kk = min(ww, (L - 1) / 64);
        load_3d(&tma_k, sK(ww), kvf, h * D, kk * 64, n);
        load_3d(&tma_v, sV(ww), kvf, h * D, kk * 64, n);
      }
    }
    fire_qd(n, h, 0, 0);
    wait(kvf, kv_ph); kv_ph ^= 1;
    if constexpr (HAS_DEAD) {
      if (__builtin_expect(has_dead, 0)) {
        if (has_k) {
          sanitize_tile64(raw + (sK(w) - sBase), s_m[2 * kt], s_m[2 * kt + 1], T);
          sanitize_tile64(raw + (sV(w) - sBase), s_m[2 * kt], s_m[2 * kt + 1], T);
          fence_proxy_async();
        }
        named_sync(1 + w, 128);
      }
    }

    float dk[16] = {}, dv[16] = {};

    for (int qt = 0; qt < qt_full; ++qt) {
      const int ds = qt & 1, nds = ds ^ 1;
      if (has_k && T == 0) { expect_tx(bfb(w), BT); load_3d(&tma_b, sB(w), bfb(w), kt * 64, qt * BQ, h); }
      wait(qdf(ds), ds ? q_ph1 : q_ph0);
      if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
      if constexpr (HAS_DEAD) {
        if (__builtin_expect(has_dead, 0)) {
          if (w == 0) {
            sanitize_tile64(raw + (sQ(ds) - sBase), s_m[2 * qt], s_m[2 * qt + 1], T);
            sanitize_tile64(raw + (sD(ds) - sBase), s_m[2 * qt], s_m[2 * qt + 1], T);
            fence_proxy_async();
          }
          __syncthreads();
        }
      }
      if (qt + 1 < qt_total) fire_qd(n, h, qt + 1, nds);
      if (has_k) { wait(bfb(w), b_ph); b_ph ^= 1; }
      if (fl_db && T == 0) bulk_wait_read<0>();
      if ((ds ? fl_dq1 : fl_dq0) && tid == 0) bulk_wait_read<0>();
      named_sync(1 + w, 128);

      float dq_out[16];
      if (has_k) {
        const uint32_t bt = sB(w), dbb = sDB(w), dsw = sDS(w);
        float4* dks_p = reinterpret_cast<float4*>(raw + OFF_DKS) + w * 512 + T;
        if constexpr (HAS_DEAD || HAS_TAIL) {
          dks_p[0]   = make_float4(dk[0],  dk[1],  dk[2],  dk[3]);
          dks_p[128] = make_float4(dk[4],  dk[5],  dk[6],  dk[7]);
          dks_p[256] = make_float4(dk[8],  dk[9],  dk[10], dk[11]);
          dks_p[384] = make_float4(dk[12], dk[13], dk[14], dk[15]);
        }
        float st_[32], dp[32];
        load_bias_tile_transposed_f32(bt, tq, tch, st_);
        named_sync(1 + w, 128);
        wg_fence();
        mma_ss_n64<0, 0>(st_, desc_k64(sK(w)), desc_k64(sQ(ds)), 1u);
        mma_ss_n64<0, 0>(st_, desc_k64(sK(w) + 32), desc_k64(sQ(ds) + 32), 1u);
        mma_ss_n64<0, 0>(dp, desc_k64(sV(w)), desc_k64(sD(ds)), 0u);
        mma_ss_n64<0, 0>(dp, desc_k64(sV(w) + 32), desc_k64(sD(ds) + 32), 1u);
        wg_commit(); wg_wait<0>();

        if constexpr (HAS_DEAD) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int k = 16 * wi + g8 + 8 * hf, half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
              *reinterpret_cast<float*>(raw + (dbb + half * 8192 + c0 * 128 + ((ck ^ (c0 & 7)) << 4) + kl - sBase)) = dp[4 * i + 2 * hf];
              *reinterpret_cast<float*>(raw + (dbb + half * 8192 + (c0 + 1) * 128 + ((ck ^ ((c0 + 1) & 7)) << 4) + kl - sBase)) = dp[4 * i + 2 * hf + 1];
            }
          }
          const uint32_t kmw = s_m[2 * kt + (k_base_t >> 5)] >> (k_base_t & 31);
          const bool k0_ok = ko0 && (!has_dead || ((kmw & 1u) != 0u));
          const bool k1_ok = ko1 && (!has_dead || (((kmw >> 8) & 1u) != 0u));
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t pa4[4], sa4[4];
            const uint32_t qmw = s_m[2 * qt + (kk >> 1)];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int i = 2 * kk + j;
              const int c0 = 8 * i + 2 * t4;
              const float2 ls = lds64f(sL(ds) + c0 * 4);
              const float2 dl = lds64f(sDl(ds) + c0 * 4);
              const bool b0 = (((qmw >> (c0 & 31)) & 1u) != 0u) && isfin_fast(ls.x);
              const bool b1 = (((qmw >> ((c0 + 1) & 31)) & 1u) != 0u) && isfin_fast(ls.y);
              const bool df0 = isfin_fast(dl.x), df1 = isfin_fast(dl.y);
              float p4[4], ds4[4];
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                const int k = 16 * wi + g8 + 8 * hf, half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
                const uint32_t a0 = dbb + half * 8192 + c0 * 128 + ((ck ^ (c0 & 7)) << 4) + kl;
                const uint32_t a1 = dbb + half * 8192 + (c0 + 1) * 128 + ((ck ^ ((c0 + 1) & 7)) << 4) + kl;
                const bool kk_ok = hf ? k1_ok : k0_ok;
                const bool ok0 = kk_ok && b0, ok1 = kk_ok && b1;
                const float pr0 = ok0 ? ex2f(fmaf(st_[4 * i + 2 * hf + 0], scl, -ls.x)) : 0.f;
                const float pr1 = ok1 ? ex2f(fmaf(st_[4 * i + 2 * hf + 1], scl, -ls.y)) : 0.f;
                const float dsv0 = (ok0 && df0 && pr0 != 0.f) ? (pr0 * (*reinterpret_cast<const float*>(raw + (a0 - sBase)) - dl.x)) : 0.f;
                const float dsv1 = (ok1 && df1 && pr1 != 0.f) ? (pr1 * (*reinterpret_cast<const float*>(raw + (a1 - sBase)) - dl.y)) : 0.f;
                *reinterpret_cast<float*>(raw + (a0 - sBase)) = dsv0;
                *reinterpret_cast<float*>(raw + (a1 - sBase)) = dsv1;
                p4[2 * hf + 0] = pr0; p4[2 * hf + 1] = pr1;
                ds4[2 * hf + 0] = dsv0 * scale; ds4[2 * hf + 1] = dsv1 * scale;
              }
              pa4[2 * j + 0] = pack2(p4[0], p4[1]);
              pa4[2 * j + 1] = pack2(p4[2], p4[3]);
              sa4[2 * j + 0] = pack2(ds4[0], ds4[1]);
              sa4[2 * j + 1] = pack2(ds4[2], ds4[3]);
            }
            const uint32_t sm_off = st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4);
            stsm_x4(bt + sm_off, pa4[0], pa4[1], pa4[2], pa4[3]);
            stsm_x4(dsw + sm_off, sa4[0], sa4[1], sa4[2], sa4[3]);
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t pa4[4], sa4[4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int i = 2 * kk + j;
              const int c0 = 8 * i + 2 * t4;
              const float2 ls = lds64f(sL(ds) + c0 * 4);
              const float p0 = (ko0 && isfin_fast(ls.x)) ? ex2f(fmaf(st_[4 * i + 0], scl, -ls.x)) : 0.f;
              const float p1 = (ko0 && isfin_fast(ls.y)) ? ex2f(fmaf(st_[4 * i + 1], scl, -ls.y)) : 0.f;
              const float p2 = (ko1 && isfin_fast(ls.x)) ? ex2f(fmaf(st_[4 * i + 2], scl, -ls.x)) : 0.f;
              const float p3 = (ko1 && isfin_fast(ls.y)) ? ex2f(fmaf(st_[4 * i + 3], scl, -ls.y)) : 0.f;
              st_[4 * i + 0] = p0; st_[4 * i + 1] = p1; st_[4 * i + 2] = p2; st_[4 * i + 3] = p3;
              const float2 dl = lds64f(sDl(ds) + c0 * 4);
              dp[4 * i + 0] = (p0 != 0.f && isfin_fast(dl.x)) ? (p0 * (dp[4 * i + 0] - dl.x)) : 0.f;
              dp[4 * i + 1] = (p1 != 0.f && isfin_fast(dl.y)) ? (p1 * (dp[4 * i + 1] - dl.y)) : 0.f;
              dp[4 * i + 2] = (p2 != 0.f && isfin_fast(dl.x)) ? (p2 * (dp[4 * i + 2] - dl.x)) : 0.f;
              dp[4 * i + 3] = (p3 != 0.f && isfin_fast(dl.y)) ? (p3 * (dp[4 * i + 3] - dl.y)) : 0.f;
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                const int k = 16 * wi + g8 + 8 * hf, half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
                *reinterpret_cast<float*>(raw + (dbb + half * 8192 + c0 * 128 + ((ck ^ (c0 & 7)) << 4) + kl - sBase)) = dp[4 * i + 2 * hf];
                *reinterpret_cast<float*>(raw + (dbb + half * 8192 + (c0 + 1) * 128 + ((ck ^ ((c0 + 1) & 7)) << 4) + kl - sBase)) = dp[4 * i + 2 * hf + 1];
              }
              pa4[2 * j + 0] = pack2(st_[4 * i + 0], st_[4 * i + 1]);
              pa4[2 * j + 1] = pack2(st_[4 * i + 2], st_[4 * i + 3]);
              sa4[2 * j + 0] = pack2(dp[4 * i + 0] * scale, dp[4 * i + 1] * scale);
              sa4[2 * j + 1] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
            }
            const uint32_t sm_off = st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4);
            stsm_x4(bt + sm_off, pa4[0], pa4[1], pa4[2], pa4[3]);
            stsm_x4(dsw + sm_off, sa4[0], sa4[1], sa4[2], sa4[3]);
          }
        }
        fence_proxy_async(); named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&tma_db, dbb, kt * 64, qt * BQ, h);
          if (two_k) reduce_add_3d(&tma_db, dbb + 8192, kt * 64 + 32, qt * BQ, h);
          bulk_commit();
        }
        fl_db = true;
        if constexpr (HAS_DEAD || HAS_TAIL) {
          const float4 r0 = dks_p[0], r1 = dks_p[128], r2 = dks_p[256], r3 = dks_p[384];
          dk[0] = r0.x; dk[1] = r0.y; dk[2] = r0.z; dk[3] = r0.w;
          dk[4] = r1.x; dk[5] = r1.y; dk[6] = r1.z; dk[7] = r1.w;
          dk[8] = r2.x; dk[9] = r2.y; dk[10] = r2.z; dk[11] = r2.w;
          dk[12] = r3.x; dk[13] = r3.y; dk[14] = r3.z; dk[15] = r3.w;
        }
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          mma_ss_n32<0, 1>(dv, desc_k128(bt + kk * 32), desc_mn64(sD(ds) + kk * 1024, QT), 1u);
          mma_ss_n32<0, 1>(dk, desc_k128(dsw + kk * 32), desc_mn64(sQ(ds) + kk * 1024, QT), 1u);
          mma_ss_n32<1, 1>(dq_out, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(w) + kk * 1024, QT), kk ? 1u : 0u);
        }
        wg_commit(); wg_wait<0>();
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) dq_out[i] = 0.f;
      }

      if (w == 0) {
#pragma unroll
        for (int i2 = 0; i2 < 2; ++i2)
          stsm_x4(sw64_off(sDQ(ds), st_r, 2 * i2 + st_c8),
                  pack2(dq_out[8 * i2 + 0], dq_out[8 * i2 + 1]),
                  pack2(dq_out[8 * i2 + 2], dq_out[8 * i2 + 3]),
                  pack2(dq_out[8 * i2 + 4], dq_out[8 * i2 + 5]),
                  pack2(dq_out[8 * i2 + 6], dq_out[8 * i2 + 7]));
      }
      __syncthreads();
#pragma unroll
      for (int ww = 1; ww < 4; ++ww) {
        if (w == ww && has_k) {
#pragma unroll
          for (int i2 = 0; i2 < 2; ++i2) {
            uint32_t old[4]; ldsm_x4(sw64_off(sDQ(ds), st_r, 2 * i2 + st_c8), old);
            const float2 a0 = bf2f(old[0]), a1 = bf2f(old[1]), a2 = bf2f(old[2]), a3 = bf2f(old[3]);
            stsm_x4(sw64_off(sDQ(ds), st_r, 2 * i2 + st_c8),
                    pack2(a0.x + dq_out[8 * i2 + 0], a0.y + dq_out[8 * i2 + 1]),
                    pack2(a1.x + dq_out[8 * i2 + 2], a1.y + dq_out[8 * i2 + 3]),
                    pack2(a2.x + dq_out[8 * i2 + 4], a2.y + dq_out[8 * i2 + 5]),
                    pack2(a3.x + dq_out[8 * i2 + 6], a3.y + dq_out[8 * i2 + 7]));
          }
        }
        __syncthreads();
      }
      fence_proxy_async();
      __syncthreads();
      if (tid == 0) {
        store_3d(&tma_dq, sDQ(ds), h * D, qt * BQ, n);
        bulk_commit();
      }
      if (ds) fl_dq1 = true; else fl_dq0 = true;
    }

    if constexpr (HAS_TAIL) {
      const int qt = qt_full, ds = qt & 1, q_valid = rem_q;
      if (has_k && T == 0) { expect_tx(bfb(w), BT); load_3d(&tma_b, sB(w), bfb(w), kt * 64, qt * BQ, h); }
      wait(qdf(ds), ds ? q_ph1 : q_ph0);
      if (ds) q_ph1 ^= 1; else q_ph0 ^= 1;
      if constexpr (HAS_DEAD) {
        if (__builtin_expect(has_dead, 0)) {
          if (w == 0) {
            sanitize_tile64(raw + (sQ(ds) - sBase), s_m[2 * qt], s_m[2 * qt + 1], T);
            sanitize_tile64(raw + (sD(ds) - sBase), s_m[2 * qt], s_m[2 * qt + 1], T);
            fence_proxy_async();
          }
          __syncthreads();
        }
      }
      if (has_k) { wait(bfb(w), b_ph); b_ph ^= 1; }
      if (fl_db && T == 0) bulk_wait_read<0>();
      if ((ds ? fl_dq1 : fl_dq0) && tid == 0) bulk_wait_read<0>();
      named_sync(1 + w, 128);
      float dq_out[16];
      if (has_k) {
        constexpr int NT = QT_TAIL, NE = NT / 2, NI2 = (NT + 15) / 16;
        constexpr int NKK = (NT == 64) ? 4 : 1;
        constexpr int NI = NT / 8;
        const uint32_t bt = sB(w), dbb = sDB(w), dsw = sDS(w);
        float4* dks_p = reinterpret_cast<float4*>(raw + OFF_DKS) + w * 512 + T;
        dks_p[0]   = make_float4(dk[0],  dk[1],  dk[2],  dk[3]);
        dks_p[128] = make_float4(dk[4],  dk[5],  dk[6],  dk[7]);
        dks_p[256] = make_float4(dk[8],  dk[9],  dk[10], dk[11]);
        dks_p[384] = make_float4(dk[12], dk[13], dk[14], dk[15]);
        float st_[NE], dp[NE];
#pragma unroll
        for (int i2 = 0; i2 < NI2; ++i2) {
          const int qr = 16 * i2 + tq; uint32_t r4[4];
          ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
          const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
          st_[8 * i2] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
          if constexpr (NT > 8) {
            st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
          }
        }
        named_sync(1 + w, 128);
        wg_fence();
        if constexpr (NT == 8) {
          mma_ss_n8<0, 0>(st_, desc_k64(sK(w)), desc_k64(sQ(ds)), 1u);
          mma_ss_n8<0, 0>(st_, desc_k64(sK(w) + 32), desc_k64(sQ(ds) + 32), 1u);
          mma_ss_n8<0, 0>(dp, desc_k64(sV(w)), desc_k64(sD(ds)), 0u);
          mma_ss_n8<0, 0>(dp, desc_k64(sV(w) + 32), desc_k64(sD(ds) + 32), 1u);
        } else if constexpr (NT == 16) {
          mma_ss_n16<0, 0>(st_, desc_k64(sK(w)), desc_k64(sQ(ds)), 1u);
          mma_ss_n16<0, 0>(st_, desc_k64(sK(w) + 32), desc_k64(sQ(ds) + 32), 1u);
          mma_ss_n16<0, 0>(dp, desc_k64(sV(w)), desc_k64(sD(ds)), 0u);
          mma_ss_n16<0, 0>(dp, desc_k64(sV(w) + 32), desc_k64(sD(ds) + 32), 1u);
        } else {
          mma_ss_n64<0, 0>(st_, desc_k64(sK(w)), desc_k64(sQ(ds)), 1u);
          mma_ss_n64<0, 0>(st_, desc_k64(sK(w) + 32), desc_k64(sQ(ds) + 32), 1u);
          mma_ss_n64<0, 0>(dp, desc_k64(sV(w)), desc_k64(sD(ds)), 0u);
          mma_ss_n64<0, 0>(dp, desc_k64(sV(w) + 32), desc_k64(sD(ds) + 32), 1u);
        }
        wg_commit(); wg_wait<0>();

        // Stage FP32 dP in w-private sDB(w) so dp dies before ex2f (-32 regs at NT=64 -> 0 B spills!).
#pragma unroll
        for (int i = 0; i < NI; ++i) {
          const int c0 = 8 * i + 2 * t4;
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int k = 16 * wi + g8 + 8 * hf, half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
            *reinterpret_cast<float*>(raw + (dbb + half * 8192 + c0 * 128 + ((ck ^ (c0 & 7)) << 4) + kl - sBase)) = dp[4 * i + 2 * hf];
            *reinterpret_cast<float*>(raw + (dbb + half * 8192 + (c0 + 1) * 128 + ((ck ^ ((c0 + 1) & 7)) << 4) + kl - sBase)) = dp[4 * i + 2 * hf + 1];
          }
        }
        const uint32_t kmw = HAS_DEAD ? (s_m[2 * kt + (k_base_t >> 5)] >> (k_base_t & 31)) : 0xFFFFu;
        const bool k0_ok = HAS_DEAD ? (ko0 && (!has_dead || ((kmw & 1u) != 0u))) : ko0;
        const bool k1_ok = HAS_DEAD ? (ko1 && (!has_dead || (((kmw >> 8) & 1u) != 0u))) : ko1;
#pragma unroll
        for (int kk = 0; kk < NKK; ++kk) {
          uint32_t pa4[4] = {}, sa4[4] = {};
          const uint32_t qmw = HAS_DEAD ? s_m[2 * qt + (kk >> 1)] : 0xFFFFFFFFu;
          const int jlim = (NT == 8) ? 1 : 2;
#pragma unroll
          for (int j = 0; j < jlim; ++j) {
            const int i = 2 * kk + j;
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = (c0 < q_valid) ? lds64f(sL(ds) + c0 * 4) : make_float2(0.f, 0.f);
            const float2 dl = (c0 < q_valid) ? lds64f(sDl(ds) + c0 * 4) : make_float2(0.f, 0.f);
            const bool b0 = (c0 < q_valid) && (!HAS_DEAD || (((qmw >> (c0 & 31)) & 1u) != 0u)) && isfin_fast(ls.x);
            const bool b1 = (c0 + 1 < q_valid) && (!HAS_DEAD || (((qmw >> ((c0 + 1) & 31)) & 1u) != 0u)) && isfin_fast(ls.y);
            const bool df0 = isfin_fast(dl.x);
            const bool df1 = isfin_fast(dl.y);
            float p4[4], ds4[4];
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int k = 16 * wi + g8 + 8 * hf, half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
              const uint32_t a0 = dbb + half * 8192 + c0 * 128 + ((ck ^ (c0 & 7)) << 4) + kl;
              const uint32_t a1 = dbb + half * 8192 + (c0 + 1) * 128 + ((ck ^ ((c0 + 1) & 7)) << 4) + kl;
              const bool kk_ok = hf ? k1_ok : k0_ok;
              const bool ok0 = kk_ok && b0, ok1 = kk_ok && b1;
              const float pr0 = ok0 ? ex2f(fmaf(st_[4 * i + 2 * hf + 0], scl, -ls.x)) : 0.f;
              const float pr1 = ok1 ? ex2f(fmaf(st_[4 * i + 2 * hf + 1], scl, -ls.y)) : 0.f;
              const float dsv0 = (ok0 && df0 && pr0 != 0.f) ? (pr0 * (*reinterpret_cast<const float*>(raw + (a0 - sBase)) - dl.x)) : 0.f;
              const float dsv1 = (ok1 && df1 && pr1 != 0.f) ? (pr1 * (*reinterpret_cast<const float*>(raw + (a1 - sBase)) - dl.y)) : 0.f;
              *reinterpret_cast<float*>(raw + (a0 - sBase)) = dsv0;
              *reinterpret_cast<float*>(raw + (a1 - sBase)) = dsv1;
              p4[2 * hf + 0] = pr0; p4[2 * hf + 1] = pr1;
              ds4[2 * hf + 0] = dsv0 * scale; ds4[2 * hf + 1] = dsv1 * scale;
            }
            pa4[2 * j + 0] = pack2(p4[0], p4[1]);
            pa4[2 * j + 1] = pack2(p4[2], p4[3]);
            sa4[2 * j + 0] = pack2(ds4[0], ds4[1]);
            sa4[2 * j + 1] = pack2(ds4[2], ds4[3]);
          }
          const uint32_t sm_off = st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4);
          stsm_x4(bt + sm_off, pa4[0], pa4[1], pa4[2], pa4[3]);
          stsm_x4(dsw + sm_off, sa4[0], sa4[1], sa4[2], sa4[3]);
        }
        fence_proxy_async(); named_sync(1 + w, 128);
        if (T == 0) {
          reduce_add_3d(&tma_db, dbb, kt * 64, qt * BQ, h);
          if (two_k) reduce_add_3d(&tma_db, dbb + 8192, kt * 64 + 32, qt * BQ, h);
          bulk_commit();
        }
        fl_db = true;
        {
          const float4 r0 = dks_p[0], r1 = dks_p[128], r2 = dks_p[256], r3 = dks_p[384];
          dk[0] = r0.x; dk[1] = r0.y; dk[2] = r0.z; dk[3] = r0.w;
          dk[4] = r1.x; dk[5] = r1.y; dk[6] = r1.z; dk[7] = r1.w;
          dk[8] = r2.x; dk[9] = r2.y; dk[10] = r2.z; dk[11] = r2.w;
          dk[12] = r3.x; dk[13] = r3.y; dk[14] = r3.z; dk[15] = r3.w;
        }
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < NKK; ++kk) {
          mma_ss_n32<0, 1>(dv, desc_k128(bt + kk * 32), desc_mn64(sD(ds) + kk * 1024, QT), 1u);
          mma_ss_n32<0, 1>(dk, desc_k128(dsw + kk * 32), desc_mn64(sQ(ds) + kk * 1024, QT), 1u);
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_ss_n32<1, 1>(dq_out, desc_mn128(dsw + kk * 2048, BT), desc_mn64(sK(w) + kk * 1024, QT), kk ? 1u : 0u);
        wg_commit(); wg_wait<0>();
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) dq_out[i] = 0.f;
      }
      if (w == 0) {
        const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
        const bool qv0 = (q0 < L), qv1 = (q1 < L);
#pragma unroll
        for (int i2 = 0; i2 < 2; ++i2)
          stsm_x4(sw64_off(sDQ(ds), st_r, 2 * i2 + st_c8),
                  qv0 ? pack2(dq_out[8 * i2], dq_out[8 * i2 + 1]) : 0u,
                  qv1 ? pack2(dq_out[8 * i2 + 2], dq_out[8 * i2 + 3]) : 0u,
                  qv0 ? pack2(dq_out[8 * i2 + 4], dq_out[8 * i2 + 5]) : 0u,
                  qv1 ? pack2(dq_out[8 * i2 + 6], dq_out[8 * i2 + 7]) : 0u);
      }
      __syncthreads();
#pragma unroll
      for (int ww = 1; ww < 4; ++ww) {
        if (w == ww && has_k) {
          const int q0 = qt * BQ + 16 * wi + g8, q1 = q0 + 8;
          const bool qv0 = (q0 < L), qv1 = (q1 < L);
#pragma unroll
          for (int i2 = 0; i2 < 2; ++i2) {
            uint32_t old[4]; ldsm_x4(sw64_off(sDQ(ds), st_r, 2 * i2 + st_c8), old);
            const float2 a0 = bf2f(old[0]), a1 = bf2f(old[1]), a2 = bf2f(old[2]), a3 = bf2f(old[3]);
            stsm_x4(sw64_off(sDQ(ds), st_r, 2 * i2 + st_c8),
                    qv0 ? pack2(a0.x + dq_out[8 * i2], a0.y + dq_out[8 * i2 + 1]) : 0u,
                    qv1 ? pack2(a1.x + dq_out[8 * i2 + 2], a1.y + dq_out[8 * i2 + 3]) : 0u,
                    qv0 ? pack2(a2.x + dq_out[8 * i2 + 4], a2.y + dq_out[8 * i2 + 5]) : 0u,
                    qv1 ? pack2(a3.x + dq_out[8 * i2 + 6], a3.y + dq_out[8 * i2 + 7]) : 0u);
          }
        }
        __syncthreads();
      }
      fence_proxy_async();
      __syncthreads();
      if (tid == 0) {
        store_3d(&tma_dq, sDQ(ds), h * D, qt * BQ, n);
        bulk_commit();
      }
      if (ds) fl_dq1 = true; else fl_dq0 = true;
    }

    if (has_k) {
      const int k0 = kt * 64 + k_base_t;
      const long rbase = static_cast<long>(n) * L + k0;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int kc = k0 + 8 * hf;
        if (kc >= L) continue;
        const bool kl = !HAS_DEAD || !has_dead || mask_bit(s_m, kc);
        uint32_t ink[4], inv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ink[i] = kl ? pack2(dk[4 * i + 2 * hf], dk[4 * i + 2 * hf + 1]) : 0u;
          inv[i] = kl ? pack2(dv[4 * i + 2 * hf], dv[4 * i + 2 * hf + 1]) : 0u;
        }
        const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
        *reinterpret_cast<uint4*>(DK + off) = quad_transpose_m(ink, lane);
        *reinterpret_cast<uint4*>(DV + off) = quad_transpose_m(inv, lane);
      }
    }
    __syncthreads();
  }
  if ((fl_db || fl_dq0 || fl_dq1) && T == 0) bulk_wait_read<0>();
  __syncthreads();
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// ===========================================================================
// 3. B2 Row-Streaming 64x64 (1 WG, 128 thr, 83 KiB SMEM -> 2 CTA/SM capacity)
//    - Each CTA owns (qt, kt, h, sp) and streams n in [n_start, n_end) with
//      unscaled Bias[64,64] and FP32 dBias[64,64] resident in registers (zero dBias
//      atomics inside the n loop; one epilogue reduction group of 1 or 2 TMA
//      reduce_add_3d halves depending on k_lim > 32).
//    - Software-pipelined S(n+1)/dP(n+1) overlap stsm_x4 + reduce_add_3d of n.
//    - Uses scalar ph0/ph1 and handles EDGE_MASK + HAS_DEAD (bypassing LIVE_DEAD
//      checks on all-1 masks) + per-row LIVE_NONFIN (DELTA-only preserves P for dV).
//    - Unscaled b_reg evaluates fmaf(st_ + b_reg, scl, -l) to preserve exact QK + B
//      cancellation. Cross-CTA dQ/dK/dV reductions accumulate in BF16.
// ===========================================================================
namespace fa3_b2_rs64 {
constexpr int BQ = 64, QT = 4096, BT = 8192;
constexpr int STG_SZ  = ((4 * QT + 512) + 1023) & ~1023;  // 17 KiB (Q,D,K,V,L,Dl)
constexpr int OFF_STG = 0;                                // 34 KiB (2 stages)
constexpr int OFF_B   = 2 * STG_SZ;                       // 8 KiB (reused for FP32 dB half)
constexpr int OFF_P   = OFF_B + BT;                       // 8 KiB
constexpr int OFF_DS  = OFF_P + BT;                       // 8 KiB
constexpr int OFF_OUT = OFF_DS + BT;                      // 24 KiB (2 stages x {dQ,dK,dV})
constexpr int OFF_BAR = OFF_OUT + 2 * 3 * QT;             // 1 KiB (3 barriers + s_m)
constexpr int SMEM    = OFF_BAR + 1024;                   // 83 KiB <= 112 KiB (2 CTA/SM)
static_assert(SMEM <= 112 * 1024, "fa3_b2_rs64 exceeds 2-CTA/SM budget");
static_assert(256 + (kMaskWords + 1) * 4 <= 1024, "s_m exceeds OFF_BAR reserve");
}  // namespace fa3_b2_rs64

template <bool EDGE_MASK, bool LIVE_DEAD>
__device__ __forceinline__ void fa3_b2_rs64_run(
    unsigned char* raw, uint32_t sBase,
    int L, int lse_ld, int n_start, int n_end, int q0, int k0, int h,
    float scl, float scale,
    const CUtensorMap& qmap, const CUtensorMap& dmap,
    const CUtensorMap& kmap, const CUtensorMap& vmap,
    const CUtensorMap& bmap, const CUtensorMap& dbmap,
    const CUtensorMap& dqmap, const CUtensorMap& dkmap,
    const CUtensorMap& dvmap,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    const uint32_t* s_m, uint32_t q_m_lo, uint32_t q_m_hi, uint32_t k_m_lo, uint32_t k_m_hi,
    int T, int wi, int lane, int t4, int st_r, int st_c8, int q_r0, int q_r1) {
  using namespace fa3_b2_rs64;
  auto sQ  = [&](int s)  { return sBase + OFF_STG + s * STG_SZ; };
  auto sD  = [&](int s)  { return sQ(s) + QT; };
  auto sK  = [&](int s)  { return sQ(s) + 2 * QT; };
  auto sV  = [&](int s)  { return sQ(s) + 3 * QT; };
  auto sL  = [&](int s)  { return sQ(s) + 4 * QT; };
  auto sDl = [&](int s)  { return sL(s) + 256; };
  const uint32_t sB  = sBase + OFF_B;
  const uint32_t sP  = sBase + OFF_P;
  const uint32_t sDS = sBase + OFF_DS;
  auto sDQ = [&](int os) { return sBase + OFF_OUT + os * 3 * QT; };
  auto sDK = [&](int os) { return sDQ(os) + QT; };
  auto sDV = [&](int os) { return sDQ(os) + 2 * QT; };
  const uint32_t bf_bar = sBase + OFF_BAR;
  auto nf_bar = [&](int s) { return bf_bar + 8u * (1 + s); };

  auto next_live_n = [&](int n) __attribute__((always_inline)) -> int {
    if constexpr (!LIVE_DEAD) {
      return n;
    } else {
      while (n < n_end && !mask_bit(s_m, n)) ++n;
      return n;
    }
  };
  const int n0 = next_live_n(n_start);
  if (n0 >= n_end) return;

  const bool q_ok0 = (!EDGE_MASK || (q0 + q_r0 < L)) &&
                     (!LIVE_DEAD || ((((q_r0 < 32) ? q_m_lo : q_m_hi) >> (q_r0 & 31)) & 1u) != 0u);
  const bool q_ok1 = (!EDGE_MASK || (q0 + q_r1 < L)) &&
                     (!LIVE_DEAD || ((((q_r1 < 32) ? q_m_lo : q_m_hi) >> (q_r1 & 31)) & 1u) != 0u);
  const int k_lim = (EDGE_MASK && k0 + BQ > L) ? (L - k0) : BQ;
  const int q_valid = (EDGE_MASK && q0 + BQ > L) ? (L - q0) : BQ;
  const uint32_t lb = EDGE_MASK ? static_cast<uint32_t>(((q_valid + 3) & ~3) * 4) : 256u;

  if (T == 0) {
    expect_tx(bf_bar, BT);
    load_3d(&bmap, sB, bf_bar, k0, q0, h);
  }
  auto fire_n = [&](int n, int s) __attribute__((always_inline)) {
    if (T == 0) {
      expect_tx(nf_bar(s), 4 * QT + 2 * lb);
      load_3d(&qmap, sQ(s), nf_bar(s), h * D, q0, n);
      load_3d(&dmap, sD(s), nf_bar(s), h * D, q0, n);
      load_3d(&kmap, sK(s), nf_bar(s), h * D, k0, n);
      load_3d(&vmap, sV(s), nf_bar(s), h * D, k0, n);
      const long li = (static_cast<long>(n) * NH + h) * lse_ld + q0;
      load_1d_bulk(sL(s), LSE + li, lb, nf_bar(s));
      load_1d_bulk(sDl(s), DELTA + li, lb, nf_bar(s));
    }
  };
  auto sanitize_stage = [&](int s) __attribute__((always_inline)) {
    if constexpr (LIVE_DEAD) {
      sanitize_tile64(raw + (sQ(s) - sBase), q_m_lo, q_m_hi, T);
      sanitize_tile64(raw + (sD(s) - sBase), q_m_lo, q_m_hi, T);
      sanitize_tile64(raw + (sK(s) - sBase), k_m_lo, k_m_hi, T);
      sanitize_tile64(raw + (sV(s) - sBase), k_m_lo, k_m_hi, T);
      fence_proxy_async();
      named_sync(1, 128);
    }
  };

  fire_n(n0, 0);
  wait(bf_bar, 0);

  float b_reg[32];
#pragma unroll
  for (int i2 = 0; i2 < 4; ++i2) {
    uint32_t r4[4];
    ldsm_x4(sB + st_r * 128 + (((2 * i2 + st_c8) ^ (st_r & 7)) << 4), r4);
    const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
    b_reg[8 * i2 + 0] = a0.x; b_reg[8 * i2 + 1] = a0.y;
    b_reg[8 * i2 + 2] = a1.x; b_reg[8 * i2 + 3] = a1.y;
    b_reg[8 * i2 + 4] = a2.x; b_reg[8 * i2 + 5] = a2.y;
    b_reg[8 * i2 + 6] = a3.x; b_reg[8 * i2 + 7] = a3.y;
  }
  float db_reg[32] = {};
  uint32_t ph0 = 0, ph1 = 0;

  wait(nf_bar(0), 0);
  ph0 = 1;
  sanitize_stage(0);
  int n_cur = n0;
  int n_nxt = next_live_n(n_cur + 1);
  if (n_nxt < n_end) fire_n(n_nxt, 1);

  float st_[32], dp[32];
  wg_fence();
  mma_ss_n64<0, 0>(st_, desc_k64(sQ(0)), desc_k64(sK(0)), 0u);
  mma_ss_n64<0, 0>(st_, desc_k64(sQ(0) + 32), desc_k64(sK(0) + 32), 1u);
  mma_ss_n64<0, 0>(dp,  desc_k64(sD(0)), desc_k64(sV(0)), 0u);
  mma_ss_n64<0, 0>(dp,  desc_k64(sD(0) + 32), desc_k64(sV(0) + 32), 1u);
  wg_commit();

  int idx = 0;
  while (n_cur < n_end) {
    const int ds = idx & 1, nds = ds ^ 1;
    const float l0 = q_ok0 ? *reinterpret_cast<const float*>(raw + (sL(ds) + q_r0 * 4 - sBase)) : 0.f;
    const float l1 = q_ok1 ? *reinterpret_cast<const float*>(raw + (sL(ds) + q_r1 * 4 - sBase)) : 0.f;
    const float d0 = q_ok0 ? *reinterpret_cast<const float*>(raw + (sDl(ds) + q_r0 * 4 - sBase)) : 0.f;
    const float d1 = q_ok1 ? *reinterpret_cast<const float*>(raw + (sDl(ds) + q_r1 * 4 - sBase)) : 0.f;
    const bool lf0 = q_ok0 && isfin_fast(l0), lf1 = q_ok1 && isfin_fast(l1);
    const bool df0 = lf0 && isfin_fast(d0), df1 = lf1 && isfin_fast(d1);
    const int n_nxt2 = (n_nxt < n_end) ? next_live_n(n_nxt + 1) : n_end;

    wg_wait<0>();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t pa4[4], sa4[4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = 2 * kk + j;
        if constexpr (!EDGE_MASK && !LIVE_DEAD) {
          const float p0 = lf0 ? ex2f(fmaf(st_[4 * i + 0] + b_reg[4 * i + 0], scl, -l0)) : 0.f;
          const float p1 = lf0 ? ex2f(fmaf(st_[4 * i + 1] + b_reg[4 * i + 1], scl, -l0)) : 0.f;
          const float p2 = lf1 ? ex2f(fmaf(st_[4 * i + 2] + b_reg[4 * i + 2], scl, -l1)) : 0.f;
          const float p3 = lf1 ? ex2f(fmaf(st_[4 * i + 3] + b_reg[4 * i + 3], scl, -l1)) : 0.f;
          const float ds0 = (df0 && p0 != 0.f) ? p0 * (dp[4 * i + 0] - d0) : 0.f;
          const float ds1 = (df0 && p1 != 0.f) ? p1 * (dp[4 * i + 1] - d0) : 0.f;
          const float ds2 = (df1 && p2 != 0.f) ? p2 * (dp[4 * i + 2] - d1) : 0.f;
          const float ds3 = (df1 && p3 != 0.f) ? p3 * (dp[4 * i + 3] - d1) : 0.f;
          db_reg[4 * i + 0] += ds0; db_reg[4 * i + 1] += ds1;
          db_reg[4 * i + 2] += ds2; db_reg[4 * i + 3] += ds3;
          pa4[2 * j + 0] = pack2(p0, p1);
          pa4[2 * j + 1] = pack2(p2, p3);
          sa4[2 * j + 0] = pack2(ds0 * scale, ds1 * scale);
          sa4[2 * j + 1] = pack2(ds2 * scale, ds3 * scale);
        } else {
          const int c0 = 8 * i + 2 * t4;
          const uint32_t km_w = (c0 < 32) ? k_m_lo : k_m_hi;
          const bool c0o = (!EDGE_MASK || (c0 < k_lim)) &&
                           (!LIVE_DEAD || ((km_w >> (c0 & 31)) & 1u) != 0u);
          const bool c1o = (!EDGE_MASK || (c0 + 1 < k_lim)) &&
                           (!LIVE_DEAD || ((km_w >> ((c0 + 1) & 31)) & 1u) != 0u);
          const bool o0 = lf0 && c0o, o1 = lf0 && c1o, o2 = lf1 && c0o, o3 = lf1 && c1o;
          const float p0 = o0 ? ex2f(fmaf(st_[4 * i + 0] + b_reg[4 * i + 0], scl, -l0)) : 0.f;
          const float p1 = o1 ? ex2f(fmaf(st_[4 * i + 1] + b_reg[4 * i + 1], scl, -l0)) : 0.f;
          const float p2 = o2 ? ex2f(fmaf(st_[4 * i + 2] + b_reg[4 * i + 2], scl, -l1)) : 0.f;
          const float p3 = o3 ? ex2f(fmaf(st_[4 * i + 3] + b_reg[4 * i + 3], scl, -l1)) : 0.f;
          const float ds0 = (o0 && df0 && p0 != 0.f) ? p0 * (dp[4 * i + 0] - d0) : 0.f;
          const float ds1 = (o1 && df0 && p1 != 0.f) ? p1 * (dp[4 * i + 1] - d0) : 0.f;
          const float ds2 = (o2 && df1 && p2 != 0.f) ? p2 * (dp[4 * i + 2] - d1) : 0.f;
          const float ds3 = (o3 && df1 && p3 != 0.f) ? p3 * (dp[4 * i + 3] - d1) : 0.f;
          db_reg[4 * i + 0] += ds0; db_reg[4 * i + 1] += ds1;
          db_reg[4 * i + 2] += ds2; db_reg[4 * i + 3] += ds3;
          pa4[2 * j + 0] = pack2(p0, p1);
          pa4[2 * j + 1] = pack2(p2, p3);
          sa4[2 * j + 0] = pack2(ds0 * scale, ds1 * scale);
          sa4[2 * j + 1] = pack2(ds2 * scale, ds3 * scale);
        }
      }
      const uint32_t sm_off = st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4);
      stsm_x4(sP + sm_off, pa4[0], pa4[1], pa4[2], pa4[3]);
      stsm_x4(sDS + sm_off, sa4[0], sa4[1], sa4[2], sa4[3]);
    }
    fence_proxy_async();
    named_sync(1, 128);

    float dq_[16], dk_[16], dv_[16];
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      mma_ss_n32<0, 1>(dq_, desc_k128(sDS + kk * 32), desc_mn64(sK(ds) + kk * 1024, QT), kk ? 1u : 0u);
      mma_ss_n32<1, 1>(dv_, desc_mn128(sP + kk * 2048, BT), desc_mn64(sD(ds) + kk * 1024, QT), kk ? 1u : 0u);
      mma_ss_n32<1, 1>(dk_, desc_mn128(sDS + kk * 2048, BT), desc_mn64(sQ(ds) + kk * 1024, QT), kk ? 1u : 0u);
    }
    wg_commit();

    if (n_nxt < n_end) {
      if (nds == 0) { wait(nf_bar(0), ph0); ph0 ^= 1; }
      else          { wait(nf_bar(1), ph1); ph1 ^= 1; }
      sanitize_stage(nds);
      wg_fence();
      mma_ss_n64<0, 0>(st_, desc_k64(sQ(nds)), desc_k64(sK(nds)), 0u);
      mma_ss_n64<0, 0>(st_, desc_k64(sQ(nds) + 32), desc_k64(sK(nds) + 32), 1u);
      mma_ss_n64<0, 0>(dp,  desc_k64(sD(nds)), desc_k64(sV(nds)), 0u);
      mma_ss_n64<0, 0>(dp,  desc_k64(sD(nds) + 32), desc_k64(sV(nds) + 32), 1u);
      wg_commit();
      wg_wait<1>();
    } else {
      wg_wait<0>();
    }
    if (idx >= 2 && T == 0) bulk_wait_read<1>();
    named_sync(1, 128);
    if (n_nxt2 < n_end) fire_n(n_nxt2, ds);
#pragma unroll
    for (int i2 = 0; i2 < 2; ++i2) {
      stsm_x4(sw64_off(sDQ(ds), st_r, 2 * i2 + st_c8),
              pack2(dq_[8 * i2 + 0], dq_[8 * i2 + 1]), pack2(dq_[8 * i2 + 2], dq_[8 * i2 + 3]),
              pack2(dq_[8 * i2 + 4], dq_[8 * i2 + 5]), pack2(dq_[8 * i2 + 6], dq_[8 * i2 + 7]));
      stsm_x4(sw64_off(sDK(ds), st_r, 2 * i2 + st_c8),
              pack2(dk_[8 * i2 + 0], dk_[8 * i2 + 1]), pack2(dk_[8 * i2 + 2], dk_[8 * i2 + 3]),
              pack2(dk_[8 * i2 + 4], dk_[8 * i2 + 5]), pack2(dk_[8 * i2 + 6], dk_[8 * i2 + 7]));
      stsm_x4(sw64_off(sDV(ds), st_r, 2 * i2 + st_c8),
              pack2(dv_[8 * i2 + 0], dv_[8 * i2 + 1]), pack2(dv_[8 * i2 + 2], dv_[8 * i2 + 3]),
              pack2(dv_[8 * i2 + 4], dv_[8 * i2 + 5]), pack2(dv_[8 * i2 + 6], dv_[8 * i2 + 7]));
    }
    fence_proxy_async();
    named_sync(1, 128);
    if (T == 0) {
      reduce_add_3d(&dqmap, sDQ(ds), h * D, q0, n_cur);
      reduce_add_3d(&dkmap, sDK(ds), h * D, k0, n_cur);
      reduce_add_3d(&dvmap, sDV(ds), h * D, k0, n_cur);
      bulk_commit();
    }
    n_cur = n_nxt;
    n_nxt = n_nxt2;
    ++idx;
  }

  if (T == 0) bulk_wait_read<0>();
  named_sync(1, 128);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c0 = 8 * i + 2 * t4, half = c0 >> 5, ck = (c0 & 31) >> 2, kl = (c0 & 3) * 4;
    *reinterpret_cast<float2*>(raw + (OFF_B + half * 8192 + q_r0 * 128 + ((ck ^ (q_r0 & 7)) << 4) + kl)) =
        make_float2(db_reg[4 * i + 0], db_reg[4 * i + 1]);
    *reinterpret_cast<float2*>(raw + (OFF_B + half * 8192 + q_r1 * 128 + ((ck ^ (q_r1 & 7)) << 4) + kl)) =
        make_float2(db_reg[4 * i + 2], db_reg[4 * i + 3]);
  }
  fence_proxy_async();
  named_sync(1, 128);
  if (T == 0) {
    reduce_add_3d(&dbmap, sB, k0, q0, h);
    if (!EDGE_MASK || k_lim > 32) reduce_add_3d(&dbmap, sB + 8192, k0 + 32, q0, h);
    bulk_commit();
    bulk_wait_read<0>();
  }
}

template <bool EDGE_MASK, bool HAS_DEAD = false>
__global__ void __launch_bounds__(128, 2) fa3_b2_rs64_kernel(
    int L, int lse_ld, int nq_tiles, int n_splits,
    float scl, float scale,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_d,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_db,
    const __grid_constant__ CUtensorMap tma_dq,
    const __grid_constant__ CUtensorMap tma_dk,
    const __grid_constant__ CUtensorMap tma_dv,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK) {
  using namespace fa3_b2_rs64;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  uint32_t* s_m = HAS_DEAD ? reinterpret_cast<uint32_t*>(raw + (OFF_BAR + 256u)) : nullptr;

  const int T = threadIdx.x;
  const int wi = T >> 5, lane = T & 31, t4 = lane & 3;
  const int st_r = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), st_c8 = lane >> 4;
  const int q_r0 = 16 * wi + (lane >> 2), q_r1 = q_r0 + 8;

  const int bid = static_cast<int>(blockIdx.x);
  const int ntiles = nq_tiles * nq_tiles * NH;
  const int sp = bid / ntiles;
  const int tile = bid - sp * ntiles;
  const int h = tile / (nq_tiles * nq_tiles);
  const int qk = tile - h * (nq_tiles * nq_tiles);
  const int kt = qk % nq_tiles;
  const int qt = qk / nq_tiles;
  const int q0 = qt * BQ, k0 = kt * BQ;
  const int n_per = (L + n_splits - 1) / n_splits;
  const int n_start = sp * n_per;
  const int n_end = min(L, n_start + n_per);
  if (n_start >= n_end) return;

  if (T == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + OFF_BAR);
    for (int i = 0; i < 3; ++i) bar_init(bars + i, 1);
    bar_init_fence();
  }
  tc2::trunk::l2_pdl::pdl_wait();
  if constexpr (HAS_DEAD) init_mask_bits(s_m, L, MASK, T);
  __syncwarp();
  named_sync(1, 128);

  if constexpr (!HAS_DEAD) {
    fa3_b2_rs64_run<EDGE_MASK, false>(
        raw, sBase, L, lse_ld, n_start, n_end, q0, k0, h, scl, scale,
        tma_q, tma_d, tma_k, tma_v, tma_b, tma_db, tma_dq, tma_dk, tma_dv, LSE, DELTA,
        nullptr, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
        T, wi, lane, t4, st_r, st_c8, q_r0, q_r1);
  } else {
    const bool has_dead = (s_m[kMaskWords] != 0u);
    if (!has_dead) {
      fa3_b2_rs64_run<EDGE_MASK, false>(
          raw, sBase, L, lse_ld, n_start, n_end, q0, k0, h, scl, scale,
          tma_q, tma_d, tma_k, tma_v, tma_b, tma_db, tma_dq, tma_dk, tma_dv, LSE, DELTA,
          nullptr, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
          T, wi, lane, t4, st_r, st_c8, q_r0, q_r1);
    } else {
      const int q_w = q0 >> 5, k_w = k0 >> 5;
      const uint32_t q_m_lo = (q_w < kMaskWords) ? s_m[q_w] : 0u;
      const uint32_t q_m_hi = (q_w + 1 < kMaskWords) ? s_m[q_w + 1] : 0u;
      const uint32_t k_m_lo = (k_w < kMaskWords) ? s_m[k_w] : 0u;
      const uint32_t k_m_hi = (k_w + 1 < kMaskWords) ? s_m[k_w + 1] : 0u;
      if ((q_m_lo | q_m_hi) == 0u || (k_m_lo | k_m_hi) == 0u) return;
      fa3_b2_rs64_run<EDGE_MASK, true>(
          raw, sBase, L, lse_ld, n_start, n_end, q0, k0, h, scl, scale,
          tma_q, tma_d, tma_k, tma_v, tma_b, tma_db, tma_dq, tma_dk, tma_dv, LSE, DELTA,
          s_m, q_m_lo, q_m_hi, k_m_lo, k_m_hi,
          T, wi, lane, t4, st_r, st_c8, q_r0, q_r1);
    }
  }
  named_sync(1, 128);
  if (T == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

}  // namespace tc2::sm90a_fa3::ta
