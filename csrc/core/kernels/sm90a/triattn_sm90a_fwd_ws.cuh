// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
//
// W14-3 (`FA3-FWD-WS`): Exact 16-bit BF16 Hopper sm_90a TriAttn Fwd (C=128, NH=4, D=32).
//   1. w14_f1_qkv_p_kernel<SKIP_BIAS, USE_EL>:
//        3-WG warp-specialized persistent F1 (384 thr, setmaxnreg(40,232), 197.5 KiB SMEM).
//        Pins Wq,Wk,Wv (96 KiB) + Wb (4 KiB) ONCE per SM, 3-stage sX ring (96 KiB),
//        SKIPS G completely (-25% F1 FLOPs, -164 MB HBM3 write/call @ L=800!).
//   2. w14_f2f3_wopin_kernel<SAVE_O, SAVE_LSE, ADD_RES, HAS_DROP, TAIL_N, HAS_MASK, RECOMP_G>:
//        264-CTA persistent 2-CTA/SM (4 WGs/SM, 128 regs, 0 B spills, 109,568 B SMEM).
//        Pins sWo (32 KiB) ONCE per SM (264x vs 10,400x L2 loads -> -325 MB L2/call @ L=800!),
//        keeps ob0/ob1 (4 heads BF16 O) in registers across F2, reuses sK/sV/sB (64 KiB) as
//        sOg (16 KiB) + sZ (16 KiB) + sG (16 KiB) / sWg (32 KiB, L2-hot), optional RECOMP_G
//        paired with w14_f1_qkv_p_kernel to skip G completely on rec0.
//        Note: 3-WG WS Fwd (40/232), Dual-Pipe exp2, and 8x8 TA_e TMA were benchmarked and
//        falsified on 700W H100 SXM5 (see results/tc2-opt-w3/lanes/w14_3_fa3_fwd_ws/SUMMARY.md).
//
// Zero FP8, zero cluster=4, zero cudaMalloc, CMDBUF=1 capture-safe.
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
#include <vector>

namespace tc2::sm90a_fwd_ws::ta {

using bf = __nv_bfloat16;

constexpr int C = 128;
constexpr int NH = 4;
constexpr int D = 32;
constexpr float kScale = 0.17677669529663689f;   // 1 / sqrt(32)
constexpr float kInvScale = 5.656854249492381f;  // sqrt(32)
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kTau = 8.f;
constexpr int kMaxSmem = 232448;
constexpr int kMaxL = 2048;
constexpr int kMaskWords = kMaxL / 32;  // 64 uint32 words

inline int bias_ld_of(int L) noexcept { return (L + 7) & ~7; }
inline int lse_ld_of(int L) noexcept { return (L + 3) & ~3; }

// ---------------------------------------------------------------------------
// Driver entry point & per-device helpers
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
  struct SmemEntry {
    const void* fn;
    int dev;
    int bytes;
  };
  static std::mutex mtx;
  static auto* entries = new std::vector<SmemEntry>();
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  const void* kptr = reinterpret_cast<const void*>(kernel);
  std::lock_guard<std::mutex> lock(mtx);
  for (const auto& e : *entries) {
    if (e.fn == kptr && e.dev == dev && e.bytes >= bytes) return cudaSuccess;
  }
  if (stream != nullptr) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
      return cudaErrorStreamCaptureUnsupported;
    }
  }
  err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err != cudaSuccess) return err;
  for (auto& e : *entries) {
    if (e.fn == kptr && e.dev == dev) {
      e.bytes = bytes;
      return cudaSuccess;
    }
  }
  entries->push_back(SmemEntry{kptr, dev, bytes});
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
    fprintf(stderr, "sm90a_fwd_ws: cuTensorMapEncodeTiled unavailable (%s)\n", label);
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
    fprintf(stderr, "sm90a_fwd_ws: cuTensorMapEncodeTiled(%s) failed: %d\n", label, static_cast<int>(st));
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
__device__ __forceinline__ void arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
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
__device__ __forceinline__ void named_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void prefetch_map(const void* m) {
  asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory");
}
__device__ __forceinline__ uint64_t l2_policy_ef() {
  uint64_t p = 0;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t l2_policy_el() {
  uint64_t p = 0;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void load_2d(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void load_2d_ef(const void* map, uint32_t dst, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4}], [%2], %5;\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void load_3d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void load_3d_pol(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5}], [%2], %6;\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
__device__ __forceinline__ void load_4d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void load_4d_pol(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2, int c3, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5, %6}], [%2], %7;\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}
__device__ __forceinline__ void store_2d(const void* map, uint32_t src, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void store_2d_pol(const void* map, uint32_t src, int c0, int c1, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3}], [%1], %4;\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void store_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void store_3d_pol(
    const void* map, uint32_t src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3, %4}], [%1], %5;\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
__device__ __forceinline__ void store_4d(
    const void* map, uint32_t src, int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void store_4d_pol(
    const void* map, uint32_t src, int c0, int c1, int c2, int c3, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3, %4, %5}], [%1], %6;\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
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
template <int Count> __device__ __forceinline__ void fence_regs(float (&regs)[Count]) {
#pragma unroll
  for (float& elem : regs) {
    asm volatile("" : "+f"(elem) :: "memory");
  }
}
template <int Count> __device__ __forceinline__ void fence_regs(uint32_t (&regs)[Count]) {
#pragma unroll
  for (uint32_t& elem : regs) {
    asm volatile("" : "+r"(elem) :: "memory");
  }
}
template <int N> __device__ __forceinline__ void reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int N> __device__ __forceinline__ void reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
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

#define WS_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define WS_D16(b) WS_D8(b), WS_D8(b+8)
#define WS_D32(b) WS_D16(b), WS_D16(b+16)
#define WS_D64(b) WS_D32(b), WS_D32(b+32)
#define WS_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define WS_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define WS_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int TB>
__device__ __forceinline__ void mma_rs_n16(float (&d)[8], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, "
      "{%8,%9,%10,%11}, %12, p, 1, 1, %14;\n}\n"
      : WS_D8(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n32(float (&d)[16], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " WS_L16 ", {%16,%17,%18,%19}, %20, p, 1, 1, %22;\n}\n"
      : WS_D16(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WS_L32 ", {%32,%33,%34,%35}, %36, p, 1, 1, %38;\n}\n"
      : WS_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n128(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " WS_L64 ", {%64,%65,%66,%67}, %68, p, 1, 1, %70;\n}\n"
      : WS_D64(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}

__device__ __forceinline__ void ldsm_x4(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
}
__device__ __forceinline__ void stsm_x4(
    uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float sigmoid_t(float x) {
  const float half_x = 0.5f * x;
  float th = 0.f;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(half_x));
  return fmaf(th, 0.5f, 0.5f);
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
__device__ __forceinline__ float2 bf2f(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ float bf16_rn(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ void load_bias_tile_swz_f32(
    uint32_t row_base, int lcol8, int x7, float (&dst)[32]) {
#pragma unroll
  for (int blk = 0; blk < 4; ++blk) {
    const uint32_t col_swz = static_cast<uint32_t>(((2 * blk + lcol8) & 7) ^ x7) << 4;
    uint32_t packed[4];
    ldsm_x4(row_base + col_swz, packed);
    const int out_base = blk * 8;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 vals = bf2f(packed[p]);
      dst[out_base + 2 * p] = vals.x;
      dst[out_base + 2 * p + 1] = vals.y;
    }
  }
}
__device__ __forceinline__ void ln_affine_pack_128(
    const uint32_t (&src)[8][4], uint32_t (&dst)[8][4],
    const float* gamma_ptr, const float* beta_ptr, int t4,
    float mean0, float rstd0, float mean1, float rstd1,
    bool live0, bool live1) {
#pragma unroll
  for (int grp = 0; grp < 8; ++grp) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int ch = 16 * grp + 8 * half + 2 * t4;
      const float2 gv = *reinterpret_cast<const float2*>(gamma_ptr + ch);
      const float2 bv = *reinterpret_cast<const float2*>(beta_ptr + ch);
      const float2 x_lo = bf2f(src[grp][2 * half]);
      const float2 x_hi = bf2f(src[grp][2 * half + 1]);
      dst[grp][2 * half] = live0
          ? pack2(fmaf((x_lo.x - mean0) * rstd0, gv.x, bv.x),
                  fmaf((x_lo.y - mean0) * rstd0, gv.y, bv.y))
          : 0u;
      dst[grp][2 * half + 1] = live1
          ? pack2(fmaf((x_hi.x - mean1) * rstd1, gv.x, bv.x),
                  fmaf((x_hi.y - mean1) * rstd1, gv.y, bv.y))
          : 0u;
    }
  }
}
__device__ __forceinline__ void ln_affine_pack_inplace_128(
    uint32_t (&frag)[8][4],
    const float* gamma_ptr, const float* beta_ptr, int t4,
    float mean0, float rstd0, float mean1, float rstd1,
    bool live0, bool live1) {
#pragma unroll
  for (int grp = 0; grp < 8; ++grp) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int ch = 16 * grp + 8 * half + 2 * t4;
      const float2 gv = *reinterpret_cast<const float2*>(gamma_ptr + ch);
      const float2 bv = *reinterpret_cast<const float2*>(beta_ptr + ch);
      const float2 x_lo = bf2f(frag[grp][2 * half]);
      const float2 x_hi = bf2f(frag[grp][2 * half + 1]);
      frag[grp][2 * half] = live0
          ? pack2(fmaf((x_lo.x - mean0) * rstd0, gv.x, bv.x),
                  fmaf((x_lo.y - mean0) * rstd0, gv.y, bv.y))
          : 0u;
      frag[grp][2 * half + 1] = live1
          ? pack2(fmaf((x_hi.x - mean1) * rstd1, gv.x, bv.x),
                  fmaf((x_hi.y - mean1) * rstd1, gv.y, bv.y))
          : 0u;
    }
  }
}
__device__ __forceinline__ void release_ring_stage(
    int bar_id, uint32_t empty_bar, int lane, int& stage, int& phase, int nstages) {
  named_sync(bar_id, 128);
  if (lane == 0) arrive(empty_bar);
  stage += 1;
  if (stage == nstages) {
    stage = 0;
    phase ^= 1;
  }
}
__device__ __forceinline__ float quad_sum_u(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float quad_max_u(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ uint32_t sw128_off(uint32_t base, int row, int c16) {
  return base + static_cast<uint32_t>(row) * 128u + (static_cast<uint32_t>(c16 ^ (row & 7)) << 4);
}
__device__ __forceinline__ void prefetch_keep_row_u32x8(
    uint32_t (&k)[8], const uint8_t* row_p, int t4, bool live) {
  if (!live) {
#pragma unroll
    for (int i = 0; i < 8; ++i) k[i] = 0u;
    return;
  }
  if ((reinterpret_cast<uintptr_t>(row_p) & 15u) == 0u) {
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(row_p + t4 * 32));
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(row_p + t4 * 32 + 16));
    k[0] = v0.x; k[1] = v0.y; k[2] = v0.z; k[3] = v0.w;
    k[4] = v1.x; k[5] = v1.y; k[6] = v1.z; k[7] = v1.w;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int off = t4 * 32 + i * 4;
      k[i] = static_cast<uint32_t>(__ldg(row_p + off + 0)) |
             (static_cast<uint32_t>(__ldg(row_p + off + 1)) << 8) |
             (static_cast<uint32_t>(__ldg(row_p + off + 2)) << 16) |
             (static_cast<uint32_t>(__ldg(row_p + off + 3)) << 24);
    }
  }
}
__device__ __forceinline__ uint16_t extract_keep_u16_shfl(
    const uint32_t (&k)[8], int i, int lane) {
  const int q = i >> 2, r = i & 3, base4 = lane & ~3;
  const uint32_t m4 = 0xfu << base4;
  const uint32_t e0 = __shfl_sync(m4, k[2 * r + 0], base4 | q);
  const uint32_t e1 = __shfl_sync(m4, k[2 * r + 1], base4 | q);
  const uint32_t w = (lane & 2) ? e1 : e0;
  return static_cast<uint16_t>((lane & 1) ? (w >> 16) : (w & 0xffffu));
}
__device__ __forceinline__ float apply_drop_f32(float x_bf_val, uint8_t keep, float inv_kr) {
  return keep ? bf16_rn(x_bf_val * inv_kr) : 0.f;
}
__device__ __forceinline__ void init_mask_bits(
    uint32_t* s_m, int L, const uint8_t* __restrict__ MASK, int tid) {
  if (tid < 32) {
    const int nw = min((L + 31) >> 5, kMaskWords);
    uint32_t has_dead = 0u, any_live = 0u;
    if (MASK == nullptr) {
      any_live = (L > 0) ? 1u : 0u;
      for (int i = tid; i < nw; i += 32) {
        const int rem = L - i * 32;
        s_m[i] = (rem >= 32) ? 0xffffffffu : ((1u << rem) - 1u);
      }
      for (int i = nw + tid; i < kMaskWords; i += 32) s_m[i] = 0u;
    } else {
      for (int i = 0; i < nw; ++i) {
        const int idx = i * 32 + tid;
        const bool in_b = (idx < L);
        const bool ok = in_b && (__ldg(MASK + idx) != 0);
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
        const uint32_t v = __ballot_sync(0xFFFFFFFFu, in_b);
        if (m != v) has_dead = 1u;
        any_live |= m;
        if (tid == 0) s_m[i] = m;
      }
      for (int i = nw + tid; i < kMaskWords; i += 32) s_m[i] = 0u;
    }
    if (tid == 0) {
      s_m[kMaskWords] = has_dead;
      s_m[kMaskWords + 1] = any_live;
    }
  }
}
__device__ __forceinline__ bool mask_bit(const uint32_t* s_m, int idx) {
  return (idx >= 0 && idx < kMaxL) && (((s_m[idx >> 5] >> (idx & 31)) & 1u) != 0u);
}
__device__ __forceinline__ void sanitize_tile_rows(
    uint8_t* tile_sm, int rows, const uint32_t* s_m, int j_row0, int tid_256) {
  for (int r = tid_256; r < rows; r += 256) {
    if (!mask_bit(s_m, j_row0 + r)) {
      uint4* p = reinterpret_cast<uint4*>(tile_sm + r * 64);
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      p[0] = z; p[1] = z; p[2] = z; p[3] = z;
    }
  }
}
__device__ __forceinline__ void emit_bias_row_from_smem(
    int L, int bias_ld, int i_row, int j_row, int tr_out,
    const unsigned char* raw, uint32_t sBase, uint32_t sLo, uint32_t sHi, int row_in_tile,
    const float* __restrict__ gm_next, const float* __restrict__ bt_next,
    const bf* __restrict__ wb_next, float eps_next, float inv_scale,
    const uint8_t* __restrict__ mask_u8, int all_dead,
    bf* __restrict__ bias_out, int lane) {
  const int bq = tr_out ? j_row : i_row;
  const int bk = tr_out ? i_row : j_row;
  const bool keep_k = (mask_u8 == nullptr) || (__ldg(mask_u8 + bk) != 0) || (bk == 0 && all_dead);
  const bool rlive = (mask_u8 == nullptr) || (__ldg(mask_u8 + i_row) != 0 && __ldg(mask_u8 + j_row) != 0);
  if (!rlive) {
    if (lane == 0) {
      const bf bv = __float2bfloat16_rn(keep_k ? 0.f : -INFINITY);
#pragma unroll
      for (int h = 0; h < NH; ++h)
        bias_out[(static_cast<long>(h) * L + bq) * bias_ld + bk] = bv;
    }
    return;
  }
  const int col = lane * 4;
  const uint32_t base = (col < 64) ? sLo : sHi;
  const uint32_t addr = sw128_off(base, row_in_tile, (col & 63) >> 3) + ((col & 7) * 2);
  const float2 a0 = bf2f(*reinterpret_cast<const uint32_t*>(raw + (addr - sBase)));
  const float2 a1 = bf2f(*reinterpret_cast<const uint32_t*>(raw + (addr + 4 - sBase)));
  const float mu = warp_sum((a0.x + a0.y) + (a1.x + a1.y)) * (1.f / C);
  const float v = warp_sum((a0.x - mu) * (a0.x - mu) + (a0.y - mu) * (a0.y - mu) +
                           (a1.x - mu) * (a1.x - mu) + (a1.y - mu) * (a1.y - mu));
  const float rs = rsqrtf(v * (1.f / C) + eps_next);
  const float2 gm0 = __ldg(reinterpret_cast<const float2*>(gm_next + col));
  const float2 gm1 = __ldg(reinterpret_cast<const float2*>(gm_next + col + 2));
  const float2 bt0 = __ldg(reinterpret_cast<const float2*>(bt_next + col));
  const float2 bt1 = __ldg(reinterpret_cast<const float2*>(bt_next + col + 2));
  const float y0 = bf16_rn(fmaf((a0.x - mu) * rs, gm0.x, bt0.x));
  const float y1 = bf16_rn(fmaf((a0.y - mu) * rs, gm0.y, bt0.y));
  const float y2 = bf16_rn(fmaf((a1.x - mu) * rs, gm1.x, bt1.x));
  const float y3 = bf16_rn(fmaf((a1.y - mu) * rs, gm1.y, bt1.y));
  float hacc[NH];
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    const float2 w0 = bf2f(__ldg(reinterpret_cast<const uint32_t*>(wb_next + h * C + col)));
    const float2 w1 = bf2f(__ldg(reinterpret_cast<const uint32_t*>(wb_next + h * C + col + 2)));
    hacc[h] = warp_sum(fmaf(y0, w0.x, fmaf(y1, w0.y, fmaf(y2, w1.x, y3 * w1.y))));
  }
  if (lane == 0) {
#pragma unroll
    for (int h = 0; h < NH; ++h)
      bias_out[(static_cast<long>(h) * L + bq) * bias_ld + bk] =
          __float2bfloat16_rn(keep_k ? (hacc[h] * inv_scale) : -INFINITY);
  }
}

// ===========================================================================
// KERNEL 1: Zero-G Persistent W3-Pinned F1 (384 thr, 202 KiB SMEM, NX=3 sX!)
//   Writes Q, K, V (+ optional B); SKIPS G completely (-25% FLOPs, -164 MB/call!).
//   Uses W4-mapped weights (reads c=0,1,2 = Wq,Wk,Wv = 96 KiB).
// ===========================================================================
namespace w14_f1p {
constexpr int BM = 128, NX = 3, XT = BM * C, WT = 3 * C * C, WBT = 16 * C, THREADS = 384;
constexpr int SMEM = (WT + WBT + NX * XT) * 2 + 2 * C * 4 + 512;  // 202,240 B <= 232,448 B
static_assert(SMEM <= kMaxSmem, "w14_f1p smem");
}  // namespace w14_f1p

template <bool SKIP_BIAS, bool STORE_EL = false>
__global__ void __launch_bounds__(w14_f1p::THREADS, 1) w14_f1_qkv_p_kernel(
    int L, int bias_ld, int T, int nchunks, int ntiles, float eps, float inv_scale, int tr,
    const __grid_constant__ CUtensorMap tma_x,
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_wb,
    const float* __restrict__ LNW, const float* __restrict__ LNB,
    const uint8_t* __restrict__ MASK,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    bf* __restrict__ BIAS,
    const int* __restrict__ ANY_LIVE,
    const bf* __restrict__ BIAS_IN_REPACK = nullptr,
    int bias_in_ld = 0) {
  using namespace w14_f1p;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sW = sa(raw), sWb = sW + WT * 2, sX = sWb + WBT * 2, sGB = sX + NX * XT * 2, bar0 = sGB + 2 * C * 4;
  float* gb = reinterpret_cast<float*>(raw + (sGB - sW));
  const uint32_t wf = bar0;
  auto xf = [&](int s) { return bar0 + 8u + 8u * s; };
  auto xe = [&](int s) { return bar0 + 8u + 8u * (NX + s); };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid < 2 * C) gb[tid] = (tid < C) ? __ldg(LNW + tid) : __ldg(LNB + tid - C);
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sW));
    bar_init(bars, 1);
    for (int k = 0; k < NX; ++k) { bar_init(bars + 1 + k, 1); bar_init(bars + 1 + NX + k, 8); }
    bar_init_fence();
  }
  __syncthreads();
  // W15-4: Preload immutable sW/sWb (+ descriptor prefetch) ahead of pdl_wait().
  if (tid == 0) {
    prefetch_map(&tma_w); prefetch_map(&tma_wb); prefetch_map(&tma_x);
    expect_tx(wf, (WT + WBT) * 2);
    for (int kh = 0; kh < 2; ++kh) {
      for (int c = 0; c < 3; ++c)
        load_2d(&tma_w, sW + (kh * 3 * C + c * C) * 128, wf, kh * 64, c * C);
      load_2d(&tma_wb, sWb + kh * 16 * 128, wf, kh * 64, 0);
    }
  }
  tc2::trunk::l2_pdl::pdl_wait();

  const int cpr = (L + 63) >> 6;
  auto decode_f1t = [&](int t, int& cid0, int& cid1, bool& has1) {
    const int n_full = nchunks >> 1, sms_ = static_cast<int>(gridDim.x);
    const int wf_ = n_full / sms_, tp = n_full - wf_ * sms_;
    if (tp > 0 && tp <= (sms_ >> 1)) {
      const int pt = wf_ * sms_;
      if (t < pt) { cid0 = 2 * t; cid1 = 2 * t + 1; has1 = true; }
      else { cid0 = 2 * pt + (t - pt); cid1 = cid0; has1 = false; }
    } else {
      cid0 = 2 * t; has1 = (cid0 + 1 < nchunks); cid1 = has1 ? (cid0 + 1) : cid0;
    }
  };
  const int n_full_f1 = nchunks >> 1, wf_f1 = n_full_f1 / static_cast<int>(gridDim.x);
  const int tp_f1 = n_full_f1 - wf_f1 * static_cast<int>(gridDim.x);
  const int ntasks_f1 = (tp_f1 > 0 && tp_f1 <= (static_cast<int>(gridDim.x) >> 1))
                            ? (wf_f1 * static_cast<int>(gridDim.x) + 2 * tp_f1 + (nchunks & 1))
                            : ntiles;
  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      int st = 0, ph = 0;
      const uint64_t pol_ef = l2_policy_ef();
      for (int t = blockIdx.x; t < ntasks_f1; t += gridDim.x) {
        int c0, c1; bool h1; decode_f1t(t, c0, c1, h1);
        wait(xe(st), ph ^ 1);
        expect_tx(xf(st), (h1 ? XT : (XT / 2)) * 2);
        const int kk_n = h1 ? 2 : 1;
        for (int k = 0; k < kk_n; ++k) {
          const int cid = k ? c1 : c0;
          if (tr) {
            const int ik = cid / cpr, jk = (cid - ik * cpr) * 64;
            for (int kh = 0; kh < 2; ++kh)
              load_4d_pol(&tma_x, sX + (st * XT + kh * BM * 64 + k * 64 * 64) * 2, xf(st), kh * 64, jk, ik, 0, pol_ef);
          } else {
            const int r0 = cid * 64;
            for (int kh = 0; kh < 2; ++kh)
              load_2d_ef(&tma_x, sX + (st * XT + kh * BM * 64 + k * 64 * 64) * 2, xf(st), kh * 64, r0, pol_ef);
          }
        }
        if (++st == NX) { st = 0; ph ^= 1; }
      }
      tc2::trunk::l2_pdl::pdl_launch_dependents();
    } else if constexpr (SKIP_BIAS) {
      if (tid >= 32 && BIAS_IN_REPACK != nullptr && BIAS != nullptr) {
        const int w_r = (tid - 32) >> 5, ln = tid & 31;
        const int total_rows = NH * L, step_r = static_cast<int>(gridDim.x) * 3;
        const bf zbf = __float2bfloat16_rn(0.f);
        for (int r = static_cast<int>(blockIdx.x) * 3 + w_r; r < total_rows; r += step_r) {
          const bf* src = BIAS_IN_REPACK + static_cast<long>(r) * bias_in_ld;
          bf* dst = BIAS + static_cast<long>(r) * bias_ld;
          for (int k = ln; k < L; k += 32) dst[k] = __ldg(src + k);
          for (int k = L + ln; k < bias_ld; k += 32) dst[k] = zbf;
        }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, Tt = tid - 128 * wg, wi = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  wait(wf, 0);
  bool f1_all_dead = false;
  if constexpr (!SKIP_BIAS) {
    if (ANY_LIVE != nullptr) {
      f1_all_dead = (*ANY_LIVE == 0);
    } else if (MASK != nullptr) {
      uint32_t any_live = 0u;
      for (int i = lane; i < L; i += 32) any_live |= (__ldg(MASK + i) != 0) ? 1u : 0u;
      f1_all_dead = (__any_sync(0xffffffffu, any_live != 0u) == 0);
    }
  }
  const uint64_t pol_el = STORE_EL ? l2_policy_el() : 0ULL;
  int st = 0, ph = 0;
  for (int t = blockIdx.x; t < ntasks_f1; t += gridDim.x) {
    const uint32_t xs = sX + st * XT * 2;
    int c0, c1; bool h1; decode_f1t(t, c0, c1, h1);
    const bool valid_w = (w == 0) || h1;
    const int cid_c = (w == 0) ? c0 : c1;
    const int i0_c = tr ? (cid_c / cpr) : ((cid_c * 64) / L);
    const int j0_c = tr ? ((cid_c - i0_c * cpr) * 64) : (cid_c * 64 - i0_c * L);
    const int r0_w = cid_c * 64;
    const int split_c = tr ? 64 : (L - j0_c);
    wait(xf(st), ph);
    if (!valid_w) {
      release_ring_stage(3 + w, xe(st), lane, st, ph, NX);
      continue;
    }
    auto tile_addr = [&](int tile_col) {
      const uint32_t panel_off = static_cast<uint32_t>(tile_col >> 3) * (BM * 128u);
      const uint32_t swz_col = static_cast<uint32_t>((tile_col & 7) ^ (lrow & 7)) << 4;
      return xs + panel_off + static_cast<uint32_t>(lrow) * 128u + swz_col;
    };
    uint32_t xa[8][4];
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) ldsm_x4(tile_addr(2 * grp + lcol8), xa[grp]);
    constexpr float kInvChan = 1.0f / static_cast<float>(C);
    float sum_row[2] = {0.f, 0.f};
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
      const float2 lo0 = bf2f(xa[grp][0]), lo1 = bf2f(xa[grp][2]);
      const float2 hi0 = bf2f(xa[grp][1]), hi1 = bf2f(xa[grp][3]);
      sum_row[0] += (lo0.x + lo0.y) + (lo1.x + lo1.y);
      sum_row[1] += (hi0.x + hi0.y) + (hi1.x + hi1.y);
    }
    const float mu0 = quad_sum_u(sum_row[0]) * kInvChan;
    const float mu1 = quad_sum_u(sum_row[1]) * kInvChan;
    float var_row[2] = {0.f, 0.f};
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
      const float2 lo0 = bf2f(xa[grp][0]), lo1 = bf2f(xa[grp][2]);
      const float2 hi0 = bf2f(xa[grp][1]), hi1 = bf2f(xa[grp][3]);
      const float d0x = lo0.x - mu0, d0y = lo0.y - mu0, d1x = lo1.x - mu0, d1y = lo1.y - mu0;
      const float e0x = hi0.x - mu1, e0y = hi0.y - mu1, e1x = hi1.x - mu1, e1y = hi1.y - mu1;
      var_row[0] += d0x * d0x + d0y * d0y + d1x * d1x + d1y * d1y;
      var_row[1] += e0x * e0x + e0y * e0y + e1x * e1x + e1y * e1y;
    }
    const float r0 = rsqrtf(quad_sum_u(var_row[0]) * kInvChan + eps);
    const float r1 = rsqrtf(quad_sum_u(var_row[1]) * kInvChan + eps);
    const int row_base = 16 * wi + g8;
    const int row_alt = row_base + 8;
    const bool wr0 = (row_base >= split_c), wr1 = (row_alt >= split_c);
    const int ic0 = wr0 ? (i0_c + 1) : i0_c, jc0 = wr0 ? (row_base - split_c) : (j0_c + row_base);
    const int ic1 = wr1 ? (i0_c + 1) : i0_c, jc1 = wr1 ? (row_alt - split_c) : (j0_c + row_alt);
    const bool inb0 = tr ? (jc0 < L) : ((r0_w + row_base) < T);
    const bool inb1 = tr ? (jc1 < L) : ((r0_w + row_alt) < T);
    const bool live0 = valid_w && inb0 && (!MASK || (__ldg(MASK + ic0) && __ldg(MASK + jc0)));
    const bool live1 = valid_w && inb1 && (!MASK || (__ldg(MASK + ic1) && __ldg(MASK + jc1)));
    uint32_t ya[8][4];
    ln_affine_pack_128(xa, ya, gb, gb + C, t4, mu0, r0, mu1, r1, live0, live1);
    const CUtensorMap* out_maps[3] = {&tma_q, &tma_k, &tma_v};
    float accs[2][64];
    auto issue = [&](float (&acc)[64], int c) {
      wg_fence();
#pragma unroll
      for (int grp = 0; grp < 8; ++grp)
        mma_rs_n128<0>(acc, ya[grp], desc_k128(sW + ((grp >> 2) * 3 * C + c * C) * 128 + (grp & 3) * 32), grp ? 1u : 0u);
      wg_commit();
    };
    issue(accs[0], 0);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float (&acc)[64] = accs[c & 1];
      if (c + 1 < 3) { issue(accs[(c + 1) & 1], c + 1); wg_wait<1>(); } else wg_wait<0>();
      fence_regs(acc);
      if (c > 0) {
        if (Tt == 0) bulk_wait_read<0>();
        named_sync(3 + w, 128);
      }
#pragma unroll
      for (int i2 = 0; i2 < 8; ++i2) {
        const uint32_t p0 = pack2(acc[8 * i2 + 0], acc[8 * i2 + 1]);
        const uint32_t p1 = pack2(acc[8 * i2 + 2], acc[8 * i2 + 3]);
        const uint32_t p2 = pack2(acc[8 * i2 + 4], acc[8 * i2 + 5]);
        const uint32_t p3 = pack2(acc[8 * i2 + 6], acc[8 * i2 + 7]);
        stsm_x4(tile_addr(2 * i2 + lcol8), p0, p1, p2, p3);
      }
      fence_proxy_async();
      named_sync(3 + w, 128);
      if (Tt == 0 && valid_w) {
        for (int kh = 0; kh < 2; ++kh) {
          if (tr) {
            if constexpr (STORE_EL) store_3d_pol(out_maps[c], xs + kh * BM * 128 + 64 * w * 128, kh * 64, j0_c, i0_c, pol_el);
            else store_3d(out_maps[c], xs + kh * BM * 128 + 64 * w * 128, kh * 64, j0_c, i0_c);
          } else {
            if constexpr (STORE_EL) store_2d_pol(out_maps[c], xs + kh * BM * 128 + 64 * w * 128, kh * 64, r0_w, pol_el);
            else store_2d(out_maps[c], xs + kh * BM * 128 + 64 * w * 128, kh * 64, r0_w);
          }
        }
        bulk_commit();
      }
    }
    if constexpr (!SKIP_BIAS) {
      float acc[8];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n16<0>(acc, ya[kb], desc_k128(sWb + (kb >> 2) * 16 * 128 + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      if (t4 < 2 && valid_w) {
        const bool all_dead = f1_all_dead;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (hf ? inb1 : inb0) {
            const int ic = hf ? ic1 : ic0;
            const int jc = hf ? jc1 : jc0;
            const bool keep = (MASK == nullptr) || (__ldg(MASK + jc) != 0) || (jc == 0 && all_dead);
#pragma unroll
            for (int head_slot = 0; head_slot < 2; ++head_slot) {
              const int head_idx = 2 * t4 + head_slot;
              const float bval = keep ? (acc[2 * hf + head_slot] * inv_scale) : -INFINITY;
              const long lin_off = (static_cast<long>(head_idx) * L + ic) * bias_ld + jc;
              BIAS[lin_off] = __float2bfloat16_rn(bval);
            }
          }
        }
      }
    }
    if (Tt == 0 && valid_w) bulk_wait_read<0>();
    release_ring_stage(3 + w, xe(st), lane, st, ph, NX);
  }
}

// ===========================================================================
// KERNEL 2: 264-CTA Persistent 2-CTA/SM (4 WGs/SM) sWo-Pinned F2F3
//   128 regs/thr, 0 B spills, 109,568 B SMEM (2 CTAs/SM = 219,136 B <= 232,448 B).
//   Pins sWo (32 KiB) ONCE per SM (264x vs 10,400x L2 loads -> -325 MB L2/call @ L=800),
//   keeps all 4 heads BF16 O in registers (ob0/ob1 = 16 regs), reuses sK/sV/sB (64 KiB)
//   during F3 for sOg (16 KiB) + sZ (16 KiB) + sG (16 KiB) or sWg (32 KiB, L2-hot).
//   RECOMP_G=true pairs with w14_f1_qkv_p_kernel to skip G HBM3 write+read on rec0.
//   Coalesced uint4 keep_u8 loads run after Wo wg_wait<0>() (zero register spill, zero U8 stall).
// ===========================================================================
struct WopinLayout {
  static constexpr int BM = 64, BK = 64, KVT = BK * D, BT = BM * BK, QT = BM * D, PT = BM * C;
  static constexpr int STG_BYTES = (2 * KVT + BT) * 2;        // 16 KiB
  static constexpr int OFF_Q    = 2 * 2 * STG_BYTES;          // 64 KiB
  static constexpr int OFF_WO   = OFF_Q + 2 * QT * 2;         // 72 KiB
  static constexpr int OFF_GB   = OFF_WO + C * C * 2;         // 104 KiB (sWo: 32 KiB)
  static constexpr int OFF_CTRL = OFF_GB + 2 * C * 4;         // 105 KiB
  static constexpr int SMEM     = OFF_CTRL + 2048;            // 109,568 B
  static_assert(SMEM * 2 <= kMaxSmem, "WopinLayout 2 CTAs/SM smem");
};

template <bool SAVE_O, bool SAVE_LSE, bool ADD_RES, bool HAS_DROP,
          int TAIL_N, bool HAS_MASK, bool RECOMP_G>
__global__ void __launch_bounds__(256, 2) w14_f2f3_wopin_kernel(
    int L, int bias_ld, int lse_ld, int nk_total, int nk_full, int rem, int tr,
    float scl, float eps,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap bmap,
    const __grid_constant__ CUtensorMap gmap,
    const __grid_constant__ CUtensorMap wgmap,
    const __grid_constant__ CUtensorMap womap,
    const __grid_constant__ CUtensorMap omap,
    const __grid_constant__ CUtensorMap xmap,
    const __grid_constant__ CUtensorMap ymap,
    bf* __restrict__ O_RAW,
    bf* __restrict__ Y_RAW,
    float* __restrict__ LSE,
    const float* __restrict__ LNW,
    const float* __restrict__ LNB,
    const float* __restrict__ GB,
    const float* __restrict__ BO,
    const uint8_t* __restrict__ MASK,
    const uint8_t* __restrict__ KEEP_U8,
    const float* __restrict__ KR_PTR) {
  static_assert(!(RECOMP_G && SAVE_O), "RECOMP_G only valid when !SAVE_O");
  static_assert(TAIL_N == 0 || TAIL_N == 16 || TAIL_N == 32 || TAIL_N == 64, "valid TAIL_N");
  constexpr int BM = WopinLayout::BM, BK = WopinLayout::BK;
  constexpr int KVT = WopinLayout::KVT;
  constexpr int QT = WopinLayout::QT, PT = WopinLayout::PT;
  constexpr int STG_BYTES = WopinLayout::STG_BYTES;

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  auto sK_ = [&](int w, int st) { return sBase + (w * 2 + st) * STG_BYTES; };
  auto sV_ = [&](int w, int st) { return sK_(w, st) + KVT * 2; };
  auto sB_ = [&](int w, int st) { return sV_(w, st) + KVT * 2; };
  auto sQ_ = [&](int w) { return sBase + WopinLayout::OFF_Q + w * QT * 2; };
  const uint32_t sWo = sBase + WopinLayout::OFF_WO;
  // Reuse sK/sV/sB (64 KiB) during F3: sOg (16) + sZ (16) + sG (16) or sWg (32).
  const uint32_t sOg = sBase;
  const uint32_t sZ  = sBase + PT * 2;
  const uint32_t sG  = sBase + 2 * PT * 2;
  const uint32_t sWg = sBase + 2 * PT * 2;
  float* gb_ln = reinterpret_cast<float*>(raw + WopinLayout::OFF_GB);
  const uint32_t bar0 = sBase + WopinLayout::OFF_CTRL;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + WopinLayout::OFF_CTRL + 256u);
  auto bf_ = [&](int w, int st) { return bar0 + 8u * (w * 2 + st); };
  auto bq_ = [&](int w) { return bar0 + 8u * (4 + w); };
  const uint32_t bw = bar0 + 8u * 6, bgz = bar0 + 8u * 7;

  const int tid = threadIdx.x, w = tid >> 7, Tt = tid & 127, wi = Tt >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;

  if constexpr (RECOMP_G) {
    if (tid < 2 * C) gb_ln[tid] = (tid < C) ? __ldg(LNW + tid) : __ldg(LNB + tid - C);
  }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + WopinLayout::OFF_CTRL);
    for (int i = 0; i < 8; ++i) bar_init(bars + i, 1);
    bar_init_fence();
  }
  if constexpr (HAS_MASK) init_mask_bits(s_m, L, MASK, tid);
  __syncthreads();
  // W15-4: Preload immutable sWo (+ descriptor prefetch) ahead of pdl_wait() so weight
  // fetch overlaps the preceding kernel's epilogue; wait(bw, 0) deferred to first F3.
  if (tid == 0) {
    prefetch_map(&womap);
    expect_tx(bw, C * C * 2);
    for (int kh = 0; kh < 2; ++kh) load_2d(&womap, sWo + kh * C * 128, bw, kh * 64, 0);
  }
  tc2::trunk::l2_pdl::pdl_wait();
  const bool has_dead = HAS_MASK ? (s_m[kMaskWords] != 0u) : false;
  bool wo_waited = false;

  const uint64_t pol_el = l2_policy_el(), pol_ef = l2_policy_ef();
  const bool use_ef_r = (L <= 256);  // W15-4: keep ef<=256 (protects K/V/B/W); NOEF_R for L>256
  int q_ph = 0, ph = 0, gz_ph = 0;
  const int ntasks = L * nk_total;

  for (int t = static_cast<int>(blockIdx.x); t < ntasks; t += static_cast<int>(gridDim.x)) {
    const int row_i = t / nk_total;
    const int qt = t - row_i * nk_total;

    if constexpr (HAS_MASK) {
      if (__builtin_expect(has_dead && !mask_bit(s_m, row_i), 0)) {
        const int q_base = qt * BM;
        for (int idx = tid; idx < BM * (C / 4); idx += 256) {
          const int rl = idx / (C / 4), c4 = (idx - rl * (C / 4)) * 4;
          const int qg_r = q_base + rl;
          if (qg_r < L) {
            const long zrow = tr ? (static_cast<long>(qg_r) * L + row_i) : (static_cast<long>(row_i) * L + qg_r);
            *reinterpret_cast<uint2*>(Y_RAW + zrow * C + c4) = make_uint2(0u, 0u);
            if constexpr (SAVE_O)
              *reinterpret_cast<uint2*>(O_RAW + (static_cast<long>(row_i) * L + qg_r) * C + c4) = make_uint2(0u, 0u);
          }
        }
        if constexpr (SAVE_LSE) {
          for (int idx = tid; idx < BM * NH; idx += 256) {
            const int rl = idx / NH, h = idx - rl * NH;
            if (q_base + rl < L) LSE[(static_cast<long>(row_i) * NH + h) * lse_ld + q_base + rl] = 0.f;
          }
        }
        continue;
      }
    }

    uint32_t ob0[8], ob1[8];
    auto fire_kvb = [&](int h, int j, int slot) {
      if (Tt == 0) {
        expect_tx(bf_(w, slot), STG_BYTES);
        load_3d_pol(&tma_k, sK_(w, slot), bf_(w, slot), h * D, j * BK, row_i, pol_el);
        load_3d_pol(&tma_v, sV_(w, slot), bf_(w, slot), h * D, j * BK, row_i, pol_el);
        load_3d_pol(&bmap, sB_(w, slot), bf_(w, slot), j * BK, qt * BM, h, pol_el);
      }
    };
    auto tile_live = [&](int j) { return !HAS_MASK || ((s_m[2 * j] | s_m[2 * j + 1]) != 0u); };
    auto tile_has_dead = [&](int j) { return HAS_MASK && ((s_m[2 * j] & s_m[2 * j + 1]) != 0xffffffffu); };

    for (int hi = 0; hi < 2; ++hi) {
      const int h = w * 2 + hi;
      if (Tt == 0) {
        expect_tx(bq_(w), QT * 2);
        if (use_ef_r) load_3d_pol(&tma_q, sQ_(w), bq_(w), h * D, qt * BM, row_i, pol_ef);
        else          load_3d(&tma_q, sQ_(w), bq_(w), h * D, qt * BM, row_i);
      }
      int first_j = 0;
      if constexpr (HAS_MASK) {
        if (__builtin_expect(has_dead, 0)) {
          while (first_j < nk_total && !tile_live(first_j)) ++first_j;
        }
      }
      if (first_j < nk_total) fire_kvb(h, first_j, 0);
      wait(bq_(w), q_ph); q_ph ^= 1;
      uint32_t qa[2][4]; const uint32_t qlane = sQ_(w) + lrow * D * 2;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        ldsm_x4(qlane + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), qa[ks]);
      fence_regs(qa[0]); fence_regs(qa[1]);

      float o[16] = {}, m[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
      uint32_t p[16] = {};
      int cur = 0, prev_valid = 0, next_j = first_j;

      auto find_next = [&](int j_after) {
        int jn = j_after + 1;
        if constexpr (HAS_MASK) {
          if (__builtin_expect(has_dead, 0)) {
            while (jn < nk_total && !tile_live(jn)) ++jn;
          }
        }
        return jn;
      };

      for (int j = first_j; j < nk_full; j = next_j) {
        const int nst = cur ^ 1;
        wait(bf_(w, cur), (ph >> cur) & 1u); ph ^= (1u << cur);
        next_j = find_next(j);
        const bool do_prev = HAS_MASK ? (prev_valid != 0) : (j > 0);
        if (do_prev) {
          const uint32_t vaddr = sV_(w, nst);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
            mma_rs_n32<1>(o, a, desc_mn64(vaddr + kk * 1024, 4096), 1u);
          }
          wg_commit();
        }
        float s[32];
        load_bias_tile_swz_f32(sB_(w, cur) + lrow * 128, lcol8, x7, s);
        fence_regs(s);
        wg_fence();
        mma_rs_n64<0>(s, qa[0], desc_k64(sK_(w, cur)), 1u);
        mma_rs_n64<0>(s, qa[1], desc_k64(sK_(w, cur) + 32), 1u);
        wg_commit();
        if (do_prev) { wg_wait<1>(); fence_regs(o); }
        if (next_j < nk_total) {
          fence_proxy_async(); named_sync(1 + w, 128);
          fire_kvb(h, next_j, nst);
        }
        wg_wait<0>(); fence_regs(s);

        if constexpr (HAS_MASK) {
          if (__builtin_expect(has_dead && tile_has_dead(j), 0)) {
            const uint32_t km0 = s_m[2 * j], km1 = s_m[2 * j + 1];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int c0 = 8 * i + 2 * t4;
              const uint32_t mw = (c0 < 32) ? km0 : km1;
              if (((mw >> (c0 & 31)) & 1u) == 0u) { s[4 * i + 0] = -INFINITY; s[4 * i + 2] = -INFINITY; }
              if (((mw >> ((c0 + 1) & 31)) & 1u) == 0u) { s[4 * i + 1] = -INFINITY; s[4 * i + 3] = -INFINITY; }
            }
          }
        }
        float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          m0 = fmaxf(m0, fmaxf(s[4 * i], s[4 * i + 1]));
          m1 = fmaxf(m1, fmaxf(s[4 * i + 2], s[4 * i + 3]));
        }
        m0 = quad_max_u(m0) * scl; m1 = quad_max_u(m1) * scl;
        const bool u0 = m0 > m[0] + kTau, u1 = m1 > m[1] + kTau;
        const float n0 = u0 ? m0 : m[0], n1 = u1 ? m1 : m[1];
        const float f0 = u0 ? ex2f(m[0] - n0) : 1.f, f1 = u1 ? ex2f(m[1] - n1) : 1.f;
        const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float p0 = ex2f(fmaf(s[4 * i + 0], scl, nm0));
          const float p1 = ex2f(fmaf(s[4 * i + 1], scl, nm0));
          const float p2 = ex2f(fmaf(s[4 * i + 2], scl, nm1));
          const float p3 = ex2f(fmaf(s[4 * i + 3], scl, nm1));
          s0 += p0 + p1; s1 += p2 + p3;
          p[2 * i + 0] = pack2(p0, p1); p[2 * i + 1] = pack2(p2, p3);
        }
        s0 = quad_sum_u(s0); s1 = quad_sum_u(s1);
        if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
          for (int i = 0; i < 4; ++i) { o[4*i]*=f0; o[4*i+1]*=f0; o[4*i+2]*=f1; o[4*i+3]*=f1; }
          l_r[0] = l_r[0]*f0 + s0; l_r[1] = l_r[1]*f1 + s1; m[0] = n0; m[1] = n1;
        } else { l_r[0] += s0; l_r[1] += s1; }
        prev_valid = 1;
        cur = nst;
      }

      if constexpr (TAIL_N > 0) {
        if (next_j == nk_full && nk_full < nk_total) {
          const int nst = cur ^ 1;
          wait(bf_(w, cur), (ph >> cur) & 1u); ph ^= (1u << cur);
          if (prev_valid) {
            const uint32_t vaddr = sV_(w, nst);
            wg_fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
              mma_rs_n32<1>(o, a, desc_mn64(vaddr + kk * 1024, 4096), 1u);
            }
            wg_commit();
          }
          constexpr int TN_ACC = TAIL_N / 2;
          constexpr int TN_CH = TAIL_N / 8;
          constexpr int PV_ST = (TAIL_N + 15) / 16;
          float st_[TN_ACC];
          const uint32_t btile = sB_(w, cur) + lrow * 128;
#pragma unroll
          for (int i2 = 0; i2 < PV_ST; ++i2) {
            uint32_t r4[4];
            ldsm_x4(btile + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
            const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
            st_[8*i2+0]=a0.x; st_[8*i2+1]=a0.y; st_[8*i2+2]=a1.x; st_[8*i2+3]=a1.y;
            st_[8*i2+4]=a2.x; st_[8*i2+5]=a2.y; st_[8*i2+6]=a3.x; st_[8*i2+7]=a3.y;
          }
          fence_regs(st_);
          wg_fence();
          if constexpr (TAIL_N == 16) {
            mma_rs_n16<0>(st_, qa[0], desc_k64(sK_(w, cur)), 1u);
            mma_rs_n16<0>(st_, qa[1], desc_k64(sK_(w, cur) + 32), 1u);
          } else if constexpr (TAIL_N == 32) {
            mma_rs_n32<0>(st_, qa[0], desc_k64(sK_(w, cur)), 1u);
            mma_rs_n32<0>(st_, qa[1], desc_k64(sK_(w, cur) + 32), 1u);
          } else {
            mma_rs_n64<0>(st_, qa[0], desc_k64(sK_(w, cur)), 1u);
            mma_rs_n64<0>(st_, qa[1], desc_k64(sK_(w, cur) + 32), 1u);
          }
          wg_commit();
          if (prev_valid) { wg_wait<1>(); fence_regs(o); }
          wg_wait<0>(); fence_regs(st_);
          const uint32_t tkm0 = HAS_MASK ? s_m[2 * nk_full] : 0xffffffffu;
          const uint32_t tkm1 = HAS_MASK ? s_m[2 * nk_full + 1] : 0xffffffffu;
          float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
          for (int i = 0; i < TN_CH; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const uint32_t mw = (c0 < 32) ? tkm0 : tkm1;
            const bool k0 = (c0 < rem) && (!has_dead || (((mw >> (c0 & 31)) & 1u) != 0u));
            const bool k1 = (c0 + 1 < rem) && (!has_dead || (((mw >> ((c0 + 1) & 31)) & 1u) != 0u));
            if (!k0) { st_[4 * i + 0] = -INFINITY; st_[4 * i + 2] = -INFINITY; }
            if (!k1) { st_[4 * i + 1] = -INFINITY; st_[4 * i + 3] = -INFINITY; }
            m0 = fmaxf(m0, fmaxf(st_[4 * i + 0], st_[4 * i + 1]));
            m1 = fmaxf(m1, fmaxf(st_[4 * i + 2], st_[4 * i + 3]));
          }
          m0 = quad_max_u(m0) * scl; m1 = quad_max_u(m1) * scl;
          const bool u0 = m0 > m[0] + kTau, u1 = m1 > m[1] + kTau;
          const float n0 = u0 ? m0 : m[0], n1 = u1 ? m1 : m[1];
          const float f0 = u0 ? ex2f(m[0] - n0) : 1.f, f1 = u1 ? ex2f(m[1] - n1) : 1.f;
          const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
          float s0 = 0.f, s1 = 0.f;
          uint32_t pt[PV_ST * 4] = {};
#pragma unroll
          for (int i = 0; i < TN_CH; ++i) {
            const float p0 = ex2f(fmaf(st_[4 * i + 0], scl, nm0));
            const float p1 = ex2f(fmaf(st_[4 * i + 1], scl, nm0));
            const float p2 = ex2f(fmaf(st_[4 * i + 2], scl, nm1));
            const float p3 = ex2f(fmaf(st_[4 * i + 3], scl, nm1));
            s0 += p0 + p1; s1 += p2 + p3;
            pt[2 * i + 0] = pack2(p0, p1); pt[2 * i + 1] = pack2(p2, p3);
          }
          s0 = quad_sum_u(s0); s1 = quad_sum_u(s1);
          if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { o[4*i]*=f0; o[4*i+1]*=f0; o[4*i+2]*=f1; o[4*i+3]*=f1; }
            l_r[0] = l_r[0]*f0 + s0; l_r[1] = l_r[1]*f1 + s1; m[0] = n0; m[1] = n1;
          } else { l_r[0] += s0; l_r[1] += s1; }
          const uint32_t vaddr = sV_(w, cur);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < PV_ST; ++kk) {
            uint32_t a[4] = {pt[4 * kk], pt[4 * kk + 1], pt[4 * kk + 2], pt[4 * kk + 3]};
            mma_rs_n32<1>(o, a, desc_mn64(vaddr + kk * 1024, 4096), 1u);
          }
          wg_commit(); wg_wait<0>(); fence_regs(o);
          prev_valid = 0;
        }
      }
      if (prev_valid) {
        const uint32_t vaddr = sV_(w, cur ^ 1);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
          mma_rs_n32<1>(o, a, desc_mn64(vaddr + kk * 1024, 4096), 1u);
        }
        wg_commit(); wg_wait<0>(); fence_regs(o);
      }

      const int q0_h = qt * BM + 16 * wi + g8;
      const uint32_t qmw_h = HAS_MASK ? s_m[2 * qt + (wi >> 1)] : 0xffffffffu;
      const bool v0 = (q0_h < L) && (!has_dead || (((qmw_h >> (q0_h & 31)) & 1u) != 0u));
      const bool v1 = (q0_h + 8 < L) && (!has_dead || (((qmw_h >> ((q0_h + 8) & 31)) & 1u) != 0u));
      const float inv0 = (v0 && l_r[0] > 0.f) ? (1.f / l_r[0]) : 0.f;
      const float inv1 = (v1 && l_r[1] > 0.f) ? (1.f / l_r[1]) : 0.f;
      if constexpr (SAVE_LSE) {
        if (t4 == 0) {
          const long lse_base = (static_cast<long>(row_i) * NH + h) * lse_ld;
          if (q0_h < L) LSE[lse_base + q0_h] = v0 ? ((m[0] > -INFINITY ? m[0] : 0.f) + __log2f(l_r[0] > 0.f ? l_r[0] : 1.f)) : 0.f;
          if (q0_h + 8 < L) LSE[lse_base + q0_h + 8] = v1 ? ((m[1] > -INFINITY ? m[1] : 0.f) + __log2f(l_r[1] > 0.f ? l_r[1] : 1.f)) : 0.f;
        }
      }
      if (hi == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ob0[2 * i + 0] = v0 ? pack2(o[4 * i] * inv0, o[4 * i + 1] * inv0) : 0u;
          ob0[2 * i + 1] = v1 ? pack2(o[4 * i + 2] * inv1, o[4 * i + 3] * inv1) : 0u;
        }
        // Order preceding ldmatrix reads of sQ/sK/sV/sB before hi=1 TMA overwrites them
        // (even when only one live 64-key tile existed so the in-loop barrier was skipped).
        fence_proxy_async();
        named_sync(1 + w, 128);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ob1[2 * i + 0] = v0 ? pack2(o[4 * i] * inv0, o[4 * i + 1] * inv0) : 0u;
          ob1[2 * i + 1] = v1 ? pack2(o[4 * i + 2] * inv1, o[4 * i + 3] * inv1) : 0u;
        }
      }
    }  // end hi=0..1

    // ---- F3 EPILOGUE (sWo ALREADY PINNED IN SMEM!) ----
    // Order the final F2 ldmatrix reads before F3 TMA reuses the staging buffers.
    fence_proxy_async();
    __syncthreads();
    if (tid == 0) {
      uint32_t tx = static_cast<uint32_t>((RECOMP_G ? (C * C) : PT) * 2 + (ADD_RES ? PT * 2 : 0));
      expect_tx(bgz, tx);
      for (int kh = 0; kh < 2; ++kh) {
        if constexpr (RECOMP_G) load_2d(&wgmap, sWg + kh * C * 128, bgz, kh * 64, 0);
        else if (use_ef_r)      load_3d_pol(&gmap, sG + kh * PT, bgz, kh * 64, qt * BM, row_i, pol_ef);
        else                    load_3d(&gmap, sG + kh * PT, bgz, kh * 64, qt * BM, row_i);
        if constexpr (ADD_RES) {
          if (tr) {
            if (use_ef_r) load_4d_pol(&xmap, sZ + kh * PT, bgz, kh * 64, qt * BM, row_i, 0, pol_ef);
            else          load_4d(&xmap, sZ + kh * PT, bgz, kh * 64, qt * BM, row_i, 0);
          } else {
            if (use_ef_r) load_3d_pol(&xmap, sZ + kh * PT, bgz, kh * 64, qt * BM, row_i, pol_ef);
            else          load_3d(&xmap, sZ + kh * PT, bgz, kh * 64, qt * BM, row_i);
          }
        }
      }
    }
#pragma unroll
    for (int i2 = 0; i2 < 2; ++i2) {
      stsm_x4(sOg + w * PT + lrow * 128 + (((2 * i2 + lcol8) ^ (lrow & 7)) << 4),
              ob0[4 * i2], ob0[4 * i2 + 1], ob0[4 * i2 + 2], ob0[4 * i2 + 3]);
      stsm_x4(sOg + w * PT + lrow * 128 + (((4 + 2 * i2 + lcol8) ^ (lrow & 7)) << 4),
              ob1[4 * i2], ob1[4 * i2 + 1], ob1[4 * i2 + 2], ob1[4 * i2 + 3]);
    }
    if constexpr (SAVE_O) {
      fence_proxy_async();
      named_sync(1 + w, 128);
      if (Tt == 0) { store_3d_pol(&omap, sOg + w * PT, w * 64, qt * BM, row_i, pol_ef); bulk_commit(); }
    }
    const int q0 = qt * BM + 16 * wi + g8;
    const uint32_t qmw = HAS_MASK ? s_m[2 * qt + (wi >> 1)] : 0xffffffffu;
    const bool v0 = (q0 < L) && (!has_dead || (((qmw >> (q0 & 31)) & 1u) != 0u));
    const bool v1 = (q0 + 8 < L) && (!has_dead || (((qmw >> ((q0 + 8) & 31)) & 1u) != 0u));
    if (!wo_waited) { wait(bw, 0); wo_waited = true; }
    wait(bgz, gz_ph); gz_ph ^= 1;
    __syncthreads();

    auto ch128 = [&](uint32_t base, int c16) {
      return base + (c16 >> 3) * PT + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4);
    };
    uint32_t ua[8][4];
    if constexpr (!RECOMP_G) {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t oo[4], gg[4];
        ldsm_x4(ch128(sOg, 2 * kb + lcol8), oo);
        ldsm_x4(ch128(sG,  2 * kb + lcol8), gg);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          float2 a = bf2f(gg[e]); const float2 b = bf2f(oo[e]);
          if (GB != nullptr) {
            const float2 gv = __ldg(reinterpret_cast<const float2*>(GB + 16 * kb + 8 * (e >> 1) + 2 * t4));
            a.x += gv.x; a.y += gv.y;
          }
          ua[kb][e] = pack2(sigmoid_t(a.x) * b.x, sigmoid_t(a.y) * b.y);
        }
      }
    } else {
      uint32_t ya[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) ldsm_x4(ch128(sZ, 2 * kb + lcol8), ya[kb]);
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const float2 a = bf2f(ya[kb][0]), b = bf2f(ya[kb][2]), c = bf2f(ya[kb][1]), d = bf2f(ya[kb][3]);
        sum0 += (a.x + a.y) + (b.x + b.y); sum1 += (c.x + c.y) + (d.x + d.y);
      }
      const float mu0 = quad_sum_u(sum0) * (1.f / C), mu1 = quad_sum_u(sum1) * (1.f / C);
      float var0 = 0.f, var1 = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const float2 a = bf2f(ya[kb][0]), b = bf2f(ya[kb][2]), c = bf2f(ya[kb][1]), d = bf2f(ya[kb][3]);
        var0 += (a.x-mu0)*(a.x-mu0)+(a.y-mu0)*(a.y-mu0)+(b.x-mu0)*(b.x-mu0)+(b.y-mu0)*(b.y-mu0);
        var1 += (c.x-mu1)*(c.x-mu1)+(c.y-mu1)*(c.y-mu1)+(d.x-mu1)*(d.x-mu1)+(d.y-mu1)*(d.y-mu1);
      }
      const float rs0 = rsqrtf(quad_sum_u(var0) * (1.f / C) + eps);
      const float rs1 = rsqrtf(quad_sum_u(var1) * (1.f / C) + eps);
      ln_affine_pack_inplace_128(ya, gb_ln, gb_ln + C, t4, mu0, rs0, mu1, rs1, v0, v1);
      // Half 0 -> stash ua0[4][4] into sOg[0..63] (via w==0) to keep peak regs <= 80 -> 0 B spill!
      {
        float gacc[32];
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb)
          mma_rs_n64<0>(gacc, ya[kb], desc_k128(sWg + (kb >> 2) * C * 128 + (kb & 3) * 32), kb ? 1u : 0u);
        wg_commit(); wg_wait<0>(); fence_regs(gacc);
        uint32_t u0[4][4];
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t oo[4]; ldsm_x4(ch128(sOg, 2 * kb + lcol8), oo);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int g_base = (kb * 2 + i) * 4;
            const int col = kb * 16 + i * 8 + 2 * t4;
            const float2 gv = (GB != nullptr) ? __ldg(reinterpret_cast<const float2*>(GB + col)) : make_float2(0.f, 0.f);
            const float2 b0 = bf2f(oo[2 * i + 0]), b1 = bf2f(oo[2 * i + 1]);
            u0[kb][2 * i + 0] = pack2(sigmoid_t(bf16_rn(gacc[g_base + 0]) + gv.x) * b0.x,
                                      sigmoid_t(bf16_rn(gacc[g_base + 1]) + gv.y) * b0.y);
            u0[kb][2 * i + 1] = pack2(sigmoid_t(bf16_rn(gacc[g_base + 2]) + gv.x) * b1.x,
                                      sigmoid_t(bf16_rn(gacc[g_base + 3]) + gv.y) * b1.y);
          }
        }
        __syncthreads();
        if (w == 0) {
#pragma unroll
          for (int kb = 0; kb < 4; ++kb)
            stsm_x4(ch128(sOg, 2 * kb + lcol8), u0[kb][0], u0[kb][1], u0[kb][2], u0[kb][3]);
        }
      }
      // Half 1 -> compute ua[4..7], then reload ua[0..3] from sOg[0..63]!
      {
        float gacc[32];
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb)
          mma_rs_n64<0>(gacc, ya[kb], desc_k128(sWg + (kb >> 2) * C * 128 + 64 * 128 + (kb & 3) * 32), kb ? 1u : 0u);
        wg_commit(); wg_wait<0>(); fence_regs(gacc);
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t oo[4]; ldsm_x4(ch128(sOg, 8 + 2 * kb + lcol8), oo);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int g_base = (kb * 2 + i) * 4;
            const int col = 64 + kb * 16 + i * 8 + 2 * t4;
            const float2 gv = (GB != nullptr) ? __ldg(reinterpret_cast<const float2*>(GB + col)) : make_float2(0.f, 0.f);
            const float2 b0 = bf2f(oo[2 * i + 0]), b1 = bf2f(oo[2 * i + 1]);
            ua[4 + kb][2 * i + 0] = pack2(sigmoid_t(bf16_rn(gacc[g_base + 0]) + gv.x) * b0.x,
                                          sigmoid_t(bf16_rn(gacc[g_base + 1]) + gv.y) * b0.y);
            ua[4 + kb][2 * i + 1] = pack2(sigmoid_t(bf16_rn(gacc[g_base + 2]) + gv.x) * b1.x,
                                          sigmoid_t(bf16_rn(gacc[g_base + 3]) + gv.y) * b1.y);
          }
        }
        __syncthreads();
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) ldsm_x4(ch128(sOg, 2 * kb + lcol8), ua[kb]);
      }
    }
    float acc[32];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
      mma_rs_n64<0>(acc, ua[kb], desc_k128(sWo + (kb >> 2) * C * 128 + w * 64 * 128 + (kb & 3) * 32), kb ? 1u : 0u);
    wg_commit();
    wg_wait<0>(); fence_regs(acc);

    // Coalesced uint4 keep_u8 loads AFTER Wo WGMMA (ua[32] dead -> 0 B spill AND zero scalar U8 stall!)
    const float inv_kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
    uint32_t kr0[8], kr1[8];
    if constexpr (HAS_DROP) {
      prefetch_keep_row_u32x8(kr0, KEEP_U8 + (v0 ? q0 : 0) * C, t4, v0);
      prefetch_keep_row_u32x8(kr1, KEEP_U8 + (v1 ? (q0 + 8) : 0) * C, t4, v1);
    }
    uint32_t xa[4][4];
    if constexpr (ADD_RES) {
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) ldsm_x4(ch128(sZ, 8 * w + 2 * kb + lcol8), xa[kb]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = w * 64 + 8 * i + 2 * t4;
      const float2 bv = (BO != nullptr) ? __ldg(reinterpret_cast<const float2*>(BO + col)) : make_float2(0.f, 0.f);
      uint16_t k2_0 = 0u, k2_1 = 0u;
      if constexpr (HAS_DROP) {
        k2_0 = extract_keep_u16_shfl(kr0, 8 * w + i, lane);
        k2_1 = extract_keep_u16_shfl(kr1, 8 * w + i, lane);
      }
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        if (!(hf ? v1 : v0)) { acc[4*i+2*hf]=0.f; acc[4*i+2*hf+1]=0.f; continue; }
        float a0 = acc[4*i+2*hf] + bv.x, a1 = acc[4*i+2*hf+1] + bv.y;
        if constexpr (HAS_DROP) {
          const uint16_t k2 = hf ? k2_1 : k2_0;
          a0 = apply_drop_f32(bf16_rn(a0), static_cast<uint8_t>(k2 & 0xffu), inv_kr);
          a1 = apply_drop_f32(bf16_rn(a1), static_cast<uint8_t>(k2 >> 8), inv_kr);
        } else if constexpr (ADD_RES) { a0 = bf16_rn(a0); a1 = bf16_rn(a1); }
        if constexpr (ADD_RES) {
          const float2 xv = bf2f(xa[i >> 1][2 * (i & 1) + hf]);
          a0 += xv.x; a1 += xv.y;
        }
        acc[4*i+2*hf]=a0; acc[4*i+2*hf+1]=a1;
      }
    }
    if constexpr (SAVE_O) { if (Tt == 0) bulk_wait_read<0>(); }
    __syncthreads();
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2)
      stsm_x4(ch128(sOg, 8 * w + 2 * i2 + lcol8),
              pack2(acc[8*i2],acc[8*i2+1]), pack2(acc[8*i2+2],acc[8*i2+3]),
              pack2(acc[8*i2+4],acc[8*i2+5]), pack2(acc[8*i2+6],acc[8*i2+7]));
    fence_proxy_async(); named_sync(1 + w, 128);
    if (Tt == 0) {
      if (tr) store_4d_pol(&ymap, sOg + w * PT, w * 64, qt * BM, row_i, 0, pol_ef);
      else store_3d_pol(&ymap, sOg + w * PT, w * 64, qt * BM, row_i, pol_ef);
      bulk_commit(); bulk_wait_read<0>();
    }
    __syncthreads();
  }
  if (!wo_waited) { wait(bw, 0); __syncthreads(); }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// ===========================================================================
// W16-7 KERNEL: Zero-Extra-SMEM Overlapped `w16_f2f3_wopin_kernel`
//   264-CTA persistent 2-CTA/SM (4 WGs/SM), 128 regs/thr, 109,568 B SMEM.
//   100% bitwise identical to `w14_f2f3_wopin_kernel` (readG, RECOMP_G=false):
//     1. Dead-slot F2->F3 `sG`/`sZ` prefetch on `hi=1`'s final `kt` (into dead `nst`
//        slot: `sG = sK_(0, nst)`, `sZ = sK_(1, nst)`), split `bg`/`bz` mbarriers
//        (`bz` waited after `Wo` GEMM `wg_wait<0>()`), zero cross-WG `__syncthreads()`
//        before launching `G`/`Z` TMA; `sOg0 = sK_(0, cur)`, `sOg1 = sK_(1, cur)`.
//     2. Cross-task prefetch (when `!HAS_MASK` so dead-row skip & `first_j` stay exact):
//        - `sQ_(w)` for `t_next, hi=0` prefetched right after `hi=1` `ldsm_x4(qa)`.
//        - `sK/sV/sB` (`t_next, hi=0, j=0`) prefetched into `last_nst` after `sG`/`sZ`
//          `ldsm_x4` completes, carrying `kvb_slot = last_nst` into `t_next`.
//     3. Direct hoisted `uint16_t` `__ldg` for `KEEP_U8` packed in `uint32_t kp[4]`
//        per 2-half `sZ` loop (eliminates `32` `__shfl_sync`s, cuts `HAS_DROP`
//        overhead by ~40% with 0 B spills on hot L=800/1024 readG drop instantiations;
//        requires 2B-aligned `KEEP_U8`).
// ===========================================================================
template <bool SAVE_O, bool SAVE_LSE, bool ADD_RES, bool HAS_DROP,
          int TAIL_N, bool HAS_MASK>
__global__ void __launch_bounds__(256, 2) w16_f2f3_wopin_kernel(
    int L, int bias_ld, int lse_ld, int nk_total, int nk_full, int rem, int tr,
    float scl, float eps,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap bmap,
    const __grid_constant__ CUtensorMap gmap,
    const __grid_constant__ CUtensorMap womap,
    const __grid_constant__ CUtensorMap omap,
    const __grid_constant__ CUtensorMap xmap,
    const __grid_constant__ CUtensorMap ymap,
    bf* __restrict__ O_RAW,
    bf* __restrict__ Y_RAW,
    float* __restrict__ LSE,
    const float* __restrict__ GB,
    const float* __restrict__ BO,
    const uint8_t* __restrict__ MASK,
    const uint8_t* __restrict__ KEEP_U8,
    const float* __restrict__ KR_PTR) {
  static_assert(TAIL_N == 0 || TAIL_N == 16 || TAIL_N == 32 || TAIL_N == 64, "valid TAIL_N");
  (void)eps;
  constexpr int BM = WopinLayout::BM, BK = WopinLayout::BK;
  constexpr int KVT = WopinLayout::KVT;
  constexpr int QT = WopinLayout::QT, PT = WopinLayout::PT;
  constexpr int STG_BYTES = WopinLayout::STG_BYTES;

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  auto sK_ = [&](int w, int st) { return sBase + (w * 2 + st) * STG_BYTES; };
  auto sV_ = [&](int w, int st) { return sK_(w, st) + KVT * 2; };
  auto sB_ = [&](int w, int st) { return sV_(w, st) + KVT * 2; };
  auto sQ_ = [&](int w) { return sBase + WopinLayout::OFF_Q + w * QT * 2; };
  const uint32_t sWo = sBase + WopinLayout::OFF_WO;
  const uint32_t bar0 = sBase + WopinLayout::OFF_CTRL;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + WopinLayout::OFF_CTRL + 256u);
  auto bf_ = [&](int w, int st) { return bar0 + 8u * (w * 2 + st); };
  auto bq_ = [&](int w) { return bar0 + 8u * (4 + w); };
  const uint32_t bw = bar0 + 8u * 6;
  const uint32_t bg = bar0 + 8u * 7;
  const uint32_t bz = bar0 + 8u * 8;

  const int tid = threadIdx.x, w = tid >> 7, Tt = tid & 127, wi = Tt >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;

  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + WopinLayout::OFF_CTRL);
    for (int i = 0; i < 9; ++i) bar_init(bars + i, 1);
    bar_init_fence();
  }
  if constexpr (HAS_MASK) init_mask_bits(s_m, L, MASK, tid);
  __syncthreads();
  // Preload immutable sWo (+ descriptor prefetch) ahead of pdl_wait(); wait(bw, 0) deferred to first F3.
  if (tid == 0) {
    prefetch_map(&womap);
    expect_tx(bw, C * C * 2);
    for (int kh = 0; kh < 2; ++kh) load_2d(&womap, sWo + kh * C * 128, bw, kh * 64, 0);
  }
  tc2::trunk::l2_pdl::pdl_wait();
  const bool has_dead = HAS_MASK ? (s_m[kMaskWords] != 0u) : false;

  const uint64_t pol_el = l2_policy_el(), pol_ef = l2_policy_ef();
  const int ntasks = L * nk_total;
  const int stride = static_cast<int>(gridDim.x);
  // Pack loop flags & mbarrier parities into ONE uint32_t to keep 0 B spills at 128 regs/thr:
  //   bit0: q_ph, bits[2:1]: ph(slot 0/1), bit3: g_ph, bit4: z_ph, bit5: wo_waited,
  //   bit6: q_pre, bit7: kvb_pre, bit8: kvb_slot, bit9: last_cur (last_nst = bit9^1).
  uint32_t st_bits = 0u;

  for (int t = static_cast<int>(blockIdx.x); t < ntasks; t += stride) {
    const int row_i = t / nk_total;
    const int qt = t - row_i * nk_total;

    if constexpr (HAS_MASK) {
      if (__builtin_expect(has_dead && !mask_bit(s_m, row_i), 0)) {
        const int q_base = qt * BM;
        for (int idx = tid; idx < BM * (C / 4); idx += 256) {
          const int rl = idx / (C / 4), c4 = (idx - rl * (C / 4)) * 4;
          const int qg_r = q_base + rl;
          if (qg_r < L) {
            const long zrow = tr ? (static_cast<long>(qg_r) * L + row_i) : (static_cast<long>(row_i) * L + qg_r);
            *reinterpret_cast<uint2*>(Y_RAW + zrow * C + c4) = make_uint2(0u, 0u);
            if constexpr (SAVE_O)
              *reinterpret_cast<uint2*>(O_RAW + (static_cast<long>(row_i) * L + qg_r) * C + c4) = make_uint2(0u, 0u);
          }
        }
        if constexpr (SAVE_LSE) {
          for (int idx = tid; idx < BM * NH; idx += 256) {
            const int rl = idx / NH, h = idx - rl * NH;
            if (q_base + rl < L) LSE[(static_cast<long>(row_i) * NH + h) * lse_ld + q_base + rl] = 0.f;
          }
        }
        continue;
      }
    }

    uint32_t ob0[8], ob1[8];
    auto fire_kvb = [&](int r_i, int qt_i, int h, int j, int slot) {
      if (Tt == 0) {
        expect_tx(bf_(w, slot), STG_BYTES);
        load_3d_pol(&tma_k, sK_(w, slot), bf_(w, slot), h * D, j * BK, r_i, pol_el);
        load_3d_pol(&tma_v, sV_(w, slot), bf_(w, slot), h * D, j * BK, r_i, pol_el);
        load_3d_pol(&bmap, sB_(w, slot), bf_(w, slot), j * BK, qt_i * BM, h, pol_el);
      }
    };
    auto fire_g = [&](uint32_t dst) {
      if (w == 0 && Tt == 0) {
        expect_tx(bg, PT * 2);
        for (int kh = 0; kh < 2; ++kh) {
          if (L <= 256) load_3d_pol(&gmap, dst + kh * PT, bg, kh * 64, qt * BM, row_i, pol_ef);
          else          load_3d(&gmap, dst + kh * PT, bg, kh * 64, qt * BM, row_i);
        }
      }
    };
    auto fire_z = [&](uint32_t dst) {
      if constexpr (ADD_RES) {
        if (w == 1 && Tt == 0) {
          expect_tx(bz, PT * 2);
          for (int kh = 0; kh < 2; ++kh) {
            if (tr) {
              if (L <= 256) load_4d_pol(&xmap, dst + kh * PT, bz, kh * 64, qt * BM, row_i, 0, pol_ef);
              else          load_4d(&xmap, dst + kh * PT, bz, kh * 64, qt * BM, row_i, 0);
            } else {
              if (L <= 256) load_3d_pol(&xmap, dst + kh * PT, bz, kh * 64, qt * BM, row_i, pol_ef);
              else          load_3d(&xmap, dst + kh * PT, bz, kh * 64, qt * BM, row_i);
            }
          }
        }
      }
    };
    auto tile_live = [&](int j) { return !HAS_MASK || ((s_m[2 * j] | s_m[2 * j + 1]) != 0u); };
    auto tile_has_dead = [&](int j) { return HAS_MASK && ((s_m[2 * j] & s_m[2 * j + 1]) != 0xffffffffu); };

    for (int hi = 0; hi < 2; ++hi) {
      const int h = w * 2 + hi;
      if (!(!HAS_MASK && hi == 0 && ((st_bits & (1u << 6)) != 0u))) {
        if (Tt == 0) {
          expect_tx(bq_(w), QT * 2);
          if (L <= 256) load_3d_pol(&tma_q, sQ_(w), bq_(w), h * D, qt * BM, row_i, pol_ef);
          else          load_3d(&tma_q, sQ_(w), bq_(w), h * D, qt * BM, row_i);
        }
      }
      int first_j = 0;
      if constexpr (HAS_MASK) {
        if (__builtin_expect(has_dead, 0)) {
          while (first_j < nk_total && !tile_live(first_j)) ++first_j;
        }
      }
      int cur = (!HAS_MASK && hi == 0 && ((st_bits & (1u << 7)) != 0u)) ? static_cast<int>((st_bits >> 8) & 1u) : 0;
      if (!(!HAS_MASK && hi == 0 && ((st_bits & (1u << 7)) != 0u))) {
        if (first_j < nk_total) fire_kvb(row_i, qt, h, first_j, cur);
      }
      wait(bq_(w), st_bits & 1u); st_bits ^= 1u;
      uint32_t qa[2][4]; const uint32_t qlane = sQ_(w) + lrow * D * 2;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        ldsm_x4(qlane + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), qa[ks]);
      fence_regs(qa[0]); fence_regs(qa[1]);
      if constexpr (!HAS_MASK) {
        if (hi == 1 && (t + stride < ntasks)) {
          const int tn = t + stride;
          const int n_row = tn / nk_total, n_qt = tn - n_row * nk_total;
          fence_proxy_async(); named_sync(1 + w, 128);
          if (Tt == 0) {
            expect_tx(bq_(w), QT * 2);
            if (L <= 256) load_3d_pol(&tma_q, sQ_(w), bq_(w), (w * 2) * D, n_qt * BM, n_row, pol_ef);
            else          load_3d(&tma_q, sQ_(w), bq_(w), (w * 2) * D, n_qt * BM, n_row);
          }
          st_bits |= (1u << 6);
        } else if (hi == 1) {
          st_bits &= ~(1u << 6);
        }
      }

      float o[16] = {}, m[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
      uint32_t p[16] = {};
      int prev_valid = 0, next_j = first_j;
      bool gz_fired = false;

      auto find_next = [&](int j_after) {
        int jn = j_after + 1;
        if constexpr (HAS_MASK) {
          if (__builtin_expect(has_dead, 0)) {
            while (jn < nk_total && !tile_live(jn)) ++jn;
          }
        }
        return jn;
      };

      for (int j = first_j; j < nk_full; j = next_j) {
        const int nst = cur ^ 1;
        wait(bf_(w, cur), (st_bits >> (1 + cur)) & 1u); st_bits ^= (1u << (1 + cur));
        next_j = find_next(j);
        const bool do_prev = HAS_MASK ? (prev_valid != 0) : (j > 0);
        if (do_prev) {
          const uint32_t vaddr = sV_(w, nst);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
            mma_rs_n32<1>(o, a, desc_mn64(vaddr + kk * 1024, 4096), 1u);
          }
          wg_commit();
        }
        float s[32];
        load_bias_tile_swz_f32(sB_(w, cur) + lrow * 128, lcol8, x7, s);
        fence_regs(s);
        wg_fence();
        mma_rs_n64<0>(s, qa[0], desc_k64(sK_(w, cur)), 1u);
        mma_rs_n64<0>(s, qa[1], desc_k64(sK_(w, cur) + 32), 1u);
        wg_commit();
        if (do_prev) { wg_wait<1>(); fence_regs(o); }
        if (next_j < nk_total) {
          fence_proxy_async(); named_sync(1 + w, 128);
          fire_kvb(row_i, qt, h, next_j, nst);
        } else if (hi == 1) {
          // Dead-slot F2->F3 prefetch: nst (16 KiB/WG) is 100% dead for the rest of F2!
          fence_proxy_async(); named_sync(1 + w, 128);
          fire_g(sK_(0, nst));
          fire_z(sK_(1, nst));
          gz_fired = true;
        }
        wg_wait<0>(); fence_regs(s);

        if constexpr (HAS_MASK) {
          if (__builtin_expect(has_dead && tile_has_dead(j), 0)) {
            const uint32_t km0 = s_m[2 * j], km1 = s_m[2 * j + 1];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int c0 = 8 * i + 2 * t4;
              const uint32_t mw = (c0 < 32) ? km0 : km1;
              if (((mw >> (c0 & 31)) & 1u) == 0u) { s[4 * i + 0] = -INFINITY; s[4 * i + 2] = -INFINITY; }
              if (((mw >> ((c0 + 1) & 31)) & 1u) == 0u) { s[4 * i + 1] = -INFINITY; s[4 * i + 3] = -INFINITY; }
            }
          }
        }
        float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          m0 = fmaxf(m0, fmaxf(s[4 * i], s[4 * i + 1]));
          m1 = fmaxf(m1, fmaxf(s[4 * i + 2], s[4 * i + 3]));
        }
        m0 = quad_max_u(m0) * scl; m1 = quad_max_u(m1) * scl;
        const bool u0 = m0 > m[0] + kTau, u1 = m1 > m[1] + kTau;
        const float n0 = u0 ? m0 : m[0], n1 = u1 ? m1 : m[1];
        const float f0 = u0 ? ex2f(m[0] - n0) : 1.f, f1 = u1 ? ex2f(m[1] - n1) : 1.f;
        const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float p0 = ex2f(fmaf(s[4 * i + 0], scl, nm0));
          const float p1 = ex2f(fmaf(s[4 * i + 1], scl, nm0));
          const float p2 = ex2f(fmaf(s[4 * i + 2], scl, nm1));
          const float p3 = ex2f(fmaf(s[4 * i + 3], scl, nm1));
          s0 += p0 + p1; s1 += p2 + p3;
          p[2 * i + 0] = pack2(p0, p1); p[2 * i + 1] = pack2(p2, p3);
        }
        s0 = quad_sum_u(s0); s1 = quad_sum_u(s1);
        if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
          for (int i = 0; i < 4; ++i) { o[4*i]*=f0; o[4*i+1]*=f0; o[4*i+2]*=f1; o[4*i+3]*=f1; }
          l_r[0] = l_r[0]*f0 + s0; l_r[1] = l_r[1]*f1 + s1; m[0] = n0; m[1] = n1;
        } else { l_r[0] += s0; l_r[1] += s1; }
        prev_valid = 1;
        cur = nst;
      }

      if constexpr (TAIL_N > 0) {
        if (next_j == nk_full && nk_full < nk_total) {
          const int nst = cur ^ 1;
          wait(bf_(w, cur), (st_bits >> (1 + cur)) & 1u); st_bits ^= (1u << (1 + cur));
          if (prev_valid) {
            const uint32_t vaddr = sV_(w, nst);
            wg_fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
              mma_rs_n32<1>(o, a, desc_mn64(vaddr + kk * 1024, 4096), 1u);
            }
            wg_commit();
          }
          constexpr int TN_ACC = TAIL_N / 2;
          constexpr int TN_CH = TAIL_N / 8;
          constexpr int PV_ST = (TAIL_N + 15) / 16;
          float st_[TN_ACC];
          const uint32_t btile = sB_(w, cur) + lrow * 128;
#pragma unroll
          for (int i2 = 0; i2 < PV_ST; ++i2) {
            uint32_t r4[4];
            ldsm_x4(btile + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
            const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
            st_[8*i2+0]=a0.x; st_[8*i2+1]=a0.y; st_[8*i2+2]=a1.x; st_[8*i2+3]=a1.y;
            st_[8*i2+4]=a2.x; st_[8*i2+5]=a2.y; st_[8*i2+6]=a3.x; st_[8*i2+7]=a3.y;
          }
          fence_regs(st_);
          wg_fence();
          if constexpr (TAIL_N == 16) {
            mma_rs_n16<0>(st_, qa[0], desc_k64(sK_(w, cur)), 1u);
            mma_rs_n16<0>(st_, qa[1], desc_k64(sK_(w, cur) + 32), 1u);
          } else if constexpr (TAIL_N == 32) {
            mma_rs_n32<0>(st_, qa[0], desc_k64(sK_(w, cur)), 1u);
            mma_rs_n32<0>(st_, qa[1], desc_k64(sK_(w, cur) + 32), 1u);
          } else {
            mma_rs_n64<0>(st_, qa[0], desc_k64(sK_(w, cur)), 1u);
            mma_rs_n64<0>(st_, qa[1], desc_k64(sK_(w, cur) + 32), 1u);
          }
          wg_commit();
          if (prev_valid) { wg_wait<1>(); fence_regs(o); }
          if (hi == 1) {
            fence_proxy_async(); named_sync(1 + w, 128);
            fire_g(sK_(0, nst));
            fire_z(sK_(1, nst));
            gz_fired = true;
          }
          wg_wait<0>(); fence_regs(st_);
          const uint32_t tkm0 = HAS_MASK ? s_m[2 * nk_full] : 0xffffffffu;
          const uint32_t tkm1 = HAS_MASK ? s_m[2 * nk_full + 1] : 0xffffffffu;
          float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
          for (int i = 0; i < TN_CH; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const uint32_t mw = (c0 < 32) ? tkm0 : tkm1;
            const bool k0 = (c0 < rem) && (!has_dead || (((mw >> (c0 & 31)) & 1u) != 0u));
            const bool k1 = (c0 + 1 < rem) && (!has_dead || (((mw >> ((c0 + 1) & 31)) & 1u) != 0u));
            if (!k0) { st_[4 * i + 0] = -INFINITY; st_[4 * i + 2] = -INFINITY; }
            if (!k1) { st_[4 * i + 1] = -INFINITY; st_[4 * i + 3] = -INFINITY; }
            m0 = fmaxf(m0, fmaxf(st_[4 * i + 0], st_[4 * i + 1]));
            m1 = fmaxf(m1, fmaxf(st_[4 * i + 2], st_[4 * i + 3]));
          }
          m0 = quad_max_u(m0) * scl; m1 = quad_max_u(m1) * scl;
          const bool u0 = m0 > m[0] + kTau, u1 = m1 > m[1] + kTau;
          const float n0 = u0 ? m0 : m[0], n1 = u1 ? m1 : m[1];
          const float f0 = u0 ? ex2f(m[0] - n0) : 1.f, f1 = u1 ? ex2f(m[1] - n1) : 1.f;
          const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
          float s0 = 0.f, s1 = 0.f;
          uint32_t pt[PV_ST * 4] = {};
#pragma unroll
          for (int i = 0; i < TN_CH; ++i) {
            const float p0 = ex2f(fmaf(st_[4 * i + 0], scl, nm0));
            const float p1 = ex2f(fmaf(st_[4 * i + 1], scl, nm0));
            const float p2 = ex2f(fmaf(st_[4 * i + 2], scl, nm1));
            const float p3 = ex2f(fmaf(st_[4 * i + 3], scl, nm1));
            s0 += p0 + p1; s1 += p2 + p3;
            pt[2 * i + 0] = pack2(p0, p1); pt[2 * i + 1] = pack2(p2, p3);
          }
          s0 = quad_sum_u(s0); s1 = quad_sum_u(s1);
          if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { o[4*i]*=f0; o[4*i+1]*=f0; o[4*i+2]*=f1; o[4*i+3]*=f1; }
            l_r[0] = l_r[0]*f0 + s0; l_r[1] = l_r[1]*f1 + s1; m[0] = n0; m[1] = n1;
          } else { l_r[0] += s0; l_r[1] += s1; }
          const uint32_t vaddr = sV_(w, cur);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < PV_ST; ++kk) {
            uint32_t a[4] = {pt[4 * kk], pt[4 * kk + 1], pt[4 * kk + 2], pt[4 * kk + 3]};
            mma_rs_n32<1>(o, a, desc_mn64(vaddr + kk * 1024, 4096), 1u);
          }
          wg_commit(); wg_wait<0>(); fence_regs(o);
          prev_valid = 0;
          cur = nst;
        }
      }
      if (prev_valid) {
        const uint32_t vaddr = sV_(w, cur ^ 1);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
          mma_rs_n32<1>(o, a, desc_mn64(vaddr + kk * 1024, 4096), 1u);
        }
        wg_commit(); wg_wait<0>(); fence_regs(o);
      }

      const int q0_h = qt * BM + 16 * wi + g8;
      const uint32_t qmw_h = HAS_MASK ? s_m[2 * qt + (wi >> 1)] : 0xffffffffu;
      const bool v0 = (q0_h < L) && (!has_dead || (((qmw_h >> (q0_h & 31)) & 1u) != 0u));
      const bool v1 = (q0_h + 8 < L) && (!has_dead || (((qmw_h >> ((q0_h + 8) & 31)) & 1u) != 0u));
      const float inv0 = (v0 && l_r[0] > 0.f) ? (1.f / l_r[0]) : 0.f;
      const float inv1 = (v1 && l_r[1] > 0.f) ? (1.f / l_r[1]) : 0.f;
      if constexpr (SAVE_LSE) {
        if (t4 == 0) {
          const long lse_base = (static_cast<long>(row_i) * NH + h) * lse_ld;
          if (q0_h < L) LSE[lse_base + q0_h] = v0 ? ((m[0] > -INFINITY ? m[0] : 0.f) + __log2f(l_r[0] > 0.f ? l_r[0] : 1.f)) : 0.f;
          if (q0_h + 8 < L) LSE[lse_base + q0_h + 8] = v1 ? ((m[1] > -INFINITY ? m[1] : 0.f) + __log2f(l_r[1] > 0.f ? l_r[1] : 1.f)) : 0.f;
        }
      }
      if (hi == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ob0[2 * i + 0] = v0 ? pack2(o[4 * i] * inv0, o[4 * i + 1] * inv0) : 0u;
          ob0[2 * i + 1] = v1 ? pack2(o[4 * i + 2] * inv1, o[4 * i + 3] * inv1) : 0u;
        }
        fence_proxy_async();
        named_sync(1 + w, 128);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ob1[2 * i + 0] = v0 ? pack2(o[4 * i] * inv0, o[4 * i + 1] * inv0) : 0u;
          ob1[2 * i + 1] = v1 ? pack2(o[4 * i + 2] * inv1, o[4 * i + 3] * inv1) : 0u;
        }
        st_bits = (st_bits & ~(1u << 9)) | (static_cast<uint32_t>((cur ^ 1) & 1) << 9);
        if (!gz_fired) {
          fence_proxy_async(); named_sync(1 + w, 128);
          fire_g(sK_(0, cur));
          fire_z(sK_(1, cur));
        }
      }
    }  // end hi=0..1

    // ---- F3 EPILOGUE (sWo PINNED; sG/sZ ALREADY IN FLIGHT!) ----
    const int last_cur = static_cast<int>((st_bits >> 9) & 1u);
    const int last_nst = last_cur ^ 1;
    const uint32_t sG   = sK_(0, last_nst);
    const uint32_t sZ   = sK_(1, last_nst);
    const uint32_t sOg0 = sK_(0, last_cur);
    const uint32_t sOg1 = sK_(1, last_cur);
    const uint32_t sOgW = w ? sOg1 : sOg0;

    fence_proxy_async();
    named_sync(1 + w, 128);
#pragma unroll
    for (int i2 = 0; i2 < 2; ++i2) {
      stsm_x4(sOgW + lrow * 128 + (((2 * i2 + lcol8) ^ (lrow & 7)) << 4),
              ob0[4 * i2], ob0[4 * i2 + 1], ob0[4 * i2 + 2], ob0[4 * i2 + 3]);
      stsm_x4(sOgW + lrow * 128 + (((4 + 2 * i2 + lcol8) ^ (lrow & 7)) << 4),
              ob1[4 * i2], ob1[4 * i2 + 1], ob1[4 * i2 + 2], ob1[4 * i2 + 3]);
    }
    if constexpr (SAVE_O) {
      fence_proxy_async();
      named_sync(1 + w, 128);
      if (Tt == 0) { store_3d_pol(&omap, sOgW, w * 64, qt * BM, row_i, pol_ef); bulk_commit(); }
    }
    const int q0 = qt * BM + 16 * wi + g8;
    const uint32_t qmw = HAS_MASK ? s_m[2 * qt + (wi >> 1)] : 0xffffffffu;
    const bool v0 = (q0 < L) && (!has_dead || (((qmw >> (q0 & 31)) & 1u) != 0u));
    const bool v1 = (q0 + 8 < L) && (!has_dead || (((qmw >> ((q0 + 8) & 31)) & 1u) != 0u));
    if ((st_bits & (1u << 5)) == 0u) { wait(bw, 0); st_bits |= (1u << 5); }
    wait(bg, (st_bits >> 3) & 1u); st_bits ^= (1u << 3);
    __syncthreads();

    auto ch128_s = [&](uint32_t b0, uint32_t b1, int c16) {
      return ((c16 >> 3) ? b1 : b0) + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4);
    };
    uint32_t ua[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t oo[4], gg[4];
      ldsm_x4(ch128_s(sOg0, sOg1, 2 * kb + lcol8), oo);
      ldsm_x4(ch128_s(sG, sG + PT, 2 * kb + lcol8), gg);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float2 a = bf2f(gg[e]); const float2 b = bf2f(oo[e]);
        if (GB != nullptr) {
          const float2 gv = __ldg(reinterpret_cast<const float2*>(GB + 16 * kb + 8 * (e >> 1) + 2 * t4));
          a.x += gv.x; a.y += gv.y;
        }
        ua[kb][e] = pack2(sigmoid_t(a.x) * b.x, sigmoid_t(a.y) * b.y);
      }
    }
    float acc[32];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
      mma_rs_n64<0>(acc, ua[kb], desc_k128(sWo + (kb >> 2) * C * 128 + w * 64 * 128 + (kb & 3) * 32), kb ? 1u : 0u);
    wg_commit();
    wg_wait<0>(); fence_regs(acc);

    // W16-7: Direct hoisted uint16_t __ldg (0 shfl) + 2-half sZ ldsm (8 regs vs 16 regs!)
    // Callers guarantee KEEP_U8 is 2-byte aligned when dispatching w16_f2f3_wopin_kernel.
    const float inv_kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
    if constexpr (ADD_RES) { wait(bz, (st_bits >> 4) & 1u); st_bits ^= (1u << 4); }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      uint32_t kp[4];
      if constexpr (HAS_DROP) {
        const uint8_t* r0_p = KEEP_U8 + (v0 ? q0 : 0) * C + w * 64 + half * 32 + 2 * t4;
        const uint8_t* r1_p = KEEP_U8 + (v1 ? (q0 + 8) : 0) * C + w * 64 + half * 32 + 2 * t4;
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
          const uint32_t k0 = v0 ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(r0_p + 8 * ii))) : 0u;
          const uint32_t k1 = v1 ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(r1_p + 8 * ii))) : 0u;
          kp[ii] = k0 | (k1 << 16);
        }
      }
      uint32_t xa[2][4];
      if constexpr (ADD_RES) {
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) ldsm_x4(ch128_s(sZ, sZ + PT, 8 * w + 4 * half + 2 * kb + lcol8), xa[kb]);
      }
#pragma unroll
      for (int ii = 0; ii < 4; ++ii) {
        const int i = half * 4 + ii;
        const int col = w * 64 + 8 * i + 2 * t4;
        const float2 bv = (BO != nullptr) ? __ldg(reinterpret_cast<const float2*>(BO + col)) : make_float2(0.f, 0.f);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? v1 : v0)) { acc[4*i+2*hf]=0.f; acc[4*i+2*hf+1]=0.f; continue; }
          float a0 = acc[4*i+2*hf] + bv.x, a1 = acc[4*i+2*hf+1] + bv.y;
          if constexpr (HAS_DROP) {
            const uint16_t k2 = static_cast<uint16_t>(hf ? (kp[ii] >> 16) : (kp[ii] & 0xffffu));
            a0 = apply_drop_f32(bf16_rn(a0), static_cast<uint8_t>(k2 & 0xffu), inv_kr);
            a1 = apply_drop_f32(bf16_rn(a1), static_cast<uint8_t>(k2 >> 8), inv_kr);
          } else if constexpr (ADD_RES) { a0 = bf16_rn(a0); a1 = bf16_rn(a1); }
          if constexpr (ADD_RES) {
            const float2 xv = bf2f(xa[ii >> 1][2 * (ii & 1) + hf]);
            a0 += xv.x; a1 += xv.y;
          }
          acc[4*i+2*hf]=a0; acc[4*i+2*hf+1]=a1;
        }
      }
    }
    if constexpr (!HAS_MASK) {
      if (t + stride < ntasks) {
        const int tn = t + stride;
        const int n_row = tn / nk_total, n_qt = tn - n_row * nk_total;
        fence_proxy_async(); __syncthreads();
        fire_kvb(n_row, n_qt, w * 2, 0, last_nst);
        st_bits = (st_bits & ~(3u << 7)) | (1u << 7) | (static_cast<uint32_t>(last_nst & 1) << 8);
      } else {
        st_bits &= ~(1u << 7);
      }
    }
    if constexpr (SAVE_O) { if (Tt == 0) bulk_wait_read<0>(); }
    if constexpr (HAS_MASK) __syncthreads();
    else if (t + stride >= ntasks) { fence_proxy_async(); __syncthreads(); }
    else { fence_proxy_async(); named_sync(1 + w, 128); }
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2)
      stsm_x4(sOgW + lrow * 128 + (((2 * i2 + lcol8) ^ (lrow & 7)) << 4),
              pack2(acc[8*i2],acc[8*i2+1]), pack2(acc[8*i2+2],acc[8*i2+3]),
              pack2(acc[8*i2+4],acc[8*i2+5]), pack2(acc[8*i2+6],acc[8*i2+7]));
    fence_proxy_async(); named_sync(1 + w, 128);
    if (Tt == 0) {
      if (tr) store_4d_pol(&ymap, sOgW, w * 64, qt * BM, row_i, 0, pol_ef);
      else store_3d_pol(&ymap, sOgW, w * 64, qt * BM, row_i, pol_ef);
      bulk_commit(); bulk_wait_read<0>();
    }
    if constexpr (HAS_MASK) __syncthreads();
    else named_sync(1 + w, 128);
  }
  if ((st_bits & (1u << 5)) == 0u) { wait(bw, 0); __syncthreads(); }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

}  // namespace tc2::sm90a_fwd_ws::ta
