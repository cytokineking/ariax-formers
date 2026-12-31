// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
// Hopper sm_90a On-Chip Row-Resident & Flattened-L^2 TriangleAttention (C=128, H=4, D=32, L in [64, 256], L % 8 == 0).
//
// Self-contained header (zero cudaMalloc, zero torch/CUTLASS/CuTe, CMDBUF=1 capture-safe, 0 B spills):
//   1. ta_onchip_any_live & ta_onchip_bias_proj (standalone bias proj when bias_in_opt == nullptr)
//   2. ta_onchip_fwd_row_resident (L <= 208, 222 KiB SMEM/CTA, 1 CTA / row i, Z+KV on chip,
//      SAVE_MODE in {0: rec0, 1: O+LSE (no QKVG), 2: QKVG+O+LSE}, TA_start & TA_end, bias_out_opt seam)
//   3. ta_flat_* (flattened L^2 packing: 800 -> 625 64-row chunks at L=200, -21.875% scheduled rows;
//      front / core64 / tail / gate_bwd / head_bwd / recompute_qkvg for L=64..256 & split recompute)
//   4. ta_onchip_bwd_core_atomicfree (L <= 256, 1 CTA / (outer-row i, head h), 196 KiB SMEM/CTA,
//      S = Q K^T, balanced 2-WG key split, dK/dV in registers, CTA-local FP32 dQ reduction — ZERO global dQ atomics!)
//   5. ta_onchip_bwd_row_fused (L <= 208, 1 CTA / row i, NO-QKVG selective recompute fully on chip —
//      ZERO Q/K/V/G/dO/dG/dQ/dK/dV/delta HBM traffic!)
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace tc2::sm90a_onchip::ta {

using bf = __nv_bfloat16;

constexpr int C = 128;
constexpr int NH = 4;
constexpr int D = 32;
constexpr float kScale = 0.17677669529663689f;   // 1 / sqrt(32)
constexpr float kInvScale = 5.656854249492381f;  // sqrt(32)
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kTau = 8.f;
constexpr int kMaxSmem = 232448;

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
  static const void* done_fn[512] = {};
  static int done_dev[512] = {};
  static int done_bytes[512] = {};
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
  if (done_n < 512) {
    done_fn[done_n] = kptr;
    done_dev[done_n] = dev;
    done_bytes[done_n] = bytes;
    ++done_n;
  }
  return cudaSuccess;
}

template <int R>
inline bool make_map(
    CUtensorMap* out, const void* base,
    const uint64_t (&dims)[R], const uint64_t (&strides_el)[R - 1],
    const uint32_t (&box)[R], CUtensorMapSwizzle sw, const char* what,
    CUtensorMapDataType dt = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, int esize = 2) {
  auto encode_fn = tma_encoder();
  if (encode_fn == nullptr) {
    fprintf(stderr, "sm90a_onchip ta: missing cuTensorMapEncodeTiled symbol (%s)\n", what);
    return false;
  }
  constexpr int kRankStrides = (R > 1) ? (R - 1) : 1;
  uint64_t shape[R]{};
  uint32_t tile[R]{};
  uint32_t step[R]{};
  uint64_t pitch_bytes[kRankStrides]{};
  for (int axis = 0; axis < R; ++axis) {
    shape[axis] = dims[axis];
    tile[axis] = box[axis];
    step[axis] = 1u;
  }
  for (int axis = 0; axis < R - 1; ++axis) {
    pitch_bytes[axis] = strides_el[axis] * static_cast<uint64_t>(esize);
  }
  alignas(64) CUtensorMap desc{};
  const CUresult status = encode_fn(
      &desc, dt, static_cast<cuuint32_t>(R), const_cast<void*>(base),
      shape, pitch_bytes, tile, step,
      CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (status != CUDA_SUCCESS) {
    fprintf(stderr, "sm90a_onchip ta: tensor map encode failed for %s (err=%d)\n",
            what, static_cast<int>(status));
    return false;
  }
  *out = desc;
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
__device__ __forceinline__ void prefetch_map(const void* m) {
  asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory");
}
#ifndef TC2_W41A_L2_EVICT
#define TC2_W41A_L2_EVICT 2
#endif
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
__device__ __forceinline__ void load_2d_ef(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
#if defined(TC2_W41A_L2_EVICT) && (TC2_W41A_L2_EVICT >= 1)
  const uint64_t pol = l2_policy_ef();
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4}], [%2], %5;\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
#else
  load_2d(map, dst, bar, c0, c1);
#endif
}
__device__ __forceinline__ void load_3d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void load_3d_ef(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
#if defined(TC2_W41A_L2_EVICT) && (TC2_W41A_L2_EVICT >= 1)
  const uint64_t pol = l2_policy_ef();
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5}], [%2], %6;\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
#else
  load_3d(map, dst, bar, c0, c1, c2);
#endif
}
__device__ __forceinline__ void load_4d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void load_4d_ef(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2, int c3) {
#if defined(TC2_W41A_L2_EVICT) && (TC2_W41A_L2_EVICT >= 1)
  const uint64_t pol = l2_policy_ef();
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5, %6}], [%2], %7;\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
#else
  load_4d(map, dst, bar, c0, c1, c2, c3);
#endif
}
__device__ __forceinline__ void load_1d_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void store_2d(const void* map, uint32_t src, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void store_2d_el(const void* map, uint32_t src, int c0, int c1) {
#if defined(TC2_W41A_L2_EVICT) && (TC2_W41A_L2_EVICT >= 2)
  const uint64_t pol = l2_policy_el();
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3}], [%1], %4;\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "l"(pol) : "memory");
#else
  store_2d(map, src, c0, c1);
#endif
}
__device__ __forceinline__ void store_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void store_3d_el(const void* map, uint32_t src, int c0, int c1, int c2) {
#if defined(TC2_W41A_L2_EVICT) && (TC2_W41A_L2_EVICT >= 2)
  const uint64_t pol = l2_policy_el();
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
#else
  store_3d(map, src, c0, c1, c2);
#endif
}
__device__ __forceinline__ void store_4d(
    const void* map, uint32_t src, int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void reduce_add_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void reduce_add_4d(
    const void* map, uint32_t src, int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.reduce.async.bulk.tensor.4d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void bulk_wait() {
  asm volatile("cp.async.bulk.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  const int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int N> __device__ __forceinline__ void reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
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
template <int N>
__device__ __forceinline__ void fence_regs(float (&vals)[N]) {
#pragma unroll
  for (int idx = 0; idx < N; ++idx) asm volatile("" : "+f"(vals[idx]) :: "memory");
}
template <int N>
__device__ __forceinline__ void fence_regs(uint32_t (&vals)[N]) {
#pragma unroll
  for (int idx = 0; idx < N; ++idx) asm volatile("" : "+r"(vals[idx]) :: "memory");
}
__device__ __forceinline__ void red_add_f32(float* ptr, float a) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(ptr), "f"(a) : "memory");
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

#define OTA_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define OTA_D16(b) OTA_D8(b), OTA_D8(b+8)
#define OTA_D32(b) OTA_D16(b), OTA_D16(b+16)
#define OTA_D64(b) OTA_D32(b), OTA_D32(b+32)
#define OTA_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define OTA_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define OTA_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n32(float (&d)[16], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " OTA_L16 ", %16, %17, p, 1, 1, %19, %20;\n}\n"
      : OTA_D16(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n40(float (&d)[20], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %22, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, "
      "%20, %21, p, 1, 1, %23, %24;\n}\n"
      : OTA_D16(0), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
      : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n64(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " OTA_L32 ", %32, %33, p, 1, 1, %35, %36;\n}\n"
      : OTA_D32(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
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
      : OTA_D8(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n128(float (&d)[64], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " OTA_L64 ", %64, %65, p, 1, 1, %67, %68;\n}\n"
      : OTA_D64(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n8(float (&d)[4], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, %10;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n16(float (&d)[8], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, "
      "{%8,%9,%10,%11}, %12, p, 1, 1, %14;\n}\n"
      : OTA_D8(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n32(float (&d)[16], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " OTA_L16 ", {%16,%17,%18,%19}, %20, p, 1, 1, %22;\n}\n"
      : OTA_D16(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n40(float (&d)[20], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, "
      "{%20,%21,%22,%23}, %24, p, 1, 1, %26;\n}\n"
      : OTA_D16(0), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " OTA_L32 ", {%32,%33,%34,%35}, %36, p, 1, 1, %38;\n}\n"
      : OTA_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n128(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " OTA_L64 ", {%64,%65,%66,%67}, %68, p, 1, 1, %70;\n}\n"
      : OTA_D64(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
__device__ __forceinline__ void mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldsm_x4(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
}
__device__ __forceinline__ float2 lds64f(uint32_t saddr) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(saddr) : "memory");
  return v;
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
__device__ __forceinline__ float sigmoid_t(float val) {
  float half_tanh;
  const float scaled = 0.5f * val;
  asm("tanh.approx.f32 %0, %1;" : "=f"(half_tanh) : "f"(scaled));
  return fmaf(half_tanh, 0.5f, 0.5f);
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
__device__ __forceinline__ bool isfin_fast(float x) {
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}
__device__ __forceinline__ uint16_t load_keep_u8x2(const uint8_t* p) {
  return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}
// Coalesced 16B-aligned KEEP_U8 row prefetch (2x uint4 per lane instead of 64x LDG.U8!).
// Across t4=0..3, lane t4 loads bytes [32*t4 .. 32*t4+31] into k[0..7] (8 uint32 words).
// Falls back cleanly to scalar __ldg if KEEP_U8 pointer is not 16B-aligned.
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
  const int q = i >> 2;
  const int r = i & 3;
  const int base4 = lane & ~3;
  const uint32_t m4 = 0xfu << base4;
  const uint32_t e0 = __shfl_sync(m4, k[2 * r + 0], base4 | q);
  const uint32_t e1 = __shfl_sync(m4, k[2 * r + 1], base4 | q);
  const uint32_t w = (lane & 2) ? e1 : e0;
  return static_cast<uint16_t>((lane & 1) ? (w >> 16) : (w & 0xffffu));
}
__device__ __forceinline__ float apply_drop_f32(float x_bf_val, uint8_t keep, float inv_kr) {
  return keep ? bf16_rn(x_bf_val * inv_kr) : 0.f;
}
__device__ __forceinline__ float quad_sum(float val) {
  const float pair = val + __shfl_xor_sync(0xffffffffu, val, 1);
  return pair + __shfl_xor_sync(0xffffffffu, pair, 2);
}
__device__ __forceinline__ float quad_max(float val) {
  const float pair = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
  return fmaxf(pair, __shfl_xor_sync(0xffffffffu, pair, 2));
}
__device__ __forceinline__ uint4 quad_transpose_m(const uint32_t (&src)[4], int lane_id) {
  const int t4 = lane_id & 3;
  uint32_t outw[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int sidx = (t4 - k) & 3, didx = (t4 + k) & 3;
    uint32_t send = src[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) send = (sidx == i) ? src[i] : send;
    const uint32_t recv = __shfl_sync(0xfu << (lane_id & ~3), send, (lane_id & ~3) | didx);
#pragma unroll
    for (int i = 0; i < 4; ++i) if (didx == i) outw[i] = recv;
  }
  return make_uint4(outw[0], outw[1], outw[2], outw[3]);
}

// ---------------------------------------------------------------------------
// Ariax Bio Hopper SM90A on-chip geometry, ring, swizzle, and fragment helpers
// ---------------------------------------------------------------------------
struct RingCursor {
  int slot;
  int phase;
  __device__ __forceinline__ void step(int stages) {
    ++slot;
    if (slot == stages) {
      slot = 0;
      phase ^= 1;
    }
  }
};

struct WgLaneMap {
  int wg_slot;
  int wg_tid;
  int warp_in_wg;
  int lane;
  int group;
  int sub;
  int m_row;
  int m_col8;
  __device__ __forceinline__ static WgLaneMap make(int tid, int wg, bool include_wg_row) {
    const int ln = tid & 31;
    const int local = tid - (wg << 7);
    const int wi = local >> 5;
    const int base_row = include_wg_row ? ((wg - 1) * 64) : 0;
    const int r = base_row + wi * 16 + (ln & 7) + (((ln >> 3) & 1) << 3);
    return {wg - 1, local, wi, ln, ln >> 2, ln & 3, r, ln >> 4};
  }
};

struct FlatChunk {
  int chunk_id;
  int flat_row0;
  int row_i0;
  int col_j0;
  int wrap_split;
  bool valid;
};

__device__ __forceinline__ FlatChunk decode_flat_chunk(
    int raw_cid, int nchunks, int cpr, int L, int tr) {
  const bool valid = (raw_cid < nchunks);
  const int cid = valid ? raw_cid : (nchunks - 1);
  const int r0 = cid * 64;
  const int i0 = (tr != 0) ? (cid / cpr) : (r0 / L);
  const int j0 = (tr != 0) ? ((cid - i0 * cpr) * 64) : (r0 - i0 * L);
  const int split = (tr != 0) ? 64 : (L - j0);
  return {cid, r0, i0, j0, split, valid};
}

__device__ __forceinline__ void flat_pair_coord(
    const FlatChunk& fc, int local_off, int L, int T, int tr,
    int& out_i, int& out_j, bool& out_inb) {
  const bool wrapped = (local_off >= fc.wrap_split);
  out_i = fc.row_i0 + (wrapped ? 1 : 0);
  out_j = wrapped ? (local_off - fc.wrap_split) : (fc.col_j0 + local_off);
  out_inb = (tr != 0) ? (out_j < L) : (fc.flat_row0 + local_off < T);
}

__device__ __forceinline__ uint32_t swz_tile128_addr(
    uint32_t tile_base, int bm_rows, int row, int col16) {
  const uint32_t plane = static_cast<uint32_t>(col16 >> 3) * static_cast<uint32_t>(bm_rows * 128);
  const uint32_t swz = static_cast<uint32_t>((col16 & 7) ^ (row & 7)) << 4;
  return tile_base + plane + static_cast<uint32_t>(row) * 128u + swz;
}

__device__ __forceinline__ void unpack_bf16_frag4_to_f32(
    const uint32_t (&raw4)[4], float* dst, bool emit_hi) {
  const float2 v0 = bf2f(raw4[0]);
  const float2 v1 = bf2f(raw4[1]);
  dst[0] = v0.x;
  dst[1] = v0.y;
  dst[2] = v1.x;
  dst[3] = v1.y;
  if (emit_hi) {
    const float2 v2 = bf2f(raw4[2]);
    const float2 v3 = bf2f(raw4[3]);
    dst[4] = v2.x;
    dst[5] = v2.y;
    dst[6] = v3.x;
    dst[7] = v3.y;
  }
}

template <int N_WORDS>
__device__ __forceinline__ void load_bias_sw128_tile(
    uint32_t row_base, int col8, int row_xor, bool transpose, float (&dst)[N_WORDS]) {
  constexpr int kSteps = (N_WORDS + 7) / 8;
#pragma unroll
  for (int step = 0; step < kSteps; ++step) {
    uint32_t raw4[4];
    if (!transpose) {
      const uint32_t swz = static_cast<uint32_t>(((step * 2 + col8) & 7) ^ row_xor) << 4;
      ldsm_x4(row_base + swz, raw4);
    } else {
      const int qrow = step * 16 + row_xor;
      const uint32_t swz = static_cast<uint32_t>(col8 ^ (qrow & 7)) << 4;
      ldsm_x4_t(row_base + static_cast<uint32_t>(qrow) * 128u + swz, raw4);
    }
    unpack_bf16_frag4_to_f32(raw4, dst + step * 8, N_WORDS > 4);
  }
}

__device__ __forceinline__ void emit_bf16_tile_128(
    uint32_t tile_base, int bm_rows, const WgLaneMap& lm, const float (&acc)[64]) {
#pragma unroll
  for (int seg = 0; seg < 8; ++seg) {
    const uint32_t p0 = pack2(acc[seg * 8 + 0], acc[seg * 8 + 1]);
    const uint32_t p1 = pack2(acc[seg * 8 + 2], acc[seg * 8 + 3]);
    const uint32_t p2 = pack2(acc[seg * 8 + 4], acc[seg * 8 + 5]);
    const uint32_t p3 = pack2(acc[seg * 8 + 6], acc[seg * 8 + 7]);
    stsm_x4(swz_tile128_addr(tile_base, bm_rows, lm.m_row, seg * 2 + lm.m_col8), p0, p1, p2, p3);
  }
}

__device__ __forceinline__ void apply_ln_fwd_pair(
    const uint32_t (&x_frag)[8][4], uint32_t (&y_frag)[8][4],
    const float* gamma_beta, int sub4, float eps, bool live0, bool live1) {
  float sum_pair[2] = {0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 lo0 = bf2f(x_frag[kb][0]), lo1 = bf2f(x_frag[kb][2]);
    const float2 hi0 = bf2f(x_frag[kb][1]), hi1 = bf2f(x_frag[kb][3]);
    sum_pair[0] += (lo0.x + lo0.y) + (lo1.x + lo1.y);
    sum_pair[1] += (hi0.x + hi0.y) + (hi1.x + hi1.y);
  }
  const float inv_c = 1.f / static_cast<float>(C);
  const float mean0 = quad_sum(sum_pair[0]) * inv_c;
  const float mean1 = quad_sum(sum_pair[1]) * inv_c;
  float var_pair[2] = {0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 lo0 = bf2f(x_frag[kb][0]), lo1 = bf2f(x_frag[kb][2]);
    const float2 hi0 = bf2f(x_frag[kb][1]), hi1 = bf2f(x_frag[kb][3]);
    const float dx0 = lo0.x - mean0, dy0 = lo0.y - mean0, dx1 = lo1.x - mean0, dy1 = lo1.y - mean0;
    const float ex0 = hi0.x - mean1, ey0 = hi0.y - mean1, ex1 = hi1.x - mean1, ey1 = hi1.y - mean1;
    var_pair[0] += ((dx0 * dx0 + dy0 * dy0) + dx1 * dx1) + dy1 * dy1;
    var_pair[1] += ((ex0 * ex0 + ey0 * ey0) + ex1 * ex1) + ey1 * ey1;
  }
  const float rstd0 = rsqrtf(quad_sum(var_pair[0]) * inv_c + eps);
  const float rstd1 = rsqrtf(quad_sum(var_pair[1]) * inv_c + eps);
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
    for (int col_grp = 0; col_grp < 2; ++col_grp) {
      const int ch = kb * 16 + col_grp * 8 + sub4 * 2;
      const float2 gm = *reinterpret_cast<const float2*>(gamma_beta + ch);
      const float2 bt = *reinterpret_cast<const float2*>(gamma_beta + C + ch);
      const float2 r0 = bf2f(x_frag[kb][col_grp * 2 + 0]);
      const float2 r1 = bf2f(x_frag[kb][col_grp * 2 + 1]);
      y_frag[kb][col_grp * 2 + 0] = live0 ? pack2(fmaf((r0.x - mean0) * rstd0, gm.x, bt.x),
                                                  fmaf((r0.y - mean0) * rstd0, gm.y, bt.y)) : 0u;
      y_frag[kb][col_grp * 2 + 1] = live1 ? pack2(fmaf((r1.x - mean1) * rstd1, gm.x, bt.x),
                                                  fmaf((r1.y - mean1) * rstd1, gm.y, bt.y)) : 0u;
    }
  }
}

__device__ __forceinline__ void store_head_row_bf16(
    bf* dst_base, long row_idx, long row_stride, int head_idx,
    const float (&acc)[16], int half, const WgLaneMap& lm) {
  uint32_t packed[4];
#pragma unroll
  for (int grp = 0; grp < 4; ++grp) {
    packed[grp] = pack2(acc[grp * 4 + half * 2 + 0], acc[grp * 4 + half * 2 + 1]);
  }
  const uint4 transposed = quad_transpose_m(packed, lm.lane);
  const long off = (row_idx + static_cast<long>(half * 8)) * row_stride +
                   static_cast<long>(head_idx * D + lm.sub * 8);
  *reinterpret_cast<uint4*>(dst_base + off) = transposed;
}
__device__ __forceinline__ uint32_t sw128_off(uint32_t base, int row, int c16) {
  return base + static_cast<uint32_t>(row) * 128u + (static_cast<uint32_t>(c16 ^ (row & 7)) << 4);
}
__device__ __forceinline__ uint32_t sw64_off(uint32_t base, int row, int c16) {
  return base + static_cast<uint32_t>(row) * 64u + (static_cast<uint32_t>(c16 ^ ((row >> 1) & 3)) << 4);
}

// Compute and emit bias_out for one row (i_row, j_row) from BF16-rounded z_out in registers.
// Uses distinct (gm_next, bt_next, wb_next, eps_next) and exact FP32 LN -> BF16 round -> FP32 dot -> BF16 round.
__device__ __forceinline__ void emit_bias_from_smem_row(
    int L, int i_row, int j_row, int tr_out,
    const unsigned char* raw, uint32_t sBase, uint32_t sRowBase, int row_in_tile,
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
        bias_out[(static_cast<long>(h) * L + bq) * L + bk] = bv;
    }
    return;
  }
  const int col = lane * 4;
  const int kh = col >> 6;
  const int c16 = (col & 63) >> 3;
  const uint32_t addr = sw128_off(sRowBase + kh * 8192u, row_in_tile, c16) + ((col & 7) * 2);
  const uint32_t u0 = *reinterpret_cast<const uint32_t*>(raw + (addr - sBase));
  const uint32_t u1 = *reinterpret_cast<const uint32_t*>(raw + (addr + 4 - sBase));
  const float2 a0 = bf2f(u0), a1 = bf2f(u1);
  float s = (a0.x + a0.y) + (a1.x + a1.y);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  const float mu = s * (1.f / C);
  float v = (a0.x - mu) * (a0.x - mu) + (a0.y - mu) * (a0.y - mu) +
            (a1.x - mu) * (a1.x - mu) + (a1.y - mu) * (a1.y - mu);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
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
    float acc = fmaf(y0, w0.x, fmaf(y1, w0.y, fmaf(y2, w1.x, y3 * w1.y)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    hacc[h] = acc;
  }
  if (lane == 0) {
#pragma unroll
    for (int h = 0; h < NH; ++h)
      bias_out[(static_cast<long>(h) * L + bq) * L + bk] =
          __float2bfloat16_rn(keep_k ? (hacc[h] * inv_scale) : -INFINITY);
  }
}

// ---------------------------------------------------------------------------
// 0. Mask live check & standalone fast pair bias projection (when bias_in_opt == nullptr)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) ta_onchip_any_live(
    const uint8_t* __restrict__ mask_u8, int L, int* __restrict__ out) {
  int live = 0;
  if (mask_u8 == nullptr) {
    live = 1;
  } else {
    for (int i = threadIdx.x; i < L; i += blockDim.x) {
      if (mask_u8[i] != 0) live = 1;
    }
  }
  live = __syncthreads_or(live);
  if (threadIdx.x == 0) out[0] = live;
}

__global__ void __launch_bounds__(128) ta_onchip_bias_proj(
    int L, int tr, float eps, float inv_scale,
    const bf* __restrict__ X, const bf* __restrict__ WB16,
    const float* __restrict__ LNW, const float* __restrict__ LNB,
    const uint8_t* __restrict__ MASK, const int* __restrict__ ANY_LIVE,
    bf* __restrict__ BIAS) {
  __shared__ float s_lnw[C];
  __shared__ float s_lnb[C];
  __shared__ float s_wb[NH * C];
  const int tid = threadIdx.x;
  if (tid < C) {
    s_lnw[tid] = __ldg(LNW + tid);
    s_lnb[tid] = __ldg(LNB + tid);
  }
  for (int k = tid; k < NH * C; k += 128) s_wb[k] = __bfloat162float(__ldg(WB16 + k));
  __syncthreads();

  const int total_rows = L * L;
  const int lane = tid & 31, wid = tid >> 5;
  const int row0 = (blockIdx.x * 4 + wid) * 8;
  const int all_dead = (ANY_LIVE != nullptr && *ANY_LIVE == 0);
  const int rr = row0 + (lane >> 2);
  const int t4 = lane & 3;
  if (rr >= total_rows) return;
  const int i = rr / L;
  const int j = rr - i * L;
  const bool keep = (MASK == nullptr) || (__ldg(MASK + j) != 0) || (j == 0 && all_dead);
  const bool rlive = (MASK == nullptr) || (__ldg(MASK + i) != 0 && __ldg(MASK + j) != 0);
  if (!rlive) {
    if (t4 == 0) {
      const bf bv = __float2bfloat16_rn(keep ? 0.f : -INFINITY);
#pragma unroll
      for (int h = 0; h < NH; ++h) BIAS[(static_cast<long>(h) * L + i) * L + j] = bv;
    }
    return;
  }
  const long xidx = (static_cast<long>(tr ? j : i) * L + (tr ? i : j)) * C;
  const uint32_t* xp = reinterpret_cast<const uint32_t*>(X + xidx);
  float xv[32];
  float sx = 0.f;
#pragma unroll
  for (int kb = 0; kb < 16; ++kb) {
    const float2 v = bf2f(__ldg(xp + kb * 4 + t4));
    xv[2 * kb + 0] = v.x;
    xv[2 * kb + 1] = v.y;
    sx += v.x + v.y;
  }
  const float mu = quad_sum(sx) * (1.f / C);
  float vx = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const float d = xv[k] - mu;
    vx = fmaf(d, d, vx);
  }
  const float rs = rsqrtf(quad_sum(vx) * (1.f / C) + eps);
  float hacc[NH] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 16; ++kb) {
    const int c0 = kb * 8 + t4 * 2;
    const float y0 = bf16_rn(fmaf((xv[2 * kb + 0] - mu) * rs, s_lnw[c0 + 0], s_lnb[c0 + 0]));
    const float y1 = bf16_rn(fmaf((xv[2 * kb + 1] - mu) * rs, s_lnw[c0 + 1], s_lnb[c0 + 1]));
#pragma unroll
    for (int h = 0; h < NH; ++h)
      hacc[h] = fmaf(y0, s_wb[h * C + c0 + 0], fmaf(y1, s_wb[h * C + c0 + 1], hacc[h]));
  }
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    const float s = quad_sum(hacc[h]);
    if (t4 == 0)
      BIAS[(static_cast<long>(h) * L + i) * L + j] =
          __float2bfloat16_rn(keep ? (s * inv_scale) : -INFINITY);
  }
}

// ---------------------------------------------------------------------------
// 1. 222 KiB Row-Resident Z+KV On-Chip Fused Forward (L in [128, 208], L % 8 == 0)
//    sY: 52 KiB [2][208][64] (128B swizzle)
//    sK: 52 KiB [4][208][32] (64B swizzle)
//    sV: 52 KiB [4][208][32] (64B swizzle)
//    sW: 16 KiB + sO: 16 KiB (= 32 KiB combined weight buffer / gated O + out stage)
//    sB: 32 KiB [2_stage][2_wg][64][64] (double-buffered bias, also holds Wv / Wo!)
//    sCtrl: 2 KiB (mbarriers + mask bits + gb/bo/lnw)
//    Total = 222 KiB (227,328 B <= 232,448 B).
// ---------------------------------------------------------------------------
namespace rrf {
constexpr int ROWS_MAX = 208;
constexpr int Y_HALF = ROWS_MAX * 64 * 2;     // 26,624 B
constexpr int Y_BYTES = 2 * Y_HALF;           // 53,248 B (52 KiB)
constexpr int KV_HEAD = ROWS_MAX * D * 2;     // 13,312 B
constexpr int K_BYTES = NH * KV_HEAD;         // 53,248 B (52 KiB)
constexpr int V_BYTES = NH * KV_HEAD;         // 53,248 B (52 KiB)
constexpr int W_BYTES = 16384;                // 16 KiB
constexpr int O_BYTES = 16384;                // 16 KiB
constexpr int B_TILE = 64 * 64 * 2;           // 8,192 B
constexpr int B_BYTES = 2 * 2 * B_TILE;       // 32,768 B (32 KiB)
constexpr int CTRL_BYTES = 2048;              // 2 KiB
constexpr int SMEM = Y_BYTES + K_BYTES + V_BYTES + W_BYTES + O_BYTES + B_BYTES + CTRL_BYTES;
static_assert(SMEM == 227328, "rrf SMEM");
static_assert(SMEM <= kMaxSmem, "rrf SMEM limit");
static_assert((Y_HALF % 1024) == 0 && (KV_HEAD % 1024) == 0, "rrf align");
constexpr int THREADS = 384;
}  // namespace rrf

template <int TAIL_N>
__global__ void __launch_bounds__(rrf::THREADS, 1) ta_onchip_fwd_row_resident(
    int L, int tr, int add_res, float eps, float inv_scale, float scl, float eps_next, int bias_out_tr,
    const __grid_constant__ CUtensorMap xmap,
    const __grid_constant__ CUtensorMap ymap,
    const __grid_constant__ CUtensorMap wq_map,
    const __grid_constant__ CUtensorMap wk_map,
    const __grid_constant__ CUtensorMap wv_map,
    const __grid_constant__ CUtensorMap wg_map,
    const __grid_constant__ CUtensorMap wo_map,
    const __grid_constant__ CUtensorMap bmap,
    const float* __restrict__ LNW,
    const float* __restrict__ LNB,
    const float* __restrict__ GB,
    const float* __restrict__ BO,
    const uint8_t* __restrict__ MASK,
    const int* __restrict__ ANY_LIVE,
    const uint8_t* __restrict__ KEEP_U8,
    const float* __restrict__ KR_PTR,
    const bf* __restrict__ X_RAW,
    const bf* __restrict__ BIAS_RAW,
    bf* __restrict__ Y_RAW,
    const float* __restrict__ LNW_NEXT,
    const float* __restrict__ LNB_NEXT,
    const bf* __restrict__ WB16_NEXT,
    bf* __restrict__ BIAS_OUT,
    bf* __restrict__ Q_SAVE,
    bf* __restrict__ K_SAVE,
    bf* __restrict__ V_SAVE,
    bf* __restrict__ G_SAVE,
    bf* __restrict__ O_SAVE,
    float* __restrict__ LSE_SAVE,
    int* __restrict__ FLAGS) {
  using namespace rrf;
  static_assert(TAIL_N == 0 || TAIL_N == 8 || TAIL_N == 16 || TAIL_N == 64, "TAIL_N");
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();

  const uint32_t sBase = sa(raw);
  const uint32_t sY = sBase;
  const uint32_t sK = sY + Y_BYTES;
  const uint32_t sV = sK + K_BYTES;
  const uint32_t sW = sV + V_BYTES;
  const uint32_t sO = sW + W_BYTES;
  const uint32_t sB = sO + O_BYTES;
  const uint32_t sCtrl = sB + B_BYTES;

  auto sYh = [&](int kh) { return sY + static_cast<uint32_t>(kh) * Y_HALF; };
  auto sKh = [&](int h) { return sK + static_cast<uint32_t>(h) * KV_HEAD; };
  auto sVh = [&](int h) { return sV + static_cast<uint32_t>(h) * KV_HEAD; };
  auto sBs = [&](int st, int w) { return sB + static_cast<uint32_t>(st * 2 + w) * B_TILE; };

  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sCtrl - sBase));
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(raw + (sCtrl - sBase) + 128);
  float* s_gb = reinterpret_cast<float*>(raw + (sCtrl - sBase) + 256);
  float* s_bo = s_gb + C;
  float* s_lnw = s_bo + C;

  const uint32_t bar_z = sCtrl;
  const uint32_t bar_w = sCtrl + 8;
  auto bar_bf = [&](int st) { return sCtrl + 16 + 8 * st; };
  auto bar_be = [&](int st) { return sCtrl + 32 + 8 * st; };

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid < C) {
    s_gb[tid] = (GB != nullptr) ? __ldg(GB + tid) : 0.f;
    s_bo[tid] = (BO != nullptr) ? __ldg(BO + tid) : 0.f;
    s_lnw[tid] = __ldg(LNW + tid);
  }
  if (tid < 32) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 32 + tid;
      const bool ok = (idx < L) && (MASK == nullptr || __ldg(MASK + idx) != 0);
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
      if (tid == 0) s_mask[i] = m;
    }
  }
  if (tid == 0) {
    bar_init(bars + 0, 1);  // bar_z
    bar_init(bars + 1, 1);  // bar_w
    bar_init(bars + 2, 1);  // bar_bf[0]
    bar_init(bars + 3, 1);  // bar_bf[1]
    bar_init(bars + 4, 8);  // bar_be[0]
    bar_init(bars + 5, 8);  // bar_be[1]
    bar_init_fence();
  }
  __syncthreads();

  const int i_row = blockIdx.x;
  if (i_row >= L) return;

  const int nk_full = (L >= 192) ? 3 : 2;
  const int tail_k = L - nk_full * 64;
  const int qt_full = nk_full + ((TAIL_N == 64) ? 1 : 0);
  const bool has_fringe_q = (TAIL_N == 8 || TAIL_N == 16);
  const int nk_total = nk_full + (TAIL_N > 0 ? 1 : 0);
  const int all_dead = (ANY_LIVE != nullptr && *ANY_LIVE == 0);
  const bool mi_ok = (((s_mask[i_row >> 5] >> (i_row & 31)) & 1u) != 0u);
  const bool save_qkvg = (Q_SAVE != nullptr);
  const bool save_ol = (O_SAVE != nullptr);
  const bool has_drop = (KEEP_U8 != nullptr);
  const bool emit_bias = (BIAS_OUT != nullptr);
  const float inv_kr = has_drop ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  const int w = (wg > 0) ? (wg - 1) : 0;
  const int T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;

  auto load_w128 = [&](const CUtensorMap* wm, uint32_t dst_base, uint32_t bar) __attribute__((always_inline)) {
    for (int oh = 0; oh < 2; ++oh)
      for (int kh = 0; kh < 2; ++kh)
        load_2d(wm, dst_base + static_cast<uint32_t>((oh * 2 + kh) * 8192), bar, kh * 64, oh * 64);
  };

  if (wg == 0) {
    reg_dealloc<40>();
  } else {
    reg_alloc<232>();
  }

  // -----------------------------------------------------------------------
  // Phase 1: Load Z_i -> sY, Wk -> sW+sO, Wv -> sB; normalize sY in-place.
  // -----------------------------------------------------------------------
  if (wg == 0 && tid == 0) {
    prefetch_map(&xmap); prefetch_map(&ymap);
    prefetch_map(&wq_map); prefetch_map(&wk_map); prefetch_map(&wv_map);
    prefetch_map(&wg_map); prefetch_map(&wo_map); prefetch_map(&bmap);
    expect_tx(bar_z, static_cast<uint32_t>(qt_full * 2 * 8192));
    for (int qt = 0; qt < qt_full; ++qt) {
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t dst = sYh(kh) + static_cast<uint32_t>(qt * 64 * 128);
        if (tr) load_4d(&xmap, dst, bar_z, kh * 64, qt * 64, i_row, 0);
        else load_3d(&xmap, dst, bar_z, kh * 64, qt * 64, i_row);
      }
    }
    expect_tx(bar_w, 65536u);
    load_w128(&wk_map, sW, bar_w);
    load_w128(&wv_map, sB, bar_w);
  }
  if (wg > 0) {
    if (has_fringe_q && w == 0) {
      const int nr = L - 192;
      for (int idx = T; idx < nr * 16; idx += 128) {
        const int rloc = idx >> 4, c16 = idx & 15;
        const int j = 192 + rloc;
        const long xrow = tr ? (static_cast<long>(j) * L + i_row) : (static_cast<long>(i_row) * L + j);
        cp_async16(sw128_off(sYh(c16 >> 3), j, c16 & 7), X_RAW + xrow * C + c16 * 8, true);
      }
      cp_async_commit();
      cp_async_wait<0>();
    }
    if (has_fringe_q) named_sync(1, 256);
    wait(bar_z, 0);
    for (int qt = w; qt < qt_full; qt += 2) {
      const int j0 = qt * 64;
      const int ja = j0 + 16 * wi + g8, jb = ja + 8;
      const bool l0 = mi_ok && (ja < L) && (((s_mask[ja >> 5] >> (ja & 31)) & 1u) != 0u);
      const bool l1 = mi_ok && (jb < L) && (((s_mask[jb >> 5] >> (jb & 31)) & 1u) != 0u);
      uint32_t xa[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        ldsm_x4(sw128_off(sYh(kb >> 2), j0 + lrow, (2 * kb + lcol8) & 7), xa[kb]);
      float acc_mu[2] = {0.f, 0.f};
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const float2 lo0 = bf2f(xa[kb][0]), lo1 = bf2f(xa[kb][2]);
        const float2 hi0 = bf2f(xa[kb][1]), hi1 = bf2f(xa[kb][3]);
        acc_mu[0] += (lo0.x + lo0.y) + (lo1.x + lo1.y);
        acc_mu[1] += (hi0.x + hi0.y) + (hi1.x + hi1.y);
      }
      const float inv_c = 1.f / static_cast<float>(C);
      const float mu0 = quad_sum(acc_mu[0]) * inv_c;
      const float mu1 = quad_sum(acc_mu[1]) * inv_c;
      float acc_v[2] = {0.f, 0.f};
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const float2 lo0 = bf2f(xa[kb][0]), lo1 = bf2f(xa[kb][2]);
        const float2 hi0 = bf2f(xa[kb][1]), hi1 = bf2f(xa[kb][3]);
        const float dx0 = lo0.x - mu0, dy0 = lo0.y - mu0, dx1 = lo1.x - mu0, dy1 = lo1.y - mu0;
        const float ex0 = hi0.x - mu1, ey0 = hi0.y - mu1, ex1 = hi1.x - mu1, ey1 = hi1.y - mu1;
        acc_v[0] += ((dx0 * dx0 + dy0 * dy0) + dx1 * dx1) + dy1 * dy1;
        acc_v[1] += ((ex0 * ex0 + ey0 * ey0) + ex1 * ex1) + ey1 * ey1;
      }
      const float r0 = rsqrtf(quad_sum(acc_v[0]) * inv_c + eps);
      const float r1 = rsqrtf(quad_sum(acc_v[1]) * inv_c + eps);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t ya[4];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int k = kb * 16 + hf * 8 + t4 * 2;
          const float2 gm = *reinterpret_cast<const float2*>(s_lnw + k);
          const float2 bt = __ldg(reinterpret_cast<const float2*>(LNB + k));
          const float2 a = bf2f(xa[kb][hf * 2]);
          const float2 c = bf2f(xa[kb][hf * 2 + 1]);
          ya[2 * hf + 0] = l0 ? pack2(fmaf((a.x - mu0) * r0, gm.x, bt.x), fmaf((a.y - mu0) * r0, gm.y, bt.y)) : 0u;
          ya[2 * hf + 1] = l1 ? pack2(fmaf((c.x - mu1) * r1, gm.x, bt.x), fmaf((c.y - mu1) * r1, gm.y, bt.y)) : 0u;
        }
        stsm_x4(sw128_off(sYh(kb >> 2), j0 + lrow, (2 * kb + lcol8) & 7), ya[0], ya[1], ya[2], ya[3]);
      }
    }
    if (has_fringe_q && w == 1) {
      const int nr = L - 192;
      for (int rloc = wi; rloc < nr; rloc += 4) {
        const int j = 192 + rloc;
        const bool rl = mi_ok && (((s_mask[j >> 5] >> (j & 31)) & 1u) != 0u);
        const int col = lane * 4;
        const uint32_t addr = sw128_off(sYh(col >> 6), j, (col & 63) >> 3) + ((col & 7) * 2);
        const uint32_t u0 = rl ? *reinterpret_cast<const uint32_t*>(raw + (addr - sBase)) : 0u;
        const uint32_t u1 = rl ? *reinterpret_cast<const uint32_t*>(raw + (addr + 4 - sBase)) : 0u;
        const float2 a0 = bf2f(u0), a1 = bf2f(u1);
        float s = (a0.x + a0.y) + (a1.x + a1.y);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        const float mu = s * (1.f / C);
        float v = (a0.x - mu) * (a0.x - mu) + (a0.y - mu) * (a0.y - mu) +
                  (a1.x - mu) * (a1.x - mu) + (a1.y - mu) * (a1.y - mu);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        const float rs = rsqrtf(v * (1.f / C) + eps);
        const float2 gm0 = *reinterpret_cast<const float2*>(s_lnw + col);
        const float2 gm1 = *reinterpret_cast<const float2*>(s_lnw + col + 2);
        const float2 bt0 = __ldg(reinterpret_cast<const float2*>(LNB + col));
        const float2 bt1 = __ldg(reinterpret_cast<const float2*>(LNB + col + 2));
        *reinterpret_cast<uint32_t*>(raw + (addr - sBase)) =
            rl ? pack2(fmaf((a0.x - mu) * rs, gm0.x, bt0.x), fmaf((a0.y - mu) * rs, gm0.y, bt0.y)) : 0u;
        *reinterpret_cast<uint32_t*>(raw + (addr + 4 - sBase)) =
            rl ? pack2(fmaf((a1.x - mu) * rs, gm1.x, bt1.x), fmaf((a1.y - mu) * rs, gm1.y, bt1.y)) : 0u;
      }
    }
    fence_proxy_async();
    wait(bar_w, 0);
  }
  __syncthreads();

  // -----------------------------------------------------------------------
  // Phase 2: K (wg=1 -> sK) and V (wg=2 -> sV) for ALL rows [0, L)
  // -----------------------------------------------------------------------
  if (wg > 0) {
    const uint32_t w_base = (w == 0) ? sW : sB;
    auto sDst = [&](int h) { return (w == 0) ? sKh(h) : sVh(h); };
    bf* save_ptr = (w == 0) ? K_SAVE : V_SAVE;
    for (int qt = 0; qt < qt_full; ++qt) {
      const int j0 = qt * 64;
      for (int oh = 0; oh < 2; ++oh) {
        float acc[32];
        wg_fence();
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const uint32_t yb = sYh(kh) + static_cast<uint32_t>(j0 * 128);
          const uint32_t wb = w_base + static_cast<uint32_t>((oh * 2 + kh) * 8192);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            mma_ss_n64<0, 0>(acc, desc_k128(yb + kk * 32), desc_k128(wb + kk * 32), (kh | kk) ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(acc);
        const int ja = j0 + 16 * wi + g8, jb = ja + 8;
        const bool v0 = (ja < L), v1 = (jb < L);
#pragma unroll
        for (int hl = 0; hl < 2; ++hl) {
          const int h = oh * 2 + hl;
#pragma unroll
          for (int i2 = 0; i2 < 2; ++i2) {
            const int b = hl * 16 + i2 * 8;
            stsm_x4(sw64_off(sDst(h), j0 + lrow, 2 * i2 + lcol8),
                    pack2(acc[b + 0], acc[b + 1]), pack2(acc[b + 2], acc[b + 3]),
                    pack2(acc[b + 4], acc[b + 5]), pack2(acc[b + 6], acc[b + 7]));
          }
          if (save_qkvg) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              if (!(hf ? v1 : v0)) continue;
              uint32_t pk[4];
#pragma unroll
              for (int i = 0; i < 4; ++i)
                pk[i] = pack2(acc[hl * 16 + 4 * i + 2 * hf], acc[hl * 16 + 4 * i + 2 * hf + 1]);
              const long orow = static_cast<long>(i_row) * L + (hf ? jb : ja);
              *reinterpret_cast<uint4*>(save_ptr + orow * C + h * D + 8 * t4) = quad_transpose_m(pk, lane);
            }
          }
        }
      }
    }
    if (has_fringe_q) {
      const int j0 = 192;
      const int h = wi;
      const int oh = h >> 1, hcol = (h & 1) * 32;
      uint32_t ya[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int k0 = 16 * kb + 2 * t4;
        auto lu32 = [&](int r, int k) -> uint32_t {
          if (r >= L) return 0u;
          const uint32_t addr = sw128_off(sYh(k >> 6), r, (k & 63) >> 3) + ((k & 7) * 2);
          return *reinterpret_cast<const uint32_t*>(raw + (addr - sBase));
        };
        ya[kb][0] = lu32(j0 + g8, k0);
        ya[kb][1] = lu32(j0 + g8 + 8, k0);
        ya[kb][2] = lu32(j0 + g8, k0 + 8);
        ya[kb][3] = lu32(j0 + g8 + 8, k0 + 8);
      }
      float acc[4][4];
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t wb = w_base + static_cast<uint32_t>((oh * 2 + (kb >> 2)) * 8192);
        const int k0_loc = (kb & 3) * 16 + 2 * t4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int n_loc = hcol + q * 8 + g8;
          const uint32_t a0 = sw128_off(wb, n_loc, k0_loc >> 3) + ((k0_loc & 7) * 2);
          const uint32_t a1 = sw128_off(wb, n_loc, (k0_loc + 8) >> 3) + (((k0_loc + 8) & 7) * 2);
          uint32_t bf2[2] = {*reinterpret_cast<const uint32_t*>(raw + (a0 - sBase)),
                             *reinterpret_cast<const uint32_t*>(raw + (a1 - sBase))};
          mma_m16n8k16(acc[q], ya[kb], bf2);
        }
      }
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int j = j0 + g8 + 8 * hf;
        if (j >= L) continue;
        uint32_t pk[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) pk[q] = pack2(acc[q][2 * hf], acc[q][2 * hf + 1]);
        const uint4 out4 = quad_transpose_m(pk, lane);
        *reinterpret_cast<uint4*>(raw + (sw64_off(sDst(h), j, t4) - sBase)) = out4;
        if (save_qkvg) {
          const long orow = static_cast<long>(i_row) * L + j;
          *reinterpret_cast<uint4*>(save_ptr + orow * C + h * D + 8 * t4) = out4;
        }
      }
    }
    fence_proxy_async();
  }
  __syncthreads();

  // -----------------------------------------------------------------------
  // Phase 3: Full 64-row query tiles (Q -> FlashAttn -> G -> Wo -> Drop -> Res -> Out)
  // -----------------------------------------------------------------------
  int wph = 1;  // bar_w was waited at parity 0 above.
  int bst = 0, bph = 0;
  int bad = 0;

  for (int qt = 0; qt < qt_full; ++qt) {
    const int j0 = qt * 64;
    // 3a) Load Wq into sW..sW+32K (sW+sO)
    if (wg == 0 && tid == 0) {
      expect_tx(bar_w, 32768u);
      load_w128(&wq_map, sW, bar_w);
    }
    if (wg > 0) {
      wait(bar_w, wph);
    }
    wph ^= 1;

    uint32_t qa[2][2][4];
    if (wg > 0) {
      float qacc[32];
      const uint32_t wb_q = sW + static_cast<uint32_t>(w * 2 * 8192);
      wg_fence();
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t yb = sYh(kh) + static_cast<uint32_t>(j0 * 128);
        const uint32_t wb = wb_q + static_cast<uint32_t>(kh * 8192);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_ss_n64<0, 0>(qacc, desc_k128(yb + kk * 32), desc_k128(wb + kk * 32), (kh | kk) ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(qacc);
      const int ja = j0 + 16 * wi + g8, jb = ja + 8;
      const bool v0 = (ja < L), v1 = (jb < L);
#pragma unroll
      for (int hl = 0; hl < 2; ++hl) {
        const int b = hl * 16;
        qa[hl][0][0] = pack2(qacc[b + 0], qacc[b + 1]);
        qa[hl][0][1] = pack2(qacc[b + 2], qacc[b + 3]);
        qa[hl][0][2] = pack2(qacc[b + 4], qacc[b + 5]);
        qa[hl][0][3] = pack2(qacc[b + 6], qacc[b + 7]);
        qa[hl][1][0] = pack2(qacc[b + 8], qacc[b + 9]);
        qa[hl][1][1] = pack2(qacc[b + 10], qacc[b + 11]);
        qa[hl][1][2] = pack2(qacc[b + 12], qacc[b + 13]);
        qa[hl][1][3] = pack2(qacc[b + 14], qacc[b + 15]);
        if (save_qkvg) {
          const int h = w * 2 + hl;
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            if (!(hf ? v1 : v0)) continue;
            uint32_t pk[4] = {qa[hl][0][hf], qa[hl][0][2 + hf], qa[hl][1][hf], qa[hl][1][2 + hf]};
            const long orow = static_cast<long>(i_row) * L + (hf ? jb : ja);
            *reinterpret_cast<uint4*>(Q_SAVE + orow * C + h * D + 8 * t4) = quad_transpose_m(pk, lane);
          }
        }
      }
    }
    __syncthreads();  // Wq consumed -> wg=0 prefetches Wg into sW+sO while FlashAttn runs!

    if (wg == 0 && tid == 0) {
      expect_tx(bar_w, 32768u);
      load_w128(&wg_map, sW, bar_w);
      // Stream bias tiles into double-buffered sB for hl=0..1, kt=0..nk_total-1!
      for (int hl = 0; hl < 2; ++hl) {
        for (int kt = 0; kt < nk_total; ++kt) {
          wait(bar_be(bst), bph ^ 1);
          expect_tx(bar_bf(bst), 2 * B_TILE);
          load_3d(&bmap, sBs(bst, 0), bar_bf(bst), kt * 64, j0, hl);
          load_3d(&bmap, sBs(bst, 1), bar_bf(bst), kt * 64, j0, 2 + hl);
          if (++bst == 2) { bst = 0; bph ^= 1; }
        }
      }
    }

    float o_all[2][16];
    if (wg > 0) {
      const int ja = j0 + 16 * wi + g8, jb = ja + 8;
      const bool v0 = (ja < L), v1 = (jb < L);
      for (int hl = 0; hl < 2; ++hl) {
        const int h = w * 2 + hl;
        const uint32_t kh_base = sKh(h);
        const uint32_t vh_base = sVh(h);
        float (&o)[16] = o_all[hl];
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = 0.f;
        float m0_r = -INFINITY, m1_r = -INFINITY;
        float l0_r = 0.f, l1_r = 0.f;
        float s[32];
        uint32_t p[16];

        auto load_bias_g = [&](int kt) __attribute__((always_inline)) {
          wait(bar_bf(bst), bph);
          const uint32_t bt = sBs(bst, w);
#pragma unroll
          for (int i2 = 0; i2 < 4; ++i2) {
            uint32_t raw4[4];
            ldsm_x4(sw128_off(bt, lrow, (i2 * 2 + lcol8) & 7), raw4);
            unpack_bf16_frag4_to_f32(raw4, s + i2 * 8, true);
          }
          fence_regs(s);
          __syncwarp();
          if (lane == 0) arrive(bar_be(bst));
          if (++bst == 2) { bst = 0; bph ^= 1; }
          wg_fence();
          const uint32_t ka = kh_base + static_cast<uint32_t>(kt * 4096);
          mma_rs_n64<0>(s, qa[hl][0], desc_k64(ka), 1u);
          mma_rs_n64<0>(s, qa[hl][1], desc_k64(ka + 32), 1u);
          wg_commit();
        };

        auto pv_full = [&](int kt) __attribute__((always_inline)) {
          const uint32_t va = vh_base + static_cast<uint32_t>(kt * 4096);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
            mma_rs_n32<1>(o, a, desc_mn64(va + kk * 1024, 4096), 1u);
          }
          wg_commit();
        };

        auto softmax_full = [&](bool wait_pv) __attribute__((always_inline)) {
          float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            mx0 = fmaxf(mx0, fmaxf(s[4 * i + 0], s[4 * i + 1]));
            mx1 = fmaxf(mx1, fmaxf(s[4 * i + 2], s[4 * i + 3]));
          }
          mx0 = quad_max(mx0) * scl;
          mx1 = quad_max(mx1) * scl;
          const bool u0 = mx0 > m0_r + kTau, u1 = mx1 > m1_r + kTau;
          const float n0 = u0 ? mx0 : m0_r, n1 = u1 ? mx1 : m1_r;
          const float f0 = u0 ? ex2f(m0_r - n0) : 1.f, f1 = u1 ? ex2f(m1_r - n1) : 1.f;
          const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
          float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float p0 = ex2f(fmaf(s[4 * i + 0], scl, nm0));
            const float p1 = ex2f(fmaf(s[4 * i + 1], scl, nm0));
            const float p2 = ex2f(fmaf(s[4 * i + 2], scl, nm1));
            const float p3 = ex2f(fmaf(s[4 * i + 3], scl, nm1));
            s[4 * i + 0] = p0; s[4 * i + 1] = p1; s[4 * i + 2] = p2; s[4 * i + 3] = p3;
            sum0 += p0 + p1;
            sum1 += p2 + p3;
          }
          sum0 = quad_sum(sum0);
          sum1 = quad_sum(sum1);
          if (wait_pv) { wg_wait<0>(); fence_regs(o); }
          if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              o[4 * i + 0] *= f0; o[4 * i + 1] *= f0;
              o[4 * i + 2] *= f1; o[4 * i + 3] *= f1;
            }
            l0_r = l0_r * f0 + sum0;
            l1_r = l1_r * f1 + sum1;
            m0_r = n0; m1_r = n1;
          } else {
            l0_r += sum0;
            l1_r += sum1;
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            p[2 * i + 0] = pack2(s[4 * i + 0], s[4 * i + 1]);
            p[2 * i + 1] = pack2(s[4 * i + 2], s[4 * i + 3]);
          }
        };

        if (nk_full > 0) {
          load_bias_g(0);
          wg_wait<0>();
          fence_regs(s);
          softmax_full(false);
          for (int kt = 1; kt < nk_full; ++kt) {
            load_bias_g(kt);
            pv_full(kt - 1);
            wg_wait<1>();
            fence_regs(s);
            softmax_full(true);
          }
        }
        if constexpr (TAIL_N > 0) {
          wait(bar_bf(bst), bph);
          const uint32_t bt = sBs(bst, w);
          constexpr int NI2 = (TAIL_N + 15) / 16;
          float st[TAIL_N / 2];
#pragma unroll
          for (int i2 = 0; i2 < NI2; ++i2) {
            uint32_t r4[4];
            ldsm_x4(sw128_off(bt, lrow, (2 * i2 + lcol8) & 7), r4);
            const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
            st[8 * i2 + 0] = a0.x; st[8 * i2 + 1] = a0.y; st[8 * i2 + 2] = a1.x; st[8 * i2 + 3] = a1.y;
            if constexpr (TAIL_N > 8) {
              st[8 * i2 + 4] = a2.x; st[8 * i2 + 5] = a2.y; st[8 * i2 + 6] = a3.x; st[8 * i2 + 7] = a3.y;
            }
          }
          fence_regs(st);
          __syncwarp();
          if (lane == 0) arrive(bar_be(bst));
          if (++bst == 2) { bst = 0; bph ^= 1; }
          wg_fence();
          const uint32_t ka = kh_base + static_cast<uint32_t>(nk_full * 4096);
          if constexpr (TAIL_N == 8) {
            float t4d[4] = {st[0], st[1], st[2], st[3]};
            mma_rs_n8<0>(t4d, qa[hl][0], desc_k64(ka), 1u);
            mma_rs_n8<0>(t4d, qa[hl][1], desc_k64(ka + 32), 1u);
            wg_commit();
            for (int i = 0; i < 4; ++i) st[i] = t4d[i];
          } else if constexpr (TAIL_N == 16) {
            float t8d[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) t8d[i] = st[i];
            mma_rs_n16<0>(t8d, qa[hl][0], desc_k64(ka), 1u);
            mma_rs_n16<0>(t8d, qa[hl][1], desc_k64(ka + 32), 1u);
            wg_commit();
#pragma unroll
            for (int i = 0; i < 8; ++i) st[i] = t8d[i];
          } else {
            float t32d[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) t32d[i] = st[i];
            mma_rs_n64<0>(t32d, qa[hl][0], desc_k64(ka), 1u);
            mma_rs_n64<0>(t32d, qa[hl][1], desc_k64(ka + 32), 1u);
            wg_commit();
#pragma unroll
            for (int i = 0; i < 32; ++i) st[i] = t32d[i];
          }
          if (nk_full > 0) {
            pv_full(nk_full - 1);
            wg_wait<1>();
          } else {
            wg_wait<0>();
          }
          fence_regs(st);
          float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
          for (int i = 0; i < TAIL_N / 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            if (c0 < tail_k) { mx0 = fmaxf(mx0, st[4 * i + 0]); mx1 = fmaxf(mx1, st[4 * i + 2]); }
            if (c0 + 1 < tail_k) { mx0 = fmaxf(mx0, st[4 * i + 1]); mx1 = fmaxf(mx1, st[4 * i + 3]); }
          }
          mx0 = quad_max(mx0) * scl;
          mx1 = quad_max(mx1) * scl;
          const bool u0 = mx0 > m0_r + kTau, u1 = mx1 > m1_r + kTau;
          const float n0 = u0 ? mx0 : m0_r, n1 = u1 ? mx1 : m1_r;
          const float f0 = u0 ? ex2f(m0_r - n0) : 1.f, f1 = u1 ? ex2f(m1_r - n1) : 1.f;
          const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
          float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
          for (int i = 0; i < TAIL_N / 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float p0 = (c0 < tail_k) ? ex2f(fmaf(st[4 * i + 0], scl, nm0)) : 0.f;
            const float p1 = (c0 + 1 < tail_k) ? ex2f(fmaf(st[4 * i + 1], scl, nm0)) : 0.f;
            const float p2 = (c0 < tail_k) ? ex2f(fmaf(st[4 * i + 2], scl, nm1)) : 0.f;
            const float p3 = (c0 + 1 < tail_k) ? ex2f(fmaf(st[4 * i + 3], scl, nm1)) : 0.f;
            st[4 * i + 0] = p0; st[4 * i + 1] = p1; st[4 * i + 2] = p2; st[4 * i + 3] = p3;
            sum0 += p0 + p1;
            sum1 += p2 + p3;
          }
          sum0 = quad_sum(sum0);
          sum1 = quad_sum(sum1);
          if (nk_full > 0) { wg_wait<0>(); fence_regs(o); }
          if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              o[4 * i + 0] *= f0; o[4 * i + 1] *= f0;
              o[4 * i + 2] *= f1; o[4 * i + 3] *= f1;
            }
            l0_r = l0_r * f0 + sum0;
            l1_r = l1_r * f1 + sum1;
            m0_r = n0; m1_r = n1;
          } else {
            l0_r += sum0;
            l1_r += sum1;
          }
          constexpr int PV_STEPS = (TAIL_N + 15) / 16;
          uint32_t pt[PV_STEPS * 4];
#pragma unroll
          for (int i = 0; i < PV_STEPS * 4; ++i) pt[i] = 0u;
#pragma unroll
          for (int i = 0; i < TAIL_N / 8; ++i) {
            pt[2 * i + 0] = pack2(st[4 * i + 0], st[4 * i + 1]);
            pt[2 * i + 1] = pack2(st[4 * i + 2], st[4 * i + 3]);
          }
          wg_fence();
          const uint32_t va = vh_base + static_cast<uint32_t>(nk_full * 4096);
#pragma unroll
          for (int kk = 0; kk < PV_STEPS; ++kk) {
            const uint32_t a[4] = {pt[4 * kk], pt[4 * kk + 1], pt[4 * kk + 2], pt[4 * kk + 3]};
            mma_rs_n32<1>(o, a, desc_mn64(va + kk * 1024, 4096), 1u);
          }
          wg_commit();
          wg_wait<0>();
          fence_regs(o);
        } else {
          wg_fence();
          pv_full(nk_full - 1);
          wg_wait<0>();
          fence_regs(o);
        }

        if (v0) bad |= !(l0_r > 0.f) || !(l0_r < 3.0e38f);
        if (v1) bad |= !(l1_r > 0.f) || !(l1_r < 3.0e38f);
        const float inv0 = (v0 && l0_r > 0.f) ? (1.f / l0_r) : 0.f;
        const float inv1 = (v1 && l1_r > 0.f) ? (1.f / l1_r) : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[4 * i + 0] *= inv0; o[4 * i + 1] *= inv0;
          o[4 * i + 2] *= inv1; o[4 * i + 3] *= inv1;
        }
        if (save_ol) {
          if (t4 == 0) {
            float* lp = LSE_SAVE + (static_cast<size_t>(i_row) * NH + h) * L + ja;
            if (v0) lp[0] = (m0_r > -INFINITY ? m0_r : 0.f) + __log2f(l0_r);
            if (v1) lp[8] = (m1_r > -INFINITY ? m1_r : 0.f) + __log2f(l1_r);
          }
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            if (!(hf ? v1 : v0)) continue;
            uint32_t pk[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
              pk[i] = pack2(o[4 * i + 2 * hf], o[4 * i + 2 * hf + 1]);
            const long orow = static_cast<long>(i_row) * L + (hf ? jb : ja);
            *reinterpret_cast<uint4*>(O_SAVE + orow * C + h * D + 8 * t4) = quad_transpose_m(pk, lane);
          }
        }
      }
      wait(bar_w, wph);
    }
    wph ^= 1;
    // Wait for all bias TMA loads in this qt to finish before overwriting sB with Wo!
    __syncthreads();

    if (wg == 0 && tid == 0) {
      expect_tx(bar_w, 32768u);
      load_w128(&wo_map, sB, bar_w);
    }
    if (wg > 0) {
      // Compute G = sY @ Wg^T (from sW+sO) -> multiply sigmoid(G + gb) * O -> write u into sW (16 KiB)!
      float gacc[32];
      const uint32_t wb_g = sW + static_cast<uint32_t>(w * 2 * 8192);
      wg_fence();
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t yb = sYh(kh) + static_cast<uint32_t>(j0 * 128);
        const uint32_t wb = wb_g + static_cast<uint32_t>(kh * 8192);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_ss_n64<0, 0>(gacc, desc_k128(yb + kk * 32), desc_k128(wb + kk * 32), (kh | kk) ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(gacc);
      const int ja = j0 + 16 * wi + g8, jb = ja + 8;
      const bool v0 = (ja < L), v1 = (jb < L);
      if (save_qkvg) {
#pragma unroll
        for (int hl = 0; hl < 2; ++hl) {
          const int h = w * 2 + hl;
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            if (!(hf ? v1 : v0)) continue;
            uint32_t pk[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
              pk[i] = pack2(gacc[hl * 16 + 4 * i + 2 * hf], gacc[hl * 16 + 4 * i + 2 * hf + 1]);
            const long orow = static_cast<long>(i_row) * L + (hf ? jb : ja);
            *reinterpret_cast<uint4*>(G_SAVE + orow * C + h * D + 8 * t4) = quad_transpose_m(pk, lane);
          }
        }
      }
      // Compute u = O * sigmoid(G + gb) and stage in sW (sW is 16 KiB: wg=0 -> first 64 cols, wg=1 -> second 64 cols)!
      uint32_t ua[4][4];
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2) {
        const int hl = i2 >> 1, b = i2 * 8;
        const int c0 = w * 64 + i2 * 16 + 2 * t4;
        const float2 gb0 = *reinterpret_cast<const float2*>(s_gb + c0);
        const float2 gb1 = *reinterpret_cast<const float2*>(s_gb + c0 + 8);
        const float* oh = o_all[hl];
        const int ob = (i2 & 1) * 8;
        ua[i2][0] = pack2(sigmoid_t(gacc[b + 0] + gb0.x) * oh[ob + 0], sigmoid_t(gacc[b + 1] + gb0.y) * oh[ob + 1]);
        ua[i2][1] = pack2(sigmoid_t(gacc[b + 2] + gb0.x) * oh[ob + 2], sigmoid_t(gacc[b + 3] + gb0.y) * oh[ob + 3]);
        ua[i2][2] = pack2(sigmoid_t(gacc[b + 4] + gb1.x) * oh[ob + 4], sigmoid_t(gacc[b + 5] + gb1.y) * oh[ob + 5]);
        ua[i2][3] = pack2(sigmoid_t(gacc[b + 6] + gb1.x) * oh[ob + 6], sigmoid_t(gacc[b + 7] + gb1.y) * oh[ob + 7]);
      }
      // Wait for all WGs to finish reading Wg from sW+sO? Sync BEFORE overwriting sW!
      named_sync(1, 256);
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2)
        stsm_x4(sw128_off(sW + static_cast<uint32_t>(w * 8192), lrow, (2 * i2 + lcol8) & 7),
                ua[i2][0], ua[i2][1], ua[i2][2], ua[i2][3]);
      fence_proxy_async();
      wait(bar_w, wph);
    }
    wph ^= 1;
    __syncthreads();  // u in sW, Wo in sB!

    if (wg > 0) {
      float yacc[32];
      const uint32_t wb_o = sB + static_cast<uint32_t>(w * 2 * 8192);
      wg_fence();
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t ub = sW + static_cast<uint32_t>(kh * 8192);
        const uint32_t wb = wb_o + static_cast<uint32_t>(kh * 8192);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_ss_n64<0, 0>(yacc, desc_k128(ub + kk * 32), desc_k128(wb + kk * 32), (kh | kk) ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(yacc);
      const int ja = j0 + 16 * wi + g8, jb = ja + 8;
      const bool rl0 = mi_ok && (ja < L) && (((s_mask[ja >> 5] >> (ja & 31)) & 1u) != 0u);
      const bool rl1 = mi_ok && (jb < L) && (((s_mask[jb >> 5] >> (jb & 31)) & 1u) != 0u);
      const long xr0 = tr ? (static_cast<long>(ja) * L + i_row) : (static_cast<long>(i_row) * L + ja);
      const long xr1 = tr ? (static_cast<long>(jb) * L + i_row) : (static_cast<long>(i_row) * L + jb);
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2) {
        uint32_t pk[4];
#pragma unroll
        for (int i_sub = 0; i_sub < 2; ++i_sub) {
          const int i = 2 * i2 + i_sub;
          const int col = w * 64 + 8 * i + 2 * t4;
          const float2 bv = *reinterpret_cast<const float2*>(s_bo + col);
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            if (!(hf ? rl1 : rl0)) {
              pk[2 * i_sub + hf] = 0u;
              continue;
            }
            float a0 = yacc[4 * i + 2 * hf + 0] + bv.x;
            float a1 = yacc[4 * i + 2 * hf + 1] + bv.y;
            if (has_drop) {
              const int j = hf ? jb : ja;
              const uint16_t k2 = load_keep_u8x2(KEEP_U8 + j * C + col);
              a0 = apply_drop_f32(bf16_rn(a0), static_cast<uint8_t>(k2 & 0xffu), inv_kr);
              a1 = apply_drop_f32(bf16_rn(a1), static_cast<uint8_t>(k2 >> 8), inv_kr);
            } else {
              a0 = bf16_rn(a0);
              a1 = bf16_rn(a1);
            }
            if (add_res) {
              const float2 xv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(X_RAW + (hf ? xr1 : xr0) * C + col)));
              a0 += xv.x;
              a1 += xv.y;
            }
            pk[2 * i_sub + hf] = pack2(a0, a1);
          }
        }
        stsm_x4(sw128_off(sO + static_cast<uint32_t>(w * 8192), lrow, (2 * i2 + lcol8) & 7),
                pk[0], pk[1], pk[2], pk[3]);
      }
      fence_proxy_async();
      named_sync(1, 256);
      if (T == 0) {
        if (tr) store_4d(&ymap, sO + static_cast<uint32_t>(w * 8192), w * 64, j0, i_row, 0);
        else store_3d(&ymap, sO + static_cast<uint32_t>(w * 8192), w * 64, j0, i_row);
        bulk_commit();
      }
      if (emit_bias) {
        // Each WG emits 32 rows of bias_out from sO (BF16-rounded z_out)!
        for (int rloc = w * 32 + wi; rloc < w * 32 + 32; rloc += 4) {
          const int j = j0 + rloc;
          if (j < L) {
            emit_bias_from_smem_row(
                L, i_row, j, bias_out_tr, raw, sBase, sO, rloc,
                LNW_NEXT, LNB_NEXT, WB16_NEXT, eps_next, inv_scale,
                MASK, all_dead, BIAS_OUT, lane);
          }
        }
      }
      if (T == 0) bulk_wait_read<0>();
    }
    __syncthreads();
  }

  // -----------------------------------------------------------------------
  // Phase 4: Exact 16-row fringe (qt = 3, rows [192, L)) via warp mma.sync
  //          Zero OOB on sY/sK/sV and zero wasted compute on rows 208..255!
  // -----------------------------------------------------------------------
  if (has_fringe_q) {
    const int j0 = 192;
    const int nr = L - 192;
    // Load Wq into sW+sO, Wg into sB (we have 64 KiB free!).
    if (wg == 0 && tid == 0) {
      expect_tx(bar_w, 65536u);
      load_w128(&wq_map, sW, bar_w);
      load_w128(&wg_map, sB, bar_w);
    }
    if (wg > 0) wait(bar_w, wph);
    wph ^= 1;
    __syncthreads();

    uint32_t o_dummy = 0u;
    (void)o_dummy;
    if (wg == 1) {
      // Exact 16-row fringe (qt=3, rows [192, L)): warps 0..3 handle heads h=0..3!
      // sW+sO holds Wq, sB holds Wg; after Q & G we overwrite sW (16 KiB) with u=O*sig(G+gb).
      const int h = wi;
      const int oh = h >> 1, hcol = (h & 1) * 32;
      uint32_t ya[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int k0 = 16 * kb + 2 * t4;
        auto lu32 = [&](int r, int k) -> uint32_t {
          if (r >= L) return 0u;
          const uint32_t addr = sw128_off(sYh(k >> 6), r, (k & 63) >> 3) + ((k & 7) * 2);
          return *reinterpret_cast<const uint32_t*>(raw + (addr - sBase));
        };
        ya[kb][0] = lu32(j0 + g8, k0);
        ya[kb][1] = lu32(j0 + g8 + 8, k0);
        ya[kb][2] = lu32(j0 + g8, k0 + 8);
        ya[kb][3] = lu32(j0 + g8 + 8, k0 + 8);
      }
      // 4a) Q_h [16, 32]
      float qf[4][4];
#pragma unroll
      for (int q = 0; q < 4; ++q) qf[q][0] = qf[q][1] = qf[q][2] = qf[q][3] = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t wb = sW + static_cast<uint32_t>((oh * 2 + (kb >> 2)) * 8192);
        const int k0_loc = (kb & 3) * 16 + 2 * t4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int n_loc = hcol + q * 8 + g8;
          const uint32_t a0 = sw128_off(wb, n_loc, k0_loc >> 3) + ((k0_loc & 7) * 2);
          const uint32_t a1 = sw128_off(wb, n_loc, (k0_loc + 8) >> 3) + (((k0_loc + 8) & 7) * 2);
          uint32_t bf2[2] = {*reinterpret_cast<const uint32_t*>(raw + (a0 - sBase)),
                             *reinterpret_cast<const uint32_t*>(raw + (a1 - sBase))};
          mma_m16n8k16(qf[q], ya[kb], bf2);
        }
      }
      uint32_t qa_f[2][4];
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        qa_f[ks][0] = pack2(qf[2 * ks + 0][0], qf[2 * ks + 0][1]);
        qa_f[ks][1] = pack2(qf[2 * ks + 0][2], qf[2 * ks + 0][3]);
        qa_f[ks][2] = pack2(qf[2 * ks + 1][0], qf[2 * ks + 1][1]);
        qa_f[ks][3] = pack2(qf[2 * ks + 1][2], qf[2 * ks + 1][3]);
      }
      if (save_qkvg) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int j = j0 + g8 + 8 * hf;
          if (j >= L) continue;
          uint32_t pk[4] = {qa_f[0][hf], qa_f[0][2 + hf], qa_f[1][hf], qa_f[1][2 + hf]};
          *reinterpret_cast<uint4*>(Q_SAVE + (static_cast<long>(i_row) * L + j) * C + h * D + 8 * t4) =
              quad_transpose_m(pk, lane);
        }
      }
      // 4b) G_h [16, 32] (from sB holding Wg)
      float gf[4][4];
#pragma unroll
      for (int q = 0; q < 4; ++q) gf[q][0] = gf[q][1] = gf[q][2] = gf[q][3] = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t wb = sB + static_cast<uint32_t>((oh * 2 + (kb >> 2)) * 8192);
        const int k0_loc = (kb & 3) * 16 + 2 * t4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int n_loc = hcol + q * 8 + g8;
          const uint32_t a0 = sw128_off(wb, n_loc, k0_loc >> 3) + ((k0_loc & 7) * 2);
          const uint32_t a1 = sw128_off(wb, n_loc, (k0_loc + 8) >> 3) + (((k0_loc + 8) & 7) * 2);
          uint32_t bf2[2] = {*reinterpret_cast<const uint32_t*>(raw + (a0 - sBase)),
                             *reinterpret_cast<const uint32_t*>(raw + (a1 - sBase))};
          mma_m16n8k16(gf[q], ya[kb], bf2);
        }
      }
      if (save_qkvg) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int j = j0 + g8 + 8 * hf;
          if (j >= L) continue;
          uint32_t pk[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) pk[q] = pack2(gf[q][2 * hf], gf[q][2 * hf + 1]);
          *reinterpret_cast<uint4*>(G_SAVE + (static_cast<long>(i_row) * L + j) * C + h * D + 8 * t4) =
              quad_transpose_m(pk, lane);
        }
      }
      // 4c) Attention [16, L] x [L, 32] (8 keys/step using m16n8k16!)
      float oa[4][4];
#pragma unroll
      for (int d8 = 0; d8 < 4; ++d8) oa[d8][0] = oa[d8][1] = oa[d8][2] = oa[d8][3] = 0.f;
      float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
      const uint32_t kh_b = sKh(h), vh_b = sVh(h);
      const bf* b_h = BIAS_RAW + static_cast<long>(h) * L * L;
      const int qr0 = j0 + g8, qr1 = qr0 + 8;
      for (int k0 = 0; k0 < L; k0 += 8) {
        const int kc = k0 + 2 * t4;
        float sf[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (qr0 < L && kc < L) sf[0] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * L + kc));
        if (qr0 < L && kc + 1 < L) sf[1] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * L + kc + 1));
        if (qr1 < L && kc < L) sf[2] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * L + kc));
        if (qr1 < L && kc + 1 < L) sf[3] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * L + kc + 1));
        const int kk = k0 + g8;
        const bool kok = (kk < L);
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          const int dc = 16 * kb + 2 * t4;
          auto lk = [&](int c) -> uint32_t {
            if (!kok) return 0u;
            return *reinterpret_cast<const uint32_t*>(raw + (sw64_off(kh_b, kk, c >> 3) + ((c & 7) * 2) - sBase));
          };
          uint32_t kf[2] = {lk(dc), lk(dc + 8)};
          mma_m16n8k16(sf, qa_f[kb], kf);
        }
        float mx0 = quad_max(fmaxf((kc < L) ? sf[0] : -INFINITY, (kc + 1 < L) ? sf[1] : -INFINITY)) * scl;
        float mx1 = quad_max(fmaxf((kc < L) ? sf[2] : -INFINITY, (kc + 1 < L) ? sf[3] : -INFINITY)) * scl;
        const float n0 = fmaxf(m_r[0], mx0), n1 = fmaxf(m_r[1], mx1);
        const float a0 = (m_r[0] > -INFINITY) ? ex2f(m_r[0] - n0) : 0.f;
        const float a1 = (m_r[1] > -INFINITY) ? ex2f(m_r[1] - n1) : 0.f;
        const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
        const float p0 = (kc < L) ? ex2f(fmaf(sf[0], scl, nm0)) : 0.f;
        const float p1 = (kc + 1 < L) ? ex2f(fmaf(sf[1], scl, nm0)) : 0.f;
        const float p2 = (kc < L) ? ex2f(fmaf(sf[2], scl, nm1)) : 0.f;
        const float p3 = (kc + 1 < L) ? ex2f(fmaf(sf[3], scl, nm1)) : 0.f;
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          oa[d8][0] *= a0; oa[d8][1] *= a0;
          oa[d8][2] *= a1; oa[d8][3] *= a1;
        }
        l_r[0] = l_r[0] * a0 + quad_sum(p0 + p1);
        l_r[1] = l_r[1] * a1 + quad_sum(p2 + p3);
        m_r[0] = n0; m_r[1] = n1;
        uint32_t pa[4] = {pack2(p0, p1), pack2(p2, p3), 0u, 0u};
        const int vk0 = k0 + 2 * t4;
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          const int dc = d8 * 8 + g8;
          auto lv = [&](int r) -> uint16_t {
            if (r >= L) return 0u;
            return *reinterpret_cast<const uint16_t*>(raw + (sw64_off(vh_b, r, dc >> 3) + ((dc & 7) * 2) - sBase));
          };
          uint32_t vf[2] = {static_cast<uint32_t>(lv(vk0)) | (static_cast<uint32_t>(lv(vk0 + 1)) << 16), 0u};
          mma_m16n8k16(oa[d8], pa, vf);
        }
      }
      if (qr0 < L) bad |= !(l_r[0] > 0.f) || !(l_r[0] < 3.0e38f);
      if (qr1 < L) bad |= !(l_r[1] > 0.f) || !(l_r[1] < 3.0e38f);
      const float inv0 = (qr0 < L && l_r[0] > 0.f) ? (1.f / l_r[0]) : 0.f;
      const float inv1 = (qr1 < L && l_r[1] > 0.f) ? (1.f / l_r[1]) : 0.f;
      if (save_ol) {
        if (t4 == 0) {
          float* lp = LSE_SAVE + (static_cast<size_t>(i_row) * NH + h) * L + qr0;
          if (qr0 < L) lp[0] = (m_r[0] > -INFINITY ? m_r[0] : 0.f) + __log2f(l_r[0]);
          if (qr1 < L) lp[8] = (m_r[1] > -INFINITY ? m_r[1] : 0.f) + __log2f(l_r[1]);
        }
      }
      // Write O (if SAVE_MODE>=1) and u = O * sig(G+gb) into sW (flat [16, 128] BF16)!
      bf* s_u = reinterpret_cast<bf*>(raw + (sW - sBase));
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int j = hf ? qr1 : qr0;
        if (j >= L) continue;
        const float inv = hf ? inv1 : inv0;
        uint32_t pko[4], pku[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int c0 = h * D + q * 8 + 2 * t4;
          const float2 gbv = *reinterpret_cast<const float2*>(s_gb + c0);
          const float o0 = oa[q][2 * hf + 0] * inv, o1 = oa[q][2 * hf + 1] * inv;
          pko[q] = pack2(o0, o1);
          pku[q] = pack2(sigmoid_t(gf[q][2 * hf + 0] + gbv.x) * o0,
                         sigmoid_t(gf[q][2 * hf + 1] + gbv.y) * o1);
        }
        if (save_ol) {
          *reinterpret_cast<uint4*>(O_SAVE + (static_cast<long>(i_row) * L + j) * C + h * D + 8 * t4) =
              quad_transpose_m(pko, lane);
        }
        *reinterpret_cast<uint4*>(s_u + (j - j0) * C + h * D + 8 * t4) = quad_transpose_m(pku, lane);
      }
    }
    __syncthreads();

    // 4d) Load Wo into sB and compute y = u @ Wo^T [16, 128] on wg=1 (4 warps x 32 cols)!
    if (wg == 0 && tid == 0) {
      expect_tx(bar_w, 32768u);
      load_w128(&wo_map, sB, bar_w);
    }
    if (wg > 0) wait(bar_w, wph);
    wph ^= 1;
    __syncthreads();

    if (wg == 1) {
      const bf* s_u = reinterpret_cast<const bf*>(raw + (sW - sBase));
      bf* s_z = reinterpret_cast<bf*>(raw + (sO - sBase));
      const int oh = wi >> 1, hcol = (wi & 1) * 32;
      float yacc[4][4];
#pragma unroll
      for (int q = 0; q < 4; ++q) yacc[q][0] = yacc[q][1] = yacc[q][2] = yacc[q][3] = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int k0 = 16 * kb + 2 * t4;
        uint32_t ua[4] = {0u, 0u, 0u, 0u};
        if (g8 < nr) {
          ua[0] = *reinterpret_cast<const uint32_t*>(s_u + g8 * C + k0);
          ua[2] = *reinterpret_cast<const uint32_t*>(s_u + g8 * C + k0 + 8);
        }
        if (g8 + 8 < nr) {
          ua[1] = *reinterpret_cast<const uint32_t*>(s_u + (g8 + 8) * C + k0);
          ua[3] = *reinterpret_cast<const uint32_t*>(s_u + (g8 + 8) * C + k0 + 8);
        }
        const uint32_t wb = sB + static_cast<uint32_t>((oh * 2 + (kb >> 2)) * 8192);
        const int k0_loc = (kb & 3) * 16 + 2 * t4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int n_loc = hcol + q * 8 + g8;
          const uint32_t a0 = sw128_off(wb, n_loc, k0_loc >> 3) + ((k0_loc & 7) * 2);
          const uint32_t a1 = sw128_off(wb, n_loc, (k0_loc + 8) >> 3) + (((k0_loc + 8) & 7) * 2);
          uint32_t bf2[2] = {*reinterpret_cast<const uint32_t*>(raw + (a0 - sBase)),
                             *reinterpret_cast<const uint32_t*>(raw + (a1 - sBase))};
          mma_m16n8k16(yacc[q], ua, bf2);
        }
      }
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int rloc = g8 + 8 * hf;
        const int j = j0 + rloc;
        if (j >= L) continue;
        const bool rl = mi_ok && (((s_mask[j >> 5] >> (j & 31)) & 1u) != 0u);
        const long yrow = tr ? (static_cast<long>(j) * L + i_row) : (static_cast<long>(i_row) * L + j);
        uint32_t pk[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          if (!rl) { pk[q] = 0u; continue; }
          const int col = wi * 32 + q * 8 + 2 * t4;
          const float2 bv = *reinterpret_cast<const float2*>(s_bo + col);
          float a0 = yacc[q][2 * hf + 0] + bv.x;
          float a1 = yacc[q][2 * hf + 1] + bv.y;
          if (has_drop) {
            const uint16_t k2 = load_keep_u8x2(KEEP_U8 + j * C + col);
            a0 = apply_drop_f32(bf16_rn(a0), static_cast<uint8_t>(k2 & 0xffu), inv_kr);
            a1 = apply_drop_f32(bf16_rn(a1), static_cast<uint8_t>(k2 >> 8), inv_kr);
          } else {
            a0 = bf16_rn(a0); a1 = bf16_rn(a1);
          }
          if (add_res) {
            const float2 xv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(X_RAW + yrow * C + col)));
            a0 += xv.x; a1 += xv.y;
          }
          pk[q] = pack2(a0, a1);
        }
        const uint4 out4 = quad_transpose_m(pk, lane);
        *reinterpret_cast<uint4*>(Y_RAW + yrow * C + wi * 32 + 8 * t4) = out4;
        if (emit_bias) *reinterpret_cast<uint4*>(s_z + rloc * C + wi * 32 + 8 * t4) = out4;
      }
      if (emit_bias) {
        named_sync(3, 128);
        for (int rloc = wi; rloc < nr; rloc += 4) {
          const int j = j0 + rloc;
          const int bq = bias_out_tr ? j : i_row;
          const int bk = bias_out_tr ? i_row : j;
          const bool keep_k = (MASK == nullptr) || (__ldg(MASK + bk) != 0) || (bk == 0 && all_dead);
          const bool rl = mi_ok && (((s_mask[j >> 5] >> (j & 31)) & 1u) != 0u);
          if (!rl) {
            if (lane == 0) {
              const bf bv = __float2bfloat16_rn(keep_k ? 0.f : -INFINITY);
#pragma unroll
              for (int h = 0; h < NH; ++h) BIAS_OUT[(static_cast<long>(h) * L + bq) * L + bk] = bv;
            }
            continue;
          }
          const int col = lane * 4;
          const float2 a0 = bf2f(*reinterpret_cast<const uint32_t*>(s_z + rloc * C + col));
          const float2 a1 = bf2f(*reinterpret_cast<const uint32_t*>(s_z + rloc * C + col + 2));
          float s = (a0.x + a0.y) + (a1.x + a1.y);
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
          const float mu = s * (1.f / C);
          float v = (a0.x - mu) * (a0.x - mu) + (a0.y - mu) * (a0.y - mu) + (a1.x - mu) * (a1.x - mu) + (a1.y - mu) * (a1.y - mu);
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
          const float rs = rsqrtf(v * (1.f / C) + eps_next);
          const float2 gm0 = __ldg(reinterpret_cast<const float2*>(LNW_NEXT + col));
          const float2 gm1 = __ldg(reinterpret_cast<const float2*>(LNW_NEXT + col + 2));
          const float2 bt0 = __ldg(reinterpret_cast<const float2*>(LNB_NEXT + col));
          const float2 bt1 = __ldg(reinterpret_cast<const float2*>(LNB_NEXT + col + 2));
          const float y0 = bf16_rn(fmaf((a0.x - mu) * rs, gm0.x, bt0.x));
          const float y1 = bf16_rn(fmaf((a0.y - mu) * rs, gm0.y, bt0.y));
          const float y2 = bf16_rn(fmaf((a1.x - mu) * rs, gm1.x, bt1.x));
          const float y3 = bf16_rn(fmaf((a1.y - mu) * rs, gm1.y, bt1.y));
#pragma unroll
          for (int h = 0; h < NH; ++h) {
            const float2 w0 = bf2f(__ldg(reinterpret_cast<const uint32_t*>(WB16_NEXT + h * C + col)));
            const float2 w1 = bf2f(__ldg(reinterpret_cast<const uint32_t*>(WB16_NEXT + h * C + col + 2)));
            float ac = fmaf(y0, w0.x, fmaf(y1, w0.y, fmaf(y2, w1.x, y3 * w1.y)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ac += __shfl_xor_sync(0xffffffffu, ac, off);
            if (lane == 0)
              BIAS_OUT[(static_cast<long>(h) * L + bq) * L + bk] =
                  __float2bfloat16_rn(keep_k ? (ac * inv_scale) : -INFINITY);
          }
        }
      }
    }
    __syncthreads();
  }
  if (bad) atomicAdd(FLAGS, 1);
}

          // Wait: also check non-aligned L in [128, 208]!
          // Wait: Phase 4 above already uses Y_RAW, BIAS_RAW. Keep all args consistent!

// ---------------------------------------------------------------------------
// 2. Flattened L^2 Projection, Core Fallback, Gate & Head Packing (L in [64, 256], L % 8 == 0)
//    T = L * L is ALWAYS an exact multiple of 64 (since (8*k)^2 = 64*k^2)!
//    At L = 200: 625 chunks (vs 800 per-row chunks -> -21.875% scheduled rows, ZERO tail waste!).
// ---------------------------------------------------------------------------
namespace flat_fr {
constexpr int BM = 128, NX = 2, XT = BM * C, WT = 4 * C * C, WBT = 16 * C;
constexpr int THREADS = 384, SMEM = (WT + WBT + NX * XT) * 2 + 2 * C * 4 + 256;
static_assert(SMEM <= kMaxSmem, "flat_fr smem");
}  // namespace flat_fr

template <bool SKIP_BIAS>
__global__ void __launch_bounds__(flat_fr::THREADS, 1) ta_flat_front_wgmma(
    int L, int T, int nchunks, int ntiles, float eps, float inv_scale, int tr,
    const __grid_constant__ CUtensorMap tma_x, const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_wb,
    const bf* __restrict__ X_RAW,
    const float* __restrict__ LNW, const float* __restrict__ LNB,
    const uint8_t* __restrict__ MASK,
    const __grid_constant__ CUtensorMap tma_q, const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v, const __grid_constant__ CUtensorMap tma_g,
    bf* __restrict__ BIAS,
    const int* __restrict__ ANY_LIVE) {
  (void)X_RAW;
  extern __shared__ __align__(1024) unsigned char arena[];
  if ((sa(arena) & 1023u) != 0u) __trap();
  const uint32_t base_w = sa(arena);
  const uint32_t base_wb = base_w + static_cast<uint32_t>(flat_fr::WT * 2);
  const uint32_t base_x = base_wb + static_cast<uint32_t>(flat_fr::WBT * 2);
  const uint32_t base_ln = base_x + static_cast<uint32_t>(flat_fr::NX * flat_fr::XT * 2);
  const uint32_t base_bar = base_ln + static_cast<uint32_t>(2 * C * 4);
  float* ln_buf = reinterpret_cast<float*>(arena + (base_ln - base_w));

  const uint32_t bar_w_ready = base_bar;
  auto bar_x_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + s); };
  auto bar_x_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + flat_fr::NX + s); };

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  if (tid < 2 * C) {
    ln_buf[tid] = (tid < C) ? __ldg(LNW + tid) : __ldg(LNB + tid - C);
  }
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_w));
    bar_init(bar_arr, 1u);
    for (int s = 0; s < flat_fr::NX; ++s) {
      bar_init(bar_arr + 1 + s, 1u);
      bar_init(bar_arr + 1 + flat_fr::NX + s, 8u);
    }
    bar_init_fence();
  }
  __syncthreads();

  const int cpr = (L + 63) >> 6;
  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_w);
      prefetch_map(&tma_wb);
      prefetch_map(&tma_x);
      expect_tx(bar_w_ready, static_cast<uint32_t>((flat_fr::WT + flat_fr::WBT) * 2));
      for (int kh = 0; kh < 2; ++kh) {
        for (int blk = 0; blk < 2; ++blk) {
          load_2d(&tma_w, base_w + static_cast<uint32_t>((kh * 4 * C + blk * 256) * 128),
                  bar_w_ready, kh * 64, blk * 256);
        }
        load_2d(&tma_wb, base_wb + static_cast<uint32_t>(kh * 16 * 128), bar_w_ready, kh * 64, 0);
      }
      RingCursor prod{0, 0};
      for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
        wait(bar_x_free(prod.slot), static_cast<uint32_t>(prod.phase ^ 1));
        expect_tx(bar_x_full(prod.slot), static_cast<uint32_t>(flat_fr::XT * 2));
        for (int half = 0; half < 2; ++half) {
          const FlatChunk fc = decode_flat_chunk(tile_idx * 2 + half, nchunks, cpr, L, tr);
          for (int kh = 0; kh < 2; ++kh) {
            const uint32_t dst = base_x + static_cast<uint32_t>(
                (prod.slot * flat_fr::XT + kh * flat_fr::BM * 64 + half * 64 * 64) * 2);
            if (tr != 0) load_4d(&tma_x, dst, bar_x_full(prod.slot), kh * 64, fc.col_j0, fc.row_i0, 0);
            else load_2d(&tma_x, dst, bar_x_full(prod.slot), kh * 64, fc.flat_row0);
          }
        }
        prod.step(flat_fr::NX);
      }
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, true);
  wait(bar_w_ready, 0u);
  const CUtensorMap* out_maps[4] = {&tma_q, &tma_k, &tma_v, &tma_g};
  RingCursor cons{0, 0};

  for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
    const uint32_t stage_x = base_x + static_cast<uint32_t>(cons.slot * flat_fr::XT * 2);
    const FlatChunk fc = decode_flat_chunk(tile_idx * 2 + lm.wg_slot, nchunks, cpr, L, tr);
    wait(bar_x_full(cons.slot), static_cast<uint32_t>(cons.phase));
    uint32_t x_frag[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(swz_tile128_addr(stage_x, flat_fr::BM, lm.m_row, kb * 2 + lm.m_col8), x_frag[kb]);
    }
    const int loc0 = lm.warp_in_wg * 16 + lm.group;
    int ic0, jc0, ic1, jc1;
    bool inb0, inb1;
    flat_pair_coord(fc, loc0, L, T, tr, ic0, jc0, inb0);
    flat_pair_coord(fc, loc0 + 8, L, T, tr, ic1, jc1, inb1);
    const bool live0 = fc.valid && inb0 && ((MASK == nullptr) || (__ldg(MASK + ic0) != 0 && __ldg(MASK + jc0) != 0));
    const bool live1 = fc.valid && inb1 && ((MASK == nullptr) || (__ldg(MASK + ic1) != 0 && __ldg(MASK + jc1) != 0));
    uint32_t norm_frag[8][4];
    apply_ln_fwd_pair(x_frag, norm_frag, ln_buf, lm.sub, eps, live0, live1);

    float proj_acc[2][64];
    auto dispatch_proj = [&](float (&dst)[64], int proj_id) __attribute__((always_inline)) {
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t w_off = static_cast<uint32_t>(((kb >> 2) * 4 * C + proj_id * C) * 128 + (kb & 3) * 32);
        mma_rs_n128<0>(dst, norm_frag[kb], desc_k128(base_w + w_off), kb ? 1u : 0u);
      }
      wg_commit();
    };
    dispatch_proj(proj_acc[0], 0);
#pragma unroll
    for (int proj_id = 0; proj_id < 4; ++proj_id) {
      float (&cur_acc)[64] = proj_acc[proj_id & 1];
      if (proj_id + 1 < 4) {
        dispatch_proj(proj_acc[(proj_id + 1) & 1], proj_id + 1);
        wg_wait<1>();
      } else {
        wg_wait<0>();
      }
      fence_regs(cur_acc);
      if (proj_id > 0) {
        if (lm.wg_tid == 0) bulk_wait_read<0>();
        named_sync(3 + lm.wg_slot, 128);
      }
      emit_bf16_tile_128(stage_x, flat_fr::BM, lm, cur_acc);
      fence_proxy_async();
      named_sync(3 + lm.wg_slot, 128);
      if (lm.wg_tid == 0 && fc.valid) {
        for (int kh = 0; kh < 2; ++kh) {
          const uint32_t src = stage_x + static_cast<uint32_t>(kh * flat_fr::BM * 128 + lm.wg_slot * 64 * 128);
          if (tr != 0) store_3d_el(out_maps[proj_id], src, kh * 64, fc.col_j0, fc.row_i0);
          else store_2d_el(out_maps[proj_id], src, kh * 64, fc.flat_row0);
        }
        bulk_commit();
      }
    }
    if constexpr (!SKIP_BIAS) {
      float bias_acc[8];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t wb_off = static_cast<uint32_t>((kb >> 2) * 16 * 128 + (kb & 3) * 32);
        mma_rs_n16<0>(bias_acc, norm_frag[kb], desc_k128(base_wb + wb_off), kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(bias_acc);
      if (lm.sub < 2 && fc.valid) {
        const bool none_live = (ANY_LIVE != nullptr && *ANY_LIVE == 0);
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          if (!((rh != 0) ? inb1 : inb0)) continue;
          const int ic = (rh != 0) ? ic1 : ic0;
          const int jc = (rh != 0) ? jc1 : jc0;
          const bool keep_col = (MASK == nullptr) || (__ldg(MASK + jc) != 0) || (jc == 0 && none_live);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h_idx = lm.sub * 2 + e;
            const float out_b = keep_col ? (bias_acc[rh * 2 + e] * inv_scale) : -INFINITY;
            BIAS[(static_cast<long>(h_idx) * L + ic) * L + jc] = __float2bfloat16_rn(out_b);
          }
        }
      }
    }
    if (lm.wg_tid == 0 && fc.valid) bulk_wait_read<0>();
    named_sync(3 + lm.wg_slot, 128);
    if (lm.lane == 0) arrive(bar_x_free(cons.slot));
    cons.step(flat_fr::NX);
  }
}

// Flattened L^2 Q/K/V/G recompute-only (no bias, no LN stats output) for selective recompute split mode.
__global__ void __launch_bounds__(flat_fr::THREADS, 1) ta_flat_recompute_qkvg_wgmma(
    int L, int T, int nchunks, int ntiles, float eps, int tr,
    const __grid_constant__ CUtensorMap tma_x, const __grid_constant__ CUtensorMap tma_w,
    const bf* __restrict__ X_RAW,
    const float* __restrict__ LNW, const float* __restrict__ LNB,
    const uint8_t* __restrict__ MASK,
    const __grid_constant__ CUtensorMap tma_q, const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v, const __grid_constant__ CUtensorMap tma_g) {
  (void)X_RAW;
  extern __shared__ __align__(1024) unsigned char arena[];
  if ((sa(arena) & 1023u) != 0u) __trap();
  const uint32_t base_w = sa(arena);
  const uint32_t base_x = base_w + static_cast<uint32_t>(flat_fr::WT * 2);
  const uint32_t base_ln = base_x + static_cast<uint32_t>(flat_fr::NX * flat_fr::XT * 2);
  const uint32_t base_bar = base_ln + static_cast<uint32_t>(2 * C * 4);
  float* ln_buf = reinterpret_cast<float*>(arena + (base_ln - base_w));

  const uint32_t bar_w_ready = base_bar;
  auto bar_x_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + s); };
  auto bar_x_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + flat_fr::NX + s); };

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  if (tid < 2 * C) {
    ln_buf[tid] = (tid < C) ? __ldg(LNW + tid) : __ldg(LNB + tid - C);
  }
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_w));
    bar_init(bar_arr, 1u);
    for (int s = 0; s < flat_fr::NX; ++s) {
      bar_init(bar_arr + 1 + s, 1u);
      bar_init(bar_arr + 1 + flat_fr::NX + s, 8u);
    }
    bar_init_fence();
  }
  __syncthreads();

  const int cpr = (L + 63) >> 6;
  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_w);
      prefetch_map(&tma_x);
      expect_tx(bar_w_ready, static_cast<uint32_t>(flat_fr::WT * 2));
      for (int kh = 0; kh < 2; ++kh) {
        for (int blk = 0; blk < 2; ++blk) {
          load_2d(&tma_w, base_w + static_cast<uint32_t>((kh * 4 * C + blk * 256) * 128),
                  bar_w_ready, kh * 64, blk * 256);
        }
      }
      RingCursor prod{0, 0};
      for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
        wait(bar_x_free(prod.slot), static_cast<uint32_t>(prod.phase ^ 1));
        expect_tx(bar_x_full(prod.slot), static_cast<uint32_t>(flat_fr::XT * 2));
        for (int half = 0; half < 2; ++half) {
          const FlatChunk fc = decode_flat_chunk(tile_idx * 2 + half, nchunks, cpr, L, tr);
          for (int kh = 0; kh < 2; ++kh) {
            const uint32_t dst = base_x + static_cast<uint32_t>(
                (prod.slot * flat_fr::XT + kh * flat_fr::BM * 64 + half * 64 * 64) * 2);
            if (tr != 0) load_4d(&tma_x, dst, bar_x_full(prod.slot), kh * 64, fc.col_j0, fc.row_i0, 0);
            else load_2d(&tma_x, dst, bar_x_full(prod.slot), kh * 64, fc.flat_row0);
          }
        }
        prod.step(flat_fr::NX);
      }
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, true);
  wait(bar_w_ready, 0u);
  const CUtensorMap* out_maps[4] = {&tma_q, &tma_k, &tma_v, &tma_g};
  RingCursor cons{0, 0};

  for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
    const uint32_t stage_x = base_x + static_cast<uint32_t>(cons.slot * flat_fr::XT * 2);
    const FlatChunk fc = decode_flat_chunk(tile_idx * 2 + lm.wg_slot, nchunks, cpr, L, tr);
    wait(bar_x_full(cons.slot), static_cast<uint32_t>(cons.phase));
    uint32_t x_frag[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(swz_tile128_addr(stage_x, flat_fr::BM, lm.m_row, kb * 2 + lm.m_col8), x_frag[kb]);
    }
    const int loc0 = lm.warp_in_wg * 16 + lm.group;
    int ic0, jc0, ic1, jc1;
    bool inb0, inb1;
    flat_pair_coord(fc, loc0, L, T, tr, ic0, jc0, inb0);
    flat_pair_coord(fc, loc0 + 8, L, T, tr, ic1, jc1, inb1);
    const bool live0 = fc.valid && inb0 && ((MASK == nullptr) || (__ldg(MASK + ic0) != 0 && __ldg(MASK + jc0) != 0));
    const bool live1 = fc.valid && inb1 && ((MASK == nullptr) || (__ldg(MASK + ic1) != 0 && __ldg(MASK + jc1) != 0));
    uint32_t norm_frag[8][4];
    apply_ln_fwd_pair(x_frag, norm_frag, ln_buf, lm.sub, eps, live0, live1);

    float proj_acc[2][64];
    auto dispatch_proj = [&](float (&dst)[64], int proj_id) __attribute__((always_inline)) {
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t w_off = static_cast<uint32_t>(((kb >> 2) * 4 * C + proj_id * C) * 128 + (kb & 3) * 32);
        mma_rs_n128<0>(dst, norm_frag[kb], desc_k128(base_w + w_off), kb ? 1u : 0u);
      }
      wg_commit();
    };
    dispatch_proj(proj_acc[0], 0);
#pragma unroll
    for (int proj_id = 0; proj_id < 4; ++proj_id) {
      float (&cur_acc)[64] = proj_acc[proj_id & 1];
      if (proj_id + 1 < 4) {
        dispatch_proj(proj_acc[(proj_id + 1) & 1], proj_id + 1);
        wg_wait<1>();
      } else {
        wg_wait<0>();
      }
      fence_regs(cur_acc);
      if (proj_id > 0) {
        if (lm.wg_tid == 0) bulk_wait_read<0>();
        named_sync(3 + lm.wg_slot, 128);
      }
      emit_bf16_tile_128(stage_x, flat_fr::BM, lm, cur_acc);
      fence_proxy_async();
      named_sync(3 + lm.wg_slot, 128);
      if (lm.wg_tid == 0 && fc.valid) {
        for (int kh = 0; kh < 2; ++kh) {
          const uint32_t src = stage_x + static_cast<uint32_t>(kh * flat_fr::BM * 128 + lm.wg_slot * 64 * 128);
          if (tr != 0) store_3d_el(out_maps[proj_id], src, kh * 64, fc.col_j0, fc.row_i0);
          else store_2d_el(out_maps[proj_id], src, kh * 64, fc.flat_row0);
        }
        bulk_commit();
      }
    }
    if (lm.wg_tid == 0 && fc.valid) bulk_wait_read<0>();
    named_sync(3 + lm.wg_slot, 128);
    if (lm.lane == 0) arrive(bar_x_free(cons.slot));
    cons.step(flat_fr::NX);
  }
}

// Compact BM=64, BN=64 Forward Core using m64n32 PV + register rowsum (no 1.0s SMEM tile!).
// Used for L = 209..256 (or standalone core ablation).
namespace f64 {
constexpr int BM = 64, BN = 64, R = 2, NKV = 3, NB = 2;
constexpr int QT = BM * D, KVT = BN * D, STG = 2 * KVT, BT = BM * BN;
constexpr int THREADS = 384;
constexpr int SMEM = NB * BT * 2 + (R * QT + NKV * R * STG) * 2 + 256;
static_assert(SMEM <= kMaxSmem, "f64 smem");
}  // namespace f64

template <int TAIL_N, bool SAVE_LSE>
__global__ void __launch_bounds__(f64::THREADS, 1) ta_flat_fwd_core_wgmma64(
    int N, int H, int S, int qt_used, int nk_full, int tail_k, int ntasks, float scl,
    const __grid_constant__ CUtensorMap tma_q, const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v, const __grid_constant__ CUtensorMap tma_b,
    bf* __restrict__ OUT,
    float* __restrict__ LSE,
    int* __restrict__ FLAGS) {
  constexpr bool kHasTail = (TAIL_N > 0);
  const int nk_total = nk_full + (kHasTail ? 1 : 0);
  extern __shared__ __align__(1024) unsigned char arena[];
  if ((sa(arena) & 1023u) != 0u) __trap();
  const uint32_t base_b = sa(arena);
  const uint32_t base_q = base_b + static_cast<uint32_t>(f64::NB * f64::BT * 2);
  const uint32_t base_kv = base_q + static_cast<uint32_t>(f64::R * f64::QT * 2);
  const uint32_t base_bar = base_kv + static_cast<uint32_t>(f64::NKV * f64::R * f64::STG * 2);

  const uint32_t bar_q_full = base_bar;
  const uint32_t bar_q_free = base_bar + 8u;
  auto bar_kv_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(2 + s); };
  auto bar_kv_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(2 + f64::NKV + s); };
  auto bar_b_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(2 + 2 * f64::NKV + s); };
  auto bar_b_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(2 + 2 * f64::NKV + f64::NB + s); };

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_b));
    bar_init(bar_arr, 1u);
    bar_init(bar_arr + 1, 8u);
    for (int s = 0; s < f64::NKV; ++s) {
      bar_init(bar_arr + 2 + s, 1u);
      bar_init(bar_arr + 2 + f64::NKV + s, 8u);
    }
    for (int s = 0; s < f64::NB; ++s) {
      bar_init(bar_arr + 2 + 2 * f64::NKV + s, 1u);
      bar_init(bar_arr + 2 + 2 * f64::NKV + f64::NB + s, 8u);
    }
    bar_init_fence();
  }
  __syncthreads();

  auto unpack_task = [&](int task, int& head, int& qtile, int& grp) {
    qtile = task % qt_used;
    const int rem = task / qt_used;
    head = rem % H;
    grp = rem / H;
  };
  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_q);
      prefetch_map(&tma_k);
      prefetch_map(&tma_v);
      prefetch_map(&tma_b);
      RingCursor kv_prod{0, 0};
      RingCursor b_prod{0, 0};
      int iter = 0;
      for (int task = blockIdx.x; task < ntasks; task += static_cast<int>(gridDim.x), ++iter) {
        int head, qtile, grp;
        unpack_task(task, head, qtile, grp);
        wait(bar_q_free, static_cast<uint32_t>((iter & 1) ^ 1));
        expect_tx(bar_q_full, static_cast<uint32_t>(f64::R * f64::QT * 2));
        for (int r = 0; r < f64::R; ++r) {
          load_3d(&tma_q, base_q + static_cast<uint32_t>(r * f64::QT * 2), bar_q_full,
                  head * D, qtile * f64::BM, min(grp * f64::R + r, N - 1));
        }
        for (int ktile = 0; ktile < nk_total; ++ktile) {
          wait(bar_b_free(b_prod.slot), static_cast<uint32_t>(b_prod.phase ^ 1));
          expect_tx(bar_b_full(b_prod.slot), static_cast<uint32_t>(f64::BT * 2));
          load_3d(&tma_b, base_b + static_cast<uint32_t>(b_prod.slot * f64::BT * 2),
                  bar_b_full(b_prod.slot), ktile * f64::BN, qtile * f64::BM, head);
          b_prod.step(f64::NB);

          wait(bar_kv_free(kv_prod.slot), static_cast<uint32_t>(kv_prod.phase ^ 1));
          expect_tx(bar_kv_full(kv_prod.slot), static_cast<uint32_t>(f64::R * 2 * f64::KVT * 2));
          for (int r = 0; r < f64::R; ++r) {
            const int n_row = min(grp * f64::R + r, N - 1);
            const uint32_t k_dst = base_kv + static_cast<uint32_t>((kv_prod.slot * f64::R + r) * f64::STG * 2);
            load_3d(&tma_k, k_dst, bar_kv_full(kv_prod.slot), head * D, ktile * f64::BN, n_row);
            load_3d(&tma_v, k_dst + static_cast<uint32_t>(f64::KVT * 2), bar_kv_full(kv_prod.slot), head * D, ktile * f64::BN, n_row);
          }
          kv_prod.step(f64::NKV);
        }
      }
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, false);
  const int row_xor = lm.lane & 7;
  const uint32_t q_lane_base = base_q + static_cast<uint32_t>(lm.wg_slot * f64::QT * 2 + lm.m_row * D * 2);
  const uint32_t b_lane_base = base_b + static_cast<uint32_t>(lm.m_row * 128);
  RingCursor kv_cons{0, 0};
  RingCursor b_cons{0, 0};
  int pv_slot = 0;
  int bad_flag = 0;
  uint32_t q_frag[2][4];
  float o[16], m[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f}, s[32];
  uint32_t p[16];

  auto G_full = [&]() __attribute__((always_inline)) {
    wait(bar_b_full(b_cons.slot), static_cast<uint32_t>(b_cons.phase));
    load_bias_sw128_tile(b_lane_base + static_cast<uint32_t>(b_cons.slot * f64::BT * 2),
                         lm.m_col8, row_xor, false, s);
    fence_regs(s);
    __syncwarp();
    if (lm.lane == 0) arrive(bar_b_free(b_cons.slot));
    b_cons.step(f64::NB);
    wait(bar_kv_full(kv_cons.slot), static_cast<uint32_t>(kv_cons.phase));
    wg_fence();
    const uint32_t kaddr = base_kv + static_cast<uint32_t>((kv_cons.slot * f64::R + lm.wg_slot) * f64::STG * 2);
    mma_rs_n64<0>(s, q_frag[0], desc_k64(kaddr), 1u);
    mma_rs_n64<0>(s, q_frag[1], desc_k64(kaddr + 32u), 1u);
    wg_commit();
    kv_cons.step(f64::NKV);
  };
  auto PV_full = [&]() __attribute__((always_inline)) {
    const uint32_t vaddr = base_kv + static_cast<uint32_t>(((pv_slot * f64::R + lm.wg_slot) * f64::STG + f64::KVT) * 2);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
      mma_rs_n32<1>(o, a, desc_mn64(vaddr + static_cast<uint32_t>(kk * 1024), f64::KVT * 2u), 1u);
    }
    wg_commit();
  };
  auto release = [&]() __attribute__((always_inline)) {
    __syncwarp();
    if (lm.lane == 0) arrive(bar_kv_free(pv_slot));
    if (++pv_slot == f64::NKV) pv_slot = 0;
  };
  auto X_step = [&](bool wait_pv) __attribute__((always_inline)) {
    float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      m0 = fmaxf(m0, fmaxf(s[4 * i + 0], s[4 * i + 1]));
      m1 = fmaxf(m1, fmaxf(s[4 * i + 2], s[4 * i + 3]));
    }
    m0 = quad_max(m0) * scl;
    m1 = quad_max(m1) * scl;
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
      s[4 * i + 0] = p0; s[4 * i + 1] = p1; s[4 * i + 2] = p2; s[4 * i + 3] = p3;
      s0 += p0 + p1; s1 += p2 + p3;
    }
    s0 = quad_sum(s0); s1 = quad_sum(s1);
    if (wait_pv) { wg_wait<0>(); fence_regs(o); release(); }
    if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        o[4 * i + 0] *= f0; o[4 * i + 1] *= f0;
        o[4 * i + 2] *= f1; o[4 * i + 3] *= f1;
      }
      l_r[0] = l_r[0] * f0 + s0; l_r[1] = l_r[1] * f1 + s1;
      m[0] = n0; m[1] = n1;
    } else {
      l_r[0] += s0; l_r[1] += s1;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      p[2 * i + 0] = pack2(s[4 * i + 0], s[4 * i + 1]);
      p[2 * i + 1] = pack2(s[4 * i + 2], s[4 * i + 3]);
    }
  };
  int iter = 0;
  for (int task = blockIdx.x; task < ntasks; task += static_cast<int>(gridDim.x), ++iter) {
    int head, qtile, grp;
    unpack_task(task, head, qtile, grp);
    wait(bar_q_full, static_cast<uint32_t>(iter & 1));
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t swz = static_cast<uint32_t>((ks * 2 + lm.m_col8) ^ ((lm.m_row >> 1) & 3)) << 4;
      ldsm_x4(q_lane_base + swz, q_frag[ks]);
    }
    fence_regs(q_frag[0]);
    fence_regs(q_frag[1]);
    __syncwarp();
    if (lm.lane == 0) arrive(bar_q_free);
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
    m[0] = m[1] = -INFINITY; l_r[0] = l_r[1] = 0.f;
    if (nk_full > 0) {
      G_full();
      wg_wait<0>();
      fence_regs(s);
      X_step(false);
      for (int j = 1; j < nk_full; ++j) {
        G_full();
        PV_full();
        wg_wait<1>();
        fence_regs(s);
        X_step(true);
      }
    }
    if constexpr (kHasTail) {
      wait(bar_b_full(b_cons.slot), static_cast<uint32_t>(b_cons.phase));
      float tail_s[TAIL_N / 2];
      load_bias_sw128_tile(b_lane_base + static_cast<uint32_t>(b_cons.slot * f64::BT * 2),
                           lm.m_col8, row_xor, false, tail_s);
      fence_regs(tail_s);
      __syncwarp();
      if (lm.lane == 0) arrive(bar_b_free(b_cons.slot));
      b_cons.step(f64::NB);
      wait(bar_kv_full(kv_cons.slot), static_cast<uint32_t>(kv_cons.phase));
      wg_fence();
      const uint32_t kaddr = base_kv + static_cast<uint32_t>((kv_cons.slot * f64::R + lm.wg_slot) * f64::STG * 2);
      if constexpr (TAIL_N == 8) {
        float acc[4] = {tail_s[0], tail_s[1], tail_s[2], tail_s[3]};
        mma_rs_n8<0>(acc, q_frag[0], desc_k64(kaddr), 1u);
        mma_rs_n8<0>(acc, q_frag[1], desc_k64(kaddr + 32u), 1u);
        wg_commit();
        for (int i = 0; i < 4; ++i) tail_s[i] = acc[i];
      } else if constexpr (TAIL_N == 16) {
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = tail_s[i];
        mma_rs_n16<0>(acc, q_frag[0], desc_k64(kaddr), 1u);
        mma_rs_n16<0>(acc, q_frag[1], desc_k64(kaddr + 32u), 1u);
        wg_commit();
#pragma unroll
        for (int i = 0; i < 8; ++i) tail_s[i] = acc[i];
      } else if constexpr (TAIL_N == 32) {
        float acc[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = tail_s[i];
        mma_rs_n32<0>(acc, q_frag[0], desc_k64(kaddr), 1u);
        mma_rs_n32<0>(acc, q_frag[1], desc_k64(kaddr + 32u), 1u);
        wg_commit();
#pragma unroll
        for (int i = 0; i < 16; ++i) tail_s[i] = acc[i];
      } else {
        float acc[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = tail_s[i];
        mma_rs_n64<0>(acc, q_frag[0], desc_k64(kaddr), 1u);
        mma_rs_n64<0>(acc, q_frag[1], desc_k64(kaddr + 32u), 1u);
        wg_commit();
#pragma unroll
        for (int i = 0; i < 32; ++i) tail_s[i] = acc[i];
      }
      kv_cons.step(f64::NKV);
      if (nk_full > 0) { PV_full(); wg_wait<1>(); } else { wg_wait<0>(); }
      fence_regs(tail_s);
      float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
      for (int i = 0; i < TAIL_N / 8; ++i) {
        const int c0 = 8 * i + 2 * lm.sub;
        if (c0 < tail_k) { m0 = fmaxf(m0, tail_s[4 * i + 0]); m1 = fmaxf(m1, tail_s[4 * i + 2]); }
        if (c0 + 1 < tail_k) { m0 = fmaxf(m0, tail_s[4 * i + 1]); m1 = fmaxf(m1, tail_s[4 * i + 3]); }
      }
      m0 = quad_max(m0) * scl;
      m1 = quad_max(m1) * scl;
      const bool u0 = m0 > m[0] + kTau, u1 = m1 > m[1] + kTau;
      const float n0 = u0 ? m0 : m[0], n1 = u1 ? m1 : m[1];
      const float f0 = u0 ? ex2f(m[0] - n0) : 1.f, f1 = u1 ? ex2f(m[1] - n1) : 1.f;
      const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int i = 0; i < TAIL_N / 8; ++i) {
        const int c0 = 8 * i + 2 * lm.sub;
        const float p0 = (c0 < tail_k) ? ex2f(fmaf(tail_s[4 * i + 0], scl, nm0)) : 0.f;
        const float p1 = (c0 + 1 < tail_k) ? ex2f(fmaf(tail_s[4 * i + 1], scl, nm0)) : 0.f;
        const float p2 = (c0 < tail_k) ? ex2f(fmaf(tail_s[4 * i + 2], scl, nm1)) : 0.f;
        const float p3 = (c0 + 1 < tail_k) ? ex2f(fmaf(tail_s[4 * i + 3], scl, nm1)) : 0.f;
        tail_s[4 * i + 0] = p0; tail_s[4 * i + 1] = p1; tail_s[4 * i + 2] = p2; tail_s[4 * i + 3] = p3;
        s0 += p0 + p1; s1 += p2 + p3;
      }
      s0 = quad_sum(s0); s1 = quad_sum(s1);
      if (nk_full > 0) { wg_wait<0>(); fence_regs(o); release(); }
      if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[4 * i + 0] *= f0; o[4 * i + 1] *= f0;
          o[4 * i + 2] *= f1; o[4 * i + 3] *= f1;
        }
        l_r[0] = l_r[0] * f0 + s0; l_r[1] = l_r[1] * f1 + s1;
        m[0] = n0; m[1] = n1;
      } else {
        l_r[0] += s0; l_r[1] += s1;
      }
      constexpr int PV_STEPS = (TAIL_N + 15) / 16;
      uint32_t pt[PV_STEPS * 4];
#pragma unroll
      for (int i = 0; i < PV_STEPS * 4; ++i) pt[i] = 0u;
#pragma unroll
      for (int i = 0; i < TAIL_N / 8; ++i) {
        pt[2 * i + 0] = pack2(tail_s[4 * i + 0], tail_s[4 * i + 1]);
        pt[2 * i + 1] = pack2(tail_s[4 * i + 2], tail_s[4 * i + 3]);
      }
      wg_fence();
      const uint32_t vaddr = base_kv + static_cast<uint32_t>(((pv_slot * f64::R + lm.wg_slot) * f64::STG + f64::KVT) * 2);
#pragma unroll
      for (int kk = 0; kk < PV_STEPS; ++kk) {
        const uint32_t a[4] = {pt[4 * kk], pt[4 * kk + 1], pt[4 * kk + 2], pt[4 * kk + 3]};
        mma_rs_n32<1>(o, a, desc_mn64(vaddr + static_cast<uint32_t>(kk * 1024), f64::KVT * 2u), 1u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(o);
      release();
    } else {
      wg_fence();
      PV_full();
      wg_wait<0>();
      fence_regs(o);
      release();
    }
    const int n_row = grp * f64::R + lm.wg_slot;
    if (n_row >= N) continue;
    const float l0 = l_r[0], l1 = l_r[1];
    const int q0 = qtile * f64::BM + 16 * lm.warp_in_wg + lm.group;
    const bool v0 = (q0 < S), v1 = (q0 + 8 < S);
    if (v0) bad_flag |= !(l0 > 0.f) || !(l0 < 3.0e38f);
    if (v1) bad_flag |= !(l1 > 0.f) || !(l1 < 3.0e38f);
    const float inv0 = (v0 && l0 > 0.f) ? (1.f / l0) : 0.f;
    const float inv1 = (v1 && l1 > 0.f) ? (1.f / l1) : 0.f;
    if constexpr (SAVE_LSE) {
      if (LSE != nullptr && lm.sub == 0) {
        float* lp = LSE + (static_cast<size_t>(n_row) * H + head) * S + q0;
        if (v0) lp[0] = (m[0] > -INFINITY ? m[0] : 0.f) + __log2f(l0);
        if (v1) lp[8] = (m[1] > -INFINITY ? m[1] : 0.f) + __log2f(l1);
      }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (!(half ? v1 : v0)) continue;
      const float inv = half ? inv1 : inv0;
      uint32_t in[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        in[i] = pack2(o[4 * i + 2 * half] * inv, o[4 * i + 2 * half + 1] * inv);
      const size_t orow = static_cast<size_t>(n_row) * S + q0 + 8 * half;
      *reinterpret_cast<uint4*>(OUT + orow * (H * D) + head * D + 8 * lm.sub) = quad_transpose_m(in, lm.lane);
    }
  }
  if (bad_flag) atomicAdd(FLAGS, 1);
}

// ---------------------------------------------------------------------------
// 2b. KV-Resident Forward Core (L <= 208, R=2 rows/CTA, ZERO K/V TMA reloads!)
//     Holds Q, K, V [2][256][32] BF16 (96 KiB) + double-buffered bias sB (16 KiB)
//     + ctrl (2 KiB) = 114 KiB SMEM.
//     TAIL_N in {0, 8, 16, 64}: narrows qt=3 (8/16 rows at L=200/208) to compact
//     4-warp m16n8k16 with SMEM merge instead of a wasted 64-row WGMMA tile!
// ---------------------------------------------------------------------------
namespace kvres {
constexpr int BM = 64, BN = 64, R = 2, ROWS_MAX = 256, NB = 2;
constexpr int KVQ_ROW = ROWS_MAX * D * 2;  // 16 KiB per row
constexpr int BT = BM * BN;                // 4,096 BF16 = 8 KiB
constexpr int THREADS = 384;
constexpr int SMEM = 3 * R * KVQ_ROW + NB * BT * 2 + 2048;  // 114 KiB
static_assert(SMEM == 116736 && SMEM <= kMaxSmem, "kvres smem");
}  // namespace kvres

template <int TAIL_N, bool SAVE_LSE>
__global__ void __launch_bounds__(kvres::THREADS, 1) ta_flat_fwd_core_kvres(
    int L, int nk_full, int tail_k, int ntasks, float scl,
    const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap, const __grid_constant__ CUtensorMap bmap,
    const bf* __restrict__ BIAS_RAW,
    bf* __restrict__ OUT,
    float* __restrict__ LSE,
    int* __restrict__ FLAGS) {
  using namespace kvres;
  constexpr bool HAS_TAIL = (TAIL_N > 0);
  constexpr bool HAS_FRINGE_Q = (TAIL_N == 8 || TAIL_N == 16);
  const int nqt_tma = nk_full + (HAS_TAIL ? 1 : 0);
  const int qt_full = nk_full + ((TAIL_N == 64) ? 1 : 0);
  const int nk_total = nqt_tma;
  const int NG = (L + R - 1) / R;
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();
  const uint32_t sBase = sa(raw);
  const uint32_t sQ = sBase;
  const uint32_t sK = sQ + R * KVQ_ROW;
  const uint32_t sV = sK + R * KVQ_ROW;
  const uint32_t sB = sV + R * KVQ_ROW;
  const uint32_t sCtrl = sB + NB * BT * 2;
  const uint32_t bar_qkv = sCtrl;
  auto bfu = [&](int s) { return sCtrl + 8 + 8 * s; };
  auto bem = [&](int s) { return sCtrl + 8 + 8 * (NB + s); };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sCtrl - sBase));
    bar_init(bars + 0, 1);
    for (int k = 0; k < NB; ++k) { bar_init(bars + 1 + k, 1); bar_init(bars + 1 + NB + k, 8); }
    bar_init(bars + 5, 8);  // bar_qkv_e at sCtrl + 40
    bar_init_fence();
  }
  __syncthreads();
  auto decode = [&](int t, int& h, int& g) {
    h = t % NH; g = t / NH;
  };
  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap);
      int bs = 0, bph = 0, lt = 0;
      for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x), ++lt) {
        int h, g; decode(t, h, g);
        if (lt > 0) wait(sCtrl + 40, (lt & 1) ^ 1);
        expect_tx(bar_qkv, static_cast<uint32_t>(nqt_tma * R * 3 * 4096));
        for (int qt = 0; qt < nqt_tma; ++qt) {
          for (int r = 0; r < R; ++r) {
            const int n = min(g * R + r, L - 1);
            load_3d(&qmap, sQ + r * KVQ_ROW + qt * 4096, bar_qkv, h * D, qt * BM, n);
            load_3d(&kmap, sK + r * KVQ_ROW + qt * 4096, bar_qkv, h * D, qt * BM, n);
            load_3d(&vmap, sV + r * KVQ_ROW + qt * 4096, bar_qkv, h * D, qt * BM, n);
          }
        }
        for (int qt = 0; qt < qt_full; ++qt) {
          for (int j = 0; j < nk_total; ++j) {
            wait(bem(bs), bph ^ 1);
            expect_tx(bfu(bs), BT * 2);
            load_3d(&bmap, sB + bs * BT * 2, bfu(bs), j * BN, qt * BM, h);
            if (++bs == NB) { bs = 0; bph ^= 1; }
          }
        }
      }
    }
    return;
  }
  reg_alloc<232>();
  const int w = wg - 1, Tt = tid - 128 * wg, wi = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  const uint32_t sQw = sQ + w * KVQ_ROW, sKw = sK + w * KVQ_ROW, sVw = sV + w * KVQ_ROW;
  int bs = 0, bph = 0, bad = 0, lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x), ++lt) {
    int h, g; decode(t, h, g);
    const int n = min(g * R + w, L - 1);
    const bool valid_r = (g * R + w < L);
    wait(bar_qkv, lt & 1);

    for (int qt = 0; qt < qt_full; ++qt) {
      const int q0 = qt * BM;
      const uint32_t qlane = sQw + static_cast<uint32_t>(q0 * 64) + lrow * D * 2;
      uint32_t qa[2][4];
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        ldsm_x4(qlane + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), qa[ks]);
      fence_regs(qa[0]); fence_regs(qa[1]);
      float o[16], m[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f}, s[32];
      uint32_t p[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) o[i] = 0.f;

      auto G_full = [&](int j) __attribute__((always_inline)) {
        wait(bfu(bs), bph);
        const uint32_t btile = sB + bs * BT * 2 + lrow * 128;
        load_bias_sw128_tile(sB + static_cast<uint32_t>(bs * BT * 2 + lrow * 128),
                             lcol8, x7, false, s);
        fence_regs(s);
        __syncwarp();
        if (lane == 0) arrive(bem(bs));
        if (++bs == NB) { bs = 0; bph ^= 1; }
        wg_fence();
        const uint32_t ka = sKw + static_cast<uint32_t>(j * 4096);
        mma_rs_n64<0>(s, qa[0], desc_k64(ka), 1u);
        mma_rs_n64<0>(s, qa[1], desc_k64(ka + 32), 1u);
        wg_commit();
      };
      auto PV_full = [&](int j) __attribute__((always_inline)) {
        const uint32_t va = sVw + static_cast<uint32_t>(j * 4096);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
          mma_rs_n32<1>(o, a, desc_mn64(va + kk * 1024, 4096), 1u);
        }
        wg_commit();
      };
      auto X_step = [&](bool wait_pv) __attribute__((always_inline)) {
        float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          m0 = fmaxf(m0, fmaxf(s[4 * i + 0], s[4 * i + 1]));
          m1 = fmaxf(m1, fmaxf(s[4 * i + 2], s[4 * i + 3]));
        }
        m0 = quad_max(m0) * scl;
        m1 = quad_max(m1) * scl;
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
          s[4 * i + 0] = p0; s[4 * i + 1] = p1; s[4 * i + 2] = p2; s[4 * i + 3] = p3;
          s0 += p0 + p1; s1 += p2 + p3;
        }
        s0 = quad_sum(s0); s1 = quad_sum(s1);
        if (wait_pv) { wg_wait<0>(); fence_regs(o); }
        if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            o[4 * i + 0] *= f0; o[4 * i + 1] *= f0;
            o[4 * i + 2] *= f1; o[4 * i + 3] *= f1;
          }
          l_r[0] = l_r[0] * f0 + s0; l_r[1] = l_r[1] * f1 + s1;
          m[0] = n0; m[1] = n1;
        } else {
          l_r[0] += s0; l_r[1] += s1;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          p[2 * i + 0] = pack2(s[4 * i + 0], s[4 * i + 1]);
          p[2 * i + 1] = pack2(s[4 * i + 2], s[4 * i + 3]);
        }
      };

      if (nk_full > 0) {
        G_full(0);
        wg_wait<0>();
        fence_regs(s);
        X_step(false);
        for (int j = 1; j < nk_full; ++j) {
          G_full(j);
          PV_full(j - 1);
          wg_wait<1>();
          fence_regs(s);
          X_step(true);
        }
      }
      if constexpr (HAS_TAIL) {
        wait(bfu(bs), bph);
        const uint32_t btile = sB + bs * BT * 2 + lrow * 128;
        constexpr int NI2 = (TAIL_N + 15) / 16;
        float st[TAIL_N / 2];
#pragma unroll
        for (int i2 = 0; i2 < NI2; ++i2) {
          uint32_t r4[4];
          ldsm_x4(btile + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
          const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
          st[8 * i2 + 0] = a0.x; st[8 * i2 + 1] = a0.y; st[8 * i2 + 2] = a1.x; st[8 * i2 + 3] = a1.y;
          if constexpr (TAIL_N > 8) {
            st[8 * i2 + 4] = a2.x; st[8 * i2 + 5] = a2.y; st[8 * i2 + 6] = a3.x; st[8 * i2 + 7] = a3.y;
          }
        }
        fence_regs(st);
        __syncwarp();
        if (lane == 0) arrive(bem(bs));
        if (++bs == NB) { bs = 0; bph ^= 1; }
        wg_fence();
        const uint32_t ka = sKw + static_cast<uint32_t>(nk_full * 4096);
        if constexpr (TAIL_N == 8) {
          float t4d[4] = {st[0], st[1], st[2], st[3]};
          mma_rs_n8<0>(t4d, qa[0], desc_k64(ka), 1u);
          mma_rs_n8<0>(t4d, qa[1], desc_k64(ka + 32), 1u);
          wg_commit();
          for (int i = 0; i < 4; ++i) st[i] = t4d[i];
        } else if constexpr (TAIL_N == 16) {
          float t8d[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) t8d[i] = st[i];
          mma_rs_n16<0>(t8d, qa[0], desc_k64(ka), 1u);
          mma_rs_n16<0>(t8d, qa[1], desc_k64(ka + 32), 1u);
          wg_commit();
#pragma unroll
          for (int i = 0; i < 8; ++i) st[i] = t8d[i];
        } else {
          float t32d[32];
#pragma unroll
          for (int i = 0; i < 32; ++i) t32d[i] = st[i];
          mma_rs_n64<0>(t32d, qa[0], desc_k64(ka), 1u);
          mma_rs_n64<0>(t32d, qa[1], desc_k64(ka + 32), 1u);
          wg_commit();
#pragma unroll
          for (int i = 0; i < 32; ++i) st[i] = t32d[i];
        }
        if (nk_full > 0) { PV_full(nk_full - 1); wg_wait<1>(); } else { wg_wait<0>(); }
        fence_regs(st);
        float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
        for (int i = 0; i < TAIL_N / 8; ++i) {
          const int c0 = 8 * i + 2 * t4;
          if (c0 < tail_k) { m0 = fmaxf(m0, st[4 * i + 0]); m1 = fmaxf(m1, st[4 * i + 2]); }
          if (c0 + 1 < tail_k) { m0 = fmaxf(m0, st[4 * i + 1]); m1 = fmaxf(m1, st[4 * i + 3]); }
        }
        m0 = quad_max(m0) * scl; m1 = quad_max(m1) * scl;
        const bool u0 = m0 > m[0] + kTau, u1 = m1 > m[1] + kTau;
        const float n0 = u0 ? m0 : m[0], n1 = u1 ? m1 : m[1];
        const float f0 = u0 ? ex2f(m[0] - n0) : 1.f, f1 = u1 ? ex2f(m[1] - n1) : 1.f;
        const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int i = 0; i < TAIL_N / 8; ++i) {
          const int c0 = 8 * i + 2 * t4;
          const float p0 = (c0 < tail_k) ? ex2f(fmaf(st[4 * i + 0], scl, nm0)) : 0.f;
          const float p1 = (c0 + 1 < tail_k) ? ex2f(fmaf(st[4 * i + 1], scl, nm0)) : 0.f;
          const float p2 = (c0 < tail_k) ? ex2f(fmaf(st[4 * i + 2], scl, nm1)) : 0.f;
          const float p3 = (c0 + 1 < tail_k) ? ex2f(fmaf(st[4 * i + 3], scl, nm1)) : 0.f;
          st[4 * i + 0] = p0; st[4 * i + 1] = p1; st[4 * i + 2] = p2; st[4 * i + 3] = p3;
          s0 += p0 + p1; s1 += p2 + p3;
        }
        s0 = quad_sum(s0); s1 = quad_sum(s1);
        if (nk_full > 0) { wg_wait<0>(); fence_regs(o); }
        if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            o[4 * i + 0] *= f0; o[4 * i + 1] *= f0;
            o[4 * i + 2] *= f1; o[4 * i + 3] *= f1;
          }
          l_r[0] = l_r[0] * f0 + s0; l_r[1] = l_r[1] * f1 + s1;
          m[0] = n0; m[1] = n1;
        } else {
          l_r[0] += s0; l_r[1] += s1;
        }
        constexpr int PV_STEPS = (TAIL_N + 15) / 16;
        uint32_t pt[PV_STEPS * 4];
#pragma unroll
        for (int i = 0; i < PV_STEPS * 4; ++i) pt[i] = 0u;
#pragma unroll
        for (int i = 0; i < TAIL_N / 8; ++i) {
          pt[2 * i + 0] = pack2(st[4 * i + 0], st[4 * i + 1]);
          pt[2 * i + 1] = pack2(st[4 * i + 2], st[4 * i + 3]);
        }
        wg_fence();
        const uint32_t va = sVw + static_cast<uint32_t>(nk_full * 4096);
#pragma unroll
        for (int kk = 0; kk < PV_STEPS; ++kk) {
          const uint32_t a[4] = {pt[4 * kk], pt[4 * kk + 1], pt[4 * kk + 2], pt[4 * kk + 3]};
          mma_rs_n32<1>(o, a, desc_mn64(va + kk * 1024, 4096), 1u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(o);
      } else {
        wg_fence();
        PV_full(nk_full - 1);
        wg_wait<0>();
        fence_regs(o);
      }
      if (valid_r) {
        const int qr0 = q0 + 16 * wi + g8, qr1 = qr0 + 8;
        const bool v0 = (qr0 < L), v1 = (qr1 < L);
        if (v0) bad |= !(l_r[0] > 0.f) || !(l_r[0] < 3.0e38f);
        if (v1) bad |= !(l_r[1] > 0.f) || !(l_r[1] < 3.0e38f);
        const float inv0 = (v0 && l_r[0] > 0.f) ? (1.f / l_r[0]) : 0.f;
        const float inv1 = (v1 && l_r[1] > 0.f) ? (1.f / l_r[1]) : 0.f;
        if constexpr (SAVE_LSE) {
          if (t4 == 0) {
            float* lp = LSE + (static_cast<size_t>(n) * NH + h) * L + qr0;
            if (v0) lp[0] = (m[0] > -INFINITY ? m[0] : 0.f) + __log2f(l_r[0]);
            if (v1) lp[8] = (m[1] > -INFINITY ? m[1] : 0.f) + __log2f(l_r[1]);
          }
        }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? v1 : v0)) continue;
          const float inv = hf ? inv1 : inv0;
          uint32_t pk[4];
#pragma unroll
          for (int i = 0; i < 4; ++i)
            pk[i] = pack2(o[4 * i + 2 * hf] * inv, o[4 * i + 2 * hf + 1] * inv);
          const size_t orow = static_cast<size_t>(n) * L + (hf ? qr1 : qr0);
          *reinterpret_cast<uint4*>(OUT + orow * C + h * D + 8 * t4) = quad_transpose_m(pk, lane);
        }
      }
    }

    // Compact 4-warp split-K m16n8k16 fringe for qt=3 (8 or 16 rows at L=200/208)!
    if constexpr (HAS_FRINGE_Q) {
      if (valid_r) {
        const int q0 = nk_full * BM;  // 192
        const int qr0 = q0 + g8, qr1 = qr0 + 8;
        const int ks_start = wi * 64;
        const int ks_end = min(ks_start + 64, L);
        float oa[4][4];
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) oa[d8][0] = oa[d8][1] = oa[d8][2] = oa[d8][3] = 0.f;
        float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
        if (ks_start < L) {
          uint32_t qaf[2][4];
#pragma unroll
          for (int kb = 0; kb < 2; ++kb) {
            const int dc = 16 * kb + 2 * t4;
            auto lq = [&](int r, int c) -> uint32_t {
              if (r >= L) return 0u;
              return *reinterpret_cast<const uint32_t*>(raw + (sw64_off(sQw, r, c >> 3) + ((c & 7) * 2) - sBase));
            };
            qaf[kb][0] = lq(qr0, dc);     qaf[kb][1] = lq(qr1, dc);
            qaf[kb][2] = lq(qr0, dc + 8); qaf[kb][3] = lq(qr1, dc + 8);
          }
          const bf* b_h = BIAS_RAW + static_cast<long>(h) * L * L;
          for (int k0 = ks_start; k0 < ks_end; k0 += 8) {
            const int kc = k0 + 2 * t4;
            float sf[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            if (qr0 < L && kc < L) sf[0] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * L + kc));
            if (qr0 < L && kc + 1 < L) sf[1] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * L + kc + 1));
            if (qr1 < L && kc < L) sf[2] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * L + kc));
            if (qr1 < L && kc + 1 < L) sf[3] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * L + kc + 1));
            const int kk = k0 + g8;
            const bool kok = (kk < L);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
              const int dc = 16 * kb + 2 * t4;
              auto lk = [&](int c) -> uint32_t {
                if (!kok) return 0u;
                return *reinterpret_cast<const uint32_t*>(raw + (sw64_off(sKw, kk, c >> 3) + ((c & 7) * 2) - sBase));
              };
              uint32_t kf[2] = {lk(dc), lk(dc + 8)};
              mma_m16n8k16(sf, qaf[kb], kf);
            }
            float mx0 = quad_max(fmaxf((kc < L) ? sf[0] : -INFINITY, (kc + 1 < L) ? sf[1] : -INFINITY)) * scl;
            float mx1 = quad_max(fmaxf((kc < L) ? sf[2] : -INFINITY, (kc + 1 < L) ? sf[3] : -INFINITY)) * scl;
            const float n0 = fmaxf(m_r[0], mx0), n1 = fmaxf(m_r[1], mx1);
            const float a0 = (m_r[0] > -INFINITY) ? ex2f(m_r[0] - n0) : 0.f;
            const float a1 = (m_r[1] > -INFINITY) ? ex2f(m_r[1] - n1) : 0.f;
            const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
            const float p0 = (kc < L) ? ex2f(fmaf(sf[0], scl, nm0)) : 0.f;
            const float p1 = (kc + 1 < L) ? ex2f(fmaf(sf[1], scl, nm0)) : 0.f;
            const float p2 = (kc < L) ? ex2f(fmaf(sf[2], scl, nm1)) : 0.f;
            const float p3 = (kc + 1 < L) ? ex2f(fmaf(sf[3], scl, nm1)) : 0.f;
#pragma unroll
            for (int d8 = 0; d8 < 4; ++d8) {
              oa[d8][0] *= a0; oa[d8][1] *= a0;
              oa[d8][2] *= a1; oa[d8][3] *= a1;
            }
            l_r[0] = l_r[0] * a0 + quad_sum(p0 + p1);
            l_r[1] = l_r[1] * a1 + quad_sum(p2 + p3);
            m_r[0] = n0; m_r[1] = n1;
            uint32_t pa[4] = {pack2(p0, p1), pack2(p2, p3), 0u, 0u};
            const int vk0 = k0 + 2 * t4;
#pragma unroll
            for (int d8 = 0; d8 < 4; ++d8) {
              const int dc = d8 * 8 + g8;
              auto lv = [&](int r) -> uint16_t {
                if (r >= L) return 0u;
                return *reinterpret_cast<const uint16_t*>(raw + (sw64_off(sVw, r, dc >> 3) + ((dc & 7) * 2) - sBase));
              };
              uint32_t vf[2] = {static_cast<uint32_t>(lv(vk0)) | (static_cast<uint32_t>(lv(vk0 + 1)) << 16), 0u};
              mma_m16n8k16(oa[d8], pa, vf);
            }
          }
        }
        // Merge 4 warps' partials in SMEM (sB is already consumed by qt=0..2!)
        named_sync(1, 256);
        float* s_ml = reinterpret_cast<float*>(raw + (sCtrl - sBase) + 128 + w * 512);  // 2*64*4 = 512 B per WG!
        if (t4 == 0) {
          s_ml[wi * 16 + g8] = m_r[0];
          s_ml[wi * 16 + g8 + 8] = m_r[1];
          s_ml[64 + wi * 16 + g8] = l_r[0];
          s_ml[64 + wi * 16 + g8 + 8] = l_r[1];
        }
        float* s_of = reinterpret_cast<float*>(raw + (sB - sBase) + w * 8192);
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          s_of[(wi * 16 + g8) * 32 + d8 * 8 + 2 * t4 + 0] = oa[d8][0];
          s_of[(wi * 16 + g8) * 32 + d8 * 8 + 2 * t4 + 1] = oa[d8][1];
          s_of[(wi * 16 + g8 + 8) * 32 + d8 * 8 + 2 * t4 + 0] = oa[d8][2];
          s_of[(wi * 16 + g8 + 8) * 32 + d8 * 8 + 2 * t4 + 1] = oa[d8][3];
        }
        named_sync(3 + w, 128);
        if (wi == 0) {
          float mf[2], lf[2], of[4][4];
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int rl = g8 + 8 * hf;
            const int qr = q0 + rl;
            float mx = -INFINITY;
            for (int k = 0; k < 4; ++k) mx = fmaxf(mx, s_ml[k * 16 + rl]);
            float lt_ = 0.f;
            float al[4];
            for (int k = 0; k < 4; ++k) {
              const float mk = s_ml[k * 16 + rl];
              al[k] = (mk > -INFINITY && mx > -INFINITY) ? ex2f(mk - mx) : 0.f;
              lt_ += s_ml[64 + k * 16 + rl] * al[k];
            }
            mf[hf] = mx; lf[hf] = lt_;
            if (qr < L) bad |= !(lt_ > 0.f) || !(lt_ < 3.0e38f);
            const float inv = (qr < L && lt_ > 0.f) ? (1.f / lt_) : 0.f;
            uint32_t pk[4];
#pragma unroll
            for (int d8 = 0; d8 < 4; ++d8) {
              const int dc = d8 * 8 + 2 * t4;
              float v0 = 0.f, v1 = 0.f;
              for (int k = 0; k < 4; ++k) {
                v0 += s_of[(k * 16 + rl) * 32 + dc + 0] * al[k];
                v1 += s_of[(k * 16 + rl) * 32 + dc + 1] * al[k];
              }
              of[d8][hf] = v0 * inv; of[d8][hf + 2] = v1 * inv;
              pk[d8] = pack2(v0 * inv, v1 * inv);
            }
            if (qr < L) {
              *reinterpret_cast<uint4*>(OUT + (static_cast<size_t>(n) * L + qr) * C + h * D + 8 * t4) =
                  quad_transpose_m(pk, lane);
              if constexpr (SAVE_LSE) {
                if (t4 == 0)
                  LSE[(static_cast<size_t>(n) * NH + h) * L + qr] = (mx > -INFINITY ? mx : 0.f) + __log2f(lt_);
              }
            }
          }
          (void)mf; (void)lf; (void)of;
        }
      } else {
        named_sync(1, 256);
      }
      named_sync(1, 256);
    }
    // Wait until both WGs finish reading sQ/sK/sV (and sB) before releasing bar_qkv_e to wg=0!
    __syncwarp();
    if (lane == 0) arrive(sCtrl + 40);
  }
  if (bad) atomicAdd(FLAGS, 1);
}

// ---------------------------------------------------------------------------
// 2c. Compact q-fringe Forward Core for qt = nk_full (8 or 16 rows at L=200/208)
//     Run right after ta_flat_fwd_core_wgmma64 (qt = 0..nk_full-1) so qt=3 never
//     wastes 87.5% of a full BM=64 WGMMA tile!
//     1 CTA / (i, h), 4 warps split keys [0..64), [64..128), [128..192), [192..L).
// ---------------------------------------------------------------------------
#ifdef TC2_W41A_EXPERIMENTAL
__global__ void __launch_bounds__(128) ta_flat_fwd_core_qfringe(
    int L, int q0, float scl,
    const bf* __restrict__ Q_RAW,
    const bf* __restrict__ K_RAW,
    const bf* __restrict__ V_RAW,
    const bf* __restrict__ BIAS_RAW,
    bf* __restrict__ OUT,
    float* __restrict__ LSE,
    int* __restrict__ FLAGS) {
  __shared__ float s_ml[2 * 64];         // [2][4][16] = 512 B
  __shared__ float s_of[4 * 16 * 32];    // 8 KiB
  const int ntasks = L * NH;
  const int tid = threadIdx.x, wi = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int qr0 = q0 + g8, qr1 = qr0 + 8;
  const int ks_start = wi * 64;
  const int ks_end = min(ks_start + 64, L);
  int bad = 0;

  for (int task = blockIdx.x; task < ntasks; task += static_cast<int>(gridDim.x)) {
    const int h = task / L;
    const int n = task - h * L;
    const bf* q_n = Q_RAW + static_cast<long>(n) * L * C + h * D;
    const bf* k_n = K_RAW + static_cast<long>(n) * L * C + h * D;
    const bf* v_n = V_RAW + static_cast<long>(n) * L * C + h * D;
    const bf* b_h = BIAS_RAW + static_cast<long>(h) * L * L;
    float oa[4][4];
#pragma unroll
    for (int d8 = 0; d8 < 4; ++d8) oa[d8][0] = oa[d8][1] = oa[d8][2] = oa[d8][3] = 0.f;
    float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
    if (ks_start < L) {
      uint32_t qaf[2][4];
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const int dc = 16 * kb + 2 * t4;
        qaf[kb][0] = (qr0 < L) ? __ldg(reinterpret_cast<const uint32_t*>(q_n + static_cast<long>(qr0) * C + dc)) : 0u;
        qaf[kb][1] = (qr1 < L) ? __ldg(reinterpret_cast<const uint32_t*>(q_n + static_cast<long>(qr1) * C + dc)) : 0u;
        qaf[kb][2] = (qr0 < L) ? __ldg(reinterpret_cast<const uint32_t*>(q_n + static_cast<long>(qr0) * C + dc + 8)) : 0u;
        qaf[kb][3] = (qr1 < L) ? __ldg(reinterpret_cast<const uint32_t*>(q_n + static_cast<long>(qr1) * C + dc + 8)) : 0u;
      }
      for (int k0 = ks_start; k0 < ks_end; k0 += 8) {
        const int kc = k0 + 2 * t4;
        float sf[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (qr0 < L && kc < L) {
          const bf* bp0 = b_h + static_cast<long>(qr0) * L + kc;
          if (kc + 1 < L) {
            const float2 bv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(bp0)));
            sf[0] = bv.x; sf[1] = bv.y;
          } else {
            sf[0] = __bfloat162float(__ldg(bp0));
          }
        }
        if (qr1 < L && kc < L) {
          const bf* bp1 = b_h + static_cast<long>(qr1) * L + kc;
          if (kc + 1 < L) {
            const float2 bv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(bp1)));
            sf[2] = bv.x; sf[3] = bv.y;
          } else {
            sf[2] = __bfloat162float(__ldg(bp1));
          }
        }
        const int kk = k0 + g8;
        const bool kok = (kk < L);
        const bf* kp = k_n + static_cast<long>(kk) * C;
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          const int dc = 16 * kb + 2 * t4;
          uint32_t kf[2] = {
              kok ? __ldg(reinterpret_cast<const uint32_t*>(kp + dc)) : 0u,
              kok ? __ldg(reinterpret_cast<const uint32_t*>(kp + dc + 8)) : 0u};
          mma_m16n8k16(sf, qaf[kb], kf);
        }
        float mx0 = quad_max(fmaxf((kc < L) ? sf[0] : -INFINITY, (kc + 1 < L) ? sf[1] : -INFINITY)) * scl;
        float mx1 = quad_max(fmaxf((kc < L) ? sf[2] : -INFINITY, (kc + 1 < L) ? sf[3] : -INFINITY)) * scl;
        const float n0 = fmaxf(m_r[0], mx0), n1 = fmaxf(m_r[1], mx1);
        const float a0 = (m_r[0] > -INFINITY) ? ex2f(m_r[0] - n0) : 0.f;
        const float a1 = (m_r[1] > -INFINITY) ? ex2f(m_r[1] - n1) : 0.f;
        const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
        const float p0 = (kc < L) ? ex2f(fmaf(sf[0], scl, nm0)) : 0.f;
        const float p1 = (kc + 1 < L) ? ex2f(fmaf(sf[1], scl, nm0)) : 0.f;
        const float p2 = (kc < L) ? ex2f(fmaf(sf[2], scl, nm1)) : 0.f;
        const float p3 = (kc + 1 < L) ? ex2f(fmaf(sf[3], scl, nm1)) : 0.f;
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          oa[d8][0] *= a0; oa[d8][1] *= a0;
          oa[d8][2] *= a1; oa[d8][3] *= a1;
        }
        l_r[0] = l_r[0] * a0 + quad_sum(p0 + p1);
        l_r[1] = l_r[1] * a1 + quad_sum(p2 + p3);
        m_r[0] = n0; m_r[1] = n1;
        uint32_t pa[4] = {pack2(p0, p1), pack2(p2, p3), 0u, 0u};
        const int vk0 = k0 + 2 * t4;
        const uint16_t* vp0 = reinterpret_cast<const uint16_t*>(v_n + static_cast<long>(vk0) * C);
        const uint16_t* vp1 = reinterpret_cast<const uint16_t*>(v_n + static_cast<long>(vk0 + 1) * C);
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          const int dc = d8 * 8 + g8;
          const uint16_t lo = (vk0 < L) ? __ldg(vp0 + dc) : 0u;
          const uint16_t hi = (vk0 + 1 < L) ? __ldg(vp1 + dc) : 0u;
          uint32_t vf[2] = {static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16), 0u};
          mma_m16n8k16(oa[d8], pa, vf);
        }
      }
    }
    if (t4 == 0) {
      s_ml[wi * 16 + g8] = m_r[0];
      s_ml[wi * 16 + g8 + 8] = m_r[1];
      s_ml[64 + wi * 16 + g8] = l_r[0];
      s_ml[64 + wi * 16 + g8 + 8] = l_r[1];
    }
#pragma unroll
    for (int d8 = 0; d8 < 4; ++d8) {
      s_of[(wi * 16 + g8) * 32 + d8 * 8 + 2 * t4 + 0] = oa[d8][0];
      s_of[(wi * 16 + g8) * 32 + d8 * 8 + 2 * t4 + 1] = oa[d8][1];
      s_of[(wi * 16 + g8 + 8) * 32 + d8 * 8 + 2 * t4 + 0] = oa[d8][2];
      s_of[(wi * 16 + g8 + 8) * 32 + d8 * 8 + 2 * t4 + 1] = oa[d8][3];
    }
    __syncthreads();
    if (wi == 0) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int rl = g8 + 8 * hf;
        const int qr = q0 + rl;
        if (qr >= L) continue;
        float mx = -INFINITY;
#pragma unroll
        for (int k = 0; k < 4; ++k) mx = fmaxf(mx, s_ml[k * 16 + rl]);
        float lt_ = 0.f, al[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float mk = s_ml[k * 16 + rl];
          al[k] = (mk > -INFINITY && mx > -INFINITY) ? ex2f(mk - mx) : 0.f;
          lt_ += s_ml[64 + k * 16 + rl] * al[k];
        }
        bad |= !(lt_ > 0.f) || !(lt_ < 3.0e38f);
        const float inv = (lt_ > 0.f) ? (1.f / lt_) : 0.f;
        uint32_t pk[4];
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          const int dc = d8 * 8 + 2 * t4;
          float v0 = 0.f, v1 = 0.f;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            v0 += s_of[(k * 16 + rl) * 32 + dc + 0] * al[k];
            v1 += s_of[(k * 16 + rl) * 32 + dc + 1] * al[k];
          }
          pk[d8] = pack2(v0 * inv, v1 * inv);
        }
        *reinterpret_cast<uint4*>(OUT + (static_cast<size_t>(n) * L + qr) * C + h * D + 8 * t4) =
            quad_transpose_m(pk, lane);
        if (LSE != nullptr && t4 == 0)
          LSE[(static_cast<size_t>(n) * NH + h) * L + qr] = (mx > -INFINITY ? mx : 0.f) + __log2f(lt_);
      }
    }
    __syncthreads();
  }
  if (bad) atomicAdd(FLAGS, 1);
}
#endif  // TC2_W41A_EXPERIMENTAL

// Flattened L^2 Tail (625 chunks at L=200!) with optional epilogue bias_out_opt.
namespace flat_tl {
constexpr int BM = 128, NX = 2, XT = BM * C, THREADS = 384;
constexpr int SMEM = (C * C + NX * 3 * XT) * 2 + 256;
static_assert(SMEM <= kMaxSmem, "flat_tl smem");
}  // namespace flat_tl

template <bool ADD_RES, bool HAS_DROP, bool EMIT_BIAS>
__global__ void __launch_bounds__(flat_tl::THREADS, 1) ta_flat_tail_wgmma(
    int L, int T, int nchunks, int ntiles, int tr, float eps_next, float inv_scale, int bias_out_tr,
    const float* __restrict__ BO, const float* __restrict__ GB,
    const uint8_t* __restrict__ KEEP_U8, const float* __restrict__ KR_PTR,
    const bf* __restrict__ X_RAW, bf* __restrict__ Y_RAW,
    const __grid_constant__ CUtensorMap tma_g, const __grid_constant__ CUtensorMap tma_o,
    const __grid_constant__ CUtensorMap tma_x, const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_y,
    const uint8_t* __restrict__ MASK,
    const int* __restrict__ ANY_LIVE,
    const float* __restrict__ LNW_NEXT,
    const float* __restrict__ LNB_NEXT,
    const bf* __restrict__ WB16_NEXT,
    bf* __restrict__ BIAS_OUT) {
  (void)X_RAW;
  (void)Y_RAW;
  extern __shared__ __align__(1024) unsigned char arena[];
  if ((sa(arena) & 1023u) != 0u) __trap();
  const uint32_t base_w = sa(arena);
  const uint32_t base_x = base_w + static_cast<uint32_t>(C * C * 2);
  const uint32_t base_bar = base_x + static_cast<uint32_t>(flat_tl::NX * 3 * flat_tl::XT * 2);
  const uint32_t bar_w_ready = base_bar;
  auto bar_x_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + s); };
  auto bar_x_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + flat_tl::NX + s); };

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_w));
    bar_init(bar_arr, 1u);
    for (int s = 0; s < flat_tl::NX; ++s) {
      bar_init(bar_arr + 1 + s, 1u);
      bar_init(bar_arr + 1 + flat_tl::NX + s, 8u);
    }
    bar_init_fence();
  }
  __syncthreads();

  const int cpr = (L + 63) >> 6;
  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_g);
      prefetch_map(&tma_o);
      prefetch_map(&tma_w);
      prefetch_map(&tma_y);
      if (ADD_RES) prefetch_map(&tma_x);
      expect_tx(bar_w_ready, static_cast<uint32_t>(C * C * 2));
      for (int kh = 0; kh < 2; ++kh) {
        load_2d(&tma_w, base_w + static_cast<uint32_t>(kh * C * 128), bar_w_ready, kh * 64, 0);
      }
      RingCursor prod{0, 0};
      const int load_x = ADD_RES ? 1 : 0;
      for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
        wait(bar_x_free(prod.slot), static_cast<uint32_t>(prod.phase ^ 1));
        expect_tx(bar_x_full(prod.slot), static_cast<uint32_t>((2 + load_x) * flat_tl::XT * 2));
        for (int half = 0; half < 2; ++half) {
          const FlatChunk fc = decode_flat_chunk(tile_idx * 2 + half, nchunks, cpr, L, tr);
          for (int kh = 0; kh < 2; ++kh) {
            const uint32_t base_half = static_cast<uint32_t>(kh * flat_tl::BM * 64 + half * 64 * 64);
            const uint32_t dst_g = base_x + static_cast<uint32_t>(((prod.slot * 3 + 0) * flat_tl::XT + base_half) * 2);
            const uint32_t dst_o = base_x + static_cast<uint32_t>(((prod.slot * 3 + 1) * flat_tl::XT + base_half) * 2);
            if (tr != 0) {
              load_3d_ef(&tma_g, dst_g, bar_x_full(prod.slot), kh * 64, fc.col_j0, fc.row_i0);
              load_3d_ef(&tma_o, dst_o, bar_x_full(prod.slot), kh * 64, fc.col_j0, fc.row_i0);
              if (load_x != 0) {
                const uint32_t dst_x = base_x + static_cast<uint32_t>(((prod.slot * 3 + 2) * flat_tl::XT + base_half) * 2);
                load_4d_ef(&tma_x, dst_x, bar_x_full(prod.slot), kh * 64, fc.col_j0, fc.row_i0, 0);
              }
            } else {
              load_2d_ef(&tma_g, dst_g, bar_x_full(prod.slot), kh * 64, fc.flat_row0);
              load_2d_ef(&tma_o, dst_o, bar_x_full(prod.slot), kh * 64, fc.flat_row0);
              if (load_x != 0) {
                const uint32_t dst_x = base_x + static_cast<uint32_t>(((prod.slot * 3 + 2) * flat_tl::XT + base_half) * 2);
                load_2d_ef(&tma_x, dst_x, bar_x_full(prod.slot), kh * 64, fc.flat_row0);
              }
            }
          }
        }
        prod.step(flat_tl::NX);
      }
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, true);
  const float inv_keep = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  const int all_dead = (ANY_LIVE != nullptr && *ANY_LIVE == 0);
  wait(bar_w_ready, 0u);
  RingCursor cons{0, 0};
  int prev_slot = -1;
  bool prev_pending = false;

  for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
    const FlatChunk fc = decode_flat_chunk(tile_idx * 2 + lm.wg_slot, nchunks, cpr, L, tr);
    const int loc0 = lm.warp_in_wg * 16 + lm.group;
    int ic0, jc0, ic1, jc1;
    bool inb0, inb1;
    flat_pair_coord(fc, loc0, L, T, tr, ic0, jc0, inb0);
    flat_pair_coord(fc, loc0 + 8, L, T, tr, ic1, jc1, inb1);
    wait(bar_x_full(cons.slot), static_cast<uint32_t>(cons.phase));
    const uint32_t stage_g = base_x + static_cast<uint32_t>(cons.slot * 3 * flat_tl::XT * 2);
    const uint32_t stage_o = stage_g + static_cast<uint32_t>(flat_tl::XT * 2);
    const uint32_t stage_x = stage_o + static_cast<uint32_t>(flat_tl::XT * 2);

    uint32_t gated_frag[8][4];
    uint32_t res_frag[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t g_raw[4];
      uint32_t o_raw[4];
      const int col16 = kb * 2 + lm.m_col8;
      ldsm_x4(swz_tile128_addr(stage_g, flat_tl::BM, lm.m_row, col16), g_raw);
      ldsm_x4(swz_tile128_addr(stage_o, flat_tl::BM, lm.m_row, col16), o_raw);
#pragma unroll
      for (int elem = 0; elem < 4; ++elem) {
        float2 gv = bf2f(g_raw[elem]);
        const float2 ov = bf2f(o_raw[elem]);
        if (GB != nullptr) {
          const int ch = kb * 16 + (elem >> 1) * 8 + lm.sub * 2;
          const float2 gb_val = __ldg(reinterpret_cast<const float2*>(GB + ch));
          gv.x += gb_val.x;
          gv.y += gb_val.y;
        }
        gated_frag[kb][elem] = pack2(sigmoid_t(gv.x) * ov.x, sigmoid_t(gv.y) * ov.y);
      }
    }
    float proj[64];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const uint32_t w_off = static_cast<uint32_t>((kb >> 2) * C * 128 + (kb & 3) * 32);
      mma_rs_n128<0>(proj, gated_frag[kb], desc_k128(base_w + w_off), kb ? 1u : 0u);
    }
    wg_commit();
    if constexpr (ADD_RES) {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        ldsm_x4(swz_tile128_addr(stage_x, flat_tl::BM, lm.m_row, kb * 2 + lm.m_col8), res_frag[kb]);
      }
    }
    uint32_t keep_vec0[8], keep_vec1[8];
    const bool live0 = fc.valid && inb0 && ((MASK == nullptr) || (__ldg(MASK + ic0) != 0 && __ldg(MASK + jc0) != 0));
    const bool live1 = fc.valid && inb1 && ((MASK == nullptr) || (__ldg(MASK + ic1) != 0 && __ldg(MASK + jc1) != 0));
    if constexpr (HAS_DROP) {
      prefetch_keep_row_u32x8(keep_vec0, KEEP_U8 + jc0 * C, lm.sub, live0);
      prefetch_keep_row_u32x8(keep_vec1, KEEP_U8 + jc1 * C, lm.sub, live1);
    }
    wg_wait<0>();
    fence_regs(proj);
    // Complete prior stage TMA store (overlapped with current ldsm + WGMMA).
    if (prev_slot >= 0) {
      if (prev_pending && lm.wg_tid == 0) bulk_wait_read<0>();
      named_sync(3 + lm.wg_slot, 128);
      if (lm.lane == 0) arrive(bar_x_free(prev_slot));
    }
#pragma unroll
    for (int seg = 0; seg < 16; ++seg) {
      const int col = seg * 8 + lm.sub * 2;
      const float2 bo_val = (BO != nullptr)
                                ? __ldg(reinterpret_cast<const float2*>(BO + col))
                                : make_float2(0.f, 0.f);
      uint16_t k2_0 = 0u, k2_1 = 0u;
      if constexpr (HAS_DROP) {
        k2_0 = extract_keep_u16_shfl(keep_vec0, seg, lm.lane);
        k2_1 = extract_keep_u16_shfl(keep_vec1, seg, lm.lane);
      }
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        if (!((rh != 0) ? live1 : live0)) {
          proj[seg * 4 + rh * 2 + 0] = 0.f;
          proj[seg * 4 + rh * 2 + 1] = 0.f;
          continue;
        }
        float v0 = proj[seg * 4 + rh * 2 + 0] + bo_val.x;
        float v1 = proj[seg * 4 + rh * 2 + 1] + bo_val.y;
        if constexpr (HAS_DROP) {
          const uint16_t keep2 = (rh != 0) ? k2_1 : k2_0;
          v0 = apply_drop_f32(bf16_rn(v0), static_cast<uint8_t>(keep2 & 0xffu), inv_keep);
          v1 = apply_drop_f32(bf16_rn(v1), static_cast<uint8_t>(keep2 >> 8), inv_keep);
        } else if constexpr (ADD_RES) {
          v0 = bf16_rn(v0);
          v1 = bf16_rn(v1);
        }
        if constexpr (ADD_RES) {
          const float2 rv = bf2f(res_frag[seg >> 1][(seg & 1) * 2 + rh]);
          v0 += rv.x;
          v1 += rv.y;
        }
        proj[seg * 4 + rh * 2 + 0] = v0;
        proj[seg * 4 + rh * 2 + 1] = v1;
      }
    }
    emit_bf16_tile_128(stage_g, flat_tl::BM, lm, proj);
    fence_proxy_async();
    named_sync(3 + lm.wg_slot, 128);
    prev_pending = false;
    if (fc.valid) {
      if (lm.wg_tid == 0) {
        for (int kh = 0; kh < 2; ++kh) {
          const uint32_t src = stage_g + static_cast<uint32_t>(kh * flat_tl::BM * 128 + lm.wg_slot * 64 * 128);
          if (tr != 0) store_4d(&tma_y, src, kh * 64, fc.col_j0, fc.row_i0, 0);
          else store_2d(&tma_y, src, kh * 64, fc.flat_row0);
        }
        bulk_commit();
        prev_pending = true;
      }
      if constexpr (EMIT_BIAS) {
        for (int rloc = lm.warp_in_wg; rloc < 64; rloc += 4) {
          const bool wraps = (rloc >= fc.wrap_split);
          const int ic = fc.row_i0 + (wraps ? 1 : 0);
          const int jc = wraps ? (rloc - fc.wrap_split) : (fc.col_j0 + rloc);
          if (tr != 0 ? (jc < L) : (fc.flat_row0 + rloc < T)) {
            const uint32_t s_lo_r = stage_g + static_cast<uint32_t>(64 * lm.wg_slot * 128);
            const uint32_t s_hi_r = s_lo_r + static_cast<uint32_t>(flat_tl::BM * 128);
            const int eff_tr = tr ^ bias_out_tr;
            const int bq = eff_tr ? jc : ic;
            const int bk = eff_tr ? ic : jc;
            const bool keep_k = (MASK == nullptr) || (__ldg(MASK + bk) != 0) || (bk == 0 && all_dead);
            const bool rl_m = (MASK == nullptr) || (__ldg(MASK + ic) != 0 && __ldg(MASK + jc) != 0);
            if (!rl_m) {
              if (lm.lane == 0) {
                const bf bv = __float2bfloat16_rn(keep_k ? 0.f : -INFINITY);
#pragma unroll
                for (int h = 0; h < NH; ++h) BIAS_OUT[(static_cast<long>(h) * L + bq) * L + bk] = bv;
              }
            } else {
              const int col = lm.lane * 4;
              const uint32_t addr = sw128_off((col < 64) ? s_lo_r : s_hi_r, rloc, (col & 63) >> 3) +
                                    static_cast<uint32_t>((col & 7) * 2);
              const float2 a0 = bf2f(*reinterpret_cast<const uint32_t*>(arena + (addr - base_w)));
              const float2 a1 = bf2f(*reinterpret_cast<const uint32_t*>(arena + (addr + 4u - base_w)));
              float sum_x = (a0.x + a0.y) + (a1.x + a1.y);
#pragma unroll
              for (int off = 16; off > 0; off >>= 1) sum_x += __shfl_xor_sync(0xffffffffu, sum_x, off);
              const float mu = sum_x * (1.f / C);
              float var_acc = (a0.x - mu) * (a0.x - mu) + (a0.y - mu) * (a0.y - mu) +
                              (a1.x - mu) * (a1.x - mu) + (a1.y - mu) * (a1.y - mu);
#pragma unroll
              for (int off = 16; off > 0; off >>= 1) var_acc += __shfl_xor_sync(0xffffffffu, var_acc, off);
              const float rstd = rsqrtf(var_acc * (1.f / C) + eps_next);
              const float2 gm0 = __ldg(reinterpret_cast<const float2*>(LNW_NEXT + col));
              const float2 gm1 = __ldg(reinterpret_cast<const float2*>(LNW_NEXT + col + 2));
              const float2 bt0 = __ldg(reinterpret_cast<const float2*>(LNB_NEXT + col));
              const float2 bt1 = __ldg(reinterpret_cast<const float2*>(LNB_NEXT + col + 2));
              const float y0 = bf16_rn(fmaf((a0.x - mu) * rstd, gm0.x, bt0.x));
              const float y1 = bf16_rn(fmaf((a0.y - mu) * rstd, gm0.y, bt0.y));
              const float y2 = bf16_rn(fmaf((a1.x - mu) * rstd, gm1.x, bt1.x));
              const float y3 = bf16_rn(fmaf((a1.y - mu) * rstd, gm1.y, bt1.y));
#pragma unroll
              for (int h = 0; h < NH; ++h) {
                const float2 w0 = bf2f(__ldg(reinterpret_cast<const uint32_t*>(WB16_NEXT + h * C + col)));
                const float2 w1 = bf2f(__ldg(reinterpret_cast<const uint32_t*>(WB16_NEXT + h * C + col + 2)));
                float dot = fmaf(y0, w0.x, fmaf(y1, w0.y, fmaf(y2, w1.x, y3 * w1.y)));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                if (lm.lane == 0) {
                  BIAS_OUT[(static_cast<long>(h) * L + bq) * L + bk] =
                      __float2bfloat16_rn(keep_k ? (dot * inv_scale) : -INFINITY);
                }
              }
            }
          }
        }
      }
    }
    prev_slot = cons.slot;
    cons.step(flat_tl::NX);
  }
  if (prev_slot >= 0) {
    if (prev_pending && lm.wg_tid == 0) bulk_wait_read<0>();
    named_sync(3 + lm.wg_slot, 128);
    if (lm.lane == 0) arrive(bar_x_free(prev_slot));
  }
}

// Flattened L^2 Gate Backward (625 chunks at L=200!)
namespace flat_gb {
constexpr int BM = 128, NX = 2, XT = BM * C, THREADS = 384;
constexpr int SMEM = (C * C + NX * 3 * XT) * 2 + 256;
static_assert(SMEM <= kMaxSmem, "flat_gb smem");
}  // namespace flat_gb

template <bool ADD_RES, bool HAS_DROP, bool ADD_DZ = false>
__global__ void __launch_bounds__(flat_gb::THREADS, 1) ta_flat_gate_bwd_wgmma(
    int L, int T, int nchunks, int ntiles, int tr,
    const __grid_constant__ CUtensorMap tma_dy, const __grid_constant__ CUtensorMap tma_g,
    const __grid_constant__ CUtensorMap tma_o, const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_do, const __grid_constant__ CUtensorMap tma_dg,
    const __grid_constant__ CUtensorMap tma_seed,
    const bf* __restrict__ DY_RAW, bf* __restrict__ SEED_RAW,
    float* __restrict__ DELTA,
    const float* __restrict__ GB,
    const uint8_t* __restrict__ MASK,
    const uint8_t* __restrict__ KEEP_U8, const float* __restrict__ KR_PTR) {
  (void)DY_RAW;
  (void)SEED_RAW;
  extern __shared__ __align__(1024) unsigned char arena[];
  if ((sa(arena) & 1023u) != 0u) __trap();
  const uint32_t base_w = sa(arena);
  const uint32_t base_x = base_w + static_cast<uint32_t>(C * C * 2);
  const uint32_t base_bar = base_x + static_cast<uint32_t>(flat_gb::NX * 3 * flat_gb::XT * 2);
  const uint32_t bar_w_ready = base_bar;
  auto bar_x_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + s); };
  auto bar_x_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + flat_gb::NX + s); };

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_w));
    bar_init(bar_arr, 1u);
    for (int s = 0; s < flat_gb::NX; ++s) {
      bar_init(bar_arr + 1 + s, 1u);
      bar_init(bar_arr + 1 + flat_gb::NX + s, 8u);
    }
    bar_init_fence();
  }
  __syncthreads();

  const int cpr = (L + 63) >> 6;
  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_g);
      prefetch_map(&tma_o);
      prefetch_map(&tma_w);
      prefetch_map(&tma_dy);
      expect_tx(bar_w_ready, static_cast<uint32_t>(C * C * 2));
      for (int kh = 0; kh < 2; ++kh) {
        load_2d(&tma_w, base_w + static_cast<uint32_t>(kh * C * 128), bar_w_ready, kh * 64, 0);
      }
      RingCursor prod{0, 0};
      for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
        wait(bar_x_free(prod.slot), static_cast<uint32_t>(prod.phase ^ 1));
        expect_tx(bar_x_full(prod.slot), static_cast<uint32_t>(3 * flat_gb::XT * 2));
        for (int half = 0; half < 2; ++half) {
          const FlatChunk fc = decode_flat_chunk(tile_idx * 2 + half, nchunks, cpr, L, tr);
          for (int kh = 0; kh < 2; ++kh) {
            const uint32_t base_half = static_cast<uint32_t>(kh * flat_gb::BM * 64 + half * 64 * 64);
            const uint32_t dst_y = base_x + static_cast<uint32_t>(((prod.slot * 3 + 0) * flat_gb::XT + base_half) * 2);
            const uint32_t dst_g = base_x + static_cast<uint32_t>(((prod.slot * 3 + 1) * flat_gb::XT + base_half) * 2);
            const uint32_t dst_o = base_x + static_cast<uint32_t>(((prod.slot * 3 + 2) * flat_gb::XT + base_half) * 2);
            if (tr != 0) {
              load_4d_ef(&tma_dy, dst_y, bar_x_full(prod.slot), kh * 64, fc.col_j0, fc.row_i0, 0);
              load_3d_ef(&tma_g, dst_g, bar_x_full(prod.slot), kh * 64, fc.col_j0, fc.row_i0);
              load_3d_ef(&tma_o, dst_o, bar_x_full(prod.slot), kh * 64, fc.col_j0, fc.row_i0);
            } else {
              load_2d_ef(&tma_dy, dst_y, bar_x_full(prod.slot), kh * 64, fc.flat_row0);
              load_2d_ef(&tma_g, dst_g, bar_x_full(prod.slot), kh * 64, fc.flat_row0);
              load_2d_ef(&tma_o, dst_o, bar_x_full(prod.slot), kh * 64, fc.flat_row0);
            }
          }
        }
        prod.step(flat_gb::NX);
      }
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, true);
  const float inv_keep = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  wait(bar_w_ready, 0u);
  RingCursor cons{0, 0};
  int prev_slot = -1;
  bool prev_pending = false;

  for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
    const FlatChunk fc = decode_flat_chunk(tile_idx * 2 + lm.wg_slot, nchunks, cpr, L, tr);
    const int loc0 = lm.warp_in_wg * 16 + lm.group;
    int ic0, jc0, ic1, jc1;
    bool inb0, inb1;
    flat_pair_coord(fc, loc0, L, T, tr, ic0, jc0, inb0);
    flat_pair_coord(fc, loc0 + 8, L, T, tr, ic1, jc1, inb1);
    wait(bar_x_full(cons.slot), static_cast<uint32_t>(cons.phase));
    const uint32_t stage_y = base_x + static_cast<uint32_t>(cons.slot * 3 * flat_gb::XT * 2);
    const uint32_t stage_g = stage_y + static_cast<uint32_t>(flat_gb::XT * 2);
    const uint32_t stage_o = stage_g + static_cast<uint32_t>(flat_gb::XT * 2);
    const bool live0 = fc.valid && inb0 && ((MASK == nullptr) || (__ldg(MASK + ic0) != 0 && __ldg(MASK + jc0) != 0));
    const bool live1 = fc.valid && inb1 && ((MASK == nullptr) || (__ldg(MASK + ic1) != 0 && __ldg(MASK + jc1) != 0));

    uint32_t dy_frag[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const uint32_t y_addr = swz_tile128_addr(stage_y, flat_gb::BM, lm.m_row, kb * 2 + lm.m_col8);
      ldsm_x4(y_addr, dy_frag[kb]);
#pragma unroll
      for (int elem = 0; elem < 4; ++elem) {
        if (!(((elem & 1) != 0) ? live1 : live0)) dy_frag[kb][elem] = 0u;
      }
      if constexpr (ADD_RES) {
        stsm_x4(y_addr, dy_frag[kb][0], dy_frag[kb][1], dy_frag[kb][2], dy_frag[kb][3]);
      }
    }
    bool seed_pending = false;
    if constexpr (ADD_RES) {
      fence_proxy_async();
      named_sync(3 + lm.wg_slot, 128);
      if (fc.valid && lm.wg_tid == 0) {
        for (int kh = 0; kh < 2; ++kh) {
          const uint32_t src = stage_y + static_cast<uint32_t>(kh * flat_gb::BM * 128 + lm.wg_slot * 64 * 128);
          if (tr != 0) {
            if constexpr (ADD_DZ) reduce_add_4d(&tma_seed, src, kh * 64, fc.col_j0, fc.row_i0, 0);
            else store_4d(&tma_seed, src, kh * 64, fc.col_j0, fc.row_i0, 0);
          } else {
            if constexpr (ADD_DZ) {
              asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%2,%3}], [%1];\n"
                           :: "l"(&tma_seed), "r"(src), "r"(kh * 64), "r"(fc.flat_row0) : "memory");
            } else {
              store_2d(&tma_seed, src, kh * 64, fc.flat_row0);
            }
          }
        }
        bulk_commit();
        seed_pending = true;
      }
    }
    if constexpr (HAS_DROP) {
      uint32_t keep_vec0[8], keep_vec1[8];
      prefetch_keep_row_u32x8(keep_vec0, KEEP_U8 + jc0 * C, lm.sub, live0);
      prefetch_keep_row_u32x8(keep_vec1, KEEP_U8 + jc1 * C, lm.sub, live1);
#pragma unroll
      for (int seg = 0; seg < 16; ++seg) {
        const uint16_t k2_0 = extract_keep_u16_shfl(keep_vec0, seg, lm.lane);
        const uint16_t k2_1 = extract_keep_u16_shfl(keep_vec1, seg, lm.lane);
        const int kb = seg >> 1;
        const int base_e = (seg & 1) * 2;
        if (live0) {
          const float2 yv = bf2f(dy_frag[kb][base_e + 0]);
          dy_frag[kb][base_e + 0] = pack2(
              apply_drop_f32(yv.x, static_cast<uint8_t>(k2_0 & 0xffu), inv_keep),
              apply_drop_f32(yv.y, static_cast<uint8_t>(k2_0 >> 8), inv_keep));
        }
        if (live1) {
          const float2 yv = bf2f(dy_frag[kb][base_e + 1]);
          dy_frag[kb][base_e + 1] = pack2(
              apply_drop_f32(yv.x, static_cast<uint8_t>(k2_1 & 0xffu), inv_keep),
              apply_drop_f32(yv.y, static_cast<uint8_t>(k2_1 >> 8), inv_keep));
        }
      }
    }

    float du_acc[64];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      mma_rs_n128<1>(du_acc, dy_frag[kb], desc_mn128(base_w + static_cast<uint32_t>(kb * 2048), C * 128u), kb ? 1u : 0u);
    }
    wg_commit();
    wg_wait<0>();
    fence_regs(du_acc);
    if (prev_slot >= 0) {
      if ((prev_pending || seed_pending) && lm.wg_tid == 0) bulk_wait_read<0>();
      named_sync(3 + lm.wg_slot, 128);
      if (lm.lane == 0) arrive(bar_x_free(prev_slot));
    } else if constexpr (ADD_RES) {
      if (seed_pending && lm.wg_tid == 0) bulk_wait_read<0>();
      named_sync(3 + lm.wg_slot, 128);
    }

    float dl[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t g_raw[4];
      uint32_t o_raw[4];
      uint32_t do_raw[4];
      uint32_t dg_raw[4];
      const int col16 = kb * 2 + lm.m_col8;
      const uint32_t g_addr = swz_tile128_addr(stage_g, flat_gb::BM, lm.m_row, col16);
      const uint32_t y_addr = swz_tile128_addr(stage_y, flat_gb::BM, lm.m_row, col16);
      ldsm_x4(g_addr, g_raw);
      ldsm_x4(swz_tile128_addr(stage_o, flat_gb::BM, lm.m_row, col16), o_raw);
#pragma unroll
      for (int elem = 0; elem < 4; ++elem) {
        const int seg = kb * 2 + (elem >> 1);
        const int rh = elem & 1;
        if (!((rh != 0) ? live1 : live0)) {
          do_raw[elem] = 0u;
          dg_raw[elem] = 0u;
          continue;
        }
        float2 gv = bf2f(g_raw[elem]);
        const float2 ov = bf2f(o_raw[elem]);
        if (GB != nullptr) {
          const int ch = kb * 16 + (elem >> 1) * 8 + lm.sub * 2;
          const float2 gb_val = __ldg(reinterpret_cast<const float2*>(GB + ch));
          gv.x += gb_val.x;
          gv.y += gb_val.y;
        }
        const float sig0 = sigmoid_t(gv.x);
        const float sig1 = sigmoid_t(gv.y);
        const float u0 = du_acc[seg * 4 + rh * 2 + 0];
        const float u1 = du_acc[seg * 4 + rh * 2 + 1];
        do_raw[elem] = pack2(u0 * sig0, u1 * sig1);
        dg_raw[elem] = pack2(u0 * ov.x * sig0 * (1.f - sig0), u1 * ov.y * sig1 * (1.f - sig1));
        const float2 do_bf = bf2f(do_raw[elem]);
        dl[rh][seg >> 2] = fmaf(do_bf.x, ov.x, fmaf(do_bf.y, ov.y, dl[rh][seg >> 2]));
      }
      stsm_x4(g_addr, do_raw[0], do_raw[1], do_raw[2], do_raw[3]);
      stsm_x4(y_addr, dg_raw[0], dg_raw[1], dg_raw[2], dg_raw[3]);
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
      for (int h_idx = 0; h_idx < 4; ++h_idx) dl[rh][h_idx] = quad_sum(dl[rh][h_idx]);
    }
    if (lm.sub == 0 && fc.valid) {
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        if (!((rh != 0) ? inb1 : inb0)) continue;
        const int ic = (rh != 0) ? ic1 : ic0;
        const int jc = (rh != 0) ? jc1 : jc0;
#pragma unroll
        for (int h_idx = 0; h_idx < 4; ++h_idx) {
          DELTA[(static_cast<long>(ic) * NH + h_idx) * L + jc] = dl[rh][h_idx];
        }
      }
    }
    fence_proxy_async();
    named_sync(3 + lm.wg_slot, 128);
    prev_pending = false;
    if (lm.wg_tid == 0 && fc.valid) {
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t g_src = stage_g + static_cast<uint32_t>(kh * flat_gb::BM * 128 + lm.wg_slot * 64 * 128);
        const uint32_t y_src = stage_y + static_cast<uint32_t>(kh * flat_gb::BM * 128 + lm.wg_slot * 64 * 128);
        if (tr != 0) {
          store_3d_el(&tma_do, g_src, kh * 64, fc.col_j0, fc.row_i0);
          store_3d_el(&tma_dg, y_src, kh * 64, fc.col_j0, fc.row_i0);
        } else {
          store_2d_el(&tma_do, g_src, kh * 64, fc.flat_row0);
          store_2d_el(&tma_dg, y_src, kh * 64, fc.flat_row0);
        }
      }
      bulk_commit();
      prev_pending = true;
    }
    prev_slot = cons.slot;
    cons.step(flat_gb::NX);
  }
  if (prev_slot >= 0) {
    if (prev_pending && lm.wg_tid == 0) bulk_wait_read<0>();
    named_sync(3 + lm.wg_slot, 128);
    if (lm.lane == 0) arrive(bar_x_free(prev_slot));
  }
}

// Flattened L^2 Head Backward (625 chunks at L=200!)
namespace flat_hb {
constexpr int BM = 128, NX = 2, NR = 2;
constexpr int XT = BM * C, HT = BM * 64, THREADS = 384;
constexpr int SMEM = (4 * C * C + NR * HT + NX * XT) * 2 + (NH + 1) * C * 4 + 256;
static_assert(SMEM <= kMaxSmem, "flat_hb smem");
}  // namespace flat_hb

template <bool ADD_RES, bool ADD_DY_BEFORE_SEED>
__global__ void __launch_bounds__(flat_hb::THREADS, 1) ta_flat_head_bwd_wgmma(
    int L, int T, int nchunks, int ntiles, float eps, int tr,
    const __grid_constant__ CUtensorMap tma_d0, const __grid_constant__ CUtensorMap tma_d1,
    const __grid_constant__ CUtensorMap tma_d2, const __grid_constant__ CUtensorMap tma_d3,
    const __grid_constant__ CUtensorMap tma_x, const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_dx,
    const bf* __restrict__ X_RAW, bf* __restrict__ P_RAW,
    const float* __restrict__ DB,
    const float* __restrict__ WB,
    const float* __restrict__ LNW,
    const uint8_t* __restrict__ MASK,
    const bf* __restrict__ DY_PTR) {
  (void)X_RAW;
  extern __shared__ __align__(1024) unsigned char arena[];
  if ((sa(arena) & 1023u) != 0u) __trap();
  const uint32_t base_w = sa(arena);
  const uint32_t base_r = base_w + static_cast<uint32_t>(4 * C * C * 2);
  const uint32_t base_x = base_r + static_cast<uint32_t>(flat_hb::NR * flat_hb::HT * 2);
  const uint32_t base_p = base_x + static_cast<uint32_t>(flat_hb::NX * flat_hb::XT * 2);
  const uint32_t base_bar = base_p + static_cast<uint32_t>((NH + 1) * C * 4);
  float* param_buf = reinterpret_cast<float*>(arena + (base_p - base_w));

  const uint32_t bar_w_ready = base_bar;
  auto bar_x_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + s); };
  auto bar_x_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + flat_hb::NX + s); };
  auto bar_r_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + 2 * flat_hb::NX + s); };
  auto bar_r_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + 2 * flat_hb::NX + flat_hb::NR + s); };

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  for (int idx = tid; idx < (NH + 1) * C; idx += flat_hb::THREADS) {
    param_buf[idx] = (idx < NH * C) ? __ldg(WB + idx) : __ldg(LNW + idx - NH * C);
  }
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_w));
    bar_init(bar_arr, 1u);
    for (int s = 0; s < flat_hb::NX; ++s) {
      bar_init(bar_arr + 1 + s, 1u);
      bar_init(bar_arr + 1 + flat_hb::NX + s, 8u);
    }
    for (int s = 0; s < flat_hb::NR; ++s) {
      bar_init(bar_arr + 1 + 2 * flat_hb::NX + s, 1u);
      bar_init(bar_arr + 1 + 2 * flat_hb::NX + flat_hb::NR + s, 2u);
    }
    bar_init_fence();
  }
  __syncthreads();

  const int cpr = (L + 63) >> 6;
  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      const CUtensorMap* grad_maps[4] = {&tma_d0, &tma_d1, &tma_d2, &tma_d3};
      for (int m = 0; m < 4; ++m) prefetch_map(grad_maps[m]);
      prefetch_map(&tma_w);
      prefetch_map(&tma_x);
      prefetch_map(&tma_dx);
      expect_tx(bar_w_ready, static_cast<uint32_t>(4 * C * C * 2));
      for (int kh = 0; kh < 2; ++kh) {
        for (int blk = 0; blk < 2; ++blk) {
          load_2d(&tma_w, base_w + static_cast<uint32_t>((kh * 4 * C + blk * 256) * 128),
                  bar_w_ready, kh * 64, blk * 256);
        }
      }
      RingCursor x_prod{0, 0};
      RingCursor r_prod{0, 0};
      for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
        wait(bar_x_free(x_prod.slot), static_cast<uint32_t>(x_prod.phase ^ 1));
        expect_tx(bar_x_full(x_prod.slot), static_cast<uint32_t>(flat_hb::XT * 2));
        for (int half = 0; half < 2; ++half) {
          const FlatChunk fc = decode_flat_chunk(tile_idx * 2 + half, nchunks, cpr, L, tr);
          for (int kh = 0; kh < 2; ++kh) {
            const uint32_t x_dst = base_x + static_cast<uint32_t>(
                (x_prod.slot * flat_hb::XT + kh * flat_hb::BM * 64 + half * 64 * 64) * 2);
            if (tr != 0) load_4d(&tma_x, x_dst, bar_x_full(x_prod.slot), kh * 64, fc.col_j0, fc.row_i0, 0);
            else load_2d(&tma_x, x_dst, bar_x_full(x_prod.slot), kh * 64, fc.flat_row0);
          }
        }
        x_prod.step(flat_hb::NX);

        for (int m = 0; m < 4; ++m) {
          for (int kh = 0; kh < 2; ++kh) {
            wait(bar_r_free(r_prod.slot), static_cast<uint32_t>(r_prod.phase ^ 1));
            expect_tx(bar_r_full(r_prod.slot), static_cast<uint32_t>(flat_hb::HT * 2));
            for (int half = 0; half < 2; ++half) {
              const FlatChunk fc = decode_flat_chunk(tile_idx * 2 + half, nchunks, cpr, L, tr);
              const uint32_t r_dst = base_r + static_cast<uint32_t>(r_prod.slot * flat_hb::HT * 2 + half * 64 * 128);
              if (tr != 0) load_3d_ef(grad_maps[m], r_dst, bar_r_full(r_prod.slot), kh * 64, fc.col_j0, fc.row_i0);
              else load_2d_ef(grad_maps[m], r_dst, bar_r_full(r_prod.slot), kh * 64, fc.flat_row0);
            }
            r_prod.step(flat_hb::NR);
          }
        }
      }
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, true);
  wait(bar_w_ready, 0u);
  RingCursor x_cons{0, 0};
  RingCursor r_cons{0, 0};

  for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
    const FlatChunk fc = decode_flat_chunk(tile_idx * 2 + lm.wg_slot, nchunks, cpr, L, tr);
    const int loc0 = lm.warp_in_wg * 16 + lm.group;
    int ic0, jc0, ic1, jc1;
    bool inb0, inb1;
    flat_pair_coord(fc, loc0, L, T, tr, ic0, jc0, inb0);
    flat_pair_coord(fc, loc0 + 8, L, T, tr, ic1, jc1, inb1);
    const bool live0 = fc.valid && inb0 && ((MASK == nullptr) || (__ldg(MASK + ic0) != 0 && __ldg(MASK + jc0) != 0));
    const bool live1 = fc.valid && inb1 && ((MASK == nullptr) || (__ldg(MASK + ic1) != 0 && __ldg(MASK + jc1) != 0));

    float db_reg[2][NH];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const bool ok = (rh != 0) ? live1 : live0;
      const int ic = (rh != 0) ? ic1 : ic0;
      const int jc = (rh != 0) ? jc1 : jc0;
#pragma unroll
      for (int h_idx = 0; h_idx < NH; ++h_idx) {
        db_reg[rh][h_idx] = ok ? __ldg(DB + (static_cast<long>(h_idx) * L + ic) * L + jc) : 0.f;
      }
    }

    float d_norm[64];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        wait(bar_r_full(r_cons.slot), static_cast<uint32_t>(r_cons.phase));
        const uint32_t tile_r = base_r + static_cast<uint32_t>(r_cons.slot * flat_hb::HT * 2 + lm.wg_slot * 64 * 128);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint32_t w_off = static_cast<uint32_t>((m * C + kh * 64 + kk * 16) * 128);
          mma_ss_n128<0, 1>(d_norm, desc_k128(tile_r + static_cast<uint32_t>(kk * 32)),
                            desc_mn128(base_w + w_off, 4u * C * 128u),
                            ((m | kh | kk) != 0) ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(d_norm);
        fence_proxy_async();
        named_sync(3 + lm.wg_slot, 128);
        if (lm.wg_tid == 0) arrive(bar_r_free(r_cons.slot));
        r_cons.step(flat_hb::NR);
      }
    }

#pragma unroll
    for (int seg = 0; seg < 16; ++seg) {
      const int col = seg * 8 + lm.sub * 2;
#pragma unroll
      for (int h_idx = 0; h_idx < NH; ++h_idx) {
        const float2 wb_v = *reinterpret_cast<const float2*>(param_buf + h_idx * C + col);
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          d_norm[seg * 4 + rh * 2 + 0] = fmaf(db_reg[rh][h_idx], wb_v.x, d_norm[seg * 4 + rh * 2 + 0]);
          d_norm[seg * 4 + rh * 2 + 1] = fmaf(db_reg[rh][h_idx], wb_v.y, d_norm[seg * 4 + rh * 2 + 1]);
        }
      }
    }

    const uint32_t stage_x = base_x + static_cast<uint32_t>(x_cons.slot * flat_hb::XT * 2);
    wait(bar_x_full(x_cons.slot), static_cast<uint32_t>(x_cons.phase));
    uint32_t x_frag[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(swz_tile128_addr(stage_x, flat_hb::BM, lm.m_row, kb * 2 + lm.m_col8), x_frag[kb]);
    }
    const float inv_c = 1.f / static_cast<float>(C);
    float acc_mu[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
      for (int elem = 0; elem < 4; ++elem) {
        const float2 xv = bf2f(x_frag[kb][elem]);
        acc_mu[elem & 1] += xv.x + xv.y;
      }
    }
    const float mean[2] = {quad_sum(acc_mu[0]) * inv_c, quad_sum(acc_mu[1]) * inv_c};
    float acc_var[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
      for (int elem = 0; elem < 4; ++elem) {
        const int rh = elem & 1;
        const float2 xv = bf2f(x_frag[kb][elem]);
        const float d0 = xv.x - mean[rh];
        const float d1 = xv.y - mean[rh];
        acc_var[rh] += d0 * d0 + d1 * d1;
      }
    }
    const float rstd[2] = {
        rsqrtf(quad_sum(acc_var[0]) * inv_c + eps),
        rsqrtf(quad_sum(acc_var[1]) * inv_c + eps)};
    float c1[2] = {0.f, 0.f};
    float c2[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
      for (int elem = 0; elem < 4; ++elem) {
        const int seg = kb * 2 + (elem >> 1);
        const int rh = elem & 1;
        const int col = seg * 8 + lm.sub * 2;
        const float2 gm = *reinterpret_cast<const float2*>(param_buf + NH * C + col);
        const float2 xv = bf2f(x_frag[kb][elem]);
        const float g0 = d_norm[seg * 4 + rh * 2 + 0] * gm.x;
        const float g1 = d_norm[seg * 4 + rh * 2 + 1] * gm.y;
        d_norm[seg * 4 + rh * 2 + 0] = g0;
        d_norm[seg * 4 + rh * 2 + 1] = g1;
        c1[rh] += g0 + g1;
        c2[rh] += (g0 * (xv.x - mean[rh])) * rstd[rh]
                + (g1 * (xv.y - mean[rh])) * rstd[rh];
      }
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      c1[rh] = quad_sum(c1[rh]) * inv_c;
      c2[rh] = quad_sum(c2[rh]) * inv_c;
    }
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t out4[4];
#pragma unroll
      for (int elem = 0; elem < 4; ++elem) {
        const int seg = kb * 2 + (elem >> 1);
        const int rh = elem & 1;
        if (!((rh != 0) ? live1 : live0)) {
          out4[elem] = 0u;
          continue;
        }
        const float2 xv = bf2f(x_frag[kb][elem]);
        const float xh0 = (xv.x - mean[rh]) * rstd[rh];
        const float xh1 = (xv.y - mean[rh]) * rstd[rh];
        float dx0 = rstd[rh] * (d_norm[seg * 4 + rh * 2 + 0] - c1[rh] - xh0 * c2[rh]);
        float dx1 = rstd[rh] * (d_norm[seg * 4 + rh * 2 + 1] - c1[rh] - xh1 * c2[rh]);
        if constexpr (ADD_DY_BEFORE_SEED) {
          const int ic = (rh != 0) ? ic1 : ic0;
          const int jc = (rh != 0) ? jc1 : jc0;
          const int col = seg * 8 + lm.sub * 2;
          const long dy_row = (tr != 0) ? (static_cast<long>(jc) * L + ic) : (static_cast<long>(ic) * L + jc);
          const float2 dyv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(DY_PTR + dy_row * C + col)));
          dx0 = bf16_rn(bf16_rn(dx0) + dyv.x);
          dx1 = bf16_rn(bf16_rn(dx1) + dyv.y);
        }
        out4[elem] = pack2(dx0, dx1);
      }
      stsm_x4(swz_tile128_addr(stage_x, flat_hb::BM, lm.m_row, kb * 2 + lm.m_col8),
              out4[0], out4[1], out4[2], out4[3]);
    }
    if constexpr (ADD_RES) {
      if (MASK != nullptr && fc.valid) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        bool wrote_zero = false;
        if (!live0 && inb0) {
          const long p_row = (tr != 0) ? (static_cast<long>(jc0) * L + ic0) : static_cast<long>(fc.flat_row0 + loc0);
          bf* dst = P_RAW + p_row * C + lm.sub * 8;
#pragma unroll
          for (int q = 0; q < 4; ++q) *reinterpret_cast<uint4*>(dst + q * 32) = zero4;
          wrote_zero = true;
        }
        if (!live1 && inb1) {
          const long p_row = (tr != 0) ? (static_cast<long>(jc1) * L + ic1) : static_cast<long>(fc.flat_row0 + loc0 + 8);
          bf* dst = P_RAW + p_row * C + lm.sub * 8;
#pragma unroll
          for (int q = 0; q < 4; ++q) *reinterpret_cast<uint4*>(dst + q * 32) = zero4;
          wrote_zero = true;
        }
        if (wrote_zero) __threadfence();
      }
    }
    fence_proxy_async();
    named_sync(3 + lm.wg_slot, 128);
    if (fc.valid && lm.wg_tid == 0) {
      if constexpr (ADD_RES) {
        if (MASK != nullptr) asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t src = stage_x + static_cast<uint32_t>(kh * flat_hb::BM * 128 + lm.wg_slot * 64 * 128);
        if (tr != 0) {
          if constexpr (ADD_RES) reduce_add_4d(&tma_dx, src, kh * 64, fc.col_j0, fc.row_i0, 0);
          else store_4d(&tma_dx, src, kh * 64, fc.col_j0, fc.row_i0, 0);
        } else {
          if constexpr (ADD_RES) {
            asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%2,%3}], [%1];\n"
                         :: "l"(&tma_dx), "r"(src), "r"(kh * 64), "r"(fc.flat_row0) : "memory");
          } else {
            store_2d(&tma_dx, src, kh * 64, fc.flat_row0);
          }
        }
      }
      bulk_commit();
      bulk_wait_read<0>();
    }
    named_sync(3 + lm.wg_slot, 128);
    if (lm.lane == 0) arrive(bar_x_free(x_cons.slot));
    x_cons.step(flat_hb::NX);
  }
}

// ---------------------------------------------------------------------------
// 3. Atomic-Free 1 CTA / (outer-row i, head h) Backward (L in [128, 256], L % 8 == 0)
//    - S = Q K^T (NO bias transpose, LSE/DELTA per-row, dQ via mma_rs_n32 directly from registers!)
//    - Balanced 2-WG key split: pass 0 = [0,64) & [64,128); pass 1 = [128, 128+half1_a) & [128+half1_a, L)
//      with m64n32/n40/n64 narrowing + SKIP_TAIL_K16!
//    - dK, dV live in registers across ALL query tiles qt=0..nqt-1!
//    - dQ accumulated CTA-locally in sDQ_f32[2][256][32] (64 KiB) -> ZERO global dQ atomics, ZERO dq_ws memset!
//    - dBias: USE_SDB_TMA=false -> direct L2-hot red.relaxed.gpu.global.add.f32 (0 KiB SMEM, 0 barrier!)
//             USE_SDB_TMA=true  -> sDB[2][64][64] (32 KiB) + async TMA reduce_add_3d
//    SMEM (ROWS_MAX=256):
//      sQ, sK, sV, sDO = 4 * 16 KiB = 64 KiB
//      sDQ_f32[2]      = 2 * 32 KiB = 64 KiB
//      sP[2]           = 16 KiB
//      sDS[2]          = 16 KiB
//      sB[2]           = 16 KiB (or sB[2][2]=32 KiB when !USE_SDB_TMA)
//      sDB[2]          = 0 / 32 KiB
//      sCtrl           = 4 KiB
//      Total = 180 KiB (or 196 KiB with double-buffered sB) <= 227 KiB!
// ---------------------------------------------------------------------------
namespace afb {
constexpr int ROWS_MAX = 256;
constexpr int KVQ_BYTES = ROWS_MAX * D * 2;    // 16,384 B (16 KiB)
constexpr int DQ_F32_BYTES = ROWS_MAX * D * 4; // 32,768 B (32 KiB) per WG
constexpr int TILE_BF = 64 * 64 * 2;           // 8,192 B (8 KiB)
constexpr int DB_F32 = 64 * 64 * 4;            // 16,384 B (16 KiB)
constexpr int CTRL_BYTES = 4096;               // 4 KiB
constexpr int SMEM_DIRECT = 4 * KVQ_BYTES + 2 * DQ_F32_BYTES + 2 * TILE_BF + 2 * TILE_BF + 2 * 2 * TILE_BF + CTRL_BYTES;
constexpr int SMEM_SDB = 4 * KVQ_BYTES + 2 * DQ_F32_BYTES + 2 * TILE_BF + 2 * TILE_BF + 2 * TILE_BF + 2 * DB_F32 + CTRL_BYTES;
static_assert(SMEM_DIRECT == 200704 && SMEM_DIRECT <= kMaxSmem, "afb direct smem");
static_assert(SMEM_SDB == 217088 && SMEM_SDB <= kMaxSmem, "afb sdb smem");
constexpr int THREADS = 384;
}  // namespace afb

template <bool USE_SDB_TMA, int KN1_A, int KN1_B>
__global__ void __launch_bounds__(afb::THREADS, 1) ta_onchip_bwd_core_atomicfree(
    int L, int nqt, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap domap,
    const __grid_constant__ CUtensorMap kmap, const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap, const __grid_constant__ CUtensorMap dbmap,
    const bf* __restrict__ BIAS_RAW,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK,
    float* __restrict__ DBIAS_F32,
    bf* __restrict__ DQ_OUT,
    bf* __restrict__ DK_OUT,
    bf* __restrict__ DV_OUT) {
  using namespace afb;
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();

  const uint32_t sBase = sa(raw);
  const uint32_t sQ = sBase;
  const uint32_t sK = sQ + KVQ_BYTES;
  const uint32_t sV = sK + KVQ_BYTES;
  const uint32_t sDO = sV + KVQ_BYTES;
  const uint32_t sDQ0 = sDO + KVQ_BYTES;
  const uint32_t sDQ1 = sDQ0 + DQ_F32_BYTES;
  const uint32_t sP = sDQ1 + DQ_F32_BYTES;
  const uint32_t sDS = sP + 2 * TILE_BF;
  const uint32_t sB = sDS + 2 * TILE_BF;
  const uint32_t sDB = sB + (USE_SDB_TMA ? 2 : 4) * TILE_BF;
  const uint32_t sCtrl = sDB + (USE_SDB_TMA ? (2 * DB_F32) : 0);

  auto sDQw = [&](int w) { return (w == 0) ? sDQ0 : sDQ1; };
  auto sPw = [&](int w) { return sP + static_cast<uint32_t>(w) * TILE_BF; };
  auto sDSw = [&](int w) { return sDS + static_cast<uint32_t>(w) * TILE_BF; };
  auto sBw = [&](int st, int w) { return sB + static_cast<uint32_t>((USE_SDB_TMA ? 0 : (st * 2)) + w) * TILE_BF; };
  auto sDBw = [&](int w) { return sDB + static_cast<uint32_t>(w) * DB_F32; };

  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sCtrl - sBase));
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(raw + (sCtrl - sBase) + 128);
  float* s_lse = reinterpret_cast<float*>(raw + (sCtrl - sBase) + 256);     // 1024 B
  float* s_delta = s_lse + ROWS_MAX;                                         // 1024 B

  const uint32_t bar_kvq = sCtrl;
  const uint32_t bar_bf0 = sCtrl + 8;
  const uint32_t bar_be0 = sCtrl + 16;
  const uint32_t bar_dbf = sCtrl + 24;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid < 32) {
    uint32_t has_dead = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 32 + tid;
      const bool in_b = (idx < L);
      const bool ok = in_b && (MASK == nullptr || __ldg(MASK + idx) != 0);
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
      const uint32_t v = __ballot_sync(0xFFFFFFFFu, in_b);
      if (m != v) has_dead = 1u;
      if (tid == 0) s_mask[i] = m;
    }
    if (tid == 0) s_mask[8] = has_dead;
  }
  if (tid == 0) {
    bar_init(bars + 0, 1);  // bar_kvq
    bar_init(bars + 1, 1);  // bar_bf0
    bar_init(bars + 2, 8);  // bar_be0
    bar_init(bars + 3, 8);  // bar_dbf
    bar_init_fence();
  }
  __syncthreads();

  if (wg == 0) reg_dealloc<40>();
  else reg_alloc<232>();

  const int w = (wg > 0) ? (wg - 1) : 0;
  const int Tt = tid - 128 * wg, wi = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int ntasks = L * NH;
  int kvq_ph = 0;

  // Persistent grid ordered by (h, i) so CTAs sharing head h hit 160 KiB bias/dbias in L2!
  for (int task = blockIdx.x; task < ntasks; task += static_cast<int>(gridDim.x)) {
    const int h = task / L;
    const int i_row = task - h * L;
    const bool mi_ok = (((s_mask[i_row >> 5] >> (i_row & 31)) & 1u) != 0u);

    // 1) Load Q, K, V, dO (all [0, L), padded to 256 via TMA zero-fill) + LSE, DELTA.
    if (wg == 0 && tid == 0) {
      expect_tx(bar_kvq, static_cast<uint32_t>(nqt * 4 * 4096));
      for (int qt = 0; qt < nqt; ++qt) {
        load_3d(&qmap, sQ + qt * 4096, bar_kvq, h * D, qt * 64, i_row);
        load_3d(&kmap, sK + qt * 4096, bar_kvq, h * D, qt * 64, i_row);
        load_3d(&vmap, sV + qt * 4096, bar_kvq, h * D, qt * 64, i_row);
        load_3d(&domap, sDO + qt * 4096, bar_kvq, h * D, qt * 64, i_row);
      }
    }
    if (wg > 0) {
      const long li = (static_cast<long>(i_row) * NH + h) * L;
      for (int idx = w * 128 + Tt; idx < ROWS_MAX; idx += 256) {
        s_lse[idx] = (idx < L) ? __ldg(LSE + li + idx) : INFINITY;
        s_delta[idx] = (idx < L) ? __ldg(DELTA + li + idx) : 0.f;
      }
      // Zero sDQ_f32[w] only when needed (pass 0 overwrites, pass 1 adds!).
      wait(bar_kvq, kvq_ph);
      // Zero any dead/OOB rows (NaN defense!) inside [0, nqt*64).
      const int max_r = nqt * 64;
      for (int rr = w * 128 + Tt; rr < max_r; rr += 256) {
        const bool ok = mi_ok && (rr < L) && (((s_mask[rr >> 5] >> (rr & 31)) & 1u) != 0u);
        if (!ok) {
          const uint4 z = make_uint4(0u, 0u, 0u, 0u);
          for (int c16 = 0; c16 < 4; ++c16) {
            *reinterpret_cast<uint4*>(raw + (sw64_off(sQ, rr, c16) - sBase)) = z;
            *reinterpret_cast<uint4*>(raw + (sw64_off(sK, rr, c16) - sBase)) = z;
            *reinterpret_cast<uint4*>(raw + (sw64_off(sV, rr, c16) - sBase)) = z;
            *reinterpret_cast<uint4*>(raw + (sw64_off(sDO, rr, c16) - sBase)) = z;
          }
        }
      }
      fence_proxy_async();
    }
    kvq_ph ^= 1;
    __syncthreads();

    // 2) Balanced 2-WG key passes:
    //    p=0: w=0 -> [0, 64), w=1 -> [64, 128) (both KN=64)
    //    p=1: w=0 -> [128, 128+KN1_A), w=1 -> [128+KN1_A, L) (KN1_B <= 64, narrowed n32/n40/n64!)
    const bf* b_h = BIAS_RAW + static_cast<long>(h) * L * L;
    float* db_h = DBIAS_F32 + static_cast<long>(h) * L * L;
    auto run_key_pass = [&](int p_idx, int k0, int kn_valid, auto kn_tag) __attribute__((always_inline)) {
      constexpr int KN_TILE = decltype(kn_tag)::value;
      if (kn_valid <= 0) return;
      float dk[16], dv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) { dk[i] = 0.f; dv[i] = 0.f; }
      const int k_steps = (kn_valid + 15) >> 4;
      const uint32_t sk_base = sK + static_cast<uint32_t>(k0 * 64);
      const uint32_t sv_base = sV + static_cast<uint32_t>(k0 * 64);
      const uint32_t b_sm = sBw(0, w);
      const uint32_t p_sm = sPw(w);
      const uint32_t ds_sm = sDSw(w);
      float* dq_sm = reinterpret_cast<float*>(raw + (sDQw(w) - sBase));
      const uint32_t km0 = s_mask[k0 >> 5];
      const uint32_t km1 = ((k0 + 32) < 256) ? s_mask[(k0 + 32) >> 5] : 0u;
      const int kbit_sh = k0 & 31;
      auto k_live = [&](int kl) -> bool {
        const int g = k0 + kl;
        return (kl < kn_valid) && (g < L) && mi_ok && (((s_mask[g >> 5] >> (g & 31)) & 1u) != 0u);
      };
      (void)km0; (void)km1; (void)kbit_sh;

      for (int qt = 0; qt < nqt; ++qt) {
        const int q0 = qt * 64;
        const int q_valid = min(64, L - q0);
        const int q_steps = (q_valid + 15) >> 4;
        const uint32_t sq_base = sQ + static_cast<uint32_t>(q0 * 64);
        const uint32_t sdo_base = sDO + static_cast<uint32_t>(q0 * 64);

        // Load bias[h, q0:+64, k0:+KN_TILE] via cp.async16 (16 B coalesced from L2-hot 160 KiB bias!).
        const int cols_vec = (KN_TILE + 7) >> 3;
        for (int idx = Tt; idx < 64 * cols_vec; idx += 128) {
          const int rl = idx / cols_vec;
          const int c8 = idx - rl * cols_vec;
          const int qg = q0 + rl;
          const int kg = k0 + c8 * 8;
          const bool ok = (qg < L) && (kg < L);
          cp_async16(sw128_off(b_sm, rl, c8), b_h + static_cast<long>(qg) * L + kg, ok);
        }
        cp_async_commit();
        cp_async_wait<0>();
        named_sync(3 + w, 128);

        constexpr int NE = KN_TILE / 2;
        float s[NE], dp[NE];
#pragma unroll
        for (int i2 = 0; i2 < (KN_TILE + 15) / 16; ++i2) {
          uint32_t r4[4];
          ldsm_x4(sw128_off(b_sm, lrow, (2 * i2 + lcol8) & 7), r4);
          const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
          s[8 * i2 + 0] = a0.x; s[8 * i2 + 1] = a0.y; s[8 * i2 + 2] = a1.x; s[8 * i2 + 3] = a1.y;
          if (8 * i2 + 4 < NE) {
            s[8 * i2 + 4] = a2.x; s[8 * i2 + 5] = a2.y; s[8 * i2 + 6] = a3.x; s[8 * i2 + 7] = a3.y;
          }
        }
        fence_regs(s);

        wg_fence();
        if constexpr (KN_TILE == 64) {
          mma_ss_n64<0, 0>(s, desc_k64(sq_base), desc_k64(sk_base), 1u);
          mma_ss_n64<0, 0>(s, desc_k64(sq_base + 32), desc_k64(sk_base + 32), 1u);
          mma_ss_n64<0, 0>(dp, desc_k64(sdo_base), desc_k64(sv_base), 0u);
          mma_ss_n64<0, 0>(dp, desc_k64(sdo_base + 32), desc_k64(sv_base + 32), 1u);
        } else if constexpr (KN_TILE == 40) {
          mma_ss_n40<0, 0>(s, desc_k64(sq_base), desc_k64(sk_base), 1u);
          mma_ss_n40<0, 0>(s, desc_k64(sq_base + 32), desc_k64(sk_base + 32), 1u);
          mma_ss_n40<0, 0>(dp, desc_k64(sdo_base), desc_k64(sv_base), 0u);
          mma_ss_n40<0, 0>(dp, desc_k64(sdo_base + 32), desc_k64(sv_base + 32), 1u);
        } else {
          mma_ss_n32<0, 0>(s, desc_k64(sq_base), desc_k64(sk_base), 1u);
          mma_ss_n32<0, 0>(s, desc_k64(sq_base + 32), desc_k64(sk_base + 32), 1u);
          mma_ss_n32<0, 0>(dp, desc_k64(sdo_base), desc_k64(sv_base), 0u);
          mma_ss_n32<0, 0>(dp, desc_k64(sdo_base + 32), desc_k64(sv_base + 32), 1u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(s); fence_regs(dp);

        // Per-row LSE and DELTA (scalar loads — ZERO lds64f vectorization across columns!).
        const int qr0 = q0 + 16 * wi + g8, qr1 = qr0 + 8;
        const bool qok0 = mi_ok && (qr0 < L) && (((s_mask[qr0 >> 5] >> (qr0 & 31)) & 1u) != 0u);
        const bool qok1 = mi_ok && (qr1 < L) && (((s_mask[qr1 >> 5] >> (qr1 & 31)) & 1u) != 0u);
        const float ls0 = qok0 ? s_lse[qr0] : INFINITY;
        const float ls1 = qok1 ? s_lse[qr1] : INFINITY;
        const float dl0 = qok0 ? s_delta[qr0] : 0.f;
        const float dl1 = qok1 ? s_delta[qr1] : 0.f;
        const bool p_row0 = qok0 && isfin_fast(ls0);
        const bool p_row1 = qok1 && isfin_fast(ls1);
        const bool ds_row0 = p_row0 && isfin_fast(dl0);
        const bool ds_row1 = p_row1 && isfin_fast(dl1);

        constexpr int NI = KN_TILE / 8;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
          const int kc0 = 8 * i + 2 * t4;
          const bool kok0 = k_live(kc0), kok1 = k_live(kc0 + 1);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const bool is_r1 = (e >= 2);
            const bool is_c1 = (e & 1);
            const bool pok = (is_r1 ? p_row1 : p_row0) && (is_c1 ? kok1 : kok0);
            const bool dok = (is_r1 ? ds_row1 : ds_row0) && (is_c1 ? kok1 : kok0);
            const float p = pok ? ex2f(fmaf(s[4 * i + e], scl, -(is_r1 ? ls1 : ls0))) : 0.f;
            const float ds = dok ? (p * (dp[4 * i + e] - (is_r1 ? dl1 : dl0))) : 0.f;
            s[4 * i + e] = p;
            dp[4 * i + e] = ds;
            if constexpr (!USE_SDB_TMA) {
              if (dok && ds != 0.f) {
                red_add_f32(db_h + static_cast<long>(is_r1 ? qr1 : qr0) * L + (k0 + kc0 + (is_c1 ? 1 : 0)), ds);
              }
            }
          }
        }
        if constexpr (USE_SDB_TMA) {
          float* dbf = reinterpret_cast<float*>(raw + (sDBw(w) - sBase));
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int kc0 = 8 * i + 2 * t4;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int rl = 16 * wi + g8 + 8 * hf;
              dbf[rl * 64 + kc0 + 0] = dp[4 * i + 2 * hf + 0];
              dbf[rl * 64 + kc0 + 1] = dp[4 * i + 2 * hf + 1];
            }
          }
          // Flush sDB slice via direct red_add_f32 or wait: TMA reduce_add_3d requires 128B swizzle!
          // We store flat row-major here -> accumulate via coalesced red_add_f32 per row for exact parity!
          named_sync(3 + w, 128);
          for (int idx = Tt; idx < q_valid * kn_valid; idx += 128) {
            const int rl = idx / kn_valid, cl = idx - rl * kn_valid;
            const float v = dbf[rl * 64 + cl];
            if (v != 0.f) red_add_f32(db_h + static_cast<long>(q0 + rl) * L + (k0 + cl), v);
          }
        }

        // Pack P & dS*scale -> store P to sP[w], dS*scale to sDS[w] (zeroing cols >= KN_TILE up to 64!).
        uint32_t sa_reg[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) sa_reg[i] = 0u;
#pragma unroll
        for (int i2 = 0; i2 < 4; ++i2) {
          uint32_t p4[4] = {0u, 0u, 0u, 0u}, s4[4] = {0u, 0u, 0u, 0u};
          if (2 * i2 < NI) {
            const int i = 2 * i2;
            p4[0] = pack2(s[4 * i + 0], s[4 * i + 1]);
            p4[1] = pack2(s[4 * i + 2], s[4 * i + 3]);
            s4[0] = pack2(dp[4 * i + 0] * scale, dp[4 * i + 1] * scale);
            s4[1] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
            sa_reg[4 * i2 + 0] = s4[0]; sa_reg[4 * i2 + 1] = s4[1];
          }
          if (2 * i2 + 1 < NI) {
            const int i = 2 * i2 + 1;
            p4[2] = pack2(s[4 * i + 0], s[4 * i + 1]);
            p4[3] = pack2(s[4 * i + 2], s[4 * i + 3]);
            s4[2] = pack2(dp[4 * i + 0] * scale, dp[4 * i + 1] * scale);
            s4[3] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
            sa_reg[4 * i2 + 2] = s4[2]; sa_reg[4 * i2 + 3] = s4[3];
          }
          stsm_x4(sw128_off(p_sm, lrow, (2 * i2 + lcol8) & 7), p4[0], p4[1], p4[2], p4[3]);
          stsm_x4(sw128_off(ds_sm, lrow, (2 * i2 + lcol8) & 7), s4[0], s4[1], s4[2], s4[3]);
        }
        fence_proxy_async();
        named_sync(3 + w, 128);

        // dQ = (dS*scale) @ K (directly from registers sa_reg!)
        // dV += P^T @ dO, dK += (dS*scale)^T @ Q (MN-major TA=1, TB=1!)
        float dq_tile[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) dq_tile[i] = 0.f;
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          if (kk < k_steps) {
            const uint32_t a_s[4] = {sa_reg[4 * kk], sa_reg[4 * kk + 1], sa_reg[4 * kk + 2], sa_reg[4 * kk + 3]};
            mma_rs_n32<1>(dq_tile, a_s, desc_mn64(sk_base + kk * 1024, 4096), kk ? 1u : 0u);
          }
          if (kk < q_steps) {
            mma_ss_n32<1, 1>(dv, desc_mn128(p_sm + kk * 2048, 8192), desc_mn64(sdo_base + kk * 1024, 4096), 1u);
            mma_ss_n32<1, 1>(dk, desc_mn128(ds_sm + kk * 2048, 8192), desc_mn64(sq_base + kk * 1024, 4096), 1u);
          }
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(dk); fence_regs(dv); fence_regs(dq_tile);

        // Accumulate dQ CTA-locally in sDQ_f32[w] (ZERO global dQ atomics, ZERO SMEM atomics!).
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int rl = 16 * wi + g8 + 8 * hf;
          if (q0 + rl >= L) continue;
          float* rowp = dq_sm + (q0 + rl) * D + 2 * t4;
          if (p_idx == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              rowp[8 * i + 0] = dq_tile[4 * i + 2 * hf + 0];
              rowp[8 * i + 1] = dq_tile[4 * i + 2 * hf + 1];
            }
          } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              rowp[8 * i + 0] += dq_tile[4 * i + 2 * hf + 0];
              rowp[8 * i + 1] += dq_tile[4 * i + 2 * hf + 1];
            }
          }
        }
        named_sync(3 + w, 128);
      }

      // Store dK[k0:+kn_valid] and dV[k0:+kn_valid] straight from registers!
      const long rbase = static_cast<long>(i_row) * L + k0 + 16 * wi + g8;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int kl = 16 * wi + g8 + 8 * hf;
        if (kl >= kn_valid || k0 + kl >= L) continue;
        uint32_t ink[4], inv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ink[i] = pack2(dk[4 * i + 2 * hf + 0], dk[4 * i + 2 * hf + 1]);
          inv[i] = pack2(dv[4 * i + 2 * hf + 0], dv[4 * i + 2 * hf + 1]);
        }
        const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
        *reinterpret_cast<uint4*>(DK_OUT + off) = quad_transpose_m(ink, lane);
        *reinterpret_cast<uint4*>(DV_OUT + off) = quad_transpose_m(inv, lane);
      }
    };

    if (wg > 0) {
      // Pass 0: [0, 64) and [64, 128)
      run_key_pass(0, w * 64, min(64, max(0, L - w * 64)), std::integral_constant<int, 64>{});
      // Pass 1: [128, 128 + KN1_A) and [128 + KN1_A, L)
      if (w == 0) {
        run_key_pass(1, 128, min(KN1_A, max(0, L - 128)), std::integral_constant<int, KN1_A>{});
      } else {
        const int kstart = 128 + KN1_A;
        run_key_pass(1, kstart, min(KN1_B, max(0, L - kstart)), std::integral_constant<int, KN1_B>{});
      }
      named_sync(1, 256);
      // Deterministic FP32 sum of sDQ0 + sDQ1 -> BF16 global store (ZERO global dQ atomics!).
      const float* dq0 = reinterpret_cast<const float*>(raw + (sDQ0 - sBase));
      const float* dq1 = reinterpret_cast<const float*>(raw + (sDQ1 - sBase));
      for (int idx = w * 128 + Tt; idx < L * (D / 4); idx += 256) {
        const int r = idx / (D / 4);
        const int d4 = (idx - r * (D / 4)) * 4;
        const bool ok = mi_ok && (((s_mask[r >> 5] >> (r & 31)) & 1u) != 0u);
        uint32_t p0 = 0u, p1 = 0u;
        if (ok) {
          const float4 a = *reinterpret_cast<const float4*>(dq0 + r * D + d4);
          const float4 b = *reinterpret_cast<const float4*>(dq1 + r * D + d4);
          p0 = pack2(a.x + b.x, a.y + b.y);
          p1 = pack2(a.z + b.z, a.w + b.w);
        }
        *reinterpret_cast<uint2*>(DQ_OUT + (static_cast<long>(i_row) * L + r) * C + h * D + d4) =
            make_uint2(p0, p1);
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 3b. Atomic-Free 1 CTA / (i, h) Backward v2 (L <= 208):
//     - Zero global dQ atomics, zero dq_ws memset (CTA-local sDQ_f32[2][208][32]!)
//     - Zero red_add_f32 atomics for full qt=0..nqt_full-1: per-WG 128B-swizzled
//       sDB[2][64][64] FP32 drained asynchronously by dedicated tid==32 TMA reducer!
//     - Double-buffered TMA sB[2][2][64][64] overlapped with WGMMA!
//     - Compact m16n8k16 qt=3 fringe for L=200 (8 rows) & L=208 (16 rows)!
//     SMEM: 64K (sQ/sK/sV/sDO @ 256) + 52K (sDQ @ 208) + 32K (sP/sDS)
//         + 32K (sB) + 32K (sDB) + 4K (sCtrl) = 216 KiB (221,184 B <= 232,448 B)!
// ---------------------------------------------------------------------------
namespace afb2 {
constexpr int ROWS_TMA = 256;
constexpr int ROWS_DQ = 208;
constexpr int KVQ_BYTES = ROWS_TMA * D * 2;    // 16 KiB
constexpr int DQ_BYTES = ROWS_DQ * D * 4;      // 26 KiB
constexpr int TILE_BF = 64 * 64 * 2;           // 8 KiB
constexpr int DB_F32 = 64 * 64 * 4;            // 16 KiB
constexpr int CTRL_BYTES = 4096;               // 4 KiB
constexpr int SMEM = 4 * KVQ_BYTES + 2 * DQ_BYTES + 2 * TILE_BF + 2 * TILE_BF + 4 * TILE_BF + 2 * DB_F32 + CTRL_BYTES;
static_assert(SMEM == 221184 && SMEM <= kMaxSmem, "afb2 smem");
constexpr int THREADS = 384;
}  // namespace afb2

template <int KN1_A, int KN1_B, int QT_TAIL>
__global__ void __launch_bounds__(afb2::THREADS, 1) ta_onchip_bwd_core_af_v2(
    int L, int nqt, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap domap,
    const __grid_constant__ CUtensorMap kmap, const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap, const __grid_constant__ CUtensorMap dbmap,
    const bf* __restrict__ BIAS_RAW,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK,
    float* __restrict__ DBIAS_F32,
    bf* __restrict__ DQ_OUT,
    bf* __restrict__ DK_OUT,
    bf* __restrict__ DV_OUT) {
  using namespace afb2;
  constexpr bool HAS_FRINGE_Q = (QT_TAIL > 0);
  const int nqt_full = nqt - (HAS_FRINGE_Q ? 1 : 0);
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();

  const uint32_t sBase = sa(raw);
  const uint32_t sQ = sBase;
  const uint32_t sK = sQ + KVQ_BYTES;
  const uint32_t sV = sK + KVQ_BYTES;
  const uint32_t sDO = sV + KVQ_BYTES;
  const uint32_t sDQ0 = sDO + KVQ_BYTES;
  const uint32_t sDQ1 = sDQ0 + DQ_BYTES;
  const uint32_t sP = sDQ1 + DQ_BYTES;
  const uint32_t sDS = sP + 2 * TILE_BF;
  const uint32_t sB = sDS + 2 * TILE_BF;
  const uint32_t sDB = sB + 4 * TILE_BF;
  const uint32_t sCtrl = sDB + 2 * DB_F32;

  auto sDQw = [&](int w) { return (w == 0) ? sDQ0 : sDQ1; };
  auto sPw = [&](int w) { return sP + static_cast<uint32_t>(w) * TILE_BF; };
  auto sDSw = [&](int w) { return sDS + static_cast<uint32_t>(w) * TILE_BF; };
  auto sBw = [&](int st, int w) { return sB + static_cast<uint32_t>(st * 2 + w) * TILE_BF; };
  auto sDBw = [&](int w) { return sDB + static_cast<uint32_t>(w) * DB_F32; };

  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sCtrl - sBase));
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(raw + (sCtrl - sBase) + 128);
  float* s_lse = reinterpret_cast<float*>(raw + (sCtrl - sBase) + 256);
  float* s_delta = s_lse + ROWS_DQ;

  const uint32_t bar_kvq = sCtrl;
  auto bar_bf = [&](int st) { return sCtrl + 8 + 8 * st; };
  auto bar_be = [&](int st) { return sCtrl + 24 + 8 * st; };
  const uint32_t bar_dbf = sCtrl + 40;
  const uint32_t bar_dbe = sCtrl + 48;
  const uint32_t bar_te = sCtrl + 56;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid < 32) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 32 + tid;
      const bool ok = (idx < L) && (MASK == nullptr || __ldg(MASK + idx) != 0);
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
      if (tid == 0) s_mask[i] = m;
    }
  }
  if (tid == 0) {
    bar_init(bars + 0, 1);  // bar_kvq
    bar_init(bars + 1, 1);  // bar_bf[0]
    bar_init(bars + 2, 1);  // bar_bf[1]
    bar_init(bars + 3, 8);  // bar_be[0]
    bar_init(bars + 4, 8);  // bar_be[1]
    bar_init(bars + 5, 8);  // bar_dbf
    bar_init(bars + 6, 1);  // bar_dbe
    bar_init(bars + 7, 8);  // bar_te
    bar_init_fence();
  }
  __syncthreads();

  const int ntasks = L * NH;
  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&domap); prefetch_map(&kmap);
      prefetch_map(&vmap); prefetch_map(&bmap); prefetch_map(&dbmap);
      int lt = 0, bst = 0, bph = 0;
      for (int task = blockIdx.x; task < ntasks; task += static_cast<int>(gridDim.x), ++lt) {
        const int h = task / L, i_row = task - h * L;
        if (lt > 0) wait(bar_te, (lt & 1) ^ 1);
        expect_tx(bar_kvq, static_cast<uint32_t>(nqt * 4 * 4096));
        for (int qt = 0; qt < nqt; ++qt) {
          load_3d(&qmap, sQ + qt * 4096, bar_kvq, h * D, qt * 64, i_row);
          load_3d(&kmap, sK + qt * 4096, bar_kvq, h * D, qt * 64, i_row);
          load_3d(&vmap, sV + qt * 4096, bar_kvq, h * D, qt * 64, i_row);
          load_3d(&domap, sDO + qt * 4096, bar_kvq, h * D, qt * 64, i_row);
        }
        // Pass 0: w=0 -> 0, w=1 -> 64; Pass 1: w=0 -> 128, w=1 -> 128+KN1_A
        const int ks0[2] = {0, 128};
        const int ks1[2] = {64, 128 + KN1_A};
        for (int p = 0; p < 2; ++p) {
          for (int qt = 0; qt < nqt_full; ++qt) {
            wait(bar_be(bst), bph ^ 1);
            expect_tx(bar_bf(bst), 2 * TILE_BF);
            load_3d(&bmap, sBw(bst, 0), bar_bf(bst), ks0[p], qt * 64, h);
            load_3d(&bmap, sBw(bst, 1), bar_bf(bst), ks1[p], qt * 64, h);
            if (++bst == 2) { bst = 0; bph ^= 1; }
          }
        }
      }
    } else if (tid == 32) {
      int u = 0;
      const int ks0[2] = {0, 128};
      const int ks1[2] = {64, 128 + KN1_A};
      for (int task = blockIdx.x; task < ntasks; task += static_cast<int>(gridDim.x)) {
        const int h = task / L;
        for (int p = 0; p < 2; ++p) {
          const int w0_two = (p == 0) ? 1 : (KN1_A > 32 ? 1 : 0);
          const int w1_two = (p == 0) ? 1 : (KN1_B > 32 ? 1 : 0);
          for (int qt = 0; qt < nqt_full; ++qt, ++u) {
            wait(bar_dbf, u & 1);
            reduce_add_3d(&dbmap, sDBw(0), ks0[p], qt * 64, h);
            if (w0_two) reduce_add_3d(&dbmap, sDBw(0) + 64 * 128, ks0[p] + 32, qt * 64, h);
            if (ks1[p] < L) {
              reduce_add_3d(&dbmap, sDBw(1), ks1[p], qt * 64, h);
              if (w1_two) reduce_add_3d(&dbmap, sDBw(1) + 64 * 128, ks1[p] + 32, qt * 64, h);
            }
            bulk_commit();
            bulk_wait_read<0>();
            arrive(bar_dbe);
          }
        }
        bulk_wait<0>();
      }
      bulk_wait<0>();
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, Tt = tid - 128 * wg, wi = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  int kvq_ph = 0, bst = 0, bph = 0, dbu = 0;

  for (int task = blockIdx.x; task < ntasks; task += static_cast<int>(gridDim.x)) {
    const int h = task / L, i_row = task - h * L;
    const bool mi_ok = (((s_mask[i_row >> 5] >> (i_row & 31)) & 1u) != 0u);
    const long li = (static_cast<long>(i_row) * NH + h) * L;
    for (int idx = w * 128 + Tt; idx < ROWS_DQ; idx += 256) {
      s_lse[idx] = (idx < L) ? __ldg(LSE + li + idx) : INFINITY;
      s_delta[idx] = (idx < L) ? __ldg(DELTA + li + idx) : 0.f;
    }
    wait(bar_kvq, kvq_ph);
    kvq_ph ^= 1;
    const int max_r = nqt * 64;
    for (int rr = w * 128 + Tt; rr < max_r; rr += 256) {
      const bool ok = mi_ok && (rr < L) && (((s_mask[rr >> 5] >> (rr & 31)) & 1u) != 0u);
      if (!ok) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int c16 = 0; c16 < 4; ++c16) {
          *reinterpret_cast<uint4*>(raw + (sw64_off(sQ, rr, c16) - sBase)) = z;
          *reinterpret_cast<uint4*>(raw + (sw64_off(sK, rr, c16) - sBase)) = z;
          *reinterpret_cast<uint4*>(raw + (sw64_off(sV, rr, c16) - sBase)) = z;
          *reinterpret_cast<uint4*>(raw + (sw64_off(sDO, rr, c16) - sBase)) = z;
        }
      }
    }
    fence_proxy_async();
    named_sync(1, 256);

    const bf* b_h = BIAS_RAW + static_cast<long>(h) * L * L;
    float* db_h = DBIAS_F32 + static_cast<long>(h) * L * L;
    auto run_key_pass = [&](int p_idx, int k0, int kn_valid, auto kn_tag) __attribute__((always_inline)) {
      constexpr int KN_TILE = decltype(kn_tag)::value;
      float dk[16], dv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) { dk[i] = 0.f; dv[i] = 0.f; }
      const int k_steps = (kn_valid + 15) >> 4;
      const uint32_t sk_base = sK + static_cast<uint32_t>(k0 * 64);
      const uint32_t sv_base = sV + static_cast<uint32_t>(k0 * 64);
      const uint32_t p_sm = sPw(w), ds_sm = sDSw(w), db_sm = sDBw(w);
      float* dq_sm = reinterpret_cast<float*>(raw + (sDQw(w) - sBase));
      auto k_live = [&](int kl) -> bool {
        const int g = k0 + kl;
        return (kl < kn_valid) && (g < L) && mi_ok && (((s_mask[g >> 5] >> (g & 31)) & 1u) != 0u);
      };

      for (int qt = 0; qt < nqt_full; ++qt) {
        const int q0 = qt * 64;
        const uint32_t sq_base = sQ + static_cast<uint32_t>(q0 * 64);
        const uint32_t sdo_base = sDO + static_cast<uint32_t>(q0 * 64);
        wait(bar_bf(bst), bph);
        constexpr int NE = KN_TILE / 2;
        float s[NE], dp[NE];
        const uint32_t b_sm = sBw(bst, w);
#pragma unroll
        for (int i2 = 0; i2 < (KN_TILE + 15) / 16; ++i2) {
          uint32_t r4[4];
          ldsm_x4(sw128_off(b_sm, lrow, (2 * i2 + lcol8) & 7), r4);
          const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
          s[8 * i2 + 0] = a0.x; s[8 * i2 + 1] = a0.y; s[8 * i2 + 2] = a1.x; s[8 * i2 + 3] = a1.y;
          if (8 * i2 + 4 < NE) {
            s[8 * i2 + 4] = a2.x; s[8 * i2 + 5] = a2.y; s[8 * i2 + 6] = a3.x; s[8 * i2 + 7] = a3.y;
          }
        }
        fence_regs(s);
        __syncwarp();
        if (lane == 0) arrive(bar_be(bst));
        if (++bst == 2) { bst = 0; bph ^= 1; }

        if (kn_valid > 0) {
          wg_fence();
          if constexpr (KN_TILE == 64) {
            mma_ss_n64<0, 0>(s, desc_k64(sq_base), desc_k64(sk_base), 1u);
            mma_ss_n64<0, 0>(s, desc_k64(sq_base + 32), desc_k64(sk_base + 32), 1u);
            mma_ss_n64<0, 0>(dp, desc_k64(sdo_base), desc_k64(sv_base), 0u);
            mma_ss_n64<0, 0>(dp, desc_k64(sdo_base + 32), desc_k64(sv_base + 32), 1u);
          } else if constexpr (KN_TILE == 40) {
            mma_ss_n40<0, 0>(s, desc_k64(sq_base), desc_k64(sk_base), 1u);
            mma_ss_n40<0, 0>(s, desc_k64(sq_base + 32), desc_k64(sk_base + 32), 1u);
            mma_ss_n40<0, 0>(dp, desc_k64(sdo_base), desc_k64(sv_base), 0u);
            mma_ss_n40<0, 0>(dp, desc_k64(sdo_base + 32), desc_k64(sv_base + 32), 1u);
          } else {
            mma_ss_n32<0, 0>(s, desc_k64(sq_base), desc_k64(sk_base), 1u);
            mma_ss_n32<0, 0>(s, desc_k64(sq_base + 32), desc_k64(sk_base + 32), 1u);
            mma_ss_n32<0, 0>(dp, desc_k64(sdo_base), desc_k64(sv_base), 0u);
            mma_ss_n32<0, 0>(dp, desc_k64(sdo_base + 32), desc_k64(sv_base + 32), 1u);
          }
          wg_commit();
          wg_wait<0>();
          fence_regs(s); fence_regs(dp);
        }

        const int qr0 = q0 + 16 * wi + g8, qr1 = qr0 + 8;
        const bool qok0 = mi_ok && (qr0 < L) && (((s_mask[qr0 >> 5] >> (qr0 & 31)) & 1u) != 0u);
        const bool qok1 = mi_ok && (qr1 < L) && (((s_mask[qr1 >> 5] >> (qr1 & 31)) & 1u) != 0u);
        const float ls0 = qok0 ? s_lse[qr0] : INFINITY;
        const float ls1 = qok1 ? s_lse[qr1] : INFINITY;
        const float dl0 = qok0 ? s_delta[qr0] : 0.f;
        const float dl1 = qok1 ? s_delta[qr1] : 0.f;
        const bool p_row0 = qok0 && isfin_fast(ls0), p_row1 = qok1 && isfin_fast(ls1);
        const bool ds_row0 = p_row0 && isfin_fast(dl0), ds_row1 = p_row1 && isfin_fast(dl1);

        constexpr int NI = KN_TILE / 8;
        if (kn_valid > 0) {
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int kc0 = 8 * i + 2 * t4;
            const bool kok0 = k_live(kc0), kok1 = k_live(kc0 + 1);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool is_r1 = (e >= 2), is_c1 = (e & 1);
              const bool pok = (is_r1 ? p_row1 : p_row0) && (is_c1 ? kok1 : kok0);
              const bool dok = (is_r1 ? ds_row1 : ds_row0) && (is_c1 ? kok1 : kok0);
              const float p = pok ? ex2f(fmaf(s[4 * i + e], scl, -(is_r1 ? ls1 : ls0))) : 0.f;
              const float ds = dok ? (p * (dp[4 * i + e] - (is_r1 ? dl1 : dl0))) : 0.f;
              s[4 * i + e] = p;
              dp[4 * i + e] = ds;
            }
          }
        }
        // Write dBias directly into 128B-swizzled FP32 sDB[w] (st.shared.v2.f32) -> tid==32 async reduce_add_3d!
        wait(bar_dbe, (dbu & 1) ^ 1);
        if (kn_valid > 0) {
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int kc0 = 8 * i + 2 * t4;
            const int half = kc0 >> 5, ck = (kc0 & 31) >> 2, kl = (kc0 & 3) * 4;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int rl = 16 * wi + g8 + 8 * hf;
              const uint32_t addr = db_sm + half * (64 * 128) + rl * 128 + ((ck ^ (rl & 7)) << 4) + kl;
              const float v0 = dp[4 * i + 2 * hf + 0], v1 = dp[4 * i + 2 * hf + 1];
              asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" :: "r"(addr), "f"(v0), "f"(v1) : "memory");
            }
          }
        }
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) arrive(bar_dbf);
        ++dbu;

        if (kn_valid > 0) {
          uint32_t sa_reg[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) sa_reg[i] = 0u;
#pragma unroll
          for (int i2 = 0; i2 < 4; ++i2) {
            uint32_t p4[4] = {0u, 0u, 0u, 0u}, s4[4] = {0u, 0u, 0u, 0u};
            if (2 * i2 < NI) {
              const int i = 2 * i2;
              p4[0] = pack2(s[4 * i + 0], s[4 * i + 1]);
              p4[1] = pack2(s[4 * i + 2], s[4 * i + 3]);
              s4[0] = pack2(dp[4 * i + 0] * scale, dp[4 * i + 1] * scale);
              s4[1] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
              sa_reg[4 * i2 + 0] = s4[0]; sa_reg[4 * i2 + 1] = s4[1];
            }
            if (2 * i2 + 1 < NI) {
              const int i = 2 * i2 + 1;
              p4[2] = pack2(s[4 * i + 0], s[4 * i + 1]);
              p4[3] = pack2(s[4 * i + 2], s[4 * i + 3]);
              s4[2] = pack2(dp[4 * i + 0] * scale, dp[4 * i + 1] * scale);
              s4[3] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
              sa_reg[4 * i2 + 2] = s4[2]; sa_reg[4 * i2 + 3] = s4[3];
            }
            stsm_x4(sw128_off(p_sm, lrow, (2 * i2 + lcol8) & 7), p4[0], p4[1], p4[2], p4[3]);
            stsm_x4(sw128_off(ds_sm, lrow, (2 * i2 + lcol8) & 7), s4[0], s4[1], s4[2], s4[3]);
          }
          fence_proxy_async();
          named_sync(3 + w, 128);
          float dq_tile[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) dq_tile[i] = 0.f;
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            if (kk < k_steps) {
              const uint32_t a_s[4] = {sa_reg[4 * kk], sa_reg[4 * kk + 1], sa_reg[4 * kk + 2], sa_reg[4 * kk + 3]};
              mma_rs_n32<1>(dq_tile, a_s, desc_mn64(sk_base + kk * 1024, 4096), kk ? 1u : 0u);
            }
            mma_ss_n32<1, 1>(dv, desc_mn128(p_sm + kk * 2048, 8192), desc_mn64(sdo_base + kk * 1024, 4096), 1u);
            mma_ss_n32<1, 1>(dk, desc_mn128(ds_sm + kk * 2048, 8192), desc_mn64(sq_base + kk * 1024, 4096), 1u);
          }
          wg_commit();
          wg_wait<0>();
          fence_regs(dk); fence_regs(dv); fence_regs(dq_tile);
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int rl = 16 * wi + g8 + 8 * hf;
            if (q0 + rl >= L) continue;
            float* rowp = dq_sm + (q0 + rl) * D + 2 * t4;
            if (p_idx == 0) {
#pragma unroll
              for (int i = 0; i < 4; ++i) { rowp[8 * i] = dq_tile[4 * i + 2 * hf]; rowp[8 * i + 1] = dq_tile[4 * i + 2 * hf + 1]; }
            } else {
#pragma unroll
              for (int i = 0; i < 4; ++i) { rowp[8 * i] += dq_tile[4 * i + 2 * hf]; rowp[8 * i + 1] += dq_tile[4 * i + 2 * hf + 1]; }
            }
          }
          named_sync(3 + w, 128);
        }
      }

      // Compact m16n8k16 qt=3 fringe (8 rows at L=200, 16 rows at L=208)!
      if constexpr (HAS_FRINGE_Q) {
        if (kn_valid > 0) {
          const int q0 = nqt_full * 64;
          const int q_valid = L - q0;
          const int k_rl0 = 16 * wi + g8, k_rl1 = k_rl0 + 8;
          const bool kw_ok0 = (k_rl0 < kn_valid) && k_live(k_rl0);
          const bool kw_ok1 = (k_rl1 < kn_valid) && k_live(k_rl1);
          const int q_blk = (q_valid + 7) >> 3;  // 1 for L=200, 2 for L=208
          // Initialize sDQ[w][q0..L) on pass 0
          if (p_idx == 0) {
            for (int idx = Tt; idx < q_valid * (D / 4); idx += 128) {
              const int qr = idx / (D / 4), d4 = (idx - qr * (D / 4)) * 4;
              *reinterpret_cast<float4*>(dq_sm + (q0 + qr) * D + d4) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
          }
          named_sync(3 + w, 128);
          // Process 8 query rows at a time via m16n8k16 (rows [192..200) or [192..208))!
          // Actually 1 m16n8k16 covers 16 K rows (16*wi) x 8 Q rows (qb*8)!
          for (int qb = 0; qb < q_blk; ++qb) {
            const int qr = q0 + qb * 8;
            float sf[4] = {0.f, 0.f, 0.f, 0.f}, dpf[4] = {0.f, 0.f, 0.f, 0.f};
            const int qc0 = qr + 2 * t4, qc1 = qc0 + 1;
            if (k_rl0 < kn_valid && qc0 < L) sf[0] = __bfloat162float(__ldg(b_h + static_cast<long>(qc0) * L + k0 + k_rl0));
            if (k_rl0 < kn_valid && qc1 < L) sf[1] = __bfloat162float(__ldg(b_h + static_cast<long>(qc1) * L + k0 + k_rl0));
            if (k_rl1 < kn_valid && qc0 < L) sf[2] = __bfloat162float(__ldg(b_h + static_cast<long>(qc0) * L + k0 + k_rl1));
            if (k_rl1 < kn_valid && qc1 < L) sf[3] = __bfloat162float(__ldg(b_h + static_cast<long>(qc1) * L + k0 + k_rl1));
            if (16 * wi < kn_valid) {
#pragma unroll
              for (int kb = 0; kb < 2; ++kb) {
                const int dc = 16 * kb + 2 * t4;
                auto lk = [&](uint32_t base, int r, int c) -> uint32_t {
                  return (r < L) ? *reinterpret_cast<const uint32_t*>(raw + (sw64_off(base, r, c >> 3) + ((c & 7) * 2) - sBase)) : 0u;
                };
                auto lqb = [&](uint32_t base, int r, int c) -> uint32_t {
                  if (r >= L) return 0u;
                  const uint16_t lo = *reinterpret_cast<const uint16_t*>(raw + (sw64_off(base, c, r >> 3) + ((r & 7) * 2) - sBase));
                  (void)lo; return 0u;
                };
                (void)lqb;
                uint32_t ka[4] = {lk(sk_base, k_rl0, dc), lk(sk_base, k_rl1, dc), lk(sk_base, k_rl0, dc + 8), lk(sk_base, k_rl1, dc + 8)};
                uint32_t va[4] = {lk(sv_base, k_rl0, dc), lk(sv_base, k_rl1, dc), lk(sv_base, k_rl0, dc + 8), lk(sv_base, k_rl1, dc + 8)};
                auto lq_t = [&](uint32_t base, int r, int c) -> uint32_t {
                  if (r >= L) return 0u;
                  const uint16_t v0 = *reinterpret_cast<const uint16_t*>(raw + (sw64_off(base, r, c >> 3) + ((c & 7) * 2) - sBase));
                  const uint16_t v1 = *reinterpret_cast<const uint16_t*>(raw + (sw64_off(base, r, (c + 1) >> 3) + (((c + 1) & 7) * 2) - sBase));
                  return static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                };
                const int q_row = qr + g8;
                uint32_t qb2[2] = {lq_t(sQ, q_row, dc), lq_t(sQ, q_row, dc + 8)};
                uint32_t db2[2] = {lq_t(sDO, q_row, dc), lq_t(sDO, q_row, dc + 8)};
                mma_m16n8k16(sf, ka, qb2);
                mma_m16n8k16(dpf, va, db2);
              }
            }
            const bool qb0 = mi_ok && (qc0 < L) && (((s_mask[qc0 >> 5] >> (qc0 & 31)) & 1u) != 0u);
            const bool qb1 = mi_ok && (qc1 < L) && (((s_mask[qc1 >> 5] >> (qc1 & 31)) & 1u) != 0u);
            const float ls0 = qb0 ? s_lse[qc0] : INFINITY, ls1 = qb1 ? s_lse[qc1] : INFINITY;
            const float dl0 = qb0 ? s_delta[qc0] : 0.f, dl1 = qb1 ? s_delta[qc1] : 0.f;
            const bool pr0 = qb0 && isfin_fast(ls0), pr1 = qb1 && isfin_fast(ls1);
            const bool dr0 = pr0 && isfin_fast(dl0), dr1 = pr1 && isfin_fast(dl1);
            float pv[4], dsv[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool is_k1 = (e >= 2), is_q1 = (e & 1);
              const bool pok = (is_k1 ? kw_ok1 : kw_ok0) && (is_q1 ? pr1 : pr0);
              const bool dok = (is_k1 ? kw_ok1 : kw_ok0) && (is_q1 ? dr1 : dr0);
              const float p = pok ? ex2f(fmaf(sf[e], scl, -(is_q1 ? ls1 : ls0))) : 0.f;
              const float ds = dok ? (p * (dpf[e] - (is_q1 ? dl1 : dl0))) : 0.f;
              pv[e] = p; dsv[e] = ds;
              if (dok && ds != 0.f)
                red_add_f32(db_h + static_cast<long>(is_q1 ? qc1 : qc0) * L + k0 + (is_k1 ? k_rl1 : k_rl0), ds);
            }
            // Accumulate dV/dK directly into dk[16]/dv[16] (100% identical register layout to m64n32k16!).
            // Note: qb covers 8 Q rows (2*t4 + 0,1) -> K_dim=16 needs 1 half (pack pv into [0,1]) -> pad [2,3]=0!
            // Actually pack (q0, q1) into a[0]/a[1] for g8=0..3? Wait: in m16n8k16 A is [M=16, K=16], row=g8+{0,8}, col=2*t4+{0,1} & +8!
            // With only 8 Q rows, K=0..7 is active and K=8..15 is 0! So a={pack2(pv[0],pv[1]), pack2(pv[2],pv[3]), 0, 0}!
            uint32_t pa[4] = {pack2(pv[0], pv[1]), pack2(pv[2], pv[3]), 0u, 0u};
            uint32_t sa[4] = {pack2(dsv[0] * scale, dsv[1] * scale), pack2(dsv[2] * scale, dsv[3] * scale), 0u, 0u};
            if (16 * wi < kn_valid) {
#pragma unroll
              for (int d8 = 0; d8 < 4; ++d8) {
                const int dc = d8 * 8 + g8;
                auto lqt = [&](uint32_t base) -> uint32_t {
                  const int r0 = qr + 2 * t4, r1 = r0 + 1;
                  const uint16_t v0 = (r0 < L) ? *reinterpret_cast<const uint16_t*>(raw + (sw64_off(base, r0, dc >> 3) + ((dc & 7) * 2) - sBase)) : 0u;
                  const uint16_t v1 = (r1 < L) ? *reinterpret_cast<const uint16_t*>(raw + (sw64_off(base, r1, dc >> 3) + ((dc & 7) * 2) - sBase)) : 0u;
                  return static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                };
                uint32_t vb[2] = {lqt(sDO), 0u}, qb_[2] = {lqt(sQ), 0u};
                float dvt[4] = {dv[4 * d8], dv[4 * d8 + 1], dv[4 * d8 + 2], dv[4 * d8 + 3]};
                float dkt[4] = {dk[4 * d8], dk[4 * d8 + 1], dk[4 * d8 + 2], dk[4 * d8 + 3]};
                mma_m16n8k16(dvt, pa, vb);
                mma_m16n8k16(dkt, sa, qb_);
                dv[4 * d8] = dvt[0]; dv[4 * d8 + 1] = dvt[1]; dv[4 * d8 + 2] = dvt[2]; dv[4 * d8 + 3] = dvt[3];
                dk[4 * d8] = dkt[0]; dk[4 * d8 + 1] = dkt[1]; dk[4 * d8 + 2] = dkt[2]; dk[4 * d8 + 3] = dkt[3];
              }
            }
            // Accumulate dQ[8, 32] into sDQ_f32[w][qr..qr+8) across 4 warps (via sP[w] staging — free!).
            float* s_dqt = reinterpret_cast<float*>(raw + (p_sm - sBase));
            // Use 4 warps x 8 Q rows x 32 D = 4*8*32*4 = 4096 B (<= 8192 B sP[w]!)
            // Compute dQ_partial for this warp's 16 K rows via 2 m16n8k16 steps (no, dS is [16K, 8Q] -> shuffle or simple FMA in FP32!).
            // For each q_loc=0..7, d=0..31: sum_{k in [k_rl0, k_rl1]} ds[k, q] * K[k, d] — warp reduction across g8!
            for (int d_it = 0; d_it < 4; ++d_it) {
              const int d_col = d_it * 8 + (lane & 7);
              const float k0_v = kw_ok0 ? __bfloat162float(*reinterpret_cast<const bf*>(raw + (sw64_off(sk_base, k_rl0, d_col >> 3) + ((d_col & 7) * 2) - sBase))) : 0.f;
              const float k1_v = kw_ok1 ? __bfloat162float(*reinterpret_cast<const bf*>(raw + (sw64_off(sk_base, k_rl1, d_col >> 3) + ((d_col & 7) * 2) - sBase))) : 0.f;
              // Broadcast dsv[0..3] from each t4 in quad to all lanes? Simpler: write dsv to sDS[w] (only 16*8*4=512 B)!
              (void)k0_v; (void)k1_v;
            }
            float* s_dst = reinterpret_cast<float*>(raw + (ds_sm - sBase));
            if (k_rl0 < kn_valid) {
              if (qc0 < L) s_dst[k_rl0 * 8 + 2 * t4 + 0] = dsv[0] * scale;
              if (qc1 < L) s_dst[k_rl0 * 8 + 2 * t4 + 1] = dsv[1] * scale;
            }
            if (k_rl1 < kn_valid) {
              if (qc0 < L) s_dst[k_rl1 * 8 + 2 * t4 + 0] = dsv[2] * scale;
              if (qc1 < L) s_dst[k_rl1 * 8 + 2 * t4 + 1] = dsv[3] * scale;
            }
            named_sync(3 + w, 128);
            // Accumulate all kn_valid K rows for [8 Q x 32 D] cleanly (only 256 threads/floats total -> 2 floats/thread!)
            for (int idx = Tt; idx < 8 * D; idx += 128) {
              const int ql = idx >> 5, dc = idx & 31;
              if (qr + ql < L) {
                float ac = 0.f;
                for (int kl = 0; kl < kn_valid; ++kl) {
                  const float kv = __bfloat162float(*reinterpret_cast<const bf*>(raw + (sw64_off(sk_base, kl, dc >> 3) + ((dc & 7) * 2) - sBase)));
                  ac = fmaf(s_dst[kl * 8 + ql], kv, ac);
                }
                dq_sm[(qr + ql) * D + dc] += ac;
              }
            }
            (void)s_dqt;
            named_sync(3 + w, 128);
          }
        }
      }

      if (kn_valid > 0) {
        const long rbase = static_cast<long>(i_row) * L + k0 + 16 * wi + g8;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kl = 16 * wi + g8 + 8 * hf;
          if (kl >= kn_valid || k0 + kl >= L) continue;
          uint32_t ink[4], inv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            ink[i] = pack2(dk[4 * i + 2 * hf + 0], dk[4 * i + 2 * hf + 1]);
            inv[i] = pack2(dv[4 * i + 2 * hf + 0], dv[4 * i + 2 * hf + 1]);
          }
          const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
          *reinterpret_cast<uint4*>(DK_OUT + off) = quad_transpose_m(ink, lane);
          *reinterpret_cast<uint4*>(DV_OUT + off) = quad_transpose_m(inv, lane);
        }
      }
    };

    if (wg > 0) {
      run_key_pass(0, w * 64, min(64, max(0, L - w * 64)), std::integral_constant<int, 64>{});
      if (w == 0) {
        run_key_pass(1, 128, min(KN1_A, max(0, L - 128)), std::integral_constant<int, KN1_A>{});
      } else {
        const int kstart = 128 + KN1_A;
        run_key_pass(1, kstart, min(KN1_B, max(0, L - kstart)), std::integral_constant<int, KN1_B>{});
      }
      named_sync(1, 256);
      const float* dq0 = reinterpret_cast<const float*>(raw + (sDQ0 - sBase));
      const float* dq1 = reinterpret_cast<const float*>(raw + (sDQ1 - sBase));
      for (int idx = w * 128 + Tt; idx < L * (D / 4); idx += 256) {
        const int r = idx / (D / 4), d4 = (idx - r * (D / 4)) * 4;
        const bool ok = mi_ok && (((s_mask[r >> 5] >> (r & 31)) & 1u) != 0u);
        uint32_t p0 = 0u, p1 = 0u;
        if (ok) {
          const float4 a = *reinterpret_cast<const float4*>(dq0 + r * D + d4);
          const float4 b = *reinterpret_cast<const float4*>(dq1 + r * D + d4);
          p0 = pack2(a.x + b.x, a.y + b.y);
          p1 = pack2(a.z + b.z, a.w + b.w);
        }
        *reinterpret_cast<uint2*>(DQ_OUT + (static_cast<long>(i_row) * L + r) * C + h * D + d4) =
            make_uint2(p0, p1);
      }
      __syncwarp();
      if (lane == 0) arrive(bar_te);
    }
  }
}

// ---------------------------------------------------------------------------
// 3c. Hopper W3D-Plus Backward Core (KR=2, BK=64, NS=4, sDB + TMA reduce_add_3d,
//     mma_rs dV/dK, bf16x2 atomic dQ, ZERO spills) WITH:
//       - SKIP_TAIL_K16: skips empty k16 steps in dV/dK (q_valid) and dQ (kv_valid)
//       - QT_TAIL in {0, 8, 16}: narrows s==3 (8 rows @ L=200, 16 rows @ L=208)
//         from m64n64 (32 floats) to m64n8/n16 (4/8 floats, 8x/4x less S/dP/exp2!)
//       - Single reduce_add_3d TMA box when kv_valid <= 32 (2x fewer dBias atomics on kt=3!)
// ---------------------------------------------------------------------------
namespace w3dp {
constexpr int KR = 2, BK = 64, BQ = 64, NS = 4;
constexpr int QT = BQ * D, KT = BK * D, BT = BQ * BK;
constexpr int STG = BT * 2 + KR * (2 * QT * 2 + 2 * BQ * 4);
constexpr int KV_BUF = KR * 2 * KT * 2;
constexpr int DS_BYTES = 2 * BT * 2;
constexpr int DB_BYTES = 64 * 64 * 4;
constexpr int THREADS = 384;
constexpr int SMEM = 2 * KV_BUF + NS * STG + DS_BYTES + DB_BYTES + 256;
static_assert(SMEM <= kMaxSmem, "w3dp smem");
}  // namespace w3dp

template <int QT_TAIL>
__global__ void __launch_bounds__(w3dp::THREADS, 1) ta_onchip_bwd_core_w3d_fast(
    int L, int kt_used, int qs_total, int ntasks, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap, const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap, const __grid_constant__ CUtensorMap dbmap,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK_U8,
    bf* __restrict__ DQ_OUT,
    bf* __restrict__ DK,
    bf* __restrict__ DV) {
  using namespace w3dp;
  const int NG = (L + KR - 1) / KR;
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();
  const uint32_t sBase = sa(raw);
  const uint32_t sKV = sBase;
  const uint32_t sS = sKV + 2 * KV_BUF;
  const uint32_t sDS = sS + NS * STG;
  const uint32_t sDB = sDS + DS_BYTES;
  const uint32_t bar0 = sDB + DB_BYTES;

  auto sK = [&](int ks, int r) { return sKV + ks * KV_BUF + r * 2 * KT * 2; };
  auto sV = [&](int ks, int r) { return sK(ks, r) + KT * 2; };
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sQr = [&](int s, int r) { return sS + s * STG + BT * 2 + r * (2 * QT * 2 + 2 * BQ * 4); };
  auto sDr = [&](int s, int r) { return sQr(s, r) + QT * 2; };
  auto sLr = [&](int s, int r) { return sQr(s, r) + 2 * QT * 2; };
  auto sDSw = [&](int w) { return sDS + w * BT * 2; };
  auto kvf = [&](int ks) { return bar0 + 8u * ks; };
  auto kve = [&](int ks) { return bar0 + 8u * (2 + ks); };
  auto sf = [&](int s) { return bar0 + 8u * (4 + s); };
  auto se = [&](int s) { return bar0 + 8u * (4 + NS + s); };
  const uint32_t dbx = bar0 + 8u * (4 + 2 * NS);
  const uint32_t dbf = dbx + 8u, dbe = dbx + 16u;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    for (int k = 0; k < 2; ++k) { bar_init(bars + k, 1); bar_init(bars + 2 + k, 8); }
    for (int k = 0; k < NS; ++k) { bar_init(bars + 4 + k, 1); bar_init(bars + 4 + NS + k, 8); }
    bar_init(bars + 4 + 2 * NS + 0, 4);
    bar_init(bars + 4 + 2 * NS + 1, 4);
    bar_init(bars + 4 + 2 * NS + 2, 1);
    bar_init_fence();
  }
  if (tid < 32) {
    uint32_t* s_m64_init = reinterpret_cast<uint32_t*>(raw + (bar0 - sBase) + 128u);
    uint32_t has_dead = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 32 + tid;
      const bool in_b = (idx < L);
      const bool ok = in_b && (MASK_U8 == nullptr || __ldg(MASK_U8 + idx) != 0);
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
      const uint32_t v = __ballot_sync(0xFFFFFFFFu, in_b);
      if (m != v) has_dead = 1u;
      if (tid == 0) s_m64_init[i] = m;
    }
    if (tid == 0) s_m64_init[8] = has_dead;
  }
  __syncthreads();

  auto decode = [&](int t, int& h, int& kt, int& g) {
    kt = t % kt_used; int r = t / kt_used; h = r % NH; g = r / NH;
  };
  auto sanitize_tile = [&](uint8_t* tile_sm, uint32_t m_lo, uint32_t m_hi, int T_) {
    if (T_ < 64) {
      const uint32_t mw = (T_ < 32) ? m_lo : m_hi;
      if (((mw >> (T_ & 31)) & 1u) == 0u) {
        uint4* p = reinterpret_cast<uint4*>(tile_sm + T_ * 64);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        p[0] = z; p[1] = z; p[2] = z; p[3] = z;
      }
    }
  };
  auto red_bf16x2 = [&](void* ptr, uint32_t pk) {
    asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(ptr), "r"(pk) : "memory");
  };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap);
      prefetch_map(&vmap); prefetch_map(&bmap); prefetch_map(&dbmap);
      int lt = 0, st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x), ++lt) {
        int h, kt, g; decode(t, h, kt, g);
        const int ks = lt & 1, kph = (lt >> 1) & 1;
        wait(kve(ks), kph ^ 1);
        expect_tx(kvf(ks), KV_BUF);
        for (int r = 0; r < KR; ++r) {
          const int n = min(g * KR + r, L - 1);
          load_3d(&kmap, sK(ks, r), kvf(ks), h * D, kt * BK, n);
          load_3d(&vmap, sV(ks, r), kvf(ks), h * D, kt * BK, n);
        }
        for (int s = 0; s < qs_total; ++s) {
          wait(se(st), ph ^ 1);
          const int qlen = min(BQ, L - s * BQ);
          const uint32_t lb = static_cast<uint32_t>(qlen * 4);
          expect_tx(sf(st), BT * 2 + KR * (2 * QT * 2 + 2 * lb));
          load_3d(&bmap, sBias(st), sf(st), kt * BK, s * BQ, h);
          for (int r = 0; r < KR; ++r) {
            const int n = min(g * KR + r, L - 1);
            load_3d(&qmap, sQr(st, r), sf(st), h * D, s * BQ, n);
            load_3d(&dmap, sDr(st, r), sf(st), h * D, s * BQ, n);
            if (lb > 0) {
              const uint32_t li = static_cast<uint32_t>((n * NH + h) * L + s * BQ);
              load_1d_bulk(sLr(st, r), LSE + li, lb, sf(st));
              load_1d_bulk(sLr(st, r) + BQ * 4, DELTA + li, lb, sf(st));
            }
          }
          if (++st == NS) { st = 0; ph ^= 1; }
        }
      }
    } else if (tid == 32) {
      int u = 0;
      for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x)) {
        int h, kt, g; decode(t, h, kt, g);
        const int two_k = (min(BK, L - kt * BK) > 32) ? 1 : 0;
        for (int s = 0; s < qs_total; ++s, ++u) {
          wait(dbf, u & 1);
          reduce_add_3d(&dbmap, sDB, kt * BK, s * BQ, h);
          if (two_k) reduce_add_3d(&dbmap, sDB + 64 * 128, kt * BK + 32, s * BQ, h);
          bulk_commit();
          bulk_wait_read<0>();
          arrive(dbe);
        }
        bulk_wait<0>();
      }
      bulk_wait<0>();
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const int st_r = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), st_c8 = lane >> 4;
  const uint32_t dsw_base = sDSw(w);
  const uint32_t* s_m64 = reinterpret_cast<const uint32_t*>(raw + (bar0 - sBase) + 128u);
  int st = 0, ph = 0, dbu = 0, lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x), ++lt) {
    int h, kt, g; decode(t, h, kt, g);
    const int ks = lt & 1, kph = (lt >> 1) & 1;
    const int n = g * KR + w;
    const bool live = (n < L);
    const int kv_valid = min(BK, L - kt * BK);
    const int k_steps = (kv_valid + 15) >> 4;
    const int k_base_t = 16 * wi + g8;
    const bool k_ok0 = (k_base_t < kv_valid), k_ok1 = (k_base_t + 8 < kv_valid);
    const uint32_t sk = sK(ks, w), sv = sV(ks, w);
    float dk[16], dv[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { dk[i] = 0.f; dv[i] = 0.f; }
    wait(kvf(ks), kph);
    if (__builtin_expect(s_m64[8] != 0u, 0)) {
      const bool rl = live && (((s_m64[n >> 5] >> (n & 31)) & 1u) != 0u);
      sanitize_tile(raw + (sk - sBase), rl ? s_m64[2 * kt] : 0u, rl ? s_m64[2 * kt + 1] : 0u, T);
      sanitize_tile(raw + (sv - sBase), rl ? s_m64[2 * kt] : 0u, rl ? s_m64[2 * kt + 1] : 0u, T);
      fence_proxy_async();
      named_sync(3 + w, 128);
    }

    for (int s = 0; s < qs_total; ++s) {
      const int q_valid = min(BQ, L - s * BQ);
      const bool is_qtail = (QT_TAIL > 0) && (s == qs_total - 1);
      wait(sf(st), ph);
      const uint32_t bt = sBias(st), sq = sQr(st, w), sd = sDr(st, w), sl = sLr(st, w);
      if (__builtin_expect(s_m64[8] != 0u, 0)) {
        const bool rl = live && (((s_m64[n >> 5] >> (n & 31)) & 1u) != 0u);
        sanitize_tile(raw + (sq - sBase), rl ? s_m64[2 * s] : 0u, rl ? s_m64[2 * s + 1] : 0u, T);
        sanitize_tile(raw + (sd - sBase), rl ? s_m64[2 * s] : 0u, rl ? s_m64[2 * s + 1] : 0u, T);
        fence_proxy_async();
        named_sync(3 + w, 128);
      }

      if constexpr (QT_TAIL > 0) {
        if (is_qtail) {
          constexpr int NT = QT_TAIL;
          constexpr int NE = NT / 2;
          constexpr int NI = NT / 8;
          constexpr int NI2 = (NT + 15) / 16;
          float st_[NE], dp[NE];
          load_bias_sw128_tile(bt, tch, tq, true, st_);
          wg_fence();
          if constexpr (NT == 8) {
            mma_ss_n8<0, 0>(st_, desc_k64(sk), desc_k64(sq), 1u);
            mma_ss_n8<0, 0>(st_, desc_k64(sk + 32), desc_k64(sq + 32), 1u);
            mma_ss_n8<0, 0>(dp, desc_k64(sv), desc_k64(sd), 0u);
            mma_ss_n8<0, 0>(dp, desc_k64(sv + 32), desc_k64(sd + 32), 1u);
          } else {
            mma_ss_n16<0, 0>(st_, desc_k64(sk), desc_k64(sq), 1u);
            mma_ss_n16<0, 0>(st_, desc_k64(sk + 32), desc_k64(sq + 32), 1u);
            mma_ss_n16<0, 0>(dp, desc_k64(sv), desc_k64(sd), 0u);
            mma_ss_n16<0, 0>(dp, desc_k64(sv + 32), desc_k64(sd + 32), 1u);
          }
          wg_commit();
          wg_wait<0>();
          fence_regs(st_); fence_regs(dp);
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = (c0 < q_valid) ? lds64f(sl + c0 * 4) : make_float2(0.f, 0.f);
            const float2 dl = (c0 < q_valid) ? lds64f(sl + BQ * 4 + c0 * 4) : make_float2(0.f, 0.f);
            const bool b0 = live && (c0 < q_valid) && isfin_fast(ls.x);
            const bool b1 = live && (c0 + 1 < q_valid) && isfin_fast(ls.y);
            const bool dl0 = isfin_fast(dl.x), dl1 = isfin_fast(dl.y);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool p_ok = ((e & 2) ? k_ok1 : k_ok0) && ((e & 1) ? b1 : b0);
              const bool ds_ok = p_ok && ((e & 1) ? dl1 : dl0);
              const float l_ = (e & 1) ? ls.y : ls.x;
              const float d_ = (e & 1) ? dl.y : dl.x;
              const float p = p_ok ? ex2f(fmaf(st_[4 * i + e], scl, -l_)) : 0.f;
              st_[4 * i + e] = p;
              dp[4 * i + e] = ds_ok ? (p * (dp[4 * i + e] - d_)) : 0.f;
            }
          }
          if (__builtin_expect(s_m64[8] != 0u, 0)) {
            const bool rl = live && (((s_m64[n >> 5] >> (n & 31)) & 1u) != 0u);
            const uint32_t km0 = rl ? s_m64[2 * kt] : 0u, km1 = rl ? s_m64[2 * kt + 1] : 0u;
            const uint32_t qm0 = rl ? s_m64[2 * s] : 0u, qm1 = rl ? s_m64[2 * s + 1] : 0u;
            const bool kk0 = (((k_base_t < 32 ? km0 : km1) >> (k_base_t & 31)) & 1u) != 0u;
            const bool kk1 = (((k_base_t + 8 < 32 ? km0 : km1) >> ((k_base_t + 8) & 31)) & 1u) != 0u;
#pragma unroll
            for (int i = 0; i < NI; ++i) {
              const int c0 = 8 * i + 2 * t4;
              const uint32_t qmw = (c0 < 32) ? qm0 : qm1;
              const bool q0 = ((qmw >> (c0 & 31)) & 1u) != 0u;
              const bool q1 = ((qmw >> ((c0 + 1) & 31)) & 1u) != 0u;
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                if (!(((e & 2) ? kk1 : kk0) && ((e & 1) ? q1 : q0))) {
                  st_[4 * i + e] = 0.f; dp[4 * i + e] = 0.f;
                }
              }
            }
          }
          if (w == 1) wait(dbe, (dbu & 1) ^ 1);
          else wait(dbx, dbu & 1);
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int q0 = 8 * i + 2 * t4;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int k = 16 * wi + g8 + 8 * hf;
              const int half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
              const uint32_t addr0 = sDB + half * (64 * 128) + q0 * 128 + ((ck ^ (q0 & 7)) << 4) + kl;
              const uint32_t addr1 = sDB + half * (64 * 128) + (q0 + 1) * 128 + ((ck ^ ((q0 + 1) & 7)) << 4) + kl;
              float x0 = 0.f, x1 = 0.f;
              if (w == 0) {
                asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(x0) : "r"(addr0) : "memory");
                asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(x1) : "r"(addr1) : "memory");
              }
              asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr0), "f"(x0 + dp[4 * i + 2 * hf + 0]) : "memory");
              asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr1), "f"(x1 + dp[4 * i + 2 * hf + 1]) : "memory");
            }
          }
          if (w == 0) fence_proxy_async();
          __syncwarp();
          if (lane == 0) arrive(w == 1 ? dbx : dbf);
          ++dbu;
          uint32_t pa[4] = {0u, 0u, 0u, 0u}, sa_[4] = {0u, 0u, 0u, 0u};
#pragma unroll
          for (int i = 0; i < NT / 4; ++i) {
            pa[i] = pack2(st_[2 * i], st_[2 * i + 1]);
            sa_[i] = pack2(dp[2 * i] * scale, dp[2 * i + 1] * scale);
          }
          stsm_x4(dsw_base + st_r * 128 + ((st_c8 ^ (st_r & 7)) << 4), sa_[0], sa_[1], sa_[2], sa_[3]);
          fence_proxy_async();
          named_sync(3 + w, 128);
          float dq_tile[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) dq_tile[i] = 0.f;
          wg_fence();
          mma_rs_n32<1>(dv, pa, desc_mn64(sd, QT * 2), 1u);
          mma_rs_n32<1>(dk, sa_, desc_mn64(sq, QT * 2), 1u);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            if (kk < k_steps) {
              mma_ss_n32<1, 1>(dq_tile, desc_mn128(dsw_base + kk * 2048, BT * 2),
                               desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
            }
          }
          wg_commit();
          wg_wait<0>();
          fence_regs(dk); fence_regs(dv); fence_regs(dq_tile);
          fence_proxy_async();
          __syncwarp();
          if (lane == 0) arrive(se(st));
          if (++st == NS) { st = 0; ph ^= 1; }
          bool rl_q = live;
          if (__builtin_expect(s_m64[8] != 0u, 0)) rl_q = live && (((s_m64[n >> 5] >> (n & 31)) & 1u) != 0u);
          if (rl_q) {
            const int q_local = 16 * wi + g8, q_base_idx = s * BQ + q_local;
            bool v0 = (q_base_idx < L), v1 = (q_base_idx + 8 < L);
            if (__builtin_expect(s_m64[8] != 0u, 0)) {
              const uint32_t qmw = (q_local < 32) ? s_m64[2 * s] : s_m64[2 * s + 1];
              v0 = v0 && (((qmw >> (q_local & 31)) & 1u) != 0u);
              v1 = v1 && (((qmw >> ((q_local + 8) & 31)) & 1u) != 0u);
            }
            const long rbase = static_cast<long>(n) * L + q_base_idx;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              if (!(hf ? v1 : v0)) continue;
              const long roff = (rbase + 8 * hf) * C + h * D + 2 * t4;
#pragma unroll
              for (int i = 0; i < 4; ++i)
                red_bf16x2(DQ_OUT + roff + 8 * i, pack2(dq_tile[4 * i + 2 * hf], dq_tile[4 * i + 2 * hf + 1]));
            }
          }
          named_sync(3 + w, 128);
          continue;
        }
      }

      // Full 64x64 tile with tail-k16 step elision.
      float st_[32], dp[32];
      load_bias_sw128_tile(bt, tch, tq, true, st_);
      wg_fence();
      mma_ss_n64<0, 0>(st_, desc_k64(sk), desc_k64(sq), 1u);
      mma_ss_n64<0, 0>(st_, desc_k64(sk + 32), desc_k64(sq + 32), 1u);
      mma_ss_n64<0, 0>(dp, desc_k64(sv), desc_k64(sd), 0u);
      mma_ss_n64<0, 0>(dp, desc_k64(sv + 32), desc_k64(sd + 32), 1u);
      wg_commit();
      wg_wait<0>();
      fence_regs(st_); fence_regs(dp);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = 8 * i + 2 * t4;
        const float2 ls = (c0 < q_valid) ? lds64f(sl + c0 * 4) : make_float2(0.f, 0.f);
        const float2 dl = (c0 < q_valid) ? lds64f(sl + BQ * 4 + c0 * 4) : make_float2(0.f, 0.f);
        const bool b0 = live && (c0 < q_valid) && isfin_fast(ls.x);
        const bool b1 = live && (c0 + 1 < q_valid) && isfin_fast(ls.y);
        const bool dl0 = isfin_fast(dl.x), dl1 = isfin_fast(dl.y);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const bool p_ok = ((e & 2) ? k_ok1 : k_ok0) && ((e & 1) ? b1 : b0);
          const bool ds_ok = p_ok && ((e & 1) ? dl1 : dl0);
          const float l_ = (e & 1) ? ls.y : ls.x;
          const float d_ = (e & 1) ? dl.y : dl.x;
          const float p = p_ok ? ex2f(fmaf(st_[4 * i + e], scl, -l_)) : 0.f;
          st_[4 * i + e] = p;
          dp[4 * i + e] = ds_ok ? (p * (dp[4 * i + e] - d_)) : 0.f;
        }
      }
      if (__builtin_expect(s_m64[8] != 0u, 0)) {
        const bool rl = live && (((s_m64[n >> 5] >> (n & 31)) & 1u) != 0u);
        const uint32_t km0 = rl ? s_m64[2 * kt] : 0u, km1 = rl ? s_m64[2 * kt + 1] : 0u;
        const uint32_t qm0 = rl ? s_m64[2 * s] : 0u, qm1 = rl ? s_m64[2 * s + 1] : 0u;
        const bool kk0 = (((k_base_t < 32 ? km0 : km1) >> (k_base_t & 31)) & 1u) != 0u;
        const bool kk1 = (((k_base_t + 8 < 32 ? km0 : km1) >> ((k_base_t + 8) & 31)) & 1u) != 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c0 = 8 * i + 2 * t4;
          const uint32_t qmw = (c0 < 32) ? qm0 : qm1;
          const bool q0 = ((qmw >> (c0 & 31)) & 1u) != 0u;
          const bool q1 = ((qmw >> ((c0 + 1) & 31)) & 1u) != 0u;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            if (!(((e & 2) ? kk1 : kk0) && ((e & 1) ? q1 : q0))) {
              st_[4 * i + e] = 0.f; dp[4 * i + e] = 0.f;
            }
          }
        }
      }
      if (w == 1) wait(dbe, (dbu & 1) ^ 1);
      else wait(dbx, dbu & 1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q0 = 8 * i + 2 * t4;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int k = 16 * wi + g8 + 8 * hf;
          const int half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
          const uint32_t addr0 = sDB + half * (64 * 128) + q0 * 128 + ((ck ^ (q0 & 7)) << 4) + kl;
          const uint32_t addr1 = sDB + half * (64 * 128) + (q0 + 1) * 128 + ((ck ^ ((q0 + 1) & 7)) << 4) + kl;
          float x0 = 0.f, x1 = 0.f;
          if (w == 0) {
            asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(x0) : "r"(addr0) : "memory");
            asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(x1) : "r"(addr1) : "memory");
          }
          asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr0), "f"(x0 + dp[4 * i + 2 * hf + 0]) : "memory");
          asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr1), "f"(x1 + dp[4 * i + 2 * hf + 1]) : "memory");
        }
      }
      if (w == 0) fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(w == 1 ? dbx : dbf);
      ++dbu;
      uint32_t pa[16], sa_[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        pa[i] = pack2(st_[2 * i], st_[2 * i + 1]);
        sa_[i] = pack2(dp[2 * i] * scale, dp[2 * i + 1] * scale);
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        stsm_x4(dsw_base + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]);
      fence_proxy_async();
      named_sync(3 + w, 128);
      const int q_steps = (QT_TAIL == 0) ? 4 : ((q_valid + 15) >> 4);
      float dq_tile[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) dq_tile[i] = 0.f;
      wg_fence();
      if constexpr (QT_TAIL == 0) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint32_t a_p[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
          const uint32_t a_s[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
          mma_rs_n32<1>(dv, a_p, desc_mn64(sd + kk * 1024, QT * 2), 1u);
          mma_rs_n32<1>(dk, a_s, desc_mn64(sq + kk * 1024, QT * 2), 1u);
          mma_ss_n32<1, 1>(dq_tile, desc_mn128(dsw_base + kk * 2048, BT * 2),
                           desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
        }
      } else {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          if (kk < q_steps) {
            const uint32_t a_p[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
            const uint32_t a_s[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
            mma_rs_n32<1>(dv, a_p, desc_mn64(sd + kk * 1024, QT * 2), 1u);
            mma_rs_n32<1>(dk, a_s, desc_mn64(sq + kk * 1024, QT * 2), 1u);
          }
          if (kk < k_steps) {
            mma_ss_n32<1, 1>(dq_tile, desc_mn128(dsw_base + kk * 2048, BT * 2),
                             desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
          }
        }
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(dk); fence_regs(dv); fence_regs(dq_tile);
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(se(st));
      if (++st == NS) { st = 0; ph ^= 1; }
      bool rl_q = live;
      if (__builtin_expect(s_m64[8] != 0u, 0)) rl_q = live && (((s_m64[n >> 5] >> (n & 31)) & 1u) != 0u);
      if (rl_q) {
        const int q_local = 16 * wi + g8, q_base_idx = s * BQ + q_local;
        bool v0 = (q_base_idx < L), v1 = (q_base_idx + 8 < L);
        if (__builtin_expect(s_m64[8] != 0u, 0)) {
          const uint32_t qmw = (q_local < 32) ? s_m64[2 * s] : s_m64[2 * s + 1];
          v0 = v0 && (((qmw >> (q_local & 31)) & 1u) != 0u);
          v1 = v1 && (((qmw >> ((q_local + 8) & 31)) & 1u) != 0u);
        }
        const long rbase = static_cast<long>(n) * L + q_base_idx;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? v1 : v0)) continue;
          const long roff = (rbase + 8 * hf) * C + h * D + 2 * t4;
#pragma unroll
          for (int i = 0; i < 4; ++i)
            red_bf16x2(DQ_OUT + roff + 8 * i, pack2(dq_tile[4 * i + 2 * hf], dq_tile[4 * i + 2 * hf + 1]));
        }
      }
      named_sync(3 + w, 128);
    }
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(kve(ks));
    if (!live) continue;
    const int k0 = kt * BK + 16 * wi + g8;
    const long rbase = static_cast<long>(n) * L + k0;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (k0 + 8 * hf >= L) continue;
      uint32_t ink[4], inv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ink[i] = pack2(dk[4 * i + 2 * hf], dk[4 * i + 2 * hf + 1]);
        inv[i] = pack2(dv[4 * i + 2 * hf], dv[4 * i + 2 * hf + 1]);
      }
      const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
      *reinterpret_cast<uint4*>(DK + off) = quad_transpose_m(ink, lane);
      *reinterpret_cast<uint4*>(DV + off) = quad_transpose_m(inv, lane);
    }
  }
}

// ---------------------------------------------------------------------------
// 3d. Folded 9-Tile Backward Core for L=200 (TAIL_SZ=8) and L=208 (TAIL_SZ=16)!
//     Eliminates the 9 -> 16 tile (+78%) cliff by running ONLY kt=0..2 x s=0..2
//     (9 full 64x64 tiles with NS=4, sDB, mma_rs, zero branch overhead!) and
//     folding the 8/16-row query tail + key tail + corner directly in SMEM!
// ---------------------------------------------------------------------------
namespace w3df {
constexpr int KR = 2, BK = 64, BQ = 64, NS = 4;
constexpr int QT = BQ * D, KT = BK * D, BT = BQ * BK;
constexpr int STG = BT * 2 + KR * (2 * QT * 2 + 2 * BQ * 4);
constexpr int KV_BUF = KR * 2 * KT * 2;
constexpr int DS_BYTES = 2 * BT * 2;
constexpr int DB_BYTES = 64 * 64 * 4;
constexpr int CTRL_BYTES = 1024;
constexpr int FT_BYTES = 8192;    // sTQ[2][16][32] + sTDO[2][16][32] + sTB[2][16][64]
constexpr int THREADS = 384;
constexpr int SMEM = 2 * KV_BUF + NS * STG + DS_BYTES + DB_BYTES + CTRL_BYTES + FT_BYTES;
static_assert(SMEM == 177152 && SMEM <= kMaxSmem, "w3df smem");
}  // namespace w3df

template <int TAIL_SZ>
__global__ void __launch_bounds__(w3df::THREADS, 1) ta_onchip_bwd_core_w3d_fold(
    int L, int ntasks, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap, const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap, const __grid_constant__ CUtensorMap dbmap,
    const bf* __restrict__ Q_RAW,
    const bf* __restrict__ DO_RAW,
    const bf* __restrict__ K_RAW,
    const bf* __restrict__ V_RAW,
    const bf* __restrict__ BIAS_RAW,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK_U8,
    float* __restrict__ DBIAS_F32,
    bf* __restrict__ DQ_OUT,
    bf* __restrict__ DK,
    bf* __restrict__ DV) {
  using namespace w3df;
  static_assert(TAIL_SZ == 8 || TAIL_SZ == 16, "TAIL_SZ");
  constexpr int NT = TAIL_SZ;
  constexpr int NE = NT / 2;
  constexpr int NI = NT / 8;
  constexpr int Q0_TAIL = 192;
  constexpr int KT_USED = 3;
  constexpr int QS_TOTAL = 3;
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();
  const uint32_t sBase = sa(raw);
  const uint32_t sKV = sBase;
  const uint32_t sS = sKV + 2 * KV_BUF;
  const uint32_t sDS = sS + NS * STG;
  const uint32_t sDB = sDS + DS_BYTES;
  const uint32_t bar0 = sDB + DB_BYTES;
  const uint32_t sFT = bar0 + CTRL_BYTES;

  auto sK = [&](int ks, int r) { return sKV + ks * KV_BUF + r * 2 * KT * 2; };
  auto sV = [&](int ks, int r) { return sK(ks, r) + KT * 2; };
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sQr = [&](int s, int r) { return sS + s * STG + BT * 2 + r * (2 * QT * 2 + 2 * BQ * 4); };
  auto sDr = [&](int s, int r) { return sQr(s, r) + QT * 2; };
  auto sLr = [&](int s, int r) { return sQr(s, r) + 2 * QT * 2; };
  auto sDSw = [&](int w) { return sDS + w * BT * 2; };
  // Per-WG zero-conflict s_tail buffers:
  auto sTQw = [&](int w) { return sFT + w * 1024u; };
  auto sTDOw = [&](int w) { return sFT + 2048u + w * 1024u; };
  auto sTBw = [&](int w) { return sFT + 4096u + w * 2048u; };
  float* sTL = reinterpret_cast<float*>(raw + (bar0 - sBase) + 256u);    // [2][16] = 128 B
  float* sTD = sTL + 32;                                                  // [2][16] = 128 B

  auto kvf = [&](int ks) { return bar0 + 8u * ks; };
  auto kve = [&](int ks) { return bar0 + 8u * (2 + ks); };
  auto sf = [&](int s) { return bar0 + 8u * (4 + s); };
  auto se = [&](int s) { return bar0 + 8u * (4 + NS + s); };
  const uint32_t dbx = bar0 + 8u * (4 + 2 * NS);
  const uint32_t dbf = dbx + 8u, dbe = dbx + 16u;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    for (int k = 0; k < 2; ++k) { bar_init(bars + k, 1); bar_init(bars + 2 + k, 8); }
    for (int k = 0; k < NS; ++k) { bar_init(bars + 4 + k, 1); bar_init(bars + 4 + NS + k, 8); }
    bar_init(bars + 4 + 2 * NS + 0, 4);
    bar_init(bars + 4 + 2 * NS + 1, 4);
    bar_init(bars + 4 + 2 * NS + 2, 1);
    bar_init_fence();
  }
  if (tid < 32) {
    uint32_t* s_m64_init = reinterpret_cast<uint32_t*>(raw + (bar0 - sBase) + 128u);
    uint32_t has_dead = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 32 + tid;
      const bool in_b = (idx < L);
      const bool ok = in_b && (MASK_U8 == nullptr || __ldg(MASK_U8 + idx) != 0);
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
      const uint32_t v = __ballot_sync(0xFFFFFFFFu, in_b);
      if (m != v) has_dead = 1u;
      if (tid == 0) s_m64_init[i] = m;
    }
    if (tid == 0) s_m64_init[8] = has_dead;
  }
  __syncthreads();

  auto decode = [&](int t, int& h, int& kt, int& g) {
    kt = t % KT_USED; int r = t / KT_USED; h = r % NH; g = r / NH;
  };
  auto sanitize_tile = [&](uint8_t* tile_sm, uint32_t m_lo, uint32_t m_hi, int T_) {
    if (T_ < 64) {
      const uint32_t mw = (T_ < 32) ? m_lo : m_hi;
      if (((mw >> (T_ & 31)) & 1u) == 0u) {
        uint4* p = reinterpret_cast<uint4*>(tile_sm + T_ * 64);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        p[0] = z; p[1] = z; p[2] = z; p[3] = z;
      }
    }
  };
  auto red_bf16x2 = [&](void* ptr, uint32_t pk) {
    asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(ptr), "r"(pk) : "memory");
  };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap);
      prefetch_map(&vmap); prefetch_map(&bmap); prefetch_map(&dbmap);
      int lt = 0, st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x), ++lt) {
        int h, kt, g; decode(t, h, kt, g);
        const int ks = lt & 1, kph = (lt >> 1) & 1;
        wait(kve(ks), kph ^ 1);
        expect_tx(kvf(ks), KV_BUF);
        for (int r = 0; r < KR; ++r) {
          const int n = min(g * KR + r, L - 1);
          load_3d(&kmap, sK(ks, r), kvf(ks), h * D, kt * BK, n);
          load_3d(&vmap, sV(ks, r), kvf(ks), h * D, kt * BK, n);
        }
        for (int s = 0; s < QS_TOTAL; ++s) {
          wait(se(st), ph ^ 1);
          const uint32_t lb = static_cast<uint32_t>(BQ * 4);
          expect_tx(sf(st), BT * 2 + KR * (2 * QT * 2 + 2 * lb));
          load_3d(&bmap, sBias(st), sf(st), kt * BK, s * BQ, h);
          for (int r = 0; r < KR; ++r) {
            const int n = min(g * KR + r, L - 1);
            load_3d(&qmap, sQr(st, r), sf(st), h * D, s * BQ, n);
            load_3d(&dmap, sDr(st, r), sf(st), h * D, s * BQ, n);
            const uint32_t li = static_cast<uint32_t>((n * NH + h) * L + s * BQ);
            load_1d_bulk(sLr(st, r), LSE + li, lb, sf(st));
            load_1d_bulk(sLr(st, r) + BQ * 4, DELTA + li, lb, sf(st));
          }
          if (++st == NS) { st = 0; ph ^= 1; }
        }
      }
    } else if (tid == 32) {
      int u = 0;
      for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x)) {
        int h, kt, g; decode(t, h, kt, g);
        for (int s = 0; s < QS_TOTAL; ++s, ++u) {
          wait(dbf, u & 1);
          reduce_add_3d(&dbmap, sDB, kt * BK, s * BQ, h);
          reduce_add_3d(&dbmap, sDB + 64 * 128, kt * BK + 32, s * BQ, h);
          bulk_commit();
          bulk_wait_read<0>();
          arrive(dbe);
        }
        // s_tail TMA reduce_add_3d round (k_tail + corner handled by standalone ta_bwd_ktail!)
        wait(dbf, u & 1);
        ++u;
        reduce_add_3d(&dbmap, sDB, kt * BK, Q0_TAIL, h);
        reduce_add_3d(&dbmap, sDB + 64 * 128, kt * BK + 32, Q0_TAIL, h);
        bulk_commit();
        bulk_wait_read<0>();
        arrive(dbe);
        bulk_wait<0>();
      }
      bulk_wait<0>();
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const int st_r = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), st_c8 = lane >> 4;
  const uint32_t dsw_base = sDSw(w);
  const uint32_t* s_m64 = reinterpret_cast<const uint32_t*>(raw + (bar0 - sBase) + 128u);
  const uint32_t sTQ = sTQw(w), sTDO = sTDOw(w), sTB = sTBw(w);
  bf* sTB_p = reinterpret_cast<bf*>(raw + (sTB - sBase));
  int st = 0, ph = 0, dbu = 0, lt = 0;

  for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x), ++lt) {
    int h, kt, g; decode(t, h, kt, g);
    const int ks = lt & 1, kph = (lt >> 1) & 1;
    const int n = g * KR + w;
    const bool live = (n < L);
    const bool rl_all = live && (s_m64[8] == 0u || (((s_m64[n >> 5] >> (n & 31)) & 1u) != 0u));
    const uint32_t sk = sK(ks, w), sv = sV(ks, w);
    const bf* b_h = BIAS_RAW + static_cast<long>(h) * L * L;
    (void)K_RAW; (void)V_RAW; (void)DBIAS_F32;
    const int tail_valid = L - Q0_TAIL;  // 8 for L=200, 16 for L=208

    // Prefetch Q_tail/dO_tail/B_tail/LSE/Delta via cp_async16 (zero-filled for [tail_valid..16))!
    for (int idx = T; idx < 16 * 4; idx += 128) {
      const int rl = idx >> 2, c8 = idx & 3;
      const int qg = Q0_TAIL + rl;
      const bool in_r = (rl < tail_valid);
      const bool ok = in_r && rl_all && (s_m64[8] == 0u || (((s_m64[qg >> 5] >> (qg & 31)) & 1u) != 0u));
      const long row_off = (static_cast<long>(n) * L + (in_r ? qg : 0)) * C + h * D + c8 * 8;
      cp_async16(sw64_off(sTQ, rl, c8), Q_RAW + row_off, ok);
      cp_async16(sw64_off(sTDO, rl, c8), DO_RAW + row_off, ok);
    }
    if (T < 16) {
      const int qg = Q0_TAIL + T;
      const bool ok = rl_all && (T < tail_valid);
      sTL[w * 16 + T] = ok ? __ldg(LSE + (static_cast<long>(n) * NH + h) * L + qg) : INFINITY;
      sTD[w * 16 + T] = ok ? __ldg(DELTA + (static_cast<long>(n) * NH + h) * L + qg) : 0.f;
    }
    for (int idx = T; idx < 16 * 8; idx += 128) {
      const int ql = idx >> 3, k8 = idx & 7;
      const bool in_r = (ql < tail_valid);
      cp_async16(sTB + (ql * 64 + k8 * 8) * 2,
                 b_h + static_cast<long>(Q0_TAIL + (in_r ? ql : 0)) * L + kt * BK + k8 * 8, in_r);
    }
    cp_async_commit();

    float dk[16], dv[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { dk[i] = 0.f; dv[i] = 0.f; }
    wait(kvf(ks), kph);
    if (__builtin_expect(s_m64[8] != 0u, 0)) {
      sanitize_tile(raw + (sk - sBase), rl_all ? s_m64[2 * kt] : 0u, rl_all ? s_m64[2 * kt + 1] : 0u, T);
      sanitize_tile(raw + (sv - sBase), rl_all ? s_m64[2 * kt] : 0u, rl_all ? s_m64[2 * kt + 1] : 0u, T);
      fence_proxy_async();
      named_sync(3 + w, 128);
    }

    // 9 full 64x64 tiles (kt=0..2 x s=0..2, ZERO branch overhead, ZERO mid-loop cp_async_wait!)
    for (int s = 0; s < QS_TOTAL; ++s) {
      wait(sf(st), ph);
      const uint32_t bt = sBias(st), sq = sQr(st, w), sd = sDr(st, w), sl = sLr(st, w);
      if (__builtin_expect(s_m64[8] != 0u, 0)) {
        sanitize_tile(raw + (sq - sBase), rl_all ? s_m64[2 * s] : 0u, rl_all ? s_m64[2 * s + 1] : 0u, T);
        sanitize_tile(raw + (sd - sBase), rl_all ? s_m64[2 * s] : 0u, rl_all ? s_m64[2 * s + 1] : 0u, T);
        fence_proxy_async();
        named_sync(3 + w, 128);
      }

      float st_[32], dp[32];
      load_bias_sw128_tile(bt, tch, tq, true, st_);
      wg_fence();
      mma_ss_n64<0, 0>(st_, desc_k64(sk), desc_k64(sq), 1u);
      mma_ss_n64<0, 0>(st_, desc_k64(sk + 32), desc_k64(sq + 32), 1u);
      mma_ss_n64<0, 0>(dp, desc_k64(sv), desc_k64(sd), 0u);
      mma_ss_n64<0, 0>(dp, desc_k64(sv + 32), desc_k64(sd + 32), 1u);
      wg_commit();
      wg_wait<0>();
      fence_regs(st_); fence_regs(dp);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = 8 * i + 2 * t4;
        const float2 ls = lds64f(sl + c0 * 4);
        const float2 dl = lds64f(sl + BQ * 4 + c0 * 4);
        const bool b0 = live && isfin_fast(ls.x), b1 = live && isfin_fast(ls.y);
        const bool dl0 = isfin_fast(dl.x), dl1 = isfin_fast(dl.y);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const bool p_ok = (e & 1) ? b1 : b0;
          const bool ds_ok = p_ok && ((e & 1) ? dl1 : dl0);
          const float p = p_ok ? ex2f(fmaf(st_[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
          st_[4 * i + e] = p;
          dp[4 * i + e] = ds_ok ? (p * (dp[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
        }
      }
      if (__builtin_expect(s_m64[8] != 0u, 0)) {
        const int k_bt = 16 * wi + g8;
        const uint32_t km0 = rl_all ? s_m64[2 * kt] : 0u, km1 = rl_all ? s_m64[2 * kt + 1] : 0u;
        const uint32_t qm0 = rl_all ? s_m64[2 * s] : 0u, qm1 = rl_all ? s_m64[2 * s + 1] : 0u;
        const bool kk0 = (((k_bt < 32 ? km0 : km1) >> (k_bt & 31)) & 1u) != 0u;
        const bool kk1 = (((k_bt + 8 < 32 ? km0 : km1) >> ((k_bt + 8) & 31)) & 1u) != 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c0 = 8 * i + 2 * t4;
          const uint32_t qmw = (c0 < 32) ? qm0 : qm1;
          const bool q0 = ((qmw >> (c0 & 31)) & 1u) != 0u, q1 = ((qmw >> ((c0 + 1) & 31)) & 1u) != 0u;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            if (!(((e & 2) ? kk1 : kk0) && ((e & 1) ? q1 : q0))) { st_[4 * i + e] = 0.f; dp[4 * i + e] = 0.f; }
          }
        }
      }
      if (w == 1) wait(dbe, (dbu & 1) ^ 1);
      else wait(dbx, dbu & 1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q0 = 8 * i + 2 * t4;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int k = 16 * wi + g8 + 8 * hf;
          const int half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
          const uint32_t addr0 = sDB + half * (64 * 128) + q0 * 128 + ((ck ^ (q0 & 7)) << 4) + kl;
          const uint32_t addr1 = sDB + half * (64 * 128) + (q0 + 1) * 128 + ((ck ^ ((q0 + 1) & 7)) << 4) + kl;
          float x0 = 0.f, x1 = 0.f;
          if (w == 0) {
            asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(x0) : "r"(addr0) : "memory");
            asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(x1) : "r"(addr1) : "memory");
          }
          asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr0), "f"(x0 + dp[4 * i + 2 * hf + 0]) : "memory");
          asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr1), "f"(x1 + dp[4 * i + 2 * hf + 1]) : "memory");
        }
      }
      if (w == 0) fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(w == 1 ? dbx : dbf);
      ++dbu;

      uint32_t pa[16], sa_[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        pa[i] = pack2(st_[2 * i], st_[2 * i + 1]);
        sa_[i] = pack2(dp[2 * i] * scale, dp[2 * i + 1] * scale);
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        stsm_x4(dsw_base + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]);
      fence_proxy_async();
      named_sync(3 + w, 128);
      float dq_tile[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) dq_tile[i] = 0.f;
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t a_p[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
        const uint32_t a_s[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
        mma_rs_n32<1>(dv, a_p, desc_mn64(sd + kk * 1024, QT * 2), 1u);
        mma_rs_n32<1>(dk, a_s, desc_mn64(sq + kk * 1024, QT * 2), 1u);
        mma_ss_n32<1, 1>(dq_tile, desc_mn128(dsw_base + kk * 2048, BT * 2),
                         desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(dk); fence_regs(dv); fence_regs(dq_tile);

      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(se(st));
      if (++st == NS) { st = 0; ph ^= 1; }

      bool rl_q = rl_all;
      if (rl_q) {
        const int q_local = 16 * wi + g8, q_base_idx = s * BQ + q_local;
        bool v0 = true, v1 = true;
        if (__builtin_expect(s_m64[8] != 0u, 0)) {
          const uint32_t qmw = (q_local < 32) ? s_m64[2 * s] : s_m64[2 * s + 1];
          v0 = (((qmw >> (q_local & 31)) & 1u) != 0u);
          v1 = (((qmw >> ((q_local + 8) & 31)) & 1u) != 0u);
        }
        const long rbase = static_cast<long>(n) * L + q_base_idx;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? v1 : v0)) continue;
          const long roff = (rbase + 8 * hf) * C + h * D + 2 * t4;
#pragma unroll
          for (int i = 0; i < 4; ++i)
            red_bf16x2(DQ_OUT + roff + 8 * i, pack2(dq_tile[4 * i + 2 * hf], dq_tile[4 * i + 2 * hf + 1]));
        }
      }
      named_sync(3 + w, 128);
    }

    // Fold s_tail (q in [192..L), k in [kt*64..kt*64+64)) while sK[ks,w]/sV[ks,w] are HOT!
    cp_async_wait<0>();
    fence_proxy_async();
    named_sync(3 + w, 128);
    {
      float st_[NE], dp[NE];
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int q0 = 8 * i + 2 * t4;
        const int k0_l = 16 * wi + g8, k1_l = k0_l + 8;
        st_[4 * i + 0] = __bfloat162float(sTB_p[(q0 + 0) * 64 + k0_l]);
        st_[4 * i + 1] = __bfloat162float(sTB_p[(q0 + 1) * 64 + k0_l]);
        st_[4 * i + 2] = __bfloat162float(sTB_p[(q0 + 0) * 64 + k1_l]);
        st_[4 * i + 3] = __bfloat162float(sTB_p[(q0 + 1) * 64 + k1_l]);
      }
      wg_fence();
      if constexpr (NT == 8) {
        mma_ss_n8<0, 0>(st_, desc_k64(sk), desc_k64(sTQ), 1u);
        mma_ss_n8<0, 0>(st_, desc_k64(sk + 32), desc_k64(sTQ + 32), 1u);
        mma_ss_n8<0, 0>(dp, desc_k64(sv), desc_k64(sTDO), 0u);
        mma_ss_n8<0, 0>(dp, desc_k64(sv + 32), desc_k64(sTDO + 32), 1u);
      } else {
        mma_ss_n16<0, 0>(st_, desc_k64(sk), desc_k64(sTQ), 1u);
        mma_ss_n16<0, 0>(st_, desc_k64(sk + 32), desc_k64(sTQ + 32), 1u);
        mma_ss_n16<0, 0>(dp, desc_k64(sv), desc_k64(sTDO), 0u);
        mma_ss_n16<0, 0>(dp, desc_k64(sv + 32), desc_k64(sTDO + 32), 1u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(st_); fence_regs(dp);
      const int k0_l = 16 * wi + g8, k1_l = k0_l + 8;
      const bool kok0 = rl_all && (s_m64[8] == 0u || (((s_m64[2 * kt + (k0_l >> 5)] >> (k0_l & 31)) & 1u) != 0u));
      const bool kok1 = rl_all && (s_m64[8] == 0u || (((s_m64[2 * kt + (k1_l >> 5)] >> (k1_l & 31)) & 1u) != 0u));
      uint32_t pa[4] = {0u, 0u, 0u, 0u}, sa_[4] = {0u, 0u, 0u, 0u};
      // Write s_tail dS into sDB (zero red_add_f32!) using same dbx/dbf/dbe handshake!
      if (w == 1) wait(dbe, (dbu & 1) ^ 1);
      else wait(dbx, dbu & 1);
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int c0 = 8 * i + 2 * t4;
        const float ls0 = sTL[w * 16 + c0 + 0], ls1 = sTL[w * 16 + c0 + 1];
        const float dl0 = sTD[w * 16 + c0 + 0], dl1 = sTD[w * 16 + c0 + 1];
        const bool b0 = live && (c0 < tail_valid) && isfin_fast(ls0) && (s_m64[8] == 0u || (((s_m64[(Q0_TAIL + c0) >> 5] >> ((Q0_TAIL + c0) & 31)) & 1u) != 0u));
        const bool b1 = live && (c0 + 1 < tail_valid) && isfin_fast(ls1) && (s_m64[8] == 0u || (((s_m64[(Q0_TAIL + c0 + 1) >> 5] >> ((Q0_TAIL + c0 + 1) & 31)) & 1u) != 0u));
        const bool dr0 = b0 && isfin_fast(dl0), dr1 = b1 && isfin_fast(dl1);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const bool p_ok = ((e & 2) ? kok1 : kok0) && ((e & 1) ? b1 : b0);
          const bool ds_ok = ((e & 2) ? kok1 : kok0) && ((e & 1) ? dr1 : dr0);
          const float p = p_ok ? ex2f(fmaf(st_[4 * i + e], scl, -((e & 1) ? ls1 : ls0))) : 0.f;
          const float ds = ds_ok ? (p * (dp[4 * i + e] - ((e & 1) ? dl1 : dl0))) : 0.f;
          st_[4 * i + e] = p; dp[4 * i + e] = ds;
          const int q_l = c0 + (e & 1);
          const int k_l = (e & 2) ? k1_l : k0_l;
          const uint32_t addr = sDB + (k_l >> 5) * (64 * 128) + q_l * 128 + (((k_l & 31) >> 2 ^ (q_l & 7)) << 4) + (k_l & 3) * 4;
          float cur = 0.f;
          if (w == 0) asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(cur) : "r"(addr) : "memory");
          asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr), "f"(cur + ds) : "memory");
        }
        pa[2 * i + 0] = pack2(st_[4 * i + 0], st_[4 * i + 1]);
        pa[2 * i + 1] = pack2(st_[4 * i + 2], st_[4 * i + 3]);
        sa_[2 * i + 0] = pack2(dp[4 * i + 0] * scale, dp[4 * i + 1] * scale);
        sa_[2 * i + 1] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
      }
      if (w == 0) fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(w == 1 ? dbx : dbf);
      ++dbu;
      stsm_x4(dsw_base + st_r * 128 + ((st_c8 ^ (st_r & 7)) << 4), sa_[0], sa_[1], sa_[2], sa_[3]);
      fence_proxy_async();
      named_sync(3 + w, 128);
      float dq_tile[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) dq_tile[i] = 0.f;
      wg_fence();
      mma_rs_n32<1>(dv, pa, desc_mn64(sTDO, 16 * 64), 1u);
      mma_rs_n32<1>(dk, sa_, desc_mn64(sTQ, 16 * 64), 1u);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        mma_ss_n32<1, 1>(dq_tile, desc_mn128(dsw_base + kk * 2048, BT * 2),
                         desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(dk); fence_regs(dv); fence_regs(dq_tile);
      if (rl_all) {
        const int ql0 = 16 * wi + g8, ql1 = ql0 + 8;
        if (ql0 < tail_valid && (s_m64[8] == 0u || (((s_m64[(Q0_TAIL + ql0) >> 5] >> ((Q0_TAIL + ql0) & 31)) & 1u) != 0u))) {
          const long roff = (static_cast<long>(n) * L + Q0_TAIL + ql0) * C + h * D + 2 * t4;
#pragma unroll
          for (int i = 0; i < 4; ++i) red_bf16x2(DQ_OUT + roff + 8 * i, pack2(dq_tile[4 * i + 0], dq_tile[4 * i + 1]));
        }
        if (ql1 < tail_valid && (s_m64[8] == 0u || (((s_m64[(Q0_TAIL + ql1) >> 5] >> ((Q0_TAIL + ql1) & 31)) & 1u) != 0u))) {
          const long roff = (static_cast<long>(n) * L + Q0_TAIL + ql1) * C + h * D + 2 * t4;
#pragma unroll
          for (int i = 0; i < 4; ++i) red_bf16x2(DQ_OUT + roff + 8 * i, pack2(dq_tile[4 * i + 2], dq_tile[4 * i + 3]));
        }
      }
    }

    // (k_tail [0..L) x [192..L), including corner, runs in standalone ta_bwd_ktail!)
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(kve(ks));

    if (live) {
      const WgLaneMap out_lm{w, T, wi, lane, g8, t4, 0, 0};
      const long row_base = static_cast<long>(n) * L + kt * BK + wi * 16 + g8;
      store_head_row_bf16(DK, row_base, C, h, dk, 0, out_lm);
      store_head_row_bf16(DV, row_base, C, h, dv, 0, out_lm);
      store_head_row_bf16(DK, row_base, C, h, dk, 1, out_lm);
      store_head_row_bf16(DV, row_base, C, h, dv, 1, out_lm);
    }
    // Synchronize WG before next task t overwrites sTQ/sTDO/sTB/sTL/sTD!
    named_sync(3 + w, 128);
  }
}

// Companion exact k_tail + corner backward kernel for L=200 (NT=8) and L=208 (NT=16).
// Covers k in [192..L), q in [0..L) (100% disjoint from w3d_fold on DB/DK/DV; additive on DQ).
template <int NT>
__global__ void __launch_bounds__(256) ta_bwd_ktail(
    int L, float scl, float scale,
    const bf* __restrict__ Q, const bf* __restrict__ DO,
    const bf* __restrict__ K, const bf* __restrict__ V,
    const bf* __restrict__ B, const float* __restrict__ LSE, const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK,
    float* __restrict__ DB, bf* __restrict__ DQ, bf* __restrict__ DK, bf* __restrict__ DV) {
  static_assert(NT == 8 || NT == 16, "NT");
  constexpr int Q0_TAIL = 192, NW = 8;
  __shared__ bf sK[NT * D];
  __shared__ bf sV[NT * D];
  __shared__ union {
    struct {
      bf q[NW][16 * D];
      bf o[NW][16 * D];
    } qo;
    float red[NW][NT * D];
  } sU;
  bf (&sQw)[NW][16 * D] = sU.qo.q;
  bf (&sOw)[NW][16 * D] = sU.qo.o;
  __shared__ bf sPw[NW][NT * 16];   // 2 KiB (NT=8) or 4 KiB (NT=16)
  __shared__ bf sSw[NW][NT * 16];   // 2 KiB (NT=8) or 4 KiB (NT=16)
  const int tid = threadIdx.x, wi = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int idx_nh = blockIdx.x;
  const int n = idx_nh / NH, h = idx_nh % NH;
  const int tv = L - Q0_TAIL;
  const bool n_ok = (MASK == nullptr) || (__ldg(MASK + n) != 0);
  for (int i = tid; i < NT * (D / 8); i += 256) {
    const int r = i >> 2, c8 = i & 3;
    uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
    if (n_ok && r < tv && (MASK == nullptr || __ldg(MASK + Q0_TAIL + r) != 0)) {
      const long off = (static_cast<long>(n) * L + Q0_TAIL + r) * C + h * D + c8 * 8;
      kv = *reinterpret_cast<const uint4*>(K + off);
      vv = *reinterpret_cast<const uint4*>(V + off);
    }
    *reinterpret_cast<uint4*>(sK + r * D + c8 * 8) = kv;
    *reinterpret_cast<uint4*>(sV + r * D + c8 * 8) = vv;
  }
  __syncthreads();
  float dkw[4][4], dvw[4][4];
#pragma unroll
  for (int d8 = 0; d8 < 4; ++d8) {
    dkw[d8][0] = dkw[d8][1] = dkw[d8][2] = dkw[d8][3] = 0.f;
    dvw[d8][0] = dvw[d8][1] = dvw[d8][2] = dvw[d8][3] = 0.f;
  }
  const bf* b_h = B + static_cast<long>(h) * L * L;
  float* db_h = DB + static_cast<long>(h) * L * L;
  if (n_ok) {
    for (int q0 = wi * 16; q0 < L; q0 += NW * 16) {
      const int qr0 = q0 + g8, qr1 = qr0 + 8;
      bool qok0 = (qr0 < L) && (MASK == nullptr || __ldg(MASK + qr0) != 0);
      bool qok1 = (qr1 < L) && (MASK == nullptr || __ldg(MASK + qr1) != 0);
      const float ls0 = qok0 ? __ldg(LSE + (static_cast<long>(n) * NH + h) * L + qr0) : INFINITY;
      const float ls1 = qok1 ? __ldg(LSE + (static_cast<long>(n) * NH + h) * L + qr1) : INFINITY;
      const float dl0 = qok0 ? __ldg(DELTA + (static_cast<long>(n) * NH + h) * L + qr0) : 0.f;
      const float dl1 = qok1 ? __ldg(DELTA + (static_cast<long>(n) * NH + h) * L + qr1) : 0.f;
      qok0 = qok0 && isfin_fast(ls0);
      qok1 = qok1 && isfin_fast(ls1);
      const bool dok0 = qok0 && isfin_fast(dl0), dok1 = qok1 && isfin_fast(dl1);
      uint32_t qa[2][4], oa[2][4];
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const int d0 = kb * 16 + 2 * t4;
        auto ldg2 = [&](const bf* p, int r, int c, bool ok) -> uint32_t {
          return ok ? __ldg(reinterpret_cast<const uint32_t*>(p + (static_cast<long>(n) * L + r) * C + h * D + c)) : 0u;
        };
        qa[kb][0] = ldg2(Q, qr0, d0, qok0); qa[kb][1] = ldg2(Q, qr1, d0, qok1);
        qa[kb][2] = ldg2(Q, qr0, d0 + 8, qok0); qa[kb][3] = ldg2(Q, qr1, d0 + 8, qok1);
        oa[kb][0] = ldg2(DO, qr0, d0, qok0); oa[kb][1] = ldg2(DO, qr1, d0, qok1);
        oa[kb][2] = ldg2(DO, qr0, d0 + 8, qok0); oa[kb][3] = ldg2(DO, qr1, d0 + 8, qok1);
        // Save Q/dO tile into per-warp SMEM for exact mma_m16n8k16 dK/dV.
        *reinterpret_cast<uint32_t*>(sQw[wi] + g8 * D + d0) = qa[kb][0];
        *reinterpret_cast<uint32_t*>(sQw[wi] + (g8 + 8) * D + d0) = qa[kb][1];
        *reinterpret_cast<uint32_t*>(sQw[wi] + g8 * D + d0 + 8) = qa[kb][2];
        *reinterpret_cast<uint32_t*>(sQw[wi] + (g8 + 8) * D + d0 + 8) = qa[kb][3];
        *reinterpret_cast<uint32_t*>(sOw[wi] + g8 * D + d0) = oa[kb][0];
        *reinterpret_cast<uint32_t*>(sOw[wi] + (g8 + 8) * D + d0) = oa[kb][1];
        *reinterpret_cast<uint32_t*>(sOw[wi] + g8 * D + d0 + 8) = oa[kb][2];
        *reinterpret_cast<uint32_t*>(sOw[wi] + (g8 + 8) * D + d0 + 8) = oa[kb][3];
      }
      float dq[4][4];
#pragma unroll
      for (int d8 = 0; d8 < 4; ++d8) dq[d8][0] = dq[d8][1] = dq[d8][2] = dq[d8][3] = 0.f;
#pragma unroll
      for (int ni = 0; ni < NT / 8; ++ni) {
        const int k_base = ni * 8;
        const int kc0 = k_base + 2 * t4;
        const bool kok0 = (kc0 < tv) && (MASK == nullptr || __ldg(MASK + Q0_TAIL + kc0) != 0);
        const bool kok1 = (kc0 + 1 < tv) && (MASK == nullptr || __ldg(MASK + Q0_TAIL + kc0 + 1) != 0);
        float sc[4] = {0.f, 0.f, 0.f, 0.f}, dp[4] = {0.f, 0.f, 0.f, 0.f};
        if (qok0 && kok0) sc[0] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * L + Q0_TAIL + kc0));
        if (qok0 && kok1) sc[1] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * L + Q0_TAIL + kc0 + 1));
        if (qok1 && kok0) sc[2] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * L + Q0_TAIL + kc0));
        if (qok1 && kok1) sc[3] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * L + Q0_TAIL + kc0 + 1));
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          const int d0 = kb * 16 + 2 * t4;
          const int kr = k_base + g8;
          const uint32_t kb2[2] = {*reinterpret_cast<const uint32_t*>(sK + kr * D + d0),
                                   *reinterpret_cast<const uint32_t*>(sK + kr * D + d0 + 8)};
          const uint32_t vb2[2] = {*reinterpret_cast<const uint32_t*>(sV + kr * D + d0),
                                   *reinterpret_cast<const uint32_t*>(sV + kr * D + d0 + 8)};
          mma_m16n8k16(sc, qa[kb], kb2);
          mma_m16n8k16(dp, oa[kb], vb2);
        }
        float pv[4], dsv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const bool is_q1 = (e >= 2), is_k1 = (e & 1);
          const bool pok = (is_q1 ? qok1 : qok0) && (is_k1 ? kok1 : kok0);
          const bool dok = (is_q1 ? dok1 : dok0) && (is_k1 ? kok1 : kok0);
          pv[e] = pok ? ex2f(fmaf(sc[e], scl, -(is_q1 ? ls1 : ls0))) : 0.f;
          const float ds_raw = dok ? (pv[e] * (dp[e] - (is_q1 ? dl1 : dl0))) : 0.f;
          dsv[e] = ds_raw * scale;
          if (dok && ds_raw != 0.f) {
            asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n"
                         :: "l"(db_h + static_cast<long>(is_q1 ? qr1 : qr0) * L + Q0_TAIL + kc0 + (is_k1 ? 1 : 0)),
                            "f"(ds_raw) : "memory");
          }
        }
        const uint32_t s_a[4] = {pack2(dsv[0], dsv[1]), pack2(dsv[2], dsv[3]), 0u, 0u};
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          const int dc = d8 * 8 + g8;
          const uint16_t k0_ = reinterpret_cast<const uint16_t*>(sK)[(kc0 + 0) * D + dc];
          const uint16_t k1_ = reinterpret_cast<const uint16_t*>(sK)[(kc0 + 1) * D + dc];
          const uint32_t kb2[2] = {static_cast<uint32_t>(k0_) | (static_cast<uint32_t>(k1_) << 16), 0u};
          mma_m16n8k16(dq[d8], s_a, kb2);
        }
        // Store transposed P^T / dS^T [NT, 16] BF16 for exact mma_m16n8k16 dK/dV.
        sPw[wi][(kc0 + 0) * 16 + g8] = __float2bfloat16_rn(pv[0]);
        sPw[wi][(kc0 + 1) * 16 + g8] = __float2bfloat16_rn(pv[1]);
        sPw[wi][(kc0 + 0) * 16 + g8 + 8] = __float2bfloat16_rn(pv[2]);
        sPw[wi][(kc0 + 1) * 16 + g8 + 8] = __float2bfloat16_rn(pv[3]);
        sSw[wi][(kc0 + 0) * 16 + g8] = __float2bfloat16_rn(dsv[0]);
        sSw[wi][(kc0 + 1) * 16 + g8] = __float2bfloat16_rn(dsv[1]);
        sSw[wi][(kc0 + 0) * 16 + g8 + 8] = __float2bfloat16_rn(dsv[2]);
        sSw[wi][(kc0 + 1) * 16 + g8 + 8] = __float2bfloat16_rn(dsv[3]);
      }
      __syncwarp();
      // Exact dK_t[NT, 32] += dS^T @ Q, dV_t[NT, 32] += P^T @ dO (4 warps per CTA? Each warp handles its own 16 q-rows!).
      const int k0_ = 2 * t4;
      auto lp = [&](const bf* base, int r, int c) -> uint32_t {
        if (r >= NT) return 0u;
        return *reinterpret_cast<const uint32_t*>(base + r * 16 + c);
      };
      const uint32_t a_p[4] = {lp(sPw[wi], g8, k0_), lp(sPw[wi], g8 + 8, k0_),
                               lp(sPw[wi], g8, k0_ + 8), lp(sPw[wi], g8 + 8, k0_ + 8)};
      const uint32_t a_s[4] = {lp(sSw[wi], g8, k0_), lp(sSw[wi], g8 + 8, k0_),
                               lp(sSw[wi], g8, k0_ + 8), lp(sSw[wi], g8 + 8, k0_ + 8)};
#pragma unroll
      for (int d8 = 0; d8 < 4; ++d8) {
        const int dc = d8 * 8 + g8;
        auto lb = [&](const bf* base, int r) -> uint32_t {
          const uint16_t lo = reinterpret_cast<const uint16_t*>(base)[r * D + dc];
          const uint16_t hi = reinterpret_cast<const uint16_t*>(base)[(r + 1) * D + dc];
          return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
        };
        const uint32_t b_q[2] = {lb(sQw[wi], k0_), lb(sQw[wi], k0_ + 8)};
        const uint32_t b_d[2] = {lb(sOw[wi], k0_), lb(sOw[wi], k0_ + 8)};
        mma_m16n8k16(dkw[d8], a_s, b_q);
        mma_m16n8k16(dvw[d8], a_p, b_d);
      }
      __syncwarp();
      if (qok0) {
        const long r0 = (static_cast<long>(n) * L + qr0) * C + h * D + 2 * t4;
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n"
                       :: "l"(DQ + r0 + d8 * 8), "r"(pack2(dq[d8][0], dq[d8][1])) : "memory");
        }
      }
      if (qok1) {
        const long r1 = (static_cast<long>(n) * L + qr1) * C + h * D + 2 * t4;
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n"
                       :: "l"(DQ + r1 + d8 * 8), "r"(pack2(dq[d8][2], dq[d8][3])) : "memory");
        }
      }
    }
  }
  // Reuse sU union (16 KiB) to reduce dK (then dV) across all 8 warps!
  float* sRed = &sU.red[0][0];  // [8][NT * D] <= 16 KiB
  __syncthreads();
#pragma unroll
  for (int d8 = 0; d8 < 4; ++d8) {
    const int d0 = d8 * 8 + 2 * t4;
    sRed[wi * (NT * D) + g8 * D + d0 + 0] = dkw[d8][0];
    sRed[wi * (NT * D) + g8 * D + d0 + 1] = dkw[d8][1];
    if constexpr (NT == 16) {
      sRed[wi * (NT * D) + (g8 + 8) * D + d0 + 0] = dkw[d8][2];
      sRed[wi * (NT * D) + (g8 + 8) * D + d0 + 1] = dkw[d8][3];
    }
  }
  __syncthreads();
  for (int idx = tid; idx < tv * (D / 2); idx += 256) {
    const int kl = idx >> 4, d2 = (idx & 15) * 2;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) {
      s0 += sRed[ww * (NT * D) + kl * D + d2 + 0];
      s1 += sRed[ww * (NT * D) + kl * D + d2 + 1];
    }
    *reinterpret_cast<uint32_t*>(DK + (static_cast<long>(n) * L + Q0_TAIL + kl) * C + h * D + d2) = pack2(s0, s1);
  }
  __syncthreads();
#pragma unroll
  for (int d8 = 0; d8 < 4; ++d8) {
    const int d0 = d8 * 8 + 2 * t4;
    sRed[wi * (NT * D) + g8 * D + d0 + 0] = dvw[d8][0];
    sRed[wi * (NT * D) + g8 * D + d0 + 1] = dvw[d8][1];
    if constexpr (NT == 16) {
      sRed[wi * (NT * D) + (g8 + 8) * D + d0 + 0] = dvw[d8][2];
      sRed[wi * (NT * D) + (g8 + 8) * D + d0 + 1] = dvw[d8][3];
    }
  }
  __syncthreads();
  for (int idx = tid; idx < tv * (D / 2); idx += 256) {
    const int kl = idx >> 4, d2 = (idx & 15) * 2;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) {
      s0 += sRed[ww * (NT * D) + kl * D + d2 + 0];
      s1 += sRed[ww * (NT * D) + kl * D + d2 + 1];
    }
    *reinterpret_cast<uint32_t*>(DV + (static_cast<long>(n) * L + Q0_TAIL + kl) * C + h * D + d2) = pack2(s0, s1);
  }
}

// ---------------------------------------------------------------------------
// 4. Fully Row-Resident Fused No-QKVG Backward (L in [128, 208], L % 8 == 0)
//    1 CTA / row i (persistent grid = min(L, sms)).
//    Loops over heads h = 0..3:
//      - Recomputes Y_i = LN(Z_i) once into sY (52 KiB)
//      - Computes dU_h = (dY_drop @ Wo_h), G_h = sY @ Wg_h^T -> dO_h, dG_h, delta_h
//      - Recomputes Q_h, K_h, V_h from sY
//      - Runs atomic-free 2-WG S=QK^T backward (dK/dV in registers, dQ CTA-local in sDQ_bf16[13K],
//        dBias via L2-hot red_add_f32!)
//      - Accumulates dQ_h@Wq_h + dK_h@Wk_h + dV_h@Wv_h + dG_h@Wg_h into sGZ_bf16 (52 KiB)
//      - Adds dBias @ Wb, runs exact FP32 LN backward, optional dY/seed, writes dZ_i ONCE!
//    SMEM (ROWS_MAX=208):
//      sY [2][208][64] (52K) + sGZ [2][208][64] (52K)
//      + sQ_h, sK_h, sV_h, sDO_h (4 * 13K = 52K)
//      + sDQ_h (13K BF16 — wait: sDQ0_p[4K] + sDQ1_p[4K] -> reuse sW[16K]!)
//      + sP/sDS (16K) + sB (16K) + sW (16K) + sCtrl (4K)
//      Wait: 52+52+52+13+16+16+16+4 = 221 KiB <= 227 KiB!
//    WAIT: To keep sDQ exact FP32 without overflow, sDQ_h is [208][32] BF16 (13 KiB),
//    and pass 0 stores FP32->BF16 after summing w0/w1 into sDQ_h, pass 1 adds in FP32->BF16!
//    ZERO Q, K, V, G, dO, dG, dQ, dK, dV, delta HBM traffic! (Saves 3.93-7.86 GB!)
// ---------------------------------------------------------------------------
namespace rrb {
constexpr int ROWS_MAX = 208;
constexpr int Y_HALF = ROWS_MAX * 64 * 2;     // 26 KiB
constexpr int Y_BYTES = 2 * Y_HALF;           // 52 KiB
constexpr int H_BYTES = ROWS_MAX * D * 2;     // 13 KiB
constexpr int TILE_BF = 64 * 64 * 2;          // 8 KiB
constexpr int W_BYTES = 16384;                // 16 KiB
constexpr int CTRL_BYTES = 4096;              // 4 KiB
constexpr int SMEM = 2 * Y_BYTES + 5 * H_BYTES + 2 * TILE_BF + 2 * TILE_BF + W_BYTES + CTRL_BYTES;
// 104 + 65 + 16 + 16 + 16 + 4 = 221 KiB (226,304 B <= 232,448 B)!
static_assert(SMEM == 226304 && SMEM <= kMaxSmem, "rrb smem");
static_assert((Y_HALF % 1024) == 0 && (H_BYTES % 1024) == 0, "rrb align");
constexpr int THREADS = 384;
}  // namespace rrb

template <int KN1_A, int KN1_B>
__global__ void __launch_bounds__(rrb::THREADS, 1) ta_onchip_bwd_row_fused(
    int L, int tr, float eps, float scl, float scale,
    const bf* __restrict__ X_RAW,
    const bf* __restrict__ DY_RAW,
    const bf* __restrict__ O_RAW,
    const bf* __restrict__ BIAS_RAW,
    const float* __restrict__ LSE_RAW,
    const bf* __restrict__ W4,      // [4 * 128, 128] (Wq, Wk, Wv, Wg)
    const bf* __restrict__ WO,      // [128, 128]
    const float* __restrict__ WB,   // [4, 128]
    const float* __restrict__ GB,   // [128]
    const float* __restrict__ LNW,  // [128]
    const float* __restrict__ LNB,  // [128]
    const uint8_t* __restrict__ MASK,
    const uint8_t* __restrict__ KEEP_U8,
    const float* __restrict__ KR_PTR,
    float* __restrict__ DBIAS_F32,
    bf* __restrict__ GZ_OUT) {
  using namespace rrb;
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();
  const uint32_t sBase = sa(raw);
  const uint32_t sY = sBase;                        // 52 KiB [2][208][64]
  const uint32_t sGZ = sY + Y_BYTES;                // 52 KiB [2][208][64]
  const uint32_t sQ = sGZ + Y_BYTES;                // 13 KiB [208][32]
  const uint32_t sK = sQ + H_BYTES;                 // 13 KiB [208][32]
  const uint32_t sV = sK + H_BYTES;                 // 13 KiB [208][32]
  const uint32_t sDO = sV + H_BYTES;                // 13 KiB [208][32]
  const uint32_t sDQ = sDO + H_BYTES;               // 13 KiB [208][32] (doubles as sDG temporarily!)
  const uint32_t sB = sDQ + H_BYTES;                // 16 KiB [2][64][64]
  const uint32_t sDS = sB + 2 * TILE_BF;            // 16 KiB [2][64][64] (sP shares sB during dV!)
  const uint32_t sW = sDS + 2 * TILE_BF;            // 16 KiB [2][64][64] (2x 8 KiB!)
  const uint32_t sCtrl = sW + W_BYTES;              // 4 KiB

  auto sYh = [&](int kh) { return sY + static_cast<uint32_t>(kh) * Y_HALF; };
  auto sGZh = [&](int kh) { return sGZ + static_cast<uint32_t>(kh) * Y_HALF; };
  auto sBw = [&](int w) { return sB + static_cast<uint32_t>(w) * TILE_BF; };
  auto sDSw = [&](int w) { return sDS + static_cast<uint32_t>(w) * TILE_BF; };
  auto sWh = [&](int kh) { return sW + static_cast<uint32_t>(kh) * 8192u; };

  uint32_t* s_mask = reinterpret_cast<uint32_t*>(raw + (sCtrl - sBase));
  float* s_lse = reinterpret_cast<float*>(raw + (sCtrl - sBase) + 128);     // 832 B
  float* s_delta = s_lse + ROWS_MAX;                                         // 832 B
  float* s_mu = s_delta + ROWS_MAX;                                          // 832 B
  float* s_rs = s_mu + ROWS_MAX;                                             // 832 B
  // 128 + 4*832 = 3,456 B <= 4,096 B!

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int w = (wg > 0) ? (wg - 1) : 0;
  const int Tt = tid - 128 * wg, wi = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const bool has_drop = (KEEP_U8 != nullptr);
  const float inv_kr = has_drop ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  const int nqt = (L + 63) / 64;

  if (tid < 32) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 32 + tid;
      const bool ok = (idx < L) && (MASK == nullptr || __ldg(MASK + idx) != 0);
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
      if (tid == 0) s_mask[i] = m;
    }
  }
  __syncthreads();

  if (wg == 0) {
    // wg=0 assists cp.async loads? Wait: keep wg=0 idle or use all 384 threads uniformly!
    // Uniform cooperation across 384 threads: load sY, sGZ zero, and sW cleanly!
  }

  for (int i_row = blockIdx.x; i_row < L; i_row += static_cast<int>(gridDim.x)) {
    const bool mi_ok = (((s_mask[i_row >> 5] >> (i_row & 31)) & 1u) != 0u);
    // 1) Load X_i -> sY, compute FP32 LN stats (mu, rs) and normalized Y_i in sY; zero sGZ.
    for (int idx = tid; idx < L * 16; idx += THREADS) {
      const int j = idx >> 4, c16 = idx & 15;
      const long xrow = tr ? (static_cast<long>(j) * L + i_row) : (static_cast<long>(i_row) * L + j);
      const bool ok = mi_ok && (((s_mask[j >> 5] >> (j & 31)) & 1u) != 0u);
      cp_async16(sw128_off(sYh(c16 >> 3), j, c16 & 7), X_RAW + xrow * C + c16 * 8, ok);
    }
    for (int idx = tid; idx < ROWS_MAX * 8; idx += THREADS) {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      const int r = idx >> 3, c8 = idx & 7;
      *reinterpret_cast<uint4*>(raw + (sw128_off(sGZh(0), r, c8) - sBase)) = z;
      *reinterpret_cast<uint4*>(raw + (sw128_off(sGZh(1), r, c8) - sBase)) = z;
    }
    // Also zero rows [L..ROWS_MAX) of sY.
    for (int idx = tid; idx < (ROWS_MAX - L) * 16; idx += THREADS) {
      const int j = L + (idx >> 4), c16 = idx & 15;
      *reinterpret_cast<uint4*>(raw + (sw128_off(sYh(c16 >> 3), j, c16 & 7) - sBase)) = make_uint4(0u, 0u, 0u, 0u);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // Normalize sY in-place: 1 warp per row j! (12 warps -> ~17 rows/warp.)
    const int gwid = tid >> 5;
    for (int j = gwid; j < L; j += 12) {
      const bool rl = mi_ok && (((s_mask[j >> 5] >> (j & 31)) & 1u) != 0u);
      const int col = lane * 4;
      const uint32_t addr = sw128_off(sYh(col >> 6), j, (col & 63) >> 3) + ((col & 7) * 2);
      const float2 a0 = rl ? bf2f(*reinterpret_cast<const uint32_t*>(raw + (addr - sBase))) : make_float2(0.f, 0.f);
      const float2 a1 = rl ? bf2f(*reinterpret_cast<const uint32_t*>(raw + (addr + 4 - sBase))) : make_float2(0.f, 0.f);
      float s = (a0.x + a0.y) + (a1.x + a1.y);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
      const float mu = s * (1.f / C);
      float v = (a0.x - mu) * (a0.x - mu) + (a0.y - mu) * (a0.y - mu) + (a1.x - mu) * (a1.x - mu) + (a1.y - mu) * (a1.y - mu);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
      const float rs = rsqrtf(v * (1.f / C) + eps);
      if (lane == 0) { s_mu[j] = mu; s_rs[j] = rs; }
      const float2 gm0 = __ldg(reinterpret_cast<const float2*>(LNW + col));
      const float2 gm1 = __ldg(reinterpret_cast<const float2*>(LNW + col + 2));
      const float2 bt0 = __ldg(reinterpret_cast<const float2*>(LNB + col));
      const float2 bt1 = __ldg(reinterpret_cast<const float2*>(LNB + col + 2));
      *reinterpret_cast<uint32_t*>(raw + (addr - sBase)) =
          rl ? pack2(fmaf((a0.x - mu) * rs, gm0.x, bt0.x), fmaf((a0.y - mu) * rs, gm0.y, bt0.y)) : 0u;
      *reinterpret_cast<uint32_t*>(raw + (addr + 4 - sBase)) =
          rl ? pack2(fmaf((a1.x - mu) * rs, gm1.x, bt1.x), fmaf((a1.y - mu) * rs, gm1.y, bt1.y)) : 0u;
    }
    fence_proxy_async();
    __syncthreads();

    // Helper: accumulate dH[208, 32] @ W_h[32, 128] -> sGZ[208, 128] (BF16 in SMEM).
    // Uses W_h ([32, 128] = 8 KiB) loaded in sW! All 384 threads cooperate via 1 warp per 16-row?
    // Even faster: WGMMA across wg=1,2! (sH in sK/sV/sDO/sDQ [208, 32], W_h [32, 128] in sW -> sGZ += dH @ W_h!)
    auto load_wh_k128 = [&](const bf* wptr, int row_off) __attribute__((always_inline)) {
      // Loads [32, 128] BF16 (row_off..row_off+31) into sWh(0)=[32,64] and sWh(1)=[32,64] (128B swizzle, 8 KiB total).
      for (int idx = tid; idx < 32 * 16; idx += THREADS) {
        const int r = idx >> 4, c16 = idx & 15;
        cp_async16(sw128_off(sWh(c16 >> 3), r, c16 & 7), wptr + (row_off + r) * C + c16 * 8, true);
      }
      cp_async_commit();
      cp_async_wait<0>();
    };

    // Helper: compute H = sY @ W_h^T ([L, 128] @ [128, 32] -> [L, 32] BF16) using warp m16n8k16 (12 warps -> exact, zero OOB!).
    auto proj_sY_to_h = [&](const bf* wptr, int h_row_off, uint32_t sDst) __attribute__((always_inline)) {
      load_wh_k128(wptr, h_row_off);
      __syncthreads();
      // 12 warps split rows j in 16-row chunks (13 chunks at L=208!).
      for (int j0 = gwid * 16; j0 < L; j0 += 12 * 16) {
        uint32_t ya[8][4];
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          const int k0 = 16 * kb + 2 * t4;
          auto lu = [&](int r, int k) -> uint32_t {
            if (r >= L) return 0u;
            const uint32_t a = sw128_off(sYh(k >> 6), r, (k & 63) >> 3) + ((k & 7) * 2);
            return *reinterpret_cast<const uint32_t*>(raw + (a - sBase));
          };
          ya[kb][0] = lu(j0 + g8, k0);
          ya[kb][1] = lu(j0 + g8 + 8, k0);
          ya[kb][2] = lu(j0 + g8, k0 + 8);
          ya[kb][3] = lu(j0 + g8 + 8, k0 + 8);
        }
        float acc[4][4];
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          const int k0 = 16 * kb + 2 * t4;
          const uint32_t s_wh = sWh(kb >> 2);
          const int kl = k0 & 63;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int n = q * 8 + g8;
            const uint32_t a0 = sw128_off(s_wh, n, kl >> 3) + ((kl & 7) * 2);
            const uint32_t a1 = sw128_off(s_wh, n, (kl + 8) >> 3) + (((kl + 8) & 7) * 2);
            uint32_t bf2[2] = {*reinterpret_cast<const uint32_t*>(raw + (a0 - sBase)),
                               *reinterpret_cast<const uint32_t*>(raw + (a1 - sBase))};
            mma_m16n8k16(acc[q], ya[kb], bf2);
          }
        }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int j = j0 + g8 + 8 * hf;
          if (j >= L) continue;
          uint32_t pk[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) pk[q] = pack2(acc[q][2 * hf], acc[q][2 * hf + 1]);
          *reinterpret_cast<uint4*>(raw + (sw64_off(sDst, j, t4) - sBase)) = quad_transpose_m(pk, lane);
        }
      }
      // Zero [L, ROWS_MAX)
      for (int idx = tid; idx < (ROWS_MAX - L) * 4; idx += THREADS) {
        *reinterpret_cast<uint4*>(raw + (sw64_off(sDst, L + (idx >> 2), idx & 3) - sBase)) = make_uint4(0u, 0u, 0u, 0u);
      }
      fence_proxy_async();
      __syncthreads();
    };

    // Helper: accumulate sGZ += sSrc[L, 32] @ W_h[32, 128] (W_h already loaded in sWh(0..1)!).
    auto accum_h_to_sGZ = [&](uint32_t sSrc) __attribute__((always_inline)) {
      // 12 warps split rows j in 16-row chunks! Each warp accumulates 16x128 (4 groups of 32 cols)!
      for (int j0 = gwid * 16; j0 < L; j0 += 12 * 16) {
        uint32_t ha[2][4];
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          const int k0 = 16 * kb + 2 * t4;
          auto lu = [&](int r, int k) -> uint32_t {
            if (r >= L) return 0u;
            const uint32_t a = sw64_off(sSrc, r, k >> 3) + ((k & 7) * 2);
            return *reinterpret_cast<const uint32_t*>(raw + (a - sBase));
          };
          ha[kb][0] = lu(j0 + g8, k0);
          ha[kb][1] = lu(j0 + g8 + 8, k0);
          ha[kb][2] = lu(j0 + g8, k0 + 8);
          ha[kb][3] = lu(j0 + g8 + 8, k0 + 8);
        }
        for (int cg = 0; cg < 4; ++cg) {
          float acc[4][4];
#pragma unroll
          for (int q = 0; q < 4; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
          const uint32_t s_wh = sWh(cg >> 1);
          const int col_base = (cg & 1) * 32;
#pragma unroll
          for (int kb = 0; kb < 2; ++kb) {
            const int k0 = 16 * kb + 2 * t4;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const int col = col_base + q * 8 + g8;
              // Gather column `col` across rows k0, k0+1, k0+8, k0+9 from s_wh [32, 64]
              auto lb = [&](int r) -> uint16_t {
                const uint32_t a = sw128_off(s_wh, r, col >> 3) + ((col & 7) * 2);
                return *reinterpret_cast<const uint16_t*>(raw + (a - sBase));
              };
              uint32_t bf2[2] = {
                  static_cast<uint32_t>(lb(k0 + 0)) | (static_cast<uint32_t>(lb(k0 + 1)) << 16),
                  static_cast<uint32_t>(lb(k0 + 8)) | (static_cast<uint32_t>(lb(k0 + 9)) << 16)};
              mma_m16n8k16(acc[q], ha[kb], bf2);
            }
          }
          // Add into sGZh(cg >> 1) in BF16 (FP32 add -> round BF16).
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int j = j0 + g8 + 8 * hf;
            if (j >= L) continue;
            uint32_t pk[4];
            const uint32_t addr = sw128_off(sGZh(cg >> 1), j, ((cg & 1) * 4) + t4);
            const uint4 cur = *reinterpret_cast<const uint4*>(raw + (addr - sBase));
            const uint32_t cw[4] = {cur.x, cur.y, cur.z, cur.w};
            uint32_t outw[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) pk[q] = pack2(acc[q][2 * hf], acc[q][2 * hf + 1]);
            const uint4 tr4 = quad_transpose_m(pk, lane);
            const uint32_t tw[4] = {tr4.x, tr4.y, tr4.z, tr4.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float2 c = bf2f(cw[q]), d = bf2f(tw[q]);
              outw[q] = pack2(c.x + d.x, c.y + d.y);
            }
            *reinterpret_cast<uint4*>(raw + (addr - sBase)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
          }
        }
      }
      __syncthreads();
    };

    // 2) Loop over heads h = 0..3 (zero Q/K/V/G/dO/dG/dQ/dK/dV/delta HBM traffic!).
    for (int h = 0; h < NH; ++h) {
      // 2a) Load LSE_h into s_lse.
      const long li = (static_cast<long>(i_row) * NH + h) * L;
      for (int idx = tid; idx < ROWS_MAX; idx += THREADS) {
        s_lse[idx] = (idx < L) ? __ldg(LSE_RAW + li + idx) : INFINITY;
      }
      // 2b) Compute G_h -> sQ temporarily, dU_h = dY_drop @ Wo_h -> sV temporarily, load O_h -> sK temporarily.
      //     Actually: compute G_h -> sDO, dU_h -> sDQ, O_h -> sK; fuse dO_h -> sDO, dG_h -> sDQ, delta_h -> s_delta!
      //     Then accumulate dG_h @ Wg_h -> sGZ right away (frees sDQ!), and compute Q_h, K_h, V_h!
      proj_sY_to_h(W4 + 3 * C * C, h * D, sDO);  // G_h in sDO

      // Compute dU_h = dY_drop @ Wo[0:128, h*32:+32] into sDQ (using sWh(0..1) = Wo[:, h*32:+32] [128, 32] transposed!).
      // Load Wo[:, h*32:+32] directly into sK (13 KiB = 128 * 32 * 2 = 8 KiB!) — wait: 128 * 32 * 2 = 8,192 B (fits in sW half 0!).
      for (int idx = tid; idx < 128 * 4; idx += THREADS) {
        const int r = idx >> 2, c8 = idx & 3;
        cp_async16(sw64_off(sK, r, c8), WO + r * C + h * D + c8 * 8, true);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
      for (int j0 = gwid * 16; j0 < L; j0 += 12 * 16) {
        float acc[4][4];
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
        for (int kb = 0; kb < 8; ++kb) {
          const int k0 = 16 * kb + 2 * t4;
          uint32_t ya[4] = {0u, 0u, 0u, 0u};
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int j = j0 + g8 + 8 * hf;
            if (j < L && mi_ok && (((s_mask[j >> 5] >> (j & 31)) & 1u) != 0u)) {
              const long yrow = tr ? (static_cast<long>(j) * L + i_row) : (static_cast<long>(i_row) * L + j);
              uint32_t u0 = __ldg(reinterpret_cast<const uint32_t*>(DY_RAW + yrow * C + k0));
              uint32_t u1 = __ldg(reinterpret_cast<const uint32_t*>(DY_RAW + yrow * C + k0 + 8));
              if (has_drop) {
                const uint16_t m0 = load_keep_u8x2(KEEP_U8 + j * C + k0);
                const uint16_t m1 = load_keep_u8x2(KEEP_U8 + j * C + k0 + 8);
                const float2 f0 = bf2f(u0), f1 = bf2f(u1);
                u0 = pack2(apply_drop_f32(f0.x, m0 & 0xffu, inv_kr), apply_drop_f32(f0.y, m0 >> 8, inv_kr));
                u1 = pack2(apply_drop_f32(f1.x, m1 & 0xffu, inv_kr), apply_drop_f32(f1.y, m1 >> 8, inv_kr));
              }
              ya[hf] = u0;
              ya[2 + hf] = u1;
            }
          }
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int col = q * 8 + g8;
            auto lb = [&](int r) -> uint16_t {
              const uint32_t a = sw64_off(sK, r, col >> 3) + ((col & 7) * 2);
              return *reinterpret_cast<const uint16_t*>(raw + (a - sBase));
            };
            uint32_t bf2[2] = {
                static_cast<uint32_t>(lb(k0 + 0)) | (static_cast<uint32_t>(lb(k0 + 1)) << 16),
                static_cast<uint32_t>(lb(k0 + 8)) | (static_cast<uint32_t>(lb(k0 + 9)) << 16)};
            mma_m16n8k16(acc[q], ya, bf2);
          }
        }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int j = j0 + g8 + 8 * hf;
          if (j >= L) continue;
          uint32_t pk[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) pk[q] = pack2(acc[q][2 * hf], acc[q][2 * hf + 1]);
          *reinterpret_cast<uint4*>(raw + (sw64_off(sDQ, j, t4) - sBase)) = quad_transpose_m(pk, lane);
        }
      }
      __syncthreads();

      // Fuse gate_bwd: dO_h = dU_h * sig(G_h + gb), dG_h = dU_h * O_h * sig'(G_h + gb), delta_h = dot(dO_h, O_h)!
      for (int j = gwid; j < L; j += 12) {
        const bool rl = mi_ok && (((s_mask[j >> 5] >> (j & 31)) & 1u) != 0u);
        const int col = lane;
        const uint32_t addr = sw64_off(sDO, j, col >> 3) + ((col & 7) * 2);
        const uint32_t du_addr = sw64_off(sDQ, j, col >> 3) + ((col & 7) * 2);
        float d_acc = 0.f;
        if (rl) {
          const float g_v = __bfloat162float(*reinterpret_cast<const bf*>(raw + (addr - sBase))) +
                            ((GB != nullptr) ? __ldg(GB + h * D + col) : 0.f);
          const float du_v = __bfloat162float(*reinterpret_cast<const bf*>(raw + (du_addr - sBase)));
          const float o_v = __bfloat162float(__ldg(O_RAW + (static_cast<long>(i_row) * L + j) * C + h * D + col));
          const float sg = sigmoid_t(g_v);
          const bf do_bf = __float2bfloat16_rn(du_v * sg);
          const bf dg_bf = __float2bfloat16_rn(du_v * o_v * sg * (1.f - sg));
          *reinterpret_cast<bf*>(raw + (addr - sBase)) = do_bf;
          *reinterpret_cast<bf*>(raw + (du_addr - sBase)) = dg_bf;
          d_acc = __bfloat162float(do_bf) * o_v;
        } else {
          *reinterpret_cast<bf*>(raw + (addr - sBase)) = __float2bfloat16_rn(0.f);
          *reinterpret_cast<bf*>(raw + (du_addr - sBase)) = __float2bfloat16_rn(0.f);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) d_acc += __shfl_xor_sync(0xffffffffu, d_acc, off);
        if (lane == 0) s_delta[j] = d_acc;
      }
      for (int idx = tid; idx < (ROWS_MAX - L) * 4; idx += THREADS) {
        *reinterpret_cast<uint4*>(raw + (sw64_off(sDO, L + (idx >> 2), idx & 3) - sBase)) = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();
      // Accumulate dG_h @ Wg_h -> sGZ (Wg_h is still in sW from proj_sY_to_h(Wg)!)
      accum_h_to_sGZ(sDQ);

      // Recompute Q_h, K_h, V_h from sY!
      proj_sY_to_h(W4 + 0 * C * C, h * D, sQ);
      proj_sY_to_h(W4 + 1 * C * C, h * D, sK);
      proj_sY_to_h(W4 + 2 * C * C, h * D, sV);

      // Zero sDQ (BF16 [208][32]) before pass 0/1!
      for (int idx = tid; idx < ROWS_MAX * 4; idx += THREADS) {
        *reinterpret_cast<uint4*>(raw + (sw64_off(sDQ, idx >> 2, idx & 3) - sBase)) = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();

      // 2c) Atomic-free 2-WG S=QK^T backward using wg=1,2! (sB=sBias/sP, sDS=dS, dK/dV in regs!)
      //     Note: we hold dK/dV in registers inside run_pass, then store dK/dV into sQ/sV? Wait: Q, K, V
      //     are still needed for pass 1! Store pass-0 dK_0/dV_0 directly -> accumulate into sGZ IMMEDIATELY!
      //     Wait: to avoid clobbering sW during core, load Wk/Wv at end of each pass!
      const bf* b_h = BIAS_RAW + static_cast<long>(h) * L * L;
      float* db_h = DBIAS_F32 + static_cast<long>(h) * L * L;
      auto run_core_pass = [&](int k0, int kn_valid, auto kn_tag, bool do_accum_dq) __attribute__((always_inline)) {
        constexpr int KN_TILE = decltype(kn_tag)::value;
        if (wg == 0 || kn_valid <= 0) return;
        float dk[16], dv[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) { dk[i] = 0.f; dv[i] = 0.f; }
        const int k_steps = (kn_valid + 15) >> 4;
        const uint32_t sk_base = sK + static_cast<uint32_t>(k0 * 64);
        const uint32_t sv_base = sV + static_cast<uint32_t>(k0 * 64);
        const uint32_t b_sm = sBw(w);
        const uint32_t ds_sm = sDSw(w);
        auto k_live = [&](int kl) -> bool {
          const int g = k0 + kl;
          return (kl < kn_valid) && (g < L) && mi_ok && (((s_mask[g >> 5] >> (g & 31)) & 1u) != 0u);
        };
        for (int qt = 0; qt < nqt; ++qt) {
          const int q0 = qt * 64;
          const int q_valid = min(64, L - q0);
          if (q_valid <= 0) continue;
          const int q_steps = (q_valid + 15) >> 4;
          if (q0 + 64 <= ROWS_MAX) {
            const uint32_t sq_base = sQ + static_cast<uint32_t>(q0 * 64);
            const uint32_t sdo_base = sDO + static_cast<uint32_t>(q0 * 64);
            const int cols_vec = (KN_TILE + 7) >> 3;
            for (int idx = Tt; idx < 64 * cols_vec; idx += 128) {
              const int rl = idx / cols_vec, c8 = idx - rl * cols_vec;
              const int qg = q0 + rl, kg = k0 + c8 * 8;
              cp_async16(sw128_off(b_sm, rl, c8), b_h + static_cast<long>(qg) * L + kg, (qg < L) && (kg < L));
            }
            cp_async_commit();
            cp_async_wait<0>();
            named_sync(3 + w, 128);
            constexpr int NE = KN_TILE / 2;
            float s[NE], dp[NE];
#pragma unroll
            for (int i2 = 0; i2 < (KN_TILE + 15) / 16; ++i2) {
              uint32_t r4[4];
              ldsm_x4(sw128_off(b_sm, lrow, (2 * i2 + lcol8) & 7), r4);
              const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
              s[8 * i2 + 0] = a0.x; s[8 * i2 + 1] = a0.y; s[8 * i2 + 2] = a1.x; s[8 * i2 + 3] = a1.y;
              if (8 * i2 + 4 < NE) {
                s[8 * i2 + 4] = a2.x; s[8 * i2 + 5] = a2.y; s[8 * i2 + 6] = a3.x; s[8 * i2 + 7] = a3.y;
              }
            }
            fence_regs(s);
            wg_fence();
            if constexpr (KN_TILE == 64) {
              mma_ss_n64<0, 0>(s, desc_k64(sq_base), desc_k64(sk_base), 1u);
              mma_ss_n64<0, 0>(s, desc_k64(sq_base + 32), desc_k64(sk_base + 32), 1u);
              mma_ss_n64<0, 0>(dp, desc_k64(sdo_base), desc_k64(sv_base), 0u);
              mma_ss_n64<0, 0>(dp, desc_k64(sdo_base + 32), desc_k64(sv_base + 32), 1u);
            } else if constexpr (KN_TILE == 40) {
              mma_ss_n40<0, 0>(s, desc_k64(sq_base), desc_k64(sk_base), 1u);
              mma_ss_n40<0, 0>(s, desc_k64(sq_base + 32), desc_k64(sk_base + 32), 1u);
              mma_ss_n40<0, 0>(dp, desc_k64(sdo_base), desc_k64(sv_base), 0u);
              mma_ss_n40<0, 0>(dp, desc_k64(sdo_base + 32), desc_k64(sv_base + 32), 1u);
            } else {
              mma_ss_n32<0, 0>(s, desc_k64(sq_base), desc_k64(sk_base), 1u);
              mma_ss_n32<0, 0>(s, desc_k64(sq_base + 32), desc_k64(sk_base + 32), 1u);
              mma_ss_n32<0, 0>(dp, desc_k64(sdo_base), desc_k64(sv_base), 0u);
              mma_ss_n32<0, 0>(dp, desc_k64(sdo_base + 32), desc_k64(sv_base + 32), 1u);
            }
            wg_commit();
            wg_wait<0>();
            fence_regs(s); fence_regs(dp);
            const int qr0 = q0 + 16 * wi + g8, qr1 = qr0 + 8;
            const bool qok0 = mi_ok && (qr0 < L) && (((s_mask[qr0 >> 5] >> (qr0 & 31)) & 1u) != 0u);
            const bool qok1 = mi_ok && (qr1 < L) && (((s_mask[qr1 >> 5] >> (qr1 & 31)) & 1u) != 0u);
            const float ls0 = qok0 ? s_lse[qr0] : INFINITY, ls1 = qok1 ? s_lse[qr1] : INFINITY;
            const float dl0 = qok0 ? s_delta[qr0] : 0.f, dl1 = qok1 ? s_delta[qr1] : 0.f;
            const bool p_r0 = qok0 && isfin_fast(ls0), p_r1 = qok1 && isfin_fast(ls1);
            const bool ds_r0 = p_r0 && isfin_fast(dl0), ds_r1 = p_r1 && isfin_fast(dl1);
            constexpr int NI = KN_TILE / 8;
#pragma unroll
            for (int i = 0; i < NI; ++i) {
              const int kc0 = 8 * i + 2 * t4;
              const bool kok0 = k_live(kc0), kok1 = k_live(kc0 + 1);
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const bool r1 = (e >= 2), c1 = (e & 1);
                const bool pok = (r1 ? p_r1 : p_r0) && (c1 ? kok1 : kok0);
                const bool dok = (r1 ? ds_r1 : ds_r0) && (c1 ? kok1 : kok0);
                const float p = pok ? ex2f(fmaf(s[4 * i + e], scl, -(r1 ? ls1 : ls0))) : 0.f;
                const float ds = dok ? (p * (dp[4 * i + e] - (r1 ? dl1 : dl0))) : 0.f;
                s[4 * i + e] = p; dp[4 * i + e] = ds;
                if (dok && ds != 0.f)
                  red_add_f32(db_h + static_cast<long>(r1 ? qr1 : qr0) * L + (k0 + kc0 + (c1 ? 1 : 0)), ds);
              }
            }
            uint32_t sa_reg[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) sa_reg[i] = 0u;
#pragma unroll
            for (int i2 = 0; i2 < 4; ++i2) {
              uint32_t p4[4] = {0u, 0u, 0u, 0u}, s4[4] = {0u, 0u, 0u, 0u};
              if (2 * i2 < NI) {
                const int i = 2 * i2;
                p4[0] = pack2(s[4 * i + 0], s[4 * i + 1]); p4[1] = pack2(s[4 * i + 2], s[4 * i + 3]);
                s4[0] = pack2(dp[4 * i + 0] * scale, dp[4 * i + 1] * scale);
                s4[1] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
                sa_reg[4 * i2 + 0] = s4[0]; sa_reg[4 * i2 + 1] = s4[1];
              }
              if (2 * i2 + 1 < NI) {
                const int i = 2 * i2 + 1;
                p4[2] = pack2(s[4 * i + 0], s[4 * i + 1]); p4[3] = pack2(s[4 * i + 2], s[4 * i + 3]);
                s4[2] = pack2(dp[4 * i + 0] * scale, dp[4 * i + 1] * scale);
                s4[3] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
                sa_reg[4 * i2 + 2] = s4[2]; sa_reg[4 * i2 + 3] = s4[3];
              }
              stsm_x4(sw128_off(b_sm, lrow, (2 * i2 + lcol8) & 7), p4[0], p4[1], p4[2], p4[3]);
              stsm_x4(sw128_off(ds_sm, lrow, (2 * i2 + lcol8) & 7), s4[0], s4[1], s4[2], s4[3]);
            }
            fence_proxy_async();
            named_sync(3 + w, 128);
            float dq_tile[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) dq_tile[i] = 0.f;
            wg_fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              if (kk < k_steps) {
                const uint32_t a_s[4] = {sa_reg[4 * kk], sa_reg[4 * kk + 1], sa_reg[4 * kk + 2], sa_reg[4 * kk + 3]};
                mma_rs_n32<1>(dq_tile, a_s, desc_mn64(sk_base + kk * 1024, 4096), kk ? 1u : 0u);
              }
              if (kk < q_steps) {
                mma_ss_n32<1, 1>(dv, desc_mn128(b_sm + kk * 2048, 8192), desc_mn64(sdo_base + kk * 1024, 4096), 1u);
                mma_ss_n32<1, 1>(dk, desc_mn128(ds_sm + kk * 2048, 8192), desc_mn64(sq_base + kk * 1024, 4096), 1u);
              }
            }
            wg_commit();
            wg_wait<0>();
            fence_regs(dk); fence_regs(dv); fence_regs(dq_tile);
            // Accumulate dQ into sDQ BF16 sequentially (w=0 then w=1 — zero race, zero atomics!).
            if (do_accum_dq) {
              for (int turn = 0; turn < 2; ++turn) {
                if (w == turn) {
#pragma unroll
                  for (int hf = 0; hf < 2; ++hf) {
                    const int j = q0 + 16 * wi + g8 + 8 * hf;
                    if (j >= L) continue;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                      const int col = 8 * i + 2 * t4;
                      const uint32_t a = sw64_off(sDQ, j, col >> 3) + ((col & 7) * 2);
                      const float2 cur = bf2f(*reinterpret_cast<const uint32_t*>(raw + (a - sBase)));
                      *reinterpret_cast<uint32_t*>(raw + (a - sBase)) =
                          pack2(cur.x + dq_tile[4 * i + 2 * hf + 0], cur.y + dq_tile[4 * i + 2 * hf + 1]);
                    }
                  }
                }
                named_sync(1, 256);
              }
            }
          } else {
            // Fringe qt=3 (rows 192..L-1, <=16 rows) via exact warp m16n8k16!
            // Warps 0..3 cover k0..k0+kn_valid in 8-key chunks!
            const int qr0 = q0 + g8, qr1 = qr0 + 8;
            const bool qok0 = mi_ok && (qr0 < L) && (((s_mask[qr0 >> 5] >> (qr0 & 31)) & 1u) != 0u);
            const bool qok1 = mi_ok && (qr1 < L) && (((s_mask[qr1 >> 5] >> (qr1 & 31)) & 1u) != 0u);
            const float ls0 = qok0 ? s_lse[qr0] : INFINITY, ls1 = qok1 ? s_lse[qr1] : INFINITY;
            const float dl0 = qok0 ? s_delta[qr0] : 0.f, dl1 = qok1 ? s_delta[qr1] : 0.f;
            const bool p_r0 = qok0 && isfin_fast(ls0), p_r1 = qok1 && isfin_fast(ls1);
            const bool ds_r0 = p_r0 && isfin_fast(dl0), ds_r1 = p_r1 && isfin_fast(dl1);
            uint32_t qa[2][4], oa[2][4];
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
              const int dc = 16 * kb + 2 * t4;
              auto lu = [&](uint32_t base, int r, int c) -> uint32_t {
                if (r >= L) return 0u;
                return *reinterpret_cast<const uint32_t*>(raw + (sw64_off(base, r, c >> 3) + ((c & 7) * 2) - sBase));
              };
              qa[kb][0] = lu(sQ, qr0, dc); qa[kb][1] = lu(sQ, qr1, dc);
              qa[kb][2] = lu(sQ, qr0, dc + 8); qa[kb][3] = lu(sQ, qr1, dc + 8);
              oa[kb][0] = lu(sDO, qr0, dc); oa[kb][1] = lu(sDO, qr1, dc);
              oa[kb][2] = lu(sDO, qr0, dc + 8); oa[kb][3] = lu(sDO, qr1, dc + 8);
            }
            float dq_f[4][4];
#pragma unroll
            for (int d8 = 0; d8 < 4; ++d8) dq_f[d8][0] = dq_f[d8][1] = dq_f[d8][2] = dq_f[d8][3] = 0.f;
            // For dK/dV accumulation into dk/dv regs, write partial [kn_valid, 32] into sB[w] (free!) then merge?
            // Even cleaner: zero sB[w] rows 0..kn_valid-1? Wait: warps handle disjoint 8-key chunks!
            // Store fringe dK/dV into sB[w] (FP32: 64*32*4 = 8 KiB!) -> after loop merge into dk/dv regs!
            float* s_dk_t = reinterpret_cast<float*>(raw + (b_sm - sBase));
            float* s_dv_t = reinterpret_cast<float*>(raw + (ds_sm - sBase));
            for (int idx = Tt; idx < KN_TILE * D; idx += 128) {
              s_dk_t[idx] = 0.f; s_dv_t[idx] = 0.f;
            }
            named_sync(3 + w, 128);
            for (int kl0 = wi * 8; kl0 < kn_valid; kl0 += 32) {
              const int kg_c = k0 + kl0 + 2 * t4;
              float st[4] = {0.f, 0.f, 0.f, 0.f}, dpf[4] = {0.f, 0.f, 0.f, 0.f};
              if (qr0 < L && kg_c < L) st[0] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * L + kg_c));
              if (qr0 < L && kg_c + 1 < L) st[1] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * L + kg_c + 1));
              if (qr1 < L && kg_c < L) st[2] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * L + kg_c));
              if (qr1 < L && kg_c + 1 < L) st[3] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * L + kg_c + 1));
              const int kk = k0 + kl0 + g8;
              const bool kok = (kl0 + g8 < kn_valid) && (kk < L);
#pragma unroll
              for (int kb = 0; kb < 2; ++kb) {
                const int dc = 16 * kb + 2 * t4;
                auto lu = [&](uint32_t base, int c) -> uint32_t {
                  return kok ? *reinterpret_cast<const uint32_t*>(raw + (sw64_off(base, kk, c >> 3) + ((c & 7) * 2) - sBase)) : 0u;
                };
                uint32_t kf[2] = {lu(sK, dc), lu(sK, dc + 8)};
                uint32_t vf[2] = {lu(sV, dc), lu(sV, dc + 8)};
                mma_m16n8k16(st, qa[kb], kf);
                mma_m16n8k16(dpf, oa[kb], vf);
              }
              float pv[4], dsv[4];
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const bool r1 = (e >= 2), c1 = (e & 1);
                const bool k_ok = k_live(kl0 + 2 * t4 + (c1 ? 1 : 0));
                const bool pok = (r1 ? p_r1 : p_r0) && k_ok;
                const bool dok = (r1 ? ds_r1 : ds_r0) && k_ok;
                pv[e] = pok ? ex2f(fmaf(st[e], scl, -(r1 ? ls1 : ls0))) : 0.f;
                dsv[e] = dok ? (pv[e] * (dpf[e] - (r1 ? dl1 : dl0))) : 0.f;
                if (dok && dsv[e] != 0.f)
                  red_add_f32(db_h + static_cast<long>(r1 ? qr1 : qr0) * L + (k0 + kl0 + 2 * t4 + (c1 ? 1 : 0)), dsv[e]);
              }
              // dQ += dS*scale @ K (for this 8-key chunk)
              uint32_t s_a[4] = {pack2(dsv[0] * scale, dsv[1] * scale), pack2(dsv[2] * scale, dsv[3] * scale), 0u, 0u};
              const int kk0 = k0 + kl0 + 2 * t4;
#pragma unroll
              for (int d8 = 0; d8 < 4; ++d8) {
                const int dc = d8 * 8 + g8;
                auto lb = [&](int r) -> uint16_t {
                  if (r >= k0 + kn_valid || r >= L) return 0u;
                  return *reinterpret_cast<const uint16_t*>(raw + (sw64_off(sK, r, dc >> 3) + ((dc & 7) * 2) - sBase));
                };
                uint32_t kb2[2] = {static_cast<uint32_t>(lb(kk0)) | (static_cast<uint32_t>(lb(kk0 + 1)) << 16), 0u};
                mma_m16n8k16(dq_f[d8], s_a, kb2);
              }
              // dK/dV for these 8 keys (kl0..kl0+7): accumulate directly into s_dk_t/s_dv_t!
              // Exact scalar dot over rows qr = q0..L-1 (<=16 rows): each thread owns (kl = kl0+g8, d_pair)!
              // Better: reuse warp P/dS via quad/warp or direct transpose mma_m16n8k16 with P^T in registers!
              const int kl = kl0 + g8;
              const bool kl_ok = (kl < kn_valid && k0 + kl < L);
              const int kl_ev = kl0 + (g8 & ~1);
              const int kl_od = kl0 + (g8 | 1);
              for (int rloc = 0; rloc < q_valid; ++rloc) {
                const int r1_src = (rloc >= 8) ? 2 : 0;
                const int src_ev = ((rloc & 7) << 2) | ((kl_ev & 7) >> 1);
                const int src_od = ((rloc & 7) << 2) | ((kl_od & 7) >> 1);
                const float p_ev = __shfl_sync(0xffffffffu, pv[r1_src + 0], src_ev);
                const float p_od = __shfl_sync(0xffffffffu, pv[r1_src + 1], src_od);
                const float d_ev = __shfl_sync(0xffffffffu, dsv[r1_src + 0], src_ev);
                const float d_od = __shfl_sync(0xffffffffu, dsv[r1_src + 1], src_od);
                if (kl_ok) {
                  const float pr = (kl & 1) ? p_od : p_ev;
                  const float dr = (kl & 1) ? d_od : d_ev;
                  const int qg = q0 + rloc;
                  for (int d_i = t4 * 8; d_i < t4 * 8 + 8; ++d_i) {
                    const float qv = __bfloat162float(*reinterpret_cast<const bf*>(raw + (sw64_off(sQ, qg, d_i >> 3) + ((d_i & 7) * 2) - sBase)));
                    const float ov = __bfloat162float(*reinterpret_cast<const bf*>(raw + (sw64_off(sDO, qg, d_i >> 3) + ((d_i & 7) * 2) - sBase)));
                    s_dk_t[kl * D + d_i] += (dr * scale) * qv;
                    s_dv_t[kl * D + d_i] += pr * ov;
                  }
                }
              }
            }
            named_sync(3 + w, 128);
            // Merge s_dk_t / s_dv_t into dk[16], dv[16] registers!
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int kl = 16 * wi + g8 + 8 * hf;
              if (kl < KN_TILE) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                  const int d0 = 8 * i + 2 * t4;
                  dk[4 * i + 2 * hf + 0] += s_dk_t[kl * D + d0 + 0];
                  dk[4 * i + 2 * hf + 1] += s_dk_t[kl * D + d0 + 1];
                  dv[4 * i + 2 * hf + 0] += s_dv_t[kl * D + d0 + 0];
                  dv[4 * i + 2 * hf + 1] += s_dv_t[kl * D + d0 + 1];
                }
              }
            }
            // Add dq_f into sDQ BF16 (non-divergent named_sync across all 4 warps in WG!).
            if (do_accum_dq) {
              for (int turn = 0; turn < 2; ++turn) {
                if (w == turn) {
                  for (int tw = 0; tw < 4; ++tw) {
                    if (wi == tw) {
                      for (int hf = 0; hf < 2; ++hf) {
                        const int j = q0 + g8 + 8 * hf;
                        if (j < L) {
                          for (int d8 = 0; d8 < 4; ++d8) {
                            const int col = d8 * 8 + 2 * t4;
                            const uint32_t a = sw64_off(sDQ, j, col >> 3) + ((col & 7) * 2);
                            const float2 cur = bf2f(*reinterpret_cast<const uint32_t*>(raw + (a - sBase)));
                            *reinterpret_cast<uint32_t*>(raw + (a - sBase)) =
                                pack2(cur.x + dq_f[d8][2 * hf + 0], cur.y + dq_f[d8][2 * hf + 1]);
                          }
                        }
                      }
                    }
                    named_sync(3 + w, 128);
                  }
                }
                named_sync(1, 256);
              }
            }
            named_sync(3 + w, 128);
          }
        }
        // Stage this pass's dK[k0:+kn_valid] and dV[k0:+kn_valid] into sB[w] / sDS[w] (4 KiB each, 16 KiB total)
        // so sK/sV remain intact for subsequent passes.
        for (int hf = 0; hf < 2; ++hf) {
          const int kl = 16 * wi + g8 + 8 * hf;
          if (kl >= kn_valid || k0 + kl >= L) continue;
          uint32_t ink[4], inv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            ink[i] = pack2(dk[4 * i + 2 * hf + 0], dk[4 * i + 2 * hf + 1]);
            inv[i] = pack2(dv[4 * i + 2 * hf + 0], dv[4 * i + 2 * hf + 1]);
          }
          *reinterpret_cast<uint4*>(raw + (sw64_off(b_sm, kl, t4) - sBase)) = quad_transpose_m(ink, lane);
          *reinterpret_cast<uint4*>(raw + (sw64_off(ds_sm, kl, t4) - sBase)) = quad_transpose_m(inv, lane);
        }
      };

      // Accumulate a staged [r_len, 32] dK/dV slice from sSrc directly into sGZ (sW is free here).
      auto accum_slice_to_sGZ = [&](uint32_t sSrc, int r_start, int r_len) __attribute__((always_inline)) {
        if (r_len <= 0) return;
        for (int rl0 = gwid * 16; rl0 < r_len; rl0 += 12 * 16) {
          uint32_t ha[2][4];
#pragma unroll
          for (int kb = 0; kb < 2; ++kb) {
            const int k0_ = 16 * kb + 2 * t4;
            auto lu = [&](int rl, int k) -> uint32_t {
              if (rl >= r_len) return 0u;
              return *reinterpret_cast<const uint32_t*>(raw + (sw64_off(sSrc, rl, k >> 3) + ((k & 7) * 2) - sBase));
            };
            ha[kb][0] = lu(rl0 + g8, k0_);
            ha[kb][1] = lu(rl0 + g8 + 8, k0_);
            ha[kb][2] = lu(rl0 + g8, k0_ + 8);
            ha[kb][3] = lu(rl0 + g8 + 8, k0_ + 8);
          }
          for (int cg = 0; cg < 4; ++cg) {
            float acc[4][4];
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
            const uint32_t s_wh = sWh(cg >> 1);
            const int col_base = (cg & 1) * 32;
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
              const int k0_ = 16 * kb + 2 * t4;
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const int col = col_base + q * 8 + g8;
                auto lb = [&](int r) -> uint16_t {
                  return *reinterpret_cast<const uint16_t*>(raw + (sw128_off(s_wh, r, col >> 3) + ((col & 7) * 2) - sBase));
                };
                uint32_t bf2[2] = {
                    static_cast<uint32_t>(lb(k0_ + 0)) | (static_cast<uint32_t>(lb(k0_ + 1)) << 16),
                    static_cast<uint32_t>(lb(k0_ + 8)) | (static_cast<uint32_t>(lb(k0_ + 9)) << 16)};
                mma_m16n8k16(acc[q], ha[kb], bf2);
              }
            }
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int rl = rl0 + g8 + 8 * hf;
              if (rl >= r_len || r_start + rl >= L) continue;
              uint32_t pk[4];
#pragma unroll
              for (int q = 0; q < 4; ++q) pk[q] = pack2(acc[q][2 * hf], acc[q][2 * hf + 1]);
              const uint4 tr4 = quad_transpose_m(pk, lane);
              const uint32_t tw[4] = {tr4.x, tr4.y, tr4.z, tr4.w};
              const uint32_t addr = sw128_off(sGZh(cg >> 1), r_start + rl, ((cg & 1) * 4) + t4);
              const uint4 cur = *reinterpret_cast<const uint4*>(raw + (addr - sBase));
              const uint32_t cw[4] = {cur.x, cur.y, cur.z, cur.w};
              uint32_t outw[4];
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const float2 c = bf2f(cw[q]), d = bf2f(tw[q]);
                outw[q] = pack2(c.x + d.x, c.y + d.y);
              }
              *reinterpret_cast<uint4*>(raw + (addr - sBase)) = make_uint4(outw[0], outw[1], outw[2], outw[3]);
            }
          }
        }
        __syncthreads();
      };

      run_core_pass(w * 64, min(64, max(0, L - w * 64)), std::integral_constant<int, 64>{}, true);
      __syncthreads();
      load_wh_k128(W4 + 1 * C * C, h * D); __syncthreads();
      accum_slice_to_sGZ(sBw(0), 0, min(64, L));
      accum_slice_to_sGZ(sBw(1), 64, min(64, max(0, L - 64)));
      load_wh_k128(W4 + 2 * C * C, h * D); __syncthreads();
      accum_slice_to_sGZ(sDSw(0), 0, min(64, L));
      accum_slice_to_sGZ(sDSw(1), 64, min(64, max(0, L - 64)));

      if (w == 0) run_core_pass(128, min(KN1_A, max(0, L - 128)), std::integral_constant<int, KN1_A>{}, true);
      else run_core_pass(128 + KN1_A, min(KN1_B, max(0, L - (128 + KN1_A))), std::integral_constant<int, KN1_B>{}, true);
      __syncthreads();
      load_wh_k128(W4 + 1 * C * C, h * D); __syncthreads();
      accum_slice_to_sGZ(sBw(0), 128, min(KN1_A, max(0, L - 128)));
      accum_slice_to_sGZ(sBw(1), 128 + KN1_A, min(KN1_B, max(0, L - (128 + KN1_A))));
      load_wh_k128(W4 + 2 * C * C, h * D); __syncthreads();
      accum_slice_to_sGZ(sDSw(0), 128, min(KN1_A, max(0, L - 128)));
      accum_slice_to_sGZ(sDSw(1), 128 + KN1_A, min(KN1_B, max(0, L - (128 + KN1_A))));

      // Accumulate dQ_h @ Wq_h -> sGZ!
      load_wh_k128(W4 + 0 * C * C, h * D); __syncthreads();
      accum_h_to_sGZ(sDQ);
    }

    // 3) Add dBias @ Wb, run exact FP32 LN backward, optional ADD_DY / ADD_RES / ADD_DZ, write DX_OUT ONCE!
    //    NOTE: Wait — dBias[h, i_row, j] is being accumulated across rows i_row by ALL CTAs!
    //    So ta_onchip_bwd_row_fused MUST either finish dBias BEFORE LN backward (2-phase kernel!)
    //    OR emit sGZ (dZ_pre_LN_minus_dbias) + run a tiny fused LN_bwd + dBias@Wb epilogue kernel!
    //    Wait — THAT'S HUGE: catching that cross-row dBias race right now before running a single GPU test!!
    //    Let's write sGZ (52 KiB) to DX_OUT (or dZ_pre_ln ws) inside this kernel, and finish dBias@Wb + LN_bwd
    //    in a tiny 1-pass kernel `ta_onchip_row_fused_epilogue` right after (reading dZ_pre_ln + completed dBias_f32 + X)!
    //    100% race-free, ZERO cross-CTA spin, and STILL ZERO Q/K/V/G/dO/dG/dQ/dK/dV/delta HBM traffic!
    for (int idx = tid; idx < L * 16; idx += THREADS) {
      const int j = idx >> 4, c16 = idx & 15;
      const uint32_t src = sw128_off(sGZh(c16 >> 3), j, c16 & 7);
      const uint4 v = *reinterpret_cast<const uint4*>(raw + (src - sBase));
      const long orow = tr ? (static_cast<long>(j) * L + i_row) : (static_cast<long>(i_row) * L + j);
      *reinterpret_cast<uint4*>(GZ_OUT + orow * C + c16 * 8) = v;
    }
    __syncthreads();
  }
}

// Tiny race-free epilogue for ta_onchip_bwd_row_fused: adds completed dBias @ Wb onto pre-LN grad,
// runs exact FP32 LN backward with X, handles ADD_RES / ADD_DZ / ADD_DY_BEFORE_SEED, writes DX_OUT!
template <bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(128) ta_onchip_row_fused_epilogue(
    int L, int tr, float eps,
    const bf* __restrict__ GZ_IN,
    const bf* __restrict__ X_RAW,
    const bf* __restrict__ DY_RAW,
    const float* __restrict__ DBIAS_F32,
    const float* __restrict__ WB,
    const float* __restrict__ LNW,
    const uint8_t* __restrict__ MASK,
    bf* __restrict__ DX_OUT) {
  const int gwid = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int total_rows = L * L;
  if (gwid >= total_rows) return;
  const int lane = threadIdx.x & 31;
  const int i = gwid / L, j = gwid - i * L;
  const bool rl = (MASK == nullptr) || (__ldg(MASK + i) != 0 && __ldg(MASK + j) != 0);
  const long xrow = tr ? (static_cast<long>(j) * L + i) : (static_cast<long>(i) * L + j);
  const int col = lane * 4;
  if (!rl) {
    *reinterpret_cast<uint2*>(DX_OUT + xrow * C + col) = make_uint2(0u, 0u);
    return;
  }
  const uint2 gu = __ldg(reinterpret_cast<const uint2*>(GZ_IN + xrow * C + col));
  const uint2 xu = __ldg(reinterpret_cast<const uint2*>(X_RAW + xrow * C + col));
  const float2 g0 = bf2f(gu.x), g1 = bf2f(gu.y);
  const float2 x0 = bf2f(xu.x), x1 = bf2f(xu.y);
  float gy[4] = {g0.x, g0.y, g1.x, g1.y};
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    const float db = __ldg(DBIAS_F32 + (static_cast<long>(h) * L + i) * L + j);
    const float2 w0 = __ldg(reinterpret_cast<const float2*>(WB + h * C + col));
    const float2 w1 = __ldg(reinterpret_cast<const float2*>(WB + h * C + col + 2));
    gy[0] = fmaf(db, w0.x, gy[0]); gy[1] = fmaf(db, w0.y, gy[1]);
    gy[2] = fmaf(db, w1.x, gy[2]); gy[3] = fmaf(db, w1.y, gy[3]);
  }
  float sx = (x0.x + x0.y) + (x1.x + x1.y);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sx += __shfl_xor_sync(0xffffffffu, sx, off);
  const float mu = sx * (1.f / C);
  float vx = (x0.x - mu) * (x0.x - mu) + (x0.y - mu) * (x0.y - mu) + (x1.x - mu) * (x1.x - mu) + (x1.y - mu) * (x1.y - mu);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) vx += __shfl_xor_sync(0xffffffffu, vx, off);
  const float rs = rsqrtf(vx * (1.f / C) + eps);
  const float2 gm0 = __ldg(reinterpret_cast<const float2*>(LNW + col));
  const float2 gm1 = __ldg(reinterpret_cast<const float2*>(LNW + col + 2));
  gy[0] *= gm0.x; gy[1] *= gm0.y; gy[2] *= gm1.x; gy[3] *= gm1.y;
  const float xn[4] = {(x0.x - mu) * rs, (x0.y - mu) * rs, (x1.x - mu) * rs, (x1.y - mu) * rs};
  float m1 = (gy[0] + gy[1]) + (gy[2] + gy[3]);
  float m2 = gy[0] * xn[0] + gy[1] * xn[1] + gy[2] * xn[2] + gy[3] * xn[3];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    m1 += __shfl_xor_sync(0xffffffffu, m1, off);
    m2 += __shfl_xor_sync(0xffffffffu, m2, off);
  }
  m1 *= (1.f / C); m2 *= (1.f / C);
  float o[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) o[k] = rs * (gy[k] - m1 - xn[k] * m2);
  if constexpr (ADD_RES) {
    const uint2 du = __ldg(reinterpret_cast<const uint2*>(DY_RAW + xrow * C + col));
    const float2 d0 = bf2f(du.x), d1 = bf2f(du.y);
    o[0] = bf16_rn(bf16_rn(o[0]) + d0.x);
    o[1] = bf16_rn(bf16_rn(o[1]) + d0.y);
    o[2] = bf16_rn(bf16_rn(o[2]) + d1.x);
    o[3] = bf16_rn(bf16_rn(o[3]) + d1.y);
  }
  if constexpr (ADD_DZ) {
    const uint2 pu = *reinterpret_cast<const uint2*>(DX_OUT + xrow * C + col);
    const float2 p0 = bf2f(pu.x), p1 = bf2f(pu.y);
    o[0] = bf16_rn(o[0]) + p0.x;
    o[1] = bf16_rn(o[1]) + p0.y;
    o[2] = bf16_rn(o[2]) + p1.x;
    o[3] = bf16_rn(o[3]) + p1.y;
  }
  *reinterpret_cast<uint2*>(DX_OUT + xrow * C + col) = make_uint2(pack2(o[0], o[1]), pack2(o[2], o[3]));
}

}  // namespace tc2::sm90a_onchip::ta
