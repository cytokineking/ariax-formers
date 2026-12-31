// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
//
// W8-H100-TA-R4: Exact 16-bit BF16 Hopper sm_90a TriAttn (C=128, H=4, D=32, non-cluster).
//   1. w8_f1_bm128:      2 CTAs/SM (101.5 KiB, 256 compute thr/CTA, zero idle DMA WG),
//                        double-buffered W_a & sOut halves, m64n64k16 RS, LN + QKVGBias.
//   2. w8_f2f3:          Fused F2+F3 (2 CTAs/SM, 256 thr, 98 KiB SMEM):
//                        kills standalone F3, skips O/LSE write on rec0 (!SAVE_O/!SAVE_LSE),
//                        supports drop + add_res + optional emit_bias, and folds
//                        L=193..208 (e.g. L=195 = 3*64+3) fringe into 3 waves (zero 4th qt!).
//   3. w8_b2_dq_b3:      Fused B3 + atomic-free dQ Pass 1 (2 CTAs/SM, 256 thr, 100 KiB SMEM):
//                        kills standalone B3, kills 3x dQ atomics & dq_ws memset,
//                        zero dBias atomics (moved to R=4 B2_dKV), dO resident in SMEM,
//                        and folds 1..16-row fringe into 3 waves.
//   4. w8_b2_dkv_r4:     R=4 zero-atomic dK/dV Pass 2 (1 CTA/SM, 512 compute thr, 166 KiB SMEM):
//                        4x bias reuse & 4x fewer dBias TMA reduce_add_3d packets (2-stage sDB),
//                        folds Q_tail (mma_ss_n8/n16) AND K_tail + corner (kills ktail!).
//   5. w8_b1_bm128:      2 CTAs/SM (97.5 KiB, 256 compute thr/CTA, zero idle DMA WG):
//                        double-buffered dR & W_a, fused dB@Wb^T + LN_bwd, dead-row-safe
//                        where(live_pair, vjp + dY + dz_in, 0) plain store (zero seed/red_add).
//
// Zero FP8, zero cluster=4, zero cudaMalloc, CMDBUF=1 capture-safe, supports L in [64, 512]
// (incl. unpadded L=195 via bias_ld=(L+7)&~7 and lse_ld=(L+3)&~3).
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

namespace tc2::sm90a_w8::ta {

using bf = __nv_bfloat16;

constexpr int C = 128;
constexpr int NH = 4;
constexpr int D = 32;
constexpr float kScale = 0.17677669529663689f;   // 1 / sqrt(32)
constexpr float kInvScale = 5.656854249492381f;  // sqrt(32)
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kTau = 8.f;
constexpr int kMaxSmem = 232448;
constexpr int kMaxL = 4096;
constexpr int kMaskWords = kMaxL / 32;  // 128 uint32 words
static_assert(256 + (kMaskWords + 2) * 4 <= 2048, "s_m fits inside 2048B ctrl reserve");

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
  struct SmemEntry {
    const void* fn;
    int dev;
    int bytes;
  };
  static std::mutex mtx;
  // Intentionally leaked dynamic table so multi-GPU (8+ devices) processes never exhaust
  // a fixed 512-entry cap and silently drop graph-capture registrations.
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
    fprintf(stderr, "sm90a_w8 ta: cuTensorMapEncodeTiled unavailable (%s)\n", label);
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
    fprintf(stderr, "sm90a_w8 ta: cuTensorMapEncodeTiled(%s) failed: %d\n", label, static_cast<int>(st));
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
__device__ __forceinline__ void load_2d_ef(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  const uint64_t pol = l2_policy_ef();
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
__device__ __forceinline__ void load_3d_ef(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  const uint64_t pol = l2_policy_ef();
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5}], [%2], %6;\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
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
__device__ __forceinline__ void load_4d_ef(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2, int c3) {
  const uint64_t pol = l2_policy_ef();
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5, %6}], [%2], %7;\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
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
  const uint64_t pol = l2_policy_el();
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
__device__ __forceinline__ void store_3d_el(const void* map, uint32_t src, int c0, int c1, int c2) {
  const uint64_t pol = l2_policy_el();
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3, %4}], [%1], %5;\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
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
__device__ __forceinline__ void reduce_add_2d(const void* map, uint32_t src, int c0, int c1) {
  asm volatile(
      "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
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

#define W8_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define W8_D16(b) W8_D8(b), W8_D8(b+8)
#define W8_D24(b) W8_D16(b), W8_D8(b+16)
#define W8_D32(b) W8_D16(b), W8_D16(b+16)
#define W8_D64(b) W8_D32(b), W8_D32(b+32)
#define W8_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define W8_L24 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}"
#define W8_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define W8_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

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
      : W8_D8(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n64(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " W8_L32 ", %32, %33, p, 1, 1, %35, %36;\n}\n"
      : W8_D32(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n128(float (&d)[64], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " W8_L64 ", %64, %65, p, 1, 1, %67, %68;\n}\n"
      : W8_D64(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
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
      : W8_D8(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n32(float (&d)[16], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " W8_L16 ", {%16,%17,%18,%19}, %20, p, 1, 1, %22;\n}\n"
      : W8_D16(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n48(float (&d)[24], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 " W8_L24 ", {%24,%25,%26,%27}, %28, p, 1, 1, %30;\n}\n"
      : W8_D24(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " W8_L32 ", {%32,%33,%34,%35}, %36, p, 1, 1, %38;\n}\n"
      : W8_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n128(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " W8_L64 ", {%64,%65,%66,%67}, %68, p, 1, 1, %70;\n}\n"
      : W8_D64(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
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
__device__ __forceinline__ bool isfin_fast(float x) {
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}
__device__ __forceinline__ float quad_sum(float v) {
  const unsigned m = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(m, v, 1);
  return v + __shfl_xor_sync(m, v, 2);
}
__device__ __forceinline__ float quad_max(float v) {
  const unsigned m = 0xfu << (threadIdx.x & 28u);
  v = fmaxf(v, __shfl_xor_sync(m, v, 1));
  return fmaxf(v, __shfl_xor_sync(m, v, 2));
}
// Warp-convergent quad reductions: caller must guarantee all 32 lanes participate.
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
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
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
template <int NumBlk, int TileN, int OutCount>
__device__ __forceinline__ void load_bias_tile_transposed_f32(
    uint32_t bt_addr, int tq, int tch, float (&dst)[OutCount]) {
#pragma unroll
  for (int blk = 0; blk < NumBlk; ++blk) {
    const int row = blk * 16 + tq;
    const uint32_t swz_off = static_cast<uint32_t>(tch ^ (row & 7)) << 4;
    uint32_t packed[4];
    ldsm_x4_t(bt_addr + static_cast<uint32_t>(row) * 128u + swz_off, packed);
    const int out_base = blk * 8;
    const float2 p0 = bf2f(packed[0]);
    const float2 p1 = bf2f(packed[1]);
    dst[out_base + 0] = p0.x;
    dst[out_base + 1] = p0.y;
    dst[out_base + 2] = p1.x;
    dst[out_base + 3] = p1.y;
    if constexpr (TileN > 8) {
      const float2 p2 = bf2f(packed[2]);
      const float2 p3 = bf2f(packed[3]);
      dst[out_base + 4] = p2.x;
      dst[out_base + 5] = p2.y;
      dst[out_base + 6] = p3.x;
      dst[out_base + 7] = p3.y;
    }
  }
}
__device__ __forceinline__ void gate_silu_bwd_bf16x2(
    float2 gate_val, float2 out_val, float du0, float du1,
    uint32_t& da_pk, uint32_t& dg_pk) {
  const float sig0 = sigmoid_t(gate_val.x);
  const float sig1 = sigmoid_t(gate_val.y);
  // Keep the original FP32 product order before rounding the gate gradient to BF16.
  const float gated0 = (du0 * out_val.x) * sig0;
  const float gated1 = (du1 * out_val.y) * sig1;
  da_pk = pack2(du0 * sig0, du1 * sig1);
  dg_pk = pack2(gated0 * (1.f - sig0), gated1 * (1.f - sig1));
}
__device__ __forceinline__ void ln_fwd_moments_128(
    const uint32_t (&xa)[8][4], float eps,
    float& mu0, float& rstd0, float& mu1, float& rstd1) {
  constexpr float kInvChan = 1.0f / static_cast<float>(C);
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int grp = 0; grp < 8; ++grp) {
    const float2 lo0 = bf2f(xa[grp][0]); s0 += lo0.x + lo0.y;
    const float2 lo1 = bf2f(xa[grp][2]); s0 += lo1.x + lo1.y;
    const float2 hi0 = bf2f(xa[grp][1]); s1 += hi0.x + hi0.y;
    const float2 hi1 = bf2f(xa[grp][3]); s1 += hi1.x + hi1.y;
  }
  mu0 = quad_sum(s0) * kInvChan;
  mu1 = quad_sum(s1) * kInvChan;
  float v0 = 0.f, v1 = 0.f;
#pragma unroll
  for (int grp = 0; grp < 8; ++grp) {
    const float2 lo0 = bf2f(xa[grp][0]);
    const float d0x = lo0.x - mu0, d0y = lo0.y - mu0;
    v0 += d0x * d0x + d0y * d0y;
    const float2 lo1 = bf2f(xa[grp][2]);
    const float d1x = lo1.x - mu0, d1y = lo1.y - mu0;
    v0 += d1x * d1x + d1y * d1y;
    const float2 hi0 = bf2f(xa[grp][1]);
    const float e0x = hi0.x - mu1, e0y = hi0.y - mu1;
    v1 += e0x * e0x + e0y * e0y;
    const float2 hi1 = bf2f(xa[grp][3]);
    const float e1x = hi1.x - mu1, e1y = hi1.y - mu1;
    v1 += e1x * e1x + e1y * e1y;
  }
  rstd0 = rsqrtf(quad_sum(v0) * kInvChan + eps);
  rstd1 = rsqrtf(quad_sum(v1) * kInvChan + eps);
}
__device__ __forceinline__ void ln_affine_pack_128(
    const uint32_t (&src)[8][4], uint32_t (&dst)[8][4],
    const float* gamma_ptr, const float* beta_ptr, int t4,
    float mu0, float rstd0, float mu1, float rstd1,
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
          ? pack2(fmaf((x_lo.x - mu0) * rstd0, gv.x, bv.x),
                  fmaf((x_lo.y - mu0) * rstd0, gv.y, bv.y))
          : 0u;
      dst[grp][2 * half + 1] = live1
          ? pack2(fmaf((x_hi.x - mu1) * rstd1, gv.x, bv.x),
                  fmaf((x_hi.y - mu1) * rstd1, gv.y, bv.y))
          : 0u;
    }
  }
}
template <typename AddrFn>
__device__ __forceinline__ void ln_bwd_stats_128(
    AddrFn&& chunk_addr, int lcol8, int t4,
    const float* gamma_ptr, float eps,
    const float (&mu)[2], float (&rstd)[2],
    float (&gy)[64], float (&mean1)[2], float (&mean2)[2]) {
  constexpr float kInvChan = 1.0f / static_cast<float>(C);
  float var_acc[2] = {0.f, 0.f};
#pragma unroll
  for (int grp = 0; grp < 8; ++grp) {
    uint32_t x_frag[4];
    ldsm_x4(chunk_addr(2 * grp + lcol8), x_frag);
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      const int row_sel = slot & 1;
      const float2 x_pair = bf2f(x_frag[slot]);
      const float diff_x = x_pair.x - mu[row_sel];
      const float diff_y = x_pair.y - mu[row_sel];
      var_acc[row_sel] += diff_x * diff_x + diff_y * diff_y;
    }
  }
  rstd[0] = rsqrtf(quad_sum(var_acc[0]) * kInvChan + eps);
  rstd[1] = rsqrtf(quad_sum(var_acc[1]) * kInvChan + eps);
  float acc_m1[2] = {0.f, 0.f};
  float acc_m2[2] = {0.f, 0.f};
#pragma unroll
  for (int grp = 0; grp < 8; ++grp) {
    uint32_t x_frag[4];
    ldsm_x4(chunk_addr(2 * grp + lcol8), x_frag);
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      const int sub = 2 * grp + (slot >> 1);
      const int row_sel = slot & 1;
      const int ch = 8 * sub + 2 * t4;
      const float2 gv = *reinterpret_cast<const float2*>(gamma_ptr + ch);
      const float2 x_pair = bf2f(x_frag[slot]);
      const float g0 = gy[4 * sub + 2 * row_sel] * gv.x;
      const float g1 = gy[4 * sub + 2 * row_sel + 1] * gv.y;
      gy[4 * sub + 2 * row_sel] = g0;
      gy[4 * sub + 2 * row_sel + 1] = g1;
      acc_m1[row_sel] += g0 + g1;
      acc_m2[row_sel] += g0 * (x_pair.x - mu[row_sel]) * rstd[row_sel]
                       + g1 * (x_pair.y - mu[row_sel]) * rstd[row_sel];
    }
  }
  mean1[0] = quad_sum(acc_m1[0]) * kInvChan;
  mean1[1] = quad_sum(acc_m1[1]) * kInvChan;
  mean2[0] = quad_sum(acc_m2[0]) * kInvChan;
  mean2[1] = quad_sum(acc_m2[1]) * kInvChan;
}
__device__ __forceinline__ void ln_bwd_stats_from_frag_128(
    const uint32_t (&xa)[8][4], int t4,
    const float* gamma_ptr, float eps,
    const float (&mu)[2], float (&rstd)[2],
    float (&gy)[64], float (&mean1)[2], float (&mean2)[2]) {
  constexpr float kInvChan = 1.0f / static_cast<float>(C);
  float var_acc[2] = {0.f, 0.f};
#pragma unroll
  for (int grp = 0; grp < 8; ++grp) {
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      const int row_sel = slot & 1;
      const float2 x_pair = bf2f(xa[grp][slot]);
      const float diff_x = x_pair.x - mu[row_sel];
      const float diff_y = x_pair.y - mu[row_sel];
      var_acc[row_sel] += diff_x * diff_x + diff_y * diff_y;
    }
  }
  rstd[0] = rsqrtf(quad_sum(var_acc[0]) * kInvChan + eps);
  rstd[1] = rsqrtf(quad_sum(var_acc[1]) * kInvChan + eps);
  float acc_m1[2] = {0.f, 0.f};
  float acc_m2[2] = {0.f, 0.f};
#pragma unroll
  for (int grp = 0; grp < 8; ++grp) {
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      const int sub = 2 * grp + (slot >> 1);
      const int row_sel = slot & 1;
      const int ch = 8 * sub + 2 * t4;
      const float2 gv = *reinterpret_cast<const float2*>(gamma_ptr + ch);
      const float2 x_pair = bf2f(xa[grp][slot]);
      const float g0 = gy[4 * sub + 2 * row_sel] * gv.x;
      const float g1 = gy[4 * sub + 2 * row_sel + 1] * gv.y;
      gy[4 * sub + 2 * row_sel] = g0;
      gy[4 * sub + 2 * row_sel + 1] = g1;
      acc_m1[row_sel] += g0 + g1;
      acc_m2[row_sel] += g0 * (x_pair.x - mu[row_sel]) * rstd[row_sel]
                       + g1 * (x_pair.y - mu[row_sel]) * rstd[row_sel];
    }
  }
  mean1[0] = quad_sum(acc_m1[0]) * kInvChan;
  mean1[1] = quad_sum(acc_m1[1]) * kInvChan;
  mean2[0] = quad_sum(acc_m2[0]) * kInvChan;
  mean2[1] = quad_sum(acc_m2[1]) * kInvChan;
}
__device__ __forceinline__ void write_f1_bias_rowpair(
    bf* __restrict__ bias_ptr, int L, int bias_ld,
    const uint8_t* __restrict__ mask_ptr, bool all_dead,
    int t4, bool inb0, bool inb1, int ic0, int jc0, int ic1, int jc1,
    const float (&acc)[8], float inv_scale) {
#pragma unroll
  for (int row_sel = 0; row_sel < 2; ++row_sel) {
    if (row_sel ? inb1 : inb0) {
      const int ic = row_sel ? ic1 : ic0;
      const int jc = row_sel ? jc1 : jc0;
      const bool keep = !mask_ptr || (__ldg(mask_ptr + jc) != 0) || (jc == 0 && all_dead);
#pragma unroll
      for (int head_slot = 0; head_slot < 2; ++head_slot) {
        const int head_idx = 2 * t4 + head_slot;
        const float out_val = keep ? (acc[2 * row_sel + head_slot] * inv_scale) : -INFINITY;
        const long lin_idx = (static_cast<long>(head_idx) * L + ic) * bias_ld + jc;
        bias_ptr[lin_idx] = __float2bfloat16_rn(out_val);
      }
    }
  }
}
__device__ __forceinline__ uint32_t sw128_off(uint32_t base, int row, int c16) {
  return base + static_cast<uint32_t>(row) * 128u + (static_cast<uint32_t>(c16 ^ (row & 7)) << 4);
}
__device__ __forceinline__ uint32_t sw64_off(uint32_t base, int row, int c16) {
  return base + static_cast<uint32_t>(row) * 64u + (static_cast<uint32_t>(c16 ^ ((row >> 1) & 3)) << 4);
}
template <int N> __device__ __forceinline__ void reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int N> __device__ __forceinline__ void reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  const uint32_t n = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n32(float (&d)[16], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " W8_L16 ", %16, %17, p, 1, 1, %19, %20;\n}\n"
      : W8_D16(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n40(float (&d)[20], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %22, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, "
      "%20, %21, p, 1, 1, %23, %24;\n}\n"
      : W8_D16(0), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
      : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
__device__ __forceinline__ void mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint16_t load_keep_u8x2(const uint8_t* p) {
  return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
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
__device__ __forceinline__ void init_mask_bits(
    uint32_t* s_m, int L, const uint8_t* __restrict__ MASK, int tid) {
  if (tid < 32) {
    const int nw = min((L + 31) >> 5, kMaskWords);
    const int n_words = min(kMaskWords, ((L + 127) & ~127) >> 5);
    uint32_t has_dead = 0u;
    uint32_t any_live = 0u;
    if (MASK == nullptr) {
      any_live = (L > 0) ? 1u : 0u;
      for (int i = tid; i < nw; i += 32) {
        const int rem = L - i * 32;
        s_m[i] = (rem >= 32) ? 0xffffffffu : ((1u << rem) - 1u);
      }
      for (int i = nw + tid; i < n_words; i += 32) s_m[i] = 0u;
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
      for (int i = nw + tid; i < n_words; i += 32) s_m[i] = 0u;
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
__device__ __forceinline__ void sanitize_tile_n(
    uint8_t* tile_sm, uint32_t m_lo, uint32_t m_hi, int T_, int N) {
  if (T_ < N) {
    const uint32_t mw = (T_ < 32) ? m_lo : m_hi;
    if (((mw >> (T_ & 31)) & 1u) == 0u) {
      uint4* p = reinterpret_cast<uint4*>(tile_sm + T_ * 64);
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      p[0] = z; p[1] = z; p[2] = z; p[3] = z;
    }
  }
}
__device__ __forceinline__ void store_head_o_sw128(
    uint32_t sPanel, int h_in_panel, int lrow, int lcol8,
    const float (&o)[16], float inv0, float inv1) {
  const int c8_base = (h_in_panel << 2);
#pragma unroll
  for (int i2 = 0; i2 < 2; ++i2) {
    const int c8 = c8_base + 2 * i2 + lcol8;
    const uint32_t addr = sPanel + lrow * 128 + ((c8 ^ (lrow & 7)) << 4);
    stsm_x4(addr,
            pack2(o[8 * i2 + 0] * inv0, o[8 * i2 + 1] * inv0),
            pack2(o[8 * i2 + 2] * inv1, o[8 * i2 + 3] * inv1),
            pack2(o[8 * i2 + 4] * inv0, o[8 * i2 + 5] * inv0),
            pack2(o[8 * i2 + 6] * inv1, o[8 * i2 + 7] * inv1));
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
__device__ __forceinline__ void emit_bias_row_from_vals(
    int L, int bias_ld, int i_row, int j_row, int tr_out,
    float v0, float v1, float v2, float v3,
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
  const float mu = warp_sum((v0 + v1) + (v2 + v3)) * (1.f / C);
  const float v = warp_sum((v0 - mu) * (v0 - mu) + (v1 - mu) * (v1 - mu) +
                           (v2 - mu) * (v2 - mu) + (v3 - mu) * (v3 - mu));
  const float rs = rsqrtf(v * (1.f / C) + eps_next);
  const float2 gm0 = __ldg(reinterpret_cast<const float2*>(gm_next + col));
  const float2 gm1 = __ldg(reinterpret_cast<const float2*>(gm_next + col + 2));
  const float2 bt0 = __ldg(reinterpret_cast<const float2*>(bt_next + col));
  const float2 bt1 = __ldg(reinterpret_cast<const float2*>(bt_next + col + 2));
  const float y0 = bf16_rn(fmaf((v0 - mu) * rs, gm0.x, bt0.x));
  const float y1 = bf16_rn(fmaf((v1 - mu) * rs, gm0.y, bt0.y));
  const float y2 = bf16_rn(fmaf((v2 - mu) * rs, gm1.x, bt1.x));
  const float y3 = bf16_rn(fmaf((v3 - mu) * rs, gm1.y, bt1.y));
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

// ---------------------------------------------------------------------------
// 0. Mask live check (1 tiny CTA; skipped when MASK == nullptr or !emit_bias)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) w8_any_live(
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

// ===========================================================================
// KERNEL 1: 2-CTA/SM W4-6 Template F1 (BM=128, 2 compute WGs, double-buf W & sOut)
// ===========================================================================
namespace w8_f1 {
constexpr int BM = 128, THREADS = 256;
constexpr int WT = C * C;       // 32 KiB per projection
constexpr int WBT = 16 * C;     // 4 KiB
constexpr int XT = BM * C;      // 32 KiB (reused as 2 x [BM, 64] sOut halves!)
constexpr int SMEM = (2 * WT + XT + WBT) * 2 + 2 * C * 4 + 512;  // 103,936 B (101.5 KiB)
static_assert(SMEM * 2 <= kMaxSmem, "w8_f1 2 CTAs/SM smem");
}  // namespace w8_f1

template <bool SKIP_BIAS>
__global__ void __launch_bounds__(w8_f1::THREADS, 2) w8_f1_bm128_kernel(
    int L, int bias_ld, int T, int nchunks, int ntiles, float eps, float inv_scale, int tr,
    const __grid_constant__ CUtensorMap tma_x,
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_wb,
    const float* __restrict__ LNW, const float* __restrict__ LNB,
    const uint8_t* __restrict__ MASK,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_g,
    bf* __restrict__ BIAS,
    const int* __restrict__ ANY_LIVE) {
  using namespace w8_f1;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  const uint32_t sW = sBase;
  const uint32_t sX = sW + 2 * WT * 2;
  const uint32_t sWb = sX + XT * 2;
  const uint32_t sGB = sWb + WBT * 2;
  const uint32_t bar0 = sGB + 2 * C * 4;
  float* gb = reinterpret_cast<float*>(raw + (sGB - sBase));
  const uint32_t bx = bar0;
  const uint32_t bwb = bar0 + 8;
  auto bwf = [&](int s) { return bar0 + 16 + 8 * s; };
  auto bwe = [&](int s) { return bar0 + 32 + 8 * s; };

  const int tid = threadIdx.x, w = tid >> 7, Tt = tid & 127;
  const int wi = Tt >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int cpr = (L + 63) >> 6;
  const int t_idx = blockIdx.x;
  if (t_idx >= ntiles) return;

  gb[tid] = (tid < C) ? __ldg(LNW + tid) : __ldg(LNB + tid - C);
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    bar_init(bars + 0, 1);
    bar_init(bars + 1, 1);
    bar_init(bars + 2, 1);
    bar_init(bars + 3, 1);
    bar_init(bars + 4, 8);
    bar_init(bars + 5, 8);
    bar_init_fence();
  }
  __syncthreads();

  if (tid == 0) {
    prefetch_map(&tma_x); prefetch_map(&tma_w);
    if constexpr (!SKIP_BIAS) prefetch_map(&tma_wb);
    expect_tx(bx, XT * 2);
    for (int k = 0; k < 2; ++k) {
      const int cid = min(2 * t_idx + k, nchunks - 1);
      if (tr) {
        const int ik = cid / cpr, jk = (cid - ik * cpr) * 64;
        for (int kh = 0; kh < 2; ++kh)
          load_4d(&tma_x, sX + (kh * BM * 64 + k * 64 * 64) * 2, bx, kh * 64, jk, ik, 0);
      } else {
        const int r0 = cid * 64;
        for (int kh = 0; kh < 2; ++kh)
          load_2d(&tma_x, sX + (kh * BM * 64 + k * 64 * 64) * 2, bx, kh * 64, r0);
      }
    }
    expect_tx(bwf(0), WT * 2);
    for (int kh = 0; kh < 2; ++kh) load_2d(&tma_w, sW + kh * C * 128, bwf(0), kh * 64, 0);
    if constexpr (!SKIP_BIAS) {
      expect_tx(bwb, WBT * 2);
      for (int kh = 0; kh < 2; ++kh) load_2d(&tma_wb, sWb + kh * 16 * 128, bwb, kh * 64, 0);
    }
  }

  const int cid_w = 2 * t_idx + w;
  const bool valid_w = (cid_w < nchunks);
  const int cid_c = valid_w ? cid_w : (nchunks - 1);
  const int i0_c = tr ? (cid_c / cpr) : ((cid_c * 64) / L);
  const int j0_c = tr ? ((cid_c - i0_c * cpr) * 64) : (cid_c * 64 - i0_c * L);
  const int r0_w = cid_c * 64;
  const int split_c = tr ? 64 : (L - j0_c);

  auto chunk_x = [&](int c16) {
    return sX + (c16 >> 3) * BM * 128 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4);
  };
  auto chunk_o = [&](int nh, int c8) {
    return sX + nh * BM * 128 + lrow * 128 + ((c8 ^ (lrow & 7)) << 4);
  };

  wait(bx, 0);
  uint32_t xa[8][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) ldsm_x4(chunk_x(2 * kb + lcol8), xa[kb]);
  float mu0, r0, mu1, r1;
  ln_fwd_moments_128(xa, eps, mu0, r0, mu1, r1);
  const int row_base = 16 * wi + g8, row_alt = row_base + 8;
  const bool wr0 = (row_base >= split_c), wr1 = (row_alt >= split_c);
  const int ic0 = wr0 ? (i0_c + 1) : i0_c, jc0 = wr0 ? (row_base - split_c) : (j0_c + row_base);
  const int ic1 = wr1 ? (i0_c + 1) : i0_c, jc1 = wr1 ? (row_alt - split_c) : (j0_c + row_alt);
  const bool inb0 = tr ? (jc0 < L) : ((r0_w + row_base) < T);
  const bool inb1 = tr ? (jc1 < L) : ((r0_w + row_alt) < T);
  const bool live0 = valid_w && inb0 && (!MASK || (__ldg(MASK + ic0) && __ldg(MASK + jc0)));
  const bool live1 = valid_w && inb1 && (!MASK || (__ldg(MASK + ic1) && __ldg(MASK + jc1)));
  uint32_t ya[8][4];
  ln_affine_pack_128(xa, ya, gb, gb + C, t4, mu0, r0, mu1, r1, live0, live1);
  __syncthreads();

  const CUtensorMap* omaps[4] = {&tma_q, &tma_k, &tma_v, &tma_g};
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int cs = c & 1, cph = (c >> 1) & 1;
    if (tid == 0 && c + 1 < 4) {
      const int ns = (c + 1) & 1, nph = ((c + 1) >> 1) & 1;
      wait(bwe(ns), nph ^ 1);
      expect_tx(bwf(ns), WT * 2);
      for (int kh = 0; kh < 2; ++kh)
        load_2d(&tma_w, sW + ns * WT * 2 + kh * C * 128, bwf(ns), kh * 64, (c + 1) * C);
    }
    wait(bwf(cs), cph);
    const uint32_t sw_c = sW + cs * WT * 2;
    float acc0[32], acc1[32];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
      mma_rs_n64<0>(acc0, ya[kb], desc_k128(sw_c + (kb >> 2) * C * 128 + (kb & 3) * 32), kb ? 1u : 0u);
    wg_commit();
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
      mma_rs_n64<0>(acc1, ya[kb], desc_k128(sw_c + (kb >> 2) * C * 128 + 64 * 128 + (kb & 3) * 32), kb ? 1u : 0u);
    wg_commit();
    wg_wait<1>();
    fence_regs(acc0);
    if (c > 0) {
      if (Tt == 0 && valid_w) bulk_wait_read<1>();
      named_sync(1 + w, 128);
    }
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2)
      stsm_x4(chunk_o(0, 2 * i2 + lcol8),
              pack2(acc0[8 * i2], acc0[8 * i2 + 1]), pack2(acc0[8 * i2 + 2], acc0[8 * i2 + 3]),
              pack2(acc0[8 * i2 + 4], acc0[8 * i2 + 5]), pack2(acc0[8 * i2 + 6], acc0[8 * i2 + 7]));
    fence_proxy_async();
    named_sync(1 + w, 128);
    if (Tt == 0 && valid_w) {
      if (tr) store_3d_el(omaps[c], sX + 64 * w * 128, 0, j0_c, i0_c);
      else store_2d_el(omaps[c], sX + 64 * w * 128, 0, r0_w);
      bulk_commit();
    }
    wg_wait<0>();
    fence_regs(acc1);
    if (lane == 0) arrive(bwe(cs));
    if (c > 0) {
      if (Tt == 0 && valid_w) bulk_wait_read<1>();
      named_sync(1 + w, 128);
    }
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2)
      stsm_x4(chunk_o(1, 2 * i2 + lcol8),
              pack2(acc1[8 * i2], acc1[8 * i2 + 1]), pack2(acc1[8 * i2 + 2], acc1[8 * i2 + 3]),
              pack2(acc1[8 * i2 + 4], acc1[8 * i2 + 5]), pack2(acc1[8 * i2 + 6], acc1[8 * i2 + 7]));
    fence_proxy_async();
    named_sync(1 + w, 128);
    if (Tt == 0 && valid_w) {
      if (tr) store_3d_el(omaps[c], sX + BM * 128 + 64 * w * 128, 64, j0_c, i0_c);
      else store_2d_el(omaps[c], sX + BM * 128 + 64 * w * 128, 64, r0_w);
      bulk_commit();
    }
  }
  if constexpr (!SKIP_BIAS) {
    wait(bwb, 0);
    float acc[8];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
      mma_rs_n16<0>(acc, ya[kb], desc_k128(sWb + (kb >> 2) * 16 * 128 + (kb & 3) * 32), kb ? 1u : 0u);
    wg_commit();
    wg_wait<0>();
    fence_regs(acc);
    if (t4 < 2 && valid_w) {
      const bool all_dead = (ANY_LIVE != nullptr && *ANY_LIVE == 0);
      write_f1_bias_rowpair(BIAS, L, bias_ld, MASK, all_dead, t4, inb0, inb1, ic0, jc0, ic1, jc1, acc, inv_scale);
    }
  }
  if (Tt == 0 && valid_w) bulk_wait_read<0>();
}

// ===========================================================================
// KERNEL 1B: Persistent W4-Pinned F1 (384 thr, 197.5 KiB, exact ta_flat_front
//   template with bias_ld_of(L) for unaligned L=195!)
// ===========================================================================
namespace w8_f1p {
constexpr int BM = 128, NX = 2, XT = BM * C, WT = 4 * C * C, WBT = 16 * C, THREADS = 384;
constexpr int SMEM = (WT + WBT + NX * XT) * 2 + 2 * C * 4 + 512;
static_assert(SMEM <= kMaxSmem, "w8_f1p smem");
}  // namespace w8_f1p

template <bool SKIP_BIAS, bool PRE_PDL = true>
__global__ void __launch_bounds__(w8_f1p::THREADS, 1) w8_f1_flat_p_kernel(
    int L, int bias_ld, int T, int nchunks, int ntiles, float eps, float inv_scale, int tr,
    const __grid_constant__ CUtensorMap tma_x,
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_wb,
    const float* __restrict__ LNW, const float* __restrict__ LNB,
    const uint8_t* __restrict__ MASK,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_g,
    bf* __restrict__ BIAS,
    const int* __restrict__ ANY_LIVE,
    const bf* __restrict__ BIAS_IN_REPACK = nullptr,
    int bias_in_ld = 0) {
  using namespace w8_f1p;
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
  if constexpr (PRE_PDL) {
    if (tid == 0) {
      prefetch_map(&tma_w); prefetch_map(&tma_wb); prefetch_map(&tma_x);
      expect_tx(wf, (WT + WBT) * 2);
      for (int kh = 0; kh < 2; ++kh) {
        for (int nb = 0; nb < 2; ++nb) load_2d(&tma_w, sW + (kh * 4 * C + nb * 256) * 128, wf, kh * 64, nb * 256);
        load_2d(&tma_wb, sWb + kh * 16 * 128, wf, kh * 64, 0);
      }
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
      if constexpr (!PRE_PDL) {
        prefetch_map(&tma_w); prefetch_map(&tma_wb); prefetch_map(&tma_x);
        expect_tx(wf, (WT + WBT) * 2);
        for (int kh = 0; kh < 2; ++kh) {
          for (int nb = 0; nb < 2; ++nb) load_2d(&tma_w, sW + (kh * 4 * C + nb * 256) * 128, wf, kh * 64, nb * 256);
          load_2d(&tma_wb, sWb + kh * 16 * 128, wf, kh * 64, 0);
        }
      }
      int st = 0, ph = 0;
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
              load_4d(&tma_x, sX + (st * XT + kh * BM * 64 + k * 64 * 64) * 2, xf(st), kh * 64, jk, ik, 0);
          } else {
            const int r0 = cid * 64;
            for (int kh = 0; kh < 2; ++kh)
              load_2d(&tma_x, sX + (st * XT + kh * BM * 64 + k * 64 * 64) * 2, xf(st), kh * 64, r0);
          }
        }
        if (++st == NX) { st = 0; ph ^= 1; }
      }
      tc2::trunk::l2_pdl::pdl_launch_dependents();
    } else if constexpr (SKIP_BIAS) {
      // Repack unaligned bias_in (ld % 8 != 0) into aligned sbias_buf on the 96 otherwise-idle wg==0 threads (tid 32..127)!
      if (tid >= 32 && BIAS_IN_REPACK != nullptr && BIAS != nullptr) {
        const int w_r = (tid - 32) >> 5;  // 0..2
        const int ln = tid & 31;          // 0..31
        const int total_rows = NH * L;
        const int step_r = static_cast<int>(gridDim.x) * 3;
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
    float mu0, r0, mu1, r1;
    ln_fwd_moments_128(xa, eps, mu0, r0, mu1, r1);
    const int row_base = 16 * wi + g8, row_alt = row_base + 8;
    const bool wr0 = (row_base >= split_c), wr1 = (row_alt >= split_c);
    const int ic0 = wr0 ? (i0_c + 1) : i0_c, jc0 = wr0 ? (row_base - split_c) : (j0_c + row_base);
    const int ic1 = wr1 ? (i0_c + 1) : i0_c, jc1 = wr1 ? (row_alt - split_c) : (j0_c + row_alt);
    const bool inb0 = tr ? (jc0 < L) : ((r0_w + row_base) < T);
    const bool inb1 = tr ? (jc1 < L) : ((r0_w + row_alt) < T);
    const bool live0 = valid_w && inb0 && (!MASK || (__ldg(MASK + ic0) && __ldg(MASK + jc0)));
    const bool live1 = valid_w && inb1 && (!MASK || (__ldg(MASK + ic1) && __ldg(MASK + jc1)));
    uint32_t ya[8][4];
    ln_affine_pack_128(xa, ya, gb, gb + C, t4, mu0, r0, mu1, r1, live0, live1);
    const CUtensorMap* omaps[4] = {&tma_q, &tma_k, &tma_v, &tma_g};
    float accs[2][64];
    auto issue = [&](float (&acc)[64], int c) __attribute__((always_inline)) {
      wg_fence();
#pragma unroll
      for (int grp = 0; grp < 8; ++grp)
        mma_rs_n128<0>(acc, ya[grp], desc_k128(sW + ((grp >> 2) * 4 * C + c * C) * 128 + (grp & 3) * 32), grp ? 1u : 0u);
      wg_commit();
    };
    issue(accs[0], 0);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float (&acc)[64] = accs[c & 1];
      if (c + 1 < 4) { issue(accs[(c + 1) & 1], c + 1); wg_wait<1>(); } else wg_wait<0>();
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
          if (tr) store_3d_el(omaps[c], xs + kh * BM * 128 + 64 * w * 128, kh * 64, j0_c, i0_c);
          else store_2d_el(omaps[c], xs + kh * BM * 128 + 64 * w * 128, kh * 64, r0_w);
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
        write_f1_bias_rowpair(BIAS, L, bias_ld, MASK, all_dead, t4, inb0, inb1, ic0, jc0, ic1, jc1, acc, inv_scale);
      }
    }
    if (Tt == 0 && valid_w) bulk_wait_read<0>();
    release_ring_stage(3 + w, xe(st), lane, st, ph, NX);
  }
}

// ===========================================================================
// KERNEL 2: FUSED F2+F3 (2 CTAs/SM, 256 thr = 2 WGs, 98 KiB SMEM)
// ===========================================================================
namespace w8_f23 {
constexpr int BM = 64, BN = 64, THREADS = 256;
constexpr int QT = BM * D;          // 2048 bf16 = 4 KiB
constexpr int KVT = BN * D;         // 2048 bf16 = 4 KiB
constexpr int BT = BM * BN;         // 4096 bf16 = 8 KiB
constexpr int PT = BM * C;          // 8192 bf16 = 16 KiB
constexpr int KV_STG = 2 * KVT;     // 4096 bf16 = 8 KiB (K+V for 1 head)
// sKV (32 KiB, reused as sWo) + sB (32 KiB, reused as sG+sZ) + sOg (16 KiB) + sOr (16 KiB) + ctrl (2 KiB)
constexpr int SMEM = (2 * 2 * KV_STG + 2 * 2 * BT + 2 * PT) * 2 + 2048;
static_assert(SMEM == 100352 && SMEM * 2 <= kMaxSmem, "w8_f23 2 CTAs/SM smem");
}  // namespace w8_f23

template <bool SAVE_O, bool SAVE_LSE, bool ADD_RES, bool HAS_DROP, bool EMIT_BIAS,
          int TAIL_N>
__global__ void __launch_bounds__(w8_f23::THREADS, 2) w8_f2f3_kernel(
    int L, int bias_ld, int bias_out_ld, int lse_ld, int qt_used, int nk_full, int tail_k, int rem_q,
    int tr, float scl, float eps_next, float inv_scale, int bias_out_tr,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_g,
    const __grid_constant__ CUtensorMap omap,
    const __grid_constant__ CUtensorMap womap,
    const __grid_constant__ CUtensorMap xmap,
    const __grid_constant__ CUtensorMap ymap,
    const bf* __restrict__ Q_RAW,
    const bf* __restrict__ K_RAW,
    const bf* __restrict__ V_RAW,
    const bf* __restrict__ B_RAW,
    const bf* __restrict__ G_RAW,
    const bf* __restrict__ X_RAW,
    bf* __restrict__ O_RAW,
    bf* __restrict__ Y_RAW,
    float* __restrict__ LSE,
    const float* __restrict__ GB,
    const float* __restrict__ BO,
    const uint8_t* __restrict__ MASK,
    const uint8_t* __restrict__ KEEP_U8,
    const float* __restrict__ KR_PTR,
    const int* __restrict__ ANY_LIVE,
    const float* __restrict__ LNW_NEXT,
    const float* __restrict__ LNB_NEXT,
    const bf* __restrict__ WB16_NEXT,
    bf* __restrict__ BIAS_OUT) {
  using namespace w8_f23;
  constexpr bool HAS_TAIL = (TAIL_N > 0);
  const int nk_total = nk_full + (HAS_TAIL ? 1 : 0);

  // Swizzle qt so qt_used-1 (folded tail!) runs FIRST in Wave 1!
  const int qt = qt_used - 1 - (static_cast<int>(blockIdx.x) % qt_used);
  const int row_i = static_cast<int>(blockIdx.x) / qt_used;
  if (row_i >= L) return;

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  const uint32_t sKV = sBase;                         // 32 KiB
  const uint32_t sB  = sKV + 2 * 2 * KV_STG * 2;      // 32 KiB
  const uint32_t sOg = sB  + 2 * 2 * BT * 2;          // 16 KiB (2 x [64,64] SW128 panels = 8192 B each)
  const uint32_t sOr = sOg + PT * 2;                  // 16 KiB (used for initial sQ staging, then tail KV)
  tc2::trunk::l2_pdl::pdl_wait();
  const uint32_t bar0 = sOr + PT * 2;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + (bar0 - sBase) + 256u);

  auto sK_ = [&](int w, int st) { return sKV + (w * 2 + st) * KV_STG * 2; };
  auto sV_ = [&](int w, int st) { return sK_(w, st) + KVT * 2; };
  auto sB_ = [&](int w, int st) { return sB  + (w * 2 + st) * BT * 2; };
  auto bkv = [&](int w, int st) { return bar0 + 8u * (w * 2 + st); };
  auto bb  = [&](int w, int st) { return bar0 + 8u * (4 + w * 2 + st); };
  auto bq_ = [&](int w) { return bar0 + 8u * (8 + w); };
  const uint32_t bepi = bar0 + 8u * 10;

  const int tid = threadIdx.x, w = tid >> 7, Tt = tid & 127;
  const int wi = Tt >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  const bool bias_tma_ok = ((bias_ld & 7) == 0);

  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    for (int i = 0; i < 11; ++i) bar_init(bars + i, 1);
    bar_init_fence();
  }
  init_mask_bits(s_m, L, MASK, tid);
  __syncthreads();

  const bool has_dead = (s_m[kMaskWords] != 0u);
  const bool row_live = !has_dead || mask_bit(s_m, row_i);
  const int all_dead = EMIT_BIAS ? ((ANY_LIVE != nullptr) ? ((*ANY_LIVE == 0) ? 1 : 0)
                                                          : ((s_m[kMaskWords + 1] == 0u) ? 1 : 0))
                                 : 0;

  if (__builtin_expect(!row_live, 0)) {
    const int q_base = qt * BM;
    for (int idx = tid; idx < BM * (C / 4); idx += THREADS) {
      const int rl = idx / (C / 4), c4 = (idx - rl * (C / 4)) * 4;
      const int qg = q_base + rl;
      if (qg < L) {
        const long zrow = tr ? (static_cast<long>(qg) * L + row_i) : (static_cast<long>(row_i) * L + qg);
        *reinterpret_cast<uint2*>(Y_RAW + zrow * C + c4) = make_uint2(0u, 0u);
        if constexpr (SAVE_O)
          *reinterpret_cast<uint2*>(O_RAW + (static_cast<long>(row_i) * L + qg) * C + c4) = make_uint2(0u, 0u);
      }
    }
    if constexpr (SAVE_LSE) {
      for (int idx = tid; idx < BM * NH; idx += THREADS) {
        const int rl = idx / NH, h = idx - rl * NH;
        if (q_base + rl < L) LSE[(static_cast<long>(row_i) * NH + h) * lse_ld + q_base + rl] = 0.f;
      }
    }
    if constexpr (EMIT_BIAS) {
      for (int idx = tid; idx < BM; idx += THREADS) {
        const int qg = q_base + idx;
        if (qg < L) {
          const int eff_bq = (tr ^ bias_out_tr) ? qg : row_i;
          const int eff_bk = (tr ^ bias_out_tr) ? row_i : qg;
          const bool keep_k = (MASK == nullptr) || (__ldg(MASK + eff_bk) != 0) || (eff_bk == 0 && all_dead);
          const bf bv = __float2bfloat16_rn(keep_k ? 0.f : -INFINITY);
#pragma unroll
          for (int h = 0; h < NH; ++h)
            BIAS_OUT[(static_cast<long>(h) * L + eff_bq) * bias_out_ld + eff_bk] = bv;
        }
      }
    }
    return;
  }

  auto load_bias_tile = [&](int h, int j, int st) __attribute__((always_inline)) {
    if (bias_tma_ok) {
      if (Tt == 0) {
        expect_tx(bb(w, st), BT * 2);
        load_3d(&tma_b, sB_(w, st), bb(w, st), j * BN, qt * BM, h);
      }
    } else {
      const bf* bh = B_RAW + static_cast<long>(h) * L * bias_ld;
      const uint32_t dst_base = sB_(w, st);
      for (int idx = Tt; idx < (BM * BN) / 2; idx += 128) {
        const int r = idx / (BN / 2), c2 = (idx - r * (BN / 2)) * 2;
        const int gr = qt * BM + r, gc = j * BN + c2;
        uint32_t val = 0u;
        if (gr < L && gc < L) {
          val = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(bh + static_cast<long>(gr) * bias_ld + gc)));
          if (gc + 1 < L)
            val |= static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(bh + static_cast<long>(gr) * bias_ld + gc + 1))) << 16;
        }
        const int c8 = c2 >> 3, off = (c2 & 7) * 2;
        *reinterpret_cast<uint32_t*>(raw + (dst_base + r * 128 + ((c8 ^ (r & 7)) << 4) + off - sBase)) = val;
      }
      fence_proxy_async();
      named_sync(1 + w, 128);
      if (Tt == 0) arrive(bb(w, st));
    }
  };
  auto load_kv_stage = [&](int h, int j, int st) __attribute__((always_inline)) {
    if (Tt == 0) {
      expect_tx(bkv(w, st), KV_STG * 2);
      // K[row_i] and V[row_i] are reused across all qt_used Q-tile CTAs; keep normal L2 residency.
      load_3d(&tma_k, sK_(w, st), bkv(w, st), h * D, j * BN, row_i);
      load_3d(&tma_v, sV_(w, st), bkv(w, st), h * D, j * BN, row_i);
    }
  };

  int q_ph = 0, cur = 0;
  int kv_ph0 = 0, kv_ph1 = 0, b_ph0 = 0, b_ph1 = 0;

  for (int hi = 0; hi < 2; ++hi) {
    const int h = w * 2 + hi;
    const uint32_t sQ_w = sOr + w * QT * 2;
    if (Tt == 0) {
      expect_tx(bq_(w), QT * 2);
      load_3d_ef(&tma_q, sQ_w, bq_(w), h * D, qt * BM, row_i);
    }
    const int st0 = cur;
    load_kv_stage(h, 0, st0);
    load_bias_tile(h, 0, st0);
    wait(bq_(w), q_ph); q_ph ^= 1;
    uint32_t qa[2][4];
    const uint32_t qlane = sQ_w + lrow * D * 2;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm_x4(qlane + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), qa[ks]);
    fence_regs(qa[0]); fence_regs(qa[1]);
    named_sync(1 + w, 128);

    float o[16], m[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;

    for (int j = 0; j < nk_full; ++j) {
      const int st = cur, nst = cur ^ 1;
      wait(bb(w, st), st ? b_ph1 : b_ph0);
      if (st) b_ph1 ^= 1; else b_ph0 ^= 1;
      const uint32_t btile = sB_(w, st) + lrow * 128;
      float s[32];
      load_bias_tile_swz_f32(btile, lcol8, x7, s);
      fence_regs(s);
      wait(bkv(w, st), st ? kv_ph1 : kv_ph0);
      if (st) kv_ph1 ^= 1; else kv_ph0 ^= 1;
      if (__builtin_expect(has_dead, 0)) {
        sanitize_tile64(raw + (sK_(w, st) - sBase), s_m[2 * j], s_m[2 * j + 1], Tt);
        sanitize_tile64(raw + (sV_(w, st) - sBase), s_m[2 * j], s_m[2 * j + 1], Tt);
        fence_proxy_async();
        named_sync(1 + w, 128);
      }
      const uint32_t kaddr = sK_(w, st);
      wg_fence();
      mma_rs_n64<0>(s, qa[0], desc_k64(kaddr), 1u);
      mma_rs_n64<0>(s, qa[1], desc_k64(kaddr + 32), 1u);
      wg_commit();
      if (j + 1 < nk_total) {
        load_kv_stage(h, j + 1, nst);
        load_bias_tile(h, j + 1, nst);
      }
      wg_wait<0>();
      fence_regs(s);
      if (__builtin_expect(has_dead, 0)) {
        const uint32_t km0 = s_m[2 * j], km1 = s_m[2 * j + 1];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c0 = 8 * i + 2 * t4;
          const uint32_t mw = (c0 < 32) ? km0 : km1;
          if (((mw >> (c0 & 31)) & 1u) == 0u) { s[4 * i + 0] = -INFINITY; s[4 * i + 2] = -INFINITY; }
          if (((mw >> ((c0 + 1) & 31)) & 1u) == 0u) { s[4 * i + 1] = -INFINITY; s[4 * i + 3] = -INFINITY; }
        }
      }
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
      uint32_t p[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float p0 = ex2f(fmaf(s[4 * i + 0], scl, nm0));
        const float p1 = ex2f(fmaf(s[4 * i + 1], scl, nm0));
        const float p2 = ex2f(fmaf(s[4 * i + 2], scl, nm1));
        const float p3 = ex2f(fmaf(s[4 * i + 3], scl, nm1));
        s0 += p0 + p1; s1 += p2 + p3;
        p[2 * i + 0] = pack2(p0, p1);
        p[2 * i + 1] = pack2(p2, p3);
      }
      s0 = quad_sum(s0); s1 = quad_sum(s1);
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
      const uint32_t vaddr = sV_(w, st);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
        mma_rs_n32<1>(o, a, desc_mn64(vaddr + kk * 1024, KVT * 2), 1u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(o);
      named_sync(1 + w, 128);
      cur = nst;
    }

    if constexpr (HAS_TAIL) {
      const int j = nk_full, st = cur, nst = cur ^ 1;
      wait(bb(w, st), st ? b_ph1 : b_ph0);
      if (st) b_ph1 ^= 1; else b_ph0 ^= 1;
      const uint32_t btile = sB_(w, st) + lrow * 128;
      constexpr int NI2 = (TAIL_N + 15) / 16;
      float st_[TAIL_N / 2];
#pragma unroll
      for (int i2 = 0; i2 < NI2; ++i2) {
        uint32_t r4[4];
        ldsm_x4(btile + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
        const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
        st_[8 * i2 + 0] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
        if constexpr (TAIL_N > 8) {
          st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
        }
      }
      fence_regs(st_);
      wait(bkv(w, st), st ? kv_ph1 : kv_ph0);
      if (st) kv_ph1 ^= 1; else kv_ph0 ^= 1;
      if (__builtin_expect(has_dead, 0)) {
        sanitize_tile64(raw + (sK_(w, st) - sBase), s_m[2 * j], s_m[2 * j + 1], Tt);
        sanitize_tile64(raw + (sV_(w, st) - sBase), s_m[2 * j], s_m[2 * j + 1], Tt);
        fence_proxy_async();
        named_sync(1 + w, 128);
      }
      const uint32_t kaddr = sK_(w, st);
      wg_fence();
      if constexpr (TAIL_N == 8) {
        float t4d[4] = {st_[0], st_[1], st_[2], st_[3]};
        mma_rs_n8<0>(t4d, qa[0], desc_k64(kaddr), 1u);
        mma_rs_n8<0>(t4d, qa[1], desc_k64(kaddr + 32), 1u);
        wg_commit(); wg_wait<0>();
        for (int i = 0; i < 4; ++i) st_[i] = t4d[i];
      } else if constexpr (TAIL_N == 16) {
        float t8d[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) t8d[i] = st_[i];
        mma_rs_n16<0>(t8d, qa[0], desc_k64(kaddr), 1u);
        mma_rs_n16<0>(t8d, qa[1], desc_k64(kaddr + 32), 1u);
        wg_commit(); wg_wait<0>();
#pragma unroll
        for (int i = 0; i < 8; ++i) st_[i] = t8d[i];
      } else {
        mma_rs_n64<0>(st_, qa[0], desc_k64(kaddr), 1u);
        mma_rs_n64<0>(st_, qa[1], desc_k64(kaddr + 32), 1u);
        wg_commit(); wg_wait<0>();
      }
      fence_regs(st_);
      float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
      for (int i = 0; i < TAIL_N / 8; ++i) {
        const int c0 = 8 * i + 2 * t4;
        const bool k0 = (c0 < tail_k) && (!has_dead || mask_bit(s_m, j * BN + c0));
        const bool k1 = (c0 + 1 < tail_k) && (!has_dead || mask_bit(s_m, j * BN + c0 + 1));
        if (!k0) { st_[4 * i + 0] = -INFINITY; st_[4 * i + 2] = -INFINITY; }
        if (!k1) { st_[4 * i + 1] = -INFINITY; st_[4 * i + 3] = -INFINITY; }
        m0 = fmaxf(m0, fmaxf(st_[4 * i + 0], st_[4 * i + 1]));
        m1 = fmaxf(m1, fmaxf(st_[4 * i + 2], st_[4 * i + 3]));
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
        const float p0 = ex2f(fmaf(st_[4 * i + 0], scl, nm0));
        const float p1 = ex2f(fmaf(st_[4 * i + 1], scl, nm0));
        const float p2 = ex2f(fmaf(st_[4 * i + 2], scl, nm1));
        const float p3 = ex2f(fmaf(st_[4 * i + 3], scl, nm1));
        st_[4 * i + 0] = p0; st_[4 * i + 1] = p1; st_[4 * i + 2] = p2; st_[4 * i + 3] = p3;
        s0 += p0 + p1; s1 += p2 + p3;
      }
      s0 = quad_sum(s0); s1 = quad_sum(s1);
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
        pt[2 * i + 0] = pack2(st_[4 * i + 0], st_[4 * i + 1]);
        pt[2 * i + 1] = pack2(st_[4 * i + 2], st_[4 * i + 3]);
      }
      const uint32_t vaddr = sV_(w, st);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < PV_STEPS; ++kk) {
        const uint32_t a[4] = {pt[4 * kk], pt[4 * kk + 1], pt[4 * kk + 2], pt[4 * kk + 3]};
        mma_rs_n32<1>(o, a, desc_mn64(vaddr + kk * 1024, KVT * 2), 1u);
      }
      wg_commit(); wg_wait<0>();
      fence_regs(o);
      named_sync(1 + w, 128);
      cur = nst;
    }

    const int q0 = qt * BM + 16 * wi + g8;
    const uint32_t qmw = s_m[2 * qt + (wi >> 1)];
    const bool v0 = (q0 < L) && (!has_dead || (((qmw >> (q0 & 31)) & 1u) != 0u));
    const bool v1 = (q0 + 8 < L) && (!has_dead || (((qmw >> ((q0 + 8) & 31)) & 1u) != 0u));
    const float inv0 = (v0 && l_r[0] > 0.f) ? (1.f / l_r[0]) : 0.f;
    const float inv1 = (v1 && l_r[1] > 0.f) ? (1.f / l_r[1]) : 0.f;
    if constexpr (SAVE_LSE) {
      if (t4 == 0) {
        const long lse_base = (static_cast<long>(row_i) * NH + h) * lse_ld;
        if (q0 < L) LSE[lse_base + q0] = v0 ? ((m[0] > -INFINITY ? m[0] : 0.f) + __log2f(l_r[0] > 0.f ? l_r[0] : 1.f)) : 0.f;
        if (q0 + 8 < L) LSE[lse_base + q0 + 8] = v1 ? ((m[1] > -INFINITY ? m[1] : 0.f) + __log2f(l_r[1] > 0.f ? l_r[1] : 1.f)) : 0.f;
      }
    }
    // Store O in exact [64, 128] SWIZZLE_128B layout (panel w = 64 cols = 8192 B = PT)
    store_head_o_sw128(sOg + w * PT, hi, lrow, lcol8, o, inv0, inv1);
    named_sync(1 + w, 128);
    if constexpr (SAVE_O) {
      if (hi == 1) {
        fence_proxy_async();
        if (Tt == 0) {
          store_3d(&omap, sOg + w * PT, w * 64, qt * BM, row_i);
          bulk_commit();
        }
      }
    }
  }

  // ---- FUSED F3 EPILOGUE (Wo + bo + drop + add_res + optional emit_bias) ----
  __syncthreads();
  const uint32_t sWo = sKV;           // 32 KiB
  const uint32_t sG  = sB;            // 16 KiB
  const uint32_t sZ  = sB + PT * 2;   // 16 KiB
  if (tid == 0) {
    uint32_t bytes = static_cast<uint32_t>((C * C + PT) * 2);
    if constexpr (ADD_RES) bytes += static_cast<uint32_t>(PT * 2);
    expect_tx(bepi, bytes);
    for (int kh = 0; kh < 2; ++kh) {
      load_2d(&womap, sWo + kh * C * 128, bepi, kh * 64, 0);
      load_3d_ef(&tma_g, sG + kh * PT, bepi, kh * 64, qt * BM, row_i);
      if constexpr (ADD_RES) {
        if (tr) load_4d_ef(&xmap, sZ + kh * PT, bepi, kh * 64, qt * BM, row_i, 0);
        else load_3d_ef(&xmap, sZ + kh * PT, bepi, kh * 64, qt * BM, row_i);
      }
    }
  }
  wait(bepi, 0);

  const int lr64 = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1);
  auto ch128 = [&](uint32_t base, int c16) {
    return base + (c16 >> 3) * PT + lr64 * 128 + (((c16 & 7) ^ (lr64 & 7)) << 4);
  };
  uint32_t ua[8][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t oo[4], gg[4];
    ldsm_x4(ch128(sOg, 2 * kb + lcol8), oo);
    ldsm_x4(ch128(sG,  2 * kb + lcol8), gg);
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      float2 g_pair = bf2f(gg[slot]);
      const float2 o_pair = bf2f(oo[slot]);
      if (GB != nullptr) {
        const int gb_off = 16 * kb + 8 * (slot >> 1) + 2 * t4;
        const float2 bias_pair = __ldg(reinterpret_cast<const float2*>(GB + gb_off));
        g_pair.x += bias_pair.x;
        g_pair.y += bias_pair.y;
      }
      ua[kb][slot] = pack2(sigmoid_t(g_pair.x) * o_pair.x, sigmoid_t(g_pair.y) * o_pair.y);
    }
  }
  float acc[32];
  wg_fence();
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const uint32_t wb = sWo + (kb >> 2) * C * 128 + w * 64 * 128 + (kb & 3) * 32;
    mma_rs_n64<0>(acc, ua[kb], desc_k128(wb), kb ? 1u : 0u);
  }
  wg_commit();
  uint32_t xa[4][4];
  if constexpr (ADD_RES) {
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) ldsm_x4(ch128(sZ, 8 * w + 2 * kb + lcol8), xa[kb]);
  }
  const int loc0 = qt * BM + 16 * wi + g8, loc1 = loc0 + 8;
  const uint32_t qmw_e = s_m[2 * qt + (wi >> 1)];
  const bool ql0 = (loc0 < L) && (!has_dead || (((qmw_e >> (loc0 & 31)) & 1u) != 0u));
  const bool ql1 = (loc1 < L) && (!has_dead || (((qmw_e >> (loc1 & 31)) & 1u) != 0u));
  const float inv_kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  uint32_t kr0[8], kr1[8];
  if constexpr (HAS_DROP) {
    prefetch_keep_row_u32x8(kr0, KEEP_U8 + (ql0 ? loc0 : 0) * C, t4, ql0);
    prefetch_keep_row_u32x8(kr1, KEEP_U8 + (ql1 ? loc1 : 0) * C, t4, ql1);
  }
  wg_wait<0>();
  fence_regs(acc);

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
      if (!(hf ? ql1 : ql0)) {
        acc[4 * i + 2 * hf + 0] = 0.f;
        acc[4 * i + 2 * hf + 1] = 0.f;
        continue;
      }
      float a0 = acc[4 * i + 2 * hf + 0] + bv.x;
      float a1 = acc[4 * i + 2 * hf + 1] + bv.y;
      if constexpr (HAS_DROP) {
        const uint16_t k2 = hf ? k2_1 : k2_0;
        a0 = apply_drop_f32(bf16_rn(a0), static_cast<uint8_t>(k2 & 0xffu), inv_kr);
        a1 = apply_drop_f32(bf16_rn(a1), static_cast<uint8_t>(k2 >> 8), inv_kr);
      } else if constexpr (ADD_RES) {
        a0 = bf16_rn(a0); a1 = bf16_rn(a1);
      }
      if constexpr (ADD_RES) {
        const float2 xv = bf2f(xa[i >> 1][2 * (i & 1) + hf]);
        a0 += xv.x; a1 += xv.y;
      }
      acc[4 * i + 2 * hf + 0] = a0;
      acc[4 * i + 2 * hf + 1] = a1;
    }
  }
  if constexpr (SAVE_O) {
    if (Tt == 0) bulk_wait_read<0>();
  }
  __syncthreads();  // all threads finished reading sOg (& TMA O store done) before writing Z_out into sOg!
#pragma unroll
  for (int i2 = 0; i2 < 4; ++i2)
    stsm_x4(ch128(sOg, 8 * w + 2 * i2 + lcol8),
            pack2(acc[8 * i2], acc[8 * i2 + 1]), pack2(acc[8 * i2 + 2], acc[8 * i2 + 3]),
            pack2(acc[8 * i2 + 4], acc[8 * i2 + 5]), pack2(acc[8 * i2 + 6], acc[8 * i2 + 7]));
  fence_proxy_async();
  named_sync(1 + w, 128);
  if (Tt == 0) {
    if (tr) store_4d(&ymap, sOg + w * PT, w * 64, qt * BM, row_i, 0);
    else store_3d(&ymap, sOg + w * PT, w * 64, qt * BM, row_i);
    bulk_commit();
  }
  if constexpr (EMIT_BIAS) {
    __syncthreads();
    const int wid = tid >> 5;
    for (int rloc = wid; rloc < BM; rloc += 8) {
      const int qg = qt * BM + rloc;
      if (qg < L) {
        emit_bias_row_from_smem(
            L, bias_out_ld, row_i, qg, tr ^ bias_out_tr, raw, sBase, sOg, sOg + PT, rloc,
            LNW_NEXT, LNB_NEXT, WB16_NEXT, eps_next, inv_scale, MASK, all_dead, BIAS_OUT, lane);
      }
    }
  }
  if (Tt == 0) bulk_wait_read<0>();
  if (threadIdx.x == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// Dedicated high-occupancy 2-way K-split Q_tail kernel for L = 193..208 (rem_q = 1..16 rows).
// grid = L (195 CTAs <= 264 slots at 2 CTAs/SM -> 1 SINGLE wave!), 8 warps = 4 heads x 2 K-splits!
namespace w8_fqt {
constexpr int THREADS = 256, NH_K = 4, KSPLIT = 2;
constexpr int KV_B = NH_K * 64 * D * 2;        // 16 KiB K or V per split
constexpr int B_B = NH_K * 16 * 64 * 2;        // 8 KiB coalesced bias tile per split
constexpr int WO_B = C * C * 2;                // 32 KiB Wo (overlaps sKV[0] after loop!)
constexpr int MLO_B = NH_K * 16 * 34 * 4;      // 8704 B split-1 (o[32]+m+l) (overlaps sKV[1]!)
constexpr int SMEM = 2 * (2 * KV_B + B_B) + 2048;  // 82 KiB -> 2 CTAs/SM!
static_assert(WO_B <= 2 * KV_B && MLO_B + 2 * 16 * C * 2 <= 2 * KV_B, "w8_fqt overlap");
static_assert(SMEM == 83968 && SMEM * 2 <= kMaxSmem, "w8_fqt 2 CTAs/SM smem");
}  // namespace w8_fqt

template <bool SAVE_O, bool SAVE_LSE, bool ADD_RES, bool HAS_DROP, bool EMIT_BIAS>
__global__ void __launch_bounds__(w8_fqt::THREADS, 2) w8_f2f3_qtail_kernel(
    int L, int bias_ld, int bias_out_ld, int lse_ld, int j0, int nr, int tr,
    float scl, float eps_next, float inv_scale, int bias_out_tr,
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap womap,
    const bf* __restrict__ Q_RAW,
    const bf* __restrict__ B_RAW,
    const bf* __restrict__ G_RAW,
    const bf* __restrict__ X_RAW,
    bf* __restrict__ O_RAW,
    bf* __restrict__ Y_RAW,
    float* __restrict__ LSE,
    const float* __restrict__ GB,
    const float* __restrict__ BO,
    const uint8_t* __restrict__ MASK,
    const uint8_t* __restrict__ KEEP_U8,
    const float* __restrict__ KR_PTR,
    const int* __restrict__ ANY_LIVE,
    const float* __restrict__ LNW_NEXT,
    const float* __restrict__ LNB_NEXT,
    const bf* __restrict__ WB16_NEXT,
    bf* __restrict__ BIAS_OUT) {
  using namespace w8_fqt;
  const int row_i = blockIdx.x;
  if (row_i >= L) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  const uint32_t sKV0 = sBase;                      // 32 KiB (split 0 K/V, reused as sWo!)
  const uint32_t sKV1 = sKV0 + 2 * KV_B;            // 32 KiB (split 1 K/V, reused as sMLO+sU+sZ!)
  const uint32_t sBq0 = sKV1 + 2 * KV_B;            // 8 KiB
  const uint32_t sBq1 = sBq0 + B_B;                 // 8 KiB
  const uint32_t bar0 = sBq1 + B_B;
  const uint32_t sWo = sKV0;                        // 32 KiB SWIZZLE_128B
  const uint32_t sMLO = sKV1;                       // 8704 B split-1 (o, m, l)
  const uint32_t sU = sKV1 + 16384u;                // 4 KiB
  const uint32_t sZ = sU + 16 * C * 2;              // 4 KiB
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + (bar0 - sBase) + 256u);
  const uint32_t bw = bar0, bkv0 = bar0 + 8u, bkv1 = bar0 + 16u;
  const int tid = threadIdx.x, wi = tid >> 5, lane = tid & 31;
  const int h = wi & 3, ksp = wi >> 2;
  const int g8 = lane >> 2, t4 = lane & 3;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    bar_init(bars + 0, 1);
    bar_init(bars + 1, 1);
    bar_init(bars + 2, 1);
    bar_init_fence();
  }
  init_mask_bits(s_m, L, MASK, tid);
  __syncthreads();
  const bool has_dead = (s_m[kMaskWords] != 0u);
  const bool row_live = !has_dead || mask_bit(s_m, row_i);
  const int all_dead = EMIT_BIAS ? ((ANY_LIVE != nullptr) ? ((*ANY_LIVE == 0) ? 1 : 0)
                                                          : ((s_m[kMaskWords + 1] == 0u) ? 1 : 0))
                                 : 0;
  if (__builtin_expect(!row_live, 0)) {
    for (int idx = tid; idx < nr * (C / 4); idx += THREADS) {
      const int rl = idx / (C / 4), c4 = (idx - rl * (C / 4)) * 4;
      const int qg = j0 + rl;
      if (qg < L) {
        const long zrow = tr ? (static_cast<long>(qg) * L + row_i) : (static_cast<long>(row_i) * L + qg);
        *reinterpret_cast<uint2*>(Y_RAW + zrow * C + c4) = make_uint2(0u, 0u);
        if constexpr (SAVE_O) *reinterpret_cast<uint2*>(O_RAW + (static_cast<long>(row_i) * L + qg) * C + c4) = make_uint2(0u, 0u);
      }
    }
    if constexpr (SAVE_LSE) {
      for (int idx = tid; idx < nr * NH; idx += THREADS) {
        const int rl = idx / NH, hh = idx - rl * NH;
        if (j0 + rl < L) LSE[(static_cast<long>(row_i) * NH + hh) * lse_ld + j0 + rl] = 0.f;
      }
    }
    if constexpr (EMIT_BIAS) {
      for (int idx = tid; idx < nr; idx += THREADS) {
        const int qg = j0 + idx;
        if (qg < L) {
          const int eff_bq = (tr ^ bias_out_tr) ? qg : row_i, eff_bk = (tr ^ bias_out_tr) ? row_i : qg;
          const bool keep_k = (MASK == nullptr) || (__ldg(MASK + eff_bk) != 0) || (eff_bk == 0 && all_dead);
          const bf bv = __float2bfloat16_rn(keep_k ? 0.f : -INFINITY);
#pragma unroll
          for (int hh = 0; hh < NH; ++hh) BIAS_OUT[(static_cast<long>(hh) * L + eff_bq) * bias_out_ld + eff_bk] = bv;
        }
      }
    }
    return;
  }
  const uint32_t sK_sp = ksp ? sKV1 : sKV0;
  const uint32_t sV_sp = sK_sp + KV_B;
  const uint32_t sBq_sp = ksp ? sBq1 : sBq0;
  const uint32_t bkv_sp = ksp ? bkv1 : bkv0;
  auto sKt_h = [&](uint32_t base, int hh) { return base + static_cast<uint32_t>(hh) * 4096u; };
  bf* sBq_h = reinterpret_cast<bf*>(raw + (sBq_sp - sBase)) + h * (16 * 64);
  const int qr0 = j0 + g8, qr1 = qr0 + 8;
  const bool qok0 = (qr0 < L) && (!has_dead || mask_bit(s_m, qr0));
  const bool qok1 = (qr1 < L) && (!has_dead || mask_bit(s_m, qr1));
  const bf* q_h = Q_RAW + static_cast<long>(row_i) * L * C + h * D;
  const bf* b_h = B_RAW + static_cast<long>(h) * L * bias_ld;
  const bool b_aligned = ((bias_ld & 7) == 0) && ((reinterpret_cast<uintptr_t>(b_h) & 15u) == 0u);
  uint32_t qa_f[2][4];
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    const int dc = 16 * kb + 2 * t4;
    qa_f[kb][0] = qok0 ? __ldg(reinterpret_cast<const uint32_t*>(q_h + static_cast<long>(qr0) * C + dc)) : 0u;
    qa_f[kb][1] = qok1 ? __ldg(reinterpret_cast<const uint32_t*>(q_h + static_cast<long>(qr1) * C + dc)) : 0u;
    qa_f[kb][2] = qok0 ? __ldg(reinterpret_cast<const uint32_t*>(q_h + static_cast<long>(qr0) * C + dc + 8)) : 0u;
    qa_f[kb][3] = qok1 ? __ldg(reinterpret_cast<const uint32_t*>(q_h + static_cast<long>(qr1) * C + dc + 8)) : 0u;
  }
  float oa[4][4], m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
#pragma unroll
  for (int q = 0; q < 4; ++q) oa[q][0] = oa[q][1] = oa[q][2] = oa[q][3] = 0.f;

  int k_ph = 0;
  for (int k_base = 0; k_base < L; k_base += 128, k_ph ^= 1) {
    if (tid == 0) {
      expect_tx(bkv0, 32768u);
#pragma unroll
      for (int hh = 0; hh < NH; ++hh) {
        load_3d_ef(&kmap, sKt_h(sKV0, hh), bkv0, hh * D, k_base, row_i);
        load_3d_ef(&vmap, sKt_h(sKV0 + KV_B, hh), bkv0, hh * D, k_base, row_i);
      }
      if (k_base + 64 < L) {
        expect_tx(bkv1, 32768u);
#pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
          load_3d_ef(&kmap, sKt_h(sKV1, hh), bkv1, hh * D, k_base + 64, row_i);
          load_3d_ef(&vmap, sKt_h(sKV1 + KV_B, hh), bkv1, hh * D, k_base + 64, row_i);
        }
      }
    }
    const int k0 = k_base + ksp * 64;
    if (k0 < L) {
      if (b_aligned) {
        for (int idx = lane; idx < nr * 8; idx += 32) {
          const int rl = idx >> 3, c8 = idx & 7;
          const int gr = j0 + rl, gc = k0 + c8 * 8;
          const bool b_ok = (gr < L) && (gc < L);
          const bf* bp_src = b_ok ? (b_h + static_cast<long>(gr) * bias_ld + gc) : b_h;
          cp_async16(sBq_sp + static_cast<uint32_t>(h * (16 * 64 * 2) + rl * 128 + c8 * 16),
                     bp_src, b_ok);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncwarp();
      } else {
        for (int idx = lane; idx < nr * 32; idx += 32) {
          const int rl = idx >> 5, c2 = (idx & 31) * 2;
          const int gr = j0 + rl, gc = k0 + c2;
          uint32_t v = 0u;
          if (gr < L && gc < L) {
            v = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(b_h + static_cast<long>(gr) * bias_ld + gc)));
            if (gc + 1 < L)
              v |= static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(b_h + static_cast<long>(gr) * bias_ld + gc + 1))) << 16;
          }
          *reinterpret_cast<uint32_t*>(sBq_h + rl * 64 + c2) = v;
        }
        __syncwarp();
      }
      wait(bkv_sp, k_ph);
      if (__builtin_expect(has_dead, 0)) {
        const int jk = k0 >> 6;
        sanitize_tile64(raw + (sKt_h(sK_sp, h) - sBase), s_m[2 * jk], s_m[2 * jk + 1], lane);
        sanitize_tile64(raw + (sKt_h(sV_sp, h) - sBase), s_m[2 * jk], s_m[2 * jk + 1], lane);
        sanitize_tile64(raw + (sKt_h(sK_sp, h) - sBase), s_m[2 * jk], s_m[2 * jk + 1], lane + 32);
        sanitize_tile64(raw + (sKt_h(sV_sp, h) - sBase), s_m[2 * jk], s_m[2 * jk + 1], lane + 32);
        __syncwarp();
      }
      const uint32_t kh_b = sKt_h(sK_sp, h), vh_b = sKt_h(sV_sp, h);
      for (int ks = 0; ks < 64 && (k0 + ks) < L; ks += 8) {
        const int kc = k0 + ks + 2 * t4;
        const bool kok0 = (kc < L) && (!has_dead || mask_bit(s_m, kc));
        const bool kok1 = (kc + 1 < L) && (!has_dead || mask_bit(s_m, kc + 1));
        float sf[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (qok0) {
          const float2 bv0 = bf2f(*reinterpret_cast<const uint32_t*>(sBq_h + g8 * 64 + ks + 2 * t4));
          if (kok0) sf[0] = bv0.x;
          if (kok1) sf[1] = bv0.y;
        }
        if (qok1) {
          const float2 bv1 = bf2f(*reinterpret_cast<const uint32_t*>(sBq_h + (g8 + 8) * 64 + ks + 2 * t4));
          if (kok0) sf[2] = bv1.x;
          if (kok1) sf[3] = bv1.y;
        }
        const int kk = ks + g8;
        const bool r_in = (k0 + kk < L) && (!has_dead || mask_bit(s_m, k0 + kk));
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          const int dc = 16 * kb + 2 * t4;
          auto lk = [&](int c) -> uint32_t {
            return r_in ? *reinterpret_cast<const uint32_t*>(raw + (sw64_off(kh_b, kk, c >> 3) + ((c & 7) * 2) - sBase)) : 0u;
          };
          uint32_t kf[2] = {lk(dc), lk(dc + 8)};
          mma_m16n8k16(sf, qa_f[kb], kf);
        }
        const float mx0 = quad_max(fmaxf(kok0 ? sf[0] : -INFINITY, kok1 ? sf[1] : -INFINITY)) * scl;
        const float mx1 = quad_max(fmaxf(kok0 ? sf[2] : -INFINITY, kok1 ? sf[3] : -INFINITY)) * scl;
        const float n0 = fmaxf(m_r[0], mx0), n1 = fmaxf(m_r[1], mx1);
        const float a0 = (m_r[0] > -INFINITY && n0 > -INFINITY) ? ex2f(m_r[0] - n0) : 0.f;
        const float a1 = (m_r[1] > -INFINITY && n1 > -INFINITY) ? ex2f(m_r[1] - n1) : 0.f;
        const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
        const float p0 = (qok0 && kok0) ? ex2f(fmaf(sf[0], scl, nm0)) : 0.f;
        const float p1 = (qok0 && kok1) ? ex2f(fmaf(sf[1], scl, nm0)) : 0.f;
        const float p2 = (qok1 && kok0) ? ex2f(fmaf(sf[2], scl, nm1)) : 0.f;
        const float p3 = (qok1 && kok1) ? ex2f(fmaf(sf[3], scl, nm1)) : 0.f;
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          oa[d8][0] *= a0; oa[d8][1] *= a0; oa[d8][2] *= a1; oa[d8][3] *= a1;
        }
        l_r[0] = l_r[0] * a0 + quad_sum(p0 + p1);
        l_r[1] = l_r[1] * a1 + quad_sum(p2 + p3);
        m_r[0] = n0; m_r[1] = n1;
        uint32_t pa[4] = {pack2(p0, p1), pack2(p2, p3), 0u, 0u};
        const int vk0 = ks + 2 * t4;
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          const int dc = d8 * 8 + g8;
          auto lv = [&](int r) -> uint16_t {
            if (k0 + r >= L || (has_dead && !mask_bit(s_m, k0 + r))) return 0u;
            return *reinterpret_cast<const uint16_t*>(raw + (sw64_off(vh_b, r, dc >> 3) + ((dc & 7) * 2) - sBase));
          };
          uint32_t vf[2] = {static_cast<uint32_t>(lv(vk0)) | (static_cast<uint32_t>(lv(vk0 + 1)) << 16), 0u};
          mma_m16n8k16(oa[d8], pa, vf);
        }
      }
    }
    __syncthreads();
  }
  // Immediately fire Wo TMA load into sKV[0] while split-1 stores & split-0 merges (sKV[1])!
  if (tid == 0) {
    expect_tx(bw, WO_B);
    for (int kh = 0; kh < 2; ++kh) load_2d(&womap, sWo + kh * C * 128, bw, kh * 64, 0);
  }
  float* s_o1 = reinterpret_cast<float*>(raw + (sMLO - sBase)) + h * (16 * 32);
  float* s_ml1 = reinterpret_cast<float*>(raw + (sMLO - sBase)) + NH_K * (16 * 32) + h * (16 * 2);
  if (ksp == 1) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c0 = q * 8 + 2 * t4;
      s_o1[g8 * 32 + c0 + 0] = oa[q][0];
      s_o1[g8 * 32 + c0 + 1] = oa[q][1];
      s_o1[(g8 + 8) * 32 + c0 + 0] = oa[q][2];
      s_o1[(g8 + 8) * 32 + c0 + 1] = oa[q][3];
    }
    if (t4 == 0) {
      s_ml1[g8 * 2 + 0] = m_r[0]; s_ml1[g8 * 2 + 1] = l_r[0];
      s_ml1[(g8 + 8) * 2 + 0] = m_r[1]; s_ml1[(g8 + 8) * 2 + 1] = l_r[1];
    }
  }
  __syncthreads();
  bf* sU_bf = reinterpret_cast<bf*>(raw + (sU - sBase));
  bf* sZ_bf = reinterpret_cast<bf*>(raw + (sZ - sBase));
  if (ksp == 0) {
    const float m1_0 = s_ml1[g8 * 2 + 0], l1_0 = s_ml1[g8 * 2 + 1];
    const float m1_1 = s_ml1[(g8 + 8) * 2 + 0], l1_1 = s_ml1[(g8 + 8) * 2 + 1];
    const float n0 = fmaxf(m_r[0], m1_0), n1 = fmaxf(m_r[1], m1_1);
    const float a0 = (m_r[0] > -INFINITY && n0 > -INFINITY) ? ex2f(m_r[0] - n0) : 0.f;
    const float b0 = (m1_0 > -INFINITY && n0 > -INFINITY) ? ex2f(m1_0 - n0) : 0.f;
    const float a1 = (m_r[1] > -INFINITY && n1 > -INFINITY) ? ex2f(m_r[1] - n1) : 0.f;
    const float b1 = (m1_1 > -INFINITY && n1 > -INFINITY) ? ex2f(m1_1 - n1) : 0.f;
    const float l0 = l_r[0] * a0 + l1_0 * b0;
    const float l1 = l_r[1] * a1 + l1_1 * b1;
    const float inv0 = (qok0 && l0 > 0.f) ? (1.f / l0) : 0.f;
    const float inv1 = (qok1 && l1 > 0.f) ? (1.f / l1) : 0.f;
    if constexpr (SAVE_LSE) {
      if (t4 == 0) {
        const long lse_base = (static_cast<long>(row_i) * NH + h) * lse_ld;
        if (qr0 < L) LSE[lse_base + qr0] = qok0 ? ((n0 > -INFINITY ? n0 : 0.f) + __log2f(l0 > 0.f ? l0 : 1.f)) : 0.f;
        if (qr1 < L) LSE[lse_base + qr1] = qok1 ? ((n1 > -INFINITY ? n1 : 0.f) + __log2f(l1 > 0.f ? l1 : 1.f)) : 0.f;
      }
    }
    const bf* g_h = G_RAW + static_cast<long>(row_i) * L * C + h * D;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int j = hf ? qr1 : qr0;
      if (j >= L) continue;
      const bool ok = hf ? qok1 : qok0;
      const float aa = hf ? a1 : a0, bb = hf ? b1 : b0, inv = hf ? inv1 : inv0;
      uint32_t pko[4], pku[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int dc = q * 8 + 2 * t4;
        const int c0 = h * D + dc;
        const float2 gv = ok ? bf2f(__ldg(reinterpret_cast<const uint32_t*>(g_h + static_cast<long>(j) * C + dc))) : make_float2(0.f, 0.f);
        const float2 gbv = (GB != nullptr) ? __ldg(reinterpret_cast<const float2*>(GB + c0)) : make_float2(0.f, 0.f);
        const int rloc_q = g8 + 8 * hf;
        const float o0 = ok ? ((oa[q][2 * hf + 0] * aa + s_o1[rloc_q * 32 + dc + 0] * bb) * inv) : 0.f;
        const float o1 = ok ? ((oa[q][2 * hf + 1] * aa + s_o1[rloc_q * 32 + dc + 1] * bb) * inv) : 0.f;
        pko[q] = pack2(o0, o1);
        pku[q] = ok ? pack2(sigmoid_t(gv.x + gbv.x) * o0, sigmoid_t(gv.y + gbv.y) * o1) : 0u;
      }
      if constexpr (SAVE_O)
        *reinterpret_cast<uint4*>(O_RAW + (static_cast<long>(row_i) * L + j) * C + h * D + 8 * t4) = quad_transpose_m(pko, lane);
      *reinterpret_cast<uint4*>(sU_bf + (j - j0) * C + h * D + 8 * t4) = quad_transpose_m(pku, lane);
    }
  }
  wait(bw, 0);
  __syncthreads();
  // All 8 warps share the Wo GEMM (16 cols/warp instead of 32)!
  const int hcol = wi * 16;
  const float inv_kr_t = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  float yacc[2][4];
#pragma unroll
  for (int q = 0; q < 2; ++q) yacc[q][0] = yacc[q][1] = yacc[q][2] = yacc[q][3] = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const int k0 = 16 * kb + 2 * t4;
    uint32_t ua[4] = {0u, 0u, 0u, 0u};
    if (g8 < nr) { ua[0] = *reinterpret_cast<const uint32_t*>(sU_bf + g8 * C + k0); ua[2] = *reinterpret_cast<const uint32_t*>(sU_bf + g8 * C + k0 + 8); }
    if (g8 + 8 < nr) { ua[1] = *reinterpret_cast<const uint32_t*>(sU_bf + (g8 + 8) * C + k0); ua[3] = *reinterpret_cast<const uint32_t*>(sU_bf + (g8 + 8) * C + k0 + 8); }
    const uint32_t wb = sWo + static_cast<uint32_t>((kb >> 2) * 16384);
    const int k0_loc = (kb & 3) * 16 + 2 * t4;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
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
    const int rloc = g8 + 8 * hf, j = j0 + rloc;
    if (j >= L) continue;
    const bool rl = !has_dead || mask_bit(s_m, j);
    const long zrow = tr ? (static_cast<long>(j) * L + row_i) : (static_cast<long>(row_i) * L + j);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int col = hcol + q * 8 + 2 * t4;
      uint32_t pk = 0u;
      if (rl) {
        const float2 bv = (BO != nullptr) ? __ldg(reinterpret_cast<const float2*>(BO + col)) : make_float2(0.f, 0.f);
        float a0 = yacc[q][2 * hf + 0] + bv.x, a1 = yacc[q][2 * hf + 1] + bv.y;
        if constexpr (HAS_DROP) {
          const uint16_t k2 = load_keep_u8x2(KEEP_U8 + j * C + col);
          a0 = apply_drop_f32(bf16_rn(a0), static_cast<uint8_t>(k2 & 0xffu), inv_kr_t);
          a1 = apply_drop_f32(bf16_rn(a1), static_cast<uint8_t>(k2 >> 8), inv_kr_t);
        } else if constexpr (ADD_RES) {
          a0 = bf16_rn(a0); a1 = bf16_rn(a1);
        }
        if constexpr (ADD_RES) {
          const float2 xv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(X_RAW + zrow * C + col)));
          a0 += xv.x; a1 += xv.y;
        }
        pk = pack2(a0, a1);
      }
      *reinterpret_cast<uint32_t*>(Y_RAW + zrow * C + col) = pk;
      if constexpr (EMIT_BIAS) *reinterpret_cast<uint32_t*>(sZ_bf + rloc * C + col) = pk;
    }
  }
  if constexpr (EMIT_BIAS) {
    __syncthreads();
    for (int rloc = wi; rloc < nr; rloc += 8) {
      const int j = j0 + rloc, col = lane * 4;
      const float2 v01 = bf2f(*reinterpret_cast<const uint32_t*>(sZ_bf + rloc * C + col));
      const float2 v23 = bf2f(*reinterpret_cast<const uint32_t*>(sZ_bf + rloc * C + col + 2));
      emit_bias_row_from_vals(
          L, bias_out_ld, row_i, j, tr ^ bias_out_tr, v01.x, v01.y, v23.x, v23.y,
          LNW_NEXT, LNB_NEXT, WB16_NEXT, eps_next, inv_scale, MASK, all_dead, BIAS_OUT, lane);
    }
  }
}

// ===========================================================================
// KERNEL 3: FUSED B3 + ZERO-dQ-ATOMIC dQ Pass 1 (2 CTAs/SM, 256 thr, 100 KiB SMEM)
//   - Eliminates standalone B3 (dY @ Wo^T -> dO, dG, delta) completely!
//   - Eliminates 3x red_bf16x2 dQ atomics & dq_ws memset!
//   - ZERO dBias atomics (moved to R=4 B2_dKV)!
//   - dO stays resident in SMEM across h_iter=0..1 and j=0..nk_total-1!
//   - Folds L=193..208 (1..16-row) Q_tail into qt==qt_used-1 epilogue!
// ===========================================================================
namespace w8_dq {
constexpr int BM = 64, BN = 64, THREADS = 256;
constexpr int QT = BM * D;          // 4 KiB
constexpr int KVT = BN * D;         // 4 KiB
constexpr int BT = BM * BN;         // 8 KiB
constexpr int PT = BM * C;          // 16 KiB
constexpr int KV_STG = 2 * KVT;     // 8 KiB
// sKV (32 KiB, reused as sWo) + sB (32 KiB, reused as sG+sO) + sDO (16 KiB, reused from sDY)
// + sQ (16 KiB, reused from sDG) + sLD (2 KiB) + ctrl (2 KiB) = 100 KiB (102,400 B)!
constexpr int SMEM = (2 * 2 * KV_STG + 2 * 2 * BT + 2 * PT) * 2 + 4096;
static_assert(SMEM == 102400 && SMEM * 2 <= kMaxSmem, "w8_dq 2 CTAs/SM smem");
}  // namespace w8_dq

template <bool HAS_DROP, int TAIL_N, bool HAS_QT>
__global__ void __launch_bounds__(w8_dq::THREADS, 2) w8_b2_dq_b3_kernel(
    int L, int bias_ld, int lse_ld, int qt_used, int nk_full, int tail_k, int rem_q,
    int tr, float scl, float scale,
    const __grid_constant__ CUtensorMap tma_dy,
    const __grid_constant__ CUtensorMap tma_g,
    const __grid_constant__ CUtensorMap tma_o,
    const __grid_constant__ CUtensorMap tma_wo,
    const __grid_constant__ CUtensorMap tma_do,
    const __grid_constant__ CUtensorMap tma_dg,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_b,
    const bf* __restrict__ DY_RAW,
    const bf* __restrict__ G_RAW,
    const bf* __restrict__ O_RAW,
    const bf* __restrict__ Q_RAW,
    const bf* __restrict__ K_RAW,
    const bf* __restrict__ V_RAW,
    const bf* __restrict__ B_RAW,
    bf* __restrict__ DO_RAW,
    bf* __restrict__ DG_RAW,
    bf* __restrict__ DQ_RAW,
    const float* __restrict__ LSE,
    float* __restrict__ DELTA,
    const float* __restrict__ GB,
    const uint8_t* __restrict__ MASK,
    const uint8_t* __restrict__ KEEP_U8,
    const float* __restrict__ KR_PTR) {
  using namespace w8_dq;
  constexpr bool HAS_TAIL = (TAIL_N > 0);
  const int nk_total = nk_full + (HAS_TAIL ? 1 : 0);

  const int qt = qt_used - 1 - (static_cast<int>(blockIdx.x) % qt_used);
  const int row_i = static_cast<int>(blockIdx.x) / qt_used;
  if (row_i >= L) return;

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  const uint32_t sKV = sBase;                          // 32 KiB (aliased: sWo)
  const uint32_t sB  = sKV + 2 * 2 * KV_STG * 2;       // 32 KiB (aliased: sG + sO)
  const uint32_t sDO = sB  + 2 * 2 * BT * 2;           // 16 KiB (aliased: sDY, stays resident!)
  const uint32_t sQ  = sDO + PT * 2;                   // 16 KiB (aliased: sDG, then Q[64,128]!)
  const uint32_t sLD = sQ  + PT * 2;                   // 2 KiB: [2][NH][BM] float (lse, delta)
  const uint32_t bar0 = sLD + 2048;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + (bar0 - sBase) + 256u);
  float* s_lse = reinterpret_cast<float*>(raw + (sLD - sBase));
  float* s_dlt = s_lse + NH * BM;

  auto sK_ = [&](int w, int st) { return sKV + (w * 2 + st) * KV_STG * 2; };
  auto sV_ = [&](int w, int st) { return sK_(w, st) + KVT * 2; };
  auto sB_ = [&](int w, int st) { return sB  + (w * 2 + st) * BT * 2; };
  auto bkv = [&](int w, int st) { return bar0 + 8u * (w * 2 + st); };
  auto bb  = [&](int w, int st) { return bar0 + 8u * (4 + w * 2 + st); };
  const uint32_t bpro = bar0 + 8u * 8;
  const uint32_t bqld = bar0 + 8u * 9;

  const int tid = threadIdx.x, w = tid >> 7, Tt = tid & 127;
  const int wi = Tt >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int lr64 = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  const bool bias_tma_ok = ((bias_ld & 7) == 0);

  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    for (int i = 0; i < 10; ++i) bar_init(bars + i, 1);
    bar_init_fence();
  }
  init_mask_bits(s_m, L, MASK, tid);
  __syncthreads();

  const bool has_dead = (s_m[kMaskWords] != 0u);
  const bool row_live = !has_dead || mask_bit(s_m, row_i);
  if (__builtin_expect(!row_live, 0)) {
    const int q_base = qt * BM;
    for (int idx = tid; idx < BM * (C / 4); idx += THREADS) {
      const int rl = idx / (C / 4), c4 = (idx - rl * (C / 4)) * 4;
      const int qg = q_base + rl;
      if (qg < L) {
        const long r = static_cast<long>(row_i) * L + qg;
        const uint2 z = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(DO_RAW + r * C + c4) = z;
        *reinterpret_cast<uint2*>(DG_RAW + r * C + c4) = z;
        *reinterpret_cast<uint2*>(DQ_RAW + r * C + c4) = z;
      }
    }
    for (int idx = tid; idx < BM * NH; idx += THREADS) {
      const int rl = idx / NH, h = idx - rl * NH;
      if (q_base + rl < L) DELTA[(static_cast<long>(row_i) * NH + h) * lse_ld + q_base + rl] = 0.f;
    }
    if constexpr (HAS_QT) {
      if (qt == qt_used - 1) {
        for (int idx = tid; idx < rem_q * (C / 4); idx += THREADS) {
          const int ql = idx / (C / 4), c4 = (idx - ql * (C / 4)) * 4;
          const int qg = qt_used * BM + ql;
          if (qg < L) {
            const long r = static_cast<long>(row_i) * L + qg;
            const uint2 z = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(DO_RAW + r * C + c4) = z;
            *reinterpret_cast<uint2*>(DG_RAW + r * C + c4) = z;
            *reinterpret_cast<uint2*>(DQ_RAW + r * C + c4) = z;
          }
        }
        for (int idx = tid; idx < rem_q * NH; idx += THREADS) {
          const int ql = idx / NH, h = idx - ql * NH;
          const int qg = qt_used * BM + ql;
          if (qg < L) DELTA[(static_cast<long>(row_i) * NH + h) * lse_ld + qg] = 0.f;
        }
      }
    }
    return;
  }

  // ---- PROLOG: FUSED B3 (dY @ Wo^T -> dO, dG, delta) ----
  const uint32_t sWo = sKV;           // 32 KiB
  const uint32_t sG  = sB;            // 16 KiB
  const uint32_t sO  = sB + PT * 2;   // 16 KiB
  if (tid == 0) {
    expect_tx(bpro, static_cast<uint32_t>((C * C + 3 * PT) * 2));
    for (int kh = 0; kh < 2; ++kh) {
      load_2d(&tma_wo, sWo + kh * C * 128, bpro, kh * 64, 0);
      load_3d_ef(&tma_g, sG + kh * PT, bpro, kh * 64, qt * BM, row_i);
      load_3d_ef(&tma_o, sO + kh * PT, bpro, kh * 64, qt * BM, row_i);
      if (tr) load_4d_ef(&tma_dy, sDO + kh * PT, bpro, kh * 64, qt * BM, row_i, 0);
      else load_3d_ef(&tma_dy, sDO + kh * PT, bpro, kh * 64, qt * BM, row_i);
    }
  }
  // Load LSE into s_lse while B3 TMA loads are in flight
  for (int idx = tid; idx < NH * BM; idx += THREADS) {
    const int h = idx / BM, ql = idx - h * BM;
    const int qg = qt * BM + ql;
    s_lse[idx] = (qg < L) ? __ldg(LSE + (static_cast<long>(row_i) * NH + h) * lse_ld + qg) : 0.f;
  }
  wait(bpro, 0);

  auto ch128 = [&](uint32_t base, int c16) {
    return base + (c16 >> 3) * PT + lr64 * 128 + (((c16 & 7) ^ (lr64 & 7)) << 4);
  };
  const int loc0 = qt * BM + 16 * wi + g8, loc1 = loc0 + 8;
  const uint32_t qmw_e = s_m[2 * qt + (wi >> 1)];
  const bool ql0 = (loc0 < L) && (!has_dead || (((qmw_e >> (loc0 & 31)) & 1u) != 0u));
  const bool ql1 = (loc1 < L) && (!has_dead || (((qmw_e >> (loc1 & 31)) & 1u) != 0u));
  const float inv_kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  uint32_t ya[8][4];
  uint32_t kr0[8], kr1[8];
  if constexpr (HAS_DROP) {
    prefetch_keep_row_u32x8(kr0, KEEP_U8 + (ql0 ? loc0 : 0) * C, t4, ql0);
    prefetch_keep_row_u32x8(kr1, KEEP_U8 + (ql1 ? loc1 : 0) * C, t4, ql1);
  }
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    ldsm_x4(ch128(sDO, 2 * kb + lcol8), ya[kb]);
#pragma unroll
    for (int e = 0; e < 4; ++e)
      if (!((e & 1) ? ql1 : ql0)) ya[kb][e] = 0u;
    if constexpr (HAS_DROP) {
#pragma unroll
      for (int p2 = 0; p2 < 2; ++p2) {
        const uint16_t k2_0 = extract_keep_u16_shfl(kr0, 2 * kb + p2, lane);
        const uint16_t k2_1 = extract_keep_u16_shfl(kr1, 2 * kb + p2, lane);
        if (ql0) {
          const float2 yv = bf2f(ya[kb][2 * p2 + 0]);
          ya[kb][2 * p2 + 0] = pack2(apply_drop_f32(yv.x, static_cast<uint8_t>(k2_0 & 0xffu), inv_kr),
                                     apply_drop_f32(yv.y, static_cast<uint8_t>(k2_0 >> 8), inv_kr));
        }
        if (ql1) {
          const float2 yv = bf2f(ya[kb][2 * p2 + 1]);
          ya[kb][2 * p2 + 1] = pack2(apply_drop_f32(yv.x, static_cast<uint8_t>(k2_1 & 0xffu), inv_kr),
                                     apply_drop_f32(yv.y, static_cast<uint8_t>(k2_1 >> 8), inv_kr));
        }
      }
    }
  }
  float du[32];
  wg_fence();
#pragma unroll
  for (int kb = 0; kb < 8; ++kb)
    mma_rs_n64<1>(du, ya[kb], desc_mn128(sWo + w * C * 128 + kb * 2048, C * 128), kb ? 1u : 0u);
  wg_commit(); wg_wait<0>();
  fence_regs(du);
  __syncthreads();  // all threads finished reading sDO (dY) before overwriting sDO with dO!

  float dl[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int c16 = 8 * w + 2 * kb + lcol8;
    uint32_t gg[4], oo[4], da[4], dga[4];
    ldsm_x4(ch128(sG, c16), gg);
    ldsm_x4(ch128(sO, c16), oo);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = 2 * kb + (e >> 1), hf = e & 1;
      if (!(hf ? ql1 : ql0)) { da[e] = 0u; dga[e] = 0u; continue; }
      float2 gate_pair = bf2f(gg[e]);
      const float2 out_pair = bf2f(oo[e]);
      if (GB != nullptr) {
        const float2 bias_pair = __ldg(reinterpret_cast<const float2*>(GB + w * 64 + 16 * kb + 8 * (e >> 1) + 2 * t4));
        gate_pair.x += bias_pair.x;
        gate_pair.y += bias_pair.y;
      }
      gate_silu_bwd_bf16x2(gate_pair, out_pair, du[4 * i + 2 * hf], du[4 * i + 2 * hf + 1], da[e], dga[e]);
      const float2 dr_ = bf2f(da[e]);
      dl[hf][i >> 2] = fmaf(dr_.x, out_pair.x, fmaf(dr_.y, out_pair.y, dl[hf][i >> 2]));
    }
    stsm_x4(ch128(sDO, c16), da[0], da[1], da[2], da[3]);
    stsm_x4(ch128(sQ,  c16), dga[0], dga[1], dga[2], dga[3]);
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
    for (int hl = 0; hl < 2; ++hl) {
      const float dv = quad_sum(dl[hf][hl]);
      if (t4 == 0) {
        const int rl = 16 * wi + g8 + 8 * hf;
        const int h = w * 2 + hl;
        s_dlt[h * BM + rl] = dv;
        if (qt * BM + rl < L)
          DELTA[(static_cast<long>(row_i) * NH + h) * lse_ld + qt * BM + rl] = dv;
      }
    }
  }
  fence_proxy_async();
  __syncthreads();
  if (tid == 0) {
    for (int kh = 0; kh < 2; ++kh) {
      store_3d_el(&tma_do, sDO + kh * PT, kh * 64, qt * BM, row_i);
      store_3d_el(&tma_dg, sQ  + kh * PT, kh * 64, qt * BM, row_i);
    }
    bulk_commit();
    // Wait for sQ (dG) to be read by TMA, while keeping sDO resident!
    bulk_wait_read<0>();
    // Now load Q[64, 128] into sQ!
    expect_tx(bqld, static_cast<uint32_t>(2 * PT));
    for (int kh = 0; kh < 2; ++kh)
      load_3d_ef(&tma_q, sQ + kh * PT, bqld, kh * 64, qt * BM, row_i);
  }

  auto load_bias_tile = [&](int h, int j, int st) __attribute__((always_inline)) {
    if (bias_tma_ok) {
      if (Tt == 0) {
        expect_tx(bb(w, st), BT * 2);
        load_3d(&tma_b, sB_(w, st), bb(w, st), j * BN, qt * BM, h);
      }
    } else {
      const bf* bh = B_RAW + static_cast<long>(h) * L * bias_ld;
      const uint32_t dst_base = sB_(w, st);
      for (int idx = Tt; idx < (BM * BN) / 2; idx += 128) {
        const int r = idx / (BN / 2), c2 = (idx - r * (BN / 2)) * 2;
        const int gr = qt * BM + r, gc = j * BN + c2;
        uint32_t val = 0u;
        if (gr < L && gc < L) {
          val = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(bh + static_cast<long>(gr) * bias_ld + gc)));
          if (gc + 1 < L)
            val |= static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(bh + static_cast<long>(gr) * bias_ld + gc + 1))) << 16;
        }
        const int c8 = c2 >> 3, off = (c2 & 7) * 2;
        *reinterpret_cast<uint32_t*>(raw + (dst_base + r * 128 + ((c8 ^ (r & 7)) << 4) + off - sBase)) = val;
      }
      fence_proxy_async();
      named_sync(1 + w, 128);
      if (Tt == 0) arrive(bb(w, st));
    }
  };
  auto load_kv_stage = [&](int h, int j, int st) __attribute__((always_inline)) {
    if (Tt == 0) {
      expect_tx(bkv(w, st), KV_STG * 2);
      // K[row_i] and V[row_i] are reused across all qt_used Q-tile CTAs; keep normal L2 residency.
      load_3d(&tma_k, sK_(w, st), bkv(w, st), h * D, j * BN, row_i);
      load_3d(&tma_v, sV_(w, st), bkv(w, st), h * D, j * BN, row_i);
    }
  };

  // Prefetch h0, j=0 KV & bias while Q loads (note: sKV/sB are free after __syncthreads above!)
  // Wait for bqld before reading Q, and ensure sKV/sB aren't written while any warp is still in B3!
  // We already __syncthreads()'d after B3 read sG/sO/sWo, so sKV/sB are 100% free right now!
  int cur = 0;
  int kv_ph0 = 0, kv_ph1 = 0, b_ph0 = 0, b_ph1 = 0;
  load_kv_stage(w * 2, 0, 0);
  load_bias_tile(w * 2, 0, 0);
  wait(bqld, 0);

  for (int hi = 0; hi < 2; ++hi) {
    const int h = w * 2 + hi;
    if (hi > 0) {
      load_kv_stage(h, 0, cur);
      load_bias_tile(h, 0, cur);
    }
    uint32_t qa[2][4], da[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int c16 = 8 * w + 4 * hi + 2 * ks + lcol8;
      ldsm_x4(ch128(sQ,  c16), qa[ks]);
      ldsm_x4(ch128(sDO, c16), da[ks]);
    }
    const int r0_l = 16 * wi + g8, r1_l = r0_l + 8;
    const float ls0 = s_lse[h * BM + r0_l], ls1 = s_lse[h * BM + r1_l];
    const float dl0 = s_dlt[h * BM + r0_l], dl1 = s_dlt[h * BM + r1_l];
    const bool b0 = ql0 && isfin_fast(ls0), b1 = ql1 && isfin_fast(ls1);
    const bool okd0 = isfin_fast(dl0), okd1 = isfin_fast(dl1);

    float dq[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) dq[i] = 0.f;

    for (int j = 0; j < nk_full; ++j) {
      const int st = cur, nst = cur ^ 1;
      wait(bb(w, st), st ? b_ph1 : b_ph0);
      if (st) b_ph1 ^= 1; else b_ph0 ^= 1;
      const uint32_t btile = sB_(w, st) + lr64 * 128;
      float st_[32];
      load_bias_tile_swz_f32(btile, lcol8, x7, st_);
      fence_regs(st_);
      wait(bkv(w, st), st ? kv_ph1 : kv_ph0);
      if (st) kv_ph1 ^= 1; else kv_ph0 ^= 1;
      if (__builtin_expect(has_dead, 0)) {
        sanitize_tile64(raw + (sK_(w, st) - sBase), s_m[2 * j], s_m[2 * j + 1], Tt);
        sanitize_tile64(raw + (sV_(w, st) - sBase), s_m[2 * j], s_m[2 * j + 1], Tt);
        fence_proxy_async();
        named_sync(1 + w, 128);
      }
      if (j + 1 < nk_total) {
        load_kv_stage(h, j + 1, nst);
        load_bias_tile(h, j + 1, nst);
      }
      const uint32_t kaddr = sK_(w, st), vaddr = sV_(w, st);
      wg_fence();
      mma_rs_n64<0>(st_, qa[0], desc_k64(kaddr), 1u);
      mma_rs_n64<0>(st_, qa[1], desc_k64(kaddr + 32), 1u);
      wg_commit(); wg_wait<0>();
      fence_regs(st_);
      uint32_t pa[16];
      const uint32_t km0 = has_dead ? s_m[2 * j] : 0xffffffffu;
      const uint32_t km1 = has_dead ? s_m[2 * j + 1] : 0xffffffffu;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = 8 * i + 2 * t4;
        const uint32_t mw = (c0 < 32) ? km0 : km1;
        const bool k0 = !has_dead || (((mw >> (c0 & 31)) & 1u) != 0u);
        const bool k1 = !has_dead || (((mw >> ((c0 + 1) & 31)) & 1u) != 0u);
        const float p0 = (b0 && k0) ? ex2f(fmaf(st_[4 * i + 0], scl, -ls0)) : 0.f;
        const float p1 = (b0 && k1) ? ex2f(fmaf(st_[4 * i + 1], scl, -ls0)) : 0.f;
        const float p2 = (b1 && k0) ? ex2f(fmaf(st_[4 * i + 2], scl, -ls1)) : 0.f;
        const float p3 = (b1 && k1) ? ex2f(fmaf(st_[4 * i + 3], scl, -ls1)) : 0.f;
        pa[2 * i + 0] = pack2(p0, p1);
        pa[2 * i + 1] = pack2(p2, p3);
      }
      // Reuse st_ registers for dP = dO @ V^T (keeps peak regs <= 128!)
      wg_fence();
      mma_rs_n64<0>(st_, da[0], desc_k64(vaddr), 0u);
      mma_rs_n64<0>(st_, da[1], desc_k64(vaddr + 32), 1u);
      wg_commit(); wg_wait<0>();
      fence_regs(st_);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 p01 = bf2f(pa[2 * i + 0]);
        const float2 p23 = bf2f(pa[2 * i + 1]);
        const float d0 = okd0 ? (p01.x * (st_[4 * i + 0] - dl0) * scale) : 0.f;
        const float d1 = okd0 ? (p01.y * (st_[4 * i + 1] - dl0) * scale) : 0.f;
        const float d2 = okd1 ? (p23.x * (st_[4 * i + 2] - dl1) * scale) : 0.f;
        const float d3 = okd1 ? (p23.y * (st_[4 * i + 3] - dl1) * scale) : 0.f;
        pa[2 * i + 0] = pack2(d0, d1);
        pa[2 * i + 1] = pack2(d2, d3);
      }
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t a[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
        mma_rs_n32<1>(dq, a, desc_mn64(kaddr + kk * 1024, KVT * 2), 1u);
      }
      wg_commit(); wg_wait<0>();
      fence_regs(dq);
      named_sync(1 + w, 128);
      cur = nst;
    }

    if constexpr (HAS_TAIL) {
      const int j = nk_full, st = cur, nst = cur ^ 1;
      wait(bb(w, st), st ? b_ph1 : b_ph0);
      if (st) b_ph1 ^= 1; else b_ph0 ^= 1;
      const uint32_t btile = sB_(w, st) + lr64 * 128;
      constexpr int NI2 = (TAIL_N + 15) / 16;
      constexpr int NE = TAIL_N / 2;
      float st_[NE];
#pragma unroll
      for (int i2 = 0; i2 < NI2; ++i2) {
        uint32_t r4[4];
        ldsm_x4(btile + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
        const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
        st_[8 * i2 + 0] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
        if constexpr (TAIL_N > 8) {
          st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
        }
      }
      fence_regs(st_);
      wait(bkv(w, st), st ? kv_ph1 : kv_ph0);
      if (st) kv_ph1 ^= 1; else kv_ph0 ^= 1;
      if (__builtin_expect(has_dead, 0)) {
        sanitize_tile64(raw + (sK_(w, st) - sBase), s_m[2 * j], s_m[2 * j + 1], Tt);
        sanitize_tile64(raw + (sV_(w, st) - sBase), s_m[2 * j], s_m[2 * j + 1], Tt);
        fence_proxy_async();
        named_sync(1 + w, 128);
      }
      const uint32_t kaddr = sK_(w, st), vaddr = sV_(w, st);
      auto run_tail_mma = [&](float (&arr)[NE], uint32_t addr, uint32_t sd, const uint32_t (&op)[2][4]) __attribute__((always_inline)) {
        wg_fence();
        if constexpr (TAIL_N == 8) {
          float tmp[4]; for (int i = 0; i < 4; ++i) tmp[i] = sd ? arr[i] : 0.f;
          mma_rs_n8<0>(tmp, op[0], desc_k64(addr), sd);
          mma_rs_n8<0>(tmp, op[1], desc_k64(addr + 32), 1u);
          wg_commit(); wg_wait<0>();
          for (int i = 0; i < 4; ++i) arr[i] = tmp[i];
        } else if constexpr (TAIL_N == 16) {
          float tmp[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) tmp[i] = sd ? arr[i] : 0.f;
          mma_rs_n16<0>(tmp, op[0], desc_k64(addr), sd);
          mma_rs_n16<0>(tmp, op[1], desc_k64(addr + 32), 1u);
          wg_commit(); wg_wait<0>();
#pragma unroll
          for (int i = 0; i < 8; ++i) arr[i] = tmp[i];
        } else {
          float tmp[32];
#pragma unroll
          for (int i = 0; i < 32; ++i) tmp[i] = sd ? arr[i] : 0.f;
          mma_rs_n64<0>(tmp, op[0], desc_k64(addr), sd);
          mma_rs_n64<0>(tmp, op[1], desc_k64(addr + 32), 1u);
          wg_commit(); wg_wait<0>();
#pragma unroll
          for (int i = 0; i < 32; ++i) arr[i] = tmp[i];
        }
        fence_regs(arr);
      };
      run_tail_mma(st_, kaddr, 1u, qa);
      constexpr int PV_STEPS = (TAIL_N + 15) / 16;
      uint32_t pa[PV_STEPS * 4];
#pragma unroll
      for (int i = 0; i < PV_STEPS * 4; ++i) pa[i] = 0u;
#pragma unroll
      for (int i = 0; i < TAIL_N / 8; ++i) {
        const int c0 = 8 * i + 2 * t4;
        const bool k0 = (c0 < tail_k) && (!has_dead || mask_bit(s_m, j * BN + c0));
        const bool k1 = (c0 + 1 < tail_k) && (!has_dead || mask_bit(s_m, j * BN + c0 + 1));
        const float p0 = (b0 && k0) ? ex2f(fmaf(st_[4 * i + 0], scl, -ls0)) : 0.f;
        const float p1 = (b0 && k1) ? ex2f(fmaf(st_[4 * i + 1], scl, -ls0)) : 0.f;
        const float p2 = (b1 && k0) ? ex2f(fmaf(st_[4 * i + 2], scl, -ls1)) : 0.f;
        const float p3 = (b1 && k1) ? ex2f(fmaf(st_[4 * i + 3], scl, -ls1)) : 0.f;
        pa[2 * i + 0] = pack2(p0, p1);
        pa[2 * i + 1] = pack2(p2, p3);
      }
      run_tail_mma(st_, vaddr, 0u, da);
#pragma unroll
      for (int i = 0; i < TAIL_N / 8; ++i) {
        const float2 p01 = bf2f(pa[2 * i + 0]);
        const float2 p23 = bf2f(pa[2 * i + 1]);
        const float d0 = okd0 ? (p01.x * (st_[4 * i + 0] - dl0) * scale) : 0.f;
        const float d1 = okd0 ? (p01.y * (st_[4 * i + 1] - dl0) * scale) : 0.f;
        const float d2 = okd1 ? (p23.x * (st_[4 * i + 2] - dl1) * scale) : 0.f;
        const float d3 = okd1 ? (p23.y * (st_[4 * i + 3] - dl1) * scale) : 0.f;
        pa[2 * i + 0] = pack2(d0, d1);
        pa[2 * i + 1] = pack2(d2, d3);
      }
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < PV_STEPS; ++kk) {
        const uint32_t a[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
        mma_rs_n32<1>(dq, a, desc_mn64(kaddr + kk * 1024, KVT * 2), 1u);
      }
      wg_commit(); wg_wait<0>();
      fence_regs(dq);
      named_sync(1 + w, 128);
      cur = nst;
    }

    // Write dQ DIRECTLY (ZERO atomics, ZERO dq_ws memset!)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int qr = qt * BM + 16 * wi + g8 + 8 * hf;
      if (qr >= L) continue;
      const bool ok = hf ? ql1 : ql0;
      uint32_t in[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        in[i] = ok ? pack2(dq[4 * i + 2 * hf], dq[4 * i + 2 * hf + 1]) : 0u;
      *reinterpret_cast<uint4*>(DQ_RAW + (static_cast<long>(row_i) * L + qr) * C + h * D + 8 * t4) =
          quad_transpose_m(in, lane);
    }
  }

  // ---- FOLDED Q_TAIL EPILOGUE (B3 + dQ for rem_q = 1..16 rows!) ----
  if constexpr (HAS_QT) {
    if (qt == qt_used - 1) {
      __syncthreads();
      // Reload sWo[128, 128] into sKV (32 KiB, L2-hot!)
      if (tid == 0) {
        expect_tx(bpro, static_cast<uint32_t>(C * C * 2));
        for (int kh = 0; kh < 2; ++kh) load_2d(&tma_wo, sWo + kh * C * 128, bpro, kh * 64, 0);
      }
      wait(bpro, 1);  // Note: bpro completed phase 0 in prolog -> phase 1 now!
      const int wid = tid >> 5;
      const float inv_kr_t = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
      for (int ql = wid; ql < rem_q; ql += 8) {
        const int qg = qt_used * BM + ql;
        if (qg >= L) continue;
        const bool q_ok = !has_dead || mask_bit(s_m, qg);
        const long r_out = static_cast<long>(row_i) * L + qg;
        if (!q_ok) {
          const uint2 z = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(DO_RAW + r_out * C + lane * 4) = z;
          *reinterpret_cast<uint2*>(DG_RAW + r_out * C + lane * 4) = z;
          *reinterpret_cast<uint2*>(DQ_RAW + r_out * C + lane * 4) = z;
          if (lane < NH) DELTA[(static_cast<long>(row_i) * NH + lane) * lse_ld + qg] = 0.f;
          continue;
        }
        const long r_dy = tr ? (static_cast<long>(qg) * L + row_i) : r_out;
        float* sDY_r = reinterpret_cast<float*>(raw + (sDO - sBase)) + wid * C;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int c = lane * 4 + e;
          float yv = __bfloat162float(__ldg(DY_RAW + r_dy * C + c));
          if constexpr (HAS_DROP) yv = apply_drop_f32(yv, __ldg(KEEP_U8 + qg * C + c), inv_kr_t);
          sDY_r[c] = yv;
        }
        __syncwarp();
        float* sDO_r = reinterpret_cast<float*>(raw + (sQ - sBase)) + wid * C;
        const int c0 = lane * 4;
        float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
        for (int k = 0; k < C; ++k) {
          const float dy_k = sDY_r[k];
          const uint32_t w_base = sWo + (c0 >> 6) * C * 128 + k * 128;
          const uint32_t c_sw = (((c0 & 63) >> 3) ^ (k & 7)) * 16 + (c0 & 7) * 2;
          const uint2 w4_ = *reinterpret_cast<const uint2*>(raw + (w_base + c_sw - sBase));
          const float2 wa = bf2f(w4_.x), wb = bf2f(w4_.y);
          u0 = fmaf(dy_k, wa.x, u0); u1 = fmaf(dy_k, wa.y, u1);
          u2 = fmaf(dy_k, wb.x, u2); u3 = fmaf(dy_k, wb.y, u3);
        }
        auto fin_b3 = [&](float du_v, int in_c, float& do_out, float& dg_out) __attribute__((always_inline)) {
          float g_v = __bfloat162float(__ldg(G_RAW + r_out * C + in_c));
          if (GB != nullptr) g_v += __ldg(GB + in_c);
          const float o_v = __bfloat162float(__ldg(O_RAW + r_out * C + in_c));
          const float sg = sigmoid_t(g_v);
          do_out = bf16_rn(du_v * sg);
          dg_out = bf16_rn(du_v * o_v * sg * (1.f - sg));
          sDO_r[in_c] = do_out;
        };
        float do0, do1, do2, do3, dg0, dg1, dg2, dg3;
        fin_b3(u0, c0 + 0, do0, dg0); fin_b3(u1, c0 + 1, do1, dg1);
        fin_b3(u2, c0 + 2, do2, dg2); fin_b3(u3, c0 + 3, do3, dg3);
        *reinterpret_cast<uint2*>(DO_RAW + r_out * C + c0) = make_uint2(pack2(do0, do1), pack2(do2, do3));
        *reinterpret_cast<uint2*>(DG_RAW + r_out * C + c0) = make_uint2(pack2(dg0, dg1), pack2(dg2, dg3));
        __syncwarp();
        // 32-key warp-parallel dQ in sB (32 KiB) + sDY_r reused for sQw/sDOw/sDSw!
        bf* sKw = reinterpret_cast<bf*>(raw + (sB - sBase)) + wid * (32 * 32);
        bf* sVw = reinterpret_cast<bf*>(raw + (sB - sBase)) + 8 * (32 * 32) + wid * (32 * 32);
        float* sQw = sDY_r;          // 32 floats
        float* sDw = sDY_r + 32;     // 32 floats
        float* sDSw = sDY_r + 64;    // 32 floats
#pragma unroll 1
        for (int h = 0; h < NH; ++h) {
          const float do_v = sDO_r[h * D + lane];
          const float o_v = __bfloat162float(__ldg(O_RAW + r_out * C + h * D + lane));
          const float dl_v = warp_sum(do_v * o_v);
          if (lane == 0) DELTA[(static_cast<long>(row_i) * NH + h) * lse_ld + qg] = dl_v;
          const float ls_v = __ldg(LSE + (static_cast<long>(row_i) * NH + h) * lse_ld + qg);
          const float q_v = __bfloat162float(__ldg(Q_RAW + r_out * C + h * D + lane));
          sQw[lane] = q_v;
          sDw[lane] = do_v;
          __syncwarp();
          float dq_v = 0.f;
          if (isfin_fast(ls_v) && isfin_fast(dl_v)) {
            const bf* kh_p = K_RAW + static_cast<long>(row_i) * L * C + h * D;
            const bf* vh_p = V_RAW + static_cast<long>(row_i) * L * C + h * D;
            const bf* bh_p = B_RAW + (static_cast<long>(h) * L + qg) * bias_ld;
            for (int k0 = 0; k0 < L; k0 += 32) {
              const int kl = k0 + lane;
              const bool valid_k = (kl < L) && (!has_dead || mask_bit(s_m, kl));
              const int kr_off = lane >> 2, kc_off = (lane & 3) * 8;
#pragma unroll
              for (int r8 = 0; r8 < 32; r8 += 8) {
                const int gk = k0 + r8 + kr_off;
                const bool ok_r = (gk < L) && (!has_dead || mask_bit(s_m, gk));
                const long roff = static_cast<long>(gk) * C + kc_off;
                *reinterpret_cast<uint4*>(sKw + (r8 + kr_off) * 32 + kc_off) =
                    ok_r ? __ldg(reinterpret_cast<const uint4*>(kh_p + roff)) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(sVw + (r8 + kr_off) * 32 + kc_off) =
                    ok_r ? __ldg(reinterpret_cast<const uint4*>(vh_p + roff)) : make_uint4(0u, 0u, 0u, 0u);
              }
              __syncwarp();
              float ds_k = 0.f;
              if (valid_k) {
                float s_acc = 0.f, dp_acc = 0.f;
                const bf* kp = sKw + lane * 32;
                const bf* vp = sVw + lane * 32;
#pragma unroll 8
                for (int d = 0; d < D; ++d) {
                  s_acc = fmaf(sQw[d], __bfloat162float(kp[d]), s_acc);
                  dp_acc = fmaf(sDw[d], __bfloat162float(vp[d]), dp_acc);
                }
                const float p_ = ex2f(fmaf(s_acc + __bfloat162float(__ldg(bh_p + kl)), scl, -ls_v));
                ds_k = p_ * (dp_acc - dl_v) * scale;
              }
              sDSw[lane] = ds_k;
              __syncwarp();
#pragma unroll 8
              for (int r = 0; r < 32; ++r)
                dq_v = fmaf(sDSw[r], __bfloat162float(sKw[r * 32 + lane]), dq_v);
              __syncwarp();
            }
          }
          DQ_RAW[r_out * C + h * D + lane] = __float2bfloat16_rn(dq_v);
        }
      }
    }
  }
}

// ===========================================================================
// KERNEL 4: R=4 ZERO-ATOMIC dK/dV Pass 2 (1 CTA/SM, 512 compute thr, 166 KiB SMEM)
//   - 4 WGs own 4 consecutive outer rows (row0 + w), sharing sBias[64,64] (4x reuse!).
//   - 4x fewer dBias TMA reduce_add_3d packets (2-stage sDB FP32 daisy-chain w=0->1->2->3).
//   - Zero dK/dV atomics! Folds Q_tail (mma_ss_n8/n16) AND K_tail + corner (kills ktail!).
// ===========================================================================
namespace w8_dkv {
constexpr int KR = 4, BK = 64, BQ = 64, THREADS = 512;
constexpr int QT = BQ * D, KT = BK * D, BT = BQ * BK;
constexpr int KV_ALL = KR * KT;              // 4 * 2048 = 8192 bf16 = 16 KiB each for K and V
constexpr int Q_STG = KR * QT;               // 16 KiB per stage (2 stages = 32 KiB)
constexpr int LD_STG = KR * 2 * BQ;          // 2 KiB per stage (2 stages = 4 KiB)
constexpr int DB_BYTES = 64 * 64 * 4;        // 16 KiB per stage (2 stages = 32 KiB)
// sK (16K) + sV (16K) + sB[2] (16K) + sQ[2] (32K) + sDO[2] (32K) + sLD[2] (4K) + sDB[2] (32K) + sQDS (24K) + ctrl (2K) = 174 KiB!
constexpr int QDS_BYTES = 4 * 128 * 12 * 4;  // 24 KiB scratch for NT==16 (0..7 dS, 8..11 pa, 0 spills!)
constexpr int SMEM = (2 * KV_ALL + 2 * BT + 2 * 2 * Q_STG) * 2 + 2 * LD_STG * 4 + 2 * DB_BYTES + QDS_BYTES + 2048;
static_assert(SMEM <= kMaxSmem, "w8_dkv smem");
}  // namespace w8_dkv

template <int TAIL_SZ, bool HAS_KT>
__global__ void __launch_bounds__(w8_dkv::THREADS, 1) w8_b2_dkv_r4_kernel(
    int L, int bias_ld, int dbias_ld, int lse_ld, int kt_used, int nk_full, int tail_q, int rem_k,
    float scl, float scale,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_d,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_db,
    const bf* __restrict__ Q_RAW,
    const bf* __restrict__ DO_RAW,
    const bf* __restrict__ K_RAW,
    const bf* __restrict__ V_RAW,
    const bf* __restrict__ B_RAW,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK,
    float* __restrict__ DBIAS,
    bf* __restrict__ DK_RAW,
    bf* __restrict__ DV_RAW) {
  using namespace w8_dkv;
  constexpr bool HAS_QT = (TAIL_SZ > 0);
  const int qs_total = nk_full + (HAS_QT ? 1 : 0);

  // Swizzle kt so kt_used-1 (folded K_tail!) runs FIRST in Wave 1!
  int rem = static_cast<int>(blockIdx.x);
  const int kt = kt_used - 1 - (rem % kt_used);
  rem /= kt_used;
  const int h = rem % NH;
  const int g = rem / NH;
  const int row0 = g * KR;
  if (row0 >= L) return;

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  const uint32_t sKV = sBase;                                 // 32 KiB (resident K, V for 4 rows)
  const uint32_t sB  = sKV + 2 * KV_ALL * 2;                  // 16 KiB (2 x 8 KiB)
  const uint32_t sQD = sB  + 2 * BT * 2;                      // 64 KiB (2 x 4 x (Q+DO))
  const uint32_t sLD = sQD + 2 * 2 * Q_STG * 2;               // 4 KiB
  const uint32_t sDB = sLD + 2 * LD_STG * 4;                  // 32 KiB (2 x 16 KiB)
  const uint32_t sQDS = sDB + 2 * DB_BYTES;                   // 16 KiB scratch for NT==16
  const uint32_t bar0 = sQDS + QDS_BYTES;                     // ctrl + s_m
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + (bar0 - sBase) + 256u);

  auto sK_ = [&](int r) { return sKV + r * KT * 2; };
  auto sV_ = [&](int r) { return sKV + KV_ALL * 2 + r * KT * 2; };
  auto sB_ = [&](int st) { return sB + st * BT * 2; };
  auto sQ_ = [&](int st, int r) { return sQD + (st * KR + r) * 2 * QT * 2; };
  auto sD_ = [&](int st, int r) { return sQ_(st, r) + QT * 2; };
  auto sL_ = [&](int st, int r) { return sLD + (st * KR + r) * 2 * BQ * 4; };
  auto sDB_ = [&](int slot) { return sDB + slot * DB_BYTES; };

  const uint32_t bkv = bar0;
  auto bsf = [&](int st) { return bar0 + 8u * (1 + st); };                 // 1..2
  auto bse = [&](int st) { return bar0 + 8u * (3 + st); };                 // 3..4 (count 4 WGs? wait count=4!)
  auto dbe = [&](int slot) { return bar0 + 8u * (5 + slot); };             // 5..6 (count 1: w=3)
  auto dbst = [&](int slot, int step) { return bar0 + 8u * (7 + slot * 3 + step); };  // 7..12 (step=0,1,2)

  const int tid = threadIdx.x, w = tid >> 7, Tt = tid & 127;
  const int wi = Tt >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const bool bias_tma_ok = ((bias_ld & 7) == 0);

  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    bar_init(bars + 0, 1);  // bkv
    bar_init(bars + 1, 1); bar_init(bars + 2, 1);  // bsf[0..1]
    bar_init(bars + 3, 4); bar_init(bars + 4, 4);  // bse[0..1] (1 arrive per WG)
    bar_init(bars + 5, 1); bar_init(bars + 6, 1);  // dbe[0..1] (w=3)
    for (int i = 7; i < 13; ++i) bar_init(bars + i, 1);  // dbst
    bar_init_fence();
  }
  init_mask_bits(s_m, L, MASK, tid);
  __syncthreads();

  const bool has_dead = (s_m[kMaskWords] != 0u);
  const int n = row0 + w;
  const bool live = (n < L);
  const bool rl = live && (!has_dead || mask_bit(s_m, n));
  const int kv_valid = min(BK, L - kt * BK);
  const int k_base_t = 16 * wi + g8;
  const bool k_ok0 = (k_base_t < kv_valid) && (!has_dead || mask_bit(s_m, kt * BK + k_base_t));
  const bool k_ok1 = (k_base_t + 8 < kv_valid) && (!has_dead || mask_bit(s_m, kt * BK + k_base_t + 8));
  const int two_k = (kv_valid > 32) ? 1 : 0;

  // Load K, V (resident!) and prefetch s=0
  if (tid == 0) {
    prefetch_map(&tma_q); prefetch_map(&tma_d); prefetch_map(&tma_k);
    prefetch_map(&tma_v); prefetch_map(&tma_b); prefetch_map(&tma_db);
    expect_tx(bkv, static_cast<uint32_t>(2 * KV_ALL * 2));
    for (int r = 0; r < KR; ++r) {
      const int rn = min(row0 + r, L - 1);
      load_3d_ef(&tma_k, sK_(r), bkv, h * D, kt * BK, rn);
      load_3d_ef(&tma_v, sV_(r), bkv, h * D, kt * BK, rn);
    }
  }
  auto issue_s = [&](int s, int st) __attribute__((always_inline)) {
    if (tid == 0) {
      const int qlen = min(BQ, L - s * BQ);
      const uint32_t lb_pad = static_cast<uint32_t>(((qlen + 3) & ~3) * 4);
      uint32_t bytes = static_cast<uint32_t>(KR * (2 * QT * 2 + 2 * lb_pad));
      if (bias_tma_ok) bytes += static_cast<uint32_t>(BT * 2);
      expect_tx(bsf(st), bytes);
      if (bias_tma_ok) load_3d(&tma_b, sB_(st), bsf(st), kt * BK, s * BQ, h);
      for (int r = 0; r < KR; ++r) {
        const int rn = min(row0 + r, L - 1);
        load_3d_ef(&tma_q, sQ_(st, r), bsf(st), h * D, s * BQ, rn);
        load_3d_ef(&tma_d, sD_(st, r), bsf(st), h * D, s * BQ, rn);
        if (lb_pad > 0) {
          const uint32_t li = static_cast<uint32_t>((rn * NH + h) * lse_ld + s * BQ);
          load_1d_bulk(sL_(st, r), LSE + li, lb_pad, bsf(st));
          load_1d_bulk(sL_(st, r) + BQ * 4, DELTA + li, lb_pad, bsf(st));
        }
      }
    }
  };
  auto load_bias_fallback = [&](int s, int st) __attribute__((always_inline)) {
    if (!bias_tma_ok) {
      const bf* bh = B_RAW + static_cast<long>(h) * L * bias_ld;
      const uint32_t dst_base = sB_(st);
      for (int idx = tid; idx < (BQ * BK) / 2; idx += THREADS) {
        const int r = idx / (BK / 2), c2 = (idx - r * (BK / 2)) * 2;
        const int gr = s * BQ + r, gc = kt * BK + c2;
        uint32_t val = 0u;
        if (gr < L && gc < L) {
          val = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(bh + static_cast<long>(gr) * bias_ld + gc)));
          if (gc + 1 < L)
            val |= static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(bh + static_cast<long>(gr) * bias_ld + gc + 1))) << 16;
        }
        const int c8 = c2 >> 3, off = (c2 & 7) * 2;
        *reinterpret_cast<uint32_t*>(raw + (dst_base + r * 128 + ((c8 ^ (r & 7)) << 4) + off - sBase)) = val;
      }
      fence_proxy_async();
      __syncthreads();
    }
  };

  issue_s(0, 0);
  if (!bias_tma_ok) load_bias_fallback(0, 0);
  wait(bkv, 0);
  const uint32_t sk = sK_(w), sv = sV_(w);
  if (__builtin_expect(has_dead, 0)) {
    sanitize_tile64(raw + (sk - sBase), rl ? s_m[2 * kt] : 0u, rl ? s_m[2 * kt + 1] : 0u, Tt);
    sanitize_tile64(raw + (sv - sBase), rl ? s_m[2 * kt] : 0u, rl ? s_m[2 * kt + 1] : 0u, Tt);
    fence_proxy_async();
    named_sync(1 + w, 128);
  }

  float dk[16], dv[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) { dk[i] = 0.f; dv[i] = 0.f; }

  int st = 0, ph = 0;
  for (int s = 0; s < qs_total; ++s) {
    const int nst = st ^ 1;
    const int db_slot = s & 1, db_ph = (s >> 1) & 1;
    const int q_valid = min(BQ, L - s * BQ);
    const bool is_qtail = HAS_QT && (s == qs_total - 1);

    if (!bias_tma_ok && s > 0) {
      // bsf(st) awaited next; wait bse already done by tid==0? Sync handled below.
      load_bias_fallback(s, st);
    }
    wait(bsf(st), ph);
    if (s + 1 < qs_total && bias_tma_ok) {
      // Safe to prefetch s+1 into nst after waiting bse(nst)
      if (tid == 0) {
        wait(bse(nst), ((s + 1) >= 2 ? ((s + 1 - 2) >> 1) & 1 : 1));
      }
      issue_s(s + 1, nst);
    }
    const uint32_t bt = sB_(st), sq = sQ_(st, w), sd = sD_(st, w), sl = sL_(st, w);
    if (__builtin_expect(has_dead, 0)) {
      sanitize_tile64(raw + (sq - sBase), rl ? s_m[2 * s] : 0u, rl ? s_m[2 * s + 1] : 0u, Tt);
      sanitize_tile64(raw + (sd - sBase), rl ? s_m[2 * s] : 0u, rl ? s_m[2 * s + 1] : 0u, Tt);
      fence_proxy_async();
      named_sync(1 + w, 128);
    }

    auto db_daisy_impl = [&](auto ni_c, const float* dp_arr) __attribute__((always_inline)) {
      constexpr int NI_cnt = decltype(ni_c)::value;
      if (w == 0) wait(dbe(db_slot), db_ph ^ 1);
      else wait(dbst(db_slot, w - 1), db_ph);
      const uint32_t db_base = sDB_(db_slot);
#pragma unroll
      for (int i = 0; i < NI_cnt; ++i) {
        const int q0 = 8 * i + 2 * t4;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int k = 16 * wi + g8 + 8 * hf;
          const int half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
          const uint32_t addr0 = db_base + half * (64 * 128) + q0 * 128 + ((ck ^ (q0 & 7)) << 4) + kl;
          const uint32_t addr1 = db_base + half * (64 * 128) + (q0 + 1) * 128 + ((ck ^ ((q0 + 1) & 7)) << 4) + kl;
          float x0 = 0.f, x1 = 0.f;
          if (w > 0) {
            asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(x0) : "r"(addr0) : "memory");
            asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(x1) : "r"(addr1) : "memory");
          }
          const float d0 = rl ? ((TAIL_SZ == 16 && NI_cnt == 2)
                                     ? (reinterpret_cast<const float*>(raw + (sQDS - sBase)) + w * (128 * 12))[(4 * i + 2 * hf + 0) * 128 + Tt]
                                     : dp_arr[4 * i + 2 * hf + 0])
                              : 0.f;
          const float d1 = rl ? ((TAIL_SZ == 16 && NI_cnt == 2)
                                     ? (reinterpret_cast<const float*>(raw + (sQDS - sBase)) + w * (128 * 12))[(4 * i + 2 * hf + 1) * 128 + Tt]
                                     : dp_arr[4 * i + 2 * hf + 1])
                              : 0.f;
          asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr0), "f"(x0 + d0) : "memory");
          asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr1), "f"(x1 + d1) : "memory");
        }
      }
      if (w == 0 && NI_cnt < 8) {
        // Zero unused rows NI_cnt*8..63 so sDB stays spotless!
        for (int q0 = NI_cnt * 8 + 2 * t4; q0 < 64; q0 += 8) {
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int k = 16 * wi + g8 + 8 * hf;
            const int half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
            const uint32_t addr0 = db_base + half * (64 * 128) + q0 * 128 + ((ck ^ (q0 & 7)) << 4) + kl;
            const uint32_t addr1 = db_base + half * (64 * 128) + (q0 + 1) * 128 + ((ck ^ ((q0 + 1) & 7)) << 4) + kl;
            asm volatile("st.shared.f32 [%0], 0.0;\n" :: "r"(addr0) : "memory");
            asm volatile("st.shared.f32 [%0], 0.0;\n" :: "r"(addr1) : "memory");
          }
        }
      }
      if (w < 3) {
        named_sync(1 + w, 128);
        if (Tt == 0) arrive(dbst(db_slot, w));
      } else {
        fence_proxy_async();
        named_sync(4, 128);
        if (Tt == 0) {
          if (s >= 1) {
            // Drain previous iteration's TMA reduce_add_3d (s-1) and release its buffer for s+1!
            bulk_wait_read<0>();
            arrive(dbe((s - 1) & 1));
          }
          reduce_add_3d(&tma_db, db_base, kt * BK, s * BQ, h);
          if (two_k) reduce_add_3d(&tma_db, db_base + 64 * 128, kt * BK + 32, s * BQ, h);
          bulk_commit();
        }
      }
    };

    if constexpr (HAS_QT && TAIL_SZ <= 16) {
      if (is_qtail) {
        constexpr int NT = TAIL_SZ;
        constexpr int NE = NT / 2;
        constexpr int NI = NT / 8;
        constexpr int NI2 = (NT + 15) / 16;
        float st_[NE];
        uint32_t pa[4] = {0u, 0u, 0u, 0u};
        if (rl) {
          float* qds_w = reinterpret_cast<float*>(raw + (sQDS - sBase)) + w * (128 * 12);
          load_bias_tile_transposed_f32<NI2, NT>(bt, tq, tch, st_);
          wg_fence();
          if constexpr (NT == 8) {
            mma_ss_n8<0, 0>(st_, desc_k64(sk), desc_k64(sq), 1u);
            mma_ss_n8<0, 0>(st_, desc_k64(sk + 32), desc_k64(sq + 32), 1u);
          } else {
            mma_ss_n16<0, 0>(st_, desc_k64(sk), desc_k64(sq), 1u);
            mma_ss_n16<0, 0>(st_, desc_k64(sk + 32), desc_k64(sq + 32), 1u);
          }
          wg_commit(); wg_wait<0>();
          fence_regs(st_);
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = (c0 < q_valid) ? lds64f(sl + c0 * 4) : make_float2(0.f, 0.f);
            const bool b0 = (c0 < q_valid) && (!has_dead || mask_bit(s_m, s * BQ + c0)) && isfin_fast(ls.x);
            const bool b1 = (c0 + 1 < q_valid) && (!has_dead || mask_bit(s_m, s * BQ + c0 + 1)) && isfin_fast(ls.y);
            const float p0 = (k_ok0 && b0) ? ex2f(fmaf(st_[4 * i + 0], scl, -ls.x)) : 0.f;
            const float p1 = (k_ok0 && b1) ? ex2f(fmaf(st_[4 * i + 1], scl, -ls.y)) : 0.f;
            const float p2 = (k_ok1 && b0) ? ex2f(fmaf(st_[4 * i + 2], scl, -ls.x)) : 0.f;
            const float p3 = (k_ok1 && b1) ? ex2f(fmaf(st_[4 * i + 3], scl, -ls.y)) : 0.f;
            pa[2 * i + 0] = pack2(p0, p1);
            pa[2 * i + 1] = pack2(p2, p3);
          }
          if constexpr (NT == 16) {
            // Spill-free SMEM handoff of pa[0..3] at slots 8..11 (disjoint from dS slots 0..7!).
#pragma unroll
            for (int i = 0; i < 4; ++i) reinterpret_cast<uint32_t*>(qds_w)[(8 + i) * 128 + Tt] = pa[i];
          }
          wg_fence();
          mma_rs_n32<1>(dv, pa, desc_mn64(sd, QT * 2), 1u);
          wg_commit();
          wg_fence();
          if constexpr (NT == 8) {
            mma_ss_n8<0, 0>(st_, desc_k64(sv), desc_k64(sd), 0u);
            mma_ss_n8<0, 0>(st_, desc_k64(sv + 32), desc_k64(sd + 32), 1u);
          } else {
            mma_ss_n16<0, 0>(st_, desc_k64(sv), desc_k64(sd), 0u);
            mma_ss_n16<0, 0>(st_, desc_k64(sv + 32), desc_k64(sd + 32), 1u);
          }
          wg_commit(); wg_wait<0>();
          fence_regs(dv); fence_regs(st_);
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 dl = (c0 < q_valid) ? lds64f(sl + BQ * 4 + c0 * 4) : make_float2(0.f, 0.f);
            const bool b0 = (c0 < q_valid) && (!has_dead || mask_bit(s_m, s * BQ + c0)) && isfin_fast(dl.x);
            const bool b1 = (c0 + 1 < q_valid) && (!has_dead || mask_bit(s_m, s * BQ + c0 + 1)) && isfin_fast(dl.y);
            const float2 p01 = bf2f((NT == 16) ? reinterpret_cast<const uint32_t*>(qds_w)[(8 + 2 * i + 0) * 128 + Tt] : pa[2 * i + 0]);
            const float2 p23 = bf2f((NT == 16) ? reinterpret_cast<const uint32_t*>(qds_w)[(8 + 2 * i + 1) * 128 + Tt] : pa[2 * i + 1]);
            const float d0 = (k_ok0 && b0) ? (p01.x * (st_[4 * i + 0] - dl.x)) : 0.f;
            const float d1 = (k_ok0 && b1) ? (p01.y * (st_[4 * i + 1] - dl.y)) : 0.f;
            const float d2 = (k_ok1 && b0) ? (p23.x * (st_[4 * i + 2] - dl.x)) : 0.f;
            const float d3 = (k_ok1 && b1) ? (p23.y * (st_[4 * i + 3] - dl.y)) : 0.f;
            if constexpr (NT == 16) {
              qds_w[(4 * i + 0) * 128 + Tt] = d0;
              qds_w[(4 * i + 1) * 128 + Tt] = d1;
              qds_w[(4 * i + 2) * 128 + Tt] = d2;
              qds_w[(4 * i + 3) * 128 + Tt] = d3;
            } else {
              st_[4 * i + 0] = d0; st_[4 * i + 1] = d1; st_[4 * i + 2] = d2; st_[4 * i + 3] = d3;
            }
            pa[2 * i + 0] = pack2(d0 * scale, d1 * scale);
            pa[2 * i + 1] = pack2(d2 * scale, d3 * scale);
          }
          wg_fence();
          mma_rs_n32<1>(dk, pa, desc_mn64(sq, QT * 2), 1u);
          wg_commit(); wg_wait<0>();
          fence_regs(dk);
        }
        db_daisy_impl(std::integral_constant<int, NI>{}, st_);
        named_sync(1 + w, 128);
        if (Tt == 0) arrive(bse(st));
        if (!bias_tma_ok && s + 1 < qs_total) {
          __syncthreads();
          issue_s(s + 1, nst);
        }
        st = nst; if (st == 0) ph ^= 1;
        continue;
      }
    }

    // Full 64x64 Q-tile (split S -> pa -> dV -> dP -> sa_ -> dK for <= 128 regs/thr!)
    float dp_save[32];
    if (rl) {
      float st_[32];
      load_bias_tile_transposed_f32<4, 64>(bt, tq, tch, st_);
      wg_fence();
      mma_ss_n64<0, 0>(st_, desc_k64(sk), desc_k64(sq), 1u);
      mma_ss_n64<0, 0>(st_, desc_k64(sk + 32), desc_k64(sq + 32), 1u);
      wg_commit(); wg_wait<0>();
      fence_regs(st_);
      uint32_t pa[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = 8 * i + 2 * t4;
        const float2 ls = (c0 < q_valid) ? lds64f(sl + c0 * 4) : make_float2(0.f, 0.f);
        const bool b0 = (c0 < q_valid) && (!has_dead || mask_bit(s_m, s * BQ + c0)) && isfin_fast(ls.x);
        const bool b1 = (c0 + 1 < q_valid) && (!has_dead || mask_bit(s_m, s * BQ + c0 + 1)) && isfin_fast(ls.y);
        const float p0 = (k_ok0 && b0) ? ex2f(fmaf(st_[4 * i + 0], scl, -ls.x)) : 0.f;
        const float p1 = (k_ok0 && b1) ? ex2f(fmaf(st_[4 * i + 1], scl, -ls.y)) : 0.f;
        const float p2 = (k_ok1 && b0) ? ex2f(fmaf(st_[4 * i + 2], scl, -ls.x)) : 0.f;
        const float p3 = (k_ok1 && b1) ? ex2f(fmaf(st_[4 * i + 3], scl, -ls.y)) : 0.f;
        pa[2 * i + 0] = pack2(p0, p1);
        pa[2 * i + 1] = pack2(p2, p3);
      }
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t a[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
        mma_rs_n32<1>(dv, a, desc_mn64(sd + kk * 1024, QT * 2), 1u);
      }
      wg_commit();
      // Compute dP = V @ dO^T in parallel with dV!
      wg_fence();
      mma_ss_n64<0, 0>(dp_save, desc_k64(sv), desc_k64(sd), 0u);
      mma_ss_n64<0, 0>(dp_save, desc_k64(sv + 32), desc_k64(sd + 32), 1u);
      wg_commit(); wg_wait<0>();
      fence_regs(dv); fence_regs(dp_save);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = 8 * i + 2 * t4;
        const float2 dl = (c0 < q_valid) ? lds64f(sl + BQ * 4 + c0 * 4) : make_float2(0.f, 0.f);
        const bool b0 = (c0 < q_valid) && (!has_dead || mask_bit(s_m, s * BQ + c0)) && isfin_fast(dl.x);
        const bool b1 = (c0 + 1 < q_valid) && (!has_dead || mask_bit(s_m, s * BQ + c0 + 1)) && isfin_fast(dl.y);
        const float2 p01 = bf2f(pa[2 * i + 0]);
        const float2 p23 = bf2f(pa[2 * i + 1]);
        const float d0 = (k_ok0 && b0) ? (p01.x * (dp_save[4 * i + 0] - dl.x)) : 0.f;
        const float d1 = (k_ok0 && b1) ? (p01.y * (dp_save[4 * i + 1] - dl.y)) : 0.f;
        const float d2 = (k_ok1 && b0) ? (p23.x * (dp_save[4 * i + 2] - dl.x)) : 0.f;
        const float d3 = (k_ok1 && b1) ? (p23.y * (dp_save[4 * i + 3] - dl.y)) : 0.f;
        dp_save[4 * i + 0] = d0; dp_save[4 * i + 1] = d1;
        dp_save[4 * i + 2] = d2; dp_save[4 * i + 3] = d3;
        pa[2 * i + 0] = pack2(d0 * scale, d1 * scale);
        pa[2 * i + 1] = pack2(d2 * scale, d3 * scale);
      }
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t a[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
        mma_rs_n32<1>(dk, a, desc_mn64(sq + kk * 1024, QT * 2), 1u);
      }
      wg_commit(); wg_wait<0>();
      fence_regs(dk);
    }
    db_daisy_impl(std::integral_constant<int, 8>{}, dp_save);
    named_sync(1 + w, 128);
    if (Tt == 0) arrive(bse(st));
    if (!bias_tma_ok && s + 1 < qs_total) {
      __syncthreads();
      issue_s(s + 1, nst);
    }
    st = nst; if (st == 0) ph ^= 1;
  }

  // Write dK, dV for [kt*64 .. kt*64+63] DIRECTLY (ZERO atomics!)
  if (live) {
    const int k0 = kt * BK + 16 * wi + g8;
    const long rbase = static_cast<long>(n) * L + k0;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (k0 + 8 * hf >= L) continue;
      uint32_t ink[4], inv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ink[i] = rl ? pack2(dk[4 * i + 2 * hf], dk[4 * i + 2 * hf + 1]) : 0u;
        inv[i] = rl ? pack2(dv[4 * i + 2 * hf], dv[4 * i + 2 * hf + 1]) : 0u;
      }
      const long off = (rbase + 8 * hf) * C + h * D + 8 * t4;
      *reinterpret_cast<uint4*>(DK_RAW + off) = quad_transpose_m(ink, lane);
      *reinterpret_cast<uint4*>(DV_RAW + off) = quad_transpose_m(inv, lane);
    }
  }
  if (w == 3 && Tt == 0) bulk_wait<0>();

  // ---- FOLDED K_TAIL + CORNER (kt == kt_used - 1, rem_k = 1..16 keys -> kills ktail!) ----
  if constexpr (HAS_KT) {
    if (kt == kt_used - 1) {
      __syncthreads();
      // Reuse sDB (32 KiB) as sDB_tail[rem_k][512] FP32 (max 16 * 512 * 4 = 32 KiB!).
      // 32-query warp-parallel K_tail in sQD (64 KiB free!) — 16 warps (w*4+wi)!
      // Each warp gets: sQw_t[32][32] bf16 (2 KiB) + sDw_t[32][32] bf16 (2 KiB) = 4 KiB * 16 = 64 KiB!
      // Plus sKV (32 KiB) holds 16 * (sKw[32] + sVw[32] + sPw[32] + sDSw[32]) floats (8 KiB total)!
      // Caller gates HAS_KT on L <= 512 so kDkvtStride=512 is both exact and power-of-two.
      constexpr int kDkvtStride = 512;
      float* sDBt = reinterpret_cast<float*>(raw + (sDB - sBase));
      for (int idx = tid; idx < rem_k * kDkvtStride; idx += THREADS) {
        if ((idx & (kDkvtStride - 1)) < L) sDBt[idx] = 0.f;
      }
      __syncthreads();
      const int gwid = tid >> 5;
      bf* sQw_t = reinterpret_cast<bf*>(raw + (sQD - sBase)) + gwid * (32 * 32);
      bf* sDw_t = reinterpret_cast<bf*>(raw + (sQD - sBase)) + 16 * (32 * 32) + gwid * (32 * 32);
      float* sAux = reinterpret_cast<float*>(raw + (sKV - sBase)) + gwid * 128;
      float* sKw_t = sAux;          // 32 floats
      float* sVw_t = sAux + 32;     // 32 floats
      float* sPw_t = sAux + 64;     // 32 floats
      float* sDSw_t = sAux + 96;    // 32 floats
      for (int kl = wi; kl < rem_k; kl += 4) {
        const int ka = kt_used * BK + kl;
        if (ka >= L || !live) continue;
        const bool k_ok = rl && (!has_dead || mask_bit(s_m, ka));
        const long krow = static_cast<long>(n) * L + ka;
        if (!k_ok) {
          DK_RAW[krow * C + h * D + lane] = __float2bfloat16_rn(0.f);
          DV_RAW[krow * C + h * D + lane] = __float2bfloat16_rn(0.f);
          continue;
        }
        sKw_t[lane] = __bfloat162float(__ldg(K_RAW + krow * C + h * D + lane));
        sVw_t[lane] = __bfloat162float(__ldg(V_RAW + krow * C + h * D + lane));
        __syncwarp();
        float dk_v = 0.f, dv_v = 0.f;
        const bf* qh_p = Q_RAW + static_cast<long>(n) * L * C + h * D;
        const bf* dh_p = DO_RAW + static_cast<long>(n) * L * C + h * D;
        const float* ls_p = LSE + (static_cast<long>(n) * NH + h) * lse_ld;
        const float* dl_p = DELTA + (static_cast<long>(n) * NH + h) * lse_ld;
        const int qr_off = lane >> 2, qc_off = (lane & 3) * 8;
        for (int q0 = 0; q0 < L; q0 += 32) {
#pragma unroll
          for (int r8 = 0; r8 < 32; r8 += 8) {
            const int gq = q0 + r8 + qr_off;
            const bool ok_q = (gq < L) && (!has_dead || mask_bit(s_m, gq));
            const long roff = static_cast<long>(gq) * C + qc_off;
            *reinterpret_cast<uint4*>(sQw_t + (r8 + qr_off) * 32 + qc_off) =
                ok_q ? __ldg(reinterpret_cast<const uint4*>(qh_p + roff)) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sDw_t + (r8 + qr_off) * 32 + qc_off) =
                ok_q ? __ldg(reinterpret_cast<const uint4*>(dh_p + roff)) : make_uint4(0u, 0u, 0u, 0u);
          }
          __syncwarp();
          const int ql = q0 + lane;
          float p_ = 0.f, ds_ = 0.f;
          if (ql < L && (!has_dead || mask_bit(s_m, ql))) {
            const float ls_v = __ldg(ls_p + ql);
            const float dl_v = __ldg(dl_p + ql);
            if (isfin_fast(ls_v)) {
              float s_acc = 0.f, dp_acc = 0.f;
              const bf* qp = sQw_t + lane * 32;
              const bf* dp = sDw_t + lane * 32;
#pragma unroll 8
              for (int d = 0; d < D; ++d) {
                s_acc = fmaf(sKw_t[d], __bfloat162float(qp[d]), s_acc);
                dp_acc = fmaf(sVw_t[d], __bfloat162float(dp[d]), dp_acc);
              }
              const float b_v = __bfloat162float(__ldg(B_RAW + (static_cast<long>(h) * L + ql) * bias_ld + ka));
              p_ = ex2f(fmaf(s_acc + b_v, scl, -ls_v));
              ds_ = isfin_fast(dl_v) ? (p_ * (dp_acc - dl_v)) : 0.f;
              if (ds_ != 0.f) atomicAdd(&sDBt[kl * kDkvtStride + ql], ds_);
            }
          }
          sPw_t[lane] = p_;
          sDSw_t[lane] = ds_ * scale;
          __syncwarp();
#pragma unroll 8
          for (int r = 0; r < 32; ++r) {
            dv_v = fmaf(sPw_t[r], __bfloat162float(sDw_t[r * 32 + lane]), dv_v);
            dk_v = fmaf(sDSw_t[r], __bfloat162float(sQw_t[r * 32 + lane]), dk_v);
          }
          __syncwarp();
        }
        DK_RAW[krow * C + h * D + lane] = __float2bfloat16_rn(dk_v);
        DV_RAW[krow * C + h * D + lane] = __float2bfloat16_rn(dv_v);
      }
      __syncthreads();
      for (int idx = tid; idx < rem_k * L; idx += THREADS) {
        const int kl = idx / L, q = idx - kl * L;
        const float v = sDBt[kl * kDkvtStride + q];
        if (v != 0.f) red_add_f32(&DBIAS[(static_cast<long>(h) * L + q) * dbias_ld + kt_used * BK + kl], v);
      }
    }
  }
}

// ===========================================================================
// KERNEL 5: 2-CTA/SM W4-6 Template B1 (BM=128, 2 compute WGs, 97.5 KiB SMEM)
//   - Double-buffered dR[2][128,64] (32 KiB) & W_a[2][64,128] (32 KiB) + sX[128,128] (32 KiB)
//   - Plain store with dead-row-safe where(live_pair, vjp + dY + dz_in, 0) (zero seed/red_add!)
// ===========================================================================
namespace w8_b1 {
constexpr int BM = 128, THREADS = 256;
constexpr int XT = BM * C;     // 32 KiB
constexpr int RT = BM * 64;    // 16 KiB per stage (2 stages = 32 KiB)
constexpr int WT = 64 * C;     // 16 KiB per stage (2 stages = 32 KiB)
constexpr int SMEM = (XT + 2 * RT + 2 * WT) * 2 + (NH + 1) * C * 4 + 512;  // 100,864 B (98.5 KiB? Wait 96K+2.5K+0.5K=99K!)
static_assert(SMEM * 2 <= kMaxSmem, "w8_b1 2 CTAs/SM smem");
}  // namespace w8_b1

template <bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(w8_b1::THREADS, 2) w8_b1_bm128_kernel(
    int L, int bias_ld, int T, int nchunks, int ntiles, float eps, int tr,
    const __grid_constant__ CUtensorMap tma_d0,
    const __grid_constant__ CUtensorMap tma_d1,
    const __grid_constant__ CUtensorMap tma_d2,
    const __grid_constant__ CUtensorMap tma_d3,
    const __grid_constant__ CUtensorMap tma_x,
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_p,
    const bf* __restrict__ DY_RAW,
    const bf* __restrict__ DZ_IN_RAW,
    const float* __restrict__ DB,
    const float* __restrict__ WB,
    const float* __restrict__ LNW,
    const uint8_t* __restrict__ MASK) {
  using namespace w8_b1;
  const int t_idx = blockIdx.x;
  if (t_idx >= ntiles) return;

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  const uint32_t sX = sBase;                  // 32 KiB (reused as sOut at end!)
  const uint32_t sR = sX + XT * 2;            // 32 KiB (2 x 16 KiB)
  const uint32_t sW = sR + 2 * RT * 2;        // 32 KiB (2 x 16 KiB)
  const uint32_t sP = sW + 2 * WT * 2;        // 2.5 KiB (WB[4*128] + LNW[128])
  const uint32_t bar0 = sP + (NH + 1) * C * 4;
  float* prm = reinterpret_cast<float*>(raw + (sP - sBase));
  const uint32_t bx = bar0;
  auto brf = [&](int s) { return bar0 + 8u + 8u * s; };       // 1..2
  auto bwf = [&](int s) { return bar0 + 24u + 8u * s; };      // 3..4
  auto bre = [&](int s) { return bar0 + 40u + 8u * s; };      // 5..6
  auto bwe = [&](int s) { return bar0 + 56u + 8u * s; };      // 7..8

  const int tid = threadIdx.x, w = tid >> 7, Tt = tid & 127;
  const int wi = Tt >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int cpr = (L + 63) >> 6;

  for (int i = tid; i < (NH + 1) * C; i += THREADS)
    prm[i] = (i < NH * C) ? __ldg(WB + i) : __ldg(LNW + i - NH * C);
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    bar_init(bars + 0, 1);
    bar_init(bars + 1, 1); bar_init(bars + 2, 1);
    bar_init(bars + 3, 1); bar_init(bars + 4, 1);
    bar_init(bars + 5, 8); bar_init(bars + 6, 8);
    bar_init(bars + 7, 8); bar_init(bars + 8, 8);
    bar_init_fence();
  }
  __syncthreads();
  tc2::trunk::l2_pdl::pdl_wait();

  const CUtensorMap* dm[4] = {&tma_d0, &tma_d1, &tma_d2, &tma_d3};
  auto issue_rw = [&](int step) __attribute__((always_inline)) {
    if (tid == 0) {
      const int a = step >> 1, kh = step & 1, sl = step & 1, sp = (step >> 1) & 1;
      if (step >= 2) {
        wait(bre(sl), sp ^ 1);
        wait(bwe(sl), sp ^ 1);
      }
      expect_tx(brf(sl), RT * 2);
      expect_tx(bwf(sl), WT * 2);
      load_2d(&tma_w, sW + sl * WT * 2, bwf(sl), 0, a * C + kh * 64);
      load_2d(&tma_w, sW + sl * WT * 2 + 8192, bwf(sl), 64, a * C + kh * 64);
      for (int k = 0; k < 2; ++k) {
        const int cid = min(2 * t_idx + k, nchunks - 1);
        if (tr) {
          const int ik = cid / cpr, jk = (cid - ik * cpr) * 64;
          load_3d_ef(dm[a], sR + sl * RT * 2 + k * 64 * 128, brf(sl), kh * 64, jk, ik);
        } else {
          load_2d_ef(dm[a], sR + sl * RT * 2 + k * 64 * 128, brf(sl), kh * 64, cid * 64);
        }
      }
    }
  };
  if (tid == 0) {
    expect_tx(bx, XT * 2);
    for (int k = 0; k < 2; ++k) {
      const int cid = min(2 * t_idx + k, nchunks - 1);
      if (tr) {
        const int ik = cid / cpr, jk = (cid - ik * cpr) * 64;
        for (int kh = 0; kh < 2; ++kh)
          load_4d(&tma_x, sX + (kh * BM * 64 + k * 64 * 64) * 2, bx, kh * 64, jk, ik, 0);
      } else {
        for (int kh = 0; kh < 2; ++kh)
          load_2d(&tma_x, sX + (kh * BM * 64 + k * 64 * 64) * 2, bx, kh * 64, cid * 64);
      }
    }
  }
  issue_rw(0);
  issue_rw(1);

  const int cid_w = 2 * t_idx + w;
  const bool valid_w = (cid_w < nchunks);
  const int cid_c = valid_w ? cid_w : (nchunks - 1);
  const int r0_w = cid_c * 64;
  const int i0_c = tr ? (cid_c / cpr) : (r0_w / L);
  const int j0_c = tr ? ((cid_c - i0_c * cpr) * 64) : (r0_w - i0_c * L);
  const int split_c = tr ? 64 : (L - j0_c);
  auto coord_of = [&](int loc, int& ic, int& jc, bool& inb) {
    const bool wr_ = (loc >= split_c);
    ic = i0_c + (wr_ ? 1 : 0);
    jc = wr_ ? (loc - split_c) : (j0_c + loc);
    inb = tr ? (jc < L) : (r0_w + loc < T);
  };
  const int loc0 = 16 * wi + g8, loc1 = loc0 + 8;
  int ic0, jc0, ic1, jc1; bool inb0, inb1;
  coord_of(loc0, ic0, jc0, inb0);
  coord_of(loc1, ic1, jc1, inb1);
  const bool rl0 = valid_w && inb0 && ((MASK == nullptr) || (__ldg(MASK + ic0) != 0 && __ldg(MASK + jc0) != 0));
  const bool rl1 = valid_w && inb1 && ((MASK == nullptr) || (__ldg(MASK + ic1) != 0 && __ldg(MASK + jc1) != 0));

  float gy[64];
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    const int sl = step & 1, sp = (step >> 1) & 1;
    wait(brf(sl), sp);
    wait(bwf(sl), sp);
    const uint32_t dt = sR + sl * RT * 2 + 64 * w * 128;
    const uint32_t ws = sW + sl * WT * 2;
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      mma_ss_n128<0, 1>(gy, desc_k128(dt + kk * 32), desc_mn128(ws + 16 * kk * 128, 8192), (step || kk) ? 1u : 0u);
    wg_commit(); wg_wait<0>();
    fence_regs(gy);
    if (lane == 0) { arrive(bre(sl)); arrive(bwe(sl)); }
    if (step + 2 < 8) issue_rw(step + 2);
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const bool ok = hf ? rl1 : rl0;
    const int ic = hf ? ic1 : ic0, jc = hf ? jc1 : jc0;
    if (!ok) continue;
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      const float db_ = __ldg(DB + (static_cast<long>(h) * L + ic) * bias_ld + jc);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float2 wv = *reinterpret_cast<const float2*>(prm + h * C + 8 * i + 2 * t4);
        gy[4 * i + 2 * hf + 0] = fmaf(db_, wv.x, gy[4 * i + 2 * hf + 0]);
        gy[4 * i + 2 * hf + 1] = fmaf(db_, wv.y, gy[4 * i + 2 * hf + 1]);
      }
    }
  }

  wait(bx, 0);
  auto chunk = [&](int c16) __attribute__((always_inline)) { return sX + (c16 >> 3) * BM * 128 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4); };
  float sx[2] = {0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t x4[4];
    ldsm_x4(chunk(2 * kb + lcol8), x4);
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 v = bf2f(x4[e]); sx[e & 1] += v.x + v.y; }
  }
  const float mu[2] = {quad_sum(sx[0]) * (1.f / C), quad_sum(sx[1]) * (1.f / C)};
  float rs_[2], m1[2], m2[2];
  ln_bwd_stats_128(chunk, lcol8, t4, prm + NH * C, eps, mu, rs_, gy, m1, m2);

  const long prow0 = tr ? (static_cast<long>(jc0) * L + ic0) : static_cast<long>(r0_w + loc0);
  const long prow1 = tr ? (static_cast<long>(jc1) * L + ic1) : static_cast<long>(r0_w + loc1);
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t x4[4], o4[4];
    ldsm_x4(chunk(2 * kb + lcol8), x4);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = 2 * kb + (e >> 1), hf = e & 1;
      if (!(hf ? rl1 : rl0)) { o4[e] = 0u; continue; }
      const float2 v = bf2f(x4[e]);
      const float x0 = (v.x - mu[hf]) * rs_[hf], x1 = (v.y - mu[hf]) * rs_[hf];
      float o0 = rs_[hf] * (gy[4 * i + 2 * hf] - m1[hf] - x0 * m2[hf]);
      float o1 = rs_[hf] * (gy[4 * i + 2 * hf + 1] - m1[hf] - x1 * m2[hf]);
      const int c = 8 * i + 2 * t4;
      const long pr = hf ? prow1 : prow0;
      if constexpr (ADD_RES) {
        const float2 dyv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(DY_RAW + pr * C + c)));
        o0 = bf16_rn(bf16_rn(o0) + dyv.x);
        o1 = bf16_rn(bf16_rn(o1) + dyv.y);
      }
      if constexpr (ADD_DZ) {
        const float2 dzv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(DZ_IN_RAW + pr * C + c)));
        o0 = bf16_rn(bf16_rn(o0) + dzv.x);
        o1 = bf16_rn(bf16_rn(o1) + dzv.y);
      }
      o4[e] = pack2(o0, o1);
    }
    stsm_x4(chunk(2 * kb + lcol8), o4[0], o4[1], o4[2], o4[3]);
  }
  fence_proxy_async();
  named_sync(1 + w, 128);
  if (valid_w && Tt == 0) {
    for (int kh = 0; kh < 2; ++kh) {
      const uint32_t src = sX + kh * BM * 128 + 64 * w * 128;
      if (tr) store_4d(&tma_p, src, kh * 64, j0_c, i0_c, 0);
      else store_2d(&tma_p, src, kh * 64, r0_w);
    }
    bulk_commit();
    bulk_wait_read<0>();
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// ===========================================================================
// V2-1: ROW-RESIDENT FUSED F1+F2+F3 (L in [128, 208], 384 thr, 222 KiB SMEM)
//   - Eliminates ALL Q/K/V/G/O HBM roundtrips on rec0 (104 MB -> 19.2 MB!)
//   - Eliminates Q/K/V/G readback on rec1 (writes Q/K/V/G/O/LSE/Y L2-hot!)
//   - Supports native unaligned L (e.g. L=195 via bias_ld=200, lse_ld=196)
//   - Uses m16n8k16 Tensor Core fringe for rem=1..16 (zero 4th wave cliff!)
// ===========================================================================
namespace w8_rrf {
constexpr int ROWS_MAX = 208;
constexpr int Y_HALF = ROWS_MAX * 64 * 2;     // 26 KiB
constexpr int Y_BYTES = 2 * Y_HALF;           // 52 KiB
constexpr int KV_HEAD = ROWS_MAX * D * 2;     // 13 KiB
constexpr int K_BYTES = NH * KV_HEAD;         // 52 KiB
constexpr int V_BYTES = NH * KV_HEAD;         // 52 KiB
constexpr int W_BYTES = 16384;                // 16 KiB
constexpr int O_BYTES = 16384;                // 16 KiB
constexpr int B_TILE = 64 * 64 * 2;           // 8 KiB
constexpr int B_BYTES = 2 * 2 * B_TILE;       // 32 KiB
constexpr int CTRL_BYTES = 2048;              // 2 KiB
constexpr int SMEM = Y_BYTES + K_BYTES + V_BYTES + W_BYTES + O_BYTES + B_BYTES + CTRL_BYTES;
static_assert(SMEM == 227328 && SMEM <= kMaxSmem, "w8_rrf smem");
static_assert((Y_HALF % 1024) == 0 && (KV_HEAD % 1024) == 0, "w8_rrf align");
constexpr int THREADS = 384;
}  // namespace w8_rrf

template <int TAIL_N>
__global__ void __launch_bounds__(w8_rrf::THREADS, 1) w8_fwd_rrf_kernel(
    int L, int bias_ld, int lse_ld, int tr, int add_res, float eps, float inv_scale, float scl,
    float eps_next, int bias_out_tr,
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
    float* __restrict__ LSE_SAVE) {
  using namespace w8_rrf;
  static_assert(TAIL_N == 0 || TAIL_N == 8 || TAIL_N == 16 || TAIL_N == 64, "TAIL_N");
  extern __shared__ __align__(1024) unsigned char raw[];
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
    uint32_t hd = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 32 + tid;
      const bool in_b = (idx < L);
      const bool ok = in_b && (MASK == nullptr || __ldg(MASK + idx) != 0);
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
      const uint32_t v = __ballot_sync(0xFFFFFFFFu, in_b);
      if (m != v) hd = 1u;
      if (tid == 0) s_mask[i] = m;
    }
    if (tid == 0) s_mask[8] = hd;
  }
  if (tid == 0) {
    bar_init(bars + 0, 1); bar_init(bars + 1, 1);
    bar_init(bars + 2, 1); bar_init(bars + 3, 1);
    bar_init(bars + 4, 8); bar_init(bars + 5, 8);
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
  const bool has_dead = (s_mask[8] != 0u);
  const bool mi_ok = (((s_mask[i_row >> 5] >> (i_row & 31)) & 1u) != 0u);
  const bool save_qkvg = (Q_SAVE != nullptr);
  const bool save_ol = (O_SAVE != nullptr);
  const bool has_drop = (KEEP_U8 != nullptr);
  const bool emit_bias = (BIAS_OUT != nullptr);
  const bool bias_tma_ok = ((bias_ld & 7) == 0);
  const float inv_kr = has_drop ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  const int w = (wg > 0) ? (wg - 1) : 0;
  const int Tt = tid - 128 * wg, wi = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;

  auto load_w128 = [&](const CUtensorMap* wm, uint32_t dst_base, uint32_t bar) __attribute__((always_inline)) {
    for (int oh = 0; oh < 2; ++oh)
      for (int kh = 0; kh < 2; ++kh)
        load_2d(wm, dst_base + static_cast<uint32_t>((oh * 2 + kh) * 8192), bar, kh * 64, oh * 64);
  };

  if (wg == 0) reg_dealloc<40>();
  else reg_alloc<232>();

  if (wg == 0 && tid == 0) {
    prefetch_map(&xmap); prefetch_map(&ymap);
    prefetch_map(&wq_map); prefetch_map(&wk_map); prefetch_map(&wv_map);
    prefetch_map(&wg_map); prefetch_map(&wo_map);
    if (bias_tma_ok) prefetch_map(&bmap);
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
      for (int idx = Tt; idx < nr * 16; idx += 128) {
        const int rloc = idx >> 4, c16 = idx & 15;
        const int j = 192 + rloc;
        const long xrow = tr ? (static_cast<long>(j) * L + i_row) : (static_cast<long>(i_row) * L + j);
        const bool rl = mi_ok && (!has_dead || (((s_mask[j >> 5] >> (j & 31)) & 1u) != 0u));
        cp_async16(sw128_off(sYh(c16 >> 3), j, c16 & 7), X_RAW + xrow * C + c16 * 8, rl);
      }
      cp_async_commit();
      cp_async_wait<0>();
    }
    if (has_fringe_q) named_sync(1, 256);
    wait(bar_z, 0);
    for (int qt = w; qt < qt_full; qt += 2) {
      const int j0 = qt * 64;
      const int ja = j0 + 16 * wi + g8, jb = ja + 8;
      const bool l0 = mi_ok && (ja < L) && (!has_dead || (((s_mask[ja >> 5] >> (ja & 31)) & 1u) != 0u));
      const bool l1 = mi_ok && (jb < L) && (!has_dead || (((s_mask[jb >> 5] >> (jb & 31)) & 1u) != 0u));
      uint32_t xa[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        ldsm_x4(sw128_off(sYh(kb >> 2), j0 + lrow, (2 * kb + lcol8) & 7), xa[kb]);
      float mu0, r0, mu1, r1;
      ln_fwd_moments_128(xa, eps, mu0, r0, mu1, r1);
#pragma unroll
      for (int grp = 0; grp < 8; ++grp) {
        uint32_t ya[4];
#pragma unroll
        for (int row_sel = 0; row_sel < 2; ++row_sel) {
          const int ch = 16 * grp + 8 * row_sel + 2 * t4;
          const float2 gv = *reinterpret_cast<const float2*>(s_lnw + ch);
          const float2 bv = __ldg(reinterpret_cast<const float2*>(LNB + ch));
          const float2 x_lo = bf2f(xa[grp][2 * row_sel]);
          const float2 x_hi = bf2f(xa[grp][2 * row_sel + 1]);
          ya[2 * row_sel + 0] = l0 ? pack2(fmaf((x_lo.x - mu0) * r0, gv.x, bv.x),
                                           fmaf((x_lo.y - mu0) * r0, gv.y, bv.y)) : 0u;
          ya[2 * row_sel + 1] = l1 ? pack2(fmaf((x_hi.x - mu1) * r1, gv.x, bv.x),
                                           fmaf((x_hi.y - mu1) * r1, gv.y, bv.y)) : 0u;
        }
        stsm_x4(sw128_off(sYh(grp >> 2), j0 + lrow, (2 * grp + lcol8) & 7), ya[0], ya[1], ya[2], ya[3]);
      }
    }
    if (has_fringe_q && w == 1) {
      const int nr = L - 192;
      for (int rloc = wi; rloc < nr; rloc += 4) {
        const int j = 192 + rloc;
        const bool rl = mi_ok && (!has_dead || (((s_mask[j >> 5] >> (j & 31)) & 1u) != 0u));
        const int col = lane * 4;
        const uint32_t addr = sw128_off(sYh(col >> 6), j, (col & 63) >> 3) + ((col & 7) * 2);
        const uint32_t u0 = rl ? *reinterpret_cast<const uint32_t*>(raw + (addr - sBase)) : 0u;
        const uint32_t u1 = rl ? *reinterpret_cast<const uint32_t*>(raw + (addr + 4 - sBase)) : 0u;
        const float2 a0 = bf2f(u0), a1 = bf2f(u1);
        const float mu = warp_sum((a0.x + a0.y) + (a1.x + a1.y)) * (1.f / C);
        const float v = warp_sum((a0.x - mu) * (a0.x - mu) + (a0.y - mu) * (a0.y - mu) +
                                 (a1.x - mu) * (a1.x - mu) + (a1.y - mu) * (a1.y - mu));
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
        wg_commit(); wg_wait<0>();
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
      const int j0 = 192, h = wi, oh = h >> 1, hcol = (h & 1) * 32;
      uint32_t ya[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int k0 = 16 * kb + 2 * t4;
        auto lu32 = [&](int r, int k) -> uint32_t {
          if (r >= L) return 0u;
          const uint32_t addr = sw128_off(sYh(k >> 6), r, (k & 63) >> 3) + ((k & 7) * 2);
          return *reinterpret_cast<const uint32_t*>(raw + (addr - sBase));
        };
        ya[kb][0] = lu32(j0 + g8, k0); ya[kb][1] = lu32(j0 + g8 + 8, k0);
        ya[kb][2] = lu32(j0 + g8, k0 + 8); ya[kb][3] = lu32(j0 + g8 + 8, k0 + 8);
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

  int wph = 1, bst = 0, bph = 0;
  for (int qt = 0; qt < qt_full; ++qt) {
    const int j0 = qt * 64;
    if (wg == 0 && tid == 0) {
      expect_tx(bar_w, 32768u);
      load_w128(&wq_map, sW, bar_w);
    }
    if (wg > 0) wait(bar_w, wph);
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
      wg_commit(); wg_wait<0>();
      fence_regs(qacc);
      const int ja = j0 + 16 * wi + g8, jb = ja + 8;
      const bool v0 = (ja < L), v1 = (jb < L);
#pragma unroll
      for (int hl = 0; hl < 2; ++hl) {
        const int b = hl * 16;
        qa[hl][0][0] = pack2(qacc[b + 0], qacc[b + 1]); qa[hl][0][1] = pack2(qacc[b + 2], qacc[b + 3]);
        qa[hl][0][2] = pack2(qacc[b + 4], qacc[b + 5]); qa[hl][0][3] = pack2(qacc[b + 6], qacc[b + 7]);
        qa[hl][1][0] = pack2(qacc[b + 8], qacc[b + 9]); qa[hl][1][1] = pack2(qacc[b + 10], qacc[b + 11]);
        qa[hl][1][2] = pack2(qacc[b + 12], qacc[b + 13]); qa[hl][1][3] = pack2(qacc[b + 14], qacc[b + 15]);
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
    __syncthreads();

    if (wg == 0 && tid == 0) {
      expect_tx(bar_w, 32768u);
      load_w128(&wg_map, sW, bar_w);
      if (bias_tma_ok) {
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
    }

    float o_all[2][16];
    if (wg > 0) {
      const int ja = j0 + 16 * wi + g8, jb = ja + 8;
      const bool v0 = mi_ok && (ja < L) && (!has_dead || (((s_mask[ja >> 5] >> (ja & 31)) & 1u) != 0u));
      const bool v1 = mi_ok && (jb < L) && (!has_dead || (((s_mask[jb >> 5] >> (jb & 31)) & 1u) != 0u));
      for (int hl = 0; hl < 2; ++hl) {
        const int h = w * 2 + hl;
        const uint32_t kh_base = sKh(h), vh_base = sVh(h);
        float (&o)[16] = o_all[hl];
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = 0.f;
        float m0_r = -INFINITY, m1_r = -INFINITY, l0_r = 0.f, l1_r = 0.f;
        float s[32];
        uint32_t p[16];

        auto read_bias_slot = [&](int kt, float* dst, int n_i2) __attribute__((always_inline)) {
          if (bias_tma_ok) {
            wait(bar_bf(bst), bph);
            const uint32_t bt = sBs(bst, w);
            for (int i2 = 0; i2 < n_i2; ++i2) {
              uint32_t r4[4];
              ldsm_x4(sw128_off(bt, lrow, (2 * i2 + lcol8) & 7), r4);
              const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
              dst[8 * i2 + 0] = a0.x; dst[8 * i2 + 1] = a0.y; dst[8 * i2 + 2] = a1.x; dst[8 * i2 + 3] = a1.y;
              if (n_i2 > 1 || TAIL_N > 8 || n_i2 == 4) {
                dst[8 * i2 + 4] = a2.x; dst[8 * i2 + 5] = a2.y; dst[8 * i2 + 6] = a3.x; dst[8 * i2 + 7] = a3.y;
              }
            }
            fence_regs(s);
            __syncwarp();
            if (lane == 0) arrive(bar_be(bst));
            if (++bst == 2) { bst = 0; bph ^= 1; }
          } else {
            const bf* bh = BIAS_RAW + static_cast<long>(h) * L * bias_ld;
            const int r0 = j0 + 16 * wi + g8, r1 = r0 + 8;
            const int ni = (n_i2 == 4) ? 8 : (TAIL_N / 8);
            for (int i = 0; i < ni; ++i) {
              const int kc = kt * 64 + 8 * i + 2 * t4;
              dst[4 * i + 0] = (r0 < L && kc < L) ? __bfloat162float(__ldg(bh + static_cast<long>(r0) * bias_ld + kc)) : -INFINITY;
              dst[4 * i + 1] = (r0 < L && kc + 1 < L) ? __bfloat162float(__ldg(bh + static_cast<long>(r0) * bias_ld + kc + 1)) : -INFINITY;
              dst[4 * i + 2] = (r1 < L && kc < L) ? __bfloat162float(__ldg(bh + static_cast<long>(r1) * bias_ld + kc)) : -INFINITY;
              dst[4 * i + 3] = (r1 < L && kc + 1 < L) ? __bfloat162float(__ldg(bh + static_cast<long>(r1) * bias_ld + kc + 1)) : -INFINITY;
            }
          }
        };

        auto load_bias_g = [&](int kt) __attribute__((always_inline)) {
          read_bias_slot(kt, s, 4);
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
        auto softmax_full = [&](int kt, bool wait_pv) __attribute__((always_inline)) {
          if (__builtin_expect(has_dead, 0)) {
            const uint32_t km0 = s_mask[2 * kt], km1 = s_mask[2 * kt + 1];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int c0 = 8 * i + 2 * t4;
              const uint32_t mw = (c0 < 32) ? km0 : km1;
              if (((mw >> (c0 & 31)) & 1u) == 0u) { s[4 * i + 0] = -INFINITY; s[4 * i + 2] = -INFINITY; }
              if (((mw >> ((c0 + 1) & 31)) & 1u) == 0u) { s[4 * i + 1] = -INFINITY; s[4 * i + 3] = -INFINITY; }
            }
          }
          float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            mx0 = fmaxf(mx0, fmaxf(s[4 * i + 0], s[4 * i + 1]));
            mx1 = fmaxf(mx1, fmaxf(s[4 * i + 2], s[4 * i + 3]));
          }
          mx0 = quad_max(mx0) * scl; mx1 = quad_max(mx1) * scl;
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
            sum0 += p0 + p1; sum1 += p2 + p3;
          }
          sum0 = quad_sum(sum0); sum1 = quad_sum(sum1);
          if (wait_pv) { wg_wait<0>(); fence_regs(o); }
          if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              o[4 * i + 0] *= f0; o[4 * i + 1] *= f0; o[4 * i + 2] *= f1; o[4 * i + 3] *= f1;
            }
            l0_r = l0_r * f0 + sum0; l1_r = l1_r * f1 + sum1; m0_r = n0; m1_r = n1;
          } else {
            l0_r += sum0; l1_r += sum1;
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            p[2 * i + 0] = pack2(s[4 * i + 0], s[4 * i + 1]);
            p[2 * i + 1] = pack2(s[4 * i + 2], s[4 * i + 3]);
          }
        };

        if (nk_full > 0) {
          load_bias_g(0); wg_wait<0>(); fence_regs(s); softmax_full(0, false);
          for (int kt = 1; kt < nk_full; ++kt) {
            load_bias_g(kt); pv_full(kt - 1); wg_wait<1>(); fence_regs(s); softmax_full(kt, true);
          }
        }
        if constexpr (TAIL_N > 0) {
          constexpr int NI2 = (TAIL_N + 15) / 16;
          float st[TAIL_N / 2];
          if (bias_tma_ok) {
            wait(bar_bf(bst), bph);
            const uint32_t bt = sBs(bst, w);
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
            fence_regs(st); __syncwarp();
            if (lane == 0) arrive(bar_be(bst));
            if (++bst == 2) { bst = 0; bph ^= 1; }
          } else {
            const bf* bh = BIAS_RAW + static_cast<long>(h) * L * bias_ld;
            const int r0 = j0 + 16 * wi + g8, r1 = r0 + 8;
#pragma unroll
            for (int i = 0; i < TAIL_N / 8; ++i) {
              const int kc = nk_full * 64 + 8 * i + 2 * t4;
              st[4 * i + 0] = (r0 < L && kc < L) ? __bfloat162float(__ldg(bh + static_cast<long>(r0) * bias_ld + kc)) : -INFINITY;
              st[4 * i + 1] = (r0 < L && kc + 1 < L) ? __bfloat162float(__ldg(bh + static_cast<long>(r0) * bias_ld + kc + 1)) : -INFINITY;
              st[4 * i + 2] = (r1 < L && kc < L) ? __bfloat162float(__ldg(bh + static_cast<long>(r1) * bias_ld + kc)) : -INFINITY;
              st[4 * i + 3] = (r1 < L && kc + 1 < L) ? __bfloat162float(__ldg(bh + static_cast<long>(r1) * bias_ld + kc + 1)) : -INFINITY;
            }
          }
          wg_fence();
          const uint32_t ka = kh_base + static_cast<uint32_t>(nk_full * 4096);
          if constexpr (TAIL_N == 8) {
            float t4d[4] = {st[0], st[1], st[2], st[3]};
            mma_rs_n8<0>(t4d, qa[hl][0], desc_k64(ka), 1u);
            mma_rs_n8<0>(t4d, qa[hl][1], desc_k64(ka + 32), 1u);
            wg_commit(); for (int i = 0; i < 4; ++i) st[i] = t4d[i];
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
          if (nk_full > 0) { pv_full(nk_full - 1); wg_wait<1>(); } else { wg_wait<0>(); }
          fence_regs(st);
          float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
          for (int i = 0; i < TAIL_N / 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const bool k0 = (c0 < tail_k) && (!has_dead || mask_bit(s_mask, nk_full * 64 + c0));
            const bool k1 = (c0 + 1 < tail_k) && (!has_dead || mask_bit(s_mask, nk_full * 64 + c0 + 1));
            if (k0) { mx0 = fmaxf(mx0, st[4 * i + 0]); mx1 = fmaxf(mx1, st[4 * i + 2]); }
            if (k1) { mx0 = fmaxf(mx0, st[4 * i + 1]); mx1 = fmaxf(mx1, st[4 * i + 3]); }
          }
          mx0 = quad_max(mx0) * scl; mx1 = quad_max(mx1) * scl;
          const bool u0 = mx0 > m0_r + kTau, u1 = mx1 > m1_r + kTau;
          const float n0 = u0 ? mx0 : m0_r, n1 = u1 ? mx1 : m1_r;
          const float f0 = u0 ? ex2f(m0_r - n0) : 1.f, f1 = u1 ? ex2f(m1_r - n1) : 1.f;
          const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
          float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
          for (int i = 0; i < TAIL_N / 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const bool k0 = (c0 < tail_k) && (!has_dead || mask_bit(s_mask, nk_full * 64 + c0));
            const bool k1 = (c0 + 1 < tail_k) && (!has_dead || mask_bit(s_mask, nk_full * 64 + c0 + 1));
            const float p0 = k0 ? ex2f(fmaf(st[4 * i + 0], scl, nm0)) : 0.f;
            const float p1 = k1 ? ex2f(fmaf(st[4 * i + 1], scl, nm0)) : 0.f;
            const float p2 = k0 ? ex2f(fmaf(st[4 * i + 2], scl, nm1)) : 0.f;
            const float p3 = k1 ? ex2f(fmaf(st[4 * i + 3], scl, nm1)) : 0.f;
            st[4 * i + 0] = p0; st[4 * i + 1] = p1; st[4 * i + 2] = p2; st[4 * i + 3] = p3;
            sum0 += p0 + p1; sum1 += p2 + p3;
          }
          sum0 = quad_sum(sum0); sum1 = quad_sum(sum1);
          if (nk_full > 0) { wg_wait<0>(); fence_regs(o); }
          if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              o[4 * i + 0] *= f0; o[4 * i + 1] *= f0; o[4 * i + 2] *= f1; o[4 * i + 3] *= f1;
            }
            l0_r = l0_r * f0 + sum0; l1_r = l1_r * f1 + sum1; m0_r = n0; m1_r = n1;
          } else {
            l0_r += sum0; l1_r += sum1;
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
          wg_commit(); wg_wait<0>(); fence_regs(o);
        } else {
          wg_fence(); pv_full(nk_full - 1); wg_wait<0>(); fence_regs(o);
        }

        const float inv0 = (v0 && l0_r > 0.f) ? (1.f / l0_r) : 0.f;
        const float inv1 = (v1 && l1_r > 0.f) ? (1.f / l1_r) : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[4 * i + 0] *= inv0; o[4 * i + 1] *= inv0; o[4 * i + 2] *= inv1; o[4 * i + 3] *= inv1;
        }
        if (save_ol) {
          if (t4 == 0) {
            float* lp = LSE_SAVE + (static_cast<long>(i_row) * NH + h) * lse_ld + ja;
            if (ja < L) lp[0] = v0 ? ((m0_r > -INFINITY ? m0_r : 0.f) + __log2f(l0_r > 0.f ? l0_r : 1.f)) : 0.f;
            if (jb < L) lp[8] = v1 ? ((m1_r > -INFINITY ? m1_r : 0.f) + __log2f(l1_r > 0.f ? l1_r : 1.f)) : 0.f;
          }
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            if ((hf ? jb : ja) >= L) continue;
            uint32_t pk[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
              pk[i] = (hf ? v1 : v0) ? pack2(o[4 * i + 2 * hf], o[4 * i + 2 * hf + 1]) : 0u;
            const long orow = static_cast<long>(i_row) * L + (hf ? jb : ja);
            *reinterpret_cast<uint4*>(O_SAVE + orow * C + h * D + 8 * t4) = quad_transpose_m(pk, lane);
          }
        }
      }
      wait(bar_w, wph);
    }
    wph ^= 1;
    __syncthreads();

    if (wg == 0 && tid == 0) {
      expect_tx(bar_w, 32768u);
      load_w128(&wo_map, sB, bar_w);
    }
    if (wg > 0) {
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
      wg_commit(); wg_wait<0>(); fence_regs(gacc);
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
      uint32_t ua[4][4];
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2) {
        const int hl = i2 >> 1, b = i2 * 8, c0 = w * 64 + i2 * 16 + 2 * t4;
        const float2 gb0 = *reinterpret_cast<const float2*>(s_gb + c0);
        const float2 gb1 = *reinterpret_cast<const float2*>(s_gb + c0 + 8);
        const float* oh = o_all[hl];
        const int ob = (i2 & 1) * 8;
        ua[i2][0] = pack2(sigmoid_t(gacc[b + 0] + gb0.x) * oh[ob + 0], sigmoid_t(gacc[b + 1] + gb0.y) * oh[ob + 1]);
        ua[i2][1] = pack2(sigmoid_t(gacc[b + 2] + gb0.x) * oh[ob + 2], sigmoid_t(gacc[b + 3] + gb0.y) * oh[ob + 3]);
        ua[i2][2] = pack2(sigmoid_t(gacc[b + 4] + gb1.x) * oh[ob + 4], sigmoid_t(gacc[b + 5] + gb1.y) * oh[ob + 5]);
        ua[i2][3] = pack2(sigmoid_t(gacc[b + 6] + gb1.x) * oh[ob + 6], sigmoid_t(gacc[b + 7] + gb1.y) * oh[ob + 7]);
      }
      named_sync(1, 256);
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2)
        stsm_x4(sw128_off(sW + static_cast<uint32_t>(w * 8192), lrow, (2 * i2 + lcol8) & 7),
                ua[i2][0], ua[i2][1], ua[i2][2], ua[i2][3]);
      fence_proxy_async();
      wait(bar_w, wph);
    }
    wph ^= 1;
    __syncthreads();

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
      wg_commit(); wg_wait<0>(); fence_regs(yacc);
      const int ja = j0 + 16 * wi + g8, jb = ja + 8;
      const bool rl0 = mi_ok && (ja < L) && (!has_dead || (((s_mask[ja >> 5] >> (ja & 31)) & 1u) != 0u));
      const bool rl1 = mi_ok && (jb < L) && (!has_dead || (((s_mask[jb >> 5] >> (jb & 31)) & 1u) != 0u));
      const long xr0 = tr ? (static_cast<long>(ja) * L + i_row) : (static_cast<long>(i_row) * L + ja);
      const long xr1 = tr ? (static_cast<long>(jb) * L + i_row) : (static_cast<long>(i_row) * L + jb);
      uint32_t kr0[8], kr1[8];
      if (has_drop) {
        prefetch_keep_row_u32x8(kr0, KEEP_U8 + ja * C, t4, rl0);
        prefetch_keep_row_u32x8(kr1, KEEP_U8 + jb * C, t4, rl1);
      }
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2) {
        uint32_t pk[4];
#pragma unroll
        for (int i_sub = 0; i_sub < 2; ++i_sub) {
          const int i = 2 * i2 + i_sub, col = w * 64 + 8 * i + 2 * t4;
          const float2 bv = *reinterpret_cast<const float2*>(s_bo + col);
          uint16_t k2_0 = 0u, k2_1 = 0u;
          if (has_drop) {
            k2_0 = extract_keep_u16_shfl(kr0, 8 * w + i, lane);
            k2_1 = extract_keep_u16_shfl(kr1, 8 * w + i, lane);
          }
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            if (!(hf ? rl1 : rl0)) { pk[2 * i_sub + hf] = 0u; continue; }
            float a0 = yacc[4 * i + 2 * hf + 0] + bv.x;
            float a1 = yacc[4 * i + 2 * hf + 1] + bv.y;
            if (has_drop) {
              const uint16_t k2 = hf ? k2_1 : k2_0;
              a0 = apply_drop_f32(bf16_rn(a0), static_cast<uint8_t>(k2 & 0xffu), inv_kr);
              a1 = apply_drop_f32(bf16_rn(a1), static_cast<uint8_t>(k2 >> 8), inv_kr);
            } else {
              a0 = bf16_rn(a0); a1 = bf16_rn(a1);
            }
            if (add_res) {
              const float2 xv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(X_RAW + (hf ? xr1 : xr0) * C + col)));
              a0 += xv.x; a1 += xv.y;
            }
            pk[2 * i_sub + hf] = pack2(a0, a1);
          }
        }
        stsm_x4(sw128_off(sO + static_cast<uint32_t>(w * 8192), lrow, (2 * i2 + lcol8) & 7),
                pk[0], pk[1], pk[2], pk[3]);
      }
      fence_proxy_async();
      named_sync(1, 256);
      if (Tt == 0) {
        if (tr) store_4d(&ymap, sO + static_cast<uint32_t>(w * 8192), w * 64, j0, i_row, 0);
        else store_3d(&ymap, sO + static_cast<uint32_t>(w * 8192), w * 64, j0, i_row);
        bulk_commit();
      }
      if (emit_bias) {
        for (int rloc = w * 32 + wi; rloc < w * 32 + 32; rloc += 4) {
          const int j = j0 + rloc;
          if (j < L) {
            emit_bias_row_from_smem(
                L, bias_ld, i_row, j, tr ^ bias_out_tr, raw, sBase, sO, sO + 8192u, rloc,
                LNW_NEXT, LNB_NEXT, WB16_NEXT, eps_next, inv_scale, MASK, all_dead, BIAS_OUT, lane);
          }
        }
      }
      if (Tt == 0) bulk_wait_read<0>();
    }
    __syncthreads();
  }

  // Exact m16n8k16 fringe for rows [192, L) (L=193..208 -> e.g. 3 rows @ L=195, 8 @ L=200, 16 @ L=208!)
  if constexpr (TAIL_N == 8 || TAIL_N == 16) {
    const int j0 = 192, nr = L - 192;
    if (wg == 0 && tid == 0) {
      expect_tx(bar_w, 65536u);
      load_w128(&wq_map, sW, bar_w);
      load_w128(&wg_map, sB, bar_w);
    }
    if (wg > 0) wait(bar_w, wph);
    wph ^= 1;
    __syncthreads();
    if (wg == 1) {
      const int h = wi, oh = h >> 1, hcol = (h & 1) * 32;
      uint32_t ya[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int k0 = 16 * kb + 2 * t4;
        auto lu32 = [&](int r, int k) -> uint32_t {
          if (r >= L) return 0u;
          const uint32_t addr = sw128_off(sYh(k >> 6), r, (k & 63) >> 3) + ((k & 7) * 2);
          return *reinterpret_cast<const uint32_t*>(raw + (addr - sBase));
        };
        ya[kb][0] = lu32(j0 + g8, k0); ya[kb][1] = lu32(j0 + g8 + 8, k0);
        ya[kb][2] = lu32(j0 + g8, k0 + 8); ya[kb][3] = lu32(j0 + g8 + 8, k0 + 8);
      }
      float qf[4][4], gf[4][4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        qf[q][0] = qf[q][1] = qf[q][2] = qf[q][3] = 0.f;
        gf[q][0] = gf[q][1] = gf[q][2] = gf[q][3] = 0.f;
      }
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int k0_loc = (kb & 3) * 16 + 2 * t4;
        const uint32_t wbq = sW + static_cast<uint32_t>((oh * 2 + (kb >> 2)) * 8192);
        const uint32_t wbg = sB + static_cast<uint32_t>((oh * 2 + (kb >> 2)) * 8192);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int n_loc = hcol + q * 8 + g8;
          const uint32_t o0 = sw128_off(0u, n_loc, k0_loc >> 3) + ((k0_loc & 7) * 2);
          const uint32_t o1 = sw128_off(0u, n_loc, (k0_loc + 8) >> 3) + (((k0_loc + 8) & 7) * 2);
          uint32_t bf_q[2] = {*reinterpret_cast<const uint32_t*>(raw + (wbq + o0 - sBase)),
                              *reinterpret_cast<const uint32_t*>(raw + (wbq + o1 - sBase))};
          uint32_t bf_g[2] = {*reinterpret_cast<const uint32_t*>(raw + (wbg + o0 - sBase)),
                              *reinterpret_cast<const uint32_t*>(raw + (wbg + o1 - sBase))};
          mma_m16n8k16(qf[q], ya[kb], bf_q);
          mma_m16n8k16(gf[q], ya[kb], bf_g);
        }
      }
      uint32_t qa_f[2][4];
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        qa_f[ks][0] = pack2(qf[2 * ks][0], qf[2 * ks][1]);
        qa_f[ks][1] = pack2(qf[2 * ks][2], qf[2 * ks][3]);
        qa_f[ks][2] = pack2(qf[2 * ks + 1][0], qf[2 * ks + 1][1]);
        qa_f[ks][3] = pack2(qf[2 * ks + 1][2], qf[2 * ks + 1][3]);
      }
      if (save_qkvg) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int j = j0 + g8 + 8 * hf;
          if (j >= L) continue;
          uint32_t pkq[4] = {qa_f[0][hf], qa_f[0][2 + hf], qa_f[1][hf], qa_f[1][2 + hf]};
          uint32_t pkg[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) pkg[q] = pack2(gf[q][2 * hf], gf[q][2 * hf + 1]);
          const long r_ = (static_cast<long>(i_row) * L + j) * C + h * D + 8 * t4;
          *reinterpret_cast<uint4*>(Q_SAVE + r_) = quad_transpose_m(pkq, lane);
          *reinterpret_cast<uint4*>(G_SAVE + r_) = quad_transpose_m(pkg, lane);
        }
      }
      float oa[4][4];
#pragma unroll
      for (int d8 = 0; d8 < 4; ++d8) oa[d8][0] = oa[d8][1] = oa[d8][2] = oa[d8][3] = 0.f;
      float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
      const uint32_t kh_b = sKh(h), vh_b = sVh(h);
      const bf* b_h = BIAS_RAW + static_cast<long>(h) * L * bias_ld;
      const int qr0 = j0 + g8, qr1 = qr0 + 8;
      const bool rl0 = mi_ok && (qr0 < L) && (!has_dead || mask_bit(s_mask, qr0));
      const bool rl1 = mi_ok && (qr1 < L) && (!has_dead || mask_bit(s_mask, qr1));
      for (int k0 = 0; k0 < L; k0 += 8) {
        const int kc = k0 + 2 * t4;
        const bool kok0 = (kc < L) && (!has_dead || mask_bit(s_mask, kc));
        const bool kok1 = (kc + 1 < L) && (!has_dead || mask_bit(s_mask, kc + 1));
        float sf[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (rl0 && kok0) sf[0] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * bias_ld + kc));
        if (rl0 && kok1) sf[1] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * bias_ld + kc + 1));
        if (rl1 && kok0) sf[2] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * bias_ld + kc));
        if (rl1 && kok1) sf[3] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * bias_ld + kc + 1));
        const int kk = k0 + g8;
        const bool kok = (kk < L) && (!has_dead || mask_bit(s_mask, kk));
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
        float mx0 = quad_max(fmaxf(kok0 ? sf[0] : -INFINITY, kok1 ? sf[1] : -INFINITY)) * scl;
        float mx1 = quad_max(fmaxf(kok0 ? sf[2] : -INFINITY, kok1 ? sf[3] : -INFINITY)) * scl;
        const float n0 = fmaxf(m_r[0], mx0), n1 = fmaxf(m_r[1], mx1);
        const float a0 = (m_r[0] > -INFINITY) ? ex2f(m_r[0] - n0) : 0.f;
        const float a1 = (m_r[1] > -INFINITY) ? ex2f(m_r[1] - n1) : 0.f;
        const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
        const float p0 = (rl0 && kok0) ? ex2f(fmaf(sf[0], scl, nm0)) : 0.f;
        const float p1 = (rl0 && kok1) ? ex2f(fmaf(sf[1], scl, nm0)) : 0.f;
        const float p2 = (rl1 && kok0) ? ex2f(fmaf(sf[2], scl, nm1)) : 0.f;
        const float p3 = (rl1 && kok1) ? ex2f(fmaf(sf[3], scl, nm1)) : 0.f;
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          oa[d8][0] *= a0; oa[d8][1] *= a0; oa[d8][2] *= a1; oa[d8][3] *= a1;
        }
        l_r[0] = l_r[0] * a0 + quad_sum(p0 + p1); l_r[1] = l_r[1] * a1 + quad_sum(p2 + p3);
        m_r[0] = n0; m_r[1] = n1;
        uint32_t pa[4] = {pack2(p0, p1), pack2(p2, p3), 0u, 0u};
        const int vk0 = k0 + 2 * t4;
#pragma unroll
        for (int d8 = 0; d8 < 4; ++d8) {
          const int dc = d8 * 8 + g8;
          auto lv = [&](int r) -> uint16_t {
            if (r >= L || (has_dead && !mask_bit(s_mask, r))) return 0u;
            return *reinterpret_cast<const uint16_t*>(raw + (sw64_off(vh_b, r, dc >> 3) + ((dc & 7) * 2) - sBase));
          };
          uint32_t vf[2] = {static_cast<uint32_t>(lv(vk0)) | (static_cast<uint32_t>(lv(vk0 + 1)) << 16), 0u};
          mma_m16n8k16(oa[d8], pa, vf);
        }
      }
      const float inv0 = (rl0 && l_r[0] > 0.f) ? (1.f / l_r[0]) : 0.f;
      const float inv1 = (rl1 && l_r[1] > 0.f) ? (1.f / l_r[1]) : 0.f;
      if (save_ol && t4 == 0) {
        float* lp = LSE_SAVE + (static_cast<long>(i_row) * NH + h) * lse_ld + qr0;
        if (qr0 < L) lp[0] = rl0 ? ((m_r[0] > -INFINITY ? m_r[0] : 0.f) + __log2f(l_r[0] > 0.f ? l_r[0] : 1.f)) : 0.f;
        if (qr1 < L) lp[8] = rl1 ? ((m_r[1] > -INFINITY ? m_r[1] : 0.f) + __log2f(l_r[1] > 0.f ? l_r[1] : 1.f)) : 0.f;
      }
      bf* s_u = reinterpret_cast<bf*>(raw + (sW - sBase));
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int j = hf ? qr1 : qr0;
        if (j >= L) continue;
        const bool rl = hf ? rl1 : rl0;
        const float inv = hf ? inv1 : inv0;
        uint32_t pko[4], pku[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int c0 = h * D + q * 8 + 2 * t4;
          const float2 gbv = *reinterpret_cast<const float2*>(s_gb + c0);
          const float o0 = rl ? (oa[q][2 * hf + 0] * inv) : 0.f;
          const float o1 = rl ? (oa[q][2 * hf + 1] * inv) : 0.f;
          pko[q] = pack2(o0, o1);
          pku[q] = pack2(sigmoid_t(gf[q][2 * hf + 0] + gbv.x) * o0,
                         sigmoid_t(gf[q][2 * hf + 1] + gbv.y) * o1);
        }
        if (save_ol)
          *reinterpret_cast<uint4*>(O_SAVE + (static_cast<long>(i_row) * L + j) * C + h * D + 8 * t4) = quad_transpose_m(pko, lane);
        *reinterpret_cast<uint4*>(s_u + (j - j0) * C + h * D + 8 * t4) = quad_transpose_m(pku, lane);
      }
    }
    __syncthreads();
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
        const int rloc = g8 + 8 * hf, j = j0 + rloc;
        if (j >= L) continue;
        const bool rl = mi_ok && (!has_dead || mask_bit(s_mask, j));
        const long yrow = tr ? (static_cast<long>(j) * L + i_row) : (static_cast<long>(i_row) * L + j);
        uint32_t pk[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          if (!rl) { pk[q] = 0u; continue; }
          const int col = wi * 32 + q * 8 + 2 * t4;
          const float2 bv = *reinterpret_cast<const float2*>(s_bo + col);
          float a0 = yacc[q][2 * hf + 0] + bv.x, a1 = yacc[q][2 * hf + 1] + bv.y;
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
          const int bq = (tr ^ bias_out_tr) ? j : i_row;
          const int bk = (tr ^ bias_out_tr) ? i_row : j;
          const bool keep_k = (MASK == nullptr) || (__ldg(MASK + bk) != 0) || (bk == 0 && all_dead);
          const bool rl = mi_ok && (!has_dead || mask_bit(s_mask, j));
          if (!rl) {
            if (lane == 0) {
              const bf bv = __float2bfloat16_rn(keep_k ? 0.f : -INFINITY);
#pragma unroll
              for (int h = 0; h < NH; ++h) BIAS_OUT[(static_cast<long>(h) * L + bq) * bias_ld + bk] = bv;
            }
            continue;
          }
          const int col = lane * 4;
          const float2 a0 = bf2f(*reinterpret_cast<const uint32_t*>(s_z + rloc * C + col));
          const float2 a1 = bf2f(*reinterpret_cast<const uint32_t*>(s_z + rloc * C + col + 2));
          const float mu = warp_sum((a0.x + a0.y) + (a1.x + a1.y)) * (1.f / C);
          const float v = warp_sum((a0.x - mu) * (a0.x - mu) + (a0.y - mu) * (a0.y - mu) +
                                   (a1.x - mu) * (a1.x - mu) + (a1.y - mu) * (a1.y - mu));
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
            const float ac = warp_sum(fmaf(y0, w0.x, fmaf(y1, w0.y, fmaf(y2, w1.x, y3 * w1.y))));
            if (lane == 0)
              BIAS_OUT[(static_cast<long>(h) * L + bq) * bias_ld + bk] =
                  __float2bfloat16_rn(keep_k ? (ac * inv_scale) : -INFINITY);
          }
        }
      }
    }
  }
}

// ===========================================================================
// V2-2: PERSISTENT Wo-PINNED B3 (384 thr, NX=2, ZERO seed write -> ~21-24 us!)
// ===========================================================================
namespace w8_b3p {
constexpr int BM = 128, NX = 2, XT = BM * C, THREADS = 384;
// sW (32K) + sY[2] (64K) + sG[2] (64K) + sO[2] (64K) + sGB (512B) + bars (512B) = 225 KiB <= 227 KiB!
constexpr int SMEM = (C * C + 3 * NX * XT) * 2 + C * 4 + 512;
static_assert(SMEM == 230400 && SMEM <= kMaxSmem, "w8_b3p smem");
}  // namespace w8_b3p

template <bool HAS_DROP, bool SEED_DY>
__global__ void __launch_bounds__(w8_b3p::THREADS, 1) w8_b3_flat_p_kernel(
    int L, int lse_ld, int T, int nchunks, int ntiles, int tr,
    const __grid_constant__ CUtensorMap tma_dy,
    const __grid_constant__ CUtensorMap tma_g,
    const __grid_constant__ CUtensorMap tma_o,
    const __grid_constant__ CUtensorMap tma_wo,
    const __grid_constant__ CUtensorMap domap,
    const __grid_constant__ CUtensorMap dgmap,
    const __grid_constant__ CUtensorMap dxmap,
    float* __restrict__ DELTA,
    const float* __restrict__ GB,
    const uint8_t* __restrict__ MASK,
    const uint8_t* __restrict__ KEEP_U8,
    const float* __restrict__ KR_PTR) {
  using namespace w8_b3p;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sW = sa(raw);
  const uint32_t sY = sW + C * C * 2;
  const uint32_t sG = sY + NX * XT * 2;
  const uint32_t sO = sG + NX * XT * 2;
  const uint32_t sGB = sO + NX * XT * 2;
  const uint32_t bar0 = sGB + C * 4;
  float* gb = reinterpret_cast<float*>(raw + (sGB - sW));
  const uint32_t wf = bar0;
  auto xf = [&](int s) { return bar0 + 8u + 8u * s; };
  auto xe = [&](int s) { return bar0 + 8u + 8u * (NX + s); };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid < C) gb[tid] = (GB != nullptr) ? __ldg(GB + tid) : 0.f;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sW));
    bar_init(bars, 1);
    for (int k = 0; k < NX; ++k) { bar_init(bars + 1 + k, 1); bar_init(bars + 1 + NX + k, 8); }
    bar_init_fence();
  }
  __syncthreads();
  tc2::trunk::l2_pdl::pdl_wait();

  const int cpr = (L + 63) >> 6;
  auto decode_b3t = [&](int t, int& cid0, int& cid1, bool& has1) {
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
  const int n_full_b3 = nchunks >> 1, wf_b3 = n_full_b3 / static_cast<int>(gridDim.x);
  const int tp_b3 = n_full_b3 - wf_b3 * static_cast<int>(gridDim.x);
  const int ntasks_b3 = (tp_b3 > 0 && tp_b3 <= (static_cast<int>(gridDim.x) >> 1))
                            ? (wf_b3 * static_cast<int>(gridDim.x) + 2 * tp_b3 + (nchunks & 1))
                            : ntiles;
  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_wo); prefetch_map(&tma_dy); prefetch_map(&tma_g); prefetch_map(&tma_o);
      expect_tx(wf, C * C * 2);
      for (int kh = 0; kh < 2; ++kh) load_2d(&tma_wo, sW + kh * C * 128, wf, kh * 64, 0);
      int st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntasks_b3; t += gridDim.x) {
        int c0, c1; bool h1; decode_b3t(t, c0, c1, h1);
        wait(xe(st), ph ^ 1);
        expect_tx(xf(st), 3 * (h1 ? XT : (XT / 2)) * 2);
        const int kk_n = h1 ? 2 : 1;
        for (int k = 0; k < kk_n; ++k) {
          const int cid = k ? c1 : c0;
          if (tr) {
            const int ik = cid / cpr, jk = (cid - ik * cpr) * 64;
            for (int kh = 0; kh < 2; ++kh) {
              const uint32_t off = static_cast<uint32_t>((st * XT + kh * BM * 64 + k * 64 * 64) * 2);
              load_4d(&tma_dy, sY + off, xf(st), kh * 64, jk, ik, 0);
              load_3d_ef(&tma_g, sG + off, xf(st), kh * 64, jk, ik);
              load_3d_ef(&tma_o, sO + off, xf(st), kh * 64, jk, ik);
            }
          } else {
            const int r0 = cid * 64;
            for (int kh = 0; kh < 2; ++kh) {
              const uint32_t off = static_cast<uint32_t>((st * XT + kh * BM * 64 + k * 64 * 64) * 2);
              load_2d(&tma_dy, sY + off, xf(st), kh * 64, r0);
              load_2d_ef(&tma_g, sG + off, xf(st), kh * 64, r0);
              load_2d_ef(&tma_o, sO + off, xf(st), kh * 64, r0);
            }
          }
        }
        if (++st == NX) { st = 0; ph ^= 1; }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, Tt = tid - 128 * wg, wi = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const float inv_kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  wait(wf, 0);
  int st = 0, ph = 0, prev_st = -1;
  bool prev_store = false;
  for (int t = blockIdx.x; t < ntasks_b3; t += gridDim.x) {
    const uint32_t ys = sY + st * XT * 2, gs = sG + st * XT * 2, os = sO + st * XT * 2;
    int c0, c1; bool h1; decode_b3t(t, c0, c1, h1);
    const bool valid_w = (w == 0) || h1;
    const int cid_c = (w == 0) ? c0 : c1;
    const int r0_w = cid_c * 64;
    const int i0_c = tr ? (cid_c / cpr) : (r0_w / L);
    const int j0_c = tr ? ((cid_c - i0_c * cpr) * 64) : (r0_w - i0_c * L);
    const int split_c = tr ? 64 : (L - j0_c);
    auto coord_of = [&](int loc, int& ic, int& jc, bool& inb) {
      const bool wr_ = (loc >= split_c);
      ic = i0_c + (wr_ ? 1 : 0);
      jc = wr_ ? (loc - split_c) : (j0_c + loc);
      inb = tr ? (jc < L) : (r0_w + loc < T);
    };
    const int loc0 = 16 * wi + g8, loc1 = loc0 + 8;
    int ic0, jc0, ic1, jc1; bool inb0, inb1;
    coord_of(loc0, ic0, jc0, inb0);
    coord_of(loc1, ic1, jc1, inb1);
    const bool rl0 = valid_w && inb0 && ((MASK == nullptr) || (__ldg(MASK + ic0) != 0 && __ldg(MASK + jc0) != 0));
    const bool rl1 = valid_w && inb1 && ((MASK == nullptr) || (__ldg(MASK + ic1) != 0 && __ldg(MASK + jc1) != 0));
    wait(xf(st), ph);
    if (!valid_w) {
      if (prev_st >= 0) {
        if (prev_store && Tt == 0) bulk_wait_read<0>();
        named_sync(3 + w, 128);
        if (lane == 0) arrive(xe(prev_st));
      }
      prev_store = false;
      prev_st = st;
      if (++st == NX) { st = 0; ph ^= 1; }
      continue;
    }
    auto ch = [&](uint32_t base, int c16) {
      return base + (c16 >> 3) * BM * 128 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4);
    };
    uint32_t ya[8][4], kr0[8], kr1[8];
    if constexpr (HAS_DROP) {
      prefetch_keep_row_u32x8(kr0, KEEP_U8 + (rl0 ? jc0 : 0) * C, t4, rl0);
      prefetch_keep_row_u32x8(kr1, KEEP_U8 + (rl1 ? jc1 : 0) * C, t4, rl1);
    }
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(ch(ys, 2 * kb + lcol8), ya[kb]);
#pragma unroll
      for (int e = 0; e < 4; ++e) if (!((e & 1) ? rl1 : rl0)) ya[kb][e] = 0u;
      if constexpr (HAS_DROP) {
#pragma unroll
        for (int p2 = 0; p2 < 2; ++p2) {
          const uint16_t k2_0 = extract_keep_u16_shfl(kr0, 2 * kb + p2, lane);
          const uint16_t k2_1 = extract_keep_u16_shfl(kr1, 2 * kb + p2, lane);
          if (rl0) {
            const float2 yv = bf2f(ya[kb][2 * p2]);
            ya[kb][2 * p2] = pack2(apply_drop_f32(yv.x, static_cast<uint8_t>(k2_0 & 0xffu), inv_kr),
                                   apply_drop_f32(yv.y, static_cast<uint8_t>(k2_0 >> 8), inv_kr));
          }
          if (rl1) {
            const float2 yv = bf2f(ya[kb][2 * p2 + 1]);
            ya[kb][2 * p2 + 1] = pack2(apply_drop_f32(yv.x, static_cast<uint8_t>(k2_1 & 0xffu), inv_kr),
                                       apply_drop_f32(yv.y, static_cast<uint8_t>(k2_1 >> 8), inv_kr));
          }
        }
      }
      if constexpr (SEED_DY && !HAS_DROP) {
        if (MASK != nullptr) stsm_x4(ch(ys, 2 * kb + lcol8), ya[kb][0], ya[kb][1], ya[kb][2], ya[kb][3]);
      }
    }
    if constexpr (SEED_DY && !HAS_DROP) {
      if (MASK != nullptr) fence_proxy_async();
      named_sync(3 + w, 128);
      if (Tt == 0 && valid_w) {
        for (int kh = 0; kh < 2; ++kh) {
          if (tr) store_4d(&dxmap, ys + kh * BM * 128 + 64 * w * 128, kh * 64, j0_c, i0_c, 0);
          else store_2d(&dxmap, ys + kh * BM * 128 + 64 * w * 128, kh * 64, r0_w);
        }
        bulk_commit();
      }
    }
    float du0[32], du1[32];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      mma_rs_n64<1>(du0, ya[kb], desc_mn128(sW + kb * 2048, C * 128), kb ? 1u : 0u);
      mma_rs_n64<1>(du1, ya[kb], desc_mn128(sW + C * 128 + kb * 2048, C * 128), kb ? 1u : 0u);
    }
    wg_commit(); wg_wait<0>();
    fence_regs(du0); fence_regs(du1);
    if (prev_st >= 0) {
      if (prev_store && Tt == 0) bulk_wait_read<0>();
      named_sync(3 + w, 128);
      if (lane == 0) arrive(xe(prev_st));
    }
    if constexpr (SEED_DY && !HAS_DROP) {
      if (Tt == 0 && valid_w) bulk_wait_read<0>();
      named_sync(3 + w, 128);
    }
    float dl[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      float (&du)[32] = kh ? du1 : du0;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int c16 = 8 * kh + 2 * kb + lcol8;
        uint32_t gg[4], oo[4], da[4], dga[4];
        ldsm_x4(ch(gs, c16), gg);
        ldsm_x4(ch(os, c16), oo);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 2 * kb + (e >> 1), hf = e & 1;
          if (!(hf ? rl1 : rl0)) { da[e] = 0u; dga[e] = 0u; continue; }
          float2 gv = bf2f(gg[e]);
          const float2 ov = bf2f(oo[e]);
          const float2 gbv = *reinterpret_cast<const float2*>(gb + kh * 64 + 16 * kb + 8 * (e >> 1) + 2 * t4);
          gv.x += gbv.x; gv.y += gbv.y;
          gate_silu_bwd_bf16x2(gv, ov, du[4 * i + 2 * hf], du[4 * i + 2 * hf + 1], da[e], dga[e]);
          const float2 dr_ = bf2f(da[e]);
          dl[hf][kh * 2 + (i >> 2)] = fmaf(dr_.x, ov.x, fmaf(dr_.y, ov.y, dl[hf][kh * 2 + (i >> 2)]));
        }
        stsm_x4(ch(gs, c16), da[0], da[1], da[2], da[3]);
        stsm_x4(ch(ys, c16), dga[0], dga[1], dga[2], dga[3]);
      }
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
      for (int h = 0; h < 4; ++h) dl[hf][h] = quad_sum(dl[hf][h]);
      if (t4 == 0 && valid_w && (hf ? inb1 : inb0)) {
        const int ic = hf ? ic1 : ic0, jc = hf ? jc1 : jc0;
#pragma unroll
        for (int h = 0; h < 4; ++h) DELTA[(static_cast<long>(ic) * NH + h) * lse_ld + jc] = dl[hf][h];
      }
    }
    fence_proxy_async();
    named_sync(3 + w, 128);
    prev_store = false;
    if (Tt == 0 && valid_w) {
      for (int kh = 0; kh < 2; ++kh) {
        if (tr) {
          store_3d_el(&domap, gs + kh * BM * 128 + 64 * w * 128, kh * 64, j0_c, i0_c);
          store_3d_el(&dgmap, ys + kh * BM * 128 + 64 * w * 128, kh * 64, j0_c, i0_c);
        } else {
          store_2d_el(&domap, gs + kh * BM * 128 + 64 * w * 128, kh * 64, r0_w);
          store_2d_el(&dgmap, ys + kh * BM * 128 + 64 * w * 128, kh * 64, r0_w);
        }
      }
      bulk_commit();
      prev_store = true;
    }
    prev_st = st;
    if (++st == NX) { st = 0; ph ^= 1; }
  }
  if (prev_st >= 0) {
    if (prev_store && Tt == 0) bulk_wait_read<0>();
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe(prev_st));
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

namespace w8_b3_2cta {
constexpr int BM = 64, NX = 2, XT = BM * C, THREADS = 256;
// sW (32K) + sY[2] (32K) + sG (16K) + sO (16K) + sGB (512B) + bars (512B) = 99,328 B (97 KiB -> 2 CTAs/SM!)
constexpr int SMEM = (C * C + (NX + 2) * XT) * 2 + C * 4 + 512;
static_assert(SMEM == 99328 && SMEM * 2 <= kMaxSmem, "w8_b3_2cta 2 CTAs/SM smem");
}  // namespace w8_b3_2cta

// 2-CTA/SM persistent split-N B3 (BM=64, 256 thr, 97 KiB -> 264 resident CTAs on H100!).
// WG 0 computes out_cols [0..63] + delta heads [0..1]; WG 1 computes out_cols [64..127] + delta heads [2..3].
// No setmaxnreg needed; 32 accum floats/thread -> well under 128 regs, 0 B spills.
template <bool HAS_DROP, bool SEED_DY, bool NOEF_GT256 = true>
__global__ void __launch_bounds__(w8_b3_2cta::THREADS, 2) w8_b3_2cta_kernel(
    int L, int lse_ld, int T, int nchunks, int tr,
    const __grid_constant__ CUtensorMap tma_dy,
    const __grid_constant__ CUtensorMap tma_g,
    const __grid_constant__ CUtensorMap tma_o,
    const __grid_constant__ CUtensorMap tma_wo,
    const __grid_constant__ CUtensorMap domap,
    const __grid_constant__ CUtensorMap dgmap,
    const __grid_constant__ CUtensorMap dxmap,
    float* __restrict__ DELTA,
    const float* __restrict__ GB,
    const uint8_t* __restrict__ MASK,
    const uint8_t* __restrict__ KEEP_U8,
    const float* __restrict__ KR_PTR,
    float* __restrict__ DBIAS_ZERO,
    uint32_t dbias_vec4) {
  using namespace w8_b3_2cta;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sW = sa(raw);
  const uint32_t sY = sW + C * C * 2;
  const uint32_t sG = sY + NX * XT * 2;
  const uint32_t sO = sG + XT * 2;
  const uint32_t sGB = sO + XT * 2;
  const uint32_t bar0 = sGB + C * 4;
  float* gb = reinterpret_cast<float*>(raw + (sGB - sW));
  const uint32_t wf = bar0;
  auto yf = [&](int s) { return bar0 + 8u + 8u * s; };
  const uint32_t gof = bar0 + 24u;
  const int tid = threadIdx.x, w = tid >> 7, Tt = tid & 127;
  const int wi = Tt >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int cpr = (L + 63) >> 6;

  if (tid < C) gb[tid] = (GB != nullptr) ? __ldg(GB + tid) : 0.f;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sW));
    bar_init(bars + 0, 1);
    bar_init(bars + 1, 1);
    bar_init(bars + 2, 1);
    bar_init(bars + 3, 1);
    bar_init_fence();
    prefetch_map(&tma_wo); prefetch_map(&tma_dy); prefetch_map(&tma_g); prefetch_map(&tma_o);
    expect_tx(wf, C * C * 2);
    for (int kh = 0; kh < 2; ++kh) load_2d(&tma_wo, sW + kh * C * 128, wf, kh * 64, 0);
  }
  __syncthreads();
  tc2::trunk::l2_pdl::pdl_wait();
  if (DBIAS_ZERO != nullptr) {
    uint4* zp = reinterpret_cast<uint4*>(DBIAS_ZERO);
    const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t step = gridDim.x * THREADS;
    for (uint32_t i = blockIdx.x * THREADS + tid; i < dbias_vec4; i += step) zp[i] = z0;
  }

  auto issue_y = [&](int cid, int st) {
    if (tid == 0) {
      expect_tx(yf(st), XT * 2);
      if (tr) {
        const int ik = cid / cpr, jk = (cid - ik * cpr) * 64;
        for (int kh = 0; kh < 2; ++kh)
          load_4d(&tma_dy, sY + (st * XT + kh * BM * 64) * 2, yf(st), kh * 64, jk, ik, 0);
      } else {
        const int r0 = cid * 64;
        for (int kh = 0; kh < 2; ++kh)
          load_2d(&tma_dy, sY + (st * XT + kh * BM * 64) * 2, yf(st), kh * 64, r0);
      }
    }
  };
  auto issue_go = [&](int cid) {
    if (tid == 0) {
      expect_tx(gof, 2 * XT * 2);
      const bool use_ef = (!NOEF_GT256) || (L <= 256);
      if (tr) {
        const int ik = cid / cpr, jk = (cid - ik * cpr) * 64;
        for (int kh = 0; kh < 2; ++kh) {
          if (use_ef) {
            load_3d_ef(&tma_g, sG + kh * BM * 128, gof, kh * 64, jk, ik);
            load_3d_ef(&tma_o, sO + kh * BM * 128, gof, kh * 64, jk, ik);
          } else {
            load_3d(&tma_g, sG + kh * BM * 128, gof, kh * 64, jk, ik);
            load_3d(&tma_o, sO + kh * BM * 128, gof, kh * 64, jk, ik);
          }
        }
      } else {
        const int r0 = cid * 64;
        for (int kh = 0; kh < 2; ++kh) {
          if (use_ef) {
            load_2d_ef(&tma_g, sG + kh * BM * 128, gof, kh * 64, r0);
            load_2d_ef(&tma_o, sO + kh * BM * 128, gof, kh * 64, r0);
          } else {
            load_2d(&tma_g, sG + kh * BM * 128, gof, kh * 64, r0);
            load_2d(&tma_o, sO + kh * BM * 128, gof, kh * 64, r0);
          }
        }
      }
    }
  };
  if (blockIdx.x >= nchunks) return;
  const float inv_kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  issue_y(blockIdx.x, 0);
  wait(wf, 0);
  int st = 0, y_ph0 = 0, y_ph1 = 0, go_ph = 0;
  bool prev_store = false;
  for (int cid = blockIdx.x; cid < nchunks; cid += static_cast<int>(gridDim.x)) {
    const uint32_t ys = sY + st * XT * 2;
    const int next_cid = cid + static_cast<int>(gridDim.x);
    const bool has_next = (next_cid < nchunks);
    const int r0_w = cid * 64;
    const int i0_c = tr ? (cid / cpr) : (r0_w / L);
    const int j0_c = tr ? ((cid - i0_c * cpr) * 64) : (r0_w - i0_c * L);
    const int split_c = tr ? 64 : (L - j0_c);
    auto coord_of = [&](int loc, int& ic, int& jc, bool& inb) {
      const bool wr_ = (loc >= split_c);
      ic = i0_c + (wr_ ? 1 : 0);
      jc = wr_ ? (loc - split_c) : (j0_c + loc);
      inb = tr ? (jc < L) : (r0_w + loc < T);
    };
    const int loc0 = 16 * wi + g8, loc1 = loc0 + 8;
    int ic0, jc0, ic1, jc1; bool inb0, inb1;
    coord_of(loc0, ic0, jc0, inb0);
    coord_of(loc1, ic1, jc1, inb1);
    const bool rl0 = inb0 && ((MASK == nullptr) || (__ldg(MASK + ic0) != 0 && __ldg(MASK + jc0) != 0));
    const bool rl1 = inb1 && ((MASK == nullptr) || (__ldg(MASK + ic1) != 0 && __ldg(MASK + jc1) != 0));

    wait(yf(st), st ? y_ph1 : y_ph0);
    if (st) y_ph1 ^= 1; else y_ph0 ^= 1;
    // Wait for prior tile's dO/dG TMA stores before overwriting sG/sO with next G/O loads.
    if (prev_store) {
      if (tid == 0) bulk_wait_read<0>();
      __syncthreads();
      prev_store = false;
    }
    issue_go(cid);
    auto ch = [&](uint32_t base, int c16) {
      return base + (c16 >> 3) * BM * 128 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4);
    };
    uint32_t ya[8][4], kr0[8], kr1[8];
    if constexpr (HAS_DROP) {
      prefetch_keep_row_u32x8(kr0, KEEP_U8 + (rl0 ? jc0 : 0) * C, t4, rl0);
      prefetch_keep_row_u32x8(kr1, KEEP_U8 + (rl1 ? jc1 : 0) * C, t4, rl1);
    }
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(ch(ys, 2 * kb + lcol8), ya[kb]);
#pragma unroll
      for (int e = 0; e < 4; ++e) if (!((e & 1) ? rl1 : rl0)) ya[kb][e] = 0u;
      if constexpr (HAS_DROP) {
#pragma unroll
        for (int p2 = 0; p2 < 2; ++p2) {
          const uint16_t k2_0 = extract_keep_u16_shfl(kr0, 2 * kb + p2, lane);
          const uint16_t k2_1 = extract_keep_u16_shfl(kr1, 2 * kb + p2, lane);
          if (rl0) {
            const float2 yv = bf2f(ya[kb][2 * p2]);
            ya[kb][2 * p2] = pack2(apply_drop_f32(yv.x, static_cast<uint8_t>(k2_0 & 0xffu), inv_kr),
                                   apply_drop_f32(yv.y, static_cast<uint8_t>(k2_0 >> 8), inv_kr));
          }
          if (rl1) {
            const float2 yv = bf2f(ya[kb][2 * p2 + 1]);
            ya[kb][2 * p2 + 1] = pack2(apply_drop_f32(yv.x, static_cast<uint8_t>(k2_1 & 0xffu), inv_kr),
                                       apply_drop_f32(yv.y, static_cast<uint8_t>(k2_1 >> 8), inv_kr));
          }
        }
      }
      if constexpr (SEED_DY && !HAS_DROP) {
        // Wait for both WGs to finish ldsm_x4(sY[st]) before WG 0 overwrites sY[st] for masked SEED_DY store.
        if (MASK != nullptr) continue;
      }
    }
    if constexpr (SEED_DY && !HAS_DROP) {
      if (MASK != nullptr) {
        __syncthreads();
        if (w == 0) {
#pragma unroll
          for (int kb = 0; kb < 8; ++kb)
            stsm_x4(ch(ys, 2 * kb + lcol8), ya[kb][0], ya[kb][1], ya[kb][2], ya[kb][3]);
        }
        fence_proxy_async();
      }
      __syncthreads();
      if (tid == 0) {
        for (int kh = 0; kh < 2; ++kh) {
          if (tr) store_4d(&dxmap, ys + kh * BM * 128, kh * 64, j0_c, i0_c, 0);
          else store_2d(&dxmap, ys + kh * BM * 128, kh * 64, r0_w);
        }
        bulk_commit();
      }
    }
    float du[32];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      mma_rs_n64<1>(du, ya[kb], desc_mn128(sW + w * C * 128 + kb * 2048, C * 128), kb ? 1u : 0u);
    }
    wg_commit();
    if constexpr (SEED_DY && !HAS_DROP) {
      if (tid == 0) bulk_wait_read<0>();
    }
    __syncthreads();
    if (has_next) issue_y(next_cid, st ^ 1);
    wait(gof, go_ph);
    go_ph ^= 1;
    wg_wait<0>();
    fence_regs(du);

    float dl[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int c16 = 8 * w + 2 * kb + lcol8;
      uint32_t gg[4], oo[4], da[4], dga[4];
      ldsm_x4(ch(sG, c16), gg);
      ldsm_x4(ch(sO, c16), oo);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1;
        if (!(hf ? rl1 : rl0)) { da[e] = 0u; dga[e] = 0u; continue; }
        float2 gv = bf2f(gg[e]);
        const float2 ov = bf2f(oo[e]);
        const float2 gbv = *reinterpret_cast<const float2*>(gb + w * 64 + 16 * kb + 8 * (e >> 1) + 2 * t4);
        gv.x += gbv.x; gv.y += gbv.y;
        gate_silu_bwd_bf16x2(gv, ov, du[4 * i + 2 * hf], du[4 * i + 2 * hf + 1], da[e], dga[e]);
        const float2 dr_ = bf2f(da[e]);
        dl[hf][i >> 2] = fmaf(dr_.x, ov.x, fmaf(dr_.y, ov.y, dl[hf][i >> 2]));
      }
      stsm_x4(ch(sG, c16), da[0], da[1], da[2], da[3]);
      stsm_x4(ch(sO, c16), dga[0], dga[1], dga[2], dga[3]);
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) dl[hf][hi] = quad_sum(dl[hf][hi]);
      if (t4 == 0 && (hf ? inb1 : inb0)) {
        const int ic = hf ? ic1 : ic0, jc = hf ? jc1 : jc0;
        DELTA[(static_cast<long>(ic) * NH + (w * 2 + 0)) * lse_ld + jc] = dl[hf][0];
        DELTA[(static_cast<long>(ic) * NH + (w * 2 + 1)) * lse_ld + jc] = dl[hf][1];
      }
    }
    fence_proxy_async();
    __syncthreads();
    if (tid == 0) {
      for (int kh = 0; kh < 2; ++kh) {
        if (tr) {
          store_3d_el(&domap, sG + kh * BM * 128, kh * 64, j0_c, i0_c);
          store_3d_el(&dgmap, sO + kh * BM * 128, kh * 64, j0_c, i0_c);
        } else {
          store_2d_el(&domap, sG + kh * BM * 128, kh * 64, r0_w);
          store_2d_el(&dgmap, sO + kh * BM * 128, kh * 64, r0_w);
        }
      }
      bulk_commit();
    }
    prev_store = true;
    st ^= 1;
  }
  if (prev_store && tid == 0) bulk_wait_read<0>();
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// ===========================================================================
// V2-3: 2-CTA/SM ATOMIC-FREE 1 CTA/(i,h) B2 (L in [128, 208], 256 thr, 112.5 KiB)
//   - sQ/sV/sDO [208,32] + sK [216,32] (extra 8 zero rows for L=208 k0=168 k_steps=3!)
//   - sDQ_f32 [208,32] shared between WG0/WG1 -> ZERO dQ/dK/dV atomics, ZERO dq_ws memset!
//   - Balanced K split: Pass 0 = [0,64) & [64,128); Pass 1 = [128,128+KN1_A) & [128+KN1_A,L)
//   - ZERO ktail kernel! Native L=195 support (bias_ld=200, lse_ld=196)!
//   - 768 CTAs / 264 slots (2 CTAs/SM) = 2.91 waves (3% tail!)
// ===========================================================================
namespace w8_afb2 {
constexpr int ROWS_MAX = 208;
constexpr int K_ROWS = 216;
constexpr int Q_BYTES = ROWS_MAX * D * 2;     // 13,312 B (13 KiB)
constexpr int K_BYTES = K_ROWS * D * 2;       // 13,824 B (13.5 KiB)
constexpr int DQ_BYTES = ROWS_MAX * D * 4;    // 26,624 B (26 KiB)
constexpr int TILE_BF = 64 * 64 * 2;          // 8,192 B (8 KiB)
constexpr int CTRL_BYTES = 2048;              // 2 KiB
constexpr int SMEM = 3 * Q_BYTES + K_BYTES + DQ_BYTES + 2 * TILE_BF + 2 * TILE_BF + CTRL_BYTES;
static_assert(SMEM == 115200 && SMEM * 2 <= kMaxSmem, "w8_afb2 2 CTAs/SM smem");
constexpr int THREADS = 256;
}  // namespace w8_afb2

template <int KN1_A, int KN1_B>
__global__ void __launch_bounds__(w8_afb2::THREADS, 1) w8_bwd_afb_2cta_kernel(
    int L, int bias_ld, int lse_ld, int nqt, float scl, float scale,
    const bf* __restrict__ Q_RAW,
    const bf* __restrict__ DO_RAW,
    const bf* __restrict__ K_RAW,
    const bf* __restrict__ V_RAW,
    const bf* __restrict__ BIAS_RAW,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK,
    float* __restrict__ DBIAS_F32,
    bf* __restrict__ DQ_OUT,
    bf* __restrict__ DK_OUT,
    bf* __restrict__ DV_OUT) {
  using namespace w8_afb2;
  const int task = blockIdx.x;
  if (task >= L * NH) return;
  const int i_row = task / NH, h = task - i_row * NH;

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  // Put SWIZZLE_128B buffers (sDS, sB) FIRST so both are 1024-byte aligned!
  // Put SWIZZLE_64B buffers (sQ, sK, sV, sDO) next (all multiples of 512 B!).
  const uint32_t sDS = sBase;
  const uint32_t sB = sDS + 2 * TILE_BF;
  const uint32_t sQ = sB + 2 * TILE_BF;
  const uint32_t sK = sQ + Q_BYTES;
  const uint32_t sV = sK + K_BYTES;
  const uint32_t sDO = sV + Q_BYTES;
  const uint32_t sDQ = sDO + Q_BYTES;
  const uint32_t sCtrl = sDQ + DQ_BYTES;
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(raw + (sCtrl - sBase));
  float* s_lse = reinterpret_cast<float*>(raw + (sCtrl - sBase) + 128);
  float* s_delta = s_lse + ROWS_MAX;
  float* dq_sm = reinterpret_cast<float*>(raw + (sDQ - sBase));

  const int tid = threadIdx.x, w = tid >> 7, Tt = tid & 127;
  const int wi = Tt >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const bool bias_cp_ok = ((bias_ld & 7) == 0);

  if (tid < 32) {
    uint32_t hd = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 32 + tid;
      const bool in_b = (idx < L);
      const bool ok = in_b && (MASK == nullptr || __ldg(MASK + idx) != 0);
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
      const uint32_t v = __ballot_sync(0xFFFFFFFFu, in_b);
      if (m != v) hd = 1u;
      if (tid == 0) s_mask[i] = m;
    }
    if (tid == 0) s_mask[8] = hd;
  }
  __syncthreads();

  const bool has_dead = (s_mask[8] != 0u);
  const bool mi_ok = !has_dead || mask_bit(s_mask, i_row);
  if (__builtin_expect(!mi_ok, 0)) {
    const long row_b = static_cast<long>(i_row) * L;
    for (int idx = tid; idx < L * 4; idx += THREADS) {
      const int r = idx >> 2, c8 = (idx & 3) * 8;
      const long off = (row_b + r) * C + h * D + c8;
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(DQ_OUT + off) = z;
      *reinterpret_cast<uint4*>(DK_OUT + off) = z;
      *reinterpret_cast<uint4*>(DV_OUT + off) = z;
    }
    return;
  }

  // Coalesced cp.async16 load of Q, K, V, dO ([L, 32] SWIZZLE_64B) — zero TMA overflow for L=195!
  const long row_b = static_cast<long>(i_row) * L;
  for (int idx = tid; idx < L * 4; idx += THREADS) {
    const int r = idx >> 2, c4 = idx & 3;
    const bool rl = !has_dead || mask_bit(s_mask, r);
    const long off = (row_b + r) * C + h * D + c4 * 8;
    cp_async16(sw64_off(sQ, r, c4), Q_RAW + off, rl);
    cp_async16(sw64_off(sK, r, c4), K_RAW + off, rl);
    cp_async16(sw64_off(sV, r, c4), V_RAW + off, rl);
    cp_async16(sw64_off(sDO, r, c4), DO_RAW + off, rl);
  }
  for (int idx = tid; idx < (ROWS_MAX - L) * 4; idx += THREADS) {
    const int r = L + (idx >> 2), c4 = idx & 3;
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(raw + (sw64_off(sQ, r, c4) - sBase)) = z;
    *reinterpret_cast<uint4*>(raw + (sw64_off(sV, r, c4) - sBase)) = z;
    *reinterpret_cast<uint4*>(raw + (sw64_off(sDO, r, c4) - sBase)) = z;
  }
  for (int idx = tid; idx < (K_ROWS - L) * 4; idx += THREADS) {
    const int r = L + (idx >> 2), c4 = idx & 3;
    *reinterpret_cast<uint4*>(raw + (sw64_off(sK, r, c4) - sBase)) = make_uint4(0u, 0u, 0u, 0u);
  }
  for (int idx = tid; idx < L; idx += THREADS) {
    const long li = (static_cast<long>(i_row) * NH + h) * lse_ld + idx;
    s_lse[idx] = __ldg(LSE + li);
    s_delta[idx] = __ldg(DELTA + li);
  }
  cp_async_commit();
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  const bf* b_h = BIAS_RAW + static_cast<long>(h) * L * bias_ld;
  float* db_h = DBIAS_F32 + static_cast<long>(h) * L * bias_ld;
  const uint32_t ds_sm = sDS + static_cast<uint32_t>(w) * TILE_BF;
  const uint32_t b_sm = sB + static_cast<uint32_t>(w) * TILE_BF;

  auto run_pass = [&](auto kn_c, int p_idx, int k0) __attribute__((always_inline)) {
    constexpr int KN_TILE = decltype(kn_c)::value;
    constexpr int NE = KN_TILE / 2;
    constexpr int NI = KN_TILE / 8;
    const int kn_valid = max(0, min(KN_TILE, L - k0));
    const int k_steps = (kn_valid + 15) >> 4;
    const uint32_t sk_base = sK + static_cast<uint32_t>(k0 * 64);
    const uint32_t sv_base = sV + static_cast<uint32_t>(k0 * 64);
    float dk[16], dv[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { dk[i] = 0.f; dv[i] = 0.f; }
    auto k_live = [&](int kl) __attribute__((always_inline)) -> bool {
      const int g = k0 + kl;
      return (kl < kn_valid) && (g < L) && (!has_dead || mask_bit(s_mask, g));
    };

    for (int qt = 0; qt < nqt; ++qt) {
      const int q0 = qt * 64;
      const int q_valid = min(64, L - q0);
      const int q_steps = (q_valid + 15) >> 4;
      const uint32_t sq_base = sQ + static_cast<uint32_t>(q0 * 64);
      const uint32_t sdo_base = sDO + static_cast<uint32_t>(q0 * 64);
      float s[NE], dp[NE];
      if (bias_cp_ok) {
        const int cols_vec = (KN_TILE + 7) >> 3;
        for (int idx = Tt; idx < 64 * cols_vec; idx += 128) {
          const int rl = idx / cols_vec, c8 = idx - rl * cols_vec;
          const int qg = q0 + rl, kg = k0 + c8 * 8;
          cp_async16(sw128_off(b_sm, rl, c8), b_h + static_cast<long>(qg) * bias_ld + kg, (qg < L) && (kg < L));
        }
        cp_async_commit(); cp_async_wait<0>();
        named_sync(2 + w, 128);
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
      } else {
        const int qr0 = q0 + 16 * wi + g8, qr1 = qr0 + 8;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
          const int kc = k0 + 8 * i + 2 * t4;
          s[4 * i + 0] = (qr0 < L && kc < L) ? __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * bias_ld + kc)) : -INFINITY;
          s[4 * i + 1] = (qr0 < L && kc + 1 < L) ? __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * bias_ld + kc + 1)) : -INFINITY;
          s[4 * i + 2] = (qr1 < L && kc < L) ? __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * bias_ld + kc)) : -INFINITY;
          s[4 * i + 3] = (qr1 < L && kc + 1 < L) ? __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * bias_ld + kc + 1)) : -INFINITY;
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
      wg_commit(); wg_wait<0>();
      fence_regs(s); fence_regs(dp);

      const int qr0 = q0 + 16 * wi + g8, qr1 = qr0 + 8;
      const bool qok0 = (qr0 < L) && (!has_dead || mask_bit(s_mask, qr0));
      const bool qok1 = (qr1 < L) && (!has_dead || mask_bit(s_mask, qr1));
      const float ls0 = qok0 ? s_lse[qr0] : INFINITY, ls1 = qok1 ? s_lse[qr1] : INFINITY;
      const float dl0 = qok0 ? s_delta[qr0] : 0.f, dl1 = qok1 ? s_delta[qr1] : 0.f;
      const bool p_row0 = qok0 && isfin_fast(ls0), p_row1 = qok1 && isfin_fast(ls1);
      const bool ds_row0 = p_row0 && isfin_fast(dl0), ds_row1 = p_row1 && isfin_fast(dl1);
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
          if (dok && ds != 0.f)
            red_add_f32(db_h + static_cast<long>(is_r1 ? qr1 : qr0) * bias_ld + (k0 + kc0 + (is_c1 ? 1 : 0)), ds);
        }
      }
      // Step 1: store P -> ds_sm, run dV += P^T @ dO (reuses ds_sm later for dS*scale -> saves 16 KiB SMEM for 2 CTAs/SM!)
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2) {
        uint32_t p4[4] = {0u, 0u, 0u, 0u};
        if (2 * i2 < NI) {
          const int i = 2 * i2;
          p4[0] = pack2(s[4 * i + 0], s[4 * i + 1]); p4[1] = pack2(s[4 * i + 2], s[4 * i + 3]);
        }
        if (2 * i2 + 1 < NI) {
          const int i = 2 * i2 + 1;
          p4[2] = pack2(s[4 * i + 0], s[4 * i + 1]); p4[3] = pack2(s[4 * i + 2], s[4 * i + 3]);
        }
        stsm_x4(sw128_off(ds_sm, lrow, (2 * i2 + lcol8) & 7), p4[0], p4[1], p4[2], p4[3]);
      }
      fence_proxy_async();
      named_sync(2 + w, 128);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        if (kk < q_steps)
          mma_ss_n32<1, 1>(dv, desc_mn128(ds_sm + kk * 2048, 8192), desc_mn64(sdo_base + kk * 1024, 4096), 1u);
      }
      wg_commit(); wg_wait<0>(); fence_regs(dv);

      // Step 2: pack dS*scale -> ds_sm AND sa_reg, run dQ (RS) + dK (SS) in parallel!
      uint32_t sa_reg[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) sa_reg[i] = 0u;
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2) {
        uint32_t s4[4] = {0u, 0u, 0u, 0u};
        if (2 * i2 < NI) {
          const int i = 2 * i2;
          s4[0] = pack2(dp[4 * i + 0] * scale, dp[4 * i + 1] * scale);
          s4[1] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
          sa_reg[4 * i2 + 0] = s4[0]; sa_reg[4 * i2 + 1] = s4[1];
        }
        if (2 * i2 + 1 < NI) {
          const int i = 2 * i2 + 1;
          s4[2] = pack2(dp[4 * i + 0] * scale, dp[4 * i + 1] * scale);
          s4[3] = pack2(dp[4 * i + 2] * scale, dp[4 * i + 3] * scale);
          sa_reg[4 * i2 + 2] = s4[2]; sa_reg[4 * i2 + 3] = s4[3];
        }
        stsm_x4(sw128_off(ds_sm, lrow, (2 * i2 + lcol8) & 7), s4[0], s4[1], s4[2], s4[3]);
      }
      fence_proxy_async();
      named_sync(2 + w, 128);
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
        if (kk < q_steps)
          mma_ss_n32<1, 1>(dk, desc_mn128(ds_sm + kk * 2048, 8192), desc_mn64(sq_base + kk * 1024, 4096), 1u);
      }
      wg_commit(); wg_wait<0>(); fence_regs(dk); fence_regs(dq_tile);

      // Accumulate dQ into shared sDQ[208,32] FP32 (lockstep w=0 then w=1 via named_sync(1, 256)!)
      auto write_dq = [&](bool assign) __attribute__((always_inline)) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int rl = 16 * wi + g8 + 8 * hf;
          if (q0 + rl >= L) continue;
          float* rowp = dq_sm + (q0 + rl) * D + 2 * t4;
          if (assign) {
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
      };
      if (w == 0) write_dq(p_idx == 0);
      named_sync(1, 256);
      if (w == 1) write_dq(false);
      named_sync(1, 256);
    }

    const long rbase = row_b + k0 + 16 * wi + g8;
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

  run_pass(std::integral_constant<int, 64>{}, 0, w * 64);
  if (w == 0) run_pass(std::integral_constant<int, KN1_A>{}, 1, 128);
  else run_pass(std::integral_constant<int, KN1_B>{}, 1, 128 + KN1_A);

  // Write accumulated dQ[0..L-1] (BF16) cleanly!
  for (int idx = tid; idx < L * 8; idx += THREADS) {
    const int r = idx >> 3, c4 = (idx & 7) * 4;
    const bool rl = !has_dead || mask_bit(s_mask, r);
    const float4 v = *reinterpret_cast<const float4*>(dq_sm + r * D + c4);
    const uint2 pk = rl ? make_uint2(pack2(v.x, v.y), pack2(v.z, v.w)) : make_uint2(0u, 0u);
    *reinterpret_cast<uint2*>(DQ_OUT + (row_b + r) * C + h * D + c4) = pk;
  }
}

// ===========================================================================
// V2-4: PERSISTENT W4-PINNED B1 (384 thr, W4 pinned 128 KiB, plain store!)
//   - Mirrors W4-1A flat_hb (34.1 us!) + kills seed/reduce_add atomic!
//   - Dead-row-safe where(live_pair, vjp + (ADD_RES?dY:0) + (ADD_DZ?dz_in:0), 0)
// ===========================================================================
namespace w8_b1p {
constexpr int BM = 128, NX = 2, NR = 2;
constexpr int XT = BM * C, HT = BM * 64, THREADS = 384;
constexpr int SMEM = (4 * C * C + NR * HT + NX * XT) * 2 + (NH + 1) * C * 4 + 256;
static_assert(SMEM <= kMaxSmem, "w8_b1p smem");
}  // namespace w8_b1p

template <bool ADD_RES, bool ADD_DZ, bool SEEDED = false>
__global__ void __launch_bounds__(w8_b1p::THREADS, 1) w8_b1_flat_p_kernel(
    int L, int bias_ld, int T, int nchunks, int ntiles, float eps, int tr,
    const __grid_constant__ CUtensorMap tma_d0,
    const __grid_constant__ CUtensorMap tma_d1,
    const __grid_constant__ CUtensorMap tma_d2,
    const __grid_constant__ CUtensorMap tma_d3,
    const __grid_constant__ CUtensorMap tma_x,
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_p,
    const bf* __restrict__ DY_RAW,
    const bf* __restrict__ DZ_IN_RAW,
    const float* __restrict__ DB,
    const float* __restrict__ WB,
    const float* __restrict__ LNW,
    const uint8_t* __restrict__ MASK) {
  using namespace w8_b1p;
  extern __shared__ __align__(1024) unsigned char raw[];
  constexpr uint32_t kWeightBytes = static_cast<uint32_t>(4 * C * C * 2);
  constexpr uint32_t kResBytes = static_cast<uint32_t>(NR * HT * 2);
  constexpr uint32_t kXBytes = static_cast<uint32_t>(NX * XT * 2);
  constexpr uint32_t kParamBytes = static_cast<uint32_t>((NH + 1) * C * 4);
  const uint32_t sW = sa(raw);
  const uint32_t sR = sW + kWeightBytes;
  const uint32_t sX = sR + kResBytes;
  const uint32_t sP = sX + kXBytes;
  const uint32_t bar0 = sP + kParamBytes;
  float* prm = reinterpret_cast<float*>(raw + kWeightBytes + kResBytes + kXBytes);
  const uint32_t wf = bar0;
  auto xf = [&](int slot) { return bar0 + 8u * static_cast<uint32_t>(1 + slot); };
  auto xe = [&](int slot) { return bar0 + 8u * static_cast<uint32_t>(1 + NX + slot); };
  auto rf = [&](int slot) { return bar0 + 8u * static_cast<uint32_t>(1 + 2 * NX + slot); };
  auto re = [&](int slot) { return bar0 + 8u * static_cast<uint32_t>(1 + 2 * NX + NR + slot); };
  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int lane = tid & 31;
  for (int idx = tid; idx < (NH + 1) * C; idx += THREADS) {
    prm[idx] = (idx < NH * C) ? __ldg(WB + idx) : __ldg(LNW + idx - NH * C);
  }
  if (tid == 0) {
    uint64_t* bar_ptr = reinterpret_cast<uint64_t*>(raw + (bar0 - sW));
    bar_init(bar_ptr, 1);
    for (int st = 0; st < NX; ++st) {
      bar_init(bar_ptr + 1 + st, 1);
      bar_init(bar_ptr + 1 + NX + st, 8);
    }
    for (int st = 0; st < NR; ++st) {
      bar_init(bar_ptr + 1 + 2 * NX + st, 1);
      bar_init(bar_ptr + 1 + 2 * NX + NR + st, 2);
    }
    bar_init_fence();
  }
  __syncthreads();
  tc2::trunk::l2_pdl::pdl_wait();
  const int cpr = (L + 63) >> 6;
  auto decode_b1t = [&](int t, int& cid0, int& cid1, bool& has1) {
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
  const int n_full_b1 = nchunks >> 1, wf_b1 = n_full_b1 / static_cast<int>(gridDim.x);
  const int tp_b1 = n_full_b1 - wf_b1 * static_cast<int>(gridDim.x);
  const int ntasks_b1 = (tp_b1 > 0 && tp_b1 <= (static_cast<int>(gridDim.x) >> 1))
                            ? (wf_b1 * static_cast<int>(gridDim.x) + 2 * tp_b1 + (nchunks & 1))
                            : ntiles;
  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      const CUtensorMap* dm[4] = {&tma_d0, &tma_d1, &tma_d2, &tma_d3};
      for (int a = 0; a < 4; ++a) prefetch_map(dm[a]);
      prefetch_map(&tma_w);
      prefetch_map(&tma_x);
      prefetch_map(&tma_p);
      expect_tx(wf, static_cast<uint32_t>(4 * C * C * 2));
      for (int nb = 0; nb < 2; ++nb) {
        for (int kh = 0; kh < 2; ++kh) {
          load_2d(&tma_w, sW + static_cast<uint32_t>((kh * 4 * C + nb * 256) * 128), wf, kh * 64, nb * 256);
        }
      }
      int xs = 0, xph = 0, rs = 0, rph = 0;
      for (int t = blockIdx.x; t < ntasks_b1; t += gridDim.x) {
        int c0, c1; bool h1; decode_b1t(t, c0, c1, h1);
        const int kk_n = h1 ? 2 : 1;
        wait(xe(xs), xph ^ 1);
        expect_tx(xf(xs), (h1 ? XT : (XT / 2)) * 2);
        for (int k = 0; k < kk_n; ++k) {
          const int cid = k ? c1 : c0;
          if (tr) {
            const int ik = cid / cpr, jk = (cid - ik * cpr) * 64;
            for (int kh = 0; kh < 2; ++kh)
              load_4d(&tma_x, sX + (xs * XT + kh * BM * 64 + k * 64 * 64) * 2, xf(xs), kh * 64, jk, ik, 0);
          } else {
            const int r0 = cid * 64;
            for (int kh = 0; kh < 2; ++kh)
              load_2d(&tma_x, sX + (xs * XT + kh * BM * 64 + k * 64 * 64) * 2, xf(xs), kh * 64, r0);
          }
        }
        xs += 1;
        if (xs == NX) { xs = 0; xph ^= 1; }
        for (int a = 0; a < 4; ++a) {
          for (int kh = 0; kh < 2; ++kh) {
            wait(re(rs), rph ^ 1);
            expect_tx(rf(rs), (h1 ? HT : (HT / 2)) * 2);
            for (int k = 0; k < kk_n; ++k) {
              const int cid = k ? c1 : c0;
              if (tr) {
                const int ik = cid / cpr, jk = (cid - ik * cpr) * 64;
                load_3d_ef(dm[a], sR + rs * HT * 2 + k * 64 * 128, rf(rs), kh * 64, jk, ik);
              } else {
                const int r0 = cid * 64;
                load_2d_ef(dm[a], sR + rs * HT * 2 + k * 64 * 128, rf(rs), kh * 64, r0);
              }
            }
            if (++rs == NR) { rs = 0; rph ^= 1; }
          }
        }
      }
    }
    return;
  }
  reg_alloc<232>();
  const int w = wg - 1, Tt = tid - 128 * wg, wi = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  wait(wf, 0);
  int xs = 0, xph = 0, rs = 0, rph = 0, prev_xs = -1;
  bool prev_store = false;
  for (int t = blockIdx.x; t < ntasks_b1; t += gridDim.x) {
    int c0, c1; bool h1; decode_b1t(t, c0, c1, h1);
    const bool valid_w = (w == 0) || h1;
    if (!valid_w) {
#pragma unroll
      for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          wait(rf(rs), rph);
          named_sync(3 + w, 128);
          if (Tt == 0) arrive(re(rs));
          if (++rs == NR) { rs = 0; rph ^= 1; }
        }
      if (prev_xs >= 0) {
        if (prev_store && Tt == 0) bulk_wait_read<0>();
        named_sync(3 + w, 128);
        if (lane == 0) arrive(xe(prev_xs));
      }
      wait(xf(xs), xph);
      prev_store = false;
      prev_xs = xs;
      if (++xs == NX) { xs = 0; xph ^= 1; }
      continue;
    }
    const int cid_c = (w == 0) ? c0 : c1;
    const int r0_w = cid_c * 64;
    const int i0_c = tr ? (cid_c / cpr) : (r0_w / L);
    const int j0_c = tr ? ((cid_c - i0_c * cpr) * 64) : (r0_w - i0_c * L);
    const int split_c = tr ? 64 : (L - j0_c);
    auto coord_of = [&](int loc, int& ic, int& jc, bool& inb) {
      const bool wr_ = (loc >= split_c);
      ic = i0_c + (wr_ ? 1 : 0);
      jc = wr_ ? (loc - split_c) : (j0_c + loc);
      inb = tr ? (jc < L) : (r0_w + loc < T);
    };
    const int loc0 = 16 * wi + g8, loc1 = loc0 + 8;
    int ic0, jc0, ic1, jc1; bool inb0, inb1;
    coord_of(loc0, ic0, jc0, inb0);
    coord_of(loc1, ic1, jc1, inb1);
    const bool rl0 = valid_w && inb0 && ((MASK == nullptr) || (__ldg(MASK + ic0) != 0 && __ldg(MASK + jc0) != 0));
    const bool rl1 = valid_w && inb1 && ((MASK == nullptr) || (__ldg(MASK + ic1) != 0 && __ldg(MASK + jc1) != 0));
    float dbv[2][NH];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const bool ok = hf ? rl1 : rl0;
      const int ic = hf ? ic1 : ic0, jc = hf ? jc1 : jc0;
#pragma unroll
      for (int h = 0; h < NH; ++h)
        dbv[hf][h] = ok ? __ldg(DB + (static_cast<long>(h) * L + ic) * bias_ld + jc) : 0.f;
    }
    float gy[64];
    for (int step = 0; step < 8; ++step) {
      const int a = step >> 1;
      const int kh = step & 1;
      wait(rf(rs), rph);
      const uint32_t dt = sR + rs * HT * 2 + 64 * w * 128;
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t w_desc = desc_mn128(sW + (a * C + kh * 64 + 16 * kk) * 128, 4 * C * 128);
        mma_ss_n128<0, 1>(gy, desc_k128(dt + kk * 32), w_desc, (step | kk) ? 1u : 0u);
      }
      wg_commit(); wg_wait<0>(); fence_regs(gy);
      fence_proxy_async();
      named_sync(3 + w, 128);
      if (Tt == 0) arrive(re(rs));
      rs += 1;
      if (rs == NR) { rs = 0; rph ^= 1; }
    }
    if (prev_xs >= 0) {
      if (prev_store && Tt == 0) bulk_wait_read<0>();
      named_sync(3 + w, 128);
      if (lane == 0) arrive(xe(prev_xs));
    }
#pragma unroll
    for (int sub = 0; sub < 16; ++sub) {
      const int ch = 8 * sub + 2 * t4;
#pragma unroll
      for (int head_idx = 0; head_idx < NH; ++head_idx) {
        const float2 w_pair = *reinterpret_cast<const float2*>(prm + head_idx * C + ch);
        gy[4 * sub + 0] = fmaf(dbv[0][head_idx], w_pair.x, gy[4 * sub + 0]);
        gy[4 * sub + 1] = fmaf(dbv[0][head_idx], w_pair.y, gy[4 * sub + 1]);
        gy[4 * sub + 2] = fmaf(dbv[1][head_idx], w_pair.x, gy[4 * sub + 2]);
        gy[4 * sub + 3] = fmaf(dbv[1][head_idx], w_pair.y, gy[4 * sub + 3]);
      }
    }
    const uint32_t xst = sX + xs * XT * 2;
    wait(xf(xs), xph);
    auto chunk = [&](int tile_col) {
      const uint32_t panel_off = static_cast<uint32_t>(tile_col >> 3) * (BM * 128u);
      const uint32_t swz_col = static_cast<uint32_t>((tile_col & 7) ^ (lrow & 7)) << 4;
      return xst + panel_off + static_cast<uint32_t>(lrow) * 128u + swz_col;
    };
    uint32_t xa[8][4];
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) ldsm_x4(chunk(2 * grp + lcol8), xa[grp]);
    float sx[2] = {0.f, 0.f};
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
#pragma unroll
      for (int slot = 0; slot < 4; ++slot) {
        const float2 xv = bf2f(xa[grp][slot]);
        sx[slot & 1] += xv.x + xv.y;
      }
    }
    const float mu[2] = {quad_sum(sx[0]) * (1.f / C), quad_sum(sx[1]) * (1.f / C)};
    float rs_[2], m1[2], m2[2];
    ln_bwd_stats_from_frag_128(xa, t4, prm + NH * C, eps, mu, rs_, gy, m1, m2);
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
      uint32_t dx_pk[4];
#pragma unroll
      for (int slot = 0; slot < 4; ++slot) {
        const int sub = 2 * grp + (slot >> 1);
        const int row_sel = slot & 1;
        if (!(row_sel ? rl1 : rl0)) {
          dx_pk[slot] = 0u;
          continue;
        }
        const float2 x_pair = bf2f(xa[grp][slot]);
        const float xh0 = (x_pair.x - mu[row_sel]) * rs_[row_sel];
        const float xh1 = (x_pair.y - mu[row_sel]) * rs_[row_sel];
        const float dx0 = rs_[row_sel] * (gy[4 * sub + 2 * row_sel] - m1[row_sel] - xh0 * m2[row_sel]);
        const float dx1 = rs_[row_sel] * (gy[4 * sub + 2 * row_sel + 1] - m1[row_sel] - xh1 * m2[row_sel]);
        dx_pk[slot] = pack2(dx0, dx1);
      }
      stsm_x4(chunk(2 * grp + lcol8), dx_pk[0], dx_pk[1], dx_pk[2], dx_pk[3]);
    }
    if constexpr (!SEEDED && (ADD_RES || ADD_DZ)) {
      named_sync(3 + w, 128);
      const int sp_ = tr ? 64 : (L - j0_c);
      auto add_bf2 = [](uint32_t a, uint32_t b) {
        uint32_t r;
        asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
        return r;
      };
      for (int idx = Tt; idx < 64 * 16; idx += 128) {
        const int rl = idx >> 4, c16 = idx & 15;
        const bool wr_ = (rl >= sp_);
        const int ic = i0_c + (wr_ ? 1 : 0);
        const int jc = wr_ ? (rl - sp_) : (j0_c + rl);
        const bool inb = tr ? (jc < L) : (r0_w + rl < T);
        const bool live = valid_w && inb && ((MASK == nullptr) || (__ldg(MASK + ic) != 0 && __ldg(MASK + jc) != 0));
        if (!live) continue;
        const uint32_t addr = xst + (c16 >> 3) * BM * 128 + (64 * w + rl) * 128 + (((c16 & 7) ^ (rl & 7)) << 4);
        uint4* sp = reinterpret_cast<uint4*>(raw + (addr - sW));
        uint4 ov = *sp;
        const long pr = tr ? (static_cast<long>(jc) * L + ic) : static_cast<long>(r0_w + rl);
        if constexpr (ADD_RES) {
          const uint4 dv = __ldg(reinterpret_cast<const uint4*>(DY_RAW + pr * C + c16 * 8));
          ov.x = add_bf2(ov.x, dv.x); ov.y = add_bf2(ov.y, dv.y);
          ov.z = add_bf2(ov.z, dv.z); ov.w = add_bf2(ov.w, dv.w);
        }
        if constexpr (ADD_DZ) {
          const uint4 zv = __ldg(reinterpret_cast<const uint4*>(DZ_IN_RAW + pr * C + c16 * 8));
          ov.x = add_bf2(ov.x, zv.x); ov.y = add_bf2(ov.y, zv.y);
          ov.z = add_bf2(ov.z, zv.z); ov.w = add_bf2(ov.w, zv.w);
        }
        *sp = ov;
      }
    }
    fence_proxy_async();
    named_sync(3 + w, 128);
    prev_store = false;
    if (valid_w && Tt == 0) {
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t src = xst + kh * BM * 128 + 64 * w * 128;
        if constexpr (SEEDED) {
          if (tr) reduce_add_4d(&tma_p, src, kh * 64, j0_c, i0_c, 0);
          else reduce_add_2d(&tma_p, src, kh * 64, r0_w);
        } else {
          if (tr) store_4d(&tma_p, src, kh * 64, j0_c, i0_c, 0);
          else store_2d(&tma_p, src, kh * 64, r0_w);
        }
      }
      bulk_commit();
      prev_store = true;
    }
    prev_xs = xs;
    if (++xs == NX) { xs = 0; xph ^= 1; }
  }
  if (prev_xs >= 0) {
    if (prev_store && Tt == 0) bulk_wait_read<0>();
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe(prev_xs));
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// ===========================================================================
// V4: KR=4 DOUBLE-BUFFERED sDB BACKWARD CORE + INLINE KT_TAIL (ZERO ktail!)
//   - 4 rows/CTA (2 rows/WG) -> 4x fewer B loads & dBias atomics than 1-row,
// ===========================================================================
// V6 FAST B2 (L in [128, 256]):
//   - w8_b2_kr2_turbo_kernel<QT_TAIL>: Proven W4-1A KR=2, BK=64, BQ=64, NS=4
//     overlapped S+dP and dV+dK+dQ (0 spills, exact lse_ld/bias_ld, 16B-aligned
//     L=195 lb) + DOUBLE-BUFFERED sDB[2] (tid==32) + DOUBLE-BUFFERED sDQ[2][2]
//     async TMA reduce_add_3d (tid==64, ZERO warp red_bf16x2 atomics in WGs!).
//   - w8_b2_ktail_tc_kernel<NT>: Clean-sheet m16n8k16 tail kernel for L=193..208
//     (NT=8 @ MIN_BLK=4, NT=16 @ MIN_BLK=3) with bias_ld/lse_ld & NaN/dead safety.
// ===========================================================================
namespace w8_kr2 {
constexpr int KR = 2, BK = 64, BQ = 64, NS = 4, THREADS = 384;
constexpr int QT = BQ * D, KT = BK * D, BT = BQ * BK;
constexpr int KV_BUF = KR * 2 * KT * 2;                           // 16 KiB
constexpr int STG = BT * 2 + KR * (2 * QT * 2 + 2 * BQ * 4);      // 25 KiB
constexpr int DS_BYTES = 2 * BT * 2;                              // 16 KiB
constexpr int DB_BYTES = 64 * 64 * 4;                             // 16 KiB
constexpr int DQ_SLOT = KR * QT * 2;                              // 8 KiB (2 rows x [64,32] bf16)
constexpr int OFF_KV = 0;
constexpr int OFF_DB = OFF_KV + 2 * KV_BUF;                       // 32 KiB
constexpr int OFF_DS = OFF_DB + 2 * DB_BYTES;                     // 64 KiB
constexpr int OFF_DQ = OFF_DS + DS_BYTES;                         // 80 KiB
constexpr int OFF_S  = OFF_DQ + 2 * DQ_SLOT;                      // 96 KiB
constexpr int OFF_BAR = OFF_S + NS * STG;                         // 196 KiB
constexpr int SMEM = OFF_BAR + 2048;                              // 198 KiB <= 227 KiB!
static_assert((OFF_DB % 1024) == 0 && (OFF_DS % 1024) == 0 && (OFF_DQ % 1024) == 0 &&
                  (OFF_S % 1024) == 0 && (OFF_BAR % 1024) == 0 && SMEM <= kMaxSmem,
              "w8_kr2 smem/align");
}  // namespace w8_kr2

template <int QT_TAIL>
__global__ void __launch_bounds__(w8_kr2::THREADS, 1) w8_b2_kr2_turbo_kernel(
    int L, int bias_ld, int lse_ld, int kt_used, int qs_total, int ntasks,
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
    const uint8_t* __restrict__ MASK_U8,
    bf* __restrict__ DK,
    bf* __restrict__ DV) {
  using namespace w8_kr2;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  const uint32_t sKV = sBase + OFF_KV;
  const uint32_t sDB0 = sBase + OFF_DB;
  const uint32_t sDS = sBase + OFF_DS;
  const uint32_t sDQ0 = sBase + OFF_DQ;
  const uint32_t sS = sBase + OFF_S;
  const uint32_t bar0 = sBase + OFF_BAR;

  auto sK = [&](int ks, int r) { return sKV + ks * KV_BUF + r * 2 * KT * 2; };
  auto sV = [&](int ks, int r) { return sK(ks, r) + KT * 2; };
  auto sDB = [&](int d) { return sDB0 + static_cast<uint32_t>(d) * DB_BYTES; };
  auto sDQ = [&](int d, int r) { return sDQ0 + static_cast<uint32_t>(d) * DQ_SLOT + r * QT * 2; };
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sQr = [&](int s, int r) { return sS + s * STG + BT * 2 + r * (2 * QT * 2 + 2 * BQ * 4); };
  auto sDr = [&](int s, int r) { return sQr(s, r) + QT * 2; };
  auto sLr = [&](int s, int r) { return sQr(s, r) + 2 * QT * 2; };
  auto sDSw = [&](int w) { return sDS + w * BT * 2; };
  tc2::trunk::l2_pdl::pdl_wait();

  // Barrier slots (26 x 8 B = 208 B < 256 B):
  // 0..1 kvf, 2..3 kve, 4..7 sf, 8..11 se,
  // 12..13 dbx, 14..15 dbf, 16..17 dbe,
  // 18..21 dqf(d*2+w), 22..25 dqe(d*2+w)
  auto kvf = [&](int ks) { return bar0 + 8u * ks; };
  auto kve = [&](int ks) { return bar0 + 8u * (2 + ks); };
  auto sf  = [&](int s)  { return bar0 + 8u * (4 + s); };
  auto se  = [&](int s)  { return bar0 + 8u * (8 + s); };
  auto dbx = [&](int d)  { return bar0 + 8u * (12 + d); };
  auto dbf = [&](int d)  { return bar0 + 8u * (14 + d); };
  auto dbe = [&](int d)  { return bar0 + 8u * (16 + d); };
  auto dqf = [&](int d, int w) { return bar0 + 8u * (18 + d * 2 + w); };
  auto dqe = [&](int d, int w) { return bar0 + 8u * (22 + d * 2 + w); };

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + (bar0 - sBase) + 256u);
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    for (int k = 0; k < 2; ++k) { bar_init(bars + k, 1); bar_init(bars + 2 + k, 8); }
    for (int k = 0; k < NS; ++k) { bar_init(bars + 4 + k, 1); bar_init(bars + 8 + k, 8); }
    for (int d = 0; d < 2; ++d) {
      bar_init(bars + 12 + d, 4);
      bar_init(bars + 14 + d, 4);
      bar_init(bars + 16 + d, 1);
      bar_init(bars + 18 + d * 2 + 0, 1);
      bar_init(bars + 18 + d * 2 + 1, 1);
      bar_init(bars + 22 + d * 2 + 0, 1);
      bar_init(bars + 22 + d * 2 + 1, 1);
    }
    bar_init_fence();
  }
  init_mask_bits(s_m, L, MASK_U8, tid);
  __syncthreads();

  auto decode = [&](int t, int& h, int& kt, int& g) {
    kt = t % kt_used;
    const int rr = t / kt_used;
    h = rr % NH;
    g = rr / NH;
  };
  const bool has_dead = (s_m[kMaskWords] != 0u);

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_q); prefetch_map(&tma_d); prefetch_map(&tma_k);
      prefetch_map(&tma_v); prefetch_map(&tma_b); prefetch_map(&tma_db); prefetch_map(&tma_dq);
      int lt = 0, st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x), ++lt) {
        int h, kt, g; decode(t, h, kt, g);
        const int ks = lt & 1, kph = (lt >> 1) & 1;
        wait(kve(ks), kph ^ 1);
        expect_tx(kvf(ks), KV_BUF);
        for (int r = 0; r < KR; ++r) {
          const int n = min(g * KR + r, L - 1);
          load_3d_ef(&tma_k, sK(ks, r), kvf(ks), h * D, kt * BK, n);
          load_3d_ef(&tma_v, sV(ks, r), kvf(ks), h * D, kt * BK, n);
        }
        for (int s = 0; s < qs_total; ++s) {
          wait(se(st), ph ^ 1);
          const int qlen = min(BQ, L - s * BQ);
          const uint32_t lb = static_cast<uint32_t>(((qlen + 3) & ~3) * 4);
          expect_tx(sf(st), BT * 2 + KR * (2 * QT * 2 + 2 * lb));
          load_3d(&tma_b, sBias(st), sf(st), kt * BK, s * BQ, h);
          for (int r = 0; r < KR; ++r) {
            const int n = min(g * KR + r, L - 1);
            load_3d(&tma_q, sQr(st, r), sf(st), h * D, s * BQ, n);
            load_3d(&tma_d, sDr(st, r), sf(st), h * D, s * BQ, n);
            if (lb > 0) {
              const long li = (static_cast<long>(n) * NH + h) * lse_ld + s * BQ;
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
          const int ds = u & 1, dph = (u >> 1) & 1;
          wait(dbf(ds), dph);
          const uint32_t db_base = sDB(ds);
          reduce_add_3d(&tma_db, db_base, kt * BK, s * BQ, h);
          if (two_k) reduce_add_3d(&tma_db, db_base + 64 * 128, kt * BK + 32, s * BQ, h);
          bulk_commit();
          bulk_wait_read<0>();
          arrive(dbe(ds));
        }
      }
    } else if (tid == 64) {
      int u = 0;
      for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x)) {
        int h, kt, g; decode(t, h, kt, g);
        const int n0 = g * KR + 0, n1 = g * KR + 1;
        const bool rl0 = (n0 < L) && (!has_dead || mask_bit(s_m, n0));
        const bool rl1 = (n1 < L) && (!has_dead || mask_bit(s_m, n1));
        for (int s = 0; s < qs_total; ++s, ++u) {
          const int ds = u & 1, dph = (u >> 1) & 1;
          wait(dqf(ds, 0), dph);
          wait(dqf(ds, 1), dph);
          if (rl0 || rl1) {
            if (rl0) reduce_add_3d(&tma_dq, sDQ(ds, 0), h * D, s * BQ, n0);
            if (rl1) reduce_add_3d(&tma_dq, sDQ(ds, 1), h * D, s * BQ, n1);
            bulk_commit();
            bulk_wait_read<0>();
          }
          arrive(dqe(ds, 0));
          arrive(dqe(ds, 1));
        }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const int st_r = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), st_c8 = lane >> 4;
  const uint32_t dsw_base = sDSw(w);
  int st = 0, ph = 0, dbu = 0, lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x), ++lt) {
    int h, kt, g; decode(t, h, kt, g);
    const int ks = lt & 1, kph = (lt >> 1) & 1;
    const int n = g * KR + w;
    const bool live = (n < L);
    const bool rl_n = live && (!has_dead || mask_bit(s_m, n));
    const int kv_valid = min(BK, L - kt * BK);
    const int k_steps = (kv_valid + 15) >> 4;
    const int k_base_t = 16 * wi + g8;
    const bool k_ok0 = (k_base_t < kv_valid), k_ok1 = (k_base_t + 8 < kv_valid);
    const uint32_t sk = sK(ks, w), sv = sV(ks, w);
    float dk[16], dv[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { dk[i] = 0.f; dv[i] = 0.f; }
    wait(kvf(ks), kph);
    if (__builtin_expect(has_dead, 0)) {
      sanitize_tile64(raw + (sk - sBase), rl_n ? s_m[2 * kt] : 0u, rl_n ? s_m[2 * kt + 1] : 0u, T);
      sanitize_tile64(raw + (sv - sBase), rl_n ? s_m[2 * kt] : 0u, rl_n ? s_m[2 * kt + 1] : 0u, T);
      fence_proxy_async();
      named_sync(3 + w, 128);
    }

    for (int s = 0; s < qs_total; ++s, ++dbu) {
      const int q_valid = min(BQ, L - s * BQ);
      const bool is_qtail = (QT_TAIL > 0) && (s == qs_total - 1);
      const int ds = dbu & 1, dph = (dbu >> 1) & 1;
      const uint32_t db_base = sDB(ds), dq_base = sDQ(ds, w);
      wait(sf(st), ph);
      const uint32_t bt = sBias(st), sq = sQr(st, w), sd = sDr(st, w), sl = sLr(st, w);
      if (__builtin_expect(has_dead, 0)) {
        sanitize_tile64(raw + (sq - sBase), rl_n ? s_m[2 * s] : 0u, rl_n ? s_m[2 * s + 1] : 0u, T);
        sanitize_tile64(raw + (sd - sBase), rl_n ? s_m[2 * s] : 0u, rl_n ? s_m[2 * s + 1] : 0u, T);
        fence_proxy_async();
        named_sync(3 + w, 128);
      }

      if constexpr (QT_TAIL > 0) {
        if (is_qtail) {
          constexpr int NT = QT_TAIL, NE = NT / 2, NI = NT / 8, NI2 = (NT + 15) / 16;
          float st_[NE], dp[NE];
          load_bias_tile_transposed_f32<NI2, NT>(bt, tq, tch, st_);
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
          wg_commit(); wg_wait<0>();
          fence_regs(st_); fence_regs(dp);
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = (c0 < q_valid) ? lds64f(sl + c0 * 4) : make_float2(0.f, 0.f);
            const float2 dl = (c0 < q_valid) ? lds64f(sl + BQ * 4 + c0 * 4) : make_float2(0.f, 0.f);
            const bool b0 = rl_n && (c0 < q_valid) && isfin_fast(ls.x);
            const bool b1 = rl_n && (c0 + 1 < q_valid) && isfin_fast(ls.y);
            const bool dl0 = isfin_fast(dl.x), dl1 = isfin_fast(dl.y);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool p_ok = ((e & 2) ? k_ok1 : k_ok0) && ((e & 1) ? b1 : b0);
              const bool ds_ok = p_ok && ((e & 1) ? dl1 : dl0);
              const float p = p_ok ? ex2f(fmaf(st_[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st_[4 * i + e] = p;
              dp[4 * i + e] = ds_ok ? (p * (dp[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
          if (__builtin_expect(has_dead, 0)) {
            const uint32_t km0 = rl_n ? s_m[2 * kt] : 0u, km1 = rl_n ? s_m[2 * kt + 1] : 0u;
            const uint32_t qm0 = rl_n ? s_m[2 * s] : 0u, qm1 = rl_n ? s_m[2 * s + 1] : 0u;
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
          if (w == 1) wait(dbe(ds), dph ^ 1);
          else wait(dbx(ds), dph);
#pragma unroll
          for (int i = 0; i < NI; ++i) {
            const int q0 = 8 * i + 2 * t4;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int k = 16 * wi + g8 + 8 * hf;
              const int half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
              const uint32_t addr0 = db_base + half * (64 * 128) + q0 * 128 + ((ck ^ (q0 & 7)) << 4) + kl;
              const uint32_t addr1 = db_base + half * (64 * 128) + (q0 + 1) * 128 + ((ck ^ ((q0 + 1) & 7)) << 4) + kl;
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
          if (lane == 0) arrive(w == 1 ? dbx(ds) : dbf(ds));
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
            if (kk < k_steps)
              mma_ss_n32<1, 1>(dq_tile, desc_mn128(dsw_base + kk * 2048, BT * 2),
                               desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
          }
          wg_commit(); wg_wait<0>();
          fence_regs(dk); fence_regs(dv); fence_regs(dq_tile);
          fence_proxy_async();
          __syncwarp();
          if (lane == 0) arrive(se(st));
          if (++st == NS) { st = 0; ph ^= 1; }
          wait(dqe(ds, w), dph ^ 1);
          if (rl_n) {
            // For stmatrix m8n8.x4: r0,r2 -> rows 0..7 (g8); r1,r3 -> rows 8..15 (g8+8)
            const int q_r0 = s * BQ + 16 * wi + g8, q_r1 = q_r0 + 8;
            const bool qv0 = (q_r0 < L) && (!has_dead || mask_bit(s_m, q_r0));
            const bool qv1 = (q_r1 < L) && (!has_dead || mask_bit(s_m, q_r1));
#pragma unroll
            for (int i2 = 0; i2 < 2; ++i2) {
              stsm_x4(dq_base + st_r * 64 + (((2 * i2 + st_c8) ^ ((st_r >> 1) & 3)) << 4),
                      qv0 ? pack2(dq_tile[8 * i2 + 0], dq_tile[8 * i2 + 1]) : 0u,
                      qv1 ? pack2(dq_tile[8 * i2 + 2], dq_tile[8 * i2 + 3]) : 0u,
                      qv0 ? pack2(dq_tile[8 * i2 + 4], dq_tile[8 * i2 + 5]) : 0u,
                      qv1 ? pack2(dq_tile[8 * i2 + 6], dq_tile[8 * i2 + 7]) : 0u);
            }
            fence_proxy_async();
          }
          named_sync(3 + w, 128);
          if (T == 0) arrive(dqf(ds, w));
          continue;
        }
      }

      // Full 64x64 tile (exact W4-1A overlapped S+dP & dV+dK+dQ + double-buffered sDB & TMA sDQ!)
      float st_[32], dp[32];
      load_bias_tile_transposed_f32<4, 64>(bt, tq, tch, st_);
      wg_fence();
      mma_ss_n64<0, 0>(st_, desc_k64(sk), desc_k64(sq), 1u);
      mma_ss_n64<0, 0>(st_, desc_k64(sk + 32), desc_k64(sq + 32), 1u);
      mma_ss_n64<0, 0>(dp, desc_k64(sv), desc_k64(sd), 0u);
      mma_ss_n64<0, 0>(dp, desc_k64(sv + 32), desc_k64(sd + 32), 1u);
      wg_commit(); wg_wait<0>();
      fence_regs(st_); fence_regs(dp);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = 8 * i + 2 * t4;
        const float2 ls = (c0 < q_valid) ? lds64f(sl + c0 * 4) : make_float2(0.f, 0.f);
        const float2 dl = (c0 < q_valid) ? lds64f(sl + BQ * 4 + c0 * 4) : make_float2(0.f, 0.f);
        const bool b0 = rl_n && (c0 < q_valid) && isfin_fast(ls.x);
        const bool b1 = rl_n && (c0 + 1 < q_valid) && isfin_fast(ls.y);
        const bool dl0 = isfin_fast(dl.x), dl1 = isfin_fast(dl.y);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const bool p_ok = ((e & 2) ? k_ok1 : k_ok0) && ((e & 1) ? b1 : b0);
          const bool ds_ok = p_ok && ((e & 1) ? dl1 : dl0);
          const float p = p_ok ? ex2f(fmaf(st_[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
          st_[4 * i + e] = p;
          dp[4 * i + e] = ds_ok ? (p * (dp[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
        }
      }
      if (__builtin_expect(has_dead, 0)) {
        const uint32_t km0 = rl_n ? s_m[2 * kt] : 0u, km1 = rl_n ? s_m[2 * kt + 1] : 0u;
        const uint32_t qm0 = rl_n ? s_m[2 * s] : 0u, qm1 = rl_n ? s_m[2 * s + 1] : 0u;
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
      if (w == 1) wait(dbe(ds), dph ^ 1);
      else wait(dbx(ds), dph);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q0 = 8 * i + 2 * t4;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int k = 16 * wi + g8 + 8 * hf;
          const int half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
          const uint32_t addr0 = db_base + half * (64 * 128) + q0 * 128 + ((ck ^ (q0 & 7)) << 4) + kl;
          const uint32_t addr1 = db_base + half * (64 * 128) + (q0 + 1) * 128 + ((ck ^ ((q0 + 1) & 7)) << 4) + kl;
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
      if (lane == 0) arrive(w == 1 ? dbx(ds) : dbf(ds));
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
      const int q_steps = (QT_TAIL == 0) ? 4 : ((q_valid + 15) >> 4);
      float dq_tile[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) dq_tile[i] = 0.f;
      if constexpr (QT_TAIL == 0) {
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint32_t a_p[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
          const uint32_t a_s[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
          mma_rs_n32<1>(dv, a_p, desc_mn64(sd + kk * 1024, QT * 2), 1u);
          mma_rs_n32<1>(dk, a_s, desc_mn64(sq + kk * 1024, QT * 2), 1u);
        }
        wg_commit();
        fence_proxy_async();
        named_sync(3 + w, 128);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_ss_n32<1, 1>(dq_tile, desc_mn128(dsw_base + kk * 2048, BT * 2),
                           desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
        wg_commit(); wg_wait<0>();
      } else {
        fence_proxy_async();
        named_sync(3 + w, 128);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          if (kk < q_steps) {
            const uint32_t a_p[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
            const uint32_t a_s[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
            mma_rs_n32<1>(dv, a_p, desc_mn64(sd + kk * 1024, QT * 2), 1u);
            mma_rs_n32<1>(dk, a_s, desc_mn64(sq + kk * 1024, QT * 2), 1u);
          }
          if (kk < k_steps)
            mma_ss_n32<1, 1>(dq_tile, desc_mn128(dsw_base + kk * 2048, BT * 2),
                             desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
        }
        wg_commit(); wg_wait<0>();
      }
      fence_regs(dk); fence_regs(dv); fence_regs(dq_tile);
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(se(st));
      if (++st == NS) { st = 0; ph ^= 1; }
      wait(dqe(ds, w), dph ^ 1);
      if (rl_n) {
        const int q_r0 = s * BQ + 16 * wi + g8, q_r1 = q_r0 + 8;
        const bool qv0 = (q_r0 < L) && (!has_dead || mask_bit(s_m, q_r0));
        const bool qv1 = (q_r1 < L) && (!has_dead || mask_bit(s_m, q_r1));
#pragma unroll
        for (int i2 = 0; i2 < 2; ++i2) {
          stsm_x4(dq_base + st_r * 64 + (((2 * i2 + st_c8) ^ ((st_r >> 1) & 3)) << 4),
                  qv0 ? pack2(dq_tile[8 * i2 + 0], dq_tile[8 * i2 + 1]) : 0u,
                  qv1 ? pack2(dq_tile[8 * i2 + 2], dq_tile[8 * i2 + 3]) : 0u,
                  qv0 ? pack2(dq_tile[8 * i2 + 4], dq_tile[8 * i2 + 5]) : 0u,
                  qv1 ? pack2(dq_tile[8 * i2 + 6], dq_tile[8 * i2 + 7]) : 0u);
        }
        fence_proxy_async();
      }
      named_sync(3 + w, 128);
      if (T == 0) arrive(dqf(ds, w));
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
  if (threadIdx.x == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// ===========================================================================
// H2B: ZERO-ATOMIC (g, h) B2 KERNEL FOR L in [128, 256]
//   - 1 CTA owns (g, h) across all kt -> 392 CTAs @ L=195 (2.97 waves = 99% fill!)
//   - sDQ_all [2][4][64,32] bf16 (32 KiB) kept 100% on-chip ->
//       ZERO cudaMemsetAsync(dq_ws, 0), ZERO dq_ws atomics!
//   - 214 KiB <= 227 KiB (NS=4 preserved!), 0 B register spills.
// ===========================================================================
namespace w8_kr2_gh {
constexpr int KR = 2, BK = 64, BQ = 64, NS = 4, QS_MAX = 4, THREADS = 384;
constexpr int QT = BQ * D, KT = BK * D, BT = BQ * BK;
constexpr int KV_BUF = KR * 2 * KT * 2;                           // 16 KiB
constexpr int STG = BT * 2 + KR * (2 * QT * 2 + 2 * BQ * 4);      // 25 KiB
constexpr int DS_BYTES = 2 * BT * 2;                              // 16 KiB
constexpr int DB_BYTES = 64 * 64 * 4;                             // 16 KiB
constexpr int DQ_TILE = QT * 2;                                   // 4 KiB
constexpr int DQ_ALL = KR * QS_MAX * DQ_TILE;                     // 32 KiB
constexpr int OFF_KV = 0;
constexpr int OFF_DB = OFF_KV + 2 * KV_BUF;                       // 32 KiB
constexpr int OFF_DS = OFF_DB + 2 * DB_BYTES;                     // 64 KiB
constexpr int OFF_DQ = OFF_DS + DS_BYTES;                         // 80 KiB
constexpr int OFF_S  = OFF_DQ + DQ_ALL;                           // 112 KiB
constexpr int OFF_BAR = OFF_S + NS * STG;                         // 212 KiB
constexpr int SMEM = OFF_BAR + 2048;                              // 214 KiB <= 227 KiB!
static_assert(SMEM == 219136 && SMEM <= kMaxSmem, "w8_kr2_gh smem");
}  // namespace w8_kr2_gh

template <int QT_TAIL>
__global__ void __launch_bounds__(w8_kr2_gh::THREADS, 1) w8_b2_kr2_gh_kernel(
    int L, int bias_ld, int lse_ld, int kt_used, int qs_total, int ntasks,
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
    const uint8_t* __restrict__ MASK_U8,
    bf* __restrict__ DK,
    bf* __restrict__ DV) {
  using namespace w8_kr2_gh;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  const uint32_t sKV = sBase + OFF_KV;
  const uint32_t sDB0 = sBase + OFF_DB;
  const uint32_t sDS = sBase + OFF_DS;
  const uint32_t sDQ0 = sBase + OFF_DQ;
  const uint32_t sS = sBase + OFF_S;
  const uint32_t bar0 = sBase + OFF_BAR;

  auto sK = [&](int ks, int r) { return sKV + ks * KV_BUF + r * 2 * KT * 2; };
  auto sV = [&](int ks, int r) { return sK(ks, r) + KT * 2; };
  auto sDB = [&](int d) { return sDB0 + static_cast<uint32_t>(d) * DB_BYTES; };
  auto sDQ_w = [&](int r, int s) { return sDQ0 + static_cast<uint32_t>(r * QS_MAX + s) * DQ_TILE; };
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sQr = [&](int s, int r) { return sS + s * STG + BT * 2 + r * (2 * QT * 2 + 2 * BQ * 4); };
  auto sDr = [&](int s, int r) { return sQr(s, r) + QT * 2; };
  auto sLr = [&](int s, int r) { return sQr(s, r) + 2 * QT * 2; };
  auto sDSw = [&](int w) { return sDS + w * BT * 2; };

  auto kvf = [&](int ks) { return bar0 + 8u * ks; };
  auto kve = [&](int ks) { return bar0 + 8u * (2 + ks); };
  auto sf  = [&](int s)  { return bar0 + 8u * (4 + s); };
  auto se  = [&](int s)  { return bar0 + 8u * (8 + s); };
  auto dbx = [&](int d)  { return bar0 + 8u * (12 + d); };
  auto dbf = [&](int d)  { return bar0 + 8u * (14 + d); };
  auto dbe = [&](int d)  { return bar0 + 8u * (16 + d); };

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + OFF_BAR + 256u);
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + OFF_BAR);
    for (int k = 0; k < 2; ++k) { bar_init(bars + k, 1); bar_init(bars + 2 + k, 8); }
    for (int k = 0; k < NS; ++k) { bar_init(bars + 4 + k, 1); bar_init(bars + 8 + k, 8); }
    for (int d = 0; d < 2; ++d) {
      bar_init(bars + 12 + d, 4);
      bar_init(bars + 14 + d, 4);
      bar_init(bars + 16 + d, 1);
    }
    bar_init_fence();
  }
  init_mask_bits(s_m, L, MASK_U8, tid);
  __syncthreads();

  auto decode_gh = [&](int t, int& h, int& g) {
    h = t % NH;
    g = t / NH;
  };
  const bool has_dead = (s_m[kMaskWords] != 0u);

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_q); prefetch_map(&tma_d); prefetch_map(&tma_k);
      prefetch_map(&tma_v); prefetch_map(&tma_b); prefetch_map(&tma_db); prefetch_map(&tma_dq);
      int lt = 0, st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x)) {
        int h, g; decode_gh(t, h, g);
        for (int kt = 0; kt < kt_used; ++kt, ++lt) {
          const int ks = lt & 1, kph = (lt >> 1) & 1;
          wait(kve(ks), kph ^ 1);
          expect_tx(kvf(ks), KV_BUF);
          for (int r = 0; r < KR; ++r) {
            const int n = min(g * KR + r, L - 1);
            load_3d_ef(&tma_k, sK(ks, r), kvf(ks), h * D, kt * BK, n);
            load_3d_ef(&tma_v, sV(ks, r), kvf(ks), h * D, kt * BK, n);
          }
          for (int s = 0; s < qs_total; ++s) {
            wait(se(st), ph ^ 1);
            const int qlen = min(BQ, L - s * BQ);
            const uint32_t lb = static_cast<uint32_t>(((qlen + 3) & ~3) * 4);
            expect_tx(sf(st), BT * 2 + KR * (2 * QT * 2 + 2 * lb));
            load_3d(&tma_b, sBias(st), sf(st), kt * BK, s * BQ, h);
            for (int r = 0; r < KR; ++r) {
              const int n = min(g * KR + r, L - 1);
              load_3d(&tma_q, sQr(st, r), sf(st), h * D, s * BQ, n);
              load_3d(&tma_d, sDr(st, r), sf(st), h * D, s * BQ, n);
              if (lb > 0) {
                const long li = (static_cast<long>(n) * NH + h) * lse_ld + s * BQ;
                load_1d_bulk(sLr(st, r), LSE + li, lb, sf(st));
                load_1d_bulk(sLr(st, r) + BQ * 4, DELTA + li, lb, sf(st));
              }
            }
            if (++st == NS) { st = 0; ph ^= 1; }
          }
        }
      }
    } else if (tid == 32) {
      int u = 0;
      for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x)) {
        int h, g; decode_gh(t, h, g);
        (void)g;
        for (int kt = 0; kt < kt_used; ++kt) {
          const int two_k = (min(BK, L - kt * BK) > 32) ? 1 : 0;
          for (int s = 0; s < qs_total; ++s, ++u) {
            const int ds = u & 1, dph = (u >> 1) & 1;
            wait(dbf(ds), dph);
            const uint32_t db_base = sDB(ds);
            reduce_add_3d(&tma_db, db_base, kt * BK, s * BQ, h);
            if (two_k) reduce_add_3d(&tma_db, db_base + 64 * 128, kt * BK + 32, s * BQ, h);
            bulk_commit();
            bulk_wait_read<0>();
            arrive(dbe(ds));
          }
        }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  int dbu = 0, lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x)) {
    const bool rl_n = ([&] {
      int hh, gg; decode_gh(t, hh, gg);
      const int nn = gg * KR + w;
      return (nn < L) && (!has_dead || mask_bit(s_m, nn));
    })();
    if (t > static_cast<int>(blockIdx.x)) {
      if (T == 0) bulk_wait_read<0>();
      named_sync(3 + w, 128);
    }
    for (int kt = 0; kt < kt_used; ++kt, ++lt) {
      const uint32_t sk = sK(lt & 1, w), sv = sV(lt & 1, w);
      float dk[16], dv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) { dk[i] = 0.f; dv[i] = 0.f; }
      wait(kvf(lt & 1), (lt >> 1) & 1);
      if (__builtin_expect(has_dead, 0)) {
        sanitize_tile64(raw + (sk - sBase), rl_n ? s_m[2 * kt] : 0u, rl_n ? s_m[2 * kt + 1] : 0u, T);
        sanitize_tile64(raw + (sv - sBase), rl_n ? s_m[2 * kt] : 0u, rl_n ? s_m[2 * kt + 1] : 0u, T);
        fence_proxy_async();
        named_sync(3 + w, 128);
      }

      for (int s = 0; s < qs_total; ++s, ++dbu) {
        const int kv_valid = min(BK, L - kt * BK);
        const int k_steps = (kv_valid + 15) >> 4;
        const int k_base_t = 16 * wi + g8;
        const bool k_ok0 = (k_base_t < kv_valid), k_ok1 = (k_base_t + 8 < kv_valid);
        const int q_valid = min(BQ, L - s * BQ);
        const bool is_qtail = (QT_TAIL > 0) && (s == qs_total - 1);
        const int ds = dbu & 1, dph = (dbu >> 1) & 1;
        const uint32_t db_base = sDB(ds);
        const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
        wait(sf(dbu & 3), (dbu >> 2) & 1);
        const uint32_t bt = sBias(dbu & 3), sq = sQr(dbu & 3, w), sd = sDr(dbu & 3, w), sl = sLr(dbu & 3, w);
        if (__builtin_expect(has_dead, 0)) {
          sanitize_tile64(raw + (sq - sBase), rl_n ? s_m[2 * s] : 0u, rl_n ? s_m[2 * s + 1] : 0u, T);
          sanitize_tile64(raw + (sd - sBase), rl_n ? s_m[2 * s] : 0u, rl_n ? s_m[2 * s + 1] : 0u, T);
          fence_proxy_async();
          named_sync(3 + w, 128);
        }
        auto flush_dq = [&](const float dq_tile[16]) __attribute__((always_inline)) {
          // Accumulate dq_tile into on-chip sDQ_all(w, s) — ZERO dq_ws memset, ZERO dq_ws atomics!
          const int sr = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), sc8 = lane >> 4;
          const int q_r0 = s * BQ + 16 * wi + g8, q_r1 = q_r0 + 8;
          const bool qv0 = rl_n && (q_r0 < L) && (!has_dead || mask_bit(s_m, q_r0));
          const bool qv1 = rl_n && (q_r1 < L) && (!has_dead || mask_bit(s_m, q_r1));
          const uint32_t dq_base = sDQ_w(w, s);
          if (kt == 0) {
#pragma unroll
            for (int i2 = 0; i2 < 2; ++i2) {
              stsm_x4(dq_base + sr * 64 + (((2 * i2 + sc8) ^ ((sr >> 1) & 3)) << 4),
                      qv0 ? pack2(dq_tile[8 * i2 + 0], dq_tile[8 * i2 + 1]) : 0u,
                      qv1 ? pack2(dq_tile[8 * i2 + 2], dq_tile[8 * i2 + 3]) : 0u,
                      qv0 ? pack2(dq_tile[8 * i2 + 4], dq_tile[8 * i2 + 5]) : 0u,
                      qv1 ? pack2(dq_tile[8 * i2 + 6], dq_tile[8 * i2 + 7]) : 0u);
            }
          } else if (rl_n) {
#pragma unroll
            for (int i2 = 0; i2 < 2; ++i2) {
              const uint32_t addr = dq_base + sr * 64 + (((2 * i2 + sc8) ^ ((sr >> 1) & 3)) << 4);
              uint32_t old[4];
              ldsm_x4(addr, old);
              const float2 o0 = bf2f(old[0]), o1 = bf2f(old[1]), o2 = bf2f(old[2]), o3 = bf2f(old[3]);
              stsm_x4(addr,
                      qv0 ? pack2(o0.x + dq_tile[8 * i2 + 0], o0.y + dq_tile[8 * i2 + 1]) : 0u,
                      qv1 ? pack2(o1.x + dq_tile[8 * i2 + 2], o1.y + dq_tile[8 * i2 + 3]) : 0u,
                      qv0 ? pack2(o2.x + dq_tile[8 * i2 + 4], o2.y + dq_tile[8 * i2 + 5]) : 0u,
                      qv1 ? pack2(o3.x + dq_tile[8 * i2 + 6], o3.y + dq_tile[8 * i2 + 7]) : 0u);
            }
          }
          if (kt == kt_used - 1) {
            fence_proxy_async();
            named_sync(3 + w, 128);
            if (T == 0) {
              int hh, gg; decode_gh(t, hh, gg);
              if (gg * KR + w < L) {
                store_3d(&tma_dq, dq_base, hh * D, s * BQ, gg * KR + w);
                bulk_commit();
              }
            }
          }
        };

        if constexpr (QT_TAIL > 0) {
          if (is_qtail) {
            constexpr int NT = QT_TAIL, NE = NT / 2, NI = NT / 8, NI2 = (NT + 15) / 16;
            float st_[NE], dp[NE];
            load_bias_tile_transposed_f32<NI2, NT>(bt, tq, tch, st_);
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
            wg_commit(); wg_wait<0>();
            fence_regs(st_); fence_regs(dp);
#pragma unroll
            for (int i = 0; i < NI; ++i) {
              const int c0 = 8 * i + 2 * t4;
              const float2 ls = (c0 < q_valid) ? lds64f(sl + c0 * 4) : make_float2(0.f, 0.f);
              const float2 dl = (c0 < q_valid) ? lds64f(sl + BQ * 4 + c0 * 4) : make_float2(0.f, 0.f);
              const bool b0 = rl_n && (c0 < q_valid) && isfin_fast(ls.x);
              const bool b1 = rl_n && (c0 + 1 < q_valid) && isfin_fast(ls.y);
              const bool dl0 = isfin_fast(dl.x), dl1 = isfin_fast(dl.y);
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const bool p_ok = ((e & 2) ? k_ok1 : k_ok0) && ((e & 1) ? b1 : b0);
                const bool ds_ok = p_ok && ((e & 1) ? dl1 : dl0);
                const float p = p_ok ? ex2f(fmaf(st_[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
                st_[4 * i + e] = p;
                dp[4 * i + e] = ds_ok ? (p * (dp[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
              }
            }
            if (__builtin_expect(has_dead, 0)) {
              const uint32_t km0 = rl_n ? s_m[2 * kt] : 0u, km1 = rl_n ? s_m[2 * kt + 1] : 0u;
              const uint32_t qm0 = rl_n ? s_m[2 * s] : 0u, qm1 = rl_n ? s_m[2 * s + 1] : 0u;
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
                  if (!(((e & 2) ? kk1 : kk0) && ((e & 1) ? q1 : q0))) { st_[4 * i + e] = 0.f; dp[4 * i + e] = 0.f; }
                }
              }
            }
            if (w == 1) wait(dbe(ds), dph ^ 1); else wait(dbx(ds), dph);
#pragma unroll
            for (int i = 0; i < NI; ++i) {
              const int q0 = 8 * i + 2 * t4;
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                const int k = 16 * wi + g8 + 8 * hf;
                const int half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
                const uint32_t addr0 = db_base + half * (64 * 128) + q0 * 128 + ((ck ^ (q0 & 7)) << 4) + kl;
                const uint32_t addr1 = db_base + half * (64 * 128) + (q0 + 1) * 128 + ((ck ^ ((q0 + 1) & 7)) << 4) + kl;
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
            if (lane == 0) arrive(w == 1 ? dbx(ds) : dbf(ds));
            uint32_t pa[4] = {0u, 0u, 0u, 0u}, sa_[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int i = 0; i < NT / 4; ++i) {
              pa[i] = pack2(st_[2 * i], st_[2 * i + 1]);
              sa_[i] = pack2(dp[2 * i] * scale, dp[2 * i + 1] * scale);
            }
            const int sr = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), sc8 = lane >> 4;
            stsm_x4(sDSw(w) + sr * 128 + ((sc8 ^ (sr & 7)) << 4), sa_[0], sa_[1], sa_[2], sa_[3]);
            fence_proxy_async();
            named_sync(3 + w, 128);
            float dq_tile[16];
            wg_fence();
            mma_rs_n32<1>(dv, pa, desc_mn64(sd, QT * 2), 1u);
            mma_rs_n32<1>(dk, sa_, desc_mn64(sq, QT * 2), 1u);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              if (kk < k_steps)
                mma_ss_n32<1, 1>(dq_tile, desc_mn128(sDSw(w) + kk * 2048, BT * 2),
                                 desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
            }
            wg_commit(); wg_wait<0>();
            fence_regs(dk); fence_regs(dv); fence_regs(dq_tile);
            fence_proxy_async();
            __syncwarp();
            if (lane == 0) arrive(se(dbu & 3));
            flush_dq(dq_tile);
          }
        }
        if (!(QT_TAIL > 0 && is_qtail)) {
          float st_[32], dp[32];
          load_bias_tile_transposed_f32<4, 64>(bt, tq, tch, st_);
          wg_fence();
          mma_ss_n64<0, 0>(st_, desc_k64(sk), desc_k64(sq), 1u);
          mma_ss_n64<0, 0>(st_, desc_k64(sk + 32), desc_k64(sq + 32), 1u);
          mma_ss_n64<0, 0>(dp, desc_k64(sv), desc_k64(sd), 0u);
          mma_ss_n64<0, 0>(dp, desc_k64(sv + 32), desc_k64(sd + 32), 1u);
          wg_commit(); wg_wait<0>();
          fence_regs(st_); fence_regs(dp);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = 8 * i + 2 * t4;
            const float2 ls = (c0 < q_valid) ? lds64f(sl + c0 * 4) : make_float2(0.f, 0.f);
            const float2 dl = (c0 < q_valid) ? lds64f(sl + BQ * 4 + c0 * 4) : make_float2(0.f, 0.f);
            const bool b0 = rl_n && (c0 < q_valid) && isfin_fast(ls.x);
            const bool b1 = rl_n && (c0 + 1 < q_valid) && isfin_fast(ls.y);
            const bool dl0 = isfin_fast(dl.x), dl1 = isfin_fast(dl.y);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const bool p_ok = ((e & 2) ? k_ok1 : k_ok0) && ((e & 1) ? b1 : b0);
              const bool ds_ok = p_ok && ((e & 1) ? dl1 : dl0);
              const float p = p_ok ? ex2f(fmaf(st_[4 * i + e], scl, -((e & 1) ? ls.y : ls.x))) : 0.f;
              st_[4 * i + e] = p;
              dp[4 * i + e] = ds_ok ? (p * (dp[4 * i + e] - ((e & 1) ? dl.y : dl.x))) : 0.f;
            }
          }
          if (__builtin_expect(has_dead, 0)) {
            const uint32_t km0 = rl_n ? s_m[2 * kt] : 0u, km1 = rl_n ? s_m[2 * kt + 1] : 0u;
            const uint32_t qm0 = rl_n ? s_m[2 * s] : 0u, qm1 = rl_n ? s_m[2 * s + 1] : 0u;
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
                if (!(((e & 2) ? kk1 : kk0) && ((e & 1) ? q1 : q0))) { st_[4 * i + e] = 0.f; dp[4 * i + e] = 0.f; }
              }
            }
          }
          if (w == 1) wait(dbe(ds), dph ^ 1); else wait(dbx(ds), dph);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int q0 = 8 * i + 2 * t4;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int k = 16 * wi + g8 + 8 * hf;
              const int half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
              const uint32_t addr0 = db_base + half * (64 * 128) + q0 * 128 + ((ck ^ (q0 & 7)) << 4) + kl;
              const uint32_t addr1 = db_base + half * (64 * 128) + (q0 + 1) * 128 + ((ck ^ ((q0 + 1) & 7)) << 4) + kl;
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
          if (lane == 0) arrive(w == 1 ? dbx(ds) : dbf(ds));
          uint32_t pa[16], sa_[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            pa[i] = pack2(st_[2 * i], st_[2 * i + 1]);
            sa_[i] = pack2(dp[2 * i] * scale, dp[2 * i + 1] * scale);
          }
          const int sr = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), sc8 = lane >> 4;
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            stsm_x4(sDSw(w) + sr * 128 + (((2 * kk + sc8) ^ (sr & 7)) << 4),
                    sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]);
          const int q_steps = (QT_TAIL == 0) ? 4 : ((q_valid + 15) >> 4);
          float dq_tile[16];
          if constexpr (QT_TAIL == 0) {
            wg_fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              const uint32_t a_p[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
              const uint32_t a_s[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
              mma_rs_n32<1>(dv, a_p, desc_mn64(sd + kk * 1024, QT * 2), 1u);
              mma_rs_n32<1>(dk, a_s, desc_mn64(sq + kk * 1024, QT * 2), 1u);
            }
            wg_commit();
            fence_proxy_async();
            named_sync(3 + w, 128);
            wg_fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
              mma_ss_n32<1, 1>(dq_tile, desc_mn128(sDSw(w) + kk * 2048, BT * 2),
                               desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
            wg_commit(); wg_wait<0>();
          } else {
            wg_fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              if (kk < q_steps) {
                const uint32_t a_p[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
                const uint32_t a_s[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
                mma_rs_n32<1>(dv, a_p, desc_mn64(sd + kk * 1024, QT * 2), 1u);
                mma_rs_n32<1>(dk, a_s, desc_mn64(sq + kk * 1024, QT * 2), 1u);
              }
            }
            wg_commit();
            fence_proxy_async();
            named_sync(3 + w, 128);
            wg_fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              if (kk < k_steps)
                mma_ss_n32<1, 1>(dq_tile, desc_mn128(sDSw(w) + kk * 2048, BT * 2),
                                 desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
            }
            wg_commit(); wg_wait<0>();
          }
          fence_regs(dk); fence_regs(dv); fence_regs(dq_tile);
          fence_proxy_async();
          __syncwarp();
          if (lane == 0) arrive(se(dbu & 3));
          flush_dq(dq_tile);
        }
      }
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(kve(lt & 1));
      int h, g; decode_gh(t, h, g);
      const int n = g * KR + w;
      if (n >= L) continue;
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
  if (T == 0) bulk_wait_read<0>();
}

// Companion exact Q_tail kernel for L=193..200 (NT=8) and L=201..208 (NT=16).
// Covers q in [192..L), k in [0..192). 100% disjoint on dB (plain store);
// additive via red_bf16x2 on dK/dV [0..192); plain store on dQ [192..L).
// 6 warps own k0 = 0, 32, 64, 96, 128, 160 simultaneously (ZERO k0 loop!).
template <int NT>
__global__ void __launch_bounds__(256, 2) w8_b2_qtail_tc_kernel(
    int L, int bias_ld, int dbias_ld, int lse_ld, float scl, float scale,
    const bf* __restrict__ Q, const bf* __restrict__ DO,
    const bf* __restrict__ K, const bf* __restrict__ V,
    const bf* __restrict__ B, const float* __restrict__ LSE, const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK,
    float* __restrict__ DB, bf* __restrict__ DQ, bf* __restrict__ DK, bf* __restrict__ DV) {
  static_assert(NT == 8 || NT == 16, "NT");
  constexpr int Q0_TAIL = 192, NKW = 6;
  __shared__ bf sQ[NT * D];
  __shared__ bf sDO[NT * D];
  __shared__ float sLS[NT], sDL[NT];
  __shared__ float sRedDQ[NKW][NT * D];
  __shared__ bf sPw[NKW][32 * 16];
  __shared__ bf sSw[NKW][32 * 16];
  const int tid = threadIdx.x, wi = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int idx_nh = blockIdx.x;
  const int n = idx_nh / NH, h = idx_nh % NH;
  const int tv = L - Q0_TAIL;
  const bool n_ok = (MASK == nullptr) || (__ldg(MASK + n) != 0);
  if (!n_ok) return;
  for (int i = tid; i < NT * (D / 8); i += 256) {
    const int r = i >> 2, c8 = i & 3;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u), ov = make_uint4(0u, 0u, 0u, 0u);
    if (r < tv && (MASK == nullptr || __ldg(MASK + Q0_TAIL + r) != 0)) {
      const long off = (static_cast<long>(n) * L + Q0_TAIL + r) * C + h * D + c8 * 8;
      qv = *reinterpret_cast<const uint4*>(Q + off);
      ov = *reinterpret_cast<const uint4*>(DO + off);
    }
    *reinterpret_cast<uint4*>(sQ + r * D + c8 * 8) = qv;
    *reinterpret_cast<uint4*>(sDO + r * D + c8 * 8) = ov;
  }
  if (tid < NT) {
    const int qg = Q0_TAIL + tid;
    const bool ok = (tid < tv) && (MASK == nullptr || __ldg(MASK + qg) != 0);
    sLS[tid] = ok ? __ldg(LSE + (static_cast<long>(n) * NH + h) * lse_ld + qg) : INFINITY;
    sDL[tid] = ok ? __ldg(DELTA + (static_cast<long>(n) * NH + h) * lse_ld + qg) : 0.f;
  }
  __syncthreads();
  if (wi < NKW) {
    const int k0_w = wi * 32;
    const int qr0 = Q0_TAIL + g8, qr1 = qr0 + 8;
    const bool qok0 = (g8 < tv) && (MASK == nullptr || __ldg(MASK + qr0) != 0) && isfin_fast(sLS[g8]);
    const bool qok1 = (NT == 16) && (g8 + 8 < tv) && (MASK == nullptr || __ldg(MASK + qr1) != 0) && isfin_fast(sLS[g8 + 8]);
    const float ls0 = qok0 ? sLS[g8] : INFINITY, ls1 = qok1 ? sLS[g8 + 8] : INFINITY;
    const float dl0 = qok0 ? sDL[g8] : 0.f, dl1 = qok1 ? sDL[g8 + 8] : 0.f;
    const bool dok0 = qok0 && isfin_fast(dl0), dok1 = qok1 && isfin_fast(dl1);
    uint32_t qa[2][4], oa[2][4];
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const int d0 = kb * 16 + 2 * t4;
      qa[kb][0] = qok0 ? *reinterpret_cast<const uint32_t*>(sQ + g8 * D + d0) : 0u;
      qa[kb][1] = qok1 ? *reinterpret_cast<const uint32_t*>(sQ + (g8 + 8) * D + d0) : 0u;
      qa[kb][2] = qok0 ? *reinterpret_cast<const uint32_t*>(sQ + g8 * D + d0 + 8) : 0u;
      qa[kb][3] = qok1 ? *reinterpret_cast<const uint32_t*>(sQ + (g8 + 8) * D + d0 + 8) : 0u;
      oa[kb][0] = qok0 ? *reinterpret_cast<const uint32_t*>(sDO + g8 * D + d0) : 0u;
      oa[kb][1] = qok1 ? *reinterpret_cast<const uint32_t*>(sDO + (g8 + 8) * D + d0) : 0u;
      oa[kb][2] = qok0 ? *reinterpret_cast<const uint32_t*>(sDO + g8 * D + d0 + 8) : 0u;
      oa[kb][3] = qok1 ? *reinterpret_cast<const uint32_t*>(sDO + (g8 + 8) * D + d0 + 8) : 0u;
    }
    const bf* b_h = B + static_cast<long>(h) * L * bias_ld;
    float* db_h = DB + static_cast<long>(h) * L * dbias_ld;
    float dqt[4][4];
#pragma unroll
    for (int d8 = 0; d8 < 4; ++d8) dqt[d8][0] = dqt[d8][1] = dqt[d8][2] = dqt[d8][3] = 0.f;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int kl = ni * 8, kc0 = k0_w + kl + 2 * t4;
      const bool kok0 = (MASK == nullptr) || (__ldg(MASK + kc0) != 0);
      const bool kok1 = (MASK == nullptr) || (__ldg(MASK + kc0 + 1) != 0);
      float sc[4] = {0.f, 0.f, 0.f, 0.f}, dp[4] = {0.f, 0.f, 0.f, 0.f};
      if (qok0 && kok0) sc[0] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * bias_ld + kc0));
      if (qok0 && kok1) sc[1] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * bias_ld + kc0 + 1));
      if (qok1 && kok0) sc[2] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * bias_ld + kc0));
      if (qok1 && kok1) sc[3] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * bias_ld + kc0 + 1));
      const int kr = k0_w + kl + g8;
      const bool rk_ok = (MASK == nullptr) || (__ldg(MASK + kr) != 0);
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const int d0 = kb * 16 + 2 * t4;
        const long off = (static_cast<long>(n) * L + kr) * C + h * D + d0;
        const uint32_t kb2[2] = {rk_ok ? __ldg(reinterpret_cast<const uint32_t*>(K + off)) : 0u,
                                 rk_ok ? __ldg(reinterpret_cast<const uint32_t*>(K + off + 8)) : 0u};
        const uint32_t vb2[2] = {rk_ok ? __ldg(reinterpret_cast<const uint32_t*>(V + off)) : 0u,
                                 rk_ok ? __ldg(reinterpret_cast<const uint32_t*>(V + off + 8)) : 0u};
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
        if (dok && ds_raw != 0.f)
          db_h[static_cast<long>(is_q1 ? qr1 : qr0) * dbias_ld + kc0 + (is_k1 ? 1 : 0)] = ds_raw;
      }
      const uint32_t s_a[4] = {pack2(dsv[0], dsv[1]), pack2(dsv[2], dsv[3]), 0u, 0u};
#pragma unroll
      for (int d8 = 0; d8 < 4; ++d8) {
        const int dc = d8 * 8 + g8;
        const uint16_t k0_ = kok0 ? __ldg(reinterpret_cast<const uint16_t*>(K + (static_cast<long>(n) * L + kc0) * C + h * D + dc)) : 0u;
        const uint16_t k1_ = kok1 ? __ldg(reinterpret_cast<const uint16_t*>(K + (static_cast<long>(n) * L + kc0 + 1) * C + h * D + dc)) : 0u;
        const uint32_t kb2[2] = {static_cast<uint32_t>(k0_) | (static_cast<uint32_t>(k1_) << 16), 0u};
        mma_m16n8k16(dqt[d8], s_a, kb2);
      }
      sPw[wi][(kl + 2 * t4 + 0) * 16 + g8] = __float2bfloat16_rn(pv[0]);
      sPw[wi][(kl + 2 * t4 + 1) * 16 + g8] = __float2bfloat16_rn(pv[1]);
      sPw[wi][(kl + 2 * t4 + 0) * 16 + g8 + 8] = __float2bfloat16_rn(pv[2]);
      sPw[wi][(kl + 2 * t4 + 1) * 16 + g8 + 8] = __float2bfloat16_rn(pv[3]);
      sSw[wi][(kl + 2 * t4 + 0) * 16 + g8] = __float2bfloat16_rn(dsv[0]);
      sSw[wi][(kl + 2 * t4 + 1) * 16 + g8] = __float2bfloat16_rn(dsv[1]);
      sSw[wi][(kl + 2 * t4 + 0) * 16 + g8 + 8] = __float2bfloat16_rn(dsv[2]);
      sSw[wi][(kl + 2 * t4 + 1) * 16 + g8 + 8] = __float2bfloat16_rn(dsv[3]);
    }
    __syncwarp();
    // Write this warp's partial dQ into sRedDQ[wi]
#pragma unroll
    for (int d8 = 0; d8 < 4; ++d8) {
      const int d0 = d8 * 8 + 2 * t4;
      sRedDQ[wi][g8 * D + d0 + 0] = dqt[d8][0];
      sRedDQ[wi][g8 * D + d0 + 1] = dqt[d8][1];
      if constexpr (NT == 16) {
        sRedDQ[wi][(g8 + 8) * D + d0 + 0] = dqt[d8][2];
        sRedDQ[wi][(g8 + 8) * D + d0 + 1] = dqt[d8][3];
      }
    }
    // Disjoint dK/dV [k0_w .. k0_w+32): each warp accumulates across Q_tail [0..NT) and red_bf16x2s directly!
    const int k0_ = 2 * t4;
#pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
      const int kb_k = ki * 16;
      const bool rk0 = (MASK == nullptr) || (__ldg(MASK + k0_w + kb_k + g8) != 0);
      const bool rk1 = (MASK == nullptr) || (__ldg(MASK + k0_w + kb_k + g8 + 8) != 0);
      auto lp = [&](const bf* base, int r, int c) -> uint32_t {
        return *reinterpret_cast<const uint32_t*>(base + (kb_k + r) * 16 + c);
      };
      const uint32_t a_p[4] = {lp(sPw[wi], g8, k0_), lp(sPw[wi], g8 + 8, k0_),
                               lp(sPw[wi], g8, k0_ + 8), lp(sPw[wi], g8 + 8, k0_ + 8)};
      const uint32_t a_s[4] = {lp(sSw[wi], g8, k0_), lp(sSw[wi], g8 + 8, k0_),
                               lp(sSw[wi], g8, k0_ + 8), lp(sSw[wi], g8 + 8, k0_ + 8)};
#pragma unroll
      for (int d8 = 0; d8 < 4; ++d8) {
        const int dc = d8 * 8 + g8;
        auto lb = [&](const bf* base, int r) -> uint32_t {
          if (r >= NT) return 0u;
          const uint16_t lo = reinterpret_cast<const uint16_t*>(base)[r * D + dc];
          const uint16_t hi = (r + 1 < NT) ? reinterpret_cast<const uint16_t*>(base)[(r + 1) * D + dc] : 0u;
          return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
        };
        float dkw[4] = {0.f, 0.f, 0.f, 0.f}, dvw[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t b_q[2] = {lb(sQ, k0_), lb(sQ, k0_ + 8)};
        const uint32_t b_d[2] = {lb(sDO, k0_), lb(sDO, k0_ + 8)};
        mma_m16n8k16(dkw, a_s, b_q);
        mma_m16n8k16(dvw, a_p, b_d);
        const int d0 = d8 * 8 + 2 * t4;
        if (rk0) {
          const long o0 = (static_cast<long>(n) * L + k0_w + kb_k + g8) * C + h * D + d0;
          asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(DK + o0), "r"(pack2(dkw[0], dkw[1])) : "memory");
          asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(DV + o0), "r"(pack2(dvw[0], dvw[1])) : "memory");
        }
        if (rk1) {
          const long o1 = (static_cast<long>(n) * L + k0_w + kb_k + g8 + 8) * C + h * D + d0;
          asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(DK + o1), "r"(pack2(dkw[2], dkw[3])) : "memory");
          asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(DV + o1), "r"(pack2(dvw[2], dvw[3])) : "memory");
        }
      }
    }
  }
  __syncthreads();
  for (int idx = tid; idx < tv * (D / 2); idx += 256) {
    const int ql = idx >> 4, d2 = (idx & 15) * 2;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int ww = 0; ww < NKW; ++ww) {
      s0 += sRedDQ[ww][ql * D + d2 + 0];
      s1 += sRedDQ[ww][ql * D + d2 + 1];
    }
    *reinterpret_cast<uint32_t*>(DQ + (static_cast<long>(n) * L + Q0_TAIL + ql) * C + h * D + d2) = pack2(s0, s1);
  }
}

// Companion exact k_tail + corner backward kernel for any q0_tail (rem = L - q0_tail in [1..16]).
// Covers k in [q0_tail..L), q in [0..L) with bias_ld/lse_ld/dbias_ld and full NaN/dead safety.
template <int NT>
__global__ void __launch_bounds__(256, 2) w8_b2_ktail_tc_kernel(
    int L, int bias_ld, int dbias_ld, int lse_ld, float scl, float scale,
    const bf* __restrict__ Q, const bf* __restrict__ DO,
    const bf* __restrict__ K, const bf* __restrict__ V,
    const bf* __restrict__ B, const float* __restrict__ LSE, const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK,
    float* __restrict__ DB, bf* __restrict__ DQ, bf* __restrict__ DK, bf* __restrict__ DV,
    int q0_tail = 192) {
  static_assert(NT == 8 || NT == 16, "NT");
  constexpr int NW = 8;
  const int Q0_TAIL = q0_tail;
  __shared__ alignas(16) bf sK[NT * D];
  __shared__ alignas(16) bf sV[NT * D];
  __shared__ alignas(16) union {
    struct {
      bf q[NW][16 * D];
      bf o[NW][16 * D];
    } qo;
    float red[NW * NT * D];
  } sU;
  bf (&sQw)[NW][16 * D] = sU.qo.q;
  bf (&sOw)[NW][16 * D] = sU.qo.o;
  __shared__ bf sPw[NW][NT * 16];
  __shared__ bf sSw[NW][NT * 16];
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
  const bf* b_h = B + static_cast<long>(h) * L * bias_ld;
  float* db_h = DB + static_cast<long>(h) * L * dbias_ld;
  if (n_ok) {
    for (int q0 = wi * 16; q0 < L; q0 += NW * 16) {
      const int qr0 = q0 + g8, qr1 = qr0 + 8;
      bool qok0 = (qr0 < L) && (MASK == nullptr || __ldg(MASK + qr0) != 0);
      bool qok1 = (qr1 < L) && (MASK == nullptr || __ldg(MASK + qr1) != 0);
      const float ls0 = qok0 ? __ldg(LSE + (static_cast<long>(n) * NH + h) * lse_ld + qr0) : INFINITY;
      const float ls1 = qok1 ? __ldg(LSE + (static_cast<long>(n) * NH + h) * lse_ld + qr1) : INFINITY;
      const float dl0 = qok0 ? __ldg(DELTA + (static_cast<long>(n) * NH + h) * lse_ld + qr0) : 0.f;
      const float dl1 = qok1 ? __ldg(DELTA + (static_cast<long>(n) * NH + h) * lse_ld + qr1) : 0.f;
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
        const int k_base = ni * 8, kc0 = k_base + 2 * t4;
        const bool kok0 = (kc0 < tv) && (MASK == nullptr || __ldg(MASK + Q0_TAIL + kc0) != 0);
        const bool kok1 = (kc0 + 1 < tv) && (MASK == nullptr || __ldg(MASK + Q0_TAIL + kc0 + 1) != 0);
        float sc[4] = {0.f, 0.f, 0.f, 0.f}, dp[4] = {0.f, 0.f, 0.f, 0.f};
        if (qok0 && kok0) sc[0] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * bias_ld + Q0_TAIL + kc0));
        if (qok0 && kok1) sc[1] = __bfloat162float(__ldg(b_h + static_cast<long>(qr0) * bias_ld + Q0_TAIL + kc0 + 1));
        if (qok1 && kok0) sc[2] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * bias_ld + Q0_TAIL + kc0));
        if (qok1 && kok1) sc[3] = __bfloat162float(__ldg(b_h + static_cast<long>(qr1) * bias_ld + Q0_TAIL + kc0 + 1));
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          const int d0 = kb * 16 + 2 * t4, kr = k_base + g8;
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
            red_add_f32(db_h + static_cast<long>(is_q1 ? qr1 : qr0) * dbias_ld + Q0_TAIL + kc0 + (is_k1 ? 1 : 0), ds_raw);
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
      const int k0_ = 2 * t4;
      auto lp = [&](const bf* base, int r, int c) -> uint32_t {
        return (r < NT) ? *reinterpret_cast<const uint32_t*>(base + r * 16 + c) : 0u;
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
  float* sRed = sU.red;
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

// ===========================================================================
// ===========================================================================
// W10C-W8V2 R2-A: w8_f2f3_v2 (2 CTAs/SM, 256 thr, 100,352 B SMEM)
//   - Per-tile live mask: tile_has_dead = has_dead && ((km0 & km1) != 0xffffffffu)
//     (kills sanitize_tile64 + fence_proxy_async + named_sync + 16 mask branches on live tiles:
//      -10.1 us @ 195, -68.4 us @ 464, -174.2 us @ 624!)
//   - TAIL_N in {0,8,16,32,48,64} (decoupled from NO_QTAIL!)
//   - wg_wait<1>() PV(j-1) overlapped with bias(j) + QK(j) (zero redundant named_sync!)
//   - keep_u8 prefetched before F3 WGMMA (overlapped with mma_rs_n64!)
// ===========================================================================
namespace w8_f23_v2 {
constexpr int BM = 64, BN = 64, THREADS = 256;
constexpr int QT = BM * D, KVT = BN * D, BT = BM * BN, PT = BM * C, KV_STG = 2 * KVT;
constexpr int SMEM = (2 * 2 * KV_STG + 2 * 2 * BT + 2 * PT) * 2 + 2048;
static_assert(SMEM == 100352 && SMEM * 2 <= kMaxSmem, "w8_f23_v2 2 CTAs/SM smem");
}  // namespace w8_f23_v2

template <bool SAVE_O, bool SAVE_LSE, bool ADD_RES, bool HAS_DROP, bool EMIT_BIAS, int TAIL_N>
__global__ void __launch_bounds__(w8_f23_v2::THREADS, 2) w8_f2f3_v2_kernel(
    int L, int bias_ld, int bias_out_ld, int lse_ld, int qt_used, int nk_full, int tail_k,
    int tr, int dead_tail_skip, float scl, float eps_next, float inv_scale, int bias_out_tr,
    const __grid_constant__ CUtensorMap tma_q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_g,
    const __grid_constant__ CUtensorMap omap,
    const __grid_constant__ CUtensorMap womap,
    const __grid_constant__ CUtensorMap xmap,
    const __grid_constant__ CUtensorMap ymap,
    const bf* __restrict__ B_RAW,
    bf* __restrict__ O_RAW,
    bf* __restrict__ Y_RAW,
    float* __restrict__ LSE,
    const float* __restrict__ GB,
    const float* __restrict__ BO,
    const uint8_t* __restrict__ MASK,
    const uint8_t* __restrict__ KEEP_U8,
    const float* __restrict__ KR_PTR,
    const int* __restrict__ ANY_LIVE,
    const float* __restrict__ LNW_NEXT,
    const float* __restrict__ LNB_NEXT,
    const bf* __restrict__ WB16_NEXT,
    bf* __restrict__ BIAS_OUT) {
  using namespace w8_f23_v2;
  static_assert(TAIL_N == 0 || TAIL_N == 8 || TAIL_N == 16 || TAIL_N == 32 || TAIL_N == 48 || TAIL_N == 64,
                "w8_f2f3_v2 TAIL_N");
  constexpr bool HAS_TAIL = (TAIL_N > 0);
  const int nk_total = nk_full + (HAS_TAIL ? 1 : 0);
  const int qt = qt_used - 1 - (static_cast<int>(blockIdx.x) % qt_used);
  const int row_i = static_cast<int>(blockIdx.x) / qt_used;
  if (row_i >= L) return;

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  const uint32_t sKV = sBase;                         // 32 KiB
  const uint32_t sB  = sKV + 2 * 2 * KV_STG * 2;      // 32 KiB
  const uint32_t sOg = sB  + 2 * 2 * BT * 2;          // 16 KiB
  const uint32_t sOr = sOg + PT * 2;                  // 16 KiB (sQ staging)
  tc2::trunk::l2_pdl::pdl_wait();
  const uint32_t bar0 = sOr + PT * 2;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + (bar0 - sBase) + 256u);

  auto sK_ = [&](int w_, int st) { return sKV + (w_ * 2 + st) * KV_STG * 2; };
  auto sV_ = [&](int w_, int st) { return sK_(w_, st) + KVT * 2; };
  auto sB_ = [&](int w_, int st) { return sB  + (w_ * 2 + st) * BT * 2; };
  auto bkv = [&](int w_, int st) { return bar0 + 8u * (w_ * 2 + st); };
  auto bb  = [&](int w_, int st) { return bar0 + 8u * (4 + w_ * 2 + st); };
  auto bq_ = [&](int w_) { return bar0 + 8u * (8 + w_); };
  const uint32_t bepi = bar0 + 8u * 10;

  const int tid = threadIdx.x, w = tid >> 7, Tt = tid & 127;
  const int wi = Tt >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  const bool bias_tma_ok = ((bias_ld & 7) == 0);

  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    for (int i = 0; i < 11; ++i) bar_init(bars + i, 1);
    bar_init_fence();
  }
  init_mask_bits(s_m, L, MASK, tid);
  __syncthreads();

  const bool has_dead = (s_m[kMaskWords] != 0u);
  const bool row_live = !has_dead || mask_bit(s_m, row_i);
  const int all_dead = EMIT_BIAS ? ((ANY_LIVE != nullptr) ? ((*ANY_LIVE == 0) ? 1 : 0)
                                                          : ((s_m[kMaskWords + 1] == 0u) ? 1 : 0))
                                 : 0;

  if (__builtin_expect(!row_live, 0)) {
    const int q_base = qt * BM;
    for (int idx = tid; idx < BM * (C / 4); idx += THREADS) {
      const int rl = idx / (C / 4), c4 = (idx - rl * (C / 4)) * 4;
      const int qg = q_base + rl;
      if (qg < L) {
        const long zrow = tr ? (static_cast<long>(qg) * L + row_i) : (static_cast<long>(row_i) * L + qg);
        *reinterpret_cast<uint2*>(Y_RAW + zrow * C + c4) = make_uint2(0u, 0u);
        if constexpr (SAVE_O)
          *reinterpret_cast<uint2*>(O_RAW + (static_cast<long>(row_i) * L + qg) * C + c4) = make_uint2(0u, 0u);
      }
    }
    if constexpr (SAVE_LSE) {
      for (int idx = tid; idx < BM * NH; idx += THREADS) {
        const int rl = idx / NH, h = idx - rl * NH;
        if (q_base + rl < L) LSE[(static_cast<long>(row_i) * NH + h) * lse_ld + q_base + rl] = 0.f;
      }
    }
    if constexpr (EMIT_BIAS) {
      for (int idx = tid; idx < BM; idx += THREADS) {
        const int qg = q_base + idx;
        if (qg < L) {
          const int eff_bq = (tr ^ bias_out_tr) ? qg : row_i;
          const int eff_bk = (tr ^ bias_out_tr) ? row_i : qg;
          const bool keep_k = (MASK == nullptr) || (__ldg(MASK + eff_bk) != 0) || (eff_bk == 0 && all_dead);
          const bf bv = __float2bfloat16_rn(keep_k ? 0.f : -INFINITY);
#pragma unroll
          for (int h = 0; h < NH; ++h)
            BIAS_OUT[(static_cast<long>(h) * L + eff_bq) * bias_out_ld + eff_bk] = bv;
        }
      }
    }
    return;
  }

  auto load_bias_tile = [&](int h, int j, int st) __attribute__((always_inline)) {
    if (bias_tma_ok) {
      if (Tt == 0) {
        expect_tx(bb(w, st), BT * 2);
        load_3d(&tma_b, sB_(w, st), bb(w, st), j * BN, qt * BM, h);
      }
    } else {
      const bf* bh = B_RAW + static_cast<long>(h) * L * bias_ld;
      const uint32_t dst_base = sB_(w, st);
      for (int idx = Tt; idx < (BM * BN) / 2; idx += 128) {
        const int rr = idx / (BN / 2), c2 = (idx - rr * (BN / 2)) * 2;
        const int gr = qt * BM + rr, gc = j * BN + c2;
        uint32_t val = 0u;
        if (gr < L && gc < L) {
          val = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(bh + static_cast<long>(gr) * bias_ld + gc)));
          if (gc + 1 < L)
            val |= static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(bh + static_cast<long>(gr) * bias_ld + gc + 1))) << 16;
        }
        const int c8 = c2 >> 3, off = (c2 & 7) * 2;
        *reinterpret_cast<uint32_t*>(raw + (dst_base + rr * 128 + ((c8 ^ (rr & 7)) << 4) + off - sBase)) = val;
      }
      fence_proxy_async();
      named_sync(1 + w, 128);
      if (Tt == 0) arrive(bb(w, st));
    }
  };
  const bool dts_on = (dead_tail_skip & 1) != 0;
  const bool f2_opt = (dead_tail_skip & 2) != 0;
  const bool y_ef_on = (dead_tail_skip & 4) != 0;
  const uint64_t pol_el = f2_opt ? l2_policy_el() : 0ULL;
  const uint64_t pol_ef = (f2_opt || y_ef_on) ? l2_policy_ef() : 0ULL;

  auto load_kv_stage = [&](int h, int j, int st) __attribute__((always_inline)) {
    if (Tt == 0) {
      expect_tx(bkv(w, st), KV_STG * 2);
      if (f2_opt) {
        load_3d_pol(&tma_k, sK_(w, st), bkv(w, st), h * D, j * BN, row_i, pol_el);
        load_3d_pol(&tma_v, sV_(w, st), bkv(w, st), h * D, j * BN, row_i, pol_el);
      } else {
        load_3d(&tma_k, sK_(w, st), bkv(w, st), h * D, j * BN, row_i);
        load_3d(&tma_v, sV_(w, st), bkv(w, st), h * D, j * BN, row_i);
      }
    }
  };

  int q_ph = 0, cur = 0;
  uint32_t ph = 0u;  // bit0=b_ph0, bit1=b_ph1, bit2=kv_ph0, bit3=kv_ph1
  const bool skip_tail_tma = HAS_TAIL && dts_on && has_dead &&
                             ((s_m[2 * nk_full] | s_m[2 * nk_full + 1]) == 0u);
  const int nk_tma = skip_tail_tma ? nk_full : nk_total;
  const uint32_t sQ_w = sOr + w * QT * 2;
  if (f2_opt && Tt == 0) {
    expect_tx(bq_(w), QT * 2);
    load_3d_ef(&tma_q, sQ_w, bq_(w), (w * 2) * D, qt * BM, row_i);
  }

  for (int hi = 0; hi < 2; ++hi) {
    const int h = w * 2 + hi;
    if (!f2_opt && Tt == 0) {
      expect_tx(bq_(w), QT * 2);
      load_3d_ef(&tma_q, sQ_w, bq_(w), h * D, qt * BM, row_i);
    }
    load_kv_stage(h, 0, cur);
    load_bias_tile(h, 0, cur);
    wait(bq_(w), q_ph); q_ph ^= 1;
    uint32_t qa[2][4];
    const uint32_t qlane = sQ_w + lrow * D * 2;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm_x4(qlane + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), qa[ks]);
    fence_regs(qa[0]); fence_regs(qa[1]);
    if (f2_opt && hi == 0) fence_proxy_async();
    named_sync(1 + w, 128);
    if (f2_opt && hi == 0 && Tt == 0) {
      expect_tx(bq_(w), QT * 2);
      load_3d_ef(&tma_q, sQ_w, bq_(w), (w * 2 + 1) * D, qt * BM, row_i);
    }

    float o[16], m[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
    float s[32];
    uint32_t p[16];

    auto softmax_full = [&](uint32_t km0, uint32_t km1, bool tile_dead) __attribute__((always_inline)) {
      if (__builtin_expect(tile_dead, 0)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c0 = 8 * i + 2 * t4;
          const uint32_t mw = (c0 < 32) ? km0 : km1;
          if (((mw >> (c0 & 31)) & 1u) == 0u) { s[4 * i + 0] = -INFINITY; s[4 * i + 2] = -INFINITY; }
          if (((mw >> ((c0 + 1) & 31)) & 1u) == 0u) { s[4 * i + 1] = -INFINITY; s[4 * i + 3] = -INFINITY; }
        }
      }
      float m0, m1;
      if (f2_opt) {
        const float a0 = fmaxf(s[0], s[1]), a1 = fmaxf(s[4], s[5]), a2 = fmaxf(s[8], s[9]), a3 = fmaxf(s[12], s[13]);
        const float a4 = fmaxf(s[16], s[17]), a5 = fmaxf(s[20], s[21]), a6 = fmaxf(s[24], s[25]), a7 = fmaxf(s[28], s[29]);
        m0 = fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
        const float b0 = fmaxf(s[2], s[3]), b1 = fmaxf(s[6], s[7]), b2 = fmaxf(s[10], s[11]), b3 = fmaxf(s[14], s[15]);
        const float b4 = fmaxf(s[18], s[19]), b5 = fmaxf(s[22], s[23]), b6 = fmaxf(s[26], s[27]), b7 = fmaxf(s[30], s[31]);
        m1 = fmaxf(fmaxf(fmaxf(b0, b1), fmaxf(b2, b3)), fmaxf(fmaxf(b4, b5), fmaxf(b6, b7)));
        m0 = quad_max_u(m0) * scl;
        m1 = quad_max_u(m1) * scl;
      } else {
        m0 = -INFINITY; m1 = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          m0 = fmaxf(m0, fmaxf(s[4 * i + 0], s[4 * i + 1]));
          m1 = fmaxf(m1, fmaxf(s[4 * i + 2], s[4 * i + 3]));
        }
        m0 = quad_max(m0) * scl;
        m1 = quad_max(m1) * scl;
      }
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
        p[2 * i + 0] = pack2(p0, p1);
        p[2 * i + 1] = pack2(p2, p3);
      }
      if (f2_opt) {
        s0 = quad_sum_u(s0); s1 = quad_sum_u(s1);
      } else {
        s0 = quad_sum(s0); s1 = quad_sum(s1);
      }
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
    };

    auto pv_full = [&](int st_pv) __attribute__((always_inline)) {
      const uint32_t vaddr = sV_(w, st_pv);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
        mma_rs_n32<1>(o, a, desc_mn64(vaddr + kk * 1024, KVT * 2), 1u);
      }
      wg_commit();
    };

    // j = 0 prologue
    {
      const int st = cur, nst = cur ^ 1;
      wait(bb(w, st), (ph >> st) & 1u);
      ph ^= (1u << st);
      const uint32_t btile = sB_(w, st) + lrow * 128;
      load_bias_tile_swz_f32(btile, lcol8, x7, s);
      fence_regs(s);
      wait(bkv(w, st), (ph >> (2 + st)) & 1u);
      ph ^= (1u << (2 + st));
      const uint32_t km0 = s_m[0], km1 = s_m[1];
      const bool tile_dead = has_dead && ((km0 & km1) != 0xffffffffu);
      if (__builtin_expect(tile_dead, 0)) {
        sanitize_tile64(raw + (sK_(w, st) - sBase), km0, km1, Tt);
        sanitize_tile64(raw + (sV_(w, st) - sBase), km0, km1, Tt);
        fence_proxy_async();
        named_sync(1 + w, 128);
      }
      const uint32_t kaddr = sK_(w, st);
      wg_fence();
      mma_rs_n64<0>(s, qa[0], desc_k64(kaddr), 1u);
      mma_rs_n64<0>(s, qa[1], desc_k64(kaddr + 32), 1u);
      wg_commit();
      if (1 < nk_tma) {
        load_kv_stage(h, 1, nst);
        load_bias_tile(h, 1, nst);
      }
      wg_wait<0>();
      fence_regs(s);
      softmax_full(km0, km1, tile_dead);
      cur = nst;
    }

    // j = 1..nk_full-1: overlap PV(j-1) with bias(j) + QK(j) via wg_wait<1>()!
#pragma unroll 1
    for (int j = 1; j < nk_full; ++j) {
      const int st = cur, nst = cur ^ 1;
      pv_full(nst);
      wait(bb(w, st), (ph >> st) & 1u);
      ph ^= (1u << st);
      const uint32_t btile = sB_(w, st) + lrow * 128;
      load_bias_tile_swz_f32(btile, lcol8, x7, s);
      fence_regs(s);
      wait(bkv(w, st), (ph >> (2 + st)) & 1u);
      ph ^= (1u << (2 + st));
      const uint32_t km0 = s_m[2 * j], km1 = s_m[2 * j + 1];
      const bool tile_dead = has_dead && ((km0 & km1) != 0xffffffffu);
      if (__builtin_expect(tile_dead, 0)) {
        sanitize_tile64(raw + (sK_(w, st) - sBase), km0, km1, Tt);
        sanitize_tile64(raw + (sV_(w, st) - sBase), km0, km1, Tt);
        fence_proxy_async();
        named_sync(1 + w, 128);
      }
      const uint32_t kaddr = sK_(w, st);
      wg_fence();
      mma_rs_n64<0>(s, qa[0], desc_k64(kaddr), 1u);
      mma_rs_n64<0>(s, qa[1], desc_k64(kaddr + 32), 1u);
      wg_commit();
      wg_wait<1>();  // PV(j-1) finished -> sKV[nst] and o[16] are free!
      fence_regs(o);
      if (j + 1 < nk_tma) {
        // Explicit generic-reader (ldsm_x4) -> async-writer (TMA) handoff before recycling sB[nst].
        fence_proxy_async();
        named_sync(1 + w, 128);
        load_kv_stage(h, j + 1, nst);
        load_bias_tile(h, j + 1, nst);
      }
      wg_wait<0>();  // QK(j) finished!
      fence_regs(s);
      softmax_full(km0, km1, tile_dead);
      cur = nst;
    }

    if constexpr (HAS_TAIL) {
      const int j = nk_full, st = cur, nst = cur ^ 1;
      pv_full(nst);
      const uint32_t tkm0 = s_m[2 * j], tkm1 = s_m[2 * j + 1];
      if (skip_tail_tma) {
        wg_wait<0>();
        fence_regs(o);
        cur = nst;
      } else {
      wait(bb(w, st), (ph >> st) & 1u);
      ph ^= (1u << st);
      const uint32_t btile = sB_(w, st) + lrow * 128;
      constexpr int NI2 = (TAIL_N + 15) / 16;
      float st_[TAIL_N / 2];
#pragma unroll
      for (int i2 = 0; i2 < NI2; ++i2) {
        uint32_t r4[4];
        ldsm_x4(btile + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
        const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
        st_[8 * i2 + 0] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
        if constexpr (TAIL_N > 8) {
          st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
        }
      }
      fence_regs(st_);
      wait(bkv(w, st), (ph >> (2 + st)) & 1u);
      ph ^= (1u << (2 + st));
      if (__builtin_expect(has_dead, 0)) {
        if (f2_opt) {
          constexpr int SAN_N = ((TAIL_N + 15) / 16) * 16;
          constexpr uint32_t mlo_need = (SAN_N >= 32) ? 0xffffffffu : ((1u << SAN_N) - 1u);
          constexpr uint32_t mhi_need = (SAN_N <= 32) ? 0u : ((SAN_N == 64) ? 0xffffffffu : ((1u << (SAN_N - 32)) - 1u));
          if (((tkm0 & mlo_need) != mlo_need) || ((tkm1 & mhi_need) != mhi_need)) {
            sanitize_tile_n(raw + (sK_(w, st) - sBase), tkm0, tkm1, Tt, SAN_N);
            sanitize_tile_n(raw + (sV_(w, st) - sBase), tkm0, tkm1, Tt, SAN_N);
            fence_proxy_async();
            named_sync(1 + w, 128);
          }
        } else {
          sanitize_tile64(raw + (sK_(w, st) - sBase), tkm0, tkm1, Tt);
          sanitize_tile64(raw + (sV_(w, st) - sBase), tkm0, tkm1, Tt);
          fence_proxy_async();
          named_sync(1 + w, 128);
        }
      }
      const uint32_t kaddr = sK_(w, st);
      wg_fence();
      if constexpr (TAIL_N == 8) {
        mma_rs_n8<0>(st_, qa[0], desc_k64(kaddr), 1u);
        mma_rs_n8<0>(st_, qa[1], desc_k64(kaddr + 32), 1u);
      } else if constexpr (TAIL_N == 16) {
        mma_rs_n16<0>(st_, qa[0], desc_k64(kaddr), 1u);
        mma_rs_n16<0>(st_, qa[1], desc_k64(kaddr + 32), 1u);
      } else if constexpr (TAIL_N == 32) {
        mma_rs_n32<0>(st_, qa[0], desc_k64(kaddr), 1u);
        mma_rs_n32<0>(st_, qa[1], desc_k64(kaddr + 32), 1u);
      } else if constexpr (TAIL_N == 48) {
        mma_rs_n48<0>(st_, qa[0], desc_k64(kaddr), 1u);
        mma_rs_n48<0>(st_, qa[1], desc_k64(kaddr + 32), 1u);
      } else {
        mma_rs_n64<0>(st_, qa[0], desc_k64(kaddr), 1u);
        mma_rs_n64<0>(st_, qa[1], desc_k64(kaddr + 32), 1u);
      }
      wg_commit();
      wg_wait<1>();
      fence_regs(o);
      wg_wait<0>();
      fence_regs(st_);
      float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
      for (int i = 0; i < TAIL_N / 8; ++i) {
        const int c0 = 8 * i + 2 * t4;
        const uint32_t mw = (c0 < 32) ? tkm0 : tkm1;
        const bool k0 = (c0 < tail_k) && (!has_dead || (((mw >> (c0 & 31)) & 1u) != 0u));
        const bool k1 = (c0 + 1 < tail_k) && (!has_dead || (((mw >> ((c0 + 1) & 31)) & 1u) != 0u));
        if (!k0) { st_[4 * i + 0] = -INFINITY; st_[4 * i + 2] = -INFINITY; }
        if (!k1) { st_[4 * i + 1] = -INFINITY; st_[4 * i + 3] = -INFINITY; }
        m0 = fmaxf(m0, fmaxf(st_[4 * i + 0], st_[4 * i + 1]));
        m1 = fmaxf(m1, fmaxf(st_[4 * i + 2], st_[4 * i + 3]));
      }
      m0 = (f2_opt ? quad_max_u(m0) : quad_max(m0)) * scl;
      m1 = (f2_opt ? quad_max_u(m1) : quad_max(m1)) * scl;
      const bool u0 = m0 > m[0] + kTau, u1 = m1 > m[1] + kTau;
      const float n0 = u0 ? m0 : m[0], n1 = u1 ? m1 : m[1];
      const float f0 = u0 ? ex2f(m[0] - n0) : 1.f, f1 = u1 ? ex2f(m[1] - n1) : 1.f;
      const float nm0 = (n0 > -INFINITY) ? -n0 : 0.f, nm1 = (n1 > -INFINITY) ? -n1 : 0.f;
      float s0 = 0.f, s1 = 0.f;
      constexpr int PV_STEPS = (TAIL_N + 15) / 16;
      uint32_t pt[PV_STEPS * 4];
#pragma unroll
      for (int i = 0; i < PV_STEPS * 4; ++i) pt[i] = 0u;
#pragma unroll
      for (int i = 0; i < TAIL_N / 8; ++i) {
        const float p0 = ex2f(fmaf(st_[4 * i + 0], scl, nm0));
        const float p1 = ex2f(fmaf(st_[4 * i + 1], scl, nm0));
        const float p2 = ex2f(fmaf(st_[4 * i + 2], scl, nm1));
        const float p3 = ex2f(fmaf(st_[4 * i + 3], scl, nm1));
        s0 += p0 + p1; s1 += p2 + p3;
        pt[2 * i + 0] = pack2(p0, p1);
        pt[2 * i + 1] = pack2(p2, p3);
      }
      if (f2_opt) {
        s0 = quad_sum_u(s0); s1 = quad_sum_u(s1);
      } else {
        s0 = quad_sum(s0); s1 = quad_sum(s1);
      }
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
      const uint32_t vaddr = sV_(w, st);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < PV_STEPS; ++kk) {
        const uint32_t a[4] = {pt[4 * kk], pt[4 * kk + 1], pt[4 * kk + 2], pt[4 * kk + 3]};
        mma_rs_n32<1>(o, a, desc_mn64(vaddr + kk * 1024, KVT * 2), 1u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(o);
      cur = nst;
      }
    } else {
      pv_full(cur ^ 1);
      wg_wait<0>();
      fence_regs(o);
    }

    const int q0 = qt * BM + 16 * wi + g8;
    const uint32_t qmw = s_m[2 * qt + (wi >> 1)];
    const bool v0 = (q0 < L) && (!has_dead || (((qmw >> (q0 & 31)) & 1u) != 0u));
    const bool v1 = (q0 + 8 < L) && (!has_dead || (((qmw >> ((q0 + 8) & 31)) & 1u) != 0u));
    const float inv0 = (v0 && l_r[0] > 0.f) ? (1.f / l_r[0]) : 0.f;
    const float inv1 = (v1 && l_r[1] > 0.f) ? (1.f / l_r[1]) : 0.f;
    if constexpr (SAVE_LSE) {
      if (t4 == 0) {
        const long lse_base = (static_cast<long>(row_i) * NH + h) * lse_ld;
        if (q0 < L)
          LSE[lse_base + q0] = v0 ? ((m[0] > -INFINITY ? m[0] : 0.f) + __log2f(l_r[0] > 0.f ? l_r[0] : 1.f)) : 0.f;
        if (q0 + 8 < L)
          LSE[lse_base + q0 + 8] = v1 ? ((m[1] > -INFINITY ? m[1] : 0.f) + __log2f(l_r[1] > 0.f ? l_r[1] : 1.f)) : 0.f;
      }
    }
    store_head_o_sw128(sOg + w * PT, hi, lrow, lcol8, o, inv0, inv1);
    fence_proxy_async();
    named_sync(1 + w, 128);
    if constexpr (SAVE_O) {
      if (hi == 1) {
        fence_proxy_async();
        if (Tt == 0) {
          if (f2_opt) store_3d_pol(&omap, sOg + w * PT, w * 64, qt * BM, row_i, pol_ef);
          else store_3d(&omap, sOg + w * PT, w * 64, qt * BM, row_i);
          bulk_commit();
        }
      }
    }
  }

  // ---- FUSED F3 EPILOGUE (prefetch keep_u8 overlapped with F3 WGMMA!) ----
  fence_proxy_async();
  __syncthreads();
  const uint32_t sWo = sKV;           // 32 KiB
  const uint32_t sG  = sB;            // 16 KiB
  const uint32_t sZ  = sB + PT * 2;   // 16 KiB
  if (tid == 0) {
    uint32_t bytes = static_cast<uint32_t>((C * C + PT) * 2);
    if constexpr (ADD_RES) bytes += static_cast<uint32_t>(PT * 2);
    expect_tx(bepi, bytes);
    for (int kh = 0; kh < 2; ++kh) {
      load_2d(&womap, sWo + kh * C * 128, bepi, kh * 64, 0);
      load_3d_ef(&tma_g, sG + kh * PT, bepi, kh * 64, qt * BM, row_i);
      if constexpr (ADD_RES) {
        if (tr) load_4d_ef(&xmap, sZ + kh * PT, bepi, kh * 64, qt * BM, row_i, 0);
        else load_3d_ef(&xmap, sZ + kh * PT, bepi, kh * 64, qt * BM, row_i);
      }
    }
  }
  const int loc0 = qt * BM + 16 * wi + g8, loc1 = loc0 + 8;
  const uint32_t qmw_e = s_m[2 * qt + (wi >> 1)];
  const bool ql0 = (loc0 < L) && (!has_dead || (((qmw_e >> (loc0 & 31)) & 1u) != 0u));
  const bool ql1 = (loc1 < L) && (!has_dead || (((qmw_e >> (loc1 & 31)) & 1u) != 0u));
  const float inv_kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  uint32_t kr0[8], kr1[8];
  if constexpr (HAS_DROP) {
    prefetch_keep_row_u32x8(kr0, KEEP_U8 + (ql0 ? loc0 : 0) * C, t4, ql0);
    prefetch_keep_row_u32x8(kr1, KEEP_U8 + (ql1 ? loc1 : 0) * C, t4, ql1);
  }
  wait(bepi, 0);

  const int lr64 = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1);
  auto ch128 = [&](uint32_t base, int c16) {
    return base + (c16 >> 3) * PT + lr64 * 128 + (((c16 & 7) ^ (lr64 & 7)) << 4);
  };
  uint32_t ua[8][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t oo[4], gg[4];
    ldsm_x4(ch128(sOg, 2 * kb + lcol8), oo);
    ldsm_x4(ch128(sG,  2 * kb + lcol8), gg);
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      float2 g_pair = bf2f(gg[slot]);
      const float2 o_pair = bf2f(oo[slot]);
      if (GB != nullptr) {
        const int gb_off = 16 * kb + 8 * (slot >> 1) + 2 * t4;
        const float2 bias_pair = __ldg(reinterpret_cast<const float2*>(GB + gb_off));
        g_pair.x += bias_pair.x;
        g_pair.y += bias_pair.y;
      }
      ua[kb][slot] = pack2(sigmoid_t(g_pair.x) * o_pair.x, sigmoid_t(g_pair.y) * o_pair.y);
    }
  }
  float acc[32];
  wg_fence();
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const uint32_t wb = sWo + (kb >> 2) * C * 128 + w * 64 * 128 + (kb & 3) * 32;
    mma_rs_n64<0>(acc, ua[kb], desc_k128(wb), kb ? 1u : 0u);
  }
  wg_commit();
  uint32_t xa[4][4];
  if constexpr (ADD_RES) {
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) ldsm_x4(ch128(sZ, 8 * w + 2 * kb + lcol8), xa[kb]);
  }
  wg_wait<0>();
  fence_regs(acc);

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
      if (!(hf ? ql1 : ql0)) {
        acc[4 * i + 2 * hf + 0] = 0.f;
        acc[4 * i + 2 * hf + 1] = 0.f;
        continue;
      }
      float a0 = acc[4 * i + 2 * hf + 0] + bv.x;
      float a1 = acc[4 * i + 2 * hf + 1] + bv.y;
      if constexpr (HAS_DROP) {
        const uint16_t k2 = hf ? k2_1 : k2_0;
        a0 = apply_drop_f32(bf16_rn(a0), static_cast<uint8_t>(k2 & 0xffu), inv_kr);
        a1 = apply_drop_f32(bf16_rn(a1), static_cast<uint8_t>(k2 >> 8), inv_kr);
      } else if constexpr (ADD_RES) {
        a0 = bf16_rn(a0); a1 = bf16_rn(a1);
      }
      if constexpr (ADD_RES) {
        const float2 xv = bf2f(xa[i >> 1][2 * (i & 1) + hf]);
        a0 += xv.x; a1 += xv.y;
      }
      acc[4 * i + 2 * hf + 0] = a0;
      acc[4 * i + 2 * hf + 1] = a1;
    }
  }
  if constexpr (SAVE_O) {
    if (Tt == 0) bulk_wait_read<0>();
  }
  __syncthreads();
#pragma unroll
  for (int i2 = 0; i2 < 4; ++i2)
    stsm_x4(ch128(sOg, 8 * w + 2 * i2 + lcol8),
            pack2(acc[8 * i2], acc[8 * i2 + 1]), pack2(acc[8 * i2 + 2], acc[8 * i2 + 3]),
            pack2(acc[8 * i2 + 4], acc[8 * i2 + 5]), pack2(acc[8 * i2 + 6], acc[8 * i2 + 7]));
  fence_proxy_async();
  named_sync(1 + w, 128);
  if (Tt == 0) {
    if (tr) {
      if (y_ef_on) store_4d_pol(&ymap, sOg + w * PT, w * 64, qt * BM, row_i, 0, pol_ef);
      else store_4d(&ymap, sOg + w * PT, w * 64, qt * BM, row_i, 0);
    } else {
      if (y_ef_on) store_3d_pol(&ymap, sOg + w * PT, w * 64, qt * BM, row_i, pol_ef);
      else store_3d(&ymap, sOg + w * PT, w * 64, qt * BM, row_i);
    }
    bulk_commit();
  }
  if constexpr (EMIT_BIAS) {
    __syncthreads();
    const int wid = tid >> 5;
#pragma unroll 1
    for (int rloc = wid; rloc < BM; rloc += 8) {
      const int qg = qt * BM + rloc;
      if (qg < L) {
        emit_bias_row_from_smem(
            L, bias_out_ld, row_i, qg, tr ^ bias_out_tr, raw, sBase, sOg, sOg + PT, rloc,
            LNW_NEXT, LNB_NEXT, WB16_NEXT, eps_next, inv_scale, MASK, all_dead, BIAS_OUT, lane);
      }
    }
  }
  if (Tt == 0) bulk_wait_read<0>();
  if (threadIdx.x == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// ===========================================================================
// W10C-W8V2 R2-C: w8_b1_bm128_v2 (2 CTAs/SM, 256 thr, mma_ss_n128 — zero deadlock,
//   evict_first on X and d0..d3, vectorized uint4 dY/dZ add.rn.bf16x2 with safe
//   alignment fallback, exact 4-thr quad_sum LN_bwd!)
// ===========================================================================
namespace w8_b1_v2 {
constexpr int BM = 128, THREADS = 256;
constexpr int XT = BM * C, RT = BM * 64, WT = 64 * C;
constexpr int SMEM = (XT + 2 * RT + 2 * WT) * 2 + (NH + 1) * C * 4 + 512;
static_assert(SMEM * 2 <= kMaxSmem, "w8_b1_v2 2 CTAs/SM smem");
}  // namespace w8_b1_v2

template <bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(w8_b1_v2::THREADS, 2) w8_b1_bm128_v2_kernel(
    int L, int bias_ld, int T, int nchunks, int ntiles, float eps, int tr,
    const __grid_constant__ CUtensorMap tma_d0,
    const __grid_constant__ CUtensorMap tma_d1,
    const __grid_constant__ CUtensorMap tma_d2,
    const __grid_constant__ CUtensorMap tma_d3,
    const __grid_constant__ CUtensorMap tma_x,
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_p,
    const bf* __restrict__ DY_RAW,
    const bf* DZ_IN_RAW,
    const float* __restrict__ DB,
    const float* __restrict__ WB,
    const float* __restrict__ LNW,
    const uint8_t* __restrict__ MASK) {
  using namespace w8_b1_v2;
  if (blockIdx.x >= ntiles) return;

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sBase = sa(raw);
  const uint32_t sX = sBase;
  const uint32_t sR = sX + XT * 2;
  const uint32_t sW = sR + 2 * RT * 2;
  const uint32_t sP = sW + 2 * WT * 2;
  const uint32_t bar0 = sP + (NH + 1) * C * 4;
  float* prm = reinterpret_cast<float*>(raw + (sP - sBase));
  const uint32_t bx = bar0;
  auto brf = [&](int s) { return bar0 + 8u + 8u * s; };
  auto bwf = [&](int s) { return bar0 + 24u + 8u * s; };
  auto bre = [&](int s) { return bar0 + 40u + 8u * s; };
  auto bwe = [&](int s) { return bar0 + 56u + 8u * s; };

  const int tid = threadIdx.x, w = tid >> 7, Tt = tid & 127;
  const int wi = Tt >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int cpr = (L + 63) >> 6;

  for (int i = tid; i < (NH + 1) * C; i += THREADS)
    prm[i] = (i < NH * C) ? __ldg(WB + i) : __ldg(LNW + i - NH * C);
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    bar_init(bars + 0, 1);
    bar_init(bars + 1, 1); bar_init(bars + 2, 1);
    bar_init(bars + 3, 1); bar_init(bars + 4, 1);
    bar_init(bars + 5, 8); bar_init(bars + 6, 8);
    bar_init(bars + 7, 8); bar_init(bars + 8, 8);
    bar_init_fence();
  }
  __syncthreads();
  tc2::trunk::l2_pdl::pdl_wait();

  auto issue_rw = [&](int t_q, int step, bool wait_emp) __attribute__((always_inline)) {
    if (tid == 0) {
      const int a = step >> 1, kh = step & 1, sl = step & 1, sp = (step >> 1) & 1;
      if (wait_emp) {
        wait(bre(sl), sp ^ 1);
        wait(bwe(sl), sp ^ 1);
      }
      expect_tx(brf(sl), RT * 2);
      expect_tx(bwf(sl), WT * 2);
      load_2d(&tma_w, sW + sl * WT * 2, bwf(sl), 0, a * C + kh * 64);
      load_2d(&tma_w, sW + sl * WT * 2 + 8192, bwf(sl), 64, a * C + kh * 64);
      const CUtensorMap* dma = (a == 0) ? &tma_d0 : ((a == 1) ? &tma_d1 : ((a == 2) ? &tma_d2 : &tma_d3));
      for (int k = 0; k < 2; ++k) {
        const int cid = min(2 * t_q + k, nchunks - 1);
        if (tr) {
          const int ik = cid / cpr, jk = (cid - ik * cpr) * 64;
          load_3d_ef(dma, sR + sl * RT * 2 + k * 64 * 128, brf(sl), kh * 64, jk, ik);
        } else {
          load_2d_ef(dma, sR + sl * RT * 2 + k * 64 * 128, brf(sl), kh * 64, cid * 64);
        }
      }
    }
  };
  // W15-4: Persistent 2-CTA/SM cross-tile pipelined loop!
  // 8 steps/tile is a multiple of the 4-step mbarrier cycle, so (sl, sp) repeat identically every tile
  // with ZERO step_g register needed (0 B spills, exact a=0..3 accumulation order!).
  // When gridDim.x == ntiles (TC2_TRUNK_SM90_W15_B1_P264=0), every CTA runs exactly 1 tile.
  issue_rw(blockIdx.x, 0, false);
  issue_rw(blockIdx.x, 1, false);
  int bx_ph = 0;
  for (int t_idx = blockIdx.x; t_idx < ntiles; t_idx += static_cast<int>(gridDim.x)) {
    const bool has_next = (t_idx + static_cast<int>(gridDim.x) < ntiles);
    if (tid == 0) {
      expect_tx(bx, XT * 2);
      for (int k = 0; k < 2; ++k) {
        const int cid = min(2 * t_idx + k, nchunks - 1);
        if (tr) {
          const int ik = cid / cpr, jk = (cid - ik * cpr) * 64;
          for (int kh = 0; kh < 2; ++kh)
            load_4d_ef(&tma_x, sX + (kh * BM * 64 + k * 64 * 64) * 2, bx, kh * 64, jk, ik, 0);
        } else {
          for (int kh = 0; kh < 2; ++kh)
            load_2d_ef(&tma_x, sX + (kh * BM * 64 + k * 64 * 64) * 2, bx, kh * 64, cid * 64);
        }
      }
    }

    float gy[64];
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int sl = step & 1, sp = (step >> 1) & 1;
      wait(brf(sl), sp);
      wait(bwf(sl), sp);
      const uint32_t dt = sR + sl * RT * 2 + 64 * w * 128;
      const uint32_t ws = sW + sl * WT * 2;
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        mma_ss_n128<0, 1>(gy, desc_k128(dt + kk * 32), desc_mn128(ws + 16 * kk * 128, 8192), (step || kk) ? 1u : 0u);
      wg_commit(); wg_wait<0>();
      fence_regs(gy);
      if (lane == 0) { arrive(bre(sl)); arrive(bwe(sl)); }
      if (step + 2 < 8) issue_rw(t_idx, step + 2, true);
      else if (has_next) issue_rw(t_idx + static_cast<int>(gridDim.x), step - 6, true);
    }

    const int cid_w = 2 * t_idx + w;
    const bool valid_w = (cid_w < nchunks);
    const int cid_c = valid_w ? cid_w : (nchunks - 1);
    const int r0_w = cid_c * 64;
    const int i0_c = tr ? (cid_c / cpr) : (r0_w / L);
    const int j0_c = tr ? ((cid_c - i0_c * cpr) * 64) : (r0_w - i0_c * L);
    const int split_c = tr ? 64 : (L - j0_c);
    uint32_t rl_mask = 0u;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int loc = 16 * wi + g8 + 8 * hf;
      const bool wr_ = (loc >= split_c);
      const int ic = i0_c + (wr_ ? 1 : 0);
      const int jc = wr_ ? (loc - split_c) : (j0_c + loc);
      const bool inb = tr ? (jc < L) : (r0_w + loc < T);
      const bool ok = valid_w && inb && ((MASK == nullptr) || (__ldg(MASK + ic) != 0 && __ldg(MASK + jc) != 0));
      if (!ok) continue;
      rl_mask |= (1u << hf);
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const float db_ = __ldg(DB + (static_cast<long>(h) * L + ic) * bias_ld + jc);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float2 wv = *reinterpret_cast<const float2*>(prm + h * C + 8 * i + 2 * t4);
          gy[4 * i + 2 * hf + 0] = fmaf(db_, wv.x, gy[4 * i + 2 * hf + 0]);
          gy[4 * i + 2 * hf + 1] = fmaf(db_, wv.y, gy[4 * i + 2 * hf + 1]);
        }
      }
    }

    wait(bx, bx_ph); bx_ph ^= 1;
    if (!has_next && tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
    auto chunk = [&](int c16) __attribute__((always_inline)) { return sX + (c16 >> 3) * BM * 128 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4); };
    float sx[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t x4[4];
      ldsm_x4(chunk(2 * kb + lcol8), x4);
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 v = bf2f(x4[e]); sx[e & 1] += v.x + v.y; }
    }
    const float mu[2] = {quad_sum(sx[0]) * (1.f / C), quad_sum(sx[1]) * (1.f / C)};
    float rs_[2], m1[2], m2[2];
    ln_bwd_stats_128(chunk, lcol8, t4, prm + NH * C, eps, mu, rs_, gy, m1, m2);

#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t x4[4], o4[4];
      ldsm_x4(chunk(2 * kb + lcol8), x4);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1;
        if (((rl_mask >> hf) & 1u) == 0u) { o4[e] = 0u; continue; }
        const float2 v = bf2f(x4[e]);
        const float x0 = (v.x - mu[hf]) * rs_[hf], x1 = (v.y - mu[hf]) * rs_[hf];
        const float o0 = rs_[hf] * (gy[4 * i + 2 * hf] - m1[hf] - x0 * m2[hf]);
        const float o1 = rs_[hf] * (gy[4 * i + 2 * hf + 1] - m1[hf] - x1 * m2[hf]);
        o4[e] = pack2(o0, o1);
      }
      stsm_x4(chunk(2 * kb + lcol8), o4[0], o4[1], o4[2], o4[3]);
    }
    // Vectorized 128-bit uint4 dY / dZ add.rn.bf16x2 (4x fewer load transactions, 0 extra regs!)
    if constexpr (ADD_RES || ADD_DZ) {
      named_sync(1 + w, 128);
      auto add_bf2 = [](uint32_t a, uint32_t b) {
        uint32_t r;
        asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
        return r;
      };
      const int sp_ = tr ? 64 : (L - j0_c);
      for (int idx = Tt; idx < 64 * 16; idx += 128) {
        const int rl = idx >> 4, c16 = idx & 15;
        const bool wr_ = (rl >= sp_);
        const int ic = i0_c + (wr_ ? 1 : 0);
        const int jc = wr_ ? (rl - sp_) : (j0_c + rl);
        const bool inb = tr ? (jc < L) : (r0_w + rl < T);
        const bool live = valid_w && inb && ((MASK == nullptr) || (__ldg(MASK + ic) != 0 && __ldg(MASK + jc) != 0));
        if (!live) continue;
        const uint32_t addr = sX + static_cast<uint32_t>((c16 >> 3) * BM * 128 + (64 * w + rl) * 128 + (((c16 & 7) ^ (rl & 7)) << 4));
        uint4* sp = reinterpret_cast<uint4*>(raw + (addr - sBase));
        uint4 ov = *sp;
        const long pr = tr ? (static_cast<long>(jc) * L + ic) : static_cast<long>(r0_w + rl);
        const bool dy_aln16 = ((reinterpret_cast<uintptr_t>(DY_RAW) & 15u) == 0u);
        const bool dz_aln16 = ((reinterpret_cast<uintptr_t>(DZ_IN_RAW) & 15u) == 0u);
        if constexpr (ADD_RES) {
          const bf* dp = DY_RAW + pr * C + c16 * 8;
          if (dy_aln16) {
            const uint4 dv = __ldg(reinterpret_cast<const uint4*>(dp));
            ov.x = add_bf2(ov.x, dv.x); ov.y = add_bf2(ov.y, dv.y);
            ov.z = add_bf2(ov.z, dv.z); ov.w = add_bf2(ov.w, dv.w);
          } else {
            uint32_t d4[4];
            memcpy(d4, dp, 16);
            ov.x = add_bf2(ov.x, d4[0]); ov.y = add_bf2(ov.y, d4[1]);
            ov.z = add_bf2(ov.z, d4[2]); ov.w = add_bf2(ov.w, d4[3]);
          }
        }
        if constexpr (ADD_DZ) {
          // Alias-safe ordinary loads (not __ldg): DZ_IN_RAW aliases mutable destination tma_p (dx_out).
          const bf* zp = DZ_IN_RAW + pr * C + c16 * 8;
          if (dz_aln16) {
            const uint4 zv = *reinterpret_cast<const uint4*>(zp);
            ov.x = add_bf2(ov.x, zv.x); ov.y = add_bf2(ov.y, zv.y);
            ov.z = add_bf2(ov.z, zv.z); ov.w = add_bf2(ov.w, zv.w);
          } else {
            uint32_t z4[4];
            memcpy(z4, zp, 16);
            ov.x = add_bf2(ov.x, z4[0]); ov.y = add_bf2(ov.y, z4[1]);
            ov.z = add_bf2(ov.z, z4[2]); ov.w = add_bf2(ov.w, z4[3]);
          }
        }
        *sp = ov;
      }
    }
    // Order every lane's DZ_IN_RAW reads before the TMA store overwrites dx_out.
    if constexpr (ADD_DZ) asm volatile("fence.proxy.async.global;\n" ::: "memory");
    fence_proxy_async();
    named_sync(1 + w, 128);
    if (valid_w && Tt == 0) {
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t src = sX + kh * BM * 128 + 64 * w * 128;
        if (tr) store_4d(&tma_p, src, kh * 64, j0_c, i0_c, 0);
        else store_2d(&tma_p, src, kh * 64, r0_w);
      }
      bulk_commit();
      bulk_wait_read<0>();
    }
    if (has_next) __syncthreads();
  }
}

}  // namespace tc2::sm90a_w8::ta
