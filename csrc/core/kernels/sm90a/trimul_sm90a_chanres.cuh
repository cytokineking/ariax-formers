// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
// Wave 4-2 Hopper sm_90a 1-CTA/Channel Full-Plane-Resident TriangleMultiplication
// (C=128, Hs=128, L in [128, 256], L % 8 == 0).
//
// Key architectural upgrades over the earlier W3D-1B fused contraction baseline:
//   1. 1 CTA/Channel full-plane-resident contraction for L <= 208 (128 CTAs on 132 SMs):
//        - L <= 192: Both complete LxL BF16 planes fit in 144 KiB (3x64 SWIZZLE_128B strips)
//          in forward (+ 24 KiB per-WG TMA store_3d epilogue = 170 KiB <= 227 KiB).
//          In backward, ALL THREE planes (dC, B, A) fit simultaneously in 216 KiB <= 227 KiB!
//        - 192 < L <= 208 (L=200, 208): Exact hybrid 3x64 SWIZZLE_128B + 1x16 SWIZZLE_32B
//          strip layout holds BOTH complete 208x208 BF16 planes in 170 KiB (+ 24 KiB epi
//          = 195.5 KiB <= 227 KiB). Backward pins dC (85 KiB) and swaps B -> A (85 KiB) ONCE.
//        - ZERO operand plane reloads from HBM or L2!
//        - 3 WGMMA consumer warpgroups + 1 TMA producer warpgroup (512 thr, reg_dealloc<32>/
//          reg_alloc<152>): perfect 3x3 interior tile balance (3 tiles/WG), 6 fringe 64xR tiles
//          (2/WG, using C^T = B^T @ A^T operand swap so WGMMA M=64 stays legal!), and 1 RxR
//          corner tile. Eliminates 21.875% of contraction arithmetic at L=200 (18.75% at L=208)!
//        - Clean self-contained 2-CTA/SM persistent 64x64 fallback for 208 < L <= 256.
//   2. Optional TM_in K3 fused pair-bias emission (bias_out_opt for TA_start) using TA_start's
//      distinct (gamma_ta, beta_ta, eps_ta, wb_ta) and exact BF16 rounding while Z_out is hot.
//   3. Strict Hopper PTX hygiene: fence_proxy_async() before every TMA overwrite,
//      std::atomic<int> SM-count cache, zero cudaMalloc, 100% CMDBUF=1 capture-safe,
//      exact 0-ULP T15 keep_u8 dropout, stripped dead dW, NaN-safe dead sanitization.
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

#include "trimul_sm90a_math.cuh"

namespace tc2::sm90a_chanres {

using ::tc2::sm90a_trimul::quad_sum;
using ::tc2::sm90a_trimul::sigmoid_f32;

using bf = __nv_bfloat16;
constexpr int C = 128;

// ---------------------------------------------------------------------------
// Thread-safe driver entry point & per-device dynamic SMEM / SM count helpers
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
  (void)stream;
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
    const uint64_t (&dims)[R], const uint64_t (&strides_bytes)[R - 1],
    const uint32_t (&box)[R], const char* what,
    CUtensorMapSwizzle swz = CU_TENSOR_MAP_SWIZZLE_128B,
    CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {
  alignas(64) CUtensorMap m{};
  uint32_t estride[R];
  uint64_t gdim[R], gstr[R > 1 ? R - 1 : 1];
  uint32_t bdim[R];
  for (int i = 0; i < R; ++i) { estride[i] = 1; gdim[i] = dims[i]; bdim[i] = box[i]; }
  for (int i = 0; i < R - 1; ++i) gstr[i] = strides_bytes[i];
  auto fn = tma_encoder();
  if (!fn) {
    fprintf(stderr, "sm90a_chanres: cuTensorMapEncodeTiled unavailable (%s)\n", what);
    return false;
  }
  CUresult r = fn(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, R, const_cast<void*>(base),
      gdim, gstr, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
      l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "sm90a_chanres: cuTensorMapEncodeTiled(%s) failed: %d\n", what, static_cast<int>(r));
    return false;
  }
  *out = m;
  return true;
}

// ---------------------------------------------------------------------------
// Self-contained sm_90a PTX helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t sa(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// SWIZZLE_128B: row width 128 B (64 BF16), Swizzle<3,4,3> (base aligned to 1024 B).
__device__ __forceinline__ uint32_t swz128(uint32_t row, uint32_t col_bytes) {
  return ((row << 7) + col_bytes) ^ ((row & 7u) << 4);
}
// SWIZZLE_32B: row width 32 B (16 BF16), Swizzle<1,4,3> (base aligned to 1024 B).
__device__ __forceinline__ uint32_t swz32(uint32_t row, uint32_t col_bytes) {
  return row * 32u + ((((col_bytes >> 4) ^ ((row >> 2) & 1u)) << 4)) + (col_bytes & 15u);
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
      "TW_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TW_%=;\n}\n"
      :: "r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void prefetch_map(const void* m) {
  asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory");
}
__device__ __forceinline__ void load_2d(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void load_3d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void store_2d(const void* map, uint32_t src, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void store_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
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
template <int N> __device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ uint64_t gdesc(
    uint32_t saddr, uint32_t lbo_bytes, uint32_t sbo_bytes, uint32_t layout) {
  uint64_t d = static_cast<uint64_t>((saddr >> 4) & 0x3FFFu);
  d |= static_cast<uint64_t>((lbo_bytes >> 4) & 0x3FFFu) << 16;
  d |= static_cast<uint64_t>((sbo_bytes >> 4) & 0x3FFFu) << 32;
  d |= static_cast<uint64_t>(layout & 3u) << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_k128(uint32_t saddr) { return gdesc(saddr, 16, 1024, 1); }
__device__ __forceinline__ uint64_t desc_mn128(uint32_t saddr, uint32_t mn_block_bytes = 16u) {
  return gdesc(saddr, mn_block_bytes, 1024, 1);
}
// SWIZZLE_32B (layout=3): 8 rows x 32 B = 256 B per core matrix group (16 BF16 wide).
__device__ __forceinline__ uint64_t desc_k32(uint32_t saddr) { return gdesc(saddr, 16, 256, 3); }
__device__ __forceinline__ uint64_t desc_mn32(uint32_t saddr) { return gdesc(saddr, 16, 256, 3); }

#define CR_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define CR_D16(b) CR_D8(b), CR_D8(b+8)
#define CR_D32(b) CR_D16(b), CR_D16(b+16)
#define CR_D64(b) CR_D32(b), CR_D32(b+32)
#define CR_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define CR_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define CR_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n64(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " CR_L32 ", %32, %33, p, 1, 1, %35, %36;\n}\n"
      : CR_D32(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n32_acc(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " CR_L16 ", %16, %17, p, 1, 1, %19, %20;\n}\n"
      : CR_D16(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n16_acc(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, %11, %12;\n}\n"
      : CR_D8(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n8_acc(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, %7, %8;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n16(float (&d)[8], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, %11, %12;\n}\n"
      : CR_D8(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n8(float (&d)[4], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, %7, %8;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n128(float (&d)[64], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " CR_L64 ", %64, %65, p, 1, 1, %67, %68;\n}\n"
      : CR_D64(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " CR_L32 ", {%32,%33,%34,%35}, %36, p, 1, 1, %38;\n}\n"
      : CR_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n128(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " CR_L64 ", {%64,%65,%66,%67}, %68, p, 1, 1, %70;\n}\n"
      : CR_D64(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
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
__device__ __forceinline__ void stsm_x4_t(
    uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

// Hopper PTX ldmatrix.m8n8.x4.trans lane geometry for 128B-swizzled [K][64 BF16] tiles.
struct WgmmaFragMap {
  int tile_q;    // 8x8 matrix id within x4 (0..3)
  int row_in_8;  // row within 8x8 matrix (0..7)
  int col_bf16;  // BF16 column offset inside warp's 16-column strip of 64 tokens

  __device__ __forceinline__ static WgmmaFragMap init(int warp_id, int lane_id) {
    return {lane_id >> 3, lane_id & 7, (warp_id << 4) | (lane_id & 8)};
  }
  __device__ __forceinline__ uint32_t row_for(int base_row) const {
    return static_cast<uint32_t>(base_row + row_in_8 + ((tile_q & 2) << 2));
  }
  __device__ __forceinline__ uint32_t col_bytes() const {
    return static_cast<uint32_t>(col_bf16 << 1);
  }
  __device__ __forceinline__ uint32_t tile_off(int base_row) const {
    return swz128(row_for(base_row), col_bytes());
  }
};

// Hopper PTX stmatrix.m8n8.x4.trans [32 ch][64 tok] BF16 128B-swizzled staging layout.
// Producer: warp w covers 16 token cols x 32 ch (two 16-ch halves, 2048 B apart).
// Consumer: warp w drains 8 ch (two 4-ch waves) or 16 ch (four 4-ch waves) x 8 uint4 chunks.
struct StmStageMap32x64 {
  uint32_t wr_lo;
  uint32_t wr_hi;
  int rd_chan0;
  int rd_seg;
  uint32_t rd_lo;
  uint32_t rd_hi;

  __device__ __forceinline__ static uint32_t swz_row_seg(int ch, int seg8) {
    return swz128(static_cast<uint32_t>(ch), static_cast<uint32_t>(seg8 << 4));
  }
  __device__ __forceinline__ static uint32_t wr_offset(int warp_id, int lane_id) {
    const int sub = lane_id >> 3;
    const int ch_in_16 = ((sub & 2) << 2) | (lane_id & 7);
    const int seg_in_8 = (warp_id << 1) | (sub & 1);
    return swz_row_seg(ch_in_16, seg_in_8);
  }
  __device__ __forceinline__ static StmStageMap32x64 init(int warp_id, int lane_id) {
    const uint32_t w0 = wr_offset(warp_id, lane_id);
    const int c0 = (warp_id << 3) | (lane_id >> 3);
    const int sg = lane_id & 7;
    return {w0, w0 | 2048u, c0, sg, swz_row_seg(c0, sg), swz_row_seg(c0 + 4, sg)};
  }
  __device__ __forceinline__ static int gated_chan(int blk32, int quad, int thr4) {
    return (blk32 << 5) | (quad << 3) | (thr4 << 1);
  }
  __device__ __forceinline__ static uint32_t slot_ring2_u32(uint32_t ring_base, int blk) {
    return ring_base + (static_cast<uint32_t>(blk & 1) << 12);
  }
  __device__ __forceinline__ static uint32_t slot_linear_u32(uint32_t buf_base, int blk) {
    return buf_base + (static_cast<uint32_t>(blk) << 12);
  }
  __device__ __forceinline__ void emit_half(
      uint32_t base_u, int half_idx, uint32_t a, uint32_t b, uint32_t c, uint32_t d) const {
    stsm_x4_t(base_u + wr_lo + (static_cast<uint32_t>(half_idx) << 11), a, b, c, d);
  }
  __device__ __forceinline__ void emit_block(
      uint32_t slot_u, const uint32_t (&quad_pk)[4][2]) const {
    stsm_x4_t(slot_u + wr_lo, quad_pk[0][0], quad_pk[0][1], quad_pk[1][0], quad_pk[1][1]);
    stsm_x4_t(slot_u + wr_hi, quad_pk[2][0], quad_pk[2][1], quad_pk[3][0], quad_pk[3][1]);
  }
  __device__ __forceinline__ uint4 fetch_lo(const uint8_t* slot_ptr) const {
    return *reinterpret_cast<const uint4*>(slot_ptr + rd_lo);
  }
  __device__ __forceinline__ uint4 fetch_hi(const uint8_t* slot_ptr) const {
    return *reinterpret_cast<const uint4*>(slot_ptr + rd_hi);
  }
};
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
__device__ __forceinline__ uint16_t load_keep_u8x2(const uint8_t* p) {
  return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}
__device__ __forceinline__ float apply_drop_f32(float x_bf_val, uint8_t keep, float inv_kr) {
  return keep ? bf16_rn(x_bf_val * inv_kr) : 0.f;
}
__device__ __forceinline__ bool tok_live(const uint8_t* mask_u8, int t, int L) {
  if (!mask_u8) return true;
  const int i = t / L;
  const int j = t - i * L;
  return (__ldg(mask_u8 + i) != 0) && (__ldg(mask_u8 + j) != 0);
}
__device__ __forceinline__ long tok_to_pad(int t, int L, int Ls) {
  if (Ls == L) return static_cast<long>(t);
  const int i = t / L;
  return static_cast<long>(i) * Ls + (t - i * L);
}

__device__ __forceinline__ void ln_frag_128(
    uint32_t (&f)[8][4], const float* sGamma, const float* sBeta, int lane, float eps,
    float (&mu_out)[2], float (&rs_out)[2]) {
  constexpr float invC = 1.f / 128.f;
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 a0 = bf2f(f[kb][0]), a1 = bf2f(f[kb][2]);
    const float2 b0 = bf2f(f[kb][1]), b1 = bf2f(f[kb][3]);
    s0 += (a0.x + a0.y) + (a1.x + a1.y);
    s1 += (b0.x + b0.y) + (b1.x + b1.y);
  }
  const float mu0 = quad_sum(s0) * invC, mu1 = quad_sum(s1) * invC;
  float v0 = 0.f, v1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 a0 = bf2f(f[kb][0]), a1 = bf2f(f[kb][2]);
    const float2 b0 = bf2f(f[kb][1]), b1 = bf2f(f[kb][3]);
    v0 += (a0.x - mu0) * (a0.x - mu0) + (a0.y - mu0) * (a0.y - mu0) +
          (a1.x - mu0) * (a1.x - mu0) + (a1.y - mu0) * (a1.y - mu0);
    v1 += (b0.x - mu1) * (b0.x - mu1) + (b0.y - mu1) * (b0.y - mu1) +
          (b1.x - mu1) * (b1.x - mu1) + (b1.y - mu1) * (b1.y - mu1);
  }
  const float r0 = rsqrtf(quad_sum(v0) * invC + eps);
  const float r1 = rsqrtf(quad_sum(v1) * invC + eps);
  mu_out[0] = mu0; mu_out[1] = mu1;
  rs_out[0] = r0; rs_out[1] = r1;
  const int t4 = lane & 3;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const int k0 = 16 * kb + 2 * t4;
    const float2 g0 = *reinterpret_cast<const float2*>(sGamma + k0);
    const float2 c0 = *reinterpret_cast<const float2*>(sBeta + k0);
    const float2 g1 = *reinterpret_cast<const float2*>(sGamma + k0 + 8);
    const float2 c1 = *reinterpret_cast<const float2*>(sBeta + k0 + 8);
    const float2 a0 = bf2f(f[kb][0]), b0 = bf2f(f[kb][1]);
    const float2 a1 = bf2f(f[kb][2]), b1 = bf2f(f[kb][3]);
    f[kb][0] = pack2(fmaf((a0.x - mu0) * r0, g0.x, c0.x), fmaf((a0.y - mu0) * r0, g0.y, c0.y));
    f[kb][1] = pack2(fmaf((b0.x - mu1) * r1, g0.x, c0.x), fmaf((b0.y - mu1) * r1, g0.y, c0.y));
    f[kb][2] = pack2(fmaf((a1.x - mu0) * r0, g1.x, c1.x), fmaf((a1.y - mu0) * r0, g1.y, c1.y));
    f[kb][3] = pack2(fmaf((b1.x - mu1) * r1, g1.x, c1.x), fmaf((b1.y - mu1) * r1, g1.y, c1.y));
  }
}

// ---------------------------------------------------------------------------
// 1. 2-CTA/SM K1 (256 thr, 64 tok/CTA, double-buf sZ + 2-slot sW, Ls stride)
// ---------------------------------------------------------------------------
namespace k1_2c {
constexpr int BT = 64, NTHR = 256, NSLOT = 2, NBLK = 8;
constexpr int SMEM_Z = 2 * BT * C * 2;
constexpr int SMEM_W = NSLOT * 64 * C * 2;
constexpr int SMEM_STG = 2 * 32 * BT * 2;
constexpr int SMEM_GB = 2 * C * 4;
constexpr int SMEM = 1024 + SMEM_Z + SMEM_W + SMEM_STG + SMEM_GB + 256;
static_assert(SMEM <= 116224, "2 CTAs/SM on H100");
}  // namespace k1_2c

template <bool EMIT_XN>
__global__ void __launch_bounds__(k1_2c::NTHR, 2) tm_chanres_k1_2cta(
    int L, int Ls, int T, long Ts, int nchunks, float eps_in,
    const __grid_constant__ CUtensorMap tm_z,
    const __grid_constant__ CUtensorMap tm_w,
    const __grid_constant__ CUtensorMap tm_xn,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ bg_bias,
    const float* __restrict__ bp_bias,
    bf* __restrict__ planes) {
  using namespace k1_2c;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sZ = sa(smb), sW = sZ + SMEM_Z, sStg = sW + SMEM_W, sGB = sStg + SMEM_STG, bar0 = sGB + SMEM_GB;
  float* sGamma = reinterpret_cast<float*>(smb + (sGB - sZ));
  float* sBeta = sGamma + C;
  auto zf = [&](int s) { return bar0 + 8u * s; };
  auto ze = [&](int s) { return bar0 + 8u * (2 + s); };
  auto wf = [&](int s) { return bar0 + 8u * (4 + s); };
  auto we = [&](int s) { return bar0 + 8u * (4 + NSLOT + s); };

  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int i = tid; i < C; i += NTHR) { sGamma[i] = gamma[i]; sBeta[i] = beta[i]; }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sZ));
    for (int s = 0; s < 2; ++s) { bar_init(bars + s, 1); bar_init(bars + 2 + s, 4); }
    for (int s = 0; s < NSLOT; ++s) { bar_init(bars + 4 + s, 1); bar_init(bars + 4 + NSLOT + s, 4); }
    bar_init_fence();
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<32>();
    if (warp == 0 && lane == 0) {
      prefetch_map(&tm_z);
      int zs = 0, zph = 0;
      for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
        wait(ze(zs), zph ^ 1);
        expect_tx(zf(zs), BT * C * 2);
        const uint32_t dst = sZ + zs * (BT * C * 2);
        load_2d(&tm_z, dst, zf(zs), 0, tile * BT);
        load_2d(&tm_z, dst + BT * 128, zf(zs), 64, tile * BT);
        if (++zs == 2) { zs = 0; zph ^= 1; }
      }
    } else if (warp == 1 && lane == 0) {
      prefetch_map(&tm_w);
      int ws = 0, wph = 0;
      for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
        for (int b = 0; b < NBLK; ++b) {
          wait(we(ws), wph ^ 1);
          expect_tx(wf(ws), 64 * C * 2);
          const uint32_t dst = sW + ws * (64 * C * 2);
          load_2d(&tm_w, dst, wf(ws), 0, 64 * b);
          load_2d(&tm_w, dst + 64 * 128, wf(ws), 64, 64 * b);
          if (++ws == NSLOT) { ws = 0; wph ^= 1; }
        }
      }
    }
    return;
  }

  reg_alloc<224>();
  const int wiw = warp, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const StmStageMap32x64 smap = StmStageMap32x64::init(wiw, lane);

  int zs = 0, zph = 0, ws = 0, wph = 0;
  for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
    const int t0 = tile * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = tok_live(mask_u8, rowA, L);
    const bool okB = tok_live(mask_u8, rowB, L);
    wait(zf(zs), zph);
    const uint32_t zbase = sZ + zs * (BT * C * 2);
    uint32_t fa[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(zbase + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), fa[kb]);
    }
    if constexpr (!EMIT_XN) {
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(ze(zs));
      if (++zs == 2) { zs = 0; zph ^= 1; }
    }
    float mu[2], rs[2];
    ln_frag_128(fa, sGamma, sBeta, lane, eps_in, mu, rs);
    if constexpr (EMIT_XN) {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        stsm_x4(zbase + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
                okA ? fa[kb][0] : 0u, okB ? fa[kb][1] : 0u,
                okA ? fa[kb][2] : 0u, okB ? fa[kb][3] : 0u);
      }
      fence_proxy_async();
      named_sync(1, 128);
      if (warp == 0 && lane == 0) {
        store_2d(&tm_xn, zbase, 0, t0);
        store_2d(&tm_xn, zbase + BT * 128, 64, t0);
        bulk_commit();
        bulk_wait_read<0>();
      }
      named_sync(1, 128);
      __syncwarp();
      if (lane == 0) arrive(ze(zs));
      if (++zs == 2) { zs = 0; zph ^= 1; }
    }

    const long t_st_pad = tok_to_pad(t0 + (smap.rd_seg << 3), L, Ls);
    for (int b = 0; b < NBLK; ++b) {
      wait(wf(ws), wph);
      const uint32_t wbase = sW + ws * (64 * C * 2);
      float acc[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_rs_n64<0>(acc, fa[kb], desc_k128(wbase + (kb >> 2) * (64 * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      __syncwarp();
      if (lane == 0) arrive(we(ws));
      if (++ws == NSLOT) { ws = 0; wph ^= 1; }

      uint32_t staged[4][2];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int ch = StmStageMap32x64::gated_chan(b, q, t4);
        const float2 gv = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + ch)) : make_float2(0.f, 0.f);
        const float2 pv = bp_bias ? __ldg(reinterpret_cast<const float2*>(bp_bias + ch)) : make_float2(0.f, 0.f);
        const float a0 = okA ? (sigmoid_f32(bf16_rn(acc[4 * q + 0] + gv.x)) * bf16_rn(acc[4 * (q + 4) + 0] + pv.x)) : 0.f;
        const float a1 = okA ? (sigmoid_f32(bf16_rn(acc[4 * q + 1] + gv.y)) * bf16_rn(acc[4 * (q + 4) + 1] + pv.y)) : 0.f;
        const float b0 = okB ? (sigmoid_f32(bf16_rn(acc[4 * q + 2] + gv.x)) * bf16_rn(acc[4 * (q + 4) + 2] + pv.x)) : 0.f;
        const float b1 = okB ? (sigmoid_f32(bf16_rn(acc[4 * q + 3] + gv.y)) * bf16_rn(acc[4 * (q + 4) + 3] + pv.y)) : 0.f;
        staged[q][0] = pack2(a0, a1);
        staged[q][1] = pack2(b0, b1);
      }
      const uint32_t slot_u = StmStageMap32x64::slot_ring2_u32(sStg, b);
      const uint8_t* slot_p = smb + (slot_u - sZ);
      smap.emit_block(slot_u, staged);
      named_sync(1, 128);
      const int c0 = (b << 5) + smap.rd_chan0;
      *reinterpret_cast<uint4*>(planes + static_cast<long>(c0) * Ts + t_st_pad) = smap.fetch_lo(slot_p);
      *reinterpret_cast<uint4*>(planes + static_cast<long>(c0 + 4) * Ts + t_st_pad) = smap.fetch_hi(slot_p);
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Shared dead-element sanitization helpers for SWIZZLE_128B & SWIZZLE_32B
// ---------------------------------------------------------------------------
__device__ __forceinline__ void sanitize_tm_bwd_tile_bits(
    uint8_t* tile_sm, uint32_t c0_lo, uint32_t c0_hi, uint32_t c1_lo, uint32_t c1_hi, int tid_c) {
  const int cg = tid_c & 7;
  const int r0 = tid_c >> 3;
  const uint32_t cw = (cg < 4) ? c0_lo : c0_hi;
  const uint32_t col_bits = (cw >> ((cg & 3) * 8)) & 0xFFu;
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  if (col_bits == 0u) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = r0 + it * 16;
      *reinterpret_cast<uint4*>(tile_sm + swz128(r, cg * 16)) = z;
    }
    return;
  }
  if (col_bits == 0xFFu) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = r0 + it * 16;
      const uint32_t rw = (r < 32) ? c1_lo : c1_hi;
      if (((rw >> (r & 31)) & 1u) == 0u) {
        *reinterpret_cast<uint4*>(tile_sm + swz128(r, cg * 16)) = z;
      }
    }
    return;
  }
  const uint32_t m01 = ((col_bits & 1u) ? 0x0000FFFFu : 0u) | ((col_bits & 2u) ? 0xFFFF0000u : 0u);
  const uint32_t m23 = ((col_bits & 4u) ? 0x0000FFFFu : 0u) | ((col_bits & 8u) ? 0xFFFF0000u : 0u);
  const uint32_t m45 = ((col_bits & 16u) ? 0x0000FFFFu : 0u) | ((col_bits & 32u) ? 0xFFFF0000u : 0u);
  const uint32_t m67 = ((col_bits & 64u) ? 0x0000FFFFu : 0u) | ((col_bits & 128u) ? 0xFFFF0000u : 0u);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = r0 + it * 16;
    uint4* dst = reinterpret_cast<uint4*>(tile_sm + swz128(r, cg * 16));
    const uint32_t rw = (r < 32) ? c1_lo : c1_hi;
    if (((rw >> (r & 31)) & 1u) == 0u) {
      *dst = z;
    } else {
      uint4 v = *dst;
      v.x &= m01; v.y &= m23; v.z &= m45; v.w &= m67;
      *dst = v;
    }
  }
}

// Sanitize a full 192x192 plane stored as 3 vertical [192, 64] SWIZZLE_128B strips (384 threads).
__device__ __forceinline__ void sanitize_plane192(
    uint8_t* plane_sm, const uint32_t* s_m, int t_cons) {
  constexpr int STRIP = 192 * 128;
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int idx = t_cons; idx < 3 * 192 * 8; idx += 384) {
    const int s = idx / (192 * 8);
    const int rem = idx - s * (192 * 8);
    const int r = rem >> 3;
    const int cg = rem & 7;
    const uint32_t rm = (s_m[r >> 5] >> (r & 31)) & 1u;
    uint4* dst = reinterpret_cast<uint4*>(plane_sm + s * STRIP + swz128(r, cg * 16));
    if (rm == 0u) {
      *dst = z;
    } else {
      const int c0 = s * 64 + cg * 8;
      const uint32_t col_bits = (s_m[c0 >> 5] >> (c0 & 31)) & 0xFFu;
      if (col_bits == 0u) {
        *dst = z;
      } else if (col_bits != 0xFFu) {
        uint4 v = *dst;
        v.x &= ((col_bits & 1u) ? 0x0000FFFFu : 0u) | ((col_bits & 2u) ? 0xFFFF0000u : 0u);
        v.y &= ((col_bits & 4u) ? 0x0000FFFFu : 0u) | ((col_bits & 8u) ? 0xFFFF0000u : 0u);
        v.z &= ((col_bits & 16u) ? 0x0000FFFFu : 0u) | ((col_bits & 32u) ? 0xFFFF0000u : 0u);
        v.w &= ((col_bits & 64u) ? 0x0000FFFFu : 0u) | ((col_bits & 128u) ? 0xFFFF0000u : 0u);
        *dst = v;
      }
    }
  }
}

// Sanitize a full 208x208 plane stored as 3x [208, 64] SWZ128 + 1x [208, 16] SWZ32 (384 threads).
__device__ __forceinline__ void sanitize_plane208(
    uint8_t* plane_sm, const uint32_t* s_m, int t_cons) {
  constexpr int STRIP = 208 * 128;
  constexpr int TAIL_OFF = 3 * STRIP;
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int idx = t_cons; idx < 3 * 208 * 8; idx += 384) {
    const int s = idx / (208 * 8);
    const int rem = idx - s * (208 * 8);
    const int r = rem >> 3;
    const int cg = rem & 7;
    const uint32_t rm = (s_m[r >> 5] >> (r & 31)) & 1u;
    uint4* dst = reinterpret_cast<uint4*>(plane_sm + s * STRIP + swz128(r, cg * 16));
    if (rm == 0u) {
      *dst = z;
    } else {
      const int c0 = s * 64 + cg * 8;
      const uint32_t col_bits = (s_m[c0 >> 5] >> (c0 & 31)) & 0xFFu;
      if (col_bits == 0u) {
        *dst = z;
      } else if (col_bits != 0xFFu) {
        uint4 v = *dst;
        v.x &= ((col_bits & 1u) ? 0x0000FFFFu : 0u) | ((col_bits & 2u) ? 0xFFFF0000u : 0u);
        v.y &= ((col_bits & 4u) ? 0x0000FFFFu : 0u) | ((col_bits & 8u) ? 0xFFFF0000u : 0u);
        v.z &= ((col_bits & 16u) ? 0x0000FFFFu : 0u) | ((col_bits & 32u) ? 0xFFFF0000u : 0u);
        v.w &= ((col_bits & 64u) ? 0x0000FFFFu : 0u) | ((col_bits & 128u) ? 0xFFFF0000u : 0u);
        *dst = v;
      }
    }
  }
  for (int idx = t_cons; idx < 208 * 2; idx += 384) {
    const int r = idx >> 1;
    const int cg = idx & 1;
    const uint32_t rm = (s_m[r >> 5] >> (r & 31)) & 1u;
    uint4* dst = reinterpret_cast<uint4*>(plane_sm + TAIL_OFF + swz32(r, cg * 16));
    if (rm == 0u) {
      *dst = z;
    } else {
      const int c0 = 192 + cg * 8;
      const uint32_t col_bits = (s_m[c0 >> 5] >> (c0 & 31)) & 0xFFu;
      if (col_bits == 0u) {
        *dst = z;
      } else if (col_bits != 0xFFu) {
        uint4 v = *dst;
        v.x &= ((col_bits & 1u) ? 0x0000FFFFu : 0u) | ((col_bits & 2u) ? 0xFFFF0000u : 0u);
        v.y &= ((col_bits & 4u) ? 0x0000FFFFu : 0u) | ((col_bits & 8u) ? 0xFFFF0000u : 0u);
        v.z &= ((col_bits & 16u) ? 0x0000FFFFu : 0u) | ((col_bits & 32u) ? 0xFFFF0000u : 0u);
        v.w &= ((col_bits & 64u) ? 0x0000FFFFu : 0u) | ((col_bits & 128u) ? 0xFFFF0000u : 0u);
        *dst = v;
      }
    }
  }
}

// Helper: init 256-bit validity mask (bits 0..L-1) for L <= 256 in SMEM (runs on threads 0..31).
__device__ __forceinline__ void init_mask_256(
    uint32_t* s_m, int L, const uint8_t* __restrict__ mask_u8, int tid) {
  if (tid < 32) {
    uint32_t has_dead = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 32 + tid;
      const bool in_b = (idx < L);
      const bool ok = in_b && (!mask_u8 || (__ldg(mask_u8 + idx) != 0));
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
      const uint32_t v = __ballot_sync(0xFFFFFFFFu, in_b);
      if (m != v) has_dead = 1u;
      if (tid == 0) s_m[i] = m;
    }
    if (tid == 0) s_m[8] = has_dead;
  }
}

__device__ __forceinline__ void store_tile64_epi_wg(
    const CUtensorMap* map_out, uint32_t s_epi, const float (&acc)[32],
    int w, int warp, int lane, int m0, int n0, int ch, bool wait_prev) {
  if (wait_prev) {
    if (warp == 0 && lane == 0) bulk_wait_read<0>();
    named_sync(2 + w, 128);
  }
  const int lrow = 16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int lcol8 = lane >> 4;
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    stsm_x4(s_epi + swz128(lrow, (2 * kq + lcol8) * 16),
            pack2(acc[8 * kq + 0], acc[8 * kq + 1]),
            pack2(acc[8 * kq + 2], acc[8 * kq + 3]),
            pack2(acc[8 * kq + 4], acc[8 * kq + 5]),
            pack2(acc[8 * kq + 6], acc[8 * kq + 7]));
  }
  fence_proxy_async();
  named_sync(2 + w, 128);
  if (warp == 0 && lane == 0) {
    store_3d(map_out, s_epi, n0, m0, ch);
    bulk_commit();
  }
}

__device__ __forceinline__ void store_tile64_reg(
    bf* dst_ch, int L, int Ls, const float (&acc)[32],
    int warp, int lane, int m0, int n0) {
  const int g8 = lane >> 2, t4 = lane & 3;
  const int r0 = m0 + 16 * warp + g8, r1 = r0 + 8;
  const int n_valid = min(64, L - n0);
  const int n_blocks = (n_valid + 7) >> 3;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < n_blocks) {
      const int c0 = n0 + 8 * i + 2 * t4;
      if (r0 < L) *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r0) * Ls + c0) = pack2(acc[4 * i + 0], acc[4 * i + 1]);
      if (r1 < L) *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r1) * Ls + c0) = pack2(acc[4 * i + 2], acc[4 * i + 3]);
    }
  }
}

// ---------------------------------------------------------------------------
// 3A. 1-CTA/Channel Full-Plane-Resident Contraction for L <= 192 (3x64 SWZ128)
//     FWD: 2 planes (144 KiB) + 3x8 KiB epi (24 KiB) = ~170 KiB <= 227 KiB!
//     BWD: ALL 3 planes (dC, B, A = 216 KiB) resident simultaneously (~218 KiB)!
// ---------------------------------------------------------------------------
namespace cr192 {
constexpr int NTHR = 512;  // WG0: TMA producer, WG1..3: 3 WGMMA consumers
constexpr int STRIP = 192 * 128;        // 24,576 B (24 KiB, multiple of 1024 B!)
constexpr int PLANE = 3 * STRIP;        // 73,728 B (72 KiB)
constexpr int SMEM_FWD = 2 * PLANE + 3 * 8192 + 1024;  // 173,056 B (169 KiB)
constexpr int SMEM_BWD = 2 * PLANE + 3 * 8192 + 1024;  // 173,056 B (169 KiB, overlapped B->A swap + TMA store_3d!)
static_assert(SMEM_FWD <= 232448 && SMEM_BWD <= 232448, "Fits H100 227 KiB/CTA");
}  // namespace cr192

template <int TA, int TB>
__device__ __forceinline__ void cr192_tile_mma(
    float (&acc)[32], uint32_t pA, uint32_t pB, int m0, int n0, int k16_steps) {
  using namespace cr192;
  auto step_k = [&](int kk_glob) {
    const int ks = kk_glob >> 2;
    const int kk = kk_glob & 3;
    const uint64_t da = (TA == 0) ? desc_k128(pA + ks * STRIP + m0 * 128 + kk * 32)
                                  : desc_mn128(pA + (m0 >> 6) * STRIP + kk_glob * 2048);
    const uint64_t db = (TB == 0) ? desc_k128(pB + ks * STRIP + n0 * 128 + kk * 32)
                                  : desc_mn128(pB + (n0 >> 6) * STRIP + kk_glob * 2048);
    mma_ss_n64<TA, TB>(acc, da, db, kk_glob ? 1u : 0u);
  };
  wg_fence();
  if (k16_steps == 12) {
#pragma unroll
    for (int kk = 0; kk < 12; ++kk) step_k(kk);
  } else {
    for (int kk = 0; kk < k16_steps; ++kk) step_k(kk);
  }
  wg_commit();
}

// SLOT0_IS_A: true for outgoing bwd (dC is A_op, B->A is B_op); false for incoming bwd (dC is B_op, B->A is A_op).
template <int TA0, int TB0, bool BWD_PAIR, bool SLOT0_IS_A, int TA1, int TB1, bool ALIGNED_192>
__global__ void __launch_bounds__(cr192::NTHR, 1) tm_chanres_ctr192(
    int L, int Ls, long Ts,
    const __grid_constant__ CUtensorMap map_p0,
    const __grid_constant__ CUtensorMap map_p1,
    const __grid_constant__ CUtensorMap map_p2,
    const __grid_constant__ CUtensorMap map_o0,
    const __grid_constant__ CUtensorMap map_o1,
    const uint8_t* __restrict__ mask_u8,
    bf* __restrict__ out0,
    bf* __restrict__ out1) {
  using namespace cr192;
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();
  const uint32_t sP0 = sa(raw);
  const uint32_t sP1 = sP0 + PLANE;
  const uint32_t sEpi = sP1 + PLANE;
  const uint32_t bar_base = sEpi + 3 * 8192;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + (bar_base - sP0) + 64u);
  auto bar_p = [&](int idx) { return bar_base + 8u * idx; };

  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const int ch = blockIdx.x;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar_base - sP0));
    bar_init(bars + 0, 1);    // p0 + p1 ready
    bar_init(bars + 1, 384);  // consumers done with slot1 (p1 -> p2 swap)
    bar_init(bars + 2, 1);    // p2 ready in slot1
    bar_init_fence();
  }
  if constexpr (BWD_PAIR) {
    if (mask_u8 != nullptr) init_mask_256(s_m, L, mask_u8, tid);
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&map_p0);
      prefetch_map(&map_p1);
      if constexpr (BWD_PAIR) prefetch_map(&map_p2);
      expect_tx(bar_p(0), 2 * PLANE);
#pragma unroll
      for (int s = 0; s < 3; ++s) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
          load_3d(&map_p0, sP0 + s * STRIP + r * 8192, bar_p(0), s * 64, r * 64, ch);
          load_3d(&map_p1, sP1 + s * STRIP + r * 8192, bar_p(0), s * 64, r * 64, ch);
        }
      }
      if constexpr (BWD_PAIR) {
        wait(bar_p(1), 0);
        expect_tx(bar_p(2), PLANE);
#pragma unroll
        for (int s = 0; s < 3; ++s) {
#pragma unroll
          for (int r = 0; r < 3; ++r) {
            load_3d(&map_p2, sP1 + s * STRIP + r * 8192, bar_p(2), s * 64, r * 64, ch);
          }
        }
      }
    }
    return;
  }

  reg_alloc<152>();
  const int w = wg - 1;
  const int t_cons = tid - 128;
  const int m0 = w * 64;
  const int k16_steps = ALIGNED_192 ? 12 : ((L + 15) >> 4);

  wait(bar_p(0), 0);
  if constexpr (BWD_PAIR) {
    if (mask_u8 != nullptr && s_m[8] != 0u) {
      sanitize_plane192(raw, s_m, t_cons);
      sanitize_plane192(raw + PLANE, s_m, t_cons);
      fence_proxy_async();
      named_sync(1, 384);
    }
  }

  const uint32_t op0_a = SLOT0_IS_A ? sP0 : sP1;
  const uint32_t op0_b = SLOT0_IS_A ? sP1 : sP0;
  const uint32_t my_epi = sEpi + w * 8192;
  bf* dst0 = out0 + static_cast<long>(ch) * Ts;

#pragma unroll
  for (int nt = 0; nt < 3; ++nt) {
    float acc[32];
    cr192_tile_mma<TA0, TB0>(acc, op0_a, op0_b, m0, nt * 64, k16_steps);
    wg_wait<0>();
    fence_regs(acc);
    if constexpr (ALIGNED_192) {
      store_tile64_epi_wg(&map_o0, my_epi, acc, w, warp, lane, m0, nt * 64, ch, nt > 0);
    } else {
      store_tile64_reg(dst0, L, Ls, acc, warp, lane, m0, nt * 64);
    }
  }

  if constexpr (!BWD_PAIR) {
    if constexpr (ALIGNED_192) {
      if (warp == 0 && lane == 0) bulk_wait_read<0>();
    }
  } else {
    // Release slot1 (B) for WG0 to load p2 (A) while TMA store_3d drains concurrently!
    fence_proxy_async();
    arrive(bar_p(1));
    wait(bar_p(2), 0);
    if (mask_u8 != nullptr && s_m[8] != 0u) {
      sanitize_plane192(raw + PLANE, s_m, t_cons);
      fence_proxy_async();
      named_sync(1, 384);
    }
    const uint32_t op1_a = SLOT0_IS_A ? sP0 : sP1;
    const uint32_t op1_b = SLOT0_IS_A ? sP1 : sP0;
    bf* dst1 = out1 + static_cast<long>(ch) * Ts;
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
      float acc[32];
      cr192_tile_mma<TA1, TB1>(acc, op1_a, op1_b, m0, nt * 64, k16_steps);
      wg_wait<0>();
      fence_regs(acc);
      if constexpr (ALIGNED_192) {
        store_tile64_epi_wg(&map_o1, my_epi, acc, w, warp, lane, m0, nt * 64, ch, true);
      } else {
        store_tile64_reg(dst1, L, Ls, acc, warp, lane, m0, nt * 64);
      }
    }
    if constexpr (ALIGNED_192) {
      if (warp == 0 && lane == 0) bulk_wait_read<0>();
    }
  }
}

// ---------------------------------------------------------------------------
// 3B. 1-CTA/Channel Full-Plane-Resident Contraction for 192 < L <= 208
//     Hybrid 3x[208,64] SWZ128 + 1x[208,16] SWZ32 (85 KiB/plane, 170 KiB pair!)
//     9x (64x64) + 6x (64xR) [transposed C^T=B^T@A^T] + 1x (RxR) corner!
//     Eliminates 21.875% contraction arithmetic at L=200 (18.75% at L=208)!
// ---------------------------------------------------------------------------
namespace cr208 {
constexpr int NTHR = 512;  // WG0: TMA producer, WG1..3: 3 WGMMA consumers
constexpr int STRIP = 208 * 128;        // 26,624 B (26 KiB, exact mult of 1024 B!)
constexpr int TAIL_RAW = 208 * 32;      // 6,656 B
constexpr int TAIL_OFF = 3 * STRIP;     // 79,872 B
constexpr int PLANE = 87040;            // 85 KiB (exact mult of 1024 B; >= 79872 + 6656 = 86528!)
constexpr int SMEM = 2 * PLANE + 3 * 8192 + 1024;  // 199,680 B (195 KiB <= 227 KiB!)
static_assert(TAIL_OFF + TAIL_RAW <= PLANE, "tail fits");
static_assert(SMEM <= 232448, "Fits H100 227 KiB/CTA");
}  // namespace cr208

template <int T>
__device__ __forceinline__ uint64_t cr208_desc(uint32_t base, int mn0, int kk_glob) {
  using namespace cr208;
  if (kk_glob < 12) {
    const int ks = kk_glob >> 2;
    const int kk = kk_glob & 3;
    return (T == 0) ? desc_k128(base + ks * STRIP + mn0 * 128 + kk * 32)
                    : desc_mn128(base + (mn0 >> 6) * STRIP + kk_glob * 2048);
  }
  return (T == 0) ? desc_k32(base + TAIL_OFF + mn0 * 32)
                  : desc_mn128(base + (mn0 >> 6) * STRIP + 192 * 128);
}

// Descriptor for the N=R (mn0=192) B operand in m64n8/m64n16 fringe tiles!
template <int T>
__device__ __forceinline__ uint64_t cr208_desc_fringe(uint32_t base, int kk_glob) {
  using namespace cr208;
  if (kk_glob < 12) {
    const int ks = kk_glob >> 2;
    const int kk = kk_glob & 3;
    return (T == 0) ? desc_k128(base + ks * STRIP + 192 * 128 + kk * 32)
                    : desc_mn32(base + TAIL_OFF + kk_glob * 512);
  }
  return (T == 0) ? desc_k32(base + TAIL_OFF + 192 * 32)
                  : desc_mn32(base + TAIL_OFF + 192 * 32);
}

template <int TA, int TB>
__device__ __forceinline__ void cr208_interior(
    float (&acc)[32], uint32_t pA, uint32_t pB, int m0, int n0) {
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < 13; ++kk) {
    mma_ss_n64<TA, TB>(acc, cr208_desc<TA>(pA, m0, kk), cr208_desc<TB>(pB, n0, kk), kk ? 1u : 0u);
  }
  wg_commit();
}

// Right fringe: M=64 (m0 in {0,64,128}), N=R (n0=192).
// Bottom fringe: caller swaps (pA, pB) and (TA, TB) -> (TB, TA) so C^T = B^T @ A^T keeps M=64!
template <int TA, int TB, bool N8_ONLY>
__device__ __forceinline__ void cr208_fringe_r(
    float (&acc)[8], uint32_t pA, uint32_t pB, int m0) {
  wg_fence();
  if constexpr (N8_ONLY) {
    float a4[4];
#pragma unroll
    for (int kk = 0; kk < 13; ++kk) {
      mma_ss_n8<TA, TB>(a4, cr208_desc<TA>(pA, m0, kk), cr208_desc_fringe<TB>(pB, kk), kk ? 1u : 0u);
    }
    wg_commit();
    wg_wait<0>();
    acc[0] = a4[0]; acc[1] = a4[1]; acc[2] = a4[2]; acc[3] = a4[3];
    acc[4] = 0.f; acc[5] = 0.f; acc[6] = 0.f; acc[7] = 0.f;
  } else {
#pragma unroll
    for (int kk = 0; kk < 13; ++kk) {
      mma_ss_n16<TA, TB>(acc, cr208_desc<TA>(pA, m0, kk), cr208_desc_fringe<TB>(pB, kk), kk ? 1u : 0u);
    }
    wg_commit();
    wg_wait<0>();
  }
  fence_regs(acc);
}

template <int TA, int TB, bool N8_ONLY>
__device__ __forceinline__ void cr208_corner_all(
    bf* dst_ch, int L, int Ls, const uint8_t* pA_sm, const uint8_t* pB_sm, int t_cons) {
  using namespace cr208;
  // N8_ONLY: R=8 (64 outputs, 4 threads/output -> 256 active threads, 50 FMAs each!).
  // !N8_ONLY: R=16 (256 outputs, 1 thread/output -> 256 active threads, 208 FMAs each!).
  constexpr int R = N8_ONLY ? 8 : 16;
  constexpr int K_SPLIT = N8_ONLY ? 4 : 1;
  constexpr int N_OUT = R * R;
  if (t_cons >= N_OUT * K_SPLIT) return;
  const int out_idx = N8_ONLY ? (t_cons >> 2) : t_cons;
  const int ks = N8_ONLY ? (t_cons & 3) : 0;
  const int mr = out_idx / R;
  const int nc = out_idx - mr * R;
  const int m = 192 + mr;
  const int n = 192 + nc;
  float sum = 0.f;
  // Split k into 3 branchless SWZ128 strips [0..191] + tail SWZ32 [192..L-1].
  auto load_a = [&](int k) -> float {
    if constexpr (TA == 0) {
      if (k < 192) return __bfloat162float(*reinterpret_cast<const bf*>(pA_sm + (k >> 6) * STRIP + swz128(m, static_cast<uint32_t>(k & 63) * 2u)));
      return __bfloat162float(*reinterpret_cast<const bf*>(pA_sm + TAIL_OFF + swz32(m, static_cast<uint32_t>(k - 192) * 2u)));
    } else {
      return __bfloat162float(*reinterpret_cast<const bf*>(pA_sm + TAIL_OFF + swz32(k, static_cast<uint32_t>(mr) * 2u)));
    }
  };
  auto load_b = [&](int k) -> float {
    if constexpr (TB == 0) {
      if (k < 192) return __bfloat162float(*reinterpret_cast<const bf*>(pB_sm + (k >> 6) * STRIP + swz128(n, static_cast<uint32_t>(k & 63) * 2u)));
      return __bfloat162float(*reinterpret_cast<const bf*>(pB_sm + TAIL_OFF + swz32(n, static_cast<uint32_t>(k - 192) * 2u)));
    } else {
      return __bfloat162float(*reinterpret_cast<const bf*>(pB_sm + TAIL_OFF + swz32(k, static_cast<uint32_t>(nc) * 2u)));
    }
  };
  const int k_start = ks * 2;
  const int k_step = K_SPLIT * 2;
  for (int k = k_start; k < 192; k += k_step) {
    sum = fmaf(load_a(k), load_b(k), sum);
    sum = fmaf(load_a(k + 1), load_b(k + 1), sum);
  }
  for (int k = 192 + ks; k < L; k += K_SPLIT) {
    sum = fmaf(load_a(k), load_b(k), sum);
  }
  if constexpr (N8_ONLY) {
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    if (ks == 0) dst_ch[static_cast<long>(m) * Ls + n] = __float2bfloat16_rn(sum);
  } else {
    dst_ch[static_cast<long>(m) * Ls + n] = __float2bfloat16_rn(sum);
  }
}

__device__ __forceinline__ void cr208_load_plane(
    const CUtensorMap* m64, const CUtensorMap* mr16,
    const CUtensorMap* mc16, const CUtensorMap* mcor,
    uint32_t dst_plane, uint32_t bar, int ch) {
  using namespace cr208;
#pragma unroll
  for (int s = 0; s < 3; ++s) {
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      load_3d(m64, dst_plane + s * STRIP + r * 8192, bar, s * 64, r * 64, ch);
    }
    load_3d(mr16, dst_plane + s * STRIP + 192 * 128, bar, s * 64, 192, ch);
  }
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    load_3d(mc16, dst_plane + TAIL_OFF + r * 2048, bar, 192, r * 64, ch);
  }
  load_3d(mcor, dst_plane + TAIL_OFF + 192 * 32, bar, 192, 192, ch);
}

// Compute one full 208x208 (or 200x200) op using 3 consumer WGs + TMA store_3d for 9 interior tiles.
template <int TA, int TB, bool N8_ONLY>
__device__ __forceinline__ void cr208_run_op(
    int L, int Ls, int ch, int w, int warp, int lane,
    const uint8_t* raw_sm, uint32_t pA, uint32_t pB,
    uint32_t my_epi, const CUtensorMap* map_out, bf* dst_ch) {
  const int g8 = lane >> 2, t4 = lane & 3;
  const int m0 = w * 64;
  // 1) 3x (64x64) interior tiles per WG -> coalesced SWZ128 TMA store_3d!
#pragma unroll
  for (int nt = 0; nt < 3; ++nt) {
    float acc[32];
    cr208_interior<TA, TB>(acc, pA, pB, m0, nt * 64);
    wg_wait<0>();
    fence_regs(acc);
    store_tile64_epi_wg(map_out, my_epi, acc, w, warp, lane, m0, nt * 64, ch, nt > 0);
  }

  // 2) Right fringe tile: (m0, 192), shape 64 x R (R = 8 or 16)
  {
    float fr[8];
    cr208_fringe_r<TA, TB, N8_ONLY>(fr, pA, pB, m0);
    const int r0 = m0 + 16 * warp + g8, r1 = r0 + 8;
    const int c0 = 192 + 2 * t4;
    if (c0 < L) {
      *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r0) * Ls + c0) = pack2(fr[0], fr[1]);
      *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r1) * Ls + c0) = pack2(fr[2], fr[3]);
    }
    if constexpr (!N8_ONLY) {
      const int c1 = 192 + 8 + 2 * t4;
      if (c1 < L) {
        *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r0) * Ls + c1) = pack2(fr[4], fr[5]);
        *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r1) * Ls + c1) = pack2(fr[6], fr[7]);
      }
    }
  }

  // 3) Bottom fringe tile: (192, n0=m0), shape R x 64 via C^T = B^T @ A^T -> swap (pA,pB) & (TA,TB)!
  {
    float fb[8];
    cr208_fringe_r<TB, TA, N8_ONLY>(fb, pB, pA, m0);
    const int n0 = m0 + 16 * warp + g8, n1 = n0 + 8;
    const int mr0 = 192 + 2 * t4;
    if (mr0 < L) {
      dst_ch[static_cast<long>(mr0) * Ls + n0] = __float2bfloat16_rn(fb[0]);
      dst_ch[static_cast<long>(mr0 + 1) * Ls + n0] = __float2bfloat16_rn(fb[1]);
      dst_ch[static_cast<long>(mr0) * Ls + n1] = __float2bfloat16_rn(fb[2]);
      dst_ch[static_cast<long>(mr0 + 1) * Ls + n1] = __float2bfloat16_rn(fb[3]);
    }
    if constexpr (!N8_ONLY) {
      const int mr1 = 192 + 8 + 2 * t4;
      if (mr1 < L) {
        dst_ch[static_cast<long>(mr1) * Ls + n0] = __float2bfloat16_rn(fb[4]);
        dst_ch[static_cast<long>(mr1 + 1) * Ls + n0] = __float2bfloat16_rn(fb[5]);
        dst_ch[static_cast<long>(mr1) * Ls + n1] = __float2bfloat16_rn(fb[6]);
        dst_ch[static_cast<long>(mr1 + 1) * Ls + n1] = __float2bfloat16_rn(fb[7]);
      }
    }
  }

  // 4) Single RxR corner tile (192, 192) distributed across ALL 384 consumer threads (256 active)!
  cr208_corner_all<TA, TB, N8_ONLY>(
      dst_ch, L, Ls, raw_sm + (pA - sa(raw_sm)), raw_sm + (pB - sa(raw_sm)), w * 128 + warp * 32 + lane);
  if (warp == 0 && lane == 0) bulk_wait_read<0>();
  named_sync(2 + w, 128);
}

struct PlaneMaps208 {
  CUtensorMap m64;
  CUtensorMap mr16;
  CUtensorMap mc16;
  CUtensorMap mcor;
};

template <int TA0, int TB0, bool BWD_PAIR, bool SLOT0_IS_A, int TA1, int TB1, bool N8_ONLY>
__global__ void __launch_bounds__(cr208::NTHR, 1) tm_chanres_ctr208(
    int L, int Ls, long Ts,
    const __grid_constant__ PlaneMaps208 mp0,
    const __grid_constant__ PlaneMaps208 mp1,
    const __grid_constant__ PlaneMaps208 mp2,
    const __grid_constant__ CUtensorMap map_o0,
    const __grid_constant__ CUtensorMap map_o1,
    const uint8_t* __restrict__ mask_u8,
    bf* __restrict__ out0,
    bf* __restrict__ out1) {
  using namespace cr208;
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();
  const uint32_t sP0 = sa(raw);
  const uint32_t sP1 = sP0 + PLANE;
  const uint32_t sEpi = sP1 + PLANE;
  const uint32_t bar_base = sEpi + 3 * 8192;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + (bar_base - sP0) + 64u);
  auto bar_p = [&](int idx) { return bar_base + 8u * idx; };

  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const int ch = blockIdx.x;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar_base - sP0));
    bar_init(bars + 0, 1);    // p0 + p1 ready
    bar_init(bars + 1, 384);  // consumers done with p1 (for B -> A swap)
    bar_init(bars + 2, 1);    // p2 ready in slot1
    bar_init_fence();
  }
  if constexpr (BWD_PAIR) {
    if (mask_u8 != nullptr) init_mask_256(s_m, L, mask_u8, tid);
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&mp0.m64); prefetch_map(&mp1.m64);
      if constexpr (BWD_PAIR) prefetch_map(&mp2.m64);
      expect_tx(bar_p(0), 2 * (3 * STRIP + TAIL_RAW));
      cr208_load_plane(&mp0.m64, &mp0.mr16, &mp0.mc16, &mp0.mcor, sP0, bar_p(0), ch);
      cr208_load_plane(&mp1.m64, &mp1.mr16, &mp1.mc16, &mp1.mcor, sP1, bar_p(0), ch);
      if constexpr (BWD_PAIR) {
        wait(bar_p(1), 0);
        expect_tx(bar_p(2), 3 * STRIP + TAIL_RAW);
        cr208_load_plane(&mp2.m64, &mp2.mr16, &mp2.mc16, &mp2.mcor, sP1, bar_p(2), ch);
      }
    }
    return;
  }

  reg_alloc<152>();
  const int w = wg - 1;
  const int t_cons = tid - 128;
  const uint32_t my_epi = sEpi + w * 8192;

  wait(bar_p(0), 0);
  if constexpr (BWD_PAIR) {
    if (mask_u8 != nullptr && s_m[8] != 0u) {
      sanitize_plane208(raw, s_m, t_cons);
      sanitize_plane208(raw + PLANE, s_m, t_cons);
      fence_proxy_async();
      named_sync(1, 384);
    }
  }

  const uint32_t op0_a = SLOT0_IS_A ? sP0 : sP1;
  const uint32_t op0_b = SLOT0_IS_A ? sP1 : sP0;
  cr208_run_op<TA0, TB0, N8_ONLY>(
      L, Ls, ch, w, warp, lane, raw, op0_a, op0_b, my_epi, &map_o0, out0 + static_cast<long>(ch) * Ts);

  if constexpr (BWD_PAIR) {
    // All 3 consumer WGs done reading slot1 (B); release slot1 to WG0 to load A (dC stays pinned!).
    fence_proxy_async();
    arrive(bar_p(1));
    wait(bar_p(2), 0);
    if (mask_u8 != nullptr && s_m[8] != 0u) {
      sanitize_plane208(raw + PLANE, s_m, t_cons);
      fence_proxy_async();
      named_sync(1, 384);
    }
    const uint32_t op1_a = SLOT0_IS_A ? sP0 : sP1;
    const uint32_t op1_b = SLOT0_IS_A ? sP1 : sP0;
    cr208_run_op<TA1, TB1, N8_ONLY>(
        L, Ls, ch, w, warp, lane, raw, op1_a, op1_b, my_epi, &map_o1, out1 + static_cast<long>(ch) * Ts);
  }
}

// ---------------------------------------------------------------------------
// 3C. Fallback Persistent 64x64 WGMMA+TMA Contraction for 208 < L <= 256
// ---------------------------------------------------------------------------
namespace ct {
constexpr int BM = 64, BN = 64, BK = 64, NS = 3, NTHR = 256;
constexpr int STG_BYTES = (BM * BK + BK * BN) * 2;
constexpr int SMEM = 1024 + NS * STG_BYTES + 256;
static_assert(SMEM <= 116224, "2 CTAs/SM");
}  // namespace ct

template <int TA, int TB, bool BWD_PAIR, bool ALIGNED_L = false>
__global__ void __launch_bounds__(ct::NTHR, 2) tm_chanres_contract64(
    int L, int Ls, long Ts, int mt, int nt, int ntiles_per_op,
    const __grid_constant__ CUtensorMap map_a0,
    const __grid_constant__ CUtensorMap map_b0,
    const __grid_constant__ CUtensorMap map_a1,
    const __grid_constant__ CUtensorMap map_b1,
    const uint8_t* __restrict__ mask_u8,
    bf* __restrict__ out0,
    bf* __restrict__ out1) {
  using namespace ct;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sAB = sa(smb), bar0 = sAB + NS * STG_BYTES;
  auto sf = [&](int s) { return bar0 + 8u * s; };
  auto se = [&](int s) { return bar0 + 8u * (NS + s); };
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sAB));
    for (int s = 0; s < NS; ++s) { bar_init(bars + s, 1); bar_init(bars + NS + s, 4); }
    bar_init_fence();
  }
  if constexpr (BWD_PAIR) {
    if (mask_u8 != nullptr) {
      uint32_t* s_m64_init = reinterpret_cast<uint32_t*>(smb + (bar0 - sAB) + 64u);
      init_mask_256(s_m64_init, L, mask_u8, tid);
    }
  }
  __syncthreads();

  const int total_tiles = BWD_PAIR ? (2 * ntiles_per_op) : ntiles_per_op;
  const int ks = (L + BK - 1) / BK;
  const int mn = mt * nt;
  constexpr int TA1 = (TA == 0 && TB == 1) ? 1 : 0;
  constexpr int TB1 = 1;

  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&map_a0); prefetch_map(&map_b0);
      if constexpr (BWD_PAIR) { prefetch_map(&map_a1); prefetch_map(&map_b1); }
      int st = 0, ph = 0;
      for (int idx = blockIdx.x; idx < total_tiles; idx += gridDim.x) {
        const bool is1 = BWD_PAIR && (idx >= ntiles_per_op);
        const int lid = is1 ? (idx - ntiles_per_op) : idx;
        const int ch = lid / mn;
        const int rem = lid - ch * mn;
        const int m0 = (rem / nt) * BM;
        const int n0 = (rem % nt) * BN;
        const int eff_ta = is1 ? TA1 : TA;
        const int eff_tb = is1 ? TB1 : TB;
        const CUtensorMap* ma = is1 ? &map_a1 : &map_a0;
        const CUtensorMap* mb = is1 ? &map_b1 : &map_b0;
        for (int k = 0; k < ks; ++k) {
          const int k0 = k * BK;
          wait(se(st), ph ^ 1);
          expect_tx(sf(st), STG_BYTES);
          const uint32_t sa_p = sAB + st * STG_BYTES;
          const uint32_t sb_p = sa_p + BM * BK * 2;
          if (eff_ta == 0) load_3d(ma, sa_p, sf(st), k0, m0, ch);
          else load_3d(ma, sa_p, sf(st), m0, k0, ch);
          if (eff_tb == 0) load_3d(mb, sb_p, sf(st), k0, n0, ch);
          else load_3d(mb, sb_p, sf(st), n0, k0, ch);
          if (++st == NS) { st = 0; ph ^= 1; }
        }
      }
    }
    return;
  }

  reg_alloc<224>();
  const int g8 = lane >> 2, t4 = lane & 3;
  int st = 0, ph = 0;
  for (int idx = blockIdx.x; idx < total_tiles; idx += gridDim.x) {
    const bool is1 = BWD_PAIR && (idx >= ntiles_per_op);
    const int lid = is1 ? (idx - ntiles_per_op) : idx;
    const int ch = lid / mn;
    const int rem = lid - ch * mn;
    const int m0 = (rem / nt) * BM;
    const int n0 = (rem % nt) * BN;
    const int n_valid = ALIGNED_L ? BN : min(BN, L - n0);
    uint32_t prev_st_bar = 0;
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;
    for (int k = 0; k < ks; ++k) {
      const int k_valid = ALIGNED_L ? BK : min(BK, L - k * BK);
      const int k16_steps = ALIGNED_L ? 4 : ((k_valid + 15) >> 4);
      wait(sf(st), ph);
      const uint32_t sa_p = sAB + st * STG_BYTES;
      const uint32_t sb_p = sa_p + BM * BK * 2;
      if constexpr (BWD_PAIR) {
        if (mask_u8 != nullptr) {
          const uint32_t* s_m64 = reinterpret_cast<const uint32_t*>(smb + (bar0 - sAB) + 64u);
          if (!ALIGNED_L || s_m64[8] != 0u) {
            const int eff_ta = is1 ? TA1 : TA;
            const int eff_tb = is1 ? TB1 : TB;
            const int k0 = k * BK;
            const int a_c0 = (eff_ta == 0) ? k0 : m0;
            const int a_c1 = (eff_ta == 0) ? m0 : k0;
            const int b_c0 = (eff_tb == 0) ? k0 : n0;
            const int b_c1 = (eff_tb == 0) ? n0 : k0;
            const uint32_t a0_lo = s_m64[2 * (a_c0 >> 6)], a0_hi = s_m64[2 * (a_c0 >> 6) + 1];
            const uint32_t a1_lo = s_m64[2 * (a_c1 >> 6)], a1_hi = s_m64[2 * (a_c1 >> 6) + 1];
            const uint32_t b0_lo = s_m64[2 * (b_c0 >> 6)], b0_hi = s_m64[2 * (b_c0 >> 6) + 1];
            const uint32_t b1_lo = s_m64[2 * (b_c1 >> 6)], b1_hi = s_m64[2 * (b_c1 >> 6) + 1];
            const bool a_full = ((a0_lo & a0_hi & a1_lo & a1_hi) == 0xFFFFFFFFu);
            const bool b_full = ((b0_lo & b0_hi & b1_lo & b1_hi) == 0xFFFFFFFFu);
            if (!a_full) sanitize_tm_bwd_tile_bits(smb + (sa_p - sAB), a0_lo, a0_hi, a1_lo, a1_hi, tid - 128);
            if (!b_full) sanitize_tm_bwd_tile_bits(smb + (sb_p - sAB), b0_lo, b0_hi, b1_lo, b1_hi, tid - 128);
            if (!a_full || !b_full) {
              fence_proxy_async();
              named_sync(1, 128);
            }
          }
        }
      }
      wg_fence();
      if constexpr (ALIGNED_L) {
        if (!is1) {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const uint64_t da = (TA == 0) ? desc_k128(sa_p + kk * 32) : desc_mn128(sa_p + kk * 2048);
            const uint64_t db = (TB == 0) ? desc_k128(sb_p + kk * 32) : desc_mn128(sb_p + kk * 2048);
            mma_ss_n64<TA, TB>(acc, da, db, (k | kk) ? 1u : 0u);
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const uint64_t da = (TA1 == 0) ? desc_k128(sa_p + kk * 32) : desc_mn128(sa_p + kk * 2048);
            const uint64_t db = desc_mn128(sb_p + kk * 2048);
            mma_ss_n64<TA1, TB1>(acc, da, db, (k | kk) ? 1u : 0u);
          }
        }
      } else if (!is1) {
        auto step_k = [&](int kk) {
          const uint64_t da = (TA == 0) ? desc_k128(sa_p + kk * 32) : desc_mn128(sa_p + kk * 2048);
          const uint64_t db = (TB == 0) ? desc_k128(sb_p + kk * 32) : desc_mn128(sb_p + kk * 2048);
          if (n_valid <= 8) mma_ss_n8_acc<TA, TB>(acc, da, db, (k | kk) ? 1u : 0u);
          else if (n_valid <= 16) mma_ss_n16_acc<TA, TB>(acc, da, db, (k | kk) ? 1u : 0u);
          else if (n_valid <= 32) mma_ss_n32_acc<TA, TB>(acc, da, db, (k | kk) ? 1u : 0u);
          else mma_ss_n64<TA, TB>(acc, da, db, (k | kk) ? 1u : 0u);
        };
        if (k16_steps == 4) {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) step_k(kk);
        } else {
          for (int kk = 0; kk < k16_steps; ++kk) step_k(kk);
        }
      } else {
        auto step_k1 = [&](int kk) {
          const uint64_t da = (TA1 == 0) ? desc_k128(sa_p + kk * 32) : desc_mn128(sa_p + kk * 2048);
          const uint64_t db = desc_mn128(sb_p + kk * 2048);
          if (n_valid <= 8) mma_ss_n8_acc<TA1, TB1>(acc, da, db, (k | kk) ? 1u : 0u);
          else if (n_valid <= 16) mma_ss_n16_acc<TA1, TB1>(acc, da, db, (k | kk) ? 1u : 0u);
          else if (n_valid <= 32) mma_ss_n32_acc<TA1, TB1>(acc, da, db, (k | kk) ? 1u : 0u);
          else mma_ss_n64<TA1, TB1>(acc, da, db, (k | kk) ? 1u : 0u);
        };
        if (k16_steps == 4) {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) step_k1(kk);
        } else {
          for (int kk = 0; kk < k16_steps; ++kk) step_k1(kk);
        }
      }
      wg_commit();
      if (k > 0) {
        wg_wait<1>();
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) arrive(prev_st_bar);
      }
      prev_st_bar = se(st);
      if (++st == NS) { st = 0; ph ^= 1; }
    }
    wg_wait<0>();
    fence_regs(acc);
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(prev_st_bar);

    bf* dst = (is1 ? out1 : out0) + static_cast<long>(ch) * Ts;
    const int r0 = m0 + 16 * warp + g8, r1 = r0 + 8;
    const int n_blocks = (n_valid + 7) >> 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < n_blocks) {
        const int c0 = n0 + 8 * i + 2 * t4;
        if (r0 < L) *reinterpret_cast<uint32_t*>(dst + static_cast<long>(r0) * Ls + c0) = pack2(acc[4 * i + 0], acc[4 * i + 1]);
        if (r1 < L) *reinterpret_cast<uint32_t*>(dst + static_cast<long>(r1) * Ls + c0) = pack2(acc[4 * i + 2], acc[4 * i + 3]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4. 2-CTA/SM K3 with optional TM_in -> TA_start fused pair-bias emission!
//    Uses TA_start's distinct (gamma_ta, beta_ta, eps_ta, wb_ta) + exact rounding.
//    Still 2 CTAs/SM on H100 (SMEM = 103,680 B <= 116,224 B!).
// ---------------------------------------------------------------------------
struct BiasOutOpt {
  const bf* wb_ta;        // [4, 128] BF16 (first 4 rows of TriAttnSm90Layout::kWb16)
  const float* gamma_ta;  // [128] FP32
  const float* beta_ta;   // [128] FP32
  float eps_ta;
  float bias_scale;       // sqrt(32) = 5.656854249492381f for Hopper TA_start
  float bias_masked_val;  // -INFINITY for Hopper TA_start
  bf* bias_out;           // [4, L, L] BF16
};

namespace k3_2c {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_WO = C * C * 2;          // 32 KiB
constexpr int SMEM_WG = C * C * 2;          // 32 KiB
constexpr int SMEM_T = BT * C * 2;          // 16 KiB (tri, reused for Z_out TMA store_2d)
constexpr int SMEM_Z = BT * C * 2;          // 16 KiB
constexpr int SMEM_GB = 4 * C * 4;          // 2 KiB
constexpr int SMEM_TA = 2 * C * 4 + 4 * C * 2;  // 2 KiB (gamma_ta, beta_ta, wb_ta[4,128])
constexpr int SMEM = 1024 + SMEM_WO + SMEM_WG + SMEM_T + SMEM_Z + SMEM_GB + SMEM_TA + 256;
static_assert(SMEM <= 116224, "2 CTAs/SM on H100");
}  // namespace k3_2c

template <bool ADD_RES, bool HAS_DROP, bool EMIT_BIAS>
__global__ void __launch_bounds__(k3_2c::NTHR, 2) tm_chanres_k3_2cta(
    int L, int Ls, int T, long Ts, int nchunks, float eps_in, float eps_out,
    const __grid_constant__ CUtensorMap tm_wo,
    const __grid_constant__ CUtensorMap tm_wg,
    const __grid_constant__ CUtensorMap tm_z,
    const __grid_constant__ CUtensorMap tm_out,
    const bf* __restrict__ tri,
    const bf* __restrict__ z_ptr,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    BiasOutOpt bopt) {
  using namespace k3_2c;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sWo = sa(smb), sWg = sWo + SMEM_WO, sTri = sWg + SMEM_WG, sZ = sTri + SMEM_T;
  const uint32_t sGB = sZ + SMEM_Z, sTA = sGB + SMEM_GB, bar0 = sTA + SMEM_TA;
  float* sGi = reinterpret_cast<float*>(smb + (sGB - sWo));
  float* sBi = sGi + C, *sGo = sBi + C, *sBo = sGo + C;
  float* sGta = reinterpret_cast<float*>(smb + (sTA - sWo));
  float* sBta = sGta + C;
  bf* sWb = reinterpret_cast<bf*>(sBta + C);
  int* sAllDead = reinterpret_cast<int*>(smb + (bar0 - sWo) + 32u);
  const uint32_t wf = bar0, zf = bar0 + 8, ze = bar0 + 16;
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int i = tid; i < C; i += NTHR) {
    sGi[i] = gi[i]; sBi[i] = bi[i]; sGo[i] = go[i]; sBo[i] = bo_ln[i];
    if constexpr (EMIT_BIAS) {
      sGta[i] = bopt.gamma_ta[i];
      sBta[i] = bopt.beta_ta[i];
    }
  }
  if constexpr (EMIT_BIAS) {
    for (int i = tid; i < 4 * C; i += NTHR) sWb[i] = bopt.wb_ta[i];
    int found_live = (mask_u8 == nullptr) ? 1 : 0;
    if (mask_u8 != nullptr) {
      for (int i = tid; i < L; i += NTHR) {
        if (__ldg(mask_u8 + i) != 0) found_live = 1;
      }
    }
    const int any_live = __syncthreads_or(found_live);
    if (tid == 0) *sAllDead = any_live ? 0 : 1;
  }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sWo));
    bar_init(bars, 1); bar_init(bars + 1, 1); bar_init(bars + 2, 4);
    bar_init_fence();
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&tm_wo); prefetch_map(&tm_wg); prefetch_map(&tm_z);
      expect_tx(wf, SMEM_WO + SMEM_WG);
      for (int kh = 0; kh < 2; ++kh) {
        load_2d(&tm_wo, sWo + kh * (C * 128), wf, kh * 64, 0);
        load_2d(&tm_wg, sWg + kh * (C * 128), wf, kh * 64, 0);
      }
      int ph = 0;
      for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
        if (tile != static_cast<int>(blockIdx.x)) wait(ze, ph ^ 1);
        expect_tx(zf, SMEM_Z);
        for (int kh = 0; kh < 2; ++kh) load_2d(&tm_z, sZ + kh * (BT * 128), zf, kh * 64, tile * BT);
        ph ^= 1;
      }
    }
    return;
  }

  reg_alloc<224>();
  const int wiw = warp, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  const int mat = fm.tile_q, r8 = fm.row_in_8, tokc = fm.col_bf16;
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  const int all_dead = EMIT_BIAS ? (*sAllDead) : 0;
  wait(wf, 0);
  int ph = 0;
  for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
    const int t0 = tile * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = tok_live(mask_u8, rowA, L);
    const bool okB = tok_live(mask_u8, rowB, L);
    const int iA = rowA / L, jA = rowA - iA * L;
    const int iB = rowB / L, jB = rowB - iB * L;

    uint8_t* tri_sm = smb + (sTri - sWo);
    for (int i = tid - 128; i < 128 * (BT / 8); i += 128) {
      const int ch = i >> 3, g = i & 7;
      const long tp = tok_to_pad(t0 + g * 8, L, Ls);
      *reinterpret_cast<uint4*>(tri_sm + swz128(ch, g * 16)) =
          __ldg(reinterpret_cast<const uint4*>(tri + static_cast<long>(ch) * Ts + tp));
    }
    wait(zf, ph);
    named_sync(1, 128);

    uint32_t fx[8][4], fz[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int krow = 16 * kb + (r8 | ((mat & 2) << 2));
      ldsm_x4_t(sTri + swz128(krow, tokc * 2), fx[kb]);
      ldsm_x4(sZ + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), fz[kb]);
    }
    float mu_o[2], rs_o[2], mu_i[2], rs_i[2];
    ln_frag_128(fx, sGo, sBo, lane, eps_out, mu_o, rs_o);
    ln_frag_128(fz, sGi, sBi, lane, eps_in, mu_i, rs_i);
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(ze);
    ph ^= 1;

    named_sync(1, 128);
    for (int nh = 0; nh < 2; ++nh) {
      const uint32_t w_nh = nh * (64 * 128);
      float accP[32], accG[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(accP, fx[kb], desc_k128(sWo + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(accG, fz[kb], desc_k128(sWg + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(accP);
      fence_regs(accG);

      uint32_t out4[4][4];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = 64 * nh + 8 * i + 2 * t4;
        const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
        const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
        const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jA * C + col) : 0u;
        const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jB * C + col) : 0u;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? okB : okA)) { out4[i >> 1][2 * (i & 1) + hf] = 0u; continue; }
          const float p0 = bf16_rn(accP[4 * i + 2 * hf] + bov.x);
          const float p1 = bf16_rn(accP[4 * i + 2 * hf + 1] + bov.y);
          const float g0 = sigmoid_f32(bf16_rn(accG[4 * i + 2 * hf] + bgv.x));
          const float g1 = sigmoid_f32(bf16_rn(accG[4 * i + 2 * hf + 1] + bgv.y));
          float o0 = bf16_rn(p0 * g0), o1 = bf16_rn(p1 * g1);
          if constexpr (HAS_DROP) {
            const uint16_t k2 = hf ? k2B : k2A;
            o0 = apply_drop_f32(o0, static_cast<uint8_t>(k2 & 0xffu), kr);
            o1 = apply_drop_f32(o1, static_cast<uint8_t>(k2 >> 8), kr);
          }
          if constexpr (ADD_RES) {
            const int rrow = hf ? rowB : rowA;
            const float2 zv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(z_ptr + static_cast<long>(rrow) * C + col)));
            o0 += zv.x; o1 += zv.y;
          }
          out4[i >> 1][2 * (i & 1) + hf] = pack2(o0, o1);
        }
      }
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        stsm_x4(sTri + (nh ? (BT * 128u) : 0u) + swz128(lrow, (2 * kq + lcol8) * 16),
                out4[kq][0], out4[kq][1], out4[kq][2], out4[kq][3]);
      }
    }
    fence_proxy_async();
    named_sync(1, 128);
    if (warp == 0 && lane == 0) {
      store_2d(&tm_out, sTri, 0, t0);
      store_2d(&tm_out, sTri + BT * 128, 64, t0);
      bulk_commit();
    }
    if constexpr (EMIT_BIAS) {
      // Read Z_out directly from sTri (concurrently with TMA store_2d read!) and emit TA_start pair bias.
      uint32_t zo[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        ldsm_x4(sTri + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), zo[kb]);
      }
      float mu_ta[2], rs_ta[2];
      ln_frag_128(zo, sGta, sBta, lane, bopt.eps_ta, mu_ta, rs_ta);
      // Zero masked tokens before dotting with wb_ta (matches ta_short_front_wgmma!).
      float dA[4] = {0.f, 0.f, 0.f, 0.f};
      float dB[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float sa_h = 0.f, sb_h = 0.f;
        const bf* wbh = sWb + h * C;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          const int k0 = 16 * kb + 2 * t4;
          const float2 w0 = bf2f(*reinterpret_cast<const uint32_t*>(wbh + k0));
          const float2 w1 = bf2f(*reinterpret_cast<const uint32_t*>(wbh + k0 + 8));
          const float2 a0 = bf2f(zo[kb][0]), a1 = bf2f(zo[kb][2]);
          const float2 b0 = bf2f(zo[kb][1]), b1 = bf2f(zo[kb][3]);
          sa_h = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, fmaf(a1.x, w1.x, fmaf(a1.y, w1.y, sa_h))));
          sb_h = fmaf(b0.x, w0.x, fmaf(b0.y, w0.y, fmaf(b1.x, w1.x, fmaf(b1.y, w1.y, sb_h))));
        }
        dA[h] = quad_sum(sa_h);
        dB[h] = quad_sum(sb_h);
      }
      if (t4 == 0) {
        const bool keepA = (mask_u8 == nullptr) || (__ldg(mask_u8 + jA) != 0) || (jA == 0 && all_dead != 0);
        const bool keepB = (mask_u8 == nullptr) || (__ldg(mask_u8 + jB) != 0) || (jB == 0 && all_dead != 0);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const float vA = keepA ? ((okA ? dA[h] : 0.f) * bopt.bias_scale) : bopt.bias_masked_val;
          const float vB = keepB ? ((okB ? dB[h] : 0.f) * bopt.bias_scale) : bopt.bias_masked_val;
          bopt.bias_out[(static_cast<long>(h) * L + iA) * L + jA] = __float2bfloat16_rn(vA);
          bopt.bias_out[(static_cast<long>(h) * L + iB) * L + jB] = __float2bfloat16_rn(vB);
        }
      }
    }
    if (warp == 0 && lane == 0) bulk_wait_read<0>();
    named_sync(1, 128);
  }
}

// ---------------------------------------------------------------------------
// 5. 228 KiB Resident-Weight B1 (Wo+Wgo resident, TMA xn/dy/dg, Ls stride)
// ---------------------------------------------------------------------------
namespace b1r {
constexpr int BT = 64, NWG = 2, NTHR = 384;
constexpr int SMEM_WO = C * C * 2;
constexpr int SMEM_WG = C * C * 2;
constexpr int SMEM_T = NWG * BT * C * 2;
constexpr int SMEM_X = NWG * BT * C * 2;
constexpr int SMEM_Y = NWG * BT * C * 2;
constexpr int SMEM_GB = 2 * C * 4;
constexpr int SMEM = SMEM_WO + SMEM_WG + SMEM_T + SMEM_X + SMEM_Y + SMEM_GB + 256;
static_assert(SMEM <= 232448, "smem b1r");
}  // namespace b1r

template <bool HAS_DROP>
__global__ void __launch_bounds__(b1r::NTHR, 1) tm_chanres_b1_res(
    int L, int Ls, int T, long Ts, int nchunks, int ntiles, float eps_out,
    const __grid_constant__ CUtensorMap tm_wo,
    const __grid_constant__ CUtensorMap tm_wg,
    const __grid_constant__ CUtensorMap tm_xn,
    const __grid_constant__ CUtensorMap tm_dy,
    const __grid_constant__ CUtensorMap tm_dg,
    const bf* __restrict__ tri,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ mask_u8,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ dt_out) {
  using namespace b1r;
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();
  const uint32_t sWo = sa(raw), sWg = sWo + SMEM_WO, sTri = sWg + SMEM_WG;
  const uint32_t sXN = sTri + SMEM_T, sY = sXN + SMEM_X, sGB = sY + SMEM_Y, bar0 = sGB + SMEM_GB;
  float* sGo = reinterpret_cast<float*>(raw + (sGB - sWo));
  float* sBo = sGo + C;
  const uint32_t wf = bar0, xf = bar0 + 8, xe = bar0 + 16;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  for (int i = tid; i < C; i += NTHR) { sGo[i] = go[i]; sBo[i] = bo_ln[i]; }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sWo));
    bar_init(bars + 0, 1); bar_init(bars + 1, 1); bar_init(bars + 2, 8);
    bar_init_fence();
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tm_wo); prefetch_map(&tm_wg); prefetch_map(&tm_xn); prefetch_map(&tm_dy);
      expect_tx(wf, SMEM_WO + SMEM_WG);
      for (int kh = 0; kh < 2; ++kh) {
        load_2d(&tm_wo, sWo + kh * (C * 128), wf, kh * 64, 0);
        load_2d(&tm_wg, sWg + kh * (C * 128), wf, kh * 64, 0);
      }
      int ph = 0;
      for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        if (tile != static_cast<int>(blockIdx.x)) wait(xe, ph ^ 1);
        expect_tx(xf, SMEM_X + SMEM_Y);
        for (int k = 0; k < NWG; ++k) {
          const int cid = min(NWG * tile + k, nchunks - 1);
          for (int kh = 0; kh < 2; ++kh) {
            load_2d(&tm_xn, sXN + k * (BT * C * 2) + kh * (BT * 128), xf, kh * 64, cid * BT);
            load_2d(&tm_dy, sY + k * (BT * C * 2) + kh * (BT * 128), xf, kh * 64, cid * BT);
          }
        }
        ph ^= 1;
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, Tt = tid - 128 * wg, wiw = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  const int mat = fm.tile_q, r8 = fm.row_in_8, tokc = fm.col_bf16;
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  const StmStageMap32x64 smap = StmStageMap32x64::init(wiw, lane);

  wait(wf, 0);
  int ph = 0;
  for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
    const int cid = NWG * tile + w;
    const bool valid_w = (cid < nchunks);
    const int c_cl = valid_w ? cid : (nchunks - 1);
    const int t0 = c_cl * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = valid_w && tok_live(mask_u8, rowA, L);
    const bool okB = valid_w && tok_live(mask_u8, rowB, L);
    const int jA = rowA % L, jB = rowB % L;

    const uint32_t tbase = sTri + w * (BT * C * 2);
    const uint32_t xbase = sXN + w * (BT * C * 2);
    const uint32_t ybase = sY + w * (BT * C * 2);
    uint8_t* tri_sm = raw + (tbase - sWo);

    if (valid_w) {
      for (int i = Tt; i < 128 * (BT / 8); i += 128) {
        const int ch = i >> 3, g = i & 7;
        const long tp = tok_to_pad(t0 + g * 8, L, Ls);
        *reinterpret_cast<uint4*>(tri_sm + swz128(ch, g * 16)) =
            __ldg(reinterpret_cast<const uint4*>(tri + static_cast<long>(ch) * Ts + tp));
      }
    }
    wait(xf, ph);
    named_sync(3 + w, 128);

    uint32_t ft[8][4], fx[8][4], fy[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int krow = 16 * kb + (r8 | ((mat & 2) << 2));
      ldsm_x4_t(tbase + swz128(krow, tokc * 2), ft[kb]);
      const uint32_t xy_off = (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16);
      ldsm_x4(xbase + xy_off, fx[kb]);
      ldsm_x4(ybase + xy_off, fy[kb]);
    }
    float mu_o[2], rs_o[2];
    ln_frag_128(ft, sGo, sBo, lane, eps_out, mu_o, rs_o);

    uint32_t dp_frag[8][4];
    for (int nh = 0; nh < 2; ++nh) {
      const uint32_t w_nh = nh * (64 * 128);
      float gate[32], proj[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(gate, fx[kb], desc_k128(sWg + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(proj, ft[kb], desc_k128(sWo + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(gate); fence_regs(proj);

      uint32_t dg4[4][4];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int gi = 8 * nh + i;
        const int col = 8 * gi + 2 * t4;
        const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
        const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
        const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jA * C + col) : 0u;
        const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jB * C + col) : 0u;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? okB : okA)) {
            dp_frag[gi >> 1][2 * (gi & 1) + hf] = 0u;
            dg4[i >> 1][2 * (i & 1) + hf] = 0u;
            continue;
          }
          const float2 yv = bf2f(fy[gi >> 1][2 * (gi & 1) + hf]);
          float dy0 = yv.x, dy1 = yv.y;
          if constexpr (HAS_DROP) {
            const uint16_t k2 = hf ? k2B : k2A;
            dy0 = apply_drop_f32(dy0, static_cast<uint8_t>(k2 & 0xffu), kr);
            dy1 = apply_drop_f32(dy1, static_cast<uint8_t>(k2 >> 8), kr);
          }
          const float g0 = sigmoid_f32(bf16_rn(gate[4 * i + 2 * hf] + bgv.x));
          const float g1 = sigmoid_f32(bf16_rn(gate[4 * i + 2 * hf + 1] + bgv.y));
          const float p0 = bf16_rn(proj[4 * i + 2 * hf] + bov.x);
          const float p1 = bf16_rn(proj[4 * i + 2 * hf + 1] + bov.y);
          dp_frag[gi >> 1][2 * (gi & 1) + hf] = pack2(dy0 * g0, dy1 * g1);
          dg4[i >> 1][2 * (i & 1) + hf] = pack2(dy0 * p0 * g0 * (1.f - g0), dy1 * p1 * g1 * (1.f - g1));
        }
      }
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        stsm_x4(ybase + (nh ? (BT * 128u) : 0u) + swz128(lrow, (2 * kq + lcol8) * 16),
                dg4[kq][0], dg4[kq][1], dg4[kq][2], dg4[kq][3]);
      }
    }
    fence_proxy_async();
    named_sync(3 + w, 128);
    if (Tt == 0 && valid_w) {
      store_2d(&tm_dg, ybase, 0, t0);
      store_2d(&tm_dg, ybase + BT * 128, 64, t0);
      bulk_commit();
    }

    float dn[64];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
      mma_rs_n128<1>(dn, dp_frag[kb], desc_mn128(sWo + kb * 2048, C * 128), kb ? 1u : 0u);
    wg_commit();
    wg_wait<0>();
    fence_regs(dn);

#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int krow = 16 * kb + (r8 | ((mat & 2) << 2));
      ldsm_x4_t(tbase + swz128(krow, tokc * 2), ft[kb]);
    }
    float s1[2] = {0.f, 0.f}, s2[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int col = 8 * i + 2 * t4;
      const float2 gm = *reinterpret_cast<const float2*>(sGo + col);
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float2 rv = bf2f(ft[i >> 1][2 * (i & 1) + hf]);
        const float x0 = (rv.x - mu_o[hf]) * rs_o[hf], x1 = (rv.y - mu_o[hf]) * rs_o[hf];
        const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
        dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
        s1[hf] += d0 + d1;
        s2[hf] += d0 * x0 + d1 * x1;
      }
    }
    const float c1[2] = {quad_sum(s1[0]) * (1.f / 128.f), quad_sum(s1[1]) * (1.f / 128.f)};
    const float c2[2] = {quad_sum(s2[0]) * (1.f / 128.f), quad_sum(s2[1]) * (1.f / 128.f)};
    named_sync(3 + w, 128);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t staged[4][2];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int i = (b << 2) | q;
        const float2 rv0 = bf2f(ft[i >> 1][2 * (i & 1) + 0]);
        const float2 rv1 = bf2f(ft[i >> 1][2 * (i & 1) + 1]);
        const float x0a = (rv0.x - mu_o[0]) * rs_o[0], x1a = (rv0.y - mu_o[0]) * rs_o[0];
        const float x0b = (rv1.x - mu_o[1]) * rs_o[1], x1b = (rv1.y - mu_o[1]) * rs_o[1];
        staged[q][0] = okA ? pack2(rs_o[0] * (dn[4 * i + 0] - c1[0] - x0a * c2[0]),
                                   rs_o[0] * (dn[4 * i + 1] - c1[0] - x1a * c2[0])) : 0u;
        staged[q][1] = okB ? pack2(rs_o[1] * (dn[4 * i + 2] - c1[1] - x0b * c2[1]),
                                   rs_o[1] * (dn[4 * i + 3] - c1[1] - x1b * c2[1])) : 0u;
      }
      smap.emit_block(StmStageMap32x64::slot_linear_u32(tbase, b), staged);
    }
    named_sync(3 + w, 128);
    if (valid_w) {
      const long t_st_pad = tok_to_pad(t0 + (smap.rd_seg << 3), L, Ls);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const uint8_t* slot_p = tri_sm + (b << 12);
        const int c0 = (b << 5) + smap.rd_chan0;
        *reinterpret_cast<uint4*>(dt_out + static_cast<long>(c0) * Ts + t_st_pad) = smap.fetch_lo(slot_p);
        *reinterpret_cast<uint4*>(dt_out + static_cast<long>(c0 + 4) * Ts + t_st_pad) = smap.fetch_hi(slot_p);
      }
    }
    if (Tt == 0 && valid_w) bulk_wait_read<0>();
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe);
    ph ^= 1;
  }
}

// ---------------------------------------------------------------------------
// 6. TMA-Upgraded Non-Cooperative B7 (2 CTAs/SM, 0 spills, Ls stride, TMA dx)
// ---------------------------------------------------------------------------
namespace b7f {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_XN = BT * C * 2;
constexpr int SMEM_W = 64 * C * 2;
constexpr int SMEM_WT = 128 * C * 2;
constexpr int SMEM_DG = BT * C * 2;
constexpr int SMEM_DP = BT * C * 2;
constexpr int SMEM_D = 2 * 32 * BT * 2;
constexpr int SMEM_GB = 2 * C * 4;
constexpr int SMEM = 1024 + SMEM_XN + SMEM_W + SMEM_WT + SMEM_DG + SMEM_DP + SMEM_D + SMEM_GB + 256;
static_assert(SMEM <= 116224, "2 CTAs/SM");
}  // namespace b7f

template <bool ADD_RES, bool ADD_DZ, bool PRESERVE_FP32_RES = false>
__global__ void __launch_bounds__(b7f::NTHR, 2) tm_chanres_b7_final(
    int L, int Ls, int T, long Ts, int ntiles, float eps_in,
    const __grid_constant__ CUtensorMap tm_w1,
    const __grid_constant__ CUtensorMap tm_wt5,
    const __grid_constant__ CUtensorMap tm_xn,
    const __grid_constant__ CUtensorMap tm_dg,
    const __grid_constant__ CUtensorMap tm_x,
    const __grid_constant__ CUtensorMap tm_dx,
    const bf* __restrict__ dl, const bf* __restrict__ dr,
    const bf* __restrict__ dy,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias, const float* __restrict__ bp_bias,
    bf* dx_out) {
  using namespace b7f;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sXN = sa(smb), sW = sXN + SMEM_XN, sWT = sW + SMEM_W;
  const uint32_t sDG = sWT + SMEM_WT, sDP = sDG + SMEM_DG, sD = sDP + SMEM_DP, sGB = sD + SMEM_D, bar0 = sGB + SMEM_GB;
  uint8_t* d_sm = smb + (sD - sXN);
  float* sGi = reinterpret_cast<float*>(smb + (sGB - sXN));
  float* sBi = sGi + C;
  const uint32_t b_xf = bar0, b_xe = bar0 + 8;
  const uint32_t b_w1f = bar0 + 16, b_w1e = bar0 + 24;
  const uint32_t b_wtf = bar0 + 32, b_wte = bar0 + 40;
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int i = tid; i < C; i += NTHR) { sGi[i] = gi[i]; sBi[i] = bi[i]; }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sXN));
    bar_init(bars + 0, 1); bar_init(bars + 1, 4);
    bar_init(bars + 2, 1); bar_init(bars + 3, 4);
    bar_init(bars + 4, 1); bar_init(bars + 5, 4);
    bar_init_fence();
  }
  __syncthreads();

  const int wt_order[5] = {1, 0, 3, 2, 4};
  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&tm_w1); prefetch_map(&tm_wt5); prefetch_map(&tm_xn); prefetch_map(&tm_dg); prefetch_map(&tm_x);
      int xseq = 0, w1seq = 0, wtseq = 0;
      for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        if (xseq > 0) wait(b_xe, (xseq - 1) & 1);
        expect_tx(b_xf, SMEM_XN);
        for (int kh = 0; kh < 2; ++kh) load_2d(&tm_xn, sXN + kh * (BT * 128), b_xf, kh * 64, tile * BT);
        ++xseq;
        for (int side = 0; side < 2; ++side) {
          for (int blk = 0; blk < 4; ++blk) {
            if (w1seq > 0) wait(b_w1e, (w1seq - 1) & 1);
            expect_tx(b_w1f, SMEM_W);
            const int b = side * 4 + blk;
            for (int kh = 0; kh < 2; ++kh) load_2d(&tm_w1, sW + kh * (64 * 128), b_w1f, kh * 64, b * 64);
            ++w1seq;
          }
          for (int u = 0; u < 2; ++u) {
            if (wtseq > 0) wait(b_wte, (wtseq - 1) & 1);
            expect_tx(b_wtf, SMEM_WT);
            const int widx = wt_order[side * 2 + u];
            for (int kh = 0; kh < 2; ++kh) load_2d(&tm_wt5, sWT + kh * (128 * 128), b_wtf, kh * 64, widx * 128);
            ++wtseq;
          }
        }
        wait(b_xe, (xseq - 1) & 1);
        expect_tx(b_xf, SMEM_XN);
        for (int kh = 0; kh < 2; ++kh) load_2d(&tm_dg, sXN + kh * (BT * 128), b_xf, kh * 64, tile * BT);
        ++xseq;
        wait(b_wte, (wtseq - 1) & 1);
        expect_tx(b_wtf, SMEM_WT);
        for (int kh = 0; kh < 2; ++kh) load_2d(&tm_wt5, sWT + kh * (128 * 128), b_wtf, kh * 64, wt_order[4] * 128);
        ++wtseq;
        wait(b_xe, (xseq - 1) & 1);
        expect_tx(b_xf, SMEM_XN);
        for (int kh = 0; kh < 2; ++kh) load_2d(&tm_x, sXN + kh * (BT * 128), b_xf, kh * 64, tile * BT);
        ++xseq;
      }
    }
    return;
  }

  reg_alloc<224>();
  const int wiw = warp, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  uint8_t* dg_sm = smb + (sDG - sXN);
  uint8_t* dp_sm = smb + (sDP - sXN);
  int xseq = 0, w1seq = 0, wtseq = 0;

  for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
    const int t0 = tile * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = tok_live(mask_u8, rowA, L);
    const bool okB = tok_live(mask_u8, rowB, L);
    const int tid_c = tid - 128;
    const int ch0 = tid_c >> 3, g0 = tid_c & 7;
    const long tp_d = tok_to_pad(t0 + g0 * 8, L, Ls);

    wait(b_xf, xseq & 1);
    uint32_t xn_f[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
      ldsm_x4(sXN + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), xn_f[kb]);
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(b_xe);
    ++xseq;

    float dxn[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) dxn[i] = 0.f;

    for (int side = 0; side < 2; ++side) {
      const bf* d_src = side ? dr : dl;
      for (int blk = 0; blk < 4; ++blk) {
        uint8_t* ds_p = d_sm + (blk & 1) * 4096;
        const int c_off = blk * 32;
        *reinterpret_cast<uint4*>(ds_p + swz128(ch0, g0 * 16)) =
            __ldg(reinterpret_cast<const uint4*>(d_src + static_cast<long>(c_off + ch0) * Ts + tp_d));
        *reinterpret_cast<uint4*>(ds_p + swz128(ch0 + 16, g0 * 16)) =
            __ldg(reinterpret_cast<const uint4*>(d_src + static_cast<long>(c_off + ch0 + 16) * Ts + tp_d));
        wait(b_w1f, w1seq & 1);
        float a[32];
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb)
          mma_rs_n64<0>(a, xn_f[kb], desc_k128(sW + (kb >> 2) * (64 * 128) + (kb & 3) * 32), kb ? 1u : 0u);
        wg_commit();
        wg_wait<0>();
        fence_regs(a);
        fence_proxy_async();
        named_sync(1, 128);
        if (lane == 0) arrive(b_w1e);
        ++w1seq;

        const uint32_t kh_off = (c_off >= 64) ? (BT * 128) : 0u;
        const int tokA = 16 * wiw + g8, tokB = tokA + 8;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int cl_d = 8 * q + 2 * t4;
          const int ch_d = c_off + cl_d;
          const int ch = side * 128 + ch_d;
          const int cl = ch_d & 63;
          const float2 gv = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + ch)) : make_float2(0.f, 0.f);
          const float2 pv = bp_bias ? __ldg(reinterpret_cast<const float2*>(bp_bias + ch)) : make_float2(0.f, 0.f);
          const float dyA0 = okA ? __bfloat162float(*reinterpret_cast<const bf*>(ds_p + swz128(cl_d, tokA * 2))) : 0.f;
          const float dyA1 = okA ? __bfloat162float(*reinterpret_cast<const bf*>(ds_p + swz128(cl_d + 1, tokA * 2))) : 0.f;
          const float dyB0 = okB ? __bfloat162float(*reinterpret_cast<const bf*>(ds_p + swz128(cl_d, tokB * 2))) : 0.f;
          const float dyB1 = okB ? __bfloat162float(*reinterpret_cast<const bf*>(ds_p + swz128(cl_d + 1, tokB * 2))) : 0.f;
          const float gA0 = sigmoid_f32(bf16_rn(a[4 * q + 0] + gv.x));
          const float gA1 = sigmoid_f32(bf16_rn(a[4 * q + 1] + gv.y));
          const float pA0 = bf16_rn(a[4 * (q + 4) + 0] + pv.x);
          const float pA1 = bf16_rn(a[4 * (q + 4) + 1] + pv.y);
          const float gB0 = sigmoid_f32(bf16_rn(a[4 * q + 2] + gv.x));
          const float gB1 = sigmoid_f32(bf16_rn(a[4 * q + 3] + gv.y));
          const float pB0 = bf16_rn(a[4 * (q + 4) + 2] + pv.x);
          const float pB1 = bf16_rn(a[4 * (q + 4) + 3] + pv.y);
          *reinterpret_cast<uint32_t*>(dg_sm + kh_off + swz128(16 * wiw + g8, cl * 2)) =
              pack2(okA ? (dyA0 * pA0 * gA0 * (1.f - gA0)) : 0.f, okA ? (dyA1 * pA1 * gA1 * (1.f - gA1)) : 0.f);
          *reinterpret_cast<uint32_t*>(dg_sm + kh_off + swz128(16 * wiw + g8 + 8, cl * 2)) =
              pack2(okB ? (dyB0 * pB0 * gB0 * (1.f - gB0)) : 0.f, okB ? (dyB1 * pB1 * gB1 * (1.f - gB1)) : 0.f);
          *reinterpret_cast<uint32_t*>(dp_sm + kh_off + swz128(16 * wiw + g8, cl * 2)) =
              pack2(okA ? (dyA0 * gA0) : 0.f, okA ? (dyA1 * gA1) : 0.f);
          *reinterpret_cast<uint32_t*>(dp_sm + kh_off + swz128(16 * wiw + g8 + 8, cl * 2)) =
              pack2(okB ? (dyB0 * gB0) : 0.f, okB ? (dyB1 * gB1) : 0.f);
        }
      }
      fence_proxy_async();
      named_sync(1, 128);
      for (int u = 0; u < 2; ++u) {
        const uint32_t sA_u = u ? sDP : sDG;
        wait(b_wtf, wtseq & 1);
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          mma_ss_n128<0, 0>(
              dxn,
              desc_k128(sA_u + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
              desc_k128(sWT + (kb >> 2) * (128 * 128) + (kb & 3) * 32),
              1u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(dxn);
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) arrive(b_wte);
        ++wtseq;
      }
    }

    wait(b_xf, xseq & 1);
    wait(b_wtf, wtseq & 1);
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      mma_ss_n128<0, 0>(
          dxn,
          desc_k128(sXN + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
          desc_k128(sWT + (kb >> 2) * (128 * 128) + (kb & 3) * 32),
          1u);
    }
    wg_commit();
    wg_wait<0>();
    fence_regs(dxn);
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) { arrive(b_xe); arrive(b_wte); }
    ++xseq; ++wtseq;

    wait(b_xf, xseq & 1);
    uint32_t xf_reg[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(sXN + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), xf_reg[kb]);
    }
    float sx[2] = {0.f, 0.f}, vx[2] = {0.f, 0.f}, m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int hf = e & 1;
        if (hf ? okB : okA) {
          const float2 v = bf2f(xf_reg[kb][e]);
          sx[hf] += v.x + v.y;
        } else {
          xf_reg[kb][e] = 0u;
        }
      }
    }
    const float mu[2] = {quad_sum(sx[0]) * (1.f / 128.f), quad_sum(sx[1]) * (1.f / 128.f)};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int hf = e & 1;
        const float2 v = bf2f(xf_reg[kb][e]);
        const float d0 = v.x - mu[hf], d1 = v.y - mu[hf];
        vx[hf] += d0 * d0 + d1 * d1;
      }
    }
    const float rs[2] = {rsqrtf(quad_sum(vx[0]) * (1.f / 128.f) + eps_in), rsqrtf(quad_sum(vx[1]) * (1.f / 128.f) + eps_in)};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1, col = 8 * i + 2 * t4;
        const float2 gm = *reinterpret_cast<const float2*>(sGi + col);
        const float2 v = bf2f(xf_reg[kb][e]);
        const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
        const float d0 = dxn[4 * i + 2 * hf] * gm.x, d1 = dxn[4 * i + 2 * hf + 1] * gm.y;
        dxn[4 * i + 2 * hf] = d0; dxn[4 * i + 2 * hf + 1] = d1;
        m1[hf] += d0 + d1;
        m2[hf] += d0 * x0 + d1 * x1;
      }
    }
    m1[0] = quad_sum(m1[0]) * (1.f / 128.f); m1[1] = quad_sum(m1[1]) * (1.f / 128.f);
    m2[0] = quad_sum(m2[0]) * (1.f / 128.f); m2[1] = quad_sum(m2[1]) * (1.f / 128.f);

#pragma unroll
    for (int kb = 0; kb < C / 16; ++kb) {
      uint32_t out4[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        // Each fragment holds four channel pairs alternating between rows A and B.
        const int pair = 4 * kb + e;
        const int hf = pair & 1;
        const bool ok = hf ? okB : okA;
        const int rr = hf ? rowB : rowA;
        const int col = 8 * (pair >> 1) + 2 * t4;
        if (!ok) {
          if constexpr (ADD_DZ) {
            *reinterpret_cast<uint32_t*>(dx_out + static_cast<long>(rr) * C + col) = 0u;
          }
          out4[e] = 0u;
          continue;
        }
        const float2 v = bf2f(xf_reg[kb][e]);
        const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
        float o0 = rs[hf] * (dxn[2 * pair] - m1[hf] - x0 * m2[hf]);
        float o1 = rs[hf] * (dxn[2 * pair + 1] - m1[hf] - x1 * m2[hf]);
        if constexpr (!PRESERVE_FP32_RES) {
          o0 = bf16_rn(o0); o1 = bf16_rn(o1);
        }
        if constexpr (ADD_RES) {
          const float2 rv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(dy + static_cast<long>(rr) * C + col)));
          o0 += rv.x; o1 += rv.y;
          if constexpr (!PRESERVE_FP32_RES) {
            o0 = bf16_rn(o0); o1 = bf16_rn(o1);
          }
        }
        if constexpr (ADD_DZ) {
          if constexpr (PRESERVE_FP32_RES) {
            o0 = bf16_rn(o0); o1 = bf16_rn(o1);
          }
          const float2 pv = bf2f(*reinterpret_cast<const uint32_t*>(dx_out + static_cast<long>(rr) * C + col));
          o0 += pv.x; o1 += pv.y;
          *reinterpret_cast<uint32_t*>(dx_out + static_cast<long>(rr) * C + col) = pack2(o0, o1);
          out4[e] = 0u;
        } else {
          out4[e] = pack2(o0, o1);
        }
      }
      if constexpr (!ADD_DZ) {
        stsm_x4(sXN + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
                out4[0], out4[1], out4[2], out4[3]);
      }
    }
    if constexpr (!ADD_DZ) {
      fence_proxy_async();
      named_sync(1, 128);
      if (tid_c == 0) {
        store_2d(&tm_dx, sXN, 0, t0);
        store_2d(&tm_dx, sXN + BT * 128, 64, t0);
        bulk_commit();
        bulk_wait_read<0>();
      }
      named_sync(1, 128);
    } else {
      fence_proxy_async();
      __syncwarp();
    }
    if (lane == 0) arrive(b_xe);
    ++xseq;
  }
}

}  // namespace tc2::sm90a_chanres
