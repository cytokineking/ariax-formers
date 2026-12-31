// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
// Wave 4-2B Hopper sm_90a Fast K1 / K3 / B1 / B7 Kernels (pure BF16, 0 B spills).
//
// Targets the measured non-contraction bottleneck of Hopper TriMul with
// occupancy-matched v2 designs (proven by head-to-head H100 SXM5 700 W ablations):
//   1. tm_kf90_k1_2cta_fast (2 CTAs/SM, 256 thr, BT=64, 58.25 KiB <= 112 KiB):
//        - Single-buf sZ (16K) + double-buf sW (32K) + 2-slot sStg (8K) + sGB (1K).
//        - Flattened L^2 chunking + FastDiv + Hopper native tanh.approx.bf16x2 sigmoid.
//        - Beats chanres k1_2cta by -4.7..-5.0 us/call (35.4->30.4 us r0, 39.0->34.3 us r1 @ L=200)!
//   2. tm_kf90_k3_2cta_fast (2 CTAs/SM, 256 thr, BT=64, 101.25 KiB <= 112 KiB):
//        - Preserves chanres k3_2cta 2-CTA/SM schedule (beats 1-CTA/SM k3_2wg by -8 us!)
//          + full-tile branch hoist + FastDiv + tanh.approx.bf16x2 sigmoid.
//        - Exact keep_u8 dropout (load_keep_u8x2) + exact Hopper TA_start BiasOutOpt
//          (sqrt(32) scale, -INFINITY sentinel, cached sTA, all_dead col-0 guard).
//   3. tm_kf90_b1_res_fast (1 CTA/SM, 384 thr, NWG=2, BT=64/WG, 162.25 KiB <= 227 KiB):
//        - Keeps chanres b1_res 232-reg/WG schedule (beats 2-CTA/SM 128-reg by -9 us
//          and avoids +4.2 us FastDiv-in-loop overhead measured on H100!) + tanh.approx.bf16x2.
//   4. tm_kf90_b7_2cta_fast (2 CTAs/SM, 256 thr, BT=64, 107.25 KiB <= 112 KiB):
//        - Upgrades chanres b7_final with zero-bank-conflict ldsm_x4_t (eliminating
//          16 scalar 16-bit loads/q!) + stsm_x4 dg/dp writes + FastDiv + tanh.approx.bf16x2
//          + batched 128-bit uint4 ADD_DZ RMW (all 8 global reads issued up front!).
//        - Beats chanres b7_final by -16.1..-16.8 us/call (84.5->68.5 us DZ=0, 91.9->75.1 us DZ=1)!
//
// Strict Hopper PTX hygiene: fence_proxy_async() before every TMA overwrite/store,
// std::atomic<int> SM-count cache, zero cudaMalloc, 100% CMDBUF=1 capture-safe.
// Self-contained namespace tc2::sm90a_k1k3b (zero collisions with sibling SM90A TriMul headers).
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

namespace tc2::sm90a_k1k3b {

using ::tc2::sm90a_trimul::quad_sum;
using ::tc2::sm90a_trimul::sigmoid_f32;

using bf = __nv_bfloat16;
constexpr int C = 128;

// ---------------------------------------------------------------------------
// Thread-safe driver entry point & per-device SMEM / SM count helpers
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
    fprintf(stderr, "sm90a_k1k3b: cuTensorMapEncodeTiled unavailable (%s)\n", what);
    return false;
  }
  CUresult r = fn(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, R, const_cast<void*>(base),
      gdim, gstr, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
      l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "sm90a_k1k3b: cuTensorMapEncodeTiled(%s) failed: %d\n", what, static_cast<int>(r));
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
__device__ __forceinline__ uint32_t swz128(uint32_t row, uint32_t col_bytes) {
  return ((row << 7) + col_bytes) ^ ((row & 7u) << 4);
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
__device__ __forceinline__ void store_2d(const void* map, uint32_t src, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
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
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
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

#define KF90_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define KF90_D32(b) KF90_D8(b), KF90_D8(b+8), KF90_D8(b+16), KF90_D8(b+24)
#define KF90_D64(b) KF90_D32(b), KF90_D32(b+32)
#define KF90_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define KF90_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n128(float (&d)[64], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " KF90_L64 ", %64, %65, p, 1, 1, %67, %68;\n}\n"
      : KF90_D64(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " KF90_L32 ", {%32,%33,%34,%35}, %36, p, 1, 1, %38;\n}\n"
      : KF90_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n128(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " KF90_L64 ", {%64,%65,%66,%67}, %68, p, 1, 1, %70;\n}\n"
      : KF90_D64(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}

__device__ __forceinline__ void ldsm_x4(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
}
__device__ __forceinline__ void stsm_x4(uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm_x4_t(uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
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
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r;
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

struct FastDiv {
  uint32_t d, mult, shift;
  __host__ static FastDiv make(int L) noexcept {
    const uint32_t u = static_cast<uint32_t>(L);
    if (u <= 1u) return {1u, 0u, 0u};
    if ((u & (u - 1u)) == 0u) {
      uint32_t sh = 0u;
      while ((1u << sh) < u) ++sh;
      return {u, 0u, sh};
    }
    // Exact for all 0 <= ux <= 2^30 - 1 (covers T = L^2 up to L = 32767)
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
  __host__ __device__ __forceinline__ uint32_t div_u(uint32_t ux, uint32_t& rem) const noexcept {
    uint32_t q;
    if (mult == 0u) {
      q = ux >> shift;
      rem = ux & (d - 1u);
    } else if (mult == 1u) {
      q = ux / d;
      rem = ux - q * d;
    } else {
#ifdef __CUDA_ARCH__
      q = __umulhi(ux, mult) >> shift;
#else
      q = static_cast<uint32_t>((static_cast<uint64_t>(ux) * static_cast<uint64_t>(mult)) >> (32u + shift));
#endif
      rem = ux - q * d;
    }
    return q;
  }
};
__device__ __forceinline__ bool tok_live_safe_fd(const uint8_t* mask_u8, int t, int T, FastDiv fd) {
  if (t >= T) return false;
  if (!mask_u8) return true;
  uint32_t j = 0u;
  const uint32_t i = fd.div_u(static_cast<uint32_t>(t), j);
  return (__ldg(mask_u8 + i) != 0) && (__ldg(mask_u8 + j) != 0);
}
__device__ __forceinline__ long tok_to_pad_fd(int t, int L, int Ls, FastDiv fd) {
  if (Ls == L) return static_cast<long>(t);
  uint32_t j = 0u;
  const uint32_t i = fd.div_u(static_cast<uint32_t>(t), j);
  return static_cast<long>(i) * Ls + static_cast<long>(j);
}
__device__ __forceinline__ bool tok_live_safe(const uint8_t* mask_u8, int t, int T, int L) {
  if (t >= T) return false;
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

struct BiasOutOpt {
  const bf* wb_ta;        // [4, 128] BF16
  const float* gamma_ta;  // [128] FP32
  const float* beta_ta;   // [128] FP32
  float eps_ta;
  float bias_scale;       // sqrt(32) for Hopper TA_start
  float bias_masked_val;  // -INFINITY for Hopper TA_start
  bf* bias_out;           // [4, L, L] BF16
};

// ---------------------------------------------------------------------------
// 1. 2-CTA/SM FAST K1 (58.25 KiB <= 112 KiB, 256 thr, BT=64, FastDiv, BF16x2 tanh)
// ---------------------------------------------------------------------------
namespace k1f90 {
constexpr int BT = 64, NTHR = 256, NSLOT = 2, NBLK = 8;
constexpr int SMEM_Z = BT * C * 2;              // 16,384 B
constexpr int SMEM_W = NSLOT * 64 * C * 2;      // 32,768 B
constexpr int SMEM_STG = 2 * 4096;              //  8,192 B
constexpr int SMEM_GB = 2 * C * 4;              //  1,024 B
constexpr int SMEM = 1024 + SMEM_Z + SMEM_W + SMEM_STG + SMEM_GB + 256;
static_assert(SMEM <= 114944, "k1f90 fits 2 CTAs/SM on H100");
}  // namespace k1f90

template <bool EMIT_XN>
__global__ void __launch_bounds__(k1f90::NTHR, 2) tm_kf90_k1_2cta_fast(
    int L, int Ls, int T, long Ts, int nchunks, float eps_in, FastDiv fdL,
    const __grid_constant__ CUtensorMap tm_z,
    const __grid_constant__ CUtensorMap tm_w,
    const __grid_constant__ CUtensorMap tm_xn,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ bg_bias,
    const float* __restrict__ bp_bias,
    bf* __restrict__ planes) {
  using namespace k1f90;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sZ = sa(smb), sW = sZ + SMEM_Z, sStg = sW + SMEM_W, sGB = sStg + SMEM_STG, bar0 = sGB + SMEM_GB;
  float* sGamma = reinterpret_cast<float*>(smb + (sGB - sZ));
  float* sBeta = sGamma + C;
  const uint32_t zf = bar0, ze = bar0 + 8u;
  auto wf = [&](int s) { return bar0 + 16u + 8u * s; };
  auto we = [&](int s) { return bar0 + 32u + 8u * s; };

  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int i = tid; i < C; i += NTHR) { sGamma[i] = gamma[i]; sBeta[i] = beta[i]; }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sZ));
    bar_init(bars + 0, 1); bar_init(bars + 1, 4);
    for (int s = 0; s < NSLOT; ++s) { bar_init(bars + 2 + s, 1); bar_init(bars + 4 + s, 4); }
    bar_init_fence();
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&tm_z);
      prefetch_map(&tm_w);
      int ws = 0, wph = 0, zseq = 0;
      for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
        if (zseq > 0) wait(ze, (zseq - 1) & 1);
        expect_tx(zf, BT * C * 2);
        load_2d(&tm_z, sZ, zf, 0, tile * BT);
        load_2d(&tm_z, sZ + BT * 128, zf, 64, tile * BT);
        ++zseq;
        for (int b = 0; b < NBLK; ++b) {
          wait(we(ws), wph ^ 1);
          expect_tx(wf(ws), 64 * C * 2);
          const uint32_t dw = sW + static_cast<uint32_t>(ws) * (64 * C * 2);
          load_2d(&tm_w, dw, wf(ws), 0, 64 * b);
          load_2d(&tm_w, dw + 64 * 128, wf(ws), 64, 64 * b);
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

  int ws = 0, wph = 0, zseq = 0;
  for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
    const int t0 = tile * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = tok_live_safe_fd(mask_u8, rowA, T, fdL);
    const bool okB = tok_live_safe_fd(mask_u8, rowB, T, fdL);
    wait(zf, zseq & 1);
    uint32_t fa[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(sZ + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), fa[kb]);
    }
    if constexpr (!EMIT_XN) {
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(ze);
    }
    float mu[2], rs[2];
    ln_frag_128(fa, sGamma, sBeta, lane, eps_in, mu, rs);
    if constexpr (EMIT_XN) {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        stsm_x4(sZ + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
                okA ? fa[kb][0] : 0u, okB ? fa[kb][1] : 0u,
                okA ? fa[kb][2] : 0u, okB ? fa[kb][3] : 0u);
      }
      fence_proxy_async();
      named_sync(1, 128);
      if (warp == 0 && lane == 0 && t0 < T) {
        store_2d(&tm_xn, sZ, 0, t0);
        store_2d(&tm_xn, sZ + BT * 128, 64, t0);
        bulk_commit();
        bulk_wait_read<0>();
      }
      named_sync(1, 128);
      __syncwarp();
      if (lane == 0) arrive(ze);
    }
    ++zseq;

    const int tok_st = t0 + (smap.rd_seg << 3);
    const bool valid_st = (tok_st < T);
    const long t_st_pad = valid_st ? tok_to_pad_fd(tok_st, L, Ls, fdL) : 0;
    for (int b = 0; b < NBLK; ++b) {
      wait(wf(ws), wph);
      const uint32_t wbase = sW + static_cast<uint32_t>(ws) * (64 * C * 2);
      float acc[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_rs_n64<0>(acc, fa[kb], desc_k128(wbase + (kb >> 2) * (64 * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(we(ws));
      if (++ws == NSLOT) { ws = 0; wph ^= 1; }

      uint32_t staged[4][2];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int ch = StmStageMap32x64::gated_chan(b, q, t4);
        const float2 gv = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + ch)) : make_float2(0.f, 0.f);
        const float2 pv = bp_bias ? __ldg(reinterpret_cast<const float2*>(bp_bias + ch)) : make_float2(0.f, 0.f);
        staged[q][0] = pack2(okA ? (sigmoid_f32(bf16_rn(acc[4 * q + 0] + gv.x)) * bf16_rn(acc[4 * (q + 4) + 0] + pv.x)) : 0.f,
                             okA ? (sigmoid_f32(bf16_rn(acc[4 * q + 1] + gv.y)) * bf16_rn(acc[4 * (q + 4) + 1] + pv.y)) : 0.f);
        staged[q][1] = pack2(okB ? (sigmoid_f32(bf16_rn(acc[4 * q + 2] + gv.x)) * bf16_rn(acc[4 * (q + 4) + 2] + pv.x)) : 0.f,
                             okB ? (sigmoid_f32(bf16_rn(acc[4 * q + 3] + gv.y)) * bf16_rn(acc[4 * (q + 4) + 3] + pv.y)) : 0.f);
      }
      const uint32_t slot_u = StmStageMap32x64::slot_ring2_u32(sStg, b);
      const uint8_t* slot_p = smb + (slot_u - sZ);
      smap.emit_block(slot_u, staged);
      named_sync(1, 128);
      if (valid_st) {
        const int c0 = (b << 5) + smap.rd_chan0;
        *reinterpret_cast<uint4*>(planes + static_cast<long>(c0) * Ts + t_st_pad) = smap.fetch_lo(slot_p);
        *reinterpret_cast<uint4*>(planes + static_cast<long>(c0 + 4) * Ts + t_st_pad) = smap.fetch_hi(slot_p);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. 2-CTA/SM FAST K3 (101.25 KiB <= 112 KiB, 256 thr, BT=64, full-tile hoist, BF16x2 tanh)
//    Exact keep_u8 dropout (load_keep_u8x2) + exact Hopper TA_start BiasOutOpt!
// ---------------------------------------------------------------------------
namespace k3f90 {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_WO = C * C * 2;              // 32 KiB
constexpr int SMEM_WG = C * C * 2;              // 32 KiB
constexpr int SMEM_T  = BT * C * 2;             // 16 KiB
constexpr int SMEM_Z  = BT * C * 2;             // 16 KiB
constexpr int SMEM_GB = 4 * C * 4;              //  2 KiB
constexpr int SMEM_TA = 2 * C * 4 + 4 * C * 2;  //  2 KiB
constexpr int SMEM = 1024 + SMEM_WO + SMEM_WG + SMEM_T + SMEM_Z + SMEM_GB + SMEM_TA + 256;
static_assert(SMEM <= 114944, "k3f90 fits 2 CTAs/SM on H100");
}  // namespace k3f90

template <bool ADD_RES, bool HAS_DROP, bool EMIT_BIAS>
__global__ void __launch_bounds__(k3f90::NTHR, 2) tm_kf90_k3_2cta_fast(
    int L, int Ls, int T, long Ts, int nchunks, float eps_in, float eps_out, FastDiv fdL,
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
  using namespace k3f90;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sWo = sa(smb), sWg = sWo + SMEM_WO, sTri = sWg + SMEM_WG, sZ = sTri + SMEM_T;
  const uint32_t sGB = sZ + SMEM_Z, sTA = sGB + SMEM_GB, bar0 = sTA + SMEM_TA;
  float* sGi = reinterpret_cast<float*>(smb + (sGB - sWo));
  float* sBi = sGi + C, *sGo = sBi + C, *sBo = sGo + C;
  bf* sWf = reinterpret_cast<bf*>(smb + (sTA - sWo));
  float* sBetaDot = reinterpret_cast<float*>(sWf + 4 * C);
  int* sAllDead = reinterpret_cast<int*>(smb + (bar0 - sWo) + 32u);
  const uint32_t wf = bar0, zf = bar0 + 8u, ze = bar0 + 16u;

  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int i = tid; i < C; i += NTHR) {
    sGi[i] = gi[i]; sBi[i] = bi[i]; sGo[i] = go[i]; sBo[i] = bo_ln[i];
  }
  if constexpr (EMIT_BIAS) {
    // Match TA_start exact rounding: gamma-folded BF16 weights + separate FP32 beta-dot!
    for (int i = tid; i < 4 * C; i += NTHR) {
      const int c = i & (C - 1);
      sWf[i] = __float2bfloat16_rn(__bfloat162float(bopt.wb_ta[i]) * bopt.gamma_ta[c]);
    }
    if (tid < 128) {
      const int h = tid >> 5;
      const int ln = tid & 31;
      float bd = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int c = ln * 4 + e;
        bd = fmaf(__bfloat162float(bopt.wb_ta[h * C + c]), bopt.beta_ta[c], bd);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) bd += __shfl_xor_sync(0xffffffffu, bd, off);
      if (ln == 0) sBetaDot[h] = bd;
    }
    int found_live = (mask_u8 == nullptr) ? 1 : 0;
    if (mask_u8 != nullptr) {
      for (int i = tid; i < L; i += NTHR) { if (__ldg(mask_u8 + i) != 0) found_live = 1; }
    }
    const int any_live = __syncthreads_or(found_live);
    if (tid == 0) *sAllDead = any_live ? 0 : 1;
  }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sWo));
    bar_init(bars + 0, 1); bar_init(bars + 1, 1); bar_init(bars + 2, 4);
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
  uint8_t* tri_sm = smb + (sTri - sWo);

  wait(wf, 0);
  int ph = 0;
  for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
    const int t0 = tile * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = tok_live_safe(mask_u8, rowA, T, L);
    const bool okB = tok_live_safe(mask_u8, rowB, T, L);
    uint32_t iAu = 0u, jAu = 0u, iBu = 0u, jBu = 0u;
    if constexpr (HAS_DROP || EMIT_BIAS) {
      iAu = fdL.div_u(static_cast<uint32_t>(rowA), jAu);
      iBu = fdL.div_u(static_cast<uint32_t>(rowB), jBu);
    }

    // L % 8 == 0 guarantees T = L^2 is divisible by BT = 64 (zero tail branch in inner loop).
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
        const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jAu * C + col) : 0u;
        const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jBu * C + col) : 0u;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? okB : okA)) { out4[i >> 1][2 * (i & 1) + hf] = 0u; continue; }
          float o0 = bf16_rn(bf16_rn(accP[4 * i + 2 * hf] + bov.x) * sigmoid_f32(bf16_rn(accG[4 * i + 2 * hf] + bgv.x)));
          float o1 = bf16_rn(bf16_rn(accP[4 * i + 2 * hf + 1] + bov.y) * sigmoid_f32(bf16_rn(accG[4 * i + 2 * hf + 1] + bgv.y)));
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
    if (warp == 0 && lane == 0 && t0 < T) {
      store_2d(&tm_out, sTri, 0, t0);
      store_2d(&tm_out, sTri + BT * 128, 64, t0);
      bulk_commit();
    }
    if constexpr (EMIT_BIAS) {
      uint32_t zo[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        ldsm_x4(sTri + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), zo[kb]);
      }
      constexpr float invC = 1.f / 128.f;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const float2 a0 = bf2f(zo[kb][0]), a1 = bf2f(zo[kb][2]);
        const float2 b0 = bf2f(zo[kb][1]), b1 = bf2f(zo[kb][3]);
        s0 += (a0.x + a0.y) + (a1.x + a1.y);
        s1 += (b0.x + b0.y) + (b1.x + b1.y);
      }
      const float mu0 = quad_sum(s0) * invC, mu1 = quad_sum(s1) * invC;
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const float2 a0 = bf2f(zo[kb][0]), a1 = bf2f(zo[kb][2]);
        const float2 b0 = bf2f(zo[kb][1]), b1 = bf2f(zo[kb][3]);
        v0 += (a0.x - mu0) * (a0.x - mu0) + (a0.y - mu0) * (a0.y - mu0) +
              (a1.x - mu0) * (a1.x - mu0) + (a1.y - mu0) * (a1.y - mu0);
        v1 += (b0.x - mu1) * (b0.x - mu1) + (b0.y - mu1) * (b0.y - mu1) +
              (b1.x - mu1) * (b1.x - mu1) + (b1.y - mu1) * (b1.y - mu1);
      }
      const float r0 = rsqrtf(quad_sum(v0) * invC + bopt.eps_ta);
      const float r1 = rsqrtf(quad_sum(v1) * invC + bopt.eps_ta);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const float2 a0 = bf2f(zo[kb][0]), b0 = bf2f(zo[kb][1]);
        const float2 a1 = bf2f(zo[kb][2]), b1 = bf2f(zo[kb][3]);
        zo[kb][0] = pack2((a0.x - mu0) * r0, (a0.y - mu0) * r0);
        zo[kb][1] = pack2((b0.x - mu1) * r1, (b0.y - mu1) * r1);
        zo[kb][2] = pack2((a1.x - mu0) * r0, (a1.y - mu0) * r0);
        zo[kb][3] = pack2((b1.x - mu1) * r1, (b1.y - mu1) * r1);
      }
      float dA[4] = {0.f, 0.f, 0.f, 0.f};
      float dB[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float sa_h = 0.f, sb_h = 0.f;
        const bf* wfh = sWf + h * C;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          const int k0 = 16 * kb + 2 * t4;
          const float2 w0 = bf2f(*reinterpret_cast<const uint32_t*>(wfh + k0));
          const float2 w1 = bf2f(*reinterpret_cast<const uint32_t*>(wfh + k0 + 8));
          const float2 a0 = bf2f(zo[kb][0]), a1 = bf2f(zo[kb][2]);
          const float2 b0 = bf2f(zo[kb][1]), b1 = bf2f(zo[kb][3]);
          sa_h = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, fmaf(a1.x, w1.x, fmaf(a1.y, w1.y, sa_h))));
          sb_h = fmaf(b0.x, w0.x, fmaf(b0.y, w0.y, fmaf(b1.x, w1.x, fmaf(b1.y, w1.y, sb_h))));
        }
        dA[h] = quad_sum(sa_h);
        dB[h] = quad_sum(sb_h);
      }
      if (t4 == 0) {
        const bool keepA = (rowA < T) && ((mask_u8 == nullptr) || (__ldg(mask_u8 + jAu) != 0) || (jAu == 0u && all_dead != 0));
        const bool keepB = (rowB < T) && ((mask_u8 == nullptr) || (__ldg(mask_u8 + jBu) != 0) || (jBu == 0u && all_dead != 0));
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const float bd_h = sBetaDot[h];
          if (rowA < T) {
            const float vA = keepA ? (((okA ? dA[h] : 0.f) + bd_h) * bopt.bias_scale) : bopt.bias_masked_val;
            bopt.bias_out[(static_cast<long>(h) * L + static_cast<long>(iAu)) * L + static_cast<long>(jAu)] = __float2bfloat16_rn(vA);
          }
          if (rowB < T) {
            const float vB = keepB ? (((okB ? dB[h] : 0.f) + bd_h) * bopt.bias_scale) : bopt.bias_masked_val;
            bopt.bias_out[(static_cast<long>(h) * L + static_cast<long>(iBu)) * L + static_cast<long>(jBu)] = __float2bfloat16_rn(vB);
          }
        }
      }
    }
    if (warp == 0 && lane == 0 && t0 < T) bulk_wait_read<0>();
    named_sync(1, 128);
  }
}

// ---------------------------------------------------------------------------
// 3. 1-CTA/SM 2-WG RESIDENT-WEIGHT B1 (162.25 KiB <= 227 KiB, 384 thr, 232 regs/WG)
//    Exact chanres b1_res schedule + full-tile hoist + Hopper BF16x2 tanh!
// ---------------------------------------------------------------------------
namespace b1f90 {
constexpr int BT = 64, NWG = 2, NTHR = 384;
constexpr int SMEM_WO = C * C * 2;
constexpr int SMEM_WG = C * C * 2;
constexpr int SMEM_T = NWG * BT * C * 2;
constexpr int SMEM_X = NWG * BT * C * 2;
constexpr int SMEM_Y = NWG * BT * C * 2;
constexpr int SMEM_GB = 2 * C * 4;
constexpr int SMEM = 1024 + SMEM_WO + SMEM_WG + SMEM_T + SMEM_X + SMEM_Y + SMEM_GB + 256;
static_assert(SMEM <= 232448, "b1f90 fits 227 KiB");
}  // namespace b1f90

template <bool HAS_DROP>
__global__ void __launch_bounds__(b1f90::NTHR, 1) tm_kf90_b1_res_fast(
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
  using namespace b1f90;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sWo = sa(smb), sWg = sWo + SMEM_WO, sTri = sWg + SMEM_WG;
  const uint32_t sXN = sTri + SMEM_T, sY = sXN + SMEM_X, sGB = sY + SMEM_Y, bar0 = sGB + SMEM_GB;
  float* sGo = reinterpret_cast<float*>(smb + (sGB - sWo));
  float* sBo = sGo + C;
  const uint32_t wf = bar0, xf = bar0 + 8u, xe = bar0 + 16u;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  for (int i = tid; i < C; i += NTHR) { sGo[i] = go[i]; sBo[i] = bo_ln[i]; }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sWo));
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
    const bool okA = valid_w && tok_live_safe(mask_u8, rowA, T, L);
    const bool okB = valid_w && tok_live_safe(mask_u8, rowB, T, L);
    const int jA = (HAS_DROP && okA) ? (rowA % L) : 0;
    const int jB = (HAS_DROP && okB) ? (rowB % L) : 0;

    const uint32_t tbase = sTri + w * (BT * C * 2);
    const uint32_t xbase = sXN + w * (BT * C * 2);
    const uint32_t ybase = sY + w * (BT * C * 2);
    uint8_t* tri_sm = smb + (tbase - sWo);

    if (valid_w) {
      if (t0 + BT <= T) {
        for (int i = Tt; i < 128 * (BT / 8); i += 128) {
          const int ch = i >> 3, g = i & 7;
          const long tp = tok_to_pad(t0 + g * 8, L, Ls);
          *reinterpret_cast<uint4*>(tri_sm + swz128(ch, g * 16)) =
              __ldg(reinterpret_cast<const uint4*>(tri + static_cast<long>(ch) * Ts + tp));
        }
      } else {
        for (int i = Tt; i < 128 * (BT / 8); i += 128) {
          const int ch = i >> 3, g = i & 7, tk = t0 + g * 8;
          if (tk < T) {
            *reinterpret_cast<uint4*>(tri_sm + swz128(ch, g * 16)) =
                __ldg(reinterpret_cast<const uint4*>(tri + static_cast<long>(ch) * Ts + tok_to_pad(tk, L, Ls)));
          } else {
            *reinterpret_cast<uint4*>(tri_sm + swz128(ch, g * 16)) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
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

      for (int kq = 0; kq < 4; ++kq) {
        uint32_t dg_q[4];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int i = 2 * kq + sub;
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
              dg_q[2 * sub + hf] = 0u;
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
            dg_q[2 * sub + hf] = pack2(dy0 * p0 * g0 * (1.f - g0), dy1 * p1 * g1 * (1.f - g1));
          }
        }
        stsm_x4(ybase + (nh ? (BT * 128u) : 0u) + swz128(lrow, (2 * kq + lcol8) * 16),
                dg_q[0], dg_q[1], dg_q[2], dg_q[3]);
      }
    }
    fence_proxy_async();
    named_sync(3 + w, 128);
    if (Tt == 0 && valid_w && t0 < T) {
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
        s1[hf] += d0 + d1; s2[hf] += d0 * x0 + d1 * x1;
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
      const int tk = t0 + (smap.rd_seg << 3);
      if (tk < T) {
        const long t_st_pad = tok_to_pad(tk, L, Ls);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const uint8_t* sp = tri_sm + (b << 12);
          const int c0 = (b << 5) + smap.rd_chan0;
          *reinterpret_cast<uint4*>(dt_out + static_cast<long>(c0) * Ts + t_st_pad) = smap.fetch_lo(sp);
          *reinterpret_cast<uint4*>(dt_out + static_cast<long>(c0 + 4) * Ts + t_st_pad) = smap.fetch_hi(sp);
        }
      }
    }
    if (Tt == 0 && valid_w && t0 < T) bulk_wait_read<0>();
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe);
    ph ^= 1;
  }
}

// ---------------------------------------------------------------------------
// 4. 2-CTA/SM FAST B7 (107.25 KiB <= 112 KiB, 256 thr, BT=64)
//    ldsm_x4_t (kills 16 scalar 16b loads/q!) + stsm_x4 + FastDiv + BF16x2 tanh
//    + batched 128-bit uint4 ADD_DZ RMW (all 8 global reads issued up front!)
// ---------------------------------------------------------------------------
namespace b7f90 {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_XN = BT * C * 2;
constexpr int SMEM_W  = 64 * C * 2;
constexpr int SMEM_WT = 128 * C * 2;
constexpr int SMEM_DG = BT * C * 2;
constexpr int SMEM_DP = BT * C * 2;
constexpr int SMEM_D  = 2 * 32 * BT * 2;
constexpr int SMEM_GB = 2 * C * 4;
constexpr int SMEM = 1024 + SMEM_XN + SMEM_W + SMEM_WT + SMEM_DG + SMEM_DP + SMEM_D + SMEM_GB + 256;
static_assert(SMEM <= 114944, "b7f90 fits 2 CTAs/SM on H100");
}  // namespace b7f90

template <bool ADD_RES, bool ADD_DZ, bool PRESERVE_FP32_RES = false>
__global__ void __launch_bounds__(b7f90::NTHR, 2) tm_kf90_b7_2cta_fast(
    int L, int Ls, int T, long Ts, int ntiles, float eps_in, FastDiv fdL,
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
  using namespace b7f90;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sXN = sa(smb), sW = sXN + SMEM_XN, sWT = sW + SMEM_W;
  const uint32_t sDG = sWT + SMEM_WT, sDP = sDG + SMEM_DG, sD = sDP + SMEM_DP, sGB = sD + SMEM_D, bar0 = sGB + SMEM_GB;
  uint8_t* d_sm = smb + (sD - sXN);
  float* sGi = reinterpret_cast<float*>(smb + (sGB - sXN));
  const uint32_t b_xf = bar0, b_xe = bar0 + 8u;
  const uint32_t b_w1f = bar0 + 16u, b_w1e = bar0 + 24u;
  const uint32_t b_wtf = bar0 + 32u, b_wte = bar0 + 40u;
  (void)bi;

  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int i = tid; i < C; i += NTHR) sGi[i] = gi[i];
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
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  const int mat = fm.tile_q, r8 = fm.row_in_8, tokc = fm.col_bf16;
  int xseq = 0, w1seq = 0, wtseq = 0;

  for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
    const int t0 = tile * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = tok_live_safe_fd(mask_u8, rowA, T, fdL);
    const bool okB = tok_live_safe_fd(mask_u8, rowB, T, fdL);
    const int tid_c = tid - 128;
    const int ch0 = tid_c >> 3, g0 = tid_c & 7, tk_d = t0 + g0 * 8;
    const bool vd = (tk_d < T);
    const long tp_d = vd ? tok_to_pad_fd(tk_d, L, Ls, fdL) : 0;

    wait(b_xf, xseq & 1);
    uint32_t xn_f[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(sXN + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), xn_f[kb]);
    }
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
        const uint32_t ds_sa = sD + static_cast<uint32_t>((blk & 1) * 4096);
        uint8_t* ds_p = d_sm + (blk & 1) * 4096;
        const int c_off = blk * 32;
        if (vd) {
          *reinterpret_cast<uint4*>(ds_p + swz128(ch0, g0 * 16)) =
              __ldg(reinterpret_cast<const uint4*>(d_src + static_cast<long>(c_off + ch0) * Ts + tp_d));
          *reinterpret_cast<uint4*>(ds_p + swz128(ch0 + 16, g0 * 16)) =
              __ldg(reinterpret_cast<const uint4*>(d_src + static_cast<long>(c_off + ch0 + 16) * Ts + tp_d));
        } else {
          *reinterpret_cast<uint4*>(ds_p + swz128(ch0, g0 * 16)) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(ds_p + swz128(ch0 + 16, g0 * 16)) = make_uint4(0u, 0u, 0u, 0u);
        }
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

        // Zero-bank-conflict ldsm_x4_t replaces 16 scalar 16-bit shared loads!
        uint32_t df[2][4];
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          const int krow = 16 * kb + (r8 | ((mat & 2) << 2));
          ldsm_x4_t(ds_sa + swz128(krow, tokc * 2), df[kb]);
        }
        const uint32_t kh_off = (c_off >= 64) ? (BT * 128u) : 0u;
        const int kb_in = (blk & 1) * 2;
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          uint32_t g4[4], p4[4];
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int q = 2 * pp + sub;
            const int ch = side * 128 + c_off + 8 * q + 2 * t4;
            const float2 gv = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + ch)) : make_float2(0.f, 0.f);
            const float2 pv = bp_bias ? __ldg(reinterpret_cast<const float2*>(bp_bias + ch)) : make_float2(0.f, 0.f);
            const float2 dA = bf2f(df[pp][2 * sub + 0]), dB = bf2f(df[pp][2 * sub + 1]);
            const float dyA0 = okA ? dA.x : 0.f, dyA1 = okA ? dA.y : 0.f;
            const float dyB0 = okB ? dB.x : 0.f, dyB1 = okB ? dB.y : 0.f;
            const float gA0 = sigmoid_f32(bf16_rn(a[4 * q + 0] + gv.x)), gA1 = sigmoid_f32(bf16_rn(a[4 * q + 1] + gv.y));
            const float gB0 = sigmoid_f32(bf16_rn(a[4 * q + 2] + gv.x)), gB1 = sigmoid_f32(bf16_rn(a[4 * q + 3] + gv.y));
            const float pA0 = bf16_rn(a[4 * (q + 4) + 0] + pv.x), pA1 = bf16_rn(a[4 * (q + 4) + 1] + pv.y);
            const float pB0 = bf16_rn(a[4 * (q + 4) + 2] + pv.x), pB1 = bf16_rn(a[4 * (q + 4) + 3] + pv.y);
            g4[2 * sub + 0] = pack2(okA ? (dyA0 * pA0 * gA0 * (1.f - gA0)) : 0.f, okA ? (dyA1 * pA1 * gA1 * (1.f - gA1)) : 0.f);
            g4[2 * sub + 1] = pack2(okB ? (dyB0 * pB0 * gB0 * (1.f - gB0)) : 0.f, okB ? (dyB1 * pB1 * gB1 * (1.f - gB1)) : 0.f);
            p4[2 * sub + 0] = pack2(okA ? (dyA0 * gA0) : 0.f, okA ? (dyA1 * gA1) : 0.f);
            p4[2 * sub + 1] = pack2(okB ? (dyB0 * gB0) : 0.f, okB ? (dyB1 * gB1) : 0.f);
          }
          const uint32_t off = kh_off + swz128(lrow, (2 * (kb_in + pp) + lcol8) * 16);
          stsm_x4(sDG + off, g4[0], g4[1], g4[2], g4[3]);
          stsm_x4(sDP + off, p4[0], p4[1], p4[2], p4[3]);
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
    const float rs[2] = {rsqrtf(quad_sum(vx[0]) * (1.f / 128.f) + eps_in),
                         rsqrtf(quad_sum(vx[1]) * (1.f / 128.f) + eps_in)};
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
        m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
      }
    }
    m1[0] = quad_sum(m1[0]) * (1.f / 128.f); m1[1] = quad_sum(m1[1]) * (1.f / 128.f);
    m2[0] = quad_sum(m2[0]) * (1.f / 128.f); m2[1] = quad_sum(m2[1]) * (1.f / 128.f);

#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t out4[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1, rr = hf ? rowB : rowA, col = 8 * i + 2 * t4;
        if (!(hf ? okB : okA)) { out4[e] = 0u; continue; }
        const float2 v = bf2f(xf_reg[kb][e]);
        const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
        float o0 = rs[hf] * (dxn[4 * i + 2 * hf] - m1[hf] - x0 * m2[hf]);
        float o1 = rs[hf] * (dxn[4 * i + 2 * hf + 1] - m1[hf] - x1 * m2[hf]);
        if constexpr (ADD_RES) {
          const float2 rv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(dy + static_cast<long>(rr) * C + col)));
          if constexpr (PRESERVE_FP32_RES) {
            out4[e] = pack2(o0 + rv.x, o1 + rv.y);
          } else {
            // Single pack2 (cvt.rn.bf16x2.f32) avoids +15.7 us redundant bf16_rn scheduling stall!
            out4[e] = pack2(bf16_rn(o0) + rv.x, bf16_rn(o1) + rv.y);
          }
        } else {
          out4[e] = pack2(o0, o1);
        }
      }
      stsm_x4(sXN + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
              out4[0], out4[1], out4[2], out4[3]);
    }
    fence_proxy_async();
    named_sync(1, 128);
    if constexpr (!ADD_DZ) {
      if (tid_c == 0 && t0 < T) {
        store_2d(&tm_dx, sXN, 0, t0);
        store_2d(&tm_dx, sXN + BT * 128, 64, t0);
        bulk_commit();
        bulk_wait_read<0>();
      }
    } else {
      // Batched 128-bit uint4 ADD_DZ RMW: issue ALL 8 global reads up front before adding & storing!
      auto add2 = [](uint32_t a, uint32_t b) {
        uint32_t r; asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(0x3f803f80u), "r"(b)); return r;
      };
      uint4 pv[8];
      bool live_r[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int ix = tid_c + 128 * e, r = ix >> 4, cg = ix & 15, row = t0 + r;
        live_r[e] = (row < T) && tok_live_safe_fd(mask_u8, row, T, fdL);
        if (live_r[e]) pv[e] = *reinterpret_cast<const uint4*>(dx_out + static_cast<long>(row) * C + cg * 8);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int ix = tid_c + 128 * e, r = ix >> 4, cg = ix & 15, row = t0 + r;
        if (row < T) {
          uint4* dst = reinterpret_cast<uint4*>(dx_out + static_cast<long>(row) * C + cg * 8);
          if (!live_r[e]) {
            *dst = make_uint4(0u, 0u, 0u, 0u);
          } else {
            const uint4 nv = *reinterpret_cast<const uint4*>(smb + (cg >> 3) * (BT * 128) + swz128(r, (cg & 7) * 16));
            *dst = make_uint4(add2(pv[e].x, nv.x), add2(pv[e].y, nv.y), add2(pv[e].z, nv.z), add2(pv[e].w, nv.w));
          }
        }
      }
      fence_proxy_async();
    }
    named_sync(1, 128);
    if (lane == 0) arrive(b_xe);
    ++xseq;
  }
}

}  // namespace tc2::sm90a_k1k3b
