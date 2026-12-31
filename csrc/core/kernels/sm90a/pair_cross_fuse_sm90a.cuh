// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
// Wave 5 (W5-FUSE) Exact-BF16 Cross-Sublayer Pair Fusion Kernels — Hopper sm_90a.
//
// Three exact-BF16 cross-sublayer seam fusions (100% exact BF16 + FP32 LN/sig/accum,
// exact keep_u8 JAX PRNG dropout, 0 B stack / 0 B spills, fence_proxy_async() before
// every TMA overwrite/store, zero cudaMalloc, CMDBUF=1 capture-safe):
//   1. SEAM 1: TM_out K3 -> TM_in K1 (persistent 2 CTAs/SM, 256 thr, 108.5 KiB <= 112.25 KiB;
//              sWo+sWg pinned, sTri+sZ reused as W1[2], Z_mid stays pure REGISTER-resident in rec0!).
//   2. SEAM 2: TA_end F3 -> PairTransition (2 CTAs/SM, 128 thr, WGMMA, 97 KiB <= 112.25 KiB;
//              Z_ta stays in SMEM — never touches HBM in rec0, optional write-once in rec1!).
//   3. SEAM 3: PairTransition_bwd -> TA_end B3 gate_bwd (2 CTAs/SM, 128 thr, WGMMA,
//              96.5 KiB <= 112.25 KiB; dZ_ta stays in SMEM, optional seed write-once!).
//
// All __global__ kernels live in private namespace `tc2_w5_fuse_sm90` so linking
// alongside W4-1A/W4-2B/W4-6 into one sealed DSO has ZERO duplicate symbols.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace tc2_w5_fuse_sm90 {

using bf = __nv_bfloat16;
static constexpr int kC = 128;
static constexpr int kH = 512;
static constexpr int kNH = 4;
static constexpr int kMaskWords = kH / 32;
static constexpr float kInvC = 1.0f / 128.0f;
static constexpr int kMax2CtaSmem = 114944;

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
    fprintf(stderr, "afm_pair_cross_fuse_sm90a: cuTensorMapEncodeTiled unavailable (%s)\n", what);
    return false;
  }
  CUresult r = fn(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, R, const_cast<void*>(base),
      gdim, gstr, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
      l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "afm_pair_cross_fuse_sm90a: cuTensorMapEncodeTiled(%s) failed: %d\n", what, static_cast<int>(r));
    return false;
  }
  *out = m;
  return true;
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)

__device__ __forceinline__ uint32_t sa(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t swz128(uint32_t row, uint32_t col_bytes) {
  return ((row << 7) + col_bytes) ^ ((row & 7u) << 4);
}
__device__ __forceinline__ int swz64(int row, int c8) {
  return row * 8 + (c8 ^ (row & 7));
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
__device__ __forceinline__ void wait_bar(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "TW90_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TW90_%=;\n}\n"
      :: "r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) {
  asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory");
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
__device__ __forceinline__ void cp_async_16b(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_16b_z(uint32_t dst, const void* src, bool pred) {
  const uint32_t sz = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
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
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr, uint32_t lbo_bytes, uint32_t sbo_bytes, uint32_t layout = 1u) {
  uint64_t d = static_cast<uint64_t>((saddr >> 4) & 0x3FFFu);
  d |= static_cast<uint64_t>((lbo_bytes >> 4) & 0x3FFFu) << 16;
  d |= static_cast<uint64_t>((sbo_bytes >> 4) & 0x3FFFu) << 32;
  d |= static_cast<uint64_t>(layout & 3u) << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_k128(uint32_t saddr) { return gdesc(saddr, 16u, 1024u, 1u); }

#define WF90_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define WF90_D32(b) WF90_D8(b), WF90_D8(b+8), WF90_D8(b+16), WF90_D8(b+24)
#define WF90_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"

template <int TB, int SCALE_D>
__device__ __forceinline__ void mma_rs_n64_c(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WF90_L32 ", {%32,%33,%34,%35}, %36, %37, 1, 1, %38;\n"
      : WF90_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "n"(SCALE_D), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WF90_L32 ", {%32,%33,%34,%35}, %36, p, 1, 1, %38;\n}\n"
      : WF90_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TA, int TB, int SCALE_D>
__device__ __forceinline__ void mma_ss_n64_c(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WF90_L32 ", %32, %33, %34, 1, 1, %35, %36;\n"
      : WF90_D32(0) : "l"(a), "l"(b), "n"(SCALE_D), "n"(TA), "n"(TB));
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
__device__ __forceinline__ float bf16_lo(uint32_t v) { return bf2f(v).x; }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return bf2f(v).y; }
__device__ __forceinline__ float bf16_rn(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ uint32_t add_bf16x2_rn(uint32_t a, uint32_t b) {
  uint32_t r; asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ uint32_t bf16_gt0_bit(uint32_t h16) {
  return (((h16 & 0xffffu) - 1u) < 0x7f80u) ? 1u : 0u;
}
__device__ __forceinline__ uint32_t max_bf16x2_zero(uint32_t a) {
  uint32_t r, z = 0u; asm("max.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(z)); return r;
}
__device__ __forceinline__ float sigmoid_t(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint16_t load_keep_u8x2(const uint8_t* p) {
  return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}
__device__ __forceinline__ float apply_drop_f32(float x_bf_val, uint8_t keep, float inv_kr) {
  return keep ? bf16_rn(x_bf_val * inv_kr) : 0.f;
}
__device__ __forceinline__ float quad_sum(float v) {
  constexpr uint32_t kWarpMask = 0xffffffffu;
  const float pair_sum = v + __shfl_xor_sync(kWarpMask, v, 1);
  return pair_sum + __shfl_xor_sync(kWarpMask, pair_sum, 2);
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
__device__ __forceinline__ void ln_frag_128(
    uint32_t (&f)[8][4], const float* sGamma, const float* sBeta, int lane, float eps,
    float (&mu_out)[2], float (&rs_out)[2], bool ok0 = true, bool ok1 = true) {
  constexpr float invC = 1.f / 128.f;
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 a0 = bf2f(f[kb][0]), a1 = bf2f(f[kb][2]);
    const float2 b0 = bf2f(f[kb][1]), b1 = bf2f(f[kb][3]);
    s0 += (a0.x + a0.y) + (a1.x + a1.y);
    s1 += (b0.x + b0.y) + (b1.x + b1.y);
  }
  const float qs0 = quad_sum(s0), qs1 = quad_sum(s1);
  const float mu0 = ok0 ? (qs0 * invC) : 0.f;
  const float mu1 = ok1 ? (qs1 * invC) : 0.f;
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
  const float qv0 = quad_sum(v0), qv1 = quad_sum(v1);
  const float r0 = ok0 ? rsqrtf(qv0 * invC + eps) : 0.f;
  const float r1 = ok1 ? rsqrtf(qv1 * invC + eps) : 0.f;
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
    f[kb][0] = ok0 ? pack2(fmaf((a0.x - mu0) * r0, g0.x, c0.x), fmaf((a0.y - mu0) * r0, g0.y, c0.y)) : 0u;
    f[kb][1] = ok1 ? pack2(fmaf((b0.x - mu1) * r1, g0.x, c0.x), fmaf((b0.y - mu1) * r1, g0.y, c0.y)) : 0u;
    f[kb][2] = ok0 ? pack2(fmaf((a1.x - mu0) * r0, g1.x, c1.x), fmaf((a1.y - mu0) * r0, g1.y, c1.y)) : 0u;
    f[kb][3] = ok1 ? pack2(fmaf((b1.x - mu1) * r1, g1.x, c1.x), fmaf((b1.y - mu1) * r1, g1.y, c1.y)) : 0u;
  }
}

#endif  // __CUDA_ARCH__ >= 900

// =============================================================================
// SEAM 1 (sm_90a): Persistent 2-CTA/SM Fused TM_out K3 -> TM_in K1
//   sWo(32K) + sWg(32K) pinned + sAct(32K: sTri/sZ <-> sW1[2]) + sStg(8K) + sGB(3K) + 2K
//   = 111,616 B? Let's check exact byte total <= 114,944 B!
//   1024 align + 32768 + 32768 + 32768 + 8192 + 3072 + 256 = 110,848 B <= 114,944 B!
// =============================================================================
namespace s1_90 {
constexpr int BT = 64, NTHR = 256, NSLOT = 2, NBLK = 8;
constexpr int SMEM_WO = kC * kC * 2;        // 32,768
constexpr int SMEM_WG = kC * kC * 2;        // 32,768
constexpr int SMEM_ACT = 2 * BT * kC * 2;   // 32,768 (sTri=16K, sZ=16K <-> sW1[0..1]=2x16K)
constexpr int SMEM_STG = 2 * 4096;          //  8,192
constexpr int SMEM_GB = 6 * kC * 4;         //  3,072 (gi_o, bi_o, go_o, bo_o, gi_i, bi_i)
constexpr int SMEM = 1024 + SMEM_WO + SMEM_WG + SMEM_ACT + SMEM_STG + SMEM_GB + 256;
static_assert(SMEM <= kMax2CtaSmem, "SEAM1 sm90a fits 2 CTAs/SM");
}  // namespace s1_90

template <bool ADD_RES, bool HAS_DROP, bool WRITE_Z_MID>
__global__ void __launch_bounds__(s1_90::NTHR, 2)
tc2_wf90_seam1_k3_k1(
    int L, int Ls, int T, long Ts, int nchunks,
    float eps_in_out, float eps_out_out, float eps_in_next, FastDiv fdL,
    const __grid_constant__ CUtensorMap tm_wo,
    const __grid_constant__ CUtensorMap tm_wg,
    const __grid_constant__ CUtensorMap tm_z,
    const __grid_constant__ CUtensorMap tm_zmid,
    const __grid_constant__ CUtensorMap tm_w1,
    const bf* __restrict__ tri,
    const bf* __restrict__ z_ptr,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi_o, const float* __restrict__ bi_o,
    const float* __restrict__ go_o, const float* __restrict__ bo_ln_o,
    const float* __restrict__ bo_bias_o, const float* __restrict__ bgo_bias_o,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    const float* __restrict__ gi_n, const float* __restrict__ bi_n,
    const float* __restrict__ bg_bias_n, const float* __restrict__ bp_bias_n,
    bf* __restrict__ planes_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  using namespace s1_90;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sWo = sa(smb);
  const uint32_t sWg = sWo + SMEM_WO;
  const uint32_t sAct = sWg + SMEM_WG;  // slot 0 = sTri (16K), slot 1 = sZ (16K) <-> sW1[0..1]
  const uint32_t sTri = sAct;
  const uint32_t sZ = sAct + 16384u;
  const uint32_t sStg = sAct + SMEM_ACT;
  const uint32_t sGB = sStg + SMEM_STG;
  const uint32_t bar0 = sGB + SMEM_GB;

  float* sGiO = reinterpret_cast<float*>(smb + (sGB - sWo));
  float* sBiO = sGiO + kC;
  float* sGoO = sBiO + kC;
  float* sBoO = sGoO + kC;
  float* sGiN = sBoO + kC;
  float* sBiN = sGiN + kC;

  // Barriers: 0=wog_f, 1=z_f, 2=k3_done, 3..4=w1f[0..1], 5..6=w1e[0..1]
  const uint32_t bar_wog = bar0;
  const uint32_t bar_zf = bar0 + 8u;
  const uint32_t bar_k3d = bar0 + 16u;
  auto wf = [&](int s) { return bar0 + 24u + 8u * s; };
  auto we = [&](int s) { return bar0 + 40u + 8u * s; };

  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int i = tid; i < kC; i += NTHR) {
    sGiO[i] = gi_o[i]; sBiO[i] = bi_o[i];
    sGoO[i] = go_o[i]; sBoO[i] = bo_ln_o[i];
    sGiN[i] = gi_n[i]; sBiN[i] = bi_n[i];
  }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sWo));
    bar_init(bars + 0, 1);  // wog
    bar_init(bars + 1, 1);  // zf
    bar_init(bars + 2, 4);  // k3_done (4 warps in WG1)
    for (int s = 0; s < NSLOT; ++s) {
      bar_init(bars + 3 + s, 1);  // w1f[s]
      bar_init(bars + 5 + s, 4);  // w1e[s]
    }
    bar_init_fence();
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&tm_wo); prefetch_map(&tm_wg);
      prefetch_map(&tm_z); prefetch_map(&tm_w1);
      expect_tx(bar_wog, SMEM_WO + SMEM_WG);
      for (int kh = 0; kh < 2; ++kh) {
        load_2d(&tm_wo, sWo + kh * (kC * 128), bar_wog, kh * 64, 0);
        load_2d(&tm_wg, sWg + kh * (kC * 128), bar_wog, kh * 64, 0);
      }
      int zseq = 0, k3seq = 0, ws = 0, wph = 0, b_glob = 0;
      for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
        // Before overwriting sZ with z_0 on tile > first, ensure K1 b=7 (slot 1) finished!
        if (b_glob >= 2) wait_bar(we(1), wph ^ 1);
        expect_tx(bar_zf, 16384u);
        load_2d(&tm_z, sZ, bar_zf, 0, tile * BT);
        load_2d(&tm_z, sZ + BT * 128, bar_zf, 64, tile * BT);
        ++zseq;
        // Wait until Compute WG finishes reading sTri+sZ (and optional z_mid TMA store!).
        wait_bar(bar_k3d, k3seq & 1);
        ++k3seq;
        for (int b = 0; b < NBLK; ++b) {
          if (b_glob >= 2) wait_bar(we(ws), wph ^ 1);
          expect_tx(wf(ws), 64 * kC * 2);
          const uint32_t dw = sAct + static_cast<uint32_t>(ws) * 16384u;
          load_2d(&tm_w1, dw, wf(ws), 0, 64 * b);
          load_2d(&tm_w1, dw + 64 * 128, wf(ws), 64, 64 * b);
          if (++ws == NSLOT) { ws = 0; wph ^= 1; }
          ++b_glob;
        }
      }
    }
    return;
  }

  reg_alloc<224>();
  const int wiw = warp, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  const int mat = fm.tile_q, r8 = fm.row_in_8, tokc = fm.col_bf16;
  const StmStageMap32x64 smap = StmStageMap32x64::init(wiw, lane);
  const float inv_kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  uint8_t* tri_sm = smb + (sTri - sWo);

  wait_bar(bar_wog, 0);
  int zseq = 0, ws = 0, wph = 0;
  for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
    const int t0 = tile * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = tok_live_safe_fd(mask_u8, rowA, T, fdL);
    const bool okB = tok_live_safe_fd(mask_u8, rowB, T, fdL);
    uint32_t jAu = 0u, jBu = 0u;
    if constexpr (HAS_DROP) {
      fdL.div_u(static_cast<uint32_t>(rowA), jAu);
      fdL.div_u(static_cast<uint32_t>(rowB), jBu);
    }

    // Load tri[128, 64] into sTri (safe: previous tile's b=6 finished before b=7 completed!)
    for (int i = tid - 128; i < 128 * (BT / 8); i += 128) {
      const int ch = i >> 3, g = i & 7;
      const long tp = tok_to_pad_fd(t0 + g * 8, L, Ls, fdL);
      *reinterpret_cast<uint4*>(tri_sm + swz128(ch, g * 16)) =
          __ldg(reinterpret_cast<const uint4*>(tri + static_cast<long>(ch) * Ts + tp));
    }
    wait_bar(bar_zf, zseq & 1);
    ++zseq;
    named_sync(1, 128);

    uint32_t fx[8][4], fz[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int krow = 16 * kb + (r8 | ((mat & 2) << 2));
      ldsm_x4_t(sTri + swz128(krow, tokc * 2), fx[kb]);
      ldsm_x4(sZ + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), fz[kb]);
    }
    float mu_o[2], rs_o[2], mu_i[2], rs_i[2];
    ln_frag_128(fx, sGoO, sBoO, lane, eps_out_out, mu_o, rs_o);
    ln_frag_128(fz, sGiO, sBiO, lane, eps_in_out, mu_i, rs_i);
    if constexpr (!WRITE_Z_MID) {
      // Both sTri and sZ are 100% free! Release DMA WG to prefetch W1[0..1] in parallel with K3 WGMMA!
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(bar_k3d);
    }

    // K3 WGMMA: compute Z_mid PURELY IN REGISTERS (fa[8][4])!
    uint32_t fa[8][4];
    for (int nh = 0; nh < 2; ++nh) {
      const uint32_t w_nh = nh * (64 * 128);
      float accP[32]{}, accG[32]{};
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(accP, fx[kb], desc_k128(sWo + w_nh + (kb >> 2) * (kC * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(accG, fz[kb], desc_k128(sWg + w_nh + (kb >> 2) * (kC * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(accP);
      fence_regs(accG);

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = 64 * nh + 8 * i + 2 * t4;
        const float2 bov = bo_bias_o ? __ldg(reinterpret_cast<const float2*>(bo_bias_o + col)) : make_float2(0.f, 0.f);
        const float2 bgv = bgo_bias_o ? __ldg(reinterpret_cast<const float2*>(bgo_bias_o + col)) : make_float2(0.f, 0.f);
        const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jAu * kC + col) : 0u;
        const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jBu * kC + col) : 0u;
        uint32_t pk_hf[2];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? okB : okA)) { pk_hf[hf] = 0u; continue; }
          float o0 = bf16_rn(bf16_rn(accP[4 * i + 2 * hf] + bov.x) * sigmoid_t(bf16_rn(accG[4 * i + 2 * hf] + bgv.x)));
          float o1 = bf16_rn(bf16_rn(accP[4 * i + 2 * hf + 1] + bov.y) * sigmoid_t(bf16_rn(accG[4 * i + 2 * hf + 1] + bgv.y)));
          if constexpr (HAS_DROP) {
            const uint16_t k2 = hf ? k2B : k2A;
            o0 = apply_drop_f32(o0, static_cast<uint8_t>(k2 & 0xffu), inv_kr);
            o1 = apply_drop_f32(o1, static_cast<uint8_t>(k2 >> 8), inv_kr);
          }
          if constexpr (ADD_RES) {
            const int rrow = hf ? rowB : rowA;
            const float2 zv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(z_ptr + static_cast<long>(rrow) * kC + col)));
            o0 += zv.x; o1 += zv.y;
          }
          pk_hf[hf] = pack2(o0, o1);
        }
        const int kb_out = nh * 4 + (i >> 1);
        const int es = (i & 1) * 2;
        fa[kb_out][es + 0] = pk_hf[0];
        fa[kb_out][es + 1] = pk_hf[1];
      }
    }

    if constexpr (WRITE_Z_MID) {
      named_sync(1, 128);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        stsm_x4(sZ + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
                fa[kb][0], fa[kb][1], fa[kb][2], fa[kb][3]);
      }
      fence_proxy_async();
      named_sync(1, 128);
      if (warp == 0 && lane == 0 && t0 < T) {
        store_2d(&tm_zmid, sZ, 0, t0);
        store_2d(&tm_zmid, sZ + BT * 128, 64, t0);
        bulk_commit();
        bulk_wait_read<0>();
      }
      named_sync(1, 128);
      __syncwarp();
      if (lane == 0) arrive(bar_k3d);
    }

    // Exact LN(Z_mid) PURELY IN REGISTERS (fa[8][4]) -> zero SMEM/HBM round-trip!
    float mu_n[2], rs_n[2];
    ln_frag_128(fa, sGiN, sBiN, lane, eps_in_next, mu_n, rs_n);

    // K1 Phase: WGMMA rs directly from fa[8][4] x sW1[ws] (sTri+sZ reused!)
    const int tok_st = t0 + (smap.rd_seg << 3);
    const bool valid_st = (tok_st < T);
    const long t_st_pad = valid_st ? tok_to_pad_fd(tok_st, L, Ls, fdL) : 0;
    for (int b = 0; b < NBLK; ++b) {
      wait_bar(wf(ws), wph);
      const uint32_t wbase = sAct + static_cast<uint32_t>(ws) * 16384u;
      float acc[32]{};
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
        const float2 gv = bg_bias_n ? __ldg(reinterpret_cast<const float2*>(bg_bias_n + ch)) : make_float2(0.f, 0.f);
        const float2 pv = bp_bias_n ? __ldg(reinterpret_cast<const float2*>(bp_bias_n + ch)) : make_float2(0.f, 0.f);
        staged[q][0] = pack2(okA ? (sigmoid_t(bf16_rn(acc[4 * q + 0] + gv.x)) * bf16_rn(acc[4 * (q + 4) + 0] + pv.x)) : 0.f,
                             okA ? (sigmoid_t(bf16_rn(acc[4 * q + 1] + gv.y)) * bf16_rn(acc[4 * (q + 4) + 1] + pv.y)) : 0.f);
        staged[q][1] = pack2(okB ? (sigmoid_t(bf16_rn(acc[4 * q + 2] + gv.x)) * bf16_rn(acc[4 * (q + 4) + 2] + pv.x)) : 0.f,
                             okB ? (sigmoid_t(bf16_rn(acc[4 * q + 3] + gv.y)) * bf16_rn(acc[4 * (q + 4) + 3] + pv.y)) : 0.f);
      }
      const uint32_t slot_u = StmStageMap32x64::slot_ring2_u32(sStg, b);
      const uint8_t* slot_p = smb + (slot_u - sWo);
      smap.emit_block(slot_u, staged);
      named_sync(1, 128);
      if (valid_st) {
        const int c0 = (b << 5) + smap.rd_chan0;
        *reinterpret_cast<uint4*>(planes_out + static_cast<long>(c0) * Ts + t_st_pad) = smap.fetch_lo(slot_p);
        *reinterpret_cast<uint4*>(planes_out + static_cast<long>(c0 + 4) * Ts + t_st_pad) = smap.fetch_hi(slot_p);
      }
    }
    // Wait: before writing sTri on next tile, make sure b=6 completed (we waited on b=6 above) -> sync WG1!
    named_sync(1, 128);
  }
#else
  (void)L; (void)Ls; (void)T; (void)Ts; (void)nchunks;
  (void)eps_in_out; (void)eps_out_out; (void)eps_in_next; (void)fdL;
  (void)tm_wo; (void)tm_wg; (void)tm_z; (void)tm_zmid; (void)tm_w1;
  (void)tri; (void)z_ptr; (void)mask_u8;
  (void)gi_o; (void)bi_o; (void)go_o; (void)bo_ln_o; (void)bo_bias_o; (void)bgo_bias_o;
  (void)keep_u8; (void)kr_ptr; (void)gi_n; (void)bi_n; (void)bg_bias_n; (void)bp_bias_n;
  (void)planes_out;
#endif
}

// =============================================================================
// SEAM 2 (sm_90a): Fused TA_end F3 -> PairTransition (2 CTAs/SM, 128 thr, WGMMA)
//   SMEM: sX0/1(16K) + sR0/1(16K) + sW1(32K, reused for Wo!) + sW2(32K) + 1K = 97 KiB <= 112.25 KiB
// =============================================================================
struct Seam2Sm90Params {
  const bf* o;                // [T, 128] attention frame (sm_90a layout!)
  const bf* g;                // [T, 128] attention frame
  const bf* wo;               // [128, 128] BF16
  const float* bo_f32;        // [128] FP32 nullable
  const float* gb_f32;        // [128] FP32 nullable
  const bf* res;              // [T, 128] module frame nullable
  const uint8_t* seq_mask;    // [L] nullable
  const uint8_t* keep_u8;     // [L, 128] nullable
  const float* kr_ptr;        // nullable
  bf* z_ta_out;               // [T, 128] module frame nullable
  const float* ln_scale;      // [128] FP32
  const float* ln_offset;     // [128] FP32
  const bf* w1;               // [128, 512] BF16 Haiku [in, out]
  const float* b1;            // [512] FP32
  const bf* w2;               // [512, 128] BF16 Haiku [in, out]
  const float* b2;            // [128] FP32
  bf* z_out;                  // [T, 128] module frame
  uint32_t* relu_mask_u32;    // [T, 16] nullable
  float* tape_ln_stats_out;   // [T, 2] nullable
  int64_t T;
  int L, transposed;
  float eps;
  FastDiv fdL;
};

static constexpr int kSeam2Sm90Smem = (64 * 8 * 4 + 2048 + 2048) * 16 + 1024;  // 99,328 B (97 KiB -> 2 CTAs/SM!)
static_assert(kSeam2Sm90Smem <= kMax2CtaSmem, "SEAM2 sm90a fits 2 CTAs/SM");

template <bool DROP, bool SAVE_MASK, bool WRITE_STATS, bool WRITE_Z_TA>
__global__ void __launch_bounds__(128, 2)
tc2_wf90_seam2_f3_pt(const Seam2Sm90Params p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int BM = 64;
  constexpr int BH = 64;
  constexpr int kHSteps = kH / BH;  // 8
  constexpr int kPanel = BM * 8;    // 512 uint4 (8 KiB)

  extern __shared__ uint4 smem_raw[];
  uint4* sX0 = smem_raw;              // 8 KiB (LN panel 0; F3 O panel 0)
  uint4* sX1 = sX0 + kPanel;          // 8 KiB (LN panel 1; F3 O panel 1)
  uint4* sR0 = sX1 + kPanel;          // 8 KiB (raw Z_ta panel 0; F3 G panel 0)
  uint4* sR1 = sR0 + kPanel;          // 8 KiB (raw Z_ta panel 1; F3 G panel 1)
  uint4* sW1 = sR1 + kPanel;          // 32 KiB (2 x 16K W1; reused for Wo[128,128] in F3!)
  uint4* sW2 = sW1 + 2048;            // 32 KiB (2 x 16K W2)

  const int tid = threadIdx.x;
  const int warp_in_wg = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_lo_loc = warp_in_wg * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;
  const int lrow = warp_in_wg * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int lcol8 = lane >> 4;

  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int n_rows = (row_base + BM <= p.T) ? BM : static_cast<int>(p.T - row_base);
  const int64_t row_end = row_base + n_rows;
  const unsigned L = static_cast<unsigned>(p.L);

  auto decode_row = [&](int64_t drow, size_t& tk, unsigned& bc, bool& live) {
    if (drow < row_end) {
      uint32_t j_m = 0u;
      const uint32_t i_m = p.fdL.div_u(static_cast<uint32_t>(drow), j_m);
      live = (!p.seq_mask) || (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
      tk = p.transposed ? (static_cast<size_t>(j_m) * L + i_m) : static_cast<size_t>(drow);
      bc = p.transposed ? i_m : j_m;
    } else {
      live = false; tk = 0u; bc = 0u;
    }
  };

  // --- Phase 1: cp.async O -> sX0/1, G -> sR0/1, Wo -> sW1 (32 KiB, 4 panels of [64,64] K-major!) ---
  for (int idx = tid; idx < BM * 16; idx += 128) {
    const int r = idx >> 4, c8 = idx & 15;
    size_t tk; unsigned bc; bool live;
    decode_row(row_base + r, tk, bc, live);
    uint4* dst_o = (c8 < 8) ? (sX0 + swz64(r, c8)) : (sX1 + swz64(r, c8 - 8));
    uint4* dst_g = (c8 < 8) ? (sR0 + swz64(r, c8)) : (sR1 + swz64(r, c8 - 8));
    cp_async_16b_z(sa(dst_o), reinterpret_cast<const uint4*>(p.o + tk * kC) + c8, live);
    cp_async_16b_z(sa(dst_g), reinterpret_cast<const uint4*>(p.g + tk * kC) + c8, live);
  }
  const uint4* wo_g4 = reinterpret_cast<const uint4*>(p.wo);
  for (int idx = tid; idx < 128 * 16; idx += 128) {
    const int n = idx >> 4, k8 = idx & 15;
    const int nh = n >> 6, kh = k8 >> 3;
    uint4* dst = sW1 + (nh * 2 + kh) * 512 + swz64(n & 63, k8 & 7);
    cp_async_16b(sa(dst), wo_g4 + n * 16 + k8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  // --- Phase 2: F3 WGMMA (a = sig(G + GB) * O, Z_ta = res + drop(a @ Wo^T + BO)) ---
  size_t tk_h[2]; unsigned bc_h[2]; bool live_h[2];
  decode_row(row_base + row_lo_loc, tk_h[0], bc_h[0], live_h[0]);
  decode_row(row_base + row_hi_loc, tk_h[1], bc_h[1], live_h[1]);
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;

  uint32_t ua[8][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const uint32_t s_o = sa((kb < 4) ? sX0 : sX1) + static_cast<uint32_t>(swz64(lrow, 2 * (kb & 3) + lcol8)) * 16u;
    const uint32_t s_g = sa((kb < 4) ? sR0 : sR1) + static_cast<uint32_t>(swz64(lrow, 2 * (kb & 3) + lcol8)) * 16u;
    uint32_t oo[4], gg[4];
    ldsm_x4(s_o, oo);
    ldsm_x4(s_g, gg);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float2 gv = bf2f(gg[e]);
      const float2 ov = bf2f(oo[e]);
      if (p.gb_f32 != nullptr) {
        const float2 gb = __ldg(reinterpret_cast<const float2*>(p.gb_f32 + 16 * kb + 8 * (e >> 1) + 2 * t));
        gv.x += gb.x; gv.y += gb.y;
      }
      ua[kb][e] = pack2(sigmoid_t(gv.x) * ov.x, sigmoid_t(gv.y) * ov.y);
    }
  }
  const uint32_t swo = sa(sW1);
  float acc_z0[32]{}, acc_z1[32]{};
  wg_fence();
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const int kh = kb >> 2;
    const uint32_t sub = static_cast<uint32_t>(kb & 3) * 32u;
    mma_rs_n64<0>(acc_z0, ua[kb], desc_k128(swo + kh * 8192u + sub), kb ? 1u : 0u);
    mma_rs_n64<0>(acc_z1, ua[kb], desc_k128(swo + (2 + kh) * 8192u + sub), kb ? 1u : 0u);
  }
  wg_commit();
  wg_wait<0>();
  fence_regs(acc_z0); fence_regs(acc_z1);

  const float inv_kr = (DROP && p.kr_ptr != nullptr) ? __fdiv_rn(1.f, __ldg(p.kr_ptr)) : 1.f;
  uint32_t z_raw[8][4];  // [kb][0..3] matching ldsm_x4 layout for instant register LN!
#pragma unroll
  for (int nh = 0; nh < 2; ++nh) {
    float (&az)[32] = (nh == 0) ? acc_z0 : acc_z1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = nh * 64 + 8 * i + 2 * t;
      const float2 bov = p.bo_f32 ? __ldg(reinterpret_cast<const float2*>(p.bo_f32 + col)) : make_float2(0.f, 0.f);
      const uint16_t k2_0 = (DROP && live_h[0]) ? load_keep_u8x2(p.keep_u8 + static_cast<size_t>(bc_h[0]) * kC + col) : 0u;
      const uint16_t k2_1 = (DROP && live_h[1]) ? load_keep_u8x2(p.keep_u8 + static_cast<size_t>(bc_h[1]) * kC + col) : 0u;
      uint32_t pk[2];
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        if (!live_h[hf]) { pk[hf] = 0u; continue; }
        float a0 = az[4 * i + 2 * hf + 0] + bov.x;
        float a1 = az[4 * i + 2 * hf + 1] + bov.y;
        if constexpr (DROP) {
          const uint16_t k2 = hf ? k2_1 : k2_0;
          a0 = apply_drop_f32(bf16_rn(a0), static_cast<uint8_t>(k2 & 0xffu), inv_kr);
          a1 = apply_drop_f32(bf16_rn(a1), static_cast<uint8_t>(k2 >> 8), inv_kr);
        } else if (p.res != nullptr) {
          a0 = bf16_rn(a0); a1 = bf16_rn(a1);
        }
        if (p.res != nullptr) {
          const int64_t dr = hf ? row_hi : row_lo;
          const float2 rv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(p.res + dr * kC + col)));
          a0 += rv.x; a1 += rv.y;
        }
        pk[hf] = pack2(a0, a1);
      }
      const int kb = nh * 4 + (i >> 1);
      const int es = (i & 1) * 2;
      z_raw[kb][es + 0] = pk[0];
      z_raw[kb][es + 1] = pk[1];
    }
  }

  // Save raw Z_ta -> sR0/1 (for PT skip + optional WRITE_Z_TA), start loading PT W1[0]/W2[0]!
  __syncthreads();
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const uint32_t dst_r = sa((kb < 4) ? sR0 : sR1) + static_cast<uint32_t>(swz64(lrow, 2 * (kb & 3) + lcol8)) * 16u;
    stsm_x4(dst_r, z_raw[kb][0], z_raw[kb][1], z_raw[kb][2], z_raw[kb][3]);
  }
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.w2);
  for (int idx = tid; idx < 128 * 8; idx += 128) {
    const int k = idx >> 3, n8 = idx & 7;
    cp_async_16b(sa(sW1 + swz64(k, n8)), w1_g4 + k * 64 + n8);
  }
  for (int idx = tid; idx < 64 * 16; idx += 128) {
    const int k = idx >> 4, n8 = idx & 15;
    uint4* dst = (n8 < 8) ? (sW2 + swz64(k, n8)) : (sW2 + 512 + swz64(k, n8 - 8));
    cp_async_16b(sa(dst), w2_g4 + k * 16 + n8);
  }
  cp_async_commit();

  // Exact FP32 LayerNorm on Z_ta PURELY IN REGISTERS (z_raw -> sX0/1)!
  float s_lo = 0.f, s_hi = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 a0 = bf2f(z_raw[kb][0]), a1 = bf2f(z_raw[kb][2]);
    const float2 b0 = bf2f(z_raw[kb][1]), b1 = bf2f(z_raw[kb][3]);
    s_lo += (a0.x + a0.y) + (a1.x + a1.y);
    s_hi += (b0.x + b0.y) + (b1.x + b1.y);
  }
  const float qs_lo = quad_sum(s_lo);
  const float qs_hi = quad_sum(s_hi);
  const float mean_lo = live_h[0] ? (qs_lo * kInvC) : 0.f;
  const float mean_hi = live_h[1] ? (qs_hi * kInvC) : 0.f;
  float v_lo = 0.f, v_hi = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 a0 = bf2f(z_raw[kb][0]), a1 = bf2f(z_raw[kb][2]);
    const float2 b0 = bf2f(z_raw[kb][1]), b1 = bf2f(z_raw[kb][3]);
    v_lo += (a0.x - mean_lo) * (a0.x - mean_lo) + (a0.y - mean_lo) * (a0.y - mean_lo) +
            (a1.x - mean_lo) * (a1.x - mean_lo) + (a1.y - mean_lo) * (a1.y - mean_lo);
    v_hi += (b0.x - mean_hi) * (b0.x - mean_hi) + (b0.y - mean_hi) * (b0.y - mean_hi) +
            (b1.x - mean_hi) * (b1.x - mean_hi) + (b1.y - mean_hi) * (b1.y - mean_hi);
  }
  const float qv_lo = quad_sum(v_lo);
  const float qv_hi = quad_sum(v_hi);
  const float rstd_lo = live_h[0] ? rsqrtf(qv_lo * kInvC + p.eps) : 0.f;
  const float rstd_hi = live_h[1] ? rsqrtf(qv_hi * kInvC + p.eps) : 0.f;
  if constexpr (WRITE_STATS) {
    if (t == 0 && p.tape_ln_stats_out != nullptr) {
      if (row_lo < row_end) *reinterpret_cast<float2*>(p.tape_ln_stats_out + row_lo * 2) = live_h[0] ? make_float2(mean_lo, rstd_lo) : make_float2(0.f, 0.f);
      if (row_hi < row_end) *reinterpret_cast<float2*>(p.tape_ln_stats_out + row_hi * 2) = live_h[1] ? make_float2(mean_hi, rstd_hi) : make_float2(0.f, 0.f);
    }
  }
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const int k0 = 16 * kb + 2 * t;
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.ln_scale + k0));
    const float2 c0 = __ldg(reinterpret_cast<const float2*>(p.ln_offset + k0));
    const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.ln_scale + k0 + 8));
    const float2 c1 = __ldg(reinterpret_cast<const float2*>(p.ln_offset + k0 + 8));
    const float2 a0 = bf2f(z_raw[kb][0]), b0 = bf2f(z_raw[kb][1]);
    const float2 a1 = bf2f(z_raw[kb][2]), b1 = bf2f(z_raw[kb][3]);
    z_raw[kb][0] = pack2(live_h[0] ? fmaf((a0.x - mean_lo) * rstd_lo, g0.x, c0.x) : 0.f,
                         live_h[0] ? fmaf((a0.y - mean_lo) * rstd_lo, g0.y, c0.y) : 0.f);
    z_raw[kb][1] = pack2(live_h[1] ? fmaf((b0.x - mean_hi) * rstd_hi, g0.x, c0.x) : 0.f,
                         live_h[1] ? fmaf((b0.y - mean_hi) * rstd_hi, g0.y, c0.y) : 0.f);
    z_raw[kb][2] = pack2(live_h[0] ? fmaf((a1.x - mean_lo) * rstd_lo, g1.x, c1.x) : 0.f,
                         live_h[0] ? fmaf((a1.y - mean_lo) * rstd_lo, g1.y, c1.y) : 0.f);
    z_raw[kb][3] = pack2(live_h[1] ? fmaf((b1.x - mean_hi) * rstd_hi, g1.x, c1.x) : 0.f,
                         live_h[1] ? fmaf((b1.y - mean_hi) * rstd_hi, g1.y, c1.y) : 0.f);
    const uint32_t dst_x = sa((kb < 4) ? sX0 : sX1) + static_cast<uint32_t>(swz64(lrow, 2 * (kb & 3) + lcol8)) * 16u;
    stsm_x4(dst_x, z_raw[kb][0], z_raw[kb][1], z_raw[kb][2], z_raw[kb][3]);
  }
  if constexpr (WRITE_Z_TA) {
    __syncthreads();
    for (int idx = tid; idx < BM * 16; idx += 128) {
      const int r = idx >> 4, c8 = idx & 15;
      const int64_t rg = row_base + r;
      if (rg < row_end) {
        st_cs_u4(p.z_ta_out + rg * kC + c8 * 8, (c8 < 8) ? sR0[swz64(r, c8)] : sR1[swz64(r, c8 - 8)]);
      }
    }
  }
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  // --- Phase 3: Exact pair_trans_sm90a_fwd_v2 WGMMA loop (double-buffered sW1/sW2!) ---
  float acc_y0[32], acc_y1[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) { acc_y0[i] = 0.f; acc_y1[i] = 0.f; }
  const uint32_t x0_base = sa(sX0);
  const uint32_t x1_base = sa(sX1);

#pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int stage = hs & 1;
    const int h0 = hs * BH;
    uint4* sW1_cur = sW1 + stage * 1024;
    uint4* sW2_cur = sW2 + stage * 1024;
    if (hs + 1 < kHSteps) {
      uint4* sW1_nxt = sW1 + (stage ^ 1) * 1024;
      uint4* sW2_nxt = sW2 + (stage ^ 1) * 1024;
      const int h_next = (hs + 1) * BH;
      const int n8_base = h_next >> 3;
      for (int idx = tid; idx < 128 * 8; idx += 128) {
        const int k = idx >> 3, n8 = idx & 7;
        cp_async_16b(sa(sW1_nxt + swz64(k, n8)), w1_g4 + k * 64 + n8_base + n8);
      }
      for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int k = idx >> 4, n8 = idx & 15;
        uint4* dst = (n8 < 8) ? (sW2_nxt + swz64(k, n8)) : (sW2_nxt + 512 + swz64(k, n8 - 8));
        cp_async_16b(sa(dst), w2_g4 + (h_next + k) * 16 + n8);
      }
      cp_async_commit();
    }

    float acc_h[32]{};
    const uint32_t w1_base = sa(sW1_cur);
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(acc_h, desc_k128(x0_base + 0u),  desc_k128(w1_base + 0u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x0_base + 32u), desc_k128(w1_base + 2048u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x0_base + 64u), desc_k128(w1_base + 4096u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x0_base + 96u), desc_k128(w1_base + 6144u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x1_base + 0u),  desc_k128(w1_base + 8192u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x1_base + 32u), desc_k128(w1_base + 10240u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x1_base + 64u), desc_k128(w1_base + 12288u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x1_base + 96u), desc_k128(w1_base + 14336u));
    wg_commit();
    wg_wait<0>();

    uint32_t h_a[4][4];
    uint32_t m_lo0 = 0u, m_hi0 = 0u, m_lo1 = 0u, m_hi1 = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = h0 + j * 8 + 2 * t;
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b1 + c0));
      const uint32_t bb = pack2(bv.x, bv.y);
      const uint32_t p_lo = add_bf16x2_rn(pack2(acc_h[j * 4 + 0], acc_h[j * 4 + 1]), bb);
      const uint32_t p_hi = add_bf16x2_rn(pack2(acc_h[j * 4 + 2], acc_h[j * 4 + 3]), bb);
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
      if (t == 0 && p.relu_mask_u32 != nullptr) {
        const int wc = h0 >> 5;
        if (row_lo < row_end) *reinterpret_cast<uint2*>(&p.relu_mask_u32[row_lo * kMaskWords + wc]) = live_h[0] ? make_uint2(m_lo0, m_lo1) : make_uint2(0u, 0u);
        if (row_hi < row_end) *reinterpret_cast<uint2*>(&p.relu_mask_u32[row_hi * kMaskWords + wc]) = live_h[1] ? make_uint2(m_hi0, m_hi1) : make_uint2(0u, 0u);
      }
    }

    const uint32_t w2_p0 = sa(sW2_cur);
    const uint32_t w2_p1 = sa(sW2_cur + 512);
    wg_fence();
    mma_rs_n64_c<1, 1>(acc_y0, h_a[0], desc_k128(w2_p0 + 0u));
    mma_rs_n64_c<1, 1>(acc_y1, h_a[0], desc_k128(w2_p1 + 0u));
    mma_rs_n64_c<1, 1>(acc_y0, h_a[1], desc_k128(w2_p0 + 2048u));
    mma_rs_n64_c<1, 1>(acc_y1, h_a[1], desc_k128(w2_p1 + 2048u));
    mma_rs_n64_c<1, 1>(acc_y0, h_a[2], desc_k128(w2_p0 + 4096u));
    mma_rs_n64_c<1, 1>(acc_y1, h_a[2], desc_k128(w2_p1 + 4096u));
    mma_rs_n64_c<1, 1>(acc_y0, h_a[3], desc_k128(w2_p0 + 6144u));
    mma_rs_n64_c<1, 1>(acc_y1, h_a[3], desc_k128(w2_p1 + 6144u));
    wg_commit();
    wg_wait<0>();
    if (hs + 1 < kHSteps) {
      cp_async_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }
  __syncthreads();

#pragma unroll
  for (int q = 0; q < 2; ++q) {
    uint4* sp = (q == 0) ? sX0 : sX1;
    float (&ay)[32] = (q == 0) ? acc_y0 : acc_y1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = q * 64 + j * 8 + 2 * t;
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b2 + col));
      const uint32_t bb = pack2(bv.x, bv.y);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_lo_loc, j)]) + t) =
          add_bf16x2_rn(pack2(ay[j * 4 + 0], ay[j * 4 + 1]), bb);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_hi_loc, j)]) + t) =
          add_bf16x2_rn(pack2(ay[j * 4 + 2], ay[j * 4 + 3]), bb);
    }
  }
  __syncthreads();
  for (int idx = tid; idx < BM * 16; idx += 128) {
    const int r = idx >> 4, c8 = idx & 15;
    const int64_t rg = row_base + r;
    if (rg >= row_end) continue;
    bool live = true;
    if (p.seq_mask != nullptr) {
      uint32_t j_m = 0u;
      const uint32_t i_m = p.fdL.div_u(static_cast<uint32_t>(rg), j_m);
      live = (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
    }
    uint4 ov = make_uint4(0u, 0u, 0u, 0u);
    if (live) {
      ov = (c8 < 8) ? sX0[swz64(r, c8)] : sX1[swz64(r, c8 - 8)];
      const uint4 rv = (c8 < 8) ? sR0[swz64(r, c8)] : sR1[swz64(r, c8 - 8)];
      ov.x = add_bf16x2_rn(rv.x, ov.x); ov.y = add_bf16x2_rn(rv.y, ov.y);
      ov.z = add_bf16x2_rn(rv.z, ov.z); ov.w = add_bf16x2_rn(rv.w, ov.w);
    }
    st_cs_u4(p.z_out + rg * kC + c8 * 8, ov);
  }
#else
  (void)p;
#endif
}

// =============================================================================
// SEAM 3 (sm_90a): Fused PT_bwd -> TA_end B3 gate_bwd (2 CTAs/SM, 128 thr, WGMMA)
//   dZ_ta stays in sDY0/1 (ZERO HBM re-read!), optional seed_out write-once!
//   SMEM: sDY0/1(16K) + sW2(32K) + sW1(32K) + sO/sG(16K) = 96 KiB <= 112.25 KiB
// =============================================================================
struct Seam3Sm90Params {
  const bf* z_ta;
  const bf* dz_out;
  const bf* dz_in_prev;
  const uint32_t* relu_mask_u32;
  const float* pt_ln_scale;
  const bf* pt_w1;
  const bf* pt_w2;
  float pt_eps;
  bf* seed_out;               // [T, 128] module frame nullable (masked dZ_ta for TA_end skip!)
  const bf* o;                // [T, 128] attention frame
  const bf* g;                // [T, 128] attention frame
  const bf* wo;               // [128, 128] BF16
  const float* gb_f32;        // [128] FP32 nullable
  const uint8_t* seq_mask;
  const uint8_t* keep_u8;     // [L, 128] nullable
  const float* kr_ptr;
  bf* dov;                    // [T, 128] attention frame
  bf* dgv;                    // [T, 128] attention frame
  float* delta;               // [L, 4, delta_ld] attention frame
  int64_t T;
  int L, transposed;
  FastDiv fdL;
  int delta_ld;               // 0 -> defaults to L (onchip); (L+3)&~3 for w8!
};

static constexpr int kSeam3Sm90Smem = (64 * 8 * 2 + 2048 + 2048 + 1024) * 16 + 1024;  // 99,328 B (97 KiB)
static_assert(kSeam3Sm90Smem <= kMax2CtaSmem, "SEAM3 sm90a fits 2 CTAs/SM");

template <bool PT_ADD_RES, bool PT_ADD_DZ, bool DROP, bool WRITE_SEED>
__global__ void __launch_bounds__(128, 2)
tc2_wf90_seam3_ptbwd_b3(const Seam3Sm90Params p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int BM = 64;
  constexpr int BH = 64;
  constexpr int kHSteps = kH / BH;
  constexpr int kPanel = BM * 8;

  extern __shared__ uint4 smem_raw[];
  uint4* sDY0 = smem_raw;        // 8 KiB
  uint4* sDY1 = sDY0 + kPanel;   // 8 KiB
  uint4* sW2  = sDY1 + kPanel;   // 32 KiB (2 x 16K W2; reused for O[16K] + G[16K] in B3!)
  uint4* sW1  = sW2 + 2048;      // 32 KiB (2 x 16K W1; reused for Wo[128,128] in B3!)
  // Trailing 16 KiB unused unless expanded — keeps SMEM exact 97 KiB -> 2 CTAs/SM!

  const int tid = threadIdx.x;
  const int warp_in_wg = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_lo_loc = warp_in_wg * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;
  const int lrow = warp_in_wg * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int lcol8 = lane >> 4;

  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int n_rows = (row_base + BM <= p.T) ? BM : static_cast<int>(p.T - row_base);
  const int64_t row_end = row_base + n_rows;
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;
  const unsigned L = static_cast<unsigned>(p.L);

  auto decode_row = [&](int64_t drow, size_t& tk, unsigned& bc, unsigned& ic_a, unsigned& jc_a, bool& live) {
    if (drow < row_end) {
      uint32_t j_m = 0u;
      const uint32_t i_m = p.fdL.div_u(static_cast<uint32_t>(drow), j_m);
      live = (!p.seq_mask) || (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
      tk = p.transposed ? (static_cast<size_t>(j_m) * L + i_m) : static_cast<size_t>(drow);
      bc = p.transposed ? i_m : j_m;
      ic_a = p.transposed ? j_m : i_m;
      jc_a = p.transposed ? i_m : j_m;
    } else {
      live = false; tk = 0u; bc = 0u; ic_a = 0u; jc_a = 0u;
    }
  };
  size_t tk_h[2]; unsigned bc_h[2], ic_h[2], jc_h[2]; bool live_h[2];
  decode_row(row_lo, tk_h[0], bc_h[0], ic_h[0], jc_h[0], live_h[0]);
  decode_row(row_hi, tk_h[1], bc_h[1], ic_h[1], jc_h[1], live_h[1]);

  // --- Phase 1: PT_bwd (exact pair_trans_sm90a_bwd_v2 WGMMA loop, 2-stage sW1/sW2) ---
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.pt_w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.pt_w2);
  for (int idx = tid; idx < BM * 16; idx += 128) {
    const int r = idx >> 4, c8 = idx & 15;
    const int64_t rg = row_base + r;
    bool ok = (r < n_rows);
    if (ok && p.seq_mask != nullptr) {
      uint32_t j_m = 0u;
      const uint32_t i_m = p.fdL.div_u(static_cast<uint32_t>(rg), j_m);
      ok = (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
    }
    uint4* dst = (c8 < 8) ? (sDY0 + swz64(r, c8)) : (sDY1 + swz64(r, c8 - 8));
    cp_async_16b_z(sa(dst), reinterpret_cast<const uint4*>(p.dz_out + (ok ? rg : 0) * kC) + c8, ok);
  }
  for (int idx = tid; idx < 64 * 16; idx += 128) {
    const int h = idx >> 4, c8 = idx & 15;
    uint4* dst = (c8 < 8) ? (sW2 + swz64(h, c8)) : (sW2 + 512 + swz64(h, c8 - 8));
    cp_async_16b(sa(dst), w2_g4 + h * 16 + c8);
  }
  for (int idx = tid; idx < 128 * 8; idx += 128) {
    const int c = idx >> 3, h8 = idx & 7;
    uint4* dst = (c < 64) ? (sW1 + swz64(c, h8)) : (sW1 + 512 + swz64(c - 64, h8));
    cp_async_16b(sa(dst), w1_g4 + c * 64 + h8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  float acc_dxn0[32], acc_dxn1[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) { acc_dxn0[i] = 0.f; acc_dxn1[i] = 0.f; }
  const uint32_t dy0_base = sa(sDY0);
  const uint32_t dy1_base = sa(sDY1);

#pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int stage = hs & 1;
    const int h0 = hs * BH;
    uint4* sW2_cur = sW2 + stage * 1024;
    uint4* sW1_cur = sW1 + stage * 1024;
    if (hs + 1 < kHSteps) {
      uint4* sW2_nxt = sW2 + (stage ^ 1) * 1024;
      uint4* sW1_nxt = sW1 + (stage ^ 1) * 1024;
      const int h_next = (hs + 1) * BH;
      const int h8_base = h_next >> 3;
      for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int h = idx >> 4, c8 = idx & 15;
        uint4* dst = (c8 < 8) ? (sW2_nxt + swz64(h, c8)) : (sW2_nxt + 512 + swz64(h, c8 - 8));
        cp_async_16b(sa(dst), w2_g4 + (h_next + h) * 16 + c8);
      }
      for (int idx = tid; idx < 128 * 8; idx += 128) {
        const int c = idx >> 3, h8 = idx & 7;
        uint4* dst = (c < 64) ? (sW1_nxt + swz64(c, h8)) : (sW1_nxt + 512 + swz64(c - 64, h8));
        cp_async_16b(sa(dst), w1_g4 + c * 64 + h8_base + h8);
      }
      cp_async_commit();
    }

    float acc_dh[32]{};
    const uint32_t w2_p0 = sa(sW2_cur), w2_p1 = sa(sW2_cur + 512);
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(acc_dh, desc_k128(dy0_base + 0u),  desc_k128(w2_p0 + 0u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy0_base + 32u), desc_k128(w2_p0 + 32u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy0_base + 64u), desc_k128(w2_p0 + 64u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy0_base + 96u), desc_k128(w2_p0 + 96u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy1_base + 0u),  desc_k128(w2_p1 + 0u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy1_base + 32u), desc_k128(w2_p1 + 32u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy1_base + 64u), desc_k128(w2_p1 + 64u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy1_base + 96u), desc_k128(w2_p1 + 96u));
    wg_commit();
    wg_wait<0>();

    const int wc = h0 >> 5;
    const uint2 ml2 = live_h[0] ? __ldg(reinterpret_cast<const uint2*>(p.relu_mask_u32 + row_lo * kMaskWords + wc)) : make_uint2(0u, 0u);
    const uint2 mh2 = live_h[1] ? __ldg(reinterpret_cast<const uint2*>(p.relu_mask_u32 + row_hi * kMaskWords + wc)) : make_uint2(0u, 0u);
    uint32_t dh_a[4][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int sh = (j & 3) * 8 + 2 * t;
      const uint32_t ml = (j < 4) ? ml2.x : ml2.y;
      const uint32_t mh = (j < 4) ? mh2.x : mh2.y;
      const uint32_t lo2 = pack2(acc_dh[j * 4 + 0], acc_dh[j * 4 + 1]);
      const uint32_t hi2 = pack2(acc_dh[j * 4 + 2], acc_dh[j * 4 + 3]);
      const uint32_t keep_lo = (((ml >> sh) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh + 1)) & 1u) ? 0xffff0000u : 0u);
      const uint32_t keep_hi = (((mh >> sh) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh + 1)) & 1u) ? 0xffff0000u : 0u);
      const int kt = j >> 1;
      if ((j & 1) == 0) { dh_a[kt][0] = lo2 & keep_lo; dh_a[kt][1] = hi2 & keep_hi; }
      else              { dh_a[kt][2] = lo2 & keep_lo; dh_a[kt][3] = hi2 & keep_hi; }
    }

    const uint32_t w1_p0 = sa(sW1_cur), w1_p1 = sa(sW1_cur + 512);
    wg_fence();
    mma_rs_n64_c<0, 1>(acc_dxn0, dh_a[0], desc_k128(w1_p0 + 0u));
    mma_rs_n64_c<0, 1>(acc_dxn1, dh_a[0], desc_k128(w1_p1 + 0u));
    mma_rs_n64_c<0, 1>(acc_dxn0, dh_a[1], desc_k128(w1_p0 + 32u));
    mma_rs_n64_c<0, 1>(acc_dxn1, dh_a[1], desc_k128(w1_p1 + 32u));
    mma_rs_n64_c<0, 1>(acc_dxn0, dh_a[2], desc_k128(w1_p0 + 64u));
    mma_rs_n64_c<0, 1>(acc_dxn1, dh_a[2], desc_k128(w1_p1 + 64u));
    mma_rs_n64_c<0, 1>(acc_dxn0, dh_a[3], desc_k128(w1_p0 + 96u));
    mma_rs_n64_c<0, 1>(acc_dxn1, dh_a[3], desc_k128(w1_p1 + 96u));
    wg_commit();
    wg_wait<0>();
    if (hs + 1 < kHSteps) {
      cp_async_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
  }
  __syncthreads();

  // Stage dXn -> sDY0/1, then run half-warp LN_bwd -> dZ_ta back into sDY0/1 (AND optional seed_out!)
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    uint4* sp = (q == 0) ? sDY0 : sDY1;
    float (&ad)[32] = (q == 0) ? acc_dxn0 : acc_dxn1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_lo_loc, j)]) + t) = pack2(ad[j * 4 + 0], ad[j * 4 + 1]);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_hi_loc, j)]) + t) = pack2(ad[j * 4 + 2], ad[j * 4 + 3]);
    }
  }
  __syncthreads();

  // Prefetch B3 Wo[128, 128] into sW1 (32 KiB) + O/G into sW2 (32 KiB) while running LN_bwd!
  const uint4* wo_g4 = reinterpret_cast<const uint4*>(p.wo);
  for (int idx = tid; idx < 128 * 16; idx += 128) {
    const int n = idx >> 4, k8 = idx & 15;
    const int nh = n >> 6, kh = k8 >> 3;
    // Store Wo[k=out_col, n=in_row] for MN-major transpose read? Actually load [128, 128] row-major
    // panels (4 x [64, 64]) and use ldsm_x4_t? No, WGMMA supports trans_b=1 (MN-major) ONLY on [K, N]!
    // Wait: load Wo into sW1 as 4 panels [nh, kh] where panel holds Wo[nh*64..+63, kh*64..+63],
    // AND read Wo^T using TRANS_B=1? For WGMMA rs, B[k, n] where k=out_col, n=in_row -> MN-major means
    // contiguous along n (the 2nd dim of Wo[k, n]!). So Wo[k, n] row-major IS ALREADY MN-major for Wo^T!
    // Check: Wo is [128 out, 128 in]. In dA[m, n] = dZ[m, k] @ Wo[k, n], Wo IS [K=128, N=128] row-major!
    // Panel (kh, nh) holds rows [kh*64..+63], cols [nh*64..+63] -> contiguous along N! -> TRANS_B=1!!
    uint4* dst = sW1 + (nh * 2 + kh) * 512 + swz64(n & 63, k8 & 7);
    cp_async_16b(sa(dst), wo_g4 + n * 16 + k8);
  }
  for (int idx = tid; idx < BM * 16; idx += 128) {
    const int r = idx >> 4, c8 = idx & 15;
    size_t tk; unsigned bc, ic_a, jc_a; bool live;
    decode_row(row_base + r, tk, bc, ic_a, jc_a, live);
    uint4* dst_o = sW2 + ((c8 < 8) ? swz64(r, c8) : (512 + swz64(r, c8 - 8)));
    uint4* dst_g = sW2 + 1024 + ((c8 < 8) ? swz64(r, c8) : (512 + swz64(r, c8 - 8)));
    cp_async_16b_z(sa(dst_o), reinterpret_cast<const uint4*>(p.o + tk * kC) + c8, live);
    cp_async_16b_z(sa(dst_g), reinterpret_cast<const uint4*>(p.g + tk * kC) + c8, live);
  }
  cp_async_commit();

  // Half-warp LN_bwd -> dZ_ta written straight back into sDY0/1 (and optional seed_out!)
  {
    const int c8_ln = tid & 15;
    const int r0_ln = tid >> 4;
    const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(p.pt_ln_scale) + c8_ln * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(p.pt_ln_scale) + c8_ln * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    for (int rr = r0_ln; rr < BM; rr += 8) {
      const int64_t rg = row_base + rr;
      if (rg >= row_end) continue;
      bool live = true;
      if (p.seq_mask != nullptr) {
        uint32_t j_m = 0u;
        const uint32_t i_m = p.fdL.div_u(static_cast<uint32_t>(rg), j_m);
        live = (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
      }
      uint4 out4 = make_uint4(0u, 0u, 0u, 0u);
      if (live) {
        const uint4 xv = *reinterpret_cast<const uint4*>(p.z_ta + rg * kC + c8_ln * 8);
        const uint4 dv = (c8_ln < 8) ? sDY0[swz64(rr, c8_ln)] : sDY1[swz64(rr, c8_ln - 8)];
        const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
        float xf[8], gs[8], sum = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
          sum += xf[e];
          gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e];
        }
        sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
        sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
        const float mean = sum * kInvC;
        float var = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { xf[e] -= mean; var = fmaf(xf[e], xf[e], var); }
        var += __shfl_xor_sync(hw_mask, var, 1); var += __shfl_xor_sync(hw_mask, var, 2);
        var += __shfl_xor_sync(hw_mask, var, 4); var += __shfl_xor_sync(hw_mask, var, 8);
        const float rstd = rsqrtf(var * kInvC + p.pt_eps);
        float c1 = 0.f, c2 = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float xh = xf[e] * rstd; xf[e] = xh; c1 += gs[e]; c2 = fmaf(gs[e], xh, c2); }
        c1 += __shfl_xor_sync(hw_mask, c1, 1); c1 += __shfl_xor_sync(hw_mask, c1, 2);
        c1 += __shfl_xor_sync(hw_mask, c1, 4); c1 += __shfl_xor_sync(hw_mask, c1, 8);
        c2 += __shfl_xor_sync(hw_mask, c2, 1); c2 += __shfl_xor_sync(hw_mask, c2, 2);
        c2 += __shfl_xor_sync(hw_mask, c2, 4); c2 += __shfl_xor_sync(hw_mask, c2, 8);
        c1 *= kInvC; c2 *= kInvC;
        out4.x = pack2(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
        out4.y = pack2(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
        out4.z = pack2(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
        out4.w = pack2(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
        if constexpr (PT_ADD_RES) {
          const uint4 rv = *reinterpret_cast<const uint4*>(p.dz_out + rg * kC + c8_ln * 8);
          out4.x = add_bf16x2_rn(rv.x, out4.x); out4.y = add_bf16x2_rn(rv.y, out4.y);
          out4.z = add_bf16x2_rn(rv.z, out4.z); out4.w = add_bf16x2_rn(rv.w, out4.w);
        }
        if constexpr (PT_ADD_DZ) {
          const uint4 pv = *reinterpret_cast<const uint4*>(p.dz_in_prev + rg * kC + c8_ln * 8);
          out4.x = add_bf16x2_rn(pv.x, out4.x); out4.y = add_bf16x2_rn(pv.y, out4.y);
          out4.z = add_bf16x2_rn(pv.z, out4.z); out4.w = add_bf16x2_rn(pv.w, out4.w);
        }
      }
      if (c8_ln < 8) sDY0[swz64(rr, c8_ln)] = out4;
      else           sDY1[swz64(rr, c8_ln - 8)] = out4;
      if constexpr (WRITE_SEED) {
        st_cs_u4(p.seed_out + rg * kC + c8_ln * 8, out4);
      }
    }
  }
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  // --- Phase 2: TA_end gate_bwd (dA = drop(dZ_ta) @ Wo^T, ZERO HBM read of dZ_ta!) ---
  const float inv_kr = (DROP && p.kr_ptr != nullptr) ? __fdiv_rn(1.f, __ldg(p.kr_ptr)) : 1.f;
  uint32_t ya[8][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const uint32_t s_y = sa((kb < 4) ? sDY0 : sDY1) + static_cast<uint32_t>(swz64(lrow, 2 * (kb & 3) + lcol8)) * 16u;
    ldsm_x4(s_y, ya[kb]);
    if constexpr (DROP) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int hf = e & 1;
        if (!live_h[hf]) { ya[kb][e] = 0u; continue; }
        const int col = 16 * kb + 8 * (e >> 1) + 2 * t;
        const uint16_t k2 = load_keep_u8x2(p.keep_u8 + static_cast<size_t>(bc_h[hf]) * kC + col);
        const float2 yv = bf2f(ya[kb][e]);
        ya[kb][e] = pack2(apply_drop_f32(yv.x, static_cast<uint8_t>(k2 & 0xffu), inv_kr),
                          apply_drop_f32(yv.y, static_cast<uint8_t>(k2 >> 8), inv_kr));
      }
    }
  }
  // Wo[n_in, k_out] is stored in sW1 as panel(nh=n>>6, kh=k>>6) = (nh*2 + kh)*512 uint4 (8192 B each).
  // In dA[m, k_out] = sum_n dZ[m, n] * Wo[n, k_out], n is K (TRANS_B=1, MN-major, k_off=(kb&3)*2048 B),
  // so du0 (k_panel=0) reads (nh=kh, kh_col=0) = kh*16384 B and du1 (k_panel=1) reads kh*16384 + 8192 B.
  const uint32_t swo = sa(sW1);
  float du0[32]{}, du1[32]{};
  wg_fence();
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const int kh = kb >> 2;
    const uint32_t k_off = static_cast<uint32_t>(kb & 3) * 2048u;
    mma_rs_n64<1>(du0, ya[kb], desc_k128(swo + kh * 16384u + k_off), kb ? 1u : 0u);
    mma_rs_n64<1>(du1, ya[kb], desc_k128(swo + kh * 16384u + 8192u + k_off), kb ? 1u : 0u);
  }
  wg_commit();
  wg_wait<0>();
  fence_regs(du0); fence_regs(du1);

  float dl[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int nh = 0; nh < 2; ++nh) {
    float (&du)[32] = (nh == 0) ? du0 : du1;
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      const int kb = nh * 4 + kq;
      const uint32_t s_o = sa(sW2 + nh * 512) + static_cast<uint32_t>(swz64(lrow, 2 * kq + lcol8)) * 16u;
      const uint32_t s_g = sa(sW2 + 1024 + nh * 512) + static_cast<uint32_t>(swz64(lrow, 2 * kq + lcol8)) * 16u;
      uint32_t oo[4], gg[4], da[4], dg[4];
      ldsm_x4(s_o, oo);
      ldsm_x4(s_g, gg);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kq + (e >> 1);
        const int hf = e & 1;
        if (!live_h[hf]) { da[e] = 0u; dg[e] = 0u; continue; }
        float2 gv = bf2f(gg[e]);
        const float2 ov = bf2f(oo[e]);
        if (p.gb_f32 != nullptr) {
          const float2 gb = __ldg(reinterpret_cast<const float2*>(p.gb_f32 + 16 * kb + 8 * (e >> 1) + 2 * t));
          gv.x += gb.x; gv.y += gb.y;
        }
        gate_silu_bwd_bf16x2(gv, ov, du[4 * i + 2 * hf], du[4 * i + 2 * hf + 1], da[e], dg[e]);
        const float2 dr_ = bf2f(da[e]);
        const int h = (nh * 2) + (i >> 2);
        dl[hf][h] = fmaf(dr_.x, ov.x, fmaf(dr_.y, ov.y, dl[hf][h]));
      }
      stsm_x4(sa((kb < 4) ? sDY0 : sDY1) + static_cast<uint32_t>(swz64(lrow, 2 * kq + lcol8)) * 16u,
              da[0], da[1], da[2], da[3]);
      stsm_x4(s_g, dg[0], dg[1], dg[2], dg[3]);
    }
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf)
#pragma unroll
    for (int h = 0; h < kNH; ++h) dl[hf][h] = quad_sum(dl[hf][h]);
  if (t == 0 && p.delta != nullptr) {
    const int dld = (p.delta_ld > 0) ? p.delta_ld : p.L;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if ((hf ? row_hi : row_lo) < row_end) {
#pragma unroll
        for (int h = 0; h < kNH; ++h)
          p.delta[(static_cast<long>(ic_h[hf]) * kNH + h) * dld + jc_h[hf]] = dl[hf][h];
      }
    }
  }
  __syncthreads();
  for (int idx = tid; idx < BM * 16; idx += 128) {
    const int r = idx >> 4, c8 = idx & 15;
    size_t tk; unsigned bc, ic_a, jc_a; bool live;
    decode_row(row_base + r, tk, bc, ic_a, jc_a, live);
    if ((row_base + r) >= row_end) continue;
    const uint4 dov_v = (c8 < 8) ? sDY0[swz64(r, c8)] : sDY1[swz64(r, c8 - 8)];
    const uint4 dgv_v = sW2[1024 + ((c8 < 8) ? swz64(r, c8) : (512 + swz64(r, c8 - 8)))];
    st_cs_u4(p.dov + tk * kC + c8 * 8, live ? dov_v : make_uint4(0u, 0u, 0u, 0u));
    st_cs_u4(p.dgv + tk * kC + c8 * 8, live ? dgv_v : make_uint4(0u, 0u, 0u, 0u));
  }
#else
  (void)p;
#endif
}

// =============================================================================
// SEAM 1 v2 (sm_90a): ALL-WEIGHTS-PINNED (Wo 32K + Wg 32K + W1 128K = 192 KiB!)
//   1 CTA/SM, 256 thr, 224 KiB <= 227 KiB! Loads Wo, Wg, W1 ONCE per persistent CTA
//   (kills 100% of per-tile W1 L2 reloads!). Reads Z_0 straight into regs (fz[8][4])!
// =============================================================================
namespace s1_pin90 {
constexpr int BT = 64, NTHR = 256, NBLK = 8;
constexpr int SMEM_WO  = kC * kC * 2;          // 32,768
constexpr int SMEM_WG  = kC * kC * 2;          // 32,768
constexpr int SMEM_W1  = kH * kC * 2;          // 131,072 (ALL 8 blocks pinned!)
constexpr int SMEM_TRI = kC * BT * 2;          // 16,384
constexpr int SMEM_STG = 2 * 4096;             //  8,192
constexpr int SMEM_GB  = 6 * kC * 4;           //  3,072
constexpr int SMEM = 1024 + SMEM_WO + SMEM_WG + SMEM_W1 + SMEM_TRI + SMEM_STG + SMEM_GB + 256;
static_assert(SMEM <= 232448, "SEAM1 pinned sm90a fits 227 KiB");
}  // namespace s1_pin90

template <bool ADD_RES, bool HAS_DROP>
__global__ void __launch_bounds__(s1_pin90::NTHR, 1)
tc2_wf90_seam1_k3_k1_pin(
    int L, int Ls, int T, long Ts, int nchunks,
    float eps_in_out, float eps_out_out, float eps_in_next, FastDiv fdL,
    const __grid_constant__ CUtensorMap tm_wo,
    const __grid_constant__ CUtensorMap tm_wg,
    const __grid_constant__ CUtensorMap tm_w1,
    const bf* __restrict__ tri,
    const bf* __restrict__ z_ptr,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi_o, const float* __restrict__ bi_o,
    const float* __restrict__ go_o, const float* __restrict__ bo_ln_o,
    const float* __restrict__ bo_bias_o, const float* __restrict__ bgo_bias_o,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    const float* __restrict__ gi_n, const float* __restrict__ bi_n,
    const float* __restrict__ bg_bias_n, const float* __restrict__ bp_bias_n,
    bf* __restrict__ planes_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  using namespace s1_pin90;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sWo  = sa(smb);
  const uint32_t sWg  = sWo + SMEM_WO;
  const uint32_t sW1  = sWg + SMEM_WG;
  const uint32_t sTri = sW1 + SMEM_W1;
  const uint32_t sStg = sTri + SMEM_TRI;
  const uint32_t sGB  = sStg + SMEM_STG;
  const uint32_t bar0 = sGB + SMEM_GB;

  float* sGiO = reinterpret_cast<float*>(smb + (sGB - sWo));
  float* sBiO = sGiO + kC;
  float* sGoO = sBiO + kC;
  float* sBoO = sGoO + kC;
  float* sGiN = sBoO + kC;
  float* sBiN = sGiN + kC;
  const uint32_t bar_w = bar0;

  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int i = tid; i < kC; i += NTHR) {
    sGiO[i] = gi_o[i]; sBiO[i] = bi_o[i];
    sGoO[i] = go_o[i]; sBoO[i] = bo_ln_o[i];
    sGiN[i] = gi_n[i]; sBiN[i] = bi_n[i];
  }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sWo));
    bar_init(bars + 0, 1);
    bar_init_fence();
  }
  __syncthreads();

  // wg=0 loads ALL 192 KiB of weights ONCE via TMA, then participates in tri copy? No, exits cleanly!
  // Wait: actually use ALL 256 threads? Even simpler: wg=0 issues TMA + exits to give wg=1 224 regs!
  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&tm_wo); prefetch_map(&tm_wg); prefetch_map(&tm_w1);
      expect_tx(bar_w, SMEM_WO + SMEM_WG + SMEM_W1);
      for (int kh = 0; kh < 2; ++kh) {
        load_2d(&tm_wo, sWo + kh * (kC * 128), bar_w, kh * 64, 0);
        load_2d(&tm_wg, sWg + kh * (kC * 128), bar_w, kh * 64, 0);
      }
      for (int b = 0; b < NBLK; ++b) {
        const uint32_t dw = sW1 + static_cast<uint32_t>(b) * 16384u;
        load_2d(&tm_w1, dw, bar_w, 0, 64 * b);
        load_2d(&tm_w1, dw + 64 * 128, bar_w, 64, 64 * b);
      }
    }
    return;
  }

  reg_alloc<240>();
  const int wiw = warp, g8 = lane >> 2, t4 = lane & 3;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  const int mat = fm.tile_q, r8 = fm.row_in_8, tokc = fm.col_bf16;
  const StmStageMap32x64 smap = StmStageMap32x64::init(wiw, lane);
  const float inv_kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  uint8_t* tri_sm = smb + (sTri - sWo);

  wait_bar(bar_w, 0);
  for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
    const int t0 = tile * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = tok_live_safe_fd(mask_u8, rowA, T, fdL);
    const bool okB = tok_live_safe_fd(mask_u8, rowB, T, fdL);
    uint32_t jAu = 0u, jBu = 0u;
    if constexpr (HAS_DROP) {
      fdL.div_u(static_cast<uint32_t>(rowA), jAu);
      fdL.div_u(static_cast<uint32_t>(rowB), jBu);
    }

    // Load tri[128, 64] -> sTri via cp.async? Normal __ldg store (fast, already fits SMEM!)
    for (int i = tid - 128; i < 128 * (BT / 8); i += 128) {
      const int ch = i >> 3, g = i & 7;
      const long tp = tok_to_pad_fd(t0 + g * 8, L, Ls, fdL);
      *reinterpret_cast<uint4*>(tri_sm + swz128(ch, g * 16)) =
          __ldg(reinterpret_cast<const uint4*>(tri + static_cast<long>(ch) * Ts + tp));
    }
    // Load Z_0 directly into fz[8][4] registers (zero sZ SMEM!)
    uint32_t fz[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int c0 = 16 * kb + 2 * t4;
      const uint32_t zA0 = okA ? __ldg(reinterpret_cast<const uint32_t*>(z_ptr + static_cast<long>(rowA) * kC + c0)) : 0u;
      const uint32_t zB0 = okB ? __ldg(reinterpret_cast<const uint32_t*>(z_ptr + static_cast<long>(rowB) * kC + c0)) : 0u;
      const uint32_t zA1 = okA ? __ldg(reinterpret_cast<const uint32_t*>(z_ptr + static_cast<long>(rowA) * kC + c0 + 8)) : 0u;
      const uint32_t zB1 = okB ? __ldg(reinterpret_cast<const uint32_t*>(z_ptr + static_cast<long>(rowB) * kC + c0 + 8)) : 0u;
      fz[kb][0] = zA0; fz[kb][1] = zB0; fz[kb][2] = zA1; fz[kb][3] = zB1;
    }
    named_sync(1, 128);

    uint32_t fx[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int krow = 16 * kb + (r8 | ((mat & 2) << 2));
      ldsm_x4_t(sTri + swz128(krow, tokc * 2), fx[kb]);
    }
    float mu_o[2], rs_o[2], mu_i[2], rs_i[2];
    ln_frag_128(fx, sGoO, sBoO, lane, eps_out_out, mu_o, rs_o);
    ln_frag_128(fz, sGiO, sBiO, lane, eps_in_out, mu_i, rs_i);

    uint32_t fa[8][4];
    for (int nh = 0; nh < 2; ++nh) {
      const uint32_t w_nh = nh * (64 * 128);
      float accP[32]{}, accG[32]{};
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(accP, fx[kb], desc_k128(sWo + w_nh + (kb >> 2) * (kC * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(accG, fz[kb], desc_k128(sWg + w_nh + (kb >> 2) * (kC * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(accP);
      fence_regs(accG);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = 64 * nh + 8 * i + 2 * t4;
        const float2 bov = bo_bias_o ? __ldg(reinterpret_cast<const float2*>(bo_bias_o + col)) : make_float2(0.f, 0.f);
        const float2 bgv = bgo_bias_o ? __ldg(reinterpret_cast<const float2*>(bgo_bias_o + col)) : make_float2(0.f, 0.f);
        const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jAu * kC + col) : 0u;
        const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jBu * kC + col) : 0u;
        uint32_t pk_hf[2];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? okB : okA)) { pk_hf[hf] = 0u; continue; }
          float o0 = bf16_rn(bf16_rn(accP[4 * i + 2 * hf] + bov.x) * sigmoid_t(bf16_rn(accG[4 * i + 2 * hf] + bgv.x)));
          float o1 = bf16_rn(bf16_rn(accP[4 * i + 2 * hf + 1] + bov.y) * sigmoid_t(bf16_rn(accG[4 * i + 2 * hf + 1] + bgv.y)));
          if constexpr (HAS_DROP) {
            const uint16_t k2 = hf ? k2B : k2A;
            o0 = apply_drop_f32(o0, static_cast<uint8_t>(k2 & 0xffu), inv_kr);
            o1 = apply_drop_f32(o1, static_cast<uint8_t>(k2 >> 8), inv_kr);
          }
          if constexpr (ADD_RES) {
            const int rrow = hf ? rowB : rowA;
            const float2 zv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(z_ptr + static_cast<long>(rrow) * kC + col)));
            o0 += zv.x; o1 += zv.y;
          }
          pk_hf[hf] = pack2(o0, o1);
        }
        fa[nh * 4 + (i >> 1)][(i & 1) * 2 + 0] = pk_hf[0];
        fa[nh * 4 + (i >> 1)][(i & 1) * 2 + 1] = pk_hf[1];
      }
    }

    float mu_n[2], rs_n[2];
    ln_frag_128(fa, sGiN, sBiN, lane, eps_in_next, mu_n, rs_n);

    const int tok_st = t0 + (smap.rd_seg << 3);
    const bool valid_st = (tok_st < T);
    const long t_st_pad = valid_st ? tok_to_pad_fd(tok_st, L, Ls, fdL) : 0;
    // ZERO TMA wait per block! ALL 8 W1 blocks are already PINNED in sW1!
    for (int b = 0; b < NBLK; ++b) {
      const uint32_t wbase = sW1 + static_cast<uint32_t>(b) * 16384u;
      float acc[32]{};
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(acc, fa[kb], desc_k128(wbase + (kb >> 2) * (64 * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      uint32_t staged[4][2];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int ch = StmStageMap32x64::gated_chan(b, q, t4);
        const float2 gv = bg_bias_n ? __ldg(reinterpret_cast<const float2*>(bg_bias_n + ch)) : make_float2(0.f, 0.f);
        const float2 pv = bp_bias_n ? __ldg(reinterpret_cast<const float2*>(bp_bias_n + ch)) : make_float2(0.f, 0.f);
        staged[q][0] = pack2(okA ? (sigmoid_t(bf16_rn(acc[4 * q + 0] + gv.x)) * bf16_rn(acc[4 * (q + 4) + 0] + pv.x)) : 0.f,
                             okA ? (sigmoid_t(bf16_rn(acc[4 * q + 1] + gv.y)) * bf16_rn(acc[4 * (q + 4) + 1] + pv.y)) : 0.f);
        staged[q][1] = pack2(okB ? (sigmoid_t(bf16_rn(acc[4 * q + 2] + gv.x)) * bf16_rn(acc[4 * (q + 4) + 2] + pv.x)) : 0.f,
                             okB ? (sigmoid_t(bf16_rn(acc[4 * q + 3] + gv.y)) * bf16_rn(acc[4 * (q + 4) + 3] + pv.y)) : 0.f);
      }
      const uint32_t slot_u = StmStageMap32x64::slot_ring2_u32(sStg, b);
      const uint8_t* slot_p = smb + (slot_u - sWo);
      smap.emit_block(slot_u, staged);
      named_sync(1, 128);
      if (valid_st) {
        const int c0 = (b << 5) + smap.rd_chan0;
        *reinterpret_cast<uint4*>(planes_out + static_cast<long>(c0) * Ts + t_st_pad) = smap.fetch_lo(slot_p);
        *reinterpret_cast<uint4*>(planes_out + static_cast<long>(c0 + 4) * Ts + t_st_pad) = smap.fetch_hi(slot_p);
      }
    }
    named_sync(1, 128);
  }
#else
  (void)L; (void)Ls; (void)T; (void)Ts; (void)nchunks;
  (void)eps_in_out; (void)eps_out_out; (void)eps_in_next; (void)fdL;
  (void)tm_wo; (void)tm_wg; (void)tm_w1;
  (void)tri; (void)z_ptr; (void)mask_u8;
  (void)gi_o; (void)bi_o; (void)go_o; (void)bo_ln_o; (void)bo_bias_o; (void)bgo_bias_o;
  (void)keep_u8; (void)kr_ptr; (void)gi_n; (void)bi_n; (void)bg_bias_n; (void)bp_bias_n;
  (void)planes_out;
#endif
}

// =============================================================================
// SEAM 2 v2 (sm_90a): BM=128, BH=64, 256 thr (2 WGs sharing sW1/sW2/Wo!)
//   132,096 B <= 227 KiB -> HALF the W1/W2/Wo L2 traffic, 256 regs/thr (0 B spills!)
// =============================================================================
static constexpr int kSeam2Bm128Sm90Smem = (128 * 8 * 4 + 2048 + 2048) * 16 + 1024;  // 132,096 B
static_assert(kSeam2Bm128Sm90Smem <= 232448, "SEAM2 BM128 sm90a fits 227 KiB");

template <bool DROP, bool SAVE_MASK, bool WRITE_STATS, bool WRITE_Z_TA>
__global__ void __launch_bounds__(256, 1)
tc2_wf90_seam2_f3_pt_bm128(const Seam2Sm90Params p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int BM = 128;
  constexpr int BH = 64;
  constexpr int kHSteps = kH / BH;
  constexpr int kPanel = 64 * 8;  // 512 uint4 per 64-row panel

  extern __shared__ uint4 smem_raw[];
  uint4* sX0_all = smem_raw;                // 16 KiB (wg=0: 0..511, wg=1: 512..1023)
  uint4* sX1_all = sX0_all + 2 * kPanel;    // 16 KiB
  uint4* sR0_all = sX1_all + 2 * kPanel;    // 16 KiB
  uint4* sR1_all = sR0_all + 2 * kPanel;    // 16 KiB
  uint4* sW1     = sR1_all + 2 * kPanel;    // 32 KiB (shared by both WGs; Wo in F3!)
  uint4* sW2     = sW1 + 2048;              // 32 KiB (shared by both WGs!)

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int warp_in_wg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_lo_loc = warp_in_wg * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;
  const int lrow = warp_in_wg * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int lcol8 = lane >> 4;

  uint4* sX0 = sX0_all + wg * kPanel;
  uint4* sX1 = sX1_all + wg * kPanel;
  uint4* sR0 = sR0_all + wg * kPanel;
  uint4* sR1 = sR1_all + wg * kPanel;

  const int64_t row_base_cta = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t row_base = row_base_cta + wg * 64;
  const int n_rows_cta = (row_base_cta + BM <= p.T) ? BM : static_cast<int>(p.T - row_base_cta);
  const int64_t row_end = row_base_cta + n_rows_cta;
  const unsigned L = static_cast<unsigned>(p.L);

  auto decode_row = [&](int64_t drow, size_t& tk, unsigned& bc, bool& live) {
    if (drow < row_end) {
      uint32_t j_m = 0u;
      const uint32_t i_m = p.fdL.div_u(static_cast<uint32_t>(drow), j_m);
      live = (!p.seq_mask) || (__ldg(p.seq_mask + i_m) != 0 && __ldg(p.seq_mask + j_m) != 0);
      tk = p.transposed ? (static_cast<size_t>(j_m) * L + i_m) : static_cast<size_t>(drow);
      bc = p.transposed ? i_m : j_m;
    } else {
      live = false; tk = 0u; bc = 0u;
    }
  };

  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4, c8 = idx & 15;
    size_t tk; unsigned bc; bool live;
    decode_row(row_base_cta + r, tk, bc, live);
    const int wgi = r >> 6, rr = r & 63;
    uint4* dst_o = (c8 < 8) ? (sX0_all + wgi * kPanel + swz64(rr, c8)) : (sX1_all + wgi * kPanel + swz64(rr, c8 - 8));
    uint4* dst_g = (c8 < 8) ? (sR0_all + wgi * kPanel + swz64(rr, c8)) : (sR1_all + wgi * kPanel + swz64(rr, c8 - 8));
    cp_async_16b_z(sa(dst_o), reinterpret_cast<const uint4*>(p.o + tk * kC) + c8, live);
    cp_async_16b_z(sa(dst_g), reinterpret_cast<const uint4*>(p.g + tk * kC) + c8, live);
  }
  const uint4* wo_g4 = reinterpret_cast<const uint4*>(p.wo);
  for (int idx = tid; idx < 128 * 16; idx += 256) {
    const int n = idx >> 4, k8 = idx & 15;
    uint4* dst = sW1 + ((n >> 6) * 2 + (k8 >> 3)) * 512 + swz64(n & 63, k8 & 7);
    cp_async_16b(sa(dst), wo_g4 + n * 16 + k8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  size_t tk_h[2]; unsigned bc_h[2]; bool live_h[2];
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;
  decode_row(row_lo, tk_h[0], bc_h[0], live_h[0]);
  decode_row(row_hi, tk_h[1], bc_h[1], live_h[1]);

  uint32_t ua[8][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const uint32_t s_o = sa((kb < 4) ? sX0 : sX1) + static_cast<uint32_t>(swz64(lrow, 2 * (kb & 3) + lcol8)) * 16u;
    const uint32_t s_g = sa((kb < 4) ? sR0 : sR1) + static_cast<uint32_t>(swz64(lrow, 2 * (kb & 3) + lcol8)) * 16u;
    uint32_t oo[4], gg[4];
    ldsm_x4(s_o, oo); ldsm_x4(s_g, gg);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float2 gv = bf2f(gg[e]); const float2 ov = bf2f(oo[e]);
      if (p.gb_f32 != nullptr) {
        const float2 gb = __ldg(reinterpret_cast<const float2*>(p.gb_f32 + 16 * kb + 8 * (e >> 1) + 2 * t));
        gv.x += gb.x; gv.y += gb.y;
      }
      ua[kb][e] = pack2(sigmoid_t(gv.x) * ov.x, sigmoid_t(gv.y) * ov.y);
    }
  }
  const uint32_t swo = sa(sW1);
  float acc_z0[32]{}, acc_z1[32]{};
  wg_fence();
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const int kh = kb >> 2;
    const uint32_t sub = static_cast<uint32_t>(kb & 3) * 32u;
    mma_rs_n64<0>(acc_z0, ua[kb], desc_k128(swo + kh * 8192u + sub), kb ? 1u : 0u);
    mma_rs_n64<0>(acc_z1, ua[kb], desc_k128(swo + (2 + kh) * 8192u + sub), kb ? 1u : 0u);
  }
  wg_commit();
  wg_wait<0>();
  fence_regs(acc_z0); fence_regs(acc_z1);

  const float inv_kr = (DROP && p.kr_ptr != nullptr) ? __fdiv_rn(1.f, __ldg(p.kr_ptr)) : 1.f;
  uint32_t z_raw[8][4];
#pragma unroll
  for (int nh = 0; nh < 2; ++nh) {
    float (&az)[32] = (nh == 0) ? acc_z0 : acc_z1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = nh * 64 + 8 * i + 2 * t;
      const float2 bov = p.bo_f32 ? __ldg(reinterpret_cast<const float2*>(p.bo_f32 + col)) : make_float2(0.f, 0.f);
      const uint16_t k2_0 = (DROP && live_h[0]) ? load_keep_u8x2(p.keep_u8 + static_cast<size_t>(bc_h[0]) * kC + col) : 0u;
      const uint16_t k2_1 = (DROP && live_h[1]) ? load_keep_u8x2(p.keep_u8 + static_cast<size_t>(bc_h[1]) * kC + col) : 0u;
      uint32_t pk[2];
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        if (!live_h[hf]) { pk[hf] = 0u; continue; }
        float a0 = az[4 * i + 2 * hf + 0] + bov.x, a1 = az[4 * i + 2 * hf + 1] + bov.y;
        if constexpr (DROP) {
          const uint16_t k2 = hf ? k2_1 : k2_0;
          a0 = apply_drop_f32(bf16_rn(a0), static_cast<uint8_t>(k2 & 0xffu), inv_kr);
          a1 = apply_drop_f32(bf16_rn(a1), static_cast<uint8_t>(k2 >> 8), inv_kr);
        } else if (p.res != nullptr) { a0 = bf16_rn(a0); a1 = bf16_rn(a1); }
        if (p.res != nullptr) {
          const int64_t dr = hf ? row_hi : row_lo;
          const float2 rv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(p.res + dr * kC + col)));
          a0 += rv.x; a1 += rv.y;
        }
        pk[hf] = pack2(a0, a1);
      }
      z_raw[nh * 4 + (i >> 1)][(i & 1) * 2 + 0] = pk[0];
      z_raw[nh * 4 + (i >> 1)][(i & 1) * 2 + 1] = pk[1];
    }
  }

  __syncthreads();
#pragma unroll
  for (int kb = 0; kb < 8; ++kb)
    stsm_x4(sa((kb < 4) ? sR0 : sR1) + static_cast<uint32_t>(swz64(lrow, 2 * (kb & 3) + lcol8)) * 16u,
            z_raw[kb][0], z_raw[kb][1], z_raw[kb][2], z_raw[kb][3]);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.w2);
  for (int idx = tid; idx < 128 * 8; idx += 256)
    cp_async_16b(sa(sW1 + swz64(idx >> 3, idx & 7)), w1_g4 + (idx >> 3) * 64 + (idx & 7));
  for (int idx = tid; idx < 64 * 16; idx += 256) {
    const int k = idx >> 4, n8 = idx & 15;
    cp_async_16b(sa((n8 < 8) ? (sW2 + swz64(k, n8)) : (sW2 + 512 + swz64(k, n8 - 8))), w2_g4 + k * 16 + n8);
  }
  cp_async_commit();

  float s_lo = 0.f, s_hi = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 a0 = bf2f(z_raw[kb][0]), a1 = bf2f(z_raw[kb][2]);
    const float2 b0 = bf2f(z_raw[kb][1]), b1 = bf2f(z_raw[kb][3]);
    s_lo += (a0.x + a0.y) + (a1.x + a1.y); s_hi += (b0.x + b0.y) + (b1.x + b1.y);
  }
  const float qs_lo = quad_sum(s_lo), qs_hi = quad_sum(s_hi);
  const float mean_lo = live_h[0] ? (qs_lo * kInvC) : 0.f;
  const float mean_hi = live_h[1] ? (qs_hi * kInvC) : 0.f;
  float v_lo = 0.f, v_hi = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 a0 = bf2f(z_raw[kb][0]), a1 = bf2f(z_raw[kb][2]);
    const float2 b0 = bf2f(z_raw[kb][1]), b1 = bf2f(z_raw[kb][3]);
    v_lo += (a0.x - mean_lo)*(a0.x - mean_lo) + (a0.y - mean_lo)*(a0.y - mean_lo) + (a1.x - mean_lo)*(a1.x - mean_lo) + (a1.y - mean_lo)*(a1.y - mean_lo);
    v_hi += (b0.x - mean_hi)*(b0.x - mean_hi) + (b0.y - mean_hi)*(b0.y - mean_hi) + (b1.x - mean_hi)*(b1.x - mean_hi) + (b1.y - mean_hi)*(b1.y - mean_hi);
  }
  const float qv_lo = quad_sum(v_lo), qv_hi = quad_sum(v_hi);
  const float rstd_lo = live_h[0] ? rsqrtf(qv_lo * kInvC + p.eps) : 0.f;
  const float rstd_hi = live_h[1] ? rsqrtf(qv_hi * kInvC + p.eps) : 0.f;
  if constexpr (WRITE_STATS) {
    if (t == 0 && p.tape_ln_stats_out != nullptr) {
      if (row_lo < row_end) *reinterpret_cast<float2*>(p.tape_ln_stats_out + row_lo * 2) = live_h[0] ? make_float2(mean_lo, rstd_lo) : make_float2(0.f, 0.f);
      if (row_hi < row_end) *reinterpret_cast<float2*>(p.tape_ln_stats_out + row_hi * 2) = live_h[1] ? make_float2(mean_hi, rstd_hi) : make_float2(0.f, 0.f);
    }
  }
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const int k0 = 16 * kb + 2 * t;
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.ln_scale + k0));
    const float2 c0 = __ldg(reinterpret_cast<const float2*>(p.ln_offset + k0));
    const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.ln_scale + k0 + 8));
    const float2 c1 = __ldg(reinterpret_cast<const float2*>(p.ln_offset + k0 + 8));
    const float2 a0 = bf2f(z_raw[kb][0]), b0 = bf2f(z_raw[kb][1]);
    const float2 a1 = bf2f(z_raw[kb][2]), b1 = bf2f(z_raw[kb][3]);
    z_raw[kb][0] = pack2(live_h[0] ? fmaf((a0.x - mean_lo)*rstd_lo, g0.x, c0.x) : 0.f, live_h[0] ? fmaf((a0.y - mean_lo)*rstd_lo, g0.y, c0.y) : 0.f);
    z_raw[kb][1] = pack2(live_h[1] ? fmaf((b0.x - mean_hi)*rstd_hi, g0.x, c0.x) : 0.f, live_h[1] ? fmaf((b0.y - mean_hi)*rstd_hi, g0.y, c0.y) : 0.f);
    z_raw[kb][2] = pack2(live_h[0] ? fmaf((a1.x - mean_lo)*rstd_lo, g1.x, c1.x) : 0.f, live_h[0] ? fmaf((a1.y - mean_lo)*rstd_lo, g1.y, c1.y) : 0.f);
    z_raw[kb][3] = pack2(live_h[1] ? fmaf((b1.x - mean_hi)*rstd_hi, g1.x, c1.x) : 0.f, live_h[1] ? fmaf((b1.y - mean_hi)*rstd_hi, g1.y, c1.y) : 0.f);
    stsm_x4(sa((kb < 4) ? sX0 : sX1) + static_cast<uint32_t>(swz64(lrow, 2 * (kb & 3) + lcol8)) * 16u,
            z_raw[kb][0], z_raw[kb][1], z_raw[kb][2], z_raw[kb][3]);
  }
  if constexpr (WRITE_Z_TA) {
    __syncthreads();
    for (int idx = tid; idx < BM * 16; idx += 256) {
      const int r = idx >> 4, c8 = idx & 15;
      const int64_t rg = row_base_cta + r;
      if (rg < row_end) {
        const int wgi = r >> 6, rr = r & 63;
        st_cs_u4(p.z_ta_out + rg * kC + c8 * 8,
                 (c8 < 8) ? sR0_all[wgi * kPanel + swz64(rr, c8)] : sR1_all[wgi * kPanel + swz64(rr, c8 - 8)]);
      }
    }
  }
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  float acc_y0[32], acc_y1[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) { acc_y0[i] = 0.f; acc_y1[i] = 0.f; }
  const uint32_t x0_base = sa(sX0), x1_base = sa(sX1);

#pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int stage = hs & 1, h0 = hs * BH;
    uint4* sW1_cur = sW1 + stage * 1024;
    uint4* sW2_cur = sW2 + stage * 1024;
    if (hs + 1 < kHSteps) {
      uint4* sW1_nxt = sW1 + (stage ^ 1) * 1024;
      uint4* sW2_nxt = sW2 + (stage ^ 1) * 1024;
      const int h_next = (hs + 1) * BH, n8_base = h_next >> 3;
      for (int idx = tid; idx < 128 * 8; idx += 256)
        cp_async_16b(sa(sW1_nxt + swz64(idx >> 3, idx & 7)), w1_g4 + (idx >> 3) * 64 + n8_base + (idx & 7));
      for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int k = idx >> 4, n8 = idx & 15;
        cp_async_16b(sa((n8 < 8) ? (sW2_nxt + swz64(k, n8)) : (sW2_nxt + 512 + swz64(k, n8 - 8))), w2_g4 + (h_next + k) * 16 + n8);
      }
      cp_async_commit();
    }
    float acc_h[32]{};
    const uint32_t w1_base = sa(sW1_cur);
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(acc_h, desc_k128(x0_base + 0u),  desc_k128(w1_base + 0u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x0_base + 32u), desc_k128(w1_base + 2048u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x0_base + 64u), desc_k128(w1_base + 4096u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x0_base + 96u), desc_k128(w1_base + 6144u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x1_base + 0u),  desc_k128(w1_base + 8192u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x1_base + 32u), desc_k128(w1_base + 10240u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x1_base + 64u), desc_k128(w1_base + 12288u));
    mma_ss_n64_c<0, 1, 1>(acc_h, desc_k128(x1_base + 96u), desc_k128(w1_base + 14336u));
    wg_commit();
    wg_wait<0>();

    uint32_t h_a[4][4];
    uint32_t m_lo0 = 0u, m_hi0 = 0u, m_lo1 = 0u, m_hi1 = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b1 + h0 + j * 8 + 2 * t));
      const uint32_t bb = pack2(bv.x, bv.y);
      const uint32_t p_lo = add_bf16x2_rn(pack2(acc_h[j * 4 + 0], acc_h[j * 4 + 1]), bb);
      const uint32_t p_hi = add_bf16x2_rn(pack2(acc_h[j * 4 + 2], acc_h[j * 4 + 3]), bb);
      if constexpr (SAVE_MASK) {
        const int sh = (j & 3) * 8 + 2 * t;
        if (j < 4) { m_lo0 |= (bf16_gt0_bit(p_lo) << sh) | (bf16_gt0_bit(p_lo >> 16) << (sh + 1)); m_hi0 |= (bf16_gt0_bit(p_hi) << sh) | (bf16_gt0_bit(p_hi >> 16) << (sh + 1)); }
        else       { m_lo1 |= (bf16_gt0_bit(p_lo) << sh) | (bf16_gt0_bit(p_lo >> 16) << (sh + 1)); m_hi1 |= (bf16_gt0_bit(p_hi) << sh) | (bf16_gt0_bit(p_hi >> 16) << (sh + 1)); }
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
      if (t == 0 && p.relu_mask_u32 != nullptr) {
        const int wc = h0 >> 5;
        if (row_lo < row_end) *reinterpret_cast<uint2*>(&p.relu_mask_u32[row_lo * kMaskWords + wc]) = live_h[0] ? make_uint2(m_lo0, m_lo1) : make_uint2(0u, 0u);
        if (row_hi < row_end) *reinterpret_cast<uint2*>(&p.relu_mask_u32[row_hi * kMaskWords + wc]) = live_h[1] ? make_uint2(m_hi0, m_hi1) : make_uint2(0u, 0u);
      }
    }
    const uint32_t w2_p0 = sa(sW2_cur), w2_p1 = sa(sW2_cur + 512);
    wg_fence();
    mma_rs_n64_c<1, 1>(acc_y0, h_a[0], desc_k128(w2_p0 + 0u));    mma_rs_n64_c<1, 1>(acc_y1, h_a[0], desc_k128(w2_p1 + 0u));
    mma_rs_n64_c<1, 1>(acc_y0, h_a[1], desc_k128(w2_p0 + 2048u)); mma_rs_n64_c<1, 1>(acc_y1, h_a[1], desc_k128(w2_p1 + 2048u));
    mma_rs_n64_c<1, 1>(acc_y0, h_a[2], desc_k128(w2_p0 + 4096u)); mma_rs_n64_c<1, 1>(acc_y1, h_a[2], desc_k128(w2_p1 + 4096u));
    mma_rs_n64_c<1, 1>(acc_y0, h_a[3], desc_k128(w2_p0 + 6144u)); mma_rs_n64_c<1, 1>(acc_y1, h_a[3], desc_k128(w2_p1 + 6144u));
    wg_commit();
    wg_wait<0>();
    if (hs + 1 < kHSteps) { cp_async_wait<0>(); fence_proxy_async(); __syncthreads(); }
  }
  __syncthreads();
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    uint4* sp = (q == 0) ? sX0 : sX1;
    float (&ay)[32] = (q == 0) ? acc_y0 : acc_y1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(p.b2 + q * 64 + j * 8 + 2 * t));
      const uint32_t bb = pack2(bv.x, bv.y);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_lo_loc, j)]) + t) = add_bf16x2_rn(pack2(ay[j * 4 + 0], ay[j * 4 + 1]), bb);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_hi_loc, j)]) + t) = add_bf16x2_rn(pack2(ay[j * 4 + 2], ay[j * 4 + 3]), bb);
    }
  }
  __syncthreads();
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4, c8 = idx & 15;
    const int64_t rg = row_base_cta + r;
    if (rg >= row_end) continue;
    bool live = true;
    if (p.seq_mask != nullptr) {
      uint32_t jm = 0u; const uint32_t im = p.fdL.div_u(static_cast<uint32_t>(rg), jm);
      live = (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0);
    }
    uint4 ov = make_uint4(0u, 0u, 0u, 0u);
    if (live) {
      const int wgi = r >> 6, rr = r & 63;
      ov = (c8 < 8) ? sX0_all[wgi * kPanel + swz64(rr, c8)] : sX1_all[wgi * kPanel + swz64(rr, c8 - 8)];
      const uint4 rv = (c8 < 8) ? sR0_all[wgi * kPanel + swz64(rr, c8)] : sR1_all[wgi * kPanel + swz64(rr, c8 - 8)];
      ov = make_uint4(add_bf16x2_rn(rv.x, ov.x), add_bf16x2_rn(rv.y, ov.y), add_bf16x2_rn(rv.z, ov.z), add_bf16x2_rn(rv.w, ov.w));
    }
    st_cs_u4(p.z_out + rg * kC + c8 * 8, ov);
  }
#else
  (void)p;
#endif
}

// =============================================================================
// SEAM 3 v2 (sm_90a): BM=128, BH=64, 256 thr (2 WGs sharing sW1/sW2/Wo!)
//   132,096 B <= 227 KiB -> HALF the W1/W2/Wo L2 traffic, 256 regs/thr (0 B spills!)
// =============================================================================
static constexpr int kSeam3Bm128Sm90Smem = (128 * 8 * 2 + 2048 + 2048 + 2048) * 16 + 1024;  // 132,096 B
static_assert(kSeam3Bm128Sm90Smem <= 232448, "SEAM3 BM128 sm90a fits 227 KiB");

template <bool PT_ADD_RES, bool PT_ADD_DZ, bool DROP, bool WRITE_SEED>
__global__ void __launch_bounds__(256, 1)
tc2_wf90_seam3_ptbwd_b3_bm128(const Seam3Sm90Params p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int BM = 128;
  constexpr int BH = 64;
  constexpr int kHSteps = kH / BH;
  constexpr int kPanel = 64 * 8;

  extern __shared__ uint4 smem_raw[];
  uint4* sDY0_all = smem_raw;                // 16 KiB
  uint4* sDY1_all = sDY0_all + 2 * kPanel;   // 16 KiB
  uint4* sW2      = sDY1_all + 2 * kPanel;   // 32 KiB (shared; reused as O[128,128] in B3!)
  uint4* sW1      = sW2 + 2048;              // 32 KiB (shared; reused as Wo[128,128] in B3!)
  uint4* sG_all   = sW1 + 2048;              // 32 KiB (G[128,128] -> dG[128,128] in B3!)

  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int warp_in_wg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_lo_loc = warp_in_wg * 16 + g;
  const int row_hi_loc = row_lo_loc + 8;
  const int lrow = warp_in_wg * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int lcol8 = lane >> 4;
  uint4* sDY0 = sDY0_all + wg * kPanel;
  uint4* sDY1 = sDY1_all + wg * kPanel;
  uint4* sO_wg = sW2 + wg * 1024;
  uint4* sG_wg = sG_all + wg * 1024;

  const int64_t row_base_cta = static_cast<int64_t>(blockIdx.x) * BM;
  const int64_t row_base = row_base_cta + wg * 64;
  const int n_rows_cta = (row_base_cta + BM <= p.T) ? BM : static_cast<int>(p.T - row_base_cta);
  const int64_t row_end = row_base_cta + n_rows_cta;
  const int64_t row_lo = row_base + row_lo_loc;
  const int64_t row_hi = row_base + row_hi_loc;
  const unsigned L = static_cast<unsigned>(p.L);

  auto decode_row = [&](int64_t drow, size_t& tk, unsigned& bc, unsigned& ic_a, unsigned& jc_a, bool& live) {
    if (drow < row_end) {
      uint32_t jm = 0u;
      const uint32_t im = p.fdL.div_u(static_cast<uint32_t>(drow), jm);
      live = (!p.seq_mask) || (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0);
      tk = p.transposed ? (static_cast<size_t>(jm) * L + im) : static_cast<size_t>(drow);
      bc = p.transposed ? im : jm;
      ic_a = p.transposed ? jm : im;
      jc_a = p.transposed ? im : jm;
    } else { live = false; tk = 0u; bc = 0u; ic_a = 0u; jc_a = 0u; }
  };
  size_t tk_h[2]; unsigned bc_h[2], ic_h[2], jc_h[2]; bool live_h[2];
  decode_row(row_lo, tk_h[0], bc_h[0], ic_h[0], jc_h[0], live_h[0]);
  decode_row(row_hi, tk_h[1], bc_h[1], ic_h[1], jc_h[1], live_h[1]);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(p.pt_w1);
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(p.pt_w2);
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4, c8 = idx & 15;
    const int64_t rg = row_base_cta + r;
    bool ok = (r < n_rows_cta);
    if (ok && p.seq_mask != nullptr) {
      uint32_t jm = 0u; const uint32_t im = p.fdL.div_u(static_cast<uint32_t>(rg), jm);
      ok = (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0);
    }
    const int wgi = r >> 6, rr = r & 63;
    uint4* dst = (c8 < 8) ? (sDY0_all + wgi * kPanel + swz64(rr, c8)) : (sDY1_all + wgi * kPanel + swz64(rr, c8 - 8));
    cp_async_16b_z(sa(dst), reinterpret_cast<const uint4*>(p.dz_out + (ok ? rg : 0) * kC) + c8, ok);
  }
  for (int idx = tid; idx < 64 * 16; idx += 256) {
    const int h = idx >> 4, c8 = idx & 15;
    cp_async_16b(sa((c8 < 8) ? (sW2 + swz64(h, c8)) : (sW2 + 512 + swz64(h, c8 - 8))), w2_g4 + h * 16 + c8);
  }
  for (int idx = tid; idx < 128 * 8; idx += 256) {
    const int c = idx >> 3, h8 = idx & 7;
    cp_async_16b(sa((c < 64) ? (sW1 + swz64(c, h8)) : (sW1 + 512 + swz64(c - 64, h8))), w1_g4 + c * 64 + h8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  float acc_dxn0[32], acc_dxn1[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) { acc_dxn0[i] = 0.f; acc_dxn1[i] = 0.f; }
  const uint32_t dy0_base = sa(sDY0), dy1_base = sa(sDY1);

#pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int stage = hs & 1, h0 = hs * BH;
    uint4* sW2_cur = sW2 + stage * 1024;
    uint4* sW1_cur = sW1 + stage * 1024;
    if (hs + 1 < kHSteps) {
      uint4* sW2_nxt = sW2 + (stage ^ 1) * 1024;
      uint4* sW1_nxt = sW1 + (stage ^ 1) * 1024;
      const int h_next = (hs + 1) * BH, h8_base = h_next >> 3;
      for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int h = idx >> 4, c8 = idx & 15;
        cp_async_16b(sa((c8 < 8) ? (sW2_nxt + swz64(h, c8)) : (sW2_nxt + 512 + swz64(h, c8 - 8))), w2_g4 + (h_next + h) * 16 + c8);
      }
      for (int idx = tid; idx < 128 * 8; idx += 256) {
        const int c = idx >> 3, h8 = idx & 7;
        cp_async_16b(sa((c < 64) ? (sW1_nxt + swz64(c, h8)) : (sW1_nxt + 512 + swz64(c - 64, h8))), w1_g4 + c * 64 + h8_base + h8);
      }
      cp_async_commit();
    }
    float acc_dh[32]{};
    const uint32_t w2_p0 = sa(sW2_cur), w2_p1 = sa(sW2_cur + 512);
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(acc_dh, desc_k128(dy0_base + 0u),  desc_k128(w2_p0 + 0u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy0_base + 32u), desc_k128(w2_p0 + 32u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy0_base + 64u), desc_k128(w2_p0 + 64u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy0_base + 96u), desc_k128(w2_p0 + 96u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy1_base + 0u),  desc_k128(w2_p1 + 0u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy1_base + 32u), desc_k128(w2_p1 + 32u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy1_base + 64u), desc_k128(w2_p1 + 64u));
    mma_ss_n64_c<0, 0, 1>(acc_dh, desc_k128(dy1_base + 96u), desc_k128(w2_p1 + 96u));
    wg_commit();
    wg_wait<0>();

    const int wc = h0 >> 5;
    const uint2 ml2 = live_h[0] ? __ldg(reinterpret_cast<const uint2*>(p.relu_mask_u32 + row_lo * kMaskWords + wc)) : make_uint2(0u, 0u);
    const uint2 mh2 = live_h[1] ? __ldg(reinterpret_cast<const uint2*>(p.relu_mask_u32 + row_hi * kMaskWords + wc)) : make_uint2(0u, 0u);
    uint32_t dh_a[4][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int sh = (j & 3) * 8 + 2 * t;
      const uint32_t ml = (j < 4) ? ml2.x : ml2.y, mh = (j < 4) ? mh2.x : mh2.y;
      const uint32_t lo2 = pack2(acc_dh[j * 4 + 0], acc_dh[j * 4 + 1]), hi2 = pack2(acc_dh[j * 4 + 2], acc_dh[j * 4 + 3]);
      const uint32_t keep_lo = (((ml >> sh) & 1u) ? 0x0000ffffu : 0u) | (((ml >> (sh + 1)) & 1u) ? 0xffff0000u : 0u);
      const uint32_t keep_hi = (((mh >> sh) & 1u) ? 0x0000ffffu : 0u) | (((mh >> (sh + 1)) & 1u) ? 0xffff0000u : 0u);
      const int kt = j >> 1;
      if ((j & 1) == 0) { dh_a[kt][0] = lo2 & keep_lo; dh_a[kt][1] = hi2 & keep_hi; }
      else              { dh_a[kt][2] = lo2 & keep_lo; dh_a[kt][3] = hi2 & keep_hi; }
    }
    const uint32_t w1_p0 = sa(sW1_cur), w1_p1 = sa(sW1_cur + 512);
    wg_fence();
    mma_rs_n64_c<0, 1>(acc_dxn0, dh_a[0], desc_k128(w1_p0 + 0u));  mma_rs_n64_c<0, 1>(acc_dxn1, dh_a[0], desc_k128(w1_p1 + 0u));
    mma_rs_n64_c<0, 1>(acc_dxn0, dh_a[1], desc_k128(w1_p0 + 32u)); mma_rs_n64_c<0, 1>(acc_dxn1, dh_a[1], desc_k128(w1_p1 + 32u));
    mma_rs_n64_c<0, 1>(acc_dxn0, dh_a[2], desc_k128(w1_p0 + 64u)); mma_rs_n64_c<0, 1>(acc_dxn1, dh_a[2], desc_k128(w1_p1 + 64u));
    mma_rs_n64_c<0, 1>(acc_dxn0, dh_a[3], desc_k128(w1_p0 + 96u)); mma_rs_n64_c<0, 1>(acc_dxn1, dh_a[3], desc_k128(w1_p1 + 96u));
    wg_commit();
    wg_wait<0>();
    if (hs + 1 < kHSteps) { cp_async_wait<0>(); fence_proxy_async(); __syncthreads(); }
  }
  __syncthreads();
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    uint4* sp = (q == 0) ? sDY0 : sDY1;
    float (&ad)[32] = (q == 0) ? acc_dxn0 : acc_dxn1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_lo_loc, j)]) + t) = pack2(ad[j * 4 + 0], ad[j * 4 + 1]);
      *(reinterpret_cast<uint32_t*>(&sp[swz64(row_hi_loc, j)]) + t) = pack2(ad[j * 4 + 2], ad[j * 4 + 3]);
    }
  }
  __syncthreads();

  const uint4* wo_g4 = reinterpret_cast<const uint4*>(p.wo);
  for (int idx = tid; idx < 128 * 16; idx += 256) {
    const int n = idx >> 4, k8 = idx & 15;
    cp_async_16b(sa(sW1 + ((n >> 6) * 2 + (k8 >> 3)) * 512 + swz64(n & 63, k8 & 7)), wo_g4 + n * 16 + k8);
  }
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4, c8 = idx & 15;
    size_t tk; unsigned bc, ic_a, jc_a; bool live;
    decode_row(row_base_cta + r, tk, bc, ic_a, jc_a, live);
    const int wgi = r >> 6, rr = r & 63;
    uint4* dst_o = sW2 + wgi * 1024 + ((c8 < 8) ? swz64(rr, c8) : (512 + swz64(rr, c8 - 8)));
    uint4* dst_g = sG_all + wgi * 1024 + ((c8 < 8) ? swz64(rr, c8) : (512 + swz64(rr, c8 - 8)));
    cp_async_16b_z(sa(dst_o), reinterpret_cast<const uint4*>(p.o + tk * kC) + c8, live);
    cp_async_16b_z(sa(dst_g), reinterpret_cast<const uint4*>(p.g + tk * kC) + c8, live);
  }
  cp_async_commit();

  {
    const int c8_ln = tid & 15, r0_ln = tid >> 4;
    const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(p.pt_ln_scale) + c8_ln * 2 + 0);
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(p.pt_ln_scale) + c8_ln * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    for (int rr = r0_ln; rr < BM; rr += 16) {
      const int64_t rg = row_base_cta + rr;
      if (rg >= row_end) continue;
      bool live = true;
      if (p.seq_mask != nullptr) {
        uint32_t jm = 0u; const uint32_t im = p.fdL.div_u(static_cast<uint32_t>(rg), jm);
        live = (__ldg(p.seq_mask + im) != 0 && __ldg(p.seq_mask + jm) != 0);
      }
      const int wgi = rr >> 6, rl = rr & 63;
      uint4 out4 = make_uint4(0u, 0u, 0u, 0u);
      if (live) {
        const uint4 xv = *reinterpret_cast<const uint4*>(p.z_ta + rg * kC + c8_ln * 8);
        const uint4 dv = (c8_ln < 8) ? sDY0_all[wgi * kPanel + swz64(rl, c8_ln)] : sDY1_all[wgi * kPanel + swz64(rl, c8_ln - 8)];
        const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w}, dp[4] = {dv.x, dv.y, dv.z, dv.w};
        float xf[8], gs[8], sum = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]); sum += xf[e]; gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e]; }
        sum += __shfl_xor_sync(hw_mask, sum, 1); sum += __shfl_xor_sync(hw_mask, sum, 2);
        sum += __shfl_xor_sync(hw_mask, sum, 4); sum += __shfl_xor_sync(hw_mask, sum, 8);
        const float mean = sum * kInvC;
        float var = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { xf[e] -= mean; var = fmaf(xf[e], xf[e], var); }
        var += __shfl_xor_sync(hw_mask, var, 1); var += __shfl_xor_sync(hw_mask, var, 2);
        var += __shfl_xor_sync(hw_mask, var, 4); var += __shfl_xor_sync(hw_mask, var, 8);
        const float rstd = rsqrtf(var * kInvC + p.pt_eps);
        float c1 = 0.f, c2 = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float xh = xf[e] * rstd; xf[e] = xh; c1 += gs[e]; c2 = fmaf(gs[e], xh, c2); }
        c1 += __shfl_xor_sync(hw_mask, c1, 1); c1 += __shfl_xor_sync(hw_mask, c1, 2);
        c1 += __shfl_xor_sync(hw_mask, c1, 4); c1 += __shfl_xor_sync(hw_mask, c1, 8);
        c2 += __shfl_xor_sync(hw_mask, c2, 1); c2 += __shfl_xor_sync(hw_mask, c2, 2);
        c2 += __shfl_xor_sync(hw_mask, c2, 4); c2 += __shfl_xor_sync(hw_mask, c2, 8);
        c1 *= kInvC; c2 *= kInvC;
        out4.x = pack2(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
        out4.y = pack2(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
        out4.z = pack2(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
        out4.w = pack2(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
        if constexpr (PT_ADD_RES) {
          const uint4 rv = *reinterpret_cast<const uint4*>(p.dz_out + rg * kC + c8_ln * 8);
          out4 = make_uint4(add_bf16x2_rn(rv.x, out4.x), add_bf16x2_rn(rv.y, out4.y), add_bf16x2_rn(rv.z, out4.z), add_bf16x2_rn(rv.w, out4.w));
        }
        if constexpr (PT_ADD_DZ) {
          const uint4 pv = *reinterpret_cast<const uint4*>(p.dz_in_prev + rg * kC + c8_ln * 8);
          out4 = make_uint4(add_bf16x2_rn(pv.x, out4.x), add_bf16x2_rn(pv.y, out4.y), add_bf16x2_rn(pv.z, out4.z), add_bf16x2_rn(pv.w, out4.w));
        }
      }
      if (c8_ln < 8) sDY0_all[wgi * kPanel + swz64(rl, c8_ln)] = out4;
      else           sDY1_all[wgi * kPanel + swz64(rl, c8_ln - 8)] = out4;
      if constexpr (WRITE_SEED) st_cs_u4(p.seed_out + rg * kC + c8_ln * 8, out4);
    }
  }
  cp_async_wait<0>();
  fence_proxy_async();
  __syncthreads();

  const float inv_kr = (DROP && p.kr_ptr != nullptr) ? __fdiv_rn(1.f, __ldg(p.kr_ptr)) : 1.f;
  uint32_t ya[8][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    ldsm_x4(sa((kb < 4) ? sDY0 : sDY1) + static_cast<uint32_t>(swz64(lrow, 2 * (kb & 3) + lcol8)) * 16u, ya[kb]);
    if constexpr (DROP) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int hf = e & 1;
        if (!live_h[hf]) { ya[kb][e] = 0u; continue; }
        const uint16_t k2 = load_keep_u8x2(p.keep_u8 + static_cast<size_t>(bc_h[hf]) * kC + 16 * kb + 8 * (e >> 1) + 2 * t);
        const float2 yv = bf2f(ya[kb][e]);
        ya[kb][e] = pack2(apply_drop_f32(yv.x, static_cast<uint8_t>(k2 & 0xffu), inv_kr),
                          apply_drop_f32(yv.y, static_cast<uint8_t>(k2 >> 8), inv_kr));
      }
    }
  }
  const uint32_t swo = sa(sW1);
  float du0[32]{}, du1[32]{};
  wg_fence();
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const int kh = kb >> 2;
    const uint32_t k_off = static_cast<uint32_t>(kb & 3) * 2048u;
    mma_rs_n64<1>(du0, ya[kb], desc_k128(swo + kh * 16384u + k_off), kb ? 1u : 0u);
    mma_rs_n64<1>(du1, ya[kb], desc_k128(swo + kh * 16384u + 8192u + k_off), kb ? 1u : 0u);
  }
  wg_commit();
  wg_wait<0>();
  fence_regs(du0); fence_regs(du1);

  float dl[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int nh = 0; nh < 2; ++nh) {
    float (&du)[32] = (nh == 0) ? du0 : du1;
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      const int kb = nh * 4 + kq;
      const uint32_t s_o = sa(sO_wg + nh * 512) + static_cast<uint32_t>(swz64(lrow, 2 * kq + lcol8)) * 16u;
      const uint32_t s_g = sa(sG_wg + nh * 512) + static_cast<uint32_t>(swz64(lrow, 2 * kq + lcol8)) * 16u;
      uint32_t oo[4], gg[4], da[4], dg[4];
      ldsm_x4(s_o, oo); ldsm_x4(s_g, gg);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kq + (e >> 1), hf = e & 1;
        if (!live_h[hf]) { da[e] = 0u; dg[e] = 0u; continue; }
        float2 gv = bf2f(gg[e]); const float2 ov = bf2f(oo[e]);
        if (p.gb_f32 != nullptr) {
          const float2 gb = __ldg(reinterpret_cast<const float2*>(p.gb_f32 + 16 * kb + 8 * (e >> 1) + 2 * t));
          gv.x += gb.x; gv.y += gb.y;
        }
        gate_silu_bwd_bf16x2(gv, ov, du[4 * i + 2 * hf], du[4 * i + 2 * hf + 1], da[e], dg[e]);
        const float2 dr_ = bf2f(da[e]);
        dl[hf][nh * 2 + (i >> 2)] = fmaf(dr_.x, ov.x, fmaf(dr_.y, ov.y, dl[hf][nh * 2 + (i >> 2)]));
      }
      stsm_x4(sa((kb < 4) ? sDY0 : sDY1) + static_cast<uint32_t>(swz64(lrow, 2 * kq + lcol8)) * 16u, da[0], da[1], da[2], da[3]);
      stsm_x4(s_g, dg[0], dg[1], dg[2], dg[3]);
    }
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf)
#pragma unroll
    for (int h = 0; h < kNH; ++h) dl[hf][h] = quad_sum(dl[hf][h]);
  if (t == 0 && p.delta != nullptr) {
    const int dld = (p.delta_ld > 0) ? p.delta_ld : p.L;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if ((hf ? row_hi : row_lo) < row_end) {
#pragma unroll
        for (int h = 0; h < kNH; ++h) p.delta[(static_cast<long>(ic_h[hf]) * kNH + h) * dld + jc_h[hf]] = dl[hf][h];
      }
    }
  }
  __syncthreads();
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4, c8 = idx & 15;
    size_t tk; unsigned bc, ic_a, jc_a; bool live;
    decode_row(row_base_cta + r, tk, bc, ic_a, jc_a, live);
    if ((row_base_cta + r) >= row_end) continue;
    const int wgi = r >> 6, rr = r & 63;
    const uint4 dov_v = (c8 < 8) ? sDY0_all[wgi * kPanel + swz64(rr, c8)] : sDY1_all[wgi * kPanel + swz64(rr, c8 - 8)];
    const uint4 dgv_v = sG_all[wgi * 1024 + ((c8 < 8) ? swz64(rr, c8) : (512 + swz64(rr, c8 - 8)))];
    st_cs_u4(p.dov + tk * kC + c8 * 8, live ? dov_v : make_uint4(0u, 0u, 0u, 0u));
    st_cs_u4(p.dgv + tk * kC + c8 * 8, live ? dgv_v : make_uint4(0u, 0u, 0u, 0u));
  }
#else
  (void)p;
#endif
}

// =============================================================================
// W9B-H4-SEAMS: Padded/Odd-L Exact-16-Bit Hopper sm_90a TriMul Seams
//   1. Seam1-Pad:    K3_out -> K1_in (BT=64, 2 WGs, 0 idle WGs, 2 CTAs/SM, 89 KiB,
//                    no z_0 reload, Z_mid never round-trips HBM before K1,
//                    optional WRITE_Z_MID & WRITE_GP for c4/v6/rec0/rec1!).
//   2. Seam1-Bwd:    B7_alg_in -> B1_out (BT=64, 2 WGs, 2 CTAs/SM, 97 KiB,
//                    -25% B7 FLOPs via algebraic plane reuse, exact FP32 cross-WG
//                    reduction, dZ_mid stays in SMEM, HAS_GP=false keeps wo_out hot!).
//   3. B1-Recomp:    Zero-extra-tape 2-WG B1 (for TM_in when HAS_GP=false).
//   4. B7-Alg-2WG:   2-WG B7_alg (for TM_out, replaces 1-WG tm_v3_b7_bm64_1wg!).
// =============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)

__device__ __forceinline__ uint64_t desc_mn128_pad(uint32_t saddr, uint32_t lbo = 16u) {
  return gdesc(saddr, lbo, 1024u, 1u);
}
#define WF90_D16(b) WF90_D8(b), WF90_D8(b+8)
#define WF90_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
template <int TA, int TB, int SD>
__device__ __forceinline__ void mma_ss_n32_c(float (&d)[16], uint64_t a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " WF90_L16 ", %16, %17, %18, 1, 1, %19, %20;\n"
      : WF90_D16(0) : "l"(a), "l"(b), "n"(SD), "n"(TA), "n"(TB));
}
__device__ __forceinline__ void cp_async_16b_z_ef(uint32_t dst, const void* src, bool pred) {
  // Workaround for NVIDIA bug #6132797: ptxas on SM90A can drop createpolicy.fractional.L2::evict_first
  // before hinted non-bulk cp.async, leaving an uninitialized cache descriptor.
  cp_async_16b_z(dst, src, pred);
}
__device__ __forceinline__ void st_g_u4_el(void* dst, uint4 v) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
      "st.global.wb.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, pol;\n}\n"
      :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void st_g_u4_ef(void* dst, uint4 v) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, pol;\n}\n"
      :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t mul_bf16x2_rn(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t add_bf16x2_fma(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(0x3f803f80u), "r"(b));
  return r;
}
__device__ __forceinline__ float rsqrt_approx_f32_p(float x) {
  float r;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

struct RowSpan64Pad {
  int i0, j0, split, tp0;
  bool mi0, mi1, has_m;
  __device__ __forceinline__ static RowSpan64Pad make(
      int tp0, int Ts_i, int L, int Ls, const uint8_t* __restrict__ mask_u8, FastDiv fdLs) {
    RowSpan64Pad s;
    s.tp0 = tp0;
    uint32_t j = 0u;
    s.i0 = (tp0 < Ts_i) ? static_cast<int>(fdLs.div_u(static_cast<uint32_t>(tp0), j)) : L;
    s.j0 = static_cast<int>(j);
    s.split = Ls - s.j0;
    s.has_m = (mask_u8 != nullptr);
    s.mi0 = (s.i0 < L) && (!s.has_m || __ldg(mask_u8 + s.i0) != 0);
    s.mi1 = (s.i0 + 1 < L) && (!s.has_m || __ldg(mask_u8 + s.i0 + 1) != 0);
    return s;
  }
  __device__ __forceinline__ int j_of(int r) const { return (r < split) ? (j0 + r) : (r - split); }
  __device__ __forceinline__ bool in_L(int r, int L) const {
    const int i = (r < split) ? i0 : (i0 + 1);
    const int j = (r < split) ? (j0 + r) : (r - split);
    return (i < L) && (j < L);
  }
  __device__ __forceinline__ int z_idx(int r, int L) const {
    const int i = (r < split) ? i0 : (i0 + 1);
    const int j = (r < split) ? (j0 + r) : (r - split);
    return i * L + j;
  }
  __device__ __forceinline__ bool live(int r, int L, const uint8_t* __restrict__ mask_u8) const {
    const bool first = (r < split);
    const int i = first ? i0 : (i0 + 1);
    const int j = first ? (j0 + r) : (r - split);
    if (i >= L || j >= L) return false;
    if (!has_m) return true;
    return (first ? mi0 : mi1) && (__ldg(mask_u8 + j) != 0);
  }
};

template <int NTHR, bool EVICT_FIRST = false>
__device__ __forceinline__ void load_64x128_pad_cp(
    uint32_t s_dst, const bf* __restrict__ src, const RowSpan64Pad& sp, int L,
    const uint8_t* __restrict__ mask_u8, int tid) {
#pragma unroll 1
  for (int idx = tid; idx < 64 * 16; idx += NTHR) {
    const int r = idx >> 4, c8 = idx & 15;
    const bool ok = sp.live(r, L, mask_u8);
    const void* gp = src + static_cast<long>(ok ? sp.z_idx(r, L) : 0) * kC + c8 * 8;
    const uint32_t dp = s_dst + static_cast<uint32_t>((c8 >> 3) * 8192) +
                        swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
    if constexpr (EVICT_FIRST) cp_async_16b_z_ef(dp, gp, ok);
    else cp_async_16b_z(dp, gp, ok);
  }
}

template <int NTHR, bool EVICT_FIRST = false>
__device__ __forceinline__ void load_tri_128x64_pad_cp(
    uint32_t s_dst, const bf* __restrict__ tri, int tp0, int Ts_i, int tid) {
#pragma unroll 1
  for (int idx = tid; idx < 128 * 8; idx += NTHR) {
    const int ch = idx >> 3, g = idx & 7, tp = tp0 + g * 8;
    const bool ok = (tp < Ts_i);
    const void* gp = tri + static_cast<long>(ch) * Ts_i + (ok ? tp : 0);
    const uint32_t dp = s_dst + swz128(static_cast<uint32_t>(ch), static_cast<uint32_t>(g) * 16u);
    if constexpr (EVICT_FIRST) cp_async_16b_z_ef(dp, gp, ok);
    else cp_async_16b_z(dp, gp, ok);
  }
}

template <int NTHR, bool EVICT_LAST = false, bool EVICT_FIRST = false>
__device__ __forceinline__ void store_64x128_pad_swz(
    bf* __restrict__ dst, const uint8_t* s_p0, const uint8_t* s_p1,
    const RowSpan64Pad& sp, int L, int tid) {
#pragma unroll 1
  for (int idx = tid; idx < 64 * 16; idx += NTHR) {
    const int r = idx >> 4, c8 = idx & 15;
    if (sp.in_L(r, L)) {
      const uint8_t* sp_p = (c8 < 8) ? s_p0 : s_p1;
      const uint4 v = *reinterpret_cast<const uint4*>(
          sp_p + swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u));
      void* gp = dst + static_cast<long>(sp.z_idx(r, L)) * kC + c8 * 8;
      if constexpr (EVICT_LAST) st_g_u4_el(gp, v);
      else if constexpr (EVICT_FIRST) st_g_u4_ef(gp, v);
      else *reinterpret_cast<uint4*>(gp) = v;
    }
  }
}

template <int NTHR>
__device__ __forceinline__ void load_w128_cp(uint32_t s_dst, const bf* __restrict__ w, int tid) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
#pragma unroll 1
  for (int idx = tid; idx < 128 * 16; idx += NTHR) {
    const int n = idx >> 4, c8 = idx & 15;
    const uint32_t dp = s_dst + static_cast<uint32_t>((c8 >> 3) * 16384 + (n >> 6) * 8192) +
                        swz128(static_cast<uint32_t>(n & 63), static_cast<uint32_t>(c8 & 7) * 16u);
    cp_async_16b(dp, w4 + n * 16 + c8);
  }
}

template <int NTHR>
__device__ __forceinline__ void load_w1_b64_cp(uint32_t s_dst, const bf* __restrict__ w1, int bp, int tid) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w1 + static_cast<long>(bp * 64) * kC);
#pragma unroll 1
  for (int idx = tid; idx < 64 * 16; idx += NTHR) {
    const int r = idx >> 4, c8 = idx & 15;
    const uint32_t dp = s_dst + static_cast<uint32_t>((c8 >> 3) * 8192) +
                        swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
    cp_async_16b(dp, w4 + r * 16 + c8);
  }
}

template <int NTHR>
__device__ __forceinline__ void load_w1_b64_gp_split_cp(uint32_t s_dst, const bf* __restrict__ w1, int bp, int tid) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w1 + static_cast<long>(bp * 64) * kC);
#pragma unroll 1
  for (int idx = tid; idx < 64 * 16; idx += NTHR) {
    const int r = idx >> 4, c8 = idx & 15;
    const uint32_t dp = s_dst + static_cast<uint32_t>((r >> 5) * 8192 + (c8 >> 3) * 4096) +
                        swz128(static_cast<uint32_t>(r & 31), static_cast<uint32_t>(c8 & 7) * 16u);
    cp_async_16b(dp, w4 + r * 16 + c8);
  }
}

__device__ __forceinline__ void ln_row_64_swz_pad(
    const uint8_t* src0, const uint8_t* src1, uint8_t* dst0, uint8_t* dst1,
    int row_lo, int row_hi, int t4, bool ok_lo, bool ok_hi,
    const float* __restrict__ gamma, const float* __restrict__ beta, float eps) {
  float s_lo = 0.f, s_hi = 0.f, q_lo = 0.f, q_hi = 0.f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint8_t* px = h ? src1 : src0;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t4;
      const uint4 a = *reinterpret_cast<const uint4*>(px + swz128(row_lo, c8 * 16));
      const uint4 b = *reinterpret_cast<const uint4*>(px + swz128(row_hi, c8 * 16));
      const uint32_t pa[4] = {a.x, a.y, a.z, a.w};
      const uint32_t pb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 va = bf2f(pa[q]), vb = bf2f(pb[q]);
        s_lo += va.x + va.y; s_hi += vb.x + vb.y;
        q_lo = fmaf(va.x, va.x, fmaf(va.y, va.y, q_lo));
        q_hi = fmaf(vb.x, vb.x, fmaf(vb.y, vb.y, q_hi));
      }
    }
  }
  const float qs_lo = quad_sum(s_lo), qs_hi = quad_sum(s_hi);
  const float qq_lo = quad_sum(q_lo), qq_hi = quad_sum(q_hi);
  const float mu_lo = ok_lo ? (qs_lo * kInvC) : 0.f;
  const float mu_hi = ok_hi ? (qs_hi * kInvC) : 0.f;
  float v_lo = ok_lo ? fmaf(qq_lo, kInvC, -(mu_lo * mu_lo)) : 0.f;
  float v_hi = ok_hi ? fmaf(qq_hi, kInvC, -(mu_hi * mu_hi)) : 0.f;
  if (__any_sync(0xffffffffu, (ok_lo && v_lo < 0.01f * mu_lo * mu_lo) || (ok_hi && v_hi < 0.01f * mu_hi * mu_hi))) {
    float fv_lo = 0.f, fv_hi = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint8_t* px = h ? src1 : src0;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t4;
        const uint4 a = *reinterpret_cast<const uint4*>(px + swz128(row_lo, c8 * 16));
        const uint4 b = *reinterpret_cast<const uint4*>(px + swz128(row_hi, c8 * 16));
        const uint32_t pa[4] = {a.x, a.y, a.z, a.w};
        const uint32_t pb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 va = bf2f(pa[q]), vb = bf2f(pb[q]);
          const float dl0 = va.x - mu_lo, dl1 = va.y - mu_lo;
          const float dh0 = vb.x - mu_hi, dh1 = vb.y - mu_hi;
          fv_lo = fmaf(dl0, dl0, fmaf(dl1, dl1, fv_lo));
          fv_hi = fmaf(dh0, dh0, fmaf(dh1, dh1, fv_hi));
        }
      }
    }
    const float qf_lo = quad_sum(fv_lo), qf_hi = quad_sum(fv_hi);
    v_lo = ok_lo ? (qf_lo * kInvC) : 0.f;
    v_hi = ok_hi ? (qf_hi * kInvC) : 0.f;
  }
  const float rs_lo = ok_lo ? rsqrt_approx_f32_p(fmaxf(v_lo, 0.f) + eps) : 0.f;
  const float rs_hi = ok_hi ? rsqrt_approx_f32_p(fmaxf(v_hi, 0.f) + eps) : 0.f;
  const float4* g4 = reinterpret_cast<const float4*>(gamma);
  const float4* b4 = reinterpret_cast<const float4*>(beta);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint8_t* ps = h ? src1 : src0;
    uint8_t* pd = h ? dst1 : dst0;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t4, cg = h * 8 + c8;
      const uint4 a = *reinterpret_cast<const uint4*>(ps + swz128(row_lo, c8 * 16));
      const uint4 b = *reinterpret_cast<const uint4*>(ps + swz128(row_hi, c8 * 16));
      const uint32_t pa[4] = {a.x, a.y, a.z, a.w};
      const uint32_t pb[4] = {b.x, b.y, b.z, b.w};
      const float4 gv0 = __ldg(g4 + cg * 2 + 0), gv1 = __ldg(g4 + cg * 2 + 1);
      const float4 bv0 = __ldg(b4 + cg * 2 + 0), bv1 = __ldg(b4 + cg * 2 + 1);
      const float sv[8] = {gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w};
      const float ov[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
      uint32_t ol[4], oh[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 va = bf2f(pa[q]), vb = bf2f(pb[q]);
        ol[q] = ok_lo ? pack2(fmaf((va.x - mu_lo) * rs_lo, sv[2 * q], ov[2 * q]),
                              fmaf((va.y - mu_lo) * rs_lo, sv[2 * q + 1], ov[2 * q + 1])) : 0u;
        oh[q] = ok_hi ? pack2(fmaf((vb.x - mu_hi) * rs_hi, sv[2 * q], ov[2 * q]),
                              fmaf((vb.y - mu_hi) * rs_hi, sv[2 * q + 1], ov[2 * q + 1])) : 0u;
      }
      *reinterpret_cast<uint4*>(pd + swz128(row_lo, c8 * 16)) = make_uint4(ol[0], ol[1], ol[2], ol[3]);
      *reinterpret_cast<uint4*>(pd + swz128(row_hi, c8 * 16)) = make_uint4(oh[0], oh[1], oh[2], oh[3]);
    }
  }
}

template <bool INPLACE>
__device__ __forceinline__ void ln_tri_64_to_row_pad(
    uint32_t sTri, uint32_t sOut,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    int wiw, int lane, float eps_out, bool okA, bool okB,
    float (&mu_out)[2], float (&rs_out)[2], int sync_id = 2) {
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int t4 = lane & 3;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t fk[4];
    ldsm_x4_t(sTri + fm.tile_off(kb << 4), fk);
    const float2 a0 = bf2f(fk[0]), a1 = bf2f(fk[2]), b0 = bf2f(fk[1]), b1 = bf2f(fk[3]);
    s0 += (a0.x + a0.y) + (a1.x + a1.y);
    s1 += (b0.x + b0.y) + (b1.x + b1.y);
    q0 += fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, a1.y * a1.y)));
    q1 += fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b1.x, b1.x, b1.y * b1.y)));
  }
  const float qs0 = quad_sum(s0), qs1 = quad_sum(s1);
  const float qq0 = quad_sum(q0), qq1 = quad_sum(q1);
  const float mu0 = okA ? (qs0 * kInvC) : 0.f;
  const float mu1 = okB ? (qs1 * kInvC) : 0.f;
  float v0 = okA ? fmaf(qq0, kInvC, -(mu0 * mu0)) : 0.f;
  float v1 = okB ? fmaf(qq1, kInvC, -(mu1 * mu1)) : 0.f;
  if (__any_sync(0xffffffffu, (okA && v0 < 0.01f * mu0 * mu0) || (okB && v1 < 0.01f * mu1 * mu1))) {
    float fv0 = 0.f, fv1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t fk[4];
      ldsm_x4_t(sTri + fm.tile_off(kb << 4), fk);
      const float2 a0 = bf2f(fk[0]), a1 = bf2f(fk[2]), b0 = bf2f(fk[1]), b1 = bf2f(fk[3]);
      fv0 += (a0.x - mu0) * (a0.x - mu0) + (a0.y - mu0) * (a0.y - mu0) +
             (a1.x - mu0) * (a1.x - mu0) + (a1.y - mu0) * (a1.y - mu0);
      fv1 += (b0.x - mu1) * (b0.x - mu1) + (b0.y - mu1) * (b0.y - mu1) +
             (b1.x - mu1) * (b1.x - mu1) + (b1.y - mu1) * (b1.y - mu1);
    }
    const float qf0 = quad_sum(fv0), qf1 = quad_sum(fv1);
    v0 = okA ? (qf0 * kInvC) : 0.f;
    v1 = okB ? (qf1 * kInvC) : 0.f;
  }
  const float r0 = okA ? rsqrt_approx_f32_p(fmaxf(v0, 0.f) + eps_out) : 0.f;
  const float r1 = okB ? rsqrt_approx_f32_p(fmaxf(v1, 0.f) + eps_out) : 0.f;
  mu_out[0] = mu0; mu_out[1] = mu1;
  rs_out[0] = r0; rs_out[1] = r1;
  if constexpr (INPLACE) {
    uint32_t tmp[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4_t(sTri + fm.tile_off(kb << 4), tmp[kb]);
      const int k0 = 16 * kb + 2 * t4;
      const float2 g0 = __ldg(reinterpret_cast<const float2*>(go + k0));
      const float2 c0 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0));
      const float2 g1 = __ldg(reinterpret_cast<const float2*>(go + k0 + 8));
      const float2 c1 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0 + 8));
      const float2 a0 = bf2f(tmp[kb][0]), b0 = bf2f(tmp[kb][1]);
      const float2 a1 = bf2f(tmp[kb][2]), b1 = bf2f(tmp[kb][3]);
      tmp[kb][0] = okA ? pack2(fmaf((a0.x - mu0) * r0, g0.x, c0.x), fmaf((a0.y - mu0) * r0, g0.y, c0.y)) : 0u;
      tmp[kb][1] = okB ? pack2(fmaf((b0.x - mu1) * r1, g0.x, c0.x), fmaf((b0.y - mu1) * r1, g0.y, c0.y)) : 0u;
      tmp[kb][2] = okA ? pack2(fmaf((a1.x - mu0) * r0, g1.x, c1.x), fmaf((a1.y - mu0) * r0, g1.y, c1.y)) : 0u;
      tmp[kb][3] = okB ? pack2(fmaf((b1.x - mu1) * r1, g1.x, c1.x), fmaf((b1.y - mu1) * r1, g1.y, c1.y)) : 0u;
    }
    named_sync(sync_id, 128);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      stsm_x4(sOut + (kb >> 2) * 8192 + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
              tmp[kb][0], tmp[kb][1], tmp[kb][2], tmp[kb][3]);
    }
  } else {
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t fk[4];
      ldsm_x4_t(sTri + fm.tile_off(kb << 4), fk);
      const int k0 = 16 * kb + 2 * t4;
      const float2 g0 = __ldg(reinterpret_cast<const float2*>(go + k0));
      const float2 c0 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0));
      const float2 g1 = __ldg(reinterpret_cast<const float2*>(go + k0 + 8));
      const float2 c1 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0 + 8));
      const float2 a0 = bf2f(fk[0]), b0 = bf2f(fk[1]);
      const float2 a1 = bf2f(fk[2]), b1 = bf2f(fk[3]);
      stsm_x4(sOut + (kb >> 2) * 8192 + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
              okA ? pack2(fmaf((a0.x - mu0) * r0, g0.x, c0.x), fmaf((a0.y - mu0) * r0, g0.y, c0.y)) : 0u,
              okB ? pack2(fmaf((b0.x - mu1) * r1, g0.x, c0.x), fmaf((b0.y - mu1) * r1, g0.y, c0.y)) : 0u,
              okA ? pack2(fmaf((a1.x - mu0) * r0, g1.x, c1.x), fmaf((a1.y - mu0) * r0, g1.y, c1.y)) : 0u,
              okB ? pack2(fmaf((b1.x - mu1) * r1, g1.x, c1.x), fmaf((b1.y - mu1) * r1, g1.y, c1.y)) : 0u);
    }
  }
}

__device__ __forceinline__ void ln_tri_stats_only_pad(
    uint32_t sTri, int wiw, int lane, float eps_out, bool okA, bool okB,
    float (&mu_out)[2], float (&rs_out)[2]) {
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t fk[4];
    ldsm_x4_t(sTri + fm.tile_off(kb << 4), fk);
    const float2 a0 = bf2f(fk[0]), a1 = bf2f(fk[2]), b0 = bf2f(fk[1]), b1 = bf2f(fk[3]);
    s0 += (a0.x + a0.y) + (a1.x + a1.y); s1 += (b0.x + b0.y) + (b1.x + b1.y);
    q0 += fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, a1.y * a1.y)));
    q1 += fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b1.x, b1.x, b1.y * b1.y)));
  }
  const float qs0 = quad_sum(s0), qs1 = quad_sum(s1);
  const float qq0 = quad_sum(q0), qq1 = quad_sum(q1);
  const float mu0 = okA ? (qs0 * kInvC) : 0.f;
  const float mu1 = okB ? (qs1 * kInvC) : 0.f;
  float v0 = okA ? fmaf(qq0, kInvC, -(mu0 * mu0)) : 0.f;
  float v1 = okB ? fmaf(qq1, kInvC, -(mu1 * mu1)) : 0.f;
  if (__any_sync(0xffffffffu, (okA && v0 < 0.01f * mu0 * mu0) || (okB && v1 < 0.01f * mu1 * mu1))) {
    float fv0 = 0.f, fv1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t fk[4];
      ldsm_x4_t(sTri + fm.tile_off(kb << 4), fk);
      const float2 a0 = bf2f(fk[0]), a1 = bf2f(fk[2]), b0 = bf2f(fk[1]), b1 = bf2f(fk[3]);
      fv0 += (a0.x - mu0) * (a0.x - mu0) + (a0.y - mu0) * (a0.y - mu0) +
             (a1.x - mu0) * (a1.x - mu0) + (a1.y - mu0) * (a1.y - mu0);
      fv1 += (b0.x - mu1) * (b0.x - mu1) + (b0.y - mu1) * (b0.y - mu1) +
             (b1.x - mu1) * (b1.x - mu1) + (b1.y - mu1) * (b1.y - mu1);
    }
    const float qf0 = quad_sum(fv0), qf1 = quad_sum(fv1);
    v0 = okA ? (qf0 * kInvC) : 0.f;
    v1 = okB ? (qf1 * kInvC) : 0.f;
  }
  mu_out[0] = mu0; mu_out[1] = mu1;
  rs_out[0] = okA ? rsqrt_approx_f32_p(fmaxf(v0, 0.f) + eps_out) : 0.f;
  rs_out[1] = okB ? rsqrt_approx_f32_p(fmaxf(v1, 0.f) + eps_out) : 0.f;
}

__device__ __forceinline__ void k1_epi_write_b_pad(
    uint32_t my_stg, uint8_t* my_stg_p, bf* __restrict__ planes, int Ts_i,
    int b, const float (&acc)[32], const float* bg_bias, const float* bp_bias,
    bool okA, bool okB, const RowSpan64Pad& sp,
    int wg, int wiw, int lane, int sync_id, bool sync_after) {
  const int t4 = lane & 3;
  const StmStageMap32x64 smap = StmStageMap32x64::init(wiw, lane);
  const int cbase = 32 * b + 2 * t4;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int q0 = 2 * hh, q1 = q0 + 1;
    const float2 gv0 = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + cbase + 8 * q0)) : make_float2(0.f, 0.f);
    const float2 pv0 = bp_bias ? __ldg(reinterpret_cast<const float2*>(bp_bias + cbase + 8 * q0)) : make_float2(0.f, 0.f);
    const uint32_t p0a = okA ? mul_bf16x2_rn(pack2(sigmoid_t(acc[4 * q0 + 0] + gv0.x), sigmoid_t(acc[4 * q0 + 1] + gv0.y)),
                                             pack2(acc[4 * (q0 + 4) + 0] + pv0.x, acc[4 * (q0 + 4) + 1] + pv0.y)) : 0u;
    const uint32_t p0b = okB ? mul_bf16x2_rn(pack2(sigmoid_t(acc[4 * q0 + 2] + gv0.x), sigmoid_t(acc[4 * q0 + 3] + gv0.y)),
                                             pack2(acc[4 * (q0 + 4) + 2] + pv0.x, acc[4 * (q0 + 4) + 3] + pv0.y)) : 0u;
    const float2 gv1 = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + cbase + 8 * q1)) : make_float2(0.f, 0.f);
    const float2 pv1 = bp_bias ? __ldg(reinterpret_cast<const float2*>(bp_bias + cbase + 8 * q1)) : make_float2(0.f, 0.f);
    const uint32_t p1a = okA ? mul_bf16x2_rn(pack2(sigmoid_t(acc[4 * q1 + 0] + gv1.x), sigmoid_t(acc[4 * q1 + 1] + gv1.y)),
                                             pack2(acc[4 * (q1 + 4) + 0] + pv1.x, acc[4 * (q1 + 4) + 1] + pv1.y)) : 0u;
    const uint32_t p1b = okB ? mul_bf16x2_rn(pack2(sigmoid_t(acc[4 * q1 + 2] + gv1.x), sigmoid_t(acc[4 * q1 + 3] + gv1.y)),
                                             pack2(acc[4 * (q1 + 4) + 2] + pv1.x, acc[4 * (q1 + 4) + 3] + pv1.y)) : 0u;
    smap.emit_half(my_stg, hh, p0a, p0b, p1a, p1b);
  }
  named_sync(sync_id + wg, 128);
  const int tp = sp.tp0 + (smap.rd_seg << 3);
  if (tp < Ts_i) {
    const int c0 = (b << 5) + smap.rd_chan0;
    st_g_u4_el(planes + static_cast<long>(c0) * Ts_i + tp, smap.fetch_lo(my_stg_p));
    st_g_u4_el(planes + static_cast<long>(c0 + 4) * Ts_i + tp, smap.fetch_hi(my_stg_p));
  }
  if (sync_after) named_sync(sync_id + wg, 128);
}

__device__ __forceinline__ void b1_ln_out_bwd_write_dt_2wg_pad(
    float (&dn)[32], uint32_t sTri, uint32_t sBuf, uint8_t* pBuf,
    const float* __restrict__ go, const float (&mu_o)[2], const float (&rs_o)[2],
    bf* __restrict__ dt_out, int Ts_i, const RowSpan64Pad& sp,
    bool okA, bool okB, int nh, int wiw, int lane, int sync_id, int out_sync_id) {
  const int t4 = lane & 3;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  const int Tt = (wiw << 5) + lane;
  const int oth = nh ^ 1;
  float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int ch_base = nh * 64 + 16 * kb;
    uint32_t tk[4];
    ldsm_x4_t(sTri + fm.tile_off(ch_base), tk);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = 2 * kb + (e >> 1), hf = e & 1, ch = nh * 64 + 8 * i + 2 * t4;
      const float2 gm = __ldg(reinterpret_cast<const float2*>(go + ch));
      const float2 tv = (hf ? okB : okA) ? bf2f(tk[e]) : make_float2(0.f, 0.f);
      const float x0 = (tv.x - mu_o[hf]) * rs_o[hf], x1 = (tv.y - mu_o[hf]) * rs_o[hf];
      const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
      dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
      m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
    }
  }
  named_sync(sync_id, 256);
  float* s_red = reinterpret_cast<float*>(pBuf);
  s_red[nh * 512 + Tt * 4 + 0] = m1[0]; s_red[nh * 512 + Tt * 4 + 1] = m1[1];
  s_red[nh * 512 + Tt * 4 + 2] = m2[0]; s_red[nh * 512 + Tt * 4 + 3] = m2[1];
  named_sync(sync_id, 256);
  const float c1[2] = {quad_sum(m1[0] + s_red[oth * 512 + Tt * 4 + 0]) * kInvC,
                       quad_sum(m1[1] + s_red[oth * 512 + Tt * 4 + 1]) * kInvC};
  const float c2[2] = {quad_sum(m2[0] + s_red[oth * 512 + Tt * 4 + 2]) * kInvC,
                       quad_sum(m2[1] + s_red[oth * 512 + Tt * 4 + 3]) * kInvC};
  named_sync(sync_id, 256);
  const StmStageMap32x64 smap = StmStageMap32x64::init(wiw, lane);
  const uint32_t my_stg = sBuf + static_cast<uint32_t>(nh * 8192);
  uint8_t* my_stg_p = pBuf + static_cast<uint32_t>(nh * 8192);
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int ch_base = nh * 64 + 16 * kb;
    uint32_t tk[4];
    ldsm_x4_t(sTri + fm.tile_off(ch_base), tk);
    uint32_t pk[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = 2 * kb + (e >> 1), hf = e & 1;
      if (!(hf ? okB : okA)) { pk[e] = 0u; continue; }
      const float2 tv = bf2f(tk[e]);
      const float x0 = (tv.x - mu_o[hf]) * rs_o[hf], x1 = (tv.y - mu_o[hf]) * rs_o[hf];
      pk[e] = pack2(rs_o[hf] * (dn[4 * i + 2 * hf] - c1[hf] - x0 * c2[hf]),
                    rs_o[hf] * (dn[4 * i + 2 * hf + 1] - c1[hf] - x1 * c2[hf]));
    }
    smap.emit_half(my_stg, kb, pk[0], pk[1], pk[2], pk[3]);
  }
  named_sync(out_sync_id + nh, 128);
  const int tp = sp.tp0 + (smap.rd_seg << 3);
  if (tp < Ts_i) {
    const int base_ch = (wiw << 4) | (lane >> 3);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int ch = base_ch + (q << 2);
      st_g_u4_el(dt_out + static_cast<long>((nh << 6) + ch) * Ts_i + tp,
                 *reinterpret_cast<const uint4*>(my_stg_p + StmStageMap32x64::swz_row_seg(ch, smap.rd_seg)));
    }
  }
}

template <int NTHR, bool EVICT_FIRST = true>
__device__ __forceinline__ void load_plane32_pad_cp(
    uint32_t s_dst, const bf* __restrict__ src, int ch_base, int tp_base, int Ts_i, int tid) {
#pragma unroll 1
  for (int idx = tid; idx < 32 * 8; idx += NTHR) {
    const int ch = idx >> 3, g = idx & 7, tp = tp_base + g * 8;
    const bool ok = (tp < Ts_i);
    const void* gp = src + static_cast<long>(ch_base + ch) * Ts_i + (ok ? tp : 0);
    const uint32_t dp = s_dst + swz128(static_cast<uint32_t>(ch), static_cast<uint32_t>(g) * 16u);
    if constexpr (EVICT_FIRST) cp_async_16b_z_ef(dp, gp, ok);
    else cp_async_16b_z(dp, gp, ok);
  }
}

// Shared B7_alg (2 WGs, -25% FLOPs!) writing dZ_mid -> sXLN[0..16K].
// On entry: sX(16K), sXLN(16K), sW(32K), sD(16K), sA(16K) available.
// On exit: sXLN holds dZ_mid[64, 128] (0 HBM round-trip!), sW/sD/sA/sX free
// (and if DO_PREFETCH_B1, wg=1 has already issued cp.async loads of tri_out->sD and aux->sA!).
template <bool ADD_RES, bool PRESERVE_FP32_RES, bool DO_PREFETCH_B1, bool HAS_GP_B1>
__device__ __forceinline__ void b7alg_stage_2wg(
    uint32_t sX, uint8_t* sx_p, uint32_t sXLN, uint8_t* sxln_p,
    uint32_t sW, uint8_t* sw_p, uint32_t sD, uint32_t sA,
    int L, int Ts_i, int tp_base, const RowSpan64Pad& sp,
    const bf* __restrict__ z_in, const bf* __restrict__ dxg_in,
    const bf* __restrict__ dl_in, const bf* __restrict__ dr_in,
    const bf* __restrict__ planes_in, const bf* __restrict__ dy_in,
    const uint8_t* __restrict__ mask_u8, const bf* __restrict__ w1_in,
    const float* __restrict__ gi_in, const float* __restrict__ bi_in,
    const float* __restrict__ bg_bias_in, float eps_in,
    const bf* __restrict__ tri_out_pf, const bf* __restrict__ aux_b1_pf,
    int tid, int wg, int wiw, int lane, bool okA, bool okB) {
  const int tid_w = tid & 127;
  const int g8 = lane >> 2, t4 = lane & 3;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const uint32_t my_w = sW + static_cast<uint32_t>(wg * 16384);
  const uint32_t my_d = sD + static_cast<uint32_t>(wg * 8192);
  const uint32_t my_a = sA + static_cast<uint32_t>(wg * 8192);
  const int b0 = wg * 4;
  const bf* d_src = (wg == 0) ? dl_in : dr_in;

  load_64x128_pad_cp<256, false>(sX, z_in, sp, L, mask_u8, tid);
  load_w1_b64_gp_split_cp<128>(my_w, w1_in, b0, tid_w);
  load_plane32_pad_cp<128, true>(my_d, d_src, 0, tp_base, Ts_i, tid_w);
  load_plane32_pad_cp<128, false>(my_a, planes_in, b0 * 32, tp_base, Ts_i, tid_w);
  cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  if (wg == 0) {
    ln_row_64_swz_pad(sx_p, sx_p + 8192, sxln_p, sxln_p + 8192, rl, rh, t4, okA, okB, gi_in, bi_in, eps_in);
  }
  fence_proxy_async(); __syncthreads();

  float dxn0[32], dxn1[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) { dxn0[i] = 0.f; dxn1[i] = 0.f; }

#pragma unroll 1
  for (int step = 0; step < 4; ++step) {
    const int b = b0 + step;
    const int sl = step & 1;
    const uint32_t d_cur = my_d + static_cast<uint32_t>(sl * 4096);
    const uint32_t a_cur = my_a + static_cast<uint32_t>(sl * 4096);
    if (step + 1 < 4) {
      load_plane32_pad_cp<128, true>(my_d + static_cast<uint32_t>((sl ^ 1) * 4096), d_src, (step + 1) * 32, tp_base, Ts_i, tid_w);
      load_plane32_pad_cp<128, false>(my_a + static_cast<uint32_t>((sl ^ 1) * 4096), planes_in, (b + 1) * 32, tp_base, Ts_i, tid_w);
      cp_async_commit();
    }
    float gf[16];
    wg_fence();
    mma_ss_n32_c<0, 0, 0>(gf, desc_k128(sXLN), desc_k128(my_w));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 32u), desc_k128(my_w + 32u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 64u), desc_k128(my_w + 64u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 96u), desc_k128(my_w + 96u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8192u), desc_k128(my_w + 4096u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8224u), desc_k128(my_w + 4128u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8256u), desc_k128(my_w + 4160u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8288u), desc_k128(my_w + 4192u));
    wg_commit(); wg_wait<0>(); fence_regs(gf);
    __half2 gf_h[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int ch = b * 32 + 8 * j + 2 * t4;
      const float2 gv_b = bg_bias_in ? __ldg(reinterpret_cast<const float2*>(bg_bias_in + ch)) : make_float2(0.f, 0.f);
      gf_h[2 * j + 0] = __floats2half2_rn(okA ? sigmoid_t(gf[4 * j + 0] + gv_b.x) : 0.f,
                                          okA ? sigmoid_t(gf[4 * j + 1] + gv_b.y) : 0.f);
      gf_h[2 * j + 1] = __floats2half2_rn(okB ? sigmoid_t(gf[4 * j + 2] + gv_b.x) : 0.f,
                                          okB ? sigmoid_t(gf[4 * j + 3] + gv_b.y) : 0.f);
    }
    // B7_alg: dp = d * gf, dg = d * A * (1 - gf) — ZERO pf GEMM (-25% FLOPs)!
    // Pack gf in FP16 (half2, -8 regs) and step kt=0..1 with dg then dp (-4 regs) -> 0 B spills!
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const uint32_t koff = static_cast<uint32_t>(kt * 2048);
      const uint32_t loff = fm.tile_off(kt << 4);
      uint32_t d_in[4];
      ldsm_x4_t(d_cur + loff, d_in);
      {
        uint32_t a_in[4], dg_a[4];
        ldsm_x4_t(a_cur + loff, a_in);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int j = kt * 2 + sub;
          const float2 gA = __half22float2(gf_h[2 * j + 0]);
          const float2 gB = __half22float2(gf_h[2 * j + 1]);
          const float2 da = okA ? bf2f(d_in[2 * sub + 0]) : make_float2(0.f, 0.f);
          const float2 aa = okA ? bf2f(a_in[2 * sub + 0]) : make_float2(0.f, 0.f);
          dg_a[2 * sub + 0] = okA ? pack2(da.x * aa.x * (1.f - gA.x), da.y * aa.y * (1.f - gA.y)) : 0u;
          const float2 db = okB ? bf2f(d_in[2 * sub + 1]) : make_float2(0.f, 0.f);
          const float2 ab = okB ? bf2f(a_in[2 * sub + 1]) : make_float2(0.f, 0.f);
          dg_a[2 * sub + 1] = okB ? pack2(db.x * ab.x * (1.f - gB.x), db.y * ab.y * (1.f - gB.y)) : 0u;
        }
        wg_fence();
        mma_rs_n64_c<1, 1>(dxn0, dg_a, desc_mn128_pad(my_w + koff));
        mma_rs_n64_c<1, 1>(dxn1, dg_a, desc_mn128_pad(my_w + 4096u + koff));
        wg_commit(); wg_wait<0>();
      }
      {
        uint32_t dp_a[4];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int j = kt * 2 + sub;
          const float2 gA = __half22float2(gf_h[2 * j + 0]);
          const float2 gB = __half22float2(gf_h[2 * j + 1]);
          const float2 da = okA ? bf2f(d_in[2 * sub + 0]) : make_float2(0.f, 0.f);
          dp_a[2 * sub + 0] = okA ? pack2(da.x * gA.x, da.y * gA.y) : 0u;
          const float2 db = okB ? bf2f(d_in[2 * sub + 1]) : make_float2(0.f, 0.f);
          dp_a[2 * sub + 1] = okB ? pack2(db.x * gB.x, db.y * gB.y) : 0u;
        }
        wg_fence();
        mma_rs_n64_c<1, 1>(dxn0, dp_a, desc_mn128_pad(my_w + 8192u + koff));
        mma_rs_n64_c<1, 1>(dxn1, dp_a, desc_mn128_pad(my_w + 12288u + koff));
        wg_commit(); wg_wait<0>();
      }
    }
    if (step + 1 < 4) {
      load_w1_b64_gp_split_cp<128>(my_w, w1_in, b + 1, tid_w);
      cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); named_sync(1 + wg, 128);
    }
  }
  __syncthreads();
  // Exact FP32 bank-conflict-free cross-WG reduction of dxn0/dxn1 via sW (32 KiB).
  float* sRed = reinterpret_cast<float*>(sw_p);
  if (wg == 1) {
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      sRed[i * 128 + tid_w] = dxn0[i];
      sRed[(32 + i) * 128 + tid_w] = dxn1[i];
    }
  }
  __syncthreads();
  if (wg == 0) {
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      dxn0[i] += sRed[i * 128 + tid_w];
      dxn1[i] += sRed[(32 + i) * 128 + tid_w];
    }
  }
  __syncthreads();

  if (dxg_in != nullptr) load_64x128_pad_cp<256, true>(sW, dxg_in, sp, L, mask_u8, tid);
  if constexpr (ADD_RES) load_64x128_pad_cp<256, true>(sW + 16384u, dy_in, sp, L, mask_u8, tid);
  if (dxg_in != nullptr || ADD_RES) { cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads(); }

  if constexpr (DO_PREFETCH_B1) {
    if (wg == 1) {
      load_tri_128x64_pad_cp<128, !HAS_GP_B1>(sD, tri_out_pf, tp_base, Ts_i, tid_w);
      load_64x128_pad_cp<128, HAS_GP_B1>(sA, aux_b1_pf, sp, L, mask_u8, tid_w);
      cp_async_commit();
    }
  }

  if (wg == 0) {
    fence_regs(dxn0); fence_regs(dxn1);
    if (dxg_in != nullptr) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        float (&dn)[32] = p ? dxn1 : dxn0;
        const uint32_t dxg_p = sW + static_cast<uint32_t>(p * 8192);
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t gk[4];
          ldsm_x4(dxg_p + swz128(lrow, (2 * kq + lcol8) * 16), gk);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = 2 * kq + (e >> 1), hf = e & 1;
            if (hf ? okB : okA) {
              const float2 gv = bf2f(gk[e]);
              dn[4 * i + 2 * hf] += gv.x; dn[4 * i + 2 * hf + 1] += gv.y;
            }
          }
        }
      }
    }
    float sx[2] = {0.f, 0.f}, qx[2] = {0.f, 0.f};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const uint32_t xp = sX + static_cast<uint32_t>(p * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4];
        ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), xk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int hf = e & 1;
          if (hf ? okB : okA) {
            const float2 v = bf2f(xk[e]);
            sx[hf] += v.x + v.y;
            qx[hf] = fmaf(v.x, v.x, fmaf(v.y, v.y, qx[hf]));
          }
        }
      }
    }
    const float qsx0 = quad_sum(sx[0]), qsx1 = quad_sum(sx[1]);
    const float qqx0 = quad_sum(qx[0]), qqx1 = quad_sum(qx[1]);
    const float mu[2] = {okA ? (qsx0 * kInvC) : 0.f, okB ? (qsx1 * kInvC) : 0.f};
    float var[2] = {okA ? fmaf(qqx0, kInvC, -(mu[0] * mu[0])) : 0.f,
                    okB ? fmaf(qqx1, kInvC, -(mu[1] * mu[1])) : 0.f};
    if (__any_sync(0xffffffffu, (okA && var[0] < 0.01f * mu[0] * mu[0]) || (okB && var[1] < 0.01f * mu[1] * mu[1]))) {
      float vx[2] = {0.f, 0.f};
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint32_t xp = sX + static_cast<uint32_t>(p * 8192);
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t xk[4];
          ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), xk);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int hf = e & 1;
            if (hf ? okB : okA) {
              const float2 v = bf2f(xk[e]);
              const float d0 = v.x - mu[hf], d1 = v.y - mu[hf];
              vx[hf] = fmaf(d0, d0, fmaf(d1, d1, vx[hf]));
            }
          }
        }
      }
      const float qv0 = quad_sum(vx[0]), qv1 = quad_sum(vx[1]);
      var[0] = okA ? (qv0 * kInvC) : 0.f;
      var[1] = okB ? (qv1 * kInvC) : 0.f;
    }
    const float rs[2] = {okA ? rsqrt_approx_f32_p(fmaxf(var[0], 0.f) + eps_in) : 0.f,
                         okB ? rsqrt_approx_f32_p(fmaxf(var[1], 0.f) + eps_in) : 0.f};
    float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      float (&dn)[32] = p ? dxn1 : dxn0;
      const uint32_t xp = sX + static_cast<uint32_t>(p * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4];
        ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), xk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 2 * kq + (e >> 1), hf = e & 1, col = p * 64 + 8 * i + 2 * t4;
          const float2 gm = __ldg(reinterpret_cast<const float2*>(gi_in + col));
          const float2 v = (hf ? okB : okA) ? bf2f(xk[e]) : make_float2(0.f, 0.f);
          const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
          const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
          dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
          m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
        }
      }
    }
    const float c1[2] = {quad_sum(m1[0]) * kInvC, quad_sum(m1[1]) * kInvC};
    const float c2[2] = {quad_sum(m2[0]) * kInvC, quad_sum(m2[1]) * kInvC};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      float (&dn)[32] = p ? dxn1 : dxn0;
      const uint32_t xp = sX + static_cast<uint32_t>(p * 8192);
      const uint32_t xln_p = sXLN + static_cast<uint32_t>(p * 8192);
      const uint32_t dy_p = sW + 16384u + static_cast<uint32_t>(p * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4], yk[4], out4[4];
        const uint32_t off = swz128(lrow, (2 * kq + lcol8) * 16);
        ldsm_x4(xp + off, xk);
        if constexpr (ADD_RES) ldsm_x4(dy_p + off, yk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 2 * kq + (e >> 1), hf = e & 1;
          if (!(hf ? okB : okA)) { out4[e] = 0u; continue; }
          const float2 v = bf2f(xk[e]);
          const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
          const float o0 = rs[hf] * (dn[4 * i + 2 * hf] - c1[hf] - x0 * c2[hf]);
          const float o1 = rs[hf] * (dn[4 * i + 2 * hf + 1] - c1[hf] - x1 * c2[hf]);
          if constexpr (ADD_RES) {
            const float2 rv = bf2f(yk[e]);
            if constexpr (PRESERVE_FP32_RES) out4[e] = pack2(o0 + rv.x, o1 + rv.y);
            else out4[e] = pack2(bf16_rn(o0) + rv.x, bf16_rn(o1) + rv.y);
          } else out4[e] = pack2(o0, o1);
        }
        stsm_x4(xln_p + off, out4[0], out4[1], out4[2], out4[3]);
      }
    }
  }
  if constexpr (DO_PREFETCH_B1) {
    if (wg == 1) cp_async_wait<0>();
    fence_proxy_async();
  }
  __syncthreads();
}

// B1 Stage (recompute, zero extra VRAM): sXLN=dy, sD=tri, sA=z_in, sX=free, sW=free.
// Keeps wo resident in sW[32K] across accP -> dn (zero reload!).
template <bool HAS_DROP>
__device__ __forceinline__ void b1_recomp_stage_2wg(
    uint32_t sX, uint8_t* sx_p, uint32_t sXLN, uint32_t sW, uint32_t sD, uint32_t sA,
    int L, int Ts_i, const RowSpan64Pad& sp,
    const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ wo, const bf* __restrict__ wgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    float eps_in, float eps_out,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ dt_out, bf* __restrict__ dxg_out,
    int tid, int wg, int wiw, int lane, bool okA, bool okB) {
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const uint32_t w_nh = static_cast<uint32_t>(wg * 8192);
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  uint8_t* sa_p = sx_p + (sA - sX);

  load_w128_cp<256>(sW, wgo, tid);
  cp_async_commit();
  float mu_o[2], rs_o[2];
  ln_tri_stats_only_pad(sD, wiw, lane, eps_out, okA, okB, mu_o, rs_o);
  if (wg == 0) {
    ln_row_64_swz_pad(sa_p, sa_p + 8192, sx_p, sx_p + 8192, rl, rh, t4, okA, okB, gi, bi, eps_in);
  }
  cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  float accG[32];
  wg_fence();
  mma_ss_n64_c<0, 0, 0>(accG, desc_k128(sX), desc_k128(sW + w_nh));
#pragma unroll
  for (int kb = 1; kb < 8; ++kb) {
    mma_ss_n64_c<0, 0, 1>(accG, desc_k128(sX + (kb >> 2) * 8192 + (kb & 3) * 32),
                          desc_k128(sW + w_nh + (kb >> 2) * 16384 + (kb & 3) * 32));
  }
  wg_commit(); wg_wait<0>(); fence_regs(accG); __syncthreads();

  load_w128_cp<256>(sW, wo, tid);
  cp_async_commit();
  uint32_t g_pk[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = wg * 64 + 8 * i + 2 * t4;
    const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
    g_pk[2 * i + 0] = okA ? pack2(sigmoid_t(accG[4 * i + 0] + bgv.x), sigmoid_t(accG[4 * i + 1] + bgv.y)) : 0u;
    g_pk[2 * i + 1] = okB ? pack2(sigmoid_t(accG[4 * i + 2] + bgv.x), sigmoid_t(accG[4 * i + 3] + bgv.y)) : 0u;
  }
  if (wg == 0) {
    float md[2], rd[2];
    ln_tri_64_to_row_pad<false>(sD, sX, go, bo_ln, wiw, lane, eps_out, okA, okB, md, rd, 1);
  }
  cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  float accP[32];
  wg_fence();
  mma_ss_n64_c<0, 0, 0>(accP, desc_k128(sX), desc_k128(sW + w_nh));
#pragma unroll
  for (int kb = 1; kb < 8; ++kb) {
    mma_ss_n64_c<0, 0, 1>(accP, desc_k128(sX + (kb >> 2) * 8192 + (kb & 3) * 32),
                          desc_k128(sW + w_nh + (kb >> 2) * 16384 + (kb & 3) * 32));
  }
  wg_commit(); wg_wait<0>(); fence_regs(accP);

  const int jA = sp.j_of(rl), jB = sp.j_of(rh);
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    const uint32_t loc = w_nh + swz128(lrow, (2 * kq + lcol8) * 16);
    uint32_t y4[4];
    ldsm_x4(sXLN + loc, y4);
    uint32_t dp4[4], dg4[4];
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int i = 2 * kq + sub, col = wg * 64 + 8 * i + 2 * t4;
      const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
      const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jA * kC + col) : 0u;
      const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jB * kC + col) : 0u;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int e = 2 * sub + hf;
        if (!(hf ? okB : okA)) { dp4[e] = 0u; dg4[e] = 0u; continue; }
        const float2 yv = bf2f(y4[e]);
        float dy0 = yv.x, dy1 = yv.y;
        if constexpr (HAS_DROP) {
          const uint16_t k2 = hf ? k2B : k2A;
          dy0 = apply_drop_f32(dy0, static_cast<uint8_t>(k2 & 0xffu), kr);
          dy1 = apply_drop_f32(dy1, static_cast<uint8_t>(k2 >> 8), kr);
        }
        const float2 gv = bf2f(g_pk[2 * i + hf]);
        const float2 pv = bf2f(pack2(accP[4 * i + 2 * hf] + bov.x, accP[4 * i + 2 * hf + 1] + bov.y));
        dp4[e] = pack2(dy0 * gv.x, dy1 * gv.y);
        dg4[e] = pack2(dy0 * pv.x * gv.x * (1.f - gv.x), dy1 * pv.y * gv.y * (1.f - gv.y));
      }
    }
    __syncwarp();
    stsm_x4(sXLN + loc, dp4[0], dp4[1], dp4[2], dp4[3]);
    stsm_x4(sA + loc, dg4[0], dg4[1], dg4[2], dg4[3]);
  }
  fence_proxy_async(); __syncthreads();

  // dn = dp @ Wo^T (wo stays HOT in sW[32K] — zero reload!)
  {
    float dn[32];
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(dn, desc_k128(sXLN), desc_mn128_pad(sW + static_cast<uint32_t>(wg * 16384), 16u));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 1, 1>(dn, desc_k128(sXLN + (kb >> 2) * 8192 + (kb & 3) * 32),
                            desc_mn128_pad(sW + static_cast<uint32_t>(wg * 16384) + kb * 2048, 16u));
    }
    wg_commit(); wg_wait<0>(); fence_regs(dn);
    b1_ln_out_bwd_write_dt_2wg_pad(dn, sD, sX, sx_p, go, mu_o, rs_o,
                                   dt_out, Ts_i, sp, okA, okB, wg, wiw, lane, 1, 2);
  }
  __syncthreads();
  load_w128_cp<256>(sW, wgo, tid);
  cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  float dxg[32];
  wg_fence();
  mma_ss_n64_c<0, 1, 0>(dxg, desc_k128(sA), desc_mn128_pad(sW + static_cast<uint32_t>(wg * 16384), 16u));
#pragma unroll
  for (int kb = 1; kb < 8; ++kb) {
    mma_ss_n64_c<0, 1, 1>(dxg, desc_k128(sA + (kb >> 2) * 8192 + (kb & 3) * 32),
                          desc_mn128_pad(sW + static_cast<uint32_t>(wg * 16384) + kb * 2048, 16u));
  }
  wg_commit(); wg_wait<0>(); fence_regs(dxg);
  __syncthreads();
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    stsm_x4(sX + w_nh + swz128(lrow, (2 * kq + lcol8) * 16),
            pack2(dxg[8 * kq + 0], dxg[8 * kq + 1]), pack2(dxg[8 * kq + 2], dxg[8 * kq + 3]),
            pack2(dxg[8 * kq + 4], dxg[8 * kq + 5]), pack2(dxg[8 * kq + 6], dxg[8 * kq + 7]));
  }
  __syncthreads();
  store_64x128_pad_swz<256, true, false>(dxg_out, sx_p, sx_p + 8192, sp, L, tid);
}

#endif  // __CUDA_ARCH__ >= 900

// -----------------------------------------------------------------------------
// 1. SEAM1-PAD (sm_90a): K3_out -> K1_in (BT=64, 2 WGs, 2 CTAs/SM, 89 KiB)
// -----------------------------------------------------------------------------
namespace s1_pad90 {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_Z0 = BT * kC * 2;        // 16,384 (z_0 raw -> Z_mid -> LN(Z_mid))
constexpr int SMEM_Z1 = BT * kC * 2;        // 16,384 (LN(z_0) -> sW1_wg0[0])
constexpr int SMEM_TRI = kC * BT * 2;       // 16,384 (tri -> LN(tri) -> sW1_wg0[1])
constexpr int SMEM_W = kC * kC * 2;         // 32,768 (Wgo -> Wo -> GP staging -> sW1_wg1[0..1])
constexpr int SMEM_STG = 2 * 4096;          //  8,192 (k1_epi_write_b_pad per-WG staging)
constexpr int SMEM = 1024 + SMEM_Z0 + SMEM_Z1 + SMEM_TRI + SMEM_W + SMEM_STG;  // 91,136 B (89 KiB)
static_assert(SMEM <= kMax2CtaSmem, "SEAM1-PAD sm90a fits 2 CTAs/SM");
}  // namespace s1_pad90

template <bool ADD_RES, bool HAS_DROP, bool WRITE_Z_MID, bool WRITE_GP>
__global__ void __launch_bounds__(s1_pad90::NTHR, 2)
tc2_wf90_seam1_pad_k3_k1(
    int L, int Ls, int Ts_i, int nchunks_64,
    float eps_in_o, float eps_out_o, float eps_in_n, FastDiv fdLs,
    const bf* __restrict__ tri, const bf* __restrict__ z_0,
    const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ wo_o, const bf* __restrict__ wgo_o,
    const float* __restrict__ gi_o, const float* __restrict__ bi_o,
    const float* __restrict__ go_o, const float* __restrict__ bo_ln_o,
    const float* __restrict__ bo_bias_o, const float* __restrict__ bgo_bias_o,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ z_mid_out, bf* __restrict__ g_out_cache, bf* __restrict__ y_proj_cache,
    const bf* __restrict__ w1_n, const float* __restrict__ gi_n, const float* __restrict__ bi_n,
    const float* __restrict__ bg_bias_n, const float* __restrict__ bp_bias_n,
    bf* __restrict__ planes_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  using namespace s1_pad90;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_64) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sZ0 = base;
  const uint32_t sZ1 = sZ0 + SMEM_Z0;
  const uint32_t sTri = sZ1 + SMEM_Z1;
  const uint32_t sW = sTri + SMEM_TRI;
  const uint32_t sStg = sW + SMEM_W;
  uint8_t* sz0_p = raw;
  uint8_t* sz1_p = raw + (sZ1 - base);
  uint8_t* sw_p = raw + (sW - base);
  uint8_t* sstg_p = raw + (sStg - base);

  const int tid = threadIdx.x, wg = tid >> 7, tid_w = tid & 127;
  const int wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const uint32_t w_nh = static_cast<uint32_t>(wg * 8192);
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  const int tp0 = tile * BT;
  const RowSpan64Pad sp = RowSpan64Pad::make(tp0, Ts_i, L, Ls, mask_u8, fdLs);
  const bool okA = sp.live(rl, L, mask_u8);
  const bool okB = sp.live(rh, L, mask_u8);
  constexpr bool EVICT_TRI = !WRITE_Z_MID && !WRITE_GP;

  // Phase 1: TM_out K3 (sZ0 keeps raw z_0 intact — ZERO reload for ADD_RES!)
  load_64x128_pad_cp<NTHR, EVICT_TRI>(sZ0, z_0, sp, L, mask_u8, tid);
  load_tri_128x64_pad_cp<NTHR, EVICT_TRI>(sTri, tri, tp0, Ts_i, tid);
  load_w128_cp<NTHR>(sW, wgo_o, tid);
  cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  if (wg == 0) {
    ln_row_64_swz_pad(sz0_p, sz0_p + 8192, sz1_p, sz1_p + 8192, rl, rh, t4, okA, okB, gi_o, bi_o, eps_in_o);
  } else {
    float mu_d[2], rs_d[2];
    ln_tri_64_to_row_pad<true>(sTri, sTri, go_o, bo_ln_o, wiw, lane, eps_out_o, okA, okB, mu_d, rs_d, 2);
  }
  fence_proxy_async(); __syncthreads();

  float accG[32];
  wg_fence();
  mma_ss_n64_c<0, 0, 0>(accG, desc_k128(sZ1), desc_k128(sW + w_nh));
#pragma unroll
  for (int kb = 1; kb < 8; ++kb) {
    mma_ss_n64_c<0, 0, 1>(accG, desc_k128(sZ1 + (kb >> 2) * 8192 + (kb & 3) * 32),
                          desc_k128(sW + w_nh + (kb >> 2) * 16384 + (kb & 3) * 32));
  }
  wg_commit(); wg_wait<0>(); fence_regs(accG); __syncthreads();

  load_w128_cp<NTHR>(sW, wo_o, tid);
  cp_async_commit();
  uint32_t g_pk[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = wg * 64 + 8 * i + 2 * t4;
    const float2 bgv = bgo_bias_o ? __ldg(reinterpret_cast<const float2*>(bgo_bias_o + col)) : make_float2(0.f, 0.f);
    g_pk[2 * i + 0] = okA ? pack2(sigmoid_t(accG[4 * i + 0] + bgv.x), sigmoid_t(accG[4 * i + 1] + bgv.y)) : 0u;
    g_pk[2 * i + 1] = okB ? pack2(sigmoid_t(accG[4 * i + 2] + bgv.x), sigmoid_t(accG[4 * i + 3] + bgv.y)) : 0u;
  }
  cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  float accP[32];
  wg_fence();
  mma_ss_n64_c<0, 0, 0>(accP, desc_k128(sTri), desc_k128(sW + w_nh));
#pragma unroll
  for (int kb = 1; kb < 8; ++kb) {
    mma_ss_n64_c<0, 0, 1>(accP, desc_k128(sTri + (kb >> 2) * 8192 + (kb & 3) * 32),
                          desc_k128(sW + w_nh + (kb >> 2) * 16384 + (kb & 3) * 32));
  }
  wg_commit(); wg_wait<0>(); fence_regs(accP); __syncthreads();

  if constexpr (WRITE_GP) {
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      stsm_x4(sW + w_nh + swz128(lrow, (2 * kq + lcol8) * 16),
              g_pk[4 * kq + 0], g_pk[4 * kq + 1], g_pk[4 * kq + 2], g_pk[4 * kq + 3]);
    }
  }
  const int jA = sp.j_of(rl), jB = sp.j_of(rh);
  uint32_t o4_reg[4][4];
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    const uint32_t loc = w_nh + swz128(lrow, (2 * kq + lcol8) * 16);
    uint32_t z4[4], p4[4];
    if constexpr (ADD_RES) ldsm_x4(sZ0 + loc, z4);
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int i = 2 * kq + sub, col = wg * 64 + 8 * i + 2 * t4;
      const float2 bov = bo_bias_o ? __ldg(reinterpret_cast<const float2*>(bo_bias_o + col)) : make_float2(0.f, 0.f);
      const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jA * kC + col) : 0u;
      const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jB * kC + col) : 0u;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int e = 2 * sub + hf;
        if (!(hf ? okB : okA)) { o4_reg[kq][e] = 0u; p4[e] = 0u; continue; }
        const uint32_t pv = pack2(accP[4 * i + 2 * hf] + bov.x, accP[4 * i + 2 * hf + 1] + bov.y);
        p4[e] = pv;
        uint32_t opk = mul_bf16x2_rn(pv, g_pk[2 * i + hf]);
        if constexpr (HAS_DROP) {
          const float2 ov = bf2f(opk);
          const uint16_t k2 = hf ? k2B : k2A;
          opk = pack2(apply_drop_f32(ov.x, static_cast<uint8_t>(k2 & 0xffu), kr),
                      apply_drop_f32(ov.y, static_cast<uint8_t>(k2 >> 8), kr));
        }
        if constexpr (ADD_RES) opk = add_bf16x2_fma(opk, z4[e]);
        o4_reg[kq][e] = opk;
      }
    }
    if constexpr (WRITE_GP) stsm_x4(sW + 16384u + loc, p4[0], p4[1], p4[2], p4[3]);
  }
  __syncthreads();
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    stsm_x4(sZ0 + w_nh + swz128(lrow, (2 * kq + lcol8) * 16),
            o4_reg[kq][0], o4_reg[kq][1], o4_reg[kq][2], o4_reg[kq][3]);
  }
  __syncthreads();
  if constexpr (WRITE_Z_MID) {
    // Keep Z_mid hot in L2 for TM_in K3 when rec0/!WRITE_GP!
    store_64x128_pad_swz<NTHR, !WRITE_GP, WRITE_GP>(z_mid_out, sz0_p, sz0_p + 8192, sp, L, tid);
  }
  if constexpr (WRITE_GP) {
    store_64x128_pad_swz<NTHR, false, true>(g_out_cache, sw_p, sw_p + 8192, sp, L, tid);
    store_64x128_pad_swz<NTHR, false, true>(y_proj_cache, sw_p + 16384u, sw_p + 24576u, sp, L, tid);
  }
  if constexpr (WRITE_Z_MID || WRITE_GP) __syncthreads();

  // Phase 2: TM_in K1 (Z_mid stays in sZ0 -> LN_in in-place; BOTH WGs compute 4 blocks each!)
  load_w1_b64_cp<NTHR>(sZ1, w1_n, 0, tid);
  load_w1_b64_cp<NTHR>(sW, w1_n, 1, tid);
  cp_async_commit();
  if (wg == 0) {
    ln_row_64_swz_pad(sz0_p, sz0_p + 8192, sz0_p, sz0_p + 8192, rl, rh, t4, okA, okB, gi_n, bi_n, eps_in_n);
  }
  cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  const uint32_t my_stg = sStg + static_cast<uint32_t>(wg * 4096);
  uint8_t* my_stg_p = sstg_p + static_cast<uint32_t>(wg * 4096);
  const uint32_t w1_s0 = (wg == 0) ? sZ1 : sW;
  const uint32_t w1_s1 = (wg == 0) ? sTri : (sW + 16384u);

#pragma unroll 1
  for (int step = 0; step < 4; ++step) {
    const int b = step * 2 + wg;
    const int sl = step & 1;
    const uint32_t w_cur = sl ? w1_s1 : w1_s0;
    const uint32_t w_nxt = sl ? w1_s0 : w1_s1;
    if (step + 1 < 4) {
      load_w1_b64_cp<128>(w_nxt, w1_n, b + 2, tid_w);
      cp_async_commit();
    }
    float acc[32];
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(acc, desc_k128(sZ0), desc_k128(w_cur));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 0, 1>(acc, desc_k128(sZ0 + (kb >> 2) * 8192 + (kb & 3) * 32),
                            desc_k128(w_cur + (kb >> 2) * 8192 + (kb & 3) * 32));
    }
    wg_commit(); wg_wait<0>(); fence_regs(acc);
    k1_epi_write_b_pad(my_stg, my_stg_p, planes_out, Ts_i, b, acc, bg_bias_n, bp_bias_n,
                       okA, okB, sp, wg, wiw, lane, 1, false);
    if (step + 1 < 4) {
      cp_async_wait<0>(); fence_proxy_async(); named_sync(1 + wg, 128);
    }
  }
#endif
}

// -----------------------------------------------------------------------------
// 2. SEAM1-BWD-PAD (sm_90a): B7_alg_in -> B1_out (BT=64, 2 WGs, 2 CTAs/SM, 97 KiB)
// -----------------------------------------------------------------------------
namespace s1b_pad90 {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_X = BT * kC * 2;        // 16,384
constexpr int SMEM_XLN = BT * kC * 2;      // 16,384 (LN(z2) -> dZ_mid -> B1 dy)
constexpr int SMEM_W = kC * kC * 2;        // 32,768 (W1[2] -> sRed[32K] -> dxg+dy -> Wo/Wgo)
constexpr int SMEM_D = 2 * 8192;           // 16,384 (dl/dr[2x4K] -> tri_out[16K])
constexpr int SMEM_A = 2 * 8192;           // 16,384 (planes[2x4K] -> g_out_c/z1_in -> dg)
constexpr int SMEM = 1024 + SMEM_X + SMEM_XLN + SMEM_W + SMEM_D + SMEM_A;  // 99,328 B (97 KiB)
static_assert(SMEM <= kMax2CtaSmem, "SEAM1-BWD-PAD sm90a fits 2 CTAs/SM");
}  // namespace s1b_pad90

template <bool HAS_GP, bool HAS_DROP, bool ADD_RES, bool PRESERVE_FP32_RES>
__global__ void __launch_bounds__(s1b_pad90::NTHR, 2)
tc2_wf90_seam1_pad_b7alg_b1(
    int L, int Ls, int Ts_i, int nchunks_64,
    float eps_in_i, float eps_in_o, float eps_out_o, FastDiv fdLs,
    const bf* __restrict__ z2_in, const bf* dxg_in,
    const bf* __restrict__ dl_in, const bf* __restrict__ dr_in,
    const bf* __restrict__ planes_in, const bf* __restrict__ dy_in,
    const uint8_t* __restrict__ mask_u8, const bf* __restrict__ w1_in,
    const float* __restrict__ gi_i, const float* __restrict__ bi_i,
    const float* __restrict__ bg_bias_i,
    const bf* __restrict__ z1_in, const bf* __restrict__ tri_out,
    const bf* __restrict__ g_out_cache, const bf* __restrict__ y_proj_cache,
    const bf* __restrict__ wo_o, const bf* __restrict__ wgo_o,
    const float* __restrict__ gi_o, const float* __restrict__ bi_o,
    const float* __restrict__ go_o, const float* __restrict__ bo_ln_o,
    const float* __restrict__ bo_bias_o, const float* __restrict__ bgo_bias_o,
    const uint8_t* __restrict__ keep0_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ dz_mid_out, bf* __restrict__ dt_out, bf* dxg_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  using namespace s1b_pad90;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_64) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sX = base;
  const uint32_t sXLN = sX + SMEM_X;
  const uint32_t sW = sXLN + SMEM_XLN;
  const uint32_t sD = sW + SMEM_W;
  const uint32_t sA = sD + SMEM_D;
  uint8_t* sx_p = raw;
  uint8_t* sxln_p = raw + (sXLN - base);
  uint8_t* sw_p = raw + (sW - base);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const int tp0 = tile * BT;
  const RowSpan64Pad sp = RowSpan64Pad::make(tp0, Ts_i, L, Ls, mask_u8, fdLs);
  const bool okA = sp.live(rl, L, mask_u8);
  const bool okB = sp.live(rh, L, mask_u8);

  const bf* aux_pf = HAS_GP ? g_out_cache : z1_in;
  b7alg_stage_2wg<ADD_RES, PRESERVE_FP32_RES, true, HAS_GP>(
      sX, sx_p, sXLN, sxln_p, sW, sw_p, sD, sA,
      L, Ts_i, tp0, sp, z2_in, dxg_in, dl_in, dr_in, planes_in, dy_in,
      mask_u8, w1_in, gi_i, bi_i, bg_bias_i, eps_in_i,
      tri_out, aux_pf, tid, wg, wiw, lane, okA, okB);

  if (dz_mid_out != nullptr) {
    // Keep dZ_mid hot in L2 for TM_out B7_alg residual addition!
    store_64x128_pad_swz<NTHR, true, false>(dz_mid_out, sxln_p, sxln_p + 8192, sp, L, tid);
    if constexpr (!HAS_GP) __syncthreads();
  }

  if constexpr (HAS_GP) {
    // Stage 2 (cached B1): sXLN=dZ_mid, sD=tri_out, sA=g_out_cache; load y_proj_cache -> sX!
    const uint32_t w_nh = static_cast<uint32_t>(wg * 8192);
    const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
    load_64x128_pad_cp<NTHR, true>(sX, y_proj_cache, sp, L, mask_u8, tid);
    cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

    const int jA = sp.j_of(rl), jB = sp.j_of(rh);
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      const uint32_t off = w_nh + swz128(lrow, (2 * kq + lcol8) * 16);
      uint32_t g4[4], p4[4], y4[4], dp4[4], dg4[4];
      ldsm_x4(sA + off, g4);
      ldsm_x4(sX + off, p4);
      ldsm_x4(sXLN + off, y4);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int i = 2 * kq + sub, col = wg * 64 + 8 * i + 2 * t4;
        const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep0_u8 + jA * kC + col) : 0u;
        const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep0_u8 + jB * kC + col) : 0u;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int e = 2 * sub + hf;
          if (!(hf ? okB : okA)) { dp4[e] = 0u; dg4[e] = 0u; continue; }
          const float2 yv = bf2f(y4[e]);
          float dy0 = yv.x, dy1 = yv.y;
          if constexpr (HAS_DROP) {
            const uint16_t k2 = hf ? k2B : k2A;
            dy0 = apply_drop_f32(dy0, static_cast<uint8_t>(k2 & 0xffu), kr);
            dy1 = apply_drop_f32(dy1, static_cast<uint8_t>(k2 >> 8), kr);
          }
          const float2 gv = bf2f(g4[e]), pv = bf2f(p4[e]);
          dp4[e] = pack2(dy0 * gv.x, dy1 * gv.y);
          dg4[e] = pack2(dy0 * pv.x * gv.x * (1.f - gv.x), dy1 * pv.y * gv.y * (1.f - gv.y));
        }
      }
      __syncwarp();
      stsm_x4(sXLN + off, dp4[0], dp4[1], dp4[2], dp4[3]);
      stsm_x4(sX + off, dg4[0], dg4[1], dg4[2], dg4[3]);
    }
    load_w128_cp<NTHR>(sW, wo_o, tid);
    cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

    {
      float dn[32];
      wg_fence();
      mma_ss_n64_c<0, 1, 0>(dn, desc_k128(sXLN), desc_mn128_pad(sW + static_cast<uint32_t>(wg * 16384), 16u));
#pragma unroll
      for (int kb = 1; kb < 8; ++kb) {
        mma_ss_n64_c<0, 1, 1>(dn, desc_k128(sXLN + (kb >> 2) * 8192 + (kb & 3) * 32),
                              desc_mn128_pad(sW + static_cast<uint32_t>(wg * 16384) + kb * 2048, 16u));
      }
      wg_commit();
      float mu_o[2], rs_o[2];
      ln_tri_stats_only_pad(sD, wiw, lane, eps_out_o, okA, okB, mu_o, rs_o);
      wg_wait<0>(); fence_regs(dn);
      b1_ln_out_bwd_write_dt_2wg_pad(dn, sD, sXLN, sxln_p, go_o, mu_o, rs_o,
                                     dt_out, Ts_i, sp, okA, okB, wg, wiw, lane, 1, 2);
    }
    __syncthreads();
    load_w128_cp<NTHR>(sW, wgo_o, tid);
    cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

    float dxg[32];
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(dxg, desc_k128(sX), desc_mn128_pad(sW + static_cast<uint32_t>(wg * 16384), 16u));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 1, 1>(dxg, desc_k128(sX + (kb >> 2) * 8192 + (kb & 3) * 32),
                            desc_mn128_pad(sW + static_cast<uint32_t>(wg * 16384) + kb * 2048, 16u));
    }
    wg_commit(); wg_wait<0>(); fence_regs(dxg);
    __syncthreads();
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      stsm_x4(sX + w_nh + swz128(lrow, (2 * kq + lcol8) * 16),
              pack2(dxg[8 * kq + 0], dxg[8 * kq + 1]), pack2(dxg[8 * kq + 2], dxg[8 * kq + 3]),
              pack2(dxg[8 * kq + 4], dxg[8 * kq + 5]), pack2(dxg[8 * kq + 6], dxg[8 * kq + 7]));
    }
    __syncthreads();
    store_64x128_pad_swz<NTHR, true, false>(dxg_out, sx_p, sx_p + 8192, sp, L, tid);
  } else {
    b1_recomp_stage_2wg<HAS_DROP>(
        sX, sx_p, sXLN, sW, sD, sA, L, Ts_i, sp, mask_u8,
        wo_o, wgo_o, gi_o, bi_o, go_o, bo_ln_o, bo_bias_o, bgo_bias_o,
        eps_in_o, eps_out_o, keep0_u8, kr_ptr, dt_out, dxg_out,
        tid, wg, wiw, lane, okA, okB);
  }
#endif
}

// -----------------------------------------------------------------------------
// 3. B1-RECOMP-2WG-2CTA (zero-extra-tape standalone B1 for TM_in when HAS_GP=false)
// -----------------------------------------------------------------------------
template <bool HAS_DROP>
__global__ void __launch_bounds__(s1b_pad90::NTHR, 2)
tc2_wf90_b1_recomp_2wg_2cta(
    int L, int Ls, int Ts_i, int nchunks_64,
    float eps_in, float eps_out, FastDiv fdLs,
    const bf* __restrict__ z_in, const bf* __restrict__ tri, const bf* __restrict__ dy,
    const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ wo, const bf* __restrict__ wgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ dt_out, bf* __restrict__ dxg_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  using namespace s1b_pad90;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_64) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sX = base;
  const uint32_t sXLN = sX + SMEM_X;
  const uint32_t sW = sXLN + SMEM_XLN;
  const uint32_t sD = sW + SMEM_W;
  const uint32_t sA = sD + SMEM_D;
  uint8_t* sx_p = raw;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const int tp0 = tile * BT;
  const RowSpan64Pad sp = RowSpan64Pad::make(tp0, Ts_i, L, Ls, mask_u8, fdLs);
  const bool okA = sp.live(rl, L, mask_u8);
  const bool okB = sp.live(rh, L, mask_u8);

  load_64x128_pad_cp<NTHR, true>(sXLN, dy, sp, L, mask_u8, tid);
  load_tri_128x64_pad_cp<NTHR, false>(sD, tri, tp0, Ts_i, tid);
  load_64x128_pad_cp<NTHR, false>(sA, z_in, sp, L, mask_u8, tid);
  cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  b1_recomp_stage_2wg<HAS_DROP>(
      sX, sx_p, sXLN, sW, sD, sA, L, Ts_i, sp, mask_u8,
      wo, wgo, gi, bi, go, bo_ln, bo_bias, bgo_bias,
      eps_in, eps_out, keep_u8, kr_ptr, dt_out, dxg_out,
      tid, wg, wiw, lane, okA, okB);
#endif
}

// -----------------------------------------------------------------------------
// 4. B7-ALG-PAD-2WG (2 WGs, 2 CTAs/SM, -25% B7 FLOPs — replaces 1-WG b7_bm64!)
// -----------------------------------------------------------------------------
template <bool ADD_RES, bool PRESERVE_FP32_RES>
__global__ void __launch_bounds__(s1b_pad90::NTHR, 2)
tc2_wf90_b7alg_pad_2wg(
    int L, int Ls, int Ts_i, int nchunks_64,
    float eps_in, FastDiv fdLs,
    const bf* __restrict__ z_in, const bf* __restrict__ dxg_in,
    const bf* __restrict__ dl_in, const bf* __restrict__ dr_in,
    const bf* __restrict__ planes_in, const bf* __restrict__ dy_in,
    const uint8_t* __restrict__ mask_u8, const bf* __restrict__ w1_in,
    const float* __restrict__ gi_in, const float* __restrict__ bi_in,
    const float* __restrict__ bg_bias_in, bf* __restrict__ dx_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  using namespace s1b_pad90;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_64) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sX = base;
  const uint32_t sXLN = sX + SMEM_X;
  const uint32_t sW = sXLN + SMEM_XLN;
  const uint32_t sD = sW + SMEM_W;
  const uint32_t sA = sD + SMEM_D;
  uint8_t* sx_p = raw;
  uint8_t* sxln_p = raw + (sXLN - base);
  uint8_t* sw_p = raw + (sW - base);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const int tp0 = tile * BT;
  const RowSpan64Pad sp = RowSpan64Pad::make(tp0, Ts_i, L, Ls, mask_u8, fdLs);
  const bool okA = sp.live(rl, L, mask_u8);
  const bool okB = sp.live(rh, L, mask_u8);

  b7alg_stage_2wg<ADD_RES, PRESERVE_FP32_RES, false, false>(
      sX, sx_p, sXLN, sxln_p, sW, sw_p, sD, sA,
      L, Ts_i, tp0, sp, z_in, dxg_in, dl_in, dr_in, planes_in, dy_in,
      mask_u8, w1_in, gi_in, bi_in, bg_bias_in, eps_in,
      nullptr, nullptr, tid, wg, wiw, lane, okA, okB);

  store_64x128_pad_swz<NTHR, false, true>(dx_out, sxln_p, sxln_p + 8192, sp, L, tid);
#endif
}

}  // namespace tc2_w5_fuse_sm90
