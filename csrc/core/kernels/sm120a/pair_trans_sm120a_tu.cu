// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Native SRAM-fused 1-bit-mask PairTransition (C_z=128, H=512, dX-only bwd)
// for Blackwell (sm_120a), Ada (sm_89), and Ampere (sm_86, sm_80).
//
// Weight slab sublayer layout (256-byte aligned, matching tc2_weight_layout.hpp:
// PairTransSublayerLayout & weight_pack_tu.cu:pack_aux_sublayers raw copy-through
// in Haiku [in, out] order — distinct from FoldJet [out, in] TriMul/TriAttn views):
//   +0x00000: ln_scale[128] f32 + ln_offset[128] f32  (1,024 B)
//   +0x00400: w1[128, 512] bf16 row-major             (131,072 B)
//   +0x20400: b1[512] f32                             (2,048 B)
//   +0x20c00: w2[512, 128] bf16 row-major             (131,072 B)
//   +0x40c00: b2[128] f32                             (512 B)
//   Total: 265,728 B (0x40e00).
//
// Design highlights (W4-6 exact-BF16 optimization):
// - Bit-exact BF16 hardware ALU (`cvt.rn.bf16x2.f32`, `add.rn.bf16x2`,
//   `max.bf16x2`, branchless `(h16 - 1u) < 0x7f80u` ReLU>0 check — 0/65536 diffs).
// - Specialized `SKIP_OUT=1` (`r1f` replay) kernel with zero `sW2`/zero `acc_y`,
//   double-buffered `sW1` or `128x64` tiles, `SPLIT_H=2` for small/mid `L`, and
//   optional coalesced SMEM-staged `uint4` 1-bit mask stores (8x fewer L2 sectors).
// - Coalesced 16-byte `uint4` forward epilogue (via dead `sX` SMEM) & half-warp
//   coalesced `uint4` LayerNorm backward (`hw_mask`-safe) with hoisted `__ldg`
//   mask loads and zero-division `HAS_SEQ_MASK=false` fast paths.
// - Wave-tail-eliminating `EVEN_SPLIT` 16-row warp scheduling on `r0` (small `L`),
//   double-buffered `64x32` (`MIN_BLOCKS=2`) for `L in [240, 288]` (fixes `L=256`
//   bwd dispatch!), and streaming `.cs` L2 hint on large write-only outputs.
// - Pure mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 + ldmatrix.x4
//   with XOR-swizzled 128B/256B SMEM, 0 B stack / 0 B spills across
//   sm_80/86/89/120a, <=48 KiB SMEM, zero cudaMalloc, 100% CMDBUF=1 capture-safe.

#include "afm_env.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
#include <cuda.h>
#include <cudaTypedefs.h>
extern "C" __attribute__((weak)) int tc2_sm120a_bw_tma_enabled() noexcept;
#endif

#include <atomic>
#include <cstdlib>
#include <mutex>

#include "abi/tc2_arch_ops.h"
#include "abi/tc2_weights_abi.h"

namespace tc2::trunk {
namespace {

constexpr int kCz = 128;
constexpr int kH = 512;
constexpr int kMaskWords = kH / 32;  // 16 uint32 per pair row (64 B)
constexpr float kInvCz = 1.0f / 128.0f;

// Canonical 256B-aligned offsets inside the PairTransition weight sublayer.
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

__device__ __forceinline__ float bf16_lo(uint32_t v) {
  return __uint_as_float(v << 16);
}

__device__ __forceinline__ float bf16_hi(uint32_t v) {
  return __uint_as_float(v & 0xffff0000u);
}

__device__ __forceinline__ uint32_t add_bf16x2_rn(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
#else
  return pack_bf16x2(bf16_lo(a) + bf16_lo(b), bf16_hi(a) + bf16_hi(b));
#endif
}

// Branchless exact BF16 (val > +0.0) test for all 65,536 bit patterns
// (returns 0 for +0, -0, negative, and +-NaN; 1 for positive subnormal/normal/+Inf).
__device__ __forceinline__ uint32_t bf16_gt0_bit(uint32_t h16) {
  return (((h16 & 0xffffu) - 1u) < 0x7f80u) ? 1u : 0u;
}

__device__ __forceinline__ uint32_t pt_v6_hgt0_b32(uint32_t p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t z = 0u;
  return __hgt2_mask(*reinterpret_cast<const __nv_bfloat162*>(&p),
                     *reinterpret_cast<const __nv_bfloat162*>(&z));
#else
  return (bf16_gt0_bit(p) ? 0x0000ffffu : 0u) |
         (bf16_gt0_bit(p >> 16) ? 0xffff0000u : 0u);
#endif
}

// Pack 4 pairs of __hgt2_mask outputs (8 BF16 elements -> bits {0,1} per byte) using 4x PRMT.
__device__ __forceinline__ uint32_t pt_v6_pack_4_hgt0(
    uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3) {
  const uint32_t b01 = __byte_perm(g0, g1, 0x6420u);
  const uint32_t b23 = __byte_perm(g2, g3, 0x6420u);
  return (__byte_perm(b01, b23, 0x6420u) & 0x01010101u) |
         (__byte_perm(b01, b23, 0x7531u) & 0x02020202u);
}

__device__ __forceinline__ uint32_t max_bf16x2_zero(uint32_t a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r, z = 0u;
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(z));
  return r;
#else
  uint32_t m_lo = bf16_gt0_bit(a) ? 0x0000ffffu : 0u;
  uint32_t m_hi = bf16_gt0_bit(a >> 16) ? 0xffff0000u : 0u;
  return a & (m_lo | m_hi);
#endif
}

__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
  asm volatile(
      "st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
      :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_ef_u4(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, pol;\n}\n"
      :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  st_cs_u4(p, v);
#endif
}

__device__ __forceinline__ void st_u4_pol(void* p, uint4 v, bool ef) {
  if (ef) st_ef_u4(p, v);
  else st_cs_u4(p, v);
}

struct PtFD {
  uint32_t d, m, s;
  __host__ static inline PtFD make(uint32_t u) noexcept {
    if (u <= 1u) return {1u, 0u, 0u};
    if ((u & (u - 1u)) == 0u) {
      uint32_t sh = 0u;
      while ((1u << sh) < u) ++sh;
      return {u, 0u, sh};
    }
    const uint64_t nc = (1ULL << 30) - 1ULL;
    for (uint64_t p = 32; p < 64; ++p) {
      const uint64_t rem = ((1ULL << p) - 1ULL) % u;
      const uint64_t err = u - 1ULL - rem;
      if ((1ULL << p) > nc * err) {
        const uint64_t mm = ((1ULL << p) + err) / u;
        if (mm < (1ULL << 32)) return {u, static_cast<uint32_t>(mm), static_cast<uint32_t>(p - 32)};
      }
    }
    return {u, 1u, 0u};
  }
  __device__ __forceinline__ bool live(int64_t r, int64_t T, const uint8_t* __restrict__ mask) const {
    if (r < 0 || r >= T) return false;
    if (mask == nullptr) return true;
    if (r < (1LL << 30) && T <= static_cast<int64_t>(0xffffffffu) && m != 0u) {
      const uint32_t ru = static_cast<uint32_t>(r);
      const uint32_t q = __umulhi(ru, m) >> s;
      const uint32_t rem = ru - q * d;
      return (mask[q] != 0) && (mask[rem] != 0);
    }
    if (r < (1LL << 30) && T <= static_cast<int64_t>(0xffffffffu) && d > 1u && m == 0u) {
      const uint32_t ru = static_cast<uint32_t>(r);
      const uint32_t q = ru >> s;
      const uint32_t rem = ru & (d - 1u);
      return (mask[q] != 0) && (mask[rem] != 0);
    }
    const int64_t i = r / static_cast<int64_t>(d);
    const int64_t j = r - i * static_cast<int64_t>(d);
    return (mask[i] != 0) && (mask[j] != 0);
  }
};

inline int pt_v6_env_mode() noexcept {
  static const int mode = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM120_PT_V6", "TC2_TRUNK_SM120_PT_V6");
    if (!v || !v[0]) return -1;  // auto
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] == '1' && v[1] == '\0') return 1;
    return -1;
  }();
  return mode;
}

inline bool pt_v6_enabled_for(int L) noexcept {
  const int mode = pt_v6_env_mode();
  if (mode == 0) return false;
  if (mode == 1) return true;
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID >= 120)
  // W15-HF2 (V15-QUAL-PRO6000): PT_V6 regresses +11-12% at L=195 (pad=208); gate auto ON to L >= 256.
  return L >= 256;
#elif defined(TC2_ARCH_ID) && (TC2_ARCH_ID == 89)
  // W15-HF2 (V15-QUAL-L40S): PT_V6 wins at L<=480, regresses at p=640; gate auto ON to L <= 512.
  return L <= 512;
#else
  (void)L;
  return true;
#endif
}

inline bool pt_asym_l2_enabled() noexcept {
  static const bool en = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM120_ASYM_L2", "TC2_TRUNK_SM120_ASYM_L2");
    if (v && v[0]) return !(v[0] == '0' && v[1] == '\0');
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
    return true;
#else
    return false;
#endif
  }();
  return en;
}

inline bool pt_cp_v6_bh64_ok(int L) noexcept {
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 120)
  return L >= 128 && L <= 640;
#else
  return L >= 128;
#endif
}

inline bool pt_use_ef_writes(int L, int dev) noexcept {
  if (!pt_asym_l2_enabled()) return false;
  static std::atomic<int> s_l2[16]{};
  int l2_bytes = 0;
  if (dev >= 0 && dev < 16) {
    l2_bytes = s_l2[dev].load(std::memory_order_acquire);
    if (l2_bytes == 0) {
      int q = 0;
      if (cudaDeviceGetAttribute(&q, cudaDevAttrL2CacheSize, dev) == cudaSuccess && q > 0) {
        l2_bytes = q;
        s_l2[dev].store(q, std::memory_order_release);
      } else {
        s_l2[dev].store(-1, std::memory_order_release);
        l2_bytes = -1;
      }
    }
  }
  if (l2_bytes <= 0) return false;
  const uint64_t pair_bytes = static_cast<uint64_t>(L) * static_cast<uint64_t>(L) * 256ULL;
  // 4 * pair_bytes > 0.75 * l2_bytes  <=>  16 * pair_bytes > 3 * l2_bytes
  return (16ULL * pair_bytes) > (3ULL * static_cast<uint64_t>(l2_bytes));
}

inline bool pt_has_a100_160k(int dev) noexcept {
  static std::atomic<int> s_ok[16]{};
  if (dev >= 0 && dev < 16) {
    const int v = s_ok[dev].load(std::memory_order_acquire);
    if (v != 0) return v > 0;
  }
  int maj = 0, minr = 0, smem_sm = 0;
  const bool ok =
      (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
      (cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) &&
      (cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess) &&
      (maj == 8 && minr == 0 && smem_sm >= 163840);
  if (dev >= 0 && dev < 16) s_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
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

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// Bank-conflict-free XOR swizzle on 16-byte chunks (8 bf16 per chunk).
// Works identically for row widths 32/64/128 bf16 (4/8/16 chunks).
template <int ROW_CHUNKS>
__device__ __forceinline__ int swz_chunk(int row, int col_chunk) {
  constexpr int kMask = (ROW_CHUNKS >= 8) ? 7 : (ROW_CHUNKS - 1);
  return row * ROW_CHUNKS + (col_chunk ^ (row & kMask));
}

__device__ __forceinline__ bool is_pair_row_live_dyn(
    int64_t r, int64_t T, int L, const uint8_t* __restrict__ seq_mask_u8) {
  if (r < 0 || r >= T) return false;
  if (seq_mask_u8 == nullptr) return true;
  if (T <= static_cast<int64_t>(0xffffffffu)) {
    uint32_t ru = static_cast<uint32_t>(r);
    uint32_t Lu = static_cast<uint32_t>(L);
    uint32_t i = ru / Lu;
    uint32_t j = ru - i * Lu;
    return (seq_mask_u8[i] != 0) && (seq_mask_u8[j] != 0);
  }
  const int64_t i = r / L;
  const int64_t j = r - i * L;
  return (seq_mask_u8[i] != 0) && (seq_mask_u8[j] != 0);
}

// ============================================================================
// Templated Forward Kernel (BM in {64, 128}, BH in {32, 64}, WARPS = BM / 16)
// DB_W enables double-buffered sW1/sW2 (for BM=64, BH=32 -> 48 KiB, 2 CTAs/SM).
// EVEN_SPLIT distributes ceil(T/16) warp-tiles evenly across gridDim.x CTAs.
// ============================================================================

template <int BM, int BH, bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS,
          int MIN_BLOCKS, bool SKIP_OUT = false, bool DB_W = false, bool EVEN_SPLIT = false,
          bool UNROLL_K = false, bool HAS_U_NEXT = false>
__global__ void __launch_bounds__(BM * 2, MIN_BLOCKS) pair_trans_fwd_kernel(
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
    float eps,
    const __nv_bfloat16* __restrict__ u_next = nullptr) {
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  static_assert(BH == 32 || BH == 64, "BH must be 32 or 64");
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kChunksC = kCz / 8;     // 16 uint4 chunks per 128-bf16 row
  constexpr int kChunksH = BH / 8;      // 4 or 8 uint4 chunks per BH-bf16 row
  constexpr int kHSteps = kH / BH;      // 16 (BH=32) or 8 (BH=64)
  constexpr int kNTilesH = BH / 8;      // 4 (BH=32) or 8 (BH=64)
  constexpr int kNTilesC = kCz / 8;     // 16
  constexpr int kKTilesH = BH / 16;     // 2 (BH=32) or 4 (BH=64)
  constexpr int kWordsPerTile = BH / 32;  // 1 (BH=32) or 2 (BH=64)
  constexpr int kW1Chunks = kCz * kChunksH;
  constexpr int kW2Chunks = BH * kChunksC;
  constexpr int kStages = (DB_W && !SKIP_OUT) ? 2 : 1;

  extern __shared__ uint4 smem_raw[];
  uint4* sX = smem_raw;
  uint4* sW1 = sX + BM * kChunksC;
  uint4* sW2 = sW1 + kStages * kW1Chunks;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  int64_t row_base;
  int64_t row_end;
  if constexpr (EVEN_SPLIT) {
    const int n_m16 = static_cast<int>((T + 15) >> 4);
    const int n_blk = gridDim.x;
    const int q = n_m16 / n_blk;
    const int rem = n_m16 - q * n_blk;
    const int b = blockIdx.x;
    const int m16_start = b * q + ((b < rem) ? b : rem);
    row_base = static_cast<int64_t>(m16_start) * 16;
    const int64_t re = row_base + static_cast<int64_t>(q + ((b < rem) ? 1 : 0)) * 16;
    row_end = (re < T) ? re : T;
  } else {
    row_base = static_cast<int64_t>(blockIdx.x) * BM;
    row_end = T;
  }

  const int row_lo_local = warp_id * 16 + g;
  const int row_hi_local = row_lo_local + 8;
  const bool warp_active = !EVEN_SPLIT || (row_base + warp_id * 16 < row_end);
  const bool valid_lo = is_pair_row_live_dyn(row_base + row_lo_local, row_end, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_live_dyn(row_base + row_hi_local, row_end, L, seq_mask_u8);

  // 1. Async load X[BM, 128] into XOR-swizzled sX + prefetch first W1 tile.
  constexpr int kXTotalChunks = BM * kChunksC;
  #pragma unroll
  for (int idx = tid; idx < kXTotalChunks; idx += kThreads) {
    const int r_loc = idx / kChunksC;
    const int c8 = idx & (kChunksC - 1);
    const int64_t r_glob = row_base + r_loc;
    const bool ok = is_pair_row_live_dyn(r_glob, row_end, L, seq_mask_u8);
    const uint4* src = reinterpret_cast<const uint4*>(z_in + (ok ? r_glob : 0) * kCz) + c8;
    cp_async_16b_z(smem_u32(&sX[swz_chunk<kChunksC>(r_loc, c8)]), src, ok);
  }
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const int w1_g_stride = kH / 8;  // 64 uint4
  #pragma unroll
  for (int idx = tid; idx < kW1Chunks; idx += kThreads) {
    const int k = idx / kChunksH;
    const int n8 = idx & (kChunksH - 1);
    cp_async_16b(smem_u32(&sW1[swz_chunk<kChunksH>(k, n8)]), w1_g4 + k * w1_g_stride + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  // 2. Per-warp exact FP32 LayerNorm (centered variance) inside sX.
  if (warp_active) {
    float mean_lo = 0.0f, rstd_lo = 0.0f;
    float mean_hi = 0.0f, rstd_hi = 0.0f;

    if constexpr (HAS_PREV_STATS) {
      if (valid_lo) {
        float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + (row_base + row_lo_local) * 2);
        mean_lo = st.x;
        rstd_lo = st.y;
      }
      if (valid_hi) {
        float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + (row_base + row_hi_local) * 2);
        mean_hi = st.x;
        rstd_hi = st.y;
      }
    } else {
      float sum_lo = 0.0f, sum_hi = 0.0f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        uint4 vlo = sX[swz_chunk<kChunksC>(row_lo_local, c8)];
        uint4 vhi = sX[swz_chunk<kChunksC>(row_hi_local, c8)];
        sum_lo += bf16_lo(vlo.x) + bf16_hi(vlo.x) + bf16_lo(vlo.y) + bf16_hi(vlo.y)
                + bf16_lo(vlo.z) + bf16_hi(vlo.z) + bf16_lo(vlo.w) + bf16_hi(vlo.w);
        sum_hi += bf16_lo(vhi.x) + bf16_hi(vhi.x) + bf16_lo(vhi.y) + bf16_hi(vhi.y)
                + bf16_lo(vhi.z) + bf16_hi(vhi.z) + bf16_lo(vhi.w) + bf16_hi(vhi.w);
      }
      sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 1);
      sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
      sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 1);
      sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
      mean_lo = valid_lo ? (sum_lo * kInvCz) : 0.0f;
      mean_hi = valid_hi ? (sum_hi * kInvCz) : 0.0f;

      float var_lo = 0.0f, var_hi = 0.0f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        uint4 vlo = sX[swz_chunk<kChunksC>(row_lo_local, c8)];
        uint4 vhi = sX[swz_chunk<kChunksC>(row_hi_local, c8)];
        uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
        uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float dl0 = bf16_lo(pl[p]) - mean_lo, dl1 = bf16_hi(pl[p]) - mean_lo;
          float dh0 = bf16_lo(ph[p]) - mean_hi, dh1 = bf16_hi(ph[p]) - mean_hi;
          var_lo += dl0 * dl0 + dl1 * dl1;
          var_hi += dh0 * dh0 + dh1 * dh1;
        }
      }
      var_lo += __shfl_xor_sync(0xffffffffu, var_lo, 1);
      var_lo += __shfl_xor_sync(0xffffffffu, var_lo, 2);
      var_hi += __shfl_xor_sync(0xffffffffu, var_hi, 1);
      var_hi += __shfl_xor_sync(0xffffffffu, var_hi, 2);
      rstd_lo = valid_lo ? rsqrtf(var_lo * kInvCz + eps) : 0.0f;
      rstd_hi = valid_hi ? rsqrtf(var_hi * kInvCz + eps) : 0.0f;
    }

    if constexpr (WRITE_STATS) {
      if (t == 0 && tape_ln_stats_out != nullptr) {
        const int64_t rl = row_base + row_lo_local;
        const int64_t rh = row_base + row_hi_local;
        if (rl < row_end) {
          float2 st = valid_lo ? make_float2(mean_lo, rstd_lo) : make_float2(0.0f, 0.0f);
          *reinterpret_cast<float2*>(tape_ln_stats_out + rl * 2) = st;
        }
        if (rh < row_end) {
          float2 st = valid_hi ? make_float2(mean_hi, rstd_hi) : make_float2(0.0f, 0.0f);
          *reinterpret_cast<float2*>(tape_ln_stats_out + rh * 2) = st;
        }
      }
    }

    const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
    const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vlo = sX[swz_chunk<kChunksC>(row_lo_local, c8)];
      uint4 vhi = sX[swz_chunk<kChunksC>(row_hi_local, c8)];
      uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
      uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
      float4 s0 = __ldg(sc4 + c8 * 2 + 0);
      float4 s1 = __ldg(sc4 + c8 * 2 + 1);
      float4 o0 = __ldg(of4 + c8 * 2 + 0);
      float4 o1 = __ldg(of4 + c8 * 2 + 1);
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
      uint32_t out_lo[4], out_hi[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float yl0 = valid_lo ? ((bf16_lo(pl[p]) - mean_lo) * rstd_lo * sv[p * 2 + 0] + ov[p * 2 + 0]) : 0.0f;
        float yl1 = valid_lo ? ((bf16_hi(pl[p]) - mean_lo) * rstd_lo * sv[p * 2 + 1] + ov[p * 2 + 1]) : 0.0f;
        float yh0 = valid_hi ? ((bf16_lo(ph[p]) - mean_hi) * rstd_hi * sv[p * 2 + 0] + ov[p * 2 + 0]) : 0.0f;
        float yh1 = valid_hi ? ((bf16_hi(ph[p]) - mean_hi) * rstd_hi * sv[p * 2 + 1] + ov[p * 2 + 1]) : 0.0f;
        out_lo[p] = pack_bf16x2(yl0, yl1);
        out_hi[p] = pack_bf16x2(yh0, yh1);
      }
      sX[swz_chunk<kChunksC>(row_lo_local, c8)] = make_uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]);
      sX[swz_chunk<kChunksC>(row_hi_local, c8)] = make_uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]);
    }
    __syncwarp();
  }

  const int lm_r = lane & 15;
  const int lm_x_c8 = lane >> 4;
  const int lm_b_r2 = lane & 15;
  const int lm_b_n8 = lane >> 4;
  uint4 ml4_reg = make_uint4(0u, 0u, 0u, 0u);
  uint4 mh4_reg = make_uint4(0u, 0u, 0u, 0u);

  float acc_y[SKIP_OUT ? 1 : kNTilesC][4];
  if constexpr (!SKIP_OUT) {
    #pragma unroll
    for (int n = 0; n < kNTilesC; ++n) {
      acc_y[n][0] = 0.0f;
      acc_y[n][1] = 0.0f;
      acc_y[n][2] = 0.0f;
      acc_y[n][3] = 0.0f;
    }
  }

  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);

  // If DB_W, prefetch W2[0] now so it overlaps with W1[1] load and GEMM1[0].
  if constexpr (DB_W && !SKIP_OUT) {
    #pragma unroll
    for (int idx = tid; idx < kW2Chunks; idx += kThreads) {
      const int k = idx / kChunksC;
      const int n8 = idx & (kChunksC - 1);
      cp_async_16b(smem_u32(&sW2[swz_chunk<kChunksC>(k, n8)]), w2_g4 + k * kChunksC + n8);
    }
    cp_async_commit();
  }

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH;
    const int st = (DB_W && !SKIP_OUT) ? (hs & 1) : 0;
    uint4* sW1_cur = sW1 + st * kW1Chunks;
    uint4* sW2_cur = sW2 + st * kW2Chunks;

    if constexpr (!SKIP_OUT) {
      if constexpr (!DB_W) {
        #pragma unroll 1
        for (int idx = tid; idx < kW2Chunks; idx += kThreads) {
          const int k = idx / kChunksC;
          const int n8 = idx & (kChunksC - 1);
          cp_async_16b(smem_u32(&sW2_cur[swz_chunk<kChunksC>(k, n8)]), w2_g4 + (h0 + k) * kChunksC + n8);
        }
        cp_async_commit();
      } else if (hs + 1 < kHSteps) {
        uint4* sW1_nxt = sW1 + (st ^ 1) * kW1Chunks;
        const int n8_base = ((hs + 1) * BH) >> 3;
        #pragma unroll
        for (int idx = tid; idx < kW1Chunks; idx += kThreads) {
          const int k = idx / kChunksH;
          const int n8 = idx & (kChunksH - 1);
          cp_async_16b(
              smem_u32(&sW1_nxt[swz_chunk<kChunksH>(k, n8)]),
              w1_g4 + k * w1_g_stride + n8_base + n8);
        }
        cp_async_commit();
      }
    }

    // --- GEMM1: H_tile[16, BH] = X_n[16, 128] @ W1[128, BH] ---
    float acc_h[kNTilesH][4];
    #pragma unroll
    for (int j = 0; j < kNTilesH; ++j) {
      acc_h[j][0] = 0.0f;
      acc_h[j][1] = 0.0f;
      acc_h[j][2] = 0.0f;
      acc_h[j][3] = 0.0f;
    }

    if (warp_active) {
      if constexpr (UNROLL_K) {
        #pragma unroll
        for (int k16 = 0; k16 < (kCz / 16); ++k16) {
          uint32_t a_frag[4];
          ldmatrix_x4(a_frag, smem_u32(&sX[swz_chunk<kChunksC>(warp_id * 16 + lm_r, k16 * 2 + lm_x_c8)]));
          #pragma unroll
          for (int np = 0; np < (BH / 16); ++np) {
            uint32_t b_pair[4];
            ldmatrix_x4_trans(b_pair, smem_u32(&sW1_cur[swz_chunk<kChunksH>(k16 * 16 + lm_b_r2, np * 2 + lm_b_n8)]));
            uint32_t b0[2] = {b_pair[0], b_pair[1]};
            uint32_t b1[2] = {b_pair[2], b_pair[3]};
            mma_m16n8k16_bf16(acc_h[np * 2 + 0], a_frag, b0, acc_h[np * 2 + 0]);
            mma_m16n8k16_bf16(acc_h[np * 2 + 1], a_frag, b1, acc_h[np * 2 + 1]);
          }
        }
      } else {
        #pragma unroll 1
        for (int k16 = 0; k16 < (kCz / 16); ++k16) {
          uint32_t a_frag[4];
          ldmatrix_x4(a_frag, smem_u32(&sX[swz_chunk<kChunksC>(warp_id * 16 + lm_r, k16 * 2 + lm_x_c8)]));
          #pragma unroll
          for (int np = 0; np < (BH / 16); ++np) {
            uint32_t b_pair[4];
            ldmatrix_x4_trans(b_pair, smem_u32(&sW1_cur[swz_chunk<kChunksH>(k16 * 16 + lm_b_r2, np * 2 + lm_b_n8)]));
            uint32_t b0[2] = {b_pair[0], b_pair[1]};
            uint32_t b1[2] = {b_pair[2], b_pair[3]};
            mma_m16n8k16_bf16(acc_h[np * 2 + 0], a_frag, b0, acc_h[np * 2 + 0]);
            mma_m16n8k16_bf16(acc_h[np * 2 + 1], a_frag, b1, acc_h[np * 2 + 1]);
          }
        }
      }
    }

    // --- Bit-exact BF16 round + b1 + BF16 ReLU + optional 1-bit LSB mask ---
    uint32_t h_bf16[SKIP_OUT ? 1 : kKTilesH][4];
    uint32_t mask_lo[SAVE_MASK ? kWordsPerTile : 1];
    uint32_t mask_hi[SAVE_MASK ? kWordsPerTile : 1];
    if constexpr (SAVE_MASK) {
      #pragma unroll
      for (int w = 0; w < kWordsPerTile; ++w) {
        mask_lo[w] = 0u;
        mask_hi[w] = 0u;
      }
    }

    if (warp_active) {
      #pragma unroll
      for (int j = 0; j < kNTilesH; ++j) {
        const int c0 = h0 + j * 8 + 2 * t;
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + c0));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        const uint32_t p_lo = add_bf16x2_rn(pack_bf16x2(acc_h[j][0], acc_h[j][1]), bb);
        const uint32_t p_hi = add_bf16x2_rn(pack_bf16x2(acc_h[j][2], acc_h[j][3]), bb);
        if constexpr (SAVE_MASK) {
          const int word_i = j >> 2;
          const int bit_base = (j & 3) * 8 + 2 * t;
          mask_lo[word_i] |= (bf16_gt0_bit(p_lo) << bit_base) | (bf16_gt0_bit(p_lo >> 16) << (bit_base + 1));
          mask_hi[word_i] |= (bf16_gt0_bit(p_hi) << bit_base) | (bf16_gt0_bit(p_hi >> 16) << (bit_base + 1));
        }
        if constexpr (!SKIP_OUT) {
          const int kt = j >> 1;
          if ((j & 1) == 0) {
            h_bf16[kt][0] = max_bf16x2_zero(p_lo);
            h_bf16[kt][1] = max_bf16x2_zero(p_hi);
          } else {
            h_bf16[kt][2] = max_bf16x2_zero(p_lo);
            h_bf16[kt][3] = max_bf16x2_zero(p_hi);
          }
        }
      }

      if constexpr (SAVE_MASK) {
        #pragma unroll
        for (int w = 0; w < kWordsPerTile; ++w) {
          mask_lo[w] |= __shfl_xor_sync(0xffffffffu, mask_lo[w], 1);
          mask_lo[w] |= __shfl_xor_sync(0xffffffffu, mask_lo[w], 2);
          mask_hi[w] |= __shfl_xor_sync(0xffffffffu, mask_hi[w], 1);
          mask_hi[w] |= __shfl_xor_sync(0xffffffffu, mask_hi[w], 2);
        }
        if (t == 0) {
          const int w_glob = h0 >> 5;
          const int64_t rl = row_base + row_lo_local;
          const int64_t rh = row_base + row_hi_local;
          if constexpr (kWordsPerTile == 2) {
            if (rl < row_end) {
              *reinterpret_cast<uint2*>(relu_mask_u32 + rl * kMaskWords + w_glob) =
                  valid_lo ? make_uint2(mask_lo[0], mask_lo[1]) : make_uint2(0u, 0u);
            }
            if (rh < row_end) {
              *reinterpret_cast<uint2*>(relu_mask_u32 + rh * kMaskWords + w_glob) =
                  valid_hi ? make_uint2(mask_hi[0], mask_hi[1]) : make_uint2(0u, 0u);
            }
          } else {
            if (rl < row_end) relu_mask_u32[rl * kMaskWords + w_glob] = valid_lo ? mask_lo[0] : 0u;
            if (rh < row_end) relu_mask_u32[rh * kMaskWords + w_glob] = valid_hi ? mask_hi[0] : 0u;
          }
        }
      }
    }

    if constexpr (!SKIP_OUT) {
      if constexpr (DB_W) {
        if (hs + 1 < kHSteps) cp_async_wait<1>();
        else cp_async_wait<0>();
      } else {
        cp_async_wait<0>();
      }
    }
    __syncthreads();

    if constexpr (DB_W && !SKIP_OUT) {
      if (hs + 1 < kHSteps) {
        uint4* sW2_nxt = sW2 + (st ^ 1) * kW2Chunks;
        const int h_next = (hs + 1) * BH;
        #pragma unroll
        for (int idx = tid; idx < kW2Chunks; idx += kThreads) {
          const int k = idx / kChunksC;
          const int n8 = idx & (kChunksC - 1);
          cp_async_16b(smem_u32(&sW2_nxt[swz_chunk<kChunksC>(k, n8)]), w2_g4 + (h_next + k) * kChunksC + n8);
        }
        cp_async_commit();
      }
    } else {
      if (hs + 1 < kHSteps) {
        const int n8_base = ((hs + 1) * BH) >> 3;
        #pragma unroll 1
        for (int idx = tid; idx < kW1Chunks; idx += kThreads) {
          const int k = idx / kChunksH;
          const int n8 = idx & (kChunksH - 1);
          cp_async_16b(
              smem_u32(&sW1[swz_chunk<kChunksH>(k, n8)]),
              w1_g4 + k * w1_g_stride + n8_base + n8);
        }
        cp_async_commit();
      }
    }

    // --- GEMM2: acc_y[16, 128] += H_act[16, BH] @ W2[BH, 128] ---
    if constexpr (!SKIP_OUT) {
      if (warp_active) {
        #pragma unroll
        for (int kt = 0; kt < kKTilesH; ++kt) {
          const int w_k = kt * 16 + lm_b_r2;
          #pragma unroll
          for (int np = 0; np < (kCz / 16); ++np) {
            uint32_t b_pair[4];
            ldmatrix_x4_trans(b_pair, smem_u32(&sW2_cur[swz_chunk<kChunksC>(w_k, np * 2 + lm_b_n8)]));
            uint32_t b0[2] = {b_pair[0], b_pair[1]};
            uint32_t b1[2] = {b_pair[2], b_pair[3]};
            mma_m16n8k16_bf16(acc_y[np * 2 + 0], h_bf16[kt], b0, acc_y[np * 2 + 0]);
            mma_m16n8k16_bf16(acc_y[np * 2 + 1], h_bf16[kt], b1, acc_y[np * 2 + 1]);
          }
        }
      }
    }

    if (hs + 1 < kHSteps) {
      if constexpr (DB_W && !SKIP_OUT) cp_async_wait<1>();
      else cp_async_wait<0>();
      __syncthreads();
    }
  }

  if constexpr (SKIP_OUT) {
    (void)b2; (void)z_out; (void)w2_g4; (void)kW2Chunks;
    return;
  } else {
    // 3. Epilogue: direct coalesced uint32 stores (0 B spills on sm_120a at 2 CTAs/SM!)
    //    or SMEM-staged uint4 streaming stores for smaller tiles (BM=64 / DB_W).
    if constexpr (BM == 128 && BH == 32 && !DB_W) {
      const int64_t rb_epi = EVEN_SPLIT ? row_base : (static_cast<int64_t>(blockIdx.x) * BM);
      const int64_t re_epi = EVEN_SPLIT ? row_end : T;
      const int64_t rl_epi = rb_epi + row_lo_local;
      const int64_t rh_epi = rb_epi + row_hi_local;
      const bool vlo_epi = is_pair_row_live_dyn(rl_epi, re_epi, L, seq_mask_u8);
      const bool vhi_epi = is_pair_row_live_dyn(rh_epi, re_epi, L, seq_mask_u8);
      #pragma unroll
      for (int n = 0; n < kNTilesC; n += 4) {
        uint32_t plo[4], phi[4];
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          const int ni = n + sub;
          const int col = ni * 8 + 2 * t;
          const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + col));
          const uint32_t bb = pack_bf16x2(bv.x, bv.y);
          uint32_t y_lo = add_bf16x2_rn(pack_bf16x2(acc_y[ni][0], acc_y[ni][1]), bb);
          uint32_t y_hi = add_bf16x2_rn(pack_bf16x2(acc_y[ni][2], acc_y[ni][3]), bb);
          if constexpr (ADD_RES) {
            if (vlo_epi) {
              uint32_t rlo = *reinterpret_cast<const uint32_t*>(z_in + rl_epi * kCz + col);
              y_lo = add_bf16x2_rn(rlo, y_lo);
            }
            if (vhi_epi) {
              uint32_t rhi = *reinterpret_cast<const uint32_t*>(z_in + rh_epi * kCz + col);
              y_hi = add_bf16x2_rn(rhi, y_hi);
            }
          }
          if constexpr (HAS_U_NEXT) {
            if (vlo_epi) {
              uint32_t ulo = *reinterpret_cast<const uint32_t*>(u_next + rl_epi * kCz + col);
              y_lo = add_bf16x2_rn(y_lo, ulo);
            }
            if (vhi_epi) {
              uint32_t uhi = *reinterpret_cast<const uint32_t*>(u_next + rh_epi * kCz + col);
              y_hi = add_bf16x2_rn(y_hi, uhi);
            }
          }
          plo[sub] = vlo_epi ? y_lo : 0u;
          phi[sub] = vhi_epi ? y_hi : 0u;
        }
        if (rl_epi < re_epi) {
          *reinterpret_cast<uint32_t*>(z_out + rl_epi * kCz + n * 8 + 2 * t) = plo[0];
          *reinterpret_cast<uint32_t*>(z_out + rl_epi * kCz + (n + 1) * 8 + 2 * t) = plo[1];
          *reinterpret_cast<uint32_t*>(z_out + rl_epi * kCz + (n + 2) * 8 + 2 * t) = plo[2];
          *reinterpret_cast<uint32_t*>(z_out + rl_epi * kCz + (n + 3) * 8 + 2 * t) = plo[3];
        }
        if (rh_epi < re_epi) {
          *reinterpret_cast<uint32_t*>(z_out + rh_epi * kCz + n * 8 + 2 * t) = phi[0];
          *reinterpret_cast<uint32_t*>(z_out + rh_epi * kCz + (n + 1) * 8 + 2 * t) = phi[1];
          *reinterpret_cast<uint32_t*>(z_out + rh_epi * kCz + (n + 2) * 8 + 2 * t) = phi[2];
          *reinterpret_cast<uint32_t*>(z_out + rh_epi * kCz + (n + 3) * 8 + 2 * t) = phi[3];
        }
      }
    } else {
      __syncthreads();
      if (warp_active) {
        #pragma unroll
        for (int n = 0; n < kNTilesC; ++n) {
          const int col = n * 8 + 2 * t;
          const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + col));
          const uint32_t bb = pack_bf16x2(bv.x, bv.y);
          *(reinterpret_cast<uint32_t*>(&sX[swz_chunk<kChunksC>(row_lo_local, n)]) + t) =
              add_bf16x2_rn(pack_bf16x2(acc_y[n][0], acc_y[n][1]), bb);
          *(reinterpret_cast<uint32_t*>(&sX[swz_chunk<kChunksC>(row_hi_local, n)]) + t) =
              add_bf16x2_rn(pack_bf16x2(acc_y[n][2], acc_y[n][3]), bb);
        }
      }
      __syncthreads();

      #pragma unroll
      for (int idx = tid; idx < BM * kChunksC; idx += kThreads) {
        const int r_loc = idx / kChunksC;
        const int64_t r_glob = (EVEN_SPLIT ? row_base : (static_cast<int64_t>(blockIdx.x) * BM)) + r_loc;
        if (r_glob >= row_end) continue;
        const int c8 = idx & (kChunksC - 1);
        const bool ok = is_pair_row_live_dyn(r_glob, row_end, L, seq_mask_u8);
        uint4 ov = make_uint4(0u, 0u, 0u, 0u);
        if (ok) {
          ov = sX[swz_chunk<kChunksC>(r_loc, c8)];
          if constexpr (ADD_RES) {
            const uint4 rv = *reinterpret_cast<const uint4*>(z_in + r_glob * kCz + c8 * 8);
            ov.x = add_bf16x2_rn(rv.x, ov.x);
            ov.y = add_bf16x2_rn(rv.y, ov.y);
            ov.z = add_bf16x2_rn(rv.z, ov.z);
            ov.w = add_bf16x2_rn(rv.w, ov.w);
          }
          if constexpr (HAS_U_NEXT) {
            const uint4 uv = *reinterpret_cast<const uint4*>(u_next + r_glob * kCz + c8 * 8);
            ov.x = add_bf16x2_rn(ov.x, uv.x);
            ov.y = add_bf16x2_rn(ov.y, uv.y);
            ov.z = add_bf16x2_rn(ov.z, uv.z);
            ov.w = add_bf16x2_rn(ov.w, uv.w);
          }
        }
        st_cs_u4(z_out + r_glob * kCz + c8 * 8, ov);
      }
    }
  }
}

// ============================================================================
// Specialized Fast SKIP_OUT=1 (`r1f` replay) Kernel
// Drops `sW2` and `acc_y` completely! Supports:
//   - SPLIT_H in {1, 2} along H=512 (disjoint relu_mask_u32 word slices!)
//   - Optional double-buffered `sW1` (DB_W1=true) for zero `cp.async` stalls
//   - Optional SMEM-staged coalesced `uint4` 1-bit mask flush (COAL_MASK=true)
// ============================================================================

template <int BM, int BH, int MIN_BLOCKS, int SPLIT_H, bool DB_W1, bool COAL_MASK, bool UNROLL_K,
          bool PRMT_U4 = false>
__global__ void __launch_bounds__(BM * 2, MIN_BLOCKS) pair_trans_r1f_skip_out_kernel(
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
    float eps,
    bool ef_writes = false) {
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  static_assert(BH == 32 || BH == 64, "BH must be 32 or 64");
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kChunksC = kCz / 8;
  constexpr int kChunksH = BH / 8;
  constexpr int kHPerSplit = kH / SPLIT_H;
  constexpr int kHSteps = kHPerSplit / BH;
  constexpr int kNTilesH = BH / 8;
  constexpr int kWordsPerTile = BH / 32;
  constexpr int kWordsSplit = kHPerSplit / 32;
  constexpr int kW1Chunks = kCz * kChunksH;
  constexpr int kStages = DB_W1 ? 2 : 1;

  extern __shared__ uint4 smem_raw[];
  uint4* sX = smem_raw;
  uint4* sW1 = sX + BM * kChunksC;
  uint32_t* sM = reinterpret_cast<uint32_t*>(sW1 + kStages * kW1Chunks);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int split_id = blockIdx.y;
  const int h_split_base = split_id * kHPerSplit;

  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int n_rows = (row_base + BM <= T) ? BM : static_cast<int>(T - row_base);
  const int64_t row_end = row_base + n_rows;

  const int row_lo_local = warp_id * 16 + g;
  const int row_hi_local = row_lo_local + 8;
  const int64_t row_lo = row_base + row_lo_local;
  const int64_t row_hi = row_base + row_hi_local;
  const bool valid_lo = is_pair_row_live_dyn(row_lo, row_end, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_live_dyn(row_hi, row_end, L, seq_mask_u8);

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const int w1_g_stride = kH / 8;

  constexpr int kXTotalChunks = BM * kChunksC;
  #pragma unroll
  for (int idx = tid; idx < kXTotalChunks; idx += kThreads) {
    const int r_loc = idx / kChunksC;
    const int c8 = idx & (kChunksC - 1);
    const int64_t r_glob = row_base + r_loc;
    const bool ok = (r_loc < n_rows) && is_pair_row_live_dyn(r_glob, row_end, L, seq_mask_u8);
    const uint4* src = reinterpret_cast<const uint4*>(z_in + (ok ? r_glob : 0) * kCz) + c8;
    cp_async_16b_z(smem_u32(&sX[swz_chunk<kChunksC>(r_loc, c8)]), src, ok);
  }
  const int n8_init = h_split_base >> 3;
  #pragma unroll
  for (int idx = tid; idx < kW1Chunks; idx += kThreads) {
    const int k = idx / kChunksH;
    const int n8 = idx & (kChunksH - 1);
    cp_async_16b(smem_u32(&sW1[swz_chunk<kChunksH>(k, n8)]), w1_g4 + k * w1_g_stride + n8_init + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  // Exact FP32 LayerNorm in sX + write tape ln_stats[4] (strictly once by split 0).
  {
    float sum_lo = 0.0f, sum_hi = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vlo = sX[swz_chunk<kChunksC>(row_lo_local, c8)];
      uint4 vhi = sX[swz_chunk<kChunksC>(row_hi_local, c8)];
      sum_lo += bf16_lo(vlo.x) + bf16_hi(vlo.x) + bf16_lo(vlo.y) + bf16_hi(vlo.y)
              + bf16_lo(vlo.z) + bf16_hi(vlo.z) + bf16_lo(vlo.w) + bf16_hi(vlo.w);
      sum_hi += bf16_lo(vhi.x) + bf16_hi(vhi.x) + bf16_lo(vhi.y) + bf16_hi(vhi.y)
              + bf16_lo(vhi.z) + bf16_hi(vhi.z) + bf16_lo(vhi.w) + bf16_hi(vhi.w);
    }
    sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 1);
    sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
    sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 1);
    sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
    const float mean_lo = valid_lo ? (sum_lo * kInvCz) : 0.0f;
    const float mean_hi = valid_hi ? (sum_hi * kInvCz) : 0.0f;

    float var_lo = 0.0f, var_hi = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vlo = sX[swz_chunk<kChunksC>(row_lo_local, c8)];
      uint4 vhi = sX[swz_chunk<kChunksC>(row_hi_local, c8)];
      uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
      uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float dl0 = bf16_lo(pl[p]) - mean_lo, dl1 = bf16_hi(pl[p]) - mean_lo;
        float dh0 = bf16_lo(ph[p]) - mean_hi, dh1 = bf16_hi(ph[p]) - mean_hi;
        var_lo += dl0 * dl0 + dl1 * dl1;
        var_hi += dh0 * dh0 + dh1 * dh1;
      }
    }
    var_lo += __shfl_xor_sync(0xffffffffu, var_lo, 1);
    var_lo += __shfl_xor_sync(0xffffffffu, var_lo, 2);
    var_hi += __shfl_xor_sync(0xffffffffu, var_hi, 1);
    var_hi += __shfl_xor_sync(0xffffffffu, var_hi, 2);
    const float rstd_lo = valid_lo ? rsqrtf(var_lo * kInvCz + eps) : 0.0f;
    const float rstd_hi = valid_hi ? rsqrtf(var_hi * kInvCz + eps) : 0.0f;

    if (split_id == 0 && t == 0 && tape_ln_stats_out != nullptr) {
      if (row_lo < row_end) {
        *reinterpret_cast<float2*>(tape_ln_stats_out + row_lo * 2) =
            valid_lo ? make_float2(mean_lo, rstd_lo) : make_float2(0.0f, 0.0f);
      }
      if (row_hi < row_end) {
        *reinterpret_cast<float2*>(tape_ln_stats_out + row_hi * 2) =
            valid_hi ? make_float2(mean_hi, rstd_hi) : make_float2(0.0f, 0.0f);
      }
    }

    const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
    const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vlo = sX[swz_chunk<kChunksC>(row_lo_local, c8)];
      uint4 vhi = sX[swz_chunk<kChunksC>(row_hi_local, c8)];
      uint32_t pl[4] = {vlo.x, vlo.y, vlo.z, vlo.w};
      uint32_t ph[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
      float4 s0 = __ldg(sc4 + c8 * 2 + 0);
      float4 s1 = __ldg(sc4 + c8 * 2 + 1);
      float4 o0 = __ldg(of4 + c8 * 2 + 0);
      float4 o1 = __ldg(of4 + c8 * 2 + 1);
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
      uint32_t out_lo[4], out_hi[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        out_lo[p] = pack_bf16x2(
            valid_lo ? ((bf16_lo(pl[p]) - mean_lo) * rstd_lo * sv[2 * p] + ov[2 * p]) : 0.0f,
            valid_lo ? ((bf16_hi(pl[p]) - mean_lo) * rstd_lo * sv[2 * p + 1] + ov[2 * p + 1]) : 0.0f);
        out_hi[p] = pack_bf16x2(
            valid_hi ? ((bf16_lo(ph[p]) - mean_hi) * rstd_hi * sv[2 * p] + ov[2 * p]) : 0.0f,
            valid_hi ? ((bf16_hi(ph[p]) - mean_hi) * rstd_hi * sv[2 * p + 1] + ov[2 * p + 1]) : 0.0f);
      }
      sX[swz_chunk<kChunksC>(row_lo_local, c8)] = make_uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]);
      sX[swz_chunk<kChunksC>(row_hi_local, c8)] = make_uint4(out_hi[0], out_hi[1], out_hi[2], out_hi[3]);
    }
    __syncwarp();
  }

  const int lm_r = lane & 15;
  const int lm_x_c8 = lane >> 4;
  const int lm_b_r2 = lane & 15;
  const int lm_b_n8 = lane >> 4;
  uint4 ml4_reg = make_uint4(0u, 0u, 0u, 0u);
  uint4 mh4_reg = make_uint4(0u, 0u, 0u, 0u);

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int st = DB_W1 ? (hs & 1) : 0;
    uint4* sW1_cur = sW1 + st * kW1Chunks;
    if constexpr (DB_W1) {
      if (hs + 1 < kHSteps) {
        uint4* sW1_nxt = sW1 + (st ^ 1) * kW1Chunks;
        const int n8_base = (h_split_base + (hs + 1) * BH) >> 3;
        #pragma unroll
        for (int idx = tid; idx < kW1Chunks; idx += kThreads) {
          const int k = idx / kChunksH;
          const int n8 = idx & (kChunksH - 1);
          cp_async_16b(
              smem_u32(&sW1_nxt[swz_chunk<kChunksH>(k, n8)]),
              w1_g4 + k * w1_g_stride + n8_base + n8);
        }
        cp_async_commit();
      }
    }

    float acc_h[kNTilesH][4];
    #pragma unroll
    for (int j = 0; j < kNTilesH; ++j) {
      acc_h[j][0] = 0.0f; acc_h[j][1] = 0.0f; acc_h[j][2] = 0.0f; acc_h[j][3] = 0.0f;
    }

    if constexpr (UNROLL_K) {
      #pragma unroll
      for (int k16 = 0; k16 < (kCz / 16); ++k16) {
        uint32_t a_frag[4];
        ldmatrix_x4(a_frag, smem_u32(&sX[swz_chunk<kChunksC>(warp_id * 16 + lm_r, k16 * 2 + lm_x_c8)]));
        #pragma unroll
        for (int np = 0; np < (BH / 16); ++np) {
          uint32_t b_pair[4];
          ldmatrix_x4_trans(b_pair, smem_u32(&sW1_cur[swz_chunk<kChunksH>(k16 * 16 + lm_b_r2, np * 2 + lm_b_n8)]));
          uint32_t b0[2] = {b_pair[0], b_pair[1]};
          uint32_t b1[2] = {b_pair[2], b_pair[3]};
          mma_m16n8k16_bf16(acc_h[np * 2 + 0], a_frag, b0, acc_h[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_h[np * 2 + 1], a_frag, b1, acc_h[np * 2 + 1]);
        }
      }
    } else {
      #pragma unroll 1
      for (int k16 = 0; k16 < (kCz / 16); ++k16) {
        uint32_t a_frag[4];
        ldmatrix_x4(a_frag, smem_u32(&sX[swz_chunk<kChunksC>(warp_id * 16 + lm_r, k16 * 2 + lm_x_c8)]));
        #pragma unroll
        for (int np = 0; np < (BH / 16); ++np) {
          uint32_t b_pair[4];
          ldmatrix_x4_trans(b_pair, smem_u32(&sW1_cur[swz_chunk<kChunksH>(k16 * 16 + lm_b_r2, np * 2 + lm_b_n8)]));
          uint32_t b0[2] = {b_pair[0], b_pair[1]};
          uint32_t b1[2] = {b_pair[2], b_pair[3]};
          mma_m16n8k16_bf16(acc_h[np * 2 + 0], a_frag, b0, acc_h[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_h[np * 2 + 1], a_frag, b1, acc_h[np * 2 + 1]);
        }
      }
    }

    const int h0 = h_split_base + hs * BH;
    if constexpr (PRMT_U4) {
      static_assert(!COAL_MASK, "PRMT_U4 uses direct register-accumulated uint4 writes");
      uint32_t mlo[kWordsPerTile], mhi[kWordsPerTile];
      #pragma unroll
      for (int w = 0; w < kWordsPerTile; ++w) {
        uint32_t gl[4], gh[4];
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          const int j = w * 4 + sub;
          const int c0 = h0 + j * 8 + 2 * t;
          const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + c0));
          const uint32_t bb = pack_bf16x2(bv.x, bv.y);
          const uint32_t p_lo = add_bf16x2_rn(pack_bf16x2(acc_h[j][0], acc_h[j][1]), bb);
          const uint32_t p_hi = add_bf16x2_rn(pack_bf16x2(acc_h[j][2], acc_h[j][3]), bb);
          gl[sub] = pt_v6_hgt0_b32(p_lo);
          gh[sub] = pt_v6_hgt0_b32(p_hi);
        }
        uint32_t ml = pt_v6_pack_4_hgt0(gl[0], gl[1], gl[2], gl[3]) << (2 * t);
        uint32_t mh = pt_v6_pack_4_hgt0(gh[0], gh[1], gh[2], gh[3]) << (2 * t);
        ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
        mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
        mlo[w] = valid_lo ? ml : 0u;
        mhi[w] = valid_hi ? mh : 0u;
      }
      if constexpr (kWordsPerTile == 1) {
        const int q = hs & 3;
        if (q == 0) { ml4_reg.x = mlo[0]; mh4_reg.x = mhi[0]; }
        else if (q == 1) { ml4_reg.y = mlo[0]; mh4_reg.y = mhi[0]; }
        else if (q == 2) { ml4_reg.z = mlo[0]; mh4_reg.z = mhi[0]; }
        else {
          ml4_reg.w = mlo[0]; mh4_reg.w = mhi[0];
          if (t == 0) {
            const int wg = (h0 >> 5) - 3;
            if (row_lo < row_end) st_u4_pol(relu_mask_u32 + row_lo * kMaskWords + wg, ml4_reg, ef_writes);
            if (row_hi < row_end) st_u4_pol(relu_mask_u32 + row_hi * kMaskWords + wg, mh4_reg, ef_writes);
          }
        }
      } else {
        const int q = hs & 1;
        if (q == 0) { ml4_reg.x = mlo[0]; ml4_reg.y = mlo[1]; mh4_reg.x = mhi[0]; mh4_reg.y = mhi[1]; }
        else {
          ml4_reg.z = mlo[0]; ml4_reg.w = mlo[1]; mh4_reg.z = mhi[0]; mh4_reg.w = mhi[1];
          if (t == 0) {
            const int wg = (h0 >> 5) - 2;
            if (row_lo < row_end) st_u4_pol(relu_mask_u32 + row_lo * kMaskWords + wg, ml4_reg, ef_writes);
            if (row_hi < row_end) st_u4_pol(relu_mask_u32 + row_hi * kMaskWords + wg, mh4_reg, ef_writes);
          }
        }
      }
    } else {
      uint32_t mask_lo[kWordsPerTile];
      uint32_t mask_hi[kWordsPerTile];
      #pragma unroll
      for (int w = 0; w < kWordsPerTile; ++w) {
        mask_lo[w] = 0u;
        mask_hi[w] = 0u;
      }
      #pragma unroll
      for (int j = 0; j < kNTilesH; ++j) {
        const int c0 = h0 + j * 8 + 2 * t;
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + c0));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        const uint32_t p_lo = add_bf16x2_rn(pack_bf16x2(acc_h[j][0], acc_h[j][1]), bb);
        const uint32_t p_hi = add_bf16x2_rn(pack_bf16x2(acc_h[j][2], acc_h[j][3]), bb);
        const int wi = j >> 2;
        const int sh = (j & 3) * 8 + 2 * t;
        mask_lo[wi] |= (bf16_gt0_bit(p_lo) << sh) | (bf16_gt0_bit(p_lo >> 16) << (sh + 1));
        mask_hi[wi] |= (bf16_gt0_bit(p_hi) << sh) | (bf16_gt0_bit(p_hi >> 16) << (sh + 1));
      }
      #pragma unroll
      for (int w = 0; w < kWordsPerTile; ++w) {
        mask_lo[w] |= __shfl_xor_sync(0xffffffffu, mask_lo[w], 1);
        mask_lo[w] |= __shfl_xor_sync(0xffffffffu, mask_lo[w], 2);
        mask_hi[w] |= __shfl_xor_sync(0xffffffffu, mask_hi[w], 1);
        mask_hi[w] |= __shfl_xor_sync(0xffffffffu, mask_hi[w], 2);
      }
      if (t == 0) {
        if constexpr (COAL_MASK) {
          const int wl = hs * kWordsPerTile;
          #pragma unroll
          for (int w = 0; w < kWordsPerTile; ++w) {
            sM[row_lo_local * kWordsSplit + wl + w] = valid_lo ? mask_lo[w] : 0u;
            sM[row_hi_local * kWordsSplit + wl + w] = valid_hi ? mask_hi[w] : 0u;
          }
        } else {
          const int wg = h0 >> 5;
          if constexpr (kWordsPerTile == 2) {
            if (row_lo < row_end) {
              *reinterpret_cast<uint2*>(relu_mask_u32 + row_lo * kMaskWords + wg) =
                  valid_lo ? make_uint2(mask_lo[0], mask_lo[1]) : make_uint2(0u, 0u);
            }
            if (row_hi < row_end) {
              *reinterpret_cast<uint2*>(relu_mask_u32 + row_hi * kMaskWords + wg) =
                  valid_hi ? make_uint2(mask_hi[0], mask_hi[1]) : make_uint2(0u, 0u);
            }
          } else {
            if (row_lo < row_end) relu_mask_u32[row_lo * kMaskWords + wg] = valid_lo ? mask_lo[0] : 0u;
            if (row_hi < row_end) relu_mask_u32[row_hi * kMaskWords + wg] = valid_hi ? mask_hi[0] : 0u;
          }
        }
      }
    }

    if constexpr (DB_W1) {
      if (hs + 1 < kHSteps) {
        cp_async_wait<0>();
        __syncthreads();
      }
    } else {
      if (hs + 1 < kHSteps) {
        __syncthreads();
        const int n8_base = (h_split_base + (hs + 1) * BH) >> 3;
        #pragma unroll
        for (int idx = tid; idx < kW1Chunks; idx += kThreads) {
          const int k = idx / kChunksH;
          const int n8 = idx & (kChunksH - 1);
          cp_async_16b(
              smem_u32(&sW1[swz_chunk<kChunksH>(k, n8)]),
              w1_g4 + k * w1_g_stride + n8_base + n8);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
      }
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

// ============================================================================
// Templated Backward Kernel (dX-only, ZERO dW, ZERO hidden HBM traffic!)
//   - Hoisted `__ldg` `relu_mask_u32` once per `hs` tile (branchless bit-masking)
//   - Half-warp coalesced `uint4` LayerNorm backward (`hw_mask`-safe, 4x fewer
//     load/store transactions vs scalar uint32 on sm_120a!)
//   - Optional double-buffered `sW1`/`sW2` (`DB_W=true` for 64x32, 48 KiB)
// ============================================================================

template <int BM, int BH, bool ADD_RES, bool ADD_DZ, int MIN_BLOCKS, bool DB_W = false,
          bool VEC_MASK = false, bool UNROLL_K = false>
__global__ void __launch_bounds__(BM * 2, MIN_BLOCKS) pair_trans_bwd_kernel(
    const __nv_bfloat16* z_in,
    const __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* dz_in,  // Not __restrict__ to stay safe with alias-proven ADD_DZ
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    int64_t T,
    int L,
    float eps,
    bool ef_writes = false) {
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  static_assert(BH == 32 || BH == 64, "BH must be 32 or 64");
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kChunksC = kCz / 8;
  constexpr int kChunksH = BH / 8;
  constexpr int kHSteps = kH / BH;
  constexpr int kNTilesH = BH / 8;
  constexpr int kNTilesC = kCz / 8;
  constexpr int kKTilesH = BH / 16;
  constexpr int kW1Chunks = kCz * kChunksH;
  constexpr int kW2Chunks = BH * kChunksC;
  constexpr int kStages = DB_W ? 2 : 1;

  extern __shared__ uint4 smem_raw[];
  uint4* sDY = smem_raw;
  uint4* sW1 = sDY + BM * kChunksC;
  uint4* sW2 = sW1 + kStages * kW1Chunks;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int row_lo_local = warp_id * 16 + g;
  const int row_hi_local = row_lo_local + 8;
  const int64_t row_lo = row_base + row_lo_local;
  const int64_t row_hi = row_base + row_hi_local;
  const bool valid_lo = is_pair_row_live_dyn(row_lo, T, L, seq_mask_u8);
  const bool valid_hi = is_pair_row_live_dyn(row_hi, T, L, seq_mask_u8);

  // Load dY[BM, 128] into sDY (NaN-poison safe) + prefetch W2[0:BH, :].
  constexpr int kYChunks = BM * kChunksC;
  #pragma unroll
  for (int idx = tid; idx < kYChunks; idx += kThreads) {
    const int r_loc = idx / kChunksC;
    const int c8 = idx & (kChunksC - 1);
    const int64_t r_glob = row_base + r_loc;
    const bool ok = is_pair_row_live_dyn(r_glob, T, L, seq_mask_u8);
    const uint4* src = reinterpret_cast<const uint4*>(dz_out + (ok ? r_glob : 0) * kCz) + c8;
    cp_async_16b_z(smem_u32(&sDY[swz_chunk<kChunksC>(r_loc, c8)]), src, ok);
  }
  const uint4* w2_g4 = reinterpret_cast<const uint4*>(w2);
  #pragma unroll
  for (int idx = tid; idx < kW2Chunks; idx += kThreads) {
    const int h = idx / kChunksC;
    const int c8 = idx & (kChunksC - 1);
    cp_async_16b(smem_u32(&sW2[swz_chunk<kChunksC>(h, c8)]), w2_g4 + h * kChunksC + c8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15;
  const int lm_x_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  float acc_dxn[kNTilesC][4];
  #pragma unroll
  for (int n = 0; n < kNTilesC; ++n) {
    acc_dxn[n][0] = 0.0f;
    acc_dxn[n][1] = 0.0f;
    acc_dxn[n][2] = 0.0f;
    acc_dxn[n][3] = 0.0f;
  }

  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1);
  const int w1_g_stride = kH / 8;
  uint4 ml4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 mh4 = make_uint4(0u, 0u, 0u, 0u);

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH;
    const int st = DB_W ? (hs & 1) : 0;
    uint4* sW1_cur = sW1 + st * kW1Chunks;
    uint4* sW2_cur = sW2 + st * kW2Chunks;

    const int n8_base = h0 >> 3;
    #pragma unroll
    for (int idx = tid; idx < kW1Chunks; idx += kThreads) {
      const int c = idx / kChunksH;
      const int h8 = idx & (kChunksH - 1);
      cp_async_16b(
          smem_u32(&sW1_cur[swz_chunk<kChunksH>(c, h8)]),
          w1_g4 + c * w1_g_stride + n8_base + h8);
    }
    cp_async_commit();
    if constexpr (VEC_MASK) {
      constexpr int kPerU4 = 128 / BH;
      if ((hs & (kPerU4 - 1)) == 0) {
        const int wg = h0 >> 5;
        ml4 = valid_lo ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + row_lo * kMaskWords + wg)) : make_uint4(0u, 0u, 0u, 0u);
        mh4 = valid_hi ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + row_hi * kMaskWords + wg)) : make_uint4(0u, 0u, 0u, 0u);
      }
    }

    // --- GEMM2_T: dH_act[16, BH] = dY[16, 128] @ W2[BH, 128]^T ---
    float acc_dh[kNTilesH][4];
    #pragma unroll
    for (int j = 0; j < kNTilesH; ++j) {
      acc_dh[j][0] = 0.0f;
      acc_dh[j][1] = 0.0f;
      acc_dh[j][2] = 0.0f;
      acc_dh[j][3] = 0.0f;
    }

    if constexpr (UNROLL_K) {
      #pragma unroll
      for (int k16 = 0; k16 < (kCz / 16); ++k16) {
        uint32_t a_frag[4];
        ldmatrix_x4(a_frag, smem_u32(&sDY[swz_chunk<kChunksC>(warp_id * 16 + lm_r, k16 * 2 + lm_x_c8)]));
        const int w_c8 = k16 * 2 + bt_k8;
        #pragma unroll
        for (int np = 0; np < (BH / 16); ++np) {
          uint32_t b_pair[4];
          ldmatrix_x4(b_pair, smem_u32(&sW2_cur[swz_chunk<kChunksC>(np * 16 + bt_n, w_c8)]));
          uint32_t b0[2] = {b_pair[0], b_pair[1]};
          uint32_t b1[2] = {b_pair[2], b_pair[3]};
          mma_m16n8k16_bf16(acc_dh[np * 2 + 0], a_frag, b0, acc_dh[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_dh[np * 2 + 1], a_frag, b1, acc_dh[np * 2 + 1]);
        }
      }
    } else {
      #pragma unroll 1
      for (int k16 = 0; k16 < (kCz / 16); ++k16) {
        uint32_t a_frag[4];
        ldmatrix_x4(a_frag, smem_u32(&sDY[swz_chunk<kChunksC>(warp_id * 16 + lm_r, k16 * 2 + lm_x_c8)]));
        const int w_c8 = k16 * 2 + bt_k8;
        #pragma unroll
        for (int np = 0; np < (BH / 16); ++np) {
          uint32_t b_pair[4];
          ldmatrix_x4(b_pair, smem_u32(&sW2_cur[swz_chunk<kChunksC>(np * 16 + bt_n, w_c8)]));
          uint32_t b0[2] = {b_pair[0], b_pair[1]};
          uint32_t b1[2] = {b_pair[2], b_pair[3]};
          mma_m16n8k16_bf16(acc_dh[np * 2 + 0], a_frag, b0, acc_dh[np * 2 + 0]);
          mma_m16n8k16_bf16(acc_dh[np * 2 + 1], a_frag, b1, acc_dh[np * 2 + 1]);
        }
      }
    }

    // --- Unpack 1-bit ReLU mask hoisted once per hs tile + bf16x2 pack (branchless) ---
    uint32_t dh_bf16[kKTilesH][4];
    const int wc = h0 >> 5;
    if constexpr (BH == 32) {
      uint32_t ml, mh;
      if constexpr (VEC_MASK) {
        const int q = hs & 3;
        ml = (q == 0) ? ml4.x : ((q == 1) ? ml4.y : ((q == 2) ? ml4.z : ml4.w));
        mh = (q == 0) ? mh4.x : ((q == 1) ? mh4.y : ((q == 2) ? mh4.z : mh4.w));
      } else {
        ml = valid_lo ? __ldg(relu_mask_u32 + row_lo * kMaskWords + wc) : 0u;
        mh = valid_hi ? __ldg(relu_mask_u32 + row_hi * kMaskWords + wc) : 0u;
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int sh = j * 8 + 2 * t;
        const uint32_t lo2 = pack_bf16x2(acc_dh[j][0], acc_dh[j][1]);
        const uint32_t hi2 = pack_bf16x2(acc_dh[j][2], acc_dh[j][3]);
        const uint32_t keep_lo = (-(uint32_t)((ml >> sh) & 1u) & 0x0000ffffu) |
                                 (-(uint32_t)((ml >> (sh + 1)) & 1u) & 0xffff0000u);
        const uint32_t keep_hi = (-(uint32_t)((mh >> sh) & 1u) & 0x0000ffffu) |
                                 (-(uint32_t)((mh >> (sh + 1)) & 1u) & 0xffff0000u);
        const int kt = j >> 1;
        if ((j & 1) == 0) {
          dh_bf16[kt][0] = lo2 & keep_lo;
          dh_bf16[kt][1] = hi2 & keep_hi;
        } else {
          dh_bf16[kt][2] = lo2 & keep_lo;
          dh_bf16[kt][3] = hi2 & keep_hi;
        }
      }
    } else {
      uint2 ml2, mh2;
      if constexpr (VEC_MASK) {
        ml2 = (hs & 1) ? make_uint2(ml4.z, ml4.w) : make_uint2(ml4.x, ml4.y);
        mh2 = (hs & 1) ? make_uint2(mh4.z, mh4.w) : make_uint2(mh4.x, mh4.y);
      } else {
        ml2 = valid_lo ? __ldg(reinterpret_cast<const uint2*>(relu_mask_u32 + row_lo * kMaskWords + wc)) : make_uint2(0u, 0u);
        mh2 = valid_hi ? __ldg(reinterpret_cast<const uint2*>(relu_mask_u32 + row_hi * kMaskWords + wc)) : make_uint2(0u, 0u);
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int sh = (j & 3) * 8 + 2 * t;
        const uint32_t ml = (j < 4) ? ml2.x : ml2.y;
        const uint32_t mh = (j < 4) ? mh2.x : mh2.y;
        const uint32_t lo2 = pack_bf16x2(acc_dh[j][0], acc_dh[j][1]);
        const uint32_t hi2 = pack_bf16x2(acc_dh[j][2], acc_dh[j][3]);
        const uint32_t keep_lo = (-(uint32_t)((ml >> sh) & 1u) & 0x0000ffffu) |
                                 (-(uint32_t)((ml >> (sh + 1)) & 1u) & 0xffff0000u);
        const uint32_t keep_hi = (-(uint32_t)((mh >> sh) & 1u) & 0x0000ffffu) |
                                 (-(uint32_t)((mh >> (sh + 1)) & 1u) & 0xffff0000u);
        const int kt = j >> 1;
        if ((j & 1) == 0) {
          dh_bf16[kt][0] = lo2 & keep_lo;
          dh_bf16[kt][1] = hi2 & keep_hi;
        } else {
          dh_bf16[kt][2] = lo2 & keep_lo;
          dh_bf16[kt][3] = hi2 & keep_hi;
        }
      }
    }

    if constexpr (DB_W) {
      if (hs + 1 < kHSteps) {
        uint4* sW2_nxt = sW2 + (st ^ 1) * kW2Chunks;
        const int h_next = (hs + 1) * BH;
        #pragma unroll
        for (int idx = tid; idx < kW2Chunks; idx += kThreads) {
          const int h = idx / kChunksC;
          const int c8 = idx & (kChunksC - 1);
          cp_async_16b(smem_u32(&sW2_nxt[swz_chunk<kChunksC>(h, c8)]), w2_g4 + (h_next + h) * kChunksC + c8);
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
      } else {
        cp_async_wait<0>();
        __syncthreads();
      }
    } else {
      cp_async_wait<0>();
      __syncthreads();
      if (hs + 1 < kHSteps) {
        const int h_next = (hs + 1) * BH;
        #pragma unroll
        for (int idx = tid; idx < kW2Chunks; idx += kThreads) {
          const int h = idx / kChunksC;
          const int c8 = idx & (kChunksC - 1);
          cp_async_16b(smem_u32(&sW2[swz_chunk<kChunksC>(h, c8)]), w2_g4 + (h_next + h) * kChunksC + c8);
        }
        cp_async_commit();
      }
    }

    // --- GEMM1_T: dXn[16, 128] += dH_pre[16, BH] @ W1[128, BH]^T ---
    #pragma unroll
    for (int kt = 0; kt < kKTilesH; ++kt) {
      const int w_h8 = kt * 2 + bt_k8;
      #pragma unroll
      for (int np = 0; np < (kCz / 16); ++np) {
        uint32_t b_pair[4];
        ldmatrix_x4(b_pair, smem_u32(&sW1_cur[swz_chunk<kChunksH>(np * 16 + bt_n, w_h8)]));
        uint32_t b0[2] = {b_pair[0], b_pair[1]};
        uint32_t b1[2] = {b_pair[2], b_pair[3]};
        mma_m16n8k16_bf16(acc_dxn[np * 2 + 0], dh_bf16[kt], b0, acc_dxn[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_dxn[np * 2 + 1], dh_bf16[kt], b1, acc_dxn[np * 2 + 1]);
      }
    }

    if (hs + 1 < kHSteps) {
      cp_async_wait<0>();
      __syncthreads();
    }
  }

  // Stage dXn into swizzled sDY so half-warp coalesced uint4 LN bwd reads/writes 16 B/thread.
  __syncthreads();
  #pragma unroll
  for (int j = 0; j < kNTilesC; ++j) {
    *(reinterpret_cast<uint32_t*>(&sDY[swz_chunk<kChunksC>(row_lo_local, j)]) + t) =
        pack_bf16x2(acc_dxn[j][0], acc_dxn[j][1]);
    *(reinterpret_cast<uint32_t*>(&sDY[swz_chunk<kChunksC>(row_hi_local, j)]) + t) =
        pack_bf16x2(acc_dxn[j][2], acc_dxn[j][3]);
  }
  __syncthreads();

  const int ln_c8 = tid & 15;
  const int ln_r0 = tid >> 4;
  constexpr int kRowsPerStep = kThreads / 16;
  const uint32_t hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  const float4 s0 = __ldg(reinterpret_cast<const float4*>(ln_scale) + ln_c8 * 2 + 0);
  const float4 s1 = __ldg(reinterpret_cast<const float4*>(ln_scale) + ln_c8 * 2 + 1);
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

  #pragma unroll 1
  for (int rr = ln_r0; rr < BM; rr += kRowsPerStep) {
    const int64_t r_glob = row_base + rr;
    if (r_glob >= T) continue;
    const bool ok = is_pair_row_live_dyn(r_glob, T, L, seq_mask_u8);
    if (!ok) {
      st_u4_pol(dz_in + r_glob * kCz + ln_c8 * 8, make_uint4(0u, 0u, 0u, 0u), ef_writes);
      continue;
    }
    const uint4 xv = *reinterpret_cast<const uint4*>(z_in + r_glob * kCz + ln_c8 * 8);
    const uint4 dv = sDY[swz_chunk<kChunksC>(rr, ln_c8)];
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
      const float xh = xf[e] * rstd;
      xf[e] = xh;
      c1 += gs[e];
      c2 += gs[e] * xh;
    }
    c1 += __shfl_xor_sync(hw_mask, c1, 1); c1 += __shfl_xor_sync(hw_mask, c1, 2);
    c1 += __shfl_xor_sync(hw_mask, c1, 4); c1 += __shfl_xor_sync(hw_mask, c1, 8);
    c2 += __shfl_xor_sync(hw_mask, c2, 1); c2 += __shfl_xor_sync(hw_mask, c2, 2);
    c2 += __shfl_xor_sync(hw_mask, c2, 4); c2 += __shfl_xor_sync(hw_mask, c2, 8);
    c1 *= kInvCz;
    c2 *= kInvCz;
    uint4 out4;
    out4.x = pack_bf16x2(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
    out4.y = pack_bf16x2(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
    out4.z = pack_bf16x2(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
    out4.w = pack_bf16x2(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
    if constexpr (ADD_RES) {
      const uint4 rv = *reinterpret_cast<const uint4*>(dz_out + r_glob * kCz + ln_c8 * 8);
      out4.x = add_bf16x2_rn(rv.x, out4.x);
      out4.y = add_bf16x2_rn(rv.y, out4.y);
      out4.z = add_bf16x2_rn(rv.z, out4.z);
      out4.w = add_bf16x2_rn(rv.w, out4.w);
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + r_glob * kCz + ln_c8 * 8);
      out4.x = add_bf16x2_rn(pv.x, out4.x);
      out4.y = add_bf16x2_rn(pv.y, out4.y);
      out4.z = add_bf16x2_rn(pv.z, out4.z);
      out4.w = add_bf16x2_rn(pv.w, out4.w);
    }
    st_u4_pol(dz_in + r_glob * kCz + ln_c8 * 8, out4, ef_writes);
  }
}

// ============================================================================
// W9-BW-TMA: Blackwell sm_120a Hardware TMA 2/3-CTA/SM PT_fwd & PT_bwd
//   - L <= 256: BM=128, BH=32, 2 CTAs/SM (48 KiB, 128 regs, 0 B spills) -> +10.3% @ 208
//   - L >  256: BM=64,  BH=32, 3 CTAs/SM (32 KiB, 160 regs, 0 B spills) -> +15.4% @ 464, +25.2% @ 624
//   - PT_bwd:   BM=64,  BH=32, 3 CTAs/SM (32 KiB, <=168 regs, 0 B spills)
//   - 100% bit-exact BF16xBF16->FP32, 0 mask bit diffs, CMDBUF=1 capture-safe.
//   - Controlled by BC2_CUDA_BW_TMA (default ON=1, =0 fallback for A/B).
// ============================================================================
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)

inline bool pt_bw_tma_enabled() noexcept {
  static const bool en = []() -> bool {
    if (&tc2_sm120a_bw_tma_enabled != nullptr) return tc2_sm120a_bw_tma_enabled() != 0;
    const char* v = std::getenv("BC2_CUDA_BW_TMA");
    return (!v || !v[0]) ? true : (v[0] != '0');
  }();
  return en;
}

inline PFN_cuTensorMapEncodeTiled_v12000 pt_tma_encoder() noexcept {
  static const auto fn = []() -> PFN_cuTensorMapEncodeTiled_v12000 {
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

inline bool pt_has_sm120_tma(int dev) noexcept {
  static std::atomic<int> s_ok[16]{};
  if (dev >= 0 && dev < 16) {
    const int v = s_ok[dev].load(std::memory_order_acquire);
    if (v != 0) return v > 0;
  }
  int maj = 0;
  const bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                  (maj >= 12) && (pt_tma_encoder() != nullptr);
  if (dev >= 0 && dev < 16) s_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

inline bool pt_make_tma_2d(
    CUtensorMap* out, const void* base, uint64_t dim0, uint64_t dim1,
    uint32_t box0, uint32_t box1, CUtensorMapSwizzle swz) noexcept {
  alignas(64) CUtensorMap m{};
  const uint64_t gdim[2] = {dim0, dim1};
  const uint64_t gstr[1] = {dim0 * 2ULL};
  const uint32_t bdim[2] = {box0, box1};
  const uint32_t estride[2] = {1u, 1u};
  auto fn = pt_tma_encoder();
  if (!fn) return false;
  const CUresult r = fn(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(base),
      gdim, gstr, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return false;
  *out = m;
  return true;
}

__device__ __forceinline__ uint32_t pt_swz128(int row, int c8) {
  return (static_cast<uint32_t>(row) << 7) + (static_cast<uint32_t>(c8 ^ (row & 7)) << 4);
}
__device__ __forceinline__ uint32_t pt_swz64(int row, int c8) {
  return (static_cast<uint32_t>(row) << 6) + (static_cast<uint32_t>(c8 ^ ((row >> 1) & 3)) << 4);
}
__device__ __forceinline__ uint4 pt_lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void pt_sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void pt_mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void pt_mbar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void pt_fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void pt_mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void pt_mbar_wait_parity(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "TC2PTTW_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TC2PTTW_%=;\n}\n" :: "r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void pt_tma_load_2d(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void pt_tma_load_2d_el(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4}], [%2], pol;\n}\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
#endif

// Exact FP32 LayerNorm in-place on sX0[BM,64] + sX1[BM,64] (SWIZZLE_128B).
template <bool WRITE_STATS, bool HAS_PREV_STATS>
__device__ __forceinline__ void pt_ln_2x64(
    uint32_t sX0, uint32_t sX1, int64_t row_base, int64_t T, int L,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale, const float* __restrict__ ln_offset,
    const float* __restrict__ prev_ln_stats, float* __restrict__ tape_ln_stats_out,
    float eps, int warp_id, int lane) {
  const int g = lane >> 2, t = lane & 3;
  const int r_lo = warp_id * 16 + g, r_hi = r_lo + 8;
  const bool vlo = is_pair_row_live_dyn(row_base + r_lo, T, L, seq_mask_u8);
  const bool vhi = is_pair_row_live_dyn(row_base + r_hi, T, L, seq_mask_u8);
  float mean_lo = 0.f, rstd_lo = 0.f, mean_hi = 0.f, rstd_hi = 0.f;
  if constexpr (HAS_PREV_STATS) {
    if (vlo) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + (row_base + r_lo) * 2); mean_lo = st.x; rstd_lo = st.y; }
    if (vhi) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + (row_base + r_hi) * 2); mean_hi = st.x; rstd_hi = st.y; }
  } else {
    float sum_lo = 0.f, sum_hi = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t; const uint32_t base = (c8 < 8) ? sX0 : sX1;
      uint4 vl = pt_lds128(base + pt_swz128(r_lo, c8 & 7));
      uint4 vh = pt_lds128(base + pt_swz128(r_hi, c8 & 7));
      sum_lo += bf16_lo(vl.x)+bf16_hi(vl.x)+bf16_lo(vl.y)+bf16_hi(vl.y)+bf16_lo(vl.z)+bf16_hi(vl.z)+bf16_lo(vl.w)+bf16_hi(vl.w);
      sum_hi += bf16_lo(vh.x)+bf16_hi(vh.x)+bf16_lo(vh.y)+bf16_hi(vh.y)+bf16_lo(vh.z)+bf16_hi(vh.z)+bf16_lo(vh.w)+bf16_hi(vh.w);
    }
    sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 1); sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
    sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 1); sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
    mean_lo = vlo ? sum_lo * kInvCz : 0.f; mean_hi = vhi ? sum_hi * kInvCz : 0.f;
    float var_lo = 0.f, var_hi = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t; const uint32_t base = (c8 < 8) ? sX0 : sX1;
      uint4 vl = pt_lds128(base + pt_swz128(r_lo, c8 & 7));
      uint4 vh = pt_lds128(base + pt_swz128(r_hi, c8 & 7));
      uint32_t pl[4] = {vl.x, vl.y, vl.z, vl.w}, ph[4] = {vh.x, vh.y, vh.z, vh.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float dl0 = bf16_lo(pl[p]) - mean_lo, dl1 = bf16_hi(pl[p]) - mean_lo;
        float dh0 = bf16_lo(ph[p]) - mean_hi, dh1 = bf16_hi(ph[p]) - mean_hi;
        var_lo += dl0 * dl0 + dl1 * dl1; var_hi += dh0 * dh0 + dh1 * dh1;
      }
    }
    var_lo += __shfl_xor_sync(0xffffffffu, var_lo, 1); var_lo += __shfl_xor_sync(0xffffffffu, var_lo, 2);
    var_hi += __shfl_xor_sync(0xffffffffu, var_hi, 1); var_hi += __shfl_xor_sync(0xffffffffu, var_hi, 2);
    rstd_lo = vlo ? rsqrtf(var_lo * kInvCz + eps) : 0.f;
    rstd_hi = vhi ? rsqrtf(var_hi * kInvCz + eps) : 0.f;
  }
  if constexpr (WRITE_STATS) {
    if (t == 0 && tape_ln_stats_out != nullptr) {
      const int64_t rl = row_base + r_lo, rh = row_base + r_hi;
      if (rl < T) *reinterpret_cast<float2*>(tape_ln_stats_out + rl * 2) = vlo ? make_float2(mean_lo, rstd_lo) : make_float2(0.f, 0.f);
      if (rh < T) *reinterpret_cast<float2*>(tape_ln_stats_out + rh * 2) = vhi ? make_float2(mean_hi, rstd_hi) : make_float2(0.f, 0.f);
    }
  }
  const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
  const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int c8 = u * 4 + t; const uint32_t base = (c8 < 8) ? sX0 : sX1;
    uint4 vl = pt_lds128(base + pt_swz128(r_lo, c8 & 7));
    uint4 vh = pt_lds128(base + pt_swz128(r_hi, c8 & 7));
    uint32_t pl[4] = {vl.x, vl.y, vl.z, vl.w}, ph[4] = {vh.x, vh.y, vh.z, vh.w};
    float4 s0 = __ldg(sc4 + c8 * 2), s1 = __ldg(sc4 + c8 * 2 + 1);
    float4 o0 = __ldg(of4 + c8 * 2), o1 = __ldg(of4 + c8 * 2 + 1);
    const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
    uint32_t ol[4], oh[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      ol[p] = pack_bf16x2(vlo ? ((bf16_lo(pl[p]) - mean_lo) * rstd_lo * sv[p * 2] + ov[p * 2]) : 0.f,
                          vlo ? ((bf16_hi(pl[p]) - mean_lo) * rstd_lo * sv[p * 2 + 1] + ov[p * 2 + 1]) : 0.f);
      oh[p] = pack_bf16x2(vhi ? ((bf16_lo(ph[p]) - mean_hi) * rstd_hi * sv[p * 2] + ov[p * 2]) : 0.f,
                          vhi ? ((bf16_hi(ph[p]) - mean_hi) * rstd_hi * sv[p * 2 + 1] + ov[p * 2 + 1]) : 0.f);
    }
    pt_sts128(base + pt_swz128(r_lo, c8 & 7), make_uint4(ol[0], ol[1], ol[2], ol[3]));
    pt_sts128(base + pt_swz128(r_hi, c8 & 7), make_uint4(oh[0], oh[1], oh[2], oh[3]));
  }
}

// Unified TMA PT_fwd kernel:
//   - BM=128, BH=32, 256 thr, 2 CTAs/SM (49,216 B, 128 regs, 0 B spills) for L <= 256
//   - BM=64,  BH=32, 128 thr, 3 CTAs/SM (32,832 B, 160 regs, 0 B spills) for L >  256
template <int BM, int MIN_BLOCKS, bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS,
          bool HAS_U_NEXT = false>
__global__ void __launch_bounds__(BM * 2, MIN_BLOCKS) pair_trans_tma_fwd_kernel(
    const __grid_constant__ CUtensorMap map_x,
    const __grid_constant__ CUtensorMap map_w1,
    const __grid_constant__ CUtensorMap map_w2,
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
    int64_t T,
    int L,
    float eps,
    const __nv_bfloat16* __restrict__ u_next = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  constexpr int BH = 32, kHSteps = 16;
  constexpr uint32_t kXHalf = static_cast<uint32_t>(BM) * 128u;  // 16384 or 8192
  constexpr uint32_t kW1Off = kXHalf * 2u;                       // 32768 or 16384
  constexpr uint32_t kW2Off = kW1Off + 8192u;                    // 40960 or 24576
  constexpr uint32_t kBarOff = kW2Off + 8192u;                   // 49152 or 32768

  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem);
  const uint32_t bar0 = s0 + kBarOff;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + kBarOff);

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, lm_r = lane & 15, lm_c8 = lane >> 4;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;

  if (tid == 0) {
    pt_mbar_init(bars + 0, 1u);
    pt_mbar_init(bars + 1, 1u);
    pt_mbar_init(bars + 2, 1u);
    pt_mbar_init_fence();
  }
  __syncthreads();
  if (tid == 0) {
    pt_mbar_expect_tx(bar0, kXHalf * 2u);
    pt_tma_load_2d(&map_x, s0,          bar0, 0,  static_cast<int>(row_base));
    pt_tma_load_2d(&map_x, s0 + kXHalf, bar0, 64, static_cast<int>(row_base));
    pt_mbar_expect_tx(bar0 + 8u, 8192u);
    pt_tma_load_2d_el(&map_w1, s0 + kW1Off, bar0 + 8u, 0, 0);
    pt_mbar_expect_tx(bar0 + 16u, 8192u);
    pt_tma_load_2d_el(&map_w2, s0 + kW2Off,         bar0 + 16u, 0,  0);
    pt_tma_load_2d_el(&map_w2, s0 + kW2Off + 4096u, bar0 + 16u, 64, 0);
  }
  pt_mbar_wait_parity(bar0, 0u);
  pt_ln_2x64<WRITE_STATS, HAS_PREV_STATS>(
      s0, s0 + kXHalf, row_base, T, L, seq_mask_u8, ln_scale, ln_offset,
      prev_ln_stats, tape_ln_stats_out, eps, warp_id, lane);
  __syncthreads();

  float acc_y[16][4];
  #pragma unroll
  for (int n = 0; n < 16; ++n) acc_y[n][0] = acc_y[n][1] = acc_y[n][2] = acc_y[n][3] = 0.f;

  const int row_lo = warp_id * 16 + g, row_hi = row_lo + 8;
  uint32_t ph = 0u;
  const uint32_t vflags =
      (is_pair_row_live_dyn(row_base + row_lo, T, L, seq_mask_u8) ? 1u : 0u) |
      (is_pair_row_live_dyn(row_base + row_hi, T, L, seq_mask_u8) ? 2u : 0u);

  #pragma unroll 1
  for (int hs = 0; hs < kHSteps; ++hs) {
    const int h0 = hs * BH;
    pt_mbar_wait_parity(bar0 + 8u, ph);
    float acc_h[4][4] = {};
    // Reuse a single bp[4] across np=0,1 to stay cleanly <=128 regs (0 B spills on BM=128!)
    if constexpr (BM == 64) {
      #pragma unroll
      for (int k16 = 0; k16 < 8; ++k16) {
        const uint32_t sxp = (k16 < 4) ? s0 : (s0 + kXHalf);
        uint32_t af[4], bp[4];
        ldmatrix_x4(af, sxp + pt_swz128(warp_id * 16 + lm_r, (k16 & 3) * 2 + lm_c8));
        ldmatrix_x4_trans(bp, s0 + kW1Off + pt_swz64(k16 * 16 + lm_r, lm_c8));
        uint32_t b0[2] = {bp[0], bp[1]}, b1_[2] = {bp[2], bp[3]};
        mma_m16n8k16_bf16(acc_h[0], af, b0, acc_h[0]);
        mma_m16n8k16_bf16(acc_h[1], af, b1_, acc_h[1]);
        ldmatrix_x4_trans(bp, s0 + kW1Off + pt_swz64(k16 * 16 + lm_r, 2 + lm_c8));
        b0[0] = bp[0]; b0[1] = bp[1]; b1_[0] = bp[2]; b1_[1] = bp[3];
        mma_m16n8k16_bf16(acc_h[2], af, b0, acc_h[2]);
        mma_m16n8k16_bf16(acc_h[3], af, b1_, acc_h[3]);
        // W9-BW-TMA: required on sm_120a (cu13.5) to prevent a ~80% SAVE_MASK=0/ADD_RES=1
        // chained-layer warp corruption when k16 is unrolled 8x before the b1/syncthreads boundary.
        __syncwarp();
      }
    } else {
      #pragma unroll 1
      for (int k16 = 0; k16 < 8; ++k16) {
        const uint32_t sxp = (k16 < 4) ? s0 : (s0 + kXHalf);
        uint32_t af[4], bp[4];
        ldmatrix_x4(af, sxp + pt_swz128(warp_id * 16 + lm_r, (k16 & 3) * 2 + lm_c8));
        ldmatrix_x4_trans(bp, s0 + kW1Off + pt_swz64(k16 * 16 + lm_r, lm_c8));
        uint32_t b0[2] = {bp[0], bp[1]}, b1_[2] = {bp[2], bp[3]};
        mma_m16n8k16_bf16(acc_h[0], af, b0, acc_h[0]);
        mma_m16n8k16_bf16(acc_h[1], af, b1_, acc_h[1]);
        ldmatrix_x4_trans(bp, s0 + kW1Off + pt_swz64(k16 * 16 + lm_r, 2 + lm_c8));
        b0[0] = bp[0]; b0[1] = bp[1]; b1_[0] = bp[2]; b1_[1] = bp[3];
        mma_m16n8k16_bf16(acc_h[2], af, b0, acc_h[2]);
        mma_m16n8k16_bf16(acc_h[3], af, b1_, acc_h[3]);
      }
    }

    __syncwarp();
    uint32_t h_bf16[2][4];
    uint32_t m_lo = 0u, m_hi = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j * 8 + 2 * t));
      const uint32_t bb = pack_bf16x2(bv.x, bv.y);
      const uint32_t pl = add_bf16x2_rn(pack_bf16x2(acc_h[j][0], acc_h[j][1]), bb);
      const uint32_t ph_ = add_bf16x2_rn(pack_bf16x2(acc_h[j][2], acc_h[j][3]), bb);
      if constexpr (SAVE_MASK) {
        const int bit = j * 8 + 2 * t;
        m_lo |= (bf16_gt0_bit(pl) << bit) | (bf16_gt0_bit(pl >> 16) << (bit + 1));
        m_hi |= (bf16_gt0_bit(ph_) << bit) | (bf16_gt0_bit(ph_ >> 16) << (bit + 1));
      }
      if ((j & 1) == 0) { h_bf16[j >> 1][0] = max_bf16x2_zero(pl); h_bf16[j >> 1][1] = max_bf16x2_zero(ph_); }
      else              { h_bf16[j >> 1][2] = max_bf16x2_zero(pl); h_bf16[j >> 1][3] = max_bf16x2_zero(ph_); }
    }
    if constexpr (SAVE_MASK) {
      m_lo |= __shfl_xor_sync(0xffffffffu, m_lo, 1); m_lo |= __shfl_xor_sync(0xffffffffu, m_lo, 2);
      m_hi |= __shfl_xor_sync(0xffffffffu, m_hi, 1); m_hi |= __shfl_xor_sync(0xffffffffu, m_hi, 2);
      if (t == 0) {
        const int wg = h0 >> 5;
        const int64_t rl = row_base + row_lo, rh = row_base + row_hi;
        if (rl < T) relu_mask_u32[rl * kMaskWords + wg] = (vflags & 1u) ? m_lo : 0u;
        if (rh < T) relu_mask_u32[rh * kMaskWords + wg] = (vflags & 2u) ? m_hi : 0u;
      }
    }

    pt_fence_proxy_async();
    __syncthreads();
    if (hs + 1 < kHSteps && tid == 0) {
      pt_mbar_expect_tx(bar0 + 8u, 8192u);
      pt_tma_load_2d_el(&map_w1, s0 + kW1Off, bar0 + 8u, h0 + BH, 0);
    }
    pt_mbar_wait_parity(bar0 + 16u, ph);
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int wk = kt * 16 + lm_r;
      #pragma unroll
      for (int np = 0; np < 8; ++np) {
        const uint32_t sW2p = s0 + kW2Off + ((np < 4) ? 0u : 4096u);
        uint32_t bp[4];
        ldmatrix_x4_trans(bp, sW2p + pt_swz128(wk, (np & 3) * 2 + lm_c8));
        uint32_t b0[2] = {bp[0], bp[1]}, b1_[2] = {bp[2], bp[3]};
        mma_m16n8k16_bf16(acc_y[np * 2 + 0], h_bf16[kt], b0, acc_y[np * 2 + 0]);
        mma_m16n8k16_bf16(acc_y[np * 2 + 1], h_bf16[kt], b1_, acc_y[np * 2 + 1]);
      }
    }
    __syncwarp();
    pt_fence_proxy_async();
    __syncthreads();
    if (hs + 1 < kHSteps && tid == 0) {
      pt_mbar_expect_tx(bar0 + 16u, 8192u);
      pt_tma_load_2d_el(&map_w2, s0 + kW2Off,         bar0 + 16u, 0,  h0 + BH);
      pt_tma_load_2d_el(&map_w2, s0 + kW2Off + 4096u, bar0 + 16u, 64, h0 + BH);
    }
    ph ^= 1u;
  }

  const int64_t rl = row_base + row_lo, rh = row_base + row_hi;
  const bool vlo = (vflags & 1u) != 0u, vhi = (vflags & 2u) != 0u;
  #pragma unroll
  for (int n = 0; n < 16; n += 4) {
    uint32_t plo[4], phi[4];
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int ni = n + sub, col = ni * 8 + 2 * t;
      const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + col));
      const uint32_t bb = pack_bf16x2(bv.x, bv.y);
      uint32_t yl = add_bf16x2_rn(pack_bf16x2(acc_y[ni][0], acc_y[ni][1]), bb);
      uint32_t yh = add_bf16x2_rn(pack_bf16x2(acc_y[ni][2], acc_y[ni][3]), bb);
      if constexpr (ADD_RES) {
        if (vlo) yl = add_bf16x2_rn(*reinterpret_cast<const uint32_t*>(z_in + rl * kCz + col), yl);
        if (vhi) yh = add_bf16x2_rn(*reinterpret_cast<const uint32_t*>(z_in + rh * kCz + col), yh);
      }
      if constexpr (HAS_U_NEXT) {
        if (vlo) yl = add_bf16x2_rn(yl, *reinterpret_cast<const uint32_t*>(u_next + rl * kCz + col));
        if (vhi) yh = add_bf16x2_rn(yh, *reinterpret_cast<const uint32_t*>(u_next + rh * kCz + col));
      }
      plo[sub] = vlo ? yl : 0u;
      phi[sub] = vhi ? yh : 0u;
    }
    if (rl < T) {
      *reinterpret_cast<uint32_t*>(z_out + rl * kCz + n * 8 + 2 * t) = plo[0];
      *reinterpret_cast<uint32_t*>(z_out + rl * kCz + (n + 1) * 8 + 2 * t) = plo[1];
      *reinterpret_cast<uint32_t*>(z_out + rl * kCz + (n + 2) * 8 + 2 * t) = plo[2];
      *reinterpret_cast<uint32_t*>(z_out + rl * kCz + (n + 3) * 8 + 2 * t) = plo[3];
    }
    if (rh < T) {
      *reinterpret_cast<uint32_t*>(z_out + rh * kCz + n * 8 + 2 * t) = phi[0];
      *reinterpret_cast<uint32_t*>(z_out + rh * kCz + (n + 1) * 8 + 2 * t) = phi[1];
      *reinterpret_cast<uint32_t*>(z_out + rh * kCz + (n + 2) * 8 + 2 * t) = phi[2];
      *reinterpret_cast<uint32_t*>(z_out + rh * kCz + (n + 3) * 8 + 2 * t) = phi[3];
    }
  }
#else
  (void)map_x; (void)map_w1; (void)map_w2;
  (void)z_in; (void)z_out; (void)relu_mask_u32; (void)tape_ln_stats_out;
  (void)prev_ln_stats; (void)seq_mask_u8; (void)ln_scale; (void)ln_offset;
  (void)b1; (void)b2; (void)T; (void)L; (void)eps; (void)u_next;
#endif
}

#endif  // !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)

// ============================================================================
// W15-3 Portable cp.async v6 Forward Kernel (sm_80/86/89/120a)
//   BM=64, BH=64, 128 thr, 2 CTAs/SM, 49,152 B SMEM (8 hs steps -> half barriers!)
//   __hgt2_mask + 4x PRMT + register-accumulated uint4 mask writes + sX uint4 epilogue.
// ============================================================================
template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool HAS_U_NEXT = false>
__global__ void __launch_bounds__(128, 2) pair_trans_fwd_cp_bh64_v6_kernel(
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
    PtFD fd,
    float eps,
    bool ef_writes,
    const __nv_bfloat16* __restrict__ u_next = nullptr) {
  constexpr int kCH = 8, kW1C = 1024, kW2C = 1024;
  extern __shared__ uint4 smem_raw[];
  uint4* sX = smem_raw;
  uint4* sW1 = sX + 1024;
  uint4* sW2 = sW1 + kW1C;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, lr = lane & 15, lc = lane >> 4;
  const int64_t rb = static_cast<int64_t>(blockIdx.x) * 64;
  const uint4* w1_g = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_g = reinterpret_cast<const uint4*>(w2);
  #pragma unroll
  for (int i = tid; i < 1024; i += 128) {
    const int r = i >> 4, c = i & 15;
    const int64_t rg = rb + r;
    const bool ok = fd.live(rg, T, seq_mask_u8);
    cp_async_16b_z(smem_u32(&sX[swz_chunk<16>(r, c)]),
                   reinterpret_cast<const uint4*>(z_in + (ok ? rg : 0) * kCz) + c, ok);
  }
  #pragma unroll
  for (int i = tid; i < 1024; i += 128) {
    cp_async_16b(smem_u32(&sW1[swz_chunk<kCH>(i >> 3, i & 7)]),
                 w1_g + (i >> 3) * 64 + (i & 7));
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int rlo = wid * 16 + g, rhi = rlo + 8;
  const bool vlo = fd.live(rb + rlo, T, seq_mask_u8);
  const bool vhi = fd.live(rb + rhi, T, seq_mask_u8);
  {
    float ml = 0.f, rl = 0.f, mh = 0.f, rh = 0.f;
    if constexpr (HAS_PREV_STATS) {
      if (vlo) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + (rb + rlo) * 2); ml = st.x; rl = st.y; }
      if (vhi) { float2 st = *reinterpret_cast<const float2*>(prev_ln_stats + (rb + rhi) * 2); mh = st.x; rh = st.y; }
    } else {
      float sl = 0.f, sh = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        const uint4 vl = sX[swz_chunk<16>(rlo, c8)], vh = sX[swz_chunk<16>(rhi, c8)];
        sl += bf16_lo(vl.x)+bf16_hi(vl.x)+bf16_lo(vl.y)+bf16_hi(vl.y)+bf16_lo(vl.z)+bf16_hi(vl.z)+bf16_lo(vl.w)+bf16_hi(vl.w);
        sh += bf16_lo(vh.x)+bf16_hi(vh.x)+bf16_lo(vh.y)+bf16_hi(vh.y)+bf16_lo(vh.z)+bf16_hi(vh.z)+bf16_lo(vh.w)+bf16_hi(vh.w);
      }
      sl += __shfl_xor_sync(0xffffffffu, sl, 1); sl += __shfl_xor_sync(0xffffffffu, sl, 2);
      sh += __shfl_xor_sync(0xffffffffu, sh, 1); sh += __shfl_xor_sync(0xffffffffu, sh, 2);
      ml = vlo ? (sl * kInvCz) : 0.f;
      mh = vhi ? (sh * kInvCz) : 0.f;
      float vl_ = 0.f, vh_ = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        const uint4 vl = sX[swz_chunk<16>(rlo, c8)], vh = sX[swz_chunk<16>(rhi, c8)];
        const uint32_t pl[4] = {vl.x, vl.y, vl.z, vl.w}, ph[4] = {vh.x, vh.y, vh.z, vh.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float dl0 = bf16_lo(pl[p]) - ml, dl1 = bf16_hi(pl[p]) - ml;
          const float dh0 = bf16_lo(ph[p]) - mh, dh1 = bf16_hi(ph[p]) - mh;
          vl_ += dl0 * dl0 + dl1 * dl1;
          vh_ += dh0 * dh0 + dh1 * dh1;
        }
      }
      vl_ += __shfl_xor_sync(0xffffffffu, vl_, 1); vl_ += __shfl_xor_sync(0xffffffffu, vl_, 2);
      vh_ += __shfl_xor_sync(0xffffffffu, vh_, 1); vh_ += __shfl_xor_sync(0xffffffffu, vh_, 2);
      rl = vlo ? rsqrtf(vl_ * kInvCz + eps) : 0.f;
      rh = vhi ? rsqrtf(vh_ * kInvCz + eps) : 0.f;
    }
    if constexpr (WRITE_STATS) {
      if (t == 0 && tape_ln_stats_out != nullptr) {
        if (rb + rlo < T) *reinterpret_cast<float2*>(tape_ln_stats_out + (rb + rlo) * 2) = vlo ? make_float2(ml, rl) : make_float2(0.f, 0.f);
        if (rb + rhi < T) *reinterpret_cast<float2*>(tape_ln_stats_out + (rb + rhi) * 2) = vhi ? make_float2(mh, rh) : make_float2(0.f, 0.f);
      }
    }
    const float4* sc4 = reinterpret_cast<const float4*>(ln_scale);
    const float4* of4 = reinterpret_cast<const float4*>(ln_offset);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      const uint4 vl = sX[swz_chunk<16>(rlo, c8)], vh = sX[swz_chunk<16>(rhi, c8)];
      const uint32_t pl[4] = {vl.x, vl.y, vl.z, vl.w}, ph[4] = {vh.x, vh.y, vh.z, vh.w};
      const float4 s0 = __ldg(sc4 + c8 * 2), s1 = __ldg(sc4 + c8 * 2 + 1);
      const float4 o0 = __ldg(of4 + c8 * 2), o1 = __ldg(of4 + c8 * 2 + 1);
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
      uint32_t ol[4], oh[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        ol[p] = pack_bf16x2(vlo ? ((bf16_lo(pl[p]) - ml) * rl * sv[2 * p] + ov[2 * p]) : 0.f,
                            vlo ? ((bf16_hi(pl[p]) - ml) * rl * sv[2 * p + 1] + ov[2 * p + 1]) : 0.f);
        oh[p] = pack_bf16x2(vhi ? ((bf16_lo(ph[p]) - mh) * rh * sv[2 * p] + ov[2 * p]) : 0.f,
                            vhi ? ((bf16_hi(ph[p]) - mh) * rh * sv[2 * p + 1] + ov[2 * p + 1]) : 0.f);
      }
      sX[swz_chunk<16>(rlo, c8)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
      sX[swz_chunk<16>(rhi, c8)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
    }
    __syncwarp();
  }

  float acc_y[16][4];
  #pragma unroll
  for (int n = 0; n < 16; ++n) acc_y[n][0] = acc_y[n][1] = acc_y[n][2] = acc_y[n][3] = 0.f;
  uint4 ml4 = make_uint4(0u, 0u, 0u, 0u), mh4 = make_uint4(0u, 0u, 0u, 0u);

  #pragma unroll 1
  for (int hs = 0; hs < 8; ++hs) {
    const int h0 = hs * 64;
    #pragma unroll
    for (int i = tid; i < kW2C; i += 128) {
      cp_async_16b(smem_u32(&sW2[swz_chunk<16>(i >> 4, i & 15)]), w2_g + h0 * 16 + i);
    }
    cp_async_commit();
    float acc_h[8][4] = {};
    #pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sX[swz_chunk<16>(wid * 16 + lr, k16 * 2 + lc)]));
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bp[4];
        ldmatrix_x4_trans(bp, smem_u32(&sW1[swz_chunk<kCH>(k16 * 16 + lr, np * 2 + lc)]));
        uint32_t b0[2] = {bp[0], bp[1]}, b1_[2] = {bp[2], bp[3]};
        mma_m16n8k16_bf16(acc_h[np * 2], af, b0, acc_h[np * 2]);
        mma_m16n8k16_bf16(acc_h[np * 2 + 1], af, b1_, acc_h[np * 2 + 1]);
      }
    }
    uint32_t hb[4][4], mlo[2], mhi[2];
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
      uint32_t gl[4], gh[4];
      #pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int j = w * 4 + sub;
        const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j * 8 + 2 * t));
        const uint32_t bb = pack_bf16x2(bv.x, bv.y);
        const uint32_t pl = add_bf16x2_rn(pack_bf16x2(acc_h[j][0], acc_h[j][1]), bb);
        const uint32_t ph_ = add_bf16x2_rn(pack_bf16x2(acc_h[j][2], acc_h[j][3]), bb);
        if constexpr (SAVE_MASK) { gl[sub] = pt_v6_hgt0_b32(pl); gh[sub] = pt_v6_hgt0_b32(ph_); }
        if ((j & 1) == 0) { hb[j >> 1][0] = max_bf16x2_zero(pl); hb[j >> 1][1] = max_bf16x2_zero(ph_); }
        else              { hb[j >> 1][2] = max_bf16x2_zero(pl); hb[j >> 1][3] = max_bf16x2_zero(ph_); }
      }
      if constexpr (SAVE_MASK) {
        uint32_t ml = pt_v6_pack_4_hgt0(gl[0], gl[1], gl[2], gl[3]) << (2 * t);
        uint32_t mh = pt_v6_pack_4_hgt0(gh[0], gh[1], gh[2], gh[3]) << (2 * t);
        ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
        mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
        mlo[w] = vlo ? ml : 0u;
        mhi[w] = vhi ? mh : 0u;
      }
    }
    if constexpr (SAVE_MASK) {
      const int q = hs & 1;
      if (q == 0) { ml4.x = mlo[0]; ml4.y = mlo[1]; mh4.x = mhi[0]; mh4.y = mhi[1]; }
      else {
        ml4.z = mlo[0]; ml4.w = mlo[1]; mh4.z = mhi[0]; mh4.w = mhi[1];
        if (t == 0) {
          const int wg = (hs - 1) * 2;
          if (rb + rlo < T) st_u4_pol(relu_mask_u32 + (rb + rlo) * kMaskWords + wg, ml4, ef_writes);
          if (rb + rhi < T) st_u4_pol(relu_mask_u32 + (rb + rhi) * kMaskWords + wg, mh4, ef_writes);
        }
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    if (hs + 1 < 8) {
      const int n8b = (h0 + 64) >> 3;
      #pragma unroll
      for (int i = tid; i < kW1C; i += 128) {
        cp_async_16b(smem_u32(&sW1[swz_chunk<kCH>(i >> 3, i & 7)]),
                     w1_g + (i >> 3) * 64 + n8b + (i & 7));
      }
      cp_async_commit();
    }
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int wk = kt * 16 + lr;
      #pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bp[4];
        ldmatrix_x4_trans(bp, smem_u32(&sW2[swz_chunk<16>(wk, np * 2 + lc)]));
        uint32_t b0[2] = {bp[0], bp[1]}, b1_[2] = {bp[2], bp[3]};
        mma_m16n8k16_bf16(acc_y[np * 2], hb[kt], b0, acc_y[np * 2]);
        mma_m16n8k16_bf16(acc_y[np * 2 + 1], hb[kt], b1_, acc_y[np * 2 + 1]);
      }
    }
    if (hs + 1 < 8) { cp_async_wait<0>(); __syncthreads(); }
  }
  __syncthreads();
  #pragma unroll
  for (int n = 0; n < 16; ++n) {
    const int col = n * 8 + 2 * t;
    const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + col));
    const uint32_t bb = pack_bf16x2(bv.x, bv.y);
    *(reinterpret_cast<uint32_t*>(&sX[swz_chunk<16>(rlo, n)]) + t) =
        add_bf16x2_rn(pack_bf16x2(acc_y[n][0], acc_y[n][1]), bb);
    *(reinterpret_cast<uint32_t*>(&sX[swz_chunk<16>(rhi, n)]) + t) =
        add_bf16x2_rn(pack_bf16x2(acc_y[n][2], acc_y[n][3]), bb);
  }
  __syncthreads();
  #pragma unroll
  for (int i = tid; i < 1024; i += 128) {
    const int r = i >> 4, c = i & 15;
    const int64_t rg = rb + r;
    if (rg >= T) continue;
    uint4 ov = make_uint4(0u, 0u, 0u, 0u);
    if (fd.live(rg, T, seq_mask_u8)) {
      ov = sX[swz_chunk<16>(r, c)];
      if constexpr (ADD_RES) {
        const uint4 rv = __ldg(reinterpret_cast<const uint4*>(z_in + rg * kCz + c * 8));
        ov.x = add_bf16x2_rn(rv.x, ov.x); ov.y = add_bf16x2_rn(rv.y, ov.y);
        ov.z = add_bf16x2_rn(rv.z, ov.z); ov.w = add_bf16x2_rn(rv.w, ov.w);
      }
      if constexpr (HAS_U_NEXT) {
        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_next + rg * kCz + c * 8));
        ov.x = add_bf16x2_rn(ov.x, uv.x); ov.y = add_bf16x2_rn(ov.y, uv.y);
        ov.z = add_bf16x2_rn(ov.z, uv.z); ov.w = add_bf16x2_rn(ov.w, uv.w);
      }
    }
    st_u4_pol(z_out + rg * kCz + c * 8, ov, ef_writes);
  }
}

#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
// ============================================================================
// W15-3 Blackwell sm_120a TMA v6 Kernels (0 B stack, 0 B spills):
//   - pair_trans_r1f_tma_bm64_db_kernel:  3 CTAs/SM, 32,832 B, DB sW1 (-8.7..-14.6%)
//   - pair_trans_tma_fwd_v6_bm64_kernel:  3 CTAs/SM, 32,832 B, PRMT+u4+sX epi (-4.3..-11.8%)
//   - pair_trans_bwd_tma_v6_kernel:       BM=64 3-CTA / BM=128 2-CTA (-3.1..-5.3%)
// ============================================================================
__global__ void __launch_bounds__(128, 3) pair_trans_r1f_tma_bm64_db_kernel(
    const __grid_constant__ CUtensorMap map_x,
    const __grid_constant__ CUtensorMap map_w1,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ tape_ln_stats_out,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    const float* __restrict__ ln_offset,
    const float* __restrict__ b1,
    int64_t T,
    int L,
    PtFD fd,
    float eps,
    bool ef_writes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr uint32_t kXH = 8192u, kW1B = 8192u, kW1Off = 16384u, kBarOff = 32768u;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem), bar0 = s0 + kBarOff;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + kBarOff);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, lr = lane & 15, lc = lane >> 4;
  const int64_t rb = static_cast<int64_t>(blockIdx.x) * 64;
  if (tid == 0) {
    pt_mbar_init(bars + 0, 1u);
    pt_mbar_init(bars + 1, 1u);
    pt_mbar_init(bars + 2, 1u);
    pt_mbar_init_fence();
  }
  __syncthreads();
  if (tid == 0) {
    pt_mbar_expect_tx(bar0, kXH * 2u);
    pt_tma_load_2d(&map_x, s0, bar0, 0, static_cast<int>(rb));
    pt_tma_load_2d(&map_x, s0 + kXH, bar0, 64, static_cast<int>(rb));
    pt_mbar_expect_tx(bar0 + 8u, kW1B);
    pt_tma_load_2d_el(&map_w1, s0 + kW1Off, bar0 + 8u, 0, 0);
  }
  pt_mbar_wait_parity(bar0, 0u);
  pt_ln_2x64<true, false>(
      s0, s0 + kXH, rb, T, L, seq_mask_u8, ln_scale, ln_offset,
      nullptr, tape_ln_stats_out, eps, wid, lane);
  __syncwarp();
  const int rlo = wid * 16 + g, rhi = rlo + 8;
  const bool vlo = fd.live(rb + rlo, T, seq_mask_u8);
  const bool vhi = fd.live(rb + rhi, T, seq_mask_u8);
  uint32_t ph0 = 0u, ph1 = 0u;
  uint4 ml4 = make_uint4(0u, 0u, 0u, 0u), mh4 = make_uint4(0u, 0u, 0u, 0u);
  #pragma unroll 1
  for (int hs = 0; hs < 16; ++hs) {
    const int sl = hs & 1, h0 = hs * 32;
    if (hs + 1 < 16 && tid == 0) {
      const int nsl = sl ^ 1;
      const uint32_t nb = bar0 + static_cast<uint32_t>(1 + nsl) * 8u;
      pt_mbar_expect_tx(nb, kW1B);
      pt_tma_load_2d_el(&map_w1, s0 + kW1Off + static_cast<uint32_t>(nsl) * kW1B, nb, h0 + 32, 0);
    }
    if (sl == 0) { pt_mbar_wait_parity(bar0 + 8u, ph0); ph0 ^= 1u; }
    else         { pt_mbar_wait_parity(bar0 + 16u, ph1); ph1 ^= 1u; }
    const uint32_t sw1 = s0 + kW1Off + static_cast<uint32_t>(sl) * kW1B;
    float acc_h[4][4] = {};
    #pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
      const uint32_t sxp = (k16 < 4) ? s0 : (s0 + kXH);
      uint32_t af[4], bp[4];
      ldmatrix_x4(af, sxp + pt_swz128(wid * 16 + lr, (k16 & 3) * 2 + lc));
      ldmatrix_x4_trans(bp, sw1 + pt_swz64(k16 * 16 + lr, lc));
      uint32_t b0[2] = {bp[0], bp[1]}, b1_[2] = {bp[2], bp[3]};
      mma_m16n8k16_bf16(acc_h[0], af, b0, acc_h[0]);
      mma_m16n8k16_bf16(acc_h[1], af, b1_, acc_h[1]);
      ldmatrix_x4_trans(bp, sw1 + pt_swz64(k16 * 16 + lr, 2 + lc));
      b0[0] = bp[0]; b0[1] = bp[1]; b1_[0] = bp[2]; b1_[1] = bp[3];
      mma_m16n8k16_bf16(acc_h[2], af, b0, acc_h[2]);
      mma_m16n8k16_bf16(acc_h[3], af, b1_, acc_h[3]);
    }
    uint32_t gl[4], gh[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j * 8 + 2 * t));
      const uint32_t bb = pack_bf16x2(bv.x, bv.y);
      const uint32_t pl = add_bf16x2_rn(pack_bf16x2(acc_h[j][0], acc_h[j][1]), bb);
      const uint32_t ph_ = add_bf16x2_rn(pack_bf16x2(acc_h[j][2], acc_h[j][3]), bb);
      gl[j] = pt_v6_hgt0_b32(pl);
      gh[j] = pt_v6_hgt0_b32(ph_);
    }
    uint32_t ml = pt_v6_pack_4_hgt0(gl[0], gl[1], gl[2], gl[3]) << (2 * t);
    uint32_t mh = pt_v6_pack_4_hgt0(gh[0], gh[1], gh[2], gh[3]) << (2 * t);
    ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
    mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
    const uint32_t mlv = vlo ? ml : 0u, mhv = vhi ? mh : 0u;
    const int q = hs & 3;
    if (q == 0) { ml4.x = mlv; mh4.x = mhv; }
    else if (q == 1) { ml4.y = mlv; mh4.y = mhv; }
    else if (q == 2) { ml4.z = mlv; mh4.z = mhv; }
    else {
      ml4.w = mlv; mh4.w = mhv;
      if (t == 0) {
        if (rb + rlo < T) st_u4_pol(relu_mask_u32 + (rb + rlo) * kMaskWords + (hs - 3), ml4, ef_writes);
        if (rb + rhi < T) st_u4_pol(relu_mask_u32 + (rb + rhi) * kMaskWords + (hs - 3), mh4, ef_writes);
      }
    }
    if (hs + 1 < 16) { pt_fence_proxy_async(); __syncthreads(); }
  }
#else
  (void)map_x; (void)map_w1; (void)relu_mask_u32; (void)tape_ln_stats_out;
  (void)seq_mask_u8; (void)ln_scale; (void)ln_offset; (void)b1; (void)T; (void)L;
  (void)fd; (void)eps; (void)ef_writes;
#endif
}

template <bool SAVE_MASK, bool ADD_RES, bool WRITE_STATS, bool HAS_PREV_STATS, bool HAS_U_NEXT = false>
__global__ void __launch_bounds__(128, 3) pair_trans_tma_fwd_v6_bm64_kernel(
    const __grid_constant__ CUtensorMap map_x,
    const __grid_constant__ CUtensorMap map_w1,
    const __grid_constant__ CUtensorMap map_w2,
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
    int64_t T,
    int L,
    PtFD fd,
    float eps,
    bool ef_writes,
    const __nv_bfloat16* __restrict__ u_next = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr uint32_t kXH = 8192u, kW1Off = 16384u, kW2Off = 24576u, kBarOff = 32768u;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem), bar0 = s0 + kBarOff;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + kBarOff);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, lr = lane & 15, lc = lane >> 4;
  const int64_t rb = static_cast<int64_t>(blockIdx.x) * 64;
  if (tid == 0) {
    pt_mbar_init(bars + 0, 1u);
    pt_mbar_init(bars + 1, 1u);
    pt_mbar_init(bars + 2, 1u);
    pt_mbar_init_fence();
  }
  __syncthreads();
  if (tid == 0) {
    pt_mbar_expect_tx(bar0, kXH * 2u);
    pt_tma_load_2d(&map_x, s0, bar0, 0, static_cast<int>(rb));
    pt_tma_load_2d(&map_x, s0 + kXH, bar0, 64, static_cast<int>(rb));
    pt_mbar_expect_tx(bar0 + 8u, 8192u);
    pt_tma_load_2d_el(&map_w1, s0 + kW1Off, bar0 + 8u, 0, 0);
    pt_mbar_expect_tx(bar0 + 16u, 8192u);
    pt_tma_load_2d_el(&map_w2, s0 + kW2Off, bar0 + 16u, 0, 0);
    pt_tma_load_2d_el(&map_w2, s0 + kW2Off + 4096u, bar0 + 16u, 64, 0);
  }
  pt_mbar_wait_parity(bar0, 0u);
  pt_ln_2x64<WRITE_STATS, HAS_PREV_STATS>(
      s0, s0 + kXH, rb, T, L, seq_mask_u8, ln_scale, ln_offset,
      prev_ln_stats, tape_ln_stats_out, eps, wid, lane);
  __syncthreads();
  float acc_y[16][4];
  #pragma unroll
  for (int n = 0; n < 16; ++n) acc_y[n][0] = acc_y[n][1] = acc_y[n][2] = acc_y[n][3] = 0.f;
  const int rlo = wid * 16 + g, rhi = rlo + 8;
  const bool vlo = fd.live(rb + rlo, T, seq_mask_u8);
  const bool vhi = fd.live(rb + rhi, T, seq_mask_u8);
  uint32_t ph = 0u;
  uint4 ml4 = make_uint4(0u, 0u, 0u, 0u), mh4 = make_uint4(0u, 0u, 0u, 0u);
  #pragma unroll 1
  for (int hs = 0; hs < 16; ++hs) {
    const int h0 = hs * 32;
    pt_mbar_wait_parity(bar0 + 8u, ph);
    float acc_h[4][4] = {};
    #pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
      const uint32_t sxp = (k16 < 4) ? s0 : (s0 + kXH);
      uint32_t af[4], bp[4];
      ldmatrix_x4(af, sxp + pt_swz128(wid * 16 + lr, (k16 & 3) * 2 + lc));
      ldmatrix_x4_trans(bp, s0 + kW1Off + pt_swz64(k16 * 16 + lr, lc));
      uint32_t b0[2] = {bp[0], bp[1]}, b1_[2] = {bp[2], bp[3]};
      mma_m16n8k16_bf16(acc_h[0], af, b0, acc_h[0]);
      mma_m16n8k16_bf16(acc_h[1], af, b1_, acc_h[1]);
      ldmatrix_x4_trans(bp, s0 + kW1Off + pt_swz64(k16 * 16 + lr, 2 + lc));
      b0[0] = bp[0]; b0[1] = bp[1]; b1_[0] = bp[2]; b1_[1] = bp[3];
      mma_m16n8k16_bf16(acc_h[2], af, b0, acc_h[2]);
      mma_m16n8k16_bf16(acc_h[3], af, b1_, acc_h[3]);
      // Preserve W9 cu13.5 unrolled k16 warp barrier safety on sm_120a.
      __syncwarp();
    }
    __syncwarp();
    uint32_t hb[2][4], gl[4], gh[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 bv = __ldg(reinterpret_cast<const float2*>(b1 + h0 + j * 8 + 2 * t));
      const uint32_t bb = pack_bf16x2(bv.x, bv.y);
      const uint32_t pl = add_bf16x2_rn(pack_bf16x2(acc_h[j][0], acc_h[j][1]), bb);
      const uint32_t ph_ = add_bf16x2_rn(pack_bf16x2(acc_h[j][2], acc_h[j][3]), bb);
      if constexpr (SAVE_MASK) { gl[j] = pt_v6_hgt0_b32(pl); gh[j] = pt_v6_hgt0_b32(ph_); }
      if ((j & 1) == 0) { hb[j >> 1][0] = max_bf16x2_zero(pl); hb[j >> 1][1] = max_bf16x2_zero(ph_); }
      else              { hb[j >> 1][2] = max_bf16x2_zero(pl); hb[j >> 1][3] = max_bf16x2_zero(ph_); }
    }
    if constexpr (SAVE_MASK) {
      uint32_t ml = pt_v6_pack_4_hgt0(gl[0], gl[1], gl[2], gl[3]) << (2 * t);
      uint32_t mh = pt_v6_pack_4_hgt0(gh[0], gh[1], gh[2], gh[3]) << (2 * t);
      ml |= __shfl_xor_sync(0xffffffffu, ml, 1); ml |= __shfl_xor_sync(0xffffffffu, ml, 2);
      mh |= __shfl_xor_sync(0xffffffffu, mh, 1); mh |= __shfl_xor_sync(0xffffffffu, mh, 2);
      const uint32_t mlv = vlo ? ml : 0u, mhv = vhi ? mh : 0u;
      const int q = hs & 3;
      if (q == 0) { ml4.x = mlv; mh4.x = mhv; }
      else if (q == 1) { ml4.y = mlv; mh4.y = mhv; }
      else if (q == 2) { ml4.z = mlv; mh4.z = mhv; }
      else {
        ml4.w = mlv; mh4.w = mhv;
        if (t == 0) {
          if (rb + rlo < T) st_u4_pol(relu_mask_u32 + (rb + rlo) * kMaskWords + (hs - 3), ml4, ef_writes);
          if (rb + rhi < T) st_u4_pol(relu_mask_u32 + (rb + rhi) * kMaskWords + (hs - 3), mh4, ef_writes);
        }
      }
    }
    pt_fence_proxy_async();
    __syncthreads();
    if (hs + 1 < 16 && tid == 0) {
      pt_mbar_expect_tx(bar0 + 8u, 8192u);
      pt_tma_load_2d_el(&map_w1, s0 + kW1Off, bar0 + 8u, h0 + 32, 0);
    }
    pt_mbar_wait_parity(bar0 + 16u, ph);
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int wk = kt * 16 + lr;
      #pragma unroll
      for (int np = 0; np < 8; ++np) {
        const uint32_t sp_ = s0 + kW2Off + ((np < 4) ? 0u : 4096u);
        uint32_t bp[4];
        ldmatrix_x4_trans(bp, sp_ + pt_swz128(wk, (np & 3) * 2 + lc));
        uint32_t b0[2] = {bp[0], bp[1]}, b1_[2] = {bp[2], bp[3]};
        mma_m16n8k16_bf16(acc_y[np * 2], hb[kt], b0, acc_y[np * 2]);
        mma_m16n8k16_bf16(acc_y[np * 2 + 1], hb[kt], b1_, acc_y[np * 2 + 1]);
      }
    }
    __syncwarp();
    if (hs + 1 < 16) {
      pt_fence_proxy_async();
      __syncthreads();
      if (tid == 0) {
        pt_mbar_expect_tx(bar0 + 16u, 8192u);
        pt_tma_load_2d_el(&map_w2, s0 + kW2Off, bar0 + 16u, 0, h0 + 32);
        pt_tma_load_2d_el(&map_w2, s0 + kW2Off + 4096u, bar0 + 16u, 64, h0 + 32);
      }
    }
    ph ^= 1u;
  }
  __syncthreads();
  #pragma unroll
  for (int n = 0; n < 16; ++n) {
    const int col = n * 8 + 2 * t;
    const float2 bv = __ldg(reinterpret_cast<const float2*>(b2 + col));
    const uint32_t bb = pack_bf16x2(bv.x, bv.y);
    const uint32_t base = (n < 8) ? s0 : (s0 + kXH);
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(base + pt_swz128(rlo, n & 7) + static_cast<uint32_t>(t) * 4u),
                 "r"(add_bf16x2_rn(pack_bf16x2(acc_y[n][0], acc_y[n][1]), bb)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(base + pt_swz128(rhi, n & 7) + static_cast<uint32_t>(t) * 4u),
                 "r"(add_bf16x2_rn(pack_bf16x2(acc_y[n][2], acc_y[n][3]), bb)) : "memory");
  }
  __syncthreads();
  #pragma unroll
  for (int i = tid; i < 64 * 16; i += 128) {
    const int r = i >> 4, c8 = i & 15;
    const int64_t rg = rb + r;
    if (rg >= T) continue;
    uint4 ov = make_uint4(0u, 0u, 0u, 0u);
    if (fd.live(rg, T, seq_mask_u8)) {
      ov = pt_lds128(((c8 < 8) ? s0 : (s0 + kXH)) + pt_swz128(r, c8 & 7));
      if constexpr (ADD_RES) {
        const uint4 rv = __ldg(reinterpret_cast<const uint4*>(z_in + rg * kCz + c8 * 8));
        ov.x = add_bf16x2_rn(rv.x, ov.x); ov.y = add_bf16x2_rn(rv.y, ov.y);
        ov.z = add_bf16x2_rn(rv.z, ov.z); ov.w = add_bf16x2_rn(rv.w, ov.w);
      }
      if constexpr (HAS_U_NEXT) {
        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(u_next + rg * kCz + c8 * 8));
        ov.x = add_bf16x2_rn(ov.x, uv.x); ov.y = add_bf16x2_rn(ov.y, uv.y);
        ov.z = add_bf16x2_rn(ov.z, uv.z); ov.w = add_bf16x2_rn(ov.w, uv.w);
      }
    }
    st_u4_pol(z_out + rg * kCz + c8 * 8, ov, ef_writes);
  }
#else
  (void)map_x; (void)map_w1; (void)map_w2; (void)z_in; (void)z_out;
  (void)relu_mask_u32; (void)tape_ln_stats_out; (void)prev_ln_stats;
  (void)seq_mask_u8; (void)ln_scale; (void)ln_offset; (void)b1; (void)b2;
  (void)T; (void)L; (void)fd; (void)eps; (void)ef_writes; (void)u_next;
#endif
}

template <int BM, int MIN_BLOCKS, bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(BM * 2, MIN_BLOCKS) pair_trans_bwd_tma_v6_kernel(
    const __grid_constant__ CUtensorMap map_dy,
    const __grid_constant__ CUtensorMap map_w1,
    const __grid_constant__ CUtensorMap map_w2,
    const __nv_bfloat16* z_in,
    const __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* dz_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const uint8_t* __restrict__ seq_mask_u8,
    const float* __restrict__ ln_scale,
    int64_t T,
    PtFD fd,
    float eps,
    bool ef_writes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int kThr = BM * 2;
  constexpr uint32_t kDYH = static_cast<uint32_t>(BM) * 128u;
  constexpr uint32_t kW1Off = kDYH * 2u, kW2Off = kW1Off + 8192u, kBarOff = kW2Off + 8192u;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t s0 = smem_u32(smem), sDY0 = s0, sDY1 = s0 + kDYH, bar0 = s0 + kBarOff;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + kBarOff);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, lr = lane & 15, lc = lane >> 4;
  const int btn = ((lane >> 4) * 8) + (lane & 7), btk = (lane >> 3) & 1;
  const int64_t rb = static_cast<int64_t>(blockIdx.x) * BM;
  const int rlo_l = wid * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = rb + rlo_l, rhi = rb + rhi_l;
  const bool vlo = fd.live(rlo, T, seq_mask_u8), vhi = fd.live(rhi, T, seq_mask_u8);
  if (tid == 0) {
    pt_mbar_init(bars + 0, 1u);
    pt_mbar_init(bars + 1, 1u);
    pt_mbar_init(bars + 2, 1u);
    pt_mbar_init_fence();
  }
  __syncthreads();
  if (tid == 0) {
    pt_mbar_expect_tx(bar0, kDYH * 2u);
    pt_tma_load_2d(&map_dy, sDY0, bar0, 0, static_cast<int>(rb));
    pt_tma_load_2d(&map_dy, sDY1, bar0, 64, static_cast<int>(rb));
    pt_mbar_expect_tx(bar0 + 8u, 8192u);
    pt_tma_load_2d_el(&map_w1, s0 + kW1Off, bar0 + 8u, 0, 0);
    pt_mbar_expect_tx(bar0 + 16u, 8192u);
    pt_tma_load_2d_el(&map_w2, s0 + kW2Off, bar0 + 16u, 0, 0);
    pt_tma_load_2d_el(&map_w2, s0 + kW2Off + 4096u, bar0 + 16u, 64, 0);
  }
  pt_mbar_wait_parity(bar0, 0u);
  float acc_dxn[16][4];
  #pragma unroll
  for (int n = 0; n < 16; ++n) acc_dxn[n][0] = acc_dxn[n][1] = acc_dxn[n][2] = acc_dxn[n][3] = 0.f;
  uint4 ml4 = make_uint4(0u, 0u, 0u, 0u), mh4 = make_uint4(0u, 0u, 0u, 0u);
  uint32_t ph = 0u;
  #pragma unroll 1
  for (int hs = 0; hs < 16; ++hs) {
    const int h0 = hs * 32;
    if ((hs & 3) == 0) {
      ml4 = vlo ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + rlo * kMaskWords + hs)) : make_uint4(0u, 0u, 0u, 0u);
      mh4 = vhi ? __ldg(reinterpret_cast<const uint4*>(relu_mask_u32 + rhi * kMaskWords + hs)) : make_uint4(0u, 0u, 0u, 0u);
    }
    pt_mbar_wait_parity(bar0 + 16u, ph);
    float acc_dh[4][4] = {};
    #pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
      const uint32_t syp = (k16 < 4) ? sDY0 : sDY1;
      uint32_t af[4];
      ldmatrix_x4(af, syp + pt_swz128(wid * 16 + lr, (k16 & 3) * 2 + lc));
      const uint32_t swp = s0 + kW2Off + ((k16 < 4) ? 0u : 4096u);
      const int wc = (k16 & 3) * 2 + btk;
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldmatrix_x4(bp, swp + pt_swz128(np * 16 + btn, wc));
        uint32_t b0[2] = {bp[0], bp[1]}, b1_[2] = {bp[2], bp[3]};
        mma_m16n8k16_bf16(acc_dh[np * 2], af, b0, acc_dh[np * 2]);
        mma_m16n8k16_bf16(acc_dh[np * 2 + 1], af, b1_, acc_dh[np * 2 + 1]);
      }
    }
    const int q = hs & 3;
    const uint32_t ml = (q == 0) ? ml4.x : ((q == 1) ? ml4.y : ((q == 2) ? ml4.z : ml4.w));
    const uint32_t mh = (q == 0) ? mh4.x : ((q == 1) ? mh4.y : ((q == 2) ? mh4.z : mh4.w));
    uint32_t dh[2][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int sh = j * 8 + 2 * t;
      const uint32_t lo2 = pack_bf16x2(acc_dh[j][0], acc_dh[j][1]);
      const uint32_t hi2 = pack_bf16x2(acc_dh[j][2], acc_dh[j][3]);
      const uint32_t kl = (-(uint32_t)((ml >> sh) & 1u) & 0x0000ffffu) | (-(uint32_t)((ml >> (sh + 1)) & 1u) & 0xffff0000u);
      const uint32_t kh = (-(uint32_t)((mh >> sh) & 1u) & 0x0000ffffu) | (-(uint32_t)((mh >> (sh + 1)) & 1u) & 0xffff0000u);
      if ((j & 1) == 0) { dh[j >> 1][0] = lo2 & kl; dh[j >> 1][1] = hi2 & kh; }
      else              { dh[j >> 1][2] = lo2 & kl; dh[j >> 1][3] = hi2 & kh; }
    }
    pt_fence_proxy_async();
    __syncthreads();
    if (hs + 1 < 16 && tid == 0) {
      pt_mbar_expect_tx(bar0 + 16u, 8192u);
      pt_tma_load_2d_el(&map_w2, s0 + kW2Off, bar0 + 16u, 0, h0 + 32);
      pt_tma_load_2d_el(&map_w2, s0 + kW2Off + 4096u, bar0 + 16u, 64, h0 + 32);
    }
    pt_mbar_wait_parity(bar0 + 8u, ph);
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const int wh = kt * 2 + btk;
      #pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bp[4];
        ldmatrix_x4(bp, s0 + kW1Off + pt_swz64(np * 16 + btn, wh));
        uint32_t b0[2] = {bp[0], bp[1]}, b1_[2] = {bp[2], bp[3]};
        mma_m16n8k16_bf16(acc_dxn[np * 2], dh[kt], b0, acc_dxn[np * 2]);
        mma_m16n8k16_bf16(acc_dxn[np * 2 + 1], dh[kt], b1_, acc_dxn[np * 2 + 1]);
      }
    }
    __syncwarp();
    if (hs + 1 < 16) {
      pt_fence_proxy_async();
      __syncthreads();
      if (tid == 0) {
        pt_mbar_expect_tx(bar0 + 8u, 8192u);
        pt_tma_load_2d_el(&map_w1, s0 + kW1Off, bar0 + 8u, h0 + 32, 0);
      }
    }
    ph ^= 1u;
  }
  __syncthreads();
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t base = (j < 8) ? sDY0 : sDY1;
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(base + pt_swz128(rlo_l, j & 7) + static_cast<uint32_t>(t) * 4u),
                 "r"(pack_bf16x2(acc_dxn[j][0], acc_dxn[j][1])) : "memory");
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(base + pt_swz128(rhi_l, j & 7) + static_cast<uint32_t>(t) * 4u),
                 "r"(pack_bf16x2(acc_dxn[j][2], acc_dxn[j][3])) : "memory");
  }
  __syncthreads();
  const int lnc = tid & 15, lnr0 = tid >> 4;
  constexpr int kRPS = kThr / 16;
  const uint32_t hwm = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  const float4 s0v = __ldg(reinterpret_cast<const float4*>(ln_scale) + lnc * 2);
  const float4 s1v = __ldg(reinterpret_cast<const float4*>(ln_scale) + lnc * 2 + 1);
  const float sv[8] = {s0v.x, s0v.y, s0v.z, s0v.w, s1v.x, s1v.y, s1v.z, s1v.w};
  #pragma unroll 1
  for (int rr = lnr0; rr < BM; rr += kRPS) {
    const int64_t rg = rb + rr;
    if (rg >= T) continue;
    if (!fd.live(rg, T, seq_mask_u8)) {
      st_u4_pol(dz_in + rg * kCz + lnc * 8, make_uint4(0u, 0u, 0u, 0u), ef_writes);
      continue;
    }
    const uint4 xv = *reinterpret_cast<const uint4*>(z_in + rg * kCz + lnc * 8);
    const uint4 dv = pt_lds128(((lnc < 8) ? sDY0 : sDY1) + pt_swz128(rr, lnc & 7));
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w}, dp[4] = {dv.x, dv.y, dv.z, dv.w};
    float xf[8], gs[8], sum = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      xf[e] = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      sum += xf[e];
      gs[e] = (((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1])) * sv[e];
    }
    sum += __shfl_xor_sync(hwm, sum, 1); sum += __shfl_xor_sync(hwm, sum, 2);
    sum += __shfl_xor_sync(hwm, sum, 4); sum += __shfl_xor_sync(hwm, sum, 8);
    const float mean = sum * kInvCz;
    float var = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] -= mean; var += xf[e] * xf[e]; }
    var += __shfl_xor_sync(hwm, var, 1); var += __shfl_xor_sync(hwm, var, 2);
    var += __shfl_xor_sync(hwm, var, 4); var += __shfl_xor_sync(hwm, var, 8);
    const float rstd = rsqrtf(var * kInvCz + eps);
    float c1 = 0.f, c2 = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { xf[e] *= rstd; c1 += gs[e]; c2 += gs[e] * xf[e]; }
    c1 += __shfl_xor_sync(hwm, c1, 1); c1 += __shfl_xor_sync(hwm, c1, 2);
    c1 += __shfl_xor_sync(hwm, c1, 4); c1 += __shfl_xor_sync(hwm, c1, 8);
    c2 += __shfl_xor_sync(hwm, c2, 1); c2 += __shfl_xor_sync(hwm, c2, 2);
    c2 += __shfl_xor_sync(hwm, c2, 4); c2 += __shfl_xor_sync(hwm, c2, 8);
    c1 *= kInvCz; c2 *= kInvCz;
    uint4 out4;
    out4.x = pack_bf16x2(rstd * (gs[0] - c1 - xf[0] * c2), rstd * (gs[1] - c1 - xf[1] * c2));
    out4.y = pack_bf16x2(rstd * (gs[2] - c1 - xf[2] * c2), rstd * (gs[3] - c1 - xf[3] * c2));
    out4.z = pack_bf16x2(rstd * (gs[4] - c1 - xf[4] * c2), rstd * (gs[5] - c1 - xf[5] * c2));
    out4.w = pack_bf16x2(rstd * (gs[6] - c1 - xf[6] * c2), rstd * (gs[7] - c1 - xf[7] * c2));
    if constexpr (ADD_RES) {
      const uint4 rv = *reinterpret_cast<const uint4*>(dz_out + rg * kCz + lnc * 8);
      out4.x = add_bf16x2_rn(rv.x, out4.x); out4.y = add_bf16x2_rn(rv.y, out4.y);
      out4.z = add_bf16x2_rn(rv.z, out4.z); out4.w = add_bf16x2_rn(rv.w, out4.w);
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + rg * kCz + lnc * 8);
      out4.x = add_bf16x2_rn(pv.x, out4.x); out4.y = add_bf16x2_rn(pv.y, out4.y);
      out4.z = add_bf16x2_rn(pv.z, out4.z); out4.w = add_bf16x2_rn(pv.w, out4.w);
    }
    st_u4_pol(dz_in + rg * kCz + lnc * 8, out4, ef_writes);
  }
#else
  (void)map_dy; (void)map_w1; (void)map_w2; (void)z_in; (void)dz_out; (void)dz_in;
  (void)relu_mask_u32; (void)seq_mask_u8; (void)ln_scale; (void)T; (void)fd;
  (void)eps; (void)ef_writes;
#endif
}

// Verify loaded cubin/PTX actually compiled >= sm_90 TMA bodies
// (rejects compute_80/compute_86/compute_89 forward-compat PTX whose stubs return early).
inline bool pt_tma_cubin_ok(int dev) noexcept {
  static std::atomic<int> s_ok[16]{};
  if (dev >= 0 && dev < 16) {
    const int v = s_ok[dev].load(std::memory_order_acquire);
    if (v != 0) return v > 0;
  }
  cudaFuncAttributes a0{}, a1{}, a2{}, a3{};
  const bool ok =
      (cudaFuncGetAttributes(&a0, reinterpret_cast<const void*>(pair_trans_r1f_tma_bm64_db_kernel)) == cudaSuccess) &&
      (cudaFuncGetAttributes(&a1, reinterpret_cast<const void*>(pair_trans_tma_fwd_v6_bm64_kernel<false, false, false, false>)) == cudaSuccess) &&
      (cudaFuncGetAttributes(&a2, reinterpret_cast<const void*>(pair_trans_bwd_tma_v6_kernel<64, 3, false, false>)) == cudaSuccess) &&
      (cudaFuncGetAttributes(&a3, reinterpret_cast<const void*>(pair_trans_tma_fwd_kernel<64, 3, false, false, false, false>)) == cudaSuccess) &&
      a0.binaryVersion >= 90 && a0.ptxVersion >= 90 &&
      a1.binaryVersion >= 90 && a1.ptxVersion >= 90 &&
      a2.binaryVersion >= 90 && a2.ptxVersion >= 90 &&
      a3.binaryVersion >= 90 && a3.ptxVersion >= 90;
  if (dev >= 0 && dev < 16) s_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}
#endif  // !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)

inline bool span_valid(const void* p, uint64_t bytes) noexcept {
  if (!p) return bytes == 0ULL;
  return bytes <= (UINTPTR_MAX - reinterpret_cast<uintptr_t>(p));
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

template <typename ViewT>
inline bool validate_pair_view(const ViewT& v, uint64_t T) noexcept {
  return v.ptr != nullptr && v.dtype == TC2_DTYPE_BF16 &&
         v.rows == T && v.cols == static_cast<uint64_t>(kCz) &&
         v.ld == static_cast<uint64_t>(kCz) && ptr_aligned(v.ptr, 16ULL);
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
  if (s.offset > UINTPTR_MAX - base) return TC2_ERR_OVERFLOW;
  void* p = static_cast<uint8_t*>(ctx->tape_base) + s.offset;
  if (!ptr_aligned(p, align)) return TC2_ERR_INVALID_ARG;
  *out_ptr = p;
  return TC2_OK;
}

inline int cached_sm_count(int dev) noexcept {
  static std::atomic<int> s_sm[16];
  if (dev >= 0 && dev < 16) {
    int v = s_sm[dev].load(std::memory_order_acquire);
    if (v > 0) return v;
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
      s_sm[dev].store(sm, std::memory_order_release);
      return sm;
    }
  }
  return 0;
}

// Per-device, per-instantiation thread-safe dynamic shared-memory attribute setter.
// Returns TC2_ERR_CAPTURE_UNSAFE on a cold cache miss while stream capture is active.
template <typename KernelFn>
inline Tc2Status ensure_smem_attr(
    KernelFn fn, int dev, size_t smem_bytes, cudaStream_t stream, bool allow_set_in_warmup = false) {
  constexpr int kCacheCap = 2048;  // >= 16 GPUs * 128 kernel instantiations (111 warmed/dev on sm120a).
  struct Entry { const void* fn; int dev; size_t bytes; };
  static std::mutex mu;
  static Entry cache[kCacheCap];
  static std::atomic<int> count{0};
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

template <int BM, int BH, int MIN_BLOCKS, bool DB_W = false, bool UNROLL_K = false>
inline Tc2Status warmup_cfg_kernels(int dev) {
  constexpr int kStages = DB_W ? 2 : 1;
  constexpr size_t smem_bytes =
      static_cast<size_t>(BM * kCz + kStages * (kCz * BH + BH * kCz)) * sizeof(__nv_bfloat16);
  Tc2Status s = TC2_OK;
#define WARM_F(SM, AR, WS, HP) \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_kernel<BM, BH, SM, AR, WS, HP, MIN_BLOCKS, false, DB_W, false, UNROLL_K>, dev, smem_bytes, nullptr, true)
#define WARM_B(AR, AD) \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_bwd_kernel<BM, BH, AR, AD, MIN_BLOCKS, DB_W>, dev, smem_bytes, nullptr, true)
  WARM_F(false, false, false, false); WARM_F(false, true, false, false);
  WARM_F(true,  false, false, false); WARM_F(true,  true, false, false);
  WARM_F(false, false, true,  false); WARM_F(false, true, true,  false);
  WARM_F(true,  false, true,  false); WARM_F(true,  true, true,  false);
  WARM_F(false, false, false, true);  WARM_F(false, true, false, true);
  WARM_F(true,  false, false, true);  WARM_F(true,  true, false, true);
  WARM_F(false, false, true,  true);  WARM_F(false, true, true,  true);
  WARM_F(true,  false, true,  true);  WARM_F(true,  true, true,  true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_kernel<BM, BH, true, false, true, false, MIN_BLOCKS, true, DB_W, false, false>, dev, smem_bytes, nullptr, true);
  WARM_B(false, false); WARM_B(false, true);
  WARM_B(true,  false); WARM_B(true,  true);
#undef WARM_F
#undef WARM_B
  return s;
}

inline Tc2Status warmup_fast_specials(int dev) {
  Tc2Status s = TC2_OK;
  constexpr size_t sm_r0_128_32 = static_cast<size_t>(128 * kCz + kCz * 32 + 32 * kCz) * 2u;
  constexpr size_t sm_r1_128_64 = static_cast<size_t>(128 * kCz + kCz * 64) * 2u;
  constexpr size_t sm_r1_64_32_db = static_cast<size_t>(64 * kCz + 2 * kCz * 32) * 2u;
  constexpr size_t sm_r1_64_32_coal = static_cast<size_t>(64 * kCz + 2 * kCz * 32) * 2u + 64u * 8u * 4u;
  constexpr size_t sm_r1_128_32_coal = static_cast<size_t>(128 * kCz + kCz * 32) * 2u + 128u * 16u * 4u;
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_kernel<128, 32, false, true, false, false, 2, false, false, true, false>, dev, sm_r0_128_32, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_kernel<128, 32, false, false, false, false, 2, false, false, true, false>, dev, sm_r0_128_32, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_kernel<128, 32, false, true, false, false, 2, false, false, true, false, true>, dev, sm_r0_128_32, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_kernel<128, 32, false, true, false, false, 2, false, false, false, false, true>, dev, sm_r0_128_32, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_kernel<128, 32, true,  true, true,  false, 2, false, false, false, false, true>, dev, sm_r0_128_32, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_kernel<128, 32, true,  true, false, false, 2, false, false, false, false, true>, dev, sm_r0_128_32, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_kernel<64,  32, false, true, false, false, 2, false, true,  false, true,  true>, dev, sm_r0_128_32, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_kernel<64,  32, true,  true, true,  false, 2, false, true,  false, true,  true>, dev, sm_r0_128_32, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_kernel<64,  32, true,  true, false, false, 2, false, true,  false, true,  true>, dev, sm_r0_128_32, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_r1f_skip_out_kernel<128, 64, 2, 1, false, false, true>, dev, sm_r1_128_64, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_r1f_skip_out_kernel<128, 32, 2, 1, false, true, true>, dev, sm_r1_128_32_coal, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_r1f_skip_out_kernel<64, 32, 3, 2, true, false, true>, dev, sm_r1_64_32_db, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_r1f_skip_out_kernel<64, 32, 2, 2, true, true, true>, dev, sm_r1_64_32_coal, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_r1f_skip_out_kernel<64, 32, 3, 1, true, false, true, true>, dev, static_cast<size_t>(64 * kCz + 2 * kCz * 32) * 2u, nullptr, true);
  constexpr size_t sm_cp64_64 = static_cast<size_t>(64 * kCz + kCz * 64 + 64 * kCz) * 2u;
#define WARM_CP64_64(SM, AR, WS, HP) \
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_cp_bh64_v6_kernel<SM, AR, WS, HP, false>, dev, sm_cp64_64, nullptr, true)
  WARM_CP64_64(false, false, false, false); WARM_CP64_64(false, true, false, false);
  WARM_CP64_64(true,  false, false, false); WARM_CP64_64(true,  true, false, false);
  WARM_CP64_64(false, false, true,  false); WARM_CP64_64(false, true, true,  false);
  WARM_CP64_64(true,  false, true,  false); WARM_CP64_64(true,  true, true,  false);
  WARM_CP64_64(false, false, false, true);  WARM_CP64_64(false, true, false, true);
  WARM_CP64_64(true,  false, false, true);  WARM_CP64_64(true,  true, false, true);
  WARM_CP64_64(false, false, true,  true);  WARM_CP64_64(false, true, true,  true);
  WARM_CP64_64(true,  false, true,  true);  WARM_CP64_64(true,  true, true,  true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_cp_bh64_v6_kernel<false, true, false, false, true>, dev, sm_cp64_64, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_cp_bh64_v6_kernel<true,  true, true,  false, true>, dev, sm_cp64_64, nullptr, true);
  if (s == TC2_OK) s = ensure_smem_attr(pair_trans_fwd_cp_bh64_v6_kernel<true,  true, false, false, true>, dev, sm_cp64_64, nullptr, true);
#undef WARM_CP64_64
  if (s == TC2_OK) {
    constexpr size_t sm_bwd64_3c = static_cast<size_t>(64 * kCz + kCz * 32 + 32 * kCz) * 2u;
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_bwd_kernel<64, 32, false, false, 3, false, true, true>, dev, sm_bwd64_3c, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_bwd_kernel<64, 32, false, true,  3, false, true, true>, dev, sm_bwd64_3c, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_bwd_kernel<64, 32, true,  false, 3, false, true, true>, dev, sm_bwd64_3c, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_bwd_kernel<64, 32, true,  true,  3, false, true, true>, dev, sm_bwd64_3c, nullptr, true);
  }
  if (s == TC2_OK && pt_has_a100_160k(dev)) {
    constexpr size_t sm_a100_80k = static_cast<size_t>(64 * kCz + 2 * (kCz * 64 + 64 * kCz)) * 2u;
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_bwd_kernel<64, 64, false, false, 2, true, true, true>, dev, sm_a100_80k, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_bwd_kernel<64, 64, false, true,  2, true, true, true>, dev, sm_a100_80k, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_bwd_kernel<64, 64, true,  false, 2, true, true, true>, dev, sm_a100_80k, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_bwd_kernel<64, 64, true,  true,  2, true, true, true>, dev, sm_a100_80k, nullptr, true);
  }
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  (void)pt_bw_tma_enabled();
  (void)pt_v6_env_mode();
  (void)pt_asym_l2_enabled();
  if (s == TC2_OK && pt_has_sm120_tma(dev) && pt_tma_cubin_ok(dev)) {
    constexpr size_t sm_tma_128 = 49152u + 64u;
    cudaFuncAttributes attr{};
    if (s == TC2_OK && cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(pair_trans_r1f_tma_bm64_db_kernel)) != cudaSuccess) s = TC2_ERR_CUDA;
#define WARM_TMA_V6_F64(SM, AR, WS, HP) \
    if (s == TC2_OK && cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(pair_trans_tma_fwd_v6_bm64_kernel<SM, AR, WS, HP>)) != cudaSuccess) s = TC2_ERR_CUDA
    WARM_TMA_V6_F64(false, false, false, false); WARM_TMA_V6_F64(false, true, false, false);
    WARM_TMA_V6_F64(true,  false, false, false); WARM_TMA_V6_F64(true,  true, false, false);
    WARM_TMA_V6_F64(false, false, true,  false); WARM_TMA_V6_F64(false, true, true,  false);
    WARM_TMA_V6_F64(true,  false, true,  false); WARM_TMA_V6_F64(true,  true, true,  false);
    WARM_TMA_V6_F64(false, false, false, true);  WARM_TMA_V6_F64(false, true, false, true);
    WARM_TMA_V6_F64(true,  false, false, true);  WARM_TMA_V6_F64(true,  true, false, true);
    WARM_TMA_V6_F64(false, false, true,  true);  WARM_TMA_V6_F64(false, true, true,  true);
    WARM_TMA_V6_F64(true,  false, true,  true);  WARM_TMA_V6_F64(true,  true, true,  true);
    if (s == TC2_OK && cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(pair_trans_tma_fwd_v6_bm64_kernel<false, true, false, false, true>)) != cudaSuccess) s = TC2_ERR_CUDA;
    if (s == TC2_OK && cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(pair_trans_tma_fwd_v6_bm64_kernel<true,  true, true,  false, true>)) != cudaSuccess) s = TC2_ERR_CUDA;
    if (s == TC2_OK && cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(pair_trans_tma_fwd_v6_bm64_kernel<true,  true, false, false, true>)) != cudaSuccess) s = TC2_ERR_CUDA;
#undef WARM_TMA_V6_F64
#define WARM_TMA_V6_B(AR, AD) \
    if (s == TC2_OK && cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(pair_trans_bwd_tma_v6_kernel<64, 3, AR, AD>)) != cudaSuccess) s = TC2_ERR_CUDA; \
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_bwd_tma_v6_kernel<128, 2, AR, AD>, dev, sm_tma_128, nullptr, true)
    WARM_TMA_V6_B(false, false); WARM_TMA_V6_B(false, true);
    WARM_TMA_V6_B(true,  false); WARM_TMA_V6_B(true,  true);
#undef WARM_TMA_V6_B
#define WARM_TMA_F128(SM, AR, WS, HP) \
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_tma_fwd_kernel<128, 2, SM, AR, WS, HP>, dev, sm_tma_128, nullptr, true)
#define WARM_TMA_F64(SM, AR, WS, HP) \
    if (s == TC2_OK && cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(pair_trans_tma_fwd_kernel<64, 3, SM, AR, WS, HP>)) != cudaSuccess) s = TC2_ERR_CUDA
    WARM_TMA_F128(false, false, false, false); WARM_TMA_F128(false, true, false, false);
    WARM_TMA_F128(true,  false, false, false); WARM_TMA_F128(true,  true, false, false);
    WARM_TMA_F128(false, false, true,  false); WARM_TMA_F128(false, true, true,  false);
    WARM_TMA_F128(true,  false, true,  false); WARM_TMA_F128(true,  true, true,  false);
    WARM_TMA_F128(false, false, false, true);  WARM_TMA_F128(false, true, false, true);
    WARM_TMA_F128(true,  false, false, true);  WARM_TMA_F128(true,  true, false, true);
    WARM_TMA_F128(false, false, true,  true);  WARM_TMA_F128(false, true, true,  true);
    WARM_TMA_F128(true,  false, true,  true);  WARM_TMA_F128(true,  true, true,  true);
    WARM_TMA_F64(false, false, false, false);  WARM_TMA_F64(false, true, false, false);
    WARM_TMA_F64(true,  false, false, false);  WARM_TMA_F64(true,  true, false, false);
    WARM_TMA_F64(false, false, true,  false);  WARM_TMA_F64(false, true, true,  false);
    WARM_TMA_F64(true,  false, true,  false);  WARM_TMA_F64(true,  true, true,  false);
    WARM_TMA_F64(false, false, false, true);   WARM_TMA_F64(false, true, false, true);
    WARM_TMA_F64(true,  false, false, true);   WARM_TMA_F64(true,  true, false, true);
    WARM_TMA_F64(false, false, true,  true);   WARM_TMA_F64(false, true, true,  true);
    WARM_TMA_F64(true,  false, true,  true);   WARM_TMA_F64(true,  true, true,  true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_tma_fwd_kernel<128, 2, false, true, false, false, true>, dev, sm_tma_128, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_tma_fwd_kernel<128, 2, true,  true, true,  false, true>, dev, sm_tma_128, nullptr, true);
    if (s == TC2_OK) s = ensure_smem_attr(pair_trans_tma_fwd_kernel<128, 2, true,  true, false, false, true>, dev, sm_tma_128, nullptr, true);
    if (s == TC2_OK && cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(pair_trans_tma_fwd_kernel<64, 3, false, true, false, false, true>)) != cudaSuccess) s = TC2_ERR_CUDA;
    if (s == TC2_OK && cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(pair_trans_tma_fwd_kernel<64, 3, true,  true, true,  false, true>)) != cudaSuccess) s = TC2_ERR_CUDA;
    if (s == TC2_OK && cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(pair_trans_tma_fwd_kernel<64, 3, true,  true, false, false, true>)) != cudaSuccess) s = TC2_ERR_CUDA;
#undef WARM_TMA_F128
#undef WARM_TMA_F64
  }
#endif
  return s;
}

static inline bool should_use_even_split_r0(int dev, int64_t T, int* out_full_wave_ctas) noexcept {
  const int n_sms = cached_sm_count(dev);
  const int full_wave_ctas = n_sms * 2;
  const int64_t n_m16 = (T + 15) >> 4;
  if (n_sms > 0 && T <= static_cast<int64_t>(full_wave_ctas) * 128 &&
      n_m16 >= full_wave_ctas && n_m16 < static_cast<int64_t>(full_wave_ctas) * 7 + (full_wave_ctas / 2)) {
    *out_full_wave_ctas = full_wave_ctas;
    return true;
  }
  return false;
}

template <int BM, int BH, int MIN_BLOCKS, bool DB_W = false, bool UNROLL_K = false>
Tc2Status launch_fwd_variant(
    const Tc2PairTransFwdArgs* args, const PtWeightsPtrs& w,
    uint32_t* relu_mask, float* tape_stats, int64_t T, int L, cudaStream_t stream, int dev,
    bool auto_fast) {
  constexpr int kStages = DB_W ? 2 : 1;
  constexpr size_t smem_bytes =
      static_cast<size_t>(BM * kCz + kStages * (kCz * BH + BH * kCz)) * sizeof(__nv_bfloat16);
  const bool save_mask = (relu_mask != nullptr);
  const bool add_res = (args->add_residual != 0);
  const bool write_stats = (tape_stats != nullptr);
  const bool has_prev = (args->prev_ln_stats != nullptr);
  const dim3 grid(static_cast<unsigned>((T + BM - 1) / BM));
  const dim3 block(BM * 2);

  const auto* z_in = static_cast<const __nv_bfloat16*>(args->z_in.ptr);
  auto* z_out = static_cast<__nv_bfloat16*>(args->z_out.ptr);
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;

#define DISPATCH_FWD(SM, AR, WS, HP)                                                          \
  do {                                                                                        \
    auto fn = pair_trans_fwd_kernel<BM, BH, SM, AR, WS, HP, MIN_BLOCKS, false, DB_W, false, UNROLL_K>; \
    Tc2Status s = ensure_smem_attr(fn, dev, smem_bytes, stream);                              \
    if (s != TC2_OK) return s;                                                                \
    fn<<<grid, block, smem_bytes, stream>>>(                                                  \
        z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,                       \
        w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, L, args->eps, nullptr);           \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                       \
  } while (0)

  const bool ef_writes = pt_use_ef_writes(L, dev);
  const PtFD fd = PtFD::make(static_cast<uint32_t>(L));
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  // W15-3: sm_120a TMA v6 (BM=64, 3 CTAs/SM, PRMT+u4+sX epi / DB r1f; 0 B stack, 0 B spills).
  if (auto_fast && pt_v6_enabled_for(L) && pt_bw_tma_enabled() && pt_has_sm120_tma(dev) && pt_tma_cubin_ok(dev) &&
      L >= 128 && ptr_aligned(z_in, 16ULL) && ptr_aligned(w.w1, 16ULL) &&
      (args->reserved[0] != 0u || ptr_aligned(w.w2, 16ULL))) {
    CUtensorMap mx{}, mw1{};
    if (args->reserved[0] != 0u) {
      if (save_mask && write_stats && !has_prev &&
          pt_make_tma_2d(&mx,  z_in, static_cast<uint64_t>(kCz), static_cast<uint64_t>(T), 64u, 64u, CU_TENSOR_MAP_SWIZZLE_128B) &&
          pt_make_tma_2d(&mw1, w.w1, static_cast<uint64_t>(kH),  static_cast<uint64_t>(kCz), 32u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) {
        const dim3 gt(static_cast<unsigned>((T + 63) / 64));
        pair_trans_r1f_tma_bm64_db_kernel<<<gt, dim3(128), 32832u, stream>>>(
            mx, mw1, relu_mask, tape_stats, seq_m, w.ln_scale, w.ln_offset, w.b1,
            T, L, fd, args->eps, ef_writes);
        return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
      }
    } else {
      CUtensorMap mw2{};
      if (pt_make_tma_2d(&mx,  z_in, static_cast<uint64_t>(kCz), static_cast<uint64_t>(T), 64u, 64u, CU_TENSOR_MAP_SWIZZLE_128B) &&
          pt_make_tma_2d(&mw1, w.w1, static_cast<uint64_t>(kH),  static_cast<uint64_t>(kCz), 32u, 128u, CU_TENSOR_MAP_SWIZZLE_64B) &&
          pt_make_tma_2d(&mw2, w.w2, static_cast<uint64_t>(kCz), static_cast<uint64_t>(kH),  64u, 32u, CU_TENSOR_MAP_SWIZZLE_128B)) {
        const dim3 gt(static_cast<unsigned>((T + 63) / 64));
#define DISPATCH_TMA_V6_FWD(SM, AR, WS, HP)                                                          \
  do {                                                                                               \
    pair_trans_tma_fwd_v6_bm64_kernel<SM, AR, WS, HP><<<gt, dim3(128), 32832u, stream>>>(            \
        mx, mw1, mw2, z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,                \
        w.ln_scale, w.ln_offset, w.b1, w.b2, T, L, fd, args->eps, ef_writes, nullptr);               \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                              \
  } while (0)
        if (!write_stats && !has_prev) {
          if (save_mask) { if (add_res) DISPATCH_TMA_V6_FWD(true, true, false, false); else DISPATCH_TMA_V6_FWD(true, false, false, false); }
          else           { if (add_res) DISPATCH_TMA_V6_FWD(false, true, false, false); else DISPATCH_TMA_V6_FWD(false, false, false, false); }
        } else if (write_stats && !has_prev) {
          if (save_mask) { if (add_res) DISPATCH_TMA_V6_FWD(true, true, true, false); else DISPATCH_TMA_V6_FWD(true, false, true, false); }
          else           { if (add_res) DISPATCH_TMA_V6_FWD(false, true, true, false); else DISPATCH_TMA_V6_FWD(false, false, true, false); }
        } else if (!write_stats && has_prev) {
          if (save_mask) { if (add_res) DISPATCH_TMA_V6_FWD(true, true, false, true); else DISPATCH_TMA_V6_FWD(true, false, false, true); }
          else           { if (add_res) DISPATCH_TMA_V6_FWD(false, true, false, true); else DISPATCH_TMA_V6_FWD(false, false, false, true); }
        } else {
          if (save_mask) { if (add_res) DISPATCH_TMA_V6_FWD(true, true, true, true); else DISPATCH_TMA_V6_FWD(true, false, true, true); }
          else           { if (add_res) DISPATCH_TMA_V6_FWD(false, true, true, true); else DISPATCH_TMA_V6_FWD(false, false, true, true); }
        }
#undef DISPATCH_TMA_V6_FWD
      }
    }
  }
  // W9-BW-TMA fallback (TC2_TRUNK_SM120_PT_V6=0).
  if (auto_fast && args->reserved[0] == 0u &&
      (L >= 240 || (!save_mask && L >= 192)) &&
      pt_bw_tma_enabled() && pt_has_sm120_tma(dev) && pt_tma_cubin_ok(dev) &&
      ptr_aligned(z_in, 16ULL) && ptr_aligned(w.w1, 16ULL) && ptr_aligned(w.w2, 16ULL)) {
    const bool use_64 = (L > 256);
    CUtensorMap mx{}, mw1{}, mw2{};
    const uint32_t bm = use_64 ? 64u : 128u;
    if (pt_make_tma_2d(&mx,  z_in, static_cast<uint64_t>(kCz), static_cast<uint64_t>(T), 64u, bm,   CU_TENSOR_MAP_SWIZZLE_128B) &&
        pt_make_tma_2d(&mw1, w.w1, static_cast<uint64_t>(kH),  static_cast<uint64_t>(kCz), 32u, 128u, CU_TENSOR_MAP_SWIZZLE_64B) &&
        pt_make_tma_2d(&mw2, w.w2, static_cast<uint64_t>(kCz), static_cast<uint64_t>(kH),  64u, 32u,  CU_TENSOR_MAP_SWIZZLE_128B)) {
      const dim3 gt(static_cast<unsigned>((T + static_cast<int64_t>(bm) - 1) / static_cast<int64_t>(bm)));
#define DISPATCH_TMA_FWD(SM, AR, WS, HP)                                                          \
  do {                                                                                            \
    if (use_64) {                                                                                 \
      constexpr size_t sm64 = 32768u + 64u;                                                       \
      pair_trans_tma_fwd_kernel<64, 3, SM, AR, WS, HP><<<gt, dim3(128), sm64, stream>>>(          \
          mx, mw1, mw2, z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,           \
          w.ln_scale, w.ln_offset, w.b1, w.b2, T, L, args->eps);                                  \
    } else {                                                                                      \
      constexpr size_t sm128 = 49152u + 64u;                                                      \
      auto fn = pair_trans_tma_fwd_kernel<128, 2, SM, AR, WS, HP>;                                \
      Tc2Status s = ensure_smem_attr(fn, dev, sm128, stream);                                     \
      if (s != TC2_OK) return s;                                                                  \
      fn<<<gt, dim3(256), sm128, stream>>>(                                                       \
          mx, mw1, mw2, z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,           \
          w.ln_scale, w.ln_offset, w.b1, w.b2, T, L, args->eps, nullptr);                         \
    }                                                                                             \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                           \
  } while (0)
      if (!write_stats && !has_prev) {
        if (save_mask) { if (add_res) DISPATCH_TMA_FWD(true, true, false, false); else DISPATCH_TMA_FWD(true, false, false, false); }
        else           { if (add_res) DISPATCH_TMA_FWD(false, true, false, false); else DISPATCH_TMA_FWD(false, false, false, false); }
      } else if (write_stats && !has_prev) {
        if (save_mask) { if (add_res) DISPATCH_TMA_FWD(true, true, true, false); else DISPATCH_TMA_FWD(true, false, true, false); }
        else           { if (add_res) DISPATCH_TMA_FWD(false, true, true, false); else DISPATCH_TMA_FWD(false, false, true, false); }
      } else if (!write_stats && has_prev) {
        if (save_mask) { if (add_res) DISPATCH_TMA_FWD(true, true, false, true); else DISPATCH_TMA_FWD(true, false, false, true); }
        else           { if (add_res) DISPATCH_TMA_FWD(false, true, false, true); else DISPATCH_TMA_FWD(false, false, false, true); }
      } else {
        if (save_mask) { if (add_res) DISPATCH_TMA_FWD(true, true, true, true); else DISPATCH_TMA_FWD(true, false, true, true); }
        else           { if (add_res) DISPATCH_TMA_FWD(false, true, true, true); else DISPATCH_TMA_FWD(false, false, true, true); }
      }
#undef DISPATCH_TMA_FWD
    }
  }
#endif

  if (args->reserved[0] != 0u) {
    if (!save_mask || !write_stats || has_prev) return TC2_ERR_INVALID_ARG;
    if (auto_fast) {
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 120)
      if (pt_v6_enabled_for(L) && L <= 288) {
#else
      if (pt_v6_enabled_for(L)) {
#endif
        // W15-3 portable 3-CTA/SM DB cp.async + PRMT + reg-accum uint4 mask.
        // On Ada sm_89 / <120, L>288 falls through to 128x64 zero-sW2 (higher BH reuse on GDDR6).
        constexpr size_t sm_r1 = static_cast<size_t>(64 * kCz + 2 * kCz * 32) * 2u;
        auto fn = pair_trans_r1f_skip_out_kernel<64, 32, 3, 1, true, false, true, true>;
        Tc2Status s = ensure_smem_attr(fn, dev, sm_r1, stream);
        if (s != TC2_OK) return s;
        fn<<<dim3(static_cast<unsigned>((T + 63) / 64), 1u), dim3(128), sm_r1, stream>>>(
            z_in, relu_mask, tape_stats, seq_m,
            w.ln_scale, w.ln_offset, w.w1, w.b1, T, L, args->eps, ef_writes);
        return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
      }
      if (L <= 200 || (L >= 240 && L <= 288)) {
        // 64x32 SPLIT_H=2 DB_W1 (28.7us L=184, 29.8us L=192, 51.2us L=256!)
        constexpr size_t sm_r1 = static_cast<size_t>(64 * kCz + 2 * kCz * 32) * 2u;
        auto fn = pair_trans_r1f_skip_out_kernel<64, 32, 3, 2, true, false, true>;
        Tc2Status s = ensure_smem_attr(fn, dev, sm_r1, stream);
        if (s != TC2_OK) return s;
        const dim3 g2(static_cast<unsigned>((T + 63) / 64), 2u);
        fn<<<g2, dim3(128), sm_r1, stream>>>(
            z_in, relu_mask, tape_stats, seq_m,
            w.ln_scale, w.ln_offset, w.w1, w.b1, T, L, args->eps, ef_writes);
        return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
      } else {
        // 128x64 zero-sW2 (32.8us L=208, 142.7us L=464, 273.4us L=624!)
        constexpr size_t sm_r1 = static_cast<size_t>(128 * kCz + kCz * 64) * 2u;
        auto fn = pair_trans_r1f_skip_out_kernel<128, 64, 2, 1, false, false, true>;
        Tc2Status s = ensure_smem_attr(fn, dev, sm_r1, stream);
        if (s != TC2_OK) return s;
        const dim3 g1(static_cast<unsigned>((T + 127) / 128), 1u);
        fn<<<g1, dim3(256), sm_r1, stream>>>(
            z_in, relu_mask, tape_stats, seq_m,
            w.ln_scale, w.ln_offset, w.w1, w.b1, T, L, args->eps, ef_writes);
        return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
      }
    }
    auto fn = pair_trans_fwd_kernel<BM, BH, true, false, true, false, MIN_BLOCKS, true, DB_W, false, false>;
    Tc2Status s = ensure_smem_attr(fn, dev, smem_bytes, stream);
    if (s != TC2_OK) return s;
    fn<<<grid, block, smem_bytes, stream>>>(
        z_in, nullptr, relu_mask, tape_stats, nullptr, seq_m,
        w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, L, args->eps, nullptr);
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
  }

  // W15-3 portable cp.async v6 BM=64 BH=64 (sm_80/86/89 L<=640 or sm_120a BC2_CUDA_BW_TMA=0).
  if (auto_fast && pt_v6_enabled_for(L) && pt_cp_v6_bh64_ok(L)) {
    constexpr size_t sm_cp64_64 = static_cast<size_t>(64 * kCz + kCz * 64 + 64 * kCz) * 2u;
    const dim3 g64(static_cast<unsigned>((T + 63) / 64));
#define DISPATCH_CP64_64_FWD(SM, AR, WS, HP)                                                         \
  do {                                                                                               \
    auto fn = pair_trans_fwd_cp_bh64_v6_kernel<SM, AR, WS, HP, false>;                               \
    Tc2Status s = ensure_smem_attr(fn, dev, sm_cp64_64, stream);                                     \
    if (s != TC2_OK) return s;                                                                       \
    fn<<<g64, dim3(128), sm_cp64_64, stream>>>(                                                      \
        z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,                              \
        w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, fd, args->eps, ef_writes, nullptr);      \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                              \
  } while (0)
    if (!write_stats && !has_prev) {
      if (save_mask) { if (add_res) DISPATCH_CP64_64_FWD(true, true, false, false); else DISPATCH_CP64_64_FWD(true, false, false, false); }
      else           { if (add_res) DISPATCH_CP64_64_FWD(false, true, false, false); else DISPATCH_CP64_64_FWD(false, false, false, false); }
    } else if (write_stats && !has_prev) {
      if (save_mask) { if (add_res) DISPATCH_CP64_64_FWD(true, true, true, false); else DISPATCH_CP64_64_FWD(true, false, true, false); }
      else           { if (add_res) DISPATCH_CP64_64_FWD(false, true, true, false); else DISPATCH_CP64_64_FWD(false, false, true, false); }
    } else if (!write_stats && has_prev) {
      if (save_mask) { if (add_res) DISPATCH_CP64_64_FWD(true, true, false, true); else DISPATCH_CP64_64_FWD(true, false, false, true); }
      else           { if (add_res) DISPATCH_CP64_64_FWD(false, true, false, true); else DISPATCH_CP64_64_FWD(false, false, false, true); }
    } else {
      if (save_mask) { if (add_res) DISPATCH_CP64_64_FWD(true, true, true, true); else DISPATCH_CP64_64_FWD(true, false, true, true); }
      else           { if (add_res) DISPATCH_CP64_64_FWD(false, true, true, true); else DISPATCH_CP64_64_FWD(false, false, true, true); }
    }
#undef DISPATCH_CP64_64_FWD
  }

  // Wave-tail-eliminating EVEN_SPLIT for r0 (no mask, no stats, no prev_stats) when T < full wave.
  if (auto_fast && !save_mask && !write_stats && !has_prev && BM == 128 && BH == 32) {
    int full_wave_ctas = 0;
    if (should_use_even_split_r0(dev, T, &full_wave_ctas)) {
      if (add_res) {
        auto fn = pair_trans_fwd_kernel<128, 32, false, true, false, false, 2, false, false, true, false>;
        Tc2Status s = ensure_smem_attr(fn, dev, smem_bytes, stream);
        if (s != TC2_OK) return s;
        fn<<<dim3(static_cast<unsigned>(full_wave_ctas)), dim3(256), smem_bytes, stream>>>(
            z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,
            w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, L, args->eps, nullptr);
      } else {
        auto fn = pair_trans_fwd_kernel<128, 32, false, false, false, false, 2, false, false, true, false>;
        Tc2Status s = ensure_smem_attr(fn, dev, smem_bytes, stream);
        if (s != TC2_OK) return s;
        fn<<<dim3(static_cast<unsigned>(full_wave_ctas)), dim3(256), smem_bytes, stream>>>(
            z_in, z_out, relu_mask, tape_stats, args->prev_ln_stats, seq_m,
            w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, L, args->eps, nullptr);
      }
      return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
    }
  }

  if (!write_stats && !has_prev) {
    if (save_mask) {
      if (add_res) DISPATCH_FWD(true, true, false, false);
      else DISPATCH_FWD(true, false, false, false);
    } else {
      if (add_res) DISPATCH_FWD(false, true, false, false);
      else DISPATCH_FWD(false, false, false, false);
    }
  } else if (write_stats && !has_prev) {
    if (save_mask) {
      if (add_res) DISPATCH_FWD(true, true, true, false);
      else DISPATCH_FWD(true, false, true, false);
    } else {
      if (add_res) DISPATCH_FWD(false, true, true, false);
      else DISPATCH_FWD(false, false, true, false);
    }
  } else if (!write_stats && has_prev) {
    if (save_mask) {
      if (add_res) DISPATCH_FWD(true, true, false, true);
      else DISPATCH_FWD(true, false, false, true);
    } else {
      if (add_res) DISPATCH_FWD(false, true, false, true);
      else DISPATCH_FWD(false, false, false, true);
    }
  } else {
    if (save_mask) {
      if (add_res) DISPATCH_FWD(true, true, true, true);
      else DISPATCH_FWD(true, false, true, true);
    } else {
      if (add_res) DISPATCH_FWD(false, true, true, true);
      else DISPATCH_FWD(false, false, true, true);
    }
  }
#undef DISPATCH_FWD
}

template <int BM, int BH, int MIN_BLOCKS, bool DB_W = false>
Tc2Status launch_bwd_variant(
    const Tc2PairTransBwdArgs* args, const PtWeightsPtrs& w,
    const uint32_t* relu_mask, int64_t T, int L, cudaStream_t stream, int dev) {
  constexpr int kStages = DB_W ? 2 : 1;
  constexpr size_t smem_bytes =
      static_cast<size_t>(BM * kCz + kStages * (kCz * BH + BH * kCz)) * sizeof(__nv_bfloat16);
  const bool add_res = (args->add_residual != 0);
  const bool add_dz = (args->cotangent.add_dz != 0);
  const dim3 grid(static_cast<unsigned>((T + BM - 1) / BM));
  const dim3 block(BM * 2);

  const auto* z_in = static_cast<const __nv_bfloat16*>(args->z_in.ptr);
  const auto* dz_out = static_cast<const __nv_bfloat16*>(args->dz_out.ptr);
  auto* dz_in = static_cast<__nv_bfloat16*>(args->dz_in.ptr);
  const uint8_t* seq_m = args->masks ? args->masks->seq_mask_u8 : nullptr;
  const bool ef_writes = pt_use_ef_writes(L, dev);

#define DISPATCH_BWD(AR, AD)                                                                  \
  do {                                                                                        \
    auto fn = pair_trans_bwd_kernel<BM, BH, AR, AD, MIN_BLOCKS, DB_W, false, false>;          \
    Tc2Status s = ensure_smem_attr(fn, dev, smem_bytes, stream);                              \
    if (s != TC2_OK) return s;                                                                \
    fn<<<grid, block, smem_bytes, stream>>>(                                                  \
        z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, w.w1, w.w2, T, L, args->eps, ef_writes); \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                       \
  } while (0)

  if (add_res) {
    if (add_dz) DISPATCH_BWD(true, true);
    else DISPATCH_BWD(true, false);
  } else {
    if (add_dz) DISPATCH_BWD(false, true);
    else DISPATCH_BWD(false, false);
  }
#undef DISPATCH_BWD
}

}  // namespace

// Internal dispatch entrypoints wired by ops_tables/sm{120a,80}_table.cpp.
Tc2Status pair_trans_sm120a_fwd_cfg(const Tc2PairTransFwdArgs* args, int tile_cfg) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->ctx->weight_slab_base) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->ln_stats_out.valid != 0) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != kCz || args->dims->L == 0) return TC2_ERR_INVALID_ARG;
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
  if (args->masks != nullptr && args->masks->seq_mask_u8 != nullptr && args->masks->L != args->dims->L) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->prev_ln_stats != nullptr && !ptr_aligned(args->prev_ln_stats, 8ULL)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->add_residual > 1u || args->save_for_bwd > 1u) return TC2_ERR_INVALID_ARG;
  if (reinterpret_cast<uintptr_t>(args->ctx->weight_slab_base) > UINTPTR_MAX - args->weights->offset) {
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
  // Tile selector (0=auto, 1=128x32, 2=128x64, 3=64x64, 4=64x32, 5=64x32_db).
  const int cfg = auto_fast ? ((L >= 240 && L <= 288) ? 5 : 1) : tile_cfg;
  switch (cfg) {
    case 1: return launch_fwd_variant<128, 32, 2, false, false>(args, w, relu_mask, tape_stats, T, static_cast<int>(L), stream, dev, auto_fast);
    case 2: return launch_fwd_variant<128, 64, 1, false, false>(args, w, relu_mask, tape_stats, T, static_cast<int>(L), stream, dev, false);
    case 3: return launch_fwd_variant<64, 64, 2, false, false>(args, w, relu_mask, tape_stats, T, static_cast<int>(L), stream, dev, false);
    case 4: return launch_fwd_variant<64, 32, 3, false, false>(args, w, relu_mask, tape_stats, T, static_cast<int>(L), stream, dev, false);
    case 5: return launch_fwd_variant<64, 32, 2, true, true>(args, w, relu_mask, tape_stats, T, static_cast<int>(L), stream, dev, auto_fast);
    default: return TC2_ERR_INVALID_ARG;
  }
}

Tc2Status pair_trans_sm120a_bwd_cfg(const Tc2PairTransBwdArgs* args, int tile_cfg) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape ||
      !args->ctx->weight_slab_base || !args->ctx->tape_base) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->C_z != kCz || args->dims->L == 0) return TC2_ERR_INVALID_ARG;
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
  if (args->masks != nullptr && args->masks->seq_mask_u8 != nullptr && args->masks->L != args->dims->L) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->add_residual > 1u || args->cotangent.add_dz > 1u) return TC2_ERR_INVALID_ARG;
  if (reinterpret_cast<uintptr_t>(args->ctx->weight_slab_base) > UINTPTR_MAX - args->weights->offset) {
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

  const int L_i = static_cast<int>(L);
  const bool ef_writes = pt_use_ef_writes(L_i, dev);
  const bool add_res = (args->add_residual != 0);
  const bool add_dz = (args->cotangent.add_dz != 0);
  const auto* z_in = static_cast<const __nv_bfloat16*>(args->z_in.ptr);
  const auto* dz_out = static_cast<const __nv_bfloat16*>(args->dz_out.ptr);
  auto* dz_in = static_cast<__nv_bfloat16*>(args->dz_in.ptr);
  const PtFD fd = PtFD::make(static_cast<uint32_t>(L_i));

  if (tile_cfg == 0 && pt_v6_enabled_for(L_i) && L_i >= 128) {
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
    // W15-3 sm_120a TMA v6 bwd (UNROLL_K + uint4 mask; 0 B stack, 0 B spills, -3.1..-5.3%).
    if (pt_bw_tma_enabled() && pt_has_sm120_tma(dev) && pt_tma_cubin_ok(dev) &&
        ptr_aligned(dz_out, 16ULL) && ptr_aligned(w.w1, 16ULL) && ptr_aligned(w.w2, 16ULL)) {
      const bool use_64 = (L_i <= 384);
      const uint32_t bm = use_64 ? 64u : 128u;
      CUtensorMap mdy{}, mw1{}, mw2{};
      if (pt_make_tma_2d(&mdy, dz_out, static_cast<uint64_t>(kCz), static_cast<uint64_t>(T), 64u, bm, CU_TENSOR_MAP_SWIZZLE_128B) &&
          pt_make_tma_2d(&mw1, w.w1, static_cast<uint64_t>(kH), static_cast<uint64_t>(kCz), 32u, 128u, CU_TENSOR_MAP_SWIZZLE_64B) &&
          pt_make_tma_2d(&mw2, w.w2, static_cast<uint64_t>(kCz), static_cast<uint64_t>(kH), 64u, 32u, CU_TENSOR_MAP_SWIZZLE_128B)) {
        const dim3 gt(static_cast<unsigned>((T + static_cast<int64_t>(bm) - 1) / static_cast<int64_t>(bm)));
#define DISPATCH_BWD_TMA_V6(AR, AD)                                                                  \
  do {                                                                                               \
    if (use_64) {                                                                                    \
      pair_trans_bwd_tma_v6_kernel<64, 3, AR, AD><<<gt, dim3(128), 32832u, stream>>>(                \
          mdy, mw1, mw2, z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, T, fd, args->eps, ef_writes); \
    } else {                                                                                         \
      auto fn = pair_trans_bwd_tma_v6_kernel<128, 2, AR, AD>;                                        \
      Tc2Status s = ensure_smem_attr(fn, dev, 49216u, stream);                                       \
      if (s != TC2_OK) return s;                                                                     \
      fn<<<gt, dim3(256), 49216u, stream>>>(                                                         \
          mdy, mw1, mw2, z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, T, fd, args->eps, ef_writes); \
    }                                                                                                \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                              \
  } while (0)
        if (add_res) { if (add_dz) DISPATCH_BWD_TMA_V6(true, true); else DISPATCH_BWD_TMA_V6(true, false); }
        else         { if (add_dz) DISPATCH_BWD_TMA_V6(false, true); else DISPATCH_BWD_TMA_V6(false, false); }
#undef DISPATCH_BWD_TMA_V6
      }
    }
#endif
    // W15-3 portable cp.async v6 bwd: A100 80 KiB DB (sm_80 only) or BM=64 BH=32 3-CTA/SM (sm_80/86/89/120a).
    const dim3 g64(static_cast<unsigned>((T + 63) / 64));
    if (pt_has_a100_160k(dev)) {
      constexpr size_t sm_a100_80k = static_cast<size_t>(64 * kCz + 2 * (kCz * 64 + 64 * kCz)) * 2u;
#define DISPATCH_BWD_A100(AR, AD)                                                                    \
  do {                                                                                               \
    auto fn = pair_trans_bwd_kernel<64, 64, AR, AD, 2, true, true, true>;                            \
    Tc2Status s = ensure_smem_attr(fn, dev, sm_a100_80k, stream);                                    \
    if (s != TC2_OK) return s;                                                                       \
    fn<<<g64, dim3(128), sm_a100_80k, stream>>>(                                                     \
        z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, w.w1, w.w2, T, L_i, args->eps, ef_writes); \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                              \
  } while (0)
      if (add_res) { if (add_dz) DISPATCH_BWD_A100(true, true); else DISPATCH_BWD_A100(true, false); }
      else         { if (add_dz) DISPATCH_BWD_A100(false, true); else DISPATCH_BWD_A100(false, false); }
#undef DISPATCH_BWD_A100
    }
#if defined(TC2_ARCH_ID) && (TC2_ARCH_ID < 120)
    const bool use_cp64_bwd = (L <= 288);
#else
    const bool use_cp64_bwd = true;
#endif
    if (use_cp64_bwd) {
      constexpr size_t sm_bwd64_3c = static_cast<size_t>(64 * kCz + kCz * 32 + 32 * kCz) * 2u;
#define DISPATCH_BWD_V6_CP(AR, AD)                                                                   \
  do {                                                                                               \
    auto fn = pair_trans_bwd_kernel<64, 32, AR, AD, 3, false, true, true>;                           \
    Tc2Status s = ensure_smem_attr(fn, dev, sm_bwd64_3c, stream);                                    \
    if (s != TC2_OK) return s;                                                                       \
    fn<<<g64, dim3(128), sm_bwd64_3c, stream>>>(                                                     \
        z_in, dz_out, dz_in, relu_mask, seq_m, w.ln_scale, w.w1, w.w2, T, L_i, args->eps, ef_writes); \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                              \
  } while (0)
      if (add_res) { if (add_dz) DISPATCH_BWD_V6_CP(true, true); else DISPATCH_BWD_V6_CP(true, false); }
      else         { if (add_dz) DISPATCH_BWD_V6_CP(false, true); else DISPATCH_BWD_V6_CP(false, false); }
#undef DISPATCH_BWD_V6_CP
    }
  }

  const int cfg = (tile_cfg == 0) ? ((L >= 240 && L <= 288) ? 4 : 1) : tile_cfg;
  switch (cfg) {
    case 1: return launch_bwd_variant<128, 32, 2, false>(args, w, relu_mask, T, static_cast<int>(L), stream, dev);
    case 2: return launch_bwd_variant<128, 64, 1, false>(args, w, relu_mask, T, static_cast<int>(L), stream, dev);
    case 3: return launch_bwd_variant<64, 64, 2, false>(args, w, relu_mask, T, static_cast<int>(L), stream, dev);
    case 4: return launch_bwd_variant<64, 32, 3, false>(args, w, relu_mask, T, static_cast<int>(L), stream, dev);
    case 5: return launch_bwd_variant<64, 32, 2, true>(args, w, relu_mask, T, static_cast<int>(L), stream, dev);
    default: return TC2_ERR_INVALID_ARG;
  }
}

Tc2Status pair_trans_sm120a_fwd(const Tc2PairTransFwdArgs* args) {
  return pair_trans_sm120a_fwd_cfg(args, 0);
}

// W11-6: Internal C++ helper fusing + BF16(u_next) directly in PT_b epilogue (bit-exact BF16).
Tc2Status pair_trans_sm120a_fwd_add_u(
    const Tc2PairTransFwdArgs* args, const void* u_next, uint64_t u_bytes) {
  if (!u_next) return pair_trans_sm120a_fwd_cfg(args, 0);
  if (!args || !args->ctx || !args->dims || !args->weights || !args->ctx->weight_slab_base) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->ln_stats_out.valid != 0 || args->reserved[0] != 0u ||
      args->add_residual != 1u || args->prev_ln_stats != nullptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->dims->C_z != kCz || args->dims->L == 0 || args->dims->L > 2048u) {
    return TC2_ERR_INVALID_ARG;
  }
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
  const auto* z_in = static_cast<const __nv_bfloat16*>(args->z_in.ptr);
  auto* z_out = static_cast<__nv_bfloat16*>(args->z_out.ptr);
  const auto* u_ptr = static_cast<const __nv_bfloat16*>(u_next);
  const bool save_mask = (relu_mask != nullptr);
  const bool write_stats = (tape_stats != nullptr);
  const bool ef_writes = pt_use_ef_writes(static_cast<int>(L), dev);
  const PtFD fd = PtFD::make(static_cast<uint32_t>(L));

#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  if (pt_v6_enabled_for(static_cast<int>(L)) && L >= 128 &&
      pt_bw_tma_enabled() && pt_has_sm120_tma(dev) && pt_tma_cubin_ok(dev) &&
      ptr_aligned(z_in, 16ULL) && ptr_aligned(w.w1, 16ULL) && ptr_aligned(w.w2, 16ULL)) {
    CUtensorMap mx{}, mw1{}, mw2{};
    if (pt_make_tma_2d(&mx,  z_in, static_cast<uint64_t>(kCz), static_cast<uint64_t>(T), 64u, 64u, CU_TENSOR_MAP_SWIZZLE_128B) &&
        pt_make_tma_2d(&mw1, w.w1, static_cast<uint64_t>(kH),  static_cast<uint64_t>(kCz), 32u, 128u, CU_TENSOR_MAP_SWIZZLE_64B) &&
        pt_make_tma_2d(&mw2, w.w2, static_cast<uint64_t>(kCz), static_cast<uint64_t>(kH),  64u, 32u,  CU_TENSOR_MAP_SWIZZLE_128B)) {
      const dim3 gt(static_cast<unsigned>((T + 63) / 64));
#define DISPATCH_TMA_V6_FWD_U(SM, WS)                                                                \
  do {                                                                                               \
    pair_trans_tma_fwd_v6_bm64_kernel<SM, true, WS, false, true><<<gt, dim3(128), 32832u, stream>>>( \
        mx, mw1, mw2, z_in, z_out, relu_mask, tape_stats, nullptr, seq_m,                            \
        w.ln_scale, w.ln_offset, w.b1, w.b2, T, static_cast<int>(L), fd, args->eps, ef_writes, u_ptr); \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                              \
  } while (0)
      if (!save_mask && !write_stats) DISPATCH_TMA_V6_FWD_U(false, false);
      if (save_mask && write_stats)   DISPATCH_TMA_V6_FWD_U(true, true);
      if (save_mask && !write_stats)  DISPATCH_TMA_V6_FWD_U(true, false);
      return TC2_ERR_INVALID_ARG;
#undef DISPATCH_TMA_V6_FWD_U
    }
  }
  if ((L >= 240 || (!save_mask && L >= 192)) &&
      pt_bw_tma_enabled() && pt_has_sm120_tma(dev) && pt_tma_cubin_ok(dev) &&
      ptr_aligned(z_in, 16ULL) && ptr_aligned(w.w1, 16ULL) && ptr_aligned(w.w2, 16ULL)) {
    const bool use_64 = (L > 256);
    CUtensorMap mx{}, mw1{}, mw2{};
    const uint32_t bm = use_64 ? 64u : 128u;
    if (pt_make_tma_2d(&mx,  z_in, static_cast<uint64_t>(kCz), static_cast<uint64_t>(T), 64u, bm,   CU_TENSOR_MAP_SWIZZLE_128B) &&
        pt_make_tma_2d(&mw1, w.w1, static_cast<uint64_t>(kH),  static_cast<uint64_t>(kCz), 32u, 128u, CU_TENSOR_MAP_SWIZZLE_64B) &&
        pt_make_tma_2d(&mw2, w.w2, static_cast<uint64_t>(kCz), static_cast<uint64_t>(kH),  64u, 32u,  CU_TENSOR_MAP_SWIZZLE_128B)) {
      const dim3 gt(static_cast<unsigned>((T + static_cast<int64_t>(bm) - 1) / static_cast<int64_t>(bm)));
#define DISPATCH_TMA_FWD_U(SM, WS)                                                              \
  do {                                                                                          \
    if (use_64) {                                                                               \
      constexpr size_t sm64 = 32768u + 64u;                                                     \
      pair_trans_tma_fwd_kernel<64, 3, SM, true, WS, false, true><<<gt, dim3(128), sm64, stream>>>( \
          mx, mw1, mw2, z_in, z_out, relu_mask, tape_stats, nullptr, seq_m,                     \
          w.ln_scale, w.ln_offset, w.b1, w.b2, T, static_cast<int>(L), args->eps, u_ptr);       \
    } else {                                                                                    \
      constexpr size_t sm128 = 49152u + 64u;                                                    \
      auto fn = pair_trans_tma_fwd_kernel<128, 2, SM, true, WS, false, true>;                   \
      Tc2Status s = ensure_smem_attr(fn, dev, sm128, stream);                                   \
      if (s != TC2_OK) return s;                                                                \
      fn<<<gt, dim3(256), sm128, stream>>>(                                                     \
          mx, mw1, mw2, z_in, z_out, relu_mask, tape_stats, nullptr, seq_m,                     \
          w.ln_scale, w.ln_offset, w.b1, w.b2, T, static_cast<int>(L), args->eps, u_ptr);       \
    }                                                                                           \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                         \
  } while (0)
      if (!save_mask && !write_stats) DISPATCH_TMA_FWD_U(false, false);
      if (save_mask && write_stats)   DISPATCH_TMA_FWD_U(true, true);
      if (save_mask && !write_stats)  DISPATCH_TMA_FWD_U(true, false);
      return TC2_ERR_INVALID_ARG;
#undef DISPATCH_TMA_FWD_U
    }
  }
#endif

  constexpr size_t sm_bytes = 49152u;
  if (pt_v6_enabled_for(static_cast<int>(L)) && pt_cp_v6_bh64_ok(static_cast<int>(L))) {
    constexpr size_t sm_cp64_64 = static_cast<size_t>(64 * kCz + kCz * 64 + 64 * kCz) * 2u;
    const dim3 g64(static_cast<unsigned>((T + 63) / 64));
#define DISPATCH_CP64_64_FWD_U(SM, WS)                                                               \
  do {                                                                                               \
    auto fn = pair_trans_fwd_cp_bh64_v6_kernel<SM, true, WS, false, true>;                           \
    Tc2Status s = ensure_smem_attr(fn, dev, sm_cp64_64, stream);                                     \
    if (s != TC2_OK) return s;                                                                       \
    fn<<<g64, dim3(128), sm_cp64_64, stream>>>(                                                      \
        z_in, z_out, relu_mask, tape_stats, nullptr, seq_m,                                          \
        w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, fd, args->eps, ef_writes, u_ptr);        \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                              \
  } while (0)
    if (!save_mask && !write_stats) DISPATCH_CP64_64_FWD_U(false, false);
    if (save_mask && write_stats)   DISPATCH_CP64_64_FWD_U(true, true);
    if (save_mask && !write_stats)  DISPATCH_CP64_64_FWD_U(true, false);
    return TC2_ERR_INVALID_ARG;
#undef DISPATCH_CP64_64_FWD_U
  }
  // W12-1: Wave-tail-eliminating EVEN_SPLIT + HAS_U_NEXT specialization for r0 (matches launch_fwd_variant).
  if (!save_mask && !write_stats && !(L >= 240 && L <= 288)) {
    int full_wave_ctas = 0;
    if (should_use_even_split_r0(dev, T, &full_wave_ctas)) {
      auto fn = pair_trans_fwd_kernel<128, 32, false, true, false, false, 2, false, false, true, false, true>;
      Tc2Status s = ensure_smem_attr(fn, dev, sm_bytes, stream);
      if (s != TC2_OK) return s;
      fn<<<dim3(static_cast<unsigned>(full_wave_ctas)), dim3(256), sm_bytes, stream>>>(
          z_in, z_out, relu_mask, tape_stats, nullptr, seq_m,
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps, u_ptr);
      return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
    }
  }
#define DISPATCH_CP_FWD_U(SM, WS)                                                               \
  do {                                                                                          \
    if (L >= 240 && L <= 288) {                                                                 \
      auto fn = pair_trans_fwd_kernel<64, 32, SM, true, WS, false, 2, false, true, false, true, true>; \
      Tc2Status s = ensure_smem_attr(fn, dev, sm_bytes, stream);                                \
      if (s != TC2_OK) return s;                                                                \
      fn<<<dim3(static_cast<unsigned>((T + 63) / 64)), dim3(128), sm_bytes, stream>>>(          \
          z_in, z_out, relu_mask, tape_stats, nullptr, seq_m,                                   \
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps, u_ptr); \
    } else {                                                                                    \
      auto fn = pair_trans_fwd_kernel<128, 32, SM, true, WS, false, 2, false, false, false, false, true>; \
      Tc2Status s = ensure_smem_attr(fn, dev, sm_bytes, stream);                                \
      if (s != TC2_OK) return s;                                                                \
      fn<<<dim3(static_cast<unsigned>((T + 127) / 128)), dim3(256), sm_bytes, stream>>>(        \
          z_in, z_out, relu_mask, tape_stats, nullptr, seq_m,                                   \
          w.ln_scale, w.ln_offset, w.w1, w.b1, w.w2, w.b2, T, static_cast<int>(L), args->eps, u_ptr); \
    }                                                                                           \
    return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;                         \
  } while (0)

  if (!save_mask && !write_stats) DISPATCH_CP_FWD_U(false, false);
  if (save_mask && write_stats)   DISPATCH_CP_FWD_U(true, true);
  if (save_mask && !write_stats)  DISPATCH_CP_FWD_U(true, false);
  return TC2_ERR_INVALID_ARG;
#undef DISPATCH_CP_FWD_U
}

Tc2Status pair_trans_sm120a_bwd(const Tc2PairTransBwdArgs* args) {
  return pair_trans_sm120a_bwd_cfg(args, 0);
}

}  // namespace tc2::trunk

extern "C" TC2_EXPORT Tc2Status tc2_trunk_pt_warmup_sm120a(int dev) {
  int orig_dev = 0;
  if (cudaGetDevice(&orig_dev) != cudaSuccess) return TC2_ERR_CUDA;
  if (dev != orig_dev && cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
  (void)tc2::trunk::cached_sm_count(dev);
  Tc2Status s = tc2::trunk::warmup_cfg_kernels<128, 32, 2, false, false>(dev);
  if (s == TC2_OK) s = tc2::trunk::warmup_cfg_kernels<128, 64, 1, false, false>(dev);
  if (s == TC2_OK) s = tc2::trunk::warmup_cfg_kernels<64, 64, 2, false, false>(dev);
  if (s == TC2_OK) s = tc2::trunk::warmup_cfg_kernels<64, 32, 3, false, false>(dev);
  if (s == TC2_OK) s = tc2::trunk::warmup_cfg_kernels<64, 32, 2, true, true>(dev);
  if (s == TC2_OK) s = tc2::trunk::warmup_fast_specials(dev);
  const cudaError_t r = (dev != orig_dev) ? cudaSetDevice(orig_dev) : cudaSuccess;
  if (s != TC2_OK) return s;
  return (r == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}
