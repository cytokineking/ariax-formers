// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Hopper (sm_90a) TMA + WGMMA + PDL OuterProductMean (S=2, C_o=32, C_z=128):
//   1. opm_sm90a_fwd_kernel<ADD_RES, EMIT_PB, ENABLE_PDL>:
//      - Row-major j-tiled (BM_i=64, BJ=16) so z_in/z_out and optional mr_pb_out[8,L,L]
//        are 100% coalesced contiguous row-major bursts (ZERO 160 KiB stride DRAM aliasing,
//        ZERO uncoalesced stride-L pair_bias writes!).
//      - Pinned sL[64,64] (8 KiB), 2-stage TMA sT[2][64,128] + sZ_in[2][64,128] (L2::evict_first),
//        async TMA store sZ_out[64,128] (normal L2 policy so z1 stays warm for TM_out).
//      - Inline OPM -> MR pair_bias[8,L,L] using exact 16-lane contiguous half-warp
//        FP32 LayerNorm matching mr_v2_pair_ln_proj_fwd_kernel (ZERO z1 HBM re-read).
//   2. opm_sm90a_bwd_dual_kernel<WRITE_DZ, HAS_DZ2, ENABLE_PDL>:
//      - 2-stage TMA L2::evict_first double-buffered dz_out_a / dz_out_b + cp.async sL,
//        async tma_store_3d_evict_first(dz_in) (zero write-allocate L2 thrashing!),
//        dual WGMMA m64n64k16 (dL) + m64n128k16 (dT) + vectorized red.v2.f32(dL).
// Zero TC2_EXPORTs. Zero raw allocations. Zero cuBLAS calls.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <math.h>
#include <stdint.h>

#include <mutex>

#include "../../abi/tc2_trunk_abi.h"
#include "../../core/tc2_l2_pdl.cuh"

namespace tc2::trunk::opm_sm90a {

using bf = __nv_bfloat16;

static constexpr int kCo = 32;
static constexpr int kCz = 128;
static constexpr int kHeads = 8;
static constexpr float kOpmEps = 1e-3f;
static constexpr int kBm = 64;
static constexpr int kBjMax = 16;

// Dynamic SMEM layouts (all buffers 1024 B aligned).
// FWD (EMIT_PB=false): sL(8K) + sT[2](32K) + sZ_in[2](32K) + sZ_out[2](32K) = 104 KiB (2 CTAs/SM!)
// FWD (EMIT_PB=true):  sL(8K) + sT[2](32K) + sZ_in[2](32K) + sZ_out[1](16K) + sPB[8][64][16](16K) = 104 KiB (2 CTAs/SM!)
// W14-7: sZ_in and sZ_out use CU_TENSOR_MAP_SWIZZLE_128B + swz64 (0-way bank conflicts!) and L2_256B.
static constexpr int kFwdSmemNoPb = 104 * 1024;
static constexpr int kFwdSmemPb   = 104 * 1024;

// BWD: sT(16K) + sL[2](16K) + sA[2](32K) [+ sB[2](32K) if HAS_DZ2] = 64 KiB / 96 KiB (2 CTAs/SM!)
static constexpr int kBwdSmemSingle = 64 * 1024;
static constexpr int kBwdSmemDual   = 96 * 1024;

inline const void* current_cu_context() noexcept {
  using Fn = CUresult(CUDAAPI*)(CUcontext*);
  static const Fn fn = []() noexcept -> Fn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    auto st = cudaGetDriverEntryPointByVersion(
        "cuCtxGetCurrent", &p, 12000, cudaEnableDefault, &qr);
#else
    auto st = cudaGetDriverEntryPoint(
        "cuCtxGetCurrent", &p, cudaEnableDefault, &qr);
#endif
    return (st == cudaSuccess && qr == cudaDriverEntryPointSuccess)
               ? reinterpret_cast<Fn>(p)
               : nullptr;
  }();
  if (!fn) return nullptr;
  CUcontext ctx = nullptr;
  return (fn(&ctx) == CUDA_SUCCESS) ? static_cast<const void*>(ctx) : nullptr;
}

template <typename Fn>
inline cudaError_t ensure_smem(Fn kernel, int bytes) {
  static std::mutex mtx;
  struct Entry { const void* fn; const void* ctx; int dev; int bytes; };
  static constexpr int kCap = 256;
  static Entry entries[kCap];
  static int n = 0;
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return e;
  const void* k = reinterpret_cast<const void*>(kernel);
  const void* ctx = current_cu_context();
  std::lock_guard<std::mutex> lk(mtx);
  if (ctx != nullptr) {
    for (int i = 0; i < n; ++i) {
      if (entries[i].fn == k && entries[i].dev == dev && entries[i].ctx == ctx && entries[i].bytes >= bytes) {
        return cudaSuccess;
      }
    }
  }
  e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (e != cudaSuccess) return e;
  if (ctx != nullptr) {
    for (int i = 0; i < n; ++i) {
      if (entries[i].fn == k && entries[i].dev == dev && entries[i].ctx == ctx) {
        entries[i].bytes = bytes;
        return cudaSuccess;
      }
    }
    if (n < kCap) entries[n++] = {k, ctx, dev, bytes};
  }
  return cudaSuccess;
}

inline PFN_cuTensorMapEncodeTiled_v12000 tma_encoder() noexcept {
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

inline bool make_tmap_tflat_2d(CUtensorMap* out, const void* ptr, int L) noexcept {
  const auto enc = tma_encoder();
  if (!enc) return false;
  cuuint64_t gdim[2] = {static_cast<cuuint64_t>(kCz), static_cast<cuuint64_t>(2) * static_cast<cuuint64_t>(L) * kCo};
  cuuint64_t gstr[1] = {static_cast<cuuint64_t>(kCz) * 2ULL};  // 256 B
  cuuint32_t bdim[2] = {64u, 32u};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = enc(
      out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(ptr),
      gdim, gstr, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

inline bool make_tmap_pair_3d(
    CUtensorMap* out, const void* ptr, int L,
    CUtensorMapSwizzle swz, CUtensorMapL2promotion l2p) noexcept {
  const auto enc = tma_encoder();
  if (!enc) return false;
  cuuint64_t gdim[3] = {static_cast<cuuint64_t>(kCz), static_cast<cuuint64_t>(L), static_cast<cuuint64_t>(L)};
  cuuint64_t gstr[2] = {static_cast<cuuint64_t>(kCz) * 2ULL, static_cast<cuuint64_t>(L) * static_cast<cuuint64_t>(kCz) * 2ULL};
  cuuint32_t bdim[3] = {64u, 1u, 64u};
  cuuint32_t estr[3] = {1u, 1u, 1u};
  CUresult r = enc(
      out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3u, const_cast<void*>(ptr),
      gdim, gstr, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz, l2p,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

__device__ __forceinline__ uint32_t sa(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int swz64(int row, int c8) { return row * 8 + (c8 ^ (row & 7)); }
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ float rbf(float x) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;\n" : "=r"(r) : "f"(x));
  return __uint_as_float(r << 16);
}
__device__ __forceinline__ uint32_t add2_rn(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ float shfl_sum4(float v) {
  const uint32_t m4 = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(m4, v, 1);
  v += __shfl_xor_sync(m4, v, 2);
  return v;
}
__device__ __forceinline__ bool seq_ok(int i, const uint8_t* __restrict__ seq_mask) {
  return (seq_mask == nullptr) || (seq_mask[i] != 0u);
}
__device__ __forceinline__ bool msa_ok(int s, int i, int L, const uint8_t* __restrict__ msa_mask) {
  return (msa_mask == nullptr) || (msa_mask[static_cast<int64_t>(s) * L + i] != 0u);
}
__device__ __forceinline__ void cp16_z(uint32_t dst, const void* src, bool pred) {
  const uint32_t sb = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sb) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void fence_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void fence_mbar_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t maddr, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(maddr), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t maddr, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(maddr), "r"(tx_bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t maddr, uint32_t phase) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "OPM_MBAR_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra OPM_MBAR_WAIT_%=;\n"
      "}\n" :: "r"(maddr), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void tma_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void tma_store_3d_norm(
    const void* map, uint32_t smem_src, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group "
      "[%0, {%2, %3, %4}], [%1];\n"
      :: "l"(map), "r"(smem_src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void red_v2_f32(float* p, float v0, float v1) {
  asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
               :: "l"(p), "f"(v0), "f"(v1) : "memory");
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
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t swz) {
  uint64_t d = static_cast<uint64_t>((saddr >> 4) & 0x3fffu);
  d |= static_cast<uint64_t>((lbo >> 4) & 0x3fffu) << 16;
  d |= static_cast<uint64_t>((sbo >> 4) & 0x3fffu) << 32;
  d |= static_cast<uint64_t>(swz & 3u) << 62;
  return d;
}
__device__ __forceinline__ uint64_t dk128(uint32_t s) { return gdesc(s, 16u, 1024u, 1u); }
__device__ __forceinline__ uint64_t dmn128(uint32_t s, uint32_t lbo = 16u) { return gdesc(s, lbo, 1024u, 1u); }

#define OPM90_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define OPM90_D16(b) OPM90_D8(b), OPM90_D8(b+8)
#define OPM90_D32(b) OPM90_D16(b), OPM90_D16(b+16)
#define OPM90_D64(b) OPM90_D32(b), OPM90_D32(b+32)
#define OPM90_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define OPM90_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int TA, int TB, int SD>
__device__ __forceinline__ void wg_n64_ss(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " OPM90_L32 ", %32, %33, %34, 1, 1, %35, %36;\n"
               : OPM90_D32(0) : "l"(a), "l"(b), "n"(SD), "n"(TA), "n"(TB));
}
template <int TA, int TB, int SD>
__device__ __forceinline__ void wg_n128_ss(float (&d)[64], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " OPM90_L64 ", %64, %65, %66, 1, 1, %67, %68;\n"
               : OPM90_D64(0) : "l"(a), "l"(b), "n"(SD), "n"(TA), "n"(TB));
}

#undef OPM90_L64
#undef OPM90_L32
#undef OPM90_D64
#undef OPM90_D32
#undef OPM90_D16
#undef OPM90_D8

#endif  // __CUDA_ARCH__ == 900

// ============================================================================
// 1. opm_sm90a_fwd_kernel<ADD_RES, EMIT_PB, ENABLE_PDL>
//    Grid: (ceil(L / 64), ceil(L / bj)), Block: 128 threads (1 WG).
//    Exact S=2 OPM forward + optional register-resident LayerNorm(Z1) @ W_bias.
// ============================================================================
template <bool ADD_RES, bool EMIT_PB, bool ENABLE_PDL>
__global__ void __launch_bounds__(128, 2)
opm_sm90a_fwd_kernel(
    const __grid_constant__ CUtensorMap tm_tflat,
    const __grid_constant__ CUtensorMap tm_zin,
    const __grid_constant__ CUtensorMap tm_zout,
    const bf* __restrict__ L_proj,           // [2, L, 32]
    const float* __restrict__ b_out,         // [128]
    const float* __restrict__ opm_inv_norm,  // [L, L] or nullptr
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    int L, int bj, bool use_inv_norm,
    const float* __restrict__ mr_ln_z_scale,
    const float* __restrict__ mr_ln_z_offset,
    const bf* __restrict__ mr_w_feat2d,      // [128, 8]
    bf* __restrict__ mr_pb_out,              // [8, L, L]
    float mr_eps,
    bool ev1_store,
    bool t_ev1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  extern __shared__ __align__(1024) unsigned char raw[];
  uint4* sL     = reinterpret_cast<uint4*>(raw);                   //  8 KiB [64_i, 64_k]
  uint4* sT     = reinterpret_cast<uint4*>(raw + 8192u);           // 32 KiB [2][2 strips][32_k, 64_n]
  uint4* sZin   = reinterpret_cast<uint4*>(raw + 40960u);          // 32 KiB [2][2 halves][64_i, 64_f] SWIZZLE_128B
  uint4* sZout  = reinterpret_cast<uint4*>(raw + 73728u);          // 32 KiB [2] (no-PB) or 16 KiB [1] (PB) SWIZZLE_128B
  bf*    sPB    = reinterpret_cast<bf*>(raw + 90112u);             // 16 KiB [8][64][16] bf16 (when EMIT_PB)

  __shared__ uint64_t mbar[2];
  __shared__ uint8_t s_vrow[kBm];
  __shared__ uint8_t s_mi[2][kBm];
  __shared__ uint8_t s_mj[3][kBjMax];  // [0]=seq_ok, [1]=msa0, [2]=msa1
  __shared__ float s_b[kCz];
  __shared__ float s_sc[EMIT_PB ? kCz : 1];
  __shared__ float s_of[EMIT_PB ? kCz : 1];
  __shared__ float s_mean[EMIT_PB ? kBm : 1];
  __shared__ float s_rstd[EMIT_PB ? kBm : 1];

  const int tid = threadIdx.x;
  const int w_in = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int rlo = w_in * 16 + g;
  const int rhi = rlo + 8;

  const int i0 = blockIdx.x * kBm;
  const int j0 = blockIdx.y * bj;
  const int j_cnt = min(bj, L - j0);
  if (i0 >= L || j_cnt <= 0) return;

  // Load invariant biases & LN affine params + W_bias mma B-fragments ONCE before loop/pdl_wait!
  s_b[tid] = rbf(__ldg(b_out + tid));
  uint32_t w_frag[8][2];
  if constexpr (EMIT_PB) {
    s_sc[tid] = __ldg(mr_ln_z_scale + tid);
    s_of[tid] = __ldg(mr_ln_z_offset + tid);
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int k0 = ks * 16 + 2 * t;
      const int k1 = k0 + 8;
      w_frag[ks][0] = pack2(__bfloat162float(__ldg(mr_w_feat2d + k0 * kHeads + g)),
                            __bfloat162float(__ldg(mr_w_feat2d + (k0 + 1) * kHeads + g)));
      w_frag[ks][1] = pack2(__bfloat162float(__ldg(mr_w_feat2d + k1 * kHeads + g)),
                            __bfloat162float(__ldg(mr_w_feat2d + (k1 + 1) * kHeads + g)));
    }
  }
  if (tid == 0) {
    mbar_init(sa(&mbar[0]), 1u);
    mbar_init(sa(&mbar[1]), 1u);
    fence_mbar_init();
  }
  __syncthreads();

  tc2::trunk::l2_pdl::pdl_wait_if<ENABLE_PDL>();

  // Cache row/col masks once per CTA.
  if (tid < kBm) {
    const int ig = i0 + tid;
    const bool ok = (ig < L) && seq_ok(ig, seq_mask);
    s_vrow[tid] = ok ? 1u : 0u;
    s_mi[0][tid] = (ok && msa_ok(0, ig, L, msa_mask)) ? 1u : 0u;
    s_mi[1][tid] = (ok && msa_ok(1, ig, L, msa_mask)) ? 1u : 0u;
  }
  if (tid < kBjMax) {
    if (tid < j_cnt) {
      const int jg = j0 + tid;
      const bool jok = seq_ok(jg, seq_mask);
      s_mj[0][tid] = jok ? 1u : 0u;
      s_mj[1][tid] = (jok && msa_ok(0, jg, L, msa_mask)) ? 1u : 0u;
      s_mj[2][tid] = (jok && msa_ok(1, jg, L, msa_mask)) ? 1u : 0u;
    } else {
      s_mj[0][tid] = 0u;
      s_mj[1][tid] = 0u;
      s_mj[2][tid] = 0u;
    }
  }
  __syncthreads();

  // Pin sL[64_i, 64_k] (SWIZZLE_128B: c8=0..3 from s=0, c8=4..7 from s=1).
  #pragma unroll
  for (int idx = tid; idx < kBm * 8; idx += 128) {
    const int r = idx >> 3;
    const int c8 = idx & 7;
    const int s = c8 >> 2;
    const int sc8 = c8 & 3;
    const bool ok = (s_mi[s][r] != 0u);
    cp16_z(sa(&sL[swz64(r, c8)]),
           reinterpret_cast<const uint4*>(L_proj + (static_cast<int64_t>(s) * L + (ok ? (i0 + r) : 0)) * kCo) + sc8,
           ok);
  }
  cp_commit();

  auto issue_load = [&](int it, int st) -> uint32_t {
    const bool jok = (s_mj[0][it] != 0u);
    if (!jok) return 0u;
    const bool m0 = (s_mj[1][it] != 0u);
    const bool m1 = (s_mj[2][it] != 0u);
    const uint32_t tx = (ADD_RES ? 16384u : 0u) + (m0 ? 8192u : 0u) + (m1 ? 8192u : 0u);
    if (tx == 0u) return 0u;
    const uint32_t mb = sa(&mbar[st]);
    mbar_expect_tx(mb, tx);
    const int jg = j0 + it;
    uint4* sTs = sT + st * 1024;
    if (m0) {
      if (t_ev1) {
        tc2::trunk::l2_pdl::tma_load_2d_evict_first(&tm_tflat, sa(sTs + 0),   mb, 0,  jg * kCo);
        tc2::trunk::l2_pdl::tma_load_2d_evict_first(&tm_tflat, sa(sTs + 512), mb, 64, jg * kCo);
      } else {
        tc2::trunk::l2_pdl::tma_load_2d(&tm_tflat, sa(sTs + 0),   mb, 0,  jg * kCo);
        tc2::trunk::l2_pdl::tma_load_2d(&tm_tflat, sa(sTs + 512), mb, 64, jg * kCo);
      }
    }
    if (m1) {
      if (t_ev1) {
        tc2::trunk::l2_pdl::tma_load_2d_evict_first(&tm_tflat, sa(sTs + 256), mb, 0,  (L + jg) * kCo);
        tc2::trunk::l2_pdl::tma_load_2d_evict_first(&tm_tflat, sa(sTs + 768), mb, 64, (L + jg) * kCo);
      } else {
        tc2::trunk::l2_pdl::tma_load_2d(&tm_tflat, sa(sTs + 256), mb, 0,  (L + jg) * kCo);
        tc2::trunk::l2_pdl::tma_load_2d(&tm_tflat, sa(sTs + 768), mb, 64, (L + jg) * kCo);
      }
    }
    if constexpr (ADD_RES) {
      uint4* sZs = sZin + st * 1024;
      tc2::trunk::l2_pdl::tma_load_3d_evict_first(&tm_zin, sa(sZs + 0),   mb, 0,  jg, i0);
      tc2::trunk::l2_pdl::tma_load_3d_evict_first(&tm_zin, sa(sZs + 512), mb, 64, jg, i0);
    }
    return tx;
  };

  auto tx_for = [&](int it) -> uint32_t {
    if (s_mj[0][it] == 0u) return 0u;
    return (ADD_RES ? 16384u : 0u) + (s_mj[1][it] ? 8192u : 0u) + (s_mj[2][it] ? 8192u : 0u);
  };

  bool htx0 = false, htx1 = false;
  uint32_t ph0 = 0u, ph1 = 0u;
  if (tid == 0) {
    (void)issue_load(0, 0);
  }
  htx0 = (tx_for(0) != 0u);
  cp_wait<0>();
  fence_async();
  __syncthreads();

  const bool lo_live = (s_vrow[rlo] != 0u);
  const bool hi_live = (s_vrow[rhi] != 0u);
  const int i_lo = i0 + rlo;
  const int i_hi = i0 + rhi;
  const bool lo_m0 = (s_mi[0][rlo] != 0u);
  const bool lo_m1 = (s_mi[1][rlo] != 0u);
  const bool hi_m0 = (s_mi[0][rhi] != 0u);
  const bool hi_m1 = (s_mi[1][rhi] != 0u);
  const uint32_t lb = sa(sL);

  for (int it = 0; it < j_cnt; ++it) {
    const int st = it & 1;
    const int nxt = st ^ 1;
    const int jg = j0 + it;
    const bool jok = (s_mj[0][it] != 0u);
    const bool m0_j = (s_mj[1][it] != 0u);
    const bool m1_j = (s_mj[2][it] != 0u);

    if (st == 0) {
      if (htx0) { mbar_wait(sa(&mbar[0]), ph0); ph0 ^= 1u; }
    } else {
      if (htx1) { mbar_wait(sa(&mbar[1]), ph1); ph1 ^= 1u; }
    }
    if (it + 1 < j_cnt) {
      if (tid == 0) (void)issue_load(it + 1, nxt);
      if (nxt == 0) htx0 = (tx_for(it + 1) != 0u);
      else          htx1 = (tx_for(it + 1) != 0u);
    }

    float ah[64];
    if (jok && (m0_j || m1_j)) {
      const uint32_t tb = sa(sT + st * 1024);
      wg_fence();
      if (m0_j && m1_j) {
        wg_n128_ss<0, 1, 0>(ah, dk128(lb + 0u),  dmn128(tb + 0u,    8192u));
        wg_n128_ss<0, 1, 1>(ah, dk128(lb + 32u), dmn128(tb + 2048u, 8192u));
        wg_n128_ss<0, 1, 1>(ah, dk128(lb + 64u), dmn128(tb + 4096u, 8192u));
        wg_n128_ss<0, 1, 1>(ah, dk128(lb + 96u), dmn128(tb + 6144u, 8192u));
      } else if (m0_j) {
        wg_n128_ss<0, 1, 0>(ah, dk128(lb + 0u),  dmn128(tb + 0u,    8192u));
        wg_n128_ss<0, 1, 1>(ah, dk128(lb + 32u), dmn128(tb + 2048u, 8192u));
      } else {
        wg_n128_ss<0, 1, 0>(ah, dk128(lb + 64u), dmn128(tb + 4096u, 8192u));
        wg_n128_ss<0, 1, 1>(ah, dk128(lb + 96u), dmn128(tb + 6144u, 8192u));
      }
      wg_commit();
      wg_wait<0>();
    } else {
      #pragma unroll
      for (int q = 0; q < 64; ++q) ah[q] = 0.0f;
    }

    // Ensure target sZout buffer is free (double-buffered when !EMIT_PB!).
    if constexpr (!EMIT_PB) {
      if (tid == 0 && it >= 2) tma_wait_read<1>();
    } else {
      if (tid == 0 && it >= 1) tma_wait_read<0>();
    }
    __syncthreads();

    float inv_lo = 0.0f, inv_hi = 0.0f;
    if (jok) {
      if (lo_live) {
        if (use_inv_norm) inv_lo = __ldg(opm_inv_norm + static_cast<int64_t>(i_lo) * L + jg);
        else {
          const float norm = ((m0_j && lo_m0) ? 1.0f : 0.0f) + ((m1_j && lo_m1) ? 1.0f : 0.0f);
          inv_lo = 1.0f / (kOpmEps + norm);
        }
      }
      if (hi_live) {
        if (use_inv_norm) inv_hi = __ldg(opm_inv_norm + static_cast<int64_t>(i_hi) * L + jg);
        else {
          const float norm = ((m0_j && hi_m0) ? 1.0f : 0.0f) + ((m1_j && hi_m1) ? 1.0f : 0.0f);
          inv_hi = 1.0f / (kOpmEps + norm);
        }
      }
    }

    uint4* sZout_st = EMIT_PB ? sZout : (sZout + st * 1024);
    uint4* sZi0_u4 = sZin + st * 1024;
    uint4* sZi1_u4 = sZi0_u4 + 512;
    uint4* sZo0_u4 = sZout_st;
    uint4* sZo1_u4 = sZout_st + 512;

    uint32_t z1_lo[16], z1_hi[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int col = j * 8 + 2 * t;
      const int half = j >> 3;
      const int c8 = j & 7;
      const int sw_lo = swz64(rlo, c8);
      const int sw_hi = swz64(rhi, c8);
      const float bv0 = s_b[col];
      const float bv1 = s_b[col + 1];
      uint32_t ov_lo = 0u, ov_hi = 0u;
      if (jok && lo_live) {
        ov_lo = pack2(rbf((ah[j * 4 + 0] + bv0) * inv_lo), rbf((ah[j * 4 + 1] + bv1) * inv_lo));
        if constexpr (ADD_RES) {
          const uint32_t zv = *(reinterpret_cast<const uint32_t*>(&(half == 0 ? sZi0_u4 : sZi1_u4)[sw_lo]) + t);
          ov_lo = add2_rn(zv, ov_lo);
        }
      }
      if (jok && hi_live) {
        ov_hi = pack2(rbf((ah[j * 4 + 2] + bv0) * inv_hi), rbf((ah[j * 4 + 3] + bv1) * inv_hi));
        if constexpr (ADD_RES) {
          const uint32_t zv = *(reinterpret_cast<const uint32_t*>(&(half == 0 ? sZi0_u4 : sZi1_u4)[sw_hi]) + t);
          ov_hi = add2_rn(zv, ov_hi);
        }
      }
      *(reinterpret_cast<uint32_t*>(&(half == 0 ? sZo0_u4 : sZo1_u4)[sw_lo]) + t) = ov_lo;
      *(reinterpret_cast<uint32_t*>(&(half == 0 ? sZo0_u4 : sZo1_u4)[sw_hi]) + t) = ov_hi;
      if constexpr (EMIT_PB) {
        z1_lo[j] = ov_lo;
        z1_hi[j] = ov_hi;
      }
    }

    // Fire TMA store FIRST so global store drains in parallel with pair_bias LN+MMA!
    fence_async();
    __syncthreads();
    if (tid == 0) {
      if (ev1_store) {
        tc2::trunk::l2_pdl::tma_store_3d_evict_first(&tm_zout, sa(sZout_st),       0,  jg, i0);
        tc2::trunk::l2_pdl::tma_store_3d_evict_first(&tm_zout, sa(sZout_st + 512), 64, jg, i0);
      } else {
        tma_store_3d_norm(&tm_zout, sa(sZout_st),       0,  jg, i0);
        tma_store_3d_norm(&tm_zout, sa(sZout_st + 512), 64, jg, i0);
      }
      tma_commit();
    }

    if constexpr (EMIT_PB) {
      if (jok) {
        // Match mr_v2_pair_ln_proj_fwd_kernel's exact 16-lane contiguous FP32 LayerNorm
        // reduction tree (read-only over sZout_st while async TMA store drains!).
        const int hw = lane >> 4;
        const int c8_h = lane & 15;
        const uint32_t hw_mask = hw ? 0xffff0000u : 0x0000ffffu;
        #pragma unroll
        for (int rr_it = 0; rr_it < 8; ++rr_it) {
          const int rl = w_in * 16 + rr_it * 2 + hw;
          const bool r_ok = (s_vrow[rl] != 0u);
          __syncwarp(hw_mask);
          const uint4 u = r_ok
              ? ((c8_h < 8) ? sZo0_u4[swz64(rl, c8_h)] : sZo1_u4[swz64(rl, c8_h - 8)])
              : make_uint4(0u, 0u, 0u, 0u);
          float v[8] = {bf_lo(u.x), bf_hi(u.x), bf_lo(u.y), bf_hi(u.y),
                        bf_lo(u.z), bf_hi(u.z), bf_lo(u.w), bf_hi(u.w)};
          float sum = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
          sum += __shfl_xor_sync(hw_mask, sum, 1);
          sum += __shfl_xor_sync(hw_mask, sum, 2);
          sum += __shfl_xor_sync(hw_mask, sum, 4);
          sum += __shfl_xor_sync(hw_mask, sum, 8);
          const float mean = sum * (1.0f / 128.0f);
          float var = 0.0f;
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            float d = v[e] - mean;
            v[e] = d;
            var += d * d;
          }
          var += __shfl_xor_sync(hw_mask, var, 1);
          var += __shfl_xor_sync(hw_mask, var, 2);
          var += __shfl_xor_sync(hw_mask, var, 4);
          var += __shfl_xor_sync(hw_mask, var, 8);
          if (c8_h == 0) {
            s_mean[rl] = r_ok ? mean : 0.0f;
            s_rstd[rl] = r_ok ? rsqrtf(var * (1.0f / 128.0f) + mr_eps) : 0.0f;
          }
        }
        __syncthreads();
        const float mean_lo = lo_live ? s_mean[rlo] : 0.0f;
        const float rstd_lo = lo_live ? s_rstd[rlo] : 0.0f;
        const float mean_hi = hi_live ? s_mean[rhi] : 0.0f;
        const float rstd_hi = hi_live ? s_rstd[rhi] : 0.0f;

        // Register-resident 8 x mma.sync.m16n8k16 (ZERO W SMEM reads, ZERO pb shuffles!).
        float pb_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int c0 = (ks * 2 + 0) * 8 + 2 * t;
          const int c1 = (ks * 2 + 1) * 8 + 2 * t;
          const float2 sc0 = *reinterpret_cast<const float2*>(&s_sc[c0]);
          const float2 of0 = *reinterpret_cast<const float2*>(&s_of[c0]);
          const float2 sc1 = *reinterpret_cast<const float2*>(&s_sc[c1]);
          const float2 of1 = *reinterpret_cast<const float2*>(&s_of[c1]);
          uint32_t a_f[4];
          a_f[0] = pack2((bf_lo(z1_lo[ks * 2 + 0]) - mean_lo) * rstd_lo * sc0.x + of0.x,
                         (bf_hi(z1_lo[ks * 2 + 0]) - mean_lo) * rstd_lo * sc0.y + of0.y);
          a_f[1] = pack2((bf_lo(z1_hi[ks * 2 + 0]) - mean_hi) * rstd_hi * sc0.x + of0.x,
                         (bf_hi(z1_hi[ks * 2 + 0]) - mean_hi) * rstd_hi * sc0.y + of0.y);
          a_f[2] = pack2((bf_lo(z1_lo[ks * 2 + 1]) - mean_lo) * rstd_lo * sc1.x + of1.x,
                         (bf_hi(z1_lo[ks * 2 + 1]) - mean_lo) * rstd_lo * sc1.y + of1.y);
          a_f[3] = pack2((bf_lo(z1_hi[ks * 2 + 1]) - mean_hi) * rstd_hi * sc1.x + of1.x,
                         (bf_hi(z1_hi[ks * 2 + 1]) - mean_hi) * rstd_hi * sc1.y + of1.y);
          mma_m16n8k16_bf16(pb_d, a_f, w_frag[ks], pb_d);
        }
        const bf z0 = __float2bfloat16_rn(0.0f);
        sPB[((2 * t + 0) * kBm + rlo) * kBjMax + it] = lo_live ? __float2bfloat16_rn(pb_d[0]) : z0;
        sPB[((2 * t + 1) * kBm + rlo) * kBjMax + it] = lo_live ? __float2bfloat16_rn(pb_d[1]) : z0;
        sPB[((2 * t + 0) * kBm + rhi) * kBjMax + it] = hi_live ? __float2bfloat16_rn(pb_d[2]) : z0;
        sPB[((2 * t + 1) * kBm + rhi) * kBjMax + it] = hi_live ? __float2bfloat16_rn(pb_d[3]) : z0;
      } else {
        const bf z0 = __float2bfloat16_rn(0.0f);
        sPB[((2 * t + 0) * kBm + rlo) * kBjMax + it] = z0;
        sPB[((2 * t + 1) * kBm + rlo) * kBjMax + it] = z0;
        sPB[((2 * t + 0) * kBm + rhi) * kBjMax + it] = z0;
        sPB[((2 * t + 1) * kBm + rhi) * kBjMax + it] = z0;
      }
    }
    // Wait before next iter+1 overwrites sT[st]/sZin[st] via TMA, AND before sPB flush reads cross-warp sPB!
    if constexpr (EMIT_PB) {
      __syncthreads();
    } else if (it + 1 < j_cnt) {
      __syncthreads();
    }
  }

  // Coalesced full-sector flush of sPB[8][64][16] -> mr_pb_out[8, L, L].
  if constexpr (EMIT_PB) {
    const int64_t T_len = static_cast<int64_t>(L) * L;
    const bool full_aligned =
        ((j_cnt == 8) || (j_cnt == 16)) && ((L & 7) == 0) && ((j0 & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(mr_pb_out) & 15ULL) == 0ULL);
    if (full_aligned) {
      const int n_u4 = j_cnt >> 3;  // 1 for bj=8, 2 for bj=16
      const int total_u4 = kHeads * kBm * n_u4;
      for (int idx = tid; idx < total_u4; idx += 128) {
        const int half = (n_u4 == 2) ? (idx & 1) : 0;
        const int hr = (n_u4 == 2) ? (idx >> 1) : idx;
        const int hh = hr >> 6;
        const int r = hr & 63;
        const int ig = i0 + r;
        if (ig >= L) continue;
        const int64_t dst_off = static_cast<int64_t>(hh) * T_len + static_cast<int64_t>(ig) * L + j0 + half * 8;
        *reinterpret_cast<uint4*>(mr_pb_out + dst_off) =
            *reinterpret_cast<const uint4*>(&sPB[(hh * kBm + r) * kBjMax + half * 8]);
      }
    } else {
      for (int hh = 0; hh < kHeads; ++hh) {
        const int64_t h_base = static_cast<int64_t>(hh) * T_len;
        for (int r = w_in; r < kBm; r += 4) {
          const int ig = i0 + r;
          if (ig >= L) continue;
          if (lane < j_cnt) {
            mr_pb_out[h_base + static_cast<int64_t>(ig) * L + j0 + lane] =
                sPB[(hh * kBm + r) * kBjMax + lane];
          }
        }
      }
    }
  }
  tc2::trunk::l2_pdl::pdl_launch_dependents_if<ENABLE_PDL>();
  if (tid == 0) tma_wait_read<0>();
#else
  (void)tm_tflat; (void)tm_zin; (void)tm_zout; (void)L_proj; (void)b_out; (void)opm_inv_norm;
  (void)seq_mask; (void)msa_mask; (void)L; (void)bj; (void)use_inv_norm;
  (void)mr_ln_z_scale; (void)mr_ln_z_offset; (void)mr_w_feat2d; (void)mr_pb_out; (void)mr_eps;
  (void)ev1_store; (void)t_ev1;
#endif
}

// ============================================================================
// 2. opm_sm90a_bwd_dual_kernel<WRITE_DZ, HAS_DZ2, ENABLE_PDL>
//    Grid: (L), Block: 128 threads (1 WG).
//    2-stage TMA L2::evict_first dz_out_a/b + async tma_store_3d_evict_first(dz_in)
//    + dual WGMMA m64n64k16 (dL) & m64n128k16 (dT) + red.relaxed.gpu.global.add.v2.f32!
// ============================================================================
template <bool WRITE_DZ, bool HAS_DZ2, bool ENABLE_PDL>
__global__ void __launch_bounds__(128, 2)
opm_sm90a_bwd_dual_kernel(
    const __grid_constant__ CUtensorMap tm_tflat,
    const __grid_constant__ CUtensorMap tm_dza,
    const __grid_constant__ CUtensorMap tm_dzb,
    const __grid_constant__ CUtensorMap tm_dzin,
    const bf* __restrict__ L_proj,           // [2, L, 32]
    bf* __restrict__ dz_in_raw,              // [L, L, 128] or nullptr (used for add_dz or !j_ok or !HAS_DZ2)
    const float* __restrict__ opm_inv_norm,  // [L, L] or nullptr
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ msa_mask,
    float* __restrict__ dL_f32,              // [2, L, 32] pre-zeroed!
    bf* __restrict__ dT_out,                 // [2, L, 32, 128]
    int L, bool use_inv_norm, bool add_res, bool add_dz,
    int j_grp_shift, bool st_cs_dzin, bool ev1_dt, bool t_ev1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  extern __shared__ __align__(1024) unsigned char raw[];
  uint4* sT = reinterpret_cast<uint4*>(raw);                   // 16 KiB [2 strips][64_sc, 64_f] SWIZZLE_128B
  uint4* sL = reinterpret_cast<uint4*>(raw + 16384u);          // 16 KiB [2 stages][64_i, 64_sc] SWIZZLE_128B
  uint4* sA = reinterpret_cast<uint4*>(raw + 32768u);          // 32 KiB [2 stages][2 strips][64_i, 64_f]
  uint4* sB = HAS_DZ2 ? reinterpret_cast<uint4*>(raw + 65536u) : nullptr;  // 32 KiB (if HAS_DZ2)

  __shared__ uint64_t mbar_t;
  __shared__ uint64_t mbar[2];
  __shared__ uint8_t s_vrow[kBm];
  __shared__ uint8_t s_mi[2][kBm];
  __shared__ float s_inv[kBm];

  const int tid = threadIdx.x;
  const int w_in = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int rlo = w_in * 16 + g;
  const int rhi = rlo + 8;

  const int j = blockIdx.x;
  if (j >= L) return;

  tc2::trunk::l2_pdl::pdl_wait_if<ENABLE_PDL>();

  const bool j_ok = seq_ok(j, seq_mask);
  if (!j_ok) {
    if constexpr (WRITE_DZ) {
      const int r0 = tid >> 4;
      const int f8 = tid & 15;
      const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
      for (int i = r0; i < L; i += 8) {
        st_cs_u4(dz_in_raw + (static_cast<int64_t>(i) * L + j) * kCz + f8 * 8, z0);
      }
    }
    tc2::trunk::l2_pdl::pdl_launch_dependents_if<ENABLE_PDL>();
    return;
  }

  const bool m0_j = msa_ok(0, j, L, msa_mask);
  const bool m1_j = msa_ok(1, j, L, msa_mask);
  const int n_it = (L + kBm - 1) / kBm;

  if (tid == 0) {
    mbar_init(sa(&mbar_t), 1u);
    mbar_init(sa(&mbar[0]), 1u);
    mbar_init(sa(&mbar[1]), 1u);
    fence_mbar_init();
  }
  __syncthreads();

  // Load T_flat[s=0..1, j, 32, 128] once into sT (zero dead s half so wgmma is NaN-safe!).
  const uint32_t tx_t = (m0_j ? 8192u : 0u) + (m1_j ? 8192u : 0u);
  if (tid == 0 && tx_t > 0u) {
    const uint32_t mbt = sa(&mbar_t);
    mbar_expect_tx(mbt, tx_t);
    if (m0_j) {
      if (t_ev1) {
        tc2::trunk::l2_pdl::tma_load_2d_evict_first(&tm_tflat, sa(sT + 0),   mbt, 0,  j * kCo);
        tc2::trunk::l2_pdl::tma_load_2d_evict_first(&tm_tflat, sa(sT + 512), mbt, 64, j * kCo);
      } else {
        tc2::trunk::l2_pdl::tma_load_2d(&tm_tflat, sa(sT + 0),   mbt, 0,  j * kCo);
        tc2::trunk::l2_pdl::tma_load_2d(&tm_tflat, sa(sT + 512), mbt, 64, j * kCo);
      }
    }
    if (m1_j) {
      if (t_ev1) {
        tc2::trunk::l2_pdl::tma_load_2d_evict_first(&tm_tflat, sa(sT + 256), mbt, 0,  (L + j) * kCo);
        tc2::trunk::l2_pdl::tma_load_2d_evict_first(&tm_tflat, sa(sT + 768), mbt, 64, (L + j) * kCo);
      } else {
        tc2::trunk::l2_pdl::tma_load_2d(&tm_tflat, sa(sT + 256), mbt, 0,  (L + j) * kCo);
        tc2::trunk::l2_pdl::tma_load_2d(&tm_tflat, sa(sT + 768), mbt, 64, (L + j) * kCo);
      }
    }
  }
  if (!m0_j) {
    const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int idx = tid; idx < 256; idx += 128) {
      sT[idx] = z0;
      sT[512 + idx] = z0;
    }
  }
  if (!m1_j) {
    const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int idx = tid; idx < 256; idx += 128) {
      sT[256 + idx] = z0;
      sT[768 + idx] = z0;
    }
  }

  auto it_for = [&](int step) -> int {
    return (j_grp_shift < 0) ? ((step + j) % n_it) : ((step + (j >> j_grp_shift)) % n_it);
  };
  auto issue_step_loads = [&](int step, int st) {
    const int it = it_for(step);
    const int i0 = it * kBm;
    if (tid == 0) {
      const uint32_t mb = sa(&mbar[st]);
      const uint32_t tx = HAS_DZ2 ? 32768u : 16384u;
      mbar_expect_tx(mb, tx);
      uint4* sAs = sA + st * 1024;
      tc2::trunk::l2_pdl::tma_load_3d_evict_first(&tm_dza, sa(sAs + 0),   mb, 0,  j, i0);
      tc2::trunk::l2_pdl::tma_load_3d_evict_first(&tm_dza, sa(sAs + 512), mb, 64, j, i0);
      if constexpr (HAS_DZ2) {
        uint4* sBs = sB + st * 1024;
        tc2::trunk::l2_pdl::tma_load_3d_evict_first(&tm_dzb, sa(sBs + 0),   mb, 0,  j, i0);
        tc2::trunk::l2_pdl::tma_load_3d_evict_first(&tm_dzb, sa(sBs + 512), mb, 64, j, i0);
      }
    }
    uint4* sLs = sL + st * 512;
    #pragma unroll
    for (int idx = tid; idx < kBm * 8; idx += 128) {
      const int r = idx >> 3;
      const int c8 = idx & 7;
      const int s = c8 >> 2;
      const int sc8 = c8 & 3;
      const int ig = i0 + r;
      const bool ok = (ig < L) && ((s == 0) ? m0_j : m1_j) && seq_ok(ig, seq_mask) && msa_ok(s, ig, L, msa_mask);
      cp16_z(sa(&sLs[swz64(r, c8)]),
             reinterpret_cast<const uint4*>(L_proj + (static_cast<int64_t>(s) * L + (ok ? ig : 0)) * kCo) + sc8,
             ok);
    }
    cp_commit();
  };

  issue_step_loads(0, 0);
  if (tx_t > 0u) mbar_wait(sa(&mbar_t), 0u);
  fence_async();
  __syncthreads();

  float dT_acc[64];
  #pragma unroll
  for (int q = 0; q < 64; ++q) dT_acc[q] = 0.0f;

  uint32_t ph0 = 0u, ph1 = 0u;
  const uint32_t tb = sa(sT);
  const bool use_tma_dzin = WRITE_DZ && HAS_DZ2 && !add_dz && !st_cs_dzin;

  for (int step = 0; step < n_it; ++step) {
    const int st = step & 1;
    const int nxt = st ^ 1;
    const int it = it_for(step);
    const int i0 = it * kBm;

    // Prefetch row masks + inv_norm BEFORE mbar_wait so __ldg overlaps with TMA!
    if (tid < kBm) {
      const int ig = i0 + tid;
      const bool i_ok = (ig < L) && seq_ok(ig, seq_mask);
      s_vrow[tid] = i_ok ? 1u : 0u;
      if (i_ok) {
        const bool l0 = m0_j && msa_ok(0, ig, L, msa_mask);
        const bool l1 = m1_j && msa_ok(1, ig, L, msa_mask);
        s_mi[0][tid] = l0 ? 1u : 0u;
        s_mi[1][tid] = l1 ? 1u : 0u;
        if (use_inv_norm) {
          s_inv[tid] = __ldg(opm_inv_norm + static_cast<int64_t>(ig) * L + j);
        } else {
          const float norm = (l0 ? 1.0f : 0.0f) + (l1 ? 1.0f : 0.0f);
          s_inv[tid] = 1.0f / (kOpmEps + norm);
        }
      } else {
        s_mi[0][tid] = 0u;
        s_mi[1][tid] = 0u;
        s_inv[tid] = 0.0f;
      }
    }
    if (st == 0) { mbar_wait(sa(&mbar[0]), ph0); ph0 ^= 1u; }
    else         { mbar_wait(sa(&mbar[1]), ph1); ph1 ^= 1u; }
    cp_wait<0>();
    __syncthreads();

    // Fuse dz_out_a (+ dz_out_b) -> sA[st] (g = v * inv_norm), and optionally sB[st] (out_v) for TMA store.
    uint4* sAs = sA + st * 1024;
    uint4* sBs = nullptr;
    if constexpr (HAS_DZ2) sBs = sB + st * 1024;
    const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int idx = tid; idx < kBm * 16; idx += 128) {
      const int r = idx >> 4;
      const int f8 = idx & 15;
      const int sw_off = (f8 >> 3) * 512 + swz64(r, f8 & 7);
      const bool i_ok = (s_vrow[r] != 0u);
      if (!i_ok) {
        sAs[sw_off] = z0;
        if (use_tma_dzin) {
          sBs[sw_off] = z0;
        } else if constexpr (WRITE_DZ) {
          const int ig = i0 + r;
          if (ig < L) st_cs_u4(dz_in_raw + (static_cast<int64_t>(ig) * L + j) * kCz + f8 * 8, z0);
        }
      } else {
        uint4 v = sAs[sw_off];
        if constexpr (HAS_DZ2) {
          const uint4 v2 = sBs[sw_off];
          v = make_uint4(add2_rn(v.x, v2.x), add2_rn(v.y, v2.y), add2_rn(v.z, v2.z), add2_rn(v.w, v2.w));
        }
        const float inv_n = s_inv[r];
        sAs[sw_off] = make_uint4(
            pack2(bf_lo(v.x) * inv_n, bf_hi(v.x) * inv_n),
            pack2(bf_lo(v.y) * inv_n, bf_hi(v.y) * inv_n),
            pack2(bf_lo(v.z) * inv_n, bf_hi(v.z) * inv_n),
            pack2(bf_lo(v.w) * inv_n, bf_hi(v.w) * inv_n));
        if constexpr (WRITE_DZ) {
          uint4 out_v = add_res ? v : z0;
          if (use_tma_dzin) {
            sBs[sw_off] = out_v;
          } else {
            const int64_t off = (static_cast<int64_t>(i0 + r) * L + j) * kCz + f8 * 8;
            if (add_dz) {
              const uint4 pv = ld_cs_u4(dz_in_raw + off);
              out_v = make_uint4(add2_rn(out_v.x, pv.x), add2_rn(out_v.y, pv.y),
                                 add2_rn(out_v.z, pv.z), add2_rn(out_v.w, pv.w));
            }
            st_cs_u4(dz_in_raw + off, out_v);
          }
        }
      }
    }

    fence_async();
    __syncthreads();

    // Launch async TMA store of dz_in (evict_first!) from sB[st], and prefetch next tile into st^1!
    if (use_tma_dzin && tid == 0) {
      tc2::trunk::l2_pdl::tma_store_3d_evict_first(&tm_dzin, sa(sBs + 0),   0,  j, i0);
      tc2::trunk::l2_pdl::tma_store_3d_evict_first(&tm_dzin, sa(sBs + 512), 64, j, i0);
      tma_commit();
      if (step + 1 < n_it) tma_wait_read<1>();
    }
    if (step + 1 < n_it) {
      issue_step_loads(step + 1, nxt);
    }

    // Dual WGMMA: dL = G @ T^T (m64n64k16 SS <0,0>) and dT += L^T @ G (m64n128k16 SS <1,1>).
    if (m0_j || m1_j) {
      const uint32_t ab = sa(sAs);
      const uint32_t lb = sa(sL + st * 512);
      float dl[32];
      wg_fence();
      wg_n64_ss<0, 0, 0>(dl, dk128(ab + 0u),         dk128(tb + 0u));
      wg_n64_ss<0, 0, 1>(dl, dk128(ab + 32u),        dk128(tb + 32u));
      wg_n64_ss<0, 0, 1>(dl, dk128(ab + 64u),        dk128(tb + 64u));
      wg_n64_ss<0, 0, 1>(dl, dk128(ab + 96u),        dk128(tb + 96u));
      wg_n64_ss<0, 0, 1>(dl, dk128(ab + 8192u + 0u), dk128(tb + 8192u + 0u));
      wg_n64_ss<0, 0, 1>(dl, dk128(ab + 8192u + 32u), dk128(tb + 8192u + 32u));
      wg_n64_ss<0, 0, 1>(dl, dk128(ab + 8192u + 64u), dk128(tb + 8192u + 64u));
      wg_n64_ss<0, 0, 1>(dl, dk128(ab + 8192u + 96u), dk128(tb + 8192u + 96u));

      if (step == 0) {
        wg_n128_ss<1, 1, 0>(dT_acc, dmn128(lb + 0u,    16u), dmn128(ab + 0u,    8192u));
        wg_n128_ss<1, 1, 1>(dT_acc, dmn128(lb + 2048u, 16u), dmn128(ab + 2048u, 8192u));
        wg_n128_ss<1, 1, 1>(dT_acc, dmn128(lb + 4096u, 16u), dmn128(ab + 4096u, 8192u));
        wg_n128_ss<1, 1, 1>(dT_acc, dmn128(lb + 6144u, 16u), dmn128(ab + 6144u, 8192u));
      } else {
        wg_n128_ss<1, 1, 1>(dT_acc, dmn128(lb + 0u,    16u), dmn128(ab + 0u,    8192u));
        wg_n128_ss<1, 1, 1>(dT_acc, dmn128(lb + 2048u, 16u), dmn128(ab + 2048u, 8192u));
        wg_n128_ss<1, 1, 1>(dT_acc, dmn128(lb + 4096u, 16u), dmn128(ab + 4096u, 8192u));
        wg_n128_ss<1, 1, 1>(dT_acc, dmn128(lb + 6144u, 16u), dmn128(ab + 6144u, 8192u));
      }
      wg_commit();
      wg_wait<0>();

      const int il0 = i0 + rlo;
      const int il1 = i0 + rhi;
      const bool l0_ok0 = m0_j && (s_mi[0][rlo] != 0u);
      const bool l0_ok1 = m0_j && (s_mi[0][rhi] != 0u);
      const bool l1_ok0 = m1_j && (s_mi[1][rlo] != 0u);
      const bool l1_ok1 = m1_j && (s_mi[1][rhi] != 0u);
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int s = q >> 2;
        const int cl = (q & 3) * 8 + 2 * t;
        const bool ok0 = (s == 0) ? l0_ok0 : l1_ok0;
        const bool ok1 = (s == 0) ? l0_ok1 : l1_ok1;
        if (ok0) red_v2_f32(dL_f32 + (static_cast<int64_t>(s) * L + il0) * kCo + cl, dl[q * 4 + 0], dl[q * 4 + 1]);
        if (ok1) red_v2_f32(dL_f32 + (static_cast<int64_t>(s) * L + il1) * kCo + cl, dl[q * 4 + 2], dl[q * 4 + 3]);
      }
    }
    __syncthreads();
  }

  // Write dT_out[s, j, 32, 128] using sT with swz64 (0-way bank conflicts!).
  if (m0_j || m1_j) {
    #pragma unroll
    for (int q = 0; q < 16; ++q) {
      const int h = q >> 3;
      const int c8 = q & 7;
      *(reinterpret_cast<uint32_t*>(&sT[h * 512 + swz64(rlo, c8)]) + t) =
          pack2(dT_acc[q * 4 + 0], dT_acc[q * 4 + 1]);
      *(reinterpret_cast<uint32_t*>(&sT[h * 512 + swz64(rhi, c8)]) + t) =
          pack2(dT_acc[q * 4 + 2], dT_acc[q * 4 + 3]);
    }
    __syncthreads();
    if (m0_j) {
      bf* dst0 = dT_out + static_cast<int64_t>(j) * (kCo * kCz);
      #pragma unroll
      for (int idx = tid; idx < kCo * 16; idx += 128) {
        const int r = idx >> 4;
        const int f8 = idx & 15;
        const uint4 v = sT[(f8 >> 3) * 512 + swz64(r, f8 & 7)];
        if (ev1_dt) st_cs_u4(dst0 + idx * 8, v);
        else *reinterpret_cast<uint4*>(dst0 + idx * 8) = v;
      }
    }
    if (m1_j) {
      bf* dst1 = dT_out + (static_cast<int64_t>(L) + j) * (kCo * kCz);
      #pragma unroll
      for (int idx = tid; idx < kCo * 16; idx += 128) {
        const int r = idx >> 4;
        const int f8 = idx & 15;
        const uint4 v = sT[(f8 >> 3) * 512 + swz64(r + 32, f8 & 7)];
        if (ev1_dt) st_cs_u4(dst1 + idx * 8, v);
        else *reinterpret_cast<uint4*>(dst1 + idx * 8) = v;
      }
    }
  }
  tc2::trunk::l2_pdl::pdl_launch_dependents_if<ENABLE_PDL>();
  if (use_tma_dzin && tid == 0) tma_wait_read<0>();
#else
  (void)tm_tflat; (void)tm_dza; (void)tm_dzb; (void)tm_dzin;
  (void)L_proj; (void)dz_in_raw; (void)opm_inv_norm; (void)seq_mask; (void)msa_mask;
  (void)dL_f32; (void)dT_out; (void)L; (void)use_inv_norm; (void)add_res; (void)add_dz;
  (void)j_grp_shift; (void)st_cs_dzin; (void)ev1_dt; (void)t_ev1;
#endif
}

// Internal C++ entrypoints (implemented in msa_opm_sm90a_tu.cu; zero TC2_EXPORTs).
bool enabled() noexcept;
cudaError_t warmup(int dev) noexcept;

Tc2Status launch_fwd_s2(
    cudaStream_t stream,
    const __nv_bfloat16* L_proj,
    const __nv_bfloat16* T_flat,
    const __nv_bfloat16* z_in,
    __nv_bfloat16* z_out,
    const float* b_out,
    const float* opm_inv_norm,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    int L, bool add_res, bool use_inv_norm,
    const float* mr_ln_z_scale,
    const float* mr_ln_z_offset,
    const __nv_bfloat16* mr_w_feat2d,
    __nv_bfloat16* mr_pb_out,
    float mr_eps) noexcept;

Tc2Status launch_bwd_dual_s2(
    cudaStream_t stream,
    const __nv_bfloat16* L_proj,
    const __nv_bfloat16* T_flat,
    const __nv_bfloat16* dz_out_a,
    const __nv_bfloat16* dz_out_b,
    __nv_bfloat16* dz_in,
    const float* opm_inv_norm,
    const uint8_t* seq_mask,
    const uint8_t* msa_mask,
    float* dL_f32,
    __nv_bfloat16* dT_out,
    int L, bool write_dz, bool has_dz2,
    bool use_inv_norm, bool add_res, bool add_dz) noexcept;

}  // namespace tc2::trunk::opm_sm90a
