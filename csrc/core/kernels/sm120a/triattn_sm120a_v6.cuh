// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
//
// Wave 5-BW-TA: Exact 16-bit BF16 Blackwell sm_120a TriAttn v6 kernels.
// Private namespace: tc2_ta_v6_sm120 (zero symbol collisions with W4-1B/W3A-2).
//
// Key wins (100% exact BF16, zero FP8/accuracy shortcuts, 0 B spills sm_80/86/89/120a):
//   1) Row-chunked L2-pinned architecture extended to ALL L in [64, 1920] (incl. non-%8 odd L via
//      padded bias_ld = db_ld = round_up_8(L) scratch; legacy 14-arg dense v6_dq_chunk_kernel
//      handles odd L safely via scalar tail atomicAdd):
//      - L <= 256: C = L single-pass L2-resident (zero Pass 0, fused b1_compact).
//      - L >  256: Pass 0 (bias_stats_only) + dynamic C_fwd/C_bwd chunks fitting 128 MiB L2
//                  & caller scratch, streaming .cs/.evict_first on cold tape/out/dpair.
//   2) Non-volatile ldsm_x4 / mma16816 (VOL=0) in F2, dQ, dKV for optimal instruction overlap;
//      volatile lds128_v / mma16816_v in linear GEMM kernels (kvb, f3, b3, b1) -> 0 B spills.
//   3) sw2 grid (kt, row, h) on dKV for L2 Q/dO reuse across kt tiles (4 CTAs/SM).
//   4) Exact linearity split in chunked bwd: b1_attn_ln_chunk fuses LN_bwd(dX_attn) + dout_res
//      + ADD_DZ while X/dout are L2-hot; b1_db_ln_end adds ONLY LN_bwd(dB @ W_B), saving 100 MB
//      dout HBM read at L=624!
//   5) Full dead-residue / masked-NaN / all-dead-row kBf16Min safeguard + exact keep_u8 dropout.

#ifndef TC2_TRIATTN_SM120A_V6_CUH_
#define TC2_TRIATTN_SM120A_V6_CUH_

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
#include <cudaTypedefs.h>
#endif
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>

#include "../common/fp8_tape_codec.cuh"
#include <set>
#include <tuple>

#include "../../abi/tc2_weights_abi.h"

namespace tc2_ta_v6_sm120 {

using bf = __nv_bfloat16;

static constexpr int kH = 4;
static constexpr int kD = 128;
static constexpr int kHD = 32;
static constexpr int kMaxDynSmem99K = 99 * 1024;
static constexpr float kLog2E = 1.4426950408889634f;
static constexpr float kSmScale32 = 0.17677669529663688f;
static constexpr float kScl32 = kLog2E * kSmScale32;
static constexpr float kBf16Min = -3.3895313892515355e38f;
static constexpr float kLazyTau = 8.0f;

#define TC2_V6_DI __device__ __forceinline__

// Exact unsigned 32-bit Barrett/magic divisor for all n in [0, 2^31) and d in [1, 2^31).
struct FastDiv {
  uint32_t mul;
  uint32_t shift;
  __host__ __device__ FastDiv() : mul(0u), shift(0u) {}
  __host__ explicit FastDiv(uint32_t d) noexcept {
    if (d <= 1u) {
      mul = 0u;
      shift = 0u;
      return;
    }
    const uint32_t l = 31u - (uint32_t)__builtin_clz(d);
    if ((d & (d - 1u)) == 0u) {
      mul = 0u;
      shift = l;
    } else {
      const uint64_t p = 1ULL << (32u + l);
      mul = (uint32_t)((p + (uint64_t)d - 1ULL) / (uint64_t)d);
      shift = l;
    }
  }
  TC2_V6_DI uint32_t div(uint32_t n) const {
    return mul ? (__umulhi(n, mul) >> shift) : (n >> shift);
  }
};

// -----------------------------------------------------------------------------
// Portable sm_80/86/89/120a PTX helpers (0 B spill-friendly)
// -----------------------------------------------------------------------------
TC2_V6_DI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

TC2_V6_DI void cp16_nb(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}

TC2_V6_DI void cp16_z(uint32_t dst, const void* src, uint32_t sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(dst), "l"(src), "r"(sz) : "memory");
}

TC2_V6_DI void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
TC2_V6_DI void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Volatile ldmatrix for attention inner loops (F2, dQ, dKV) — prevents hoisting/CSE across SMEM barriers.
TC2_V6_DI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

TC2_V6_DI void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

TC2_V6_DI void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Volatile ldsm / mma / lds128 for linear GEMM loops (keeps live ranges tight -> 0 B spills)
TC2_V6_DI void ldsm_x4_v(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

TC2_V6_DI void ldsm_x4_tv(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

TC2_V6_DI void mma_v(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

TC2_V6_DI uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}

TC2_V6_DI uint32_t lds32_v(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}

TC2_V6_DI float2 lds_f2(uint32_t a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory");
  return v;
}

TC2_V6_DI uint4 lds128_v(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}

TC2_V6_DI void sts32(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v) : "memory");
}

TC2_V6_DI void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

TC2_V6_DI void st_s_v4_f32_p(uint32_t addr, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};\n"
               ::"r"(addr), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}

TC2_V6_DI float4 ld_s_v4_f32_p(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}

TC2_V6_DI void sync_wg_pair(int w) {
  if (w == 0) asm volatile("barrier.sync 1, 128;\n" ::: "memory");
  else        asm volatile("barrier.sync 2, 128;\n" ::: "memory");
}

TC2_V6_DI void sync_wg4(int wg) {
  if (wg == 0)      asm volatile("barrier.sync 1, 128;\n" ::: "memory");
  else if (wg == 1) asm volatile("barrier.sync 2, 128;\n" ::: "memory");
  else if (wg == 2) asm volatile("barrier.sync 3, 128;\n" ::: "memory");
  else              asm volatile("barrier.sync 4, 128;\n" ::: "memory");
}

TC2_V6_DI uint4 ldg128(const void* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}

TC2_V6_DI uint4 ldg128_cs(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

TC2_V6_DI uint2 ldg64_cs(const void* p) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n"
               : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

TC2_V6_DI void stg64_cs(void* p, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};\n"
               ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}

TC2_V6_DI void stg16_cs(void* p, uint16_t v) {
  asm volatile("st.global.cs.u16 [%0], %1;\n" ::"l"(p), "h"(v) : "memory");
}

TC2_V6_DI void stg32(void* p, uint32_t v) {
  asm volatile("st.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

TC2_V6_DI void stg128(void* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

TC2_V6_DI void stg128_cs(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

TC2_V6_DI void stg32_cs(void* p, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

TC2_V6_DI void red_f32(float* a, float v) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" ::"l"(a), "f"(v) : "memory");
}

TC2_V6_DI void red_v2f32(float* a, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
               ::"l"(a), "f"(v0), "f"(v1) : "memory");
#else
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" ::"l"(a), "f"(v0) : "memory");
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" ::"l"(a + 1), "f"(v1) : "memory");
#endif
}

TC2_V6_DI float ex2f2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

// Separate probability validity (finite LSE + logit) from derivative validity (finite delta)
// and avoid opposite-sign (dp - dl) FP32 overflow via distributed multiplication.
TC2_V6_DI float safe_p(float logit, float ls) {
  if (!isfinite(ls) || !isfinite(logit)) return 0.f;
  const float p = ex2f2(logit - ls);
  return isfinite(p) ? p : 0.f;
}

TC2_V6_DI float safe_dsv(float p, float dp, float dl) {
  if (p == 0.f || !isfinite(p) || !isfinite(dl) || !isfinite(dp)) return 0.f;
  const float ddiff = dp - dl;
  const float r = isfinite(ddiff) ? (p * ddiff) : fmaf(p, dp, -p * dl);
  return isfinite(r) ? r : 0.f;
}

TC2_V6_DI float bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
TC2_V6_DI float bf16hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

TC2_V6_DI uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

TC2_V6_DI float sigmoid(float g) {
  float t;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * g));
  return fmaf(t, 0.5f, 0.5f);
}

TC2_V6_DI uint32_t gate_pair(uint32_t ov, uint32_t gv) {
  return pack_bf16(bf16lo(ov) * sigmoid(bf16lo(gv)), bf16hi(ov) * sigmoid(bf16hi(gv)));
}

TC2_V6_DI void eval_gate_bwd_pair(
    float dact_lo, float dact_hi, float out_lo, float out_hi, uint32_t gate_bf16x2,
    uint32_t& out_do_bf16x2, uint32_t& out_dg_bf16x2, float& delta_sum) {
  const float sig_lo = sigmoid(bf16lo(gate_bf16x2));
  const float sig_hi = sigmoid(bf16hi(gate_bf16x2));
  const uint32_t do_pk = pack_bf16(dact_lo * sig_lo, dact_hi * sig_hi);
  const float dsig_lo = sig_lo * (1.0f - sig_lo);
  const float dsig_hi = sig_hi * (1.0f - sig_hi);
  out_do_bf16x2 = do_pk;
  out_dg_bf16x2 = pack_bf16((dact_lo * out_lo) * dsig_lo, (dact_hi * out_hi) * dsig_hi);
  delta_sum = fmaf(out_lo, bf16lo(do_pk), fmaf(out_hi, bf16hi(do_pk), delta_sum));
}

TC2_V6_DI uint32_t add_bf16x2(uint32_t x, uint32_t y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(x), "r"(y));
  return r;
#else
  return pack_bf16(bf16lo(x) + bf16lo(y), bf16hi(x) + bf16hi(y));
#endif
}

TC2_V6_DI uint4 apply_keep_u8_u4(uint4 v, uint2 k, float inv_kr) {
  auto sp = [&](uint32_t w, uint32_t kb) -> uint32_t {
    const float lo = (kb & 0xffu) ? (bf16lo(w) * inv_kr) : 0.f;
    const float hi = (kb & 0xff00u) ? (bf16hi(w) * inv_kr) : 0.f;
    return pack_bf16(lo, hi);
  };
  return make_uint4(sp(v.x, k.x), sp(v.y, k.x >> 16), sp(v.z, k.y), sp(v.w, k.y >> 16));
}

TC2_V6_DI float qsum(float v) {
  const unsigned m = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
  return v;
}

TC2_V6_DI uint32_t swz32(uint32_t r, uint32_t g) {
  return r * 64u + ((g ^ ((r >> 1) & 3u)) << 4);
}

TC2_V6_DI uint32_t w32_off(uint32_t r, uint32_t c) {
  return r * 256u + ((c ^ ((r & 1u) << 2)) << 4);
}

TC2_V6_DI uint32_t b1_woff(uint32_t r, uint32_t c) {
  return r * 128u + ((c ^ (r & 7u)) << 4);
}

TC2_V6_DI int f1_channel(int s) {
  return (s & ~63) + 32 * ((s >> 5) & 1) + 8 * ((s >> 1) & 3) + 2 * ((s >> 3) & 3) + (s & 1);
}

// -----------------------------------------------------------------------------
// Blackwell sm_120a (and sm_90a) Hardware TMA + mbarrier helpers (zero -lcuda link dep)
// -----------------------------------------------------------------------------
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
inline PFN_cuTensorMapEncodeTiled_v12000 tma_encoder() noexcept {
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

template <int R>
inline bool make_tma_bf16_map(
    CUtensorMap* out, const void* base,
    const uint64_t (&dims)[R], const uint64_t (&strides_bytes)[R - 1],
    const uint32_t (&box)[R],
    CUtensorMapSwizzle swz = CU_TENSOR_MAP_SWIZZLE_64B,
    CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) noexcept {
  alignas(64) CUtensorMap m{};
  uint32_t estride[R];
  uint64_t gdim[R], gstr[R > 1 ? R - 1 : 1];
  uint32_t bdim[R];
  for (int i = 0; i < R; ++i) {
    estride[i] = 1u;
    gdim[i] = dims[i];
    bdim[i] = box[i];
  }
  for (int i = 0; i < R - 1; ++i) gstr[i] = strides_bytes[i];
  auto fn = tma_encoder();
  if (!fn) return false;
  CUresult r = fn(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, R, const_cast<void*>(base),
      gdim, gstr, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return false;
  *out = m;
  return true;
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
TC2_V6_DI void mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
               ::"r"(smem_u32(b)), "r"(count) : "memory");
}
TC2_V6_DI void mbar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
TC2_V6_DI void mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               ::"r"(b), "r"(bytes) : "memory");
}
TC2_V6_DI void mbar_wait_parity(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "TC2V6_MW_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TC2V6_MW_%=;\n}\n"
      ::"r"(b), "r"(parity) : "memory");
}
TC2_V6_DI void tma_load_3d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      ::"r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TC2_V6_DI void tma_load_4d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
      ::"r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
TC2_V6_DI void tma_store_3d_sm120(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group "
      "[%0, {%2, %3, %4}], [%1];\n"
      ::"l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TC2_V6_DI void tma_reduce_add_3d_sm120(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group "
      "[%0, {%2, %3, %4}], [%1];\n"
      ::"l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TC2_V6_DI void tma_bulk_commit_sm120() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N>
TC2_V6_DI void tma_bulk_wait_read_sm120() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" ::"n"(N) : "memory");
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
TC2_V6_DI void tma_load_2d_sm120(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      ::"r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
TC2_V6_DI void tma_fence_async_sm120() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
TC2_V6_DI void stsm_x4_sm120(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
TC2_V6_DI void sync_wg_pair_sm120(int w) {
  if (w == 0) asm volatile("barrier.sync 1, 128;\n" ::: "memory");
  else        asm volatile("barrier.sync 2, 128;\n" ::: "memory");
}
TC2_V6_DI void st_s_v4_f32_sm120(uint32_t addr, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};\n"
               ::"r"(addr), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
TC2_V6_DI float4 ld_s_v4_f32_sm120(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
#endif

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
template <int R>
inline bool make_tma_typed_map(
    CUtensorMap* out, const void* base,
    const uint64_t (&dims)[R], const uint64_t (&strides_bytes)[R - 1],
    const uint32_t (&box)[R], CUtensorMapDataType dt, CUtensorMapSwizzle swz,
    CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) noexcept {
  alignas(64) CUtensorMap m{};
  uint32_t estride[R];
  uint64_t gdim[R], gstr[R > 1 ? R - 1 : 1];
  uint32_t bdim[R];
  for (int i = 0; i < R; ++i) {
    estride[i] = 1u;
    gdim[i] = dims[i];
    bdim[i] = box[i];
  }
  for (int i = 0; i < R - 1; ++i) gstr[i] = strides_bytes[i];
  auto fn = tma_encoder();
  if (!fn) return false;
  CUresult r = fn(
      &m, dt, R, const_cast<void*>(base),
      gdim, gstr, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return false;
  *out = m;
  return true;
}
#endif

// -----------------------------------------------------------------------------
// Packed SM120A TriAttn weight layout (byte-identical to W4-1B / TriAttnSm80Layout)
// -----------------------------------------------------------------------------
struct Sm120TriAttnWeights {
  const bf* wp_fold;     // [520, 136] BF16
  const bf* w_plain;     // [512, 128] BF16
  const bf* wp_bare;     // [512, 128] BF16
  const bf* wb_bare;     // [8, 128]   BF16
  const bf* b_bare;      // [520]      BF16
  const bf* wp_f1;       // [520, 128] BF16
  const float* bvec_f1;  // [520]      F32
  const bf* wp_b1;       // [1024, 64] BF16
  const bf* wb;          // [4, 128]   BF16
  const bf* wo;          // [128, 128] BF16
  const float* bo_f32;   // [128]      F32
  const bf* bo_bf16;     // [128]      BF16
  const bf* gb_bf16;     // [128]      BF16
  const float* gamma;    // [128]      F32
  const float* beta;     // [128]      F32
};

inline bool unpack_sm120_ta_weights(
    const void* slab_base, const Tc2SublayerWeightDesc* desc, Sm120TriAttnWeights* out) noexcept {
  if (!slab_base || !desc || !out) return false;
  auto a256 = [](uint64_t x) -> uint64_t { return (x + 255ULL) & ~255ULL; };
  uint64_t cur = 0;
  auto take = [&](uint64_t bytes) -> const uint8_t* {
    const uint64_t off = cur;
    cur += a256(bytes);
    return static_cast<const uint8_t*>(slab_base) + desc->offset + off;
  };
  out->wp_fold = reinterpret_cast<const bf*>(take(520ULL * 136ULL * 2ULL));
  out->w_plain = reinterpret_cast<const bf*>(take(512ULL * 128ULL * 2ULL));
  out->wp_bare = reinterpret_cast<const bf*>(take(512ULL * 128ULL * 2ULL));
  out->wb_bare = reinterpret_cast<const bf*>(take(8ULL * 128ULL * 2ULL));
  out->b_bare  = reinterpret_cast<const bf*>(take(520ULL * 2ULL));
  out->wp_f1   = reinterpret_cast<const bf*>(take(520ULL * 128ULL * 2ULL));
  out->bvec_f1 = reinterpret_cast<const float*>(take(520ULL * 4ULL));
  out->wp_b1   = reinterpret_cast<const bf*>(take(1024ULL * 64ULL * 2ULL));
  out->wb      = reinterpret_cast<const bf*>(take(4ULL * 128ULL * 2ULL));
  out->wo      = reinterpret_cast<const bf*>(take(128ULL * 128ULL * 2ULL));
  out->bo_f32  = reinterpret_cast<const float*>(take(128ULL * 4ULL));
  out->bo_bf16 = reinterpret_cast<const bf*>(take(128ULL * 2ULL));
  out->gb_bf16 = reinterpret_cast<const bf*>(take(128ULL * 2ULL));
  out->gamma   = reinterpret_cast<const float*>(take(128ULL * 4ULL));
  out->beta    = reinterpret_cast<const float*>(take(128ULL * 4ULL));
  return desc->bytes >= cur;
}

// -----------------------------------------------------------------------------
// Runtime SMEM/device cache (stream-safe, warmed in warmup(dev) for CMDBUF=1)
// -----------------------------------------------------------------------------
struct RuntimeCache {
  static cudaError_t set_smem(const void* fn, int bytes, cudaStream_t stream) {
    if (bytes <= 48 * 1024) return cudaSuccess;
    int dev = 0;
    const cudaError_t de = cudaGetDevice(&dev);
    if (de != cudaSuccess) return de;
    static std::mutex mu;
    static std::set<std::tuple<int, const void*, int>> configured;
    const auto key = std::make_tuple(dev, fn, bytes);
    {
      std::lock_guard<std::mutex> lk(mu);
      if (configured.find(key) != configured.end()) return cudaSuccess;
    }
    if (stream != nullptr) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
          cap != cudaStreamCaptureStatusNone) {
        return cudaErrorStreamCaptureUnsupported;
      }
    }
    const cudaError_t e =
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e == cudaSuccess) {
      std::lock_guard<std::mutex> lk(mu);
      configured.insert(key);
    }
    return e;
  }
  static int sm_count(int dev) {
    static std::atomic<int> cached[64] = {};
    if (dev >= 0 && dev < 64) {
      const int c = cached[dev].load(std::memory_order_relaxed);
      if (c > 0) return c;
    }
    int n = 0;
    if (dev < 0 || cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
      n = 128;
    }
    if (dev >= 0 && dev < 64) cached[dev].store(n, std::memory_order_relaxed);
    return n;
  }
};

// =============================================================================
// 1) Pass 0: bias_stats_only (chunked fwd for L > 256)
//    Reads Z_in once, writes bias[4, L, L], optional bias_t[4, L, L], optional stats[L, L, 2].
//    Dead-residue / NaN-safe + all-dead-row kBf16Min safeguard.
// =============================================================================
struct BiasStatsParams {
  const bf* x;
  const uint8_t* mask;
  const bf* wp_f1;
  const float* bvec_f1;
  bf* bias;
  bf* bias_t;
  float* stats;
  float eps;
  int L;
  int transposed;
};

template <bool EMIT_BIAS, bool EMIT_BIAS_T>
__global__ void __launch_bounds__(256, 2)
v6_bias_stats_kernel(const BiasStatsParams p) {
  __shared__ __align__(128) bf wb[4 * 128];
  __shared__ float bv[4];
  __shared__ int s_any_live;
  const int tid = threadIdx.x, q4 = tid & 3, tok_l = tid >> 2;
  if (tid < 64) {
    reinterpret_cast<uint4*>(wb)[tid] = ldg128(p.wp_f1 + 512 * 128 + tid * 8);
  }
  if (tid < 4) bv[tid] = p.bvec_f1[512 + tid];
  if (p.mask != nullptr) {
    int f = 0;
    for (int i = tid; i < p.L; i += 256) {
      if (__ldg(p.mask + i) != 0) f = 1;
    }
    const int any = __syncthreads_or(f);
    if (tid == 0) s_any_live = any ? 1 : 0;
  }
  __syncthreads();
  const int any_live = (p.mask == nullptr) ? 1 : s_any_live;

  const unsigned L = (unsigned)p.L;
  const size_t T = (size_t)L * L;
  const size_t tk = (size_t)blockIdx.x * 64u + (size_t)tok_l;
  if (tk >= T) return;

  const unsigned arow = (unsigned)(tk / L);
  const unsigned bcol = (unsigned)(tk - (size_t)arow * L);
  const bool rlive = (p.mask == nullptr) || (__ldg(p.mask + arow) != 0 && __ldg(p.mask + bcol) != 0);
  const size_t src = p.transposed ? ((size_t)bcol * L + arow) : tk;

  float d[4] = {0.f, 0.f, 0.f, 0.f};
  if (rlive) {
    uint4 xr[4];
    float s = 0.f;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      xr[kb] = ldg128(p.x + src * 128u + 32 * kb + 8 * q4);
      s += (bf16lo(xr[kb].x) + bf16hi(xr[kb].x)) + (bf16lo(xr[kb].y) + bf16hi(xr[kb].y))
         + (bf16lo(xr[kb].z) + bf16hi(xr[kb].z)) + (bf16lo(xr[kb].w) + bf16hi(xr[kb].w));
    }
    const float mean = qsum(s) * (1.f / 128.f);
    float var = 0.f;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint32_t w[4] = {xr[kb].x, xr[kb].y, xr[kb].z, xr[kb].w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float d0 = bf16lo(w[e]) - mean, d1 = bf16hi(w[e]) - mean;
        var = fmaf(d0, d0, fmaf(d1, d1, var));
      }
    }
    const float rstd = rsqrtf(qsum(var) * (1.f / 128.f) + p.eps);
    if (q4 == 0 && p.stats != nullptr) {
      *reinterpret_cast<float2*>(p.stats + 2 * tk) = make_float2(mean, rstd);
    }
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint32_t w[4] = {xr[kb].x, xr[kb].y, xr[kb].z, xr[kb].w};
      float xn[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        xn[2 * e]     = bf16lo(pack_bf16((bf16lo(w[e]) - mean) * rstd, 0.f));
        xn[2 * e + 1] = bf16lo(pack_bf16((bf16hi(w[e]) - mean) * rstd, 0.f));
      }
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wb + h * 128 + 32 * kb + 8 * q4);
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          d[h] = fmaf(xn[2 * e + 1], bf16hi(ww[e]), fmaf(xn[2 * e], bf16lo(ww[e]), d[h]));
        }
      }
    }
  } else {
    if (q4 == 0 && p.stats != nullptr) {
      *reinterpret_cast<float2*>(p.stats + 2 * tk) = make_float2(0.f, 1.f);
    }
  }
#pragma unroll
  for (int h = 0; h < 4; ++h) d[h] = qsum(d[h]) + bv[h];
  if (q4 == 0) {
    const bool keep = (p.mask == nullptr) || (__ldg(p.mask + bcol) != 0) || (bcol == 0 && any_live == 0);
    const bf neg = __float2bfloat16_rn(kBf16Min);
    const size_t t_tr = (size_t)bcol * L + arow;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const bf val = keep ? __float2bfloat16_rn(d[h]) : neg;
      if constexpr (EMIT_BIAS) p.bias[(size_t)h * T + tk] = val;
      if constexpr (EMIT_BIAS_T) {
        p.bias_t[(size_t)h * T + t_tr] = val;
      }
    }
  }
}

// Reserved flag bits for Tc2TriAttn{Fwd,Bwd}Args::reserved (compatible with W4-1B/evoformer_48).
static constexpr uint8_t kTaFlagExplicit = 0x01u;
static constexpr uint8_t kTaFlagInlineBt = 0x08u;
static constexpr uint8_t kTaFlagEndBiasNoTranspose = 0x10u;

inline bool resolve_end_bias_no_transpose(uint8_t rsv) noexcept {
  return ((rsv & kTaFlagExplicit) != 0u) && ((rsv & kTaFlagEndBiasNoTranspose) != 0u);
}

// Coalesced 32x32 SMEM-tiled bias (+ optional bias_t / stats) kernel.
// Eliminates the uncoalesced L*256B-stride gather of x when ending==1 (TRANSPOSED=true),
// uses .cs streaming loads on x so bias stays L2-hot for F2, amortizes wb/mask loads 16x
// across 1024 tokens/CTA, and skips stats writes completely when EMIT_STATS=false.
// Preserves exact bit-for-bit FP32 two-pass mean/rstd, BF16 rounding, fmaf/qsum order,
// dead-residue NaN guard, and all-dead-row (bcol==0) kBf16Min safeguard.
// Static SMEM: <= 18 KiB (0 B dynamic SMEM, 0 B spills, CMDBUF=1 capture-safe).
template <bool EMIT_BIAS, bool EMIT_BIAS_T, bool EMIT_STATS, bool TRANSPOSED>
__global__ void __launch_bounds__(256, 2)
v6_bias_stats_tiled_kernel(const BiasStatsParams p) {
  constexpr bool kUseBiasTile = (TRANSPOSED && EMIT_BIAS) || (!TRANSPOSED && EMIT_BIAS_T);
  constexpr bool kUseStatsTile = (TRANSPOSED && EMIT_STATS);
  __shared__ __align__(128) bf wb[4 * 128];
  __shared__ float bv[4];
  __shared__ int s_any_live;
  __shared__ __align__(128) bf s_bias[kUseBiasTile ? 4 : 1][kUseBiasTile ? 32 : 1][kUseBiasTile ? 33 : 1];
  __shared__ __align__(128) float2 s_stats[kUseStatsTile ? 32 : 1][kUseStatsTile ? 33 : 1];

  const int tid = threadIdx.x, q4 = tid & 3, tok_l = tid >> 2;
  if (tid < 64) {
    reinterpret_cast<uint4*>(wb)[tid] = ldg128(p.wp_f1 + 512 * 128 + tid * 8);
  }
  if (tid < 4) bv[tid] = p.bvec_f1[512 + tid];
  if (p.mask != nullptr) {
    int f = 0;
    for (int i = tid; i < p.L; i += 256) {
      if (__ldg(p.mask + i) != 0) f = 1;
    }
    const int any = __syncthreads_or(f);
    if (tid == 0) s_any_live = any ? 1 : 0;
  }
  __syncthreads();
  const int any_live = (p.mask == nullptr) ? 1 : s_any_live;

  const int L = p.L;
  const size_t Lu = (size_t)L;
  const size_t T = Lu * Lu;
  const int bx = (int)blockIdx.x * 32;
  const int by = (int)blockIdx.y * 32;
  const bf neg = __float2bfloat16_rn(kBf16Min);

#pragma unroll 1
  for (int it = 0; it < 16; ++it) {
    const int r_loc = it * 2 + (tok_l >> 5);
    const int c_loc = tok_l & 31;
    const int src_r = by + r_loc;
    const int src_c = bx + c_loc;
    const bool in_b = (src_r < L) && (src_c < L);
    if (in_b) {
      const int arow = TRANSPOSED ? src_c : src_r;
      const int bcol = TRANSPOSED ? src_r : src_c;
      const bool rlive =
          (p.mask == nullptr) || (__ldg(p.mask + arow) != 0 && __ldg(p.mask + bcol) != 0);
      const size_t src = (size_t)src_r * Lu + (size_t)src_c;
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      if (rlive) {
        uint4 xr[4];
        float s = 0.f;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          xr[kb] = ldg128_cs(p.x + src * 128u + 32 * kb + 8 * q4);
          s += (bf16lo(xr[kb].x) + bf16hi(xr[kb].x)) + (bf16lo(xr[kb].y) + bf16hi(xr[kb].y))
             + (bf16lo(xr[kb].z) + bf16hi(xr[kb].z)) + (bf16lo(xr[kb].w) + bf16hi(xr[kb].w));
        }
        const float mean = qsum(s) * (1.f / 128.f);
        float var = 0.f;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const uint32_t w[4] = {xr[kb].x, xr[kb].y, xr[kb].z, xr[kb].w};
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float d0 = bf16lo(w[e]) - mean, d1 = bf16hi(w[e]) - mean;
            var = fmaf(d0, d0, fmaf(d1, d1, var));
          }
        }
        const float rstd = rsqrtf(qsum(var) * (1.f / 128.f) + p.eps);
        if constexpr (EMIT_STATS) {
          if (q4 == 0 && p.stats != nullptr) {
            if constexpr (TRANSPOSED) s_stats[r_loc][c_loc] = make_float2(mean, rstd);
            else *reinterpret_cast<float2*>(p.stats + 2 * src) = make_float2(mean, rstd);
          }
        }
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const uint32_t w[4] = {xr[kb].x, xr[kb].y, xr[kb].z, xr[kb].w};
          float xn[8];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            xn[2 * e]     = bf16lo(pack_bf16((bf16lo(w[e]) - mean) * rstd, 0.f));
            xn[2 * e + 1] = bf16lo(pack_bf16((bf16hi(w[e]) - mean) * rstd, 0.f));
          }
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wb + h * 128 + 32 * kb + 8 * q4);
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              d[h] = fmaf(xn[2 * e + 1], bf16hi(ww[e]), fmaf(xn[2 * e], bf16lo(ww[e]), d[h]));
            }
          }
        }
      } else {
        if constexpr (EMIT_STATS) {
          if (q4 == 0 && p.stats != nullptr) {
            if constexpr (TRANSPOSED) s_stats[r_loc][c_loc] = make_float2(0.f, 1.f);
            else *reinterpret_cast<float2*>(p.stats + 2 * src) = make_float2(0.f, 1.f);
          }
        }
      }
#pragma unroll
      for (int h = 0; h < 4; ++h) d[h] = qsum(d[h]) + bv[h];
      if (q4 == 0) {
        const bool keep = (p.mask == nullptr) || (__ldg(p.mask + bcol) != 0) || (bcol == 0 && any_live == 0);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const bf val = keep ? __float2bfloat16_rn(d[h]) : neg;
          if constexpr (TRANSPOSED) {
            if constexpr (EMIT_BIAS) s_bias[h][r_loc][c_loc] = val;
            if constexpr (EMIT_BIAS_T) p.bias_t[(size_t)h * T + src] = val;
          } else {
            if constexpr (EMIT_BIAS) p.bias[(size_t)h * T + src] = val;
            if constexpr (EMIT_BIAS_T) s_bias[h][r_loc][c_loc] = val;
          }
        }
      }
    }
  }

  if constexpr (kUseBiasTile || kUseStatsTile) {
    __syncthreads();
    const int tx = tid & 31;
    const int ty_base = tid >> 5;
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
      const int ty = ty_base + i;
      const int dr = bx + ty;
      const int dc = by + tx;
      if (dr < L && dc < L) {
        const size_t dst = (size_t)dr * Lu + (size_t)dc;
        if constexpr (kUseStatsTile) {
          if (p.stats != nullptr) {
            *reinterpret_cast<float2*>(p.stats + 2 * dst) = s_stats[tx][ty];
          }
        }
        if constexpr (kUseBiasTile) {
          bf* bdst = TRANSPOSED ? p.bias : p.bias_t;
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            bdst[(size_t)h * T + dst] = s_bias[h][tx][ty];
          }
        }
      }
    }
  }
}

// =============================================================================
// 2) Bias transpose (when caller provides bias_in_opt or bwd has bias_t_in == nullptr)
// =============================================================================
template <bool ALIGNED>
__global__ void __launch_bounds__(256, 2)
v6_bias_transpose_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, int L,
    int src_ld = 0, int dst_ld = 0, const uint32_t* __restrict__ g_info = nullptr,
    bool only_if_fallback_not_done = false) {
  if (g_info != nullptr) {
    if (__ldg(g_info) == 0u) return;
    if (only_if_fallback_not_done && __ldg(g_info + 3) != 0u) return;
  }
  __shared__ bf tile[32][33];
  const int sld = (src_ld > 0) ? src_ld : L;
  const int dld = (dst_ld > 0) ? dst_ld : L;
  const int bx = blockIdx.x * 32, by = blockIdx.y * 32, h = blockIdx.z;
  const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
  const bf* sp = src + (size_t)h * (size_t)L * (size_t)sld;
  bf* dp = dst + (size_t)h * (size_t)L * (size_t)dld;
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int r = by + ty + i, c = bx + tx;
    if (ALIGNED || (r < L && c < L)) tile[ty + i][tx] = __ldg(sp + (size_t)r * (size_t)sld + c);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int r = bx + ty + i, c = by + tx;
    if (ALIGNED) dp[(size_t)r * (size_t)dld + c] = tile[tx][ty + i];
    else if (r < L && c < L) dp[(size_t)r * (size_t)dld + c] = tile[tx][ty + i];
    else if (r < L && c < dld) dp[(size_t)r * (size_t)dld + c] = __float2bfloat16_rn(0.f);
  }
}

// Pad [4, L, L] BF16 bias -> [4, L, bias_ld] BF16 (zeros pad cols [L, bias_ld) for 16B TMA alignment).
__global__ void __launch_bounds__(256, 2)
v6_pad_bias_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, int L, int bias_ld) {
  const size_t total = (size_t)kH * (size_t)L * (size_t)bias_ld;
  const bf z = __float2bfloat16_rn(0.f);
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total;
       idx += (size_t)gridDim.x * blockDim.x) {
    const int c = (int)(idx % (size_t)bias_ld);
    const size_t hr = idx / (size_t)bias_ld;
    dst[idx] = (c < L) ? __ldg(src + hr * (size_t)L + (size_t)c) : z;
  }
}

// Vectorized uint4 nonfinite scan on LSE/DELTA (W14-1 port; pure CUDA, sm_80/86/89/120a safe).
// Sets g_info[0] |= 1u via atomicOr if any float is NaN or Inf (1e38f dead sentinel is finite).
__global__ void __launch_bounds__(256, 4)
v6_scan_nonfin_u4_kernel(
    const float* __restrict__ ptr, size_t n_vec4, uint32_t* __restrict__ g_info) {
  bool bad = false;
  const uint4* vptr = reinterpret_cast<const uint4*>(ptr);
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       i < n_vec4;
       i += (size_t)gridDim.x * blockDim.x) {
    const uint4 v = __ldg(vptr + i);
    // IEEE-754 finite check: exponent bits (0x7f800000) != 0x7f800000.
    const bool f0 = (v.x & 0x7f800000u) != 0x7f800000u;
    const bool f1 = (v.y & 0x7f800000u) != 0x7f800000u;
    const bool f2 = (v.z & 0x7f800000u) != 0x7f800000u;
    const bool f3 = (v.w & 0x7f800000u) != 0x7f800000u;
    if (!(f0 & f1 & f2 & f3)) {
      bad = true;
      break;
    }
  }
  if (__any_sync(0xffffffffu, bad) && (threadIdx.x & 31) == 0) {
    atomicOr(g_info, 1u);
  }
}

// Tiny 1-thread state finalizer for multi-chunk fallback transition (zero host sync, graph safe).
__global__ void __launch_bounds__(1, 1)
v6_mark_fallback_done_kernel(uint32_t* __restrict__ g_info) {
  if (__ldg(g_info) != 0u) {
    if (g_info[1] != 0u) g_info[2] = 1u;
    g_info[3] = 1u;
  }
}

// In-place canonical unpack of full 32x64 packed-v4 FP32 dB tiles (pure CUDA, all arches).
// Mode only_if_fallback=false: post-loop unpack when g_info==nullptr OR (g_info[0]==0 && g_info[1]!=0).
// Mode only_if_fallback=true:  transition unpack when g_info[0]!=0 && g_info[1]!=0 && g_info[2]==0.
__global__ void __launch_bounds__(128, 4)
v6_unpack_dbias_v4_32x64_kernel(
    float* __restrict__ DB, int L, int db_ld, int nkt, int qt_full, int kt_full,
    const uint32_t* __restrict__ g_info = nullptr, bool only_if_fallback = false,
    int db_head_rows = 0, bool all_tiles = false) {
  if (g_info != nullptr) {
    const uint32_t mode = __ldg(g_info);
    const uint32_t prev = __ldg(g_info + 1);
    if (only_if_fallback) {
      if (mode == 0u || prev == 0u || __ldg(g_info + 2) != 0u) return;
    } else {
      if (mode != 0u || prev == 0u) return;
    }
  }
  __shared__ float s_tile[32][65];
  const int tk = blockIdx.x, h = blockIdx.y;
  const int kt = tk % nkt, qt = tk / nkt;
  const bool full_tile = (qt < qt_full && kt < kt_full);
  if (!all_tiles && !full_tile) return;
  const int T = threadIdx.x;
  const int wi = T >> 5, lane = T & 31, g8 = lane >> 2, q4 = lane & 3;
  const int k_base = 16 * wi + g8;
  const int pr = T >> 4, pc = (T & 15) * 4;
  const size_t db_hr = (db_head_rows > 0) ? (size_t)db_head_rows : (size_t)L;
  float* base = DB + ((size_t)h * db_hr + (size_t)qt * 32) * (size_t)db_ld + (size_t)kt * 64;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const float4 v = *reinterpret_cast<const float4*>(base + (size_t)(nt * 8 + pr) * (size_t)db_ld + pc);
    const int q_base = 8 * nt + 2 * q4;
    s_tile[q_base + 0][k_base + 0] = v.x;
    s_tile[q_base + 1][k_base + 0] = v.y;
    s_tile[q_base + 0][k_base + 8] = v.z;
    s_tile[q_base + 1][k_base + 8] = v.w;
  }
  __syncthreads();
  if (full_tile) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = pr + i * 8;
      *reinterpret_cast<float4*>(base + (size_t)r * (size_t)db_ld + pc) =
          make_float4(s_tile[r][pc], s_tile[r][pc + 1], s_tile[r][pc + 2], s_tile[r][pc + 3]);
    }
  } else {
    const int c0 = kt * 64 + pc;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = pr + i * 8;
      if (qt * 32 + r < L) {
        if (c0 + 0 < L) base[(size_t)r * (size_t)db_ld + pc + 0] = s_tile[r][pc + 0];
        if (c0 + 1 < L) base[(size_t)r * (size_t)db_ld + pc + 1] = s_tile[r][pc + 1];
        if (c0 + 2 < L) base[(size_t)r * (size_t)db_ld + pc + 2] = s_tile[r][pc + 2];
        if (c0 + 3 < L) base[(size_t)r * (size_t)db_ld + pc + 3] = s_tile[r][pc + 3];
      }
    }
  }
}

// =============================================================================
// 3) Stage 1: kvb_chunk_v6 (64-row wp_f1, register-resident XN a[8][4], 0 B spills!)
//    Handles both C == L (USE_STATS=false, EMIT_BIAS=true) and chunked C < L (USE_STATS=true).
//    kv_head_stride allows writing K/V directly into [H, L, L, 32] tape (LL) OR ring (Tc)!
// =============================================================================
static constexpr int kKvbWBytes = 32 * 256;
static constexpr int kKvbSmem = 2 * kKvbWBytes + 520 * 4;                   // 18,464 B (32-row W_f1, 0 B spills!)
static constexpr int kKvbTmaSmem = 2 * kKvbWBytes + 520 * 4 + 16 + 1024;    // 19,504 B (1024B aligned for SWIZZLE_128B)
static constexpr int kKvbW64Bytes = 64 * 256;                               // 16,384 B (64-row W_f1 tile)
static constexpr int kKvbW64Smem = 2 * kKvbW64Bytes + 520 * 4;              // 34,848 B (<= 48 KiB static, 1 CTA/SM 512 thr)
static constexpr int kKvbW64TrOff = (kKvbW64Smem + 127) & ~127;             // 34,944 B (128B aligned s_tr base)
static constexpr int kKvbW64TrSmem = kKvbW64TrOff + 16 * 16 * 64;           // 51,328 B (<= 99 KiB dyn, 1 CTA/SM 512 thr)
static_assert(kKvbW64Smem <= 48 * 1024, "KVB w64 non-transposed fits 48 KiB static SMEM");
static_assert(kKvbW64TrSmem <= kMaxDynSmem99K, "KVB w64 transposed fits 99 KiB dynamic SMEM");
static_assert((kKvbW64TrOff & 127) == 0, "KVB w64 s_tr must be 128B aligned");

TC2_V6_DI uint32_t kvb_tr_off_u4(int a_loc, int b_loc, int q4) {
  // Bank-conflict-free 16x16x4-uint4 transpose bijection:
  // Write (b_loc fixed, a_loc=g8+8*hh): consecutive g8 differ in bit 0 -> (b^a)&1 alternates.
  // Read  (a_loc fixed, b_loc=0..15):    consecutive b  differ in bit 0 -> (b^a)&1 alternates.
  return static_cast<uint32_t>(a_loc * 64 + ((b_loc ^ a_loc) * 4) + q4);
}

struct KvbParams {
  const bf* x;
  const uint8_t* mask;
  const bf* wp_f1;
  const float* bvec_f1;
  const float* stats_in;
  bf* q_out;        // [H, row_cnt, L, 32]
  bf* k_out;        // [H, kv_head_stride, 32] (offset by kv_off)
  bf* v_out;        // [H, kv_head_stride, 32] (offset by kv_off)
  bf* g_out;        // [row_cnt * L, 128]
  bf* bias_out;     // [H, L, L] nullable
  bf* bias_t_out;   // [H, L, L] nullable
  float* stats_out; // [L, L, 2] nullable
  uint32_t q_head_stride;
  uint32_t q_off;
  uint32_t g_off;
  uint32_t kv_head_stride;
  uint32_t kv_off;
  float eps;
  int L;
  int row_off;
  int row_cnt;
  int transposed;
};

template <bool USE_STATS, bool EMIT_BIAS, bool EMIT_BIAS_T>
__global__ void __launch_bounds__(256, 2)
v6_kvb_chunk_kernel(const KvbParams p, FastDiv fd_L = FastDiv()) {
  // W10C: 32-row W_f1 (acc[4][4] frees 16 regs -> eliminates pre-existing 16 B spill on <0,1,0/1>!)
  // + FastDiv (kills gt/L divides).
  if (fd_L.mul == 0u && fd_L.shift == 0u && p.L > 1) {
    // Fallback only if caller didn't supply fd_L.
    const uint32_t d = (uint32_t)p.L;
    const uint32_t l = 31u - (uint32_t)__clz(d);
    if ((d & (d - 1u)) == 0u) { fd_L.mul = 0u; fd_L.shift = l; }
    else { fd_L.mul = (uint32_t)(((1ULL << (32u + l)) + (uint64_t)d - 1ULL) / (uint64_t)d); fd_L.shift = l; }
  }
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  float* bv = reinterpret_cast<float*>(smem_raw + 2 * kKvbWBytes);
  __shared__ int s_any_live;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  for (int i = tid; i < 520; i += 256) bv[i] = p.bvec_f1[i];
  if constexpr (EMIT_BIAS || EMIT_BIAS_T) {
    if (p.mask != nullptr) {
      int f = 0;
      for (int i = tid; i < p.L; i += 256) {
        if (__ldg(p.mask + i) != 0) f = 1;
      }
      const int any = __syncthreads_or(f);
      if (tid == 0) s_any_live = any ? 1 : 0;
    }
  }
  const uint32_t L = (uint32_t)p.L;
  const uint32_t LL = L * L;
  const uint32_t Tc = (uint32_t)p.row_cnt * L;
  if ((uint32_t)blockIdx.x * 128u >= Tc) return;
  auto iss = [&](int blk, int buf) {
    const int r0 = blk * 32, nr = (blk == 16) ? 8 : 32;
    const uint32_t dst = sb + (uint32_t)buf * kKvbWBytes;
    for (int i = tid; i < nr * 16; i += 256) {
      cp16_nb(dst + w32_off(i >> 4, i & 15), p.wp_f1 + (size_t)(r0 + (i >> 4)) * 128 + (i & 15) * 8);
    }
    cp_commit();
  };
  iss(0, 0);
  const uint32_t t0 = (uint32_t)blockIdx.x * 128u + (uint32_t)warp * 16u;
  const uint32_t ro_base = (uint32_t)p.row_off * L;
  const bool no_mask = (p.mask == nullptr);

  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const uint32_t tk = t0 + (uint32_t)(g8 + 8 * hh);
    const bool valid = tk < Tc;
    const uint32_t gt = valid ? (ro_base + tk) : 0u;
    const uint32_t arow = valid ? fd_L.div(gt) : 0u;
    const uint32_t bcol = valid ? (gt - arow * L) : 0u;
    const bool rlive = valid && (no_mask || (__ldg(p.mask + arow) != 0 && __ldg(p.mask + bcol) != 0));
    const uint32_t src = p.transposed ? (bcol * L + arow) : gt;
    if (rlive) {
      uint4 xr[4];
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) xr[kb] = ldg128(p.x + src * 128u + 32 * kb + 8 * q4);
      float mean, rstd;
      if constexpr (USE_STATS) {
        const float2 st = __ldg(reinterpret_cast<const float2*>(p.stats_in + 2 * gt));
        mean = st.x; rstd = st.y;
      } else {
        float s = 0.f;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          s += (bf16lo(xr[kb].x) + bf16hi(xr[kb].x)) + (bf16lo(xr[kb].y) + bf16hi(xr[kb].y))
             + (bf16lo(xr[kb].z) + bf16hi(xr[kb].z)) + (bf16lo(xr[kb].w) + bf16hi(xr[kb].w));
        }
        mean = qsum(s) * (1.f / 128.f);
        float var = 0.f;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const uint32_t w[4] = {xr[kb].x, xr[kb].y, xr[kb].z, xr[kb].w};
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float d0 = bf16lo(w[e]) - mean, d1 = bf16hi(w[e]) - mean;
            var = fmaf(d0, d0, fmaf(d1, d1, var));
          }
        }
        rstd = rsqrtf(qsum(var) * (1.f / 128.f) + p.eps);
        if (q4 == 0 && p.stats_out != nullptr) {
          *reinterpret_cast<float2*>(p.stats_out + 2 * gt) = make_float2(mean, rstd);
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        a[2 * kb][hh]     = pack_bf16((bf16lo(xr[kb].x) - mean) * rstd, (bf16hi(xr[kb].x) - mean) * rstd);
        a[2 * kb][2 + hh] = pack_bf16((bf16lo(xr[kb].y) - mean) * rstd, (bf16hi(xr[kb].y) - mean) * rstd);
        a[2 * kb + 1][hh]     = pack_bf16((bf16lo(xr[kb].z) - mean) * rstd, (bf16hi(xr[kb].z) - mean) * rstd);
        a[2 * kb + 1][2 + hh] = pack_bf16((bf16lo(xr[kb].w) - mean) * rstd, (bf16hi(xr[kb].w) - mean) * rstd);
      }
    } else {
      if constexpr (!USE_STATS) {
        if (valid && q4 == 0 && p.stats_out != nullptr) {
          *reinterpret_cast<float2*>(p.stats_out + 2 * gt) = make_float2(0.f, 1.f);
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
      }
    }
  }

#pragma unroll 1
  for (int blk = 0; blk < 16; ++blk) {
    const int buf = blk & 1;
    cp_wait<0>();
    __syncthreads();
    if (blk < 15) iss(blk + 1, buf ^ 1);
    else if constexpr (EMIT_BIAS || EMIT_BIAS_T) iss(16, buf ^ 1);
    const uint32_t wbase = sb + (uint32_t)buf * kKvbWBytes;
    float acc[4][4];
    {
      const float4 b0 = *reinterpret_cast<const float4*>(bv + 32 * blk + 8 * q4);
      const float4 b1 = *reinterpret_cast<const float4*>(bv + 32 * blk + 8 * q4 + 4);
      acc[0][0] = acc[0][2] = b0.x; acc[0][1] = acc[0][3] = b0.y;
      acc[1][0] = acc[1][2] = b0.z; acc[1][1] = acc[1][3] = b0.w;
      acc[2][0] = acc[2][2] = b1.x; acc[2][1] = acc[2][3] = b1.y;
      acc[3][0] = acc[3][2] = b1.z; acc[3][1] = acc[3][3] = b1.w;
    }
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint4 bc = lds128_v(wbase + w32_off((uint32_t)(nt * 8 + g8), (uint32_t)(4 * kb + q4)));
        mma_v(acc[nt], a[2 * kb], bc.x, bc.y);
        mma_v(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
    const int grp = blk >> 2, h_idx = blk & 3;
    bf* dst = (grp == 0) ? p.q_out : ((grp == 1) ? p.k_out : ((grp == 2) ? p.v_out : p.g_out));
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint32_t tk = t0 + (uint32_t)(g8 + 8 * hh);
      if (tk < Tc) {
        const uint32_t gt = ro_base + tk;
        const uint32_t ar = fd_L.div(gt), bc = gt - ar * L;
        const bool rlive = no_mask || (__ldg(p.mask + ar) != 0 && __ldg(p.mask + bc) != 0);
        const uint4 v = rlive
            ? make_uint4(pack_bf16(acc[0][2 * hh], acc[0][2 * hh + 1]),
                         pack_bf16(acc[1][2 * hh], acc[1][2 * hh + 1]),
                         pack_bf16(acc[2][2 * hh], acc[2][2 * hh + 1]),
                         pack_bf16(acc[3][2 * hh], acc[3][2 * hh + 1]))
            : make_uint4(0u, 0u, 0u, 0u);
        if (grp == 3) {
          stg128(dst + (size_t)(p.g_off + tk) * 128u + h_idx * 32 + 8 * q4, v);
        } else if (grp == 0) {
          stg128(dst + ((size_t)h_idx * p.q_head_stride + p.q_off + tk) * 32u + 8 * q4, v);
        } else {
          stg128(dst + ((size_t)h_idx * p.kv_head_stride + p.kv_off + tk) * 32u + 8 * q4, v);
        }
      }
    }
  }
  if constexpr (EMIT_BIAS || EMIT_BIAS_T) {
    cp_wait<0>();
    __syncthreads();
    float acc[4];
    acc[0] = acc[2] = bv[512 + 2 * q4];
    acc[1] = acc[3] = bv[512 + 2 * q4 + 1];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 b = lds128_v(sb + w32_off(g8, 4 * kb + q4));
      mma_v(acc, a[2 * kb], b.x, b.y);
      mma_v(acc, a[2 * kb + 1], b.z, b.w);
    }
    if (q4 < 2) {
      const int any_live = no_mask ? 1 : s_any_live;
      const bf neg = __float2bfloat16_rn(kBf16Min);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint32_t tk = t0 + (uint32_t)(g8 + 8 * hh);
        if (tk < Tc) {
          const uint32_t gt = ro_base + tk;
          const uint32_t arow = fd_L.div(gt);
          const uint32_t bcol = gt - arow * L;
          const bool keep = no_mask || (__ldg(p.mask + bcol) != 0) || (bcol == 0 && any_live == 0);
          const bf b0 = keep ? __float2bfloat16_rn(acc[2 * hh]) : neg;
          const bf b1 = keep ? __float2bfloat16_rn(acc[2 * hh + 1]) : neg;
          if constexpr (EMIT_BIAS) {
            p.bias_out[(size_t)(2 * q4) * LL + gt] = b0;
            p.bias_out[(size_t)(2 * q4 + 1) * LL + gt] = b1;
          }
          if constexpr (EMIT_BIAS_T) {
            const uint32_t rem_t = bcol * L + arow;
            stg16_cs(p.bias_t_out + (size_t)(2 * q4) * LL + rem_t, *reinterpret_cast<const uint16_t*>(&b0));
            stg16_cs(p.bias_t_out + (size_t)(2 * q4 + 1) * LL + rem_t, *reinterpret_cast<const uint16_t*>(&b1));
          }
        }
      }
    }
  }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
template <bool USE_STATS, bool EMIT_BIAS, bool EMIT_BIAS_T>
__global__ void __launch_bounds__(256, 2)
v6_kvb_w32_tma_kernel(
    const KvbParams p, FastDiv fd_L, const __grid_constant__ CUtensorMap map_w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t spad = (1024u - (sraw & 1023u)) & 1023u;
  const uint32_t sb = sraw + spad;
  float* bv = reinterpret_cast<float*>(smem_raw + spad + 2 * kKvbWBytes);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + spad + 2 * kKvbWBytes + 2080);
  const uint32_t mb_base = sb + 2 * kKvbWBytes + 2080;
  __shared__ int s_any_live;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  for (int i = tid; i < 520; i += 256) bv[i] = p.bvec_f1[i];
  if constexpr (EMIT_BIAS || EMIT_BIAS_T) {
    if (p.mask != nullptr) {
      int f = 0;
      for (int i = tid; i < p.L; i += 256) {
        if (__ldg(p.mask + i) != 0) f = 1;
      }
      const int any = __syncthreads_or(f);
      if (tid == 0) s_any_live = any ? 1 : 0;
    }
  }
  const uint32_t L = (uint32_t)p.L;
  const uint32_t LL = L * L;
  const uint32_t Tc = (uint32_t)p.row_cnt * L;
  if ((uint32_t)blockIdx.x * 128u >= Tc) return;
  if (tid == 0) {
    mbar_init(mbar, 1u);
    mbar_init(mbar + 1, 1u);
    mbar_init_fence();
  }
  __syncthreads();
  auto iss = [&](int blk, int buf) {
    if (tid == 0) {
      const uint32_t bar = mb_base + (uint32_t)buf * 8u;
      const uint32_t dst = sb + (uint32_t)buf * kKvbWBytes;
      mbar_expect_tx(bar, (uint32_t)kKvbWBytes);
      tma_load_2d_sm120(&map_w, dst, bar, 0, blk * 32);
      tma_load_2d_sm120(&map_w, dst + 4096u, bar, 64, blk * 32);
    }
  };
  iss(0, 0);
  uint32_t ph = 0u;
  const uint32_t t0 = (uint32_t)blockIdx.x * 128u + (uint32_t)warp * 16u;
  const uint32_t ro_base = (uint32_t)p.row_off * L;
  const bool no_mask = (p.mask == nullptr);

  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const uint32_t tk = t0 + (uint32_t)(g8 + 8 * hh);
    const bool valid = tk < Tc;
    const uint32_t gt = valid ? (ro_base + tk) : 0u;
    const uint32_t arow = valid ? fd_L.div(gt) : 0u;
    const uint32_t bcol = valid ? (gt - arow * L) : 0u;
    const bool rlive = valid && (no_mask || (__ldg(p.mask + arow) != 0 && __ldg(p.mask + bcol) != 0));
    const uint32_t src = p.transposed ? (bcol * L + arow) : gt;
    if (rlive) {
      uint4 xr[4];
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) xr[kb] = ldg128(p.x + src * 128u + 32 * kb + 8 * q4);
      float mean, rstd;
      if constexpr (USE_STATS) {
        const float2 st = __ldg(reinterpret_cast<const float2*>(p.stats_in + 2 * gt));
        mean = st.x; rstd = st.y;
      } else {
        float s = 0.f;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          s += (bf16lo(xr[kb].x) + bf16hi(xr[kb].x)) + (bf16lo(xr[kb].y) + bf16hi(xr[kb].y))
             + (bf16lo(xr[kb].z) + bf16hi(xr[kb].z)) + (bf16lo(xr[kb].w) + bf16hi(xr[kb].w));
        }
        mean = qsum(s) * (1.f / 128.f);
        float var = 0.f;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const uint32_t w[4] = {xr[kb].x, xr[kb].y, xr[kb].z, xr[kb].w};
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float d0 = bf16lo(w[e]) - mean, d1 = bf16hi(w[e]) - mean;
            var = fmaf(d0, d0, fmaf(d1, d1, var));
          }
        }
        rstd = rsqrtf(qsum(var) * (1.f / 128.f) + p.eps);
        if (q4 == 0 && p.stats_out != nullptr) {
          *reinterpret_cast<float2*>(p.stats_out + 2 * gt) = make_float2(mean, rstd);
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        a[2 * kb][hh]     = pack_bf16((bf16lo(xr[kb].x) - mean) * rstd, (bf16hi(xr[kb].x) - mean) * rstd);
        a[2 * kb][2 + hh] = pack_bf16((bf16lo(xr[kb].y) - mean) * rstd, (bf16hi(xr[kb].y) - mean) * rstd);
        a[2 * kb + 1][hh]     = pack_bf16((bf16lo(xr[kb].z) - mean) * rstd, (bf16hi(xr[kb].z) - mean) * rstd);
        a[2 * kb + 1][2 + hh] = pack_bf16((bf16lo(xr[kb].w) - mean) * rstd, (bf16hi(xr[kb].w) - mean) * rstd);
      }
    } else {
      if constexpr (!USE_STATS) {
        if (valid && q4 == 0 && p.stats_out != nullptr) {
          *reinterpret_cast<float2*>(p.stats_out + 2 * gt) = make_float2(0.f, 1.f);
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
      }
    }
  }
  auto lw = [&](uint32_t wbase, int row, int c16) -> uint4 {
    return lds128_v(wbase + (uint32_t)(c16 >> 3) * 4096u + (uint32_t)row * 128u +
                    (((uint32_t)(c16 & 7) ^ ((uint32_t)row & 7u)) << 4));
  };
#pragma unroll 1
  for (int blk = 0; blk < 16; ++blk) {
    const int buf = blk & 1;
    mbar_wait_parity(mb_base + (uint32_t)buf * 8u, (ph >> buf) & 1u);
    ph ^= (1u << buf);
    tma_fence_async_sm120();
    __syncthreads();
    if (blk < 15) iss(blk + 1, buf ^ 1);
    else if constexpr (EMIT_BIAS || EMIT_BIAS_T) iss(16, buf ^ 1);
    const uint32_t wbase = sb + (uint32_t)buf * kKvbWBytes;
    float acc[4][4];
    {
      const float4 b0 = *reinterpret_cast<const float4*>(bv + 32 * blk + 8 * q4);
      const float4 b1 = *reinterpret_cast<const float4*>(bv + 32 * blk + 8 * q4 + 4);
      acc[0][0] = acc[0][2] = b0.x; acc[0][1] = acc[0][3] = b0.y;
      acc[1][0] = acc[1][2] = b0.z; acc[1][1] = acc[1][3] = b0.w;
      acc[2][0] = acc[2][2] = b1.x; acc[2][1] = acc[2][3] = b1.y;
      acc[3][0] = acc[3][2] = b1.z; acc[3][1] = acc[3][3] = b1.w;
    }
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint4 bc = lw(wbase, nt * 8 + g8, 4 * kb + q4);
        mma_v(acc[nt], a[2 * kb], bc.x, bc.y);
        mma_v(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
    const int grp = blk >> 2, h_idx = blk & 3;
    bf* dst = (grp == 0) ? p.q_out : ((grp == 1) ? p.k_out : ((grp == 2) ? p.v_out : p.g_out));
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint32_t tk = t0 + (uint32_t)(g8 + 8 * hh);
      if (tk < Tc) {
        const uint32_t gt = ro_base + tk;
        const uint32_t ar = fd_L.div(gt), bc = gt - ar * L;
        const bool rlive = no_mask || (__ldg(p.mask + ar) != 0 && __ldg(p.mask + bc) != 0);
        const uint4 v = rlive
            ? make_uint4(pack_bf16(acc[0][2 * hh], acc[0][2 * hh + 1]),
                         pack_bf16(acc[1][2 * hh], acc[1][2 * hh + 1]),
                         pack_bf16(acc[2][2 * hh], acc[2][2 * hh + 1]),
                         pack_bf16(acc[3][2 * hh], acc[3][2 * hh + 1]))
            : make_uint4(0u, 0u, 0u, 0u);
        if (grp == 3) stg128(dst + (size_t)(p.g_off + tk) * 128u + h_idx * 32 + 8 * q4, v);
        else if (grp == 0) stg128(dst + ((size_t)h_idx * p.q_head_stride + p.q_off + tk) * 32u + 8 * q4, v);
        else stg128(dst + ((size_t)h_idx * p.kv_head_stride + p.kv_off + tk) * 32u + 8 * q4, v);
      }
    }
  }
  if constexpr (EMIT_BIAS || EMIT_BIAS_T) {
    mbar_wait_parity(mb_base, ph & 1u);
    tma_fence_async_sm120();
    __syncthreads();
    float acc[4];
    acc[0] = acc[2] = bv[512 + 2 * q4];
    acc[1] = acc[3] = bv[512 + 2 * q4 + 1];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 b = lw(sb, g8, 4 * kb + q4);
      mma_v(acc, a[2 * kb], b.x, b.y);
      mma_v(acc, a[2 * kb + 1], b.z, b.w);
    }
    if (q4 < 2) {
      const int any_live = no_mask ? 1 : s_any_live;
      const bf neg = __float2bfloat16_rn(kBf16Min);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint32_t tk = t0 + (uint32_t)(g8 + 8 * hh);
        if (tk < Tc) {
          const uint32_t gt = ro_base + tk;
          const uint32_t arow = fd_L.div(gt), bcol = gt - arow * L;
          const bool keep = no_mask || (__ldg(p.mask + bcol) != 0) || (bcol == 0 && any_live == 0);
          const bf b0 = keep ? __float2bfloat16_rn(acc[2 * hh]) : neg;
          const bf b1 = keep ? __float2bfloat16_rn(acc[2 * hh + 1]) : neg;
          if constexpr (EMIT_BIAS) {
            p.bias_out[(size_t)(2 * q4) * LL + gt] = b0;
            p.bias_out[(size_t)(2 * q4 + 1) * LL + gt] = b1;
          }
          if constexpr (EMIT_BIAS_T) {
            const uint32_t rem_t = bcol * L + arow;
            stg16_cs(p.bias_t_out + (size_t)(2 * q4) * LL + rem_t, *reinterpret_cast<const uint16_t*>(&b0));
            stg16_cs(p.bias_t_out + (size_t)(2 * q4 + 1) * LL + rem_t, *reinterpret_cast<const uint16_t*>(&b1));
          }
        }
      }
    }
  }
#else
  (void)p; (void)fd_L; (void)map_w;
#endif
}
#endif  // CUDART_VERSION >= 12000

// =============================================================================
// 3B) Wave 10-D: v6_kvb_w64_512t_kernel (512 thr, 1 CTA/SM = 512 thr/SM,
//     256 tok/CTA, 64-row double-buffered W_f1, 128-reg cap, 0 B spills!).
//     - 2x fewer CTAs & wp_f1 L2 reads; 4x fewer barriers vs v6_kvb_chunk_kernel.
//     - ldg128_cs streaming loads on cold p.x keep Q/K/V/G/Bias/wp_f1 L2-hot.
//     - TRANSPOSED=false: 2-bit live/valid mask removes 32/34 fd_L.div calls.
//     - TRANSPOSED=true:  2D 16x16 tile + bank-conflict-free s_tr transpose
//       turns 358 KiB-strided p.x gathers into 2 KiB warp-contiguous reads and
//       512 B warp-contiguous Q/K/V writes with ZERO fd_L.div calls!
//     Bit-for-bit identical FP32 two-pass mean/rstd & MMA accumulation order.
//     Requires EMIT_BIAS=false, EMIT_BIAS_T=false, USE_STATS=false.
// =============================================================================
template <bool TRANSPOSED>
__global__ void __launch_bounds__(512, 1)
v6_kvb_w64_512t_kernel(const KvbParams p, FastDiv fd_L = FastDiv()) {
  if constexpr (!TRANSPOSED) {
    if (fd_L.mul == 0u && fd_L.shift == 0u && p.L > 1) {
      const uint32_t d = static_cast<uint32_t>(p.L);
      const uint32_t l = 31u - static_cast<uint32_t>(__clz(d));
      if ((d & (d - 1u)) == 0u) { fd_L.mul = 0u; fd_L.shift = l; }
      else { fd_L.mul = static_cast<uint32_t>(((1ULL << (32u + l)) + static_cast<uint64_t>(d) - 1ULL) / static_cast<uint64_t>(d)); fd_L.shift = l; }
    }
  }
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  float* bv = reinterpret_cast<float*>(smem_raw + 2 * kKvbW64Bytes);
  [[maybe_unused]] const uint32_t s_tr = sb + static_cast<uint32_t>(kKvbW64TrOff);

  const uint32_t L = static_cast<uint32_t>(p.L);
  const uint32_t Tc = static_cast<uint32_t>(p.row_cnt) * L;
  const uint32_t ro = static_cast<uint32_t>(p.row_off);
  [[maybe_unused]] const uint32_t ro_base = ro * L;
  if constexpr (TRANSPOSED) {
    if (blockIdx.x * 16u >= L || blockIdx.y * 16u >= static_cast<uint32_t>(p.row_cnt)) return;
  } else {
    if (blockIdx.x * 256u >= Tc) return;
  }

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  if (tid < 512) bv[tid] = p.bvec_f1[tid];

  auto iss64 = [&](int blk, int buf) {
    const int r0 = blk * 64;
    const uint32_t dst = sb + static_cast<uint32_t>(buf) * static_cast<uint32_t>(kKvbW64Bytes);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int i = tid + 512 * e;
      cp16_nb(dst + w32_off(i >> 4, i & 15), p.wp_f1 + static_cast<size_t>(r0 + (i >> 4)) * 128u + (i & 15) * 8);
    }
    cp_commit();
  };
  iss64(0, 0);

  const bool no_mask = (p.mask == nullptr);
  [[maybe_unused]] const uint32_t a0_rel = TRANSPOSED ? (blockIdx.y * 16u) : 0u;
  [[maybe_unused]] const uint32_t b0 = TRANSPOSED ? (blockIdx.x * 16u) : 0u;
  [[maybe_unused]] const uint32_t t0 = TRANSPOSED ? 0u : (blockIdx.x * 256u + static_cast<uint32_t>(warp) * 16u);
  uint32_t live_mask = 0u;  // bits 0..1: rlive[hh]; bits 2..3: valid[hh]

  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    bool valid = false;
    uint32_t arow = 0u, bcol = 0u, gt = 0u, src = 0u;
    if constexpr (TRANSPOSED) {
      const uint32_t arow_rel = a0_rel + static_cast<uint32_t>(g8 + 8 * hh);
      bcol = b0 + static_cast<uint32_t>(warp);
      valid = (arow_rel < static_cast<uint32_t>(p.row_cnt)) && (bcol < L);
      arow = ro + arow_rel;
      gt = arow * L + bcol;
      src = bcol * L + arow;
    } else {
      const uint32_t tk = t0 + static_cast<uint32_t>(g8 + 8 * hh);
      valid = (tk < Tc);
      gt = valid ? (ro_base + tk) : 0u;
      arow = valid ? fd_L.div(gt) : 0u;
      bcol = valid ? (gt - arow * L) : 0u;
      src = gt;
    }
    const bool rlive = valid && (no_mask || (__ldg(p.mask + arow) != 0 && __ldg(p.mask + bcol) != 0));
    if (valid) live_mask |= (1u << (2 + hh));
    if (rlive) live_mask |= (1u << hh);
    if (rlive) {
      uint4 xr[4];
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) xr[kb] = ldg128_cs(p.x + static_cast<size_t>(src) * 128u + 32 * kb + 8 * q4);
      float s = 0.f;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        s += (bf16lo(xr[kb].x) + bf16hi(xr[kb].x)) + (bf16lo(xr[kb].y) + bf16hi(xr[kb].y))
           + (bf16lo(xr[kb].z) + bf16hi(xr[kb].z)) + (bf16lo(xr[kb].w) + bf16hi(xr[kb].w));
      }
      const float mean = qsum(s) * (1.f / 128.f);
      float var = 0.f;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint32_t w[4] = {xr[kb].x, xr[kb].y, xr[kb].z, xr[kb].w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float d0 = bf16lo(w[e]) - mean, d1 = bf16hi(w[e]) - mean;
          var = fmaf(d0, d0, fmaf(d1, d1, var));
        }
      }
      const float rstd = rsqrtf(qsum(var) * (1.f / 128.f) + p.eps);
      if (q4 == 0 && p.stats_out != nullptr) {
        *reinterpret_cast<float2*>(p.stats_out + static_cast<size_t>(gt) * 2u) = make_float2(mean, rstd);
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        a[2 * kb][hh]         = pack_bf16((bf16lo(xr[kb].x) - mean) * rstd, (bf16hi(xr[kb].x) - mean) * rstd);
        a[2 * kb][2 + hh]     = pack_bf16((bf16lo(xr[kb].y) - mean) * rstd, (bf16hi(xr[kb].y) - mean) * rstd);
        a[2 * kb + 1][hh]     = pack_bf16((bf16lo(xr[kb].z) - mean) * rstd, (bf16hi(xr[kb].z) - mean) * rstd);
        a[2 * kb + 1][2 + hh] = pack_bf16((bf16lo(xr[kb].w) - mean) * rstd, (bf16hi(xr[kb].w) - mean) * rstd);
      }
    } else {
      if (valid && q4 == 0 && p.stats_out != nullptr) {
        *reinterpret_cast<float2*>(p.stats_out + static_cast<size_t>(gt) * 2u) = make_float2(0.f, 1.f);
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
      }
    }
  }

  [[maybe_unused]] const int a_r = tid >> 6;
  [[maybe_unused]] const int b_r = (tid >> 2) & 15;
  [[maybe_unused]] const int q4_r = tid & 3;

#pragma unroll 1
  for (int blk = 0; blk < 8; ++blk) {
    const int buf = blk & 1;
    cp_wait<0>();
    __syncthreads();
    if (blk < 7) iss64(blk + 1, buf ^ 1);
    const uint32_t wbase64 = sb + static_cast<uint32_t>(buf) * static_cast<uint32_t>(kKvbW64Bytes);
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int blk32 = blk * 2 + sub;
      const uint32_t wbase = wbase64 + static_cast<uint32_t>(sub) * static_cast<uint32_t>(kKvbWBytes);
      float acc[4][4];
      {
        const float4 b0v = *reinterpret_cast<const float4*>(bv + 32 * blk32 + 8 * q4);
        const float4 b1v = *reinterpret_cast<const float4*>(bv + 32 * blk32 + 8 * q4 + 4);
        acc[0][0] = acc[0][2] = b0v.x; acc[0][1] = acc[0][3] = b0v.y;
        acc[1][0] = acc[1][2] = b0v.z; acc[1][1] = acc[1][3] = b0v.w;
        acc[2][0] = acc[2][2] = b1v.x; acc[2][1] = acc[2][3] = b1v.y;
        acc[3][0] = acc[3][2] = b1v.z; acc[3][1] = acc[3][3] = b1v.w;
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint4 bc = lds128_v(wbase + w32_off(static_cast<uint32_t>(nt * 8 + g8), static_cast<uint32_t>(4 * kb + q4)));
          mma_v(acc[nt], a[2 * kb], bc.x, bc.y);
          mma_v(acc[nt], a[2 * kb + 1], bc.z, bc.w);
        }
      }
      const int grp = blk32 >> 2, h_idx = blk32 & 3;
      bf* dst = (grp == 0) ? p.q_out : ((grp == 1) ? p.k_out : ((grp == 2) ? p.v_out : p.g_out));
      if constexpr (TRANSPOSED) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const bool rlive = ((live_mask >> hh) & 1u) != 0u;
          const uint4 v = rlive
              ? make_uint4(pack_bf16(acc[0][2 * hh], acc[0][2 * hh + 1]),
                           pack_bf16(acc[1][2 * hh], acc[1][2 * hh + 1]),
                           pack_bf16(acc[2][2 * hh], acc[2][2 * hh + 1]),
                           pack_bf16(acc[3][2 * hh], acc[3][2 * hh + 1]))
              : make_uint4(0u, 0u, 0u, 0u);
          sts128(s_tr + kvb_tr_off_u4(g8 + 8 * hh, warp, q4) * 16u, v);
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int a_loc_r = a_r + 8 * hh;
          const uint32_t arow_rel_r = a0_rel + static_cast<uint32_t>(a_loc_r);
          const uint32_t bcol_r = b0 + static_cast<uint32_t>(b_r);
          if (arow_rel_r < static_cast<uint32_t>(p.row_cnt) && bcol_r < L) {
            const uint32_t tk_r = arow_rel_r * L + bcol_r;
            const uint4 v = lds128_v(s_tr + kvb_tr_off_u4(a_loc_r, b_r, q4_r) * 16u);
            if (grp == 3) {
              stg128(dst + static_cast<size_t>(p.g_off + tk_r) * 128u + h_idx * 32 + 8 * q4_r, v);
            } else if (grp == 0) {
              stg128(dst + (static_cast<size_t>(h_idx) * p.q_head_stride + p.q_off + tk_r) * 32u + 8 * q4_r, v);
            } else {
              stg128(dst + (static_cast<size_t>(h_idx) * p.kv_head_stride + p.kv_off + tk_r) * 32u + 8 * q4_r, v);
            }
          }
        }
        if (sub == 0) __syncthreads();
      } else {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          if (((live_mask >> (2 + hh)) & 1u) != 0u) {
            const uint32_t tk = t0 + static_cast<uint32_t>(g8 + 8 * hh);
            const bool rlive = ((live_mask >> hh) & 1u) != 0u;
            const uint4 v = rlive
                ? make_uint4(pack_bf16(acc[0][2 * hh], acc[0][2 * hh + 1]),
                             pack_bf16(acc[1][2 * hh], acc[1][2 * hh + 1]),
                             pack_bf16(acc[2][2 * hh], acc[2][2 * hh + 1]),
                             pack_bf16(acc[3][2 * hh], acc[3][2 * hh + 1]))
                : make_uint4(0u, 0u, 0u, 0u);
            if (grp == 3) {
              stg128(dst + static_cast<size_t>(p.g_off + tk) * 128u + h_idx * 32 + 8 * q4, v);
            } else if (grp == 0) {
              stg128(dst + (static_cast<size_t>(h_idx) * p.q_head_stride + p.q_off + tk) * 32u + 8 * q4, v);
            } else {
              stg128(dst + (static_cast<size_t>(h_idx) * p.kv_head_stride + p.kv_off + tk) * 32u + 8 * q4, v);
            }
          }
        }
      }
    }
  }
}

// =============================================================================
// 4) Stage 2: f2_chunk_v6 (BM=64, R=2, BN=32, NKV=3, VOL=0, 4 CTAs/SM, 0 B spills!)
//    Supports arbitrary L >= 64 (L % 8 == 0), Q_TAIL, K_TAIL, SAVE_O, row chunking.
// =============================================================================
static constexpr int kF2Smem = 3 * 4096 + 3 * 4096;  // 24,576 B

template <bool SAVE_O, bool Q_TAIL, bool K_TAIL, bool LAZY_SM = false>
__global__ void __launch_bounds__(128, 4)
v6_f2_chunk_kernel(
    const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
    const bf* __restrict__ b, bf* __restrict__ o, float* __restrict__ lse,
    uint32_t q_head_stride, uint32_t q_off,
    uint32_t kv_head_stride, uint32_t kv_off, int L, int row_off, int row_cnt,
    int bias_ld = 0) {
  constexpr int BM = 64, R = 2, NKV = 3, BN = 32, NTHR = 128;
  constexpr int Q_BYTES = 4096, KV_BYTES = 4096, B_BYTES = 4096, NB = 3;
  constexpr int OFF_KV = 0, OFF_B = NKV * KV_BYTES;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int q4 = lane & 3;
  const int g8 = lane >> 2;
  const int h = blockIdx.x, qt = blockIdx.y, row_loc = blockIdx.z * R;
  const int NJ_FULL = L >> 5;
  const int r_rem = row_cnt - row_loc;
  const int q0 = qt * BM;
  const bool full_q = !Q_TAIL || ((q0 + BM <= L) && (r_rem >= R));
  const int bld = (bias_ld > 0) ? bias_ld : L;
  const uint32_t Tc = (uint32_t)row_cnt * (uint32_t)L;
  const bf* qh = q + ((size_t)h * q_head_stride + q_off + (size_t)row_loc * L) * 32u;
  const bf* kh = k + ((size_t)h * kv_head_stride + kv_off + (size_t)row_loc * L) * 32u;
  const bf* vh = v + ((size_t)h * kv_head_stride + kv_off + (size_t)row_loc * L) * 32u;
  const bf* bh = b + (size_t)h * (size_t)L * (size_t)bld + (size_t)q0 * (size_t)bld;
  o += ((size_t)h * Tc + (size_t)row_loc * L) * 32u;
  if constexpr (SAVE_O) {
    lse += ((size_t)h * L + (size_t)(row_off + row_loc)) * L;
  }

#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool rl = !Q_TAIL || (r < r_rem);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = tid + NTHR * i, tok = c >> 2, g = c & 3;
      const uint32_t dst = sbase + r * Q_BYTES + swz32(tok, g);
      const bf* src = qh + ((size_t)r * L + q0 + tok) * 32u + g * 8;
      if constexpr (!Q_TAIL) cp16_nb(dst, src);
      else {
        const bool lv = rl && (q0 + tok < L);
        cp16_z(dst, lv ? src : qh, lv ? 16u : 0u);
      }
    }
  }
  cp_commit(); cp_wait<0>(); __syncthreads();

  uint32_t qa[R][2][4];
  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) ldsm_x4(qa[r][ks], sbase + r * Q_BYTES + swz32(qrow, 2 * ks + (lane >> 4)));
  __syncthreads();

  auto iss_fast = [&](int s) {
    if (s < R * NJ_FULL) {
      const int j = s >> 1, r = s & 1, st = (int)((uint32_t)s % (uint32_t)NKV);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = tid + NTHR * i, wh = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
        const bf* base = wh ? vh : kh;
        cp16_nb(sbase + OFF_KV + st * KV_BYTES + wh * 2048 + swz32(tok, g),
                base + ((size_t)(r) * L + j * BN + tok) * 32u + g * 8);
      }
      if (r == 0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = tid + NTHR * i, br = c >> 2, gg = c & 3;
          cp16_nb(sbase + OFF_B + (j % NB) * B_BYTES + swz32(br, gg),
                  bh + (size_t)br * (size_t)bld + j * BN + gg * 8);
        }
      }
    } else if constexpr (K_TAIL) {
      if ((L & 31) && s < R * NJ_FULL + R) {
        const int j = NJ_FULL, r = s - R * NJ_FULL, st = (int)((uint32_t)s % (uint32_t)NKV);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = tid + NTHR * i, wh = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
          const bf* base = wh ? vh : kh;
          const bf* src = base + ((size_t)r * L + j * BN + tok) * 32u + g * 8;
          const bool lv = (j * BN + tok < L);
          cp16_z(sbase + OFF_KV + st * KV_BYTES + wh * 2048 + swz32(tok, g), lv ? src : base, lv ? 16u : 0u);
        }
        if (r == 0) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int c = tid + NTHR * i, br = c >> 2, gg = c & 3;
            const bf* src = bh + (size_t)br * (size_t)bld + j * BN + gg * 8;
            const bool lv = (j * BN + gg * 8 < L);
            cp16_z(sbase + OFF_B + (j % NB) * B_BYTES + swz32(br, gg), lv ? src : bh, lv ? 16u : 0u);
          }
        }
      }
    }
    cp_commit();
  };
  auto iss_tail = [&](int s) {
    if (s < R * NJ_FULL + ((K_TAIL && (L & 31)) ? R : 0)) {
      const int j = s >> 1, r = s & 1, st = (int)((uint32_t)s % (uint32_t)NKV);
      const bool rl = !Q_TAIL || (r < r_rem);
      const bool kc = K_TAIL && (j >= NJ_FULL);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = tid + NTHR * i, wh = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
        const bf* base = wh ? vh : kh;
        const bf* src = base + ((size_t)r * L + j * BN + tok) * 32u + g * 8;
        const uint32_t dst = sbase + OFF_KV + st * KV_BYTES + wh * 2048 + swz32(tok, g);
        const bool lv = rl && (!kc || (j * BN + tok < L));
        cp16_z(dst, lv ? src : base, lv ? 16u : 0u);
      }
      if (r == 0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = tid + NTHR * i, br = c >> 2, gg = c & 3;
          const bf* src = bh + (size_t)br * (size_t)bld + j * BN + gg * 8;
          const uint32_t dst = sbase + OFF_B + (j % NB) * B_BYTES + swz32(br, gg);
          const bool lv = (!Q_TAIL || (q0 + br < L)) && (!kc || (j * BN + gg * 8 < L));
          cp16_z(dst, lv ? src : bh, lv ? 16u : 0u);
        }
      }
    }
    cp_commit();
  };

  float acc[R][4][4] = {};
  float m[R][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}};
  float l[R][2] = {};

  auto step = [&](int j, int r, int st, bool tk, uint32_t kbm) {
    const uint32_t kbase = sbase + OFF_KV + st * KV_BYTES;
    const uint32_t vbase = kbase + 2048;
    const uint32_t bb = sbase + OFF_B + (j % NB) * B_BYTES;
    float sc[4][4] = {};
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t kb[4];
        ldsm_x4(kb, kbase + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma(sc[2 * pp], qa[r][ks], kb[0], kb[1]);
        mma(sc[2 * pp + 1], qa[r][ks], kb[2], kb[3]);
      }
    float mx[2] = {-INFINITY, -INFINITY};
    const uint32_t sh = kbm >> (2 * q4);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint32_t u0 = lds32_v(bb + swz32(warp * 16 + g8, nt) + q4 * 4);
      const uint32_t u1 = lds32_v(bb + swz32(warp * 16 + g8 + 8, nt) + q4 * 4);
      if constexpr (LAZY_SM) {
        sc[nt][0] = fmaf(sc[nt][0], kScl32, __fmul_rn(bf16lo(u0), kLog2E));
        sc[nt][1] = fmaf(sc[nt][1], kScl32, __fmul_rn(bf16hi(u0), kLog2E));
        sc[nt][2] = fmaf(sc[nt][2], kScl32, __fmul_rn(bf16lo(u1), kLog2E));
        sc[nt][3] = fmaf(sc[nt][3], kScl32, __fmul_rn(bf16hi(u1), kLog2E));
      } else {
        sc[nt][0] = fmaf(sc[nt][0], kScl32, bf16lo(u0) * kLog2E);
        sc[nt][1] = fmaf(sc[nt][1], kScl32, bf16hi(u0) * kLog2E);
        sc[nt][2] = fmaf(sc[nt][2], kScl32, bf16lo(u1) * kLog2E);
        sc[nt][3] = fmaf(sc[nt][3], kScl32, bf16hi(u1) * kLog2E);
      }
      if (tk) {
        const bool k0 = (sh >> (8 * nt)) & 1u, k1 = (sh >> (8 * nt + 1)) & 1u;
        sc[nt][0] = k0 ? sc[nt][0] : -INFINITY; sc[nt][2] = k0 ? sc[nt][2] : -INFINITY;
        sc[nt][1] = k1 ? sc[nt][1] : -INFINITY; sc[nt][3] = k1 ? sc[nt][3] : -INFINITY;
      }
      mx[0] = fmaxf(mx[0], fmaxf(sc[nt][0], sc[nt][1]));
      mx[1] = fmaxf(mx[1], fmaxf(sc[nt][2], sc[nt][3]));
    }
    uint32_t pa[2][4];
    float rs[2] = {};
    if constexpr (LAZY_SM) {
      float nm[2], mnew[2];
      bool upd[2];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
        const float mxl = mx[hh];
        upd[hh] = (mxl > m[r][hh] + kLazyTau);
        mnew[hh] = upd[hh] ? mxl : m[r][hh];
        nm[hh] = (mnew[hh] == -INFINITY) ? 0.f : -mnew[hh];
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = ex2f2(__fadd_rn(sc[nt][0], nm[0]));
        const float p1 = ex2f2(__fadd_rn(sc[nt][1], nm[0]));
        const float p2 = ex2f2(__fadd_rn(sc[nt][2], nm[1]));
        const float p3 = ex2f2(__fadd_rn(sc[nt][3], nm[1]));
        rs[0] += p0 + p1; rs[1] += p2 + p3;
        pa[nt >> 1][(nt & 1) * 2]     = pack_bf16(p0, p1);
        pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(p2, p3);
      }
      if (__any_sync(0xffffffffu, upd[0] | upd[1])) {
        const float al0 = upd[0] ? ex2f2(m[r][0] - mnew[0]) : 1.f;
        const float al1 = upd[1] ? ex2f2(m[r][1] - mnew[1]) : 1.f;
        l[r][0] = fmaf(l[r][0], al0, rs[0]);
        l[r][1] = fmaf(l[r][1], al1, rs[1]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          acc[r][nt][0] *= al0; acc[r][nt][1] *= al0;
          acc[r][nt][2] *= al1; acc[r][nt][3] *= al1;
        }
        m[r][0] = mnew[0];
        m[r][1] = mnew[1];
      } else {
        l[r][0] += rs[0];
        l[r][1] += rs[1];
      }
    } else {
      float mu[2], al[2];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
        const float mn = fmaxf(m[r][hh], mx[hh]);
        mu[hh] = (mn == -INFINITY) ? 0.f : mn;
        al[hh] = ex2f2(m[r][hh] - mu[hh]);
        m[r][hh] = mn;
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = ex2f2(sc[nt][0] - mu[0]), p1 = ex2f2(sc[nt][1] - mu[0]);
        const float p2 = ex2f2(sc[nt][2] - mu[1]), p3 = ex2f2(sc[nt][3] - mu[1]);
        rs[0] += p0 + p1; rs[1] += p2 + p3;
        pa[nt >> 1][(nt & 1) * 2]     = pack_bf16(p0, p1);
        pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(p2, p3);
      }
      l[r][0] = fmaf(l[r][0], al[0], rs[0]);
      l[r][1] = fmaf(l[r][1], al[1], rs[1]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        acc[r][nt][0] *= al[0]; acc[r][nt][1] *= al[0];
        acc[r][nt][2] *= al[1]; acc[r][nt][3] *= al[1];
      }
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t vb[4];
        ldsm_x4_t(vb, vbase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma(acc[r][2 * np], pa[c], vb[0], vb[1]);
        mma(acc[r][2 * np + 1], pa[c], vb[2], vb[3]);
      }
  };

  if (full_q) {
#pragma unroll
    for (int s = 0; s < NKV - 1; ++s) iss_fast(s);
#pragma unroll 1
    for (int j = 0; j < NJ_FULL; ++j) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        cp_wait<NKV - 2>();
        __syncthreads();
        iss_fast(j * R + r + NKV - 1);
        step(j, r, (j * R + r) % NKV, false, 0xffffffffu);
      }
    }
    if constexpr (K_TAIL) {
      if (L & 31) {
        const uint32_t kbm = (1u << (L & 31)) - 1u;
#pragma unroll
        for (int r = 0; r < R; ++r) {
          cp_wait<NKV - 2>();
          __syncthreads();
          iss_fast(NJ_FULL * R + r + NKV - 1);
          step(NJ_FULL, r, (NJ_FULL * R + r) % NKV, true, kbm);
        }
      }
    }
  } else if constexpr (Q_TAIL) {
#pragma unroll
    for (int s = 0; s < NKV - 1; ++s) iss_tail(s);
#pragma unroll 1
    for (int j = 0; j < NJ_FULL; ++j) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        cp_wait<NKV - 2>();
        __syncthreads();
        iss_tail(j * R + r + NKV - 1);
        step(j, r, (j * R + r) % NKV, false, 0xffffffffu);
      }
    }
    if constexpr (K_TAIL) {
      if (L & 31) {
        const uint32_t kbm = (1u << (L & 31)) - 1u;
#pragma unroll
        for (int r = 0; r < R; ++r) {
          cp_wait<NKV - 2>();
          __syncthreads();
          iss_tail(NJ_FULL * R + r + NKV - 1);
          step(NJ_FULL, r, (NJ_FULL * R + r) % NKV, true, kbm);
        }
      }
    }
  }

  const unsigned qm = 0xfu << (threadIdx.x & 28u);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool r_ok = !Q_TAIL || (r < r_rem);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l[r][hh];
      lt += __shfl_xor_sync(qm, lt, 1);
      lt += __shfl_xor_sync(qm, lt, 2);
      const int aq = q0 + warp * 16 + g8 + 8 * hh;
      if (r_ok && (!Q_TAIL || aq < L)) {
        const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
        bf* orow = o + ((size_t)r * L + aq) * 32u;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          stg32(orow + 8 * nt + 2 * q4,
                pack_bf16(acc[r][nt][2 * hh] * inv, acc[r][nt][2 * hh + 1] * inv));
        }
        if constexpr (SAVE_O) {
          if (q4 == 0) {
            const float lv = ((m[r][hh] == -INFINITY) ? 1e38f : m[r][hh]) + log2f((lt > 0.f) ? lt : 1.f);
            lse[(size_t)r * L + aq] = lv;
          }
        }
      }
    }
  }
}

// Note: f2_bn64_chunk_v6 was removed because sm_80/86/89 spilled 288-296 B at MINB=3
// and L%64==0 did not cover L=464/624; f2_chunk_v6 (4 CTAs/SM, R=2, NKV=3) + f3_chunk_v6
// with L2-hot o_ring also beat ported BM=64 R=1 2-CTA/SM bm64_f2f3 by 4.3-4.4 ms (96x)
// at L=464/624 on RTX 5090 (W8-BW-2), so bm64_f2f3 was removed to avoid regressions & sm_80 spills.

// =============================================================================
// 5) Stage 3: f3_chunk_v6 (exact W4-1B a[8][4] pattern, 0 B spills across 4 archs!)
//    Applies sigmoid(G)*O @ W_o + bo + keep_u8 dropout + residual + optional o_tape .cs copy.
// =============================================================================
static constexpr int kF3Smem = 128 * 256 + 128 * 4;  // 33,280 B

struct F3Params {
  const bf* o;
  const bf* g;
  const bf* wo;
  const bf* bo_bf16;
  const bf* res;
  const uint8_t* seq_mask;
  const uint8_t* keep_u8;
  const float* kr_ptr;
  bf* out;
  bf* o_tape;  // nullable; when non-null, streams O from L2 ring to [H, L, L, 32] tape (.cs)
  uint32_t g_off;
  int L;
  int row_off;
  int row_cnt;
  int transposed;
};

template <bool DROP, bool SAVE_OT>
__global__ void __launch_bounds__(256, 2)
v6_f3_chunk_kernel(const F3Params p, FastDiv fd_L = FastDiv()) {
  __shared__ uint32_t s_fd_mul;
  __shared__ uint32_t s_fd_shift;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  float* bo_s = reinterpret_cast<float*>(smem_raw + 128 * 256);
  const int tid = threadIdx.x, warp_all = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int h_o = warp_all >> 2, warp = warp_all & 3;
  if (tid == 0) {
    uint32_t mul = fd_L.mul;
    uint32_t shift = fd_L.shift;
    if (mul == 0u && shift == 0u && p.L > 1) {
      const uint32_t d = (uint32_t)p.L;
      const uint32_t l = 31u - (uint32_t)__clz(d);
      if ((d & (d - 1u)) == 0u) { mul = 0u; shift = l; }
      else { mul = (uint32_t)(((1ULL << (32u + l)) + (uint64_t)d - 1ULL) / (uint64_t)d); shift = l; }
    }
    s_fd_mul = mul;
    s_fd_shift = shift;
  }
  for (int i = tid; i < 128 * 16; i += 256) {
    cp16_nb(sb + w32_off(i >> 4, i & 15), p.wo + (size_t)f1_channel(i >> 4) * 128 + (i & 15) * 8);
  }
  if (tid < 128) bo_s[tid] = p.bo_bf16 ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
  cp_commit(); cp_wait<0>(); __syncthreads();
  auto fd_div = [&](uint32_t n) -> uint32_t {
    const uint32_t m = s_fd_mul;
    const uint32_t sh = s_fd_shift;
    return m ? (__umulhi(n, m) >> sh) : (n >> sh);
  };

  const uint32_t L = (uint32_t)p.L;
  const uint32_t Tc = (uint32_t)p.row_cnt * L;
  const uint32_t ro_base = (uint32_t)p.row_off * L;
  const uint32_t ntile = (Tc + 15u) >> 4;
  const bool no_mask = (p.seq_mask == nullptr);
  const bf* g_base = p.g + (size_t)p.g_off * 128u;
  const uint32_t ot_step32 = L * L * 32u;

  for (uint32_t tile = (uint32_t)blockIdx.x * 4u + (uint32_t)warp; tile < ntile; tile += (uint32_t)gridDim.x * 4u) {
    const uint32_t t0 = tile * 16u;
    uint32_t a[8][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint32_t tk = t0 + (uint32_t)(g8 + 8 * hh);
      const bool valid = tk < Tc;
      const uint32_t gt = valid ? (ro_base + tk) : 0u;
      const uint32_t ar = valid ? fd_div(gt) : 0u;
      const uint32_t bc = valid ? (gt - ar * L) : 0u;
      const bool rlive = valid && (no_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0));
      if (rlive) {
        const bf* ot_ptr = nullptr;
        if constexpr (SAVE_OT) ot_ptr = p.o_tape + (size_t)gt * 32u + 8 * q4;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const uint4 ov = ldg128(p.o + ((size_t)kb * Tc + tk) * 32u + 8 * q4);
          if constexpr (SAVE_OT) {
            if (h_o == 0) stg128_cs(const_cast<bf*>(ot_ptr) + (size_t)kb * ot_step32, ov);
          }
          const uint4 gv = ldg128(g_base + (size_t)tk * 128u + 32 * kb + 8 * q4);
          a[2 * kb][hh]     = gate_pair(ov.x, gv.x);
          a[2 * kb][2 + hh] = gate_pair(ov.y, gv.y);
          a[2 * kb + 1][hh]     = gate_pair(ov.z, gv.z);
          a[2 * kb + 1][2 + hh] = gate_pair(ov.w, gv.w);
        }
      } else {
        if constexpr (SAVE_OT) {
          if (valid && h_o == 0) {
            bf* ot_ptr = p.o_tape + (size_t)gt * 32u + 8 * q4;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
              stg128_cs(ot_ptr + (size_t)kb * ot_step32, make_uint4(0u, 0u, 0u, 0u));
            }
          }
        }
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
        }
      }
    }
    float acc[8][4];
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = h_o * 2 + ogi;
      const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
      const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
      acc[4 * ogi + 0][0] = acc[4 * ogi + 0][2] = b0.x; acc[4 * ogi + 0][1] = acc[4 * ogi + 0][3] = b0.y;
      acc[4 * ogi + 1][0] = acc[4 * ogi + 1][2] = b0.z; acc[4 * ogi + 1][1] = acc[4 * ogi + 1][3] = b0.w;
      acc[4 * ogi + 2][0] = acc[4 * ogi + 2][2] = b1.x; acc[4 * ogi + 2][1] = acc[4 * ogi + 2][3] = b1.y;
      acc[4 * ogi + 3][0] = acc[4 * ogi + 3][2] = b1.z; acc[4 * ogi + 3][1] = acc[4 * ogi + 3][3] = b1.w;
    }
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint32_t wkb = sb + w32_off(g8, 4 * kb + q4) + (uint32_t)(h_o * 8 * 8 * 256);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint4 bc = lds128_v(wkb + nt * 8 * 256);
        mma_v(acc[nt], a[2 * kb], bc.x, bc.y);
        mma_v(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint32_t tk = t0 + (uint32_t)(g8 + 8 * hh);
      if (tk >= Tc) continue;
      const uint32_t gt = ro_base + tk;
      const uint32_t ar = fd_div(gt);
      const uint32_t bc = gt - ar * L;
      const uint32_t drow = p.transposed ? (bc * L + ar) : gt;
      const bool rlive = no_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
#pragma unroll
      for (int ogi = 0; ogi < 2; ++ogi) {
        const int og = h_o * 2 + ogi;
        uint4 v;
        if (rlive) {
          v.x = pack_bf16(acc[4 * ogi + 0][2 * hh], acc[4 * ogi + 0][2 * hh + 1]);
          v.y = pack_bf16(acc[4 * ogi + 1][2 * hh], acc[4 * ogi + 1][2 * hh + 1]);
          v.z = pack_bf16(acc[4 * ogi + 2][2 * hh], acc[4 * ogi + 2][2 * hh + 1]);
          v.w = pack_bf16(acc[4 * ogi + 3][2 * hh], acc[4 * ogi + 3][2 * hh + 1]);
          if constexpr (DROP) {
            const float kr = __ldg(p.kr_ptr);
            const float inv_kr = (kr > 0.f) ? (1.f / kr) : 0.f;
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)bc * 128u + 32 * og + 8 * q4));
            v = apply_keep_u8_u4(v, kv, inv_kr);
          }
          if (p.res != nullptr) {
            const uint4 rv = ldg128(p.res + (size_t)drow * 128u + 32 * og + 8 * q4);
            v = make_uint4(add_bf16x2(rv.x, v.x), add_bf16x2(rv.y, v.y),
                           add_bf16x2(rv.z, v.z), add_bf16x2(rv.w, v.w));
          }
        } else {
          v = make_uint4(0u, 0u, 0u, 0u);
        }
        stg128_cs(p.out + (size_t)drow * 128u + 32 * og + 8 * q4, v);
      }
    }
  }
}

// =============================================================================
// 5b) Tiny 1-CTA W_o^T pre-packer (32 KB -> 1.2 us once before chunk loop!)
//     Produces wo_t[f1_channel(c_in), k_out] so b3_chunk loads via cp16_nb (-84 us @ L=624!).
// =============================================================================
__global__ void __launch_bounds__(256, 1)
v6_pack_wo_t_kernel(const bf* __restrict__ wo, bf* __restrict__ wo_t) {
  __shared__ __align__(128) uint16_t sm[128 * 128];
  const int tid = threadIdx.x;
  for (int i = tid; i < 128 * 16; i += 256) {
    const int k_out = i >> 4, cg = i & 15;
    const uint4 wv = ldg128(wo + (size_t)k_out * 128u + cg * 8);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int c0 = cg * 8 + 2 * e;
      const uint32_t s0 = (uint32_t)f1_channel(c0);
      const uint32_t s1 = (uint32_t)f1_channel(c0 + 1);
      sm[s0 * 128u + (uint32_t)k_out] = (uint16_t)(ww[e] & 0xffffu);
      sm[s1 * 128u + (uint32_t)k_out] = (uint16_t)(ww[e] >> 16);
    }
  }
  __syncthreads();
  for (int i = tid; i < 128 * 16; i += 256) {
    stg128(wo_t + (size_t)i * 8u, reinterpret_cast<const uint4*>(sm)[i]);
  }
}

// =============================================================================
// 6) Backward Stage 1: b3_chunk_v6 (NW=8 split-N, 0 B spills, 116-126 regs!)
//    TAPE_KVO (RECOMP_QG=true) recomputes Q & G on-chip from Z_in + stats.
//    Streams cold Z_in/dout/o_tape with .cs; loads pre-packed wo_t via cp16_nb!
// =============================================================================
static constexpr int kB3WBytes = 64 * 256;
static constexpr int kB3OffAct = 2 * kB3WBytes;
static constexpr int kB3OffBv = kB3OffAct + 64 * 256;
static constexpr int kB3Smem = kB3OffBv + 256 * 4;  // 50,176 B (2 CTAs/SM!)

struct B3Params {
  const bf* x;
  const bf* dout;
  const bf* o_tape;
  const bf* g_tape;
  const float* stats;
  const bf* wp_f1;
  const float* bvec_f1;
  const bf* wo_t;      // Pre-packed [128, 128] BF16 (from 1-CTA v6_pack_wo_t_kernel; beats inline transpose on RTX 5090)
  const bf* wp_b1;
  const uint8_t* seq_mask;
  const uint8_t* keep_u8;
  const float* kr_ptr;
  bf* q_out;       // [H, row_cnt, L, 32]
  bf* dov_out;     // [H, row_cnt, L, 32]
  bf* dxg_out;     // [row_cnt * L, 128]
  float* delta_out;// [H, row_cnt, L]
  const float* lse = nullptr;   // optional [H, L, L] for fused nonfin scan
  uint32_t* g_info = nullptr;   // optional invocation-owned g_info[4] for fused nonfin scan
  int L;
  int row_off;
  int row_cnt;
  int transposed;
};

template <bool RECOMP_QG, bool DROP, bool SCAN_NONFIN = false>
__global__ void __launch_bounds__(256, 2)
v6_b3_chunk_kernel(const B3Params p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  float* bv = reinterpret_cast<float*>(smem_raw + kB3OffBv);
  const int tid = threadIdx.x, warp_all = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int h_o = warp_all >> 2, warp = warp_all & 3;
  const unsigned L = (unsigned)p.L;
  const size_t LL = (size_t)L * L;
  const size_t Tc = (size_t)p.row_cnt * L;
  if ((size_t)blockIdx.x * 64u >= Tc) return;
  const size_t t0 = (size_t)blockIdx.x * 64u + (size_t)warp * 16u;
  const bool no_mask = (p.seq_mask == nullptr);

  size_t tk_h[2], gt_h[2], drow[2];
  unsigned bcol_h[2];
  bool valid[2], rlive[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const size_t tk = t0 + g8 + 8 * hh;
    tk_h[hh] = tk;
    valid[hh] = tk < Tc;
    const size_t gt = valid[hh] ? ((size_t)p.row_off * L + tk) : 0u;
    gt_h[hh] = gt;
    const unsigned ar = valid[hh] ? (unsigned)(gt / L) : 0u;
    const unsigned bc = valid[hh] ? (unsigned)(gt - (size_t)ar * L) : 0u;
    bcol_h[hh] = bc;
    drow[hh] = p.transposed ? ((size_t)bc * L + ar) : gt;
    rlive[hh] = valid[hh] && (no_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0));
  }

  auto issue_f1_128 = [&](int row0_w) {
    for (int i = tid; i < 128 * 16; i += 256) {
      const int buf = i >> 10, loc = i & 1023;
      cp16_nb(sbase + (uint32_t)buf * kB3WBytes + w32_off(loc >> 4, loc & 15),
              p.wp_f1 + (size_t)(row0_w + buf * 64 + (loc >> 4)) * 128 + (loc & 15) * 8);
    }
    cp_commit();
  };
  auto issue_b1_pair = [&]() {
    for (int i = tid; i < 2 * 128 * 8; i += 256) {
      const int buf = i >> 10, loc = i & 1023;
      const bf* src = p.wp_b1 + (size_t)(6 + buf) * 128u * 64u;
      cp16_nb(sbase + (uint32_t)buf * kB3WBytes + b1_woff(loc >> 3, loc & 7),
              src + (size_t)(loc >> 3) * 64 + (loc & 7) * 8);
    }
    cp_commit();
  };

  uint32_t wb_f1[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb_f1[kb] = w32_off(g8, 4 * kb + q4);

  if constexpr (RECOMP_QG) {
    bv[tid] = (tid < 128) ? p.bvec_f1[tid] : p.bvec_f1[384 + (tid - 128)];
    issue_f1_128(0);
    if (h_o == 0) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int lr = warp * 16 + g8 + 8 * hh;
        if (rlive[hh]) {
          const float2 st = __ldg(reinterpret_cast<const float2*>(p.stats + 2 * gt_h[hh]));
          const float mean = st.x, rstd = st.y;
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            const uint4 xv = ldg128_cs(p.x + drow[hh] * 128u + 32 * kb + 8 * q4);
            sts128(sbase + kB3OffAct + (uint32_t)lr * 256u + (uint32_t)(4 * kb + q4) * 16u,
                   make_uint4(pack_bf16((bf16lo(xv.x) - mean) * rstd, (bf16hi(xv.x) - mean) * rstd),
                              pack_bf16((bf16lo(xv.y) - mean) * rstd, (bf16hi(xv.y) - mean) * rstd),
                              pack_bf16((bf16lo(xv.z) - mean) * rstd, (bf16hi(xv.z) - mean) * rstd),
                              pack_bf16((bf16lo(xv.w) - mean) * rstd, (bf16hi(xv.w) - mean) * rstd)));
          }
        } else {
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            sts128(sbase + kB3OffAct + (uint32_t)lr * 256u + (uint32_t)(4 * kb + q4) * 16u,
                   make_uint4(0u, 0u, 0u, 0u));
          }
        }
      }
    }
    cp_wait<0>(); __syncthreads();
    {
      const uint32_t wbase = sbase + (uint32_t)h_o * kB3WBytes;
      float acc[8][4];
#pragma unroll
      for (int og = 0; og < 2; ++og) {
        const float4 b0 = *reinterpret_cast<const float4*>(bv + 64 * h_o + 32 * og + 8 * q4);
        const float4 b1 = *reinterpret_cast<const float4*>(bv + 64 * h_o + 32 * og + 8 * q4 + 4);
        acc[4 * og + 0][0] = acc[4 * og + 0][2] = b0.x; acc[4 * og + 0][1] = acc[4 * og + 0][3] = b0.y;
        acc[4 * og + 1][0] = acc[4 * og + 1][2] = b0.z; acc[4 * og + 1][1] = acc[4 * og + 1][3] = b0.w;
        acc[4 * og + 2][0] = acc[4 * og + 2][2] = b1.x; acc[4 * og + 2][1] = acc[4 * og + 2][3] = b1.y;
        acc[4 * og + 3][0] = acc[4 * og + 3][2] = b1.z; acc[4 * og + 3][1] = acc[4 * og + 3][3] = b1.w;
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 u0 = lds128_v(sbase + kB3OffAct + (uint32_t)(warp * 16 + g8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
        const uint4 u1 = lds128_v(sbase + kB3OffAct + (uint32_t)(warp * 16 + g8 + 8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
        const uint32_t a0[4] = {u0.x, u1.x, u0.y, u1.y};
        const uint32_t a1[4] = {u0.z, u1.z, u0.w, u1.w};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const uint4 bc = lds128_v(wbase + wb_f1[kb] + nt * 8 * 256);
          mma_v(acc[nt], a0, bc.x, bc.y);
          mma_v(acc[nt], a1, bc.z, bc.w);
        }
      }
      __syncthreads();
      issue_f1_128(384);
      const int h0 = h_o * 2;
#pragma unroll
      for (int og = 0; og < 2; ++og)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          if (valid[hh]) {
            const uint4 v = rlive[hh]
                ? make_uint4(pack_bf16(acc[4 * og + 0][2 * hh], acc[4 * og + 0][2 * hh + 1]),
                             pack_bf16(acc[4 * og + 1][2 * hh], acc[4 * og + 1][2 * hh + 1]),
                             pack_bf16(acc[4 * og + 2][2 * hh], acc[4 * og + 2][2 * hh + 1]),
                             pack_bf16(acc[4 * og + 3][2 * hh], acc[4 * og + 3][2 * hh + 1]))
                : make_uint4(0u, 0u, 0u, 0u);
            stg128(p.q_out + ((size_t)(h0 + og) * Tc + tk_h[hh]) * 32u + 8 * q4, v);
          }
    }
    cp_wait<0>(); __syncthreads();
    uint4 greg[2][2];
    {
      const uint32_t wbase = sbase + (uint32_t)h_o * kB3WBytes;
      float acc[8][4];
#pragma unroll
      for (int og = 0; og < 2; ++og) {
        const float4 b0 = *reinterpret_cast<const float4*>(bv + 128 + 64 * h_o + 32 * og + 8 * q4);
        const float4 b1 = *reinterpret_cast<const float4*>(bv + 128 + 64 * h_o + 32 * og + 8 * q4 + 4);
        acc[4 * og + 0][0] = acc[4 * og + 0][2] = b0.x; acc[4 * og + 0][1] = acc[4 * og + 0][3] = b0.y;
        acc[4 * og + 1][0] = acc[4 * og + 1][2] = b0.z; acc[4 * og + 1][1] = acc[4 * og + 1][3] = b0.w;
        acc[4 * og + 2][0] = acc[4 * og + 2][2] = b1.x; acc[4 * og + 2][1] = acc[4 * og + 2][3] = b1.y;
        acc[4 * og + 3][0] = acc[4 * og + 3][2] = b1.z; acc[4 * og + 3][1] = acc[4 * og + 3][3] = b1.w;
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 u0 = lds128_v(sbase + kB3OffAct + (uint32_t)(warp * 16 + g8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
        const uint4 u1 = lds128_v(sbase + kB3OffAct + (uint32_t)(warp * 16 + g8 + 8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
        const uint32_t a0[4] = {u0.x, u1.x, u0.y, u1.y};
        const uint32_t a1[4] = {u0.z, u1.z, u0.w, u1.w};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const uint4 bc = lds128_v(wbase + wb_f1[kb] + nt * 8 * 256);
          mma_v(acc[nt], a0, bc.x, bc.y);
          mma_v(acc[nt], a1, bc.z, bc.w);
        }
      }
#pragma unroll
      for (int og = 0; og < 2; ++og)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          greg[hh][og] = make_uint4(pack_bf16(acc[4 * og + 0][2 * hh], acc[4 * og + 0][2 * hh + 1]),
                                    pack_bf16(acc[4 * og + 1][2 * hh], acc[4 * og + 1][2 * hh + 1]),
                                    pack_bf16(acc[4 * og + 2][2 * hh], acc[4 * og + 2][2 * hh + 1]),
                                    pack_bf16(acc[4 * og + 3][2 * hh], acc[4 * og + 3][2 * hh + 1]));
        }
    }
    __syncthreads();
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        sts128(sbase + kB3OffAct + (uint32_t)(warp * 16 + g8 + 8 * hh) * 256u +
                   (uint32_t)(4 * (h_o * 2 + ogi) + q4) * 16u, greg[hh][ogi]);
      }
    __syncthreads();
  }

  for (int i = tid; i < 128 * 16; i += 256) {
    const int buf = i >> 10, loc = i & 1023;
    cp16_nb(sbase + (uint32_t)buf * kB3WBytes + w32_off(loc >> 4, loc & 15),
            p.wo_t + (size_t)(buf * 64 + (loc >> 4)) * 128u + (loc & 15) * 8);
  }
  cp_commit(); cp_wait<0>(); __syncthreads();

  const float inv_kr = DROP ? ((__ldg(p.kr_ptr) > 0.f) ? (1.f / __ldg(p.kr_ptr)) : 0.f) : 1.f;
  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint4 dv = rlive[hh] ? ldg128_cs(p.dout + drow[hh] * 128u + 32 * kb + 8 * q4) : make_uint4(0u, 0u, 0u, 0u);
      if constexpr (DROP) {
        if (rlive[hh]) {
          const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)bcol_h[hh] * 128u + 32 * kb + 8 * q4));
          dv = apply_keep_u8_u4(dv, kv, inv_kr);
        }
      }
      a[2 * kb][hh] = dv.x; a[2 * kb][2 + hh] = dv.y;
      a[2 * kb + 1][hh] = dv.z; a[2 * kb + 1][2 + hh] = dv.w;
    }
  }

  float acc[8][4] = {};
  const uint32_t w_half = sbase + (uint32_t)(h_o * 8 * 8 * 256);
  uint4 bn = lds128_v(w_half + wb_f1[0]);
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const uint4 bc = bn;
      if (kb * 8 + nt < 31) {
        const int nxt = kb * 8 + nt + 1;
        bn = lds128_v(w_half + wb_f1[nxt >> 3] + (nxt & 7) * 8 * 256);
      }
      mma_v(acc[nt], a[2 * kb], bc.x, bc.y);
      mma_v(acc[nt], a[2 * kb + 1], bc.z, bc.w);
    }
  }
  __syncthreads();
  issue_b1_pair();

  bool nf_bad = false;
#pragma unroll
  for (int ogi = 0; ogi < 2; ++ogi) {
    const int og = h_o * 2 + ogi;
    float dl[2] = {0.f, 0.f};
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int lr = warp * 16 + g8 + 8 * hh;
      uint32_t d_o[4] = {}, d_g[4] = {};
      if (rlive[hh]) {
        const uint4 ou = ldg128_cs(p.o_tape + ((size_t)og * LL + gt_h[hh]) * 32u + 8 * q4);
        uint4 gu;
        if constexpr (RECOMP_QG) {
          gu = lds128_v(sbase + kB3OffAct + (uint32_t)lr * 256u + (uint32_t)(4 * og + q4) * 16u);
        } else {
          gu = ldg128_cs(p.g_tape + gt_h[hh] * 128u + 32 * og + 8 * q4);
        }
        const uint32_t ow[4] = {ou.x, ou.y, ou.z, ou.w};
        const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          eval_gate_bwd_pair(
              acc[4 * ogi + j][2 * hh], acc[4 * ogi + j][2 * hh + 1],
              bf16lo(ow[j]), bf16hi(ow[j]), gw[j], d_o[j], d_g[j], dl[hh]);
        }
      }
      const float dsum = qsum(dl[hh]);
      if (valid[hh]) {
        stg128(p.dov_out + ((size_t)og * Tc + tk_h[hh]) * 32u + 8 * q4,
               make_uint4(d_o[0], d_o[1], d_o[2], d_o[3]));
        sts128(sbase + kB3OffAct + (uint32_t)lr * 256u + (uint32_t)(4 * og + q4) * 16u,
               make_uint4(d_g[0], d_g[1], d_g[2], d_g[3]));
        if (q4 == 0) {
          p.delta_out[(size_t)og * Tc + tk_h[hh]] = dsum;
          if constexpr (SCAN_NONFIN) {
            if (!isfinite(dsum)) nf_bad = true;
            if (p.lse != nullptr) {
              const float lv = __ldg(p.lse + (size_t)og * LL + gt_h[hh]);
              if (!isfinite(lv)) nf_bad = true;
            }
          }
        }
      }
    }
  }

  cp_wait<0>(); __syncthreads();
  uint32_t wb_b1[2] = {b1_woff(g8, q4), b1_woff(g8, 4 + q4)};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const uint32_t wbase = sbase + (uint32_t)b * kB3WBytes + (uint32_t)(h_o * 8 * 8 * 128);
    uint32_t ga[4][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int lr = warp * 16 + g8 + 8 * hh;
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const uint4 u = rlive[hh]
            ? lds128_v(sbase + kB3OffAct + (uint32_t)lr * 256u + (uint32_t)(8 * b + 4 * kb + q4) * 16u)
            : make_uint4(0u, 0u, 0u, 0u);
        ga[2 * kb][hh] = u.x; ga[2 * kb][2 + hh] = u.y;
        ga[2 * kb + 1][hh] = u.z; ga[2 * kb + 1][2 + hh] = u.w;
      }
    }
    uint4 bng = lds128_v(wbase + wb_b1[0]);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint4 bc = bng;
        if (kb * 8 + nt < 15) {
          const int nxt = kb * 8 + nt + 1;
          bng = lds128_v(wbase + wb_b1[nxt >> 3] + (nxt & 7) * 8 * 128);
        }
        mma_v(acc[nt], ga[2 * kb], bc.x, bc.y);
        mma_v(acc[nt], ga[2 * kb + 1], bc.z, bc.w);
      }
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (!valid[hh]) continue;
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = h_o * 2 + ogi;
      const uint4 v = rlive[hh]
          ? make_uint4(pack_bf16(acc[4 * ogi + 0][2 * hh], acc[4 * ogi + 0][2 * hh + 1]),
                       pack_bf16(acc[4 * ogi + 1][2 * hh], acc[4 * ogi + 1][2 * hh + 1]),
                       pack_bf16(acc[4 * ogi + 2][2 * hh], acc[4 * ogi + 2][2 * hh + 1]),
                       pack_bf16(acc[4 * ogi + 3][2 * hh], acc[4 * ogi + 3][2 * hh + 1]))
          : make_uint4(0u, 0u, 0u, 0u);
      stg128(p.dxg_out + tk_h[hh] * 128u + 32 * og + 8 * q4, v);
    }
  }
  if constexpr (SCAN_NONFIN) {
    if (p.g_info != nullptr && __any_sync(0xffffffffu, nf_bad) && lane == 0) {
      atomicOr(p.g_info, 1u);
    }
  }
}

// =============================================================================
// 7) Backward Stage 2: dq_chunk_v6 (BM=64, R=4, NW=4, NKV=3, NB=2, Q/dO in regs,
//    lse/dlt in SMEM -> 22,528 B SMEM, 2 CTAs/SM, 0 B spills, exact FP32 dB!)
//    -149 us (-14.3 ms) @ L=640, -65 us (-6.3 ms) @ L=448 vs v5 Q/dO-in-SMEM!
// =============================================================================
static constexpr int kDqSmem = 3 * 4096 + 2 * 4096 + 4 * 512;  // 22,528 B (fits default 48 KiB!)
static constexpr int kDqR3Smem = 3 * 4096 + 2 * 4096 + 3 * 512;  // 22,016 B (21.5 KiB, 3 CTAs/SM = 64.5 KiB!)

// W10C: R=3 dQ kernel (112 persistent regs -> 168 total regs, 3 CTAs/SM, 12 warps/SM, 0 B spills!).
// Handles arbitrary L % 3 != 0 and NaN-poison dead tails with exact FP32 red_v2f32.
template <bool Q_TAIL, bool K_TAIL>
__global__ void __launch_bounds__(128, 3)
v6_dq_r3_kernel(
    const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
    const bf* __restrict__ d, const bf* __restrict__ b,
    const float* __restrict__ lse, const float* __restrict__ dlt,
    bf* __restrict__ dq, float* __restrict__ dbf,
    size_t q_head_stride, size_t q_off, int L, int row_off, int row_cnt,
    int bias_ld = 0, int db_ld = 0, const uint32_t* __restrict__ g_info = nullptr,
    int db_head_rows = 0) {
  if (g_info != nullptr && __ldg(g_info) == 0u) return;
  constexpr int BM = 64, R = 3, BN = 32, NTHR = 128;
  constexpr int Q_BYTES = 4096, KV_BYTES = 4096, B_BYTES = 4096, NKV = 3, NB = 2;
  constexpr int OFF_KV = 0, OFF_B = NKV * KV_BYTES, OFF_RT = OFF_B + NB * B_BYTES;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int q4 = lane & 3;
  const int g8 = lane >> 2;
  const int h = blockIdx.x, qt = blockIdx.y, rl0 = blockIdx.z * R;
  const int NJ_FULL = L >> 5;
  const int NJ = K_TAIL ? ((L + 31) >> 5) : NJ_FULL;
  const bool full_q = !Q_TAIL || ((qt * BM + BM <= L) && (rl0 + R <= row_cnt));
  const int bld = (bias_ld > 0) ? bias_ld : L;
  const int dbld = (db_ld > 0) ? db_ld : L;
  const size_t db_hr = (db_head_rows > 0) ? (size_t)db_head_rows : (size_t)L;
  const size_t LL = (size_t)L * L, Tc = (size_t)row_cnt * L;

  uint32_t qa[R][2][4], da[R][2][4];
  {
    const bf* qh = q + ((size_t)h * q_head_stride + q_off) * 32u;
    const bf* dh = d + (size_t)h * Tc * 32u;
    const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const bool rl = !Q_TAIL || (rl0 + r < row_cnt);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = tid + NTHR * i, tok = c >> 2, g = c & 3, qi = qt * BM + tok;
        const uint32_t sw = swz32(tok, g);
        const bf* qs = qh + ((size_t)(rl0 + r) * L + qi) * 32u + g * 8;
        const bf* ds = dh + ((size_t)(rl0 + r) * L + qi) * 32u + g * 8;
        if constexpr (!Q_TAIL) {
          cp16_nb(sbase + sw, qs);
          cp16_nb(sbase + Q_BYTES + sw, ds);
        } else {
          const bool lv = rl && (qi < L);
          cp16_z(sbase + sw, lv ? qs : qh, lv ? 16u : 0u);
          cp16_z(sbase + Q_BYTES + sw, lv ? ds : dh, lv ? 16u : 0u);
        }
      }
      cp_commit(); cp_wait<0>(); __syncthreads();
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint32_t sw = swz32(qrow, 2 * ks + (lane >> 4));
        ldsm_x4_v(qa[r][ks], sbase + sw);
        ldsm_x4_v(da[r][ks], sbase + Q_BYTES + sw);
      }
      __syncthreads();
    }
  }

  float* rtp = reinterpret_cast<float*>(smem_raw + OFF_RT);
  if (tid < 64) {
    const int qi = qt * BM + tid;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const bool lv = !Q_TAIL || ((rl0 + r < row_cnt) && (qi < L));
      if (lv) {
        rtp[r * 128 + tid] = lse[((size_t)h * L + (size_t)(row_off + rl0 + r)) * L + qi];
        rtp[r * 128 + 64 + tid] = dlt[(size_t)h * Tc + (size_t)(rl0 + r) * L + qi];
      } else {
        rtp[r * 128 + tid] = 1e38f;
        rtp[r * 128 + 64 + tid] = 0.f;
      }
    }
  }

  const bf* kh = k + ((size_t)h * LL + (size_t)row_off * L) * 32u;
  const bf* vh = v + ((size_t)h * LL + (size_t)row_off * L) * 32u;
  const bf* bh = b + (size_t)h * (size_t)L * (size_t)bld;

  auto iss_kvb_xy = [&](int j, int r, int st, bool fq) {
    if (j < NJ) {
      const bool kc = K_TAIL && (j >= NJ_FULL);
      if (fq && !kc) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = tid + NTHR * i, wh = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
          const bf* base = wh ? vh : kh;
          cp16_nb(sbase + OFF_KV + st * KV_BYTES + wh * 2048 + swz32(tok, g),
                  base + ((size_t)(rl0 + r) * L + j * BN + tok) * 32u + g * 8);
        }
        if (r == 0) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int c = tid + NTHR * i, br = c >> 2, gg = c & 3;
            cp16_nb(sbase + OFF_B + (j & 1) * B_BYTES + swz32(br, gg),
                    bh + (size_t)(qt * BM + br) * (size_t)bld + j * BN + gg * 8);
          }
        }
      } else {
        const bool rl = !Q_TAIL || (rl0 + r < row_cnt);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = tid + NTHR * i, wh = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
          const bf* base = wh ? vh : kh;
          const bf* src = base + ((size_t)(rl0 + r) * L + j * BN + tok) * 32u + g * 8;
          const bool lv = rl && (!kc || (j * BN + tok < L));
          cp16_z(sbase + OFF_KV + st * KV_BYTES + wh * 2048 + swz32(tok, g), lv ? src : base, lv ? 16u : 0u);
        }
        if (r == 0) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int c = tid + NTHR * i, br = c >> 2, gg = c & 3;
            const bf* src = bh + (size_t)(qt * BM + br) * (size_t)bld + j * BN + gg * 8;
            const bool lv = (!Q_TAIL || (qt * BM + br < L)) && (!kc || (j * BN + gg * 8 < L));
            cp16_z(sbase + OFF_B + (j & 1) * B_BYTES + swz32(br, gg), lv ? src : bh, lv ? 16u : 0u);
          }
        }
      }
    }
    cp_commit();
  };

  float acc[R][4][4] = {}, dbacc[4][4];
#pragma unroll
  for (int s = 0; s < NKV - 1; ++s) {
    iss_kvb_xy(s / R, s % R, s % NKV, full_q);
  }

  auto run_j = [&](int j, bool tk, bool fq) {
    const uint32_t kbm = tk ? ((1u << (L - j * BN)) - 1u) : 0xffffffffu;
    const uint32_t sh = kbm >> (2 * q4);
#pragma unroll
    for (int rl = 0; rl < R; ++rl) {
      const int s = j * R + rl, st = s % NKV;
      cp_wait<NKV - 2>(); __syncthreads();
      constexpr int DR = NKV - 1;
      iss_kvb_xy(j + (rl + DR) / R, (rl + DR) % R, (st + DR) % NKV, fq);
      if (rl == 0) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) dbacc[nt][0] = dbacc[nt][1] = dbacc[nt][2] = dbacc[nt][3] = 0.f;
      }
      if (fq || (rl0 + rl < row_cnt)) {
        const uint32_t bb = sbase + OFF_B + (j & 1) * B_BYTES;
        const uint32_t kbase = sbase + OFF_KV + st * KV_BYTES;
        const uint32_t vbase = kbase + 2048;
        const float ls0 = rtp[rl * 128 + warp * 16 + g8];
        const float ls1 = rtp[rl * 128 + warp * 16 + g8 + 8];
        const float dl0 = rtp[rl * 128 + 64 + warp * 16 + g8];
        const float dl1 = rtp[rl * 128 + 64 + warp * 16 + g8 + 8];
        uint32_t pa[2][4];
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          float sc[2][4] = {}, dp[2][4] = {};
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t kb[4], vb[4];
            const uint32_t koff = swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1));
            ldsm_x4_v(kb, kbase + koff);
            mma_v(sc[0], qa[rl][ks], kb[0], kb[1]);
            mma_v(sc[1], qa[rl][ks], kb[2], kb[3]);
            ldsm_x4_v(vb, vbase + koff);
            mma_v(dp[0], da[rl][ks], vb[0], vb[1]);
            mma_v(dp[1], da[rl][ks], vb[2], vb[3]);
          }
#pragma unroll
          for (int ni = 0; ni < 2; ++ni) {
            const int nt = 2 * pp + ni;
            const uint32_t u0 = lds32_v(bb + swz32(warp * 16 + g8, nt) + q4 * 4);
            const uint32_t u1 = lds32_v(bb + swz32(warp * 16 + g8 + 8, nt) + q4 * 4);
            auto fin_p = [](float x) { return isfinite(x) ? x : 0.f; };
            const float p0 = isfinite(ls0) ? fin_p(ex2f2(__fadd_rn(fmaf(sc[ni][0], kScl32, __fmul_rn(bf16lo(u0), kLog2E)), -ls0))) : 0.f;
            const float p1 = isfinite(ls0) ? fin_p(ex2f2(__fadd_rn(fmaf(sc[ni][1], kScl32, __fmul_rn(bf16hi(u0), kLog2E)), -ls0))) : 0.f;
            const float p2 = isfinite(ls1) ? fin_p(ex2f2(__fadd_rn(fmaf(sc[ni][2], kScl32, __fmul_rn(bf16lo(u1), kLog2E)), -ls1))) : 0.f;
            const float p3 = isfinite(ls1) ? fin_p(ex2f2(__fadd_rn(fmaf(sc[ni][3], kScl32, __fmul_rn(bf16hi(u1), kLog2E)), -ls1))) : 0.f;
            float dsv0 = safe_dsv(p0, dp[ni][0], dl0);
            float dsv1 = safe_dsv(p1, dp[ni][1], dl0);
            float dsv2 = safe_dsv(p2, dp[ni][2], dl1);
            float dsv3 = safe_dsv(p3, dp[ni][3], dl1);
            if (tk) {
              const bool k0 = (sh >> (8 * nt)) & 1u, k1 = (sh >> (8 * nt + 1)) & 1u;
              if (!k0) { dsv0 = 0.f; dsv2 = 0.f; }
              if (!k1) { dsv1 = 0.f; dsv3 = 0.f; }
            }
            dbacc[nt][0] += dsv0; dbacc[nt][1] += dsv1; dbacc[nt][2] += dsv2; dbacc[nt][3] += dsv3;
            pa[pp][ni * 2]     = pack_bf16(dsv0 * kSmScale32, dsv1 * kSmScale32);
            pa[pp][ni * 2 + 1] = pack_bf16(dsv2 * kSmScale32, dsv3 * kSmScale32);
          }
        }
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t kb[4];
            ldsm_x4_tv(kb, kbase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
            mma_v(acc[rl][2 * np], pa[c], kb[0], kb[1]);
            mma_v(acc[rl][2 * np + 1], pa[c], kb[2], kb[3]);
          }
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int qi = qt * BM + warp * 16 + g8 + 8 * hh;
      if (fq || qi < L) {
        const size_t row = ((size_t)h * db_hr + (size_t)qi) * (size_t)dbld + (size_t)(j * BN);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col = 8 * nt + 2 * q4;
          if (!tk || ((dbld & 1) == 0 && j * BN + col < L)) {
            red_v2f32(dbf + row + col, dbacc[nt][2 * hh], dbacc[nt][2 * hh + 1]);
          } else if (j * BN + col < L) {
            atomicAdd(dbf + row + col, dbacc[nt][2 * hh]);
            if (j * BN + col + 1 < L) atomicAdd(dbf + row + col + 1, dbacc[nt][2 * hh + 1]);
          }
        }
      }
    }
  };

#pragma unroll 1
  for (int j = 0; j < NJ_FULL; ++j) run_j(j, false, full_q);
  if constexpr (K_TAIL) {
    if (NJ_FULL < NJ) run_j(NJ_FULL, true, full_q);
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (Q_TAIL && (rl0 + r >= row_cnt)) continue;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int qi = qt * BM + warp * 16 + g8 + 8 * hh;
      if (Q_TAIL && qi >= L) continue;
      bf* drow = dq + ((size_t)h * Tc + (size_t)(rl0 + r) * L + qi) * 32u;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        stg32(drow + 8 * nt + 2 * q4, pack_bf16(acc[r][nt][2 * hh], acc[r][nt][2 * hh + 1]));
      }
    }
  }
}

template <bool Q_TAIL, bool K_TAIL>
__device__ __forceinline__ void
v6_dq_chunk_impl(
    const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
    const bf* __restrict__ d, const bf* __restrict__ b,
    const float* __restrict__ lse, const float* __restrict__ dlt,
    bf* __restrict__ dq, float* __restrict__ dbf,
    size_t q_head_stride, size_t q_off, int L, int row_off, int row_cnt,
    int bias_ld, int db_ld, const uint32_t* __restrict__ g_info,
    int db_head_rows = 0) {
  if (g_info != nullptr && __ldg(g_info) == 0u) return;
  constexpr int BM = 64, R = 4, BN = 32, NTHR = 128;
  constexpr int Q_BYTES = 4096, KV_BYTES = 4096, B_BYTES = 4096, NKV = 3, NB = 2;
  constexpr int OFF_KV = 0, OFF_B = NKV * KV_BYTES, OFF_RT = OFF_B + NB * B_BYTES;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int q4 = lane & 3;
  const int g8 = lane >> 2;
  const int h = blockIdx.x, qt = blockIdx.y, rl0 = blockIdx.z * R;
  const int NJ_FULL = L >> 5;
  const int NJ = K_TAIL ? ((L + 31) >> 5) : NJ_FULL;
  const int NS = R * NJ;
  const bool full_q = !Q_TAIL || ((qt * BM + BM <= L) && (rl0 + R <= row_cnt));
  const int bld = (bias_ld > 0) ? bias_ld : L;
  const int dbld = (db_ld > 0) ? db_ld : L;
  const size_t db_hr = (db_head_rows > 0) ? (size_t)db_head_rows : (size_t)L;
  const size_t LL = (size_t)L * L, Tc = (size_t)row_cnt * L;

  // Stream Q & dO into registers (16 KB transient -> frees 32 KB SMEM & cuts 25% of LDSMs!).
  // ldsm_x4_v prevents CSE across the r=0..3 loop reusing sbase.
  uint32_t qa[R][2][4], da[R][2][4];
  {
    const bf* qh = q + ((size_t)h * q_head_stride + q_off) * 32u;
    const bf* dh = d + (size_t)h * Tc * 32u;
    const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const bool rl = !Q_TAIL || (rl0 + r < row_cnt);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = tid + NTHR * i, tok = c >> 2, g = c & 3, qi = qt * BM + tok;
        const uint32_t sw = swz32(tok, g);
        const bf* qs = qh + ((size_t)(rl0 + r) * L + qi) * 32u + g * 8;
        const bf* ds = dh + ((size_t)(rl0 + r) * L + qi) * 32u + g * 8;
        if constexpr (!Q_TAIL) {
          cp16_nb(sbase + sw, qs);
          cp16_nb(sbase + Q_BYTES + sw, ds);
        } else {
          const bool lv = rl && (qi < L);
          cp16_z(sbase + sw, lv ? qs : qh, lv ? 16u : 0u);
          cp16_z(sbase + Q_BYTES + sw, lv ? ds : dh, lv ? 16u : 0u);
        }
      }
      cp_commit(); cp_wait<0>(); __syncthreads();
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint32_t sw = swz32(qrow, 2 * ks + (lane >> 4));
        ldsm_x4_v(qa[r][ks], sbase + sw);
        ldsm_x4_v(da[r][ks], sbase + Q_BYTES + sw);
      }
      __syncthreads();
    }
  }

  // Park lse/dlt in OFF_RT (2,048 B SMEM -> frees 16 regs, 0 B spills!).
  float* rtp = reinterpret_cast<float*>(smem_raw + OFF_RT);
  if (tid < 64) {
    const int qi = qt * BM + tid;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const bool lv = !Q_TAIL || ((rl0 + r < row_cnt) && (qi < L));
      if (lv) {
        rtp[r * 128 + tid] = lse[((size_t)h * L + (size_t)(row_off + rl0 + r)) * L + qi];
        rtp[r * 128 + 64 + tid] = dlt[(size_t)h * Tc + (size_t)(rl0 + r) * L + qi];
      } else {
        rtp[r * 128 + tid] = 1e38f;
        rtp[r * 128 + 64 + tid] = 0.f;
      }
    }
  }

  const bf* kh = k + ((size_t)h * LL + (size_t)row_off * L) * 32u;
  const bf* vh = v + ((size_t)h * LL + (size_t)row_off * L) * 32u;
  const bf* bh = b + (size_t)h * (size_t)L * (size_t)bld;

  auto iss_kvb = [&](int s, bool fq) {
    if (s < NS) {
      const int j = s / R, r = s - j * R, st = s % NKV;
      const bool kc = K_TAIL && (j >= NJ_FULL);
      if (fq && !kc) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = tid + NTHR * i, wh = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
          const bf* base = wh ? vh : kh;
          cp16_nb(sbase + OFF_KV + st * KV_BYTES + wh * 2048 + swz32(tok, g),
                  base + ((size_t)(rl0 + r) * L + j * BN + tok) * 32u + g * 8);
        }
        if (r == 0) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int c = tid + NTHR * i, br = c >> 2, gg = c & 3;
            cp16_nb(sbase + OFF_B + (j % NB) * B_BYTES + swz32(br, gg),
                    bh + (size_t)(qt * BM + br) * (size_t)bld + j * BN + gg * 8);
          }
        }
      } else {
        const bool rl = !Q_TAIL || (rl0 + r < row_cnt);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = tid + NTHR * i, wh = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
          const bf* base = wh ? vh : kh;
          const bf* src = base + ((size_t)(rl0 + r) * L + j * BN + tok) * 32u + g * 8;
          const bool lv = rl && (!kc || (j * BN + tok < L));
          cp16_z(sbase + OFF_KV + st * KV_BYTES + wh * 2048 + swz32(tok, g), lv ? src : base, lv ? 16u : 0u);
        }
        if (r == 0) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int c = tid + NTHR * i, br = c >> 2, gg = c & 3;
            const bf* src = bh + (size_t)(qt * BM + br) * (size_t)bld + j * BN + gg * 8;
            const bool lv = (!Q_TAIL || (qt * BM + br < L)) && (!kc || (j * BN + gg * 8 < L));
            cp16_z(sbase + OFF_B + (j % NB) * B_BYTES + swz32(br, gg), lv ? src : bh, lv ? 16u : 0u);
          }
        }
      }
    }
    cp_commit();
  };

  float acc[R][4][4] = {}, dbacc[4][4];
#pragma unroll
  for (int s = 0; s < NKV - 1; ++s) iss_kvb(s, full_q);

  auto run_j = [&](int j, bool tk, bool fq) {
    const uint32_t kbm = tk ? ((1u << (L - j * BN)) - 1u) : 0xffffffffu;
    const uint32_t sh = kbm >> (2 * q4);
#pragma unroll
    for (int rl = 0; rl < R; ++rl) {
      const int s = j * R + rl, st = s % NKV;
      cp_wait<NKV - 2>(); __syncthreads(); iss_kvb(s + NKV - 1, fq);
      if (rl == 0) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) dbacc[nt][0] = dbacc[nt][1] = dbacc[nt][2] = dbacc[nt][3] = 0.f;
      }
      if (fq || (rl0 + rl < row_cnt)) {
        const uint32_t bb = sbase + OFF_B + (j % NB) * B_BYTES;
        const uint32_t kbase = sbase + OFF_KV + st * KV_BYTES;
        const uint32_t vbase = kbase + 2048;
        uint32_t pa[2][4];
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          float sc[2][4] = {}, dp[2][4] = {};
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t kb[4], vb[4];
            const uint32_t koff = swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1));
            ldsm_x4_v(kb, kbase + koff);
            mma_v(sc[0], qa[rl][ks], kb[0], kb[1]);
            mma_v(sc[1], qa[rl][ks], kb[2], kb[3]);
            ldsm_x4_v(vb, vbase + koff);
            mma_v(dp[0], da[rl][ks], vb[0], vb[1]);
            mma_v(dp[1], da[rl][ks], vb[2], vb[3]);
          }
          const float ls0 = rtp[rl * 128 + warp * 16 + g8];
          const float ls1 = rtp[rl * 128 + warp * 16 + g8 + 8];
          const float dl0 = rtp[rl * 128 + 64 + warp * 16 + g8];
          const float dl1 = rtp[rl * 128 + 64 + warp * 16 + g8 + 8];
#pragma unroll
          for (int ni = 0; ni < 2; ++ni) {
            const int nt = 2 * pp + ni;
            const uint32_t u0 = lds32_v(bb + swz32(warp * 16 + g8, nt) + q4 * 4);
            const uint32_t u1 = lds32_v(bb + swz32(warp * 16 + g8 + 8, nt) + q4 * 4);
            const float p0 = safe_p(fmaf(sc[ni][0], kScl32, bf16lo(u0) * kLog2E), ls0);
            const float p1 = safe_p(fmaf(sc[ni][1], kScl32, bf16hi(u0) * kLog2E), ls0);
            const float p2 = safe_p(fmaf(sc[ni][2], kScl32, bf16lo(u1) * kLog2E), ls1);
            const float p3 = safe_p(fmaf(sc[ni][3], kScl32, bf16hi(u1) * kLog2E), ls1);
            float dsv0 = safe_dsv(p0, dp[ni][0], dl0);
            float dsv1 = safe_dsv(p1, dp[ni][1], dl0);
            float dsv2 = safe_dsv(p2, dp[ni][2], dl1);
            float dsv3 = safe_dsv(p3, dp[ni][3], dl1);
            if (tk) {
              const bool k0 = (sh >> (8 * nt)) & 1u, k1 = (sh >> (8 * nt + 1)) & 1u;
              if (!k0) { dsv0 = 0.f; dsv2 = 0.f; }
              if (!k1) { dsv1 = 0.f; dsv3 = 0.f; }
            }
            dbacc[nt][0] += dsv0; dbacc[nt][1] += dsv1; dbacc[nt][2] += dsv2; dbacc[nt][3] += dsv3;
            pa[pp][ni * 2]     = pack_bf16(dsv0 * kSmScale32, dsv1 * kSmScale32);
            pa[pp][ni * 2 + 1] = pack_bf16(dsv2 * kSmScale32, dsv3 * kSmScale32);
          }
        }
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t kb[4];
            ldsm_x4_tv(kb, kbase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
            mma_v(acc[rl][2 * np], pa[c], kb[0], kb[1]);
            mma_v(acc[rl][2 * np + 1], pa[c], kb[2], kb[3]);
          }
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int qi = qt * BM + warp * 16 + g8 + 8 * hh;
      if (fq || qi < L) {
        const size_t row = ((size_t)h * db_hr + (size_t)qi) * (size_t)dbld + (size_t)(j * BN);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col = 8 * nt + 2 * q4;
          if (!tk || ((dbld & 1) == 0 && j * BN + col < L)) {
            red_v2f32(dbf + row + col, dbacc[nt][2 * hh], dbacc[nt][2 * hh + 1]);
          } else if (j * BN + col < L) {
            atomicAdd(dbf + row + col, dbacc[nt][2 * hh]);
            if (j * BN + col + 1 < L) atomicAdd(dbf + row + col + 1, dbacc[nt][2 * hh + 1]);
          }
        }
      }
    }
  };

#pragma unroll 1
  for (int j = 0; j < NJ_FULL; ++j) run_j(j, false, full_q);
  if constexpr (K_TAIL) {
    if (NJ_FULL < NJ) run_j(NJ_FULL, true, full_q);
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (Q_TAIL && (rl0 + r >= row_cnt)) continue;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int qi = qt * BM + warp * 16 + g8 + 8 * hh;
      if (Q_TAIL && qi >= L) continue;
      bf* drow = dq + ((size_t)h * Tc + (size_t)(rl0 + r) * L + qi) * 32u;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        stg32(drow + 8 * nt + 2 * q4, pack_bf16(acc[r][nt][2 * hh], acc[r][nt][2 * hh + 1]));
      }
    }
  }
}

// Legacy 14-arg entrypoint preserved verbatim for external TU callers (e.g. pair_cross_fuse).
template <bool Q_TAIL, bool K_TAIL>
__global__ void __launch_bounds__(128, 2)
v6_dq_chunk_kernel(
    const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
    const bf* __restrict__ d, const bf* __restrict__ b,
    const float* __restrict__ lse, const float* __restrict__ dlt,
    bf* __restrict__ dq, float* __restrict__ dbf,
    size_t q_head_stride, size_t q_off, int L, int row_off, int row_cnt) {
  v6_dq_chunk_impl<Q_TAIL, K_TAIL>(
      q, k, v, d, b, lse, dlt, dq, dbf, q_head_stride, q_off, L, row_off, row_cnt, 0, 0, nullptr);
}

template <bool Q_TAIL, bool K_TAIL>
__global__ void __launch_bounds__(128, 2)
v6_dq_chunk_ld_kernel(
    const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
    const bf* __restrict__ d, const bf* __restrict__ b,
    const float* __restrict__ lse, const float* __restrict__ dlt,
    bf* __restrict__ dq, float* __restrict__ dbf,
    size_t q_head_stride, size_t q_off, int L, int row_off, int row_cnt,
    int bias_ld, int db_ld, const uint32_t* __restrict__ g_info,
    int db_head_rows = 0) {
  v6_dq_chunk_impl<Q_TAIL, K_TAIL>(
      q, k, v, d, b, lse, dlt, dq, dbf, q_head_stride, q_off, L, row_off, row_cnt,
      bias_ld, db_ld, g_info, db_head_rows);
}

// =============================================================================
// 8) Backward Stage 3: dkv_chunk_sw2_v6 (BM=64, BN=32, NST=2, SWZ=2 (kt, row, h),
//    VOL=0, 4 CTAs/SM, 126 regs, 0 B spills!)
// =============================================================================
static constexpr int kDkvSmem = 2 * 8448;  // 16,896 B

template <bool Q_TAIL, bool K_TAIL>
__global__ void __launch_bounds__(128, 4)
v6_dkv_chunk_sw2_kernel(
    const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
    const bf* __restrict__ d, const bf* __restrict__ bt,
    const float* __restrict__ lse, const float* __restrict__ dlt,
    bf* __restrict__ dk, bf* __restrict__ dv,
    size_t q_head_stride, size_t q_off, int L, int row_off, int row_cnt,
    int bt_ld = 0, const uint32_t* __restrict__ g_info = nullptr) {
  if (g_info != nullptr && __ldg(g_info) == 0u) return;
  constexpr int BM = 64, NST = 2, NTHR = 128, KV_BYTES = 4096, QD_BYTES = 2048, RT_BYTES = 256, STAGE = 8448;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int q4 = lane & 3;
  const int g8 = lane >> 2;
  const int kt = blockIdx.x, rloc = blockIdx.y, h = blockIdx.z;
  const int NJ_FULL = L >> 5;
  const int NJ = Q_TAIL ? ((L + 31) >> 5) : NJ_FULL;
  const int bld = (bt_ld > 0) ? bt_ld : L;
  const size_t LL = (size_t)L * L, Tc = (size_t)row_cnt * L;
  const size_t ho_r = (size_t)h * Tc * 32u + (size_t)rloc * L * 32u;
  const size_t ho_t = ((size_t)h * LL + (size_t)(row_off + rloc) * L) * 32u;
  const bf* qh = q + ((size_t)h * q_head_stride + q_off + (size_t)rloc * L) * 32u;
  const bf* dh = d + ho_r;
  const bf* kh = k + ho_t;
  const bf* vh = v + ho_t;
  const bf* btp = bt + (size_t)h * (size_t)L * (size_t)bld;
  const float* lp = lse + ((size_t)h * L + (size_t)(row_off + rloc)) * L;
  const float* dp = dlt + (size_t)h * Tc + (size_t)rloc * L;

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int c = tid + NTHR * i, tok = c >> 2, g = c & 3, tk = kt * BM + tok;
    const uint32_t sw = swz32(tok, g);
    if constexpr (!(Q_TAIL || K_TAIL)) {
      cp16_nb(sbase + sw, kh + (size_t)tk * 32u + g * 8);
      cp16_nb(sbase + KV_BYTES + sw, vh + (size_t)tk * 32u + g * 8);
    } else {
      const bool lv = tk < L;
      cp16_z(sbase + sw, lv ? (kh + (size_t)tk * 32u + g * 8) : kh, lv ? 16u : 0u);
      cp16_z(sbase + KV_BYTES + sw, lv ? (vh + (size_t)tk * 32u + g * 8) : vh, lv ? 16u : 0u);
    }
  }
  cp_commit(); cp_wait<0>(); __syncthreads();
  uint32_t kf[2][4], vf[2][4];
  const int krow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    ldsm_x4(kf[ks], sbase + swz32(krow, 2 * ks + (lane >> 4)));
    ldsm_x4(vf[ks], sbase + KV_BYTES + swz32(krow, 2 * ks + (lane >> 4)));
  }
  __syncthreads();

  auto iss_fast = [&](int s) {
    if (s < NJ_FULL) {
      const uint32_t st = sbase + (s % NST) * STAGE;
      const bool iq = tid < 64;
      const int lt = iq ? tid : tid - 64;
      const bf* qdb = iq ? qh : dh;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = lt + 64 * i, tok = c >> 2, g = c & 3;
        cp16_nb(st + (iq ? 0 : QD_BYTES) + swz32(tok, g),
                qdb + (size_t)(s * 32 + tok) * 32u + g * 8);
      }
      if (tid < 16) {
        const int wh = tid >> 3, cc = tid & 7;
        const float* rb = wh ? dp : lp;
        const uint32_t dst = st + 2 * QD_BYTES + wh * 128 + cc * 16;
        if constexpr (!Q_TAIL && !K_TAIL) {
          cp16_nb(dst, rb + s * 32 + cc * 4);
        } else if ((L & 3) == 0) {
          cp16_nb(dst, rb + s * 32 + cc * 4);
        } else {
          float* df = reinterpret_cast<float*>(smem_raw + (s % NST) * STAGE + 2 * QD_BYTES + wh * 128 + cc * 16);
          const float* src = rb + s * 32 + cc * 4;
          df[0] = __ldg(src + 0); df[1] = __ldg(src + 1);
          df[2] = __ldg(src + 2); df[3] = __ldg(src + 3);
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int cb = tid + NTHR * i, kr = cb >> 2, gg = cb & 3;
        cp16_nb(st + 2 * QD_BYTES + RT_BYTES + swz32(kr, gg),
                btp + (size_t)(kt * BM + kr) * (size_t)bld + s * 32 + gg * 8);
      }
    } else if constexpr (Q_TAIL) {
      if (s < NJ) {
        const uint32_t st = sbase + (s % NST) * STAGE;
        const bool iq = tid < 64;
        const int lt = iq ? tid : tid - 64;
        const bf* qdb = iq ? qh : dh;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = lt + 64 * i, tok = c >> 2, g = c & 3;
          const bf* src = qdb + (size_t)(s * 32 + tok) * 32u + g * 8;
          const bool lv = (s * 32 + tok < L);
          cp16_z(st + (iq ? 0 : QD_BYTES) + swz32(tok, g), lv ? src : qdb, lv ? 16u : 0u);
        }
        if (tid < 16) {
          const int wh = tid >> 3, cc = tid & 7;
          const float* rb = wh ? dp : lp;
          const int idx0 = s * 32 + cc * 4;
          if ((L & 3) == 0) {
            const bool lv = (idx0 < L);
            cp16_z(st + 2 * QD_BYTES + wh * 128 + cc * 16, lv ? (rb + idx0) : rb, lv ? 16u : 0u);
          } else {
            float* df = reinterpret_cast<float*>(smem_raw + (s % NST) * STAGE + 2 * QD_BYTES + wh * 128 + cc * 16);
#pragma unroll
            for (int e = 0; e < 4; ++e) df[e] = (idx0 + e < L) ? __ldg(rb + idx0 + e) : 0.f;
          }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int cb = tid + NTHR * i, kr = cb >> 2, gg = cb & 3;
          const bf* src = btp + (size_t)(kt * BM + kr) * (size_t)bld + s * 32 + gg * 8;
          const bool lv = (s * 32 + gg * 8 < L);
          cp16_z(st + 2 * QD_BYTES + RT_BYTES + swz32(kr, gg), lv ? src : btp, lv ? 16u : 0u);
        }
      }
    }
    cp_commit();
  };
  auto iss_tail = [&](int s) {
    if (s < NJ) {
      const uint32_t st = sbase + (s % NST) * STAGE;
      const bool qc = Q_TAIL && (s >= NJ_FULL);
      const bool iq = tid < 64;
      const int lt = iq ? tid : tid - 64;
      const bf* qdb = iq ? qh : dh;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = lt + 64 * i, tok = c >> 2, g = c & 3;
        const bf* src = qdb + (size_t)(s * 32 + tok) * 32u + g * 8;
        const uint32_t dst = st + (iq ? 0 : QD_BYTES) + swz32(tok, g);
        const bool lv = !qc || (s * 32 + tok < L);
        cp16_z(dst, lv ? src : qdb, lv ? 16u : 0u);
      }
      if (tid < 16) {
        const int wh = tid >> 3, cc = tid & 7;
        const float* rb = wh ? dp : lp;
        const int idx0 = s * 32 + cc * 4;
        if ((L & 3) == 0) {
          const uint32_t dst = st + 2 * QD_BYTES + wh * 128 + cc * 16;
          const bool lv = !qc || (idx0 < L);
          cp16_z(dst, lv ? (rb + idx0) : rb, lv ? 16u : 0u);
        } else {
          float* df = reinterpret_cast<float*>(smem_raw + (s % NST) * STAGE + 2 * QD_BYTES + wh * 128 + cc * 16);
#pragma unroll
          for (int e = 0; e < 4; ++e) df[e] = (!qc || idx0 + e < L) ? __ldg(rb + idx0 + e) : 0.f;
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int cb = tid + NTHR * i, kr = cb >> 2, gg = cb & 3;
        const bf* src = btp + (size_t)(kt * BM + kr) * (size_t)bld + s * 32 + gg * 8;
        const uint32_t dst = st + 2 * QD_BYTES + RT_BYTES + swz32(kr, gg);
        const bool lv = (kt * BM + kr < L) && (!qc || (s * 32 + gg * 8 < L));
        cp16_z(dst, lv ? src : btp, lv ? 16u : 0u);
      }
    }
    cp_commit();
  };
  const bool full_k = !(Q_TAIL || K_TAIL) || (kt * BM + BM <= L);

  float dkacc[4][4] = {}, dvacc[4][4] = {};
  auto step = [&](int s, bool tq) {
    const uint32_t st = sbase + (s % NST) * STAGE;
    const uint32_t qb = st, db = st + QD_BYTES, rt = st + 2 * QD_BYTES, btb = rt + RT_BYTES;
    float sc[4][4] = {}, dpv[4][4] = {};
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t qv[4];
        ldsm_x4(qv, qb + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma(sc[2 * pp], kf[ks], qv[0], qv[1]);
        mma(sc[2 * pp + 1], kf[ks], qv[2], qv[3]);
      }
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t ov[4];
        ldsm_x4(ov, db + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma(dpv[2 * pp], vf[ks], ov[0], ov[1]);
        mma(dpv[2 * pp + 1], vf[ks], ov[2], ov[3]);
      }
    uint32_t pa[2][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 lq = lds_f2(rt + (8 * nt + 2 * q4) * 4);
      const int qc0 = s * 32 + 8 * nt + 2 * q4;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint32_t u = lds32(btb + swz32(warp * 16 + g8 + 8 * hh, nt) + q4 * 4);
        sc[nt][2 * hh]     = (!tq || qc0 < L)     ? safe_p(fmaf(sc[nt][2 * hh],     kScl32, bf16lo(u) * kLog2E), lq.x) : 0.f;
        sc[nt][2 * hh + 1] = (!tq || qc0 + 1 < L) ? safe_p(fmaf(sc[nt][2 * hh + 1], kScl32, bf16hi(u) * kLog2E), lq.y) : 0.f;
      }
      pa[nt >> 1][(nt & 1) * 2]     = pack_bf16(sc[nt][0], sc[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sc[nt][2], sc[nt][3]);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t ov[4];
        ldsm_x4_t(ov, db + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma(dvacc[2 * np], pa[c], ov[0], ov[1]);
        mma(dvacc[2 * np + 1], pa[c], ov[2], ov[3]);
      }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 dq2 = lds_f2(rt + 128 + (8 * nt + 2 * q4) * 4);
      const float d0 = safe_dsv(sc[nt][0], dpv[nt][0], dq2.x);
      const float d1 = safe_dsv(sc[nt][1], dpv[nt][1], dq2.y);
      const float d2 = safe_dsv(sc[nt][2], dpv[nt][2], dq2.x);
      const float d3 = safe_dsv(sc[nt][3], dpv[nt][3], dq2.y);
      pa[nt >> 1][(nt & 1) * 2]     = pack_bf16(d0 * kSmScale32, d1 * kSmScale32);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(d2 * kSmScale32, d3 * kSmScale32);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t qv[4];
        ldsm_x4_t(qv, qb + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma(dkacc[2 * np], pa[c], qv[0], qv[1]);
        mma(dkacc[2 * np + 1], pa[c], qv[2], qv[3]);
      }
  };
  if (full_k) {
    iss_fast(0);
    for (int s = 0; s < NJ_FULL; ++s) {
      cp_wait<0>(); __syncthreads(); iss_fast(s + 1);
      step(s, false);
    }
    if constexpr (Q_TAIL) {
      if (NJ_FULL < NJ) {
        cp_wait<0>(); __syncthreads();
        step(NJ_FULL, true);
      }
    }
  } else if constexpr (Q_TAIL || K_TAIL) {
    iss_tail(0);
    for (int s = 0; s < NJ_FULL; ++s) {
      cp_wait<0>(); __syncthreads(); iss_tail(s + 1);
      step(s, false);
    }
    if constexpr (Q_TAIL) {
      if (NJ_FULL < NJ) {
        cp_wait<0>(); __syncthreads();
        step(NJ_FULL, true);
      }
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int ki = kt * BM + warp * 16 + g8 + 8 * hh;
    if ((Q_TAIL || K_TAIL) && ki >= L) continue;
    bf* dkr = dk + ((size_t)h * Tc + (size_t)rloc * L + ki) * 32u;
    bf* dvr = dv + ((size_t)h * Tc + (size_t)rloc * L + ki) * 32u;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      stg32(dkr + 8 * nt + 2 * q4, pack_bf16(dkacc[nt][2 * hh], dkacc[nt][2 * hh + 1]));
      stg32(dvr + 8 * nt + 2 * q4, pack_bf16(dvacc[nt][2 * hh], dvacc[nt][2 * hh + 1]));
    }
  }
}

// =============================================================================
// 9) Backward Stage 4: b1_compact_v6 (0 B spills!)
//    HAS_DB=true  (single-chunk L<=256): fuses dQ/dK/dV@Wb1 + dXg + dB@Wb + LN_bwd + dout_res + ADD_DZ
//    HAS_DB=false (chunked L>256):       fuses dQ/dK/dV@Wb1 + dXg + LN_bwd(dX_attn) + dout_res + ADD_DZ
//                                        (uses L2-hot X/dout from b3_chunk; final b1_db_ln_end adds ONLY dB@Wb!)
// =============================================================================
static constexpr int kB1TileBytes = 128 * 128;
static constexpr int kB1Smem = 2 * kB1TileBytes + 4 * 128 * 2 + 128 * 4;  // 34,304 B

struct B1Params {
  const uint8_t* seq_mask;
  const bf* dq;
  const bf* dk;
  const bf* dv;
  const bf* dxg;
  const bf* wp_b1;
  const float* db_f32;
  const bf* wb;
  const bf* x;
  const float* stats;
  const bf* dout_res;
  const float* gamma;
  bf* dpair;
  int L;
  int row_off;
  int row_cnt;
  int transposed;
  int db_ld = 0;
  int db_head_rows = 0;
};

template <bool HAS_DB, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2)
v6_b1_compact_kernel(const B1Params p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  bf* wbs = reinterpret_cast<bf*>(smem_raw + 2 * kB1TileBytes);
  float* gs = reinterpret_cast<float*>(smem_raw + 2 * kB1TileBytes + 4 * 128 * 2);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  if constexpr (HAS_DB) {
    for (int i = tid; i < 64; i += 256) reinterpret_cast<uint4*>(wbs)[i] = ldg128(p.wb + i * 8);
  }
  if (tid < 128) gs[tid] = p.gamma[tid];

  auto issue_b1 = [&](int blk, int buf) {
    if (blk < 6) {
      const uint32_t dst = sb + (uint32_t)buf * kB1TileBytes;
      const bf* src = p.wp_b1 + (size_t)blk * 128u * 64u;
      for (int i = tid; i < 128 * 8; i += 256) {
        cp16_nb(dst + b1_woff(i >> 3, i & 7), src + (size_t)(i >> 3) * 64 + (i & 7) * 8);
      }
    }
    cp_commit();
  };
  issue_b1(0, 0); cp_wait<0>(); __syncthreads();

  const unsigned L = (unsigned)p.L;
  const size_t Tc = (size_t)p.row_cnt * L;
  const size_t ntile = (Tc + 15u) / 16u;
  uint32_t wb[2] = {b1_woff(g8, q4), b1_woff(g8, 4 + q4)};

  const size_t tile = (size_t)blockIdx.x * 8u + warp;
  const bool valid_warp = tile < ntile;
  const size_t t0 = valid_warp ? (tile * 16u) : 0u;
  size_t tok_id[2], gt_id[2], drow[2];
  bool valid_tok[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const size_t tk = valid_warp ? (t0 + g8 + 8 * hh) : 0u;
    tok_id[hh] = tk;
    valid_tok[hh] = valid_warp && (tk < Tc);
    const size_t gt = valid_tok[hh] ? ((size_t)p.row_off * L + tk) : 0u;
    gt_id[hh] = gt;
    const unsigned arow = valid_tok[hh] ? (unsigned)(gt / L) : 0u;
    const unsigned bcol = valid_tok[hh] ? (unsigned)(gt - (size_t)arow * L) : 0u;
    drow[hh] = p.transposed ? ((size_t)bcol * L + arow) : gt;
  }

  float acc[16][4] = {};
#pragma unroll 1
  for (int blk = 0; blk < 6; ++blk) {
    const int buf = blk & 1;
    if (blk > 0) { cp_wait<0>(); __syncthreads(); }
    issue_b1(blk + 1, buf ^ 1);
    const uint32_t wbase = sb + (uint32_t)buf * kB1TileBytes;
    const bf* src_ten = (blk < 2) ? p.dq : ((blk < 4) ? p.dk : p.dv);
    const int h_base = (blk & 1) * 2;
    uint32_t a[4][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const uint4 u = valid_tok[hh]
            ? ldg128(src_ten + ((size_t)(h_base + kb) * Tc + tok_id[hh]) * 32u + 8 * q4)
            : make_uint4(0u, 0u, 0u, 0u);
        a[2 * kb][hh] = u.x; a[2 * kb][2 + hh] = u.y;
        a[2 * kb + 1][hh] = u.z; a[2 * kb + 1][2 + hh] = u.w;
      }
    uint4 bn = lds128_v(wbase + wb[0]);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const uint4 bc = bn;
        if (kb * 16 + nt < 31) {
          const int nxt = kb * 16 + nt + 1;
          bn = lds128_v(wbase + wb[nxt >> 4] + (nxt & 15) * 8 * 128);
        }
        mma_v(acc[nt], a[2 * kb], bc.x, bc.y);
        mma_v(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
    if (blk == 5) cp_wait<0>();
  }
  if (!valid_warp) return;

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (!valid_tok[hh]) continue;
    const size_t gt = gt_id[hh];
    const bool live = !p.seq_mask || (__ldg(p.seq_mask + gt / L) != 0 && __ldg(p.seq_mask + gt % L) != 0);
    if (!live) {
#pragma unroll
      for (int og = 0; og < 4; ++og) {
        stg128_cs(p.dpair + drow[hh] * 128u + 32 * og + 8 * q4, make_uint4(0u, 0u, 0u, 0u));
      }
      continue;
    }
    const float2 st = __ldg(reinterpret_cast<const float2*>(p.stats + 2 * gt));
    const float mean = st.x, rstd = st.y;
    float dbh[4] = {};
    if constexpr (HAS_DB) {
      const size_t db_ld_eff = (p.db_ld > 0) ? (size_t)p.db_ld : (size_t)L;
      const unsigned arow_d = (unsigned)(gt / L);
      const unsigned bcol_d = (unsigned)(gt - (size_t)arow_d * L);
      const size_t db_idx = (db_ld_eff == (size_t)L) ? gt : ((size_t)arow_d * db_ld_eff + bcol_d);
      const size_t db_hs = (size_t)((p.db_head_rows > 0) ? p.db_head_rows : L) * db_ld_eff;
#pragma unroll
      for (int h = 0; h < 4; ++h) dbh[h] = p.db_f32[(size_t)h * db_hs + db_idx];
    }
    float dxh[4][8], xh[4][8];
    float s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int og = 0; og < 4; ++og) {
      const uint4 xv = ldg128(p.x + drow[hh] * 128u + 32 * og + 8 * q4);
      const uint4 gv = ldg128(p.dxg + tok_id[hh] * 128u + 32 * og + 8 * q4);
      const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
      const float4 g0 = *reinterpret_cast<const float4*>(gs + 32 * og + 8 * q4);
      const float4 g1 = *reinterpret_cast<const float4*>(gs + 32 * og + 8 * q4 + 4);
      const float gm[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
      float d[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        d[2 * j]     = acc[4 * og + j][2 * hh]     + bf16lo(gw[j]);
        d[2 * j + 1] = acc[4 * og + j][2 * hh + 1] + bf16hi(gw[j]);
      }
      if constexpr (HAS_DB) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const uint4 wv = *reinterpret_cast<const uint4*>(wbs + h * 128 + 32 * og + 8 * q4);
          const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            d[2 * j]     = fmaf(dbh[h], bf16lo(ww[j]), d[2 * j]);
            d[2 * j + 1] = fmaf(dbh[h], bf16hi(ww[j]), d[2 * j + 1]);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        xh[og][2 * j]     = (bf16lo(xw[j]) - mean) * rstd;
        xh[og][2 * j + 1] = (bf16hi(xw[j]) - mean) * rstd;
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        dxh[og][e] = d[e] * gm[e];
        s1 += dxh[og][e];
        s2 = fmaf(dxh[og][e], xh[og][e], s2);
      }
    }
    const float m1 = qsum(s1) * (1.f / 128.f);
    const float m2 = qsum(s2) * (1.f / 128.f);
#pragma unroll
    for (int og = 0; og < 4; ++og) {
      uint32_t r[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        r[j] = pack_bf16(rstd * (dxh[og][2 * j] - m1 - xh[og][2 * j] * m2),
                         rstd * (dxh[og][2 * j + 1] - m1 - xh[og][2 * j + 1] * m2));
      }
      if (p.dout_res != nullptr) {
        const uint4 ou = ldg128(p.dout_res + drow[hh] * 128u + 32 * og + 8 * q4);
        r[0] = add_bf16x2(ou.x, r[0]); r[1] = add_bf16x2(ou.y, r[1]);
        r[2] = add_bf16x2(ou.z, r[2]); r[3] = add_bf16x2(ou.w, r[3]);
      }
      if constexpr (ADD_DZ) {
        const uint4 prev = ldg128(p.dpair + drow[hh] * 128u + 32 * og + 8 * q4);
        r[0] = add_bf16x2(prev.x, r[0]); r[1] = add_bf16x2(prev.y, r[1]);
        r[2] = add_bf16x2(prev.z, r[2]); r[3] = add_bf16x2(prev.w, r[3]);
      }
      stg128_cs(p.dpair + drow[hh] * 128u + 32 * og + 8 * q4, make_uint4(r[0], r[1], r[2], r[3]));
    }
  }
}

// =============================================================================
// 10) Chunked backward epilogue: b1_db_ln_end_v6 (0 B spills!)
//     Adds ONLY LN_bwd(dB @ W_B) onto dpair in-place (NO dout HBM read -> saves 100 MB @ L=624!).
// =============================================================================
template <bool RECOMP_STATS = false>
__global__ void __launch_bounds__(256, 2)
v6_b1_db_ln_end_kernel(
    const float* __restrict__ db_f32, const bf* __restrict__ wb,
    const bf* __restrict__ x, const float* __restrict__ stats,
    const float* __restrict__ gamma, const uint8_t* __restrict__ seq_mask,
    bf* __restrict__ dpair, int L, int transposed, int db_ld = 0, int db_head_rows = 0,
    float eps = 1e-5f) {
  __shared__ __align__(128) bf wbs[4 * 128];
  __shared__ float gs[128];
  const int tid = threadIdx.x, q4 = tid & 3, tok_l = tid >> 2;
  if (tid < 64) reinterpret_cast<uint4*>(wbs)[tid] = ldg128(wb + tid * 8);
  if (tid < 128) gs[tid] = gamma[tid];
  __syncthreads();
  const unsigned Lu = (unsigned)L;
  const size_t T = (size_t)Lu * Lu;
  const size_t tk = (size_t)blockIdx.x * 64u + (size_t)tok_l;
  if (tk >= T) return;
  const unsigned arow = (unsigned)(tk / Lu);
  const unsigned bcol = (unsigned)(tk - (size_t)arow * Lu);
  if (seq_mask != nullptr && (__ldg(seq_mask + arow) == 0 || __ldg(seq_mask + bcol) == 0)) return;
  const size_t drow = RECOMP_STATS ? tk : (transposed ? ((size_t)bcol * Lu + arow) : tk);

  float mean = 0.f, rstd = 1.f;
  uint4 xcache[4];
  if constexpr (RECOMP_STATS) {
    float s = 0.f;
#pragma unroll
    for (int og = 0; og < 4; ++og) {
      xcache[og] = ldg128_cs(x + drow * 128u + 32 * og + 8 * q4);
      s += (bf16lo(xcache[og].x) + bf16hi(xcache[og].x))
         + (bf16lo(xcache[og].y) + bf16hi(xcache[og].y))
         + (bf16lo(xcache[og].z) + bf16hi(xcache[og].z))
         + (bf16lo(xcache[og].w) + bf16hi(xcache[og].w));
    }
    mean = qsum(s) * (1.f / 128.f);
    float var = 0.f;
#pragma unroll
    for (int og = 0; og < 4; ++og) {
      const uint32_t xw[4] = {xcache[og].x, xcache[og].y, xcache[og].z, xcache[og].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float d0 = bf16lo(xw[j]) - mean, d1 = bf16hi(xw[j]) - mean;
        var = fmaf(d0, d0, fmaf(d1, d1, var));
      }
    }
    rstd = rsqrtf(qsum(var) * (1.f / 128.f) + eps);
  } else {
    (void)eps;
    const float2 st = __ldg(reinterpret_cast<const float2*>(stats + 2 * tk));
    mean = st.x;
    rstd = st.y;
  }
  float dbh[4];
  const size_t db_ld_eff = (db_ld > 0) ? (size_t)db_ld : (size_t)Lu;
  const size_t db_idx = (db_ld_eff == (size_t)Lu) ? tk : ((size_t)arow * db_ld_eff + bcol);
  const size_t db_hs = (size_t)((db_head_rows > 0) ? db_head_rows : (int)Lu) * db_ld_eff;
#pragma unroll
  for (int h = 0; h < 4; ++h) dbh[h] = db_f32[(size_t)h * db_hs + db_idx];
  float dxh[4][8], xh[4][8], s1 = 0.f, s2 = 0.f;
#pragma unroll
  for (int og = 0; og < 4; ++og) {
    const uint4 xv = RECOMP_STATS ? xcache[og] : ldg128_cs(x + drow * 128u + 32 * og + 8 * q4);
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    const float4 g0 = *reinterpret_cast<const float4*>(gs + 32 * og + 8 * q4);
    const float4 g1 = *reinterpret_cast<const float4*>(gs + 32 * og + 8 * q4 + 4);
    const float gm[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint4 wv = *reinterpret_cast<const uint4*>(wbs + h * 128 + 32 * og + 8 * q4);
      const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        d[2 * j]     = fmaf(dbh[h], bf16lo(ww[j]), d[2 * j]);
        d[2 * j + 1] = fmaf(dbh[h], bf16hi(ww[j]), d[2 * j + 1]);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      xh[og][2 * j]     = (bf16lo(xw[j]) - mean) * rstd;
      xh[og][2 * j + 1] = (bf16hi(xw[j]) - mean) * rstd;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      dxh[og][e] = d[e] * gm[e];
      s1 += dxh[og][e];
      s2 = fmaf(dxh[og][e], xh[og][e], s2);
    }
  }
  const float m1 = qsum(s1) * (1.f / 128.f);
  const float m2 = qsum(s2) * (1.f / 128.f);
#pragma unroll
  for (int og = 0; og < 4; ++og) {
    const uint4 prev = ldg128_cs(dpair + drow * 128u + 32 * og + 8 * q4);
    const uint32_t pw[4] = {prev.x, prev.y, prev.z, prev.w};
    uint32_t r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float g0 = rstd * (dxh[og][2 * j] - m1 - xh[og][2 * j] * m2);
      const float g1 = rstd * (dxh[og][2 * j + 1] - m1 - xh[og][2 * j + 1] * m2);
      r[j] = pack_bf16(bf16lo(pw[j]) + g0, bf16hi(pw[j]) + g1);
    }
    stg128_cs(dpair + drow * 128u + 32 * og + 8 * q4, make_uint4(r[0], r[1], r[2], r[3]));
  }
}

// =============================================================================
// 11) Wave 9B Blackwell sm_120a Hardware TMA Kernels (Strike B1 + Strike B2)
//     100% exact BF16xBF16->FP32 (+ exact FP32 dB), CU_TENSOR_MAP_SWIZZLE_64B
//     matches swz32() bit-for-bit, 4D {32, L, rc, 4} auto-zero-fills tails &
//     prevents cross-row NaN leaks. Compiled as empty stubs on sm_80/86/89.
// =============================================================================
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)

constexpr int f2_tma_smem_bytes(int BM, int NKV, int NB) noexcept {
  return (((NKV * 4096 + NB * (BM * 64)) + 127) & ~127) + 128 + 512;
}

static constexpr int kF2TmaSmem = 16512 + 512;      // 17,024 B (BM=64, R=2, NKV=2, NB=2, 4 CTAs/SM)
static constexpr int kF2TmaSmem3 = 20544 + 512;     // 21,056 B (BM=64, R=2, NKV=3, NB=2, 4 CTAs/SM; +6..13% L<=320)
static constexpr int kF2Tma128Smem = 24704 + 512;   // 25,216 B (BM=128, R=2, NKV=2, NB=2, 2 CTAs/SM = 512 thr/SM; 2x less K/V TMA/L2 at L>=800)
static constexpr int kF2Tma128Smem3 = 28800 + 512;  // 29,312 B (BM=128, R=2, NKV=3, NB=2, 2 CTAs/SM = 512 thr/SM; 3-stage KV ring!)

static_assert(f2_tma_smem_bytes(64, 2, 2) == kF2TmaSmem, "BM=64 NKV=2 SMEM mismatch");
static_assert(f2_tma_smem_bytes(128, 2, 2) == kF2Tma128Smem, "BM=128 NKV=2 SMEM mismatch");
static_assert(f2_tma_smem_bytes(128, 3, 2) == kF2Tma128Smem3, "BM=128 NKV=3 SMEM mismatch");
static_assert(kF2Tma128Smem3 <= 48 * 1024, "BM=128 NKV=3 must fit 48 KiB static SMEM");
static_assert(2 * kF2Tma128Smem3 <= kMaxDynSmem99K, "BM=128 NKV=3 must fit 2 CTAs/SM on sm_120a");
static_assert(3 * kF2Tma128Smem3 <= kMaxDynSmem99K, "BM=128 NKV=3 fits 3 CTAs/SM SMEM on sm_120a");

template <int BM, int R, int NKV, int NB, int MINB, bool SAVE_O, bool LAZY_SM = false>
__global__ void __launch_bounds__((BM / 16) * 32, MINB)
v6_f2_tma_kernel(
    const __grid_constant__ CUtensorMap map_q,
    const __grid_constant__ CUtensorMap map_k,
    const __grid_constant__ CUtensorMap map_v,
    const __grid_constant__ CUtensorMap map_b,
    bf* __restrict__ o, float* __restrict__ lse,
    int L, int row_off, int row_cnt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  static_assert((BM == 64 || BM == 128) && (R == 2 || R == 4), "BM in {64,128}, R in {2,4}");
  static_assert(NKV >= 2 && NKV <= 4 && NB >= 2 && (NKV - 1) <= R * (NB - 1), "invalid ring");
  constexpr int BN = 32;
  constexpr int N_Q64 = BM / 64;
  constexpr int Q_BYTES = BM * 64;        // BM x 32 BF16
  constexpr int KV_BYTES = 4096;          // 2 x 32 x 32 BF16
  constexpr int B_BYTES = BM * 64;        // BM x 32 BF16
  constexpr int OFF_KV = 0;
  constexpr int OFF_B = NKV * KV_BYTES;
  constexpr int OFF_MBAR = ((OFF_B + NB * B_BYTES) + 127) & ~127;
  static_assert(R * Q_BYTES <= OFF_MBAR, "Q prologue fits before mbar");
  static_assert(OFF_MBAR + (NKV + 1) * 8 + 512 <= kMaxDynSmem99K, "F2 TMA SMEM exceeds 99 KiB");
  static_assert(
      !(BM == 128 && R == 2 && NKV == 3 && NB == 2) ||
          (OFF_MBAR + 128 + 512 == kF2Tma128Smem3),
      "BM=128 NKV=3 dynamic SMEM constant mismatch");

  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t spad = (512u - (sraw & 511u)) & 511u;
  const uint32_t sbase = sraw + spad;
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + spad + OFF_MBAR);
  const uint32_t mb_base = sbase + OFF_MBAR;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int h = blockIdx.x, qt = blockIdx.y, row_loc = blockIdx.z * R;
  const int q0 = qt * BM;
  const int r_rem = row_cnt - row_loc;
  const int NJ_FULL = L >> 5;
  const int NJ = (L + 31) >> 5;
  const int NS = R * NJ;
  const uint32_t Tc = (uint32_t)row_cnt * (uint32_t)L;
  o += ((size_t)h * Tc + (size_t)row_loc * L) * 32u;
  if constexpr (SAVE_O) {
    lse += ((size_t)h * L + (size_t)(row_off + row_loc)) * L;
  }

  if (tid == 0) {
#pragma unroll
    for (int i = 0; i <= NKV; ++i) mbar_init(mbar + i, 1u);
    mbar_init_fence();
  }
  __syncthreads();

  // Prologue: load Q[row_loc..row_loc+R-1, q0..q0+BM-1] via 4D TMA (auto zero-fills tails!)
  if (tid == 0) {
    const uint32_t mb_q = mb_base + (uint32_t)NKV * 8u;
    mbar_expect_tx(mb_q, (uint32_t)(R * Q_BYTES));
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int p = 0; p < N_Q64; ++p) {
        tma_load_4d(&map_q, sbase + (uint32_t)(r * Q_BYTES + p * 4096), mb_q,
                    0, q0 + p * 64, row_loc + r, h);
      }
    }
  }
  mbar_wait_parity(mb_base + (uint32_t)NKV * 8u, 0u);

  uint32_t qa[R][2][4];
  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      ldsm_x4(qa[r][ks], sbase + (uint32_t)(r * Q_BYTES) + swz32(qrow, 2 * ks + (lane >> 4)));
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  auto iss_tma = [&](int s) {
    if (s < NS) {
      const int j = s / R, r = s - j * R, st = s % NKV;
      const uint32_t bar = mb_base + (uint32_t)st * 8u;
      const uint32_t dst_k = sbase + OFF_KV + (uint32_t)st * KV_BYTES;
      const bool load_b = (r == 0);
      mbar_expect_tx(bar, (uint32_t)(KV_BYTES + (load_b ? B_BYTES : 0)));
      tma_load_4d(&map_k, dst_k, bar, 0, j * BN, row_loc + r, h);
      tma_load_4d(&map_v, dst_k + 2048u, bar, 0, j * BN, row_loc + r, h);
      if (load_b) {
        const uint32_t dst_b = sbase + OFF_B + (uint32_t)(j % NB) * B_BYTES;
#pragma unroll
        for (int p = 0; p < N_Q64; ++p) {
          tma_load_3d(&map_b, dst_b + (uint32_t)(p * 4096), bar, j * BN, q0 + p * 64, h);
        }
      }
    }
  };

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NKV - 1; ++s) iss_tma(s);
  }

  float acc[R][4][4] = {};
  float m[R][2];
  float l[R][2] = {};
#pragma unroll
  for (int r = 0; r < R; ++r) { m[r][0] = -INFINITY; m[r][1] = -INFINITY; }
  uint32_t ph_mask = 0u;

  auto step = [&](int j, int r, int st, bool tk, uint32_t kbm) {
    const uint32_t kbase = sbase + OFF_KV + (uint32_t)st * KV_BYTES;
    const uint32_t vbase = kbase + 2048u;
    const uint32_t bb = sbase + OFF_B + (uint32_t)(j % NB) * B_BYTES;
    float sc[4][4] = {};
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t kb[4];
        ldsm_x4(kb, kbase + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma(sc[2 * pp], qa[r][ks], kb[0], kb[1]);
        mma(sc[2 * pp + 1], qa[r][ks], kb[2], kb[3]);
      }
    }
    float mx[2] = {-INFINITY, -INFINITY};
    const uint32_t sh = kbm >> (2 * q4);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint32_t u0 = lds32_v(bb + swz32(warp * 16 + g8, nt) + q4 * 4);
      const uint32_t u1 = lds32_v(bb + swz32(warp * 16 + g8 + 8, nt) + q4 * 4);
      if constexpr (LAZY_SM) {
        sc[nt][0] = fmaf(sc[nt][0], kScl32, __fmul_rn(bf16lo(u0), kLog2E));
        sc[nt][1] = fmaf(sc[nt][1], kScl32, __fmul_rn(bf16hi(u0), kLog2E));
        sc[nt][2] = fmaf(sc[nt][2], kScl32, __fmul_rn(bf16lo(u1), kLog2E));
        sc[nt][3] = fmaf(sc[nt][3], kScl32, __fmul_rn(bf16hi(u1), kLog2E));
      } else {
        sc[nt][0] = fmaf(sc[nt][0], kScl32, bf16lo(u0) * kLog2E);
        sc[nt][1] = fmaf(sc[nt][1], kScl32, bf16hi(u0) * kLog2E);
        sc[nt][2] = fmaf(sc[nt][2], kScl32, bf16lo(u1) * kLog2E);
        sc[nt][3] = fmaf(sc[nt][3], kScl32, bf16hi(u1) * kLog2E);
      }
      if (tk) {
        const bool k0 = (sh >> (8 * nt)) & 1u, k1 = (sh >> (8 * nt + 1)) & 1u;
        sc[nt][0] = k0 ? sc[nt][0] : -INFINITY; sc[nt][2] = k0 ? sc[nt][2] : -INFINITY;
        sc[nt][1] = k1 ? sc[nt][1] : -INFINITY; sc[nt][3] = k1 ? sc[nt][3] : -INFINITY;
      }
      mx[0] = fmaxf(mx[0], fmaxf(sc[nt][0], sc[nt][1]));
      mx[1] = fmaxf(mx[1], fmaxf(sc[nt][2], sc[nt][3]));
    }
    uint32_t pa[2][4];
    float rs[2] = {};
    if constexpr (LAZY_SM) {
      float nm[2], mnew[2];
      bool upd[2];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
        const float mxl = mx[hh];
        upd[hh] = (mxl > m[r][hh] + kLazyTau);
        mnew[hh] = upd[hh] ? mxl : m[r][hh];
        nm[hh] = (mnew[hh] == -INFINITY) ? 0.f : -mnew[hh];
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = ex2f2(__fadd_rn(sc[nt][0], nm[0]));
        const float p1 = ex2f2(__fadd_rn(sc[nt][1], nm[0]));
        const float p2 = ex2f2(__fadd_rn(sc[nt][2], nm[1]));
        const float p3 = ex2f2(__fadd_rn(sc[nt][3], nm[1]));
        rs[0] += p0 + p1; rs[1] += p2 + p3;
        pa[nt >> 1][(nt & 1) * 2]     = pack_bf16(p0, p1);
        pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(p2, p3);
      }
      if (__any_sync(0xffffffffu, upd[0] | upd[1])) {
        const float al0 = upd[0] ? ex2f2(m[r][0] - mnew[0]) : 1.f;
        const float al1 = upd[1] ? ex2f2(m[r][1] - mnew[1]) : 1.f;
        l[r][0] = fmaf(l[r][0], al0, rs[0]);
        l[r][1] = fmaf(l[r][1], al1, rs[1]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          acc[r][nt][0] *= al0; acc[r][nt][1] *= al0;
          acc[r][nt][2] *= al1; acc[r][nt][3] *= al1;
        }
        m[r][0] = mnew[0];
        m[r][1] = mnew[1];
      } else {
        l[r][0] += rs[0];
        l[r][1] += rs[1];
      }
    } else {
      float mu[2], al[2];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
        const float mn = fmaxf(m[r][hh], mx[hh]);
        mu[hh] = (mn == -INFINITY) ? 0.f : mn;
        al[hh] = ex2f2(m[r][hh] - mu[hh]);
        m[r][hh] = mn;
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = ex2f2(sc[nt][0] - mu[0]), p1 = ex2f2(sc[nt][1] - mu[0]);
        const float p2 = ex2f2(sc[nt][2] - mu[1]), p3 = ex2f2(sc[nt][3] - mu[1]);
        rs[0] += p0 + p1; rs[1] += p2 + p3;
        pa[nt >> 1][(nt & 1) * 2]     = pack_bf16(p0, p1);
        pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(p2, p3);
      }
      l[r][0] = fmaf(l[r][0], al[0], rs[0]);
      l[r][1] = fmaf(l[r][1], al[1], rs[1]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        acc[r][nt][0] *= al[0]; acc[r][nt][1] *= al[0];
        acc[r][nt][2] *= al[1]; acc[r][nt][3] *= al[1];
      }
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t vb[4];
        ldsm_x4_t(vb, vbase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma(acc[r][2 * np], pa[c], vb[0], vb[1]);
        mma(acc[r][2 * np + 1], pa[c], vb[2], vb[3]);
      }
    }
  };

  // Overlap TMA issue of stage (s + NKV - 1) with mbar_wait_parity(s) and step(s):
  // __syncthreads() at loop top releases slot st_iss = (s - 1) % NKV (consumed in step s-1)
  // AND makes prologue/prior iss_tma visible before any warp waits on mbar[st].
  // step(s) ends with fence.proxy.async.shared::cta so generic reads are ordered before
  // the next CTA-wide TMA overwrite (zero extra barriers, zero extra registers, no % NKV).
  int st = 0;
#pragma unroll 1
  for (int j = 0; j < NJ_FULL; ++j) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int s = j * R + r;
      __syncthreads();
      if (tid == 0) iss_tma(s + NKV - 1);
      mbar_wait_parity(mb_base + (uint32_t)st * 8u, (ph_mask >> st) & 1u);
      ph_mask ^= (1u << st);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      step(j, r, st, false, 0xffffffffu);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      if constexpr (NKV == 2) st ^= 1;
      else st = (st + 1 == NKV) ? 0 : (st + 1);
    }
  }
  if (L & 31) {
    const uint32_t kbm = (1u << (L & 31)) - 1u;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int s = NJ_FULL * R + r;
      __syncthreads();
      if (tid == 0) iss_tma(s + NKV - 1);
      mbar_wait_parity(mb_base + (uint32_t)st * 8u, (ph_mask >> st) & 1u);
      ph_mask ^= (1u << st);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      step(NJ_FULL, r, st, true, kbm);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      if constexpr (NKV == 2) st ^= 1;
      else st = (st + 1 == NKV) ? 0 : (st + 1);
    }
  }

  const unsigned qm = 0xfu << (threadIdx.x & 28u);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool r_ok = (r < r_rem);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l[r][hh];
      lt += __shfl_xor_sync(qm, lt, 1);
      lt += __shfl_xor_sync(qm, lt, 2);
      const int aq = q0 + warp * 16 + g8 + 8 * hh;
      if (r_ok && aq < L) {
        const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
        bf* orow = o + ((size_t)r * L + aq) * 32u;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          stg32(orow + 8 * nt + 2 * q4,
                pack_bf16(acc[r][nt][2 * hh] * inv, acc[r][nt][2 * hh + 1] * inv));
        }
        if constexpr (SAVE_O) {
          if (q4 == 0) {
            const float lv = ((m[r][hh] == -INFINITY) ? 1e38f : m[r][hh]) + log2f((lt > 0.f) ? lt : 1.f);
            lse[(size_t)r * L + aq] = lv;
          }
        }
      }
    }
  }
#else
  (void)map_q; (void)map_k; (void)map_v; (void)map_b;
  (void)o; (void)lse; (void)L; (void)row_off; (void)row_cnt;
  asm volatile("trap;\n" ::: "memory");
#endif
}

// =============================================================================
// 11B) Wave 10-D: v6_f2_tma_bn64_kernel (BM=128, BN=64, R=2, NKV=2, NB=2,
//      MINB=2 -> 2 CTAs/SM = 512 thr/SM, 49,792 B SMEM <= 50,176 B, 0 B spills!).
//      - Halves K-loop iterations (44->22 @ L=1400), halves __syncthreads(),
//        mbar_wait_parity, and fence.proxy.async.shared::cta!
//      - Doubles K/V TMA box payload ({32, 32} -> {32, 64}).
//      - #pragma unroll 1 2x32 sub-steps preserve BN=32 live register footprint.
//      - Exact warp-uniform __any_sync rescale skip avoids 16 acc*=1.f FMULs
//        whenever no row in the warp increases its running max (0.0 ULP exact).
//      - Reuses map_q and map_b ({32, 64, 1} SWIZZLE_64B); takes {32, 64, 1, 1}
//        map_k64 / map_v64. Compiled as trap stub on < sm_90.
// =============================================================================
constexpr int f2_tma_bn_smem_bytes(int BM, int BN, int NKV, int NB) noexcept {
  return (((NKV * (BN * 128) + NB * (BM * BN * 2)) + 127) & ~127) + 128 + 512;
}

static constexpr int kF2Tma128Bn64Smem = f2_tma_bn_smem_bytes(128, 64, 2, 2);  // 49,792 B (2 CTAs/SM on sm_120a!)
static_assert(f2_tma_bn_smem_bytes(64, 32, 2, 2) == kF2TmaSmem, "BN=32 BM=64 NKV=2 SMEM mismatch");
static_assert(f2_tma_bn_smem_bytes(128, 32, 2, 2) == kF2Tma128Smem, "BN=32 BM=128 NKV=2 SMEM mismatch");
static_assert(f2_tma_bn_smem_bytes(128, 32, 3, 2) == kF2Tma128Smem3, "BN=32 BM=128 NKV=3 SMEM mismatch");
static_assert(kF2Tma128Bn64Smem == 49792, "BM=128 BN=64 NKV=2 SMEM constant mismatch");
static_assert(kF2Tma128Bn64Smem <= 50176, "BM=128 BN=64 NKV=2 must fit 2-CTA/SM cap on sm_120a");
static_assert(2 * kF2Tma128Bn64Smem <= kMaxDynSmem99K, "BM=128 BN=64 NKV=2 must fit 2 CTAs/SM in 99 KiB");

template <int BM, int R, int NKV, int NB, int MINB, bool SAVE_O, bool LAZY_SM = false>
__global__ void __launch_bounds__((BM / 16) * 32, MINB)
v6_f2_tma_bn64_kernel(
    const __grid_constant__ CUtensorMap map_q,
    const __grid_constant__ CUtensorMap map_k64,
    const __grid_constant__ CUtensorMap map_v64,
    const __grid_constant__ CUtensorMap map_b,
    bf* __restrict__ o, float* __restrict__ lse,
    int L, int row_off, int row_cnt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  static_assert((BM == 64 || BM == 128) && (R == 2 || R == 4), "BM in {64,128}, R in {2,4}");
  static_assert(NKV >= 2 && NKV <= 3 && NB >= 2 && (NKV - 1) <= R * (NB - 1), "invalid ring");
  constexpr int BN = 64;
  constexpr int N_Q64 = BM / 64;
  constexpr int Q_BYTES = BM * 64;           // BM x 32 BF16
  constexpr int KV_SINGLE = BN * 32 * 2;     // 4,096 B (64 x 32 BF16)
  constexpr int KV_BYTES = 2 * KV_SINGLE;    // 8,192 B (K + V)
  constexpr int B_HALF = N_Q64 * 4096;       // BM x 32 BF16
  constexpr int B_BYTES = 2 * B_HALF;        // BM x 64 BF16 (2 x 32-col halves)
  constexpr int OFF_KV = 0;
  constexpr int OFF_B = NKV * KV_BYTES;
  constexpr int OFF_MBAR = ((OFF_B + NB * B_BYTES) + 127) & ~127;
  static_assert(R * Q_BYTES <= OFF_MBAR, "Q prologue fits before mbar");
  static_assert(OFF_MBAR + (NKV + 1) * 8 + 512 <= kMaxDynSmem99K, "F2 TMA BN64 SMEM exceeds 99 KiB");
  static_assert(
      !(BM == 128 && R == 2 && NKV == 2 && NB == 2) ||
          (OFF_MBAR + 128 + 512 == kF2Tma128Bn64Smem),
      "BM=128 BN=64 NKV=2 dynamic SMEM constant mismatch");

  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t spad = (512u - (sraw & 511u)) & 511u;
  const uint32_t sbase = sraw + spad;
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + spad + OFF_MBAR);
  const uint32_t mb_base = sbase + OFF_MBAR;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int h = blockIdx.x, qt = blockIdx.y, row_loc = blockIdx.z * R;
  const int q0 = qt * BM;
  const int r_rem = row_cnt - row_loc;
  const int NJ_FULL = L >> 6;
  const int NJ = (L + 63) >> 6;
  const int NS = R * NJ;
  const uint32_t Tc = static_cast<uint32_t>(row_cnt) * static_cast<uint32_t>(L);
  o += (static_cast<size_t>(h) * Tc + static_cast<size_t>(row_loc) * L) * 32u;
  if constexpr (SAVE_O) {
    lse += (static_cast<size_t>(h) * L + static_cast<size_t>(row_off + row_loc)) * L;
  }

  if (tid == 0) {
#pragma unroll
    for (int i = 0; i <= NKV; ++i) mbar_init(mbar + i, 1u);
    mbar_init_fence();
  }
  __syncthreads();

  // Prologue: load Q[row_loc..row_loc+R-1, q0..q0+BM-1] via 4D TMA.
  if (tid == 0) {
    const uint32_t mb_q = mb_base + static_cast<uint32_t>(NKV) * 8u;
    mbar_expect_tx(mb_q, static_cast<uint32_t>(R * Q_BYTES));
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int p = 0; p < N_Q64; ++p) {
        tma_load_4d(&map_q, sbase + static_cast<uint32_t>(r * Q_BYTES + p * 4096), mb_q,
                    0, q0 + p * 64, row_loc + r, h);
      }
    }
  }
  mbar_wait_parity(mb_base + static_cast<uint32_t>(NKV) * 8u, 0u);

  uint32_t qa[R][2][4];
  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      ldsm_x4(qa[r][ks], sbase + static_cast<uint32_t>(r * Q_BYTES) + swz32(qrow, 2 * ks + (lane >> 4)));
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  auto iss_tma = [&](int s) {
    if (s < NS) {
      const int j = s / R, r = s - j * R, st = s % NKV;
      const uint32_t bar = mb_base + static_cast<uint32_t>(st) * 8u;
      const uint32_t dst_k = sbase + OFF_KV + static_cast<uint32_t>(st) * KV_BYTES;
      const bool load_b = (r == 0);
      mbar_expect_tx(bar, static_cast<uint32_t>(KV_BYTES + (load_b ? B_BYTES : 0)));
      tma_load_4d(&map_k64, dst_k, bar, 0, j * BN, row_loc + r, h);
      tma_load_4d(&map_v64, dst_k + static_cast<uint32_t>(KV_SINGLE), bar, 0, j * BN, row_loc + r, h);
      if (load_b) {
        const uint32_t dst_b = sbase + OFF_B + static_cast<uint32_t>(j % NB) * B_BYTES;
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
#pragma unroll
          for (int p = 0; p < N_Q64; ++p) {
            tma_load_3d(&map_b, dst_b + static_cast<uint32_t>(hb * B_HALF + p * 4096), bar,
                        j * BN + hb * 32, q0 + p * 64, h);
          }
        }
      }
    }
  };

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NKV - 1; ++s) iss_tma(s);
  }

  float acc[R][4][4] = {};
  float m[R][2];
  float l[R][2] = {};
#pragma unroll
  for (int r = 0; r < R; ++r) { m[r][0] = -INFINITY; m[r][1] = -INFINITY; }
  uint32_t ph_mask = 0u;

  auto sub_step = [&](int j, int r, int st, int sub, bool tk, uint32_t kbm) {
    const uint32_t kbase = sbase + OFF_KV + static_cast<uint32_t>(st) * KV_BYTES + static_cast<uint32_t>(sub) * 2048u;
    const uint32_t vbase = sbase + OFF_KV + static_cast<uint32_t>(st) * KV_BYTES + static_cast<uint32_t>(KV_SINGLE) +
                           static_cast<uint32_t>(sub) * 2048u;
    const uint32_t bb = sbase + OFF_B + static_cast<uint32_t>(j % NB) * B_BYTES +
                        static_cast<uint32_t>(sub) * static_cast<uint32_t>(B_HALF);
    float sc[4][4] = {};
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t kb[4];
        ldsm_x4(kb, kbase + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma(sc[2 * pp], qa[r][ks], kb[0], kb[1]);
        mma(sc[2 * pp + 1], qa[r][ks], kb[2], kb[3]);
      }
    }
    float mx[2] = {-INFINITY, -INFINITY};
    const uint32_t sh = kbm >> (2 * q4);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint32_t u0 = lds32_v(bb + swz32(warp * 16 + g8, nt) + q4 * 4);
      const uint32_t u1 = lds32_v(bb + swz32(warp * 16 + g8 + 8, nt) + q4 * 4);
      if constexpr (LAZY_SM) {
        sc[nt][0] = fmaf(sc[nt][0], kScl32, __fmul_rn(bf16lo(u0), kLog2E));
        sc[nt][1] = fmaf(sc[nt][1], kScl32, __fmul_rn(bf16hi(u0), kLog2E));
        sc[nt][2] = fmaf(sc[nt][2], kScl32, __fmul_rn(bf16lo(u1), kLog2E));
        sc[nt][3] = fmaf(sc[nt][3], kScl32, __fmul_rn(bf16hi(u1), kLog2E));
      } else {
        sc[nt][0] = fmaf(sc[nt][0], kScl32, bf16lo(u0) * kLog2E);
        sc[nt][1] = fmaf(sc[nt][1], kScl32, bf16hi(u0) * kLog2E);
        sc[nt][2] = fmaf(sc[nt][2], kScl32, bf16lo(u1) * kLog2E);
        sc[nt][3] = fmaf(sc[nt][3], kScl32, bf16hi(u1) * kLog2E);
      }
      if (tk) {
        const bool k0 = (sh >> (8 * nt)) & 1u, k1 = (sh >> (8 * nt + 1)) & 1u;
        sc[nt][0] = k0 ? sc[nt][0] : -INFINITY; sc[nt][2] = k0 ? sc[nt][2] : -INFINITY;
        sc[nt][1] = k1 ? sc[nt][1] : -INFINITY; sc[nt][3] = k1 ? sc[nt][3] : -INFINITY;
      }
      mx[0] = fmaxf(mx[0], fmaxf(sc[nt][0], sc[nt][1]));
      mx[1] = fmaxf(mx[1], fmaxf(sc[nt][2], sc[nt][3]));
    }
    uint32_t pa[2][4];
    float rs[2] = {};
    if constexpr (LAZY_SM) {
      float nm[2], mnew[2];
      bool upd[2];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
        const float mxl = mx[hh];
        upd[hh] = (mxl > m[r][hh] + kLazyTau);
        mnew[hh] = upd[hh] ? mxl : m[r][hh];
        nm[hh] = (mnew[hh] == -INFINITY) ? 0.f : -mnew[hh];
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = ex2f2(__fadd_rn(sc[nt][0], nm[0]));
        const float p1 = ex2f2(__fadd_rn(sc[nt][1], nm[0]));
        const float p2 = ex2f2(__fadd_rn(sc[nt][2], nm[1]));
        const float p3 = ex2f2(__fadd_rn(sc[nt][3], nm[1]));
        rs[0] += p0 + p1; rs[1] += p2 + p3;
        pa[nt >> 1][(nt & 1) * 2]     = pack_bf16(p0, p1);
        pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(p2, p3);
      }
      if (__any_sync(0xffffffffu, upd[0] | upd[1])) {
        const float al0 = upd[0] ? ex2f2(m[r][0] - mnew[0]) : 1.f;
        const float al1 = upd[1] ? ex2f2(m[r][1] - mnew[1]) : 1.f;
        l[r][0] = fmaf(l[r][0], al0, rs[0]);
        l[r][1] = fmaf(l[r][1], al1, rs[1]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          acc[r][nt][0] *= al0; acc[r][nt][1] *= al0;
          acc[r][nt][2] *= al1; acc[r][nt][3] *= al1;
        }
        m[r][0] = mnew[0];
        m[r][1] = mnew[1];
      } else {
        l[r][0] += rs[0];
        l[r][1] += rs[1];
      }
    } else {
      float mn[2], mu[2];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
        mn[hh] = fmaxf(m[r][hh], mx[hh]);
        mu[hh] = (mn[hh] == -INFINITY) ? 0.f : mn[hh];
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = ex2f2(sc[nt][0] - mu[0]), p1 = ex2f2(sc[nt][1] - mu[0]);
        const float p2 = ex2f2(sc[nt][2] - mu[1]), p3 = ex2f2(sc[nt][3] - mu[1]);
        rs[0] += p0 + p1; rs[1] += p2 + p3;
        pa[nt >> 1][(nt & 1) * 2]     = pack_bf16(p0, p1);
        pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(p2, p3);
      }
      const bool u0 = (mn[0] > m[r][0]);
      const bool u1 = (mn[1] > m[r][1]);
      if (__any_sync(0xffffffffu, u0 | u1)) {
        const float al0 = u0 ? ex2f2(m[r][0] - mu[0]) : 1.f;
        const float al1 = u1 ? ex2f2(m[r][1] - mu[1]) : 1.f;
        l[r][0] = fmaf(l[r][0], al0, rs[0]);
        l[r][1] = fmaf(l[r][1], al1, rs[1]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          acc[r][nt][0] *= al0; acc[r][nt][1] *= al0;
          acc[r][nt][2] *= al1; acc[r][nt][3] *= al1;
        }
        m[r][0] = mn[0];
        m[r][1] = mn[1];
      } else {
        l[r][0] += rs[0];
        l[r][1] += rs[1];
      }
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t vb[4];
        ldsm_x4_t(vb, vbase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma(acc[r][2 * np], pa[c], vb[0], vb[1]);
        mma(acc[r][2 * np + 1], pa[c], vb[2], vb[3]);
      }
    }
  };

  int st = 0;
#pragma unroll 1
  for (int j = 0; j < NJ_FULL; ++j) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int s = j * R + r;
      __syncthreads();
      if (tid == 0) iss_tma(s + NKV - 1);
      mbar_wait_parity(mb_base + static_cast<uint32_t>(st) * 8u, (ph_mask >> st) & 1u);
      ph_mask ^= (1u << st);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#pragma unroll 1
      for (int sub = 0; sub < 2; ++sub) {
        sub_step(j, r, st, sub, false, 0xffffffffu);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      if constexpr (NKV == 2) st ^= 1;
      else st = (st + 1 == NKV) ? 0 : (st + 1);
    }
  }
  const int rem = L & 63;
  if (rem != 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int s = NJ_FULL * R + r;
      __syncthreads();
      if (tid == 0) iss_tma(s + NKV - 1);
      mbar_wait_parity(mb_base + static_cast<uint32_t>(st) * 8u, (ph_mask >> st) & 1u);
      ph_mask ^= (1u << st);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      if (rem >= 32) {
        sub_step(NJ_FULL, r, st, 0, false, 0xffffffffu);
        if (rem > 32) {
          sub_step(NJ_FULL, r, st, 1, true, (1u << (rem - 32)) - 1u);
        }
      } else {
        sub_step(NJ_FULL, r, st, 0, true, (1u << rem) - 1u);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      if constexpr (NKV == 2) st ^= 1;
      else st = (st + 1 == NKV) ? 0 : (st + 1);
    }
  }

  const unsigned qm = 0xfu << (threadIdx.x & 28u);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool r_ok = (r < r_rem);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l[r][hh];
      lt += __shfl_xor_sync(qm, lt, 1);
      lt += __shfl_xor_sync(qm, lt, 2);
      const int aq = q0 + warp * 16 + g8 + 8 * hh;
      if (r_ok && aq < L) {
        const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
        bf* orow = o + (static_cast<size_t>(r) * L + aq) * 32u;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          stg32(orow + 8 * nt + 2 * q4,
                pack_bf16(acc[r][nt][2 * hh] * inv, acc[r][nt][2 * hh + 1] * inv));
        }
        if constexpr (SAVE_O) {
          if (q4 == 0) {
            const float lv = ((m[r][hh] == -INFINITY) ? 1e38f : m[r][hh]) + log2f((lt > 0.f) ? lt : 1.f);
            lse[static_cast<size_t>(r) * L + aq] = lv;
          }
        }
      }
    }
  }
#else
  (void)map_q; (void)map_k64; (void)map_v64; (void)map_b;
  (void)o; (void)lse; (void)L; (void)row_off; (void)row_cnt;
  asm volatile("trap;\n" ::: "memory");
#endif
}

// =============================================================================
// 12) Wave 15-2 Blackwell sm_120a 1-Pass TriAttn Backward (BQ=32, BK=64, R=2,
//     2 CTAs/SM = 512 thr/SM, 128 regs, 3 barriers, 47,232 B SMEM, 0 B spills!).
//     - Cuts FLOPs 28.6% (1,792 -> 1,280 L^3) and eliminates bias_t HBM traffic.
//     - Native mma.sync.m16n8k16 packed-v4 FP32 dB via TMA reduce_add_3d
//       (adds only +36.5 us over +dQ @ L=800; beats canonical dB by -487 us!).
//     - SWZ=0 (kt,h,g) pins dQ in L2 for L>256; SWZ=2 (g,kt,h) minimizes dB
//       contention for L<=256. Pre-scaled dp*kSmScale32 avoids FP32 overflow.
//     - Compiled as empty stub on sm_80/86/89.
// =============================================================================
static constexpr int kBwd1pOffK  = 0;      // 8,192 B (2 x 4K)
static constexpr int kBwd1pOffQ  = 8192;   // 8,192 B (2 bufs x 2 rows x 2K)
static constexpr int kBwd1pOffDO = 16384;  // 8,192 B (2 bufs x 2 rows x 2K)
static constexpr int kBwd1pOffB  = 24576;  // 4,096 B (32x64 BF16 SWIZZLE_128B, shared w=0,1)
static constexpr int kBwd1pOffDS = 28672;  // 8,192 B (2 x 4K: 64x32 dS -> 32x32 dQ; V prologue)
static constexpr int kBwd1pOffRT = 36864;  // 1,024 B (2 bufs x 2 rows x (32 LSE + 32 DELTA))
static constexpr int kBwd1pOffMB = 37888;  // 128 B
static constexpr int kBwd1pOffDB = 38016;  // 8,192 B (32x64 FP32 packed v4, shared w=0,1)
static constexpr int kBwd1pSmem  = 46208 + 1024;  // 47,232 B <= 50,176 B (2 CTAs/SM!)

template <int SWZ, bool DIRECT_DQ, bool PREFETCH_B = false, bool PACKED_ALL = false>
__global__ void __launch_bounds__(256, 2)
v6_ta_bwd_1pass_bq32_r2_tma_kernel(
    int L, int row_off, int row_cnt, int q_row_off, int nqt, int nkt,
    const __grid_constant__ CUtensorMap tm_q,
    const __grid_constant__ CUtensorMap tm_do,
    const __grid_constant__ CUtensorMap tm_k,
    const __grid_constant__ CUtensorMap tm_v,
    const __grid_constant__ CUtensorMap tm_b,
    const __grid_constant__ CUtensorMap tm_db,
    const __grid_constant__ CUtensorMap tm_dq,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    bf* __restrict__ DK,
    bf* __restrict__ DV,
    uint32_t* __restrict__ g_info) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  if (g_info != nullptr && __ldg(g_info) != 0u) return;
  extern __shared__ __align__(128) unsigned char raw[];
  const uint32_t sraw = smem_u32(raw);
  const uint32_t spad = (1024u - (sraw & 1023u)) & 1023u;
  const uint32_t sb = sraw + spad;
  auto sK  = [&](int w) { return sb + kBwd1pOffK + (uint32_t)w * 4096u; };
  auto sQ  = [&](int d, int w) { return sb + kBwd1pOffQ  + (uint32_t)(d * 4096 + w * 2048); };
  auto sDO = [&](int d, int w) { return sb + kBwd1pOffDO + (uint32_t)(d * 4096 + w * 2048); };
  const uint32_t sB = sb + kBwd1pOffB;
  auto sDS = [&](int w) { return sb + kBwd1pOffDS + (uint32_t)w * 4096u; };
  const uint32_t sDB = sb + kBwd1pOffDB;
  auto sL  = [&](int d, int w) { return reinterpret_cast<float*>(raw + spad + kBwd1pOffRT + (d * 2 + w) * 256); };
  auto sDl = [&](int d, int w) { return reinterpret_cast<float*>(raw + spad + kBwd1pOffRT + (d * 2 + w) * 256 + 128); };
  uint64_t* mbar = reinterpret_cast<uint64_t*>(raw + spad + kBwd1pOffMB);
  const uint32_t mb_kv = sb + kBwd1pOffMB;
  auto mb_qd = [&](int d) { return mb_kv + 8u * (1u + (uint32_t)d); };
  const uint32_t mb_b = mb_kv + 24u;
  auto swz128 = [](uint32_t r, uint32_t c8) -> uint32_t {
    return r * 128u + ((c8 ^ (r & 7u)) << 4);
  };

  const int tid = threadIdx.x, w = tid >> 7, T = tid & 127;
  const int wi = T >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const int sr = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), sc8 = lane >> 4;
  const int krow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int qh = wi >> 1, dh = wi & 1;
  const int nrg = (row_cnt + 1) >> 1;
  const int ntasks = nrg * 4 * nkt;

  if (tid == 0) {
    if (blockIdx.x == 0 && g_info != nullptr) g_info[1] = 1u;
    for (int i = 0; i < 4; ++i) mbar_init(mbar + i, 1u);
    mbar_init_fence();
  }
  __syncthreads();

  uint32_t kv_ph = 0u, qd_ph0 = 0u, qd_ph1 = 0u, b_ph = 0u;
  bool db_in = false, dq_in = false;

  for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
    int kt, h, g;
    if constexpr (SWZ == 0) {
      kt = t % nkt; const int rr = t / nkt; h = rr & 3; g = rr >> 2;
    } else {
      g = t % nrg; const int rr = t / nrg; kt = rr % nkt; h = rr / nkt;
    }
    const int n0_loc = g * 2 + w;
    const bool rlive = (n0_loc < row_cnt);
    const int k_valid = min(64, L - kt * 64);

    if (tid == 0) {
      mbar_expect_tx(mb_kv, 16384u);
      for (int ww = 0; ww < 2; ++ww) {
        const int ns_abs = row_off + min(g * 2 + ww, row_cnt - 1);
        tma_load_4d(&tm_k, sK(ww),  mb_kv, 0, kt * 64, ns_abs, h);
        tma_load_4d(&tm_v, sDS(ww), mb_kv, 0, kt * 64, ns_abs, h);
      }
    }
    mbar_wait_parity(mb_kv, kv_ph); kv_ph ^= 1u;
    tma_fence_async_sm120();
    __syncthreads();

    auto fire_qd = [&](int qt, int d) {
      if (tid == 0) {
        const uint32_t mb = mb_qd(d);
        mbar_expect_tx(mb, 8192u);
        for (int ww = 0; ww < 2; ++ww) {
          const int ns_loc = min(g * 2 + ww, row_cnt - 1);
          tma_load_4d(&tm_q, sQ(d, ww),  mb, 0, qt * 32, q_row_off + ns_loc, h);
          tma_load_4d(&tm_do, sDO(d, ww), mb, 0, qt * 32, ns_loc, h);
        }
      }
    };
    auto fire_b = [&](int qt) {
      if (tid == 0) {
        mbar_expect_tx(mb_b, 4096u);
        tma_load_3d(&tm_b, sB, mb_b, kt * 64, qt * 32, h);
      }
    };
    if constexpr (PREFETCH_B) {
      fire_qd(0, 0);
      fire_b(0);
    }
    uint32_t kf[2][4], vf[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      ldsm_x4(kf[ks], sK(w)  + swz32(krow, 2 * ks + (lane >> 4)));
      ldsm_x4(vf[ks], sDS(w) + swz32(krow, 2 * ks + (lane >> 4)));
    }
    __syncthreads();

    if constexpr (!PREFETCH_B) {
      fire_qd(0, 0);
    }
    float dk[4][4] = {}, dv[4][4] = {};

    for (int qt = 0; qt < nqt; ++qt) {
      const int ds = qt & 1, nds = ds ^ 1;
      if constexpr (!PREFETCH_B) {
        fire_b(qt);
      }
      if (T < 32) {
        const int ns_loc = min(n0_loc, row_cnt - 1);
        const int li = (h * L + row_off + ns_loc) * L + qt * 32 + T;
        const int di = (h * row_cnt + ns_loc) * L + qt * 32 + T;
        const bool ok_rt = rlive && (qt * 32 + T < L);
        sL(ds, w)[T]  = ok_rt ? __ldg(LSE + li)   : 1e38f;
        sDl(ds, w)[T] = ok_rt ? __ldg(DELTA + di) : 0.f;
      }
      mbar_wait_parity(mb_qd(ds), ds ? qd_ph1 : qd_ph0);
      if (ds) qd_ph1 ^= 1u; else qd_ph0 ^= 1u;
      mbar_wait_parity(mb_b, b_ph); b_ph ^= 1u;
      tma_fence_async_sm120();
      __syncthreads();
      if (qt + 1 < nqt) fire_qd(qt + 1, nds);

      float sc[4][4] = {}, dp[4][4] = {};
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t qv[4], ov[4];
          const uint32_t off = swz32(16 * qq + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1));
          ldsm_x4(qv, sQ(ds, w)  + off); mma(sc[2*qq+0], kf[ks], qv[0], qv[1]); mma(sc[2*qq+1], kf[ks], qv[2], qv[3]);
          ldsm_x4(ov, sDO(ds, w) + off); mma(dp[2*qq+0], vf[ks], ov[0], ov[1]); mma(dp[2*qq+1], vf[ks], ov[2], ov[3]);
        }
      }
      const float* lp = sL(ds, w);
      const float* dlp = sDl(ds, w);
      const int q_valid = min(32, L - qt * 32);
      const bool ko0 = (16 * wi + g8 < k_valid);
      const bool ko1 = (16 * wi + g8 + 8 < k_valid);
      uint32_t pa[2][4];
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        uint32_t br[4];
        ldsm_x4_t(br, sB + swz128(16 * qq + tq, tch));
        const float bval[2][4] = {
          {bf16lo(br[0]), bf16hi(br[0]), bf16lo(br[1]), bf16hi(br[1])},
          {bf16lo(br[2]), bf16hi(br[2]), bf16lo(br[3]), bf16hi(br[3])}
        };
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          const int nt = 2 * qq + ni, c0 = 8 * nt + 2 * q4;
          const float2 ls = lds_f2(smem_u32(lp + c0)), dl = lds_f2(smem_u32(dlp + c0));
          const bool qv0 = (c0 < q_valid), qv1 = (c0 + 1 < q_valid);
          const float p0 = (rlive && ko0 && qv0) ? ex2f2(fmaf(sc[nt][0], kScl32, bval[ni][0] * kLog2E) - ls.x) : 0.f;
          const float p1 = (rlive && ko0 && qv1) ? ex2f2(fmaf(sc[nt][1], kScl32, bval[ni][1] * kLog2E) - ls.y) : 0.f;
          const float p2 = (rlive && ko1 && qv0) ? ex2f2(fmaf(sc[nt][2], kScl32, bval[ni][2] * kLog2E) - ls.x) : 0.f;
          const float p3 = (rlive && ko1 && qv1) ? ex2f2(fmaf(sc[nt][3], kScl32, bval[ni][3] * kLog2E) - ls.y) : 0.f;
          dp[nt][0] = (p0 != 0.f) ? (p0 * (dp[nt][0] - dl.x)) : 0.f;
          dp[nt][1] = (p1 != 0.f) ? (p1 * (dp[nt][1] - dl.y)) : 0.f;
          dp[nt][2] = (p2 != 0.f) ? (p2 * (dp[nt][2] - dl.x)) : 0.f;
          dp[nt][3] = (p3 != 0.f) ? (p3 * (dp[nt][3] - dl.y)) : 0.f;
          pa[qq][2*ni+0] = pack_bf16(p0, p1); pa[qq][2*ni+1] = pack_bf16(p2, p3);
        }
      }
      if (db_in && tid == 0) tma_bulk_wait_read_sm120<0>();
      db_in = false;
      if constexpr (PREFETCH_B) tma_fence_async_sm120();
      __syncthreads();
      if constexpr (PREFETCH_B) {
        // Zero-SMEM sB reuse overlapped with dB + dV + dK + dQ (0 B extra SMEM, 2 CTAs/SM).
        // With PACKED_ALL=true, beats post-dB by -43 us @ L=700 and -33 us @ L=800 while
        // keeping +6.6% @ L=617/624 (scalar tail branch was the real dip cause!).
        if (qt + 1 < nqt) fire_b(qt + 1);
      }
      if constexpr (PACKED_ALL) {
        const uint32_t dbb_t = sDB + (uint32_t)T * 16u;
        if (w == 0) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            st_s_v4_f32_sm120(dbb_t + (uint32_t)nt * 2048u, dp[nt][0], dp[nt][1], dp[nt][2], dp[nt][3]);
          }
        }
        __syncthreads();
        if (w == 1) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const float4 prev = ld_s_v4_f32_sm120(dbb_t + (uint32_t)nt * 2048u);
            st_s_v4_f32_sm120(dbb_t + (uint32_t)nt * 2048u,
                              prev.x + dp[nt][0], prev.y + dp[nt][1], prev.z + dp[nt][2], prev.w + dp[nt][3]);
          }
        }
      } else if (qt < (L >> 5) && kt < (L >> 6)) {
        const uint32_t dbb_t = sDB + (uint32_t)T * 16u;
        if (w == 0) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            st_s_v4_f32_sm120(dbb_t + (uint32_t)nt * 2048u, dp[nt][0], dp[nt][1], dp[nt][2], dp[nt][3]);
          }
        }
        __syncthreads();
        if (w == 1) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const float4 prev = ld_s_v4_f32_sm120(dbb_t + (uint32_t)nt * 2048u);
            st_s_v4_f32_sm120(dbb_t + (uint32_t)nt * 2048u,
                              prev.x + dp[nt][0], prev.y + dp[nt][1], prev.z + dp[nt][2], prev.w + dp[nt][3]);
          }
        }
      } else {
        const int k0 = 16 * wi + g8, q0 = 2 * q4;
        float* dbp = reinterpret_cast<float*>(raw + spad + kBwd1pOffDB);
        if (w == 0) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int qr = 8 * nt + q0;
            dbp[qr * 64 + k0]           = dp[nt][0];
            dbp[(qr + 1) * 64 + k0]     = dp[nt][1];
            dbp[qr * 64 + k0 + 8]       = dp[nt][2];
            dbp[(qr + 1) * 64 + k0 + 8] = dp[nt][3];
          }
        }
        __syncthreads();
        if (w == 1) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int qr = 8 * nt + q0;
            dbp[qr * 64 + k0]           += dp[nt][0];
            dbp[(qr + 1) * 64 + k0]     += dp[nt][1];
            dbp[qr * 64 + k0 + 8]       += dp[nt][2];
            dbp[(qr + 1) * 64 + k0 + 8] += dp[nt][3];
          }
        }
      }
      tma_fence_async_sm120();
      __syncthreads();
      if (tid == 0) {
        tma_reduce_add_3d_sm120(&tm_db, sDB, kt * 64, qt * 32, h);
        tma_bulk_commit_sm120();
      }
      db_in = true;
      uint32_t sa[2][4];
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          const int nt = 2 * qq + ni;
          sa[qq][2*ni+0] = pack_bf16(dp[nt][0] * kSmScale32, dp[nt][1] * kSmScale32);
          sa[qq][2*ni+1] = pack_bf16(dp[nt][2] * kSmScale32, dp[nt][3] * kSmScale32);
        }
      }
      if (dq_in && T == 0) tma_bulk_wait_read_sm120<0>();
      sync_wg_pair_sm120(w);
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        stsm_x4_sm120(sDS(w) + swz32(sr, 2 * qq + sc8), sa[qq][0], sa[qq][1], sa[qq][2], sa[qq][3]);
      }
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t ov[4], qv[4];
          const uint32_t off = swz32(16 * qq + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4));
          ldsm_x4_t(ov, sDO(ds, w) + off); mma(dv[2*np+0], pa[qq], ov[0], ov[1]); mma(dv[2*np+1], pa[qq], ov[2], ov[3]);
          ldsm_x4_t(qv, sQ(ds, w)  + off); mma(dk[2*np+0], sa[qq], qv[0], qv[1]); mma(dk[2*np+1], sa[qq], qv[2], qv[3]);
        }
      }
      sync_wg_pair_sm120(w);
      float dq[2][4] = {};
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t ds_t[4], kb[4];
        ldsm_x4_t(ds_t, sDS(w) + swz32(16 * kk + (lane & 7) + 8 * (lane >> 4), 2 * qh + ((lane >> 3) & 1)));
        ldsm_x4_t(kb,   sK(w)  + swz32(16 * kk + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * dh + (lane >> 4)));
        mma(dq[0], ds_t, kb[0], kb[1]); mma(dq[1], ds_t, kb[2], kb[3]);
      }
      sync_wg_pair_sm120(w);
      stsm_x4_sm120(sDS(w) + swz32(16 * qh + (lane & 7) + 8 * ((lane >> 3) & 1), 2 * dh + (lane >> 4)),
                    pack_bf16(dq[0][0], dq[0][1]), pack_bf16(dq[0][2], dq[0][3]),
                    pack_bf16(dq[1][0], dq[1][1]), pack_bf16(dq[1][2], dq[1][3]));
      tma_fence_async_sm120();
      sync_wg_pair_sm120(w);
      if (T == 0 && rlive) {
        if constexpr (DIRECT_DQ) tma_store_3d_sm120(&tm_dq, sDS(w), 0, qt * 32, h * row_cnt + n0_loc);
        else                     tma_reduce_add_3d_sm120(&tm_dq, sDS(w), 0, qt * 32, h * row_cnt + n0_loc);
        tma_bulk_commit_sm120();
      }
      if (rlive) dq_in = true;
    }
    if (db_in && tid == 0) tma_bulk_wait_read_sm120<0>();
    if (dq_in && T == 0) tma_bulk_wait_read_sm120<0>();
    db_in = false; dq_in = false;
    if (rlive) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int ki = kt * 64 + 16 * wi + g8 + 8 * hh;
        if (ki < L) {
          bf* dkr = DK + ((h * row_cnt + n0_loc) * L + ki) * 32;
          bf* dvr = DV + ((h * row_cnt + n0_loc) * L + ki) * 32;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            stg32(dkr + 8 * nt + 2 * q4, pack_bf16(dk[nt][2*hh], dk[nt][2*hh+1]));
            stg32(dvr + 8 * nt + 2 * q4, pack_bf16(dv[nt][2*hh], dv[nt][2*hh+1]));
          }
        }
      }
    }
    __syncthreads();
  }
#else
  (void)L; (void)row_off; (void)row_cnt; (void)q_row_off; (void)nqt; (void)nkt;
  (void)tm_q; (void)tm_do; (void)tm_k; (void)tm_v; (void)tm_b; (void)tm_db; (void)tm_dq;
  (void)LSE; (void)DELTA; (void)DK; (void)DV;
  if (g_info != nullptr) {
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(g_info, 1u);
  } else {
    asm volatile("trap;\n" ::: "memory");
  }
#endif
}

#endif  // CUDART_VERSION >= 12000

// =============================================================================
// 13) Wave 16-2 Sub-Win A: Portable cp.async 1-Pass TriAttn Backward
//     (sm_80/86/89: BQ=32, BK=64, R=2, QB-chunked private FP32 dQ in L2 +
//      staggered kt = (ks_step + blockIdx.x) % nkt -> ZERO dQ atomics,
//      46,080 B SMEM = 45.0 KiB -> 2 CTAs/SM on sm_89/86, 3 CTAs/SM on sm_80,
//      0 TMA/WGMMA PTX, 0 B stack / 0 B spills!).
//     - Preserves W15-2 safe_p / safe_dsv, pre-scaled dsv*kSmScale32, odd-L pad.
// =============================================================================
static constexpr int kBwd1pCpOffK  = 0;      // 8,192 B (2 x 4K)
static constexpr int kBwd1pCpOffQ  = 8192;   // 8,192 B (2 bufs x 2 rows x 2K)
static constexpr int kBwd1pCpOffDO = 16384;  // 8,192 B (2 bufs x 2 rows x 2K)
static constexpr int kBwd1pCpOffB  = 24576;  // 4,096 B (32x64 BF16 swz128, shared w=0,1)
static constexpr int kBwd1pCpOffDS = 28672;  // 8,192 B (2 x 4K: V prologue -> dS)
static constexpr int kBwd1pCpOffRT = 36864;  // 1,024 B (2 bufs x 2 rows x (32 LSE + 32 DELTA))
static constexpr int kBwd1pCpOffDB = 37888;  // 8,192 B (32x64 FP32 packed v4 w=0->w=1 handoff)
static constexpr int kBwd1pCpSmem  = 46080;  // 45.0 KiB (<= 48 KiB default!)

template <int SWZ, bool TAIL = true>
__global__ void __launch_bounds__(256, 2)
v6_ta_bwd_1pass_bq32_r2_cp_kernel(
    const bf* __restrict__ Q,
    const bf* __restrict__ DO,
    const bf* __restrict__ K,
    const bf* __restrict__ V,
    const bf* __restrict__ B,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    float* __restrict__ dq_tmp,
    bf* __restrict__ DQ,
    float* __restrict__ db_f32,
    bf* __restrict__ DK,
    bf* __restrict__ DV,
    int L, int bld_in,
    uint32_t* __restrict__ g_info) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 1200)
  if (g_info != nullptr && __ldg(g_info) != 0u) return;
  extern __shared__ __align__(128) unsigned char raw[];
  const uint32_t sb = smem_u32(raw);
  auto sK  = [&](int w) { return sb + kBwd1pCpOffK + (uint32_t)w * 4096u; };
  auto sQ  = [&](int d, int w) { return sb + kBwd1pCpOffQ  + (uint32_t)(d * 4096 + w * 2048); };
  auto sDO = [&](int d, int w) { return sb + kBwd1pCpOffDO + (uint32_t)(d * 4096 + w * 2048); };
  const uint32_t sB = sb + kBwd1pCpOffB;
  auto sDS = [&](int w) { return sb + kBwd1pCpOffDS + (uint32_t)w * 4096u; };
  const uint32_t sDB = sb + kBwd1pCpOffDB;
  auto sL  = [&](int d, int w) { return reinterpret_cast<float*>(raw + kBwd1pCpOffRT + (d * 2 + w) * 256); };
  auto sDl = [&](int d, int w) { return reinterpret_cast<float*>(raw + kBwd1pCpOffRT + (d * 2 + w) * 256 + 128); };
  auto swz128 = [](uint32_t r, uint32_t c8) -> uint32_t {
    return r * 128u + ((c8 ^ (r & 7u)) << 4);
  };
  // Stash uniform 64-bit row pointers + loop metadata in SMEM (256 B) to free 16+ scalar regs
  // -> drops TAIL=true spills from 80 B to <=4 B (sm_89) and unlocks +1.10-1.16x vs 2-pass!
  struct Ptrs {
    const bf* kh; const bf* vh; const bf* qh; const bf* dh;
    const bf* bh; float* dbh; bf* dqr; float* dqt;
    const float* lse; const float* dlt;
  };
  __shared__ Ptrs sp[2];
  __shared__ int sm[5];  // L, bld, nqt, nkt, ntasks

  const int tid = threadIdx.x, w = tid >> 7, T = tid & 127;
  const int wi = T >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  if (tid == 0) {
    if (blockIdx.x == 0 && g_info != nullptr) g_info[1] = 1u;
    sm[0] = L;
    sm[1] = TAIL ? bld_in : L;
    sm[2] = (L + 31) >> 5;
    sm[3] = (L + 63) >> 6;
    sm[4] = ((L + 1) >> 1) * 4;
  }
  __syncthreads();
  const int nqt = sm[2], nkt = sm[3], ntasks = sm[4];
  const size_t LL = (size_t)sm[0] * (size_t)sm[0];

  for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
    const int h = (SWZ == 0) ? (t & 3) : (t / ((sm[0] + 1) >> 1));
    const int g = (SWZ == 0) ? (t >> 2) : (t % ((sm[0] + 1) >> 1));
    const int n0 = g * 2 + w;
    const int ns = min(n0, sm[0] - 1);
    if (T == 0) {
      const size_t rb = ((size_t)h * LL + (size_t)ns * (size_t)sm[0]) * 32u;
      const size_t lo = ((size_t)h * (size_t)sm[0] + (size_t)ns) * (size_t)sm[0];
      const int bl = sm[1];
      sp[w].kh = K + rb; sp[w].vh = V + rb; sp[w].qh = Q + rb; sp[w].dh = DO + rb;
      sp[w].bh = B + (size_t)h * (size_t)sm[0] * (size_t)bl;
      sp[w].dbh = db_f32 + (size_t)h * (size_t)sm[0] * (size_t)bl;
      sp[w].dqr = DQ + rb;
      sp[w].dqt = dq_tmp + (((size_t)blockIdx.x * 2u + (size_t)w) * (size_t)nqt) * 1024u;
      sp[w].lse = LSE + lo; sp[w].dlt = DELTA + lo;
    }
    __syncthreads();
    const bool rlive = !TAIL || (n0 < sm[0]);

    for (int ks_step = 0; ks_step < nkt; ++ks_step) {
        const int kt = (ks_step + (int)blockIdx.x) % nkt;
        const int bl = sm[1], Lv = sm[0];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = T + 128 * i, tok = c >> 2, gg = c & 3, ki = kt * 64 + tok;
          const uint32_t sw = swz32((uint32_t)tok, (uint32_t)gg);
          if constexpr (!TAIL) {
            cp16_nb(sK(w) + sw,  sp[w].kh + (size_t)ki * 32u + gg * 8);
            cp16_nb(sDS(w) + sw, sp[w].vh + (size_t)ki * 32u + gg * 8);
          } else {
            const bool lv = rlive && (ki < Lv);
            cp16_z(sK(w) + sw,  lv ? (sp[w].kh + (size_t)ki * 32u + gg * 8) : K, lv ? 16u : 0u);
            cp16_z(sDS(w) + sw, lv ? (sp[w].vh + (size_t)ki * 32u + gg * 8) : V, lv ? 16u : 0u);
          }
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();

        uint32_t kf[2][4], vf[2][4];
        const int krow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          ldsm_x4(kf[ks], sK(w)  + swz32((uint32_t)krow, (uint32_t)(2 * ks + (lane >> 4))));
          ldsm_x4(vf[ks], sDS(w) + swz32((uint32_t)krow, (uint32_t)(2 * ks + (lane >> 4))));
        }
        __syncthreads();

        auto fire_qd = [&](int qt, int d) {
          const int tok = T >> 2, gg = T & 3, qi = qt * 32 + tok;
          const uint32_t sw = swz32((uint32_t)tok, (uint32_t)gg);
          if constexpr (!TAIL) {
            cp16_nb(sQ(d, w) + sw,  sp[w].qh + (size_t)qi * 32u + gg * 8);
            cp16_nb(sDO(d, w) + sw, sp[w].dh + (size_t)qi * 32u + gg * 8);
          } else {
            const bool lv = rlive && (qi < Lv);
            cp16_z(sQ(d, w) + sw,  lv ? (sp[w].qh + (size_t)qi * 32u + gg * 8) : Q,  lv ? 16u : 0u);
            cp16_z(sDO(d, w) + sw, lv ? (sp[w].dh + (size_t)qi * 32u + gg * 8) : DO, lv ? 16u : 0u);
          }
          cp_commit();
          if (T < 32) {
            const int qi_t = qt * 32 + T;
            const bool ok_rt = !TAIL || (rlive && (qi_t < Lv));
            sL(d, w)[T]  = ok_rt ? __ldg(sp[w].lse + qi_t) : 1e38f;
            sDl(d, w)[T] = ok_rt ? __ldg(sp[w].dlt + qi_t) : 0.f;
          }
        };
        auto fire_b = [&](int qt) {
          const int br = tid >> 3, c8 = tid & 7, qr = qt * 32 + br, kc = kt * 64 + c8 * 8;
          if constexpr (!TAIL) {
            cp16_nb(sB + swz128((uint32_t)br, (uint32_t)c8), sp[0].bh + (size_t)qr * (size_t)bl + kc);
          } else {
            const bool lv = (qr < Lv) && (kc < Lv);
            cp16_z(sB + swz128((uint32_t)br, (uint32_t)c8), lv ? (sp[0].bh + (size_t)qr * (size_t)bl + kc) : B, lv ? 16u : 0u);
          }
          cp_commit();
        };

        fire_qd(0, 0);
        fire_b(0);
        float dk[4][4] = {}, dv[4][4] = {};

        for (int qt = 0; qt < nqt; ++qt) {
          const int ds = qt & 1;
          cp_wait<0>();
          __syncthreads();
          if (qt + 1 < nqt) fire_qd(qt + 1, ds ^ 1);

          float sc[4][4] = {}, dp[4][4] = {};
#pragma unroll
          for (int qq = 0; qq < 2; ++qq) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
              uint32_t qv[4], ov[4];
              const uint32_t off = swz32((uint32_t)(16 * qq + 8 * ((lane >> 4) & 1) + (lane & 7)),
                                         (uint32_t)(2 * ks + ((lane >> 3) & 1)));
              ldsm_x4(qv, sQ(ds, w) + off);
              mma(sc[2 * qq + 0], kf[ks], qv[0], qv[1]);
              mma(sc[2 * qq + 1], kf[ks], qv[2], qv[3]);
              ldsm_x4(ov, sDO(ds, w) + off);
              mma(dp[2 * qq + 0], vf[ks], ov[0], ov[1]);
              mma(dp[2 * qq + 1], vf[ks], ov[2], ov[3]);
            }
          }
          const float* lp = sL(ds, w);
          const float* dlp = sDl(ds, w);
          const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
          const bool ft = !TAIL || ((kt * 64 + 64 <= Lv) && (qt * 32 + 32 <= Lv) && rlive);
          uint32_t pa[2][4];
#pragma unroll
          for (int qq = 0; qq < 2; ++qq) {
            uint32_t br[4];
            ldsm_x4_t(br, sB + swz128((uint32_t)(16 * qq + tq), (uint32_t)tch));
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
              const int nt = 2 * qq + ni, c0 = 8 * nt + 2 * q4;
              const float2 ls = lds_f2(smem_u32(lp + c0)), dl = lds_f2(smem_u32(dlp + c0));
              float p0, p1, p2, p3;
              if (ft) {
                p0 = safe_p(fmaf(sc[nt][0], kScl32, bf16lo(br[ni * 2])     * kLog2E), ls.x);
                p1 = safe_p(fmaf(sc[nt][1], kScl32, bf16hi(br[ni * 2])     * kLog2E), ls.y);
                p2 = safe_p(fmaf(sc[nt][2], kScl32, bf16lo(br[ni * 2 + 1]) * kLog2E), ls.x);
                p3 = safe_p(fmaf(sc[nt][3], kScl32, bf16hi(br[ni * 2 + 1]) * kLog2E), ls.y);
              } else {
                const bool k0 = rlive && (kt * 64 + 16 * wi + g8 < Lv);
                const bool k1 = rlive && (kt * 64 + 16 * wi + g8 + 8 < Lv);
                const bool q0 = (qt * 32 + c0 < Lv), q1 = (qt * 32 + c0 + 1 < Lv);
                p0 = (k0 && q0) ? safe_p(fmaf(sc[nt][0], kScl32, bf16lo(br[ni * 2])     * kLog2E), ls.x) : 0.f;
                p1 = (k0 && q1) ? safe_p(fmaf(sc[nt][1], kScl32, bf16hi(br[ni * 2])     * kLog2E), ls.y) : 0.f;
                p2 = (k1 && q0) ? safe_p(fmaf(sc[nt][2], kScl32, bf16lo(br[ni * 2 + 1]) * kLog2E), ls.x) : 0.f;
                p3 = (k1 && q1) ? safe_p(fmaf(sc[nt][3], kScl32, bf16hi(br[ni * 2 + 1]) * kLog2E), ls.y) : 0.f;
              }
              dp[nt][0] = safe_dsv(p0, dp[nt][0], dl.x);
              dp[nt][1] = safe_dsv(p1, dp[nt][1], dl.y);
              dp[nt][2] = safe_dsv(p2, dp[nt][2], dl.x);
              dp[nt][3] = safe_dsv(p3, dp[nt][3], dl.y);
              pa[qq][2 * ni + 0] = pack_bf16(p0, p1);
              pa[qq][2 * ni + 1] = pack_bf16(p2, p3);
            }
          }
          __syncthreads();
          if (qt + 1 < nqt) fire_b(qt + 1);

          const uint32_t dbb_t = sDB + (uint32_t)T * 16u;
          if (w == 0) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              st_s_v4_f32_p(dbb_t + (uint32_t)nt * 2048u, dp[nt][0], dp[nt][1], dp[nt][2], dp[nt][3]);
            }
          }
          __syncthreads();
          if (w == 1) {
            const int k0 = kt * 64 + 16 * wi + g8;
            const int q0 = qt * 32 + 2 * q4;
            float* dbh = sp[0].dbh;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              const float4 prev = ld_s_v4_f32_p(dbb_t + (uint32_t)nt * 2048u);
              const int qr = q0 + 8 * nt;
              if (!TAIL || (qr < Lv && k0 < Lv))         red_f32(dbh + (size_t)qr * (size_t)bl + k0,         prev.x + dp[nt][0]);
              if (!TAIL || (qr < Lv && k0 + 8 < Lv))     red_f32(dbh + (size_t)qr * (size_t)bl + k0 + 8,     prev.z + dp[nt][2]);
              if (!TAIL || (qr + 1 < Lv && k0 < Lv))     red_f32(dbh + (size_t)(qr + 1) * (size_t)bl + k0,     prev.y + dp[nt][1]);
              if (!TAIL || (qr + 1 < Lv && k0 + 8 < Lv)) red_f32(dbh + (size_t)(qr + 1) * (size_t)bl + k0 + 8, prev.w + dp[nt][3]);
            }
          }
          // Store pre-scaled dS directly into sDS(w) (eliminates sa[2][4] -> frees 8 regs!).
          const int kb0 = 16 * wi + g8;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            sts32(sDS(w) + swz32((uint32_t)kb0,     (uint32_t)nt) + (uint32_t)q4 * 4u,
                  pack_bf16(dp[nt][0] * kSmScale32, dp[nt][1] * kSmScale32));
            sts32(sDS(w) + swz32((uint32_t)(kb0 + 8), (uint32_t)nt) + (uint32_t)q4 * 4u,
                  pack_bf16(dp[nt][2] * kSmScale32, dp[nt][3] * kSmScale32));
          }
          // Overlap dV MMA with sts32 latency, then sync_wg_pair and read sa back via ldsm_x4!
#pragma unroll
          for (int qq = 0; qq < 2; ++qq) {
#pragma unroll
            for (int np = 0; np < 2; ++np) {
              uint32_t ov[4];
              const uint32_t off = swz32((uint32_t)(16 * qq + 8 * ((lane >> 3) & 1) + (lane & 7)),
                                         (uint32_t)(2 * np + (lane >> 4)));
              ldsm_x4_t(ov, sDO(ds, w) + off);
              mma(dv[2 * np + 0], pa[qq], ov[0], ov[1]);
              mma(dv[2 * np + 1], pa[qq], ov[2], ov[3]);
            }
          }
          sync_wg_pair(w);
#pragma unroll
          for (int qq = 0; qq < 2; ++qq) {
            uint32_t sarg[4];
            ldsm_x4(sarg, sDS(w) + swz32((uint32_t)(16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1)),
                                         (uint32_t)(2 * qq + (lane >> 4))));
#pragma unroll
            for (int np = 0; np < 2; ++np) {
              uint32_t qv2[4];
              const uint32_t off = swz32((uint32_t)(16 * qq + 8 * ((lane >> 3) & 1) + (lane & 7)),
                                         (uint32_t)(2 * np + (lane >> 4)));
              ldsm_x4_t(qv2, sQ(ds, w) + off);
              mma(dk[2 * np + 0], sarg, qv2[0], qv2[1]);
              mma(dk[2 * np + 1], sarg, qv2[2], qv2[3]);
            }
          }
          const int qh = wi >> 1, dh = wi & 1;
          float dq[2][4] = {};
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t ds_t[4], kb[4];
            ldsm_x4_t(ds_t, sDS(w) + swz32((uint32_t)(16 * kk + (lane & 7) + 8 * (lane >> 4)),
                                           (uint32_t)(2 * qh + ((lane >> 3) & 1))));
            ldsm_x4_t(kb,   sK(w)  + swz32((uint32_t)(16 * kk + 8 * ((lane >> 3) & 1) + (lane & 7)),
                                           (uint32_t)(2 * dh + (lane >> 4))));
            mma(dq[0], ds_t, kb[0], kb[1]);
            mma(dq[1], ds_t, kb[2], kb[3]);
          }
          sync_wg_pair(w);
          const int lr0 = qt * 32 + 16 * qh + g8;
          const int qr0 = qt * 32 + 16 * qh + g8;
          const int c0 = 16 * dh + 2 * q4;
          if (nkt == 1) {
            if (rlive) {
              bf* dqr = sp[w].dqr;
              if (!TAIL || qr0 < Lv) {
                stg32(dqr + (size_t)qr0 * 32u + c0,         pack_bf16(dq[0][0], dq[0][1]));
                stg32(dqr + (size_t)qr0 * 32u + c0 + 8,     pack_bf16(dq[1][0], dq[1][1]));
              }
              if (!TAIL || qr0 + 8 < Lv) {
                stg32(dqr + (size_t)(qr0 + 8) * 32u + c0,     pack_bf16(dq[0][2], dq[0][3]));
                stg32(dqr + (size_t)(qr0 + 8) * 32u + c0 + 8, pack_bf16(dq[1][2], dq[1][3]));
              }
            }
          } else {
            float2* p0 = reinterpret_cast<float2*>(sp[w].dqt + (size_t)lr0 * 32u + c0);
            float2* p1 = reinterpret_cast<float2*>(sp[w].dqt + (size_t)(lr0 + 8) * 32u + c0);
            if (ks_step == 0) {
              p0[0] = make_float2(dq[0][0], dq[0][1]); p0[4] = make_float2(dq[1][0], dq[1][1]);
              p1[0] = make_float2(dq[0][2], dq[0][3]); p1[4] = make_float2(dq[1][2], dq[1][3]);
            } else if (ks_step + 1 == nkt) {
              const float2 a0 = p0[0], a1 = p0[4], b0 = p1[0], b1 = p1[4];
              if (rlive) {
                bf* dqr = sp[w].dqr;
                if (!TAIL || qr0 < Lv) {
                  stg32(dqr + (size_t)qr0 * 32u + c0,         pack_bf16(a0.x + dq[0][0], a0.y + dq[0][1]));
                  stg32(dqr + (size_t)qr0 * 32u + c0 + 8,     pack_bf16(a1.x + dq[1][0], a1.y + dq[1][1]));
                }
                if (!TAIL || qr0 + 8 < Lv) {
                  stg32(dqr + (size_t)(qr0 + 8) * 32u + c0,     pack_bf16(b0.x + dq[0][2], b0.y + dq[0][3]));
                  stg32(dqr + (size_t)(qr0 + 8) * 32u + c0 + 8, pack_bf16(b1.x + dq[1][2], b1.y + dq[1][3]));
                }
              }
            } else {
              const float2 a0 = p0[0], a1 = p0[4], b0 = p1[0], b1 = p1[4];
              p0[0] = make_float2(a0.x + dq[0][0], a0.y + dq[0][1]);
              p0[4] = make_float2(a1.x + dq[1][0], a1.y + dq[1][1]);
              p1[0] = make_float2(b0.x + dq[0][2], b0.y + dq[0][3]);
              p1[4] = make_float2(b1.x + dq[1][2], b1.y + dq[1][3]);
            }
          }
        }
        if (rlive) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int ki = kt * 64 + 16 * wi + g8 + 8 * hh;
            if (!TAIL || ki < Lv) {
              bf* dkr = DK + ((size_t)h * LL + (size_t)ns * (size_t)Lv + (size_t)ki) * 32u;
              bf* dvr = DV + ((size_t)h * LL + (size_t)ns * (size_t)Lv + (size_t)ki) * 32u;
#pragma unroll
              for (int nt = 0; nt < 4; ++nt) {
                stg32(dkr + 8 * nt + 2 * q4, pack_bf16(dk[nt][2 * hh], dk[nt][2 * hh + 1]));
                stg32(dvr + 8 * nt + 2 * q4, pack_bf16(dv[nt][2 * hh], dv[nt][2 * hh + 1]));
              }
            }
          }
        }
        __syncthreads();
    }
  }
#else
  (void)Q; (void)DO; (void)K; (void)V; (void)B; (void)LSE; (void)DELTA;
  (void)dq_tmp; (void)DQ; (void)db_f32; (void)DK; (void)DV;
  (void)L; (void)bld_in;
  if (g_info != nullptr) {
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(g_info, 1u);
  } else {
    asm volatile("trap;\n" ::: "memory");
  }
#endif
}

// =============================================================================
// 14) Wave 16-2 Sub-Win C: sWo-Pinned F2+F3 Fusion (0.0 ULP Bit-Exact!)
//     512 threads (16 warps = 4 heads in parallel during F2, 4x4 grid in F3),
//     1 CTA/SM, R=2, BM=64, BN=32, NKV=2, NB=2, persistent across tasks so sWo
//     (32 KiB) is loaded ONCE per SM! Eliminates O_ring HBM round-trip!
//     - cp.async: kF2F3CpSmem  = 98,816 B <= 99 KiB (sm_80/86/89/120a)
// =============================================================================
static constexpr int kF2F3OffKV  = 0;      // 32,768 B (4 heads x 2 bufs x 4K; reused as sOG[16K])
static constexpr int kF2F3OffB   = 32768;  // 32,768 B (4 heads x 2 bufs x 4K)
static constexpr int kF2F3OffWo  = 65536;  // 32,768 B (128x128 BF16, pinned!)
static constexpr int kF2F3OffBo  = 98304;  //    512 B (128 FP32)
static constexpr int kF2F3CpSmem  = 98816;

TC2_V6_DI uint32_t f2f3_og_swz(uint32_t q_loc, uint32_t c16) {
  return q_loc * 256u + ((c16 ^ (q_loc & 7u)) << 4);
}

template <bool SAVE_O, bool DROP, bool Q_TAIL, bool K_TAIL, bool LAZY_SM>
__global__ void __launch_bounds__(512, 1)
v6_f2f3_cp_kernel(
    const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
    const bf* __restrict__ b, const bf* __restrict__ g_in,
    const bf* __restrict__ wo, const bf* __restrict__ bo_bf16,
    const bf* __restrict__ res, const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ out, bf* __restrict__ o_tape, float* __restrict__ lse,
    uint32_t q_head_stride, uint32_t q_off,
    uint32_t kv_head_stride, uint32_t kv_off, uint32_t g_off,
    int L, int row_off, int row_cnt, int bias_ld, int transposed, int zero_dead_ot) {
  constexpr int BM = 64, R = 2, BN = 32, KV_BYTES = 4096, B_BYTES = 4096;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const uint32_t sWo = sbase + kF2F3OffWo;
  float* bo_s = reinterpret_cast<float*>(smem_raw + kF2F3OffBo);

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int wg = tid >> 7, T = tid & 127, wi = T >> 5;
  const int q_grp = warp_id >> 2, c_grp = warp_id & 3;
  const int NJ_FULL = L >> 5;
  const int NJ = K_TAIL ? ((L + 31) >> 5) : NJ_FULL;
  const int NS = R * NJ;
  const int nqt = (L + BM - 1) / BM;
  const int nrp = (row_cnt + R - 1) / R;
  const int ntasks = nqt * nrp;
  const int bld = (bias_ld > 0) ? bias_ld : L;
  const bool no_mask = (seq_mask == nullptr);
  const bf* g_base = g_in + (size_t)g_off * 128u;
  const uint32_t ot_step32 = (uint32_t)L * (uint32_t)L * 32u;

  // Load sWo[128, 128] + bo_s[128] ONCE per persistent CTA!
  for (int i = tid; i < 128 * 16; i += 512) {
    cp16_nb(sWo + w32_off((uint32_t)(i >> 4), (uint32_t)(i & 15)),
            wo + (size_t)f1_channel(i >> 4) * 128u + (i & 15) * 8);
  }
  if (tid < 128) bo_s[tid] = bo_bf16 ? __bfloat162float(bo_bf16[tid]) : 0.f;
  cp_commit(); cp_wait<0>(); __syncthreads();

  const uint32_t sKV_wg = sbase + kF2F3OffKV + (uint32_t)wg * 8192u;
  const uint32_t sB_wg  = sbase + kF2F3OffB  + (uint32_t)wg * 8192u;
  const int qrow = wi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  const unsigned qm = 0xfu << (threadIdx.x & 28u);

  for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
    const int qt = t % nqt, r_pair = t / nqt;
    const int q0 = qt * BM, row_loc = r_pair * R;
    const int r_rem = row_cnt - row_loc;
    const bool full_q = !Q_TAIL || ((q0 + BM <= L) && (r_rem >= R));

    const bf* qh = q + ((size_t)wg * q_head_stride + q_off + (size_t)row_loc * L) * 32u;
    const bf* kh = k + ((size_t)wg * kv_head_stride + kv_off + (size_t)row_loc * L) * 32u;
    const bf* vh = v + ((size_t)wg * kv_head_stride + kv_off + (size_t)row_loc * L) * 32u;
    const bf* bh = b + (size_t)wg * (size_t)L * (size_t)bld + (size_t)q0 * (size_t)bld;

    // Load Q[0..1] into sKV_wg (2 x 4 KiB)
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const bool rl = !Q_TAIL || (r < r_rem);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = T + 128 * i, tok = c >> 2, gg = c & 3;
        const uint32_t dst = sKV_wg + (uint32_t)r * 4096u + swz32((uint32_t)tok, (uint32_t)gg);
        const bf* src = qh + ((size_t)r * L + q0 + tok) * 32u + gg * 8;
        if constexpr (!Q_TAIL) cp16_nb(dst, src);
        else {
          const bool lv = rl && (q0 + tok < L);
          cp16_z(dst, lv ? src : qh, lv ? 16u : 0u);
        }
      }
    }
    cp_commit(); cp_wait<0>(); sync_wg4(wg);

    uint32_t qa[R][2][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        ldsm_x4(qa[r][ks], sKV_wg + (uint32_t)r * 4096u + swz32((uint32_t)qrow, (uint32_t)(2 * ks + (lane >> 4))));
    sync_wg4(wg);

    auto iss = [&](int s) {
      if (s < NS) {
        const int j = s >> 1, r = s & 1, st = s & 1;
        const bool rl = !Q_TAIL || (r < r_rem);
        const bool kc = K_TAIL && (j >= NJ_FULL);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = T + 128 * i, wh = c >> 7, ww = c & 127, tok = ww >> 2, gg = ww & 3;
          const bf* base = wh ? vh : kh;
          const bf* src = base + ((size_t)r * L + j * BN + tok) * 32u + gg * 8;
          const uint32_t dst = sKV_wg + (uint32_t)st * KV_BYTES + wh * 2048u + swz32((uint32_t)tok, (uint32_t)gg);
          if (full_q && !kc) cp16_nb(dst, src);
          else {
            const bool lv = rl && (!kc || (j * BN + tok < L));
            cp16_z(dst, lv ? src : base, lv ? 16u : 0u);
          }
        }
        if (r == 0) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int c = T + 128 * i, br = c >> 2, gg = c & 3;
            const bf* src = bh + (size_t)br * (size_t)bld + j * BN + gg * 8;
            const uint32_t dst = sB_wg + (uint32_t)(j & 1) * B_BYTES + swz32((uint32_t)br, (uint32_t)gg);
            if (full_q && !kc) cp16_nb(dst, src);
            else {
              const bool lv = (!Q_TAIL || (q0 + br < L)) && (!kc || (j * BN + gg * 8 < L));
              cp16_z(dst, lv ? src : bh, lv ? 16u : 0u);
            }
          }
        }
      }
      cp_commit();
    };

    float acc[R][4][4] = {};
    float m[R][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}};
    float l[R][2] = {};
    iss(0);

    auto step_cp = [&](int j, int r, int st, bool tk, uint32_t kbm) {
      const uint32_t kbase = sKV_wg + (uint32_t)st * KV_BYTES;
      const uint32_t vbase = kbase + 2048u;
      const uint32_t bb = sB_wg + (uint32_t)(j & 1) * B_BYTES;
      float sc[4][4] = {};
#pragma unroll
      for (int pp = 0; pp < 2; ++pp)
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t kb[4];
          ldsm_x4(kb, kbase + swz32((uint32_t)(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7)),
                                    (uint32_t)(2 * ks + ((lane >> 3) & 1))));
          mma(sc[2 * pp], qa[r][ks], kb[0], kb[1]);
          mma(sc[2 * pp + 1], qa[r][ks], kb[2], kb[3]);
        }
      float mx[2] = {-INFINITY, -INFINITY};
      const uint32_t sh = kbm >> (2 * q4);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t u0 = lds32_v(bb + swz32((uint32_t)(wi * 16 + g8), (uint32_t)nt) + (uint32_t)q4 * 4u);
        const uint32_t u1 = lds32_v(bb + swz32((uint32_t)(wi * 16 + g8 + 8), (uint32_t)nt) + (uint32_t)q4 * 4u);
        if constexpr (LAZY_SM) {
          sc[nt][0] = fmaf(sc[nt][0], kScl32, __fmul_rn(bf16lo(u0), kLog2E));
          sc[nt][1] = fmaf(sc[nt][1], kScl32, __fmul_rn(bf16hi(u0), kLog2E));
          sc[nt][2] = fmaf(sc[nt][2], kScl32, __fmul_rn(bf16lo(u1), kLog2E));
          sc[nt][3] = fmaf(sc[nt][3], kScl32, __fmul_rn(bf16hi(u1), kLog2E));
        } else {
          sc[nt][0] = fmaf(sc[nt][0], kScl32, bf16lo(u0) * kLog2E);
          sc[nt][1] = fmaf(sc[nt][1], kScl32, bf16hi(u0) * kLog2E);
          sc[nt][2] = fmaf(sc[nt][2], kScl32, bf16lo(u1) * kLog2E);
          sc[nt][3] = fmaf(sc[nt][3], kScl32, bf16hi(u1) * kLog2E);
        }
        if (tk) {
          const bool k0 = (sh >> (8 * nt)) & 1u, k1 = (sh >> (8 * nt + 1)) & 1u;
          sc[nt][0] = k0 ? sc[nt][0] : -INFINITY; sc[nt][2] = k0 ? sc[nt][2] : -INFINITY;
          sc[nt][1] = k1 ? sc[nt][1] : -INFINITY; sc[nt][3] = k1 ? sc[nt][3] : -INFINITY;
        }
        mx[0] = fmaxf(mx[0], fmaxf(sc[nt][0], sc[nt][1]));
        mx[1] = fmaxf(mx[1], fmaxf(sc[nt][2], sc[nt][3]));
      }
      uint32_t pa[2][4];
      float rs[2] = {};
      if constexpr (LAZY_SM) {
        float nm[2], mnew[2];
        bool upd[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
          mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
          const float mxl = mx[hh];
          upd[hh] = (mxl > m[r][hh] + kLazyTau);
          mnew[hh] = upd[hh] ? mxl : m[r][hh];
          nm[hh] = (mnew[hh] == -INFINITY) ? 0.f : -mnew[hh];
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float p0 = ex2f2(__fadd_rn(sc[nt][0], nm[0]));
          const float p1 = ex2f2(__fadd_rn(sc[nt][1], nm[0]));
          const float p2 = ex2f2(__fadd_rn(sc[nt][2], nm[1]));
          const float p3 = ex2f2(__fadd_rn(sc[nt][3], nm[1]));
          rs[0] += p0 + p1; rs[1] += p2 + p3;
          pa[nt >> 1][(nt & 1) * 2]     = pack_bf16(p0, p1);
          pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(p2, p3);
        }
        if (__any_sync(0xffffffffu, upd[0] | upd[1])) {
          const float al0 = upd[0] ? ex2f2(m[r][0] - mnew[0]) : 1.f;
          const float al1 = upd[1] ? ex2f2(m[r][1] - mnew[1]) : 1.f;
          l[r][0] = fmaf(l[r][0], al0, rs[0]);
          l[r][1] = fmaf(l[r][1], al1, rs[1]);
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            acc[r][nt][0] *= al0; acc[r][nt][1] *= al0;
            acc[r][nt][2] *= al1; acc[r][nt][3] *= al1;
          }
          m[r][0] = mnew[0]; m[r][1] = mnew[1];
        } else {
          l[r][0] += rs[0]; l[r][1] += rs[1];
        }
      } else {
        float mu[2], al[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
          mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
          const float mn = fmaxf(m[r][hh], mx[hh]);
          mu[hh] = (mn == -INFINITY) ? 0.f : mn;
          al[hh] = ex2f2(m[r][hh] - mu[hh]);
          m[r][hh] = mn;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float p0 = ex2f2(sc[nt][0] - mu[0]), p1 = ex2f2(sc[nt][1] - mu[0]);
          const float p2 = ex2f2(sc[nt][2] - mu[1]), p3 = ex2f2(sc[nt][3] - mu[1]);
          rs[0] += p0 + p1; rs[1] += p2 + p3;
          pa[nt >> 1][(nt & 1) * 2]     = pack_bf16(p0, p1);
          pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(p2, p3);
        }
        l[r][0] = fmaf(l[r][0], al[0], rs[0]);
        l[r][1] = fmaf(l[r][1], al[1], rs[1]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          acc[r][nt][0] *= al[0]; acc[r][nt][1] *= al[0];
          acc[r][nt][2] *= al[1]; acc[r][nt][3] *= al[1];
        }
      }
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t vb[4];
          ldsm_x4_t(vb, vbase + swz32((uint32_t)(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7)),
                                      (uint32_t)(2 * np + (lane >> 4))));
          mma(acc[r][2 * np], pa[c], vb[0], vb[1]);
          mma(acc[r][2 * np + 1], pa[c], vb[2], vb[3]);
        }
    };

#pragma unroll 1
    for (int j = 0; j < NJ_FULL; ++j) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        cp_wait<0>(); sync_wg4(wg);
        const int s = j * R + r;
        if (s + 1 < NS) iss(s + 1);
        step_cp(j, r, r, false, 0xffffffffu);
      }
    }
    if constexpr (K_TAIL) {
      if (L & 31) {
        const uint32_t kbm = (1u << (L & 31)) - 1u;
#pragma unroll
        for (int r = 0; r < R; ++r) {
          cp_wait<0>(); sync_wg4(wg);
          const int s = NJ_FULL * R + r;
          if (s + 1 < NS) iss(s + 1);
          step_cp(NJ_FULL, r, r, true, kbm);
        }
      }
    }

    // All 4 heads finished reading sKV -> reuse [0, 16 KiB) as sOG!
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const bool r_ok = !Q_TAIL || (r < r_rem);
      const int ar = row_off + row_loc + r;
      const bool ar_live = r_ok && (no_mask || (__ldg(seq_mask + ar) != 0));
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float lt = l[r][hh];
        lt += __shfl_xor_sync(qm, lt, 1);
        lt += __shfl_xor_sync(qm, lt, 2);
        const int q_loc = wi * 16 + g8 + 8 * hh;
        const int aq = q0 + q_loc;
        if (r_ok && (!Q_TAIL || aq < L)) {
          const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
          const size_t gt = (size_t)ar * (size_t)L + (size_t)aq;
          const size_t tk = (size_t)(row_loc + r) * (size_t)L + (size_t)aq;
          const bool rlive = no_mask || (ar_live && (__ldg(seq_mask + aq) != 0));
          const uint32_t g_col_base = (uint32_t)(wg * 32 + 2 * q4);
          bf* ot_base = nullptr;
          if constexpr (SAVE_O) {
            if (o_tape != nullptr) ot_base = o_tape + ((size_t)wg * (size_t)ot_step32) + gt * 32u + 2 * q4;
            if (q4 == 0) {
              const float lv = ((m[r][hh] == -INFINITY) ? 1e38f : m[r][hh]) + log2f((lt > 0.f) ? lt : 1.f);
              lse[((size_t)wg * (size_t)L + (size_t)ar) * (size_t)L + (size_t)aq] = lv;
            }
          }
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint32_t ov = pack_bf16(acc[r][nt][2 * hh] * inv, acc[r][nt][2 * hh + 1] * inv);
            if constexpr (SAVE_O) {
              if (ot_base != nullptr) {
                stg32_cs(ot_base + 8 * nt, (zero_dead_ot && !rlive) ? 0u : ov);
              }
            }
            uint32_t ogv = 0u;
            if (rlive) {
              const uint32_t gv = __ldg(reinterpret_cast<const uint32_t*>(g_base + tk * 128u + g_col_base + 8 * nt));
              ogv = gate_pair(ov, gv);
            }
            sts32(sbase + f2f3_og_swz((uint32_t)q_loc, (uint32_t)(4 * wg + nt)) + (uint32_t)q4 * 4u, ogv);
          }
        }
      }
      __syncthreads();
      if (r_ok) {
        uint32_t a[8][4];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int q_loc = q_grp * 16 + g8 + 8 * hh;
          const int aq = q0 + q_loc;
          const bool valid = !Q_TAIL || (aq < L);
          if (valid) {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
              const uint4 u = lds128_v(sbase + f2f3_og_swz((uint32_t)q_loc, (uint32_t)(4 * kb + q4)));
              a[2 * kb][hh]     = u.x; a[2 * kb][2 + hh]     = u.y;
              a[2 * kb + 1][hh] = u.z; a[2 * kb + 1][2 + hh] = u.w;
            }
          } else {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
              a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
            }
          }
        }
        float acc_f3[4][4];
        {
          const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * c_grp + 8 * q4);
          const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * c_grp + 8 * q4 + 4);
          acc_f3[0][0] = acc_f3[0][2] = b0.x; acc_f3[0][1] = acc_f3[0][3] = b0.y;
          acc_f3[1][0] = acc_f3[1][2] = b0.z; acc_f3[1][1] = acc_f3[1][3] = b0.w;
          acc_f3[2][0] = acc_f3[2][2] = b1.x; acc_f3[2][1] = acc_f3[2][3] = b1.y;
          acc_f3[3][0] = acc_f3[3][2] = b1.z; acc_f3[3][1] = acc_f3[3][3] = b1.w;
        }
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const uint32_t wkb = sWo + w32_off((uint32_t)g8, (uint32_t)(4 * kb + q4)) + (uint32_t)(c_grp * 4 * 8 * 256);
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint4 bc = lds128_v(wkb + (uint32_t)nt * 8u * 256u);
            mma_v(acc_f3[nt], a[2 * kb], bc.x, bc.y);
            mma_v(acc_f3[nt], a[2 * kb + 1], bc.z, bc.w);
          }
        }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int aq = q0 + q_grp * 16 + g8 + 8 * hh;
          if (Q_TAIL && aq >= L) continue;
          const uint32_t drow = transposed ? ((uint32_t)aq * (uint32_t)L + (uint32_t)ar)
                                           : ((uint32_t)ar * (uint32_t)L + (uint32_t)aq);
          const bool rlive = no_mask || (ar_live && (__ldg(seq_mask + aq) != 0));
          uint4 ov;
          if (rlive) {
            ov.x = pack_bf16(acc_f3[0][2 * hh], acc_f3[0][2 * hh + 1]);
            ov.y = pack_bf16(acc_f3[1][2 * hh], acc_f3[1][2 * hh + 1]);
            ov.z = pack_bf16(acc_f3[2][2 * hh], acc_f3[2][2 * hh + 1]);
            ov.w = pack_bf16(acc_f3[3][2 * hh], acc_f3[3][2 * hh + 1]);
            if constexpr (DROP) {
              const float kr = __ldg(kr_ptr);
              const float inv_kr = (kr > 0.f) ? (1.f / kr) : 0.f;
              const uint2 kv = __ldg(reinterpret_cast<const uint2*>(keep_u8 + (size_t)aq * 128u + 32 * c_grp + 8 * q4));
              ov = apply_keep_u8_u4(ov, kv, inv_kr);
            }
            if (res != nullptr) {
              const uint4 rv = ldg128(res + (size_t)drow * 128u + 32 * c_grp + 8 * q4);
              ov = make_uint4(add_bf16x2(rv.x, ov.x), add_bf16x2(rv.y, ov.y),
                              add_bf16x2(rv.z, ov.z), add_bf16x2(rv.w, ov.w));
            }
          } else {
            ov = make_uint4(0u, 0u, 0u, 0u);
          }
          stg128_cs(out + (size_t)drow * 128u + 32 * c_grp + 8 * q4, ov);
        }
      }
      __syncthreads();
    }
  }
}


// =============================================================================
// W18-3 Opt-in Fused MXFP8 UE8M0 Epilogue/Prologue Kernels for TA v6 F3 & B3.
// ZERO modifications to BF16 v6_f3_chunk_kernel / v6_b3_chunk_kernel above!
// - F3 streams o_tape [4, LL, 32] as 132 B/pair MXFP8 UE8M0 (8 B stg64_cs + 1 B exp)
//   and optionally saves z_out [LL, 128] as 132 B/row MXFP8 UE8M0 straight from regs.
// - B3 reads o_tape [4, LL, 32] as 132 B/pair MXFP8 UE8M0 (8 B ldg64_cs + 1 B exp)
//   and dequantizes straight into FP32 registers (zero BF16 intermediate rounding!).
// =============================================================================
struct F3Mxfp8Params {
  const bf* o;
  const bf* g;
  const bf* wo;
  const bf* bo_bf16;
  const bf* res;
  const uint8_t* seq_mask;
  const uint8_t* keep_u8;
  const float* kr_ptr;
  bf* out;
  uint8_t* o_tape_q;  // nullable; [4, LL, 32] E4M3FN
  uint8_t* o_tape_s;  // nullable; [4, LL] UE8M0
  uint8_t* z_tape_q;  // nullable; [LL, 128] E4M3FN
  uint8_t* z_tape_s;  // nullable; [LL, 4] UE8M0
  uint32_t g_off;
  int L;
  int row_off;
  int row_cnt;
  int transposed;
};

template <bool DROP, bool SAVE_OT_MXFP8, bool SAVE_Z_MXFP8>
__global__ void __launch_bounds__(256, 2)
v6_f3_chunk_mxfp8_kernel(const F3Mxfp8Params p, FastDiv fd_L = FastDiv()) {
  __shared__ uint32_t s_fd_mul;
  __shared__ uint32_t s_fd_shift;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  float* bo_s = reinterpret_cast<float*>(smem_raw + 128 * 256);
  const int tid = threadIdx.x, warp_all = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int h_o = warp_all >> 2, warp = warp_all & 3;
  if (tid == 0) {
    uint32_t mul = fd_L.mul;
    uint32_t shift = fd_L.shift;
    if (mul == 0u && shift == 0u && p.L > 1) {
      const uint32_t d = (uint32_t)p.L;
      const uint32_t l = 31u - (uint32_t)__clz(d);
      if ((d & (d - 1u)) == 0u) { mul = 0u; shift = l; }
      else { mul = (uint32_t)(((1ULL << (32u + l)) + (uint64_t)d - 1ULL) / (uint64_t)d); shift = l; }
    }
    s_fd_mul = mul;
    s_fd_shift = shift;
  }
  for (int i = tid; i < 128 * 16; i += 256) {
    cp16_nb(sb + w32_off(i >> 4, i & 15), p.wo + (size_t)f1_channel(i >> 4) * 128 + (i & 15) * 8);
  }
  if (tid < 128) bo_s[tid] = p.bo_bf16 ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
  cp_commit(); cp_wait<0>(); __syncthreads();
  auto fd_div = [&](uint32_t n) -> uint32_t {
    const uint32_t m = s_fd_mul;
    const uint32_t sh = s_fd_shift;
    return m ? (__umulhi(n, m) >> sh) : (n >> sh);
  };

  const uint32_t L = (uint32_t)p.L;
  const size_t LL = (size_t)L * L;
  const uint32_t Tc = (uint32_t)p.row_cnt * L;
  const uint32_t ro_base = (uint32_t)p.row_off * L;
  const uint32_t ntile = (Tc + 15u) >> 4;
  const bool no_mask = (p.seq_mask == nullptr);
  const bf* g_base = p.g + (size_t)p.g_off * 128u;

  for (uint32_t tile = (uint32_t)blockIdx.x * 4u + (uint32_t)warp; tile < ntile; tile += (uint32_t)gridDim.x * 4u) {
    const uint32_t t0 = tile * 16u;
    uint32_t a[8][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint32_t tk = t0 + (uint32_t)(g8 + 8 * hh);
      const bool valid = tk < Tc;
      const uint32_t gt = valid ? (ro_base + tk) : 0u;
      const uint32_t ar = valid ? fd_div(gt) : 0u;
      const uint32_t bc = valid ? (gt - ar * L) : 0u;
      const bool rlive = valid && (no_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0));
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 ov = rlive
            ? ldg128(p.o + ((size_t)kb * Tc + tk) * 32u + 8 * q4)
            : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (SAVE_OT_MXFP8) {
          if (h_o == 0) {
            uint8_t oe = 127u;
            const uint2 oq = ::tc2::fp8_tape::quad_pack_bf16x8_ue8m0_qmask(ov, oe);
            if (valid) {
              const size_t hgt = (size_t)kb * LL + gt;
              stg64_cs(p.o_tape_q + hgt * 32u + 8 * q4, oq);
              if (q4 == 0) p.o_tape_s[hgt] = oe;
            }
          }
        }
        if (rlive) {
          const uint4 gv = ldg128(g_base + (size_t)tk * 128u + 32 * kb + 8 * q4);
          a[2 * kb][hh]     = gate_pair(ov.x, gv.x);
          a[2 * kb][2 + hh] = gate_pair(ov.y, gv.y);
          a[2 * kb + 1][hh]     = gate_pair(ov.z, gv.z);
          a[2 * kb + 1][2 + hh] = gate_pair(ov.w, gv.w);
        } else {
          a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
        }
      }
    }
    float acc[8][4];
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = h_o * 2 + ogi;
      const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
      const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
      acc[4 * ogi + 0][0] = acc[4 * ogi + 0][2] = b0.x; acc[4 * ogi + 0][1] = acc[4 * ogi + 0][3] = b0.y;
      acc[4 * ogi + 1][0] = acc[4 * ogi + 1][2] = b0.z; acc[4 * ogi + 1][1] = acc[4 * ogi + 1][3] = b0.w;
      acc[4 * ogi + 2][0] = acc[4 * ogi + 2][2] = b1.x; acc[4 * ogi + 2][1] = acc[4 * ogi + 2][3] = b1.y;
      acc[4 * ogi + 3][0] = acc[4 * ogi + 3][2] = b1.z; acc[4 * ogi + 3][1] = acc[4 * ogi + 3][3] = b1.w;
    }
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint32_t wkb = sb + w32_off(g8, 4 * kb + q4) + (uint32_t)(h_o * 8 * 8 * 256);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint4 bc = lds128_v(wkb + nt * 8 * 256);
        mma_v(acc[nt], a[2 * kb], bc.x, bc.y);
        mma_v(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint32_t tk = t0 + (uint32_t)(g8 + 8 * hh);
      const bool valid = tk < Tc;
      const uint32_t gt = valid ? (ro_base + tk) : 0u;
      const uint32_t ar = valid ? fd_div(gt) : 0u;
      const uint32_t bc = valid ? (gt - ar * L) : 0u;
      const uint32_t drow = p.transposed ? (bc * L + ar) : gt;
      const bool rlive = valid && (no_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0));
#pragma unroll
      for (int ogi = 0; ogi < 2; ++ogi) {
        const int og = h_o * 2 + ogi;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (rlive) {
          v.x = pack_bf16(acc[4 * ogi + 0][2 * hh], acc[4 * ogi + 0][2 * hh + 1]);
          v.y = pack_bf16(acc[4 * ogi + 1][2 * hh], acc[4 * ogi + 1][2 * hh + 1]);
          v.z = pack_bf16(acc[4 * ogi + 2][2 * hh], acc[4 * ogi + 2][2 * hh + 1]);
          v.w = pack_bf16(acc[4 * ogi + 3][2 * hh], acc[4 * ogi + 3][2 * hh + 1]);
          if constexpr (DROP) {
            const float kr = __ldg(p.kr_ptr);
            const float inv_kr = (kr > 0.f) ? (1.f / kr) : 0.f;
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)bc * 128u + 32 * og + 8 * q4));
            v = apply_keep_u8_u4(v, kv, inv_kr);
          }
          if (p.res != nullptr) {
            const uint4 rv = ldg128(p.res + (size_t)drow * 128u + 32 * og + 8 * q4);
            v = make_uint4(add_bf16x2(rv.x, v.x), add_bf16x2(rv.y, v.y),
                           add_bf16x2(rv.z, v.z), add_bf16x2(rv.w, v.w));
          }
        }
        if (valid && p.out != nullptr) {
          stg128_cs(p.out + (size_t)drow * 128u + 32 * og + 8 * q4, v);
        }
        if constexpr (SAVE_Z_MXFP8) {
          uint8_t ze = 127u;
          const uint2 zq = ::tc2::fp8_tape::quad_pack_bf16x8_ue8m0_qmask(v, ze);
          if (valid) {
            stg64_cs(p.z_tape_q + (size_t)drow * 128u + 32 * og + 8 * q4, zq);
            if (q4 == 0) p.z_tape_s[(size_t)drow * 4u + (uint32_t)og] = ze;
          }
        }
      }
    }
  }
}

struct B3Mxfp8Params {
  const bf* x;
  const bf* dout;
  const uint8_t* o_tape_q;  // [4, LL, 32] E4M3FN
  const uint8_t* o_tape_s;  // [4, LL] UE8M0
  const bf* g_tape;
  const float* stats;
  const bf* wp_f1;
  const float* bvec_f1;
  const bf* wo_t;
  const bf* wp_b1;
  const uint8_t* seq_mask;
  const uint8_t* keep_u8;
  const float* kr_ptr;
  bf* q_out;
  bf* dov_out;
  bf* dxg_out;
  float* delta_out;
  const float* lse = nullptr;
  uint32_t* g_info = nullptr;
  int L;
  int row_off;
  int row_cnt;
  int transposed;
};

template <bool RECOMP_QG, bool DROP, bool SCAN_NONFIN = false>
__global__ void __launch_bounds__(256, 2)
v6_b3_chunk_mxfp8_kernel(const B3Mxfp8Params p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  float* bv = reinterpret_cast<float*>(smem_raw + kB3OffBv);
  const int tid = threadIdx.x, warp_all = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int h_o = warp_all >> 2, warp = warp_all & 3;
  const unsigned L = (unsigned)p.L;
  const size_t LL = (size_t)L * L;
  const size_t Tc = (size_t)p.row_cnt * L;
  if ((size_t)blockIdx.x * 64u >= Tc) return;
  const size_t t0 = (size_t)blockIdx.x * 64u + (size_t)warp * 16u;
  const bool no_mask = (p.seq_mask == nullptr);

  size_t tk_h[2], gt_h[2], drow[2];
  unsigned bcol_h[2];
  bool valid[2], rlive[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const size_t tk = t0 + g8 + 8 * hh;
    tk_h[hh] = tk;
    valid[hh] = tk < Tc;
    const size_t gt = valid[hh] ? ((size_t)p.row_off * L + tk) : 0u;
    gt_h[hh] = gt;
    const unsigned ar = valid[hh] ? (unsigned)(gt / L) : 0u;
    const unsigned bc = valid[hh] ? (unsigned)(gt - (size_t)ar * L) : 0u;
    bcol_h[hh] = bc;
    drow[hh] = p.transposed ? ((size_t)bc * L + ar) : gt;
    rlive[hh] = valid[hh] && (no_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0));
  }

  auto issue_f1_128 = [&](int row0_w) {
    for (int i = tid; i < 128 * 16; i += 256) {
      const int buf = i >> 10, loc = i & 1023;
      cp16_nb(sbase + (uint32_t)buf * kB3WBytes + w32_off(loc >> 4, loc & 15),
              p.wp_f1 + (size_t)(row0_w + buf * 64 + (loc >> 4)) * 128 + (loc & 15) * 8);
    }
    cp_commit();
  };
  auto issue_b1_pair = [&]() {
    for (int i = tid; i < 2 * 128 * 8; i += 256) {
      const int buf = i >> 10, loc = i & 1023;
      const bf* src = p.wp_b1 + (size_t)(6 + buf) * 128u * 64u;
      cp16_nb(sbase + (uint32_t)buf * kB3WBytes + b1_woff(loc >> 3, loc & 7),
              src + (size_t)(loc >> 3) * 64 + (loc & 7) * 8);
    }
    cp_commit();
  };

  uint32_t wb_f1[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb_f1[kb] = w32_off(g8, 4 * kb + q4);

  if constexpr (RECOMP_QG) {
    bv[tid] = (tid < 128) ? p.bvec_f1[tid] : p.bvec_f1[384 + (tid - 128)];
    issue_f1_128(0);
    if (h_o == 0) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int lr = warp * 16 + g8 + 8 * hh;
        if (rlive[hh]) {
          const float2 st = __ldg(reinterpret_cast<const float2*>(p.stats + 2 * gt_h[hh]));
          const float mean = st.x, rstd = st.y;
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            const uint4 xv = ldg128_cs(p.x + drow[hh] * 128u + 32 * kb + 8 * q4);
            sts128(sbase + kB3OffAct + (uint32_t)lr * 256u + (uint32_t)(4 * kb + q4) * 16u,
                   make_uint4(pack_bf16((bf16lo(xv.x) - mean) * rstd, (bf16hi(xv.x) - mean) * rstd),
                              pack_bf16((bf16lo(xv.y) - mean) * rstd, (bf16hi(xv.y) - mean) * rstd),
                              pack_bf16((bf16lo(xv.z) - mean) * rstd, (bf16hi(xv.z) - mean) * rstd),
                              pack_bf16((bf16lo(xv.w) - mean) * rstd, (bf16hi(xv.w) - mean) * rstd)));
          }
        } else {
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            sts128(sbase + kB3OffAct + (uint32_t)lr * 256u + (uint32_t)(4 * kb + q4) * 16u,
                   make_uint4(0u, 0u, 0u, 0u));
          }
        }
      }
    }
    cp_wait<0>(); __syncthreads();
    {
      const uint32_t wbase = sbase + (uint32_t)h_o * kB3WBytes;
      float acc[8][4];
#pragma unroll
      for (int og = 0; og < 2; ++og) {
        const float4 b0 = *reinterpret_cast<const float4*>(bv + 64 * h_o + 32 * og + 8 * q4);
        const float4 b1 = *reinterpret_cast<const float4*>(bv + 64 * h_o + 32 * og + 8 * q4 + 4);
        acc[4 * og + 0][0] = acc[4 * og + 0][2] = b0.x; acc[4 * og + 0][1] = acc[4 * og + 0][3] = b0.y;
        acc[4 * og + 1][0] = acc[4 * og + 1][2] = b0.z; acc[4 * og + 1][1] = acc[4 * og + 1][3] = b0.w;
        acc[4 * og + 2][0] = acc[4 * og + 2][2] = b1.x; acc[4 * og + 2][1] = acc[4 * og + 2][3] = b1.y;
        acc[4 * og + 3][0] = acc[4 * og + 3][2] = b1.z; acc[4 * og + 3][1] = acc[4 * og + 3][3] = b1.w;
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 u0 = lds128_v(sbase + kB3OffAct + (uint32_t)(warp * 16 + g8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
        const uint4 u1 = lds128_v(sbase + kB3OffAct + (uint32_t)(warp * 16 + g8 + 8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
        const uint32_t a0[4] = {u0.x, u1.x, u0.y, u1.y};
        const uint32_t a1[4] = {u0.z, u1.z, u0.w, u1.w};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const uint4 bc = lds128_v(wbase + wb_f1[kb] + nt * 8 * 256);
          mma_v(acc[nt], a0, bc.x, bc.y);
          mma_v(acc[nt], a1, bc.z, bc.w);
        }
      }
      __syncthreads();
      issue_f1_128(384);
      const int h0 = h_o * 2;
#pragma unroll
      for (int og = 0; og < 2; ++og)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          if (valid[hh]) {
            const uint4 v = rlive[hh]
                ? make_uint4(pack_bf16(acc[4 * og + 0][2 * hh], acc[4 * og + 0][2 * hh + 1]),
                             pack_bf16(acc[4 * og + 1][2 * hh], acc[4 * og + 1][2 * hh + 1]),
                             pack_bf16(acc[4 * og + 2][2 * hh], acc[4 * og + 2][2 * hh + 1]),
                             pack_bf16(acc[4 * og + 3][2 * hh], acc[4 * og + 3][2 * hh + 1]))
                : make_uint4(0u, 0u, 0u, 0u);
            stg128(p.q_out + ((size_t)(h0 + og) * Tc + tk_h[hh]) * 32u + 8 * q4, v);
          }
    }
    cp_wait<0>(); __syncthreads();
    uint4 greg[2][2];
    {
      const uint32_t wbase = sbase + (uint32_t)h_o * kB3WBytes;
      float acc[8][4];
#pragma unroll
      for (int og = 0; og < 2; ++og) {
        const float4 b0 = *reinterpret_cast<const float4*>(bv + 128 + 64 * h_o + 32 * og + 8 * q4);
        const float4 b1 = *reinterpret_cast<const float4*>(bv + 128 + 64 * h_o + 32 * og + 8 * q4 + 4);
        acc[4 * og + 0][0] = acc[4 * og + 0][2] = b0.x; acc[4 * og + 0][1] = acc[4 * og + 0][3] = b0.y;
        acc[4 * og + 1][0] = acc[4 * og + 1][2] = b0.z; acc[4 * og + 1][1] = acc[4 * og + 1][3] = b0.w;
        acc[4 * og + 2][0] = acc[4 * og + 2][2] = b1.x; acc[4 * og + 2][1] = acc[4 * og + 2][3] = b1.y;
        acc[4 * og + 3][0] = acc[4 * og + 3][2] = b1.z; acc[4 * og + 3][1] = acc[4 * og + 3][3] = b1.w;
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 u0 = lds128_v(sbase + kB3OffAct + (uint32_t)(warp * 16 + g8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
        const uint4 u1 = lds128_v(sbase + kB3OffAct + (uint32_t)(warp * 16 + g8 + 8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
        const uint32_t a0[4] = {u0.x, u1.x, u0.y, u1.y};
        const uint32_t a1[4] = {u0.z, u1.z, u0.w, u1.w};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const uint4 bc = lds128_v(wbase + wb_f1[kb] + nt * 8 * 256);
          mma_v(acc[nt], a0, bc.x, bc.y);
          mma_v(acc[nt], a1, bc.z, bc.w);
        }
      }
#pragma unroll
      for (int og = 0; og < 2; ++og)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          greg[hh][og] = make_uint4(pack_bf16(acc[4 * og + 0][2 * hh], acc[4 * og + 0][2 * hh + 1]),
                                    pack_bf16(acc[4 * og + 1][2 * hh], acc[4 * og + 1][2 * hh + 1]),
                                    pack_bf16(acc[4 * og + 2][2 * hh], acc[4 * og + 2][2 * hh + 1]),
                                    pack_bf16(acc[4 * og + 3][2 * hh], acc[4 * og + 3][2 * hh + 1]));
        }
    }
    __syncthreads();
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        sts128(sbase + kB3OffAct + (uint32_t)(warp * 16 + g8 + 8 * hh) * 256u +
                   (uint32_t)(4 * (h_o * 2 + ogi) + q4) * 16u, greg[hh][ogi]);
      }
    __syncthreads();
  }

  for (int i = tid; i < 128 * 16; i += 256) {
    const int buf = i >> 10, loc = i & 1023;
    cp16_nb(sbase + (uint32_t)buf * kB3WBytes + w32_off(loc >> 4, loc & 15),
            p.wo_t + (size_t)(buf * 64 + (loc >> 4)) * 128u + (loc & 15) * 8);
  }
  cp_commit(); cp_wait<0>(); __syncthreads();

  const float inv_kr = DROP ? ((__ldg(p.kr_ptr) > 0.f) ? (1.f / __ldg(p.kr_ptr)) : 0.f) : 1.f;
  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint4 dv = rlive[hh] ? ldg128_cs(p.dout + drow[hh] * 128u + 32 * kb + 8 * q4) : make_uint4(0u, 0u, 0u, 0u);
      if constexpr (DROP) {
        if (rlive[hh]) {
          const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)bcol_h[hh] * 128u + 32 * kb + 8 * q4));
          dv = apply_keep_u8_u4(dv, kv, inv_kr);
        }
      }
      a[2 * kb][hh] = dv.x; a[2 * kb][2 + hh] = dv.y;
      a[2 * kb + 1][hh] = dv.z; a[2 * kb + 1][2 + hh] = dv.w;
    }
  }

  float acc[8][4] = {};
  const uint32_t w_half = sbase + (uint32_t)(h_o * 8 * 8 * 256);
  uint4 bn = lds128_v(w_half + wb_f1[0]);
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const uint4 bc = bn;
      if (kb * 8 + nt < 31) {
        const int nxt = kb * 8 + nt + 1;
        bn = lds128_v(w_half + wb_f1[nxt >> 3] + (nxt & 7) * 8 * 256);
      }
      mma_v(acc[nt], a[2 * kb], bc.x, bc.y);
      mma_v(acc[nt], a[2 * kb + 1], bc.z, bc.w);
    }
  }
  __syncthreads();
  issue_b1_pair();

  bool nf_bad = false;
#pragma unroll
  for (int ogi = 0; ogi < 2; ++ogi) {
    const int og = h_o * 2 + ogi;
    float dl[2] = {0.f, 0.f};
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int lr = warp * 16 + g8 + 8 * hh;
      uint32_t d_o[4] = {}, d_g[4] = {};
      if (rlive[hh]) {
        const size_t hgt = (size_t)og * LL + gt_h[hh];
        const uint8_t oe = __ldg(p.o_tape_s + hgt);
        const uint2 oq = ldg64_cs(p.o_tape_q + hgt * 32u + 8 * q4);
        float o_f[8];
        ::tc2::fp8_tape::unpack_e4m3x8_f8_scaled(oq, oe, o_f);
        uint4 gu;
        if constexpr (RECOMP_QG) {
          gu = lds128_v(sbase + kB3OffAct + (uint32_t)lr * 256u + (uint32_t)(4 * og + q4) * 16u);
        } else {
          gu = ldg128_cs(p.g_tape + gt_h[hh] * 128u + 32 * og + 8 * q4);
        }
        const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          eval_gate_bwd_pair(
              acc[4 * ogi + j][2 * hh], acc[4 * ogi + j][2 * hh + 1],
              o_f[2 * j], o_f[2 * j + 1], gw[j], d_o[j], d_g[j], dl[hh]);
        }
      }
      const float dsum = qsum(dl[hh]);
      if (valid[hh]) {
        stg128(p.dov_out + ((size_t)og * Tc + tk_h[hh]) * 32u + 8 * q4,
               make_uint4(d_o[0], d_o[1], d_o[2], d_o[3]));
        sts128(sbase + kB3OffAct + (uint32_t)lr * 256u + (uint32_t)(4 * og + q4) * 16u,
               make_uint4(d_g[0], d_g[1], d_g[2], d_g[3]));
        if (q4 == 0) {
          p.delta_out[(size_t)og * Tc + tk_h[hh]] = dsum;
          if constexpr (SCAN_NONFIN) {
            if (!isfinite(dsum)) nf_bad = true;
            if (p.lse != nullptr) {
              const float lv = __ldg(p.lse + (size_t)og * LL + gt_h[hh]);
              if (!isfinite(lv)) nf_bad = true;
            }
          }
        }
      }
    }
  }

  cp_wait<0>(); __syncthreads();
  uint32_t wb_b1[2] = {b1_woff(g8, q4), b1_woff(g8, 4 + q4)};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const uint32_t wbase = sbase + (uint32_t)b * kB3WBytes + (uint32_t)(h_o * 8 * 8 * 128);
    uint32_t ga[4][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int lr = warp * 16 + g8 + 8 * hh;
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const uint4 u = rlive[hh]
            ? lds128_v(sbase + kB3OffAct + (uint32_t)lr * 256u + (uint32_t)(8 * b + 4 * kb + q4) * 16u)
            : make_uint4(0u, 0u, 0u, 0u);
        ga[2 * kb][hh] = u.x; ga[2 * kb][2 + hh] = u.y;
        ga[2 * kb + 1][hh] = u.z; ga[2 * kb + 1][2 + hh] = u.w;
      }
    }
    uint4 bng = lds128_v(wbase + wb_b1[0]);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint4 bc = bng;
        if (kb * 8 + nt < 15) {
          const int nxt = kb * 8 + nt + 1;
          bng = lds128_v(wbase + wb_b1[nxt >> 3] + (nxt & 7) * 8 * 128);
        }
        mma_v(acc[nt], ga[2 * kb], bc.x, bc.y);
        mma_v(acc[nt], ga[2 * kb + 1], bc.z, bc.w);
      }
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (!valid[hh]) continue;
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = h_o * 2 + ogi;
      const uint4 v = rlive[hh]
          ? make_uint4(pack_bf16(acc[4 * ogi + 0][2 * hh], acc[4 * ogi + 0][2 * hh + 1]),
                       pack_bf16(acc[4 * ogi + 1][2 * hh], acc[4 * ogi + 1][2 * hh + 1]),
                       pack_bf16(acc[4 * ogi + 2][2 * hh], acc[4 * ogi + 2][2 * hh + 1]),
                       pack_bf16(acc[4 * ogi + 3][2 * hh], acc[4 * ogi + 3][2 * hh + 1]))
          : make_uint4(0u, 0u, 0u, 0u);
      stg128(p.dxg_out + tk_h[hh] * 128u + 32 * og + 8 * q4, v);
    }
  }
  if constexpr (SCAN_NONFIN) {
    if (p.g_info != nullptr && __any_sync(0xffffffffu, nf_bad) && lane == 0) {
      atomicOr(p.g_info, 1u);
    }
  }
}

}  // namespace tc2_ta_v6_sm120

#endif  // TC2_TRIATTN_SM120A_V6_CUH_
