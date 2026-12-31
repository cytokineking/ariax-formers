// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
// Wave 4-1B Blackwell sm_120a 42 KiB On-Chip TriangleAttention kernels.
//
// Key architectural leaps over W3A-2 (triattn_sm120a_opt.cuh):
//   1. Blackwell 42 KiB (43,008 B) 2 CTA/SM (33.3% occ, 1,456 CTAs @ L=208) fused
//      Q/G -> FlashAttn -> Gate -> Wo -> Drop -> Res forward:
//        - Eliminates Q, G, and O HBM/L2 materialization completely (only compact
//          K/V [H, L, L, 32] materialized in L2; optional O [H, L, L, 32] only
//          when saving TAPE_KVO for backward).
//        - SMEM layout: 16 KiB double-buffered K16/V16 (aliased with 2x8 KiB W_Q/W_G/W_O)
//          + 8 KiB Z_in/Z_out + 8 KiB bias/Q + 8 KiB XN/G/O_gated + 2 KiB ctrl = 42 KiB.
//        - Supports R=1 (1,456 CTAs @ L=208) and R=2 (728 CTAs, 2x weight & bias reuse).
//        - Handles both TA_start (ending=0) and TA_end (ending=1) via addressing with
//          zero standalone transpose kernels.
//   2. Flattened L^2 KV(+optional B) projection (64 tok/CTA, 128 thr, 0 B spills):
//        - Schedules exact ceil(L^2 / 64) CTAs (-21.875% at L=200: 625 vs 800 CTAs).
//        - Accepts optional producer bias_in_opt [H, L, L]; when generating bias and
//          saving for backward, emits bias_t inline to eliminate bias_transpose launch.
//   3. Producer-emitted pair bias seam (bias_in_opt / bias_out_opt):
//        - Optional epilogue computes next sublayer's bias directly from on-chip Z_out
//          using distinct (ln_gamma_next, ln_beta_next, w_bias_next, eps_next) and
//          exact FP32 LayerNorm + BF16 rounding with NaN-safe kBf16Min masking.
//   4. Traffic-reduced 2-pass backward preserving W3A-2's winning 2-pass dQ + dKV/dB
//      ownership (100 KiB SMEM-safe; W3D-1A proved single-pass loses on sm_120a):
//        - Compact [H, L, L, 32] layout for Q/K/V/dO/dQ/dK/dV (4x fewer cache lines
//          touched per head vs strided [T, 512] Y/dqkvg!).
//        - Fused B3 (dOut -> dA -> dO, dG, delta -> dX_g = dG @ W_G) eliminates dg
//          HBM/L2 traffic and trims B1 from 8 blocks (512 cols) to 6 blocks (384 cols)!
//        - Supports BOTH TAPE_KVO (saves K,V,O,bias,lse,stats; recomputes Q,G on-chip
//          inside B3_fused, -39% tape!) and TAPE_QKVG (no recompute).
//        - Zero internal cudaMalloc / ScratchPool; 0 B spills on sm_120a.
#pragma once
#include "../../core/tc2_l2_pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
#include <cuda.h>
#include <cudaTypedefs.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <tuple>

#include "../../abi/tc2_arch_ops.h"
// Embedded self-contained W3A-2-derived core primitives (namespace tc2_ta_oc_core)
// Fixes red.relaxed.gpu.global.add.v2.f32 (removes .noftz rejected by CUDA 12.9/13.0 sm_120a ptxas).
namespace tc2_ta_oc_core {

using bf = __nv_bfloat16;

#define TC2_OC_CORE_DEVI __device__ __forceinline__

static constexpr float kLog2E = 1.4426950408889634f;
static constexpr float kSmScale32 = 0.17677669529663688f;   // 1 / sqrt(32)
static constexpr float kScl32 = kLog2E * kSmScale32;
static constexpr float kBf16Min = -3.3895313892515355e38f;
static constexpr float kLazyTau = 8.0f;
static constexpr int kMaxDynSmem99K = 99 * 1024;           // 101,376 B (sm_86/89/120a)

// Exact unsigned 32-bit Barrett/magic divisor for all n in [0, 2^31) and d in [1, 2^31).
struct FastDiv {
  uint32_t mul;
  uint32_t shift;
  __host__ __device__ FastDiv() : mul(0u), shift(0u) {}
  __host__ __device__ explicit FastDiv(uint32_t d) noexcept {
    if (d <= 1u) {
      mul = 0u;
      shift = 0u;
      return;
    }
#ifdef __CUDA_ARCH__
    const uint32_t l = 31u - (uint32_t)__clz((int)d);
#else
    const uint32_t l = 31u - (uint32_t)__builtin_clz(d);
#endif
    if ((d & (d - 1u)) == 0u) {
      mul = 0u;
      shift = l;
    } else {
      const uint64_t p = 1ULL << (32u + l);
      mul = (uint32_t)((p + (uint64_t)d - 1ULL) / (uint64_t)d);
      shift = l;
    }
  }
  TC2_OC_CORE_DEVI uint32_t div(uint32_t n) const {
    return mul ? (__umulhi(n, mul) >> shift) : (n >> shift);
  }
};

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
inline PFN_cuTensorMapEncodeTiled_v12000 tma_encoder_oc() noexcept {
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

inline bool make_tma_2d_bf16_oc(
    CUtensorMap* out, const void* base,
    uint64_t d0, uint64_t d1, uint64_t stride_bytes,
    uint32_t b0, uint32_t b1,
    CUtensorMapSwizzle swz = CU_TENSOR_MAP_SWIZZLE_128B,
    CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) noexcept {
  alignas(64) CUtensorMap m{};
  uint64_t gdim[2] = {d0, d1};
  uint64_t gstr[1] = {stride_bytes};
  uint32_t bdim[2] = {b0, b1};
  uint32_t estride[2] = {1u, 1u};
  auto fn = tma_encoder_oc();
  if (!fn) return false;
  CUresult r = fn(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base),
      gdim, gstr, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return false;
  *out = m;
  return true;
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
TC2_OC_CORE_DEVI void mbar_init_oc(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
               ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(b))), "r"(count) : "memory");
}
TC2_OC_CORE_DEVI void mbar_init_fence_oc() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
TC2_OC_CORE_DEVI void mbar_expect_tx_oc(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               ::"r"(b), "r"(bytes) : "memory");
}
TC2_OC_CORE_DEVI void mbar_wait_parity_oc(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "TC2OC_MW_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TC2OC_MW_%=;\n}\n"
      ::"r"(b), "r"(parity) : "memory");
}
TC2_OC_CORE_DEVI void tma_load_2d_oc(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      ::"r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
TC2_OC_CORE_DEVI void tma_fence_async_oc() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
#endif

// -----------------------------------------------------------------------------
// PTX helpers (sm_80 / sm_86 / sm_89 / sm_90a / sm_120a compatible)
// -----------------------------------------------------------------------------
TC2_OC_CORE_DEVI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

TC2_OC_CORE_DEVI void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes = 16u) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}

TC2_OC_CORE_DEVI void cp_async16_nb(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               ::"r"(dst), "l"(src) : "memory");
}

TC2_OC_CORE_DEVI void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
TC2_OC_CORE_DEVI void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

TC2_OC_CORE_DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

TC2_OC_CORE_DEVI void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

TC2_OC_CORE_DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

TC2_OC_CORE_DEVI uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a));
  return v;
}

// Alignment-safe, ZERO-stack 16B (8 BF16) row loader for unaligned bias/bias_t when (L & 7) != 0.
// Aligns relative to the true 16B address (safe even when head plane b_h = bias + h*L*L is NOT 16B-aligned!).
// REQUIRES 4 consecutive lanes (gg = tid & 3 in 0..3) in the same warp to call uniformly!
TC2_OC_CORE_DEVI uint4 load_bias_row_unaligned_u4(
    const bf* b_h, size_t max_elems, bool row_valid, int row_abs, int L, int j_off, int gg) {
  const bf* b_end = b_h + max_elems;
  auto load_safe_u4 = [&](const bf* ptr) -> uint4 {
    if (ptr >= b_h && ptr + 8 <= b_end) return __ldg(reinterpret_cast<const uint4*>(ptr));
    if (ptr + 8 <= b_h || ptr >= b_end) return make_uint4(0u, 0u, 0u, 0u);
    auto ld_e = [&](int e) -> uint32_t {
      const bf* pe = ptr + e;
      return (pe >= b_h && pe < b_end) ? uint32_t(*reinterpret_cast<const uint16_t*>(pe)) : 0u;
    };
    return make_uint4(
        ld_e(0) | (ld_e(1) << 16),
        ld_e(2) | (ld_e(3) << 16),
        ld_e(4) | (ld_e(5) << 16),
        ld_e(6) | (ld_e(7) << 16));
  };
  const uintptr_t raw = row_valid
      ? (reinterpret_cast<uintptr_t>(b_h) + ((size_t)row_abs * (size_t)L + (size_t)j_off) * 2ULL)
      : 0ULL;
  const bf* b_al = reinterpret_cast<const bf*>(raw & ~15ULL);
  const unsigned sh = row_valid ? static_cast<unsigned>((raw & 15ULL) >> 1) : 0u;
  const uint4 v_cur = row_valid ? load_safe_u4(b_al + (size_t)gg * 8u) : make_uint4(0u, 0u, 0u, 0u);
  const uint4 v_extra = (row_valid && gg == 3 && sh != 0u) ? load_safe_u4(b_al + 32u) : make_uint4(0u, 0u, 0u, 0u);
  const unsigned mask4 = 0xfu << (threadIdx.x & 28u);
  const int src_lane = static_cast<int>(threadIdx.x & 28u) + (gg < 3 ? (gg + 1) : gg);
  uint32_t h0 = __shfl_sync(mask4, v_cur.x, src_lane);
  uint32_t h1 = __shfl_sync(mask4, v_cur.y, src_lane);
  uint32_t h2 = __shfl_sync(mask4, v_cur.z, src_lane);
  uint32_t h3 = __shfl_sync(mask4, v_cur.w, src_lane);
  if (sh == 0u) return v_cur;
  if (gg == 3) { h0 = v_extra.x; h1 = v_extra.y; h2 = v_extra.z; h3 = v_extra.w; }
  uint32_t v0 = v_cur.x, v1 = v_cur.y, v2 = v_cur.z, v3 = v_cur.w;
  if (sh & 4u) { v0 = v2; v1 = v3; v2 = h0; v3 = h1; h0 = h2; h1 = h3; }
  if (sh & 2u) { v0 = v1; v1 = v2; v2 = v3; v3 = h0; h0 = h1; }
  if (sh & 1u) {
    v0 = __funnelshift_r(v0, v1, 16);
    v1 = __funnelshift_r(v1, v2, 16);
    v2 = __funnelshift_r(v2, v3, 16);
    v3 = __funnelshift_r(v3, h0, 16);
  }
  return make_uint4(v0, v1, v2, v3);
}

TC2_OC_CORE_DEVI void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

TC2_OC_CORE_DEVI float load_bf16_safe_f(const bf* p) {
  uint16_t u = *reinterpret_cast<const uint16_t*>(p);
  return __uint_as_float(uint32_t(u) << 16);
}

TC2_OC_CORE_DEVI uint32_t ldg_u32(const bf* p) {
  return __ldg(reinterpret_cast<const uint32_t*>(p));
}

TC2_OC_CORE_DEVI uint32_t lds32_ro(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}

TC2_OC_CORE_DEVI uint4 lds128_ro(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}

TC2_OC_CORE_DEVI float2 lds_f2_ro(uint32_t a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory");
  return v;
}

TC2_OC_CORE_DEVI void sts32(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v) : "memory");
}

TC2_OC_CORE_DEVI uint4 ldg128(const void* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}

TC2_OC_CORE_DEVI void stg128(void* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};\n"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

TC2_OC_CORE_DEVI void stg32(void* p, uint32_t v) {
  asm volatile("st.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

TC2_OC_CORE_DEVI void red_add_f32(float* addr, float val) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n"
               ::"l"(addr), "f"(val) : "memory");
}

TC2_OC_CORE_DEVI void red_add_v2_f32(float* addr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
               ::"l"(addr), "f"(v0), "f"(v1) : "memory");
#else
  red_add_f32(addr, v0);
  red_add_f32(addr + 1, v1);
#endif
}

TC2_OC_CORE_DEVI float ex2f2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

TC2_OC_CORE_DEVI uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

TC2_OC_CORE_DEVI float bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
TC2_OC_CORE_DEVI float bf16hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

TC2_OC_CORE_DEVI uint32_t add_bf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(0x3f803f80u), "r"(b));
  return r;
}

TC2_OC_CORE_DEVI float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

TC2_OC_CORE_DEVI float sigmoid(float g) { return fmaf(tanh_approx(0.5f * g), 0.5f, 0.5f); }

TC2_OC_CORE_DEVI uint32_t gate_pair(uint32_t o, uint32_t g) {
  return pack_bf16(bf16lo(o) * sigmoid(bf16lo(g)), bf16hi(o) * sigmoid(bf16hi(g)));
}

TC2_OC_CORE_DEVI void eval_gate_bwd_pair(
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

// 64 B rows (HD=32 or BN=32 BF16): 4 x 16B granules, XOR swizzle by (row >> 1) & 3.
TC2_OC_CORE_DEVI uint32_t swz32(uint32_t row, uint32_t g) {
  return row * 64u + ((g ^ ((row >> 1) & 3u)) << 4);
}

TC2_OC_CORE_DEVI void score_qk_16x32(
    float (&scores)[4][4], const uint32_t (&q_frags)[2][4], uint32_t k_smem, int lane) {
  const int row_base = 8 * ((lane >> 4) & 1) + (lane & 7);
  const int col_base = (lane >> 3) & 1;
#pragma unroll
  for (int n_pair = 0; n_pair < 2; ++n_pair) {
#pragma unroll
    for (int k_step = 0; k_step < 2; ++k_step) {
      uint32_t k_frags[4];
      const uint32_t addr = k_smem + swz32(16 * n_pair + row_base, 2 * k_step + col_base);
      ldsm_x4(k_frags, addr);
      mma16816(scores[2 * n_pair + 0], q_frags[k_step], k_frags[0], k_frags[1]);
      mma16816(scores[2 * n_pair + 1], q_frags[k_step], k_frags[2], k_frags[3]);
    }
  }
}

TC2_OC_CORE_DEVI void score_and_dp_16x32(
    float (&s_acc)[4][4], float (&dp_acc)[4][4],
    const uint32_t (&a0_frags)[2][4], const uint32_t (&a1_frags)[2][4],
    uint32_t b0_smem, uint32_t b1_smem, int lane) {
  const int row_base = 8 * ((lane >> 4) & 1) + (lane & 7);
  const int col_base = (lane >> 3) & 1;
#pragma unroll
  for (int n_pair = 0; n_pair < 2; ++n_pair) {
#pragma unroll
    for (int k_step = 0; k_step < 2; ++k_step) {
      const uint32_t off = swz32(16 * n_pair + row_base, 2 * k_step + col_base);
      uint32_t b0_frags[4];
      uint32_t b1_frags[4];
      ldsm_x4(b0_frags, b0_smem + off);
      ldsm_x4(b1_frags, b1_smem + off);
      mma16816(s_acc[2 * n_pair + 0], a0_frags[k_step], b0_frags[0], b0_frags[1]);
      mma16816(s_acc[2 * n_pair + 1], a0_frags[k_step], b0_frags[2], b0_frags[3]);
      mma16816(dp_acc[2 * n_pair + 0], a1_frags[k_step], b1_frags[0], b1_frags[1]);
      mma16816(dp_acc[2 * n_pair + 1], a1_frags[k_step], b1_frags[2], b1_frags[3]);
    }
  }
}

TC2_OC_CORE_DEVI void apply_key_mask_pair(
    float (&score_quad)[4], uint32_t key_bits, int q_lane, int tile_n) {
  const uint32_t bit_pos = static_cast<uint32_t>(8 * tile_n + 2 * q_lane);
  const bool live_even = ((key_bits >> bit_pos) & 1u) != 0u;
  const bool live_odd = ((key_bits >> (bit_pos + 1u)) & 1u) != 0u;
  if (!live_even) {
    score_quad[0] = -INFINITY;
    score_quad[2] = -INFINITY;
  }
  if (!live_odd) {
    score_quad[1] = -INFINITY;
    score_quad[3] = -INFINITY;
  }
}

TC2_OC_CORE_DEVI void online_softmax_update_rows(
    float (&local_max)[2], float (&row_max)[2], float (&shift_out)[2], float (&rescale_out)[2]) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float cur = local_max[half];
    cur = fmaxf(cur, __shfl_xor_sync(0xffffffffu, cur, 1));
    cur = fmaxf(cur, __shfl_xor_sync(0xffffffffu, cur, 2));
    const float updated_max = fmaxf(row_max[half], cur);
    const float finite_ref = (updated_max == -INFINITY) ? 0.0f : updated_max;
    shift_out[half] = finite_ref;
    rescale_out[half] = ex2f2(row_max[half] - finite_ref);
    row_max[half] = updated_max;
  }
}

template <bool MASK_KEYS>
TC2_OC_CORE_DEVI void online_softmax_apply_16x32(
    float (&scores)[4][4], uint32_t key_bits, int q_lane,
    float (&row_max)[2], float (&row_sum)[2],
    float (&rescale)[2], uint32_t (&prob_a)[2][4]) {
  float local_max[2] = {-INFINITY, -INFINITY};
#pragma unroll
  for (int tile_n = 0; tile_n < 4; ++tile_n) {
    if constexpr (MASK_KEYS) {
      apply_key_mask_pair(scores[tile_n], key_bits, q_lane, tile_n);
    }
    const float pair_hi = fmaxf(scores[tile_n][0], scores[tile_n][1]);
    const float pair_lo = fmaxf(scores[tile_n][2], scores[tile_n][3]);
    local_max[0] = fmaxf(local_max[0], pair_hi);
    local_max[1] = fmaxf(local_max[1], pair_lo);
  }
  float shift[2];
  online_softmax_update_rows(local_max, row_max, shift, rescale);
  float tile_sum[2] = {0.0f, 0.0f};
#pragma unroll
  for (int tile_n = 0; tile_n < 4; ++tile_n) {
    const float e0 = ex2f2(scores[tile_n][0] - shift[0]);
    const float e1 = ex2f2(scores[tile_n][1] - shift[0]);
    const float e2 = ex2f2(scores[tile_n][2] - shift[1]);
    const float e3 = ex2f2(scores[tile_n][3] - shift[1]);
    tile_sum[0] += e0 + e1;
    tile_sum[1] += e2 + e3;
    const int grp = tile_n >> 1;
    const int slot = (tile_n & 1) * 2;
    prob_a[grp][slot + 0] = pack_bf16(e0, e1);
    prob_a[grp][slot + 1] = pack_bf16(e2, e3);
  }
  row_sum[0] = fmaf(row_sum[0], rescale[0], tile_sum[0]);
  row_sum[1] = fmaf(row_sum[1], rescale[1], tile_sum[1]);
}

template <bool MASK_KEYS>
TC2_OC_CORE_DEVI void online_softmax_apply_16x16(
    float (&scores)[2][4], uint32_t key_bits, int q_lane,
    float (&row_max)[2], float (&row_sum)[2],
    float (&rescale)[2], uint32_t (&prob_a)[4]) {
  float local_max[2] = {-INFINITY, -INFINITY};
#pragma unroll
  for (int tile_n = 0; tile_n < 2; ++tile_n) {
    if constexpr (MASK_KEYS) {
      apply_key_mask_pair(scores[tile_n], key_bits, q_lane, tile_n);
    }
    const float pair_hi = fmaxf(scores[tile_n][0], scores[tile_n][1]);
    const float pair_lo = fmaxf(scores[tile_n][2], scores[tile_n][3]);
    local_max[0] = fmaxf(local_max[0], pair_hi);
    local_max[1] = fmaxf(local_max[1], pair_lo);
  }
  float shift[2];
  online_softmax_update_rows(local_max, row_max, shift, rescale);
  float tile_sum[2] = {0.0f, 0.0f};
#pragma unroll
  for (int tile_n = 0; tile_n < 2; ++tile_n) {
    const float e0 = ex2f2(scores[tile_n][0] - shift[0]);
    const float e1 = ex2f2(scores[tile_n][1] - shift[0]);
    const float e2 = ex2f2(scores[tile_n][2] - shift[1]);
    const float e3 = ex2f2(scores[tile_n][3] - shift[1]);
    tile_sum[0] += e0 + e1;
    tile_sum[1] += e2 + e3;
    prob_a[tile_n * 2 + 0] = pack_bf16(e0, e1);
    prob_a[tile_n * 2 + 1] = pack_bf16(e2, e3);
  }
  row_sum[0] = fmaf(row_sum[0], rescale[0], tile_sum[0]);
  row_sum[1] = fmaf(row_sum[1], rescale[1], tile_sum[1]);
}

TC2_OC_CORE_DEVI float quad_sum(float v) {
  const unsigned mask = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(mask, v, 1);
  v += __shfl_xor_sync(mask, v, 2);
  return v;
}

TC2_OC_CORE_DEVI float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

TC2_OC_CORE_DEVI size_t module_row(size_t t, unsigned L, int transposed) {
  if (!transposed) return t;
  const unsigned a = static_cast<unsigned>(t / L);
  const unsigned b = static_cast<unsigned>(t - static_cast<size_t>(a) * L);
  return static_cast<size_t>(b) * L + a;
}

// f1_channel involution: swaps bit-pairs (1,2) and (3,4) to match MMA B operand layout.
TC2_OC_CORE_DEVI int f1_channel(int s) {
  return (s & ~63) + 32 * ((s >> 5) & 1) + 8 * ((s >> 1) & 3) + 2 * ((s >> 3) & 3) + (s & 1);
}

TC2_OC_CORE_DEVI uint32_t f1_woff(uint32_t row, uint32_t chunk) {
  return row * 256u + ((chunk ^ ((row & 1u) << 2)) << 4);
}

TC2_OC_CORE_DEVI uint32_t b1_woff(uint32_t row, uint32_t chunk) {
  return row * 128u + ((chunk ^ (row & 7u)) << 4);
}

TC2_OC_CORE_DEVI uint4 apply_keep_u8_u4(uint4 v, uint2 k, float inv_kr) {
  auto sp = [&](uint32_t w, uint32_t kb) -> uint32_t {
    const float lo = (kb & 0xffu) ? (bf16lo(w) * inv_kr) : 0.f;
    const float hi = (kb & 0xff00u) ? (bf16hi(w) * inv_kr) : 0.f;
    return pack_bf16(lo, hi);
  };
  return make_uint4(sp(v.x, k.x), sp(v.y, k.x >> 16), sp(v.z, k.y), sp(v.w, k.y >> 16));
}

// -----------------------------------------------------------------------------
// Parameter structs (HD=32, BN=32, H=4 packed stride 512 / 128 supported directly,
// plus arbitrary Lay strides for unit tests / generality).
// -----------------------------------------------------------------------------
struct Lay {
  long long tok, row, z, head;
};

struct FwdCoreParams {
  const bf *q, *k, *v, *bias;
  bf* out;
  float* lse;   // nullptr for SAVE=false (rec0 / Mutate)
  Lay lq, lk, lv, lo;
  int L, H;
  float scl;
  int qt_off;   // Starting query tile index (0 for main launch)
  int row0_off; // Starting row group index
};

struct DqCoreParams {
  const bf *q, *k, *v, *dov, *bias;
  const float *lse, *delta;
  bf* dq;
  bf* dbp;        // used when DB_ATOMIC == false
  float* db_f32;  // [H, L, L_b] fp32, used when DB_ATOMIC == true
  Lay lq, lk, lv, ld, ldq;
  int L, H, ZH;
  float scl, sm_scale;
  int qt_off;
  int L_b;        // row stride for bias/lse/delta/db_f32 (0 => L; padded => (L+7)&~7)
};

struct DkvCoreParams {
  const bf *q, *k, *v, *dov, *bias_t;
  const float *lse, *delta;
  bf *dk, *dv;
  Lay lq, lk, lv, ld, ldk, ldv;
  int L, H;
  float scl, sm_scale;
  int kt_off;
  int L_b;        // row stride for bias_t/lse/delta (0 => L; padded => (L+7)&~7)
};

// Runtime device/SMEM cache (thread-safe, zero cudaMalloc, capture-safe).
struct RuntimeCache {
  template <typename Kernel>
  static cudaError_t set_smem(Kernel kernel, int bytes, cudaStream_t stream = nullptr) {
    if (bytes <= 48 * 1024) return cudaSuccess;
    int device = 0;
    cudaError_t st = cudaGetDevice(&device);
    if (st != cudaSuccess) return st;
    static std::mutex mu;
    static std::set<std::tuple<int, const void*, int>> done;
    const auto key = std::make_tuple(device, reinterpret_cast<const void*>(kernel), bytes);
    std::lock_guard<std::mutex> lk(mu);
    if (done.count(key)) return cudaSuccess;
    if (stream != nullptr) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      st = cudaStreamIsCapturing(stream, &cap);
      if (st != cudaSuccess) return st;
      if (cap != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
    }
    st = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (st == cudaSuccess) done.insert(key);
    return st;
  }

  static int sm_count(int device) {
    static std::mutex mu;
    static std::map<int, int> cache;
    std::lock_guard<std::mutex> lk(mu);
    int& v = cache[device];
    if (v <= 0) {
      int n = 0;
      if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || n <= 0)
        return 1;
      v = n;
    }
    return v;
  }

  template <typename... Kernels>
  static cudaError_t load_kernels(Kernels... ks) {
    cudaFuncAttributes attr{};
    for (const void* k : {reinterpret_cast<const void*>(ks)...}) {
      cudaError_t st = cudaFuncGetAttributes(&attr, k);
      if (st != cudaSuccess) return st;
    }
    return cudaSuccess;
  }
};

// -----------------------------------------------------------------------------
// Compact cp.async helpers (zero persistent loader structs in registers!)
// -----------------------------------------------------------------------------
template <int BM, int BN, int NB, int NTHR, bool Q_CHECK, bool K_CHECK>
TC2_OC_CORE_DEVI void issue_kv_bias(
    uint32_t sbase, uint32_t off_kv, uint32_t off_b,
    int kv_bytes, int b_bytes, int st, int j, int r,
    const bf* k_base, const bf* v_base, const bf* b_base,
    long long k_tok, long long k_row, long long v_tok, long long v_row,
    int L, int row0, int qt, int tid) {
  constexpr int GR = 4;               // HD=32 -> 4 x 16B granules/row
  constexpr int KVG = 2 * BN * GR;    // 256 granules for BN=32
  constexpr int KVN = (KVG + NTHR - 1) / NTHR;
  const bool r_live = !Q_CHECK || (row0 + r < L);
#pragma unroll
  for (int i = 0; i < KVN; ++i) {
    const int c = tid + NTHR * i;
    if (c < KVG) {
      const int which = c / (BN * GR);
      const int w = c - which * (BN * GR);
      const int tok = w >> 2;
      const int g = w & 3;
      const uint32_t dst = sbase + off_kv + st * kv_bytes + which * (kv_bytes >> 1) + swz32(tok, g);
      const bf* ptr0 = (which ? v_base : k_base)
                       + (long long)(row0) * (which ? v_row : k_row)
                       + (long long)tok * (which ? v_tok : k_tok) + g * 8;
      if constexpr (!Q_CHECK && !K_CHECK) {
        cp_async16_nb(dst, ptr0 + (long long)r * (which ? v_row : k_row)
                                + (long long)(j * BN) * (which ? v_tok : k_tok));
      } else {
        const bool k_live = !K_CHECK || (j * BN + tok < L);
        const bool live = r_live && k_live;
        cp_async16(dst,
                   live ? (ptr0 + (long long)r * (which ? v_row : k_row)
                                + (long long)(j * BN) * (which ? v_tok : k_tok))
                        : ptr0,
                   live ? 16u : 0u);
      }
    }
  }
  if (r == 0) {
    constexpr int BI = (BM * (BN / 8) + NTHR - 1) / NTHR;
#pragma unroll
    for (int i = 0; i < BI; ++i) {
      const int c = tid + NTHR * i;
      if (c < BM * (BN / 8)) {
        const int br = c >> 2;
        const int gg = c & 3;
        const uint32_t dst = sbase + off_b + (j % NB) * b_bytes + swz32(br, gg);
        const bf* bp0 = b_base + (long long)(qt * BM + br) * L + gg * 8;
        if constexpr (!Q_CHECK && !K_CHECK) {
          cp_async16_nb(dst, bp0 + j * BN);
        } else {
          const bool qr_live = !Q_CHECK || (qt * BM + br < L);
          const bool kc_live = !K_CHECK || (j * BN + gg * 8 < L);
          const bool live = qr_live && kc_live;
          cp_async16(dst, live ? (bp0 + j * BN) : bp0, live ? 16u : 0u);
        }
      }
    }
  }
  cp_async_commit();
}

// -----------------------------------------------------------------------------
// Forward Core: fwd_opt_kernel
//   - Q_REG: stage Q once via SMEM -> qa[R][2][4], reuse 100% SMEM for KV+B ring!
//   - K_TAIL: peeled tail tile (j = NJ_FULL) outside predicate-free loop (j < NJ_FULL).
//   - Q_TAIL: false on interior CTAs (100% predicate-free Q).
//   - B2_SMEM: load bias on demand as packed u32 (saves 16 regs for high occ).
//   - SWIZZLE: 0=(qt,row0,h), 1=(h,qt,row0), 2=(row0,qt,h).
// -----------------------------------------------------------------------------
template <int BM_, int R_, int NKV_, int MINB_, bool Q_REG_, bool B2_SMEM_,
          bool Q_TAIL_, bool K_TAIL_, int SWIZZLE_ = 0>
struct FwdOptCfg {
  static constexpr int BM = BM_, R = R_, NKV = NKV_, MINB = MINB_;
  static constexpr int BN = 32, HD = 32, NT = 4, KB = 2, KS = 2, NTV = 4, GR = 4;
  static constexpr int NTHR = 2 * BM_;  // 16 queries/warp
  static constexpr bool Q_REG = Q_REG_, B2_SMEM = B2_SMEM_;
  static constexpr bool Q_TAIL = Q_TAIL_, K_TAIL = K_TAIL_;
  static constexpr int SWIZZLE = SWIZZLE_;
  static constexpr int Q_BYTES = BM * HD * 2;
  static constexpr int KV_BYTES = 2 * BN * HD * 2;   // 4,096 B
  static constexpr int B_BYTES = BM * BN * 2;        // 4,096 B (BM=64) or 8,192 B (BM=128)
  static constexpr int NB = (!B2_SMEM_ && NKV_ <= 2 * R_) ? 2 : ((R_ == 1) ? NKV_ : (((NKV_ - 1) / R_) + 2));
  static constexpr int OFF_Q = 0;
  static constexpr int OFF_KV = Q_REG ? 0 : (R * Q_BYTES);
  static constexpr int OFF_B = OFF_KV + NKV * KV_BYTES;
  static constexpr int LOOP_SMEM = OFF_B + NB * B_BYTES;
  static constexpr int SMEM = Q_REG ? (LOOP_SMEM > R * Q_BYTES ? LOOP_SMEM : R * Q_BYTES) : LOOP_SMEM;
  static_assert(SMEM * MINB <= kMaxDynSmem99K, "FwdOptCfg exceeds 99 KiB SMEM");
};

template <class G, bool MK, bool LOG2E_FOLD = false>
TC2_OC_CORE_DEVI void fwd_step_opt(
    float scl, const uint32_t (&qa)[2][4], uint32_t kbase, uint32_t bb,
    const float (*b2_reg)[4], uint32_t bm, int lane, int warp,
    float (&acc)[4][4], float (&m)[2], float (&l)[2]) {
  float sacc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
  score_qk_16x32(sacc, qa, kbase, lane);
  float mx[2] = {-INFINITY, -INFINITY};
  const int g8 = lane >> 2;
  const int q4 = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    if constexpr (G::B2_SMEM) {
      const uint32_t u0 = lds32_ro(bb + swz32(warp * 16 + g8, nt) + q4 * 4);
      const uint32_t u1 = lds32_ro(bb + swz32(warp * 16 + g8 + 8, nt) + q4 * 4);
      if constexpr (LOG2E_FOLD) {
        sacc[nt][0] = fmaf(sacc[nt][0], scl, bf16lo(u0));
        sacc[nt][1] = fmaf(sacc[nt][1], scl, bf16hi(u0));
        sacc[nt][2] = fmaf(sacc[nt][2], scl, bf16lo(u1));
        sacc[nt][3] = fmaf(sacc[nt][3], scl, bf16hi(u1));
      } else {
        sacc[nt][0] = fmaf(sacc[nt][0], scl, bf16lo(u0) * kLog2E);
        sacc[nt][1] = fmaf(sacc[nt][1], scl, bf16hi(u0) * kLog2E);
        sacc[nt][2] = fmaf(sacc[nt][2], scl, bf16lo(u1) * kLog2E);
        sacc[nt][3] = fmaf(sacc[nt][3], scl, bf16hi(u1) * kLog2E);
      }
    } else {
      sacc[nt][0] = fmaf(sacc[nt][0], scl, b2_reg[nt][0]);
      sacc[nt][1] = fmaf(sacc[nt][1], scl, b2_reg[nt][1]);
      sacc[nt][2] = fmaf(sacc[nt][2], scl, b2_reg[nt][2]);
      sacc[nt][3] = fmaf(sacc[nt][3], scl, b2_reg[nt][3]);
    }
    if constexpr (MK) {
      apply_key_mask_pair(sacc[nt], bm, q4, nt);
    }
    mx[0] = fmaxf(mx[0], fmaxf(sacc[nt][0], sacc[nt][1]));
    mx[1] = fmaxf(mx[1], fmaxf(sacc[nt][2], sacc[nt][3]));
  }
  float nm[2], mnew[2];
  bool upd[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
    const float mxl = LOG2E_FOLD ? __fmul_rn(mx[hh], kLog2E) : mx[hh];
    upd[hh] = (mxl > m[hh] + kLazyTau);
    mnew[hh] = upd[hh] ? mxl : m[hh];
    nm[hh] = (mnew[hh] == -INFINITY) ? 0.f : -mnew[hh];
  }
  uint32_t pa[2][4];
  float rs[2] = {0.f, 0.f};
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const float p0 = LOG2E_FOLD ? ex2f2(__fadd_rn(__fmul_rn(sacc[nt][0], kLog2E), nm[0])) : ex2f2(sacc[nt][0] + nm[0]);
    const float p1 = LOG2E_FOLD ? ex2f2(__fadd_rn(__fmul_rn(sacc[nt][1], kLog2E), nm[0])) : ex2f2(sacc[nt][1] + nm[0]);
    const float p2 = LOG2E_FOLD ? ex2f2(__fadd_rn(__fmul_rn(sacc[nt][2], kLog2E), nm[1])) : ex2f2(sacc[nt][2] + nm[1]);
    const float p3 = LOG2E_FOLD ? ex2f2(__fadd_rn(__fmul_rn(sacc[nt][3], kLog2E), nm[1])) : ex2f2(sacc[nt][3] + nm[1]);
    rs[0] += p0 + p1;
    rs[1] += p2 + p3;
    pa[nt >> 1][(nt & 1) * 2] = pack_bf16(p0, p1);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(p2, p3);
  }
  if (__any_sync(0xffffffffu, upd[0] | upd[1])) {
    const float al0 = upd[0] ? ex2f2(m[0] - mnew[0]) : 1.f;
    const float al1 = upd[1] ? ex2f2(m[1] - mnew[1]) : 1.f;
    l[0] = fmaf(l[0], al0, rs[0]);
    l[1] = fmaf(l[1], al1, rs[1]);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      acc[nt][0] *= al0; acc[nt][1] *= al0;
      acc[nt][2] *= al1; acc[nt][3] *= al1;
    }
    m[0] = mnew[0];
    m[1] = mnew[1];
  } else {
    l[0] += rs[0];
    l[1] += rs[1];
  }
  const uint32_t vbase = kbase + (G::KV_BYTES >> 1);
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t vb[4];
      ldsm_x4_t(vb, vbase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
      mma16816(acc[2 * np], pa[c], vb[0], vb[1]);
      mma16816(acc[2 * np + 1], pa[c], vb[2], vb[3]);
    }
}

template <class G>
__global__ void __launch_bounds__(G::NTHR, G::MINB)
tc2_ta_oc_core_fwd_kernel(const FwdCoreParams p) {
  constexpr int BM = G::BM, R = G::R, NKV = G::NKV, BN = 32, NTHR = G::NTHR;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int L = p.L;
  const int NJ_FULL = L >> 5;            // L / 32
  const int NJ = G::K_TAIL ? ((L + BN - 1) >> 5) : NJ_FULL;
  const int NS = R * NJ;

  int qt, gi, h, z;
  if constexpr (G::SWIZZLE == 1) {
    h = blockIdx.x % p.H;
    z = blockIdx.x / p.H;
    qt = p.qt_off + blockIdx.y;
    gi = p.row0_off + blockIdx.z;
  } else if constexpr (G::SWIZZLE == 2) {
    gi = p.row0_off + blockIdx.x;
    qt = p.qt_off + blockIdx.y;
    h = blockIdx.z % p.H;
    z = blockIdx.z / p.H;
  } else {
    qt = p.qt_off + blockIdx.x;
    gi = p.row0_off + blockIdx.y;
    h = blockIdx.z % p.H;
    z = blockIdx.z / p.H;
  }
  const int row0 = gi * R;
  const bf* q_h = p.q + (long long)z * p.lq.z + (long long)h * p.lq.head;
  const bf* k_h = p.k + (long long)z * p.lk.z + (long long)h * p.lk.head;
  const bf* v_h = p.v + (long long)z * p.lv.z + (long long)h * p.lv.head;
  const bf* b_h = p.bias + (long long)(z * p.H + h) * L * L;

  // Stage Q into SMEM (group 0)
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool r_live = !G::Q_TAIL || (row0 + r < L);
#pragma unroll
    for (int i = 0; i < (BM * 4 + NTHR - 1) / NTHR; ++i) {
      const int c = tid + NTHR * i;
      if (c < BM * 4) {
        const int tok = c >> 2, g = c & 3;
        const uint32_t dst = sbase + G::OFF_Q + r * G::Q_BYTES + swz32(tok, g);
        const bf* src = q_h + (long long)(row0 + r) * p.lq.row + (long long)(qt * BM + tok) * p.lq.tok + g * 8;
        if constexpr (!G::Q_TAIL) {
          cp_async16_nb(dst, src);
        } else {
          const bool live = r_live && (qt * BM + tok < L);
          cp_async16(dst, live ? src : q_h, live ? 16u : 0u);
        }
      }
    }
  }
  cp_async_commit();

  uint32_t qa_reg[G::Q_REG ? R : 1][2][4];
  if constexpr (G::Q_REG) {
    cp_async_wait<0>();
    __syncthreads();
    const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        ldsm_x4(qa_reg[r][ks], sbase + G::OFF_Q + r * G::Q_BYTES + swz32(qrow, 2 * ks + (lane >> 4)));
    __syncthreads();  // all warps finished reading Q before reusing SMEM for KV/B!
  }

  // Hoist K/V and bias loader addresses & swizzled SMEM offsets outside hot j-loop.
  constexpr int KVN = (256 + NTHR - 1) / NTHR;
  const bf* kv_src[KVN];
  uint32_t kv_dst[KVN];
  int kv_tok_v[KVN];
  long long kv_row_s[KVN], kv_tok_s[KVN];
#pragma unroll
  for (int i = 0; i < KVN; ++i) {
    const int c = tid + NTHR * i;
    if (256 % NTHR == 0 || c < 256) {
      const int which = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
      kv_dst[i] = (uint32_t)(which * (G::KV_BYTES >> 1)) + swz32(tok, g);
      kv_tok_v[i] = tok;
      kv_row_s[i] = which ? p.lv.row : p.lk.row;
      kv_tok_s[i] = which ? p.lv.tok : p.lk.tok;
      kv_src[i] = (which ? v_h : k_h) + (long long)row0 * kv_row_s[i]
                  + (long long)tok * kv_tok_s[i] + g * 8;
    } else {
      kv_src[i] = nullptr; kv_dst[i] = 0u; kv_tok_v[i] = 0; kv_row_s[i] = 0; kv_tok_s[i] = 0;
    }
  }
  constexpr int BG = BM * (BN / 8);
  constexpr int BI = (BG + NTHR - 1) / NTHR;
  const bf* b_src[BI];
  uint32_t b_dst[BI];
  int b_row[BI], b_col[BI];
#pragma unroll
  for (int i = 0; i < BI; ++i) {
    const int c = tid + NTHR * i;
    if (BG % NTHR == 0 || c < BG) {
      const int br = c >> 2, gg = c & 3;
      b_row[i] = br; b_col[i] = gg * 8;
      b_dst[i] = swz32(br, gg);
      b_src[i] = b_h + (long long)(qt * BM + br) * L + gg * 8;
    } else {
      b_src[i] = nullptr; b_dst[i] = 0u; b_row[i] = 0; b_col[i] = 0;
    }
  }

  auto issue_s = [&](int s) {
    if (s < NS) {
      const int j = s / R, r = s - j * R, st = s % NKV;
      const bool r_live = !G::Q_TAIL || (row0 + r < L);
      const bool k_check = G::K_TAIL && (j >= NJ_FULL);
#pragma unroll
      for (int i = 0; i < KVN; ++i) {
        if (256 % NTHR == 0 || kv_src[i] != nullptr) {
          if constexpr (!G::Q_TAIL && !G::K_TAIL) {
            cp_async16_nb(sbase + G::OFF_KV + st * G::KV_BYTES + kv_dst[i],
                          kv_src[i] + (long long)r * kv_row_s[i]
                                    + (long long)(j * BN) * kv_tok_s[i]);
          } else {
            const bool k_live = !k_check || (j * BN + kv_tok_v[i] < L);
            const bool live = r_live && k_live;
            const bf* src = live ? (kv_src[i] + (long long)r * kv_row_s[i]
                                              + (long long)(j * BN) * kv_tok_s[i])
                                 : kv_src[i];
            cp_async16(sbase + G::OFF_KV + st * G::KV_BYTES + kv_dst[i], src, live ? 16u : 0u);
          }
        }
      }
      if (r == 0) {
#pragma unroll
        for (int i = 0; i < BI; ++i) {
          if (BG % NTHR == 0 || b_src[i] != nullptr) {
            if constexpr (!G::Q_TAIL && !G::K_TAIL) {
              cp_async16_nb(sbase + G::OFF_B + (j % G::NB) * G::B_BYTES + b_dst[i],
                            b_src[i] + j * BN);
            } else {
              const bool qr_live = !G::Q_TAIL || (qt * BM + b_row[i] < L);
              const bool kc_live = !k_check || (j * BN + b_col[i] < L);
              const bool live = qr_live && kc_live;
              cp_async16(sbase + G::OFF_B + (j % G::NB) * G::B_BYTES + b_dst[i],
                         live ? (b_src[i] + j * BN) : b_src[i], live ? 16u : 0u);
            }
          }
        }
      }
    }
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < NKV - 1; ++s) issue_s(s);

  float acc[R][4][4], m[R][2], l[R][2];
  float b2_reg[G::B2_SMEM ? 1 : 4][4];
#pragma unroll
  for (int row_i = 0; row_i < R; ++row_i) {
    l[row_i][0] = 0.0f;
    l[row_i][1] = 0.0f;
    m[row_i][0] = -INFINITY;
    m[row_i][1] = -INFINITY;
#pragma unroll
    for (int col_t = 0; col_t < 4; ++col_t) {
#pragma unroll
      for (int c_i = 0; c_i < 4; ++c_i) {
        acc[row_i][col_t][c_i] = 0.0f;
      }
    }
  }

  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  // 1) Predicate-free main K-tile loop (all 32 keys guaranteed live!)
  for (int j = 0; j < NJ_FULL; ++j) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int s = j * R + r, st = s % NKV;
      cp_async_wait<NKV - 2>();
      __syncthreads();
      issue_s(s + NKV - 1);
      const uint32_t bb = sbase + G::OFF_B + (j % G::NB) * G::B_BYTES;
      if constexpr (!G::B2_SMEM) {
        if (r == 0) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint32_t u0 = lds32_ro(bb + swz32(warp * 16 + (lane >> 2), nt) + (lane & 3) * 4);
            const uint32_t u1 = lds32_ro(bb + swz32(warp * 16 + (lane >> 2) + 8, nt) + (lane & 3) * 4);
            b2_reg[nt][0] = bf16lo(u0) * kLog2E;
            b2_reg[nt][1] = bf16hi(u0) * kLog2E;
            b2_reg[nt][2] = bf16lo(u1) * kLog2E;
            b2_reg[nt][3] = bf16hi(u1) * kLog2E;
          }
        }
      }
      const uint32_t kbase = sbase + G::OFF_KV + st * G::KV_BYTES;
      if constexpr (G::Q_REG) {
        fwd_step_opt<G, false>(p.scl, qa_reg[r], kbase, bb, b2_reg, 0xffffffffu, lane, warp, acc[r], m[r], l[r]);
      } else {
        const uint32_t qaddr = sbase + G::OFF_Q + r * G::Q_BYTES;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          ldsm_x4(qa_reg[0][ks], qaddr + swz32(qrow, 2 * ks + (lane >> 4)));
        }
        fwd_step_opt<G, false>(p.scl, qa_reg[0], kbase, bb, b2_reg, 0xffffffffu, lane, warp, acc[r], m[r], l[r]);
      }
    }
  }

  // 2) Peeled final K-tail iteration (only emitted when K_TAIL == true!)
  if constexpr (G::K_TAIL) {
    if (NJ_FULL < NJ) {
      const int j = NJ_FULL;
      const uint32_t kbm = (1u << (L - j * BN)) - 1u;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int s = j * R + r, st = s % NKV;
        cp_async_wait<NKV - 2>();
        __syncthreads();
        issue_s(s + NKV - 1);
        const uint32_t bb = sbase + G::OFF_B + (j % G::NB) * G::B_BYTES;
        if constexpr (!G::B2_SMEM) {
          if (r == 0) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              const uint32_t u0 = lds32_ro(bb + swz32(warp * 16 + (lane >> 2), nt) + (lane & 3) * 4);
              const uint32_t u1 = lds32_ro(bb + swz32(warp * 16 + (lane >> 2) + 8, nt) + (lane & 3) * 4);
              b2_reg[nt][0] = bf16lo(u0) * kLog2E;
              b2_reg[nt][1] = bf16hi(u0) * kLog2E;
              b2_reg[nt][2] = bf16lo(u1) * kLog2E;
              b2_reg[nt][3] = bf16hi(u1) * kLog2E;
            }
          }
        }
        const uint32_t kbase = sbase + G::OFF_KV + st * G::KV_BYTES;
        if constexpr (G::Q_REG) {
          fwd_step_opt<G, true>(p.scl, qa_reg[r], kbase, bb, b2_reg, kbm, lane, warp, acc[r], m[r], l[r]);
        } else {
          const uint32_t qaddr = sbase + G::OFF_Q + r * G::Q_BYTES;
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            ldsm_x4(qa_reg[0][ks], qaddr + swz32(qrow, 2 * ks + (lane >> 4)));
          }
          fwd_step_opt<G, true>(p.scl, qa_reg[0], kbase, bb, b2_reg, kbm, lane, warp, acc[r], m[r], l[r]);
        }
      }
    }
  }

  // Epilogue
  const int g8 = lane >> 2, q4 = lane & 3;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (G::Q_TAIL && row0 + r >= L) continue;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l[r][hh];
      const unsigned qmask = 0xfu << (threadIdx.x & 28u);
      lt += __shfl_xor_sync(qmask, lt, 1);
      lt += __shfl_xor_sync(qmask, lt, 2);
      const int query = qt * BM + warp * 16 + g8 + 8 * hh;
      if (G::Q_TAIL && query >= L) continue;
      const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
      bf* orow = p.out + (long long)z * p.lo.z + (long long)(row0 + r) * p.lo.row
                 + (long long)query * p.lo.tok + (long long)h * p.lo.head;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        stg32(orow + 8 * nt + 2 * q4, pack_bf16(acc[r][nt][2 * hh] * inv, acc[r][nt][2 * hh + 1] * inv));
      }
      if (p.lse != nullptr && q4 == 0) {
        const float mm = (m[r][hh] == -INFINITY) ? -1e38f : m[r][hh];
        p.lse[((long long)(z * p.H + h) * L + (row0 + r)) * L + query] = mm + log2f(lt > 0.f ? lt : 1.f);
      }
    }
  }
}

// Skinny BM=16 forward fringe kernel (for L % 64 in {8, 16}, e.g., L=200, 208, 464):
//   4 warps (128 thr) process 4 pair rows simultaneously (1 warp = 1 row x 16 queries!).
//   ALL 4 warps share the exact same bias[16, 32] tile (1 KiB!). 0% wasted warps!
template <bool K_TAIL, int NKV = 2, int MINB = 4>
__global__ void __launch_bounds__(128, MINB)
tc2_ta_oc_core_fwd_fringe16_kernel(const FwdCoreParams p) {
  constexpr int R = 4, BN = 32, B_BYTES = 16 * BN * 2;
  constexpr int OFF_Q = 0;
  // SMEM = max(R * 1024, NKV * 4096 + 2 * 1024) = 10,240 B (for NKV=2) -> >= 6 CTAs/SM!
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int L = p.L, NJ_FULL = L >> 5, NJ = K_TAIL ? ((L + 31) >> 5) : NJ_FULL;
  const int q0 = p.qt_off;   // exact starting query index (e.g. (L / 64) * 64)
  const int row0 = blockIdx.y * R;
  const int h = blockIdx.z % p.H, z = blockIdx.z / p.H;
  const int rem_q = L - q0;  // 1..16

  const bf* q_h = p.q + (long long)z * p.lq.z + (long long)h * p.lq.head;
  const bf* k_h = p.k + (long long)z * p.lk.z + (long long)h * p.lk.head;
  const bf* v_h = p.v + (long long)z * p.lv.z + (long long)h * p.lv.head;
  const bf* b_h = p.bias + (long long)(z * p.H + h) * L * L;

  // Each warp loads its own pair row's Q[16, 32] (64 granules = 2 per lane) into SMEM -> qa regs
  const int my_row = row0 + warp;
  const bool my_r_live = my_row < L;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int c = lane + 32 * i;
    const int tok = c >> 2, g = c & 3;
    const bool live = my_r_live && (tok < rem_q);
    const bf* src = q_h + (long long)my_row * p.lq.row + (long long)(q0 + tok) * p.lq.tok + g * 8;
    cp_async16(sbase + OFF_Q + warp * 1024 + swz32(tok, g), live ? src : q_h, live ? 16u : 0u);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  uint32_t qa[2][4];
  const int qrow = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int ks = 0; ks < 2; ++ks)
    ldsm_x4(qa[ks], sbase + OFF_Q + warp * 1024 + swz32(qrow, 2 * ks + (lane >> 4)));
  __syncthreads();

  // Stage KV of all 4 rows in each j step with 1 warp per row (warp-private, no inter-warp sync for KV; bias only).
  // Layout: OFF_KV + (st * 4 + warp) * 4096 B (NKV=2 double-buffered: 32 KiB KV + 2 KiB bias = 34 KiB SMEM, 2 CTAs/SM in 99 KiB).
  constexpr int WK_BYTES = 4096;
  constexpr int ST_KV_BYTES = R * WK_BYTES;  // 16,384 B
  constexpr int B_OFF = NKV * ST_KV_BYTES;
  auto issue_j = [&](int j) {
    if (j < NJ) {
      const int st = j % NKV;
      const bool k_check = K_TAIL && (j == NJ_FULL);
      // Each warp loads its own row's K and V (64 granules each, 256 total? 128 granules * 2? 2*32*4=256 granules = 8 per lane!)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c = lane + 32 * i;
        const int which = c >> 7;
        const int w = c & 127;
        const int tok = w >> 2, g = w & 3;
        const uint32_t dst = sbase + (st * R + warp) * WK_BYTES + which * 2048 + swz32(tok, g);
        const long long rt = which ? p.lv.row : p.lk.row;
        const long long tt = which ? p.lv.tok : p.lk.tok;
        const bf* base = which ? v_h : k_h;
        const bool live = my_r_live && (!k_check || (j * BN + tok < L));
        const bf* src = base + (long long)my_row * rt + (long long)(j * BN + tok) * tt + g * 8;
        cp_async16(dst, live ? src : base, live ? 16u : 0u);
      }
      // All 4 warps cooperatively load shared bias[16, 32] (64 granules total, tid < 64)
      if (tid < 64) {
        const int br = tid >> 2, gg = tid & 3;
        const bool live = (br < rem_q) && (!k_check || (j * BN + gg * 8 < L));
        const bf* src = b_h + (long long)(q0 + br) * L + j * BN + gg * 8;
        cp_async16(sbase + B_OFF + (j & 1) * B_BYTES + swz32(br, gg), live ? src : b_h, live ? 16u : 0u);
      }
    }
    cp_async_commit();
  };

#pragma unroll
  for (int j = 0; j < NKV - 1; ++j) issue_j(j);

  float acc[4][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

  auto run_j = [&](int j, bool tail_k) {
    cp_async_wait<NKV - 2>();
    __syncthreads();
    issue_j(j + NKV - 1);
    const int st = j % NKV;
    const uint32_t kbase = sbase + (st * R + warp) * WK_BYTES;
    const uint32_t vbase = kbase + 2048;
    const uint32_t bb = sbase + B_OFF + (j & 1) * B_BYTES;
    const int g8 = lane >> 2, q4 = lane & 3;
    float sacc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
    score_qk_16x32(sacc, qa, kbase, lane);
    const uint32_t kbm = tail_k ? ((1u << (L - j * BN)) - 1u) : 0xffffffffu;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint32_t u0 = lds32_ro(bb + swz32(g8, nt) + q4 * 4);
      const uint32_t u1 = lds32_ro(bb + swz32(g8 + 8, nt) + q4 * 4);
      sacc[nt][0] = fmaf(sacc[nt][0], p.scl, bf16lo(u0) * kLog2E);
      sacc[nt][1] = fmaf(sacc[nt][1], p.scl, bf16hi(u0) * kLog2E);
      sacc[nt][2] = fmaf(sacc[nt][2], p.scl, bf16lo(u1) * kLog2E);
      sacc[nt][3] = fmaf(sacc[nt][3], p.scl, bf16hi(u1) * kLog2E);
    }
    float alpha[2];
    uint32_t pa[2][4];
    if (tail_k) {
      online_softmax_apply_16x32<true>(sacc, kbm, q4, m, l, alpha, pa);
    } else {
      online_softmax_apply_16x32<false>(sacc, 0xffffffffu, q4, m, l, alpha, pa);
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      acc[nt][0] *= alpha[0]; acc[nt][1] *= alpha[0];
      acc[nt][2] *= alpha[1]; acc[nt][3] *= alpha[1];
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t vb[4];
        ldsm_x4_t(vb, vbase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(acc[2 * np], pa[c], vb[0], vb[1]);
        mma16816(acc[2 * np + 1], pa[c], vb[2], vb[3]);
      }
  };

  for (int j = 0; j < NJ_FULL; ++j) run_j(j, false);
  if constexpr (K_TAIL) {
    if (NJ_FULL < NJ) run_j(NJ_FULL, true);
  }

  if (!my_r_live) return;
  const int g8 = lane >> 2, q4 = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int dq = g8 + 8 * hh;
    if (dq >= rem_q) continue;
    float lt = l[hh];
    const unsigned qmask = 0xfu << (threadIdx.x & 28u);
    lt += __shfl_xor_sync(qmask, lt, 1);
    lt += __shfl_xor_sync(qmask, lt, 2);
    const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
    const int query = q0 + dq;
    bf* orow = p.out + (long long)z * p.lo.z + (long long)my_row * p.lo.row
               + (long long)query * p.lo.tok + (long long)h * p.lo.head;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      stg32(orow + 8 * nt + 2 * q4, pack_bf16(acc[nt][2 * hh] * inv, acc[nt][2 * hh + 1] * inv));
    if (p.lse != nullptr && q4 == 0) {
      const float mm = (m[hh] == -INFINITY) ? -1e38f : m[hh];
      p.lse[((long long)(z * p.H + h) * L + my_row) * L + query] = mm + log2f(lt > 0.f ? lt : 1.f);
    }
  }
}

// -----------------------------------------------------------------------------
// Backward dQ Core: tc2_ta_oc_core_dq_kernel
//   Dramatically cuts register live ranges (228 regs -> 96-128 regs, 0 spills!):
//     - QDO_REG: 1-time SMEM staging of Q & dO into regs, reuses 100% SMEM for KV+B!
//     - B2_SMEM: reads bias packed from SMEM on demand (-12..16 regs).
//     - SPLIT_SDP: sequential S=QK^T then dP=dOV^T (no overlap of qa/da; if P_BF16,
//       also no overlap of sacc/dpacc!).
//     - USE_RED: fire-and-forget red.global.add.f32 (or v2.f32 on sm90+/sm120a!).
//     - DB_SMEM_RED (NW==8, R==2): warps 0..3 own row 0, warps 4..7 own row 1, sharing
//       bias[64,32] and pre-reducing db across the 2 rows in 8 KiB SMEM before red.add!
//       (Hits 2 CTAs/SM = 512 thr/SM = 33.3% occ, 48 KiB SMEM, ~100 regs, 0 spills!)
// -----------------------------------------------------------------------------
template <int BM_, int R_, int NW_, int NKV_, int MINB_,
          bool QDO_REG_, bool B2_SMEM_, bool SPLIT_SDP_, bool P_BF16_,
          bool DB_ATOMIC_, bool USE_RED_, bool DB_SMEM_RED_,
          bool Q_TAIL_, bool K_TAIL_, int SWIZZLE_ = 1>
struct DqOptCfg {
  static constexpr int BM = BM_, R = R_, NW = NW_, NKV = NKV_, MINB = MINB_;
  static constexpr int BN = 32, HD = 32, NTHR = NW_ * 32;
  static constexpr bool ROW_SPLIT = (NW_ == 2 * (BM_ / 16));  // 2 row-halves in parallel!
  static constexpr int ROW_GROUPS = ROW_SPLIT ? 2 : 1;
  static constexpr int R_PER_W = R_ / ROW_GROUPS;
  static_assert(R_ % ROW_GROUPS == 0, "R must divide ROW_GROUPS");
  static constexpr bool QDO_REG = QDO_REG_, B2_SMEM = B2_SMEM_;
  static constexpr bool SPLIT_SDP = SPLIT_SDP_, P_BF16 = P_BF16_;
  static constexpr bool DB_ATOMIC = DB_ATOMIC_, USE_RED = USE_RED_, DB_SMEM_RED = DB_SMEM_RED_;
  static constexpr bool Q_TAIL = Q_TAIL_, K_TAIL = K_TAIL_;
  static constexpr int SWIZZLE = SWIZZLE_;
  static constexpr int Q_BYTES = BM * HD * 2;
  static constexpr int KV_BYTES = 2 * BN * HD * 2;       // 4,096 B per row
  static constexpr int B_BYTES = BM * BN * 2;            // 4,096 B (BM=64)
  static constexpr int DB_RED_BYTES = (DB_SMEM_RED && ROW_SPLIT && DB_ATOMIC) ? (BM * BN * 4) : 0;  // 8,192 B
  static constexpr int NB = (!B2_SMEM_ && NKV_ <= 2 * R_PER_W) ? 2 : ((R_PER_W == 1) ? NKV_ : (((NKV_ - 1) / R_PER_W) + 2));
  static constexpr int OFF_Q = 0;
  static constexpr int OFF_DO = OFF_Q + R * Q_BYTES;
  static constexpr int OFF_KV = QDO_REG ? 0 : (OFF_DO + R * Q_BYTES);
  static constexpr int KV_STRIDE = ROW_GROUPS * KV_BYTES;
  static constexpr int OFF_B = OFF_KV + NKV * KV_STRIDE;
  static constexpr int OFF_DBR = OFF_B + NB * B_BYTES;
  static constexpr int LOOP_SMEM = OFF_DBR + DB_RED_BYTES;
  static constexpr int INIT_SMEM = 2 * R * Q_BYTES;
  static constexpr int SMEM = QDO_REG ? (LOOP_SMEM > INIT_SMEM ? LOOP_SMEM : INIT_SMEM) : LOOP_SMEM;
  static_assert(SMEM * MINB <= kMaxDynSmem99K, "DqOptCfg exceeds 99 KiB SMEM");
};

template <class G, bool MK>
TC2_OC_CORE_DEVI void dq_step_opt(
    float scl, const uint32_t (&qa)[2][4], const uint32_t (&da)[2][4],
    uint32_t kbase, uint32_t bb, const float (*b2_reg)[4], uint32_t bm,
    int lane, int wq, const float (&lsev)[2], const float (&dlt)[2],
    float (&acc)[4][4], float (&dbacc)[4][4]) {
  const uint32_t vbase = kbase + (G::KV_BYTES >> 1);
  const int g8 = lane >> 2, q4 = lane & 3;
  [[maybe_unused]] const uint32_t sh = bm >> (2 * q4);

  uint32_t pa[2][4];
  if constexpr (G::SPLIT_SDP && G::P_BF16) {
    // Peak live: sacc[16] -> pa_p[8] -> dpacc[16] -> pa[8] (saves 16+ regs!)
    float sacc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t kb[4];
        ldsm_x4(kb, kbase + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(sacc[2 * pp], qa[ks], kb[0], kb[1]);
        mma16816(sacc[2 * pp + 1], qa[ks], kb[2], kb[3]);
      }
    uint32_t ppk[2][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float pval[4];
      if constexpr (G::B2_SMEM) {
        const uint32_t u0 = lds32_ro(bb + swz32(wq * 16 + g8, nt) + q4 * 4);
        const uint32_t u1 = lds32_ro(bb + swz32(wq * 16 + g8 + 8, nt) + q4 * 4);
        pval[0] = ex2f2(fmaf(sacc[nt][0], scl, bf16lo(u0) * kLog2E) - lsev[0]);
        pval[1] = ex2f2(fmaf(sacc[nt][1], scl, bf16hi(u0) * kLog2E) - lsev[0]);
        pval[2] = ex2f2(fmaf(sacc[nt][2], scl, bf16lo(u1) * kLog2E) - lsev[1]);
        pval[3] = ex2f2(fmaf(sacc[nt][3], scl, bf16hi(u1) * kLog2E) - lsev[1]);
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) pval[e] = ex2f2(fmaf(sacc[nt][e], scl, b2_reg[nt][e]) - lsev[e >> 1]);
      }
      if constexpr (MK) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const bool live = ((sh >> (8 * nt + (e & 1))) & 1u) != 0;
          pval[e] = live ? pval[e] : 0.f;
        }
      }
      ppk[nt >> 1][(nt & 1) * 2] = pack_bf16(pval[0], pval[1]);
      ppk[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(pval[2], pval[3]);
    }
    float dpacc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) dpacc[nt][0] = dpacc[nt][1] = dpacc[nt][2] = dpacc[nt][3] = 0.f;
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t vb[4];
        ldsm_x4(vb, vbase + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(dpacc[2 * pp], da[ks], vb[0], vb[1]);
        mma16816(dpacc[2 * pp + 1], da[ks], vb[2], vb[3]);
      }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint32_t pk0 = ppk[nt >> 1][(nt & 1) * 2];
      const uint32_t pk1 = ppk[nt >> 1][(nt & 1) * 2 + 1];
      const float d0 = bf16lo(pk0) * (dpacc[nt][0] - dlt[0]);
      const float d1 = bf16hi(pk0) * (dpacc[nt][1] - dlt[0]);
      const float d2 = bf16lo(pk1) * (dpacc[nt][2] - dlt[1]);
      const float d3 = bf16hi(pk1) * (dpacc[nt][3] - dlt[1]);
      dbacc[nt][0] += d0; dbacc[nt][1] += d1; dbacc[nt][2] += d2; dbacc[nt][3] += d3;
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(d0, d1);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(d2, d3);
    }
  } else {
    float sacc[4][4], dpacc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
      dpacc[nt][0] = dpacc[nt][1] = dpacc[nt][2] = dpacc[nt][3] = 0.f;
    }
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t kb[4];
        ldsm_x4(kb, kbase + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(sacc[2 * pp], qa[ks], kb[0], kb[1]);
        mma16816(sacc[2 * pp + 1], qa[ks], kb[2], kb[3]);
      }
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t vb[4];
        ldsm_x4(vb, vbase + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(dpacc[2 * pp], da[ks], vb[0], vb[1]);
        mma16816(dpacc[2 * pp + 1], da[ks], vb[2], vb[3]);
      }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float u0f, u1f, u2f, u3f;
      if constexpr (G::B2_SMEM) {
        const uint32_t u0 = lds32_ro(bb + swz32(wq * 16 + g8, nt) + q4 * 4);
        const uint32_t u1 = lds32_ro(bb + swz32(wq * 16 + g8 + 8, nt) + q4 * 4);
        u0f = bf16lo(u0) * kLog2E; u1f = bf16hi(u0) * kLog2E;
        u2f = bf16lo(u1) * kLog2E; u3f = bf16hi(u1) * kLog2E;
      } else {
        u0f = b2_reg[nt][0]; u1f = b2_reg[nt][1]; u2f = b2_reg[nt][2]; u3f = b2_reg[nt][3];
      }
      const float bu[4] = {u0f, u1f, u2f, u3f};
      float dsv[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float pv = ex2f2(fmaf(sacc[nt][e], scl, bu[e]) - lsev[e >> 1]);
        if constexpr (MK) pv = ((sh >> (8 * nt + (e & 1))) & 1u) != 0 ? pv : 0.f;
        dsv[e] = pv * (dpacc[nt][e] - dlt[e >> 1]);
        dbacc[nt][e] += dsv[e];
      }
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(dsv[0], dsv[1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(dsv[2], dsv[3]);
    }
  }
  // dQ += dS @ K
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t kb[4];
      ldsm_x4_t(kb, kbase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
      mma16816(acc[2 * np], pa[c], kb[0], kb[1]);
      mma16816(acc[2 * np + 1], pa[c], kb[2], kb[3]);
    }
}

template <class G, bool ALIGNED_L = true>
TC2_OC_CORE_DEVI void dq_issue_stage(
    uint32_t sbase, int s, int NS, int NJ_FULL, int L, int Lb, int row0, int qt, int tid,
    const bf* k_h, const bf* v_h, const bf* b_h,
    long long k_tok, long long k_row, long long v_tok, long long v_row) {
  if (s < NS) {
    constexpr int R_PER_W = G::R_PER_W;
    constexpr int RG = G::ROW_GROUPS;
    constexpr int BN = 32;
    const int j = s / R_PER_W;
    const int r_loc = s - j * R_PER_W;
    const int st = s % G::NKV;
    const bool k_check = G::K_TAIL && (j >= NJ_FULL);
    // Load RG rows of K|V cooperatively across NTHR threads (each row: 256 granules!)
    constexpr int KVG = RG * 2 * BN * 4;
    constexpr int KVN = (KVG + G::NTHR - 1) / G::NTHR;
#pragma unroll
    for (int i = 0; i < KVN; ++i) {
      const int c = tid + G::NTHR * i;
      if (c < KVG) {
        const int rg = c >> 8;
        const int cc = c & 255;
        const int which = cc >> 7;
        const int w = cc & 127;
        const int tok = w >> 2, g = w & 3;
        const int r_abs = rg * R_PER_W + r_loc;
        const uint32_t dst = sbase + G::OFF_KV + st * G::KV_STRIDE + rg * G::KV_BYTES
                             + which * (G::KV_BYTES >> 1) + swz32(tok, g);
        const long long rt = which ? v_row : k_row;
        const long long tt = which ? v_tok : k_tok;
        const bf* base = which ? v_h : k_h;
        if constexpr (!G::Q_TAIL && !G::K_TAIL) {
          cp_async16_nb(dst, base + (long long)(row0 + r_abs) * rt
                                  + (long long)(j * BN + tok) * tt + g * 8);
        } else {
          const bool r_live = !G::Q_TAIL || (row0 + r_abs < L);
          const bool k_live = !k_check || (j * BN + tok < L);
          const bool live = r_live && k_live;
          const bf* src = base + (long long)(row0 + r_abs) * rt
                               + (long long)(j * BN + tok) * tt + g * 8;
          cp_async16(dst, live ? src : base, live ? 16u : 0u);
        }
      }
    }
    if (r_loc == 0) {
      constexpr int BG = G::BM * (BN / 8);
      constexpr int BI = (BG + G::NTHR - 1) / G::NTHR;
      const size_t max_elems = static_cast<size_t>(L) * static_cast<size_t>(L);
#pragma unroll
      for (int i = 0; i < BI; ++i) {
        const int c = tid + G::NTHR * i;
        if (c < BG) {
          const int br = c >> 2, gg = c & 3;
          const uint32_t dst = sbase + G::OFF_B + (j % G::NB) * G::B_BYTES + swz32(br, gg);
          if constexpr (ALIGNED_L) {
            const bf* bp = b_h + (long long)(qt * G::BM + br) * Lb + j * BN + gg * 8;
            if constexpr (!G::Q_TAIL && !G::K_TAIL) {
              cp_async16_nb(dst, bp);
            } else {
              const bool qr_live = !G::Q_TAIL || (qt * G::BM + br < L);
              const bool kc_live = !k_check || (j * BN + gg * 8 < L);
              const bool live = qr_live && kc_live;
              cp_async16(dst, live ? bp : b_h, live ? 16u : 0u);
            }
          } else {
            const bool qr_live = !G::Q_TAIL || (qt * G::BM + br < L);
            const uint4 bv = load_bias_row_unaligned_u4(b_h, max_elems, qr_live, qt * G::BM + br, L, j * BN, gg);
            sts128(dst, bv);
          }
        }
      }
    }
  }
  cp_async_commit();
}

template <class G, bool ALIGNED_L = true>
__global__ void __launch_bounds__(G::NTHR, G::MINB)
tc2_ta_oc_core_dq_kernel(const DqCoreParams p) {
  constexpr int BM = G::BM, R = G::R, RPW = G::R_PER_W; (void)G::ROW_GROUPS;
  constexpr int NKV = G::NKV, BN = 32, NTHR = G::NTHR;
  constexpr int WQ_CNT = BM / 16;  // 4 for BM=64, 8 for BM=128
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g8 = lane >> 2, q4 = lane & 3;
  const int my_rg = G::ROW_SPLIT ? (warp / WQ_CNT) : 0;
  const int wq = G::ROW_SPLIT ? (warp % WQ_CNT) : warp;
  const int L = p.L, Lb = (p.L_b > 0) ? p.L_b : L, NJ_FULL = L >> 5;
  const int NJ = G::K_TAIL ? ((L + BN - 1) >> 5) : NJ_FULL;
  const int NS = RPW * NJ;

  int qt, gi, h, z;
  if constexpr (G::SWIZZLE == 1) {
    h = blockIdx.x % p.H;
    z = blockIdx.x / p.H;
    qt = p.qt_off + blockIdx.y;
    gi = blockIdx.z;
  } else if constexpr (G::SWIZZLE == 2) {
    gi = blockIdx.x;
    qt = p.qt_off + blockIdx.y;
    h = blockIdx.z % p.H;
    z = blockIdx.z / p.H;
  } else {
    qt = p.qt_off + blockIdx.x;
    gi = blockIdx.y;
    h = blockIdx.z % p.H;
    z = blockIdx.z / p.H;
  }
  const int row0 = gi * R;
  const bf* q_h = p.q + (long long)z * p.lq.z + (long long)h * p.lq.head;
  const bf* k_h = p.k + (long long)z * p.lk.z + (long long)h * p.lk.head;
  const bf* v_h = p.v + (long long)z * p.lv.z + (long long)h * p.lv.head;
  const bf* d_h = p.dov + (long long)z * p.ld.z + (long long)h * p.ld.head;
  const bf* b_h = p.bias + (long long)(z * p.H + h) * L * Lb;
  tc2::trunk::l2_pdl::pdl_wait();

  // Stage Q and dO for all R rows
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool r_live = !G::Q_TAIL || (row0 + r < L);
#pragma unroll
    for (int i = 0; i < (BM * 4 + NTHR - 1) / NTHR; ++i) {
      const int c = tid + NTHR * i;
      if (c < BM * 4) {
        const int tok = c >> 2, g = c & 3;
        const long long tq = (long long)(qt * BM + tok);
        const uint32_t sw = swz32(tok, g);
        const bf* qs = q_h + (long long)(row0 + r) * p.lq.row + tq * p.lq.tok + g * 8;
        const bf* ds = d_h + (long long)(row0 + r) * p.ld.row + tq * p.ld.tok + g * 8;
        if constexpr (!G::Q_TAIL) {
          cp_async16_nb(sbase + G::OFF_Q + r * G::Q_BYTES + sw, qs);
          cp_async16_nb(sbase + G::OFF_DO + r * G::Q_BYTES + sw, ds);
        } else {
          const bool live = r_live && (tq < L);
          cp_async16(sbase + G::OFF_Q + r * G::Q_BYTES + sw, live ? qs : q_h, live ? 16u : 0u);
          cp_async16(sbase + G::OFF_DO + r * G::Q_BYTES + sw, live ? ds : d_h, live ? 16u : 0u);
        }
      }
    }
  }
  cp_async_commit();

  const int qrow = wq * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  uint32_t qa_reg[G::QDO_REG ? RPW : 1][2][4];
  uint32_t da_reg[G::QDO_REG ? RPW : 1][2][4];
  if constexpr (G::QDO_REG) {
    cp_async_wait<0>();
    __syncthreads();
#pragma unroll
    for (int rl = 0; rl < RPW; ++rl) {
      const int r_abs = my_rg * RPW + rl;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint32_t sw = swz32(qrow, 2 * ks + (lane >> 4));
        ldsm_x4(qa_reg[rl][ks], sbase + G::OFF_Q + r_abs * G::Q_BYTES + sw);
        ldsm_x4(da_reg[rl][ks], sbase + G::OFF_DO + r_abs * G::Q_BYTES + sw);
      }
    }
    __syncthreads();  // free 100% of Q/dO SMEM for KV + B ring!
  }

#pragma unroll
  for (int s = 0; s < NKV - 1; ++s) {
    dq_issue_stage<G, ALIGNED_L>(sbase, s, NS, NJ_FULL, L, Lb, row0, qt, tid,
                                 k_h, v_h, b_h, p.lk.tok, p.lk.row, p.lv.tok, p.lv.row);
  }

  float acc[RPW][4][4], lsev[RPW][2], dlt[RPW][2];
  float b2_reg[G::B2_SMEM ? 1 : 4][4];
  float dbacc[4][4];
#pragma unroll
  for (int rl = 0; rl < RPW; ++rl) {
    const int r_abs = my_rg * RPW + rl;
    const bool r_live = !G::Q_TAIL || (row0 + r_abs < L);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[rl][i][0] = acc[rl][i][1] = acc[rl][i][2] = acc[rl][i][3] = 0.f;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int q_idx = qt * BM + wq * 16 + g8 + 8 * hh;
      if (!G::Q_TAIL || (r_live && q_idx < L)) {
        const long long at = ((long long)(z * p.H + h) * L + (row0 + r_abs)) * Lb + q_idx;
        lsev[rl][hh] = p.lse[at];
        dlt[rl][hh] = p.delta[at];
      } else {
        lsev[rl][hh] = 0.f;
        dlt[rl][hh] = 0.f;
      }
    }
  }

  auto emit_db = [&](int j, bool tail_k) {
    if constexpr (G::DB_ATOMIC && G::DB_SMEM_RED && G::ROW_SPLIT) {
      float* dbr = reinterpret_cast<float*>(smem_raw + G::OFF_DBR);
      // Group 1 writes its db partials to SMEM; Group 0 adds and emits 1 red.add!
      if (my_rg == 1) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int qr = wq * 16 + g8 + 8 * hh;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int col = 8 * nt + 2 * q4;
            *reinterpret_cast<float2*>(dbr + qr * BN + col) =
                make_float2(dbacc[nt][2 * hh], dbacc[nt][2 * hh + 1]);
          }
        }
      }
      __syncthreads();
      if (my_rg == 0) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int qr = wq * 16 + g8 + 8 * hh;
          const int q_idx = qt * BM + qr;
          if (G::Q_TAIL && q_idx >= L) continue;
          const long long row = ((long long)(z * p.H + h) * L + q_idx) * Lb + j * BN;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int col = 8 * nt + 2 * q4;
            const float2 o = *reinterpret_cast<const float2*>(dbr + qr * BN + col);
            const float v0 = dbacc[nt][2 * hh] + o.x;
            const float v1 = dbacc[nt][2 * hh + 1] + o.y;
            if (!tail_k || (j * BN + col + 1 < L)) {
              if constexpr (G::USE_RED) {
                if (ALIGNED_L || (((row + col) & 1LL) == 0LL)) {
                  red_add_v2_f32(p.db_f32 + row + col, v0, v1);
                } else {
                  if (v0 != 0.f) red_add_f32(p.db_f32 + row + col, v0);
                  if (v1 != 0.f) red_add_f32(p.db_f32 + row + col + 1, v1);
                }
              } else {
                if (v0 != 0.f) atomicAdd(p.db_f32 + row + col, v0);
                if (v1 != 0.f) atomicAdd(p.db_f32 + row + col + 1, v1);
              }
            } else if (j * BN + col < L) {
              if constexpr (G::USE_RED) {
                if (v0 != 0.f) red_add_f32(p.db_f32 + row + col, v0);
              } else {
                if (v0 != 0.f) atomicAdd(p.db_f32 + row + col, v0);
              }
            }
          }
        }
      }
      // Guard against next j overwriting dbr before group 0 reads it:
      // main loop has __syncthreads() at start of every j!
    } else if constexpr (G::DB_ATOMIC) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int q_idx = qt * BM + wq * 16 + g8 + 8 * hh;
        if (G::Q_TAIL && q_idx >= L) continue;
        const long long row = ((long long)(z * p.H + h) * L + q_idx) * Lb + j * BN;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col = 8 * nt + 2 * q4;
          const float v0 = dbacc[nt][2 * hh], v1 = dbacc[nt][2 * hh + 1];
          if (!tail_k || (j * BN + col + 1 < L)) {
            if constexpr (G::USE_RED) {
              if (ALIGNED_L || (((row + col) & 1LL) == 0LL)) {
                red_add_v2_f32(p.db_f32 + row + col, v0, v1);
              } else {
                if (v0 != 0.f) red_add_f32(p.db_f32 + row + col, v0);
                if (v1 != 0.f) red_add_f32(p.db_f32 + row + col + 1, v1);
              }
            } else {
              if (v0 != 0.f) atomicAdd(p.db_f32 + row + col, v0);
              if (v1 != 0.f) atomicAdd(p.db_f32 + row + col + 1, v1);
            }
          } else if (j * BN + col < L) {
            if constexpr (G::USE_RED) {
              if (v0 != 0.f) red_add_f32(p.db_f32 + row + col, v0);
            } else {
              if (v0 != 0.f) atomicAdd(p.db_f32 + row + col, v0);
            }
          }
        }
      }
    } else {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int q_idx = qt * BM + wq * 16 + g8 + 8 * hh;
        if (G::Q_TAIL && q_idx >= L) continue;
        const long long row = (((long long)gi * p.ZH + (z * p.H + h)) * L + q_idx) * Lb + j * BN;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col = 8 * nt + 2 * q4;
          const int abs_c = j * BN + col;
          if constexpr (ALIGNED_L) {
            if (!tail_k || abs_c + 1 < L) {
              stg32(p.dbp + row + col, pack_bf16(dbacc[nt][2 * hh], dbacc[nt][2 * hh + 1]));
            } else if (abs_c < L) {
              p.dbp[row + col] = __float2bfloat16_rn(dbacc[nt][2 * hh]);
            }
          } else {
            if (!tail_k || abs_c < L) {
              p.dbp[row + col] = __float2bfloat16_rn(dbacc[nt][2 * hh]);
            }
            if (!tail_k || abs_c + 1 < L) {
              p.dbp[row + col + 1] = __float2bfloat16_rn(dbacc[nt][2 * hh + 1]);
            }
          }
        }
      }
    }
  };

  // 1) Predicate-free main K-tile loop
  for (int j = 0; j < NJ_FULL; ++j) {
#pragma unroll
    for (int rl = 0; rl < RPW; ++rl) {
      const int s = j * RPW + rl, st = s % NKV;
      cp_async_wait<NKV - 2>();
      __syncthreads();
      dq_issue_stage<G, ALIGNED_L>(sbase, s + NKV - 1, NS, NJ_FULL, L, Lb, row0, qt, tid,
                                   k_h, v_h, b_h, p.lk.tok, p.lk.row, p.lv.tok, p.lv.row);
      const uint32_t bb = sbase + G::OFF_B + (j % G::NB) * G::B_BYTES;
      if (rl == 0) {
        if constexpr (!G::B2_SMEM) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint32_t u0 = lds32_ro(bb + swz32(wq * 16 + g8, nt) + q4 * 4);
            const uint32_t u1 = lds32_ro(bb + swz32(wq * 16 + g8 + 8, nt) + q4 * 4);
            b2_reg[nt][0] = bf16lo(u0) * kLog2E; b2_reg[nt][1] = bf16hi(u0) * kLog2E;
            b2_reg[nt][2] = bf16lo(u1) * kLog2E; b2_reg[nt][3] = bf16hi(u1) * kLog2E;
          }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
          dbacc[nt][0] = dbacc[nt][1] = dbacc[nt][2] = dbacc[nt][3] = 0.f;
      }
      const int r_abs = my_rg * RPW + rl;
      const uint32_t kbase = sbase + G::OFF_KV + st * G::KV_STRIDE + my_rg * G::KV_BYTES;
      if (!G::Q_TAIL || (row0 + r_abs < L)) {
        if constexpr (G::QDO_REG) {
          dq_step_opt<G, false>(p.scl, qa_reg[rl], da_reg[rl], kbase, bb, b2_reg, 0xffffffffu,
                                lane, wq, lsev[rl], dlt[rl], acc[rl], dbacc);
        } else {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const uint32_t sw = swz32(qrow, 2 * ks + (lane >> 4));
            ldsm_x4(qa_reg[0][ks], sbase + G::OFF_Q + r_abs * G::Q_BYTES + sw);
            ldsm_x4(da_reg[0][ks], sbase + G::OFF_DO + r_abs * G::Q_BYTES + sw);
          }
          dq_step_opt<G, false>(p.scl, qa_reg[0], da_reg[0], kbase, bb, b2_reg, 0xffffffffu,
                                lane, wq, lsev[rl], dlt[rl], acc[rl], dbacc);
        }
      }
      if (rl == RPW - 1) emit_db(j, false);
    }
  }

  // 2) Peeled final K-tail iteration
  if constexpr (G::K_TAIL) {
    if (NJ_FULL < NJ) {
      const int j = NJ_FULL;
      const uint32_t kbm = (1u << (L - j * BN)) - 1u;
#pragma unroll
      for (int rl = 0; rl < RPW; ++rl) {
        const int s = j * RPW + rl, st = s % NKV;
        cp_async_wait<NKV - 2>();
        __syncthreads();
        dq_issue_stage<G, ALIGNED_L>(sbase, s + NKV - 1, NS, NJ_FULL, L, Lb, row0, qt, tid,
                                     k_h, v_h, b_h, p.lk.tok, p.lk.row, p.lv.tok, p.lv.row);
        const uint32_t bb = sbase + G::OFF_B + (j % G::NB) * G::B_BYTES;
        if (rl == 0) {
          if constexpr (!G::B2_SMEM) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              const uint32_t u0 = lds32_ro(bb + swz32(wq * 16 + g8, nt) + q4 * 4);
              const uint32_t u1 = lds32_ro(bb + swz32(wq * 16 + g8 + 8, nt) + q4 * 4);
              b2_reg[nt][0] = bf16lo(u0) * kLog2E; b2_reg[nt][1] = bf16hi(u0) * kLog2E;
              b2_reg[nt][2] = bf16lo(u1) * kLog2E; b2_reg[nt][3] = bf16hi(u1) * kLog2E;
            }
          }
#pragma unroll
          for (int nt = 0; nt < 4; ++nt)
            dbacc[nt][0] = dbacc[nt][1] = dbacc[nt][2] = dbacc[nt][3] = 0.f;
        }
        const int r_abs = my_rg * RPW + rl;
        const uint32_t kbase = sbase + G::OFF_KV + st * G::KV_STRIDE + my_rg * G::KV_BYTES;
        if (!G::Q_TAIL || (row0 + r_abs < L)) {
          if constexpr (G::QDO_REG) {
            dq_step_opt<G, true>(p.scl, qa_reg[rl], da_reg[rl], kbase, bb, b2_reg, kbm,
                                 lane, wq, lsev[rl], dlt[rl], acc[rl], dbacc);
          } else {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
              const uint32_t sw = swz32(qrow, 2 * ks + (lane >> 4));
              ldsm_x4(qa_reg[0][ks], sbase + G::OFF_Q + r_abs * G::Q_BYTES + sw);
              ldsm_x4(da_reg[0][ks], sbase + G::OFF_DO + r_abs * G::Q_BYTES + sw);
            }
            dq_step_opt<G, true>(p.scl, qa_reg[0], da_reg[0], kbase, bb, b2_reg, kbm,
                                 lane, wq, lsev[rl], dlt[rl], acc[rl], dbacc);
          }
        }
        if (rl == RPW - 1) emit_db(j, true);
      }
    }
  }

  // Epilogue: store dQ
#pragma unroll
  for (int rl = 0; rl < RPW; ++rl) {
    const int r_abs = my_rg * RPW + rl;
    if (G::Q_TAIL && row0 + r_abs >= L) continue;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int q_idx = qt * BM + wq * 16 + g8 + 8 * hh;
      if (G::Q_TAIL && q_idx >= L) continue;
      bf* drow = p.dq + (long long)z * p.ldq.z + (long long)(row0 + r_abs) * p.ldq.row
                 + (long long)q_idx * p.ldq.tok + (long long)h * p.ldq.head;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        stg32(drow + 8 * nt + 2 * q4,
              pack_bf16(acc[rl][nt][2 * hh] * p.sm_scale, acc[rl][nt][2 * hh + 1] * p.sm_scale));
      }
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// Skinny BM=16 dQ fringe kernel (4 warps = 4 pair rows x 16 queries, 4x bias reuse,
// SMEM db pre-reduction across ALL 4 rows -> 4x fewer fringe atomics & 0% wasted warps!)
template <bool K_TAIL, bool DB_ATOMIC, bool USE_RED = true, int NKV = 2, bool ALIGNED_L = true,
          bool SMEM_RED_DB = false>
TC2_OC_CORE_DEVI void dq_fringe16_body(
    const DqCoreParams& p, unsigned char* smem_raw, uint32_t sbase,
    int q0, int gi, int h, int z, int tid, int warp, int lane) {
  constexpr int R = 4, BN = 32, WK_BYTES = 4096, ST_KV_BYTES = R * WK_BYTES, B_BYTES = 16 * BN * 2;
  constexpr int B_OFF = NKV * ST_KV_BYTES;
  constexpr int DBR_OFF = B_OFF + 2 * B_BYTES;
  const int g8 = lane >> 2, q4 = lane & 3;
  const int L = p.L, Lb = (p.L_b > 0) ? p.L_b : L, NJ_FULL = L >> 5, NJ = K_TAIL ? ((L + 31) >> 5) : NJ_FULL;
  const size_t max_elems = static_cast<size_t>(L) * static_cast<size_t>(Lb);
  const int row0 = gi * R;
  const int rem_q = L - q0;
  const int my_row = row0 + warp;
  const bool my_r_live = my_row < L;

  const bf* q_h = p.q + (long long)z * p.lq.z + (long long)h * p.lq.head;
  const bf* k_h = p.k + (long long)z * p.lk.z + (long long)h * p.lk.head;
  const bf* v_h = p.v + (long long)z * p.lv.z + (long long)h * p.lv.head;
  const bf* d_h = p.dov + (long long)z * p.ld.z + (long long)h * p.ld.head;
  const bf* b_h = p.bias + (long long)(z * p.H + h) * L * Lb;

  // Stage Q and dO of each warp's row into SMEM -> regs
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int c = lane + 32 * i, tok = c >> 2, g = c & 3;
    const bool live = my_r_live && (tok < rem_q);
    const uint32_t sw = swz32(tok, g);
    cp_async16(sbase + warp * 1024 + sw,
               live ? (q_h + (long long)my_row * p.lq.row + (long long)(q0 + tok) * p.lq.tok + g * 8) : q_h,
               live ? 16u : 0u);
    cp_async16(sbase + 4096 + warp * 1024 + sw,
               live ? (d_h + (long long)my_row * p.ld.row + (long long)(q0 + tok) * p.ld.tok + g * 8) : d_h,
               live ? 16u : 0u);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  uint32_t qa[2][4], da[2][4];
  const int qrow = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const uint32_t sw = swz32(qrow, 2 * ks + (lane >> 4));
    ldsm_x4(qa[ks], sbase + warp * 1024 + sw);
    ldsm_x4(da[ks], sbase + 4096 + warp * 1024 + sw);
  }
  __syncthreads();

  auto issue_j = [&](int j) {
    if (j < NJ) {
      const int st = j % NKV;
      const bool k_check = K_TAIL && (j == NJ_FULL);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c = lane + 32 * i;
        const int which = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
        const uint32_t dst = sbase + (st * R + warp) * WK_BYTES + which * 2048 + swz32(tok, g);
        const long long rt = which ? p.lv.row : p.lk.row;
        const long long tt = which ? p.lv.tok : p.lk.tok;
        const bf* base = which ? v_h : k_h;
        const bool live = my_r_live && (!k_check || (j * BN + tok < L));
        cp_async16(dst, live ? (base + (long long)my_row * rt + (long long)(j * BN + tok) * tt + g * 8) : base,
                   live ? 16u : 0u);
      }
      if (tid < 64) {
        const int br = tid >> 2, gg = tid & 3;
        const uint32_t bdst = sbase + B_OFF + (j & 1) * B_BYTES + swz32(br, gg);
        if constexpr (ALIGNED_L) {
          const bool live = (br < rem_q) && (!k_check || (j * BN + gg * 8 < L));
          cp_async16(bdst,
                     live ? (b_h + (long long)(q0 + br) * Lb + j * BN + gg * 8) : b_h, live ? 16u : 0u);
        } else {
          const uint4 bv = load_bias_row_unaligned_u4(b_h, max_elems, br < rem_q, q0 + br, L, j * BN, gg);
          sts128(bdst, bv);
        }
      }
    }
    cp_async_commit();
  };

#pragma unroll
  for (int j = 0; j < NKV - 1; ++j) issue_j(j);

  float acc[4][4], lsev[2], dlt[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int dq = g8 + 8 * hh;
    if (my_r_live && dq < rem_q) {
      const long long at = ((long long)(z * p.H + h) * L + my_row) * Lb + q0 + dq;
      lsev[hh] = p.lse[at];
      dlt[hh] = p.delta[at];
    } else {
      lsev[hh] = 0.f;
      dlt[hh] = 0.f;
    }
  }

  float* dbr = reinterpret_cast<float*>(smem_raw + DBR_OFF);  // [4 warps, 16, 32] -> 8 KiB
  auto run_j = [&](int j, bool tail_k) {
    cp_async_wait<NKV - 2>();
    __syncthreads();
    issue_j(j + NKV - 1);
    const int st = j % NKV;
    const uint32_t kbase = sbase + (st * R + warp) * WK_BYTES;
    const uint32_t vbase = kbase + 2048;
    const uint32_t bb = sbase + B_OFF + (j & 1) * B_BYTES;
    float dbacc[4][4] = {};
    if (my_r_live) {
      float sacc[4][4], dpacc[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
        dpacc[nt][0] = dpacc[nt][1] = dpacc[nt][2] = dpacc[nt][3] = 0.f;
      }
      score_and_dp_16x32(sacc, dpacc, qa, da, kbase, vbase, lane);
      const uint32_t kbm = tail_k ? ((1u << (L - j * BN)) - 1u) : 0xffffffffu;
      const uint32_t sh = kbm >> (2 * q4);
      uint32_t pa[2][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t u0 = lds32_ro(bb + swz32(g8, nt) + q4 * 4);
        const uint32_t u1 = lds32_ro(bb + swz32(g8 + 8, nt) + q4 * 4);
        const float bu[4] = {bf16lo(u0) * kLog2E, bf16hi(u0) * kLog2E,
                             bf16lo(u1) * kLog2E, bf16hi(u1) * kLog2E};
        float dsv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const bool live = !tail_k || (((sh >> (8 * nt + (e & 1))) & 1u) != 0);
          float pv = live ? ex2f2(fmaf(sacc[nt][e], p.scl, bu[e]) - lsev[e >> 1]) : 0.f;
          dsv[e] = live ? (pv * (dpacc[nt][e] - dlt[e >> 1])) : 0.f;
          dbacc[nt][e] = dsv[e];
        }
        pa[nt >> 1][(nt & 1) * 2] = pack_bf16(dsv[0], dsv[1]);
        pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(dsv[2], dsv[3]);
      }
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t kb[4];
          ldsm_x4_t(kb, kbase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
          mma16816(acc[2 * np], pa[c], kb[0], kb[1]);
          mma16816(acc[2 * np + 1], pa[c], kb[2], kb[3]);
        }
    }
    if constexpr (DB_ATOMIC && USE_RED && !SMEM_RED_DB) {
      // Direct per-warp L2 red.add.v2.f32: eliminates dbr SMEM round-trip & 2nd __syncthreads() per j!
      if (my_r_live) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int qr = g8 + 8 * hh;
          if (qr >= rem_q) continue;
          const int q_idx = q0 + qr;
          const long long row = ((long long)(z * p.H + h) * L + q_idx) * Lb + j * BN;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int col = 8 * nt + 2 * q4;
            const float s0 = dbacc[nt][2 * hh], s1 = dbacc[nt][2 * hh + 1];
            if (!tail_k || (j * BN + col + 1 < L)) {
              if (ALIGNED_L || (((row + col) & 1LL) == 0LL)) {
                red_add_v2_f32(p.db_f32 + row + col, s0, s1);
              } else {
                if (s0 != 0.f) red_add_f32(p.db_f32 + row + col, s0);
                if (s1 != 0.f) red_add_f32(p.db_f32 + row + col + 1, s1);
              }
            } else if (j * BN + col < L) {
              if (s0 != 0.f) red_add_f32(p.db_f32 + row + col, s0);
            }
          }
        }
      }
    } else {
      // Pre-reduce db across all 4 rows in SMEM (4x fewer atomics / dbp partials!)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int qr = g8 + 8 * hh;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col = 8 * nt + 2 * q4;
          *reinterpret_cast<float2*>(dbr + (warp * 512 + qr * BN + col)) =
              make_float2(dbacc[nt][2 * hh], dbacc[nt][2 * hh + 1]);
        }
      }
      __syncthreads();
      if (warp == 0) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int qr = g8 + 8 * hh;
          if (qr >= rem_q) continue;
          const int q_idx = q0 + qr;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int col = 8 * nt + 2 * q4;
            float s0 = 0.f, s1 = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              const float2 f = *reinterpret_cast<const float2*>(dbr + (w * 512 + qr * BN + col));
              s0 += f.x; s1 += f.y;
            }
            if constexpr (DB_ATOMIC) {
              const long long row = ((long long)(z * p.H + h) * L + q_idx) * Lb + j * BN;
              if (!tail_k || (j * BN + col + 1 < L)) {
                if constexpr (USE_RED) {
                  if (ALIGNED_L || (((row + col) & 1LL) == 0LL)) {
                    red_add_v2_f32(p.db_f32 + row + col, s0, s1);
                  } else {
                    if (s0 != 0.f) red_add_f32(p.db_f32 + row + col, s0);
                    if (s1 != 0.f) red_add_f32(p.db_f32 + row + col + 1, s1);
                  }
                } else {
                  if (s0 != 0.f) atomicAdd(p.db_f32 + row + col, s0);
                  if (s1 != 0.f) atomicAdd(p.db_f32 + row + col + 1, s1);
                }
              } else if (j * BN + col < L) {
                if constexpr (USE_RED) {
                  if (s0 != 0.f) red_add_f32(p.db_f32 + row + col, s0);
                } else {
                  if (s0 != 0.f) atomicAdd(p.db_f32 + row + col, s0);
                }
              }
            } else {
              const long long row = (((long long)gi * p.ZH + (z * p.H + h)) * L + q_idx) * Lb + j * BN;
              const int abs_c = j * BN + col;
              if constexpr (ALIGNED_L) {
                if (!tail_k || abs_c + 1 < L) {
                  stg32(p.dbp + row + col, pack_bf16(s0, s1));
                } else if (abs_c < L) {
                  p.dbp[row + col] = __float2bfloat16_rn(s0);
                }
              } else {
                if (!tail_k || abs_c < L) {
                  p.dbp[row + col] = __float2bfloat16_rn(s0);
                }
                if (!tail_k || abs_c + 1 < L) {
                  p.dbp[row + col + 1] = __float2bfloat16_rn(s1);
                }
              }
            }
          }
        }
      }
    }
  };

  for (int j = 0; j < NJ_FULL; ++j) run_j(j, false);
  if constexpr (K_TAIL) {
    if (NJ_FULL < NJ) run_j(NJ_FULL, true);
  }

  if (!my_r_live) return;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int dq = g8 + 8 * hh;
    if (dq >= rem_q) continue;
    bf* drow = p.dq + (long long)z * p.ldq.z + (long long)my_row * p.ldq.row
               + (long long)(q0 + dq) * p.ldq.tok + (long long)h * p.ldq.head;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      stg32(drow + 8 * nt + 2 * q4, pack_bf16(acc[nt][2 * hh] * p.sm_scale, acc[nt][2 * hh + 1] * p.sm_scale));
  }
}

template <bool K_TAIL, bool DB_ATOMIC, bool USE_RED = true, int NKV = 2, bool ALIGNED_L = true>
__global__ void __launch_bounds__(128, 2)
tc2_ta_oc_core_dq_fringe16_kernel(const DqCoreParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  tc2::trunk::l2_pdl::pdl_wait();
  dq_fringe16_body<K_TAIL, DB_ATOMIC, USE_RED, NKV, ALIGNED_L>(
      p, smem_raw, sbase, p.qt_off, blockIdx.y, blockIdx.z % p.H, blockIdx.z / p.H, tid, warp, lane);
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// Concurrent Heterogeneous dQ (for 0 < L % 64 <= 16, e.g., L=195, 200, 208):
//   grid = (H, ng, nfull + 1):
//     - blockIdx.z in [0, nfull): exact BM=64, R=4 main tile (588 CTAs @ 195, 600 @ 200, 624 @ 208).
//     - blockIdx.z == nfull: R=16 fringe tile (52 CTAs -> 640/652/676 <= 680 = EXACT 2.0 WAVES!).
//   Zero cross-branch live regs, zero 2nd launch, 100% CUDA-Graph safe, 0 B spills!
template <bool ALIGNED_L = true, bool FRINGE_SMEM_RED_DB = false>
__global__ void __launch_bounds__(128, 2)
tc2_ta_oc_core_dq_het_kernel(const DqCoreParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int L = p.L, nfull = L >> 6;
  const int h = blockIdx.x % p.H, z = blockIdx.x / p.H;
  const int gi = blockIdx.y;
  // Launch fringe FIRST (blockIdx.z == 0) so it overlaps main Wave 1+2 with zero tail!
  const int qt = (int)nfull - (int)blockIdx.z;
  tc2::trunk::l2_pdl::pdl_wait();

  if (qt == nfull) {
    const int nfringe = (L + 15) >> 4;
    if (gi >= nfringe) return;
    const int q0 = nfull * 64;
#pragma unroll 1
    for (int rp = 0; rp < 4; ++rp) {
      const int gi_r = gi * 4 + rp;
      if (gi_r * 4 >= L) break;
      dq_fringe16_body<true, true, true, 2, ALIGNED_L, FRINGE_SMEM_RED_DB>(
          p, smem_raw, sbase, q0, gi_r, h, z, tid, warp, lane);
      if (rp < 3) { cp_async_wait<0>(); __syncthreads(); }
    }
    if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
    return;
  }

  using G = DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, true, 1>;
  constexpr int BM = G::BM, R = G::R, RPW = G::R_PER_W, NKV = G::NKV, BN = 32;
  const int g8 = lane >> 2, q4 = lane & 3;
  const int Lb = (p.L_b > 0) ? p.L_b : L;
  const int NJ_FULL = L >> 5, NJ = (L + BN - 1) >> 5;
  const int NS = RPW * NJ;
  const int row0 = gi * R;

  const bf* q_h = p.q + (long long)z * p.lq.z + (long long)h * p.lq.head;
  const bf* k_h = p.k + (long long)z * p.lk.z + (long long)h * p.lk.head;
  const bf* v_h = p.v + (long long)z * p.lv.z + (long long)h * p.lv.head;
  const bf* d_h = p.dov + (long long)z * p.ld.z + (long long)h * p.ld.head;
  const bf* b_h = p.bias + (long long)(z * p.H + h) * L * Lb;

#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool r_live = (row0 + r < L);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = tid + 128 * i, tok = c >> 2, g = c & 3;
      const long long tq = (long long)(qt * BM + tok);
      const uint32_t sw = swz32(tok, g);
      const bf* qs = q_h + (long long)(row0 + r) * p.lq.row + tq * p.lq.tok + g * 8;
      const bf* ds = d_h + (long long)(row0 + r) * p.ld.row + tq * p.ld.tok + g * 8;
      cp_async16(sbase + G::OFF_Q + r * G::Q_BYTES + sw, r_live ? qs : q_h, r_live ? 16u : 0u);
      cp_async16(sbase + G::OFF_DO + r * G::Q_BYTES + sw, r_live ? ds : d_h, r_live ? 16u : 0u);
    }
  }
  cp_async_commit();
  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  uint32_t qa_reg[1][2][4], da_reg[1][2][4];
#pragma unroll
  for (int s = 0; s < NKV - 1; ++s) {
    dq_issue_stage<G, ALIGNED_L>(sbase, s, NS, NJ_FULL, L, Lb, row0, qt, tid,
                                 k_h, v_h, b_h, p.lk.tok, p.lk.row, p.lv.tok, p.lv.row);
  }
  float acc[RPW][4][4], lsev[RPW][2], dlt[RPW][2], b2_reg[4][4], dbacc[4][4];
#pragma unroll
  for (int rl = 0; rl < RPW; ++rl) {
    const bool r_live = (row0 + rl < L);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[rl][i][0] = acc[rl][i][1] = acc[rl][i][2] = acc[rl][i][3] = 0.f;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int q_idx = qt * BM + warp * 16 + g8 + 8 * hh;
      if (r_live) {
        const long long at = ((long long)(z * p.H + h) * L + (row0 + rl)) * Lb + q_idx;
        lsev[rl][hh] = p.lse[at];
        dlt[rl][hh] = p.delta[at];
      } else {
        lsev[rl][hh] = 0.f; dlt[rl][hh] = 0.f;
      }
    }
  }
  auto emit_db_h = [&](int j, bool tail_k) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int q_idx = qt * BM + warp * 16 + g8 + 8 * hh;
      const long long row = ((long long)(z * p.H + h) * L + q_idx) * Lb + j * BN;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col = 8 * nt + 2 * q4;
        const float v0 = dbacc[nt][2 * hh], v1 = dbacc[nt][2 * hh + 1];
        if (!tail_k || (j * BN + col + 1 < L)) {
          if (ALIGNED_L || (((row + col) & 1LL) == 0LL)) red_add_v2_f32(p.db_f32 + row + col, v0, v1);
          else {
            if (v0 != 0.f) red_add_f32(p.db_f32 + row + col, v0);
            if (v1 != 0.f) red_add_f32(p.db_f32 + row + col + 1, v1);
          }
        } else if (j * BN + col < L) {
          if (v0 != 0.f) red_add_f32(p.db_f32 + row + col, v0);
        }
      }
    }
  };
  for (int j = 0; j < NJ_FULL; ++j) {
#pragma unroll
    for (int rl = 0; rl < RPW; ++rl) {
      const int s = j * RPW + rl, st = s % NKV;
      cp_async_wait<NKV - 2>();
      __syncthreads();
      dq_issue_stage<G, ALIGNED_L>(sbase, s + NKV - 1, NS, NJ_FULL, L, Lb, row0, qt, tid,
                                   k_h, v_h, b_h, p.lk.tok, p.lk.row, p.lv.tok, p.lv.row);
      const uint32_t bb = sbase + G::OFF_B + (j % G::NB) * G::B_BYTES;
      if (rl == 0) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint32_t u0 = lds32_ro(bb + swz32(warp * 16 + g8, nt) + q4 * 4);
          const uint32_t u1 = lds32_ro(bb + swz32(warp * 16 + g8 + 8, nt) + q4 * 4);
          b2_reg[nt][0] = bf16lo(u0) * kLog2E; b2_reg[nt][1] = bf16hi(u0) * kLog2E;
          b2_reg[nt][2] = bf16lo(u1) * kLog2E; b2_reg[nt][3] = bf16hi(u1) * kLog2E;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) dbacc[nt][0] = dbacc[nt][1] = dbacc[nt][2] = dbacc[nt][3] = 0.f;
      }
      if (row0 + rl < L) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const uint32_t sw = swz32(qrow, 2 * ks + (lane >> 4));
          ldsm_x4(qa_reg[0][ks], sbase + G::OFF_Q + rl * G::Q_BYTES + sw);
          ldsm_x4(da_reg[0][ks], sbase + G::OFF_DO + rl * G::Q_BYTES + sw);
        }
        dq_step_opt<G, false>(p.scl, qa_reg[0], da_reg[0],
                              sbase + G::OFF_KV + st * G::KV_STRIDE, bb, b2_reg, 0xffffffffu,
                              lane, warp, lsev[rl], dlt[rl], acc[rl], dbacc);
      }
      if (rl == RPW - 1) emit_db_h(j, false);
    }
  }
  if (NJ_FULL < NJ) {
    const int j = NJ_FULL;
    const uint32_t kbm = (1u << (L - j * BN)) - 1u;
#pragma unroll
    for (int rl = 0; rl < RPW; ++rl) {
      const int s = j * RPW + rl, st = s % NKV;
      cp_async_wait<NKV - 2>();
      __syncthreads();
      dq_issue_stage<G, ALIGNED_L>(sbase, s + NKV - 1, NS, NJ_FULL, L, Lb, row0, qt, tid,
                                   k_h, v_h, b_h, p.lk.tok, p.lk.row, p.lv.tok, p.lv.row);
      const uint32_t bb = sbase + G::OFF_B + (j % G::NB) * G::B_BYTES;
      if (rl == 0) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint32_t u0 = lds32_ro(bb + swz32(warp * 16 + g8, nt) + q4 * 4);
          const uint32_t u1 = lds32_ro(bb + swz32(warp * 16 + g8 + 8, nt) + q4 * 4);
          b2_reg[nt][0] = bf16lo(u0) * kLog2E; b2_reg[nt][1] = bf16hi(u0) * kLog2E;
          b2_reg[nt][2] = bf16lo(u1) * kLog2E; b2_reg[nt][3] = bf16hi(u1) * kLog2E;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) dbacc[nt][0] = dbacc[nt][1] = dbacc[nt][2] = dbacc[nt][3] = 0.f;
      }
      if (row0 + rl < L) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const uint32_t sw = swz32(qrow, 2 * ks + (lane >> 4));
          ldsm_x4(qa_reg[0][ks], sbase + G::OFF_Q + rl * G::Q_BYTES + sw);
          ldsm_x4(da_reg[0][ks], sbase + G::OFF_DO + rl * G::Q_BYTES + sw);
        }
        dq_step_opt<G, true>(p.scl, qa_reg[0], da_reg[0],
                             sbase + G::OFF_KV + st * G::KV_STRIDE, bb, b2_reg, kbm,
                             lane, warp, lsev[rl], dlt[rl], acc[rl], dbacc);
      }
      if (rl == RPW - 1) emit_db_h(j, true);
    }
  }
#pragma unroll
  for (int rl = 0; rl < RPW; ++rl) {
    if (row0 + rl >= L) continue;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int q_idx = qt * BM + warp * 16 + g8 + 8 * hh;
      bf* drow = p.dq + (long long)z * p.ldq.z + (long long)(row0 + rl) * p.ldq.row
                 + (long long)q_idx * p.ldq.tok + (long long)h * p.ldq.head;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        stg32(drow + 8 * nt + 2 * q4, pack_bf16(acc[rl][nt][2 * hh] * p.sm_scale, acc[rl][nt][2 * hh + 1] * p.sm_scale));
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Backward dK/dV Core: tc2_ta_oc_core_dkv_kernel
//   Slashes 163 regs -> <= 128 regs (0 spills, 2x occupancy: 33.3%!):
//     - Compact constant-bank addressing (no bloated QdGenLoader!).
//     - ALIAS_KV: load K,V into regs via temp SMEM, then reuse 100% of SMEM for
//       Q/dO/rowt/bias_t async ring!
//         * BM=64, NST=3, NW=4: 3 * 8,448 = 25,344 B -> 4 CTAs/SM (33.3% occ!) in 99 KiB!
//         * BM=64, NST=2, NW=4: 2 * 8,448 = 16,896 B -> up to 6 CTAs/SM (50% occ!) in 99 KiB!
//         * BM=128, NST=2, NW=8: 2 * 12,544 = 25,088 B -> 2-4 CTAs/SM (2x Q/dO reuse!)
//         * BM=128, NST=3, NW=8: 3 * 12,544 = 37,632 B -> 2 CTAs/SM (33.3% occ, 3 stages!)
//     - KF_SMEM (when !ALIAS_KV): reload K,V from SMEM (-16 regs!).
//     - Peeled Q_TAIL iteration (s = NJ_FULL) outside predicate-free main loop.
// -----------------------------------------------------------------------------
template <int BM_, int NST_, int MINB_, bool ALIAS_KV_, bool KF_SMEM_,
          bool P_BF16_, bool Q_TAIL_, bool K_TAIL_, int SWIZZLE_ = 0>
struct DkvOptCfg {
  static constexpr int BM = BM_, NST = NST_, MINB = MINB_, BN = 32, HD = 32;
  static constexpr int NTHR = 2 * BM_;  // 128 (BM=64) or 256 (BM=128)
  static constexpr bool ALIAS_KV = ALIAS_KV_, KF_SMEM = KF_SMEM_, P_BF16 = P_BF16_;
  static constexpr bool Q_TAIL = Q_TAIL_, K_TAIL = K_TAIL_;
  static constexpr int SWIZZLE = SWIZZLE_;
  static_assert(!(ALIAS_KV && KF_SMEM), "Cannot alias K/V SMEM while keeping K/V in SMEM");
  static constexpr int KV_BYTES = BM * HD * 2;
  static constexpr int QD_BYTES = BN * HD * 2;      // 2,048 B
  static constexpr int ROWT_BYTES = 2 * BN * 4;     // 256 B
  static constexpr int BT_BYTES = BM * BN * 2;      // 4,096 B (BM=64) or 8,192 B (BM=128)
  static constexpr int STAGE = 2 * QD_BYTES + ROWT_BYTES + BT_BYTES;
  static constexpr int OFF_K = 0, OFF_V = KV_BYTES;
  static constexpr int OFF_STAGE = ALIAS_KV ? 0 : (2 * KV_BYTES);
  static constexpr int LOOP_SMEM = OFF_STAGE + NST * STAGE;
  static constexpr int SMEM = ALIAS_KV ? (LOOP_SMEM > 2 * KV_BYTES ? LOOP_SMEM : 2 * KV_BYTES) : LOOP_SMEM;
  static_assert(SMEM * MINB <= kMaxDynSmem99K, "DkvOptCfg exceeds 99 KiB SMEM");
};

template <class G, bool ALIGNED_L = true>
TC2_OC_CORE_DEVI void dkv_issue_stage(
    uint32_t sbase, int s, int NJ, int NJ_FULL, int L, int Lb, int row, int kt, int tid,
    const bf* q_h, const bf* d_h, const bf* bt_p, const float* lse_p, const float* dlt_p,
    long long q_tok, long long d_tok) {
  if (s < NJ) {
    constexpr int HALF = G::NTHR >> 1;
    constexpr int QG = 32 * 4;  // 128 granules
    constexpr int QN = (QG + HALF - 1) / HALF;
    constexpr int BG = G::BM * 4;
    constexpr int BI = (BG + G::NTHR - 1) / G::NTHR;
    const uint32_t st = sbase + G::OFF_STAGE + (s % G::NST) * G::STAGE;
    const bool q_check = G::Q_TAIL && (s >= NJ_FULL);
    const bool is_q = tid < HALF;
    const int lt = is_q ? tid : (tid - HALF);
    const bf* qd_base = is_q ? q_h : d_h;
    const long long qd_tok = is_q ? q_tok : d_tok;
#pragma unroll
    for (int i = 0; i < QN; ++i) {
      const int c = lt + HALF * i;
      if (c < QG) {
        const int tok = c >> 2, g = c & 3;
        const uint32_t dst = st + (is_q ? 0 : G::QD_BYTES) + swz32(tok, g);
        const bf* src = qd_base + (long long)(s * 32 + tok) * qd_tok + g * 8;
        if constexpr (!G::Q_TAIL) {
          cp_async16_nb(dst, src);
        } else {
          const bool live = !q_check || (s * 32 + tok < L);
          cp_async16(dst, live ? src : qd_base, live ? 16u : 0u);
        }
      }
    }
    if constexpr (ALIGNED_L) {
      if (tid < 16) {
        const int which = tid >> 3, cc = tid & 7;
        const float* rbase = which ? dlt_p : lse_p;
        const float* src = rbase + s * 32 + cc * 4;
        const uint32_t dst = st + 2 * G::QD_BYTES + which * 128 + cc * 16;
        if constexpr (!G::Q_TAIL) {
          cp_async16_nb(dst, src);
        } else {
          const bool live = !q_check || (s * 32 + cc * 4 < L);
          cp_async16(dst, live ? src : rbase, live ? 16u : 0u);
        }
      }
    } else {
      if (tid < 32) {
        const int q_idx = s * 32 + tid;
        const bool live = !q_check || (q_idx < L);
        const float lv = live ? __ldg(lse_p + q_idx) : 0.f;
        const float dv = live ? __ldg(dlt_p + q_idx) : 0.f;
        sts32(st + 2 * G::QD_BYTES + (uint32_t)tid * 4u, __float_as_uint(lv));
        sts32(st + 2 * G::QD_BYTES + 128u + (uint32_t)tid * 4u, __float_as_uint(dv));
      }
    }
    const size_t max_elems = static_cast<size_t>(L) * static_cast<size_t>(L);
#pragma unroll
    for (int i = 0; i < BI; ++i) {
      const int cb = tid + G::NTHR * i;
      if (cb < BG) {
        const int krow = cb >> 2, gg = cb & 3;
        const uint32_t dst = st + 2 * G::QD_BYTES + G::ROWT_BYTES + swz32(krow, gg);
        if constexpr (ALIGNED_L) {
          const bf* src = bt_p + (long long)(kt * G::BM + krow) * Lb + s * 32 + gg * 8;
          if constexpr (!G::Q_TAIL && !G::K_TAIL) {
            cp_async16_nb(dst, src);
          } else {
            const bool k_live = !(G::Q_TAIL || G::K_TAIL) || (kt * G::BM + krow < L);
            const bool q_live = !q_check || (s * 32 + gg * 8 < L);
            const bool live = k_live && q_live;
            cp_async16(dst, live ? src : bt_p, live ? 16u : 0u);
          }
        } else {
          const bool k_live = !(G::Q_TAIL || G::K_TAIL) || (kt * G::BM + krow < L);
          const uint4 bv = load_bias_row_unaligned_u4(bt_p, max_elems, k_live, kt * G::BM + krow, L, s * 32, gg);
          sts128(dst, bv);
        }
      }
    }
  }
  cp_async_commit();
}

template <class G, bool TAIL_Q>
TC2_OC_CORE_DEVI void dkv_step_opt(
    const DkvCoreParams& p, const uint8_t* smem_raw, uint32_t sbase, uint32_t st,
    int s, int warp, int lane, int g8, int q4,
    const uint32_t (*kf_reg)[4], const uint32_t (*vf_reg)[4],
    float (&dkacc)[4][4], float (&dvacc)[4][4]) {
  const uint32_t qbase = st, dobase = st + G::QD_BYTES;
  const uint32_t rowt = st + 2 * G::QD_BYTES;
  const uint32_t btile = rowt + G::ROWT_BYTES;
  const int krow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);

  uint32_t kf_loc[2][4], vf_loc[2][4];
  const uint32_t (*kf_ptr)[4] = kf_reg;
  const uint32_t (*vf_ptr)[4] = vf_reg;
  if constexpr (G::KF_SMEM) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      ldsm_x4(kf_loc[ks], sbase + G::OFF_K + swz32(krow, 2 * ks + (lane >> 4)));
      ldsm_x4(vf_loc[ks], sbase + G::OFF_V + swz32(krow, 2 * ks + (lane >> 4)));
    }
    kf_ptr = kf_loc;
    vf_ptr = vf_loc;
  }
  const uint32_t (*kf)[4] = kf_ptr;
  const uint32_t (*vf)[4] = vf_ptr;

  uint32_t pa[2][4];
  if constexpr (G::P_BF16) {
    // Low-register path: compute S^T -> P^T -> dV, then dP^T -> dS^T -> dK!
    // Never holds sacc[16] and dpacc[16] live simultaneously (-16 regs!).
    float sacc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t qb[4];
        ldsm_x4(qb, qbase + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(sacc[2 * pp], kf[ks], qb[0], qb[1]);
        mma16816(sacc[2 * pp + 1], kf[ks], qb[2], qb[3]);
      }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 lq = lds_f2_ro(rowt + (8 * nt + 2 * q4) * 4);
      const int qcol0 = s * 32 + 8 * nt + 2 * q4;
      const bool live0 = !TAIL_Q || (qcol0 < p.L);
      const bool live1 = !TAIL_Q || (qcol0 + 1 < p.L);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint32_t u = lds32_ro(btile + swz32(warp * 16 + g8 + 8 * hh, nt) + q4 * 4);
        const float p0 = live0 ? ex2f2(fmaf(sacc[nt][2 * hh], p.scl, bf16lo(u) * kLog2E) - lq.x) : 0.f;
        const float p1 = live1 ? ex2f2(fmaf(sacc[nt][2 * hh + 1], p.scl, bf16hi(u) * kLog2E) - lq.y) : 0.f;
        pa[nt >> 1][(nt & 1) * 2 + hh] = pack_bf16(p0, p1);
      }
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t ob[4];
        ldsm_x4_t(ob, dobase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(dvacc[2 * np], pa[c], ob[0], ob[1]);
        mma16816(dvacc[2 * np + 1], pa[c], ob[2], ob[3]);
      }
    float dpacc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) dpacc[nt][0] = dpacc[nt][1] = dpacc[nt][2] = dpacc[nt][3] = 0.f;
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t ob[4];
        ldsm_x4(ob, dobase + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(dpacc[2 * pp], vf[ks], ob[0], ob[1]);
        mma16816(dpacc[2 * pp + 1], vf[ks], ob[2], ob[3]);
      }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 dq2 = lds_f2_ro(rowt + 128 + (8 * nt + 2 * q4) * 4);
      const int qcol0 = s * 32 + 8 * nt + 2 * q4;
      const bool live0 = !TAIL_Q || (qcol0 < p.L);
      const bool live1 = !TAIL_Q || (qcol0 + 1 < p.L);
      const uint32_t p01 = pa[nt >> 1][(nt & 1) * 2];
      const uint32_t p23 = pa[nt >> 1][(nt & 1) * 2 + 1];
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(live0 ? (bf16lo(p01) * (dpacc[nt][0] - dq2.x)) : 0.f,
                                            live1 ? (bf16hi(p01) * (dpacc[nt][1] - dq2.y)) : 0.f);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(live0 ? (bf16lo(p23) * (dpacc[nt][2] - dq2.x)) : 0.f,
                                                live1 ? (bf16hi(p23) * (dpacc[nt][3] - dq2.y)) : 0.f);
    }
  } else {
    float sacc[4][4], dpacc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
      dpacc[nt][0] = dpacc[nt][1] = dpacc[nt][2] = dpacc[nt][3] = 0.f;
    }
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t qb[4];
        ldsm_x4(qb, qbase + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(sacc[2 * pp], kf[ks], qb[0], qb[1]);
        mma16816(sacc[2 * pp + 1], kf[ks], qb[2], qb[3]);
      }
#pragma unroll
    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t ob[4];
        ldsm_x4(ob, dobase + swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(dpacc[2 * pp], vf[ks], ob[0], ob[1]);
        mma16816(dpacc[2 * pp + 1], vf[ks], ob[2], ob[3]);
      }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 lq = lds_f2_ro(rowt + (8 * nt + 2 * q4) * 4);
      const int qcol0 = s * 32 + 8 * nt + 2 * q4;
      const bool live0 = !TAIL_Q || (qcol0 < p.L);
      const bool live1 = !TAIL_Q || (qcol0 + 1 < p.L);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint32_t u = lds32_ro(btile + swz32(warp * 16 + g8 + 8 * hh, nt) + q4 * 4);
        sacc[nt][2 * hh] = live0 ? ex2f2(fmaf(sacc[nt][2 * hh], p.scl, bf16lo(u) * kLog2E) - lq.x) : 0.f;
        sacc[nt][2 * hh + 1] = live1 ? ex2f2(fmaf(sacc[nt][2 * hh + 1], p.scl, bf16hi(u) * kLog2E) - lq.y) : 0.f;
      }
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(sacc[nt][0], sacc[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sacc[nt][2], sacc[nt][3]);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t ob[4];
        ldsm_x4_t(ob, dobase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(dvacc[2 * np], pa[c], ob[0], ob[1]);
        mma16816(dvacc[2 * np + 1], pa[c], ob[2], ob[3]);
      }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 dq2 = lds_f2_ro(rowt + 128 + (8 * nt + 2 * q4) * 4);
      const int qcol0 = s * 32 + 8 * nt + 2 * q4;
      const bool live0 = !TAIL_Q || (qcol0 < p.L);
      const bool live1 = !TAIL_Q || (qcol0 + 1 < p.L);
      sacc[nt][0] = live0 ? (sacc[nt][0] * (dpacc[nt][0] - dq2.x)) : 0.f;
      sacc[nt][1] = live1 ? (sacc[nt][1] * (dpacc[nt][1] - dq2.y)) : 0.f;
      sacc[nt][2] = live0 ? (sacc[nt][2] * (dpacc[nt][2] - dq2.x)) : 0.f;
      sacc[nt][3] = live1 ? (sacc[nt][3] * (dpacc[nt][3] - dq2.y)) : 0.f;
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(sacc[nt][0], sacc[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sacc[nt][2], sacc[nt][3]);
    }
  }
  // dK += dS^T @ Q
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t qb[4];
      ldsm_x4_t(qb, qbase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
      mma16816(dkacc[2 * np], pa[c], qb[0], qb[1]);
      mma16816(dkacc[2 * np + 1], pa[c], qb[2], qb[3]);
    }
}

template <class G, bool ALIGNED_L = true>
__global__ void __launch_bounds__(G::NTHR, G::MINB)
tc2_ta_oc_core_dkv_kernel(const DkvCoreParams p) {
  constexpr int BM = G::BM, NST = G::NST, BN = 32, NTHR = G::NTHR;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g8 = lane >> 2, q4 = lane & 3;
  const int L = p.L, Lb = (p.L_b > 0) ? p.L_b : L, NJ_FULL = L >> 5;
  const int NJ = G::Q_TAIL ? ((L + BN - 1) >> 5) : NJ_FULL;

  int kt, row, h, z;
  if constexpr (G::SWIZZLE == 1) {
    h = blockIdx.x % p.H; z = blockIdx.x / p.H;
    kt = p.kt_off + blockIdx.y; row = blockIdx.z;
  } else if constexpr (G::SWIZZLE == 2) {
    row = blockIdx.x; kt = p.kt_off + blockIdx.y;
    h = blockIdx.z % p.H; z = blockIdx.z / p.H;
  } else {
    kt = p.kt_off + blockIdx.x; row = blockIdx.y;
    h = blockIdx.z % p.H; z = blockIdx.z / p.H;
  }
  const long long plane = (long long)(z * p.H + h) * L;
  const bf* q_h = p.q + (long long)z * p.lq.z + (long long)row * p.lq.row + (long long)h * p.lq.head;
  const bf* d_h = p.dov + (long long)z * p.ld.z + (long long)row * p.ld.row + (long long)h * p.ld.head;
  const bf* k_h = p.k + (long long)z * p.lk.z + (long long)row * p.lk.row + (long long)h * p.lk.head;
  const bf* v_h = p.v + (long long)z * p.lv.z + (long long)row * p.lv.row + (long long)h * p.lv.head;
  const bf* bt_p = p.bias_t + plane * Lb;
  const float* lse_p = p.lse + (plane + row) * Lb;
  const float* dlt_p = p.delta + (plane + row) * Lb;
  tc2::trunk::l2_pdl::pdl_wait();

  // Load K and V into SMEM
#pragma unroll
  for (int i = 0; i < (BM * 4 + NTHR - 1) / NTHR; ++i) {
    const int c = tid + NTHR * i;
    if (c < BM * 4) {
      const int tok = c >> 2, g = c & 3;
      const long long tk = (long long)(kt * BM + tok);
      const uint32_t sw = swz32(tok, g);
      if constexpr (!(G::Q_TAIL || G::K_TAIL)) {
        cp_async16_nb(sbase + G::OFF_K + sw, k_h + tk * p.lk.tok + g * 8);
        cp_async16_nb(sbase + G::OFF_V + sw, v_h + tk * p.lv.tok + g * 8);
      } else {
        const bool live = tk < L;
        cp_async16(sbase + G::OFF_K + sw, live ? (k_h + tk * p.lk.tok + g * 8) : k_h, live ? 16u : 0u);
        cp_async16(sbase + G::OFF_V + sw, live ? (v_h + tk * p.lv.tok + g * 8) : v_h, live ? 16u : 0u);
      }
    }
  }
  cp_async_commit();

  uint32_t kf_reg[G::KF_SMEM ? 1 : 2][4];
  uint32_t vf_reg[G::KF_SMEM ? 1 : 2][4];
  if constexpr (G::ALIAS_KV) {
    cp_async_wait<0>();
    __syncthreads();
    const int krow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      ldsm_x4(kf_reg[ks], sbase + G::OFF_K + swz32(krow, 2 * ks + (lane >> 4)));
      ldsm_x4(vf_reg[ks], sbase + G::OFF_V + swz32(krow, 2 * ks + (lane >> 4)));
    }
    __syncthreads();  // Free 100% of K/V SMEM for Q/dO/rowt/bias_t async ring!
  }

#pragma unroll
  for (int s = 0; s < NST - 1; ++s) {
    dkv_issue_stage<G, ALIGNED_L>(sbase, s, NJ, NJ_FULL, L, Lb, row, kt, tid,
                                  q_h, d_h, bt_p, lse_p, dlt_p, p.lq.tok, p.ld.tok);
  }

  if constexpr (!G::ALIAS_KV) {
    cp_async_wait<NST - 2>();
    __syncthreads();
    if constexpr (!G::KF_SMEM) {
      const int krow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        ldsm_x4(kf_reg[ks], sbase + G::OFF_K + swz32(krow, 2 * ks + (lane >> 4)));
        ldsm_x4(vf_reg[ks], sbase + G::OFF_V + swz32(krow, 2 * ks + (lane >> 4)));
      }
    }
  }

  float dkacc[4][4], dvacc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dkacc[i][0] = dkacc[i][1] = dkacc[i][2] = dkacc[i][3] = 0.f;
    dvacc[i][0] = dvacc[i][1] = dvacc[i][2] = dvacc[i][3] = 0.f;
  }

  // 1) Predicate-free main query-tile loop
  for (int s = 0; s < NJ_FULL; ++s) {
    cp_async_wait<NST - 2>();
    __syncthreads();
    dkv_issue_stage<G, ALIGNED_L>(sbase, s + NST - 1, NJ, NJ_FULL, L, Lb, row, kt, tid,
                                  q_h, d_h, bt_p, lse_p, dlt_p, p.lq.tok, p.ld.tok);
    const uint32_t st = sbase + G::OFF_STAGE + (s % NST) * G::STAGE;
    dkv_step_opt<G, false>(p, smem_raw, sbase, st, s, warp, lane, g8, q4, kf_reg, vf_reg, dkacc, dvacc);
  }

  // 2) Peeled final Q-tail iteration
  if constexpr (G::Q_TAIL) {
    if (NJ_FULL < NJ) {
      const int s = NJ_FULL;
      cp_async_wait<NST - 2>();
      __syncthreads();
      dkv_issue_stage<G, ALIGNED_L>(sbase, s + NST - 1, NJ, NJ_FULL, L, Lb, row, kt, tid,
                                    q_h, d_h, bt_p, lse_p, dlt_p, p.lq.tok, p.ld.tok);
      const uint32_t st = sbase + G::OFF_STAGE + (s % NST) * G::STAGE;
      dkv_step_opt<G, true>(p, smem_raw, sbase, st, s, warp, lane, g8, q4, kf_reg, vf_reg, dkacc, dvacc);
    }
  }

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int k_idx = kt * BM + warp * 16 + g8 + 8 * hh;
    if ((G::Q_TAIL || G::K_TAIL) && k_idx >= L) continue;
    bf* dkr = p.dk + (long long)z * p.ldk.z + (long long)row * p.ldk.row
              + (long long)k_idx * p.ldk.tok + (long long)h * p.ldk.head;
    bf* dvr = p.dv + (long long)z * p.ldv.z + (long long)row * p.ldv.row
              + (long long)k_idx * p.ldv.tok + (long long)h * p.ldv.head;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      stg32(dkr + 8 * nt + 2 * q4, pack_bf16(dkacc[nt][2 * hh] * p.sm_scale, dkacc[nt][2 * hh + 1] * p.sm_scale));
      stg32(dvr + 8 * nt + 2 * q4, pack_bf16(dvacc[nt][2 * hh], dvacc[nt][2 * hh + 1]));
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// Skinny BM=16 dK/dV fringe kernel (4 warps = 4 pair rows x 16 keys,
// shared bias_t[16, 32] across all 4 rows, 4x fewer fringe CTAs, 0% wasted warps!)
template <bool Q_TAIL, int NST = 2>
__global__ void __launch_bounds__(128, 2)
tc2_ta_oc_core_dkv_fringe16_kernel(const DkvCoreParams p) {
  constexpr int R = 4, BN = 32;
  constexpr int QD_BYTES = BN * 32 * 2;   // 2,048 B
  constexpr int RT_BYTES = 2 * BN * 4;    // 256 B
  constexpr int BT_BYTES = 16 * BN * 2;   // 1,024 B
  constexpr int WSTAGE = 2 * QD_BYTES + RT_BYTES;   // 4,352 B per warp-row
  constexpr int STAGE = R * WSTAGE + BT_BYTES;      // 18,432 B per stage
  // Initial K/V temp = 4 * 2 * 1024 = 8,192 B; NST=2 -> 36,864 B (2 CTAs/SM in 99 KiB!)
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g8 = lane >> 2, q4 = lane & 3;
  const int L = p.L, NJ_FULL = L >> 5, NJ = Q_TAIL ? ((L + 31) >> 5) : NJ_FULL;
  const int k0 = p.kt_off;
  const int row0 = blockIdx.y * R;
  const int my_row = row0 + warp;
  const bool my_r_live = my_row < L;
  const int rem_k = L - k0;  // 1..16
  const int h = blockIdx.z % p.H, z = blockIdx.z / p.H;
  const long long plane = (long long)(z * p.H + h) * L;

  const bf* q_h = p.q + (long long)z * p.lq.z + (long long)my_row * p.lq.row + (long long)h * p.lq.head;
  const bf* d_h = p.dov + (long long)z * p.ld.z + (long long)my_row * p.ld.row + (long long)h * p.ld.head;
  const bf* k_h = p.k + (long long)z * p.lk.z + (long long)my_row * p.lk.row + (long long)h * p.lk.head;
  const bf* v_h = p.v + (long long)z * p.lv.z + (long long)my_row * p.lv.row + (long long)h * p.lv.head;
  const int Lb = (p.L_b > 0) ? p.L_b : L;
  const bf* bt_p = p.bias_t + plane * Lb;
  const float* lse_p = p.lse + (plane + my_row) * Lb;
  const float* dlt_p = p.delta + (plane + my_row) * Lb;

  // Stage each warp's K/V[16, 32] into SMEM -> regs, then reuse 100% SMEM!
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int c = lane + 32 * i, tok = c >> 2, g = c & 3;
    const bool live = my_r_live && (tok < rem_k);
    const uint32_t sw = swz32(tok, g);
    cp_async16(sbase + warp * 1024 + sw,
               live ? (k_h + (long long)(k0 + tok) * p.lk.tok + g * 8) : k_h, live ? 16u : 0u);
    cp_async16(sbase + 4096 + warp * 1024 + sw,
               live ? (v_h + (long long)(k0 + tok) * p.lv.tok + g * 8) : v_h, live ? 16u : 0u);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  uint32_t kf[2][4], vf[2][4];
  const int krow = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const uint32_t sw = swz32(krow, 2 * ks + (lane >> 4));
    ldsm_x4(kf[ks], sbase + warp * 1024 + sw);
    ldsm_x4(vf[ks], sbase + 4096 + warp * 1024 + sw);
  }
  __syncthreads();

  auto issue_s = [&](int s) {
    if (s < NJ) {
      const uint32_t st = sbase + (s % NST) * STAGE;
      const uint32_t ws = st + warp * WSTAGE;
      const bool q_check = Q_TAIL && (s >= NJ_FULL);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c = lane + 32 * i;
        const int is_do = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
        const bool live = my_r_live && (!q_check || (s * 32 + tok < L));
        const bf* base = is_do ? d_h : q_h;
        const long long lt = is_do ? p.ld.tok : p.lq.tok;
        cp_async16(ws + is_do * QD_BYTES + swz32(tok, g),
                   live ? (base + (long long)(s * 32 + tok) * lt + g * 8) : base, live ? 16u : 0u);
      }
      if (lane < 16) {
        const int which = lane >> 3, cc = lane & 7;
        const bool live = my_r_live && (!q_check || (s * 32 + cc * 4 < L));
        const float* rb = which ? dlt_p : lse_p;
        cp_async16(ws + 2 * QD_BYTES + which * 128 + cc * 16,
                   live ? (rb + s * 32 + cc * 4) : rb, live ? 16u : 0u);
      }
      if (tid < 64) {
        const int kr = tid >> 2, gg = tid & 3;
        const bool live = (kr < rem_k) && (!q_check || (s * 32 + gg * 8 < L));
        cp_async16(st + R * WSTAGE + swz32(kr, gg),
                   live ? (bt_p + (long long)(k0 + kr) * Lb + s * 32 + gg * 8) : bt_p, live ? 16u : 0u);
      }
    }
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < NST - 1; ++s) issue_s(s);

  float dkacc[4][4] = {}, dvacc[4][4] = {};
  auto run_s = [&](int s, bool tail_q) {
    cp_async_wait<NST - 2>();
    __syncthreads();
    issue_s(s + NST - 1);
    if (my_r_live) {
    const uint32_t st = sbase + (s % NST) * STAGE;
    const uint32_t qbase = st + warp * WSTAGE;
    const uint32_t dobase = qbase + QD_BYTES;
    const uint32_t rowt = dobase + QD_BYTES;
    const uint32_t btile = st + R * WSTAGE;
    float sacc[4][4] = {}, dpacc[4][4] = {};
    score_and_dp_16x32(sacc, dpacc, kf, vf, qbase, dobase, lane);
    uint32_t pa[2][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 lq = lds_f2_ro(rowt + (8 * nt + 2 * q4) * 4);
      const int qcol0 = s * 32 + 8 * nt + 2 * q4;
      const bool live0 = !tail_q || (qcol0 < L);
      const bool live1 = !tail_q || (qcol0 + 1 < L);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint32_t u = lds32_ro(btile + swz32(g8 + 8 * hh, nt) + q4 * 4);
        sacc[nt][2 * hh] = live0 ? ex2f2(fmaf(sacc[nt][2 * hh], p.scl, bf16lo(u) * kLog2E) - lq.x) : 0.f;
        sacc[nt][2 * hh + 1] = live1 ? ex2f2(fmaf(sacc[nt][2 * hh + 1], p.scl, bf16hi(u) * kLog2E) - lq.y) : 0.f;
      }
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(sacc[nt][0], sacc[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sacc[nt][2], sacc[nt][3]);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t ob[4];
        ldsm_x4_t(ob, dobase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(dvacc[2 * np], pa[c], ob[0], ob[1]);
        mma16816(dvacc[2 * np + 1], pa[c], ob[2], ob[3]);
      }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float2 dq2 = lds_f2_ro(rowt + 128 + (8 * nt + 2 * q4) * 4);
      const int qcol0 = s * 32 + 8 * nt + 2 * q4;
      const bool live0 = !tail_q || (qcol0 < p.L);
      const bool live1 = !tail_q || (qcol0 + 1 < p.L);
      sacc[nt][0] = live0 ? (sacc[nt][0] * (dpacc[nt][0] - dq2.x)) : 0.f;
      sacc[nt][1] = live1 ? (sacc[nt][1] * (dpacc[nt][1] - dq2.y)) : 0.f;
      sacc[nt][2] = live0 ? (sacc[nt][2] * (dpacc[nt][2] - dq2.x)) : 0.f;
      sacc[nt][3] = live1 ? (sacc[nt][3] * (dpacc[nt][3] - dq2.y)) : 0.f;
      pa[nt >> 1][(nt & 1) * 2] = pack_bf16(sacc[nt][0], sacc[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(sacc[nt][2], sacc[nt][3]);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t qb[4];
        ldsm_x4_t(qb, qbase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(dkacc[2 * np], pa[c], qb[0], qb[1]);
        mma16816(dkacc[2 * np + 1], pa[c], qb[2], qb[3]);
      }
    }
  };

  for (int s = 0; s < NJ_FULL; ++s) run_s(s, false);
  if constexpr (Q_TAIL) {
    if (NJ_FULL < NJ) run_s(NJ_FULL, true);
  }

  if (!my_r_live) return;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int dk = g8 + 8 * hh;
    if (dk >= rem_k) continue;
    bf* dkr = p.dk + (long long)z * p.ldk.z + (long long)my_row * p.ldk.row
              + (long long)(k0 + dk) * p.ldk.tok + (long long)h * p.ldk.head;
    bf* dvr = p.dv + (long long)z * p.ldv.z + (long long)my_row * p.ldv.row
              + (long long)(k0 + dk) * p.ldv.tok + (long long)h * p.ldv.head;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      stg32(dkr + 8 * nt + 2 * q4, pack_bf16(dkacc[nt][2 * hh] * p.sm_scale, dkacc[nt][2 * hh + 1] * p.sm_scale));
      stg32(dvr + 8 * nt + 2 * q4, pack_bf16(dvacc[nt][2 * hh], dvacc[nt][2 * hh + 1]));
    }
  }
}

// -----------------------------------------------------------------------------
// Bias transpose (32x32 padded SMEM tile, zero bank conflicts)
// -----------------------------------------------------------------------------
template <bool EXACT_32>
__global__ void __launch_bounds__(256)
tc2_ta_oc_core_bias_transpose_kernel(
    const bf* __restrict__ bias, bf* __restrict__ bias_t, int L, int L_b = 0) {
  __shared__ bf tile[32][33];
  const int Lb = (L_b > 0) ? L_b : L;
  const long long base_in = (long long)blockIdx.z * L * L;
  const long long base_out = (long long)blockIdx.z * L * Lb;
  const int j0 = blockIdx.y * 32, k0 = blockIdx.x * 32;
  const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
#pragma unroll
  for (int i = ty; i < 32; i += 8) {
    if (EXACT_32 || (j0 + i < L && k0 + tx < L))
      tile[i][tx] = bias[base_in + (long long)(j0 + i) * L + k0 + tx];
  }
  __syncthreads();
#pragma unroll
  for (int i = ty; i < 32; i += 8) {
    if (EXACT_32 || (k0 + i < L && j0 + tx < L)) {
      bias_t[base_out + (long long)(k0 + i) * Lb + j0 + tx] = tile[tx][i];
      if (!EXACT_32 && Lb > L && j0 + tx + 1 == L) {
        const bf z0 = __float2bfloat16_rn(0.f);
        for (int pc = L; pc < Lb; ++pc)
          bias_t[base_out + (long long)(k0 + i) * Lb + pc] = z0;
      }
    }
  }
}

__global__ void __launch_bounds__(128)
tc2_ta_oc_core_pad_bwd_aux_kernel(
    const bf* __restrict__ bias_in, const bf* __restrict__ bias_t_in, const float* __restrict__ lse_in,
    bf* __restrict__ bias_pad, bf* __restrict__ bias_t_pad, float* __restrict__ lse_pad,
    float* __restrict__ db_f32_pad, float* __restrict__ delta_pad, int L, int Lb) {
  // 1 warp per (h, row), grid = (4, ceil(L/4)): vectorized 16B (8 BF16 / 4 F32) writes!
  // Lb is always a multiple of 8 (16B BF16 / 32B F32 aligned).
  const int h = (int)blockIdx.x;
  const int row = (int)blockIdx.y * 4 + (int)(threadIdx.x >> 5);
  if (row >= L) return;
  const int lane = threadIdx.x & 31;
  const size_t in_off = ((size_t)h * L + row) * L;
  const size_t pd_off = ((size_t)h * L + row) * Lb;
  const int n8 = Lb >> 3;
  const bool copy_bt = (bias_t_pad != nullptr && bias_t_in != nullptr);
  const float4 zf4 = make_float4(0.f, 0.f, 0.f, 0.f);
  // Vectorized aligned uint4/float4 copy when row start is 16B-aligned; else 32-bit/16-bit safe.
  auto copy_bf8_row = [&](const bf* b_base, size_t row_off, bf* dst_row) {
    const bf* src = b_base + row_off;
    const bf* end = b_base + (size_t)4 * L * L;
    const uintptr_t row_addr = reinterpret_cast<uintptr_t>(src);
    const unsigned sh = static_cast<unsigned>((row_addr & 15ULL) >> 1);
    const bf* s_al = reinterpret_cast<const bf*>(row_addr & ~15ULL);
    for (int g = lane; g < n8; g += 32) {
      const int c0 = g << 3;
      if (c0 + 8 <= L && sh == 0u) {
        *reinterpret_cast<uint4*>(dst_row + c0) = __ldg(reinterpret_cast<const uint4*>(s_al + c0));
      } else if (c0 + 8 <= L && (s_al + c0 >= b_base) && (s_al + c0 + 16 <= end)) {
        const uint4 a = __ldg(reinterpret_cast<const uint4*>(s_al + c0));
        const uint4 b = __ldg(reinterpret_cast<const uint4*>(s_al + c0 + 8));
        uint32_t v0=a.x, v1=a.y, v2=a.z, v3=a.w, h0=b.x, h1=b.y, h2=b.z, h3=b.w;
        if (sh & 4u) { v0=v2; v1=v3; v2=h0; v3=h1; h0=h2; h1=h3; }
        if (sh & 2u) { v0=v1; v1=v2; v2=v3; v3=h0; h0=h1; }
        if (sh & 1u) {
          v0 = __funnelshift_r(v0, v1, 16);
          v1 = __funnelshift_r(v1, v2, 16);
          v2 = __funnelshift_r(v2, v3, 16);
          v3 = __funnelshift_r(v3, h0, 16);
        }
        *reinterpret_cast<uint4*>(dst_row + c0) = make_uint4(v0, v1, v2, v3);
      } else {
        uint16_t tmp[8] = {};
        for (int e = 0; e < 8; ++e) if (c0 + e < L) tmp[e] = __ldg(reinterpret_cast<const uint16_t*>(src + c0 + e));
        *reinterpret_cast<uint4*>(dst_row + c0) = make_uint4(
            uint32_t(tmp[0]) | (uint32_t(tmp[1]) << 16),
            uint32_t(tmp[2]) | (uint32_t(tmp[3]) << 16),
            uint32_t(tmp[4]) | (uint32_t(tmp[5]) << 16),
            uint32_t(tmp[6]) | (uint32_t(tmp[7]) << 16));
      }
    }
  };
  if (bias_pad != nullptr) copy_bf8_row(bias_in, in_off, bias_pad + pd_off);
  if (copy_bt) copy_bf8_row(bias_t_in, in_off, bias_t_pad + pd_off);
  for (int g = lane; g < n8; g += 32) {
    const int c0 = g << 3;
    if (lse_pad != nullptr) {
      if (c0 + 8 <= L && ((reinterpret_cast<uintptr_t>(lse_in + in_off + c0) & 15ULL) == 0ULL)) {
        *reinterpret_cast<float4*>(lse_pad + pd_off + c0)     = __ldg(reinterpret_cast<const float4*>(lse_in + in_off + c0));
        *reinterpret_cast<float4*>(lse_pad + pd_off + c0 + 4) = __ldg(reinterpret_cast<const float4*>(lse_in + in_off + c0 + 4));
      } else if (c0 + 8 <= L) {
        const float* lp = lse_in + in_off + c0;
        *reinterpret_cast<float4*>(lse_pad + pd_off + c0)     = make_float4(__ldg(lp+0), __ldg(lp+1), __ldg(lp+2), __ldg(lp+3));
        *reinterpret_cast<float4*>(lse_pad + pd_off + c0 + 4) = make_float4(__ldg(lp+4), __ldg(lp+5), __ldg(lp+6), __ldg(lp+7));
      } else {
        for (int e = 0; e < 8; ++e) lse_pad[pd_off + c0 + e] = (c0 + e < L) ? __ldg(lse_in + in_off + c0 + e) : 0.f;
      }
    }
    if (db_f32_pad != nullptr) {
      *reinterpret_cast<float4*>(db_f32_pad + pd_off + c0)     = zf4;
      *reinterpret_cast<float4*>(db_f32_pad + pd_off + c0 + 4) = zf4;
    }
    if (delta_pad != nullptr && c0 + 8 > L) {
      for (int e = 0; e < 8; ++e) if (c0 + e >= L) delta_pad[pd_off + c0 + e] = 0.f;
    }
  }
}

__global__ void __launch_bounds__(256)
tc2_ta_oc_core_pad_bias_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, int L, int Lb) {
  const long long idx = (long long)blockIdx.x * 256 + threadIdx.x;
  const long long LLb = (long long)L * Lb;
  const long long total = 4LL * LLb;
  if (idx >= total) return;
  const int h = (int)(idx / LLb);
  const long long rem = idx - (long long)h * LLb;
  const int r = (int)(rem / Lb);
  const int c = (int)(rem - (long long)r * Lb);
  dst[idx] = (c < L) ? src[((long long)h * L + r) * L + c] : __float2bfloat16_rn(0.f);
}

// -----------------------------------------------------------------------------

// Non-atomic dbp reducer (fallback when db_atomic == 0; handles arbitrary L including odd L
// and both padded [groups, H, L, Lb] and tight compact [groups, H, L, L] dbp layouts).
__global__ void __launch_bounds__(256)
tc2_ta_oc_core_db_reduce_kernel(
    const bf* __restrict__ dbp, bf* __restrict__ db, int groups, int L, int Lb) {
  const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
  const long long total_elems = 4LL * (long long)L * (long long)L;
  if (Lb > L) {
    // Padded dbp: [groups, 4, L, Lb] (Lb % 8 == 0 => 16B-aligned ldg128!), compact db: [4, L, L].
    const long long n8 = (long long)(Lb >> 3);
    const long long total_vec = 4LL * (long long)L * n8;
    if (i >= total_vec) return;
    const long long hr = i / n8;
    const int c0 = (int)(i - hr * n8) << 3;
    const long long stride_g = 4LL * (long long)L * (long long)Lb;
    const long long in_off = hr * (long long)Lb + c0;
    float s[8] = {};
#pragma unroll 8
    for (int g = 0; g < groups; ++g) {
      const uint4 u = ldg128(dbp + (long long)g * stride_g + in_off);
      s[0] += bf16lo(u.x); s[1] += bf16hi(u.x); s[2] += bf16lo(u.y); s[3] += bf16hi(u.y);
      s[4] += bf16lo(u.z); s[5] += bf16hi(u.z); s[6] += bf16lo(u.w); s[7] += bf16hi(u.w);
    }
    bf* out = db + hr * (long long)L + c0;
    if (c0 + 8 <= L && ((reinterpret_cast<uintptr_t>(out) & 15ULL) == 0ULL)) {
      stg128(out, make_uint4(pack_bf16(s[0], s[1]), pack_bf16(s[2], s[3]),
                             pack_bf16(s[4], s[5]), pack_bf16(s[6], s[7])));
    } else {
      for (int e = 0; e < 8 && c0 + e < L; ++e) out[e] = __float2bfloat16_rn(s[e]);
    }
    return;
  }
  const long long off = i * 8;
  if (off >= total_elems) return;
  if ((total_elems & 7LL) == 0LL && off + 8 <= total_elems) {
    float s[8] = {};
#pragma unroll 8
    for (int g = 0; g < groups; ++g) {
      const uint4 u = ldg128(dbp + (long long)g * total_elems + off);
      s[0] += bf16lo(u.x); s[1] += bf16hi(u.x); s[2] += bf16lo(u.y); s[3] += bf16hi(u.y);
      s[4] += bf16lo(u.z); s[5] += bf16hi(u.z); s[6] += bf16lo(u.w); s[7] += bf16hi(u.w);
    }
    stg128(db + off, make_uint4(pack_bf16(s[0], s[1]), pack_bf16(s[2], s[3]),
                                pack_bf16(s[4], s[5]), pack_bf16(s[6], s[7])));
  } else {
    // Tight unpadded odd-L fallback: stride_g may not be 16B-aligned, use scalar loads/stores.
    for (long long e = off; e < off + 8 && e < total_elems; ++e) {
      float s = 0.f;
      for (int g = 0; g < groups; ++g) s += __bfloat162float(dbp[(long long)g * total_elems + e]);
      db[e] = __float2bfloat16_rn(s);
    }
  }
}

// Concurrent Heterogeneous BM=64 dK/dV (for 0 < L % 64 <= 16, e.g., L=195, 200, 208):
//   grid = (H, L, nfull + 1):
//     - blockIdx.z in [0, nfull): exact BM=64, NST=2, 4 CTAs/SM (2,340/2,400/2,496 CTAs).
//     - blockIdx.z == nfull: R=4 fringe16, NST=1 (196/200/208 CTAs -> 2,536/2,600/2,704 <= 2,720!).
//   Zero cross-branch live regs, zero 2nd launch, 100% CUDA-Graph safe, 0 B stack/spills!
template <bool ALIGNED_L = true>
__device__ __forceinline__ void dkv_fringe16_r4_body(
    const DkvCoreParams& p, uint32_t sbase, int k0, int row0, int h, int z,
    int tid, int warp, int lane) {
  constexpr int R = 4, BN = 16, NST = 2;
  constexpr int QD_BYTES = BN * 32 * 2;            // 1,024 B (16 x 32 BF16)
  constexpr int RT_BYTES = 2 * BN * 4;             // 128 B (16 lse + 16 delta F32)
  constexpr int BT_BYTES = 16 * BN * 2;            // 512 B (16 x 16 BF16, unswizzled 32B/row!)
  constexpr int WSTAGE = 2 * QD_BYTES + RT_BYTES;  // 2,176 B per warp
  constexpr int STAGE = R * WSTAGE + BT_BYTES;     // 9,216 B per stage
  static_assert(NST * STAGE <= 24576, "dkv_fringe16_r4 BN=16 NST=2 exceeds 24 KiB");
  const int g8 = lane >> 2, q4 = lane & 3;
  const int L = p.L, Lb = (p.L_b > 0) ? p.L_b : L, NJ_FULL = L >> 4, NJ = (L + BN - 1) >> 4;
  const size_t max_e = (size_t)L * (size_t)Lb;
  const int my_row = row0 + warp;
  const bool my_r_live = my_row < L;
  const int rem_k = L - k0;
  const long long plane = (long long)(z * p.H + h) * L;
  const bf* q_h = p.q + (long long)z * p.lq.z + (long long)my_row * p.lq.row + (long long)h * p.lq.head;
  const bf* d_h = p.dov + (long long)z * p.ld.z + (long long)my_row * p.ld.row + (long long)h * p.ld.head;
  const bf* k_h = p.k + (long long)z * p.lk.z + (long long)my_row * p.lk.row + (long long)h * p.lk.head;
  const bf* v_h = p.v + (long long)z * p.lv.z + (long long)my_row * p.lv.row + (long long)h * p.lv.head;
  const bf* bt_p = p.bias_t + plane * Lb;
  const float* lse_p = p.lse + (plane + my_row) * Lb;
  const float* dlt_p = p.delta + (plane + my_row) * Lb;

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int c = lane + 32 * i, tok = c >> 2, g = c & 3;
    const bool live = my_r_live && (tok < rem_k);
    const uint32_t sw = swz32(tok, g);
    cp_async16(sbase + warp * 1024 + sw, live ? (k_h + (long long)(k0 + tok) * p.lk.tok + g * 8) : k_h, live ? 16u : 0u);
    cp_async16(sbase + 4096 + warp * 1024 + sw, live ? (v_h + (long long)(k0 + tok) * p.lv.tok + g * 8) : v_h, live ? 16u : 0u);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  uint32_t kf[2][4], vf[2][4];
  const int krow = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const uint32_t sw = swz32(krow, 2 * ks + (lane >> 4));
    ldsm_x4(kf[ks], sbase + warp * 1024 + sw);
    ldsm_x4(vf[ks], sbase + 4096 + warp * 1024 + sw);
  }
  __syncthreads();

  auto issue_s = [&](int s) {
    if (s < NJ) {
      const uint32_t st = sbase + (uint32_t)(s & 1) * STAGE;
      const uint32_t ws = st + (uint32_t)warp * WSTAGE;
      const bool q_check = (s >= NJ_FULL);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = lane + 32 * i, tok = c >> 2, g = c & 3;
        const bool live = my_r_live && (!q_check || (s * BN + tok < L));
        const uint32_t sw = swz32(tok, g);
        cp_async16(ws + sw, live ? (q_h + (long long)(s * BN + tok) * p.lq.tok + g * 8) : q_h, live ? 16u : 0u);
        cp_async16(ws + QD_BYTES + sw, live ? (d_h + (long long)(s * BN + tok) * p.ld.tok + g * 8) : d_h, live ? 16u : 0u);
      }
      if constexpr (ALIGNED_L) {
        if (lane < 8) {
          const int which = lane >> 2, cc = lane & 3;
          const bool live = my_r_live && (!q_check || (s * BN + cc * 4 < L));
          const float* rb = which ? dlt_p : lse_p;
          cp_async16(ws + 2 * QD_BYTES + which * 64 + cc * 16, live ? (rb + s * BN + cc * 4) : rb, live ? 16u : 0u);
        }
      } else if (lane < 16) {
        const int q_idx = s * BN + lane;
        const bool live = my_r_live && (!q_check || q_idx < L);
        sts32(ws + 2 * QD_BYTES + (uint32_t)lane * 4u, __float_as_uint(live ? __ldg(lse_p + q_idx) : 0.f));
        sts32(ws + 2 * QD_BYTES + 64u + (uint32_t)lane * 4u, __float_as_uint(live ? __ldg(dlt_p + q_idx) : 0.f));
      }
      if (tid < 32) {
        const int kr = tid >> 1, gg = tid & 1;
        const uint32_t bdst = st + R * WSTAGE + (uint32_t)(kr * 32 + gg * 16);
        if constexpr (ALIGNED_L) {
          const bool live = (kr < rem_k) && (!q_check || (s * BN + gg * 8 < L));
          cp_async16(bdst, live ? (bt_p + (long long)(k0 + kr) * Lb + s * BN + gg * 8) : bt_p, live ? 16u : 0u);
        } else {
          uint16_t tmp[8] = {};
          if (kr < rem_k) {
            for (int e = 0; e < 8; ++e) {
              const int col = s * BN + gg * 8 + e;
              const size_t idx = (size_t)(k0 + kr) * Lb + col;
              if (col < L && idx < max_e) tmp[e] = __ldg(reinterpret_cast<const uint16_t*>(bt_p + idx));
            }
          }
          sts128(bdst, make_uint4(uint32_t(tmp[0]) | (uint32_t(tmp[1]) << 16),
                                  uint32_t(tmp[2]) | (uint32_t(tmp[3]) << 16),
                                  uint32_t(tmp[4]) | (uint32_t(tmp[5]) << 16),
                                  uint32_t(tmp[6]) | (uint32_t(tmp[7]) << 16)));
        }
      }
    }
    cp_async_commit();
  };

  if (NJ > 0) issue_s(0);
  float dkacc[4][4], dvacc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dkacc[i][0] = dkacc[i][1] = dkacc[i][2] = dkacc[i][3] = 0.f;
    dvacc[i][0] = dvacc[i][1] = dvacc[i][2] = dvacc[i][3] = 0.f;
  }

  auto step_s = [&](int s, bool tail_q) {
    cp_async_wait<0>();
    __syncthreads();
    issue_s(s + 1);
    if (my_r_live) {
      const uint32_t st = sbase + (uint32_t)(s & 1) * STAGE;
      const uint32_t qbase = st + (uint32_t)warp * WSTAGE;
      const uint32_t dobase = qbase + QD_BYTES;
      const uint32_t rowt = dobase + QD_BYTES;
      const uint32_t btile = st + R * WSTAGE;
      float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
      float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t qb[4], ob[4];
        ldsm_x4(qb, qbase + swz32(8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        ldsm_x4(ob, dobase + swz32(8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        mma16816(s0, kf[ks], qb[0], qb[1]);
        mma16816(s1, kf[ks], qb[2], qb[3]);
        mma16816(d0, vf[ks], ob[0], ob[1]);
        mma16816(d1, vf[ks], ob[2], ob[3]);
      }
      uint32_t pa[4], da_p[4];
      const float2 lq0 = lds_f2_ro(rowt + (2 * q4) * 4);
      const float2 lq1 = lds_f2_ro(rowt + (8 + 2 * q4) * 4);
      const float2 dq0 = lds_f2_ro(rowt + 64 + (2 * q4) * 4);
      const float2 dq1 = lds_f2_ro(rowt + 64 + (8 + 2 * q4) * 4);
      const int qc0 = s * BN + 2 * q4, qc1 = qc0 + 8;
      const bool lv00 = !tail_q || (qc0 < L), lv01 = !tail_q || (qc0 + 1 < L);
      const bool lv10 = !tail_q || (qc1 < L), lv11 = !tail_q || (qc1 + 1 < L);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint32_t u0 = lds32_ro(btile + (g8 + 8 * hh) * 32 + q4 * 4);
        const uint32_t u1 = lds32_ro(btile + (g8 + 8 * hh) * 32 + 16 + q4 * 4);
        const float p00 = lv00 ? ex2f2(fmaf(s0[2 * hh],     p.scl, bf16lo(u0) * kLog2E) - lq0.x) : 0.f;
        const float p01 = lv01 ? ex2f2(fmaf(s0[2 * hh + 1], p.scl, bf16hi(u0) * kLog2E) - lq0.y) : 0.f;
        const float p10 = lv10 ? ex2f2(fmaf(s1[2 * hh],     p.scl, bf16lo(u1) * kLog2E) - lq1.x) : 0.f;
        const float p11 = lv11 ? ex2f2(fmaf(s1[2 * hh + 1], p.scl, bf16hi(u1) * kLog2E) - lq1.y) : 0.f;
        pa[hh]     = pack_bf16(p00, p01);
        pa[2 + hh] = pack_bf16(p10, p11);
        da_p[hh]     = pack_bf16(lv00 ? (p00 * (d0[2 * hh] - dq0.x)) : 0.f, lv01 ? (p01 * (d0[2 * hh + 1] - dq0.y)) : 0.f);
        da_p[2 + hh] = pack_bf16(lv10 ? (p10 * (d1[2 * hh] - dq1.x)) : 0.f, lv11 ? (p11 * (d1[2 * hh + 1] - dq1.y)) : 0.f);
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t ob[4], qb[4];
        ldsm_x4_t(ob, dobase + swz32(8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        ldsm_x4_t(qb, qbase  + swz32(8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
        mma16816(dvacc[2 * np],     pa,   ob[0], ob[1]);
        mma16816(dvacc[2 * np + 1], pa,   ob[2], ob[3]);
        mma16816(dkacc[2 * np],     da_p, qb[0], qb[1]);
        mma16816(dkacc[2 * np + 1], da_p, qb[2], qb[3]);
      }
    }
  };

  for (int s = 0; s < NJ_FULL; ++s) step_s(s, false);
  if (NJ_FULL < NJ) step_s(NJ_FULL, true);
  if (!my_r_live) return;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int dk_l = g8 + 8 * hh;
    if (dk_l >= rem_k) continue;
    bf* dkr = p.dk + (long long)z * p.ldk.z + (long long)my_row * p.ldk.row
              + (long long)(k0 + dk_l) * p.ldk.tok + (long long)h * p.ldk.head;
    bf* dvr = p.dv + (long long)z * p.ldv.z + (long long)my_row * p.ldv.row
              + (long long)(k0 + dk_l) * p.ldv.tok + (long long)h * p.ldv.head;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      stg32(dkr + 8 * nt + 2 * q4, pack_bf16(dkacc[nt][2 * hh] * p.sm_scale, dkacc[nt][2 * hh + 1] * p.sm_scale));
      stg32(dvr + 8 * nt + 2 * q4, pack_bf16(dvacc[nt][2 * hh], dvacc[nt][2 * hh + 1]));
    }
  }
}

template <bool ALIGNED_L = true>
__global__ void __launch_bounds__(128, 4)
tc2_ta_oc_core_dkv_het_kernel(const DkvCoreParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int L = p.L, nfull = L >> 6;
  const int h = blockIdx.x % p.H, z = blockIdx.x / p.H;
  const int row = blockIdx.y;
  // Launch fringe FIRST (blockIdx.z == 0) so it overlaps main waves with zero tail!
  const int kt = (int)nfull - (int)blockIdx.z;
  tc2::trunk::l2_pdl::pdl_wait();

  if (kt == nfull) {
    const int nfringe = (L + 3) >> 2;
    if (row >= nfringe) return;
    dkv_fringe16_r4_body<ALIGNED_L>(p, sbase, nfull * 64, row * 4, h, z, tid, warp, lane);
    if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
    return;
  }

  using G = DkvOptCfg<64, 2, 4, true, false, false, true, false, 1>;
  constexpr int BM = G::BM, NST = G::NST, BN = 32, NTHR = G::NTHR;
  const int g8 = lane >> 2, q4 = lane & 3;
  const int Lb = (p.L_b > 0) ? p.L_b : L;
  const int NJ_FULL = L >> 5, NJ = (L + BN - 1) >> 5;
  const long long plane = (long long)(z * p.H + h) * L;
  const bf* q_h = p.q + (long long)z * p.lq.z + (long long)row * p.lq.row + (long long)h * p.lq.head;
  const bf* d_h = p.dov + (long long)z * p.ld.z + (long long)row * p.ld.row + (long long)h * p.ld.head;
  const bf* k_h = p.k + (long long)z * p.lk.z + (long long)row * p.lk.row + (long long)h * p.lk.head;
  const bf* v_h = p.v + (long long)z * p.lv.z + (long long)row * p.lv.row + (long long)h * p.lv.head;
  const bf* bt_p = p.bias_t + plane * Lb;
  const float* lse_p = p.lse + (plane + row) * Lb;
  const float* dlt_p = p.delta + (plane + row) * Lb;

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int c = tid + NTHR * i, tok = c >> 2, g = c & 3;
    const long long tk = (long long)(kt * BM + tok);
    const uint32_t sw = swz32(tok, g);
    cp_async16_nb(sbase + G::OFF_K + sw, k_h + tk * p.lk.tok + g * 8);
    cp_async16_nb(sbase + G::OFF_V + sw, v_h + tk * p.lv.tok + g * 8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  uint32_t kf_reg[2][4], vf_reg[2][4];
  const int krow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    ldsm_x4(kf_reg[ks], sbase + G::OFF_K + swz32(krow, 2 * ks + (lane >> 4)));
    ldsm_x4(vf_reg[ks], sbase + G::OFF_V + swz32(krow, 2 * ks + (lane >> 4)));
  }
  __syncthreads();
  dkv_issue_stage<G, ALIGNED_L>(sbase, 0, NJ, NJ_FULL, L, Lb, row, kt, tid,
                                q_h, d_h, bt_p, lse_p, dlt_p, p.lq.tok, p.ld.tok);
  float dkacc[4][4], dvacc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dkacc[i][0] = dkacc[i][1] = dkacc[i][2] = dkacc[i][3] = 0.f;
    dvacc[i][0] = dvacc[i][1] = dvacc[i][2] = dvacc[i][3] = 0.f;
  }
  for (int s = 0; s < NJ_FULL; ++s) {
    cp_async_wait<0>();
    __syncthreads();
    dkv_issue_stage<G, ALIGNED_L>(sbase, s + 1, NJ, NJ_FULL, L, Lb, row, kt, tid,
                                  q_h, d_h, bt_p, lse_p, dlt_p, p.lq.tok, p.ld.tok);
    const uint32_t st = sbase + G::OFF_STAGE + (s % NST) * G::STAGE;
    dkv_step_opt<G, false>(p, smem_raw, sbase, st, s, warp, lane, g8, q4, kf_reg, vf_reg, dkacc, dvacc);
  }
  if (NJ_FULL < NJ) {
    const int s = NJ_FULL;
    cp_async_wait<0>();
    __syncthreads();
    const uint32_t st = sbase + G::OFF_STAGE + (s % NST) * G::STAGE;
    dkv_step_opt<G, true>(p, smem_raw, sbase, st, s, warp, lane, g8, q4, kf_reg, vf_reg, dkacc, dvacc);
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int k_idx = kt * BM + warp * 16 + g8 + 8 * hh;
    bf* dkr = p.dk + (long long)z * p.ldk.z + (long long)row * p.ldk.row
              + (long long)k_idx * p.ldk.tok + (long long)h * p.ldk.head;
    bf* dvr = p.dv + (long long)z * p.ldv.z + (long long)row * p.ldv.row
              + (long long)k_idx * p.ldv.tok + (long long)h * p.ldv.head;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      stg32(dkr + 8 * nt + 2 * q4, pack_bf16(dkacc[nt][2 * hh] * p.sm_scale, dkacc[nt][2 * hh + 1] * p.sm_scale));
      stg32(dvr + 8 * nt + 2 * q4, pack_bf16(dvacc[nt][2 * hh], dvacc[nt][2 * hh + 1]));
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------

// SM120A packed TriAttn sublayer layout inside Tc2WeightSlab (matches
// TriAttnSm80Layout in tc2_weight_layout.hpp byte-for-byte: total 709,376 B!).
// -----------------------------------------------------------------------------
struct Sm120TriAttnWeightPtrs {
  const bf* wp_fold;     // [520, 136] BF16 (off 0)
  const bf* w_plain;     // [512, 128] BF16 (off 141,568)
  const bf* wp_bare;     // [512, 128] BF16 (off 272,640)
  const bf* wb_bare;     // [8, 128]   BF16 (off 403,712)
  const bf* b_bare;      // [520]      BF16 (off 405,760)
  const bf* wp_f1;       // [520, 128] BF16 (off 407,040)
  const float* bvec_f1;  // [520]      F32  (off 540,160)
  const bf* wp_b1;       // [1024, 64] BF16 (off 542,464)
  const bf* wb;          // [4, 128]   BF16 (off 673,536)
  const bf* wo;          // [128, 128] BF16 (off 674,560)
  const float* bo_f32;   // [128]      F32  (off 707,328, 512 B)
  const bf* bo_bf16;     // [128]      BF16 (off 707,840, 256 B)
  const bf* gb_bf16;     // [128]      BF16 (off 708,096, 256 B)
  const float* gamma;    // [128]      F32  (off 708,352, 512 B)
  const float* beta;     // [128]      F32  (off 708,864, 512 B)
};

inline bool unpack_sm120_ta_weights(
    const void* slab_base, const Tc2SublayerWeightDesc* desc, Sm120TriAttnWeightPtrs* out) noexcept {
  if (slab_base == nullptr || desc == nullptr || out == nullptr) return false;
  auto align256 = [](uint64_t x) -> uint64_t { return (x + 255ULL) & ~255ULL; };
  uint64_t cur = 0;
  auto take = [&](uint64_t bytes) -> const uint8_t* {
    const uint64_t off = cur;
    cur += align256(bytes);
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

}  // namespace tc2_ta_oc_core


namespace tc2_ta_oc {

using bf = __nv_bfloat16;
using tc2_ta_oc_core::FastDiv;
using tc2_ta_oc_core::Lay;
using tc2_ta_oc_core::RuntimeCache;
using tc2_ta_oc_core::Sm120TriAttnWeightPtrs;
using tc2_ta_oc_core::add_bf16x2;
using tc2_ta_oc_core::b1_woff;
using tc2_ta_oc_core::bf16hi;
using tc2_ta_oc_core::bf16lo;
using tc2_ta_oc_core::cp_async16;
using tc2_ta_oc_core::cp_async16_nb;
using tc2_ta_oc_core::cp_async_commit;
using tc2_ta_oc_core::cp_async_wait;
using tc2_ta_oc_core::ex2f2;
using tc2_ta_oc_core::f1_channel;
using tc2_ta_oc_core::gate_pair;
using tc2_ta_oc_core::kBf16Min;
using tc2_ta_oc_core::kLazyTau;
using tc2_ta_oc_core::kLog2E;
using tc2_ta_oc_core::kMaxDynSmem99K;
using tc2_ta_oc_core::ldg_u32;
using tc2_ta_oc_core::load_bf16_safe_f;
using tc2_ta_oc_core::kScl32;
using tc2_ta_oc_core::kSmScale32;
using tc2_ta_oc_core::ldg128;
using tc2_ta_oc_core::lds128_ro;
using tc2_ta_oc_core::lds32_ro;
using tc2_ta_oc_core::lds_f2_ro;
using tc2_ta_oc_core::ldsm_x4;
using tc2_ta_oc_core::ldsm_x4_t;
using tc2_ta_oc_core::mma16816;
using tc2_ta_oc_core::pack_bf16;
using tc2_ta_oc_core::quad_sum;
using tc2_ta_oc_core::red_add_f32;
using tc2_ta_oc_core::red_add_v2_f32;
using tc2_ta_oc_core::sigmoid;
using tc2_ta_oc_core::smem_u32;
using tc2_ta_oc_core::stg128;
using tc2_ta_oc_core::stg32;
using tc2_ta_oc_core::swz32;
using tc2_ta_oc_core::load_bias_row_unaligned_u4;
using tc2_ta_oc_core::sts128;
using tc2_ta_oc_core::unpack_sm120_ta_weights;

#define TC2_OC_DEVI __device__ __forceinline__

TC2_OC_DEVI uint4 lds128_v(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
TC2_OC_DEVI uint32_t lds32_v(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
TC2_OC_DEVI void sts128_v(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
TC2_OC_DEVI void sts32_v(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(a), "r"(v) : "memory");
}

static constexpr int kH = 4;
static constexpr int kD = 128;
static constexpr int kHD = 32;

// Exact 42 KiB = 43,008 B SMEM layout for 2 CTA/SM (86,016 B <= 99 KiB on sm_120a).
static constexpr int kFused42OffKV     = 0;
static constexpr int kFused42BytesKV   = 16 * 1024;
static constexpr int kFused42OffZ      = kFused42OffKV + kFused42BytesKV;
static constexpr int kFused42BytesZ    = 8 * 1024;
static constexpr int kFused42OffB      = kFused42OffZ + kFused42BytesZ;
static constexpr int kFused42BytesB    = 8 * 1024;
static constexpr int kFused42OffOut    = kFused42OffB + kFused42BytesB;
static constexpr int kFused42BytesOut  = 8 * 1024;
static constexpr int kFused42OffCtrl   = kFused42OffOut + kFused42BytesOut;
static constexpr int kFused42BytesCtrl = 2 * 1024;
static constexpr int kFused42SmemBytes = kFused42OffCtrl + kFused42BytesCtrl;
static_assert(kFused42SmemBytes == 42 * 1024, "fused42 SMEM must equal 42 KiB");
static_assert(kFused42SmemBytes * 2 <= kMaxDynSmem99K, "2x fused42 exceeds 99 KiB");

// Swizzle for [32, 16] BF16 bias tile (32 B/row, 2 x 16B granules).
TC2_OC_DEVI uint32_t swz16(uint32_t row, uint32_t g2) {
  return row * 32u + ((g2 ^ ((row >> 2) & 1u)) << 4);
}

// Swizzle for [32, 128] BF16 matrix (256 B/row, 16 x 16B granules).
TC2_OC_DEVI uint4 ldg128_cs(const bf* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
TC2_OC_DEVI void stg128_cs(bf* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
TC2_OC_DEVI uint32_t swz128(uint32_t row, uint32_t c16) {
  return row * 256u + ((c16 ^ (row & 7u)) << 4);
}

// Swizzle for [32, 128] BF16 weight tile (256 B/row, 16 x 16B granules).
TC2_OC_DEVI uint32_t w32_off(uint32_t row, uint32_t ch) {
  return row * 256u + ((ch ^ ((row & 1u) << 2)) << 4);
}

TC2_OC_DEVI uint32_t apply_keep_u16(uint32_t v, uint16_t k2, float inv_kr) {
  const float lo = (k2 & 0x00ffu) ? (bf16lo(v) * inv_kr) : 0.f;
  const float hi = (k2 & 0xff00u) ? (bf16hi(v) * inv_kr) : 0.f;
  return pack_bf16(lo, hi);
}

TC2_OC_DEVI float oct_sum(float v) {
  const unsigned mask = 0xffu << (threadIdx.x & 24u);
  v += __shfl_xor_sync(mask, v, 1);
  v += __shfl_xor_sync(mask, v, 2);
  v += __shfl_xor_sync(mask, v, 4);
  return v;
}

TC2_OC_DEVI void ln32_inplace_to(
    uint8_t* smem_raw, uint32_t src_off, uint32_t dst_off, const uint8_t* rl_s,
    int rl_base, float eps, int tid) {
  const uint32_t sbase = smem_u32(smem_raw);
  const int t_tok = tid >> 3, t_seg = tid & 7;
  const uint4 u0 = lds128_v(sbase + src_off + swz128(t_tok, 2 * t_seg));
  const uint4 u1 = lds128_v(sbase + src_off + swz128(t_tok, 2 * t_seg + 1));
  const bool live = rl_s[rl_base + t_tok] != 0;
  float s = 0.f;
  if (live) {
    s = (bf16lo(u0.x) + bf16hi(u0.x)) + (bf16lo(u0.y) + bf16hi(u0.y))
      + (bf16lo(u0.z) + bf16hi(u0.z)) + (bf16lo(u0.w) + bf16hi(u0.w))
      + (bf16lo(u1.x) + bf16hi(u1.x)) + (bf16lo(u1.y) + bf16hi(u1.y))
      + (bf16lo(u1.z) + bf16hi(u1.z)) + (bf16lo(u1.w) + bf16hi(u1.w));
  }
  const float mean = oct_sum(s) * (1.f / 128.f);
  float var = 0.f;
  if (live) {
    const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float d0 = bf16lo(w[e]) - mean, d1 = bf16hi(w[e]) - mean;
      var = fmaf(d0, d0, fmaf(d1, d1, var));
    }
  }
  const float rstd = live ? rsqrtf(oct_sum(var) * (1.f / 128.f) + eps) : 0.f;
  uint4 xn0, xn1;
  xn0.x = live ? pack_bf16((bf16lo(u0.x) - mean) * rstd, (bf16hi(u0.x) - mean) * rstd) : 0u;
  xn0.y = live ? pack_bf16((bf16lo(u0.y) - mean) * rstd, (bf16hi(u0.y) - mean) * rstd) : 0u;
  xn0.z = live ? pack_bf16((bf16lo(u0.z) - mean) * rstd, (bf16hi(u0.z) - mean) * rstd) : 0u;
  xn0.w = live ? pack_bf16((bf16lo(u0.w) - mean) * rstd, (bf16hi(u0.w) - mean) * rstd) : 0u;
  xn1.x = live ? pack_bf16((bf16lo(u1.x) - mean) * rstd, (bf16hi(u1.x) - mean) * rstd) : 0u;
  xn1.y = live ? pack_bf16((bf16lo(u1.y) - mean) * rstd, (bf16hi(u1.y) - mean) * rstd) : 0u;
  xn1.z = live ? pack_bf16((bf16lo(u1.z) - mean) * rstd, (bf16hi(u1.z) - mean) * rstd) : 0u;
  xn1.w = live ? pack_bf16((bf16lo(u1.w) - mean) * rstd, (bf16hi(u1.w) - mean) * rstd) : 0u;
  sts128_v(sbase + dst_off + swz128(t_tok, 2 * t_seg), xn0);
  sts128_v(sbase + dst_off + swz128(t_tok, 2 * t_seg + 1), xn1);
}

// -----------------------------------------------------------------------------
// Flattened L^2 K/V (+ optional Q/G/Bias/Bias^T) Projection Kernel
//   64 tokens/CTA (4 warps x 16 tokens), 128 threads, MINB=4, 0 B spills.
//   At L=200: 40,000 / 64 = 625 CTAs (vs 800 padded = -21.875% scheduled rows!).
//   Writes compact [H, L, L, 32] in attention frame.
// -----------------------------------------------------------------------------
struct KvbProjParams {
  const bf* x;           // [T, 128] module frame
  const bf* wp_f1;       // [520, 128]
  const float* bvec_f1;  // [520] F32
  const uint8_t* mask;   // [L] nullable (seq_mask_u8)
  bf* q_out;             // [H, L, L, 32] nullable (EMIT_QG=true)
  bf* k_out;             // [H, L, L, 32]
  bf* v_out;             // [H, L, L, 32]
  bf* g_out;             // [T, 128] nullable (EMIT_QG=true)
  bf* bias_out;          // [H, L, L] nullable
  bf* bias_t_out;        // [H, L, L] nullable
  bf* bias_pad_out;      // [H, L, L_b] nullable (inline 16B-aligned bias copy!)
  float* stats;          // [T, 2] attention frame nullable
  size_t T;
  int L, transposed, L_b;
  float eps;
};

static constexpr int kKvbWBytes = 32 * 256;                        // 8,192 B
static constexpr int kKvbXnBytes = 128 * 256;                      // 32,768 B (128 tok x 128 BF16)
static constexpr int kKvbSmemBytes = 2 * kKvbWBytes + kKvbXnBytes + 520 * 4;  // 51,232 B (2 CTAs/SM <= 99 KiB!)

template <bool EMIT_QG, bool EMIT_BIAS, bool EMIT_BIAS_T>
__global__ void __launch_bounds__(256, 2)
tc2_ta_oc_kvb_proj_kernel(const KvbProjParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  const uint32_t s_xn = sb + 2 * kKvbWBytes;
  float* bv = reinterpret_cast<float*>(smem_raw + 2 * kKvbWBytes + kKvbXnBytes);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;

  int any_live = 1;
  if constexpr (EMIT_BIAS || EMIT_BIAS_T) {
    if (p.mask != nullptr) {
      int found = 0;
      for (int i = tid; i < p.L; i += 256) {
        if (__ldg(p.mask + i) != 0) found = 1;
      }
      any_live = __syncthreads_or(found);
    }
  }
  if ((size_t)blockIdx.x * 128u >= p.T) return;
  for (int i = tid; i < 520; i += 256) bv[i] = p.bvec_f1[i];

  auto issue_w32 = [&](int blk, int buf) {
    const uint32_t dst = sb + (uint32_t)buf * kKvbWBytes;
    const int row0 = blk * 32;
    const int nrows = (blk == 16) ? 8 : 32;
    const int tot = nrows * 16;
    for (int i = tid; i < tot; i += 256) {
      const int r = i >> 4, c = i & 15;
      cp_async16_nb(dst + w32_off(r, c), p.wp_f1 + (size_t)(row0 + r) * 128 + c * 8);
    }
    cp_async_commit();
  };

  constexpr int kFirstBlk = EMIT_QG ? 0 : 4;
  constexpr int kEndBlk = EMIT_QG ? 16 : 12;
  issue_w32(kFirstBlk, 0);

  const unsigned L = (unsigned)p.L;
  const size_t LL = (size_t)L * L;
  const size_t t0 = (size_t)blockIdx.x * 128u + (size_t)warp * 16u;

  // Compute exact FP32 LN -> store XN[64, 128] in SMEM (eliminates 32 live regs of a[8][4]!)
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int lr = warp * 16 + g8 + 8 * hh;
    const size_t tk = t0 + g8 + 8 * hh;
    const bool v = tk < p.T;
    const unsigned arow = v ? (unsigned)(tk / L) : 0u;
    const unsigned bcol = v ? (unsigned)(tk - (size_t)arow * L) : 0u;
    const size_t src = p.transposed ? ((size_t)bcol * L + arow) : (v ? tk : 0);
    const bool load_x = v && (!p.mask || (__ldg(p.mask + arow) && __ldg(p.mask + bcol)));
    uint4 u[4];
    float s = 0.f;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      u[kb] = load_x ? ldg128(p.x + src * 128 + 32 * kb + 8 * q4) : make_uint4(0u, 0u, 0u, 0u);
      s += (bf16lo(u[kb].x) + bf16hi(u[kb].x)) + (bf16lo(u[kb].y) + bf16hi(u[kb].y))
         + (bf16lo(u[kb].z) + bf16hi(u[kb].z)) + (bf16lo(u[kb].w) + bf16hi(u[kb].w));
    }
    const float mean = quad_sum(s) * (1.f / 128.f);
    float var = 0.f;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      float d;
      d = bf16lo(u[kb].x) - mean; var = fmaf(d, d, var);
      d = bf16hi(u[kb].x) - mean; var = fmaf(d, d, var);
      d = bf16lo(u[kb].y) - mean; var = fmaf(d, d, var);
      d = bf16hi(u[kb].y) - mean; var = fmaf(d, d, var);
      d = bf16lo(u[kb].z) - mean; var = fmaf(d, d, var);
      d = bf16hi(u[kb].z) - mean; var = fmaf(d, d, var);
      d = bf16lo(u[kb].w) - mean; var = fmaf(d, d, var);
      d = bf16hi(u[kb].w) - mean; var = fmaf(d, d, var);
    }
    const float rstd = rsqrtf(quad_sum(var) * (1.f / 128.f) + p.eps);
    if (q4 == 0 && v && p.stats != nullptr) {
      *reinterpret_cast<float2*>(p.stats + 2 * tk) = make_float2(mean, rstd);
    }
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint4 xn;
      xn.x = pack_bf16((bf16lo(u[kb].x) - mean) * rstd, (bf16hi(u[kb].x) - mean) * rstd);
      xn.y = pack_bf16((bf16lo(u[kb].y) - mean) * rstd, (bf16hi(u[kb].y) - mean) * rstd);
      xn.z = pack_bf16((bf16lo(u[kb].z) - mean) * rstd, (bf16hi(u[kb].z) - mean) * rstd);
      xn.w = pack_bf16((bf16lo(u[kb].w) - mean) * rstd, (bf16hi(u[kb].w) - mean) * rstd);
      sts128_v(s_xn + (uint32_t)lr * 256u + (uint32_t)(4 * kb + q4) * 16u, xn);
    }
  }

#pragma unroll 1
  for (int blk = kFirstBlk; blk < kEndBlk; ++blk) {
    const int buf = (blk - kFirstBlk) & 1;
    cp_async_wait<0>();
    __syncthreads();
    if (blk + 1 < kEndBlk) issue_w32(blk + 1, buf ^ 1);
    else if (EMIT_BIAS || EMIT_BIAS_T) issue_w32(16, buf ^ 1);
    const uint32_t wbase = sb + (uint32_t)buf * kKvbWBytes;
    float acc[4][4];
    const float4 b0 = *reinterpret_cast<const float4*>(bv + 32 * blk + 8 * q4);
    const float4 b1 = *reinterpret_cast<const float4*>(bv + 32 * blk + 8 * q4 + 4);
    acc[0][0] = acc[0][2] = b0.x; acc[0][1] = acc[0][3] = b0.y;
    acc[1][0] = acc[1][2] = b0.z; acc[1][1] = acc[1][3] = b0.w;
    acc[2][0] = acc[2][2] = b1.x; acc[2][1] = acc[2][3] = b1.y;
    acc[3][0] = acc[3][2] = b1.z; acc[3][1] = acc[3][3] = b1.w;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 u0 = lds128_v(s_xn + (uint32_t)(warp * 16 + g8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
      const uint4 u1 = lds128_v(s_xn + (uint32_t)(warp * 16 + g8 + 8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
      const uint32_t a0[4] = {u0.x, u1.x, u0.y, u1.y};
      const uint32_t a1[4] = {u0.z, u1.z, u0.w, u1.w};
      const uint32_t wb = w32_off(g8, 4 * kb + q4);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint4 bc = lds128_v(wbase + wb + nt * 8 * 256);
        mma16816(acc[nt], a0, bc.x, bc.y);
        mma16816(acc[nt], a1, bc.z, bc.w);
      }
    }
    const int grp = blk >> 2;
    const int hi = blk & 3;
    bf* dst_base = (grp == 0) ? p.q_out : ((grp == 1) ? p.k_out : ((grp == 2) ? p.v_out : p.g_out));
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const size_t tk = t0 + g8 + 8 * hh;
      if (tk < p.T) {
        uint4 v;
        v.x = pack_bf16(acc[0][2 * hh], acc[0][2 * hh + 1]);
        v.y = pack_bf16(acc[1][2 * hh], acc[1][2 * hh + 1]);
        v.z = pack_bf16(acc[2][2 * hh], acc[2][2 * hh + 1]);
        v.w = pack_bf16(acc[3][2 * hh], acc[3][2 * hh + 1]);
        if (grp == 3) {
          stg128(dst_base + tk * 128u + hi * 32 + 8 * q4, v);
        } else {
          stg128(dst_base + ((size_t)hi * LL + tk) * 32u + 8 * q4, v);
        }
      }
    }
  }

  if constexpr (EMIT_BIAS || EMIT_BIAS_T) {
    cp_async_wait<0>();
    __syncthreads();
    const int buf = (kEndBlk - kFirstBlk) & 1;
    const uint32_t wbase = sb + (uint32_t)buf * kKvbWBytes;
    float acc[4];
    acc[0] = acc[2] = bv[512 + 2 * q4];
    acc[1] = acc[3] = bv[512 + 2 * q4 + 1];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 u0 = lds128_v(s_xn + (uint32_t)(warp * 16 + g8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
      const uint4 u1 = lds128_v(s_xn + (uint32_t)(warp * 16 + g8 + 8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
      const uint32_t a0[4] = {u0.x, u1.x, u0.y, u1.y};
      const uint32_t a1[4] = {u0.z, u1.z, u0.w, u1.w};
      const uint4 b = lds128_v(wbase + w32_off(g8, 4 * kb + q4));
      mma16816(acc, a0, b.x, b.y);
      mma16816(acc, a1, b.z, b.w);
    }
    if (q4 < 2) {
      const bf neg = __float2bfloat16_rn(kBf16Min);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const size_t tk = t0 + g8 + 8 * hh;
        if (tk < p.T) {
          const unsigned arow = (unsigned)(tk / L);
          const unsigned bcol = (unsigned)(tk - (size_t)arow * L);
          const bool keep = (p.mask == nullptr) || (__ldg(p.mask + bcol) != 0) || (bcol == 0 && any_live == 0);
          const size_t rem = (size_t)arow * L + bcol;
          const size_t rem_t = (size_t)bcol * L + arow;
          const bf b0 = keep ? __float2bfloat16_rn(acc[2 * hh]) : neg;
          const bf b1 = keep ? __float2bfloat16_rn(acc[2 * hh + 1]) : neg;
          if constexpr (EMIT_BIAS) {
            p.bias_out[(size_t)(2 * q4) * LL + rem] = b0;
            p.bias_out[(size_t)(2 * q4 + 1) * LL + rem] = b1;
          }
          if constexpr (EMIT_BIAS_T) {
            asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(p.bias_t_out + (size_t)(2 * q4) * LL + rem_t), "h"(*reinterpret_cast<const uint16_t*>(&b0)) : "memory");
            asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(p.bias_t_out + (size_t)(2 * q4 + 1) * LL + rem_t), "h"(*reinterpret_cast<const uint16_t*>(&b1)) : "memory");
          }
        }
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Blackwell 42 KiB 2 CTA/SM Fused Forward Kernel (BN=16, 4 heads, 256 thr):
//   On-chip: LN(Z) -> Q, G -> FlashAttn (streaming compact K16/V16 from L2)
//         -> sigmoid(G)*O -> Wo -> bo -> exact keep_u8 dropout -> res -> Z_out
//         -> optional save O/LSE (for TAPE_KVO) -> optional bias_out_opt seam!
// -----------------------------------------------------------------------------
struct FusedFwd42Params {
  const bf* x;
  const bf* k;                // [H, L, L, 32]
  const bf* v;                // [H, L, L, 32]
  const bf* bias;             // [H, L, L]
  const bf* wp_f1;            // [520, 128]
  const float* bvec_f1;       // [520] F32
  const bf* wo;               // [128, 128]
  const bf* bo_bf16;          // [128] BF16
  const uint8_t* seq_mask;    // [L] nullable
  const uint8_t* keep_u8;     // [L, 128] nullable
  const float* kr_ptr;        // device scalar nullable
  bf* out;                    // [T, 128]
  bf* o_save;                 // [H, L, L, 32] nullable
  float* lse_save;            // [H, L, L] nullable
  bf* bias_out_opt;           // [H, L, L] nullable
  const float* ln_gamma_next; // [128] F32 nullable
  const float* ln_beta_next;  // [128] F32 nullable
  const bf* w_bias_next;      // [4, 128] BF16 nullable
  float eps;
  float eps_next;
  int L;
  int transposed;
  int add_res;
  int bias_out_transposed;
  int any_live;
};

// Shared helper: emit producer bias_out_opt directly from Z_out[32, 128] in SMEM.
TC2_OC_DEVI void emit_bias_out_from_smem(
    uint8_t* smem_raw, uint32_t z_off, const FusedFwd42Params& p,
    int row_abs, int q0, int any_live, int tid) {
  const int L = p.L;
  const size_t LL = (size_t)L * L;
  const int t_tok = tid >> 3, t_seg = tid & 7;
  const int q_abs = q0 + t_tok;
  const uint32_t sbase = smem_u32(smem_raw);
  const uint4 u0 = lds128_v(sbase + z_off + swz128(t_tok, 2 * t_seg));
  const uint4 u1 = lds128_v(sbase + z_off + swz128(t_tok, 2 * t_seg + 1));
  const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
  float vals[16];
  float sum = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    vals[2 * e]     = bf16lo(w[e]);
    vals[2 * e + 1] = bf16hi(w[e]);
    sum += vals[2 * e] + vals[2 * e + 1];
  }
  const float mean = oct_sum(sum) * (1.f / 128.f);
  float var = 0.f;
#pragma unroll
  for (int e = 0; e < 16; ++e) {
    const float d = vals[e] - mean;
    var = fmaf(d, d, var);
  }
  const float rstd = rsqrtf(oct_sum(var) * (1.f / 128.f) + p.eps_next);
  const int c0 = t_seg * 16;
  float dots[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int seg = 0; seg < 4; ++seg) {
    const int c = c0 + seg * 4;
    const float4 gn = __ldg(reinterpret_cast<const float4*>(p.ln_gamma_next + c));
    const float4 bn = __ldg(reinterpret_cast<const float4*>(p.ln_beta_next + c));
    const float xn0 = __bfloat162float(__float2bfloat16_rn((vals[seg * 4 + 0] - mean) * rstd));
    const float xn1 = __bfloat162float(__float2bfloat16_rn((vals[seg * 4 + 1] - mean) * rstd));
    const float xn2 = __bfloat162float(__float2bfloat16_rn((vals[seg * 4 + 2] - mean) * rstd));
    const float xn3 = __bfloat162float(__float2bfloat16_rn((vals[seg * 4 + 3] - mean) * rstd));
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint2 wb = __ldg(reinterpret_cast<const uint2*>(p.w_bias_next + h * 128 + c));
      const float w0 = bf16lo(wb.x), w1 = bf16hi(wb.x), w2 = bf16lo(wb.y), w3 = bf16hi(wb.y);
      const float wf0 = __bfloat162float(__float2bfloat16_rn(gn.x * w0));
      const float wf1 = __bfloat162float(__float2bfloat16_rn(gn.y * w1));
      const float wf2 = __bfloat162float(__float2bfloat16_rn(gn.z * w2));
      const float wf3 = __bfloat162float(__float2bfloat16_rn(gn.w * w3));
      dots[h] = fmaf(bn.x, w0, fmaf(bn.y, w1, fmaf(bn.z, w2, fmaf(bn.w, w3,
                fmaf(xn0, wf0, fmaf(xn1, wf1, fmaf(xn2, wf2, fmaf(xn3, wf3, dots[h]))))))));
    }
  }
#pragma unroll
  for (int h = 0; h < 4; ++h) dots[h] = oct_sum(dots[h]);
  if (t_seg == 0 && row_abs < L && q_abs < L) {
    const int a_mod = p.transposed ? q_abs : row_abs;
    const int b_mod = p.transposed ? row_abs : q_abs;
    const int dst_r = p.bias_out_transposed ? b_mod : a_mod;
    const int dst_c = p.bias_out_transposed ? a_mod : b_mod;
    const bool keep_next = (p.seq_mask == nullptr) || (__ldg(p.seq_mask + dst_c) != 0) ||
                           (dst_c == 0 && any_live == 0);
    const size_t dst = (size_t)dst_r * L + dst_c;
    const bf neg = __float2bfloat16_rn(kBf16Min);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      p.bias_out_opt[(size_t)h * LL + dst] = keep_next ? __float2bfloat16_rn(dots[h]) : neg;
    }
  }
}

// Single BN=16 FlashAttn step (1 head/warp, 16 queries/warp, 16 keys/step).
template <bool MK>
TC2_OC_DEVI void fa16_step(
    const uint32_t (&qa)[2][4], uint32_t kbase, uint32_t bb,
    uint32_t kbm, int lane, int qh,
    float (&acc)[4][4], float (&m)[2], float (&l)[2]) {
  const int g8 = lane >> 2, q4 = lane & 3;
  float sacc[2][4];
  sacc[0][0] = sacc[0][1] = sacc[0][2] = sacc[0][3] = 0.f;
  sacc[1][0] = sacc[1][1] = sacc[1][2] = sacc[1][3] = 0.f;
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    uint32_t kb[4];
    ldsm_x4(kb, kbase + swz32(8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
    mma16816(sacc[0], qa[ks], kb[0], kb[1]);
    mma16816(sacc[1], qa[ks], kb[2], kb[3]);
  }
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const uint32_t u0 = lds32_v(bb + swz16(qh * 16 + g8, nt) + q4 * 4);
    const uint32_t u1 = lds32_v(bb + swz16(qh * 16 + g8 + 8, nt) + q4 * 4);
    sacc[nt][0] = fmaf(sacc[nt][0], kScl32, bf16lo(u0) * kLog2E);
    sacc[nt][1] = fmaf(sacc[nt][1], kScl32, bf16hi(u0) * kLog2E);
    sacc[nt][2] = fmaf(sacc[nt][2], kScl32, bf16lo(u1) * kLog2E);
    sacc[nt][3] = fmaf(sacc[nt][3], kScl32, bf16hi(u1) * kLog2E);
  }
  float alpha[2];
  uint32_t pa[4];
  tc2_ta_oc_core::online_softmax_apply_16x16<MK>(sacc, kbm, q4, m, l, alpha, pa);
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    acc[nt][0] *= alpha[0]; acc[nt][1] *= alpha[0];
    acc[nt][2] *= alpha[1]; acc[nt][3] *= alpha[1];
  }
  const uint32_t vbase = kbase + 1024u;
#pragma unroll
  for (int np = 0; np < 2; ++np) {
    uint32_t vb[4];
    ldsm_x4_t(vb, vbase + swz32(8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
    mma16816(acc[2 * np], pa, vb[0], vb[1]);
    mma16816(acc[2 * np + 1], pa, vb[2], vb[3]);
  }
}

// Compute 1 head (32 cols) of Q or G using lds128_ro (exact K-order matching f1_woff!).
TC2_OC_DEVI void proj_w32_head_lds128(
    uint32_t xn_base, uint32_t wbase, const uint32_t (&wb_reg)[4],
    float b0, float b1, int qh, int g8, int q4, float (&ac)[4]) {
  ac[0] = ac[2] = b0;
  ac[1] = ac[3] = b1;
  uint32_t a0[4], a1[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const uint4 bc = lds128_v(wbase + wb_reg[kb]);
    const uint4 u0 = lds128_v(xn_base + swz128(qh * 16 + g8, 4 * kb + q4));
    const uint4 u1 = lds128_v(xn_base + swz128(qh * 16 + g8 + 8, 4 * kb + q4));
    a0[0] = u0.x; a0[1] = u1.x; a0[2] = u0.y; a0[3] = u1.y;
    a1[0] = u0.z; a1[1] = u1.z; a1[2] = u0.w; a1[3] = u1.w;
    mma16816(ac, a0, bc.x, bc.y);
    mma16816(ac, a1, bc.z, bc.w);
  }
}

template <int R, bool DROP, bool Q_TAIL, bool K_TAIL>
__global__ void __launch_bounds__(256, 2)
tc2_ta_oc_fwd_fused42_kernel(const FusedFwd42Params p) {
  static_assert(R == 1 || R == 2, "R must be 1 or 2");
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  constexpr uint32_t s_kv = (uint32_t)kFused42OffKV;
  constexpr uint32_t s_z  = (uint32_t)kFused42OffZ;
  constexpr uint32_t s_b  = (uint32_t)kFused42OffB;
  constexpr uint32_t s_o  = (uint32_t)kFused42OffOut;
  float* bv_q = reinterpret_cast<float*>(smem_raw + kFused42OffCtrl);
  float* bv_g = reinterpret_cast<float*>(smem_raw + kFused42OffCtrl + 512);
  float* bo_s = reinterpret_cast<float*>(smem_raw + kFused42OffCtrl + 1024);
  uint8_t* rl_s = reinterpret_cast<uint8_t*>(smem_raw + kFused42OffCtrl + 1536);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, q4 = lane & 3;
  const int qh = warp >> 2;  // 0 or 1
  const int hd = warp & 3;   // 0..3

  const int L = p.L;
  const size_t LL = (size_t)L * L;
  const int qt = blockIdx.x;
  const int row0 = blockIdx.y * R;
  const int q0 = qt * 32;
  const int NJ_FULL = L >> 4;
  const int NJ = K_TAIL ? ((L + 15) >> 4) : NJ_FULL;

  if (tid < 128) {
    bv_q[tid] = p.bvec_f1[tid];
    bv_g[tid] = p.bvec_f1[384 + tid];
    bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
  }
  int any_live = p.any_live;
  if (p.bias_out_opt != nullptr && p.seq_mask != nullptr && any_live < 0) {
    int found = 0;
    for (int i = tid; i < L; i += 256) {
      if (__ldg(p.seq_mask + i) != 0) found = 1;
    }
    any_live = __syncthreads_or(found);
  }
  if (any_live < 0) any_live = 1;

  if (tid < R * 32) {
    const int rr = tid >> 5, qq = tid & 31;
    const int ar = row0 + rr, aq = q0 + qq;
    const bool inb = (!Q_TAIL || (ar < L && aq < L));
    const bool ok = inb && (!p.seq_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + aq) != 0));
    rl_s[tid] = ok ? 1u : 0u;
  }

  auto issue_w32 = [&](const bf* w_src, int buf) {
    const uint32_t dst = sbase + s_kv + (uint32_t)buf * 8192u;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + 256 * i;
      const int r = idx >> 4, c = idx & 15;
      cp_async16_nb(dst + w32_off(r, c), w_src + (size_t)r * 128 + c * 8);
    }
    cp_async_commit();
  };
  auto issue_wo32 = [&](int oc, int buf) {
    const uint32_t dst = sbase + s_kv + (uint32_t)buf * 8192u;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + 256 * i;
      const int r = idx >> 4, c = idx & 15;
      cp_async16_nb(dst + w32_off(r, c), p.wo + (size_t)f1_channel(oc * 32 + r) * 128 + c * 8);
    }
    cp_async_commit();
  };

  // Phase 0: Load Z_in into SMEM and compute exact FP32 LN -> XN
#pragma unroll
  for (int rr = 0; rr < R; ++rr) {
    const uint32_t dst_off = (R == 1) ? s_z : ((rr == 0) ? s_z : s_o);
    const int ar = row0 + rr;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + 256 * i;
      const int tok = idx >> 4, c16 = idx & 15;
      const int aq = q0 + tok;
      const bool live = (!Q_TAIL || (ar < L && aq < L)) &&
                        (!p.seq_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + aq) != 0));
      const size_t drow = p.transposed ? ((size_t)aq * L + ar) : ((size_t)ar * L + aq);
      cp_async16(sbase + dst_off + swz128(tok, c16), live ? (p.x + drow * 128 + c16 * 8) : p.x,
                 live ? 16u : 0u);
    }
  }
  cp_async_commit();
  issue_w32(p.wp_f1 + 384 * 128, 0);
  cp_async_wait<1>();
  __syncthreads();

  if constexpr (R == 1) {
    // Keep Z_in in s_z (zero L2 reload for residual!), write XN -> s_o.
    ln32_inplace_to(smem_raw, kFused42OffZ, kFused42OffOut, rl_s, 0, p.eps, tid);
  } else {
    // R == 2: normalize row 0 in s_z, row 1 in s_o (Z_in reloaded from L2 when add_res=1).
    ln32_inplace_to(smem_raw, kFused42OffZ, kFused42OffZ, rl_s, 0, p.eps, tid);
    ln32_inplace_to(smem_raw, kFused42OffOut, kFused42OffOut, rl_s, 32, p.eps, tid);
  }

  // Phase 1: Project G and Q on-chip
  uint32_t wb_reg[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb_reg[kb] = w32_off(g8 + 8 * hd, 4 * kb + q4);

  uint32_t g00 = 0u, g01 = 0u, g10 = 0u, g11 = 0u, g20 = 0u, g21 = 0u, g30 = 0u, g31 = 0u;
  uint32_t h00 = 0u, h01 = 0u, h10 = 0u, h11 = 0u, h20 = 0u, h21 = 0u, h30 = 0u, h31 = 0u;
  auto store_g = [&](int rr, int hi, uint32_t v0, uint32_t v1) {
    if (rr == 0) {
      switch (hi) {
        case 0: g00 = v0; g01 = v1; break;
        case 1: g10 = v0; g11 = v1; break;
        case 2: g20 = v0; g21 = v1; break;
        default: g30 = v0; g31 = v1; break;
      }
    } else {
      switch (hi) {
        case 0: h00 = v0; h01 = v1; break;
        case 1: h10 = v0; h11 = v1; break;
        case 2: h20 = v0; h21 = v1; break;
        default: h30 = v0; h31 = v1; break;
      }
    }
  };
#pragma unroll 1
  for (int h_idx = 0; h_idx < 4; ++h_idx) {
    const int buf = h_idx & 1;
    cp_async_wait<0>();
    __syncthreads();
    const bf* wn = (h_idx < 3) ? (p.wp_f1 + (384 + (h_idx + 1) * 32) * 128) : (p.wp_f1 + 0);
    issue_w32(wn, buf ^ 1);
    const uint32_t wbase = sbase + s_kv + (uint32_t)buf * 8192u;
    const float b0 = bv_g[h_idx * 32 + 8 * q4 + 2 * hd];
    const float b1 = bv_g[h_idx * 32 + 8 * q4 + 2 * hd + 1];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
      const uint32_t xn_base = sbase + ((R == 1 || rr == 1) ? s_o : s_z);
      float ac[4];
      proj_w32_head_lds128(xn_base, wbase, wb_reg, b0, b1, qh, g8, q4, ac);
      store_g(rr, h_idx, pack_bf16(ac[0], ac[1]), pack_bf16(ac[2], ac[3]));
    }
  }

  // 1b) Q heads 0..3 -> s_b (R=1) or s_b + q1_tmp (R=2) -> qa_reg[R][2][4]
  uint32_t qa[R][2][4];
  if constexpr (R == 1) {
#pragma unroll 1
    for (int h_idx = 0; h_idx < 4; ++h_idx) {
      const int buf = h_idx & 1;
      cp_async_wait<0>();
      __syncthreads();
      if (h_idx < 3) issue_w32(p.wp_f1 + (h_idx + 1) * 32 * 128, buf ^ 1);
      const uint32_t wbase = sbase + s_kv + (uint32_t)buf * 8192u;
      const float b0 = bv_q[h_idx * 32 + 8 * q4 + 2 * hd];
      const float b1 = bv_q[h_idx * 32 + 8 * q4 + 2 * hd + 1];
      float ac[4];
      proj_w32_head_lds128(sbase + s_o, wbase, wb_reg, b0, b1, qh, g8, q4, ac);
      const uint32_t qoff = kFused42OffB + (uint32_t)(qh * 4 + h_idx) * 1024u;
      sts32_v(sbase + qoff + swz32(g8, q4) + hd * 4, pack_bf16(ac[0], ac[1]));
      sts32_v(sbase + qoff + swz32(g8 + 8, q4) + hd * 4, pack_bf16(ac[2], ac[3]));
    }
    __syncthreads();
    // Overwrite dead XN in s_o with G[32, 128]
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 0) * 1024u + swz32(g8, q4) + hd * 4, g00);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 0) * 1024u + swz32(g8 + 8, q4) + hd * 4, g01);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 1) * 1024u + swz32(g8, q4) + hd * 4, g10);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 1) * 1024u + swz32(g8 + 8, q4) + hd * 4, g11);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 2) * 1024u + swz32(g8, q4) + hd * 4, g20);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 2) * 1024u + swz32(g8 + 8, q4) + hd * 4, g21);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 3) * 1024u + swz32(g8, q4) + hd * 4, g30);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 3) * 1024u + swz32(g8 + 8, q4) + hd * 4, g31);
    const int qrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const uint32_t qbase = sbase + s_b + (uint32_t)(qh * 4 + hd) * 1024u;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm_x4(qa[0][ks], qbase + swz32(qrow, 2 * ks + (lane >> 4)));
    __syncthreads();
  } else {
    uint32_t q100 = 0u, q101 = 0u, q110 = 0u, q111 = 0u, q120 = 0u, q121 = 0u, q130 = 0u, q131 = 0u;
    auto store_q1 = [&](int hi, uint32_t v0, uint32_t v1) {
      switch (hi) {
        case 0: q100 = v0; q101 = v1; break;
        case 1: q110 = v0; q111 = v1; break;
        case 2: q120 = v0; q121 = v1; break;
        default: q130 = v0; q131 = v1; break;
      }
    };
#pragma unroll 1
    for (int h_idx = 0; h_idx < 4; ++h_idx) {
      const int buf = h_idx & 1;
      cp_async_wait<0>();
      __syncthreads();
      if (h_idx < 3) issue_w32(p.wp_f1 + (h_idx + 1) * 32 * 128, buf ^ 1);
      const uint32_t wbase = sbase + s_kv + (uint32_t)buf * 8192u;
      const float b0 = bv_q[h_idx * 32 + 8 * q4 + 2 * hd];
      const float b1 = bv_q[h_idx * 32 + 8 * q4 + 2 * hd + 1];
      float ac0[4], ac1[4];
      proj_w32_head_lds128(sbase + s_z, wbase, wb_reg, b0, b1, qh, g8, q4, ac0);
      proj_w32_head_lds128(sbase + s_o, wbase, wb_reg, b0, b1, qh, g8, q4, ac1);
      const uint32_t qoff = kFused42OffB + (uint32_t)(qh * 4 + h_idx) * 1024u;
      sts32_v(sbase + qoff + swz32(g8, q4) + hd * 4, pack_bf16(ac0[0], ac0[1]));
      sts32_v(sbase + qoff + swz32(g8 + 8, q4) + hd * 4, pack_bf16(ac0[2], ac0[3]));
      store_q1(h_idx, pack_bf16(ac1[0], ac1[1]), pack_bf16(ac1[2], ac1[3]));
    }
    __syncthreads();
    const int qrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const uint32_t qbase = sbase + s_b + (uint32_t)(qh * 4 + hd) * 1024u;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm_x4(qa[0][ks], qbase + swz32(qrow, 2 * ks + (lane >> 4)));
    // Write G[r=0]->s_z, G[r=1]->s_o (XN dead for both rows!)
    sts32_v(sbase + kFused42OffZ + (uint32_t)(qh * 4 + 0) * 1024u + swz32(g8, q4) + hd * 4, g00);
    sts32_v(sbase + kFused42OffZ + (uint32_t)(qh * 4 + 0) * 1024u + swz32(g8 + 8, q4) + hd * 4, g01);
    sts32_v(sbase + kFused42OffZ + (uint32_t)(qh * 4 + 1) * 1024u + swz32(g8, q4) + hd * 4, g10);
    sts32_v(sbase + kFused42OffZ + (uint32_t)(qh * 4 + 1) * 1024u + swz32(g8 + 8, q4) + hd * 4, g11);
    sts32_v(sbase + kFused42OffZ + (uint32_t)(qh * 4 + 2) * 1024u + swz32(g8, q4) + hd * 4, g20);
    sts32_v(sbase + kFused42OffZ + (uint32_t)(qh * 4 + 2) * 1024u + swz32(g8 + 8, q4) + hd * 4, g21);
    sts32_v(sbase + kFused42OffZ + (uint32_t)(qh * 4 + 3) * 1024u + swz32(g8, q4) + hd * 4, g30);
    sts32_v(sbase + kFused42OffZ + (uint32_t)(qh * 4 + 3) * 1024u + swz32(g8 + 8, q4) + hd * 4, g31);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 0) * 1024u + swz32(g8, q4) + hd * 4, h00);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 0) * 1024u + swz32(g8 + 8, q4) + hd * 4, h01);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 1) * 1024u + swz32(g8, q4) + hd * 4, h10);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 1) * 1024u + swz32(g8 + 8, q4) + hd * 4, h11);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 2) * 1024u + swz32(g8, q4) + hd * 4, h20);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 2) * 1024u + swz32(g8 + 8, q4) + hd * 4, h21);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 3) * 1024u + swz32(g8, q4) + hd * 4, h30);
    sts32_v(sbase + kFused42OffOut + (uint32_t)(qh * 4 + 3) * 1024u + swz32(g8 + 8, q4) + hd * 4, h31);
    __syncthreads();
    sts32_v(sbase + kFused42OffB + (uint32_t)(qh * 4 + 0) * 1024u + swz32(g8, q4) + hd * 4, q100);
    sts32_v(sbase + kFused42OffB + (uint32_t)(qh * 4 + 0) * 1024u + swz32(g8 + 8, q4) + hd * 4, q101);
    sts32_v(sbase + kFused42OffB + (uint32_t)(qh * 4 + 1) * 1024u + swz32(g8, q4) + hd * 4, q110);
    sts32_v(sbase + kFused42OffB + (uint32_t)(qh * 4 + 1) * 1024u + swz32(g8 + 8, q4) + hd * 4, q111);
    sts32_v(sbase + kFused42OffB + (uint32_t)(qh * 4 + 2) * 1024u + swz32(g8, q4) + hd * 4, q120);
    sts32_v(sbase + kFused42OffB + (uint32_t)(qh * 4 + 2) * 1024u + swz32(g8 + 8, q4) + hd * 4, q121);
    sts32_v(sbase + kFused42OffB + (uint32_t)(qh * 4 + 3) * 1024u + swz32(g8, q4) + hd * 4, q130);
    sts32_v(sbase + kFused42OffB + (uint32_t)(qh * 4 + 3) * 1024u + swz32(g8 + 8, q4) + hd * 4, q131);
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm_x4(qa[1][ks], qbase + swz32(qrow, 2 * ks + (lane >> 4)));
    __syncthreads();
  }

  // Phase 2: FlashAttn streaming K16/V16 (double-buffered 16 KiB) + bias (double-buffered 8 KiB)
  // For R=2, loop r=0..1 sharing bias[8 KiB] per j-step (2x fewer bias reads!).
  const bf* k_my = p.k + (size_t)hd * LL * 32u + (size_t)row0 * L * 32u;
  const bf* v_my = p.v + (size_t)hd * LL * 32u + (size_t)row0 * L * 32u;
  const bf* b_my = p.bias + (size_t)hd * LL + (size_t)q0 * L;
  const bool kv_is_v = (qh == 1);  // qh=0 loads K[16,32], qh=1 loads V[16,32] (64 uint4 / 32 lanes = 2 each)

  auto issue_fa_stage = [&](int s, int st) {
    constexpr int NS = R * 1;
    (void)NS;
    const int j = s / R, rr = s - j * R;
    if (j < NJ) {
      const bool k_check = K_TAIL && (j >= NJ_FULL);
      const bool r_live = !Q_TAIL || (row0 + rr < L);
      const bf* kv_src_base = kv_is_v ? (v_my + (size_t)rr * L * 32u) : (k_my + (size_t)rr * L * 32u);
      const uint32_t kv_dst_base = sbase + s_kv + (uint32_t)st * 8192u + (uint32_t)hd * 2048u + (kv_is_v ? 1024u : 0u);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = lane + 32 * i;
        const int tok = c >> 2, g = c & 3;
        const int k_idx = j * 16 + tok;
        if constexpr (!Q_TAIL && !K_TAIL) {
          cp_async16_nb(kv_dst_base + swz32(tok, g), kv_src_base + (size_t)k_idx * 32u + g * 8);
        } else {
          const bool live = r_live && (!k_check || k_idx < L);
          cp_async16(kv_dst_base + swz32(tok, g), live ? (kv_src_base + (size_t)k_idx * 32u + g * 8) : kv_src_base,
                     live ? 16u : 0u);
        }
      }
      if (rr == 0) {
        // bias[4 heads, 32 queries, 16 keys] = 256 x 16B = exactly 1 cp.async16 per thread!
        const int bh = tid >> 6;         // 0..3
        const int brem = tid & 63;
        const int bqr = brem >> 1;       // 0..31
        const int bg2 = brem & 1;        // 0..1 (8 BF16 each)
        const uint32_t bdst = sbase + s_b + (uint32_t)(j & 1) * 4096u + (uint32_t)bh * 1024u + swz16(bqr, bg2);
        const bf* bsrc = p.bias + (size_t)bh * LL + (size_t)(q0 + bqr) * L + j * 16 + bg2 * 8;
        if constexpr (!Q_TAIL && !K_TAIL) {
          cp_async16_nb(bdst, bsrc);
        } else {
          const bool qr_live = !Q_TAIL || (q0 + bqr < L);
          const bool kc_live = !k_check || (j * 16 + bg2 * 8 < L);
          const bool live = qr_live && kc_live;
          cp_async16(bdst, live ? bsrc : p.bias, live ? 16u : 0u);
        }
      }
    }
    cp_async_commit();
  };
  (void)b_my;

  const int NS = R * NJ;
  // 2-stage pipeline (1 prefetch before loop)
  if (NS > 0) issue_fa_stage(0, 0);

  float acc[R][4][4], m[R][2], l[R][2];
#pragma unroll
  for (int rr = 0; rr < R; ++rr) {
    m[rr][0] = m[rr][1] = -INFINITY;
    l[rr][0] = l[rr][1] = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[rr][nt][0] = acc[rr][nt][1] = acc[rr][nt][2] = acc[rr][nt][3] = 0.f;
  }

  for (int j = 0; j < NJ_FULL; ++j) {
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
      const int s = j * R + rr;
      cp_async_wait<0>();
      __syncthreads();
      if (s + 1 < NS) issue_fa_stage(s + 1, (s + 1) & 1);
      const uint32_t kbase = sbase + s_kv + (uint32_t)(s & 1) * 8192u + (uint32_t)hd * 2048u;
      const uint32_t bb = sbase + s_b + (uint32_t)(j & 1) * 4096u + (uint32_t)hd * 1024u;
      fa16_step<false>(qa[rr], kbase, bb, 0xffffffffu, lane, qh, acc[rr], m[rr], l[rr]);
    }
  }
  if constexpr (K_TAIL) {
    if (NJ_FULL < NJ) {
      const int j = NJ_FULL;
      const uint32_t kbm = (1u << (L - j * 16)) - 1u;
#pragma unroll
      for (int rr = 0; rr < R; ++rr) {
        const int s = j * R + rr;
        cp_async_wait<0>();
        __syncthreads();
        if (s + 1 < NS) issue_fa_stage(s + 1, (s + 1) & 1);
        const uint32_t kbase = sbase + s_kv + (uint32_t)(s & 1) * 8192u + (uint32_t)hd * 2048u;
        const uint32_t bb = sbase + s_b + (uint32_t)(j & 1) * 4096u + (uint32_t)hd * 1024u;
        fa16_step<true>(qa[rr], kbase, bb, kbm, lane, qh, acc[rr], m[rr], l[rr]);
      }
    }
  }

  // Phase 2 epilogue -> optional save O & LSE, compute O_gated = O * sigmoid(G) -> s_o (and s_z for R=2)
  float inv_kr = 1.f;
  if constexpr (DROP) inv_kr = 1.f / __ldg(p.kr_ptr);

  if constexpr (R == 1) {
    uint32_t og_reg[2][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l[0][hh];
      const unsigned qmask = 0xfu << (threadIdx.x & 28u);
      lt += __shfl_xor_sync(qmask, lt, 1);
      lt += __shfl_xor_sync(qmask, lt, 2);
      const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
      const int qr = qh * 16 + g8 + 8 * hh;
      const int aq = q0 + qr;
      const bool live_tok = rl_s[qr] != 0;
      const bool inb_tok = !Q_TAIL || (row0 < L && aq < L);
      const uint32_t goff = kFused42OffOut + (uint32_t)(qh * 4 + hd) * 1024u;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float o0 = acc[0][nt][2 * hh] * inv;
        const float o1 = acc[0][nt][2 * hh + 1] * inv;
        const uint32_t gv = lds32_v(sbase + goff + swz32(g8 + 8 * hh, nt) + q4 * 4);
        if (p.o_save != nullptr && inb_tok) {
          const bf* ob = p.o_save + ((size_t)hd * LL + (size_t)row0 * L + aq) * 32u + 8 * nt + 2 * q4;
          stg32(const_cast<bf*>(ob), live_tok ? pack_bf16(o0, o1) : 0u);
        }
        og_reg[hh][nt] = live_tok ? pack_bf16(o0 * sigmoid(bf16lo(gv)), o1 * sigmoid(bf16hi(gv))) : 0u;
      }
      if (p.lse_save != nullptr && q4 == 0 && inb_tok) {
        const float mm = (m[0][hh] == -INFINITY) ? 1e38f : m[0][hh];
        p.lse_save[((size_t)hd * L + row0) * L + aq] = live_tok ? (mm + log2f(lt > 0.f ? lt : 1.f)) : 1e38f;
      }
    }
    __syncthreads();
    // Write O_gated into s_o in swz128 layout
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int qr = qh * 16 + g8 + 8 * hh;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        sts32_v(sbase + kFused42OffOut + swz128(qr, hd * 4 + nt) + q4 * 4, og_reg[hh][nt]);
      }
    }
    // Prefetch W_O[oc=0] into s_kv[0]
    issue_wo32(0, 0);
    __syncthreads();

    // Phase 3: O_gated[32, 128] @ W_O^T + bo + drop + res -> s_z (overwriting Z_in per unique thread!)
#pragma unroll 1
    for (int oc = 0; oc < 4; ++oc) {
      const int buf = oc & 1;
      cp_async_wait<0>();
      __syncthreads();
      if (oc < 3) issue_wo32(oc + 1, buf ^ 1);
      const uint32_t wbase = sbase + s_kv + (uint32_t)buf * 8192u;
      const float b0 = bo_s[oc * 32 + 8 * q4 + 2 * hd];
      const float b1 = bo_s[oc * 32 + 8 * q4 + 2 * hd + 1];
      float ac[4];
      proj_w32_head_lds128(sbase + s_o, wbase, wb_reg, b0, b1, qh, g8, q4, ac);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int qr = qh * 16 + g8 + 8 * hh;
        const uint32_t z_addr = kFused42OffZ + swz128(qr, oc * 4 + q4) + hd * 4;
        uint32_t v = 0u;
        if (rl_s[qr] != 0) {
          v = pack_bf16(ac[2 * hh], ac[2 * hh + 1]);
          if constexpr (DROP) {
            const int aq = q0 + qr;
            const int ch = oc * 32 + 8 * q4 + 2 * hd;
            const uint16_t k2 = __ldg(reinterpret_cast<const uint16_t*>(p.keep_u8 + (size_t)aq * 128u + ch));
            v = apply_keep_u16(v, k2, inv_kr);
          }
          if (p.add_res) {
            const uint32_t zr = lds32_v(sbase + z_addr);
            v = add_bf16x2(zr, v);
          }
        }
        sts32_v(sbase + z_addr, v);
      }
    }
    __syncthreads();
    // Coalesced 128-bit dump of Z_out[32, 128] to global p.out
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + 256 * i;
      const int tok = idx >> 4, c16 = idx & 15;
      const int aq = q0 + tok;
      if (!Q_TAIL || (row0 < L && aq < L)) {
        const size_t drow = p.transposed ? ((size_t)aq * L + row0) : ((size_t)row0 * L + aq);
        const uint4 v = lds128_v(sbase + s_z + swz128(tok, c16));
        stg128(p.out + drow * 128u + c16 * 8, v);
      }
    }
    if (p.bias_out_opt != nullptr) {
      emit_bias_out_from_smem(smem_raw, kFused42OffZ, p, row0, q0, any_live, tid);
    }
  } else {
    // R == 2: compute O_gated[r=0] -> s_z and O_gated[r=1] -> s_o, then run W_O ONCE for both rows!
    __syncthreads();  // s_b is now 100% free!
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const uint32_t goff = ((rr == 0) ? kFused42OffZ : kFused42OffOut) + (uint32_t)(qh * 4 + hd) * 1024u;
      const uint32_t dst_off = (rr == 0) ? kFused42OffZ : kFused42OffOut;
      const int ar = row0 + rr;
      uint32_t og_tmp[2][4];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float lt = l[rr][hh];
        const unsigned qmask = 0xfu << (threadIdx.x & 28u);
        lt += __shfl_xor_sync(qmask, lt, 1);
        lt += __shfl_xor_sync(qmask, lt, 2);
        const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
        const int qr = qh * 16 + g8 + 8 * hh;
        const int aq = q0 + qr;
        const bool live_tok = rl_s[rr * 32 + qr] != 0;
        const bool inb_tok = !Q_TAIL || (ar < L && aq < L);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float o0 = acc[rr][nt][2 * hh] * inv;
          const float o1 = acc[rr][nt][2 * hh + 1] * inv;
          const uint32_t gv = lds32_v(sbase + goff + swz32(g8 + 8 * hh, nt) + q4 * 4);
          if (p.o_save != nullptr && inb_tok) {
            bf* ob = p.o_save + ((size_t)hd * LL + (size_t)ar * L + aq) * 32u + 8 * nt + 2 * q4;
            stg32(ob, live_tok ? pack_bf16(o0, o1) : 0u);
          }
          og_tmp[hh][nt] = live_tok ? pack_bf16(o0 * sigmoid(bf16lo(gv)), o1 * sigmoid(bf16hi(gv))) : 0u;
        }
        if (p.lse_save != nullptr && q4 == 0 && inb_tok) {
          const float mm = (m[rr][hh] == -INFINITY) ? 1e38f : m[rr][hh];
          p.lse_save[((size_t)hd * L + ar) * L + aq] = live_tok ? (mm + log2f(lt > 0.f ? lt : 1.f)) : 1e38f;
        }
      }
      __syncthreads();
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int qr = qh * 16 + g8 + 8 * hh;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          sts32_v(sbase + dst_off + swz128(qr, hd * 4 + nt) + q4 * 4, og_tmp[hh][nt]);
        }
      }
    }
    issue_wo32(0, 0);
    __syncthreads();

    // W_O loaded ONCE for both rows! Write directly via s_b staging (8 KiB) for coalesced stg128 + optional bias_out!
    // Wait: process oc=0..3 writing both rows into s_b (4 KiB per row? No, store each row via stg32 directly
    // or stash row 1 in regs and dump row 0 -> s_b, row 1 -> s_b!). Using s_b[0..8K] row-by-row guarantees
    // coalesced stg128 AND exact Z_out in SMEM for bias_out_opt with 0 extra SMEM!
    // Stream r0 directly into free s_b[8 KiB] and r1 into r1_out[8 regs] -> cuts 8 live regs!
    uint32_t r100 = 0u, r101 = 0u, r110 = 0u, r111 = 0u, r120 = 0u, r121 = 0u, r130 = 0u, r131 = 0u;
    auto store_r1 = [&](int oi, int hh, uint32_t v) {
      if (hh == 0) {
        switch (oi) { case 0: r100 = v; break; case 1: r110 = v; break; case 2: r120 = v; break; default: r130 = v; break; }
      } else {
        switch (oi) { case 0: r101 = v; break; case 1: r111 = v; break; case 2: r121 = v; break; default: r131 = v; break; }
      }
    };
#pragma unroll 1
    for (int oc = 0; oc < 4; ++oc) {
      const int buf = oc & 1;
      cp_async_wait<0>();
      __syncthreads();
      if (oc < 3) issue_wo32(oc + 1, buf ^ 1);
      const uint32_t wbase = sbase + s_kv + (uint32_t)buf * 8192u;
      const float b0 = bo_s[oc * 32 + 8 * q4 + 2 * hd];
      const float b1 = bo_s[oc * 32 + 8 * q4 + 2 * hd + 1];
      float ac0[4], ac1[4];
      proj_w32_head_lds128(sbase + s_z, wbase, wb_reg, b0, b1, qh, g8, q4, ac0);
      proj_w32_head_lds128(sbase + s_o, wbase, wb_reg, b0, b1, qh, g8, q4, ac1);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int qr = qh * 16 + g8 + 8 * hh;
        const int aq = q0 + qr;
        const int ch = oc * 32 + 8 * q4 + 2 * hd;
        uint16_t k2 = 0xffffu;
        if constexpr (DROP) {
          if (!Q_TAIL || aq < L) {
            k2 = __ldg(reinterpret_cast<const uint16_t*>(p.keep_u8 + (size_t)aq * 128u + ch));
          }
        }
        uint32_t v0 = 0u, v1 = 0u;
        if (rl_s[qr] != 0) {
          v0 = pack_bf16(ac0[2 * hh], ac0[2 * hh + 1]);
          if constexpr (DROP) v0 = apply_keep_u16(v0, k2, inv_kr);
          if (p.add_res) {
            const size_t drow0 = p.transposed ? ((size_t)aq * L + row0) : ((size_t)row0 * L + aq);
            const uint32_t zr0 = __ldg(reinterpret_cast<const uint32_t*>(p.x + drow0 * 128u + ch));
            v0 = add_bf16x2(zr0, v0);
          }
        }
        if (rl_s[32 + qr] != 0) {
          v1 = pack_bf16(ac1[2 * hh], ac1[2 * hh + 1]);
          if constexpr (DROP) v1 = apply_keep_u16(v1, k2, inv_kr);
          if (p.add_res) {
            const int ar1 = row0 + 1;
            const size_t drow1 = p.transposed ? ((size_t)aq * L + ar1) : ((size_t)ar1 * L + aq);
            const uint32_t zr1 = __ldg(reinterpret_cast<const uint32_t*>(p.x + drow1 * 128u + ch));
            v1 = add_bf16x2(zr1, v1);
          }
        }
        sts32_v(sbase + kFused42OffB + swz128(qr, oc * 4 + q4) + hd * 4, v0);
        store_r1(oc, hh, v1);
      }
    }
    __syncthreads();
    // Row 0 is already in s_b; write row 1 -> s_o (dead!) for coalesced stg128 + optional bias_out!
    sts32_v(sbase + kFused42OffOut + swz128(qh * 16 + g8, 0 * 4 + q4) + hd * 4, r100);
    sts32_v(sbase + kFused42OffOut + swz128(qh * 16 + g8 + 8, 0 * 4 + q4) + hd * 4, r101);
    sts32_v(sbase + kFused42OffOut + swz128(qh * 16 + g8, 1 * 4 + q4) + hd * 4, r110);
    sts32_v(sbase + kFused42OffOut + swz128(qh * 16 + g8 + 8, 1 * 4 + q4) + hd * 4, r111);
    sts32_v(sbase + kFused42OffOut + swz128(qh * 16 + g8, 2 * 4 + q4) + hd * 4, r120);
    sts32_v(sbase + kFused42OffOut + swz128(qh * 16 + g8 + 8, 2 * 4 + q4) + hd * 4, r121);
    sts32_v(sbase + kFused42OffOut + swz128(qh * 16 + g8, 3 * 4 + q4) + hd * 4, r130);
    sts32_v(sbase + kFused42OffOut + swz128(qh * 16 + g8 + 8, 3 * 4 + q4) + hd * 4, r131);
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int ar = row0 + rr;
      if (Q_TAIL && ar >= L) continue;
      const uint32_t soff = (rr == 0) ? s_b : s_o;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + 256 * i;
        const int tok = idx >> 4, c16 = idx & 15;
        const int aq = q0 + tok;
        if (!Q_TAIL || aq < L) {
          const size_t drow = p.transposed ? ((size_t)aq * L + ar) : ((size_t)ar * L + aq);
          stg128(p.out + drow * 128u + c16 * 8, lds128_v(sbase + soff + swz128(tok, c16)));
        }
      }
      if (p.bias_out_opt != nullptr) {
        emit_bias_out_from_smem(smem_raw, soff, p, ar, q0, any_live, tid);
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Compact [H, L, L, 32] Forward Core (BM=64, 4 CTAs/SM) + 0-spill F3
// Used for large-L (e.g. L=464/624) comparison against fused42<R=2> and W3A-2!
// -----------------------------------------------------------------------------
template <bool Q_TAIL, bool K_TAIL, int NKV = 3, bool ALIGNED_L = true>
__global__ void __launch_bounds__(128, ALIGNED_L ? 4 : 3)
tc2_ta_oc_fwd_bm64_compact_kernel(
    const bf* q, const bf* k, const bf* v, const bf* bias, bf* o, float* lse, int L, int L_b = 0) {
  constexpr int BM = 64, R = 2, BN = 32, HD = 32, NTHR = 128;
  constexpr int Q_BYTES = BM * HD * 2;        // 4,096 B
  constexpr int KV_BYTES = 2 * BN * HD * 2;   // 4,096 B
  constexpr int B_BYTES = BM * BN * 2;        // 4,096 B
  constexpr int NB = (NKV - 1) / R + 2;       // 3 for NKV=3
  constexpr int OFF_KV = 0;
  constexpr int OFF_B = NKV * KV_BYTES;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int h = blockIdx.x, qt = blockIdx.y, gi = blockIdx.z;
  const int row0 = gi * R;
  const int Lb = (L_b > 0) ? L_b : L;
  const uint32_t LL = (uint32_t)L * (uint32_t)L;
  const uint32_t LLb = (uint32_t)L * (uint32_t)Lb;
  const int NJ_FULL = L >> 5;
  const int NJ = K_TAIL ? ((L + 31) >> 5) : NJ_FULL;
  const int NS = R * NJ;
  tc2::trunk::l2_pdl::pdl_wait();

  const bf* q_h = q + (size_t)h * LL * 32u + (size_t)row0 * L * 32u;
  const bf* k_h = k + (size_t)h * LL * 32u + (size_t)row0 * L * 32u;
  const bf* v_h = v + (size_t)h * LL * 32u + (size_t)row0 * L * 32u;
  const bf* b_h = bias + (size_t)h * LLb + (size_t)qt * BM * Lb;

#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool r_live = !Q_TAIL || (row0 + r < L);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = tid + NTHR * i;
      const int tok = c >> 2, g = c & 3;
      const uint32_t dst = sbase + r * Q_BYTES + swz32(tok, g);
      const bf* src = q_h + ((size_t)r * L + qt * BM + tok) * 32u + g * 8;
      if constexpr (!Q_TAIL) cp_async16_nb(dst, src);
      else {
        const bool live = r_live && (qt * BM + tok < L);
        cp_async16(dst, live ? src : q_h, live ? 16u : 0u);
      }
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  uint32_t qa[R][2][4];
  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm_x4(qa[r][ks], sbase + r * Q_BYTES + swz32(qrow, 2 * ks + (lane >> 4)));
  __syncthreads();

  auto issue_s = [&](int s) {
    if (s < NS) {
      const int j = s / R, r = s - j * R, st = s % NKV;
      const bool r_live = !Q_TAIL || (row0 + r < L);
      const bool k_check = K_TAIL && (j >= NJ_FULL);
      if constexpr (ALIGNED_L) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = tid + NTHR * i;
          const int which = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
          const uint32_t dst = sbase + OFF_KV + st * KV_BYTES + which * 2048 + swz32(tok, g);
          const bf* base = which ? v_h : k_h;
          const bf* src = base + ((size_t)r * L + j * BN + tok) * 32u + g * 8;
          if constexpr (!Q_TAIL && !K_TAIL) cp_async16_nb(dst, src);
          else {
            const bool live = r_live && (!k_check || (j * BN + tok < L));
            cp_async16(dst, live ? src : base, live ? 16u : 0u);
          }
        }
      } else {
#pragma unroll 1
        for (int i = 0; i < 2; ++i) {
          const int c = tid + NTHR * i;
          const int which = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
          const uint32_t dst = sbase + OFF_KV + st * KV_BYTES + which * 2048 + swz32(tok, g);
          const bf* base = which ? v_h : k_h;
          const bf* src = base + ((size_t)r * L + j * BN + tok) * 32u + g * 8;
          const bool live = r_live && (!k_check || (j * BN + tok < L));
          cp_async16(dst, live ? src : base, live ? 16u : 0u);
        }
      }
      if (r == 0) {
        if constexpr (ALIGNED_L) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int c = tid + NTHR * i;
            const int br = c >> 2, gg = c & 3;
            const uint32_t dst = sbase + OFF_B + (j % NB) * B_BYTES + swz32(br, gg);
            const bf* src = b_h + (size_t)br * Lb + j * BN + gg * 8;
            if constexpr (!Q_TAIL && !K_TAIL) cp_async16_nb(dst, src);
            else {
              const bool live = (!Q_TAIL || (qt * BM + br < L)) && (!k_check || (j * BN + gg * 8 < L));
              cp_async16(dst, live ? src : b_h, live ? 16u : 0u);
            }
          }
        } else {
          // Non-unrolled 1-granule loop keeps !ALIGNED_L fallback at <= 128 regs, 0 B spills!
#pragma unroll 1
          for (int i = 0; i < 2; ++i) {
            const int c = tid + NTHR * i;
            const int br = c >> 2, gg = c & 3;
            const uint32_t dst = sbase + OFF_B + (j % NB) * B_BYTES + swz32(br, gg);
            const bf* bh_raw = bias + (size_t)h * LL;
            const uint4 bv = load_bias_row_unaligned_u4(
                bh_raw, LL, (!Q_TAIL || (qt * BM + br < L)), qt * BM + br, L, j * BN, gg);
            sts128(dst, bv);
          }
        }
      }
    }
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < NKV - 1; ++s) issue_s(s);

  // Use B2_SMEM when !ALIGNED_L to free 16 regs and eliminate the 24B cu13 stack spill!
  constexpr bool USE_B2_SMEM = !ALIGNED_L;
  float acc[R][4][4], m[R][2], l[R][2], b2_reg[USE_B2_SMEM ? 1 : 4][4];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    m[r][0] = m[r][1] = -INFINITY; l[r][0] = l[r][1] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
  }
  using G = tc2_ta_oc_core::FwdOptCfg<64, 2, NKV, 4, true, USE_B2_SMEM, Q_TAIL, K_TAIL, 1>;
  for (int j = 0; j < NJ_FULL; ++j) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int s = j * R + r, st = s % NKV;
      cp_async_wait<NKV - 2>();
      __syncthreads();
      issue_s(s + NKV - 1);
      const uint32_t bb = sbase + OFF_B + (j % NB) * B_BYTES;
      if constexpr (!USE_B2_SMEM) {
        if (r == 0) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint32_t u0 = lds32_v(bb + swz32(warp * 16 + (lane >> 2), nt) + (lane & 3) * 4);
            const uint32_t u1 = lds32_v(bb + swz32(warp * 16 + (lane >> 2) + 8, nt) + (lane & 3) * 4);
            b2_reg[nt][0] = __fmul_rn(bf16lo(u0), kLog2E);
            b2_reg[nt][1] = __fmul_rn(bf16hi(u0), kLog2E);
            b2_reg[nt][2] = __fmul_rn(bf16lo(u1), kLog2E);
            b2_reg[nt][3] = __fmul_rn(bf16hi(u1), kLog2E);
          }
        }
      }
      tc2_ta_oc_core::fwd_step_opt<G, false, false>(kScl32, qa[r], sbase + OFF_KV + st * KV_BYTES, bb, b2_reg,
                                                    0xffffffffu, lane, warp, acc[r], m[r], l[r]);
    }
  }
  if constexpr (K_TAIL) {
    if (NJ_FULL < NJ) {
      const int j = NJ_FULL;
      const uint32_t kbm = (1u << (L - j * BN)) - 1u;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int s = j * R + r, st = s % NKV;
        cp_async_wait<NKV - 2>();
        __syncthreads();
        issue_s(s + NKV - 1);
        const uint32_t bb = sbase + OFF_B + (j % NB) * B_BYTES;
        if constexpr (!USE_B2_SMEM) {
          if (r == 0) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              const uint32_t u0 = lds32_v(bb + swz32(warp * 16 + (lane >> 2), nt) + (lane & 3) * 4);
              const uint32_t u1 = lds32_v(bb + swz32(warp * 16 + (lane >> 2) + 8, nt) + (lane & 3) * 4);
              b2_reg[nt][0] = __fmul_rn(bf16lo(u0), kLog2E);
              b2_reg[nt][1] = __fmul_rn(bf16hi(u0), kLog2E);
              b2_reg[nt][2] = __fmul_rn(bf16lo(u1), kLog2E);
              b2_reg[nt][3] = __fmul_rn(bf16hi(u1), kLog2E);
            }
          }
        }
        tc2_ta_oc_core::fwd_step_opt<G, true, false>(kScl32, qa[r], sbase + OFF_KV + st * KV_BYTES, bb, b2_reg,
                                                     kbm, lane, warp, acc[r], m[r], l[r]);
      }
    }
  }

  const int g8 = lane >> 2, q4 = lane & 3;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (Q_TAIL && row0 + r >= L) continue;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l[r][hh];
      const unsigned qmask = 0xfu << (threadIdx.x & 28u);
      lt += __shfl_xor_sync(qmask, lt, 1);
      lt += __shfl_xor_sync(qmask, lt, 2);
      const int aq = qt * BM + warp * 16 + g8 + 8 * hh;
      if (Q_TAIL && aq >= L) continue;
      const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
      bf* orow = o + ((size_t)h * LL + (size_t)(row0 + r) * L + aq) * 32u;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        stg32(orow + 8 * nt + 2 * q4, pack_bf16(acc[r][nt][2 * hh] * inv, acc[r][nt][2 * hh + 1] * inv));
      if (lse != nullptr && q4 == 0) {
        const float mm = (m[r][hh] == -INFINITY) ? 1e38f : m[r][hh];
        lse[((size_t)h * L + (row0 + r)) * L + aq] = mm + log2f(lt > 0.f ? lt : 1.f);
      }
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// Concurrent Heterogeneous Forward BM=64 (for 0 < L % 64 <= 16, e.g., L=195, 200, 208):
//   grid = (H, ceil(L/2), nfull + 1):
//     - blockIdx.z in [0, nfull): exact BM=64, R=2, NKV=3, NB=3 (1,176/1,200/1,248 CTAs).
//     - blockIdx.z == nfull: fringe_r8 (100/100/104 CTAs -> 1,276/1,300/1,352 <= 1,360 = 2.0 WAVES!).
//   SMEM = 24,576 B (exact 4 CTAs/SM!), zero cross-branch regs, zero 2nd launch, 0 B spills!
template <bool ALIGNED_L = true>
__device__ __forceinline__ void fwd_fringe16_r8_body(
    const bf* q, const bf* k, const bf* v, const bf* bias, bf* o, float* lse,
    int L, int Lb, int q0, int gi, int h, uint32_t sbase, int tid, int warp, int lane) {
  constexpr int BN = 16, NST = 2;
  constexpr uint32_t Q_BYTES = 1024u;      // 16 x 32 BF16
  constexpr uint32_t KV_BYTES = 2048u;     // K16 (1024) + V16 (1024)
  constexpr uint32_t B_BYTES = 512u;       // 16 x 16 BF16 (unswizzled 32B/row!)
  constexpr uint32_t STAGE = 4u * KV_BYTES + B_BYTES;  // 8,704 B -> 2x = 17,408 B <= 24,576 B!
  static_assert(NST * STAGE <= 24576, "fwd_fringe16_r8 BN=16 NST=2 exceeds 24 KiB");
  const int g8 = lane >> 2, q4 = lane & 3;
  const int rem_q = L - q0;
  const uint32_t LL = (uint32_t)L * (uint32_t)L;
  const uint32_t LLb = (uint32_t)L * (uint32_t)Lb;
  const int NJ_FULL = L >> 4, NJ = (L + BN - 1) >> 4;
  const bf* q_h = q + (size_t)h * LL * 32u;
  const bf* k_h = k + (size_t)h * LL * 32u;
  const bf* v_h = v + (size_t)h * LL * 32u;
  const bf* b_h = bias + (size_t)h * LLb;
  const unsigned qmask = 0xfu << (threadIdx.x & 28u);

  // 2 passes of 4 rows each = 8 rows per CTA (1 row per warp per pass, NST=2 double-buffered!).
#pragma unroll 1
  for (int rp = 0; rp < 2; ++rp) {
    const int row0 = gi * 8 + rp * 4;
    if (row0 >= L) break;
    const int my_row = row0 + warp;
    const bool r_live = my_row < L;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = lane + 32 * i, tok = c >> 2, g = c & 3;
      const bool live = r_live && (tok < rem_q);
      cp_async16(sbase + (uint32_t)warp * Q_BYTES + swz32(tok, g),
                 live ? (q_h + ((size_t)my_row * L + q0 + tok) * 32u + g * 8) : q_h, live ? 16u : 0u);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    uint32_t qa[2][4];
    const int qre = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm_x4(qa[ks], sbase + (uint32_t)warp * Q_BYTES + swz32(qre, 2 * ks + (lane >> 4)));
    __syncthreads();

    auto issue_j = [&](int j) {
      if (j < NJ) {
        const uint32_t st = sbase + (uint32_t)(j & 1) * STAGE;
        const uint32_t kbase = st + (uint32_t)warp * KV_BYTES;
        const uint32_t vbase = kbase + 1024u;
        const bool tail_k = (j >= NJ_FULL);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = lane + 32 * i, tok = c >> 2, g = c & 3;
          const bool live = r_live && (!tail_k || (j * BN + tok < L));
          const uint32_t sw = swz32(tok, g);
          cp_async16(kbase + sw, live ? (k_h + ((size_t)my_row * L + j * BN + tok) * 32u + g * 8) : k_h, live ? 16u : 0u);
          cp_async16(vbase + sw, live ? (v_h + ((size_t)my_row * L + j * BN + tok) * 32u + g * 8) : v_h, live ? 16u : 0u);
        }
        if (tid < 32) {
          const int br = tid >> 1, gg = tid & 1;
          const uint32_t bdst = st + 4u * KV_BYTES + (uint32_t)(br * 32 + gg * 16);
          if constexpr (ALIGNED_L) {
            const bool live = (br < rem_q) && (!tail_k || (j * BN + gg * 8 < L));
            cp_async16(bdst, live ? (b_h + (size_t)(q0 + br) * Lb + j * BN + gg * 8) : b_h, live ? 16u : 0u);
          } else {
            uint16_t tmp[8] = {};
            if (br < rem_q) {
              for (int e = 0; e < 8; ++e) {
                const int col = j * BN + gg * 8 + e;
                const size_t idx = (size_t)(q0 + br) * Lb + col;
                if (col < L && idx < LLb) tmp[e] = __ldg(reinterpret_cast<const uint16_t*>(b_h + idx));
              }
            }
            sts128(bdst, make_uint4(uint32_t(tmp[0]) | (uint32_t(tmp[1]) << 16),
                                    uint32_t(tmp[2]) | (uint32_t(tmp[3]) << 16),
                                    uint32_t(tmp[4]) | (uint32_t(tmp[5]) << 16),
                                    uint32_t(tmp[6]) | (uint32_t(tmp[7]) << 16)));
          }
        }
      }
      cp_async_commit();
    };

    if (NJ > 0) issue_j(0);
    float acc[4][4];
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

    auto step_j = [&](int j, bool tail_k) {
      cp_async_wait<0>();
      __syncthreads();
      issue_j(j + 1);
      if (r_live) {
        const uint32_t st = sbase + (uint32_t)(j & 1) * STAGE;
        const uint32_t kbase = st + (uint32_t)warp * KV_BYTES;
        const uint32_t vbase = kbase + 1024u;
        const uint32_t bbase = st + 4u * KV_BYTES;
        float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t kb[4];
          ldsm_x4(kb, kbase + swz32(8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
          mma16816(s0, qa[ks], kb[0], kb[1]);
          mma16816(s1, qa[ks], kb[2], kb[3]);
        }
        const uint32_t u00 = lds32_ro(bbase + g8 * 32 + q4 * 4);
        const uint32_t u01 = lds32_ro(bbase + (g8 + 8) * 32 + q4 * 4);
        const uint32_t u10 = lds32_ro(bbase + g8 * 32 + 16 + q4 * 4);
        const uint32_t u11 = lds32_ro(bbase + (g8 + 8) * 32 + 16 + q4 * 4);
        s0[0] = fmaf(s0[0], kScl32, __fmul_rn(bf16lo(u00), kLog2E));
        s0[1] = fmaf(s0[1], kScl32, __fmul_rn(bf16hi(u00), kLog2E));
        s0[2] = fmaf(s0[2], kScl32, __fmul_rn(bf16lo(u01), kLog2E));
        s0[3] = fmaf(s0[3], kScl32, __fmul_rn(bf16hi(u01), kLog2E));
        s1[0] = fmaf(s1[0], kScl32, __fmul_rn(bf16lo(u10), kLog2E));
        s1[1] = fmaf(s1[1], kScl32, __fmul_rn(bf16hi(u10), kLog2E));
        s1[2] = fmaf(s1[2], kScl32, __fmul_rn(bf16lo(u11), kLog2E));
        s1[3] = fmaf(s1[3], kScl32, __fmul_rn(bf16hi(u11), kLog2E));
        if (tail_k) {
          const int c0 = j * BN + 2 * q4, c1 = c0 + 8;
          const bool k00 = (c0 < L), k01 = (c0 + 1 < L), k10 = (c1 < L), k11 = (c1 + 1 < L);
          s0[0] = k00 ? s0[0] : -INFINITY; s0[2] = k00 ? s0[2] : -INFINITY;
          s0[1] = k01 ? s0[1] : -INFINITY; s0[3] = k01 ? s0[3] : -INFINITY;
          s1[0] = k10 ? s1[0] : -INFINITY; s1[2] = k10 ? s1[2] : -INFINITY;
          s1[1] = k11 ? s1[1] : -INFINITY; s1[3] = k11 ? s1[3] : -INFINITY;
        }
        float mx[2] = {fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])),
                       fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]))};
        float nm[2], mnew[2];
        bool upd[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
          mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
          const float mxl = mx[hh];
          upd[hh] = (mxl > m[hh] + kLazyTau);
          mnew[hh] = upd[hh] ? mxl : m[hh];
          nm[hh] = (mnew[hh] == -INFINITY) ? 0.f : -mnew[hh];
        }
        const float p00 = ex2f2(__fadd_rn(s0[0], nm[0]));
        const float p01 = ex2f2(__fadd_rn(s0[1], nm[0]));
        const float p02 = ex2f2(__fadd_rn(s0[2], nm[1]));
        const float p03 = ex2f2(__fadd_rn(s0[3], nm[1]));
        const float p10 = ex2f2(__fadd_rn(s1[0], nm[0]));
        const float p11 = ex2f2(__fadd_rn(s1[1], nm[0]));
        const float p12 = ex2f2(__fadd_rn(s1[2], nm[1]));
        const float p13 = ex2f2(__fadd_rn(s1[3], nm[1]));
        const float rs0 = (p00 + p01) + (p10 + p11);
        const float rs1 = (p02 + p03) + (p12 + p13);
        uint32_t pa[4] = {pack_bf16(p00, p01), pack_bf16(p02, p03), pack_bf16(p10, p11), pack_bf16(p12, p13)};
        if (__any_sync(0xffffffffu, upd[0] | upd[1])) {
          const float al0 = upd[0] ? ex2f2(m[0] - mnew[0]) : 1.f;
          const float al1 = upd[1] ? ex2f2(m[1] - mnew[1]) : 1.f;
          l[0] = fmaf(l[0], al0, rs0);
          l[1] = fmaf(l[1], al1, rs1);
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] *= al0; acc[nt][1] *= al0;
            acc[nt][2] *= al1; acc[nt][3] *= al1;
          }
          m[0] = mnew[0];
          m[1] = mnew[1];
        } else {
          l[0] += rs0;
          l[1] += rs1;
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t vb[4];
          ldsm_x4_t(vb, vbase + swz32(8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
          mma16816(acc[2 * np],     pa, vb[0], vb[1]);
          mma16816(acc[2 * np + 1], pa, vb[2], vb[3]);
        }
      }
    };

    for (int j = 0; j < NJ_FULL; ++j) step_j(j, false);
    if (NJ_FULL < NJ) step_j(NJ_FULL, true);
    if (r_live) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float lt = l[hh];
        lt += __shfl_xor_sync(qmask, lt, 1);
        lt += __shfl_xor_sync(qmask, lt, 2);
        const int dq_l = g8 + 8 * hh;
        if (dq_l >= rem_q) continue;
        const int aq = q0 + dq_l;
        const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
        bf* orow = o + ((size_t)h * LL + (size_t)my_row * L + aq) * 32u;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
          stg32(orow + 8 * nt + 2 * q4, pack_bf16(acc[nt][2 * hh] * inv, acc[nt][2 * hh + 1] * inv));
        if (lse != nullptr && q4 == 0) {
          const float mm = (m[hh] == -INFINITY) ? 1e38f : m[hh];
          lse[((size_t)h * L + my_row) * L + aq] = mm + log2f(lt > 0.f ? lt : 1.f);
        }
      }
    }
    if (rp == 0) { cp_async_wait<0>(); __syncthreads(); }
  }
}

template <bool ALIGNED_L = true>
__global__ void __launch_bounds__(128, ALIGNED_L ? 4 : 3)
tc2_ta_oc_fwd_bm64_het_kernel(
    const bf* q, const bf* k, const bf* v, const bf* bias, bf* o, float* lse, int L, int L_b = 0) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int h = blockIdx.x, gi = blockIdx.y;
  const int nfull = L >> 6;
  // Launch fringe FIRST (blockIdx.z == 0) so it overlaps main Wave 1+2 with zero tail!
  const int qt = nfull - (int)blockIdx.z;
  tc2::trunk::l2_pdl::pdl_wait();
  const int Lb = (L_b > 0) ? L_b : L;

  if (qt == nfull) {
    const int nfringe = (L + 7) >> 3;
    if (gi >= nfringe) return;
    fwd_fringe16_r8_body<ALIGNED_L>(q, k, v, bias, o, lse, L, Lb, nfull * 64, gi, h, sbase, tid, warp, lane);
    return;
  }

  constexpr int BM = 64, R = 2, NKV = 3, NB = 3, BN = 32, HD = 32, NTHR = 128;
  constexpr int Q_BYTES = BM * HD * 2, KV_BYTES = 2 * BN * HD * 2, B_BYTES = BM * BN * 2;
  constexpr int OFF_KV = 0, OFF_B = NKV * KV_BYTES;
  const int row0 = gi * R;
  const uint32_t LL = (uint32_t)L * (uint32_t)L;
  const uint32_t LLb = (uint32_t)L * (uint32_t)Lb;
  const int NJ_FULL = L >> 5, NJ = (L + 31) >> 5;
  const int NS = R * NJ;
  const bf* q_h = q + (size_t)h * LL * 32u + (size_t)row0 * L * 32u;
  const bf* k_h = k + (size_t)h * LL * 32u + (size_t)row0 * L * 32u;
  const bf* v_h = v + (size_t)h * LL * 32u + (size_t)row0 * L * 32u;
  const bf* b_h = bias + (size_t)h * LLb + (size_t)qt * BM * Lb;

#pragma unroll
  for (int r = 0; r < R; ++r) {
    const bool r_live = (row0 + r < L);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = tid + NTHR * i, tok = c >> 2, g = c & 3;
      const bf* src = q_h + ((size_t)r * L + qt * BM + tok) * 32u + g * 8;
      cp_async16(sbase + r * Q_BYTES + swz32(tok, g), r_live ? src : q_h, r_live ? 16u : 0u);
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  uint32_t qa[R][2][4];
  const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm_x4(qa[r][ks], sbase + r * Q_BYTES + swz32(qrow, 2 * ks + (lane >> 4)));
  __syncthreads();

  auto issue_s = [&](int s) {
    if (s < NS) {
      const int j = s / R, r = s - j * R, st = s % NKV;
      const bool r_live = (row0 + r < L);
      const bool k_check = (j >= NJ_FULL);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = tid + NTHR * i;
        const int which = c >> 7, w = c & 127, tok = w >> 2, g = w & 3;
        const bf* base = which ? v_h : k_h;
        const bf* src = base + ((size_t)r * L + j * BN + tok) * 32u + g * 8;
        const bool live = r_live && (!k_check || (j * BN + tok < L));
        cp_async16(sbase + OFF_KV + st * KV_BYTES + which * 2048 + swz32(tok, g),
                   live ? src : base, live ? 16u : 0u);
      }
      if (r == 0) {
        if constexpr (ALIGNED_L) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int c = tid + NTHR * i, br = c >> 2, gg = c & 3;
            const bf* src = b_h + (size_t)br * Lb + j * BN + gg * 8;
            const bool live = !k_check || (j * BN + gg * 8 < L);
            cp_async16(sbase + OFF_B + (j % NB) * B_BYTES + swz32(br, gg),
                       live ? src : b_h, live ? 16u : 0u);
          }
        } else {
#pragma unroll 1
          for (int i = 0; i < 2; ++i) {
            const int c = tid + NTHR * i, br = c >> 2, gg = c & 3;
            const uint4 bv = load_bias_row_unaligned_u4(bias + (size_t)h * LL, LL, true, qt * BM + br, L, j * BN, gg);
            sts128(sbase + OFF_B + (j % NB) * B_BYTES + swz32(br, gg), bv);
          }
        }
      }
    }
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < NKV - 1; ++s) issue_s(s);

  constexpr bool USE_B2_SMEM = !ALIGNED_L;
  float acc[R][4][4], m[R][2], l[R][2], b2_reg[USE_B2_SMEM ? 1 : 4][4];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    m[r][0] = m[r][1] = -INFINITY; l[r][0] = l[r][1] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
  }
  using G = tc2_ta_oc_core::FwdOptCfg<64, 2, NKV, 4, true, USE_B2_SMEM, true, true, 1>;
  for (int j = 0; j < NJ_FULL; ++j) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int s = j * R + r, st = s % NKV;
      cp_async_wait<NKV - 2>();
      __syncthreads();
      issue_s(s + NKV - 1);
      const uint32_t bb = sbase + OFF_B + (j % NB) * B_BYTES;
      if constexpr (!USE_B2_SMEM) {
        if (r == 0) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint32_t u0 = lds32_v(bb + swz32(warp * 16 + (lane >> 2), nt) + (lane & 3) * 4);
            const uint32_t u1 = lds32_v(bb + swz32(warp * 16 + (lane >> 2) + 8, nt) + (lane & 3) * 4);
            b2_reg[nt][0] = __fmul_rn(bf16lo(u0), kLog2E);
            b2_reg[nt][1] = __fmul_rn(bf16hi(u0), kLog2E);
            b2_reg[nt][2] = __fmul_rn(bf16lo(u1), kLog2E);
            b2_reg[nt][3] = __fmul_rn(bf16hi(u1), kLog2E);
          }
        }
      }
      tc2_ta_oc_core::fwd_step_opt<G, false, false>(kScl32, qa[r], sbase + OFF_KV + st * KV_BYTES, bb, b2_reg,
                                                    0xffffffffu, lane, warp, acc[r], m[r], l[r]);
    }
  }
  if (NJ_FULL < NJ) {
    const int j = NJ_FULL;
    const uint32_t kbm = (1u << (L - j * BN)) - 1u;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int s = j * R + r, st = s % NKV;
      cp_async_wait<NKV - 2>();
      __syncthreads();
      issue_s(s + NKV - 1);
      const uint32_t bb = sbase + OFF_B + (j % NB) * B_BYTES;
      if constexpr (!USE_B2_SMEM) {
        if (r == 0) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const uint32_t u0 = lds32_v(bb + swz32(warp * 16 + (lane >> 2), nt) + (lane & 3) * 4);
            const uint32_t u1 = lds32_v(bb + swz32(warp * 16 + (lane >> 2) + 8, nt) + (lane & 3) * 4);
            b2_reg[nt][0] = __fmul_rn(bf16lo(u0), kLog2E);
            b2_reg[nt][1] = __fmul_rn(bf16hi(u0), kLog2E);
            b2_reg[nt][2] = __fmul_rn(bf16lo(u1), kLog2E);
            b2_reg[nt][3] = __fmul_rn(bf16hi(u1), kLog2E);
          }
        }
      }
      tc2_ta_oc_core::fwd_step_opt<G, true, false>(kScl32, qa[r], sbase + OFF_KV + st * KV_BYTES, bb, b2_reg,
                                                   kbm, lane, warp, acc[r], m[r], l[r]);
    }
  }
  const int g8 = lane >> 2, q4 = lane & 3;
  const unsigned qmask = 0xfu << (threadIdx.x & 28u);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (row0 + r >= L) continue;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l[r][hh];
      lt += __shfl_xor_sync(qmask, lt, 1);
      lt += __shfl_xor_sync(qmask, lt, 2);
      const int aq = qt * BM + warp * 16 + g8 + 8 * hh;
      const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
      bf* orow = o + ((size_t)h * LL + (size_t)(row0 + r) * L + aq) * 32u;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        stg32(orow + 8 * nt + 2 * q4, pack_bf16(acc[r][nt][2 * hh] * inv, acc[r][nt][2 * hh + 1] * inv));
      if (lse != nullptr && q4 == 0) {
        const float mm = (m[r][hh] == -INFINITY) ? 1e38f : m[r][hh];
        lse[((size_t)h * L + (row0 + r)) * L + aq] = mm + log2f(lt > 0.f ? lt : 1.f);
      }
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// 0-spill F3 for compact [H, L, L, 32] O + flat [T, 128] G (supports optional bias_out_opt!)
struct F3CompactParams {
  const bf* o;                // [H, L, L, 32]
  const bf* g;                // [T, 128]
  const bf* wo;               // [128, 128]
  const bf* bo_bf16;          // [128]
  const bf* res;              // [T, 128] nullable
  const uint8_t* seq_mask;    // [L] nullable
  const uint8_t* keep_u8;     // [L, 128] nullable
  const float* kr_ptr;        // nullable
  bf* out;                    // [T, 128]
  bf* bias_out_opt;           // [H, L, L] nullable
  const float* ln_gamma_next;
  const float* ln_beta_next;
  const bf* w_bias_next;
  float eps_next;
  size_t T;
  int L, transposed, bias_out_transposed, any_live;
};

static constexpr int kF3CompactSmem = 128 * 256 + 128 * 4;  // 33,280 B

template <bool DROP, bool EMIT_BIAS_OUT = false>
__global__ void __launch_bounds__(256, EMIT_BIAS_OUT ? 1 : 2)
tc2_ta_oc_f3_compact_kernel(const F3CompactParams p) {
  // NW=8 split-N: warps 0..3 own cols 0..63 (h_o=0), warps 4..7 own cols 64..127 (h_o=1).
  // Single load of a[8][4], acc[8][4], template-gated bias_out -> ~104r, 0 B stack/spills, 2 CTAs/SM!
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  float* bo_s = reinterpret_cast<float*>(smem_raw + 128 * 256);
  const int tid = threadIdx.x, warp_all = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int h_o = warp_all >> 2;
  const int warp = warp_all & 3;
  for (int i = tid; i < 128 * 16; i += 256) {
    cp_async16_nb(sb + (uint32_t)(i >> 4) * 256u + (((i & 15) ^ (((i >> 4) & 1) << 2)) << 4),
                  p.wo + (size_t)f1_channel(i >> 4) * 128 + (i & 15) * 8);
  }
  if (tid < 128) bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
  tc2::trunk::l2_pdl::pdl_wait();
  int any_live = p.any_live;
  if constexpr (EMIT_BIAS_OUT) {
    if (p.seq_mask != nullptr && any_live < 0) {
      int found = 0;
      for (int i = tid; i < p.L; i += 256) if (__ldg(p.seq_mask + i) != 0) found = 1;
      any_live = __syncthreads_or(found);
    }
  }
  if (any_live < 0) any_live = 1;
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const unsigned L = (unsigned)p.L;
  const FastDiv fd_L(L);
  const size_t LL = (size_t)L * L;
  const size_t ntile = (p.T + 15u) / 16u;
  uint32_t wb[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb[kb] = sb + w32_off(g8, 4 * kb + q4) + (uint32_t)(h_o * 8 * 8 * 256);

  for (size_t tile = (size_t)blockIdx.x * 4u + warp; tile < ntile; tile += (size_t)gridDim.x * 4u) {
    const size_t t0 = tile * 16u;
    uint32_t a[8][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const size_t tk = t0 + g8 + 8 * hh;
      const bool valid = tk < p.T;
      const unsigned ar = valid ? fd_L.div((uint32_t)tk) : 0u;
      const unsigned bc = valid ? (unsigned)(tk - (size_t)ar * L) : 0u;
      const bool rlive = valid && (!p.seq_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0));
      if (rlive) {
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const uint4 ov = ldg128(p.o + ((size_t)kb * LL + tk) * 32u + 8 * q4);
          const uint4 gv = ldg128(p.g + tk * 128u + 32 * kb + 8 * q4);
          a[2 * kb][hh]     = gate_pair(ov.x, gv.x);
          a[2 * kb][2 + hh] = gate_pair(ov.y, gv.y);
          a[2 * kb + 1][hh]     = gate_pair(ov.z, gv.z);
          a[2 * kb + 1][2 + hh] = gate_pair(ov.w, gv.w);
        }
      } else {
#pragma unroll
        for (int kb = 0; kb < 4; ++kb)
          a[2 * kb][hh] = a[2 * kb][2 + hh] = a[2 * kb + 1][hh] = a[2 * kb + 1][2 + hh] = 0u;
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
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint4 bc = lds128_v(wb[kb] + nt * 8 * 256);
        mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const size_t tk = t0 + g8 + 8 * hh;
      if (tk >= p.T) continue;
      const unsigned ar = fd_L.div((uint32_t)tk);
      const unsigned bc = (unsigned)(tk - (size_t)ar * L);
      const size_t drow = p.transposed ? ((size_t)bc * L + ar) : tk;
      const bool rlive = !p.seq_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0);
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
            const float inv_kr = 1.f / __ldg(p.kr_ptr);
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)bc * 128u + 32 * og + 8 * q4));
            v = tc2_ta_oc_core::apply_keep_u8_u4(v, kv, inv_kr);
          }
          if (p.res != nullptr) {
            const uint4 r = ldg128(p.res + drow * 128u + 32 * og + 8 * q4);
            v = make_uint4(add_bf16x2(r.x, v.x), add_bf16x2(r.y, v.y),
                           add_bf16x2(r.z, v.z), add_bf16x2(r.w, v.w));
          }
        } else {
          v = make_uint4(0u, 0u, 0u, 0u);
        }
        stg128(p.out + drow * 128u + 32 * og + 8 * q4, v);
      }
    }
    if constexpr (EMIT_BIAS_OUT) {
      __syncthreads();
      if (h_o == 0) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const size_t tk = t0 + g8 + 8 * hh;
          if (tk >= p.T) continue;
          const unsigned ar = fd_L.div((uint32_t)tk);
          const unsigned bc = (unsigned)(tk - (size_t)ar * L);
          const size_t drow = p.transposed ? ((size_t)bc * L + ar) : tk;
          uint4 ov4[4];
          float s = 0.f;
#pragma unroll
          for (int og = 0; og < 4; ++og) {
            ov4[og] = *reinterpret_cast<const uint4*>(p.out + drow * 128u + 32 * og + 8 * q4);
            s += (bf16lo(ov4[og].x) + bf16hi(ov4[og].x)) + (bf16lo(ov4[og].y) + bf16hi(ov4[og].y))
               + (bf16lo(ov4[og].z) + bf16hi(ov4[og].z)) + (bf16lo(ov4[og].w) + bf16hi(ov4[og].w));
          }
          const float mean = quad_sum(s) * (1.f / 128.f);
          float var = 0.f;
#pragma unroll
          for (int og = 0; og < 4; ++og) {
            const uint32_t w[4] = {ov4[og].x, ov4[og].y, ov4[og].z, ov4[og].w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float d0 = bf16lo(w[e]) - mean, d1 = bf16hi(w[e]) - mean;
              var = fmaf(d0, d0, fmaf(d1, d1, var));
            }
          }
          const float rstd = rsqrtf(quad_sum(var) * (1.f / 128.f) + p.eps_next);
          float dots[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int og = 0; og < 4; ++og) {
            const int c = 32 * og + 8 * q4;
            const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.ln_gamma_next + c));
            const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.ln_gamma_next + c + 4));
            const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.ln_beta_next + c));
            const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.ln_beta_next + c + 4));
            const float xn[8] = {
              __bfloat162float(__float2bfloat16_rn((bf16lo(ov4[og].x) - mean) * rstd)),
              __bfloat162float(__float2bfloat16_rn((bf16hi(ov4[og].x) - mean) * rstd)),
              __bfloat162float(__float2bfloat16_rn((bf16lo(ov4[og].y) - mean) * rstd)),
              __bfloat162float(__float2bfloat16_rn((bf16hi(ov4[og].y) - mean) * rstd)),
              __bfloat162float(__float2bfloat16_rn((bf16lo(ov4[og].z) - mean) * rstd)),
              __bfloat162float(__float2bfloat16_rn((bf16hi(ov4[og].z) - mean) * rstd)),
              __bfloat162float(__float2bfloat16_rn((bf16lo(ov4[og].w) - mean) * rstd)),
              __bfloat162float(__float2bfloat16_rn((bf16hi(ov4[og].w) - mean) * rstd)),
            };
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              const uint4 wbv = __ldg(reinterpret_cast<const uint4*>(p.w_bias_next + h * 128 + c));
              const float w[8] = {
                bf16lo(wbv.x), bf16hi(wbv.x), bf16lo(wbv.y), bf16hi(wbv.y),
                bf16lo(wbv.z), bf16hi(wbv.z), bf16lo(wbv.w), bf16hi(wbv.w),
              };
              const float gs[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
              const float bs[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
              float acc_h = dots[h];
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                const float wf = __bfloat162float(__float2bfloat16_rn(gs[e] * w[e]));
                acc_h = fmaf(bs[e], w[e], fmaf(xn[e], wf, acc_h));
              }
              dots[h] = acc_h;
            }
          }
#pragma unroll
          for (int h = 0; h < 4; ++h) dots[h] = quad_sum(dots[h]);
          if (q4 == 0) {
            const int a_mod = p.transposed ? (int)bc : (int)ar;
            const int b_mod = p.transposed ? (int)ar : (int)bc;
            const int dst_r = p.bias_out_transposed ? b_mod : a_mod;
            const int dst_c = p.bias_out_transposed ? a_mod : b_mod;
            const bool keep_next = (p.seq_mask == nullptr) || (__ldg(p.seq_mask + dst_c) != 0) ||
                                   (dst_c == 0 && any_live == 0);
            const size_t dst = (size_t)dst_r * L + dst_c;
            const bf neg = __float2bfloat16_rn(kBf16Min);
#pragma unroll
            for (int h = 0; h < 4; ++h)
              p.bias_out_opt[(size_t)h * LL + dst] = keep_next ? __float2bfloat16_rn(dots[h]) : neg;
          }
        }
      }
      __syncthreads();
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Fused B3 Backward Front:
//   dA = drop(dZ_out) @ Wo^T
//   (if RECOMP_QG): recompute Q -> [H,L,L,32] and G on-chip from Z_in + stats!
//   dO = dA * sigmoid(G) -> compact dov [H, L, L, 32]
//   dG = dA * O * sig'(G) -> stays in SMEM (NEVER written to HBM/L2!)
//   delta = row_sum_32(O * dO) -> [H, L, L]
//   dX_g = dG @ W_G -> compact [T, 128] (trims B1 from 8 -> 6 blocks!)
//
// SMEM = 32 KiB (double-buffered 64x128 weights) + 16 KiB (XN/G/dG) + 1 KiB (bvec)
//      = 49 KiB (50,176 B) -> 2 CTAs/SM <= 99 KiB!
// -----------------------------------------------------------------------------
struct B3FusedParams {
  const bf* x;           // [T, 128] module frame
  const bf* dout;        // [T, 128] module frame
  const bf* o;           // [H, L, L, 32] attention frame
  const bf* g;           // [T, 128] attention frame (used when RECOMP_QG=false)
  const float* stats;    // [T, 2] attention frame (used when RECOMP_QG=true)
  const bf* wp_f1;       // [520, 128] (used when RECOMP_QG=true)
  const float* bvec_f1;  // [520] F32 (used when RECOMP_QG=true)
  const bf* wo;          // [128, 128]
  const bf* wp_b1;       // [8, 128, 64] (blocks 6,7 = W_G!)
  const uint8_t* seq_mask;
  const uint8_t* keep_u8;
  const float* kr_ptr;
  bf* q_out;             // [H, L, L, 32] nullable (RECOMP_QG=true)
  bf* dov;               // [H, L, L, 32]
  bf* dxg;               // [T, 128] attention frame (dG @ W_G)
  float* delta;          // [H, L, L_b]
  float* db_f32;         // [H, L, L_b] nullable (inline-zeroed before dQ!)
  const bf* bias_in;     // [H, L, L] nullable (copied to bias_pad when L_b > L)
  const bf* bias_t_in;   // [H, L, L] nullable (copied to bias_t_pad when L_b > L)
  const float* lse_in;   // [H, L, L] nullable (copied to lse_pad when L_b > L)
  bf* bias_pad;          // [H, L, L_b] nullable
  bf* bias_t_pad;        // [H, L, L_b] nullable
  float* lse_pad;        // [H, L, L_b] nullable
  size_t T;
  int L, transposed, L_b;
};

static constexpr int kB3FusedWBytes = 64 * 256;                        // 16,384 B (64 rows x 128 BF16)
static constexpr int kB3FusedOffW   = 0;
static constexpr int kB3FusedOffAct = 2 * kB3FusedWBytes;              // 32,768 B (16 KiB: 64 x 128 BF16)
static constexpr int kB3FusedOffBv  = kB3FusedOffAct + 64 * 256;       // 49,152 B (1 KiB: 256 floats)
static constexpr int kB3FusedSmem   = kB3FusedOffBv + 256 * 4;         // 50,176 B (49 KiB -> 2 CTAs/SM!)
static_assert(kB3FusedSmem * 2 <= kMaxDynSmem99K, "2x B3Fused exceeds 99 KiB");

template <bool RECOMP_QG, bool DROP>
__global__ void __launch_bounds__(256, 2)
tc2_ta_oc_b3_fused_kernel(const B3FusedParams p) {
  // NW=8 split-N: warps 0..3 own h_o=0 (cols 0..63), warps 4..7 own h_o=1 (cols 64..127).
  // Exact same 50,176 B SMEM -> 2 CTAs/SM = 16 warps/SM (2x occ), ZERO sequential h_o loop!
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  float* bv = reinterpret_cast<float*>(smem_raw + kB3FusedOffBv);
  const int tid = threadIdx.x, warp_all = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int h_o = warp_all >> 2;   // 0 or 1
  const int warp = warp_all & 3;   // 0..3 (16 tokens/warp -> 64 tok/CTA)
  tc2::trunk::l2_pdl::pdl_wait();

  const unsigned L = (unsigned)p.L;
  const unsigned Lb = (p.L_b > 0) ? (unsigned)p.L_b : L;
  const size_t LL = (size_t)L * L;
  const size_t LLb = (size_t)L * Lb;
  if ((size_t)blockIdx.x * 64u >= p.T) return;
  if (tid < 64 && Lb == L && p.db_f32 != nullptr) {
    const size_t tk_z = (size_t)blockIdx.x * 64u + (size_t)tid;
    if (tk_z < p.T) {
      p.db_f32[tk_z] = 0.f;
      p.db_f32[LL + tk_z] = 0.f;
      p.db_f32[2u * LL + tk_z] = 0.f;
      p.db_f32[3u * LL + tk_z] = 0.f;
    }
  }
  const size_t t0 = (size_t)blockIdx.x * 64u + (size_t)warp * 16u;

  size_t tk_h[2], drow[2];
  unsigned bcol_h[2];
  bool valid[2], rlive[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const size_t tk = t0 + g8 + 8 * hh;
    tk_h[hh] = tk;
    valid[hh] = tk < p.T;
    const unsigned ar = valid[hh] ? (unsigned)(tk / L) : 0u;
    const unsigned bc = valid[hh] ? (unsigned)(tk - (size_t)ar * L) : 0u;
    bcol_h[hh] = bc;
    drow[hh] = p.transposed ? ((size_t)bc * L + ar) : (valid[hh] ? tk : 0);
    rlive[hh] = valid[hh] && (!p.seq_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0));
  }

  auto issue_f1_128 = [&](int row0_w) {
    for (int i = tid; i < 128 * 16; i += 256) {
      const int buf = i >> 10;          // 0 or 1 (rows 0..63 / 64..127)
      const int loc = i & 1023;
      const int r = loc >> 4, c = loc & 15;
      cp_async16_nb(sbase + kB3FusedOffW + (uint32_t)buf * kB3FusedWBytes + w32_off(r, c),
                    p.wp_f1 + (size_t)(row0_w + buf * 64 + r) * 128 + c * 8);
    }
    cp_async_commit();
  };

  auto issue_b1_pair = [&]() {
    for (int i = tid; i < 2 * 128 * 8; i += 256) {
      const int buf = i >> 10;          // 0 (blk 6) or 1 (blk 7)
      const int loc = i & 1023;
      const bf* src = p.wp_b1 + (size_t)(6 + buf) * 128u * 64u;
      cp_async16_nb(sbase + kB3FusedOffW + (uint32_t)buf * kB3FusedWBytes + b1_woff(loc >> 3, loc & 7),
                    src + (size_t)(loc >> 3) * 64 + (loc & 7) * 8);
    }
    cp_async_commit();
  };

  uint32_t wb_f1[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb_f1[kb] = w32_off(g8, 4 * kb + q4);

  // Step 1 (optional): Parallel RECOMP_QG from Z_in + stats!
  // Both 64-row halves of Q (0..127) load in 1 shot; h_o=0 does Q0,1, h_o=1 does Q2,3!
  // Same for G (384..511): h_o=0 does G0,1, h_o=1 does G2,3 -> halves regs & latency!
  if constexpr (RECOMP_QG) {
    bv[tid] = (tid < 128) ? p.bvec_f1[tid] : p.bvec_f1[384 + (tid - 128)];
    issue_f1_128(0);
    if (h_o == 0) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int lr = warp * 16 + g8 + 8 * hh;
        if (rlive[hh]) {
          const float2 st = __ldg(reinterpret_cast<const float2*>(p.stats + 2 * tk_h[hh]));
          const float mean = st.x, rstd = st.y;
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            const uint4 xv = ldg128(p.x + drow[hh] * 128u + 32 * kb + 8 * q4);
            uint4 xnv;
            xnv.x = pack_bf16((bf16lo(xv.x) - mean) * rstd, (bf16hi(xv.x) - mean) * rstd);
            xnv.y = pack_bf16((bf16lo(xv.y) - mean) * rstd, (bf16hi(xv.y) - mean) * rstd);
            xnv.z = pack_bf16((bf16lo(xv.z) - mean) * rstd, (bf16hi(xv.z) - mean) * rstd);
            xnv.w = pack_bf16((bf16lo(xv.w) - mean) * rstd, (bf16hi(xv.w) - mean) * rstd);
            sts128_v(sbase + kB3FusedOffAct + (uint32_t)lr * 256u + (uint32_t)(4 * kb + q4) * 16u, xnv);
          }
        } else {
#pragma unroll
          for (int kb = 0; kb < 4; ++kb)
            sts128_v(sbase + kB3FusedOffAct + (uint32_t)lr * 256u + (uint32_t)(4 * kb + q4) * 16u, make_uint4(0u, 0u, 0u, 0u));
        }
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    {
      const uint32_t wbase = sbase + kB3FusedOffW + (uint32_t)h_o * kB3FusedWBytes;
      float acc[8][4];
#pragma unroll
      for (int og = 0; og < 2; ++og) {
        const float4 b0 = *reinterpret_cast<const float4*>(bv + 64 * h_o + 32 * og + 8 * q4);
        const float4 b1 = *reinterpret_cast<const float4*>(bv + 64 * h_o + 32 * og + 8 * q4 + 4);
        const float bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[4 * og + j][0] = acc[4 * og + j][2] = bb[2 * j];
          acc[4 * og + j][1] = acc[4 * og + j][3] = bb[2 * j + 1];
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 u0 = lds128_v(sbase + kB3FusedOffAct + (uint32_t)(warp * 16 + g8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
        const uint4 u1 = lds128_v(sbase + kB3FusedOffAct + (uint32_t)(warp * 16 + g8 + 8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
        uint32_t a0[4] = {u0.x, u1.x, u0.y, u1.y};
        uint32_t a1[4] = {u0.z, u1.z, u0.w, u1.w};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const uint4 bc = lds128_v(wbase + wb_f1[kb] + nt * 8 * 256);
          mma16816(acc[nt], a0, bc.x, bc.y);
          mma16816(acc[nt], a1, bc.z, bc.w);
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
            uint4 v;
            v.x = rlive[hh] ? pack_bf16(acc[4 * og + 0][2 * hh], acc[4 * og + 0][2 * hh + 1]) : 0u;
            v.y = rlive[hh] ? pack_bf16(acc[4 * og + 1][2 * hh], acc[4 * og + 1][2 * hh + 1]) : 0u;
            v.z = rlive[hh] ? pack_bf16(acc[4 * og + 2][2 * hh], acc[4 * og + 2][2 * hh + 1]) : 0u;
            v.w = rlive[hh] ? pack_bf16(acc[4 * og + 3][2 * hh], acc[4 * og + 3][2 * hh + 1]) : 0u;
            stg128(p.q_out + ((size_t)(h0 + og) * LL + tk_h[hh]) * 32u + 8 * q4, v);
          }
    }
    cp_async_wait<0>();
    __syncthreads();
    uint4 g_reg[2][2];
    {
      const uint32_t wbase = sbase + kB3FusedOffW + (uint32_t)h_o * kB3FusedWBytes;
      float acc[8][4];
#pragma unroll
      for (int og = 0; og < 2; ++og) {
        const float4 b0 = *reinterpret_cast<const float4*>(bv + 128 + 64 * h_o + 32 * og + 8 * q4);
        const float4 b1 = *reinterpret_cast<const float4*>(bv + 128 + 64 * h_o + 32 * og + 8 * q4 + 4);
        const float bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[4 * og + j][0] = acc[4 * og + j][2] = bb[2 * j];
          acc[4 * og + j][1] = acc[4 * og + j][3] = bb[2 * j + 1];
        }
      }
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 u0 = lds128_v(sbase + kB3FusedOffAct + (uint32_t)(warp * 16 + g8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
        const uint4 u1 = lds128_v(sbase + kB3FusedOffAct + (uint32_t)(warp * 16 + g8 + 8) * 256u + (uint32_t)(4 * kb + q4) * 16u);
        uint32_t a0[4] = {u0.x, u1.x, u0.y, u1.y};
        uint32_t a1[4] = {u0.z, u1.z, u0.w, u1.w};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const uint4 bc = lds128_v(wbase + wb_f1[kb] + nt * 8 * 256);
          mma16816(acc[nt], a0, bc.x, bc.y);
          mma16816(acc[nt], a1, bc.z, bc.w);
        }
      }
#pragma unroll
      for (int og = 0; og < 2; ++og)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          g_reg[hh][og] = make_uint4(
              pack_bf16(acc[4 * og + 0][2 * hh], acc[4 * og + 0][2 * hh + 1]),
              pack_bf16(acc[4 * og + 1][2 * hh], acc[4 * og + 1][2 * hh + 1]),
              pack_bf16(acc[4 * og + 2][2 * hh], acc[4 * og + 2][2 * hh + 1]),
              pack_bf16(acc[4 * og + 3][2 * hh], acc[4 * og + 3][2 * hh + 1]));
    }
    __syncthreads();
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int lr = warp * 16 + g8 + 8 * hh;
        sts128_v(sbase + kB3FusedOffAct + (uint32_t)lr * 256u + (uint32_t)(4 * (h_o * 2 + ogi) + q4) * 16u, g_reg[hh][ogi]);
      }
    __syncthreads();
  }

  // Step 2: Transpose Wo into s_w[0..1] (32 KiB) & compute dA[h_o] = drop(dZ_out) @ Wo^T[:, h_o]
  for (int i = tid; i < 128 * 16; i += 256) {
    const int k_out = i >> 4, cg = i & 15;
    const uint4 wv = ldg128(p.wo + (size_t)k_out * 128u + cg * 8);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int c0 = cg * 8 + 2 * e;
      const uint32_t s0 = (uint32_t)f1_channel(c0), s1 = (uint32_t)f1_channel(c0 + 1);
      const uint32_t dst0 = s0 * 256u + (((k_out >> 3) ^ ((s0 & 1u) << 2)) << 4) + (uint32_t)((k_out & 7) * 2);
      const uint32_t dst1 = s1 * 256u + (((k_out >> 3) ^ ((s1 & 1u) << 2)) << 4) + (uint32_t)((k_out & 7) * 2);
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(sbase + kB3FusedOffW + dst0), "h"((uint16_t)(ww[e] & 0xffffu)) : "memory");
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(sbase + kB3FusedOffW + dst1), "h"((uint16_t)(ww[e] >> 16)) : "memory");
    }
  }
  __syncthreads();

  float inv_kr = 1.f;
  if constexpr (DROP) inv_kr = 1.f / __ldg(p.kr_ptr);

  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint4 dv = rlive[hh] ? ldg128(p.dout + drow[hh] * 128u + 32 * kb + 8 * q4) : make_uint4(0u, 0u, 0u, 0u);
      if constexpr (DROP) {
        if (rlive[hh]) {
          const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)bcol_h[hh] * 128u + 32 * kb + 8 * q4));
          dv = tc2_ta_oc_core::apply_keep_u8_u4(dv, kv, inv_kr);
        }
      }
      a[2 * kb][hh] = dv.x; a[2 * kb][2 + hh] = dv.y;
      a[2 * kb + 1][hh] = dv.z; a[2 * kb + 1][2 + hh] = dv.w;
    }
  }

  float acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
  const uint32_t w_half = sbase + kB3FusedOffW + (uint32_t)(h_o * 8 * 8 * 256);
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
      mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
      mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
    }
  }
  __syncthreads();  // Done reading Wo^T! Prefetch wp_b1[6..7] into s_w[0..1] overlapping dO/dG/delta math!
  issue_b1_pair();

#pragma unroll
  for (int ogi = 0; ogi < 2; ++ogi) {
    const int og = h_o * 2 + ogi;
    float dl[2] = {0.f, 0.f};
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int lr = warp * 16 + g8 + 8 * hh;
      uint32_t d_o[4] = {}, d_g[4] = {};
      if (rlive[hh]) {
        const uint4 ou = ldg128_cs(p.o + ((size_t)og * LL + tk_h[hh]) * 32u + 8 * q4);
        const uint4 gu = RECOMP_QG
            ? lds128_v(sbase + kB3FusedOffAct + (uint32_t)lr * 256u + (uint32_t)(4 * og + q4) * 16u)
            : ldg128_cs(p.g + tk_h[hh] * 128u + 32 * og + 8 * q4);
        const uint32_t ow[4] = {ou.x, ou.y, ou.z, ou.w};
        const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          tc2_ta_oc_core::eval_gate_bwd_pair(
              acc[4 * ogi + j][2 * hh], acc[4 * ogi + j][2 * hh + 1],
              bf16lo(ow[j]), bf16hi(ow[j]), gw[j], d_o[j], d_g[j], dl[hh]);
        }
      }
      const float dsum = quad_sum(dl[hh]);
      if (valid[hh]) {
        stg128(p.dov + ((size_t)og * LL + tk_h[hh]) * 32u + 8 * q4, make_uint4(d_o[0], d_o[1], d_o[2], d_o[3]));
        sts128_v(sbase + kB3FusedOffAct + (uint32_t)lr * 256u + (uint32_t)(4 * og + q4) * 16u,
            make_uint4(d_g[0], d_g[1], d_g[2], d_g[3]));
        if (p.delta != nullptr && q4 == 0) {
          if (Lb == L) {
            p.delta[(size_t)og * LL + tk_h[hh]] = dsum;
          } else {
            const unsigned ar_d = (unsigned)(tk_h[hh] / L);
            const unsigned bc_d = (unsigned)(tk_h[hh] - (size_t)ar_d * L);
            p.delta[(size_t)og * LLb + (size_t)ar_d * Lb + bc_d] = dsum;
          }
        }
      }
    }
  }

  // Step 3: dX_g[:, h_o*64..+63] = dG @ W_G[:, h_o*64..+63] in parallel!
  cp_async_wait<0>();
  __syncthreads();

  uint32_t wb_b1[2];
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) wb_b1[kb] = b1_woff(g8, 4 * kb + q4);

#pragma unroll
  for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const uint32_t wbase = sbase + kB3FusedOffW + (uint32_t)b * kB3FusedWBytes + (uint32_t)(h_o * 8 * 8 * 128);
    uint32_t ga[4][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int lr = warp * 16 + g8 + 8 * hh;
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const uint4 u = rlive[hh]
            ? lds128_v(sbase + kB3FusedOffAct + (uint32_t)lr * 256u + (uint32_t)(8 * b + 4 * kb + q4) * 16u)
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
        mma16816(acc[nt], ga[2 * kb], bc.x, bc.y);
        mma16816(acc[nt], ga[2 * kb + 1], bc.z, bc.w);
      }
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (!valid[hh]) continue;
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = h_o * 2 + ogi;
      uint4 v;
      if (rlive[hh]) {
        v.x = pack_bf16(acc[4 * ogi + 0][2 * hh], acc[4 * ogi + 0][2 * hh + 1]);
        v.y = pack_bf16(acc[4 * ogi + 1][2 * hh], acc[4 * ogi + 1][2 * hh + 1]);
        v.z = pack_bf16(acc[4 * ogi + 2][2 * hh], acc[4 * ogi + 2][2 * hh + 1]);
        v.w = pack_bf16(acc[4 * ogi + 3][2 * hh], acc[4 * ogi + 3][2 * hh + 1]);
      } else {
        v = make_uint4(0u, 0u, 0u, 0u);
      }
      stg128(p.dxg + tk_h[hh] * 128u + 32 * og + 8 * q4, v);
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Compact 6-Block B1 Epilogue (dQ, dK, dV [H, L, L, 32] -> 6 blocks + dX_g
//   + dB @ W_B + LN_bwd + optional residual + optional ADD_DZ)
// Cuts B1 GEMM FLOPs and weight traffic by 25% vs W3A-2's 8-block B1!
// -----------------------------------------------------------------------------
struct B1CompactParams {
  const uint8_t* seq_mask;
  const bf* dq;          // [H, L, L, 32]
  const bf* dk;          // [H, L, L, 32]
  const bf* dv;          // [H, L, L, 32]
  const bf* dxg;         // [T, 128] attention frame (dG @ W_G)
  const bf* wp_b1;       // [8, 128, 64] (reads ONLY blk 0..5!)
  const bf* db_bf16;     // [H, L, L] nullable
  const float* db_f32;   // [H, L, L] nullable
  const bf* wb;          // [4, 128]
  const bf* x;           // [T, 128] module frame
  const float* stats;    // [T, 2] attention frame
  const bf* dout_res;    // [T, 128] module frame nullable
  const float* gamma;    // [128]
  bf* dpair;             // [T, 128] module frame
  size_t T;
  int L, transposed, L_b;
};

static constexpr int kB1TileBytes = 128 * 128;
static constexpr int kB1CompactSmem = 2 * kB1TileBytes + 4 * 128 * 2 + 128 * 4;

template <int NW = 8, bool DB_F32 = true, bool ADD_DZ = false>
__global__ void __launch_bounds__(NW * 32, 2)
tc2_ta_oc_b1_compact_kernel(const B1CompactParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  bf* wbs = reinterpret_cast<bf*>(smem_raw + 2 * kB1TileBytes);
  float* gs = reinterpret_cast<float*>(smem_raw + 2 * kB1TileBytes + 4 * 128 * 2);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  for (int i = tid; i < 4 * 128 / 8; i += NW * 32)
    reinterpret_cast<uint4*>(wbs)[i] = ldg128(p.wb + i * 8);
  if (tid < 128) gs[tid] = p.gamma[tid];
  tc2::trunk::l2_pdl::pdl_wait();

  auto issue_b1 = [&](int blk, int buf) {
    if (blk < 6) {
      const uint32_t dst = sb + (uint32_t)buf * kB1TileBytes;
      const bf* src = p.wp_b1 + (size_t)blk * 128u * 64u;
      for (int i = tid; i < 128 * 8; i += NW * 32)
        cp_async16_nb(dst + b1_woff(i >> 3, i & 7), src + (size_t)(i >> 3) * 64 + (i & 7) * 8);
    }
    cp_async_commit();
  };
  issue_b1(0, 0);
  cp_async_wait<0>();
  __syncthreads();

  const unsigned L = (unsigned)p.L;
  const size_t LL = (size_t)L * L;
  const size_t ntile = (p.T + 15u) / 16u;
  uint32_t wb[2];
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) wb[kb] = b1_woff(g8, 4 * kb + q4);

  const size_t tile = (size_t)blockIdx.x * NW + warp;
  const bool valid_warp = (tile < ntile);
  const size_t t0 = valid_warp ? (tile * 16u) : 0u;
  size_t drow[2], tok_id[2];
  bool valid_tok[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const size_t tk = valid_warp ? (t0 + g8 + 8 * hh) : 0u;
    tok_id[hh] = tk;
    valid_tok[hh] = valid_warp && (tk < p.T);
    const unsigned arow = valid_tok[hh] ? (unsigned)(tk / L) : 0u;
    const unsigned bcol = valid_tok[hh] ? (unsigned)(tk - (size_t)arow * L) : 0u;
    drow[hh] = p.transposed ? ((size_t)bcol * L + arow) : (valid_tok[hh] ? tk : 0u);
  }

  float acc[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

  // ONLY 6 blocks: (0,1)=dQ, (2,3)=dK, (4,5)=dV!
#pragma unroll 1
  for (int blk = 0; blk < 6; ++blk) {
    const int buf = blk & 1;
    if (blk > 0) { cp_async_wait<0>(); __syncthreads(); }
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
            ? ldg128_cs(src_ten + ((size_t)(h_base + kb) * LL + tok_id[hh]) * 32u + 8 * q4)
            : make_uint4(0u, 0u, 0u, 0u);
        a[2 * kb][hh] = u.x; a[2 * kb][2 + hh] = u.y;
        a[2 * kb + 1][hh] = u.z; a[2 * kb + 1][2 + hh] = u.w;
      }
    uint4 bn = lds128_v(wbase + wb[0]);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb)
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const uint4 bc = bn;
        if (kb * 16 + nt < 31) {
          const int nxt = kb * 16 + nt + 1;
          bn = lds128_v(wbase + wb[nxt >> 4] + (nxt & 15) * 8 * 128);
        }
        mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    if (blk == 5) cp_async_wait<0>();
  }

  if (!valid_warp) return;

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (!valid_tok[hh]) continue;
    const size_t tk = tok_id[hh];
    const bool live = !p.seq_mask || (__ldg(p.seq_mask + tk / L) && __ldg(p.seq_mask + tk % L));
    if (!live) {
#pragma unroll
      for (int og = 0; og < 4; ++og)
        stg128_cs(p.dpair + drow[hh] * 128u + 32 * og + 8 * q4, make_uint4(0u, 0u, 0u, 0u));
      continue;
    }
    const float2 st = *reinterpret_cast<const float2*>(p.stats + 2 * tk);
    const float mean = st.x, rstd = st.y;
    float dbh[4];
    const unsigned Lb = (p.L_b > 0) ? (unsigned)p.L_b : L;
    const size_t db_off = (DB_F32 && Lb > L)
        ? ((size_t)(tk / L) * Lb + (tk % L))
        : tk;
    const size_t db_plane = (DB_F32 && Lb > L) ? ((size_t)L * Lb) : LL;
#pragma unroll
    for (int h = 0; h < 4; ++h)
      dbh[h] = DB_F32 ? p.db_f32[(size_t)h * db_plane + db_off] : __bfloat162float(p.db_bf16[(size_t)h * LL + tk]);
    float dxh[4][8], xh[4][8];
    float s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int og = 0; og < 4; ++og) {
      const uint4 xv = ldg128(p.x + drow[hh] * 128u + 32 * og + 8 * q4);
      const uint4 gv = ldg128_cs(p.dxg + tk * 128u + 32 * og + 8 * q4);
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
    const float m1 = quad_sum(s1) * (1.f / 128.f);
    const float m2 = quad_sum(s2) * (1.f / 128.f);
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
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// =============================================================================
// ROUND 2 STEP-CHANGE KERNELS:
//   1) tc2_ta_oc_kvb_fast_kernel: 64-row wp_f1 + register-resident XN (a[8][4]),
//      matches W3A-2 F1's 178.6 TF/s while emitting compact [H,L,L,32] + bias_t!
//   2) tc2_ta_oc_f2f3_fused_kernel: Fused BN=32, 4-head, R=2 FlashAttn + Wo + bo
//      + keep_u8 drop + res + optional bias_out (50,176 B, 2 CTAs/SM = 16 w/SM,
//      ZERO F3 launch, ZERO O HBM re-read, ZERO O write in rec0!).
//   3) tc2_ta_oc_b3_persist_kernel: Persistent NW=8 split-N B3_fused (80 KiB,
//      Wo^T + W_G transposed/loaded ONCE per SM instead of 676..3,364x!).
// =============================================================================

static constexpr int kKvbFastWBytes = 32 * 256;                        // 8,192 B (32-row W_f1 -> 0 B spills!)
static constexpr int kKvbFastSmem = 2 * kKvbFastWBytes + 520 * 4;      // 18,464 B (<= 19 KiB!)
static constexpr int kKvbFastTmaSmem = 2 * kKvbFastWBytes + 520 * 4 + 16 + 1024;  // 19,504 B (1024B aligned for SWIZZLE_128B)
static_assert(kKvbFastTmaSmem * 2 <= kMaxDynSmem99K, "2x kvb_fast_tma exceeds 99 KiB");

template <bool EMIT_BIAS, bool EMIT_BIAS_T>
__global__ void __launch_bounds__(256, 2)
tc2_ta_oc_kvb_fast_kernel(const KvbProjParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sb = smem_u32(smem_raw);
  float* bv = reinterpret_cast<float*>(smem_raw + 2 * kKvbFastWBytes);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  tc2::trunk::l2_pdl::pdl_wait();

  int any_live = 1;
  if constexpr (EMIT_BIAS || EMIT_BIAS_T) {
    if (p.mask != nullptr) {
      int found = 0;
      for (int i = tid; i < p.L; i += 256) {
        if (__ldg(p.mask + i) != 0) found = 1;
      }
      any_live = __syncthreads_or(found);
    }
  }
  const uint32_t L = (uint32_t)p.L;
  const FastDiv fd_L(L);
  const uint32_t LL = L * L;
  const uint32_t T_u32 = (uint32_t)p.T;
  const uint32_t ntiles = (T_u32 + 127u) >> 7;
  if (blockIdx.x >= ntiles) return;

  for (int i = tid; i < 520; i += 256) bv[i] = p.bvec_f1[i];

  auto issue_wchunk = [&](int blk, int buf) {
    const int row0 = blk * 32;
    const int nrows = (blk == 16) ? 8 : 32;
    const uint32_t dst = sb + (uint32_t)buf * kKvbFastWBytes;
    const int tot = nrows * 16;
    for (int i = tid; i < tot; i += 256) {
      cp_async16_nb(dst + w32_off(i >> 4, i & 15), p.wp_f1 + (size_t)(row0 + (i >> 4)) * 128 + (i & 15) * 8);
    }
    cp_async_commit();
  };
  issue_wchunk(0, 0);

  const uint32_t t0 = blockIdx.x * 128u + (uint32_t)warp * 16u;
  uint32_t tok_id[2];
  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const uint32_t tok = t0 + (uint32_t)(g8 + 8 * hh);
    tok_id[hh] = tok;
    const bool v = tok < T_u32;
    const uint32_t arow = v ? fd_L.div(tok) : 0u;
    const uint32_t bcol = v ? (tok - arow * L) : 0u;
    const size_t src = p.transposed ? ((size_t)bcol * L + arow) : (size_t)(v ? tok : 0u);
    const bool load_x = v && (!p.mask || (__ldg(p.mask + arow) && __ldg(p.mask + bcol)));
    uint4 xr[4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      xr[kb] = load_x ? ldg128(p.x + src * 128u + 32 * kb + 8 * q4) : make_uint4(0u, 0u, 0u, 0u);
    }
    float s = 0.f;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 u = xr[kb];
      s += (bf16lo(u.x) + bf16hi(u.x)) + (bf16lo(u.y) + bf16hi(u.y))
         + (bf16lo(u.z) + bf16hi(u.z)) + (bf16lo(u.w) + bf16hi(u.w));
    }
    const float mean = quad_sum(s) * (1.f / 128.f);
    float var = 0.f;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 u = xr[kb];
      float d;
      d = bf16lo(u.x) - mean; var = fmaf(d, d, var); d = bf16hi(u.x) - mean; var = fmaf(d, d, var);
      d = bf16lo(u.y) - mean; var = fmaf(d, d, var); d = bf16hi(u.y) - mean; var = fmaf(d, d, var);
      d = bf16lo(u.z) - mean; var = fmaf(d, d, var); d = bf16hi(u.z) - mean; var = fmaf(d, d, var);
      d = bf16lo(u.w) - mean; var = fmaf(d, d, var); d = bf16hi(u.w) - mean; var = fmaf(d, d, var);
    }
    const float rstd = rsqrtf(quad_sum(var) * (1.f / 128.f) + p.eps);
    if (q4 == 0 && v && p.stats != nullptr) {
      *reinterpret_cast<float2*>(p.stats + 2u * (size_t)tok) = make_float2(mean, rstd);
    }
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 u = xr[kb];
      a[2 * kb][hh]     = pack_bf16((bf16lo(u.x) - mean) * rstd, (bf16hi(u.x) - mean) * rstd);
      a[2 * kb][2 + hh] = pack_bf16((bf16lo(u.y) - mean) * rstd, (bf16hi(u.y) - mean) * rstd);
      a[2 * kb + 1][hh]     = pack_bf16((bf16lo(u.z) - mean) * rstd, (bf16hi(u.z) - mean) * rstd);
      a[2 * kb + 1][2 + hh] = pack_bf16((bf16lo(u.w) - mean) * rstd, (bf16hi(u.w) - mean) * rstd);
    }
  }

#pragma unroll 1
  for (int blk = 0; blk < 16; ++blk) {
    const int buf = blk & 1;
    cp_async_wait<0>();
    __syncthreads();
    if (blk < 15) issue_wchunk(blk + 1, buf ^ 1);
    else if (EMIT_BIAS || EMIT_BIAS_T) issue_wchunk(16, buf ^ 1);
    const uint32_t wbase = sb + (uint32_t)buf * kKvbFastWBytes;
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
      const uint32_t wk = wbase + w32_off(g8, 4 * kb + q4);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint4 bc = lds128_v(wk + (uint32_t)nt * 8u * 256u);
        mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
    const int grp = blk >> 2;      // 0=Q, 1=K, 2=V, 3=G
    const int h_idx = blk & 3;
    bf* dst_ten = (grp == 0) ? p.q_out : ((grp == 1) ? p.k_out : ((grp == 2) ? p.v_out : p.g_out));
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      if (tok_id[hh] < T_u32) {
        const uint4 v = make_uint4(
            pack_bf16(acc[0][2 * hh], acc[0][2 * hh + 1]),
            pack_bf16(acc[1][2 * hh], acc[1][2 * hh + 1]),
            pack_bf16(acc[2][2 * hh], acc[2][2 * hh + 1]),
            pack_bf16(acc[3][2 * hh], acc[3][2 * hh + 1]));
        if (grp == 3) {
          stg128(dst_ten + (size_t)tok_id[hh] * 128u + h_idx * 32 + 8 * q4, v);
        } else {
          stg128(dst_ten + ((size_t)h_idx * LL + tok_id[hh]) * 32u + 8 * q4, v);
        }
      }
    }
  }

  if constexpr (EMIT_BIAS || EMIT_BIAS_T) {
    cp_async_wait<0>();
    __syncthreads();
    const uint32_t wbase = sb;  // blk=16 landed in buf = 16 & 1 = 0
    float acc[4];
    acc[0] = acc[2] = bv[512 + 2 * q4];
    acc[1] = acc[3] = bv[512 + 2 * q4 + 1];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 b = lds128_v(wbase + w32_off(g8, 4 * kb + q4));
      mma16816(acc, a[2 * kb], b.x, b.y);
      mma16816(acc, a[2 * kb + 1], b.z, b.w);
    }
    if (q4 < 2) {
      const bf neg = __float2bfloat16_rn(kBf16Min);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        if (tok_id[hh] < T_u32) {
          const uint32_t tk = tok_id[hh];
          const uint32_t arow = fd_L.div(tk);
          const uint32_t bcol = tk - arow * L;
          const bool kp = (p.mask == nullptr) || (__ldg(p.mask + bcol) != 0) || (bcol == 0 && any_live == 0);
          const size_t rem_t = (size_t)bcol * L + arow;
          const bf b0 = kp ? __float2bfloat16_rn(acc[2 * hh]) : neg;
          const bf b1 = kp ? __float2bfloat16_rn(acc[2 * hh + 1]) : neg;
          if constexpr (EMIT_BIAS) {
            p.bias_out[(size_t)(2 * q4) * LL + tk] = b0;
            p.bias_out[(size_t)(2 * q4 + 1) * LL + tk] = b1;
            if (p.bias_pad_out != nullptr && p.L_b > (int)L) {
              const uint32_t Lb = (uint32_t)p.L_b;
              const size_t LLb = (size_t)L * Lb;
              const size_t op = (size_t)arow * Lb + bcol;
              p.bias_pad_out[(size_t)(2 * q4) * LLb + op] = b0;
              p.bias_pad_out[(size_t)(2 * q4 + 1) * LLb + op] = b1;
              if (bcol + 1u == L) {
                const bf z0 = __float2bfloat16_rn(0.f);
                for (uint32_t pc = L; pc < Lb; ++pc) {
                  p.bias_pad_out[(size_t)(2 * q4) * LLb + (size_t)arow * Lb + pc] = z0;
                  p.bias_pad_out[(size_t)(2 * q4 + 1) * LLb + (size_t)arow * Lb + pc] = z0;
                }
              }
            }
          }
          if constexpr (EMIT_BIAS_T) {
            asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(p.bias_t_out + (size_t)(2 * q4) * LL + rem_t), "h"(*reinterpret_cast<const uint16_t*>(&b0)) : "memory");
            asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(p.bias_t_out + (size_t)(2 * q4 + 1) * LL + rem_t), "h"(*reinterpret_cast<const uint16_t*>(&b1)) : "memory");
          }
        }
      }
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
template <bool EMIT_BIAS, bool EMIT_BIAS_T>
__global__ void __launch_bounds__(256, 2)
tc2_ta_oc_kvb_w32_tma_kernel(
    const KvbProjParams p, FastDiv fd_L, const __grid_constant__ CUtensorMap map_w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t spad = (1024u - (sraw & 1023u)) & 1023u;
  const uint32_t sb = sraw + spad;
  float* bv = reinterpret_cast<float*>(smem_raw + spad + 2 * kKvbFastWBytes);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + spad + 2 * kKvbFastWBytes + 2080);
  const uint32_t mb_base = sb + 2 * kKvbFastWBytes + 2080;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  tc2::trunk::l2_pdl::pdl_wait();

  int any_live = 1;
  if constexpr (EMIT_BIAS || EMIT_BIAS_T) {
    if (p.mask != nullptr) {
      int found = 0;
      for (int i = tid; i < p.L; i += 256) {
        if (__ldg(p.mask + i) != 0) found = 1;
      }
      any_live = __syncthreads_or(found);
    }
  }
  const uint32_t L = (uint32_t)p.L;
  const uint32_t LL = L * L;
  const uint32_t T_u32 = (uint32_t)p.T;
  const uint32_t ntiles = (T_u32 + 127u) >> 7;
  if (blockIdx.x >= ntiles) return;

  for (int i = tid; i < 520; i += 256) bv[i] = p.bvec_f1[i];
  if (tid == 0) {
    tc2_ta_oc_core::mbar_init_oc(mbar, 1u);
    tc2_ta_oc_core::mbar_init_oc(mbar + 1, 1u);
    tc2_ta_oc_core::mbar_init_fence_oc();
  }
  __syncthreads();
  auto issue_wchunk = [&](int blk, int buf) {
    if (tid == 0) {
      const uint32_t bar = mb_base + (uint32_t)buf * 8u;
      const uint32_t dst = sb + (uint32_t)buf * kKvbFastWBytes;
      tc2_ta_oc_core::mbar_expect_tx_oc(bar, (uint32_t)kKvbFastWBytes);
      tc2_ta_oc_core::tma_load_2d_oc(&map_w, dst, bar, 0, blk * 32);
      tc2_ta_oc_core::tma_load_2d_oc(&map_w, dst + 4096u, bar, 64, blk * 32);
    }
  };
  issue_wchunk(0, 0);
  uint32_t ph = 0u;

  const uint32_t t0 = blockIdx.x * 128u + (uint32_t)warp * 16u;
  uint32_t tok_id[2];
  uint32_t a[8][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const uint32_t tok = t0 + (uint32_t)(g8 + 8 * hh);
    tok_id[hh] = tok;
    const bool v = tok < T_u32;
    const uint32_t arow = v ? fd_L.div(tok) : 0u;
    const uint32_t bcol = v ? (tok - arow * L) : 0u;
    const size_t src = p.transposed ? ((size_t)bcol * L + arow) : (size_t)(v ? tok : 0u);
    const bool load_x = v && (!p.mask || (__ldg(p.mask + arow) && __ldg(p.mask + bcol)));
    uint4 xr[4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      xr[kb] = load_x ? ldg128(p.x + src * 128u + 32 * kb + 8 * q4) : make_uint4(0u, 0u, 0u, 0u);
    }
    float s = 0.f;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 u = xr[kb];
      s += (bf16lo(u.x) + bf16hi(u.x)) + (bf16lo(u.y) + bf16hi(u.y))
         + (bf16lo(u.z) + bf16hi(u.z)) + (bf16lo(u.w) + bf16hi(u.w));
    }
    const float mean = quad_sum(s) * (1.f / 128.f);
    float var = 0.f;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 u = xr[kb];
      float d;
      d = bf16lo(u.x) - mean; var = fmaf(d, d, var); d = bf16hi(u.x) - mean; var = fmaf(d, d, var);
      d = bf16lo(u.y) - mean; var = fmaf(d, d, var); d = bf16hi(u.y) - mean; var = fmaf(d, d, var);
      d = bf16lo(u.z) - mean; var = fmaf(d, d, var); d = bf16hi(u.z) - mean; var = fmaf(d, d, var);
      d = bf16lo(u.w) - mean; var = fmaf(d, d, var); d = bf16hi(u.w) - mean; var = fmaf(d, d, var);
    }
    const float rstd = rsqrtf(quad_sum(var) * (1.f / 128.f) + p.eps);
    if (q4 == 0 && v && p.stats != nullptr) {
      *reinterpret_cast<float2*>(p.stats + 2u * (size_t)tok) = make_float2(mean, rstd);
    }
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 u = xr[kb];
      a[2 * kb][hh]     = pack_bf16((bf16lo(u.x) - mean) * rstd, (bf16hi(u.x) - mean) * rstd);
      a[2 * kb][2 + hh] = pack_bf16((bf16lo(u.y) - mean) * rstd, (bf16hi(u.y) - mean) * rstd);
      a[2 * kb + 1][hh]     = pack_bf16((bf16lo(u.z) - mean) * rstd, (bf16hi(u.z) - mean) * rstd);
      a[2 * kb + 1][2 + hh] = pack_bf16((bf16lo(u.w) - mean) * rstd, (bf16hi(u.w) - mean) * rstd);
    }
  }
  auto lw = [&](uint32_t wbase, int row, int c16) -> uint4 {
    return lds128_v(wbase + (uint32_t)(c16 >> 3) * 4096u + (uint32_t)row * 128u +
                    (((uint32_t)(c16 & 7) ^ ((uint32_t)row & 7u)) << 4));
  };

#pragma unroll 1
  for (int blk = 0; blk < 16; ++blk) {
    const int buf = blk & 1;
    tc2_ta_oc_core::mbar_wait_parity_oc(mb_base + (uint32_t)buf * 8u, (ph >> buf) & 1u);
    ph ^= (1u << buf);
    tc2_ta_oc_core::tma_fence_async_oc();
    __syncthreads();
    if (blk < 15) issue_wchunk(blk + 1, buf ^ 1);
    else if (EMIT_BIAS || EMIT_BIAS_T) issue_wchunk(16, buf ^ 1);
    const uint32_t wbase = sb + (uint32_t)buf * kKvbFastWBytes;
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
        mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
    const int grp = blk >> 2;
    const int h_idx = blk & 3;
    bf* dst_ten = (grp == 0) ? p.q_out : ((grp == 1) ? p.k_out : ((grp == 2) ? p.v_out : p.g_out));
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      if (tok_id[hh] < T_u32) {
        const uint4 v = make_uint4(
            pack_bf16(acc[0][2 * hh], acc[0][2 * hh + 1]),
            pack_bf16(acc[1][2 * hh], acc[1][2 * hh + 1]),
            pack_bf16(acc[2][2 * hh], acc[2][2 * hh + 1]),
            pack_bf16(acc[3][2 * hh], acc[3][2 * hh + 1]));
        if (grp == 3) {
          stg128(dst_ten + (size_t)tok_id[hh] * 128u + h_idx * 32 + 8 * q4, v);
        } else {
          stg128(dst_ten + ((size_t)h_idx * LL + tok_id[hh]) * 32u + 8 * q4, v);
        }
      }
    }
  }

  if constexpr (EMIT_BIAS || EMIT_BIAS_T) {
    tc2_ta_oc_core::mbar_wait_parity_oc(mb_base, ph & 1u);
    tc2_ta_oc_core::tma_fence_async_oc();
    __syncthreads();
    float acc[4];
    acc[0] = acc[2] = bv[512 + 2 * q4];
    acc[1] = acc[3] = bv[512 + 2 * q4 + 1];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 b = lw(sb, g8, 4 * kb + q4);
      mma16816(acc, a[2 * kb], b.x, b.y);
      mma16816(acc, a[2 * kb + 1], b.z, b.w);
    }
    if (q4 < 2) {
      const bf neg = __float2bfloat16_rn(kBf16Min);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        if (tok_id[hh] < T_u32) {
          const uint32_t tk = tok_id[hh];
          const uint32_t arow = fd_L.div(tk);
          const uint32_t bcol = tk - arow * L;
          const bool kp = (p.mask == nullptr) || (__ldg(p.mask + bcol) != 0) || (bcol == 0 && any_live == 0);
          const size_t rem_t = (size_t)bcol * L + arow;
          const bf b0 = kp ? __float2bfloat16_rn(acc[2 * hh]) : neg;
          const bf b1 = kp ? __float2bfloat16_rn(acc[2 * hh + 1]) : neg;
          if constexpr (EMIT_BIAS) {
            p.bias_out[(size_t)(2 * q4) * LL + tk] = b0;
            p.bias_out[(size_t)(2 * q4 + 1) * LL + tk] = b1;
            if (p.bias_pad_out != nullptr && p.L_b > (int)L) {
              const uint32_t Lb = (uint32_t)p.L_b;
              const size_t LLb = (size_t)L * Lb;
              const size_t op = (size_t)arow * Lb + bcol;
              p.bias_pad_out[(size_t)(2 * q4) * LLb + op] = b0;
              p.bias_pad_out[(size_t)(2 * q4 + 1) * LLb + op] = b1;
              if (bcol + 1u == L) {
                const bf z0 = __float2bfloat16_rn(0.f);
                for (uint32_t pc = L; pc < Lb; ++pc) {
                  p.bias_pad_out[(size_t)(2 * q4) * LLb + (size_t)arow * Lb + pc] = z0;
                  p.bias_pad_out[(size_t)(2 * q4 + 1) * LLb + (size_t)arow * Lb + pc] = z0;
                }
              }
            }
          }
          if constexpr (EMIT_BIAS_T) {
            asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(p.bias_t_out + (size_t)(2 * q4) * LL + rem_t), "h"(*reinterpret_cast<const uint16_t*>(&b0)) : "memory");
            asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(p.bias_t_out + (size_t)(2 * q4 + 1) * LL + rem_t), "h"(*reinterpret_cast<const uint16_t*>(&b1)) : "memory");
          }
        }
      }
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#else
  (void)p; (void)fd_L; (void)map_w;
#endif
}
#endif  // CUDART_VERSION >= 12000

// -----------------------------------------------------------------------------
// Fused F2+F3 Kernel: BN=32, 4 heads, BM=32, R=2 rows/CTA, 256 thr, 2 CTAs/SM!
//   SMEM = 50,176 B (2 x 50,176 = 100,352 B <= 99 KiB!):
//     Phase 1 (FlashAttn): s_kv[32 KiB: 2 st x 4h x K32/V32] + s_b[16 KiB: 2 st x 4h x 32x32] + ctrl[1 KiB]
//     Phase 2 (Wo epilog): s_og[16 KiB: 2 rows x 32x128]      + s_wo[32 KiB: 128x128]          + ctrl[1 KiB]
//   Eliminates F3 kernel launch, O HBM re-read, and O HBM write in rec0!
// -----------------------------------------------------------------------------
struct F2F3FusedParams {
  const bf* q;                // [H, L, L, 32]
  const bf* k;                // [H, L, L, 32]
  const bf* v;                // [H, L, L, 32]
  const bf* g;                // [T, 128]
  const bf* bias;             // [H, L, L]
  const bf* wo;               // [128, 128]
  const bf* bo_bf16;          // [128]
  const bf* res;              // [T, 128] module frame nullable
  const uint8_t* seq_mask;    // [L] nullable
  const uint8_t* keep_u8;     // [L, 128] nullable
  const float* kr_ptr;        // nullable
  bf* out;                    // [T, 128] module frame
  bf* o_save;                 // [H, L, L, 32] nullable (rec1f)
  float* lse_save;            // [H, L, L] nullable (rec1f)
  bf* bias_out_opt;           // [H, L, L] nullable
  const float* ln_gamma_next;
  const float* ln_beta_next;
  const bf* w_bias_next;
  float eps_next;
  int L, transposed, bias_out_transposed, any_live, L_b;
};

static constexpr int kF23OffKV     = 0;
static constexpr int kF23BytesKV   = 2 * 4 * 4096;                     // 32,768 B
static constexpr int kF23OffB      = kF23OffKV + kF23BytesKV;
static constexpr int kF23BytesB    = 2 * 4 * 2048;                     // 16,384 B
static constexpr int kF23OffCtrl   = kF23OffB + kF23BytesB;            // 49,152 B
static constexpr int kF23BytesCtrl = 1024;
static constexpr int kF23SmemBytes = kF23OffCtrl + kF23BytesCtrl;      // 50,176 B
static_assert(kF23SmemBytes * 2 <= kMaxDynSmem99K, "2x F2F3Fused exceeds 99 KiB");

template <bool MK>
TC2_OC_DEVI void fa32_step_v(
    const uint32_t (&qa)[2][4], uint32_t kbase, uint32_t bb,
    uint32_t kbm, int lane, int qh,
    float (&acc)[4][4], float (&m)[2], float (&l)[2]) {
  const int g8 = lane >> 2, q4 = lane & 3;
  float sacc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
  tc2_ta_oc_core::score_qk_16x32(sacc, qa, kbase, lane);
  float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t u0 = lds32_v(bb + swz32(qh * 16 + g8, nt) + q4 * 4);
    const uint32_t u1 = lds32_v(bb + swz32(qh * 16 + g8 + 8, nt) + q4 * 4);
    sacc[nt][0] = fmaf(sacc[nt][0], kScl32, __fmul_rn(bf16lo(u0), kLog2E));
    sacc[nt][1] = fmaf(sacc[nt][1], kScl32, __fmul_rn(bf16hi(u0), kLog2E));
    sacc[nt][2] = fmaf(sacc[nt][2], kScl32, __fmul_rn(bf16lo(u1), kLog2E));
    sacc[nt][3] = fmaf(sacc[nt][3], kScl32, __fmul_rn(bf16hi(u1), kLog2E));
    if constexpr (MK) {
      tc2_ta_oc_core::apply_key_mask_pair(sacc[nt], kbm, q4, nt);
    }
    mx[0] = fmaxf(mx[0], fmaxf(sacc[nt][0], sacc[nt][1]));
    mx[1] = fmaxf(mx[1], fmaxf(sacc[nt][2], sacc[nt][3]));
  }
  float nm[2], mnew[2];
  bool upd[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
    const float mxl = mx[hh];
    upd[hh] = (mxl > m[hh] + kLazyTau);
    mnew[hh] = upd[hh] ? mxl : m[hh];
    nm[hh] = (mnew[hh] == -INFINITY) ? 0.f : -mnew[hh];
  }
  uint32_t pa[2][4];
  float rs[2] = {0.f, 0.f};
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const float p0 = ex2f2(__fadd_rn(sacc[nt][0], nm[0]));
    const float p1 = ex2f2(__fadd_rn(sacc[nt][1], nm[0]));
    const float p2 = ex2f2(__fadd_rn(sacc[nt][2], nm[1]));
    const float p3 = ex2f2(__fadd_rn(sacc[nt][3], nm[1]));
    rs[0] += p0 + p1;
    rs[1] += p2 + p3;
    pa[nt >> 1][(nt & 1) * 2]     = pack_bf16(p0, p1);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16(p2, p3);
  }
  if (__any_sync(0xffffffffu, upd[0] | upd[1])) {
    const float al0 = upd[0] ? ex2f2(m[0] - mnew[0]) : 1.f;
    const float al1 = upd[1] ? ex2f2(m[1] - mnew[1]) : 1.f;
    l[0] = fmaf(l[0], al0, rs[0]);
    l[1] = fmaf(l[1], al1, rs[1]);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      acc[nt][0] *= al0; acc[nt][1] *= al0;
      acc[nt][2] *= al1; acc[nt][3] *= al1;
    }
    m[0] = mnew[0];
    m[1] = mnew[1];
  } else {
    l[0] += rs[0];
    l[1] += rs[1];
  }
  const uint32_t vbase = kbase + 2048u;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t vb[4];
      ldsm_x4_t(vb, vbase + swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)));
      mma16816(acc[2 * np], pa[c], vb[0], vb[1]);
      mma16816(acc[2 * np + 1], pa[c], vb[2], vb[3]);
    }
  }
}

template <bool DROP, bool Q_TAIL, bool K_TAIL, bool EMIT_BIAS_OUT = false, bool ALIGNED_L = true>
__global__ void __launch_bounds__(256, 2)
tc2_ta_oc_f2f3_fused_kernel(const F2F3FusedParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  float* bo_s = reinterpret_cast<float*>(smem_raw + kF23OffCtrl);
  uint8_t* rl_s = reinterpret_cast<uint8_t*>(smem_raw + kF23OffCtrl + 512);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, q4 = lane & 3;
  const int qh = warp >> 2;  // 0 or 1 (16 queries each)
  const int hd = warp & 3;   // 0..3 (head)

  const int L = p.L;
  const uint32_t LL = (uint32_t)L * (uint32_t)L;
  const int q0 = blockIdx.x * 32;
  const int row0 = blockIdx.y * 2;
  const int NJ_FULL = L >> 5;
  const int NJ = K_TAIL ? ((L + 31) >> 5) : NJ_FULL;
  const int NS = 2 * NJ;

  if (tid < 128) bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
  int any_live = p.any_live;
  if constexpr (EMIT_BIAS_OUT) {
    if (p.seq_mask != nullptr && any_live < 0) {
      int found = 0;
      for (int i = tid; i < L; i += 256) if (__ldg(p.seq_mask + i) != 0) found = 1;
      any_live = __syncthreads_or(found);
    }
  }
  if (any_live < 0) any_live = 1;
  if (tid < 64) {
    const int rr = tid >> 5, qq = tid & 31;
    const int ar = row0 + rr, aq = q0 + qq;
    const bool inb = (!Q_TAIL || (ar < L && aq < L));
    rl_s[tid] = (inb && (!p.seq_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + aq) != 0))) ? 1u : 0u;
  }

  // Stage Q[2 rows, 4 heads, 32 q, 32 d] = 16,384 B into s_kv[0..16 KiB]
  {
    const int rr = tid >> 7;        // 0..1
    const int hl = (tid >> 5) & 3;  // 0..3
    const int ln = tid & 31;
    const bf* qh_p = p.q + (size_t)hl * LL * 32u + (size_t)(row0 + rr) * L * 32u;
    const bool r_live = !Q_TAIL || (row0 + rr < L);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = ln + 32 * i;
      const int tok = c >> 2, g = c & 3;
      const uint32_t dst = sbase + (uint32_t)(rr * 8192 + hl * 2048) + swz32(tok, g);
      const bf* src = qh_p + (size_t)(q0 + tok) * 32u + g * 8;
      if constexpr (!Q_TAIL) {
        cp_async16_nb(dst, src);
      } else {
        const bool live = r_live && (q0 + tok < L);
        cp_async16(dst, live ? src : p.q, live ? 16u : 0u);
      }
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t qa[2][2][4];
  const int qrow = qh * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      ldsm_x4(qa[rr][ks], sbase + (uint32_t)(rr * 8192 + hd * 2048) + swz32(qrow, 2 * ks + (lane >> 4)));
    }
  }
  __syncthreads();

  auto issue_fa_s = [&](int s) {
    if (s < NS) {
      const int j = s >> 1, rr = s & 1, st = s & 1;
      const bool r_live = !Q_TAIL || (row0 + rr < L);
      const bool k_check = K_TAIL && (j >= NJ_FULL);
      const int hl = tid >> 6;         // 0..3
      const int wh = (tid >> 5) & 1;   // 0=K, 1=V
      const int ln = tid & 31;
      const bf* base = (wh ? p.v : p.k) + (size_t)hl * LL * 32u;
      const bf* src_r = base + (size_t)(row0 + rr) * L * 32u;
      const uint32_t kvdst = sbase + kF23OffKV + (uint32_t)(st * 16384 + hl * 4096 + wh * 2048);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int c = ln + 32 * i;
        const int tok = c >> 2, g = c & 3;
        const int k_idx = j * 32 + tok;
        const bf* src = src_r + (size_t)k_idx * 32u + g * 8;
        if constexpr (!Q_TAIL && !K_TAIL) {
          cp_async16_nb(kvdst + swz32(tok, g), src);
        } else {
          const bool live = r_live && (!k_check || k_idx < L);
          cp_async16(kvdst + swz32(tok, g), live ? src : base, live ? 16u : 0u);
        }
      }
      if (rr == 0) {
        const int bh = tid >> 6, rem = tid & 63;
        const int Lb = (p.L_b > 0) ? p.L_b : L;
        const bf* b_h = p.bias + (size_t)bh * ((uint32_t)L * (uint32_t)Lb);
        const uint32_t bdst = sbase + kF23OffB + (uint32_t)((j & 1) * 8192 + bh * 2048);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int c = rem + 64 * i;
          const int br = c >> 2, gg = c & 3;
          if constexpr (ALIGNED_L) {
            const bf* bsrc = b_h + (size_t)(q0 + br) * Lb + j * 32 + gg * 8;
            if constexpr (!Q_TAIL && !K_TAIL) {
              cp_async16_nb(bdst + swz32(br, gg), bsrc);
            } else {
              const bool live = (!Q_TAIL || (q0 + br < L)) && (!k_check || (j * 32 + gg * 8 < L));
              cp_async16(bdst + swz32(br, gg), live ? bsrc : b_h, live ? 16u : 0u);
            }
          } else {
            const uint4 bv = load_bias_row_unaligned_u4(
                b_h, LL, (!Q_TAIL || (q0 + br < L)), q0 + br, L, j * 32, gg);
            sts128(bdst + swz32(br, gg), bv);
          }
        }
      }
    }
    cp_async_commit();
  };

  if (NS > 0) issue_fa_s(0);
  float acc[2][4][4], m[2][2], l[2][2];
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    m[rr][0] = m[rr][1] = -INFINITY;
    l[rr][0] = l[rr][1] = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[rr][nt][0] = acc[rr][nt][1] = acc[rr][nt][2] = acc[rr][nt][3] = 0.f;
  }

  for (int j = 0; j < NJ_FULL; ++j) {
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int s = j * 2 + rr;
      cp_async_wait<0>();
      __syncthreads();
      if (s + 1 < NS) issue_fa_s(s + 1);
      fa32_step_v<false>(qa[rr], sbase + kF23OffKV + (uint32_t)((s & 1) * 16384 + hd * 4096),
                         sbase + kF23OffB + (uint32_t)((j & 1) * 8192 + hd * 2048),
                         0xffffffffu, lane, qh, acc[rr], m[rr], l[rr]);
    }
  }
  if constexpr (K_TAIL) {
    if (NJ_FULL < NJ) {
      const int j = NJ_FULL;
      const uint32_t kbm = (L - j * 32 >= 32) ? 0xffffffffu : ((1u << (L - j * 32)) - 1u);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int s = j * 2 + rr;
        cp_async_wait<0>();
        __syncthreads();
        if (s + 1 < NS) issue_fa_s(s + 1);
        fa32_step_v<true>(qa[rr], sbase + kF23OffKV + (uint32_t)((s & 1) * 16384 + hd * 4096),
                          sbase + kF23OffB + (uint32_t)((j & 1) * 8192 + hd * 2048),
                          kbm, lane, qh, acc[rr], m[rr], l[rr]);
      }
    }
  }

  // Transition to Phase 2: s_og[0..16 KiB] + s_wo[16..48 KiB]!
  __syncthreads();
  // Overlap Wo cp.async (32 KiB -> sbase+16384) with optional o_save/lse_save + G load + s_og write!
  for (int i = tid; i < 128 * 16; i += 256) {
    cp_async16_nb(sbase + 16384u + w32_off(i >> 4, i & 15),
                  p.wo + (size_t)f1_channel(i >> 4) * 128 + (i & 15) * 8);
  }
  cp_async_commit();

  const unsigned qmask = 0xfu << (threadIdx.x & 28u);
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int ar = row0 + rr;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l[rr][hh];
      lt += __shfl_xor_sync(qmask, lt, 1);
      lt += __shfl_xor_sync(qmask, lt, 2);
      const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
      const int qr = qh * 16 + g8 + 8 * hh;
      const int aq = q0 + qr;
      const bool live_tok = rl_s[rr * 32 + qr] != 0;
      const bool inb_tok = !Q_TAIL || (ar < L && aq < L);
      const size_t tk = (size_t)ar * L + aq;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float o0 = acc[rr][nt][2 * hh] * inv;
        const float o1 = acc[rr][nt][2 * hh + 1] * inv;
        if (p.o_save != nullptr && inb_tok) {
          asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(p.o_save + ((size_t)hd * LL + tk) * 32u + 8 * nt + 2 * q4), "r"(live_tok ? pack_bf16(o0, o1) : 0u) : "memory");
        }
        uint32_t ogv = 0u;
        if (live_tok) {
          const uint32_t gv = __ldg(reinterpret_cast<const uint32_t*>(p.g + tk * 128u + hd * 32 + 8 * nt + 2 * q4));
          ogv = pack_bf16(o0 * sigmoid(bf16lo(gv)), o1 * sigmoid(bf16hi(gv)));
        }
        sts32_v(sbase + (uint32_t)rr * 8192u + swz128(qr, hd * 4 + nt) + q4 * 4, ogv);
      }
      if (p.lse_save != nullptr && q4 == 0 && inb_tok) {
        const float mm = (m[rr][hh] == -INFINITY) ? 1e38f : m[rr][hh];
        const float lv = live_tok ? (mm + log2f(lt > 0.f ? lt : 1.f)) : 1e38f;
        asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(p.lse_save + ((size_t)hd * L + ar) * L + aq), "f"(lv) : "memory");
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  // Phase 2: 8 warps = 2 rows x 2 q-halves (16 tok) x 2 col-halves (64 cols) -> 1 single pass, ZERO h_o loop!
  const int wr = warp >> 2;          // 0 or 1 (row)
  const int qt16 = (warp >> 1) & 1;  // 0 or 1 (queries 0..15 or 16..31)
  const int ho = warp & 1;           // 0 or 1 (cols 0..63 or 64..127)
  const int ar = row0 + wr;
  const uint32_t s_og_r = sbase + (uint32_t)wr * 8192u;
  const uint32_t s_wo_h = sbase + 16384u + (uint32_t)(ho * 8 * 8 * 256);

  float oacc[8][4];
#pragma unroll
  for (int ogi = 0; ogi < 2; ++ogi) {
    const int og = ho * 2 + ogi;
    const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
    const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
    oacc[4 * ogi + 0][0] = oacc[4 * ogi + 0][2] = b0.x; oacc[4 * ogi + 0][1] = oacc[4 * ogi + 0][3] = b0.y;
    oacc[4 * ogi + 1][0] = oacc[4 * ogi + 1][2] = b0.z; oacc[4 * ogi + 1][1] = oacc[4 * ogi + 1][3] = b0.w;
    oacc[4 * ogi + 2][0] = oacc[4 * ogi + 2][2] = b1.x; oacc[4 * ogi + 2][1] = oacc[4 * ogi + 2][3] = b1.y;
    oacc[4 * ogi + 3][0] = oacc[4 * ogi + 3][2] = b1.z; oacc[4 * ogi + 3][1] = oacc[4 * ogi + 3][3] = b1.w;
  }
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const uint4 u0 = lds128_v(s_og_r + swz128(qt16 * 16 + g8, 4 * kb + q4));
    const uint4 u1 = lds128_v(s_og_r + swz128(qt16 * 16 + g8 + 8, 4 * kb + q4));
    const uint32_t a0[4] = {u0.x, u1.x, u0.y, u1.y};
    const uint32_t a1[4] = {u0.z, u1.z, u0.w, u1.w};
    const uint32_t wk = s_wo_h + w32_off(g8, 4 * kb + q4);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const uint4 bc = lds128_ro(wk + (uint32_t)nt * 8u * 256u);
      mma16816(oacc[nt], a0, bc.x, bc.y);
      mma16816(oacc[nt], a1, bc.z, bc.w);
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int qr = qt16 * 16 + g8 + 8 * hh;
    const int aq = q0 + qr;
    if (Q_TAIL && (ar >= L || aq >= L)) continue;
    const size_t drow = p.transposed ? ((size_t)aq * L + ar) : ((size_t)ar * L + aq);
    const bool live = rl_s[wr * 32 + qr] != 0;
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = ho * 2 + ogi;
      uint4 v;
      if (live) {
        v.x = pack_bf16(oacc[4 * ogi + 0][2 * hh], oacc[4 * ogi + 0][2 * hh + 1]);
        v.y = pack_bf16(oacc[4 * ogi + 1][2 * hh], oacc[4 * ogi + 1][2 * hh + 1]);
        v.z = pack_bf16(oacc[4 * ogi + 2][2 * hh], oacc[4 * ogi + 2][2 * hh + 1]);
        v.w = pack_bf16(oacc[4 * ogi + 3][2 * hh], oacc[4 * ogi + 3][2 * hh + 1]);
        if constexpr (DROP) {
          const float inv_kr = 1.f / __ldg(p.kr_ptr);
          const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)aq * 128u + 32 * og + 8 * q4));
          v = tc2_ta_oc_core::apply_keep_u8_u4(v, kv, inv_kr);
        }
        if (p.res != nullptr) {
          const uint4 r = ldg128(p.res + drow * 128u + 32 * og + 8 * q4);
          v = make_uint4(add_bf16x2(r.x, v.x), add_bf16x2(r.y, v.y),
                         add_bf16x2(r.z, v.z), add_bf16x2(r.w, v.w));
        }
      } else {
        v = make_uint4(0u, 0u, 0u, 0u);
      }
      stg128(p.out + drow * 128u + 32 * og + 8 * q4, v);
    }
  }
  if constexpr (EMIT_BIAS_OUT) {
    __syncthreads();
    if (ho == 0) {
      const int row_base = blockIdx.y * 2 + wr;
      const int q_base = blockIdx.x * 32 + qt16 * 16 + g8;
      for (int hh = 0; hh < 2; ++hh) {
        const int aq_l = q_base + 8 * hh;
        if (Q_TAIL && (row_base >= L || aq_l >= L)) continue;
        const size_t drow_l = p.transposed ? ((size_t)aq_l * L + row_base) : ((size_t)row_base * L + aq_l);
        float s = 0.f;
        for (int og = 0; og < 4; ++og) {
          const uint4 ov = *reinterpret_cast<const uint4*>(p.out + drow_l * 128u + 32 * og + 8 * q4);
          s += (bf16lo(ov.x) + bf16hi(ov.x)) + (bf16lo(ov.y) + bf16hi(ov.y))
             + (bf16lo(ov.z) + bf16hi(ov.z)) + (bf16lo(ov.w) + bf16hi(ov.w));
        }
        const float mean = quad_sum(s) * (1.f / 128.f);
        float var = 0.f;
        for (int og = 0; og < 4; ++og) {
          const uint4 ov = *reinterpret_cast<const uint4*>(p.out + drow_l * 128u + 32 * og + 8 * q4);
          const uint32_t w[4] = {ov.x, ov.y, ov.z, ov.w};
          for (int e = 0; e < 4; ++e) {
            const float d0 = bf16lo(w[e]) - mean, d1 = bf16hi(w[e]) - mean;
            var = fmaf(d0, d0, fmaf(d1, d1, var));
          }
        }
        const float rstd = rsqrtf(quad_sum(var) * (1.f / 128.f) + p.eps_next);
        float dots[4] = {0.f, 0.f, 0.f, 0.f};
        for (int og = 0; og < 4; ++og) {
          const int c = 32 * og + 8 * q4;
          const uint4 ov = *reinterpret_cast<const uint4*>(p.out + drow_l * 128u + c);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.ln_gamma_next + c));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.ln_gamma_next + c + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.ln_beta_next + c));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.ln_beta_next + c + 4));
          const float xn[8] = {
            __bfloat162float(__float2bfloat16_rn((bf16lo(ov.x) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16hi(ov.x) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16lo(ov.y) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16hi(ov.y) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16lo(ov.z) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16hi(ov.z) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16lo(ov.w) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16hi(ov.w) - mean) * rstd)),
          };
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const uint4 wbv = __ldg(reinterpret_cast<const uint4*>(p.w_bias_next + h * 128 + c));
            const float w[8] = {
              bf16lo(wbv.x), bf16hi(wbv.x), bf16lo(wbv.y), bf16hi(wbv.y),
              bf16lo(wbv.z), bf16hi(wbv.z), bf16lo(wbv.w), bf16hi(wbv.w),
            };
            const float gs[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            const float bs[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            float acc_h = dots[h];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const float wf = __bfloat162float(__float2bfloat16_rn(gs[e] * w[e]));
              acc_h = fmaf(bs[e], w[e], fmaf(xn[e], wf, acc_h));
            }
            dots[h] = acc_h;
          }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) dots[h] = quad_sum(dots[h]);
        if (q4 == 0) {
          const int a_mod = p.transposed ? aq_l : row_base;
          const int b_mod = p.transposed ? row_base : aq_l;
          const int dst_r = p.bias_out_transposed ? b_mod : a_mod;
          const int dst_c = p.bias_out_transposed ? a_mod : b_mod;
          const bool keep_next = (p.seq_mask == nullptr) || (__ldg(p.seq_mask + dst_c) != 0) ||
                                 (dst_c == 0 && any_live == 0);
          const size_t dst = (size_t)dst_r * L + dst_c;
          const bf neg = __float2bfloat16_rn(kBf16Min);
#pragma unroll
          for (int h = 0; h < 4; ++h)
            p.bias_out_opt[(size_t)h * LL + dst] = keep_next ? __float2bfloat16_rn(dots[h]) : neg;
        }
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Persistent B3_fused (QKVG only, 80 KiB SMEM, 1 CTA/SM, 256 thr):
//   Transposes Wo^T (32 KiB) and loads W_G (32 KiB) ONCE per SM across all tiles!
//   Cuts Wo transpose work by 4x at L=208 and 20x at L=464!
// -----------------------------------------------------------------------------
static constexpr int kB3PersistSmem = 64 * 1024 + 16 * 1024;  // 81,920 B (80 KiB <= 99 KiB!)
static_assert(kB3PersistSmem <= kMaxDynSmem99K, "B3Persist exceeds 99 KiB");

template <bool DROP>
__global__ void __launch_bounds__(256, 1)
tc2_ta_oc_b3_persist_kernel(const B3FusedParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  constexpr uint32_t s_wot = 0u;
  constexpr uint32_t s_wg  = 32768u;
  constexpr uint32_t s_act = 65536u;
  const int tid = threadIdx.x, warp_all = tid >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int h_o = warp_all >> 2;
  const int warp = warp_all & 3;
  tc2::trunk::l2_pdl::pdl_wait();

  // Load & transpose Wo ONCE, and load wp_b1[6..7] (W_G) ONCE!
  for (int i = tid; i < 2 * 128 * 8; i += 256) {
    const int buf = i >> 10, loc = i & 1023;
    const bf* src = p.wp_b1 + (size_t)(6 + buf) * 128u * 64u;
    cp_async16_nb(sbase + s_wg + (uint32_t)buf * 16384u + b1_woff(loc >> 3, loc & 7),
                  src + (size_t)(loc >> 3) * 64 + (loc & 7) * 8);
  }
  cp_async_commit();
  for (int i = tid; i < 128 * 16; i += 256) {
    const int k_out = i >> 4, cg = i & 15;
    const uint4 wv = ldg128(p.wo + (size_t)k_out * 128u + cg * 8);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int c0 = cg * 8 + 2 * e;
      const uint32_t s0 = (uint32_t)f1_channel(c0), s1 = (uint32_t)f1_channel(c0 + 1);
      const uint32_t dst0 = s0 * 256u + (((k_out >> 3) ^ ((s0 & 1u) << 2)) << 4) + (uint32_t)((k_out & 7) * 2);
      const uint32_t dst1 = s1 * 256u + (((k_out >> 3) ^ ((s1 & 1u) << 2)) << 4) + (uint32_t)((k_out & 7) * 2);
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(sbase + s_wot + dst0), "h"((uint16_t)(ww[e] & 0xffffu)) : "memory");
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(sbase + s_wot + dst1), "h"((uint16_t)(ww[e] >> 16)) : "memory");
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  const unsigned L = (unsigned)p.L;
  const unsigned Lb = (p.L_b > 0) ? (unsigned)p.L_b : L;
  const size_t LL = (size_t)L * L;
  const size_t LLb = (size_t)L * Lb;
  const size_t nblk = (p.T + 63u) / 64u;
  uint32_t wb_f1[4], wb_b1[2];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb_f1[kb] = w32_off(g8, 4 * kb + q4);
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) wb_b1[kb] = b1_woff(g8, 4 * kb + q4);
  const uint32_t w_half = sbase + s_wot + (uint32_t)(h_o * 8 * 8 * 256);

  for (size_t blk = (size_t)blockIdx.x; blk < nblk; blk += (size_t)gridDim.x) {
    if (tid < 64 && Lb == L && p.db_f32 != nullptr) {
      const size_t tk_z = blk * 64u + (size_t)tid;
      if (tk_z < p.T) {
        p.db_f32[tk_z] = 0.f;
        p.db_f32[LL + tk_z] = 0.f;
        p.db_f32[2u * LL + tk_z] = 0.f;
        p.db_f32[3u * LL + tk_z] = 0.f;
      }
    }
    const size_t t0 = blk * 64u + (size_t)warp * 16u;
    size_t tk_h[2], drow[2];
    unsigned bcol_h[2];
    bool valid[2], rlive[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const size_t tk = t0 + g8 + 8 * hh;
      tk_h[hh] = tk;
      valid[hh] = tk < p.T;
      const unsigned ar = valid[hh] ? (unsigned)(tk / L) : 0u;
      const unsigned bc = valid[hh] ? (unsigned)(tk - (size_t)ar * L) : 0u;
      bcol_h[hh] = bc;
      drow[hh] = p.transposed ? ((size_t)bc * L + ar) : (valid[hh] ? tk : 0);
      rlive[hh] = valid[hh] && (!p.seq_mask || (__ldg(p.seq_mask + ar) != 0 && __ldg(p.seq_mask + bc) != 0));
    }
    uint32_t a[8][4];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        uint4 dv = rlive[hh] ? ldg128(p.dout + drow[hh] * 128u + 32 * kb + 8 * q4) : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (DROP) {
          if (rlive[hh]) {
            const float inv_kr = 1.f / __ldg(p.kr_ptr);
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)bcol_h[hh] * 128u + 32 * kb + 8 * q4));
            dv = tc2_ta_oc_core::apply_keep_u8_u4(dv, kv, inv_kr);
          }
        }
        a[2 * kb][hh] = dv.x; a[2 * kb][2 + hh] = dv.y;
        a[2 * kb + 1][hh] = dv.z; a[2 * kb + 1][2 + hh] = dv.w;
      }
    }
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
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
        mma16816(acc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(acc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = h_o * 2 + ogi;
      float dl[2] = {0.f, 0.f};
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int lr = warp * 16 + g8 + 8 * hh;
        uint32_t d_o[4] = {}, d_g[4] = {};
        if (rlive[hh]) {
          const uint4 ou = ldg128(p.o + ((size_t)og * LL + tk_h[hh]) * 32u + 8 * q4);
          const uint4 gu = ldg128(p.g + tk_h[hh] * 128u + 32 * og + 8 * q4);
          const uint32_t ow[4] = {ou.x, ou.y, ou.z, ou.w};
          const uint32_t gw[4] = {gu.x, gu.y, gu.z, gu.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            tc2_ta_oc_core::eval_gate_bwd_pair(
                acc[4 * ogi + j][2 * hh], acc[4 * ogi + j][2 * hh + 1],
                bf16lo(ow[j]), bf16hi(ow[j]), gw[j], d_o[j], d_g[j], dl[hh]);
          }
        }
        const float dsum = quad_sum(dl[hh]);
        if (valid[hh]) {
          stg128(p.dov + ((size_t)og * LL + tk_h[hh]) * 32u + 8 * q4, make_uint4(d_o[0], d_o[1], d_o[2], d_o[3]));
          sts128_v(sbase + s_act + (uint32_t)lr * 256u + (uint32_t)(4 * og + q4) * 16u,
                   make_uint4(d_g[0], d_g[1], d_g[2], d_g[3]));
          if (p.delta != nullptr && q4 == 0) {
            if (Lb == L) {
              p.delta[(size_t)og * LL + tk_h[hh]] = dsum;
            } else {
              const unsigned ar_d = (unsigned)(tk_h[hh] / L);
              const unsigned bc_d = (unsigned)(tk_h[hh] - (size_t)ar_d * L);
              p.delta[(size_t)og * LLb + (size_t)ar_d * Lb + bc_d] = dsum;
            }
          }
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint32_t wbase = sbase + s_wg + (uint32_t)b * 16384u + (uint32_t)(h_o * 8 * 8 * 128);
      uint32_t ga[4][4];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int lr = warp * 16 + g8 + 8 * hh;
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
          const uint4 u = rlive[hh]
              ? lds128_v(sbase + s_act + (uint32_t)lr * 256u + (uint32_t)(8 * b + 4 * kb + q4) * 16u)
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
          mma16816(acc[nt], ga[2 * kb], bc.x, bc.y);
          mma16816(acc[nt], ga[2 * kb + 1], bc.z, bc.w);
        }
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      if (!valid[hh]) continue;
#pragma unroll
      for (int ogi = 0; ogi < 2; ++ogi) {
        const int og = h_o * 2 + ogi;
        uint4 v = rlive[hh] ? make_uint4(
            pack_bf16(acc[4 * ogi + 0][2 * hh], acc[4 * ogi + 0][2 * hh + 1]),
            pack_bf16(acc[4 * ogi + 1][2 * hh], acc[4 * ogi + 1][2 * hh + 1]),
            pack_bf16(acc[4 * ogi + 2][2 * hh], acc[4 * ogi + 2][2 * hh + 1]),
            pack_bf16(acc[4 * ogi + 3][2 * hh], acc[4 * ogi + 3][2 * hh + 1]))
          : make_uint4(0u, 0u, 0u, 0u);
        stg128(p.dxg + tk_h[hh] * 128u + 32 * og + 8 * q4, v);
      }
    }
    __syncthreads();  // Protect s_act before next persistent tile overwrites it!
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Fused BM=64 F2+F3 Kernel: BM=64, BN=32, R=1 row, 2-heads-parallel (hg=0,1),
//   256 thr (8 warps), 2 CTAs/SM = 16 warps/SM, 50,176 B SMEM!
//   - Exact BM=64 Q-reuse (1.75x less K/V traffic than BM=32 f2f3_fused!)
//   - Full double-buffered NST=2 K/V/B pipeline!
//   - Overlaps Wo (32 KiB) cp.async with hg=1 o_save/lse_save/G load/s_og write!
//   - ZERO F3 launch, ZERO O HBM re-read, ZERO O write in rec0!
// -----------------------------------------------------------------------------
static constexpr int kB64OffKV     = 0;
static constexpr int kB64BytesKV   = 2 * 2 * 4096;                   // 16,384 B
static constexpr int kB64OffB      = kB64OffKV + kB64BytesKV;
static constexpr int kB64BytesB    = 2 * 2 * 4096;                   // 16,384 B
static constexpr int kB64OffOg     = kB64OffB + kB64BytesB;          // 32,768 B
static constexpr int kB64BytesOg   = 64 * 128 * 2;                   // 16,384 B
static constexpr int kB64OffCtrl   = kB64OffOg + kB64BytesOg;        // 49,152 B
static constexpr int kB64SmemBytes = kB64OffCtrl + 1024;             // 50,176 B
static_assert(kB64SmemBytes * 2 <= kMaxDynSmem99K, "2x bm64_f2f3 exceeds 99 KiB");

template <bool DROP, bool Q_TAIL, bool K_TAIL, bool EMIT_BIAS_OUT = false, bool ALIGNED_L = true>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
__global__ void __launch_bounds__(256, K_TAIL ? 1 : 2)
#else
__global__ void __launch_bounds__(256, 2)
#endif
tc2_ta_oc_bm64_f2f3_kernel(const F2F3FusedParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  float* bo_s = reinterpret_cast<float*>(smem_raw + kB64OffCtrl);
  uint8_t* rl_s = reinterpret_cast<uint8_t*>(smem_raw + kB64OffCtrl + 512);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, q4 = lane & 3;
  const int hl_w = warp >> 2;  // 0..1 (head within pair)
  const int qh = warp & 3;     // 0..3 (16 queries each -> BM=64!)
  tc2::trunk::l2_pdl::pdl_wait();

  const int L = p.L;
  const uint32_t LL = (uint32_t)L * (uint32_t)L;
  const int q0 = blockIdx.x * 64;
  const int row = blockIdx.y;
  const int NJ_FULL = L >> 5;
  const int NJ = K_TAIL ? ((L + 31) >> 5) : NJ_FULL;

  if (tid < 128) bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
  int any_live = p.any_live;
  if constexpr (EMIT_BIAS_OUT) {
    if (p.seq_mask != nullptr && any_live < 0) {
      int found = 0;
      for (int i = tid; i < L; i += 256) if (__ldg(p.seq_mask + i) != 0) found = 1;
      any_live = __syncthreads_or(found);
    }
  }
  if (any_live < 0) any_live = 1;
  if (tid < 64) {
    const int aq = q0 + tid;
    const bool inb = (!Q_TAIL || aq < L);
    rl_s[tid] = (inb && (!p.seq_mask || (__ldg(p.seq_mask + row) != 0 && __ldg(p.seq_mask + aq) != 0))) ? 1u : 0u;
  }

  const unsigned qmask = 0xfu << (threadIdx.x & 28u);
  const int qrow = qh * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);

#pragma unroll 1
  for (int hg = 0; hg < 2; ++hg) {
    const int hd = 2 * hg + hl_w;
    // Stage Q[2 heads, 64 q, 32 d] = 8,192 B into s_kv[0..8 KiB]
    {
      const int hl = tid >> 7, ln = tid & 127;
      const bf* qh_p = p.q + (size_t)(2 * hg + hl) * LL * 32u + (size_t)row * L * 32u;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = ln + 128 * i;
        const int tok = c >> 2, g = c & 3;
        const uint32_t dst = sbase + (uint32_t)(hl * 4096) + swz32(tok, g);
        const bf* src = qh_p + (size_t)(q0 + tok) * 32u + g * 8;
        if constexpr (!Q_TAIL) cp_async16_nb(dst, src);
        else {
          const bool live = (q0 + tok < L);
          cp_async16(dst, live ? src : p.q, live ? 16u : 0u);
        }
      }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t qa[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      ldsm_x4(qa[ks], sbase + (uint32_t)(hl_w * 4096) + swz32(qrow, 2 * ks + (lane >> 4)));
    }
    __syncthreads();

    auto issue_j = [&](int j) {
      if (j < NJ) {
        const int st = j & 1;
        const bool k_check = K_TAIL && (j >= NJ_FULL);
        {
          const int hl = tid >> 7, wh = (tid >> 6) & 1, ln = tid & 63;
          const bf* base = (wh ? p.v : p.k) + (size_t)(2 * hg + hl) * LL * 32u;
          const bf* src_r = base + (size_t)row * L * 32u;
          const uint32_t kvdst = sbase + kB64OffKV + (uint32_t)(st * 8192 + hl * 4096 + wh * 2048);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int c = ln + 64 * i;
            const int tok = c >> 2, g = c & 3;
            const int k_idx = j * 32 + tok;
            const bf* src = src_r + (size_t)k_idx * 32u + g * 8;
            if constexpr (!K_TAIL) cp_async16_nb(kvdst + swz32(tok, g), src);
            else {
              const bool live = !k_check || k_idx < L;
              cp_async16(kvdst + swz32(tok, g), live ? src : base, live ? 16u : 0u);
            }
          }
        }
        {
          const int bh = tid >> 7, rem = tid & 127;
          const int Lb = (p.L_b > 0) ? p.L_b : L;
          const bf* b_h = p.bias + (size_t)(2 * hg + bh) * ((uint32_t)L * (uint32_t)Lb);
          const uint32_t bdst = sbase + kB64OffB + (uint32_t)(st * 8192 + bh * 4096);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int c = rem + 128 * i;
            const int br = c >> 2, gg = c & 3;
            if constexpr (ALIGNED_L) {
              const bf* bsrc = b_h + (size_t)(q0 + br) * Lb + j * 32 + gg * 8;
              if constexpr (!Q_TAIL && !K_TAIL) cp_async16_nb(bdst + swz32(br, gg), bsrc);
              else {
                const bool live = (!Q_TAIL || (q0 + br < L)) && (!k_check || (j * 32 + gg * 8 < L));
                cp_async16(bdst + swz32(br, gg), live ? bsrc : b_h, live ? 16u : 0u);
              }
            } else {
              const uint4 bv = load_bias_row_unaligned_u4(
                  b_h, LL, (!Q_TAIL || (q0 + br < L)), q0 + br, L, j * 32, gg);
              sts128(bdst + swz32(br, gg), bv);
            }
          }
        }
      }
      cp_async_commit();
    };

    if (NJ > 0) issue_j(0);
    float acc[4][4];
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

    for (int j = 0; j < NJ_FULL; ++j) {
      cp_async_wait<0>();
      __syncthreads();
      if (j + 1 < NJ) issue_j(j + 1);
      fa32_step_v<false>(qa, sbase + kB64OffKV + (uint32_t)((j & 1) * 8192 + hl_w * 4096),
                         sbase + kB64OffB + (uint32_t)((j & 1) * 8192 + hl_w * 4096),
                         0xffffffffu, lane, qh, acc, m, l);
    }
    if constexpr (K_TAIL) {
      if (NJ_FULL < NJ) {
        const int j = NJ_FULL;
        const uint32_t kbm = (L - j * 32 >= 32) ? 0xffffffffu : ((1u << (L - j * 32)) - 1u);
        cp_async_wait<0>();
        __syncthreads();
        fa32_step_v<true>(qa, sbase + kB64OffKV + (uint32_t)((j & 1) * 8192 + hl_w * 4096),
                          sbase + kB64OffB + (uint32_t)((j & 1) * 8192 + hl_w * 4096),
                          kbm, lane, qh, acc, m, l);
      }
    }

    if (hg == 1) {
      // Done reading s_kv + s_b [0..32 KiB]! Overlap Wo (32 KiB) cp.async with hg=1 epilogue!
      __syncthreads();
      for (int i = tid; i < 128 * 16; i += 256) {
        cp_async16_nb(sbase + w32_off(i >> 4, i & 15),
                      p.wo + (size_t)f1_channel(i >> 4) * 128 + (i & 15) * 8);
      }
      cp_async_commit();
    }

#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l[hh];
      lt += __shfl_xor_sync(qmask, lt, 1);
      lt += __shfl_xor_sync(qmask, lt, 2);
      const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
      const int qr = qh * 16 + g8 + 8 * hh;
      const int aq = q0 + qr;
      const bool live_tok = rl_s[qr] != 0;
      const bool inb_tok = !Q_TAIL || aq < L;
      const size_t tk = (size_t)row * L + aq;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float o0 = acc[nt][2 * hh] * inv;
        const float o1 = acc[nt][2 * hh + 1] * inv;
        if (p.o_save != nullptr && inb_tok) {
          asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(p.o_save + ((size_t)hd * LL + tk) * 32u + 8 * nt + 2 * q4), "r"(live_tok ? pack_bf16(o0, o1) : 0u) : "memory");
        }
        uint32_t ogv = 0u;
        if (live_tok) {
          const uint32_t gv = __ldg(reinterpret_cast<const uint32_t*>(p.g + tk * 128u + hd * 32 + 8 * nt + 2 * q4));
          ogv = pack_bf16(o0 * sigmoid(bf16lo(gv)), o1 * sigmoid(bf16hi(gv)));
        }
        sts32_v(sbase + kB64OffOg + swz128(qr, hd * 4 + nt) + q4 * 4, ogv);
      }
      if (p.lse_save != nullptr && q4 == 0 && inb_tok) {
        const float mm = (m[hh] == -INFINITY) ? 1e38f : m[hh];
        const float lv = live_tok ? (mm + log2f(lt > 0.f ? lt : 1.f)) : 1e38f;
        asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(p.lse_save + ((size_t)hd * L + row) * L + aq), "f"(lv) : "memory");
      }
    }
    if (hg == 0) __syncthreads();
  }

  // Phase 2: 8 warps = 4 q-quarters (16q each) x 2 col-halves (64 cols each), single pass over Wo!
  cp_async_wait<0>();
  __syncthreads();
  const int qt16 = warp >> 1;  // 0..3
  const int ho = warp & 1;     // 0..1
  const uint32_t s_wo_h = sbase + (uint32_t)(ho * 8 * 8 * 256);

  uint32_t a[8][4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const uint4 u0 = lds128_v(sbase + kB64OffOg + swz128(qt16 * 16 + g8, 4 * kb + q4));
    const uint4 u1 = lds128_v(sbase + kB64OffOg + swz128(qt16 * 16 + g8 + 8, 4 * kb + q4));
    a[2 * kb][0] = u0.x; a[2 * kb][1] = u1.x; a[2 * kb][2] = u0.y; a[2 * kb][3] = u1.y;
    a[2 * kb + 1][0] = u0.z; a[2 * kb + 1][1] = u1.z; a[2 * kb + 1][2] = u0.w; a[2 * kb + 1][3] = u1.w;
  }
  float oacc[8][4];
#pragma unroll
  for (int ogi = 0; ogi < 2; ++ogi) {
    const int og = ho * 2 + ogi;
    const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
    const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
    oacc[4 * ogi + 0][0] = oacc[4 * ogi + 0][2] = b0.x; oacc[4 * ogi + 0][1] = oacc[4 * ogi + 0][3] = b0.y;
    oacc[4 * ogi + 1][0] = oacc[4 * ogi + 1][2] = b0.z; oacc[4 * ogi + 1][1] = oacc[4 * ogi + 1][3] = b0.w;
    oacc[4 * ogi + 2][0] = oacc[4 * ogi + 2][2] = b1.x; oacc[4 * ogi + 2][1] = oacc[4 * ogi + 2][3] = b1.y;
    oacc[4 * ogi + 3][0] = oacc[4 * ogi + 3][2] = b1.z; oacc[4 * ogi + 3][1] = oacc[4 * ogi + 3][3] = b1.w;
  }
  uint32_t wb[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb[kb] = s_wo_h + w32_off(g8, 4 * kb + q4);
  uint4 bn = lds128_ro(wb[0]);
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const uint4 bc = bn;
      if (kb * 8 + nt < 31) {
        const int nxt = kb * 8 + nt + 1;
        bn = lds128_ro(wb[nxt >> 3] + (nxt & 7) * 8 * 256);
      }
      mma16816(oacc[nt], a[2 * kb], bc.x, bc.y);
      mma16816(oacc[nt], a[2 * kb + 1], bc.z, bc.w);
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int qr = qt16 * 16 + g8 + 8 * hh;
    const int aq = q0 + qr;
    if (Q_TAIL && aq >= L) continue;
    const size_t drow = p.transposed ? ((size_t)aq * L + row) : ((size_t)row * L + aq);
    const bool live = rl_s[qr] != 0;
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = ho * 2 + ogi;
      uint4 v;
      if (live) {
        v.x = pack_bf16(oacc[4 * ogi + 0][2 * hh], oacc[4 * ogi + 0][2 * hh + 1]);
        v.y = pack_bf16(oacc[4 * ogi + 1][2 * hh], oacc[4 * ogi + 1][2 * hh + 1]);
        v.z = pack_bf16(oacc[4 * ogi + 2][2 * hh], oacc[4 * ogi + 2][2 * hh + 1]);
        v.w = pack_bf16(oacc[4 * ogi + 3][2 * hh], oacc[4 * ogi + 3][2 * hh + 1]);
        if constexpr (DROP) {
          const float inv_kr = 1.f / __ldg(p.kr_ptr);
          const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)aq * 128u + 32 * og + 8 * q4));
          v = tc2_ta_oc_core::apply_keep_u8_u4(v, kv, inv_kr);
        }
        if (p.res != nullptr) {
          const uint4 r = ldg128(p.res + drow * 128u + 32 * og + 8 * q4);
          v = make_uint4(add_bf16x2(r.x, v.x), add_bf16x2(r.y, v.y),
                         add_bf16x2(r.z, v.z), add_bf16x2(r.w, v.w));
        }
      } else {
        v = make_uint4(0u, 0u, 0u, 0u);
      }
      stg128(p.out + drow * 128u + 32 * og + 8 * q4, v);
    }
  }
  if constexpr (EMIT_BIAS_OUT) {
    __syncthreads();
    if (ho == 0) {
      for (int hh = 0; hh < 2; ++hh) {
        const int aq_l = blockIdx.x * 64 + qt16 * 16 + g8 + 8 * hh;
        if (Q_TAIL && aq_l >= L) continue;
        const size_t drow_l = p.transposed ? ((size_t)aq_l * L + row) : ((size_t)row * L + aq_l);
        float s = 0.f;
        for (int og = 0; og < 4; ++og) {
          const uint4 ov = *reinterpret_cast<const uint4*>(p.out + drow_l * 128u + 32 * og + 8 * q4);
          s += (bf16lo(ov.x) + bf16hi(ov.x)) + (bf16lo(ov.y) + bf16hi(ov.y))
             + (bf16lo(ov.z) + bf16hi(ov.z)) + (bf16lo(ov.w) + bf16hi(ov.w));
        }
        const float mean = quad_sum(s) * (1.f / 128.f);
        float var = 0.f;
        for (int og = 0; og < 4; ++og) {
          const uint4 ov = *reinterpret_cast<const uint4*>(p.out + drow_l * 128u + 32 * og + 8 * q4);
          const uint32_t w[4] = {ov.x, ov.y, ov.z, ov.w};
          for (int e = 0; e < 4; ++e) {
            const float d0 = bf16lo(w[e]) - mean, d1 = bf16hi(w[e]) - mean;
            var = fmaf(d0, d0, fmaf(d1, d1, var));
          }
        }
        const float rstd = rsqrtf(quad_sum(var) * (1.f / 128.f) + p.eps_next);
        float dots[4] = {0.f, 0.f, 0.f, 0.f};
        for (int og = 0; og < 4; ++og) {
          const int c = 32 * og + 8 * q4;
          const uint4 ov = *reinterpret_cast<const uint4*>(p.out + drow_l * 128u + c);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.ln_gamma_next + c));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.ln_gamma_next + c + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.ln_beta_next + c));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.ln_beta_next + c + 4));
          const float xn[8] = {
            __bfloat162float(__float2bfloat16_rn((bf16lo(ov.x) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16hi(ov.x) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16lo(ov.y) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16hi(ov.y) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16lo(ov.z) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16hi(ov.z) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16lo(ov.w) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16hi(ov.w) - mean) * rstd)),
          };
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const uint4 wbv = __ldg(reinterpret_cast<const uint4*>(p.w_bias_next + h * 128 + c));
            const float w[8] = {
              bf16lo(wbv.x), bf16hi(wbv.x), bf16lo(wbv.y), bf16hi(wbv.y),
              bf16lo(wbv.z), bf16hi(wbv.z), bf16lo(wbv.w), bf16hi(wbv.w),
            };
            const float gs[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            const float bs[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            float acc_h = dots[h];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const float wf = __bfloat162float(__float2bfloat16_rn(gs[e] * w[e]));
              acc_h = fmaf(bs[e], w[e], fmaf(xn[e], wf, acc_h));
            }
            dots[h] = acc_h;
          }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) dots[h] = quad_sum(dots[h]);
        if (q4 == 0) {
          const int a_mod = p.transposed ? aq_l : row;
          const int b_mod = p.transposed ? row : aq_l;
          const int dst_r = p.bias_out_transposed ? b_mod : a_mod;
          const int dst_c = p.bias_out_transposed ? a_mod : b_mod;
          const bool keep_next = (p.seq_mask == nullptr) || (__ldg(p.seq_mask + dst_c) != 0) ||
                                 (dst_c == 0 && any_live == 0);
          const size_t dst = (size_t)dst_r * L + dst_c;
          const bf neg = __float2bfloat16_rn(kBf16Min);
#pragma unroll
          for (int h = 0; h < 4; ++h)
            p.bias_out_opt[(size_t)h * LL + dst] = keep_next ? __float2bfloat16_rn(dots[h]) : neg;
        }
      }
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// Single-launch Folded-Fringe BM=64+16 F2+F3 Kernel (for 0 < L % 64 <= 16, e.g. L=195, 200, 208):
//   grid = (nfull, L, 1) -> 585 CTAs @ 195 / 600 @ 200 / 624 @ 208 (ZERO Wave 3 on PRO 6000 & 5090!).
//   Schedules qt = nfull - 1 FIRST (blockIdx.x == 0) so Wave 1 hides the +rem_q fringe!
//   Part 1: Exact 0-spill BM=64, R=1, 2-heads-parallel (swz128, 50,176 B, 2 CTAs/SM).
//   Part 2 (is_ext only): Reuses freed 49 KiB SMEM for rem_q (1..16) queries with ALL 4 HEADS IN PARALLEL
// ZERO-SPILL standalone fringe16 F2+F3 kernel (for rem_q in 1..16, called after bm64_f2f3 nfull tiles):
//   All 4 heads in parallel, grid = (1, L), 256 thr, 2 CTAs/SM, SMEM = 44,032 B (0 B stack, 0 B spills!).
template <bool DROP, bool EMIT_BIAS_OUT = false, bool ALIGNED_L = true>
__global__ void __launch_bounds__(256, 2)
tc2_ta_oc_bm64_f2f3_fringe16_kernel(const F2F3FusedParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  constexpr uint32_t kExtOffKV   = 0u;      // 32,768 B
  constexpr uint32_t kExtOffB    = 32768u;  // 8,192 B
  constexpr uint32_t kExtOffOg   = 40960u;  // 4,096 B
  constexpr uint32_t kExtOffCtrl = 45056u;  // 1,024 B (total 46,080 B <= 50,176 B)
  float* bo_s = reinterpret_cast<float*>(smem_raw + kExtOffCtrl);
  uint8_t* rl_ext = reinterpret_cast<uint8_t*>(smem_raw + kExtOffCtrl + 512);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, q4 = lane & 3;
  const int L = p.L, Lb = (p.L_b > 0) ? p.L_b : L;
  const uint32_t LL = (uint32_t)L * (uint32_t)L;
  const uint32_t LLb = (uint32_t)L * (uint32_t)Lb;
  const int nfull = L >> 6;
  const int q0_ext = nfull * 64;
  tc2::trunk::l2_pdl::pdl_wait();
  const int rem_q = L - q0_ext;
  const int row = blockIdx.y;
  const int NJ_FULL = L >> 5;
  const int NJ = (L + 31) >> 5;

  if (tid < 128) bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
  int any_live = p.any_live;
  if constexpr (EMIT_BIAS_OUT) {
    if (p.seq_mask != nullptr && any_live < 0) {
      int found = 0;
      for (int i = tid; i < L; i += 256) if (__ldg(p.seq_mask + i) != 0) found = 1;
      any_live = __syncthreads_or(found);
    }
  }
  if (any_live < 0) any_live = 1;
  const bool row_live = (!p.seq_mask || (__ldg(p.seq_mask + row) != 0));
  if (tid < 16) {
    const int aq = q0_ext + tid;
    rl_ext[tid] = (row_live && aq < L && (!p.seq_mask || (__ldg(p.seq_mask + aq) != 0))) ? 1u : 0u;
  }

  {
    const int hl = tid >> 6, ln = tid & 63, tok = ln >> 2, g = ln & 3;
    const bf* qh_p = p.q + (size_t)hl * LL * 32u + (size_t)row * L * 32u;
    const bool live = tok < rem_q;
    cp_async16(sbase + (uint32_t)(hl * 1024) + swz32(tok, g),
               live ? (qh_p + (size_t)(q0_ext + tok) * 32u + g * 8) : qh_p, live ? 16u : 0u);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t qa_e[2][4];
  if (warp < 4) {
    const int qre = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm_x4(qa_e[ks], sbase + (uint32_t)(warp * 1024) + swz32(qre, 2 * ks + (lane >> 4)));
  }
  __syncthreads();

  auto issue_ext_j = [&](int j) {
    if (j < NJ) {
      const int st = j & 1;
      const bool k_check = (j >= NJ_FULL);
      {
        const int hl = tid >> 6, wh = (tid >> 5) & 1, ln = tid & 31;
        const bf* base = (wh ? p.v : p.k) + (size_t)hl * LL * 32u;
        const bf* src_r = base + (size_t)row * L * 32u;
        const uint32_t kvdst = sbase + kExtOffKV + (uint32_t)(st * 16384 + hl * 4096 + wh * 2048);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int c = ln + 32 * i, tok = c >> 2, g = c & 3;
          const int k_idx = j * 32 + tok;
          const bool live = !k_check || k_idx < L;
          cp_async16(kvdst + swz32(tok, g), live ? (src_r + (size_t)k_idx * 32u + g * 8) : base, live ? 16u : 0u);
        }
      }
      {
        const int bh = tid >> 6, rem = tid & 63, br = rem >> 2, gg = rem & 3;
        const bf* b_h = p.bias + (size_t)bh * LLb;
        const uint32_t bdst = sbase + kExtOffB + (uint32_t)(st * 4096 + bh * 1024);
        if constexpr (ALIGNED_L) {
          const bool live = (br < rem_q) && (!k_check || (j * 32 + gg * 8 < L));
          cp_async16(bdst + swz32(br, gg), live ? (b_h + (size_t)(q0_ext + br) * Lb + j * 32 + gg * 8) : b_h, live ? 16u : 0u);
        } else {
          const uint4 bv = load_bias_row_unaligned_u4(b_h, LL, br < rem_q, q0_ext + br, L, j * 32, gg);
          sts128(bdst + swz32(br, gg), bv);
        }
      }
    }
    cp_async_commit();
  };

  if (NJ > 0) issue_ext_j(0);
  float acc_e[4][4];
  float m_e[2] = {-INFINITY, -INFINITY};
  float l_e[2] = {0.f, 0.f};
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) acc_e[nt][0] = acc_e[nt][1] = acc_e[nt][2] = acc_e[nt][3] = 0.f;

  for (int j = 0; j < NJ_FULL; ++j) {
    cp_async_wait<0>();
    __syncthreads();
    if (j + 1 < NJ) issue_ext_j(j + 1);
    if (warp < 4) {
      fa32_step_v<false>(qa_e, sbase + kExtOffKV + (uint32_t)((j & 1) * 16384 + warp * 4096),
                         sbase + kExtOffB + (uint32_t)((j & 1) * 4096 + warp * 1024),
                         0xffffffffu, lane, 0, acc_e, m_e, l_e);
    }
  }
  if (NJ_FULL < NJ) {
    const int j = NJ_FULL;
    const uint32_t kbm = (L - j * 32 >= 32) ? 0xffffffffu : ((1u << (L - j * 32)) - 1u);
    cp_async_wait<0>();
    __syncthreads();
    if (warp < 4) {
      fa32_step_v<true>(qa_e, sbase + kExtOffKV + (uint32_t)((j & 1) * 16384 + warp * 4096),
                        sbase + kExtOffB + (uint32_t)((j & 1) * 4096 + warp * 1024),
                        kbm, lane, 0, acc_e, m_e, l_e);
    }
  }

  __syncthreads();
  for (int i = tid; i < 128 * 16; i += 256) {
    cp_async16_nb(sbase + w32_off(i >> 4, i & 15),
                  p.wo + (size_t)f1_channel(i >> 4) * 128 + (i & 15) * 8);
  }
  cp_async_commit();

  const unsigned qmask = 0xfu << (threadIdx.x & 28u);
  if (warp < 4) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l_e[hh];
      lt += __shfl_xor_sync(qmask, lt, 1);
      lt += __shfl_xor_sync(qmask, lt, 2);
      const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
      const int qr = g8 + 8 * hh;
      const int aq = q0_ext + qr;
      const bool inb_tok = (qr < rem_q);
      const bool live_tok = inb_tok && (rl_ext[qr] != 0);
      const size_t tk = (size_t)row * L + aq;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float o0 = acc_e[nt][2 * hh] * inv;
        const float o1 = acc_e[nt][2 * hh + 1] * inv;
        if (p.o_save != nullptr && inb_tok) {
          asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(p.o_save + ((size_t)warp * LL + tk) * 32u + 8 * nt + 2 * q4), "r"(live_tok ? pack_bf16(o0, o1) : 0u) : "memory");
        }
        uint32_t ogv = 0u;
        if (live_tok) {
          const uint32_t gv = __ldg(reinterpret_cast<const uint32_t*>(p.g + tk * 128u + warp * 32 + 8 * nt + 2 * q4));
          ogv = pack_bf16(o0 * sigmoid(bf16lo(gv)), o1 * sigmoid(bf16hi(gv)));
        }
        sts32_v(sbase + kExtOffOg + swz128(qr, warp * 4 + nt) + q4 * 4, ogv);
      }
      if (p.lse_save != nullptr && q4 == 0 && inb_tok) {
        const float mm = (m_e[hh] == -INFINITY) ? 1e38f : m_e[hh];
        const float lsv = live_tok ? (mm + log2f(lt > 0.f ? lt : 1.f)) : 1e38f;
        asm volatile("st.global.cs.f32 [%0], %1;\n" :: "l"(p.lse_save + ((size_t)warp * L + row) * L + aq), "f"(lsv) : "memory");
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();
  const int qt16 = warp >> 1, ho = warp & 1;
  if (qt16 == 0) {
    uint32_t a[8][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 u0 = lds128_v(sbase + kExtOffOg + swz128(g8, 4 * kb + q4));
      const uint4 u1 = lds128_v(sbase + kExtOffOg + swz128(g8 + 8, 4 * kb + q4));
      a[2 * kb][0] = u0.x; a[2 * kb][1] = u1.x; a[2 * kb][2] = u0.y; a[2 * kb][3] = u1.y;
      a[2 * kb + 1][0] = u0.z; a[2 * kb + 1][1] = u1.z; a[2 * kb + 1][2] = u0.w; a[2 * kb + 1][3] = u1.w;
    }
    float oacc[8][4];
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = ho * 2 + ogi;
      const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
      const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
      oacc[4 * ogi + 0][0] = oacc[4 * ogi + 0][2] = b0.x; oacc[4 * ogi + 0][1] = oacc[4 * ogi + 0][3] = b0.y;
      oacc[4 * ogi + 1][0] = oacc[4 * ogi + 1][2] = b0.z; oacc[4 * ogi + 1][1] = oacc[4 * ogi + 1][3] = b0.w;
      oacc[4 * ogi + 2][0] = oacc[4 * ogi + 2][2] = b1.x; oacc[4 * ogi + 2][1] = oacc[4 * ogi + 2][3] = b1.y;
      oacc[4 * ogi + 3][0] = oacc[4 * ogi + 3][2] = b1.z; oacc[4 * ogi + 3][1] = oacc[4 * ogi + 3][3] = b1.w;
    }
    const uint32_t s_wo_h = sbase + (uint32_t)(ho * 8 * 8 * 256);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint32_t wk = s_wo_h + w32_off(g8, 4 * kb + q4);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint4 bc = lds128_ro(wk + (uint32_t)nt * 8u * 256u);
        mma16816(oacc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(oacc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int qr = g8 + 8 * hh;
      const int aq = q0_ext + qr;
      if (aq >= L) continue;
      const size_t drow = p.transposed ? ((size_t)aq * L + row) : ((size_t)row * L + aq);
      const bool live = rl_ext[qr] != 0;
#pragma unroll
      for (int ogi = 0; ogi < 2; ++ogi) {
        const int og = ho * 2 + ogi;
        uint4 v;
        if (live) {
          v.x = pack_bf16(oacc[4 * ogi + 0][2 * hh], oacc[4 * ogi + 0][2 * hh + 1]);
          v.y = pack_bf16(oacc[4 * ogi + 1][2 * hh], oacc[4 * ogi + 1][2 * hh + 1]);
          v.z = pack_bf16(oacc[4 * ogi + 2][2 * hh], oacc[4 * ogi + 2][2 * hh + 1]);
          v.w = pack_bf16(oacc[4 * ogi + 3][2 * hh], oacc[4 * ogi + 3][2 * hh + 1]);
          if constexpr (DROP) {
            const float inv_kr = 1.f / __ldg(p.kr_ptr);
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)aq * 128u + 32 * og + 8 * q4));
            v = tc2_ta_oc_core::apply_keep_u8_u4(v, kv, inv_kr);
          }
          if (p.res != nullptr) {
            const uint4 r = ldg128(p.res + drow * 128u + 32 * og + 8 * q4);
            v = make_uint4(add_bf16x2(r.x, v.x), add_bf16x2(r.y, v.y),
                           add_bf16x2(r.z, v.z), add_bf16x2(r.w, v.w));
          }
        } else {
          v = make_uint4(0u, 0u, 0u, 0u);
        }
        stg128(p.out + drow * 128u + 32 * og + 8 * q4, v);
      }
    }
  }
  if constexpr (EMIT_BIAS_OUT) {
    __syncthreads();
    if (ho == 0 && qt16 == 0) {
      for (int hh = 0; hh < 2; ++hh) {
        const int aq_l = q0_ext + g8 + 8 * hh;
        if (aq_l >= L) continue;
        const size_t drow_l = p.transposed ? ((size_t)aq_l * L + row) : ((size_t)row * L + aq_l);
        float s = 0.f;
        for (int og = 0; og < 4; ++og) {
          const uint4 ov = *reinterpret_cast<const uint4*>(p.out + drow_l * 128u + 32 * og + 8 * q4);
          s += (bf16lo(ov.x) + bf16hi(ov.x)) + (bf16lo(ov.y) + bf16hi(ov.y))
             + (bf16lo(ov.z) + bf16hi(ov.z)) + (bf16lo(ov.w) + bf16hi(ov.w));
        }
        const float mean = quad_sum(s) * (1.f / 128.f);
        float var = 0.f;
        for (int og = 0; og < 4; ++og) {
          const uint4 ov = *reinterpret_cast<const uint4*>(p.out + drow_l * 128u + 32 * og + 8 * q4);
          const uint32_t w[4] = {ov.x, ov.y, ov.z, ov.w};
          for (int e = 0; e < 4; ++e) {
            const float d0 = bf16lo(w[e]) - mean, d1 = bf16hi(w[e]) - mean;
            var = fmaf(d0, d0, fmaf(d1, d1, var));
          }
        }
        const float rstd = rsqrtf(quad_sum(var) * (1.f / 128.f) + p.eps_next);
        float dots[4] = {0.f, 0.f, 0.f, 0.f};
        for (int og = 0; og < 4; ++og) {
          const int c = 32 * og + 8 * q4;
          const uint4 ov = *reinterpret_cast<const uint4*>(p.out + drow_l * 128u + c);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.ln_gamma_next + c));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.ln_gamma_next + c + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.ln_beta_next + c));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.ln_beta_next + c + 4));
          const float xn[8] = {
            __bfloat162float(__float2bfloat16_rn((bf16lo(ov.x) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16hi(ov.x) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16lo(ov.y) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16hi(ov.y) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16lo(ov.z) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16hi(ov.z) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16lo(ov.w) - mean) * rstd)),
            __bfloat162float(__float2bfloat16_rn((bf16hi(ov.w) - mean) * rstd)),
          };
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const uint4 wbv = __ldg(reinterpret_cast<const uint4*>(p.w_bias_next + h * 128 + c));
            const float w[8] = {bf16lo(wbv.x), bf16hi(wbv.x), bf16lo(wbv.y), bf16hi(wbv.y),
                                bf16lo(wbv.z), bf16hi(wbv.z), bf16lo(wbv.w), bf16hi(wbv.w)};
            const float gs[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            const float bs[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            float acc_h = dots[h];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const float wf = __bfloat162float(__float2bfloat16_rn(gs[e] * w[e]));
              acc_h = fmaf(bs[e], w[e], fmaf(xn[e], wf, acc_h));
            }
            dots[h] = acc_h;
          }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) dots[h] = quad_sum(dots[h]);
        if (q4 == 0) {
          const int a_mod = p.transposed ? aq_l : row;
          const int b_mod = p.transposed ? row : aq_l;
          const int dst_r = p.bias_out_transposed ? b_mod : a_mod;
          const int dst_c = p.bias_out_transposed ? a_mod : b_mod;
          const bool keep_next = (p.seq_mask == nullptr) || (__ldg(p.seq_mask + dst_c) != 0) ||
                                 (dst_c == 0 && any_live == 0);
          const size_t dst = (size_t)dst_r * L + dst_c;
          const bf neg = __float2bfloat16_rn(kBf16Min);
#pragma unroll
          for (int h = 0; h < 4; ++h)
            p.bias_out_opt[(size_t)h * LL + dst] = keep_next ? __float2bfloat16_rn(dots[h]) : neg;
        }
      }
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Single-launch Heterogeneous BM=64+16 F2+F3 Kernel for rec0 (save_o=false):
//   0 < L % 64 <= 16, L <= 256, bias_out_opt == nullptr, o_save/lse_save == nullptr.
//   grid = (nfull + 1, L, 1), block = 256, SMEM = kB64SmemBytes (50,176 B, 2 CTAs/SM).
//   - blockIdx.x == 0 (qt == nfull): launches fringe FIRST, packing 4 rows/CTA
//     (49 CTAs @ L=195, 52 CTAs @ L=208 -> 634 / 676 total CTAs <= EXACT 2.0 WAVES!).
//   - blockIdx.x in [1..nfull]: Q_TAIL-free BM=64 main tile (1 row/CTA).
//   Eliminates O HBM write, O HBM re-read, F3 launch, and 2nd fringe launch!
// -----------------------------------------------------------------------------
template <bool DROP, bool ALIGNED_L = true>
TC2_OC_DEVI void bm64_f2f3_fringe16_row_body(
    const F2F3FusedParams& p, unsigned char* smem_raw, uint32_t sbase,
    int row, int q0_ext, int rem_q, int L, int Lb, uint32_t LL,
    int tid, int warp, int lane, int g8, int q4) {
  constexpr uint32_t kExtOffKV   = 0u;      // 32,768 B
  constexpr uint32_t kExtOffB    = 32768u;  // 8,192 B
  constexpr uint32_t kExtOffOg   = 40960u;  // 4,096 B
  const float* bo_s = reinterpret_cast<const float*>(smem_raw + kB64OffCtrl);
  uint8_t* rl_ext = reinterpret_cast<uint8_t*>(smem_raw + kB64OffCtrl + 512);
  const uint32_t LLb = (uint32_t)L * (uint32_t)Lb;
  const int NJ_FULL = L >> 5;
  const int NJ = (L + 31) >> 5;
  const bool row_live = (!p.seq_mask || (__ldg(p.seq_mask + row) != 0));
  if (tid < 16) {
    const int aq = q0_ext + tid;
    rl_ext[tid] = (row_live && aq < L && (!p.seq_mask || (__ldg(p.seq_mask + aq) != 0))) ? 1u : 0u;
  }
  {
    const int hl = tid >> 6, ln = tid & 63, tok = ln >> 2, g = ln & 3;
    const bf* qh_p = p.q + (size_t)hl * LL * 32u + (size_t)row * L * 32u;
    const bool live = tok < rem_q;
    cp_async16(sbase + (uint32_t)(hl * 1024) + swz32(tok, g),
               live ? (qh_p + (size_t)(q0_ext + tok) * 32u + g * 8) : qh_p, live ? 16u : 0u);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t qa_e[2][4];
  if (warp < 4) {
    const int qre = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm_x4(qa_e[ks], sbase + (uint32_t)(warp * 1024) + swz32(qre, 2 * ks + (lane >> 4)));
  }
  __syncthreads();

  auto issue_ext_j = [&](int j) {
    if (j < NJ) {
      const int st = j & 1;
      const bool k_check = (j >= NJ_FULL);
      {
        const int hl = tid >> 6, wh = (tid >> 5) & 1, ln = tid & 31;
        const bf* base = (wh ? p.v : p.k) + (size_t)hl * LL * 32u;
        const bf* src_r = base + (size_t)row * L * 32u;
        const uint32_t kvdst = sbase + kExtOffKV + (uint32_t)(st * 16384 + hl * 4096 + wh * 2048);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int c = ln + 32 * i, tok = c >> 2, g = c & 3;
          const int k_idx = j * 32 + tok;
          const bool live = !k_check || k_idx < L;
          cp_async16(kvdst + swz32(tok, g), live ? (src_r + (size_t)k_idx * 32u + g * 8) : base, live ? 16u : 0u);
        }
      }
      {
        const int bh = tid >> 6, rem = tid & 63, br = rem >> 2, gg = rem & 3;
        const bf* b_h = p.bias + (size_t)bh * LLb;
        const uint32_t bdst = sbase + kExtOffB + (uint32_t)(st * 4096 + bh * 1024);
        if constexpr (ALIGNED_L) {
          const bool live = (br < rem_q) && (!k_check || (j * 32 + gg * 8 < L));
          cp_async16(bdst + swz32(br, gg), live ? (b_h + (size_t)(q0_ext + br) * Lb + j * 32 + gg * 8) : b_h, live ? 16u : 0u);
        } else {
          const uint4 bv = load_bias_row_unaligned_u4(b_h, LL, br < rem_q, q0_ext + br, L, j * 32, gg);
          sts128(bdst + swz32(br, gg), bv);
        }
      }
    }
    cp_async_commit();
  };

  if (NJ > 0) issue_ext_j(0);
  float acc_e[4][4];
  float m_e[2] = {-INFINITY, -INFINITY};
  float l_e[2] = {0.f, 0.f};
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) acc_e[nt][0] = acc_e[nt][1] = acc_e[nt][2] = acc_e[nt][3] = 0.f;

  for (int j = 0; j < NJ_FULL; ++j) {
    cp_async_wait<0>();
    __syncthreads();
    if (j + 1 < NJ) issue_ext_j(j + 1);
    if (warp < 4) {
      fa32_step_v<false>(qa_e, sbase + kExtOffKV + (uint32_t)((j & 1) * 16384 + warp * 4096),
                         sbase + kExtOffB + (uint32_t)((j & 1) * 4096 + warp * 1024),
                         0xffffffffu, lane, 0, acc_e, m_e, l_e);
    }
  }
  if (NJ_FULL < NJ) {
    const int j = NJ_FULL;
    const uint32_t kbm = (L - j * 32 >= 32) ? 0xffffffffu : ((1u << (L - j * 32)) - 1u);
    cp_async_wait<0>();
    __syncthreads();
    if (warp < 4) {
      fa32_step_v<true>(qa_e, sbase + kExtOffKV + (uint32_t)((j & 1) * 16384 + warp * 4096),
                        sbase + kExtOffB + (uint32_t)((j & 1) * 4096 + warp * 1024),
                        kbm, lane, 0, acc_e, m_e, l_e);
    }
  }

  __syncthreads();
  for (int i = tid; i < 128 * 16; i += 256) {
    cp_async16_nb(sbase + w32_off(i >> 4, i & 15),
                  p.wo + (size_t)f1_channel(i >> 4) * 128 + (i & 15) * 8);
  }
  cp_async_commit();

  const unsigned qmask = 0xfu << (threadIdx.x & 28u);
  if (warp < 4) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l_e[hh];
      lt += __shfl_xor_sync(qmask, lt, 1);
      lt += __shfl_xor_sync(qmask, lt, 2);
      const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
      const int qr = g8 + 8 * hh;
      const int aq = q0_ext + qr;
      const bool live_tok = (qr < rem_q) && (rl_ext[qr] != 0);
      const size_t tk = (size_t)row * L + aq;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float o0 = acc_e[nt][2 * hh] * inv;
        const float o1 = acc_e[nt][2 * hh + 1] * inv;
        uint32_t ogv = 0u;
        if (live_tok) {
          const uint32_t gv = __ldg(reinterpret_cast<const uint32_t*>(p.g + tk * 128u + warp * 32 + 8 * nt + 2 * q4));
          ogv = pack_bf16(o0 * sigmoid(bf16lo(gv)), o1 * sigmoid(bf16hi(gv)));
        }
        sts32_v(sbase + kExtOffOg + swz128(qr, warp * 4 + nt) + q4 * 4, ogv);
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();
  const int qt16 = warp >> 1, ho = warp & 1;
  if (qt16 == 0) {
    uint32_t a[8][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint4 u0 = lds128_v(sbase + kExtOffOg + swz128(g8, 4 * kb + q4));
      const uint4 u1 = lds128_v(sbase + kExtOffOg + swz128(g8 + 8, 4 * kb + q4));
      a[2 * kb][0] = u0.x; a[2 * kb][1] = u1.x; a[2 * kb][2] = u0.y; a[2 * kb][3] = u1.y;
      a[2 * kb + 1][0] = u0.z; a[2 * kb + 1][1] = u1.z; a[2 * kb + 1][2] = u0.w; a[2 * kb + 1][3] = u1.w;
    }
    float oacc[8][4];
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = ho * 2 + ogi;
      const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
      const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
      oacc[4 * ogi + 0][0] = oacc[4 * ogi + 0][2] = b0.x; oacc[4 * ogi + 0][1] = oacc[4 * ogi + 0][3] = b0.y;
      oacc[4 * ogi + 1][0] = oacc[4 * ogi + 1][2] = b0.z; oacc[4 * ogi + 1][1] = oacc[4 * ogi + 1][3] = b0.w;
      oacc[4 * ogi + 2][0] = oacc[4 * ogi + 2][2] = b1.x; oacc[4 * ogi + 2][1] = oacc[4 * ogi + 2][3] = b1.y;
      oacc[4 * ogi + 3][0] = oacc[4 * ogi + 3][2] = b1.z; oacc[4 * ogi + 3][1] = oacc[4 * ogi + 3][3] = b1.w;
    }
    const uint32_t s_wo_h = sbase + (uint32_t)(ho * 8 * 8 * 256);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint32_t wk = s_wo_h + w32_off(g8, 4 * kb + q4);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint4 bc = lds128_ro(wk + (uint32_t)nt * 8u * 256u);
        mma16816(oacc[nt], a[2 * kb], bc.x, bc.y);
        mma16816(oacc[nt], a[2 * kb + 1], bc.z, bc.w);
      }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int qr = g8 + 8 * hh;
      const int aq = q0_ext + qr;
      if (aq >= L) continue;
      const size_t drow = p.transposed ? ((size_t)aq * L + row) : ((size_t)row * L + aq);
      const bool live = rl_ext[qr] != 0;
#pragma unroll
      for (int ogi = 0; ogi < 2; ++ogi) {
        const int og = ho * 2 + ogi;
        uint4 v;
        if (live) {
          v.x = pack_bf16(oacc[4 * ogi + 0][2 * hh], oacc[4 * ogi + 0][2 * hh + 1]);
          v.y = pack_bf16(oacc[4 * ogi + 1][2 * hh], oacc[4 * ogi + 1][2 * hh + 1]);
          v.z = pack_bf16(oacc[4 * ogi + 2][2 * hh], oacc[4 * ogi + 2][2 * hh + 1]);
          v.w = pack_bf16(oacc[4 * ogi + 3][2 * hh], oacc[4 * ogi + 3][2 * hh + 1]);
          if constexpr (DROP) {
            const float inv_kr = 1.f / __ldg(p.kr_ptr);
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)aq * 128u + 32 * og + 8 * q4));
            v = tc2_ta_oc_core::apply_keep_u8_u4(v, kv, inv_kr);
          }
          if (p.res != nullptr) {
            const uint4 r = ldg128(p.res + drow * 128u + 32 * og + 8 * q4);
            v = make_uint4(add_bf16x2(r.x, v.x), add_bf16x2(r.y, v.y),
                           add_bf16x2(r.z, v.z), add_bf16x2(r.w, v.w));
          }
        } else {
          v = make_uint4(0u, 0u, 0u, 0u);
        }
        stg128(p.out + drow * 128u + 32 * og + 8 * q4, v);
      }
    }
  }
}

template <bool DROP, bool ALIGNED_L = true>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
__global__ void __launch_bounds__(256, 1)
#else
__global__ void __launch_bounds__(256, 2)
#endif
tc2_ta_oc_bm64_f2f3_het_kernel(const F2F3FusedParams p) {
  extern __shared__ __align__(128) unsigned char smem_raw[];
  const uint32_t sbase = smem_u32(smem_raw);
  float* bo_s = reinterpret_cast<float*>(smem_raw + kB64OffCtrl);
  uint8_t* rl_s = reinterpret_cast<uint8_t*>(smem_raw + kB64OffCtrl + 512);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, q4 = lane & 3;
  tc2::trunk::l2_pdl::pdl_wait();

  const int L = p.L, Lb = (p.L_b > 0) ? p.L_b : L;
  const uint32_t LL = (uint32_t)L * (uint32_t)L;
  const uint32_t LLb = (uint32_t)L * (uint32_t)Lb;
  const int nfull = L >> 6;
  // Launch fringe FIRST (blockIdx.x == 0) so Wave 1 hides it cleanly with zero tail!
  const int qt = nfull - (int)blockIdx.x;

  if (qt == nfull) {
    const int nfringe = (L + 3) >> 2;
    if ((int)blockIdx.y >= nfringe) return;
    if (tid < 128) bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
    const int q0_ext = nfull * 64;
    const int rem_q = L - q0_ext;
#pragma unroll 1
    for (int rp = 0; rp < 4; ++rp) {
      const int row = (int)blockIdx.y * 4 + rp;
      if (row >= L) break;
      bm64_f2f3_fringe16_row_body<DROP, ALIGNED_L>(
          p, smem_raw, sbase, row, q0_ext, rem_q, L, Lb, LL, tid, warp, lane, g8, q4);
      if (rp < 3) { cp_async_wait<0>(); __syncthreads(); }
    }
    if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
    return;
  }

  const int hl_w = warp >> 2;  // 0..1
  const int qh = warp & 3;     // 0..3
  const int q0 = qt * 64;
  const int row = (int)blockIdx.y;
  const int NJ_FULL = L >> 5;
  const int NJ = (L + 31) >> 5;

  if (tid < 128) bo_s[tid] = (p.bo_bf16 != nullptr) ? __bfloat162float(p.bo_bf16[tid]) : 0.f;
  if (tid < 64) {
    const int aq = q0 + tid;
    rl_s[tid] = (!p.seq_mask || (__ldg(p.seq_mask + row) != 0 && __ldg(p.seq_mask + aq) != 0)) ? 1u : 0u;
  }

  const unsigned qmask = 0xfu << (threadIdx.x & 28u);
  const int qrow = qh * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);

#pragma unroll 1
  for (int hg = 0; hg < 2; ++hg) {
    const int hd = 2 * hg + hl_w;
    {
      const int hl = tid >> 7, ln = tid & 127;
      const bf* qh_p = p.q + (size_t)(2 * hg + hl) * LL * 32u + (size_t)row * L * 32u;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = ln + 128 * i, tok = c >> 2, g = c & 3;
        cp_async16_nb(sbase + (uint32_t)(hl * 4096) + swz32(tok, g),
                      qh_p + (size_t)(q0 + tok) * 32u + g * 8);
      }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t qa[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm_x4(qa[ks], sbase + (uint32_t)(hl_w * 4096) + swz32(qrow, 2 * ks + (lane >> 4)));
    __syncthreads();

    auto issue_j = [&](int j) {
      if (j < NJ) {
        const int st = j & 1;
        const bool k_check = (j >= NJ_FULL);
        {
          const int hl = tid >> 7, wh = (tid >> 6) & 1, ln = tid & 63;
          const bf* base = (wh ? p.v : p.k) + (size_t)(2 * hg + hl) * LL * 32u;
          const bf* src_r = base + (size_t)row * L * 32u;
          const uint32_t kvdst = sbase + kB64OffKV + (uint32_t)(st * 8192 + hl * 4096 + wh * 2048);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int c = ln + 64 * i, tok = c >> 2, g = c & 3;
            const int k_idx = j * 32 + tok;
            const bool live = !k_check || k_idx < L;
            cp_async16(kvdst + swz32(tok, g), live ? (src_r + (size_t)k_idx * 32u + g * 8) : base, live ? 16u : 0u);
          }
        }
        {
          const int bh = tid >> 7, rem = tid & 127;
          const bf* b_h = p.bias + (size_t)(2 * hg + bh) * LLb;
          const uint32_t bdst = sbase + kB64OffB + (uint32_t)(st * 8192 + bh * 4096);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int c = rem + 128 * i, br = c >> 2, gg = c & 3;
            if constexpr (ALIGNED_L) {
              const bool live = !k_check || (j * 32 + gg * 8 < L);
              cp_async16(bdst + swz32(br, gg), live ? (b_h + (size_t)(q0 + br) * Lb + j * 32 + gg * 8) : b_h, live ? 16u : 0u);
            } else {
              const uint4 bv = load_bias_row_unaligned_u4(b_h, LL, true, q0 + br, L, j * 32, gg);
              sts128(bdst + swz32(br, gg), bv);
            }
          }
        }
      }
      cp_async_commit();
    };

    if (NJ > 0) issue_j(0);
    float acc[4][4];
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

    for (int j = 0; j < NJ_FULL; ++j) {
      cp_async_wait<0>();
      __syncthreads();
      if (j + 1 < NJ) issue_j(j + 1);
      fa32_step_v<false>(qa, sbase + kB64OffKV + (uint32_t)((j & 1) * 8192 + hl_w * 4096),
                         sbase + kB64OffB + (uint32_t)((j & 1) * 8192 + hl_w * 4096),
                         0xffffffffu, lane, qh, acc, m, l);
    }
    if (NJ_FULL < NJ) {
      const int j = NJ_FULL;
      const uint32_t kbm = (L - j * 32 >= 32) ? 0xffffffffu : ((1u << (L - j * 32)) - 1u);
      cp_async_wait<0>();
      __syncthreads();
      fa32_step_v<true>(qa, sbase + kB64OffKV + (uint32_t)((j & 1) * 8192 + hl_w * 4096),
                        sbase + kB64OffB + (uint32_t)((j & 1) * 8192 + hl_w * 4096),
                        kbm, lane, qh, acc, m, l);
    }

    if (hg == 1) {
      __syncthreads();
      for (int i = tid; i < 128 * 16; i += 256) {
        cp_async16_nb(sbase + w32_off(i >> 4, i & 15),
                      p.wo + (size_t)f1_channel(i >> 4) * 128 + (i & 15) * 8);
      }
      cp_async_commit();
    }

#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float lt = l[hh];
      lt += __shfl_xor_sync(qmask, lt, 1);
      lt += __shfl_xor_sync(qmask, lt, 2);
      const float inv = (lt > 0.f) ? (1.f / lt) : 1.f;
      const int qr = qh * 16 + g8 + 8 * hh;
      const int aq = q0 + qr;
      const bool live_tok = rl_s[qr] != 0;
      const size_t tk = (size_t)row * L + aq;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float o0 = acc[nt][2 * hh] * inv;
        const float o1 = acc[nt][2 * hh + 1] * inv;
        uint32_t ogv = 0u;
        if (live_tok) {
          const uint32_t gv = __ldg(reinterpret_cast<const uint32_t*>(p.g + tk * 128u + hd * 32 + 8 * nt + 2 * q4));
          ogv = pack_bf16(o0 * sigmoid(bf16lo(gv)), o1 * sigmoid(bf16hi(gv)));
        }
        sts32_v(sbase + kB64OffOg + swz128(qr, hd * 4 + nt) + q4 * 4, ogv);
      }
    }
    if (hg == 0) __syncthreads();
  }

  cp_async_wait<0>();
  __syncthreads();
  const int qt16 = warp >> 1;
  const int ho = warp & 1;
  const uint32_t s_wo_h = sbase + (uint32_t)(ho * 8 * 8 * 256);

  uint32_t a[8][4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const uint4 u0 = lds128_v(sbase + kB64OffOg + swz128(qt16 * 16 + g8, 4 * kb + q4));
    const uint4 u1 = lds128_v(sbase + kB64OffOg + swz128(qt16 * 16 + g8 + 8, 4 * kb + q4));
    a[2 * kb][0] = u0.x; a[2 * kb][1] = u1.x; a[2 * kb][2] = u0.y; a[2 * kb][3] = u1.y;
    a[2 * kb + 1][0] = u0.z; a[2 * kb + 1][1] = u1.z; a[2 * kb + 1][2] = u0.w; a[2 * kb + 1][3] = u1.w;
  }
  float oacc[8][4];
#pragma unroll
  for (int ogi = 0; ogi < 2; ++ogi) {
    const int og = ho * 2 + ogi;
    const float4 b0 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4);
    const float4 b1 = *reinterpret_cast<const float4*>(bo_s + 32 * og + 8 * q4 + 4);
    oacc[4 * ogi + 0][0] = oacc[4 * ogi + 0][2] = b0.x; oacc[4 * ogi + 0][1] = oacc[4 * ogi + 0][3] = b0.y;
    oacc[4 * ogi + 1][0] = oacc[4 * ogi + 1][2] = b0.z; oacc[4 * ogi + 1][1] = oacc[4 * ogi + 1][3] = b0.w;
    oacc[4 * ogi + 2][0] = oacc[4 * ogi + 2][2] = b1.x; oacc[4 * ogi + 2][1] = oacc[4 * ogi + 2][3] = b1.y;
    oacc[4 * ogi + 3][0] = oacc[4 * ogi + 3][2] = b1.z; oacc[4 * ogi + 3][1] = oacc[4 * ogi + 3][3] = b1.w;
  }
  uint32_t wb[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) wb[kb] = s_wo_h + w32_off(g8, 4 * kb + q4);
  uint4 bn = lds128_ro(wb[0]);
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const uint4 bc = bn;
      if (kb * 8 + nt < 31) {
        const int nxt = kb * 8 + nt + 1;
        bn = lds128_ro(wb[nxt >> 3] + (nxt & 7) * 8 * 256);
      }
      mma16816(oacc[nt], a[2 * kb], bc.x, bc.y);
      mma16816(oacc[nt], a[2 * kb + 1], bc.z, bc.w);
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int qr = qt16 * 16 + g8 + 8 * hh;
    const int aq = q0 + qr;
    const size_t drow = p.transposed ? ((size_t)aq * L + row) : ((size_t)row * L + aq);
    const bool live = rl_s[qr] != 0;
#pragma unroll
    for (int ogi = 0; ogi < 2; ++ogi) {
      const int og = ho * 2 + ogi;
      uint4 v;
      if (live) {
        v.x = pack_bf16(oacc[4 * ogi + 0][2 * hh], oacc[4 * ogi + 0][2 * hh + 1]);
        v.y = pack_bf16(oacc[4 * ogi + 1][2 * hh], oacc[4 * ogi + 1][2 * hh + 1]);
        v.z = pack_bf16(oacc[4 * ogi + 2][2 * hh], oacc[4 * ogi + 2][2 * hh + 1]);
        v.w = pack_bf16(oacc[4 * ogi + 3][2 * hh], oacc[4 * ogi + 3][2 * hh + 1]);
        if constexpr (DROP) {
          const float inv_kr = 1.f / __ldg(p.kr_ptr);
          const uint2 kv = __ldg(reinterpret_cast<const uint2*>(p.keep_u8 + (size_t)aq * 128u + 32 * og + 8 * q4));
          v = tc2_ta_oc_core::apply_keep_u8_u4(v, kv, inv_kr);
        }
        if (p.res != nullptr) {
          const uint4 r = ldg128(p.res + drow * 128u + 32 * og + 8 * q4);
          v = make_uint4(add_bf16x2(r.x, v.x), add_bf16x2(r.y, v.y),
                         add_bf16x2(r.z, v.z), add_bf16x2(r.w, v.w));
        }
      } else {
        v = make_uint4(0u, 0u, 0u, 0u);
      }
      stg128(p.out + drow * 128u + 32 * og + 8 * q4, v);
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
}

}  // namespace tc2_ta_oc
