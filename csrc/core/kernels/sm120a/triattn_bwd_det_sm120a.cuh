// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave-3 Deterministic Blackwell sm_120a 1-Pass TriAttn Backward
// (BQ=32, BK=64, R=2, 2 CTAs/SM, 256 thr/CTA, 0 floating-point atomics!).
//
// Directly replaces Wave 15-2's non-deterministic BF16 TMA reduce-add on dQ and
// FP32 TMA reduce-add on dBias with a collision-free disjoint partition:
//   - kt tiles partitioned into n_kt_split residue classes: s_kt = kt % n_kt_split
//   - row groups partitioned into n_db_split residue classes: s_db = g % n_db_split
// Each CTA owns a unique (s_kt, h, s_db) task, writes exclusively to:
//   - dQ_partial[s_kt, h, n0_loc, qi, d]  (pure bulk store or direct float2 store)
//   - dB_partial[s_db, h, qi, ki]         (direct FP32 store, strictly ordered += across g)
// Followed by deterministic fixed-ascending-order reduction epilogues:
//   - ta_bwd_det_reduce_dq_kernel (s = 0 .. n_kt_split - 1)
//   - ta_bwd_det_reduce_db_kernel (s = 0 .. n_db_split - 1)
// Also provides ta_bwd_det_delta_ores_sm120_kernel supporting opt-in BF16
// Output-Residual Compensation: O_res = bf16(O_fp32 - O_bf16).
//
// Bitwise-identical across repeated runs. Zero floating-point atomics, zero device
// heap allocation, zero host device sync, zero environment lookups.
#ifndef TC2_TRIATTN_BWD_DET_SM120A_CUH_
#define TC2_TRIATTN_BWD_DET_SM120A_CUH_

#include <cstdint>
#include <limits>

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
#define TC2_TABD_HAS_CUDA 1
#elif defined(__CUDACC__)
#define TC2_TABD_HAS_CUDA 1
#else
#define TC2_TABD_HAS_CUDA 0
#undef TC2_HAS_CUDA
#endif

#include "../../abi/afm_pairformer_v2_api.h"

#if TC2_TABD_HAS_CUDA && defined(__CUDACC__)
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
#include <cudaTypedefs.h>
#endif
#endif

namespace tc2_ta_bwd_det_sm120 {

// Pure C++ tile geometry & deterministic split constants (matching Wave 15-2).
inline constexpr int kBq = 32;
inline constexpr int kBk = 64;
inline constexpr int kR = 2;
inline constexpr int kHeadDim = 32;
inline constexpr int kAlignBytes = 256;
inline constexpr float kLog2E = 1.4426950408889634f;
inline constexpr float kSmScale32 = 0.17677669529663688f;
inline constexpr float kScl32 = kLog2E * kSmScale32;

inline constexpr int kOffK = 0;       // 8,192 B (2 x 4K)
inline constexpr int kOffQ = 8192;    // 8,192 B (2 bufs x 2 rows x 2K)
inline constexpr int kOffDO = 16384;  // 8,192 B (2 bufs x 2 rows x 2K)
inline constexpr int kOffB = 24576;   // 4,096 B (32x64 BF16 SWIZZLE_128B)
inline constexpr int kOffDS = 28672;  // 8,192 B (2 x 4K: 64x32 dS / 32x32 dQ / V prologue)
inline constexpr int kOffRT = 36864;  // 1,024 B (2 bufs x 2 rows x (32 LSE + 32 DELTA))
inline constexpr int kOffMB = 37888;  // 128 B
inline constexpr int kOffDB = 38016;  // 8,192 B (32x64 FP32 packed, shared w=0,1)
inline constexpr int kSmemBytes = 46208 + 1024;  // 47,232 B (fits 2 CTAs/SM!)

struct TaBwdDetPlan {
  int L = 0;
  int row_cnt = 0;
  int n_heads = 0;
  int d_head = 0;
  int nqt = 0;
  int nkt = 0;
  int nrg = 0;
  int n_kt_split = 0;
  int n_db_split = 0;
  int ntasks = 0;
  uint8_t dq_partial_fp32 = 1u;
  uint8_t save_o_res = 0u;
  uint8_t _pad[6] = {};
  uint64_t dq_partial_off = 0ULL;
  uint64_t dq_partial_bytes = 0ULL;
  uint64_t db_partial_off = 0ULL;
  uint64_t db_partial_bytes = 0ULL;
  uint64_t o_res_off = 0ULL;
  uint64_t o_res_bytes = 0ULL;
  uint64_t total_scratch_bytes = 0ULL;
};

namespace detail {

inline constexpr bool chk_add(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out || b > std::numeric_limits<uint64_t>::max() - a) return false;
  *out = a + b;
  return true;
}

inline constexpr bool chk_mul(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out) return false;
  if (a == 0ULL || b == 0ULL) {
    *out = 0ULL;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) return false;
  *out = a * b;
  return true;
}

inline constexpr bool chk_align256(uint64_t v, uint64_t* out) noexcept {
  if (!out) return false;
  const uint64_t rem = v & (static_cast<uint64_t>(kAlignBytes) - 1ULL);
  return rem == 0ULL ? ((*out = v), true) : chk_add(v, static_cast<uint64_t>(kAlignBytes) - rem, out);
}

inline constexpr bool chk_alloc(uint64_t* cur, uint64_t bytes, uint64_t* out_off) noexcept {
  if (!cur || !out_off) return false;
  if (bytes == 0ULL) {
    *out_off = 0ULL;
    return true;
  }
  uint64_t a = 0ULL;
  if (!chk_align256(*cur, &a)) return false;
  *out_off = a;
  uint64_t next = 0ULL;
  return chk_add(a, bytes, &next) && chk_align256(next, cur);
}

}  // namespace detail

// Overflow-checked 256B-aligned planner for deterministic sm_120a partial buffers.
// max_kt_splits == 0 -> full nkt splits (single kt per split, direct store, zero RMW).
// max_db_splits == 0 -> full nrg splits (single row-group per split, direct store, zero RMW).
inline int32_t ta_bwd_det_sm120_plan(
    int L, int row_cnt, int n_heads, int d_head,
    int max_kt_splits, int max_db_splits,
    bool dq_partial_fp32, bool save_o_res,
    TaBwdDetPlan* out) noexcept {
  if (!out) return AFM_PF_ERR_INVALID_ARG;
  *out = TaBwdDetPlan{};
  if (L <= 0 || row_cnt <= 0 || row_cnt > L || n_heads <= 0 || d_head <= 0) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (max_kt_splits < 0 || max_db_splits < 0) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const int nqt = (L + kBq - 1) / kBq;
  const int nkt = (L + kBk - 1) / kBk;
  const int nrg = (row_cnt + kR - 1) / kR;
  const int n_kt_split = (max_kt_splits == 0 || max_kt_splits > nkt) ? nkt : max_kt_splits;
  const int n_db_split = (max_db_splits == 0 || max_db_splits > nrg) ? nrg : max_db_splits;
  // BF16 TMA bulk-store path performs single-pass non-atomic overwrite (requires 1 kt per split).
  if (!dq_partial_fp32 && n_kt_split < nkt) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  uint64_t dq_elems = 0ULL, dq_bytes = 0ULL;
  uint64_t db_elems = 0ULL, db_bytes = 0ULL;
  uint64_t o_elems = 0ULL, o_bytes = 0ULL;
  uint64_t ntasks64 = 0ULL;
  if (!detail::chk_mul(static_cast<uint64_t>(n_kt_split), static_cast<uint64_t>(n_heads), &dq_elems) ||
      !detail::chk_mul(dq_elems, static_cast<uint64_t>(row_cnt), &dq_elems) ||
      !detail::chk_mul(dq_elems, static_cast<uint64_t>(L), &dq_elems) ||
      !detail::chk_mul(dq_elems, static_cast<uint64_t>(d_head), &dq_elems) ||
      !detail::chk_mul(dq_elems, dq_partial_fp32 ? 4ULL : 2ULL, &dq_bytes)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  if (!detail::chk_mul(static_cast<uint64_t>(n_db_split), static_cast<uint64_t>(n_heads), &db_elems) ||
      !detail::chk_mul(db_elems, static_cast<uint64_t>(L), &db_elems) ||
      !detail::chk_mul(db_elems, static_cast<uint64_t>(L), &db_elems) ||
      !detail::chk_mul(db_elems, 4ULL, &db_bytes)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  if (save_o_res) {
    if (!detail::chk_mul(static_cast<uint64_t>(n_heads), static_cast<uint64_t>(row_cnt), &o_elems) ||
        !detail::chk_mul(o_elems, static_cast<uint64_t>(L), &o_elems) ||
        !detail::chk_mul(o_elems, static_cast<uint64_t>(d_head), &o_elems) ||
        !detail::chk_mul(o_elems, 2ULL, &o_bytes)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  }
  if (!detail::chk_mul(static_cast<uint64_t>(n_kt_split), static_cast<uint64_t>(n_heads), &ntasks64) ||
      !detail::chk_mul(ntasks64, static_cast<uint64_t>(n_db_split), &ntasks64) ||
      ntasks64 > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
    return AFM_PF_ERR_OVERFLOW;
  }

  uint64_t cur = 0ULL;
  uint64_t dq_off = 0ULL, db_off = 0ULL, o_off = 0ULL, total = 0ULL;
  if (!detail::chk_alloc(&cur, dq_bytes, &dq_off) ||
      !detail::chk_alloc(&cur, db_bytes, &db_off) ||
      !detail::chk_alloc(&cur, o_bytes, &o_off) ||
      !detail::chk_align256(cur, &total)) {
    return AFM_PF_ERR_OVERFLOW;
  }

  out->L = L;
  out->row_cnt = row_cnt;
  out->n_heads = n_heads;
  out->d_head = d_head;
  out->nqt = nqt;
  out->nkt = nkt;
  out->nrg = nrg;
  out->n_kt_split = n_kt_split;
  out->n_db_split = n_db_split;
  out->ntasks = static_cast<int>(ntasks64);
  out->dq_partial_fp32 = dq_partial_fp32 ? 1u : 0u;
  out->save_o_res = save_o_res ? 1u : 0u;
  out->dq_partial_off = dq_off;
  out->dq_partial_bytes = dq_bytes;
  out->db_partial_off = db_off;
  out->db_partial_bytes = db_bytes;
  out->o_res_off = o_off;
  out->o_res_bytes = o_bytes;
  out->total_scratch_bytes = total;
  return AFM_PF_OK;
}

// Pure C++ eligibility check for the sm_120a 1-pass head-major TMA backward kernel.
// Requires sm >= 12, H_tri == 4, D_tri == 32, 16B-aligned bias row stride (L % 8 == 0),
// and unmasked tensors (kernel takes no seq_mask or pair_mask_2d pointers).
inline constexpr bool ta_bwd_det_sm120_is_eligible(
    int sm_major, int L, int row_cnt, int n_heads, int d_head,
    bool has_seq_mask, bool has_pair_mask_2d) noexcept {
  return sm_major >= 12 &&
         n_heads == 4 &&
         d_head == kHeadDim &&
         L > 0 &&
         row_cnt > 0 &&
         row_cnt <= L &&
         (L & 7) == 0 &&
         !has_seq_mask &&
         !has_pair_mask_2d;
}

#if TC2_TABD_HAS_CUDA && defined(__CUDACC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)

using bf = __nv_bfloat16;

#define TC2_TABD_DI __device__ __forceinline__

TC2_TABD_DI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
TC2_TABD_DI uint32_t swz32(uint32_t r, uint32_t g4) {
  return r * 64u + ((g4 ^ (r & 3u)) << 4);
}
TC2_TABD_DI uint32_t swz128(uint32_t r, uint32_t c8) {
  return r * 128u + ((c8 ^ (r & 7u)) << 4);
}
TC2_TABD_DI uint32_t pack_bf16(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}
TC2_TABD_DI float bf16lo(uint32_t u) {
  return __bfloat162float(*reinterpret_cast<const bf*>(&u));
}
TC2_TABD_DI float bf16hi(uint32_t u) {
  const uint16_t hi = static_cast<uint16_t>(u >> 16);
  return __bfloat162float(*reinterpret_cast<const bf*>(&hi));
}
TC2_TABD_DI float ex2f2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
TC2_TABD_DI float2 lds_f2(uint32_t addr) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(addr));
  return v;
}
TC2_TABD_DI void stg32(void* p, uint32_t v) {
  *reinterpret_cast<uint32_t*>(p) = v;
}
TC2_TABD_DI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
TC2_TABD_DI void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
TC2_TABD_DI void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
TC2_TABD_DI void mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
               ::"r"(smem_u32(b)), "r"(count) : "memory");
}
TC2_TABD_DI void mbar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
TC2_TABD_DI void mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               ::"r"(b), "r"(bytes) : "memory");
}
TC2_TABD_DI void mbar_wait_parity(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "TC2TABD_MW_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TC2TABD_MW_%=;\n}\n"
      ::"r"(b), "r"(parity) : "memory");
}
TC2_TABD_DI void tma_load_3d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      ::"r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TC2_TABD_DI void tma_load_4d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
      ::"r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
TC2_TABD_DI void tma_store_3d_non_atomic(
    const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group "
      "[%0, {%2, %3, %4}], [%1];\n"
      ::"l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TC2_TABD_DI void tma_bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N>
TC2_TABD_DI void tma_bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" ::"n"(N) : "memory");
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
TC2_TABD_DI void tma_fence_async_sm120() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
TC2_TABD_DI void stsm_x4_sm120(
    uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
TC2_TABD_DI void sync_wg_pair_sm120(int w) {
  if (w == 0) asm volatile("barrier.sync 1, 128;\n" ::: "memory");
  else        asm volatile("barrier.sync 2, 128;\n" ::: "memory");
}
TC2_TABD_DI void st_s_v4_f32_sm120(uint32_t addr, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};\n"
               ::"r"(addr), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
TC2_TABD_DI float4 ld_s_v4_f32_sm120(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr));
  return v;
}
#endif

// Opt-in BF16 Output-Residual Compensation DELTA kernel:
//   DELTA[row] = sum_{d=0..D-1} dO[row, d] * (O_bf16[row, d] + O_res[row, d])
// Cutting dQ/dK/dB RMSE when O is stored in BF16 on the backward tape.
__global__ void __launch_bounds__(128) ta_bwd_det_delta_ores_sm120_kernel(
    const bf* __restrict__ O_bf16,
    const bf* __restrict__ O_res_opt,
    const bf* __restrict__ dO,
    float* __restrict__ DELTA,
    uint64_t total_rows) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (row >= total_rows) return;
  const uint64_t base = row * static_cast<uint64_t>(kHeadDim) + lane;
  const float o_val = __bfloat162float(O_bf16[base]) +
                      (O_res_opt ? __bfloat162float(O_res_opt[base]) : 0.0f);
  float acc = __bfloat162float(dO[base]) * o_val;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, o);
  }
  if (lane == 0) DELTA[row] = acc;
}

// Deterministic 1-pass sm_120a backward kernel: ZERO cross-CTA writes, ZERO atomics!
//   - When n_kt_split == nkt and !DQ_PARTIAL_F32: writes dQ_partial via pure non-atomic TMA bulk store.
//   - When DQ_PARTIAL_F32 == true: writes dQ_partial[s_kt, h, n0_loc, qi, d] directly in FP32
//     (eliminates intermediate BF16 rounding; uses single-owner += when kt > s_kt).
//   - Always writes dB_partial[s_db, h, qi, ki] directly in FP32 (single-owner += when g > s_db).
template <int SWZ, bool DQ_PARTIAL_F32>
__global__ void __launch_bounds__(256, 2)
ta_bwd_det_1pass_bq32_r2_tma_sm120_kernel(
    int L, int row_off, int row_cnt, int q_row_off, int nqt, int nkt,
    int n_kt_split, int n_db_split,
    const __grid_constant__ CUtensorMap query_map,
    const __grid_constant__ CUtensorMap grad_output_map,
    const __grid_constant__ CUtensorMap key_map,
    const __grid_constant__ CUtensorMap value_map,
    const __grid_constant__ CUtensorMap bias_map,
    const __grid_constant__ CUtensorMap dq_part_bf16_map,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    bf* __restrict__ DK,
    bf* __restrict__ DV,
    float* __restrict__ DQ_PARTIAL_F32_PTR,
    float* __restrict__ DB_PARTIAL_F32_PTR,
    uint32_t* __restrict__ g_info) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  if (g_info != nullptr && __ldg(g_info) != 0u) return;
  extern __shared__ __align__(128) unsigned char raw[];
  const uint32_t sraw = smem_u32(raw);
  const uint32_t spad = (1024u - (sraw & 1023u)) & 1023u;
  const uint32_t sb = sraw + spad;
  auto sK  = [&](int w) { return sb + kOffK + static_cast<uint32_t>(w) * 4096u; };
  auto sQ  = [&](int d, int w) { return sb + kOffQ + static_cast<uint32_t>(d * 4096 + w * 2048); };
  auto sDO = [&](int d, int w) { return sb + kOffDO + static_cast<uint32_t>(d * 4096 + w * 2048); };
  const uint32_t sB = sb + kOffB;
  auto sDS = [&](int w) { return sb + kOffDS + static_cast<uint32_t>(w) * 4096u; };
  auto sL  = [&](int d, int w) { return reinterpret_cast<float*>(raw + spad + kOffRT + (d * 2 + w) * 256); };
  auto sDl = [&](int d, int w) { return reinterpret_cast<float*>(raw + spad + kOffRT + (d * 2 + w) * 256 + 128); };
  uint64_t* mbar = reinterpret_cast<uint64_t*>(raw + spad + kOffMB);
  const uint32_t mb_kv = sb + kOffMB;
  auto mb_qd = [&](int d) { return mb_kv + 8u * (1u + static_cast<uint32_t>(d)); };
  const uint32_t mb_b = mb_kv + 24u;

  const int tid = threadIdx.x, w = tid >> 7, T = tid & 127;
  const int wi = T >> 5, lane = tid & 31, g8 = lane >> 2, q4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  const int sr = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), sc8 = lane >> 4;
  const int krow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int qh = wi >> 1, dh = wi & 1;
  const int nrg = (row_cnt + 1) >> 1;
  const int n_heads = 4;
  const int ntasks = n_kt_split * n_heads * n_db_split;
  const size_t LL = static_cast<size_t>(L) * static_cast<size_t>(L);
  const size_t q_split_stride = static_cast<size_t>(n_heads) * static_cast<size_t>(row_cnt) *
                                static_cast<size_t>(L) * static_cast<size_t>(kHeadDim);
  const size_t b_split_stride = static_cast<size_t>(n_heads) * LL;

  if (tid == 0) {
    if (blockIdx.x == 0 && g_info != nullptr) g_info[1] = 1u;
    for (int i = 0; i < 4; ++i) mbar_init(mbar + i, 1u);
    mbar_init_fence();
  }
  __syncthreads();

  uint32_t kv_ph = 0u, qd_ph0 = 0u, qd_ph1 = 0u, b_ph = 0u;
  bool dq_in = false;

  for (int task = blockIdx.x; task < ntasks; task += gridDim.x) {
    int s_kt, h, s_db;
    if constexpr (SWZ == 0) {
      s_kt = task % n_kt_split;
      const int rr = task / n_kt_split;
      h = rr & 3;
      s_db = rr >> 2;
    } else {
      s_db = task % n_db_split;
      const int rr = task / n_db_split;
      s_kt = rr % n_kt_split;
      h = rr / n_kt_split;
    }

    // Disjoint partition guarantees single-CTA ownership over:
    //   dQ_partial[s_kt, h, n0_loc, :, :] for g in {s_db + m*n_db_split}
    //   dB_partial[s_db, h, :, kt*64:(kt+1)*64] for kt in {s_kt + p*n_kt_split}
    for (int g = s_db; g < nrg; g += n_db_split) {
      const int n0_loc = g * 2 + w;
      const bool rlive = (n0_loc < row_cnt);
      const bool first_g = (g == s_db);

      for (int kt = s_kt; kt < nkt; kt += n_kt_split) {
        const int k_valid = min(64, L - kt * 64);
        const bool first_kt = (kt == s_kt);

        if (tid == 0) {
          mbar_expect_tx(mb_kv, 16384u);
          for (int ww = 0; ww < 2; ++ww) {
            const int ns_abs = row_off + min(g * 2 + ww, row_cnt - 1);
            tma_load_4d(&key_map, sK(ww), mb_kv, 0, kt * 64, ns_abs, h);
            tma_load_4d(&value_map, sDS(ww), mb_kv, 0, kt * 64, ns_abs, h);
          }
        }
        mbar_wait_parity(mb_kv, kv_ph);
        kv_ph ^= 1u;
        tma_fence_async_sm120();
        __syncthreads();

        uint32_t kf[2][4], vf[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          ldsm_x4(kf[ks], sK(w) + swz32(krow, 2 * ks + (lane >> 4)));
          ldsm_x4(vf[ks], sDS(w) + swz32(krow, 2 * ks + (lane >> 4)));
        }
        __syncthreads();

        auto fire_qd = [&](int qt, int d) {
          if (tid == 0) {
            const uint32_t mb = mb_qd(d);
            mbar_expect_tx(mb, 8192u);
            for (int ww = 0; ww < 2; ++ww) {
              const int ns_loc = min(g * 2 + ww, row_cnt - 1);
              tma_load_4d(&query_map, sQ(d, ww), mb, 0, qt * 32, q_row_off + ns_loc, h);
              tma_load_4d(&grad_output_map, sDO(d, ww), mb, 0, qt * 32, ns_loc, h);
            }
          }
        };
        fire_qd(0, 0);
        float dk[4][4] = {}, dv[4][4] = {};

        for (int qt = 0; qt < nqt; ++qt) {
          const int ds = qt & 1, nds = ds ^ 1;
          if (tid == 0) {
            mbar_expect_tx(mb_b, 4096u);
            tma_load_3d(&bias_map, sB, mb_b, kt * 64, qt * 32, h);
          }
          if (T < 32) {
            const int ns_loc = min(n0_loc, row_cnt - 1);
            const int li = (h * L + row_off + ns_loc) * L + qt * 32 + T;
            const int di = (h * row_cnt + ns_loc) * L + qt * 32 + T;
            const bool ok_rt = rlive && (qt * 32 + T < L);
            sL(ds, w)[T] = ok_rt ? __ldg(LSE + li) : 1e38f;
            sDl(ds, w)[T] = ok_rt ? __ldg(DELTA + di) : 0.f;
          }
          mbar_wait_parity(mb_qd(ds), ds ? qd_ph1 : qd_ph0);
          if (ds) qd_ph1 ^= 1u; else qd_ph0 ^= 1u;
          mbar_wait_parity(mb_b, b_ph);
          b_ph ^= 1u;
          tma_fence_async_sm120();
          __syncthreads();
          if (qt + 1 < nqt) fire_qd(qt + 1, nds);

          float sc[4][4] = {}, dp[4][4] = {};
#pragma unroll
          for (int qq = 0; qq < 2; ++qq) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
              uint32_t qv[4], ov[4];
              const uint32_t off = swz32(
                  16 * qq + 8 * ((lane >> 4) & 1) + (lane & 7),
                  2 * ks + ((lane >> 3) & 1));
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
              const float2 ls = lds_f2(smem_u32(lp + c0));
              const float2 dl = lds_f2(smem_u32(dlp + c0));
              const bool qv0 = (c0 < q_valid) && (ls.x > -1e37f) && (ls.x < 1e37f);
              const bool qv1 = (c0 + 1 < q_valid) && (ls.y > -1e37f) && (ls.y < 1e37f);
              const float p0 = (rlive && ko0 && qv0) ? ex2f2(fmaf(sc[nt][0], kScl32, bval[ni][0] * kLog2E) - ls.x) : 0.f;
              const float p1 = (rlive && ko0 && qv1) ? ex2f2(fmaf(sc[nt][1], kScl32, bval[ni][1] * kLog2E) - ls.y) : 0.f;
              const float p2 = (rlive && ko1 && qv0) ? ex2f2(fmaf(sc[nt][2], kScl32, bval[ni][2] * kLog2E) - ls.x) : 0.f;
              const float p3 = (rlive && ko1 && qv1) ? ex2f2(fmaf(sc[nt][3], kScl32, bval[ni][3] * kLog2E) - ls.y) : 0.f;
              dp[nt][0] = (p0 != 0.f) ? (p0 * (dp[nt][0] - dl.x)) : 0.f;
              dp[nt][1] = (p1 != 0.f) ? (p1 * (dp[nt][1] - dl.y)) : 0.f;
              dp[nt][2] = (p2 != 0.f) ? (p2 * (dp[nt][2] - dl.x)) : 0.f;
              dp[nt][3] = (p3 != 0.f) ? (p3 * (dp[nt][3] - dl.y)) : 0.f;
              pa[qq][2 * ni + 0] = pack_bf16(p0, p1);
              pa[qq][2 * ni + 1] = pack_bf16(p2, p3);
            }
          }

          // Deterministic dB partial write into exclusive DB_PARTIAL_F32_PTR[s_db, h, qt*32:..., kt*64:...].
          {
            const int k0 = 16 * wi + g8, q0 = 2 * q4;
            float* dbp = reinterpret_cast<float*>(raw + spad + kOffDB);
            if (w == 0) {
#pragma unroll
              for (int nt = 0; nt < 4; ++nt) {
                const int qr = 8 * nt + q0;
                dbp[qr * 64 + k0] = dp[nt][0];
                dbp[(qr + 1) * 64 + k0] = dp[nt][1];
                dbp[qr * 64 + k0 + 8] = dp[nt][2];
                dbp[(qr + 1) * 64 + k0 + 8] = dp[nt][3];
              }
            }
            __syncthreads();
            if (w == 1) {
              float* db_base = DB_PARTIAL_F32_PTR +
                               static_cast<size_t>(s_db) * b_split_stride +
                               static_cast<size_t>(h) * LL;
#pragma unroll
              for (int nt = 0; nt < 4; ++nt) {
                const int qr = 8 * nt + q0;
                const float v0 = dbp[qr * 64 + k0] + dp[nt][0];
                const float v1 = dbp[(qr + 1) * 64 + k0] + dp[nt][1];
                const float v2 = dbp[qr * 64 + k0 + 8] + dp[nt][2];
                const float v3 = dbp[(qr + 1) * 64 + k0 + 8] + dp[nt][3];
                const int aq0 = qt * 32 + qr;
                const int aq1 = aq0 + 1;
                const int ak0 = kt * 64 + k0;
                const int ak1 = ak0 + 8;
                if (aq0 < L && ak0 < L) {
                  float* dst = db_base + static_cast<size_t>(aq0) * L + ak0;
                  *dst = first_g ? v0 : (*dst + v0);
                }
                if (aq1 < L && ak0 < L) {
                  float* dst = db_base + static_cast<size_t>(aq1) * L + ak0;
                  *dst = first_g ? v1 : (*dst + v1);
                }
                if (aq0 < L && ak1 < L) {
                  float* dst = db_base + static_cast<size_t>(aq0) * L + ak1;
                  *dst = first_g ? v2 : (*dst + v2);
                }
                if (aq1 < L && ak1 < L) {
                  float* dst = db_base + static_cast<size_t>(aq1) * L + ak1;
                  *dst = first_g ? v3 : (*dst + v3);
                }
              }
            }
          }

          uint32_t sa[2][4];
#pragma unroll
          for (int qq = 0; qq < 2; ++qq) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
              const int nt = 2 * qq + ni;
              sa[qq][2 * ni + 0] = pack_bf16(dp[nt][0] * kSmScale32, dp[nt][1] * kSmScale32);
              sa[qq][2 * ni + 1] = pack_bf16(dp[nt][2] * kSmScale32, dp[nt][3] * kSmScale32);
            }
          }
          if constexpr (!DQ_PARTIAL_F32) {
            if (dq_in && T == 0) tma_bulk_wait_read<0>();
          }
          sync_wg_pair_sm120(w);
#pragma unroll
          for (int qq = 0; qq < 2; ++qq) {
            stsm_x4_sm120(
                sDS(w) + swz32(sr, 2 * qq + sc8),
                sa[qq][0], sa[qq][1], sa[qq][2], sa[qq][3]);
          }
#pragma unroll
          for (int qq = 0; qq < 2; ++qq) {
#pragma unroll
            for (int np = 0; np < 2; ++np) {
              uint32_t ov[4], qv[4];
              const uint32_t off = swz32(
                  16 * qq + 8 * ((lane >> 3) & 1) + (lane & 7),
                  2 * np + (lane >> 4));
              ldsm_x4_t(ov, sDO(ds, w) + off);
              mma(dv[2 * np + 0], pa[qq], ov[0], ov[1]);
              mma(dv[2 * np + 1], pa[qq], ov[2], ov[3]);
              ldsm_x4_t(qv, sQ(ds, w) + off);
              mma(dk[2 * np + 0], sa[qq], qv[0], qv[1]);
              mma(dk[2 * np + 1], sa[qq], qv[2], qv[3]);
            }
          }
          sync_wg_pair_sm120(w);
          float dq[2][4] = {};
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            uint32_t ds_t[4], kb[4];
            ldsm_x4_t(ds_t, sDS(w) + swz32(16 * kk + (lane & 7) + 8 * (lane >> 4), 2 * qh + ((lane >> 3) & 1)));
            ldsm_x4_t(kb, sK(w) + swz32(16 * kk + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * dh + (lane >> 4)));
            mma(dq[0], ds_t, kb[0], kb[1]);
            mma(dq[1], ds_t, kb[2], kb[3]);
          }

          // Deterministic dQ partial store (ZERO cross-CTA collisions, ZERO atomics!).
          if constexpr (DQ_PARTIAL_F32) {
            if (rlive) {
              const int qr0 = qt * 32 + 16 * qh + g8;
              const int qr1 = qr0 + 8;
              const int dc0 = 16 * dh + 2 * q4;
              const int dc1 = dc0 + 8;
              float* dqp_base = DQ_PARTIAL_F32_PTR +
                                static_cast<size_t>(s_kt) * q_split_stride +
                                static_cast<size_t>(h * row_cnt + n0_loc) * static_cast<size_t>(L) * kHeadDim;
              if (qr0 < L) {
                float2* p0 = reinterpret_cast<float2*>(dqp_base + static_cast<size_t>(qr0) * kHeadDim + dc0);
                float2* p1 = reinterpret_cast<float2*>(dqp_base + static_cast<size_t>(qr0) * kHeadDim + dc1);
                if (first_kt) {
                  *p0 = make_float2(dq[0][0], dq[0][1]);
                  *p1 = make_float2(dq[1][0], dq[1][1]);
                } else {
                  const float2 c0 = *p0;
                  const float2 c1 = *p1;
                  *p0 = make_float2(c0.x + dq[0][0], c0.y + dq[0][1]);
                  *p1 = make_float2(c1.x + dq[1][0], c1.y + dq[1][1]);
                }
              }
              if (qr1 < L) {
                float2* p0 = reinterpret_cast<float2*>(dqp_base + static_cast<size_t>(qr1) * kHeadDim + dc0);
                float2* p1 = reinterpret_cast<float2*>(dqp_base + static_cast<size_t>(qr1) * kHeadDim + dc1);
                if (first_kt) {
                  *p0 = make_float2(dq[0][2], dq[0][3]);
                  *p1 = make_float2(dq[1][2], dq[1][3]);
                } else {
                  const float2 c0 = *p0;
                  const float2 c1 = *p1;
                  *p0 = make_float2(c0.x + dq[0][2], c0.y + dq[0][3]);
                  *p1 = make_float2(c1.x + dq[1][2], c1.y + dq[1][3]);
                }
              }
            }
          } else {
            // BF16 partial path requires n_kt_split == nkt (single kt per split, pure non-atomic TMA store!).
            sync_wg_pair_sm120(w);
            stsm_x4_sm120(
                sDS(w) + swz32(16 * qh + (lane & 7) + 8 * ((lane >> 3) & 1), 2 * dh + (lane >> 4)),
                pack_bf16(dq[0][0], dq[0][1]), pack_bf16(dq[0][2], dq[0][3]),
                pack_bf16(dq[1][0], dq[1][1]), pack_bf16(dq[1][2], dq[1][3]));
            tma_fence_async_sm120();
            sync_wg_pair_sm120(w);
            if (T == 0 && rlive) {
              tma_store_3d_non_atomic(
                  &dq_part_bf16_map, sDS(w), 0, qt * 32,
                  (s_kt * n_heads + h) * row_cnt + n0_loc);
              tma_bulk_commit();
            }
            if (rlive) dq_in = true;
          }
        }  // qt loop

        if constexpr (!DQ_PARTIAL_F32) {
          if (dq_in && T == 0) tma_bulk_wait_read<0>();
          dq_in = false;
        }
        if (rlive) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int ki = kt * 64 + 16 * wi + g8 + 8 * hh;
            if (ki < L) {
              bf* dkr = DK + (static_cast<size_t>(h * row_cnt + n0_loc) * L + ki) * kHeadDim;
              bf* dvr = DV + (static_cast<size_t>(h * row_cnt + n0_loc) * L + ki) * kHeadDim;
#pragma unroll
              for (int nt = 0; nt < 4; ++nt) {
                stg32(dkr + 8 * nt + 2 * q4, pack_bf16(dk[nt][2 * hh], dk[nt][2 * hh + 1]));
                stg32(dvr + 8 * nt + 2 * q4, pack_bf16(dv[nt][2 * hh], dv[nt][2 * hh + 1]));
              }
            }
          }
        }
        __syncthreads();
      }  // kt loop
    }  // g loop
  }  // task loop
#else
  (void)L; (void)row_off; (void)row_cnt; (void)q_row_off; (void)nqt; (void)nkt;
  (void)n_kt_split; (void)n_db_split;
  (void)query_map; (void)grad_output_map; (void)key_map; (void)value_map;
  (void)bias_map; (void)dq_part_bf16_map;
  (void)LSE; (void)DELTA; (void)DK; (void)DV;
  (void)DQ_PARTIAL_F32_PTR; (void)DB_PARTIAL_F32_PTR;
  if (g_info != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
    g_info[0] = 1u;  // Unsupported arch flag (single writer, zero atomics).
  }
#endif
}

// Deterministic ordered reduction epilogue for dQ_partial[n_kt_split, N] -> dQ_out[N].
// Strict ascending s = 0 .. n_kt_split - 1 FP32 accumulation -> bitwise-identical every run!
template <bool DQ_PARTIAL_F32>
__global__ void __launch_bounds__(256) ta_bwd_det_reduce_dq_kernel(
    const void* __restrict__ dq_partial,
    bf* __restrict__ dq_out_bf16,
    float* __restrict__ dq_out_f32_opt,
    uint64_t split_elems,
    int n_kt_split) {
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < split_elems; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    float acc = 0.0f;
    if constexpr (DQ_PARTIAL_F32) {
      const float* p = static_cast<const float*>(dq_partial);
      for (int s = 0; s < n_kt_split; ++s) {
        acc += p[static_cast<uint64_t>(s) * split_elems + idx];
      }
    } else {
      const bf* p = static_cast<const bf*>(dq_partial);
      for (int s = 0; s < n_kt_split; ++s) {
        acc += __bfloat162float(p[static_cast<uint64_t>(s) * split_elems + idx]);
      }
    }
    if (dq_out_bf16) dq_out_bf16[idx] = __float2bfloat16_rn(acc);
    if (dq_out_f32_opt) dq_out_f32_opt[idx] = acc;
  }
}

// Deterministic ordered reduction epilogue for dB_partial[n_db_split, H*L*L] -> dB_out[H*L*L].
// Strict ascending s = 0 .. n_db_split - 1 FP32 accumulation -> bitwise-identical every run!
__global__ void __launch_bounds__(256) ta_bwd_det_reduce_db_kernel(
    const float* __restrict__ db_partial,
    float* __restrict__ db_out_f32,
    bf* __restrict__ db_out_bf16_opt,
    uint64_t split_elems,
    int n_db_split,
    uint8_t accum_out) {
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < split_elems; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    float acc = accum_out && db_out_f32 ? db_out_f32[idx] : 0.0f;
    for (int s = 0; s < n_db_split; ++s) {
      acc += db_partial[static_cast<uint64_t>(s) * split_elems + idx];
    }
    if (db_out_f32) db_out_f32[idx] = acc;
    if (db_out_bf16_opt) db_out_bf16_opt[idx] = __float2bfloat16_rn(acc);
  }
}

inline int32_t ta_bwd_det_sm120_launch_reduce(
    const TaBwdDetPlan& plan,
    const void* dq_partial,
    const float* db_partial,
    bf* dq_out_bf16,
    float* dq_out_f32_opt,
    float* db_out_f32,
    bf* db_out_bf16_opt,
    uint8_t accum_db,
    cudaStream_t stream) noexcept {
  if (plan.L <= 0 || plan.row_cnt <= 0 || plan.n_heads <= 0 || plan.d_head <= 0) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  const uint64_t dq_elems = static_cast<uint64_t>(plan.n_heads) * plan.row_cnt *
                            plan.L * plan.d_head;
  const uint64_t db_elems = static_cast<uint64_t>(plan.n_heads) * plan.L * plan.L;
  const unsigned g_dq = static_cast<unsigned>(
      (dq_elems + 255ULL) / 256ULL > 65535ULL ? 65535ULL : ((dq_elems + 255ULL) / 256ULL));
  const unsigned g_db = static_cast<unsigned>(
      (db_elems + 255ULL) / 256ULL > 65535ULL ? 65535ULL : ((db_elems + 255ULL) / 256ULL));
  if (plan.dq_partial_fp32) {
    ta_bwd_det_reduce_dq_kernel<true><<<g_dq ? g_dq : 1u, 256, 0, stream>>>(
        dq_partial, dq_out_bf16, dq_out_f32_opt, dq_elems, plan.n_kt_split);
  } else {
    ta_bwd_det_reduce_dq_kernel<false><<<g_dq ? g_dq : 1u, 256, 0, stream>>>(
        dq_partial, dq_out_bf16, dq_out_f32_opt, dq_elems, plan.n_kt_split);
  }
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  ta_bwd_det_reduce_db_kernel<<<g_db ? g_db : 1u, 256, 0, stream>>>(
      db_partial, db_out_f32, db_out_bf16_opt, db_elems, plan.n_db_split, accum_db);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

// Zero -lcuda link dependency driver entry-point lookup for cuTensorMapEncodeTiled.
// Warm once outside CUDA graph capture when using ta_bwd_det_sm120_launch_tma.
inline PFN_cuTensorMapEncodeTiled_v12000 ta_bwd_det_sm120_tma_encoder() noexcept {
  static const auto fn = []() -> PFN_cuTensorMapEncodeTiled_v12000 {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr = cudaDriverEntryPointSuccess;
#if CUDART_VERSION >= 12050
    const cudaError_t st = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qr);
#else
    const cudaError_t st = cudaGetDriverEntryPoint(
        "cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
#endif
    return (st == cudaSuccess && qr == cudaDriverEntryPointSuccess && p != nullptr)
               ? reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p)
               : nullptr;
  }();
  return fn;
}

inline bool ta_bwd_det_sm120_aligned16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

// Safe, self-contained launcher for head-major [H=4, L, L, D=32] unmasked inputs on sm_120a+.
// Rejects ineligible shapes, misaligned pointers, or undersized partial scratch cleanly.
inline int32_t ta_bwd_det_sm120_launch_tma(
    int sm_major,
    const TaBwdDetPlan& plan,
    int row_off,
    int q_row_off,
    int q_rows,
    int do_rows,
    const bf* q_hld,
    const bf* do_hld,
    const bf* k_hld,
    const bf* v_hld,
    const bf* b_hll,
    const float* lse_hll,
    const float* delta_hll,
    bf* dk_hld,
    bf* dv_hld,
    void* scratch,
    uint64_t scratch_bytes,
    uint32_t* g_info,
    cudaStream_t stream) noexcept {
  if (!ta_bwd_det_sm120_is_eligible(
          sm_major, plan.L, plan.row_cnt, plan.n_heads, plan.d_head, false, false)) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  if (!q_hld || !do_hld || !k_hld || !v_hld || !b_hll || !lse_hll || !delta_hll ||
      !dk_hld || !dv_hld || !scratch) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (row_off < 0 || q_row_off < 0 || q_rows < plan.row_cnt || do_rows < plan.row_cnt ||
      row_off + plan.row_cnt > plan.L || q_row_off + plan.row_cnt > q_rows) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (plan.n_kt_split <= 0 || plan.n_db_split <= 0 || plan.ntasks <= 0 ||
      (!plan.dq_partial_fp32 && plan.n_kt_split < plan.nkt)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (scratch_bytes < plan.total_scratch_bytes) {
    return AFM_PF_ERR_OOM;
  }
  if (!ta_bwd_det_sm120_aligned16(q_hld) || !ta_bwd_det_sm120_aligned16(do_hld) ||
      !ta_bwd_det_sm120_aligned16(k_hld) || !ta_bwd_det_sm120_aligned16(v_hld) ||
      !ta_bwd_det_sm120_aligned16(b_hll) || !ta_bwd_det_sm120_aligned16(scratch)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  PFN_cuTensorMapEncodeTiled_v12000 encode = ta_bwd_det_sm120_tma_encoder();
  if (!encode) return AFM_PF_ERR_UNSUPPORTED;

  const uint64_t Lu = static_cast<uint64_t>(plan.L);
  const uint64_t Du = static_cast<uint64_t>(kHeadDim);
  const uint64_t rcu = static_cast<uint64_t>(plan.row_cnt);
  const uint32_t elem_s4[4] = {1u, 1u, 1u, 1u};
  const uint32_t elem_s3[3] = {1u, 1u, 1u};

  auto enc_4d = [&](CUtensorMap* m, const void* ptr, uint64_t dim2, uint32_t box1) -> bool {
    const uint64_t gdim[4] = {Du, Lu, dim2, 4ULL};
    const uint64_t gstr[3] = {Du * 2ULL, Lu * Du * 2ULL, dim2 * Lu * Du * 2ULL};
    const uint32_t bdim[4] = {static_cast<uint32_t>(Du), box1, 1u, 1u};
    return encode(
               m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4u, const_cast<void*>(ptr),
               gdim, gstr, bdim, elem_s4,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  };
  auto enc_3d_b = [&](CUtensorMap* m, const void* ptr) -> bool {
    const uint64_t gdim[3] = {Lu, Lu, 4ULL};
    const uint64_t gstr[2] = {Lu * 2ULL, Lu * Lu * 2ULL};
    const uint32_t bdim[3] = {64u, 32u, 1u};
    return encode(
               m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3u, const_cast<void*>(ptr),
               gdim, gstr, bdim, elem_s3,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  };
  auto enc_3d_dq = [&](CUtensorMap* m, void* ptr) -> bool {
    const uint64_t gdim[3] = {Du, Lu, static_cast<uint64_t>(plan.n_kt_split) * 4ULL * rcu};
    const uint64_t gstr[2] = {Du * 2ULL, Lu * Du * 2ULL};
    const uint32_t bdim[3] = {static_cast<uint32_t>(Du), 32u, 1u};
    return encode(
               m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3u, ptr,
               gdim, gstr, bdim, elem_s3,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  };

  auto* ws = static_cast<uint8_t*>(scratch);
  void* dq_part = ws + plan.dq_partial_off;
  float* db_part = reinterpret_cast<float*>(ws + plan.db_partial_off);

  CUtensorMap query_map{}, grad_output_map{}, key_map{}, value_map{};
  CUtensorMap bias_map{}, dq_part_bf16_map{};
  if (!enc_4d(&query_map, q_hld, static_cast<uint64_t>(q_rows), 32u) ||
      !enc_4d(&grad_output_map, do_hld, static_cast<uint64_t>(do_rows), 32u) ||
      !enc_4d(&key_map, k_hld, Lu, 64u) ||
      !enc_4d(&value_map, v_hld, Lu, 64u) ||
      !enc_3d_b(&bias_map, b_hll) ||
      (!plan.dq_partial_fp32 && !enc_3d_dq(&dq_part_bf16_map, dq_part))) {
    return AFM_PF_ERR_CUDA;
  }

  const unsigned grid = static_cast<unsigned>(plan.ntasks > 65535 ? 65535 : plan.ntasks);
  if (plan.dq_partial_fp32) {
    ta_bwd_det_1pass_bq32_r2_tma_sm120_kernel<0, true>
        <<<grid, 256, static_cast<size_t>(kSmemBytes), stream>>>(
            plan.L, row_off, plan.row_cnt, q_row_off, plan.nqt, plan.nkt,
            plan.n_kt_split, plan.n_db_split,
            query_map, grad_output_map, key_map, value_map, bias_map, dq_part_bf16_map,
            lse_hll, delta_hll, dk_hld, dv_hld,
            static_cast<float*>(dq_part), db_part, g_info);
  } else {
    ta_bwd_det_1pass_bq32_r2_tma_sm120_kernel<0, false>
        <<<grid, 256, static_cast<size_t>(kSmemBytes), stream>>>(
            plan.L, row_off, plan.row_cnt, q_row_off, plan.nqt, plan.nkt,
            plan.n_kt_split, plan.n_db_split,
            query_map, grad_output_map, key_map, value_map, bias_map, dq_part_bf16_map,
            lse_hll, delta_hll, dk_hld, dv_hld,
            nullptr, db_part, g_info);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

#endif  // TC2_TABD_HAS_CUDA && __CUDACC__ && CUDART_VERSION >= 12000

}  // namespace tc2_ta_bwd_det_sm120

#endif  // TC2_TRIATTN_BWD_DET_SM120A_CUH_
