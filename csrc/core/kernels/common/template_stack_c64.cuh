// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Native SRAM-fused C=64 TemplatePairStack kernels (H=4, D_h=16, expand=2)
// and empty-Extra-MSA helper kernels (C_z=128) for ariax-formers Wave 3C-1.
//
// Exact AF2-Multimer TemplateEmbeddingIteration sublayer ordering
// (modules_multimer.py:806-842):
//   1. triangle_multiplication_outgoing  (c_mid=64, per_row drop 0.25)
//   2. triangle_multiplication_incoming  (c_mid=64, per_row drop 0.25)
//   3. triangle_attention_starting_node  (H=4, D_h=16, per_row drop 0.25)
//   4. triangle_attention_ending_node    (H=4, D_h=16, per_col drop 0.25)
//   5. pair_transition                   (64->128->64, no dropout)
//
// Plus:
//   - SingleTemplateEmbedding output_layer_norm (C=64) fwd/bwd
//   - TemplateEmbedding mean -> relu -> output_linear (64->128) fwd/bwd
//   - Empty-Extra-MSA exact OPM (output_b / bf16(1e-3)) residual fwd/bwd
//   - C=128 pad/unpad/mask/keep helpers for arbitrary odd L (e.g. L=201)
//
// Design guarantees:
//   - Pure PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 + ldmatrix.x4
//     compatible with sm_80, sm_86, sm_89, sm_90a, and sm_120a.
//   - 0 B local spills, <=48 KiB dynamic SMEM per CTA (high occupancy on all arches).
//   - Separate physical seq_mask_u8[L] (NaN-poison safe zero-select) and logical
//     pair_mask_2d_u8[L, L] (supports arbitrary asymmetric & multichain masks).
//   - Canonical AF2 [in, out] weight layout (NO silent half-swap in incoming TriMul:
//     incoming contraction directly executes B_c^T @ A_c for 'kjc,kic->ijc').
//   - Zero cudaMalloc/cudaFree/ScratchPool; 100% CMDBUF=1 capture safe.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "../../abi/tc2_trunk_abi.h"

namespace tc2_tmpl64 {

using bf = __nv_bfloat16;

constexpr int kCt = 64;
constexpr int kTmH = 64;
constexpr int kHeads = 4;
constexpr int kDh = 16;
constexpr int kPtH = 128;
constexpr int kPtMaskWords = kPtH / 32;  // 4 uint32 per pair row (16 B)
constexpr int kCz = 128;
constexpr float kInv64 = 1.0f / 64.0f;
constexpr float kAttnScale16 = 0.25f;  // 1 / sqrt(16), exact power of two
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLogitClip = 1e8f;
constexpr float kMaskBias = -1e9f;
// Finite sentinel disjoint from valid LSE in [-1e8, 1e8 + log(L)] for all-masked rows (0 extra bytes).
constexpr float kAllMaskedLse = -1e30f;
constexpr float kAllMaskedLseThresh = -2e8f;

// ---------------------------------------------------------------------------
// Canonical 256B-aligned C=64 Template weight slab offsets (per block).
// Exact canonical Haiku [in, out] BF16 matrices + FP32 LN/biases.
// ---------------------------------------------------------------------------
constexpr uint64_t t64_align256(uint64_t n) noexcept {
  return (n + 255ULL) & ~255ULL;
}

struct Tm64WeightLayout {
  static constexpr uint64_t kLnIn = 0ULL;                                      // [2, 64] F32
  static constexpr uint64_t kWProj = kLnIn + t64_align256(2ULL * 64ULL * 4ULL);// [64, 128] BF16
  static constexpr uint64_t kBProj = kWProj + t64_align256(64ULL * 128ULL * 2ULL); // [128] F32
  static constexpr uint64_t kWGate = kBProj + t64_align256(128ULL * 4ULL);     // [64, 128] BF16
  static constexpr uint64_t kBGate = kWGate + t64_align256(64ULL * 128ULL * 2ULL); // [128] F32
  static constexpr uint64_t kLnC = kBGate + t64_align256(128ULL * 4ULL);       // [2, 64] F32
  static constexpr uint64_t kWOut = kLnC + t64_align256(2ULL * 64ULL * 4ULL);  // [64, 64] BF16
  static constexpr uint64_t kBOut = kWOut + t64_align256(64ULL * 64ULL * 2ULL);// [64] F32
  static constexpr uint64_t kWGo = kBOut + t64_align256(64ULL * 4ULL);         // [64, 64] BF16
  static constexpr uint64_t kBGo = kWGo + t64_align256(64ULL * 64ULL * 2ULL);  // [64] F32
  static constexpr uint64_t kTotalBytes = kBGo + t64_align256(64ULL * 4ULL);
};

struct Ta64WeightLayout {
  static constexpr uint64_t kLn = 0ULL;                                        // [2, 64] F32
  static constexpr uint64_t kWQkvg = kLn + t64_align256(2ULL * 64ULL * 4ULL);  // [64, 256] BF16 (Q,K,V,G)
  static constexpr uint64_t kWB = kWQkvg + t64_align256(64ULL * 256ULL * 2ULL);// [64, 4] BF16
  static constexpr uint64_t kBG = kWB + t64_align256(64ULL * 4ULL * 2ULL);     // [64] F32
  static constexpr uint64_t kWO = kBG + t64_align256(64ULL * 4ULL);            // [64, 64] BF16
  static constexpr uint64_t kBO = kWO + t64_align256(64ULL * 64ULL * 2ULL);    // [64] F32
  static constexpr uint64_t kTotalBytes = kBO + t64_align256(64ULL * 4ULL);
};

struct Pt64WeightLayout {
  static constexpr uint64_t kLn = 0ULL;                                        // [2, 64] F32
  static constexpr uint64_t kW1 = kLn + t64_align256(2ULL * 64ULL * 4ULL);     // [64, 128] BF16
  static constexpr uint64_t kB1 = kW1 + t64_align256(64ULL * 128ULL * 2ULL);   // [128] F32
  static constexpr uint64_t kW2 = kB1 + t64_align256(128ULL * 4ULL);           // [128, 64] BF16
  static constexpr uint64_t kB2 = kW2 + t64_align256(128ULL * 64ULL * 2ULL);   // [64] F32
  static constexpr uint64_t kTotalBytes = kB2 + t64_align256(64ULL * 4ULL);
};

struct Tmpl64BlockWeightLayout {
  static constexpr uint64_t kTmOut = 0ULL;
  static constexpr uint64_t kTmIn = kTmOut + Tm64WeightLayout::kTotalBytes;
  static constexpr uint64_t kTaStart = kTmIn + Tm64WeightLayout::kTotalBytes;
  static constexpr uint64_t kTaEnd = kTaStart + Ta64WeightLayout::kTotalBytes;
  static constexpr uint64_t kPt = kTaEnd + Ta64WeightLayout::kTotalBytes;
  static constexpr uint64_t kTotalBytes = kPt + Pt64WeightLayout::kTotalBytes;
};

struct Tmpl64TailWeightLayout {
  static constexpr uint64_t kOutLn = 0ULL;                                     // [2, 64] F32
  static constexpr uint64_t kOutW = kOutLn + t64_align256(2ULL * 64ULL * 4ULL);// [64, 128] BF16
  static constexpr uint64_t kOutB = kOutW + t64_align256(64ULL * 128ULL * 2ULL);// [128] F32
  static constexpr uint64_t kTotalBytes = kOutB + t64_align256(128ULL * 4ULL);
};

static_assert(Tm64WeightLayout::kTotalBytes == 51712ULL, "Tm64 weight size");
static_assert(Ta64WeightLayout::kTotalBytes == 42496ULL, "Ta64 weight size");
static_assert(Pt64WeightLayout::kTotalBytes == 34048ULL, "Pt64 weight size");
static_assert(Tmpl64BlockWeightLayout::kTotalBytes == 222464ULL, "Tmpl64 block weight size");
static_assert(Tmpl64TailWeightLayout::kTotalBytes == 17408ULL, "Tmpl64 tail weight size");

struct Tm64WeightPtrs {
  const float* ln_in_s;
  const float* ln_in_o;
  const bf* w_proj;
  const float* b_proj;
  const bf* w_gate;
  const float* b_gate;
  const float* ln_c_s;
  const float* ln_c_o;
  const bf* w_out;
  const float* b_out;
  const bf* w_go;
  const float* b_go;
};

struct Ta64WeightPtrs {
  const float* ln_s;
  const float* ln_o;
  const bf* w_qkvg;
  const bf* w_b;
  const float* b_g;
  const bf* w_o;
  const float* b_o;
};

struct Pt64WeightPtrs {
  const float* ln_s;
  const float* ln_o;
  const bf* w1;
  const float* b1;
  const bf* w2;
  const float* b2;
};

inline Tm64WeightPtrs unpack_tm64(const uint8_t* p) noexcept {
  return Tm64WeightPtrs{
      reinterpret_cast<const float*>(p + Tm64WeightLayout::kLnIn),
      reinterpret_cast<const float*>(p + Tm64WeightLayout::kLnIn) + kCt,
      reinterpret_cast<const bf*>(p + Tm64WeightLayout::kWProj),
      reinterpret_cast<const float*>(p + Tm64WeightLayout::kBProj),
      reinterpret_cast<const bf*>(p + Tm64WeightLayout::kWGate),
      reinterpret_cast<const float*>(p + Tm64WeightLayout::kBGate),
      reinterpret_cast<const float*>(p + Tm64WeightLayout::kLnC),
      reinterpret_cast<const float*>(p + Tm64WeightLayout::kLnC) + kCt,
      reinterpret_cast<const bf*>(p + Tm64WeightLayout::kWOut),
      reinterpret_cast<const float*>(p + Tm64WeightLayout::kBOut),
      reinterpret_cast<const bf*>(p + Tm64WeightLayout::kWGo),
      reinterpret_cast<const float*>(p + Tm64WeightLayout::kBGo),
  };
}

inline Ta64WeightPtrs unpack_ta64(const uint8_t* p) noexcept {
  return Ta64WeightPtrs{
      reinterpret_cast<const float*>(p + Ta64WeightLayout::kLn),
      reinterpret_cast<const float*>(p + Ta64WeightLayout::kLn) + kCt,
      reinterpret_cast<const bf*>(p + Ta64WeightLayout::kWQkvg),
      reinterpret_cast<const bf*>(p + Ta64WeightLayout::kWB),
      reinterpret_cast<const float*>(p + Ta64WeightLayout::kBG),
      reinterpret_cast<const bf*>(p + Ta64WeightLayout::kWO),
      reinterpret_cast<const float*>(p + Ta64WeightLayout::kBO),
  };
}

inline Pt64WeightPtrs unpack_pt64(const uint8_t* p) noexcept {
  return Pt64WeightPtrs{
      reinterpret_cast<const float*>(p + Pt64WeightLayout::kLn),
      reinterpret_cast<const float*>(p + Pt64WeightLayout::kLn) + kCt,
      reinterpret_cast<const bf*>(p + Pt64WeightLayout::kW1),
      reinterpret_cast<const float*>(p + Pt64WeightLayout::kB1),
      reinterpret_cast<const bf*>(p + Pt64WeightLayout::kW2),
      reinterpret_cast<const float*>(p + Pt64WeightLayout::kB2),
  };
}

// ---------------------------------------------------------------------------
// PTX helpers (sm_80 / sm_86 / sm_89 / sm_90a / sm_120a)
// ---------------------------------------------------------------------------
#define T64_DI __device__ __forceinline__

T64_DI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

T64_DI uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

T64_DI float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
T64_DI float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

T64_DI float round_bf16(float x) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;\n" : "=r"(r) : "f"(x));
  return __uint_as_float(r << 16);
}

T64_DI float fast_sigf(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

T64_DI float exp2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

T64_DI void cp_async_16b_z(uint32_t dst_smem, const void* src_gmem, bool pred) {
  const uint32_t nbytes = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst_smem), "l"(src_gmem), "r"(nbytes) : "memory");
}

T64_DI void cp_async_16b(uint32_t dst_smem, const void* src_gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(dst_smem), "l"(src_gmem) : "memory");
}

T64_DI void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
T64_DI void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

T64_DI void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

T64_DI void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

T64_DI void mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

T64_DI void red_add_f32(float* addr, float val) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n"
               :: "l"(addr), "f"(val) : "memory");
}

T64_DI void red_add_f32x2(float* addr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (v0 != 0.f || v1 != 0.f) {
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
                 :: "l"(addr), "f"(v0), "f"(v1) : "memory");
  }
#else
  if (v0 != 0.f) red_add_f32(addr, v0);
  if (v1 != 0.f) red_add_f32(addr + 1, v1);
#endif
}

template <int ROW_CHUNKS>
T64_DI int swz_c(int row, int col_chunk) {
  constexpr int kMask = (ROW_CHUNKS >= 8) ? 7 : (ROW_CHUNKS - 1);
  return row * ROW_CHUNKS + (col_chunk ^ (row & kMask));
}

T64_DI float shfl_sum4(float v) {
  const uint32_t m = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
  return v;
}

T64_DI uint32_t shfl_or4(uint32_t v) {
  const uint32_t m = 0xfu << (threadIdx.x & 28u);
  v |= __shfl_xor_sync(m, v, 1);
  v |= __shfl_xor_sync(m, v, 2);
  return v;
}

T64_DI bool phys_live_ij(int i, int j, int L, const uint8_t* __restrict__ seq_mask) {
  if (i < 0 || j < 0 || i >= L || j >= L) return false;
  if (!seq_mask) return true;
  return (seq_mask[i] != 0) && (seq_mask[j] != 0);
}

T64_DI bool phys_live_row(int64_t r, int64_t T, int L, const uint8_t* __restrict__ seq_mask) {
  if (r < 0 || r >= T) return false;
  if (!seq_mask) return true;
  const int i = static_cast<int>(r / L);
  const int j = static_cast<int>(r - static_cast<int64_t>(i) * L);
  return (seq_mask[i] != 0) && (seq_mask[j] != 0);
}

T64_DI bool logic_live_ij(
    int i, int j, int L,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d) {
  if (!phys_live_ij(i, j, L, seq_mask)) return false;
  if (!pair_mask_2d) return true;
  return pair_mask_2d[static_cast<int64_t>(i) * L + j] != 0;
}

T64_DI bool logic_live_row(
    int64_t r, int64_t T, int L,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d) {
  if (!phys_live_row(r, T, L, seq_mask)) return false;
  if (!pair_mask_2d) return true;
  return pair_mask_2d[r] != 0;
}

// Exact JAX BF16 dropout divisor: (keep_bf * x) / kr_bf (0 ULP vs modules.py:168-175).
T64_DI float drop_div_bf16(float x_bf16, uint8_t keep, float kr_bf16) {
  return keep ? round_bf16(x_bf16 / kr_bf16) : 0.0f;
}

// Compute per-warp exact FP32 LayerNorm(64) on sX[BM, 64] (8 uint4 chunks/row) in-place.
// Also optionally writes float2(mean, rstd) to st_out[row].
template <int BM, bool WRITE_ST>
T64_DI void warp_ln64_inplace(
    uint4* sX, int row_lo_loc, int row_hi_loc, int64_t row_lo, int64_t row_hi,
    int64_t T, bool valid_lo, bool valid_hi, int t,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    float eps, float* __restrict__ st_out, float* m_lo_out, float* r_lo_out,
    float* m_hi_out, float* r_hi_out) {
  (void)BM;
  constexpr int kC = 8;
  float sum_lo = 0.0f, sum_hi = 0.0f;
  uint4 vlo_r[2], vhi_r[2];
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    vlo_r[u] = sX[swz_c<kC>(row_lo_loc, c8)];
    vhi_r[u] = sX[swz_c<kC>(row_hi_loc, c8)];
    sum_lo += bf16_lo(vlo_r[u].x) + bf16_hi(vlo_r[u].x) + bf16_lo(vlo_r[u].y) + bf16_hi(vlo_r[u].y)
            + bf16_lo(vlo_r[u].z) + bf16_hi(vlo_r[u].z) + bf16_lo(vlo_r[u].w) + bf16_hi(vlo_r[u].w);
    sum_hi += bf16_lo(vhi_r[u].x) + bf16_hi(vhi_r[u].x) + bf16_lo(vhi_r[u].y) + bf16_hi(vhi_r[u].y)
            + bf16_lo(vhi_r[u].z) + bf16_hi(vhi_r[u].z) + bf16_lo(vhi_r[u].w) + bf16_hi(vhi_r[u].w);
  }
  const float mean_lo = valid_lo ? (shfl_sum4(sum_lo) * kInv64) : 0.0f;
  const float mean_hi = valid_hi ? (shfl_sum4(sum_hi) * kInv64) : 0.0f;

  float var_lo = 0.0f, var_hi = 0.0f;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const uint32_t pl[4] = {vlo_r[u].x, vlo_r[u].y, vlo_r[u].z, vlo_r[u].w};
    const uint32_t ph[4] = {vhi_r[u].x, vhi_r[u].y, vhi_r[u].z, vhi_r[u].w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float dl0 = bf16_lo(pl[p]) - mean_lo, dl1 = bf16_hi(pl[p]) - mean_lo;
      const float dh0 = bf16_lo(ph[p]) - mean_hi, dh1 = bf16_hi(ph[p]) - mean_hi;
      var_lo += dl0 * dl0 + dl1 * dl1;
      var_hi += dh0 * dh0 + dh1 * dh1;
    }
  }
  const float rstd_lo = valid_lo ? rsqrtf(shfl_sum4(var_lo) * kInv64 + eps) : 0.0f;
  const float rstd_hi = valid_hi ? rsqrtf(shfl_sum4(var_hi) * kInv64 + eps) : 0.0f;

  if constexpr (WRITE_ST) {
    if (t == 0 && st_out != nullptr) {
      if (row_lo < T) {
        *reinterpret_cast<float2*>(st_out + row_lo * 2) =
            valid_lo ? make_float2(mean_lo, rstd_lo) : make_float2(0.0f, 0.0f);
      }
      if (row_hi < T) {
        *reinterpret_cast<float2*>(st_out + row_hi * 2) =
            valid_hi ? make_float2(mean_hi, rstd_hi) : make_float2(0.0f, 0.0f);
      }
    }
  }
  if (m_lo_out) *m_lo_out = mean_lo;
  if (r_lo_out) *r_lo_out = rstd_lo;
  if (m_hi_out) *m_hi_out = mean_hi;
  if (r_hi_out) *r_hi_out = rstd_hi;

  const float4* g4 = reinterpret_cast<const float4*>(gamma);
  const float4* b4 = reinterpret_cast<const float4*>(beta);
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
    const float4 b0 = __ldg(b4 + c8 * 2 + 0), b1 = __ldg(b4 + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const float bv[8] = {round_bf16(b0.x), round_bf16(b0.y), round_bf16(b0.z), round_bf16(b0.w),
                         round_bf16(b1.x), round_bf16(b1.y), round_bf16(b1.z), round_bf16(b1.w)};
    const uint32_t pl[4] = {vlo_r[u].x, vlo_r[u].y, vlo_r[u].z, vlo_r[u].w};
    const uint32_t ph[4] = {vhi_r[u].x, vhi_r[u].y, vhi_r[u].z, vhi_r[u].w};
    uint32_t ol[4], oh[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float xl0 = bf16_lo(pl[p]), xl1 = bf16_hi(pl[p]);
      const float xh0 = bf16_lo(ph[p]), xh1 = bf16_hi(ph[p]);
      ol[p] = pack_bf16x2(
          valid_lo ? ((xl0 - mean_lo) * rstd_lo * gv[2 * p] + bv[2 * p]) : 0.0f,
          valid_lo ? ((xl1 - mean_lo) * rstd_lo * gv[2 * p + 1] + bv[2 * p + 1]) : 0.0f);
      oh[p] = pack_bf16x2(
          valid_hi ? ((xh0 - mean_hi) * rstd_hi * gv[2 * p] + bv[2 * p]) : 0.0f,
          valid_hi ? ((xh1 - mean_hi) * rstd_hi * gv[2 * p + 1] + bv[2 * p + 1]) : 0.0f);
    }
    sX[swz_c<kC>(row_lo_loc, c8)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
    sX[swz_c<kC>(row_hi_loc, c8)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
  }
  __syncwarp();
}

// Compute Y[16, N_OUT] = X[16, 64] @ W[64, N_OUT] where X is in sX[BM, 64] and W in sW[64, N_OUT].
template <int N_OUT>
T64_DI void warp_gemm_64k_nt_x(
    float (&acc)[N_OUT / 8][4],
    const uint4* sX, int warp_row0,
    const uint4* sW, int lane) {
  constexpr int kCX = 8;
  constexpr int kCW = N_OUT / 8;
  constexpr int kNT = N_OUT / 8;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  #pragma unroll
  for (int j = 0; j < kNT; ++j) {
    acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
  }
  #pragma unroll 1
  for (int k16 = 0; k16 < 4; ++k16) {
    uint32_t af[4];
    ldmatrix_x4(af, smem_u32(&sX[swz_c<kCX>(warp_row0 + lm_r, k16 * 2 + lm_c8)]));
    #pragma unroll
    for (int np = 0; np < (N_OUT / 16); ++np) {
      uint32_t bp[4];
      ldmatrix_x4_trans(bp, smem_u32(&sW[swz_c<kCW>(k16 * 16 + lm_r, np * 2 + lm_c8)]));
      mma_m16n8k16(acc[np * 2 + 0], af, bp[0], bp[1]);
      mma_m16n8k16(acc[np * 2 + 1], af, bp[2], bp[3]);
    }
  }
}

// Compute Y[16, K_OUT] += dY[16, N_IN] @ W[K_OUT, N_IN]^T where dY in sY[BM, N_IN] and W in sW[K_OUT, N_IN].
template <int N_IN, int K_OUT>
T64_DI void warp_gemm_bwd_wT_acc(
    float (&acc)[K_OUT / 8][4],
    const uint4* sY, int warp_row0,
    const uint4* sW, int lane) {
  constexpr int kCY = N_IN / 8;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;
  #pragma unroll 1
  for (int k16 = 0; k16 < (N_IN / 16); ++k16) {
    uint32_t af[4];
    ldmatrix_x4(af, smem_u32(&sY[swz_c<kCY>(warp_row0 + lm_r, k16 * 2 + lm_c8)]));
    const int wc8 = k16 * 2 + bt_k8;
    #pragma unroll
    for (int np = 0; np < (K_OUT / 16); ++np) {
      uint32_t bp[4];
      ldmatrix_x4(bp, smem_u32(&sW[swz_c<kCY>(np * 16 + bt_n, wc8)]));
      mma_m16n8k16(acc[np * 2 + 0], af, bp[0], bp[1]);
      mma_m16n8k16(acc[np * 2 + 1], af, bp[2], bp[3]);
    }
  }
}

// Exact FP32 centered-variance LayerNorm(64) backward (writes sDY into dZ directly).
// Input: dYn stored as uint32 pairs inside sDY[BM, 64] (bf16), Z_in[T, 64] in HBM/L1,
//        st_in[T] float2(mean, rstd) (or recomputed if st_in == nullptr).
T64_DI void warp_ln64_bwd_store(
    const uint4* sDY, int row_lo_loc, int row_hi_loc,
    int64_t row_lo, int64_t row_hi, int64_t T,
    bool valid_lo, bool valid_hi, int t,
    const bf* __restrict__ z_in, const float* __restrict__ st_in,
    const float* __restrict__ ln_scale, float eps,
    const bf* __restrict__ res_dy, bool add_res, bool add_dz,
    bf* dz_out) {
  constexpr int kC = 8;
  float mean_lo = 0.0f, rstd_lo = 0.0f, mean_hi = 0.0f, rstd_hi = 0.0f;
  uint4 xlo[2], xhi[2];
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    xlo[u] = valid_lo ? __ldg(reinterpret_cast<const uint4*>(z_in + row_lo * kCt) + c8)
                      : make_uint4(0u, 0u, 0u, 0u);
    xhi[u] = valid_hi ? __ldg(reinterpret_cast<const uint4*>(z_in + row_hi * kCt) + c8)
                      : make_uint4(0u, 0u, 0u, 0u);
  }
  if (st_in != nullptr) {
    if (valid_lo) {
      const float2 s = __ldg(reinterpret_cast<const float2*>(st_in + row_lo * 2));
      mean_lo = s.x; rstd_lo = s.y;
    }
    if (valid_hi) {
      const float2 s = __ldg(reinterpret_cast<const float2*>(st_in + row_hi * 2));
      mean_hi = s.x; rstd_hi = s.y;
    }
  } else {
    float sl = 0.0f, sh = 0.0f;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      sl += bf16_lo(xlo[u].x) + bf16_hi(xlo[u].x) + bf16_lo(xlo[u].y) + bf16_hi(xlo[u].y)
          + bf16_lo(xlo[u].z) + bf16_hi(xlo[u].z) + bf16_lo(xlo[u].w) + bf16_hi(xlo[u].w);
      sh += bf16_lo(xhi[u].x) + bf16_hi(xhi[u].x) + bf16_lo(xhi[u].y) + bf16_hi(xhi[u].y)
          + bf16_lo(xhi[u].z) + bf16_hi(xhi[u].z) + bf16_lo(xhi[u].w) + bf16_hi(xhi[u].w);
    }
    mean_lo = valid_lo ? (shfl_sum4(sl) * kInv64) : 0.0f;
    mean_hi = valid_hi ? (shfl_sum4(sh) * kInv64) : 0.0f;
    float vl = 0.0f, vh = 0.0f;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t pl[4] = {xlo[u].x, xlo[u].y, xlo[u].z, xlo[u].w};
      const uint32_t ph[4] = {xhi[u].x, xhi[u].y, xhi[u].z, xhi[u].w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float dl0 = bf16_lo(pl[p]) - mean_lo, dl1 = bf16_hi(pl[p]) - mean_lo;
        const float dh0 = bf16_lo(ph[p]) - mean_hi, dh1 = bf16_hi(ph[p]) - mean_hi;
        vl += dl0 * dl0 + dl1 * dl1;
        vh += dh0 * dh0 + dh1 * dh1;
      }
    }
    rstd_lo = valid_lo ? rsqrtf(shfl_sum4(vl) * kInv64 + eps) : 0.0f;
    rstd_hi = valid_hi ? rsqrtf(shfl_sum4(vh) * kInv64 + eps) : 0.0f;
  }

  const float4* g4 = reinterpret_cast<const float4*>(ln_scale);
  float c1_lo = 0.0f, c2_lo = 0.0f, c1_hi = 0.0f, c2_hi = 0.0f;
  uint4 dlo[2], dhi[2];
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    dlo[u] = sDY[swz_c<kC>(row_lo_loc, c8)];
    dhi[u] = sDY[swz_c<kC>(row_hi_loc, c8)];
    const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const uint32_t pl[4] = {xlo[u].x, xlo[u].y, xlo[u].z, xlo[u].w};
    const uint32_t ph[4] = {xhi[u].x, xhi[u].y, xhi[u].z, xhi[u].w};
    const uint32_t ql[4] = {dlo[u].x, dlo[u].y, dlo[u].z, dlo[u].w};
    const uint32_t qh[4] = {dhi[u].x, dhi[u].y, dhi[u].z, dhi[u].w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float dxn_l0 = bf16_lo(ql[p]) * gv[2 * p];
      const float dxn_l1 = bf16_hi(ql[p]) * gv[2 * p + 1];
      const float xn_l0 = (bf16_lo(pl[p]) - mean_lo) * rstd_lo;
      const float xn_l1 = (bf16_hi(pl[p]) - mean_lo) * rstd_lo;
      c1_lo += dxn_l0 + dxn_l1;
      c2_lo += dxn_l0 * xn_l0 + dxn_l1 * xn_l1;
      const float dxn_h0 = bf16_lo(qh[p]) * gv[2 * p];
      const float dxn_h1 = bf16_hi(qh[p]) * gv[2 * p + 1];
      const float xn_h0 = (bf16_lo(ph[p]) - mean_hi) * rstd_hi;
      const float xn_h1 = (bf16_hi(ph[p]) - mean_hi) * rstd_hi;
      c1_hi += dxn_h0 + dxn_h1;
      c2_hi += dxn_h0 * xn_h0 + dxn_h1 * xn_h1;
    }
  }
  c1_lo = shfl_sum4(c1_lo) * kInv64;
  c2_lo = shfl_sum4(c2_lo) * kInv64;
  c1_hi = shfl_sum4(c1_hi) * kInv64;
  c2_hi = shfl_sum4(c2_hi) * kInv64;

  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const uint32_t pl[4] = {xlo[u].x, xlo[u].y, xlo[u].z, xlo[u].w};
    const uint32_t ph[4] = {xhi[u].x, xhi[u].y, xhi[u].z, xhi[u].w};
    const uint32_t ql[4] = {dlo[u].x, dlo[u].y, dlo[u].z, dlo[u].w};
    const uint32_t qh[4] = {dhi[u].x, dhi[u].y, dhi[u].z, dhi[u].w};
    uint4 rlo = (add_res && valid_lo)
                    ? __ldg(reinterpret_cast<const uint4*>(res_dy + row_lo * kCt) + c8)
                    : make_uint4(0u, 0u, 0u, 0u);
    uint4 rhi = (add_res && valid_hi)
                    ? __ldg(reinterpret_cast<const uint4*>(res_dy + row_hi * kCt) + c8)
                    : make_uint4(0u, 0u, 0u, 0u);
    uint4 zlo = (add_dz && valid_lo)
                    ? *(reinterpret_cast<const uint4*>(dz_out + row_lo * kCt) + c8)
                    : make_uint4(0u, 0u, 0u, 0u);
    uint4 zhi = (add_dz && valid_hi)
                    ? *(reinterpret_cast<const uint4*>(dz_out + row_hi * kCt) + c8)
                    : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t rlp[4] = {rlo.x, rlo.y, rlo.z, rlo.w};
    const uint32_t rhp[4] = {rhi.x, rhi.y, rhi.z, rhi.w};
    const uint32_t zlp[4] = {zlo.x, zlo.y, zlo.z, zlo.w};
    const uint32_t zhp[4] = {zhi.x, zhi.y, zhi.z, zhi.w};
    uint32_t ol[4], oh[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float vl0 = 0.0f, vl1 = 0.0f, vh0 = 0.0f, vh1 = 0.0f;
      if (valid_lo) {
        const float xn0 = (bf16_lo(pl[p]) - mean_lo) * rstd_lo;
        const float xn1 = (bf16_hi(pl[p]) - mean_lo) * rstd_lo;
        vl0 = (bf16_lo(ql[p]) * gv[2 * p] - c1_lo - xn0 * c2_lo) * rstd_lo;
        vl1 = (bf16_hi(ql[p]) * gv[2 * p + 1] - c1_lo - xn1 * c2_lo) * rstd_lo;
        if (add_res) { vl0 += bf16_lo(rlp[p]); vl1 += bf16_hi(rlp[p]); }
        if (add_dz) { vl0 += bf16_lo(zlp[p]); vl1 += bf16_hi(zlp[p]); }
      }
      if (valid_hi) {
        const float xn0 = (bf16_lo(ph[p]) - mean_hi) * rstd_hi;
        const float xn1 = (bf16_hi(ph[p]) - mean_hi) * rstd_hi;
        vh0 = (bf16_lo(qh[p]) * gv[2 * p] - c1_hi - xn0 * c2_hi) * rstd_hi;
        vh1 = (bf16_hi(qh[p]) * gv[2 * p + 1] - c1_hi - xn1 * c2_hi) * rstd_hi;
        if (add_res) { vh0 += bf16_lo(rhp[p]); vh1 += bf16_hi(rhp[p]); }
        if (add_dz) { vh0 += bf16_lo(zhp[p]); vh1 += bf16_hi(zhp[p]); }
      }
      ol[p] = pack_bf16x2(vl0, vl1);
      oh[p] = pack_bf16x2(vh0, vh1);
    }
    if (row_lo < T) {
      *(reinterpret_cast<uint4*>(dz_out + row_lo * kCt) + c8) = make_uint4(ol[0], ol[1], ol[2], ol[3]);
    }
    if (row_hi < T) {
      *(reinterpret_cast<uint4*>(dz_out + row_hi * kCt) + c8) = make_uint4(oh[0], oh[1], oh[2], oh[3]);
    }
  }
}

// ===========================================================================
// 1. TriMul C=64 K1 Forward: LN -> [P, G] -> mask_2d * P * sigmoid(G) -> planes[2,64,T]
//    SMEM: sX[BM, 64] + sW[64, 64] + sW2[64, 64] = 8+8+8 = 24 KiB (BM=64)
//    Runs in 2 column tiles of 64 (left=0..63, right=64..127), reusing sX!
// ===========================================================================
template <int BM, bool WRITE_ST>
__global__ void __launch_bounds__(BM * 2, 2) tm64_k1_fwd_kernel(
    const bf* __restrict__ z_in,
    bf* __restrict__ planes_out,
    float* __restrict__ st_in_out,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_o,
    const bf* __restrict__ w_proj,
    const float* __restrict__ b_proj,
    const bf* __restrict__ w_gate,
    const float* __restrict__ b_gate,
    int64_t T,
    int L,
    float eps) {
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sX = smem;                      // BM * 8 uint4 (8 KiB @ BM=64)
  uint4* sWp = sX + BM * kC;             // 64 * 8 uint4 (8 KiB)
  uint4* sWg = sWp + kCt * kC;           // 64 * 8 uint4 (8 KiB)

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int rlo_l = wid * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const bool vlo = phys_live_row(rlo, T, L, seq_mask);
  const bool vhi = phys_live_row(rhi, T, L, seq_mask);
  const bool mlo = vlo && (!pair_mask_2d || pair_mask_2d[rlo] != 0);
  const bool mhi = vhi && (!pair_mask_2d || pair_mask_2d[rhi] != 0);

  #pragma unroll
  for (int idx = tid; idx < BM * kC; idx += kThreads) {
    const int r = idx / kC, c8 = idx & (kC - 1);
    const int64_t rg = row_base + r;
    const bool ok = phys_live_row(rg, T, L, seq_mask);
    cp_async_16b_z(smem_u32(&sX[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(z_in + (ok ? rg : 0) * kCt) + c8, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  warp_ln64_inplace<BM, WRITE_ST>(
      sX, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
      ln_s, ln_o, eps, st_in_out, nullptr, nullptr, nullptr, nullptr);

  const uint4* wp4 = reinterpret_cast<const uint4*>(w_proj);
  const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate);
  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const int c0 = half * kCt;
    const int n8_off = half * kC;
    #pragma unroll
    for (int idx = tid; idx < kCt * kC; idx += kThreads) {
      const int k = idx / kC, n8 = idx & (kC - 1);
      cp_async_16b(smem_u32(&sWp[swz_c<kC>(k, n8)]), wp4 + k * 16 + n8_off + n8);
      cp_async_16b(smem_u32(&sWg[swz_c<kC>(k, n8)]), wg4 + k * 16 + n8_off + n8);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float acc_p[8][4], acc_g[8][4];
    warp_gemm_64k_nt_x<64>(acc_p, sX, wid * 16, sWp, lane);
    warp_gemm_64k_nt_x<64>(acc_g, sX, wid * 16, sWg, lane);

    bf* plane_base = planes_out + static_cast<int64_t>(half) * kCt * T;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = c0 + j * 8 + 2 * t;
      const float bp0 = round_bf16(__ldg(b_proj + col));
      const float bp1 = round_bf16(__ldg(b_proj + col + 1));
      const float bg0 = round_bf16(__ldg(b_gate + col));
      const float bg1 = round_bf16(__ldg(b_gate + col + 1));
      const float p0 = round_bf16(round_bf16(acc_p[j][0]) + bp0);
      const float p1 = round_bf16(round_bf16(acc_p[j][1]) + bp1);
      const float p2 = round_bf16(round_bf16(acc_p[j][2]) + bp0);
      const float p3 = round_bf16(round_bf16(acc_p[j][3]) + bp1);
      const float g0 = round_bf16(round_bf16(acc_g[j][0]) + bg0);
      const float g1 = round_bf16(round_bf16(acc_g[j][1]) + bg1);
      const float g2 = round_bf16(round_bf16(acc_g[j][2]) + bg0);
      const float g3 = round_bf16(round_bf16(acc_g[j][3]) + bg1);
      const int ch0 = j * 8 + 2 * t;
      if (rlo < T) {
        plane_base[static_cast<int64_t>(ch0) * T + rlo] =
            __float2bfloat16_rn(mlo ? (p0 * round_bf16(fast_sigf(g0))) : 0.0f);
        plane_base[static_cast<int64_t>(ch0 + 1) * T + rlo] =
            __float2bfloat16_rn(mlo ? (p1 * round_bf16(fast_sigf(g1))) : 0.0f);
      }
      if (rhi < T) {
        plane_base[static_cast<int64_t>(ch0) * T + rhi] =
            __float2bfloat16_rn(mhi ? (p2 * round_bf16(fast_sigf(g2))) : 0.0f);
        plane_base[static_cast<int64_t>(ch0 + 1) * T + rhi] =
            __float2bfloat16_rn(mhi ? (p3 * round_bf16(fast_sigf(g3))) : 0.0f);
      }
    }
    if (half == 0) __syncthreads();
  }
}

// ===========================================================================
// 2. TriMul C=64 K3 Forward:
//    tri[64, T] -> center_norm -> out_proj -> * sigmoid(ln_x @ W_go + b_go)
//    -> optional exact BF16 dropout -> optional residual -> NaN-safe select.
//    SMEM: sTri[BM, 64] + sX[BM, 64] + sWo[64, 64] + sWgo[64, 64] = 32 KiB (BM=64)
// ===========================================================================
template <int BM, bool SAVE_TAPE, bool ADD_RES, bool HAS_DROP>
__global__ void __launch_bounds__(BM * 2, 2) tm64_k3_fwd_kernel(
    const bf* __restrict__ tri_in,
    const bf* __restrict__ z_in,
    bf* __restrict__ z_out,
    bf* __restrict__ ps_out,
    bf* __restrict__ gs_out,
    float* __restrict__ st_out_w,
    const float* __restrict__ st_in_r,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr,
    const float* __restrict__ ln_in_s,
    const float* __restrict__ ln_in_o,
    const float* __restrict__ ln_c_s,
    const float* __restrict__ ln_c_o,
    const bf* __restrict__ w_out,
    const float* __restrict__ b_out,
    const bf* __restrict__ w_go,
    const float* __restrict__ b_go,
    int64_t T,
    int L,
    float eps_in,
    float eps_out) {
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sTri = smem;                   // BM * 8 uint4 (8 KiB)
  uint4* sX = sTri + BM * kC;           // BM * 8 uint4 (8 KiB)
  uint4* sWo = sX + BM * kC;            // 64 * 8 uint4 (8 KiB)
  uint4* sWgo = sWo + kCt * kC;         // 64 * 8 uint4 (8 KiB)

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int rlo_l = wid * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const bool vlo = phys_live_row(rlo, T, L, seq_mask);
  const bool vhi = phys_live_row(rhi, T, L, seq_mask);

  // Transpose tri[64, T] -> sTri[BM, 64] (coalesced along T!).
  #pragma unroll
  for (int idx = tid; idx < BM * kCt; idx += kThreads) {
    const int c = idx / BM;
    const int r = idx & (BM - 1);
    const int64_t rg = row_base + r;
    const bool ok = phys_live_row(rg, T, L, seq_mask);
    bf v = ok ? __ldg(tri_in + static_cast<int64_t>(c) * T + rg) : __float2bfloat16_rn(0.0f);
    reinterpret_cast<bf*>(&sTri[swz_c<kC>(r, c >> 3)])[c & 7] = v;
  }
  #pragma unroll
  for (int idx = tid; idx < BM * kC; idx += kThreads) {
    const int r = idx / kC, c8 = idx & (kC - 1);
    const int64_t rg = row_base + r;
    const bool ok = phys_live_row(rg, T, L, seq_mask);
    cp_async_16b_z(smem_u32(&sX[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(z_in + (ok ? rg : 0) * kCt) + c8, ok);
  }
  const uint4* wo4 = reinterpret_cast<const uint4*>(w_out);
  const uint4* wgo4 = reinterpret_cast<const uint4*>(w_go);
  #pragma unroll
  for (int idx = tid; idx < kCt * kC; idx += kThreads) {
    const int k = idx / kC, n8 = idx & (kC - 1);
    cp_async_16b(smem_u32(&sWo[swz_c<kC>(k, n8)]), wo4 + k * kC + n8);
    cp_async_16b(smem_u32(&sWgo[swz_c<kC>(k, n8)]), wgo4 + k * kC + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  // Center-norm sTri (optionally write st_out).
  warp_ln64_inplace<BM, SAVE_TAPE>(
      sTri, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
      ln_c_s, ln_c_o, eps_out, st_out_w, nullptr, nullptr, nullptr, nullptr);

  // Input-norm sX (reuse st_in_r if provided, else recompute exact FP32 LN64).
  if (st_in_r != nullptr) {
    float2 sl = vlo ? __ldg(reinterpret_cast<const float2*>(st_in_r + rlo * 2)) : make_float2(0.0f, 0.0f);
    float2 sh = vhi ? __ldg(reinterpret_cast<const float2*>(st_in_r + rhi * 2)) : make_float2(0.0f, 0.0f);
    const float4* g4 = reinterpret_cast<const float4*>(ln_in_s);
    const float4* b4 = reinterpret_cast<const float4*>(ln_in_o);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t;
      const uint4 xl = sX[swz_c<kC>(rlo_l, c8)], xh = sX[swz_c<kC>(rhi_l, c8)];
      const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
      const float4 b0 = __ldg(b4 + c8 * 2 + 0), b1 = __ldg(b4 + c8 * 2 + 1);
      const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                           round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
      const float bv[8] = {round_bf16(b0.x), round_bf16(b0.y), round_bf16(b0.z), round_bf16(b0.w),
                           round_bf16(b1.x), round_bf16(b1.y), round_bf16(b1.z), round_bf16(b1.w)};
      const uint32_t pl[4] = {xl.x, xl.y, xl.z, xl.w};
      const uint32_t ph[4] = {xh.x, xh.y, xh.z, xh.w};
      uint32_t ol[4], oh[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        ol[p] = pack_bf16x2(
            vlo ? ((bf16_lo(pl[p]) - sl.x) * sl.y * gv[2 * p] + bv[2 * p]) : 0.0f,
            vlo ? ((bf16_hi(pl[p]) - sl.x) * sl.y * gv[2 * p + 1] + bv[2 * p + 1]) : 0.0f);
        oh[p] = pack_bf16x2(
            vhi ? ((bf16_lo(ph[p]) - sh.x) * sh.y * gv[2 * p] + bv[2 * p]) : 0.0f,
            vhi ? ((bf16_hi(ph[p]) - sh.x) * sh.y * gv[2 * p + 1] + bv[2 * p + 1]) : 0.0f);
      }
      sX[swz_c<kC>(rlo_l, c8)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
      sX[swz_c<kC>(rhi_l, c8)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
    }
    __syncwarp();
  } else {
    warp_ln64_inplace<BM, false>(
        sX, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
        ln_in_s, ln_in_o, eps_in, nullptr, nullptr, nullptr, nullptr, nullptr);
  }

  float acc_o[8][4], acc_g[8][4];
  warp_gemm_64k_nt_x<64>(acc_o, sTri, wid * 16, sWo, lane);
  warp_gemm_64k_nt_x<64>(acc_g, sX, wid * 16, sWgo, lane);

  const float kr_bf = HAS_DROP ? round_bf16(__ldg(kr_ptr)) : 1.0f;
  const int j_lo = HAS_DROP ? static_cast<int>(rlo % L) : 0;
  const int j_hi = HAS_DROP ? static_cast<int>(rhi % L) : 0;
  #pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int col = n * 8 + 2 * t;
    const float bo0 = round_bf16(__ldg(b_out + col)), bo1 = round_bf16(__ldg(b_out + col + 1));
    const float bg0 = round_bf16(__ldg(b_go + col)), bg1 = round_bf16(__ldg(b_go + col + 1));
    float p0 = round_bf16(round_bf16(acc_o[n][0]) + bo0);
    float p1 = round_bf16(round_bf16(acc_o[n][1]) + bo1);
    float p2 = round_bf16(round_bf16(acc_o[n][2]) + bo0);
    float p3 = round_bf16(round_bf16(acc_o[n][3]) + bo1);
    float g0 = round_bf16(fast_sigf(round_bf16(round_bf16(acc_g[n][0]) + bg0)));
    float g1 = round_bf16(fast_sigf(round_bf16(round_bf16(acc_g[n][1]) + bg1)));
    float g2 = round_bf16(fast_sigf(round_bf16(round_bf16(acc_g[n][2]) + bg0)));
    float g3 = round_bf16(fast_sigf(round_bf16(round_bf16(acc_g[n][3]) + bg1)));
    if constexpr (SAVE_TAPE) {
      if (ps_out && rlo < T) {
        *reinterpret_cast<uint32_t*>(ps_out + rlo * kCt + col) = vlo ? pack_bf16x2(p0, p1) : 0u;
      }
      if (ps_out && rhi < T) {
        *reinterpret_cast<uint32_t*>(ps_out + rhi * kCt + col) = vhi ? pack_bf16x2(p2, p3) : 0u;
      }
      if (gs_out && rlo < T) {
        *reinterpret_cast<uint32_t*>(gs_out + rlo * kCt + col) = vlo ? pack_bf16x2(g0, g1) : 0u;
      }
      if (gs_out && rhi < T) {
        *reinterpret_cast<uint32_t*>(gs_out + rhi * kCt + col) = vhi ? pack_bf16x2(g2, g3) : 0u;
      }
    }
    float d0 = round_bf16(p0 * g0), d1 = round_bf16(p1 * g1);
    float d2 = round_bf16(p2 * g2), d3 = round_bf16(p3 * g3);
    if constexpr (HAS_DROP) {
      const uint8_t kl0 = vlo ? __ldg(keep_u8 + j_lo * kCt + col) : 0u;
      const uint8_t kl1 = vlo ? __ldg(keep_u8 + j_lo * kCt + col + 1) : 0u;
      const uint8_t kh0 = vhi ? __ldg(keep_u8 + j_hi * kCt + col) : 0u;
      const uint8_t kh1 = vhi ? __ldg(keep_u8 + j_hi * kCt + col + 1) : 0u;
      d0 = drop_div_bf16(d0, kl0, kr_bf);
      d1 = drop_div_bf16(d1, kl1, kr_bf);
      d2 = drop_div_bf16(d2, kh0, kr_bf);
      d3 = drop_div_bf16(d3, kh1, kr_bf);
    }
    if constexpr (ADD_RES) {
      if (vlo) {
        const uint32_t r = *reinterpret_cast<const uint32_t*>(z_in + rlo * kCt + col);
        d0 += bf16_lo(r); d1 += bf16_hi(r);
      }
      if (vhi) {
        const uint32_t r = *reinterpret_cast<const uint32_t*>(z_in + rhi * kCt + col);
        d2 += bf16_lo(r); d3 += bf16_hi(r);
      }
    }
    if (rlo < T) *reinterpret_cast<uint32_t*>(z_out + rlo * kCt + col) = vlo ? pack_bf16x2(d0, d1) : 0u;
    if (rhi < T) *reinterpret_cast<uint32_t*>(z_out + rhi * kCt + col) = vhi ? pack_bf16x2(d2, d3) : 0u;
  }
}

// ===========================================================================
// 3. TriMul C=64 Backward A:
//    [dY, ps, gs, tri, st_out] -> d_tri[64, T] + d_lnx_g[T, 64]
//    SMEM: sDP[BM, 64] + sDG[BM, 64] + sWo[64, 64] + sWgo[64, 64] = 32 KiB (BM=64)
// ===========================================================================
template <int BM, bool HAS_DROP>
__global__ void __launch_bounds__(BM * 2, 2) tm64_bwd_a_kernel(
    const bf* __restrict__ dy_in,
    const bf* __restrict__ ps_in,
    const bf* __restrict__ gs_in,
    const bf* __restrict__ tri_in,
    const float* __restrict__ st_out_r,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr,
    const float* __restrict__ ln_c_s,
    const bf* __restrict__ w_out,
    const bf* __restrict__ w_go,
    bf* __restrict__ d_tri_out,
    bf* __restrict__ d_lnx_g_out,
    int64_t T,
    int L,
    float eps_out) {
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sDP = smem;                    // BM * 8 uint4 (8 KiB)
  uint4* sDG = sDP + BM * kC;           // BM * 8 uint4 (8 KiB)
  uint4* sWo = sDG + BM * kC;           // 64 * 8 uint4 (8 KiB)
  uint4* sWgo = sWo + kCt * kC;         // 64 * 8 uint4 (8 KiB)

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int rlo_l = wid * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const bool vlo = phys_live_row(rlo, T, L, seq_mask);
  const bool vhi = phys_live_row(rhi, T, L, seq_mask);

  const uint4* wo4 = reinterpret_cast<const uint4*>(w_out);
  const uint4* wgo4 = reinterpret_cast<const uint4*>(w_go);
  #pragma unroll
  for (int idx = tid; idx < kCt * kC; idx += kThreads) {
    const int k = idx / kC, n8 = idx & (kC - 1);
    cp_async_16b(smem_u32(&sWo[swz_c<kC>(k, n8)]), wo4 + k * kC + n8);
    cp_async_16b(smem_u32(&sWgo[swz_c<kC>(k, n8)]), wgo4 + k * kC + n8);
  }
  cp_async_commit();

  const float kr_bf = HAS_DROP ? round_bf16(__ldg(kr_ptr)) : 1.0f;
  const int j_lo = HAS_DROP ? static_cast<int>(rlo % L) : 0;
  const int j_hi = HAS_DROP ? static_cast<int>(rhi % L) : 0;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const uint4 dy_l = vlo ? __ldg(reinterpret_cast<const uint4*>(dy_in + rlo * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 dy_h = vhi ? __ldg(reinterpret_cast<const uint4*>(dy_in + rhi * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 ps_l = vlo ? __ldg(reinterpret_cast<const uint4*>(ps_in + rlo * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 ps_h = vhi ? __ldg(reinterpret_cast<const uint4*>(ps_in + rhi * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 gs_l = vlo ? __ldg(reinterpret_cast<const uint4*>(gs_in + rlo * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 gs_h = vhi ? __ldg(reinterpret_cast<const uint4*>(gs_in + rhi * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t dyl[4] = {dy_l.x, dy_l.y, dy_l.z, dy_l.w};
    const uint32_t dyh[4] = {dy_h.x, dy_h.y, dy_h.z, dy_h.w};
    const uint32_t psl[4] = {ps_l.x, ps_l.y, ps_l.z, ps_l.w};
    const uint32_t psh[4] = {ps_h.x, ps_h.y, ps_h.z, ps_h.w};
    const uint32_t gsl[4] = {gs_l.x, gs_l.y, gs_l.z, gs_l.w};
    const uint32_t gsh[4] = {gs_h.x, gs_h.y, gs_h.z, gs_h.w};
    uint32_t opl[4], oph[4], ogl[4], ogh[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int ch0 = c8 * 8 + 2 * p;
      float rl0 = bf16_lo(dyl[p]), rl1 = bf16_hi(dyl[p]);
      float rh0 = bf16_lo(dyh[p]), rh1 = bf16_hi(dyh[p]);
      if constexpr (HAS_DROP) {
        rl0 = vlo ? drop_div_bf16(rl0, __ldg(keep_u8 + j_lo * kCt + ch0), kr_bf) : 0.0f;
        rl1 = vlo ? drop_div_bf16(rl1, __ldg(keep_u8 + j_lo * kCt + ch0 + 1), kr_bf) : 0.0f;
        rh0 = vhi ? drop_div_bf16(rh0, __ldg(keep_u8 + j_hi * kCt + ch0), kr_bf) : 0.0f;
        rh1 = vhi ? drop_div_bf16(rh1, __ldg(keep_u8 + j_hi * kCt + ch0 + 1), kr_bf) : 0.0f;
      }
      const float sl0 = bf16_lo(gsl[p]), sl1 = bf16_hi(gsl[p]);
      const float sh0 = bf16_lo(gsh[p]), sh1 = bf16_hi(gsh[p]);
      opl[p] = pack_bf16x2(rl0 * sl0, rl1 * sl1);
      oph[p] = pack_bf16x2(rh0 * sh0, rh1 * sh1);
      ogl[p] = pack_bf16x2(
          rl0 * bf16_lo(psl[p]) * sl0 * (1.0f - sl0),
          rl1 * bf16_hi(psl[p]) * sl1 * (1.0f - sl1));
      ogh[p] = pack_bf16x2(
          rh0 * bf16_lo(psh[p]) * sh0 * (1.0f - sh0),
          rh1 * bf16_hi(psh[p]) * sh1 * (1.0f - sh1));
    }
    sDP[swz_c<kC>(rlo_l, c8)] = make_uint4(opl[0], opl[1], opl[2], opl[3]);
    sDP[swz_c<kC>(rhi_l, c8)] = make_uint4(oph[0], oph[1], oph[2], oph[3]);
    sDG[swz_c<kC>(rlo_l, c8)] = make_uint4(ogl[0], ogl[1], ogl[2], ogl[3]);
    sDG[swz_c<kC>(rhi_l, c8)] = make_uint4(ogh[0], ogh[1], ogh[2], ogh[3]);
  }
  cp_async_wait<0>();
  __syncthreads();

  float acc_cn[8][4], acc_gx[8][4];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    acc_cn[j][0] = acc_cn[j][1] = acc_cn[j][2] = acc_cn[j][3] = 0.0f;
    acc_gx[j][0] = acc_gx[j][1] = acc_gx[j][2] = acc_gx[j][3] = 0.0f;
  }
  warp_gemm_bwd_wT_acc<64, 64>(acc_cn, sDP, wid * 16, sWo, lane);
  warp_gemm_bwd_wT_acc<64, 64>(acc_gx, sDG, wid * 16, sWgo, lane);

  // Store d_lnx_g[T, 64] directly.
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = j * 8 + 2 * t;
    if (rlo < T) *reinterpret_cast<uint32_t*>(d_lnx_g_out + rlo * kCt + col) = vlo ? pack_bf16x2(acc_gx[j][0], acc_gx[j][1]) : 0u;
    if (rhi < T) *reinterpret_cast<uint32_t*>(d_lnx_g_out + rhi * kCt + col) = vhi ? pack_bf16x2(acc_gx[j][2], acc_gx[j][3]) : 0u;
  }

  // Stage d_cn into sDP and tri[64, T] into sDG for center_norm backward -> d_tri[64, T]!
  __syncthreads();
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    *(reinterpret_cast<uint32_t*>(&sDP[swz_c<kC>(rlo_l, j)]) + t) = pack_bf16x2(acc_cn[j][0], acc_cn[j][1]);
    *(reinterpret_cast<uint32_t*>(&sDP[swz_c<kC>(rhi_l, j)]) + t) = pack_bf16x2(acc_cn[j][2], acc_cn[j][3]);
  }
  #pragma unroll
  for (int idx = tid; idx < BM * kCt; idx += kThreads) {
    const int c = idx / BM, r = idx & (BM - 1);
    const int64_t rg = row_base + r;
    const bool ok = phys_live_row(rg, T, L, seq_mask);
    bf v = ok ? __ldg(tri_in + static_cast<int64_t>(c) * T + rg) : __float2bfloat16_rn(0.0f);
    reinterpret_cast<bf*>(&sDG[swz_c<kC>(r, c >> 3)])[c & 7] = v;
  }
  __syncthreads();

  float2 sl = vlo ? __ldg(reinterpret_cast<const float2*>(st_out_r + rlo * 2)) : make_float2(0.0f, 0.0f);
  float2 sh = vhi ? __ldg(reinterpret_cast<const float2*>(st_out_r + rhi * 2)) : make_float2(0.0f, 0.0f);
  (void)eps_out;
  const float4* g4 = reinterpret_cast<const float4*>(ln_c_s);
  float c1l = 0.0f, c2l = 0.0f, c1h = 0.0f, c2h = 0.0f;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const uint4 dl = sDP[swz_c<kC>(rlo_l, c8)], dh = sDP[swz_c<kC>(rhi_l, c8)];
    const uint4 xl = sDG[swz_c<kC>(rlo_l, c8)], xh = sDG[swz_c<kC>(rhi_l, c8)];
    const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const uint32_t ql[4] = {dl.x, dl.y, dl.z, dl.w}, qh[4] = {dh.x, dh.y, dh.z, dh.w};
    const uint32_t pl[4] = {xl.x, xl.y, xl.z, xl.w}, ph[4] = {xh.x, xh.y, xh.z, xh.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float dl0 = bf16_lo(ql[p]) * gv[2 * p], dl1 = bf16_hi(ql[p]) * gv[2 * p + 1];
      const float dh0 = bf16_lo(qh[p]) * gv[2 * p], dh1 = bf16_hi(qh[p]) * gv[2 * p + 1];
      c1l += dl0 + dl1;
      c2l += dl0 * (bf16_lo(pl[p]) - sl.x) * sl.y + dl1 * (bf16_hi(pl[p]) - sl.x) * sl.y;
      c1h += dh0 + dh1;
      c2h += dh0 * (bf16_lo(ph[p]) - sh.x) * sh.y + dh1 * (bf16_hi(ph[p]) - sh.x) * sh.y;
    }
  }
  c1l = shfl_sum4(c1l) * kInv64; c2l = shfl_sum4(c2l) * kInv64;
  c1h = shfl_sum4(c1h) * kInv64; c2h = shfl_sum4(c2h) * kInv64;

  // Write d_tri[64, T] plane-major via SMEM transpose -> coalesced stores!
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const uint4 dl = sDP[swz_c<kC>(rlo_l, c8)], dh = sDP[swz_c<kC>(rhi_l, c8)];
    const uint4 xl = sDG[swz_c<kC>(rlo_l, c8)], xh = sDG[swz_c<kC>(rhi_l, c8)];
    const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const uint32_t ql[4] = {dl.x, dl.y, dl.z, dl.w}, qh[4] = {dh.x, dh.y, dh.z, dh.w};
    const uint32_t pl[4] = {xl.x, xl.y, xl.z, xl.w}, ph[4] = {xh.x, xh.y, xh.z, xh.w};
    uint32_t ol[4], oh[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float xnl0 = (bf16_lo(pl[p]) - sl.x) * sl.y, xnl1 = (bf16_hi(pl[p]) - sl.x) * sl.y;
      const float xnh0 = (bf16_lo(ph[p]) - sh.x) * sh.y, xnh1 = (bf16_hi(ph[p]) - sh.x) * sh.y;
      ol[p] = pack_bf16x2(
          vlo ? (bf16_lo(ql[p]) * gv[2 * p] - c1l - xnl0 * c2l) * sl.y : 0.0f,
          vlo ? (bf16_hi(ql[p]) * gv[2 * p + 1] - c1l - xnl1 * c2l) * sl.y : 0.0f);
      oh[p] = pack_bf16x2(
          vhi ? (bf16_lo(qh[p]) * gv[2 * p] - c1h - xnh0 * c2h) * sh.y : 0.0f,
          vhi ? (bf16_hi(qh[p]) * gv[2 * p + 1] - c1h - xnh1 * c2h) * sh.y : 0.0f);
    }
    sDP[swz_c<kC>(rlo_l, c8)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
    sDP[swz_c<kC>(rhi_l, c8)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
  }
  __syncthreads();
  #pragma unroll
  for (int idx = tid; idx < BM * kCt; idx += kThreads) {
    const int c = idx / BM, r = idx & (BM - 1);
    const int64_t rg = row_base + r;
    if (rg < T) {
      d_tri_out[static_cast<int64_t>(c) * T + rg] =
          reinterpret_cast<const bf*>(&sDP[swz_c<kC>(r, c >> 3)])[c & 7];
    }
  }
}

// ===========================================================================
// 4. TriMul C=64 Backward B (ZERO saved p_raw/g_raw — recomputes in SRAM!):
//    [d_planes[2,64,T], d_lnx_g, z_in, st_in, dy] -> dz_in[T, 64]
//    SMEM: sA[BM,64] + sB[BM,64] + sDP[BM,64] + sW1[64,64] + sW2[64,64] = 40 KiB
// ===========================================================================
template <int BM, bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(BM * 2, 2) tm64_bwd_b_kernel(
    const bf* __restrict__ d_planes_in,
    const bf* __restrict__ d_lnx_g_in,
    const bf* __restrict__ z_in,
    const float* __restrict__ st_in_r,
    const bf* __restrict__ dy_in,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const float* __restrict__ ln_in_s,
    const float* __restrict__ ln_in_o,
    const bf* __restrict__ w_proj,
    const float* __restrict__ b_proj,
    const bf* __restrict__ w_gate,
    const float* __restrict__ b_gate,
    bf* dz_in_out,
    int64_t T,
    int L,
    float eps_in) {
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sA = smem;                   // BM * 8 uint4 (8 KiB) - ln_x (computed once!)
  uint4* sB = sA + BM * kC;           // BM * 8 uint4 (8 KiB) - d_planes then dG
  uint4* sDP = sB + BM * kC;          // BM * 8 uint4 (8 KiB) - P_bf then dP
  uint4* sW1 = sDP + BM * kC;         // 64 * 8 uint4 (8 KiB)
  uint4* sW2 = sW1 + kCt * kC;        // 64 * 8 uint4 (8 KiB)

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int rlo_l = wid * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const bool vlo = phys_live_row(rlo, T, L, seq_mask);
  const bool vhi = phys_live_row(rhi, T, L, seq_mask);
  const bool mlo = vlo && (!pair_mask_2d || pair_mask_2d[rlo] != 0);
  const bool mhi = vhi && (!pair_mask_2d || pair_mask_2d[rhi] != 0);

  // Load z_in -> sA once and normalize with st_in_r (reused for both halves!).
  #pragma unroll
  for (int idx = tid; idx < BM * kC; idx += kThreads) {
    const int r = idx / kC, c8 = idx & (kC - 1);
    const int64_t rg = row_base + r;
    const bool ok = phys_live_row(rg, T, L, seq_mask);
    cp_async_16b_z(smem_u32(&sA[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(z_in + (ok ? rg : 0) * kCt) + c8, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  {
    const float2 sl = vlo ? __ldg(reinterpret_cast<const float2*>(st_in_r + rlo * 2)) : make_float2(0.0f, 0.0f);
    const float2 sh = vhi ? __ldg(reinterpret_cast<const float2*>(st_in_r + rhi * 2)) : make_float2(0.0f, 0.0f);
    const float4* g4 = reinterpret_cast<const float4*>(ln_in_s);
    const float4* b4 = reinterpret_cast<const float4*>(ln_in_o);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t;
      const uint4 xl = sA[swz_c<kC>(rlo_l, c8)], xh = sA[swz_c<kC>(rhi_l, c8)];
      const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
      const float4 b0 = __ldg(b4 + c8 * 2 + 0), b1 = __ldg(b4 + c8 * 2 + 1);
      const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                           round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
      const float bv[8] = {round_bf16(b0.x), round_bf16(b0.y), round_bf16(b0.z), round_bf16(b0.w),
                           round_bf16(b1.x), round_bf16(b1.y), round_bf16(b1.z), round_bf16(b1.w)};
      const uint32_t pl[4] = {xl.x, xl.y, xl.z, xl.w};
      const uint32_t ph[4] = {xh.x, xh.y, xh.z, xh.w};
      uint32_t ol[4], oh[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        ol[p] = pack_bf16x2(
            vlo ? ((bf16_lo(pl[p]) - sl.x) * sl.y * gv[2 * p] + bv[2 * p]) : 0.0f,
            vlo ? ((bf16_hi(pl[p]) - sl.x) * sl.y * gv[2 * p + 1] + bv[2 * p + 1]) : 0.0f);
        oh[p] = pack_bf16x2(
            vhi ? ((bf16_lo(ph[p]) - sh.x) * sh.y * gv[2 * p] + bv[2 * p]) : 0.0f,
            vhi ? ((bf16_hi(ph[p]) - sh.x) * sh.y * gv[2 * p + 1] + bv[2 * p + 1]) : 0.0f);
      }
      sA[swz_c<kC>(rlo_l, c8)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
      sA[swz_c<kC>(rhi_l, c8)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
    }
    __syncwarp();
  }

  // Accumulate d_lnx initialized from d_lnx_g[T, 64] (in register accumulator layout!).
  float acc_dxn[8][4];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = j * 8 + 2 * t;
    if (vlo) {
      const uint32_t v = *reinterpret_cast<const uint32_t*>(d_lnx_g_in + rlo * kCt + col);
      acc_dxn[j][0] = bf16_lo(v); acc_dxn[j][1] = bf16_hi(v);
    } else {
      acc_dxn[j][0] = acc_dxn[j][1] = 0.0f;
    }
    if (vhi) {
      const uint32_t v = *reinterpret_cast<const uint32_t*>(d_lnx_g_in + rhi * kCt + col);
      acc_dxn[j][2] = bf16_lo(v); acc_dxn[j][3] = bf16_hi(v);
    } else {
      acc_dxn[j][2] = acc_dxn[j][3] = 0.0f;
    }
  }

  const uint4* wp4 = reinterpret_cast<const uint4*>(w_proj);
  const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate);
  // Two halves: left (0..63), right (64..127). Sequential rp/rg to keep regs low!
  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const int n8_off = half * kC;
    #pragma unroll
    for (int idx = tid; idx < kCt * kC; idx += kThreads) {
      const int k = idx / kC, n8 = idx & (kC - 1);
      cp_async_16b(smem_u32(&sW1[swz_c<kC>(k, n8)]), wp4 + k * 16 + n8_off + n8);
      cp_async_16b(smem_u32(&sW2[swz_c<kC>(k, n8)]), wg4 + k * 16 + n8_off + n8);
    }
    cp_async_commit();
    // Transpose d_planes[half] -> sB[BM, 64] while weights load!
    const bf* dp_base = d_planes_in + static_cast<int64_t>(half) * kCt * T;
    #pragma unroll
    for (int idx = tid; idx < BM * kCt; idx += kThreads) {
      const int c = idx / BM, r = idx & (BM - 1);
      const int64_t rg = row_base + r;
      const bool ok = phys_live_row(rg, T, L, seq_mask);
      bf v = ok ? __ldg(dp_base + static_cast<int64_t>(c) * T + rg) : __float2bfloat16_rn(0.0f);
      reinterpret_cast<bf*>(&sB[swz_c<kC>(r, c >> 3)])[c & 7] = v;
    }
    cp_async_wait<0>();
    __syncthreads();

    const int c0 = half * kCt;
    // Phase 1: Recompute raw P -> pack bf16(P + b_proj) into sDP (rp dies before rg!).
    {
      float rtmp[8][4];
      warp_gemm_64k_nt_x<64>(rtmp, sA, wid * 16, sW1, lane);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = c0 + j * 8 + 2 * t;
        const float bp0 = round_bf16(__ldg(b_proj + col)), bp1 = round_bf16(__ldg(b_proj + col + 1));
        *(reinterpret_cast<uint32_t*>(&sDP[swz_c<kC>(rlo_l, j)]) + t) =
            pack_bf16x2(round_bf16(rtmp[j][0]) + bp0, round_bf16(rtmp[j][1]) + bp1);
        *(reinterpret_cast<uint32_t*>(&sDP[swz_c<kC>(rhi_l, j)]) + t) =
            pack_bf16x2(round_bf16(rtmp[j][2]) + bp0, round_bf16(rtmp[j][3]) + bp1);
      }
    }
    // Phase 2: Recompute raw G -> consume sB (d_planes) and sDP (P_bf) -> write dP -> sDP, dG -> sB.
    {
      float rtmp[8][4];
      warp_gemm_64k_nt_x<64>(rtmp, sA, wid * 16, sW2, lane);
      __syncwarp();
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = c0 + j * 8 + 2 * t;
        const float bg0 = round_bf16(__ldg(b_gate + col)), bg1 = round_bf16(__ldg(b_gate + col + 1));
        const uint32_t dpv_l = *(reinterpret_cast<const uint32_t*>(&sB[swz_c<kC>(rlo_l, j)]) + t);
        const uint32_t dpv_h = *(reinterpret_cast<const uint32_t*>(&sB[swz_c<kC>(rhi_l, j)]) + t);
        const uint32_t pv_l = *(reinterpret_cast<const uint32_t*>(&sDP[swz_c<kC>(rlo_l, j)]) + t);
        const uint32_t pv_h = *(reinterpret_cast<const uint32_t*>(&sDP[swz_c<kC>(rhi_l, j)]) + t);
        const float dl0 = bf16_lo(dpv_l), dl1 = bf16_hi(dpv_l);
        const float dh0 = bf16_lo(dpv_h), dh1 = bf16_hi(dpv_h);
        const float p0 = bf16_lo(pv_l), p1 = bf16_hi(pv_l);
        const float p2 = bf16_lo(pv_h), p3 = bf16_hi(pv_h);
        const float sg0 = round_bf16(fast_sigf(round_bf16(round_bf16(rtmp[j][0]) + bg0)));
        const float sg1 = round_bf16(fast_sigf(round_bf16(round_bf16(rtmp[j][1]) + bg1)));
        const float sg2 = round_bf16(fast_sigf(round_bf16(round_bf16(rtmp[j][2]) + bg0)));
        const float sg3 = round_bf16(fast_sigf(round_bf16(round_bf16(rtmp[j][3]) + bg1)));
        *(reinterpret_cast<uint32_t*>(&sDP[swz_c<kC>(rlo_l, j)]) + t) =
            mlo ? pack_bf16x2(dl0 * sg0, dl1 * sg1) : 0u;
        *(reinterpret_cast<uint32_t*>(&sDP[swz_c<kC>(rhi_l, j)]) + t) =
            mhi ? pack_bf16x2(dh0 * sg2, dh1 * sg3) : 0u;
        *(reinterpret_cast<uint32_t*>(&sB[swz_c<kC>(rlo_l, j)]) + t) =
            mlo ? pack_bf16x2(dl0 * p0 * sg0 * (1.0f - sg0), dl1 * p1 * sg1 * (1.0f - sg1)) : 0u;
        *(reinterpret_cast<uint32_t*>(&sB[swz_c<kC>(rhi_l, j)]) + t) =
            mhi ? pack_bf16x2(dh0 * p2 * sg2 * (1.0f - sg2), dh1 * p3 * sg3 * (1.0f - sg3)) : 0u;
      }
    }
    __syncthreads();

    // sW1 and sW2 ALREADY hold exact W_proj[:, c0:c0+64] and W_gate[:, c0:c0+64]! ZERO reload!
    warp_gemm_bwd_wT_acc<64, 64>(acc_dxn, sDP, wid * 16, sW1, lane);
    warp_gemm_bwd_wT_acc<64, 64>(acc_dxn, sB, wid * 16, sW2, lane);
    __syncthreads();
  }

  // Stage acc_dxn into sA and run exact FP32 LayerNorm(64) backward + residual + ADD_DZ!
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    *(reinterpret_cast<uint32_t*>(&sA[swz_c<kC>(rlo_l, j)]) + t) = pack_bf16x2(acc_dxn[j][0], acc_dxn[j][1]);
    *(reinterpret_cast<uint32_t*>(&sA[swz_c<kC>(rhi_l, j)]) + t) = pack_bf16x2(acc_dxn[j][2], acc_dxn[j][3]);
  }
  __syncthreads();
  warp_ln64_bwd_store(
      sA, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
      z_in, st_in_r, ln_in_s, eps_in, dy_in, ADD_RES, ADD_DZ, dz_in_out);
}

// ===========================================================================
// 5. TriAttn C=64 F1 Forward: LN -> [Q, K, V, G] + B[4, L, L]
//    Operates in (b, q) coords: orig = (ending ? (q, b) : (b, q)).
//    SMEM: sX[BM, 64] + sW[64, 64] = 16 KiB (BM=64) -> 4+ CTAs/SM!
// ===========================================================================
template <int BM, bool ENDING, bool WRITE_ST>
__global__ void __launch_bounds__(BM * 2, 2) ta64_f1_fwd_kernel(
    const bf* __restrict__ z_in,
    bf* __restrict__ qkvg_out,   // [T, 256] (Q, K, V, G each 64 ch)
    bf* __restrict__ b_out,      // [4, L, L]
    float* __restrict__ st_out,  // [T, 2]
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_o,
    const bf* __restrict__ w_qkvg,  // [64, 256]
    const bf* __restrict__ w_b,     // [64, 4]
    int L,
    float eps) {
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sX = smem;               // BM * 8 uint4 (8 KiB)
  uint4* sW = sX + BM * kC;       // 64 * 8 uint4 (8 KiB)

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int rlo_l = wid * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;

  auto to_orig = [&](int64_t r) -> int64_t {
    if (r >= T) return -1;
    const int b = static_cast<int>(r / L);
    const int q = static_cast<int>(r - static_cast<int64_t>(b) * L);
    return ENDING ? (static_cast<int64_t>(q) * L + b) : r;
  };
  const int64_t olo = to_orig(rlo), ohi = to_orig(rhi);
  const bool vlo = (olo >= 0) && phys_live_row(olo, T, L, seq_mask);
  const bool vhi = (ohi >= 0) && phys_live_row(ohi, T, L, seq_mask);

  #pragma unroll
  for (int idx = tid; idx < BM * kC; idx += kThreads) {
    const int r = idx / kC, c8 = idx & (kC - 1);
    const int64_t og = to_orig(row_base + r);
    const bool ok = (og >= 0) && phys_live_row(og, T, L, seq_mask);
    cp_async_16b_z(smem_u32(&sX[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(z_in + (ok ? og : 0) * kCt) + c8, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  warp_ln64_inplace<BM, WRITE_ST>(
      sX, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
      ln_s, ln_o, eps, st_out, nullptr, nullptr, nullptr, nullptr);

  // Project Q, K, V, G in 4 tiles of [64, 64].
  const uint4* wq4 = reinterpret_cast<const uint4*>(w_qkvg);
  #pragma unroll 1
  for (int tile = 0; tile < 4; ++tile) {
    const int n8_off = tile * kC;
    #pragma unroll
    for (int idx = tid; idx < kCt * kC; idx += kThreads) {
      const int k = idx / kC, n8 = idx & (kC - 1);
      cp_async_16b(smem_u32(&sW[swz_c<kC>(k, n8)]), wq4 + k * 32 + n8_off + n8);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    float acc[8][4];
    warp_gemm_64k_nt_x<64>(acc, sX, wid * 16, sW, lane);
    const int col_off = tile * kCt;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = col_off + j * 8 + 2 * t;
      if (rlo < T) *reinterpret_cast<uint32_t*>(qkvg_out + rlo * 256 + col) = vlo ? pack_bf16x2(acc[j][0], acc[j][1]) : 0u;
      if (rhi < T) *reinterpret_cast<uint32_t*>(qkvg_out + rhi * 256 + col) = vhi ? pack_bf16x2(acc[j][2], acc[j][3]) : 0u;
    }
    __syncthreads();
  }

  // Project B[4, L, L] directly in registers from sX (tiny [64, 4] dot product!).
  float bl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float bh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const uint4 xl = sX[swz_c<kC>(rlo_l, c8)], xh = sX[swz_c<kC>(rhi_l, c8)];
    const uint32_t pl[4] = {xl.x, xl.y, xl.z, xl.w};
    const uint32_t ph[4] = {xh.x, xh.y, xh.z, xh.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int k0 = c8 * 8 + 2 * p;
      const float xl0 = bf16_lo(pl[p]), xl1 = bf16_hi(pl[p]);
      const float xh0 = bf16_lo(ph[p]), xh1 = bf16_hi(ph[p]);
      #pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float w0 = __bfloat162float(__ldg(w_b + k0 * 4 + h));
        const float w1 = __bfloat162float(__ldg(w_b + (k0 + 1) * 4 + h));
        bl[h] += xl0 * w0 + xl1 * w1;
        bh[h] += xh0 * w0 + xh1 * w1;
      }
    }
  }
  #pragma unroll
  for (int h = 0; h < 4; ++h) {
    bl[h] = shfl_sum4(bl[h]);
    bh[h] = shfl_sum4(bh[h]);
    if (t == 0) {
      if (rlo < T) b_out[static_cast<int64_t>(h) * T + rlo] = __float2bfloat16_rn(vlo ? bl[h] : 0.0f);
      if (rhi < T) b_out[static_cast<int64_t>(h) * T + rhi] = __float2bfloat16_rn(vhi ? bh[h] : 0.0f);
    }
  }
}

// ===========================================================================
// 6. TriAttn C=64 FlashAttention-2 Forward (H=4, D_h=16, ANY L >= 1!)
//    BQ=64 (4 warps x 16 queries), BK=32, D_h=16.
//    SMEM: sQ[64,16] + sK[32,16] + sV[32,16] + sB[64,32] = 2+1+1+4 = 8 KiB!
//    Grid: (cdiv(L, 64), L, 4).
// ===========================================================================
template <bool ENDING, bool SAVE_LSE, bool ALIGN8>
__global__ void __launch_bounds__(128, 4) ta64_attn_fwd_kernel(
    const bf* __restrict__ qkvg,   // [T, 256]
    const bf* __restrict__ bias,   // [4, L, L]
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ o_out,        // [T, 64]
    float* __restrict__ lse_out,   // [4, T]
    int L) {
  constexpr int kBQ = 64, kBK = 32, kCD = 2, kCB = 4;
  extern __shared__ uint4 smem[];
  uint4* sQ = smem;                  // 64 * 2 uint4 (2 KiB)
  uint4* sK = sQ + kBQ * kCD;        // 32 * 2 uint4 (1 KiB)
  uint4* sV = sK + kBK * kCD;        // 32 * 2 uint4 (1 KiB)
  uint4* sB = sV + kBK * kCD;        // 64 * 4 uint4 (4 KiB)

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int q_base = blockIdx.x * kBQ;
  const int b = blockIdx.y;
  const int h = blockIdx.z;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t b_row = static_cast<int64_t>(b) * L;
  const int qlo = q_base + wid * 16 + g;
  const int qhi = qlo + 8;

  const bool qlo_phys = (qlo < L) && phys_live_ij(ENDING ? qlo : b, ENDING ? b : qlo, L, seq_mask);
  const bool qhi_phys = (qhi < L) && phys_live_ij(ENDING ? qhi : b, ENDING ? b : qhi, L, seq_mask);

  // Load Q[64, 16] into sQ (qkvg stride 256 bf16 = 512 B -> always 16B aligned!).
  #pragma unroll
  for (int idx = tid; idx < kBQ * kCD; idx += 128) {
    const int r = idx >> 1, c8 = idx & 1;
    const int q = q_base + r;
    const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
    const uint4* src = reinterpret_cast<const uint4*>(
        qkvg + (ok ? (b_row + q) : 0) * 256 + h * kDh) + c8;
    cp_async_16b_z(smem_u32(&sQ[swz_c<kCD>(r, c8)]), src, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t qf[4];
  ldmatrix_x4(qf, smem_u32(&sQ[swz_c<kCD>(wid * 16 + (lane & 15), lane >> 4)]));

  float o_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;

  const bf* bh_base = bias + static_cast<int64_t>(h) * T;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;

  __shared__ uint8_t s_kvalid[kBK];
  uint32_t any_valid_loc = 0u;

  for (int k0 = 0; k0 < L; k0 += kBK) {
    // Load K, V (16B aligned always), logical mask_k, and B[64, 32].
    if (tid < kBK) {
      const int k = k0 + tid;
      const uint8_t kv = (k < L && logic_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
      s_kvalid[tid] = kv;
      any_valid_loc |= kv;
    }
    #pragma unroll
    for (int idx = tid; idx < kBK * kCD; idx += 128) {
      const int r = idx >> 1, c8 = idx & 1;
      const int k = k0 + r;
      const bool ok = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
      const int64_t row_off = ok ? ((b_row + k) * 256) : 0;
      cp_async_16b_z(smem_u32(&sK[swz_c<kCD>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + row_off + 64 + h * kDh) + c8, ok);
      cp_async_16b_z(smem_u32(&sV[swz_c<kCD>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + row_off + 128 + h * kDh) + c8, ok);
    }
    if constexpr (ALIGN8) {
      #pragma unroll
      for (int idx = tid; idx < kBQ * kCB; idx += 128) {
        const int r = idx >> 2, c8 = idx & 3;
        const int q = q_base + r, k = k0 + c8 * 8;
        const bool ok = (q < L) && (k < L);
        cp_async_16b_z(smem_u32(&sB[swz_c<kCB>(r, c8)]),
                       ok ? (bh_base + static_cast<int64_t>(q) * L + k) : bh_base, ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
    } else {
      cp_async_commit();
      bf* sb_bf = reinterpret_cast<bf*>(sB);
      for (int idx = tid; idx < kBQ * kBK; idx += 128) {
        const int r = idx / kBK, c = idx & (kBK - 1);
        const int q = q_base + r, k = k0 + c;
        sb_bf[r * kBK + c] = (q < L && k < L) ? __ldg(bh_base + static_cast<int64_t>(q) * L + k)
                                              : __float2bfloat16_rn(0.0f);
      }
      cp_async_wait<0>();
    }
    __syncthreads();

    // S[16, 32] = Q[16, 16] @ K[32, 16]^T * 0.25 + B + mask_bias
    float s[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t bp[4];
      ldmatrix_x4(bp, smem_u32(&sK[swz_c<kCD>(np * 16 + bt_n, bt_k8)]));
      mma_m16n8k16(s[np * 2 + 0], qf, bp[0], bp[1]);
      mma_m16n8k16(s[np * 2 + 1], qf, bp[2], bp[3]);
    }

    float tile_m_lo = -INFINITY, tile_m_hi = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = nt * 8 + 2 * t;
      const int k_a = k0 + c0, k_b = k_a + 1;
      const float mb0 = s_kvalid[c0] ? 0.0f : kMaskBias;
      const float mb1 = s_kvalid[c0 + 1] ? 0.0f : kMaskBias;
      float bv_l0 = 0.0f, bv_l1 = 0.0f, bv_h0 = 0.0f, bv_h1 = 0.0f;
      if constexpr (ALIGN8) {
        const uint32_t bl = *(reinterpret_cast<const uint32_t*>(&sB[swz_c<kCB>(wid * 16 + g, nt)]) + t);
        const uint32_t bh = *(reinterpret_cast<const uint32_t*>(&sB[swz_c<kCB>(wid * 16 + g + 8, nt)]) + t);
        bv_l0 = bf16_lo(bl); bv_l1 = bf16_hi(bl);
        bv_h0 = bf16_lo(bh); bv_h1 = bf16_hi(bh);
      } else {
        const bf* sbb = reinterpret_cast<const bf*>(sB);
        bv_l0 = __bfloat162float(sbb[(wid * 16 + g) * kBK + c0]);
        bv_l1 = __bfloat162float(sbb[(wid * 16 + g) * kBK + c0 + 1]);
        bv_h0 = __bfloat162float(sbb[(wid * 16 + g + 8) * kBK + c0]);
        bv_h1 = __bfloat162float(sbb[(wid * 16 + g + 8) * kBK + c0 + 1]);
      }
      s[nt][0] = (k_a < L) ? fminf(fmaxf(s[nt][0] * kAttnScale16 + bv_l0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
      s[nt][1] = (k_b < L) ? fminf(fmaxf(s[nt][1] * kAttnScale16 + bv_l1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
      s[nt][2] = (k_a < L) ? fminf(fmaxf(s[nt][2] * kAttnScale16 + bv_h0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
      s[nt][3] = (k_b < L) ? fminf(fmaxf(s[nt][3] * kAttnScale16 + bv_h1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
      tile_m_lo = fmaxf(tile_m_lo, fmaxf(s[nt][0], s[nt][1]));
      tile_m_hi = fmaxf(tile_m_hi, fmaxf(s[nt][2], s[nt][3]));
    }
    const uint32_t m4 = 0xfu << (lane & 28u);
    tile_m_lo = fmaxf(tile_m_lo, __shfl_xor_sync(m4, tile_m_lo, 1));
    tile_m_lo = fmaxf(tile_m_lo, __shfl_xor_sync(m4, tile_m_lo, 2));
    tile_m_hi = fmaxf(tile_m_hi, __shfl_xor_sync(m4, tile_m_hi, 1));
    tile_m_hi = fmaxf(tile_m_hi, __shfl_xor_sync(m4, tile_m_hi, 2));

    const float new_m_lo = fmaxf(m_lo, tile_m_lo);
    const float new_m_hi = fmaxf(m_hi, tile_m_hi);
    const float alpha_lo = (m_lo == -INFINITY) ? 0.0f : exp2_approx((m_lo - new_m_lo) * kLog2E);
    const float alpha_hi = (m_hi == -INFINITY) ? 0.0f : exp2_approx((m_hi - new_m_hi) * kLog2E);
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
      o_acc[d][0] *= alpha_lo; o_acc[d][1] *= alpha_lo;
      o_acc[d][2] *= alpha_hi; o_acc[d][3] *= alpha_hi;
    }
    l_lo *= alpha_lo;
    l_hi *= alpha_hi;

    float pl_sum = 0.0f, ph_sum = 0.0f;
    uint32_t pf[2][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float p0 = (s[nt][0] == -INFINITY) ? 0.0f : exp2_approx((s[nt][0] - new_m_lo) * kLog2E);
      const float p1 = (s[nt][1] == -INFINITY) ? 0.0f : exp2_approx((s[nt][1] - new_m_lo) * kLog2E);
      const float p2 = (s[nt][2] == -INFINITY) ? 0.0f : exp2_approx((s[nt][2] - new_m_hi) * kLog2E);
      const float p3 = (s[nt][3] == -INFINITY) ? 0.0f : exp2_approx((s[nt][3] - new_m_hi) * kLog2E);
      pl_sum += p0 + p1; ph_sum += p2 + p3;
      const int kt = nt >> 1;
      if ((nt & 1) == 0) {
        pf[kt][0] = pack_bf16x2(p0, p1);
        pf[kt][1] = pack_bf16x2(p2, p3);
      } else {
        pf[kt][2] = pack_bf16x2(p0, p1);
        pf[kt][3] = pack_bf16x2(p2, p3);
      }
    }
    l_lo += shfl_sum4(pl_sum);
    l_hi += shfl_sum4(ph_sum);
    m_lo = new_m_lo;
    m_hi = new_m_hi;

    // O[16, 16] += P[16, 32] @ V[32, 16]
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      uint32_t bp[4];
      ldmatrix_x4_trans(bp, smem_u32(&sV[swz_c<kCD>(kt * 16 + lm_r, lm_c8)]));
      mma_m16n8k16(o_acc[0], pf[kt], bp[0], bp[1]);
      mma_m16n8k16(o_acc[1], pf[kt], bp[2], bp[3]);
    }
    __syncthreads();
  }

  const bool any_valid_row = (__syncthreads_or(any_valid_loc != 0u) != 0);
  const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  #pragma unroll
  for (int d = 0; d < 2; ++d) {
    const int col = h * kDh + d * 8 + 2 * t;
    if (qlo < L) {
      *reinterpret_cast<uint32_t*>(o_out + (b_row + qlo) * kCt + col) =
          qlo_phys ? pack_bf16x2(o_acc[d][0] * inv_lo, o_acc[d][1] * inv_lo) : 0u;
    }
    if (qhi < L) {
      *reinterpret_cast<uint32_t*>(o_out + (b_row + qhi) * kCt + col) =
          qhi_phys ? pack_bf16x2(o_acc[d][2] * inv_hi, o_acc[d][3] * inv_hi) : 0u;
    }
  }
  if constexpr (SAVE_LSE) {
    if (t == 0) {
      if (qlo < L) lse_out[static_cast<int64_t>(h) * T + b_row + qlo] =
          qlo_phys ? ((!any_valid_row && m_lo <= -kLogitClip) ? kAllMaskedLse : ((l_lo > 0.0f) ? (m_lo + logf(l_lo)) : 0.0f)) : 0.0f;
      if (qhi < L) lse_out[static_cast<int64_t>(h) * T + b_row + qhi] =
          qhi_phys ? ((!any_valid_row && m_hi <= -kLogitClip) ? kAllMaskedLse : ((l_hi > 0.0f) ? (m_hi + logf(l_hi)) : 0.0f)) : 0.0f;
    }
  }
}

// ===========================================================================
// 7. TriAttn C=64 F3 Forward: O * sigmoid(G + b_g) @ W_o + b_o + drop + res
//    Writes back to original (i, j) coords!
//    SMEM: sA[BM, 64] + sWo[64, 64] = 16 KiB (BM=64)
// ===========================================================================
template <int BM, bool ENDING, bool ADD_RES, bool HAS_DROP>
__global__ void __launch_bounds__(BM * 2, 2) ta64_f3_fwd_kernel(
    const bf* __restrict__ o_in,
    const bf* __restrict__ qkvg_in,
    const bf* __restrict__ z_in,
    bf* __restrict__ z_out,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr,
    const float* __restrict__ b_g,
    const bf* __restrict__ w_o,
    const float* __restrict__ b_o,
    int L) {
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sA = smem;
  uint4* sWo = sA + BM * kC;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int rlo_l = wid * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;

  auto to_orig = [&](int64_t r) -> int64_t {
    if (r >= T) return -1;
    const int b = static_cast<int>(r / L);
    const int q = static_cast<int>(r - static_cast<int64_t>(b) * L);
    return ENDING ? (static_cast<int64_t>(q) * L + b) : r;
  };
  const int64_t olo = to_orig(rlo), ohi = to_orig(rhi);
  const bool vlo = (olo >= 0) && phys_live_row(olo, T, L, seq_mask);
  const bool vhi = (ohi >= 0) && phys_live_row(ohi, T, L, seq_mask);

  const uint4* wo4 = reinterpret_cast<const uint4*>(w_o);
  #pragma unroll
  for (int idx = tid; idx < kCt * kC; idx += kThreads) {
    const int k = idx / kC, n8 = idx & (kC - 1);
    cp_async_16b(smem_u32(&sWo[swz_c<kC>(k, n8)]), wo4 + k * kC + n8);
  }
  cp_async_commit();

  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const int ch0 = c8 * 8;
    const uint4 ov_l = vlo ? __ldg(reinterpret_cast<const uint4*>(o_in + rlo * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 ov_h = vhi ? __ldg(reinterpret_cast<const uint4*>(o_in + rhi * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 gv_l = vlo ? __ldg(reinterpret_cast<const uint4*>(qkvg_in + rlo * 256 + 192) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 gv_h = vhi ? __ldg(reinterpret_cast<const uint4*>(qkvg_in + rhi * 256 + 192) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(b_g + ch0));
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(b_g + ch0 + 4));
    const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    const uint32_t op_l[4] = {ov_l.x, ov_l.y, ov_l.z, ov_l.w};
    const uint32_t op_h[4] = {ov_h.x, ov_h.y, ov_h.z, ov_h.w};
    const uint32_t gp_l[4] = {gv_l.x, gv_l.y, gv_l.z, gv_l.w};
    const uint32_t gp_h[4] = {gv_h.x, gv_h.y, gv_h.z, gv_h.w};
    uint32_t ql[4], qh[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float bg0 = round_bf16(bv[2 * p]), bg1 = round_bf16(bv[2 * p + 1]);
      ql[p] = pack_bf16x2(
          vlo ? (bf16_lo(op_l[p]) * round_bf16(fast_sigf(round_bf16(bf16_lo(gp_l[p]) + bg0)))) : 0.0f,
          vlo ? (bf16_hi(op_l[p]) * round_bf16(fast_sigf(round_bf16(bf16_hi(gp_l[p]) + bg1)))) : 0.0f);
      qh[p] = pack_bf16x2(
          vhi ? (bf16_lo(op_h[p]) * round_bf16(fast_sigf(round_bf16(bf16_lo(gp_h[p]) + bg0)))) : 0.0f,
          vhi ? (bf16_hi(op_h[p]) * round_bf16(fast_sigf(round_bf16(bf16_hi(gp_h[p]) + bg1)))) : 0.0f);
    }
    sA[swz_c<kC>(rlo_l, c8)] = make_uint4(ql[0], ql[1], ql[2], ql[3]);
    sA[swz_c<kC>(rhi_l, c8)] = make_uint4(qh[0], qh[1], qh[2], qh[3]);
  }
  cp_async_wait<0>();
  __syncthreads();

  float acc[8][4];
  warp_gemm_64k_nt_x<64>(acc, sA, wid * 16, sWo, lane);

  const float kr_bf = HAS_DROP ? round_bf16(__ldg(kr_ptr)) : 1.0f;
  // In transposed kernel coords (b, q), keep_u8 is ALWAYS indexed by q!
  // (per_row starting: col j = q; per_col ending: row i = q!)
  const int q_lo = HAS_DROP ? static_cast<int>(rlo % L) : 0;
  const int q_hi = HAS_DROP ? static_cast<int>(rhi % L) : 0;
  #pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int col = n * 8 + 2 * t;
    const float bo0 = round_bf16(__ldg(b_o + col)), bo1 = round_bf16(__ldg(b_o + col + 1));
    float y0 = round_bf16(round_bf16(acc[n][0]) + bo0);
    float y1 = round_bf16(round_bf16(acc[n][1]) + bo1);
    float y2 = round_bf16(round_bf16(acc[n][2]) + bo0);
    float y3 = round_bf16(round_bf16(acc[n][3]) + bo1);
    if constexpr (HAS_DROP) {
      y0 = vlo ? drop_div_bf16(y0, __ldg(keep_u8 + q_lo * kCt + col), kr_bf) : 0.0f;
      y1 = vlo ? drop_div_bf16(y1, __ldg(keep_u8 + q_lo * kCt + col + 1), kr_bf) : 0.0f;
      y2 = vhi ? drop_div_bf16(y2, __ldg(keep_u8 + q_hi * kCt + col), kr_bf) : 0.0f;
      y3 = vhi ? drop_div_bf16(y3, __ldg(keep_u8 + q_hi * kCt + col + 1), kr_bf) : 0.0f;
    }
    if constexpr (ADD_RES) {
      if (vlo) {
        const uint32_t r = *reinterpret_cast<const uint32_t*>(z_in + olo * kCt + col);
        y0 += bf16_lo(r); y1 += bf16_hi(r);
      }
      if (vhi) {
        const uint32_t r = *reinterpret_cast<const uint32_t*>(z_in + ohi * kCt + col);
        y2 += bf16_lo(r); y3 += bf16_hi(r);
      }
    }
    if (olo >= 0) *reinterpret_cast<uint32_t*>(z_out + olo * kCt + col) = vlo ? pack_bf16x2(y0, y1) : 0u;
    if (ohi >= 0) *reinterpret_cast<uint32_t*>(z_out + ohi * kCt + col) = vhi ? pack_bf16x2(y2, y3) : 0u;
  }
}

// ===========================================================================
// 8. TriAttn C=64 B3 Backward: dY -> dO[T,64], dG[T,64], Delta[4,T]
//    SMEM: sDY[BM, 64] + sWo[64, 64] = 16 KiB (BM=64)
// ===========================================================================
template <int BM, bool ENDING, bool HAS_DROP>
__global__ void __launch_bounds__(BM * 2, 2) ta64_b3_bwd_kernel(
    const bf* __restrict__ dy_in,
    const bf* __restrict__ o_in,
    const bf* __restrict__ qkvg_in,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr,
    const float* __restrict__ b_g,
    const bf* __restrict__ w_o,
    bf* __restrict__ do_out,
    bf* __restrict__ dg_out,       // written to dqkvg[:, 192:256] directly!
    float* __restrict__ delta_out, // [4, T]
    int L) {
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sDY = smem;
  uint4* sWo = sDY + BM * kC;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int rlo_l = wid * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;

  auto to_orig = [&](int64_t r) -> int64_t {
    if (r >= T) return -1;
    const int b = static_cast<int>(r / L);
    const int q = static_cast<int>(r - static_cast<int64_t>(b) * L);
    return ENDING ? (static_cast<int64_t>(q) * L + b) : r;
  };
  const int64_t olo = to_orig(rlo), ohi = to_orig(rhi);
  const bool vlo = (olo >= 0) && phys_live_row(olo, T, L, seq_mask);
  const bool vhi = (ohi >= 0) && phys_live_row(ohi, T, L, seq_mask);

  const uint4* wo4 = reinterpret_cast<const uint4*>(w_o);
  #pragma unroll
  for (int idx = tid; idx < kCt * kC; idx += kThreads) {
    const int k = idx / kC, n8 = idx & (kC - 1);
    cp_async_16b(smem_u32(&sWo[swz_c<kC>(k, n8)]), wo4 + k * kC + n8);
  }
  cp_async_commit();

  const float kr_bf = HAS_DROP ? round_bf16(__ldg(kr_ptr)) : 1.0f;
  const int q_lo = HAS_DROP ? static_cast<int>(rlo % L) : 0;
  const int q_hi = HAS_DROP ? static_cast<int>(rhi % L) : 0;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const int ch0 = c8 * 8;
    const uint4 dl = vlo ? __ldg(reinterpret_cast<const uint4*>(dy_in + olo * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 dh = vhi ? __ldg(reinterpret_cast<const uint4*>(dy_in + ohi * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t pl[4] = {dl.x, dl.y, dl.z, dl.w}, ph[4] = {dh.x, dh.y, dh.z, dh.w};
    uint32_t ol[4], oh[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float a0 = bf16_lo(pl[p]), a1 = bf16_hi(pl[p]);
      float b0 = bf16_lo(ph[p]), b1 = bf16_hi(ph[p]);
      if constexpr (HAS_DROP) {
        a0 = vlo ? drop_div_bf16(a0, __ldg(keep_u8 + q_lo * kCt + ch0 + 2 * p), kr_bf) : 0.0f;
        a1 = vlo ? drop_div_bf16(a1, __ldg(keep_u8 + q_lo * kCt + ch0 + 2 * p + 1), kr_bf) : 0.0f;
        b0 = vhi ? drop_div_bf16(b0, __ldg(keep_u8 + q_hi * kCt + ch0 + 2 * p), kr_bf) : 0.0f;
        b1 = vhi ? drop_div_bf16(b1, __ldg(keep_u8 + q_hi * kCt + ch0 + 2 * p + 1), kr_bf) : 0.0f;
      }
      ol[p] = pack_bf16x2(a0, a1);
      oh[p] = pack_bf16x2(b0, b1);
    }
    sDY[swz_c<kC>(rlo_l, c8)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
    sDY[swz_c<kC>(rhi_l, c8)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
  }
  cp_async_wait<0>();
  __syncthreads();

  float acc[8][4];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
  warp_gemm_bwd_wT_acc<64, 64>(acc, sDY, wid * 16, sWo, lane);

  // Per head h in 0..3 (each head is 16 channels = 2 n-tiles of 8!), compute dO, dG, and Delta!
  #pragma unroll
  for (int h = 0; h < 4; ++h) {
    float d_lo = 0.0f, d_hi = 0.0f;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int n = h * 2 + sub;
      const int col = n * 8 + 2 * t;
      const float bg0 = round_bf16(__ldg(b_g + col)), bg1 = round_bf16(__ldg(b_g + col + 1));
      const uint32_t ov_l = vlo ? *reinterpret_cast<const uint32_t*>(o_in + rlo * kCt + col) : 0u;
      const uint32_t ov_h = vhi ? *reinterpret_cast<const uint32_t*>(o_in + rhi * kCt + col) : 0u;
      const uint32_t gv_l = vlo ? *reinterpret_cast<const uint32_t*>(qkvg_in + rlo * 256 + 192 + col) : 0u;
      const uint32_t gv_h = vhi ? *reinterpret_cast<const uint32_t*>(qkvg_in + rhi * 256 + 192 + col) : 0u;
      const float sg_l0 = round_bf16(fast_sigf(round_bf16(bf16_lo(gv_l) + bg0)));
      const float sg_l1 = round_bf16(fast_sigf(round_bf16(bf16_hi(gv_l) + bg1)));
      const float sg_h0 = round_bf16(fast_sigf(round_bf16(bf16_lo(gv_h) + bg0)));
      const float sg_h1 = round_bf16(fast_sigf(round_bf16(bf16_hi(gv_h) + bg1)));
      const float do_l0 = round_bf16(acc[n][0] * sg_l0), do_l1 = round_bf16(acc[n][1] * sg_l1);
      const float do_h0 = round_bf16(acc[n][2] * sg_h0), do_h1 = round_bf16(acc[n][3] * sg_h1);
      const float ol0 = bf16_lo(ov_l), ol1 = bf16_hi(ov_l);
      const float oh0 = bf16_lo(ov_h), oh1 = bf16_hi(ov_h);
      d_lo += do_l0 * ol0 + do_l1 * ol1;
      d_hi += do_h0 * oh0 + do_h1 * oh1;
      if (rlo < T) {
        *reinterpret_cast<uint32_t*>(do_out + rlo * kCt + col) = vlo ? pack_bf16x2(do_l0, do_l1) : 0u;
        *reinterpret_cast<uint32_t*>(dg_out + rlo * 256 + 192 + col) =
            vlo ? pack_bf16x2(acc[n][0] * ol0 * sg_l0 * (1.0f - sg_l0),
                              acc[n][1] * ol1 * sg_l1 * (1.0f - sg_l1)) : 0u;
      }
      if (rhi < T) {
        *reinterpret_cast<uint32_t*>(do_out + rhi * kCt + col) = vhi ? pack_bf16x2(do_h0, do_h1) : 0u;
        *reinterpret_cast<uint32_t*>(dg_out + rhi * 256 + 192 + col) =
            vhi ? pack_bf16x2(acc[n][2] * oh0 * sg_h0 * (1.0f - sg_h0),
                              acc[n][3] * oh1 * sg_h1 * (1.0f - sg_h1)) : 0u;
      }
    }
    d_lo = shfl_sum4(d_lo);
    d_hi = shfl_sum4(d_hi);
    if (t == 0) {
      if (rlo < T) delta_out[static_cast<int64_t>(h) * T + rlo] = vlo ? d_lo : 0.0f;
      if (rhi < T) delta_out[static_cast<int64_t>(h) * T + rhi] = vhi ? d_hi : 0.0f;
    }
  }
}

// ===========================================================================
// 9. TriAttn C=64 FlashAttention-2 Backward dQ + dBias (atomic F32)
//    BQ=64 (4 warps x 16 queries), BK=32, D_h=16.
//    SMEM: sQ(2K) + sDO(2K) + sK(1K) + sV(1K) + sB(4K) = 10 KiB!
// ===========================================================================
template <bool ENDING, bool ALIGN8>
__global__ void __launch_bounds__(128, 4) ta64_attn_bwd_dq_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ do_in,
    const bf* __restrict__ bias,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg_out,     // writes dQ to [0:64]
    float* __restrict__ dbias_f32,  // [4, L, L] zeroed before launch
    int L) {
  constexpr int kBQ = 64, kBK = 32, kCD = 2, kCB = 4;
  extern __shared__ uint4 smem[];
  uint4* sQ = smem;
  uint4* sDO = sQ + kBQ * kCD;
  uint4* sK = sDO + kBQ * kCD;
  uint4* sV = sK + kBK * kCD;
  uint4* sB = sV + kBK * kCD;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int q_base = blockIdx.x * kBQ;
  const int b = blockIdx.y;
  const int h = blockIdx.z;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t b_row = static_cast<int64_t>(b) * L;
  const int qlo = q_base + wid * 16 + g;
  const int qhi = qlo + 8;
  const bool qlo_phys = (qlo < L) && phys_live_ij(ENDING ? qlo : b, ENDING ? b : qlo, L, seq_mask);
  const bool qhi_phys = (qhi < L) && phys_live_ij(ENDING ? qhi : b, ENDING ? b : qhi, L, seq_mask);

  #pragma unroll
  for (int idx = tid; idx < kBQ * kCD; idx += 128) {
    const int r = idx >> 1, c8 = idx & 1;
    const int q = q_base + r;
    const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
    cp_async_16b_z(smem_u32(&sQ[swz_c<kCD>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + (ok ? (b_row + q) : 0) * 256 + h * kDh) + c8, ok);
    cp_async_16b_z(smem_u32(&sDO[swz_c<kCD>(r, c8)]),
                   reinterpret_cast<const uint4*>(do_in + (ok ? (b_row + q) : 0) * kCt + h * kDh) + c8, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t qf[4], dof[4];
  ldmatrix_x4(qf, smem_u32(&sQ[swz_c<kCD>(wid * 16 + (lane & 15), lane >> 4)]));
  ldmatrix_x4(dof, smem_u32(&sDO[swz_c<kCD>(wid * 16 + (lane & 15), lane >> 4)]));

  const float lse_lo = qlo_phys ? __ldg(lse_in + static_cast<int64_t>(h) * T + b_row + qlo) : 0.0f;
  const float lse_hi = qhi_phys ? __ldg(lse_in + static_cast<int64_t>(h) * T + b_row + qhi) : 0.0f;
  const bool allm_lo = qlo_phys && (lse_lo < kAllMaskedLseThresh);
  const bool allm_hi = qhi_phys && (lse_hi < kAllMaskedLseThresh);
  const float del_lo = qlo_phys ? __ldg(delta_in + static_cast<int64_t>(h) * T + b_row + qlo) : 0.0f;
  const float del_hi = qhi_phys ? __ldg(delta_in + static_cast<int64_t>(h) * T + b_row + qhi) : 0.0f;

  float dq_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const bf* bh_base = bias + static_cast<int64_t>(h) * T;
  float* db_base = dbias_f32 + static_cast<int64_t>(h) * T;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  __shared__ uint8_t s_kvalid[kBK];

  for (int k0 = 0; k0 < L; k0 += kBK) {
    if (tid < kBK) {
      const int k = k0 + tid;
      s_kvalid[tid] = (k < L && logic_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
    }
    #pragma unroll
    for (int idx = tid; idx < kBK * kCD; idx += 128) {
      const int r = idx >> 1, c8 = idx & 1;
      const int k = k0 + r;
      const bool ok = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
      const int64_t ro = ok ? ((b_row + k) * 256) : 0;
      cp_async_16b_z(smem_u32(&sK[swz_c<kCD>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + ro + 64 + h * kDh) + c8, ok);
      cp_async_16b_z(smem_u32(&sV[swz_c<kCD>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + ro + 128 + h * kDh) + c8, ok);
    }
    if constexpr (ALIGN8) {
      #pragma unroll
      for (int idx = tid; idx < kBQ * kCB; idx += 128) {
        const int r = idx >> 2, c8 = idx & 3;
        const int q = q_base + r, k = k0 + c8 * 8;
        const bool ok = (q < L) && (k < L);
        cp_async_16b_z(smem_u32(&sB[swz_c<kCB>(r, c8)]),
                       ok ? (bh_base + static_cast<int64_t>(q) * L + k) : bh_base, ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
    } else {
      cp_async_commit();
      bf* sbb = reinterpret_cast<bf*>(sB);
      for (int idx = tid; idx < kBQ * kBK; idx += 128) {
        const int r = idx / kBK, c = idx & (kBK - 1);
        const int q = q_base + r, k = k0 + c;
        sbb[r * kBK + c] = (q < L && k < L) ? __ldg(bh_base + static_cast<int64_t>(q) * L + k)
                                            : __float2bfloat16_rn(0.0f);
      }
      cp_async_wait<0>();
    }
    __syncthreads();

    float s[4][4], dp[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
      dp[nt][0] = dp[nt][1] = dp[nt][2] = dp[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t bk[4], bv[4];
      ldmatrix_x4(bk, smem_u32(&sK[swz_c<kCD>(np * 16 + bt_n, bt_k8)]));
      ldmatrix_x4(bv, smem_u32(&sV[swz_c<kCD>(np * 16 + bt_n, bt_k8)]));
      mma_m16n8k16(s[np * 2 + 0], qf, bk[0], bk[1]);
      mma_m16n8k16(s[np * 2 + 1], qf, bk[2], bk[3]);
      mma_m16n8k16(dp[np * 2 + 0], dof, bv[0], bv[1]);
      mma_m16n8k16(dp[np * 2 + 1], dof, bv[2], bv[3]);
    }

    uint32_t dsf[2][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = nt * 8 + 2 * t;
      const int ka = k0 + c0, kb = ka + 1;
      const float mb0 = s_kvalid[c0] ? 0.0f : kMaskBias;
      const float mb1 = s_kvalid[c0 + 1] ? 0.0f : kMaskBias;
      float bv_l0 = 0.0f, bv_l1 = 0.0f, bv_h0 = 0.0f, bv_h1 = 0.0f;
      if constexpr (ALIGN8) {
        const uint32_t bl = *(reinterpret_cast<const uint32_t*>(&sB[swz_c<kCB>(wid * 16 + g, nt)]) + t);
        const uint32_t bh = *(reinterpret_cast<const uint32_t*>(&sB[swz_c<kCB>(wid * 16 + g + 8, nt)]) + t);
        bv_l0 = bf16_lo(bl); bv_l1 = bf16_hi(bl);
        bv_h0 = bf16_lo(bh); bv_h1 = bf16_hi(bh);
      } else {
        const bf* sbb = reinterpret_cast<const bf*>(sB);
        bv_l0 = __bfloat162float(sbb[(wid * 16 + g) * kBK + c0]);
        bv_l1 = __bfloat162float(sbb[(wid * 16 + g) * kBK + c0 + 1]);
        bv_h0 = __bfloat162float(sbb[(wid * 16 + g + 8) * kBK + c0]);
        bv_h1 = __bfloat162float(sbb[(wid * 16 + g + 8) * kBK + c0 + 1]);
      }
      const float r0 = s[nt][0] * kAttnScale16 + bv_l0 + mb0;
      const float r1 = s[nt][1] * kAttnScale16 + bv_l1 + mb1;
      const float r2 = s[nt][2] * kAttnScale16 + bv_h0 + mb0;
      const float r3 = s[nt][3] * kAttnScale16 + bv_h1 + mb1;
      const bool ok0 = qlo_phys && !allm_lo && (ka < L) && (r0 >= -kLogitClip) && (r0 <= kLogitClip);
      const bool ok1 = qlo_phys && !allm_lo && (kb < L) && (r1 >= -kLogitClip) && (r1 <= kLogitClip);
      const bool ok2 = qhi_phys && !allm_hi && (ka < L) && (r2 >= -kLogitClip) && (r2 <= kLogitClip);
      const bool ok3 = qhi_phys && !allm_hi && (kb < L) && (r3 >= -kLogitClip) && (r3 <= kLogitClip);
      const float ds0 = ok0 ? (exp2_approx((r0 - lse_lo) * kLog2E) * (dp[nt][0] - del_lo)) : 0.0f;
      const float ds1 = ok1 ? (exp2_approx((r1 - lse_lo) * kLog2E) * (dp[nt][1] - del_lo)) : 0.0f;
      const float ds2 = ok2 ? (exp2_approx((r2 - lse_hi) * kLog2E) * (dp[nt][2] - del_hi)) : 0.0f;
      const float ds3 = ok3 ? (exp2_approx((r3 - lse_hi) * kLog2E) * (dp[nt][3] - del_hi)) : 0.0f;
      if (ok0 && ds0 != 0.0f) red_add_f32(db_base + static_cast<int64_t>(qlo) * L + ka, ds0);
      if (ok1 && ds1 != 0.0f) red_add_f32(db_base + static_cast<int64_t>(qlo) * L + kb, ds1);
      if (ok2 && ds2 != 0.0f) red_add_f32(db_base + static_cast<int64_t>(qhi) * L + ka, ds2);
      if (ok3 && ds3 != 0.0f) red_add_f32(db_base + static_cast<int64_t>(qhi) * L + kb, ds3);
      const int kt = nt >> 1;
      if ((nt & 1) == 0) {
        dsf[kt][0] = pack_bf16x2(ds0 * kAttnScale16, ds1 * kAttnScale16);
        dsf[kt][1] = pack_bf16x2(ds2 * kAttnScale16, ds3 * kAttnScale16);
      } else {
        dsf[kt][2] = pack_bf16x2(ds0 * kAttnScale16, ds1 * kAttnScale16);
        dsf[kt][3] = pack_bf16x2(ds2 * kAttnScale16, ds3 * kAttnScale16);
      }
    }

    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      uint32_t bp[4];
      ldmatrix_x4_trans(bp, smem_u32(&sK[swz_c<kCD>(kt * 16 + lm_r, lm_c8)]));
      mma_m16n8k16(dq_acc[0], dsf[kt], bp[0], bp[1]);
      mma_m16n8k16(dq_acc[1], dsf[kt], bp[2], bp[3]);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int d = 0; d < 2; ++d) {
    const int col = h * kDh + d * 8 + 2 * t;
    if (qlo < L) {
      *reinterpret_cast<uint32_t*>(dqkvg_out + (b_row + qlo) * 256 + col) =
          qlo_phys ? pack_bf16x2(dq_acc[d][0], dq_acc[d][1]) : 0u;
    }
    if (qhi < L) {
      *reinterpret_cast<uint32_t*>(dqkvg_out + (b_row + qhi) * 256 + col) =
          qhi_phys ? pack_bf16x2(dq_acc[d][2], dq_acc[d][3]) : 0u;
    }
  }
}

// ===========================================================================
// 10. TriAttn C=64 FlashAttention-2 Backward dK + dV
//     BK=64 (4 warps x 16 keys), BQ=32, D_h=16.
//     SMEM: sK(2K) + sV(2K) + sQ(1K) + sDO(1K) + sB(2K, [BQ=32, BK=64]) = 8 KiB!
// ===========================================================================
template <bool ENDING, bool ALIGN8>
__global__ void __launch_bounds__(128, 4) ta64_attn_bwd_dkv_kernel(
    const bf* __restrict__ qkvg,
    const bf* __restrict__ do_in,
    const bf* __restrict__ bias,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg_out,     // writes dK to [64:128], dV to [128:192]
    int L) {
  constexpr int kBK = 64, kBQ = 32, kCD = 2, kCB = 8;
  extern __shared__ uint4 smem[];
  uint4* sK = smem;
  uint4* sV = sK + kBK * kCD;
  uint4* sQ = sV + kBK * kCD;
  uint4* sDO = sQ + kBQ * kCD;
  uint4* sB = sDO + kBQ * kCD;  // [BQ=32, BK=64] bf16 (4 KiB)

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int k_base = blockIdx.x * kBK;
  const int b = blockIdx.y;
  const int h = blockIdx.z;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t b_row = static_cast<int64_t>(b) * L;
  const int klo = k_base + wid * 16 + g;
  const int khi = klo + 8;
  const bool klo_phys = (klo < L) && phys_live_ij(ENDING ? klo : b, ENDING ? b : klo, L, seq_mask);
  const bool khi_phys = (khi < L) && phys_live_ij(ENDING ? khi : b, ENDING ? b : khi, L, seq_mask);
  const float mb_lo = (klo < L && logic_live_ij(ENDING ? klo : b, ENDING ? b : klo, L, seq_mask, pair_mask_2d)) ? 0.0f : kMaskBias;
  const float mb_hi = (khi < L && logic_live_ij(ENDING ? khi : b, ENDING ? b : khi, L, seq_mask, pair_mask_2d)) ? 0.0f : kMaskBias;

  #pragma unroll
  for (int idx = tid; idx < kBK * kCD; idx += 128) {
    const int r = idx >> 1, c8 = idx & 1;
    const int k = k_base + r;
    const bool ok = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
    const int64_t ro = ok ? ((b_row + k) * 256) : 0;
    cp_async_16b_z(smem_u32(&sK[swz_c<kCD>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + ro + 64 + h * kDh) + c8, ok);
    cp_async_16b_z(smem_u32(&sV[swz_c<kCD>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + ro + 128 + h * kDh) + c8, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t kf[4], vf[4];
  ldmatrix_x4(kf, smem_u32(&sK[swz_c<kCD>(wid * 16 + (lane & 15), lane >> 4)]));
  ldmatrix_x4(vf, smem_u32(&sV[swz_c<kCD>(wid * 16 + (lane & 15), lane >> 4)]));

  float dk_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float dv_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const bf* bh_base = bias + static_cast<int64_t>(h) * T;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  __shared__ float s_lse[kBQ];
  __shared__ float s_del[kBQ];
  __shared__ uint8_t s_qphys[kBQ];
  __shared__ float s_inv_L;
  if (tid == 0) s_inv_L = 1.0f / static_cast<float>(L);

  for (int q0 = 0; q0 < L; q0 += kBQ) {
    if (tid < kBQ) {
      const int q = q0 + tid;
      const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
      const float lse_v = ok ? __ldg(lse_in + static_cast<int64_t>(h) * T + b_row + q) : 0.0f;
      s_qphys[tid] = ok ? (1u | ((lse_v < kAllMaskedLseThresh) ? 2u : 0u)) : 0u;
      s_lse[tid] = lse_v;
      s_del[tid] = ok ? __ldg(delta_in + static_cast<int64_t>(h) * T + b_row + q) : 0.0f;
    }
    #pragma unroll
    for (int idx = tid; idx < kBQ * kCD; idx += 128) {
      const int r = idx >> 1, c8 = idx & 1;
      const int q = q0 + r;
      const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
      cp_async_16b_z(smem_u32(&sQ[swz_c<kCD>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + (ok ? (b_row + q) : 0) * 256 + h * kDh) + c8, ok);
      cp_async_16b_z(smem_u32(&sDO[swz_c<kCD>(r, c8)]),
                     reinterpret_cast<const uint4*>(do_in + (ok ? (b_row + q) : 0) * kCt + h * kDh) + c8, ok);
    }
    if constexpr (ALIGN8) {
      #pragma unroll
      for (int idx = tid; idx < kBQ * kCB; idx += 128) {
        const int r = idx >> 3, c8 = idx & 7;
        const int q = q0 + r, k = k_base + c8 * 8;
        const bool ok = (q < L) && (k < L);
        cp_async_16b_z(smem_u32(&sB[swz_c<kCB>(r, c8)]),
                       ok ? (bh_base + static_cast<int64_t>(q) * L + k) : bh_base, ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
    } else {
      cp_async_commit();
      bf* sbb = reinterpret_cast<bf*>(sB);
      for (int idx = tid; idx < kBQ * kBK; idx += 128) {
        const int r = idx / kBK, c = idx & (kBK - 1);
        const int q = q0 + r, k = k_base + c;
        sbb[r * kBK + c] = (q < L && k < L) ? __ldg(bh_base + static_cast<int64_t>(q) * L + k)
                                            : __float2bfloat16_rn(0.0f);
      }
      cp_async_wait<0>();
    }
    __syncthreads();

    float st[4][4], dpt[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      st[nt][0] = st[nt][1] = st[nt][2] = st[nt][3] = 0.0f;
      dpt[nt][0] = dpt[nt][1] = dpt[nt][2] = dpt[nt][3] = 0.0f;
    }
    #pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t bq[4], bdo[4];
      ldmatrix_x4(bq, smem_u32(&sQ[swz_c<kCD>(np * 16 + bt_n, bt_k8)]));
      ldmatrix_x4(bdo, smem_u32(&sDO[swz_c<kCD>(np * 16 + bt_n, bt_k8)]));
      mma_m16n8k16(st[np * 2 + 0], kf, bq[0], bq[1]);
      mma_m16n8k16(st[np * 2 + 1], kf, bq[2], bq[3]);
      mma_m16n8k16(dpt[np * 2 + 0], vf, bdo[0], bdo[1]);
      mma_m16n8k16(dpt[np * 2 + 1], vf, bdo[2], bdo[3]);
    }

    // Process one kt (16 queries) at a time to halve ptf/dstf register footprint (0 B spill on sm_120a).
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      uint32_t ptf[4], dstf[4];
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int nt = kt * 2 + sub;
        const int qr0 = nt * 8 + 2 * t;
        const int qr1 = qr0 + 1;
        const uint8_t qf0 = s_qphys[qr0];
        const uint8_t qf1 = s_qphys[qr1];
        const bool ok_q0 = (qf0 & 1u) != 0u;
        const bool ok_q1 = (qf1 & 1u) != 0u;
        const bool allm_q0 = (qf0 & 2u) != 0u;
        const bool allm_q1 = (qf1 & 2u) != 0u;
        const float lse0 = s_lse[qr0], lse1 = s_lse[qr1];
        const float del0 = s_del[qr0], del1 = s_del[qr1];
        float bl0 = 0.0f, bl1 = 0.0f, bh0 = 0.0f, bh1 = 0.0f;
        if constexpr (ALIGN8) {
          const bf* row0 = reinterpret_cast<const bf*>(&sB[swz_c<kCB>(qr0, (wid * 16 + g) >> 3)]);
          const bf* row1 = reinterpret_cast<const bf*>(&sB[swz_c<kCB>(qr1, (wid * 16 + g) >> 3)]);
          const bf* row0h = reinterpret_cast<const bf*>(&sB[swz_c<kCB>(qr0, (wid * 16 + g + 8) >> 3)]);
          const bf* row1h = reinterpret_cast<const bf*>(&sB[swz_c<kCB>(qr1, (wid * 16 + g + 8) >> 3)]);
          const int c_l = (wid * 16 + g) & 7;
          const int c_h = (wid * 16 + g + 8) & 7;
          bl0 = __bfloat162float(row0[c_l]); bl1 = __bfloat162float(row1[c_l]);
          bh0 = __bfloat162float(row0h[c_h]); bh1 = __bfloat162float(row1h[c_h]);
        } else {
          const bf* sbb = reinterpret_cast<const bf*>(sB);
          bl0 = __bfloat162float(sbb[qr0 * kBK + wid * 16 + g]);
          bl1 = __bfloat162float(sbb[qr1 * kBK + wid * 16 + g]);
          bh0 = __bfloat162float(sbb[qr0 * kBK + wid * 16 + g + 8]);
          bh1 = __bfloat162float(sbb[qr1 * kBK + wid * 16 + g + 8]);
        }
        const float r0 = st[nt][0] * kAttnScale16 + bl0 + mb_lo;
        const float r1 = st[nt][1] * kAttnScale16 + bl1 + mb_lo;
        const float r2 = st[nt][2] * kAttnScale16 + bh0 + mb_hi;
        const float r3 = st[nt][3] * kAttnScale16 + bh1 + mb_hi;
        const bool v0 = klo_phys && ok_q0 && !allm_q0 && (r0 >= -kLogitClip) && (r0 <= kLogitClip);
        const bool v1 = klo_phys && ok_q1 && !allm_q1 && (r1 >= -kLogitClip) && (r1 <= kLogitClip);
        const bool v2 = khi_phys && ok_q0 && !allm_q0 && (r2 >= -kLogitClip) && (r2 <= kLogitClip);
        const bool v3 = khi_phys && ok_q1 && !allm_q1 && (r3 >= -kLogitClip) && (r3 <= kLogitClip);
        const float p0 = (klo_phys && ok_q0) ? (allm_q0 ? s_inv_L : exp2_approx((fminf(fmaxf(r0, -kLogitClip), kLogitClip) - lse0) * kLog2E)) : 0.0f;
        const float p1 = (klo_phys && ok_q1) ? (allm_q1 ? s_inv_L : exp2_approx((fminf(fmaxf(r1, -kLogitClip), kLogitClip) - lse1) * kLog2E)) : 0.0f;
        const float p2 = (khi_phys && ok_q0) ? (allm_q0 ? s_inv_L : exp2_approx((fminf(fmaxf(r2, -kLogitClip), kLogitClip) - lse0) * kLog2E)) : 0.0f;
        const float p3 = (khi_phys && ok_q1) ? (allm_q1 ? s_inv_L : exp2_approx((fminf(fmaxf(r3, -kLogitClip), kLogitClip) - lse1) * kLog2E)) : 0.0f;
        const float ds0 = v0 ? (p0 * (dpt[nt][0] - del0) * kAttnScale16) : 0.0f;
        const float ds1 = v1 ? (p1 * (dpt[nt][1] - del1) * kAttnScale16) : 0.0f;
        const float ds2 = v2 ? (p2 * (dpt[nt][2] - del0) * kAttnScale16) : 0.0f;
        const float ds3 = v3 ? (p3 * (dpt[nt][3] - del1) * kAttnScale16) : 0.0f;
        ptf[sub * 2 + 0] = pack_bf16x2(p0, p1);
        ptf[sub * 2 + 1] = pack_bf16x2(p2, p3);
        dstf[sub * 2 + 0] = pack_bf16x2(ds0, ds1);
        dstf[sub * 2 + 1] = pack_bf16x2(ds2, ds3);
      }
      uint32_t bdo[4], bq[4];
      ldmatrix_x4_trans(bdo, smem_u32(&sDO[swz_c<kCD>(kt * 16 + lm_r, lm_c8)]));
      ldmatrix_x4_trans(bq, smem_u32(&sQ[swz_c<kCD>(kt * 16 + lm_r, lm_c8)]));
      mma_m16n8k16(dv_acc[0], ptf, bdo[0], bdo[1]);
      mma_m16n8k16(dv_acc[1], ptf, bdo[2], bdo[3]);
      mma_m16n8k16(dk_acc[0], dstf, bq[0], bq[1]);
      mma_m16n8k16(dk_acc[1], dstf, bq[2], bq[3]);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int d = 0; d < 2; ++d) {
    const int col = h * kDh + d * 8 + 2 * t;
    if (klo < L) {
      *reinterpret_cast<uint32_t*>(dqkvg_out + (b_row + klo) * 256 + 64 + col) =
          klo_phys ? pack_bf16x2(dk_acc[d][0], dk_acc[d][1]) : 0u;
      *reinterpret_cast<uint32_t*>(dqkvg_out + (b_row + klo) * 256 + 128 + col) =
          klo_phys ? pack_bf16x2(dv_acc[d][0], dv_acc[d][1]) : 0u;
    }
    if (khi < L) {
      *reinterpret_cast<uint32_t*>(dqkvg_out + (b_row + khi) * 256 + 64 + col) =
          khi_phys ? pack_bf16x2(dk_acc[d][2], dk_acc[d][3]) : 0u;
      *reinterpret_cast<uint32_t*>(dqkvg_out + (b_row + khi) * 256 + 128 + col) =
          khi_phys ? pack_bf16x2(dv_acc[d][2], dv_acc[d][3]) : 0u;
    }
  }
}

// ===========================================================================
// 11. TriAttn C=64 B1 Backward:
//     [dQ, dK, dV, dG] @ W_qkvg^T + dBias @ W_b^T -> LN bwd + residual -> dZ_in
//     SMEM: sY[BM, 64] + sW[64, 64] = 16 KiB (BM=64)
// ===========================================================================
template <int BM, bool ENDING, bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(BM * 2, 2) ta64_b1_bwd_kernel(
    const bf* __restrict__ dqkvg_in,
    const float* __restrict__ dbias_f32,
    const bf* __restrict__ z_in,
    const float* __restrict__ st_in_r,
    const bf* __restrict__ dy_in,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const bf* __restrict__ w_qkvg,
    const bf* __restrict__ w_b,
    bf* dz_in_out,
    int L,
    float eps) {
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sY = smem;
  uint4* sW = sY + BM * kC;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int rlo_l = wid * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;

  auto to_orig = [&](int64_t r) -> int64_t {
    if (r >= T) return -1;
    const int b = static_cast<int>(r / L);
    const int q = static_cast<int>(r - static_cast<int64_t>(b) * L);
    return ENDING ? (static_cast<int64_t>(q) * L + b) : r;
  };
  const int64_t olo = to_orig(rlo), ohi = to_orig(rhi);
  const bool vlo = (olo >= 0) && phys_live_row(olo, T, L, seq_mask);
  const bool vhi = (ohi >= 0) && phys_live_row(ohi, T, L, seq_mask);

  float acc_dxn[8][4];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc_dxn[j][0] = acc_dxn[j][1] = acc_dxn[j][2] = acc_dxn[j][3] = 0.0f;

  // dBias[4, T] @ W_b[64, 4]^T contribution first!
  float dbl[4] = {0.f, 0.f, 0.f, 0.f}, dbh[4] = {0.f, 0.f, 0.f, 0.f};
  if (vlo) {
    #pragma unroll
    for (int h = 0; h < 4; ++h) dbl[h] = __ldg(dbias_f32 + static_cast<int64_t>(h) * T + rlo);
  }
  if (vhi) {
    #pragma unroll
    for (int h = 0; h < 4; ++h) dbh[h] = __ldg(dbias_f32 + static_cast<int64_t>(h) * T + rhi);
  }
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = j * 8 + 2 * t;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
      const float w0 = __bfloat162float(__ldg(w_b + col * 4 + h));
      const float w1 = __bfloat162float(__ldg(w_b + (col + 1) * 4 + h));
      acc_dxn[j][0] += dbl[h] * w0; acc_dxn[j][1] += dbl[h] * w1;
      acc_dxn[j][2] += dbh[h] * w0; acc_dxn[j][3] += dbh[h] * w1;
    }
  }

  // Loop over Q, K, V, G tiles of 64.
  const uint4* wq4 = reinterpret_cast<const uint4*>(w_qkvg);
  #pragma unroll 1
  for (int tile = 0; tile < 4; ++tile) {
    const int col_off = tile * kCt;
    const int n8_off = tile * kC;
    #pragma unroll
    for (int idx = tid; idx < BM * kC; idx += kThreads) {
      const int r = idx / kC, c8 = idx & (kC - 1);
      const int64_t og = to_orig(row_base + r);
      const bool ok = (og >= 0) && phys_live_row(og, T, L, seq_mask);
      cp_async_16b_z(smem_u32(&sY[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(dqkvg_in + (ok ? (row_base + r) : 0) * 256 + col_off) + c8, ok);
    }
    #pragma unroll
    for (int idx = tid; idx < kCt * kC; idx += kThreads) {
      const int k = idx / kC, n8 = idx & (kC - 1);
      cp_async_16b(smem_u32(&sW[swz_c<kC>(k, n8)]), wq4 + k * 32 + n8_off + n8);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    warp_gemm_bwd_wT_acc<64, 64>(acc_dxn, sY, wid * 16, sW, lane);
    __syncthreads();
  }

  // Stage d_lnx into sY and run exact FP32 LN64 bwd writing to original (i, j) coordinates!
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    *(reinterpret_cast<uint32_t*>(&sY[swz_c<kC>(rlo_l, j)]) + t) = pack_bf16x2(acc_dxn[j][0], acc_dxn[j][1]);
    *(reinterpret_cast<uint32_t*>(&sY[swz_c<kC>(rhi_l, j)]) + t) = pack_bf16x2(acc_dxn[j][2], acc_dxn[j][3]);
  }
  __syncthreads();

  float2 sl = vlo ? __ldg(reinterpret_cast<const float2*>(st_in_r + rlo * 2)) : make_float2(0.0f, 0.0f);
  float2 sh = vhi ? __ldg(reinterpret_cast<const float2*>(st_in_r + rhi * 2)) : make_float2(0.0f, 0.0f);
  (void)eps;
  const float4* g4 = reinterpret_cast<const float4*>(ln_s);
  uint4 xlo[2], xhi[2], dlo[2], dhi[2];
  float c1l = 0.f, c2l = 0.f, c1h = 0.f, c2h = 0.f;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    xlo[u] = vlo ? __ldg(reinterpret_cast<const uint4*>(z_in + olo * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    xhi[u] = vhi ? __ldg(reinterpret_cast<const uint4*>(z_in + ohi * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    dlo[u] = sY[swz_c<kC>(rlo_l, c8)];
    dhi[u] = sY[swz_c<kC>(rhi_l, c8)];
    const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const uint32_t pl[4] = {xlo[u].x, xlo[u].y, xlo[u].z, xlo[u].w};
    const uint32_t ph[4] = {xhi[u].x, xhi[u].y, xhi[u].z, xhi[u].w};
    const uint32_t ql[4] = {dlo[u].x, dlo[u].y, dlo[u].z, dlo[u].w};
    const uint32_t qh[4] = {dhi[u].x, dhi[u].y, dhi[u].z, dhi[u].w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float dl0 = bf16_lo(ql[p]) * gv[2 * p], dl1 = bf16_hi(ql[p]) * gv[2 * p + 1];
      const float dh0 = bf16_lo(qh[p]) * gv[2 * p], dh1 = bf16_hi(qh[p]) * gv[2 * p + 1];
      c1l += dl0 + dl1;
      c2l += dl0 * (bf16_lo(pl[p]) - sl.x) * sl.y + dl1 * (bf16_hi(pl[p]) - sl.x) * sl.y;
      c1h += dh0 + dh1;
      c2h += dh0 * (bf16_lo(ph[p]) - sh.x) * sh.y + dh1 * (bf16_hi(ph[p]) - sh.x) * sh.y;
    }
  }
  c1l = shfl_sum4(c1l) * kInv64; c2l = shfl_sum4(c2l) * kInv64;
  c1h = shfl_sum4(c1h) * kInv64; c2h = shfl_sum4(c2h) * kInv64;

  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const uint32_t pl[4] = {xlo[u].x, xlo[u].y, xlo[u].z, xlo[u].w};
    const uint32_t ph[4] = {xhi[u].x, xhi[u].y, xhi[u].z, xhi[u].w};
    const uint32_t ql[4] = {dlo[u].x, dlo[u].y, dlo[u].z, dlo[u].w};
    const uint32_t qh[4] = {dhi[u].x, dhi[u].y, dhi[u].z, dhi[u].w};
    const uint4 rl = (ADD_RES && vlo) ? __ldg(reinterpret_cast<const uint4*>(dy_in + olo * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 rh = (ADD_RES && vhi) ? __ldg(reinterpret_cast<const uint4*>(dy_in + ohi * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 zl = (ADD_DZ && vlo) ? *(reinterpret_cast<const uint4*>(dz_in_out + olo * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 zh = (ADD_DZ && vhi) ? *(reinterpret_cast<const uint4*>(dz_in_out + ohi * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t rlp[4] = {rl.x, rl.y, rl.z, rl.w}, rhp[4] = {rh.x, rh.y, rh.z, rh.w};
    const uint32_t zlp[4] = {zl.x, zl.y, zl.z, zl.w}, zhp[4] = {zh.x, zh.y, zh.z, zh.w};
    uint32_t ol[4], oh[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float vl0 = 0.f, vl1 = 0.f, vh0 = 0.f, vh1 = 0.f;
      if (vlo) {
        // tc2_trunk_abi.h:132: round TriAttn LN-bwd branch to BF16 before residual addition.
        vl0 = round_bf16((bf16_lo(ql[p]) * gv[2 * p] - c1l - (bf16_lo(pl[p]) - sl.x) * sl.y * c2l) * sl.y);
        vl1 = round_bf16((bf16_hi(ql[p]) * gv[2 * p + 1] - c1l - (bf16_hi(pl[p]) - sl.x) * sl.y * c2l) * sl.y);
        if constexpr (ADD_RES) { vl0 += bf16_lo(rlp[p]); vl1 += bf16_hi(rlp[p]); }
        if constexpr (ADD_DZ) { vl0 += bf16_lo(zlp[p]); vl1 += bf16_hi(zlp[p]); }
      }
      if (vhi) {
        vh0 = round_bf16((bf16_lo(qh[p]) * gv[2 * p] - c1h - (bf16_lo(ph[p]) - sh.x) * sh.y * c2h) * sh.y);
        vh1 = round_bf16((bf16_hi(qh[p]) * gv[2 * p + 1] - c1h - (bf16_hi(ph[p]) - sh.x) * sh.y * c2h) * sh.y);
        if constexpr (ADD_RES) { vh0 += bf16_lo(rhp[p]); vh1 += bf16_hi(rhp[p]); }
        if constexpr (ADD_DZ) { vh0 += bf16_lo(zhp[p]); vh1 += bf16_hi(zhp[p]); }
      }
      ol[p] = pack_bf16x2(vl0, vl1);
      oh[p] = pack_bf16x2(vh0, vh1);
    }
    if (olo >= 0) *(reinterpret_cast<uint4*>(dz_in_out + olo * kCt) + c8) = make_uint4(ol[0], ol[1], ol[2], ol[3]);
    if (ohi >= 0) *(reinterpret_cast<uint4*>(dz_in_out + ohi * kCt) + c8) = make_uint4(oh[0], oh[1], oh[2], oh[3]);
  }
}

// ===========================================================================
// 12. PairTransition C=64 (64 -> 128 -> 64, 1-bit LSB uint32[4] ReLU mask)
//     Single fused kernel fwd & single fused kernel bwd!
//     SMEM: sX[BM, 64] (8K) + sW1[64, 128] (16K) + sW2[128, 64] (16K) = 40 KiB
// ===========================================================================
template <int BM, bool SAVE_MASK, bool ADD_RES>
__global__ void __launch_bounds__(BM * 2, 2) pt64_fwd_kernel(
    const bf* __restrict__ z_in,
    bf* __restrict__ z_out,
    uint32_t* __restrict__ relu_mask_u32,
    float* __restrict__ st_in_out,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_o,
    const bf* __restrict__ w1,
    const float* __restrict__ b1,
    const bf* __restrict__ w2,
    const float* __restrict__ b2,
    int64_t T,
    int L,
    float eps) {
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kC = 8, kH8 = 16;
  extern __shared__ uint4 smem[];
  uint4* sX = smem;                   // BM * 8 (8 KiB)
  uint4* sW1 = sX + BM * kC;          // 64 * 16 (16 KiB)
  uint4* sW2 = sW1 + kCt * kH8;       // 128 * 8 (16 KiB)

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int rlo_l = wid * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const bool vlo = phys_live_row(rlo, T, L, seq_mask);
  const bool vhi = phys_live_row(rhi, T, L, seq_mask);

  #pragma unroll
  for (int idx = tid; idx < BM * kC; idx += kThreads) {
    const int r = idx / kC, c8 = idx & (kC - 1);
    const int64_t rg = row_base + r;
    const bool ok = phys_live_row(rg, T, L, seq_mask);
    cp_async_16b_z(smem_u32(&sX[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(z_in + (ok ? rg : 0) * kCt) + c8, ok);
  }
  const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_4 = reinterpret_cast<const uint4*>(w2);
  #pragma unroll
  for (int idx = tid; idx < kCt * kH8; idx += kThreads) {
    const int k = idx / kH8, n8 = idx & (kH8 - 1);
    cp_async_16b(smem_u32(&sW1[swz_c<kH8>(k, n8)]), w1_4 + k * kH8 + n8);
  }
  #pragma unroll
  for (int idx = tid; idx < kPtH * kC; idx += kThreads) {
    const int k = idx / kC, n8 = idx & (kC - 1);
    cp_async_16b(smem_u32(&sW2[swz_c<kC>(k, n8)]), w2_4 + k * kC + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  warp_ln64_inplace<BM, SAVE_MASK>(
      sX, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
      ln_s, ln_o, eps, st_in_out, nullptr, nullptr, nullptr, nullptr);

  // GEMM1: H[16, 128] = Xn[16, 64] @ W1[64, 128]
  // Split H into 2 halves of 64 to keep accumulator register pressure low (0 B spills!).
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  float acc_y[8][4];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc_y[j][0] = acc_y[j][1] = acc_y[j][2] = acc_y[j][3] = 0.0f;

  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const int h0 = half * kCt;
    float acc_h[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc_h[j][0] = acc_h[j][1] = acc_h[j][2] = acc_h[j][3] = 0.0f;
    #pragma unroll 1
    for (int k16 = 0; k16 < 4; ++k16) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sX[swz_c<kC>(wid * 16 + lm_r, k16 * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bp[4];
        ldmatrix_x4_trans(bp, smem_u32(&sW1[swz_c<kH8>(k16 * 16 + lm_r, half * 8 + np * 2 + lm_c8)]));
        mma_m16n8k16(acc_h[np * 2 + 0], af, bp[0], bp[1]);
        mma_m16n8k16(acc_h[np * 2 + 1], af, bp[2], bp[3]);
      }
    }

    uint32_t h_bf[4][4];
    uint32_t ml[2] = {0u, 0u}, mh[2] = {0u, 0u};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = h0 + j * 8 + 2 * t;
      const float bv0 = round_bf16(__ldg(b1 + c0)), bv1 = round_bf16(__ldg(b1 + c0 + 1));
      const float p0 = round_bf16(round_bf16(acc_h[j][0]) + bv0);
      const float p1 = round_bf16(round_bf16(acc_h[j][1]) + bv1);
      const float p2 = round_bf16(round_bf16(acc_h[j][2]) + bv0);
      const float p3 = round_bf16(round_bf16(acc_h[j][3]) + bv1);
      const uint32_t a0 = p0 > 0.0f, a1 = p1 > 0.0f, a2 = p2 > 0.0f, a3 = p3 > 0.0f;
      if constexpr (SAVE_MASK) {
        const int wi = j >> 2, sh = (j & 3) * 8 + 2 * t;
        ml[wi] |= (a0 << sh) | (a1 << (sh + 1));
        mh[wi] |= (a2 << sh) | (a3 << (sh + 1));
      }
      const int kt = j >> 1;
      if ((j & 1) == 0) {
        h_bf[kt][0] = pack_bf16x2(a0 ? p0 : 0.0f, a1 ? p1 : 0.0f);
        h_bf[kt][1] = pack_bf16x2(a2 ? p2 : 0.0f, a3 ? p3 : 0.0f);
      } else {
        h_bf[kt][2] = pack_bf16x2(a0 ? p0 : 0.0f, a1 ? p1 : 0.0f);
        h_bf[kt][3] = pack_bf16x2(a2 ? p2 : 0.0f, a3 ? p3 : 0.0f);
      }
    }
    if constexpr (SAVE_MASK) {
      #pragma unroll
      for (int w = 0; w < 2; ++w) {
        ml[w] = shfl_or4(ml[w]);
        mh[w] = shfl_or4(mh[w]);
        if (t == 0 && relu_mask_u32 != nullptr) {
          if (rlo < T) relu_mask_u32[rlo * kPtMaskWords + half * 2 + w] = vlo ? ml[w] : 0u;
          if (rhi < T) relu_mask_u32[rhi * kPtMaskWords + half * 2 + w] = vhi ? mh[w] : 0u;
        }
      }
    }
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bp[4];
        ldmatrix_x4_trans(bp, smem_u32(&sW2[swz_c<kC>(h0 + kt * 16 + lm_r, np * 2 + lm_c8)]));
        mma_m16n8k16(acc_y[np * 2 + 0], h_bf[kt], bp[0], bp[1]);
        mma_m16n8k16(acc_y[np * 2 + 1], h_bf[kt], bp[2], bp[3]);
      }
    }
  }

  #pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int col = n * 8 + 2 * t;
    const float bv0 = round_bf16(__ldg(b2 + col)), bv1 = round_bf16(__ldg(b2 + col + 1));
    float y0 = round_bf16(round_bf16(acc_y[n][0]) + bv0);
    float y1 = round_bf16(round_bf16(acc_y[n][1]) + bv1);
    float y2 = round_bf16(round_bf16(acc_y[n][2]) + bv0);
    float y3 = round_bf16(round_bf16(acc_y[n][3]) + bv1);
    if constexpr (ADD_RES) {
      if (vlo) {
        const uint32_t r = *reinterpret_cast<const uint32_t*>(z_in + rlo * kCt + col);
        y0 += bf16_lo(r); y1 += bf16_hi(r);
      }
      if (vhi) {
        const uint32_t r = *reinterpret_cast<const uint32_t*>(z_in + rhi * kCt + col);
        y2 += bf16_lo(r); y3 += bf16_hi(r);
      }
    }
    if (rlo < T) *reinterpret_cast<uint32_t*>(z_out + rlo * kCt + col) = vlo ? pack_bf16x2(y0, y1) : 0u;
    if (rhi < T) *reinterpret_cast<uint32_t*>(z_out + rhi * kCt + col) = vhi ? pack_bf16x2(y2, y3) : 0u;
  }
}

template <int BM, bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(BM * 2, 2) pt64_bwd_kernel(
    const bf* __restrict__ z_in,
    const bf* __restrict__ dy_in,
    const uint32_t* __restrict__ relu_mask_u32,
    const float* __restrict__ st_in_r,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const bf* __restrict__ w1,
    const bf* __restrict__ w2,
    bf* dz_in_out,
    int64_t T,
    int L,
    float eps) {
  constexpr int kWarps = BM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kC = 8, kH8 = 16;
  extern __shared__ uint4 smem[];
  uint4* sDY = smem;
  uint4* sW1 = sDY + BM * kC;
  uint4* sW2 = sW1 + kCt * kH8;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * BM;
  const int rlo_l = wid * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const bool vlo = phys_live_row(rlo, T, L, seq_mask);
  const bool vhi = phys_live_row(rhi, T, L, seq_mask);

  #pragma unroll
  for (int idx = tid; idx < BM * kC; idx += kThreads) {
    const int r = idx / kC, c8 = idx & (kC - 1);
    const int64_t rg = row_base + r;
    const bool ok = phys_live_row(rg, T, L, seq_mask);
    cp_async_16b_z(smem_u32(&sDY[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(dy_in + (ok ? rg : 0) * kCt) + c8, ok);
  }
  const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_4 = reinterpret_cast<const uint4*>(w2);
  #pragma unroll
  for (int idx = tid; idx < kCt * kH8; idx += kThreads) {
    const int k = idx / kH8, n8 = idx & (kH8 - 1);
    cp_async_16b(smem_u32(&sW1[swz_c<kH8>(k, n8)]), w1_4 + k * kH8 + n8);
  }
  #pragma unroll
  for (int idx = tid; idx < kPtH * kC; idx += kThreads) {
    const int k = idx / kC, n8 = idx & (kC - 1);
    cp_async_16b(smem_u32(&sW2[swz_c<kC>(k, n8)]), w2_4 + k * kC + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  float acc_dxn[8][4];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc_dxn[j][0] = acc_dxn[j][1] = acc_dxn[j][2] = acc_dxn[j][3] = 0.0f;

  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const int h0 = half * kCt;
    float acc_dh[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc_dh[j][0] = acc_dh[j][1] = acc_dh[j][2] = acc_dh[j][3] = 0.0f;
    #pragma unroll 1
    for (int k16 = 0; k16 < 4; ++k16) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sDY[swz_c<kC>(wid * 16 + lm_r, k16 * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bp[4];
        ldmatrix_x4(bp, smem_u32(&sW2[swz_c<kC>(h0 + np * 16 + bt_n, k16 * 2 + bt_k8)]));
        mma_m16n8k16(acc_dh[np * 2 + 0], af, bp[0], bp[1]);
        mma_m16n8k16(acc_dh[np * 2 + 1], af, bp[2], bp[3]);
      }
    }

    uint32_t dh_bf[4][4];
    const uint32_t* mlo_p = vlo ? (relu_mask_u32 + rlo * kPtMaskWords + half * 2) : nullptr;
    const uint32_t* mhi_p = vhi ? (relu_mask_u32 + rhi * kPtMaskWords + half * 2) : nullptr;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int wi = j >> 2, sh = (j & 3) * 8 + 2 * t;
      const uint32_t ml = mlo_p ? __ldg(mlo_p + wi) : 0u;
      const uint32_t mh = mhi_p ? __ldg(mhi_p + wi) : 0u;
      const float d0 = ((ml >> sh) & 1u) ? round_bf16(acc_dh[j][0]) : 0.0f;
      const float d1 = ((ml >> (sh + 1)) & 1u) ? round_bf16(acc_dh[j][1]) : 0.0f;
      const float d2 = ((mh >> sh) & 1u) ? round_bf16(acc_dh[j][2]) : 0.0f;
      const float d3 = ((mh >> (sh + 1)) & 1u) ? round_bf16(acc_dh[j][3]) : 0.0f;
      const int kt = j >> 1;
      if ((j & 1) == 0) {
        dh_bf[kt][0] = pack_bf16x2(d0, d1);
        dh_bf[kt][1] = pack_bf16x2(d2, d3);
      } else {
        dh_bf[kt][2] = pack_bf16x2(d0, d1);
        dh_bf[kt][3] = pack_bf16x2(d2, d3);
      }
    }
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int wh8 = half * 8 + kt * 2 + bt_k8;
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bp[4];
        ldmatrix_x4(bp, smem_u32(&sW1[swz_c<kH8>(np * 16 + bt_n, wh8)]));
        mma_m16n8k16(acc_dxn[np * 2 + 0], dh_bf[kt], bp[0], bp[1]);
        mma_m16n8k16(acc_dxn[np * 2 + 1], dh_bf[kt], bp[2], bp[3]);
      }
    }
  }

  __syncthreads();
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    *(reinterpret_cast<uint32_t*>(&sDY[swz_c<kC>(rlo_l, j)]) + t) = pack_bf16x2(acc_dxn[j][0], acc_dxn[j][1]);
    *(reinterpret_cast<uint32_t*>(&sDY[swz_c<kC>(rhi_l, j)]) + t) = pack_bf16x2(acc_dxn[j][2], acc_dxn[j][3]);
  }
  __syncthreads();
  warp_ln64_bwd_store(
      sDY, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
      z_in, st_in_r, ln_s, eps, dy_in, ADD_RES, ADD_DZ, dz_in_out);
}

// ===========================================================================
// 13. C=64 LayerNorm + TemplateEmbedding Tail (mean -> relu -> Linear 64->128)
//     & Empty-Extra-MSA exact OPM (output_b / bf16(1e-3)) residual helpers
// ===========================================================================
__global__ void __launch_bounds__(256) c64_ln_fwd_kernel(
    const bf* __restrict__ x_in,
    bf* __restrict__ y_out,
    float* __restrict__ st_out,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int64_t T,
    int L,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 64 + (threadIdx.x >> 2);
  const int t = threadIdx.x & 3;
  if (row >= T) return;
  const bool valid = phys_live_row(row, T, L, seq_mask);
  uint4 v0 = valid ? __ldg(reinterpret_cast<const uint4*>(x_in + row * kCt) + t) : make_uint4(0u, 0u, 0u, 0u);
  uint4 v1 = valid ? __ldg(reinterpret_cast<const uint4*>(x_in + row * kCt) + t + 4) : make_uint4(0u, 0u, 0u, 0u);
  float s = bf16_lo(v0.x) + bf16_hi(v0.x) + bf16_lo(v0.y) + bf16_hi(v0.y)
          + bf16_lo(v0.z) + bf16_hi(v0.z) + bf16_lo(v0.w) + bf16_hi(v0.w)
          + bf16_lo(v1.x) + bf16_hi(v1.x) + bf16_lo(v1.y) + bf16_hi(v1.y)
          + bf16_lo(v1.z) + bf16_hi(v1.z) + bf16_lo(v1.w) + bf16_hi(v1.w);
  const float mean = valid ? (shfl_sum4(s) * kInv64) : 0.0f;
  const uint32_t ps[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  float var = 0.0f;
  #pragma unroll
  for (int p = 0; p < 8; ++p) {
    const float d0 = bf16_lo(ps[p]) - mean, d1 = bf16_hi(ps[p]) - mean;
    var += d0 * d0 + d1 * d1;
  }
  const float rstd = valid ? rsqrtf(shfl_sum4(var) * kInv64 + eps) : 0.0f;
  if (t == 0 && st_out) {
    *reinterpret_cast<float2*>(st_out + row * 2) = valid ? make_float2(mean, rstd) : make_float2(0.0f, 0.0f);
  }
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma) + c8 * 2);
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma) + c8 * 2 + 1);
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(beta) + c8 * 2);
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(beta) + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const float bv[8] = {round_bf16(b0.x), round_bf16(b0.y), round_bf16(b0.z), round_bf16(b0.w),
                         round_bf16(b1.x), round_bf16(b1.y), round_bf16(b1.z), round_bf16(b1.w)};
    uint32_t out[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      out[p] = pack_bf16x2(
          valid ? ((bf16_lo(ps[u * 4 + p]) - mean) * rstd * gv[2 * p] + bv[2 * p]) : 0.0f,
          valid ? ((bf16_hi(ps[u * 4 + p]) - mean) * rstd * gv[2 * p + 1] + bv[2 * p + 1]) : 0.0f);
    }
    *(reinterpret_cast<uint4*>(y_out + row * kCt) + c8) = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

__global__ void __launch_bounds__(256) c64_ln_bwd_kernel(
    const bf* __restrict__ x_in,
    const bf* __restrict__ dy_in,
    const float* __restrict__ st_in,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ gamma,
    bf* __restrict__ dx_out,
    int64_t T,
    int L) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 64 + (threadIdx.x >> 2);
  const int t = threadIdx.x & 3;
  if (row >= T) return;
  const bool valid = phys_live_row(row, T, L, seq_mask);
  const float2 st = valid ? __ldg(reinterpret_cast<const float2*>(st_in + row * 2)) : make_float2(0.0f, 0.0f);
  float c1 = 0.0f, c2 = 0.0f;
  uint4 xv[2], dv[2];
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    xv[u] = valid ? __ldg(reinterpret_cast<const uint4*>(x_in + row * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    dv[u] = valid ? __ldg(reinterpret_cast<const uint4*>(dy_in + row * kCt) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma) + c8 * 2);
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma) + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const uint32_t xp[4] = {xv[u].x, xv[u].y, xv[u].z, xv[u].w};
    const uint32_t dp[4] = {dv[u].x, dv[u].y, dv[u].z, dv[u].w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float dxn0 = bf16_lo(dp[p]) * gv[2 * p], dxn1 = bf16_hi(dp[p]) * gv[2 * p + 1];
      c1 += dxn0 + dxn1;
      c2 += dxn0 * (bf16_lo(xp[p]) - st.x) * st.y + dxn1 * (bf16_hi(xp[p]) - st.x) * st.y;
    }
  }
  c1 = shfl_sum4(c1) * kInv64;
  c2 = shfl_sum4(c2) * kInv64;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma) + c8 * 2);
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma) + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const uint32_t xp[4] = {xv[u].x, xv[u].y, xv[u].z, xv[u].w};
    const uint32_t dp[4] = {dv[u].x, dv[u].y, dv[u].z, dv[u].w};
    uint32_t out[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      out[p] = pack_bf16x2(
          valid ? (bf16_lo(dp[p]) * gv[2 * p] - c1 - (bf16_lo(xp[p]) - st.x) * st.y * c2) * st.y : 0.0f,
          valid ? (bf16_hi(dp[p]) * gv[2 * p + 1] - c1 - (bf16_hi(xp[p]) - st.x) * st.y * c2) * st.y : 0.0f);
    }
    *(reinterpret_cast<uint4*>(dx_out + row * kCt) + c8) = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

// Empty-Extra-MSA exact OPM bias residual: z_out = valid ? bf16(z_in + bf16(bf16(out_b) / bf16(1e-3))) : 0.
// Matches modules.py:1928-1945 (0 ULP when extra_msa_mask is BF16; pass opm_denom_f32=1e-3 for FP32).
__global__ void __launch_bounds__(256) c128_add_opm_bias_kernel(
    const bf* __restrict__ z_in,
    const float* __restrict__ opm_out_b_f32,  // [128] F32 from OpmSublayerLayout::kOutB
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ extra_msa_mask,  // optional: if non-null, checks == 0 on device!
    uint32_t* __restrict__ dev_err_flag,         // optional 4B flag set to 1 if any extra_msa_mask != 0
    bf* __restrict__ z_out,
    int64_t T,
    int L,
    int N_extra,
    int use_bf16_denom) {
  if (extra_msa_mask != nullptr && dev_err_flag != nullptr) {
    const int64_t mn = static_cast<int64_t>(N_extra) * L;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < mn; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      if (extra_msa_mask[idx] != 0) {
        atomicOr(dev_err_flag, 1u);
        break;
      }
    }
  }
  const float denom = use_bf16_denom ? round_bf16(1e-3f) : 1e-3f;
  // Each thread processes 8 bf16 elements (one uint4).
  const int64_t total_u4 = T * 16;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_u4; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t row = idx >> 4;
    const int c8 = static_cast<int>(idx & 15);
    const bool valid = phys_live_row(row, T, L, seq_mask);
    if (!valid) {
      reinterpret_cast<uint4*>(z_out)[idx] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4 zv = __ldg(reinterpret_cast<const uint4*>(z_in) + idx);
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(opm_out_b_f32) + c8 * 2);
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(opm_out_b_f32) + c8 * 2 + 1);
    const float bv[8] = {
        round_bf16(round_bf16(b0.x) / denom), round_bf16(round_bf16(b0.y) / denom),
        round_bf16(round_bf16(b0.z) / denom), round_bf16(round_bf16(b0.w) / denom),
        round_bf16(round_bf16(b1.x) / denom), round_bf16(round_bf16(b1.y) / denom),
        round_bf16(round_bf16(b1.z) / denom), round_bf16(round_bf16(b1.w) / denom)};
    const uint32_t zp[4] = {zv.x, zv.y, zv.z, zv.w};
    uint32_t out[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      out[p] = pack_bf16x2(bf16_lo(zp[p]) + bv[2 * p], bf16_hi(zp[p]) + bv[2 * p + 1]);
    }
    reinterpret_cast<uint4*>(z_out)[idx] = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

__global__ void __launch_bounds__(256) c128_pad_pair_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst,
    const uint8_t* __restrict__ seq_mask, int L, int Lp) {
  const int64_t total = static_cast<int64_t>(Lp) * Lp;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * 256) {
    const int i = static_cast<int>(idx / Lp);
    const int j = static_cast<int>(idx - static_cast<int64_t>(i) * Lp);
    const bool ok = (i < L && j < L) && phys_live_ij(i, j, L, seq_mask);
    uint4* dp = reinterpret_cast<uint4*>(dst + idx * kCz);
    if (ok) {
      const uint4* sp = reinterpret_cast<const uint4*>(src + (static_cast<int64_t>(i) * L + j) * kCz);
      #pragma unroll
      for (int c = 0; c < 16; ++c) dp[c] = sp[c];
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int c = 0; c < 16; ++c) dp[c] = z;
    }
  }
}

__global__ void __launch_bounds__(256) c128_unpad_pair_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst,
    const uint8_t* __restrict__ seq_mask, int L, int Lp) {
  const int64_t total = static_cast<int64_t>(L) * L;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * 256) {
    const int i = static_cast<int>(idx / L);
    const int j = static_cast<int>(idx - static_cast<int64_t>(i) * L);
    const bool ok = phys_live_ij(i, j, L, seq_mask);
    uint4* dp = reinterpret_cast<uint4*>(dst + idx * kCz);
    if (ok) {
      const uint4* sp = reinterpret_cast<const uint4*>(src + (static_cast<int64_t>(i) * Lp + j) * kCz);
      #pragma unroll
      for (int c = 0; c < 16; ++c) dp[c] = sp[c];
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int c = 0; c < 16; ++c) dp[c] = z;
    }
  }
}

__global__ void __launch_bounds__(256) c128_pad_mask_keep_kernel(
    const uint8_t* __restrict__ mask_in, uint8_t* __restrict__ mask_out,
    const uint8_t* __restrict__ keep_in, uint8_t* __restrict__ keep_out,
    int L, int Lp) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < Lp) {
    if (mask_out) mask_out[i] = (i < L && mask_in) ? mask_in[i] : 0u;
    if (keep_out) {
      for (int c = 0; c < kCz; ++c) {
        keep_out[static_cast<int64_t>(i) * kCz + c] =
            (i < L && keep_in) ? keep_in[static_cast<int64_t>(i) * kCz + c] : 0u;
      }
    }
  }
}

__global__ void __launch_bounds__(256) c128_check_empty_mask_kernel(
    const uint8_t* __restrict__ extra_msa_mask,
    uint32_t* __restrict__ dev_err_flag,
    int64_t total_bytes) {
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_bytes; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (extra_msa_mask[idx] != 0) {
      atomicOr(dev_err_flag, 1u);
      break;
    }
  }
}

// Capture-safe output/tape containment gate: zeros buf whenever *dev_err_flag != 0.
__global__ void __launch_bounds__(256) c128_gate_on_flag_kernel(
    uint8_t* __restrict__ buf,
    uint64_t bytes,
    const uint32_t* __restrict__ dev_err_flag) {
  if (__ldg(dev_err_flag) == 0u) return;
  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  const bool u4_ok = ((reinterpret_cast<uintptr_t>(buf) & 15ULL) == 0ULL);
  const uint64_t n16 = u4_ok ? (bytes >> 4) : 0ULL;
  if (u4_ok) {
    uint4* p = reinterpret_cast<uint4*>(buf);
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (uint64_t i = tid; i < n16; i += stride) p[i] = z;
  }
  for (uint64_t i = (n16 << 4) + tid; i < bytes; i += stride) buf[i] = 0u;
}

// Capture-safe conditional BF16 accumulation for add_dz=1: skips write completely if *dev_err_flag != 0.
__global__ void __launch_bounds__(256) c128_cond_accum_bf16_kernel(
    bf* __restrict__ dst,
    const bf* __restrict__ src,
    const uint32_t* __restrict__ dev_err_flag,
    int64_t total_elems) {
  if (dev_err_flag != nullptr && __ldg(dev_err_flag) != 0u) return;
  const int64_t total_u4 = total_elems >> 3;
  const bool u4_ok = (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15ULL) == 0ULL);
  if (u4_ok) {
    uint4* dp = reinterpret_cast<uint4*>(dst);
    const uint4* sp = reinterpret_cast<const uint4*>(src);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_u4; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      const uint4 dv = dp[idx];
      const uint4 sv = __ldg(sp + idx);
      const uint32_t dwords[4] = {dv.x, dv.y, dv.z, dv.w};
      const uint32_t swords[4] = {sv.x, sv.y, sv.z, sv.w};
      uint32_t out[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        out[p] = pack_bf16x2(bf16_lo(dwords[p]) + bf16_lo(swords[p]),
                             bf16_hi(dwords[p]) + bf16_hi(swords[p]));
      }
      dp[idx] = make_uint4(out[0], out[1], out[2], out[3]);
    }
  }
  const int64_t tail_start = u4_ok ? (total_u4 << 3) : 0;
  for (int64_t i = tail_start + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total_elems; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
  }
}

// Sanitize saved TriMul planes[2, 64, T] on BOTH physical and logical dead rows before cuBLAS bwd.
__global__ void __launch_bounds__(256) tm64_sanitize_planes_kernel(
    const bf* __restrict__ src,
    bf* __restrict__ dst,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    int64_t T,
    int L) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (r >= T) return;
  const bool ok = logic_live_row(r, T, L, seq_mask, pair_mask_2d);
  const int c_start = blockIdx.y * 8;
  const bf z = __float2bfloat16_rn(0.0f);
  #pragma unroll
  for (int dc = 0; dc < 8; ++dc) {
    const int64_t off = static_cast<int64_t>(c_start + dc) * T + r;
    dst[off] = ok ? __ldg(src + off) : z;
  }
}

// Masked C=64 BF16 copy for template entry checkpoints (prevents NaNs on dead tape rows).
__global__ void __launch_bounds__(256) c64_masked_copy_kernel(
    const bf* __restrict__ src,
    bf* __restrict__ dst,
    const uint8_t* __restrict__ seq_mask,
    int64_t T,
    int L) {
  const int64_t total_u4 = T * 8;
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total_u4; idx += static_cast<int64_t>(gridDim.x) * 256) {
    const int64_t row = idx >> 3;
    reinterpret_cast<uint4*>(dst)[idx] = phys_live_row(row, T, L, seq_mask)
        ? __ldg(reinterpret_cast<const uint4*>(src) + idx) : z;
  }
}

__global__ void __launch_bounds__(256) c64_avg_relu_kernel(
    const bf* __restrict__ summed_in,
    bf* __restrict__ avg_relu_out,
    const uint8_t* __restrict__ seq_mask,
    int64_t T,
    int L,
    float inv_ntmpl) {
  const int64_t total_u4 = T * 8;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total_u4; idx += static_cast<int64_t>(gridDim.x) * 256) {
    const int64_t row = idx >> 3;
    if (!phys_live_row(row, T, L, seq_mask)) {
      reinterpret_cast<uint4*>(avg_relu_out)[idx] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(summed_in) + idx);
    const uint32_t vp[4] = {v.x, v.y, v.z, v.w};
    uint32_t op[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float a = round_bf16(bf16_lo(vp[p]) * inv_ntmpl);
      const float b = round_bf16(bf16_hi(vp[p]) * inv_ntmpl);
      op[p] = pack_bf16x2(a > 0.0f ? a : 0.0f, b > 0.0f ? b : 0.0f);
    }
    reinterpret_cast<uint4*>(avg_relu_out)[idx] = make_uint4(op[0], op[1], op[2], op[3]);
  }
}

__global__ void __launch_bounds__(256) c64_avg_relu_bwd_kernel(
    const bf* __restrict__ summed_in,
    const bf* __restrict__ d_relu_in,
    bf* __restrict__ d_tmpl_out,
    const uint8_t* __restrict__ seq_mask,
    int64_t T,
    int L,
    float inv_ntmpl) {
  const int64_t total_u4 = T * 8;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total_u4; idx += static_cast<int64_t>(gridDim.x) * 256) {
    const int64_t row = idx >> 3;
    if (!phys_live_row(row, T, L, seq_mask)) {
      reinterpret_cast<uint4*>(d_tmpl_out)[idx] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(summed_in) + idx);
    const uint4 dv = __ldg(reinterpret_cast<const uint4*>(d_relu_in) + idx);
    const uint32_t sp[4] = {sv.x, sv.y, sv.z, sv.w};
    const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    uint32_t op[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float a = round_bf16(bf16_lo(sp[p]) * inv_ntmpl);
      const float b = round_bf16(bf16_hi(sp[p]) * inv_ntmpl);
      op[p] = pack_bf16x2(
          a > 0.0f ? round_bf16(bf16_lo(dp[p]) * inv_ntmpl) : 0.0f,
          b > 0.0f ? round_bf16(bf16_hi(dp[p]) * inv_ntmpl) : 0.0f);
    }
    reinterpret_cast<uint4*>(d_tmpl_out)[idx] = make_uint4(op[0], op[1], op[2], op[3]);
  }
}

__global__ void __launch_bounds__(256) c64_add_bf16_kernel(
    const bf* a, const bf* b, bf* out,
    const uint8_t* __restrict__ seq_mask, int64_t T, int L) {
  const int64_t total_u4 = T * 8;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total_u4; idx += static_cast<int64_t>(gridDim.x) * 256) {
    const int64_t row = idx >> 3;
    if (!phys_live_row(row, T, L, seq_mask)) {
      reinterpret_cast<uint4*>(out)[idx] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const uint4 av = __ldg(reinterpret_cast<const uint4*>(a) + idx);
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b) + idx);
    const uint32_t ap[4] = {av.x, av.y, av.z, av.w};
    const uint32_t bp[4] = {bv.x, bv.y, bv.z, bv.w};
    uint32_t op[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      op[p] = pack_bf16x2(bf16_lo(ap[p]) + bf16_lo(bp[p]), bf16_hi(ap[p]) + bf16_hi(bp[p]));
    }
    reinterpret_cast<uint4*>(out)[idx] = make_uint4(op[0], op[1], op[2], op[3]);
  }
}

__global__ void __launch_bounds__(256) c64_bias_add_mask_kernel(
    const bf* __restrict__ x_in, const float* __restrict__ bias_f32,
    bf* __restrict__ out, const uint8_t* __restrict__ seq_mask, int64_t T, int L) {
  const int64_t total_u4 = T * 16;  // C=128 output
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total_u4; idx += static_cast<int64_t>(gridDim.x) * 256) {
    const int64_t row = idx >> 4;
    if (!phys_live_row(row, T, L, seq_mask)) {
      reinterpret_cast<uint4*>(out)[idx] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    const int c8 = static_cast<int>(idx & 15);
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_in) + idx);
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(bias_f32) + c8 * 2);
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(bias_f32) + c8 * 2 + 1);
    const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    uint32_t op[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      op[p] = pack_bf16x2(bf16_lo(xp[p]) + round_bf16(bv[2 * p]),
                          bf16_hi(xp[p]) + round_bf16(bv[2 * p + 1]));
    }
    reinterpret_cast<uint4*>(out)[idx] = make_uint4(op[0], op[1], op[2], op[3]);
  }
}

// ===========================================================================
// 14. W4-4 Optimized v2 C=64 TemplatePairStack Kernels:
//     - 256 threads (8 warps, BM=64): parallel P/G & half=0/1, ~2x lower regs
//     - Vectorized uint4 (16B) SMEM transpose loads/stores on [64, T] planes
//     - Coalesced uint4 loads/stores on [T, 64] and [T, 256] tensors
//     - 4-head-cooperative TriAttn (100% 128B cache-line coalescing on [T,256])
//     - ldmatrix_x4_trans bias loading in TriAttn dK/dV (0 scalar b16 loads!)
//     - Multi-triangle NB bias reuse + NBx fewer red_add_f32 atomics in dQ
//     - Batched N_tmpl (in-CTA weight-reusing loop or grid.y/grid.z)
//     - Fused single-launch Tail (masked_copy + LN64 + sum + avg + ReLU)
// ===========================================================================

T64_DI void stage_row_live_mask(
    uint8_t* s_vrow, int64_t row_base, int64_t T, int L,
    const uint8_t* __restrict__ seq_mask, int tid) {
  if (tid < 64) {
    s_vrow[tid] = phys_live_row(row_base + tid, T, L, seq_mask) ? 1u : 0u;
  }
}

// Coalesced uint4 load from plane-major [64, T] into swizzled row-major sDst[64, 64].
// sDst has 64 * 8 uint4 (8 KiB). s_vrow[64] must be populated and synced beforehand.
T64_DI void load_plane_to_smem_64x64(
    uint4* sDst, const bf* __restrict__ plane_base,
    int64_t row_base, int64_t T, const uint8_t* s_vrow, bool align_t, int tid, int nthreads) {
  constexpr int kC = 8;
  if (align_t) {
    const uint4* p4 = reinterpret_cast<const uint4*>(plane_base + row_base);
    const int64_t T8 = T >> 3;
    for (int idx = tid; idx < 64 * 8; idx += nthreads) {
      const int c = idx >> 3;
      const int r8 = idx & 7;
      const uint4 v = __ldg(p4 + static_cast<int64_t>(c) * T8 + r8);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      const int r0 = r8 << 3;
      const int c_hi = c >> 3;
      const int c_lo = c & 7;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int ra = r0 + p * 2;
        const int rb = ra + 1;
        const uint16_t lo = s_vrow[ra] ? static_cast<uint16_t>(w[p] & 0xffffu) : 0u;
        const uint16_t hi = s_vrow[rb] ? static_cast<uint16_t>(w[p] >> 16) : 0u;
        reinterpret_cast<uint16_t*>(&sDst[swz_c<kC>(ra, c_hi)])[c_lo] = lo;
        reinterpret_cast<uint16_t*>(&sDst[swz_c<kC>(rb, c_hi)])[c_lo] = hi;
      }
    }
  } else {
    for (int idx = tid; idx < 64 * 64; idx += nthreads) {
      const int c = idx >> 6;
      const int r = idx & 63;
      const bool ok = (s_vrow[r] != 0u);
      const uint16_t v = ok
          ? __bfloat16_as_ushort(__ldg(plane_base + static_cast<int64_t>(c) * T + row_base + r))
          : 0u;
      reinterpret_cast<uint16_t*>(&sDst[swz_c<kC>(r, c >> 3)])[c & 7] = v;
    }
  }
}

// Coalesced uint4 store from transposed sSrc[64(col), 8(r8)] (swizzled) to plane-major [64, T].
T64_DI void store_smem_trans_to_plane_64x64(
    bf* __restrict__ plane_base, const uint4* sSrc,
    int64_t row_base, int64_t T, bool align_t, int tid, int nthreads) {
  constexpr int kC = 8;
  if (align_t) {
    uint4* p4 = reinterpret_cast<uint4*>(plane_base + row_base);
    const int64_t T8 = T >> 3;
    for (int idx = tid; idx < 64 * 8; idx += nthreads) {
      const int c = idx >> 3;
      const int r8 = idx & 7;
      p4[static_cast<int64_t>(c) * T8 + r8] = sSrc[swz_c<kC>(c, r8)];
    }
  } else {
    for (int idx = tid; idx < 64 * 64; idx += nthreads) {
      const int c = idx >> 6;
      const int r = idx & 63;
      if (row_base + r < T) {
        const uint16_t v = reinterpret_cast<const uint16_t*>(&sSrc[swz_c<kC>(c, r >> 3)])[r & 7];
        plane_base[static_cast<int64_t>(c) * T + row_base + r] = __ushort_as_bfloat16(v);
      }
    }
  }
}

// Coalesced uint4 store from row-major swizzled sSrc[64, 64] to [T, stride_bf] at col_off.
T64_DI void store_smem_row_to_gmem_u4(
    bf* __restrict__ dst, int dst_row_stride_bf, int col_off,
    const uint4* sSrc, int64_t row_base, int64_t T, const uint8_t* s_vrow,
    int tid, int nthreads) {
  constexpr int kC = 8;
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int idx = tid; idx < 64 * 8; idx += nthreads) {
    const int r = idx >> 3;
    const int c8 = idx & 7;
    const int64_t rg = row_base + r;
    if (rg < T) {
      *(reinterpret_cast<uint4*>(dst + rg * dst_row_stride_bf + col_off) + c8) =
          s_vrow[r] ? sSrc[swz_c<kC>(r, c8)] : z;
    }
  }
}

// ---------------------------------------------------------------------------
// 14a. tm64_k1_fwd_v2_kernel (256 thr, BM=64, 32 KiB SMEM, weight-reusing ti loop)
//      warps 0..3 compute P = Xn @ W_p; warps 4..7 compute G = Xn @ W_g simultaneously!
//      Coalesced uint4 SMEM-transposed stores to planes[2, 64, T].
// ---------------------------------------------------------------------------
template <bool WRITE_ST>
__global__ void __launch_bounds__(256, 3) tm64_k1_fwd_v2_kernel(
    const bf* __restrict__ z_in_base,
    int64_t z_in_stride_bf,
    bf* __restrict__ planes_base,
    int64_t planes_b_stride_bf,
    int64_t planes_t_stride_bf,
    float* __restrict__ st_in_base,
    int64_t st_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_o,
    const bf* __restrict__ w_proj,
    const float* __restrict__ b_proj,
    const bf* __restrict__ w_gate,
    const float* __restrict__ b_gate,
    int64_t T,
    int L,
    int N_tmpl,
    float eps) {
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sX = smem;               // 64 * 8 (8 KiB)
  uint4* sWp = sX + 64 * kC;      // 64 * 8 (8 KiB)
  uint4* sWg = sWp + 64 * kC;     // 64 * 8 (8 KiB)
  uint4* sOut = sWg + 64 * kC;    // 64 * 8 (8 KiB)

  __shared__ uint8_t s_vrow[64];
  __shared__ uint8_t s_mrow[64];
  __shared__ float s_ln_g[64];
  __shared__ float s_ln_b[64];
  __shared__ float s_bp[64];
  __shared__ float s_bg[64];
  // Use sOut as scratch [64][64] bf16: warps 0..3 write P, warps 4..7 write G into sG_tmp?
  // Wait: put P into sP_reg? No, sOut holds P (half warps 0..3) and G goes to sP_bf?
  // Better: warps 0..3 write P to sOut, wait, warps 4..7 need sOut too -> use sX after MMA!
  // After MMA finishes, sX is DEAD (for current ti). So warps 0..3 write P -> sX, warps 4..7 write G -> sOut!

  const int tid = threadIdx.x;
  const int wid = tid >> 5;       // 0..7
  const int w_sub = wid & 3;      // 0..3 (row tile M=16)
  const int is_gate = wid >> 2;   // 0 = P, 1 = G
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const bool align_t = ((T & 7LL) == 0LL) && (row_base + 64 <= T);

  if (tid < 64) {
    const int64_t rg = row_base + tid;
    const bool vl = phys_live_row(rg, T, L, seq_mask);
    s_vrow[tid] = vl ? 1u : 0u;
    s_mrow[tid] = (vl && (!pair_mask_2d || pair_mask_2d[rg] != 0u)) ? 1u : 0u;
    s_ln_g[tid] = round_bf16(__ldg(ln_s + tid));
    s_ln_b[tid] = round_bf16(__ldg(ln_o + tid));
  }
  const uint4* wp4 = reinterpret_cast<const uint4*>(w_proj);
  const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate);

  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const int c0 = half * 64;
    const int n8_off = half * kC;
    if (tid < 64) {
      s_bp[tid] = round_bf16(__ldg(b_proj + c0 + tid));
      s_bg[tid] = round_bf16(__ldg(b_gate + c0 + tid));
    }
    #pragma unroll
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int k = idx >> 3, n8 = idx & 7;
      cp_async_16b(smem_u32(&sWp[swz_c<kC>(k, n8)]), wp4 + k * 16 + n8_off + n8);
      cp_async_16b(smem_u32(&sWg[swz_c<kC>(k, n8)]), wg4 + k * 16 + n8_off + n8);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    for (int ti = 0; ti < N_tmpl; ++ti) {
      const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_stride_bf;
      bf* plane_out = planes_base + static_cast<int64_t>(ti) * planes_t_stride_bf
                    + static_cast<int64_t>(half) * planes_b_stride_bf;
      float* st_out = (WRITE_ST && st_in_base && half == 0)
                          ? (st_in_base + static_cast<int64_t>(ti) * st_t_stride_f32)
                          : nullptr;

      for (int idx = tid; idx < 64 * kC; idx += 256) {
        const int r = idx >> 3, c8 = idx & 7;
        const bool ok = (s_vrow[r] != 0u);
        cp_async_16b_z(smem_u32(&sX[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(z_in + (ok ? (row_base + r) : 0) * 64) + c8, ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

      // warps 0..3 execute LN64 on rows 0..63 in-place using cached s_ln_g/s_ln_b.
      if (is_gate == 0) {
        const bool vlo = (s_vrow[rlo_l] != 0u);
        const bool vhi = (s_vrow[rhi_l] != 0u);
        uint4 vlo_r[2], vhi_r[2];
        float sum_lo = 0.0f, sum_hi = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int c8 = u * 4 + t;
          vlo_r[u] = sX[swz_c<kC>(rlo_l, c8)];
          vhi_r[u] = sX[swz_c<kC>(rhi_l, c8)];
          sum_lo += bf16_lo(vlo_r[u].x) + bf16_hi(vlo_r[u].x) + bf16_lo(vlo_r[u].y) + bf16_hi(vlo_r[u].y)
                  + bf16_lo(vlo_r[u].z) + bf16_hi(vlo_r[u].z) + bf16_lo(vlo_r[u].w) + bf16_hi(vlo_r[u].w);
          sum_hi += bf16_lo(vhi_r[u].x) + bf16_hi(vhi_r[u].x) + bf16_lo(vhi_r[u].y) + bf16_hi(vhi_r[u].y)
                  + bf16_lo(vhi_r[u].z) + bf16_hi(vhi_r[u].z) + bf16_lo(vhi_r[u].w) + bf16_hi(vhi_r[u].w);
        }
        const float mean_lo = vlo ? (shfl_sum4(sum_lo) * kInv64) : 0.0f;
        const float mean_hi = vhi ? (shfl_sum4(sum_hi) * kInv64) : 0.0f;
        float var_lo = 0.0f, var_hi = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const uint32_t pl[4] = {vlo_r[u].x, vlo_r[u].y, vlo_r[u].z, vlo_r[u].w};
          const uint32_t ph[4] = {vhi_r[u].x, vhi_r[u].y, vhi_r[u].z, vhi_r[u].w};
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float dl0 = bf16_lo(pl[p]) - mean_lo, dl1 = bf16_hi(pl[p]) - mean_lo;
            const float dh0 = bf16_lo(ph[p]) - mean_hi, dh1 = bf16_hi(ph[p]) - mean_hi;
            var_lo += dl0 * dl0 + dl1 * dl1;
            var_hi += dh0 * dh0 + dh1 * dh1;
          }
        }
        const float rstd_lo = vlo ? rsqrtf(shfl_sum4(var_lo) * kInv64 + eps) : 0.0f;
        const float rstd_hi = vhi ? rsqrtf(shfl_sum4(var_hi) * kInv64 + eps) : 0.0f;
        if constexpr (WRITE_ST) {
          if (t == 0 && st_out != nullptr) {
            if (rlo < T) *reinterpret_cast<float2*>(st_out + rlo * 2) = vlo ? make_float2(mean_lo, rstd_lo) : make_float2(0.f, 0.f);
            if (rhi < T) *reinterpret_cast<float2*>(st_out + rhi * 2) = vhi ? make_float2(mean_hi, rstd_hi) : make_float2(0.f, 0.f);
          }
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int c8 = u * 4 + t;
          const int ch = c8 * 8;
          const uint32_t pl[4] = {vlo_r[u].x, vlo_r[u].y, vlo_r[u].z, vlo_r[u].w};
          const uint32_t ph[4] = {vhi_r[u].x, vhi_r[u].y, vhi_r[u].z, vhi_r[u].w};
          uint32_t ol[4], oh[4];
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float gv0 = s_ln_g[ch + 2 * p], gv1 = s_ln_g[ch + 2 * p + 1];
            const float bv0 = s_ln_b[ch + 2 * p], bv1 = s_ln_b[ch + 2 * p + 1];
            ol[p] = pack_bf16x2(vlo ? ((bf16_lo(pl[p]) - mean_lo) * rstd_lo * gv0 + bv0) : 0.f,
                                vlo ? ((bf16_hi(pl[p]) - mean_lo) * rstd_lo * gv1 + bv1) : 0.f);
            oh[p] = pack_bf16x2(vhi ? ((bf16_lo(ph[p]) - mean_hi) * rstd_hi * gv0 + bv0) : 0.f,
                                vhi ? ((bf16_hi(ph[p]) - mean_hi) * rstd_hi * gv1 + bv1) : 0.f);
          }
          sX[swz_c<kC>(rlo_l, c8)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
          sX[swz_c<kC>(rhi_l, c8)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
        }
      }
      __syncthreads();

      // Parallel GEMMs: warps 0..3 compute P, warps 4..7 compute G!
      float acc[8][4];
      warp_gemm_64k_nt_x<64>(acc, sX, w_sub * 16, is_gate ? sWg : sWp, lane);
      __syncthreads();  // sX now dead!

      // Stage P into sX and sigmoid(G) into sOut (row-major [64, 64] swizzled).
      uint4* sDst = is_gate ? sOut : sX;
      const float* bias_s = is_gate ? s_bg : s_bp;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = j * 8 + 2 * t;
        const float b0 = bias_s[col], b1 = bias_s[col + 1];
        float v0 = round_bf16(round_bf16(acc[j][0]) + b0);
        float v1 = round_bf16(round_bf16(acc[j][1]) + b1);
        float v2 = round_bf16(round_bf16(acc[j][2]) + b0);
        float v3 = round_bf16(round_bf16(acc[j][3]) + b1);
        if (is_gate) {
          v0 = round_bf16(fast_sigf(v0));
          v1 = round_bf16(fast_sigf(v1));
          v2 = round_bf16(fast_sigf(v2));
          v3 = round_bf16(fast_sigf(v3));
        }
        *(reinterpret_cast<uint32_t*>(&sDst[swz_c<kC>(rlo_l, j)]) + t) = pack_bf16x2(v0, v1);
        *(reinterpret_cast<uint32_t*>(&sDst[swz_c<kC>(rhi_l, j)]) + t) = pack_bf16x2(v2, v3);
      }
      __syncthreads();

      // Fuse mask_2d * P * sig(G) in transposed SMEM layout inside sOut (Wait: read sX & sOut first!).
      uint16_t tr_vals[16];
      const int idx_base = tid;
      #pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int idx = idx_base + step * 256;  // 0..511 uint4s
        const int r = idx >> 3, c8 = idx & 7;
        const bool mk = (s_mrow[r] != 0u);
        const uint4 pv = sX[swz_c<kC>(r, c8)];
        const uint4 gv = sOut[swz_c<kC>(r, c8)];
        const uint32_t pp[4] = {pv.x, pv.y, pv.z, pv.w};
        const uint32_t gp[4] = {gv.x, gv.y, gv.z, gv.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          tr_vals[step * 8 + 2 * p + 0] = __bfloat16_as_ushort(__float2bfloat16_rn(mk ? (bf16_lo(pp[p]) * bf16_lo(gp[p])) : 0.f));
          tr_vals[step * 8 + 2 * p + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(mk ? (bf16_hi(pp[p]) * bf16_hi(gp[p])) : 0.f));
        }
      }
      __syncthreads();
      #pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int idx = idx_base + step * 256;
        const int r = idx >> 3, c8 = idx & 7;
        const int r_hi = r >> 3, r_lo = r & 7;
        const int c0_l = c8 << 3;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          reinterpret_cast<uint16_t*>(&sOut[swz_c<kC>(c0_l + k, r_hi)])[r_lo] = tr_vals[step * 8 + k];
        }
      }
      __syncthreads();

      store_smem_trans_to_plane_64x64(plane_out, sOut, row_base, T, align_t, tid, 256);
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// 14b. tm64_k3_fwd_v2_kernel (256 thr, BM=64, 32 KiB SMEM, weight-reusing ti loop)
//      Vectorized uint4 SMEM transpose load of tri[64, T] + coalesced uint4 stores!
// ---------------------------------------------------------------------------
template <bool SAVE_TAPE, bool ADD_RES, bool HAS_DROP>
__global__ void __launch_bounds__(256, 2) tm64_k3_fwd_v2_kernel(
    const bf* __restrict__ tri_base,
    int64_t tri_t_stride_bf,
    const bf* __restrict__ z_in_base,
    int64_t z_in_stride_bf,
    bf* __restrict__ z_out_base,
    int64_t z_out_stride_bf,
    bf* __restrict__ ps_base,
    int64_t ps_t_stride_bf,
    bf* __restrict__ gs_base,
    int64_t gs_t_stride_bf,
    float* __restrict__ st_out_base,
    int64_t st_out_t_stride_f32,
    const float* __restrict__ st_in_base,
    int64_t st_in_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ keep_base,
    int64_t keep_t_stride_u8,
    const float* __restrict__ kr_ptr,
    const float* __restrict__ ln_in_s,
    const float* __restrict__ ln_in_o,
    const float* __restrict__ ln_c_s,
    const float* __restrict__ ln_c_o,
    const bf* __restrict__ w_out,
    const float* __restrict__ b_out,
    const bf* __restrict__ w_go,
    const float* __restrict__ b_go,
    int64_t T,
    int L,
    int N_tmpl,
    float eps_in,
    float eps_out) {
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sTri = smem;             // 64 * 8 (8 KiB)
  uint4* sX = sTri + 64 * kC;     // 64 * 8 (8 KiB)
  uint4* sWo = sX + 64 * kC;      // 64 * 8 (8 KiB)
  uint4* sWgo = sWo + 64 * kC;    // 64 * 8 (8 KiB)

  __shared__ uint8_t s_vrow[64];
  __shared__ float s_bo[64];
  __shared__ float s_bgo[64];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int is_go = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const bool align_t = ((T & 7LL) == 0LL) && (row_base + 64 <= T);
  const float kr_bf = HAS_DROP ? round_bf16(__ldg(kr_ptr)) : 1.0f;

  stage_row_live_mask(s_vrow, row_base, T, L, seq_mask, tid);
  if (tid < 64) {
    s_bo[tid] = round_bf16(__ldg(b_out + tid));
    s_bgo[tid] = round_bf16(__ldg(b_go + tid));
  }
  const uint4* wo4 = reinterpret_cast<const uint4*>(w_out);
  const uint4* wgo4 = reinterpret_cast<const uint4*>(w_go);
  #pragma unroll
  for (int idx = tid; idx < 64 * kC; idx += 256) {
    const int k = idx >> 3, n8 = idx & 7;
    cp_async_16b(smem_u32(&sWo[swz_c<kC>(k, n8)]), wo4 + k * kC + n8);
    cp_async_16b(smem_u32(&sWgo[swz_c<kC>(k, n8)]), wgo4 + k * kC + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  for (int ti = 0; ti < N_tmpl; ++ti) {
    const bf* tri_in = tri_base + static_cast<int64_t>(ti) * tri_t_stride_bf;
    const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_stride_bf;
    bf* z_out = z_out_base + static_cast<int64_t>(ti) * z_out_stride_bf;
    bf* ps_out = (SAVE_TAPE && ps_base) ? (ps_base + static_cast<int64_t>(ti) * ps_t_stride_bf) : nullptr;
    bf* gs_out = (SAVE_TAPE && gs_base) ? (gs_base + static_cast<int64_t>(ti) * gs_t_stride_bf) : nullptr;
    float* st_out_w = (SAVE_TAPE && st_out_base) ? (st_out_base + static_cast<int64_t>(ti) * st_out_t_stride_f32) : nullptr;
    const float* st_in_r = st_in_base ? (st_in_base + static_cast<int64_t>(ti) * st_in_t_stride_f32) : nullptr;
    const uint8_t* keep_u8 = (HAS_DROP && keep_base) ? (keep_base + static_cast<int64_t>(ti) * keep_t_stride_u8) : nullptr;

    // Issue cp.async for z_in while loading transposed tri_in via uint4!
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const bool ok = (s_vrow[r] != 0u);
      cp_async_16b_z(smem_u32(&sX[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(z_in + (ok ? (row_base + r) : 0) * 64) + c8, ok);
    }
    cp_async_commit();
    load_plane_to_smem_64x64(sTri, tri_in, row_base, T, s_vrow, align_t, tid, 256);
    cp_async_wait<0>();
    __syncthreads();

    const bool vlo = (s_vrow[rlo_l] != 0u);
    const bool vhi = (s_vrow[rhi_l] != 0u);
    // warps 0..3 LN sTri, warps 4..7 LN sX simultaneously!
    if (is_go == 0) {
      warp_ln64_inplace<64, SAVE_TAPE>(
          sTri, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
          ln_c_s, ln_c_o, eps_out, st_out_w, nullptr, nullptr, nullptr, nullptr);
    } else if (st_in_r != nullptr) {
      const float2 sl = vlo ? __ldg(reinterpret_cast<const float2*>(st_in_r + rlo * 2)) : make_float2(0.f, 0.f);
      const float2 sh = vhi ? __ldg(reinterpret_cast<const float2*>(st_in_r + rhi * 2)) : make_float2(0.f, 0.f);
      const float4* g4 = reinterpret_cast<const float4*>(ln_in_s);
      const float4* b4 = reinterpret_cast<const float4*>(ln_in_o);
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        const uint4 xl = sX[swz_c<kC>(rlo_l, c8)], xh = sX[swz_c<kC>(rhi_l, c8)];
        const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
        const float4 b0 = __ldg(b4 + c8 * 2 + 0), b1 = __ldg(b4 + c8 * 2 + 1);
        const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                             round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
        const float bv[8] = {round_bf16(b0.x), round_bf16(b0.y), round_bf16(b0.z), round_bf16(b0.w),
                             round_bf16(b1.x), round_bf16(b1.y), round_bf16(b1.z), round_bf16(b1.w)};
        const uint32_t pl[4] = {xl.x, xl.y, xl.z, xl.w}, ph[4] = {xh.x, xh.y, xh.z, xh.w};
        uint32_t ol[4], oh[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          ol[p] = pack_bf16x2(vlo ? ((bf16_lo(pl[p]) - sl.x) * sl.y * gv[2 * p] + bv[2 * p]) : 0.f,
                              vlo ? ((bf16_hi(pl[p]) - sl.x) * sl.y * gv[2 * p + 1] + bv[2 * p + 1]) : 0.f);
          oh[p] = pack_bf16x2(vhi ? ((bf16_lo(ph[p]) - sh.x) * sh.y * gv[2 * p] + bv[2 * p]) : 0.f,
                              vhi ? ((bf16_hi(ph[p]) - sh.x) * sh.y * gv[2 * p + 1] + bv[2 * p + 1]) : 0.f);
        }
        sX[swz_c<kC>(rlo_l, c8)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
        sX[swz_c<kC>(rhi_l, c8)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
      }
      __syncwarp();
    } else {
      warp_ln64_inplace<64, false>(
          sX, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
          ln_in_s, ln_in_o, eps_in, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
    __syncthreads();

    float acc[8][4];
    warp_gemm_64k_nt_x<64>(acc, is_go ? sX : sTri, w_sub * 16, is_go ? sWgo : sWo, lane);
    __syncthreads();  // sTri & sX dead; reuse sTri for P, sX for G!

    uint4* sDst = is_go ? sX : sTri;
    const float* bs = is_go ? s_bgo : s_bo;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int col = n * 8 + 2 * t;
      const float b0 = bs[col], b1 = bs[col + 1];
      float v0 = round_bf16(round_bf16(acc[n][0]) + b0);
      float v1 = round_bf16(round_bf16(acc[n][1]) + b1);
      float v2 = round_bf16(round_bf16(acc[n][2]) + b0);
      float v3 = round_bf16(round_bf16(acc[n][3]) + b1);
      if (is_go) {
        v0 = round_bf16(fast_sigf(v0));
        v1 = round_bf16(fast_sigf(v1));
        v2 = round_bf16(fast_sigf(v2));
        v3 = round_bf16(fast_sigf(v3));
      }
      *(reinterpret_cast<uint32_t*>(&sDst[swz_c<kC>(rlo_l, n)]) + t) = vlo ? pack_bf16x2(v0, v1) : 0u;
      *(reinterpret_cast<uint32_t*>(&sDst[swz_c<kC>(rhi_l, n)]) + t) = vhi ? pack_bf16x2(v2, v3) : 0u;
    }
    __syncthreads();

    // Coalesced uint4 stores of ps_out, gs_out, AND z_out!
    const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
    for (int idx = tid; idx < 64 * 8; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const int64_t rg = row_base + r;
      if (rg >= T) continue;
      const bool ok = (s_vrow[r] != 0u);
      const uint4 pv = sTri[swz_c<kC>(r, c8)];
      const uint4 gv = sX[swz_c<kC>(r, c8)];
      if constexpr (SAVE_TAPE) {
        if (ps_out) *(reinterpret_cast<uint4*>(ps_out + rg * 64) + c8) = ok ? pv : z0;
        if (gs_out) *(reinterpret_cast<uint4*>(gs_out + rg * 64) + c8) = ok ? gv : z0;
      }
      if (!ok) {
        *(reinterpret_cast<uint4*>(z_out + rg * 64) + c8) = z0;
        continue;
      }
      const uint32_t pp[4] = {pv.x, pv.y, pv.z, pv.w};
      const uint32_t gp[4] = {gv.x, gv.y, gv.z, gv.w};
      uint4 rv = ADD_RES ? __ldg(reinterpret_cast<const uint4*>(z_in + rg * 64) + c8) : z0;
      const uint32_t rp[4] = {rv.x, rv.y, rv.z, rv.w};
      const int j = HAS_DROP ? static_cast<int>(rg % L) : 0;
      uint32_t op[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float d0 = round_bf16(bf16_lo(pp[p]) * bf16_lo(gp[p]));
        float d1 = round_bf16(bf16_hi(pp[p]) * bf16_hi(gp[p]));
        if constexpr (HAS_DROP) {
          const int col = c8 * 8 + 2 * p;
          d0 = drop_div_bf16(d0, __ldg(keep_u8 + j * 64 + col), kr_bf);
          d1 = drop_div_bf16(d1, __ldg(keep_u8 + j * 64 + col + 1), kr_bf);
        }
        if constexpr (ADD_RES) {
          d0 += bf16_lo(rp[p]);
          d1 += bf16_hi(rp[p]);
        }
        op[p] = pack_bf16x2(d0, d1);
      }
      *(reinterpret_cast<uint4*>(z_out + rg * 64) + c8) = make_uint4(op[0], op[1], op[2], op[3]);
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 14c. tm64_bwd_a_v2_kernel (256 thr, BM=64, 32 KiB SMEM, weight-reusing ti loop)
//      Vectorized uint4 loads/stores + parallel d_cn / d_lnx_g!
// ---------------------------------------------------------------------------
template <bool HAS_DROP>
__global__ void __launch_bounds__(256, 2) tm64_bwd_a_v2_kernel(
    const bf* __restrict__ dy_base,
    int64_t dy_t_stride_bf,
    const bf* __restrict__ ps_base,
    int64_t ps_t_stride_bf,
    const bf* __restrict__ gs_base,
    int64_t gs_t_stride_bf,
    const bf* __restrict__ tri_base,
    int64_t tri_t_stride_bf,
    const float* __restrict__ st_out_base,
    int64_t st_out_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ keep_base,
    int64_t keep_t_stride_u8,
    const float* __restrict__ kr_ptr,
    const float* __restrict__ ln_c_s,
    const bf* __restrict__ w_out,
    const bf* __restrict__ w_go,
    bf* __restrict__ d_tri_base,
    int64_t d_tri_t_stride_bf,
    bf* __restrict__ d_lnx_g_base,
    int64_t d_lnx_g_t_stride_bf,
    int64_t T,
    int L,
    int N_tmpl,
    float eps_out) {
  (void)eps_out;
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sDP = smem;              // 64 * 8 (8 KiB)
  uint4* sDG = sDP + 64 * kC;     // 64 * 8 (8 KiB)
  uint4* sWo = sDG + 64 * kC;     // 64 * 8 (8 KiB)
  uint4* sWgo = sWo + 64 * kC;    // 64 * 8 (8 KiB)

  __shared__ uint8_t s_vrow[64];
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int is_go = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const bool align_t = ((T & 7LL) == 0LL) && (row_base + 64 <= T);
  const float kr_bf = HAS_DROP ? round_bf16(__ldg(kr_ptr)) : 1.0f;

  stage_row_live_mask(s_vrow, row_base, T, L, seq_mask, tid);
  const uint4* wo4 = reinterpret_cast<const uint4*>(w_out);
  const uint4* wgo4 = reinterpret_cast<const uint4*>(w_go);
  #pragma unroll
  for (int idx = tid; idx < 64 * kC; idx += 256) {
    const int k = idx >> 3, n8 = idx & 7;
    cp_async_16b(smem_u32(&sWo[swz_c<kC>(k, n8)]), wo4 + k * kC + n8);
    cp_async_16b(smem_u32(&sWgo[swz_c<kC>(k, n8)]), wgo4 + k * kC + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  for (int ti = 0; ti < N_tmpl; ++ti) {
    const bf* dy_in = dy_base + static_cast<int64_t>(ti) * dy_t_stride_bf;
    const bf* ps_in = ps_base + static_cast<int64_t>(ti) * ps_t_stride_bf;
    const bf* gs_in = gs_base + static_cast<int64_t>(ti) * gs_t_stride_bf;
    const bf* tri_in = tri_base + static_cast<int64_t>(ti) * tri_t_stride_bf;
    const float* st_out_r = st_out_base + static_cast<int64_t>(ti) * st_out_t_stride_f32;
    const uint8_t* keep_u8 = (HAS_DROP && keep_base) ? (keep_base + static_cast<int64_t>(ti) * keep_t_stride_u8) : nullptr;
    bf* d_tri_out = d_tri_base + static_cast<int64_t>(ti) * d_tri_t_stride_bf;
    bf* d_lnx_g_out = d_lnx_g_base + static_cast<int64_t>(ti) * d_lnx_g_t_stride_bf;

    const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const int64_t rg = row_base + r;
      if (!s_vrow[r]) {
        sDP[swz_c<kC>(r, c8)] = z0;
        sDG[swz_c<kC>(r, c8)] = z0;
        continue;
      }
      const uint4 dyv = __ldg(reinterpret_cast<const uint4*>(dy_in + rg * 64) + c8);
      const uint4 psv = __ldg(reinterpret_cast<const uint4*>(ps_in + rg * 64) + c8);
      const uint4 gsv = __ldg(reinterpret_cast<const uint4*>(gs_in + rg * 64) + c8);
      const uint32_t dyp[4] = {dyv.x, dyv.y, dyv.z, dyv.w};
      const uint32_t psp[4] = {psv.x, psv.y, psv.z, psv.w};
      const uint32_t gsp[4] = {gsv.x, gsv.y, gsv.z, gsv.w};
      const int j = HAS_DROP ? static_cast<int>(rg % L) : 0;
      uint32_t op[4], og[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float rl0 = bf16_lo(dyp[p]), rl1 = bf16_hi(dyp[p]);
        if constexpr (HAS_DROP) {
          const int col = c8 * 8 + 2 * p;
          rl0 = drop_div_bf16(rl0, __ldg(keep_u8 + j * 64 + col), kr_bf);
          rl1 = drop_div_bf16(rl1, __ldg(keep_u8 + j * 64 + col + 1), kr_bf);
        }
        const float s0 = bf16_lo(gsp[p]), s1 = bf16_hi(gsp[p]);
        op[p] = pack_bf16x2(rl0 * s0, rl1 * s1);
        og[p] = pack_bf16x2(rl0 * bf16_lo(psp[p]) * s0 * (1.f - s0),
                            rl1 * bf16_hi(psp[p]) * s1 * (1.f - s1));
      }
      sDP[swz_c<kC>(r, c8)] = make_uint4(op[0], op[1], op[2], op[3]);
      sDG[swz_c<kC>(r, c8)] = make_uint4(og[0], og[1], og[2], og[3]);
    }
    __syncthreads();

    float acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    warp_gemm_bwd_wT_acc<64, 64>(acc, is_go ? sDG : sDP, w_sub * 16, is_go ? sWgo : sWo, lane);
    __syncthreads();

    const bool vlo = (s_vrow[rlo_l] != 0u);
    const bool vhi = (s_vrow[rhi_l] != 0u);
    uint4* sDst = is_go ? sDG : sDP;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      *(reinterpret_cast<uint32_t*>(&sDst[swz_c<kC>(rlo_l, j)]) + t) = vlo ? pack_bf16x2(acc[j][0], acc[j][1]) : 0u;
      *(reinterpret_cast<uint32_t*>(&sDst[swz_c<kC>(rhi_l, j)]) + t) = vhi ? pack_bf16x2(acc[j][2], acc[j][3]) : 0u;
    }
    __syncthreads();

    // Coalesced uint4 store of d_lnx_g_out!
    store_smem_row_to_gmem_u4(d_lnx_g_out, 64, 0, sDG, row_base, T, s_vrow, tid, 256);
    __syncthreads();

    // Load tri[64, T] into sDG via vectorized uint4!
    load_plane_to_smem_64x64(sDG, tri_in, row_base, T, s_vrow, align_t, tid, 256);
    __syncthreads();

    // Center-norm backward -> stage transposed directly into sWo (8 KiB, already dead until next kernel? NO, keep sWo for next ti! Use sDP? Wait: read sDP+sDG into regs first, or reuse sDG after sync!).
    if (is_go == 0) {
      const float2 sl = vlo ? __ldg(reinterpret_cast<const float2*>(st_out_r + rlo * 2)) : make_float2(0.f, 0.f);
      const float2 sh = vhi ? __ldg(reinterpret_cast<const float2*>(st_out_r + rhi * 2)) : make_float2(0.f, 0.f);
      const float4* g4 = reinterpret_cast<const float4*>(ln_c_s);
      uint4 dl[2], dh[2], xl[2], xh[2];
      float c1l = 0.f, c2l = 0.f, c1h = 0.f, c2h = 0.f;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        dl[u] = sDP[swz_c<kC>(rlo_l, c8)]; dh[u] = sDP[swz_c<kC>(rhi_l, c8)];
        xl[u] = sDG[swz_c<kC>(rlo_l, c8)]; xh[u] = sDG[swz_c<kC>(rhi_l, c8)];
        const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
        const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                             round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
        const uint32_t ql[4] = {dl[u].x, dl[u].y, dl[u].z, dl[u].w}, qh[4] = {dh[u].x, dh[u].y, dh[u].z, dh[u].w};
        const uint32_t pl[4] = {xl[u].x, xl[u].y, xl[u].z, xl[u].w}, ph[4] = {xh[u].x, xh[u].y, xh[u].z, xh[u].w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float dl0 = bf16_lo(ql[p]) * gv[2 * p], dl1 = bf16_hi(ql[p]) * gv[2 * p + 1];
          const float dh0 = bf16_lo(qh[p]) * gv[2 * p], dh1 = bf16_hi(qh[p]) * gv[2 * p + 1];
          c1l += dl0 + dl1;
          c2l += dl0 * (bf16_lo(pl[p]) - sl.x) * sl.y + dl1 * (bf16_hi(pl[p]) - sl.x) * sl.y;
          c1h += dh0 + dh1;
          c2h += dh0 * (bf16_lo(ph[p]) - sh.x) * sh.y + dh1 * (bf16_hi(ph[p]) - sh.x) * sh.y;
        }
      }
      c1l = shfl_sum4(c1l) * kInv64; c2l = shfl_sum4(c2l) * kInv64;
      c1h = shfl_sum4(c1h) * kInv64; c2h = shfl_sum4(c2h) * kInv64;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t;
        const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
        const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                             round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
        const uint32_t ql[4] = {dl[u].x, dl[u].y, dl[u].z, dl[u].w}, qh[4] = {dh[u].x, dh[u].y, dh[u].z, dh[u].w};
        const uint32_t pl[4] = {xl[u].x, xl[u].y, xl[u].z, xl[u].w}, ph[4] = {xh[u].x, xh[u].y, xh[u].z, xh[u].w};
        uint32_t ol[4], oh[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          ol[p] = pack_bf16x2(
              vlo ? (bf16_lo(ql[p]) * gv[2 * p] - c1l - (bf16_lo(pl[p]) - sl.x) * sl.y * c2l) * sl.y : 0.f,
              vlo ? (bf16_hi(ql[p]) * gv[2 * p + 1] - c1l - (bf16_hi(pl[p]) - sl.x) * sl.y * c2l) * sl.y : 0.f);
          oh[p] = pack_bf16x2(
              vhi ? (bf16_lo(qh[p]) * gv[2 * p] - c1h - (bf16_lo(ph[p]) - sh.x) * sh.y * c2h) * sh.y : 0.f,
              vhi ? (bf16_hi(qh[p]) * gv[2 * p + 1] - c1h - (bf16_hi(ph[p]) - sh.x) * sh.y * c2h) * sh.y : 0.f);
        }
        sDP[swz_c<kC>(rlo_l, c8)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
        sDP[swz_c<kC>(rhi_l, c8)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
      }
    }
    __syncthreads();
    // Transpose sDP -> sDG in SMEM, then coalesced uint4 store to d_tri_out[64, T]!
    for (int idx = tid; idx < 64 * 8; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const uint4 v = sDP[swz_c<kC>(r, c8)];
      const uint16_t* bp = reinterpret_cast<const uint16_t*>(&v);
      const int c0_l = c8 << 3, r_hi = r >> 3, r_lo = r & 7;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        reinterpret_cast<uint16_t*>(&sDG[swz_c<kC>(c0_l + k, r_hi)])[r_lo] = bp[k];
      }
    }
    __syncthreads();
    store_smem_trans_to_plane_64x64(d_tri_out, sDG, row_base, T, align_t, tid, 256);
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 14d. tm64_bwd_b_v2_kernel (256 thr, BM=64, 40 KiB SMEM, grid.y = N_tmpl)
//      Drops regs from 217r -> ~88-104r! Vectorized uint4 plane/d_lnx_g loads!
//      Parallel P/G and parallel dP@Wp^T / dG@Wg^T across 8 warps!
// ---------------------------------------------------------------------------
template <bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2) tm64_bwd_b_v2_kernel(
    const bf* __restrict__ d_planes_base,
    int64_t dp_b_stride_bf,
    int64_t dp_t_stride_bf,
    const bf* __restrict__ d_lnx_g_base,
    int64_t dlnx_t_stride_bf,
    const bf* __restrict__ z_in_base,
    int64_t z_in_t_stride_bf,
    const float* __restrict__ st_in_base,
    int64_t st_in_t_stride_f32,
    const bf* __restrict__ dy_base,
    int64_t dy_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const float* __restrict__ ln_in_s,
    const float* __restrict__ ln_in_o,
    const bf* __restrict__ w_proj,
    const float* __restrict__ b_proj,
    const bf* __restrict__ w_gate,
    const float* __restrict__ b_gate,
    bf* dz_in_base,
    int64_t dz_t_stride_bf,
    int64_t T,
    int L,
    float eps_in) {
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sA = smem;               // 64 * 8 (8 KiB) - ln_x
  uint4* sB = sA + 64 * kC;       // 64 * 8 (8 KiB) - d_planes then dG
  uint4* sDP = sB + 64 * kC;      // 64 * 8 (8 KiB) - P_bf then dP
  uint4* sW1 = sDP + 64 * kC;     // 64 * 8 (8 KiB)
  uint4* sW2 = sW1 + 64 * kC;     // 64 * 8 (8 KiB)

  __shared__ uint8_t s_vrow[64];
  __shared__ uint8_t s_mrow[64];
  __shared__ float s_bp[64];
  __shared__ float s_bg[64];

  const int ti = blockIdx.y;
  const bf* d_planes_in = d_planes_base + static_cast<int64_t>(ti) * dp_t_stride_bf;
  const bf* d_lnx_g_in = d_lnx_g_base + static_cast<int64_t>(ti) * dlnx_t_stride_bf;
  const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_t_stride_bf;
  const float* st_in_r = st_in_base + static_cast<int64_t>(ti) * st_in_t_stride_f32;
  const bf* dy_in = dy_base + static_cast<int64_t>(ti) * dy_t_stride_bf;
  bf* dz_in_out = dz_in_base + static_cast<int64_t>(ti) * dz_t_stride_bf;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int is_gate = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const bool align_t = ((T & 7LL) == 0LL) && (row_base + 64 <= T);

  if (tid < 64) {
    const int64_t rg = row_base + tid;
    const bool vl = phys_live_row(rg, T, L, seq_mask);
    s_vrow[tid] = vl ? 1u : 0u;
    s_mrow[tid] = (vl && (!pair_mask_2d || pair_mask_2d[rg] != 0u)) ? 1u : 0u;
  }
  __syncthreads();
  for (int idx = tid; idx < 64 * kC; idx += 256) {
    const int r = idx >> 3, c8 = idx & 7;
    const bool ok = (s_vrow[r] != 0u);
    cp_async_16b_z(smem_u32(&sA[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(z_in + (ok ? (row_base + r) : 0) * 64) + c8, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const bool vlo = (s_vrow[rlo_l] != 0u);
  const bool vhi = (s_vrow[rhi_l] != 0u);
  if (is_gate == 0) {
    const float2 sl = vlo ? __ldg(reinterpret_cast<const float2*>(st_in_r + rlo * 2)) : make_float2(0.f, 0.f);
    const float2 sh = vhi ? __ldg(reinterpret_cast<const float2*>(st_in_r + rhi * 2)) : make_float2(0.f, 0.f);
    const float4* g4 = reinterpret_cast<const float4*>(ln_in_s);
    const float4* b4 = reinterpret_cast<const float4*>(ln_in_o);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t;
      const uint4 xl = sA[swz_c<kC>(rlo_l, c8)], xh = sA[swz_c<kC>(rhi_l, c8)];
      const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
      const float4 b0 = __ldg(b4 + c8 * 2 + 0), b1 = __ldg(b4 + c8 * 2 + 1);
      const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                           round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
      const float bv[8] = {round_bf16(b0.x), round_bf16(b0.y), round_bf16(b0.z), round_bf16(b0.w),
                           round_bf16(b1.x), round_bf16(b1.y), round_bf16(b1.z), round_bf16(b1.w)};
      const uint32_t pl[4] = {xl.x, xl.y, xl.z, xl.w}, ph[4] = {xh.x, xh.y, xh.z, xh.w};
      uint32_t ol[4], oh[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        ol[p] = pack_bf16x2(vlo ? ((bf16_lo(pl[p]) - sl.x) * sl.y * gv[2 * p] + bv[2 * p]) : 0.f,
                            vlo ? ((bf16_hi(pl[p]) - sl.x) * sl.y * gv[2 * p + 1] + bv[2 * p + 1]) : 0.f);
        oh[p] = pack_bf16x2(vhi ? ((bf16_lo(ph[p]) - sh.x) * sh.y * gv[2 * p] + bv[2 * p]) : 0.f,
                            vhi ? ((bf16_hi(ph[p]) - sh.x) * sh.y * gv[2 * p + 1] + bv[2 * p + 1]) : 0.f);
      }
      sA[swz_c<kC>(rlo_l, c8)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
      sA[swz_c<kC>(rhi_l, c8)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
    }
  }
  __syncthreads();

  // Accumulate d_lnx_p (warps 0..3) and d_lnx_g (warps 4..7) separately -> merge at end!
  float acc_dxn[8][4];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc_dxn[j][0] = acc_dxn[j][1] = acc_dxn[j][2] = acc_dxn[j][3] = 0.f;

  const uint4* wp4 = reinterpret_cast<const uint4*>(w_proj);
  const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate);
  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const int c0 = half * 64;
    const int n8_off = half * kC;
    if (tid < 64) {
      s_bp[tid] = round_bf16(__ldg(b_proj + c0 + tid));
      s_bg[tid] = round_bf16(__ldg(b_gate + c0 + tid));
    }
    #pragma unroll
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int k = idx >> 3, n8 = idx & 7;
      cp_async_16b(smem_u32(&sW1[swz_c<kC>(k, n8)]), wp4 + k * 16 + n8_off + n8);
      cp_async_16b(smem_u32(&sW2[swz_c<kC>(k, n8)]), wg4 + k * 16 + n8_off + n8);
    }
    cp_async_commit();
    load_plane_to_smem_64x64(
        sB, d_planes_in + static_cast<int64_t>(half) * dp_b_stride_bf, row_base, T, s_vrow, align_t, tid, 256);
    cp_async_wait<0>();
    __syncthreads();

    // Parallel recompute of P (warps 0..3) and G (warps 4..7) in two N=32 halves -> drops 16 regs (0 B spills on sm_90a)!
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int n_off = sub * 4;
      const int col_base = sub * 32;
      constexpr int kCX = 8, kCW = 8;
      const int lm_r = lane & 15, lm_c8 = lane >> 4;
      const uint4* sW_ptr = is_gate ? sW2 : sW1;
      float rtmp[4][4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) rtmp[j][0] = rtmp[j][1] = rtmp[j][2] = rtmp[j][3] = 0.f;
      #pragma unroll 1
      for (int k16 = 0; k16 < 4; ++k16) {
        uint32_t af[4];
        ldmatrix_x4(af, smem_u32(&sA[swz_c<kCX>(w_sub * 16 + lm_r, k16 * 2 + lm_c8)]));
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bp[4];
          ldmatrix_x4_trans(bp, smem_u32(&sW_ptr[swz_c<kCW>(k16 * 16 + lm_r, n_off + np * 2 + lm_c8)]));
          mma_m16n8k16(rtmp[np * 2 + 0], af, bp[0], bp[1]);
          mma_m16n8k16(rtmp[np * 2 + 1], af, bp[2], bp[3]);
        }
      }
      if (is_gate == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = col_base + j * 8 + 2 * t;
          const float bp0 = s_bp[col], bp1 = s_bp[col + 1];
          *(reinterpret_cast<uint32_t*>(&sDP[swz_c<kC>(rlo_l, n_off + j)]) + t) =
              pack_bf16x2(round_bf16(rtmp[j][0]) + bp0, round_bf16(rtmp[j][1]) + bp1);
          *(reinterpret_cast<uint32_t*>(&sDP[swz_c<kC>(rhi_l, n_off + j)]) + t) =
              pack_bf16x2(round_bf16(rtmp[j][2]) + bp0, round_bf16(rtmp[j][3]) + bp1);
        }
      }
      __syncthreads();
      if (is_gate == 1) {
        const bool mlo = (s_mrow[rlo_l] != 0u);
        const bool mhi = (s_mrow[rhi_l] != 0u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = col_base + j * 8 + 2 * t;
          const float bg0 = s_bg[col], bg1 = s_bg[col + 1];
          const uint32_t dpv_l = *(reinterpret_cast<const uint32_t*>(&sB[swz_c<kC>(rlo_l, n_off + j)]) + t);
          const uint32_t dpv_h = *(reinterpret_cast<const uint32_t*>(&sB[swz_c<kC>(rhi_l, n_off + j)]) + t);
          const uint32_t pv_l = *(reinterpret_cast<const uint32_t*>(&sDP[swz_c<kC>(rlo_l, n_off + j)]) + t);
          const uint32_t pv_h = *(reinterpret_cast<const uint32_t*>(&sDP[swz_c<kC>(rhi_l, n_off + j)]) + t);
          const float dl0 = bf16_lo(dpv_l), dl1 = bf16_hi(dpv_l);
          const float dh0 = bf16_lo(dpv_h), dh1 = bf16_hi(dpv_h);
          const float p0 = bf16_lo(pv_l), p1 = bf16_hi(pv_l);
          const float p2 = bf16_lo(pv_h), p3 = bf16_hi(pv_h);
          const float sg0 = round_bf16(fast_sigf(round_bf16(round_bf16(rtmp[j][0]) + bg0)));
          const float sg1 = round_bf16(fast_sigf(round_bf16(round_bf16(rtmp[j][1]) + bg1)));
          const float sg2 = round_bf16(fast_sigf(round_bf16(round_bf16(rtmp[j][2]) + bg0)));
          const float sg3 = round_bf16(fast_sigf(round_bf16(round_bf16(rtmp[j][3]) + bg1)));
          *(reinterpret_cast<uint32_t*>(&sDP[swz_c<kC>(rlo_l, n_off + j)]) + t) = mlo ? pack_bf16x2(dl0 * sg0, dl1 * sg1) : 0u;
          *(reinterpret_cast<uint32_t*>(&sDP[swz_c<kC>(rhi_l, n_off + j)]) + t) = mhi ? pack_bf16x2(dh0 * sg2, dh1 * sg3) : 0u;
          *(reinterpret_cast<uint32_t*>(&sB[swz_c<kC>(rlo_l, n_off + j)]) + t) =
              mlo ? pack_bf16x2(dl0 * p0 * sg0 * (1.f - sg0), dl1 * p1 * sg1 * (1.f - sg1)) : 0u;
          *(reinterpret_cast<uint32_t*>(&sB[swz_c<kC>(rhi_l, n_off + j)]) + t) =
              mhi ? pack_bf16x2(dh0 * p2 * sg2 * (1.f - sg2), dh1 * p3 * sg3 * (1.f - sg3)) : 0u;
        }
      }
      __syncthreads();
    }

    // Parallel backward GEMMs: warps 0..3 dP@W1^T, warps 4..7 dG@W2^T!
    warp_gemm_bwd_wT_acc<64, 64>(acc_dxn, is_gate ? sB : sDP, w_sub * 16, is_gate ? sW2 : sW1, lane);
    __syncthreads();
  }

  // Merge warps 0..3 (d_lnx_g + acc_dxn_p) + warps 4..7 (acc_dxn_g) in EXACT FP32 via dead 16 KiB sW1/sW2!
  float* sGf = reinterpret_cast<float*>(sW1);
  if (is_gate == 1) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + 2 * t;
      sGf[rlo_l * 64 + col] = acc_dxn[j][0];
      sGf[rlo_l * 64 + col + 1] = acc_dxn[j][1];
      sGf[rhi_l * 64 + col] = acc_dxn[j][2];
      sGf[rhi_l * 64 + col + 1] = acc_dxn[j][3];
    }
  }
  __syncthreads();
  if (is_gate == 0) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + 2 * t;
      const uint32_t gl = vlo ? *reinterpret_cast<const uint32_t*>(d_lnx_g_in + rlo * 64 + col) : 0u;
      const uint32_t gh = vhi ? *reinterpret_cast<const uint32_t*>(d_lnx_g_in + rhi * 64 + col) : 0u;
      *(reinterpret_cast<uint32_t*>(&sA[swz_c<kC>(rlo_l, j)]) + t) = vlo
          ? pack_bf16x2(bf16_lo(gl) + acc_dxn[j][0] + sGf[rlo_l * 64 + col],
                        bf16_hi(gl) + acc_dxn[j][1] + sGf[rlo_l * 64 + col + 1])
          : 0u;
      *(reinterpret_cast<uint32_t*>(&sA[swz_c<kC>(rhi_l, j)]) + t) = vhi
          ? pack_bf16x2(bf16_lo(gh) + acc_dxn[j][2] + sGf[rhi_l * 64 + col],
                        bf16_hi(gh) + acc_dxn[j][3] + sGf[rhi_l * 64 + col + 1])
          : 0u;
    }
  }
  __syncthreads();
  if (is_gate == 0) {
    warp_ln64_bwd_store(
        sA, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
        z_in, st_in_r, ln_in_s, eps_in, dy_in, ADD_RES, ADD_DZ, dz_in_out);
  }
}

// ---------------------------------------------------------------------------
// 14e. ta64_f1_fwd_v2_kernel (256 thr, BM=64, 32 KiB SMEM, weight-reusing ti loop)
//      2 output tiles in parallel: (Q, K) then (V, G)! Coalesced uint4 stores!
// ---------------------------------------------------------------------------
template <bool ENDING, bool WRITE_ST>
__global__ void __launch_bounds__(256, 3) ta64_f1_fwd_v2_kernel(
    const bf* __restrict__ z_in_base,
    int64_t z_t_stride_bf,
    bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    bf* __restrict__ b_base,
    int64_t b_t_stride_bf,
    float* __restrict__ st_base,
    int64_t st_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_o,
    const bf* __restrict__ w_qkvg,
    const bf* __restrict__ w_b,
    int L,
    int N_tmpl,
    float eps) {
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sX = smem;              // 64 * 8 (8 KiB)
  uint4* sW0 = sX + 64 * kC;     // 64 * 8 (8 KiB)
  uint4* sW1 = sW0 + 64 * kC;    // 64 * 8 (8 KiB)
  uint4* sOut = sW1 + 64 * kC;   // 64 * 8 (8 KiB)

  __shared__ uint8_t s_vrow[64];
  __shared__ float s_ln_g[64];
  __shared__ float s_ln_b[64];
  __shared__ float s_wb[64 * 4];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int half_w = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;

  auto to_orig = [&](int64_t r) -> int64_t {
    if (r >= T) return -1;
    if constexpr (!ENDING) return r;
    const int b = static_cast<int>(r / L);
    const int q = static_cast<int>(r - static_cast<int64_t>(b) * L);
    return static_cast<int64_t>(q) * L + b;
  };
  if (tid < 64) {
    const int64_t og = to_orig(row_base + tid);
    s_vrow[tid] = (og >= 0 && phys_live_row(og, T, L, seq_mask)) ? 1u : 0u;
    s_ln_g[tid] = round_bf16(__ldg(ln_s + tid));
    s_ln_b[tid] = round_bf16(__ldg(ln_o + tid));
  }
  for (int idx = tid; idx < 256; idx += 256) {
    s_wb[idx] = __bfloat162float(__ldg(w_b + idx));
  }
  const uint4* wq4 = reinterpret_cast<const uint4*>(w_qkvg);

  #pragma unroll 1
  for (int pair = 0; pair < 2; ++pair) {
    const int n8_0 = (pair * 2) * kC;
    const int n8_1 = n8_0 + kC;
    #pragma unroll
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int k = idx >> 3, n8 = idx & 7;
      cp_async_16b(smem_u32(&sW0[swz_c<kC>(k, n8)]), wq4 + k * 32 + n8_0 + n8);
      cp_async_16b(smem_u32(&sW1[swz_c<kC>(k, n8)]), wq4 + k * 32 + n8_1 + n8);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    for (int ti = 0; ti < N_tmpl; ++ti) {
      const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_t_stride_bf;
      bf* qkvg_out = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
      bf* b_out = b_base + static_cast<int64_t>(ti) * b_t_stride_bf;
      float* st_out = (WRITE_ST && st_base && pair == 0) ? (st_base + static_cast<int64_t>(ti) * st_t_stride_f32) : nullptr;

      for (int idx = tid; idx < 64 * kC; idx += 256) {
        const int r = idx >> 3, c8 = idx & 7;
        const int64_t og = s_vrow[r] ? to_orig(row_base + r) : 0;
        cp_async_16b_z(smem_u32(&sX[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(z_in + og * 64) + c8, s_vrow[r] != 0u);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

      const bool vlo = (s_vrow[rlo_l] != 0u);
      const bool vhi = (s_vrow[rhi_l] != 0u);
      if (half_w == 0) {
        uint4 vlo_r[2], vhi_r[2];
        float sum_lo = 0.f, sum_hi = 0.f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int c8 = u * 4 + t;
          vlo_r[u] = sX[swz_c<kC>(rlo_l, c8)];
          vhi_r[u] = sX[swz_c<kC>(rhi_l, c8)];
          sum_lo += bf16_lo(vlo_r[u].x) + bf16_hi(vlo_r[u].x) + bf16_lo(vlo_r[u].y) + bf16_hi(vlo_r[u].y)
                  + bf16_lo(vlo_r[u].z) + bf16_hi(vlo_r[u].z) + bf16_lo(vlo_r[u].w) + bf16_hi(vlo_r[u].w);
          sum_hi += bf16_lo(vhi_r[u].x) + bf16_hi(vhi_r[u].x) + bf16_lo(vhi_r[u].y) + bf16_hi(vhi_r[u].y)
                  + bf16_lo(vhi_r[u].z) + bf16_hi(vhi_r[u].z) + bf16_lo(vhi_r[u].w) + bf16_hi(vhi_r[u].w);
        }
        const float mean_lo = vlo ? (shfl_sum4(sum_lo) * kInv64) : 0.f;
        const float mean_hi = vhi ? (shfl_sum4(sum_hi) * kInv64) : 0.f;
        float var_lo = 0.f, var_hi = 0.f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const uint32_t pl[4] = {vlo_r[u].x, vlo_r[u].y, vlo_r[u].z, vlo_r[u].w};
          const uint32_t ph[4] = {vhi_r[u].x, vhi_r[u].y, vhi_r[u].z, vhi_r[u].w};
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float dl0 = bf16_lo(pl[p]) - mean_lo, dl1 = bf16_hi(pl[p]) - mean_lo;
            const float dh0 = bf16_lo(ph[p]) - mean_hi, dh1 = bf16_hi(ph[p]) - mean_hi;
            var_lo += dl0 * dl0 + dl1 * dl1;
            var_hi += dh0 * dh0 + dh1 * dh1;
          }
        }
        const float rstd_lo = vlo ? rsqrtf(shfl_sum4(var_lo) * kInv64 + eps) : 0.f;
        const float rstd_hi = vhi ? rsqrtf(shfl_sum4(var_hi) * kInv64 + eps) : 0.f;
        if constexpr (WRITE_ST) {
          if (t == 0 && st_out != nullptr) {
            if (rlo < T) *reinterpret_cast<float2*>(st_out + rlo * 2) = vlo ? make_float2(mean_lo, rstd_lo) : make_float2(0.f, 0.f);
            if (rhi < T) *reinterpret_cast<float2*>(st_out + rhi * 2) = vhi ? make_float2(mean_hi, rstd_hi) : make_float2(0.f, 0.f);
          }
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int c8 = u * 4 + t;
          const int ch = c8 * 8;
          const uint32_t pl[4] = {vlo_r[u].x, vlo_r[u].y, vlo_r[u].z, vlo_r[u].w};
          const uint32_t ph[4] = {vhi_r[u].x, vhi_r[u].y, vhi_r[u].z, vhi_r[u].w};
          uint32_t ol[4], oh[4];
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            ol[p] = pack_bf16x2(vlo ? ((bf16_lo(pl[p]) - mean_lo) * rstd_lo * s_ln_g[ch + 2 * p] + s_ln_b[ch + 2 * p]) : 0.f,
                                vlo ? ((bf16_hi(pl[p]) - mean_lo) * rstd_lo * s_ln_g[ch + 2 * p + 1] + s_ln_b[ch + 2 * p + 1]) : 0.f);
            oh[p] = pack_bf16x2(vhi ? ((bf16_lo(ph[p]) - mean_hi) * rstd_hi * s_ln_g[ch + 2 * p] + s_ln_b[ch + 2 * p]) : 0.f,
                                vhi ? ((bf16_hi(ph[p]) - mean_hi) * rstd_hi * s_ln_g[ch + 2 * p + 1] + s_ln_b[ch + 2 * p + 1]) : 0.f);
          }
          sX[swz_c<kC>(rlo_l, c8)] = make_uint4(ol[0], ol[1], ol[2], ol[3]);
          sX[swz_c<kC>(rhi_l, c8)] = make_uint4(oh[0], oh[1], oh[2], oh[3]);
        }
      }
      __syncthreads();

      // Compute B[4, L, L] on pair == 0 (warps 0..3) while weights stay hot!
      if (pair == 0 && half_w == 0) {
        float bl[4] = {0.f, 0.f, 0.f, 0.f}, bh[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int c8 = u * 4 + t;
          const uint4 xl = sX[swz_c<kC>(rlo_l, c8)], xh = sX[swz_c<kC>(rhi_l, c8)];
          const uint32_t pl[4] = {xl.x, xl.y, xl.z, xl.w}, ph[4] = {xh.x, xh.y, xh.z, xh.w};
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const int k0 = c8 * 8 + 2 * p;
            const float xl0 = bf16_lo(pl[p]), xl1 = bf16_hi(pl[p]);
            const float xh0 = bf16_lo(ph[p]), xh1 = bf16_hi(ph[p]);
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
              const float w0 = s_wb[k0 * 4 + h], w1 = s_wb[(k0 + 1) * 4 + h];
              bl[h] += xl0 * w0 + xl1 * w1;
              bh[h] += xh0 * w0 + xh1 * w1;
            }
          }
        }
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
          bl[h] = shfl_sum4(bl[h]);
          bh[h] = shfl_sum4(bh[h]);
          if (t == 0) {
            if (rlo < T) b_out[static_cast<int64_t>(h) * T + rlo] = __float2bfloat16_rn(vlo ? bl[h] : 0.f);
            if (rhi < T) b_out[static_cast<int64_t>(h) * T + rhi] = __float2bfloat16_rn(vhi ? bh[h] : 0.f);
          }
        }
      }

      // Compute two [64, 64] tiles in parallel: warps 0..3 -> sOut, warps 4..7 -> sX (after sync)!
      float acc[8][4];
      warp_gemm_64k_nt_x<64>(acc, sX, w_sub * 16, half_w ? sW1 : sW0, lane);
      __syncthreads();
      uint4* sDst = half_w ? sX : sOut;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        *(reinterpret_cast<uint32_t*>(&sDst[swz_c<kC>(rlo_l, j)]) + t) = vlo ? pack_bf16x2(acc[j][0], acc[j][1]) : 0u;
        *(reinterpret_cast<uint32_t*>(&sDst[swz_c<kC>(rhi_l, j)]) + t) = vhi ? pack_bf16x2(acc[j][2], acc[j][3]) : 0u;
      }
      __syncthreads();

      const int col0 = (pair * 2) * 64;
      const int col1 = col0 + 64;
      store_smem_row_to_gmem_u4(qkvg_out, 256, col0, sOut, row_base, T, s_vrow, tid, 256);
      store_smem_row_to_gmem_u4(qkvg_out, 256, col1, sX, row_base, T, s_vrow, tid, 256);
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// 14f. ta64_attn_fwd_4h_kernel (4-Head-Cooperative, 256 thr, BQ=32, BK=64, 36 KiB)
//      100% coalesced 128B cache-line reads on qkvg[T, 256] & writes on o[T, 64]!
//      Grid: (cdiv(L, 32), L, N_tmpl)
// ---------------------------------------------------------------------------
template <bool ENDING, bool SAVE_LSE, bool ALIGN8>
__global__ void __launch_bounds__(256, 2) ta64_attn_fwd_4h_kernel(
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ bias_base,
    int64_t bias_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ o_base,
    int64_t o_t_stride_bf,
    float* __restrict__ lse_base,
    int64_t lse_t_stride_f32,
    int L) {
  constexpr int kBQ = 32, kBK = 64, kC = 8, kCB = 8;
  extern __shared__ uint4 smem[];
  uint4* sQ = smem;                     // 32 * 8 (4 KiB)
  uint4* sK = sQ + kBQ * kC;            // 64 * 8 (8 KiB)
  uint4* sV = sK + kBK * kC;            // 64 * 8 (8 KiB)
  uint4* sB = sV + kBK * kC;            // 4 * 32 * 8 (16 KiB) -> total 36 KiB

  __shared__ uint8_t s_kvalid[kBK];

  const int ti = blockIdx.z;
  const bf* qkvg = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  const bf* bias = bias_base + static_cast<int64_t>(ti) * bias_t_stride_bf;
  bf* o_out = o_base + static_cast<int64_t>(ti) * o_t_stride_bf;
  float* lse_out = (SAVE_LSE && lse_base) ? (lse_base + static_cast<int64_t>(ti) * lse_t_stride_f32) : nullptr;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..7
  const int h = wid & 3;      // 0..3
  const int qt = wid >> 2;    // 0..1 (16 queries each -> 32 queries/head)
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int q_base = blockIdx.x * kBQ;
  const int b = blockIdx.y;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t b_row = static_cast<int64_t>(b) * L;
  const int qlo = q_base + qt * 16 + g;
  const int qhi = qlo + 8;
  const bool qlo_phys = (qlo < L) && phys_live_ij(ENDING ? qlo : b, ENDING ? b : qlo, L, seq_mask);
  const bool qhi_phys = (qhi < L) && phys_live_ij(ENDING ? qhi : b, ENDING ? b : qhi, L, seq_mask);

  // Coalesced load of Q[32, 64] (all 4 heads, 128B/row, 1 uint4 per thread!).
  {
    const int r = tid >> 3, c8 = tid & 7;
    const int q = q_base + r;
    const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
    cp_async_16b_z(smem_u32(&sQ[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + (ok ? (b_row + q) : 0) * 256) + c8, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t qf[4];
  ldmatrix_x4(qf, smem_u32(&sQ[swz_c<kC>(qt * 16 + lm_r, h * 2 + lm_c8)]));

  float o_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.f, l_hi = 0.f;
  uint32_t any_valid_loc = 0u;
  uint4* sBh = sB + h * (kBQ * kCB);

  for (int k0 = 0; k0 < L; k0 += kBK) {
    if (tid < kBK) {
      const int k = k0 + tid;
      const uint8_t kv = (k < L && logic_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
      s_kvalid[tid] = kv;
      any_valid_loc |= kv;
    }
    // Coalesced load of K[64, 64] and V[64, 64] (all 4 heads, 2 uint4s each per thread!).
    #pragma unroll
    for (int idx = tid; idx < kBK * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const int k = k0 + r;
      const bool ok = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
      const int64_t ro = ok ? ((b_row + k) * 256) : 0;
      cp_async_16b_z(smem_u32(&sK[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + ro + 64) + c8, ok);
      cp_async_16b_z(smem_u32(&sV[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + ro + 128) + c8, ok);
    }
    if constexpr (ALIGN8) {
      #pragma unroll
      for (int idx = tid; idx < 4 * kBQ * kCB; idx += 256) {
        const int hh = idx >> 8;
        const int rem = idx & 255;
        const int r = rem >> 3, c8 = rem & 7;
        const int q = q_base + r, k = k0 + c8 * 8;
        const bool ok = (q < L) && (k < L);
        const bf* bp = bias + static_cast<int64_t>(hh) * T + (ok ? (static_cast<int64_t>(q) * L + k) : 0);
        cp_async_16b_z(smem_u32(&sB[hh * (kBQ * kCB) + swz_c<kCB>(r, c8)]), bp, ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
    } else {
      cp_async_commit();
      for (int idx = tid; idx < 4 * kBQ * kBK; idx += 256) {
        const int hh = idx >> 11;
        const int rem = idx & 2047;
        const int r = rem >> 6, c = rem & 63;
        const int q = q_base + r, k = k0 + c;
        bf* sbb = reinterpret_cast<bf*>(sB + hh * (kBQ * kCB));
        sbb[r * kBK + c] = (q < L && k < L)
            ? __ldg(bias + static_cast<int64_t>(hh) * T + static_cast<int64_t>(q) * L + k)
            : __float2bfloat16_rn(0.f);
      }
      cp_async_wait<0>();
    }
    __syncthreads();

    // Process 2 k32 sub-tiles inside SMEM to keep register count low!
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_sub = k0 + ks * 32;
      if (k_sub >= L) break;
      float s[4][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldmatrix_x4(bp, smem_u32(&sK[swz_c<kC>(ks * 32 + np * 16 + bt_n, h * 2 + bt_k8)]));
        mma_m16n8k16(s[np * 2 + 0], qf, bp[0], bp[1]);
        mma_m16n8k16(s[np * 2 + 1], qf, bp[2], bp[3]);
      }
      float tile_m_lo = -INFINITY, tile_m_hi = -INFINITY;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c_blk = ks * 32 + nt * 8 + 2 * t;
        const int k_a = k0 + c_blk, k_b = k_a + 1;
        const float mb0 = s_kvalid[c_blk] ? 0.f : kMaskBias;
        const float mb1 = s_kvalid[c_blk + 1] ? 0.f : kMaskBias;
        float bv_l0, bv_l1, bv_h0, bv_h1;
        if constexpr (ALIGN8) {
          const uint32_t bl = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(qt * 16 + g, ks * 4 + nt)]) + t);
          const uint32_t bh = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(qt * 16 + g + 8, ks * 4 + nt)]) + t);
          bv_l0 = bf16_lo(bl); bv_l1 = bf16_hi(bl);
          bv_h0 = bf16_lo(bh); bv_h1 = bf16_hi(bh);
        } else {
          const bf* sbb = reinterpret_cast<const bf*>(sBh);
          bv_l0 = __bfloat162float(sbb[(qt * 16 + g) * kBK + c_blk]);
          bv_l1 = __bfloat162float(sbb[(qt * 16 + g) * kBK + c_blk + 1]);
          bv_h0 = __bfloat162float(sbb[(qt * 16 + g + 8) * kBK + c_blk]);
          bv_h1 = __bfloat162float(sbb[(qt * 16 + g + 8) * kBK + c_blk + 1]);
        }
        s[nt][0] = (k_a < L) ? fminf(fmaxf(s[nt][0] * kAttnScale16 + bv_l0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        s[nt][1] = (k_b < L) ? fminf(fmaxf(s[nt][1] * kAttnScale16 + bv_l1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        s[nt][2] = (k_a < L) ? fminf(fmaxf(s[nt][2] * kAttnScale16 + bv_h0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        s[nt][3] = (k_b < L) ? fminf(fmaxf(s[nt][3] * kAttnScale16 + bv_h1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        tile_m_lo = fmaxf(tile_m_lo, fmaxf(s[nt][0], s[nt][1]));
        tile_m_hi = fmaxf(tile_m_hi, fmaxf(s[nt][2], s[nt][3]));
      }
      const uint32_t m4 = 0xfu << (lane & 28u);
      tile_m_lo = fmaxf(tile_m_lo, __shfl_xor_sync(m4, tile_m_lo, 1));
      tile_m_lo = fmaxf(tile_m_lo, __shfl_xor_sync(m4, tile_m_lo, 2));
      tile_m_hi = fmaxf(tile_m_hi, __shfl_xor_sync(m4, tile_m_hi, 1));
      tile_m_hi = fmaxf(tile_m_hi, __shfl_xor_sync(m4, tile_m_hi, 2));
      const float new_m_lo = fmaxf(m_lo, tile_m_lo);
      const float new_m_hi = fmaxf(m_hi, tile_m_hi);
      const float alpha_lo = (m_lo == -INFINITY) ? 0.f : exp2_approx((m_lo - new_m_lo) * kLog2E);
      const float alpha_hi = (m_hi == -INFINITY) ? 0.f : exp2_approx((m_hi - new_m_hi) * kLog2E);
      #pragma unroll
      for (int d = 0; d < 2; ++d) {
        o_acc[d][0] *= alpha_lo; o_acc[d][1] *= alpha_lo;
        o_acc[d][2] *= alpha_hi; o_acc[d][3] *= alpha_hi;
      }
      l_lo *= alpha_lo; l_hi *= alpha_hi;
      float pl_sum = 0.f, ph_sum = 0.f;
      uint32_t pf[2][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = (s[nt][0] == -INFINITY) ? 0.f : exp2_approx((s[nt][0] - new_m_lo) * kLog2E);
        const float p1 = (s[nt][1] == -INFINITY) ? 0.f : exp2_approx((s[nt][1] - new_m_lo) * kLog2E);
        const float p2 = (s[nt][2] == -INFINITY) ? 0.f : exp2_approx((s[nt][2] - new_m_hi) * kLog2E);
        const float p3 = (s[nt][3] == -INFINITY) ? 0.f : exp2_approx((s[nt][3] - new_m_hi) * kLog2E);
        pl_sum += p0 + p1; ph_sum += p2 + p3;
        const int kt = nt >> 1;
        if ((nt & 1) == 0) {
          pf[kt][0] = pack_bf16x2(p0, p1);
          pf[kt][1] = pack_bf16x2(p2, p3);
        } else {
          pf[kt][2] = pack_bf16x2(p0, p1);
          pf[kt][3] = pack_bf16x2(p2, p3);
        }
      }
      l_lo += shfl_sum4(pl_sum);
      l_hi += shfl_sum4(ph_sum);
      m_lo = new_m_lo;
      m_hi = new_m_hi;
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        uint32_t bp[4];
        ldmatrix_x4_trans(bp, smem_u32(&sV[swz_c<kC>(ks * 32 + kt * 16 + lm_r, h * 2 + lm_c8)]));
        mma_m16n8k16(o_acc[0], pf[kt], bp[0], bp[1]);
        mma_m16n8k16(o_acc[1], pf[kt], bp[2], bp[3]);
      }
    }
    __syncthreads();
  }

  const bool any_valid_row = (__syncthreads_or(any_valid_loc != 0u) != 0);
  const float inv_lo = (l_lo > 0.f) ? (1.f / l_lo) : 0.f;
  const float inv_hi = (l_hi > 0.f) ? (1.f / l_hi) : 0.f;
  // Stage O into dead sQ[32, 64] -> coalesced uint4 global store!
  #pragma unroll
  for (int d = 0; d < 2; ++d) {
    const int c8 = h * 2 + d;
    *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(qt * 16 + g, c8)]) + t) =
        qlo_phys ? pack_bf16x2(o_acc[d][0] * inv_lo, o_acc[d][1] * inv_lo) : 0u;
    *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(qt * 16 + g + 8, c8)]) + t) =
        qhi_phys ? pack_bf16x2(o_acc[d][2] * inv_hi, o_acc[d][3] * inv_hi) : 0u;
  }
  __syncthreads();
  {
    const int r = tid >> 3, c8 = tid & 7;
    const int q = q_base + r;
    if (q < L) {
      const bool ok = phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
      *(reinterpret_cast<uint4*>(o_out + (b_row + q) * 64) + c8) = ok ? sQ[swz_c<kC>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if constexpr (SAVE_LSE) {
    if (t == 0) {
      if (qlo < L) lse_out[static_cast<int64_t>(h) * T + b_row + qlo] =
          qlo_phys ? ((!any_valid_row && m_lo <= -kLogitClip) ? kAllMaskedLse : ((l_lo > 0.f) ? (m_lo + logf(l_lo)) : 0.f)) : 0.f;
      if (qhi < L) lse_out[static_cast<int64_t>(h) * T + b_row + qhi] =
          qhi_phys ? ((!any_valid_row && m_hi <= -kLogitClip) ? kAllMaskedLse : ((l_hi > 0.f) ? (m_hi + logf(l_hi)) : 0.f)) : 0.f;
    }
  }
}

// ---------------------------------------------------------------------------
// 14g. ta64_f3_fwd_v2_kernel & ta64_b3_bwd_v2_kernel (256 thr, BM=64, 24 KiB)
//      N-split across warps 0..3 (cols 0..31) & 4..7 (cols 32..63) + uint4 I/O!
// ---------------------------------------------------------------------------
template <bool ENDING, bool ADD_RES, bool HAS_DROP>
__global__ void __launch_bounds__(256, 3) ta64_f3_fwd_v2_kernel(
    const bf* __restrict__ o_base,
    int64_t o_t_stride_bf,
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ z_in_base,
    int64_t z_in_t_stride_bf,
    bf* __restrict__ z_out_base,
    int64_t z_out_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ keep_base,
    int64_t keep_t_stride_u8,
    const float* __restrict__ kr_ptr,
    const float* __restrict__ b_g,
    const bf* __restrict__ w_o,
    const float* __restrict__ b_o,
    int L,
    int N_tmpl) {
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sA = smem;              // 64 * 8 (8 KiB)
  uint4* sWo = sA + 64 * kC;     // 64 * 8 (8 KiB)
  uint4* sOut = sWo + 64 * kC;   // 64 * 8 (8 KiB)

  __shared__ uint8_t s_vrow[64];
  __shared__ float s_bg[64];
  __shared__ float s_bo[64];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int n_half = wid >> 2;   // 0 = cols 0..31, 1 = cols 32..63
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const float kr_bf = HAS_DROP ? round_bf16(__ldg(kr_ptr)) : 1.0f;

  auto to_orig = [&](int64_t r) -> int64_t {
    if (r >= T) return -1;
    if constexpr (!ENDING) return r;
    const int b = static_cast<int>(r / L);
    const int q = static_cast<int>(r - static_cast<int64_t>(b) * L);
    return static_cast<int64_t>(q) * L + b;
  };
  if (tid < 64) {
    const int64_t og = to_orig(row_base + tid);
    s_vrow[tid] = (og >= 0 && phys_live_row(og, T, L, seq_mask)) ? 1u : 0u;
    s_bg[tid] = round_bf16(__ldg(b_g + tid));
    s_bo[tid] = round_bf16(__ldg(b_o + tid));
  }
  const uint4* wo4 = reinterpret_cast<const uint4*>(w_o);
  #pragma unroll
  for (int idx = tid; idx < 64 * kC; idx += 256) {
    const int k = idx >> 3, n8 = idx & 7;
    cp_async_16b(smem_u32(&sWo[swz_c<kC>(k, n8)]), wo4 + k * kC + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15;
  const int lm_c8 = lane >> 4;
  const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);

  for (int ti = 0; ti < N_tmpl; ++ti) {
    const bf* o_in = o_base + static_cast<int64_t>(ti) * o_t_stride_bf;
    const bf* qkvg_in = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
    const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_t_stride_bf;
    bf* z_out = z_out_base + static_cast<int64_t>(ti) * z_out_t_stride_bf;
    const uint8_t* keep_u8 = (HAS_DROP && keep_base) ? (keep_base + static_cast<int64_t>(ti) * keep_t_stride_u8) : nullptr;

    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      if (!s_vrow[r]) { sA[swz_c<kC>(r, c8)] = z0; continue; }
      const int64_t rg = row_base + r;
      const uint4 ov = __ldg(reinterpret_cast<const uint4*>(o_in + rg * 64) + c8);
      const uint4 gv = __ldg(reinterpret_cast<const uint4*>(qkvg_in + rg * 256 + 192) + c8);
      const uint32_t op[4] = {ov.x, ov.y, ov.z, ov.w}, gp[4] = {gv.x, gv.y, gv.z, gv.w};
      const int ch0 = c8 * 8;
      uint32_t qp[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float bg0 = s_bg[ch0 + 2 * p], bg1 = s_bg[ch0 + 2 * p + 1];
        qp[p] = pack_bf16x2(bf16_lo(op[p]) * round_bf16(fast_sigf(round_bf16(bf16_lo(gp[p]) + bg0))),
                            bf16_hi(op[p]) * round_bf16(fast_sigf(round_bf16(bf16_hi(gp[p]) + bg1))));
      }
      sA[swz_c<kC>(r, c8)] = make_uint4(qp[0], qp[1], qp[2], qp[3]);
    }
    __syncthreads();

    // 4 N-tiles of 8 (32 cols) per half-CTA!
    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    #pragma unroll 1
    for (int k16 = 0; k16 < 4; ++k16) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sA[swz_c<kC>(w_sub * 16 + lm_r, k16 * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldmatrix_x4_trans(bp, smem_u32(&sWo[swz_c<kC>(k16 * 16 + lm_r, n_half * 4 + np * 2 + lm_c8)]));
        mma_m16n8k16(acc[np * 2 + 0], af, bp[0], bp[1]);
        mma_m16n8k16(acc[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    const int q_lo = HAS_DROP ? static_cast<int>(rlo % L) : 0;
    const int q_hi = HAS_DROP ? static_cast<int>(rhi % L) : 0;
    const bool vlo = (s_vrow[rlo_l] != 0u);
    const bool vhi = (s_vrow[rhi_l] != 0u);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c8 = n_half * 4 + j;
      const int col = c8 * 8 + 2 * t;
      const float bo0 = s_bo[col], bo1 = s_bo[col + 1];
      float y0 = round_bf16(round_bf16(acc[j][0]) + bo0);
      float y1 = round_bf16(round_bf16(acc[j][1]) + bo1);
      float y2 = round_bf16(round_bf16(acc[j][2]) + bo0);
      float y3 = round_bf16(round_bf16(acc[j][3]) + bo1);
      if constexpr (HAS_DROP) {
        y0 = vlo ? drop_div_bf16(y0, __ldg(keep_u8 + q_lo * 64 + col), kr_bf) : 0.f;
        y1 = vlo ? drop_div_bf16(y1, __ldg(keep_u8 + q_lo * 64 + col + 1), kr_bf) : 0.f;
        y2 = vhi ? drop_div_bf16(y2, __ldg(keep_u8 + q_hi * 64 + col), kr_bf) : 0.f;
        y3 = vhi ? drop_div_bf16(y3, __ldg(keep_u8 + q_hi * 64 + col + 1), kr_bf) : 0.f;
      }
      *(reinterpret_cast<uint32_t*>(&sOut[swz_c<kC>(rlo_l, c8)]) + t) = vlo ? pack_bf16x2(y0, y1) : 0u;
      *(reinterpret_cast<uint32_t*>(&sOut[swz_c<kC>(rhi_l, c8)]) + t) = vhi ? pack_bf16x2(y2, y3) : 0u;
    }
    __syncthreads();
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const int64_t rg = row_base + r;
      if (rg >= T) continue;
      const int64_t og = to_orig(rg);
      if (!s_vrow[r]) {
        *(reinterpret_cast<uint4*>(z_out + og * 64) + c8) = z0;
        continue;
      }
      uint4 ov = sOut[swz_c<kC>(r, c8)];
      if constexpr (ADD_RES) {
        const uint4 rv = __ldg(reinterpret_cast<const uint4*>(z_in + og * 64) + c8);
        const uint32_t op[4] = {ov.x, ov.y, ov.z, ov.w}, rp[4] = {rv.x, rv.y, rv.z, rv.w};
        uint32_t out[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          out[p] = pack_bf16x2(bf16_lo(op[p]) + bf16_lo(rp[p]), bf16_hi(op[p]) + bf16_hi(rp[p]));
        }
        ov = make_uint4(out[0], out[1], out[2], out[3]);
      }
      *(reinterpret_cast<uint4*>(z_out + og * 64) + c8) = ov;
    }
    __syncthreads();
  }
}

template <bool ENDING, bool HAS_DROP>
__global__ void __launch_bounds__(256, 3) ta64_b3_bwd_v2_kernel(
    const bf* __restrict__ dy_base,
    int64_t dy_t_stride_bf,
    const bf* __restrict__ o_base,
    int64_t o_t_stride_bf,
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ keep_base,
    int64_t keep_t_stride_u8,
    const float* __restrict__ kr_ptr,
    const float* __restrict__ b_g,
    const bf* __restrict__ w_o,
    bf* __restrict__ do_base,
    int64_t do_t_stride_bf,
    bf* __restrict__ dqkvg_base,
    int64_t dqkvg_t_stride_bf,
    float* __restrict__ delta_base,
    int64_t delta_t_stride_f32,
    int L,
    int N_tmpl) {
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sDY = smem;             // 64 * 8 (8 KiB)
  uint4* sWo = sDY + 64 * kC;    // 64 * 8 (8 KiB)
  uint4* sOutO = sWo + 64 * kC;  // 64 * 8 (8 KiB)

  __shared__ uint8_t s_vrow[64];
  __shared__ float s_bg[64];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int n_half = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const float kr_bf = HAS_DROP ? round_bf16(__ldg(kr_ptr)) : 1.0f;

  auto to_orig = [&](int64_t r) -> int64_t {
    if (r >= T) return -1;
    if constexpr (!ENDING) return r;
    const int b = static_cast<int>(r / L);
    const int q = static_cast<int>(r - static_cast<int64_t>(b) * L);
    return static_cast<int64_t>(q) * L + b;
  };
  if (tid < 64) {
    const int64_t og = to_orig(row_base + tid);
    s_vrow[tid] = (og >= 0 && phys_live_row(og, T, L, seq_mask)) ? 1u : 0u;
    s_bg[tid] = round_bf16(__ldg(b_g + tid));
  }
  const uint4* wo4 = reinterpret_cast<const uint4*>(w_o);
  #pragma unroll
  for (int idx = tid; idx < 64 * kC; idx += 256) {
    const int k = idx >> 3, n8 = idx & 7;
    cp_async_16b(smem_u32(&sWo[swz_c<kC>(k, n8)]), wo4 + k * kC + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;
  const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);

  for (int ti = 0; ti < N_tmpl; ++ti) {
    const bf* dy_in = dy_base + static_cast<int64_t>(ti) * dy_t_stride_bf;
    const bf* o_in = o_base + static_cast<int64_t>(ti) * o_t_stride_bf;
    const bf* qkvg_in = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
    const uint8_t* keep_u8 = (HAS_DROP && keep_base) ? (keep_base + static_cast<int64_t>(ti) * keep_t_stride_u8) : nullptr;
    bf* do_out = do_base + static_cast<int64_t>(ti) * do_t_stride_bf;
    bf* dg_out = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;
    float* delta_out = delta_base + static_cast<int64_t>(ti) * delta_t_stride_f32;

    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      if (!s_vrow[r]) { sDY[swz_c<kC>(r, c8)] = z0; continue; }
      const int64_t rg = row_base + r;
      const int64_t og = to_orig(rg);
      uint4 dv = __ldg(reinterpret_cast<const uint4*>(dy_in + og * 64) + c8);
      if constexpr (HAS_DROP) {
        const int q = static_cast<int>(rg % L);
        const int ch0 = c8 * 8;
        const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
        uint32_t op[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          op[p] = pack_bf16x2(drop_div_bf16(bf16_lo(dp[p]), __ldg(keep_u8 + q * 64 + ch0 + 2 * p), kr_bf),
                              drop_div_bf16(bf16_hi(dp[p]), __ldg(keep_u8 + q * 64 + ch0 + 2 * p + 1), kr_bf));
        }
        dv = make_uint4(op[0], op[1], op[2], op[3]);
      }
      sDY[swz_c<kC>(r, c8)] = dv;
    }
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    #pragma unroll 1
    for (int k16 = 0; k16 < 4; ++k16) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sDY[swz_c<kC>(w_sub * 16 + lm_r, k16 * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldmatrix_x4(bp, smem_u32(&sWo[swz_c<kC>(n_half * 32 + np * 16 + bt_n, k16 * 2 + bt_k8)]));
        mma_m16n8k16(acc[np * 2 + 0], af, bp[0], bp[1]);
        mma_m16n8k16(acc[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    __syncthreads();  // sDY dead! Reuse sDY for dG, sOutO for dO!

    const bool vlo = (s_vrow[rlo_l] != 0u);
    const bool vhi = (s_vrow[rhi_l] != 0u);
    // Each half owns 2 heads: h = n_half * 2 + hh_sub (hh_sub = 0, 1).
    #pragma unroll
    for (int hh_sub = 0; hh_sub < 2; ++hh_sub) {
      const int h = n_half * 2 + hh_sub;
      float d_lo = 0.f, d_hi = 0.f;
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int j = hh_sub * 2 + sub;
        const int c8 = n_half * 4 + j;
        const int col = c8 * 8 + 2 * t;
        const float bg0 = s_bg[col], bg1 = s_bg[col + 1];
        const uint32_t ov_l = vlo ? *reinterpret_cast<const uint32_t*>(o_in + rlo * 64 + col) : 0u;
        const uint32_t ov_h = vhi ? *reinterpret_cast<const uint32_t*>(o_in + rhi * 64 + col) : 0u;
        const uint32_t gv_l = vlo ? *reinterpret_cast<const uint32_t*>(qkvg_in + rlo * 256 + 192 + col) : 0u;
        const uint32_t gv_h = vhi ? *reinterpret_cast<const uint32_t*>(qkvg_in + rhi * 256 + 192 + col) : 0u;
        const float sg_l0 = round_bf16(fast_sigf(round_bf16(bf16_lo(gv_l) + bg0)));
        const float sg_l1 = round_bf16(fast_sigf(round_bf16(bf16_hi(gv_l) + bg1)));
        const float sg_h0 = round_bf16(fast_sigf(round_bf16(bf16_lo(gv_h) + bg0)));
        const float sg_h1 = round_bf16(fast_sigf(round_bf16(bf16_hi(gv_h) + bg1)));
        const float do_l0 = round_bf16(acc[j][0] * sg_l0), do_l1 = round_bf16(acc[j][1] * sg_l1);
        const float do_h0 = round_bf16(acc[j][2] * sg_h0), do_h1 = round_bf16(acc[j][3] * sg_h1);
        const float ol0 = bf16_lo(ov_l), ol1 = bf16_hi(ov_l);
        const float oh0 = bf16_lo(ov_h), oh1 = bf16_hi(ov_h);
        d_lo += do_l0 * ol0 + do_l1 * ol1;
        d_hi += do_h0 * oh0 + do_h1 * oh1;
        *(reinterpret_cast<uint32_t*>(&sOutO[swz_c<kC>(rlo_l, c8)]) + t) = vlo ? pack_bf16x2(do_l0, do_l1) : 0u;
        *(reinterpret_cast<uint32_t*>(&sOutO[swz_c<kC>(rhi_l, c8)]) + t) = vhi ? pack_bf16x2(do_h0, do_h1) : 0u;
        *(reinterpret_cast<uint32_t*>(&sDY[swz_c<kC>(rlo_l, c8)]) + t) =
            vlo ? pack_bf16x2(acc[j][0] * ol0 * sg_l0 * (1.f - sg_l0), acc[j][1] * ol1 * sg_l1 * (1.f - sg_l1)) : 0u;
        *(reinterpret_cast<uint32_t*>(&sDY[swz_c<kC>(rhi_l, c8)]) + t) =
            vhi ? pack_bf16x2(acc[j][2] * oh0 * sg_h0 * (1.f - sg_h0), acc[j][3] * oh1 * sg_h1 * (1.f - sg_h1)) : 0u;
      }
      d_lo = shfl_sum4(d_lo);
      d_hi = shfl_sum4(d_hi);
      if (t == 0) {
        if (rlo < T) delta_out[static_cast<int64_t>(h) * T + rlo] = vlo ? d_lo : 0.f;
        if (rhi < T) delta_out[static_cast<int64_t>(h) * T + rhi] = vhi ? d_hi : 0.f;
      }
    }
    __syncthreads();
    store_smem_row_to_gmem_u4(do_out, 64, 0, sOutO, row_base, T, s_vrow, tid, 256);
    store_smem_row_to_gmem_u4(dg_out, 256, 192, sDY, row_base, T, s_vrow, tid, 256);
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 14h. ta64_attn_bwd_dq_4h_kernel (4-Head, 256 thr, BQ=32, BK=32, 32 KiB SMEM)
//      Reuses sB[4, 32, 64] across NB triangles AND reduces red_add_f32 NBx!
//      Grid: (cdiv(L, 32), cdiv(L, NB), N_tmpl)
// ---------------------------------------------------------------------------
template <bool ENDING, bool ALIGN8, int NB>
__global__ void __launch_bounds__(256, 2) ta64_attn_bwd_dq_4h_kernel(
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ do_base,
    int64_t do_t_stride_bf,
    const bf* __restrict__ bias_base,
    int64_t bias_t_stride_bf,
    const float* __restrict__ lse_base,
    int64_t lse_t_stride_f32,
    const float* __restrict__ delta_base,
    int64_t delta_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg_base,
    int64_t dqkvg_t_stride_bf,
    float* __restrict__ dbias_base,
    int64_t dbias_t_stride_f32,
    int L) {
  constexpr int kBQ = 32, kBK = 32, kC = 8, kCB = 4;
  extern __shared__ uint4 smem[];
  uint4* sQ = smem;                     // 2 * 32 * 8 (8 KiB)
  uint4* sDO = sQ + 2 * kBQ * kC;       // 2 * 32 * 8 (8 KiB)
  uint4* sK = sDO + 2 * kBQ * kC;       // 2 * 32 * 8 (8 KiB)
  uint4* sV = sK + 2 * kBK * kC;        // 2 * 32 * 8 (8 KiB)
  uint4* sB = sV + 2 * kBK * kC;        // 4 * 32 * 4 (8 KiB) -> total 40 KiB!

  __shared__ uint8_t s_kvalid[2][kBK];
  __shared__ float s_lse_b[NB][4][kBQ];
  __shared__ float s_del_b[NB][4][kBQ];
  __shared__ uint8_t s_qflag[NB][kBQ];  // bit0 = q_phys, bit1 = allm

  const int ti = blockIdx.z;
  const bf* qkvg = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  const bf* do_in = do_base + static_cast<int64_t>(ti) * do_t_stride_bf;
  const bf* bias = bias_base + static_cast<int64_t>(ti) * bias_t_stride_bf;
  const float* lse_in = lse_base + static_cast<int64_t>(ti) * lse_t_stride_f32;
  const float* delta_in = delta_base + static_cast<int64_t>(ti) * delta_t_stride_f32;
  bf* dqkvg_out = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;
  float* dbias_f32 = dbias_base + static_cast<int64_t>(ti) * dbias_t_stride_f32;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int h = wid & 3;
  const int qt = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int q_base = blockIdx.x * kBQ;
  const int b0 = blockIdx.y * NB;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int qlo_l = qt * 16 + g, qhi_l = qlo_l + 8;
  const int qlo = q_base + qlo_l, qhi = q_base + qhi_l;

  // Preload q flags, lse, delta for all NB triangles (tiny!).
  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    const int b = b0 + bb;
    if (b < L) {
      const int64_t b_row = static_cast<int64_t>(b) * L;
      if (tid < kBQ) {
        const int q = q_base + tid;
        const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
        s_qflag[bb][tid] = ok ? 1u : 0u;
      }
      if (tid < 4 * kBQ) {
        const int hh = tid >> 5;
        const int qr = tid & 31;
        const int q = q_base + qr;
        const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
        const float lv = ok ? __ldg(lse_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
        s_lse_b[bb][hh][qr] = lv;
        s_del_b[bb][hh][qr] = ok ? __ldg(delta_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
      }
    } else if (tid < kBQ) {
      s_qflag[bb][tid] = 0u;
    }
  }
  __syncthreads();

  float dq_acc[NB][2][4];
  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    dq_acc[bb][0][0] = dq_acc[bb][0][1] = dq_acc[bb][0][2] = dq_acc[bb][0][3] = 0.f;
    dq_acc[bb][1][0] = dq_acc[bb][1][1] = dq_acc[bb][1][2] = dq_acc[bb][1][3] = 0.f;
  }

  uint4* sBh = sB + h * (kBQ * kCB);
  for (int k0 = 0; k0 < L; k0 += kBK) {
    // Load sB[4, 32, 32] ONCE for all NB triangles!
    if constexpr (ALIGN8) {
      #pragma unroll
      for (int idx = tid; idx < 4 * kBQ * kCB; idx += 256) {
        const int hh = idx >> 7;
        const int rem = idx & 127;
        const int r = rem >> 2, c8 = rem & 3;
        const int q = q_base + r, k = k0 + c8 * 8;
        const bool ok = (q < L) && (k < L);
        const bf* bp = bias + static_cast<int64_t>(hh) * T + (ok ? (static_cast<int64_t>(q) * L + k) : 0);
        cp_async_16b_z(smem_u32(&sB[hh * (kBQ * kCB) + swz_c<kCB>(r, c8)]), bp, ok);
      }
    } else {
      for (int idx = tid; idx < 4 * kBQ * kBK; idx += 256) {
        const int hh = idx >> 10;
        const int rem = idx & 1023;
        const int r = rem >> 5, c = rem & 31;
        const int q = q_base + r, k = k0 + c;
        bf* sbb = reinterpret_cast<bf*>(sB + hh * (kBQ * kCB));
        sbb[r * kBK + c] = (q < L && k < L)
            ? __ldg(bias + static_cast<int64_t>(hh) * T + static_cast<int64_t>(q) * L + k)
            : __float2bfloat16_rn(0.f);
      }
    }
    cp_async_commit();

    float db_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) db_acc[nt][0] = db_acc[nt][1] = db_acc[nt][2] = db_acc[nt][3] = 0.f;

    auto issue_bb = [&](int stage, int bbi, int b_val) {
      const int64_t br = static_cast<int64_t>(b_val) * L;
      if (tid < kBK) {
        const int k = k0 + tid;
        s_kvalid[stage][tid] = (k < L && logic_live_ij(ENDING ? k : b_val, ENDING ? b_val : k, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
      }
      uint4* sQs = sQ + stage * (kBQ * kC);
      uint4* sDOs = sDO + stage * (kBQ * kC);
      uint4* sKs = sK + stage * (kBK * kC);
      uint4* sVs = sV + stage * (kBK * kC);
      const int r = tid >> 3, c8 = tid & 7;
      const int q = q_base + r;
      const bool qok = (q < L) && (s_qflag[bbi][r] != 0u);
      const int64_t qro = qok ? ((br + q) * 256) : 0;
      cp_async_16b_z(smem_u32(&sQs[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + qro) + c8, qok);
      cp_async_16b_z(smem_u32(&sDOs[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(do_in + (qok ? ((br + q) * 64) : 0)) + c8, qok);
      const int k = k0 + r;
      const bool kok = (k < L) && phys_live_ij(ENDING ? k : b_val, ENDING ? b_val : k, L, seq_mask);
      const int64_t kro = kok ? ((br + k) * 256) : 0;
      cp_async_16b_z(smem_u32(&sKs[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + kro + 64) + c8, kok);
      cp_async_16b_z(smem_u32(&sVs[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + kro + 128) + c8, kok);
    };

    // Overlap sB and bb=0 prefetch into a single wait/barrier!
    if (b0 < L) issue_bb(0, 0, b0);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    int cs = 0;
    #pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
      const int b = b0 + bb;
      if (b >= L) break;
      const int ns = cs ^ 1;
      const int next_b = b0 + bb + 1;
      const bool has_next = (bb + 1 < NB) && (next_b < L);
      if (has_next) {
        issue_bb(ns, bb + 1, next_b);
        cp_async_commit();
      }
      uint4* sQc = sQ + cs * (kBQ * kC);
      uint4* sDOc = sDO + cs * (kBQ * kC);
      uint4* sKc = sK + cs * (kBK * kC);
      uint4* sVc = sV + cs * (kBK * kC);

      uint32_t qf[4], dof[4];
      ldmatrix_x4(qf, smem_u32(&sQc[swz_c<kC>(qt * 16 + lm_r, h * 2 + lm_c8)]));
      ldmatrix_x4(dof, smem_u32(&sDOc[swz_c<kC>(qt * 16 + lm_r, h * 2 + lm_c8)]));

      const bool qlo_p = (s_qflag[bb][qlo_l] != 0u);
      const bool qhi_p = (s_qflag[bb][qhi_l] != 0u);
      const float lse_lo = qlo_p ? s_lse_b[bb][h][qlo_l] : 0.f;
      const float lse_hi = qhi_p ? s_lse_b[bb][h][qhi_l] : 0.f;
      const bool allm_lo = qlo_p && (lse_lo < kAllMaskedLseThresh);
      const bool allm_hi = qhi_p && (lse_hi < kAllMaskedLseThresh);
      const float del_lo = qlo_p ? s_del_b[bb][h][qlo_l] : 0.f;
      const float del_hi = qhi_p ? s_del_b[bb][h][qhi_l] : 0.f;

      // Process kt=0,1 with unroll 1 to keep s/dp live regs low (0 B spills on all 5 arches even for NB=4!).
      #pragma unroll 1
      for (int kt = 0; kt < 2; ++kt) {
        float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        float dp[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        uint32_t bk[4], bv[4];
        ldmatrix_x4(bk, smem_u32(&sKc[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
        ldmatrix_x4(bv, smem_u32(&sVc[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
        mma_m16n8k16(s[0], qf, bk[0], bk[1]);
        mma_m16n8k16(s[1], qf, bk[2], bk[3]);
        mma_m16n8k16(dp[0], dof, bv[0], bv[1]);
        mma_m16n8k16(dp[1], dof, bv[2], bv[3]);

        uint32_t dsf[4];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int nt = kt * 2 + sub;
          const int c0 = nt * 8 + 2 * t;
          const int ka = k0 + c0, kb = ka + 1;
          const float mb0 = s_kvalid[cs][c0] ? 0.f : kMaskBias;
          const float mb1 = s_kvalid[cs][c0 + 1] ? 0.f : kMaskBias;
          float bv_l0, bv_l1, bv_h0, bv_h1;
          if constexpr (ALIGN8) {
            const uint32_t bl = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(qlo_l, nt)]) + t);
            const uint32_t bh = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(qhi_l, nt)]) + t);
            bv_l0 = bf16_lo(bl); bv_l1 = bf16_hi(bl);
            bv_h0 = bf16_lo(bh); bv_h1 = bf16_hi(bh);
          } else {
            const bf* sbb = reinterpret_cast<const bf*>(sBh);
            bv_l0 = __bfloat162float(sbb[qlo_l * kBK + c0]);
            bv_l1 = __bfloat162float(sbb[qlo_l * kBK + c0 + 1]);
            bv_h0 = __bfloat162float(sbb[qhi_l * kBK + c0]);
            bv_h1 = __bfloat162float(sbb[qhi_l * kBK + c0 + 1]);
          }
          const float r0 = s[sub][0] * kAttnScale16 + bv_l0 + mb0;
          const float r1 = s[sub][1] * kAttnScale16 + bv_l1 + mb1;
          const float r2 = s[sub][2] * kAttnScale16 + bv_h0 + mb0;
          const float r3 = s[sub][3] * kAttnScale16 + bv_h1 + mb1;
          const bool ok0 = qlo_p && !allm_lo && (ka < L) && (r0 >= -kLogitClip) && (r0 <= kLogitClip);
          const bool ok1 = qlo_p && !allm_lo && (kb < L) && (r1 >= -kLogitClip) && (r1 <= kLogitClip);
          const bool ok2 = qhi_p && !allm_hi && (ka < L) && (r2 >= -kLogitClip) && (r2 <= kLogitClip);
          const bool ok3 = qhi_p && !allm_hi && (kb < L) && (r3 >= -kLogitClip) && (r3 <= kLogitClip);
          const float ds0 = ok0 ? (exp2_approx((r0 - lse_lo) * kLog2E) * (dp[sub][0] - del_lo)) : 0.f;
          const float ds1 = ok1 ? (exp2_approx((r1 - lse_lo) * kLog2E) * (dp[sub][1] - del_lo)) : 0.f;
          const float ds2 = ok2 ? (exp2_approx((r2 - lse_hi) * kLog2E) * (dp[sub][2] - del_hi)) : 0.f;
          const float ds3 = ok3 ? (exp2_approx((r3 - lse_hi) * kLog2E) * (dp[sub][3] - del_hi)) : 0.f;
          // Constant-indexed update avoids dynamic array local-memory stack frame!
          if (kt == 0) {
            if (sub == 0) { db_acc[0][0] += ds0; db_acc[0][1] += ds1; db_acc[0][2] += ds2; db_acc[0][3] += ds3; }
            else          { db_acc[1][0] += ds0; db_acc[1][1] += ds1; db_acc[1][2] += ds2; db_acc[1][3] += ds3; }
          } else {
            if (sub == 0) { db_acc[2][0] += ds0; db_acc[2][1] += ds1; db_acc[2][2] += ds2; db_acc[2][3] += ds3; }
            else          { db_acc[3][0] += ds0; db_acc[3][1] += ds1; db_acc[3][2] += ds2; db_acc[3][3] += ds3; }
          }
          dsf[sub * 2 + 0] = pack_bf16x2(ds0 * kAttnScale16, ds1 * kAttnScale16);
          dsf[sub * 2 + 1] = pack_bf16x2(ds2 * kAttnScale16, ds3 * kAttnScale16);
        }
        uint32_t bp[4];
        ldmatrix_x4_trans(bp, smem_u32(&sKc[swz_c<kC>(kt * 16 + lm_r, h * 2 + lm_c8)]));
        mma_m16n8k16(dq_acc[bb][0], dsf, bp[0], bp[1]);
        mma_m16n8k16(dq_acc[bb][1], dsf, bp[2], bp[3]);
      }
      if (has_next) {
        cp_async_wait<0>();
        cs = ns;
      }
      __syncthreads();
    }

    // Issue NBx fewer global atomic reductions into dbias_f32!
    float* db_base = dbias_f32 + static_cast<int64_t>(h) * T;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = nt * 8 + 2 * t;
      const int ka = k0 + c0, kb = ka + 1;
      if (qlo < L) {
        if constexpr (ALIGN8) {
          if (ka < L) red_add_f32x2(db_base + static_cast<int64_t>(qlo) * L + ka, db_acc[nt][0], db_acc[nt][1]);
        } else {
          if (ka < L && db_acc[nt][0] != 0.f) red_add_f32(db_base + static_cast<int64_t>(qlo) * L + ka, db_acc[nt][0]);
          if (kb < L && db_acc[nt][1] != 0.f) red_add_f32(db_base + static_cast<int64_t>(qlo) * L + kb, db_acc[nt][1]);
        }
      }
      if (qhi < L) {
        if constexpr (ALIGN8) {
          if (ka < L) red_add_f32x2(db_base + static_cast<int64_t>(qhi) * L + ka, db_acc[nt][2], db_acc[nt][3]);
        } else {
          if (ka < L && db_acc[nt][2] != 0.f) red_add_f32(db_base + static_cast<int64_t>(qhi) * L + ka, db_acc[nt][2]);
          if (kb < L && db_acc[nt][3] != 0.f) red_add_f32(db_base + static_cast<int64_t>(qhi) * L + kb, db_acc[nt][3]);
        }
      }
    }
  }

  // Coalesced uint4 stores of dQ[b, q, 0:64] via dead sQ!
  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    const int b = b0 + bb;
    if (b >= L) break;
    const bool qlo_p = (s_qflag[bb][qlo_l] != 0u);
    const bool qhi_p = (s_qflag[bb][qhi_l] != 0u);
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int c8 = h * 2 + d;
      *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(qlo_l, c8)]) + t) =
          qlo_p ? pack_bf16x2(dq_acc[bb][d][0], dq_acc[bb][d][1]) : 0u;
      *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(qhi_l, c8)]) + t) =
          qhi_p ? pack_bf16x2(dq_acc[bb][d][2], dq_acc[bb][d][3]) : 0u;
    }
    __syncthreads();
    const int r = tid >> 3, c8 = tid & 7;
    const int q = q_base + r;
    if (q < L) {
      const int64_t b_row = static_cast<int64_t>(b) * L;
      *(reinterpret_cast<uint4*>(dqkvg_out + (b_row + q) * 256) + c8) =
          s_qflag[bb][r] ? sQ[swz_c<kC>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 14i. ta64_attn_bwd_dkv_4h_kernel (4-Head, 256 thr, BK=32, BQ=32, 24 KiB SMEM)
//      100% coalesced K/V/Q/DO/dK/dV + ldmatrix_x4_trans on sB (0 scalar b16!)
//      Reuses sB[4, 32, 32] across NB triangles!
//      Grid: (cdiv(L, 32), cdiv(L, NB), N_tmpl)
// ---------------------------------------------------------------------------
template <bool ENDING, bool ALIGN8, int NB>
__global__ void __launch_bounds__(256, 2) ta64_attn_bwd_dkv_4h_kernel(
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ do_base,
    int64_t do_t_stride_bf,
    const bf* __restrict__ bias_base,
    int64_t bias_t_stride_bf,
    const float* __restrict__ lse_base,
    int64_t lse_t_stride_f32,
    const float* __restrict__ delta_base,
    int64_t delta_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg_base,
    int64_t dqkvg_t_stride_bf,
    int L) {
  constexpr int kBK = 32, kBQ = 32, kC = 8, kCB = 4;
  extern __shared__ uint4 smem[];
  uint4* sK = smem;                     // 32 * 8 (4 KiB)
  uint4* sV = sK + kBK * kC;            // 32 * 8 (4 KiB)
  uint4* sQ = sV + kBK * kC;            // 32 * 8 (4 KiB)
  uint4* sDO = sQ + kBQ * kC;           // 32 * 8 (4 KiB)
  uint4* sB = sDO + kBQ * kC;           // 4 * 32 * 4 (8 KiB) -> total 24 KiB!

  __shared__ float s_lse[4][kBQ];
  __shared__ float s_del[4][kBQ];
  __shared__ uint8_t s_qphys[kBQ];
  __shared__ uint8_t s_kphys[NB][kBK];
  __shared__ uint8_t s_klogic[NB][kBK];
  __shared__ float s_inv_L;

  const int ti = blockIdx.z;
  const bf* qkvg = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  const bf* do_in = do_base + static_cast<int64_t>(ti) * do_t_stride_bf;
  const bf* bias = bias_base + static_cast<int64_t>(ti) * bias_t_stride_bf;
  const float* lse_in = lse_base + static_cast<int64_t>(ti) * lse_t_stride_f32;
  const float* delta_in = delta_base + static_cast<int64_t>(ti) * delta_t_stride_f32;
  bf* dqkvg_out = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int h = wid & 3;
  const int kt_w = wid >> 2;  // 0..1 (16 keys each -> 32 keys/head)
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int k_base = blockIdx.x * kBK;
  const int b0 = blockIdx.y * NB;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int klo_l = kt_w * 16 + g, khi_l = klo_l + 8;

  if (tid == 0) s_inv_L = 1.f / static_cast<float>(L);
  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    const int b = b0 + bb;
    if (tid < kBK) {
      const int k = k_base + tid;
      const bool kp = (b < L && k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
      const bool kl = kp && logic_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask, pair_mask_2d);
      s_kphys[bb][tid] = kp ? 1u : 0u;
      s_klogic[bb][tid] = kl ? 1u : 0u;
    }
  }
  __syncthreads();

  float dk_acc[NB][2][4], dv_acc[NB][2][4];
  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    dk_acc[bb][0][0] = dk_acc[bb][0][1] = dk_acc[bb][0][2] = dk_acc[bb][0][3] = 0.f;
    dk_acc[bb][1][0] = dk_acc[bb][1][1] = dk_acc[bb][1][2] = dk_acc[bb][1][3] = 0.f;
    dv_acc[bb][0][0] = dv_acc[bb][0][1] = dv_acc[bb][0][2] = dv_acc[bb][0][3] = 0.f;
    dv_acc[bb][1][0] = dv_acc[bb][1][1] = dv_acc[bb][1][2] = dv_acc[bb][1][3] = 0.f;
  }

  uint4* sBh = sB + h * (kBQ * kCB);
  for (int q0 = 0; q0 < L; q0 += kBQ) {
    // Load sB[4, 32, 32] ONCE for all NB triangles!
    if constexpr (ALIGN8) {
      #pragma unroll
      for (int idx = tid; idx < 4 * kBQ * kCB; idx += 256) {
        const int hh = idx >> 7;
        const int rem = idx & 127;
        const int r = rem >> 2, c8 = rem & 3;
        const int q = q0 + r, k = k_base + c8 * 8;
        const bool ok = (q < L) && (k < L);
        const bf* bp = bias + static_cast<int64_t>(hh) * T + (ok ? (static_cast<int64_t>(q) * L + k) : 0);
        cp_async_16b_z(smem_u32(&sB[hh * (kBQ * kCB) + swz_c<kCB>(r, c8)]), bp, ok);
      }
    } else {
      for (int idx = tid; idx < 4 * kBQ * kBK; idx += 256) {
        const int hh = idx >> 10;
        const int rem = idx & 1023;
        const int r = rem >> 5, c = rem & 31;
        const int q = q0 + r, k = k_base + c;
        bf* sbb = reinterpret_cast<bf*>(sB + hh * (kBQ * kCB));
        sbb[r * kBK + c] = (q < L && k < L)
            ? __ldg(bias + static_cast<int64_t>(hh) * T + static_cast<int64_t>(q) * L + k)
            : __float2bfloat16_rn(0.f);
      }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // Process kt=0,1 separately (loads b_tr per kt from SMEM -> frees 24 regs, 0 B spills on sm_120a with NB=2!).
    #pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
      const int b = b0 + bb;
      if (b >= L) break;
      const int64_t b_row = static_cast<int64_t>(b) * L;
      if (tid < kBQ) {
        const int q = q0 + tid;
        s_qphys[tid] = (q < L && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask)) ? 1u : 0u;
      }
      if (tid < 4 * kBQ) {
        const int hh = tid >> 5;
        const int qr = tid & 31;
        const int q = q0 + qr;
        const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
        s_lse[hh][qr] = ok ? __ldg(lse_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
        s_del[hh][qr] = ok ? __ldg(delta_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
      }
      {
        const int r = tid >> 3, c8 = tid & 7;
        const int k = k_base + r;
        const bool kok = (s_kphys[bb][r] != 0u);
        const int64_t kro = kok ? ((b_row + k) * 256) : 0;
        cp_async_16b_z(smem_u32(&sK[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(qkvg + kro + 64) + c8, kok);
        cp_async_16b_z(smem_u32(&sV[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(qkvg + kro + 128) + c8, kok);
        const int q = q0 + r;
        const bool qok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
        const int64_t qro = qok ? ((b_row + q) * 256) : 0;
        cp_async_16b_z(smem_u32(&sQ[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(qkvg + qro) + c8, qok);
        cp_async_16b_z(smem_u32(&sDO[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(do_in + (qok ? ((b_row + q) * 64) : 0)) + c8, qok);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

      uint32_t kf[4], vf[4];
      ldmatrix_x4(kf, smem_u32(&sK[swz_c<kC>(kt_w * 16 + lm_r, h * 2 + lm_c8)]));
      ldmatrix_x4(vf, smem_u32(&sV[swz_c<kC>(kt_w * 16 + lm_r, h * 2 + lm_c8)]));

      const bool klo_p = (s_kphys[bb][klo_l] != 0u);
      const bool khi_p = (s_kphys[bb][khi_l] != 0u);
      const float mb_lo = s_klogic[bb][klo_l] ? 0.f : kMaskBias;
      const float mb_hi = s_klogic[bb][khi_l] ? 0.f : kMaskBias;
      const float inv_L = s_inv_L;

      #pragma unroll 1
      for (int kt = 0; kt < 2; ++kt) {
        float st[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        float dpt[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        {
          uint32_t bq[4], bdo[4];
          ldmatrix_x4(bq, smem_u32(&sQ[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
          ldmatrix_x4(bdo, smem_u32(&sDO[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
          mma_m16n8k16(st[0], kf, bq[0], bq[1]);
          mma_m16n8k16(st[1], kf, bq[2], bq[3]);
          mma_m16n8k16(dpt[0], vf, bdo[0], bdo[1]);
          mma_m16n8k16(dpt[1], vf, bdo[2], bdo[3]);
        }
        uint32_t b_tr[4];
        if constexpr (ALIGN8) {
          ldmatrix_x4_trans(b_tr, smem_u32(&sBh[swz_c<kCB>(kt * 16 + lm_r, kt_w * 2 + lm_c8)]));
        }
        uint32_t ptf[4], dstf[4];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int nt = kt * 2 + sub;
          const int qr0 = nt * 8 + 2 * t;
          const int qr1 = qr0 + 1;
          const bool ok_q0 = (s_qphys[qr0] != 0u);
          const bool ok_q1 = (s_qphys[qr1] != 0u);
          const float lse0 = s_lse[h][qr0], lse1 = s_lse[h][qr1];
          const float del0 = s_del[h][qr0], del1 = s_del[h][qr1];
          const bool allm_q0 = ok_q0 && (lse0 < kAllMaskedLseThresh);
          const bool allm_q1 = ok_q1 && (lse1 < kAllMaskedLseThresh);
          float bl0, bl1, bh0, bh1;
          if constexpr (ALIGN8) {
            const uint32_t plo = b_tr[sub];
            const uint32_t phi = b_tr[sub + 2];
            bl0 = bf16_lo(plo); bl1 = bf16_hi(plo);
            bh0 = bf16_lo(phi); bh1 = bf16_hi(phi);
          } else {
            const bf* sbb = reinterpret_cast<const bf*>(sBh);
            bl0 = __bfloat162float(sbb[qr0 * kBK + klo_l]);
            bl1 = __bfloat162float(sbb[qr1 * kBK + klo_l]);
            bh0 = __bfloat162float(sbb[qr0 * kBK + khi_l]);
            bh1 = __bfloat162float(sbb[qr1 * kBK + khi_l]);
          }
          const float r0 = st[sub][0] * kAttnScale16 + bl0 + mb_lo;
          const float r1 = st[sub][1] * kAttnScale16 + bl1 + mb_lo;
          const float r2 = st[sub][2] * kAttnScale16 + bh0 + mb_hi;
          const float r3 = st[sub][3] * kAttnScale16 + bh1 + mb_hi;
          const bool v0 = klo_p && ok_q0 && !allm_q0 && (r0 >= -kLogitClip) && (r0 <= kLogitClip);
          const bool v1 = klo_p && ok_q1 && !allm_q1 && (r1 >= -kLogitClip) && (r1 <= kLogitClip);
          const bool v2 = khi_p && ok_q0 && !allm_q0 && (r2 >= -kLogitClip) && (r2 <= kLogitClip);
          const bool v3 = khi_p && ok_q1 && !allm_q1 && (r3 >= -kLogitClip) && (r3 <= kLogitClip);
          const float p0 = (klo_p && ok_q0) ? (allm_q0 ? inv_L : exp2_approx((fminf(fmaxf(r0, -kLogitClip), kLogitClip) - lse0) * kLog2E)) : 0.f;
          const float p1 = (klo_p && ok_q1) ? (allm_q1 ? inv_L : exp2_approx((fminf(fmaxf(r1, -kLogitClip), kLogitClip) - lse1) * kLog2E)) : 0.f;
          const float p2 = (khi_p && ok_q0) ? (allm_q0 ? inv_L : exp2_approx((fminf(fmaxf(r2, -kLogitClip), kLogitClip) - lse0) * kLog2E)) : 0.f;
          const float p3 = (khi_p && ok_q1) ? (allm_q1 ? inv_L : exp2_approx((fminf(fmaxf(r3, -kLogitClip), kLogitClip) - lse1) * kLog2E)) : 0.f;
          ptf[sub * 2 + 0] = pack_bf16x2(p0, p1);
          ptf[sub * 2 + 1] = pack_bf16x2(p2, p3);
          dstf[sub * 2 + 0] = pack_bf16x2(v0 ? (p0 * (dpt[sub][0] - del0) * kAttnScale16) : 0.f,
                                          v1 ? (p1 * (dpt[sub][1] - del1) * kAttnScale16) : 0.f);
          dstf[sub * 2 + 1] = pack_bf16x2(v2 ? (p2 * (dpt[sub][2] - del0) * kAttnScale16) : 0.f,
                                          v3 ? (p3 * (dpt[sub][3] - del1) * kAttnScale16) : 0.f);
        }
        uint32_t bdo[4], bq[4];
        ldmatrix_x4_trans(bdo, smem_u32(&sDO[swz_c<kC>(kt * 16 + lm_r, h * 2 + lm_c8)]));
        ldmatrix_x4_trans(bq, smem_u32(&sQ[swz_c<kC>(kt * 16 + lm_r, h * 2 + lm_c8)]));
        mma_m16n8k16(dv_acc[bb][0], ptf, bdo[0], bdo[1]);
        mma_m16n8k16(dv_acc[bb][1], ptf, bdo[2], bdo[3]);
        mma_m16n8k16(dk_acc[bb][0], dstf, bq[0], bq[1]);
        mma_m16n8k16(dk_acc[bb][1], dstf, bq[2], bq[3]);
      }
      __syncthreads();
    }
  }

  // Coalesced uint4 stores of dK[b, k, 0:64] and dV[b, k, 0:64] via dead sK/sV!
  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    const int b = b0 + bb;
    if (b >= L) break;
    const bool klo_p = (s_kphys[bb][klo_l] != 0u);
    const bool khi_p = (s_kphys[bb][khi_l] != 0u);
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int c8 = h * 2 + d;
      *(reinterpret_cast<uint32_t*>(&sK[swz_c<kC>(klo_l, c8)]) + t) =
          klo_p ? pack_bf16x2(dk_acc[bb][d][0], dk_acc[bb][d][1]) : 0u;
      *(reinterpret_cast<uint32_t*>(&sK[swz_c<kC>(khi_l, c8)]) + t) =
          khi_p ? pack_bf16x2(dk_acc[bb][d][2], dk_acc[bb][d][3]) : 0u;
      *(reinterpret_cast<uint32_t*>(&sV[swz_c<kC>(klo_l, c8)]) + t) =
          klo_p ? pack_bf16x2(dv_acc[bb][d][0], dv_acc[bb][d][1]) : 0u;
      *(reinterpret_cast<uint32_t*>(&sV[swz_c<kC>(khi_l, c8)]) + t) =
          khi_p ? pack_bf16x2(dv_acc[bb][d][2], dv_acc[bb][d][3]) : 0u;
    }
    __syncthreads();
    const int r = tid >> 3, c8 = tid & 7;
    const int k = k_base + r;
    if (k < L) {
      const int64_t b_row = static_cast<int64_t>(b) * L;
      const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
      const bool ok = (s_kphys[bb][r] != 0u);
      *(reinterpret_cast<uint4*>(dqkvg_out + (b_row + k) * 256 + 64) + c8) = ok ? sK[swz_c<kC>(r, c8)] : z0;
      *(reinterpret_cast<uint4*>(dqkvg_out + (b_row + k) * 256 + 128) + c8) = ok ? sV[swz_c<kC>(r, c8)] : z0;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 14j. ta64_b1_bwd_v2_kernel (256 thr, BM=64, 32 KiB SMEM, grid.y = N_tmpl)
//      2 tiles in parallel: (dQ, dK) then (dV, dG)! Coalesced uint4 loads!
// ---------------------------------------------------------------------------
template <bool ENDING, bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2) ta64_b1_bwd_v2_kernel(
    const bf* __restrict__ dqkvg_base,
    int64_t dqkvg_t_stride_bf,
    const float* __restrict__ dbias_base,
    int64_t dbias_t_stride_f32,
    const bf* __restrict__ z_in_base,
    int64_t z_in_t_stride_bf,
    const float* __restrict__ st_in_base,
    int64_t st_in_t_stride_f32,
    const bf* __restrict__ dy_base,
    int64_t dy_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const bf* __restrict__ w_qkvg,
    const bf* __restrict__ w_b,
    bf* dz_in_base,
    int64_t dz_t_stride_bf,
    int L,
    float eps,
    const float* __restrict__ dq_f32_base = nullptr,
    int64_t dq_f32_t_stride_f32 = 0) {
  (void)eps;
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sY0 = smem;             // 64 * 8 (8 KiB)
  uint4* sY1 = sY0 + 64 * kC;    // 64 * 8 (8 KiB)
  uint4* sW0 = sY1 + 64 * kC;    // 64 * 8 (8 KiB)
  uint4* sW1 = sW0 + 64 * kC;    // 64 * 8 (8 KiB)

  __shared__ uint8_t s_vrow[64];
  __shared__ float s_wb[64 * 4];

  const int ti = blockIdx.y;
  const bf* dqkvg_in = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;
  const float* dbias_f32 = dbias_base + static_cast<int64_t>(ti) * dbias_t_stride_f32;
  const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_t_stride_bf;
  const float* st_in_r = st_in_base + static_cast<int64_t>(ti) * st_in_t_stride_f32;
  const bf* dy_in = dy_base + static_cast<int64_t>(ti) * dy_t_stride_bf;
  bf* dz_in_out = dz_in_base + static_cast<int64_t>(ti) * dz_t_stride_bf;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int half_w = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;

  auto to_orig = [&](int64_t r) -> int64_t {
    if (r >= T) return -1;
    if constexpr (!ENDING) return r;
    const int b = static_cast<int>(r / L);
    const int q = static_cast<int>(r - static_cast<int64_t>(b) * L);
    return static_cast<int64_t>(q) * L + b;
  };
  if (tid < 64) {
    const int64_t og = to_orig(row_base + tid);
    s_vrow[tid] = (og >= 0 && phys_live_row(og, T, L, seq_mask)) ? 1u : 0u;
  }
  s_wb[tid] = __bfloat162float(__ldg(w_b + tid));
  __syncthreads();

  float acc_dxn[8][4];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc_dxn[j][0] = acc_dxn[j][1] = acc_dxn[j][2] = acc_dxn[j][3] = 0.f;

  const bool vlo = (s_vrow[rlo_l] != 0u);
  const bool vhi = (s_vrow[rhi_l] != 0u);
  if (half_w == 0) {
    float dbl[4] = {0.f, 0.f, 0.f, 0.f}, dbh[4] = {0.f, 0.f, 0.f, 0.f};
    if (vlo) {
      #pragma unroll
      for (int h = 0; h < 4; ++h) dbl[h] = __ldg(dbias_f32 + static_cast<int64_t>(h) * T + rlo);
    }
    if (vhi) {
      #pragma unroll
      for (int h = 0; h < 4; ++h) dbh[h] = __ldg(dbias_f32 + static_cast<int64_t>(h) * T + rhi);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + 2 * t;
      #pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float w0 = s_wb[col * 4 + h], w1 = s_wb[(col + 1) * 4 + h];
        acc_dxn[j][0] += dbl[h] * w0; acc_dxn[j][1] += dbl[h] * w1;
        acc_dxn[j][2] += dbh[h] * w0; acc_dxn[j][3] += dbh[h] * w1;
      }
    }
  }

  const uint4* wq4 = reinterpret_cast<const uint4*>(w_qkvg);
  #pragma unroll 1
  for (int pair = 0; pair < 2; ++pair) {
    const int col0 = (pair * 2) * 64, col1 = col0 + 64;
    const int n8_0 = (pair * 2) * kC, n8_1 = n8_0 + kC;
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const bool ok = (s_vrow[r] != 0u);
      const int64_t rg = ok ? (row_base + r) : 0;
      if (pair == 0 && dq_f32_base != nullptr) {
        if (ok) {
          const float* dp = dq_f32_base + static_cast<int64_t>(ti) * dq_f32_t_stride_f32 + rg * 64 + c8 * 8;
          const float4 d0 = __ldg(reinterpret_cast<const float4*>(dp));
          const float4 d1 = __ldg(reinterpret_cast<const float4*>(dp + 4));
          sY0[swz_c<kC>(r, c8)] = make_uint4(
              pack_bf16x2(d0.x, d0.y), pack_bf16x2(d0.z, d0.w),
              pack_bf16x2(d1.x, d1.y), pack_bf16x2(d1.z, d1.w));
        } else {
          sY0[swz_c<kC>(r, c8)] = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        cp_async_16b_z(smem_u32(&sY0[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(dqkvg_in + rg * 256 + col0) + c8, ok);
      }
      cp_async_16b_z(smem_u32(&sY1[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(dqkvg_in + rg * 256 + col1) + c8, ok);
      cp_async_16b(smem_u32(&sW0[swz_c<kC>(r, c8)]), wq4 + r * 32 + n8_0 + c8);
      cp_async_16b(smem_u32(&sW1[swz_c<kC>(r, c8)]), wq4 + r * 32 + n8_1 + c8);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    warp_gemm_bwd_wT_acc<64, 64>(acc_dxn, half_w ? sY1 : sY0, w_sub * 16, half_w ? sW1 : sW0, lane);
    __syncthreads();
  }

  // Merge half_w=0 and half_w=1 in EXACT FP32 via dead 16 KiB sW0/sW1 -> sY0!
  float* sH1f = reinterpret_cast<float*>(sW0);
  if (half_w == 1) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + 2 * t;
      sH1f[rlo_l * 64 + col] = acc_dxn[j][0];
      sH1f[rlo_l * 64 + col + 1] = acc_dxn[j][1];
      sH1f[rhi_l * 64 + col] = acc_dxn[j][2];
      sH1f[rhi_l * 64 + col + 1] = acc_dxn[j][3];
    }
  }
  __syncthreads();
  if (half_w == 0) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + 2 * t;
      *(reinterpret_cast<uint32_t*>(&sY0[swz_c<kC>(rlo_l, j)]) + t) =
          pack_bf16x2(acc_dxn[j][0] + sH1f[rlo_l * 64 + col],
                      acc_dxn[j][1] + sH1f[rlo_l * 64 + col + 1]);
      *(reinterpret_cast<uint32_t*>(&sY0[swz_c<kC>(rhi_l, j)]) + t) =
          pack_bf16x2(acc_dxn[j][2] + sH1f[rhi_l * 64 + col],
                      acc_dxn[j][3] + sH1f[rhi_l * 64 + col + 1]);
    }
  }
  __syncthreads();

  if (half_w == 0) {
    const int64_t olo = to_orig(rlo), ohi = to_orig(rhi);
    const float2 sl = vlo ? __ldg(reinterpret_cast<const float2*>(st_in_r + rlo * 2)) : make_float2(0.f, 0.f);
    const float2 sh = vhi ? __ldg(reinterpret_cast<const float2*>(st_in_r + rhi * 2)) : make_float2(0.f, 0.f);
    const float4* g4 = reinterpret_cast<const float4*>(ln_s);
    uint4 xlo[2], xhi[2], dlo[2], dhi[2];
    float c1l = 0.f, c2l = 0.f, c1h = 0.f, c2h = 0.f;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t;
      xlo[u] = vlo ? __ldg(reinterpret_cast<const uint4*>(z_in + olo * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
      xhi[u] = vhi ? __ldg(reinterpret_cast<const uint4*>(z_in + ohi * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
      dlo[u] = sY0[swz_c<kC>(rlo_l, c8)];
      dhi[u] = sY0[swz_c<kC>(rhi_l, c8)];
      const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
      const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                           round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
      const uint32_t pl[4] = {xlo[u].x, xlo[u].y, xlo[u].z, xlo[u].w}, ph[4] = {xhi[u].x, xhi[u].y, xhi[u].z, xhi[u].w};
      const uint32_t ql[4] = {dlo[u].x, dlo[u].y, dlo[u].z, dlo[u].w}, qh[4] = {dhi[u].x, dhi[u].y, dhi[u].z, dhi[u].w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float dl0 = bf16_lo(ql[p]) * gv[2 * p], dl1 = bf16_hi(ql[p]) * gv[2 * p + 1];
        const float dh0 = bf16_lo(qh[p]) * gv[2 * p], dh1 = bf16_hi(qh[p]) * gv[2 * p + 1];
        c1l += dl0 + dl1;
        c2l += dl0 * (bf16_lo(pl[p]) - sl.x) * sl.y + dl1 * (bf16_hi(pl[p]) - sl.x) * sl.y;
        c1h += dh0 + dh1;
        c2h += dh0 * (bf16_lo(ph[p]) - sh.x) * sh.y + dh1 * (bf16_hi(ph[p]) - sh.x) * sh.y;
      }
    }
    c1l = shfl_sum4(c1l) * kInv64; c2l = shfl_sum4(c2l) * kInv64;
    c1h = shfl_sum4(c1h) * kInv64; c2h = shfl_sum4(c2h) * kInv64;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t;
      const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
      const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                           round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
      const uint32_t pl[4] = {xlo[u].x, xlo[u].y, xlo[u].z, xlo[u].w}, ph[4] = {xhi[u].x, xhi[u].y, xhi[u].z, xhi[u].w};
      const uint32_t ql[4] = {dlo[u].x, dlo[u].y, dlo[u].z, dlo[u].w}, qh[4] = {dhi[u].x, dhi[u].y, dhi[u].z, dhi[u].w};
      const uint4 rl = (ADD_RES && vlo) ? __ldg(reinterpret_cast<const uint4*>(dy_in + olo * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 rh = (ADD_RES && vhi) ? __ldg(reinterpret_cast<const uint4*>(dy_in + ohi * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 zl = (ADD_DZ && vlo) ? *(reinterpret_cast<const uint4*>(dz_in_out + olo * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 zh = (ADD_DZ && vhi) ? *(reinterpret_cast<const uint4*>(dz_in_out + ohi * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t rlp[4] = {rl.x, rl.y, rl.z, rl.w}, rhp[4] = {rh.x, rh.y, rh.z, rh.w};
      const uint32_t zlp[4] = {zl.x, zl.y, zl.z, zl.w}, zhp[4] = {zh.x, zh.y, zh.z, zh.w};
      uint32_t ol[4], oh[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float vl0 = 0.f, vl1 = 0.f, vh0 = 0.f, vh1 = 0.f;
        if (vlo) {
          vl0 = round_bf16((bf16_lo(ql[p]) * gv[2 * p] - c1l - (bf16_lo(pl[p]) - sl.x) * sl.y * c2l) * sl.y);
          vl1 = round_bf16((bf16_hi(ql[p]) * gv[2 * p + 1] - c1l - (bf16_hi(pl[p]) - sl.x) * sl.y * c2l) * sl.y);
          if constexpr (ADD_RES) { vl0 += bf16_lo(rlp[p]); vl1 += bf16_hi(rlp[p]); }
          if constexpr (ADD_DZ) { vl0 += bf16_lo(zlp[p]); vl1 += bf16_hi(zlp[p]); }
        }
        if (vhi) {
          vh0 = round_bf16((bf16_lo(qh[p]) * gv[2 * p] - c1h - (bf16_lo(ph[p]) - sh.x) * sh.y * c2h) * sh.y);
          vh1 = round_bf16((bf16_hi(qh[p]) * gv[2 * p + 1] - c1h - (bf16_hi(ph[p]) - sh.x) * sh.y * c2h) * sh.y);
          if constexpr (ADD_RES) { vh0 += bf16_lo(rhp[p]); vh1 += bf16_hi(rhp[p]); }
          if constexpr (ADD_DZ) { vh0 += bf16_lo(zhp[p]); vh1 += bf16_hi(zhp[p]); }
        }
        ol[p] = pack_bf16x2(vl0, vl1);
        oh[p] = pack_bf16x2(vh0, vh1);
      }
      if (olo >= 0) *(reinterpret_cast<uint4*>(dz_in_out + olo * 64) + c8) = make_uint4(ol[0], ol[1], ol[2], ol[3]);
      if (ohi >= 0) *(reinterpret_cast<uint4*>(dz_in_out + ohi * 64) + c8) = make_uint4(oh[0], oh[1], oh[2], oh[3]);
    }
  }
}

// ---------------------------------------------------------------------------
// 14k. pt64_fwd_v2_kernel & pt64_bwd_v2_kernel (256 thr, BM=64, 40 KiB, ti loop)
//      warps 0..3 execute half=0, warps 4..7 execute half=1 simultaneously!
// ---------------------------------------------------------------------------
template <bool SAVE_MASK, bool ADD_RES>
__global__ void __launch_bounds__(256, 2) pt64_fwd_v2_kernel(
    const bf* __restrict__ z_in_base,
    int64_t z_in_stride_bf,
    bf* __restrict__ z_out_base,
    int64_t z_out_stride_bf,
    uint32_t* __restrict__ relu_base,
    int64_t relu_stride_u32,
    float* __restrict__ st_base,
    int64_t st_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_o,
    const bf* __restrict__ w1,
    const float* __restrict__ b1,
    const bf* __restrict__ w2,
    const float* __restrict__ b2,
    int64_t T,
    int L,
    int N_tmpl,
    float eps) {
  constexpr int kC = 8, kH8 = 16;
  extern __shared__ uint4 smem[];
  uint4* sX = smem;               // 64 * 8 (8 KiB)
  uint4* sW1 = sX + 64 * kC;      // 64 * 16 (16 KiB)
  uint4* sW2 = sW1 + 64 * kH8;    // 128 * 8 (16 KiB)

  __shared__ uint8_t s_vrow[64];
  __shared__ float s_b1[128];
  __shared__ float s_b2[64];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int half = wid >> 2;  // 0 or 1
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;

  stage_row_live_mask(s_vrow, row_base, T, L, seq_mask, tid);
  if (tid < 128) s_b1[tid] = round_bf16(__ldg(b1 + tid));
  if (tid < 64) s_b2[tid] = round_bf16(__ldg(b2 + tid));
  const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_4 = reinterpret_cast<const uint4*>(w2);
  #pragma unroll
  for (int idx = tid; idx < 64 * kH8; idx += 256) {
    const int k = idx >> 4, n8 = idx & 15;
    cp_async_16b(smem_u32(&sW1[swz_c<kH8>(k, n8)]), w1_4 + k * kH8 + n8);
  }
  #pragma unroll
  for (int idx = tid; idx < 128 * kC; idx += 256) {
    const int k = idx >> 3, n8 = idx & 7;
    cp_async_16b(smem_u32(&sW2[swz_c<kC>(k, n8)]), w2_4 + k * kC + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  for (int ti = 0; ti < N_tmpl; ++ti) {
    const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_stride_bf;
    bf* z_out = z_out_base + static_cast<int64_t>(ti) * z_out_stride_bf;
    uint32_t* relu_mask_u32 = (SAVE_MASK && relu_base) ? (relu_base + static_cast<int64_t>(ti) * relu_stride_u32) : nullptr;
    float* st_in_out = (SAVE_MASK && st_base) ? (st_base + static_cast<int64_t>(ti) * st_stride_f32) : nullptr;

    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const bool ok = (s_vrow[r] != 0u);
      cp_async_16b_z(smem_u32(&sX[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(z_in + (ok ? (row_base + r) : 0) * 64) + c8, ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const bool vlo = (s_vrow[rlo_l] != 0u);
    const bool vhi = (s_vrow[rhi_l] != 0u);
    if (half == 0) {
      warp_ln64_inplace<64, SAVE_MASK>(
          sX, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
          ln_s, ln_o, eps, st_in_out, nullptr, nullptr, nullptr, nullptr);
    }
    __syncthreads();

    // half=0 (warps 0..3) computes H[:, 0:64] @ W2[0:64, :]; half=1 (warps 4..7) computes H[:, 64:128] @ W2[64:128, :]!
    const int h0 = half * 64;
    float acc_h[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc_h[j][0] = acc_h[j][1] = acc_h[j][2] = acc_h[j][3] = 0.f;
    #pragma unroll 1
    for (int k16 = 0; k16 < 4; ++k16) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sX[swz_c<kC>(w_sub * 16 + lm_r, k16 * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bp[4];
        ldmatrix_x4_trans(bp, smem_u32(&sW1[swz_c<kH8>(k16 * 16 + lm_r, half * 8 + np * 2 + lm_c8)]));
        mma_m16n8k16(acc_h[np * 2 + 0], af, bp[0], bp[1]);
        mma_m16n8k16(acc_h[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    uint32_t h_bf[4][4];
    uint32_t ml[2] = {0u, 0u}, mh[2] = {0u, 0u};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = h0 + j * 8 + 2 * t;
      const float p0 = round_bf16(round_bf16(acc_h[j][0]) + s_b1[c0]);
      const float p1 = round_bf16(round_bf16(acc_h[j][1]) + s_b1[c0 + 1]);
      const float p2 = round_bf16(round_bf16(acc_h[j][2]) + s_b1[c0]);
      const float p3 = round_bf16(round_bf16(acc_h[j][3]) + s_b1[c0 + 1]);
      const uint32_t a0 = p0 > 0.f, a1 = p1 > 0.f, a2 = p2 > 0.f, a3 = p3 > 0.f;
      if constexpr (SAVE_MASK) {
        const int wi = j >> 2, sh = (j & 3) * 8 + 2 * t;
        ml[wi] |= (a0 << sh) | (a1 << (sh + 1));
        mh[wi] |= (a2 << sh) | (a3 << (sh + 1));
      }
      const int kt = j >> 1;
      if ((j & 1) == 0) {
        h_bf[kt][0] = pack_bf16x2(a0 ? p0 : 0.f, a1 ? p1 : 0.f);
        h_bf[kt][1] = pack_bf16x2(a2 ? p2 : 0.f, a3 ? p3 : 0.f);
      } else {
        h_bf[kt][2] = pack_bf16x2(a0 ? p0 : 0.f, a1 ? p1 : 0.f);
        h_bf[kt][3] = pack_bf16x2(a2 ? p2 : 0.f, a3 ? p3 : 0.f);
      }
    }
    if constexpr (SAVE_MASK) {
      #pragma unroll
      for (int w = 0; w < 2; ++w) {
        ml[w] = shfl_or4(ml[w]);
        mh[w] = shfl_or4(mh[w]);
        if (t == 0 && relu_mask_u32 != nullptr) {
          if (rlo < T) relu_mask_u32[rlo * kPtMaskWords + half * 2 + w] = vlo ? ml[w] : 0u;
          if (rhi < T) relu_mask_u32[rhi * kPtMaskWords + half * 2 + w] = vhi ? mh[w] : 0u;
        }
      }
    }
    float acc_y[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc_y[j][0] = acc_y[j][1] = acc_y[j][2] = acc_y[j][3] = 0.f;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bp[4];
        ldmatrix_x4_trans(bp, smem_u32(&sW2[swz_c<kC>(h0 + kt * 16 + lm_r, np * 2 + lm_c8)]));
        mma_m16n8k16(acc_y[np * 2 + 0], h_bf[kt], bp[0], bp[1]);
        mma_m16n8k16(acc_y[np * 2 + 1], h_bf[kt], bp[2], bp[3]);
      }
    }
    // Wait: preserve exact FP32 accumulation across half=0 and half=1 before rounding to BF16!
    // Use __shared__ float s_half[64][64] (no: 16 KiB extra!) — or stage half=1 FP32 in two passes through sX!
    // Wait: sX is 8 KiB = 2048 floats = 32 * 64 floats -> stage rows 0..31 then 32..63! EXACT FP32 SUM!
    __syncthreads();
    float* sXf = reinterpret_cast<float*>(sX);
    #pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
      // half_row=0 writes rows w_sub=0,1 (32 rows x 64 floats = 8 KiB!); half_row=1 writes w_sub=2,3!
      if (half == 1 && (w_sub >> 1) == half_row) {
        const int r_loc0 = (w_sub & 1) * 16 + g;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int col = n * 8 + 2 * t;
          sXf[r_loc0 * 64 + col] = acc_y[n][0];
          sXf[r_loc0 * 64 + col + 1] = acc_y[n][1];
          sXf[(r_loc0 + 8) * 64 + col] = acc_y[n][2];
          sXf[(r_loc0 + 8) * 64 + col + 1] = acc_y[n][3];
        }
      }
      __syncthreads();
      if (half == 0 && (w_sub >> 1) == half_row) {
        const int r_loc0 = (w_sub & 1) * 16 + g;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int col = n * 8 + 2 * t;
          float y0 = round_bf16(round_bf16(acc_y[n][0] + sXf[r_loc0 * 64 + col]) + s_b2[col]);
          float y1 = round_bf16(round_bf16(acc_y[n][1] + sXf[r_loc0 * 64 + col + 1]) + s_b2[col + 1]);
          float y2 = round_bf16(round_bf16(acc_y[n][2] + sXf[(r_loc0 + 8) * 64 + col]) + s_b2[col]);
          float y3 = round_bf16(round_bf16(acc_y[n][3] + sXf[(r_loc0 + 8) * 64 + col + 1]) + s_b2[col + 1]);
          if constexpr (ADD_RES) {
            if (vlo) {
              const uint32_t r = *reinterpret_cast<const uint32_t*>(z_in + rlo * 64 + col);
              y0 += bf16_lo(r); y1 += bf16_hi(r);
            }
            if (vhi) {
              const uint32_t r = *reinterpret_cast<const uint32_t*>(z_in + rhi * 64 + col);
              y2 += bf16_lo(r); y3 += bf16_hi(r);
            }
          }
          if (rlo < T) *reinterpret_cast<uint32_t*>(z_out + rlo * 64 + col) = vlo ? pack_bf16x2(y0, y1) : 0u;
          if (rhi < T) *reinterpret_cast<uint32_t*>(z_out + rhi * 64 + col) = vhi ? pack_bf16x2(y2, y3) : 0u;
        }
      }
      __syncthreads();
    }
  }
}

template <bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2) pt64_bwd_v2_kernel(
    const bf* __restrict__ z_in_base,
    int64_t z_in_stride_bf,
    const bf* __restrict__ dy_base,
    int64_t dy_stride_bf,
    const uint32_t* __restrict__ relu_base,
    int64_t relu_stride_u32,
    const float* __restrict__ st_base,
    int64_t st_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const bf* __restrict__ w1,
    const bf* __restrict__ w2,
    bf* dz_in_base,
    int64_t dz_stride_bf,
    int64_t T,
    int L,
    float eps) {
  constexpr int kC = 8, kH8 = 16;
  extern __shared__ uint4 smem[];
  uint4* sDY = smem;              // 64 * 8 (8 KiB)
  uint4* sW1 = sDY + 64 * kC;     // 64 * 16 (16 KiB)
  uint4* sW2 = sW1 + 64 * kH8;    // 128 * 8 (16 KiB)

  __shared__ uint8_t s_vrow[64];
  const int ti = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int half = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;

  stage_row_live_mask(s_vrow, row_base, T, L, seq_mask, tid);
  const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_4 = reinterpret_cast<const uint4*>(w2);
  #pragma unroll
  for (int idx = tid; idx < 64 * kH8; idx += 256) {
    const int k = idx >> 4, n8 = idx & 15;
    cp_async_16b(smem_u32(&sW1[swz_c<kH8>(k, n8)]), w1_4 + k * kH8 + n8);
  }
  #pragma unroll
  for (int idx = tid; idx < 128 * kC; idx += 256) {
    const int k = idx >> 3, n8 = idx & 7;
    cp_async_16b(smem_u32(&sW2[swz_c<kC>(k, n8)]), w2_4 + k * kC + n8);
  }
  cp_async_commit();
  const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_stride_bf;
  const bf* dy_in = dy_base + static_cast<int64_t>(ti) * dy_stride_bf;
  const uint32_t* relu_mask_u32 = relu_base + static_cast<int64_t>(ti) * relu_stride_u32;
  const float* st_in_r = st_base + static_cast<int64_t>(ti) * st_stride_f32;
  bf* dz_in_out = dz_in_base + static_cast<int64_t>(ti) * dz_stride_bf;
  __syncthreads();
  {
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const bool ok = (s_vrow[r] != 0u);
      cp_async_16b_z(smem_u32(&sDY[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(dy_in + (ok ? (row_base + r) : 0) * 64) + c8, ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const bool vlo = (s_vrow[rlo_l] != 0u);
    const bool vhi = (s_vrow[rhi_l] != 0u);
    const int h0 = half * 64;
    float acc_dh[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc_dh[j][0] = acc_dh[j][1] = acc_dh[j][2] = acc_dh[j][3] = 0.f;
    #pragma unroll 1
    for (int k16 = 0; k16 < 4; ++k16) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sDY[swz_c<kC>(w_sub * 16 + lm_r, k16 * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bp[4];
        ldmatrix_x4(bp, smem_u32(&sW2[swz_c<kC>(h0 + np * 16 + bt_n, k16 * 2 + bt_k8)]));
        mma_m16n8k16(acc_dh[np * 2 + 0], af, bp[0], bp[1]);
        mma_m16n8k16(acc_dh[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    uint32_t dh_bf[4][4];
    const uint32_t* mlo_p = vlo ? (relu_mask_u32 + rlo * kPtMaskWords + half * 2) : nullptr;
    const uint32_t* mhi_p = vhi ? (relu_mask_u32 + rhi * kPtMaskWords + half * 2) : nullptr;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int wi = j >> 2, sh = (j & 3) * 8 + 2 * t;
      const uint32_t ml = mlo_p ? __ldg(mlo_p + wi) : 0u;
      const uint32_t mh = mhi_p ? __ldg(mhi_p + wi) : 0u;
      const float d0 = ((ml >> sh) & 1u) ? round_bf16(acc_dh[j][0]) : 0.f;
      const float d1 = ((ml >> (sh + 1)) & 1u) ? round_bf16(acc_dh[j][1]) : 0.f;
      const float d2 = ((mh >> sh) & 1u) ? round_bf16(acc_dh[j][2]) : 0.f;
      const float d3 = ((mh >> (sh + 1)) & 1u) ? round_bf16(acc_dh[j][3]) : 0.f;
      const int kt = j >> 1;
      if ((j & 1) == 0) {
        dh_bf[kt][0] = pack_bf16x2(d0, d1);
        dh_bf[kt][1] = pack_bf16x2(d2, d3);
      } else {
        dh_bf[kt][2] = pack_bf16x2(d0, d1);
        dh_bf[kt][3] = pack_bf16x2(d2, d3);
      }
    }
    float acc_dxn[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc_dxn[j][0] = acc_dxn[j][1] = acc_dxn[j][2] = acc_dxn[j][3] = 0.f;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int wh8 = half * 8 + kt * 2 + bt_k8;
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bp[4];
        ldmatrix_x4(bp, smem_u32(&sW1[swz_c<kH8>(np * 16 + bt_n, wh8)]));
        mma_m16n8k16(acc_dxn[np * 2 + 0], dh_bf[kt], bp[0], bp[1]);
        mma_m16n8k16(acc_dxn[np * 2 + 1], dh_bf[kt], bp[2], bp[3]);
      }
    }
    __syncthreads();
    // Exact FP32 sum across half=0 and half=1 staged in dead 16 KiB sW1 (64*64 floats -> 1 pass, 0 extra regs!).
    float* sSumF = reinterpret_cast<float*>(sW1);
    if (half == 1) {
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int col = n * 8 + 2 * t;
        sSumF[rlo_l * 64 + col] = acc_dxn[n][0];
        sSumF[rlo_l * 64 + col + 1] = acc_dxn[n][1];
        sSumF[rhi_l * 64 + col] = acc_dxn[n][2];
        sSumF[rhi_l * 64 + col + 1] = acc_dxn[n][3];
      }
    }
    __syncthreads();
    if (half == 0) {
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        *(reinterpret_cast<uint32_t*>(&sDY[swz_c<kC>(rlo_l, n)]) + t) = pack_bf16x2(
            acc_dxn[n][0] + sSumF[rlo_l * 64 + n * 8 + 2 * t],
            acc_dxn[n][1] + sSumF[rlo_l * 64 + n * 8 + 2 * t + 1]);
        *(reinterpret_cast<uint32_t*>(&sDY[swz_c<kC>(rhi_l, n)]) + t) = pack_bf16x2(
            acc_dxn[n][2] + sSumF[rhi_l * 64 + n * 8 + 2 * t],
            acc_dxn[n][3] + sSumF[rhi_l * 64 + n * 8 + 2 * t + 1]);
      }
    }
    __syncthreads();
    if (half == 0) {
      warp_ln64_bwd_store(
          sDY, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
          z_in, st_in_r, ln_s, eps, dy_in, ADD_RES, ADD_DZ, dz_in_out);
    }
  }
}

// ---------------------------------------------------------------------------
// 14l. Batched utility kernels + Fused Tail LN/Avg/ReLU + cuBLAS ptr builder
// ---------------------------------------------------------------------------
// Repacks src[ti, half, c, r] -> dst[half, ti, c, r] while zeroing dead/masked rows.
// grid = (cdiv(T, 256), 16, N_tmpl), block = 256.
__global__ void __launch_bounds__(256) tm64_sanitize_planes_batch_kernel(
    const bf* __restrict__ src_base,
    int64_t src_b_stride_bf,
    int64_t src_t_stride_bf,
    bf* __restrict__ dst_base,
    int64_t dst_b_stride_bf,
    int64_t dst_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    int64_t T,
    int L) {
  const int ti = blockIdx.z;
  const int half = blockIdx.y >> 3;           // 0 = A, 1 = B
  const int c_start = (blockIdx.y & 7) * 8;   // 0, 8, ..., 56
  const bf* src = src_base + static_cast<int64_t>(ti) * src_t_stride_bf
                           + static_cast<int64_t>(half) * src_b_stride_bf;
  bf* dst = dst_base + static_cast<int64_t>(ti) * dst_t_stride_bf
                     + static_cast<int64_t>(half) * dst_b_stride_bf;
  const int64_t r = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (r >= T) return;
  const bool ok = logic_live_row(r, T, L, seq_mask, pair_mask_2d);
  const bf z = __float2bfloat16_rn(0.0f);
  #pragma unroll
  for (int dc = 0; dc < 8; ++dc) {
    const int64_t off = static_cast<int64_t>(c_start + dc) * T + r;
    dst[off] = ok ? __ldg(src + off) : z;
  }
}

// Builds device pointer arrays for cublasGemmBatchedEx (batch = 64 * N_tmpl) in 1 block.
// ptrs layout: [0..B-1] = op1 (first col-major arg), [B..2B-1] = op2, [2B..3B-1] = C.
__global__ void __launch_bounds__(256) tm64_build_gemm_ptrs_kernel(
    const bf* planes_base,
    int64_t planes_b_stride_bf,
    int64_t planes_t_stride_bf,
    bf* tri_base,
    int64_t tri_t_stride_bf,
    const bf** arr_op1,
    const bf** arr_op2,
    bf** arr_c,
    int64_t T,
    int N_tmpl,
    uint8_t outgoing) {
  const int total = 64 * N_tmpl;
  for (int idx = threadIdx.x; idx < total; idx += 256) {
    const int ti = idx >> 6;
    const int c = idx & 63;
    const bf* a_ptr = planes_base + static_cast<int64_t>(ti) * planes_t_stride_bf + static_cast<int64_t>(c) * T;
    const bf* b_ptr = a_ptr + planes_b_stride_bf;
    bf* c_ptr = tri_base + static_cast<int64_t>(ti) * tri_t_stride_bf + static_cast<int64_t>(c) * T;
    // Row-major outgoing: O = A @ B^T => col-major O^T = B @ A^T = opT(B_cm) @ opN(A_cm) => op1=B, op2=A.
    // Row-major incoming: O = B^T @ A => col-major O^T = A^T @ B = opN(A_cm) @ opT(B_cm) => op1=A, op2=B.
    arr_op1[idx] = outgoing ? b_ptr : a_ptr;
    arr_op2[idx] = outgoing ? a_ptr : b_ptr;
    arr_c[idx] = c_ptr;
  }
}

__global__ void __launch_bounds__(256) c64_masked_copy_batch_kernel(
    const bf* __restrict__ src_base,
    int64_t src_t_stride_bf,
    bf* __restrict__ dst_base,
    int64_t dst_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    int64_t T,
    int L) {
  const int ti = blockIdx.y;
  const bf* src = src_base + static_cast<int64_t>(ti) * src_t_stride_bf;
  bf* dst = dst_base + static_cast<int64_t>(ti) * dst_t_stride_bf;
  const int64_t total_u4 = T * 8;
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       idx < total_u4; idx += static_cast<int64_t>(gridDim.x) * 256) {
    const int64_t row = idx >> 3;
    reinterpret_cast<uint4*>(dst)[idx] = phys_live_row(row, T, L, seq_mask)
        ? __ldg(reinterpret_cast<const uint4*>(src) + idx) : z;
  }
}

// Fuses N_tmpl x (masked_copy(t_pre) + LN64 + BF16 accum) + masked_copy(sum_tape) + avg + ReLU!
// Bit-exact sequential BF16 summation order matching baseline aux_evo_engine.cpp:888-918.
__global__ void __launch_bounds__(256) c64_tail_ln_avg_relu_kernel(
    const bf* __restrict__ z_final_base,
    int64_t z_t_stride_bf,
    bf* __restrict__ t_pre_base,        // optional save
    int64_t pre_t_stride_bf,
    float* __restrict__ t_st_base,      // optional save
    int64_t st_t_stride_f32,
    bf* __restrict__ sum_tape_out,      // optional save
    bf* __restrict__ avg_relu_out,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int64_t T,
    int L,
    int N_tmpl,
    float eps) {
  __shared__ float s_gamma[64];
  __shared__ float s_beta[64];
  if (threadIdx.x < 64) {
    s_gamma[threadIdx.x] = round_bf16(__ldg(gamma + threadIdx.x));
    s_beta[threadIdx.x] = round_bf16(__ldg(beta + threadIdx.x));
  }
  __syncthreads();
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 64 + (threadIdx.x >> 2);
  const int t = threadIdx.x & 3;
  if (row >= T) return;
  const bool valid = phys_live_row(row, T, L, seq_mask);
  const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
  if (!valid) {
    for (int ti = 0; ti < N_tmpl; ++ti) {
      if (t_pre_base) {
        bf* pre = t_pre_base + static_cast<int64_t>(ti) * pre_t_stride_bf;
        *(reinterpret_cast<uint4*>(pre + row * 64) + t) = z0;
        *(reinterpret_cast<uint4*>(pre + row * 64) + t + 4) = z0;
      }
      if (t == 0 && t_st_base) {
        float* st = t_st_base + static_cast<int64_t>(ti) * st_t_stride_f32;
        *reinterpret_cast<float2*>(st + row * 2) = make_float2(0.f, 0.f);
      }
    }
    if (sum_tape_out) {
      *(reinterpret_cast<uint4*>(sum_tape_out + row * 64) + t) = z0;
      *(reinterpret_cast<uint4*>(sum_tape_out + row * 64) + t + 4) = z0;
    }
    *(reinterpret_cast<uint4*>(avg_relu_out + row * 64) + t) = z0;
    *(reinterpret_cast<uint4*>(avg_relu_out + row * 64) + t + 4) = z0;
    return;
  }

  float sum_acc[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) sum_acc[i] = 0.f;

  for (int ti = 0; ti < N_tmpl; ++ti) {
    const bf* xin = z_final_base + static_cast<int64_t>(ti) * z_t_stride_bf;
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(xin + row * 64) + t);
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(xin + row * 64) + t + 4);
    if (t_pre_base) {
      bf* pre = t_pre_base + static_cast<int64_t>(ti) * pre_t_stride_bf;
      *(reinterpret_cast<uint4*>(pre + row * 64) + t) = v0;
      *(reinterpret_cast<uint4*>(pre + row * 64) + t + 4) = v1;
    }
    const uint32_t ps[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float s = 0.f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) s += bf16_lo(ps[p]) + bf16_hi(ps[p]);
    const float mean = shfl_sum4(s) * kInv64;
    float var = 0.f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      const float d0 = bf16_lo(ps[p]) - mean, d1 = bf16_hi(ps[p]) - mean;
      var += d0 * d0 + d1 * d1;
    }
    const float rstd = rsqrtf(shfl_sum4(var) * kInv64 + eps);
    if (t == 0 && t_st_base) {
      float* st = t_st_base + static_cast<int64_t>(ti) * st_t_stride_f32;
      *reinterpret_cast<float2*>(st + row * 2) = make_float2(mean, rstd);
    }
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int ch = (u * 4 + t) * 8;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float y0 = round_bf16((bf16_lo(ps[u * 4 + p]) - mean) * rstd * s_gamma[ch + 2 * p] + s_beta[ch + 2 * p]);
        const float y1 = round_bf16((bf16_hi(ps[u * 4 + p]) - mean) * rstd * s_gamma[ch + 2 * p + 1] + s_beta[ch + 2 * p + 1]);
        sum_acc[u * 8 + 2 * p] = round_bf16(sum_acc[u * 8 + 2 * p] + y0);
        sum_acc[u * 8 + 2 * p + 1] = round_bf16(sum_acc[u * 8 + 2 * p + 1] + y1);
      }
    }
  }
  const float inv_nt = 1.f / static_cast<float>(N_tmpl);
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    uint32_t sp[4], ap[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float s0 = sum_acc[u * 8 + 2 * p], s1 = sum_acc[u * 8 + 2 * p + 1];
      sp[p] = pack_bf16x2(s0, s1);
      const float a0 = round_bf16(s0 * inv_nt), a1 = round_bf16(s1 * inv_nt);
      ap[p] = pack_bf16x2(a0 > 0.f ? a0 : 0.f, a1 > 0.f ? a1 : 0.f);
    }
    if (sum_tape_out) *(reinterpret_cast<uint4*>(sum_tape_out + row * 64) + c8) = make_uint4(sp[0], sp[1], sp[2], sp[3]);
    *(reinterpret_cast<uint4*>(avg_relu_out + row * 64) + c8) = make_uint4(ap[0], ap[1], ap[2], ap[3]);
  }
}

__global__ void __launch_bounds__(256) c64_ln_bwd_batch_kernel(
    const bf* __restrict__ x_base,
    int64_t x_t_stride_bf,
    const bf* __restrict__ dy_in,
    const float* __restrict__ st_base,
    int64_t st_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ gamma,
    bf* __restrict__ dx_base,
    int64_t dx_t_stride_bf,
    int64_t T,
    int L) {
  const int ti = blockIdx.y;
  const bf* x_in = x_base + static_cast<int64_t>(ti) * x_t_stride_bf;
  const float* st_in = st_base + static_cast<int64_t>(ti) * st_t_stride_f32;
  bf* dx_out = dx_base + static_cast<int64_t>(ti) * dx_t_stride_bf;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 64 + (threadIdx.x >> 2);
  const int t = threadIdx.x & 3;
  if (row >= T) return;
  const bool valid = phys_live_row(row, T, L, seq_mask);
  const float2 st = valid ? __ldg(reinterpret_cast<const float2*>(st_in + row * 2)) : make_float2(0.f, 0.f);
  float c1 = 0.f, c2 = 0.f;
  uint4 xv[2], dv[2];
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    xv[u] = valid ? __ldg(reinterpret_cast<const uint4*>(x_in + row * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
    dv[u] = valid ? __ldg(reinterpret_cast<const uint4*>(dy_in + row * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma) + c8 * 2);
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma) + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const uint32_t xp[4] = {xv[u].x, xv[u].y, xv[u].z, xv[u].w};
    const uint32_t dp[4] = {dv[u].x, dv[u].y, dv[u].z, dv[u].w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float dxn0 = bf16_lo(dp[p]) * gv[2 * p], dxn1 = bf16_hi(dp[p]) * gv[2 * p + 1];
      c1 += dxn0 + dxn1;
      c2 += dxn0 * (bf16_lo(xp[p]) - st.x) * st.y + dxn1 * (bf16_hi(xp[p]) - st.x) * st.y;
    }
  }
  c1 = shfl_sum4(c1) * kInv64;
  c2 = shfl_sum4(c2) * kInv64;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma) + c8 * 2);
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma) + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const uint32_t xp[4] = {xv[u].x, xv[u].y, xv[u].z, xv[u].w};
    const uint32_t dp[4] = {dv[u].x, dv[u].y, dv[u].z, dv[u].w};
    uint32_t out[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      out[p] = pack_bf16x2(
          valid ? (bf16_lo(dp[p]) * gv[2 * p] - c1 - (bf16_lo(xp[p]) - st.x) * st.y * c2) * st.y : 0.f,
          valid ? (bf16_hi(dp[p]) * gv[2 * p + 1] - c1 - (bf16_hi(xp[p]) - st.x) * st.y * c2) * st.y : 0.f);
    }
    *(reinterpret_cast<uint4*>(dx_out + row * 64) + c8) = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

__global__ void __launch_bounds__(256) c128_pad_keep_batch_kernel(
    const uint8_t* __restrict__ keep_in, uint8_t* __restrict__ keep_out,
    int L, int Lp, int n_slices) {
  const int s = blockIdx.y;
  if (s >= n_slices) return;
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < Lp) {
    const uint8_t* kin = keep_in + static_cast<int64_t>(s) * L * kCz;
    uint8_t* kout = keep_out + static_cast<int64_t>(s) * Lp * kCz;
    for (int c = 0; c < kCz; ++c) {
      kout[static_cast<int64_t>(i) * kCz + c] =
          (i < L) ? kin[static_cast<int64_t>(i) * kCz + c] : 0u;
    }
  }
}

// ---------------------------------------------------------------------------
// 15. W4-4 v3 Speed Pass:
//     - ta64_attn_fwd_4h_v3_kernel: BQ=64, BK=32, 2-stage cp.async K/V (2x fewer global reads!)
//     - ta64_attn_bwd_fused_4h_kernel: FUSED dQ + dK + dV + dB in ONE kernel (0 dup compute/reads!)
//     - tm64_k1_fwd_v3_kernel & ta64_f1_fwd_v3_kernel: grid.y = N_tmpl (reads z_in 1x instead of 2x!)
//     - pt64_fwd_v3_kernel: grid.y = N_tmpl, dead sW1 1-pass exact-FP32 merge, coalesced uint4 store!
// ---------------------------------------------------------------------------
template <bool ENDING, bool SAVE_LSE, bool ALIGN8>
__global__ void __launch_bounds__(256, 2) ta64_attn_fwd_4h_v3_kernel(
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ bias_base,
    int64_t bias_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ o_base,
    int64_t o_t_stride_bf,
    float* __restrict__ lse_base,
    int64_t lse_t_stride_f32,
    int L) {
  constexpr int kBQ = 64, kBK = 32, kC = 8, kCB = 4;
  extern __shared__ uint4 smem[];
  uint4* sQ = smem;                     // 64 * 8 (8 KiB)
  uint4* sK = sQ + kBQ * kC;            // 2 * 32 * 8 (8 KiB)
  uint4* sV = sK + 2 * kBK * kC;        // 2 * 32 * 8 (8 KiB)
  uint4* sB = sV + 2 * kBK * kC;        // 4 * 64 * 4 (16 KiB) -> total 40 KiB

  __shared__ uint8_t s_kvalid[2][kBK];

  const int ti = blockIdx.z;
  const bf* qkvg = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  const bf* bias = bias_base + static_cast<int64_t>(ti) * bias_t_stride_bf;
  bf* o_out = o_base + static_cast<int64_t>(ti) * o_t_stride_bf;
  float* lse_out = (SAVE_LSE && lse_base) ? (lse_base + static_cast<int64_t>(ti) * lse_t_stride_f32) : nullptr;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int h = wid & 3;
  const int qt = wid >> 2;  // 0..1 (each warp owns 2 M16 tiles: qt*16 and 32+qt*16)
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int q_base = blockIdx.x * kBQ;
  const int b = blockIdx.y;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t b_row = static_cast<int64_t>(b) * L;

  // Load Q[64, 64] once (100% 128B coalesced) + preload K[0], V[0], s_kvalid[0].
  #pragma unroll
  for (int idx = tid; idx < kBQ * kC; idx += 256) {
    const int r = idx >> 3, c8 = idx & 7;
    const int q = q_base + r;
    const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
    cp_async_16b_z(smem_u32(&sQ[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + (ok ? (b_row + q) : 0) * 256) + c8, ok);
  }
  {
    const int r = tid >> 3, c8 = tid & 7;
    const bool ok = (r < L) && phys_live_ij(ENDING ? r : b, ENDING ? b : r, L, seq_mask);
    const int64_t ro = ok ? ((b_row + r) * 256) : 0;
    cp_async_16b_z(smem_u32(&sK[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + ro + 64) + c8, ok);
    cp_async_16b_z(smem_u32(&sV[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + ro + 128) + c8, ok);
  }
  if (tid < kBK) {
    s_kvalid[0][tid] = (tid < L && logic_live_ij(ENDING ? tid : b, ENDING ? b : tid, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t qf[2][4];
  #pragma unroll
  for (int qs = 0; qs < 2; ++qs) {
    ldmatrix_x4(qf[qs], smem_u32(&sQ[swz_c<kC>(qs * 32 + qt * 16 + lm_r, h * 2 + lm_c8)]));
  }

  float o_acc[2][2][4];
  float m_lo[2] = {-INFINITY, -INFINITY}, m_hi[2] = {-INFINITY, -INFINITY};
  float l_lo[2] = {0.f, 0.f}, l_hi[2] = {0.f, 0.f};
  #pragma unroll
  for (int qs = 0; qs < 2; ++qs)
    for (int d = 0; d < 2; ++d)
      o_acc[qs][d][0] = o_acc[qs][d][1] = o_acc[qs][d][2] = o_acc[qs][d][3] = 0.f;

  uint32_t any_valid_loc = 0u;
  uint4* sBh = sB + h * (kBQ * kCB);
  int cur_stage = 0;

  for (int k0 = 0; k0 < L; k0 += kBK) {
    const int next_stage = cur_stage ^ 1;
    const int next_k0 = k0 + kBK;
    uint4* sKc = sK + cur_stage * (kBK * kC);
    uint4* sVc = sV + cur_stage * (kBK * kC);

    // Load sB[4, 64, 32] for current k0 AND prefetch K/V for next_k0 in parallel!
    if (next_k0 < L) {
      const int r = tid >> 3, c8 = tid & 7;
      const int k = next_k0 + r;
      const bool ok = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
      const int64_t ro = ok ? ((b_row + k) * 256) : 0;
      cp_async_16b_z(smem_u32(&sK[next_stage * (kBK * kC) + swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + ro + 64) + c8, ok);
      cp_async_16b_z(smem_u32(&sV[next_stage * (kBK * kC) + swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + ro + 128) + c8, ok);
      if (tid < kBK) {
        const int kv = next_k0 + tid;
        s_kvalid[next_stage][tid] = (kv < L && logic_live_ij(ENDING ? kv : b, ENDING ? b : kv, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
      }
    }
    if constexpr (ALIGN8) {
      #pragma unroll
      for (int idx = tid; idx < 4 * kBQ * kCB; idx += 256) {
        const int hh = idx >> 8;
        const int rem = idx & 255;
        const int r = rem >> 2, c8 = rem & 3;
        const int q = q_base + r, k = k0 + c8 * 8;
        const bool ok = (q < L) && (k < L);
        const bf* bp = bias + static_cast<int64_t>(hh) * T + (ok ? (static_cast<int64_t>(q) * L + k) : 0);
        cp_async_16b_z(smem_u32(&sB[hh * (kBQ * kCB) + swz_c<kCB>(r, c8)]), bp, ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
    } else {
      cp_async_commit();
      for (int idx = tid; idx < 4 * kBQ * kBK; idx += 256) {
        const int hh = idx >> 11;
        const int rem = idx & 2047;
        const int r = rem >> 5, c = rem & 31;
        const int q = q_base + r, k = k0 + c;
        bf* sbb = reinterpret_cast<bf*>(sB + hh * (kBQ * kCB));
        sbb[r * kBK + c] = (q < L && k < L)
            ? __ldg(bias + static_cast<int64_t>(hh) * T + static_cast<int64_t>(q) * L + k)
            : __float2bfloat16_rn(0.f);
      }
      cp_async_wait<0>();
    }
    __syncthreads();

    if (tid < kBK) any_valid_loc |= s_kvalid[cur_stage][tid];

    // Load K/V frags once and reuse across BOTH qs=0 and qs=1!
    uint32_t bk0[4], bk1[4], bv0[4], bv1[4];
    ldmatrix_x4(bk0, smem_u32(&sKc[swz_c<kC>(bt_n, h * 2 + bt_k8)]));
    ldmatrix_x4(bk1, smem_u32(&sKc[swz_c<kC>(16 + bt_n, h * 2 + bt_k8)]));
    ldmatrix_x4_trans(bv0, smem_u32(&sVc[swz_c<kC>(lm_r, h * 2 + lm_c8)]));
    ldmatrix_x4_trans(bv1, smem_u32(&sVc[swz_c<kC>(16 + lm_r, h * 2 + lm_c8)]));

    #pragma unroll
    for (int qs = 0; qs < 2; ++qs) {
      float s[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
      mma_m16n8k16(s[0], qf[qs], bk0[0], bk0[1]);
      mma_m16n8k16(s[1], qf[qs], bk0[2], bk0[3]);
      mma_m16n8k16(s[2], qf[qs], bk1[0], bk1[1]);
      mma_m16n8k16(s[3], qf[qs], bk1[2], bk1[3]);

      const int ql_loc = qs * 32 + qt * 16 + g;
      float tile_m_lo = -INFINITY, tile_m_hi = -INFINITY;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c_blk = nt * 8 + 2 * t;
        const int k_a = k0 + c_blk, k_b = k_a + 1;
        const float mb0 = s_kvalid[cur_stage][c_blk] ? 0.f : kMaskBias;
        const float mb1 = s_kvalid[cur_stage][c_blk + 1] ? 0.f : kMaskBias;
        float bv_l0, bv_l1, bv_h0, bv_h1;
        if constexpr (ALIGN8) {
          const uint32_t bl = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(ql_loc, nt)]) + t);
          const uint32_t bh = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(ql_loc + 8, nt)]) + t);
          bv_l0 = bf16_lo(bl); bv_l1 = bf16_hi(bl);
          bv_h0 = bf16_lo(bh); bv_h1 = bf16_hi(bh);
        } else {
          const bf* sbb = reinterpret_cast<const bf*>(sBh);
          bv_l0 = __bfloat162float(sbb[ql_loc * kBK + c_blk]);
          bv_l1 = __bfloat162float(sbb[ql_loc * kBK + c_blk + 1]);
          bv_h0 = __bfloat162float(sbb[(ql_loc + 8) * kBK + c_blk]);
          bv_h1 = __bfloat162float(sbb[(ql_loc + 8) * kBK + c_blk + 1]);
        }
        s[nt][0] = (k_a < L) ? fminf(fmaxf(s[nt][0] * kAttnScale16 + bv_l0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        s[nt][1] = (k_b < L) ? fminf(fmaxf(s[nt][1] * kAttnScale16 + bv_l1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        s[nt][2] = (k_a < L) ? fminf(fmaxf(s[nt][2] * kAttnScale16 + bv_h0 + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        s[nt][3] = (k_b < L) ? fminf(fmaxf(s[nt][3] * kAttnScale16 + bv_h1 + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        tile_m_lo = fmaxf(tile_m_lo, fmaxf(s[nt][0], s[nt][1]));
        tile_m_hi = fmaxf(tile_m_hi, fmaxf(s[nt][2], s[nt][3]));
      }
      const uint32_t m4 = 0xfu << (lane & 28u);
      tile_m_lo = fmaxf(tile_m_lo, __shfl_xor_sync(m4, tile_m_lo, 1));
      tile_m_lo = fmaxf(tile_m_lo, __shfl_xor_sync(m4, tile_m_lo, 2));
      tile_m_hi = fmaxf(tile_m_hi, __shfl_xor_sync(m4, tile_m_hi, 1));
      tile_m_hi = fmaxf(tile_m_hi, __shfl_xor_sync(m4, tile_m_hi, 2));
      const float new_m_lo = fmaxf(m_lo[qs], tile_m_lo);
      const float new_m_hi = fmaxf(m_hi[qs], tile_m_hi);
      const float alpha_lo = (m_lo[qs] == -INFINITY) ? 0.f : exp2_approx((m_lo[qs] - new_m_lo) * kLog2E);
      const float alpha_hi = (m_hi[qs] == -INFINITY) ? 0.f : exp2_approx((m_hi[qs] - new_m_hi) * kLog2E);
      #pragma unroll
      for (int d = 0; d < 2; ++d) {
        o_acc[qs][d][0] *= alpha_lo; o_acc[qs][d][1] *= alpha_lo;
        o_acc[qs][d][2] *= alpha_hi; o_acc[qs][d][3] *= alpha_hi;
      }
      l_lo[qs] *= alpha_lo; l_hi[qs] *= alpha_hi;
      float pl_sum = 0.f, ph_sum = 0.f;
      uint32_t pf[2][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = (s[nt][0] == -INFINITY) ? 0.f : exp2_approx((s[nt][0] - new_m_lo) * kLog2E);
        const float p1 = (s[nt][1] == -INFINITY) ? 0.f : exp2_approx((s[nt][1] - new_m_lo) * kLog2E);
        const float p2 = (s[nt][2] == -INFINITY) ? 0.f : exp2_approx((s[nt][2] - new_m_hi) * kLog2E);
        const float p3 = (s[nt][3] == -INFINITY) ? 0.f : exp2_approx((s[nt][3] - new_m_hi) * kLog2E);
        pl_sum += p0 + p1; ph_sum += p2 + p3;
        const int kt = nt >> 1;
        if ((nt & 1) == 0) { pf[kt][0] = pack_bf16x2(p0, p1); pf[kt][1] = pack_bf16x2(p2, p3); }
        else               { pf[kt][2] = pack_bf16x2(p0, p1); pf[kt][3] = pack_bf16x2(p2, p3); }
      }
      l_lo[qs] += shfl_sum4(pl_sum);
      l_hi[qs] += shfl_sum4(ph_sum);
      m_lo[qs] = new_m_lo;
      m_hi[qs] = new_m_hi;
      mma_m16n8k16(o_acc[qs][0], pf[0], bv0[0], bv0[1]);
      mma_m16n8k16(o_acc[qs][1], pf[0], bv0[2], bv0[3]);
      mma_m16n8k16(o_acc[qs][0], pf[1], bv1[0], bv1[1]);
      mma_m16n8k16(o_acc[qs][1], pf[1], bv1[2], bv1[3]);
    }
    cur_stage = next_stage;
    __syncthreads();
  }

  const bool any_valid_row = (__syncthreads_or(any_valid_loc != 0u) != 0);
  #pragma unroll
  for (int qs = 0; qs < 2; ++qs) {
    const int ql_loc = qs * 32 + qt * 16 + g;
    const int qlo = q_base + ql_loc, qhi = qlo + 8;
    const bool qlo_phys = (qlo < L) && phys_live_ij(ENDING ? qlo : b, ENDING ? b : qlo, L, seq_mask);
    const bool qhi_phys = (qhi < L) && phys_live_ij(ENDING ? qhi : b, ENDING ? b : qhi, L, seq_mask);
    const float inv_lo = (l_lo[qs] > 0.f) ? (1.f / l_lo[qs]) : 0.f;
    const float inv_hi = (l_hi[qs] > 0.f) ? (1.f / l_hi[qs]) : 0.f;
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int c8 = h * 2 + d;
      *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(ql_loc, c8)]) + t) =
          qlo_phys ? pack_bf16x2(o_acc[qs][d][0] * inv_lo, o_acc[qs][d][1] * inv_lo) : 0u;
      *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(ql_loc + 8, c8)]) + t) =
          qhi_phys ? pack_bf16x2(o_acc[qs][d][2] * inv_hi, o_acc[qs][d][3] * inv_hi) : 0u;
    }
    if constexpr (SAVE_LSE) {
      if (t == 0) {
        if (qlo < L) lse_out[static_cast<int64_t>(h) * T + b_row + qlo] =
            qlo_phys ? ((!any_valid_row && m_lo[qs] <= -kLogitClip) ? kAllMaskedLse : ((l_lo[qs] > 0.f) ? (m_lo[qs] + logf(l_lo[qs])) : 0.f)) : 0.f;
        if (qhi < L) lse_out[static_cast<int64_t>(h) * T + b_row + qhi] =
            qhi_phys ? ((!any_valid_row && m_hi[qs] <= -kLogitClip) ? kAllMaskedLse : ((l_hi[qs] > 0.f) ? (m_hi[qs] + logf(l_hi[qs])) : 0.f)) : 0.f;
      }
    }
  }
  __syncthreads();
  #pragma unroll
  for (int idx = tid; idx < kBQ * kC; idx += 256) {
    const int r = idx >> 3, c8 = idx & 7;
    const int q = q_base + r;
    if (q < L) {
      const bool ok = phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
      *(reinterpret_cast<uint4*>(o_out + (b_row + q) * 64) + c8) = ok ? sQ[swz_c<kC>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

// FUSED TriAttn C=64 Backward: computes dQ (red_add_f32 into dq_f32), dK & dV (direct coalesced uint4),
// and dB (red_add_f32 into dbias_f32) in ONE single kernel!
// 256 thr, BK=32, BQ=32, 28 KiB SMEM, 0 duplicate Q@K^T / dO@V^T / exp2 / global reads!
// Grid: (cdiv(L, 32), L, N_tmpl)
template <bool ENDING, bool ALIGN8>
__global__ void __launch_bounds__(256, 2) ta64_attn_bwd_fused_4h_kernel(
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ do_base,
    int64_t do_t_stride_bf,
    const bf* __restrict__ bias_base,
    int64_t bias_t_stride_bf,
    const float* __restrict__ lse_base,
    int64_t lse_t_stride_f32,
    const float* __restrict__ delta_base,
    int64_t delta_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    float* __restrict__ dq_f32_base,   // [N_tmpl, T, 64] zeroed before launch
    int64_t dq_f32_t_stride_f32,
    bf* __restrict__ dqkvg_base,       // writes dK -> [64:128], dV -> [128:192]
    int64_t dqkvg_t_stride_bf,
    float* __restrict__ dbias_base,    // [N_tmpl, 4, T] zeroed before launch
    int64_t dbias_t_stride_f32,
    int L) {
  constexpr int kBK = 32, kBQ = 32, kC = 8, kCB = 4;
  extern __shared__ uint4 smem[];
  uint4* sK = smem;                     // 32 * 8 (4 KiB)
  uint4* sV = sK + kBK * kC;            // 32 * 8 (4 KiB)
  uint4* sQ = sV + kBK * kC;            // 32 * 8 (4 KiB)
  uint4* sDO = sQ + kBQ * kC;           // 32 * 8 (4 KiB)
  uint4* sB = sDO + kBQ * kC;           // 4 * 32 * 4 (8 KiB)
  uint4* sDS = sB + 4 * kBQ * kCB;      // 8 * 16 * 2 (4 KiB) -> total 28 KiB

  __shared__ float s_lse[4][kBQ];
  __shared__ float s_del[4][kBQ];
  __shared__ uint8_t s_qphys[kBQ];
  __shared__ uint8_t s_kphys[kBK];
  __shared__ uint8_t s_klogic[kBK];

  const int ti = blockIdx.z;
  const bf* qkvg = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  const bf* do_in = do_base + static_cast<int64_t>(ti) * do_t_stride_bf;
  const bf* bias = bias_base + static_cast<int64_t>(ti) * bias_t_stride_bf;
  const float* lse_in = lse_base + static_cast<int64_t>(ti) * lse_t_stride_f32;
  const float* delta_in = delta_base + static_cast<int64_t>(ti) * delta_t_stride_f32;
  float* dq_f32 = dq_f32_base + static_cast<int64_t>(ti) * dq_f32_t_stride_f32;
  bf* dqkvg_out = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;
  float* dbias_f32 = dbias_base + static_cast<int64_t>(ti) * dbias_t_stride_f32;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int h = wid & 3;
  const int kt_w = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int k_base = blockIdx.x * kBK;
  const int b = blockIdx.y;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t b_row = static_cast<int64_t>(b) * L;
  const int klo_l = kt_w * 16 + g, khi_l = klo_l + 8;
  const int klo = k_base + klo_l, khi = k_base + khi_l;
  const float inv_L = 1.f / static_cast<float>(L);

  if (tid < kBK) {
    const int k = k_base + tid;
    const bool kp = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
    s_kphys[tid] = kp ? 1u : 0u;
    s_klogic[tid] = (kp && logic_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
  }
  __syncthreads();
  {
    const int r = tid >> 3, c8 = tid & 7;
    const int k = k_base + r;
    const bool kok = (s_kphys[r] != 0u);
    const int64_t kro = kok ? ((b_row + k) * 256) : 0;
    cp_async_16b_z(smem_u32(&sK[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + kro + 64) + c8, kok);
    cp_async_16b_z(smem_u32(&sV[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + kro + 128) + c8, kok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t kf[4], vf[4];
  ldmatrix_x4(kf, smem_u32(&sK[swz_c<kC>(kt_w * 16 + lm_r, h * 2 + lm_c8)]));
  ldmatrix_x4(vf, smem_u32(&sV[swz_c<kC>(kt_w * 16 + lm_r, h * 2 + lm_c8)]));

  float dk_acc[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  float dv_acc[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  const bool klo_p = (s_kphys[klo_l] != 0u);
  const bool khi_p = (s_kphys[khi_l] != 0u);
  const float mb_lo = s_klogic[klo_l] ? 0.f : kMaskBias;
  const float mb_hi = s_klogic[khi_l] ? 0.f : kMaskBias;
  uint4* sBh = sB + h * (kBQ * kCB);
  uint4* sDS_w = sDS + wid * 32;
  float* db_base_h = dbias_f32 + static_cast<int64_t>(h) * T;

  for (int q0 = 0; q0 < L; q0 += kBQ) {
    if (tid < kBQ) {
      const int q = q0 + tid;
      s_qphys[tid] = (q < L && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask)) ? 1u : 0u;
    }
    if (tid < 4 * kBQ) {
      const int hh = tid >> 5;
      const int qr = tid & 31;
      const int q = q0 + qr;
      const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
      s_lse[hh][qr] = ok ? __ldg(lse_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
      s_del[hh][qr] = ok ? __ldg(delta_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
    }
    {
      const int r = tid >> 3, c8 = tid & 7;
      const int q = q0 + r;
      const bool qok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
      const int64_t qro = qok ? ((b_row + q) * 256) : 0;
      cp_async_16b_z(smem_u32(&sQ[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + qro) + c8, qok);
      cp_async_16b_z(smem_u32(&sDO[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(do_in + (qok ? ((b_row + q) * 64) : 0)) + c8, qok);
    }
    if constexpr (ALIGN8) {
      #pragma unroll
      for (int idx = tid; idx < 4 * kBQ * kCB; idx += 256) {
        const int hh = idx >> 7;
        const int rem = idx & 127;
        const int r = rem >> 2, c8 = rem & 3;
        const int q = q0 + r, k = k_base + c8 * 8;
        const bool ok = (q < L) && (k < L);
        const bf* bp = bias + static_cast<int64_t>(hh) * T + (ok ? (static_cast<int64_t>(q) * L + k) : 0);
        cp_async_16b_z(smem_u32(&sB[hh * (kBQ * kCB) + swz_c<kCB>(r, c8)]), bp, ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
    } else {
      cp_async_commit();
      for (int idx = tid; idx < 4 * kBQ * kBK; idx += 256) {
        const int hh = idx >> 10;
        const int rem = idx & 1023;
        const int r = rem >> 5, c = rem & 31;
        const int q = q0 + r, k = k_base + c;
        bf* sbb = reinterpret_cast<bf*>(sB + hh * (kBQ * kCB));
        sbb[r * kBK + c] = (q < L && k < L)
            ? __ldg(bias + static_cast<int64_t>(hh) * T + static_cast<int64_t>(q) * L + k)
            : __float2bfloat16_rn(0.f);
      }
      cp_async_wait<0>();
    }
    __syncthreads();

    #pragma unroll 1
    for (int kt = 0; kt < 2; ++kt) {
      float st[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
      float dpt[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
      {
        uint32_t bq[4], bdo[4];
        ldmatrix_x4(bq, smem_u32(&sQ[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
        ldmatrix_x4(bdo, smem_u32(&sDO[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
        mma_m16n8k16(st[0], kf, bq[0], bq[1]);
        mma_m16n8k16(st[1], kf, bq[2], bq[3]);
        mma_m16n8k16(dpt[0], vf, bdo[0], bdo[1]);
        mma_m16n8k16(dpt[1], vf, bdo[2], bdo[3]);
      }
      uint32_t b_tr[4];
      if constexpr (ALIGN8) {
        ldmatrix_x4_trans(b_tr, smem_u32(&sBh[swz_c<kCB>(kt * 16 + lm_r, kt_w * 2 + lm_c8)]));
      }
      uint32_t ptf[4], dstf[4];
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int qr0 = kt * 16 + sub * 8 + 2 * t;
        const int qr1 = qr0 + 1;
        const bool ok_q0 = (s_qphys[qr0] != 0u);
        const bool ok_q1 = (s_qphys[qr1] != 0u);
        const float lse0 = s_lse[h][qr0], lse1 = s_lse[h][qr1];
        const float del0 = s_del[h][qr0], del1 = s_del[h][qr1];
        const bool allm_q0 = ok_q0 && (lse0 < kAllMaskedLseThresh);
        const bool allm_q1 = ok_q1 && (lse1 < kAllMaskedLseThresh);
        float bl0, bl1, bh0, bh1;
        if constexpr (ALIGN8) {
          bl0 = bf16_lo(b_tr[sub]); bl1 = bf16_hi(b_tr[sub]);
          bh0 = bf16_lo(b_tr[sub + 2]); bh1 = bf16_hi(b_tr[sub + 2]);
        } else {
          const bf* sbb = reinterpret_cast<const bf*>(sBh);
          bl0 = __bfloat162float(sbb[qr0 * kBK + klo_l]);
          bl1 = __bfloat162float(sbb[qr1 * kBK + klo_l]);
          bh0 = __bfloat162float(sbb[qr0 * kBK + khi_l]);
          bh1 = __bfloat162float(sbb[qr1 * kBK + khi_l]);
        }
        const float r0 = st[sub][0] * kAttnScale16 + bl0 + mb_lo;
        const float r1 = st[sub][1] * kAttnScale16 + bl1 + mb_lo;
        const float r2 = st[sub][2] * kAttnScale16 + bh0 + mb_hi;
        const float r3 = st[sub][3] * kAttnScale16 + bh1 + mb_hi;
        const bool v0 = klo_p && ok_q0 && !allm_q0 && (r0 >= -kLogitClip) && (r0 <= kLogitClip);
        const bool v1 = klo_p && ok_q1 && !allm_q1 && (r1 >= -kLogitClip) && (r1 <= kLogitClip);
        const bool v2 = khi_p && ok_q0 && !allm_q0 && (r2 >= -kLogitClip) && (r2 <= kLogitClip);
        const bool v3 = khi_p && ok_q1 && !allm_q1 && (r3 >= -kLogitClip) && (r3 <= kLogitClip);
        const float p0 = (klo_p && ok_q0) ? (allm_q0 ? inv_L : exp2_approx((fminf(fmaxf(r0, -kLogitClip), kLogitClip) - lse0) * kLog2E)) : 0.f;
        const float p1 = (klo_p && ok_q1) ? (allm_q1 ? inv_L : exp2_approx((fminf(fmaxf(r1, -kLogitClip), kLogitClip) - lse1) * kLog2E)) : 0.f;
        const float p2 = (khi_p && ok_q0) ? (allm_q0 ? inv_L : exp2_approx((fminf(fmaxf(r2, -kLogitClip), kLogitClip) - lse0) * kLog2E)) : 0.f;
        const float p3 = (khi_p && ok_q1) ? (allm_q1 ? inv_L : exp2_approx((fminf(fmaxf(r3, -kLogitClip), kLogitClip) - lse1) * kLog2E)) : 0.f;
        const float db0 = v0 ? (p0 * (dpt[sub][0] - del0)) : 0.f;
        const float db1 = v1 ? (p1 * (dpt[sub][1] - del1)) : 0.f;
        const float db2 = v2 ? (p2 * (dpt[sub][2] - del0)) : 0.f;
        const float db3 = v3 ? (p3 * (dpt[sub][3] - del1)) : 0.f;
        const int qg0 = q0 + qr0, qg1 = q0 + qr1;
        if (klo < L) {
          if (qg0 < L && db0 != 0.f) red_add_f32(db_base_h + static_cast<int64_t>(qg0) * L + klo, db0);
          if (qg1 < L && db1 != 0.f) red_add_f32(db_base_h + static_cast<int64_t>(qg1) * L + klo, db1);
        }
        if (khi < L) {
          if (qg0 < L && db2 != 0.f) red_add_f32(db_base_h + static_cast<int64_t>(qg0) * L + khi, db2);
          if (qg1 < L && db3 != 0.f) red_add_f32(db_base_h + static_cast<int64_t>(qg1) * L + khi, db3);
        }
        ptf[sub * 2 + 0] = pack_bf16x2(p0, p1);
        ptf[sub * 2 + 1] = pack_bf16x2(p2, p3);
        dstf[sub * 2 + 0] = pack_bf16x2(db0 * kAttnScale16, db1 * kAttnScale16);
        dstf[sub * 2 + 1] = pack_bf16x2(db2 * kAttnScale16, db3 * kAttnScale16);
      }
      {
        uint32_t bdo[4], bq[4];
        ldmatrix_x4_trans(bdo, smem_u32(&sDO[swz_c<kC>(kt * 16 + lm_r, h * 2 + lm_c8)]));
        ldmatrix_x4_trans(bq, smem_u32(&sQ[swz_c<kC>(kt * 16 + lm_r, h * 2 + lm_c8)]));
        mma_m16n8k16(dv_acc[0], ptf, bdo[0], bdo[1]);
        mma_m16n8k16(dv_acc[1], ptf, bdo[2], bdo[3]);
        mma_m16n8k16(dk_acc[0], dstf, bq[0], bq[1]);
        mma_m16n8k16(dk_acc[1], dstf, bq[2], bq[3]);
      }
      // dQ[q0+kt*16..+15, h*16..+15] += dS^T @ K[kt_w*16..+15, h*16..+15] via per-warp sDS_w (0 CTA barriers!)
      *(reinterpret_cast<uint32_t*>(&sDS_w[swz_c<2>(g, 0)]) + t) = dstf[0];
      *(reinterpret_cast<uint32_t*>(&sDS_w[swz_c<2>(g + 8, 0)]) + t) = dstf[1];
      *(reinterpret_cast<uint32_t*>(&sDS_w[swz_c<2>(g, 1)]) + t) = dstf[2];
      *(reinterpret_cast<uint32_t*>(&sDS_w[swz_c<2>(g + 8, 1)]) + t) = dstf[3];
      __syncwarp();
      uint32_t ds_tr[4], k_tr[4];
      ldmatrix_x4_trans(ds_tr, smem_u32(&sDS_w[swz_c<2>(lm_r, lm_c8)]));
      ldmatrix_x4_trans(k_tr, smem_u32(&sK[swz_c<kC>(kt_w * 16 + lm_r, h * 2 + lm_c8)]));
      // Swap r1 and r2 because ldmatrix_x4_trans places (k8..15, q0..7) in r1 and (k0..7, q8..15) in r2!
      const uint32_t ds_a[4] = {ds_tr[0], ds_tr[2], ds_tr[1], ds_tr[3]};
      float dq_t[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
      mma_m16n8k16(dq_t[0], ds_a, k_tr[0], k_tr[1]);
      mma_m16n8k16(dq_t[1], ds_a, k_tr[2], k_tr[3]);
      const int qlo_l = kt * 16 + g, qhi_l = qlo_l + 8;
      const int qlo_g = q0 + qlo_l, qhi_g = q0 + qhi_l;
      const bool qp_lo = (s_qphys[qlo_l] != 0u);
      const bool qp_hi = (s_qphys[qhi_l] != 0u);
      #pragma unroll
      for (int d = 0; d < 2; ++d) {
        const int col = h * 16 + d * 8 + 2 * t;
        if (qp_lo) {
          float* qp = dq_f32 + (b_row + qlo_g) * 64 + col;
          if (dq_t[d][0] != 0.f) red_add_f32(qp, dq_t[d][0]);
          if (dq_t[d][1] != 0.f) red_add_f32(qp + 1, dq_t[d][1]);
        }
        if (qp_hi) {
          float* qp = dq_f32 + (b_row + qhi_g) * 64 + col;
          if (dq_t[d][2] != 0.f) red_add_f32(qp, dq_t[d][2]);
          if (dq_t[d][3] != 0.f) red_add_f32(qp + 1, dq_t[d][3]);
        }
      }
    }
    __syncthreads();
  }

  // Coalesced uint4 stores of dK and dV via dead sK / sV (ZERO atomics!).
  #pragma unroll
  for (int d = 0; d < 2; ++d) {
    const int c8 = h * 2 + d;
    *(reinterpret_cast<uint32_t*>(&sK[swz_c<kC>(klo_l, c8)]) + t) =
        klo_p ? pack_bf16x2(dk_acc[d][0], dk_acc[d][1]) : 0u;
    *(reinterpret_cast<uint32_t*>(&sK[swz_c<kC>(khi_l, c8)]) + t) =
        khi_p ? pack_bf16x2(dk_acc[d][2], dk_acc[d][3]) : 0u;
    *(reinterpret_cast<uint32_t*>(&sV[swz_c<kC>(klo_l, c8)]) + t) =
        klo_p ? pack_bf16x2(dv_acc[d][0], dv_acc[d][1]) : 0u;
    *(reinterpret_cast<uint32_t*>(&sV[swz_c<kC>(khi_l, c8)]) + t) =
        khi_p ? pack_bf16x2(dv_acc[d][2], dv_acc[d][3]) : 0u;
  }
  __syncthreads();
  {
    const int r = tid >> 3, c8 = tid & 7;
    const int k = k_base + r;
    if (k < L) {
      const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
      const bool ok = (s_kphys[r] != 0u);
      *(reinterpret_cast<uint4*>(dqkvg_out + (b_row + k) * 256 + 64) + c8) = ok ? sK[swz_c<kC>(r, c8)] : z0;
      *(reinterpret_cast<uint4*>(dqkvg_out + (b_row + k) * 256 + 128) + c8) = ok ? sV[swz_c<kC>(r, c8)] : z0;
    }
  }
}

// tm64_k1_fwd_v3_kernel: grid.y = N_tmpl -> reads z_in ONCE (not 2x!) and keeps sX live across half=0,1!
template <bool WRITE_ST>
__global__ void __launch_bounds__(256, 2) tm64_k1_fwd_v3_kernel(
    const bf* __restrict__ z_in_base,
    int64_t z_in_stride_bf,
    bf* __restrict__ planes_base,
    int64_t planes_b_stride_bf,
    int64_t planes_t_stride_bf,
    float* __restrict__ st_in_base,
    int64_t st_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_o,
    const bf* __restrict__ w_proj,
    const float* __restrict__ b_proj,
    const bf* __restrict__ w_gate,
    const float* __restrict__ b_gate,
    int64_t T,
    int L,
    float eps) {
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sX = smem;               // 64 * 8 (8 KiB) - kept live across half=0,1!
  uint4* sWp = sX + 64 * kC;      // 64 * 8 (8 KiB)
  uint4* sWg = sWp + 64 * kC;     // 64 * 8 (8 KiB)
  uint4* sP = sWg + 64 * kC;      // 64 * 8 (8 KiB)
  uint4* sG = sP + 64 * kC;       // 64 * 8 (8 KiB) -> 40 KiB total

  __shared__ uint8_t s_vrow[64];
  __shared__ uint8_t s_mrow[64];
  __shared__ float s_bp[64];
  __shared__ float s_bg[64];

  const int ti = blockIdx.y;
  const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_stride_bf;
  float* st_out = (WRITE_ST && st_in_base) ? (st_in_base + static_cast<int64_t>(ti) * st_t_stride_f32) : nullptr;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int is_gate = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const bool align_t = ((T & 7LL) == 0LL) && (row_base + 64 <= T);

  if (tid < 64) {
    const int64_t rg = row_base + tid;
    const bool vl = phys_live_row(rg, T, L, seq_mask);
    s_vrow[tid] = vl ? 1u : 0u;
    s_mrow[tid] = (vl && (!pair_mask_2d || pair_mask_2d[rg] != 0u)) ? 1u : 0u;
  }
  __syncthreads();
  for (int idx = tid; idx < 64 * kC; idx += 256) {
    const int r = idx >> 3, c8 = idx & 7;
    const bool ok = (s_vrow[r] != 0u);
    cp_async_16b_z(smem_u32(&sX[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(z_in + (ok ? (row_base + r) : 0) * 64) + c8, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  if (is_gate == 0) {
    warp_ln64_inplace<64, WRITE_ST>(
        sX, rlo_l, rhi_l, rlo, rhi, T, s_vrow[rlo_l] != 0u, s_vrow[rhi_l] != 0u, t,
        ln_s, ln_o, eps, st_out, nullptr, nullptr, nullptr, nullptr);
  }
  __syncthreads();

  const uint4* wp4 = reinterpret_cast<const uint4*>(w_proj);
  const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate);
  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const int c0 = half * 64, n8_off = half * kC;
    if (tid < 64) {
      s_bp[tid] = round_bf16(__ldg(b_proj + c0 + tid));
      s_bg[tid] = round_bf16(__ldg(b_gate + c0 + tid));
    }
    #pragma unroll
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int k = idx >> 3, n8 = idx & 7;
      cp_async_16b(smem_u32(&sWp[swz_c<kC>(k, n8)]), wp4 + k * 16 + n8_off + n8);
      cp_async_16b(smem_u32(&sWg[swz_c<kC>(k, n8)]), wg4 + k * 16 + n8_off + n8);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float acc[8][4];
    warp_gemm_64k_nt_x<64>(acc, sX, w_sub * 16, is_gate ? sWg : sWp, lane);
    uint4* sDst = is_gate ? sG : sP;
    const float* bs = is_gate ? s_bg : s_bp;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + 2 * t;
      const float b0 = bs[col], b1 = bs[col + 1];
      float v0 = round_bf16(round_bf16(acc[j][0]) + b0);
      float v1 = round_bf16(round_bf16(acc[j][1]) + b1);
      float v2 = round_bf16(round_bf16(acc[j][2]) + b0);
      float v3 = round_bf16(round_bf16(acc[j][3]) + b1);
      if (is_gate) {
        v0 = round_bf16(fast_sigf(v0)); v1 = round_bf16(fast_sigf(v1));
        v2 = round_bf16(fast_sigf(v2)); v3 = round_bf16(fast_sigf(v3));
      }
      *(reinterpret_cast<uint32_t*>(&sDst[swz_c<kC>(rlo_l, j)]) + t) = pack_bf16x2(v0, v1);
      *(reinterpret_cast<uint32_t*>(&sDst[swz_c<kC>(rhi_l, j)]) + t) = pack_bf16x2(v2, v3);
    }
    __syncthreads();
    // Transpose mask_2d * P * sig(G) into dead sWp!
    for (int idx = tid; idx < 64 * 8; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const bool mk = (s_mrow[r] != 0u);
      const uint4 pv = sP[swz_c<kC>(r, c8)], gv = sG[swz_c<kC>(r, c8)];
      const uint32_t pp[4] = {pv.x, pv.y, pv.z, pv.w}, gp[4] = {gv.x, gv.y, gv.z, gv.w};
      const int r_hi = r >> 3, r_lo = r & 7, c0_l = c8 << 3;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        reinterpret_cast<uint16_t*>(&sWp[swz_c<kC>(c0_l + 2 * p + 0, r_hi)])[r_lo] =
            __bfloat16_as_ushort(__float2bfloat16_rn(mk ? (bf16_lo(pp[p]) * bf16_lo(gp[p])) : 0.f));
        reinterpret_cast<uint16_t*>(&sWp[swz_c<kC>(c0_l + 2 * p + 1, r_hi)])[r_lo] =
            __bfloat16_as_ushort(__float2bfloat16_rn(mk ? (bf16_hi(pp[p]) * bf16_hi(gp[p])) : 0.f));
      }
    }
    __syncthreads();
    bf* plane_out = planes_base + static_cast<int64_t>(ti) * planes_t_stride_bf
                  + static_cast<int64_t>(half) * planes_b_stride_bf;
    store_smem_trans_to_plane_64x64(plane_out, sWp, row_base, T, align_t, tid, 256);
    __syncthreads();
  }
}

// ta64_f1_fwd_v3_kernel: grid.y = N_tmpl -> reads z_in ONCE (not 2x!) and keeps sX live across pair=0,1!
template <bool ENDING, bool WRITE_ST>
__global__ void __launch_bounds__(256, 2) ta64_f1_fwd_v3_kernel(
    const bf* __restrict__ z_in_base,
    int64_t z_t_stride_bf,
    bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    bf* __restrict__ b_base,
    int64_t b_t_stride_bf,
    float* __restrict__ st_base,
    int64_t st_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_o,
    const bf* __restrict__ w_qkvg,
    const bf* __restrict__ w_b,
    int L,
    float eps) {
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sX = smem;              // 64 * 8 (8 KiB) - kept live across pair=0,1!
  uint4* sW0 = sX + 64 * kC;     // 64 * 8 (8 KiB)
  uint4* sW1 = sW0 + 64 * kC;    // 64 * 8 (8 KiB)
  uint4* sO0 = sW1 + 64 * kC;    // 64 * 8 (8 KiB)
  uint4* sO1 = sO0 + 64 * kC;    // 64 * 8 (8 KiB) -> 40 KiB total

  __shared__ uint8_t s_vrow[64];
  __shared__ float s_wb[64 * 4];

  const int ti = blockIdx.y;
  const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_t_stride_bf;
  bf* qkvg_out = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  bf* b_out = b_base + static_cast<int64_t>(ti) * b_t_stride_bf;
  float* st_out = (WRITE_ST && st_base) ? (st_base + static_cast<int64_t>(ti) * st_t_stride_f32) : nullptr;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int half_w = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;

  auto to_orig = [&](int64_t r) -> int64_t {
    if (r >= T) return -1;
    if constexpr (!ENDING) return r;
    const int b = static_cast<int>(r / L);
    const int q = static_cast<int>(r - static_cast<int64_t>(b) * L);
    return static_cast<int64_t>(q) * L + b;
  };
  if (tid < 64) {
    const int64_t og = to_orig(row_base + tid);
    s_vrow[tid] = (og >= 0 && phys_live_row(og, T, L, seq_mask)) ? 1u : 0u;
  }
  s_wb[tid] = __bfloat162float(__ldg(w_b + tid));
  __syncthreads();
  for (int idx = tid; idx < 64 * kC; idx += 256) {
    const int r = idx >> 3, c8 = idx & 7;
    const int64_t og = s_vrow[r] ? to_orig(row_base + r) : 0;
    cp_async_16b_z(smem_u32(&sX[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(z_in + og * 64) + c8, s_vrow[r] != 0u);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const bool vlo = (s_vrow[rlo_l] != 0u), vhi = (s_vrow[rhi_l] != 0u);
  if (half_w == 0) {
    warp_ln64_inplace<64, WRITE_ST>(
        sX, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
        ln_s, ln_o, eps, st_out, nullptr, nullptr, nullptr, nullptr);
  }
  __syncthreads();

  if (half_w == 0) {
    float bl[4] = {0.f,0.f,0.f,0.f}, bh[4] = {0.f,0.f,0.f,0.f};
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t;
      const uint4 xl = sX[swz_c<kC>(rlo_l, c8)], xh = sX[swz_c<kC>(rhi_l, c8)];
      const uint32_t pl[4] = {xl.x, xl.y, xl.z, xl.w}, ph[4] = {xh.x, xh.y, xh.z, xh.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int k0 = c8 * 8 + 2 * p;
        const float xl0 = bf16_lo(pl[p]), xl1 = bf16_hi(pl[p]);
        const float xh0 = bf16_lo(ph[p]), xh1 = bf16_hi(ph[p]);
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
          const float w0 = s_wb[k0 * 4 + h], w1 = s_wb[(k0 + 1) * 4 + h];
          bl[h] += xl0 * w0 + xl1 * w1; bh[h] += xh0 * w0 + xh1 * w1;
        }
      }
    }
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
      bl[h] = shfl_sum4(bl[h]); bh[h] = shfl_sum4(bh[h]);
      if (t == 0) {
        if (rlo < T) b_out[static_cast<int64_t>(h) * T + rlo] = __float2bfloat16_rn(vlo ? bl[h] : 0.f);
        if (rhi < T) b_out[static_cast<int64_t>(h) * T + rhi] = __float2bfloat16_rn(vhi ? bh[h] : 0.f);
      }
    }
  }

  const uint4* wq4 = reinterpret_cast<const uint4*>(w_qkvg);
  #pragma unroll 1
  for (int pair = 0; pair < 2; ++pair) {
    const int n8_0 = (pair * 2) * kC, n8_1 = n8_0 + kC;
    #pragma unroll
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int k = idx >> 3, n8 = idx & 7;
      cp_async_16b(smem_u32(&sW0[swz_c<kC>(k, n8)]), wq4 + k * 32 + n8_0 + n8);
      cp_async_16b(smem_u32(&sW1[swz_c<kC>(k, n8)]), wq4 + k * 32 + n8_1 + n8);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    float acc[8][4];
    warp_gemm_64k_nt_x<64>(acc, sX, w_sub * 16, half_w ? sW1 : sW0, lane);
    uint4* sDst = half_w ? sO1 : sO0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      *(reinterpret_cast<uint32_t*>(&sDst[swz_c<kC>(rlo_l, j)]) + t) = vlo ? pack_bf16x2(acc[j][0], acc[j][1]) : 0u;
      *(reinterpret_cast<uint32_t*>(&sDst[swz_c<kC>(rhi_l, j)]) + t) = vhi ? pack_bf16x2(acc[j][2], acc[j][3]) : 0u;
    }
    __syncthreads();
    store_smem_row_to_gmem_u4(qkvg_out, 256, pair * 128, sO0, row_base, T, s_vrow, tid, 256);
    store_smem_row_to_gmem_u4(qkvg_out, 256, pair * 128 + 64, sO1, row_base, T, s_vrow, tid, 256);
    __syncthreads();
  }
}

// pt64_fwd_v3_kernel: grid.y = N_tmpl, dead sW1 1-pass exact-FP32 merge, coalesced uint4 store!
template <bool SAVE_MASK, bool ADD_RES>
__global__ void __launch_bounds__(256, 2) pt64_fwd_v3_kernel(
    const bf* __restrict__ z_in_base,
    int64_t z_in_stride_bf,
    bf* __restrict__ z_out_base,
    int64_t z_out_stride_bf,
    uint32_t* __restrict__ relu_base,
    int64_t relu_stride_u32,
    float* __restrict__ st_base,
    int64_t st_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_o,
    const bf* __restrict__ w1,
    const float* __restrict__ b1,
    const bf* __restrict__ w2,
    const float* __restrict__ b2,
    int64_t T,
    int L,
    float eps) {
  constexpr int kC = 8, kH8 = 16;
  extern __shared__ uint4 smem[];
  uint4* sX = smem;               // 64 * 8 (8 KiB)
  uint4* sW1 = sX + 64 * kC;      // 64 * 16 (16 KiB)
  uint4* sW2 = sW1 + 64 * kH8;    // 128 * 8 (16 KiB)

  __shared__ uint8_t s_vrow[64];
  __shared__ float s_b1[128];
  __shared__ float s_b2[64];

  const int ti = blockIdx.y;
  const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_stride_bf;
  bf* z_out = z_out_base + static_cast<int64_t>(ti) * z_out_stride_bf;
  uint32_t* relu_mask_u32 = (SAVE_MASK && relu_base) ? (relu_base + static_cast<int64_t>(ti) * relu_stride_u32) : nullptr;
  float* st_in_out = (SAVE_MASK && st_base) ? (st_base + static_cast<int64_t>(ti) * st_stride_f32) : nullptr;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int half = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;

  stage_row_live_mask(s_vrow, row_base, T, L, seq_mask, tid);
  if (tid < 128) s_b1[tid] = round_bf16(__ldg(b1 + tid));
  if (tid < 64) s_b2[tid] = round_bf16(__ldg(b2 + tid));
  const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
  const uint4* w2_4 = reinterpret_cast<const uint4*>(w2);
  #pragma unroll
  for (int idx = tid; idx < 64 * kH8; idx += 256) {
    const int k = idx >> 4, n8 = idx & 15;
    cp_async_16b(smem_u32(&sW1[swz_c<kH8>(k, n8)]), w1_4 + k * kH8 + n8);
  }
  #pragma unroll
  for (int idx = tid; idx < 128 * kC; idx += 256) {
    const int k = idx >> 3, n8 = idx & 7;
    cp_async_16b(smem_u32(&sW2[swz_c<kC>(k, n8)]), w2_4 + k * kC + n8);
  }
  cp_async_commit();
  __syncthreads();
  for (int idx = tid; idx < 64 * kC; idx += 256) {
    const int r = idx >> 3, c8 = idx & 7;
    const bool ok = (s_vrow[r] != 0u);
    cp_async_16b_z(smem_u32(&sX[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(z_in + (ok ? (row_base + r) : 0) * 64) + c8, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const bool vlo = (s_vrow[rlo_l] != 0u), vhi = (s_vrow[rhi_l] != 0u);
  if (half == 0) {
    warp_ln64_inplace<64, SAVE_MASK>(
        sX, rlo_l, rhi_l, rlo, rhi, T, vlo, vhi, t,
        ln_s, ln_o, eps, st_in_out, nullptr, nullptr, nullptr, nullptr);
  }
  __syncthreads();

  const int h0 = half * 64;
  float acc_h[8][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},
                       {0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  #pragma unroll 1
  for (int k16 = 0; k16 < 4; ++k16) {
    uint32_t af[4];
    ldmatrix_x4(af, smem_u32(&sX[swz_c<kC>(w_sub * 16 + lm_r, k16 * 2 + lm_c8)]));
    #pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t bp[4];
      ldmatrix_x4_trans(bp, smem_u32(&sW1[swz_c<kH8>(k16 * 16 + lm_r, half * 8 + np * 2 + lm_c8)]));
      mma_m16n8k16(acc_h[np * 2 + 0], af, bp[0], bp[1]);
      mma_m16n8k16(acc_h[np * 2 + 1], af, bp[2], bp[3]);
    }
  }
  uint32_t h_bf[4][4];
  uint32_t ml[2] = {0u, 0u}, mh[2] = {0u, 0u};
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c0 = h0 + j * 8 + 2 * t;
    const float p0 = round_bf16(round_bf16(acc_h[j][0]) + s_b1[c0]);
    const float p1 = round_bf16(round_bf16(acc_h[j][1]) + s_b1[c0 + 1]);
    const float p2 = round_bf16(round_bf16(acc_h[j][2]) + s_b1[c0]);
    const float p3 = round_bf16(round_bf16(acc_h[j][3]) + s_b1[c0 + 1]);
    const uint32_t a0 = p0 > 0.f, a1 = p1 > 0.f, a2 = p2 > 0.f, a3 = p3 > 0.f;
    if constexpr (SAVE_MASK) {
      const int wi = j >> 2, sh = (j & 3) * 8 + 2 * t;
      ml[wi] |= (a0 << sh) | (a1 << (sh + 1));
      mh[wi] |= (a2 << sh) | (a3 << (sh + 1));
    }
    const int kt = j >> 1;
    if ((j & 1) == 0) { h_bf[kt][0] = pack_bf16x2(a0 ? p0 : 0.f, a1 ? p1 : 0.f); h_bf[kt][1] = pack_bf16x2(a2 ? p2 : 0.f, a3 ? p3 : 0.f); }
    else              { h_bf[kt][2] = pack_bf16x2(a0 ? p0 : 0.f, a1 ? p1 : 0.f); h_bf[kt][3] = pack_bf16x2(a2 ? p2 : 0.f, a3 ? p3 : 0.f); }
  }
  if constexpr (SAVE_MASK) {
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
      ml[w] = shfl_or4(ml[w]); mh[w] = shfl_or4(mh[w]);
      if (t == 0 && relu_mask_u32 != nullptr) {
        if (rlo < T) relu_mask_u32[rlo * kPtMaskWords + half * 2 + w] = vlo ? ml[w] : 0u;
        if (rhi < T) relu_mask_u32[rhi * kPtMaskWords + half * 2 + w] = vhi ? mh[w] : 0u;
      }
    }
  }
  float acc_y[8][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},
                       {0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  #pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    #pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t bp[4];
      ldmatrix_x4_trans(bp, smem_u32(&sW2[swz_c<kC>(h0 + kt * 16 + lm_r, np * 2 + lm_c8)]));
      mma_m16n8k16(acc_y[np * 2 + 0], h_bf[kt], bp[0], bp[1]);
      mma_m16n8k16(acc_y[np * 2 + 1], h_bf[kt], bp[2], bp[3]);
    }
  }
  __syncthreads();
  // Single-pass exact FP32 merge via dead 16 KiB sW1 -> stage to sX -> coalesced uint4 global store!
  float* sSumF = reinterpret_cast<float*>(sW1);
  if (half == 1) {
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int col = n * 8 + 2 * t;
      sSumF[rlo_l * 64 + col] = acc_y[n][0];
      sSumF[rlo_l * 64 + col + 1] = acc_y[n][1];
      sSumF[rhi_l * 64 + col] = acc_y[n][2];
      sSumF[rhi_l * 64 + col + 1] = acc_y[n][3];
    }
  }
  __syncthreads();
  if (half == 0) {
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int col = n * 8 + 2 * t;
      const float y0 = round_bf16(round_bf16(acc_y[n][0] + sSumF[rlo_l * 64 + col]) + s_b2[col]);
      const float y1 = round_bf16(round_bf16(acc_y[n][1] + sSumF[rlo_l * 64 + col + 1]) + s_b2[col + 1]);
      const float y2 = round_bf16(round_bf16(acc_y[n][2] + sSumF[rhi_l * 64 + col]) + s_b2[col]);
      const float y3 = round_bf16(round_bf16(acc_y[n][3] + sSumF[rhi_l * 64 + col + 1]) + s_b2[col + 1]);
      *(reinterpret_cast<uint32_t*>(&sX[swz_c<kC>(rlo_l, n)]) + t) = vlo ? pack_bf16x2(y0, y1) : 0u;
      *(reinterpret_cast<uint32_t*>(&sX[swz_c<kC>(rhi_l, n)]) + t) = vhi ? pack_bf16x2(y2, y3) : 0u;
    }
  }
  __syncthreads();
  const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
  for (int idx = tid; idx < 64 * kC; idx += 256) {
    const int r = idx >> 3, c8 = idx & 7;
    const int64_t rg = row_base + r;
    if (rg >= T) continue;
    if (!s_vrow[r]) { *(reinterpret_cast<uint4*>(z_out + rg * 64) + c8) = z0; continue; }
    uint4 ov = sX[swz_c<kC>(r, c8)];
    if constexpr (ADD_RES) {
      const uint4 rv = __ldg(reinterpret_cast<const uint4*>(z_in + rg * 64) + c8);
      const uint32_t op[4] = {ov.x, ov.y, ov.z, ov.w}, rp[4] = {rv.x, rv.y, rv.z, rv.w};
      uint32_t out[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p)
        out[p] = pack_bf16x2(bf16_lo(op[p]) + bf16_lo(rp[p]), bf16_hi(op[p]) + bf16_hi(rp[p]));
      ov = make_uint4(out[0], out[1], out[2], out[3]);
    }
    *(reinterpret_cast<uint4*>(z_out + rg * 64) + c8) = ov;
  }
}

// ---------------------------------------------------------------------------
// 16. W4-4 v4 TriAttn Backward Fast Path:
//     - ta64_attn_bwd_dkv_4h_v3_kernel: BK=32, BQ=32, NB=1, K/V pinned in regs (1x load!),
//       2-stage double-buffered sQ/sDO/sB (32 KiB SMEM, 0 atomics, up to 3 CTAs/SM!)
//     - ta64_attn_bwd_dq_4h_v3_kernel: BQ=64, BK=32, NB=2 (2x fewer K/V loads & sK/sV ldmatrix,
//       40 KiB SMEM, red_add_f32x2 on sm_90+ when ALIGN8!)
// ---------------------------------------------------------------------------
template <bool ENDING, bool ALIGN8>
__global__ void __launch_bounds__(256, 2) ta64_attn_bwd_dkv_4h_v3_kernel(
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ do_base,
    int64_t do_t_stride_bf,
    const bf* __restrict__ bias_base,
    int64_t bias_t_stride_bf,
    const float* __restrict__ lse_base,
    int64_t lse_t_stride_f32,
    const float* __restrict__ delta_base,
    int64_t delta_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg_base,
    int64_t dqkvg_t_stride_bf,
    int L) {
  constexpr int kBK = 32, kBQ = 32, kC = 8, kCB = 4;
  extern __shared__ uint4 smem[];
  uint4* sQ = smem;                        // 2 * 32 * 8 (8 KiB)
  uint4* sDO = sQ + 2 * kBQ * kC;          // 2 * 32 * 8 (8 KiB)
  uint4* sB = sDO + 2 * kBQ * kC;          // 2 * 4 * 32 * 4 (16 KiB) -> total 32 KiB!

  __shared__ float s_lse[2][4][kBQ];
  __shared__ float s_del[2][4][kBQ];
  __shared__ uint8_t s_qphys[2][kBQ];
  __shared__ uint8_t s_kphys[kBK];
  __shared__ uint8_t s_klogic[kBK];

  const int ti = blockIdx.z;
  const bf* qkvg = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  const bf* do_in = do_base + static_cast<int64_t>(ti) * do_t_stride_bf;
  const bf* bias = bias_base + static_cast<int64_t>(ti) * bias_t_stride_bf;
  const float* lse_in = lse_base + static_cast<int64_t>(ti) * lse_t_stride_f32;
  const float* delta_in = delta_base + static_cast<int64_t>(ti) * delta_t_stride_f32;
  bf* dqkvg_out = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int h = wid & 3;
  const int kt_w = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int k_base = blockIdx.x * kBK;
  const int b = blockIdx.y;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t b_row = static_cast<int64_t>(b) * L;
  const int klo_l = kt_w * 16 + g, khi_l = klo_l + 8;
  const float inv_L = 1.f / static_cast<float>(L);

  if (tid < kBK) {
    const int k = k_base + tid;
    const bool kp = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
    s_kphys[tid] = kp ? 1u : 0u;
    s_klogic[tid] = (kp && logic_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
  }
  __syncthreads();

  // Load K and V ONCE into kf/vf regs using sQ[0] and sDO[0] as temp staging!
  {
    const int r = tid >> 3, c8 = tid & 7;
    const int k = k_base + r;
    const bool kok = (s_kphys[r] != 0u);
    const int64_t kro = kok ? ((b_row + k) * 256) : 0;
    cp_async_16b_z(smem_u32(&sQ[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + kro + 64) + c8, kok);
    cp_async_16b_z(smem_u32(&sDO[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + kro + 128) + c8, kok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t kf[4], vf[4];
  ldmatrix_x4(kf, smem_u32(&sQ[swz_c<kC>(kt_w * 16 + lm_r, h * 2 + lm_c8)]));
  ldmatrix_x4(vf, smem_u32(&sDO[swz_c<kC>(kt_w * 16 + lm_r, h * 2 + lm_c8)]));
  __syncthreads();

  auto issue_stage = [&](int stage, int q0) {
    if (tid < kBQ) {
      const int q = q0 + tid;
      s_qphys[stage][tid] = (q < L && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask)) ? 1u : 0u;
    }
    if (tid < 4 * kBQ) {
      const int hh = tid >> 5;
      const int qr = tid & 31;
      const int q = q0 + qr;
      const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
      s_lse[stage][hh][qr] = ok ? __ldg(lse_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
      s_del[stage][hh][qr] = ok ? __ldg(delta_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
    }
    uint4* sQs = sQ + stage * (kBQ * kC);
    uint4* sDOs = sDO + stage * (kBQ * kC);
    uint4* sBs = sB + stage * (4 * kBQ * kCB);
    {
      const int r = tid >> 3, c8 = tid & 7;
      const int q = q0 + r;
      const bool qok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
      const int64_t qro = qok ? ((b_row + q) * 256) : 0;
      cp_async_16b_z(smem_u32(&sQs[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + qro) + c8, qok);
      cp_async_16b_z(smem_u32(&sDOs[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(do_in + (qok ? ((b_row + q) * 64) : 0)) + c8, qok);
    }
    if constexpr (ALIGN8) {
      #pragma unroll
      for (int idx = tid; idx < 4 * kBQ * kCB; idx += 256) {
        const int hh = idx >> 7;
        const int rem = idx & 127;
        const int r = rem >> 2, c8 = rem & 3;
        const int q = q0 + r, k = k_base + c8 * 8;
        const bool ok = (q < L) && (k < L);
        const bf* bp = bias + static_cast<int64_t>(hh) * T + (ok ? (static_cast<int64_t>(q) * L + k) : 0);
        cp_async_16b_z(smem_u32(&sBs[hh * (kBQ * kCB) + swz_c<kCB>(r, c8)]), bp, ok);
      }
      cp_async_commit();
    } else {
      cp_async_commit();
      for (int idx = tid; idx < 4 * kBQ * kBK; idx += 256) {
        const int hh = idx >> 10;
        const int rem = idx & 1023;
        const int r = rem >> 5, c = rem & 31;
        const int q = q0 + r, k = k_base + c;
        bf* sbb = reinterpret_cast<bf*>(sBs + hh * (kBQ * kCB));
        sbb[r * kBK + c] = (q < L && k < L)
            ? __ldg(bias + static_cast<int64_t>(hh) * T + static_cast<int64_t>(q) * L + k)
            : __float2bfloat16_rn(0.f);
      }
    }
  };

  float dk_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float dv_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const bool klo_p = (s_kphys[klo_l] != 0u);
  const bool khi_p = (s_kphys[khi_l] != 0u);
  const float mb_lo = s_klogic[klo_l] ? 0.f : kMaskBias;
  const float mb_hi = s_klogic[khi_l] ? 0.f : kMaskBias;

  int cs = 0;
  issue_stage(0, 0);
  cp_async_wait<0>();
  __syncthreads();

  for (int q0 = 0; q0 < L; q0 += kBQ) {
    const int ns = cs ^ 1;
    const int next_q0 = q0 + kBQ;
    if (next_q0 < L) issue_stage(ns, next_q0);

    uint4* sQc = sQ + cs * (kBQ * kC);
    uint4* sDOc = sDO + cs * (kBQ * kC);
    uint4* sBh = sB + cs * (4 * kBQ * kCB) + h * (kBQ * kCB);

    #pragma unroll 1
    for (int kt = 0; kt < 2; ++kt) {
      float st[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      float dpt[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      {
        uint32_t bq[4], bdo[4];
        ldmatrix_x4(bq, smem_u32(&sQc[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
        ldmatrix_x4(bdo, smem_u32(&sDOc[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
        mma_m16n8k16(st[0], kf, bq[0], bq[1]);
        mma_m16n8k16(st[1], kf, bq[2], bq[3]);
        mma_m16n8k16(dpt[0], vf, bdo[0], bdo[1]);
        mma_m16n8k16(dpt[1], vf, bdo[2], bdo[3]);
      }
      uint32_t b_tr[4];
      if constexpr (ALIGN8) {
        ldmatrix_x4_trans(b_tr, smem_u32(&sBh[swz_c<kCB>(kt * 16 + lm_r, kt_w * 2 + lm_c8)]));
      }
      uint32_t ptf[4], dstf[4];
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int qr0 = kt * 16 + sub * 8 + 2 * t;
        const int qr1 = qr0 + 1;
        const bool ok_q0 = (s_qphys[cs][qr0] != 0u);
        const bool ok_q1 = (s_qphys[cs][qr1] != 0u);
        const float lse0 = s_lse[cs][h][qr0], lse1 = s_lse[cs][h][qr1];
        const float del0 = s_del[cs][h][qr0], del1 = s_del[cs][h][qr1];
        const bool allm_q0 = ok_q0 && (lse0 < kAllMaskedLseThresh);
        const bool allm_q1 = ok_q1 && (lse1 < kAllMaskedLseThresh);
        float bl0, bl1, bh0, bh1;
        if constexpr (ALIGN8) {
          bl0 = bf16_lo(b_tr[sub]); bl1 = bf16_hi(b_tr[sub]);
          bh0 = bf16_lo(b_tr[sub + 2]); bh1 = bf16_hi(b_tr[sub + 2]);
        } else {
          const bf* sbb = reinterpret_cast<const bf*>(sBh);
          bl0 = __bfloat162float(sbb[qr0 * kBK + klo_l]);
          bl1 = __bfloat162float(sbb[qr1 * kBK + klo_l]);
          bh0 = __bfloat162float(sbb[qr0 * kBK + khi_l]);
          bh1 = __bfloat162float(sbb[qr1 * kBK + khi_l]);
        }
        const float r0 = st[sub][0] * kAttnScale16 + bl0 + mb_lo;
        const float r1 = st[sub][1] * kAttnScale16 + bl1 + mb_lo;
        const float r2 = st[sub][2] * kAttnScale16 + bh0 + mb_hi;
        const float r3 = st[sub][3] * kAttnScale16 + bh1 + mb_hi;
        const bool v0 = klo_p && ok_q0 && !allm_q0 && (r0 >= -kLogitClip) && (r0 <= kLogitClip);
        const bool v1 = klo_p && ok_q1 && !allm_q1 && (r1 >= -kLogitClip) && (r1 <= kLogitClip);
        const bool v2 = khi_p && ok_q0 && !allm_q0 && (r2 >= -kLogitClip) && (r2 <= kLogitClip);
        const bool v3 = khi_p && ok_q1 && !allm_q1 && (r3 >= -kLogitClip) && (r3 <= kLogitClip);
        const float p0 = (klo_p && ok_q0) ? (allm_q0 ? inv_L : exp2_approx((fminf(fmaxf(r0, -kLogitClip), kLogitClip) - lse0) * kLog2E)) : 0.f;
        const float p1 = (klo_p && ok_q1) ? (allm_q1 ? inv_L : exp2_approx((fminf(fmaxf(r1, -kLogitClip), kLogitClip) - lse1) * kLog2E)) : 0.f;
        const float p2 = (khi_p && ok_q0) ? (allm_q0 ? inv_L : exp2_approx((fminf(fmaxf(r2, -kLogitClip), kLogitClip) - lse0) * kLog2E)) : 0.f;
        const float p3 = (khi_p && ok_q1) ? (allm_q1 ? inv_L : exp2_approx((fminf(fmaxf(r3, -kLogitClip), kLogitClip) - lse1) * kLog2E)) : 0.f;
        ptf[sub * 2 + 0] = pack_bf16x2(p0, p1);
        ptf[sub * 2 + 1] = pack_bf16x2(p2, p3);
        dstf[sub * 2 + 0] = pack_bf16x2(v0 ? (p0 * (dpt[sub][0] - del0) * kAttnScale16) : 0.f,
                                        v1 ? (p1 * (dpt[sub][1] - del1) * kAttnScale16) : 0.f);
        dstf[sub * 2 + 1] = pack_bf16x2(v2 ? (p2 * (dpt[sub][2] - del0) * kAttnScale16) : 0.f,
                                        v3 ? (p3 * (dpt[sub][3] - del1) * kAttnScale16) : 0.f);
      }
      uint32_t bdo[4], bq[4];
      ldmatrix_x4_trans(bdo, smem_u32(&sDOc[swz_c<kC>(kt * 16 + lm_r, h * 2 + lm_c8)]));
      ldmatrix_x4_trans(bq, smem_u32(&sQc[swz_c<kC>(kt * 16 + lm_r, h * 2 + lm_c8)]));
      mma_m16n8k16(dv_acc[0], ptf, bdo[0], bdo[1]);
      mma_m16n8k16(dv_acc[1], ptf, bdo[2], bdo[3]);
      mma_m16n8k16(dk_acc[0], dstf, bq[0], bq[1]);
      mma_m16n8k16(dk_acc[1], dstf, bq[2], bq[3]);
    }
    if (next_q0 < L) {
      cp_async_wait<0>();
      cs = ns;
    }
    __syncthreads();
  }

  // Coalesced uint4 stores of dK[b, k, 0:64] and dV[b, k, 0:64] via dead sQ[0] / sDO[0]!
  #pragma unroll
  for (int d = 0; d < 2; ++d) {
    const int c8 = h * 2 + d;
    *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(klo_l, c8)]) + t) =
        klo_p ? pack_bf16x2(dk_acc[d][0], dk_acc[d][1]) : 0u;
    *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(khi_l, c8)]) + t) =
        khi_p ? pack_bf16x2(dk_acc[d][2], dk_acc[d][3]) : 0u;
    *(reinterpret_cast<uint32_t*>(&sDO[swz_c<kC>(klo_l, c8)]) + t) =
        klo_p ? pack_bf16x2(dv_acc[d][0], dv_acc[d][1]) : 0u;
    *(reinterpret_cast<uint32_t*>(&sDO[swz_c<kC>(khi_l, c8)]) + t) =
        khi_p ? pack_bf16x2(dv_acc[d][2], dv_acc[d][3]) : 0u;
  }
  __syncthreads();
  {
    const int r = tid >> 3, c8 = tid & 7;
    const int k = k_base + r;
    if (k < L) {
      const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
      const bool ok = (s_kphys[r] != 0u);
      *(reinterpret_cast<uint4*>(dqkvg_out + (b_row + k) * 256 + 64) + c8) = ok ? sQ[swz_c<kC>(r, c8)] : z0;
      *(reinterpret_cast<uint4*>(dqkvg_out + (b_row + k) * 256 + 128) + c8) = ok ? sDO[swz_c<kC>(r, c8)] : z0;
    }
  }
}

// ta64_attn_bwd_dq_4h_v3_kernel: BQ=64, BK=32, NB=2 (40 KiB dyn + 4.2 KiB static SMEM).
// 2x fewer K/V global loads and sK/sV ldmatrix than v2 BQ=32!
template <bool ENDING, bool ALIGN8, int NB>
__global__ void __launch_bounds__(256, 2) ta64_attn_bwd_dq_4h_v3_kernel(
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ do_base,
    int64_t do_t_stride_bf,
    const bf* __restrict__ bias_base,
    int64_t bias_t_stride_bf,
    const float* __restrict__ lse_base,
    int64_t lse_t_stride_f32,
    const float* __restrict__ delta_base,
    int64_t delta_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg_base,
    int64_t dqkvg_t_stride_bf,
    float* __restrict__ dbias_base,
    int64_t dbias_t_stride_f32,
    int L) {
  constexpr int kBQ = 64, kBK = 32, kC = 8, kCB = 4;
  extern __shared__ uint4 smem[];
  uint4* sQ = smem;                     // 64 * 8 (8 KiB)
  uint4* sDO = sQ + kBQ * kC;           // 64 * 8 (8 KiB)
  uint4* sK = sDO + kBQ * kC;           // 32 * 8 (4 KiB)
  uint4* sV = sK + kBK * kC;            // 32 * 8 (4 KiB)
  uint4* sB = sV + kBK * kC;            // 4 * 64 * 4 (16 KiB) -> total 40 KiB

  __shared__ uint8_t s_kvalid[kBK];
  __shared__ float s_lse_b[NB][4][kBQ];
  __shared__ float s_del_b[NB][4][kBQ];
  __shared__ uint8_t s_qflag[NB][kBQ];

  const int ti = blockIdx.z;
  const bf* qkvg = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  const bf* do_in = do_base + static_cast<int64_t>(ti) * do_t_stride_bf;
  const bf* bias = bias_base + static_cast<int64_t>(ti) * bias_t_stride_bf;
  const float* lse_in = lse_base + static_cast<int64_t>(ti) * lse_t_stride_f32;
  const float* delta_in = delta_base + static_cast<int64_t>(ti) * delta_t_stride_f32;
  bf* dqkvg_out = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;
  float* dbias_f32 = dbias_base + static_cast<int64_t>(ti) * dbias_t_stride_f32;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int h = wid & 3;
  const int qt = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int q_base = blockIdx.x * kBQ;
  const int b0 = blockIdx.y * NB;
  const int64_t T = static_cast<int64_t>(L) * L;

  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    const int b = b0 + bb;
    if (b < L) {
      const int64_t b_row = static_cast<int64_t>(b) * L;
      if (tid < kBQ) {
        const int q = q_base + tid;
        s_qflag[bb][tid] = (q < L && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask)) ? 1u : 0u;
      }
      if (tid < 4 * kBQ) {
        const int hh = tid >> 6;
        const int qr = tid & 63;
        const int q = q_base + qr;
        const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
        s_lse_b[bb][hh][qr] = ok ? __ldg(lse_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
        s_del_b[bb][hh][qr] = ok ? __ldg(delta_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
      }
    } else if (tid < kBQ) {
      s_qflag[bb][tid] = 0u;
    }
  }
  __syncthreads();

  float dq_acc[NB][2][2][4];
  #pragma unroll
  for (int bb = 0; bb < NB; ++bb)
    for (int qs = 0; qs < 2; ++qs)
      for (int d = 0; d < 2; ++d)
        dq_acc[bb][qs][d][0] = dq_acc[bb][qs][d][1] = dq_acc[bb][qs][d][2] = dq_acc[bb][qs][d][3] = 0.f;

  uint4* sBh = sB + h * (kBQ * kCB);
  float* db_base = dbias_f32 + static_cast<int64_t>(h) * T;

  for (int k0 = 0; k0 < L; k0 += kBK) {
    if constexpr (ALIGN8) {
      #pragma unroll
      for (int idx = tid; idx < 4 * kBQ * kCB; idx += 256) {
        const int hh = idx >> 8;
        const int rem = idx & 255;
        const int r = rem >> 2, c8 = rem & 3;
        const int q = q_base + r, k = k0 + c8 * 8;
        const bool ok = (q < L) && (k < L);
        const bf* bp = bias + static_cast<int64_t>(hh) * T + (ok ? (static_cast<int64_t>(q) * L + k) : 0);
        cp_async_16b_z(smem_u32(&sB[hh * (kBQ * kCB) + swz_c<kCB>(r, c8)]), bp, ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
    } else {
      for (int idx = tid; idx < 4 * kBQ * kBK; idx += 256) {
        const int hh = idx >> 11;
        const int rem = idx & 2047;
        const int r = rem >> 5, c = rem & 31;
        const int q = q_base + r, k = k0 + c;
        bf* sbb = reinterpret_cast<bf*>(sB + hh * (kBQ * kCB));
        sbb[r * kBK + c] = (q < L && k < L)
            ? __ldg(bias + static_cast<int64_t>(hh) * T + static_cast<int64_t>(q) * L + k)
            : __float2bfloat16_rn(0.f);
      }
    }
    __syncthreads();

    float db_acc[2][4][4];
    #pragma unroll
    for (int qs = 0; qs < 2; ++qs)
      for (int nt = 0; nt < 4; ++nt)
        db_acc[qs][nt][0] = db_acc[qs][nt][1] = db_acc[qs][nt][2] = db_acc[qs][nt][3] = 0.f;

    #pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
      const int b = b0 + bb;
      if (b >= L) break;
      const int64_t b_row = static_cast<int64_t>(b) * L;
      if (tid < kBK) {
        const int k = k0 + tid;
        s_kvalid[tid] = (k < L && logic_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
      }
      #pragma unroll
      for (int idx = tid; idx < kBQ * kC; idx += 256) {
        const int r = idx >> 3, c8 = idx & 7;
        const int q = q_base + r;
        const bool qok = (q < L) && (s_qflag[bb][r] != 0u);
        cp_async_16b_z(smem_u32(&sQ[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(qkvg + (qok ? ((b_row + q) * 256) : 0)) + c8, qok);
        cp_async_16b_z(smem_u32(&sDO[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(do_in + (qok ? ((b_row + q) * 64) : 0)) + c8, qok);
      }
      {
        const int r = tid >> 3, c8 = tid & 7;
        const int k = k0 + r;
        const bool kok = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
        const int64_t kro = kok ? ((b_row + k) * 256) : 0;
        cp_async_16b_z(smem_u32(&sK[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(qkvg + kro + 64) + c8, kok);
        cp_async_16b_z(smem_u32(&sV[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(qkvg + kro + 128) + c8, kok);
      }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();

      #pragma unroll 1
      for (int kt = 0; kt < 2; ++kt) {
        uint32_t bk[4], bv[4], k_tr[4];
        ldmatrix_x4(bk, smem_u32(&sK[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
        ldmatrix_x4(bv, smem_u32(&sV[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
        ldmatrix_x4_trans(k_tr, smem_u32(&sK[swz_c<kC>(kt * 16 + lm_r, h * 2 + lm_c8)]));

        #pragma unroll 1
        for (int qs = 0; qs < 2; ++qs) {
          const int qlo_l = qs * 32 + qt * 16 + g, qhi_l = qlo_l + 8;
          const bool qlo_p = (s_qflag[bb][qlo_l] != 0u);
          const bool qhi_p = (s_qflag[bb][qhi_l] != 0u);
          const float lse_lo = qlo_p ? s_lse_b[bb][h][qlo_l] : 0.f;
          const float lse_hi = qhi_p ? s_lse_b[bb][h][qhi_l] : 0.f;
          const bool allm_lo = qlo_p && (lse_lo < kAllMaskedLseThresh);
          const bool allm_hi = qhi_p && (lse_hi < kAllMaskedLseThresh);
          const float del_lo = qlo_p ? s_del_b[bb][h][qlo_l] : 0.f;
          const float del_hi = qhi_p ? s_del_b[bb][h][qhi_l] : 0.f;

          uint32_t qf[4], dof[4];
          ldmatrix_x4(qf, smem_u32(&sQ[swz_c<kC>(qs * 32 + qt * 16 + lm_r, h * 2 + lm_c8)]));
          ldmatrix_x4(dof, smem_u32(&sDO[swz_c<kC>(qs * 32 + qt * 16 + lm_r, h * 2 + lm_c8)]));

          float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
          float dp[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
          mma_m16n8k16(s[0], qf, bk[0], bk[1]);
          mma_m16n8k16(s[1], qf, bk[2], bk[3]);
          mma_m16n8k16(dp[0], dof, bv[0], bv[1]);
          mma_m16n8k16(dp[1], dof, bv[2], bv[3]);

          uint32_t dsf[4];
          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int nt = kt * 2 + sub;
            const int c0 = nt * 8 + 2 * t;
            const int ka = k0 + c0, kb = ka + 1;
            const float mb0 = s_kvalid[c0] ? 0.f : kMaskBias;
            const float mb1 = s_kvalid[c0 + 1] ? 0.f : kMaskBias;
            float bv_l0, bv_l1, bv_h0, bv_h1;
            if constexpr (ALIGN8) {
              const uint32_t bl = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(qlo_l, nt)]) + t);
              const uint32_t bh = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(qhi_l, nt)]) + t);
              bv_l0 = bf16_lo(bl); bv_l1 = bf16_hi(bl);
              bv_h0 = bf16_lo(bh); bv_h1 = bf16_hi(bh);
            } else {
              const bf* sbb = reinterpret_cast<const bf*>(sBh);
              bv_l0 = __bfloat162float(sbb[qlo_l * kBK + c0]);
              bv_l1 = __bfloat162float(sbb[qlo_l * kBK + c0 + 1]);
              bv_h0 = __bfloat162float(sbb[qhi_l * kBK + c0]);
              bv_h1 = __bfloat162float(sbb[qhi_l * kBK + c0 + 1]);
            }
            const float r0 = s[sub][0] * kAttnScale16 + bv_l0 + mb0;
            const float r1 = s[sub][1] * kAttnScale16 + bv_l1 + mb1;
            const float r2 = s[sub][2] * kAttnScale16 + bv_h0 + mb0;
            const float r3 = s[sub][3] * kAttnScale16 + bv_h1 + mb1;
            const bool ok0 = qlo_p && !allm_lo && (ka < L) && (r0 >= -kLogitClip) && (r0 <= kLogitClip);
            const bool ok1 = qlo_p && !allm_lo && (kb < L) && (r1 >= -kLogitClip) && (r1 <= kLogitClip);
            const bool ok2 = qhi_p && !allm_hi && (ka < L) && (r2 >= -kLogitClip) && (r2 <= kLogitClip);
            const bool ok3 = qhi_p && !allm_hi && (kb < L) && (r3 >= -kLogitClip) && (r3 <= kLogitClip);
            const float ds0 = ok0 ? (exp2_approx((r0 - lse_lo) * kLog2E) * (dp[sub][0] - del_lo)) : 0.f;
            const float ds1 = ok1 ? (exp2_approx((r1 - lse_lo) * kLog2E) * (dp[sub][1] - del_lo)) : 0.f;
            const float ds2 = ok2 ? (exp2_approx((r2 - lse_hi) * kLog2E) * (dp[sub][2] - del_hi)) : 0.f;
            const float ds3 = ok3 ? (exp2_approx((r3 - lse_hi) * kLog2E) * (dp[sub][3] - del_hi)) : 0.f;
            if (qs == 0) {
              if (kt == 0) {
                if (sub == 0) { db_acc[0][0][0] += ds0; db_acc[0][0][1] += ds1; db_acc[0][0][2] += ds2; db_acc[0][0][3] += ds3; }
                else          { db_acc[0][1][0] += ds0; db_acc[0][1][1] += ds1; db_acc[0][1][2] += ds2; db_acc[0][1][3] += ds3; }
              } else {
                if (sub == 0) { db_acc[0][2][0] += ds0; db_acc[0][2][1] += ds1; db_acc[0][2][2] += ds2; db_acc[0][2][3] += ds3; }
                else          { db_acc[0][3][0] += ds0; db_acc[0][3][1] += ds1; db_acc[0][3][2] += ds2; db_acc[0][3][3] += ds3; }
              }
            } else {
              if (kt == 0) {
                if (sub == 0) { db_acc[1][0][0] += ds0; db_acc[1][0][1] += ds1; db_acc[1][0][2] += ds2; db_acc[1][0][3] += ds3; }
                else          { db_acc[1][1][0] += ds0; db_acc[1][1][1] += ds1; db_acc[1][1][2] += ds2; db_acc[1][1][3] += ds3; }
              } else {
                if (sub == 0) { db_acc[1][2][0] += ds0; db_acc[1][2][1] += ds1; db_acc[1][2][2] += ds2; db_acc[1][2][3] += ds3; }
                else          { db_acc[1][3][0] += ds0; db_acc[1][3][1] += ds1; db_acc[1][3][2] += ds2; db_acc[1][3][3] += ds3; }
              }
            }
            dsf[sub * 2 + 0] = pack_bf16x2(ds0 * kAttnScale16, ds1 * kAttnScale16);
            dsf[sub * 2 + 1] = pack_bf16x2(ds2 * kAttnScale16, ds3 * kAttnScale16);
          }
          if (qs == 0) {
            mma_m16n8k16(dq_acc[bb][0][0], dsf, k_tr[0], k_tr[1]);
            mma_m16n8k16(dq_acc[bb][0][1], dsf, k_tr[2], k_tr[3]);
          } else {
            mma_m16n8k16(dq_acc[bb][1][0], dsf, k_tr[0], k_tr[1]);
            mma_m16n8k16(dq_acc[bb][1][1], dsf, k_tr[2], k_tr[3]);
          }
        }
      }
      __syncthreads();
    }

    #pragma unroll
    for (int qs = 0; qs < 2; ++qs) {
      const int qlo = q_base + qs * 32 + qt * 16 + g, qhi = qlo + 8;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = nt * 8 + 2 * t;
        const int ka = k0 + c0, kb = ka + 1;
        if (qlo < L) {
          if constexpr (ALIGN8) {
            if (ka < L) red_add_f32x2(db_base + static_cast<int64_t>(qlo) * L + ka, db_acc[qs][nt][0], db_acc[qs][nt][1]);
          } else {
            if (ka < L && db_acc[qs][nt][0] != 0.f) red_add_f32(db_base + static_cast<int64_t>(qlo) * L + ka, db_acc[qs][nt][0]);
            if (kb < L && db_acc[qs][nt][1] != 0.f) red_add_f32(db_base + static_cast<int64_t>(qlo) * L + kb, db_acc[qs][nt][1]);
          }
        }
        if (qhi < L) {
          if constexpr (ALIGN8) {
            if (ka < L) red_add_f32x2(db_base + static_cast<int64_t>(qhi) * L + ka, db_acc[qs][nt][2], db_acc[qs][nt][3]);
          } else {
            if (ka < L && db_acc[qs][nt][2] != 0.f) red_add_f32(db_base + static_cast<int64_t>(qhi) * L + ka, db_acc[qs][nt][2]);
            if (kb < L && db_acc[qs][nt][3] != 0.f) red_add_f32(db_base + static_cast<int64_t>(qhi) * L + kb, db_acc[qs][nt][3]);
          }
        }
      }
    }
  }

  // Coalesced uint4 stores of dQ[b, q, 0:64] via dead sQ!
  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    const int b = b0 + bb;
    if (b >= L) break;
    #pragma unroll
    for (int qs = 0; qs < 2; ++qs) {
      const int qlo_l = qs * 32 + qt * 16 + g, qhi_l = qlo_l + 8;
      const bool qlo_p = (s_qflag[bb][qlo_l] != 0u);
      const bool qhi_p = (s_qflag[bb][qhi_l] != 0u);
      #pragma unroll
      for (int d = 0; d < 2; ++d) {
        const int c8 = h * 2 + d;
        *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(qlo_l, c8)]) + t) =
            qlo_p ? pack_bf16x2(dq_acc[bb][qs][d][0], dq_acc[bb][qs][d][1]) : 0u;
        *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(qhi_l, c8)]) + t) =
            qhi_p ? pack_bf16x2(dq_acc[bb][qs][d][2], dq_acc[bb][qs][d][3]) : 0u;
      }
    }
    __syncthreads();
    #pragma unroll
    for (int idx = tid; idx < kBQ * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const int q = q_base + r;
      if (q < L) {
        const int64_t b_row = static_cast<int64_t>(b) * L;
        *(reinterpret_cast<uint4*>(dqkvg_out + (b_row + q) * 256) + c8) =
            s_qflag[bb][r] ? sQ[swz_c<kC>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 17. W12-6 Cross-Arch TriAttn C=64 Fast Path & Vectorized Sanitize
//     - Exact BF16xBF16->FP32 accumulation & exact FP32 logit order.
//     - Zero TMA/griddepcontrol, zero 0xffffffff masks, <= 40 KiB SMEM,
//       0 B local spills across sm_80/86/89/90a/120a.
//     - Unaligned (L % 8 != 0) bias packed cleanly into swz_c<kCB> SMEM layout
//       so inner loops stay 100% vectorized uint32/ldmatrix across ALL L.
// ---------------------------------------------------------------------------
T64_DI float bf_lo_f_w12(uint32_t u) {
  return __uint_as_float(u << 16);
}

T64_DI float bf_hi_f_w12(uint32_t u) {
  return __uint_as_float(u & 0xffff0000u);
}

template <bool ALIGN8, int BQ, int BK, int CB, bool UNROLL_ALIGN8 = false>
T64_DI void load_bias_4h_swz_w12(
    uint4* sB, const bf* bias, int64_t T, int q_base, int k0, int L, int tid) {
  static_assert(BK == CB * 8, "BK must match CB*8");
  constexpr int kTotal = 4 * BQ * CB;
  if constexpr (ALIGN8) {
    if constexpr (UNROLL_ALIGN8) {
      #pragma unroll
      for (int idx = tid; idx < kTotal; idx += 256) {
        const int hh = idx / (BQ * CB);
        const int rem = idx - hh * (BQ * CB);
        const int r = rem / CB, c8 = rem - r * CB;
        const int q = q_base + r, k = k0 + c8 * 8;
        const bool ok = (q < L) && (k < L);
        const bf* bp = bias + static_cast<int64_t>(hh) * T +
                       (ok ? (static_cast<int64_t>(q) * L + k) : 0);
        cp_async_16b_z(smem_u32(&sB[hh * (BQ * CB) + swz_c<CB>(r, c8)]), bp, ok);
      }
    } else {
      #pragma unroll 1
      for (int idx = tid; idx < kTotal; idx += 256) {
        const int hh = idx / (BQ * CB);
        const int rem = idx - hh * (BQ * CB);
        const int r = rem / CB, c8 = rem - r * CB;
        const int q = q_base + r, k = k0 + c8 * 8;
        const bool ok = (q < L) && (k < L);
        const bf* bp = bias + static_cast<int64_t>(hh) * T +
                       (ok ? (static_cast<int64_t>(q) * L + k) : 0);
        cp_async_16b_z(smem_u32(&sB[hh * (BQ * CB) + swz_c<CB>(r, c8)]), bp, ok);
      }
    }
  } else {
    #pragma unroll
    for (int idx = tid; idx < kTotal; idx += 256) {
      const int hh = idx / (BQ * CB);
      const int rem = idx - hh * (BQ * CB);
      const int r = rem / CB, c8 = rem - r * CB;
      const int q = q_base + r, k = k0 + c8 * 8;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (q < L && k < L) {
        const bf* bp = bias + static_cast<int64_t>(hh) * T + static_cast<int64_t>(q) * L + k;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(bp);
        if (k + 7 < L) {
          if ((addr & 15u) == 0u) {
            v = __ldg(reinterpret_cast<const uint4*>(bp));
          } else if ((addr & 7u) == 0u) {
            const uint2 lo = __ldg(reinterpret_cast<const uint2*>(bp));
            const uint2 hi = __ldg(reinterpret_cast<const uint2*>(bp + 4));
            v = make_uint4(lo.x, lo.y, hi.x, hi.y);
          } else if ((addr & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(bp);
            v = make_uint4(__ldg(p32), __ldg(p32 + 1), __ldg(p32 + 2), __ldg(p32 + 3));
          } else {
            uint16_t tmp[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j] = __bfloat16_as_ushort(__ldg(bp + j));
            v = make_uint4(
                static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16),
                static_cast<uint32_t>(tmp[2]) | (static_cast<uint32_t>(tmp[3]) << 16),
                static_cast<uint32_t>(tmp[4]) | (static_cast<uint32_t>(tmp[5]) << 16),
                static_cast<uint32_t>(tmp[6]) | (static_cast<uint32_t>(tmp[7]) << 16));
          }
        } else {
          uint16_t tmp[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            tmp[j] = (k + j < L) ? __bfloat16_as_ushort(__ldg(bp + j)) : static_cast<uint16_t>(0u);
          }
          v = make_uint4(
              static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16),
              static_cast<uint32_t>(tmp[2]) | (static_cast<uint32_t>(tmp[3]) << 16),
              static_cast<uint32_t>(tmp[4]) | (static_cast<uint32_t>(tmp[5]) << 16),
              static_cast<uint32_t>(tmp[6]) | (static_cast<uint32_t>(tmp[7]) << 16));
        }
      }
      sB[hh * (BQ * CB) + swz_c<CB>(r, c8)] = v;
    }
  }
}

// W12-6 Forward: BQ=32, BK=32, 4h, 256 thr, 64 regs, 28 KiB SMEM (4 CTAs/SM).
// Grid: (cdiv(L, 32), L, N_tmpl).
template <bool ENDING, bool SAVE_LSE, bool ALIGN8>
__global__ void __launch_bounds__(256, 4) ta64_attn_fwd_bq32_v4_kernel(
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ bias_base,
    int64_t bias_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ o_base,
    int64_t o_t_stride_bf,
    float* __restrict__ lse_base,
    int64_t lse_t_stride_f32,
    int L) {
  constexpr int kBQ = 32, kBK = 32, kC = 8, kCB = 4;
  extern __shared__ uint4 smem[];
  uint4* sQ = smem;                         // 32 * 8 (4 KiB)
  uint4* sK = sQ + kBQ * kC;                // 2 * 32 * 8 (8 KiB)
  uint4* sV = sK + 2 * kBK * kC;            // 2 * 32 * 8 (8 KiB)
  uint4* sB = sV + 2 * kBK * kC;            // 4 * 32 * 4 (8 KiB) -> 28 KiB total
  __shared__ uint8_t s_kvalid[2][kBK];

  const int ti = blockIdx.z;
  const bf* qkvg = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  const bf* bias = bias_base + static_cast<int64_t>(ti) * bias_t_stride_bf;
  bf* o_out = o_base + static_cast<int64_t>(ti) * o_t_stride_bf;
  float* lse_out = (SAVE_LSE && lse_base) ? (lse_base + static_cast<int64_t>(ti) * lse_t_stride_f32) : nullptr;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int h = wid & 3;
  const int qt = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int q_base = blockIdx.x * kBQ;
  const int b = blockIdx.y;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t b_row = static_cast<int64_t>(b) * L;

  {
    const int r = tid >> 3, c8 = tid & 7;
    const int q = q_base + r;
    const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
    cp_async_16b_z(smem_u32(&sQ[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + (ok ? (b_row + q) : 0) * 256) + c8, ok);
  }
  {
    const int r = tid >> 3, c8 = tid & 7;
    const bool ok = (r < L) && phys_live_ij(ENDING ? r : b, ENDING ? b : r, L, seq_mask);
    const int64_t ro = ok ? ((b_row + r) * 256) : 0;
    cp_async_16b_z(smem_u32(&sK[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + ro + 64) + c8, ok);
    cp_async_16b_z(smem_u32(&sV[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + ro + 128) + c8, ok);
  }
  if (tid < kBK) {
    s_kvalid[0][tid] = (tid < L && logic_live_ij(ENDING ? tid : b, ENDING ? b : tid, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t qf[4];
  ldmatrix_x4(qf, smem_u32(&sQ[swz_c<kC>(qt * 16 + lm_r, h * 2 + lm_c8)]));

  float o_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.f, l_hi = 0.f;
  uint32_t any_v = 0u;
  uint4* sBh = sB + h * (kBQ * kCB);
  int cs = 0;

  for (int k0 = 0; k0 < L; k0 += kBK) {
    const int ns = cs ^ 1;
    const int nk0 = k0 + kBK;
    uint4* sKc = sK + cs * (kBK * kC);
    uint4* sVc = sV + cs * (kBK * kC);
    if (nk0 < L) {
      const int r = tid >> 3, c8 = tid & 7;
      const int k = nk0 + r;
      const bool ok = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
      const int64_t ro = ok ? ((b_row + k) * 256) : 0;
      cp_async_16b_z(smem_u32(&sK[ns * (kBK * kC) + swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + ro + 64) + c8, ok);
      cp_async_16b_z(smem_u32(&sV[ns * (kBK * kC) + swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + ro + 128) + c8, ok);
      if (tid < kBK) {
        const int kv = nk0 + tid;
        s_kvalid[ns][tid] = (kv < L && logic_live_ij(ENDING ? kv : b, ENDING ? b : kv, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
      }
    }
    load_bias_4h_swz_w12<ALIGN8, kBQ, kBK, kCB>(sB, bias, T, q_base, k0, L, tid);
    cp_async_commit();
    cp_async_wait<0>();
    // Unconditional CTA barrier; also reports whether all 32 keys in current tile are live & in-bounds.
    const bool all_ok = (__syncthreads_and((tid < kBK) ? (s_kvalid[cs][tid] != 0u) : true) != 0);
    if (tid < kBK) any_v |= s_kvalid[cs][tid];

    uint32_t bk0[4], bk1[4];
    ldmatrix_x4(bk0, smem_u32(&sKc[swz_c<kC>(bt_n, h * 2 + bt_k8)]));
    ldmatrix_x4(bk1, smem_u32(&sKc[swz_c<kC>(16 + bt_n, h * 2 + bt_k8)]));

    float s[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    mma_m16n8k16(s[0], qf, bk0[0], bk0[1]);
    mma_m16n8k16(s[1], qf, bk0[2], bk0[3]);
    mma_m16n8k16(s[2], qf, bk1[0], bk1[1]);
    mma_m16n8k16(s[3], qf, bk1[2], bk1[3]);

    const int ql = qt * 16 + g;
    float tm_lo = -INFINITY, tm_hi = -INFINITY;
    if (all_ok) {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t bl = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(ql, nt)]) + t);
        const uint32_t bh = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(ql + 8, nt)]) + t);
        s[nt][0] = fminf(fmaxf(__fadd_rn(__fmul_rn(s[nt][0], kAttnScale16), bf_lo_f_w12(bl)), -kLogitClip), kLogitClip);
        s[nt][1] = fminf(fmaxf(__fadd_rn(__fmul_rn(s[nt][1], kAttnScale16), bf_hi_f_w12(bl)), -kLogitClip), kLogitClip);
        s[nt][2] = fminf(fmaxf(__fadd_rn(__fmul_rn(s[nt][2], kAttnScale16), bf_lo_f_w12(bh)), -kLogitClip), kLogitClip);
        s[nt][3] = fminf(fmaxf(__fadd_rn(__fmul_rn(s[nt][3], kAttnScale16), bf_hi_f_w12(bh)), -kLogitClip), kLogitClip);
        tm_lo = fmaxf(tm_lo, fmaxf(s[nt][0], s[nt][1]));
        tm_hi = fmaxf(tm_hi, fmaxf(s[nt][2], s[nt][3]));
      }
      const uint32_t m4 = 0xfu << (lane & 28u);
      tm_lo = fmaxf(tm_lo, __shfl_xor_sync(m4, tm_lo, 1));
      tm_lo = fmaxf(tm_lo, __shfl_xor_sync(m4, tm_lo, 2));
      tm_hi = fmaxf(tm_hi, __shfl_xor_sync(m4, tm_hi, 1));
      tm_hi = fmaxf(tm_hi, __shfl_xor_sync(m4, tm_hi, 2));
      const float nml = fmaxf(m_lo, tm_lo), nmh = fmaxf(m_hi, tm_hi);
      const float al = (m_lo == -INFINITY) ? 0.f : exp2_approx((m_lo - nml) * kLog2E);
      const float ah = (m_hi == -INFINITY) ? 0.f : exp2_approx((m_hi - nmh) * kLog2E);
      o_acc[0][0] *= al; o_acc[0][1] *= al; o_acc[0][2] *= ah; o_acc[0][3] *= ah;
      o_acc[1][0] *= al; o_acc[1][1] *= al; o_acc[1][2] *= ah; o_acc[1][3] *= ah;
      l_lo = __fmul_rn(l_lo, al); l_hi = __fmul_rn(l_hi, ah);
      float pl = 0.f, ph = 0.f;
      uint32_t pf[2][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = exp2_approx((s[nt][0] - nml) * kLog2E);
        const float p1 = exp2_approx((s[nt][1] - nml) * kLog2E);
        const float p2 = exp2_approx((s[nt][2] - nmh) * kLog2E);
        const float p3 = exp2_approx((s[nt][3] - nmh) * kLog2E);
        pl += p0 + p1; ph += p2 + p3;
        const int kt = nt >> 1;
        if ((nt & 1) == 0) { pf[kt][0] = pack_bf16x2(p0, p1); pf[kt][1] = pack_bf16x2(p2, p3); }
        else               { pf[kt][2] = pack_bf16x2(p0, p1); pf[kt][3] = pack_bf16x2(p2, p3); }
      }
      l_lo = __fadd_rn(l_lo, shfl_sum4(pl)); l_hi = __fadd_rn(l_hi, shfl_sum4(ph));
      m_lo = nml; m_hi = nmh;
      uint32_t bv0[4], bv1[4];
      ldmatrix_x4_trans(bv0, smem_u32(&sVc[swz_c<kC>(lm_r, h * 2 + lm_c8)]));
      ldmatrix_x4_trans(bv1, smem_u32(&sVc[swz_c<kC>(16 + lm_r, h * 2 + lm_c8)]));
      mma_m16n8k16(o_acc[0], pf[0], bv0[0], bv0[1]);
      mma_m16n8k16(o_acc[1], pf[0], bv0[2], bv0[3]);
      mma_m16n8k16(o_acc[0], pf[1], bv1[0], bv1[1]);
      mma_m16n8k16(o_acc[1], pf[1], bv1[2], bv1[3]);
    } else {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int cb = nt * 8 + 2 * t;
        const int ka = k0 + cb, kb = ka + 1;
        const float mb0 = s_kvalid[cs][cb] ? 0.f : kMaskBias;
        const float mb1 = s_kvalid[cs][cb + 1] ? 0.f : kMaskBias;
        const uint32_t bl = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(ql, nt)]) + t);
        const uint32_t bh = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(ql + 8, nt)]) + t);
        s[nt][0] = (ka < L) ? fminf(fmaxf(s[nt][0] * kAttnScale16 + bf_lo_f_w12(bl) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        s[nt][1] = (kb < L) ? fminf(fmaxf(s[nt][1] * kAttnScale16 + bf_hi_f_w12(bl) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        s[nt][2] = (ka < L) ? fminf(fmaxf(s[nt][2] * kAttnScale16 + bf_lo_f_w12(bh) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        s[nt][3] = (kb < L) ? fminf(fmaxf(s[nt][3] * kAttnScale16 + bf_hi_f_w12(bh) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        tm_lo = fmaxf(tm_lo, fmaxf(s[nt][0], s[nt][1]));
        tm_hi = fmaxf(tm_hi, fmaxf(s[nt][2], s[nt][3]));
      }
      const uint32_t m4 = 0xfu << (lane & 28u);
      tm_lo = fmaxf(tm_lo, __shfl_xor_sync(m4, tm_lo, 1));
      tm_lo = fmaxf(tm_lo, __shfl_xor_sync(m4, tm_lo, 2));
      tm_hi = fmaxf(tm_hi, __shfl_xor_sync(m4, tm_hi, 1));
      tm_hi = fmaxf(tm_hi, __shfl_xor_sync(m4, tm_hi, 2));
      const float nml = fmaxf(m_lo, tm_lo), nmh = fmaxf(m_hi, tm_hi);
      const float al = (m_lo == -INFINITY) ? 0.f : exp2_approx((m_lo - nml) * kLog2E);
      const float ah = (m_hi == -INFINITY) ? 0.f : exp2_approx((m_hi - nmh) * kLog2E);
      o_acc[0][0] *= al; o_acc[0][1] *= al; o_acc[0][2] *= ah; o_acc[0][3] *= ah;
      o_acc[1][0] *= al; o_acc[1][1] *= al; o_acc[1][2] *= ah; o_acc[1][3] *= ah;
      l_lo = __fmul_rn(l_lo, al); l_hi = __fmul_rn(l_hi, ah);
      float pl = 0.f, ph = 0.f;
      uint32_t pf[2][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = (s[nt][0] == -INFINITY) ? 0.f : exp2_approx((s[nt][0] - nml) * kLog2E);
        const float p1 = (s[nt][1] == -INFINITY) ? 0.f : exp2_approx((s[nt][1] - nml) * kLog2E);
        const float p2 = (s[nt][2] == -INFINITY) ? 0.f : exp2_approx((s[nt][2] - nmh) * kLog2E);
        const float p3 = (s[nt][3] == -INFINITY) ? 0.f : exp2_approx((s[nt][3] - nmh) * kLog2E);
        pl += p0 + p1; ph += p2 + p3;
        const int kt = nt >> 1;
        if ((nt & 1) == 0) { pf[kt][0] = pack_bf16x2(p0, p1); pf[kt][1] = pack_bf16x2(p2, p3); }
        else               { pf[kt][2] = pack_bf16x2(p0, p1); pf[kt][3] = pack_bf16x2(p2, p3); }
      }
      l_lo = __fadd_rn(l_lo, shfl_sum4(pl)); l_hi = __fadd_rn(l_hi, shfl_sum4(ph));
      m_lo = nml; m_hi = nmh;
      uint32_t bv0[4], bv1[4];
      ldmatrix_x4_trans(bv0, smem_u32(&sVc[swz_c<kC>(lm_r, h * 2 + lm_c8)]));
      ldmatrix_x4_trans(bv1, smem_u32(&sVc[swz_c<kC>(16 + lm_r, h * 2 + lm_c8)]));
      mma_m16n8k16(o_acc[0], pf[0], bv0[0], bv0[1]);
      mma_m16n8k16(o_acc[1], pf[0], bv0[2], bv0[3]);
      mma_m16n8k16(o_acc[0], pf[1], bv1[0], bv1[1]);
      mma_m16n8k16(o_acc[1], pf[1], bv1[2], bv1[3]);
    }
    cs = ns;
    __syncthreads();
  }

  const bool avr = (__syncthreads_or(any_v != 0u) != 0);
  const int ql = qt * 16 + g;
  const int qlo = q_base + ql, qhi = qlo + 8;
  const bool okl = (qlo < L) && phys_live_ij(ENDING ? qlo : b, ENDING ? b : qlo, L, seq_mask);
  const bool okh = (qhi < L) && phys_live_ij(ENDING ? qhi : b, ENDING ? b : qhi, L, seq_mask);
  const float ilo = (l_lo > 0.f) ? (1.f / l_lo) : 0.f;
  const float ihi = (l_hi > 0.f) ? (1.f / l_hi) : 0.f;
  #pragma unroll
  for (int d = 0; d < 2; ++d) {
    const int c8 = h * 2 + d;
    *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(ql, c8)]) + t) =
        okl ? pack_bf16x2(o_acc[d][0] * ilo, o_acc[d][1] * ilo) : 0u;
    *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(ql + 8, c8)]) + t) =
        okh ? pack_bf16x2(o_acc[d][2] * ihi, o_acc[d][3] * ihi) : 0u;
  }
  if constexpr (SAVE_LSE) {
    if (t == 0) {
      if (qlo < L) lse_out[static_cast<int64_t>(h) * T + b_row + qlo] =
          okl ? ((!avr && m_lo <= -kLogitClip) ? kAllMaskedLse : ((l_lo > 0.f) ? (m_lo + logf(l_lo)) : 0.f)) : 0.f;
      if (qhi < L) lse_out[static_cast<int64_t>(h) * T + b_row + qhi] =
          okh ? ((!avr && m_hi <= -kLogitClip) ? kAllMaskedLse : ((l_hi > 0.f) ? (m_hi + logf(l_hi)) : 0.f)) : 0.f;
    }
  }
  __syncthreads();
  {
    const int r = tid >> 3, c8 = tid & 7;
    const int q = q_base + r;
    if (q < L) {
      const bool ok = phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
      *(reinterpret_cast<uint4*>(o_out + (b_row + q) * 64) + c8) = ok ? sQ[swz_c<kC>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

// W12-6 Backward dQ + dBias: BQ=32, BK=32, 4h, NB=4, rotated k0, swz_c<kCB> bias for ALL L,
// alignment-checked red_add_f32x2 on dbias_f32 (0 dq_f32 scratch, 40 KiB SMEM, 0 spills).
template <bool ENDING, bool ALIGN8, int NB>
__global__ void __launch_bounds__(256, 2) ta64_attn_bwd_dq_4h_v4_kernel(
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ do_base,
    int64_t do_t_stride_bf,
    const bf* __restrict__ bias_base,
    int64_t bias_t_stride_bf,
    const float* __restrict__ lse_base,
    int64_t lse_t_stride_f32,
    const float* __restrict__ delta_base,
    int64_t delta_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg_base,
    int64_t dqkvg_t_stride_bf,
    float* __restrict__ dbias_base,
    int64_t dbias_t_stride_f32,
    int L) {
  constexpr int kBQ = 32, kBK = 32, kC = 8, kCB = 4;
  extern __shared__ uint4 smem[];
  uint4* sQ = smem;                         // 2 * 32 * 8 (8 KiB)
  uint4* sDO = sQ + 2 * kBQ * kC;           // 2 * 32 * 8 (8 KiB)
  uint4* sK = sDO + 2 * kBQ * kC;           // 2 * 32 * 8 (8 KiB)
  uint4* sV = sK + 2 * kBK * kC;            // 2 * 32 * 8 (8 KiB)
  uint4* sB = sV + 2 * kBK * kC;            // 4 * 32 * 4 (8 KiB) -> 40 KiB total

  __shared__ uint8_t s_qflag[NB][kBQ];
  __shared__ float s_lse_b[NB][4][kBQ];
  __shared__ float s_del_b[NB][4][kBQ];
  __shared__ uint8_t s_kvalid[2][kBK];

  const int ti = blockIdx.z;
  const bf* qkvg = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  const bf* do_in = do_base + static_cast<int64_t>(ti) * do_t_stride_bf;
  const bf* bias = bias_base + static_cast<int64_t>(ti) * bias_t_stride_bf;
  const float* lse_in = lse_base + static_cast<int64_t>(ti) * lse_t_stride_f32;
  const float* delta_in = delta_base + static_cast<int64_t>(ti) * delta_t_stride_f32;
  bf* dqkvg_out = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;
  float* dbias_f32 = dbias_base + static_cast<int64_t>(ti) * dbias_t_stride_f32;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int h = wid & 3;
  const int qt = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int q_base = blockIdx.x * kBQ;
  const int b0 = blockIdx.y * NB;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int qlo_l = qt * 16 + g, qhi_l = qlo_l + 8;
  const int qlo = q_base + qlo_l, qhi = q_base + qhi_l;
  const int nk = (L + kBK - 1) / kBK;

  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    const int b = b0 + bb;
    if (b < L) {
      const int64_t b_row = static_cast<int64_t>(b) * L;
      if (tid < kBQ) {
        const int q = q_base + tid;
        s_qflag[bb][tid] = (q < L && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask)) ? 1u : 0u;
      }
      if (tid < 4 * kBQ) {
        const int hh = tid >> 5;
        const int qr = tid & 31;
        const int q = q_base + qr;
        const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
        s_lse_b[bb][hh][qr] = ok ? __ldg(lse_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
        s_del_b[bb][hh][qr] = ok ? __ldg(delta_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
      }
    } else if (tid < kBQ) {
      s_qflag[bb][tid] = 0u;
    }
  }
  __syncthreads();

  float dq_acc[NB][2][4];
  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    dq_acc[bb][0][0] = dq_acc[bb][0][1] = dq_acc[bb][0][2] = dq_acc[bb][0][3] = 0.f;
    dq_acc[bb][1][0] = dq_acc[bb][1][1] = dq_acc[bb][1][2] = dq_acc[bb][1][3] = 0.f;
  }

  uint4* sBh = sB + h * (kBQ * kCB);
  for (int ks = 0; ks < nk; ++ks) {
    const int ki = ks;
    const int k0 = ki * kBK;
    load_bias_4h_swz_w12<ALIGN8, kBQ, kBK, kCB, true>(sB, bias, T, q_base, k0, L, tid);
    cp_async_commit();

    float db_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) db_acc[nt][0] = db_acc[nt][1] = db_acc[nt][2] = db_acc[nt][3] = 0.f;

    auto issue_bb = [&](int stage, int bbi, int b_val) {
      const int64_t br = static_cast<int64_t>(b_val) * L;
      if (tid < kBK) {
        const int k = k0 + tid;
        s_kvalid[stage][tid] = (k < L && logic_live_ij(ENDING ? k : b_val, ENDING ? b_val : k, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
      }
      uint4* sQs = sQ + stage * (kBQ * kC);
      uint4* sDOs = sDO + stage * (kBQ * kC);
      uint4* sKs = sK + stage * (kBK * kC);
      uint4* sVs = sV + stage * (kBK * kC);
      const int r = tid >> 3, c8 = tid & 7;
      const int q = q_base + r;
      const bool qok = (q < L) && (s_qflag[bbi][r] != 0u);
      const int64_t qro = qok ? ((br + q) * 256) : 0;
      cp_async_16b_z(smem_u32(&sQs[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + qro) + c8, qok);
      cp_async_16b_z(smem_u32(&sDOs[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(do_in + (qok ? ((br + q) * 64) : 0)) + c8, qok);
      const int k = k0 + r;
      const bool kok = (k < L) && phys_live_ij(ENDING ? k : b_val, ENDING ? b_val : k, L, seq_mask);
      const int64_t kro = kok ? ((br + k) * 256) : 0;
      cp_async_16b_z(smem_u32(&sKs[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + kro + 64) + c8, kok);
      cp_async_16b_z(smem_u32(&sVs[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + kro + 128) + c8, kok);
    };

    if (b0 < L) issue_bb(0, 0, b0);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    int cs = 0;
    #pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
      const int b = b0 + bb;
      if (b >= L) break;
      const int ns = cs ^ 1;
      const int next_b = b0 + bb + 1;
      const bool has_next = (bb + 1 < NB) && (next_b < L);
      if (has_next) {
        issue_bb(ns, bb + 1, next_b);
        cp_async_commit();
      }
      uint4* sQc = sQ + cs * (kBQ * kC);
      uint4* sDOc = sDO + cs * (kBQ * kC);
      uint4* sKc = sK + cs * (kBK * kC);
      uint4* sVc = sV + cs * (kBK * kC);

      uint32_t qf[4], dof[4];
      ldmatrix_x4(qf, smem_u32(&sQc[swz_c<kC>(qt * 16 + lm_r, h * 2 + lm_c8)]));
      ldmatrix_x4(dof, smem_u32(&sDOc[swz_c<kC>(qt * 16 + lm_r, h * 2 + lm_c8)]));

      const bool qlo_p = (s_qflag[bb][qlo_l] != 0u);
      const bool qhi_p = (s_qflag[bb][qhi_l] != 0u);
      const float lse_lo = qlo_p ? s_lse_b[bb][h][qlo_l] : 0.f;
      const float lse_hi = qhi_p ? s_lse_b[bb][h][qhi_l] : 0.f;
      const bool allm_lo = qlo_p && (lse_lo < kAllMaskedLseThresh);
      const bool allm_hi = qhi_p && (lse_hi < kAllMaskedLseThresh);
      const float del_lo = qlo_p ? s_del_b[bb][h][qlo_l] : 0.f;
      const float del_hi = qhi_p ? s_del_b[bb][h][qhi_l] : 0.f;

      #pragma unroll 1
      for (int kt = 0; kt < 2; ++kt) {
        float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        float dp[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        uint32_t bk[4], bv[4];
        ldmatrix_x4(bk, smem_u32(&sKc[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
        ldmatrix_x4(bv, smem_u32(&sVc[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
        mma_m16n8k16(s[0], qf, bk[0], bk[1]);
        mma_m16n8k16(s[1], qf, bk[2], bk[3]);
        mma_m16n8k16(dp[0], dof, bv[0], bv[1]);
        mma_m16n8k16(dp[1], dof, bv[2], bv[3]);

        uint32_t dsf[4];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int nt = kt * 2 + sub;
          const int c0 = nt * 8 + 2 * t;
          const int ka = k0 + c0, kb = ka + 1;
          const float mb0 = s_kvalid[cs][c0] ? 0.f : kMaskBias;
          const float mb1 = s_kvalid[cs][c0 + 1] ? 0.f : kMaskBias;
          const uint32_t bl = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(qlo_l, nt)]) + t);
          const uint32_t bh = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(qhi_l, nt)]) + t);
          const float r0 = __fadd_rn(__fmul_rn(s[sub][0], kAttnScale16), bf_lo_f_w12(bl)) + mb0;
          const float r1 = __fadd_rn(__fmul_rn(s[sub][1], kAttnScale16), bf_hi_f_w12(bl)) + mb1;
          const float r2 = __fadd_rn(__fmul_rn(s[sub][2], kAttnScale16), bf_lo_f_w12(bh)) + mb0;
          const float r3 = __fadd_rn(__fmul_rn(s[sub][3], kAttnScale16), bf_hi_f_w12(bh)) + mb1;
          const bool ok0 = qlo_p && !allm_lo && (ka < L) && (r0 >= -kLogitClip) && (r0 <= kLogitClip);
          const bool ok1 = qlo_p && !allm_lo && (kb < L) && (r1 >= -kLogitClip) && (r1 <= kLogitClip);
          const bool ok2 = qhi_p && !allm_hi && (ka < L) && (r2 >= -kLogitClip) && (r2 <= kLogitClip);
          const bool ok3 = qhi_p && !allm_hi && (kb < L) && (r3 >= -kLogitClip) && (r3 <= kLogitClip);
          const float ds0 = ok0 ? (exp2_approx((r0 - lse_lo) * kLog2E) * (dp[sub][0] - del_lo)) : 0.f;
          const float ds1 = ok1 ? (exp2_approx((r1 - lse_lo) * kLog2E) * (dp[sub][1] - del_lo)) : 0.f;
          const float ds2 = ok2 ? (exp2_approx((r2 - lse_hi) * kLog2E) * (dp[sub][2] - del_hi)) : 0.f;
          const float ds3 = ok3 ? (exp2_approx((r3 - lse_hi) * kLog2E) * (dp[sub][3] - del_hi)) : 0.f;
          if (kt == 0) {
            if (sub == 0) { db_acc[0][0] += ds0; db_acc[0][1] += ds1; db_acc[0][2] += ds2; db_acc[0][3] += ds3; }
            else          { db_acc[1][0] += ds0; db_acc[1][1] += ds1; db_acc[1][2] += ds2; db_acc[1][3] += ds3; }
          } else {
            if (sub == 0) { db_acc[2][0] += ds0; db_acc[2][1] += ds1; db_acc[2][2] += ds2; db_acc[2][3] += ds3; }
            else          { db_acc[3][0] += ds0; db_acc[3][1] += ds1; db_acc[3][2] += ds2; db_acc[3][3] += ds3; }
          }
          dsf[sub * 2 + 0] = pack_bf16x2(ds0 * kAttnScale16, ds1 * kAttnScale16);
          dsf[sub * 2 + 1] = pack_bf16x2(ds2 * kAttnScale16, ds3 * kAttnScale16);
        }
        uint32_t bp[4];
        ldmatrix_x4_trans(bp, smem_u32(&sKc[swz_c<kC>(kt * 16 + lm_r, h * 2 + lm_c8)]));
        mma_m16n8k16(dq_acc[bb][0], dsf, bp[0], bp[1]);
        mma_m16n8k16(dq_acc[bb][1], dsf, bp[2], bp[3]);
      }
      if (has_next) {
        cp_async_wait<0>();
        cs = ns;
      }
      __syncthreads();
    }

    float* db_base = dbias_f32 + static_cast<int64_t>(h) * T;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = nt * 8 + 2 * t;
      const int ka = k0 + c0, kb = ka + 1;
      if (ka >= L) continue;
      if (qlo < L) {
        float* dp = db_base + static_cast<int64_t>(qlo) * L + ka;
        if constexpr (ALIGN8) {
          if (ka < L && (db_acc[nt][0] != 0.f || db_acc[nt][1] != 0.f)) {
            red_add_f32x2(dp, db_acc[nt][0], db_acc[nt][1]);
          }
        } else if (kb < L && ((reinterpret_cast<uintptr_t>(dp) & 7u) == 0u)) {
          if (db_acc[nt][0] != 0.f || db_acc[nt][1] != 0.f) {
            red_add_f32x2(dp, db_acc[nt][0], db_acc[nt][1]);
          }
        } else {
          if (ka < L && db_acc[nt][0] != 0.f) red_add_f32(dp, db_acc[nt][0]);
          if (kb < L && db_acc[nt][1] != 0.f) red_add_f32(dp + 1, db_acc[nt][1]);
        }
      }
      if (qhi < L) {
        float* dp = db_base + static_cast<int64_t>(qhi) * L + ka;
        if constexpr (ALIGN8) {
          if (ka < L && (db_acc[nt][2] != 0.f || db_acc[nt][3] != 0.f)) {
            red_add_f32x2(dp, db_acc[nt][2], db_acc[nt][3]);
          }
        } else if (kb < L && ((reinterpret_cast<uintptr_t>(dp) & 7u) == 0u)) {
          if (db_acc[nt][2] != 0.f || db_acc[nt][3] != 0.f) {
            red_add_f32x2(dp, db_acc[nt][2], db_acc[nt][3]);
          }
        } else {
          if (ka < L && db_acc[nt][2] != 0.f) red_add_f32(dp, db_acc[nt][2]);
          if (kb < L && db_acc[nt][3] != 0.f) red_add_f32(dp + 1, db_acc[nt][3]);
        }
      }
    }
  }

  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    const int b = b0 + bb;
    if (b >= L) break;
    const bool qlo_p = (s_qflag[bb][qlo_l] != 0u);
    const bool qhi_p = (s_qflag[bb][qhi_l] != 0u);
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int c8 = h * 2 + d;
      *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(qlo_l, c8)]) + t) =
          qlo_p ? pack_bf16x2(dq_acc[bb][d][0], dq_acc[bb][d][1]) : 0u;
      *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(qhi_l, c8)]) + t) =
          qhi_p ? pack_bf16x2(dq_acc[bb][d][2], dq_acc[bb][d][3]) : 0u;
    }
    __syncthreads();
    const int r = tid >> 3, c8 = tid & 7;
    const int q = q_base + r;
    if (q < L) {
      const int64_t b_row = static_cast<int64_t>(b) * L;
      *(reinterpret_cast<uint4*>(dqkvg_out + (b_row + q) * 256) + c8) =
          s_qflag[bb][r] ? sQ[swz_c<kC>(r, c8)] : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
  }
}

// W12-6 Backward dKV: BK=32, BQ=32, 4h, 256 thr, 80 regs, 16 KiB SMEM (3 CTAs/SM on Hopper & Blackwell!).
// Zero atomics, K/V pinned in regs, __syncthreads_and interior fast path, swz_c<kCB> bias for ALL L.
template <bool ENDING, bool ALIGN8>
__global__ void __launch_bounds__(256, 3) ta64_attn_bwd_dkv_4h_v4_kernel(
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ do_base,
    int64_t do_t_stride_bf,
    const bf* __restrict__ bias_base,
    int64_t bias_t_stride_bf,
    const float* __restrict__ lse_base,
    int64_t lse_t_stride_f32,
    const float* __restrict__ delta_base,
    int64_t delta_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ dqkvg_base,
    int64_t dqkvg_t_stride_bf,
    int L) {
  constexpr int kBK = 32, kBQ = 32, kC = 8, kCB = 4;
  extern __shared__ uint4 smem[];
  uint4* sQ = smem;                         // 32 * 8 (4 KiB)
  uint4* sDO = sQ + kBQ * kC;               // 32 * 8 (4 KiB)
  uint4* sB = sDO + kBQ * kC;               // 4 * 32 * 4 (8 KiB) -> 16 KiB total

  __shared__ float s_lse[4][kBQ];
  __shared__ float s_del[4][kBQ];
  __shared__ uint8_t s_qp[kBQ];
  __shared__ uint8_t s_kp[kBK];
  __shared__ uint8_t s_kl[kBK];

  const int ti = blockIdx.z;
  const bf* qkvg = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  const bf* do_in = do_base + static_cast<int64_t>(ti) * do_t_stride_bf;
  const bf* bias = bias_base + static_cast<int64_t>(ti) * bias_t_stride_bf;
  const float* lse_in = lse_base + static_cast<int64_t>(ti) * lse_t_stride_f32;
  const float* delta_in = delta_base + static_cast<int64_t>(ti) * delta_t_stride_f32;
  bf* dqkvg_out = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int h = wid & 3;
  const int kt_w = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int k_base = blockIdx.x * kBK;
  const int b = blockIdx.y;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t b_row = static_cast<int64_t>(b) * L;
  const int klo_l = kt_w * 16 + g, khi_l = klo_l + 8;

  if (tid < kBK) {
    const int k = k_base + tid;
    const bool kp = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
    s_kp[tid] = kp ? 1u : 0u;
    s_kl[tid] = (kp && logic_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
  }
  const bool k_all = (__syncthreads_and((tid < kBK) ? (s_kl[tid] != 0u) : true) != 0);

  {
    const int r = tid >> 3, c8 = tid & 7;
    const int k = k_base + r;
    const bool kok = (s_kp[r] != 0u);
    const int64_t kro = kok ? ((b_row + k) * 256) : 0;
    cp_async_16b_z(smem_u32(&sQ[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + kro + 64) + c8, kok);
    cp_async_16b_z(smem_u32(&sDO[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + kro + 128) + c8, kok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t kf[4], vf[4];
  ldmatrix_x4(kf, smem_u32(&sQ[swz_c<kC>(kt_w * 16 + lm_r, h * 2 + lm_c8)]));
  ldmatrix_x4(vf, smem_u32(&sDO[swz_c<kC>(kt_w * 16 + lm_r, h * 2 + lm_c8)]));
  __syncthreads();

  float dk_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float dv_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const bool klo_p = (s_kp[klo_l] != 0u);
  const bool khi_p = (s_kp[khi_l] != 0u);
  const float mb_lo = s_kl[klo_l] ? 0.f : kMaskBias;
  const float mb_hi = s_kl[khi_l] ? 0.f : kMaskBias;
  uint4* sBh = sB + h * (kBQ * kCB);

  for (int q0 = 0; q0 < L; q0 += kBQ) {
    if (tid < kBQ) {
      const int q = q0 + tid;
      s_qp[tid] = (q < L && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask)) ? 1u : 0u;
    }
    if (tid < 4 * kBQ) {
      const int hh = tid >> 5;
      const int qr = tid & 31;
      const int q = q0 + qr;
      const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
      s_lse[hh][qr] = ok ? __ldg(lse_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
      s_del[hh][qr] = ok ? __ldg(delta_in + static_cast<int64_t>(hh) * T + b_row + q) : 0.f;
    }
    {
      const int r = tid >> 3, c8 = tid & 7;
      const int q = q0 + r;
      const bool qok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
      const int64_t qro = qok ? ((b_row + q) * 256) : 0;
      cp_async_16b_z(smem_u32(&sQ[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + qro) + c8, qok);
      cp_async_16b_z(smem_u32(&sDO[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(do_in + (qok ? ((b_row + q) * 64) : 0)) + c8, qok);
    }
    load_bias_4h_swz_w12<ALIGN8, kBQ, kBK, kCB>(sB, bias, T, q0, k_base, L, tid);
    cp_async_commit();
    cp_async_wait<0>();
    const bool fast = (__syncthreads_and((tid < kBQ) ? (s_qp[tid] != 0u) : true) != 0) && k_all;

    #pragma unroll 1
    for (int kt = 0; kt < 2; ++kt) {
      float st[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      float dpt[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      {
        uint32_t bq[4], bdo[4];
        ldmatrix_x4(bq, smem_u32(&sQ[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
        ldmatrix_x4(bdo, smem_u32(&sDO[swz_c<kC>(kt * 16 + bt_n, h * 2 + bt_k8)]));
        mma_m16n8k16(st[0], kf, bq[0], bq[1]);
        mma_m16n8k16(st[1], kf, bq[2], bq[3]);
        mma_m16n8k16(dpt[0], vf, bdo[0], bdo[1]);
        mma_m16n8k16(dpt[1], vf, bdo[2], bdo[3]);
      }
      uint32_t b_tr[4];
      ldmatrix_x4_trans(b_tr, smem_u32(&sBh[swz_c<kCB>(kt * 16 + lm_r, kt_w * 2 + lm_c8)]));
      uint32_t ptf[4], dstf[4];
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int qr0 = kt * 16 + sub * 8 + 2 * t;
        const int qr1 = qr0 + 1;
        const bool ok_q0 = fast || (s_qp[qr0] != 0u);
        const bool ok_q1 = fast || (s_qp[qr1] != 0u);
        const float lse0 = s_lse[h][qr0], lse1 = s_lse[h][qr1];
        const float del0 = s_del[h][qr0], del1 = s_del[h][qr1];
        const bool allm_q0 = ok_q0 && (lse0 < kAllMaskedLseThresh);
        const bool allm_q1 = ok_q1 && (lse1 < kAllMaskedLseThresh);
        const float r0 = __fadd_rn(__fmul_rn(st[sub][0], kAttnScale16), bf_lo_f_w12(b_tr[sub])) + (fast ? 0.f : mb_lo);
        const float r1 = __fadd_rn(__fmul_rn(st[sub][1], kAttnScale16), bf_hi_f_w12(b_tr[sub])) + (fast ? 0.f : mb_lo);
        const float r2 = __fadd_rn(__fmul_rn(st[sub][2], kAttnScale16), bf_lo_f_w12(b_tr[sub + 2])) + (fast ? 0.f : mb_hi);
        const float r3 = __fadd_rn(__fmul_rn(st[sub][3], kAttnScale16), bf_hi_f_w12(b_tr[sub + 2])) + (fast ? 0.f : mb_hi);
        const bool v0 = (fast || klo_p) && ok_q0 && !allm_q0 && (r0 >= -kLogitClip) && (r0 <= kLogitClip);
        const bool v1 = (fast || klo_p) && ok_q1 && !allm_q1 && (r1 >= -kLogitClip) && (r1 <= kLogitClip);
        const bool v2 = (fast || khi_p) && ok_q0 && !allm_q0 && (r2 >= -kLogitClip) && (r2 <= kLogitClip);
        const bool v3 = (fast || khi_p) && ok_q1 && !allm_q1 && (r3 >= -kLogitClip) && (r3 <= kLogitClip);
        const float inv_L = (allm_q0 || allm_q1) ? (1.f / static_cast<float>(L)) : 0.f;
        const float p0 = ((fast || klo_p) && ok_q0) ? (allm_q0 ? inv_L : exp2_approx((fminf(fmaxf(r0, -kLogitClip), kLogitClip) - lse0) * kLog2E)) : 0.f;
        const float p1 = ((fast || klo_p) && ok_q1) ? (allm_q1 ? inv_L : exp2_approx((fminf(fmaxf(r1, -kLogitClip), kLogitClip) - lse1) * kLog2E)) : 0.f;
        const float p2 = ((fast || khi_p) && ok_q0) ? (allm_q0 ? inv_L : exp2_approx((fminf(fmaxf(r2, -kLogitClip), kLogitClip) - lse0) * kLog2E)) : 0.f;
        const float p3 = ((fast || khi_p) && ok_q1) ? (allm_q1 ? inv_L : exp2_approx((fminf(fmaxf(r3, -kLogitClip), kLogitClip) - lse1) * kLog2E)) : 0.f;
        ptf[sub * 2 + 0] = pack_bf16x2(p0, p1);
        ptf[sub * 2 + 1] = pack_bf16x2(p2, p3);
        dstf[sub * 2 + 0] = pack_bf16x2(v0 ? p0 * (dpt[sub][0] - del0) * kAttnScale16 : 0.f,
                                        v1 ? p1 * (dpt[sub][1] - del1) * kAttnScale16 : 0.f);
        dstf[sub * 2 + 1] = pack_bf16x2(v2 ? p2 * (dpt[sub][2] - del0) * kAttnScale16 : 0.f,
                                        v3 ? p3 * (dpt[sub][3] - del1) * kAttnScale16 : 0.f);
      }
      uint32_t bdo[4], bq[4];
      ldmatrix_x4_trans(bdo, smem_u32(&sDO[swz_c<kC>(kt * 16 + lm_r, h * 2 + lm_c8)]));
      ldmatrix_x4_trans(bq, smem_u32(&sQ[swz_c<kC>(kt * 16 + lm_r, h * 2 + lm_c8)]));
      mma_m16n8k16(dv_acc[0], ptf, bdo[0], bdo[1]);
      mma_m16n8k16(dv_acc[1], ptf, bdo[2], bdo[3]);
      mma_m16n8k16(dk_acc[0], dstf, bq[0], bq[1]);
      mma_m16n8k16(dk_acc[1], dstf, bq[2], bq[3]);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int d = 0; d < 2; ++d) {
    const int c8 = h * 2 + d;
    *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(klo_l, c8)]) + t) =
        klo_p ? pack_bf16x2(dk_acc[d][0], dk_acc[d][1]) : 0u;
    *(reinterpret_cast<uint32_t*>(&sQ[swz_c<kC>(khi_l, c8)]) + t) =
        khi_p ? pack_bf16x2(dk_acc[d][2], dk_acc[d][3]) : 0u;
    *(reinterpret_cast<uint32_t*>(&sDO[swz_c<kC>(klo_l, c8)]) + t) =
        klo_p ? pack_bf16x2(dv_acc[d][0], dv_acc[d][1]) : 0u;
    *(reinterpret_cast<uint32_t*>(&sDO[swz_c<kC>(khi_l, c8)]) + t) =
        khi_p ? pack_bf16x2(dv_acc[d][2], dv_acc[d][3]) : 0u;
  }
  __syncthreads();
  {
    const int r = tid >> 3, c8 = tid & 7;
    const int k = k_base + r;
    if (k < L) {
      const bool ok = (s_kp[r] != 0u);
      const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
      *(reinterpret_cast<uint4*>(dqkvg_out + (b_row + k) * 256 + 64) + c8) = ok ? sQ[swz_c<kC>(r, c8)] : z0;
      *(reinterpret_cast<uint4*>(dqkvg_out + (b_row + k) * 256 + 128) + c8) = ok ? sDO[swz_c<kC>(r, c8)] : z0;
    }
  }
}

// Vectorized uint4 plane sanitize when T % 8 == 0 and all bases/strides are 16B-aligned.
__global__ void __launch_bounds__(256) tm64_sanitize_planes_batch_v4_kernel(
    const bf* __restrict__ src_base,
    int64_t src_b_stride_bf,
    int64_t src_t_stride_bf,
    bf* __restrict__ dst_base,
    int64_t dst_b_stride_bf,
    int64_t dst_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    int64_t T,
    int L) {
  const int ti = blockIdx.z;
  const int half = blockIdx.y >> 3;
  const int c_start = (blockIdx.y & 7) * 8;
  const bf* src = src_base + static_cast<int64_t>(ti) * src_t_stride_bf
                           + static_cast<int64_t>(half) * src_b_stride_bf;
  bf* dst = dst_base + static_cast<int64_t>(ti) * dst_t_stride_bf
                     + static_cast<int64_t>(half) * dst_b_stride_bf;
  const int64_t r0 = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 8;
  if (r0 >= T) return;
  uint32_t m_lo0 = logic_live_row(r0 + 0, T, L, seq_mask, pair_mask_2d) ? 0x0000ffffu : 0u;
  uint32_t m_hi0 = logic_live_row(r0 + 1, T, L, seq_mask, pair_mask_2d) ? 0xffff0000u : 0u;
  uint32_t m_lo1 = logic_live_row(r0 + 2, T, L, seq_mask, pair_mask_2d) ? 0x0000ffffu : 0u;
  uint32_t m_hi1 = logic_live_row(r0 + 3, T, L, seq_mask, pair_mask_2d) ? 0xffff0000u : 0u;
  uint32_t m_lo2 = logic_live_row(r0 + 4, T, L, seq_mask, pair_mask_2d) ? 0x0000ffffu : 0u;
  uint32_t m_hi2 = logic_live_row(r0 + 5, T, L, seq_mask, pair_mask_2d) ? 0xffff0000u : 0u;
  uint32_t m_lo3 = logic_live_row(r0 + 6, T, L, seq_mask, pair_mask_2d) ? 0x0000ffffu : 0u;
  uint32_t m_hi3 = logic_live_row(r0 + 7, T, L, seq_mask, pair_mask_2d) ? 0xffff0000u : 0u;
  const uint32_t mx = m_lo0 | m_hi0, my = m_lo1 | m_hi1, mz = m_lo2 | m_hi2, mw = m_lo3 | m_hi3;
  const bool any_live = ((mx | my | mz | mw) != 0u);
  const bool all_live = ((mx & my & mz & mw) == ~0u);
  const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
  #pragma unroll
  for (int dc = 0; dc < 8; ++dc) {
    const int64_t off = static_cast<int64_t>(c_start + dc) * T + r0;
    uint4 out = z0;
    if (any_live) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(src + off));
      out = all_live ? v : make_uint4(v.x & mx, v.y & my, v.z & mz, v.w & mw);
    }
    *reinterpret_cast<uint4*>(dst + off) = out;
  }
}

// ---------------------------------------------------------------------------
// 18. W16-6 Cross-Arch Exact Templates C=64:
//     - Win A: Exact 1-Head, BK=128, BQ=32 1-Pass ta64_bwd_1pass (8x reduced dQ + sDB, NB=1 & NB=2)
//              + exact FP32 2-chunk zero-extra-scratch helpers (b3/b1_part1/b1_part2/b1_chunk)
//     - Win B: Fused ta64 F2+F3 (reusing dead sK/sV for 8 KiB sWo + 4 KiB G, 0 extra SMEM!)
//     - Win C: 34 KiB-Pinned Single-Pass SM-Persistent PT64 Fwd & Bwd (40 KiB, 2+ CTAs/SM)
//     Pure mma.sync.m16n8k16 + ldmatrix + cp.async (100% portable sm_80/86/89/90a/120a).
// ---------------------------------------------------------------------------

// Win B helper: fused F3 epilogue for a 32x64 tile after attention completes.
// Layout contract:
//   - sO_tile: [32, 64] BF16 swz<8> (4 KiB) holding rounded O
//   - sG_tile: [32, 64] BF16 swz<8> (4 KiB) holding loaded G
//   - sWo:     [64, 64] BF16 swz<8> (8 KiB) holding loaded Wo
//   - sA_tile: [32, 64] BF16 swz<8> (4 KiB) scratch for O * sig(G + b_g)
//   - s_qr_ok: [32] uint8 physical validity flag for each q in [0, 32)
//   - s_bg/s_bo: [64] float pre-rounded biases
template <bool ENDING, bool SAVE_O, bool ADD_RES, bool HAS_DROP>
T64_DI void ta64_f3_epilogue_32x64(
    uint4* sA_tile, uint4* sO_tile, uint4* sG_tile, const uint4* sWo,
    const uint8_t* s_qr_ok, const float* s_bg, const float* s_bo,
    bf* o_out, const bf* z_in, bf* z_out,
    const uint8_t* keep_u8, float kr_bf,
    int b, int q_base, int L, int tid, int wid, int lane) {
  constexpr int kC = 8;
  const int64_t b_row = static_cast<int64_t>(b) * L;
  const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
  {
    const int r = tid >> 3, c8 = tid & 7;
    const int q = q_base + r;
    const bool ok = (s_qr_ok[r] != 0u);
    if (ok) {
      const uint4 ov = sO_tile[swz_c<kC>(r, c8)];
      if constexpr (SAVE_O) {
        *(reinterpret_cast<uint4*>(o_out + (b_row + q) * 64) + c8) = ov;
      }
      const uint4 gv = sG_tile[swz_c<kC>(r, c8)];
      const uint32_t op[4] = {ov.x, ov.y, ov.z, ov.w};
      const uint32_t gp[4] = {gv.x, gv.y, gv.z, gv.w};
      const int ch0 = c8 * 8;
      uint32_t qp[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float bg0 = s_bg[ch0 + 2 * p], bg1 = s_bg[ch0 + 2 * p + 1];
        qp[p] = pack_bf16x2(
            bf16_lo(op[p]) * round_bf16(fast_sigf(round_bf16(bf16_lo(gp[p]) + bg0))),
            bf16_hi(op[p]) * round_bf16(fast_sigf(round_bf16(bf16_hi(gp[p]) + bg1))));
      }
      sA_tile[swz_c<kC>(r, c8)] = make_uint4(qp[0], qp[1], qp[2], qp[3]);
    } else {
      if constexpr (SAVE_O) {
        if (q < L) *(reinterpret_cast<uint4*>(o_out + (b_row + q) * 64) + c8) = z0;
      }
      sA_tile[swz_c<kC>(r, c8)] = z0;
    }
  }
  __syncthreads();

  // 8 warps compute [32, 64] = [32, 64] @ [64, 64]:
  // w_sub = wid & 1 (16 rows), n_grp = wid >> 1 (16 cols, 2 N-tiles of 8).
  const int w_sub = wid & 1;
  const int n_grp = wid >> 1;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int g = lane >> 2, t = lane & 3;
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  #pragma unroll 1
  for (int k16 = 0; k16 < 4; ++k16) {
    uint32_t af[4], bp[4];
    ldmatrix_x4(af, smem_u32(&sA_tile[swz_c<kC>(w_sub * 16 + lm_r, k16 * 2 + lm_c8)]));
    ldmatrix_x4_trans(bp, smem_u32(&sWo[swz_c<kC>(k16 * 16 + lm_r, n_grp * 2 + lm_c8)]));
    mma_m16n8k16(acc[0], af, bp[0], bp[1]);
    mma_m16n8k16(acc[1], af, bp[2], bp[3]);
  }
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int qlo = q_base + rlo_l, qhi = q_base + rhi_l;
  const bool vlo = (s_qr_ok[rlo_l] != 0u);
  const bool vhi = (s_qr_ok[rhi_l] != 0u);
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c8 = n_grp * 2 + j;
    const int col = c8 * 8 + 2 * t;
    const float bo0 = s_bo[col], bo1 = s_bo[col + 1];
    float y0 = round_bf16(round_bf16(acc[j][0]) + bo0);
    float y1 = round_bf16(round_bf16(acc[j][1]) + bo1);
    float y2 = round_bf16(round_bf16(acc[j][2]) + bo0);
    float y3 = round_bf16(round_bf16(acc[j][3]) + bo1);
    if constexpr (HAS_DROP) {
      y0 = vlo ? drop_div_bf16(y0, __ldg(keep_u8 + qlo * 64 + col), kr_bf) : 0.f;
      y1 = vlo ? drop_div_bf16(y1, __ldg(keep_u8 + qlo * 64 + col + 1), kr_bf) : 0.f;
      y2 = vhi ? drop_div_bf16(y2, __ldg(keep_u8 + qhi * 64 + col), kr_bf) : 0.f;
      y3 = vhi ? drop_div_bf16(y3, __ldg(keep_u8 + qhi * 64 + col + 1), kr_bf) : 0.f;
    }
    *(reinterpret_cast<uint32_t*>(&sO_tile[swz_c<kC>(rlo_l, c8)]) + t) = vlo ? pack_bf16x2(y0, y1) : 0u;
    *(reinterpret_cast<uint32_t*>(&sO_tile[swz_c<kC>(rhi_l, c8)]) + t) = vhi ? pack_bf16x2(y2, y3) : 0u;
  }
  __syncthreads();
  {
    const int r = tid >> 3, c8 = tid & 7;
    const int q = q_base + r;
    if (q < L) {
      const int64_t og = ENDING ? (static_cast<int64_t>(q) * L + b) : (b_row + q);
      if (!s_qr_ok[r]) {
        *(reinterpret_cast<uint4*>(z_out + og * 64) + c8) = z0;
      } else {
        uint4 ov = sO_tile[swz_c<kC>(r, c8)];
        if constexpr (ADD_RES) {
          const uint4 rv = __ldg(reinterpret_cast<const uint4*>(z_in + og * 64) + c8);
          const uint32_t op[4] = {ov.x, ov.y, ov.z, ov.w};
          const uint32_t rp[4] = {rv.x, rv.y, rv.z, rv.w};
          uint32_t out[4];
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            out[p] = pack_bf16x2(bf16_lo(op[p]) + bf16_lo(rp[p]), bf16_hi(op[p]) + bf16_hi(rp[p]));
          }
          ov = make_uint4(out[0], out[1], out[2], out[3]);
        }
        *(reinterpret_cast<uint4*>(z_out + og * 64) + c8) = ov;
      }
    }
  }
}

// Win B: Fused TA64 F2+F3 (BQ=32, BK=32, 4h, 256 thr, 28 KiB dynamic SMEM -> 0 extra SMEM!).
// Reuses dead sK (8 KiB) for sWo [64, 64] and dead sV (8 KiB) for O (4 KiB) + G (4 KiB).
// Bit-identical to ta64_attn_fwd_bq32_v4_kernel + ta64_f3_fwd_v2_kernel.
template <bool ENDING, bool SAVE_O, bool ADD_RES, bool HAS_DROP, bool ALIGN8>
__global__ void __launch_bounds__(256, 4) ta64_attn_fwd_f2f3_bq32_kernel(
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ bias_base,
    int64_t bias_t_stride_bf,
    const bf* __restrict__ z_in_base,
    int64_t z_in_t_stride_bf,
    bf* __restrict__ z_out_base,
    int64_t z_out_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    const uint8_t* __restrict__ keep_base,
    int64_t keep_t_stride_u8,
    const float* __restrict__ kr_ptr,
    const float* __restrict__ b_g,
    const bf* __restrict__ w_o,
    const float* __restrict__ b_o,
    bf* __restrict__ o_base,
    int64_t o_t_stride_bf,
    float* __restrict__ lse_base,
    int64_t lse_t_stride_f32,
    int L) {
  constexpr int kBQ = 32, kBK = 32, kC = 8, kCB = 4;
  extern __shared__ uint4 smem[];
  uint4* sQ = smem;                         // 32 * 8 (4 KiB)
  uint4* sK = sQ + kBQ * kC;                // 2 * 32 * 8 (8 KiB) -> reused as sWo!
  uint4* sV = sK + 2 * kBK * kC;            // 2 * 32 * 8 (8 KiB) -> reused as O + G!
  uint4* sB = sV + 2 * kBK * kC;            // 4 * 32 * 4 (8 KiB) -> 28 KiB total
  __shared__ uint8_t s_kvalid[2][kBK];
  __shared__ uint8_t s_qr_ok[kBQ];
  __shared__ float s_bg[64];
  __shared__ float s_bo[64];

  const int ti = blockIdx.z;
  const bf* qkvg = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  const bf* bias = bias_base + static_cast<int64_t>(ti) * bias_t_stride_bf;
  const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_t_stride_bf;
  bf* z_out = z_out_base + static_cast<int64_t>(ti) * z_out_t_stride_bf;
  const uint8_t* keep_u8 = (HAS_DROP && keep_base) ? (keep_base + static_cast<int64_t>(ti) * keep_t_stride_u8) : nullptr;
  bf* o_out = (SAVE_O && o_base) ? (o_base + static_cast<int64_t>(ti) * o_t_stride_bf) : nullptr;
  float* lse_out = (SAVE_O && lse_base) ? (lse_base + static_cast<int64_t>(ti) * lse_t_stride_f32) : nullptr;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int h = wid & 3;
  const int qt = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int q_base = blockIdx.x * kBQ;
  const int b = blockIdx.y;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t b_row = static_cast<int64_t>(b) * L;

  {
    const int r = tid >> 3, c8 = tid & 7;
    const int q = q_base + r;
    const bool ok = (q < L) && phys_live_ij(ENDING ? q : b, ENDING ? b : q, L, seq_mask);
    if (c8 == 0) s_qr_ok[r] = ok ? 1u : 0u;
    cp_async_16b_z(smem_u32(&sQ[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + (ok ? (b_row + q) : 0) * 256) + c8, ok);
  }
  {
    const int r = tid >> 3, c8 = tid & 7;
    const bool ok = (r < L) && phys_live_ij(ENDING ? r : b, ENDING ? b : r, L, seq_mask);
    const int64_t ro = ok ? ((b_row + r) * 256) : 0;
    cp_async_16b_z(smem_u32(&sK[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + ro + 64) + c8, ok);
    cp_async_16b_z(smem_u32(&sV[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + ro + 128) + c8, ok);
  }
  if (tid < kBK) {
    s_kvalid[0][tid] = (tid < L && logic_live_ij(ENDING ? tid : b, ENDING ? b : tid, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t qf[4];
  ldmatrix_x4(qf, smem_u32(&sQ[swz_c<kC>(qt * 16 + lm_r, h * 2 + lm_c8)]));

  float o_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.f, l_hi = 0.f;
  uint32_t any_v = 0u;
  uint4* sBh = sB + h * (kBQ * kCB);
  int cs = 0;

  for (int k0 = 0; k0 < L; k0 += kBK) {
    const int ns = cs ^ 1;
    const int nk0 = k0 + kBK;
    uint4* sKc = sK + cs * (kBK * kC);
    uint4* sVc = sV + cs * (kBK * kC);
    if (nk0 < L) {
      const int r = tid >> 3, c8 = tid & 7;
      const int k = nk0 + r;
      const bool ok = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
      const int64_t ro = ok ? ((b_row + k) * 256) : 0;
      cp_async_16b_z(smem_u32(&sK[ns * (kBK * kC) + swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + ro + 64) + c8, ok);
      cp_async_16b_z(smem_u32(&sV[ns * (kBK * kC) + swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg + ro + 128) + c8, ok);
      if (tid < kBK) {
        const int kv = nk0 + tid;
        s_kvalid[ns][tid] = (kv < L && logic_live_ij(ENDING ? kv : b, ENDING ? b : kv, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
      }
    }
    load_bias_4h_swz_w12<ALIGN8, kBQ, kBK, kCB>(sB, bias, T, q_base, k0, L, tid);
    cp_async_commit();
    cp_async_wait<0>();
    const bool all_ok = (__syncthreads_and((tid < kBK) ? (s_kvalid[cs][tid] != 0u) : true) != 0);
    if (tid < kBK) any_v |= s_kvalid[cs][tid];

    uint32_t bk0[4], bk1[4];
    ldmatrix_x4(bk0, smem_u32(&sKc[swz_c<kC>(bt_n, h * 2 + bt_k8)]));
    ldmatrix_x4(bk1, smem_u32(&sKc[swz_c<kC>(16 + bt_n, h * 2 + bt_k8)]));

    float s[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    mma_m16n8k16(s[0], qf, bk0[0], bk0[1]);
    mma_m16n8k16(s[1], qf, bk0[2], bk0[3]);
    mma_m16n8k16(s[2], qf, bk1[0], bk1[1]);
    mma_m16n8k16(s[3], qf, bk1[2], bk1[3]);

    const int ql = qt * 16 + g;
    float tm_lo = -INFINITY, tm_hi = -INFINITY;
    if (all_ok) {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t bl = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(ql, nt)]) + t);
        const uint32_t bh = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(ql + 8, nt)]) + t);
        s[nt][0] = fminf(fmaxf(__fadd_rn(__fmul_rn(s[nt][0], kAttnScale16), bf_lo_f_w12(bl)), -kLogitClip), kLogitClip);
        s[nt][1] = fminf(fmaxf(__fadd_rn(__fmul_rn(s[nt][1], kAttnScale16), bf_hi_f_w12(bl)), -kLogitClip), kLogitClip);
        s[nt][2] = fminf(fmaxf(__fadd_rn(__fmul_rn(s[nt][2], kAttnScale16), bf_lo_f_w12(bh)), -kLogitClip), kLogitClip);
        s[nt][3] = fminf(fmaxf(__fadd_rn(__fmul_rn(s[nt][3], kAttnScale16), bf_hi_f_w12(bh)), -kLogitClip), kLogitClip);
        tm_lo = fmaxf(tm_lo, fmaxf(s[nt][0], s[nt][1]));
        tm_hi = fmaxf(tm_hi, fmaxf(s[nt][2], s[nt][3]));
      }
      const uint32_t m4 = 0xfu << (lane & 28u);
      tm_lo = fmaxf(tm_lo, __shfl_xor_sync(m4, tm_lo, 1));
      tm_lo = fmaxf(tm_lo, __shfl_xor_sync(m4, tm_lo, 2));
      tm_hi = fmaxf(tm_hi, __shfl_xor_sync(m4, tm_hi, 1));
      tm_hi = fmaxf(tm_hi, __shfl_xor_sync(m4, tm_hi, 2));
      const float nml = fmaxf(m_lo, tm_lo), nmh = fmaxf(m_hi, tm_hi);
      const float al = (m_lo == -INFINITY) ? 0.f : exp2_approx((m_lo - nml) * kLog2E);
      const float ah = (m_hi == -INFINITY) ? 0.f : exp2_approx((m_hi - nmh) * kLog2E);
      o_acc[0][0] *= al; o_acc[0][1] *= al; o_acc[0][2] *= ah; o_acc[0][3] *= ah;
      o_acc[1][0] *= al; o_acc[1][1] *= al; o_acc[1][2] *= ah; o_acc[1][3] *= ah;
      l_lo = __fmul_rn(l_lo, al); l_hi = __fmul_rn(l_hi, ah);
      float pl = 0.f, ph = 0.f;
      uint32_t pf[2][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = exp2_approx((s[nt][0] - nml) * kLog2E);
        const float p1 = exp2_approx((s[nt][1] - nml) * kLog2E);
        const float p2 = exp2_approx((s[nt][2] - nmh) * kLog2E);
        const float p3 = exp2_approx((s[nt][3] - nmh) * kLog2E);
        pl += p0 + p1; ph += p2 + p3;
        const int kt = nt >> 1;
        if ((nt & 1) == 0) { pf[kt][0] = pack_bf16x2(p0, p1); pf[kt][1] = pack_bf16x2(p2, p3); }
        else               { pf[kt][2] = pack_bf16x2(p0, p1); pf[kt][3] = pack_bf16x2(p2, p3); }
      }
      l_lo = __fadd_rn(l_lo, shfl_sum4(pl)); l_hi = __fadd_rn(l_hi, shfl_sum4(ph));
      m_lo = nml; m_hi = nmh;
      uint32_t bv0[4], bv1[4];
      ldmatrix_x4_trans(bv0, smem_u32(&sVc[swz_c<kC>(lm_r, h * 2 + lm_c8)]));
      ldmatrix_x4_trans(bv1, smem_u32(&sVc[swz_c<kC>(16 + lm_r, h * 2 + lm_c8)]));
      mma_m16n8k16(o_acc[0], pf[0], bv0[0], bv0[1]);
      mma_m16n8k16(o_acc[1], pf[0], bv0[2], bv0[3]);
      mma_m16n8k16(o_acc[0], pf[1], bv1[0], bv1[1]);
      mma_m16n8k16(o_acc[1], pf[1], bv1[2], bv1[3]);
    } else {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int cb = nt * 8 + 2 * t;
        const int ka = k0 + cb, kb = ka + 1;
        const float mb0 = s_kvalid[cs][cb] ? 0.f : kMaskBias;
        const float mb1 = s_kvalid[cs][cb + 1] ? 0.f : kMaskBias;
        const uint32_t bl = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(ql, nt)]) + t);
        const uint32_t bh = *(reinterpret_cast<const uint32_t*>(&sBh[swz_c<kCB>(ql + 8, nt)]) + t);
        s[nt][0] = (ka < L) ? fminf(fmaxf(s[nt][0] * kAttnScale16 + bf_lo_f_w12(bl) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        s[nt][1] = (kb < L) ? fminf(fmaxf(s[nt][1] * kAttnScale16 + bf_hi_f_w12(bl) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        s[nt][2] = (ka < L) ? fminf(fmaxf(s[nt][2] * kAttnScale16 + bf_lo_f_w12(bh) + mb0, -kLogitClip), kLogitClip) : -INFINITY;
        s[nt][3] = (kb < L) ? fminf(fmaxf(s[nt][3] * kAttnScale16 + bf_hi_f_w12(bh) + mb1, -kLogitClip), kLogitClip) : -INFINITY;
        tm_lo = fmaxf(tm_lo, fmaxf(s[nt][0], s[nt][1]));
        tm_hi = fmaxf(tm_hi, fmaxf(s[nt][2], s[nt][3]));
      }
      const uint32_t m4 = 0xfu << (lane & 28u);
      tm_lo = fmaxf(tm_lo, __shfl_xor_sync(m4, tm_lo, 1));
      tm_lo = fmaxf(tm_lo, __shfl_xor_sync(m4, tm_lo, 2));
      tm_hi = fmaxf(tm_hi, __shfl_xor_sync(m4, tm_hi, 1));
      tm_hi = fmaxf(tm_hi, __shfl_xor_sync(m4, tm_hi, 2));
      const float nml = fmaxf(m_lo, tm_lo), nmh = fmaxf(m_hi, tm_hi);
      const float al = (m_lo == -INFINITY) ? 0.f : exp2_approx((m_lo - nml) * kLog2E);
      const float ah = (m_hi == -INFINITY) ? 0.f : exp2_approx((m_hi - nmh) * kLog2E);
      o_acc[0][0] *= al; o_acc[0][1] *= al; o_acc[0][2] *= ah; o_acc[0][3] *= ah;
      o_acc[1][0] *= al; o_acc[1][1] *= al; o_acc[1][2] *= ah; o_acc[1][3] *= ah;
      l_lo = __fmul_rn(l_lo, al); l_hi = __fmul_rn(l_hi, ah);
      float pl = 0.f, ph = 0.f;
      uint32_t pf[2][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = (s[nt][0] == -INFINITY) ? 0.f : exp2_approx((s[nt][0] - nml) * kLog2E);
        const float p1 = (s[nt][1] == -INFINITY) ? 0.f : exp2_approx((s[nt][1] - nml) * kLog2E);
        const float p2 = (s[nt][2] == -INFINITY) ? 0.f : exp2_approx((s[nt][2] - nmh) * kLog2E);
        const float p3 = (s[nt][3] == -INFINITY) ? 0.f : exp2_approx((s[nt][3] - nmh) * kLog2E);
        pl += p0 + p1; ph += p2 + p3;
        const int kt = nt >> 1;
        if ((nt & 1) == 0) { pf[kt][0] = pack_bf16x2(p0, p1); pf[kt][1] = pack_bf16x2(p2, p3); }
        else               { pf[kt][2] = pack_bf16x2(p0, p1); pf[kt][3] = pack_bf16x2(p2, p3); }
      }
      l_lo = __fadd_rn(l_lo, shfl_sum4(pl)); l_hi = __fadd_rn(l_hi, shfl_sum4(ph));
      m_lo = nml; m_hi = nmh;
      uint32_t bv0[4], bv1[4];
      ldmatrix_x4_trans(bv0, smem_u32(&sVc[swz_c<kC>(lm_r, h * 2 + lm_c8)]));
      ldmatrix_x4_trans(bv1, smem_u32(&sVc[swz_c<kC>(16 + lm_r, h * 2 + lm_c8)]));
      mma_m16n8k16(o_acc[0], pf[0], bv0[0], bv0[1]);
      mma_m16n8k16(o_acc[1], pf[0], bv0[2], bv0[3]);
      mma_m16n8k16(o_acc[0], pf[1], bv1[0], bv1[1]);
      mma_m16n8k16(o_acc[1], pf[1], bv1[2], bv1[3]);
    }
    cs = ns;
    __syncthreads();
  }

  const bool avr = (__syncthreads_or(any_v != 0u) != 0);
  // Overlap sWo (8 KiB -> dead sK), G (4 KiB -> dead sV[32..63]), b_g/b_o with O pack into sV[0..31]!
  const uint4* wo4 = reinterpret_cast<const uint4*>(w_o);
  #pragma unroll
  for (int idx = tid; idx < 64 * kC; idx += 256) {
    const int k = idx >> 3, n8 = idx & 7;
    cp_async_16b(smem_u32(&sK[swz_c<kC>(k, n8)]), wo4 + k * kC + n8);
  }
  uint4* sO_tile = sV;
  uint4* sG_tile = sV + kBQ * kC;
  {
    const int r = tid >> 3, c8 = tid & 7;
    const bool ok = (s_qr_ok[r] != 0u);
    cp_async_16b_z(smem_u32(&sG_tile[swz_c<kC>(r, c8)]),
                   reinterpret_cast<const uint4*>(qkvg + (ok ? (b_row + q_base + r) : 0) * 256 + 192) + c8, ok);
  }
  cp_async_commit();
  if (tid < 64) {
    s_bg[tid] = round_bf16(__ldg(b_g + tid));
    s_bo[tid] = round_bf16(__ldg(b_o + tid));
  }

  const int ql = qt * 16 + g;
  const int qlo = q_base + ql, qhi = qlo + 8;
  const bool okl = (s_qr_ok[ql] != 0u);
  const bool okh = (s_qr_ok[ql + 8] != 0u);
  const float ilo = (l_lo > 0.f) ? (1.f / l_lo) : 0.f;
  const float ihi = (l_hi > 0.f) ? (1.f / l_hi) : 0.f;
  #pragma unroll
  for (int d = 0; d < 2; ++d) {
    const int c8 = h * 2 + d;
    *(reinterpret_cast<uint32_t*>(&sO_tile[swz_c<kC>(ql, c8)]) + t) =
        okl ? pack_bf16x2(o_acc[d][0] * ilo, o_acc[d][1] * ilo) : 0u;
    *(reinterpret_cast<uint32_t*>(&sO_tile[swz_c<kC>(ql + 8, c8)]) + t) =
        okh ? pack_bf16x2(o_acc[d][2] * ihi, o_acc[d][3] * ihi) : 0u;
  }
  if constexpr (SAVE_O) {
    if (t == 0 && lse_out != nullptr) {
      if (qlo < L) lse_out[static_cast<int64_t>(h) * T + b_row + qlo] =
          okl ? ((!avr && m_lo <= -kLogitClip) ? kAllMaskedLse : ((l_lo > 0.f) ? (m_lo + logf(l_lo)) : 0.f)) : 0.f;
      if (qhi < L) lse_out[static_cast<int64_t>(h) * T + b_row + qhi] =
          okh ? ((!avr && m_hi <= -kLogitClip) ? kAllMaskedLse : ((l_hi > 0.f) ? (m_hi + logf(l_hi)) : 0.f)) : 0.f;
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  const float kr_bf = HAS_DROP ? round_bf16(__ldg(kr_ptr)) : 1.0f;
  ta64_f3_epilogue_32x64<ENDING, SAVE_O, ADD_RES, HAS_DROP>(
      sQ, sO_tile, sG_tile, sK, s_qr_ok, s_bg, s_bo,
      o_out, z_in, z_out, keep_u8, kr_bf, b, q_base, L, tid, wid, lane);
}

// Win A: Exact 1-Head, BK=128, BQ=32 1-Pass TA64 Backward (8 warps = 8 x 16-col K/V tiles).
// - K, V, and K_tr pinned in registers (1 tile/warp -> <= 124 regs, 0 B spills target on all 5 arches!).
// - Reduces dQ across all 8 warps in 16 KiB sDQ before ONE coalesced red_add_f32x2 (8x fewer dQ atomics
//   vs 4-head BK=32 -> 1.13x-1.45x faster than 2-pass dq+dkv3 on RTX 5090!).
// - Accumulates dB across NB b-rows in 16 KiB sDB[32, 128] -> ONE coalesced red_add_f32x2 flush.
// - Total dyn SMEM = 44 KiB (2+2+8+16+16) + ~1.1 KiB static <= 48 KiB -> 2 CTAs/SM on all 5 arches!
// - Full W13-2 extreme-bias (allmask_b0_2p30, nz_cancel, allmask_b80) & NaN-poisoned-pad exactness.
template <bool ENDING, bool ALIGN8, int NB>
__global__ void __launch_bounds__(256, 2) ta64_attn_bwd_1pass_1h_bk128_kernel(
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const bf* __restrict__ do_base,
    int64_t do_t_stride_bf,
    const bf* __restrict__ bias_base,
    int64_t bias_t_stride_bf,
    const float* __restrict__ lse_base,
    int64_t lse_t_stride_f32,
    const float* __restrict__ delta_base,
    int64_t delta_t_stride_f32,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    float* __restrict__ dq_f32_base,
    int64_t dq_f32_t_stride_f32,
    bf* __restrict__ dqkvg_base,
    int64_t dqkvg_t_stride_bf,
    float* __restrict__ dbias_base,
    int64_t dbias_t_stride_f32,
    int b_start,
    int b_cnt,
    int L) {
  static_assert(NB == 1 || NB == 2, "Only NB=1 or NB=2 supported");
  constexpr int kBQ = 32, kBK = 128, kCH = 2, kCB = 16;
  extern __shared__ uint4 smem[];
  uint4* sQ = smem;                                       // 2 * 32 * 2 (2 KiB)
  uint4* sDO = sQ + 2 * kBQ * kCH;                        // 2 * 32 * 2 (2 KiB)
  uint4* sB = sDO + 2 * kBQ * kCH;                        // 32 * 16 (8 KiB)
  float* sDQ = reinterpret_cast<float*>(sB + kBQ * kCB);  // 8 * 32 * 16 floats (16 KiB)
  float* sDB = sDQ + 8 * kBQ * 16;                        // 32 * 128 floats (16 KiB) -> 44 KiB total

  __shared__ float s_lse[NB][kBQ];
  __shared__ float s_del[NB][kBQ];
  __shared__ uint8_t s_qp[NB][kBQ];
  __shared__ uint8_t s_kp[NB][kBK];
  __shared__ uint8_t s_kl[NB][kBK];

  const int ti = blockIdx.z >> 2;
  const int h = blockIdx.z & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;

  const int k_base = blockIdx.x * kBK;
  const int b0_loc = blockIdx.y * NB;
  const int b_end = b_start + b_cnt;
  const int nq = (L + kBQ - 1) / kBQ;

  uint32_t kf[NB][4], vf[NB][4], k_tr[NB][4];
  float dk_acc[NB][2][4], dv_acc[NB][2][4];
  uint8_t k_all_mask = 0u;

  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    const int b = b_start + b0_loc + bb;
    dk_acc[bb][0][0] = dk_acc[bb][0][1] = dk_acc[bb][0][2] = dk_acc[bb][0][3] = 0.f;
    dk_acc[bb][1][0] = dk_acc[bb][1][1] = dk_acc[bb][1][2] = dk_acc[bb][1][3] = 0.f;
    dv_acc[bb][0][0] = dv_acc[bb][0][1] = dv_acc[bb][0][2] = dv_acc[bb][0][3] = 0.f;
    dv_acc[bb][1][0] = dv_acc[bb][1][1] = dv_acc[bb][1][2] = dv_acc[bb][1][3] = 0.f;
    if (b < b_end) {
      if (tid < kBK) {
        const int k = k_base + tid;
        const bool kp = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
        s_kp[bb][tid] = kp ? 1u : 0u;
        s_kl[bb][tid] = (kp && logic_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask, pair_mask_2d)) ? 1u : 0u;
      }
      uint4* sKtmp = reinterpret_cast<uint4*>(sDQ);  // 128 * 2 = 256 uint4 (4 KiB)
      uint4* sVtmp = sKtmp + kBK * kCH;              // 128 * 2 = 256 uint4 (4 KiB)
      const int r = tid >> 1, c8 = tid & 1;
      const int k = k_base + r;
      const bool kok = (k < L) && phys_live_ij(ENDING ? k : b, ENDING ? b : k, L, seq_mask);
      const bf* qkvg_p = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
      const int64_t kro = kok ? ((static_cast<int64_t>(b) * L + k) * 256) : 0;
      cp_async_16b_z(smem_u32(&sKtmp[swz_c<kCH>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg_p + kro + 64 + h * 16) + c8, kok);
      cp_async_16b_z(smem_u32(&sVtmp[swz_c<kCH>(r, c8)]),
                     reinterpret_cast<const uint4*>(qkvg_p + kro + 128 + h * 16) + c8, kok);
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
      ldmatrix_x4(kf[bb], smem_u32(&sKtmp[swz_c<kCH>(wid * 16 + lm_r, lm_c8)]));
      ldmatrix_x4_trans(k_tr[bb], smem_u32(&sKtmp[swz_c<kCH>(wid * 16 + lm_r, lm_c8)]));
      ldmatrix_x4(vf[bb], smem_u32(&sVtmp[swz_c<kCH>(wid * 16 + lm_r, lm_c8)]));
      if (__syncthreads_and((tid < kBK) ? (s_kl[bb][tid] != 0u) : true) != 0) k_all_mask |= (1u << bb);
    } else if (tid < kBK) {
      s_kp[bb][tid] = 0u;
      s_kl[bb][tid] = 0u;
    }
  }

  const bf* qkvg = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
  const bf* do_in = do_base + static_cast<int64_t>(ti) * do_t_stride_bf;
  const bf* bias_h = bias_base + static_cast<int64_t>(ti) * bias_t_stride_bf + static_cast<int64_t>(h) * T;
  const float* lse_h = lse_base + static_cast<int64_t>(ti) * lse_t_stride_f32 + static_cast<int64_t>(h) * T;
  const float* delta_h = delta_base + static_cast<int64_t>(ti) * delta_t_stride_f32 + static_cast<int64_t>(h) * T;
  float* sDQ_w = sDQ + wid * (kBQ * 16);
  // Rotate q0 by blockIdx.x to break multi-CTA lockstep collisions in L2.
  const int q_rot = static_cast<int>(blockIdx.x) % nq;

  for (int qs = 0; qs < nq; ++qs) {
    int qi = qs + q_rot;
    if (qi >= nq) qi -= nq;
    const int q0 = qi * kBQ;

    // Load bias[h, q0..q0+31, k_base..k_base+127] (32 * 16 = 512 uint4 = 8 KiB).
    #pragma unroll
    for (int idx = tid; idx < kBQ * kCB; idx += 256) {
      const int qr = idx >> 4, kc = idx & 15;
      const int qg = q0 + qr, ka = k_base + kc * 8;
      if constexpr (ALIGN8) {
        const bool ok = (qg < L && ka < L);
        cp_async_16b_z(smem_u32(&sB[swz_c<kCB>(qr, kc)]),
                       reinterpret_cast<const uint4*>(bias_h + (ok ? (static_cast<int64_t>(qg) * L + ka) : 0)), ok);
      } else {
        const bf* bp = bias_h + static_cast<int64_t>(qg) * L + ka;
        if (qg < L && ka + 7 < L && ((reinterpret_cast<uintptr_t>(bp) & 15u) == 0u)) {
          cp_async_16b(smem_u32(&sB[swz_c<kCB>(qr, kc)]), bp);
        } else {
          uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          if (qg < L) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
              if (ka + c < L) tmp[c] = __bfloat16_as_ushort(__ldg(bp + c));
            }
          }
          sB[swz_c<kCB>(qr, kc)] = make_uint4(
              static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16),
              static_cast<uint32_t>(tmp[2]) | (static_cast<uint32_t>(tmp[3]) << 16),
              static_cast<uint32_t>(tmp[4]) | (static_cast<uint32_t>(tmp[5]) << 16),
              static_cast<uint32_t>(tmp[6]) | (static_cast<uint32_t>(tmp[7]) << 16));
        }
      }
    }

    auto issue_bb = [&](int stage, int bb, int b_val) {
      const int64_t br = static_cast<int64_t>(b_val) * L;
      if (tid < kBQ) {
        const int q = q0 + tid;
        const bool ok = (q < L) && phys_live_ij(ENDING ? q : b_val, ENDING ? b_val : q, L, seq_mask);
        s_qp[bb][tid] = ok ? 1u : 0u;
        s_lse[bb][tid] = ok ? __ldg(lse_h + br + q) : 0.f;
        s_del[bb][tid] = ok ? __ldg(delta_h + br + q) : 0.f;
      }
      if (tid < 64) {
        const int r = tid >> 1, c8 = tid & 1;
        const int q = q0 + r;
        const bool qok = (q < L) && phys_live_ij(ENDING ? q : b_val, ENDING ? b_val : q, L, seq_mask);
        cp_async_16b_z(smem_u32(&sQ[stage * (kBQ * kCH) + swz_c<kCH>(r, c8)]),
                       reinterpret_cast<const uint4*>(qkvg + (qok ? (br + q) * 256 : 0) + h * 16) + c8, qok);
        cp_async_16b_z(smem_u32(&sDO[stage * (kBQ * kCH) + swz_c<kCH>(r, c8)]),
                       reinterpret_cast<const uint4*>(do_in + (qok ? (br + q) * 64 : 0) + h * 16) + c8, qok);
      }
    };

    const int b_first = b_start + b0_loc;
    if (b_first < b_end) issue_bb(0, 0, b_first);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    int cs = 0;
    #pragma unroll
    for (int bb = 0; bb < NB; ++bb) {
      const int b = b_start + b0_loc + bb;
      if (b >= b_end) break;
      const int ns = cs ^ 1;
      const bool has_next = (bb + 1 < NB) && (b + 1 < b_end);
      if (has_next) {
        issue_bb(ns, bb + 1, b + 1);
        cp_async_commit();
      }
      uint4* sQc = sQ + cs * (kBQ * kCH);
      uint4* sDOc = sDO + cs * (kBQ * kCH);
      const bool any_bad_q = (__syncthreads_or(
          (tid < kBQ) ? ((s_qp[bb][tid] == 0u) || (s_lse[bb][tid] < kAllMaskedLseThresh)) : false) != 0);
      const bool fast = ((k_all_mask & (1u << bb)) != 0u) && !any_bad_q;
      const int64_t bloc_row = static_cast<int64_t>(b0_loc + bb) * L;

      #pragma unroll 1
      for (int kt = 0; kt < 2; ++kt) {
        float st[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        float dpt[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        {
          uint32_t bq[4], bdo[4];
          ldmatrix_x4(bq, smem_u32(&sQc[swz_c<kCH>(kt * 16 + bt_n, bt_k8)]));
          ldmatrix_x4(bdo, smem_u32(&sDOc[swz_c<kCH>(kt * 16 + bt_n, bt_k8)]));
          mma_m16n8k16(st[0], kf[bb], bq[0], bq[1]);
          mma_m16n8k16(st[1], kf[bb], bq[2], bq[3]);
          mma_m16n8k16(dpt[0], vf[bb], bdo[0], bdo[1]);
          mma_m16n8k16(dpt[1], vf[bb], bdo[2], bdo[3]);
        }
        uint32_t b_tr[4];
        ldmatrix_x4_trans(b_tr, smem_u32(&sB[swz_c<kCB>(kt * 16 + lm_r, wid * 2 + lm_c8)]));
        uint32_t ptf[4], dstf[4];
        if (fast) {
          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int qr0 = kt * 16 + sub * 8 + 2 * t;
            const int qr1 = qr0 + 1;
            const float lse0 = s_lse[bb][qr0], lse1 = s_lse[bb][qr1];
            const float del0 = s_del[bb][qr0], del1 = s_del[bb][qr1];
            const float r0 = __fadd_rn(__fmul_rn(st[sub][0], kAttnScale16), bf_lo_f_w12(b_tr[sub]));
            const float r1 = __fadd_rn(__fmul_rn(st[sub][1], kAttnScale16), bf_hi_f_w12(b_tr[sub]));
            const float r2 = __fadd_rn(__fmul_rn(st[sub][2], kAttnScale16), bf_lo_f_w12(b_tr[sub + 2]));
            const float r3 = __fadd_rn(__fmul_rn(st[sub][3], kAttnScale16), bf_hi_f_w12(b_tr[sub + 2]));
            const float p0 = exp2_approx((fminf(fmaxf(r0, -kLogitClip), kLogitClip) - lse0) * kLog2E);
            const float p1 = exp2_approx((fminf(fmaxf(r1, -kLogitClip), kLogitClip) - lse1) * kLog2E);
            const float p2 = exp2_approx((fminf(fmaxf(r2, -kLogitClip), kLogitClip) - lse0) * kLog2E);
            const float p3 = exp2_approx((fminf(fmaxf(r3, -kLogitClip), kLogitClip) - lse1) * kLog2E);
            const float db0 = (fabsf(r0) <= kLogitClip) ? (p0 * (dpt[sub][0] - del0)) : 0.f;
            const float db1 = (fabsf(r1) <= kLogitClip) ? (p1 * (dpt[sub][1] - del1)) : 0.f;
            const float db2 = (fabsf(r2) <= kLogitClip) ? (p2 * (dpt[sub][2] - del0)) : 0.f;
            const float db3 = (fabsf(r3) <= kLogitClip) ? (p3 * (dpt[sub][3] - del1)) : 0.f;
            if (bb == 0) {
              sDB[qr0 * kBK + (wid * 16 + g)] = db0;
              sDB[qr1 * kBK + (wid * 16 + g)] = db1;
              sDB[qr0 * kBK + (wid * 16 + g + 8)] = db2;
              sDB[qr1 * kBK + (wid * 16 + g + 8)] = db3;
            } else {
              sDB[qr0 * kBK + (wid * 16 + g)] += db0;
              sDB[qr1 * kBK + (wid * 16 + g)] += db1;
              sDB[qr0 * kBK + (wid * 16 + g + 8)] += db2;
              sDB[qr1 * kBK + (wid * 16 + g + 8)] += db3;
            }
            ptf[sub * 2 + 0] = pack_bf16x2(p0, p1);
            ptf[sub * 2 + 1] = pack_bf16x2(p2, p3);
            dstf[sub * 2 + 0] = pack_bf16x2(db0 * kAttnScale16, db1 * kAttnScale16);
            dstf[sub * 2 + 1] = pack_bf16x2(db2 * kAttnScale16, db3 * kAttnScale16);
          }
        } else {
          const bool klo_p = (s_kp[bb][(wid * 16 + g)] != 0u);
          const bool khi_p = (s_kp[bb][(wid * 16 + g + 8)] != 0u);
          const float mb_lo = s_kl[bb][(wid * 16 + g)] ? 0.f : kMaskBias;
          const float mb_hi = s_kl[bb][(wid * 16 + g + 8)] ? 0.f : kMaskBias;
          const float inv_L = 1.f / static_cast<float>(L);
          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int qr0 = kt * 16 + sub * 8 + 2 * t;
            const int qr1 = qr0 + 1;
            const bool ok_q0 = (s_qp[bb][qr0] != 0u);
            const bool ok_q1 = (s_qp[bb][qr1] != 0u);
            const float lse0 = s_lse[bb][qr0], lse1 = s_lse[bb][qr1];
            const float del0 = s_del[bb][qr0], del1 = s_del[bb][qr1];
            const bool allm_q0 = ok_q0 && (lse0 < kAllMaskedLseThresh);
            const bool allm_q1 = ok_q1 && (lse1 < kAllMaskedLseThresh);
            const float r0 = __fadd_rn(__fmul_rn(st[sub][0], kAttnScale16), bf_lo_f_w12(b_tr[sub])) + mb_lo;
            const float r1 = __fadd_rn(__fmul_rn(st[sub][1], kAttnScale16), bf_hi_f_w12(b_tr[sub])) + mb_lo;
            const float r2 = __fadd_rn(__fmul_rn(st[sub][2], kAttnScale16), bf_lo_f_w12(b_tr[sub + 2])) + mb_hi;
            const float r3 = __fadd_rn(__fmul_rn(st[sub][3], kAttnScale16), bf_hi_f_w12(b_tr[sub + 2])) + mb_hi;
            const bool v0 = klo_p && ok_q0 && !allm_q0 && (r0 >= -kLogitClip) && (r0 <= kLogitClip);
            const bool v1 = klo_p && ok_q1 && !allm_q1 && (r1 >= -kLogitClip) && (r1 <= kLogitClip);
            const bool v2 = khi_p && ok_q0 && !allm_q0 && (r2 >= -kLogitClip) && (r2 <= kLogitClip);
            const bool v3 = khi_p && ok_q1 && !allm_q1 && (r3 >= -kLogitClip) && (r3 <= kLogitClip);
            const float p0 = (klo_p && ok_q0) ? (allm_q0 ? inv_L : exp2_approx((fminf(fmaxf(r0, -kLogitClip), kLogitClip) - lse0) * kLog2E)) : 0.f;
            const float p1 = (klo_p && ok_q1) ? (allm_q1 ? inv_L : exp2_approx((fminf(fmaxf(r1, -kLogitClip), kLogitClip) - lse1) * kLog2E)) : 0.f;
            const float p2 = (khi_p && ok_q0) ? (allm_q0 ? inv_L : exp2_approx((fminf(fmaxf(r2, -kLogitClip), kLogitClip) - lse0) * kLog2E)) : 0.f;
            const float p3 = (khi_p && ok_q1) ? (allm_q1 ? inv_L : exp2_approx((fminf(fmaxf(r3, -kLogitClip), kLogitClip) - lse1) * kLog2E)) : 0.f;
            const float db0 = v0 ? (p0 * (dpt[sub][0] - del0)) : 0.f;
            const float db1 = v1 ? (p1 * (dpt[sub][1] - del1)) : 0.f;
            const float db2 = v2 ? (p2 * (dpt[sub][2] - del0)) : 0.f;
            const float db3 = v3 ? (p3 * (dpt[sub][3] - del1)) : 0.f;
            if (bb == 0) {
              sDB[qr0 * kBK + (wid * 16 + g)] = db0;
              sDB[qr1 * kBK + (wid * 16 + g)] = db1;
              sDB[qr0 * kBK + (wid * 16 + g + 8)] = db2;
              sDB[qr1 * kBK + (wid * 16 + g + 8)] = db3;
            } else {
              sDB[qr0 * kBK + (wid * 16 + g)] += db0;
              sDB[qr1 * kBK + (wid * 16 + g)] += db1;
              sDB[qr0 * kBK + (wid * 16 + g + 8)] += db2;
              sDB[qr1 * kBK + (wid * 16 + g + 8)] += db3;
            }
            ptf[sub * 2 + 0] = pack_bf16x2(p0, p1);
            ptf[sub * 2 + 1] = pack_bf16x2(p2, p3);
            dstf[sub * 2 + 0] = pack_bf16x2(db0 * kAttnScale16, db1 * kAttnScale16);
            dstf[sub * 2 + 1] = pack_bf16x2(db2 * kAttnScale16, db3 * kAttnScale16);
          }
        }
        {
          uint32_t bdo[4], bq[4];
          ldmatrix_x4_trans(bdo, smem_u32(&sDOc[swz_c<kCH>(kt * 16 + lm_r, lm_c8)]));
          ldmatrix_x4_trans(bq, smem_u32(&sQc[swz_c<kCH>(kt * 16 + lm_r, lm_c8)]));
          mma_m16n8k16(dv_acc[bb][0], ptf, bdo[0], bdo[1]);
          mma_m16n8k16(dv_acc[bb][1], ptf, bdo[2], bdo[3]);
          mma_m16n8k16(dk_acc[bb][0], dstf, bq[0], bq[1]);
          mma_m16n8k16(dk_acc[bb][1], dstf, bq[2], bq[3]);
        }
        // Use kt's own 256-float half of sDQ_w for sDS_w staging (zero aliasing with kt=0!).
        float* dqp = sDQ_w + kt * 256;
        uint4* sDS_w = reinterpret_cast<uint4*>(dqp);
        *(reinterpret_cast<uint32_t*>(&sDS_w[swz_c<2>(g, 0)]) + t) = dstf[0];
        *(reinterpret_cast<uint32_t*>(&sDS_w[swz_c<2>(g + 8, 0)]) + t) = dstf[1];
        *(reinterpret_cast<uint32_t*>(&sDS_w[swz_c<2>(g, 1)]) + t) = dstf[2];
        *(reinterpret_cast<uint32_t*>(&sDS_w[swz_c<2>(g + 8, 1)]) + t) = dstf[3];
        __syncwarp();
        uint32_t ds_tr[4];
        ldmatrix_x4_trans(ds_tr, smem_u32(&sDS_w[swz_c<2>(lm_r, lm_c8)]));
        const uint32_t ds_a[4] = {ds_tr[0], ds_tr[2], ds_tr[1], ds_tr[3]};
        float dq_t[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        mma_m16n8k16(dq_t[0], ds_a, k_tr[bb][0], k_tr[bb][1]);
        mma_m16n8k16(dq_t[1], ds_a, k_tr[bb][2], k_tr[bb][3]);
        __syncwarp();
        dqp[g * 16 + 2 * t] = dq_t[0][0];
        dqp[g * 16 + 2 * t + 1] = dq_t[0][1];
        dqp[(g + 8) * 16 + 2 * t] = dq_t[0][2];
        dqp[(g + 8) * 16 + 2 * t + 1] = dq_t[0][3];
        dqp[g * 16 + 8 + 2 * t] = dq_t[1][0];
        dqp[g * 16 + 8 + 2 * t + 1] = dq_t[1][1];
        dqp[(g + 8) * 16 + 8 + 2 * t] = dq_t[1][2];
        dqp[(g + 8) * 16 + 8 + 2 * t + 1] = dq_t[1][3];
      }
      __syncthreads();
      // Reduce ALL 8 warps' [32, 16] FP32 dQ in SMEM -> ONE coalesced red_add_f32x2 (8x fewer dQ atomics!).
      {
        const int r = tid >> 3, c2 = (tid & 7) * 2;
        const int qg = q0 + r;
        if (qg < L && (s_qp[bb][r] != 0u)) {
          float s0 = 0.f, s1 = 0.f;
          #pragma unroll
          for (int ww = 0; ww < 8; ++ww) {
            s0 += sDQ[ww * 512 + r * 16 + c2];
            s1 += sDQ[ww * 512 + r * 16 + c2 + 1];
          }
          if (s0 != 0.f || s1 != 0.f) {
            red_add_f32x2(dq_f32_base + static_cast<int64_t>(ti) * dq_f32_t_stride_f32 + (bloc_row + qg) * 64 + h * 16 + c2, s0, s1);
          }
        }
      }
      // Coalesced flush of accumulated sDB[32, 128] once after last b-row (0 extra barriers!).
      if (!has_next) {
        float* db_flush_h = dbias_base + static_cast<int64_t>(ti) * dbias_t_stride_f32 + static_cast<int64_t>(h) * T;
        #pragma unroll
        for (int idx = tid; idx < 2048; idx += 256) {
          const int qr = idx >> 6, kp = (idx & 63) * 2;
          const int qg = q0 + qr, ka = k_base + kp;
          if (qg < L && ka < L) {
            const float v0 = sDB[qr * kBK + kp];
            const float v1 = sDB[qr * kBK + kp + 1];
            if (v0 != 0.f || v1 != 0.f) {
              float* dp = db_flush_h + static_cast<int64_t>(qg) * L + ka;
              if constexpr (ALIGN8) {
                red_add_f32x2(dp, v0, v1);
              } else if ((ka + 1 < L) && ((reinterpret_cast<uintptr_t>(dp) & 7u) == 0u)) {
                red_add_f32x2(dp, v0, v1);
              } else {
                if (v0 != 0.f) red_add_f32(dp, v0);
                if (ka + 1 < L && v1 != 0.f) red_add_f32(dp + 1, v1);
              }
            }
          }
        }
      }
      if (has_next) {
        cp_async_wait<0>();
        cs = ns;
      }
      __syncthreads();
    }
  }

  // Coalesced uint4 stores of dK and dV via dead sDQ (ZERO atomics!).
  #pragma unroll
  for (int bb = 0; bb < NB; ++bb) {
    const int b = b_start + b0_loc + bb;
    if (b >= b_end) break;
    uint4* sKtmp = reinterpret_cast<uint4*>(sDQ);
    uint4* sVtmp = sKtmp + kBK * kCH;
    const bool klo_p = (s_kp[bb][(wid * 16 + g)] != 0u);
    const bool khi_p = (s_kp[bb][(wid * 16 + g + 8)] != 0u);
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
      *(reinterpret_cast<uint32_t*>(&sKtmp[swz_c<kCH>((wid * 16 + g), d)]) + t) =
          klo_p ? pack_bf16x2(dk_acc[bb][d][0], dk_acc[bb][d][1]) : 0u;
      *(reinterpret_cast<uint32_t*>(&sKtmp[swz_c<kCH>((wid * 16 + g + 8), d)]) + t) =
          khi_p ? pack_bf16x2(dk_acc[bb][d][2], dk_acc[bb][d][3]) : 0u;
      *(reinterpret_cast<uint32_t*>(&sVtmp[swz_c<kCH>((wid * 16 + g), d)]) + t) =
          klo_p ? pack_bf16x2(dv_acc[bb][d][0], dv_acc[bb][d][1]) : 0u;
      *(reinterpret_cast<uint32_t*>(&sVtmp[swz_c<kCH>((wid * 16 + g + 8), d)]) + t) =
          khi_p ? pack_bf16x2(dv_acc[bb][d][2], dv_acc[bb][d][3]) : 0u;
    }
    __syncthreads();
    const int64_t bloc_row = static_cast<int64_t>(b0_loc + bb) * L;
    const int r = tid >> 1, c8 = tid & 1;
    const int k = k_base + r;
    if (k < L) {
      const bool ok = (s_kp[bb][r] != 0u);
      const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
      bf* dqkvg_out = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;
      *(reinterpret_cast<uint4*>(dqkvg_out + (bloc_row + k) * 256 + 64 + h * 16) + c8) =
          ok ? sKtmp[swz_c<kCH>(r, c8)] : z0;
      *(reinterpret_cast<uint4*>(dqkvg_out + (bloc_row + k) * 256 + 128 + h * 16) + c8) =
          ok ? sVtmp[swz_c<kCH>(r, c8)] : z0;
    }
    __syncthreads();
  }
}

// Win A chunked B3: handles arbitrary [row_off, row_end), writes dO/delta at global rg,
// writes dG at local rg_loc = rg - row_off, and zeroes dq_f32_chunk at rg_loc (0 extra memset!).
template <bool ENDING, bool HAS_DROP>
__global__ void __launch_bounds__(256, 3) ta64_b3_bwd_chunk_kernel(
    const bf* __restrict__ dy_base,
    int64_t dy_t_stride_bf,
    const bf* __restrict__ o_base,
    int64_t o_t_stride_bf,
    const bf* __restrict__ qkvg_base,
    int64_t qkvg_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ keep_base,
    int64_t keep_t_stride_u8,
    const float* __restrict__ kr_ptr,
    const float* __restrict__ b_g,
    const bf* __restrict__ w_o,
    bf* __restrict__ do_base,
    int64_t do_t_stride_bf,
    bf* __restrict__ dqkvg_base,
    int64_t dqkvg_t_stride_bf,
    float* __restrict__ delta_base,
    int64_t delta_t_stride_f32,
    float* __restrict__ dq_f32_base,
    int64_t dq_f32_t_stride_f32,
    int64_t row_off,
    int64_t row_end,
    int L,
    int N_tmpl) {
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sDY = smem;             // 64 * 8 (8 KiB)
  uint4* sWo = sDY + 64 * kC;    // 64 * 8 (8 KiB)
  uint4* sOutO = sWo + 64 * kC;  // 64 * 8 (8 KiB)

  __shared__ uint8_t s_vrow[64];
  __shared__ float s_bg[64];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int n_half = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_loc_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int64_t row_base = row_off + row_loc_base;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const float kr_bf = HAS_DROP ? round_bf16(__ldg(kr_ptr)) : 1.0f;

  auto to_orig = [&](int64_t r) -> int64_t {
    if (r < row_off || r >= row_end || r >= T) return -1;
    if constexpr (!ENDING) return r;
    const int b = static_cast<int>(r / L);
    const int q = static_cast<int>(r - static_cast<int64_t>(b) * L);
    return static_cast<int64_t>(q) * L + b;
  };
  if (tid < 64) {
    const int64_t og = to_orig(row_base + tid);
    s_vrow[tid] = (og >= 0 && phys_live_row(og, T, L, seq_mask)) ? 1u : 0u;
    s_bg[tid] = round_bf16(__ldg(b_g + tid));
  }
  const uint4* wo4 = reinterpret_cast<const uint4*>(w_o);
  #pragma unroll
  for (int idx = tid; idx < 64 * kC; idx += 256) {
    const int k = idx >> 3, n8 = idx & 7;
    cp_async_16b(smem_u32(&sWo[swz_c<kC>(k, n8)]), wo4 + k * kC + n8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15, lm_c8 = lane >> 4;
  const int bt_n = ((lane >> 4) * 8) + (lane & 7);
  const int bt_k8 = (lane >> 3) & 1;
  const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);

  for (int ti = 0; ti < N_tmpl; ++ti) {
    const bf* dy_in = dy_base + static_cast<int64_t>(ti) * dy_t_stride_bf;
    const bf* o_in = o_base + static_cast<int64_t>(ti) * o_t_stride_bf;
    const bf* qkvg_in = qkvg_base + static_cast<int64_t>(ti) * qkvg_t_stride_bf;
    const uint8_t* keep_u8 = (HAS_DROP && keep_base) ? (keep_base + static_cast<int64_t>(ti) * keep_t_stride_u8) : nullptr;
    bf* do_out = do_base + static_cast<int64_t>(ti) * do_t_stride_bf;
    bf* dg_out = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;
    float* delta_out = delta_base + static_cast<int64_t>(ti) * delta_t_stride_f32;
    float* dq_out = dq_f32_base ? (dq_f32_base + static_cast<int64_t>(ti) * dq_f32_t_stride_f32) : nullptr;

    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      if (dq_out != nullptr && (row_base + r) < row_end) {
        const int64_t rl = row_loc_base + r;
        float4* dp4 = reinterpret_cast<float4*>(dq_out + rl * 64 + c8 * 8);
        dp4[0] = make_float4(0.f, 0.f, 0.f, 0.f);
        dp4[1] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      if (!s_vrow[r]) { sDY[swz_c<kC>(r, c8)] = z0; continue; }
      const int64_t rg = row_base + r;
      const int64_t og = to_orig(rg);
      uint4 dv = __ldg(reinterpret_cast<const uint4*>(dy_in + og * 64) + c8);
      if constexpr (HAS_DROP) {
        const int q = static_cast<int>(rg % L);
        const int ch0 = c8 * 8;
        const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
        uint32_t op[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          op[p] = pack_bf16x2(drop_div_bf16(bf16_lo(dp[p]), __ldg(keep_u8 + q * 64 + ch0 + 2 * p), kr_bf),
                              drop_div_bf16(bf16_hi(dp[p]), __ldg(keep_u8 + q * 64 + ch0 + 2 * p + 1), kr_bf));
        }
        dv = make_uint4(op[0], op[1], op[2], op[3]);
      }
      sDY[swz_c<kC>(r, c8)] = dv;
    }
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    #pragma unroll 1
    for (int k16 = 0; k16 < 4; ++k16) {
      uint32_t af[4];
      ldmatrix_x4(af, smem_u32(&sDY[swz_c<kC>(w_sub * 16 + lm_r, k16 * 2 + lm_c8)]));
      #pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bp[4];
        ldmatrix_x4(bp, smem_u32(&sWo[swz_c<kC>(n_half * 32 + np * 16 + bt_n, k16 * 2 + bt_k8)]));
        mma_m16n8k16(acc[np * 2 + 0], af, bp[0], bp[1]);
        mma_m16n8k16(acc[np * 2 + 1], af, bp[2], bp[3]);
      }
    }
    __syncthreads();

    const bool vlo = (s_vrow[rlo_l] != 0u);
    const bool vhi = (s_vrow[rhi_l] != 0u);
    #pragma unroll
    for (int hh_sub = 0; hh_sub < 2; ++hh_sub) {
      const int h = n_half * 2 + hh_sub;
      float d_lo = 0.f, d_hi = 0.f;
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int j = hh_sub * 2 + sub;
        const int c8 = n_half * 4 + j;
        const int col = c8 * 8 + 2 * t;
        const float bg0 = s_bg[col], bg1 = s_bg[col + 1];
        const uint32_t ov_l = vlo ? *reinterpret_cast<const uint32_t*>(o_in + rlo * 64 + col) : 0u;
        const uint32_t ov_h = vhi ? *reinterpret_cast<const uint32_t*>(o_in + rhi * 64 + col) : 0u;
        const uint32_t gv_l = vlo ? *reinterpret_cast<const uint32_t*>(qkvg_in + rlo * 256 + 192 + col) : 0u;
        const uint32_t gv_h = vhi ? *reinterpret_cast<const uint32_t*>(qkvg_in + rhi * 256 + 192 + col) : 0u;
        const float sg_l0 = round_bf16(fast_sigf(round_bf16(bf16_lo(gv_l) + bg0)));
        const float sg_l1 = round_bf16(fast_sigf(round_bf16(bf16_hi(gv_l) + bg1)));
        const float sg_h0 = round_bf16(fast_sigf(round_bf16(bf16_lo(gv_h) + bg0)));
        const float sg_h1 = round_bf16(fast_sigf(round_bf16(bf16_hi(gv_h) + bg1)));
        const float do_l0 = round_bf16(acc[j][0] * sg_l0), do_l1 = round_bf16(acc[j][1] * sg_l1);
        const float do_h0 = round_bf16(acc[j][2] * sg_h0), do_h1 = round_bf16(acc[j][3] * sg_h1);
        const float ol0 = bf16_lo(ov_l), ol1 = bf16_hi(ov_l);
        const float oh0 = bf16_lo(ov_h), oh1 = bf16_hi(ov_h);
        d_lo += do_l0 * ol0 + do_l1 * ol1;
        d_hi += do_h0 * oh0 + do_h1 * oh1;
        *(reinterpret_cast<uint32_t*>(&sOutO[swz_c<kC>(rlo_l, c8)]) + t) = vlo ? pack_bf16x2(do_l0, do_l1) : 0u;
        *(reinterpret_cast<uint32_t*>(&sOutO[swz_c<kC>(rhi_l, c8)]) + t) = vhi ? pack_bf16x2(do_h0, do_h1) : 0u;
        *(reinterpret_cast<uint32_t*>(&sDY[swz_c<kC>(rlo_l, c8)]) + t) =
            vlo ? pack_bf16x2(acc[j][0] * ol0 * sg_l0 * (1.f - sg_l0), acc[j][1] * ol1 * sg_l1 * (1.f - sg_l1)) : 0u;
        *(reinterpret_cast<uint32_t*>(&sDY[swz_c<kC>(rhi_l, c8)]) + t) =
            vhi ? pack_bf16x2(acc[j][2] * oh0 * sg_h0 * (1.f - sg_h0), acc[j][3] * oh1 * sg_h1 * (1.f - sg_h1)) : 0u;
      }
      d_lo = shfl_sum4(d_lo);
      d_hi = shfl_sum4(d_hi);
      if (t == 0) {
        if (rlo < row_end) delta_out[static_cast<int64_t>(h) * T + rlo] = vlo ? d_lo : 0.f;
        if (rhi < row_end) delta_out[static_cast<int64_t>(h) * T + rhi] = vhi ? d_hi : 0.f;
      }
    }
    __syncthreads();
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const int64_t rg = row_base + r;
      if (rg >= row_end) continue;
      const int64_t rl = row_loc_base + r;
      const bool ok = (s_vrow[r] != 0u);
      *(reinterpret_cast<uint4*>(do_out + rg * 64) + c8) = ok ? sOutO[swz_c<kC>(r, c8)] : z0;
      *(reinterpret_cast<uint4*>(dg_out + rl * 256 + 192) + c8) = ok ? sDY[swz_c<kC>(r, c8)] : z0;
    }
    __syncthreads();
  }
}

// Win A chunk 0 part 1: computes exact FP32 d_qkvg = (dQ@Wq^T + dK@Wk^T) + (dV@Wv^T + dG@Wg^T)
// for [row_off, row_end) so dbias_f32 can finish accumulating across chunk 1 without ULP loss!
__global__ void __launch_bounds__(256, 2) ta64_b1_part1_f32_kernel(
    const bf* __restrict__ dqkvg_base,
    int64_t dqkvg_t_stride_bf,
    const float* __restrict__ dq_f32_base,
    int64_t dq_f32_t_stride_f32,
    const bf* __restrict__ w_qkvg,
    float* __restrict__ d_qkvg_f32_base,
    int64_t d_qkvg_t_stride_f32,
    int64_t row_off,
    int64_t row_end) {
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sY0 = smem;             // 64 * 8 (8 KiB)
  uint4* sY1 = sY0 + 64 * kC;    // 64 * 8 (8 KiB)
  uint4* sW0 = sY1 + 64 * kC;    // 64 * 8 (8 KiB)
  uint4* sW1 = sW0 + 64 * kC;    // 64 * 8 (8 KiB)

  const int ti = blockIdx.y;
  const bf* dqkvg_in = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;
  const float* dq_f32_in = dq_f32_base + static_cast<int64_t>(ti) * dq_f32_t_stride_f32;
  float* out_f32 = d_qkvg_f32_base + static_cast<int64_t>(ti) * d_qkvg_t_stride_f32;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int half_w = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t row_loc_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int64_t row_cnt = row_end - row_off;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;

  float acc_dxn[8][4];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc_dxn[j][0] = acc_dxn[j][1] = acc_dxn[j][2] = acc_dxn[j][3] = 0.f;

  const uint4* wq4 = reinterpret_cast<const uint4*>(w_qkvg);
  #pragma unroll 1
  for (int pair = 0; pair < 2; ++pair) {
    const int col0 = (pair * 2) * 64, col1 = col0 + 64;
    const int n8_0 = (pair * 2) * kC, n8_1 = n8_0 + kC;
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const int64_t rl = row_loc_base + r;
      const bool ok = (rl < row_cnt);
      const int64_t rls = ok ? rl : 0;
      if (pair == 0) {
        if (ok) {
          const float* dp = dq_f32_in + rls * 64 + c8 * 8;
          const float4 d0 = __ldg(reinterpret_cast<const float4*>(dp));
          const float4 d1 = __ldg(reinterpret_cast<const float4*>(dp + 4));
          sY0[swz_c<kC>(r, c8)] = make_uint4(
              pack_bf16x2(d0.x, d0.y), pack_bf16x2(d0.z, d0.w),
              pack_bf16x2(d1.x, d1.y), pack_bf16x2(d1.z, d1.w));
        } else {
          sY0[swz_c<kC>(r, c8)] = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        cp_async_16b_z(smem_u32(&sY0[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(dqkvg_in + rls * 256 + col0) + c8, ok);
      }
      cp_async_16b_z(smem_u32(&sY1[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(dqkvg_in + rls * 256 + col1) + c8, ok);
      cp_async_16b(smem_u32(&sW0[swz_c<kC>(r, c8)]), wq4 + r * 32 + n8_0 + c8);
      cp_async_16b(smem_u32(&sW1[swz_c<kC>(r, c8)]), wq4 + r * 32 + n8_1 + c8);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    warp_gemm_bwd_wT_acc<64, 64>(acc_dxn, half_w ? sY1 : sY0, w_sub * 16, half_w ? sW1 : sW0, lane);
    __syncthreads();
  }

  float* sH1f = reinterpret_cast<float*>(sW0);
  if (half_w == 1) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + 2 * t;
      sH1f[rlo_l * 64 + col] = acc_dxn[j][0];
      sH1f[rlo_l * 64 + col + 1] = acc_dxn[j][1];
      sH1f[rhi_l * 64 + col] = acc_dxn[j][2];
      sH1f[rhi_l * 64 + col + 1] = acc_dxn[j][3];
    }
  }
  __syncthreads();
  if (half_w == 0) {
    const int64_t rl_lo = row_loc_base + rlo_l;
    const int64_t rl_hi = row_loc_base + rhi_l;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + 2 * t;
      if (rl_lo < row_cnt) {
        *reinterpret_cast<float2*>(out_f32 + rl_lo * 64 + col) =
            make_float2(acc_dxn[j][0] + sH1f[rlo_l * 64 + col],
                        acc_dxn[j][1] + sH1f[rlo_l * 64 + col + 1]);
      }
      if (rl_hi < row_cnt) {
        *reinterpret_cast<float2*>(out_f32 + rl_hi * 64 + col) =
            make_float2(acc_dxn[j][2] + sH1f[rhi_l * 64 + col],
                        acc_dxn[j][3] + sH1f[rhi_l * 64 + col + 1]);
      }
    }
  }
}

// Win A chunk 0 part 2: adds dbias_f32 @ Wb^T in exact FP32 to d_qkvg_f32, rounds to BF16,
// runs exact LN_bwd, and writes dz_in for [row_off, row_end).
template <bool ENDING, bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(128, 4) ta64_b1_part2_ln_kernel(
    const float* __restrict__ d_qkvg_f32_base,
    int64_t d_qkvg_t_stride_f32,
    const float* __restrict__ dbias_base,
    int64_t dbias_t_stride_f32,
    const bf* __restrict__ z_in_base,
    int64_t z_in_t_stride_bf,
    const float* __restrict__ st_in_base,
    int64_t st_in_t_stride_f32,
    const bf* __restrict__ dy_base,
    int64_t dy_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const bf* __restrict__ w_b,
    bf* dz_in_base,
    int64_t dz_t_stride_bf,
    int64_t row_off,
    int64_t row_end,
    int L) {
  constexpr int kC = 8;
  __shared__ uint4 sY0[64 * kC];
  __shared__ uint8_t s_vrow[64];
  __shared__ float s_wb[64 * 4];

  const int ti = blockIdx.y;
  const float* d_qkvg_in = d_qkvg_f32_base + static_cast<int64_t>(ti) * d_qkvg_t_stride_f32;
  const float* dbias_f32 = dbias_base + static_cast<int64_t>(ti) * dbias_t_stride_f32;
  const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_t_stride_bf;
  const float* st_in_r = st_in_base + static_cast<int64_t>(ti) * st_in_t_stride_f32;
  const bf* dy_in = dy_base + static_cast<int64_t>(ti) * dy_t_stride_bf;
  bf* dz_in_out = dz_in_base + static_cast<int64_t>(ti) * dz_t_stride_bf;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_loc_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int64_t row_base = row_off + row_loc_base;
  const int rlo_l = wid * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;
  const int64_t rl_lo = row_loc_base + rlo_l, rl_hi = row_loc_base + rhi_l;

  auto to_orig = [&](int64_t r) -> int64_t {
    if (r < row_off || r >= row_end || r >= T) return -1;
    if constexpr (!ENDING) return r;
    const int b = static_cast<int>(r / L);
    const int q = static_cast<int>(r - static_cast<int64_t>(b) * L);
    return static_cast<int64_t>(q) * L + b;
  };
  if (tid < 64) {
    const int64_t og = to_orig(row_base + tid);
    s_vrow[tid] = (og >= 0 && phys_live_row(og, T, L, seq_mask)) ? 1u : 0u;
  }
  s_wb[tid] = __bfloat162float(__ldg(w_b + tid));
  s_wb[tid + 128] = __bfloat162float(__ldg(w_b + tid + 128));
  __syncthreads();

  const bool vlo = (s_vrow[rlo_l] != 0u);
  const bool vhi = (s_vrow[rhi_l] != 0u);
  float dbl[4] = {0.f, 0.f, 0.f, 0.f}, dbh[4] = {0.f, 0.f, 0.f, 0.f};
  if (vlo) {
    #pragma unroll
    for (int h = 0; h < 4; ++h) dbl[h] = __ldg(dbias_f32 + static_cast<int64_t>(h) * T + rlo);
  }
  if (vhi) {
    #pragma unroll
    for (int h = 0; h < 4; ++h) dbh[h] = __ldg(dbias_f32 + static_cast<int64_t>(h) * T + rhi);
  }
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = j * 8 + 2 * t;
    float sl0 = 0.f, sl1 = 0.f, sh0 = 0.f, sh1 = 0.f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
      const float w0 = s_wb[col * 4 + h], w1 = s_wb[(col + 1) * 4 + h];
      sl0 += dbl[h] * w0; sl1 += dbl[h] * w1;
      sh0 += dbh[h] * w0; sh1 += dbh[h] * w1;
    }
    const float2 dl = vlo ? __ldg(reinterpret_cast<const float2*>(d_qkvg_in + rl_lo * 64 + col)) : make_float2(0.f, 0.f);
    const float2 dh = vhi ? __ldg(reinterpret_cast<const float2*>(d_qkvg_in + rl_hi * 64 + col)) : make_float2(0.f, 0.f);
    *(reinterpret_cast<uint32_t*>(&sY0[swz_c<kC>(rlo_l, j)]) + t) =
        vlo ? pack_bf16x2(sl0 + dl.x, sl1 + dl.y) : 0u;
    *(reinterpret_cast<uint32_t*>(&sY0[swz_c<kC>(rhi_l, j)]) + t) =
        vhi ? pack_bf16x2(sh0 + dh.x, sh1 + dh.y) : 0u;
  }
  __syncwarp();

  const int64_t olo = to_orig(rlo), ohi = to_orig(rhi);
  const float2 sl = vlo ? __ldg(reinterpret_cast<const float2*>(st_in_r + rlo * 2)) : make_float2(0.f, 0.f);
  const float2 sh = vhi ? __ldg(reinterpret_cast<const float2*>(st_in_r + rhi * 2)) : make_float2(0.f, 0.f);
  const float4* g4 = reinterpret_cast<const float4*>(ln_s);
  uint4 xlo[2], xhi[2], dlo[2], dhi[2];
  float c1l = 0.f, c2l = 0.f, c1h = 0.f, c2h = 0.f;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    xlo[u] = vlo ? __ldg(reinterpret_cast<const uint4*>(z_in + olo * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
    xhi[u] = vhi ? __ldg(reinterpret_cast<const uint4*>(z_in + ohi * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
    dlo[u] = sY0[swz_c<kC>(rlo_l, c8)];
    dhi[u] = sY0[swz_c<kC>(rhi_l, c8)];
    const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const uint32_t pl[4] = {xlo[u].x, xlo[u].y, xlo[u].z, xlo[u].w}, ph[4] = {xhi[u].x, xhi[u].y, xhi[u].z, xhi[u].w};
    const uint32_t ql[4] = {dlo[u].x, dlo[u].y, dlo[u].z, dlo[u].w}, qh[4] = {dhi[u].x, dhi[u].y, dhi[u].z, dhi[u].w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float dl0 = bf16_lo(ql[p]) * gv[2 * p], dl1 = bf16_hi(ql[p]) * gv[2 * p + 1];
      const float dh0 = bf16_lo(qh[p]) * gv[2 * p], dh1 = bf16_hi(qh[p]) * gv[2 * p + 1];
      c1l += dl0 + dl1;
      c2l += dl0 * (bf16_lo(pl[p]) - sl.x) * sl.y + dl1 * (bf16_hi(pl[p]) - sl.x) * sl.y;
      c1h += dh0 + dh1;
      c2h += dh0 * (bf16_lo(ph[p]) - sh.x) * sh.y + dh1 * (bf16_hi(ph[p]) - sh.x) * sh.y;
    }
  }
  c1l = shfl_sum4(c1l) * kInv64; c2l = shfl_sum4(c2l) * kInv64;
  c1h = shfl_sum4(c1h) * kInv64; c2h = shfl_sum4(c2h) * kInv64;
  #pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int c8 = u * 4 + t;
    const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
    const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                         round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
    const uint32_t pl[4] = {xlo[u].x, xlo[u].y, xlo[u].z, xlo[u].w}, ph[4] = {xhi[u].x, xhi[u].y, xhi[u].z, xhi[u].w};
    const uint32_t ql[4] = {dlo[u].x, dlo[u].y, dlo[u].z, dlo[u].w}, qh[4] = {dhi[u].x, dhi[u].y, dhi[u].z, dhi[u].w};
    const uint4 rl = (ADD_RES && vlo) ? __ldg(reinterpret_cast<const uint4*>(dy_in + olo * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 rh = (ADD_RES && vhi) ? __ldg(reinterpret_cast<const uint4*>(dy_in + ohi * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 zl = (ADD_DZ && vlo) ? *(reinterpret_cast<const uint4*>(dz_in_out + olo * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 zh = (ADD_DZ && vhi) ? *(reinterpret_cast<const uint4*>(dz_in_out + ohi * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t rlp[4] = {rl.x, rl.y, rl.z, rl.w}, rhp[4] = {rh.x, rh.y, rh.z, rh.w};
    const uint32_t zlp[4] = {zl.x, zl.y, zl.z, zl.w}, zhp[4] = {zh.x, zh.y, zh.z, zh.w};
    uint32_t ol[4], oh[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float vl0 = 0.f, vl1 = 0.f, vh0 = 0.f, vh1 = 0.f;
      if (vlo) {
        vl0 = round_bf16((bf16_lo(ql[p]) * gv[2 * p] - c1l - (bf16_lo(pl[p]) - sl.x) * sl.y * c2l) * sl.y);
        vl1 = round_bf16((bf16_hi(ql[p]) * gv[2 * p + 1] - c1l - (bf16_hi(pl[p]) - sl.x) * sl.y * c2l) * sl.y);
        if constexpr (ADD_RES) { vl0 += bf16_lo(rlp[p]); vl1 += bf16_hi(rlp[p]); }
        if constexpr (ADD_DZ) { vl0 += bf16_lo(zlp[p]); vl1 += bf16_hi(zlp[p]); }
      }
      if (vhi) {
        vh0 = round_bf16((bf16_lo(qh[p]) * gv[2 * p] - c1h - (bf16_lo(ph[p]) - sh.x) * sh.y * c2h) * sh.y);
        vh1 = round_bf16((bf16_hi(qh[p]) * gv[2 * p + 1] - c1h - (bf16_hi(ph[p]) - sh.x) * sh.y * c2h) * sh.y);
        if constexpr (ADD_RES) { vh0 += bf16_lo(rhp[p]); vh1 += bf16_hi(rhp[p]); }
        if constexpr (ADD_DZ) { vh0 += bf16_lo(zhp[p]); vh1 += bf16_hi(zhp[p]); }
      }
      ol[p] = pack_bf16x2(vl0, vl1);
      oh[p] = pack_bf16x2(vh0, vh1);
    }
    if (olo >= 0) *(reinterpret_cast<uint4*>(dz_in_out + olo * 64) + c8) = make_uint4(ol[0], ol[1], ol[2], ol[3]);
    if (ohi >= 0) *(reinterpret_cast<uint4*>(dz_in_out + ohi * 64) + c8) = make_uint4(oh[0], oh[1], oh[2], oh[3]);
  }
}

// Win A chunk 1 full B1: reads dqkvg_chunk/dq_f32_chunk at local rg_loc, reads dbias_f32/z_in/st_in/dy_in
// and writes dz_in at global rg for [row_off, row_end).
template <bool ENDING, bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2) ta64_b1_bwd_chunk_kernel(
    const bf* __restrict__ dqkvg_base,
    int64_t dqkvg_t_stride_bf,
    const float* __restrict__ dbias_base,
    int64_t dbias_t_stride_f32,
    const bf* __restrict__ z_in_base,
    int64_t z_in_t_stride_bf,
    const float* __restrict__ st_in_base,
    int64_t st_in_t_stride_f32,
    const bf* __restrict__ dy_base,
    int64_t dy_t_stride_bf,
    const uint8_t* __restrict__ seq_mask,
    const float* __restrict__ ln_s,
    const bf* __restrict__ w_qkvg,
    const bf* __restrict__ w_b,
    bf* dz_in_base,
    int64_t dz_t_stride_bf,
    int L,
    const float* __restrict__ dq_f32_base,
    int64_t dq_f32_t_stride_f32,
    int64_t row_off,
    int64_t row_end) {
  constexpr int kC = 8;
  extern __shared__ uint4 smem[];
  uint4* sY0 = smem;             // 64 * 8 (8 KiB)
  uint4* sY1 = sY0 + 64 * kC;    // 64 * 8 (8 KiB)
  uint4* sW0 = sY1 + 64 * kC;    // 64 * 8 (8 KiB)
  uint4* sW1 = sW0 + 64 * kC;    // 64 * 8 (8 KiB)

  __shared__ uint8_t s_vrow[64];
  __shared__ float s_wb[64 * 4];

  const int ti = blockIdx.y;
  const bf* dqkvg_in = dqkvg_base + static_cast<int64_t>(ti) * dqkvg_t_stride_bf;
  const float* dbias_f32 = dbias_base + static_cast<int64_t>(ti) * dbias_t_stride_f32;
  const bf* z_in = z_in_base + static_cast<int64_t>(ti) * z_in_t_stride_bf;
  const float* st_in_r = st_in_base + static_cast<int64_t>(ti) * st_in_t_stride_f32;
  const bf* dy_in = dy_base + static_cast<int64_t>(ti) * dy_t_stride_bf;
  bf* dz_in_out = dz_in_base + static_cast<int64_t>(ti) * dz_t_stride_bf;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int w_sub = wid & 3;
  const int half_w = wid >> 2;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int64_t row_loc_base = static_cast<int64_t>(blockIdx.x) * 64;
  const int64_t row_base = row_off + row_loc_base;
  const int rlo_l = w_sub * 16 + g, rhi_l = rlo_l + 8;
  const int64_t rlo = row_base + rlo_l, rhi = row_base + rhi_l;

  auto to_orig = [&](int64_t r) -> int64_t {
    if (r < row_off || r >= row_end || r >= T) return -1;
    if constexpr (!ENDING) return r;
    const int b = static_cast<int>(r / L);
    const int q = static_cast<int>(r - static_cast<int64_t>(b) * L);
    return static_cast<int64_t>(q) * L + b;
  };
  if (tid < 64) {
    const int64_t og = to_orig(row_base + tid);
    s_vrow[tid] = (og >= 0 && phys_live_row(og, T, L, seq_mask)) ? 1u : 0u;
  }
  s_wb[tid] = __bfloat162float(__ldg(w_b + tid));
  __syncthreads();

  float acc_dxn[8][4];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc_dxn[j][0] = acc_dxn[j][1] = acc_dxn[j][2] = acc_dxn[j][3] = 0.f;

  const bool vlo = (s_vrow[rlo_l] != 0u);
  const bool vhi = (s_vrow[rhi_l] != 0u);
  if (half_w == 0) {
    float dbl[4] = {0.f, 0.f, 0.f, 0.f}, dbh[4] = {0.f, 0.f, 0.f, 0.f};
    if (vlo) {
      #pragma unroll
      for (int h = 0; h < 4; ++h) dbl[h] = __ldg(dbias_f32 + static_cast<int64_t>(h) * T + rlo);
    }
    if (vhi) {
      #pragma unroll
      for (int h = 0; h < 4; ++h) dbh[h] = __ldg(dbias_f32 + static_cast<int64_t>(h) * T + rhi);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + 2 * t;
      #pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float w0 = s_wb[col * 4 + h], w1 = s_wb[(col + 1) * 4 + h];
        acc_dxn[j][0] += dbl[h] * w0; acc_dxn[j][1] += dbl[h] * w1;
        acc_dxn[j][2] += dbh[h] * w0; acc_dxn[j][3] += dbh[h] * w1;
      }
    }
  }

  const uint4* wq4 = reinterpret_cast<const uint4*>(w_qkvg);
  #pragma unroll 1
  for (int pair = 0; pair < 2; ++pair) {
    const int col0 = (pair * 2) * 64, col1 = col0 + 64;
    const int n8_0 = (pair * 2) * kC, n8_1 = n8_0 + kC;
    for (int idx = tid; idx < 64 * kC; idx += 256) {
      const int r = idx >> 3, c8 = idx & 7;
      const bool ok = (s_vrow[r] != 0u);
      const int64_t rl = ok ? (row_loc_base + r) : 0;
      if (pair == 0) {
        if (ok) {
          const float* dp = dq_f32_base + static_cast<int64_t>(ti) * dq_f32_t_stride_f32 + rl * 64 + c8 * 8;
          const float4 d0 = __ldg(reinterpret_cast<const float4*>(dp));
          const float4 d1 = __ldg(reinterpret_cast<const float4*>(dp + 4));
          sY0[swz_c<kC>(r, c8)] = make_uint4(
              pack_bf16x2(d0.x, d0.y), pack_bf16x2(d0.z, d0.w),
              pack_bf16x2(d1.x, d1.y), pack_bf16x2(d1.z, d1.w));
        } else {
          sY0[swz_c<kC>(r, c8)] = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        cp_async_16b_z(smem_u32(&sY0[swz_c<kC>(r, c8)]),
                       reinterpret_cast<const uint4*>(dqkvg_in + rl * 256 + col0) + c8, ok);
      }
      cp_async_16b_z(smem_u32(&sY1[swz_c<kC>(r, c8)]),
                     reinterpret_cast<const uint4*>(dqkvg_in + rl * 256 + col1) + c8, ok);
      cp_async_16b(smem_u32(&sW0[swz_c<kC>(r, c8)]), wq4 + r * 32 + n8_0 + c8);
      cp_async_16b(smem_u32(&sW1[swz_c<kC>(r, c8)]), wq4 + r * 32 + n8_1 + c8);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    warp_gemm_bwd_wT_acc<64, 64>(acc_dxn, half_w ? sY1 : sY0, w_sub * 16, half_w ? sW1 : sW0, lane);
    __syncthreads();
  }

  float* sH1f = reinterpret_cast<float*>(sW0);
  if (half_w == 1) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + 2 * t;
      sH1f[rlo_l * 64 + col] = acc_dxn[j][0];
      sH1f[rlo_l * 64 + col + 1] = acc_dxn[j][1];
      sH1f[rhi_l * 64 + col] = acc_dxn[j][2];
      sH1f[rhi_l * 64 + col + 1] = acc_dxn[j][3];
    }
  }
  __syncthreads();
  if (half_w == 0) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + 2 * t;
      *(reinterpret_cast<uint32_t*>(&sY0[swz_c<kC>(rlo_l, j)]) + t) =
          pack_bf16x2(acc_dxn[j][0] + sH1f[rlo_l * 64 + col],
                      acc_dxn[j][1] + sH1f[rlo_l * 64 + col + 1]);
      *(reinterpret_cast<uint32_t*>(&sY0[swz_c<kC>(rhi_l, j)]) + t) =
          pack_bf16x2(acc_dxn[j][2] + sH1f[rhi_l * 64 + col],
                      acc_dxn[j][3] + sH1f[rhi_l * 64 + col + 1]);
    }
  }
  __syncthreads();

  if (half_w == 0) {
    const int64_t olo = to_orig(rlo), ohi = to_orig(rhi);
    const float2 sl = vlo ? __ldg(reinterpret_cast<const float2*>(st_in_r + rlo * 2)) : make_float2(0.f, 0.f);
    const float2 sh = vhi ? __ldg(reinterpret_cast<const float2*>(st_in_r + rhi * 2)) : make_float2(0.f, 0.f);
    const float4* g4 = reinterpret_cast<const float4*>(ln_s);
    uint4 xlo[2], xhi[2], dlo[2], dhi[2];
    float c1l = 0.f, c2l = 0.f, c1h = 0.f, c2h = 0.f;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t;
      xlo[u] = vlo ? __ldg(reinterpret_cast<const uint4*>(z_in + olo * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
      xhi[u] = vhi ? __ldg(reinterpret_cast<const uint4*>(z_in + ohi * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
      dlo[u] = sY0[swz_c<kC>(rlo_l, c8)];
      dhi[u] = sY0[swz_c<kC>(rhi_l, c8)];
      const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
      const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                           round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
      const uint32_t pl[4] = {xlo[u].x, xlo[u].y, xlo[u].z, xlo[u].w}, ph[4] = {xhi[u].x, xhi[u].y, xhi[u].z, xhi[u].w};
      const uint32_t ql[4] = {dlo[u].x, dlo[u].y, dlo[u].z, dlo[u].w}, qh[4] = {dhi[u].x, dhi[u].y, dhi[u].z, dhi[u].w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float dl0 = bf16_lo(ql[p]) * gv[2 * p], dl1 = bf16_hi(ql[p]) * gv[2 * p + 1];
        const float dh0 = bf16_lo(qh[p]) * gv[2 * p], dh1 = bf16_hi(qh[p]) * gv[2 * p + 1];
        c1l += dl0 + dl1;
        c2l += dl0 * (bf16_lo(pl[p]) - sl.x) * sl.y + dl1 * (bf16_hi(pl[p]) - sl.x) * sl.y;
        c1h += dh0 + dh1;
        c2h += dh0 * (bf16_lo(ph[p]) - sh.x) * sh.y + dh1 * (bf16_hi(ph[p]) - sh.x) * sh.y;
      }
    }
    c1l = shfl_sum4(c1l) * kInv64; c2l = shfl_sum4(c2l) * kInv64;
    c1h = shfl_sum4(c1h) * kInv64; c2h = shfl_sum4(c2h) * kInv64;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t;
      const float4 g0 = __ldg(g4 + c8 * 2 + 0), g1 = __ldg(g4 + c8 * 2 + 1);
      const float gv[8] = {round_bf16(g0.x), round_bf16(g0.y), round_bf16(g0.z), round_bf16(g0.w),
                           round_bf16(g1.x), round_bf16(g1.y), round_bf16(g1.z), round_bf16(g1.w)};
      const uint32_t pl[4] = {xlo[u].x, xlo[u].y, xlo[u].z, xlo[u].w}, ph[4] = {xhi[u].x, xhi[u].y, xhi[u].z, xhi[u].w};
      const uint32_t ql[4] = {dlo[u].x, dlo[u].y, dlo[u].z, dlo[u].w}, qh[4] = {dhi[u].x, dhi[u].y, dhi[u].z, dhi[u].w};
      const uint4 rl = (ADD_RES && vlo) ? __ldg(reinterpret_cast<const uint4*>(dy_in + olo * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 rh = (ADD_RES && vhi) ? __ldg(reinterpret_cast<const uint4*>(dy_in + ohi * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 zl = (ADD_DZ && vlo) ? *(reinterpret_cast<const uint4*>(dz_in_out + olo * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 zh = (ADD_DZ && vhi) ? *(reinterpret_cast<const uint4*>(dz_in_out + ohi * 64) + c8) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t rlp[4] = {rl.x, rl.y, rl.z, rl.w}, rhp[4] = {rh.x, rh.y, rh.z, rh.w};
      const uint32_t zlp[4] = {zl.x, zl.y, zl.z, zl.w}, zhp[4] = {zh.x, zh.y, zh.z, zh.w};
      uint32_t ol[4], oh[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float vl0 = 0.f, vl1 = 0.f, vh0 = 0.f, vh1 = 0.f;
        if (vlo) {
          vl0 = round_bf16((bf16_lo(ql[p]) * gv[2 * p] - c1l - (bf16_lo(pl[p]) - sl.x) * sl.y * c2l) * sl.y);
          vl1 = round_bf16((bf16_hi(ql[p]) * gv[2 * p + 1] - c1l - (bf16_hi(pl[p]) - sl.x) * sl.y * c2l) * sl.y);
          if constexpr (ADD_RES) { vl0 += bf16_lo(rlp[p]); vl1 += bf16_hi(rlp[p]); }
          if constexpr (ADD_DZ) { vl0 += bf16_lo(zlp[p]); vl1 += bf16_hi(zlp[p]); }
        }
        if (vhi) {
          vh0 = round_bf16((bf16_lo(qh[p]) * gv[2 * p] - c1h - (bf16_lo(ph[p]) - sh.x) * sh.y * c2h) * sh.y);
          vh1 = round_bf16((bf16_hi(qh[p]) * gv[2 * p + 1] - c1h - (bf16_hi(ph[p]) - sh.x) * sh.y * c2h) * sh.y);
          if constexpr (ADD_RES) { vh0 += bf16_lo(rhp[p]); vh1 += bf16_hi(rhp[p]); }
          if constexpr (ADD_DZ) { vh0 += bf16_lo(zhp[p]); vh1 += bf16_hi(zhp[p]); }
        }
        ol[p] = pack_bf16x2(vl0, vl1);
        oh[p] = pack_bf16x2(vh0, vh1);
      }
      if (olo >= 0) *(reinterpret_cast<uint4*>(dz_in_out + olo * 64) + c8) = make_uint4(ol[0], ol[1], ol[2], ol[3]);
      if (ohi >= 0) *(reinterpret_cast<uint4*>(dz_in_out + ohi * 64) + c8) = make_uint4(oh[0], oh[1], oh[2], oh[3]);
    }
  }
}

// Note: Win B bq64 & Win C pt64_bwd_pin/pt64_fwd_pin pruned after H100 Stage-1 (<1.05x or regressed).
// Kept header clean with Win B ta64_attn_fwd_f2f3_bq32_kernel (1.05-1.17x @ 64 regs, 0 spills, 0 bit-diffs)
// and Win A ta64_attn_bwd_1pass_1h_bk128_kernel (44 KiB sDQ+sDB, 8x reduced dQ atomics) + chunked helpers.

#undef T64_DI
}  // namespace tc2_tmpl64
